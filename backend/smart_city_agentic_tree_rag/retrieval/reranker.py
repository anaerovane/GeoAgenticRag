"""
Cross-Encoder Reranker — 对 BM25+HNSW 的初始结果做精排

两路模式:
1. 本地模型: sentence-transformers cross-encoder (如 ms-marco-MiniLM-L-6-v2)
2. API: 用 LLM 做判断 (给 query + 候选描述，让 LLM 打分)
"""
from __future__ import annotations

import logging
import os
import re
from threading import Lock
from typing import Optional, Any

import numpy as np

from ..llm_mode import invoke_llm

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Cross-encoder 精排"""

    def __init__(self, model_name: str = "local",
                 model_path: str = "BAAI/bge-reranker-v2-m3",
                 llm_client: Optional[Any] = None):
        """
        Args:
            model_name: "local" (sentence-transformers) 或 "llm" (用 LLM 判断)
            model_path: 本地模型路径或 HuggingFace 模型名
            llm_client: LLM 客户端 (model_name="llm" 时需要)
        """
        self.model_name = model_name
        self.model_path = model_path
        self.llm = llm_client
        self._model = None
        self._load_lock = Lock()

    @property
    def model(self):
        if self._model is None and self.model_name == "local":
            with self._load_lock:
                if self._model is None and self.model_name == "local":
                    self._load_local_model()
        return self._model

    def ensure_ready(self):
        if self.model_name == "local":
            if self.model is None:
                raise RuntimeError(f"Configured cross-encoder is unavailable: {self.model_path}")
        elif self.model_name == "llm":
            if self.llm is None:
                raise RuntimeError("LLM reranking was selected but no LLM client is configured.")
        elif self.model_name == "vllm":
            import os
            import urllib.request
            base = os.getenv("CITY_RERANKER_VLLM_URL", "http://127.0.0.1:8101").rstrip("/")
            with urllib.request.urlopen(f"{base}/health", timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError(f"vLLM reranker health check failed: HTTP {response.status}.")
        else:
            raise ValueError(f"Unsupported configured reranker: {self.model_name!r}.")

    def _load_local_model(self):
        if self.model_name != "local":
            raise ValueError(f"Unsupported configured reranker: {self.model_name!r}.")
        from sentence_transformers import CrossEncoder
        device = os.getenv("CITY_RERANKER_DEVICE") or None
        if device is not None and device not in {"cuda", "cpu"}:
            raise ValueError("CITY_RERANKER_DEVICE must be cuda or cpu.")
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Reranker requires CUDA, but CUDA is unavailable.")
        model_kwargs = {}
        dtype_name = os.getenv("CITY_RERANKER_DTYPE", "").strip().casefold()
        if dtype_name:
            import torch
            dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
            if dtype_name not in dtypes:
                raise ValueError("CITY_RERANKER_DTYPE must be float16, bfloat16, or float32.")
            model_kwargs["torch_dtype"] = dtypes[dtype_name]
        self._model = CrossEncoder(self.model_path, device=device, model_kwargs=model_kwargs)
        if self._model is None:
            raise RuntimeError(f"Configured cross-encoder failed to load: {self.model_path}")
        logger.info("Cross-encoder loaded: %s (device=%s, batch_size=%s)",
                    self.model_path, self._model.device,
                    os.getenv("CITY_RERANKER_BATCH_SIZE", "1"))

    def rerank(self, query: str, candidates: list[tuple[Any, float]],
               top_k: int = 5,
               descriptions: Optional[dict[str, str]] = None) -> list[tuple[Any, float]]:
        """
        对候选结果精排

        Args:
            query: 查询文本
            candidates: [(node, initial_score), ...]
            top_k: 返回数量

        Returns:
            [(node, rerank_score), ...] 按分数降序
        """
        if not candidates:
            return []

        if self.model_name == "local":
            return self._local_rerank(query, candidates, top_k, descriptions)
        if self.model_name == "vllm":
            return self._vllm_rerank(query, candidates, top_k, descriptions)
        if self.model_name == "llm" and self.llm:
            return self._llm_rerank(query, candidates, top_k)
        raise RuntimeError("No explicitly configured reranker is available.")

    def _local_rerank(self, query: str, candidates: list[tuple[Any, float]],
                      top_k: int, descriptions: Optional[dict[str, str]] = None) -> list[tuple[Any, float]]:
        """本地 cross-encoder 精排"""
        pairs = []
        nodes = []
        for node, _ in candidates:
            desc = getattr(node, 'description', None)
            if desc is None and descriptions is not None:
                desc = descriptions.get(str(node))
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f"Reranker candidate has no indexed description: {node!r}.")
            pairs.append([query, desc])
            nodes.append(node)

        batch_size = int(os.getenv("CITY_RERANKER_BATCH_SIZE", "1"))
        if batch_size < 1:
            raise ValueError("CITY_RERANKER_BATCH_SIZE must be positive.")
        scores = np.asarray(self.model.predict(pairs, batch_size=batch_size), dtype=np.float64).reshape(-1)
        if len(scores) != len(nodes) or not np.isfinite(scores).all():
            raise RuntimeError(
                f"Cross-encoder returned {len(scores)} valid scores for {len(nodes)} candidates."
            )
        scored = list(zip(nodes, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        return [(node, float(score)) for node, score in scored[:top_k]]

    def _vllm_rerank(self, query: str, candidates: list[tuple[Any, float]], top_k: int,
                     descriptions: Optional[dict[str, str]] = None) -> list[tuple[Any, float]]:
        """Score candidate descriptions through vLLM's cross-encoder endpoint."""
        import os
        import urllib.request

        documents = []
        nodes = []
        for node, _ in candidates:
            desc = getattr(node, "description", None)
            if desc is None and descriptions is not None:
                desc = descriptions.get(str(node))
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f"Reranker candidate has no indexed description: {node!r}.")
            documents.append(desc)
            nodes.append(node)
        base = os.getenv("CITY_RERANKER_VLLM_URL", "http://127.0.0.1:8101").rstrip("/")
        model = os.getenv("CITY_RERANKER_VLLM_MODEL", "reranker")
        payload = json.dumps({"model": model, "queries": query, "documents": documents,
                              "encoding_format": "float"}).encode("utf-8")
        request = urllib.request.Request(
            f"{base}/v1/score", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=float(os.getenv("CITY_RERANKER_VLLM_TIMEOUT", "120"))) as response:
            result = json.loads(response.read().decode("utf-8"))
        data = result.get("data")
        if not isinstance(data, list) or len(data) != len(nodes):
            raise RuntimeError(f"vLLM reranker returned {len(data) if isinstance(data, list) else 'invalid'} scores for {len(nodes)} candidates.")
        scores = [(nodes[item["index"]], float(item["score"])) for item in data]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    def _llm_rerank(self, query: str, candidates: list[tuple[Any, float]],
                    top_k: int) -> list[tuple[Any, float]]:
        """LLM 精排 — 让 LLM 判断相关性"""
        if len(candidates) > 20:
            raise ValueError(
                f"LLM reranker accepts at most 20 candidates per configured request; received {len(candidates)}."
            )
        # 构建候选文本
        candidate_texts = []
        for i, (node, score) in enumerate(candidates):
            desc = getattr(node, 'description', None)
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f"LLM reranker candidate has no indexed description: {node!r}.")
            candidate_texts.append(f"[{i}] {desc}")

        candidates_str = "\n".join(candidate_texts)

        prompt = f"""给定查询和候选文档，判断每个候选与查询的相关性。

查询: {query}

候选文档:
{candidates_str}

请返回最相关的 {min(top_k, len(candidates))} 个候选的编号（从0开始），按相关性降序。
格式: JSON 数组，如 [3, 0, 5]"""

        response = invoke_llm(self.llm, prompt)
        result_text = response.content.strip() if hasattr(response, "content") else str(response)
        indices = json.loads(result_text)
        if not isinstance(indices, list) or not indices:
            raise ValueError("Configured LLM reranker returned no candidate order.")
        reranked = []
        requested_count = min(top_k, len(candidates))
        if len(indices) != requested_count or len(set(indices)) != len(indices):
            raise ValueError(
                f"Configured LLM reranker must return exactly {requested_count} unique candidate indices."
            )
        for idx in indices:
            if not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
                raise ValueError(f"Configured LLM reranker returned invalid candidate index: {idx!r}.")
            node, _ = candidates[idx]
            reranked.append((node, 0.9 - 0.01 * len(reranked)))
        return reranked


# 避免循环导入
import json

