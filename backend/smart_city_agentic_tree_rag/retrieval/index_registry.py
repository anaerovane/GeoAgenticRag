"""
索引注册中心 — 管理多模态的 HNSW + BM25 索引

优化:
- RRF 融合前分数归一化
- 支持 ef_search 动态调整
- 多模态独立 HNSW + 共享 BM25
"""
from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Optional, Any

import numpy as np

from .hnsw_index import HNSWIndex
from .bm25_index import BM25Index
from .reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class IndexRegistry:
    """多模态索引注册中心"""

    def __init__(self, persist_dir: str = "./indices",
                 reranker: Optional[CrossEncoderReranker] = None):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # 每种模态一个 HNSW 索引
        self._hnsw_indices: dict[str, HNSWIndex] = {}

        # 共享 BM25 索引
        self._bm25 = BM25Index(
            persist_path=str(self.persist_dir / "bm25.pkl")
        )

        # Reranker
        self._reranker = reranker
        # Keep original node text for cross-encoder scoring; BM25 stores tokenized text.
        self._descriptions: dict[str, str] = {}

        # 默认模态配置
        self._modality_configs = {
            "text": {"dim": 512, "max_elements": 100_000},
            "geo": {"dim": 512, "max_elements": 100_000},
            "image": {"dim": 512, "max_elements": 100_000},
        }

    def register_modality(self, modality: str, dim: int = 512,
                          max_elements: int = 100_000):
        """注册新模态的 HNSW 索引"""
        if modality not in self._hnsw_indices:
            self._modality_configs[modality] = {"dim": dim, "max_elements": max_elements}
            self._hnsw_indices[modality] = HNSWIndex(
                dim=dim,
                max_elements=max_elements,
                persist_path=str(self.persist_dir / f"hnsw_{modality}.bin"),
            )
            logger.info(f"Registered modality: {modality} (dim={dim})")

    def add_node(self, node_id: str, description: str,
                 representations: dict[str, np.ndarray]):
        """注册节点到索引"""
        self._descriptions[node_id] = description
        # 1. 进 BM25
        self._bm25.add(node_id, description)

        # 2. 进各模态的 HNSW
        for modality, vector in representations.items():
            if modality not in self._hnsw_indices:
                dim = len(vector) if vector is not None else 512
                self.register_modality(modality, dim=dim)
            self._hnsw_indices[modality].add(node_id, vector)

    def set_descriptions(self, descriptions: dict[str, str]):
        """Restore original descriptions after loading persisted search indices."""
        self._descriptions.update(descriptions)

    def replace_modality(self, modality: str, node_vectors: dict[str, np.ndarray]):
        """Explicitly rebuild one modality index without changing BM25 or other modalities."""
        if not modality or not modality.replace("_", "").isalnum():
            raise ValueError(f"Invalid HNSW modality name: {modality!r}.")
        if not node_vectors:
            raise ValueError(f"Cannot persist an empty HNSW modality index: {modality!r}.")
        node_ids = list(node_vectors)
        vectors = np.asarray([node_vectors[node_id] for node_id in node_ids], dtype=np.float32)
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid vectors supplied for HNSW modality {modality!r}.")
        self.register_modality(modality, dim=int(vectors.shape[1]))
        replacement = HNSWIndex(
            dim=int(vectors.shape[1]),
            max_elements=max(100_000, len(node_ids)),
            persist_path=str(self.persist_dir / f"hnsw_{modality}.bin"),
        )
        replacement.add_batch(node_ids, vectors)
        self._hnsw_indices[modality] = replacement

    def validate_node_coverage(self, expected_nodes: dict[str, set[str]],
                                expected_text_ids: set[str]) -> dict:
        """Reject stale or missing persisted retrieval entries before serving."""
        bm25_ids = set(self._bm25._docs)
        if bm25_ids != expected_text_ids:
            raise RuntimeError(
                f"BM25 node coverage mismatch: missing={len(expected_text_ids - bm25_ids)}, "
                f"stale={len(bm25_ids - expected_text_ids)}."
            )
        coverage = {"bm25": len(bm25_ids)}
        for modality, expected_ids in expected_nodes.items():
            index = self._hnsw_indices.get(modality)
            if index is None:
                if expected_ids:
                    raise RuntimeError(
                        f"HNSW {modality!r} index is missing for {len(expected_ids)} expected nodes."
                    )
                coverage[modality] = 0
                continue
            actual_ids = set(index._node_ids) - set(index._deleted)
            missing = expected_ids - actual_ids
            stale = actual_ids - expected_ids
            if missing or stale:
                raise RuntimeError(
                    f"HNSW {modality!r} node coverage mismatch: "
                    f"missing={len(missing)}, stale={len(stale)}."
                )
            coverage[modality] = len(actual_ids)
        return coverage

    def search(self, query: Optional[str] = None,
               query_embedding: Optional[np.ndarray] = None,
               modality: str = "text",
               top_k: int = 10,
               rerank: bool = True,
               ef_search: Optional[int] = None) -> list[tuple[str, float]]:
        """
        检索

        支持三种模式:
        1. 纯文本查询 → BM25
        2. embedding 查询 → HNSW
        3. 两者都有 → RRF 融合 (归一化后)
        + 可选 cross-encoder reranker 精排
        """
        from ..llm_mode import is_component_removed
        if is_component_removed("reranker"):
            rerank = False
        results = []

        if not query or not query.strip():
            raise ValueError("Hybrid retrieval requires a non-empty query string.")
        if query_embedding is None:
            raise ValueError("Hybrid retrieval requires an embedding from the configured encoder.")
        if modality not in self._hnsw_indices:
            raise KeyError(f"Required HNSW modality index is not loaded: {modality!r}.")
        if self._hnsw_indices[modality].size <= 0:
            raise RuntimeError(f"Required HNSW modality index is empty: {modality!r}.")

        # BM25 检索
        bm25_results = {}
        fetch_k = top_k * 4 if rerank and self._reranker else top_k * 2
        modality_index = self._hnsw_indices[modality]
        eligible_ids = set(modality_index._node_ids) - set(modality_index._deleted)
        if query:
            for node_id, score in self._bm25.search(query, top_k=fetch_k, allowed_ids=eligible_ids):
                bm25_results[node_id] = score

        # HNSW 检索
        hnsw_results = {}
        for node_id, score in self._hnsw_indices[modality].search(
            query_embedding, top_k=fetch_k, ef_search=ef_search
        ):
            hnsw_results[node_id] = score
        if not hnsw_results:
            raise RuntimeError(f"HNSW returned no candidates from the non-empty {modality!r} index.")

        # Both retrieval legs must execute. An empty BM25 result is a valid
        # lexical no-match; it contributes no ranks to RRF and never selects a
        # different retrieval implementation.
        bm25_norm = self._normalize_scores(bm25_results)
        hnsw_norm = self._normalize_scores(hnsw_results)
        results = self._rrf_fusion(bm25_norm, hnsw_norm, k=60, top_k=fetch_k)

        # Reranker 精排
        if rerank and results:
            if self._reranker is None:
                raise RuntimeError("Cross-encoder reranking is required but no reranker is configured.")
            results = self._reranker.rerank(query, results, top_k=top_k, descriptions=self._descriptions)

        return results[:top_k]

    @staticmethod
    def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
        """Min-Max 归一化到 [0, 1]"""
        if not scores:
            return {}
        values = list(scores.values())
        min_val = min(values)
        max_val = max(values)
        if max_val == min_val:
            return {k: 1.0 for k in scores}
        return {k: (v - min_val) / (max_val - min_val) for k, v in scores.items()}

    @staticmethod
    def _rrf_fusion(bm25_results: dict[str, float],
                    hnsw_results: dict[str, float],
                    k: int = 60, top_k: int = 10) -> list[tuple[str, float]]:
        """RRF (Reciprocal Rank Fusion) 融合"""
        bm25_sorted = sorted(bm25_results.items(), key=lambda x: x[1], reverse=True)
        hnsw_sorted = sorted(hnsw_results.items(), key=lambda x: x[1], reverse=True)

        rrf_scores: dict[str, float] = {}

        for rank, (node_id, _) in enumerate(bm25_sorted):
            rrf_scores[node_id] = rrf_scores.get(node_id, 0) + 1.0 / (k + rank + 1)

        for rank, (node_id, _) in enumerate(hnsw_sorted):
            rrf_scores[node_id] = rrf_scores.get(node_id, 0) + 1.0 / (k + rank + 1)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return sorted_results

    def remove_node(self, node_id: str):
        """从索引中移除节点"""
        self._bm25.remove(node_id)
        for idx in self._hnsw_indices.values():
            idx.remove(node_id)

    def save(self):
        """持久化所有索引"""
        self._bm25.save()
        for modality, index in self._hnsw_indices.items():
            index.save()
        manifest = {
            "version": 1,
            "modalities": {
                modality: {"dimension": index.dim, "live_nodes": index.size,
                           "metadata": f"hnsw_{modality}.bin.meta"}
                for modality, index in sorted(self._hnsw_indices.items())
            },
        }
        path = self.persist_dir / "index_registry.json"
        temporary = path.with_suffix(".json.partial")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        logger.info(f"All indices saved to {self.persist_dir}")

    def load(self):
        """加载所有索引"""
        self._bm25.load()
        manifest_path = self.persist_dir / "index_registry.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if set(manifest) != {"version", "modalities"} or manifest["version"] != 1:
                raise RuntimeError(f"Invalid retrieval index registry manifest: {manifest_path}")
            modalities = manifest["modalities"]
            expected_files = {value.get("metadata") for value in modalities.values()}
            actual_files = {path.name for path in self.persist_dir.glob("hnsw_*.bin.meta")}
            if expected_files != actual_files:
                raise RuntimeError(
                    f"Retrieval index manifest/file mismatch: missing={sorted(expected_files - actual_files)}, "
                    f"unregistered={sorted(actual_files - expected_files)}."
                )
        else:
            # Existing indexes predate the registry file. Their persisted HNSW
            # metadata is the source of truth; discover only indexes that exist.
            modalities = {
                path.name[len("hnsw_"):-len(".bin.meta")]: {
                    "dimension": self._modality_configs.get(
                        path.name[len("hnsw_"):-len(".bin.meta")], {}).get("dim", 512),
                    "live_nodes": None,
                    "metadata": path.name,
                }
                for path in self.persist_dir.glob("hnsw_*.bin.meta")
            }
            if not modalities:
                raise FileNotFoundError(f"No persisted HNSW modality indexes found in {self.persist_dir}.")
            logger.info("Discovering persisted modality indexes from their metadata: %s", sorted(modalities))

        self._hnsw_indices.clear()
        for modality, descriptor in modalities.items():
            if not modality or not modality.replace("_", "").isalnum():
                raise RuntimeError(f"Invalid persisted HNSW modality name: {modality!r}")
            config = self._modality_configs.get(modality, {})
            index = HNSWIndex(
                dim=int(descriptor["dimension"]),
                max_elements=config.get("max_elements", 100_000),
                persist_path=str(self.persist_dir / f"hnsw_{modality}.bin"),
            )
            index.load()
            if descriptor.get("live_nodes") is not None and index.size != descriptor["live_nodes"]:
                raise RuntimeError(
                    f"HNSW {modality!r} size mismatch: registry={descriptor['live_nodes']}, loaded={index.size}."
                )
            self._hnsw_indices[modality] = index
        if "text" not in self._hnsw_indices or not self._hnsw_indices["text"].size:
            raise RuntimeError("Required text HNSW index is empty.")

    @property
    def stats(self) -> dict:
        return {
            "bm25_size": self._bm25.size,
            "hnsw_sizes": {m: idx.size for m, idx in self._hnsw_indices.items()},
        }

