"""
Cross-Encoder Reranker 训练 Pipeline

对应设计文档 §8:
- 不从头训练，用 pretrained cross-encoder checkpoint
- 在城市检索数据上继续 ranking fine-tuning
- 输入: (query, description)，输出: relevance score
- Hard Negative 从 HNSW+BM25 Top-100 挖掘
- 使用 ranking loss (multi-candidate)

训练样本格式:
{
  "query": "Why is waste collection pressure high in Tampines?",
  "positive": ["truly supporting description"],
  "negative": [
    "highly similar but irrelevant description",
    "same place but wrong issue",
    "same issue but wrong context"
  ]
}
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


class RerankerTrainer:
    """Cross-Encoder Reranker 训练器"""

    def __init__(self,
                 model_name: str = "BAAI/bge-reranker-v2-m3",
                 llm_client: Optional[Any] = None):
        """
        Args:
            model_name: pretrained cross-encoder 模型名
            llm_client: 可选，用于 LLM 辅助标注
        """
        self.model_name = model_name
        self.llm_client = llm_client
        self._model = None
        self._training_data: list[dict] = []

    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Reranker model loaded: {self.model_name}")
            except ImportError:
                logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
                raise
        return self._model

    # ─── 训练数据收集 ─────────────────────────────────

    def collect_from_retrieval(self,
                                queries: list[str],
                                index_registry: Any,
                                embedding_service: Any,
                                top_k: int = 50,
                                num_negatives: int = 5) -> list[dict]:
        """
        从检索结果中挖掘训练样本

        对每个 query:
        1. HNSW+BM25 检索 Top-K
        2. 高分候选作为 positive (或 LLM 判断)
        3. 低分/不相关候选作为 hard negative

        Args:
            queries: 查询列表
            index_registry: 索引注册中心
            embedding_service: embedding 服务
            top_k: 检索数量
            num_negatives: 每个 query 的负样本数

        Returns:
            训练样本列表
        """
        training_samples = []

        for query in queries:
            # 获取 embedding
            query_emb = embedding_service.encode_one(query)

            # 检索 Top-K
            candidates = index_registry.search(
                query=query,
                query_embedding=query_emb,
                top_k=top_k,
                rerank=False,  # 不做精排，要原始结果
            )

            if len(candidates) < 2:
                continue

            # Use the original text retained by IndexRegistry. BM25's private
            # document store contains only tokenized words, and node IDs are
            # identifiers rather than meaningful reranker inputs.
            descriptions = []
            for node_id, score in candidates:
                description = getattr(index_registry, "_descriptions", {}).get(node_id)
                if description:
                    descriptions.append((node_id, description, score))

            if len(descriptions) < 2:
                continue

            # 用 LLM 判断 positive (如果有)
            positive = []
            negatives = []

            if self.llm_client:
                pos_id = self._llm_select_positive(query, descriptions)
                if pos_id:
                    positive = [pos_id]
                # 其余高分但不相关的作为 hard negative
                negatives = [d[0] for d in descriptions if d[0] not in positive][:num_negatives]
            else:
                # Retrieval rank is not a relevance judgment. Keep these
                # candidates for annotation instead of inventing pseudo-labels.
                logger.warning(
                    "Skipping query without an LLM labeler; add judged query/document pairs "
                    "through add_training_sample or the city_reranker_finetune JSONL workflow."
                )
                continue

            # Store document text, not node IDs, as model inputs.
            id_to_text = {node_id: desc for node_id, desc, _ in descriptions}
            positive = [id_to_text[node_id] for node_id in positive if node_id in id_to_text]
            negatives = [id_to_text[node_id] for node_id in negatives if node_id in id_to_text]

            if positive and negatives:
                training_samples.append({
                    "query": query,
                    "positive": positive,
                    "negative": negatives,
                })

        logger.info(f"Collected {len(training_samples)} training samples from {len(queries)} queries")
        self._training_data.extend(training_samples)
        return training_samples

    def add_training_sample(self, query: str, positive_ids: list[str],
                            negative_ids: list[str]):
        """手动添加训练样本"""
        self._training_data.append({
            "query": query,
            "positive": positive_ids,
            "negative": negative_ids,
        })

    def load_training_data(self, path: str | Path):
        """从 JSON 文件加载训练数据"""
        path = Path(path)
        if not path.exists():
            logger.warning(f"Training data file not found: {path}")
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._training_data.extend(data.get("samples", []))
        logger.info(f"Loaded {len(data.get('samples', []))} training samples from {path}")

    def save_training_data(self, path: str | Path):
        """保存训练数据到 JSON"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"samples": self._training_data}, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(self._training_data)} training samples to {path}")

    # ─── 训练 ────────────────────────────────────────

    def train(self,
              epochs: int = 3,
              batch_size: int = 8,
              learning_rate: float = 2e-5,
              warmup_ratio: float = 0.1,
              output_dir: str = "./reranker_model",
              eval_split: float = 0.1) -> dict:
        """
        训练 Cross-Encoder Reranker

        Args:
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            warmup_ratio: 预热比例
            output_dir: 模型输出目录
            eval_split: 验证集比例

        Returns:
            训练结果统计
        """
        if not self._training_data:
            return {"error": "No training data available"}

        try:
            from sentence_transformers import CrossEncoder, InputExample
            from torch.utils.data import DataLoader
            import torch
        except ImportError:
            return {"error": "sentence-transformers and torch required for training"}

        # 准备训练数据
        train_samples = []
        for item in self._training_data:
            query = item["query"]
            for pos_id in item.get("positive", []):
                train_samples.append(InputExample(texts=[query, pos_id], label=1.0))
            for neg_id in item.get("negative", []):
                train_samples.append(InputExample(texts=[query, neg_id], label=0.0))

        if not train_samples:
            return {"error": "No valid training examples"}

        # 划分训练/验证集
        random.shuffle(train_samples)
        split_idx = int(len(train_samples) * (1 - eval_split))
        train_data = train_samples[:split_idx]
        eval_data = train_samples[split_idx:]

        # 创建模型 (从 pretrained 开始)
        model = self.model

        # 训练
        train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

        # 使用 BCE loss (binary cross-entropy for ranking)
        model.fit(
            train_dataloader=train_dataloader,
            epochs=epochs,
            warmup_steps=int(len(train_dataloader) * warmup_ratio),
            output_path=output_dir,
            evaluation_steps=max(1, len(train_dataloader) // 4),
            show_progress_bar=True,
        )

        # 评估
        eval_result = {}
        if eval_data:
            eval_pairs = [(ex.texts[0], ex.texts[1]) for ex in eval_data]
            eval_labels = [ex.label for ex in eval_data]
            predictions = model.predict(eval_pairs)
            # 计算简单准确率
            correct = sum(1 for p, l in zip(predictions, eval_labels)
                         if (p > 0.5) == (l > 0.5))
            eval_result = {
                "eval_accuracy": correct / len(eval_labels),
                "eval_size": len(eval_data),
            }

        result = {
            "status": "success",
            "epochs": epochs,
            "train_size": len(train_data),
            "output_dir": output_dir,
            **eval_result,
        }

        logger.info(f"Reranker training complete: {result}")
        return result

    # ─── LLM 辅助标注 ────────────────────────────────

    def _llm_select_positive(self, query: str,
                              candidates: list[tuple[str, str, float]]) -> Optional[str]:
        """用 LLM 从候选中选择 positive"""
        if not self.llm_client or not candidates:
            return None

        candidate_str = "\n".join(
            f"[{i}] {desc[:200]}"
            for i, (_, desc, _) in enumerate(candidates[:10])
        )

        max_idx = min(9, len(candidates) - 1)
        prompt = f"""给定查询和候选文档，选择最能回答查询的文档编号。

查询: {query}

候选文档:
{candidate_str}

只返回一个数字（0-{max_idx}），表示最相关的文档编号。只返回数字。"""

        try:
            response = self.llm_client.invoke(prompt)
            result_text = response.content.strip() if hasattr(response, "content") else str(response)
            # 提取数字
            import re
            match = re.search(r'\d+', result_text)
            if match:
                idx = int(match.group())
                if 0 <= idx < len(candidates):
                    return candidates[idx][0]
        except Exception as e:
            logger.warning(f"LM positive selection failed: {e}")

        return None

    # ─── 统计 ────────────────────────────────────────

    @property
    def stats(self) -> dict:
        return {
            "total_samples": len(self._training_data),
            "model_name": self.model_name,
            "model_loaded": self._model is not None,
        }

