"""
HNSW 稠密向量索引 — 优化版

优化:
- hnswlib 优先，自动安装检测
- ef_search 动态调整（精度/速度权衡）
- 批量添加支持
- 自动扩容
- 向量归一化（cosine similarity）
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class HNSWIndex:
    """基于 hnswlib 的稠密向量索引"""

    def __init__(self, dim: int = 512, max_elements: int = 100_000,
                 ef_construction: int = 200, M: int = 16,
                 ef_search: int = 50,
                 persist_path: Optional[str] = None):
        self.dim = dim
        self.max_elements = max_elements
        self.ef_construction = ef_construction
        self.M = M
        self.ef_search = ef_search
        self.persist_path = Path(persist_path) if persist_path else None

        self._index = None
        self._node_ids: list[str] = []
        self._id_to_pos: dict[str, int] = {}
        self._counter = 0
        self._deleted: set[str] = set()

        self._init_index()

    def _init_index(self):
        """初始化 hnswlib 索引"""
        try:
            import hnswlib
        except ImportError as exc:
            raise RuntimeError("HNSW is required; install hnswlib before starting the service.") from exc
        self._index = hnswlib.Index(space='cosine', dim=self.dim)
        self._index.init_index(
            max_elements=self.max_elements,
            ef_construction=self.ef_construction,
            M=self.M,
        )
        self._index.set_ef(self.ef_search)
        logger.info(f"HNSWIndex: hnswlib (dim={self.dim}, max={self.max_elements}, M={self.M}, ef_con={self.ef_construction})")

    def add(self, node_id: str, vector: np.ndarray):
        """增量添加向量"""
        if node_id in self._id_to_pos:
            raise ValueError(f"Duplicate HNSW node ID: {node_id!r}.")
        vector = vector.astype(np.float32)
        if vector.shape != (self.dim,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid HNSW vector for {node_id!r}: expected finite shape ({self.dim},), got {vector.shape}.")
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"HNSW vector for {node_id!r} has zero or invalid norm.")
        vector = vector / norm

        if self._counter >= self.max_elements:
            self._resize_index(self.max_elements * 2)
        self._index.add_items(vector.reshape(1, -1), [self._counter])

        self._node_ids.append(node_id)
        self._id_to_pos[node_id] = self._counter
        self._counter += 1

    def add_batch(self, node_ids: list[str], vectors: np.ndarray):
        """批量添加向量"""
        vectors = vectors.astype(np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(node_ids), self.dim):
            raise ValueError(f"Invalid HNSW batch shape {vectors.shape}; expected ({len(node_ids)}, {self.dim}).")
        if not node_ids or not np.isfinite(vectors).all():
            raise ValueError("HNSW batch must contain IDs and finite vectors.")
        if len(set(node_ids)) != len(node_ids) or any(node_id in self._id_to_pos for node_id in node_ids):
            raise ValueError("HNSW batch contains duplicate node IDs.")
        # 归一化
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("HNSW batch contains zero-norm or invalid vectors.")
        vectors = vectors / norms

        if self._counter + len(node_ids) >= self.max_elements:
            new_max = max(self.max_elements * 2, self._counter + len(node_ids) + 1000)
            self._resize_index(new_max)
        labels = list(range(self._counter, self._counter + len(node_ids)))
        self._index.add_items(vectors, labels)

        for i, node_id in enumerate(node_ids):
            self._node_ids.append(node_id)
            self._id_to_pos[node_id] = self._counter + i
        self._counter += len(node_ids)

    def search(self, query: np.ndarray, top_k: int = 10,
               ef_search: Optional[int] = None) -> list[tuple[str, float]]:
        """检索 Top-K"""
        query = query.astype(np.float32)
        if query.shape != (self.dim,) or not np.isfinite(query).all():
            raise ValueError(f"Invalid HNSW query vector: expected finite shape ({self.dim},), got {query.shape}.")
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("HNSW query vector has zero or invalid norm.")
        query = query / norm

        # 动态调整 ef_search
        if ef_search is not None:
            self._index.set_ef(ef_search)
        k = min(self._counter, top_k + len(self._deleted))
        if k <= 0:
            return []
        labels, distances = self._index.knn_query(query.reshape(1, -1), k=k)
        results = []
        for label, dist in zip(labels[0], distances[0]):
            if label >= len(self._node_ids):
                raise RuntimeError(f"HNSW returned out-of-range label {label}.")
            node_id = self._node_ids[label]
            if node_id in self._deleted:
                continue
            results.append((node_id, float(1.0 - dist)))
            if len(results) == top_k:
                break
        if len(results) < min(top_k, self.size):
            raise RuntimeError(
                f"HNSW returned only {len(results)} live results for top_k={top_k}; index state is inconsistent."
            )
        return results

    def search_batch(self, queries: np.ndarray, top_k: int = 10) -> list[list[tuple[str, float]]]:
        """批量检索"""
        queries = queries.astype(np.float32)
        if queries.ndim != 2 or queries.shape[1] != self.dim or not np.isfinite(queries).all():
            raise ValueError(f"Invalid HNSW query batch shape or values: {queries.shape}.")
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("HNSW query batch contains zero-norm or invalid vectors.")
        queries = queries / norms

        k = min(self._counter, top_k + len(self._deleted))
        if k <= 0:
            return [[] for _ in range(len(queries))]
        labels, distances = self._index.knn_query(queries, k=k)
        all_results = []
        for label_row, dist_row in zip(labels, distances):
            results = []
            for label, dist in zip(label_row, dist_row):
                if label >= len(self._node_ids):
                    raise RuntimeError(f"HNSW returned out-of-range label {label}.")
                node_id = self._node_ids[label]
                if node_id in self._deleted:
                    continue
                results.append((node_id, float(1.0 - dist)))
                if len(results) == top_k:
                    break
            if len(results) < min(top_k, self.size):
                raise RuntimeError(
                    f"HNSW returned only {len(results)} live results for top_k={top_k}; index state is inconsistent."
                )
            all_results.append(results[:top_k])
        return all_results

    def remove(self, node_id: str):
        """标记删除（HNSW 不支持物理删除）"""
        self._deleted.add(node_id)

    def _resize_index(self, new_max: int):
        """扩容索引"""
        self._index.resize_index(new_max)
        self.max_elements = new_max
        logger.info(f"HNSWIndex resized to {new_max}")

    def save(self):
        """持久化"""
        if self.persist_path is None:
            raise RuntimeError("Cannot save HNSW index without a configured persistence path.")
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._index.save_index(str(self.persist_path))
        meta = {
            "node_ids": self._node_ids,
            "id_to_pos": self._id_to_pos,
            "counter": self._counter,
            "deleted": self._deleted,
            "use_hnsw": True,
            "dim": self.dim,
        }
        with open(str(self.persist_path) + ".meta", "wb") as f:
            pickle.dump(meta, f)
        logger.info(f"HNSWIndex saved: {self.persist_path} ({self._counter} items)")

    def load(self):
        """加载"""
        if self.persist_path is None:
            raise RuntimeError("Cannot load HNSW index without a configured persistence path.")
        meta_path = str(self.persist_path) + ".meta"
        if not Path(meta_path).exists():
            raise FileNotFoundError(f"Required HNSW metadata is missing: {meta_path}")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self._node_ids = meta["node_ids"]
        self._id_to_pos = meta["id_to_pos"]
        self._counter = meta["counter"]
        self._deleted = meta.get("deleted", set())
        self.dim = meta.get("dim", self.dim)
        if not meta.get("use_hnsw"):
            raise RuntimeError(f"Persisted index is not HNSW: {self.persist_path}")
        if (len(self._node_ids) != self._counter
                or len(set(self._node_ids)) != len(self._node_ids)
                or self._deleted - set(self._node_ids)
                or self._id_to_pos != {node_id: pos for pos, node_id in enumerate(self._node_ids)}):
            raise RuntimeError(f"Persisted HNSW metadata is inconsistent: {self.persist_path}")
        import hnswlib
        # The native distance space must use the persisted dimension too.
        # Updating only self.dim leaves hnswlib calculating in the old space.
        self._index = hnswlib.Index(space='cosine', dim=self.dim)
        self._index.load_index(str(self.persist_path))
        self._index.set_ef(self.ef_search)
        if self._index.get_current_count() != self._counter:
            raise RuntimeError(
                f"HNSW count mismatch for {self.persist_path}: native="
                f"{self._index.get_current_count()} metadata={self._counter}."
            )
        logger.info(f"HNSWIndex loaded: {self.persist_path} ({self._counter} items)")

    @property
    def size(self) -> int:
        return self._counter - len(self._deleted)

    @property
    def total_size(self) -> int:
        return self._counter

