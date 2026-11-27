"""
Description Tree — 数据侧核心

整合存储层 + 索引注册 + Data Agent
提供统一的接口: 插入文件、检索、增量更新
"""
from __future__ import annotations

import logging
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from ..storage.database import DescriptionTreeStore, DescriptionNode
from ..retrieval.index_registry import IndexRegistry
from ..data_agent.registry import AgentRegistry
from ..data_agent.spatial_schema import coordinate_columns
from ..data_agent.base import DataAgentResult
from ..llm.description_generator import DescriptionGenerator

logger = logging.getLogger(__name__)


class DescriptionTree:
    """描述树 — 数据侧核心入口"""

    def __init__(self, db_path: str = "description_tree.db",
                 index_dir: str = "./indices",
                 embedding_service=None,
                 llm_client=None,
                 reranker=None):
        # 存储层
        self.store = DescriptionTreeStore(db_path=db_path)

        # 索引层 (含 Cross-Encoder 精排)
        self.index_registry = IndexRegistry(persist_dir=index_dir, reranker=reranker)

        # 描述生成器
        self.description_generator = DescriptionGenerator(
            llm_client=llm_client,
            embedding_service=embedding_service,
        )

        # Data Agent 注册中心
        self.agent_registry = AgentRegistry(
            description_generator=self.description_generator,
            embedding_service=embedding_service,
        )

        # Embedding 服务
        self.embedding_service = embedding_service

        logger.info("DescriptionTree initialized")

    def ingest_file(self, file_path: str | Path,
                    parent_node_id: Optional[str] = None) -> Optional[DataAgentResult]:
        """
        摄入单个文件 → 构建描述子树 → 存储 + 索引

        Args:
            file_path: 数据文件路径
            parent_node_id: 父节点 ID（可选）

        Returns:
            DataAgentResult
        """
        file_path = Path(file_path)

        # 1. 通过 Agent 处理文件
        result = self.agent_registry.process_file(file_path, parent_node_id)
        if result is None:
            raise RuntimeError(f"No configured DataAgent can process file: {file_path}")

        # 2. 存储节点
        for node in result.all_nodes:
            self.store.insert_node(node)

        # 3. 注册到索引
        for node in result.all_nodes:
            representations = {}
            for modality, ref_node_id in node.representation_refs.items():
                emb = self._get_embedding_for_node(node, modality)
                if emb is not None:
                    representations[modality] = emb

            if representations:
                self.index_registry.add_node(
                    node_id=node.node_id,
                    description=node.description,
                    representations=representations,
                )

        logger.info(
            f"Ingested: {file_path.name} → {len(result.all_nodes)} nodes"
        )
        return result

    def ingest_directory(self, dir_path: str | Path,
                         recursive: bool = True) -> list[DataAgentResult]:
        """摄入整个目录"""
        dir_path = Path(dir_path)
        results = []

        pattern = "**/*" if recursive else "*"
        for fp in dir_path.glob(pattern):
            if fp.is_file():
                result = self.ingest_file(fp)
                if result is None:
                    raise RuntimeError(f"DataAgent returned no result for {fp}.")
                results.append(result)

        logger.info(f"Directory ingested: {dir_path} → {len(results)} files")
        return results

    def search(self, query: Optional[str] = None,
               query_embedding: Optional[np.ndarray] = None,
               modality: str = "text",
               top_k: int = 10) -> list[tuple[DescriptionNode, float]]:
        """
        检索 Description Tree

        Args:
            query: 文本查询（BM25 + HNSW）
            query_embedding: 向量查询（HNSW）
            modality: 检索模态
            top_k: 返回数量

        Returns:
            [(DescriptionNode, score), ...]
        """
        # 通过索引检索
        index_results = self.index_registry.search(
            query=query,
            query_embedding=query_embedding,
            modality=modality,
            top_k=top_k,
        )

        # 通过 node_id 获取完整节点
        nodes_with_scores = []
        for node_id, score in index_results:
            node = self.store.get_node(node_id)
            if node is None:
                raise LookupError(f"Retrieval index returned Description Tree node {node_id!r}, but it is absent from storage.")
            nodes_with_scores.append((node, score))

        return nodes_with_scores

    def flat_search(self, query: Optional[str] = None,
                    query_embedding: Optional[np.ndarray] = None,
                    modality: str = "text",
                    top_k: int = 5,
                    scope_node_ids: Optional[set[str]] = None) -> list[tuple[DescriptionNode, float]]:
        """
        扁平检索 — 对所有节点直接做 HNSW + BM25 + Reranker

        不分层、不缩小范围，所有节点一视同仁参与检索。
        可选 scope_node_ids 用于限定搜索范围（由 AddAgent 规划）。

        Args:
            query: 文本查询
            query_embedding: 向量查询
            modality: 检索模态
            top_k: 返回数量
            scope_node_ids: 可选，限定只搜索这些节点ID

        Returns:
            [(DescriptionNode, score), ...]
        """
        # 全局 HNSW + BM25 + Reranker
        fetch_k = top_k * 4 if scope_node_ids else top_k * 2
        index_results = self.index_registry.search(
            query=query,
            query_embedding=query_embedding,
            modality=modality,
            top_k=fetch_k,
        )

        # 组装结果，可选按 scope 过滤
        results = []
        for node_id, score in index_results:
            if scope_node_ids and node_id not in scope_node_ids:
                continue
            node = self.store.get_node(node_id)
            if node is None:
                raise LookupError(f"Retrieval index returned Description Tree node {node_id!r}, but it is absent from storage.")
            results.append((node, score))
            if len(results) >= top_k:
                break

        return results

    def hierarchical_search(self, query: Optional[str] = None,
                            query_embedding: Optional[np.ndarray] = None,
                            modality: str = "text",
                            top_k: int = 5,
                            max_depth: int = 3,
                            children_per_level: int = 3) -> list[tuple[DescriptionNode, float, list[str]]]:
        """
        兼容旧接口 — 直接调用 flat_search
        """
        results = self.flat_search(
            query=query,
            query_embedding=query_embedding,
            modality=modality,
            top_k=top_k,
        )
        return [(node, score, [node.node_id]) for node, score in results]

    def get_node(self, node_id: str) -> Optional[DescriptionNode]:
        """获取节点"""
        return self.store.get_node(node_id)

    def get_children(self, node_id: str) -> list[DescriptionNode]:
        """获取子节点"""
        return self.store.get_children(node_id)

    def get_tree_structure(self, root_node_id: Optional[str] = None) -> dict:
        """获取树结构（用于可视化）"""
        if root_node_id:
            root = self.store.get_node(root_node_id)
            if root is None:
                raise KeyError(f"Description Tree node does not exist: {root_node_id!r}.")
            return self._build_tree_dict(root)
        else:
            roots = self.store.get_root_nodes()
            return {
                "roots": [self._build_tree_dict(r) for r in roots]
            }

    def _build_tree_dict(self, node: DescriptionNode) -> dict:
        """递归构建树结构"""
        children = self.store.get_children(node.node_id)
        return {
            "node_id": node.node_id,
            "description": node.description[:100],
            "modality": node.modality,
            "source_file": node.source_file,
            "children": [self._build_tree_dict(c) for c in children],
        }

    def _get_embedding_for_node(self, node: DescriptionNode,
                                modality: str = "text") -> Optional[np.ndarray]:
        """Encode each representation with its matching modality encoder."""
        if self.embedding_service:
            if modality == "image":
                image_path = next((p.get("path") for p in node.pointers
                                   if p.get("type") == "image" and p.get("path")), None)
                if not image_path:
                    raise ValueError(f"Image node {node.node_id} has no image source pointer.")
                if not hasattr(self.embedding_service, "encode_image"):
                    raise RuntimeError("Configured embedding service does not support image vectors.")
                return self.embedding_service.encode_image(image_path).astype(np.float32)
            if modality == "geo":
                return self.embedding_service.encode_one(
                    self._geo_representation_text(node)
                ).astype(np.float32)
            return self.embedding_service.encode_one(node.description).astype(np.float32)
        raise RuntimeError("Description Tree ingestion requires the configured embedding service.")

    @staticmethod
    def _geo_representation_text(node: DescriptionNode) -> str:
        """Serialize GIS-specific metadata into the existing text embedding space."""
        metadata = node.metadata or {}
        pointers = node.pointers or []
        parts = ["Geospatial representation", node.description]
        for key in (
            "crs", "bounds", "bbox", "resolution", "geometry_types", "coordinate_columns",
            "geometry_type_counts", "property_keys", "feature_count", "band_count",
        ):
            value = metadata.get(key)
            if value not in (None, "", [], {}):
                parts.append(f"{key}: {value}")
        for pointer in pointers:
            for key in (
                "layer", "archive_member", "crs", "bounds", "bbox", "resolution",
                "geometry_types", "property_keys", "fields", "schema", "coordinate_columns",
                "feature_count", "band_count",
            ):
                value = pointer.get(key)
                if value not in (None, "", [], {}):
                    parts.append(f"{key}: {value}")
        for layer in metadata.get("layers", []):
            parts.append(
                f"layer={layer.get('name')}; features={layer.get('feature_count')}; "
                f"geometry={layer.get('geometry_types')}; fields={list(layer.get('fields', {}))}; "
                f"crs={layer.get('crs')}; bounds={layer.get('bounds')}"
            )
        for band in metadata.get("bands", []):
            parts.append(
                f"raster_band={band.get('index')}; description={band.get('description')}; "
                f"dtype={band.get('dtype')}; tags={band.get('tags')}; "
                f"statistics={band.get('statistics')}"
            )
        return "\n".join(parts)

    def rebuild_spatial_csv_index(self) -> dict:
        """Explicitly build geo HNSW entries for trees backed by coordinate CSVs.

        Only roots whose source schema contains a latitude/longitude pair establish
        a spatial source. Their descendants inherit that source's coordinates as
        representation context. This repairs old persisted trees without silently
        changing indexes during normal service startup.
        """
        nodes = self.store.get_all_nodes()
        roots_by_source = {}
        for node in nodes:
            if node.parent_id is not None:
                continue
            for pointer in node.pointers or []:
                path_text = pointer.get("path")
                if pointer.get("type") != "csv" or not path_text:
                    continue
                source = Path(path_text)
                if source.suffix.casefold() not in {".csv", ".tsv"}:
                    continue
                if not source.is_file():
                    raise FileNotFoundError(f"Spatial CSV source is unavailable: {source}")
                columns = list((pointer.get("schema") or {}).keys())
                if not columns:
                    delimiter = "\t" if source.suffix.casefold() == ".tsv" else ","
                    with source.open("r", encoding="utf-8-sig", newline="") as stream:
                        columns = next(csv.reader(stream, delimiter=delimiter), [])
                coordinates = coordinate_columns(columns)
                if coordinates:
                    roots_by_source[str(source.resolve())] = coordinates

        eligible = []
        vectors = {}
        for node in nodes:
            source = str(Path(node.source_file).resolve()) if node.source_file else ""
            coordinates = roots_by_source.get(source)
            if not coordinates or not node.description.strip():
                continue
            node.representation_refs = {**(node.representation_refs or {}), "geo": node.node_id}
            node.metadata = {**(node.metadata or {}), "coordinate_columns": coordinates}
            for pointer in node.pointers or []:
                path_text = pointer.get("path")
                if path_text and str(Path(path_text).resolve()) == source:
                    pointer["coordinate_columns"] = coordinates
            self.store.update_node_representations(node)
            vectors[node.node_id] = self._get_embedding_for_node(node, "geo")
            eligible.append(node)

        if not vectors:
            raise RuntimeError("No coordinate-backed CSV description nodes were found for geo HNSW repair.")
        self.index_registry.replace_modality("geo", vectors)
        expected = {node.node_id for node in eligible}
        coverage = self.index_registry.validate_node_coverage(
            {"geo": expected},
            {node.node_id for node in nodes if node.description.strip()},
        )
        self.index_registry.save()
        return {"spatial_sources": len(roots_by_source), "geo_nodes": len(eligible),
                "geo_index_size": coverage["geo"], "coordinate_columns": roots_by_source}

    def delete_file(self, source_file: str):
        """删除文件对应的所有节点"""
        nodes = self.store.get_nodes_by_source(source_file)
        for node in nodes:
            if node.parent_id is None:
                self.store.delete_node(node.node_id)
            self.index_registry.remove_node(node.node_id)

    def save(self):
        """持久化"""
        self.index_registry.save()

    def load(self):
        """加载"""
        self.index_registry.load()
        nodes = self.store.get_all_nodes()
        self.index_registry.set_descriptions({node.node_id: node.description for node in nodes})
        all_ids = {node.node_id for node in nodes}
        expected_nodes = {
            modality: {node.node_id for node in nodes
                       if modality in (node.representation_refs or {})}
            for modality in ("text", "geo", "image")
        }
        expected_nodes["text"] |= {node.node_id for node in nodes if node.modality != "image"}
        expected_text_ids = {node.node_id for node in nodes if node.description.strip()}
        coverage = self.index_registry.validate_node_coverage(expected_nodes, expected_text_ids)
        logger.info("Validated persisted index coverage: %s; descriptions=%d", coverage, len(all_ids))

    @property
    def stats(self) -> dict:
        return {
            "total_nodes": self.store.count_nodes(),
            "total_communities": len(self.store.get_all_communities()),
            "index_stats": self.index_registry.stats,
        }

    def close(self):
        self.store.close()

