"""
Community Detector — 顶层社区发现（小合并）

借鉴 GraphRAG 的社区发现思路:
- 对根节点的 embedding 做聚类
- 每个聚类生成一个社区父节点
- 增量更新：新节点加入时分配到最相似的社区
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

import numpy as np

from ..storage.database import DescriptionTreeStore, DescriptionNode

logger = logging.getLogger(__name__)


class CommunityDetector:
    """社区发现器 — 对根节点做聚类合并"""

    def __init__(self, store: DescriptionTreeStore,
                 similarity_threshold: float = 0.7):
        self.store = store
        self.similarity_threshold = similarity_threshold

    def detect_communities(self, force: bool = False) -> list[dict]:
        """
        对所有根节点执行社区发现

        Args:
            force: 强制重新计算（否则只在新增节点时增量更新）

        Returns:
            社区列表
        """
        # 获取所有无社区归属的根节点
        all_roots = self.store.get_root_nodes()
        unassigned = [n for n in all_roots if n.community_id is None]

        if not unassigned and not force:
            return self.store.get_all_communities()

        if not unassigned:
            return self.store.get_all_communities()

        # 提取 embedding
        root_embeddings = []
        root_nodes = []
        for node in all_roots:
            emb = self._get_node_embedding(node)
            if emb is not None:
                root_embeddings.append(emb)
                root_nodes.append(node)

        if len(root_embeddings) < 2:
            return self.store.get_all_communities()

        # 相似度矩阵
        embeddings_matrix = np.array(root_embeddings)
        similarities = embeddings_matrix @ embeddings_matrix.T

        # 简单贪心聚类
        communities = self._greedy_cluster(root_nodes, similarities)

        # 存储社区
        for comm in communities:
            self.store.insert_community(
                community_id=comm["community_id"],
                name=comm["name"],
                description=comm["description"],
                member_node_ids=comm["member_node_ids"],
            )

        logger.info(f"Community detection: {len(communities)} communities from {len(root_nodes)} roots")
        return self.store.get_all_communities()

    def assign_to_community(self, node: DescriptionNode) -> Optional[str]:
        """
        将新节点分配到最相似的社区

        Returns:
            community_id 或 None
        """
        node_emb = self._get_node_embedding(node)
        if node_emb is None:
            return None

        communities = self.store.get_all_communities()
        if not communities:
            return None

        best_community = None
        best_similarity = 0.0

        for comm in communities:
            if comm["centroid_embedding"] is None:
                continue
            centroid = np.frombuffer(comm["centroid_embedding"], dtype=np.float32)
            sim = float(node_emb @ centroid / (np.linalg.norm(node_emb) * np.linalg.norm(centroid) + 1e-8))
            if sim > best_similarity:
                best_similarity = sim
                best_community = comm["community_id"]

        if best_similarity >= self.similarity_threshold:
            return best_community
        return None

    def _greedy_cluster(self, nodes: list[DescriptionNode],
                        similarities: np.ndarray) -> list[dict]:
        """贪心聚类"""
        n = len(nodes)
        assigned = [False] * n
        communities = []

        for i in range(n):
            if assigned[i]:
                continue

            # 找到所有和节点 i 相似的未分配节点
            members = [i]
            assigned[i] = True
            for j in range(i + 1, n):
                if not assigned[j] and similarities[i][j] >= self.similarity_threshold:
                    members.append(j)
                    assigned[j] = True

            # 创建社区
            community_id = f"comm_{uuid.uuid4().hex[:8]}"
            member_nodes = [nodes[m] for m in members]
            member_ids = [n.node_id for n in member_nodes]

            # 生成社区名称和描述
            name = self._generate_community_name(member_nodes)
            description = self._generate_community_description(member_nodes)

            communities.append({
                "community_id": community_id,
                "name": name,
                "description": description,
                "member_node_ids": member_ids,
                "nodes": member_nodes,
            })

        return communities

    @staticmethod
    def _generate_community_name(nodes: list[DescriptionNode]) -> str:
        """生成社区名称"""
        # 简单策略：取前几个节点的描述中的关键词
        keywords = []
        for node in nodes[:3]:
            desc = node.description
            # 提取前几个关键词
            words = desc.replace(":", " ").replace("，", " ").replace(",", " ").split()
            keywords.extend(words[:3])
        return "_".join(keywords[:5]) if keywords else "未命名社区"

    @staticmethod
    def _generate_community_description(nodes: list[DescriptionNode]) -> str:
        """生成社区描述"""
        sources = [n.source_file for n in nodes if n.source_file]
        desc = f"包含 {len(nodes)} 个数据源"
        if sources:
            desc += f": {', '.join(sources[:5])}"
        return desc

    @staticmethod
    def _get_node_embedding(node: DescriptionNode) -> Optional[np.ndarray]:
        """从 metadata 中获取 embedding（如果有存储）"""
        # embedding 在索引中，不在节点存储中
        # 这里返回 None，实际检索时通过索引
        return None

