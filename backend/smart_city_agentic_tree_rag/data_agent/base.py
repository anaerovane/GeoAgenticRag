"""
Data Agent 基类

每个 Data Agent 负责一种数据类型的解析和描述树构建
输出: DataAgentResult（包含子树的所有节点）
"""
from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

import numpy as np

from ..storage.database import DescriptionNode
from ..llm.description_generator import DescriptionGenerator

logger = logging.getLogger(__name__)


@dataclass
class DataAgentResult:
    """Data Agent 处理结果 — 一棵子树"""
    root_node: DescriptionNode
    child_nodes: list[DescriptionNode] = field(default_factory=list)
    source_file: str = ""
    modality: str = "text"

    @property
    def all_nodes(self) -> list[DescriptionNode]:
        return [self.root_node] + self.child_nodes


class DataAgent(ABC):
    """Data Agent 基类"""

    def __init__(self, description_generator: Optional[DescriptionGenerator] = None,
                 embedding_service: Optional[Any] = None):
        if description_generator is None:
            raise ValueError(
                f"{self.__class__.__name__} requires the configured DescriptionGenerator; "
                "synthetic fallback descriptions are disabled."
            )
        self.description_generator = description_generator
        self.embedding_service = embedding_service

    def process(self, file_path: str | Path,
                parent_node_id: Optional[str] = None) -> DataAgentResult:
        """
        处理数据文件 → 构建描述子树

        Args:
            file_path: 数据文件路径
            parent_node_id: 父节点 ID（用于插入树中）

        Returns:
            DataAgentResult 包含子树所有节点
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"[{self.__class__.__name__}] Processing: {file_path.name}")

        # 1. 解析数据
        data_info = self.parse(file_path)

        # 2. 构建子树
        result = self.build_tree(data_info, parent_node_id)

        logger.info(
            f"[{self.__class__.__name__}] {file_path.name} → "
            f"{len(result.all_nodes)} nodes, root={result.root_node.node_id}"
        )
        return result

    @abstractmethod
    def parse(self, file_path: Path) -> dict:
        """
        解析数据文件 → 结构化信息

        Returns:
            {
                "source_type": str,
                "source_path": str,
                "schema": dict,
                "sample_data": list,
                "statistics": dict,
                "content": any,  # 原始内容（可选）
            }
        """
        ...

    def build_tree(self, data_info: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """
        根据解析结果构建描述子树

        默认实现: 单层（根节点 + 可选子节点）
        子类可以重写以构建多层结构
        """
        source_path = data_info.get("source_path", "")
        source_type = data_info.get("source_type", "unknown")
        filename = Path(source_path).name

        # 生成根节点描述
        gen_result = self.description_generator.generate(data_info)

        root_node_id = f"node_{uuid.uuid4().hex[:12]}"

        root_node = DescriptionNode(
            node_id=root_node_id,
            description=gen_result["description"],
            parent_id=parent_node_id,
            pointers=[{
                "type": source_type,
                "path": str(source_path),
                "entities": gen_result.get("entity_values", []),
            }],
            representation_refs={"text": root_node_id},
            modality=self._get_modality(),
            source_file=str(source_path),
            metadata={
                "source_type": source_type,
                "entity_values": gen_result.get("entity_values", []),
                "keywords": gen_result.get("keywords", []),
            },
        )

        # 如果有子结构，生成子节点
        child_nodes = self._build_child_nodes(data_info, root_node_id)

        return DataAgentResult(
            root_node=root_node,
            child_nodes=child_nodes,
            source_file=str(source_path),
            modality=self._get_modality(),
        )

    def _build_child_nodes(self, data_info: dict,
                           parent_node_id: str) -> list[DescriptionNode]:
        """构建子节点 — 子类重写"""
        return []

    @abstractmethod
    def _get_modality(self) -> str:
        """返回该 Agent 对应的模态"""
        ...

    @staticmethod
    def _generate_node_id() -> str:
        return f"node_{uuid.uuid4().hex[:12]}"

