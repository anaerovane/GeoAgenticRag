"""
Text Agent — 纯文本文件 (.txt, .md, .log) 的 Data Agent

每个文本文件 → 一棵子树:
- 根节点: 文件整体描述
- 子节点: 段落/章节（如果可识别）
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode
from ..llm.description_generator import DescriptionGenerator

logger = logging.getLogger(__name__)


class TextAgent(DataAgent):
    """纯文本 Data Agent"""

    def __init__(self, description_generator: Optional[DescriptionGenerator] = None,
                 embedding_service=None):
        super().__init__(description_generator, embedding_service)

    def _get_modality(self) -> str:
        return "text"

    def parse(self, file_path: str | Path) -> dict:
        """解析文本文件"""
        file_path = Path(file_path)

        with open(file_path, "r", encoding="utf-8-sig", errors="strict") as f:
            content = f.read()
        if not content.strip():
            raise ValueError(f"Text file is empty: {file_path}")

        # 分段
        paragraphs = self._split_paragraphs(content)

        return {
            "content": content,
            "paragraphs": paragraphs,
            "paragraph_count": len(paragraphs),
            "total_length": len(content),
            "source_path": str(file_path),
        }

    def build_tree(self, parse_result: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """构建描述子树"""
        source_path = parse_result.get("source_path", "")
        filename = Path(source_path).name if source_path else "unknown"
        paragraphs = parse_result.get("paragraphs", [])
        content = parse_result.get("content", "")

        # 根节点: 文件整体描述
        root_description = self.description_generator.generate({
            "source_type": "text",
            "source_path": source_path,
            "statistics": {
                "paragraph_count": len(paragraphs),
                "total_length": len(content),
                "content_preview": content[:500],
            },
        })

        root_pointers = [{
            "type": "text",
            "path": source_path,
            "format": "txt",
        }]

        root_node = DescriptionNode(
            node_id=self._generate_node_id(),
            description=root_description["description"],
            parent_id=parent_node_id,
            pointers=root_pointers,
            representation_refs={"text": root_description["description"]},
            modality="text",
            source_file=source_path,
            metadata={
                "entity_values": root_description.get("entity_values", []),
                "keywords": root_description.get("keywords", []),
                "file_type": "text",
            },
        )

        child_nodes = []

        # 子节点: 每个段落
        for i, para in enumerate(paragraphs):
            if len(para.strip()) < 20:
                continue

            # 截断过长的段落
            para_desc = para.strip()[:300]

            child = DescriptionNode(
                node_id=self._generate_node_id(),
                description=para_desc,
                parent_id=root_node.node_id,
                pointers=[{
                    "type": "text_paragraph",
                    "path": source_path,
                    "paragraph_index": i,
                }],
                representation_refs={"text": para_desc},
                modality="text",
                source_file=source_path,
                metadata={"paragraph_index": i},
            )
            child_nodes.append(child)

        root_node.children_ids = [c.node_id for c in child_nodes]

        return DataAgentResult(
            root_node=root_node,
            child_nodes=child_nodes,
            source_file=source_path,
            modality="text",
        )

    @staticmethod
    def _split_paragraphs(content: str) -> list[str]:
        """分段"""
        # 按空行分段
        paragraphs = content.split("\n\n")
        result = []
        for p in paragraphs:
            p = p.strip()
            if len(p) > 10:
                result.append(p)

        # 如果分段太少，按行分割
        if len(result) < 3:
            lines = content.split("\n")
            current = []
            for line in lines:
                line = line.strip()
                if line:
                    current.append(line)
                elif current:
                    result.append(" ".join(current))
                    current = []
            if current:
                result.append(" ".join(current))

        return result

