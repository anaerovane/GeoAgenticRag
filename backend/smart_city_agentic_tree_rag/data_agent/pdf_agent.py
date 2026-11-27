"""
PDF Data Agent — MinerU 转 markdown → 按章节切分 → LLM 生成描述
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode

logger = logging.getLogger(__name__)


class PDFAgent(DataAgent):
    """PDF/Word 文档数据代理 — MinerU + LLM"""

    def parse(self, file_path: Path) -> dict:
        """解析 PDF: MinerU 提取 markdown → 按章节切分"""
        markdown = self._extract_markdown(file_path)

        if not markdown:
            raise ValueError(f"Configured PDF parser returned no extracted text: {file_path}")

        sections = self._split_by_headings(markdown)
        if not sections:
            raise ValueError(f"PDF extraction produced no non-empty sections: {file_path}")

        return {
            "source_type": "pdf",
            "source_path": str(file_path),
            "schema": {
                "sections": [s["heading"] for s in sections],
            },
            "sample_data": [{"heading": s["heading"], "content": s["content"][:200]} for s in sections[:5]],
            "statistics": {
                "section_count": len(sections),
                "sections": sections,
                "total_chars": len(markdown),
            },
        }

    def build_tree(self, data_info: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """构建 PDF 描述子树"""
        source_path = data_info.get("source_path", "")
        filename = Path(source_path).name
        stats = data_info.get("statistics", {})
        sections = stats.get("sections", [])

        # 生成根节点描述
        gen_result = self.description_generator.generate(data_info) if self.description_generator else None
        if gen_result is None:
            raise ValueError("PDFAgent 需要 description_generator")

        root_node_id = self._generate_node_id()

        root_node = DescriptionNode(
            node_id=root_node_id,
            description=gen_result["description"],
            parent_id=parent_node_id,
            pointers=[{
                "type": "pdf",
                "path": source_path,
                "section_count": len(sections),
            }],
            representation_refs={"text": root_node_id},
            modality="text",
            source_file=source_path,
            metadata={
                "source_type": "pdf",
                "section_count": len(sections),
                "entity_values": gen_result.get("entity_values", []),
                "keywords": gen_result.get("keywords", []),
            },
        )

        # 为每个章节建子节点
        child_nodes = self._build_section_nodes(
            sections, root_node_id, filename, source_path
        )

        return DataAgentResult(
            root_node=root_node,
            child_nodes=child_nodes,
            source_file=source_path,
            modality="text",
        )

    def _build_section_nodes(self, sections: list[dict],
                              parent_node_id: str,
                              filename: str,
                              source_path: str = "") -> list[DescriptionNode]:
        """为章节构建子节点 — LLM 生成描述"""
        children = []
        for i, section in enumerate(sections):
            node_id = self._generate_node_id()
            heading = section.get("heading", f"第{i+1}节")
            content_preview = section.get("content", "")[:300]

            if self.description_generator:
                prompt = (
                    f"Generate a retrieval-optimized description (max 80 words) for this document section.\n"
                    f"Requirements: State the section topic, key entities, and likely query use cases. "
                    f"ALL output MUST be in English.\n\n"
                    f"Document: {filename}\n"
                    f"Section heading: {heading}\n"
                    f"Content preview: {content_preview}\n\n"
                    f"Description:"
                )
                description = self.description_generator._safe_invoke(prompt)
            else:
                raise ValueError("PDFAgent 需要 description_generator")

            child = DescriptionNode(
                node_id=node_id,
                description=description,
                parent_id=parent_node_id,
                pointers=[{
                    "type": "pdf_section",
                    "path": source_path,
                    "section_name": heading,
                }],
                representation_refs={"text": node_id},
                modality="text",
                source_file=source_path,
                metadata={"section": heading, "section_index": i},
            )
            children.append(child)
        return children

    def _get_modality(self) -> str:
        return "text"

    # ─── MinerU 提取 ────────────────────────────────────────────

    def _extract_markdown(self, file_path: Path) -> str:
        """用 MinerU API 提取 PDF → markdown"""
        api_key = os.getenv("MINERU_API_KEY", "")
        if not api_key:
            raise RuntimeError("PDF ingestion requires configured MINERU_API_KEY")

        from ..llm.mineru import MinerUClient
        client = MinerUClient(api_key=api_key)
        result = client.extract_file(file_path, model_version="pipeline")
        if not result or not result.markdown:
            raise ValueError(f"MinerU returned no extracted text for PDF: {file_path}")
        logger.info("MinerU extraction succeeded: %s (%s chars)", file_path.name, len(result.markdown))
        return result.markdown

    @staticmethod
    def _split_by_headings(markdown: str) -> list[dict]:
        """按 markdown 标题切分"""
        sections = []
        current_heading = "文档开头"
        current_content = []

        for line in markdown.split("\n"):
            if re.match(r"^#{1,3}\s+", line):
                if current_content:
                    sections.append({
                        "heading": current_heading,
                        "content": "\n".join(current_content).strip(),
                    })
                current_heading = line.lstrip("#").strip()
                current_content = []
            else:
                current_content.append(line)

        if current_content:
            sections.append({
                "heading": current_heading,
                "content": "\n".join(current_content).strip(),
            })

        return [s for s in sections if s["content"].strip()]

