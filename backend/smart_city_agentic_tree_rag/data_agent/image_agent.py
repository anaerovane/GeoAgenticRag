"""
Image Data Agent

处理图片/遥感影像 → 描述子树
保留原图 pointer，Vision Tool 在原始图片上执行分析
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode

logger = logging.getLogger(__name__)


class ImageAgent(DataAgent):
    """图片/遥感影像数据代理"""

    def parse(self, file_path: Path) -> dict:
        """解析图片文件"""
        metadata = self._extract_metadata(file_path)

        # Optional enrichments run only when explicitly enabled. If enabled,
        # their configured implementation must complete successfully.
        ocr_text = self._ocr_image(file_path) if os.getenv("IMAGE_OCR_ENABLED", "false").lower() == "true" else ""
        if os.getenv("IMAGE_VLM_ENABLED", "false").lower() != "true":
            raise RuntimeError(
                "Image ingestion requires IMAGE_VLM_ENABLED=true and the configured vision model; "
                "image content descriptions are not inferred from filenames or dimensions."
            )
        vlm_description = self._vlm_describe(file_path, metadata)

        return {
            "source_type": "image",
            "source_path": str(file_path),
            "schema": {
                "format": metadata.get("format", "unknown"),
                "width": metadata.get("width", 0),
                "height": metadata.get("height", 0),
            },
            "sample_data": [],
            "statistics": {
                "width": metadata.get("width", 0),
                "height": metadata.get("height", 0),
                "format": metadata.get("format", "unknown"),
                "file_size": metadata.get("file_size", 0),
                "ocr_text": ocr_text,
                "vlm_description": vlm_description,
                "coverage_area": self._extract_coverage_area(file_path, metadata),
            },
        }

    def build_tree(self, data_info: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """构建图片描述子树"""
        source_path = data_info.get("source_path", "")
        filename = Path(source_path).name
        stats = data_info.get("statistics", {})

        width = stats.get("width", "?")
        height = stats.get("height", "?")
        vlm_description = stats.get("vlm_description", "")
        coverage_area = stats.get("coverage_area", "")

        # 生成描述
        gen_result = self.description_generator.generate(data_info)

        node_id = self._generate_node_id()
        root_node = DescriptionNode(
            node_id=node_id,
            description=gen_result["description"],
            parent_id=parent_node_id,
            pointers=[{
                "type": "image",
                "path": source_path,
                "width": width,
                "height": height,
                "format": stats.get("format", "unknown"),
                "coverage_area": coverage_area,
            }],
            representation_refs={"text": node_id, "image": node_id},
            modality="text",
            source_file=source_path,
            metadata={
                "source_type": "image",
                "width": width,
                "height": height,
                "coverage_area": coverage_area,
                "vlm_description": vlm_description,
                "entity_values": gen_result.get("entity_values", []),
                "keywords": gen_result.get("keywords", []),
            },
        )

        return DataAgentResult(
            root_node=root_node,
            child_nodes=[],
            source_file=source_path,
            modality="image",
        )

    def _get_modality(self) -> str:
        return "image"

    # ─── 工具方法 ────────────────────────────────────────────────

    @staticmethod
    def _extract_metadata(file_path: Path) -> dict:
        """提取图片元数据"""
        metadata = {"file_size": file_path.stat().st_size}
        from PIL import Image
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            metadata.update({
                "format": img.format,
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
            })
        if not metadata["width"] or not metadata["height"]:
            raise ValueError(f"Image has invalid dimensions: {file_path}")
        return metadata

    @staticmethod
    def _ocr_image(file_path: Path) -> str:
        """OCR 提取文字"""
        import pytesseract
        from PIL import Image
        with Image.open(file_path) as img:
            text = pytesseract.image_to_string(img)
        return text.strip()[:500]

    @staticmethod
    def _vlm_describe(file_path: Path, metadata: dict) -> str:
        """VLM 生成图片描述"""
        from ..llm.vision import vision_subagent
        result = vision_subagent.process_image(image_path=file_path, context="auto")
        if not result.description.strip():
            raise ValueError(f"Configured vision model returned an empty description: {file_path}")
        return result.description[:300]

    @staticmethod
    def _extract_coverage_area(file_path: Path, metadata: dict) -> str:
        """提取覆盖区域（从文件名或元数据推断）"""
        return ""

