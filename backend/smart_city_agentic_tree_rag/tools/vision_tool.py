"""
Vision Tool — 图像数据操作

面向图片数据（卫星图、规划图、街景图等）
支持配置的多模态视觉模型。模型或调用失败时直接报错。
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

from .registry import ToolInterface

logger = logging.getLogger(__name__)


class VisionTool(ToolInterface):
    """视觉工具"""

    name = "vision"
    description = "Use the configured multimodal vision API to analyze image data."
    input_contract = {
        "query": "str — 查询意图",
        "pointers": "list[dict] — 数据源指针，包含 path、thumbnail_path",
    }
    output_contract = {
        "summary": "str — 执行结果摘要",
        "data": "any — 执行结果数据",
        "trace": "list[str] — 执行步骤",
    }

    def __init__(self, vision_client: Any):
        self._vision_client = vision_client
        import os
        self._model = os.getenv("VISION_MODEL", "").strip()

    def execute(self, query: str, target: str, pointers: list[dict]) -> dict:
        """执行视觉操作"""
        if self._vision_client is None or not self._model:
            raise RuntimeError("VisionTool requires the configured multimodal vision client.")
        trace = []
        results = []

        for ptr in pointers:
            file_path = ptr.get("path", "")
            if not file_path or not Path(file_path).is_file():
                raise FileNotFoundError(f"Vision source is unavailable: {file_path!r}.")
            results.append(self._process_image(file_path, query, ptr, trace))

        if results:
            summary = self._summarize_results(results, query)
        else:
            raise ValueError("VisionTool received no image pointers.")

        return {
            "summary": summary,
            "conclusion": summary,
            "data": results,
            "tool_used": "vision",
            "trace": trace,
        }

    def _process_image(self, file_path: str, query: str,
                       pointer: dict, trace: list[str]) -> dict:
        """处理单个图片"""
        vlm_description = self._vlm_describe(file_path, query, trace)
        if not vlm_description:
            raise RuntimeError(f"Configured vision model returned an empty description for {file_path}.")
        return {
            "file": file_path,
            "vlm_description": vlm_description,
            "query_focus": query,
        }

    def _vlm_describe(self, file_path: str, query: str,
                      trace: list[str]) -> str:
        """VLM 描述 — 多模态优先"""
        if self._vision_client is None:
            raise RuntimeError("No configured vision client is available.")
        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = Path(file_path).suffix.lower()
        mime_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
        if ext not in mime_types:
            raise ValueError(f"Unsupported image type for configured vision API: {ext!r}.")
        resp = self._vision_client.chat.completions.create(
            model=self._model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_types[ext]};base64," + b64}},
                    {"type": "text", "text": f"请描述这张图片中与以下问题相关的内容: {query}"},
                ],
            }],
            max_tokens=500,
        )
        if not resp.choices or not resp.choices[0].message.content:
            raise RuntimeError("Configured vision API returned no content.")
        desc = resp.choices[0].message.content.strip()
        trace.append(f"VLM({self._model}): {desc[:80]}...")
        return desc

    @staticmethod
    def _summarize_results(results: list[dict], query: str) -> str:
        """汇总结果"""
        summaries = []
        for r in results:
            vlm = r.get("vlm_description", "")
            if vlm:
                summaries.append(f"{r['file']}: {vlm[:150]}")
            else:
                raise ValueError(f"Vision result for {r.get('file')} contains no VLM description.")
        if not summaries:
            raise ValueError("VisionTool received no processed images.")
        return "; ".join(summaries)

