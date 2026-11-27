"""
Agent Registry — 根据文件类型自动分发到对应的 Data Agent
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from .csv_agent import CSVAgent
from .geojson_agent import GeoJSONAgent
from .gis_agent import GISAgent
from .pdf_agent import PDFAgent
from .image_agent import ImageAgent
from .text_agent import TextAgent
from ..llm.description_generator import DescriptionGenerator

logger = logging.getLogger(__name__)


class AgentRegistry:
    """Data Agent 注册中心"""

    # 文件扩展名 → Agent 类
    AGENT_MAP = {
        ".csv": CSVAgent,
        ".tsv": CSVAgent,
        ".geojson": GeoJSONAgent,
        ".shp": GISAgent,
        ".gpkg": GISAgent,
        ".gml": GISAgent,
        ".kml": GISAgent,
        ".gpx": GISAgent,
        ".zip": GISAgent,
        ".vrt": GISAgent,
        ".tif": GISAgent,
        ".tiff": GISAgent,
        ".json": GeoJSONAgent,
        ".txt": TextAgent,
        ".md": TextAgent,
        ".log": TextAgent,
        ".pdf": PDFAgent,
        ".png": ImageAgent,
        ".jpg": ImageAgent,
        ".jpeg": ImageAgent,
        ".bmp": ImageAgent,
        ".gif": ImageAgent,
    }

    def __init__(self, description_generator: Optional[DescriptionGenerator] = None,
                 embedding_service=None):
        self.description_generator = description_generator
        self.embedding_service = embedding_service
        self._agent_cache: dict[str, DataAgent] = {}

    def register(self, extension: str, agent_class: type[DataAgent]):
        """注册新的 Agent 类型"""
        self.AGENT_MAP[extension.lower()] = agent_class

    def get_agent(self, file_path: str | Path) -> Optional[DataAgent]:
        """根据文件路径获取对应的 Agent"""
        ext = Path(file_path).suffix.lower()
        agent_class = self.AGENT_MAP.get(ext)
        if agent_class is None:
            raise ValueError(f"No DataAgent is configured for file extension {ext!r} ({file_path}).")

        # 缓存 Agent 实例
        if ext not in self._agent_cache:
            self._agent_cache[ext] = agent_class(
                description_generator=self.description_generator,
                embedding_service=self.embedding_service,
            )
        return self._agent_cache[ext]

    def process_file(self, file_path: str | Path,
                     parent_node_id: Optional[str] = None) -> Optional[DataAgentResult]:
        """处理单个文件"""
        agent = self.get_agent(file_path)
        if agent is None:
            return None
        return agent.process(file_path, parent_node_id)

    def process_batch(self, file_paths: list[str | Path],
                      parent_node_id: Optional[str] = None) -> list[DataAgentResult]:
        """批量处理文件"""
        results = []
        for fp in file_paths:
            result = self.process_file(fp, parent_node_id)
            if result is None:
                raise RuntimeError(f"DataAgent returned no result for {fp}.")
            results.append(result)
        return results

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """返回所有支持的文件扩展名"""
        return list(cls.AGENT_MAP.keys())

