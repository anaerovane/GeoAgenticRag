"""Data Agent — 多源异构数据接入层"""
from .base import DataAgent, DataAgentResult
from .csv_agent import CSVAgent
from .geojson_agent import GeoJSONAgent
from .pdf_agent import PDFAgent
from .image_agent import ImageAgent
from .registry import AgentRegistry

__all__ = [
    "DataAgent", "DataAgentResult",
    "CSVAgent", "GeoJSONAgent", "PDFAgent", "ImageAgent",
    "AgentRegistry",
]

