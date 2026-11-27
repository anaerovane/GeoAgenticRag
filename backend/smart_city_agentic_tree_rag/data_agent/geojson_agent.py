"""
GeoJSON Data Agent

处理 GeoJSON/Shapefile 空间数据 → 描述子树
保留 geometry 信息，Geo Tool 在原始数据上执行空间计算
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode

logger = logging.getLogger(__name__)


class GeoJSONAgent(DataAgent):
    """GeoJSON/Shapefile 数据代理"""

    def parse(self, file_path: Path) -> dict:
        """解析 GeoJSON 文件"""
        with open(file_path, "r", encoding="utf-8", errors="strict") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
            raise ValueError(f"Expected a GeoJSON FeatureCollection: {file_path}")

        features = data.get("features", [])
        if not features:
            raise ValueError(f"GeoJSON FeatureCollection contains no features: {file_path}")
        if not isinstance(features, list):
            raise ValueError(f"GeoJSON features must be a list: {file_path}")

        # 几何类型统计
        geometry_types = {}
        property_keys = set()
        property_stats = {}
        bbox = {"min_lat": 90, "max_lat": -90, "min_lng": 180, "max_lng": -180}

        for f in features:
            if not isinstance(f, dict) or f.get("type") != "Feature":
                raise ValueError(f"Invalid GeoJSON feature entry in {file_path}")
            geom = f.get("geometry", {})
            if not isinstance(geom, dict) or not geom.get("type") or "coordinates" not in geom:
                raise ValueError(f"GeoJSON feature has missing or invalid geometry in {file_path}")
            geom_type = geom.get("type", "Unknown")
            geometry_types[geom_type] = geometry_types.get(geom_type, 0) + 1

            props = f.get("properties", {})
            for k, v in props.items():
                property_keys.add(k)
                if k not in property_stats:
                    property_stats[k] = {"unique_values": set(), "sample_values": []}
                if v is not None and len(property_stats[k]["unique_values"]) < 200:
                    property_stats[k]["unique_values"].add(str(v))
                    if len(property_stats[k]["sample_values"]) < 50:
                        property_stats[k]["sample_values"].append(str(v))

            # 更新 bbox
            coords = self._extract_coords(geom)
            for longitude, latitude in coords:
                bbox["min_lat"] = min(bbox["min_lat"], latitude)
                bbox["max_lat"] = max(bbox["max_lat"], latitude)
                bbox["min_lng"] = min(bbox["min_lng"], longitude)
                bbox["max_lng"] = max(bbox["max_lng"], longitude)

        if bbox["min_lat"] == 90 and bbox["max_lat"] == -90:
            raise ValueError(f"GeoJSON contains no coordinate positions: {file_path}")

        # 转换 set → list
        for k in property_stats:
            property_stats[k]["unique_values"] = list(property_stats[k]["unique_values"])[:50]
            property_stats[k]["unique_count"] = len(property_stats[k]["unique_values"])

        return {
            "source_type": "geojson",
            "source_path": str(file_path),
            "schema": {
                "geometry_types": list(geometry_types.keys()),
                "property_keys": list(property_keys),
            },
            "sample_data": features[:5],
            "statistics": {
                "feature_count": len(features),
                "geometry_types": list(geometry_types.keys()),
                "geometry_type_counts": geometry_types,
                "property_keys": list(property_keys),
                "property_stats": {k: {"unique_values_sample": v["sample_values"][:20],
                                      "unique_count": v["unique_count"]}
                                  for k, v in property_stats.items()},
                "bbox": bbox,
            },
        }

    def build_tree(self, data_info: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """构建 GeoJSON 描述子树"""
        source_path = data_info.get("source_path", "")
        filename = Path(source_path).name
        stats = data_info.get("statistics", {})
        schema = data_info.get("schema", {})

        feature_count = stats.get("feature_count", 0)
        geometry_types = stats.get("geometry_types", [])
        property_keys = stats.get("property_keys", [])
        bbox = stats.get("bbox", {})

        # 提取实体值
        entity_values = []
        property_stats = stats.get("property_stats", {})
        for key in property_keys:
            values = property_stats.get(key, {}).get("unique_values_sample", [])
            entity_values.extend([str(v) for v in values[:20]])

        # 生成描述
        gen_result = self.description_generator.generate(data_info)

        root_node_id = self._generate_node_id()

        root_node = DescriptionNode(
            node_id=root_node_id,
            description=gen_result["description"],
            parent_id=parent_node_id,
            pointers=[{
                "type": "geojson",
                "path": source_path,
                "geometry_types": geometry_types,
                "bbox": bbox,
                "feature_count": feature_count,
                "property_keys": property_keys,
            }],
            representation_refs={"text": root_node_id, "geo": root_node_id},
            modality="geo",
            source_file=source_path,
            metadata={
                "source_type": "geojson",
                "feature_count": feature_count,
                "geometry_types": geometry_types,
                "bbox": bbox,
                "entity_values": entity_values,
                "keywords": property_keys,
                "source_ontology": gen_result["source_ontology"],
            },
        )

        # 如果有多种几何类型，为每种几何类型建子节点
        geometry_type_counts = stats.get("geometry_type_counts", {})
        child_nodes = self._build_geometry_type_nodes(
            geometry_type_counts, root_node_id, filename, source_path
        )
        for child in child_nodes:
            child.metadata["source_ontology"] = gen_result["source_ontology"]
            child.metadata["ontology_root_node"] = root_node_id

        return DataAgentResult(
            root_node=root_node,
            child_nodes=child_nodes,
            source_file=source_path,
            modality="geo",
        )

    def _build_geometry_type_nodes(self, geometry_type_counts: dict,
                                    parent_node_id: str,
                                    filename: str,
                                    source_path: str = "") -> list[DescriptionNode]:
        """为不同几何类型构建子节点 — 使用 LLM 生成描述"""
        children = []
        for geom_type, count in geometry_type_counts.items():
            node_id = self._generate_node_id()

            # LLM 生成描述
            if self.description_generator:
                description = self.description_generator.generate_geometry_description(
                    filename, geom_type, count
                )
            else:
                raise ValueError("GeoJSONAgent 需要 description_generator 来生成几何描述")

            child = DescriptionNode(
                node_id=node_id,
                description=description,
                parent_id=parent_node_id,
                pointers=[{
                    "type": "geojson_filter",
                    "path": source_path,
                    "geometry_type": geom_type,
                }],
                representation_refs={"text": node_id},
                modality="text",
                source_file=source_path,
                metadata={"geometry_type": geom_type, "count": count},
            )
            children.append(child)
        return children

    def _get_modality(self) -> str:
        return "geo"

    @staticmethod
    def _extract_coords(geom: dict) -> list[tuple[float, float]]:
        """Validate and return every GeoJSON coordinate position as (lon, lat)."""
        geom_type = geom.get("type")
        if geom_type == "GeometryCollection":
            geometries = geom.get("geometries")
            if not isinstance(geometries, list) or not geometries:
                raise ValueError("GeoJSON GeometryCollection has no geometries")
            return [point for child in geometries for point in GeoJSONAgent._extract_coords(child)]
        if geom_type not in {"Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon"}:
            raise ValueError(f"Unsupported GeoJSON geometry type: {geom_type!r}")

        points: list[tuple[float, float]] = []
        def visit(value):
            if isinstance(value, (list, tuple)) and len(value) >= 2 and all(
                isinstance(part, (int, float)) and not isinstance(part, bool) for part in value[:2]
            ):
                longitude, latitude = float(value[0]), float(value[1])
                if not math.isfinite(longitude) or not math.isfinite(latitude):
                    raise ValueError("GeoJSON coordinate contains a non-finite value")
                if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                    raise ValueError(f"GeoJSON coordinate is outside WGS84 bounds: {(longitude, latitude)}")
                points.append((longitude, latitude))
                return
            if isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        visit(geom.get("coordinates"))
        if not points:
            raise ValueError(f"GeoJSON {geom_type} geometry contains no valid coordinates")
        return points

