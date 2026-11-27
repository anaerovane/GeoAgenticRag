"""
CSV Data Agent — 改进版

处理 CSV/TSV/Excel/Parquet → 描述子树
- 自动编码检测
- 类型推断 (数值/分类/文本/地理)
- 实体列识别 (高基数)
- 统计摘要
- 根节点 + 实体列子节点
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode
from .spatial_schema import coordinate_columns
from ..llm.description_generator import DescriptionGenerator

logger = logging.getLogger(__name__)


class CSVAgent(DataAgent):
    """CSV/TSV/Excel/Parquet 数据代理"""

    def __init__(self, description_generator: Optional[DescriptionGenerator] = None,
                 embedding_service=None):
        super().__init__(description_generator, embedding_service)

    def parse(self, file_path: Path) -> dict:
        """解析 CSV/TSV，固定使用严格 UTF-8（可带 BOM），错误原样上报。"""
        file_path = Path(file_path)
        if file_path.suffix.lower() not in {".csv", ".tsv"}:
            raise ValueError(
                f"CSVAgent parses only .csv and .tsv; {file_path.suffix.lower()!r} requires its own parser."
            )
        delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
        with open(file_path, "r", encoding="utf-8-sig", errors="strict", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter, strict=True)
            headers = reader.fieldnames or []
            if not headers or any(not str(name).strip() for name in headers):
                raise ValueError(f"CSV/TSV has missing or blank column headers: {file_path}")
            if len(set(headers)) != len(headers):
                raise ValueError(f"CSV/TSV contains duplicate column headers: {file_path}")
            rows = list(reader)
        if not rows:
            raise ValueError(f"CSV/TSV contains a header but no data rows: {file_path}")
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"CSV/TSV contains rows whose field count does not match the header: {file_path}")

        # 列统计
        column_stats = {}
        for col in headers:
            values = [r.get(col, "") for r in rows if r.get(col, "").strip()]
            unique_values = set(values)
            unique_count = len(unique_values)

            # 类型推断
            col_type = self._infer_type(values)

            column_stats[col] = {
                "unique_count": unique_count,
                "total_count": len(values),
                "type": col_type,
                "null_count": len(rows) - len(values),
                "unique_values_sample": list(unique_values)[:20],
                "ontology_values": sorted(unique_values) if unique_count <= 256 else [],
                "min": min(values) if values and col_type == "numeric" else None,
                "max": max(values) if values and col_type == "numeric" else None,
                "mean": self._safe_mean(values) if col_type == "numeric" else None,
            }

        return {
                "source_type": "csv" if delimiter == "," else "tsv",
            "source_path": str(file_path),
            "schema": {
                "columns": headers,
                "column_count": len(headers),
                "row_count": len(rows),
            },
            "sample_data": rows[:5],
            "statistics": {
                "row_count": len(rows),
                "column_count": len(headers),
                "encoding": "utf-8-sig",
                "column_stats": column_stats,
            },
        }

    def build_tree(self, parse_result: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        """构建描述子树"""
        source_path = parse_result.get("source_path", "")
        filename = Path(source_path).name if source_path else "unknown"
        stats = parse_result.get("statistics", {})
        schema = parse_result.get("schema", {})
        spatial_columns = coordinate_columns(schema.get("columns", []))

        # 生成根节点描述
        gen_result = self.description_generator.generate(parse_result)

        root_pointers = [{
            "type": "csv",
            "path": source_path,
            "entities": gen_result.get("entity_values", []),
            "schema": {col: s.get("type", "unknown") for col, s in stats.get("column_stats", {}).items()},
            "coordinate_columns": spatial_columns,
        }]

        root_representations = {"text": gen_result["description"]}
        if spatial_columns:
            root_representations["geo"] = gen_result["description"]

        root_node = DescriptionNode(
            node_id=self._generate_node_id(),
            description=gen_result["description"],
            parent_id=parent_node_id,
            pointers=root_pointers,
            representation_refs=root_representations,
            modality="text",
            source_file=source_path,
            metadata={
                "entity_values": gen_result.get("entity_values", []),
                "keywords": gen_result.get("keywords", []),
                "file_type": "csv",
                "row_count": stats.get("row_count", 0),
                "column_count": stats.get("column_count", 0),
                "coordinate_columns": spatial_columns,
                "source_ontology": gen_result["source_ontology"],
            },
        )

        # 为实体列创建子节点
        child_nodes = self._build_entity_column_nodes(
            stats.get("column_stats", {}),
            root_node.node_id,
            filename,
            source_path,
            spatial_columns,
        )

        root_node.children_ids = [c.node_id for c in child_nodes]
        for child in child_nodes:
            child.metadata["source_ontology"] = gen_result["source_ontology"]
            child.metadata["ontology_root_node"] = root_node.node_id

        return DataAgentResult(
            root_node=root_node,
            child_nodes=child_nodes,
            source_file=source_path,
            modality="text",
        )

    def _build_entity_column_nodes(self, column_stats: dict,
                                    parent_node_id: str,
                                    filename: str,
                                    source_path: str = "",
                                    spatial_columns: list[str] | None = None) -> list[DescriptionNode]:
        """为实体列构建子节点 — 使用 LLM 生成描述"""
        children = []

        # 识别实体列 (高基数但不是唯一标识)
        entity_cols = []
        for col, col_stats in column_stats.items():
            unique_count = col_stats.get("unique_count", 0)
            total_count = col_stats.get("total_count", 1)
            col_type = col_stats.get("type", "text")

            # 实体列条件: 2-1000 唯一值, 不是唯一标识, 不是纯数值
            if (2 <= unique_count <= 1000
                    and unique_count / max(total_count, 1) < 0.5
                    and col_type != "numeric"):
                entity_cols.append((col, col_stats))

        # 最多 5 个实体列
        for col, col_stats in entity_cols:
            unique_values = col_stats.get("unique_values_sample", [])
            unique_count = col_stats.get("unique_count", 0)

            # LLM 生成描述
            if self.description_generator:
                description = self.description_generator.generate_column_description(
                    filename, col, unique_values, unique_count
                )
            else:
                raise ValueError("CSVAgent 需要 description_generator 来生成列描述")

            node_id = self._generate_node_id()
            child = DescriptionNode(
                node_id=node_id,
                description=description,
                parent_id=parent_node_id,
                pointers=[{
                    "type": "csv_column",
                    "path": source_path,
                    "column": col,
                    "values": unique_values,
                    "coordinate_columns": spatial_columns or [],
                }],
                representation_refs={
                    "text": description,
                    **({"geo": node_id} if spatial_columns else {}),
                },
                modality="text",
                source_file=source_path,
                metadata={
                    "column": col,
                    "unique_count": unique_count,
                    "values_sample": unique_values,
                },
            )
            children.append(child)

        return children

    def _get_modality(self) -> str:
        return "text"

    @staticmethod
    def _infer_type(values: list[str]) -> str:
        """推断列类型"""
        if not values:
            return "empty"

        # 尝试数值
        numeric_count = 0
        for v in values[:50]:
            try:
                float(v)
                numeric_count += 1
            except ValueError:
                pass

        if numeric_count > len(values[:50]) * 0.8:
            return "numeric"

        # 检查是否是坐标
        if all(CSVAgent._is_coord(v) for v in values[:10] if v):
            return "geo"

        # 分类/文本
        unique_ratio = len(set(values)) / max(len(values), 1)
        if unique_ratio < 0.1:
            return "categorical"
        return "text"

    @staticmethod
    def _is_coord(value: str) -> bool:
        try:
            f = float(value)
            return -180 <= f <= 180
        except ValueError:
            return False

    @staticmethod
    def _safe_mean(values: list[str]) -> Optional[float]:
        try:
            nums = [float(v) for v in values if v]
            return sum(nums) / len(nums) if nums else None
        except ValueError:
            return None

