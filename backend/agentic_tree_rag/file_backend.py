from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Any

from .models import Modality


class DuckDBCSVBackend:
    """Read-only CSV catalog/profile backend and file-level tree generator."""

    def __init__(self, database: str | Path | None = None):
        try:
            import duckdb
        except ImportError as exc:
            raise RuntimeError("Install the project dependencies with: uv sync") from exc
        self._duckdb = duckdb
        if database is None:
            database = Path.cwd() / ".agentic_tree_rag" / "urban_data.duckdb"
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(database=str(database), read_only=False)

    @staticmethod
    def _quote_identifier(value: str) -> str:
        return '"' + value.replace('"', '""') + '"'

    @staticmethod
    def bind_tree_table(tree: dict[str, Any], table: str) -> dict[str, Any]:
        """Bind model-authored SQL to the measured physical DuckDB table."""
        table_reference = re.compile(r"\bfile_[A-Za-z0-9_]+_[0-9a-fA-F]{8,}\b")

        def bind(node: dict[str, Any]) -> None:
            node["query"] = table_reference.sub(table, node["query"])
            node["target"] = f"duckdb://{table}"
            for child in node["children"]:
                bind(child)

        bind(tree["root"])
        return tree

    def profile_csv(self, path: str | Path) -> dict[str, Any]:
        source = Path(path).expanduser().resolve(strict=True)
        if source.suffix.casefold() != ".csv" or not source.is_file():
            raise ValueError(f"Expected an existing CSV file: {source}")
        source_hash = hashlib.sha256(str(source).casefold().encode("utf-8")).hexdigest()[:8]
        table = "file_" + re.sub(r"[^a-zA-Z0-9_]", "_", source.stem).lower() + "_" + source_hash
        table_sql = self._quote_identifier(table)
        self.connection.execute(
            f"CREATE OR REPLACE TABLE {table_sql} AS "
            "SELECT * FROM read_csv_auto(?, header=true, sample_size=-1, null_padding=true)",
            [str(source)],
        )
        schema_rows = self.connection.execute(f"DESCRIBE SELECT * FROM {table_sql}").fetchall()
        row_count = self.connection.execute(f"SELECT COUNT(*) FROM {table_sql}").fetchone()[0]
        columns: list[dict[str, Any]] = []
        for column_name, column_type, *_ in schema_rows:
            col = self._quote_identifier(column_name)
            stats = self.connection.execute(
                f"SELECT COUNT(*) FILTER (WHERE {col} IS NULL), "
                f"COUNT(DISTINCT {col}) FROM {table_sql}"
            ).fetchone()
            item: dict[str, Any] = {
                "name": column_name,
                "type": column_type,
                "null_count": stats[0],
                "distinct_count": stats[1],
            }
            if column_type.upper().startswith(("VARCHAR", "ENUM", "BOOLEAN")) and stats[1] <= 256:
                item["values"] = [row[0] for row in self.connection.execute(
                    f"SELECT DISTINCT {col} FROM {table_sql} WHERE {col} IS NOT NULL "
                    f"ORDER BY {col}"
                ).fetchall()]
            if column_type.upper().startswith(("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "DECIMAL", "FLOAT", "DOUBLE")):
                item["min"], item["max"] = self.connection.execute(
                    f"SELECT MIN({col}), MAX({col}) FROM {table_sql}"
                ).fetchone()
            columns.append(item)

        primary_key_candidate = None
        for col in columns:
            if col["distinct_count"] == row_count and row_count > 0:
                primary_key_candidate = col["name"]
                break
        coordinate_names = {c["name"].casefold() for c in columns}
        has_xy = any(pair <= coordinate_names for pair in (
            {"x_coord", "y_coord"}, {"longitude", "latitude"}, {"lat", "long"}, {"lat", "lng"}))
        return {
            "file": str(source),
            "file_name": source.name,
            "format": "csv",
            "duckdb_table": table,
            "row_count": row_count,
            "column_count": len(columns),
            "primary_key_candidate": primary_key_candidate,
            "columns": columns,
            "has_coordinate_pair": has_xy,
            "coordinate_reference_system": "unverified" if has_xy else None,
        }

    async def generate_description_tree(self, profile: dict[str, Any], model) -> dict[str, Any]:
        if model is None:
            raise ValueError("A LongCat model is required to generate description trees")
        prompt = {
                "task": "Write a complete, deep file-level description tree. This is a strict structural generation task, not a short summary.",
                "profile": profile,
                "output_schema": {
                    "description": "brief dataset description grounded in the provided profile",
                    "root": {
                        "query": "root retrieval query", "target": "table target",
                        "modality": "text", "children": [{
                            "if": "activation condition", "query": "retrieval query",
                            "target": "table target", "modality": "text|geo",
                            "children": [{
                                "if": "more specific activation condition", "query": "field-level retrieval query",
                                "target": "table target", "modality": "text|geo",
                                "children": [{"if": "leaf gate", "query": "executable retrieval intent",
                                              "target": "table target", "modality": "text|geo", "children": []}]
                            }],
                        }],
                    },
                },
                "rules": [
                    "Return JSON only. Use only columns and observed values in the profile.",
                    f"Every target must be exactly duckdb://{profile['duckdb_table']}; this includes the root and every descendant.",
                    "This is a single-file description. Never generate SQL referring to other_table, other_column, or any unprovided table/field. Missing information must be an explicit stop/missing leaf, not hypothetical executable SQL.",
                    "Keep every node scoped to this one file/table.",
                    "CRITICAL: The tree MUST have at least four edges from root to each normal retrieval leaf (root -> dataset subject -> field/concept group -> concrete field/question -> SQL retrieval leaf). Produce at least 12 nodes total. A one-level or two-level tree is invalid.",
                    "Every branch must progress from dataset subject, to field/concept group, to concrete field and question intent, to executable read-only SQL retrieval intent at a leaf. Do not repeat the same generic query at each level.",
                    "Group fields by meaning inferred cautiously from names and observed examples. For every leaf state the SQL operation or predicate using actual column names; do not invent a semantic fact.",
                    "Inspect all columns. Include schema/coverage, categorical lookup, numeric range/aggregate, identifier lookup and joins only if justified by the profile.",
                    "If a coordinate pair exists, include a geo child whose If condition requires CRS confirmation; the CRS is unverified.",
                    "Do not assume coordinate reference system, measurement units, or facts absent from the profile.",
                    "Include a child for requests that need fields absent from this file; mark it missing and do not fabricate results.",
                    "Every node must have query, target, modality, if (except root), and children. Use an empty children array only at concrete retrieval leaves or explicit stop/missing leaves.",
                ],
            }
        from .source_ontology import ontology_rules, joint_description_schema, validate_ontology
        prompt["output_schema"]["ontology"] = "A FILLED ontology instance, not JSON Schema metadata."
        prompt["output_json_schema"] = joint_description_schema(f"duckdb://{profile['duckdb_table']}")
        prompt["rules"].append("Return an INSTANCE matching output_json_schema. Never copy type/properties/required/allOf schema definitions into ontology.")
        prompt["rules"].extend(ontology_rules())
        raw = await model.decide(json.dumps(prompt, ensure_ascii=False))
        candidate = json.loads(raw)
        if "root" not in candidate and {"query", "children"} <= candidate.keys():
            candidate = {"root": candidate, "description": candidate.get("description", candidate["query"])}
        ontology = validate_ontology(candidate["ontology"], profile, candidate["root"])
        tree = self._validate_tree(candidate, profile)
        tree["ontology"] = ontology
        tree["generation"] = "duckdb_profile+longcat"
        tree["dataset"] = profile
        tree["tree_type"] = "file_description_tree"
        tree["version"] = 3
        return tree

    def _validate_tree(self, candidate: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
        if "root" not in candidate:
            raise ValueError(f"LongCat response missing root; keys={list(candidate)[:8]}")
        root = candidate["root"]
        if not isinstance(root, dict) or not isinstance(root.get("children"), list):
            raise ValueError("Malformed description tree")
        if str(root.get("query", "")).strip().casefold() in {"root retrieval query", "retrieval query", ""}:
            raise ValueError("Model returned a generic placeholder instead of a file-grounded tree")
        allowed = {m.value for m in Modality}
        table_target = f"duckdb://{profile['duckdb_table']}"

        def clean(node: dict[str, Any], is_root: bool = False) -> dict[str, Any]:
            modality = node.get("modality", "text")
            if modality not in allowed:
                modality = "text"
            children = node.get("children", [])
            if not isinstance(children, list):
                raise ValueError("Malformed description tree: children must be a list")
            if not str(node.get("query", "")).strip() or (not is_root and not str(node.get("if", "")).strip()):
                raise ValueError("LongCat returned a node without query/if")
            return {
                "query": str(node["query"]),
                "target": table_target,
                "modality": modality,
                **({"if": str(node["if"])} if not is_root else {}),
                "children": [clean(child) for child in children if isinstance(child, dict)],
            }

        cleaned_root = clean(root, is_root=True)
        if profile["has_coordinate_pair"]:
            spatial_nodes = [n for n in cleaned_root["children"] if n["modality"] == "geo"]
            if not spatial_nodes:
                cleaned_root["children"].append({
                    "if": "用户提出位置、范围、相交或距离问题，且数据 CRS 已确认；本 CSV 画像中的 CRS 尚未验证。",
                    "query": "在坐标系确认后使用 DuckDB Spatial 对坐标字段执行空间查询。",
                    "target": table_target,
                    "modality": "geo",
                    "children": [],
                })
            else:
                for node in spatial_nodes:
                    node["if"] = str(node.get("if", "")) + " CRS 需确认后才准入；当前 CRS 未验证。"
        def depth(node):
            return 1 + max((depth(ch) for ch in node["children"]), default=0)
        if depth(cleaned_root) < 4:
            raise ValueError("LongCat returned a shallow tree; at least 3 levels below root are required")
        return self.bind_tree_table({
            "description": str(candidate.get("description", "CSV dataset description generated by LongCat from its measured schema and profile.")),
            "root": cleaned_root,
        }, profile["duckdb_table"])

    def close(self) -> None:
        self.connection.close()
