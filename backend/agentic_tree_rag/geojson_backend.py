from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import ijson

from .models import Modality


class GeoJSONBackend:
    """Stream GeoJSON features and ask LongCat for one tree per real file."""

    @staticmethod
    def profile_geojson(path: str | Path) -> dict[str, Any]:
        source = Path(path).expanduser().resolve(strict=True)
        if source.suffix.casefold() != ".geojson" or not source.is_file():
            raise ValueError(f"Expected an existing GeoJSON file: {source}")

        geometry_types: Counter[str] = Counter()
        fields: dict[str, dict[str, Any]] = {}
        bounds = [None, None, None, None]
        feature_count = 0
        has_geometry = 0

        def visit_coordinates(value: Any) -> None:
            if isinstance(value, (list, tuple)) and len(value) >= 2 and all(
                isinstance(item, (int, float)) for item in value[:2]
            ):
                x, y = float(value[0]), float(value[1])
                bounds[0] = x if bounds[0] is None else min(bounds[0], x)
                bounds[1] = y if bounds[1] is None else min(bounds[1], y)
                bounds[2] = x if bounds[2] is None else max(bounds[2], x)
                bounds[3] = y if bounds[3] is None else max(bounds[3], y)
            elif isinstance(value, (list, tuple)):
                for part in value:
                    visit_coordinates(part)

        with source.open("rb") as stream:
            for feature in ijson.items(stream, "features.item", use_float=True):
                feature_count += 1
                geometry = feature.get("geometry") or {}
                if geometry:
                    has_geometry += 1
                    geometry_types[str(geometry.get("type", "Unknown"))] += 1
                    visit_coordinates(geometry.get("coordinates"))
                    for member in geometry.get("geometries", []):
                        geometry_types[str(member.get("type", "Unknown"))] += 1
                        visit_coordinates(member.get("coordinates"))
                for name, value in (feature.get("properties") or {}).items():
                    item = fields.setdefault(name, {"name": name, "present_count": 0,
                                                    "null_count": 0, "types": Counter(),
                                                    "examples": [], "distinct_sample": set()})
                    item["present_count"] += 1
                    if value is None:
                        item["null_count"] += 1
                        continue
                    item["types"][type(value).__name__] += 1
                    rendered = str(value)
                    if len(item["examples"]) < 3 and rendered not in item["examples"]:
                        item["examples"].append(rendered[:120])
                    if len(item["distinct_sample"]) < 33:
                        item["distinct_sample"].add(rendered[:120])

        if feature_count == 0:
            raise ValueError(f"No features found in GeoJSON FeatureCollection: {source}")
        columns = []
        for item in fields.values():
            columns.append({
                "name": item["name"],
                "present_count": item["present_count"],
                "null_count": item["null_count"],
                "types": dict(item["types"]),
                "examples": item["examples"],
                "distinct_sample_count": min(len(item["distinct_sample"]), 33),
            })
        return {
            "file": str(source), "file_name": source.name, "format": "geojson",
            "file_bytes": source.stat().st_size,
            "file_id": hashlib.sha256(str(source).casefold().encode("utf-8")).hexdigest()[:12],
            "feature_count": feature_count,
            "geometry_feature_count": has_geometry,
            "geometry_types": dict(geometry_types),
            "observed_coordinate_bounds": bounds if bounds[0] is not None else None,
            "coordinate_reference_system": "unverified",
            "property_count": len(columns), "properties": columns,
        }

    @staticmethod
    async def generate_description_tree(profile: dict[str, Any], model) -> dict[str, Any]:
        if model is None:
            raise ValueError("A LongCat model is required to generate description trees")
        prompt = {
            "task": "LongCat: write a deep file-level GeoJSON description tree from the measured profile.",
            "profile": profile,
            "output_schema": {
                "description": "grounded description",
                "root": {"query": "file-level retrieval purpose", "target": "this GeoJSON file",
                         "modality": "geo", "children": [{
                             "if": "activation condition", "query": "concept group", "target": "this file",
                             "modality": "geo|text", "children": [{
                                 "if": "narrower condition", "query": "specific property or spatial intent",
                                 "target": "this file", "modality": "geo|text", "children": [{
                                     "if": "SQL execution condition", "query": "read-only DuckDB Spatial SQL using ST_Read",
                                     "target": "this file", "modality": "geo|text", "children": []
                                 }]
                             }]
                         }]},
            },
            "rules": [
                "Return one JSON object only. Use this file's observed property names, sample values, geometry types and counts; do not invent fields or facts.",
                "At least four nodes must exist on a normal root-to-leaf path. Produce multiple branches for property filtering, counts/grouping, and geometry filtering when those operations make sense.",
                "Every node has query, target, modality, children, and an if gate except the root. Leaves have children: [].",
                "For a SQL leaf, write executable read-only DuckDB Spatial SQL against ST_Read('<exact path from profile.file>'), with real property names. Do not use a made-up database table.",
                "CRS is unverified: every distance, area, buffer or metric spatial branch must require CRS confirmation in its if gate. Do not claim observed coordinate bounds prove CRS or units.",
                "Include a missing-information branch if a requested field is absent, without fabricating data.",
            ],
        }
        from .source_ontology import ontology_rules, joint_description_schema, validate_ontology
        prompt["output_schema"]["ontology"] = "A FILLED ontology instance, not JSON Schema metadata."
        prompt["output_json_schema"] = joint_description_schema("geojson://" + Path(profile["file"]).as_posix())
        prompt["rules"].append("Return an INSTANCE matching output_json_schema. Never copy type/properties/required/allOf schema definitions into ontology.")
        prompt["rules"].extend(ontology_rules())
        raw = await model.decide(json.dumps(prompt, ensure_ascii=False))
        candidate = json.loads(raw)
        ontology = validate_ontology(candidate["ontology"], profile, candidate["root"])
        if "root" not in candidate and {"query", "children"} <= candidate.keys():
            candidate = {"root": candidate, "description": candidate.get("description", candidate["query"])}
        if "root" not in candidate:
            raise ValueError(f"LongCat response missing root; keys={list(candidate)[:8]}")
        root = candidate["root"]
        if not isinstance(root, dict):
            raise ValueError("LongCat did not return a root node")
        target = "geojson://" + Path(profile["file"]).as_posix()
        allowed = {m.value for m in Modality}

        def clean(node: dict[str, Any], is_root: bool = False) -> dict[str, Any]:
            if not isinstance(node, dict) or not str(node.get("query", "")).strip():
                raise ValueError("LongCat returned an incomplete node")
            if not is_root and not str(node.get("if", "")).strip():
                raise ValueError("LongCat returned a node without an if gate")
            children = node.get("children")
            if not isinstance(children, list):
                raise ValueError("LongCat returned a node without a children list")
            modality = node.get("modality")
            if modality in {"geo+text", "text+geo", "geo|text", "text|geo"}:
                modality = Modality.MULTIMODAL.value
            if modality not in allowed:
                raise ValueError(f"LongCat returned unsupported modality: {modality}")
            return {
                "query": str(node["query"]), "target": target, "modality": modality,
                **({"if": str(node["if"])} if not is_root else {}),
                "children": [clean(child) for child in children],
            }

        cleaned = clean(root, is_root=True)

        def depth(node: dict[str, Any]) -> int:
            return 1 + max((depth(child) for child in node["children"]), default=0)

        if depth(cleaned) < 4:
            raise ValueError("LongCat returned a shallow GeoJSON tree")
        return {"description": str(candidate.get("description", "")), "root": cleaned,
                "generation": "geojson_profile+longcat", "dataset": profile,
                "tree_type": "file_description_tree", "version": 3, "ontology": ontology}
