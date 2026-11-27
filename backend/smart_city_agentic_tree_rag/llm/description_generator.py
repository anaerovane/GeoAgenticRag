"""
Description Generator — 用 LLM 为数据源生成面向检索的描述

核心思想:
- 不是生成"摘要"，而是生成"能被查询匹配上"的文本
- 包含语义描述（给 HNSW）+ 实体值（给 BM25）
- 支持多模态 LLM（视觉描述）
- 所有描述必须由 LLM 生成，无启发式回退
- 输出英文（query 全是英文，BM25 需要同语言匹配）
"""
from __future__ import annotations

import logging
import json
import hashlib
from pathlib import Path
from typing import Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


class DescriptionGenerator:
    """数据描述生成器 — 纯 LLM，无启发式回退，英文输出"""

    def __init__(self, llm_client: Optional[Any] = None,
                 embedding_service: Optional[Any] = None):
        if llm_client is None:
            raise ValueError("DescriptionGenerator 必须提供 llm_client，不允许启发式回退")
        self.llm = llm_client
        self.embedding_service = embedding_service

    def generate(self, data_info: dict) -> dict:
        source_type = data_info.get("source_type", "unknown")

        if source_type in {"csv", "tsv"}:
            return self._generate_csv_description(data_info)
        elif source_type == "geojson":
            return self._generate_geojson_description(data_info)
        elif source_type == "pdf":
            return self._generate_pdf_description(data_info)
        elif source_type == "image":
            return self._generate_image_description(data_info)
        else:
            return self._generate_generic_description(data_info)

    def _generate_csv_description(self, data_info: dict) -> dict:
        schema = data_info.get("schema", {})
        stats = data_info.get("statistics", {})
        sample = data_info.get("sample_data", [])
        filename = data_info.get("source_path", "").split("/")[-1]

        headers = schema.get("columns", [])
        num_rows = stats.get("row_count", 0)
        entity_columns = self._find_entity_columns(schema, stats)
        entity_values = []
        for col in entity_columns:
            values = stats.get("column_stats", {}).get(col, {}).get("unique_values_sample", [])
            entity_values.extend([str(v) for v in values[:50]])

        profile = {"file": data_info["source_path"], "format": data_info.get("source_type", "csv"),
            "row_count": num_rows, "sample_data": sample, "coordinate_reference_system": "unverified",
            "columns": [{"name": name, "type": stats.get("column_stats", {}).get(name, {}).get("type", "unknown"),
                         "values": (stats.get("column_stats", {}).get(name, {}).get("ontology_values")
                                    or stats.get("column_stats", {}).get(name, {}).get("unique_values_sample", []))}
                        for name in headers]}
        description, ontology = self._generate_description_and_ontology(profile)

        embedding = None
        if self.embedding_service:
            embedding = self.embedding_service.encode_one(description).astype(np.float32)

        return {
            "description": description,
            "entity_values": entity_values,
            "keywords": headers + entity_columns,
            "embedding": embedding,
            "source_ontology": ontology,
        }

    def _generate_geojson_description(self, data_info: dict) -> dict:
        stats = data_info.get("statistics", {})
        filename = data_info.get("source_path", "").split("/")[-1]

        feature_count = stats.get("feature_count", 0)
        geometry_types = stats.get("geometry_types", [])
        property_keys = stats.get("property_keys", [])
        bbox = stats.get("bbox", {})

        entity_values = []
        for key in property_keys[:5]:
            values = stats.get("property_stats", {}).get(key, {}).get("unique_values_sample", [])
            entity_values.extend([str(v) for v in values[:30]])

        profile = {"file": data_info["source_path"], "format": "geojson", "feature_count": feature_count,
            "geometry_types": geometry_types, "coordinate_reference_system": "unverified",
            "columns": [{"name": key, "values": stats.get("property_stats", {}).get(key, {}).get("unique_values_sample", [])}
                        for key in property_keys]}
        description, ontology = self._generate_description_and_ontology(profile)

        embedding = None
        if self.embedding_service:
            embedding = self.embedding_service.encode_one(description).astype(np.float32)

        return {
            "description": description,
            "entity_values": entity_values,
            "keywords": property_keys + geometry_types,
            "embedding": embedding,
            "source_ontology": ontology,
        }

    def _generate_description_and_ontology(self, profile: dict) -> tuple[str, dict]:
        """One configured-model call produces the retrieval description and domain model."""
        from agentic_tree_rag.source_ontology import ontology_schema, ontology_rules, validate_ontology
        from agentic_tree_rag.domain_ontology import serialize_domain
        from ..llm_mode import invoke_llm, QUERY_MODE
        schema = {"type": "object", "additionalProperties": False,
            "properties": {"description": {"type": "string", "minLength": 1}, "ontology": ontology_schema()},
            "required": ["description", "ontology"]}
        source = Path(profile["file"])
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        from jsonschema import validate
        feedback = None
        for attempt in range(1, 4):
            prompt_data = {"task": "Generate an English retrieval description and a grounded proposed geographic/domain ontology together for this source. This ingestion stage has a root-only description; bind root only. Keep the partial model concise: at most 12 concepts and 6 relation definitions, selecting representative observed categories and their useful abstract parents.",
                "profile": profile, "rules": ontology_rules(), "output_json_schema": schema}
            if feedback:
                prompt_data["previous_output_error"] = feedback
                prompt_data["correction_instruction"] = "Regenerate the complete JSON object from scratch. Follow the declared schema and ontology rules exactly; do not add unsupported fields, kinds, requirements, categories, CRS facts, or repairs."
            prompt = json.dumps(prompt_data, ensure_ascii=False)
            token = QUERY_MODE.set("fast")
            try:
                response = invoke_llm(self.llm, prompt, max_tokens=8192, _thinking_policy="disabled",
                    response_format={"type": "json_schema", "json_schema": {
                        "name": "description_with_domain_ontology", "strict": True, "schema": schema}})
            finally:
                QUERY_MODE.reset(token)
            try:
                if (getattr(response, "response_metadata", {}) or {}).get("finish_reason") == "length":
                    raise ValueError("Description/domain ontology generation reached its token limit.")
                payload = json.loads(response.content)
                # LongCat occasionally emits the intuitive but invalid
                # ``conceptids`` spelling for a strict-schema
                # ``description_bindings`` item. Normalize that one known
                # key typo at the model-output boundary; no ontology values or
                # source evidence are inferred or changed.
                ontology_payload = payload.get("ontology", {})
                domain = ontology_payload.get("domain_ontology", {}) if isinstance(ontology_payload, dict) else {}
                bindings = domain.get("description_bindings", []) if isinstance(domain, dict) else []
                if isinstance(bindings, list):
                    for binding in bindings:
                        if not isinstance(binding, dict) or "conceptids" not in binding:
                            continue
                        alias_value = binding.pop("conceptids")
                        if "concept_ids" in binding and binding["concept_ids"] != alias_value:
                            raise ValueError("Conflicting conceptids and concept_ids values in ontology binding.")
                        binding["concept_ids"] = alias_value
                validate(payload, schema)
                if not payload["description"].strip():
                    raise ValueError("Description/domain ontology response has an empty description.")
                ontology = validate_ontology(payload["ontology"], profile, {"children": []})
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                feedback = f"{type(exc).__name__}: {str(exc)[:1800]}"
                logger.warning("Joint description/ontology output failed validation (attempt %s/3); requesting a corrected full output: %s",
                               attempt, feedback)
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            raise ValueError("Source changed during joint description/domain ontology generation.")
        return payload["description"], {"version": 2, "status": "proposed_domain_ontology",
            "generation": "joint_description_and_domain_ontology", "source_sha256": source_hash,
            "mapping": ontology, "rdf_trig": serialize_domain(ontology, source_hash)}

    def _generate_pdf_description(self, data_info: dict) -> dict:
        stats = data_info.get("statistics", {})
        filename = data_info.get("source_path", "").split("/")[-1]

        section_count = stats.get("section_count", 0)
        sections = stats.get("sections", [])
        total_chars = stats.get("total_chars", 0)

        entity_values = [s.get("heading", "") for s in sections[:20]] if sections else []

        prompt = (
            f"Generate a retrieval-optimized description in English ONLY (within 100 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: document topic, key entities, coverage.\n\n"
            f"Document: {filename}\n"
            f"Sections: {', '.join([s.get('heading','') for s in sections[:10]])}\n"
            f"Total chars: {total_chars}\n\n"
            f"Description:"
        )
        description = self._safe_invoke(prompt)

        embedding = None
        if self.embedding_service:
            embedding = self.embedding_service.encode_one(description).astype(np.float32)

        return {
            "description": description,
            "entity_values": entity_values,
            "keywords": [s.get("heading", "") for s in sections] if sections else [],
            "embedding": embedding,
        }

    def _generate_image_description(self, data_info: dict) -> dict:
        stats = data_info.get("statistics", {})
        filename = data_info.get("source_path", "").split("/")[-1]
        width = stats.get("width", "?")
        height = stats.get("height", "?")
        coverage_area = stats.get("coverage_area", "")
        vlm_description = data_info.get("vlm_description", "")

        prompt = (
            f"Generate a retrieval-optimized description in English ONLY (within 80 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: image content, geographic location, visible features.\n\n"
            f"Filename: {filename}\n"
            f"Size: {width}x{height}\n"
            f"Area: {coverage_area}\n"
            f"Visual content: {vlm_description[:300]}\n\n"
            f"Description:"
        )
        description = self._safe_invoke(prompt)

        embedding = None
        if self.embedding_service:
            embedding = self.embedding_service.encode_one(description).astype(np.float32)

        return {
            "description": description,
            "entity_values": [coverage_area] if coverage_area else [],
            "keywords": ["image", "remote_sensing", coverage_area],
            "embedding": embedding,
        }

    def generate_column_description(self, filename: str, column: str,
                                     values_sample: list[str],
                                     unique_count: int) -> str:
        """为 CSV 列生成 LLM 描述（英文）"""
        prompt = (
            f"Generate a retrieval-optimized description for this data column in English ONLY (within 60 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: column meaning, typical values, query use case.\n\n"
            f"File: {filename}\n"
            f"Column: {column}\n"
            f"Unique values: {unique_count}\n"
            f"Sample values: {', '.join(str(v) for v in values_sample[:20])}\n\n"
            f"Description:"
        )
        return self._safe_invoke(prompt)

    def generate_geometry_description(self, filename: str, geom_type: str,
                                       count: int) -> str:
        """为几何类型子节点生成 LLM 描述（英文）"""
        prompt = (
            f"Generate a retrieval-optimized description for this geometry subset in English ONLY (within 50 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: geometry type, count, query use case.\n\n"
            f"File: {filename}\n"
            f"Geometry: {geom_type}\n"
            f"Features: {count}\n\n"
            f"Description:"
        )
        return self._safe_invoke(prompt)

    def _generate_generic_description(self, data_info: dict) -> dict:
        filename = data_info.get("source_path", "").split("/")[-1]
        source_type = data_info.get("source_type", "unknown")

        prompt = (
            f"Generate a retrieval-optimized description in English ONLY (within 60 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"File: {filename}\n"
            f"Type: {source_type}\n\n"
            f"Description:"
        )
        description = self._safe_invoke(prompt)

        embedding = None
        if self.embedding_service:
            embedding = self.embedding_service.encode_one(description).astype(np.float32)

        return {
            "description": description,
            "entity_values": [],
            "keywords": [],
            "embedding": embedding,
        }

    # ─── LLM 方法 ──────────────────────────────────────────────

    def _llm_generate_csv_description(self, filename: str, headers: list[str],
                                       num_rows: int, entity_columns: list[str],
                                       entity_values: list[str],
                                       sample: list[dict]) -> str:
        prompt = (
            f"Generate a retrieval-optimized description in English ONLY (within 80 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: 1) what data it contains 2) key entity values 3) natural language\n\n"
            f"File: {filename}\n"
            f"Columns: {', '.join(headers[:15])}\n"
            f"Rows: {num_rows}\n"
            f"Entity columns: {', '.join(entity_columns)}\n"
            f"Entity values: {', '.join(entity_values[:30])}\n"
            f"Sample: {str(sample[:3])[:200]}\n\n"
            f"Description:"
        )
        return self._safe_invoke(prompt)

    def _llm_generate_geojson_description(self, filename: str, feature_count: int,
                                          geometry_types: list[str],
                                          property_keys: list[str],
                                          entity_values: list[str],
                                          bbox: dict) -> str:
        lat_range = f"{bbox.get('min_lat', 0):.2f}-{bbox.get('max_lat', 0):.2f}"
        lng_range = f"{bbox.get('min_lng', 0):.2f}-{bbox.get('max_lng', 0):.2f}"
        prompt = (
            f"Generate a retrieval-optimized description in English ONLY (within 80 words).\n"
            f"CRITICAL: Output MUST be 100% English. Do NOT include any Chinese characters.\n"
            f"Requirements: 1) data content 2) key place names/entities 3) coverage area in natural language\n\n"
            f"File: {filename}\n"
            f"Features: {feature_count}\n"
            f"Geometry: {', '.join(geometry_types)}\n"
            f"Properties: {', '.join(property_keys[:10])}\n"
            f"Entity values: {', '.join(entity_values[:20])}\n"
            f"Coordinates: lat {lat_range}, lng {lng_range}\n\n"
            f"Description:"
        )
        return self._safe_invoke(prompt)

    # ─── 工具方法 ──────────────────────────────────────────────

    def _safe_invoke(self, prompt: str) -> str:
        """调用唯一配置的 LLM 一次；失败或空响应立即上报。"""
        response = self.llm.invoke(prompt)
        desc = response.content.strip() if hasattr(response, "content") else str(response).strip()
        if not desc:
            raise ValueError("Configured LLM returned an empty description.")
        return desc

    @staticmethod
    def _find_entity_columns(schema: dict, stats: dict) -> list[str]:
        """识别实体列（高基数、可枚举的列）"""
        entity_cols = []
        column_stats = stats.get("column_stats", {})
        for col, col_stats in column_stats.items():
            unique_count = col_stats.get("unique_count", 0)
            total_count = col_stats.get("total_count", 1)
            if 2 <= unique_count <= 1000 and unique_count / max(total_count, 1) < 0.5:
                entity_cols.append(col)
        return entity_cols[:5]

