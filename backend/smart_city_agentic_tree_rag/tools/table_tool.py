"""
Table Tool — 表格数据操作

面向原始 CSV/Excel 数据
支持 filter、project、aggregate、join、统计等
"""
from __future__ import annotations

import logging
import json
import re
import os
import unicodedata
from pathlib import Path
from typing import Any

from .registry import ToolInterface

logger = logging.getLogger(__name__)


class TableTool(ToolInterface):
    """表格工具"""

    name = "table"
    description = "对 CSV/Excel 表格数据进行筛选、聚合、统计、对比等操作"
    input_contract = {
        "query": "str — 查询意图",
        "pointers": "list[dict] — 数据源指针，包含 path、entities、schema",
    }
    output_contract = {
        "summary": "str — 执行结果摘要",
        "data": "any — 执行结果数据",
        "trace": "list[str] — 执行步骤",
    }

    def prepare_prediction_input(self, query: str, target: str,
                                 pointers: list[dict]) -> dict:
        """Load and conservatively join retrieved CSV tables for a model call.

        Relations are inferred from observed key overlap and cardinality; this
        method has no dataset, city, or column-name allowlist. It returns an
        in-memory payload and never writes source or intermediate files.
        """
        import csv
        import hashlib

        tables = []
        seen_paths, seen_content = set(), set()
        if not pointers:
            raise ValueError("TabICL data preparation received no source pointers.")
        for pointer in pointers:
            path = str(pointer.get("path", ""))
            if not path or Path(path).suffix.lower() not in {".csv", ".tsv"}:
                raise ValueError(f"TabICL received an unsupported table source: {path!r}.")
            file_path = Path(path)
            if not file_path.is_file():
                raise FileNotFoundError(f"Prediction table is unavailable: {file_path}.")
            canonical = str(file_path.resolve())
            if canonical in seen_paths:
                tables.append({"path": canonical, "duplicate_of": canonical})
                continue
            seen_paths.add(canonical)
            digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if digest in seen_content:
                tables.append({"path": canonical, "duplicate_sha256": digest})
                continue
            seen_content.add(digest)
            delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
            with file_path.open("r", encoding="utf-8-sig", errors="strict", newline="") as stream:
                reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
                headers = list(reader.fieldnames or [])
                rows = list(reader)
            if not headers or not rows:
                raise ValueError(f"Prediction table is empty or has no header: {file_path}.")
            if len(set(headers)) != len(headers):
                raise ValueError(f"Prediction table contains duplicate headers: {file_path}.")
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError(f"Prediction table has a row whose field count differs from its header: {file_path}.")
            tables.append({"path": canonical, "sha256": digest, "headers": headers, "rows": rows})

        tables = [table for table in tables if "headers" in table]
        if not tables:
            raise ValueError("No unique readable CSV/TSV prediction table was retrieved.")

        requested_target = str(target or "").strip().strip("`'\" .,;:!?()[]{}")
        base_index = next((i for i, table in enumerate(tables)
                           if requested_target and requested_target in table["headers"]), None)
        if base_index is None:
            raise KeyError(f"No retrieved table contains the configured target column {requested_target!r}.")

        base = tables.pop(base_index)
        rows, headers = base["rows"], list(base["headers"])
        joins, unjoined = [], []
        pending = list(tables)
        while pending:
            remaining = []
            made_progress = False
            for table in pending:
                relation = self._infer_prediction_join(headers, rows, table["headers"], table["rows"])
                if relation is None:
                    remaining.append(table)
                    continue
                left_key, right_key, coverage = relation
                # Index both ordinary keys and, for identifier columns, the
                # components of composite values such as "A/B".  A composite
                # left value may resolve to several rows; only copy attributes
                # on which all matching rows agree, avoiding fan-out or an
                # arbitrary station/location choice.
                composite = self._key_role(left_key) == "identifier" or self._key_role(right_key) == "identifier"
                lookup = {}
                for row in table["rows"]:
                    for key in self._join_tokens(row.get(right_key), composite):
                        lookup.setdefault(key, []).append(row)

                added_headers = []
                prefix = Path(table["path"]).stem
                for header in table["headers"]:
                    if header == right_key:
                        continue
                    output_header = header if header not in headers else f"{prefix}__{header}"
                    while output_header in headers or output_header in added_headers:
                        output_header = f"{prefix}__{output_header}"
                    added_headers.append(output_header)
                ambiguous_rows = 0
                unmatched_rows = 0
                output_fields = [h for h in table["headers"] if h != right_key]
                for row in rows:
                    keys = self._join_tokens(row.get(left_key), composite)
                    matches = []
                    for key in keys:
                        matches.extend(lookup.get(key, []))
                    # Duplicate source records should not inflate values or
                    # make a valid relation ambiguous.
                    unique_matches = {tuple(str(m.get(h, "")) for h in table["headers"]): m for m in matches}
                    matches = list(unique_matches.values())
                    if not matches:
                        unmatched_rows += 1
                    row_ambiguous = False
                    for header, output_header in zip(
                        output_fields, added_headers
                    ):
                        values = {str(match.get(header, "")).strip() for match in matches
                                  if str(match.get(header, "")).strip()}
                        if len(values) == 1:
                            row[output_header] = values.pop()
                        else:
                            row[output_header] = ""
                            if len(values) > 1:
                                row_ambiguous = True
                    if row_ambiguous:
                        ambiguous_rows += 1
                headers.extend(added_headers)
                joins.append({"left_key": left_key, "right_key": right_key,
                              "lookup_coverage": round(coverage, 4),
                              "rows_preserved": len(rows), "unmatched_rows": unmatched_rows,
                              "ambiguous_rows": ambiguous_rows,
                              "key_resolution": "composite_identifier" if composite else "exact",
                              "source": table["path"]})
                made_progress = True
            if not made_progress:
                unjoined.extend({"path": table["path"],
                                 "reason": "No validated many-to-one key relation to the prediction data."}
                                for table in remaining)
                break
            pending = remaining

        return {
            "status": "prepared",
            "target": requested_target,
            "headers": headers,
            "rows": rows,
            "source_files": [base["path"], *[join["source"] for join in joins]],
            "joins": joins,
            "unjoined_sources": unjoined,
        }

    @staticmethod
    def _join_value(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().casefold()
        if not text or text in {"na", "n/a", "nan", "null", "none", "-"}:
            return None
        return re.sub(r"\s+", " ", text)

    @classmethod
    def _key_role(cls, name: str) -> str:
        tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
        if tokens & {"id", "code", "key", "ref", "identifier", "stop", "station", "route", "pt"}:
            return "identifier"
        if tokens & {"subzone", "zone", "area", "district", "region", "postal", "postcode", "geometry", "geom", "lat", "latitude", "lon", "lng", "longitude"}:
            return "spatial"
        if tokens & {"date", "time", "month", "year", "day", "hour", "timestamp", "period"}:
            return "temporal"
        return ""

    @classmethod
    def _join_tokens(cls, value: Any, composite: bool) -> list[str]:
        normalized = cls._join_value(value)
        if normalized is None:
            return []
        parts = re.split(r"\s*[/|;]\s*", normalized) if composite else [normalized]
        return list(dict.fromkeys(part for part in parts if part))

    @classmethod
    def _infer_prediction_join(cls, left_headers: list[str], left_rows: list[dict],
                               right_headers: list[str], right_rows: list[dict]
                               ) -> tuple[str, str, float] | None:
        """Infer only a value-supported many-to-one join; reject fan-out joins."""
        def name_key(name: str) -> str:
            key = re.sub(r"[^a-z0-9]+", "", name.casefold())
            return re.sub(r"(?:name|code|id|n)$", "", key)

        candidates = []
        for left_name in left_headers:
            composite = cls._key_role(left_name) == "identifier"
            left_values = [token for row in left_rows for token in cls._join_tokens(row.get(left_name), composite)]
            left_unique = set(left_values)
            if len(left_unique) < 3:
                continue
            for right_name in right_headers:
                composite = cls._key_role(right_name) == "identifier"
                right_values = [token for row in right_rows for token in cls._join_tokens(row.get(right_name), composite)]
                right_unique = set(right_values)
                if len(right_unique) < 3:
                    continue
                overlap = left_unique & right_unique
                coverage = len(overlap) / max(1, len(left_unique))
                if coverage < 0.8:
                    continue
                same_name = bool(name_key(left_name)) and name_key(left_name) == name_key(right_name)
                left_role, right_role = cls._key_role(left_name), cls._key_role(right_name)
                compatible_roles = bool(left_role and left_role == right_role)
                if not same_name and not compatible_roles:
                    continue
                candidates.append((same_name, coverage, len(overlap), left_name, right_name))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        _, coverage, _, left_name, right_name = candidates[0]
        return left_name, right_name, coverage

    @staticmethod
    def _exact_spatial_anchor_records(question: str, point_records: list[dict]) -> list[dict]:
        """Resolve a named spatial anchor only when its full source name matches."""
        patterns = (
            r"\b(?:north|south|east|west)\s+of\s+(.+?)\s*[?.!]*$",
            r"\b(?:intersection|junction|corner)\s+of\s+(.+?)\s*[?.!]*$",
            r"\bwhere\s+(.+?)\s+(?:meets|intersects)\s+(.+?)[?.!]*$",
            r"\b(?:nearest(?:\s+to)?|closest(?:\s+to)?|nearby|near|close\s+to|around|adjacent\s+to|beside|"
            r"next\s+to|neighbou?r(?:s|hood)?(?:\s+of)?)\s+(?:(?:the|a|an)\s+)?(.+?)[?.!]*$",
            r"\b(?:in\s+the\s+vicinity\s+of|in\s+vicinity\s+of|in\s+the\s+area\s+of|"
            r"in\s+the\s+neighbou?rhood\s+of|around|near|by|at|from|to|in)\s+(.+?)\s*[?.!]*$",
        )
        names = set()
        for pattern in patterns:
            match = re.search(pattern, question.strip(), re.I)
            if match:
                name = match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}")
                if name:
                    names.add(name.casefold())
        return [record for record in point_records if record["name"].strip().casefold() in names]

    @staticmethod
    def _scope_named_amenity_evidence(evidence: dict, anchor_name: str,
                                      anchor_rows: list[tuple[float, float]]) -> dict:
        """Keep only OSM features that identify the named source point.

        Prefer an exact feature-name match. Some map features are co-located
        with the source point but carry a different venue/operator name, so a
        feature within one metre of a unique source coordinate is an explicit
        fallback. Other amenities merely nearby must not become the answer to
        "what amenity is at X?".
        """
        from .osm_category_evidence import _distance_m

        features = evidence.get("features", [])
        selected = []
        for anchor_lat, anchor_lon in anchor_rows:
            exact = []
            coincident = []
            for item in features:
                feature = item.get("feature") or {}
                lat, lon = feature.get("lat"), feature.get("lon")
                if lat is None or lon is None:
                    continue
                distance = _distance_m(float(lat), float(lon),
                                        float(anchor_lat), float(anchor_lon))
                name = str(feature.get("name") or "").strip().casefold()
                if name == anchor_name.strip().casefold() and distance <= 25.0:
                    exact.append(item)
                elif distance <= 1.0:
                    coincident.append(item)
            selected.extend(exact or coincident)

        # Keep one copy of an OSM object when multiple source anchors coincide.
        unique = {}
        for item in selected:
            feature = item.get("feature") or {}
            key = (str(feature.get("type", "")), str(feature.get("id", "")))
            unique[key] = item
        selected = sorted(unique.values(), key=lambda item: (
            item.get("category", ""), item.get("distance_m", 0),
            str((item.get("feature") or {}).get("id", "")),
        ))
        evidence["features"] = selected
        evidence["categories"] = sorted({item["category"] for item in selected if item.get("category")})
        evidence["anchor_feature_binding"] = "exact_name_or_within_1m_of_source_anchor"
        if not selected:
            evidence["status"] = "incomplete" if evidence.get("errors") else "no_match"
        elif not evidence.get("errors"):
            evidence["status"] = "verified"
        return evidence

    @staticmethod
    def _prompt_scope_amenity_evidence(evidence: dict, question: str, anchor_name: str,
                                       anchor_rows: list[tuple[float, float]], llm_client) -> dict:
        """Ask the configured model which nearby OSM features denote the anchor.

        Measured distance is evidence for the model to consider, not a fixed
        association cutoff. The response can select only objects in the OSM
        candidate list; uncertain cases remain unresolved.
        """
        import json
        from ..llm_mode import invoke_llm

        features = evidence.get("features", [])
        refs = {}
        candidates = []
        for item in features:
            feature = item.get("feature") or {}
            object_ref = f"{feature.get('type', '')}/{feature.get('id', '')}"
            if object_ref in {"/", "node/", "way/", "relation/"}:
                continue
            refs[object_ref] = item
            candidates.append({
                "object_ref": object_ref,
                "name": feature.get("name"),
                "category": item.get("category"),
                "category_status": item.get("category_status", "active"),
                "distance_from_anchor_m": item.get("distance_m"),
                "tags": feature.get("tags", {}),
                "coordinates": {"lat": feature.get("lat"), "lon": feature.get("lon")},
            })
        schema = {
            "type": "object",
            "properties": {
                "selected_feature_refs": {"type": "array", "items": {"type": "string"}},
                "abstain": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["selected_feature_refs", "abstain", "reason"],
            "additionalProperties": False,
        }
        prompt = (
            "Determine which OpenStreetMap candidate objects, if any, represent the named source entity in the question. "
            "Submit one tool call. Use the names, tags, category, coordinates, measured distance, and question "
            "context together. Distance is evidence, not a hard cutoff: do not automatically accept or reject an object "
            "because it is within or beyond 5 metres. A close object may be a different nearby business; a differently "
            "named object may be the same venue only when the available evidence supports that identity. Select only "
            "object_ref values present in the candidate list. Do not infer a category from the question or proximity alone. "
            "If identity is uncertain, set abstain=true and select no objects. Multiple objects may be selected only when "
            "they independently represent the named entity. Explain the evidence briefly in reason.\n"
            f"Question: {question}\nSource entity: {anchor_name}\n"
        )
        from ..token_budget import count_payload_tokens

        # Prefer direct name matches, then measured distance. Preserve whole
        # candidate records and report how many were omitted.
        candidates.sort(key=lambda item: (
            str(item.get("name") or "").casefold() != anchor_name.casefold(),
            item["distance_from_anchor_m"] if item["distance_from_anchor_m"] is not None else float("inf"),
            item["object_ref"],
        ))
        preview = candidates[:40]
        while preview and count_payload_tokens(preview) > 4000:
            preview.pop()
        omitted = len(candidates) - len(preview)
        context = {
            "anchor_coordinate_count": len(anchor_rows),
            "candidate_count": len(candidates),
            "omitted_candidate_count": omitted,
            "truncated": bool(omitted),
            "candidates": preview,
        }
        prompt += (
            "\nReview only the displayed candidates. If the preview cannot support a decision, "
            "abstain. Omitted candidates were not reviewed.\n"
            + json.dumps(context, ensure_ascii=False, default=str)
        )
        shown_refs = {item["object_ref"] for item in preview}
        function_name = "submit_osm_association"
        schema["properties"]["selected_feature_refs"]["items"] = {
            "type": "string", **({"enum": sorted(shown_refs)} if shown_refs else {}),
        }
        tool = {"type": "function", "function": {
            "name": function_name, "strict": True, "parameters": schema,
            "description": "Submit an evidence-backed selection or abstain.",
        }}
        for attempt in range(2):
            response = invoke_llm(
                llm_client, prompt, max_tokens=1800, tools=[tool],
                tool_choice={"type": "function", "function": {"name": function_name}},
            )
            calls = getattr(response, "tool_calls", None) or []
            call = calls[0] if len(calls) == 1 else {}
            decision = call.get("args")
            if (call.get("name") == function_name and isinstance(decision, dict)
                    and set(decision) == {"selected_feature_refs", "abstain", "reason"}
                    and type(decision["abstain"]) is bool and isinstance(decision["reason"], str)
                    and isinstance(decision["selected_feature_refs"], list)
                    and all(isinstance(ref, str) and ref in shown_refs
                            for ref in decision["selected_feature_refs"])
                    and bool(decision["selected_feature_refs"]) != decision["abstain"]):
                break
            prompt += ("\nPrevious response failed validation. Emit exactly one submit_osm_association "
                       "tool call. Use only displayed object IDs or abstain with an empty list.")
        else:
            decision = {"selected_feature_refs": [], "abstain": True,
                        "reason": "The model did not return a valid association tool call."}
        selected_refs = decision["selected_feature_refs"]
        selected = [] if decision.get("abstain") else [refs[key] for key in dict.fromkeys(selected_refs)]
        evidence["features"] = selected
        evidence["categories"] = sorted({item["category"] for item in selected if item.get("category")})
        evidence["association_review"] = {
            "method": "prompt_judgment_using_names_tags_context_and_measured_distances",
            "reason": str(decision.get("reason", "")),
            "abstained": bool(decision.get("abstain")),
            "candidate_count": len(candidates),
            "reviewed_candidate_count": len(preview),
            "omitted_candidate_count": omitted,
            "selected_feature_refs": [f"{item['feature'].get('type')}/{item['feature'].get('id')}"
                                      for item in selected],
        }
        evidence["source_binding"] = "prompt_assessed_osm_entity_association"
        if not selected:
            evidence["status"] = "incomplete" if omitted or decision["abstain"] or evidence.get("errors") else "no_match"
        elif not evidence.get("errors"):
            evidence["status"] = "verified"
        return evidence

    @staticmethod
    def _branch_task_text(query: str) -> str:
        """Return the planner's operation, excluding the original request header."""
        match = re.search(r"(?ims)^Branch task:\s*(.*?)(?=^Target:|\Z)", query)
        return match.group(1).strip() if match else query.strip()

    @staticmethod
    def _execute_linear_forecast(question: str, branch_task: str, target: str,
                                 pointers: list[dict]) -> dict:
        """Run an explicit OLS trend extrapolation over one observed CSV series.

        The operation is intentionally deterministic and source-bound: the query
        must state one exact DataSeries value, observed year range, and target year.
        """
        import csv
        import hashlib
        from math import isfinite

        text = f"{question}\n{branch_task}\n{target}"
        series_match = re.search(
            r"\bDataSeries\s*(?:equals|=|matches)\s*(?:exactly\s*)?[`'\"]([^`'\"]+)[`'\"]",
            text, re.IGNORECASE,
        )
        if not series_match:
            series_match = re.search(
                r"\bDataSeries\s*(?:equals|=|matches)\s*(?:exactly\s+)?([A-Za-z][A-Za-z0-9 /&()_-]*?)(?=[.;,\n]|$)",
                text, re.IGNORECASE,
            )
        year_range = re.search(r"\b((?:19|20)\d{2})\s*(?:-|–|—|to|through)\s*((?:19|20)\d{2})\b", text, re.IGNORECASE)
        target_year_match = re.search(
            r"(?:forecast|predict|estimate|project)(?:\s+(?:the|a|value|population|total))*\s+(?:for\s+)?((?:19|20)\d{2})\b|"
            r"\b((?:19|20)\d{2})\s+(?:forecast|prediction|estimate)\b",
            text, re.IGNORECASE,
        )
        errors = []
        if not series_match:
            errors.append("An exact quoted DataSeries value is required.")
        if not year_range:
            errors.append("An explicit observed year range is required.")
        if not target_year_match:
            errors.append("An explicit forecast target year is required.")
        if errors:
            message = "Linear forecast unresolved: " + " ".join(errors)
            return {"summary": message, "conclusion": message, "tool_used": "table",
                    "status": "incomplete", "evidence_gaps": errors, "data": {}, "trace": []}

        series_value = series_match.group(1).strip()
        start_year, end_year = map(int, year_range.groups())
        target_year = int(next(value for value in target_year_match.groups() if value))
        if start_year > end_year or target_year <= end_year:
            message = "Linear forecast unresolved: the observed year range must be ascending and the target year must be later."
            return {"summary": message, "conclusion": message, "tool_used": "table",
                    "status": "incomplete", "evidence_gaps": [message], "data": {}, "trace": []}

        requested_file = str(target or "").strip()
        candidates = [pointer for pointer in pointers if Path(str(pointer.get("path", ""))).suffix.lower() in {".csv", ".tsv"}]
        if requested_file:
            named = [pointer for pointer in candidates
                     if Path(str(pointer.get("path", ""))).name == Path(requested_file).name
                     or Path(str(pointer.get("path", ""))).name.endswith("_" + Path(requested_file).name)]
            if named:
                candidates = named
        # A single retrieved file can appear more than once with distinct
        # retrieval metadata. Count physical source paths, not pointer records.
        unique_candidates = {}
        for pointer in candidates:
            path_value = str(pointer.get("path", "")).strip()
            if path_value:
                unique_candidates.setdefault(str(Path(path_value).resolve()), pointer)
        candidates = list(unique_candidates.values())
        if len(candidates) != 1:
            message = f"Linear forecast unresolved: expected one exact CSV/TSV source, found {len(candidates)} distinct source paths."
            return {"summary": message, "conclusion": message, "tool_used": "table",
                    "status": "incomplete", "evidence_gaps": [message], "data": {}, "trace": []}

        path = Path(str(candidates[0]["path"]))
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", errors="strict", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
        if "DataSeries" not in headers:
            raise ValueError(f"Linear forecast source {path.name} has no DataSeries field.")
        year_columns = [str(year) for year in range(start_year, end_year + 1)]
        missing = [year for year in year_columns if year not in headers]
        if missing:
            raise ValueError(f"Linear forecast source is missing requested year columns: {missing}.")
        matched_rows = [row for row in rows if str(row.get("DataSeries", "")).strip() == series_value]
        if len(matched_rows) != 1:
            message = (f"Linear forecast unresolved: exact DataSeries={series_value!r} matched "
                       f"{len(matched_rows)} rows; exactly one is required.")
            return {"summary": message, "conclusion": message, "tool_used": "table",
                    "status": "incomplete", "evidence_gaps": [message],
                    "data": {"source": str(path), "series_value": series_value,
                             "matching_row_count": len(matched_rows)}, "trace": []}
        row = matched_rows[0]
        values = []
        for year in year_columns:
            raw = str(row.get(year, "")).strip().replace(",", "")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                message = f"Linear forecast unresolved: {year} value is not numeric."
                return {"summary": message, "conclusion": message, "tool_used": "table",
                        "status": "incomplete", "evidence_gaps": [message],
                        "data": {"source": str(path), "series_value": series_value,
                                 "observed_years": year_columns}, "trace": []}
            if not isfinite(value):
                raise ValueError(f"Linear forecast source has a non-finite value for {year}.")
            values.append(value)
        x_mean = sum(range(start_year, end_year + 1)) / len(values)
        y_mean = sum(values) / len(values)
        denominator = sum((year - x_mean) ** 2 for year in range(start_year, end_year + 1))
        if denominator == 0:
            raise ValueError("OLS forecast requires at least two distinct observed years.")
        slope = sum((year - x_mean) * (value - y_mean)
                    for year, value in zip(range(start_year, end_year + 1), values)) / denominator
        intercept = y_mean - slope * x_mean
        prediction = intercept + slope * target_year
        total = sum((value - y_mean) ** 2 for value in values)
        residual = sum((value - (intercept + slope * year)) ** 2
                       for year, value in zip(range(start_year, end_year + 1), values))
        r_squared = (1 - residual / total) if total else None
        source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        data = {
            "operation": "ordinary_least_squares_time_series_extrapolation",
            "source": str(path), "source_sha256": source_sha256,
            "filter": {"field": "DataSeries", "operator": "exact_equals", "value": series_value},
            "matching_row_count": 1,
            "observed_years": [int(year) for year in year_columns],
            "observed_values": values,
            "target_year": target_year, "prediction": prediction,
            "slope_per_year": slope, "intercept": intercept, "r_squared": r_squared,
            "method": "ordinary least squares with year as the sole predictor",
            "forecast_label": "model-based linear extrapolation; not an official forecast",
            "limitations": ["Linear trend extrapolation assumes the observed linear trend continues.",
                            "No confidence interval or causal interpretation is produced."],
        }
        summary = (f"OLS linear extrapolation for DataSeries={series_value!r}: "
                   f"{target_year} estimate {prediction:.2f} using {len(values)} observed annual values "
                   f"from {start_year} through {end_year}; not an official forecast.")
        return {"summary": summary, "conclusion": summary, "tool_used": "table",
                "status": "completed", "evidence_gaps": [], "data": data,
                "trace": ["Read exactly one DataSeries row from the retrieved source CSV.",
                          f"Fit OLS over {start_year}-{end_year} and evaluated the fitted line at {target_year}."]}

    def lookup_exact_name(self, name: str, pointers: list[dict]) -> dict:
        """Read exact coordinate records from the server-bound files."""
        from .point_sources import load_point_records

        def canonical(value: str) -> str:
            return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

        if not name.strip() or len(name) > 300:
            raise ValueError("Place name must contain between 1 and 300 characters.")
        records = [record for record in load_point_records(pointers)
                   if canonical(record["name"]) == canonical(name)]
        rows = [{"Name": row["name"], "Lat": row["lat"], "Long": row["lon"]}
                for row in records]
        summary = f"Exact-name lookup for {name!r} returned {len(rows)} coordinate rows."
        return {"tool_used": "table", "status": "completed" if rows else "no_match",
                "summary": summary, "conclusion": summary,
                "data": {"rows": rows, "row_count": len(rows),
                         "columns": ["Name", "Lat", "Long"],
                         "lookup": {"column": "Name", "operator": "exact_casefold_match", "value": name},
                         "source_files_used": sorted({row.get("source_file", "") for row in records})}}

    def execute(self, query: str, target: str, pointers: list[dict],
                llm_client=None, original_query: str | None = None,
                task_kind: str | None = None) -> dict:
        """Execute CSV/TSV operations through deterministic contracts or read-only SQL."""
        question = original_query or query
        branch_task = self._branch_task_text(query)
        has_planner_branch = bool(re.search(r"(?im)^Branch task:", query))
        linear_forecast_intent = (
            task_kind == "compute" and
            re.search(r"(?i)\b(?:linear\s+(?:trend|regression)|ordinary\s+least\s+squares|OLS)\b", " ".join((question, branch_task))) and
            re.search(r"(?i)\b(?:forecast|predict|estimate|project)\b", " ".join((question, branch_task)))
        )
        if linear_forecast_intent:
            # A compute node may carry several inherited retrieval pointers.
            # Scope the operation to the exact CSV named by the forecast request
            # before handing it to the deterministic OLS contract.
            forecast_text = " ".join((question, branch_task, str(target or "")))
            named_csv = re.search(r"([A-Za-z0-9_.-]+\.csv)\b", forecast_text, re.IGNORECASE)
            scoped_pointers = pointers
            if named_csv:
                basename = Path(named_csv.group(1)).name
                exact = [pointer for pointer in pointers
                         if Path(str(pointer.get("path", ""))).name == basename]
                if exact:
                    scoped_pointers = exact
            return self._execute_linear_forecast(question, branch_task, target, scoped_pointers)
        has_planner_branch = bool(re.search(r"(?im)^Branch task:", query))
        direct_amenity = re.search(r"\bwhat\s+(?:is\s+the\s+)?amenit(?:y|ies)\b", question, re.I)
        spatial_terms = re.search(r"\b(within|near|around|nearest|closest|east|west|north|south)\b", question, re.I)
        within_named_entity = bool(direct_amenity and re.search(
            r"\bwithin\s+(?!\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\b).+?[?.!]*$",
            question.strip(), re.I,
        ))
        branch_requests_osm = bool(re.search(r"\b(?:OSM|OpenStreetMap)\b", branch_task, re.I))
        run_named_amenity_lookup = (direct_amenity and (not spatial_terms or within_named_entity)
                                    and (not has_planner_branch or branch_requests_osm))
        if run_named_amenity_lookup:
            anchor_match = re.search(r"\b(?:at|in|of|for|within)\s+(.+?)\s*[?.!]*$", question.strip(), re.I)
            anchor_name = anchor_match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}") if anchor_match else ""
            from .point_sources import load_point_records
            point_records = load_point_records(pointers)
            anchor_records = [record for record in point_records
                              if anchor_name and record["name"].strip().casefold() == anchor_name.casefold()]
            anchor_rows = sorted({(record["lat"], record["lon"]) for record in anchor_records})
            if not anchor_rows:
                evidence = {"status": "no_anchor", "categories": [], "features": [], "errors": [],
                            "anchors": [], "source_binding": "exact source name required"}
                summary = f"No coordinate-backed source row exactly matched {anchor_name!r}; amenity unresolved."
                status = "incomplete"
            else:
                from .osm_category_evidence import nearby_amenity_tags
                # Resolve the source point first, then retrieve actual OSM
                # amenity objects around those coordinates. Nominatim exact-name
                # lookup alone misses valid co-located features when the source
                # CSV uses a local label (for example, "Michigan Avenue Bridge
                # Dock") while OSM names the operator ("Shoreline Sightseeing").
                # The candidate window only bounds retrieval; entity association
                # is decided from the model's review of names, tags and measured
                # distances, or by the existing exact-name/1m evidence rule when
                # no model client is supplied.
                candidate_evidence = nearby_amenity_tags(
                    anchor_rows, radius_m=100.0, anchor_name=anchor_name, exclude_anchor=False,
                )
                candidate_features = candidate_evidence.get("features", [])
                evidence = {
                    **candidate_evidence,
                    "status": "candidate_matches" if candidate_features else candidate_evidence.get("status", "no_match"),
                    "query_name": anchor_name,
                    "anchor_coordinate_count": len(anchor_rows),
                    "features": candidate_features,
                    "categories": sorted({item["category"] for item in candidate_features if item.get("category")}),
                    "source": candidate_evidence.get("source", "OpenStreetMap Overpass API live amenity features"),
                    "candidate_retrieval": "live OSM amenity features within 100 metres of source coordinates; measured distances supplied as evidence",
                    "source_binding": "prompt_assessed_osm_entity_association" if llm_client is not None
                                     else "exact_name_or_within_1m_of_source_anchor",
                }
                if llm_client is not None:
                    evidence = self._prompt_scope_amenity_evidence(
                        evidence, question, anchor_name, anchor_rows, llm_client)
                else:
                    evidence = self._scope_named_amenity_evidence(evidence, anchor_name, anchor_rows)
                categories = evidence.get("categories", [])
                if evidence.get("status") == "verified" and len(categories) == 1:
                    disused = [item for item in evidence.get("features", [])
                               if item.get("category_status") == "disused"]
                    if disused and not any(item.get("category_status") == "active"
                                           for item in evidence.get("features", [])):
                        summary = (f"OpenStreetMap records disused:amenity={categories[0]} at "
                                   f"{anchor_name!r}; this is historical/disused evidence.")
                    else:
                        summary = f"OpenStreetMap verifies amenity={categories[0]} at {anchor_name!r}."
                    status = "completed"
                elif evidence.get("status") == "verified" and categories:
                    summary = (f"OpenStreetMap verified multiple amenity categories at {anchor_name!r}: "
                               + "; ".join(categories) + ".")
                    status = "completed"
                elif evidence.get("features") and not categories:
                    observed_tags = [
                        {"osm_object": f"{item['feature'].get('type')}/{item['feature'].get('id')}",
                         "name": item["feature"].get("name"),
                         "tags": item["feature"].get("tags", {}),
                         "geocoder_category": item["feature"].get("geocoder_category"),
                         "address": item["feature"].get("address", {})}
                        for item in evidence["features"]
                    ]
                    summary = (f"OSM matched exact-name feature(s) for {anchor_name!r}, but none has an active "
                               f"amenity tag: {json.dumps(observed_tags, ensure_ascii=False, default=str)}")
                    status = "incomplete"
                else:
                    summary = (f"No complete, source-bound OpenStreetMap amenity match was verified for "
                               f"{anchor_name!r}; amenity unresolved.")
                    status = "incomplete"
            data = {"named_entity_amenity_lookup": evidence,
                    "anchor_name": anchor_name,
                    "anchor_record_count": len(anchor_records),
                    "anchor_coordinate_count": len(anchor_rows)}
            if status == "completed":
                data["resolved_spatial_answer"] = {
                    "answer": "; ".join(evidence.get("categories", [])),
                    "anchor_name": anchor_name,
                    "source": evidence.get("source"),
                    "source_binding": evidence.get("source_binding"),
                    "feature_count": len(evidence.get("features", [])),
                    "feature_evidence": evidence.get("features", []),
                }
            return {"summary": summary, "conclusion": summary, "tool_used": "table", "status": status,
                    "evidence_gaps": [] if status == "completed" else [summary],
                    "data": data,
                    "trace": ["Resolved all exact-name entity coordinates from retrieved source rows.",
                              "Retrieved live OSM amenity objects within 100 metres of each source coordinate, then bound the entity only from exact-name or within-1-metre coordinate evidence, or from the configured model's candidate review."]}

        # Execute planner-generated exact-name anchor retrieval against the
        # coordinate source directly. Sending this small, deterministic lookup
        # through generated SQL has caused the LLM to omit a trailing token
        # from a quoted name and falsely return zero rows (e.g. "The Arrogant
        # Frog Bar" -> "The Arrogant Frog"). Keep this limited to the declared
        # exact-name entities.csv retrieval branch; all other table tasks keep
        # using the normal SQL executor.
        exact_anchor_task = (re.search(
            r"(?is)(?:entities\.csv.*?\bName\s+(?:exactly\s+)?(?:equals|matches)\b|"
            r"look\s+up\s+(?:the\s+)?entity\s+named\b.*?\bin\s+entities\.csv)",
            branch_task,
        ) if has_planner_branch and task_kind == "retrieve" else None)
        coordinate_multiplicity_task = (
            has_planner_branch and task_kind == "compute"
            and re.search(r"(?i)\b(?:distinct|count|number|classif|multiplicity|unique|multiple|ambiguous)\b", branch_task)
            and re.search(r"(?i)\b(?:coordinate|coordinates|location|locations|lat|latitude|long|longitude)\b", branch_task)
        )
        anchor_coordinate_task = (
            has_planner_branch and task_kind in {"compute", "retrieve"}
            and re.search(r"(?is)distinct\s*\(?\s*Lat\s*,?\s*Long\s*\)?\s*coordinate\s+pairs", branch_task)
            and re.search(r"(?is)\bwithin\s+\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\s+of\s+", question)
        )
        if anchor_coordinate_task:
            radius_anchor_match = re.search(
                r"(?is)\bwithin\s+\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\s+of\s+(.+?)[?.!]*$",
                question.strip(),
            )
            requested_name = (radius_anchor_match.group(1) if radius_anchor_match else "").strip(
                " \t\r\n'\"`.,;:!?()[]{}"
            )
            from .point_sources import load_point_records
            point_records = load_point_records(pointers)
            def canonical_anchor(value: object) -> str:
                text = unicodedata.normalize("NFKC", str(value or "")).casefold()
                text = text.translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "＇": "'"}))
                return re.sub(r"\s+", " ", text).strip()

            anchor_records = [record for record in point_records
                              if canonical_anchor(record.get("name")) == canonical_anchor(requested_name)]
            distinct = sorted({(float(record["lat"]), float(record["lon"])) for record in anchor_records})
            osm_anchor = None
            coordinate_source = "entities.csv"
            if not distinct and requested_name:
                from .osm_category_evidence import resolve_osm_named_anchor
                from ..llm_mode import DATASET_REGION
                osm_anchor = resolve_osm_named_anchor(requested_name, DATASET_REGION.get())
                if osm_anchor.get("status") == "unique":
                    distinct = sorted({(float(item["lat"]), float(item["lon"]))
                                       for item in osm_anchor.get("matches", [])})
                    if distinct:
                        coordinate_source = osm_anchor.get("source", "OpenStreetMap")
            state = "unresolved" if not distinct else ("unique" if len(distinct) == 1 else "ambiguous")
            data_rows = [{"Name": requested_name, "Lat": lat, "Long": lon} for lat, lon in distinct]
            summary = (f"Anchor coordinate lookup for {requested_name!r}: {state}; "
                       f"{len(anchor_records)} matching entities.csv row(s), {len(distinct)} distinct coordinate pair(s) "
                       f"from {coordinate_source}: {json.dumps(data_rows, ensure_ascii=False, default=str)}")
            return {"summary": summary, "conclusion": summary, "tool_used": "table",
                    "status": "completed" if distinct else "no_match",
                    "evidence_gaps": [] if distinct else [f"No exact source or OSM coordinate matched {requested_name!r}."],
                    "data": {"rows": data_rows, "row_count": len(anchor_records),
                             "distinct_coordinate_count": len(distinct), "anchor_name": requested_name,
                             "anchor_status": state, "coordinate_source": coordinate_source,
                             "osm_anchor_resolution": osm_anchor, "columns": ["Name", "Lat", "Long"]},
                    "trace": ["Resolved exact-name anchor coordinates from entities.csv; when no row matched, checked the in-region OSM snapshot.",
                              "Kept each distinct coordinate and recorded the coordinate source; no model-generated SQL was used."]}
        if coordinate_multiplicity_task:
            # Count distinct coordinates from the retrieved source rows. A
            # SQL aggregate has one output row even when it counts many
            # locations, so asking the model to infer uniqueness from that
            # row count can invert the result.
            from .point_sources import load_point_records
            point_records = load_point_records(pointers)
            normalized_question = unicodedata.normalize("NFKC", question).casefold()
            normalized_task = unicodedata.normalize("NFKC", branch_task).casefold()
            observed_names = {
                str(record.get("name", "")).strip()
                for record in point_records
                if str(record.get("name", "")).strip()
            }
            source_name_candidates = [
                name for name in observed_names
                if unicodedata.normalize("NFKC", name).casefold() in normalized_question
                and unicodedata.normalize("NFKC", name).casefold() in normalized_task
            ]
            quoted_names = re.findall(r"(['\"`])(.+?)\1", branch_task)
            quoted_name_candidates = [value.strip() for _, value in quoted_names
                                      if unicodedata.normalize("NFKC", value).casefold() in normalized_question]
            requested_name = next(iter(sorted(
                source_name_candidates, key=len, reverse=True
            )), "") or next(iter(sorted(
                quoted_name_candidates, key=len, reverse=True
            )), "")
            if requested_name:
                def canonical_coordinate_name(value: object) -> str:
                    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
                    text = text.translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "＇": "'"}))
                    return re.sub(r"\s+", " ", text).strip()

                matching_records = [record for record in point_records
                                    if canonical_coordinate_name(record.get("name"))
                                    == canonical_coordinate_name(requested_name)]
                distinct_coordinates = sorted({(float(record["lat"]), float(record["lon"]))
                                               for record in matching_records})
                coordinate_state = (
                    "unresolved" if not distinct_coordinates
                    else "unique" if len(distinct_coordinates) == 1
                    else "ambiguous"
                )
                coordinate_rows = [
                    {"Name": requested_name, "Lat": lat, "Long": lon}
                    for lat, lon in distinct_coordinates
                ]
                summary = (
                    f"Exact-name coordinate multiplicity for {requested_name!r}: {coordinate_state}; "
                    f"{len(matching_records)} source row(s), {len(distinct_coordinates)} distinct coordinate pair(s): "
                    f"{json.dumps(coordinate_rows, ensure_ascii=False, default=str)}"
                )
                return {
                    "summary": summary,
                    "conclusion": summary,
                    "tool_used": "table",
                    "status": "completed" if distinct_coordinates else "no_match",
                    "evidence_gaps": [] if distinct_coordinates else [
                        f"No coordinate-bearing exact-name row matched {requested_name!r}."
                    ],
                    "data": {
                        "rows": coordinate_rows,
                        "matching_row_count": len(matching_records),
                        "distinct_coordinate_count": len(distinct_coordinates),
                        "anchor_name": requested_name,
                        "anchor_status": coordinate_state,
                        "coordinate_source": "retrieved source rows",
                        "columns": ["Name", "Lat", "Long"],
                    },
                    "trace": [
                        "Computed exact-name coordinate multiplicity from retrieved source records, not the number of aggregate SQL rows.",
                        "Preserved every distinct coordinate pair and did not infer a unique physical entity from the name.",
                    ],
                }
        if exact_anchor_task:
            from .point_sources import load_point_records
            radius_anchor_match = re.search(
                r"(?is)\bwithin\s+\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\s+of\s+(.+?)[?.!]*$",
                question.strip(),
            )
            if radius_anchor_match:
                requested_name = radius_anchor_match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}")
            else:
                # For direct coordinate questions there is no "within ... of"
                # phrase. Read the exact-name constraint from the planned
                # branch, and require that name to occur in the original user
                # request before using it as a lookup value.
                exact_name_match = re.search(
                    r"(?is)\bName\s+(?:exactly\s+)?(?:equals|matches)\s+(?:"
                    r"(['\"`])(.+?)\1|([^\r\n,.;]+?))(?=\s*(?:[,;.]|$))",
                    branch_task,
                )
                requested_name = (
                    (exact_name_match.group(2) or exact_name_match.group(3)).strip(
                        " \t\r\n'\"`.,;:!?()[]{}"
                    )
                    if exact_name_match else ""
                )
                normalized_question = unicodedata.normalize("NFKC", question).casefold()
                normalized_name = unicodedata.normalize("NFKC", requested_name).casefold()
                if not normalized_name or normalized_name not in normalized_question:
                    # Treat a malformed planner constraint as an incomplete
                    # branch so the orchestrator can continue the rest of the
                    # query tree instead of turning the whole request into 500.
                    summary = (
                        "Exact-name lookup skipped because the planner branch "
                        "did not provide a verifiable name from the question."
                    )
                    return {
                        "summary": summary,
                        "conclusion": summary,
                        "tool_used": "table",
                        "status": "incomplete",
                        "evidence_gaps": [summary],
                        "data": {"rows": [], "row_count": 0, "columns": ["Name", "Lat", "Long"]},
                        "trace": ["Skipped the invalid exact-name constraint; the query tree may continue with other branches."],
                    }
            point_records = load_point_records(pointers)
            def canonical_name(value: object) -> str:
                text = unicodedata.normalize("NFKC", str(value or "")).casefold()
                text = text.translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "＇": "'"}))
                return re.sub(r"\s+", " ", text).strip()

            matched_records = [record for record in point_records
                              if canonical_name(record.get("name")) == canonical_name(requested_name)]
            rows = [{"Name": record["name"], "Lat": record["lat"], "Long": record["lon"]}
                    for record in matched_records]
            osm_anchor = None
            coordinate_source = "entities.csv"
            if not rows and radius_anchor_match and requested_name:
                from .osm_category_evidence import resolve_osm_named_anchor
                from ..llm_mode import DATASET_REGION
                osm_anchor = resolve_osm_named_anchor(requested_name, DATASET_REGION.get())
                if osm_anchor.get("status") == "unique":
                    rows = [{"Name": item.get("name", requested_name), "Lat": float(item["lat"]),
                             "Long": float(item["lon"])} for item in osm_anchor.get("matches", [])]
                    coordinate_source = osm_anchor.get("source", "OpenStreetMap")
            summary = (f"Exact-name anchor lookup for {requested_name!r} returned {len(matched_records)} entities.csv row(s) "
                       f"and {len(rows)} coordinate row(s) from {coordinate_source}: "
                       f"{json.dumps(rows, ensure_ascii=False, default=str)}")
            return {"summary": summary, "conclusion": summary, "tool_used": "table",
                    "status": "completed" if rows else "no_match",
                    "evidence_gaps": [] if rows else [f"No exact source or OSM row matched {requested_name!r}."],
                    "data": {"rows": rows, "row_count": len(matched_records),
                             "columns": ["Name", "Lat", "Long"],
                             "coordinate_source": coordinate_source,
                             "osm_anchor_resolution": osm_anchor,
                             "source_files_used": sorted({record.get("source_file", "")
                                                           for record in matched_records}),
                             "lookup": {"column": "Name", "operator": "exact_casefold_match",
                                        "value": requested_name}},
                    "trace": ["Read exact-name anchor coordinates from the coordinate source; when absent for an explicit-radius question, checked the in-region OSM snapshot.",
                              "Recorded the coordinate source and preserved all distinct exact-name results."]}

        radius_match = re.search(
            r"\bwithin\s+(\d+(?:\.\d+)?)\s*(m|meter|meters|metre|metres|km|kilometer|kilometers|kilometre|kilometres)\b",
            question, re.I,
        )
        from .osm_category_evidence import _category_terms
        category_radius_request = bool(_category_terms(question))
        radius_rank_task = (task_kind == "retrieve" and (
            branch_requests_osm or bool(re.search(
                r"(?is)(?:nearest\s+(?:named\s+)?(?:entities|candidates|records)|rank\b.*\bcandidates?\b|haversine_m|(?:entities|candidates|records).{0,200}(?:within|coordinate\s+window)|(?:within|coordinate\s+window).{0,200}(?:entities|candidates|records))",
                branch_task,
            ))
        ))
        radius_task = (task_kind in {None, "compute"} or radius_rank_task
                       or (task_kind == "verify" and branch_requests_osm))
        if (radius_task and radius_match
                and (category_radius_request or re.search(r"\bamenit(?:y|ies)\b", question, re.I))):
            radius_m = float(radius_match.group(1)) * (1000.0 if radius_match.group(2).casefold().startswith("k") else 1.0)
            anchor_match = re.search(r"\bof\s+(.+?)\s*\??$", question.strip(), re.I)
            anchor_name = anchor_match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}") if anchor_match else ""
            from .point_sources import load_point_records
            point_records = load_point_records(pointers)
            if not anchor_name or not point_records:
                # A planner may create a separate vocabulary/schema node for
                # amenities.csv. Execute that declared table task normally;
                # only coordinate-bearing entity nodes run the radius query.
                if not point_records and re.search(r"\b(inspect|schema|distinct|vocabulary|labels?)\b", query, re.I):
                    from .text2sql import Text2SQLExecutor
                    return Text2SQLExecutor(llm_client).execute(query, target, pointers, original_query=question)
                return {"summary": "Named anchor or entity coordinate source is unavailable; radius query was not executed.",
                        "conclusion": "Named anchor or entity coordinate source is unavailable; radius query was not executed.",
                        "tool_used": "table", "status": "incomplete",
                        "evidence_gaps": ["A metre-radius amenity query requires a named anchor and an entity coordinate table."],
                        "data": {"amenity_radius_search": {"status": "incomplete", "radius_m": radius_m,
                                                              "anchor_name": anchor_name, "features": []}}}
            anchor_records = [record for record in point_records
                              if record["name"].strip().casefold() == anchor_name.casefold()]
            anchor_rows = sorted({(row["lat"], row["lon"]) for row in anchor_records})
            source_files = sorted({row["source_file"] for row in point_records})
            osm_anchor = None
            if not anchor_rows and anchor_name:
                from .osm_category_evidence import resolve_osm_named_anchor
                from ..llm_mode import DATASET_REGION
                osm_anchor = resolve_osm_named_anchor(anchor_name, DATASET_REGION.get())
                if osm_anchor.get("status") == "unique" and osm_anchor.get("matches"):
                    anchor_rows = sorted({(item["lat"], item["lon"])
                                          for item in osm_anchor["matches"]})
            from .osm_category_evidence import _distance_m
            source_entity_candidates = []
            category_predicates = set(predicate for _, predicate in _category_terms(question))
            for anchor_lat, anchor_lon in anchor_rows:
                for record in point_records:
                    name = str(record.get("name") or "").strip()
                    if not name or name.casefold() == anchor_name.casefold():
                        continue
                    distance_m = _distance_m(anchor_lat, anchor_lon,
                                             float(record["lat"]), float(record["lon"]))
                    if distance_m > radius_m:
                        continue
                    source_entity_candidates.append({
                        "anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                        "candidate_name": name,
                        "candidate_coordinates": {"lat": float(record["lat"]), "lon": float(record["lon"])},
                        "distance_m": round(distance_m, 2),
                        "ranking_metric": "haversine_m",
                        "source_record": {"source_file": record.get("source_file"),
                                          "source_sha256": record.get("source_sha256")},
                        "osm_category_evidence": [],
                        "category_status": "not_verified_by_osm",
                    })
            source_entity_candidates.sort(key=lambda item: (
                item["anchor"]["lat"], item["anchor"]["lon"], item["distance_m"],
                item["candidate_name"].casefold()))
            if not anchor_rows:
                spatial = {"status": "no_anchor", "radius_m": radius_m, "anchor_name": anchor_name,
                           "anchors": [], "categories": [], "features": [], "errors": [],
                           "osm_anchor_resolution": osm_anchor}
                status = "no_match" if osm_anchor and osm_anchor.get("status") == "no_match" else "incomplete"
                summary = (f"Named anchor {anchor_name!r} was not uniquely resolved in the coordinate source or OSM."
                           if not osm_anchor or osm_anchor.get("status") != "no_match" else
                           f"Named anchor {anchor_name!r} was not found in the coordinate source or OSM.")
            else:
                from .osm_category_evidence import nearby_amenity_tags
                history_directory = os.getenv("CITY_OSM_SOURCE_HISTORY_DIR", "").strip()
                history_cutoff = os.getenv("CITY_OSM_SOURCE_HISTORY_CUTOFF", "").strip()
                if history_directory and not re.search(r"\b(now|currently|today|current)\b", question, re.I):
                    if not history_cutoff:
                        raise ValueError("An explicit CITY_OSM_SOURCE_HISTORY_CUTOFF is required for source-history mode.")
                    from .source_point_history import SourcePointHistory
                    spatial = SourcePointHistory(history_directory).radius(anchor_rows, radius_m, point_records, history_cutoff)
                else:
                    # A radius question asks for map features in the circle,
                    # including features absent from this CSV snapshot. Bind
                    # anchors to the source rows, but do not require every OSM
                    # result to have a matching local name/coordinate row.
                    spatial = nearby_amenity_tags(
                        anchor_rows, radius_m,
                        predicates=list(dict.fromkeys(predicate for _, predicate in _category_terms(question))),
                        anchor_name=anchor_name)
                spatial["anchor_name"] = anchor_name
                spatial["anchor_sources"] = sorted({row["source_file"] for row in anchor_records})
                if osm_anchor and osm_anchor.get("status") == "unique":
                    spatial["osm_anchor_resolution"] = osm_anchor
                    spatial["anchor_binding"] = "unique exact-name OSM geocoding; anchor absent from entity CSV"
                    # A geocoded named feature can itself satisfy an inclusive
                    # within-radius category query at distance zero. Preserve it
                    # as explicit OSM evidence; the final answer can disclose
                    # that it is also the geocoded anchor.
                    spatial["geocoded_anchor_is_category_feature"] = any(
                        item.get("osm_type") == feature.get("feature", {}).get("type") and
                        str(item.get("osm_id")) == str(feature.get("feature", {}).get("id"))
                        for item in osm_anchor.get("matches", []) for feature in spatial.get("features", []))
                for candidate in source_entity_candidates:
                    candidate_key = (round(candidate["candidate_coordinates"]["lat"], 7),
                                     round(candidate["candidate_coordinates"]["lon"], 7))
                    for feature_item in spatial.get("features", []):
                        feature = feature_item.get("feature") or {}
                        if (feature.get("lat") is None or feature.get("lon") is None
                                or (round(float(feature["lat"]), 7), round(float(feature["lon"]), 7)) != candidate_key):
                            continue
                        tags = feature.get("tags") or {}
                        matched_tags = [{"key": key, "value": value} for key, value in category_predicates
                                        if tags.get(key) == value]
                        if matched_tags:
                            candidate["osm_category_evidence"].append({"tags": matched_tags, "feature": feature})
                    if candidate["osm_category_evidence"]:
                        candidate["category_status"] = "verified_at_equal_coordinate"
                spatial["source_entity_candidates"] = source_entity_candidates
                spatial["source_entity_candidate_count"] = len(source_entity_candidates)
                if spatial["status"] == "verified":
                    status = "completed"
                    result_names = []
                    for item in spatial.get("features", []):
                        feature = item.get("feature", {})
                        name = str(feature.get("name") or "").strip()
                        if not name:
                            name = (f"Unnamed {item.get('category', 'amenity')} OSM feature "
                                    f"{feature.get('type', 'object')}/{feature.get('id', 'unknown')}")
                        if name not in result_names:
                            result_names.append(name)
                    summary = (f"A {radius_m:g}-metre Haversine radius query found: "
                               f"{'; '.join(result_names)}. Categories: {'; '.join(spatial['categories'])}.")
                elif spatial["status"] == "no_match":
                    status = "completed"
                    summary = f"No OSM amenity features were observed within {radius_m:g} metres of {anchor_name}."
                else:
                    status = "incomplete"
                    summary = "The live OSM amenity-radius lookup did not complete; the category set is unresolved."
            data = {"amenity_radius_search": spatial, "source_files_used": source_files}
            if status == "completed" and spatial.get("status") == "verified":
                result_names = []
                for item in spatial.get("features", []):
                    feature = item.get("feature", {})
                    name = str(feature.get("name") or "").strip()
                    if not name:
                        name = (f"Unnamed {item.get('category', 'amenity')} OSM feature "
                                f"{feature.get('type', 'object')}/{feature.get('id', 'unknown')}")
                    if name not in result_names:
                        result_names.append(name)
                data["resolved_spatial_answer"] = {"answer": "; ".join(result_names),
                                                   "categories": spatial["categories"],
                                                   "radius_m": radius_m, "anchor_name": anchor_name,
                                                   "source": spatial["source"],
                                                   "source_binding": spatial.get("source_binding"),
                                                   "snapshot_timestamp": spatial.get("snapshot_timestamp"),
                                                   "temporal_basis": spatial.get("temporal_basis"),
                                                   "history_cutoff": spatial.get("history_cutoff"),
                                                   "limitations": spatial.get("limitations", []),
                                                   "feature_count": len(spatial["features"]),
                                                   "request_audit": spatial.get("request_audit", []),
                                                   "feature_evidence": spatial["features"],
                                                   "source_entity_candidates": source_entity_candidates}
            elif status == "completed" and spatial.get("status") == "no_match":
                data["resolved_spatial_answer"] = {"answer": "No amenities found", "radius_m": radius_m,
                                                   "anchor_name": anchor_name, "source": spatial.get("source", "entity coordinate source"),
                                                   "source_entity_candidates": source_entity_candidates}
            return {"summary": summary, "conclusion": summary, "tool_used": "table", "status": status,
                    "evidence_gaps": [] if status == "completed" else ["Live OSM amenity-radius lookup did not complete; the category set is unresolved."],
                    "data": data, "trace": ["Named anchor resolved from original entity CSV coordinates.",
                                               "Radius evaluated in metres with Haversine against tagged OSM features."]}

        from .osm_category_evidence import _category_terms, nearest_category_features
        requested_categories = _category_terms(question)
        direct_category_attempt = None
        # Explicit spatial category questions require measured map-category
        # evidence even when the planner omitted an OSM branch. In particular,
        # repeated-name anchors can make generated all-pairs SQL exceed row
        # limits before any spatial work is executed; the direct category path
        # ranks map features per anchor without materializing that Cartesian
        # candidate table.
        # The planner inserts one explicit OSM category-evidence branch for
        # nearest-category questions. Do not repeat the whole regional OSM
        # scan from every unrelated CSV/anchor branch just because the user
        # question mentions both a category and distance.
        direct_category_task = not has_planner_branch or (
            branch_requests_osm
            and bool(re.search(
                r"\b(?:search|retrieve|find)\b.{0,180}\b(?:OSM|OpenStreetMap)\b"
                r".{0,120}\bfeatures?\b.{0,80}\btagged\b",
                branch_task, re.I | re.S,
            ))
        )
        if (direct_category_task and task_kind in {None, "compute", "retrieve", "verify"} and requested_categories
                and re.search(r"\b(nearest|closest|near|nearby|close\s+to|around|within|adjacent|beside|neighbou?r(?:s|hood)?|next\s+to|right\s+by)\b", question, re.I)
                and re.search(r"\b(near|nearby|close\s+to|around|within|adjacent|beside|by|at|from|to|in|neighbou?rs?|next\s+to|north\s+of|south\s+of|east\s+of|west\s+of)\b", question, re.I)):
            from .point_sources import load_point_records
            point_records = load_point_records(pointers)
            anchor_records = self._exact_spatial_anchor_records(question, point_records)
            anchor_rows = sorted({(record["lat"], record["lon"]) for record in anchor_records})
            anchor_name = ""
            osm_anchor = None
            intersection_resolution = None
            intersection_patterns = (
                r"\bwhere\s+(.+?)\s+(?:meets|intersects)\s+(.+?)\s*[?.!]*$",
                r"\b(?:intersection|junction|corner)\s+of\s+(.+?)\s+(?:and|&)\s+(.+?)\s*[?.!]*$",
            )
            road_match = next((match for pattern in intersection_patterns
                               if (match := re.search(pattern, question.strip(), re.I))), None)
            if road_match:
                # An exact CSV hit for only one road label is not an intersection
                # anchor. Resolve the shared road junction before using any point row.
                anchor_rows = []
            if not anchor_rows:
                if road_match:
                    road_a, road_b = [part.strip(" \t\r\n'\"`.,;:!?()[]{}")
                                      for part in road_match.groups()]
                    anchor_name = f"{road_a} & {road_b}"
                    from .osm_category_evidence import resolve_osm_road_intersection
                    intersection_resolution = resolve_osm_road_intersection(road_a, road_b)
                    osm_anchor = intersection_resolution
                    if intersection_resolution.get("status") == "verified":
                        anchor_rows = sorted({(float(item["lat"]), float(item["lon"]))
                                              for item in intersection_resolution.get("matches", [])})
                patterns = (
                    r"\b(?:north|south|east|west)\s+of\s+(.+?)\s*[?.!]*$",
                    r"\b(?:in\s+the\s+vicinity\s+of|in\s+vicinity\s+of|in\s+the\s+area\s+of|"
                    r"in\s+the\s+neighbou?rhood\s+of|around|near|by|at|from|to|in)\s+"
                    r"(.+?)\s*[?.!]*$",
                )
                if intersection_resolution is None:
                    names = [match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}")
                             for pattern in patterns
                             if (match := re.search(pattern, question.strip(), re.I))]
                    anchor_name = next((name for name in names if name), "")
                if anchor_name and intersection_resolution is None:
                    from .osm_category_evidence import resolve_osm_named_anchor
                    from ..llm_mode import DATASET_REGION
                    osm_anchor = resolve_osm_named_anchor(anchor_name, DATASET_REGION.get())
                    if osm_anchor.get("status") in {"unique", "ambiguous"} and osm_anchor.get("matches"):
                        # Keep all exact-name/alias locations as separate anchors.
                        # Downstream category results remain per-anchor, so an
                        # ambiguous place is never collapsed to a fabricated winner.
                        anchor_rows = sorted({(float(item["lat"]), float(item["lon"]))
                                              for item in osm_anchor["matches"]})
                if not anchor_rows:
                    status = ("no_match" if osm_anchor and osm_anchor.get("status") == "no_match"
                              else "incomplete")
                    reason = ("OpenStreetMap did not return a shared node for both named road ways."
                              if intersection_resolution is not None else
                              "No exact CSV anchor was found and OSM yielded no exact-name coordinate matches.")
                    detail = {
                        "status": status, "anchor_name": anchor_name,
                        "osm_anchor_resolution": osm_anchor,
                        "reason": reason,
                    }
                    return {"summary": detail["reason"], "conclusion": detail["reason"],
                            "tool_used": "table", "status": status,
                            "evidence_gaps": [detail["reason"]],
                            "data": {"direct_category_search": detail, "anchor_name": anchor_name,
                                     "anchor_record_count": 0, "anchor_coordinate_count": 0}}

            # Search the OSM category source directly. A duplicate source name
            # yields per-coordinate results rather than being collapsed or
            # discarded merely because there is no universal single winner.
            direct_category_attempt = nearest_category_features(
                question, anchor_rows, radius_m=None, source_records=None)
            # Link a tagged map feature back to source names that occupy the
            # same serialized coordinate. CSV and OSM store different decimal
            # precision, so compare their canonical seven-decimal coordinate
            # keys; this is a coordinate equality join, not a distance radius.
            source_names_by_coordinate = {}
            for row in point_records:
                try:
                    key = (round(float(row["lat"]), 7), round(float(row["lon"]), 7))
                except (KeyError, TypeError, ValueError):
                    continue
                name = str(row.get("name") or "").strip()
                if name:
                    source_names_by_coordinate.setdefault(key, set()).add(name)
            for feature_match in direct_category_attempt.get("matches", []):
                point = feature_match.get("candidate_coordinates") or {}
                if point.get("lat") is None or point.get("lon") is None:
                    continue
                key = (round(float(point["lat"]), 7), round(float(point["lon"]), 7))
                feature_name = str(feature_match.get("candidate_name") or "").strip().casefold()
                aliases = sorted(name for name in source_names_by_coordinate.get(key, set())
                                 if name.casefold() != feature_name)
                if aliases:
                    feature_match["source_coordinate_matches"] = {
                        "coordinate_key": {"lat": key[0], "lon": key[1]},
                        "source_names": aliases,
                        "join": "equal coordinate after canonicalizing to seven decimal places",
                    }
            direct_category_attempt["anchor_resolution"] = (
                {"method": "exact_source_name", "matched_rows": len(anchor_records)}
                if anchor_records else
                {"method": ("shared_osm_road_node" if intersection_resolution is not None else
                            "exact_name_osm_geocoding" if osm_anchor and osm_anchor.get("status") == "unique"
                            else "all_exact_name_osm_geocoding_matches"), "anchor_name": anchor_name,
                 "status": osm_anchor.get("status") if osm_anchor else None,
                 "matches": osm_anchor.get("matches", []) if osm_anchor else []}
            )
            if direct_category_attempt.get("status") in {"verified", "no_match", "incomplete"}:
                per_anchor = []
                for item in direct_category_attempt.get("matches", []):
                    anchor = item.get("anchor") or {
                        "lat": item.get("anchor_lat"), "lon": item.get("anchor_lon")}
                    distance = item.get("distance_m", item.get("distance"))
                    per_anchor.append({"anchor": anchor, "candidate": item.get("candidate_name"),
                                       "distance_m": distance})
                if direct_category_attempt.get("answer"):
                    summary = ("OpenStreetMap verifies the nearest requested category match: "
                               f"{direct_category_attempt['answer']}.")
                elif direct_category_attempt.get("status") == "verified":
                    summary = ("OpenStreetMap found per-anchor nearest-category results; no single name "
                               f"covers every anchor: {json.dumps(per_anchor, ensure_ascii=False)}")
                else:
                    summary = ("OpenStreetMap did not verify a nearest-category result for every resolved "
                               f"anchor: {json.dumps(direct_category_attempt.get('errors', []), ensure_ascii=False)}")
                resolution = {
                    "answer": direct_category_attempt.get("answer"),
                    "search_radius_m": direct_category_attempt.get("search_radius_m"),
                    "direction_predicate": direct_category_attempt.get("direction_predicate"),
                    "source": direct_category_attempt.get("source"),
                    "source_binding": direct_category_attempt.get("source_binding"),
                    "snapshot_timestamp": direct_category_attempt.get("snapshot_timestamp"),
                    "category_feature_evidence": direct_category_attempt.get("matches", []),
                    "category_candidate_limit_per_anchor": direct_category_attempt.get("limit_per_anchor"),
                    "coverage_note": direct_category_attempt.get("coverage_note"),
                }
                resolved = direct_category_attempt.get("status") in {"verified", "no_match"}
                return {"summary": summary, "conclusion": summary, "tool_used": "table",
                        "status": "completed" if resolved else "incomplete",
                        "evidence_gaps": [] if resolved else direct_category_attempt.get("errors", [summary]),
                        "data": {"direct_category_search": direct_category_attempt,
                                 "anchor_name": (anchor_records[0]["name"] if anchor_records else anchor_name),
                                 "anchor_record_count": len(anchor_records),
                                 "anchor_coordinate_count": len(anchor_rows),
                                 "resolved_spatial_answer": resolution},
                        "trace": ["Resolved the named anchor from exact CSV coordinates or unique exact-name OSM geocoding.",
                                  "Queried the requested OSM category and direction.",
                                  "Preserved per-anchor nearest results without an arbitrary single-row collapse."]}

        from .text2sql import Text2SQLExecutor
        result = Text2SQLExecutor(llm_client).execute(query, target, pointers, original_query=question)
        # A coordinate-only table cannot establish POI category. When a
        # spatial candidate query asks for a category, enrich its observed
        # name/coordinate rows from an independent, timestamped OSM history
        # source. If OSM is unavailable, keep that gap explicit; never infer a
        # category from the business name.
        if requested_categories:
            result_data = result.get("data")
            rows = result_data.get("rows", []) if isinstance(result_data, dict) else []
            from .osm_category_evidence import (has_ranked_candidate_coordinates,
                                                nearest_category_features,
                                                verify_ranked_candidates,
                                                _snapshot_timestamp,
                                                _normalize_candidate_rows)
            if has_ranked_candidate_coordinates(rows):
                resolution = None
                if direct_category_attempt is not None and isinstance(result_data, dict):
                    result_data["direct_category_search"] = direct_category_attempt
                snapshot = _snapshot_timestamp()
                verification = (verify_ranked_candidates(question, rows, llm_client=llm_client) if not snapshot else
                                {"status": "not_applicable", "reason": "An explicit OSM snapshot is configured; lifetime category unions are not used.",
                                 "snapshot_timestamp": snapshot, "matches": [], "errors": []})
                result_data["category_verification"] = verification
                if verification.get("status") == "verified":
                    matches = verification.get("matches", [])
                    result["summary"] += (
                        f" OSM history verified {len(matches)} category-tagged candidate version(s); "
                        "object IDs, version timestamps, tags and coordinate matches are included in data.category_verification."
                    )
                    result["conclusion"] = result["summary"]
                    from ..evidence.spatial_answer import resolve_nearest_answer
                    resolution = resolve_nearest_answer(question, result_data)
                    if resolution is not None:
                        result_data["resolved_spatial_answer"] = resolution
                        result["summary"] += (
                            f" All measured anchors agree on the nearest category-verified name under the "
                            f"source SQL metric: {resolution['answer']}. "
                            f"Category time basis: {resolution['temporal_basis']}."
                        )
                        result["conclusion"] = result["summary"]
                elif verification.get("status") in {"incomplete", "no_match"}:
                    result.setdefault("evidence_gaps", []).append(
                        "The source table has no category field and OSM history supplied no verified category match."
                    )
                if (resolution is None and direct_category_attempt is None
                        and re.search(r"\b(nearest|closest|close to|next to|right by|adjacent|east|west|north|south)\b", question, re.I)):
                    normalized = _normalize_candidate_rows(rows) or []
                    anchors = sorted({(float(row["anchor_lat"]), float(row["anchor_long"]))
                                      for row in normalized})
                    from .point_sources import load_point_records
                    direct = nearest_category_features(question, anchors,
                                                       source_records=load_point_records(pointers))
                    result_data["direct_category_search"] = direct
                    if direct.get("answer"):
                        search_radius_m = direct.get("search_radius_m")
                        radius_description = (
                            f"a recorded {float(search_radius_m):g}-metre search radius"
                            if search_radius_m is not None
                            else "no fixed distance cutoff"
                        )
                        resolution = {
                            "answer": direct["answer"],
                            "search_radius_m": direct["search_radius_m"],
                            "direction_predicate": direct["direction_predicate"],
                            "source": direct["source"],
                            "source_binding": direct.get("source_binding"),
                            "snapshot_timestamp": direct.get("snapshot_timestamp"),
                            "request_audit": direct.get("request_audit", []),
                            "category_feature_evidence": direct["matches"],
                            "coverage_note": direct["coverage_note"],
                        }
                        result_data["resolved_spatial_answer"] = resolution
                        result["evidence_gaps"] = [gap for gap in result.get("evidence_gaps", [])
                                                   if "category" not in gap.casefold()]
                        result["summary"] += (
                            f" Direct category-tagged map search selected {direct['answer']} with "
                            f"{radius_description}; direction constraint: "
                            f"{direct.get('direction_predicate') or 'none'}."
                        )
                        result["conclusion"] = result["summary"]
        return result

    def _process_file(self, file_path: str, query: str,
                      pointer: dict, trace: list[str]) -> dict:
        """处理单个文件"""
        import csv

        suffix = Path(file_path).suffix.lower()
        if suffix not in {".csv", ".tsv"}:
            raise ValueError(f"TableTool supports only .csv and .tsv; received {suffix!r}: {file_path}")
        # 读取 CSV/TSV
        raw_rows = []
        raw_headers = []
        with open(file_path, "r", encoding="utf-8-sig", errors="strict", newline="") as f:
            reader = csv.reader(f, delimiter="\t" if suffix == ".tsv" else ",", strict=True)
            raw_headers = next(reader, [])
            raw_rows = list(reader)
        if not raw_headers:
            raise ValueError(f"Table source has no header: {file_path}.")
        if not raw_rows:
            raise ValueError(f"Table source has no data rows: {file_path}.")
        if any(len(row) != len(raw_headers) for row in raw_rows):
            raise ValueError(f"Table source has a row whose field count differs from its header: {file_path}.")

        # CSV.DictReader silently overwrites values when a header is duplicated.
        # Preserve every source column, while safely collapsing only duplicate
        # columns whose full contents are identical. Conflicting duplicates get
        # stable positional names and are reported as ambiguous if the query
        # asks for their shared original name.
        headers = [str(header).strip() for header in raw_headers]
        # Some exported CSVs contain a leading dataframe index with no header.
        # Keep every source value and expose that column under a stable,
        # positional name; do not drop it or infer a business-field meaning.
        nonblank_headers = {header for header in headers if header}
        normalized_headers: list[str] = []
        for index, header in enumerate(headers):
            if header:
                normalized_headers.append(header)
                continue
            output_header = f"__unnamed_column_{index + 1}"
            suffix = 2
            while output_header in nonblank_headers or output_header in normalized_headers:
                output_header = f"__unnamed_column_{index + 1}_{suffix}"
                suffix += 1
            normalized_headers.append(output_header)
            trace.append(
                f"第 {index + 1} 列原始表头为空；本次读取中保留原列并命名为 "
                f"{output_header!r}，不推断其业务含义"
            )
        headers = normalized_headers
        first_position: dict[str, int] = {}
        occurrence: dict[str, int] = {}
        kept_positions: list[int] = []
        conflicting_duplicates: list[str] = []
        unique_headers: list[str] = []
        used_headers: set[str] = set()
        for index, header in enumerate(headers):
            occurrence[header] = occurrence.get(header, 0) + 1
            if header not in first_position:
                first_position[header] = index
                output_header = header
            else:
                first_index = first_position[header]
                if all(row[index] == row[first_index] for row in raw_rows):
                    trace.append(
                        f"重复表头 {header!r} 的第 {index + 1} 列与第 {first_index + 1} 列逐行相同；"
                        "仅在本次读取中合并完全相同的列"
                    )
                    continue
                conflicting_duplicates.append(header)
                output_header = f"{header}__{occurrence[header]}"
                while output_header in used_headers:
                    occurrence[header] += 1
                    output_header = f"{header}__{occurrence[header]}"
                trace.append(
                    f"重复表头 {header!r} 的数据列不同；保留为独立列 {output_header!r}"
                )
            if output_header in used_headers:
                raise ValueError(f"Table header normalization produced a duplicate name {output_header!r}: {file_path}.")
            used_headers.add(output_header)
            unique_headers.append(output_header)
            kept_positions.append(index)
        rows = [
            {header: raw_row[position] for header, position in zip(unique_headers, kept_positions)}
            for raw_row in raw_rows
        ]

        ambiguous_requested = []
        for header in set(conflicting_duplicates):
            mentioned = re.search(rf"(?<!\w){re.escape(header)}(?!\w)", query, re.IGNORECASE)
            schema_description = re.search(
                rf"\b(?:duplicate|ambiguous|repeated)\s+['\"`]?{re.escape(header)}['\"`]?\s+"
                rf"(?:headers?|columns?)\b",
                query,
                re.IGNORECASE,
            )
            if mentioned and not schema_description:
                ambiguous_requested.append(header)
        if ambiguous_requested:
            trace.append(f"查询引用了含冲突重复列的原始列名，无法唯一确定字段：{ambiguous_requested}")
            return {
                "file": file_path,
                "rows_matched": len(rows),
                "headers": unique_headers,
                "result": {
                    "aggregation_supported": False,
                    "reason": "ambiguous_duplicate_headers",
                    "ambiguous_columns": ambiguous_requested,
                    "available_columns": unique_headers,
                },
            }

        trace.append(f"读取 {file_path}: {len(rows)} 行")

        # 根据 query 意图执行操作
        result = self._execute_intent(rows, unique_headers, query, pointer, trace)

        return {
            "file": file_path,
            "rows_matched": len(rows),
            "result": result,
            "headers": unique_headers,
        }

    def _execute_intent(self, rows: list[dict], headers: list[str],
                        query: str, pointer: dict, trace: list[str]) -> Any:
        """根据查询意图执行操作"""
        query_lower = query.lower()

        # Parse explicit predicates before the whole-file count shortcut.
        # Phrases such as "number of matching rows" often accompany a
        # filtered SUM/COUNT; treating them as a raw file-count request here
        # silently bypasses the requested filter and aggregation.
        filter_specs = self._extract_filter_specs(query, headers)

        # A request for the dataset's total record count is about the whole
        # file only when it has no explicit row predicates. Keep this ahead of
        # keyword filtering so a file-wide count does not lose rows based on
        # terms appearing in filenames or the query text.
        if self._asks_total_row_count(query_lower) and not filter_specs:
            trace.append(f"全表行数统计: {len(rows)} 行（不含表头，未按关键词筛选）")
            return {
                "total_rows": len(rows),
                "count_type": "all_data_rows",
                "header_excluded": True,
                "filtered": False,
            }

        # A table-wide grouped count is a structured operation, not a keyword
        # search. Execute it against all rows unless the request contains an
        # explicit field filter; otherwise words such as "count" and the
        # column name itself can spuriously filter the table before grouping.
        if self._asks_grouped_count(query_lower) and not filter_specs:
            return self._count_by_category(rows, headers, query, pointer, trace)

        # Execute explicit field predicates as structured filters. This covers
        # natural language clauses and SQL-like IN/equality/contains syntax;
        # it does not infer location-specific aliases.
        if filter_specs:
            header_pattern = "|".join(
                re.escape(header) for header in sorted(headers, key=len, reverse=True)
            )
            or_pairs = re.findall(
                rf"(?<![\w])({header_pattern})\s+OR\s+({header_pattern})\s+(?:(?:is\s+)?(?:in|equals?|=))",
                query, re.IGNORECASE,
            )
            or_group_columns = {
                header.casefold() for pair in or_pairs for header in pair
            }
            filtered = []
            for row in rows:
                checks = []
                for spec in filter_specs:
                    cell = str(row.get(spec["column"], "")).strip()
                    cell_fold = cell.casefold()
                    values = [value.casefold() for value in spec["values"]]
                    if spec["operator"] == "contains":
                        checks.append(any(value in cell_fold for value in values))
                    else:
                        components = {part.strip().casefold() for part in re.split(r"[/|;]", cell)}
                        checks.append(any(value == cell_fold or value in components for value in values))
                if or_group_columns:
                    or_checks = [
                        check for check, spec in zip(checks, filter_specs)
                        if spec["column"].casefold() in or_group_columns
                    ]
                    and_checks = [
                        check for check, spec in zip(checks, filter_specs)
                        if spec["column"].casefold() not in or_group_columns
                    ]
                    matched = bool(or_checks) and any(or_checks) and all(and_checks)
                else:
                    matched = all(checks)
                if matched:
                    filtered.append(row)
            trace.append(
                f"结构化字段筛选: {len(rows)} 行 → {len(filtered)} 行匹配 "
                f"({json.dumps(filter_specs, ensure_ascii=False)})"
            )
            if not filtered:
                candidates = {}
                for spec in filter_specs:
                    column = spec["column"]
                    candidates[column] = list(dict.fromkeys(
                        str(row.get(column, "")).strip() for row in rows
                        if str(row.get(column, "")).strip()
                    ))[:30]
                return {
                    "matched_rows": [], "match_count": 0, "total_rows": len(rows),
                    "applied_filters": filter_specs, "query_matched": False,
                    "no_match": True, "candidate_values": candidates,
                    "headers": headers,
                }
            aggregate = self._execute_explicit_aggregate(filtered, headers, query, trace)
            if aggregate is not None:
                aggregate.update({"applied_filters": filter_specs, "query_matched": True})
                return aggregate
            if self._asks_grouped_count(query_lower):
                return self._count_by_category(filtered, headers, query, pointer, trace)
            return {
                "matched_rows": filtered[:20],
                "match_count": len(filtered),
                "total_rows": len(rows),
                "applied_filters": filter_specs,
                "query_matched": True,
            }

        # 筛选: 按查询关键词过滤行
        filtered = self._filter_rows(rows, query, trace, headers=headers)
        if filtered:
            # 异常检测
            if any(kw in query_lower for kw in ["异常", "anomaly", "outlier", "突然"]):
                return self._detect_anomalies(filtered, headers, trace)

            # 聚合/对比/统计: "每个...有多少"、"统计"、"数量"、"一共"
            if any(kw in query_lower for kw in ["对比", "比较", "compare", "排名", "rank", "最多",
                                                  "最少", "最高", "最低", "有多少", "数量", "count",
                                                  "统计", "一共", "总计", "总共", "每个", "group by",
                                                  "grouped by", "per ", "each "]):
                return self._count_by_category(filtered, headers, query, pointer, trace)

            # 趋势
            if any(kw in query_lower for kw in ["趋势", "变化", "增长", "trend"]):
                return self._analyze_trend(filtered, headers, trace)

            # 有筛选结果: 返回匹配的行
            return {
                "matched_rows": filtered[:20],
                "match_count": len(filtered),
                "total_rows": len(rows),
                "query_matched": True,
            }

        trace.append("The query matched no rows and did not request a supported full-table operation.")
        return {
            "matched_rows": [], "match_count": 0, "total_rows": len(rows),
            "query_matched": False, "no_match": True,
        }

    @staticmethod
    def _extract_filter_specs(query: str, headers: list[str]) -> list[dict]:
        specs = []
        header_pattern = "|".join(re.escape(h) for h in sorted(headers, key=len, reverse=True))
        if not header_pattern:
            return specs
        for column in sorted(headers, key=len, reverse=True):
            # Unnamed CSV index columns are represented by an empty header.
            # They are positional metadata, not user-queryable fields; letting
            # the empty regex match arbitrary prose (for example "is Eunos")
            # creates a bogus filter against the index values and zeroes valid
            # entity lookups.
            if not column.strip():
                continue
            # Accept an explicit short label followed by the full header,
            # e.g. "PA (Planning Area) = 'Tampines'". The alias remains
            # query-supplied; this does not add domain-specific mappings.
            column_ref = (
                rf"(?:{re.escape(column)}(?:\s*\([^)]{{1,80}}\))?|[A-Z][A-Z0-9_ ]{{0,20}}"
                rf"\(\s*{re.escape(column)}\s*\))"
            )
            pattern = re.compile(
                rf"(?<![\w])(?:(?P<left_column>{header_pattern})\s+OR\s+)?{column_ref}"
                rf"\s*(?P<op>is\s+exactly|equals?(?:\s+to)?|contains|(?:is\s+)?in|is(?!\s+(?:exactly|in))|=|:)\s*(?P<tail>.*?)"
                rf"(?=(?:\s*[,;]?\s*(?:AND|OR)\s+(?:{header_pattern})\b)|[.;\n]|$)",
                re.IGNORECASE | re.DOTALL,
            )
            match = pattern.search(query)
            if not match:
                continue
            tail = match.group("tail").strip()
            list_match = None
            if match.group("op").casefold().endswith("in") and re.match(r"\s*[\[\{(]", tail):
                list_match = re.search(r"[\[\{(](.*?)[\]})]", tail)
            if list_match:
                values = [
                    item.strip().strip("'\"` ")
                    for item in list_match.group(1).split(",")
                    if item.strip().strip("'\"` ")
                ]
            else:
                values = [a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", tail)]
            if not values:
                plain = re.search(r"(?:substring\s+)?([^,;\s]+)", tail, re.IGNORECASE)
                values = [plain.group(1).strip("'\"()") ] if plain else []
            if values:
                operator = match.group("op").casefold().split()[0]
                spec_columns = [column]
                left_column = match.group("left_column")
                if left_column:
                    resolved_left = next(
                        (header for header in headers if header.casefold() == left_column.casefold()),
                        None,
                    )
                    if resolved_left and resolved_left not in spec_columns:
                        spec_columns.append(resolved_left)
                for spec_column in spec_columns:
                    specs.append({
                        "column": spec_column,
                        "operator": "contains" if operator == "contains" else "equals",
                        "values": values,
                    })
        return specs

    @staticmethod
    def _execute_explicit_aggregate(rows: list[dict], headers: list[str],
                                    query: str, trace: list[str]) -> dict | None:
        sum_columns = re.findall(
            r"\bSUM\s*\(\s*(?:CAST\s*\(\s*)?([A-Za-z_][\w .-]*?)"
            r"(?:\s+AS\s+[A-Za-z_][\w]*)?\s*\)\s*\)",
            query, re.IGNORECASE,
        )
        if not sum_columns:
            # Planner branches often express aggregates as "sum Pop" rather
            # than SQL. Resolve only names that exist in this table's schema.
            for header in headers:
                if re.search(
                    rf"\b(?:sum|summing)\s+(?:the\s+)?(?:values?\s+of\s+)?{re.escape(header)}\b",
                    query, re.IGNORECASE,
                ):
                    sum_columns.append(header)
        if not sum_columns:
            return None
        value_columns = []
        for requested in sum_columns:
            requested_col = requested.strip().strip("`'\"")
            value_col = next((h for h in headers if h.casefold() == requested_col.casefold()), None)
            if value_col is None:
                return {"aggregation_supported": False, "reason": f"SUM target column not found: {requested_col}"}
            if value_col not in value_columns:
                value_columns.append(value_col)
        # Ignore an explanatory parenthetical after the actual group column,
        # e.g. "GROUP BY DAY_TYPE (WEEKDAY vs WEEKEND)".
        group_match = re.search(r"\bGROUP(?:ED)?\s+BY\s+", query, re.IGNORECASE)
        top_match = re.search(r"\b(?:top|first)\s+(\d+)\b", query, re.IGNORECASE)
        top_n = int(top_match.group(1)) if top_match else None
        group_cols = []
        group_spec = TableTool._extract_grouping_spec(query, headers)
        if group_match:
            group_text = query[group_match.end():].lstrip()
            if group_text.startswith("(") and ")" in group_text:
                group_text = group_text[1:group_text.index(")")]
            else:
                group_text = re.split(
                    r"\s*(?:\band\s+(?:sum|summing|count|average|mean|aggregate)\b|\(|[.;\n]|\btop\s+\d+\b|\breturn\b|\bsort\s+by\b)",
                    group_text, maxsplit=1, flags=re.IGNORECASE,
                )[0]
            for name in group_text.split(","):
                requested = name.strip().strip("`'\"")
                column = next((h for h in headers if h.casefold() == requested.casefold()), None)
                if column is None:
                    return {"aggregation_supported": False, "reason": f"GROUP BY column not found: {requested}"}
                group_cols.append(column)
        elif group_spec is not None:
            group_cols.append(group_spec["label"])
        aggregations = []
        for value_col in value_columns:
            totals: dict[tuple, float] = {}
            valid_values = 0
            for row_index, row in enumerate(rows, start=1):
                try:
                    value = float(str(row.get(value_col, "")).replace(",", ""))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"SUM target {value_col!r} is not numeric at matched row {row_index}: "
                        f"{row.get(value_col)!r}"
                    ) from exc
                if group_spec is not None and not group_match:
                    group_value = TableTool._grouping_value(row, group_spec)
                    if group_value is None:
                        return {
                            "aggregation_supported": False,
                            "reason": (
                                f"Could not derive {group_spec['label']!r} from column "
                                f"{group_spec['column']!r} for every matched row."
                            ),
                        }
                    key = (group_value,)
                else:
                    key = tuple(row.get(column, "") for column in group_cols)
                totals[key] = totals.get(key, 0.0) + value
                valid_values += 1
            if not valid_values:
                return {"aggregation_supported": False, "reason": f"SUM target column is not numeric: {value_col}"}
            trace.append(f"SUM({value_col}) over {valid_values} matched rows")
            if group_cols:
                grouped_values = [
                    {**dict(zip(group_cols, key)), "sum": value}
                    for key, value in totals.items()
                ]
                if top_n is not None:
                    grouped_values = sorted(grouped_values, key=lambda item: item["sum"], reverse=True)[:top_n]
                aggregations.append({
                    "aggregation": "sum_by_group", "value_col": value_col,
                    "group_columns": group_cols,
                    "groups": grouped_values,
                    "match_count": len(rows), "valid_values": valid_values,
                })
            else:
                aggregations.append({
                    "aggregation": "sum", "value_col": value_col,
                    "sum": sum(totals.values()), "match_count": len(rows),
                    "valid_values": valid_values,
                })
        if len(aggregations) == 1:
            return aggregations[0]
        return {"aggregation": "multiple", "aggregations": aggregations,
                "match_count": len(rows), "group_columns": group_cols}

    @staticmethod
    def _asks_total_row_count(query: str) -> bool:
        """Recognize explicit requests for the total rows/records in a file."""
        chinese_patterns = (
            r"总行数|总记录数|记录总数|数据总行数|一共(?:有)?多少(?:条|行)|"
            r"共有多少(?:条|行)|有多少行|多少条(?:数据|记录)|记录数|数据行数",
        )
        english_patterns = (
            r"how many\s+(?:data\s+)?(?:rows|records)\b",
            r"(?:total|number of)\s+(?:data\s+)?(?:rows|records)\b",
            r"\b(?:row|record)\s+count\b",
        )
        return any(re.search(pattern, query, re.IGNORECASE)
                   for pattern in chinese_patterns + english_patterns)

    @staticmethod
    def _asks_grouped_count(query: str) -> bool:
        return bool(re.search(
            r"\b(?:count|number of|how many)\b.*\b(?:group(?:ed)?\s+by|per|each)\b|"
            r"\b(?:group(?:ed)?\s+by|per|each)\b.*\b(?:count|number|records?|rows?)\b|"
            r"每个.{1,40}(?:多少|数量|计数)|按.{1,40}(?:统计|计数|数量)",
            query,
            re.IGNORECASE,
        ))

    @staticmethod
    def _extract_grouping_spec(query: str, headers: list[str]) -> dict | None:
        """Resolve an explicitly named grouping column or an explicit year-from-date grouping."""
        year_from = re.search(
            r"\byear\b.{0,80}?\bfrom\s+(?:the\s+)?([A-Za-z_][\w .-]*?)"
            r"(?:\s+column\b|\s+field\b|\s+values?\b|[,.;]|$)",
            query,
            re.IGNORECASE,
        )
        if year_from:
            requested = year_from.group(1).strip().strip("`'\"")
            source = next((h for h in headers if h.casefold() == requested.casefold()), None)
            if source:
                return {"column": source, "transform": "year", "label": f"year({source})"}

        # Natural language planner output commonly says "sum Pop by Time" or
        # "count rows per month". Resolve only a real header that follows an
        # explicit grouping preposition; never pick a field from its values.
        for header in sorted(headers, key=len, reverse=True):
            if not header:
                continue
            if re.search(
                rf"\b(?:group(?:ed)?\s+by|by|per|for\s+each|each)\s+"
                rf"(?:the\s+)?{re.escape(header)}\b",
                query,
                re.IGNORECASE,
            ):
                return {"column": header, "transform": None, "label": header}
        return None

    @staticmethod
    def _grouping_value(row: dict, spec: dict) -> str | None:
        value = str(row.get(spec["column"], "")).strip()
        if not value:
            return None
        if spec.get("transform") == "year":
            match = re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", value)
            return match.group(0) if match else None
        return value

    @staticmethod
    def _extract_explicit_filters(query: str, headers: list[str]) -> dict[str, str]:
        """Extract quoted `column='value'` constraints for exact table lookups."""
        filters: dict[str, str] = {}
        for column in sorted(headers, key=len, reverse=True):
            pattern = (
                rf"(?<![\w]){re.escape(column)}\s*(?:=|:)\s*"
                rf"(?:'([^']*)'|\"([^\"]*)\")"
            )
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                filters[column] = next(value for value in match.groups() if value is not None).strip()
        return filters

    @staticmethod
    def _filter_rows(rows: list[dict], query: str,
                     trace: list[str], headers: list[str] | None = None) -> list[dict]:
        """按查询关键词过滤行"""
        # 提取查询中的关键词（去除停用词）
        stopwords = {"的", "了", "在", "是", "和", "与", "或", "有", "个", "为",
                      "这", "那", "我", "你", "他", "她", "它", "们", "到", "从",
                      "查询", "查找", "搜索", "找", "哪些", "什么", "怎么", "如何",
                      "信息", "数据", "详细", "相关", "有关", "count", "number", "records",
                      "record", "rows", "row", "group", "grouped", "by", "per", "each", "total"}
        header_terms = {
            token for header in (headers or [])
            for token in re.findall(r"[a-zA-Z0-9]+", str(header).casefold())
        }
        query_words = []
        for w in re.findall(r'[一-鿿]+|[a-zA-Z0-9]+', query.lower()):
            if w not in stopwords and w not in header_terms and len(w) > 1:
                query_words.append(w)

        if not query_words:
            raise ValueError("TableTool could not parse a supported row filter from the request.")

        filtered = []
        for row in rows:
            row_text = " ".join(str(v) for v in row.values()).lower()
            # 任一关键词匹配即可
            if any(w in row_text for w in query_words):
                filtered.append(row)

        trace.append(f"筛选: {len(rows)} 行 → {len(filtered)} 行匹配")
        return filtered

    @staticmethod
    def _count_by_category(rows: list[dict], headers: list[str],
                           query: str, pointer: dict, trace: list[str]) -> dict:
        """按类别计数（每个X有多少Y）"""
        # 从 pointer 里获取分组列（如果知道的话）
        explicit_group = TableTool._extract_grouping_spec(query, headers)
        group_col = explicit_group["column"] if explicit_group else pointer.get("column")
        group_label = explicit_group["label"] if explicit_group else group_col
        # A category column must be supplied by the retrieved pointer or named
        # explicitly in the request; never guess a different column.
        if not group_col or group_col not in headers:
            explicit = [h for h in headers if re.search(rf"(?<!\w){re.escape(h)}(?!\w)", query, re.IGNORECASE)]
            if len(explicit) != 1:
                trace.append(
                    "分组未执行：检索指针和查询均未唯一确定分组列；保留字段清单供上层按 incomplete 路由处理。"
                )
                return {
                    "aggregation_supported": False,
                    "reason": "Grouping requires one retrieved column pointer or one header explicitly named in the query.",
                    "pointer_column": group_col,
                    "available_columns": headers,
                    "matched_rows": rows[:20],
                    "match_count": len(rows),
                    "total_rows": len(rows),
                }
            group_col = explicit[0]
        count_col = pointer.get("count_column")
        if count_col and count_col not in headers:
            raise KeyError(f"Configured count column {count_col!r} is absent from the table.")

        if group_col and group_col in headers:
            # GROUP BY category → COUNT DISTINCT count_col
            groups: dict[str, set] = {}
            for r in rows:
                key = TableTool._grouping_value(r, explicit_group) if explicit_group else r.get(group_col, "未知")
                val = r.get(count_col, "") if count_col else None
                if key is None or not str(key).strip():
                    raise ValueError(f"Grouping column {group_col!r} contains an empty value.")
                if key not in groups:
                    groups[key] = set()
                if count_col and (val is None or not str(val).strip()):
                    raise ValueError(f"Count column {count_col!r} contains an empty value.")
                if count_col:
                    groups[key].add(val)
                elif not count_col:
                    groups[key].add(id(r))

            counts = {k: len(v) for k, v in groups.items()}
            sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
            trace.append(f"按 {group_label} 分组，统计 {count_col} 去重数：{len(groups)} 个类别")
            return {
                "group_col": group_label,
                "source_group_col": group_col,
                "count_col": count_col,
                "counts": dict(sorted_counts),
                "total_categories": len(groups),
                "total_rows": len(rows),
            }

        raise ValueError("The requested table count cannot run without an explicit count column.")

    @staticmethod
    def _detect_anomalies(rows: list[dict], headers: list[str],
                          trace: list[str]) -> dict:
        """异常检测"""
        # Analyze only columns that are numeric across every row.
        numeric_cols = []
        for h in headers:
            values = [r.get(h) for r in rows]
            if values and all(value not in (None, "") for value in values):
                try:
                    [float(value) for value in values]
                except (ValueError, TypeError):
                    continue
                numeric_cols.append(h)
        if not numeric_cols:
            raise ValueError("Anomaly detection found no fully numeric columns in the table.")

        anomalies = []
        for col in numeric_cols:
            values = [(r.get(col), r) for r in rows]
            nums = [float(value) for value, _ in values]
            mean = sum(nums) / len(nums)
            std = (sum((x - mean) ** 2 for x in nums) / len(nums)) ** 0.5
            if std == 0:
                continue
            for val, row in values:
                zscore = (float(val) - mean) / std
                if abs(zscore) > 2:
                    anomalies.append({
                        "column": col,
                        "value": val,
                        "zscore": round(zscore, 2),
                        "row": row,
                    })

        trace.append(f"异常检测: 发现 {len(anomalies)} 个异常值")
        return {"anomalies": anomalies, "numeric_columns": numeric_cols}

    @staticmethod
    def _aggregate_compare(rows: list[dict], headers: list[str],
                           query: str, trace: list[str]) -> dict:
        """聚合对比"""
        # 找分组列和数值列
        group_col = None
        value_col = None
        for h in headers:
            if any(kw in h.lower() for kw in ["id", "code", "name", "type", "category"]):
                group_col = h
            try:
                float(rows[0].get(h, ""))
                value_col = h
            except (ValueError, TypeError):
                pass

        if group_col and value_col:
            groups = {}
            for r in rows:
                key = r.get(group_col, "unknown")
                try:
                    val = float(r.get(value_col, 0))
                    groups[key] = groups.get(key, [])
                    groups[key].append(val)
                except (ValueError, TypeError):
                    continue

            # 计算每组的汇总
            summary = {}
            for key, vals in groups.items():
                summary[key] = {
                    "count": len(vals),
                    "sum": sum(vals),
                    "mean": sum(vals) / len(vals) if vals else 0,
                    "max": max(vals) if vals else 0,
                    "min": min(vals) if vals else 0,
                }

            # 排序
            sorted_summary = sorted(summary.items(),
                                   key=lambda x: x[1].get("mean", 0),
                                   reverse=True)
            trace.append(f"聚合对比: {len(groups)} 个分组")
            return {"groups": dict(sorted_summary[:20]), "group_col": group_col, "value_col": value_col}

        return {"rows_count": len(rows), "headers": headers}

    @staticmethod
    def _analyze_trend(rows: list[dict], headers: list[str],
                       trace: list[str]) -> dict:
        """趋势分析"""
        return {"trend": "趋势分析需要时间序列数据", "rows": len(rows)}

    @staticmethod
    def _basic_stats(rows: list[dict], headers: list[str],
                     trace: list[str]) -> dict:
        """基本统计"""
        return {
            "total_rows": len(rows),
            "columns": headers[:10],
            "sample": rows[:3],
        }

    @staticmethod
    def _summarize_results(results: list[dict], query: str) -> str:
        """汇总结果"""
        summaries = []
        for r in results:
            file_result = r.get("result", {})
            if isinstance(file_result, dict):
                if file_result.get("count_type") == "all_data_rows":
                    row_unit = "数据行（不含表头）" if file_result.get("header_excluded") else "行"
                    summaries.append(f"{r['file']}: 全表共 {file_result.get('total_rows', 0)} {row_unit}")
                elif "anomalies" in file_result and file_result["anomalies"]:
                    a = file_result["anomalies"][0]
                    summaries.append(f"{r['file']}: 发现异常 {a['column']}={a['value']} (z-score={a['zscore']})")
                elif "counts" in file_result:
                    # 分组统计: "每个X有多少Y"
                    counts = file_result["counts"]
                    group_col = file_result.get("group_col", "类别")
                    items = [f"{k}: {v}" for k, v in list(counts.items())[:20]]
                    summaries.append(f"{r['file']}: 按 {group_col} 统计 → {{{', '.join(items)}}}")
                elif "groups" in file_result:
                    summaries.append(f"{r['file']}: {len(file_result['groups'])} 个分组")
                elif file_result.get("aggregation") == "sum":
                    summaries.append(f"{r['file']}: {file_result.get('value_col')} 合计 {file_result.get('sum')}（{file_result.get('match_count')} 行）")
                elif file_result.get("aggregation") == "sum_by_group":
                    summaries.append(f"{r['file']}: SUM({file_result.get('value_col')}) 按 {file_result.get('group_columns')} 分组，共 {len(file_result.get('groups', []))} 组")
                elif file_result.get("aggregation") == "multiple":
                    parts = []
                    for item in file_result.get("aggregations", []):
                        if item.get("aggregation") == "sum_by_group":
                            groups = item.get("groups", [])
                            rendered = ", ".join(
                                f"{g.get(file_result.get('group_columns', ['group'])[0])}: {g.get('sum')}"
                                for g in groups
                            )
                            parts.append(f"{item.get('value_col')} 按组汇总 {{{rendered}}}")
                        else:
                            parts.append(f"{item.get('value_col')} 合计 {item.get('sum')}")
                    summaries.append(f"{r['file']}: " + "; ".join(parts) + f"（{file_result.get('match_count')} 行）")
                elif file_result.get("no_match"):
                    summaries.append(f"{r['file']}: 显式条件未命中（0/{file_result.get('total_rows', '?')} 行）；候选值={file_result.get('candidate_values', {})}")
                elif file_result.get("aggregation_supported") is False:
                    summaries.append(f"{r['file']}: 聚合未执行，{file_result.get('reason', 'schema mismatch')}")
                elif "matched_rows" in file_result and file_result["matched_rows"]:
                    count = file_result["match_count"]
                    summaries.append(f"{r['file']}: 匹配 {count} 行 → {file_result['matched_rows'][:3]}")
                else:
                    summaries.append(f"{r['file']}: {file_result.get('total_rows', '?')} 行数据")
        return "; ".join(summaries) if summaries else "执行完成"

