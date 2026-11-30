"""Model-bound, validated operations on observed spatial source schemas."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from pyproj import CRS, Transformer
from shapely.geometry import shape
from shapely.ops import transform
from shapely.strtree import STRtree
from shapely import make_valid
from shapely.validation import explain_validity

from ..llm_mode import invoke_llm
from ..agent.tool_calls import invoke_operation
from ..token_budget import count_payload_tokens, count_tokens, prefix_by_tokens

logger = logging.getLogger(__name__)


def _spatial_request_tokens(prompt: str, schema: dict, *, max_tokens: int = 2048) -> int:
    return count_payload_tokens({
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": schema},
        "max_tokens": max_tokens,
    }, envelope_tokens=256)


def _normalize_label(value):
    """Normalize a label for exact/contained matching against observed name fields."""
    import re
    return " ".join(re.findall(r"[\w]+", str(value).casefold(), flags=re.UNICODE))


def _resolve_observed_alias_filters(layer, filters):
    """Resolve a missing anchor label to an observed name/address property value.

    The resolver only reads the loaded source records. It prefers exact normalized
    values, then contained phrases in name/address-like fields, and returns exact
    source field/value filters for the normal deterministic executor. It never
    invents coordinates or returns a model-generated entity match.
    """
    import re
    if not filters:
        return filters, []

    def matched(rows, selected):
        by_field = defaultdict(set)
        for item in selected:
            by_field[item["field"]].add(item["value"])
        return [row for row in rows if all(
            str(row["properties"].get(field)) in values
            for field, values in by_field.items())]

    rows = layer["records"]
    if matched(rows, filters):
        return filters, []

    label_field = re.compile(r"(?:name|alias|building|address|street|location|site|place|title)", re.I)
    fields = sorted(
        (field for field in layer["profile"]["fields"] if label_field.search(field)),
        key=lambda field: (field.casefold() != "name", field.casefold()),
    )
    resolved, events = [], []
    for item in filters:
        requested = str(item["value"])
        needle = _normalize_label(requested)
        if len(needle) < 4:
            resolved.append(item)
            continue

        exact_by_field = defaultdict(dict)
        for row in rows:
            for field in fields:
                raw = row["properties"].get(field)
                if raw is None:
                    continue
                observed = str(raw)
                if _normalize_label(observed) == needle:
                    exact_by_field[field][row["index"]] = observed

        candidates = exact_by_field
        match_kind = "exact_normalized"
        if not candidates:
            contained_by_field = defaultdict(dict)
            for row in rows:
                for field in fields:
                    raw = row["properties"].get(field)
                    if raw is None:
                        continue
                    observed = str(raw)
                    if re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", _normalize_label(observed)):
                        contained_by_field[field][row["index"]] = observed
            candidates = contained_by_field
            match_kind = "observed_label_alias"

        if not candidates:
            resolved.append(item)
            continue

        # Exact values outrank aliases. Within a match tier, prefer the
        # originally requested field, then the canonical NAME field, then the
        # narrowest single observed field match to avoid widening the anchor.
        chosen_field = min(candidates, key=lambda field: (
            field != item["field"], field.casefold() != "name",
            len(candidates[field]), field.casefold(),
        ))
        observed_values = sorted(set(candidates[chosen_field].values()))
        resolved.extend({"field": chosen_field, "value": observed} for observed in observed_values)
        events.append({
            "requested_filter": item,
            "resolved_filters": [{"field": chosen_field, "value": observed}
                                 for observed in observed_values],
            "match_kind": match_kind,
            "matched_record_ids": sorted(candidates[chosen_field]),
            "source_sha256": layer["sha256"],
        })
    return resolved, events


def _compact_spatial_prompt_value(value):
    """Losslessly pack homogeneous record arrays for the model prompt."""
    if isinstance(value, dict):
        return {key: _compact_spatial_prompt_value(item) for key, item in value.items()}
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            columns = list(value[0])
            if all(set(item) == set(columns) for item in value):
                return {
                    "$columns": columns,
                    "$rows": [[_compact_spatial_prompt_value(item.get(key)) for key in columns]
                              for item in value],
                }
        return [_compact_spatial_prompt_value(item) for item in value]
    return value


def _compact_producer_prompt_evidence(value, stats=None, layers=None):
    """Remove bulky geometry coordinates from the model-only copy of evidence.

    Spatial operations are executed against the complete, locally loaded source
    layers below. Producer evidence is persisted separately and remains
    untouched; the model needs its observed properties and record identifiers
    to bind filters, while repeated GeoJSON coordinate arrays can dominate the
    prompt without changing that binding decision.
    """
    stats = stats if stats is not None else {
        "geometries": 0, "wkt_values": 0, "metadata_fields": 0, "profiles": 0,
    }
    if isinstance(value, dict):
        if {"node_id", "query", "result"}.issubset(value) and isinstance(value.get("result"), dict):
            source_result = value["result"]
            compact_result = {
                key: source_result[key]
                for key in ("summary", "conclusion", "tool_used", "tool_status", "data", "error")
                if key in source_result
            }
            omitted = set(source_result) - set(compact_result)
            stats["metadata_fields"] += len(omitted)
            data = compact_result.get("data")
            if isinstance(data, dict) and data.get("profile") and layers:
                source = str(data.get("source", ""))
                try:
                    canonical_source = str(Path(source).resolve())
                except (OSError, RuntimeError):
                    canonical_source = source
                if any(canonical_source == layer.get("path") for layer in layers.values()):
                    data = dict(data)
                    data.pop("profile", None)
                    compact_result["data"] = data
                    stats["profiles"] += 1
            if compact_result.get("summary") == compact_result.get("conclusion"):
                compact_result.pop("conclusion", None)
                stats["metadata_fields"] += 1
            return {
                "node_id": value["node_id"],
                "query": value["query"],
                "result": _compact_producer_prompt_evidence(compact_result, stats, layers),
                "$retrieval_metadata_omitted_from_model_prompt": sorted(omitted),
            }
        result = {}
        for key, item in value.items():
            if key == "geometry" and isinstance(item, dict):
                stats["geometries"] += 1
                result[key] = {
                    "type": item.get("type"),
                    "$coordinates_omitted_from_model_prompt": True,
                }
            elif key.casefold() in {"wkt", "geom_wkt", "geometry_wkt"} and isinstance(item, str):
                stats["wkt_values"] += 1
                result[key] = {"$geometry_text_omitted_from_model_prompt": True}
            else:
                result[key] = _compact_producer_prompt_evidence(item, stats, layers)
        return result
    if isinstance(value, list):
        return [_compact_producer_prompt_evidence(item, stats, layers) for item in value]
    return value


def _compact_prompt_layer_catalog(prompt_layers, query_text, stats=None):
    """Keep schema needed for binding while omitting unrelated profile values.

    The complete profiles and source records remain loaded locally for execution
    and evidence. This only trims the model-facing schema catalog when its
    surrounding prompt is large; field names, distinct counts, examples, and
    values explicitly named by the current request are retained.
    """
    stats = stats if stats is not None else {"catalog_values_omitted": 0}
    query_folded = (query_text or "").casefold()
    compact = {}
    for layer_id, layer in prompt_layers.items():
        layer_copy = dict(layer)
        fields = layer.get("fields") or {}
        compact_fields = {}
        for field_name, metadata in fields.items():
            meta = dict(metadata) if isinstance(metadata, dict) else metadata
            values = meta.get("values") if isinstance(meta, dict) else None
            if isinstance(values, list) and len(values) > 3:
                examples = meta.get("examples")
                retained = list(examples) if isinstance(examples, list) else values[:3]
                for value in values:
                    text_value = str(value)
                    if len(text_value.strip()) >= 4 and text_value.casefold() in query_folded:
                        if value not in retained:
                            retained.append(value)
                retained = [value for value in values if value in retained]
                meta["values"] = retained
                omitted = len(values) - len(retained)
                if omitted:
                    meta["values_omitted_from_model_prompt"] = omitted
                    stats["catalog_values_omitted"] += omitted
            compact_fields[field_name] = meta
        layer_copy["fields"] = compact_fields
        compact[layer_id] = layer_copy
    return compact


def _project_producer_evidence(value, node_id, path=()):
    """Represent large upstream values by references into local input_results."""
    if isinstance(value, list) and len(value) > 8:
        first = value[0]
        return {
            "$upstream_ref": {"node_id": node_id, "path": list(path)},
            "item_count": len(value),
            "fields": list(first) if isinstance(first, dict) else [],
            "preview": [
                _project_producer_evidence(item, node_id, (*path, index))
                for index, item in enumerate(value[:2])
            ],
        }
    if isinstance(value, list):
        return [
            _project_producer_evidence(item, node_id, (*path, index))
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return {
            key: _project_producer_evidence(item, node_id, (*path, key))
            for key, item in value.items()
        }
    if isinstance(value, str) and count_tokens(value) > 1000:
        return {
            "$upstream_ref": {"node_id": node_id, "path": list(path)},
            "token_count": count_tokens(value),
            "preview": prefix_by_tokens(value, 300),
        }
    return value


def resolve_upstream_reference(reference, input_results):
    """Resolve a request-local reference against the untouched tool results."""
    for item in input_results:
        if item["node_id"] == reference["node_id"]:
            value = item
            for component in reference["path"]:
                value = value[component]
            return value
    raise KeyError(reference["node_id"])


def _reference_complete_source_records(value, layers, source_id=None, stats=None):
    """Replace duplicate full-file prompt payloads with verifiable local refs.

    The executor already has the complete source file loaded in ``layers`` and
    still receives the untouched producer results in ``context``. Sending a
    second copy of every source feature to LongCat adds no information. A
    reference is emitted only when the record count matches the complete bound
    source and its SHA-256 is available; filtered or partial results are kept.
    """
    stats = stats if stats is not None else {"references": 0}
    aliases = {}
    for layer_id, layer in layers.items():
        path = Path(layer["path"])
        for alias in (str(path), path.name, path.stem):
            aliases[alias.casefold()] = layer_id

    def walk(item, inherited_source=None):
        if isinstance(item, dict):
            source_id = inherited_source
            for key in ("file", "source_file", "source", "path"):
                raw = item.get(key)
                if isinstance(raw, str):
                    candidate = aliases.get(raw.casefold()) or aliases.get(Path(raw).name.casefold())
                    if candidate:
                        source_id = candidate
                        break
            result = {}
            for key, child in item.items():
                layer = layers.get(source_id) if source_id else None
                expected_count = (layer or {}).get("profile", {}).get("feature_count")
                if (layer is not None and isinstance(child, list) and child
                        and len(child) == expected_count
                        and all(isinstance(row, dict) and "geometry" in row and "properties" in row
                                for row in child)):
                    result[key] = {"$complete_source_ref": source_id,
                                   "record_count": expected_count,
                                   "sha256": layer["sha256"]}
                    stats["references"] += 1
                else:
                    result[key] = walk(child, source_id)
            return result
        if isinstance(item, list):
            return [walk(child, inherited_source) for child in item]
        return item

    return walk(value), stats


class SpatialContractExecutor:
    def __init__(self, llm):
        self.llm = llm

    @staticmethod
    def _load(pointers):
        from .geo_tool import GeoTool
        layers, hashes = {}, set()
        for pointer in pointers:
            path = Path(pointer["path"])
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in hashes:
                continue
            hashes.add(digest)
            payload = json.loads(raw.decode("utf-8-sig"))
            if payload.get("type") != "FeatureCollection":
                raise ValueError(f"Expected FeatureCollection: {path}")
            records, fields = [], defaultdict(Counter)
            for index, feature in enumerate(payload["features"]):
                props = GeoTool._expanded_properties(feature)
                props = {key: value for key, value in props.items() if key != "Description"}
                for key, value in props.items():
                    fields[key][str(value)] += 1
                records.append({"index": index, "properties": props, "geometry": feature.get("geometry")})
            layers[f"layer_{len(layers)}"] = {
                "path": str(path.resolve()), "sha256": digest, "records": records,
                "profile": {"file": path.name, "feature_count": len(records),
                    "crs": payload.get("crs"),
                    "geometry_types": dict(Counter((record["geometry"] or {}).get("type") for record in records)),
                    "invalid_geometry_count": sum(not shape(record["geometry"]).is_valid for record in records),
                    "fields": {key: {"distinct_count": len(values),
                                     "values": list(values) if len(values) <= 32 else None,
                                     "examples": list(values)[:3]}
                               for key, values in fields.items()}},
            }
        return layers

    def execute(self, query, pointers, context):
        # Planners sometimes mark a source-record retrieval as ``compute`` when
        # the records will be inputs to a later nearest-distance branch. This
        # branch only retrieves the records; the downstream node performs the
        # calculation. Keep the correction tied to an explicit leading verb so
        # a genuine calculation request is not downgraded to a lookup.
        retrieval_only = bool(re.match(
            r"\s*(?:please\s+)?(?:retrieve|fetch|look\s+up)\b", query, re.IGNORECASE
        )) and not re.search(
            r"\b(?:compute|calculate|measure|count|rank\s+(?:the\s+)?(?:results?|candidates?|features?)|"
            r"find\s+the\s+nearest|route|shortest\s+path|aggregate|group\s+by)\b",
            query, re.IGNORECASE,
        )
        if context.get("task_kind") == "compute" and retrieval_only:
            context = dict(context)
            context["task_kind"] = "retrieve"
        # The planner can mislabel a schema-only evidence branch as compute.
        # Normalize only explicit inspection/profiling requests that name
        # schema fields or geometry and contain no spatial calculation intent.
        inspection_only = (
            re.search(r"\b(?:inspect|inspection|profile|confirm|identify)\b", query, re.IGNORECASE)
            and re.search(r"\b(?:schema|properties|fields?|columns?|coordinates?|geometry(?:\s+type)?)\b",
                          query, re.IGNORECASE)
            and not re.search(r"\b(?:nearest|closest|distance|within|radius|count|rank|ranking|route|path|group|intersect|contain)\b",
                              query, re.IGNORECASE)
        )
        if context.get("task_kind") == "compute" and inspection_only:
            context = dict(context)
            context["task_kind"] = "retrieve"
        # Query trees may split a nearest-feature request into a child phrased
        # as "return the target and distance from the anchor". That is still a
        # measurement task even when the child omits "nearest"/"closest".
        # Promote only an explicit distance request tied to an anchor or
        # point-to-point relation; plain source-record retrieval stays lookup.
        distance_request = re.search(
            r"\b(?:distance|how\s+far|metres?|meters?|kilomet(?:er|re)s?)\b",
            query, re.IGNORECASE,
        )
        distance_relation = bool(re.search(
            r"\b(?:distance|how\s+far|metres?|meters?|kilomet(?:er|re)s?)\b"
            r".{0,120}\b(?:from|between|to)\s+"
            r"(?:(?:the|a|an|mapped|observed|selected|each|two)\s+)*"
            r"(?:anchor|origin|destination|point|location|coordinates?)\w*\b"
            r"|\b(?:anchor|origin|destination|point|location|coordinates?)\w*\s+"
            r"(?:to|from|between)\s+(?:the\s+)?\w+(?:\s+\w+){0,4}\s+"
            r"(?:distance|metres?|meters?|kilomet(?:er|re)s?)\b",
            query, re.IGNORECASE,
        ))
        if (context.get("task_kind") == "retrieve"
                and distance_request and distance_relation):
            context = dict(context)
            context["task_kind"] = "compute"
        # A numeric-radius spatial filter is also a deterministic computation,
        # even when the planner phrases the branch as "identify/retrieve all
        # points within N metres". Keep it out of lookup-only validation so the
        # radius_count operation remains available for the real GIS calculation.
        radius_request = re.search(
            r"\bwithin\s+\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\b",
            query, re.IGNORECASE,
        )
        if context.get("task_kind") == "retrieve" and radius_request:
            context = dict(context)
            context["task_kind"] = "compute"
        # A branch that asks for nearest/closest features is a measurement and
        # ranking operation even if its planner task label says retrieve.
        nearest_request = re.search(r"\b(?:nearest|closest)\b", query, re.IGNORECASE)
        if context.get("task_kind") == "retrieve" and nearest_request:
            context = dict(context)
            context["task_kind"] = "compute"
        layers = self._load(pointers)
        aliases = defaultdict(set)
        for key, layer in layers.items():
            for alias in (key, layer["path"], Path(layer["path"]).name, Path(layer["path"]).stem):
                aliases[alias].add(key)
        source_refs = {alias: next(iter(keys)) for alias, keys in aliases.items() if len(keys) == 1}
        # Keep every upstream fact available to the operation binder. Compact
        # the JSON representation automatically, without clipping evidence or
        # imposing a token, field, row, or node limit.
        producer_evidence = [{
            "node_id": item["node_id"],
            "query": item["query"],
            "result": item["result"],
        } for item in context.get("input_results", [])]
        original_producer_tokens = count_payload_tokens(producer_evidence)
        compact_enabled = os.getenv("CITY_LONGCAT_AUTO_COMPACT", "true").strip().lower() in {
            "1", "true", "yes", "on",
        }
        compact_threshold = int(os.getenv("CITY_LONGCAT_EVIDENCE_COMPACT_THRESHOLD_TOKENS", "15000"))
        if compact_threshold < 1000:
            raise ValueError("CITY_LONGCAT_EVIDENCE_COMPACT_THRESHOLD_TOKENS must be at least 1000.")
        if compact_enabled and original_producer_tokens >= compact_threshold:
            prompt_compaction_stats = {
                "geometries": 0, "wkt_values": 0, "metadata_fields": 0, "profiles": 0,
            }
            projected = [
                {**item, "result": _project_producer_evidence(
                    item["result"], item["node_id"], ("result",)
                )}
                for item in producer_evidence
            ]
            prompt_producer_evidence = _compact_producer_prompt_evidence(
                projected, prompt_compaction_stats, layers
            )
        else:
            prompt_producer_evidence = producer_evidence
            prompt_compaction_stats = {
                "geometries": 0, "wkt_values": 0, "metadata_fields": 0, "profiles": 0,
            }

        # Use stable layer IDs in the constrained schema. Full paths and aliases
        # are supplied once in the compact source catalog below.
        source_options = [""] + list(layers)
        prompt_layers = {}
        for layer_id, layer in layers.items():
            profile = layer["profile"]
            prompt_layers[layer_id] = {
                "file": profile.get("file"),
                "feature_count": profile.get("feature_count"),
                "geometry_types": profile.get("geometry_types"),
                "invalid_geometry_count": profile.get("invalid_geometry_count"),
                "fields": profile.get("fields", {}),
            }
        original_prompt_context = {
            "declared_producer_results": producer_evidence,
            "allowed_source_references": {
                layer_id: {"file": layer["profile"].get("file"), "path": layer["path"]}
                for layer_id, layer in layers.items()
            },
            "available_layers": prompt_layers,
        }
        original_context_tokens = count_payload_tokens(original_prompt_context)
        catalog_compaction_stats = {"catalog_values_omitted": 0}
        if compact_enabled and original_context_tokens >= compact_threshold:
            prompt_layers_for_model = _compact_prompt_layer_catalog(
                prompt_layers,
                f"{query}\n{context.get('original_request', '')}",
                catalog_compaction_stats,
            )
        else:
            prompt_layers_for_model = prompt_layers
        prompt_context = {
            "declared_producer_results": prompt_producer_evidence,
            "allowed_source_references": {
                layer_id: {"file": layer["profile"].get("file"), "path": layer["path"]}
                for layer_id, layer in layers.items()
            },
            "available_layers": prompt_layers_for_model,
        }
        prompt_context, source_ref_stats = _reference_complete_source_records(prompt_context, layers)
        compact_prompt_context = json.dumps(
            _compact_spatial_prompt_value(prompt_context), ensure_ascii=False,
            default=str, separators=(",", ":")
        )
        schema = {"type": "object", "additionalProperties": False, "properties": {
            "operation": {"type": "string", "enum": ["inspect", "lookup", "feature_count", "anchor_uniqueness", "nearest_points", "nearest_network_vertex", "radius_count", "network_shortest_path", "point_polygon_group", "unsupported"]},
            "geometry_policy": {"type": "string", "enum": ["reject", "make_valid"]},
            "source": {"type": "string", "enum": source_options},
            "anchor_source": {"type": "string", "enum": source_options},
            "origin_source": {"type": "string", "enum": source_options},
            "destination_source": {"type": "string", "enum": source_options},
            "polygons": {"type": "string", "enum": source_options},
            "filters": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                "required": ["field", "value"]}},
            "exclude_filters": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                "required": ["field", "value"]}},
            "anchor_filters": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                "required": ["field", "value"]}},
            "origin_filters": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                "required": ["field", "value"]}},
            "destination_filters": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                "required": ["field", "value"]}},
            "group_field": {"type": "string"},
            "identity_fields": {"type": "array", "items": {"type": "string"}},
            "label_fields": {"type": "array", "items": {"type": "string"}},
            "top_k": {"type": "integer", "minimum": 0, "maximum": 1000},
            "radius_m": {"type": "number", "minimum": 0},
            "representatives": {"type": "integer", "minimum": 0, "maximum": 20},
            "reason": {"type": "string"}}}
        schema["required"] = list(schema["properties"])
        schema["properties"]["polygon_filters"] = schema["properties"]["filters"]
        schema["required"].append("polygon_filters")
        if context.get("task_kind") == "retrieve":
            schema["properties"]["operation"]["enum"] = ["inspect", "lookup", "unsupported"]
        elif context.get("task_kind") == "compute":
            schema["properties"]["operation"]["enum"] = [
                "feature_count", "anchor_uniqueness", "nearest_points", "nearest_network_vertex", "radius_count", "network_shortest_path", "point_polygon_group", "unsupported"]
        prompt = (
            "Bind the branch to exactly one supported spatial operation using ONLY observed schemas. "
            "Execute ONLY the current branch task, not the entire original request. The original request "
            "is background to understand terms; downstream branches perform their own calculations. "
            "A retrieve task may only inspect a schema or look up records, never perform point-polygon grouping. "
            "If this branch asks to identify fields or confirm geometry, select inspect even when the overall "
            "question asks for counts/rankings. Do not require future downstream inputs for an inspection. "
            "inspect returns the full measured schema/coverage of ONE selected layer; lookup filters a layer "
            "by exact observed property values. point_polygon_group scans ALL matching point features, assigns "
            "them to polygon groups with covers, deduplicates by declared business identity fields plus exact "
            "geometry, counts/ranks groups and selects representative labels. It supports ranking all groups "
            "or a specifically filtered polygon group. It does NOT perform fuzzy entity joins to other files. "
            "A layer containing the requested observed category and real location points can supply snapshot "
            "evidence directly; do not claim a join to a newer certification table. Choose appropriate grouping "
            "and business-name/identifier fields, not generic exported feature IDs, for distinct objects. "
            "filters include exact property values on the target source. exclude_filters REMOVE target records "
            "whose exact observed property values match; use these for an explicit what-if removal, never put a "
            "removed record into filters. An exclusion must match at least one source record, and the result "
            "reports excluded record indices and observed identities. Exclusions apply only to the target source. "
            "feature_count returns the raw count of matching source records with no entity deduplication. "
            "anchor_uniqueness returns the matching record count and count of distinct exact point coordinate pairs "
            "for exact source filters, classifying zero matches as unresolved, one coordinate as unique, and more "
            "than one coordinate as ambiguous; it does not claim physical-entity identity. "
            "nearest_points requires anchor_source and exact anchor_filters, then measures every matching anchor "
            "against every matching Point in source using WGS84 Haversine metres; return top_k candidates for "
            "EACH anchor so duplicate anchors are never collapsed. radius_count uses the same exact anchor binding "
            "and radius_m and counts source records within that straight-line radius for each anchor; its matched_records "
            "are ordered nearest-first and it should be used when a branch asks for a radius count plus examples. "
            "network_shortest_path is a deterministic Dijkstra operation over observed LineString/MultiLineString vertices. "
            "It requires source=the named cycling-path network, origin_source and destination_source (each containing "
            "one exact Point record selected by origin_filters/destination_filters); it snaps each endpoint to the nearest "
            "vertex, rejects snaps over 100 m, and reports graph path distance separately from straight-line snap offsets. "
            "Do not use this operation for walking/road routes or when either endpoint is ambiguous or disconnected. "
            "nearest_network_vertex is for a branch that asks for the nearest vertex ON a LineString/MultiLineString "
            "network; source must be that line network and anchor_source must be the observed Point layer. It returns "
            "the nearest actual source vertex and its Haversine snap distance for each exact anchor. Never route a line "
            "network through nearest_points, which accepts only Point targets. "
            "For a what-if task that removes/unavailable/closes an exact source record, use exclude_filters for that "
            "record's observed unique identifier from producer evidence; filters remain for records to include. "
            "If the branch mentions an explicit within-X-metre/kilometre radius, choose radius_count even if it also "
            "requests nearby examples or a nearest ordering. These are "
            "supported deterministic calculations on source coordinates. top_k=0 means all groups; representatives "
            "must match the requested count. Unknown operations "
            "must be unsupported, never substitute geometry type counts for object counts. All keys required; "
            "If observed polygons are invalid, an explicit geometry_policy=make_valid permits GEOS topology "
            "repair with every change recorded in the evidence; originals remain unchanged. It cannot drop "
            "non-polygon components or guess geometries. Use reject when repair is not appropriate. "
            "use empty strings/lists or zero for irrelevant keys. filters apply ONLY to the source layer; "
            "source, anchor_source, origin_source, destination_source, and polygons must use only the layer_N IDs "
            "in the allowed reference catalog. Never invent a layer identifier. "
            "polygon_filters apply to observed properties on the polygon layer. "
            "Return JSON only.\n"
            f"Current task kind: {context.get('task_kind', '')}\nAllowed operations: {schema['properties']['operation']['enum']}\n"
            f"Branch task to execute now: {query}\nOriginal request (background only): {context.get('original_request', '')}\n"
            "Observed layer schemas and upstream evidence follow as compact JSON. "
            "The available_layer_catalog retains the exact layer IDs, file paths, field names, and distinct counts; "
            "use only those identifiers and fields when binding this branch. "
            "Homogeneous record arrays may be losslessly packed as {\"$columns\":[...],\"$rows\":[...]}; "
            "complete source-file records may be represented by $complete_source_ref with a matching SHA-256; "
            "the full source remains bound and is used by the deterministic local executor. "
            "$upstream_ref identifies a value in local upstream evidence by node and path. "
            "Its preview is a sample; never use it to infer totals or absence. "
            "When the evidence is labeled as LLM-compacted, treat it as a semantic summary for operation binding, "
            "not as a complete row listing; use exact source references and full local upstream results for execution. "
            "Bind the operation to the appropriate full source layer and exact filters. "
            f"No records are clipped or omitted from execution context: {compact_prompt_context}"
        )
        # Compact model-facing evidence by tokenizer count; full local source
        # records remain bound to the deterministic executor.
        estimated_request_tokens = _spatial_request_tokens(prompt, schema)
        compact_target_tokens = int(os.getenv("CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS", "44000"))
        if compact_enabled and estimated_request_tokens >= compact_target_tokens:
            # The same example values can appear in both arrays. Keep one
            # authoritative copy and retain every observed field and filter value.
            for layer in prompt_context["available_layers"].values():
                for metadata in layer.get("fields", {}).values():
                    values = metadata.get("values")
                    examples = metadata.get("examples")
                    if isinstance(values, list) and isinstance(examples, list):
                        metadata["examples"] = [item for item in examples if item not in values]
                        if not metadata["examples"]:
                            del metadata["examples"]
            # Field profiles share the same keys across layers. Encode those
            # profiles positionally so no field metadata has to be dropped.
            profile_fields = ("distinct_count", "values", "examples", "values_omitted_from_model_prompt")
            for layer in prompt_context["available_layers"].values():
                layer["fields"] = {
                    name: [metadata.get(key) for key in profile_fields]
                    for name, metadata in layer["fields"].items()
                }
            smaller_context = json.dumps(
                _compact_spatial_prompt_value(prompt_context), ensure_ascii=False,
                default=str, separators=(",", ":"),
            )
            prompt = (
                "Each available_layers field profile is an array in this order: "
                "distinct value count, enumerated values, example values, number of omitted values. "
                + prompt[:-len(compact_prompt_context)] + smaller_context
            )
            compact_prompt_context = smaller_context
            estimated_request_tokens = _spatial_request_tokens(prompt, schema)

            # If the packed catalog is still large, retain only sample values
            # that appear in the current task/request. Field names, distinct
            # counts, source references, query-matched values, and the full
            # untouched source/results stay intact; only generic examples are
            # compacted out of the prompt sent to the model.
            if estimated_request_tokens >= compact_target_tokens:
                query_text = f"{query}\n{context.get('original_request', '')}".casefold()
                for layer in prompt_context["available_layers"].values():
                    for profile in layer.get("fields", {}).values():
                        if isinstance(profile, list) and len(profile) > 2 and isinstance(profile[2], list):
                            profile[2] = [
                                value for value in profile[2]
                                if str(value).casefold() in query_text
                            ]
                smaller_context = json.dumps(
                    _compact_spatial_prompt_value(prompt_context), ensure_ascii=False,
                    default=str, separators=(",", ":"),
                )
                prompt = prompt[:-len(compact_prompt_context)] + smaller_context
                compact_prompt_context = smaller_context
                estimated_request_tokens = _spatial_request_tokens(prompt, schema)

            # Finally compact non-query-matching catalog values while keeping
            # query-bound values and field-level coverage counts. This is a
            # semantic prompt compaction, not response clipping: execution
            # still uses complete local layers and untouched upstream results.
            if estimated_request_tokens >= compact_target_tokens:
                query_text = f"{query}\n{context.get('original_request', '')}".casefold()
                for layer in prompt_context["available_layers"].values():
                    for profile in layer.get("fields", {}).values():
                        if isinstance(profile, list) and len(profile) > 1 and isinstance(profile[1], list):
                            profile[1] = [
                                value for value in profile[1]
                                if str(value).casefold() in query_text
                            ]
                smaller_context = json.dumps(
                    _compact_spatial_prompt_value(prompt_context), ensure_ascii=False,
                    default=str, separators=(",", ":"),
                )
                prompt = prompt[:-len(compact_prompt_context)] + smaller_context
                compact_prompt_context = smaller_context

            # The deterministic, lossless catalog packing above is not enough
            # for unusually wide datasets. Ask the configured model to compact
            # the model-facing evidence in complete chunks before the actual
            # operation-binding request. The full local layers and producer
            # results remain untouched and are still used by the executor.
            # This keeps the estimated LongCat request below its token budget
            # without clipping the prompt or execution data.
            wire_budget_tokens = int(os.getenv("CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS", "44000"))
            estimated_request_tokens = _spatial_request_tokens(prompt, schema)
            if compact_enabled and estimated_request_tokens >= wire_budget_tokens:
                from ..llm_mode import compact_prompt_evidence

                structured_context = json.loads(compact_prompt_context)
                layer_catalog = {}
                for layer_id, layer in structured_context.get("available_layers", {}).items():
                    fields = layer.get("fields", {}) if isinstance(layer, dict) else {}
                    field_counts = []
                    for field_name, profile in fields.items():
                        if isinstance(profile, dict):
                            distinct_count = profile.get("distinct_count")
                        elif isinstance(profile, list):
                            distinct_count = profile[0] if profile else None
                        else:
                            distinct_count = None
                        field_counts.append([field_name, distinct_count])
                    layer_catalog[layer_id] = {
                        key: layer[key] for key in (
                            "file", "path", "geometry_type", "geometry_types", "feature_count", "crs"
                        ) if key in layer
                    }
                    layer_catalog[layer_id]["fields_name_and_distinct_count"] = field_counts
                evidence_to_compact = {
                    "available_layer_observations": structured_context.get("available_layers", {}),
                    "declared_producer_results": structured_context.get("declared_producer_results", []),
                }
                structured_evidence = json.dumps(
                    evidence_to_compact, ensure_ascii=False, default=str, indent=2,
                )
                compacted_context = compact_prompt_evidence(
                    self.llm,
                    structured_evidence,
                    purpose=(
                        "Summarize observed layer details and upstream results for one spatial-operation "
                        "binding decision. Preserve exact query-relevant observed values, producer node IDs, "
                        "measured numbers, units, result status, and limitations. The complete exact source "
                        "ID/path/field-name/distinct-count catalog is retained separately, so do not repeat "
                        "the full catalog. The question and operation rules are supplied separately. "
                        f"Branch task: {query}\nOriginal request: {context.get('original_request', '')}"
                    ),
                    target_tokens=8_000,
                    chunk_tokens=8_000,
                    max_output_tokens=1536,
                )
                prior_prompt_context = compact_prompt_context
                compact_prompt_context = json.dumps(
                    {
                        "allowed_source_references": structured_context.get("allowed_source_references", {}),
                        "available_layer_catalog": layer_catalog,
                        "llm_compacted_observed_spatial_evidence": compacted_context,
                    },
                    ensure_ascii=False, separators=(",", ":"),
                )
                prompt = prompt[:-len(prior_prompt_context)] + compact_prompt_context
                estimated_request_tokens = _spatial_request_tokens(prompt, schema)
                if estimated_request_tokens >= int(os.getenv("CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS", "46000")):
                    raise RuntimeError(
                        "Spatial prompt remains over the token budget after LLM compaction; "
                        "request was not sent."
                    )
        logger.info(
            "Spatial operation binding prompt: auto_compact=%s threshold_tokens=%d prompt_tokens=%d context_tokens_before=%d context_tokens_after=%d layers=%d producer_results=%d source_refs=%d geometry_payloads_omitted=%d wkt_payloads_omitted=%d retrieval_metadata_fields_omitted=%d duplicate_profiles_omitted=%d catalog_values_omitted=%d producer_tokens_before=%d producer_tokens_after=%d full_evidence_preserved=true",
            compact_enabled and max(original_producer_tokens, original_context_tokens) >= compact_threshold, compact_threshold,
            count_tokens(prompt), original_context_tokens, count_tokens(compact_prompt_context), len(layers), len(producer_evidence),
            source_ref_stats["references"], prompt_compaction_stats["geometries"],
            prompt_compaction_stats["wkt_values"], prompt_compaction_stats["metadata_fields"],
            prompt_compaction_stats["profiles"], catalog_compaction_stats["catalog_values_omitted"], original_producer_tokens,
            count_payload_tokens(prompt_producer_evidence),
        )
        response = invoke_operation(self.llm, prompt,
            max_tokens=2048, response_format={"type": "json_schema", "json_schema": {
                "name": "spatial_operation", "strict": True, "schema": schema}})
        if (getattr(response, "response_metadata", {}) or {}).get("finish_reason") == "length":
            raise ValueError("Spatial operation binding reached its token limit.")
        spec = json.loads(response.content)
        # Some model responses use the intuitive `source_filters` name for
        # filters on the primary source. The executor contract calls this
        # field `filters`; preserve every supplied constraint while
        # normalizing the alias before strict schema validation.
        source_filters = spec.pop("source_filters", None)
        if source_filters is not None:
            existing_filters = spec.get("filters")
            if isinstance(existing_filters, list) and isinstance(source_filters, list):
                spec["filters"] = existing_filters + source_filters
            elif "filters" not in spec:
                spec["filters"] = source_filters
        # This policy only controls how invalid input geometries are handled.
        # LongCat occasionally omits the required key even with strict JSON
        # output; default omission to the conservative behavior and keep an
        # explicit model choice (including make_valid) unchanged.
        spec.setdefault("geometry_policy", "reject")
        # The strict response format is occasionally ignored by the upstream
        # model: optional source references and empty filter lists may be
        # omitted, and filters may arrive as {field: value_or_values}. Normalize
        # only these lossless representations before schema validation. An
        # empty anchor_source is valid for lookup/inspection operations; spatial
        # operations that require an anchor are still rejected by the operation
        # contract below rather than having an anchor guessed here.
        for key, default in {
            "anchor_source": "",
            "origin_source": "",
            "destination_source": "",
            "polygons": "",
            "filters": [],
            "exclude_filters": [],
            "anchor_filters": [],
            "origin_filters": [],
            "destination_filters": [],
            "polygon_filters": [],
            "group_field": "",
            "identity_fields": [],
            "label_fields": [],
            "top_k": 0,
            "radius_m": 0.0,
            "representatives": 0,
            "reason": "",
        }.items():
            if key not in spec or spec[key] is None:
                spec[key] = default

        def normalize_filter_entries(entries):
            if not isinstance(entries, dict):
                return entries
            normalized = []
            for field, raw_values in entries.items():
                values = raw_values if isinstance(raw_values, list) else [raw_values]
                for value in values:
                    if value is not None:
                        normalized.append({"field": str(field), "value": str(value)})
            return normalized

        for filter_key in (
            "filters", "exclude_filters", "anchor_filters", "origin_filters",
            "destination_filters", "polygon_filters",
        ):
            spec[filter_key] = normalize_filter_entries(spec.get(filter_key))
        # Recover a missing exact lookup filter only when the branch explicitly
        # names the observed field and quotes the sought label. Resolve the
        # quoted phrase to a unique value actually present in that field; never
        # broaden to all rows or synthesize a label.
        lookup_layer = layers.get(spec.get("source"))
        if (spec.get("operation") == "lookup" and not spec["filters"] and lookup_layer):
            quoted_terms = [term.strip() for term in re.findall(
                r"['\"`]([^'\"`]{2,})['\"`]", query
            ) if term.strip() and not term.strip().casefold().endswith(
                (".geojson", ".json", ".csv", ".parquet")
            )]
            observed_fields = lookup_layer.get("profile", {}).get("fields", [])
            explicit_fields = [field for field in observed_fields if re.search(
                r"(?<![\w])" + re.escape(str(field)) + r"(?![\w])", query, re.IGNORECASE
            )]
            resolved = set()
            if quoted_terms and explicit_fields:
                for field in explicit_fields:
                    for term in quoted_terms:
                        for row in lookup_layer.get("records", []):
                            value = row.get("properties", {}).get(field)
                            if isinstance(value, str) and re.search(
                                r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                                value, re.IGNORECASE,
                            ):
                                resolved.add((str(field), value))
            if len(resolved) == 1:
                field, value = next(iter(resolved))
                spec["filters"] = [{"field": field, "value": value}]
                logger.info(
                    "Recovered exact lookup filter from unique observed value: %s=%r",
                    field, value,
                )

        # A nearest/radius operation must use the same exact anchor selected by
        # a declared upstream lookup. If the binder omitted anchor filters or
        # its source reference, recover both only from one source-hash-verified
        # lookup producer; ambiguous/missing producers remain unresolved.
        if (spec.get("operation") in {"nearest_points", "radius_count"}
                and (not spec.get("anchor_source") or not spec["anchor_filters"])):
            producer_anchors = {}
            for item in context.get("input_results", []):
                result = item.get("result") or {}
                data = result.get("data") if isinstance(result, dict) else None
                if not isinstance(data, dict) or data.get("operation") != "lookup":
                    continue
                producer_path = str(data.get("source") or "")
                producer_filters = data.get("filters")
                if not producer_path or not isinstance(producer_filters, list) or not producer_filters:
                    continue
                matching_layers = [
                    layer_id for layer_id, layer in layers.items()
                    if layer.get("path") == producer_path
                    and layer.get("sha256") == data.get("source_sha256")
                ]
                if len(matching_layers) != 1:
                    continue
                layer_id = matching_layers[0]
                selected_anchor_path = source_refs.get(spec.get("anchor_source", ""))
                if selected_anchor_path and selected_anchor_path != producer_path:
                    continue
                aliases = [alias for alias, path in source_refs.items() if path == producer_path]
                if len(aliases) != 1:
                    continue
                key = (layer_id, tuple(sorted(
                    (str(entry.get("field", "")), str(entry.get("value", "")))
                    for entry in producer_filters if isinstance(entry, dict)
                )))
                producer_anchors[key] = (aliases[0], producer_filters)
            if len(producer_anchors) == 1:
                (layer_id, _), (anchor_alias, producer_filters) = next(iter(producer_anchors.items()))
                if not spec.get("anchor_source"):
                    spec["anchor_source"] = anchor_alias
                if not spec["anchor_filters"]:
                    spec["anchor_filters"] = producer_filters
                logger.info(
                    "Recovered nearest-operation anchor from one source-hash-verified lookup producer: %s",
                    layer_id,
                )
        # Empty filter objects are a no-op emitted by the model to represent
        # "no filters". Remove only entries with both an empty field and value;
        # malformed partial filters remain subject to normal validation.
        for filter_key in (
            "filters", "exclude_filters", "anchor_filters", "origin_filters",
            "destination_filters", "polygon_filters",
        ):
            entries = spec.get(filter_key)
            if isinstance(entries, list):
                spec[filter_key] = [
                    item for item in entries
                    if not (
                        isinstance(item, dict)
                        and not str(item.get("field") or "").strip()
                        and not str(item.get("value") or "").strip()
                    )
                ]
        for field_key in ("identity_fields", "label_fields"):
            fields = spec.get(field_key)
            if isinstance(fields, list):
                spec[field_key] = [item for item in fields
                                   if not isinstance(item, str) or item.strip()]
        # A planner can split a nearest-feature request into a retrieval branch
        # for the candidate Point records and then incorrectly ask that branch
        # to retrieve pre-existing distance values. Distances are not source
        # attributes: if this is explicitly a retrieve-only branch with no
        # anchor and the overall request asks for a nearest exit/station, keep
        # the observed candidate features as lookup evidence. A separate
        # compute branch must bind the actual anchor and measure them.
        original_request = str(context.get("original_request", ""))
        candidate_distance_only = (
            context.get("task_kind") == "retrieve"
            and spec.get("operation") == "unsupported"
            and not spec.get("anchor_source")
            and spec.get("source") in layers
            and re.search(r"\b(?:exit|station)\b", query, re.IGNORECASE)
            and re.search(r"\b(?:nearest|closest)\b", original_request, re.IGNORECASE)
            and re.search(r"\bdistances?\b", query, re.IGNORECASE)
            and set(layers[spec["source"]]["profile"].get("geometry_types", {})) <= {"Point"}
        )
        candidate_ranking_as_retrieval = (
            context.get("task_kind") == "retrieve"
            and spec.get("operation") == "unsupported"
            and not spec.get("anchor_source")
            and not spec.get("filters")
            and spec.get("source") in layers
            and re.search(r"\b(?:top\s+\d+|rank(?:ed|ing)?\s+(?:by|on)|ranking)\b", query, re.IGNORECASE)
            and re.search(r"\b(?:distance|distance_m)\b", query, re.IGNORECASE)
            and re.search(r"\b(?:nearest|closest)\b", original_request, re.IGNORECASE)
            and set(layers[spec["source"]]["profile"].get("geometry_types", {})) <= {"Point"}
        )
        if candidate_distance_only or candidate_ranking_as_retrieval:
            spec["operation"] = "lookup"
            spec["reason"] = (
                str(spec.get("reason", "")).rstrip()
                + "; normalized to lookup of observed candidate points; distance values are computed only in a separate anchor-bound nearest_points branch"
            )
        # A planner occasionally labels a source-record retrieval branch as
        # ``compute``. The compute schema then excludes lookup, so the binder
        # returns ``unsupported`` even though the branch explicitly asks to
        # retrieve its target layer for a later calculation. Resolve only that
        # explicit retrieval shape and only when its target identifies exactly
        # one observed layer.
        retrieval_only_compute = (
            context.get("task_kind") == "compute"
            and spec.get("operation") == "unsupported"
            and re.match(r"\s*(?:retrieve|list|fetch)\b", query, re.IGNORECASE)
            and not spec.get("anchor_source")
        )
        if retrieval_only_compute:
            target_name = Path(str(context.get("target") or "").strip()).name
            target_matches = [
                layer_id for layer_id, layer in layers.items()
                if target_name and target_name in {
                    Path(str(layer.get("path") or "")).name,
                    Path(str(layer.get("profile", {}).get("file") or "")).name,
                }
            ]
            if len(target_matches) == 1 and spec.get("source") in ("", target_matches[0]):
                spec["operation"] = "lookup"
                spec["source"] = target_matches[0]
                schema["properties"]["operation"]["enum"].append("lookup")
                spec["reason"] = (
                    str(spec.get("reason", "")).rstrip()
                    + "; normalized to lookup of the explicitly targeted source records for downstream computation"
                )
        # LongCat may bind an anchor uniqueness check with ``source=""``
        # while correctly setting ``anchor_source`` to the observed anchor
        # layer. The operation reads that anchor layer itself; use the already
        # declared layer reference instead of failing later on an empty source.
        # This is safe only for this operation and only for an available layer.
        if (spec.get("operation") == "anchor_uniqueness"
                and not spec.get("source")
                and spec.get("anchor_source") in layers):
            spec["source"] = spec["anchor_source"]
            spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                              "; bound source to the same observed layer as anchor_source for anchor uniqueness")
        # Preserve explicit radius/count intent when the operation binder selected a
        # nearest-only ranking for a combined count-and-nearest branch. The operation
        # is then executed deterministically over every matching source point.
        radius_match = re.search(
            r"\bwithin\s+(\d+(?:\.\d+)?)\s*(m|meters?|metres?|km|kilometers?|kilometres?)\b",
            query, re.IGNORECASE)
        if radius_match:
            radius = float(radius_match.group(1))
            if radius_match.group(2).casefold().startswith("k"):
                radius *= 1000
        else:
            radius_match = re.search(
                r"\bdistance\s*(?:<=|≤)\s*(\d+(?:\.\d+)?)\s*(m|meters?|metres?|km|kilometers?|kilometres?)\b",
                query, re.IGNORECASE)
            radius = float(radius_match.group(1)) if radius_match else None
            if radius is not None and radius_match.group(2).casefold().startswith("k"):
                radius *= 1000
        if radius is not None and spec.get("operation") in {"nearest_points", "unsupported"}:
            spec["operation"] = "radius_count"
            spec["radius_m"] = radius
            spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                              f"; normalized to radius_count for the explicit {radius:g} m radius in the branch request")
        exclusion_request = (context.get("task_kind") == "compute" and
            re.search(r"\b(?:exclude|remove|unavailable|closed|without)\b", query, re.IGNORECASE))
        if exclusion_request and spec.get("operation") in {"nearest_points", "radius_count"}:
            # Correct a common binder inversion: a single removed ID was emitted
            # as a positive candidate filter. Only move it to the exclusion
            # clause when the branch explicitly describes removal.
            if spec.get("filters") and not spec.get("exclude_filters"):
                spec["exclude_filters"] = spec["filters"]
                spec["filters"] = []
                spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                                  "; moved exact removed-record filter to exclude_filters per counterfactual request")
            invalid_exclusions = any(not item.get("field") or not item.get("value")
                                     for item in spec.get("exclude_filters", []))
            refers_to_prior_nearest = bool(re.search(r"original\s+nearest|nearest\s+(?:exit|record)", query, re.IGNORECASE))
            if (invalid_exclusions or not spec.get("exclude_filters")) and refers_to_prior_nearest:
                # Resolve "remove the original nearest" from actual upstream
                # distance evidence; never accept a model-invented ID from its
                # prose reason. Require one unambiguous anchor and a target field
                # whose observed value selects exactly one source record.
                prior_rankings = []
                for item in context.get("input_results", []):
                    result = item.get("result", {})
                    upstream = result.get("data", {}) if isinstance(result, dict) else {}
                    if upstream.get("operation") != "nearest_points":
                        continue
                    if upstream.get("source") != layers.get(spec.get("source"), {}).get("path"):
                        continue
                    for anchor_result in upstream.get("results", []):
                        candidates = anchor_result.get("ranked_candidates", [])
                        if candidates:
                            prior_rankings.append(candidates)
                if len(prior_rankings) == 1 and prior_rankings[0]:
                    removed_candidate = prior_rankings[0][0]
                    properties = removed_candidate.get("properties", {})
                    target_layer = layers.get(spec.get("source"))
                    selected_identifier = None
                    if target_layer:
                        for field in ("OBJECTID", "OBJECT_ID", "UNIQUE_ID", "EXIT_CODE", "id", "ID"):
                            value = properties.get(field)
                            if value is not None and sum(
                                str(row["properties"].get(field)) == str(value)
                                for row in target_layer["records"]
                            ) == 1:
                                selected_identifier = {"field": field, "value": str(value)}
                                break
                    if selected_identifier:
                        spec["filters"] = []
                        spec["exclude_filters"] = [selected_identifier]
                        spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                            f"; resolved original nearest from upstream measured ranking as unique "
                            f"{selected_identifier['field']}={selected_identifier['value']}")
        # A planner may phrase anchor-coordinate validation as a lookup branch.
        # If the operation binder likewise chooses lookup, promote it to the
        # deterministic coordinate check instead of trusting language-model prose
        # about uniqueness. The exact source and filters remain model-bound and
        # are validated against the observed source schema below.
        uniqueness_request = (context.get("task_kind") == "compute" and
            re.search(r"distinct\s+(?:exact\s+)?coordinates?|unique\s+coordinates?|coordinate\s+(?:uniqueness|matches)|unique\s+or\s+ambiguous", query, re.IGNORECASE))
        if uniqueness_request and spec.get("operation") == "lookup":
            spec["operation"] = "anchor_uniqueness"
            spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                              "; normalized to anchor_uniqueness so coordinate counts are computed from source geometries")
        runtime = os.environ.get("CITY_DATA_DIR")
        if not runtime:
            raise ValueError("Spatial binding requires a persistent CITY_DATA_DIR.")
        binding_file = Path(runtime) / "spatial_bindings" / f"{uuid.uuid4().hex}.json"
        binding_file.parent.mkdir(parents=True, exist_ok=True)
        binding_file.write_text(json.dumps({"query": query, "binding": spec,
            "source_catalog": {key: {"path": layer["path"], "sha256": layer["sha256"]}
                               for key, layer in layers.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
        from jsonschema import validate, ValidationError
        try:
            validate(spec, schema)
        except ValidationError as error:
            raise ValueError(f"Spatial binding violated {list(error.absolute_path)}: {error.message}; trace={binding_file}") from error
        if spec["operation"] == "unsupported":
            raise ValueError(f"Unsupported spatial operation: {spec['reason']}")
        network_vertex_request = (context.get("task_kind") == "compute" and
            re.search(r"(?i)\b(?:nearest|closest)\s+(?:network\s+)?vertex\b", query) and
            re.search(r"(?i)\b(?:cycling\s+path|line\s+network|network\s+segments?)\b", query))
        if network_vertex_request and spec["operation"] in {"nearest_points", "unsupported"}:
            spec["operation"] = "nearest_network_vertex"
            spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                              "; normalized to nearest_network_vertex because the target source is a line network")
        if spec["operation"] in {"network_shortest_path", "nearest_network_vertex"} and (spec["filters"] or spec["exclude_filters"]):
            # A route branch sometimes repeats one endpoint's name as a filter
            # on the line network. Endpoint filters belong only to their point
            # layers; the graph must include every selected network segment.
            spec["filters"] = []
            spec["exclude_filters"] = []
            spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                              "; cleared point-anchor filters from the line-network layer; endpoint filters are bound to point sources")
        if context.get("task_kind") == "compute" and spec["operation"] in {"inspect", "lookup"}:
            raise ValueError("A spatial computation cannot be satisfied by schema inspection or record lookup.")
        if spec["source"] not in source_refs:
            raise ValueError(f"Spatial operation selected unavailable source {spec['source']!r}; trace={binding_file}")
        spec["source"] = source_refs[spec["source"]]
        if spec["anchor_source"]:
            if spec["anchor_source"] not in source_refs:
                raise ValueError(f"Spatial operation selected unavailable anchor source {spec['anchor_source']!r}; trace={binding_file}")
            spec["anchor_source"] = source_refs[spec["anchor_source"]]
        for endpoint_key in ("origin_source", "destination_source"):
            if spec[endpoint_key]:
                if spec[endpoint_key] not in source_refs:
                    raise ValueError(f"Spatial operation selected unavailable {endpoint_key} {spec[endpoint_key]!r}; trace={binding_file}")
                spec[endpoint_key] = source_refs[spec[endpoint_key]]
        if spec["polygons"]:
            spec["polygons"] = source_refs[spec["polygons"]]
        source = layers[spec["source"]]
        fields = set(source["profile"]["fields"])

        anchor_layer = None
        if spec["operation"] in {"nearest_points", "radius_count", "nearest_network_vertex"}:
            if not spec["anchor_source"] or spec["anchor_source"] not in layers:
                raise ValueError("Point-distance operations require an observed anchor source.")
            anchor_layer = layers[spec["anchor_source"]]
            target_fields = fields
            anchor_fields = set(anchor_layer["profile"]["fields"])
            # The binder occasionally places a named-anchor filter in the
            # target filter slot. Move it only when the target source does not
            # expose that property but the explicitly selected anchor source
            # does; the downstream matcher still checks exact observed values.
            moved_to_anchor = [item for item in spec["filters"]
                               if item["field"] not in target_fields
                               and item["field"] in anchor_fields]
            if moved_to_anchor:
                spec["filters"] = [item for item in spec["filters"]
                                   if item not in moved_to_anchor]
                anchor_filter_keys = {(item["field"], item["value"])
                                      for item in spec["anchor_filters"]}
                spec["anchor_filters"].extend(
                    item for item in moved_to_anchor
                    if (item["field"], item["value"]) not in anchor_filter_keys)
                spec["reason"] = (str(spec.get("reason", "")).rstrip() +
                    "; moved filters on fields absent from the target but observed on the selected anchor source into anchor_filters")

        # An exact case-insensitive match is safe only if the schema makes
        # it unambiguous. A name alias is a separate source binding decision.
        def observed_case(field, available):
            if field in available:
                return field
            matches = [name for name in available if name.casefold() == field.casefold()]
            return matches[0] if len(matches) == 1 else field

        for key in ("identity_fields", "label_fields"):
            spec[key] = [observed_case(field, fields) for field in spec[key]]
        for key in ("filters", "exclude_filters"):
            for item in spec[key]:
                item["field"] = observed_case(item["field"], fields)
        if anchor_layer is not None:
            for item in spec["anchor_filters"]:
                item["field"] = observed_case(item["field"], anchor_layer["profile"]["fields"])

        requested_fields = set(spec["identity_fields"] + spec["label_fields"]
                               + [item["field"] for item in spec["filters"] + spec["exclude_filters"]])
        if requested_fields - fields and spec["operation"] == "lookup" and spec["filters"]:
            candidates = []
            for layer_id, layer in layers.items():
                if not requested_fields <= set(layer["profile"]["fields"]):
                    continue
                resolved, _ = _resolve_observed_alias_filters(layer, spec["filters"])
                values = defaultdict(set)
                for item in resolved:
                    values[item["field"]].add(item["value"])
                if any(all(str(record["properties"].get(field)) in allowed
                           for field, allowed in values.items()) for record in layer["records"]):
                    candidates.append(layer_id)
            if len(candidates) == 1:
                logger.info("Spatial lookup source corrected from %s to %s using observed fields and records",
                            spec["source"], candidates[0])
                spec["source"] = candidates[0]
                source = layers[spec["source"]]
                fields = set(source["profile"]["fields"])
        if requested_fields - fields:
            raise ValueError(f"Unobserved spatial property fields: {requested_fields - fields}")
        if spec["operation"] in {"nearest_points", "radius_count", "nearest_network_vertex"}:
            unknown_anchor_fields = {item["field"] for item in spec["anchor_filters"]} - set(anchor_layer["profile"]["fields"])
            if unknown_anchor_fields:
                raise ValueError(f"Unobserved anchor property fields: {unknown_anchor_fields}")
        origin_layer = destination_layer = None
        if spec["operation"] == "network_shortest_path":
            if not spec["origin_source"] or not spec["destination_source"]:
                raise ValueError("Network shortest-path operations require separate observed origin and destination sources.")
            origin_layer = layers[spec["origin_source"]]
            destination_layer = layers[spec["destination_source"]]
            origin_fields = {item["field"] for item in spec["origin_filters"]}
            destination_fields = {item["field"] for item in spec["destination_filters"]}
            if origin_fields - set(origin_layer["profile"]["fields"]):
                raise ValueError(f"Unobserved origin filter fields: {origin_fields - set(origin_layer['profile']['fields'])}")
            if destination_fields - set(destination_layer["profile"]["fields"]):
                raise ValueError(f"Unobserved destination filter fields: {destination_fields - set(destination_layer['profile']['fields'])}")
        if not 0 <= spec["top_k"] <= 1000 or not 0 <= spec["representatives"] <= 20:
            raise ValueError("Spatial output cardinality exceeds the contract.")

        alias_resolutions = []
        spec["filters"], resolutions = _resolve_observed_alias_filters(source, spec["filters"])
        alias_resolutions.extend({"role": "source", **item} for item in resolutions)
        if anchor_layer is not None:
            spec["anchor_filters"], resolutions = _resolve_observed_alias_filters(
                anchor_layer, spec["anchor_filters"])
            alias_resolutions.extend({"role": "anchor", **item} for item in resolutions)
        if origin_layer is not None:
            spec["origin_filters"], resolutions = _resolve_observed_alias_filters(
                origin_layer, spec["origin_filters"])
            alias_resolutions.extend({"role": "origin", **item} for item in resolutions)
        if destination_layer is not None:
            spec["destination_filters"], resolutions = _resolve_observed_alias_filters(
                destination_layer, spec["destination_filters"])
            alias_resolutions.extend({"role": "destination", **item} for item in resolutions)

        def matches_filters(properties, filters):
            # Repeated exact values for one field are alternatives (OR); filters
            # on different fields remain conjunctive (AND). This supports
            # multi-anchor questions without requiring one record to have four
            # different values in the same property.
            by_field = defaultdict(set)
            for item in filters:
                by_field[item["field"]].add(item["value"])
            return all(str(properties.get(field)) in values
                       for field, values in by_field.items())

        if (spec["operation"] in {"nearest_points", "radius_count"} and spec["anchor_filters"]
                and not any(matches_filters(row["properties"], spec["anchor_filters"])
                            for row in anchor_layer["records"])):
            candidates = {}
            for item in context.get("input_results", []):
                data = item["result"].get("data")
                if not isinstance(data, dict) or data.get("operation") != "lookup":
                    continue
                point = data.get("single_point")
                upstream_filters = data.get("filters")
                layer_id = source_refs.get(data.get("source", ""))
                if not point or not upstream_filters or not layer_id:
                    continue
                layer = layers[layer_id]
                if data.get("source_sha256") != layer["sha256"]:
                    continue
                props = point.get("properties", {})
                names = {str(props.get(f["field"], "")).casefold() for f in upstream_filters}
                requested = {str(f["value"]).casefold() for f in spec["anchor_filters"]}
                if all(any(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", name)
                           for name in names) for value in requested if value) and all(requested):
                    key = (layer_id, tuple(sorted((f["field"], f["value"]) for f in upstream_filters)))
                    candidates[key] = upstream_filters
            if len(candidates) == 1:
                (layer_id, _), anchor_filters = next(iter(candidates.items()))
                logger.info("Spatial anchor source recovered from verified upstream lookup: %s -> %s",
                            spec["anchor_source"], layer_id)
                spec["anchor_source"] = layer_id
                spec["anchor_filters"] = anchor_filters
                anchor_layer = layers[layer_id]

        included_records = [record for record in source["records"]
                            if matches_filters(record["properties"], spec["filters"])]
        excluded_records = [record for record in included_records if spec["exclude_filters"] and all(
            str(record["properties"].get(item["field"])) == item["value"] for item in spec["exclude_filters"])]
        if spec["exclude_filters"] and not excluded_records:
            raise ValueError("Counterfactual exclude_filters matched no observed target records; refusing to claim a removal.")
        records = [record for record in included_records if record not in excluded_records]
        exclusion_evidence = {
            "exclude_filters": spec["exclude_filters"],
            "excluded_record_count": len(excluded_records),
            "excluded_records": [{"record_id": record["index"], "properties": record["properties"]}
                                 for record in excluded_records],
            "remaining_source_record_count": len(records),
        } if spec["exclude_filters"] else None
        if spec["operation"] == "inspect":
            data = {"operation": "inspect", "source": source["path"], "profile": source["profile"]}
        elif spec["operation"] == "lookup":
            artifact = Path(runtime) / "spatial_evidence" / f"{uuid.uuid4().hex}.json"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(json.dumps({"source": source["path"], "source_sha256": source["sha256"],
                "contract": spec, "features": records}, ensure_ascii=False, indent=2), encoding="utf-8")
            data = {"operation": "lookup", "source": source["path"], "match_count": len(records),
                    "filters": spec["filters"], "profile": source["profile"],
                    "full_evidence_file": str(artifact), "source_sha256": source["sha256"],
                    "result_representation": "complete feature collection stored in referenced evidence file",
                    "single_point": records[0] if len(records) == 1
                        and records[0]["geometry"].get("type") == "Point" else None}
        elif spec["operation"] == "feature_count":
            data = {"operation": "feature_count", "source": source["path"],
                    "source_sha256": source["sha256"], "filters": spec["filters"],
                    "count": len(records), "count_unit": "source records/features; no deduplication"}
        elif spec["operation"] == "anchor_uniqueness":
            coordinate_pairs = []
            records_without_point = 0
            for record in records:
                geometry = record.get("geometry") or {}
                coordinates = geometry.get("coordinates")
                if geometry.get("type") == "Point" and isinstance(coordinates, list) and len(coordinates) >= 2:
                    coordinate_pairs.append((float(coordinates[0]), float(coordinates[1])))
                else:
                    records_without_point += 1
            distinct_coordinates = sorted(set(coordinate_pairs))
            classification = ("unresolved" if not records or not distinct_coordinates else
                              "unique" if len(distinct_coordinates) == 1 and not records_without_point else "ambiguous")
            data = {"operation": "anchor_uniqueness", "source": source["path"],
                    "source_sha256": source["sha256"], "filters": spec["filters"],
                    "match_count": len(records), "usable_point_record_count": len(coordinate_pairs),
                    "distinct_exact_coordinate_count": len(distinct_coordinates),
                    "distinct_coordinates_lon_lat": [list(point) for point in distinct_coordinates],
                    "records_without_usable_point_geometry": records_without_point,
                    "classification": classification,
                    "identity_limit": "Coordinate uniqueness is not a claim of unique physical-entity identity."}
        elif spec["operation"] in {"nearest_points", "radius_count"}:
            data = self._point_distance_operation(spec, source, records, anchor_layer)
        elif spec["operation"] == "nearest_network_vertex":
            data = self._nearest_network_vertex(spec, source, records, anchor_layer)
        elif spec["operation"] == "network_shortest_path":
            data = self._network_shortest_path(spec, source, records, origin_layer, destination_layer)
        elif spec["operation"] == "point_polygon_group":
            data = self.aggregate(spec, source, layers, records)
        else:
            raise ValueError("Unknown spatial operation; no substitute operation is permitted.")
        if alias_resolutions:
            data["observed_alias_resolution"] = {
                "method": "Exact normalized value or contained phrase matched against observed name/address-like properties; executor filters use the exact source values.",
                "resolutions": alias_resolutions,
            }
        if exclusion_evidence is not None:
            data["counterfactual_exclusion"] = exclusion_evidence
        summary = {key: data[key] for key in ("operation", "source", "count", "match_count", "network_distance_m", "point_source",
            "polygon_source", "assigned_objects", "unmatched_objects", "groups_total", "full_evidence_file") if key in data}
        trace = [spec["reason"], f"Executed contract: {spec['operation']}"]
        if alias_resolutions:
            trace.append("Resolved entity labels to exact observed source property values; see observed_alias_resolution.")
        return {"summary": json.dumps(summary, ensure_ascii=False, default=str), "data": data,
                "conclusion": "Spatial operation executed against verified source files.",
                "status": ("no_match" if (spec["operation"] == "lookup" and not records)
                           or (spec["operation"] in {"nearest_points", "radius_count", "nearest_network_vertex"} and not data.get("results"))
                           or (spec["operation"] == "anchor_uniqueness" and not data.get("match_count"))
                           or (spec["operation"] == "network_shortest_path" and data.get("status") != "completed")
                           or (spec["operation"] == "point_polygon_group" and not data["assigned_objects"])
                           else "completed"), "tool_used": "geo", "evidence_gaps": [],
                "pointers": pointers, "trace": trace}

    @staticmethod
    def _point_distance_operation(spec, source, records, anchor_layer):
        """Measure WGS84 great-circle distance using observed GeoJSON Point coordinates."""
        from math import asin, cos, radians, sin, sqrt

        def matched(layer, filters):
            by_field = defaultdict(set)
            for item in filters:
                by_field[item["field"]].add(item["value"])
            return [row for row in layer["records"] if all(
                str(row["properties"].get(field)) in values
                for field, values in by_field.items())]

        def lon_lat(row):
            geometry = row.get("geometry") or {}
            coords = geometry.get("coordinates")
            if geometry.get("type") != "Point" or not isinstance(coords, list) or len(coords) < 2:
                raise ValueError("Point-distance operations require valid Point geometries.")
            lon, lat = float(coords[0]), float(coords[1])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Point coordinates fall outside WGS84 longitude/latitude bounds.")
            return lon, lat

        def haversine(a, b):
            lon1, lat1 = map(radians, a)
            lon2, lat2 = map(radians, b)
            dlat, dlon = lat2 - lat1, lon2 - lon1
            h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
            return 6_371_008.8 * 2 * asin(sqrt(min(1.0, h)))

        anchors = matched(anchor_layer, spec["anchor_filters"])
        if not anchors:
            return {"operation": spec["operation"], "source": source["path"],
                    "anchor_source": anchor_layer["path"], "results": [], "anchor_match_count": 0,
                    "target_match_count": len(records), "reason": "No observed anchor matched exact filters."}
        output = []
        for anchor in anchors:
            anchor_coords = lon_lat(anchor)
            ranked = [{"record_id": row["index"], "properties": row["properties"],
                       "coordinates_lon_lat": list(lon_lat(row)),
                       "distance_m": haversine(anchor_coords, lon_lat(row))} for row in records]
            ranked.sort(key=lambda row: (row["distance_m"], row["record_id"]))
            base = {"anchor_record_id": anchor["index"], "anchor_properties": anchor["properties"],
                    "anchor_coordinates_lon_lat": list(anchor_coords)}
            if spec["operation"] == "nearest_points":
                selected = ranked[:(spec["top_k"] or len(ranked))]
                output.append({**base, "ranked_candidates": [
                    {**row, "rank": index + 1} for index, row in enumerate(selected)]})
            else:
                matches = [row for row in ranked if row["distance_m"] <= spec["radius_m"]]
                output.append({**base, "radius_m": spec["radius_m"], "count": len(matches),
                    "count_unit": "source records/features; no deduplication", "matched_records": matches[:1000],
                    "nearest_candidates": matches[:(spec["top_k"] or 3)]})
        return {"operation": spec["operation"], "source": source["path"],
                "source_sha256": source["sha256"], "anchor_source": anchor_layer["path"],
                "anchor_source_sha256": anchor_layer["sha256"], "anchor_filters": spec["anchor_filters"],
                "target_filters": spec["filters"], "distance_method": "WGS84 Haversine great-circle distance",
                "scope": "straight-line distance; not a pedestrian or road-network route",
                "anchor_match_count": len(anchors), "target_match_count": len(records), "results": output}

    @staticmethod
    def _network_shortest_path(spec, source, records, origin_layer, destination_layer):
        """Dijkstra route on the observed cycling network using the benchmark's 6dp topology."""
        import heapq
        from math import asin, cos, radians, sin, sqrt

        def key(coord):
            return tuple(round(float(value), 6) for value in coord[:2])

        def haversine(a, b):
            lon1, lat1 = map(radians, a)
            lon2, lat2 = map(radians, b)
            dlat, dlon = lat2 - lat1, lon2 - lon1
            h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
            return 6_371_008.8 * 2 * asin(sqrt(min(1.0, h)))

        def matched(layer, filters):
            by_field = defaultdict(set)
            for item in filters:
                by_field[item["field"]].add(item["value"])
            return [row for row in layer["records"] if all(
                str(row["properties"].get(field)) in values
                for field, values in by_field.items())]

        def point_coords(row):
            geometry = row.get("geometry") or {}
            coords = geometry.get("coordinates")
            if geometry.get("type") != "Point" or not isinstance(coords, list) or len(coords) < 2:
                raise ValueError("Network route endpoints must resolve to Point features.")
            return key(coords)

        origins = matched(origin_layer, spec["origin_filters"])
        destinations = matched(destination_layer, spec["destination_filters"])
        base = {"operation": "network_shortest_path", "source": source["path"],
                "source_sha256": source["sha256"], "origin_source": origin_layer["path"],
                "origin_source_sha256": origin_layer["sha256"],
                "destination_source": destination_layer["path"],
                "destination_source_sha256": destination_layer["sha256"],
                "origin_filters": spec["origin_filters"],
                "destination_filters": spec["destination_filters"],
                "origin_match_count": len(origins), "destination_match_count": len(destinations),
                "network_feature_count": len(records),
                "topology": "GeoJSON line vertices rounded to 6 decimal places; consecutive vertices joined as undirected edges",
                "snap_limit_m": 100.0}
        if len(origins) != 1 or len(destinations) != 1:
            return {**base, "status": "incomplete", "reason": "Each endpoint filter must resolve to exactly one point record."}

        adjacency = defaultdict(dict)
        for feature in records:
            geometry = feature.get("geometry") or {}
            geometry_type = geometry.get("type")
            coordinates = geometry.get("coordinates") or []
            lines = [coordinates] if geometry_type == "LineString" else coordinates if geometry_type == "MultiLineString" else []
            if not lines:
                continue
            for line in lines:
                points = [key(coord) for coord in line]
                for left, right in zip(points, points[1:]):
                    if left == right:
                        continue
                    distance = haversine(left, right)
                    old = adjacency[left].get(right)
                    feature_ids = {feature["index"]}
                    if old:
                        feature_ids |= old[1]
                        distance = min(distance, old[0])
                    adjacency[left][right] = (distance, feature_ids)
                    adjacency[right][left] = (distance, feature_ids)
        nodes = list(adjacency)
        if not nodes:
            return {**base, "status": "incomplete", "reason": "The selected source contains no connected line segments."}

        def snap(point):
            distance, node = min((haversine(point, candidate), candidate) for candidate in nodes)
            return distance, node

        origin_point, destination_point = point_coords(origins[0]), point_coords(destinations[0])
        origin_snap_m, origin_node = snap(origin_point)
        destination_snap_m, destination_node = snap(destination_point)
        base.update({"origin_record_id": origins[0]["index"], "origin_properties": origins[0]["properties"],
                     "origin_coordinates_lon_lat": list(origin_point), "origin_snap_distance_m": origin_snap_m,
                     "origin_snapped_vertex_lon_lat": list(origin_node),
                     "destination_record_id": destinations[0]["index"], "destination_properties": destinations[0]["properties"],
                     "destination_coordinates_lon_lat": list(destination_point), "destination_snap_distance_m": destination_snap_m,
                     "destination_snapped_vertex_lon_lat": list(destination_node),
                     "graph_node_count": len(nodes)})
        if origin_snap_m > base["snap_limit_m"] or destination_snap_m > base["snap_limit_m"]:
            return {**base, "status": "incomplete", "reason": "At least one mapped endpoint is more than 100 m from the cycling network."}

        distances = {origin_node: 0.0}
        previous = {}
        queue = [(0.0, origin_node)]
        while queue:
            distance, current = heapq.heappop(queue)
            if distance != distances[current]:
                continue
            if current == destination_node:
                break
            for neighbor, (weight, _) in adjacency[current].items():
                candidate = distance + weight
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    previous[neighbor] = current
                    heapq.heappush(queue, (candidate, neighbor))
        if destination_node not in distances:
            return {**base, "status": "no_match", "reason": "The snapped endpoint vertices are in disconnected network components."}
        path = [destination_node]
        while path[-1] != origin_node:
            path.append(previous[path[-1]])
        path.reverse()
        edge_ids = set()
        for left, right in zip(path, path[1:]):
            edge_ids.update(adjacency[left][right][1])
        return {**base, "status": "completed", "network_distance_m": distances[destination_node],
                "route_coordinates_lon_lat": [list(node) for node in path],
                "network_node_count": len(path), "network_feature_indexes": sorted(edge_ids),
                "snap_offsets_are_straight_line": True,
                "limitations": ["Endpoint snap offsets are straight-line connectors, not routed access paths.",
                                "The graph represents only the supplied cycling-path snapshot and does not establish current access, directionality, safety, or road conditions."]}

    @staticmethod
    def _nearest_network_vertex(spec, source, records, anchor_layer):
        """Measure exact point anchors to actual vertices in an observed line network."""
        from math import asin, cos, radians, sin, sqrt

        def key(coord):
            return tuple(round(float(value), 6) for value in coord[:2])

        def haversine(a, b):
            lon1, lat1 = map(radians, a)
            lon2, lat2 = map(radians, b)
            dlat, dlon = lat2 - lat1, lon2 - lon1
            h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
            return 6_371_008.8 * 2 * asin(sqrt(min(1.0, h)))

        by_field = defaultdict(set)
        for item in spec["anchor_filters"]:
            by_field[item["field"]].add(item["value"])
        anchors = [row for row in anchor_layer["records"] if all(
            str(row["properties"].get(field)) in values for field, values in by_field.items())]
        vertex_features = defaultdict(set)
        for feature in records:
            geometry = feature.get("geometry") or {}
            geometry_type = geometry.get("type")
            coordinates = geometry.get("coordinates") or []
            lines = [coordinates] if geometry_type == "LineString" else coordinates if geometry_type == "MultiLineString" else []
            for line in lines:
                for coord in line:
                    vertex_features[key(coord)].add(feature["index"])
        vertices = list(vertex_features)
        results = []
        for anchor in anchors:
            geometry = anchor.get("geometry") or {}
            coords = geometry.get("coordinates") or []
            if geometry.get("type") != "Point" or len(coords) < 2:
                continue
            anchor_point = key(coords)
            if not vertices:
                continue
            distance, vertex = min((haversine(anchor_point, candidate), candidate) for candidate in vertices)
            results.append({"anchor_record_id": anchor["index"], "anchor_properties": anchor["properties"],
                            "anchor_coordinates_lon_lat": list(anchor_point),
                            "ranked_candidates": [{"rank": 1, "coordinates_lon_lat": list(vertex),
                                "distance_m": distance, "network_feature_indexes": sorted(vertex_features[vertex])}]})
        return {"operation": "nearest_network_vertex", "source": source["path"],
                "source_sha256": source["sha256"], "anchor_source": anchor_layer["path"],
                "anchor_source_sha256": anchor_layer["sha256"], "anchor_filters": spec["anchor_filters"],
                "anchor_match_count": len(anchors), "target_network_feature_count": len(records),
                "network_vertex_count": len(vertices), "vertex_precision_decimal_places": 6,
                "distance_method": "WGS84 Haversine great-circle distance",
                "results": results, "status": "completed" if results else "no_match"}

    @staticmethod
    def aggregate(spec, source, layers, records):
        if spec["polygons"] not in layers or not spec["identity_fields"]:
            raise ValueError("Grouping requires a retrieved polygon layer and declared identity fields.")
        polygon_layer = layers[spec["polygons"]]
        group_field = spec["group_field"]
        if group_field not in polygon_layer["profile"]["fields"]:
            raise ValueError("Grouping field is absent from the selected polygon schema.")
        def crs(layer):
            descriptor = layer["profile"]["crs"]
            if not descriptor:
                raise ValueError(f"CRS is unverified for {layer['path']}")
            return CRS.from_user_input(descriptor["properties"]["name"])
        source_crs, polygon_crs = crs(source), crs(polygon_layer)
        converter = None if source_crs.equals(polygon_crs, ignore_axis_order=True) else Transformer.from_crs(
            source_crs, polygon_crs, always_xy=True).transform
        geometries, groups, repairs = [], [], []
        for feature_index, item in enumerate(polygon_layer["records"]):
            for predicate in spec.get("polygon_filters", []):
                if predicate["field"] not in polygon_layer["profile"]["fields"]:
                    raise ValueError("Polygon filter references an unobserved field.")
            if not all(str(item["properties"].get(predicate["field"])) == predicate["value"]
                       for predicate in spec.get("polygon_filters", [])):
                continue
            geometry = shape(item["geometry"])
            if not geometry.is_valid and spec.get("geometry_policy") == "make_valid":
                repaired = make_valid(geometry)
                repairs.append({"feature_index": feature_index,
                    "reason": explain_validity(geometry), "method": "GEOS make_valid",
                    "original_type": geometry.geom_type, "result_type": repaired.geom_type,
                    "original_area_in_source_units": geometry.area,
                    "result_area_in_source_units": repaired.area})
                geometry = repaired
            if geometry.geom_type not in {"Polygon", "MultiPolygon"} or not geometry.is_valid:
                raise ValueError("Polygon grouping requires valid Polygon/MultiPolygon geometries.")
            group = item["properties"].get(group_field)
            if group in (None, ""):
                raise ValueError("Polygon grouping value is missing.")
            geometries.append(geometry)
            groups.append(str(group))
        if not geometries:
            raise ValueError("No polygon matches the declared grouping/filter contract.")
        spatial_index = STRtree(geometries)
        assignments, unmatched, ambiguous, seen = [], [], [], set()
        duplicate_records = 0
        for record in records:
            point = shape(record["geometry"])
            if point.geom_type != "Point" or point.is_empty or not point.is_valid:
                raise ValueError("Point grouping requires valid Point geometries.")
            if converter:
                point = transform(converter, point)
            identity = tuple(str(record["properties"].get(field, "")) for field in spec["identity_fields"])
            if not any(identity):
                raise ValueError("Point has no observed value for the declared identity fields.")
            key = identity + (point.wkb_hex,)
            if key in seen:
                duplicate_records += 1
                continue
            seen.add(key)
            containing = sorted({groups[int(index)] for index in spatial_index.query(point)
                                 if geometries[int(index)].covers(point)})
            item = {"feature_index": record["index"], "identity": identity,
                    "coordinates": [point.x, point.y],
                    "labels": {field: record["properties"].get(field) for field in spec["label_fields"]}}
            if not containing:
                unmatched.append(item)
            elif len(containing) != 1:
                ambiguous.append({**item, "groups": containing})
            else:
                assignments.append({**item, "group": containing[0]})
        if ambiguous:
            raise ValueError(f"{len(ambiguous)} distinct objects match multiple polygon groups; no arbitrary assignment allowed.")
        by_group = defaultdict(list)
        for item in assignments:
            by_group[item["group"]].append(item)
        ranked = sorted(by_group, key=lambda name: (-len(by_group[name]), name))
        all_groups = []
        for name in ranked:
            places = {}
            for item in sorted(by_group[name], key=lambda item: tuple(item["identity"])):
                places.setdefault(tuple(item["coordinates"]), item)
            all_groups.append({"group": name, "count": len(by_group[name]),
                "count_unit": "distinct declared identity keys plus exact coordinates",
                "distinct_point_locations": len(places),
                "representative_selection": "one per distinct coordinate, ordered by identity",
                "representatives": list(places.values())[:spec["representatives"]]})
        runtime = os.environ.get("CITY_DATA_DIR")
        if not runtime:
            raise ValueError("Spatial evidence requires a persistent CITY_DATA_DIR.")
        evidence_path = Path(runtime) / "spatial_evidence" / f"{uuid.uuid4().hex}.json"
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps({"contract": spec, "assignments": assignments,
            "unmatched": unmatched, "all_groups": all_groups, "geometry_repairs": repairs,
            "source_hashes": {layer["path"]: layer["sha256"] for layer in (source, polygon_layer)}},
            ensure_ascii=False, indent=2), encoding="utf-8")
        return {"operation": "point_polygon_group", "predicate": "covers",
                "point_source": source["path"], "polygon_source": polygon_layer["path"],
                "filters": spec["filters"], "group_field": group_field,
                "geometry_policy": spec.get("geometry_policy", "reject"), "geometry_repairs": repairs,
                "identity_rule": {"fields": spec["identity_fields"], "plus_exact_geometry": True},
                "filtered_source_records": len(records), "duplicate_records_removed": duplicate_records,
                "distinct_objects": len(seen), "assigned_objects": len(assignments),
                "unmatched_objects": len(unmatched), "groups_total": len(all_groups),
                "ranking": all_groups[:spec["top_k"]] if spec["top_k"] else all_groups,
                "full_evidence_file": str(evidence_path),
                "limitations": ["Counts describe the selected source snapshot, not verified current certifications.",
                    "Distinctness uses declared observed fields plus exact coordinates; no fuzzy identity merge.",
                    "Different names at the same point remain separate identities; a coordinate can also host multiple entities.",
                    "Neither identity-location counts nor distinct coordinates prove unique physical real-world entities.",
                    "Unmatched objects are reported and excluded from the ranking; ranking covers assigned objects only.",
                    "No certification CSV join is implied by this spatial result."]}
