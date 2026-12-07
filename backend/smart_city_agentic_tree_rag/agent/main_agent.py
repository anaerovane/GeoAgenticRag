"""MainAgent: analyzes branch returns and is the sole caller of registered tools."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from time import perf_counter
from threading import Lock
from contextlib import nullcontext
from typing import Any, Optional

from ..llm_mode import compact_prompt_evidence, invoke_llm
from ..token_budget import count_payload_tokens, count_tokens, prefix_by_tokens

logger = logging.getLogger(__name__)
TOOL_NAMES = {"table", "geo", "document", "vision", "tabicl", "geosparql"}
_PROMPT_ROW_LIMIT = 8
_PROMPT_TOKEN_LIMIT = 360
_PROMPT_CONTEXT_TOKEN_LIMIT = 20000
_PROMPT_LIST_LIMITS = {
    "rows": 8,
    "features": 8,
    "matches": 8,
    "candidates": 8,
    "records": 8,
    "results": 8,
    "items": 8,
}


def _deduplicate_prompt_text(value: str) -> str:
    """Remove exact repeated sentences from prompt-only evidence summaries."""
    normalized = re.sub(r"\s+", " ", value).strip()
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return " ".join(dict.fromkeys(sentence for sentence in sentences if sentence))


def compact_evidence_context(value: Any, key: str = "", spatial_radius_m: float | None = None) -> Any:
    """Drop repeated map history payloads while preserving answer evidence."""
    if isinstance(value, dict):
        if key in {"tags", "latest_tags"}:
            keep = {"name", "amenity", "disused:amenity", "brand", "brand:wikidata", "cuisine", "shop"}
            return {name: item for name, item in value.items() if name in keep}
        if key == "history_versions":
            return [{name: compact_evidence_context(item, name)
                     for name, item in version.items()
                     if name in {"version", "timestamp", "lifecycle_status", "tag", "category"}}
                    for version in value if isinstance(version, dict)]
        if key == "distance_from_candidate_m" and value and all(
                isinstance(item, (int, float)) for item in value.values()):
            nearest = sorted(value.items(), key=lambda pair: pair[1])[:3]
            return [{"candidate_id": name, "distance_m": distance} for name, distance in nearest]
        result = {}
        omit = {"sql", "url", "history_url", "request_audit", "fallback_request_audit",
                "primary_source_errors", "local_snapshot_path", "attribution", "tags_json",
                "sql_by_table", "tables", "source_files_used", "geometry", "coordinates", "wkt", "geom"}
        if any(name in value for name in ("geometry", "coordinates", "wkt", "geom")):
            result["geometry_payload_omitted_from_prompt"] = True
        for name, item in value.items():
            if name in omit:
                continue
            if name in _PROMPT_LIST_LIMITS and isinstance(item, list):
                limit = _PROMPT_LIST_LIMITS[name]
                compacted_items = compact_evidence_context(item, name, spatial_radius_m)
                result[name] = compacted_items[:limit]
                if len(compacted_items) > limit:
                    result[f"{name}_omitted_from_prompt"] = len(compacted_items) - limit
                continue
            if isinstance(item, str):
                compact_text = _deduplicate_prompt_text(item)
                limit = 500 if name == "reason" else _PROMPT_TOKEN_LIMIT
                if count_tokens(compact_text) > limit:
                    result[name] = prefix_by_tokens(compact_text, limit) + "…"
                    result[f"{name}_tokens_omitted"] = count_tokens(compact_text) - limit
                else:
                    result[name] = compact_text
            else:
                result[name] = compact_evidence_context(item, name, spatial_radius_m)
        return result
    if isinstance(value, list):
        if (key == "rows" and spatial_radius_m is not None and value
                and all(isinstance(row, dict) for row in value)
                and any("haversine_m" in row or "distance_m" in row for row in value)):
            distance_key = next((name for name in ("haversine_m", "distance_m", "distance")
                                 if any(name in row for row in value)), None)
            if distance_key:
                filtered = []
                for row in value:
                    try:
                        if float(row.get(distance_key)) <= spatial_radius_m:
                            filtered.append(row)
                    except (TypeError, ValueError):
                        continue
                value = filtered
        if key in _PROMPT_LIST_LIMITS and len(value) > _PROMPT_LIST_LIMITS[key]:
            return [compact_evidence_context(item, key, spatial_radius_m)
                    for item in value[:_PROMPT_LIST_LIMITS[key]]]
        return [compact_evidence_context(item, key, spatial_radius_m) for item in value]
    if isinstance(value, str):
        compact_text = _deduplicate_prompt_text(value)
        limit = 500 if key == "reason" else _PROMPT_TOKEN_LIMIT
        return prefix_by_tokens(compact_text, limit) + ("…" if count_tokens(compact_text) > limit else "")
    return value


def bounded_evidence_json(
    value: Any,
    spatial_radius_m: float | None = None,
) -> str:
    """Serialize compact evidence under a hard tokenizer budget before prompting."""
    budget = _PROMPT_CONTEXT_TOKEN_LIMIT
    compacted = compact_evidence_context(value, spatial_radius_m=spatial_radius_m)

    def trim_lists(item: Any, cap: int) -> int:
        omitted = 0
        if isinstance(item, dict):
            for name, child in list(item.items()):
                if name in _PROMPT_LIST_LIMITS and isinstance(child, list) and len(child) > cap:
                    omitted += len(child) - cap
                    item[name] = child[:cap]
                    count_key = f"{name}_omitted_from_prompt"
                    item[count_key] = item.get(count_key, 0) + len(child) - cap
                else:
                    omitted += trim_lists(child, cap)
        elif isinstance(item, list):
            for child in item:
                omitted += trim_lists(child, cap)
        return omitted

    cap = _PROMPT_ROW_LIMIT
    encoded = json.dumps(compacted, ensure_ascii=False, default=str)
    while count_tokens(encoded) > budget and cap > 1:
        cap = max(1, cap // 2)
        trim_lists(compacted, cap)
        encoded = json.dumps(compacted, ensure_ascii=False, default=str)
    if count_tokens(encoded) > budget:
        # Large evidence may consist of many individually useful producer summaries
        # and scalar metadata. Preserve the branch identity and reduce each entry to
        # compact, answer-relevant fields before enforcing the prompt budget.
        def squeeze(item: Any, string_limit: int) -> Any:
            if isinstance(item, dict):
                return {name: squeeze(child, string_limit) for name, child in item.items()
                        if name not in {"description", "debug", "trace", "raw", "metadata"}}
            if isinstance(item, list):
                return [squeeze(child, string_limit) for child in item[:2]]
            if isinstance(item, str) and count_tokens(item) > string_limit:
                return prefix_by_tokens(item, string_limit) + "…"
            return item

        for string_limit in (240, 120, 60, 24):
            compacted = squeeze(compacted, string_limit)
            encoded = json.dumps(compacted, ensure_ascii=False, default=str)
            if count_tokens(encoded) <= budget:
                break
        if count_tokens(encoded) > budget:
            if isinstance(compacted, list):
                compacted = compacted[:1]
            elif isinstance(compacted, dict):
                compacted = {name: value for name, value in list(compacted.items())[:12]}
            encoded = json.dumps(compacted, ensure_ascii=False, default=str)
        if count_tokens(encoded) > budget:
            encoded = json.dumps({"evidence_compacted": True,
                                  "summary": "Evidence exceeded the prompt budget after compaction."})
    return encoded


class MainAgent:
    """Orchestrate JEV decisions and execute the selected registered data tools."""

    def __init__(self, tool_registry: Any, llm_client: Optional[Any] = None,
                 embedding_service: Optional[Any] = None, jev_decider: Optional[Any] = None):
        self.tool_registry = tool_registry
        # Retained for tool backends that generate complex SQL/spatial operations;
        # MainAgent's lightweight routing, follow-up and synthesis decisions use JEV.
        self.llm = llm_client
        self.embedding_service = embedding_service
        self.jev_decider = jev_decider
        # TabICL fits mutable shared state; other read-only tools may overlap.
        self._tool_locks = {"tabicl": Lock()}
        self._follow_up_embedding_cache: dict[str, Any] = {}
        self._follow_up_embedding_lock = Lock()

    def execute_tool(self, original_query: str, node: dict, retrieval_result: dict,
                     prediction_scenario: Optional[dict] = None, operation_cache=None,
                     query_memory=None) -> dict:
        result = dict(retrieval_result)
        result['available_tools'] = self.tool_registry.list_tools()
        available_evidence = list({item["node_id"]: item for item in
            node.get("ancestor_results", []) + node.get("input_results", [])}.values())
        result["input_node_ids"] = [item["node_id"] for item in node.get("input_results", [])]
        if node.get("task_kind") == "synthesize":
            required = set(node.get("inputs", []))
            evidence = [item for item in available_evidence
                        if item.get("planner_key") in required and isinstance(item.get("result"), dict)]
            if not required or {item.get("planner_key") for item in evidence} != required:
                raise ValueError("Synthesis has missing declared producer results.")
            radius_match = re.search(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
                                     original_query, re.I)
            spatial_radius_m = float(radius_match.group(1)) if radius_match else None
            context = []
            seen_row_sets = {}
            seen_evidence = {}
            for item in evidence:
                compact_data = compact_evidence_context(
                    item["result"].get("data"), spatial_radius_m=spatial_radius_m)
                rows = compact_data.get("rows") if isinstance(compact_data, dict) else None
                if isinstance(rows, list):
                    signature = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)
                    if signature in seen_row_sets:
                        compact_data["rows"] = {"identical_rows_in": seen_row_sets[signature],
                                                 "row_count": len(rows)}
                    else:
                        seen_row_sets[signature] = item["node_id"]
                evidence_signature = json.dumps(
                    {"summary": item["result"].get("summary"), "data": compact_data},
                    ensure_ascii=False, sort_keys=True, default=str)
                duplicate_of = seen_evidence.get(evidence_signature)
                if duplicate_of is not None:
                    compact_data = {"identical_evidence_in": duplicate_of}
                    summary = f"Duplicate evidence; see node {duplicate_of}."
                else:
                    seen_evidence[evidence_signature] = item["node_id"]
                    summary = item["result"].get("summary")
                context.append({"node_id": item["node_id"], "query": item["query"],
                                "status": item["result"].get("tool_status"),
                                # Producer summaries are prompt evidence too. Keep them
                                # under the same deduplication/length budget as scalar
                                # evidence fields; repeated JEV sentences otherwise
                                # dominate synthesis and can trigger output truncation.
                                "summary": compact_evidence_context(summary, "summary"),
                                "data": compact_data})
            synthesis_prompt = (
                "Synthesize only the supplied producer evidence for this branch. Do not invent missing "
                "measurements, claim present-day coverage from historic snapshots, or execute SQL. "
                "Return a concise evidence-grounded summary.\n"
                f"Request: {original_query}\nBranch: {node['query']}\nEvidence: "
                + bounded_evidence_json(context, spatial_radius_m=spatial_radius_m)
            )
            from ..llm_mode import is_component_removed
            if (self.jev_decider is not None and not is_component_removed("jev")
                    and not os.getenv("CITY_JEV_ENDPOINTS", "").startswith("typesafe+")):
                generated = self.jev_decider.generate_json(
                    prompt=synthesis_prompt,
                    schema={
                        "type": "object",
                        "properties": {"summary": {"type": "string", "minLength": 1,
                                                       "maxLength": 400}},
                        "required": ["summary"],
                        "additionalProperties": False,
                    },
                    max_new_tokens=512,
                )
                try:
                    summary = str(json.loads(generated)["summary"]).strip()
                except Exception as exc:
                    raise ValueError(f"JEV returned invalid evidence synthesis JSON: {generated!r}") from exc
            else:
                response = invoke_llm(self.llm, synthesis_prompt)
                summary = response.content.strip()
            if not summary:
                raise ValueError("Evidence synthesis returned no content.")
            data = {"analysis": summary, "input_node_ids": [item["node_id"] for item in evidence]}
            return {**result, "summary": summary, "conclusion": summary, "data": data,
                    "tool_used": "synthesis", "tool_status": "completed",
                    "tool_result": {"summary": summary, "data": data, "status": "completed",
                                    "tool_used": "synthesis"}, "evidence_gaps": []}
        sources = list(result.get("retrieved_sources", []) or [])
        for item in available_evidence:
            inherited = item.get("result") or {}
            pointers = (inherited.get("tool_result") or {}).get("pointers", [])
            if pointers:
                sources.append({"node_id": item["node_id"], "description": item.get("query", ""),
                                "pointers": pointers})
        if sources:
            phase_started = perf_counter()
            logger.info("Node %s tool selection started (%d retrieved sources)",
                        node.get("node_id"), len(sources))
            required_tool = str(node.get("expected_tool", "")).strip().lower()
            if required_tool:
                registered = {
                    str(item.get("name", "")).strip().lower()
                    for item in self.tool_registry.list_tools()
                }
                if required_tool not in registered:
                    raise LookupError(
                        f"Planner-required tool {required_tool!r} is not registered for node {node.get('node_id')}."
                    )
                if required_tool == "tabicl" and not self._tabicl_relevant_node(node):
                    raise ValueError("Planner-required TabICL tool is inconsistent with this branch intent.")
                # An explicit planner contract is executable routing, not a
                # suggestion for JEV to replace with a different tool.
                tool_name = required_tool
                logger.info("Using planner-required tool %s for node %s", tool_name, node.get("node_id"))
            else:
                tool_name = self._select_tool(original_query, node, sources)
            target = str(node.get("target", "")).strip()
            logger.info("Node %s tool selection completed in %.1fs: %s",
                        node.get("node_id"), perf_counter() - phase_started, tool_name)
            if tool_name and tool_name != "none":
                pointers, seen = [], set()
                for source in sources:
                    for pointer in source.get("pointers", []):
                        key = json.dumps(pointer, sort_keys=True, ensure_ascii=False, default=str)
                        if key not in seen:
                            seen.add(key)
                            pointers.append(pointer)
                inherited_results = [node.get("parent_result")]
                inherited_results.extend(
                    item.get("result") for item in available_evidence
                    if isinstance(item, dict)
                )
                for inherited in inherited_results:
                    if not isinstance(inherited, dict):
                        continue
                    inherited_tool_result = inherited.get("tool_result")
                    if not isinstance(inherited_tool_result, dict):
                        continue
                    for pointer in inherited_tool_result.get("pointers", []) or []:
                        key = json.dumps(pointer, sort_keys=True, ensure_ascii=False, default=str)
                        if key not in seen:
                            seen.add(key)
                            pointers.append(pointer)
                mentioned_files = []
                exact_file_mentions = []
                for pointer in pointers:
                    path = str(pointer.get("path", ""))
                    if not path or Path(path).suffix.lower() not in {".csv", ".tsv"}:
                        continue
                    filename = Path(path).name
                    visible_filename = re.sub(r"^file_[0-9a-fA-F]{6,}_", "", filename)
                    exact_pattern = rf"(?<![A-Za-z0-9_-]){re.escape(filename)}(?![A-Za-z0-9_-])"
                    visible_pattern = rf"(?<![A-Za-z0-9_-]){re.escape(visible_filename)}(?![A-Za-z0-9_-])"
                    if re.search(exact_pattern, target):
                        exact_file_mentions.append(path)
                    elif re.search(visible_pattern, target):
                        mentioned_files.append(path)
                # Uploaded sources carry an internal file ID prefix. A task
                # may cite the original public filename without that prefix;
                # resolve it only against this branch's retrieved pointers.
                if exact_file_mentions:
                    mentioned_set = set(exact_file_mentions)
                elif mentioned_files:
                    mentioned_set = set(mentioned_files)
                else:
                    mentioned_set = set()
                # A basename can occur in several geographic snapshots. Keep
                # the question's declared scope attached to source provenance;
                # never scan same-named files from unrelated regions together.
                if len(mentioned_set) > 1:
                    from ..llm_mode import DATASET_REGION
                    scope_tokens = [token.casefold() for token in
                                    re.findall(r"[A-Za-z0-9]+", DATASET_REGION.get()) if len(token) >= 4]
                    scoped = {
                        path for path in mentioned_set
                        if any(token in re.sub(r"[^a-z0-9]+", "_", path.casefold())
                               for token in scope_tokens)
                    }
                    if scoped:
                        mentioned_set = scoped
                    if len(mentioned_set) > 1:
                        # Multiple explicitly named, differently named files are
                        # a valid multi-source operation. Only reject unresolved
                        # same-basename copies (usually different geographic
                        # snapshots) that cannot be bound to one source.
                        basenames = [Path(path).name.casefold() for path in mentioned_set]
                        if len(set(basenames)) != len(basenames):
                            raise LookupError(
                                f"Node {node.get('node_id')} names same-basename source copies across the "
                                f"declared geographic scope; target must identify one source path: {sorted(mentioned_set)}."
                            )
                if mentioned_set and tool_name != "geo":
                    pointers = [
                        pointer for pointer in pointers
                        if str(pointer.get("path", "")) in mentioned_set
                    ]
                    logger.info(
                        "Node %s target names %d source file(s); restricted tool input from retrieval to %d pointer(s)",
                        node.get("node_id"), len(mentioned_set), len(pointers),
                    )
                elif not mentioned_set and re.search(r"\.(?:csv|tsv)(?:\b|$)", target, flags=re.IGNORECASE):
                    raise LookupError(
                        f"Node {node.get('node_id')} targets a CSV/TSV file not present in the retrieved sources: {target!r}."
                    )
                compatible_pointers = [pointer for pointer in pointers if self._supports(tool_name, pointer)]
                if not compatible_pointers and tool_name == "table":
                    geo_pointers = [pointer for pointer in pointers if self._supports("geo", pointer)]
                    if geo_pointers:
                        # GeoJSON layers are executed by the registered geo
                        # contract. Planner/JEV labels attribute scans and GIS
                        # ranking branches as "table" surprisingly often;
                        # when no tabular source supports that tool, preserve
                        # the retrieved geo sources and dispatch them to geo.
                        tool_name = "geo"
                        compatible_pointers = geo_pointers
                        logger.warning(
                            "Node %s requested table without table-compatible inputs; "
                            "using the registered geo executor on %d compatible source pointer(s)",
                            node.get("node_id"), len(geo_pointers),
                        )
                pointers = compatible_pointers
                if not pointers:
                    raise ValueError(
                        f"MainAgent selected {tool_name!r}, but retrieved sources contain no compatible pointers."
                    )
                try:
                    tool = self.tool_registry.get_tool(tool_name)
                    if tool is None:
                        raise LookupError(f"Selected tool {tool_name!r} is not registered.")
                    # Keep the user's task constraints attached to every branch.
                    # Planners often rewrite a prediction into short subtasks;
                    # passing only that text loses the requested target/task.
                    tool_query = (
                        f"Original request: {original_query}\n"
                        f"Branch task: {node.get('query', '')}\n"
                        f"Target: {node.get('target', '')}"
                    )
                    parent_result = node.get("parent_result")
                    if parent_result is not None:
                        # Pass the structured evidence once, without the duplicated
                        # tool_result, retrieval metadata, summaries and traces.
                        parent_evidence = {
                            "tool_used": parent_result.get("tool_used"),
                            "tool_status": parent_result.get("tool_status"),
                            "evidence_gaps": parent_result.get("evidence_gaps", []),
                            "data": compact_evidence_context(parent_result.get("data")),
                        }
                        if parent_evidence["data"] is None:
                            parent_evidence["summary"] = parent_result.get("summary", "")
                        tool_query += (
                            "\nStructured result from the parent Query Tree node:\n"
                            + bounded_evidence_json(parent_evidence)
                        )
                    tool_kwargs = {
                        "query": tool_query,
                        "target": node.get("target", ""),
                        "pointers": pointers,
                    }
                    external_inputs = []
                    for item in node.get("input_results", []):
                        if item["node_id"] == node.get("parent_id"):
                            continue
                        raw_data = item["result"].get("data")
                        if tool_name == "geosparql":
                            # OSM evidence may include a very large local-map
                            # payload. GeoSPARQL consumes only the explicit
                            # candidate/anchor pairs; do not recursively copy
                            # every feature geometry and tag into this tool call.
                            from ..tools.geosparql_tool import GeoSPARQLTool
                            compact_data = {"osm_candidate_anchor_pairs":
                                GeoSPARQLTool._osm_candidate_anchor_pairs([{"data": raw_data}])}
                        else:
                            compact_data = compact_evidence_context(raw_data)
                        external_inputs.append({"node_id": item["node_id"],
                            "planner_key": item.get("planner_key", ""), "query": item["query"],
                            "data": compact_data, "status": item["result"].get("tool_status")})
                    if external_inputs:
                        tool_kwargs["query"] += "\nDeclared producer results:\n" + bounded_evidence_json(external_inputs)
                    if tool_name == "table":
                        tool_kwargs["llm_client"] = self.llm
                        tool_kwargs["original_query"] = original_query
                        tool_kwargs["task_kind"] = node.get("task_kind", "retrieve")
                    if tool_name == "geosparql":
                        tool_kwargs["llm_client"] = self.llm
                        tool_kwargs["input_results"] = external_inputs
                    if tool_name == "geo":
                        tool_kwargs["llm_client"] = self.llm
                        tool_kwargs["context"] = {
                            "task_kind": node.get("task_kind", "retrieve"),
                            "original_request": original_query,
                            "branch_task": node.get("query", ""),
                            "target": node.get("target", ""),
                            "parent_result": parent_result,
                            "ancestor_results": node.get("ancestor_results", []),
                            "input_results": node.get("input_results", []),
                        }
                        tool_kwargs["operation_query"] = str(node.get("query", ""))
                    if tool_name == 'geo' and getattr(tool, 'lazy_enabled', False):
                        # Provenance is attached only to this optional tool call, never to persisted nodes.
                        sourced = []
                        for pointer in pointers:
                            owners = [s.get('node_id', s.get('source_node_id', '')) for s in sources
                                      if pointer in s.get('pointers', [])]
                            sourced.append({**pointer, 'source_node_id': next((v for v in owners if v), '')})
                        tool_kwargs['pointers'] = sourced
                        tool_kwargs['llm_client'] = self.llm
                        tool_kwargs['operation_cache'] = operation_cache
                    if tool_name == "tabicl":
                        tool_kwargs["scenario"] = prediction_scenario
                        # TableTool prepares a request-scoped in-memory input;
                        # TabICL remains the model executor. No intermediate
                        # file is written and ordinary table calls are unchanged.
                        table_tool = self.tool_registry.get_tool("table")
                        if table_tool and hasattr(table_tool, "prepare_prediction_input"):
                            requested_target = (
                                prediction_scenario.get("target")
                                if isinstance(prediction_scenario, dict)
                                else node.get("target", "")
                            )
                            prepared = table_tool.prepare_prediction_input(
                                query=tool_query,
                                target=str(requested_target or ""),
                                pointers=pointers,
                            )
                            if not isinstance(prepared, dict) or prepared.get("status") != "prepared":
                                raise RuntimeError(
                                    "TableTool did not produce the configured TabICL input: "
                                    f"{prepared!r}"
                                )
                            tool_kwargs["prepared_data"] = prepared
                    phase_started = perf_counter()
                    logger.info("Node %s %s tool execution started (%d pointers)",
                                node.get("node_id"), tool_name, len(pointers))
                    with self._tool_locks.get(tool_name, nullcontext()):
                        from .tool_calls import execute_model_tool

                        if self.llm is None:
                            raise RuntimeError("Query tools require a configured model for tool calls.")
                        tool_result = execute_model_tool(
                            self.llm, tool_name, tool, tool_kwargs, tool_query,
                            memory=query_memory, operation_cache=operation_cache, node_id=node.get("node_id", ""),
                            retrieval_task=str(node.get("query", "")),
                        )
                    logger.info("Node %s %s tool execution completed in %.1fs",
                                node.get("node_id"), tool_name, perf_counter() - phase_started)
                except Exception as exc:
                    logger.exception("MainAgent tool call failed for %s", node.get("node_id"))
                    raise RuntimeError(f"Tool {tool_name} failed for node {node.get('node_id')}: {exc}") from exc
                if isinstance(tool_result, dict):
                    if tool_result.get("status") == "error" or tool_result.get("error"):
                        raise RuntimeError(
                            f"Tool {tool_name} reported an error for node {node.get('node_id')}: "
                            f"{tool_result.get('error', tool_result.get('summary', 'unknown error'))}"
                        )
                    if tool_result.get("status") == "unsupported_operation":
                        # Preserve the explicit schema gap as an incomplete
                        # branch so Planner routes/JEV can process it.
                        tool_result["operation_status"] = "unsupported_operation"
                        tool_result["status"] = "incomplete"
                    if not isinstance(tool_result.get("summary", tool_result.get("conclusion")), str) or not str(
                        tool_result.get("summary", tool_result.get("conclusion", ""))
                    ).strip():
                        raise ValueError(f"Tool {tool_name} returned no explicit summary or conclusion.")
                    tool_result.setdefault("pointers", pointers)
                    tool_result["input_node_ids"] = result["input_node_ids"]
                tool_summary = tool_result.get("summary") or tool_result.get("conclusion")
                if not isinstance(tool_summary, str) or not tool_summary.strip():
                    raise TypeError(f"Tool {tool_name} summary/conclusion must be a non-empty string.")
                result.update({
                    "summary": tool_summary,
                    "conclusion": tool_result.get("conclusion", ""),
                    "data": tool_result.get("data"),
                    "tool_used": tool_name,
                    "tool_result": tool_result,
                    "tool_status": tool_result.get(
                        "status", tool_result.get("tool_status",
                            "completed" if tool_result.get("tool_used") != "none" else "skipped")
                    ),
                    "evidence_gaps": tool_result.get("evidence_gaps", []),
                    "follow_up_queries": tool_result.get("follow_up_queries", []),
                    "node_update": tool_result.get("node_update"),
                })
                if 'complete' in tool_result:
                    result['complete'] = tool_result['complete']
            else:
                raise RuntimeError("MainAgent did not select a tool for a branch with retrieved sources.")
        else:
            result.update({"tool_used": "none", "tool_status": "no_sources"})
        return result

    def propose_follow_up_candidates(self, original_query: str, node: dict,
                                     result: dict) -> dict:
        """Ask JEV to review every branch result and return only grounded follow-ups."""
        explicit = result.get("follow_up_queries") or []
        gaps = result.get("evidence_gaps") or []
        status = str(result.get("tool_status", "")).casefold()
        candidate_payloads = []

        if explicit and not isinstance(explicit, list):
            raise TypeError("follow_up_queries must be an array before JEV can review it.")
        from ..llm_mode import is_component_removed
        use_jev = self.jev_decider is not None and not is_component_removed("jev")
        if not use_jev and self.llm is None:
            raise RuntimeError("Follow-up review requires JEV.")
        if use_jev or self.llm is not None:
            evidence = {
                "summary": result.get("summary", ""),
                "tool_status": status,
                "evidence_gaps": gaps,
                "tool_proposed_follow_ups": explicit,
                # Candidate generation needs enough evidence to identify a gap,
                # not every returned table row. Keep the full result untouched
                # for evidence storage and final answer generation.
                "tool_data": self._compact_follow_up_evidence(
                    (result.get("tool_result") or {}).get("data", result.get("data"))
                ),
                "source_outcomes": [
                    {key: item.get(key) for key in ("complete", "stop_reason", "verified_matches", "overview_available")}
                    for item in (result.get("tool_result") or {}).get("structure_search", [])
                ],
            }
            context = {
                "original_request": original_query,
                "current_task": {
                    "query": node.get("query", ""),
                    "target": node.get("target", ""),
                    "possible_outcomes": node.get("possible_outcomes", []),
                    "outcome_routes": node.get("outcome_routes", []),
                    "planned_children": [
                        {key: child.get(key) for key in ("query", "target", "execution_policy", "activation_condition")}
                        for child in node.get("children", [])
                    ],
                },
                "all_other_tree_tasks": node.get("existing_tree_queries", []),
                "branch_evidence": evidence,
            }
            prompt = (
                "You are JEV reviewing one completed branch. Decide whether more investigation is needed and, if so, propose at most one evidence-grounded follow-up candidate. "
                "Return JSON exactly as {\"follow_up_queries\":[{\"query\":string,\"target\":string,\"modality\":\"text|geo|image\",\"expected_tool\":\"|table|geo|document|vision|tabicl|geosparql\",\"scope_hint\":string}]}. "
                "Return an empty array when the evidence answers this branch or the unresolved result is already represented by a declared route, a planned child, "
                "or any task in the existing tree. Propose a child only for a specific answer-relevant evidence gap that needs "
                "a distinct investigation. If a requested category is unavailable but the result contains named coordinate "
                "records and the tree has not measured nearby candidates, propose one type-independent nearest-candidate "
                "query over that same source; preserve multiple anchor rows, return names and measured distances, and do not "
                "filter on the missing category. Treat this as candidate evidence, not proof of category. Review tool_proposed_follow_ups against the evidence; do not accept them automatically. Never paraphrase, "
                "repeat, or broaden an existing task. Do not invent source files. "
                "Use an empty expected_tool when the source format is unknown. Keep query, target, and scope_hint each at or below 300 characters.\n"
                f"Context: {json.dumps(context, ensure_ascii=False, default=str)}"
            )
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "bounded_follow_up_candidates",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "follow_up_queries": {
                                "type": "array",
                                "maxItems": 1,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string", "minLength": 1, "maxLength": 300},
                                        "target": {"type": "string", "maxLength": 300},
                                        "modality": {"type": "string", "enum": ["text", "geo", "image"]},
                                        "expected_tool": {"type": "string", "enum": ["", "table", "geo", "document", "vision", "tabicl", "geosparql"]},
                                        "scope_hint": {"type": "string", "maxLength": 300},
                                    },
                                    "required": ["query", "target", "modality", "expected_tool", "scope_hint"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["follow_up_queries"],
                        "additionalProperties": False,
                    },
                },
            }
            if use_jev and not os.getenv("CITY_JEV_ENDPOINTS", "").startswith("typesafe+"):
                text = self.jev_decider.generate_json(
                    prompt=prompt,
                    schema=response_format["json_schema"]["schema"],
                    max_new_tokens=512,
                ).strip()
            else:
                response = invoke_llm(self.llm, prompt, response_format=response_format)
                text = response.content.strip() if hasattr(response, "content") else str(response).strip()
            try:
                parsed = json.loads(text)
            except Exception as exc:
                context_text = json.dumps(context, ensure_ascii=False, default=str)
                previous_text = text
                repair_prompt = (
                    "Return the same follow_up_queries JSON object from the previous response, preserving its "
                    "candidate meaning and field values. Output exactly one valid JSON object with no prefix or suffix.\n"
                    f"Original request context: {context_text}\n"
                    f"Previous response: {previous_text}"
                )
                estimated_wire_tokens = count_payload_tokens({
                    "messages": [{"role": "user", "content": repair_prompt}],
                    "response_format": response_format,
                }, envelope_tokens=256)
                if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS", "44000")):
                    context_text = compact_prompt_evidence(
                        self.llm, context_text,
                        purpose=(
                            "Preserve all branch IDs, task text, tool names, dependencies, evidence values, "
                            "and candidate follow-up requirements needed to repair follow-up JSON."
                        ),
                        target_tokens=8_000, chunk_tokens=8_000,
                    )
                    previous_text = compact_prompt_evidence(
                        self.llm, previous_text,
                        purpose=(
                            "Preserve the same follow_up_queries candidates, exact field values, and required "
                            "JSON fields while removing malformed wrappers and repetition."
                        ),
                        target_tokens=8_000, chunk_tokens=8_000,
                    )
                    repair_prompt = (
                        "Return the same follow_up_queries JSON object from the previous response, preserving its "
                        "candidate meaning and field values. Output exactly one valid JSON object with no prefix or suffix.\n"
                        f"Original request context: {context_text}\nPrevious response: {previous_text}"
                    )
                    estimated_wire_tokens = count_payload_tokens({
                        "messages": [{"role": "user", "content": repair_prompt}],
                        "response_format": response_format,
                    }, envelope_tokens=256)
                    logger.info(
                        "Follow-up repair context LLM-compacted: estimated_wire_tokens=%d",
                        estimated_wire_tokens,
                    )
                    if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS", "46000")):
                        raise RuntimeError(
                            "Follow-up repair prompt remains above the outbound token budget after semantic "
                            "compaction; request was not sent."
                        )
                if use_jev and not os.getenv("CITY_JEV_ENDPOINTS", "").startswith("typesafe+"):
                    repaired_text = self.jev_decider.generate_json(
                        prompt=repair_prompt,
                        schema=response_format["json_schema"]["schema"],
                        max_new_tokens=512,
                    ).strip()
                else:
                    repaired = invoke_llm(self.llm, repair_prompt, response_format=response_format)
                    repaired_text = repaired.content.strip() if hasattr(repaired, "content") else str(repaired).strip()
                try:
                    parsed = json.loads(repaired_text)
                except Exception as repair_exc:
                    raise ValueError(
                        f"MainAgent follow-up candidate response remained invalid JSON after one same-model correction: "
                        f"{repaired_text!r}"
                    ) from repair_exc
            if not isinstance(parsed, dict) or not isinstance(parsed.get("follow_up_queries"), list):
                raise TypeError("MainAgent follow-up candidate response must contain a follow_up_queries array.")
            candidate_payloads = parsed["follow_up_queries"]

        candidates = []
        rejected = []
        existing = [str(node.get("query", ""))]
        existing.extend(
            str(item.get("query", "")) for item in node.get("existing_tree_queries", [])
            if isinstance(item, dict)
        )
        allowed_targets = set()
        grounded_targets = [node.get("target", "")]
        grounded_targets.extend(
            item.get("target", "") for item in node.get("existing_tree_queries", [])
            if isinstance(item, dict)
        )
        for target in grounded_targets:
            value = str(target).strip()
            if value:
                allowed_targets.add(value.casefold())
                allowed_targets.add(Path(value).name.casefold())

        def canonical(value: str) -> str:
            return re.sub(r"[^\w]+", "", value.casefold(), flags=re.UNICODE)

        existing_canonical = {canonical(text) for text in existing if text.strip()}
        existing_vectors = None
        if candidate_payloads:
            if self.embedding_service is None:
                raise RuntimeError("Follow-up candidate validation requires the configured BGE embedding service.")
            import numpy as np
            existing_vectors = self._encode_follow_up_texts([text for text in existing if text.strip()])

        for raw in candidate_payloads:
            if isinstance(raw, str):
                candidate = {
                    "query": raw.strip(), "target": str(node.get("target", "")),
                    "modality": str(node.get("modality", "text")),
                    "expected_tool": "", "scope_hint": "",
                }
            elif isinstance(raw, dict):
                candidate = {
                    "query": str(raw.get("query", "")).strip(),
                    "target": str(raw.get("target", "")).strip(),
                    "modality": str(raw.get("modality", "text")),
                    "expected_tool": str(raw.get("expected_tool", "")),
                    "scope_hint": str(raw.get("scope_hint", "")),
                }
            else:
                raise TypeError("Follow-up candidates must be query strings or objects.")
            if not candidate["target"]:
                candidate["target"] = str(node.get("target", "")).strip()
            if not candidate["query"]:
                raise ValueError("Follow-up candidate query must not be empty.")
            if candidate["modality"] not in {"text", "geo", "image"}:
                raise ValueError(f"Unsupported follow-up candidate modality: {candidate['modality']!r}.")
            if candidate["expected_tool"] not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
                raise ValueError(f"Unsupported follow-up candidate tool: {candidate['expected_tool']!r}.")
            if any(len(candidate[key]) > limit for key, limit in (("query", 300), ("target", 300), ("scope_hint", 300))):
                raise ValueError("Follow-up candidate exceeds the constrained JEV field length.")
            target_key = candidate["target"].casefold()
            target_basename = Path(candidate["target"]).name.casefold()
            if allowed_targets and target_key not in allowed_targets and target_basename not in allowed_targets:
                rejected.append({
                    "query": candidate["query"],
                    "reason": "target_not_grounded_in_current_or_planned_sources",
                })
                continue
            normalized = canonical(candidate["query"])
            if normalized in existing_canonical:
                rejected.append({"query": candidate["query"], "reason": "exact_duplicate"})
                continue
            vector = self._encode_follow_up_texts([candidate["query"]])[0]
            similarities = []
            for prior in existing_vectors or []:
                denominator = float(np.linalg.norm(vector) * np.linalg.norm(prior))
                similarities.append(float(np.dot(vector, prior) / denominator) if denominator else 0.0)
            max_similarity = max(similarities, default=0.0)
            if max_similarity >= 0.96:
                rejected.append({
                    "query": candidate["query"], "reason": "semantic_duplicate",
                    "max_existing_query_cosine": round(max_similarity, 4),
                })
                continue
            if all(candidate["query"] != item["query"] for item in candidates):
                candidates.append(candidate)
            if len(candidates) >= 4:
                break

        return {
            "follow_up_candidates": candidates,
            "rejected_follow_up_candidates": rejected,
        }

    def _encode_follow_up_texts(self, texts: list[str]):
        """Batch and request-cache duplicate-check embeddings across parallel branches."""
        if self.embedding_service is None:
            raise RuntimeError("Follow-up candidate validation requires the configured BGE embedding service.")
        unique = list(dict.fromkeys(text for text in texts if text.strip()))
        with self._follow_up_embedding_lock:
            missing = [text for text in unique if text not in self._follow_up_embedding_cache]
            if missing:
                vectors = self.embedding_service.encode(missing)
                if len(vectors) != len(missing):
                    raise RuntimeError("BGE returned a different number of vectors than follow-up texts.")
                self._follow_up_embedding_cache.update(zip(missing, vectors))
            return [self._follow_up_embedding_cache[text] for text in texts if text.strip()]

    def _compact_follow_up_evidence(self, value: Any) -> Any:
        """Bound follow-up prompt size while retaining schema, counts, and row examples."""
        sample_keys = {"rows", "matched_rows", "records", "features", "matches"}
        tokenizer = getattr(getattr(self.jev_decider, "model", None), "tokenizer", None)

        def compact(item: Any, key: str = "", depth: int = 0) -> Any:
            if isinstance(item, dict):
                output = {}
                for name, child in item.items():
                    if len(output) >= 40:
                        output["_omitted_fields"] = len(item) - len(output)
                        break
                    output[name] = compact(child, str(name), depth + 1)
                return output
            if isinstance(item, list):
                limit = 3 if key in sample_keys else 6
                output = [compact(child, key, depth + 1) for child in item[:limit]]
                if len(item) > limit:
                    output.append({"_omitted_items": len(item) - limit})
                return output
            if isinstance(item, str):
                if depth > 6 and count_tokens(item, tokenizer) > 240:
                    return prefix_by_tokens(item, 240, tokenizer=tokenizer) + "…"
                if count_tokens(item, tokenizer) > 1200:
                    return prefix_by_tokens(item, 1200, tokenizer=tokenizer) + "…"
                return item
            return item

        return compact(value)

    def _select_tool(self, original_query: str, node: dict, sources: list[dict]) -> Optional[str]:
        available = self.tool_registry.list_tools()
        names = {str(item.get("name", "")).lower() for item in available}
        pointers = [pointer for source in sources for pointer in source.get("pointers", [])]
        expected = str(node.get("expected_tool", "")).lower()
        if expected:
            if expected not in names:
                branch_text = " ".join((original_query, str(node.get("query", "")),
                                         str(node.get("target", ""))))
                requires_spatial_operation = bool(re.search(
                    r"(?i)\b(?:within|near|nearest|closest|distance|radius|buffer|intersect|intersection|"
                    r"contains|overlap|spatial\s+join|area|boundary|topology)\b",
                    branch_text,
                ))
                table_can_read_source = (
                    expected == "geosparql" and "table" in names and not requires_spatial_operation
                    and any(self._supports("table", pointer) for pointer in pointers)
                )
                if table_can_read_source:
                    logger.warning(
                        "Planner requested unavailable GeoSPARQL for a non-spatial source lookup; "
                        "using the registered table tool for node %s",
                        node.get("node_id"),
                    )
                    return "table"
                raise LookupError(f"Planner-required tool {expected!r} is not registered.")
            if expected == "tabicl" and not self._tabicl_relevant_node(node):
                raise ValueError("Planner-required TabICL tool is inconsistent with this branch intent.")
            if not any(self._supports(expected, pointer) for pointer in pointers):
                pointer_types = sorted({str(pointer.get("type", "unknown")) for pointer in pointers})
                raise ValueError(
                    f"Planner-required tool {expected!r} has no compatible retrieved source pointer; "
                    f"retrieved pointer types were {pointer_types}."
                )
        if not available:
            return None
        compatible_names = {
            name for name in names
            if any(self._supports(name, pointer) for pointer in pointers)
            and (name != "tabicl" or self._tabicl_relevant_node(node))
        }
        if not compatible_names:
            pointer_types = sorted({str(pointer.get("type", "unknown")) for pointer in pointers})
            raise LookupError(
                "No registered tool can consume the retrieved source pointers; "
                f"retrieved pointer types were {pointer_types}."
            )
        lines, pointer_types = [], []
        for source in sources:
            for pointer in source.get("pointers", []):
                kind = str(pointer.get("type", ""))
                pointer_types.append(kind)
                lines.append(
                    f"type={kind}, path={pointer.get('path', '')}, column={pointer.get('column', '')}, "
                    f"source={source.get('description', '')}"
                )
        from ..llm_mode import is_component_removed
        use_jev = self.jev_decider is not None and not is_component_removed("jev")
        if self.llm is None and not use_jev:
            raise RuntimeError("MainAgent tool selection requires the configured LLM when JEV is removed.")
        geo_tool = self.tool_registry.get_tool('geo') if 'geo' in names else None
        structure_hint = ('geo also reads exact fields and objects inside retrieved JSON/GeoJSON files; '
                          if getattr(geo_tool,'lazy_enabled',False) else '')
        prompt = (
            f"Choose exactly one tool from {', '.join(sorted(compatible_names))}.\n"
            f"Original request: {original_query}\nBranch: {node.get('query', '')}\n"
            f"{('Planner suggestion (consider it, but choose from the compatible tools based on evidence): ' + expected + chr(10)) if expected else ''}"
            f"Retrieved sources:\n{chr(10).join(lines)}\n"
            "Select only a tool appropriate to both the task and sources. table handles rows; geo handles geometry/distance; "
            "geosparql queries RDF only when a retrieved pointer declares a geosparql_manifest binding; "
            "document handles documents; vision handles images; tabicl fits a labeled table with an explicit target and can compare supplied baseline/scenario feature rows. "
            + structure_hint + 'Return JSON exactly as {"tool":"<one listed registered tool name>"}; do not return a sub-operation or an unlisted tool name.'
        )
        if use_jev:
            choice = self.jev_decider.select_tool(prompt=prompt, allowed_tools=sorted(compatible_names))
            logger.info("JEV selected tool %s for node %s using %s", choice, node.get("node_id"),
                        getattr(self.jev_decider, "model_id", type(self.jev_decider).__name__))
        else:
            # Compatibility for standalone MainAgent users; production Orchestrator
            # always injects the required JEV decider.
            response = invoke_llm(
                self.llm,
                prompt,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "registered_tool_selection",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"tool": {"type": "string", "enum": sorted(compatible_names)}},
                            "required": ["tool"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
            text = response.content.strip() if hasattr(response, "content") else str(response).strip()
            try:
                selected = json.loads(text)
            except Exception as exc:
                raise ValueError(f"MainAgent constrained tool selection was invalid JSON: {text!r}") from exc
            if not isinstance(selected, dict) or set(selected) != {"tool"}:
                raise ValueError("MainAgent constrained tool selection must contain only the tool field.")
            choice = str(selected["tool"]).casefold()
        if choice not in compatible_names:
            raise ValueError(
                f"MainAgent selected a tool outside the pointer-compatible set "
                f"{sorted(compatible_names)}: {choice!r}."
            )
        if choice == "none":
            raise RuntimeError("MainAgent selected no tool for a branch with retrieved sources.")
        if choice not in names:
            raise ValueError(f"MainAgent selected unavailable tool {choice!r}.")
        if choice == "tabicl" and not self._tabicl_relevant_node(node):
            raise ValueError("MainAgent selected TabICL for a branch without prediction intent.")
        if not any(self._supports(choice, pointer) for pointer in pointers):
            raise ValueError(f"MainAgent selected {choice!r} for incompatible retrieved source pointers.")
        return choice

    @staticmethod
    def _tabicl_relevant_node(node: dict) -> bool:
        """Prevent a prediction intent in the root query from routing every branch to TabICL."""
        branch_text = " ".join((str(node.get("query", "")), str(node.get("target", "")))).casefold()
        markers = ("tabicl", "predict", "prediction", "forecast", "estimate", "regression", "classification",
                   "classifier", "scenario", "counterfactual", "what if", "回归", "预测", "预估", "预报", "分类", "反事实")
        return any(marker in branch_text for marker in markers)

    @staticmethod
    def _supports(tool_name: str, pointer: dict) -> bool:
        """Reject tool/source format mismatches before handing data to a tool."""
        kind = str(pointer.get("type", "")).lower()
        raw_path = str(pointer.get("path", ""))
        path = raw_path.lower()
        suffix = path.rsplit(".", 1)[-1] if "." in path else ""
        if tool_name == "geosparql":
            return kind == "geosparql" and bool(pointer.get("geosparql_manifest"))
        if tool_name == "geo":
            if kind in {"gis_vector", "gis_layer", "gis_raster", "gis_raster_band"}:
                return True
            if suffix in {"shp", "gpkg", "gml", "kml", "gpx", "tif", "tiff", "vrt", "zip"}:
                return True
            if suffix == "geojson" or path.endswith(".geojson.gz"):
                return True
            # A .json suffix or a stale `type=geojson` pointer does not prove
            # that the payload is GeoJSON. Inspect JSON sources before routing
            # them to spatial operations.
            if suffix == "json" or path.endswith(".json.gz") or kind in {"geojson", "geojson_filter", "json"}:
                return MainAgent._is_feature_collection(raw_path)
            return False
        if tool_name == "table":
            return kind in {"csv", "csv_column", "table"} or suffix in {"csv", "tsv"}
        if tool_name == "tabicl":
            return kind in {"csv", "csv_column", "table"} or suffix in {"csv", "tsv"}
        if tool_name == "document":
            if suffix == "json" or path.endswith(".json.gz"):
                return not MainAgent._is_feature_collection(raw_path)
            return kind in {"pdf", "pdf_section", "text", "document"} or suffix in {"pdf", "txt", "md", "docx"}
        if tool_name == "vision":
            return kind in {"image", "image_region"} or suffix in {"png", "jpg", "jpeg", "tif", "tiff", "webp"}
        return False

    @staticmethod
    def _is_feature_collection(path: str) -> bool:
        """Validate JSON payload shape instead of trusting its filename or pointer label."""
        import gzip
        from pathlib import Path

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Retrieved JSON source is unavailable: {path!r}.")
        opener = gzip.open if source.name.lower().endswith(".gz") else open
        try:
            with opener(source, "rt", encoding="utf-8-sig", errors="strict") as stream:
                payload = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Retrieved JSON source cannot be parsed for format validation: {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            return False
        features = payload.get("features")
        if not isinstance(features, list):
            raise ValueError(f"GeoJSON FeatureCollection has no valid features array: {path}.")
        for feature in features:
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise ValueError(f"GeoJSON FeatureCollection contains an invalid Feature: {path}.")
            geometry = feature.get("geometry")
            if not isinstance(geometry, dict) or not geometry.get("type"):
                raise ValueError(f"GeoJSON FeatureCollection contains a Feature without geometry: {path}.")
        return True

