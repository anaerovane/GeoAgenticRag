"""
Planner — 生成初始 Query Tree

输入: 用户 Query（英文）
输出: 多层嵌套 Query Tree（英文子查询，3-5 层深度）
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Optional, Any

from .query_tree import QueryTree

from ..llm_mode import compact_prompt_evidence, invoke_llm

logger = logging.getLogger(__name__)

from .planner_instructions import PLANNER_SYSTEM_PROMPT, FAST_PLANNER_SYSTEM_PROMPT


def _fast_query_node_limit() -> int:
    """Return a configurable fast-plan capacity without silently truncating trees."""
    value = int(os.getenv("CITY_FAST_MAX_QUERY_NODES", "24"))
    if value < 8:
        raise ValueError("CITY_FAST_MAX_QUERY_NODES must be at least 8.")
    return value


def _fast_query_branch_limit() -> int:
    """Return the per-parent child bound used by the fast planner."""
    value = int(os.getenv("CITY_FAST_MAX_QUERY_CHILDREN", "8"))
    if not 1 <= value <= 8:
        raise ValueError("CITY_FAST_MAX_QUERY_CHILDREN must be between 1 and 8.")
    return value


class Planner:
    """查询树规划器 — 一次性生成 3-5 层嵌套树（英文）"""

    def __init__(self, llm_client: Optional[Any] = None,
                 description_tree: Optional[Any] = None,
                 embedding_service: Optional[Any] = None):
        self.llm = llm_client
        self.description_tree = description_tree
        self.embedding_service = embedding_service

    def plan(self, user_query: str) -> QueryTree:
        if self.llm is None:
            raise RuntimeError("Query planning requires the configured LLM; no heuristic fallback is allowed.")
        from ..llm_mode import QUERY_MODE
        fast_mode = QUERY_MODE.get() == "fast"
        route_endpoints = self._cycling_route_endpoints(user_query)
        if route_endpoints:
            # This narrow plan contains no inferred facts: it runs two exact
            # point lookups and one line-network inspection, then invokes the
            # registered deterministic graph operation only on those sources.
            # Keeping this execution skeleton explicit avoids the planner
            # treating line vertices as Point features.
            tree = self._build_cycling_route_tree(user_query, *route_endpoints)
            self._validate_minimum_structure(tree, fast_mode=fast_mode, user_query=user_query)
            return tree
        self._last_plan_response_text = ""
        # Keep planner correction bounded, but honor the configured second
        # attempt: a single malformed shallow tree must not turn a solvable
        # question into a failed benchmark item after one stochastic response.
        max_replans = min(2, int(os.getenv("CITY_PLANNER_MAX_REPLANS", "1")))
        if max_replans < 0:
            raise ValueError("CITY_PLANNER_MAX_REPLANS must be non-negative.")
        last_error = None
        for attempt in range(max_replans + 1):
            try:
                if attempt == 0:
                    tree = QueryTree(user_query)
                    self._llm_plan(tree, user_query)
                else:
                    repaired_text = self._repair_plan_response(
                        user_query=user_query,
                        invalid_plan=self._last_plan_response_text,
                        validation_error=str(last_error),
                    )
                    tree = QueryTree(user_query)
                    self._populate_tree_from_response(tree, user_query, repaired_text, fast_mode)
                self._ensure_nearest_category_anchor_fallback(tree, user_query, fast_mode=fast_mode)
                self._ensure_nearest_category_osm_evidence(tree, user_query, fast_mode=fast_mode)
                self._ensure_required_geosparql(tree, user_query)
                self._ensure_required_osm_amenity(tree, user_query, fast_mode=fast_mode)
                # Input dependencies may cross conditional branches. The runtime
                # waits for those producers and skips consumers when the selected
                # route prunes a required producer; rejecting the whole plan here
                # incorrectly turns a valid IF tree into a planning failure.
                self._validate_minimum_structure(tree, fast_mode=fast_mode, user_query=user_query)
                self._validate_required_geosparql(tree, user_query)
                self._validate_required_osm_amenity(tree, user_query)
                self._validate_nearest_category_anchor_fallback(tree, user_query)
                return tree
            except ValueError as validation_error:
                raw_plan = getattr(self, "_last_plan_response_text", "")
                if not raw_plan:
                    raise
                if attempt == max_replans:
                    raise ValueError(
                        f"Planner failed to produce a valid Query Tree after {max_replans} re-plans: "
                        f"{validation_error}"
                    ) from validation_error
                logger.warning(
                    "Planner tree rejected; requesting same-provider re-plan %s/%s: %s",
                    attempt + 1, max_replans, validation_error,
                )
                last_error = validation_error
        raise AssertionError("Planner re-plan loop exited unexpectedly.")

    def _llm_plan(self, tree: QueryTree, user_query: str):
        """用 LLM 生成嵌套规划（英文）"""
        self._source_plan_nodes = []
        from ..llm_mode import QUERY_MODE
        fast_mode = QUERY_MODE.get() == "fast"
        system_prompt = FAST_PLANNER_SYSTEM_PROMPT if fast_mode else PLANNER_SYSTEM_PROMPT
        system_prompt += (
            "\nFor geo branches, use retrieve to inspect one layer's schema or look up records "
            "by exact observed property values. Use compute to measure distances, rank nearest "
            "points, or count points within a radius. A geo compute branch scans its target "
            "layer directly. Pass layer references and verified anchor/filter values into that "
            "branch. Do not create prerequisite branches that export all target rows or request "
            "distances as if they were stored attributes. Keep these roles when increasing tree depth."
        )
        depth_limit = min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5")))
        branch_limit = _fast_query_branch_limit() if fast_mode else 8
        if fast_mode:
            if os.getenv("CITY_TREE_CAPS_EXPERIMENT") == "1":
                system_prompt = system_prompt.replace(
                    "at least THREE task levels below the implicit root (at least FOUR levels including the root)",
                    f"at most {depth_limit} task levels below the implicit root; this is a maximum, "
                    "so use fewer levels when the question needs less",
                ).replace(
                    "at least THREE task nodes below the root",
                    f"at most {depth_limit} task nodes on any path below the root; use fewer when justified",
                )
            else:
                required_depth = min(3, depth_limit)
                depth_words = {1: "ONE", 2: "TWO", 3: "THREE"}
                required_word = depth_words[required_depth]
                system_prompt = system_prompt.replace(
                    "at least THREE task levels below the implicit root (at least FOUR levels including the root)",
                    f"at least {required_word} task levels below the implicit root "
                    f"(at least {required_depth + 1} levels including the root)",
                ).replace(
                    "at least THREE task nodes below the root",
                    f"at least {required_word} task nodes below the root",
                )
        # Both query modes are grounded in the same persisted Description Tree.
        # The planner may select the execution path, but it cannot invent the
        # available files or skip source inspection in report mode.
        source_context = self._retrieve_planning_sources(user_query)
        self._last_planning_source_context = source_context
        prompt_sources = []
        for candidate in source_context:
            pointers = []
            for pointer in candidate.get("pointers", []):
                compact_pointer = {key: pointer[key] for key in
                    ("file", "type", "geometry_type", "geometry_types", "column", "count_column")
                    if key in pointer}
                profile = pointer.get("observed_profile") or {}
                if profile:
                    compact_pointer["observed_profile"] = {
                        "columns": list(profile.get("columns", [])),
                        "row_count": profile.get("row_count"),
                    }
                binding = pointer.get("geosparql_binding") or {}
                if binding:
                    compact_pointer["geosparql_binding"] = {
                        key: binding[key] for key in
                        ("geometry_crs", "geometry_count", "graph_uri", "source_file")
                        if key in binding
                    }
                pointers.append(compact_pointer)
            prompt_sources.append({
                "node_id": candidate.get("node_id"),
                "description": str(candidate.get("description", "")),
                "score": candidate.get("score"),
                "node_modality": candidate.get("node_modality"),
                "representation_modalities": candidate.get("representation_modalities", []),
                "pointers": pointers,
            })
        source_context_json = json.dumps(prompt_sources, ensure_ascii=False, separators=(",", ":"))
        node_limit = _fast_query_node_limit()
        self._last_planner_system_prompt = system_prompt
        self._last_planner_source_context_json = source_context_json
        self._last_planner_query_limits = (
            f"At most {node_limit - 1} non-root nodes, depth {depth_limit}, "
            f"and {branch_limit} child node(s) per parent. Use fewer nodes where justified."
        )
        from ..llm_mode import DATASET_REGION
        prompt = (
            f"{system_prompt}\n\n"
            f"Dataset geographic scope (context, not a modification of the question): {DATASET_REGION.get() or 'infer only from the question and sources'}\n\n"
            f"Configured source-coordinate ranking metric: {os.getenv('CITY_SPATIAL_DISTANCE_METRIC', 'haversine_m')}. "
            "euclidean_degrees means SQRT((candidate_lat-anchor_lat)^2 + (candidate_lon-anchor_lon)^2) "
            "on the original coordinate pairs, without converting or rescaling to metres. Preserve the "
            "configured metric in every candidate-ranking node unless the user explicitly requests another.\n\n"
            "A source pointer may include observed_query_label_matches. These are literal query phrases found "
            "in the loaded source's name/title/address properties with measured record IDs and coordinates. "
            "When a branch needs a named place anchor, prefer a source with a matching observed record over "
            "a semantically related source that has no matching record; retain ambiguity if multiple observed "
            "records or sources match. These hints do not replace tool execution or distance calculation.\n\n"
            f"Description Tree source candidates retrieved for planning: "
            f"{source_context_json}\n\n"
            f"Question: {user_query}\n\nPlan:"
        )
        if not 1 <= depth_limit <= 6:
            raise ValueError("CITY_FAST_MAX_QUERY_DEPTH must be between 1 and 6.")
        node_limit = _fast_query_node_limit()
        prompt += (
            f"\nHard execution limits: at most {node_limit - 1} non-root nodes, depth {depth_limit} below the implicit root, "
            f"and {branch_limit} child node(s) per parent. The child count is a maximum; use fewer where the question "
            "does not require more investigations. "
            "Use concise node queries (one sentence, <=300 characters), concise outcomes, and no duplicate retrieval "
            "stages. Combine operations supported by one tool while preserving required answer evidence."
        )
        max_output_tokens = min(16384, int(os.getenv("CITY_PLANNER_MAX_TOKENS", "8192")))
        if not 1024 <= max_output_tokens <= 16384:
            raise ValueError("CITY_PLANNER_MAX_TOKENS must be between 1024 and 16384.")
        invoke_options = {
            "_thinking_policy": "disabled" if fast_mode else "enabled",
            "timeout": float(os.getenv("CITY_PLANNER_TIMEOUT_SECONDS", "600")),
            "max_tokens": max_output_tokens,
            "response_format": (
                {"type": "json_schema", "json_schema": {
                    "name": "fast_query_tree", "strict": True,
                    "schema": self._fast_plan_json_schema(),
                }} if fast_mode else {"type": "json_schema", "json_schema": {
                    "name": "report_query_tree", "strict": True,
                    "schema": self._report_plan_json_schema(),
                }}
            ),
        }
        # Compatible providers may accept response_format without enforcing it.
        # Supply the same contract as prompt text; local validation remains authoritative.
        prompt += (
            "\nComplete JSON Schema for your output (every required field applies to EVERY node, "
            "including synthesis nodes; obey all string length limits):\n"
            + json.dumps(invoke_options["response_format"]["json_schema"]["schema"], separators=(",", ":"))
        )
        response = invoke_llm(
            self.llm,
            prompt,
            **invoke_options,
        )
        result_text = response.content.strip() if hasattr(response, "content") else str(response)
        response_metadata = getattr(response, "response_metadata", {}) or {}
        finish_reason = response_metadata.get("finish_reason")
        if finish_reason == "length":
            raise ValueError(
                "Planner LLM output reached its token limit "
                f"(CITY_PLANNER_MAX_TOKENS={max_output_tokens}); Query Tree creation stopped."
            )
        if not result_text:
            raise ValueError("Planner LLM returned an empty response; Query Tree creation stopped.")
        self._last_plan_response_text = result_text
        data_dir = os.getenv("CITY_DATA_DIR")
        if data_dir:
            plan_dir = Path(data_dir) / "planner_plans"
            plan_dir.mkdir(parents=True, exist_ok=True)
            (plan_dir / f"{tree.root_id}.json").write_text(result_text, encoding="utf-8")
        self._last_planner_prompt = prompt
        self._last_planner_invoke_options = invoke_options
        self._populate_tree_from_response(tree, user_query, result_text, fast_mode)

    def _populate_tree_from_response(self, tree: QueryTree, user_query: str,
                                    result_text: str, fast_mode: bool) -> None:
        try:
            data = self._parse_json(result_text)
        except Exception as exc:
            raise ValueError(f"Planner LLM returned invalid JSON: {exc}") from exc
        if not isinstance(data.get("nodes"), list) or not data["nodes"]:
            raise ValueError("Configured planner response must contain a non-empty nodes array.")
        if fast_mode:
            self._normalize_missing_fast_flat_node_keys(data)
        from jsonschema import validate, ValidationError
        try:
            validate(data, self._fast_plan_json_schema() if fast_mode else self._report_plan_json_schema())
        except ValidationError as error:
            raise ValueError(f"Planner JSON contract violated at {list(error.absolute_path)}: {error.message}") from error
        if fast_mode:
            data = self._nest_flat_plan(data)
        self._normalize_source_tool_bindings(data["nodes"])
        self._materialize_required_routes(data["nodes"])
        # A structural repair is parsed into a new QueryTree. Clear IDs captured
        # while parsing the rejected tree before recording this response's nodes;
        # otherwise fast-plan route resolution can dereference stale node IDs.
        self._source_plan_nodes = []
        self._validate_layer_evidence_goals(data["nodes"], require_evidence_key=fast_mode)

        if fast_mode:
            # Bound the initial tree while reserving one slot for an explicit prediction branch.
            max_nodes = _fast_query_node_limit()
            prediction_requested = self._has_prediction_intent(user_query)
            category_evidence_reserved = int(self._nearest_category_task(user_query))
            plan_budget = max_nodes - 1 - int(prediction_requested) - category_evidence_reserved
            self._add_nodes_breadth_first(
                tree, data.get("nodes", []), max_nodes=plan_budget,
                max_depth=min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5"))),
            )
        else:
            for node_data in data.get("nodes", []):
                self._add_node_recursive(tree, node_data, parent_id=tree.root_id)
        self._ensure_prediction_branch(tree, user_query)

    @staticmethod
    def _normalize_missing_fast_flat_node_keys(data: dict) -> None:
        """Fill omitted flat-plan keys only when their list positions make them unambiguous.

        Fast plans use a flat node list with ``parent_key`` links. Some compatible
        providers omit ``node_key`` on otherwise complete nodes even when the
        references show the canonical ``n1``, ``n2``, ... sequence. Preserve all
        authored keys and only fill a missing key when the node's one-based list
        position is unused; the normal schema and dependency validation still run
        immediately afterward.
        """
        nodes = data.get("nodes")
        if not isinstance(nodes, list) or not nodes or not all(
            isinstance(node, dict) and "parent_key" in node for node in nodes
        ):
            return
        missing = [(index, node) for index, node in enumerate(nodes, start=1)
                   if not str(node.get("node_key", "")).strip()]
        if not missing:
            return
        authored = [str(node.get("node_key", "")).strip() for node in nodes]
        if len([key for key in authored if key]) != len(set(key for key in authored if key)):
            return
        if any(key and key != f"n{index}" for index, key in enumerate(authored, start=1)):
            return
        proposals = [f"n{index}" for index, _ in missing]
        for (index, node), key in zip(missing, proposals):
            node["node_key"] = key
            logger.warning("Filled omitted fast-plan node_key=%s from its unique flat-list position", key)

    @staticmethod
    def _normalize_source_tool_bindings(nodes: list[dict]) -> None:
        """Bind coordinate-table work to the table tool when the source is CSV/TSV."""
        for node in nodes:
            target = str(node.get("target", ""))
            expected = str(node.get("expected_tool", "")).casefold()
            suffix_match = re.search(r"\.(csv|tsv)(?:\b|$)", target, re.IGNORECASE)
            if expected == "geo" and suffix_match:
                node["expected_tool"] = "table"
                logger.info(
                    "Normalized planner tool binding for tabular spatial source %s: geo -> table",
                    target,
                )
            Planner._normalize_source_tool_bindings(node.get("children", []))

    def _repair_plan_response(self, user_query: str, invalid_plan: str,
                              validation_error: str) -> str:
        """Correct one invalid generated tree using the already configured Planner API."""
        configured_depth = min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5")))
        required_depth = min(3, configured_depth)
        depth_repair = (
            f"The previous response was too shallow. Return a complete replacement tree with at least {required_depth} query "
            "levels below the implicit root. Add real source-retrieval, feature-identification, and result "
            "operations as producer-consumer stages, plus sibling tasks for distinct requested answer facts. "
            "Do not repeat the shallow plan, invent sources, or add filler nodes.\n"
            if "query levels below the implicit root" in validation_error else ""
        )
        geosparql_repair = (
            "The source candidates include a verified CRS-backed GeoSPARQL binding, but the requested numeric-radius "
            "operation has no GeoSPARQL node. Add a real expected_tool=geosparql evidence node that runs the requested "
            "radius/distance over that bound graph and returns named candidates and measured distances. Keep any "
            "independent table or OSM category-verification branches, declare dependencies, and preserve the tree's "
            "other evidence goals. Do not claim GeoSPARQL supplies categories it does not contain.\n"
            if "verified GeoSPARQL binding" in validation_error else ""
        )
        osm_amenity_repair = (
            "Add a distinct conditional expected_tool=table node targeting the coordinate-bearing source CSV. "
            "Its query must explicitly request the OSM/OpenStreetMap amenity lookup for the named entity and it "
            "must consume the exact anchor-lookup producer after that producer completes. Add success and "
            "unresolved synthesis paths using the OSM result. Do not use amenities.csv vocabulary as entity "
            "classification and do not impose a distance cutoff.\n"
            if "direct named-entity amenity question requires a conditional OSM evidence branch" in validation_error else ""
        )
        osm_anchor_repair = (
            "Add a conditional expected_tool=table recovery node targeting the same coordinate-bearing CSV as the "
            "anchor lookup. It must consume the anchor classification node on its unresolved r2 route, resolve the "
            "named anchor through OSM, and only then run the requested nearest/closest OSM-category search if the "
            "OSM resolution is unique. Add an unresolved synthesis path for no-match/ambiguous OSM resolution. "
            "Preserve the regular source-coordinate path and do not invent coordinates or select a fuzzy match.\n"
            if "nearest-category anchor miss requires an OSM recovery branch" in validation_error else ""
        )
        osm_category_repair = (
            "Add an executable expected_tool=table node that performs the requested OSM category search against "
            "the configured regional source. Include the exact requested category token(s) from the user question "
            "in the node query, consume the exact-name coordinate lookup, preserve all matching anchor coordinates, "
            "and report per-anchor nearest results without inventing a distance cutoff. Wire this node into the "
            "success and unresolved synthesis routes.\n"
            if "Nearest-category query has no executable OSM category evidence node" in validation_error else ""
        )
        system_prompt = getattr(self, "_last_planner_system_prompt", PLANNER_SYSTEM_PROMPT)
        source_context = getattr(self, "_last_planner_source_context_json", "[]")
        query_limits = getattr(self, "_last_planner_query_limits", "")
        from ..llm_mode import DATASET_REGION
        prompt = (
            f"{system_prompt}\n\n"
            "The previous Query Tree failed local validation. Correct the complete JSON tree while preserving "
            "query meaning, evidence goals, node hierarchy, modalities, tools, and source grounding. Make only "
            "changes required to satisfy the validation error. Treat status coverage as a strict checklist for "
            "EVERY node: at least one route must contain completed, and at least one unresolved route must contain "
            "all of no_match, no_sources, and incomplete. Only nodes with expected_tool=tabicl must also include "
            "no_usable_prediction on an unresolved route; other nodes must not include it. Do not omit any "
            "required status because it seems unlikely for this query. Conditional children must name valid parent route IDs; route "
            "and activation declarations must be internally consistent. Do not remove a supported answer direction "
            "or invent a source. Return the entire corrected JSON object matching the JSON Schema supplied in "
            "response_format, and nothing else.\n\n"
            f"{depth_repair}"
            f"{geosparql_repair}"
            f"{osm_amenity_repair}"
            f"{osm_anchor_repair}"
            f"{osm_category_repair}"
            f"Dataset geographic scope: {DATASET_REGION.get() or 'infer only from question and sources'}\n"
            f"Configured source-coordinate ranking metric: {os.getenv('CITY_SPATIAL_DISTANCE_METRIC', 'haversine_m')}\n"
            f"Execution limits: {query_limits}\n"
            f"Available Description Tree source candidates (do not invent additional sources): {source_context}\n"
            f"Original question: {user_query}\n"
            f"Validation error: {validation_error}\n"
            f"Previous JSON plan:\n{invalid_plan}\n\nCorrected plan:"
        )
        logger.info(
            "Planner repair prompt assembled: chars=%d source_context_chars=%d invalid_plan_chars=%d",
            len(prompt), len(source_context), len(invalid_plan),
        )
        response = invoke_llm(self.llm, prompt, **self._last_planner_invoke_options)
        repaired_text = response.content.strip() if hasattr(response, "content") else str(response).strip()
        metadata = getattr(response, "response_metadata", {}) or {}
        if metadata.get("finish_reason") == "length":
            raise ValueError("Planner structural correction reached the configured token limit; Query Tree creation stopped.")
        if not repaired_text:
            raise ValueError("Planner structural correction returned an empty response; Query Tree creation stopped.")
        self._last_plan_response_text = repaired_text
        return repaired_text

    def _validate_required_geosparql(self, tree: QueryTree, user_query: str) -> None:
        """Require GeoSPARQL for measurable radius/distance tasks when a verified binding exists."""
        radius_request = re.search(
            r"\bwithin\s+\d+(?:\.\d+)?\s*(?:m|met(?:er|re)s?|km|kilomet(?:er|re)s?)\b",
            user_query, re.IGNORECASE,
        )
        distance_request = re.search(
            r"\b(?:how\s+far|distance\s+(?:between|from|to)|distance|nearest|closest)\b",
            user_query, re.IGNORECASE,
        )
        if not (radius_request or distance_request):
            return
        candidates = getattr(self, "_last_planning_source_context", [])
        has_verified_binding = any(
            pointer.get("geosparql_binding", {}).get("geometry_crs")
            and pointer.get("geosparql_binding", {}).get("geometry_count", 0) > 0
            for candidate in candidates
            for pointer in candidate.get("pointers", [])
        )
        if has_verified_binding and not any(
            node.expected_tool == "geosparql" for node in tree.nodes.values()
        ):
            raise ValueError(
                "A distance/radius task has a verified GeoSPARQL binding but no expected_tool=geosparql node."
            )

    def _ensure_required_geosparql(self, tree: QueryTree, user_query: str) -> None:
        """Add the bounded ontology operation deterministically when the source supports it."""
        radius_request = re.search(
            r"\bwithin\s+(\d+(?:\.\d+)?)\s*(m|met(?:er|re)s?|km|kilomet(?:er|re)s?)\b",
            user_query, re.IGNORECASE,
        )
        distance_request = re.search(
            r"\b(?:how\s+far|distance\s+(?:between|from|to)|distance|nearest|closest)\b",
            user_query, re.IGNORECASE,
        )
        if not (radius_request or distance_request):
            return
        osm_anchor = next((node for node in tree.nodes.values()
                           if node.metadata.get("policy") == "required_nearest_category_osm_evidence"), None)
        existing = next((node for node in tree.nodes.values()
                         if node.expected_tool == "geosparql"), None)
        if existing:
            if osm_anchor and self._nearest_category_task(user_query):
                existing.metadata["inputs"] = [osm_anchor.metadata["planner_key"]]
                existing.query += (
                    " Consume every OSM anchor coordinate and candidate name from the declared producer input; "
                    "run the source-bound GeoSPARQL point-distance check for each OSM per-anchor winner. "
                    "Report missing CSV label matches as unjoined evidence, not as proof the OSM feature is absent."
                )
            return
        candidates = getattr(self, "_last_planning_source_context", [])
        binding = next((pointer.get("geosparql_binding")
                        for candidate in candidates for pointer in candidate.get("pointers", [])
                        if pointer.get("geosparql_binding", {}).get("geometry_crs")
                        and pointer.get("geosparql_binding", {}).get("geometry_count", 0) > 0), None)
        if not binding:
            return
        anchor = next((node for node in tree.nodes.values()
                       if node.expected_tool in {"", "table"} and ".csv" in node.target.casefold()
                       and re.search(r"\b(?:anchor|exact(?:-name)?|matching|coordinates?)\b",
                                     node.query, re.IGNORECASE)), None)
        target = anchor.target if anchor else str(binding.get("source_file", ""))
        if not target:
            return
        inputs = ([osm_anchor.metadata["planner_key"]] if osm_anchor
                  else [anchor.metadata["planner_key"]] if anchor and anchor.metadata.get("planner_key") else [])
        operation = (
            "For every named reference entity in the user question, use the verified GeoSPARQL ontology binding "
            "for this source to calculate the requested distance operation. Return the reference and candidate "
            "labels, coordinates, and measured distance in metres. Apply the user-requested direction or radius "
            "exactly; do not add a distance cutoff or infer category membership."
        )
        if distance_request and re.search(r"\b(?:nearest|closest)\b", user_query, re.IGNORECASE):
            operation = (
                "Using the verified GeoSPARQL binding for the exact source and the resolved anchor coordinates "
                "from the declared OSM producer input when available (otherwise the anchor lookup branch), "
                "measure each OSM per-anchor winner label against its anchor and return source label matches, coordinates, "
                "and distances. Do not infer category membership: preserve an "
                "independent OSM/category-verification branch, and do not claim a category match unless the "
                "candidate identity is supported by source evidence."
            )
        elif radius_request:
            operation = (
                f"Use the verified GeoSPARQL ontology binding for this source to find named source features within "
                f"{radius_request.group(1)} {radius_request.group(2)} of the named anchor from the exact-name "
                "coordinate lookup. Return anchor and candidate labels, coordinates, and measured distance in "
                "metres. Do not infer category membership; a separate OSM branch supplies category tags."
            )
        tree.add_node(
            query=operation,
            target=target,
            modality="geo",
            parent_id=tree.root_id,
            expected_tool="geosparql",
            metadata={
                "task_kind": "compute",
                "inputs": inputs,
                "planner_key": "required_geosparql_distance",
                "evidence_goal": "Execute the requested measurable spatial operation on the verified GeoSPARQL graph.",
                "execution_policy": "always",
                "activation_condition": "",
                "possible_outcomes": [
                    "GeoSPARQL returned measured spatial evidence.",
                    "The verified graph lacks matching spatial evidence.",
                ],
                "outcome_routes": [
                    {"route_id": "r1", "outcome": "GeoSPARQL returned measured spatial evidence.",
                     "tool_statuses": ["completed"], "child_ids": []},
                    {"route_id": "r2", "outcome": "The verified graph lacks matching spatial evidence.",
                     "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
                ],
            },
            initially_ready=True,
        )

    @staticmethod
    def _validate_required_osm_amenity(tree: QueryTree, user_query: str) -> None:
        """Require a real OSM evidence operation for named-entity amenity questions."""
        direct_amenity = re.search(
            r"\bwhat\s+(?:is\s+the\s+)?amenit(?:y|ies)\b.*"
            r"(?:\b(?:at|in|of|for)\s+.+|"
            r"\bwithin\s+(?!\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\b).+)",
            user_query, re.IGNORECASE,
        )
        if not direct_amenity:
            return
        nodes = list(tree.nodes.values())
        anchor_nodes = [
            node for node in nodes
            if node.expected_tool == "table"
            and ".csv" in node.target.casefold()
            and "entities.csv" in (node.target + " " + node.query).casefold()
            and re.search(r"\b(?:anchor|exact(?:-name)?|matching|coordinates?)\b", node.query, re.IGNORECASE)
            and not re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
        ]
        has_osm_branch = any(
            node.expected_tool == "table"
            and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
            and ".csv" in node.target.casefold()
            and node.metadata.get("execution_policy") == "conditional"
            and "r1" in node.metadata.get("activation_route_ids", [])
            and any(
                node.parent_id == anchor.node_id
                and node.target.casefold() == anchor.target.casefold()
                and anchor.metadata.get("planner_key") in node.metadata.get("inputs", [])
                for anchor in anchor_nodes
            )
            for node in nodes
        )
        if not has_osm_branch:
            raise ValueError(
                "A direct named-entity amenity question requires a conditional OSM evidence branch that consumes "
                "the successful anchor lookup on the same coordinate source."
            )

    @classmethod
    def _ensure_required_osm_amenity(cls, tree: QueryTree, user_query: str,
                                     fast_mode: bool = False) -> None:
        """Attach the required category lookup to every successfully resolved named anchor."""
        direct_amenity = re.search(
            r"\bwhat\s+(?:is\s+the\s+)?amenit(?:y|ies)\b.*"
            r"(?:\b(?:at|in|of|for)\s+.+|"
            r"\bwithin\s+(?!\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\b).+)",
            user_query, re.IGNORECASE,
        )
        if not direct_amenity:
            return
        nodes = list(tree.nodes.values())
        anchor_nodes = [
            node for node in nodes
            if node.expected_tool == "table"
            and ".csv" in node.target.casefold()
            and "entities.csv" in (node.target + " " + node.query).casefold()
            and node.metadata.get("task_kind") == "retrieve"
            and re.search(r"\b(?:anchor|exact(?:-name)?|matching|coordinates?)\b",
                          node.query, re.IGNORECASE)
            and not re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
        ]
        if not anchor_nodes:
            # Models sometimes emit the required OSM branch but omit a usable
            # CSV coordinate producer, even after a re-plan. Add the missing
            # data operation explicitly so the existing table tool can read
            # the named row and the OSM branch can consume its observed
            # coordinates. This is query routing only; it does not manufacture
            # evidence or an answer.
            anchor_match = re.search(
                r"\b(?:at|in|of|for|within)\s+(.+?)\s*[?.!]*$", user_query.strip(), re.IGNORECASE
            )
            anchor_name = (anchor_match.group(1).strip(" \t\r\n'\"`.,;:!?()[]{}")
                           if anchor_match else "")
            if not anchor_name:
                raise ValueError("Named-entity amenity lookup has no extractable source anchor.")

            # Preserve an explicit geographic scope already selected by the
            # request or represented by the generated plan. This lets MainAgent
            # resolve same-basename regional snapshots without mixing them.
            from ..llm_mode import DATASET_REGION
            region = DATASET_REGION.get().strip()
            region_text = region or " ".join(
                str(getattr(node, "target", "")) + " " + str(getattr(node, "query", ""))
                for node in nodes
            )
            normalized_region = region_text.casefold().replace("-", "_").replace(" ", "_")
            if "illinois" in normalized_region:
                source_target = "llm/illinois_test/entities.csv"
            elif "california" in normalized_region:
                source_target = "llm/california_full/entities.csv"
            else:
                source_target = "entities.csv"

            # A vocabulary-only amenities.csv cannot provide source coordinates.
            # Keep its planner-generated OSM branch visible but pruned, so it
            # cannot be mistaken for a named-entity anchor operation.
            for node in nodes:
                if (node.expected_tool == "table"
                        and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
                        and "entities.csv" not in node.target.casefold()):
                    tree.prune_node(
                        node.node_id,
                        "Named-entity OSM lookup requires the coordinate-bearing entities.csv source.",
                    )

            # Prefer repairing the planner's existing entity lookup. A bare
            # `entities.csv` target can resolve to multiple regional copies;
            # bind it to the request scope instead of adding a duplicate lookup
            # that would leave a misleading failed branch in the visible tree.
            existing_anchor = next((node for node in nodes
                                    if node.expected_tool == "table"
                                    and "entities.csv" in node.target.casefold()
                                    and not re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
                                    and anchor_name.casefold() in node.query.casefold()), None)
            if existing_anchor is not None:
                existing_target = existing_anchor.target
                existing_anchor.target = source_target
                existing_anchor.query = (
                    existing_anchor.query.rstrip()
                    + " Return the exact-name source coordinates from Name, Lat, and Long; preserve every match."
                )
                existing_anchor.metadata["task_kind"] = "retrieve"
                if not existing_anchor.metadata.get("planner_key"):
                    existing_anchor.metadata["planner_key"] = "required_named_entity_anchor"
                for node in nodes:
                    if (node.parent_id == existing_anchor.node_id
                            and node.target.casefold() == existing_target.casefold()
                            and re.search(r"\b(?:OSM|OpenStreetMap|coordinate|coordinates|anchor)\b",
                                          node.query, re.IGNORECASE)):
                        node.target = source_target
                anchor_nodes = [existing_anchor]

            if not anchor_nodes:
                anchor_key = "required_named_entity_anchor"
                existing_keys = {node.metadata.get("planner_key") for node in nodes}
                suffix = 2
                while anchor_key in existing_keys:
                    anchor_key = f"required_named_entity_anchor_{suffix}"
                    suffix += 1
                anchor_id = tree.add_node(
                    query=(f"Retrieve every exact-name row for {anchor_name!r} from the coordinate-bearing "
                           "entities CSV and return the observed Name, Lat, and Long values. Preserve all matches; "
                           "do not infer or fabricate coordinates."),
                    target=source_target,
                    modality="text",
                    parent_id=tree.root_id,
                    expected_tool="table",
                    metadata={
                        "task_kind": "retrieve",
                        "inputs": [],
                        "planner_key": anchor_key,
                        "policy": "required_named_entity_anchor",
                        "evidence_goal": "Retrieve source-backed coordinates for the named entity.",
                        "execution_policy": "always",
                        "possible_outcomes": [
                            "One or more exact-name source rows with usable coordinates were returned.",
                            "No exact-name source row or no usable coordinates were returned.",
                        ],
                        "outcome_routes": [
                            {"route_id": "r1", "outcome": "One or more exact-name source rows with usable coordinates were returned.",
                             "tool_statuses": ["completed"], "child_ids": []},
                            {"route_id": "r2", "outcome": "No exact-name source row or no usable coordinates were returned.",
                             "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
                        ],
                    },
                )
                anchor_nodes = [tree.nodes[anchor_id]]
        anchor = next((node for node in anchor_nodes
                       if not node.metadata.get("inputs") and node.metadata.get("planner_key")),
                      next((node for node in anchor_nodes if node.metadata.get("planner_key")), None))
        if anchor is None:
            raise ValueError("Named-entity amenity lookup has no keyed coordinate producer.")
        anchor_key = anchor.metadata["planner_key"]
        for node in nodes:
            if (node.expected_tool == "table"
                    and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
                    and node.target.casefold() == anchor.target.casefold()
                    and node.parent_id == anchor.node_id
                    and node.metadata.get("execution_policy") == "conditional"
                    and "r1" in node.metadata.get("activation_route_ids", [])
                    and anchor_key in node.metadata.get("inputs", [])):
                return

        max_nodes = _fast_query_node_limit()
        if fast_mode and len(tree.nodes) >= max_nodes:
            raise ValueError("Required named-entity OSM lookup exceeds the configured Query Tree node limit.")
        key = "required_named_entity_osm_amenity"
        existing_keys = {node.metadata.get("planner_key") for node in nodes}
        suffix = 2
        while key in existing_keys:
            key = f"required_named_entity_osm_amenity_{suffix}"
            suffix += 1
        anchor_routes = anchor.metadata.setdefault("outcome_routes", [])
        anchor_success_route = next(
            (route for route in anchor_routes if route.get("route_id") == "r1"), None
        )
        if anchor_success_route is None:
            anchor_success_route = {
                "route_id": "r1",
                "outcome": "Exact-name source coordinates were retrieved successfully.",
                "tool_statuses": ["completed"],
                "child_ids": [],
            }
            anchor_routes.append(anchor_success_route)
        anchor_success_route.setdefault("child_ids", [])
        node_id = tree.add_node(
            query=(
                "Resolve the named entity against all exact-name OpenStreetMap (OSM) objects in the configured "
                "region. Use the exact-name source anchor rows from " + anchor_key + " and return every matching "
                "OSM object, its complete tags, coordinates, and measured distance to each source coordinate. "
                "Do not apply a fixed distance cutoff. Report an amenity only when an active or explicitly disused "
                "amenity tag is present; preserve missing or conflicting matches as unresolved."
            ),
            target=anchor.target,
            modality="text",
            parent_id=anchor.node_id,
            expected_tool="table",
            metadata={
                "task_kind": "retrieve",
                "inputs": [anchor_key],
                "planner_key": key,
                "policy": "required_named_entity_osm_amenity",
                "evidence_goal": "Verify the named entity's amenity from exact-name OSM objects and their observed tags.",
                "execution_policy": "conditional",
                "activation_condition": "The exact-name CSV anchor rows and coordinates were retrieved successfully.",
                "activation_route_ids": ["r1"],
                "possible_outcomes": [
                    "An exact-name OSM object with an observed amenity tag was retrieved.",
                    "No matching OSM object or no usable amenity tag was found.",
                ],
                "outcome_routes": [
                    {"route_id": "r1", "outcome": "An exact-name OSM object with an observed amenity tag was retrieved.",
                     "tool_statuses": ["completed"], "child_ids": []},
                    {"route_id": "r2", "outcome": "No matching OSM object or no usable amenity tag was found.",
                     "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
                ],
            },
            initially_ready=False,
        )
        anchor_success_route["child_ids"].append(node_id)

    @staticmethod
    def _nearest_category_task(user_query: str) -> bool:
        from ..tools.osm_category_evidence import _category_terms
        if re.search(r"\bwithin\s+\d+(?:\.\d+)?\s*(?:m|meters?|metres?|km|kilometers?|kilometres?)\b",
                     user_query, re.IGNORECASE) and not re.search(
                         r"\b(?:nearest|closest)\b", user_query, re.IGNORECASE):
            return False
        has_spatial_relation = re.search(
            r"\b(?:nearest|closest|near|nearby|around|adjacent|beside|next\s+to|right\s+by|"
            r"neighbou?r(?:s|hood)?|north\s+of|south\s+of|east\s+of|west\s+of)\b",
            user_query, re.IGNORECASE,
        )
        return bool(_category_terms(user_query)) and bool(has_spatial_relation)

    @classmethod
    def _ensure_nearest_category_anchor_fallback(cls, tree: QueryTree, user_query: str,
                                                  fast_mode: bool) -> None:
        """Attach one generic OSM recovery branch to an unresolved named-anchor route."""
        if not cls._nearest_category_task(user_query):
            return
        if re.search(
            r"\b(?:where\s+.+?\s+(?:meets|intersects)\s+.+|"
            r"(?:intersection|junction|corner)\s+of\s+.+?(?:\band\b|&)\s*.+)",
            user_query, re.IGNORECASE,
        ):
            # Composite intersections must go through the road-topology resolver;
            # exact-name geocoding of the combined phrase cannot establish the anchor.
            return
        nodes = list(tree.nodes.values())
        # This OSM recovery path is specifically for CSV entity tables (for
        # example MapQA). GeoJSON point questions have their own GeoTool path;
        # requiring a CSV anchor here rejects an otherwise valid GeoJSON plan.
        if not any(".csv" in node.target.casefold() for node in nodes):
            return
        from ..tools.osm_category_evidence import _category_terms
        requested_labels = {label.casefold() for label, _ in _category_terms(user_query)}
        if any(
            node.expected_tool in {"", "table"}
            and node.metadata.get("task_kind") in {"compute", "retrieve"}
            and ".csv" in node.target.casefold()
            and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
            and ("category" in node.query.casefold() or "amenity" in node.query.casefold())
            and (not requested_labels or any(label in node.query.casefold() for label in requested_labels))
            for node in nodes
        ):
            # The existing OSM category branch runs through TableTool, which
            # first binds exact CSV anchors and uses unique OSM geocoding only
            # when the CSV has no coordinates. Do not add a duplicate branch.
            return
        anchor_lookups = [
            node for node in nodes
            if node.expected_tool in {"", "table"}
            and ".csv" in node.target.casefold()
            and re.search(r"\b(?:anchor|exact|matching|coordinates?)\b", node.query, re.IGNORECASE)
            and not re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
            and any(route.get("route_id") == "r2"
                    for route in node.metadata.get("outcome_routes", []))
        ]
        anchor_ids = {node.node_id for node in anchor_lookups}
        # Recovery must be activated by the unresolved anchor lookup itself.
        # Attaching it to a later distance node makes it unreachable when that
        # lookup is unresolved (the exact case this branch is meant to recover).
        for node in nodes:
            if (node.metadata.get("task_kind") in {"compute", "retrieve"}
                    and node.metadata.get("execution_policy") == "conditional"
                    and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
                    and re.search(r"\b(?:anchor|geocod|resolve)\b", node.query, re.IGNORECASE)
                    and node.parent_id not in anchor_ids):
                tree.prune_node(node.node_id,
                                "Reattached OSM anchor recovery to the unresolved exact-anchor lookup route.")
        has_fallback = any(
            node.expected_tool in {"", "table"}
            and node.metadata.get("task_kind") in {"compute", "retrieve"}
            and node.metadata.get("execution_policy") == "conditional"
            and "r2" in node.metadata.get("activation_route_ids", [])
            and ".csv" in node.target.casefold()
            and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
            and re.search(r"\b(?:anchor|geocod|resolve)\b", node.query, re.IGNORECASE)
            and any(
                node.parent_id == anchor.node_id
                and node.target.casefold() == anchor.target.casefold()
                and anchor.metadata.get("planner_key") in node.metadata.get("inputs", [])
                for anchor in nodes
            )
            for node in nodes
        )
        if has_fallback:
            return

        parent = next((node for node in anchor_lookups
                       if any(route.get("route_id") == "r2"
                              for route in node.metadata.get("outcome_routes", []))), None)
        if parent is None:
            raise ValueError("Nearest-category query has no CSV anchor node with an unresolved route to recover.")

        max_nodes = _fast_query_node_limit() - 1
        if fast_mode and len(tree.nodes) - 1 >= max_nodes:
            raise ValueError("Nearest-category OSM recovery branch would exceed the configured Query Tree node limit.")
        max_depth = min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5")))
        if parent.depth + 1 > max_depth:
            raise ValueError("Nearest-category OSM recovery branch would exceed the configured Query Tree depth limit.")
        planner_key = "osm_anchor_recovery"
        existing_keys = {node.metadata.get("planner_key") for node in nodes}
        suffix = 2
        while planner_key in existing_keys:
            planner_key = f"osm_anchor_recovery_{suffix}"
            suffix += 1
        query = (
            f"When the exact CSV anchor is unresolved, resolve the named anchor through OpenStreetMap (OSM) "
            f"using all exact-name geocoding coordinate matches, then retrieve and rank features matching the requested "
            f"category token(s) {', '.join(sorted(requested_labels)) or 'from the user question'} and direction "
            f"from the configured regional OSM source. For a local OSM "
            "snapshot, search the full snapshot without adding a distance cutoff. Return the anchor binding, "
            "OSM object ID/name/tags, feature coordinates, measured distance, and per-anchor results. If multiple "
            "exact-name coordinates match, keep them separate and provide one answer only when all per-anchor "
            "winners agree; otherwise report their distribution. Preserve no-match or incomplete lookup as "
            "unresolved; never guess coordinates."
        )
        fallback_id = tree.add_node(
            query=query,
            target=parent.target,
            modality="text",
            parent_id=parent.node_id,
            expected_tool="table",
            metadata={
                "task_kind": "compute",
                "inputs": [parent.metadata["planner_key"]],
                "planner_key": planner_key,
                "evidence_goal": "Resolve a missing named anchor through OSM and rank tagged category features.",
                "execution_policy": "conditional",
                "activation_condition": "The CSV anchor classification is unresolved, so OSM geocoding is required before spatial ranking.",
                "activation_route_ids": ["r2"],
                "possible_outcomes": [
                    "Exact-name OSM anchor coordinate matches and per-anchor nearest-category results were measured.",
                    "OSM could not uniquely resolve the anchor or category results.",
                ],
                "outcome_routes": [
                    {"route_id": "r1", "outcome": "Exact-name OSM anchor coordinate matches and per-anchor nearest-category results were measured.",
                     "tool_statuses": ["completed"], "child_ids": []},
                    {"route_id": "r2", "outcome": "OSM could not uniquely resolve the anchor or category results.",
                     "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
                ],
            },
            initially_ready=False,
        )
        fallback = tree.get_node(fallback_id)
        parent_routes = parent.metadata.get("outcome_routes", [])
        unresolved_route = next((route for route in parent_routes if route.get("route_id") == "r2"), None)
        if unresolved_route is None:
            raise ValueError("Anchor classification node has no unresolved r2 route for OSM recovery.")
        unresolved_route.setdefault("child_ids", []).append(fallback_id)

        # Make an existing unresolved synthesis consume the OSM recovery result
        # so it can replace an early 'anchor absent' conclusion with measured
        # map evidence when the fallback succeeds.
        for child_id in parent.children_ids:
            child = tree.get_node(child_id)
            if (child.node_id != fallback_id
                    and child.metadata.get("task_kind") == "synthesize"
                    and child.metadata.get("execution_policy") == "conditional"
                    and "r2" in child.metadata.get("activation_route_ids", [])):
                inputs = child.metadata.setdefault("inputs", [])
                if planner_key not in inputs:
                    inputs.append(planner_key)
                child.query += (
                    f" Use evidence from {planner_key}: use every exact-name OSM anchor coordinate and report a "
                    "single measured answer only if all per-anchor winners agree; otherwise report the measured "
                    "winner distribution and disclose the OSM anchor binding. If OSM "
                    "returns no-match, ambiguity, or incomplete evidence, state that the result remains unresolved."
                )

    @classmethod
    def _ensure_nearest_category_osm_evidence(cls, tree: QueryTree, user_query: str,
                                               fast_mode: bool) -> None:
        """Ensure category-nearby questions execute a direct, source-grounded OSM search.

        Planner-authored trees sometimes retrieve the vocabulary file and rank ordinary
        entity rows without ever querying tagged map features. Keep the operation generic:
        the category labels, anchor, and spatial relation all come from the user query.
        """
        if not cls._nearest_category_task(user_query):
            return
        from ..tools.osm_category_evidence import _category_terms
        labels = [label for label, _ in _category_terms(user_query)]
        if not labels:
            return
        nodes = list(tree.nodes.values())
        # Keep the MapQA CSV-to-OSM policy scoped to CSV-backed queries. A
        # GeoJSON plan must execute its declared GeoTool operations directly.
        if not any(".csv" in node.target.casefold() for node in nodes):
            return

        # A planner can expand repeated-name anchors into an all-entities
        # Cartesian candidate table. That is both redundant for category-nearby
        # questions (the OSM feature index can rank the tagged category itself)
        # and unsafe to pass through synthesis as model context. Keep the
        # anchor lookup and its genuine conditional route, but prune only the
        # oversized entity-pair branch and its dependants.
        oversized_candidate_nodes = [
            node for node in nodes
            # A GeoSPARQL distance branch is itself the requested spatial
            # computation, not the redundant CSV entity-pair expansion this
            # safeguard replaces.
            if node.expected_tool != "geosparql"
            and node.metadata.get("planner_key") != "required_geosparql_distance"
            and node.metadata.get("task_kind") in {"compute", "retrieve"}
            and ".csv" in node.target.casefold()
            and re.search(r"\bper\s+anchor\b|\bfor\s+(?:each|every)\b.{0,100}\banchor\b",
                          node.query, re.IGNORECASE)
            and re.search(r"\b(?:nearest|closest|rank|distance)\b", node.query, re.IGNORECASE)
            and re.search(r"\b(?:candidate|entity|entities|row|rows|record|records)\b",
                          node.query, re.IGNORECASE)
        ]
        pruned_planner_keys = set()
        for node in oversized_candidate_nodes:
            if node.metadata.get("planner_key"):
                pruned_planner_keys.add(node.metadata["planner_key"])
            tree.prune_node(
                node.node_id,
                "Replaced an entity-pair expansion with direct ranking of tagged OSM category features per anchor.",
            )
        redundant_anchor_identity_nodes = [
            node for node in nodes
            if node.metadata.get("policy") != "required_nearest_category_osm_evidence"
            and node.expected_tool != "geosparql"
            and node.metadata.get("planner_key") != "required_geosparql_distance"
            and node.metadata.get("task_kind") in {"compute", "retrieve", "verify"}
            and re.search(r"\bOSM\b|OpenStreetMap", node.query, re.IGNORECASE)
            and re.search(r"\b(?:anchor|identity|geocod|exact.name)\b", node.query, re.IGNORECASE)
            and re.search(r"\b(?:judge|resolve|match|candidate)\b", node.query, re.IGNORECASE)
        ]
        for node in redundant_anchor_identity_nodes:
            if node.metadata.get("planner_key"):
                pruned_planner_keys.add(node.metadata["planner_key"])
            tree.prune_node(
                node.node_id,
                "The direct source-coordinate OSM category operation handles anchor recovery without a separate model identity judgment.",
            )
        # Planner synthesis nodes may be siblings of the pruned producer, so
        # recursive tree pruning alone does not reach them. Prune every
        # dependent synthesis consumer to avoid leaving an impossible pending
        # node or sending missing evidence to the model.
        changed = True
        while changed:
            changed = False
            for node in list(tree.nodes.values()):
                if (node.status.value == "pruned"
                        or node.metadata.get("task_kind") != "synthesize"
                        or not pruned_planner_keys.intersection(node.metadata.get("inputs", []))):
                    continue
                if node.metadata.get("planner_key"):
                    pruned_planner_keys.add(node.metadata["planner_key"])
                tree.prune_node(
                    node.node_id,
                    "Depends on an entity-pair or model-judged anchor branch replaced by direct OSM category evidence.",
                )
                changed = True
        nodes = list(tree.nodes.values())
        existing_osm = next((node for node in nodes
                             if node.metadata.get("policy") == "required_nearest_category_osm_evidence"), None)
        if existing_osm:
            osm_key = existing_osm.metadata.get("planner_key", "")
            for node in nodes:
                text = node.query.casefold()
                if (node.metadata.get("task_kind") != "synthesize"
                        or not re.search(r"\b(?:no|not found|absent|unavailable)\b", text)
                        or not re.search(r"\b(?:anchor|intersection|coordinate)\b", text)):
                    continue
                inputs = node.metadata.setdefault("inputs", [])
                if osm_key and osm_key not in inputs:
                    inputs.append(osm_key)
                node.query = (
                    "Assess the declared CSV lookup and OSM producer evidence together. A zero-row exact-name "
                    "match in the CSV entity/POI table means only that this table has no matching row; it does not "
                    "prove the road intersection is absent. Preserve every OSM anchor candidate and state whether "
                    "the location remains ambiguous. Do not claim no intersection exists without direct map evidence."
                )
            return

        # Reuse the planner's exact entity source target so MainAgent can bind the
        # operation to the same persisted CSV pointers as the other tree branches.
        anchor_node = next((node for node in nodes
                            if node.expected_tool in {"", "table"}
                            and ".csv" in node.target.casefold()
                            and re.search(r"\b(?:anchor|exact|matching|coordinates?)\b",
                                          node.query, re.IGNORECASE)), None)
        target = anchor_node.target if anchor_node else next((
            node.target for node in nodes
            if node.expected_tool in {"", "table"} and ".csv" in node.target.casefold()
        ), "")
        if not target:
            raise ValueError("Nearest-category OSM evidence requires a grounded CSV coordinate source.")
        max_nodes = _fast_query_node_limit()
        if fast_mode and len(tree.nodes) >= max_nodes:
            raise ValueError("Nearest-category OSM evidence would exceed the configured Query Tree node limit.")
        max_depth = min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5")))
        if max_depth < 1:
            raise ValueError("Nearest-category OSM evidence would exceed the configured Query Tree depth limit.")
        key = "osm_category_evidence_policy"
        existing_keys = {node.metadata.get("planner_key") for node in nodes}
        suffix = 2
        while key in existing_keys:
            key = f"osm_category_evidence_{suffix}"
            suffix += 1
        # Attach the direct category lookup below the successful anchor
        # classification when the tree provides one. This preserves a real
        # nested evidence path and makes the category search wait for anchor
        # retrieval, instead of running it as an unrelated root sibling.
        anchor_parent = next((node for node in nodes
                              if node.metadata.get("task_kind") in {"compute", "retrieve"}
                              and node.status.value != "pruned"
                              and node.metadata.get("inputs")
                              and any(key in node.metadata.get("inputs", [])
                                      for key in {item.metadata.get("planner_key")
                                                  for item in nodes
                                                  if item.target.casefold() == target.casefold()
                                                  and item.metadata.get("planner_key")})
                              and re.search(r"\b(?:anchor|coordinate|unique|ambiguous)\b",
                                            node.query, re.IGNORECASE)
                              and re.search(r"\b(?:unique|ambiguous|unresolved|classif\w*)\b",
                                            node.query, re.IGNORECASE)
                              and (node.metadata.get("execution_policy", "always") != "conditional"
                                   or "r1" in node.metadata.get("activation_route_ids", []))
                              and any(route.get("route_id") == "r1"
                                      for route in node.metadata.get("outcome_routes", []))), None)
        parent_id = anchor_parent.node_id if anchor_parent else tree.root_id
        execution_policy = "conditional" if anchor_parent else "always"
        activation_route_ids = ["r1"] if anchor_parent else []
        activation_condition = ("The source anchor coordinates were retrieved and classified successfully."
                                if anchor_parent else "")
        tree.add_node(
            query=(
                f"Search the configured OpenStreetMap (OSM) source for features tagged as the requested "
                f"category token(s) {', '.join(labels)}. Resolve the named anchor and apply the spatial "
                "relation and any explicit direction or distance stated in the original request. For a "
                "nearest/closest/near/neighbor request without a numeric radius, do not invent a cutoff. "
                "Return per-anchor winners, OSM object IDs, names, matching tags, coordinates, and measured "
                "distances; preserve ambiguity and incomplete source results."
            ),
            target=target,
            modality="geo",
            parent_id=parent_id,
            expected_tool="table",
            metadata={
                "task_kind": "compute",
                "planner_key": key,
                "policy": "required_nearest_category_osm_evidence",
                "evidence_goal": "Measure the requested category relationship using tagged OSM features.",
                "execution_policy": execution_policy,
                "activation_condition": activation_condition,
                "activation_route_ids": activation_route_ids,
                "possible_outcomes": [
                    "OSM category features were measured against the resolved anchor.",
                    "The anchor or OSM category evidence is missing or incomplete.",
                ],
                "outcome_routes": [
                    {"route_id": "r1", "outcome": "OSM category features were measured against the resolved anchor.",
                     "tool_statuses": ["completed"], "child_ids": []},
                    {"route_id": "r2", "outcome": "The anchor or OSM category evidence is missing or incomplete.",
                     "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
                ],
            },
            initially_ready=parent_id == tree.root_id,
        )
        if anchor_parent:
            route = next(route for route in anchor_parent.metadata["outcome_routes"]
                         if route.get("route_id") == "r1")
            route.setdefault("child_ids", []).append(tree.nodes[tree.node_queue[-1]].node_id)

        # A CSV POI-table miss does not establish that a road intersection is
        # absent. Make any no-anchor synthesis wait for the map evidence and
        # describe the scope of the CSV result accurately.
        osm_key = key
        for node in list(tree.nodes.values()):
            text = node.query.casefold()
            if (node.metadata.get("task_kind") != "synthesize"
                    or not re.search(r"\b(?:no|not found|absent|unavailable)\b", text)
                    or not re.search(r"\b(?:anchor|intersection|coordinate)\b", text)):
                continue
            inputs = node.metadata.setdefault("inputs", [])
            if osm_key not in inputs:
                inputs.append(osm_key)
            node.query = (
                "Assess the declared CSV lookup and OSM producer evidence together. A zero-row exact-name "
                "match in the CSV entity/POI table means only that this table has no matching row; it does not "
                "prove the road intersection is absent. Preserve every OSM anchor candidate and state whether "
                "the location remains ambiguous. Do not claim no intersection exists without direct map evidence."
            )

    @classmethod
    def _validate_nearest_category_anchor_fallback(cls, tree: QueryTree, user_query: str) -> None:
        """Verify the tree includes an OSM category operation for nearest-category requests."""
        if not cls._nearest_category_task(user_query):
            return
        nodes = list(tree.nodes.values())
        if not any(".csv" in node.target.casefold() for node in nodes):
            return
        has_fallback = any(
            node.expected_tool in {"", "table"}
            and node.metadata.get("task_kind") in {"compute", "retrieve"}
            and ".csv" in node.target.casefold()
            and re.search(r"\b(?:OSM|OpenStreetMap)\b", node.query, re.IGNORECASE)
            and ("category" in node.query.casefold() or "amenity" in node.query.casefold())
            and any(label.casefold() in node.query.casefold()
                    for label, _ in __import__(
                        "smart_city_agentic_tree_rag.tools.osm_category_evidence",
                        fromlist=["_category_terms"])._category_terms(user_query))
            for node in nodes
        )
        if not has_fallback:
            raise ValueError("Nearest-category query has no executable OSM category evidence node.")

    def _retrieve_planning_sources(self, user_query: str) -> list[dict]:
        """Ground planning in real candidates from the persisted Description Tree."""
        if self.description_tree is None or self.embedding_service is None:
            raise RuntimeError(
                "Planning requires the configured Description Tree and embedding service; "
                "source-free planning is prohibited."
            )
        top_k = int(os.getenv(
            "CITY_PLANNER_SOURCE_CANDIDATES",
            os.getenv("CITY_FAST_PLANNER_SOURCE_CANDIDATES", "8"),
        ))
        if not 2 <= top_k <= 20:
            raise ValueError("CITY_PLANNER_SOURCE_CANDIDATES must be between 2 and 20.")
        from ..llm_mode import QUERY_MODE
        if QUERY_MODE.get() == "fast":
            top_k = min(top_k, 8)
        # Text is the shared description representation. Add the corresponding
        # persisted representation when the request explicitly needs it.
        retrieval_modalities = ["text"]
        if self.description_tree.index_registry.stats.get("hnsw_sizes", {}).get("geo", 0):
            retrieval_modalities.append("geo")
        if self._requires_visual_evidence(user_query):
            retrieval_modalities.append("image")
        candidates_by_id: dict[str, dict] = {}
        measured_geo_profiles: dict[str, dict] = {}
        measured_geo_layers: dict[str, dict] = {}
        measured_table_profiles: dict[str, dict] = {}
        from ..llm_mode import DATASET_REGION
        from .source_scope import nodes_in_region
        region_nodes = nodes_in_region(
            self.description_tree.store.get_all_nodes(), DATASET_REGION.get()
        )
        declared_match = re.search(
            r"Data-source constraints:\s*use these declared source files as the evidence for this question:\s*(.*?)\.\s*Do not substitute",
            user_query,
            re.IGNORECASE | re.DOTALL,
        )
        if declared_match:
            declared_sources = {
                Path(item.strip()).name
                for item in declared_match.group(1).split(",")
                if item.strip()
            }
            if not declared_sources:
                raise ValueError("The declared source constraint did not contain any file names.")
            if not region_nodes:
                raise LookupError(
                    f"No Description Tree sources are configured in geographic scope {DATASET_REGION.get()!r}."
                )
            region_nodes = [
                node for node in region_nodes
                if any(
                    Path(str(pointer.get("path", ""))).name in declared_sources
                    for pointer in (node.pointers or [])
                )
            ]
            missing_sources = declared_sources - {
                Path(str(pointer.get("path", ""))).name
                for node in region_nodes
                for pointer in (node.pointers or [])
            }
            if missing_sources:
                raise LookupError(
                    "Declared source file(s) are not present in the selected geographic scope: "
                    + ", ".join(sorted(missing_sources))
                )
        if region_nodes:
            retrieval_modalities = ["text"]
            # A city can contain thousands of POI Description Tree nodes. The
            # Planner needs a compact inventory of source pointers, not every
            # POI record as prompt context. Keep the most query-relevant node
            # for each distinct source/pointer binding.
            query_tokens = set(re.findall(r"[a-z0-9]+", user_query.casefold()))
            representatives = {}
            for node in region_nodes:
                signature = tuple(sorted(
                    (str(pointer.get("path", "")), str(pointer.get("type", "")),
                     str(pointer.get("column", "")))
                    for pointer in (node.pointers or [])
                )) or (str(node.source_file or ""),)
                description_tokens = set(re.findall(r"[a-z0-9]+", str(node.description).casefold()))
                relevance = len(query_tokens & description_tokens)
                previous = representatives.get(signature)
                if previous is None or relevance > previous[0]:
                    representatives[signature] = (relevance, node)
            # Keep every distinct source binding in the configured region. A
            # small fixed top-k silently hid required layers (for example,
            # hawker-centre anchors or bus stops) from planner context.
            region_nodes = [node for _, node in sorted(
                representatives.values(), key=lambda item: (-item[0], item[1].node_id)
            )]
        for retrieval_modality in retrieval_modalities:
            retrieval_query = user_query
            if retrieval_modality == "geo":
                retrieval_query += " physical object location point features with coordinates and stable entity identifiers"
            if region_nodes:
                # Region membership remains a hard source boundary, while
                # repeated per-record nodes are collapsed to file-level inputs.
                retrieved = [(node, 0.0) for node in region_nodes]
            else:
                vector = (
                    self.embedding_service.encode_clip_text(retrieval_query)
                    if retrieval_modality == "image"
                    else self.embedding_service.encode_one(retrieval_query)
                )
                retrieved = self.description_tree.flat_search(
                    query=retrieval_query,
                    query_embedding=vector,
                    modality=retrieval_modality,
                    top_k=top_k,
                )
            if not retrieved:
                raise LookupError(
                    f"Planner source grounding found no Description Tree candidates "
                    f"for required modality {retrieval_modality!r}."
                )
            for node, score in retrieved:
                candidate = candidates_by_id.setdefault(node.node_id, {
                    "node_id": node.node_id,
                    "description": node.description,
                    "score": float(score),
                    "retrieval_modalities": [],
                    "node_modality": node.modality,
                    "representation_modalities": sorted((node.representation_refs or {}).keys()),
                    "pointers": [],
                })
                candidate["score"] = max(candidate["score"], float(score))
                source_ontology = (node.metadata or {}).get("source_ontology")
                if source_ontology is not None:
                    if source_ontology.get("status") not in {"proposed_schema_alignment", "proposed_domain_ontology"}:
                        raise ValueError("Description Tree ontology has an unknown assertion status.")
                    candidate["source_ontology"] = {key: value for key, value in source_ontology.items()
                                                     if key != "rdf_trig"}
                if retrieval_modality not in candidate["retrieval_modalities"]:
                    candidate["retrieval_modalities"].append(retrieval_modality)
                for pointer in node.pointers:
                    path = str(pointer.get("path", ""))
                    if not path:
                        raise ValueError(f"Description Tree candidate {node.node_id} has a pointer without a path.")
                    item = {"file": Path(path).name, "type": str(pointer.get("type", ""))}
                    if pointer.get("type") == "geosparql":
                        if os.getenv("CITY_GEOSPARQL_ENABLED", "0") != "1":
                            requires_geosparql = bool(re.search(
                                r"\bwithin\s+\d+(?:\.\d+)?\s*(?:m|met(?:er|re)s?|km|kilomet(?:er|re)s?)\b|"
                                r"\b(?:how\s+far|distance\s+(?:between|from|to)|distance|nearest|closest)\b",
                                user_query, re.IGNORECASE,
                            ))
                            if requires_geosparql:
                                raise RuntimeError(
                                    "This radius/distance query requires its declared GeoSPARQL ontology binding, "
                                    "but CITY_GEOSPARQL_ENABLED is not enabled."
                                )
                            # A persisted ontology pointer is optional context for
                            # non-spatial questions. Do not fail the whole query or
                            # advertise an unavailable tool; keep any CSV pointer
                            # for ordinary table retrieval.
                            logger.info(
                                "Omitting unavailable GeoSPARQL pointer for non-spatial query source %s",
                                path,
                            )
                            continue
                        from ..tools.geosparql_tool import GeoSPARQLTool
                        item["geosparql_binding"] = GeoSPARQLTool(
                            os.environ["CITY_GEOSPARQL_ENDPOINT"]).binding([pointer])
                    if Path(path).suffix.casefold() == ".geojson":
                        # Description summaries need not enumerate every attribute.
                        # Bind planning to the actual expanded source schema, so it
                        # does not invent a join to obtain a category already present.
                        if path not in measured_geo_profiles:
                            from ..tools.spatial_contract import SpatialContractExecutor
                            measured = SpatialContractExecutor._load([{"path": path}])
                            measured_geo_layers[path] = next(iter(measured.values()))
                            measured_geo_profiles[path] = measured_geo_layers[path]["profile"]
                        item["observed_profile"] = measured_geo_profiles[path]
                        label_matches = self._observed_query_label_matches(
                            user_query, measured_geo_layers[path])
                        if label_matches["matched_record_count"]:
                            item["observed_query_label_matches"] = label_matches
                    elif Path(path).suffix.casefold() in {".csv", ".tsv"}:
                        if path not in measured_table_profiles:
                            from ..tools.text2sql import Text2SQLExecutor
                            measured_table_profiles[path] = Text2SQLExecutor._profile(Path(path))
                        item["observed_profile"] = measured_table_profiles[path]
                    for key in ("geometry_type", "geometry_types", "column", "count_column"):
                        if key in pointer:
                            item[key] = pointer[key]
                    if item not in candidate["pointers"]:
                        candidate["pointers"].append(item)
        candidates = [candidate for candidate in candidates_by_id.values() if candidate["pointers"]]
        if not candidates:
            raise LookupError(
                "Description Tree retrieval found candidates, but none has a pointer to a tool enabled for this query."
            )
        for candidate in candidates:
            candidate["score"] = round(candidate["score"], 6)
        candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
        return candidates

    @staticmethod
    def _observed_query_label_matches(user_query: str, layer: dict) -> list[dict]:
        """Expose source-grounded place-name matches to the planner.

        Description Tree retrieval can rank a semantically adjacent file above
        the file that actually contains a requested place. This bounded hint is
        computed from the already-loaded source records and only reports exact
        token phrases observed in name/title/address-like fields; execution and
        distances remain the responsibility of the normal deterministic tools.
        """
        tokens = re.findall(r"[a-z0-9]+", user_query.casefold())
        phrases = []
        stop_words = {"a", "an", "and", "or", "the", "to", "of", "in", "on", "at",
                      "from", "for", "with", "by", "after", "before", "near", "around",
                      "which", "what", "where", "when", "who", "is", "are", "was", "were",
                      "my", "our", "their", "this", "that", "these", "those"}
        generic_place_words = {"hawker", "centre", "center", "bus", "stop", "mrt", "station",
                               "exit", "park", "point", "map", "mapped", "location", "attraction",
                               "bridge", "nearest", "closest", "distance", "straight", "line",
                               "route", "walking", "food", "site", "place"}
        max_words = min(8, len(tokens))
        for width in range(max_words, 1, -1):
            for start in range(len(tokens) - width + 1):
                phrase_tokens = tokens[start:start + width]
                if phrase_tokens[0] in stop_words or phrase_tokens[-1] in stop_words:
                    continue
                if not any(token not in stop_words | generic_place_words for token in phrase_tokens):
                    continue
                phrases.append((" ".join(phrase_tokens), width))
        label_field = re.compile(r"(?:name|title|alias|building|address|street|location|site|place)", re.I)
        matches = []
        best_width = 0
        for record in layer.get("records", []):
            properties = record.get("properties") or {}
            geometry = record.get("geometry") or {}
            for field, raw in properties.items():
                if not label_field.search(str(field)) or raw is None:
                    continue
                value = " ".join(re.findall(r"[a-z0-9]+", str(raw).casefold()))
                if len(value) < 5:
                    continue
                for phrase, width in phrases:
                    if width < best_width:
                        break
                    if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", value):
                        if width > best_width:
                            matches = []
                            best_width = width
                        coordinates = geometry.get("coordinates")
                        point = (coordinates[:2] if geometry.get("type") == "Point"
                                 and isinstance(coordinates, list) else None)
                        matches.append({
                            "record_id": record.get("index"),
                            "field": str(field),
                            "observed_value": str(raw),
                            "matched_query_phrase": phrase,
                            "matched_word_count": width,
                            "geometry_type": geometry.get("type"),
                            "coordinates_lon_lat": point,
                        })
                        break
        # Keep this as compact, measured planning context; all matches remain
        # available to execution from the complete source layer.
        unique_records = sorted({item["record_id"] for item in matches})
        return {
            "matched_record_count": len(unique_records),
            "matched_record_ids": unique_records,
            "examples": matches[:5],
            "examples_truncated": len(matches) > 5,
        }

    @staticmethod
    def _requires_visual_evidence(user_query: str) -> bool:
        query = user_query.casefold()
        return any(marker in query for marker in (
            "image", "photo", "photograph", "picture", "visual", "appearance",
            "what does it look like", "图片", "照片", "图像", "视觉", "外观", "看图",
        ))

    @staticmethod
    def _fast_plan_json_schema() -> dict:
        branch_limit = _fast_query_branch_limit()
        node_limit = max(1, _fast_query_node_limit() - 1)
        properties = dict(Planner._nested_fast_fields_schema()["properties"]["nodes"]["items"]["properties"])
        properties.pop("children")
        properties["node_key"] = {"type": "string", "pattern": r"^n[1-9][0-9]*$"}
        properties["parent_key"] = {"type": "string", "pattern": r"^(root|n[1-9][0-9]*)$"}
        properties["execution_policy"] = {"type": "string", "enum": ["always", "conditional"]}
        properties["activation_condition"] = {"type": "string", "maxLength": 500}
        properties["activation_route_ids"] = {"type": "array", "items": {
            "type": "string", "enum": [f"r{i}" for i in range(1, 9)]}}
        return {"type": "object", "additionalProperties": False, "required": ["nodes"],
            "properties": {"nodes": {"type": "array", "minItems": 1, "maxItems": node_limit,
                "items": {"type": "object", "additionalProperties": False,
                          "properties": properties, "required": list(properties),
                          "allOf": [
                              {"if": {"properties": {"parent_key": {"const": "root"}}},
                               "then": {"properties": {"execution_policy": {"const": "always"}}}},
                              {"if": {"properties": {"execution_policy": {"const": "always"}}},
                               "then": {"properties": {"activation_condition": {"const": ""},
                                                       "activation_route_ids": {"maxItems": 0}}},
                               "else": {"properties": {"activation_condition": {"minLength": 1},
                                                       "activation_route_ids": {"minItems": 1}}}}
                          ]}}}}

    @staticmethod
    def _nest_flat_plan(data: dict) -> dict:
        authored = {item["node_key"]: item for item in data["nodes"]}
        if len(authored) != len(data["nodes"]):
            raise ValueError("Planner node keys must be globally unique.")
        for key, item in authored.items():
            ancestors, parent = set(), item["parent_key"]
            while parent != "root":
                if parent == key or parent in ancestors:
                    raise ValueError("Planner parent pointers contain a cycle.")
                if parent not in authored:
                    raise ValueError(f"Planner references unknown parent {parent}.")
                ancestors.add(parent)
                parent = authored[parent]["parent_key"]
        Planner._assert_dependency_graph(authored)
        nodes = {key: {**{field: value for field, value in item.items() if field != "parent_key"},
                       "children": []} for key, item in authored.items()}
        roots = []
        for key, item in authored.items():
            if item["parent_key"] == "root":
                roots.append(nodes[key])
            else:
                nodes[item["parent_key"]]["children"].append(nodes[key])
        return {"nodes": roots}

    @staticmethod
    def _assert_dependency_graph(authored: dict) -> None:
        visiting, visited = set(), set()
        def visit(key):
            if key in visiting:
                raise ValueError("Planner control/input dependencies contain a cycle.")
            if key in visited:
                return
            visiting.add(key)
            item = authored[key]
            dependencies = list(item.get("inputs", []))
            if len(dependencies) != len(set(dependencies)):
                raise ValueError("Planner inputs must be unique.")
            if item.get("parent_key") != "root":
                dependencies.append(item["parent_key"])
            for producer in dependencies:
                if producer not in authored:
                    raise ValueError(f"Planner references unknown producer {producer}.")
                visit(producer)
            visiting.remove(key)
            visited.add(key)
        for key in authored:
            visit(key)

    @staticmethod
    def _nested_fast_fields_schema() -> dict:
        """Constrain fast plans to complete, routed trees before parsing them."""
        branch_limit = _fast_query_branch_limit()
        statuses = ["completed", "no_match", "no_sources", "incomplete", "no_usable_prediction"]
        route_schema = {
            "type": "object",
            "properties": {
                "route_id": {"type": "string", "enum": [f"r{i}" for i in range(3, 9)]},
                "outcome": {"type": "string", "minLength": 1},
                "tool_statuses": {"type": "array", "items": {"type": "string", "enum": statuses}, "enum": [["completed"], ["no_match", "no_sources", "incomplete"], ["no_usable_prediction"], ["no_match", "no_sources", "incomplete", "no_usable_prediction"]]},
            },
            "required": ["route_id", "outcome", "tool_statuses"],
            "additionalProperties": False,
        }
        node_properties = {
            "task_kind": {"type": "string", "enum": ["retrieve", "compute", "synthesize"]},
            "inputs": {"type": "array", "items": {"type": "string"}},
            "node_key": {"type": "string", "pattern": r"^n[1-8](?:\.[1-8]){1,15}$"},
            "evidence_goal": {"type": "string", "minLength": 1, "maxLength": 1024},
            "evidence_key": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "minLength": 1, "maxLength": 512},
                    "measure": {"type": "string", "minLength": 1, "maxLength": 512},
                    "dimensions": {"type": "string", "minLength": 1, "maxLength": 512},
                    "geographic_scope": {"type": "string", "minLength": 1, "maxLength": 512},
                    "time_scope": {"type": "string", "minLength": 1, "maxLength": 512},
                    "result": {"type": "string", "minLength": 1, "maxLength": 512},
                },
                "required": ["entity", "measure", "dimensions", "geographic_scope", "time_scope", "result"],
                "additionalProperties": False,
            },
            "query": {"type": "string", "minLength": 1, "maxLength": 4096},
            "target": {"type": "string", "maxLength": 300},
            "modality": {"type": "string", "enum": ["text", "geo", "image"]},
            "expected_tool": {"type": "string", "enum": ["", "table", "geo", "document", "vision", "tabicl", "geosparql"]},
            "execution_policy": {"type": "string", "enum": ["always", "conditional"]},
            "activation_condition": {"type": "string", "maxLength": 500},
            "activation_route_ids": {"type": "array", "items": {"type": "string", "enum": [f"r{i}" for i in range(1, 9)]}, "maxItems": 8},
            "completed_outcome": {"type": "string", "minLength": 1, "maxLength": 240},
            "unresolved_outcome": {"type": "string", "minLength": 1, "maxLength": 240},
            "additional_outcome_routes": {"type": "array", "items": route_schema, "maxItems": 6},
            "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": branch_limit},
        }
        node_required = list(node_properties)
        nested_node_schema = {
            "type": "object", "properties": node_properties, "required": node_required,
            "additionalProperties": False,
        }
        root_properties = dict(node_properties)
        root_properties["node_key"] = {"type": "string", "pattern": r"^n[1-8]$"}
        root_properties["execution_policy"] = {"const": "always"}
        root_properties["activation_condition"] = {"const": ""}
        root_properties["activation_route_ids"] = {"type": "array", "maxItems": 0, "items": {"type": "string"}}
        intermediate_properties = dict(node_properties)
        intermediate_properties["children"] = {
            "type": "array", "items": {"$ref": "#/$defs/node"}, "minItems": 0, "maxItems": branch_limit,
        }
        root_properties["children"] = {
            "type": "array", "items": {
                "type": "object", "properties": intermediate_properties,
                "required": node_required, "additionalProperties": False,
            }, "minItems": 0, "maxItems": branch_limit,
        }
        return {
            "$defs": {"node": nested_node_schema},
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array", "items": {
                        "type": "object", "properties": root_properties,
                        "required": node_required, "additionalProperties": False,
                }, "minItems": 1, "maxItems": 8,
                },
            },
            "required": ["nodes"],
            "additionalProperties": False,
        }

    @staticmethod
    def _report_plan_json_schema() -> dict:
        """Constrain report plans to a multi-branch, fully routed tree."""
        statuses = ["completed", "no_match", "no_sources", "incomplete", "no_usable_prediction"]
        route_schema = {
            "type": "object",
            "properties": {
                "route_id": {"type": "string", "enum": [f"r{i}" for i in range(3, 9)]},
                "outcome": {"type": "string", "minLength": 1, "maxLength": 240},
                "tool_statuses": {"type": "array", "items": {"type": "string", "enum": statuses}, "enum": [["completed"], ["no_match", "no_sources", "incomplete"], ["no_usable_prediction"], ["no_match", "no_sources", "incomplete", "no_usable_prediction"]]},
            },
            "required": ["route_id", "outcome", "tool_statuses"],
            "additionalProperties": False,
        }
        node_properties = {
            "task_kind": {"type": "string", "enum": ["retrieve", "compute", "synthesize"]},
            "inputs": {"type": "array", "items": {"type": "string"}},
            "node_key": {"type": "string", "pattern": r"^n[1-8](?:\.[1-8]){0,4}$"},
            "evidence_goal": {"type": "string", "minLength": 1, "maxLength": 1024},
            "query": {"type": "string", "minLength": 1, "maxLength": 4096},
            "target": {"type": "string", "maxLength": 300},
            "modality": {"type": "string", "enum": ["text", "geo", "image"]},
            "expected_tool": {"type": "string", "enum": ["", "table", "geo", "document", "vision", "tabicl", "geosparql"]},
            "execution_policy": {"type": "string", "enum": ["always", "conditional"]},
            "activation_condition": {"type": "string", "maxLength": 500},
            "activation_route_ids": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 40}, "maxItems": 8},
            "completed_outcome": {"type": "string", "minLength": 1, "maxLength": 240},
            "unresolved_outcome": {"type": "string", "minLength": 1, "maxLength": 240},
            "additional_outcome_routes": {"type": "array", "items": route_schema, "maxItems": 6},
            "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 8},
        }
        required = list(node_properties)
        nested = {"type": "object", "properties": node_properties, "required": required, "additionalProperties": False}
        root_properties = dict(node_properties)
        root_properties["node_key"] = {"type": "string", "pattern": r"^n[1-8]$"}
        root_properties["execution_policy"] = {"const": "always"}
        root_properties["activation_condition"] = {"const": ""}
        root_properties["activation_route_ids"] = {"type": "array", "maxItems": 0, "items": {"type": "string"}}
        return {
            "$defs": {"node": nested},
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {"type": "object", "properties": root_properties,
                              "required": required, "additionalProperties": False},
                    "minItems": 1,
                    "maxItems": 8,
                }
            },
            "required": ["nodes"],
            "additionalProperties": False,
        }

    def _validate_layer_evidence_goals(self, roots: list[dict], require_evidence_key: bool = False) -> None:
        """Reject only exact duplicate answer signatures at the same depth."""
        layers: dict[int, list[tuple[str, str, str, tuple[str, ...] | None]]] = {}
        stack = [(node, 1) for node in roots]
        while stack:
            node, depth = stack.pop()
            if not isinstance(node, dict):
                raise TypeError("Planner nodes and children must be JSON objects.")
            goal = node.get("evidence_goal")
            if not isinstance(goal, str) or not goal.strip():
                raise ValueError(
                    f"Planner node {node.get('node_key')!r} is missing its required evidence_goal."
                )
            normalized = " ".join(re.findall(r"[a-z0-9]+", goal.casefold()))
            if not normalized:
                raise ValueError(
                    f"Planner node {node.get('node_key')!r} has an empty canonical evidence_goal."
                )
            category_predicate_text = " ".join(str(node.get(key, "")) for key in ("query", "target", "evidence_goal"))
            if re.search(
                r"\b(?:name|business_name|candidate_name)\s+(?:not\s+)?(?:i?like|regexp?|contains)\s*"
                r"['\"%`]*[^\n]{0,80}\b(?:dent(?:ist|al)?|cafe|restaurant|pharmacy|school|hotel|clinic)\b",
                category_predicate_text, re.IGNORECASE,
            ):
                raise ValueError(
                    f"Planner node {node.get('node_key')!r} uses a name substring as a category predicate; "
                    "identify categories from observed category fields or execute the declared independent "
                    "OSM tag-history verification for the exact ranked candidates."
                )
            signature = None
            if require_evidence_key:
                fields = ("entity", "measure", "dimensions", "geographic_scope", "time_scope", "result")
                evidence_key = node.get("evidence_key")
                if not isinstance(evidence_key, dict) or set(evidence_key) != set(fields):
                    raise ValueError(
                        f"Planner API node {node.get('node_key')!r} must provide exactly these evidence_key "
                        f"fields: {', '.join(fields)}."
                    )
                values = []
                for field in fields:
                    value = evidence_key[field]
                    if not isinstance(value, str) or not value.strip() or len(value) > 512:
                        raise ValueError(
                            f"Planner API node {node.get('node_key')!r} has an invalid evidence_key.{field}."
                        )
                    values.append(" ".join(re.findall(r"[a-z0-9]+", value.casefold())))
                signature = tuple(values)
            layers.setdefault(depth, []).append(
                (str(node.get("node_key", "")), goal.strip(), normalized, signature)
            )
            children = node.get("children", [])
            if not isinstance(children, list):
                raise TypeError(f"Planner node {node.get('node_key')!r} children must be an array.")
            stack.extend((child, depth + 1) for child in children)

        for depth, entries in layers.items():
            for left in range(len(entries)):
                for right in range(left + 1, len(entries)):
                    same_signature = entries[left][3] is not None and entries[left][3] == entries[right][3]
                    if same_signature:
                        raise ValueError(
                            "Planner API returned an exact duplicate evidence_key for two nodes at depth "
                            f"{depth}: {entries[left][0]} ({entries[left][1]!r}) and "
                            f"{entries[right][0]} ({entries[right][1]!r}). Only exact duplicate answer signatures "
                            "are rejected; shared wording is allowed."
                        )

    @staticmethod
    def _validate_input_route_dependencies(tree: QueryTree) -> None:
        """Reject consumers that require evidence available only on an exclusive route."""
        by_key = {node.metadata.get("planner_key"): node for node in tree.nodes.values()
                  if node.metadata.get("planner_key")}

        def route_constraints(node):
            constraints = {}
            current = node
            while current and current.node_id != tree.root_id:
                if current.metadata.get("execution_policy", "always") == "conditional":
                    parent = tree.get_node(current.parent_id) if current.parent_id else None
                    parent_key = parent.metadata.get("planner_key") if parent else None
                    route_ids = set(current.metadata.get("activation_route_ids", []))
                    if not parent_key or not route_ids:
                        raise ValueError(
                            f"Conditional planner node {current.metadata.get('planner_key')!r} "
                            "has no explicit parent route for input validation."
                        )
                    constraints.setdefault(parent_key, set()).update(route_ids)
                current = tree.get_node(current.parent_id) if current.parent_id else None
            return constraints

        available_when = {key: route_constraints(node) for key, node in by_key.items()}
        for consumer in by_key.values():
            consumer_key = consumer.metadata["planner_key"]
            consumer_conditions = available_when[consumer_key]
            for input_key in consumer.metadata.get("inputs", []):
                producer = by_key.get(input_key)
                if producer is None:
                    raise ValueError(
                        f"Planner node {consumer_key!r} consumes missing producer {input_key!r}."
                    )
                for parent_key, producer_routes in available_when[input_key].items():
                    consumer_routes = consumer_conditions.get(parent_key)
                    if consumer_routes is None or not consumer_routes.issubset(producer_routes):
                        raise ValueError(
                            f"Planner node {consumer_key!r} consumes {input_key!r}, which is available only "
                            f"under route(s) {sorted(producer_routes)} of {parent_key!r}; the consumer does not "
                            "guarantee that route. Rebuild the dependency so every required producer is active "
                            "whenever its consumer runs."
                        )

    @staticmethod
    def _validate_minimum_structure(tree: QueryTree, fast_mode: bool = False,
                                    user_query: str = "") -> None:
        """Require the agreed minimum tree depth and evidence-supported branching."""
        max_depth = max((node.depth for node in tree.nodes.values()), default=0)
        structural_errors = []
        configured_depth = min(6, int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5"))) if fast_mode else 3
        caps_experiment = os.getenv("CITY_TREE_CAPS_EXPERIMENT") == "1"
        required_depth = 0 if caps_experiment else (min(3, configured_depth) if fast_mode else 3)
        if max_depth < required_depth:
            structural_errors.append(
                f"Planner produced fewer than {required_depth} query levels below the implicit root; "
                "require real nested evidence-producing stages, not sibling-only tasks."
            )
        conditional = [node for node in tree.nodes.values()
                       if node.metadata.get("execution_policy") == "conditional"]
        # In the caps study, children are maxima and the planner may choose a
        # linear evidence path. Do not force an artificial conditional branch
        # when the question has only one justified continuation.
        if not conditional and os.getenv("CITY_TREE_CAPS_EXPERIMENT") != "1":
            structural_errors.append(
                "Planner must include genuine conditional children with explicit if routes."
            )
        def completed_path(node):
            if node.node_id == tree.root_id:
                return True
            parent = tree.get_node(node.parent_id)
            if parent is None or not completed_path(parent):
                return False
            if node.metadata.get("execution_policy", "always") == "always":
                return True
            return any(node.node_id in route.get("child_ids", [])
                       and "completed" in route.get("tool_statuses", [])
                       for route in parent.metadata.get("outcome_routes", []))
        if not any(node.depth >= required_depth and completed_path(node) for node in tree.nodes.values()):
            structural_errors.append(
                f"Planner must include {required_depth} task levels on a completed-result path; "
                "a deep unselected or unresolved-only branch does not satisfy minimum depth."
            )
        if structural_errors:
            raise ValueError(" ".join(structural_errors))
        dependencies = {}
        for node in tree.nodes.values():
            if node.node_id == tree.root_id:
                continue
            parent = tree.get_node(node.parent_id)
            inputs = node.metadata.get("inputs", [])
            dependencies[node.metadata["planner_key"]] = {"inputs": inputs,
                "parent_key": "root" if parent.node_id == tree.root_id else parent.metadata["planner_key"]}
            if node.metadata.get("task_kind") == "synthesize" and (not inputs or node.expected_tool):
                raise ValueError("Synthesis must consume declared evidence and cannot require a data tool.")
        Planner._assert_dependency_graph(dependencies)
        root = tree.get_node(tree.root_id)
        top_level = [tree.get_node(node_id) for node_id in root.children_ids]
        non_root_count = len(tree.nodes) - 1
        fast_node_limit = _fast_query_node_limit() - 1
        if not top_level:
            raise ValueError(
                "Planner produced an empty Query Tree; at least one evidence-backed query node is required."
            )
        if fast_mode and non_root_count > fast_node_limit:
            raise ValueError(
                f"Fast Planner produced {non_root_count} non-root nodes, exceeding the configured "
                f"initial-tree limit of {fast_node_limit}. Reduce only redundant branches; preserve "
                "all distinct evidence needs."
            )
        if fast_mode:
            branch_limit = _fast_query_branch_limit()
            oversized = [node.node_id for node in tree.nodes.values()
                         if len(node.children_ids) > branch_limit]
            if oversized:
                raise ValueError(
                    f"Fast Planner produced a parent with more than {branch_limit} children: {oversized}."
                )

    @staticmethod
    def _requires_two_geometry_chain(user_query: str) -> bool:
        query = user_query.casefold()
        return any(marker in query for marker in (
            "point-in-polygon", "point in polygon", "polygon contains", "contains the point",
            "distance between", "distance from", "within the boundary", "inside the polygon",
            "which planning area polygon", "which area contains", "which zone contains",
        ))

    @staticmethod
    def _has_prediction_intent(user_query: str) -> bool:
        intent = user_query.casefold().replace("’", "'").replace("‘", "'")
        # A prohibition such as "don't estimate walking time" explicitly
        # excludes prediction; it must not trigger the prediction-branch gate.
        intent = re.sub(
            r"\b(?:do\s+not|don't|does\s+not|doesn't|did\s+not|didn't|never|without|not)\s+"
            r"(?:predict(?:ion)?|forecast|estimate)\b",
            " ", intent,
        )
        markers = (
            "predict", "prediction", "forecast", "estimate", "regression",
            "counterfactual", "what if", "scenario", "impact of", "effect of",
            "预测", "预估", "预报", "回归", "反事实",
        )
        return any(
            marker in intent if marker in {"预测", "预估", "预报", "回归", "反事实"}
            else re.search(rf"\b{re.escape(marker)}\b", intent)
            for marker in markers
        )

    @staticmethod
    def _node_has_prediction_intent(node: Any) -> bool:
        text = " ".join((str(getattr(node, "query", "")),
                         str(getattr(node, "target", "")))).casefold()
        markers = (
            "predict", "prediction", "forecast", "estimate", "regression",
            "counterfactual", "what if", "scenario", "预测", "预估", "预报",
            "回归", "反事实",
        )
        return any(marker in text for marker in markers)

    def _add_nodes_breadth_first(self, tree: QueryTree, node_data: list[dict],
                                 max_nodes: int, max_depth: int) -> None:
        """Add a bounded fast plan breadth-first so every top-level branch survives."""
        if any(not isinstance(item, dict) for item in node_data):
            raise ValueError("Planner nodes array contains a non-object node.")
        queue = [(item, tree.root_id, 1) for item in node_data]
        added = 0
        while queue and added < max_nodes:
            item, parent_id, depth = queue.pop(0)
            node_id = tree.add_node(
                query=item.get("query", ""),
                target=item.get("target", ""),
                modality=item.get("modality", "text"),
                parent_id=parent_id,
                expected_tool=item.get("expected_tool", ""),
                metadata=self._branch_metadata(item, depth),
                initially_ready=(depth == 1),
            )
            self._validate_unique_sibling_key(tree, parent_id, node_id)
            tree.get_node(node_id).metadata["planner_routes_raw"] = item.get("outcome_routes")
            self._source_plan_nodes.append((item, node_id))
            added += 1
            if depth < max_depth:
                children = item.get("children", [])
                if not isinstance(children, list) or any(not isinstance(child, dict) for child in children):
                    raise ValueError("Planner child nodes must be a JSON array of objects.")
                queue.extend((child, node_id, depth + 1) for child in children)
            elif item.get("children"):
                raise ValueError(f"Planner tree exceeds the configured maximum depth {max_depth}.")
        if queue:
            raise ValueError(
                f"Planner produced more nodes than the configured limit {max_nodes}; tree truncation is prohibited."
            )
        self._resolve_outcome_routes(tree)

    def _ensure_prediction_branch(self, tree: QueryTree, user_query: str) -> None:
        """Validate that the configured LLM plan includes its prediction branch."""
        if not self._has_prediction_intent(user_query):
            return
        if any(node.expected_tool == "tabicl" and self._node_has_prediction_intent(node)
               for node in tree.nodes.values()):
            return
        if any(node.expected_tool == "table" and self._node_has_prediction_intent(node)
               and re.search(r"(?i)\b(?:linear\s+(?:trend|regression)|ordinary\s+least\s+squares|OLS)\b",
                             str(node.query))
               for node in tree.nodes.values()):
            return
        raise ValueError("Planner omitted the required prediction branch; automatic branch insertion is prohibited.")

    @staticmethod
    def _cycling_route_endpoints(user_query: str) -> tuple[str, str] | None:
        text = " ".join(str(user_query).split())
        if not (re.search(r"(?i)\bcycling\s+path\s+network\b", text)
                and re.search(r"(?i)\bshortest\s+(?:connected\s+)?(?:route|path)\b", text)):
            return None
        match = re.search(
            r"(?i)\bbetween\s+(.+?)\s+and\s+(.+?)(?=\s+(?:when|with|using|if|while)\b|[?.!]|$)", text)
        if not match:
            return None
        origin, destination = (part.strip(" \t,.;:") for part in match.groups())
        if not origin or not destination or origin.casefold() == destination.casefold():
            return None
        return origin, destination

    @staticmethod
    def _build_cycling_route_tree(user_query: str, origin: str, destination: str) -> QueryTree:
        tree = QueryTree(user_query)
        retrieval_routes = [
            {"route_id": "r1", "outcome": "The requested source records were retrieved.",
             "tool_statuses": ["completed"], "child_ids": []},
            {"route_id": "r2", "outcome": "The requested source records were unavailable or unmatched.",
             "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": []},
        ]

        def add_root(key: str, query: str, target: str, goal: str) -> str:
            return tree.add_node(query=query, target=target, modality="geo", parent_id=tree.root_id,
                expected_tool="geo", metadata={"task_kind": "retrieve", "planner_key": key,
                    "inputs": [], "evidence_goal": goal, "execution_policy": "always",
                    "activation_condition": "", "activation_route_ids": [],
                    "possible_outcomes": [route["outcome"] for route in retrieval_routes],
                    "outcome_routes": [dict(route) for route in retrieval_routes]})

        origin_key, destination_key, network_key = (
            "cycling_origin", "cycling_destination", "cycling_network")
        origin_id = add_root(origin_key,
            f"Retrieve every point feature whose observed name exactly matches {origin!r}; return the exact name, source properties, and coordinates, preserving all matches.",
            origin,
            f"Source-backed point coordinate record(s) for the requested origin {origin}.")
        destination_id = add_root(destination_key,
            f"Retrieve every point feature whose observed name exactly matches {destination!r}; return the exact name, source properties, and coordinates, preserving all matches.",
            destination,
            f"Source-backed point coordinate record(s) for the requested destination {destination}.")
        network_id = add_root(network_key,
            "Inspect cycling_path_network_geojson.geojson and retrieve its observed LineString/MultiLineString segments and source properties for graph construction.",
            "cycling_path_network_geojson.geojson",
            "Observed cycling-path line features and their vertex geometry.")

        route_key = "cycling_network_dijkstra"
        route_id = tree.add_node(
            query=(f"On the observed cycling-path line network, bind the exact point named {origin!r} as origin "
                   f"and {destination!r} as destination, snap each to its nearest network vertex, and run "
                   "Dijkstra's algorithm over the connected line-vertex graph. Return the graph distance, both "
                   "straight-line snap distances, exact source record identifiers, and route vertices. If either "
                   "point is ambiguous, more than 100 m from the network, or disconnected, return unresolved."),
            target="Resolved origin and destination point sources plus cycling-path network",
            modality="geo", parent_id=network_id, expected_tool="geo", initially_ready=False,
            metadata={"task_kind": "compute", "planner_key": route_key,
                "inputs": [origin_key, destination_key, network_key],
                "evidence_goal": "Deterministic Dijkstra shortest path and measured endpoint snap distances on the observed cycling network.",
                "execution_policy": "conditional",
                "activation_condition": "The cycling-path network source was retrieved and inspected.",
                "activation_route_ids": ["r1"],
                "possible_outcomes": [
                    "Both exact endpoint records were uniquely resolved and a connected shortest path was measured.",
                    "An endpoint was missing or ambiguous, exceeded the snap limit, or the graph was disconnected."],
                "outcome_routes": []})

        success_key, failure_key = "cycling_route_answer", "cycling_route_limitation"
        success_id = tree.add_node(
            query="Present only the completed deterministic graph route result, both measured endpoint snap distances, and its source and snapshot limitations.",
            target="", modality="text", parent_id=route_id, expected_tool="", initially_ready=False,
            metadata={"task_kind": "synthesize", "planner_key": success_key,
                "inputs": [origin_key, destination_key, network_key, route_key],
                "evidence_goal": "Report the measured route and both snap offsets with explicit limitations.",
                "execution_policy": "conditional", "activation_condition": "The Dijkstra route operation completed.",
                "activation_route_ids": ["r1"], "possible_outcomes": ["Measured route result is reported."],
                "outcome_routes": [{"route_id": "r1", "outcome": "Measured route result is reported.",
                    "tool_statuses": ["completed"], "child_ids": []}]})
        failure_id = tree.add_node(
            query="Report that no route value was produced and state the exact measured endpoint, snap-limit, source, or connectivity failure. Do not estimate or invent a route.",
            target="", modality="text", parent_id=route_id, expected_tool="", initially_ready=False,
            metadata={"task_kind": "synthesize", "planner_key": failure_key,
                "inputs": [origin_key, destination_key, network_key, route_key],
                "evidence_goal": "State the observed reason a deterministic route could not be calculated, without a substitute estimate.",
                "execution_policy": "conditional", "activation_condition": "The route operation returned an unresolved result.",
                "activation_route_ids": ["r2"], "possible_outcomes": ["Measured route limitation is reported."],
                "outcome_routes": [{"route_id": "r1", "outcome": "Measured route limitation is reported.",
                    "tool_statuses": ["completed"], "child_ids": []}]})
        tree.nodes[network_id].metadata["outcome_routes"][0]["child_ids"].append(route_id)
        tree.nodes[route_id].metadata["outcome_routes"] = [
            {"route_id": "r1", "outcome": "Both exact endpoints were matched and a connected route was computed.",
             "tool_statuses": ["completed"], "child_ids": [success_id]},
            {"route_id": "r2", "outcome": "One or both endpoints were unresolved, too far from the network, or disconnected.",
             "tool_statuses": ["no_match", "no_sources", "incomplete"], "child_ids": [failure_id]},
        ]
        return tree

    def _add_node_recursive(self, tree: QueryTree, node_data: dict, parent_id: str):
        parent = tree.get_node(parent_id)
        depth = (parent.depth + 1) if parent else 1
        node_id = tree.add_node(
            query=node_data.get("query", ""),
            target=node_data.get("target", ""),
            modality=node_data.get("modality", "text"),
            parent_id=parent_id,
            expected_tool=node_data.get("expected_tool", ""),
            metadata=self._branch_metadata(node_data, depth),
            initially_ready=(depth == 1),
        )
        self._validate_unique_sibling_key(tree, parent_id, node_id)
        tree.get_node(node_id).metadata["planner_routes_raw"] = node_data.get("outcome_routes")
        for child_data in node_data.get("children", []):
            self._add_node_recursive(tree, child_data, parent_id=node_id)
        self._resolve_node_routes(tree, node_id)

    def _resolve_outcome_routes(self, tree: QueryTree) -> None:
        for _, node_id in self._source_plan_nodes:
            self._resolve_node_routes(tree, node_id)

    @staticmethod
    def _materialize_required_routes(nodes: list[dict]) -> None:
        """Compile required success/unresolved outcomes into runtime routes.

        The two status classes are separate required fields in the provider
        schema, so a model cannot satisfy the contract with a route array that
        contains only successful or only unresolved outcomes.
        """
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if not isinstance(node, dict):
                raise TypeError("Planner nodes and children must be JSON objects.")
            completed = node.pop("completed_outcome", None)
            unresolved = node.pop("unresolved_outcome", None)
            extra = node.pop("additional_outcome_routes", [])
            if not isinstance(completed, str) or not completed.strip():
                raise ValueError("Every Planner node must declare completed_outcome.")
            if not isinstance(unresolved, str) or not unresolved.strip():
                raise ValueError("Every Planner node must declare unresolved_outcome.")
            if not isinstance(extra, list):
                raise ValueError("additional_outcome_routes must be an array.")
            unresolved_statuses = ["no_match", "no_sources", "incomplete"]
            # A synthesis can execute successfully while concluding that one
            # requested fact is still unverified (for example, a source has no
            # category column). Keep that truthful limitation route eligible
            # for completed synthesis results so JEV can select it explicitly.
            if node.get("task_kind") == "synthesize":
                unresolved_statuses.append("completed")
            if node.get("expected_tool") == "tabicl":
                unresolved_statuses.append("no_usable_prediction")
            routes = [
                {"route_id": "r1", "outcome": completed.strip(), "tool_statuses": ["completed"]},
                {"route_id": "r2", "outcome": unresolved.strip(), "tool_statuses": unresolved_statuses},
                *extra,
            ]
            node["outcome_routes"] = routes
            node["possible_outcomes"] = [route.get("outcome", "") for route in routes]
            stack.extend(node.get("children", []))

    @staticmethod
    def _resolve_node_routes(tree: QueryTree, node_id: str) -> None:
        node = tree.get_node(node_id)
        if node is None:
            raise ValueError(
                f"Planner route resolution referenced node {node_id!r}, which is not in the current Query Tree."
            )
        routes = node.metadata.pop("planner_routes_raw", None)
        if not isinstance(routes, list) or not routes:
            raise ValueError(f"Planner node {node_id} must declare at least one outcome route.")
        direct = {tree.get_node(cid).metadata.get("planner_key"): tree.get_node(cid)
                  for cid in node.children_ids}
        if len(direct) != len(node.children_ids):
            raise ValueError(f"Planner node {node_id} has duplicate direct child keys; route mapping is ambiguous.")
        child_nodes = [direct[key] for key in direct]
        use_child_activation_routes = all(
            "activation_route_ids" in child.metadata for child in child_nodes
        )
        resolved = []
        route_ids = set()
        route_outcomes = set()
        covered_conditional = set()
        supported_statuses = {
            "completed", "no_match", "no_sources", "incomplete", "no_usable_prediction",
        }
        route_statuses = set()
        for route in routes:
            if not isinstance(route, dict):
                raise ValueError("Planner outcome_routes entries must be objects.")
            route_id = str(route.get("route_id", "")).strip()
            outcome = str(route.get("outcome", "")).strip()
            child_keys = route.get("child_keys")
            statuses = route.get("tool_statuses")
            if not route_id or route_id in route_ids or not outcome or outcome in route_outcomes:
                raise ValueError("Planner outcome routes require unique route_id and outcome values.")
            if not isinstance(statuses, list) or not statuses or any(
                not isinstance(status, str) or status not in supported_statuses for status in statuses
            ):
                raise ValueError(
                    f"Planner route {route_id!r} must declare non-empty tool_statuses from "
                    f"{sorted(supported_statuses)}."
                )
            if len(statuses) != len(set(statuses)):
                raise ValueError(f"Planner route {route_id!r} repeats a tool status.")
            if child_keys is None and use_child_activation_routes:
                child_ids = [
                    child.node_id for child in child_nodes
                    if child.metadata.get("execution_policy", "always") == "conditional"
                    and route_id in child.metadata.get("activation_route_ids", [])
                ]
                covered_conditional.update(child_ids)
            else:
                if not isinstance(child_keys, list) or any(not isinstance(key, str) for key in child_keys):
                    raise ValueError(f"Planner route {route_id!r} child_keys must be an array of direct child keys.")
                child_ids = []
                for key in child_keys:
                    child = direct.get(key)
                    if child is None:
                        raise ValueError(f"Planner route {route_id!r} references a non-child key: {key!r}.")
                    if child.metadata.get("execution_policy", "always") == "always":
                        # A route may redundantly name a mandatory child. Its
                        # activation is governed by execution_policy, so omit it
                        # from the conditional route map without changing execution.
                        continue
                    child_ids.append(child.node_id)
                    covered_conditional.add(child.node_id)
            if len(child_ids) != len(set(child_ids)):
                raise ValueError(f"Planner route {route_id!r} repeats a child key.")
            route_ids.add(route_id)
            route_outcomes.add(outcome)
            route_statuses.update(statuses)
            resolved.append({
                "route_id": route_id, "outcome": outcome,
                "tool_statuses": statuses, "child_ids": child_ids,
            })
        required_statuses = {"completed", "no_match", "no_sources", "incomplete"}
        if node.expected_tool == "tabicl":
            required_statuses.add("no_usable_prediction")
        missing_statuses = required_statuses - route_statuses
        if missing_statuses:
            raise ValueError(
                f"Planner node {node_id} has no declared outcome route for tool statuses: "
                f"{sorted(missing_statuses)}."
            )
        conditional = {
            child_id for child_id in node.children_ids
            if tree.get_node(child_id).metadata.get("execution_policy", "always") == "conditional"
        }
        if use_child_activation_routes:
            for child in child_nodes:
                if child.metadata.get("execution_policy", "always") != "conditional":
                    continue
                unknown_routes = set(child.metadata.get("activation_route_ids", [])) - route_ids
                if unknown_routes:
                    raise ValueError(
                        f"Conditional child {child.metadata.get('planner_key')!r} references undeclared "
                        f"parent route IDs: {sorted(unknown_routes)}."
                    )
        if conditional - covered_conditional:
            missing = [tree.get_node(cid).metadata.get("planner_key")
                       for cid in sorted(conditional - covered_conditional)]
            raise ValueError(f"Planner outcome_routes omit conditional child keys: {missing}.")
        declared_outcomes = set(node.metadata.get("possible_outcomes", []))
        if declared_outcomes and declared_outcomes != route_outcomes:
            raise ValueError(
                f"Planner possible_outcomes and outcome_routes disagree for node {node_id}."
            )
        node.metadata["possible_outcomes"] = [item["outcome"] for item in resolved]
        for child_id in conditional:
            activating_routes = [item for item in resolved if child_id in item["child_ids"]]
            if len(activating_routes) == len(resolved):
                child_query = tree.get_node(child_id).query
                raise ValueError(
                    f"Planner marked child {child_query!r} conditional, but every outcome route activates it; "
                    "declare it always or provide the correct conditional route mapping."
                )
        node.metadata["outcome_routes"] = resolved

    @staticmethod
    def _branch_metadata(node_data: dict, depth: int) -> dict:
        planner_key = node_data.get("node_key")
        if not isinstance(planner_key, str) or not planner_key.strip():
            raise ValueError("Every Planner node must declare a non-empty node_key.")
        policy = str(node_data.get("execution_policy", "")).casefold()
        condition = str(node_data.get("activation_condition", "")).strip()
        activation_route_ids = node_data.get("activation_route_ids")
        outcomes = node_data.get("possible_outcomes", [])
        if policy not in {"always", "conditional"}:
            raise ValueError("Planner node must declare execution_policy as always or conditional.")
        if depth == 1 and (policy != "always" or condition):
            raise ValueError("Every root-level investigation node must be mandatory (always).")
        if policy == "conditional" and not condition:
            raise ValueError("Conditional Query Tree node is missing its activation_condition.")
        if policy == "always" and condition:
            raise ValueError("Mandatory Query Tree node must have an empty activation_condition.")
        if activation_route_ids is not None:
            if not isinstance(activation_route_ids, list) or any(
                not isinstance(route_id, str) or not route_id.strip() for route_id in activation_route_ids
            ):
                raise ValueError("activation_route_ids must be an array of non-empty parent route IDs.")
            if len(activation_route_ids) != len(set(activation_route_ids)):
                raise ValueError("activation_route_ids must not contain duplicate route IDs.")
            if policy == "always" and activation_route_ids:
                raise ValueError("Mandatory Query Tree node must have empty activation_route_ids.")
            if policy == "conditional" and not activation_route_ids:
                raise ValueError("Conditional Query Tree node must name at least one activation route ID.")
        if not isinstance(outcomes, list) or any(
            not isinstance(item, str) or not item.strip() for item in outcomes
        ):
            raise ValueError("Planner possible_outcomes, when supplied, must be an array of non-empty strings.")
        if any(len(item) > 300 for item in outcomes) or len(condition) > 500:
            raise ValueError("Planner route condition or outcome exceeds the configured length.")
        evidence_goal = node_data.get("evidence_goal")
        if not isinstance(evidence_goal, str) or not evidence_goal.strip() or len(evidence_goal) > 1024:
            raise ValueError("Planner node must declare a non-empty evidence_goal of at most 1024 characters.")
        evidence_key = node_data.get("evidence_key")
        if evidence_key is not None:
            fields = ("entity", "measure", "dimensions", "geographic_scope", "time_scope", "result")
            if not isinstance(evidence_key, dict) or set(evidence_key) != set(fields):
                raise ValueError("Planner evidence_key must contain entity, measure, dimensions, geographic_scope, time_scope, and result.")
            if any(not isinstance(evidence_key[field], str) or not evidence_key[field].strip()
                   or len(evidence_key[field]) > 512 for field in fields):
                raise ValueError("Every Planner evidence_key field must be a non-empty string of at most 512 characters.")
        metadata = {
            "task_kind": node_data.get("task_kind"),
            "inputs": node_data.get("inputs"),
            "planner_key": planner_key.strip(),
            "evidence_goal": evidence_goal.strip(),
            "execution_policy": policy,
            "activation_condition": condition,
            "possible_outcomes": [item.strip() for item in outcomes],
        }
        if metadata["task_kind"] not in {"retrieve", "compute", "synthesize"}:
            raise ValueError("Every planned node must declare task_kind.")
        if not isinstance(metadata["inputs"], list) or any(not isinstance(item, str) for item in metadata["inputs"]):
            raise ValueError("Every planned node must declare inputs as a list of producer node keys.")
        if evidence_key is not None:
            metadata["evidence_key"] = dict(evidence_key)
        if activation_route_ids is not None:
            metadata["activation_route_ids"] = [item.strip() for item in activation_route_ids]
        return metadata

    @staticmethod
    def _validate_unique_sibling_key(tree: QueryTree, parent_id: str, node_id: str) -> None:
        node = tree.get_node(node_id)
        key = node.metadata["planner_key"]
        siblings = tree.get_node(parent_id).children_ids
        duplicates = [sibling_id for sibling_id in siblings
                      if sibling_id != node_id
                      and tree.get_node(sibling_id).metadata.get("planner_key") == key]
        if duplicates:
            raise ValueError(f"Planner sibling nodes must have unique node_key values: {key!r}.")

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Configured planner response must be a JSON object.")
        return data

