"""Schema-constrained Query Tree operations for JEV and its no-JEV baseline."""
from __future__ import annotations

import json
import os
import re
from queue import Queue
from typing import Any

from .jev_model import JEVModel, JEVVLLMModel
from ..token_budget import count_tokens, prefix_by_tokens


class JEVTreeDecider:
    """Use the city JEV adapter to decide one branch's tree operation."""

    def __init__(self, model: JEVModel | list[JEVModel] | tuple[JEVModel, ...]):
        models = list(model) if isinstance(model, (list, tuple)) else [model]
        if not models or any(item is None for item in models):
            raise ValueError("JEVTreeDecider requires at least one loaded model instance.")
        self.models = models
        self.model = models[0]  # Keep the original single-instance inspection interface.
        self.model_id = str(getattr(self.model, "model_id", type(self.model).__name__))
        self._model_pool: Queue = Queue()
        for item in models:
            self._model_pool.put(item)

    def _decision_tokenizer(self):
        return getattr(self.model, "tokenizer", None)

    @classmethod
    def from_pretrained(cls, model_id: str, device_name: str = "cpu") -> "JEVTreeDecider":
        raw_instances = os.getenv(
            "CITY_JEV_PARALLEL_INSTANCES",
            os.getenv("CITY_MAX_PARALLEL_NODES", "3"),
        )
        try:
            parallel_instances = int(raw_instances)
        except ValueError as exc:
            raise ValueError("CITY_JEV_PARALLEL_INSTANCES must be an integer between 1 and 8.") from exc
        if not 1 <= parallel_instances <= 8:
            raise ValueError("CITY_JEV_PARALLEL_INSTANCES must be between 1 and 8.")
        if device_name == "typesafe":
            from .jev_rpc import remote_decider
            endpoints = os.getenv("CITY_JEV_ENDPOINTS", "").strip()
            if not endpoints:
                raise ValueError("TypeSafe Jev requires CITY_JEV_ENDPOINTS.")
            decider = remote_decider(endpoints)
            return cls(decider.models)
        if device_name == "vllm":
            # vLLM owns the single GPU model and handles concurrent branch requests.
            adapter = JEVVLLMModel(model_id)
            return cls([adapter] * parallel_instances)
        if device_name not in {"cpu", "cuda"}:
            raise ValueError("JEV device must be cpu, cuda, vllm, or typesafe.")
        # Transformers checkpoint loading mutates global dtype/tie-weight
        # initialization state. Loading identical replicas concurrently can
        # leave one replica with float32 reinitialized parameters inside an
        # otherwise bfloat16 CUDA model. Load safely in sequence; inference is
        # still concurrent through the decider's model queue.
        models = [JEVModel.from_pretrained(model_id, device_name)
                  for _ in range(parallel_instances)]
        if device_name == "cuda":
            import torch
            invalid = [index for index, item in enumerate(models)
                       if any(parameter.dtype != torch.bfloat16
                              for parameter in item.model.parameters())]
            if invalid:
                raise RuntimeError(
                    f"Configured CUDA JEV replicas contain unexpected parameter dtypes: {invalid}."
                )
        return cls(models)

    def decide(self, node: dict, result: dict, original_query: str, *,
               llm_client: Any = None, decision_model_id: str | None = None) -> dict:
        children = node.get("children", [])
        if not isinstance(children, list):
            raise TypeError("JEV branch snapshot children must be an array.")
        routes = node.get("outcome_routes", [])
        if not isinstance(routes, list) or not routes:
            raise ValueError(f"Query Tree node {node.get('node_id')} has no declared outcome routes.")
        eligible_routes = routes
        tool_status = str(result.get("tool_status", "")).casefold()
        for route in routes:
            statuses = route.get("tool_statuses")
            if not isinstance(statuses, list) or not statuses or any(not isinstance(item, str) for item in statuses):
                raise ValueError(
                    f"Query Tree route {route.get('route_id')!r} for node {node.get('node_id')} "
                    "must declare explicit tool_statuses."
                )
        eligible_routes = [route for route in routes if tool_status in route["tool_statuses"]]
        if not eligible_routes:
            raise ValueError(
                f"JEV cannot route tool_status={tool_status!r} for node {node.get('node_id')}: "
                "the Planner declared no route for this result status."
            )
        # A small model can mistake a non-empty table result for a direct answer.
        # When a route explicitly claims a direct textual record was found, require
        # the returned rows to name an entity from the task before exposing that
        # route to constrained generation. This is a validity check, not a route
        # fallback: if no declared route remains, the request fails visibly.
        tool_result = result.get("tool_result") or {}
        raw_tool_data = tool_result.get("data", [])
        table_rows = []
        if isinstance(raw_tool_data, list):
            for item in raw_tool_data:
                if not isinstance(item, dict):
                    continue
                file_result = item.get("result", {})
                if isinstance(file_result, dict):
                    rows = file_result.get("matched_rows", [])
                    if isinstance(rows, list):
                        table_rows.extend(row for row in rows if isinstance(row, dict))
        direct_record_routes = []
        for route in eligible_routes:
            outcome = str(route.get("outcome", ""))
            claims_direct_record = re.search(
                r"\b(direct|explicit)\b.*\b(record|match|result)\b|"
                r"\b(record|match)\b.*\b(found|names|identifies|confirms)\b",
                outcome, re.IGNORECASE,
            )
            negates_direct_record = re.search(
                r"\b(no|not|without|lack(?:s|ing)?)\b.{0,40}\b(direct|explicit|record|match)\b|"
                r"\b(direct|explicit|record|match)\b.{0,25}\b(not found|missing|absent|unavailable)\b",
                outcome, re.IGNORECASE,
            )
            if claims_direct_record and not negates_direct_record:
                direct_record_routes.append(route)
        if direct_record_routes and table_rows:
            task_text = " ".join((original_query, str(node.get("query", "")), str(node.get("target", ""))))
            generic_terms = {
                "what", "which", "where", "when", "who", "whom", "whose", "how", "does", "did",
                "is", "are", "was", "were", "the", "this", "that", "these", "those", "for", "from",
                "with", "into", "about", "find", "identify", "determine", "retrieve", "provide", "give",
                "tell", "name", "names", "data", "dataset", "record", "records", "station", "stations",
                "planning", "area", "areas", "singapore", "mrt", "poi",
            }
            entities = {
                token.casefold() for token in re.findall(r"\b[A-Z][A-Za-z0-9-]{2,}\b", task_text)
                if token.casefold() not in generic_terms
            }
            rendered_rows = json.dumps(table_rows, ensure_ascii=False, default=str).casefold()
            direct_supported = bool(entities) and any(entity in rendered_rows for entity in entities)
            if not direct_supported:
                eligible_routes = [route for route in eligible_routes if route not in direct_record_routes]
                if not eligible_routes:
                    raise ValueError(
                        f"JEV route validation found no task entity in returned table rows for node "
                        f"{node.get('node_id')}; no declared route remains."
                    )
        add_child_candidates = result.get("follow_up_candidates", [])
        if not isinstance(add_child_candidates, list):
            raise TypeError("JEV follow_up_candidates must be an array.")
        if os.getenv("CITY_TREE_CAPS_EXPERIMENT") == "1":
            child_limit = int(os.getenv("CITY_FAST_MAX_QUERY_CHILDREN", "8"))
            depth_limit = int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5"))
            node_limit = int(os.getenv("CITY_FAST_MAX_QUERY_NODES", "64"))
            remaining_children = max(0, child_limit - len(children))
            if int(node.get("depth", 0)) >= depth_limit:
                remaining_children = 0
            existing_tree_queries = node.get("existing_tree_queries", [])
            if isinstance(existing_tree_queries, list):
                remaining_nodes = max(0, node_limit - len(existing_tree_queries) - 2)
                remaining_children = min(remaining_children, remaining_nodes)
            add_child_candidates = add_child_candidates[:remaining_children]
        if len(add_child_candidates) > 4:
            raise ValueError("JEV accepts at most four evidence-grounded ADD_CHILD candidates per result.")
        for candidate in add_child_candidates:
            if not isinstance(candidate, dict) or set(candidate) != {
                "query", "target", "modality", "expected_tool", "scope_hint"
            }:
                raise ValueError(f"Malformed evidence-grounded ADD_CHILD candidate: {candidate!r}.")
        context = {
            "original_request": original_query,
            "current_branch": {
                key: node.get(key) for key in
                ("node_id", "query", "target", "modality", "expected_tool", "scope_hint",
                 "possible_outcomes")
            },
            "planned_direct_children": [
                {
                    "node_id": child.get("node_id"),
                    "query": child.get("query"),
                    "execution_policy": child.get("execution_policy", "always"),
                    "activation_condition": child.get("activation_condition", ""),
                    "activation_route_ids": child.get("activation_route_ids", []),
                    "possible_outcomes": child.get("possible_outcomes", []),
                }
                for child in children
            ],
            "other_existing_tree_queries": node.get("existing_tree_queries", []),
            "evidence_grounded_follow_up_candidates": add_child_candidates,
            "rejected_duplicate_follow_up_candidates": result.get("rejected_follow_up_candidates", []),
            "structural_limits": ({
                "max_depth": int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5")),
                "max_children_per_node": int(os.getenv("CITY_FAST_MAX_QUERY_CHILDREN", "8")),
                "max_nodes": int(os.getenv("CITY_FAST_MAX_QUERY_NODES", "64")),
            } if os.getenv("CITY_TREE_CAPS_EXPERIMENT") == "1" else {}),
            "declared_outcome_routes": routes,
            "branch_result": {
                key: result.get(key) for key in
                ("tool_used", "tool_status", "complete", "error", "summary", "evidence_gaps",
                 "follow_up_queries", "node_update", "available_tools")
            },
        }
        raw_tool_data = tool_result.get("data", [])
        if isinstance(raw_tool_data, list):
            compact_tool_data = []
            for item in raw_tool_data[:8]:
                if not isinstance(item, dict):
                    continue
                file_result = item.get("result", {})
                if not isinstance(file_result, dict):
                    continue
                compact = {
                    "file": item.get("file", item.get("source_file", "")),
                    "query_matched": file_result.get("query_matched"),
                    "no_match": file_result.get("no_match"),
                    "match_count": file_result.get("match_count"),
                    "total_rows": file_result.get("total_rows"),
                    "applied_filters": file_result.get("applied_filters", [])[:6],
                    "matched_rows": file_result.get("matched_rows", [])[:3],
                    "candidate_values": self._compact_mapping(
                        file_result.get("candidate_values", {})
                    ) if isinstance(file_result.get("candidate_values"), dict) else {},
                    "aggregation_supported": file_result.get("aggregation_supported"),
                    "reason": self._compact_decision_text(file_result.get("reason", ""), 700),
                }
                feature_matches = file_result.get("feature_matches")
                if isinstance(feature_matches, list):
                    compact["feature_match_count"] = len(feature_matches)
                    compact["feature_match_samples"] = [
                        self._compact_feature(item) for item in feature_matches[:3]
                        if isinstance(item, dict)
                    ]
                    compact["feature_samples_omitted"] = len(feature_matches) > 3
                operation_result = file_result.get("result")
                if isinstance(operation_result, dict) and operation_result.get("operation") == "point_in_polygon":
                    matches = operation_result.get("matches", [])
                    compact["spatial_operation"] = "point_in_polygon"
                    compact["point"] = operation_result.get("point")
                    compact["match_count"] = operation_result.get("match_count")
                    compact["match_samples"] = [
                        self._compact_feature(match) for match in matches[:8]
                        if isinstance(match, dict)
                    ]
                    compact["matches_omitted"] = len(matches) > 8
                compact_tool_data.append(compact)
        elif isinstance(raw_tool_data, dict):
            compact_tool_data = self._compact_mapping(raw_tool_data)
        else:
            compact_tool_data = []
        raw_summary = result.get("summary", "")
        if isinstance(raw_summary, str):
            # Tool summaries can repeat the same schema gap once per returned
            # row. Preserve distinct statements and report repetition counts so
            # redundant prose does not consume JEV's decision context/output.
            compact_summary = re.sub(r"\s+", " ", raw_summary).strip()
            sentences = re.split(r"(?<=[.!?])\s+", compact_summary)
            unique_sentences = []
            sentence_counts = {}
            for sentence in sentences:
                if not sentence:
                    continue
                if sentence not in sentence_counts:
                    sentence_counts[sentence] = 0
                    unique_sentences.append(sentence)
                sentence_counts[sentence] += 1
            compact_summary = " ".join(unique_sentences)
            repeated = sum(count - 1 for count in sentence_counts.values())
            if repeated:
                compact_summary += f" [omitted {repeated} repeated summary sentences]"
            if compact_summary != raw_summary:
                context["branch_result"]["summary_tokens_total"] = count_tokens(raw_summary, self._decision_tokenizer())
                context["branch_result"]["summary_deduplicated_for_decision_context"] = True
            if count_tokens(compact_summary, self._decision_tokenizer()) > 2400:
                context["branch_result"]["summary_tokens_total"] = count_tokens(raw_summary, self._decision_tokenizer())
                context["branch_result"]["summary_truncated_for_decision_context"] = True
                compact_summary = prefix_by_tokens(compact_summary, 2400, tokenizer=self._decision_tokenizer())
            context["branch_result"]["summary"] = compact_summary
        gaps = context["branch_result"].get("evidence_gaps")
        if isinstance(gaps, list):
            context["branch_result"]["evidence_gaps"] = list(dict.fromkeys(gaps))
        raw_error = context["branch_result"].get("error")
        if isinstance(raw_error, str) and raw_error:
            compact_error = re.sub(r"\s+", " ", raw_error).strip()
            error_parts = re.split(r"(?<=[.!?])\s+", compact_error)
            compact_error = " ".join(dict.fromkeys(part for part in error_parts if part))
            if len(compact_error) < len(raw_error):
                context["branch_result"]["error_tokens_total"] = count_tokens(raw_error, self._decision_tokenizer())
                context["branch_result"]["error_deduplicated_for_decision_context"] = True
            if count_tokens(compact_error, self._decision_tokenizer()) > 1200:
                context["branch_result"]["error_tokens_total"] = count_tokens(raw_error, self._decision_tokenizer())
                context["branch_result"]["error_truncated_for_decision_context"] = True
                compact_error = prefix_by_tokens(compact_error, 1200, tokenizer=self._decision_tokenizer())
            context["branch_result"]["error"] = compact_error
        context["branch_result"]["structured_tool_evidence"] = compact_tool_data
        context["branch_result"]["source_outcomes"] = [
            {
                "source_node_id": item.get("source_node_id"),
                "source_sha256": item.get("source_sha256"),
                "complete": item.get("complete"),
                "stop_reason": item.get("stop_reason"),
                "verified_matches": len(item.get("evidence", [])),
                "overview_available": bool(item.get("file_overview")),
            }
            for item in tool_result.get("structure_search", [])
        ]
        payload = json.dumps(context, ensure_ascii=False, default=str)
        from ..llm_mode import QUERY_MODE
        payload_tokens = count_tokens(payload, self._decision_tokenizer())
        max_decision_tokens = int(os.getenv("CITY_JEV_MAX_DECISION_CONTEXT_TOKENS", "50000"))
        if QUERY_MODE.get() == "fast" and payload_tokens > max_decision_tokens:
            raise ValueError(
                f"JEV fast decision context remains above {max_decision_tokens} tokens after structured evidence compaction; "
                "the decision was stopped without truncating the full tool result."
            )
        route_schema = {"type": "string", "enum": [route["route_id"] for route in eligible_routes]}
        patch_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 300},
                "target": {"type": "string", "maxLength": 300},
                "modality": {"type": "string", "enum": ["text", "geo", "image"]},
                "expected_tool": {"type": "string", "enum": ["", "table", "geo", "document", "vision", "tabicl", "geosparql"]},
                "scope_hint": {"type": "string", "maxLength": 300},
            },
            "additionalProperties": False,
            "minProperties": 1,
        }
        empty_children = {"type": "array", "maxItems": 0, "items": {"type": "integer"}}
        # The free-form rationale was diagnostic only and caused long output
        # loops in the small JEV model. The decision needs only the route and
        # action fields; callers keep an empty reason for compatibility.
        common = {"selected_route_id": route_schema}

        def decision_variant(action: str, children: dict, node_patch: dict) -> dict:
            properties = {
                "action": {"const": action},
                **common,
                "children": children,
                "node_patch": node_patch,
            }
            return {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            }

        empty_patch = {"type": "object", "maxProperties": 0, "additionalProperties": False}
        variants = []
        if add_child_candidates:
            variants.append(decision_variant(
                "ADD_CHILD",
                {
                    "type": "array",
                    # Generate only a small candidate index. Embedding full
                    # query objects in a per-node XGrammar enum made schema
                    # compilation and constrained decoding grow with text size.
                    "items": {"type": "integer", "enum": list(range(len(add_child_candidates)))},
                    "minItems": 1,
                    "maxItems": 1,
                },
                empty_patch,
            ))
        variants.append(decision_variant("COMPLETE", empty_children, empty_patch))
        from ..llm_mode import is_component_removed
        may_prune = (
            not is_component_removed("pruning")
            and
            node.get("execution_policy", "always") == "conditional"
            and tool_status in {"no_match", "no_sources", "incomplete", "no_usable_prediction"}
            and not add_child_candidates
            and not any(route.get("child_ids") for route in eligible_routes)
        )
        if may_prune:
            variants.append(decision_variant("PRUNE", empty_children, empty_patch))
        variants.append(decision_variant("FAIL", empty_children, empty_patch))
        variants[-1]["properties"]["selected_route_id"] = {"const": "__UNRESOLVED__"}
        schema = {"oneOf": variants}
        pruning_instruction = (
            "PRUNE is unavailable in this ablation; retain every planned branch. "
            if is_component_removed("pruning") else
            "PRUNE is only available for a conditional unresolved branch with no planned continuation or candidate. "
        )
        fast_prompt = (
            "You are controlling one Query Tree branch. Select a route permitted for the actual tool_status, "
            "then choose one allowed action. COMPLETE preserves this node and runs the selected route's children. "
            "ADD_CHILD must select exactly one supplied evidence-grounded candidate by its zero-based list index in children. "
            "When structural_limits are present, treat depth, node count, and children per parent as hard maxima; "
            "do not add a child when the candidate list is empty, and do not fill unused capacity without evidence. "
            f"{pruning_instruction}A completed result with "
            "nonempty evidence must be COMPLETE. Never treat no_match, no_sources, or incomplete as success; "
            "never discard a useful result. If no declared route fits, choose FAIL. "
            "Return exactly the schema fields action, selected_route_id, children, and node_patch. "
            "Do not output a summary, answer, explanation, or any other key.\n"
            f"Context: {payload}\nOperation:"
        )
        report_prompt = (
            "You are selecting a route through a fully planned Query Tree.\n"
            "First choose the single selected_route_id from the routes permitted by the constrained output grammar. The grammar includes only routes whose declared tool_statuses contain this result status. Its child_ids are the complete preplanned conditional path for this result. Mandatory children run automatically on every route. Never invent a route.\n"
            "A no_match, no_sources, or incomplete status must use a route explicitly declared for that status; never reinterpret it as success. Use ADD_CHILD only for an additional investigation not already represented by its planned children.\n"
            "Then choose COMPLETE to preserve this investigation and follow the selected preplanned route.\n"
            "ADD_CHILD is available only when the output grammar provides evidence_grounded_follow_up_candidates. If available, choose exactly one listed candidate by its zero-based list index in children; do not write or alter its query. If the list is empty, ADD_CHILD is forbidden by the grammar.\n"
            "The candidates were proposed from this branch's evidence and checked against all existing Query Tree tasks. The rejected_duplicate_follow_up_candidates list records proposals that matched existing tasks; never recreate them with different wording.\n"
            "If an evidence gap is already represented by a planned conditional child or any existing task, choose the route that activates or preserves that task. Do not add a paraphrase of it.\n"
            "The other_existing_tree_queries list contains tasks already assigned elsewhere in this Query Tree; never add one of them again. Select its existing planned branch through a declared route, or choose FAIL if no declared route can express the needed action.\n"
            "For table results, inspect structured_tool_evidence. query_matched only means a row matched a filter; it does not by itself prove that the original question was answered. Read matched_rows and check that they contain the requested entity and the requested fact. If no returned row states the requested fact, select the declared unresolved route and activate its planned child. Never infer a direct answer from unrelated rows or from a non-empty match count.\n"
            f"{pruning_instruction}Never prune an always node or use pruning to hide missing evidence or a no-match result.\n"
            "The initial tree contains all known directions, while ADD_CHILD may add a genuinely new direction discovered from returned evidence and supplied as a candidate. Do not edit a query or choose an alternate retrieval route.\n"
            "If the result cannot be represented by any declared route, choose FAIL with selected_route_id=__UNRESOLVED__; this stops the request. Never guess a route.\n"
            "Every preplanned mandatory branch must run. Missing evidence or a no-match result selects its declared unresolved route or adds a focused child only when that gap is not already covered. Counts, exhaustive lists, and absence claims require complete coverage. Do not invent facts. "
            "Return one object conforming to the constrained JSON grammar. Use empty children and node_patch objects when not needed.\n"
            f"Decision context: {payload}\n"
            "Operation:"
        )
        prompt = fast_prompt if QUERY_MODE.get() == "fast" else report_prompt
        if llm_client is None:
            model = self._model_pool.get()
            try:
                raw = model.generate_json(prompt, schema=schema, max_new_tokens=192)
            finally:
                self._model_pool.put(model)
            actual_model_id = decision_model_id or self.model_id
        else:
            from ..llm_mode import invoke_llm
            response = invoke_llm(
                llm_client, prompt, max_tokens=192,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "query_tree_operation",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
            raw = response.content.strip() if hasattr(response, "content") else str(response).strip()
            actual_model_id = decision_model_id or str(
                getattr(llm_client, "model_name", type(llm_client).__name__)
            )
        try:
            decision = json.loads(raw)
        except Exception as exc:
            raise ValueError(f"Configured tree decision model returned invalid JSON: {raw!r}") from exc
        if not isinstance(decision, dict):
            raise TypeError("Query Tree decision must be a JSON object.")
        action = str(decision.get("action", "")).upper()
        if action == "FAIL":
            raise RuntimeError(
                f"Configured tree decision model could not map node {node.get('node_id')} result to a declared route: "
                f"{decision.get('reason', '')}"
            )
        if action not in {"ADD_CHILD", "COMPLETE", "PRUNE"}:
            raise ValueError(f"Tree decision model returned unsupported Query Tree action: {action!r}.")
        decision["action"] = action
        decision["reason"] = str(decision.get("reason", ""))
        selected_route_id = decision.get("selected_route_id")
        if selected_route_id not in {route["route_id"] for route in routes}:
            raise ValueError("Tree decision model selected a route outside the constrained route schema.")
        if action == "ADD_CHILD":
            children = decision.get("children")
            if not isinstance(children, list) or len(children) != 1:
                raise ValueError("ADD_CHILD decision requires a non-empty child list.")
            candidate_index = children[0]
            if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
                raise TypeError("ADD_CHILD must select a candidate by integer index.")
            if candidate_index < 0 or candidate_index >= len(add_child_candidates):
                raise ValueError(f"ADD_CHILD selected unavailable candidate index {candidate_index}.")
            # The model chooses the candidate; application code copies the
            # exact validated object so it cannot rewrite or invent a query.
            decision["children"] = [add_child_candidates[candidate_index]]
        if action == "PRUNE" and node.get("execution_policy", "always") != "conditional":
            raise ValueError("JEV cannot PRUNE a mandatory Query Tree node.")
        decision["decision_model"] = actual_model_id
        return decision

    def generate_json(self, *, prompt: str, schema: dict, max_new_tokens: int = 192) -> str:
        """Run a small structured judgment through the shared JEV model pool."""
        model = self._model_pool.get()
        try:
            return model.generate_json(prompt, schema=schema, max_new_tokens=max_new_tokens)
        finally:
            self._model_pool.put(model)

    def select_tool(self, *, prompt: str, allowed_tools: list[str]) -> str:
        """Select one registered tool with the same JEV model used for tree decisions."""
        choices = sorted({str(name).casefold() for name in allowed_tools if str(name).strip()})
        if not choices:
            raise ValueError("JEV tool selection requires at least one compatible tool.")
        schema = {
            "type": "object",
            "properties": {"tool": {"type": "string", "enum": choices}},
            "required": ["tool"],
            "additionalProperties": False,
        }
        raw = self.generate_json(
            prompt=prompt + "\nReturn only the schema-conforming tool choice.",
            schema=schema,
            max_new_tokens=48,
        )
        try:
            payload = json.loads(raw)
        except Exception as exc:
            raise ValueError(f"JEV returned invalid tool-selection JSON: {raw!r}") from exc
        if not isinstance(payload, dict) or set(payload) != {"tool"}:
            raise ValueError("JEV tool selection must contain only the tool field.")
        selected = str(payload["tool"]).casefold()
        if selected not in choices:
            raise ValueError(f"JEV selected a tool outside the compatible set: {selected!r}.")
        return selected

    def _compact_feature(self, feature: dict) -> dict:
        properties = feature.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}
        preferred = {
            "name", "name_en", "pln_area_n", "pln_area_c", "planning_area",
            "station_name", "stn_nam_de", "stop_id", "station_id", "line",
            "subzone_n", "region_n", "typ_cd_des", "rail_type",
        }
        compact_properties = {}
        for key, value in properties.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
            if normalized not in preferred:
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                compact_properties[str(key)] = prefix_by_tokens(
                    str(value), 200, tokenizer=self._decision_tokenizer(),
                ) if isinstance(value, str) else value
        return {
            "properties": compact_properties,
            "geometry_type": (feature.get("geometry") or {}).get("type")
            if isinstance(feature.get("geometry"), dict) else feature.get("geometry_type"),
        }

    def _compact_mapping(self, value: dict) -> dict:
        """Bound arbitrary tool dictionaries before they enter the small JEV model."""
        result = {}
        for key, item in list(value.items())[:64]:
            if key in {"geometry", "coordinates", "Description", "description", "feature_evidence"}:
                continue
            if isinstance(item, list):
                result[key] = [self._compact_feature(entry) if isinstance(entry, dict) and
                               ("geometry" in entry or "properties" in entry) else prefix_by_tokens(
                                   str(entry), 300, tokenizer=self._decision_tokenizer(),
                               )
                               for entry in item[:8]]
                if len(item) > 8:
                    result[f"{key}_omitted_count"] = len(item) - 8
            elif isinstance(item, dict):
                result[key] = self._compact_mapping(item)
            elif isinstance(item, str):
                result[key] = prefix_by_tokens(item, 500, tokenizer=self._decision_tokenizer())
            elif isinstance(item, (int, float, bool)) or item is None:
                result[key] = item
        return result

    def _compact_decision_text(self, value: Any, max_tokens: int = 1000) -> str:
        """Deduplicate repeated tool prose in the JEV-only decision context."""
        if not isinstance(value, str):
            return ""
        normalized = re.sub(r"\s+", " ", value).strip()
        parts = re.split(r"(?<=[.!?])\s+", normalized)
        unique = list(dict.fromkeys(part for part in parts if part))
        compacted = " ".join(unique)
        if count_tokens(compacted, self._decision_tokenizer()) > max_tokens:
            compacted = prefix_by_tokens(compacted, max_tokens, tokenizer=self._decision_tokenizer())
        return compacted

