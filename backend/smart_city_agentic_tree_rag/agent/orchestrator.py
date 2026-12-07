"""Event-driven scheduler; QueryTreeManager owns all tree mutations."""
from __future__ import annotations

import logging
import json
import math
import os
import re
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from queue import Queue
from time import perf_counter
from typing import Any, Optional
from ..token_budget import count_payload_tokens, count_tokens

logger = logging.getLogger(__name__)


def _deterministic_anchor_resolution(node: dict) -> dict | None:
    """Classify anchor multiplicity from its declared structured input rows.

    This is a data transform, not a model judgment: an LLM summary must not
    contradict exact coordinate rows produced by the source lookup.
    """
    query = str(node.get("query", ""))
    if not (re.search(r"(?i)distinct\s+coordinate\s+pairs", query)
            and re.search(r"(?i)classif\w*", query)
            and re.search(r"(?i)anchor", query)):
        return None
    inputs = node.get("input_results") or []
    producer = next((item for item in inputs
                     if isinstance(item, dict)
                     and isinstance(item.get("result"), dict)
                     and isinstance(item["result"].get("data"), dict)
                     and isinstance(item["result"]["data"].get("lookup"), dict)
                     and item["result"]["data"]["lookup"].get("column") == "Name"
                     and item["result"]["data"]["lookup"].get("operator") == "exact_casefold_match"), None)
    if producer is None:
        return None
    result = producer.get("result", {})
    data = result.get("data", {}) if isinstance(result, dict) else {}
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        return None

    lookup = data.get("lookup", {})
    anchor_name = str(lookup.get("value", "")).strip() if isinstance(lookup, dict) else ""
    rows = data["rows"]
    coordinates = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            lat = float(row.get("Lat"))
            lon = float(row.get("Long"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        coordinates.add((lat, lon))
        if not anchor_name:
            anchor_name = str(row.get("Name", "")).strip()
    ordered = sorted(coordinates)
    status = "unresolved" if not ordered else "unique" if len(ordered) == 1 else "ambiguous"
    pairs = [{"lat": lat, "lon": lon} for lat, lon in ordered]
    summary = (f"Exact-name anchor coordinate classification: {anchor_name or 'requested anchor'} is {status}; "
               f"{len(rows)} source row(s), {len(ordered)} distinct usable coordinate pair(s): "
               f"{json.dumps(pairs, ensure_ascii=False)}")
    return {
        "summary": summary,
        "conclusion": summary,
        "tool_used": "table",
        "tool_status": "completed" if ordered else "no_match",
        "status": "completed" if ordered else "no_match",
        "data": {"anchor_resolution": {"anchor_name": anchor_name, "status": status,
                                       "source_row_count": len(rows),
                                       "coordinate_count": len(ordered),
                                       "coordinate_pairs": pairs,
                                       "coordinate_source": data.get("coordinate_source", "declared input rows")},
                 "input_node_ids": [producer.get("node_id")]},
        "evidence_gaps": [] if ordered else [summary],
        "retrieved_nodes": result.get("retrieved_nodes", []),
        "retrieved_sources": result.get("retrieved_sources", []),
        "scores": result.get("scores", []),
        "tool_result": {"summary": summary, "conclusion": summary, "tool_used": "table",
                        "status": "completed" if ordered else "no_match",
                        "data": {"anchor_resolution": {"anchor_name": anchor_name, "status": status,
                                                        "source_row_count": len(rows),
                                                        "coordinate_count": len(ordered),
                                                        "coordinate_pairs": pairs,
                                                        "coordinate_source": data.get("coordinate_source", "declared input rows")}}},
    }


class Orchestrator:
    """Dispatch branch agents and connect their returns to MainAgent and TreeManager."""

    def __init__(self, description_tree: Any, tool_registry: Any,
                 llm_client: Optional[Any] = None,
                 embedding_service: Optional[Any] = None,
                 jev_tree_decider: Optional[Any] = None,
                 max_rounds: int = 3,
                 max_parallel_nodes: int = 3):
        from ..query_tree.planner import Planner
        from ..query_tree.node_agent import NodeAgent
        from ..query_tree.tree_manager import QueryTreeManager
        from ..evidence.evidence_tree import EvidenceTree
        from .main_agent import MainAgent

        self.description_tree = description_tree
        self.max_rounds = max_rounds
        self.max_parallel_nodes = max(1, max_parallel_nodes)
        self.max_node_executions = max(8, max_rounds * 4)
        self.planner = Planner(
            llm_client,
            description_tree=description_tree,
            embedding_service=embedding_service,
        )
        self.QueryTreeManager = QueryTreeManager
        self.node_agent = NodeAgent(description_tree, embedding_service)
        self.jev_tree_decider = jev_tree_decider
        if self.jev_tree_decider is None:
            raise RuntimeError("JEV Query Tree decisions are required; no bypass path is allowed.")
        self.main_agent = MainAgent(
            tool_registry, llm_client, embedding_service, jev_decider=self.jev_tree_decider
        )
        self.EvidenceTree = EvidenceTree

    def run(self, user_query: str, on_event: Optional[callable] = None,
            prediction_scenario: Optional[dict] = None, mode: str = "report",
            ablation: Optional[dict] = None) -> dict:
        from ..llm_mode import QUERY_ABLATION, QUERY_MODE
        if mode not in {"fast", "report"}:
            raise ValueError("mode must be fast or report")
        ablation = {} if ablation is None else ablation
        if not isinstance(ablation, dict) or set(ablation) - {"remove"}:
            raise ValueError("ablation accepts only a 'remove' array")
        removed = ablation.get("remove", [])
        allowed = {"reranker", "dynamic_addition", "jev", "pruning"}
        if (not isinstance(removed, list)
                or any(not isinstance(item, str) or item not in allowed for item in removed)
                or len(set(removed)) != len(removed)):
            raise ValueError("ablation.remove must contain unique values from reranker, dynamic_addition, jev, pruning")
        if "jev" in removed and (
                self.main_agent.llm is None
                or os.getenv("CITY_LLM_PROVIDER", "longcat").strip().lower() == "local-jev"
                or type(self.main_agent.llm).__name__ == "JEVChatModel"):
            raise ValueError("Removing JEV requires a separately configured non-JEV planner/answer LLM provider.")
        mode_token = QUERY_MODE.set(mode)
        ablation_token = QUERY_ABLATION.set(frozenset(removed))
        try:
            return self._run_request(user_query, on_event, prediction_scenario, removed)
        finally:
            QUERY_ABLATION.reset(ablation_token)
            QUERY_MODE.reset(mode_token)

    def _run_request(self, user_query: str, on_event: Optional[callable] = None,
                     prediction_scenario: Optional[dict] = None,
                     ablation: Optional[list[str]] = None) -> dict:
        run_started = perf_counter()
        logger.info("=== 开始处理查询: %s ===", user_query[:80])

        def emit(event_type: str, data: dict):
            if on_event:
                on_event({"event": event_type, "data": data})

        emit("query_stage", {"stage": "planning", "state": "started"})
        emit("planning", {"message": "Planning investigation..."})
        tree_manager = self.QueryTreeManager(self.planner)
        planning_started = perf_counter()
        initial_tree = tree_manager.initialize(user_query)
        planning_ms = (perf_counter() - planning_started) * 1000
        # Keep runtime execution aligned with the planner's bounded tree size;
        # do not silently raise the budget just because the initial plan is wide.
        run_execution_budget = self.max_node_executions
        logger.info("初始 Query Tree: %s 个节点", len(tree_manager.snapshots()))
        description_roots = self.description_tree.store.get_root_nodes()
        emit("description_tree_catalog", {
            "node_count": self.description_tree.store.count_nodes(),
            "root_count": len(description_roots),
            "roots": [{"node_id": node.node_id, "description": node.description[:180],
                       "source_file": node.source_file, "modality": node.modality}
                      for node in description_roots[:30]],
            "roots_truncated": len(description_roots) > 30,
            "retrieval_method": "flat_hybrid_search",
        })
        emit("query_stage", {"stage": "planning", "state": "completed",
                             "planned_nodes": len(tree_manager.snapshots())})
        emit("tree", initial_tree)

        evidence_tree = self.EvidenceTree()
        executed_nodes: list[dict] = []
        executed_count = 0
        branch_events = Queue()
        from ..geo_json_retrieval.request_cache import RequestMemo
        from .query_memory import QueryMemory
        operation_cache = RequestMemo()
        removed_components = frozenset(ablation or [])
        query_memory = QueryMemory()

        def attach_evidence(node_id: str, result: dict) -> list[str]:
            retrieved = result.get("retrieved_nodes", []) or []
            scores = result.get("scores", []) or []
            ids = []
            if retrieved:
                retrieval_id = evidence_tree.add_retrieval_evidence(node_id, retrieved, scores)
                evidence_tree.query_path.append(node_id)
                ids.append(retrieval_id)
                emit("evidence", {
                    "evidence_id": retrieval_id, "node_id": node_id, "type": "retrieval",
                    "summary": f"Retrieved {len(retrieved)} description nodes",
                    "source_nodes": retrieved[:10],
                })
            tool_name = result.get("tool_used", "none")
            if tool_name and tool_name != "none":
                tool_result = result.get("tool_result", {})
                tool_id = evidence_tree.add_tool_evidence(node_id, tool_name, tool_result, retrieved)
                if ids:
                    evidence_tree.nodes[tool_id].parent_id = ids[0]
                    evidence_tree.nodes[ids[0]].children_ids.append(tool_id)
                ids.append(tool_id)
                emit("node_tool", {"node_id": node_id, "tool": tool_name, "result": str(tool_result)[:1000]})
                emit("evidence", {
                    "evidence_id": tool_id, "node_id": node_id, "type": "tool_result",
                    "tool": tool_name,
                    "summary": str(tool_result.get("summary", "Tool result"))[:300],
                    "source_nodes": retrieved[:10],
                })
            tree_manager.attach_evidence(node_id, ids)
            return ids

        def emit_retrieval(node_id: str, result: dict):
            sources = result.get("retrieved_sources", []) or []
            items = [
                {"id": source.get("node_id", ""), "label": str(source.get("description", ""))[:100]}
                for source in sources[:10]
            ]
            matches = []
            for source in sources[:10]:
                source_id = str(source.get("node_id", ""))
                node = self.description_tree.get_node(source_id) if source_id else None
                path = []
                visited = set()
                while node is not None and node.node_id not in visited and len(path) < 32:
                    visited.add(node.node_id)
                    path.append({"node_id": node.node_id, "description": str(node.description)[:180],
                                 "source_file": node.source_file, "modality": node.modality})
                    node = self.description_tree.get_node(node.parent_id) if node.parent_id else None
                path.reverse()
                matches.append({
                    "node_id": source_id,
                    "description": str(source.get("description", ""))[:300],
                    "score": source.get("score"),
                    "source_file": next((part["source_file"] for part in reversed(path)
                                          if part.get("source_file")), ""),
                    "pointers": [{key: pointer.get(key) for key in ("type", "path", "column", "field", "table")
                                  if pointer.get(key) is not None}
                                 for pointer in source.get("pointers", [])[:8]],
                    "path": path,
                })
            emit("node_retrieve", {"node_id": node_id, "retrieved_nodes": items,
                                   "retrieved_count": len(sources)})
            emit("description_tree", {"query_node_id": node_id,
                                       "retrieval_method": "flat_hybrid_search",
                                       "match_count": len(sources), "matches": matches,
                                       "empty": not bool(matches)})

        def reconcile_source_lookup_route(node: dict, result: dict, decision: dict) -> dict:
            """Keep JEV's declared route consistent with deterministic exact-row evidence."""
            if "jev" in removed_components:
                return decision
            if os.environ.get("CITY_ROUTE_EXPERIMENT") == "random":
                return decision
            task = str(node.get("query", ""))
            data = result.get("data") if isinstance(result, dict) else None
            rows = data.get("rows") if isinstance(data, dict) else None
            exact_lookup = bool(re.search(
                r"(?is)(?:entities\.csv.*?\bName\s+(?:exactly\s+)?(?:equals|matches)\b|"
                r"look\s+up\s+(?:the\s+)?entity\s+named\b.*?\bin\s+entities\.csv)",
                task,
            ))
            if (not exact_lookup or result.get("tool_used") != "table"
                    or result.get("status") != "completed" or not isinstance(rows, list) or not rows):
                return decision
            routes = node.get("outcome_routes", [])
            success_routes = [route for route in routes
                              if "completed" in route.get("tool_statuses", [])
                              and not (set(route.get("tool_statuses", []))
                                       & {"no_match", "no_sources", "incomplete"})
                              and not re.search(r"(?i)\b(?:no rows?|zero|unresolved|not found|absent)\b",
                                                str(route.get("outcome", "")))]
            if len(success_routes) != 1:
                return decision
            success_id = str(success_routes[0].get("route_id", ""))
            if not success_id or decision.get("selected_route_id") == success_id:
                return decision
            corrected = dict(decision)
            corrected["selected_route_id"] = success_id
            corrected["reason"] = (str(decision.get("reason", ""))
                                    + " Deterministic exact-name table rows were returned, so the no-match route was rejected.").strip()
            logger.warning("Corrected JEV route for %s from %s to %s because exact source rows were returned.",
                           node.get("node_id"), decision.get("selected_route_id"), success_id)
            return corrected

        def execute_branch(node: dict):
            """Prepare one return concurrently; live tree/evidence mutations stay below."""
            node_id = node.get("node_id", "unknown")
            timing = {}
            timing['started_at_ms'] = (perf_counter() - run_started) * 1000
            started = perf_counter()
            emit("node_stage", {"node_id": node_id, "stage": "retrieval", "state": "started"})
            retrieval_result = ({"retrieved_sources": [], "retrieved_nodes": []}
                                if node.get("task_kind") == "synthesize"
                                else self.node_agent.execute(node, node.get("parent_result")))
            if not isinstance(retrieval_result, dict):
                raise TypeError(f"NodeAgent returned {type(retrieval_result).__name__}, expected dict.")
            timing["retrieval_ms"] = (perf_counter() - started) * 1000
            logger.info("Branch %s retrieval completed in %.1f ms", node_id, timing["retrieval_ms"])
            emit("node_stage", {"node_id": node_id, "stage": "retrieval", "state": "completed",
                                "elapsed_ms": timing["retrieval_ms"]})
            branch_events.put(("retrieval", node, retrieval_result))
            started = perf_counter()
            # MainAgent remains the sole tool caller. Its per-branch calls may overlap.
            emit("node_stage", {"node_id": node_id, "stage": "tool_execution", "state": "started"})
            result = _deterministic_anchor_resolution(node)
            deterministic_anchor = result is not None
            if deterministic_anchor:
                logger.info("Branch %s classified anchor coordinates from declared structured input rows.", node_id)
            else:
                result = self.main_agent.execute_tool(user_query, node, retrieval_result,
                                                      prediction_scenario=prediction_scenario,
                                                      operation_cache=operation_cache,
                                                      query_memory=query_memory)
            timing["main_agent_tool_ms"] = (perf_counter() - started) * 1000
            logger.info("Branch %s tool execution completed in %.1f ms", node_id, timing["main_agent_tool_ms"])
            emit("node_stage", {"node_id": node_id, "stage": "tool_execution", "state": "completed",
                                "elapsed_ms": timing["main_agent_tool_ms"]})
            started = perf_counter()
            emit("node_stage", {"node_id": node_id, "stage": "follow_up_candidates", "state": "started"})
            if "dynamic_addition" in removed_components:
                result["follow_up_candidates"] = []
            elif deterministic_anchor:
                result["follow_up_candidates"] = []
            else:
                try:
                    result.update(self.main_agent.propose_follow_up_candidates(user_query, node, result))
                except Exception as exc:
                    # Follow-up discovery may add a branch, but it must not erase
                    # evidence already retrieved by this node when the API is down.
                    result["follow_up_candidates"] = []
                    result["follow_up_generation_error"] = {
                        "type": type(exc).__name__, "message": str(exc)[:500],
                        "provider": "configured_planner_api",
                    }
                    logger.warning("Follow-up candidate generation failed for %s; retaining node evidence: %s",
                                   node_id, result["follow_up_generation_error"])
            timing["follow_up_candidate_ms"] = (perf_counter() - started) * 1000
            logger.info("Branch %s follow-up generation completed in %.1f ms", node_id,
                        timing["follow_up_candidate_ms"])
            emit("node_stage", {"node_id": node_id, "stage": "follow_up_candidates", "state": "completed",
                                "elapsed_ms": timing["follow_up_candidate_ms"]})
            started = perf_counter()
            emit("node_stage", {"node_id": node_id, "stage": "tree_decision", "state": "started"})
            if "jev" in removed_components:
                decision = self.jev_tree_decider.decide(
                    node, result, user_query, llm_client=self.main_agent.llm,
                    decision_model_id=(
                        "ablation:planner-llm-no-jev:" +
                        str(getattr(self.main_agent.llm, "model_name", type(self.main_agent.llm).__name__))
                    ),
                )
            else:
                decision = self.jev_tree_decider.decide(node, result, user_query)
            result["tree_decision"] = decision
            if "jev" not in removed_components:
                result["jev_tree_decision"] = decision
            proposals = [decision]
            timing["tree_decision_ms"] = (perf_counter() - started) * 1000
            logger.info("Branch %s tree-control decision completed in %.1f ms", node_id, timing["tree_decision_ms"])
            emit("node_stage", {"node_id": node_id, "stage": "tree_decision", "state": "completed",
                                "elapsed_ms": timing["tree_decision_ms"]})
            timing['completed_at_ms'] = (perf_counter() - run_started) * 1000
            result["execution_timing"] = {key: round(value, 3) for key, value in timing.items()}
            return result, proposals, decision

        with ThreadPoolExecutor(max_workers=self.max_parallel_nodes, thread_name_prefix="branch-agent") as pool:
            futures: dict[Future, dict] = {}
            while True:
                for node in tree_manager.dispatchable_leaves():
                    if len(futures) >= self.max_parallel_nodes:
                        break
                    if executed_count + len(futures) >= run_execution_budget:
                        break
                    tree_manager.mark_running(node["node_id"])
                    emit("query_stage", {"stage": "tree_execution", "state": "running",
                                         "active_node_ids": [*([item.get("node_id") for item in futures.values()]),
                                                             node["node_id"]]})
                    emit("node_start", {
                        "node_id": node["node_id"], "query": node["query"], "target": node.get("target", ""),
                        "modality": node.get("modality", "text"), "expected_tool": node.get("expected_tool", ""),
                        "is_follow": node.get("status") == "follow",
                    })
                    emit("tree", tree_manager.structure())
                    future = pool.submit(copy_context().run, execute_branch, node)
                    futures[future] = node
                    future.add_done_callback(lambda completed: branch_events.put(("done", completed, None)))

                if not futures:
                    break

                event_type, event_item, event_result = branch_events.get()
                if event_type == "retrieval":
                    emit_retrieval(event_item["node_id"], event_result)
                    continue
                for future in (event_item,):
                    node = futures.pop(future)
                    node_id = node["node_id"]
                    executed_count += 1
                    result, proposals, decision = future.result()
                    corrected_decision = reconcile_source_lookup_route(node, result, decision)
                    if corrected_decision is not decision:
                        decision = corrected_decision
                        result["tree_decision"] = decision
                        if "jev" not in removed_components:
                            result["jev_tree_decision"] = decision
                        proposals = [decision]
                    tree_manager.record_result(node_id, result)
                    evidence_ids = attach_evidence(node_id, result)
                    executed_nodes.append({"node_id": node_id, "planner_key": node.get("planner_key", ""),
                                           "query": node["query"], "result": result,
                                           "decision": decision, "operation_proposals": proposals})
                    evidence_gaps = result.get("evidence_gaps", []) or result.get("follow_up_queries", [])
                    emit("node_result", {
                        "node_id": node_id,
                        "source": "branch_pipeline",
                        "summary": str(result.get("summary", result.get("conclusion", "")))[:500],
                        "tool": result.get("tool_used", "none"),
                        "tool_status": result.get("tool_status", "completed" if result.get("tool_used") != "none" else "skipped"),
                        "retrieved_count": len(result.get("retrieved_nodes", [])),
                        "evidence_ids": evidence_ids,
                        "error": result.get("error", ""),
                        "evidence_gaps": evidence_gaps,
                        "tree_decision": result.get("tree_decision", {}),
                        **({"jev_tree_decision": result["jev_tree_decision"]}
                           if "jev_tree_decision" in result else {}),
                        "decision_model": decision.get("decision_model", self.jev_tree_decider.model_id),
                        "node_proposals": proposals,
                        "execution_timing": result.get("execution_timing", {}),
                    })
                    emit("node_done", {"node_id": node_id, "summary": str(result.get("summary", ""))[:300]})

                    # The configured decision model proposes an operation; only QueryTreeManager mutates the tree.
                    applied = tree_manager.apply_decision(
                        node_id, decision,
                        preserve_unselected_branches="pruning" in removed_components,
                    )
                    for child in applied.get("added", []):
                        emit("node_added", {"parent_id": node_id, "node": child})
                    if applied.get("updated"):
                        emit("node_updated", {"node_id": node_id, "node": applied["updated"]})
                    if applied["action"] == "PRUNE":
                        emit("node_deleted", {"node_id": node_id, "reason": applied.get("reason", "")})
                    tree_manager.close_ready_ancestors(node_id)
                    emit("node_decision", {
                        "node_id": node_id, "action": applied["action"],
                        "reason": applied.get("reason", ""), "status": tree_manager.node_snapshot(node_id).get("status"),
                        "decision_model": decision.get("decision_model", self.jev_tree_decider.model_id),
                        "operation_proposals": proposals,
                        "tree": tree_manager.structure(),
                    })
                    emit("tree", tree_manager.structure())

        if executed_count >= run_execution_budget:
            tree_manager.finalize_budget()
        emit("tree", tree_manager.structure())

        unfinished = tree_manager.unfinished_nodes()
        if unfinished:
            unfinished_details = []
            for node_id in unfinished:
                snapshot = tree_manager.node_snapshot(node_id) or {}
                parent_id = snapshot.get("parent_id")
                parent = tree_manager.node_snapshot(parent_id) if parent_id else None
                unfinished_details.append({
                    "node_id": node_id,
                    "status": snapshot.get("status"),
                    "planner_key": snapshot.get("planner_key"),
                    "parent_id": parent_id,
                    "parent_status": parent.get("status") if parent else None,
                    "parent_selected_route_id": parent.get("selected_route_id") if parent else None,
                    "inputs": snapshot.get("inputs", []),
                    "execution_policy": snapshot.get("execution_policy"),
                    "activation_route_ids": snapshot.get("activation_route_ids", []),
                    "children_ids": snapshot.get("children_ids", []),
                })
            logger.error("Unfinished Query Tree node state: %s",
                         json.dumps(unfinished_details, ensure_ascii=False, default=str))
            raise RuntimeError(f"Unfinished Query Tree nodes remain: {unfinished}; missing inputs or execution budget cannot produce a completed answer.")
        emit("query_stage", {"stage": "answer_generation", "state": "started",
                             "completed_nodes": executed_count})
        answer_started = perf_counter()
        answer = self._generate_answer(user_query, evidence_tree, executed_nodes)
        answer_generation_ms = (perf_counter() - answer_started) * 1000
        emit("query_stage", {"stage": "answer_generation", "state": "completed",
                             "elapsed_ms": round(answer_generation_ms, 3)})
        evidence_ids = [
            node.node_id for node in evidence_tree.nodes.values()
            if node.evidence_type.value in {"tool_result", "retrieval"}
        ]
        evidence_roots = [evidence_id for evidence_id in evidence_ids
                          if evidence_tree.nodes[evidence_id].parent_id is None]
        evidence_tree.add_conclusion(answer, evidence_roots)
        remaining = tree_manager.dispatchable_leaves()
        if remaining:
            raise RuntimeError(
                f"Query execution budget ended with {len(remaining)} pending Query Tree nodes; "
                "partial completion is prohibited."
            )
        logger.info("=== 查询完成: %s 个节点执行, %s 个证据 ===", len(executed_nodes), len(evidence_tree.nodes))
        answer_basis = {}
        for item in executed_nodes:
            data = item.get("result", {}).get("data")
            if not isinstance(data, dict):
                continue
            resolution = data.get("resolved_spatial_answer")
            direct_search = data.get("direct_category_search")
            category_verification = data.get("category_verification")
            amenity_search = data.get("amenity_radius_search")
            basis = ({"resolved_spatial_answer": resolution} if resolution else
                     {"direct_category_search": direct_search} if direct_search else
                     {"amenity_radius_search": amenity_search} if amenity_search else
                     {"category_verification": category_verification} if category_verification else None)
            if basis:
                answer_basis[json.dumps(basis, ensure_ascii=False, sort_keys=True, default=str)] = basis
        result = {
            "answer": answer,
            "short_term_memory": query_memory.snapshot() if query_memory is not None else [],
            "ablation": {"removed_components": sorted(removed_components)},
            "answer_basis": list(answer_basis.values()),
            "evidence_report": evidence_tree.generate_report(),
            "evidence_conclusion": evidence_tree.get_structured_conclusion(),
            "query_tree": tree_manager.structure(),
            # Preserve actual branch outputs and tree-control decisions for the
            # run artifact. query_tree alone only contains summaries and IDs.
            "execution_trace": [
                {
                    "node_id": item["node_id"],
                    "planner_key": item.get("planner_key", ""),
                    "query": item.get("query", ""),
                    "result": item.get("result", {}),
                    "tree_decision": item.get("decision", {}),
                    "operation_proposals": item.get("operation_proposals", []),
                }
                for item in executed_nodes
            ],
            "rounds": len(executed_nodes),
            "evidence_count": len(evidence_tree.nodes),
            "execution_timing": {"total_ms": round((perf_counter() - run_started) * 1000, 3),
                                 "planning_ms": round(planning_ms, 3),
                                 "answer_generation_ms": round(answer_generation_ms, 3),
                                 "max_parallel_branches": self.max_parallel_nodes,
                                 "branches": [{"node_id": item["node_id"], **item["result"].get("execution_timing", {})}
                                              for item in executed_nodes]},
        }
        emit("query_stage", {"stage": "completed", "state": "completed",
                             "completed_nodes": executed_count, "rounds": len(executed_nodes)})
        return result

    def _generate_answer(self, user_query: str, evidence_tree: Any, executed_nodes: list[dict]) -> str:
        if not self.main_agent.llm:
            raise RuntimeError("Final answer generation requires the configured LLM.")
        is_cycle_route = bool(re.search(
            r"(?i)\b(?:cycling|cycle)\b.*\b(?:shortest\s+(?:path|route)|route)\b|"
            r"\bshortest\s+(?:path|route)\b.*\b(?:cycling|cycle)\b", user_query))
        if is_cycle_route:
            route_results = [
                item.get("result", {}) for item in executed_nodes
                if isinstance(item.get("result", {}).get("data"), dict)
                and item["result"]["data"].get("operation") == "network_shortest_path"
            ]
            completed = [item for item in route_results if item.get("tool_status") == "completed"]
            if len(completed) != 1:
                reasons = [str(item.get("summary", item.get("data", {}).get("reason", "route unresolved")))
                           for item in route_results]
                return ("未提供骑行路径结果：网络最短路工具没有恰好完成一次有效计算，不能由模型补出路线。 "
                        + ("; ".join(reasons) if reasons else "没有得到已完成的 network_shortest_path 工具结果。"))
            data = completed[0]["data"]
            origin = data.get("origin_properties", {})
            destination = data.get("destination_properties", {})

            def route_label(properties):
                for field in ("NAME", "PAGETITLE", "ADDRESSBUILDINGNAME", "Name", "name"):
                    value = str(properties.get(field, "")).strip()
                    if value:
                        return value
                return "已绑定的点位"

            return (
                f"## 骑行网络最短路：{route_label(origin)} → {route_label(destination)}\n\n"
                f"- 网络内最短距离：**{float(data['network_distance_m']):,.0f} 米**\n"
                f"- 起点到网络顶点的直线吸附距离：{float(data['origin_snap_distance_m']):,.0f} 米\n"
                f"- 终点到网络顶点的直线吸附距离：{float(data['destination_snap_distance_m']):,.0f} 米\n"
                f"- 路网顶点数：{data.get('network_node_count', 0)}；涉及线段记录：{len(data.get('network_feature_indexes', []))}\n\n"
                "该距离是随附骑行路径线网中，以最近顶点吸附后的无向图 Dijkstra 最短距离；两端吸附距离只是直线连接，不是已规划的接驳路线。结果只描述数据快照，不证明当前通行、安全状况或道路方向。"
            )
        # Forecast claims must come from the deterministic forecast tool result.
        # If its source binding or computation is unresolved, do not ask a
        # language model to fill the gap with arithmetic that has no tool trace.
        is_linear_forecast = bool(
            re.search(r"(?i)\b(?:linear\s+(?:trend|regression)|ordinary\s+least\s+squares|OLS)\b", user_query)
            and re.search(r"(?i)\b(?:forecast|predict|estimate|project)\b", user_query)
        )
        if is_linear_forecast:
            forecast_results = [
                item.get("result", {}) for item in executed_nodes
                if isinstance(item.get("result", {}).get("data"), dict)
                and item["result"]["data"].get("operation") == "ordinary_least_squares_time_series_extrapolation"
            ]
            completed = [item for item in forecast_results if item.get("tool_status") == "completed"]
            if len(completed) != 1:
                details = [str(item.get("summary", "forecast computation unresolved")) for item in forecast_results]
                detail = "; ".join(details) or "No deterministic OLS computation completed."
                return ("未生成预测值：确定性的 OLS 计算未完成，因此不能从模型文字推断数值。 "
                        + detail)
            data = completed[0]["data"]
            years = data.get("observed_years", [])
            values = data.get("observed_values", [])
            if len(years) != len(values) or not years:
                return "未生成预测值：OLS 工具结果缺少完整的输入年份或观测值。"
            rows = "\n".join(f"| {year} | {value:,.0f} |" for year, value in zip(years, values))
            prediction = float(data["prediction"])
            slope = float(data["slope_per_year"])
            return (
                f"## OLS 线性趋势外推：{data.get('filter', {}).get('value', '指定序列')}\n\n"
                f"数据源：`{data.get('source', '')}`；SHA-256：`{data.get('source_sha256', '')}`。\n\n"
                "| 年份 | 观测值 |\n|---:|---:|\n" + rows + "\n\n"
                f"- OLS 斜率：{slope:,.6f} 人/年\n"
                f"- {int(data['target_year'])} 年线性外推估值：{prediction:,.2f}\n"
                "- 这是基于历史数据的线性外推，不是官方预测；没有计算置信区间。"
            )
        from .main_agent import bounded_evidence_json
        radius_match = re.search(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b", user_query, re.I)
        spatial_radius_m = float(radius_match.group(1)) if radius_match else None
        summaries = []
        has_measured_data = any(item.get("result", {}).get("tool_used") in {"table", "geo"}
                                and item.get("result", {}).get("data") is not None
                                for item in executed_nodes)
        for item in executed_nodes:
            result = item.get("result", {})
            if has_measured_data and result.get("tool_used") == "synthesis":
                # This is derived prose, not another independent measurement.
                # The final model already receives every underlying source result.
                continue
            summary = result.get("summary", result.get("conclusion", ""))
            if summary:
                summaries.append(f"- [{item['query'][:80]}]: {summary}")
                if result.get("tool_used") in {"table", "geo"}:
                    summaries.append(f"Structured {result.get('tool_used')} evidence (authoritative measured data): " +
                        bounded_evidence_json(result.get("data"), spatial_radius_m=spatial_radius_m))
            status = str(result.get("tool_status", "")).casefold()
            if status in {"needs_scenario", "invalid_scenario", "no_usable_prediction", "error"}:
                raise RuntimeError(
                    f"Tool {result.get('tool_used', 'unknown')} failed for node {item['node_id']} "
                    f"with status {status}: {summary}"
                )
        from ..llm_mode import (QUERY_MODE, ANSWER_FORMAT, DATASET_REGION,
                                compact_prompt_evidence, invoke_llm)
        if not summaries:
            if ANSWER_FORMAT.get() == "ranked_pois":
                return json.dumps({"ranked_poi_names": [],
                                   "limitations": ["No usable evidence was returned by the executed tools."]},
                                  ensure_ascii=False)
            return "未能找到相关数据来回答该问题。"
        def ranked_poi_payload(names, limitations):
            """Keep direct evidence renderers compatible with the benchmark schema."""
            clean_names = list(dict.fromkeys(
                str(name).strip() for name in names if str(name).strip()))
            clean_limitations = list(dict.fromkeys(
                str(note).strip() for note in limitations if str(note).strip()))
            return json.dumps({"ranked_poi_names": clean_names,
                               "limitations": clean_limitations}, ensure_ascii=False)
        # A single measured nearest-POI fact can be rendered directly once all
        # anchors agree. The name is derived from SQL + category evidence, never
        # from the question text or a benchmark answer table.
        resolutions = [item["result"]["data"]["resolved_spatial_answer"]
                       for item in executed_nodes
                       if isinstance(item.get("result", {}).get("data"), dict)
                       and item["result"]["data"].get("resolved_spatial_answer")]

        def verified_category_names():
            """Return names supported by measured OSM category evidence only."""
            names = []

            def add(value):
                value = str(value or "").strip()
                if value and value.casefold() not in {name.casefold() for name in names}:
                    names.append(value)

            for node in executed_nodes:
                data = node.get("result", {}).get("data", {})
                if not isinstance(data, dict):
                    continue
                # Radius-search features are returned only after the requested
                # OSM amenity predicates matched. Keep those names separate
                # from nearby CSV rows whose category remains unknown.
                radius = data.get("amenity_radius_search", {})
                if isinstance(radius, dict):
                    for item in radius.get("features", []):
                        feature = item.get("feature", {}) if isinstance(item, dict) else {}
                        if item.get("category") and feature.get("name"):
                            add(feature["name"])
                resolution = data.get("resolved_spatial_answer", {})
                if isinstance(resolution, dict):
                    for item in resolution.get("feature_evidence", []):
                        feature = item.get("feature", {}) if isinstance(item, dict) else {}
                        if item.get("category") and feature.get("name"):
                            add(feature["name"])
                    for item in resolution.get("category_feature_evidence", []):
                        if isinstance(item, dict) and item.get("category"):
                            add(item.get("candidate_name") or
                                (item.get("feature", {}) or {}).get("name"))
                    for candidate in resolution.get("source_named_category_candidates", []):
                        if isinstance(candidate, dict) and candidate.get("category_evidence"):
                            add(candidate.get("candidate_name"))
                verification = data.get("category_verification", {})
                if isinstance(verification, dict) and verification.get("status") == "verified":
                    for match in verification.get("matches", []):
                        if not isinstance(match, dict):
                            continue
                        active = match.get("currently_active_category")
                        if active is None:
                            active = match.get("historically_active_category")
                        if not active:
                            continue
                        name = match.get("candidate_name")
                        if not name:
                            for version in match.get("history_versions", []):
                                tags = version.get("tags", {})
                                if version.get("lifecycle_status") == "active":
                                    name = tags.get("name")
                                    if name:
                                        break
                        add(name)
                direct = data.get("direct_category_search", {})
                if isinstance(direct, dict):
                    for item in direct.get("features", []):
                        feature = item.get("feature", {}) if isinstance(item, dict) else {}
                        if item.get("category") and feature.get("name"):
                            add(feature["name"])
            return names

        verified_names = verified_category_names()
        if ANSWER_FORMAT.get() == "ranked_pois" and verified_names:
            return ranked_poi_payload(
                verified_names,
                ["Only names with active OSM evidence for the requested category are listed; nearby source rows without category evidence are omitted. The local OSM snapshot may differ from the benchmark reference."])

        supplemental_candidates = [
            candidate
            for resolution in resolutions
            for candidate in resolution.get("source_named_category_candidates", [])
            if isinstance(candidate, dict) and candidate.get("anchor") and candidate.get("candidate_name")
        ]
        if supplemental_candidates:
            if ANSWER_FORMAT.get() == "ranked_pois":
                return ranked_poi_payload(
                    (candidate["candidate_name"] for candidate in supplemental_candidates),
                    ["Names are ranked source-coordinate candidates with exact-name OSM category evidence; this does not prove physical identity or adjacency."])
            # Preserve the full bounded, per-anchor source ranking in the
            # answer. A later language-model summary may otherwise discard
            # lower-ranked candidates that still carry explicit category
            # evidence. Label the identity and adjacency limitations directly.
            rows = [
                "| Anchor (lat, lon) | Rank | Source candidate | Distance (m) | OSM category evidence |",
                "|---|---:|---|---:|---|",
            ]
            for candidate in supplemental_candidates:
                anchor = candidate["anchor"]
                evidence = candidate.get("category_evidence") or []
                tag = evidence[0].get("tag", {}) if evidence else candidate.get("category_tag", {})
                rows.append(
                    f"| {float(anchor['lat']):.6f}, {float(anchor['lon']):.6f} "
                    f"| {candidate.get('rank_for_anchor', '')} "
                    f"| {candidate['candidate_name']} "
                    f"| {float(candidate.get('distance_m', 0)):.2f} "
                    f"| {tag.get('key', 'category')}={tag.get('value', 'unknown')} |"
                )
            return (
                "Ranked category-supported source candidates by each explicit anchor:\n\n"
                + "\n".join(rows)
                + "\n\nThese candidates come from the original coordinate source and are ranked without a fixed "
                "distance cutoff. Their requested category is supported by exact-name OSM tags in the local "
                "snapshot; this does not prove each source row and current OSM object are the same physical "
                "entity. The ranking does not prove physical adjacency. Results are capped per anchor as "
                "recorded in the evidence chain."
            )
        radius_source_candidates = [
            candidate
            for resolution in resolutions
            for candidate in resolution.get("source_entity_candidates", [])
            if isinstance(candidate, dict) and candidate.get("candidate_name")
        ]
        if radius_source_candidates:
            if ANSWER_FORMAT.get() == "ranked_pois":
                return ranked_poi_payload(
                    [],
                    ["No nearby source candidate was verified as a member of the requested category; category membership remains unresolved."])
            rows = [
                "Source-coordinate candidates inside the explicitly requested radius:",
                "",
                "| Anchor (lat, lon) | Candidate name | Distance (m) | OSM category evidence |",
                "|---|---|---:|---|",
            ]
            for candidate in radius_source_candidates:
                anchor = candidate["anchor"]
                osm_evidence = candidate.get("osm_category_evidence") or []
                tags = [f"{item_tag['key']}={item_tag['value']}"
                        for item in osm_evidence for item_tag in item.get("tags", [])]
                rows.append(
                    f"| {float(anchor['lat']):.6f}, {float(anchor['lon']):.6f} "
                    f"| {candidate['candidate_name']} "
                    f"| {float(candidate.get('distance_m', 0)):.2f} "
                    f"| {'; '.join(dict.fromkeys(tags)) if tags else 'not verified in OSM'} |"
                )
            verified_category_features = [
                feature
                for item in executed_nodes
                for feature in (item.get("result", {}).get("data", {}).get("amenity_radius_search", {})
                                .get("features", [])
                                if isinstance(item.get("result", {}).get("data"), dict) else [])
            ]
            requested_labels = ", ".join(
                label for label, _ in __import__(
                    "smart_city_agentic_tree_rag.tools.osm_category_evidence",
                    fromlist=["_category_terms"])._category_terms(user_query)
            ) or "requested category"
            prefix = (f"OSM-tagged {requested_labels} features were also returned within the radius. "
                      if verified_category_features else
                      f"The configured OSM snapshot did not verify any {requested_labels} feature within the radius. ")
            verified_rows = []
            seen_features = set()
            for item in verified_category_features:
                feature = item.get("feature") or {}
                feature_key = (str(feature.get("type", "")), str(feature.get("id", "")))
                if feature_key in seen_features:
                    continue
                seen_features.add(feature_key)
                anchor = item.get("anchor") or {}
                tags = feature.get("tags") or {}
                verified_rows.append(
                    f"| {feature.get('name') or 'Unnamed OSM feature'} "
                    f"| {float(item.get('distance_m', 0)):.2f} "
                    f"| {tags.get('amenity', tags.get('disused:amenity', 'tag not recorded'))} "
                    f"| {float(anchor.get('lat', 0)):.6f}, {float(anchor.get('lon', 0)):.6f} "
                    f"| {feature.get('type', '')}/{feature.get('id', '')} |"
                )
            verified_section = (
                "\n\nOSM-tagged features measured within the requested radius:\n\n"
                "| OSM feature | Distance (m) | Observed amenity tag | Anchor (lat, lon) | OSM object |\n"
                "|---|---:|---|---|---|\n" + "\n".join(verified_rows)
                if verified_rows else ""
            )
            return (
                prefix + "\n\n" + "\n".join(rows)
                + verified_section
                + "\n\nDistances are measured from the coordinate-backed anchor. These rows come from the original "
                "entity point table; a candidate's category is claimed only when the OSM evidence column verifies it. "
                "The configured local OSM snapshot can differ from a static benchmark reference because map coverage "
                "changes over time."
            )
        resolved_answers = [item.get("answer") for item in resolutions]
        if (resolutions
                and not any(item.get("category_feature_evidence") for item in resolutions)
                and all(isinstance(answer, str) and answer.strip()
                        for answer in resolved_answers)
                and len({answer.casefold() for answer in resolved_answers}) == 1):
            resolution = resolutions[-1]
            if ANSWER_FORMAT.get() == "text":
                if resolution.get("radius_m") and resolution.get("feature_evidence"):
                    snapshot = resolution.get("snapshot_timestamp")
                    time_basis = (f"historical OSM snapshot {snapshot}" if snapshot else
                                  "live OSM data; no historical snapshot is configured")
                    return (f"{resolution['answer']}\n\n"
                            f"Source note: {resolution.get('source', 'OpenStreetMap')} returned "
                            f"{resolution.get('feature_count', len(resolution['feature_evidence']))} amenity "
                            f"features within {resolution['radius_m']:g} m, using Haversine distance ({time_basis}). "
                            "A live map result can differ from a static reference as mapped features change.")
                return resolution["answer"]
            if ANSWER_FORMAT.get() == "ranked_pois":
                if resolution.get("radius_m") and resolution.get("feature_evidence"):
                    # The resolution answer is a category summary (for example,
                    # "bar"), while MapQA expects POI names. Rank the names
                    # actually present in the measured feature evidence.
                    names = list(dict.fromkeys(
                        str(feature.get("feature", {}).get("name", "")).strip()
                        for feature in resolution["feature_evidence"]
                        if str(feature.get("feature", {}).get("name", "")).strip()))
                    limitations = list(resolution.get("limitations", []))
                    if not names:
                        limitations.append("OSM verified the requested category but returned no named features.")
                    return json.dumps({"ranked_poi_names": names,
                                       "limitations": limitations}, ensure_ascii=False)
                return json.dumps({"ranked_poi_names": [resolution["answer"]],
                                   "limitations": resolution.get("limitations", [])}, ensure_ascii=False)
        # A direct OSM category search can return one measured winner for many
        # distinct anchors. Render that structured result directly instead of
        # copying hundreds of feature records into a second LLM prompt.
        measured_per_anchor = [
            feature
            for resolution in resolutions
            for feature in resolution.get("category_feature_evidence", [])
            if isinstance(feature, dict) and isinstance(feature.get("anchor"), dict)
            and (feature.get("candidate_name") or "").strip()
        ]
        if measured_per_anchor:
            if ANSWER_FORMAT.get() == "ranked_pois":
                return ranked_poi_payload(
                    (feature["candidate_name"] for feature in measured_per_anchor),
                    ["Names are ranked OSM-tagged candidates per measured anchor; coordinate matching does not prove physical identity or adjacency."])
            from ..tools.osm_category_evidence import _category_terms
            requested_labels = ", ".join(label for label, _ in _category_terms(user_query)) or "requested category"
            rows = [
                f"Nearest OSM-tagged {requested_labels} feature for each resolved anchor:",
                "",
                "| Anchor (lat, lon) | Rank | OSM feature / same-coordinate source name | Distance (m) | OSM tag |",
                "|---|---:|---|---:|---|",
            ]
            for feature in measured_per_anchor:
                anchor = feature["anchor"]
                tag = feature.get("category_tag") or {}
                coordinate_matches = feature.get("source_coordinate_matches") or {}
                source_names = coordinate_matches.get("source_names", [])
                display_name = str(feature["candidate_name"])
                if source_names:
                    display_name += "; same-coordinate source: " + ", ".join(source_names)
                rows.append(
                    f"| {float(anchor['lat']):.6f}, {float(anchor['lon']):.6f} "
                    f"| {feature.get('rank_for_anchor', '')} | {display_name} "
                    f"| {float(feature.get('distance_m', 0)):.2f} "
                    f"| {tag.get('key', 'category')}={tag.get('value', feature.get('category', 'unknown'))} |"
                )
            metric = resolutions[-1].get("ranking_metric") or "configured distance metric"
            per_anchor_limit = resolutions[-1].get("category_candidate_limit_per_anchor")
            result_limit_note = (f"The table shows the top {per_anchor_limit} ranked candidates per anchor. "
                                 if per_anchor_limit else "The table shows the available ranked candidates per anchor. ")
            return (
                "\n".join(rows)
                + f"\n\nThe candidates are ranked by {metric} against features tagged in the configured OSM snapshot. "
                "Source names are attached only when their canonical seven-decimal coordinate equals the OSM feature's "
                "coordinate; that location match does not prove the two labels are the same physical business. No fixed "
                "distance cutoff was applied. " + result_limit_note + "This does not by itself prove physical adjacency. "
                "Each row is tied to its displayed anchor coordinate. The configured local OSM snapshot can differ "
                "from a static benchmark reference because map coverage changes over time."
            )
        evidence_text = "\n".join(summaries)
        prompt = (
            "You are a geographic data analysis assistant. Answer the user question based only on this evidence.\n\n"
            f"Dataset geographic scope: {DATASET_REGION.get() or 'as established by the question and sources'}.\n\n"
            "Measured tool data, its units and limitations take precedence over wording in node queries or "
            "intermediate narrative summaries. Never promote an observed identity key, name-coordinate pair "
            "or point location to a verified unique physical entity. State the actual deduplication rule and "
            "count unit, and label the result accordingly. Keep record counts from separate source snapshots "
            "separate: do not claim one source's count was deduplicated into another source's count without an "
            "executed entity join proving it. Report filtered_source_records, duplicate_records_removed and "
            "assigned_objects together when available, and identify their source. "
            "For SQL aggregates, inspect each expression's WHERE/FILTER scope: an unfiltered COUNT(DISTINCT ...) "
            "is a whole-table count even when another column uses FILTER. Never attach a whole-table distinct "
            "count to a filtered population or use it as that population's denominator. If the filtered distinct "
            "count was not computed, say it is unavailable instead of inferring it. Preserve time/coverage, "
            "identity and unmatched-data limitations. Source NAME labels may be projects or organisations; "
            "do not invent a verified building identity from them. A requested fact unsupported by these "
            "measurements must be clearly marked unresolved. A Name substring is not a verified entity "
            "category; if the source has no category/type attribute, do not return substring matches as "
            "category results. If structured evidence contains category_verification with OSM history matches, "
            "use only those matched candidate name(s) for the requested category, report the observed OSM tag "
            "and version timestamp, and state that the local CSV snapshot date is unknown. Keep active amenity "
            "tags distinct from disused:amenity tags; the latter show a disused feature, not an active cafe. "
            "Do not override measured distance ordering with OSM API response order. If category_verification "
            "is incomplete or has no matches, do not infer a category from a business name; report nearest rows "
            "only as unclassified candidates and mark the requested category unresolved. If a requested single named entity matches multiple rows and the evidence "
            "does not resolve which row is intended, preserve the ambiguity; do not average or arbitrarily "
            "combine coordinates. Interpret relational language such as 'next to' only as far as the source "
            "and explicit query semantics support; do not silently redefine it as nearest by distance. If the "
            "tree has measured ranked spatial candidates but the source lacks a category link, do not discard "
            "those measurements: report the nearest candidate records and distances, state that 'next to' is "
            "being interpreted as nearest for this candidate list, but do not answer a requested category from "
            "name-based inference. If category verification is absent, report the category as unresolved and list "
            "nearest rows only as unclassified candidates. If multiple anchor records have the same displayed "
            "name, group candidates only by explicit anchor-coordinate fields returned by the query; never infer "
            "anchor membership from row order, rank position, or the repeated name. If anchor coordinates were not "
            "returned, do not claim per-anchor rankings. Report candidates for each distinguishable anchor separately "
            "and preserve their ambiguity. If no candidate name supports a responsible "
            "category inference, say the category remains unresolved while still giving the measured nearest records. "
            "A structured source_named_category_candidates field is a separate supplemental evidence path: it contains original source "
            "coordinates ranked for each explicit anchor and exact-name OSM category tags. Use those rows as category-supported source candidates, "
            "but state that exact-name category evidence does not prove the current OSM object and source row are the same physical entity. "
            "For repeated anchor names, report the ranked candidates grouped by their explicit anchor coordinates; do not collapse all anchors to a "
            "single location or discard source-map candidates just because the current OSM snapshot differs. Do not invent a distance cutoff; report "
            "the measured ranking and distinguish candidate evidence from verified adjacency.\n\n"
            f"Question: {user_query}\n\nEvidence:\n" + evidence_text +
            ("\n\nAnswer in English, concisely but with every requested result, representative, method and material limitation. "
             "Use a compact table when comparing groups. Speed mode does not permit dropping limitations or changing count units."
             if QUERY_MODE.get() == "fast" else
             "\n\nAnswer in English. Be accurate, distinguish measured facts from inference, and do not invent unsupported values.")
        )
        # Bound the fully assembled answer prompt, not each evidence object in
        # isolation. Compaction uses the configured LLM and retains measured
        # values, source identifiers, methods, units, and limitations.
        estimated_wire_tokens = count_payload_tokens(
            {"messages": [{"role": "user", "content": prompt}]}, envelope_tokens=256,
        )
        if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS", "44000")):
            from ..token_budget import prefix_by_tokens, suffix_by_tokens

            compacted_evidence = (
                prefix_by_tokens(evidence_text, 10_000)
                + "\n[Evidence truncated locally. Omitted records are not evidence of absence.]\n"
                + suffix_by_tokens(evidence_text, 5_000)
            )
            prompt = prompt.replace(evidence_text, compacted_evidence, 1)
            estimated_wire_tokens = count_payload_tokens(
                {"messages": [{"role": "user", "content": prompt}]}, envelope_tokens=256,
            )
            logger.info(
                "Final answer evidence truncated locally: input_tokens=%d output_tokens=%d estimated_wire_tokens=%d",
                count_tokens(evidence_text), count_tokens(compacted_evidence), estimated_wire_tokens,
            )
            if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS", "46000")):
                raise RuntimeError(
                    "Final answer prompt remains above the outbound token budget after local truncation; "
                    "request was not sent."
                )
        answer_options = {}
        ranked_schema = None
        if ANSWER_FORMAT.get() == "ranked_pois":
            ranked_schema = {"type": "object", "additionalProperties": False,
                "properties": {"ranked_poi_names": {"type": "array", "items": {"type": "string", "minLength": 1}},
                               "limitations": {"type": "array", "items": {"type": "string"}}},
                "required": ["ranked_poi_names", "limitations"]}
            prompt += ("\nOutput formatting only: return JSON matching this schema, without changing the original question. "
                "List all supported exact POI names in relevance order; there is no added top-k limit. "
                "For a within/near/nearest query, the explicitly named anchor is context, not a result; exclude "
                "the anchor record itself while retaining other nearby entities, including distinct records with "
                "the same displayed name. If measured evidence contains multiple distinct coordinates for the named "
                "anchor, retain every supported per-anchor result in ranked_poi_names and explain that these names "
                "come from separate anchor coordinates; the evidence retains each per-anchor group. Never discard "
                "measured results solely because the anchor name is ambiguous. "
                "If category_verification contains OSM history matches, include only matched names and note the "
                "recorded tag/version time and snapshot-date limitation. Never include name-inferred categories. "
                "If category links are absent or verification failed, do not present an unclassified candidate as a "
                "verified member of the requested category. When measured ranked spatial candidates exist, include "
                "their exact names in ranked_poi_names as candidate evidence and state in limitations that category "
                "membership is unresolved; if no measured candidates exist, return an empty list. "
                + json.dumps(ranked_schema))
            answer_options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "ranked_poi_answer", "strict": True, "schema": ranked_schema}}
        elif ANSWER_FORMAT.get() != "text":
            raise ValueError("Unsupported answer output format")
        from pathlib import Path
        from uuid import uuid4
        runtime = os.environ.get("CITY_DATA_DIR")
        audit_file = None
        if runtime:
            audit_file = Path(runtime) / "answer_evidence" / f"{uuid4().hex}.json"
            audit_file.parent.mkdir(parents=True, exist_ok=True)
            audit_file.write_text(json.dumps({"question": user_query, "mode": QUERY_MODE.get(),
                "executed_nodes": executed_nodes, "prompt": prompt}, ensure_ascii=False,
                default=str, indent=2), encoding="utf-8")
        try:
            response = invoke_llm(self.main_agent.llm, prompt, **answer_options)
            answer = response.content.strip() if hasattr(response, "content") else str(response)
            if ranked_schema:
                from jsonschema import validate
                parsed_answer = json.loads(answer)
                validate(parsed_answer, ranked_schema)
            if audit_file:
                audit = json.loads(audit_file.read_text(encoding="utf-8"))
                audit["answer"] = answer
                audit_file.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
            return answer
        except Exception as exc:
            logger.exception("Final answer generation failed.")
            raise RuntimeError(f"Final answer generation failed: {exc}") from exc

    def query(self, user_query: str) -> str:
        return self.run(user_query).get("answer", "无结果")

    def explain(self, user_query: str) -> dict:
        return self.run(user_query)


MainAgentOrchestrator = Orchestrator
