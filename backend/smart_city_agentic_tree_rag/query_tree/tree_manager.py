"""Sole owner of Query Tree state and mutations.

Agents exchange immutable node snapshots and proposed operations. JEV proposes
tree operations; only this class creates, updates, completes, or prunes nodes.
"""
from __future__ import annotations

from typing import Any

from .query_tree import NodeStatus, QueryTree


TERMINAL = (NodeStatus.COMPLETE, NodeStatus.PRUNED, NodeStatus.DELETED)


class QueryTreeManager:
    def __init__(self, planner: Any):
        self._planner = planner
        self._tree: QueryTree | None = None

    def initialize(self, user_query: str) -> dict:
        self._tree = self._planner.plan(user_query)
        return self.structure()

    def structure(self) -> dict:
        return self._require_tree().get_tree_structure()

    def node_snapshot(self, node_id: str) -> dict | None:
        node = self._require_tree().get_node(node_id)
        if node is None:
            return None
        return {
            "node_id": node.node_id,
            "query": node.query,
            "target": node.target,
            "modality": node.modality,
            "expected_tool": node.expected_tool,
            "task_kind": node.metadata.get("task_kind", "retrieve"),
            "inputs": node.metadata.get("inputs", []),
            "status": node.status.value,
            "result_summary": QueryTree._summarize_result(node.result),
            "tree_decision": node.metadata.get("tree_decision", ""),
            "decision_reason": node.metadata.get("decision_reason", ""),
            "parent_id": node.parent_id,
            "children_ids": list(node.children_ids),
            "depth": node.depth,
            "scope_hint": node.metadata.get("scope_hint", ""),
            "execution_policy": node.metadata.get("execution_policy", "always"),
            "activation_condition": node.metadata.get("activation_condition", ""),
            "activation_route_ids": node.metadata.get("activation_route_ids", []),
            "possible_outcomes": node.metadata.get("possible_outcomes", []),
            "outcome_routes": node.metadata.get("outcome_routes", []),
            "children": [self.node_snapshot(child_id) for child_id in node.children_ids],
        }

    def snapshots(self) -> list[dict]:
        tree = self._require_tree()
        return [self.node_snapshot(node_id) for node_id in tree.nodes]

    def dispatchable_leaves(self) -> list[dict]:
        """Return every activated node; activated nodes may have planned children."""
        tree = self._require_tree()
        ready = []
        by_key = {item.metadata.get("planner_key"): item for item in tree.nodes.values()}
        for node in tree.nodes.values():
            if node.node_id == tree.root_id or node.status not in (NodeStatus.PENDING, NodeStatus.FOLLOW):
                continue
            parent_id = node.parent_id
            blocked = False
            while parent_id:
                parent = tree.get_node(parent_id)
                if parent is None or parent.status in (NodeStatus.PRUNED, NodeStatus.DELETED):
                    blocked = True
                    break
                parent_id = parent.parent_id
            if not blocked:
                input_results = []
                for key in node.metadata.get("inputs", []):
                    producer = by_key.get(key)
                    if producer is None:
                        raise ValueError(f"Missing declared producer {key}.")
                    if producer.status in (NodeStatus.PRUNED, NodeStatus.DELETED):
                        tree.prune_node(
                            node.node_id,
                            f"Required input {key!r} was not produced because its IF branch was not selected.",
                        )
                        blocked = True
                        break
                    if producer.result is None:
                        blocked = True
                        break
                    input_results.append({"node_id": producer.node_id, "planner_key": key,
                                          "query": producer.query, "result": producer.result})
                if blocked:
                    continue
                snapshot = self.node_snapshot(node.node_id)
                snapshot["input_results"] = input_results
                parent = tree.get_node(node.parent_id) if node.parent_id else None
                snapshot["parent_result"] = parent.result if parent else None
                ancestor_results = []
                ancestor = parent
                while ancestor is not None:
                    if ancestor.result is not None:
                        ancestor_results.append({
                            "node_id": ancestor.node_id,
                            "planner_key": ancestor.metadata.get("planner_key"),
                            "query": ancestor.query,
                            "result": ancestor.result,
                        })
                    ancestor = self._require_tree().get_node(ancestor.parent_id) if ancestor.parent_id else None
                snapshot["ancestor_results"] = ancestor_results
                snapshot["existing_tree_queries"] = [
                    {"node_id": item.node_id, "query": item.query, "depth": item.depth,
                     "status": item.status.value}
                    for item in tree.nodes.values()
                    if item.node_id not in {tree.root_id, node.node_id}
                ]
                ready.append(snapshot)
        return ready

    def unfinished_nodes(self) -> list[str]:
        tree = self._require_tree()
        return [node.node_id for node in tree.nodes.values()
                if node.node_id != tree.root_id and node.status not in TERMINAL]

    def mark_running(self, node_id: str) -> None:
        node = self._require_tree().get_node(node_id)
        if node is None:
            raise KeyError(f"Cannot mark missing Query Tree node as running: {node_id!r}.")
        node.status = NodeStatus.RUNNING

    def record_result(self, node_id: str, result: dict) -> None:
        node = self._require_tree().get_node(node_id)
        if node is None:
            raise KeyError(f"Cannot record a result for missing Query Tree node: {node_id!r}.")
        node.result = result
        if node.status not in (NodeStatus.PRUNED, NodeStatus.DELETED):
            node.status = NodeStatus.DONE

    def attach_evidence(self, node_id: str, evidence_ids: list[str]) -> None:
        node = self._require_tree().get_node(node_id)
        if node is None:
            raise KeyError(f"Cannot attach evidence to missing Query Tree node: {node_id!r}.")
        node.metadata["evidence_ids"] = list(evidence_ids)

    def apply_decision(self, node_id: str, decision: dict, *,
                       preserve_unselected_branches: bool = False) -> dict:
        """Validate and apply a tree operation; this class alone mutates the tree."""
        tree = self._require_tree()
        node = tree.get_node(node_id)
        if node is None:
            raise KeyError(f"Cannot apply a decision to missing Query Tree node: {node_id!r}.")
        if node.status in (NodeStatus.PRUNED, NodeStatus.DELETED):
            return {"action": "PRUNE", "reason": "This branch was already pruned while its result was in flight.", "added": []}

        if not isinstance(decision, dict):
            raise TypeError("Query Tree decision must be a JSON object.")
        action = str(decision.get("action", "")).upper()
        if action not in {"UPDATE_NODE", "ADD_CHILD", "PRUNE", "DELETE_NODE", "CONTINUE", "COMPLETE"}:
            raise ValueError(f"Unsupported or missing Query Tree action: {action!r}.")
        if preserve_unselected_branches and action in {"PRUNE", "DELETE_NODE"}:
            raise ValueError("PRUNE and DELETE_NODE are disabled by the no-pruning ablation.")
        reason = str(decision.get("reason", ""))
        if action in {"PRUNE", "DELETE_NODE"} and node.metadata.get("execution_policy", "always") == "always":
            raise ValueError(f"Mandatory Query Tree node {node_id} cannot be pruned.")
        direct_children = {child_id: tree.get_node(child_id) for child_id in node.children_ids}
        selected_route_id = str(decision.get("selected_route_id", ""))
        route = next((item for item in node.metadata.get("outcome_routes", [])
                      if item.get("route_id") == selected_route_id), None)
        if route is None:
            raise ValueError(f"JEV selected an undeclared outcome route: {selected_route_id!r}.")
        selected_children = route.get("child_ids", [])
        if not isinstance(selected_children, list) or any(child_id not in direct_children for child_id in selected_children):
            raise ValueError("Declared Query Tree route contains a non-child node ID.")
        mandatory_children = {
            child_id for child_id, child in direct_children.items()
            if child and child.metadata.get("execution_policy", "always") == "always"
        }
        activate_children = mandatory_children | set(selected_children)
        if preserve_unselected_branches:
            activate_children = set(direct_children)
        if action in {"PRUNE", "DELETE_NODE"}:
            activate_children = set()
        added = []
        duplicate_candidates = []
        updated = None

        if action == "UPDATE_NODE":
            patch = decision.get("node_patch") or {}
            allowed = {"query", "target", "modality", "expected_tool", "scope_hint"}
            changes = {key: value for key, value in patch.items() if key in allowed and value is not None}
            update_attempts = int(node.metadata.get("update_attempts", 0))
            if update_attempts >= 2:
                raise RuntimeError(f"Query Tree update limit reached for node {node_id}; no implicit PRUNE is allowed.")
            elif node.children_ids:
                raise ValueError(f"UPDATE_NODE is only valid for a leaf; node {node_id} has children.")
            else:
                descriptive_patch = {key: value for key, value in changes.items() if key != "scope_hint"}
                unknown = set(patch) - allowed
                if unknown or not changes:
                    raise ValueError(f"Invalid or empty Query Tree update patch: unknown={sorted(unknown)}.")
                for key, value in changes.items():
                    if not isinstance(value, (str, int, float, bool)):
                        raise TypeError(f"Query Tree patch field {key!r} must be scalar.")
                    if key == "modality" and value not in {"text", "geo", "image"}:
                        raise ValueError(f"Unsupported Query Tree modality: {value!r}.")
                    if key == "expected_tool" and value not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
                        raise ValueError(f"Unsupported Query Tree tool: {value!r}.")
                    if key in {"query", "target", "scope_hint"} and len(str(value)) > 500:
                        raise ValueError(f"Query Tree field {key!r} exceeds 500 characters; truncation is prohibited.")
                if all(getattr(node, key, node.metadata.get(key)) == value for key, value in changes.items()):
                    raise ValueError("UPDATE_NODE patch does not change the node; implicit COMPLETE is prohibited.")
                if "scope_hint" in changes:
                    if len(str(changes["scope_hint"])) > 500:
                        raise ValueError("Query Tree scope_hint exceeds 500 characters; truncation is prohibited.")
                changed = tree.update_node(node_id, descriptive_patch)
                if "scope_hint" in changes:
                    node.metadata["scope_hint"] = str(changes["scope_hint"])
                if changed and changes:
                    node.metadata["update_attempts"] = update_attempts + 1
                    node.result = None
                    node.status = NodeStatus.PENDING
                    node.metadata["tree_decision"] = action
                    node.metadata["decision_reason"] = reason
                    if node_id not in tree.node_queue:
                        tree.node_queue.append(node_id)
                    updated = self.node_snapshot(node_id)
                else:
                    raise RuntimeError(f"QueryTree refused the validated update for node {node_id}.")
        elif action == "ADD_CHILD":
            children = decision.get("children") or []
            if not isinstance(children, list) or not children:
                raise ValueError("ADD_CHILD requires a non-empty children array.")
            def canonical_query(text: str) -> str:
                import re
                return re.sub(r"[^\w]+", "", text.casefold(), flags=re.UNICODE)

            existing = {
                canonical_query(item.query): item
                for item in tree.nodes.values()
                if item.node_id != node_id
            }
            ancestor = node
            while ancestor is not None:
                existing[canonical_query(ancestor.query)] = ancestor
                ancestor = tree.get_node(ancestor.parent_id) if ancestor.parent_id else None
            for child in children:
                if not isinstance(child, dict):
                    raise TypeError("ADD_CHILD entries must be JSON objects.")
                query = str(child.get("query", "")).strip()
                if not query:
                    raise ValueError("ADD_CHILD entry has an empty query.")
                if len(query) > 500:
                    raise ValueError("ADD_CHILD query exceeds 500 characters; truncation is prohibited.")
                canonical = canonical_query(query)
                if canonical in existing:
                    existing_node = existing[canonical]
                    duplicate_candidates.append({
                        "query": query,
                        "existing_node_id": existing_node.node_id,
                        "existing_status": existing_node.status.value,
                    })
                    continue
                modality = child.get("modality", "text")
                expected_tool = child.get("expected_tool", "")
                if modality not in {"text", "geo", "image"}:
                    raise ValueError(f"Unsupported Query Tree modality: {modality!r}.")
                if expected_tool not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
                    raise ValueError(f"Unsupported Query Tree tool: {expected_tool!r}.")
                target = str(child.get("target", ""))
                hint = str(child.get("scope_hint", ""))
                if len(target) > 300 or len(hint) > 500:
                    raise ValueError("ADD_CHILD target or scope_hint exceeds its configured length; truncation is prohibited.")
                child_id = tree.add_node(
                    query=query,
                    target=target,
                    modality=modality,
                    parent_id=node_id,
                    expected_tool=expected_tool,
                    metadata={
                        "execution_policy": "always",
                        "activation_condition": "",
                        "possible_outcomes": [
                            "This investigation has reached its planned result.",
                            "The required evidence is missing or unresolved.",
                        ],
                    },
                    initially_ready=True,
                )
                child_node = tree.get_node(child_id)
                child_node.metadata["origin"] = "jev_add_child"
                if hint:
                    child_node.metadata["scope_hint"] = hint
                child_node.metadata["outcome_routes"] = [
                    {
                        "route_id": "finish", "outcome": "This investigation has reached its planned result.",
                        "tool_statuses": ["completed"], "child_ids": [],
                    },
                    {
                        "route_id": "unresolved", "outcome": "The required evidence is missing or unresolved.",
                        "tool_statuses": ["no_match", "no_sources", "incomplete", "no_usable_prediction"],
                        "child_ids": [],
                    },
                ]
                existing[canonical] = child_node
                added.append(child_node.to_dict())
            if added:
                node.status = NodeStatus.WAITING
                node.metadata["tree_decision"] = action
                node.metadata["decision_reason"] = reason
                if duplicate_candidates:
                    node.metadata["duplicate_follow_up_candidates_skipped"] = duplicate_candidates
            elif duplicate_candidates:
                # Parallel branches can independently propose the same follow-up
                # after both inspected a snapshot without the other's candidate.
                # The tree is authoritative: retain the completed branch result
                # and skip work that is already represented elsewhere.
                action = "COMPLETE"
                reason = (reason.rstrip() + " Duplicate follow-up candidate(s) were already present "
                          "in the Query Tree and were skipped.").strip()
                node.status = NodeStatus.COMPLETE
                node.metadata["tree_decision"] = action
                node.metadata["decision_reason"] = reason
                node.metadata["duplicate_follow_up_candidates_skipped"] = duplicate_candidates
            else:
                raise RuntimeError("ADD_CHILD added no nodes; implicit COMPLETE is prohibited.")
        elif action in {"PRUNE", "DELETE_NODE"}:
            action = "PRUNE"
            tree.prune_node(node_id, reason)
        elif action == "CONTINUE":
            node.status = NodeStatus.WAITING
            node.metadata["tree_decision"] = action
            node.metadata["decision_reason"] = reason
        else:
            node.status = NodeStatus.COMPLETE
            node.metadata["tree_decision"] = action
            node.metadata["decision_reason"] = reason

        # Resolve the complete preplanned route only after the action validates.
        # Mandatory children always run; unselected conditions remain visible as pruned.
        node.metadata["selected_route_id"] = selected_route_id
        node.metadata["selected_outcome"] = route.get("outcome", "")
        for child_id, child in direct_children.items():
            if child is None or child.status != NodeStatus.WAITING:
                continue
            if child_id in activate_children:
                child.status = NodeStatus.PENDING
            else:
                tree.prune_node(child_id, "Parent result did not satisfy this branch's activation condition.")
        if action == "COMPLETE" and any(
            tree.get_node(child_id) and tree.get_node(child_id).status not in TERMINAL
            for child_id in activate_children
        ):
            node.status = NodeStatus.WAITING

        if node_id in tree.node_queue and node.status in TERMINAL:
            tree.node_queue.remove(node_id)
        return {
            "action": action, "reason": reason, "added": added, "updated": updated,
            "deduplicated_candidates": duplicate_candidates if action in {"ADD_CHILD", "COMPLETE"} else [],
            "selected_route_id": selected_route_id,
            "selected_outcome": route.get("outcome", ""),
            "activated_children": sorted(activate_children),
            "pruned_children": sorted(set(direct_children) - activate_children),
        }

    def close_ready_ancestors(self, node_id: str) -> None:
        tree = self._require_tree()
        node = tree.get_node(node_id)
        parent = tree.get_node(node.parent_id) if node and node.parent_id else None
        while parent:
            children = [tree.get_node(cid) for cid in parent.children_ids]
            if children and all(child and child.status in TERMINAL for child in children):
                parts = [
                    f"{child.query[:100]}: {str((child.result or {}).get('summary', ''))[:220]}"
                    for child in children if child and child.status not in (NodeStatus.PRUNED, NodeStatus.DELETED) and child.result
                ]
                parent.result = {
                    "summary": "Branch findings: " + ("; ".join(parts) if parts else "No usable child evidence."),
                    "conclusion": "Branch findings aggregated from terminal child nodes.",
                    "tool_used": "none",
                    "retrieved_nodes": [],
                    "is_aggregation": True,
                }
                parent.status = NodeStatus.COMPLETE
                parent.metadata["tree_decision"] = "COMPLETE"
                parent.metadata["decision_reason"] = "All child investigations reached terminal states."
            parent = tree.get_node(parent.parent_id) if parent.parent_id else None

    def finalize_budget(self) -> None:
        tree = self._require_tree()
        pending = [node.node_id for node in tree.nodes.values()
                   if node.status in (NodeStatus.PENDING, NodeStatus.FOLLOW, NodeStatus.WAITING, NodeStatus.RUNNING)]
        if pending:
            raise RuntimeError(
                f"Query Tree execution budget ended with unfinished nodes {pending}; "
                "the request is incomplete and no branch will be implicitly pruned or completed."
            )

    def _require_tree(self) -> QueryTree:
        if self._tree is None:
            raise RuntimeError("QueryTreeManager.initialize() must be called first")
        return self._tree

