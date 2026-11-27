"""
Query Tree — 查询树数据结构

每个节点: (query, target, modality, status, result, parent, children)
节点生命周期状态与控制决策分离；剪枝保留节点和已收集证据。
"""
from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


def normalize_expected_tool(query: str, target: str, requested: str) -> str:
    """Keep only tools required by the operation; source-dependent tools are selected from pointers."""
    requested = str(requested or "").strip().lower()
    intent = f"{query} {target}".casefold()
    if requested == "tabicl":
        prediction_markers = (
            "predict", "prediction", "forecast", "estimate", "regression", "classification",
            "scenario", "counterfactual", "what if", "反事实", "预测", "预估", "预报", "回归", "分类",
        )
        if any(marker in intent for marker in prediction_markers):
            return requested
        raise ValueError("TabICL can only be required by an explicit prediction Query Tree node.")
    if requested == "geo":
        spatial_operations = (
            "point-in-polygon", "point in polygon", "spatial join", "spatially", "within",
            "intersect", "intersection", "contains", "buffer", "distance", "nearest", "overlap",
            "地理围栏", "空间连接", "空间包含", "点在多边形", "距离", "缓冲区",
        )
        if any(marker in intent for marker in spatial_operations):
            return requested
    if requested not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
        raise ValueError(f"Unsupported Query Tree tool: {requested!r}.")
    # An explicit planner contract must survive until source compatibility checks.
    return requested


class NodeStatus(Enum):
    """节点状态"""
    PENDING = "pending"      # 待执行 (父节点未完成或未触发 FOLLOW)
    RUNNING = "running"      # 执行中
    DONE = "done"            # 执行完成
    COMPLETE = "complete"    # 主 Agent 判断当前节点已处理
    PRUNED = "pruned"        # 分支停止调度，节点留树中供追踪
    WAITING = "waiting"      # 等待子节点或其他分支结果
    DELETED = "deleted"      # 旧格式兼容；新逻辑使用 PRUNED
    FOLLOW = "follow"        # 父节点触发 FOLLOW, 等待父结果下发


@dataclass
class QueryNode:
    """查询树节点"""
    node_id: str
    query: str
    target: str = ""
    modality: str = "text"
    status: NodeStatus = NodeStatus.PENDING
    result: Optional[dict] = None
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    expected_tool: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.status in (NodeStatus.PENDING, NodeStatus.RUNNING, NodeStatus.FOLLOW, NodeStatus.WAITING)

    @property
    def is_done(self) -> bool:
        return self.status in (NodeStatus.DONE, NodeStatus.COMPLETE, NodeStatus.PRUNED, NodeStatus.DELETED)

    @property
    def is_deleted(self) -> bool:
        return self.status in (NodeStatus.PRUNED, NodeStatus.DELETED)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "query": self.query,
            "target": self.target,
            "modality": self.modality,
            "status": self.status.value,
            "parent_id": self.parent_id,
            "children_ids": list(self.children_ids),
            "depth": self.depth,
            "expected_tool": self.expected_tool,
            "task_kind": self.metadata.get("task_kind", "retrieve"),
            "inputs": self.metadata.get("inputs", []),
            "execution_policy": self.metadata.get("execution_policy", "always"),
            "activation_condition": self.metadata.get("activation_condition", ""),
            "activation_route_ids": self.metadata.get("activation_route_ids", []),
            "possible_outcomes": self.metadata.get("possible_outcomes", []),
            "outcome_routes": self.metadata.get("outcome_routes", []),
            "result_summary": QueryTree._summarize_result(self.result),
            "tree_decision": self.metadata.get("tree_decision", ""),
            "decision_reason": self.metadata.get("decision_reason", ""),
            "evidence_ids": self.metadata.get("evidence_ids", []),
            "children": [],
        }


class QueryTree:
    """查询树"""

    def __init__(self, root_query: str):
        self.root_id = self._generate_id()
        self.nodes: dict[str, QueryNode] = {}
        self.node_queue: list[str] = []  # 待执行队列

        # 创建根节点
        root = QueryNode(
            node_id=self.root_id,
            query=root_query,
            target=root_query,
            modality="text",
            status=NodeStatus.PENDING,
            depth=0,
            metadata={
                "execution_policy": "always",
                "activation_condition": "",
                "possible_outcomes": [
                    "All mandatory top-level investigations run; each result selects its conditional descendants."
                ],
            },
        )
        self.nodes[self.root_id] = root
        self.node_queue.append(self.root_id)

    def add_node(self, query: str, target: str = "", modality: str = "text",
                 parent_id: Optional[str] = None,
                 expected_tool: str = "", metadata: Optional[dict] = None,
                 initially_ready: bool = True) -> str:
        """添加节点"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query Tree node query must be a non-empty string.")
        if modality not in {"text", "geo", "image"}:
            raise ValueError(f"Unsupported Query Tree modality: {modality!r}.")
        if expected_tool not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
            raise ValueError(f"Planner selected an unregistered Query Tree tool: {expected_tool!r}.")
        expected_tool = normalize_expected_tool(query, target, expected_tool)
        if expected_tool == "tabicl" and not any(marker in (query + " " + target).casefold() for marker in (
            "predict", "prediction", "forecast", "estimate", "regression", "classification",
            "scenario", "counterfactual", "what if", "反事实", "预测", "预估", "预报", "回归", "分类",
        )):
            raise ValueError("Planner assigned TabICL to a non-prediction Query Tree node.")
        if parent_id is not None and parent_id not in self.nodes:
            raise KeyError(f"Query Tree parent does not exist: {parent_id!r}.")
        parent_depth = self.nodes[parent_id].depth if parent_id else 0
        if os.getenv("CITY_TREE_CAPS_EXPERIMENT") == "1":
            max_nodes = int(os.getenv("CITY_FAST_MAX_QUERY_NODES", "64"))
            max_depth = int(os.getenv("CITY_FAST_MAX_QUERY_DEPTH", "5"))
            max_children = int(os.getenv("CITY_FAST_MAX_QUERY_CHILDREN", "8"))
            if len(self.nodes) >= max_nodes:
                raise ValueError(f"Query Tree reached the configured {max_nodes}-node capacity.")
            if parent_id is not None and len(self.nodes[parent_id].children_ids) >= max_children:
                raise ValueError(f"Query Tree parent reached the configured {max_children}-child limit.")
            if parent_depth + 1 > max_depth:
                raise ValueError(f"Query Tree reached the configured depth limit of {max_depth}.")
        node_id = self._generate_id()

        node = QueryNode(
            node_id=node_id,
            query=query,
            target=target,
            modality=modality,
            status=NodeStatus.PENDING if initially_ready else NodeStatus.WAITING,
            parent_id=parent_id,
            depth=parent_depth + 1,
            expected_tool=expected_tool,
            metadata=dict(metadata or {}),
        )
        self.nodes[node_id] = node
        self.node_queue.append(node_id)

        # 更新父节点的 children
        if parent_id and parent_id in self.nodes:
            self.nodes[parent_id].children_ids.append(node_id)

        return node_id

    def get_node(self, node_id: str) -> Optional[QueryNode]:
        return self.nodes.get(node_id)

    def update_node(self, node_id: str, patch: dict) -> bool:
        """Update descriptive fields for a leaf node; lifecycle/tree changes stay in QueryTreeManager."""
        node = self.nodes.get(node_id)
        if node is None or node.children_ids:
            return False
        allowed = {"query", "target", "modality", "expected_tool"}
        for key, value in patch.items():
            if key not in allowed:
                raise ValueError(f"Unsupported Query Tree update field: {key!r}.")
            if value is None:
                raise ValueError(f"Query Tree update field {key!r} cannot be null.")
            if key == "modality" and value not in {"text", "geo", "image"}:
                raise ValueError(f"Unsupported Query Tree modality: {value!r}.")
            if key == "expected_tool" and value not in {"", "table", "geo", "document", "vision", "tabicl", "geosparql"}:
                raise ValueError(f"Unsupported Query Tree tool: {value!r}.")
            if key in {"query", "target"} and len(str(value)) > 500:
                raise ValueError(f"Query Tree field {key!r} exceeds 500 characters; truncation is prohibited.")
            setattr(node, key, str(value))
        node.expected_tool = normalize_expected_tool(node.query, node.target, node.expected_tool)
        return True

    def get_pending_nodes(self) -> list[QueryNode]:
        """获取所有待执行节点"""
        return [self.nodes[nid] for nid in self.node_queue
                if self.nodes[nid].status == NodeStatus.PENDING]

    def get_active_nodes(self) -> list[QueryNode]:
        """获取所有活跃节点"""
        return [n for n in self.nodes.values() if n.is_active]

    def get_root(self) -> Optional[QueryNode]:
        return self.nodes.get(self.root_id)

    def delete_node(self, node_id: str):
        """兼容旧调用：递归剪枝但保留节点，确保树与证据引用可追踪。"""
        if node_id in self.nodes:
            self.nodes[node_id].status = NodeStatus.PRUNED
            self.nodes[node_id].metadata["tree_decision"] = "PRUNE"
            for child_id in self.nodes[node_id].children_ids:
                self.delete_node(child_id)
            if node_id in self.node_queue:
                self.node_queue.remove(node_id)

    def prune_node(self, node_id: str, reason: str = ""):
        """Mark a branch as pruned without deleting its nodes or evidence."""
        if node_id not in self.nodes:
            return
        node = self.nodes[node_id]
        node.status = NodeStatus.PRUNED
        node.metadata["tree_decision"] = "PRUNE"
        node.metadata["decision_reason"] = reason
        if node_id in self.node_queue:
            self.node_queue.remove(node_id)
        for child_id in node.children_ids:
            self.prune_node(child_id, reason)

    def update_node_result(self, node_id: str, result: dict):
        """更新节点结果"""
        if node_id in self.nodes:
            self.nodes[node_id].result = result
            self.nodes[node_id].status = NodeStatus.DONE

    def get_tree_structure(self) -> dict:
        """获取树结构（用于可视化和 LLM 判断）"""
        return self._build_subtree(self.root_id)

    def _build_subtree(self, node_id: str) -> dict:
        node = self.nodes[node_id]
        return {
            "node_id": node.node_id,
            "depth": node.depth,
            "planner_key": node.metadata.get("planner_key", ""),
            "origin": node.metadata.get("origin", "root" if node.depth == 0 else "planner"),
            "task_kind": node.metadata.get("task_kind", "retrieve"),
            "inputs": node.metadata.get("inputs", []),
            "query": node.query,
            "target": node.target,
            "modality": node.modality,
            "status": node.status.value,
            "result_summary": self._summarize_result(node.result),
            "tree_decision": node.metadata.get("tree_decision", ""),
            "decision_reason": node.metadata.get("decision_reason", ""),
            "execution_policy": node.metadata.get("execution_policy", "always"),
            "activation_condition": node.metadata.get("activation_condition", ""),
            "activation_route_ids": node.metadata.get("activation_route_ids", []),
            "possible_outcomes": node.metadata.get("possible_outcomes", []),
            "outcome_routes": node.metadata.get("outcome_routes", []),
            "selected_route_id": node.metadata.get("selected_route_id", ""),
            "selected_outcome": node.metadata.get("selected_outcome", ""),
            "tool_used": (node.result or {}).get("tool_used", "") if isinstance(node.result, dict) else "",
            "evidence_ids": node.metadata.get("evidence_ids", []),
            "children": [self._build_subtree(cid) for cid in node.children_ids],
        }

    @staticmethod
    def _summarize_result(result: Optional[dict]) -> str:
        if result is None:
            return ""
        return str(result.get("summary", result.get("conclusion", str(result)[:100])))

    @staticmethod
    def _generate_id() -> str:
        return f"q_{uuid.uuid4().hex[:8]}"

    def __len__(self) -> int:
        return len(self.nodes)

