"""
Tree Judge — 一轮执行后，一次调用判断所有节点的去留

输入: Query Tree 的完整状态（所有节点的查询、结果、状态）
输出: 每个节点的决策（KEEP / DELETE / FOLLOW）+ 是否需要 ADD CHILD
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional, Any

from .query_tree import QueryTree, NodeStatus

from ..llm_mode import invoke_llm

logger = logging.getLogger(__name__)

TREE_JUDGE_PROMPT = """You are a Singapore smart city data tree judge. Given the state of a query tree, decide the fate of each node.

CRITICAL CONSTRAINTS:
1. ALL data is about Singapore ONLY
2. Always evaluate against the ORIGINAL QUESTION — does this node help answer it?
3. Be STRICT: if a node's result is about non-Singapore data or off-topic, DELETE it

Rules:
1. For each DONE node: KEEP or DELETE
   - KEEP: result is about Singapore AND contributes to answering the original question
   - DELETE: result is empty, about non-Singapore data, or irrelevant to the original question
2. For PENDING nodes: KEEP / CANCEL / FOLLOW
   - CANCEL if parent is DELETE or if the sub-query is off-topic
3. ADD CHILD sparingly: only if the node found specific Singapore data that needs deeper investigation for the original question
4. Do NOT suggest ADD CHILD for vague or exploratory reasons

Output JSON:
{
  "decisions": {
    "node_id_1": "KEEP",
    "node_id_2": "DELETE",
    "node_id_3": "FOLLOW",
    "node_id_4": "CANCEL"
  },
  "add_children": [
    {
      "parent_node_id": "node_id_1",
      "reason": "discovered specific Singapore data relevant to original question",
      "hint": "suggested direction"
    }
  ],
  "overall_assessment": "overall assessment"
}

Output ONLY JSON.
"""


class TreeJudge:
    """树判断器"""

    def __init__(self, llm_client: Optional[Any] = None):
        self.llm = llm_client

    def judge(self, tree: QueryTree, original_query: str) -> dict:
        """
        判断整棵树的状态

        Returns:
            {
                "decisions": {node_id: "KEEP"|"DELETE"|"CANCEL"},
                "add_children": [{"parent_node_id": ..., "reason": ..., "hint": ...}],
                "overall_assessment": str
            }
        """
        if self.llm is None:
            raise RuntimeError("Tree judging requires the configured LLM; no heuristic fallback is allowed.")
        return self._llm_judge(tree, original_query)

    def apply_decisions(self, tree: QueryTree, decisions: dict):
        """应用判断结果到树"""
        for node_id, decision in decisions.get("decisions", {}).items():
            node = tree.get_node(node_id)
            if node is None:
                continue
            if decision == "DELETE":
                tree.delete_node(node_id)
            elif decision == "CANCEL":
                node.status = NodeStatus.DELETED
            elif decision == "FOLLOW":
                node.status = NodeStatus.FOLLOW

        return decisions.get("add_children", [])

    def _llm_judge(self, tree: QueryTree, original_query: str) -> dict:
        """用 LLM 判断"""
        tree_state = self._format_tree_state(tree)
        prompt = (
            f"{TREE_JUDGE_PROMPT}\n\n"
            f"原始问题: {original_query}\n\n"
            f"当前查询树状态:\n{json.dumps(tree_state, ensure_ascii=False, indent=2)}\n\n"
            f"判断结果:"
        )

        response = invoke_llm(self.llm, prompt)
        result_text = response.content.strip() if hasattr(response, "content") else str(response)

        data = self._parse_json(result_text)
        if data is None:
            raise ValueError("Failed to parse LLM judge output")

        return {
            "decisions": data.get("decisions", {}),
            "add_children": data.get("add_children", []),
            "overall_assessment": data.get("overall_assessment", ""),
        }

    @staticmethod
    def _format_tree_state(tree: QueryTree) -> dict:
        """格式化树状态给 LLM"""
        nodes_state = []
        for node in tree.nodes.values():
            nodes_state.append({
                "node_id": node.node_id,
                "query": node.query,
                "modality": node.modality,
                "status": node.status.value,
                "result_summary": TreeJudge._summarize_result(node.result),
                "parent_id": node.parent_id,
            })
        return {
            "root_query": tree.get_root().query if tree.get_root() else "",
            "nodes": nodes_state,
        }

    @staticmethod
    def _summarize_result(result: Optional[dict]) -> str:
        if result is None:
            return "无结果"
        if isinstance(result, dict):
            return result.get("summary", result.get("conclusion", str(result)[:100]))
        return str(result)[:100]

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Configured TreeJudge response must be a JSON object.")
        return data

