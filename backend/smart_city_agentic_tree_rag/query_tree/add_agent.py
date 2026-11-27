"""
Add Agent — 判断节点是否需要扩展，规划搜索范围，并生成下一层子节点

输入: 父节点结果 + 上下文（英文）
输出: 决策 + 新节点列表 + 范围约束（英文子查询）
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional, Any

from ..llm_mode import invoke_llm

logger = logging.getLogger(__name__)

ADD_AGENT_PROMPT = """You are a Singapore smart city data investigation expansion judge. Given a completed investigation node and its findings, decide whether to expand it.

CRITICAL CONSTRAINTS:
1. ALL data is about Singapore ONLY — never expand to other countries or cities
2. Always refer to the ORIGINAL QUESTION — every new node must directly serve it
3. Do NOT expand into tangential or exploratory directions

Rules:
1. Read the parent node result (summary/conclusion)
2. Judge the value of this result for answering the original question:
   - Valuable and can dig deeper → decision="add", generate 1-2 sub-nodes maximum
   - No value or irrelevant → decision="delete"
   - Valuable but cannot dig deeper → decision="end"
3. Sub-questions should investigate new clues found by parent, not repeat parent's question
4. Expected tool: table, geo, vision, document, code, tabicl
5. ALL sub-queries MUST be in English

Decision criteria:
- "add": result reveals specific data, anomalies, trends that AND the original question needs more detail → only expand if the new info directly answers a missing piece of the original question
- "delete": result is empty, irrelevant to original question, or about non-Singapore data
- "end": result is specific enough, or further expansion won't help answer the original question

Output JSON:
{
  "decision": "add",
  "reason": "reason",
  "scope_hint": "data sources to focus on",
  "new_nodes": [
    {
      "query": "follow-up sub-question in English",
      "target": "investigation target",
      "modality": "text",
      "expected_tool": "table"
    }
  ]
}

Or:
{
  "decision": "delete",
  "reason": "empty/irrelevant",
  "scope_hint": "",
  "new_nodes": []
}

Requirements:
- When decision="add", generate at most 1-2 new nodes (prefer 1)
- When decision="add", MUST provide scope_hint
- Every new node must directly relate to the original question
- Every new node must be about Singapore data
- Output ONLY JSON
- ALL queries MUST be in English
"""


class AddAgent:
    """添加子节点代理 — 先判断再决定是否生成（英文）"""

    def __init__(self, llm_client: Optional[Any] = None):
        self.llm = llm_client

    def judge_and_generate(self, parent_node_result: dict,
                           hint: str = "",
                           original_query: str = "") -> dict:
        if self.llm is None:
            raise RuntimeError("Query expansion requires the configured LLM; no heuristic fallback is allowed.")
        return self._llm_judge_and_generate(parent_node_result, hint, original_query)

    def _llm_judge_and_generate(self, parent_result: dict, hint: str,
                                original_query: str) -> dict:
        prompt = (
            f"{ADD_AGENT_PROMPT}\n\n"
            f"Original question: {original_query}\n"
            f"Parent result: {json.dumps(parent_result, ensure_ascii=False, indent=2)}\n"
            f"Hint: {hint}\n\n"
            f"Decision:"
        )

        response = invoke_llm(self.llm, prompt)
        result_text = response.content.strip() if hasattr(response, "content") else str(response)

        data = self._parse_json(result_text)
        if not isinstance(data, dict) or data.get("decision") not in {"add", "delete", "end"}:
            raise ValueError("Configured LLM returned an invalid AddAgent decision.")
        return {
            "decision": data["decision"],
            "reason": data.get("reason", ""),
            "new_nodes": data.get("new_nodes", []),
        }

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Configured AddAgent response must be a JSON object.")
        return data

    def generate_nodes(self, parent_node_result: dict,
                       hint: str = "",
                       original_query: str = "") -> list[dict]:
        result = self.judge_and_generate(parent_node_result, hint, original_query)
        return result.get("new_nodes", [])

