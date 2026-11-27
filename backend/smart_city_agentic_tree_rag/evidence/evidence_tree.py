"""
Evidence Tree — 证据树

自底向上合并:
- Query Tree 路径（调查方向）
- Description Tree 检索路径（命中的节点 + 层级）
- Tool 调用链（工具 + 参数 + 结果）
- 原始证据（文件路径 + 行号/段落/坐标）

最终输出: 结构化证据报告
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class EvidenceType(Enum):
    """证据类型"""
    RETRIEVAL = "retrieval"       # 检索命中
    TOOL_RESULT = "tool_result"   # 工具执行结果
    REASONING = "reasoning"       # 推理中间步骤
    CONCLUSION = "conclusion"     # 最终结论


@dataclass
class EvidenceNode:
    """证据节点"""
    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    evidence_type: EvidenceType = EvidenceType.RETRIEVAL
    content: str = ""                       # 证据内容摘要
    source_query_node: str = ""             # 来源 Query Tree 节点 ID
    source_description_nodes: list[str] = field(default_factory=list)  # 来源 Description Tree 节点
    source_files: list[str] = field(default_factory=list)  # 原始文件路径
    tool_used: str = ""                     # 使用的工具
    tool_params: dict = field(default_factory=dict)  # 工具参数
    tool_result: Any = None                 # 工具结果
    confidence: float = 0.5                 # 置信度
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = field(default_factory=dict)


class EvidenceTree:
    """证据树"""

    def __init__(self):
        self.nodes: dict[str, EvidenceNode] = {}
        self.root_id: Optional[str] = None
        self.query_path: list[str] = []  # Query Tree 节点执行顺序

    def add_retrieval_evidence(self, query_node_id: str,
                               description_nodes: list[str],
                               scores: list[float]) -> str:
        """添加检索证据"""
        node = EvidenceNode(
            evidence_type=EvidenceType.RETRIEVAL,
            source_query_node=query_node_id,
            source_description_nodes=description_nodes,
            content=f"检索命中 {len(description_nodes)} 个描述树节点",
            confidence=max(scores) if scores else 0.5,
        )
        self.nodes[node.node_id] = node
        return node.node_id

    def add_tool_evidence(self, query_node_id: str,
                          tool_name: str,
                          tool_result: dict,
                          description_nodes: list[str]) -> str:
        """添加工具执行证据"""
        source_files = []
        for ptr in tool_result.get("pointers", []):
            fp = ptr.get("path", "")
            if fp:
                source_files.append(fp)

        node = EvidenceNode(
            evidence_type=EvidenceType.TOOL_RESULT,
            source_query_node=query_node_id,
            source_description_nodes=description_nodes,
            source_files=source_files,
            tool_used=tool_name,
            tool_result=tool_result,
            content=tool_result.get("summary", "工具执行结果"),
            confidence=0.7 if tool_result.get("summary") else 0.3,
            metadata={
                'feature_evidence': tool_result.get('feature_evidence', []),
                'structure_search': tool_result.get('structure_search', []),
                'complete': tool_result.get('complete'),
            } if 'structure_search' in tool_result else {},
        )
        self.nodes[node.node_id] = node
        return node.node_id

    def add_reasoning_evidence(self, query_node_id: str,
                               reasoning: str,
                               parent_evidence_ids: list[str] = None) -> str:
        """添加推理证据"""
        node = EvidenceNode(
            evidence_type=EvidenceType.REASONING,
            source_query_node=query_node_id,
            content=reasoning,
            parent_id=parent_evidence_ids[0] if parent_evidence_ids else None,
            confidence=0.6,
        )
        self.nodes[node.node_id] = node

        # 建立父子关系
        if parent_evidence_ids:
            for pid in parent_evidence_ids:
                if pid in self.nodes:
                    self.nodes[pid].children_ids.append(node.node_id)

        return node.node_id

    def add_conclusion(self, conclusion: str,
                       supporting_evidence_ids: list[str]) -> str:
        """添加最终结论"""
        node = EvidenceNode(
            evidence_type=EvidenceType.CONCLUSION,
            content=conclusion,
            source_description_nodes=[],
            confidence=0.8,
        )
        self.nodes[node.node_id] = node
        self.root_id = node.node_id

        # 连接到支撑证据
        for eid in supporting_evidence_ids:
            if eid in self.nodes:
                self.nodes[eid].parent_id = node.node_id
                node.children_ids.append(eid)

        return node.node_id

    def merge_from_query_path(self, query_nodes: list[dict]) -> None:
        """从 Query Tree 执行路径合并证据"""
        for q_node in query_nodes:
            result = q_node.get("result", {})
            if not result:
                continue

            # 检索证据
            retrieved = result.get("retrieved_nodes", [])
            scores = result.get("scores", [0.5] * len(retrieved))
            retrieval_id = self.add_retrieval_evidence(
                query_node_id=q_node.get("node_id", ""),
                description_nodes=retrieved,
                scores=scores,
            )

            # 工具证据
            tool_name = result.get("tool_used", "")
            if tool_name and tool_name != "none":
                tool_id = self.add_tool_evidence(
                    query_node_id=q_node.get("node_id", ""),
                    tool_name=tool_name,
                    tool_result=result.get("tool_result", result),
                    description_nodes=retrieved,
                )
                # 工具证据的父节点是检索证据
                self.nodes[tool_id].parent_id = retrieval_id
                self.nodes[retrieval_id].children_ids.append(tool_id)

    def get_evidence_chain(self, evidence_id: str) -> list[EvidenceNode]:
        """获取证据链（从叶子到根）"""
        chain = []
        current = evidence_id
        visited = set()

        while current and current not in visited:
            visited.add(current)
            node = self.nodes.get(current)
            if not node:
                break
            chain.append(node)
            current = node.parent_id

        return list(reversed(chain))

    def get_all_evidence_for_query(self, query_node_id: str) -> list[EvidenceNode]:
        """获取某个查询节点的所有证据"""
        return [
            n for n in self.nodes.values()
            if n.source_query_node == query_node_id
        ]

    def generate_report(self) -> dict:
        """生成结构化证据报告"""
        report = {
            "total_evidence": len(self.nodes),
            "evidence_by_type": {},
            "source_files": set(),
            "tools_used": set(),
            "evidence_chains": [],
        }

        for node in self.nodes.values():
            type_name = node.evidence_type.value
            if type_name not in report["evidence_by_type"]:
                report["evidence_by_type"][type_name] = 0
            report["evidence_by_type"][type_name] += 1
            report["source_files"].update(node.source_files)
            if node.tool_used:
                report["tools_used"].add(node.tool_used)

        # 从结论节点回溯所有链
        if self.root_id:
            report["evidence_chains"] = self._collect_chains(self.root_id)

        report["source_files"] = list(report["source_files"])
        report["tools_used"] = list(report["tools_used"])

        return report

    def _collect_chains(self, node_id: str) -> list[list[str]]:
        """收集所有证据链"""
        node = self.nodes.get(node_id)
        if not node:
            return []

        if not node.children_ids:
            return [[node_id]]

        chains = []
        for child_id in node.children_ids:
            sub_chains = self._collect_chains(child_id)
            for sc in sub_chains:
                chains.append([node_id] + sc)

        return chains if chains else [[node_id]]

    def get_summary(self) -> str:
        """获取证据摘要"""
        conclusions = [
            n for n in self.nodes.values()
            if n.evidence_type == EvidenceType.CONCLUSION
        ]
        if conclusions:
            return conclusions[0].content

        # 没有结论就返回所有工具结果摘要
        tool_results = [
            n for n in self.nodes.values()
            if n.evidence_type == EvidenceType.TOOL_RESULT
        ]
        summaries = [n.content for n in tool_results if n.content]
        return "; ".join(summaries[:5]) if summaries else "无证据"

    def get_structured_conclusion(self) -> dict:
        """获取结构化结论"""
        conclusions = [
            n for n in self.nodes.values()
            if n.evidence_type == EvidenceType.CONCLUSION
        ]

        if not conclusions:
            return {"conclusion": "无明确结论", "confidence": 0.0, "evidence": []}

        main = conclusions[0]
        supporting = []

        for child_id in main.children_ids:
            child = self.nodes.get(child_id)
            if child:
                supporting.append({
                    "type": child.evidence_type.value,
                    "content": child.content[:200],
                    "files": child.source_files,
                    "tool": child.tool_used,
                })

        return {
            "conclusion": main.content,
            "confidence": main.confidence,
            "evidence": supporting,
        }

