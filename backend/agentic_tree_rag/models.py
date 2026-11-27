from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4


class Modality(StrEnum):
    TEXT = "text"
    IMAGE = "image"
    GEO = "geo"
    MULTIMODAL = "multimodal"


class ActionType(StrEnum):
    CONTINUE = "continue"
    STOP = "stop"
    PRUNE = "prune"
    APPEND = "append"


@dataclass(slots=True)
class IfGate:
    description: str
    required_any: tuple[str, ...] = ()

    def allows(self, result: "RetrievalResult") -> bool:
        if not self.required_any:
            return True
        content = " ".join(item.text or "" for item in result.items).casefold()
        return any(term.casefold() in content for term in self.required_any)


@dataclass(slots=True)
class PlanNode:
    query: str
    target: str
    modality: Modality
    gate: IfGate = field(default_factory=lambda: IfGate("always"))
    node_id: str = field(default_factory=lambda: str(uuid4()))
    children: list["PlanNode"] = field(default_factory=list)
    dynamic: bool = False


@dataclass(slots=True)
class EvidenceItem:
    item_id: str
    modality: Modality
    text: str | None = None
    uri: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResult:
    items: list[EvidenceItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchRequest:
    query: str
    target: str
    modality: Modality
    context: RetrievalResult
    node_id: str


@dataclass(slots=True)
class AgentAction:
    action: ActionType
    reason: str
    selected_children: list[str] = field(default_factory=list)
    new_children: list[PlanNode] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceNode:
    plan_node_id: str
    query: str
    target: str
    modality: Modality
    dynamic: bool = False
    state: str = "pending"
    result: RetrievalResult = field(default_factory=RetrievalResult)
    decision: AgentAction | None = None
    children: list["EvidenceNode"] = field(default_factory=list)
    parent_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(slots=True)
class EvidenceTree:
    root: EvidenceNode

    def to_dict(self) -> dict[str, Any]:
        def encode(node: EvidenceNode) -> dict[str, Any]:
            return {
                "plan_node_id": node.plan_node_id,
                "query": node.query,
                "target": node.target,
                "modality": node.modality.value,
                "dynamic": node.dynamic,
                "state": node.state,
                "items": [
                    {"id": x.item_id, "modality": x.modality.value, "text": x.text,
                     "uri": x.uri, "metadata": x.metadata}
                    for x in node.result.items
                ],
                "decision": None if node.decision is None else {
                    "action": node.decision.action.value,
                    "reason": node.decision.reason,
                },
                "children": [encode(child) for child in node.children],
            }
        return encode(self.root)
