from __future__ import annotations

from typing import Protocol

from .models import IfGate, Modality, PlanNode


class Planner(Protocol):
    async def build(self, query: str) -> PlanNode: ...


class TemplatePlanner:
    """Replaceable placeholder; detailed domain tree will be supplied by the user."""

    async def build(self, query: str) -> PlanNode:
        return PlanNode(
            query=query,
            target="unconfigured",
            modality=Modality.TEXT,
            gate=IfGate("root"),
        )


class ModelPlanner:
    """Generate the upfront plan through a configurable OpenAI/Anthropic endpoint."""

    def __init__(self, model, target: str = "unconfigured", modality: Modality = Modality.TEXT):
        self.model = model
        self.target = target
        self.modality = modality

    async def build(self, query: str) -> PlanNode:
        import json

        prompt = {
            "task": "Create a small initial retrieval decision tree for the user's request.",
            "request": query,
            "output_schema": {
                "query": "root retrieval query",
                "children": [{
                    "query": "retrieval query", "target": "target name",
                    "modality": "text|image|geo|multimodal", "gate": "if condition",
                    "children": [],
                }],
            },
            "constraints": ["Return valid JSON only.", "Keep the initial tree compact.",
                            "Use only the listed modality values."],
        }
        try:
            data = json.loads(await self.model.decide(json.dumps(prompt, ensure_ascii=False)))
            return self._node(data, query, root=True)
        except (ValueError, TypeError, KeyError):
            # Keep the original request usable if planning output is malformed.
            return PlanNode(query=query, target=self.target, modality=self.modality,
                            gate=IfGate("root"))

    def _node(self, data: dict, fallback_query: str, root: bool = False) -> PlanNode:
        query = str(data.get("query") or fallback_query)
        modality = Modality(data.get("modality", self.modality.value))
        node = PlanNode(query, str(data.get("target", self.target)), modality,
                        IfGate("root" if root else str(data.get("gate", "always"))))
        node.children = [self._node(child, query) for child in data.get("children", [])]
        return node
