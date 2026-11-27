from __future__ import annotations

import json
from typing import Protocol

from .models import ActionType, AgentAction, IfGate, Modality, PlanNode, RetrievalResult


class DecisionModel(Protocol):
    async def decide(self, prompt: str) -> str: ...


class NodeAgent:
    def __init__(self, model: DecisionModel):
        self.model = model

    async def decide(self, node: PlanNode, result: RetrievalResult) -> AgentAction:
        if not result.items:
            return AgentAction(ActionType.STOP, "empty_result")
        payload = {
            "task": "Choose next action for this retrieval node. Return JSON only.",
            "allowed_actions": ["continue", "stop", "prune", "append"],
            "node": {"query": node.query, "target": node.target, "modality": node.modality.value},
            "prebuilt_children": [
                {"id": child.node_id, "query": child.query, "gate": child.gate.description}
                for child in node.children
            ],
            "evidence": [{"id": item.item_id, "text": item.text, "uri": item.uri,
                          "modality": item.modality.value} for item in result.items],
            "instruction": "continue selects matching existing child ids; append creates new children with query,target,modality,gate; stop ends this path; prune removes unmatched pending children.",
        }
        try:
            raw = await self.model.decide(json.dumps(payload, ensure_ascii=False))
            data = json.loads(raw)
            action = ActionType(data["action"])
            additions = [PlanNode(
                query=x["query"], target=x["target"], modality=Modality(x["modality"]),
                gate=IfGate(x.get("gate", "dynamic")), dynamic=True,
            ) for x in data.get("new_children", [])]
            selected = [str(x) for x in data.get("selected_children", [])]
            return AgentAction(action, str(data.get("reason", "")), selected, additions)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            # A malformed small-model response safely closes this path.
            return AgentAction(ActionType.STOP, "invalid_agent_response")


class DemoDecisionModel:
    async def decide(self, prompt: str) -> str:
        data = json.loads(prompt)
        evidence = data["evidence"]
        return json.dumps({"action": "stop" if not evidence else "continue",
                           "reason": "empty result" if not evidence else "evidence available",
                           "selected_children": [c["id"] for c in data["prebuilt_children"]]})


class OpenAICompatibleModel:
    def __init__(self, base_url: str, model: str, api_key: str = "local"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    async def decide(self, prompt: str) -> str:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install -e .[openai]") from exc
        client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key,
                             timeout=300.0, max_retries=0)
        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": "Return a valid JSON object only."},
                      {"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        if not choice.message.content:
            raise ValueError(f"Model returned empty content (finish_reason={choice.finish_reason})")
        return choice.message.content


class AnthropicCompatibleModel:
    def __init__(self, base_url: str, model: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    async def decide(self, prompt: str) -> str:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install -e .[anthropic]") from exc
        client = AsyncAnthropic(
            base_url=self.base_url,
            api_key=self.api_key,
            default_headers={"Authorization": f"Bearer {self.api_key}"},
        )
        response = await client.messages.create(
            model=self.model, max_tokens=2048,
            system="Return a valid JSON object only.",
            messages=[{"role": "user", "content": prompt}],
        )
        return "\n".join(block.text for block in response.content if block.type == "text")
