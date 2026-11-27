from __future__ import annotations

import asyncio

from .agent import NodeAgent
from .models import (ActionType, EvidenceNode, EvidenceTree, IfGate, PlanNode,
                     RetrievalResult, SearchRequest)
from .planner import Planner
from .retrieval import Retriever


class RetrievalRuntime:
    def __init__(self, planner: Planner, retriever: Retriever, agent: NodeAgent,
                 max_nodes: int = 256):
        self.planner, self.retriever, self.agent = planner, retriever, agent
        self.max_nodes = max_nodes
        self._count = 0

    async def run(self, query: str) -> EvidenceTree:
        plan = await self.planner.build(query)
        root = EvidenceNode(plan.node_id, plan.query, plan.target, plan.modality,
                            dynamic=plan.dynamic, state="queued")
        tree = EvidenceTree(root)
        await self._execute(plan, root, RetrievalResult())
        return tree

    async def _execute(self, plan: PlanNode, evidence: EvidenceNode, context: RetrievalResult) -> None:
        self._count += 1
        if self._count > self.max_nodes:
            evidence.state = "budget_stopped"
            return
        evidence.state = "running"
        try:
            evidence.result = await self.retriever.search(SearchRequest(
                plan.query, plan.target, plan.modality, context, plan.node_id))
            action = await self.agent.decide(plan, evidence.result)
        except Exception as exc:
            evidence.state = "error"
            evidence.result.metadata["error"] = str(exc)
            return
        evidence.decision = action

        if action.action == ActionType.STOP:
            evidence.state = "stopped"
            return
        if action.action == ActionType.PRUNE:
            # Keep the plan history intact; mark discarded children in the evidence tree.
            for child in plan.children:
                evidence.children.append(self._snapshot(child, evidence.plan_node_id, "pruned"))
            plan.children.clear()
            evidence.state = "pruned"
            return

        by_id = {child.node_id: child for child in plan.children}
        chosen: list[PlanNode] = []
        for child_id in action.selected_children:
            child = by_id.get(child_id)
            if child is not None and child.gate.allows(evidence.result):
                chosen.append(child)
        if action.action == ActionType.CONTINUE and not action.selected_children:
            chosen = [child for child in plan.children if child.gate.allows(evidence.result)]
        if action.action == ActionType.APPEND:
            plan.children.extend(action.new_children)
            chosen.extend(action.new_children)
        evidence.state = "completed"
        # Independent branches run concurrently; each node's agent owns its local decision.
        await asyncio.gather(*(
            self._run_child(child, evidence, evidence.result) for child in chosen
        ))

    async def _run_child(self, plan: PlanNode, parent: EvidenceNode, context: RetrievalResult) -> None:
        child = EvidenceNode(plan.node_id, plan.query, plan.target, plan.modality,
                             dynamic=plan.dynamic, state="queued", parent_id=parent.plan_node_id)
        parent.children.append(child)
        await self._execute(plan, child, context)

    @staticmethod
    def _snapshot(plan: PlanNode, parent_id: str, state: str) -> EvidenceNode:
        snap = EvidenceNode(plan.node_id, plan.query, plan.target, plan.modality,
                            dynamic=plan.dynamic, state=state, parent_id=parent_id)
        snap.children = [RetrievalRuntime._snapshot(child, plan.node_id, state)
                         for child in plan.children]
        return snap
