import os

import json

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal

from api_support import Request, post, run_endpoint, service
from dataset_resources import describe, query_qtroute

app = service("QTroute", "ALGORITHM_DATA_URL or QTROUTE_BACKEND_URL")


class QTrouteAblation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remove: list[Literal["reranker", "dynamic_addition", "jev", "pruning"]] = Field(
        default_factory=list, max_length=4
    )

    @field_validator("remove")
    @classmethod
    def unique_components(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("ablation.remove cannot contain duplicate components")
        return values


class QTrouteRequest(Request):
    ablation: QTrouteAblation | None = None


@run_endpoint(app, "QTroute")
def run(request: QTrouteRequest, on_event=None):
    ablation = request.ablation.model_dump() if request.ablation is not None else {}
    if on_event is not None and (not os.getenv("ALGORITHM_DATA_URL")
                                 or os.getenv("QTROUTE_BACKEND_URL")):
        reference = describe(request.dataset, "qtroute_qa")
        return query_qtroute(request.dataset, request.question, request.region, reference,
                             ablation=ablation, on_event=on_event)
    base = os.getenv("ALGORITHM_DATA_URL")
    if not base:
        reference = describe(request.dataset, "qtroute_qa")
        return query_qtroute(request.dataset, request.question, request.region, reference,
                             ablation=ablation)
    reply = post(base, "/run", {"question": request.question, "dataset": request.dataset,
                               "region": request.region,
                               "other": {"capability": "qtroute_qa", "operation": "answer",
                                         "parameters": {"ablation": ablation}}},
                 contract_errors=True)
    result = reply.get("result") or {}
    reference = result.get("source_ref") or {}
    if (reply.get("status") != "ok" or reference.get("dataset") != request.dataset
            or reference.get("capability") != "qtroute_qa" or not result.get("answer")):
        raise HTTPException(502, "Data service did not return a QTroute answer for the requested dataset.")
    return {**(reply.get("other") or {}), **result}


def _short_explanation(result: dict) -> tuple[str, str]:
    """Build a concise explanation only from evidence returned by QTroute."""
    conclusion = result.get("evidence_conclusion")
    items = conclusion.get("evidence", []) if isinstance(conclusion, dict) else []
    statements = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            content = " ".join(content.split())
            if len(content) > 220:
                content = content[:217].rstrip() + "..."
            tool = item.get("tool")
            statements.append(f"{tool}: {content}" if isinstance(tool, str) and tool else content)
            if len(statements) == 3:
                break
    if statements:
        explanation = " ".join(statements)
        return explanation[:700], "evidence_conclusion.evidence"

    basis = result.get("answer_basis")
    if isinstance(basis, list) and basis:
        rendered = json.dumps(basis[:2], ensure_ascii=False, default=str)
        return rendered[:700], "answer_basis"

    report = result.get("evidence_report")
    if isinstance(report, dict):
        count = report.get("total_evidence", result.get("evidence_count", 0))
        tools = report.get("tools_used", [])
        tool_names = ", ".join(str(name) for name in tools[:4]) if isinstance(tools, list) else ""
        suffix = f"；使用工具：{tool_names}" if tool_names else ""
        return f"执行了 {result.get('rounds', 0)} 个查询节点，记录 {count} 条证据{suffix}。未返回可压缩的结构化依据。", "evidence_report"
    return "后端未返回可用的结构化依据，请使用 /run 查看完整证据。", "none"


@app.post("/answer")
def compact_answer(request: QTrouteRequest):
    """Return only the answer and a brief, evidence-derived explanation."""
    try:
        full = run(request)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=jsonable_encoder({
                "algorithm": "QTroute", "status": "error", "result": None,
                "error": {"code": exc.status_code, "detail": exc.detail}, "other": {},
            }),
        )
    answer = full.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return JSONResponse(
            status_code=502,
            content={"algorithm": "QTroute", "status": "error", "result": None,
                     "error": {"code": 502, "detail": "QTroute returned no answer."}, "other": {}},
        )
    explanation, explanation_source = _short_explanation(full)
    source_ref = full.get("source_ref")
    if not isinstance(source_ref, dict) or source_ref.get("dataset") != request.dataset:
        return JSONResponse(
            status_code=502,
            content={"algorithm": "QTroute", "status": "error", "result": None,
                     "error": {"code": 502, "detail": "QTroute returned an invalid dataset source reference."},
                     "other": {}},
        )
    return {
        "algorithm": "QTroute",
        "status": "ok",
        "result": {"answer": answer, "explanation": explanation, "source_ref": source_ref},
        "error": None,
        "other": {
            key: full[key]
            for key in ("query_id", "rounds", "evidence_count", "execution_timing", "ablation")
            if key in full
        } | {"explanation_source": explanation_source},
    }
