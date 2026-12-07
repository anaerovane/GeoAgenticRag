"""Small HTTP client for the versioned QTroute scoring service."""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def post_json(url: str, payload: dict, *, timeout: float = 600) -> dict:
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Accept": "application/json", "Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            value = json.load(response)
            status = response.status
    except HTTPError as exc:
        body = exc.read(2_000_000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Scoring API returned HTTP {exc.code}: {body}") from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"Scoring API request failed: {type(exc).__name__}: {exc}") from exc
    if status != 200 or not isinstance(value, dict):
        raise RuntimeError(f"Scoring API returned HTTP {status} with a non-object response.")
    return value


def score_one(base_url: str, payload: dict, *, timeout: float = 600) -> dict:
    request = score_request_v2(payload)
    reply = post_json(base_url.rstrip("/") + "/score", request, timeout=timeout)
    if (reply.get("status") not in {"scored", "partial", "unscorable"}
            or reply.get("question_id") != request.get("question_id")):
        raise RuntimeError(f"Scoring API returned an invalid score envelope: {reply}")
    return reply


def aggregate_run(base_url: str, payload: dict, *, timeout: float = 600) -> dict:
    request = aggregate_request_v2(payload)
    reply = post_json(base_url.rstrip("/") + "/aggregate", request, timeout=timeout)
    if reply.get("attempted") != len(request.get("rows", [])):
        raise RuntimeError(f"Scoring API returned an invalid aggregate envelope: {reply}")
    return reply


def score_in_process(payload: dict) -> dict:
    """Call the exact versioned /score implementation in-process.

    This is useful when inputs are large local objects that should not be
    serialized and retransmitted over HTTP for each query. Validation and the
    returned envelope are identical to the HTTP route.
    """
    from scoring.scoring_api import QuestionScoreRequest, score_question_v2

    reply = score_question_v2(QuestionScoreRequest(**score_request_v2(payload)))
    return reply.model_dump(mode="json")


def aggregate_in_process(payload: dict) -> dict:
    """Call the exact versioned /aggregate implementation in-process."""
    from scoring.scoring_api import QuestionAggregateRequest, aggregate_questions_v2

    reply = aggregate_questions_v2(QuestionAggregateRequest(**aggregate_request_v2(payload)))
    return reply.model_dump(mode="json")


def score_request_v2(payload: dict) -> dict:
    """Translate local runner metadata into the scorer-only public contract.

    Historical runner records may carry method/dataset labels for reports.
    They are deliberately stripped before the scoring endpoint is called.
    """
    if isinstance(payload.get("criteria"), list):
        criteria = [({"name": item} if isinstance(item, str) else item)
                    for item in payload["criteria"]]
    else:
        criterion = payload.get("metric", "auto")
        if criterion == "auto":
            response = payload.get("algorithm_response")
            prediction = response.get("result", {}) if isinstance(response, dict) else {}
            prediction_context = response.get("other", {}) if isinstance(response, dict) else {}
            if (isinstance(prediction_context, dict)
                    and isinstance(prediction_context.get("answer_basis"), (dict, list))):
                criterion = "mapqa_selected_entity"
            elif isinstance(prediction, dict) and isinstance(prediction.get("candidates"), list):
                criterion = "retrieval"
            else:
                criterion = "answer"
        criteria = [{"name": criterion, "options": payload.get("metric_options", {})}]

    response = payload.get("algorithm_response")
    if isinstance(response, dict):
        prediction = response.get("result")
        prediction_context = response.get("other", {})
        execution_status = "ok" if response.get("status") == "ok" and not response.get("error") else "error"
    else:
        prediction = payload.get("prediction")
        prediction_context = payload.get("prediction_context", {})
        execution_status = payload.get("execution_status", "ok")
    http_status = payload.get("algorithm_http_status", payload.get("http_status"))
    if not isinstance(http_status, int) or isinstance(http_status, bool) or not 100 <= http_status <= 599:
        http_status = None
    return {
        "contract_version": "2.0.0",
        "question_id": str(payload.get("question_id", "")),
        "question": str(payload.get("question", "")),
        "gold": payload.get("gold"),
        "gold_record": payload.get("gold_record") if isinstance(payload.get("gold_record"), dict) else {},
        "prediction": prediction if isinstance(prediction, dict) else {},
        "prediction_context": prediction_context if isinstance(prediction_context, dict) else {},
        "criteria": criteria,
        "execution_status": execution_status,
        "http_status": http_status,
    }


def aggregate_request_v2(payload: dict) -> dict:
    """Strip run identity and adapt retained score rows to the v2 envelope."""
    rows = []
    for source in payload.get("rows", []):
        if not isinstance(source, dict):
            continue
        row = {key: source[key] for key in ("question_id", "zero_metrics", "stratifiers") if key in source}
        scoring = source.get("scoring_response", source)
        if isinstance(scoring, dict) and not isinstance(scoring.get("criteria_results"), dict):
            # A saved v1 result can be re-aggregated without sending its run labels.
            profile = scoring.get("metric_type")
            if not isinstance(profile, str):
                metric_block = scoring.get("metrics")
                profile = metric_block.get("metric_type") if isinstance(metric_block, dict) else None
            if isinstance(profile, str):
                entry = {"status": scoring.get("status", "unscorable")}
                if isinstance(scoring.get("metrics"), dict):
                    entry["metrics"] = scoring["metrics"]
                if isinstance(scoring.get("denominator_metadata"), dict):
                    entry["denominator_metadata"] = scoring["denominator_metadata"]
                scoring = {"status": scoring.get("status", "unscorable"),
                           "question_id": scoring.get("question_id", row.get("question_id", "")),
                           "criteria_results": {profile: entry}}
        row["scoring_response"] = scoring
        rows.append(row)
    return {
        "contract_version": "2.0.0", "rows": rows,
        "failure_policy": payload.get("failure_policy", "scored_only"),
        "aggregation": payload.get("aggregation", "macro"),
        "runtime_observations": payload.get("runtime_observations", []),
    }


def score_mapqa_sequential_record(record: dict, *, algorithm: str, scorer_url: str | None = None) -> dict:
    """Score one saved MapQA sequential attempt without rerunning its backend."""
    dataset = str(record.get("dataset") or "mapqa_il")
    question_id = str(record.get("case") or record.get("id") or "")
    question = str(record.get("question") or question_id)
    response = record.get("response")
    response = response if isinstance(response, dict) else {}
    answer = response.get("answer")
    if answer is None:
        answer = ""
    http_status = record.get("http_status")
    is_success = http_status == 200
    detail = record.get("error_body", record.get("error", "request did not return HTTP 200"))
    payload = {
        "contract_version": "1.13.0", "algorithm": algorithm, "dataset": dataset,
        "question_id": question_id, "question": question,
        "gold": record.get("reference_answer"), "gold_record": {},
        "algorithm_response": {"algorithm": algorithm, "status": "ok" if is_success else "error",
            "error": None if is_success else {"detail": str(detail)},
            "result": {"answer": str(answer)},
            "other": {"attempt_observed": True, "backend_response": response,
                "manual_semantic_pass": record.get("manual_semantic_pass"),
                "manual_pass_reason": record.get("manual_pass_reason")}},
        "score_output_when_algorithm_failed": True,
        "algorithm_http_status": http_status,
        "source_ref": {"question_set": {"dataset": dataset, "question_id": question_id,
            "source_file": record.get("source_name", record.get("source_file")),
            "source_sha256": record.get("source_sha256")}},
        "metric": "mapqa_sequential_acceptance",
    }
    if not question_id:
        raise ValueError("A saved MapQA sequential attempt must have case or id")
    return score_one(scorer_url, payload) if scorer_url else score_in_process(payload)
