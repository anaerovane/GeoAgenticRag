#!/usr/bin/env python3
"""Run a dataset -> algorithm -> unified scorer benchmark through the shared APIs."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
EXPERIMENT_ROOT = HERE.parent
LOG_DIR = EXPERIMENT_ROOT / "log"
ALGORITHM_ROUTES = {
    "BM25": "bm25", "DPR": "dpr", "GeoAgenticRAG": "geoagenticrag",
    "GeoGraphRAG": "geographrag", "GeoQA2": "geoqa2", "MapQA-OSM": "mapqa-osm",
    "QTroute": "qtroute", "Random": "random", "SpatialRAG": "spatialrag",
}


def algorithm_request_payload(algorithm: str, question: dict, dataset: str,
                              top_k: int, filters: list[dict], other: dict) -> dict:
    """Build the shared request envelope without sending unsupported fields.

    Every algorithm uses the same /run route and response envelope. Optional
    common fields are included only when the selected adapter declares support;
    algorithm-specific parameters remain under ``other`` and are validated by
    that adapter.
    """
    # Import the same request capability registry used by the API adapters so
    # the benchmark client cannot drift into sending fields an adapter rejects.
    from api_support import SUPPORTED_COMMON_FIELDS, SUPPORTED_OTHER_FIELDS

    if algorithm not in SUPPORTED_COMMON_FIELDS:
        raise ValueError(f"No shared request contract is registered for {algorithm!r}.")
    unknown = set(other) - SUPPORTED_OTHER_FIELDS[algorithm]
    if unknown:
        raise ValueError(
            f"Unsupported other field(s) for {algorithm}: {', '.join(sorted(unknown))}."
        )

    candidates = {
        "question": question["question"],
        "dataset": dataset,
        "region": question.get("region"),
        "top_k": top_k,
        "filters": filters,
    }
    supported = SUPPORTED_COMMON_FIELDS[algorithm]
    payload = {key: value for key, value in candidates.items()
               if key in supported and value is not None}
    payload["other"] = other
    return payload


def request_json(url: str, payload: dict, timeout: float) -> tuple[int, dict]:
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Accept": "application/json", "Content-Type": "application/json"},
                      method="POST")
    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as exc:
        response = exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"{url}: {type(exc).__name__}: {exc}") from exc
    with response:
        try:
            body = json.load(response)
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"{url}: response is not valid JSON") from exc
        if not isinstance(body, dict):
            raise RuntimeError(f"{url}: response must be a JSON object")
        return getattr(response, "status", getattr(response, "code", 200)), body


def append_log(record: dict) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / "benchmark_runs.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch benchmark questions, run one selected algorithm, and score through the unified APIs."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18090",
                        help="Base URL of the managed Experiment gateway.")
    parser.add_argument("--dataset", required=True, help="Registered question-set ID.")
    parser.add_argument("--algorithm", required=True, choices=sorted(ALGORITHM_ROUTES))
    parser.add_argument("--criteria", required=True, nargs="+",
                        help="One or more registered scoring criterion names.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--other", default="{}", help="Algorithm-specific shared-contract JSON object.")
    parser.add_argument("--filters", default="[]", help="Common dataset filter array as JSON.")
    args = parser.parse_args()
    if args.offset < 0 or not 1 <= args.limit <= 500 or args.top_k <= 0:
        parser.error("offset must be nonnegative, limit must be 1..500, and top-k must be positive")
    try:
        other = json.loads(args.other)
    except json.JSONDecodeError as exc:
        parser.error(f"--other must be a JSON object: {exc}")
    if not isinstance(other, dict):
        parser.error("--other must be a JSON object")
    try:
        filters = json.loads(args.filters)
    except json.JSONDecodeError as exc:
        parser.error(f"--filters must be a JSON array: {exc}")
    if not isinstance(filters, list) or any(not isinstance(item, dict) for item in filters):
        parser.error("--filters must be an array of JSON objects")

    base = args.base_url.rstrip("/")
    stamp = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    record: dict = {
        "timestamp": stamp, "dataset": args.dataset, "algorithm": args.algorithm,
        "criteria": args.criteria, "offset": args.offset, "limit": args.limit,
        "status": "error", "questions": [],
    }
    try:
        http_status, page = request_json(f"{base}/v1/data/questions", {
            "dataset": args.dataset, "offset": args.offset, "limit": args.limit,
        }, args.timeout)
        if http_status != 200 or page.get("status") != "ok":
            raise RuntimeError(f"question API HTTP {http_status}: {page}")
        envelope = page.get("result")
        questions = envelope.get("questions") if isinstance(envelope, dict) else None
        if not isinstance(questions, list) or not questions:
            raise RuntimeError(f"question API returned no questions: {page}")
        record["question_source_ref"] = envelope.get("source_ref", {})

        score_rows = []
        for question in questions:
            if not isinstance(question, dict) or not all(
                    isinstance(question.get(key), str) and question[key]
                    for key in ("question_id", "question")):
                raise RuntimeError("question API returned a malformed question item")
            algorithm_payload = algorithm_request_payload(
                args.algorithm, question, args.dataset, args.top_k, filters, other
            )
            route = ALGORITHM_ROUTES[args.algorithm]
            status, answer = request_json(f"{base}/v1/{route}/run", algorithm_payload, args.timeout)
            if status != 200 or answer.get("algorithm") != args.algorithm:
                valid_error = (answer.get("status") == "error"
                               and isinstance(answer.get("error"), dict)
                               and answer["error"].get("code") == status)
                if not valid_error:
                    raise RuntimeError(f"algorithm API HTTP {status}: {answer}")
            elif answer.get("status") == "ok":
                result = answer.get("result")
                source_ref = result.get("source_ref") if isinstance(result, dict) else None
                if not isinstance(source_ref, dict) or source_ref.get("dataset") != args.dataset:
                    raise RuntimeError("algorithm returned a success envelope for a different or missing dataset")

            gold = question.get("gold")
            gold_record = question.get("gold_record")
            if not isinstance(gold_record, dict):
                gold_record = question
            succeeded = answer.get("status") == "ok" and isinstance(answer.get("result"), dict)
            scoring_payload = {
                "question_id": question["question_id"], "question": question["question"],
                "gold": gold, "gold_record": gold_record,
                "prediction": answer.get("result") if isinstance(answer.get("result"), dict) else {},
                "prediction_context": answer.get("other", {}) if isinstance(answer.get("other"), dict) else {},
                "criteria": args.criteria, "execution_status": "ok" if succeeded else "error",
                "http_status": status,
            }
            score_status, score = request_json(f"{base}/v1/scorer/score", scoring_payload, args.timeout)
            if score_status != 200 or score.get("question_id") != question["question_id"]:
                raise RuntimeError(f"scoring API HTTP {score_status}: {score}")
            score_rows.append({"question_id": question["question_id"], "scoring_response": score})
            record["questions"].append({
                "question": question, "algorithm_response": answer, "scoring_response": score,
            })

        aggregate_status, aggregate = request_json(f"{base}/v1/scorer/aggregate", {
            "rows": score_rows, "failure_policy": "scored_only", "aggregation": "macro",
        }, args.timeout)
        if aggregate_status != 200:
            raise RuntimeError(f"aggregate API HTTP {aggregate_status}: {aggregate}")
        record["aggregate"] = aggregate
        record["status"] = "ok"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    log_path = append_log(record)
    print(json.dumps({
        "status": record["status"], "dataset": args.dataset, "algorithm": args.algorithm,
        "questions": len(record["questions"]), "aggregate": record.get("aggregate"),
        "error": record.get("error"), "log": str(log_path),
    }, ensure_ascii=False, indent=2))
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
