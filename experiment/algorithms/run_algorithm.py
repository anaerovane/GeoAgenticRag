#!/usr/bin/env python3
"""Call any QTroute experiment adapter through the shared HTTP contract."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ALGORITHMS = (
    "BM25", "DPR", "GeoAgenticRAG", "GeoGraphRAG", "GeoQA2",
    "MapQA-OSM", "QTroute", "Random", "SpatialRAG",
)


def request_json(url: str, *, payload: dict | None = None, timeout: float = 600) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=data, headers={
        "Accept": "application/json",
        **({"Content-Type": "application/json"} if data is not None else {}),
    }, method="POST" if data is not None else "GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read(65536).decode("utf-8", errors="replace"))
        except (ValueError, OSError):
            detail = {"detail": "The algorithm endpoint returned a non-JSON error."}
        raise RuntimeError(json.dumps({"http_status": exc.code, "response": detail},
                                      ensure_ascii=False)) from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"Request to the configured endpoint failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("The algorithm endpoint returned a non-object JSON response.")
    return result


def read_object(value: str | None, label: str) -> dict:
    if value is None:
        return {}
    try:
        parsed = json.loads(value)
    except (OSError, json.JSONDecodeError) as exc:
        try:
            parsed = json.loads(Path(value).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as file_exc:
            raise ValueError(f"{label} must be a JSON object or a path to one: {file_exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return parsed


def read_array(value: str | None, label: str) -> list:
    if value is None:
        return []
    try:
        parsed = json.loads(value)
    except (OSError, json.JSONDecodeError) as exc:
        try:
            parsed = json.loads(Path(value).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as file_exc:
            raise ValueError(f"{label} must be a JSON array or a path to one: {file_exc}") from exc
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise ValueError(f"{label} must contain an array of JSON objects.")
    return parsed


def validate_success(response: dict, algorithm: str, expected_dataset: str) -> dict:
    if response.get("algorithm") != algorithm:
        raise RuntimeError(f"Algorithm response mismatch: requested {algorithm!r}, "
                           f"received {response.get('algorithm')!r}.")
    if response.get("status") == "error":
        error = response.get("error")
        if not isinstance(error, dict) or not isinstance(error.get("code"), int) or "detail" not in error:
            raise RuntimeError("The algorithm returned a malformed error envelope.")
        raise RuntimeError(json.dumps({"http_status": error["code"], "response": response},
                                      ensure_ascii=False))
    result = response.get("result")
    if response.get("status") != "ok" or not isinstance(result, dict) or response.get("error") is not None:
        raise RuntimeError("The algorithm returned a malformed success envelope.")
    if "source_ref" not in result:
        raise RuntimeError("The successful result is missing result.source_ref.")
    reference = result["source_ref"]
    if not isinstance(reference, dict):
        raise RuntimeError("result.source_ref must be a JSON object.")
    if reference.get("dataset") != expected_dataset:
        raise RuntimeError("The result source_ref identifies a different dataset.")
    return response


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Call a QTroute algorithm HTTP adapter using the common POST /run contract."
    )
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument("question", nargs="?", help="Question or retrieval query")
    parser.add_argument("--url", required=True, help="Base URL of the selected algorithm API")
    parser.add_argument("--dataset", help="Registered dataset ID")
    parser.add_argument("--region")
    parser.add_argument("--top-k", type=int, help="Candidate count, where supported")
    parser.add_argument("--filters", help="Common filter array as JSON or a JSON file path")
    parser.add_argument("--other", help="Algorithm-specific JSON object or a JSON file path")
    parser.add_argument("--records", help="Inline records JSON array or a JSON file path")
    parser.add_argument("--source-ref", help="Source reference JSON object or a JSON file path")
    parser.add_argument("--health", action="store_true", help="Check the algorithm API health/configuration")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    try:
        if args.health:
            if args.question is not None:
                parser.error("Do not provide a question with --health.")
            output = request_json(base + "/health", timeout=args.timeout)
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0 if not output.get("missing_configuration") else 2
        if not args.question:
            parser.error("A question or retrieval query is required unless --health is used.")
        if not args.dataset:
            parser.error("--dataset is required for an algorithm query.")
        payload = {"question": args.question, "other": read_object(args.other, "--other")}
        if args.dataset is not None:
            payload["dataset"] = args.dataset
        if args.region is not None:
            payload["region"] = args.region
        if args.top_k is not None:
            if args.top_k <= 0:
                parser.error("--top-k must be positive.")
            payload["top_k"] = args.top_k
        if args.filters is not None:
            payload["filters"] = read_array(args.filters, "--filters")
        if args.records is not None:
            payload["records"] = read_array(args.records, "--records")
        if args.source_ref is not None:
            payload["source_ref"] = read_object(args.source_ref, "--source-ref")

        response = request_json(base + "/run", payload=payload, timeout=args.timeout)
        validate_success(response, args.algorithm, args.dataset)
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return 0
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
