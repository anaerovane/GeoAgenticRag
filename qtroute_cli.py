#!/usr/bin/env python3
"""Run a QTroute query over SSE, print live progress, and save the final JSON."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _short(value: object, limit: int = 360) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _print_event(event: str, data: dict) -> None:
    node = data.get("node_id")
    if event == "query_started":
        print(f"[query] id={data.get('query_id', '?')}", flush=True)
    elif event == "planning":
        print(f"[planning] {data.get('message', 'planning')}", flush=True)
    elif event == "tree":
        print("[tree] plan updated", flush=True)
    elif event == "node_start":
        print(f"[start] {node}: {_short(data.get('query', ''))}", flush=True)
    elif event == "node_stage":
        print(f"[{data.get('stage', 'stage')}] {node}: {data.get('state', '')}", flush=True)
    elif event == "node_retrieve":
        nodes = data.get("retrieved_nodes") or []
        print(f"[retrieve] {node}: {len(nodes)} description nodes", flush=True)
    elif event == "node_tool":
        print(f"[tool] {node} {data.get('tool', '')}: {_short(data.get('result', ''))}", flush=True)
    elif event == "node_result":
        print(f"[complete] {node} ({data.get('tool_status', 'unknown')}): "
              f"{_short(data.get('summary', ''))}", flush=True)
    elif event == "node_decision":
        print(f"[JEV] {node}: {data.get('action', '')} — {_short(data.get('reason', ''))}", flush=True)
    elif event == "node_added":
        child = data.get("node") or {}
        print(f"[tree] added {child.get('node_id', 'node')} under {data.get('parent_id', '?')}", flush=True)
    elif event == "node_deleted":
        print(f"[tree] pruned {node}: {_short(data.get('reason', ''))}", flush=True)
    elif event == "evidence":
        print(f"[evidence] {data.get('type', '')} {data.get('evidence_id', '')}: "
              f"{_short(data.get('summary', ''))}", flush=True)
    elif event == "answer":
        print("\n[answer]\n" + str(data.get("answer", "")), flush=True)
    elif event == "done":
        print(f"[done] rounds={data.get('rounds', 0)}, "
              f"evidence={data.get('evidence_count', 0)}", flush=True)
    elif event == "error":
        print(f"[error] {data.get('message', 'query failed')}", file=sys.stderr, flush=True)
    elif event != "result":
        print(f"[{event}] {_short(data)}", flush=True)


def _save_json(output_dir: Path, query_id: str, payload: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{query_id}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream QTroute query progress to the terminal and save the final response JSON."
    )
    parser.add_argument("query", nargs="?", help="Question to send to QTroute")
    parser.add_argument("--url", default=os.getenv("QTROUTE_URL", "http://127.0.0.1:18080"),
                        help="QTroute base URL (default: QTROUTE_URL or localhost:18080)")
    parser.add_argument("--dataset", default="mapqa", choices=("mapqa", "tourismqa", "singapore"))
    parser.add_argument("--mode", default="report", choices=("report", "fast"))
    parser.add_argument("--answer-format", default="text", choices=("text", "ranked_pois"))
    parser.add_argument("--region", help="Optional region constraint")
    parser.add_argument("--scenario", help="Optional scenario as a JSON object")
    parser.add_argument("--output-dir", default="query-results",
                        help="Directory for final response JSON files (default: ./query-results)")
    parser.add_argument("--timeout", type=float, default=3600,
                        help="HTTP read timeout in seconds (default: 3600)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list-datasets", action="store_true", help="List loaded datasets")
    actions.add_argument("--memory", metavar="QUERY_ID", help="Read a saved query's short-term memory")
    args = parser.parse_args()
    if args.list_datasets or args.memory:
        if args.query:
            parser.error("Do not supply a question with --list-datasets or --memory")
        from urllib.parse import quote

        path = "/api/v1/datasets" if args.list_datasets else (
            "/api/v1/query/" + quote(args.memory, safe="") + "/memory?"
            + urlencode({"dataset_id": args.dataset})
        )
        try:
            with urlopen(args.url.rstrip("/") + path, timeout=args.timeout) as response:
                print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
            return 0
        except HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}", file=sys.stderr)
            return 1
        except (OSError, ValueError) as exc:
            print(f"Request failed: {exc}", file=sys.stderr)
            return 1
    if args.query is None:
        parser.error("Supply a question, --list-datasets, or --memory QUERY_ID.")

    payload = {
        "query": args.query,
        "dataset_id": args.dataset,
        "mode": args.mode,
        "answer_format": args.answer_format,
    }
    if args.region is not None:
        payload["region"] = args.region
    if args.scenario is not None:
        try:
            payload["scenario"] = json.loads(args.scenario)
        except json.JSONDecodeError as exc:
            parser.error(f"--scenario must be valid JSON: {exc}")
        if not isinstance(payload["scenario"], dict):
            parser.error("--scenario must be a JSON object")

    base_url = args.url.rstrip("/")
    endpoint = base_url + "/api/v1/query/stream?" + urlencode({"include_result": "true"})
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    query_id = None
    final_result = None
    failure = None
    try:
        with urlopen(request, timeout=args.timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                message = json.loads(line[5:].strip())
                event = message.get("event", "unknown")
                data = message.get("data") or {}
                if event == "query_started":
                    query_id = data.get("query_id")
                elif event == "result":
                    final_result = data
                elif event == "error":
                    failure = data.get("message", "query failed")
                _print_event(event, data)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        print(f"Request/stream failed: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    if final_result is not None:
        query_id = str(final_result.get("query_id") or query_id or "query")
        saved = _save_json(output_dir, query_id, final_result)
        print(f"[saved] {saved.resolve()}", flush=True)
        return 0

    query_id = str(query_id or "unknown")
    error_payload = {
        "query_id": query_id,
        "dataset_id": args.dataset,
        "query": args.query,
        "error": failure or "SSE ended without a final result event",
    }
    saved = _save_json(output_dir, query_id, error_payload)
    print(f"[saved error] {saved.resolve()}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
