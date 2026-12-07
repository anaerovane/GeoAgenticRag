#!/usr/bin/env python3
"""Local benchmark adaptation of GeoAgentic-RAG's multi-agent workflow.

The paper's source code was not available during reproduction. This runner
reuses persisted, gold-free Spatial-RAG candidate pools and applies four
separate roles: demand parsing (local JEV), data retrieval (candidate pool),
spatial analysis (geometry/distance evidence), reasoning (local cross-encoder),
and supervisor validation. It is an independent local adaptation, not the
authors' implementation. Gold labels are opened only after all predictions
for a dataset have been persisted.
"""
from __future__ import annotations

import sys as _qtroute_bootstrap_sys
from pathlib import Path as _qtroute_bootstrap_path
for _qtroute_root in _qtroute_bootstrap_path(__file__).resolve().parents:
    if ((_qtroute_root / "algorithms" / "api_support.py").is_file()
            and (_qtroute_root / "scoring" / "scoring_api_client.py").is_file()):
        _qtroute_bootstrap_sys.path.insert(0, str(_qtroute_root))
        _qtroute_bootstrap_sys.path.insert(0, str(_qtroute_root / "algorithms"))
        break

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = (Path(__file__).resolve().parents[3] / 'method/GeoAgenticRAG/other/run.py').parents[2]
RUN_ROOT = ROOT / "runs" / "geoagentic_rag_local_adaptation_20261026"
LOCAL_JEV_URL = os.getenv("GEOAGENTIC_JEV_URL", "http://127.0.0.1:8110/jev/v1/chat/completions")
LOCAL_RERANK_URL = os.getenv("GEOAGENTIC_RERANK_URL", "http://127.0.0.1:8110/reranker/v1/score")
JEV_MODEL = os.getenv("GEOAGENTIC_JEV_MODEL", "jev")
RERANK_MODEL = os.getenv("GEOAGENTIC_RERANK_MODEL", "reranker")

SOURCES = {
    "mapqa_il": ROOT / "runs/spatialrag_mapqa_recall50_20261025_v2/cases",
    "geoquestions": ROOT / "runs/geoquestions_spatialrag_fast_20261026/cases",
    "mapqa_ame": ROOT / "runs/mapqa_ame_spatialrag_20261026_v4/cases",
    "tourismqa": ROOT / "runs/tourismqa_spatialrag_trainonly_20261026/cases",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=True, default=str, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def files_for(dataset: str) -> list[Path]:
    folder = SOURCES[dataset]
    if dataset == "mapqa_il":
        return sorted(folder.glob("test_il_dpr_cased_*.json"))
    if dataset == "mapqa_ame":
        return sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
    return sorted(folder.glob("test_*.json"))


def read_inference_case(dataset: str, path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if dataset == "mapqa_il":
        qid, question, candidates = raw["case"], raw["question"], raw.get("retrieved", [])
        context = "Illinois, USA"
    elif dataset == "geoquestions":
        qid, question, candidates = str(raw["id"]), raw["question"], raw.get("top50", [])
        context = ""
    elif dataset == "mapqa_ame":
        qid, question, candidates = raw["id"], raw["question"], raw.get("retrieved", [])
        context = "Illinois, USA"
    else:
        qid, question, candidates = str(raw["id"]), raw["question"], raw.get("retrieved", [])
        context = str(raw.get("city", ""))
    # Only these fields enter inference. The saved source records may contain
    # scoring-only labels, which are deliberately excluded here.
    docs = []
    for item in candidates:
        title = str(item.get("title", "")).strip()
        content = str(item.get("content", "")).strip()
        if not title and not content:
            continue
        score_obj = item.get("scores") or {}
        score = score_obj.get("hybrid", item.get("hybrid_score", item.get("score", 0.0)))
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0
        distance = item.get("spatial_distance_m")
        try:
            distance = float(distance) if distance is not None else None
        except (TypeError, ValueError):
            distance = None
        docs.append({
            "id": str(item.get("id", title)), "title": title, "content": content,
            "geometry": item.get("geometry"), "geom_wkt": item.get("geom_wkt"),
            "metadata": item.get("metadata") or {}, "base_score": score,
            "spatial_score": score_obj.get("spatial"), "spatial_distance_m": distance,
        })
    return {"dataset": dataset, "id": str(qid), "question": str(question),
            "context": context, "candidate_pool": docs, "source_artifact": str(path)}


def post_json(url: str, payload: dict, timeout: float) -> dict:
    encoded = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    request = urllib.request.Request(url, data=encoded, headers={"Content-Type": "application/json"}, method="POST")
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == 3:
                raise
        time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"request failed after retries: {last_error}")


def parse_demand(question: str, context: str, usage: list | None = None) -> dict:
    prompt = (
        "Parse the user's geographic retrieval request into a compact JSON object. "
        "Do not answer the question and do not invent facts. Return exactly these keys: "
        "intent (at most 8 words), target_terms (array of at most 3 short strings), "
        "anchor_terms (array of at most 3 short strings), "
        "spatial_relation (one of none, near, within, north_of, south_of, east_of, west_of, "
        "intersection, compare, distance), radius_m (number or null), needs_spatial_analysis (boolean). "
        "Use an empty array when a field is absent.\n"
        f"Region context: {context or 'not supplied'}\nQuestion: {question}"
    )
    parsed = None
    last_output = ""
    for attempt in range(3):
        response = post_json(LOCAL_JEV_URL, {
            "model": JEV_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 384,
            "response_format": {"type": "json_object"},
        }, timeout=90)
        if usage is not None:
            usage.append({"stage": "demand", "usage": response.get("usage")})
        content = response["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        text = str(content).strip()
        last_output = text
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                break
            except json.JSONDecodeError:
                pass
        if attempt < 2:
            time.sleep(attempt + 1)
    if parsed is None:
        raise ValueError(f"JEV demand parser returned no JSON object after 3 attempts; last_output={last_output[:240]!r}")
    allowed = {"none", "near", "within", "north_of", "south_of", "east_of", "west_of", "intersection", "compare", "distance"}
    relation = str(parsed.get("spatial_relation", "none")).casefold()
    if relation not in allowed:
        raise ValueError(f"JEV returned unsupported spatial_relation: {relation}")
    target = parsed.get("target_terms", [])
    anchors = parsed.get("anchor_terms", [])
    if not isinstance(target, list) or not isinstance(anchors, list):
        raise ValueError("JEV target_terms/anchor_terms must be arrays")
    radius = parsed.get("radius_m")
    if radius is not None and (not isinstance(radius, (int, float)) or not math.isfinite(float(radius)) or radius < 0):
        raise ValueError("JEV radius_m must be a nonnegative number or null")
    return {"intent": str(parsed.get("intent", "")),
            "target_terms": [str(x) for x in target[:8]],
            "anchor_terms": [str(x) for x in anchors[:8]],
            "spatial_relation": relation,
            "radius_m": float(radius) if radius is not None else None,
            "needs_spatial_analysis": bool(parsed.get("needs_spatial_analysis", relation != "none"))}


def rerank(question: str, context: str, demand: dict, candidates: list[dict], usage: list | None = None) -> list[dict]:
    if not candidates:
        return []
    query = "\n".join(x for x in [context, question, "Spatial intent: " + demand["intent"],
                                  "Target terms: " + ", ".join(demand["target_terms"])] if x)
    documents = [" ".join(x for x in [d["title"], d["content"]] if x)[:1800] for d in candidates]
    response = post_json(LOCAL_RERANK_URL, {
        "model": RERANK_MODEL,
        "queries": query,
        "documents": documents,
        "encoding_format": "float",
    }, timeout=120)
    if usage is not None:
        usage.append({"stage": "rerank", "usage": response.get("usage")})
    data = response.get("data")
    if not isinstance(data, list) or len(data) != len(candidates):
        raise ValueError(f"reranker returned {len(data) if isinstance(data, list) else 'invalid'} scores for {len(candidates)} candidates")
    by_index = {int(row["index"]): float(row["score"]) for row in data}
    if set(by_index) != set(range(len(candidates))):
        raise ValueError("reranker indices do not form a complete candidate permutation")
    raw_scores = [by_index[i] for i in range(len(candidates))]
    lo, hi = min(raw_scores), max(raw_scores)
    rerank_norm = [(s - lo) / (hi - lo) if hi > lo else 0.5 for s in raw_scores]
    base_scores = [float(d.get("base_score", 0.0)) for d in candidates]
    blo, bhi = min(base_scores), max(base_scores)
    base_norm = [(s - blo) / (bhi - blo) if bhi > blo else 0.5 for s in base_scores]
    has_spatial = bool(demand["needs_spatial_analysis"])
    spatial_norm = []
    radius = demand["radius_m"] or 1000.0
    for d in candidates:
        provided = d.get("spatial_score")
        distance = d.get("spatial_distance_m")
        if provided is not None:
            try:
                spatial_norm.append(max(0.0, min(1.0, float(provided))))
                continue
            except (TypeError, ValueError):
                pass
        if distance is not None:
            spatial_norm.append(math.exp(-max(distance, 0.0) / max(radius, 1.0)))
        else:
            spatial_norm.append(0.0)
    results = []
    for i, original in enumerate(candidates):
        # Intent parsing controls whether geometry evidence participates. The
        # fixed weights are frozen before scoring and never use gold labels.
        final = 0.65 * rerank_norm[i] + 0.25 * base_norm[i]
        if has_spatial:
            final += 0.10 * spatial_norm[i]
        item = {**original, "geoagentic_score": final,
                "cross_encoder_score": raw_scores[i],
                "spatial_analysis_score": spatial_norm[i] if has_spatial else None}
        results.append(item)
    results.sort(key=lambda x: (-x["geoagentic_score"], x["id"]))
    return results


def run_one(case: dict, output: Path) -> dict:
    path = output / (re.sub(r"[^A-Za-z0-9_.-]+", "_", case["id"]) + ".json")
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("id") == case["id"] and old.get("status") == "completed":
                return old
        except (OSError, json.JSONDecodeError):
            pass
    trace = [{"agent": "SupervisorAgent", "event": "start"}]
    record = {"dataset": case["dataset"], "id": case["id"], "question": case["question"],
              "context": case["context"], "status": "running", "trace": trace,
              "candidate_pool_size": len(case["candidate_pool"])}
    started = time.monotonic()
    try:
        trace.append({"agent": "DemandIdentifier", "event": "parse"})
        demand = parse_demand(case["question"], case["context"])
        trace.append({"agent": "DataRetrievalAgent", "event": "candidate_pool_loaded",
                      "count": len(case["candidate_pool"]), "source": "gold-free persisted Spatial-RAG retrieval artifacts"})
        trace.append({"agent": "SpatialAnalysisAgent", "event": "spatial_evidence_scored",
                      "enabled": demand["needs_spatial_analysis"], "relation": demand["spatial_relation"]})
        trace.append({"agent": "ReasoningAgent", "event": "cross_encoder_rank"})
        ranked = rerank(case["question"], case["context"], demand, case["candidate_pool"])
        ids = [item["id"] for item in ranked]
        if len(ids) != len(set(ids)) or set(ids) != {item["id"] for item in case["candidate_pool"]}:
            raise ValueError("SupervisorAgent rejected an incomplete/duplicate candidate ranking")
        trace.append({"agent": "SupervisorAgent", "event": "ranking_validated"})
        record.update(status="completed", demand=demand, ranked=ranked,
                      predictions=[item["title"] for item in ranked])
    except Exception as exc:
        trace.append({"agent": "SupervisorAgent", "event": "failed", "error": f"{type(exc).__name__}: {exc}"})
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc), demand=None,
                      ranked=[], predictions=[])
    record["elapsed_seconds"] = time.monotonic() - started
    atomic_json(path, record)
    return record


def load_cases(dataset: str) -> list[dict]:
    paths = files_for(dataset)
    cases = [read_inference_case(dataset, p) for p in paths]
    ids = [item["id"] for item in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate question IDs in {dataset} candidate pool")
    return cases


def score_name_dataset(dataset: str, cases: list[dict], records: list[dict], scorer_url: str) -> dict:
    from collections import Counter
    norm = lambda x: " ".join(re.findall(r"[a-z0-9]+", str(x).casefold()))
    record_by_id = {r["id"]: r for r in records}
    if dataset == "mapqa_il":
        gold_by_id = {}
        for p in files_for(dataset):
            source = json.loads(p.read_text(encoding="utf-8"))
            gold_by_id[str(source["case"])] = source.get("scoring_only_relevant_names", [])
    elif dataset == "mapqa_ame":
        source_gold = json.loads((ROOT / "prepared/mapqa_raw_csv_v2/gold.scoring_only.json").read_text(encoding="utf-8"))
        gold_by_id = {str(k): v.get("relevant_names", []) for k, v in source_gold.items()}
    else:
        gold_by_id = {}
        for p in files_for(dataset):
            source = json.loads(p.read_text(encoding="utf-8"))
            gold_by_id[str(source["id"])] = source.get("scoring_only_gold_names", [])
    per = []
    total_gold = total_retrieved = 0
    api_rows = []
    algorithms_root = next((parent for parent in Path(__file__).resolve().parents
                            if (parent.name == "algorithms" and (parent.parent / "scoring" / "scoring_api_client.py").is_file())), None)
    if algorithms_root is None:
        raise RuntimeError("Could not locate the shared QTroute scoring API client.")
    if str(algorithms_root) not in sys.path:
        sys.path.insert(0, str(algorithms_root))
    from scoring.scoring_api_client import aggregate_run, score_one
    for case in cases:
        rec = record_by_id.get(case["id"], {})
        pred = [norm(x) for x in rec.get("predictions", []) if norm(x)]
        gold = {norm(x) for x in gold_by_id.get(case["id"], []) if norm(x)}
        if not gold:
            continue
        row = {}
        for k in (1, 5, 10, 50):
            found = len(set(pred[:k]) & gold)
            row[f"recall@{k}"] = found / len(gold)
            row[f"hit@{k}"] = float(found > 0)
        first_rank = next((i + 1 for i, name in enumerate(pred) if name in gold), None)
        row["mrr"] = 1 / first_rank if first_rank else 0.0
        dcg = sum((1 / math.log2(i + 2)) for i, name in enumerate(pred[:10]) if name in gold)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
        row["ndcg@10"] = dcg / idcg if idcg else 0.0
        row["exact_set@10"] = float(set(pred[:10]) == gold)
        row["reference_name_hit"] = float(any(name in " ".join(pred[:10]) for name in gold))
        row["precision@10"] = len(set(pred[:10]) & gold) / 10
        row["mean_query_recall@10"] = row["recall@10"]
        row["mean_query_precision@10"] = row["precision@10"]
        row["gold_count"] = len(gold)
        row["retrieved_gold@10"] = len(set(pred[:10]) & gold)
        api_response = score_one(scorer_url, {
            "contract_version": "1.6.0", "algorithm": "GeoAgenticRAG", "dataset": dataset,
            "question_id": str(case["id"]), "question": str(case["question"]),
            "gold": gold_by_id.get(case["id"], []), "gold_record": {"id": case["id"]},
            "algorithm_response": {
                "algorithm": "GeoAgenticRAG",
                "status": "ok" if rec.get("status") == "completed" else "error",
                "error": None if rec.get("status") == "completed" else
                {"detail": rec.get("error", rec.get("status", "failed"))},
                "result": {"candidates": rec.get("predictions", [])}},
            "source_ref": {"question_set": {"dataset": dataset, "question_id": str(case["id"]),
                                               "question_source": case.get("source_artifact")},
                           "algorithm": {"dataset": dataset, "run_id": rec.get("id")}},
            "metric": "geoagentic_name_retrieval",
        })
        if api_response["status"] == "scored":
            for metric_name, expected in row.items():
                actual = api_response["metrics"].get(metric_name)
                if metric_name in {"gold_count", "retrieved_gold@10"}:
                    if actual != expected:
                        raise AssertionError(f"GeoAgenticRAG API/legacy mismatch for {case['id']}/{metric_name}: "
                                             f"{expected} != {actual}")
                elif not isinstance(actual, (int, float)) or not math.isclose(
                        float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
                    raise AssertionError(f"GeoAgenticRAG API/legacy mismatch for {case['id']}/{metric_name}: "
                                         f"{expected} != {actual}")
        elif rec.get("status") == "completed":
            raise RuntimeError(f"Scorer rejected completed GeoAgenticRAG case {case['id']}: "
                               f"{api_response.get('reason')}")
        saved_case = RUN_ROOT / dataset / "cases" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", case["id"]) + ".json")
        if saved_case.is_file():
            saved_record = json.loads(saved_case.read_text(encoding="utf-8"))
            saved_record["scoring_api_per_question"] = api_response
            atomic_json(saved_case, saved_record)
        api_rows.append({"algorithm": "GeoAgenticRAG", "dataset": dataset,
                         "scoring_response": api_response})
        per.append(row)
        total_gold += len(gold)
        total_retrieved += row["retrieved_gold@10"]
    n = len(per)
    metrics = {key: sum(row[key] for row in per) / max(n, 1) for key in per[0] if key not in {"gold_count", "retrieved_gold@10"}}
    metrics["micro_recall@10"] = total_retrieved / max(total_gold, 1)
    metrics["scored_questions"] = n
    metrics["attempted_questions"] = len(cases)
    metrics["failed_questions"] = sum(r.get("status") != "completed" for r in records)
    # Failed cases remain in the denominator as empty rankings.
    if n != len(cases):
        raise ValueError(f"Scorer found {n}/{len(cases)} gold records for {dataset}")
    api_aggregate = aggregate_run(scorer_url, {
        "contract_version": "1.6.0", "algorithm": "GeoAgenticRAG", "dataset": dataset,
        "rows": api_rows, "failure_policy": "all_attempted_zero", "aggregation": "macro",
        "source_ref": {"question_set": {"dataset": dataset}},
    })
    for metric_name, expected in metrics.items():
        if metric_name in {"scored_questions", "attempted_questions", "failed_questions"}:
            continue
        actual = api_aggregate["metrics"].get(metric_name)
        if not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"GeoAgenticRAG API/legacy aggregate mismatch {dataset}/{metric_name}: "
                                 f"{expected} != {actual}")
    for metric_name in list(metrics):
        if metric_name in api_aggregate["metrics"]:
            metrics[metric_name] = api_aggregate["metrics"][metric_name]
    metrics["scoring_api_aggregate"] = api_aggregate
    metrics["scoring_api_metric_profile"] = "geoagentic_name_retrieval"
    return metrics


def score_geoquestions(cases: list[dict], records: list[dict], output: Path,
                       scorer_url: str) -> dict:
    from reproduce_geoquestions_spatialrag import score_saved_cases
    by_id = {r["id"]: r for r in records}
    case_dir = output / "scoring_view"
    case_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        rec = by_id[case["id"]]
        # Keep the public document structure used by the official scorer.
        doc_by_id = {d["id"]: d for d in case["candidate_pool"]}
        ranked = [doc_by_id[d["id"]] for d in rec.get("ranked", []) if d.get("id") in doc_by_id]
        scoring_docs = [{key: doc.get(key, "") for key in ("id", "title", "content", "geom_wkt")}
                        for doc in ranked]
        atomic_json(case_dir / f"test_{int(case['id']):04d}.json", {
            "id": case["id"], "question": case["question"], "top50": scoring_docs,
        })
    score = score_saved_cases(case_dir, scorer_url, algorithm="GeoAgenticRAG")
    score["attempted_questions"] = len(cases)
    score["failed_questions"] = sum(r.get("status") != "completed" for r in records)
    return score


def score_dataset(dataset: str, cases: list[dict], records: list[dict], output: Path,
                  scorer_url: str) -> dict:
    if dataset == "geoquestions":
        return score_geoquestions(cases, records, output, scorer_url)
    return score_name_dataset(dataset, cases, records, scorer_url)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scorer-url", default=os.environ.get(
        "QTROUTE_SCORER_URL", "http://127.0.0.1:18090/v1/scorer"))
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be 1..8")
    for dataset in args.datasets:
        out = RUN_ROOT / dataset
        out.mkdir(parents=True, exist_ok=True)
        cases = load_cases(dataset)
        inputs_sha = hashlib.sha256("\n".join(f"{x['id']}|{x['question']}|{len(x['candidate_pool'])}" for x in cases).encode()).hexdigest()
        run_meta = {
            "method": "GeoAgentic-RAG local independent adaptation",
            "paper_doi": "10.1016/j.jag.2026.105195",
            "official_code_available": False,
            "dataset": dataset,
            "question_count": len(cases),
            "candidate_pool_source": str(SOURCES[dataset]),
            "candidate_pool_protocol": "precomputed upstream Spatial-RAG outputs; scoring-only fields excluded from inference",
            "model_substitutions": {"reasoning": JEV_MODEL, "embedding": "upstream candidate embeddings", "reranker": RERANK_MODEL},
            "endpoints": {"jev": LOCAL_JEV_URL, "reranker": LOCAL_RERANK_URL},
            "fusion_weights": {"cross_encoder": 0.65, "base_hybrid": 0.25, "spatial": 0.10},
            "input_projection_sha256": inputs_sha,
            "workers": args.workers,
            "gold_access": "scoring phase only, after per-question outputs are persisted",
        }
        atomic_json(out / "manifest.json", run_meta)
        print(json.dumps({"dataset": dataset, "selected": len(cases), "state": "inference_start"}), flush=True)
        records = []
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix=f"geoagentic-{dataset}") as pool:
            futures = [pool.submit(run_one, case, out / "cases") for case in cases]
            for index, future in enumerate(as_completed(futures), 1):
                records.append(future.result())
                if index % 50 == 0 or index == len(cases):
                    print(json.dumps({"dataset": dataset, "completed": index, "total": len(cases),
                                      "failed": sum(r.get("status") != "completed" for r in records)}), flush=True)
        # Re-read in input order; score only once inference artifacts are saved.
        records = [json.loads((out / "cases" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", case["id"]) + ".json")).read_text(encoding="utf-8")) for case in cases]
        atomic_json(out / "inference_complete.json", {"selected": len(cases),
                    "completed": sum(r.get("status") in {"completed", "failed"} for r in records),
                    "successful": sum(r.get("status") == "completed" for r in records),
                    "failed": sum(r.get("status") != "completed" for r in records)})
        report = score_dataset(dataset, cases, records, out, args.scorer_url)
        report.update({"dataset": dataset, "method": "GeoAgentic-RAG local independent adaptation",
                       "protocol": run_meta, "metrics_unit": "fractions"})
        atomic_json(out / "report.json", report)
        print(json.dumps({"dataset": dataset, "state": "complete", "report": str(out / "report.json"),
                          "metrics": {k: v for k, v in report.items() if isinstance(v, (int, float))}}), flush=True)


if __name__ == "__main__":
    main()
