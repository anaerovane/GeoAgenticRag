#!/usr/bin/env python3
"""Paper-flow LongCat implementation for the released MapQA test sets.

MapQA has no review corpus, so review summarization is inapplicable. It uses
the paper's two-objective structure: sparse+dense spatial hybrid score, then
semantic score; LongCat selects query-specific trade-off weights, followed by
grounded answer generation. BGE weights below are an explicit implementation
choice because the paper does not publish their values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

ROOT = (Path(__file__).resolve().parents[3] / 'method/SpatialRAG/mapqa/reproduce_spatialrag_mapqa_longcat_paperflow.py').parent
WORKSPACE = ROOT.parent
MAPQA = ROOT / "sources/mapqa/upstream"
PREPARED = ROOT / "prepared/mapqa_raw_csv_v2"
REPO_API = ROOT / "references/AdnanSattar_Spatial-RAG/api"
sys.path.insert(0, str(REPO_API))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


API_KEY = os.environ.get("LONGCAT_API_KEY", "")
MODEL = os.environ.get("LONGCAT_MODEL", "LongCat-2.5-Preview")
API_URL = os.environ.get("LONGCAT_BASE_URL", "https://api.longcat.chat/openai/v1/chat/completions")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_json(text: str) -> dict | list:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start >= 0:
            end = max(text.rfind("}"), text.rfind("]"))
            if end > start:
                return json.loads(text[start:end + 1])
        raise


class LongCat:
    def __init__(self, cache_dir: Path):
        if not API_KEY:
            raise RuntimeError("LONGCAT_API_KEY is not configured")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def json(self, stage: str, case_id: str, system: str, user: str) -> dict | list:
        cache_path = self.cache_dir / f"{case_id.replace(':', '_')}.{stage}.json"
        if cache_path.exists():
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            self.prompt_tokens += int(saved.get("usage", {}).get("prompt_tokens", 0))
            self.completion_tokens += int(saved.get("usage", {}).get("completion_tokens", 0))
            self.calls += 1
            return saved["parsed"]
        body = {
            "model": MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1200,
            "temperature": 0,
            "thinking": {"type": "disabled"},
        }
        last_error = None
        for attempt in range(6):
            try:
                response = requests.post(API_URL,
                    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                    json=body, timeout=120)
                if response.status_code == 429 or response.status_code >= 500:
                    time.sleep(min(2 ** attempt, 30))
                    continue
                response.raise_for_status()
                payload = response.json()
                content = payload["choices"][0]["message"]["content"]
                parsed = parse_json(content)
                usage = payload.get("usage", {})
                saved = {"stage": stage, "case_id": case_id, "model": payload.get("model", MODEL),
                         "content": content, "parsed": parsed, "usage": usage}
                cache_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.completion_tokens += int(usage.get("completion_tokens", 0))
                self.calls += 1
                return parsed
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < 5:
                    time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"LongCat {stage} failed after retries: {last_error}")


def load_cases() -> list[dict]:
    # Read query fields only. Gold answer fields are intentionally excluded.
    from reproduce_spatialrag_mapqa_structured import normalize_mapqa_coord
    test_dir = MAPQA / "retrieval/illinois/test"
    inputs = ((test_dir / "test_il_dpr_cased_adjacent.json", "MapQA-ADJ"),
              (test_dir / "test_il_dpr_cased_amenities_around_specific.json", "MapQA-AME"))
    result = []
    for path, dataset in inputs:
        for source in json.loads(path.read_text(encoding="utf-8")):
            coords = []
            for lat, lon in zip(source.get("lat", []), source.get("lng", [])):
                point = normalize_mapqa_coord(lat, lon)
                if point:
                    coords.append({"lon": point[0], "lat": point[1], "crs": point[2]})
            result.append({"case": f"{path.stem}_{source['id']}", "question_id": str(source["id"]),
                "source_file": str(path.relative_to(ROOT)), "question": source["question"],
                "input_coords": coords, "id": f"{dataset}:{source['id']}", "dataset": dataset})
    expected = {"MapQA-ADJ": 50, "MapQA-AME": 231}
    counts = {name: sum(x["dataset"] == name for x in result) for name in expected}
    if counts != expected:
        raise RuntimeError(f"Unexpected paper MapQA test-set sizes: {counts}")
    return result


def build_prompts(case: dict) -> tuple[str, str, str, str]:
    coords = case.get("input_coords", [])
    coord_context = json.dumps(coords, ensure_ascii=False)
    spatial_system = (
        "You perform the Spatial-RAG spatial information extraction stage. "
        "Return one strict JSON object, no markdown. Never invent coordinates or POIs. "
        "Use supplied MapQA coordinates as reference geometries when present. "
        "Return the target POI category as ordinary category words; never invent a POI."
    )
    spatial_user = f'''Extract the spatial SQL parameters from this MapQA question.
Question: {case['question']}
Provided reference-coordinate candidates (longitude/latitude): {coord_context}
Return exactly these fields:
{{"query_geometry":"Point|Polyline|Polygon","reference_name":string|null,"target_category_values":[string],"spatial_function":"within_distance|adjacent|nearest|directional_nearest|other","distance_m":number|null,"direction":"north|south|east|west|northeast|northwest|southeast|southwest|null","spatial_constraints":string|null}}
Rules: preserve explicit distance exactly in meters; for adjacent/neighbors use 50 meters if no numeric threshold is stated; for near/nearby without a number use 1000 meters; for nearest without a stated limit use null. Return one or more canonical POI category names (e.g. dentist, cafe, school) in target_category_values. If no target category is asked for, return [].'''
    semantic_system = (
        "You perform the Spatial-RAG semantic-intent extraction and masking stage. "
        "Return one strict JSON object only. Do not answer the question or invent POI facts."
    )
    semantic_user = f'''Analyze this question and separate spatial requirements from semantic requirements.
Question: {case['question']}
Return exactly:
{{"spatial_mask":"text retaining only geometry, reference location, spatial relation and distance; null if none","semantic_mask":"text retaining requested entity category and user preferences but removing location/distance; null if none","user_constraints":"complete sentence of non-spatial preferences, or null"}}'''
    return spatial_system, spatial_user, semantic_system, semantic_user


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=-1) * max(float(np.linalg.norm(b)), 1e-12)
    return (a @ b) / np.maximum(denom, 1e-12)


def pareto_indices(scores: np.ndarray) -> list[int]:
    # Eq. (11) uses two paper objectives: hybrid spatial relevance and semantic
    # relevance. Sparse and dense spatial signals are combined by Eq. (8)
    # before this function is called. No cross-objective weighted sum is used
    # before the Pareto stage.
    keep = np.ones(len(scores), dtype=bool)
    for i in range(len(scores)):
        if not keep[i]:
            continue
        dominates_i = np.all(scores >= scores[i], axis=1) & np.any(scores > scores[i], axis=1)
        dominates_i[i] = False
        if dominates_i.any():
            keep[i] = False
    return np.flatnonzero(keep).tolist()


def diverse_frontier(front: list[int], scores: np.ndarray, limit: int = 20) -> list[int]:
    if len(front) <= limit:
        return front
    # Crowding distance preserves the extremes and a spread of trade-offs;
    # it does not collapse the objectives into fixed weights.
    values = scores[front]
    n, dims = values.shape
    crowd = np.zeros(n, dtype=float)
    for d in range(dims):
        order = np.argsort(values[:, d])
        crowd[order[0]] = crowd[order[-1]] = np.inf
        lo, hi = values[order[0], d], values[order[-1], d]
        span = hi - lo
        if span > 0:
            for j in range(1, n - 1):
                crowd[order[j]] += (values[order[j + 1], d] - values[order[j - 1], d]) / span
    selected = sorted(range(n), key=lambda i: (-crowd[i], front[i]))[:limit]
    return [front[i] for i in selected]


def retrieve(case: dict, spatial: dict, semantic: dict, db, embedder, taxonomy: set[str]) -> tuple[list[dict], dict]:
    categories = []
    for value in spatial.get("target_category_values", []):
        value = str(value).strip().casefold()
        if value in taxonomy and value not in categories:
            categories.append(value)
    if not categories:
        raise ValueError("LongCat returned no target category present in the OSM taxonomy")

    coords = case.get("input_coords", [])
    anchor = coords[0] if coords else None
    fn = str(spatial.get("spatial_function", "other"))
    radius = spatial.get("distance_m")
    if fn in {"adjacent", "within_distance"} and radius is None:
        raise ValueError(f"LLM omitted distance for {fn} query")
    if fn in {"nearest", "directional_nearest"}:
        radius = 100_000.0
    if anchor is None and fn != "other":
        raise ValueError("Released MapQA test case has no reference coordinate")

    query = dict(anchor=anchor, categories=categories, radius=radius,
                 reference_name=str(spatial.get("reference_name") or ""),
                 fn=fn, direction=spatial.get("direction"))
    if hasattr(db, "indexed_candidates"):
        rows = db.indexed_candidates(**query)
    else:
        from spatial_data import indexed_candidates
        rows = indexed_candidates(db, **query)
    if not rows:
        return [], {"candidate_count": 0, "categories": categories, "anchor": anchor,
                    "spatial_function": fn, "distance_m": radius, "frontier_count": 0}

    texts_sem, texts_spatial = [], []
    for row in rows:
        cats = row.get("category_values") or []
        tags = row.get("tags") or {}
        if isinstance(tags, str):
            tags = json.loads(tags)
        # This MapQA corpus has only Name/Lat/Long. The candidate description
        # therefore uses the original name and real OSM tags/coordinates; no
        # reviews or generated claims are supplied.
        factual = f"{row['title']}; OSM categories: {', '.join(cats)}; OSM tags: {json.dumps(tags, ensure_ascii=False, sort_keys=True)}"
        texts_sem.append(factual)
        texts_spatial.append(f"{factual}; point longitude {row['lon']}, latitude {row['lat']}")
    sem_query = str(semantic.get("semantic_mask") or case["question"])
    spatial_query = str(semantic.get("spatial_mask") or spatial.get("spatial_constraints") or case["question"])
    q_sem = np.asarray(embedder.embed_query(sem_query), dtype=np.float32)
    q_spatial = np.asarray(embedder.embed_query(spatial_query), dtype=np.float32)
    e_sem = np.asarray(embedder.embed_documents(texts_sem), dtype=np.float32)
    e_spatial = np.asarray(embedder.embed_documents(texts_spatial), dtype=np.float32)
    semantic_scores = cosine(e_sem, q_sem)
    dense_spatial = cosine(e_spatial, q_spatial)
    distances = np.asarray([float(r["distance_m"]) if r["distance_m"] is not None else 0.0 for r in rows])
    # Equation (9): overlap/intersection=1, otherwise reciprocal metric distance.
    sparse_spatial = np.where(distances <= 0.01, 1.0, 1.0 / (1.0 + distances))
    # Eq. (8) in the paper combines sparse and dense spatial evidence into one
    # spatial objective; Eq. (11) computes the Pareto frontier over spatial
    # and semantic objectives. The paper omits lambda_p/lambda_d values, so
    # this release records the neutral 0.5/0.5 implementation choice.
    sparse_weight, dense_weight = 0.5, 0.5
    hybrid_spatial = sparse_weight * sparse_spatial + dense_weight * dense_spatial
    scores = np.column_stack([hybrid_spatial, semantic_scores])
    front = pareto_indices(scores)
    shortlist_idx = diverse_frontier(front, scores, 20)
    shortlist = []
    for idx in shortlist_idx:
        row = rows[idx]
        shortlist.append({"title": row["title"], "distance_m": round(float(distances[idx]), 3),
            "spatial_sparse": round(float(sparse_spatial[idx]), 8),
            "spatial_dense": round(float(dense_spatial[idx]), 6),
            "spatial_hybrid": round(float(hybrid_spatial[idx]), 6),
            "semantic": round(float(semantic_scores[idx]), 6),
            "description": texts_sem[idx], "source_row": row["source_row"]})
    return shortlist, {"candidate_count": len(rows), "categories": categories, "anchor": anchor,
        "spatial_function": fn, "distance_m": radius, "frontier_count": len(front),
        "shortlist_count": len(shortlist), "spatial_mask": spatial_query,
        "semantic_mask": sem_query, "retrieval_sql_executed": True}


def score_metrics(ranked: list[dict], relevant: list[str]) -> dict:
    gold = {str(x).strip().casefold() for x in relevant if str(x).strip()}
    seen, names = set(), []
    for item in ranked:
        name = str(item.get("title", "")).strip().casefold()
        if name and name not in seen:
            names.append(name); seen.add(name)
    hits = [int(name in gold) for name in names]
    result = {"positive_count": len(gold), "retrieved_count": len(names)}
    for k in (1, 3, 5, 10):
        hit_count = sum(hits[:k])
        precision = hit_count / k
        recall = hit_count / len(gold) if gold else 0.0
        result[f"precision@{k}"] = precision
        result[f"recall@{k}"] = recall
        result[f"f1@{k}"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        dcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(hits[:k]))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold), k)))
        result[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
    first = next((rank + 1 for rank, hit in enumerate(hits) if hit), None)
    result["mrr"] = 1.0 / first if first else 0.0
    return result


def answer_case(case, client, db, embedder, taxonomy):
    record = {}
    ss, su, ms, mu = build_prompts(case)
    spatial = client.json("spatial", case["id"], ss, su)
    semantic = client.json("semantic", case["id"], ms, mu)
    if not isinstance(spatial, dict) or not isinstance(spatial.get("target_category_values"), list):
        spatial = client.json("spatial_retry", case["id"],
            "Return exactly one JSON object with query_geometry, reference_name, target_category_values, spatial_function, distance_m, direction, spatial_constraints. Use no markdown or tool calls.",
            su + "\nThe prior response failed the required JSON schema. Correct it using only the question and supplied coordinates.")
    if not isinstance(spatial, dict) or not isinstance(spatial.get("target_category_values"), list):
        raise ValueError("LongCat spatial parsing failed schema validation after retry")
    if not isinstance(semantic, dict) or not {"spatial_mask", "semantic_mask", "user_constraints"}.issubset(semantic):
        semantic = client.json("semantic_retry", case["id"],
            "Return exactly one JSON object with spatial_mask, semantic_mask, user_constraints. Use no markdown or tool calls.",
            mu + "\nThe prior response failed the required JSON schema. Correct it without answering the query.")
    if not isinstance(semantic, dict) or not {"spatial_mask", "semantic_mask", "user_constraints"}.issubset(semantic):
        raise ValueError("LongCat semantic parsing failed schema validation after retry")
    shortlist, details = retrieve(case, spatial, semantic, db, embedder, set(taxonomy))
    if shortlist:
        decision_prompt = f'''Choose query-specific trade-off weights for the paper's final spatial-versus-semantic decision.
Question: {case['question']}
Spatial constraints: {spatial.get('spatial_constraints')}
User preferences: {semantic.get('user_constraints')}
Each candidate supplies spatial_hybrid and semantic scores, plus raw sparse/dense spatial components and factual description.
Return JSON only: {{"lambda_spatial":number,"lambda_semantic":number,"decision_basis":string}}.
Both weights must be in [0,1] and sum to 1. Select weights from this query's stated intent; do not use a fixed default across questions. Do not rank candidates or invent facts.'''
        weights = client.json("tradeoff_weights", case["id"],
            "You implement the Spatial-RAG query-conditioned multi-objective trade-off. Return strict JSON only.",
            decision_prompt + "\nCandidates: " + json.dumps(shortlist, ensure_ascii=False))
        try:
            if not isinstance(weights, dict):
                raise ValueError("not a JSON object")
            lambda_s = float(weights["lambda_spatial"])
            lambda_k = float(weights["lambda_semantic"])
            if not (0 <= lambda_s <= 1 and 0 <= lambda_k <= 1 and abs(lambda_s + lambda_k - 1.0) <= 0.02):
                raise ValueError(f"weights do not lie on the unit simplex: {lambda_s}, {lambda_k}")
        except Exception as validation_error:
            weights = client.json("tradeoff_weights_retry", case["id"],
                "Return exactly one JSON object and no tool calls or markdown. Choose query-conditioned spatial and semantic weights from the query and the supplied candidates. The two numeric values must lie in [0,1] and sum to 1. Schema: {\"lambda_spatial\":0.5,\"lambda_semantic\":0.5,\"decision_basis\":\"brief reason\"}.",
                decision_prompt + "\nThe previous response failed schema validation (" + str(validation_error) + "). Return a corrected response. Candidates: " + json.dumps(shortlist, ensure_ascii=False))
            if not isinstance(weights, dict):
                raise ValueError("LongCat trade-off retry is not a JSON object")
            lambda_s = float(weights["lambda_spatial"])
            lambda_k = float(weights["lambda_semantic"])
            if not (0 <= lambda_s <= 1 and 0 <= lambda_k <= 1 and abs(lambda_s + lambda_k - 1.0) <= 0.02):
                raise ValueError(f"invalid query-conditioned weights after retry: {lambda_s}, {lambda_k}")
        scored = [(lambda_s * float(row["spatial_hybrid"]) +
                   lambda_k * float(row["semantic"]), idx)
                  for idx, row in enumerate(shortlist)]
        ranked = [shortlist[idx] for _, idx in sorted(scored, key=lambda x: (-x[0], x[1]))]
        for row, (final_score, _) in zip(ranked, sorted(scored, key=lambda x: (-x[0], x[1]))):
            row["final_weighted_score"] = round(float(final_score), 8)
        answer_prompt = f'''Answer the question using only the selected real candidate records below.
Question: {case['question']}
Query-specific decision: lambda_spatial={lambda_s:.4f}, lambda_semantic={lambda_k:.4f}.
Ranked Pareto candidates: {json.dumps(ranked[:10], ensure_ascii=False)}
Give a concise natural-language answer. Name only entities present in these records. If evidence is insufficient, say so; do not fabricate details.'''
        answer_json = client.json("answer_generation", case["id"],
            "You are the Spatial-RAG answer generator. Ground every named place and claim in the provided records. Return JSON only: {\"answer\":string}.",
            answer_prompt)
        if not isinstance(answer_json, dict) or not str(answer_json.get("answer", "")).strip():
            answer_json = client.json("answer_generation_retry", case["id"],
                "Return exactly one JSON object, no markdown or tool calls, with one nonempty string field named answer. Use only supplied candidate facts.",
                answer_prompt + "\nYour previous response did not satisfy the JSON schema. Return the corrected answer object only.")
        if not isinstance(answer_json, dict) or not str(answer_json.get("answer", "")).strip():
            raise ValueError("LongCat answer generation failed schema validation after a real retry")
        record.update(status="ok", ranked=ranked, generated_answer=answer_json["answer"],
                      spatial_parse=spatial, semantic_parse=semantic,
                      decision={**details, "tradeoff": weights, "spatial_sparse_dense_weights": {
                          "lambda_p": 0.5, "lambda_d": 0.5,
                          "status": "explicit neutral implementation choice; paper omits values"}})
    else:
        empty_answer = client.json("answer_no_candidates", case["id"],
            "You are the Spatial-RAG answer generator. Do not invent places or facts. Return JSON only with a nonempty answer field.",
            f"Question: {case['question']}\nThe executed spatial and category filters returned no candidate records. State this limitation plainly and do not suggest an unverified place.")
        if not isinstance(empty_answer, dict) or not str(empty_answer.get("answer", "")).strip():
            raise ValueError("LongCat did not return a valid no-candidate answer")
        record.update(status="ok", ranked=[], generated_answer=empty_answer["answer"], spatial_parse=spatial,
                      semantic_parse=semantic, decision=details)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N rows for a diagnostic pass")
    parser.add_argument("--scorer-url", default=os.environ.get("QTROUTE_SCORER_URL"),
                        help="Scoring API base URL; omit to call the same scorer in-process")
    parser.add_argument("--reuse-parse-cache", type=Path, default=None,
                        help="Reuse real spatial/semantic LongCat response artifacts from a prior run")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=args.resume)
    case_dir = args.run_dir / "cases"
    case_dir.mkdir(exist_ok=args.resume)
    model_calls = args.run_dir / "model_calls"
    client = LongCat(model_calls)
    if args.reuse_parse_cache:
        source_cache = args.reuse_parse_cache.resolve(strict=True)
        for cache_file in list(source_cache.glob("*.spatial.json")) + list(source_cache.glob("*.semantic.json")):
            destination = model_calls / cache_file.name
            if not destination.exists():
                destination.write_bytes(cache_file.read_bytes())

    from app.database import db
    from app.embeddings import get_embedding_model
    with db.get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT DISTINCT lower(trim(v)) FROM mapqa_osm_entity_tags_20261124 "
                    "CROSS JOIN LATERAL unnest(category_values) AS u(value) "
                    "CROSS JOIN LATERAL regexp_split_to_table(u.value, ';') AS v ORDER BY 1")
        taxonomy = [r[0] for r in cur.fetchall() if r[0]]
    embedder = get_embedding_model()
    cases = load_cases()
    if args.limit:
        cases = cases[:args.limit]
    results = []
    for i, case in enumerate(cases, 1):
        path = case_dir / f"{i:04d}.json"
        if args.resume and path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("status") == "ok" and str(previous.get("generated_answer", "")).strip():
                results.append(previous)
                continue
        started = time.monotonic()
        record = {k: v for k, v in case.items() if not k.startswith("_")}
        try:
            record.update(answer_case(case, client, db, embedder, taxonomy))
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}", ranked=[])
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append(record)
        if i % 5 == 0 or i == len(cases):
            progress = {"completed": i, "total": len(cases), "success": sum(x["status"] == "ok" for x in results),
                        "failed": sum(x["status"] != "ok" for x in results), "longcat_calls": client.calls,
                        "longcat_prompt_tokens": client.prompt_tokens, "longcat_completion_tokens": client.completion_tokens}
            (args.run_dir / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(progress), flush=True)

    # Reference labels are opened only after every inference result is persisted.
    source_gold = {}
    for path in sorted((MAPQA / "retrieval/illinois/test").glob("test_*.json")):
        dataset = "MapQA-ADJ" if "adjacent" in path.name else ("MapQA-AME" if "around_specific" in path.name else None)
        if dataset is None:
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            # MapQA's `answer` field can contain multiple correct entities.
            # DPR positive_ctxs stores only one context for these same cases,
            # so scoring against positive_ctxs alone undercounts relevance.
            answers = item.get("answer", [])
            if isinstance(answers, str):
                answers = [answers]
            source_gold[f"{dataset}:{item['id']}"] = sorted({str(x).strip()
                for x in answers if str(x).strip()})
    per_dataset = {}
    case_paths = {}
    for case_path in case_dir.glob("*.json"):
        try:
            case_record = json.loads(case_path.read_text(encoding="utf-8"))
            case_paths[str(case_record["id"])] = case_path
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    from longcat_scoring_api import score_dataset
    for dataset in ("MapQA-ADJ", "MapQA-AME"):
        subset = [r for r in results if r["dataset"] == dataset]
        dataset_result = score_dataset(subset, source_gold, dataset_name=dataset,
            dataset_id="mapqa_il" if dataset == "MapQA-ADJ" else "mapqa_ame",
            run_name=args.run_dir.name, legacy_score=score_metrics, scorer_url=args.scorer_url)
        cases = dataset_result.pop("cases")
        for record in cases:
            case_paths[record["id"]].write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        per_dataset[dataset] = dataset_result
    call_artifacts = []
    for call_path in sorted(model_calls.glob("*.json")):
        try:
            call_artifacts.append(json.loads(call_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    call_stage_counts = {}
    for item in call_artifacts:
        stage = str(item.get("stage", "unknown"))
        call_stage_counts[stage] = call_stage_counts.get(stage, 0) + 1
    artifact_prompt_tokens = sum(int(item.get("usage", {}).get("prompt_tokens", 0)) for item in call_artifacts)
    artifact_completion_tokens = sum(int(item.get("usage", {}).get("completion_tokens", 0)) for item in call_artifacts)
    report = {"experiment": "LongCat paper-flow implementation on released MapQA test sets",
        "method": "LongCat spatial extraction + LongCat semantic masking + PostGIS spatial filtering + BGE dense spatial/semantic scores + sparse/dense spatial hybrid + 2-objective Pareto frontier + query-conditioned LongCat trade-off weights + LongCat answer generation",
        "model": MODEL, "embedding_model": "BAAI/bge-small-en-v1.5", "dataset_results": per_dataset,
        "llm_calls": len(call_artifacts), "llm_response_artifacts": len(call_artifacts),
        "llm_call_stages": call_stage_counts,
        "llm_prompt_tokens": artifact_prompt_tokens,
        "llm_completion_tokens": artifact_completion_tokens,
        "llm_usage_note": "Counts and token totals are recomputed from preserved LongCat response artifacts, including the real spatial/semantic parsing responses reused from the prior run.",
        "candidate_data": "92,415 MapQA Illinois name/coordinate rows enriched with factual tags from current Geofabrik OSM snapshot",
        "candidate_text_limit": "Released MapQA entity file has Name/Lat/Long only; available factual OSM tags are included. No synthetic reviews or mock data are used. A separate GeoBenchLLM TourismQA corpus exists locally, but its documented POI counts/split differ from the paper's NYC/Miami sets, so it is not represented as the paper's tourism reproduction.",
        "deviations": ["LongCat replaces paper GPT-3.5-Turbo/GPT-4-Turbo.",
            "The paper's offline LLM summarization of reviews into separate spatial and semantic views is omitted because MapQA provides no reviews.",
            "Spatial extraction and semantic-intent parsing use two separate LongCat calls with prompts adapted to MapQA fields.",
            "The paper does not report lambda_p/lambda_d for its sparse/dense spatial hybrid; this implementation uses 0.5/0.5 and records it per run.",
            "Query-conditioned lambda_spatial/lambda_semantic are returned by LongCat per query, then the specified weighted objective deterministically ranks Pareto candidates; a separate LongCat call generates the grounded answer.",
            "Paper Table 3 baselines and Table 4 ablations are not included in this run.",
            "BGE-small-en-v1.5 is the selected local text encoder because the paper does not identify its embedding model.",
            "MapQA reference coordinates are supplied by the released test records, so this reproduction does not call a geocoder.",
            "The full paper also evaluates TourismQA-NYC (9,470 POIs/17,448 QA) and TourismQA-Miami (2,640 POIs/133 QA). The available GeoBenchLLM corpus is documented as a republication, with only 1,643 New York and 74 Miami POIs in its training candidate corpus; it is not a verifiable substitute for the paper's exact source corpus."],
        "paper_source": "https://arxiv.org/html/2502.18470",
        "question_sha256": sha256(PREPARED / "questions.public.json"),
        "source_hashes": {
            "mapqa_adj_test": sha256(MAPQA / "retrieval/illinois/test/test_il_dpr_cased_adjacent.json"),
            "mapqa_ame_test": sha256(MAPQA / "retrieval/illinois/test/test_il_dpr_cased_amenities_around_specific.json"),
            "osm_entity_tags": sha256(ROOT / "runs/baseline_rerun_20261124_7SziEg/spatialrag_structured/osm_entity_tags.jsonl")
                if (ROOT / "runs/baseline_rerun_20261124_7SziEg/spatialrag_structured/osm_entity_tags.jsonl").exists() else None,
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    (args.run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.run_dir / "manifest.json").write_text(json.dumps({**report,
        "gold_usage": "MapQA answer lists read only after inference artifacts were written; scoring only"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
