#!/usr/bin/env python3
"""Evaluate real category-and-distance retrieval over the full Illinois OSM PBF.

This is a separate spatial retrieval experiment, not the upstream Spatial-RAG
baseline. Retrieval reads query text and input coordinates only; gold labels are
loaded after per-query outputs are saved and are used only for scoring.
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
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[3] / 'method/MapQA/mapqa/reproduce_mapqa_full_osm.py').parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SpatialRAG" / "mapqa"))
import reproduce_spatialrag_mapqa_structured as base

TABLE = "mapqa_osm_features_full_20261124"
TAG_TABLE = "mapqa_osm_entity_tags_20261124"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class BGEReranker:
    """Cache real BGE passage vectors and score query-conditioned OSM candidates."""
    def __init__(self):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        self.doc_vectors: dict[str, object] = {}

    def rank(self, question: str, rows: list[dict], alpha: float = 0.7):
        if not rows:
            return rows
        missing = []
        for row in rows:
            key = base.normalize(row["title"])
            if key not in self.doc_vectors:
                missing.append((key, row["title"]))
        if missing:
            vectors = self.model.encode([f"passage: {title}" for _, title in missing],
                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
                batch_size=64, device="cpu")
            for (key, _), vector in zip(missing, vectors):
                self.doc_vectors[key] = vector
        q = self.model.encode(f"query: {question}", normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False, device="cpu")
        beta = 1.0 - alpha
        for row in rows:
            semantic = float(self.np.dot(q, self.doc_vectors[base.normalize(row["title"])]))
            spatial = float(row["scores"]["spatial"])
            row["scores"].update(semantic=round(semantic, 6), hybrid=round(alpha*semantic+beta*spatial, 6))
        rows.sort(key=lambda r: (-r["scores"]["hybrid"], r["spatial_distance_m"], r["title"].casefold()))
        return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export_features(pbf: Path, out: Path):
    import osmium

    collector = base.OsmFeatureCollector()
    collector.handler_type(collector).apply_file(str(pbf), locations=True, idx="flex_mem")
    features = [x for group in collector.features.values() for x in group]
    features.sort(key=lambda x: (x["osm_type"], x["osm_id"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in features:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"feature_count": len(features), "unique_normalized_names": len(collector.features),
                      "output": str(out)}, ensure_ascii=False), flush=True)


def install_features(jsonl: Path):
    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(host=base.os.getenv("DATABASE_HOST", "127.0.0.1"),
        port=int(base.os.getenv("DATABASE_PORT", "5432")), database=base.os.getenv("DATABASE_NAME", "spatialrag"),
        user=base.os.getenv("DATABASE_USER", "spatialrag"), password=base.os.getenv("DATABASE_PASSWORD", "spatialrag"))
    try:
        with conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS postgis")
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (osm_type TEXT NOT NULL, osm_id BIGINT NOT NULL, name TEXT NOT NULL, category_values TEXT[] NOT NULL, tags JSONB NOT NULL, geom geometry(Point,4326) NOT NULL, PRIMARY KEY(osm_type,osm_id))")
            cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
            if cur.fetchone()[0]:
                raise RuntimeError(f"Refusing to overwrite non-empty {TABLE}")
            batch = []
            with jsonl.open(encoding="utf-8") as f:
                for line in f:
                    x = json.loads(line)
                    batch.append((x["osm_type"], x["osm_id"], x["name"], x["category_values"],
                                  json.dumps(x["tags"]), x["lon"], x["lat"]))
                    if len(batch) >= 5000:
                        execute_values(cur, f"INSERT INTO {TABLE} VALUES %s",
                            batch, template="(%s,%s,%s,%s,%s::jsonb,ST_SetSRID(ST_Point(%s,%s),4326))")
                        batch.clear()
            if batch:
                execute_values(cur, f"INSERT INTO {TABLE} VALUES %s",
                    batch, template="(%s,%s,%s,%s,%s::jsonb,ST_SetSRID(ST_Point(%s,%s),4326))")
            cur.execute(f"CREATE INDEX {TABLE}_geom_gist ON {TABLE} USING GIST(geom)")
            cur.execute(f"CREATE INDEX {TABLE}_categories_gin ON {TABLE} USING GIN(category_values)")
            cur.execute(f"ANALYZE {TABLE}")
            cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
            print(json.dumps({"table": TABLE, "rows": cur.fetchone()[0]}), flush=True)
    finally:
        conn.close()


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def retrieve(case: dict, taxonomy: set[str], top_k: int, candidate_pool_k: int | None = None,
             reranker: BGEReranker | None = None, alpha: float = 0.7, db=None):
    database_injected = db is not None
    if db is None:
        from app.database import db

    question = case["question"]
    coords = base.coords_for_case(case)
    relation = base.parse_relation(question, case["source_file"])
    category, aliases = base.find_category(question, taxonomy)
    category_filter = base.category_values(category, aliases)
    radius_m, radius_source = base.parse_radius(question)
    anchor = coords[0] if coords else None
    direction = base.direction_words(question) if relation == "direction_nearest" else set()
    if relation == "compare_closer":
        if len(coords) < 3:
            return [], {"relation": relation, "error": "compare question needs three input coordinates"}
        _, alternatives = base.parse_compare_names(question)
        options = [{"title": name, "distance": base.haversine_m(*coords[0], *point)}
                   for name, point in zip(alternatives, coords[1:3])]
        options.sort(key=lambda x: (x["distance"], x["title"].casefold()))
        return [{"title": x["title"], "content": x["title"],
                 "scores": {"semantic": None, "spatial": 1/(1+x["distance"]/1000), "hybrid": None},
                 "spatial_distance_m": round(x["distance"], 3), "source": "query_input_entity_coordinate"}
                for x in options[:top_k]], {"relation": relation, "distance_order": True}
    if not anchor:
        return [], {"relation": relation, "decision": "missing valid query coordinate"}

    pool_k = candidate_pool_k or top_k
    query = dict(anchor=anchor, category_filter=category_filter, relation=relation,
                 radius_m=radius_m, direction=sorted(direction),
                 reference_name=str(case.get("reference_name") or ""), pool_k=pool_k)
    if hasattr(db, "osm_candidates"):
        result, origin_identity = db.osm_candidates(**query)
    else:
        from spatial_data import osm_candidates
        source_row = base.anchor_entity_source_row(anchor) if relation == "radius" and not database_injected else None
        result, origin_identity = osm_candidates(db, **query, source_row=source_row)
    retrieved = []
    seen = set()
    for x in result:
        normalized = base.normalize(x["name"])
        if normalized in seen:
            continue
        seen.add(normalized)
        dist = float(x["distance"])
        retrieved.append({"title": x["name"], "content": x["name"],
            "scores": {"semantic": None, "spatial": round(1/(1+dist/1000), 6), "hybrid": None},
            "spatial_distance_m": round(dist, 3), "osm_tags": x["tags"],
            "osm_type": x["osm_type"], "osm_id": x["osm_id"]})
        if len(retrieved) >= pool_k: break
    if reranker is not None:
        retrieved = reranker.rank(question, retrieved, alpha=alpha)[:top_k]
    else:
        retrieved = retrieved[:top_k]
    detail = {"relation": relation, "category": category, "category_filter": category_filter,
        "radius_m": radius_m if relation == "radius" else None,
        "radius_source": radius_source if relation == "radius" else None,
        "anchor": {"lon": anchor[0], "lat": anchor[1]} if anchor else None,
        "direction": sorted(direction),
        "ranking": "BGE semantic/spatial hybrid over nearest OSM candidate pool" if reranker else "geodesic distance over full current Illinois OSM features",
        "candidate_pool_k": pool_k,
        "ranking_weights": {"semantic": alpha, "spatial": 1-alpha} if reranker else None,
        "excluded_origin_osm_identity": origin_identity}
    if not retrieved:
        detail["decision"] = "no current OSM feature matched category and spatial constraints"
    return retrieved, detail


def evaluate(dataset: str, outdir: Path, top_k: int, resume: bool = False,
             rerank_bge: bool = False, candidate_pool_k: int = 500, alpha: float = 0.7,
             scorer_url: str = "http://127.0.0.1:18090/v1/scorer"):
    from reproduce_spatialrag_mapqa_structured import load_source_rows
    from scoring.scoring_api_client import aggregate_run, score_one
    cases = load_source_rows(dataset)
    if dataset == "ame":
        public = json.loads((ROOT / "prepared/mapqa_raw_csv_v2/questions.public.json").read_text(encoding="utf-8"))
        ids = {str(int(x["id"].split(":")[-1])) for x in public if x.get("dataset") == "MapQA-AME"}
        cases = [x for x in cases if x["question_id"] in ids]
    if not outdir.exists(): outdir.mkdir(parents=True)
    case_dir = outdir / "cases"
    case_dir.mkdir(exist_ok=resume)
    tax_path = base.MAPQA / "llm/illinois_test/amenities.csv"
    with tax_path.open(encoding="utf-8-sig", newline="") as f:
        taxonomy = {r[0].strip().casefold() for r in csv.reader(f) if r and r[0].strip()}
    results = []
    reranker = BGEReranker() if rerank_bge else None
    for i, case in enumerate(cases, 1):
        p = case_dir / f"{i:04d}.json"
        if resume and p.exists() and json.loads(p.read_text()).get("status") == "ok":
            results.append(json.loads(p.read_text()))
            continue
        start = time.monotonic()
        try:
            retrieved, detail = retrieve(case, taxonomy, top_k,
                candidate_pool_k=candidate_pool_k if rerank_bge else top_k,
                reranker=reranker, alpha=alpha)
            row = {**case, "status": "ok", "retrieved": retrieved, "decision": detail}
        except Exception as e:
            row = {**case, "status": "error", "retrieved": [], "decision": {}, "error": f"{type(e).__name__}: {e}"}
        row["elapsed_seconds"] = round(time.monotonic()-start, 3)
        p.write_text(json.dumps(row, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        results.append(row)
        if i%25==0 or i==len(cases):
            prog={"completed":i,"total":len(cases),"failed":sum(x["status"]!="ok" for x in results)}
            (outdir/"progress.json").write_text(json.dumps(prog,indent=2)+"\n")
            print(json.dumps({"dataset":dataset,**prog}),flush=True)

    # Load gold only after all retrieval outputs have been persisted.
    gold={}
    for f in sorted((base.MAPQA/"retrieval/illinois/test").glob("test_*.json")):
        if dataset=="ame" and f.name!="test_il_dpr_cased_amenities_around_specific.json": continue
        for item in json.loads(f.read_text(encoding="utf-8")):
            gold[f"{f.stem}_{item['id']}"]=sorted({str(x["title"]).strip() for x in item.get("positive_ctxs",[]) if x.get("title")})
    from reproduce_spatialrag_mapqa import score_row, enrich_retrieval_metrics
    dataset_id = "mapqa_ame" if dataset == "ame" else "mapqa_il"
    api_rows = []
    for i,(case,row) in enumerate(zip(cases,results),1):
        relevant=gold[case["case"]]
        row["scoring_only_relevant_names"]=relevant
        legacy_metrics=enrich_retrieval_metrics(
            score_row(row["retrieved"] if row["status"] == "ok" else [],relevant,ks=(1,5,10,50)),
            row["retrieved"] if row["status"] == "ok" else [],relevant)
        question_id = str(case["case"])
        algorithm_response = {"algorithm": "MapQA-OSM", "status": row.get("status", "error"),
                              "error": row.get("error"), "result": {}}
        if row.get("status") == "ok":
            algorithm_response["result"] = {"candidates": row.get("retrieved", [])}
        api_score = score_one(scorer_url, {
            "contract_version": "1.6.0", "algorithm": "MapQA-OSM", "dataset": dataset_id,
            "question_id": question_id, "question": str(case["question"]), "gold": relevant,
            "algorithm_response": algorithm_response,
            "source_ref": {"question_set": {"dataset": dataset_id, "question_id": question_id,
                                                "source": case.get("source_file")},
                           "algorithm": {"method": "full Illinois OSM retrieval",
                                         "bge_rerank": bool(rerank_bge)}},
            "metric": "mapqa_spatialrag_retrieval",
            "metric_options": {"cutoffs": [1,5,10,50], "precision10_mode": "returned_count"},
        })
        if row.get("status") == "ok" and api_score.get("status") != "scored":
            raise RuntimeError(f"Scoring API rejected successful OSM retrieval {question_id}: {api_score}")
        if row.get("status") != "ok" and api_score.get("status") != "unscorable":
            raise AssertionError(f"Failed OSM retrieval was not marked unscorable: {question_id}")
        if api_score.get("status") == "scored":
            for metric_name, expected_value in legacy_metrics.items():
                actual_value = api_score["metrics"].get(metric_name)
                if isinstance(expected_value, (int, float)) and not isinstance(expected_value, bool):
                    equal = isinstance(actual_value, (int, float)) and math.isclose(
                        float(actual_value), float(expected_value), rel_tol=0, abs_tol=1e-12)
                else:
                    equal = actual_value == expected_value
                if not equal:
                    raise AssertionError(f"OSM/API score mismatch {question_id}/{metric_name}: "
                                         f"{expected_value} != {actual_value}")
        row["metrics"] = legacy_metrics
        row["scoring_api_per_question"] = api_score
        api_rows.append({"algorithm": "MapQA-OSM", "dataset": dataset_id,
                         "scoring_response": api_score,
                         "stratifiers": {"source_file": case.get("source_file", "unknown")}})
        (case_dir/f"{i:04d}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    valid=[x for x in results if x["status"]=="ok"]
    api_aggregate = aggregate_run(scorer_url, {
        "contract_version": "1.6.0", "algorithm": "MapQA-OSM", "dataset": dataset_id,
        "rows": api_rows, "failure_policy": "scored_only", "aggregation": "macro",
    })
    names=["recall@1","recall@5","recall@10","recall@50","hit@1","hit@5","hit@10","mrr","ndcg@10","exact_set@10","reference_name_hit","precision@10","query_recall@10","precision@1"]
    metrics={name:float(api_aggregate["metrics"][name]) for name in names}
    metrics["micro_recall@10"]=float(api_aggregate["metrics"]["micro_recall@10"])
    metrics["mean_query_recall@10"]=metrics["query_recall@10"]
    metrics["mean_query_precision@10"]=metrics["precision@10"]
    for metric_name in [*names,"micro_recall@10"]:
        old_value = (sum(x["metrics"][metric_name] for x in valid) / max(len(valid),1)
                     if metric_name != "micro_recall@10" else
                     sum(x["metrics"]["matched@10"] for x in valid)
                     / max(sum(x["metrics"]["positive_count"] for x in valid),1))
        if not math.isclose(metrics[metric_name], old_value, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"OSM aggregate/API mismatch {dataset_id}/{metric_name}: "
                                 f"{old_value} != {metrics[metric_name]}")
    feat_path=outdir.parent/"osm_full_features.jsonl"
    with feat_path.open(encoding="utf-8") as f:
        feature_count=sum(1 for _ in f)
    report={"dataset":"MapQA Illinois DPR retrieval test" if dataset=="il" else "MapQA-AME",
        "method":("Full current Illinois OSM retrieval with BGE semantic/spatial reranking after category-and-space filters (separate non-upstream method)" if rerank_bge else "Full current Illinois OSM category-filtered geospatial retrieval; deduplicate answer names before geodesic-distance top-k ranking (separate non-upstream method)"),
        "question_count":len(results),"completed":len(valid),"failed":len(results)-len(valid),
        "candidate_count":feature_count,"metrics":metrics,"scoring_api":api_aggregate,
        "retrieval_parameters":{"top_k":top_k,"explicit_radius_enforced":True,"directional_half_plane":True,
            "nearest_ordering":"geodesic distance","gold_labels_used_for_retrieval":False,
            "category_source":"native OSM tags from full Geofabrik Illinois extract",
            "origin_entity_excluded_for_radius_queries":True,"deduplicate_titles_before_top_k":True,
            "reranker":"BGE semantic/spatial hybrid" if rerank_bge else None,
            "embedding_model":EMBEDDING_MODEL if rerank_bge else None,
            "embedding_device":"CPU" if rerank_bge else None,
            "candidate_pool_k":candidate_pool_k if rerank_bge else top_k,
            "semantic_weight":alpha if rerank_bge else None,"spatial_weight":1-alpha if rerank_bge else None},
        "osm_extract_url":"https://download.geofabrik.de/north-america/us/illinois-latest.osm.pbf",
        "osm_extract_sha256":sha256(outdir.parent/"osm/illinois-latest.osm.pbf"),
        "osm_full_feature_index_sha256":sha256(feat_path),
        "mapqa_entities_sha256":sha256(base.MAPQA/"llm/illinois_test/entities.csv"),
        "completed_at_utc":datetime.now(timezone.utc).isoformat()}
    (outdir/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    (outdir/"manifest.json").write_text(json.dumps({**report,"input":"MapQA query text and input coordinate arrays only; positive_ctxs loaded after retrieval for scoring",
        "candidate_source":"all named, tagged node/way features in the Geofabrik Illinois PBF"},ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    ex=sub.add_parser("export-features"); ex.add_argument("--pbf",type=Path,required=True); ex.add_argument("--output",type=Path,required=True)
    ins=sub.add_parser("install-features"); ins.add_argument("--jsonl",type=Path,required=True)
    ev=sub.add_parser("evaluate"); ev.add_argument("--dataset",choices=("il","ame"),required=True); ev.add_argument("--run-dir",type=Path,required=True); ev.add_argument("--top-k",type=int,default=50); ev.add_argument("--resume",action="store_true"); ev.add_argument("--rerank-bge",action="store_true"); ev.add_argument("--candidate-pool-k",type=int,default=500); ev.add_argument("--alpha",type=float,default=0.7); ev.add_argument("--scorer-url",default=__import__("os").environ.get("QTROUTE_SCORER_URL","http://127.0.0.1:18090/v1/scorer"))
    args=parser.parse_args()
    if args.command=="export-features": export_features(args.pbf,args.output)
    elif args.command=="install-features": install_features(args.jsonl)
    else: evaluate(args.dataset,args.run_dir,args.top_k,args.resume,args.rerank_bge,args.candidate_pool_k,args.alpha,args.scorer_url)

if __name__=="__main__": main()
