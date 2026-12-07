#!/usr/bin/env python3
"""BM25 baseline on MapQA's official Illinois DPR test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[3] / 'method/BM25/mapqa/reproduce_mapqa_bm25.py').parent
UPSTREAM = ROOT / "sources/mapqa/upstream"
ALGORITHMS_ROOT = next((parent for parent in Path(__file__).resolve().parents
                        if (parent.name == "algorithms" and (parent.parent / "scoring" / "scoring_api_client.py").is_file())), None)
if ALGORITHMS_ROOT is None:
    raise RuntimeError("Could not locate the shared QTroute scoring API client.")
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))
if str(ALGORITHMS_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT.parent))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tokens = [tokenize(d) for d in docs]
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        self.k1, self.b = k1, b
        self.df: Counter[str] = Counter()
        self.tfs = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, tokens in enumerate(self.tokens):
            tf = Counter(tokens)
            self.tfs.append(tf)
            self.df.update(tf.keys())
            for term, freq in tf.items():
                self.postings[term].append((i, freq))

    def rank(self, query: str) -> list[int]:
        q = set(tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        n = len(self.docs)
        for term in q:
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, f in self.postings[term]:
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / max(self.avgdl, 1))
                scores[i] += idf * f * (self.k1 + 1) / denom
        return sorted(range(n), key=lambda i: (-scores.get(i, 0.0), i))


def read_column(path: Path, column: str) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r[column].strip() for r in csv.DictReader(f) if r.get(column, "").strip()]


def answer_set(row: dict, task: str, corpus: list[str]) -> set[str]:
    vals = row.get("answer", [])
    if isinstance(vals, str):
        vals = [vals]
    vocab = {x.casefold() for x in corpus}
    gold = set()
    for value in vals:
        value = str(value).strip()
        if not value:
            continue
        if task == "amenities_around" and value.casefold() not in vocab:
            gold.update(x.strip().casefold() for x in value.split(";") if x.strip())
        else:
            gold.add(value.casefold())
    return gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "runs/mapqa_bm25_illinois_20261022"))
    ap.add_argument("--scorer-url", default=os.environ.get(
        "QTROUTE_SCORER_URL", "http://127.0.0.1:18090/v1/scorer"),
        help="Unified scorer base URL")
    args = ap.parse_args()
    out = Path(args.run_dir)
    out.mkdir(parents=True, exist_ok=False)
    entity_path = UPSTREAM / "llm/illinois_test/entities.csv"
    amenity_path = UPSTREAM / "llm/illinois_test/amenities.csv"
    entities = read_column(entity_path, "Name")
    amenities = read_column(amenity_path, "amenity")
    models = {"entities": BM25(entities), "amenities": BM25(amenities)}
    test_files = sorted((UPSTREAM / "retrieval/illinois/test").glob("*.json"))
    k_values = (1, 5, 10, 50)
    per_type = {}
    cases = []
    for path in test_files:
        rows = json.loads(path.read_text())
        task = path.stem.removeprefix("test_il_dpr_cased_")
        # Both amenity-name questions and list-of-amenities questions retrieve
        # from the 175-label amenity vocabulary, per MapQA's output schema.
        corpus_key = "amenities" if task in {"amenities", "amenities_around"} else "entities"
        corpus = amenities if corpus_key == "amenities" else entities
        model = models[corpus_key]
        hits = Counter()
        reciprocal = 0.0
        ndcg10 = 0.0
        evaluated = 0
        for row in rows:
            gold = answer_set(row, task, corpus)
            if not gold:
                continue
            ranking = model.rank(row["question"])
            ordered = [corpus[i] for i in ranking]
            positions = [i + 1 for i, x in enumerate(ordered) if x.casefold() in gold]
            evaluated += 1
            for k in k_values:
                if any(p <= k for p in positions):
                    hits[k] += 1
            if positions:
                reciprocal += 1 / min(positions)
                ndcg10 += 1 / math.log2(min(positions) + 1) if min(positions) <= 10 else 0
            cases.append({"source": task, "id": row.get("id"), "question": row["question"], "gold": sorted(gold),
                          "top10": ordered[:10], "top50": ordered[:50],
                          "first_gold_rank": min(positions) if positions else None})
        per_type[task] = {"n": evaluated, **{f"recall@{k}": round(hits[k] / max(evaluated, 1), 6) for k in k_values},
                          "mrr": round(reciprocal / max(evaluated, 1), 6), "ndcg@10": round(ndcg10 / max(evaluated, 1), 6),
                          "candidate_count": len(corpus)}
    total = sum(v["n"] for v in per_type.values())
    aggregate = {}
    for metric in [*(f"recall@{k}" for k in k_values), "mrr", "ndcg@10"]:
        aggregate[metric] = round(sum(v[metric] * v["n"] for v in per_type.values()) / max(total, 1), 6)
    from scoring.scoring_api_client import aggregate_run, score_one

    api_rows = []
    for case in cases:
        question_id = f"{case['source']}:{case['id']}"
        response = score_one(args.scorer_url, {
            "contract_version": "1.4.0", "algorithm": "BM25", "dataset": "mapqa_il",
            "question_id": question_id, "question": case["question"],
            "gold": case["gold"], "gold_record": {"source": case["source"], "id": case["id"]},
            "algorithm_response": {"algorithm": "BM25", "status": "ok", "error": None,
                                   "result": {"candidates": case["top50"]}},
            "source_ref": {"question_set": {"dataset": "mapqa_il", "question_id": question_id,
                                               "question_source": case["source"]},
                           "algorithm": {"dataset": "mapqa_il", "method": "BM25 Okapi"}},
            "metric": "mapqa_bm25_official",
        })
        if response.get("status") != "scored":
            raise RuntimeError(f"Saved BM25 MapQA result was not scoreable for {question_id}: {response.get('reason')}")
        first_rank = case["first_gold_rank"]
        legacy = {f"recall@{k}": float(first_rank is not None and first_rank <= k) for k in k_values}
        legacy.update({"mrr": 1 / first_rank if first_rank else 0.0,
                       "ndcg@10": 1 / math.log2(first_rank + 1)
                       if first_rank is not None and first_rank <= 10 else 0.0})
        for name, expected in legacy.items():
            actual = response["metrics"].get(name)
            if not isinstance(actual, (int, float)) or not math.isclose(
                    float(actual), expected, rel_tol=0, abs_tol=1e-12):
                raise AssertionError(f"Legacy/API BM25 MapQA mismatch for {question_id} / {name}: "
                                     f"{expected} != {actual}")
        case["scoring_api_per_question"] = response
        api_rows.append({"algorithm": "BM25", "dataset": "mapqa_il", "scoring_response": response,
                         "stratifiers": {"question_type": case["source"]}})
    api_aggregate = aggregate_run(args.scorer_url, {
        "contract_version": "1.4.0", "algorithm": "BM25", "dataset": "mapqa_il",
        "rows": api_rows, "failure_policy": "scored_only", "aggregation": "macro",
        "source_ref": {"question_set": {"dataset": "mapqa_il", "question_source": "official Illinois retrieval test"}},
    })
    if api_aggregate["attempted"] != total or api_aggregate["scored"] != total:
        raise AssertionError("Legacy/API BM25 MapQA attempted or scored question counts differ.")
    exact_aggregate = {name: sum(
        (1.0 if (case["first_gold_rank"] is not None and case["first_gold_rank"] <= int(name.split("@")[1])) else 0.0)
        if name.startswith("recall@") else
        (1 / case["first_gold_rank"] if case["first_gold_rank"] else 0.0)
        if name == "mrr" else
        (1 / math.log2(case["first_gold_rank"] + 1)
         if case["first_gold_rank"] is not None and case["first_gold_rank"] <= 10 else 0.0)
        for case in cases) / max(total, 1)
        for name in (*[f"recall@{k}" for k in k_values], "mrr", "ndcg@10")}
    for name, expected in exact_aggregate.items():
        actual = api_aggregate["metrics"].get(name)
        if not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), expected, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"Legacy/API BM25 MapQA aggregate mismatch for {name}: {expected} != {actual}")
    api_strata = {item["values"]["question_type"]: item
                  for item in api_aggregate.get("stratified_metrics", [])}
    for task, result in per_type.items():
        group = api_strata.get(task)
        if group is None or group["attempted"] != result["n"] or group["scored"] != result["n"]:
            raise AssertionError(f"Legacy/API BM25 MapQA question-type denominator differs for {task}.")
        task_cases = [case for case in cases if case["source"] == task]
        exact_group = {name: sum(
            (1.0 if (case["first_gold_rank"] is not None and case["first_gold_rank"] <= int(name.split("@")[1])) else 0.0)
            if name.startswith("recall@") else
            (1 / case["first_gold_rank"] if case["first_gold_rank"] else 0.0)
            if name == "mrr" else
            (1 / math.log2(case["first_gold_rank"] + 1)
             if case["first_gold_rank"] is not None and case["first_gold_rank"] <= 10 else 0.0)
            for case in task_cases) / max(len(task_cases), 1)
            for name in (*[f"recall@{k}" for k in k_values], "mrr", "ndcg@10")}
        for name, expected in exact_group.items():
            if not math.isclose(float(group["metrics"].get(name, float("nan"))),
                                expected, rel_tol=0, abs_tol=1e-12):
                raise AssertionError(f"Legacy/API BM25 MapQA stratum mismatch for {task} / {name}.")
    report = {"method": "BM25 Okapi", "dataset": "official MapQA Illinois retrieval test", "n": total,
              "corpora": {"entities": len(entities), "amenities": len(amenities)},
              "aggregate_micro": aggregate, "by_question_type": per_type,
              "scoring_api_aggregate": api_aggregate,
              "scorer": {"service": "qtroute-unified-scorer", "version": api_aggregate["scorer_version"],
                         "metric_profile": "mapqa_bm25_official", "endpoint": args.scorer_url,
                         "failure_policy": "scored_only",
                         "crosscheck": "per-question, aggregate, and question type, absolute tolerance 1e-12"},
              "notes": ["Question text and candidate names only; answer labels are used only for scoring.",
                        "Exact, case-insensitive answer match; multi-amenity answers are split into individual amenity labels for amenities_around."]}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (out / "cases.jsonl").open("w") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps({"source": str(UPSTREAM), "files": [str(p) for p in test_files],
        "entity_candidate_file": str(entity_path), "amenity_candidate_file": str(amenity_path), "method": "BM25 Okapi k1=1.5 b=0.75"}, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
