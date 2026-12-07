"""Pure metric implementations shared by the scoring API and Python callers."""
from __future__ import annotations

import math
import csv
import io
import json
import re
import sys
import unicodedata
from typing import Any
from urllib.parse import unquote


def normalize_name(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def name_ranking_metrics(predicted, relevant, ks=(1, 3, 5, 10, 50)):
    """QTroute name-ranking definition; keep rank and denominator semantics exact."""
    gold = {normalize_name(value) for value in relevant}
    if not gold or "" in gold:
        raise ValueError("Each scored question needs a nonempty relevance set.")
    predicted = [normalize_name(value) for value in predicted]
    seen, gains = set(), []
    for value in predicted:
        gains.append(int(value in gold and value not in seen))
        seen.add(value)
    result = {}
    for k in ks:
        hits = sum(gains[:k])
        precision, recall = hits / k, hits / len(gold)
        dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:k]))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(gold))))
        result.update({f"precision@{k}": precision, f"recall@{k}": recall,
                       f"f1@{k}": 2 * precision * recall / (precision + recall) if hits else 0.0,
                       f"ndcg@{k}": dcg / ideal, f"hit@{k}": float(hits > 0)})
        top = predicted[:k]
        result[f"exact_set@{k}"] = float(set(top) == gold)
        result[f"reference_name_hit@{k}"] = float(any(name in " ".join(top) for name in gold))
    matched = len(set(predicted) & gold)
    precision = matched / len(set(predicted)) if predicted else 0.0
    recall = matched / len(gold)
    reciprocal_rank = next((1 / (rank + 1) for rank, gain in enumerate(gains) if gain), 0.0)
    result.update({"mrr": reciprocal_rank, "set_precision": precision, "set_recall": recall,
                   "set_f1": 2 * precision * recall / (precision + recall) if matched else 0.0,
                   "set_exact_match": float(set(predicted) == gold)})
    return result


def mapqa_spatialrag_table3_metrics(predicted, relevant, ks=(1, 3, 5, 10)):
    """SpatialRAG Table-3 runner's binary ranked-list metrics.

    Preserve that runner's exact normalization (strip + casefold), unique
    ranked-name handling, fixed-k precision denominator, and zero behavior
    for an empty relevance set.
    """
    gold = {str(value).strip().casefold() for value in relevant
            if str(value).strip().casefold()}
    ranked = []
    seen = set()
    for value in predicted:
        name = str(value).strip().casefold()
        if name and name not in seen:
            ranked.append(name)
            seen.add(name)
    hits = [int(value in gold) for value in ranked]
    result = {}
    for k in ks:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("cutoffs must be positive integers")
        found = sum(hits[:k])
        precision = found / k
        recall = found / len(gold) if gold else 0.0
        dcg = sum(rel / math.log2(index + 2) for index, rel in enumerate(hits[:k]))
        idcg = sum(1 / math.log2(index + 2) for index in range(min(k, len(gold))))
        result.update({f"precision@{k}": precision, f"recall@{k}": recall,
                       f"f1@{k}": 2 * precision * recall / (precision + recall)
                       if precision + recall else 0.0,
                       f"ndcg@{k}": dcg / idcg if idcg else 0.0})
    first = next((index + 1 for index, value in enumerate(hits) if value), None)
    result["mrr"] = 1 / first if first else 0.0
    result["gold_count"] = len(gold)
    return result


def mapqa_spatialrag_retrieval_metrics(predicted, relevant, ks=(1, 5, 10, 50),
                                       precision10_mode="returned_count"):
    """SpatialRAG MapQA retrieval scorer with its legacy diagnostic fields."""
    gold = {str(value).strip().casefold() for value in relevant if str(value).strip()}
    raw_ranked, ranked, seen = [], [], set()
    for value in predicted:
        name = str(value).strip().casefold()
        raw_ranked.append(name)
        if name and name not in seen:
            ranked.append(name)
            seen.add(name)
    gains = [int(name in gold) for name in ranked]
    positive_rank = next((index + 1 for index, hit in enumerate(gains) if hit), None)
    result = {
        f"hit@{k}": int(any(gains[:k])) for k in ks
    }
    result.update({f"recall@{k}": sum(gains[:k]) / len(gold) if gold else 0.0 for k in ks})
    result["precision@1"] = float(gains[0]) if gains else 0.0
    result["mrr"] = 1.0 / positive_rank if positive_rank else 0.0
    dcg = sum(hit / math.log2(index + 2) for index, hit in enumerate(gains[:10]))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(len(gold), 10)))
    result["ndcg@10"] = dcg / ideal if ideal else 0.0
    if precision10_mode == "fixed_k":
        diagnostic_top10 = raw_ranked[:10]
        precision_denom = 10
    elif precision10_mode == "returned_count":
        diagnostic_top10 = ranked[:10]
        precision_denom = max(min(10, len(diagnostic_top10)), 1)
    else:
        raise ValueError("precision10_mode must be 'fixed_k' or 'returned_count'")
    top10 = set(ranked[:10])
    diagnostic_set = set(diagnostic_top10)
    matched = top10 & gold
    exact = float(diagnostic_set == gold)
    result.update({"exact_set@10": exact,
                   "reference_name_hit": float(any(name in " ".join(diagnostic_top10) for name in gold)),
                   "precision@10": len(diagnostic_set & gold) / precision_denom,
                   "query_recall@10": len(matched) / max(len(gold), 1),
                   "accuracy_gold_available": exact,
                   "accuracy_generated_with_gold": exact,
                   "accuracy_executed_with_gold": exact,
                   "matched@10": len(matched),
                   "positive_rank": positive_rank,
                   "retrieved_count": len(ranked),
                   "positive_count": len(gold)})
    return result


def bm25_mapqa_official_metrics(predicted, relevant, ks=(1, 5, 10, 50)):
    """Per-question BM25 MapQA official-split hit-rate ranking metrics.

    This intentionally preserves that runner's `recall@k` meaning: a query
    succeeds when any gold label appears in the first k candidates. It is not
    multi-label recall (which divides the number of retrieved labels by |gold|).
    """
    gold = {str(value).strip().casefold() for value in relevant if str(value).strip()}
    if not gold:
        raise ValueError("Each scored question needs at least one gold label.")
    ranking = [str(value).strip().casefold() for value in predicted]
    positions = [rank for rank, value in enumerate(ranking, 1) if value in gold]
    first = min(positions, default=None)
    result = {f"recall@{k}": float(first is not None and first <= k) for k in ks}
    result["mrr"] = 1.0 / first if first else 0.0
    result["ndcg@10"] = 1.0 / math.log2(first + 1) if first is not None and first <= 10 else 0.0
    result["gold_count"] = len(gold)
    result["first_gold_rank"] = first
    return result


def bm25_mapqa_ame_metrics(predicted, relevant, ks=(1, 5, 10, 50)):
    """BM25 MapQA-AME's legacy multi-label retrieval metrics.

    Keep its distinct treatment of duplicate ranking rows: cutoff recall uses
    a set of labels, while first-hit rank and the retrieved-at-10 count walk
    the original ordered list. NDCG is the legacy unnormalized single-hit
    discount, and precision@10 always divides by ten.
    """
    normalize = lambda value: " ".join(str(value).casefold().split())
    gold = {normalize(value) for value in relevant if normalize(value)}
    ranked = [normalize(value) for value in predicted]
    result = {}
    for k in ks:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("cutoffs must be positive integers")
        found = set(ranked[:k]) & gold
        result[f"recall@{k}"] = len(found) / max(len(gold), 1)
        result[f"hit@{k}"] = float(bool(found))
    positions = [index + 1 for index, value in enumerate(ranked) if value in gold]
    first = min(positions, default=None)
    result["mrr"] = 1 / first if first else 0.0
    result["ndcg@10"] = 1 / math.log2(first + 1) if first and first <= 10 else 0.0
    top10 = set(ranked[:10])
    result.update({"exact_set@10": float(top10 == gold),
                   "reference_name_hit": float(any(value in " ".join(ranked[:10]) for value in gold)),
                   "precision@10": len(top10 & gold) / 10,
                   "accuracy_gold_available": float(top10 == gold),
                   "accuracy_generated_with_gold": float(top10 == gold),
                   "accuracy_executed_with_gold": float(top10 == gold),
                   "mean_query_recall@10": result["recall@10"],
                   "gold_count": len(gold),
                   "gold_retrieved@10": sum(value in gold for value in ranked[:10]),
                   "first_gold_rank": first})
    return result


def random_mapqa_expected_metrics(candidate_count: int, scorable_gold_count: int,
                                  ks=(1, 5, 10, 50)) -> dict:
    """Exact analytic expectation from Random/mapqa's uniform-permutation baseline."""
    n, g = candidate_count, scorable_gold_count
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("candidate_count must be a positive integer from the source corpus.")
    if not isinstance(g, int) or isinstance(g, bool) or g < 0 or g > n:
        raise ValueError("scorable_gold_count must be an integer between zero and candidate_count.")
    result = {"candidate_count": n, "scorable_gold_count": g}
    for k in ks:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("cutoffs must be positive integers.")
        draws = min(k, n)
        miss = 1.0
        for index in range(draws):
            miss *= (n - g - index) / (n - index) if n - index > 0 else 0.0
            if miss <= 0:
                miss = 0.0
                break
        result[f"expected_hit@{k}"] = 1.0 - miss
        # These are the legacy report's expected metrics, preserved exactly;
        # they are not renamed conventional finite-list precision/recall.
        result[f"expected_precision@{k}"] = g / n
        result[f"expected_recall@{k}"] = draws / n if g > 0 else 0.0
    return result


def candidate_corpus_coverage_metrics(candidates, relevant, source_total_rows):
    """Return corpus coverage only when the actual response contains the full source."""
    if (not isinstance(candidates, list) or not isinstance(source_total_rows, int)
            or isinstance(source_total_rows, bool) or len(candidates) != source_total_rows
            or source_total_rows < 0):
        return None
    def coverage_norm(value):
        text = str(value).casefold().strip()
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text)).strip()

    gold = {coverage_norm(value) for value in relevant if coverage_norm(value)}
    if not gold:
        return None
    corpus_names = {coverage_norm(value) for value in candidates if coverage_norm(value)}
    covered = len(gold & corpus_names)
    return {"candidate_gold_covered_count": covered, "candidate_gold_count": len(gold),
            "candidate_gold_coverage": covered / len(gold), "candidate_source_rows": source_total_rows}


def mapqa_agentic_answer_rank_metrics(answer, relevant):
    """Score the final ordered POI JSON list using the MapQA agentic-runner rules."""
    text = str(answer or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        parsed = None
    if isinstance(parsed, dict):
        parsed = parsed.get("ranked_poi_names")
    covered = (isinstance(parsed, list)
               and not any(not isinstance(item, str) or not item.strip() for item in parsed))
    predictions = parsed[:50] if covered else []
    gold = [value for value in relevant if str(value).strip()]
    if not gold:
        raise ValueError("Each scored MapQA question needs at least one gold POI name.")
    ranked = name_ranking_metrics(predictions, gold, ks=(1, 5, 10, 50))
    return {"metric_type": "mapqa_agentic_answer_rank",
            **{key: ranked[key] for key in ("recall@1", "recall@5", "recall@10", "recall@50",
                                             "mrr", "ndcg@10")},
            "gold_count": len({normalize_name(value) for value in gold}),
            "list_covered": int(covered)}


def tourismqa_ranked_answer_metrics(result: dict, gold_answer: object, gold_record: dict,
                                    *, mrr_cutoff: int = 50) -> dict:
    """TourismQA city-scoped answer ranking metrics from saved experiment scorers."""
    if isinstance(mrr_cutoff, bool) or not isinstance(mrr_cutoff, int) or not 1 <= mrr_cutoff <= 50:
        raise ValueError("TourismQA MRR cutoff must be an integer from 1 through 50.")
    city = gold_record.get("city")
    if isinstance(city, dict):
        city = city.get("name")
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA city metadata is required for city-scoped scoring.")

    raw_answer = result.get("answer")
    names: list[str]
    parsed = None
    if isinstance(raw_answer, str):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_answer.strip(), flags=re.I).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    if isinstance(parsed, dict):
        parsed = parsed.get("ranked_poi_names")
    if isinstance(parsed, list):
        names = [item for item in parsed[:50] if isinstance(item, str) and item.strip()]
        list_covered = not any(not isinstance(item, str) or not item.strip() for item in parsed)
    elif isinstance(result.get("candidates"), list):
        names = []
        for candidate in result["candidates"][:50]:
            value = candidate
            if isinstance(candidate, dict):
                metadata = candidate.get("metadata")
                value = next((candidate[key] for key in ("name", "Name", "title", "label")
                              if candidate.get(key) not in (None, "")), None)
                if value is None and isinstance(metadata, dict):
                    value = next((metadata[key] for key in ("name", "Name", "title", "label")
                                  if metadata.get(key) not in (None, "")), None)
            if isinstance(value, str) and value.strip():
                names.append(value)
        list_covered = True
    else:
        names, list_covered = [], False

    gold_names = labels_for_answer(gold_answer)
    norm = lambda value: " ".join(str(value).casefold().strip().split())
    city_key = norm(city)
    prediction_city = result.get("city", city)
    if not isinstance(prediction_city, str) or not prediction_city.strip():
        raise ValueError("TourismQA prediction city, when supplied, must be a nonempty string.")
    prediction_city_key = norm(prediction_city)
    gold = {(city_key, norm(name)) for name in gold_names if norm(name)}
    ranked = [(prediction_city_key, norm(name)) for name in names]
    ranks = [position for position, item in enumerate(ranked, 1) if item in gold]
    metrics: dict[str, Any] = {"metric_type": "tourismqa_ranked_answer",
                               "gold_count": len(gold), "output_count": len(names),
                               "answer_list_covered": int(list_covered)}
    for cutoff in (1, 5, 10, 50):
        matches = set(ranked[:cutoff]) & gold
        metrics[f"recall@{cutoff}"] = len(matches) / max(len(gold), 1)
        metrics[f"hit@{cutoff}"] = float(bool(matches))
    eligible_ranks = [rank for rank in ranks if rank <= mrr_cutoff]
    metrics["mrr"] = 1 / min(eligible_ranks) if eligible_ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    metrics["ndcg@10"] = dcg / idcg if idcg else 0.0
    metrics["exact_set@10"] = float(set(ranked[:10]) == gold)
    metrics["exact_set@50"] = float(set(ranked[:50]) == gold)
    metrics["precision@10"] = len(set(ranked[:10]) & gold) / max(len(ranked[:10]), 1)
    serialized = raw_answer if isinstance(raw_answer, str) else json.dumps(
        {"ranked_poi_names": names}, ensure_ascii=False)
    normalized_answer = re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", serialized.casefold())).strip()
    normalized_gold = [re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", name.casefold())).strip()
                       for name in gold_names]
    metrics["reference_name_text_hit"] = float(
        any(name and name in normalized_answer for name in normalized_gold))
    top10_serialized = re.sub(r"\s+", " ", re.sub(
        r"[^\w]+", " ", json.dumps({"ranked_poi_names": names[:10]}, ensure_ascii=False).casefold())).strip()
    metrics["exact_set_returned_top10"] = metrics["exact_set@10"]
    text_gold = [re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", str(name).casefold())).strip()
                  for name in gold_names]
    metrics["text_hit_serialized_top10"] = float(
        any(name and name in top10_serialized for name in text_gold))
    metrics["generated_hit_at_50"] = metrics["hit@50"]
    return metrics


def geoquestions_agentic_answer_metrics(result: dict, gold_answer: object, gold_record: dict) -> dict:
    """Legacy free-text answer and query-generation measures for QTroute GeoQuestions."""
    if not isinstance(gold_answer, dict) or gold_answer.get("type") not in {"ask", "select"}:
        raise ValueError("GeoQuestions Agentic scoring requires a parsed ASK/SELECT reference answer.")
    answer = re.sub(r"\s+", " ", str(result.get("answer") or "")).strip().casefold()
    expected_cells = [str(value) for row in (gold_answer.get("rows") or []) for value in row]
    if gold_answer["type"] == "ask":
        reference = str(gold_answer.get("value")).casefold()
        exact = answer in {reference, f"the answer is {reference}"}
        text_hit = reference in answer
    else:
        normalized = [re.sub(r"\s+", " ", cell).strip().casefold() for cell in expected_cells]
        exact = len(normalized) == 1 and answer.strip(" .") == normalized[0]
        text_hit = bool(expected_cells and any(str(cell).strip().casefold() in answer
                                               for cell in expected_cells))
    return {"metric_type": "geoquestions_agentic_answer",
            "exact_answer_match": float(exact),
            "reference_answer_text_hit": float(text_hit),
            "has_generated_sparql": float(bool(gold_record.get("has_generated_sparql"))),
            "has_executed_sparql": float(bool(gold_record.get("has_executed_sparql")))}


def tourismqa_bm25_city_retrieval_metrics(documents: list[dict], gold_names: object,
                                          city: object) -> dict:
    """BM25 TourismQA train-corpus retrieval metrics with city/name identity."""
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA BM25 scoring requires the question city.")
    city_key = normalize(city)
    gold = {(city_key, normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    if not gold:
        raise ValueError("TourismQA BM25 retrieval requires nonempty gold names.")
    if not isinstance(documents, list):
        raise ValueError("TourismQA BM25 result candidates must be a list.")
    ranked = []
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("TourismQA BM25 ranked candidates must include city and name objects.")
        candidate_city, name = document.get("city"), document.get("name")
        if not isinstance(candidate_city, str) or not isinstance(name, str):
            raise ValueError("Every TourismQA BM25 candidate must carry string city and name fields.")
        ranked.append((normalize(candidate_city), normalize(name)))
    result: dict[str, Any] = {"metric_type": "tourismqa_bm25_city_retrieval",
                              "gold_count": len(gold), "output_count": len(ranked)}
    for cutoff in (1, 5, 10, 50):
        found = set(ranked[:cutoff]) & gold
        result[f"recall@{cutoff}"] = len(found) / max(len(gold), 1)
        result[f"hit@{cutoff}"] = float(bool(found))
    ranks = [rank for rank, candidate in enumerate(ranked, 1) if candidate in gold]
    result["mrr"] = 1 / min(ranks) if ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    result["ndcg@10"] = dcg / idcg if idcg else 0.0
    top10 = set(ranked[:10])
    matched = len(top10 & gold)
    result.update({"exact_set@10": float(top10 == gold),
                   "precision@10": matched / max(len(ranked[:10]), 1),
                   "query_recall@10": matched / max(len(gold), 1),
                   "matched_count": matched})
    return result


def tourismqa_candidate_pool_hit_metrics(candidates: list[dict], gold_names: object,
                                          city: object) -> dict:
    """Whether a TourismQA reranker candidate pool contains any city-scoped gold POI."""
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if isinstance(city, dict):
        city = city.get("name")
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA candidate-pool scoring requires the query city.")
    gold = {(normalize(city), normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    if not isinstance(candidates, list):
        raise ValueError("TourismQA candidate pool must be a list.")
    pool = set()
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("city"), str) \
                or not isinstance(item.get("name"), str):
            raise ValueError("Every TourismQA pool candidate must carry string city and name fields.")
        pool.add((normalize(item["city"]), normalize(item["name"])))
    return {"metric_type": "tourismqa_candidate_pool_hit",
            "candidate_hit": float(bool(gold & pool)),
            "gold_count": len(gold), "candidate_pool_count": len(candidates)}


def tourismqa_neighbor_transfer_metrics(result: dict, gold_names: object,
                                        city: object) -> dict:
    """Original dense-neighbor transfer metrics for each fixed neighbor limit."""
    limits = (1, 3, 5, 10, 20, 50, 100)
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if isinstance(city, dict):
        city = city.get("name")
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA neighbor-transfer scoring requires the query city.")
    city_key = normalize(city)
    gold = {(city_key, normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    rankings = result.get("rankings_by_neighbor_limit")
    candidate_unions = result.get("candidate_unions_by_limit")
    if not isinstance(rankings, dict) or not isinstance(candidate_unions, dict):
        raise ValueError("TourismQA neighbor-transfer result requires rankings and candidate unions by limit.")
    metrics: dict[str, Any] = {"metric_type": "tourismqa_neighbor_transfer",
                               "gold_count": len(gold)}
    for limit in limits:
        key = str(limit)
        ranked = rankings.get(key)
        if not isinstance(ranked, list) or not all(isinstance(name, str) for name in ranked):
            raise ValueError(f"Neighbor-limit ranking {key} must be a list of names.")
        ranked_pairs = [(city_key, normalize(name)) for name in ranked[:10]]
        matched = set(ranked_pairs) & gold
        ranks = [rank for rank, candidate in enumerate(ranked_pairs, 1) if candidate in gold]
        metrics[f"limit_{limit}_hit@10"] = float(bool(matched))
        metrics[f"limit_{limit}_recall@10"] = len(matched) / max(len(gold), 1)
        metrics[f"limit_{limit}_mrr"] = 1 / min(ranks) if ranks else 0.0
    for limit in (10, 20, 50, 100):
        candidates = candidate_unions.get(str(limit))
        if not isinstance(candidates, list) or not all(isinstance(name, str) for name in candidates):
            raise ValueError(f"Candidate union {limit} must be a list of names.")
        candidate_pairs = {(city_key, normalize(name)) for name in candidates[:limit]}
        metrics[f"candidate_union_coverage@{limit}"] = float(bool(candidate_pairs & gold))
    return metrics


def tourismqa_segmented_neighbor_metrics(result: dict, gold_names: object,
                                         city: object) -> dict:
    """Segmented-query transfer metrics, retaining the runner's exact cutoffs."""
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if isinstance(city, dict):
        city = city.get("name")
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA segmented-neighbor scoring requires the query city.")
    city_key = normalize(city)
    gold = {(city_key, normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    ranked = result.get("ranked_names")
    if not isinstance(ranked, list) or not all(isinstance(name, str) for name in ranked):
        raise ValueError("TourismQA segmented-neighbor result must include ranked_names.")
    ranked_pairs = [(city_key, normalize(name)) for name in ranked[:100]]
    metrics: dict[str, Any] = {"metric_type": "tourismqa_segmented_neighbor_transfer",
                               "gold_count": len(gold)}
    for cutoff in (1, 5, 10):
        matches = set(ranked_pairs[:cutoff]) & gold
        ranks = [rank for rank, candidate in enumerate(ranked_pairs[:cutoff], 1)
                 if candidate in gold]
        metrics[f"hit@{cutoff}"] = float(bool(matches))
        metrics[f"recall@{cutoff}"] = len(matches) / max(len(gold), 1)
        metrics[f"mrr@{cutoff}"] = 1 / min(ranks) if ranks else 0.0
    for cutoff in (10, 20, 50, 100):
        metrics[f"candidate_union_coverage@{cutoff}"] = float(bool(set(ranked_pairs[:cutoff]) & gold))
    return metrics


def tourismqa_spatialrag_fixed_retrieval_metrics(documents: list[dict], gold_names: object,
                                                  city: object) -> dict:
    """SpatialRAG fixed-weight TourismQA adaptation's saved-run metric rules."""
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if not isinstance(city, str) or not city.strip():
        raise ValueError("TourismQA SpatialRAG scoring requires the query city")
    city_key = normalize(city)
    gold = {(city_key, normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    if not isinstance(documents, list):
        raise ValueError("TourismQA SpatialRAG candidates must be a list")
    ranked = []
    for document in documents:
        if not isinstance(document, dict) or not isinstance(document.get("city"), str) \
                or not isinstance(document.get("name"), str):
            raise ValueError("Every TourismQA candidate needs string city and name fields")
        ranked.append((normalize(document["city"]), normalize(document["name"])))
    result: dict[str, Any] = {"metric_type": "tourismqa_spatialrag_fixed_retrieval",
                              "gold_count": len(gold), "output_count": len(ranked)}
    for cutoff in (1, 5, 10, 50):
        found = set(ranked[:cutoff]) & gold
        result[f"recall@{cutoff}"] = len(found) / max(len(gold), 1)
        result[f"hit@{cutoff}"] = float(bool(found))
    ranks = [rank for rank, pair in enumerate(ranked, 1) if pair in gold]
    result["mrr"] = 1 / min(ranks) if ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    result["ndcg@10"] = dcg / idcg if idcg else 0.0
    top10 = set(ranked[:10])
    matched = len(top10 & gold)
    result.update({"exact_set@10": float(top10 == gold),
                   "precision@10": matched / max(len(ranked[:10]), 1),
                   "query_recall@10": matched / max(len(gold), 1),
                   "matched_count": matched,
                   "precision@1": float(bool(ranked and ranked[0] in gold)),
                   "reference_name_hit": float(any(
                       name in " ".join(candidate_name for _, candidate_name in ranked[:10])
                       for _, name in gold)),
                   "mean_query_precision@10": matched / max(len(ranked[:10]), 1),
                   "positive_count": len(gold)})
    return result


def tourismqa_geobench_spatialrag_metrics(documents: list[dict], gold_names: object,
                                          city: object) -> dict:
    """GeoBenchLLM TourismQA Spatial-RAG metric, preserving raw rank gains.

    Unlike the BM25 profile, this paper-flow adaptation does not deduplicate
    repeated ranked city/name rows: duplicate relevant rows contribute again
    to precision, recall, and DCG, exactly as the saved-run formula does.
    Precision always divides by k, including short or empty rankings.
    """
    normalize = lambda value: " ".join(str(value).casefold().strip().split())
    if not isinstance(city, str) or not city.strip():
        raise ValueError("GeoBenchLLM TourismQA scoring requires the question city.")
    city_key = normalize(city)
    gold = {(city_key, normalize(name)) for name in labels_for_answer(gold_names)
            if normalize(name)}
    if not isinstance(documents, list):
        raise ValueError("GeoBenchLLM TourismQA ranked candidates must be a list.")
    ranked = []
    for item in documents:
        if not isinstance(item, dict) or not isinstance(item.get("city"), str) \
                or not isinstance(item.get("name"), str):
            raise ValueError("Every ranked candidate must carry city and name strings.")
        ranked.append((normalize(item["city"]), normalize(item["name"])))
    hits = [int(pair in gold) for pair in ranked]
    result: dict[str, Any] = {"metric_type": "tourismqa_geobench_spatialrag",
                              "gold_count": len(gold), "output_count": len(ranked)}
    for cutoff in (1, 3, 5, 10):
        count = sum(hits[:cutoff])
        precision = count / cutoff
        recall = count / len(gold) if gold else 0.0
        result[f"precision@{cutoff}"] = precision
        result[f"recall@{cutoff}"] = recall
        result[f"f1@{cutoff}"] = (2 * precision * recall / (precision + recall)
                                   if precision + recall else 0.0)
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits[:cutoff]))
        idcg = sum(1 / math.log2(rank + 2) for rank in range(min(cutoff, len(gold))))
        result[f"ndcg@{cutoff}"] = dcg / idcg if idcg else 0.0
    first = next((rank for rank, hit in enumerate(hits, 1) if hit), None)
    result["mrr"] = 1 / first if first else 0.0
    return result


def spatialrag_mapqa_upstream_metrics(documents: list[dict], gold_answer: object,
                                      cutoff: int) -> dict:
    """SpatialRAG upstream MapQA verifier: unique normalized titles, fixed-k P/R.

    The verifier reports percentages outside this function. Gold strings are
    semicolon-separated, and its exact normalizer keeps only ASCII letters/digits.
    """
    import re

    if not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff < 1:
        raise ValueError("cutoff must be a positive integer")
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    gold = {normalize(value) for value in str(gold_answer or "").split(";") if normalize(value)}
    if not gold:
        raise ValueError("MapQA released answer must contain at least one normalized gold name")
    ranked = []
    seen = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Each retrieved document must be an object")
        name = normalize(document.get("title", ""))
        if name and name not in seen:
            ranked.append(name)
            seen.add(name)
    hits = [int(name in gold) for name in ranked[:cutoff]]
    relevant = sum(hits)
    first = next((rank for rank, hit in enumerate(hits, 1) if hit), None)
    dcg = sum(hit / math.log2(index + 2) for index, hit in enumerate(hits))
    idcg = sum(1 / math.log2(index + 2) for index in range(min(cutoff, len(gold))))
    return {"metric_type": "spatialrag_mapqa_upstream", "cutoff": cutoff,
            "precision": relevant / cutoff, "recall": relevant / len(gold),
            "hit": float(relevant > 0), "mrr": 1 / first if first else 0.0,
            "ndcg": dcg / idcg if idcg else 0.0,
            "gold_count": len(gold), "unique_ranked_count": len(ranked)}


def spatialrag_mapqa_upstream_answer_metrics(answer: object, gold_answer: object) -> dict:
    """Saved upstream MapQA generator audit: set exactness and text presence."""
    import re
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    gold = {normalize(value) for value in str(gold_answer or "").split(";") if normalize(value)}
    if not gold:
        raise ValueError("MapQA released answer must contain at least one normalized gold name")
    answer_text = str(answer or "")
    predicted = {normalize(value) for value in answer_text.split(";") if normalize(value)}
    normalized_text = normalize(answer_text)
    return {"metric_type": "spatialrag_mapqa_upstream_answer", "gold_count": len(gold),
            "exact_match": float(predicted == gold),
            "reference_text_present": float(all(value in normalized_text for value in gold))}


def geoqa2_external_micro_f1_metrics(predicted_answer: object, gold_answer: object) -> dict:
    """Legacy GeoQA733 sklearn micro-F1 for one single-label answer pair.

    For single-label multiclass data, sklearn's micro-F1 equals exact accuracy.
    This deliberately uses raw string equality, with no normalization.
    """
    if predicted_answer is None or gold_answer is None:
        return {"metric_type": "geoqa2_external_micro_f1", "status": "unscorable",
                "reason": "missing_predicted_or_gold_label"}
    return {"metric_type": "geoqa2_external_micro_f1",
            "micro_f1": float(predicted_answer == gold_answer),
            "gold_count": 1}


def llm_judge_acceptance_metrics(verdict: object, *, exact_match: object = None,
                                 reference_text_present: object = None) -> dict:
    """Encode an already-produced binary LLM-as-judge verdict without rejudging."""
    if not isinstance(verdict, str) or verdict.strip().upper() not in {"YES", "NO"}:
        raise ValueError("A completed judge result must be exactly YES or NO")
    accepted = float(verdict.strip().upper() == "YES")
    result: dict[str, Any] = {"metric_type": "llm_judge_acceptance",
                              "judge_acceptance": accepted,
                              "judge_rejection": 1.0 - accepted,
                              "judge_verdict": verdict.strip().upper()}
    for name, value in (("exact_match", exact_match),
                        ("reference_text_present", reference_text_present)):
        if isinstance(value, bool):
            result[name] = float(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value in (0, 1):
            result[name] = float(value)
    return result


def tourismqa_bm25_candidate_coverage_metrics(candidates: list[dict], gold_records: object,
                                              source_total_rows: object) -> dict:
    """Coverage across all evaluated TourismQA queries using a verified full corpus.

    The gold denominator counts distinct city/name labels per query, so the
    same POI relevant to different questions contributes once per question,
    matching the original baseline aggregation.
    """
    if (not isinstance(candidates, list) or not isinstance(source_total_rows, int)
            or isinstance(source_total_rows, bool) or source_total_rows < 0
            or len(candidates) != source_total_rows):
        raise ValueError("TourismQA corpus coverage requires the complete verified candidate source.")
    corpus = set()
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("city"), str) or not isinstance(item.get("name"), str):
            raise ValueError("Every TourismQA source candidate must carry string city and name fields.")
        corpus.add((" ".join(item["city"].casefold().strip().split()),
                    " ".join(item["name"].casefold().strip().split())))
    if not isinstance(gold_records, list) or not gold_records:
        raise ValueError("TourismQA corpus coverage requires the evaluated query gold records.")
    gold_total = covered_total = questions_with_gold = questions_with_covered_gold = 0
    per_query_coverage = []
    for row in gold_records:
        if not isinstance(row, dict) or not isinstance(row.get("city"), str):
            raise ValueError("Every TourismQA coverage gold record requires its question city.")
        city = " ".join(row["city"].casefold().strip().split())
        names = labels_for_answer(row.get("names"))
        gold = {(city, " ".join(str(name).casefold().strip().split())) for name in names
                if " ".join(str(name).casefold().strip().split())}
        gold_total += len(gold)
        covered = len(gold & corpus)
        covered_total += covered
        questions_with_gold += int(bool(gold))
        questions_with_covered_gold += int(bool(covered))
        per_query_coverage.append({"question_id": row.get("question_id"),
                                   "gold_count": len(gold),
                                   "candidate_gold_covered_count": covered,
                                   "candidate_gold_coverage": covered / max(len(gold), 1)})
    return {"metric_type": "tourismqa_bm25_candidate_coverage",
            "candidate_gold_covered_count": covered_total,
            "candidate_gold_count": gold_total,
            "candidate_gold_coverage": covered_total / max(gold_total, 1),
            "question_candidate_gold_coverage": (
                questions_with_covered_gold / max(questions_with_gold, 1)),
            "candidate_gold_covered_queries": questions_with_covered_gold,
            "candidate_gold_query_count": questions_with_gold,
            "query_candidate_gold_coverage": covered_total / max(gold_total, 1),
            "per_query_candidate_coverage": per_query_coverage,
            "candidate_source_rows": source_total_rows}


def geoagentic_name_retrieval_metrics(predicted: object, relevant: object) -> dict:
    """GeoAgenticRAG local-adaptation metrics, retaining its ASCII and rank rules."""
    normalize = lambda value: " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))
    gold = {normalize(value) for value in labels_for_answer(relevant) if normalize(value)}
    if not gold:
        raise ValueError("GeoAgenticRAG name retrieval requires nonempty gold names.")
    if not isinstance(predicted, list):
        raise ValueError("GeoAgenticRAG predictions must be a list of names.")
    ranked = [normalize(value) for value in predicted]
    result: dict[str, Any] = {"metric_type": "geoagentic_name_retrieval", "gold_count": len(gold)}
    for cutoff in (1, 5, 10, 50):
        found = len(set(ranked[:cutoff]) & gold)
        result[f"recall@{cutoff}"] = found / len(gold)
        result[f"hit@{cutoff}"] = float(found > 0)
    first = next((rank for rank, value in enumerate(ranked, 1) if value in gold), None)
    result["mrr"] = 1 / first if first else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank, value in enumerate(ranked[:10], 1) if value in gold)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    top10 = ranked[:10]
    matched = len(set(top10) & gold)
    result.update({"ndcg@10": dcg / idcg if idcg else 0.0,
                   "exact_set@10": float(set(top10) == gold),
                   "reference_name_hit": float(any(name in " ".join(top10) for name in gold)),
                   "precision@10": matched / 10,
                   "mean_query_recall@10": len(set(ranked[:10]) & gold) / len(gold),
                   "mean_query_precision@10": matched / 10,
                   "retrieved_gold@10": matched})
    return result


def geoqa2_name_retrieval_metrics(predicted: object, relevant: object) -> dict:
    """GeoQA2 local-adaptation name metrics, including exact-set reference hit."""
    normalize = lambda value: " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))
    gold = {normalize(value) for value in labels_for_answer(relevant) if normalize(value)}
    if not gold:
        raise ValueError("GeoQA2 local name retrieval requires nonempty gold names.")
    if not isinstance(predicted, list):
        raise ValueError("GeoQA2 local predictions must be a list of names.")
    ranked = [normalize(value) for value in predicted]
    ranked = [value for value in ranked if value]
    result: dict[str, Any] = {"metric_type": "geoqa2_name_retrieval", "gold_count": len(gold)}
    for cutoff in (1, 5, 10, 50):
        matched = len(set(ranked[:cutoff]) & gold)
        result[f"recall@{cutoff}"] = matched / len(gold)
        result[f"hit@{cutoff}"] = float(matched > 0)
    first = next((rank for rank, value in enumerate(ranked, 1) if value in gold), None)
    result["mrr"] = 1 / first if first else 0.0
    dcg = sum(1 / math.log2(rank + 1)
              for rank, value in enumerate(ranked[:10], 1) if value in gold)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    top10 = ranked[:10]
    matched10 = len(set(top10) & gold)
    top1 = float(bool(ranked and ranked[0] in gold))
    result.update({"ndcg@10": dcg / idcg if idcg else 0.0,
                   "exact_set@10": float(set(top10) == gold),
                   "reference_name_hit": float(matched10 > 0),
                   "precision@10": matched10 / 10,
                   "answer_accuracy_top1": top1,
                   "accuracy_gold_available": top1,
                   "accuracy_generated_with_gold": top1,
                   "accuracy_executed_with_gold": top1,
                   "mean_query_recall@10": matched10 / len(gold),
                   "mean_query_precision@10": matched10 / 10,
                   "retrieved_gold@10": matched10})
    return result


def mapqa_osm_answer_metrics(answer, gold_answer):
    """Full answer-set exactness and diagnostic reference-text coverage used by MapQA OSM."""
    def normalize(value):
        return " ".join(str(value).casefold().strip().rstrip(".!。！").split())

    reference = labels_for_answer(gold_answer)
    expected = {normalize(part) for value in reference for part in str(value).split(";") if part.strip()}
    answer_text = str(answer or "")
    predicted = {normalize(part) for part in answer_text.split(";") if part.strip()}
    return {"metric_type": "mapqa_osm_answer", "exact_match": float(
                bool(answer_text) and bool(expected) and predicted == expected),
            "reference_text_present": float(bool(answer_text) and bool(expected)
                and all(name in normalize(answer_text) for name in expected)),
            "gold_count": len(expected)}


def mapqa_sequential_acceptance_metrics(record: dict, gold_answer, http_status) -> dict:
    """MapQA sequential queue acceptance rule, preserved from its runner.

    Automatic acceptance requires HTTP 200, complete-set exactness or reference
    text presence, a saved query tree, and an answer evidence chain. A manual
    semantic pass is accepted only with its saved rationale, as in the runner.
    """
    response = record.get("backend_response")
    if not isinstance(response, dict):
        response = record.get("response")
    if not isinstance(response, dict):
        response = {}
    answer = record.get("answer")
    if answer is None:
        answer = response.get("answer", "")
    answer_metrics = mapqa_osm_answer_metrics(answer, gold_answer)
    exact_match = bool(answer_metrics["exact_match"])
    reference_text_present = bool(answer_metrics["reference_text_present"])
    has_query_tree = bool(response.get("query_tree") or response.get("tree"))
    has_evidence_chain = bool(response.get("answer_basis") or response.get("evidence_report"))
    automatic_pass = (http_status == 200 and (exact_match or reference_text_present)
                      and has_query_tree and has_evidence_chain)
    manual_reason = str(record.get("manual_pass_reason") or "").strip()
    manual_pass = bool(record.get("manual_semantic_pass")) and bool(manual_reason)
    passed = bool(automatic_pass or manual_pass)
    if manual_pass:
        reason = "manually reviewed semantic answer with saved rationale"
    elif http_status != 200:
        reason = "request did not return HTTP 200"
    elif not exact_match and not reference_text_present:
        reason = "answer does not match or contain the reference answer"
    elif not has_query_tree:
        reason = "saved response has no query tree"
    elif not has_evidence_chain:
        reason = "saved response has no answer evidence chain"
    else:
        reason = "reference answer supported by a saved query tree and evidence chain"
    return {"metric_type": "mapqa_sequential_acceptance",
            "sequential_pass": float(passed), "passed": passed,
            "automatic_pass": float(bool(automatic_pass)), "manual_pass": float(bool(manual_pass)),
            "exact_match": float(exact_match),
            "reference_text_present": float(reference_text_present),
            "has_query_tree": float(has_query_tree),
            "has_evidence_chain": float(has_evidence_chain),
            "pass_reason": reason,
            "gold_count": answer_metrics.get("gold_count", 0)}


def labels_for_answer(value):
    """Flatten released reference answers without applying ranking normalization."""
    if isinstance(value, list):
        return [item for child in value for item in labels_for_answer(child)]
    if isinstance(value, dict):
        for key in ("title", "name", "Name", "label", "text", "value", "entity", "answer", "amenity"):
            if key in value:
                return labels_for_answer(value[key])
        return []
    if value is None:
        return []
    return [str(value)]


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
_URI_RE = re.compile(rb"^<([^>]*)>$")
_TRAILING_ID_RE = re.compile(r"_\d+$")


def geoquestions_norm_value(value: str):
    value = re.sub(r"\s+", " ", str(value).strip().strip('"'))
    if _NUM_RE.fullmatch(value):
        try:
            return ("num", round(float(value), 9))
        except ValueError:
            pass
    return ("str", value)


def geoquestions_value_aliases(value: str) -> set[tuple]:
    """Alias rules copied from the released BM25 GeoQuestions scorer."""
    raw = str(value).strip().strip('"')
    candidates = {raw}
    uri = _URI_RE.match(raw.encode("utf-8", "ignore"))
    if uri:
        local = unquote(uri.group(1).decode("utf-8", "replace"))
        candidates.add(local)
        raw = local
    elif re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I):
        local = unquote(re.split(r"[/#]", raw)[-1])
        candidates.add(local)
        raw = local
    for prefix in ("geoentity_", "osnientity_", "osientity_", "resource_"):
        if raw.casefold().startswith(prefix):
            candidates.add(raw[len(prefix):])
            raw = raw[len(prefix):]
    candidates.add(_TRAILING_ID_RE.sub("", raw))
    forms = set()
    for candidate in candidates:
        forms.add(geoquestions_norm_value(candidate))
        words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", candidate)
        words = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", words)
        words = re.sub(r"[_]+", " ", words)
        forms.add(geoquestions_norm_value(words))
    return forms


def parse_geoquestions_gold(answer: object) -> list[tuple]:
    if answer is None:
        return []
    text = str(answer).strip()
    if not text:
        return []
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if "boolean" in parsed:
                return [(geoquestions_norm_value(str(bool(parsed["boolean"]))),)]
        except Exception:
            pass
    csv.field_size_limit(sys.maxsize)
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) <= 1:
        return []
    return [tuple(geoquestions_norm_value(cell) for cell in row if str(cell).strip())
            for row in rows[1:] if row and any(str(cell).strip() for cell in row)]


def geoquestions_bm25_document_metrics(answer: object, documents: list[dict]) -> dict:
    """Faithful per-question metrics for BM25's ranked RDF triple documents."""
    rows = parse_geoquestions_gold(answer)
    gold_values = set(value for row in rows for value in row)
    if not gold_values:
        raise ValueError("No gold values could be parsed from the released answer.")
    if not documents:
        raise ValueError("No ranked RDF documents were returned.")
    alias_map: dict[tuple, set[tuple]] = {}
    for value in gold_values:
        alias_map[value] = {value}
        for alias in geoquestions_value_aliases(str(value[1])):
            alias_map.setdefault(alias, set()).add(value)
    first_rank: dict[tuple, int] = {}
    relevant_docs_at10 = 0
    doc_gains: list[int] = []
    for rank, document in enumerate(documents, 1):
        components = document.get("components")
        if not isinstance(components, list):
            raise ValueError("Every GeoQuestions BM25 document needs its RDF components list.")
        aliases = set()
        for component in components:
            aliases.update(geoquestions_value_aliases(component))
        matched = set()
        for alias in aliases:
            matched.update(alias_map.get(alias, ()))
        for value in matched - first_rank.keys():
            first_rank[value] = rank
        relevant_doc = bool(matched)
        if rank <= 10 and relevant_doc:
            relevant_docs_at10 += 1
        doc_gains.append(int(relevant_doc))
    metrics = {}
    for k in (1, 5, 10, 50):
        found = sum(rank <= k for rank in first_rank.values())
        metrics[f"recall@{k}"] = found / len(gold_values)
        metrics[f"hit@{k}"] = float(found > 0)
    first = min(first_rank.values(), default=None)
    metrics["mrr"] = 1 / first if first else 0.0
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(doc_gains[:10], 1))
    ideal_count = min(10, sum(bool(row) for row in rows))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    metrics["ndcg@10"] = dcg / idcg if idcg else 0.0
    metrics["precision@10"] = relevant_docs_at10 / min(10, len(documents))
    metrics["reference_name_hit@10"] = float(relevant_docs_at10 > 0)
    metrics["micro_recall@10"] = sum(rank <= 10 for rank in first_rank.values()) / len(gold_values)
    metrics["mean_query_recall@10"] = metrics["recall@10"]
    metrics["gold_value_count"] = len(gold_values)
    metrics["gold_row_count"] = len(rows)
    metrics["retrieved_gold_values@10"] = sum(rank <= 10 for rank in first_rank.values())
    return metrics


def geoquestions_spatialrag_document_metrics(answer: object, documents: list[dict]) -> dict:
    """SpatialRAG GeoQuestions scorer, retaining numeric and WKT equality rules.

    Candidate WKT must be present as `geom_wkt`; external blob references are
    rejected because the scorer cannot safely infer a host-local blob path.
    """
    rows = parse_geoquestions_gold(answer)
    targets = {value for row in rows for value in row}
    if not targets:
        raise ValueError("No gold values could be parsed from the released answer.")
    if not documents:
        raise ValueError("No ranked SpatialRAG documents were returned.")
    wkt_targets = {target: None for target in targets
                   if str(target[1])[:10].upper().startswith(
                       ("POINT", "POLYGON", "MULTI", "LINESTRING", "GEOMETRY"))}
    shapely_wkt = None
    if wkt_targets:
        try:
            from shapely import wkt as shapely_wkt_module
            shapely_wkt = shapely_wkt_module
        except ImportError as exc:
            raise ValueError("WKT gold scoring requires the installed Shapely dependency.") from exc
        for target in list(wkt_targets):
            try:
                wkt_targets[target] = shapely_wkt.loads(str(target[1]))
            except Exception as exc:
                raise ValueError("A WKT gold value could not be parsed.") from exc

    number_pattern = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
    first_rank: dict[tuple, int] = {}
    doc_gains: list[int] = []
    relevant_docs_at10 = 0
    for rank, document in enumerate(documents, 1):
        if not isinstance(document, dict):
            raise ValueError("Every SpatialRAG candidate must be a document object.")
        text = " ".join(str(document.get(key, "") or "") for key in ("title", "content", "id"))
        aliases: set[tuple] = set()
        for key in ("title", "content", "id"):
            aliases.update(geoquestions_value_aliases(str(document.get(key, "") or "")))
        text_numbers: set[float] = set()
        for number in number_pattern.findall(text):
            try:
                text_numbers.add(round(float(number), 9))
            except ValueError:
                pass
        raw_wkt = document.get("geom_wkt")
        if not raw_wkt and document.get("geom_wkt_ref") and wkt_targets:
            raise ValueError("SpatialRAG candidate uses geom_wkt_ref; pass its verified WKT as geom_wkt to the scorer.")
        candidate_geometry = None
        if raw_wkt and wkt_targets:
            try:
                candidate_geometry = shapely_wkt.loads(str(raw_wkt))
            except Exception:
                candidate_geometry = None

        matched: set[tuple] = set()
        for target in targets:
            if target in aliases:
                matched.add(target)
                continue
            if target[0] == "num" and round(float(target[1]), 9) in text_numbers:
                matched.add(target)
                continue
            gold_geometry = wkt_targets.get(target)
            if gold_geometry is not None and candidate_geometry is not None:
                try:
                    if candidate_geometry.equals(gold_geometry):
                        matched.add(target)
                except Exception:
                    pass
        for target in matched:
            first_rank.setdefault(target, rank)
        doc_gains.append(int(bool(matched)))
        if rank <= 10 and matched:
            relevant_docs_at10 += 1

    metrics: dict[str, Any] = {}
    for k in (1, 5, 10, 50):
        found = sum(rank <= k for rank in first_rank.values())
        metrics[f"recall@{k}"] = found / len(targets)
        metrics[f"hit@{k}"] = float(found > 0)
    first = min(first_rank.values(), default=None)
    metrics["mrr"] = 1 / first if first else 0.0
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(doc_gains[:10], 1))
    ideal_count = min(10, max(1, len(rows)))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    metrics["ndcg@10"] = dcg / idcg
    metrics["mean_query_precision@10"] = relevant_docs_at10 / min(10, len(documents))
    metrics["reference_name_hit@10"] = float(relevant_docs_at10 > 0)
    metrics["micro_recall@10"] = sum(rank <= 10 for rank in first_rank.values()) / len(targets)
    metrics["gold_value_count"] = len(targets)
    metrics["gold_row_count"] = len(rows)
    metrics["retrieved_gold_values@10"] = sum(rank <= 10 for rank in first_rank.values())
    return metrics
