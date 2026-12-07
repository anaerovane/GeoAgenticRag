#!/usr/bin/env python3
"""Page benchmark questions, call one shared algorithm endpoint, then score gold."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scoring.metric_core import (bm25_mapqa_official_metrics, geoquestions_bm25_document_metrics,
                         candidate_corpus_coverage_metrics,
                         geoquestions_spatialrag_document_metrics, name_ranking_metrics,
                         mapqa_spatialrag_table3_metrics,
                         mapqa_spatialrag_retrieval_metrics,
                         bm25_mapqa_ame_metrics,
                         mapqa_agentic_answer_rank_metrics, mapqa_osm_answer_metrics,
                         mapqa_sequential_acceptance_metrics,
                         tourismqa_ranked_answer_metrics,
                         tourismqa_neighbor_transfer_metrics,
                         tourismqa_segmented_neighbor_metrics,
                         tourismqa_bm25_city_retrieval_metrics,
                         tourismqa_candidate_pool_hit_metrics,
                         tourismqa_geobench_spatialrag_metrics,
                         tourismqa_spatialrag_fixed_retrieval_metrics,
                         tourismqa_bm25_candidate_coverage_metrics,
                         geoquestions_agentic_answer_metrics,
                         geoagentic_name_retrieval_metrics,
                         geoqa2_name_retrieval_metrics,
                         spatialrag_mapqa_upstream_metrics,
                         spatialrag_mapqa_upstream_answer_metrics,
                         geoqa2_external_micro_f1_metrics,
                         llm_judge_acceptance_metrics,
                         normalize_name,
                         random_mapqa_expected_metrics)


def http_json(url: str, payload: dict, timeout: float) -> tuple[int, dict]:
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Accept": "application/json", "Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            value = json.load(response)
            status = response.status
    except HTTPError as exc:
        status = exc.code
        try:
            value = json.loads(exc.read(2_000_000).decode("utf-8", errors="replace"))
        except (ValueError, OSError):
            value = {"detail": "Non-JSON HTTP error response."}
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"Request failed for {url}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"The endpoint {url} returned non-object JSON.")
    return status, value


def norm(value: object) -> str:
    text = str(value).casefold().strip()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text)).strip()


def labels(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        output = []
        for item in value:
            output.extend(labels(item))
        return output
    if isinstance(value, dict):
        for key in ("title", "name", "Name", "label", "text", "value", "entity", "answer", "amenity"):
            if key in value:
                return labels(value[key])
    return []


def token_f1(gold: object, answer: object) -> float:
    expected = [norm(value).split() for value in labels(gold)]
    predicted = norm(answer).split()
    if not expected or not predicted:
        return 0.0
    best = 0.0
    for gold_tokens in expected:
        common = sum((__import__("collections").Counter(gold_tokens)
                      & __import__("collections").Counter(predicted)).values())
        if common:
            precision, recall = common / len(predicted), common / len(gold_tokens)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def observed_runtime(response: dict, latency: float | None, succeeded: bool) -> dict:
    """Copy only explicit numeric usage observations from the completed method response."""
    observation: dict[str, object] = {"latency_seconds": latency, "execution_success": succeeded}
    result = response.get("result") if isinstance(response.get("result"), dict) else {}
    usage = result.get("model_usage") or result.get("usage")
    if isinstance(usage, dict):
        for output, inputs in (("input_tokens", ("input_tokens", "prompt_tokens")),
                               ("output_tokens", ("output_tokens", "completion_tokens")),
                               ("total_tokens", ("total_tokens",))):
            value = next((usage.get(key) for key in inputs if usage.get(key) is not None), None)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                observation[output] = value
    calls = result.get("llm_calls")
    if isinstance(calls, list):
        observation["logical_llm_calls"] = len(calls)
        input_tokens = output_tokens = total_tokens = 0
        observed = 0
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_usage = call.get("usage") or call.get("usage_metadata")
            if not isinstance(call_usage, dict):
                continue
            in_value = call_usage.get("input_tokens", call_usage.get("prompt_tokens"))
            out_value = call_usage.get("output_tokens", call_usage.get("completion_tokens"))
            total_value = call_usage.get("total_tokens")
            if isinstance(in_value, (int, float)) and isinstance(out_value, (int, float)):
                input_tokens += in_value
                output_tokens += out_value
                total_tokens += total_value if isinstance(total_value, (int, float)) else in_value + out_value
                observed += 1
        if observed == len(calls) and calls:
            observation["input_tokens"] = input_tokens
            observation["output_tokens"] = output_tokens
            observation["total_tokens"] = total_tokens
    tools = result.get("tool_calls")
    if isinstance(tools, list):
        observation["tool_calls"] = len(tools)
    return observation


def annotation_stratifiers(dataset: str, question: str, gold_record: dict,
                          annotation_name: str) -> dict[str, object]:
    """Build only the subgroup labels defined by the retained analysis scripts."""
    annotations = gold_record.get("score_annotations")
    annotation = annotations.get(annotation_name) if isinstance(annotations, dict) else None
    if not isinstance(annotation, dict):
        raise ValueError(f"No configured {annotation_name!r} annotation for {dataset!r}.")
    required = ("complexity_band", "difficulty_band")
    if any(not isinstance(annotation.get(field), str) or not annotation[field]
           for field in required):
        raise ValueError(f"The {annotation_name!r} annotation lacks complexity/difficulty bands.")
    result: dict[str, object] = {"annotation_source": annotation_name,
                                 "complexity_band": annotation["complexity_band"],
                                 "difficulty_band": annotation["difficulty_band"]}
    if dataset == "mapqa_ame":
        if len(re.findall(r"\bwithin\s+50\s*m\s+of\b", question, re.I)) != 1:
            raise ValueError("MapQA-AME structural grouping requires exactly one explicit 50 m relation.")
        result["complexity_group"] = "单一空间关系"
    if dataset == "geoquestions1089":
        category = str(annotation.get("official_category", ""))
        group = ({**{key: "Single relation" for key in "BCD"},
                  "F": "Multiple conditions", "E": "Multi-step reasoning"}).get(category)
        if category:
            result["official_category"] = category
        if group:
            result["complexity_group"] = group
    return result


def singapore_score(gold: object, gold_record: dict, result: dict) -> dict:
    """Score Singapore nearest-feature outputs against its real gold evidence."""
    evidence = gold_record.get("evidence")
    nearest = evidence.get("nearest_result") if isinstance(evidence, dict) else None
    if gold_record.get("task_type") != "nearest_feature" or not isinstance(nearest, list) or not nearest:
        return {"metric_type": "singapore_spatial", "status": "unscorable",
                "reason": "This task type needs a task-specific spatial output scorer."}
    expected = nearest[0]
    expected_name = expected.get("label") if isinstance(expected, dict) else None
    target = norm(expected_name) if expected_name else ""
    candidates = result.get("candidates")
    if isinstance(candidates, list):
        ranked = [next((norm(label) for label in labels(item) if norm(label)), "") for item in candidates]
        rank = next((i for i, label in enumerate(ranked, 1) if label == target), None)
        source_ref = result.get("source_ref") if isinstance(result.get("source_ref"), dict) else {}
        return {"metric_type": "singapore_nearest_feature", "target_name": expected_name,
                "candidate_source_rows": source_ref.get("total_rows"),
                "returned_candidates": len(candidates), "rank": rank,
                "hit@1": float(rank == 1), "hit@5": float(rank is not None and rank <= 5),
                "hit@10": float(rank is not None and rank <= 10),
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                "gold_distance_m": expected.get("distance_m")}
    answer = result.get("answer")
    target_answer = gold_record.get("reference_answer", gold)
    answer_metrics = {"exact_match": float(norm(answer) == norm(target_answer)) if answer is not None else 0.0,
                      "token_f1": token_f1(target_answer, answer)}
    if target:
        answer_metrics["target_name_in_answer"] = float(target in norm(answer)) if answer is not None else 0.0
    answer_metrics["metric_type"] = "singapore_spatial_answer"
    return answer_metrics


def score(gold: object, result: dict, *, metric: str = "auto", extra: dict | None = None,
          dataset: str | None = None, gold_record: dict | None = None,
          metric_options: dict | None = None) -> dict:
    if metric == "singapore_nearest_feature" and gold_record is not None:
        return singapore_score(gold, gold_record, result)
    if metric == "tourismqa_ranked_answer":
        try:
            options = metric_options or {}
            return tourismqa_ranked_answer_metrics(
                result, gold, gold_record or {}, mrr_cutoff=options.get("mrr_cutoff", 50))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_neighbor_transfer":
        try:
            return tourismqa_neighbor_transfer_metrics(result, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_segmented_neighbor_transfer":
        try:
            return tourismqa_segmented_neighbor_metrics(result, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_candidate_pool_hit":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_candidate_pool"}
        try:
            return tourismqa_candidate_pool_hit_metrics(
                candidates, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_bm25_city_retrieval":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_city_name_candidates"}
        try:
            metrics = tourismqa_bm25_city_retrieval_metrics(candidates, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
        return {**metrics, "matched@10": metrics["matched_count"]}
    if metric == "tourismqa_spatialrag_fixed_retrieval":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_city_name_candidates"}
        try:
            return tourismqa_spatialrag_fixed_retrieval_metrics(
                candidates, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_geobench_spatialrag":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable",
                    "reason": "missing_ranked_city_name_candidates"}
        try:
            return tourismqa_geobench_spatialrag_metrics(
                candidates, gold, (gold_record or {}).get("city"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "spatialrag_mapqa_upstream":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_retrieved_documents"}
        try:
            return spatialrag_mapqa_upstream_metrics(
                candidates, gold, (metric_options or {}).get("cutoff", 10))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "spatialrag_mapqa_upstream_answer":
        try:
            return spatialrag_mapqa_upstream_answer_metrics(result.get("answer"), gold)
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "geoqa2_external_micro_f1":
        return geoqa2_external_micro_f1_metrics(result.get("answer"), gold)
    if metric == "llm_judge_acceptance":
        try:
            return llm_judge_acceptance_metrics(
                (extra or {}).get("llm_judge_verdict"),
                exact_match=(extra or {}).get("exact_match"),
                reference_text_present=(extra or {}).get("reference_text_present"))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "tourismqa_bm25_candidate_coverage":
        candidates = result.get("candidates")
        source_ref = result.get("source_ref")
        total_rows = source_ref.get("total_rows") if isinstance(source_ref, dict) else None
        try:
            return tourismqa_bm25_candidate_coverage_metrics(
                candidates, (gold_record or {}).get("query_gold_records"), total_rows)
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "geoagentic_name_retrieval":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_name_candidates"}
        try:
            predictions = [item if isinstance(item, str) else labels(item)[0]
                           for item in candidates if isinstance(item, str) or labels(item)]
            return geoagentic_name_retrieval_metrics(predictions, gold)
        except (ValueError, TypeError, IndexError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "mapqa_spatialrag_table3":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_candidates"}
        expected = labels(gold)
        cutoffs = (metric_options or {}).get("cutoffs", [1, 3, 5, 10])
        if (not isinstance(cutoffs, list) or not cutoffs
                or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs)):
            return {"metric_type": metric, "status": "unscorable", "reason": "invalid_cutoffs"}
        try:
            return {"metric_type": metric,
                    **mapqa_spatialrag_table3_metrics(labels(candidates), expected, cutoffs)}
        except (TypeError, ValueError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "mapqa_spatialrag_retrieval":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_candidates"}
        expected = labels(gold)
        options = metric_options or {}
        cutoffs = options.get("cutoffs", [1, 5, 10, 50])
        precision10_mode = options.get("precision10_mode", "returned_count")
        if (not isinstance(cutoffs, list) or not cutoffs
                or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs)):
            return {"metric_type": metric, "status": "unscorable", "reason": "invalid_cutoffs"}
        try:
            return {"metric_type": metric,
                    **mapqa_spatialrag_retrieval_metrics(
                        labels(candidates), expected, cutoffs, precision10_mode)}
        except (TypeError, ValueError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "mapqa_selected_entity" and isinstance(extra, dict):
        # QTroute can return a verbose explanation plus a separately identified
        # selected entity from its own execution evidence. Score that declared
        # prediction field so verbosity does not dilute entity-answer metrics.
        bases = extra.get("answer_basis")
        if isinstance(bases, dict):
            bases = [bases]
        if isinstance(bases, list):
            selected = []
            for basis in bases:
                spatial = basis.get("resolved_spatial_answer") if isinstance(basis, dict) else None
                if isinstance(spatial, dict) and isinstance(spatial.get("answer"), str):
                    selected.append(spatial["answer"])
            if selected:
                expected = {norm(value) for value in labels(gold) if norm(value)}
                predicted = {norm(value) for value in selected if norm(value)}
                return {"metric_type": "mapqa_selected_entity", "exact_match": float(bool(expected & predicted)),
                        "token_f1": token_f1(gold, selected[0]), "gold_count": len(expected),
                        "prediction_field": "prediction_context.answer_basis[].resolved_spatial_answer.answer"}
        return {"metric_type": "mapqa_selected_entity", "status": "unscorable",
                "reason": "selected_entity_evidence_missing"}
    if metric == "geoqa2_exact":
        import csv
        import io
        import json

        def normalize_cell(value: object) -> tuple[str, object]:
            text = re.sub(r"\s+", " ", str(value).strip().strip('"'))
            if re.fullmatch(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", text):
                try:
                    return ("num", round(float(text), 9))
                except ValueError:
                    pass
            return ("str", text)

        expected: tuple[str, object] | None = None
        if isinstance(gold, dict) and "boolean" in gold:
            expected = ("ask", bool(gold["boolean"]))
        elif isinstance(gold, str) and gold.strip().startswith("{"):
            try:
                parsed = json.loads(gold)
                if isinstance(parsed, dict) and "boolean" in parsed:
                    expected = ("ask", bool(parsed["boolean"]))
            except json.JSONDecodeError:
                pass
        if expected is None and isinstance(gold, str):
            csv_rows = list(csv.reader(io.StringIO(gold)))
            if csv_rows:
                expected = ("select", sorted(tuple(normalize_cell(cell) for cell in row)
                                              for row in csv_rows[1:] if row))
        if expected is None:
            return {"metric_type": "geoqa2_exact", "status": "unscorable", "reason": "unsupported_gold_result_shape"}
        if "boolean" in result:
            predicted = ("ask", bool(result["boolean"]))
        elif isinstance(result.get("rows"), list):
            predicted = ("select", sorted(tuple(normalize_cell(value) for value in row.values())
                                           for row in result["rows"] if isinstance(row, dict)))
        else:
            return {"metric_type": "geoqa2_exact", "status": "unscorable", "reason": "missing_executed_query_rows"}
        return {"metric_type": "geoqa2_exact", "exact_accuracy": float(predicted == expected),
                "query_kind": expected[0], "gold_count": len(expected[1]) if expected[0] == "select" else 1}
    if metric == "geoquestions_agentic_answer":
        try:
            return geoquestions_agentic_answer_metrics(result, gold, gold_record or {})
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "geoqa2_name_retrieval":
        try:
            return geoqa2_name_retrieval_metrics(labels(result.get("candidates")), labels(gold))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "geoquestions_bm25_documents":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_documents"}
        try:
            metrics = geoquestions_bm25_document_metrics(gold, candidates)
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
        return {"metric_type": metric, "gold_count": metrics["gold_value_count"],
                "matched_count": metrics["retrieved_gold_values@10"], **metrics}
    if metric == "geoquestions_spatialrag_documents":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_documents"}
        try:
            metrics = geoquestions_spatialrag_document_metrics(gold, candidates)
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
        return {"metric_type": metric, "gold_count": metrics["gold_value_count"],
                "matched_count": metrics["retrieved_gold_values@10"], **metrics}
    if metric in {"mapqa_bm25_official", "mapqa_query_hit_ranking"}:
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_candidates"}
        gold_values = labels(gold)
        ranked_values = labels(candidates)
        if not gold_values:
            return {"metric_type": metric, "status": "unscorable", "reason": "empty_gold"}
        cutoffs = (metric_options or {}).get("cutoffs", [1, 5, 10, 50])
        if (not isinstance(cutoffs, list) or not cutoffs or
                any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs)):
            return {"metric_type": metric, "status": "unscorable", "reason": "invalid_cutoffs"}
        try:
            return {"metric_type": metric, **bm25_mapqa_official_metrics(ranked_values, gold_values, cutoffs)}
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "mapqa_bm25_ame":
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_ranked_candidates"}
        cutoffs = (metric_options or {}).get("cutoffs", [1, 5, 10, 50])
        if (not isinstance(cutoffs, list) or not cutoffs or
                any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs)):
            return {"metric_type": metric, "status": "unscorable", "reason": "invalid_cutoffs"}
        try:
            return {"metric_type": metric,
                    **bm25_mapqa_ame_metrics(labels(candidates), labels(gold), cutoffs)}
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "random_expected_mapqa":
        options = metric_options or {}
        records = result.get("candidates")
        if not isinstance(records, list):
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_full_candidate_corpus"}
        source_ref = result.get("source_ref")
        total_rows = source_ref.get("total_rows") if isinstance(source_ref, dict) else None
        if (not isinstance(total_rows, int) or isinstance(total_rows, bool)
                or total_rows < 1 or len(records) != total_rows):
            return {"metric_type": metric, "status": "unscorable",
                    "reason": "random_expectation_requires_complete_corpus_and_verified_total_rows"}
        task = options.get("task")
        if task not in {"adjacent", "amenities", "amenities_around", "amenities_around_specific",
                        "compare_closer", "direction_nearest", "nearest_amenity"}:
            return {"metric_type": metric, "status": "unscorable", "reason": "missing_or_unknown_official_task"}
        corpus_values = [value for row in records for value in labels(row)]
        vocabulary = {str(value).strip().casefold() for value in corpus_values if str(value).strip()}
        raw_gold = labels(gold)
        normalized_gold = {str(value).strip().casefold() for value in raw_gold if str(value).strip()}
        if task == "amenities_around":
            expanded = set()
            for value in normalized_gold:
                if value not in vocabulary:
                    expanded.update(part.strip().casefold() for part in value.split(";") if part.strip())
                else:
                    expanded.add(value)
            normalized_gold = expanded
        relevant = len(normalized_gold & vocabulary)
        cutoffs = options.get("cutoffs", [1, 5, 10, 50])
        try:
            metrics = random_mapqa_expected_metrics(len(records), relevant, cutoffs)
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
        return {"metric_type": metric, "gold_count": relevant, **metrics}
    if metric == "mapqa_agentic_answer_rank":
        try:
            return mapqa_agentic_answer_rank_metrics(result.get("answer"), labels(gold))
        except (ValueError, TypeError) as exc:
            return {"metric_type": metric, "status": "unscorable", "reason": str(exc)}
    if metric == "mapqa_osm_answer":
        return mapqa_osm_answer_metrics(result.get("answer"), gold)
    if metric == "mapqa_sequential_acceptance":
        observed_other = extra.get("other") if isinstance(extra, dict) else None
        if not isinstance(observed_other, dict):
            observed_other = extra
        if not isinstance(extra, dict) or not isinstance(observed_other, dict) \
                or observed_other.get("attempt_observed") is not True:
            return {"metric_type": metric, "status": "unscorable",
                    "reason": "missing_observed_sequential_attempt"}
        observed_response = observed_other.get("backend_response")
        record = {**result, "backend_response": observed_response,
                  "manual_semantic_pass": observed_other.get("manual_semantic_pass"),
                  "manual_pass_reason": observed_other.get("manual_pass_reason")}
        return mapqa_sequential_acceptance_metrics(
            record, gold, extra.get("http_status"))
    if metric == "mapqa_osm_query_gate":
        # Reuse the retained operational gate verbatim. The gate consumes the
        # actual QTroute result tree/evidence, plus the already loaded reference.
        if not isinstance(extra, dict) or not isinstance(extra.get("http_status"), int):
            return {"metric_type": metric, "status": "unscorable",
                    "reason": "missing_observed_algorithm_http_status"}
        gate_path = Path(__file__).resolve().parent / "MapQA-OSM/mapqa/mapqa_gate.py"
        spec = importlib.util.spec_from_file_location("qtroute_mapqa_gate", gate_path)
        if spec is None or spec.loader is None:
            return {"metric_type": metric, "status": "unscorable", "reason": "gate_scorer_unavailable"}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        answer = result.get("answer")
        answer_metrics = mapqa_osm_answer_metrics(answer, gold)
        gold_text = "; ".join(labels(gold))
        gate_input = {
            "http_status": extra["http_status"],
            "response": {**result, **(extra.get("other") if isinstance(extra.get("other"), dict) else {})},
            "exact_match": bool(answer_metrics.get("exact_match")),
            "reference_text_present": bool(answer_metrics.get("reference_text_present")),
            "reference_answer": gold_text,
            "question": (extra or {}).get("question", ""),
        }
        assessment = module.assess(gate_input)
        return {"metric_type": metric, "gate_pass": float(assessment["passed"]),
                "passed": assessment["passed"],
                "failure_reasons": assessment["failure_reasons"],
                "live_osm_category_comparison": assessment["live_osm_category_comparison"],
                "evidence_source": "MapQA-OSM/mapqa/mapqa_gate.py::assess"}
    if metric == "relation_f1":
        def relation_name(value: object) -> str:
            """Compare relation vocabulary by its canonical local operator name."""
            text = str(value).strip().casefold()
            text = text.rsplit("#", 1)[-1].rsplit("/", 1)[-1].rsplit(":", 1)[-1]
            text = re.sub(r"[^a-z0-9]+", "", text)
            aliases = {
                "within": "sfwithin", "contains": "sfcontains",
                "touches": "sftouches", "intersects": "sfintersects",
                "intersect": "sfintersects", "crosses": "sfcrosses",
                "overlaps": "sfoverlaps", "distance": "distance",
                "aboveleft": "aboveleft", "aboveright": "aboveright",
                "belowleft": "belowleft", "belowright": "belowright",
                "above": "above", "below": "below", "left": "left", "right": "right",
                "boundary": "boundary", "centroid": "centroid",
            }
            if text.startswith("sf"):
                return text
            return aliases.get(text, text)

        predicted = result.get("relations")
        if predicted is None:
            predicted = (extra or {}).get("relations", [])
        pred_labels = set()
        for item in predicted if isinstance(predicted, list) else []:
            value = item.get("uri", item.get("relation", item.get("label", ""))) if isinstance(item, dict) else item
            if value:
                pred_labels.add(relation_name(value))
        # The GeoQuestions1089 source contains the released reference SPARQL
        # query. Extract only operators the retained GeoQA2 relation detector
        # can emit; do not count area/aggregation operators as relations.
        operator_pattern = re.compile(
            r"(?:geof|strdf|geo|geosparql):((?:sf(?:Within|Contains|Touches|Intersects|Crosses|Overlaps)|"
            r"distance|above_left|above_right|below_left|below_right|above|below|left|right|"
            r"within|contains|touches|intersects|crosses|overlaps|boundary))\b",
            flags=re.IGNORECASE,
        )
        gold_labels = {relation_name(value) for value in operator_pattern.findall(str(gold))}
        overlap = len(pred_labels & gold_labels)
        precision = overlap / len(pred_labels) if pred_labels else 0.0
        recall = overlap / len(gold_labels) if gold_labels else 0.0
        return {"metric_type": "relation_f1", "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "predicted_count": len(pred_labels), "gold_count": len(gold_labels)}
    candidates = result.get("candidates")
    if isinstance(candidates, list) and metric == "name_ranking":
        expected_values = labels(gold)
        ranked_values = labels(candidates)
        if not expected_values:
            return {"metric_type": "name_ranking", "status": "unscorable", "reason": "empty_gold"}
        cutoffs = (metric_options or {}).get("cutoffs", [1, 3, 5, 10, 50])
        if (not isinstance(cutoffs, list) or not cutoffs or
                any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in cutoffs)):
            return {"metric_type": "name_ranking", "status": "unscorable", "reason": "invalid_cutoffs"}
        try:
            metrics = {"metric_type": "name_ranking",
                       "gold_count": len({normalize_name(value) for value in expected_values}),
                       **name_ranking_metrics(ranked_values, expected_values, ks=cutoffs)}
            result_source = result.get("source_ref")
            coverage = candidate_corpus_coverage_metrics(
                labels(candidates), expected_values,
                result_source.get("total_rows") if isinstance(result_source, dict) else None)
            if coverage:
                metrics.update(coverage)
            return metrics
        except (ValueError, TypeError) as exc:
            return {"metric_type": "name_ranking", "status": "unscorable", "reason": str(exc)}
    if isinstance(candidates, list) and metric in {"auto", "retrieval"}:
        expected = {norm(value) for value in labels(gold) if norm(value)}
        ranked = [norm(value) for value in labels(candidates)]
        if not expected:
            return {"metric_type": "retrieval", "status": "unscorable", "reason": "empty_gold"}
        first_rank = next((i for i, value in enumerate(ranked, 1) if value in expected), None)
        found = {value for value in ranked if value in expected}
        denominator = len(expected)
        options = metric_options or {}
        ks = options.get("cutoffs", [1, 5, 10])
        if (not isinstance(ks, list) or not ks or
                any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in ks)):
            return {"metric_type": "retrieval", "status": "unscorable", "reason": "invalid_cutoffs"}
        unique_ranked = set()
        gains = []
        for value in ranked:
            gains.append(int(value in expected and value not in unique_ranked))
            unique_ranked.add(value)
        metrics = {
            "metric_type": "retrieval",
            "gold_count": denominator,
            "matched_count": len(found),
            "mrr": 1.0 / first_rank if first_rank else 0.0,
        }
        for k in ks:
            hits = sum(gains[:k])
            precision = hits / k
            recall = hits / denominator
            dcg = sum(gain / __import__("math").log2(rank + 2) for rank, gain in enumerate(gains[:k]))
            ideal = sum(1 / __import__("math").log2(rank + 2) for rank in range(min(k, denominator)))
            metrics.update({f"precision@{k}": precision, f"recall@{k}": recall,
                            f"f1@{k}": 2 * precision * recall / (precision + recall) if hits else 0.0,
                            f"ndcg@{k}": dcg / ideal if ideal else 0.0,
                            f"hit@{k}": float(hits > 0),
                            f"exact_set@{k}": float(set(ranked[:k]) == expected),
                            f"reference_name_hit@{k}": float(any(name in " ".join(ranked[:k]) for name in expected))})
        matched = len(set(ranked) & expected)
        set_precision = matched / len(set(ranked)) if ranked else 0.0
        set_recall = matched / denominator
        metrics.update({"set_precision": set_precision, "set_recall": set_recall,
                        "set_f1": 2 * set_precision * set_recall / (set_precision + set_recall)
                        if matched else 0.0,
                        "set_exact_match": float(set(ranked) == expected)})
        result_source = result.get("source_ref")
        coverage = candidate_corpus_coverage_metrics(
            labels(candidates), expected,
            result_source.get("total_rows") if isinstance(result_source, dict) else None)
        if coverage:
            metrics.update(coverage)
        return metrics
    answer = result.get("answer")
    actual = norm(answer) if answer is not None else ""
    expected = {norm(value) for value in labels(gold) if norm(value)}
    if metric in {"retrieval", "name_ranking"}:
        return {"metric_type": metric, "status": "unscorable", "reason": "algorithm_returned_no_candidates"}
    return {"metric_type": "answer", "exact_match": float(bool(actual and actual in expected)),
            "token_f1": token_f1(gold, answer), "gold_count": len(expected)}


def main() -> int:
    from scoring.scoring_api_client import score_request_v2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", help="Registered algorithm name, e.g. BM25")
    parser.add_argument("dataset", help="Registered question dataset ID, e.g. mapqa_il")
    parser.add_argument("--questions-url", required=True, help="Base URL of the dataset/question API")
    parser.add_argument("--algorithm-url", required=True, help="Base URL of the selected algorithm API")
    parser.add_argument("--scorer-url", required=True, help="Base URL of the unified scoring API")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=10)
    parser.add_argument("--top-k", type=int, help="Pass top_k only when this adapter supports it")
    parser.add_argument("--other", default="{}", help="Algorithm-specific options as a JSON object")
    parser.add_argument("--metric", choices=("auto", "retrieval", "name_ranking", "answer", "relation_f1",
                                              "geoqa2_exact", "geoquestions_bm25_documents",
                                              "geoquestions_agentic_answer",
                                              "geoquestions_spatialrag_documents", "mapqa_bm25_official",
                                              "mapqa_query_hit_ranking", "geoqa2_name_retrieval",
                                              "spatialrag_mapqa_upstream",
                                              "spatialrag_mapqa_upstream_answer",
                                              "random_expected_mapqa", "mapqa_agentic_answer_rank",
                                              "mapqa_osm_answer", "mapqa_osm_query_gate",
                                              "tourismqa_ranked_answer", "tourismqa_candidate_pool_hit",
                                              "mapqa_spatialrag_table3",
                                              "mapqa_spatialrag_retrieval",
                                              "tourismqa_spatialrag_fixed_retrieval",
                                              "llm_judge_acceptance"),
                        default="auto")
    parser.add_argument("--criteria", default=None,
                        help="Optional JSON array of criteria for each question; e.g. '[\"answer\",\"retrieval\"]'.")
    parser.add_argument("--failure-policy", choices=("scored_only", "all_attempted_zero"),
                        default="scored_only", help="Aggregation denominator for unscorable calls; preserves both counts.")
    parser.add_argument("--aggregation", choices=("macro", "micro"), default="macro",
                        help="Micro is supported for recall metrics with gold_count sufficient statistics.")
    parser.add_argument("--metric-options", default="{}", help="Metric-family options as a JSON object, e.g. '{\"cutoffs\":[1,3,5,10,50]}'.")
    parser.add_argument("--gold-field", help="Override the configured gold field for a method-specific metric")
    parser.add_argument("--region", help="Explicit geographic scope for algorithms that support region")
    parser.add_argument("--stratify-by", choices=("none", "mapqa_ame_deterministic",
                                                   "mapqa_ame_longcat", "geoquestions1089_longcat"),
                        default="none", help="Use a trusted post-inference per-question annotation for grouped metrics")
    parser.add_argument("--output", required=True, help="New JSONL path for per-question results")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.count < 1 or args.offset < 0 or args.page_size < 1 or (args.top_k is not None and args.top_k < 1):
        parser.error("count and page-size must be positive; offset must be nonnegative; top-k must be positive")
    try:
        algorithm_options = json.loads(args.other)
    except json.JSONDecodeError as exc:
        parser.error(f"--other must be a JSON object: {exc}")
    if not isinstance(algorithm_options, dict):
        parser.error("--other must be a JSON object")
    try:
        metric_options = json.loads(args.metric_options)
    except json.JSONDecodeError as exc:
        parser.error(f"--metric-options must be a JSON object: {exc}")
    if not isinstance(metric_options, dict):
        parser.error("--metric-options must be a JSON object")
    selected_criteria = None
    if args.criteria is not None:
        try:
            selected_criteria = json.loads(args.criteria)
        except json.JSONDecodeError as exc:
            parser.error(f"--criteria must be a JSON array: {exc}")
        if (not isinstance(selected_criteria, list) or not selected_criteria
                or any(not isinstance(item, (str, dict)) for item in selected_criteria)):
            parser.error("--criteria must be a nonempty JSON array of names or criterion objects")

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cursor, completed, failed_calls, aggregate_rows, runtime_observations, question_source_ref = args.offset, 0, 0, [], [], None
    score_annotation_sources = None
    gold_field = args.gold_field
    if (gold_field is None and args.algorithm == "GeoQA2"
            and args.dataset == "geoquestions1089" and args.metric in {"auto", "relation_f1"}):
        gold_field = "Query"
    question_url = args.questions_url.rstrip("/") + "/questions"
    algorithm_url = args.algorithm_url.rstrip("/") + "/run"
    scorer_url = args.scorer_url.rstrip("/") + "/score"
    try:
        with output_path.open("w", encoding="utf-8") as stream:
            while completed < args.count:
                limit = min(args.page_size, args.count - completed)
                page_status, page = http_json(question_url,
                                              {"dataset": args.dataset, "offset": cursor, "limit": limit,
                                               "gold_field": gold_field},
                                              args.timeout)
                if page_status != 200 or page.get("status") != "ok" or page.get("dataset") != args.dataset:
                    raise RuntimeError(f"Question API returned an invalid page: {page}")
                result_page = page.get("result") or {}
                questions = result_page.get("questions")
                other = page.get("other") or {}
                if not isinstance(questions, list) or other.get("offset") != cursor:
                    raise RuntimeError("Question API page does not match the requested offset.")
                ref = result_page.get("source_ref")
                if not isinstance(ref, dict) or ref.get("dataset") != args.dataset:
                    raise RuntimeError("Question API returned a missing or mismatched source_ref.")
                if question_source_ref is None:
                    question_source_ref = ref
                elif question_source_ref != ref:
                    raise RuntimeError("Question source changed while paging through the run.")
                if not questions:
                    break

                for item in questions:
                    if item.get("dataset") != args.dataset or not item.get("question_id") or not item.get("question"):
                        raise RuntimeError("Question API returned a malformed question record.")
                    # The algorithm gets only the question contract. Gold labels, qid, and hidden metadata stay here.
                    payload = {"question": item["question"], "dataset": args.dataset}
                    if args.top_k is not None:
                        payload["top_k"] = args.top_k
                    region = args.region or item.get("region")
                    if region:
                        payload["region"] = region
                    if algorithm_options:
                        payload["other"] = algorithm_options
                    try:
                        algorithm_started = time.perf_counter()
                        algorithm_status, algorithm_response = http_json(algorithm_url, payload, args.timeout)
                        algorithm_latency = time.perf_counter() - algorithm_started
                        call_error = None
                    except RuntimeError as exc:
                        algorithm_latency = None
                        call_error = str(exc)
                        algorithm_status = 0
                        algorithm_response = {"algorithm": args.algorithm, "status": "error",
                                              "result": None, "error": {"code": 0, "detail": call_error},
                                              "other": {}}

                    # The dataset API owns all file access; the algorithm only
                    # received the question projection above.
                    gold = item.get("gold")
                    gold_record = item.get("gold_record")
                    if not isinstance(gold_record, dict):
                        gold_record = item
                    annotation_refs = gold_record.get("score_annotation_sources", {})
                    if score_annotation_sources is None:
                        score_annotation_sources = annotation_refs
                    elif score_annotation_sources != annotation_refs:
                        raise RuntimeError("Scoring annotation sources changed during the run.")
                    annotation_strata = {}
                    if args.stratify_by != "none":
                        try:
                            annotation_strata = annotation_stratifiers(
                                args.dataset, item["question"], gold_record, args.stratify_by)
                        except ValueError as exc:
                            raise RuntimeError(str(exc)) from exc
                    algorithm_result = algorithm_response.get("result") or {}
                    if not isinstance(algorithm_result, dict):
                        algorithm_result = {}
                    success = (algorithm_status == 200 and algorithm_response.get("algorithm") == args.algorithm
                               and algorithm_response.get("status") == "ok"
                               and isinstance(algorithm_result, dict))
                    metric = args.metric
                    question_ref = dict(question_source_ref)
                    if annotation_refs:
                        question_ref["scoring_annotations"] = annotation_refs
                    scoring_input = {
                        "algorithm": args.algorithm,
                        "dataset": args.dataset,
                        "question_id": item["question_id"],
                        "question": item["question"],
                        "gold": gold,
                        "gold_record": gold_record,
                        "algorithm_response": algorithm_response,
                        "algorithm_http_status": algorithm_status,
                        "source_ref": {"question_set": question_ref,
                                       "algorithm": algorithm_result.get("source_ref")},
                        "metric": metric, "metric_options": metric_options,
                    }
                    per_question_criteria = selected_criteria
                    if per_question_criteria is None:
                        from_record = gold_record.get("score_criteria")
                        if isinstance(from_record, list) and from_record:
                            per_question_criteria = from_record
                    if per_question_criteria is not None:
                        scoring_input["criteria"] = per_question_criteria
                    scorer_payload = score_request_v2(scoring_input)
                    scorer_status, scoring_response = http_json(scorer_url, scorer_payload, args.timeout)
                    if (scorer_status != 200 or scoring_response.get("status") not in {"scored", "partial", "unscorable"}
                            or scoring_response.get("question_id") != item["question_id"]):
                        raise RuntimeError(f"Scoring API returned an invalid response: HTTP {scorer_status}: {scoring_response}")
                    metrics = scoring_response.get("metrics") if scoring_response.get("status") in {"scored", "partial"} else None
                    if not success:
                        failed_calls += 1
                    row = {
                        "question_id": item["question_id"], "dataset": args.dataset,
                        "algorithm": args.algorithm, "question": item["question"],
                        "http_status": algorithm_status,
                        "algorithm_response": algorithm_response,
                        "source_ref": {"question_set": question_ref,
                                       "algorithm": algorithm_result.get("source_ref")},
                        "scoring_response": scoring_response,
                        "metrics": metrics,
                    }
                    if annotation_strata:
                        row["stratifiers"] = {**(item.get("metadata", {}) or {}), **annotation_strata}
                    if call_error:
                        row["call_error"] = call_error
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed += 1
                    aggregate_rows.append({"question_id": item["question_id"],
                                           "scoring_response": scoring_response,
                                           "stratifiers": {**(item.get("metadata", {}) or {}), **annotation_strata}})
                    runtime_observations.append(observed_runtime(algorithm_response, algorithm_latency, success))
                    print(json.dumps({"question_id": row["question_id"], "http_status": algorithm_status,
                                      "scoring_status": scoring_response["status"],
                                      "metrics": metrics, "scoring_reason": scoring_response.get("reason")},
                                     ensure_ascii=False), flush=True)
                    if completed >= args.count:
                        break

                next_offset = other.get("next_offset")
                if completed >= args.count or next_offset is None:
                    break
                if not isinstance(next_offset, int) or next_offset <= cursor:
                    raise RuntimeError("Question API returned a non-advancing next_offset.")
                cursor = next_offset
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    aggregate_status, aggregate_response = http_json(scorer_url.rsplit("/", 1)[0] + "/aggregate", {
        "contract_version": "2.0.0", "rows": aggregate_rows,
        "failure_policy": args.failure_policy,
        "aggregation": args.aggregation,
        "runtime_observations": runtime_observations}, args.timeout)
    if aggregate_status != 200:
        raise RuntimeError(f"Scoring aggregate API returned HTTP {aggregate_status}: {aggregate_response}")
    summary = {"algorithm": args.algorithm, "dataset": args.dataset, "offset": args.offset,
               "requested": args.count, "completed": completed, "scored": aggregate_response["scored"],
               "algorithm_errors": failed_calls,
               "scoring_annotation_sources": score_annotation_sources,
               "question_source_ref": question_source_ref,
               "scorer_aggregate": aggregate_response}
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "summary": summary}, ensure_ascii=False, indent=2))
    return 0 if completed == args.count and failed_calls == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
