#!/usr/bin/env python3
"""Versioned scoring API for post-inference benchmark evaluation."""
from __future__ import annotations

from typing import Any, Literal
from collections import defaultdict
import statistics
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "2.0.0"
SELECTABLE_CRITERIA = {
    "answer", "retrieval", "name_ranking", "relation_f1", "geoqa2_exact",
    "geoquestions_bm25_documents", "geoquestions_spatialrag_documents",
    "mapqa_bm25_official", "mapqa_bm25_ame", "random_expected_mapqa",
    "mapqa_agentic_answer_rank", "mapqa_osm_answer", "mapqa_osm_query_gate",
    "mapqa_sequential_acceptance", "tourismqa_ranked_answer",
    "tourismqa_candidate_pool_hit", "mapqa_spatialrag_table3",
    "mapqa_spatialrag_retrieval", "tourismqa_bm25_city_retrieval",
    "tourismqa_bm25_candidate_coverage", "geoagentic_name_retrieval",
    "tourismqa_geobench_spatialrag", "mapqa_query_hit_ranking",
    "geoqa2_name_retrieval", "spatialrag_mapqa_upstream",
    "spatialrag_mapqa_upstream_answer", "tourismqa_spatialrag_fixed_retrieval",
    "geoqa2_external_micro_f1", "geoquestions_agentic_answer",
    "tourismqa_neighbor_transfer", "tourismqa_segmented_neighbor_transfer",
    "llm_judge_acceptance", "singapore_nearest_feature", "mapqa_selected_entity",
}
app = FastAPI(title="QTroute unified benchmark scoring API", version=API_VERSION)
NON_AGGREGATE_NUMERIC_FIELDS = {
    "first_gold_rank", "rank", "candidate_source_rows", "returned_candidates",
    "gold_distance_m", "candidate_count", "gold_row_count", "micro_recall@10",
    "matched@10", "positive_rank", "retrieved_count", "positive_count",
    "candidate_gold_coverage", "list_covered", "output_count", "cutoff",
    "unique_ranked_count", "candidate_gold_covered_queries", "candidate_gold_query_count",
}
SCORING_AUXILIARY_FIELDS = {
    "first_gold_rank", "rank", "candidate_source_rows", "returned_candidates",
    "gold_distance_m", "candidate_count", "gold_row_count", "matched@10",
    "positive_rank", "retrieved_count", "positive_count", "output_count",
    "cutoff", "unique_ranked_count", "candidate_gold_covered_queries",
    "candidate_gold_query_count",
}
EXPECTED_NUMERIC_FIELDS_BY_PROFILE = {
    "geoquestions_agentic_answer": (
        "exact_answer_match", "reference_answer_text_hit",
        "has_generated_sparql", "has_executed_sparql",
    ),
    "tourismqa_ranked_answer": (
        "recall@1", "recall@5", "recall@10", "recall@50",
        "hit@1", "hit@5", "hit@10", "hit@50", "mrr", "ndcg@10",
        "exact_set@10", "exact_set@50", "precision@10", "reference_name_text_hit",
        "exact_set_returned_top10", "text_hit_serialized_top10", "generated_hit_at_50",
        "answer_list_covered",
    ),
    "tourismqa_candidate_pool_hit": ("candidate_hit",),
    "mapqa_osm_query_gate": ("gate_pass",),
    "tourismqa_bm25_candidate_coverage": ("question_candidate_gold_coverage",),
    "tourismqa_neighbor_transfer": tuple(
        field for limit in (1, 3, 5, 10, 20, 50, 100)
        for field in (f"limit_{limit}_hit@10", f"limit_{limit}_recall@10", f"limit_{limit}_mrr")
    ) + tuple(f"candidate_union_coverage@{limit}" for limit in (10, 20, 50, 100)),
    "tourismqa_segmented_neighbor_transfer": tuple(
        field for cutoff in (1, 5, 10)
        for field in (f"hit@{cutoff}", f"recall@{cutoff}", f"mrr@{cutoff}")
    ) + tuple(f"candidate_union_coverage@{cutoff}" for cutoff in (10, 20, 50, 100)),
}


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0", "1.8.0", "1.9.0", "1.10.0", "1.11.0", "1.12.0", "1.13.0", "1.14.0", "1.15.0", "1.16.0", "1.17.0", "1.18.0", "1.19.0"] = "1.19.0"
    algorithm: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    gold: Any
    gold_record: dict[str, Any] = Field(default_factory=dict)
    algorithm_response: dict[str, Any]
    score_output_when_algorithm_failed: bool = False
    algorithm_http_status: int | None = Field(default=None, ge=100, le=599)
    source_ref: dict[str, Any]
    metric: Literal["auto", "retrieval", "name_ranking", "answer", "relation_f1", "geoqa2_exact",
                    "geoquestions_bm25_documents", "geoquestions_spatialrag_documents",
                    "mapqa_bm25_official", "mapqa_bm25_ame", "random_expected_mapqa",
                    "mapqa_agentic_answer_rank", "mapqa_osm_answer", "mapqa_osm_query_gate",
                    "mapqa_sequential_acceptance",
                    "tourismqa_ranked_answer", "tourismqa_candidate_pool_hit", "mapqa_spatialrag_table3",
                    "mapqa_spatialrag_retrieval", "tourismqa_bm25_city_retrieval",
                    "tourismqa_bm25_candidate_coverage", "geoagentic_name_retrieval",
                    "tourismqa_geobench_spatialrag", "mapqa_query_hit_ranking",
                    "geoqa2_name_retrieval", "spatialrag_mapqa_upstream",
                    "spatialrag_mapqa_upstream_answer", "tourismqa_spatialrag_fixed_retrieval",
                    "geoqa2_external_micro_f1",
                    "geoquestions_agentic_answer", "tourismqa_neighbor_transfer",
                    "tourismqa_segmented_neighbor_transfer",
                    "llm_judge_acceptance", "singapore_nearest_feature",
                    "mapqa_selected_entity"] = "auto"
    metric_options: dict[str, Any] = Field(default_factory=dict)


class ScoreReply(BaseModel):
    contract_version: str = "1.19.0"
    scorer: str = "qtroute-unified-scorer"
    scorer_version: str = API_VERSION
    status: Literal["scored", "unscorable"]
    algorithm: str
    dataset: str
    question_id: str
    metric_type: str | None = None
    metrics: dict[str, Any] | None = None
    annotations: dict[str, Any] | None = None
    denominator_metadata: dict[str, int] = Field(default_factory=dict)
    reason: str | None = None
    source_ref: dict[str, Any]


class AggregateRequest(BaseModel):
    """Aggregate actual per-question score replies without losing denominators."""
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0", "1.8.0", "1.9.0", "1.10.0", "1.11.0", "1.12.0", "1.13.0", "1.14.0", "1.15.0", "1.16.0", "1.17.0", "1.18.0", "1.19.0"] = "1.19.0"
    algorithm: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    rows: list[dict[str, Any]]
    failure_policy: Literal["scored_only", "all_attempted_zero"] = "scored_only"
    aggregation: Literal["macro", "micro"] = "macro"
    source_ref: dict[str, Any] = Field(default_factory=dict)
    runtime_observations: list[dict[str, Any]] = Field(default_factory=list)


class AggregateReply(BaseModel):
    contract_version: str = "1.19.0"
    scorer: str = "qtroute-unified-scorer"
    scorer_version: str = API_VERSION
    algorithm: str
    dataset: str
    attempted: int
    scored: int
    unscorable: int
    zeroed_metric_rows: int
    failure_policy: str
    aggregation: str
    metrics: dict[str, float]
    metric_denominators: dict[str, int]
    runtime_metrics: dict[str, float | int]
    stratified_metrics: list[dict[str, Any]]
    source_ref: dict[str, Any]


class CriterionSelection(BaseModel):
    """One scoring profile and the exact metric fields requested from it."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
    metrics: list[str] | None = None


class QuestionScoreRequest(BaseModel):
    """Scoring-only contract: no algorithm or dataset identity is accepted."""
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["2.0.0"] = "2.0.0"
    question_id: str = Field(min_length=1)
    question: str = ""
    gold: Any
    gold_record: dict[str, Any] = Field(default_factory=dict)
    prediction: dict[str, Any]
    prediction_context: dict[str, Any] = Field(default_factory=dict)
    criteria: list[str | CriterionSelection] = Field(min_length=1)
    execution_status: Literal["ok", "error"] = "ok"
    http_status: int | None = Field(default=None, ge=100, le=599)


class QuestionScoreReply(BaseModel):
    contract_version: str = "2.0.0"
    scorer: str = "qtroute-unified-scorer"
    scorer_version: str = API_VERSION
    status: Literal["scored", "partial", "unscorable"]
    question_id: str
    criteria_results: dict[str, dict[str, Any]]
    metrics: dict[str, Any] = Field(default_factory=dict)
    metric_denominators: dict[str, int] = Field(default_factory=dict)


class QuestionAggregateRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: str | None = None
    scorer: str | None = None
    scorer_version: str | None = None
    question_id: str | None = None
    scoring_response: dict[str, Any] | None = None
    status: Literal["scored", "partial", "unscorable"] | None = None
    criteria_results: dict[str, dict[str, Any]] | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    metric_denominators: dict[str, int] = Field(default_factory=dict)
    zero_metrics: list[str] = Field(default_factory=list)
    stratifiers: dict[str, Any] = Field(default_factory=dict)


class QuestionAggregateRequest(BaseModel):
    """Aggregate selected per-question criteria; unselected criteria have no denominator."""
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["2.0.0"] = "2.0.0"
    rows: list[QuestionAggregateRow]
    failure_policy: Literal["scored_only", "all_attempted_zero"] = "scored_only"
    aggregation: Literal["macro", "micro"] = "macro"
    runtime_observations: list[dict[str, Any]] = Field(default_factory=list)


class QuestionAggregateReply(BaseModel):
    contract_version: str = "2.0.0"
    scorer: str = "qtroute-unified-scorer"
    scorer_version: str = API_VERSION
    attempted: int
    scored: int
    partially_scored: int
    unscorable: int
    failure_policy: str
    aggregation: str
    metrics: dict[str, float]
    metric_denominators: dict[str, int]
    runtime_metrics: dict[str, float | int]
    zeroed_metric_rows: int = 0
    stratified_metrics: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health():
    return {"service": "qtroute-unified-scorer", "version": API_VERSION,
            "scoring_contract": "2.0.0", "criterion_selection": "per-question", "status": "ok",
            "metric_families": ["answer", "retrieval", "name_ranking", "geoquestions_bm25_documents",
                                "geoquestions_spatialrag_documents", "mapqa_bm25_official",
                                "mapqa_bm25_ame",
                                "random_expected_mapqa", "mapqa_agentic_answer_rank",
                                "mapqa_osm_answer", "mapqa_osm_query_gate", "mapqa_sequential_acceptance",
                                "tourismqa_ranked_answer",
                                "mapqa_spatialrag_table3",
                                "mapqa_spatialrag_retrieval", "tourismqa_bm25_city_retrieval",
                                "tourismqa_bm25_candidate_coverage", "geoagentic_name_retrieval",
                                "tourismqa_candidate_pool_hit",
                                "tourismqa_geobench_spatialrag",
                                "mapqa_query_hit_ranking",
                                "geoqa2_name_retrieval",
                                "spatialrag_mapqa_upstream",
                                "spatialrag_mapqa_upstream_answer",
                                "geoqa2_external_micro_f1",
                                "geoquestions_agentic_answer", "tourismqa_neighbor_transfer",
                                "tourismqa_segmented_neighbor_transfer",
                                "tourismqa_spatialrag_fixed_retrieval",
                                "llm_judge_acceptance",
                                "singapore_nearest_feature", "geoqa2_relation_f1", "geoqa2_exact",
                                "execution_and_latency_aggregate"],
            "operations": ["/score", "/aggregate"]}


def denominator_metadata_for(request: ScoreRequest) -> dict[str, int]:
    """Expose only gold denominators that can be derived from this request."""
    if request.metric in {"retrieval", "name_ranking"}:
        from scoring.evaluate_questions import labels
        from scoring.metric_core import normalize_name
        values = {normalize_name(value) for value in labels(request.gold) if normalize_name(value)}
        return {"gold_count": len(values)} if values else {}
    if request.metric == "tourismqa_ranked_answer":
        from scoring.metric_core import tourismqa_ranked_answer_metrics

        try:
            metrics = tourismqa_ranked_answer_metrics(
                {"city": request.gold_record.get("city")}, request.gold, request.gold_record)
            return {"gold_count": int(metrics["gold_count"])}
        except (KeyError, TypeError, ValueError):
            return {}
    if request.metric == "tourismqa_candidate_pool_hit":
        from scoring.metric_core import tourismqa_candidate_pool_hit_metrics
        try:
            count = tourismqa_candidate_pool_hit_metrics(
                [], request.gold, request.gold_record.get("city"))["gold_count"]
            return {"gold_count": int(count)}
        except (KeyError, TypeError, ValueError):
            return {}
    if request.metric == "geoagentic_name_retrieval":
        from scoring.metric_core import geoagentic_name_retrieval_metrics

        try:
            count = geoagentic_name_retrieval_metrics([], request.gold)["gold_count"]
            return {"gold_count": int(count)}
        except (TypeError, ValueError):
            return {}
    if request.metric == "geoqa2_name_retrieval":
        from scoring.metric_core import geoqa2_name_retrieval_metrics

        try:
            count = geoqa2_name_retrieval_metrics([], request.gold)["gold_count"]
            return {"gold_count": int(count)}
        except (TypeError, ValueError):
            return {}
    if request.metric == "tourismqa_geobench_spatialrag":
        from scoring.metric_core import tourismqa_geobench_spatialrag_metrics

        try:
            metrics = tourismqa_geobench_spatialrag_metrics(
                [], request.gold, request.gold_record.get("city"))
            return {"gold_count": int(metrics["gold_count"])}
        except (TypeError, ValueError):
            return {}
    if request.metric == "spatialrag_mapqa_upstream":
        from scoring.metric_core import spatialrag_mapqa_upstream_metrics
        try:
            return {"gold_count": int(spatialrag_mapqa_upstream_metrics(
                [], request.gold, request.metric_options.get("cutoff", 10))["gold_count"])}
        except (TypeError, ValueError):
            return {}
    return {}


def score(request: ScoreRequest):
    response = request.algorithm_response
    annotations = request.gold_record.get("score_annotations")
    if not isinstance(annotations, dict):
        annotations = None
    if response.get("algorithm") != request.algorithm:
        raise HTTPException(422, "algorithm_response.algorithm does not match the score request.")
    if request.source_ref.get("question_set", {}).get("dataset") != request.dataset:
        raise HTTPException(422, "source_ref.question_set.dataset does not match the score request.")
    result = response.get("result")
    usable_observed_output = (isinstance(result, dict)
                              and (isinstance(result.get("candidates"), list)
                                   or result.get("answer") is not None))
    failed_response = response.get("status") != "ok" or response.get("error") is not None
    gate_has_observed_status = (request.metric == "mapqa_osm_query_gate"
                                and request.algorithm_http_status is not None)
    if failed_response and not (request.score_output_when_algorithm_failed and usable_observed_output
                                or gate_has_observed_status):
        return ScoreReply(status="unscorable", algorithm=request.algorithm, dataset=request.dataset,
                          question_id=request.question_id,
                          metric_type=request.metric if request.metric != "auto" else None,
                          reason="algorithm_call_not_successful",
                          source_ref=request.source_ref, annotations=annotations,
                          denominator_metadata=denominator_metadata_for(request))

    if not isinstance(result, dict) and gate_has_observed_status:
        # The operational gate scores observed HTTP failures as gate failures;
        # unlike answer/retrieval metrics it does not require a successful result.
        result = {}
    if not isinstance(result, dict):
        return ScoreReply(status="unscorable", algorithm=request.algorithm, dataset=request.dataset,
                          question_id=request.question_id, reason="algorithm_result_missing",
                          source_ref=request.source_ref, annotations=annotations,
                          denominator_metadata=denominator_metadata_for(request))

    metric = request.metric
    gold = request.gold
    gold_record = request.gold_record
    if metric == "auto" and request.algorithm == "GeoQA2" and request.dataset == "geoquestions1089":
        # The evaluator sends the released reference SPARQL in `gold` only after
        # the relation detector responds; relation operators are the gold labels.
        metric = "relation_f1"
    if (metric == "auto" and result.get("answer") is None
            and not isinstance(result.get("candidates"), list)):
        return ScoreReply(status="unscorable", algorithm=request.algorithm, dataset=request.dataset,
                          question_id=request.question_id,
                          reason="algorithm_output_has_no_answer_or_ranked_candidates_for_this_gold",
                          source_ref=request.source_ref,
                          denominator_metadata=denominator_metadata_for(request))

    from scoring.evaluate_questions import score as score_question

    extra = dict(response.get("other")) if isinstance(response.get("other"), dict) else {}
    extra["question"] = request.question
    if request.algorithm_http_status is not None:
        extra["http_status"] = request.algorithm_http_status
    metrics = score_question(gold, result, metric=metric, extra=extra,
                             dataset=request.dataset, gold_record=gold_record,
                             metric_options=request.metric_options)
    if metrics.get("status") == "unscorable":
        return ScoreReply(status="unscorable", algorithm=request.algorithm, dataset=request.dataset,
                          question_id=request.question_id, metric_type=metrics.get("metric_type"),
                          reason=str(metrics.get("reason", "metric_not_applicable")),
                          source_ref=request.source_ref, annotations=annotations,
                          denominator_metadata=denominator_metadata_for(request))
    return ScoreReply(status="scored", algorithm=request.algorithm, dataset=request.dataset,
                      question_id=request.question_id, metric_type=metrics.get("metric_type"),
                      metrics=metrics, source_ref=request.source_ref, annotations=annotations)


@app.post("/score", response_model=QuestionScoreReply)
@app.post("/v2/score", response_model=QuestionScoreReply)
def score_question_v2(request: QuestionScoreRequest):
    """Score only the explicitly selected criteria for one question.

    The v2 wire contract intentionally has no algorithm or dataset fields. The
    selected criterion chooses the scorer; prediction and gold carry the data
    needed by that scorer.
    """
    selections = [CriterionSelection(name=value) if isinstance(value, str) else value
                  for value in request.criteria]
    names = [criterion.name for criterion in selections]
    if len(names) != len(set(names)):
        raise HTTPException(422, "criteria must not contain duplicate names.")
    unknown = sorted(set(names) - SELECTABLE_CRITERIA)
    if unknown:
        raise HTTPException(422, f"Unsupported scoring criteria: {unknown}")
    for selection in selections:
        if (selection.metrics is not None
                and (not selection.metrics or len(selection.metrics) != len(set(selection.metrics)))):
            raise HTTPException(422, f"criteria[{selection.name}].metrics must be a nonempty unique list.")

    criterion_results: dict[str, dict[str, Any]] = {}
    flat_metrics: dict[str, Any] = {}
    denominators: dict[str, int] = {}
    successful = 0
    metric_types: list[str] = []
    for selection in selections:
        internal_dataset = "singapore" if selection.name == "singapore_nearest_feature" else "criteria-api"
        internal_response = {
            "algorithm": "_scoring_contract_v2",
            "status": request.execution_status,
            "error": None if request.execution_status == "ok" else {"detail": "algorithm execution failed"},
            "result": request.prediction,
            "other": request.prediction_context,
        }
        legacy_request = ScoreRequest(
            contract_version="1.19.0", algorithm="_scoring_contract_v2", dataset=internal_dataset,
            question_id=request.question_id, question=request.question, gold=request.gold,
            gold_record=request.gold_record, algorithm_response=internal_response,
            score_output_when_algorithm_failed=False, algorithm_http_status=request.http_status,
            source_ref={"question_set": {"dataset": internal_dataset,
                                          "question_id": request.question_id}},
            metric=selection.name, metric_options=selection.options,
        )
        result = score(legacy_request)
        entry: dict[str, Any] = {"status": result.status}
        entry["options"] = selection.options
        entry["selected_metrics"] = selection.metrics
        if result.metric_type:
            entry["metric_type"] = result.metric_type
            metric_types.append(result.metric_type)
        if result.metrics is not None:
            all_values = {key: value for key, value in result.metrics.items()
                          if key not in {"metric_type", "status"}}
            metric_values = {
                key: value for key, value in all_values.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                and not key.endswith("_count") and key not in SCORING_AUXILIARY_FIELDS
            }
            if selection.metrics is not None:
                valid = set(metric_values)
                unknown_fields = sorted(set(selection.metrics) - valid)
                if unknown_fields:
                    raise HTTPException(422, f"Selected metric fields are not produced by {selection.name}: {unknown_fields}")
                entry["metrics"] = {key: metric_values[key] for key in selection.metrics}
            else:
                entry["metrics"] = metric_values
            aggregation_fields = {key: value for key, value in all_values.items()
                                  if key.endswith("_count") or key in NON_AGGREGATE_NUMERIC_FIELDS
                                  if isinstance(value, (int, float)) and not isinstance(value, bool)}
            if aggregation_fields:
                entry["aggregation_metadata"] = aggregation_fields
        if result.reason:
            entry["reason"] = result.reason
        if result.denominator_metadata:
            entry["denominator_metadata"] = result.denominator_metadata
        criterion_results[selection.name] = entry
        if result.status == "scored" and isinstance(result.metrics, dict):
            successful += 1

    if successful == len(selections):
        status = "scored"
    elif successful:
        status = "partial"
    else:
        status = "unscorable"
    # Preserve the familiar single-profile metrics object for existing report
    # consumers while exposing the per-criterion result in every response.
    if len(selections) == 1:
        only = criterion_results[names[0]]
        flat_metrics = dict(only.get("metrics") or {})
        denominators = {key: 1 for key in flat_metrics
                        if isinstance(flat_metrics[key], (int, float)) and not isinstance(flat_metrics[key], bool)}
    else:
        flat_metrics = {
            f"{criterion_name}.{key}": value
            for criterion_name, entry in criterion_results.items()
            if entry.get("status") == "scored" and isinstance(entry.get("metrics"), dict)
            for key, value in entry["metrics"].items()
        }
        denominators = {key: 1 for key, value in flat_metrics.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)}
    return QuestionScoreReply(
        status=status, question_id=request.question_id, criteria_results=criterion_results,
        metrics=flat_metrics, metric_denominators=denominators,
    )


def aggregate(request: AggregateRequest):
    """Aggregate per-question score responses with explicit failure denominator."""
    numeric: dict[str, list[float]] = defaultdict(list)
    scored_metric_rows: list[dict[str, Any]] = []
    strata: dict[str, dict[str, Any]] = {}
    scored = unscorable = 0
    zeroed_metric_rows = 0
    unscorable_gold_counts: list[int | None] = []
    for row in request.rows:
        if row.get("algorithm") != request.algorithm or row.get("dataset") != request.dataset:
            raise HTTPException(422, "Every row must match the requested algorithm and dataset.")
        scoring = row.get("scoring_response", row)
        if not isinstance(scoring, dict):
            raise HTTPException(422, "Each row must contain a scoring_response object.")
        if scoring.get("algorithm") != request.algorithm or scoring.get("dataset") != request.dataset:
            raise HTTPException(422, "Each scoring response must match the requested algorithm and dataset.")
        zero_metrics = row.get("zero_metrics", [])
        if (not isinstance(zero_metrics, list)
                or any(not isinstance(name, str) or not name for name in zero_metrics)
                or len(zero_metrics) != len(set(zero_metrics))):
            raise HTTPException(422, "zero_metrics must be a unique list of metric names.")
        if zero_metrics and request.failure_policy != "all_attempted_zero":
            raise HTTPException(422, "zero_metrics is only valid with all_attempted_zero.")
        if scoring.get("status") == "scored" and isinstance(scoring.get("metrics"), dict):
            original_metrics = scoring["metrics"]
            unknown_zero_metrics = set(zero_metrics) - {
                name for name, value in original_metrics.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)}
            if unknown_zero_metrics:
                raise HTTPException(422, f"zero_metrics references missing numeric fields: {sorted(unknown_zero_metrics)}")
            scoring_metrics = dict(original_metrics)
            for name in zero_metrics:
                scoring_metrics[name] = 0.0
            if zero_metrics:
                zeroed_metric_rows += 1
            scored += 1
            scored_metric_rows.append(scoring_metrics)
            for key, value in scoring_metrics.items():
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and not key.endswith("_count") and key not in {"gold_count", "predicted_count", "matched_count",
                                                                         "retrieved_gold_values@10", "gold_retrieved@10"}
                        and key not in NON_AGGREGATE_NUMERIC_FIELDS):
                    numeric[key].append(float(value))
        elif scoring.get("status") == "unscorable":
            if zero_metrics:
                raise HTTPException(422, "zero_metrics can only refer to metrics from a scored response.")
            unscorable += 1
            metadata = scoring.get("denominator_metadata")
            count = metadata.get("gold_count") if isinstance(metadata, dict) else None
            unscorable_gold_counts.append(count if isinstance(count, int) and not isinstance(count, bool)
                                          and count >= 0 else None)
        else:
            raise HTTPException(422, "Rows must carry scored or unscorable scorer responses.")
        values = row.get("stratifiers", {})
        if values:
            if not isinstance(values, dict):
                raise HTTPException(422, "stratifiers must be an object.")
            key = json.dumps(values, ensure_ascii=False, sort_keys=True)
            group = strata.setdefault(key, {"values": values, "attempted": 0, "scored": 0,
                                            "unscorable": 0, "metrics": defaultdict(list),
                                            "metric_types": set(), "coverage_rows": []})
            group["attempted"] += 1
            if scoring.get("status") == "scored" and isinstance(scoring.get("metrics"), dict):
                original_metrics = scoring["metrics"]
                scoring_metrics = dict(original_metrics)
                for name in row.get("zero_metrics", []):
                    scoring_metrics[name] = 0.0
                group["scored"] += 1
                group["metric_types"].add(str(scoring["metrics"].get("metric_type")))
                group["coverage_rows"].append(scoring_metrics)
                for name, value in scoring_metrics.items():
                    if (isinstance(value, (int, float)) and not isinstance(value, bool)
                            and not name.endswith("_count") and name not in {"gold_count", "predicted_count", "matched_count",
                                                                               "retrieved_gold_values@10", "gold_retrieved@10"}
                        and name not in NON_AGGREGATE_NUMERIC_FIELDS):
                        group["metrics"][name].append(float(value))
            else:
                group["unscorable"] += 1
                metric_type = scoring.get("metric_type")
                if isinstance(metric_type, str):
                    group["metric_types"].add(metric_type)
    metric_types: set[str] = set()
    for row_model in request.rows:
        row = row_model.model_dump(exclude_none=True)
        scoring = row.get("scoring_response", row)
        if not isinstance(scoring, dict):
            continue
        metrics = scoring.get("metrics")
        metric_type = scoring.get("metric_type")
        if not isinstance(metric_type, str) and isinstance(metrics, dict):
            metric_type = metrics.get("metric_type")
        if isinstance(metric_type, str) and metric_type != "auto":
            metric_types.add(metric_type)
    if len(metric_types) > 1:
        raise HTTPException(422, "A single aggregate cannot mix metric_type values.")
    if request.failure_policy == "all_attempted_zero":
        for metric_type in metric_types:
            for field in EXPECTED_NUMERIC_FIELDS_BY_PROFILE.get(metric_type, ()):
                numeric.setdefault(field, [0.0] * scored)
        for key in list(numeric):
            numeric[key].extend([0.0] * unscorable)
    if request.aggregation == "micro":
        if metric_types & {"mapqa_bm25_official", "mapqa_query_hit_ranking"}:
            raise HTTPException(422, "The legacy BM25 MapQA query-hit recall is not a label-level recall and has no micro aggregation.")
        if request.failure_policy == "all_attempted_zero" and unscorable and (
                len(unscorable_gold_counts) != unscorable or any(value is None for value in unscorable_gold_counts)):
            raise HTTPException(422, "all_attempted_zero micro recall needs verified gold_count metadata for every unscorable row.")
        rows_with_gold = [row for row in scored_metric_rows if isinstance(row.get("gold_count"), (int, float))]
        failed_gold_total = (sum(int(value) for value in unscorable_gold_counts)
                             if request.failure_policy == "all_attempted_zero" else 0)
        total_gold = sum(float(row["gold_count"]) for row in rows_with_gold) + failed_gold_total
        micro = {}
        recall_fields = {key for row in scored_metric_rows for key in row
                         if key.startswith("recall@") or key == "recall"}
        for metric_type in metric_types:
            recall_fields.update(key for key in EXPECTED_NUMERIC_FIELDS_BY_PROFILE.get(metric_type, ())
                                 if key.startswith("recall@"))
        for key in sorted(recall_fields):
            usable = [row for row in rows_with_gold if isinstance(row.get(key), (int, float))]
            denom = sum(float(row["gold_count"]) for row in usable) + failed_gold_total
            if denom:
                micro[key.replace("recall", "micro_recall", 1)] = sum(float(row[key]) * float(row["gold_count"])
                                                              for row in usable) / denom
        if not micro:
            raise HTTPException(422, "micro aggregation is defined only for recall metrics with per-question gold_count.")
        values = micro
        denominators = {key: int(total_gold) for key in micro}
    else:
        values = {key: sum(items) / len(items) for key, items in numeric.items() if items}
        denominators = {key: len(items) for key, items in numeric.items() if items}
        if metric_types & {"geoquestions_bm25_documents", "geoquestions_spatialrag_documents"}:
            if request.failure_policy == "scored_only" or not unscorable:
                relevant_rows = [row for row in scored_metric_rows
                                 if isinstance(row.get("gold_count"), (int, float))
                                 and isinstance(row.get("matched_count", row.get("retrieved_gold_values@10")),
                                                (int, float))]
                gold_total = sum(float(row["gold_count"]) for row in relevant_rows)
                found_total = sum(float(row.get("matched_count", row.get("retrieved_gold_values@10")))
                                  for row in relevant_rows)
                if gold_total:
                    values["micro_recall@10"] = found_total / gold_total
                    denominators["micro_recall@10"] = int(gold_total)
        if "geoquestions_bm25_documents" in metric_types and "precision@10" in values:
            values["mean_query_precision@10"] = values["precision@10"]
            denominators["mean_query_precision@10"] = denominators["precision@10"]
        if request.failure_policy == "scored_only" or not unscorable:
            coverage_rows = [row for row in scored_metric_rows
                             if isinstance(row.get("candidate_gold_covered_count"), (int, float))
                             and isinstance(row.get("candidate_gold_count"), (int, float))]
            covered_total = sum(float(row["candidate_gold_covered_count"]) for row in coverage_rows)
            corpus_gold_total = sum(float(row["candidate_gold_count"]) for row in coverage_rows)
            if corpus_gold_total:
                values["candidate_gold_coverage"] = covered_total / corpus_gold_total
                denominators["candidate_gold_coverage"] = int(corpus_gold_total)
                query_covered = sum(int(row.get("candidate_gold_covered_queries", 0))
                                    for row in coverage_rows)
                query_total = sum(int(row.get("candidate_gold_query_count", 0))
                                  for row in coverage_rows)
                if query_total:
                    values["question_candidate_gold_coverage"] = query_covered / query_total
                    denominators["question_candidate_gold_coverage"] = query_total
        if "mapqa_agentic_answer_rank" in metric_types:
            covered_lists = sum(int(row.get("list_covered", 0) == 1) for row in scored_metric_rows)
            list_denominator = len(request.rows) if request.failure_policy == "all_attempted_zero" else scored
            if list_denominator:
                values["list_coverage"] = covered_lists / list_denominator
                denominators["list_coverage"] = list_denominator
        if "mapqa_spatialrag_retrieval" in metric_types:
            if request.failure_policy == "scored_only" or not unscorable:
                positive_total = sum(float(row.get("positive_count", 0)) for row in scored_metric_rows)
                if positive_total:
                    values["micro_recall@10"] = sum(
                        float(row.get("matched@10", 0)) for row in scored_metric_rows) / positive_total
                    denominators["micro_recall@10"] = int(positive_total)
            if "recall@10" in values:
                values["mean_query_recall@10"] = values["recall@10"]
                denominators["mean_query_recall@10"] = denominators["recall@10"]
            if "precision@10" in values:
                values["mean_query_precision@10"] = values["precision@10"]
                denominators["mean_query_precision@10"] = denominators["precision@10"]
        if "mapqa_bm25_ame" in metric_types and (request.failure_policy == "scored_only" or not unscorable):
            gold_total = sum(float(row.get("gold_count", 0)) for row in scored_metric_rows)
            matched_total = sum(float(row.get("gold_retrieved@10", 0)) for row in scored_metric_rows)
            values["micro_recall@10"] = matched_total / max(gold_total, 1)
            denominators["micro_recall@10"] = int(gold_total)
        if "mapqa_bm25_ame" in metric_types:
            if "recall@10" in values:
                values["mean_query_recall@10"] = values["recall@10"]
                denominators["mean_query_recall@10"] = denominators["recall@10"]
            if "precision@10" in values:
                values["mean_query_precision@10"] = values["precision@10"]
                denominators["mean_query_precision@10"] = denominators["precision@10"]
        if "tourismqa_bm25_city_retrieval" in metric_types:
            if request.failure_policy == "scored_only" or not unscorable:
                gold_total = sum(float(row.get("gold_count", 0)) for row in scored_metric_rows)
                matched_total = sum(float(row.get("matched_count", 0)) for row in scored_metric_rows)
                values["micro_recall@10"] = matched_total / max(gold_total, 1)
                denominators["micro_recall@10"] = int(gold_total)
            if "recall@10" in values:
                values["mean_query_recall@10"] = values["recall@10"]
                denominators["mean_query_recall@10"] = denominators["recall@10"]
        if "tourismqa_spatialrag_fixed_retrieval" in metric_types:
            gold_total = sum(float(row.get("gold_count", 0)) for row in scored_metric_rows)
            if request.failure_policy == "scored_only" or not unscorable:
                matched_total = sum(float(row.get("matched_count", 0)) for row in scored_metric_rows)
                if gold_total:
                    values["micro_recall@10"] = matched_total / gold_total
                    denominators["micro_recall@10"] = int(gold_total)
            if "query_recall@10" in values:
                values["mean_query_recall@10"] = values["query_recall@10"]
                denominators["mean_query_recall@10"] = denominators["query_recall@10"]
        if "llm_judge_acceptance" in metric_types and "judge_acceptance" in values:
            values["judge_yes_rate"] = values["judge_acceptance"]
            denominators["judge_yes_rate"] = denominators["judge_acceptance"]
        if "geoagentic_name_retrieval" in metric_types:
            if request.failure_policy == "scored_only" or not unscorable or all(
                    value is not None for value in unscorable_gold_counts):
                gold_total = sum(float(row.get("gold_count", 0)) for row in scored_metric_rows)
                if request.failure_policy == "all_attempted_zero":
                    gold_total += sum(int(value) for value in unscorable_gold_counts if value is not None)
                retrieved_total = sum(float(row.get("retrieved_gold@10", 0)) for row in scored_metric_rows)
                if gold_total:
                    values["micro_recall@10"] = retrieved_total / gold_total
                    denominators["micro_recall@10"] = int(gold_total)
            if "recall@10" in values:
                values["mean_query_recall@10"] = values["recall@10"]
                denominators["mean_query_recall@10"] = denominators["recall@10"]
            if "precision@10" in values:
                values["mean_query_precision@10"] = values["precision@10"]
                denominators["mean_query_precision@10"] = denominators["precision@10"]
        if "geoqa2_name_retrieval" in metric_types:
            if request.failure_policy == "scored_only" or not unscorable or all(
                    value is not None for value in unscorable_gold_counts):
                gold_total = sum(float(row.get("gold_count", 0)) for row in scored_metric_rows)
                if request.failure_policy == "all_attempted_zero":
                    gold_total += sum(int(value) for value in unscorable_gold_counts if value is not None)
                retrieved_total = sum(float(row.get("retrieved_gold@10", 0)) for row in scored_metric_rows)
                if gold_total:
                    values["micro_recall@10"] = retrieved_total / gold_total
                    denominators["micro_recall@10"] = int(gold_total)
            if "recall@10" in values:
                values["mean_query_recall@10"] = values["recall@10"]
                denominators["mean_query_recall@10"] = denominators["recall@10"]
            if "precision@10" in values:
                values["mean_query_precision@10"] = values["precision@10"]
                denominators["mean_query_precision@10"] = denominators["precision@10"]
    stratified_metrics = []
    if request.aggregation == "macro":
        for group in strata.values():
            if len(group["metric_types"]) > 1:
                raise HTTPException(422, "A single stratum cannot mix metric_type values.")
            if request.failure_policy == "all_attempted_zero":
                for metric_type in group["metric_types"]:
                    for field in EXPECTED_NUMERIC_FIELDS_BY_PROFILE.get(metric_type, ()):
                        group["metrics"].setdefault(field, [0.0] * group["scored"])
                for items in group["metrics"].values():
                    items.extend([0.0] * group["unscorable"])
            group_values = {name: sum(items) / len(items) for name, items in group["metrics"].items() if items}
            group_denominators = {name: len(items) for name, items in group["metrics"].items() if items}
            if request.failure_policy == "scored_only" or not group["unscorable"]:
                coverage_rows = [row for row in group["coverage_rows"]
                                 if isinstance(row.get("candidate_gold_covered_count"), (int, float))
                                 and isinstance(row.get("candidate_gold_count"), (int, float))]
                covered = sum(float(row["candidate_gold_covered_count"]) for row in coverage_rows)
                total = sum(float(row["candidate_gold_count"]) for row in coverage_rows)
                if total:
                    group_values["candidate_gold_coverage"] = covered / total
                    group_denominators["candidate_gold_coverage"] = int(total)
            if "mapqa_agentic_answer_rank" in group["metric_types"]:
                covered_lists = sum(int(row.get("list_covered", 0) == 1)
                                    for row in group["coverage_rows"]
                                    if row.get("metric_type") == "mapqa_agentic_answer_rank")
                list_denominator = (group["attempted"] if request.failure_policy == "all_attempted_zero"
                                    else group["scored"])
                if list_denominator:
                    group_values["list_coverage"] = covered_lists / list_denominator
                    group_denominators["list_coverage"] = list_denominator
            if "mapqa_spatialrag_retrieval" in group["metric_types"]:
                if request.failure_policy == "scored_only" or not group["unscorable"]:
                    positive_total = sum(float(row.get("positive_count", 0))
                                         for row in group["coverage_rows"])
                    if positive_total:
                        group_values["micro_recall@10"] = sum(
                            float(row.get("matched@10", 0)) for row in group["coverage_rows"]
                        ) / positive_total
                        group_denominators["micro_recall@10"] = int(positive_total)
                if "recall@10" in group_values:
                    group_values["mean_query_recall@10"] = group_values["recall@10"]
                    group_denominators["mean_query_recall@10"] = group_denominators["recall@10"]
                if "precision@10" in group_values:
                    group_values["mean_query_precision@10"] = group_values["precision@10"]
                    group_denominators["mean_query_precision@10"] = group_denominators["precision@10"]
            if "mapqa_bm25_ame" in group["metric_types"] and (
                    request.failure_policy == "scored_only" or not group["unscorable"]):
                gold_total = sum(float(row.get("gold_count", 0)) for row in group["coverage_rows"])
                matched_total = sum(float(row.get("gold_retrieved@10", 0)) for row in group["coverage_rows"])
                group_values["micro_recall@10"] = matched_total / max(gold_total, 1)
                group_denominators["micro_recall@10"] = int(gold_total)
            if "mapqa_bm25_ame" in group["metric_types"]:
                if "recall@10" in group_values:
                    group_values["mean_query_recall@10"] = group_values["recall@10"]
                    group_denominators["mean_query_recall@10"] = group_denominators["recall@10"]
                if "precision@10" in group_values:
                    group_values["mean_query_precision@10"] = group_values["precision@10"]
                    group_denominators["mean_query_precision@10"] = group_denominators["precision@10"]
            if "tourismqa_bm25_city_retrieval" in group["metric_types"]:
                if request.failure_policy == "scored_only" or not group["unscorable"]:
                    gold_total = sum(float(row.get("gold_count", 0)) for row in group["coverage_rows"])
                    matched_total = sum(float(row.get("matched_count", 0)) for row in group["coverage_rows"])
                    group_values["micro_recall@10"] = matched_total / max(gold_total, 1)
                    group_denominators["micro_recall@10"] = int(gold_total)
                if "recall@10" in group_values:
                    group_values["mean_query_recall@10"] = group_values["recall@10"]
                    group_denominators["mean_query_recall@10"] = group_denominators["recall@10"]
            if "geoqa2_name_retrieval" in group["metric_types"]:
                if request.failure_policy == "scored_only" or not group["unscorable"]:
                    gold_total = sum(float(row.get("gold_count", 0)) for row in group["coverage_rows"])
                    if gold_total:
                        retrieved_total = sum(float(row.get("retrieved_gold@10", 0))
                                              for row in group["coverage_rows"])
                        group_values["micro_recall@10"] = retrieved_total / gold_total
                        group_denominators["micro_recall@10"] = int(gold_total)
                if "recall@10" in group_values:
                    group_values["mean_query_recall@10"] = group_values["recall@10"]
                    group_denominators["mean_query_recall@10"] = group_denominators["recall@10"]
                if "precision@10" in group_values:
                    group_values["mean_query_precision@10"] = group_values["precision@10"]
                    group_denominators["mean_query_precision@10"] = group_denominators["precision@10"]
            stratified_metrics.append({"values": group["values"], "attempted": group["attempted"],
                                      "scored": group["scored"], "unscorable": group["unscorable"],
                                      "metrics": group_values, "metric_denominators": group_denominators})
    durations = [float(item["latency_seconds"]) for item in request.runtime_observations
                 if isinstance(item.get("latency_seconds"), (int, float)) and item["latency_seconds"] >= 0]
    runtime_metrics: dict[str, float | int] = {
        "latency_observations": len(durations),
        "execution_successes": sum(bool(item.get("execution_success")) for item in request.runtime_observations),
        "execution_attempts": len(request.runtime_observations),
    }
    if durations:
        ordered = sorted(durations)
        runtime_metrics["total_latency_seconds"] = sum(durations)
        runtime_metrics.update({"mean_latency_seconds": statistics.mean(durations),
                                "median_latency_seconds": statistics.median(durations),
                                "p95_latency_seconds": ordered[min(len(ordered) - 1, int(.95 * len(ordered)))]})
    if request.runtime_observations:
        runtime_metrics["execution_completion_rate"] = runtime_metrics["execution_successes"] / len(request.runtime_observations)
    for field in ("input_tokens", "output_tokens", "total_tokens", "logical_llm_calls", "calls_with_token_usage", "tool_calls",
                  "node_executions", "invalid_predicted_names", "ranked_result_present"):
        observations = [item[field] for item in request.runtime_observations
                        if isinstance(item.get(field), (int, float)) and not isinstance(item.get(field), bool)
                        and item[field] >= 0]
        if observations:
            runtime_metrics[f"{field}_total"] = sum(observations)
            runtime_metrics[f"{field}_observations"] = len(observations)
    jev_action_counts: dict[str, int] = defaultdict(int)
    for observation in request.runtime_observations:
        actions = observation.get("jev_action_counts")
        if not isinstance(actions, dict):
            continue
        for action, count in actions.items():
            if (isinstance(action, str) and action
                    and isinstance(count, int) and not isinstance(count, bool) and count >= 0):
                key = "jev_action_" + "_".join(action.casefold().split()) + "_count"
                jev_action_counts[key] += count
    runtime_metrics.update(jev_action_counts)
    covered = [item for item in request.runtime_observations
               if isinstance(item.get("gold_covered_count"), (int, float))
               and isinstance(item.get("gold_count"), (int, float))]
    if covered:
        gold_total = sum(float(item["gold_count"]) for item in covered)
        runtime_metrics["candidate_gold_covered"] = sum(float(item["gold_covered_count"]) for item in covered)
        runtime_metrics["candidate_gold_count"] = gold_total
        runtime_metrics["candidate_gold_coverage"] = (runtime_metrics["candidate_gold_covered"] / gold_total
                                                       if gold_total else 0.0)
    return AggregateReply(algorithm=request.algorithm, dataset=request.dataset,
                          attempted=len(request.rows), scored=scored, unscorable=unscorable,
                          zeroed_metric_rows=zeroed_metric_rows,
                          failure_policy=request.failure_policy, aggregation=request.aggregation,
                          metrics=values, metric_denominators=denominators,
                          runtime_metrics=runtime_metrics,
                          stratified_metrics=stratified_metrics,
                          source_ref=request.source_ref)


@app.post("/aggregate", response_model=QuestionAggregateReply)
@app.post("/v2/aggregate", response_model=QuestionAggregateReply)
def aggregate_questions_v2(request: QuestionAggregateRequest):
    """Aggregate only criteria actually selected for each row.

    A criterion omitted from a question is absent from that metric's
    denominator. With all_attempted_zero, only a selected-but-unscorable
    criterion contributes a zero.
    """
    selected_names: set[str] = set()
    row_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    scored_rows = partial_rows = unscorable_rows = 0
    for row_model in request.rows:
        # Pydantic has already parsed request rows into QuestionAggregateRow;
        # normalize them to the documented dict-shaped internal representation
        # before applying the aggregation logic below.
        row = row_model.model_dump(mode="python", exclude_none=True)
        scoring = row.get("scoring_response", row)
        if not isinstance(scoring, dict) or scoring.get("status") not in {"scored", "partial", "unscorable"}:
            raise HTTPException(422, "Each row must contain a v2 scored, partial, or unscorable response.")
        if "algorithm" in scoring or "dataset" in scoring:
            raise HTTPException(422, "Scoring rows must not contain algorithm or dataset identifiers.")
        criteria = scoring.get("criteria_results")
        if not isinstance(criteria, dict) or not criteria:
            raise HTTPException(422, "Each score response must include criteria_results.")
        selected_names.update(criteria)
        good = sum(isinstance(value, dict) and value.get("status") == "scored"
                   for value in criteria.values())
        if good and good < len(criteria):
            partial_rows += 1
            scored_rows += 1
        elif good:
            scored_rows += 1
        else:
            unscorable_rows += 1
        row_results.append((row, criteria))

    basic_criteria = {"answer", "retrieval", "name_ranking", "relation_f1",
                      "geoqa2_exact", "singapore_nearest_feature"}
    has_field_subsets = any(entry.get("selected_metrics") is not None
                            for _, criteria in row_results for entry in criteria.values()
                            if isinstance(entry, dict))
    if len(selected_names) == 1 and not (selected_names & basic_criteria) and not has_field_subsets:
        # Reuse the established profile-specific aggregate formulas (micro
        # recall, candidate coverage, list coverage, and their denominators).
        profile = next(iter(selected_names))
        legacy_rows = []
        for row, criteria in row_results:
            entry = criteria[profile]
            metric_type = str(entry.get("metric_type") or profile)
            legacy_metrics = dict(entry.get("metrics") or {})
            if isinstance(entry.get("aggregation_metadata"), dict):
                legacy_metrics.update(entry["aggregation_metadata"])
            legacy_metrics["metric_type"] = metric_type
            legacy_score = {
                "algorithm": "_scoring_contract_v2", "dataset": "_scoring_contract_v2",
                "status": entry.get("status"), "metric_type": metric_type,
                "metrics": legacy_metrics,
                "denominator_metadata": entry.get("denominator_metadata", {}),
            }
            legacy_rows.append({
                "algorithm": "_scoring_contract_v2", "dataset": "_scoring_contract_v2",
                "scoring_response": legacy_score,
                "zero_metrics": row.get("zero_metrics", []),
                "stratifiers": row.get("stratifiers", {}),
            })
        legacy_result = aggregate(AggregateRequest(
            contract_version="1.19.0", algorithm="_scoring_contract_v2",
            dataset="_scoring_contract_v2", rows=legacy_rows,
            failure_policy=request.failure_policy, aggregation=request.aggregation,
            runtime_observations=request.runtime_observations,
        ))
        return QuestionAggregateReply(
            attempted=legacy_result.attempted, scored=legacy_result.scored,
            partially_scored=partial_rows, unscorable=legacy_result.unscorable,
            zeroed_metric_rows=legacy_result.zeroed_metric_rows,
            failure_policy=request.failure_policy, aggregation=request.aggregation,
            metrics=legacy_result.metrics, metric_denominators=legacy_result.metric_denominators,
            runtime_metrics=legacy_result.runtime_metrics,
            stratified_metrics=legacy_result.stratified_metrics,
        )

    namespace = len(selected_names) > 1
    values: dict[str, list[float]] = defaultdict(list)
    zeroed = 0
    for row, criteria in row_results:
        zero_fields = row.get("zero_metrics", [])
        if not isinstance(zero_fields, list) or any(not isinstance(item, str) for item in zero_fields):
            raise HTTPException(422, "zero_metrics must be a list of metric names.")
        row_zeroed = False
        for criterion_name, entry in criteria.items():
            if not isinstance(entry, dict):
                continue
            metric_values = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
            metric_type = str(entry.get("metric_type") or criterion_name)
            selected_zero_fields = set(zero_fields)
            available = {
                name: value for name, value in metric_values.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                and not name.endswith("_count") and name not in SCORING_AUXILIARY_FIELDS
            }
            if entry.get("status") == "scored":
                unknown = selected_zero_fields - set(available)
                if unknown:
                    raise HTTPException(422, f"zero_metrics references missing fields: {sorted(unknown)}")
                for name, value in available.items():
                    key = f"{criterion_name}.{name}" if namespace else name
                    values[key].append(0.0 if name in selected_zero_fields else float(value))
                if selected_zero_fields:
                    row_zeroed = True
            elif request.failure_policy == "all_attempted_zero":
                selected_fields = entry.get("selected_metrics")
                expected = (selected_fields if isinstance(selected_fields, list)
                            else expected_fields_for_selection(criterion_name, entry.get("options", {}), metric_type))
                for name in expected:
                    if name.endswith("_count") or name in SCORING_AUXILIARY_FIELDS:
                        continue
                    key = f"{criterion_name}.{name}" if namespace else name
                    values[key].append(0.0)
                    row_zeroed = True
        if row_zeroed:
            zeroed += 1

    metrics = {name: sum(items) / len(items) for name, items in values.items() if items}
    denominators = {name: len(items) for name, items in values.items() if items}
    if request.aggregation == "micro":
        weighted: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for row, criteria in row_results:
            for criterion_name, entry in criteria.items():
                if not isinstance(entry, dict):
                    continue
                metric_values = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
                metadata = entry.get("denominator_metadata")
                hidden = entry.get("aggregation_metadata")
                gold_count = (hidden.get("gold_count") if isinstance(hidden, dict) else None)
                if gold_count is None:
                    gold_count = metric_values.get("gold_count")
                if not isinstance(gold_count, int) or isinstance(gold_count, bool) or gold_count < 0:
                    gold_count = metadata.get("gold_count") if isinstance(metadata, dict) else None
                if not isinstance(gold_count, int) or isinstance(gold_count, bool) or gold_count < 0:
                    continue
                recalls = {key: value for key, value in metric_values.items()
                           if (key == "recall" or key.startswith("recall@"))
                           and isinstance(value, (int, float)) and not isinstance(value, bool)}
                if entry.get("status") != "scored" and request.failure_policy == "all_attempted_zero":
                    selected_fields = entry.get("selected_metrics")
                    expected = (selected_fields if isinstance(selected_fields, list)
                                else expected_fields_for_selection(
                                    criterion_name, entry.get("options", {}),
                                    str(entry.get("metric_type") or criterion_name)))
                    recalls = {key: 0.0 for key in expected
                               if key == "recall" or key.startswith("recall@")}
                for key, value in recalls.items():
                    output_key = f"{criterion_name}.{key}" if namespace else key
                    weighted[output_key].append((float(value), gold_count))
        micro_values: dict[str, float] = {}
        micro_denominators: dict[str, int] = {}
        for key, items in weighted.items():
            denominator = sum(count for _, count in items)
            if denominator:
                result_key = key.replace("recall", "micro_recall", 1)
                micro_values[result_key] = sum(value * count for value, count in items) / denominator
                micro_denominators[result_key] = denominator
        if not micro_values:
            raise HTTPException(422, "micro aggregation requires selected recall metrics with gold_count metadata.")
        metrics, denominators = micro_values, micro_denominators

    strata: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for row, _ in row_results:
        labels = row.get("stratifiers")
        if not isinstance(labels, dict) or not labels:
            continue
        key = json.dumps(labels, ensure_ascii=False, sort_keys=True)
        if key not in strata:
            strata[key] = (labels, [])
        strata[key][1].append({name: value for name, value in row.items() if name != "stratifiers"})
    stratified = []
    for labels, group_rows in strata.values():
        group_request = QuestionAggregateRequest(
            rows=[QuestionAggregateRow(**row) for row in group_rows],
            failure_policy=request.failure_policy, aggregation=request.aggregation,
            runtime_observations=[],
        )
        group = aggregate_questions_v2(group_request)
        stratified.append({"values": labels, "attempted": group.attempted,
                           "scored": group.scored, "partially_scored": group.partially_scored,
                           "unscorable": group.unscorable, "metrics": group.metrics,
                           "metric_denominators": group.metric_denominators})
    runtime = aggregate(AggregateRequest(
        contract_version="1.19.0", algorithm="_scoring_contract_v2", dataset="_scoring_contract_v2",
        rows=[], failure_policy="scored_only", aggregation="macro",
        runtime_observations=request.runtime_observations,
    )).runtime_metrics
    return QuestionAggregateReply(
        attempted=len(request.rows), scored=scored_rows, partially_scored=partial_rows,
        unscorable=unscorable_rows, zeroed_metric_rows=zeroed,
        failure_policy=request.failure_policy,
        aggregation=request.aggregation,
        metrics=metrics, metric_denominators=denominators, runtime_metrics=runtime,
        stratified_metrics=stratified,
    )


def expected_fields_for_selection(name: str, options: dict[str, Any], metric_type: str):
    """Return the defined numeric outputs for a selected-but-unscorable criterion."""
    if name == "answer":
        return ("exact_match", "token_f1")
    if name == "relation_f1":
        return ("precision", "recall", "f1")
    if name == "geoqa2_exact":
        return ("exact_match",)
    if name == "mapqa_agentic_answer_rank":
        return ("list_covered",)
    if name in {"retrieval", "name_ranking"}:
        cutoffs = options.get("cutoffs", [1, 5, 10] if name == "retrieval" else [1, 3, 5, 10, 50])
        if not isinstance(cutoffs, list):
            return ()
        fields = ["mrr"]
        for cutoff in cutoffs:
            fields.extend((f"precision@{cutoff}", f"recall@{cutoff}", f"f1@{cutoff}",
                           f"ndcg@{cutoff}", f"hit@{cutoff}", f"exact_set@{cutoff}"))
            if name == "retrieval":
                fields.append(f"reference_name_hit@{cutoff}")
            elif name == "name_ranking":
                fields.append(f"reference_name_hit@{cutoff}")
        fields.extend(("set_precision", "set_recall", "set_f1", "set_exact_match"))
        return tuple(fields)
    return EXPECTED_NUMERIC_FIELDS_BY_PROFILE.get(metric_type, ())
