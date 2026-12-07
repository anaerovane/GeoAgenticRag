"""Full question records and scoring references for the shared dataset API."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException


def _config() -> dict[str, dict[str, Any]]:
    raw = os.getenv("DATASET_QUESTION_SOURCES", "")
    if not raw:
        raise HTTPException(503, "Configure DATASET_QUESTION_SOURCES as a JSON dataset-to-question-source map.")
    config_path: Path | None = None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        config_path = Path(raw).expanduser().resolve()
        try:
            value = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as file_exc:
            raise HTTPException(503, "DATASET_QUESTION_SOURCES must be JSON or a readable JSON config path.") from file_exc
    if not isinstance(value, dict):
        raise HTTPException(503, "DATASET_QUESTION_SOURCES must be a JSON object.")
    output: dict[str, dict[str, Any]] = {}
    for dataset, spec in value.items():
        if isinstance(spec, str):
            spec = {"path": spec}
        if not isinstance(spec, dict) or not isinstance(spec.get("path"), str):
            raise HTTPException(503, f"Invalid question source configuration for {dataset!r}.")
        def resolve_source(value: Any) -> str | None:
            if value in (None, ""):
                return None
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                path = (config_path.parent if config_path else Path.cwd()) / path
            return str(path.resolve())

        output[str(dataset)] = {
            "path": resolve_source(spec["path"]),
            "gold_path": resolve_source(spec.get("gold_path")),
            "id_field": str(spec.get("id_field", "id")),
            "question_field": str(spec.get("question_field", "question")),
            "region_field": spec.get("region_field", "region"),
            "source_field": spec.get("source_field", "source"),
            "gold_fields": spec.get("gold_fields", ["gold", "gold_names", "answers", "answer",
                                                       "reference_answer", "expected_answer", "gold_answer"]),
            "gold_match_field": spec.get("gold_match_field"),
            "gold_id_field": str(spec.get("gold_id_field", "id")),
            "metadata_fields": spec.get("metadata_fields", []),
            "scoring_annotations": spec.get("scoring_annotations", []),
        }
        if not isinstance(output[str(dataset)]["gold_fields"], list):
            raise HTTPException(503, f"gold_fields for {dataset!r} must be a JSON array.")
        if not isinstance(output[str(dataset)]["metadata_fields"], list):
            raise HTTPException(503, f"metadata_fields for {dataset!r} must be a JSON array.")
        if not isinstance(output[str(dataset)]["scoring_annotations"], list):
            raise HTTPException(503, f"scoring_annotations for {dataset!r} must be a JSON array.")
        for annotation in output[str(dataset)]["scoring_annotations"]:
            if (not isinstance(annotation, dict) or not isinstance(annotation.get("name"), str)
                    or not isinstance(annotation.get("path"), str)
                    or not isinstance(annotation.get("fields"), list)
                    or not annotation["fields"]):
                raise HTTPException(503, f"Invalid scoring annotation source for {dataset!r}.")
            annotation["path"] = resolve_source(annotation["path"])
            annotation.setdefault("id_field", "id")
            if not isinstance(annotation["id_field"], str):
                raise HTTPException(503, f"Annotation id_field for {dataset!r} must be a string.")
        hidden = {str(field).casefold() for field in output[str(dataset)]["gold_fields"]}
        protected = {"gold", "gold_names", "answer", "answers", "reference_answer", "expected_answer",
                     "gold_answer", "query", "rubric", "top10", "candidates", "first_gold_rank", "metrics"}
        if (output[str(dataset)]["question_field"].casefold() in protected
                or (output[str(dataset)]["region_field"]
                    and str(output[str(dataset)]["region_field"]).casefold() in protected)):
            raise HTTPException(503, f"Question or region field for {dataset!r} cannot expose a protected field.")
        if any(str(field).casefold() in hidden | protected
               for field in output[str(dataset)]["metadata_fields"]):
            raise HTTPException(503, f"metadata_fields for {dataset!r} includes a protected answer or run field.")
    return output


@lru_cache(maxsize=32)
def _rows(path_text: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    path = Path(path_text)
    suffix = path.suffix.casefold()
    if path.is_dir():
        # Singapore questions are maintained as individual JSON files in the
        # canonical benchmark difficulty folders, linked into this dataset
        # directory without copying their contents.
        rows = []
        for group in ("Single", "Meidum", "Complex"):
            group_dir = path / group
            if not group_dir.is_dir():
                continue
            for question_path in sorted(group_dir.glob("*.json")):
                with question_path.open("r", encoding="utf-8") as stream:
                    row = json.load(stream)
                if not isinstance(row, dict):
                    raise HTTPException(503, f"Question file {question_path.name!r} must contain a JSON object.")
                row["__question_id"] = question_path.stem
                rows.append(row)
    elif suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict) and isinstance(payload.get("questions"), list):
            rows = payload["questions"]
        elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            rows = payload["rows"]
        elif isinstance(payload, dict):
            rows = []
            for key, value in payload.items():
                if isinstance(value, dict):
                    row = dict(value)
                    row.setdefault("id", str(key))
                else:
                    row = {"id": str(key), "answer": value}
                rows.append(row)
        else:
            rows = []
    elif suffix == ".parquet":
        try:
            import duckdb
        except ImportError as exc:
            raise HTTPException(503, "Install DuckDB in the evaluator environment to read Parquet gold sources.") from exc
        try:
            with duckdb.connect(database=":memory:") as connection:
                cursor = connection.execute("SELECT * FROM read_parquet(?)", [str(path)])
                columns = [item[0] for item in cursor.description]
                rows = [dict(zip(columns, raw)) for raw in cursor.fetchall()]
        except Exception as exc:
            raise HTTPException(503, f"Could not read Parquet source {path.name!r}.") from exc
    elif suffix in {".csv", ".tsv"}:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t" if suffix == ".tsv" else ","))
    else:
        raise HTTPException(422, f"Unsupported question source format {suffix!r}.")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise HTTPException(503, f"Question source {path.name!r} must contain a list of objects.")
    return tuple(rows)


def _source(dataset: str) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    spec = _config().get(dataset)
    if spec is None:
        raise HTTPException(404, f"No question set is registered for dataset {dataset!r}.")
    path = Path(spec["path"])
    if not path.exists():
        raise HTTPException(503, f"Configured question source for {dataset!r} is missing.")
    if path.is_dir():
        question_files = sorted(file for group in (path / "Single", path / "Meidum", path / "Complex")
                                if group.is_dir() for file in group.glob("*.json"))
        if not question_files:
            raise HTTPException(503, f"Question source directory for {dataset!r} has no question JSON files.")
        stats = [file.stat() for file in question_files]
        mtime_ns = sum(stat.st_mtime_ns for stat in stats)
        size = sum(stat.st_size for stat in stats)
    else:
        stat = path.stat()
        mtime_ns, size = stat.st_mtime_ns, stat.st_size
    try:
        rows = _rows(str(path), mtime_ns, size)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(503, f"Could not read question source {path.name!r}.") from exc
    return spec, rows


def _score_annotations(dataset: str, question_row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load configured question annotations only in the post-inference gold path."""
    spec = _config()[dataset]
    values: dict[str, Any] = {}
    refs: dict[str, Any] = {}
    question_id = str(question_row.get(spec["id_field"], ""))
    for annotation in spec["scoring_annotations"]:
        path = Path(annotation["path"])
        if not path.is_file():
            raise HTTPException(503, f"Configured scoring annotation source {path.name!r} is missing.")
        stat = path.stat()
        rows = _rows(str(path), stat.st_mtime_ns, stat.st_size)
        id_field = annotation["id_field"]
        matches = [row for row in rows if str(row.get(id_field, "")) == question_id]
        if len(matches) != 1:
            raise HTTPException(503,
                f"Annotation {annotation['name']!r} must contain exactly one row for question {question_id!r}; got {len(matches)}.")
        record = matches[0]
        missing = [field for field in annotation["fields"] if field not in record]
        if missing:
            raise HTTPException(503,
                f"Annotation {annotation['name']!r} is missing fields {missing!r} for {question_id!r}.")
        values[annotation["name"]] = {field: record[field] for field in annotation["fields"]}
        refs[annotation["name"]] = {
            "source": path.name,
            "source_sha256": _sha256_file(str(path), stat.st_mtime_ns, stat.st_size),
            "source_version": f"{stat.st_mtime_ns}:{stat.st_size}",
        }
    return values, refs


@lru_cache(maxsize=32)
def _sha256_file(path_text: str, mtime_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with Path(path_text).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(dataset: str, row: dict[str, Any], spec: dict[str, Any]) -> str:
    qid = row.get(spec["id_field"])
    if qid is None or str(qid) == "":
        raise HTTPException(503, f"A question in {dataset!r} has no {spec['id_field']!r}.")
    source = row.get(spec["source_field"]) if spec["source_field"] else None
    suffix = f"{source}:{qid}" if source not in (None, "") else str(qid)
    return f"{dataset}:{suffix}"


def _question_matches(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    field = condition.get("field")
    operation = condition.get("op", condition.get("operator", "=="))
    expected = condition.get("value")
    if not isinstance(field, str):
        raise HTTPException(422, "Every filter must provide a string field name.")
    if field not in row:
        return False
    actual = row[field]
    if operation == "==":
        return str(actual) == str(expected)
    raise HTTPException(422, f"Unsupported filter operation: {operation!r}.")


def question_page(dataset: str, offset: int, limit: int,
                  fields: list[str] | None = None,
                  gold_field: str | None = None,
                  filters: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    spec, rows = _source(dataset)
    identifiers = [_identity(dataset, row, spec) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise HTTPException(503, f"Question IDs in {dataset!r} are not unique; configure a source field or unique ID.")
    active_filters = filters or []
    filtered_rows = tuple(row for row in rows
                          if all(_question_matches(row, condition) for condition in active_filters))
    page_rows = filtered_rows[offset:offset + limit]
    questions = []
    available_fields = {str(key) for row in rows for key in row if not str(key).startswith("__")}
    canonical_fields = {"question_id", "dataset", "question", "region", "metadata",
                        "gold", "gold_record", "gold_status"}
    if fields is not None:
        unknown = set(fields) - available_fields - canonical_fields
        if unknown:
            raise HTTPException(422, f"Unknown selected field(s): {', '.join(sorted(unknown))}.")
    for row in page_rows:
        text = row.get(spec["question_field"])
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(503, f"A question in {dataset!r} has no valid question text.")
        public_row = {str(key): value for key, value in row.items() if not str(key).startswith("__")}
        item: dict[str, Any] = dict(public_row)
        item.update({
            "question_id": _identity(dataset, row, spec),
            "dataset": dataset,
            "question": text,
        })
        region_field = spec["region_field"]
        if region_field and row.get(region_field) not in (None, ""):
            item["region"] = row[region_field]
        metadata = {field: row[field] for field in spec["metadata_fields"] if field in row}
        if metadata:
            item["metadata"] = metadata
        # The default page is the complete dataset record, including its scoring
        # reference. Callers that select a smaller field set can omit gold.
        if fields is None or "gold" in fields or "gold_record" in fields or gold_field:
            try:
                gold, gold_record = gold_for(dataset, item["question_id"], text, gold_field)
                item["gold"] = gold
                item["gold_record"] = {
                    str(key): value for key, value in gold_record.items()
                    if not str(key).startswith("__")
                }
                item["gold_status"] = "available"
            except HTTPException as exc:
                if exc.status_code not in {404, 422}:
                    raise
                item["gold"] = None
                item["gold_record"] = public_row
                item["gold_status"] = "unavailable"
        if fields is not None:
            always = {"question_id", "dataset", "question"}
            selected = (set(fields) & set(item)) | always
            item = {key: value for key, value in item.items() if key in selected}
        questions.append(item)
    next_offset = offset + len(questions)
    if next_offset >= len(filtered_rows):
        next_offset = None
    source_path = Path(spec["path"])
    if source_path.is_dir():
        question_files = sorted(file for group in (source_path / "Single", source_path / "Meidum", source_path / "Complex")
                                if group.is_dir() for file in group.glob("*.json"))
        stats = [file.stat() for file in question_files]
        source_version = f"{sum(stat.st_mtime_ns for stat in stats)}:{sum(stat.st_size for stat in stats)}"
    else:
        stat = source_path.stat()
        source_version = f"{stat.st_mtime_ns}:{stat.st_size}"
    return {
        "questions": questions,
        "source_ref": {"dataset": dataset, "question_source": spec.get("source_label", source_path.name),
                       "total_questions": len(filtered_rows),
                       "total_source_questions": len(rows),
                       "filters": active_filters,
                       "source_version": source_version},
        "offset": offset,
        "next_offset": next_offset,
    }


def gold_for(dataset: str, question_id: str, question: str | None = None,
             field_override: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Load one reference row. Call only after the algorithm request completes."""
    def with_annotations(gold_value: Any, row: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        annotations, refs = _score_annotations(dataset, row)
        output = dict(row)
        if annotations:
            output["score_annotations"] = annotations
            output["score_annotation_sources"] = refs
        return gold_value, output

    spec, rows = _source(dataset)
    question_row = next((row for row in rows if _identity(dataset, row, spec) == question_id), None)
    if question_row is None:
        raise HTTPException(404, f"Gold reference for question {question_id!r} was not found.")
    path_text = spec["gold_path"] or spec["path"]
    path = Path(path_text)
    if not path.exists():
        raise HTTPException(503, f"Configured gold source for {dataset!r} is missing.")
    if path.is_dir():
        question_files = sorted(file for group in (path / "Single", path / "Meidum", path / "Complex")
                                if group.is_dir() for file in group.glob("*.json"))
        stats = [file.stat() for file in question_files]
        mtime_ns = sum(stat.st_mtime_ns for stat in stats)
        size = sum(stat.st_size for stat in stats)
    else:
        stat = path.stat()
        mtime_ns, size = stat.st_mtime_ns, stat.st_size
    gold_rows = _rows(str(path), mtime_ns, size)
    match_field = spec["gold_match_field"]
    if path_text == spec["path"] and not match_field:
        gold_row = question_row
    elif match_field:
        match_value = question if question is not None else question_row.get(spec["question_field"])
        gold_row = next((row for row in gold_rows if str(row.get(match_field, "")) == str(match_value)), None)
    else:
        gold_key = question_row.get(spec["id_field"])
        gold_row = next((row for row in gold_rows if str(row.get(spec["gold_id_field"], "")) == str(gold_key)), None)
    if gold_row is not None:
        for field in ([field_override] if field_override else spec["gold_fields"]):
            if field in gold_row and gold_row[field] not in (None, ""):
                gold = gold_row[field]
                if isinstance(gold, str):
                    try:
                        gold = json.loads(gold)
                    except json.JSONDecodeError:
                        pass
                return with_annotations(gold, gold_row)
        # A dataset may keep the answer table separate while a method-specific
        # scorer needs an annotation from the question source itself (for
        # example, GeoQuestions1089's released SPARQL query). Fall back only
        # to the explicitly requested field and only after the call completes.
        if field_override and field_override in question_row and question_row[field_override] not in (None, ""):
            return with_annotations(question_row[field_override], question_row)
        raise HTTPException(422, f"No configured gold field found for {question_id!r}.")
    if field_override and field_override in question_row and question_row[field_override] not in (None, ""):
        return with_annotations(question_row[field_override], question_row)
    raise HTTPException(404, f"Gold reference for question {question_id!r} was not found.")


def configured_question_datasets() -> list[dict[str, Any]]:
    output = []
    for dataset in sorted(_config()):
        spec, rows = _source(dataset)
        path = Path(spec["path"])
        if path.is_dir():
            question_files = sorted(file for group in (path / "Single", path / "Meidum", path / "Complex")
                                    if group.is_dir() for file in group.glob("*.json"))
            stats = [file.stat() for file in question_files]
            source_version = f"{sum(stat.st_mtime_ns for stat in stats)}:{sum(stat.st_size for stat in stats)}"
        else:
            stat = path.stat()
            source_version = f"{stat.st_mtime_ns}:{stat.st_size}"
        output.append({"dataset": dataset, "question_source": spec.get("source_label", path.name),
                       "total_questions": len(rows),
                       "source_version": source_version})
    return output
