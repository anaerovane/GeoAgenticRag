"""Read-only structured-record API for independent algorithm services.

DATASET_SOURCES is a JSON object mapping public dataset IDs to trusted CSV,
TSV, JSONL, or GeoJSON files on this server. The client cannot choose paths.
"""
import csv
import json
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from api_support import run_endpoint
from datasets.question_bank import configured_question_datasets, question_page
from pydantic import BaseModel, Field

app = FastAPI(title="QTroute structured data API", version="1.0")


class QueryRequest(BaseModel):
    dataset: str = Field(min_length=1)
    fields: list[str] = Field(default_factory=list)
    filters: list[dict[str, Any]] = Field(default_factory=list)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=5000, ge=1, le=10000)


class QuestionPageRequest(BaseModel):
    dataset: str = Field(min_length=1)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=500)
    fields: list[str] | None = None
    gold_field: str | None = None
    filters: list[dict[str, Any]] = Field(default_factory=list)


def _sources() -> dict[str, dict[str, str]]:
    raw = os.getenv("DATASET_SOURCES", "")
    if not raw:
        raise HTTPException(503, "Configure DATASET_SOURCES as a JSON dataset-to-file map.")
    config_path: Path | None = None
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        config_path = Path(raw).expanduser().resolve()
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as file_exc:
            raise HTTPException(503, "DATASET_SOURCES must be JSON or a readable JSON config path.") from file_exc
    if not isinstance(config, dict):
        raise HTTPException(503, "DATASET_SOURCES must be a JSON object.")
    sources = {}
    for dataset, value in config.items():
        if isinstance(value, str):
            spec = {"path": value}
        elif isinstance(value, dict) and isinstance(value.get("path"), str):
            spec = {key: str(item) for key, item in value.items() if key in {"path", "table"}}
        else:
            raise HTTPException(503, f"Invalid source configuration for dataset {dataset!r}.")
        path = Path(spec["path"]).expanduser()
        if not path.is_absolute():
            path = (config_path.parent if config_path else Path.cwd()) / path
        path = path.resolve()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", spec.get("table", "features")):
            raise HTTPException(503, f"Invalid SQLite table name for dataset {dataset!r}.")
        sources[str(dataset)] = {"path": str(path), "table": spec.get("table", "features")}
    return sources


@lru_cache(maxsize=16)
def _read(path_text: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    path = Path(path_text)
    suffix = path.suffix.casefold()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return tuple(dict(row) for row in csv.DictReader(stream, delimiter=delimiter))
    if suffix in {".jsonl", ".ndjson"}:
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL line {line_number} is not an object.")
                records.append({str(key): value for key, value in row.items()})
        return tuple(records)
    if suffix == ".geojson":
        try:
            import ijson
        except ImportError as exc:
            raise ValueError("GeoJSON input requires the ijson package.") from exc
        records = []
        with path.open("rb") as stream:
            for feature in ijson.items(stream, "features.item", use_float=True):
                if not isinstance(feature, dict):
                    continue
                row = dict(feature.get("properties") or {})
                geometry = feature.get("geometry")
                if isinstance(geometry, dict):
                    row["geometry"] = geometry
                    coordinates = geometry.get("coordinates")
                    if geometry.get("type") == "Point" and isinstance(coordinates, list) and len(coordinates) >= 2:
                        row.setdefault("Long", coordinates[0])
                        row.setdefault("Lat", coordinates[1])
                if "Name" not in row:
                    for key in ("name", "NAME", "STATION_NA", "STATION_NAME", "label", "LABEL", "PAGETITLE"):
                        if row.get(key) not in (None, ""):
                            row["Name"] = row[key]
                            break
                records.append(row)
        return tuple(records)
    raise ValueError(f"Unsupported read-only source format: {suffix or '(no extension)'}")


def _sqlite_expression(field: str, columns: set[str]) -> str:
    aliases = {
        "Name": 'COALESCE(json_extract("tags_json", \'$.name\'), "name")',
        "Lat": '"lat"', "Long": '"lon"',
        "amenity": 'json_extract("tags_json", \'$.amenity\')',
        "city": 'json_extract("tags_json", \'$.addr:city\')',
        "content": 'COALESCE("name", \'\') || \' \' || COALESCE("tags_json", \'\')',
        "tags": '"tags_json"',
    }
    if field in aliases:
        return aliases[field]
    if field in columns:
        return '"' + field + '"'
    raise HTTPException(422, f"Unknown selected or filtered field {field!r}.")


def _query_sqlite(path: Path, table: str, request: QueryRequest) -> dict:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise HTTPException(503, "Invalid configured SQLite table name.")
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        columns = {row["name"] for row in connection.execute(f'PRAGMA table_info("{table}")')}
        if not columns:
            raise HTTPException(503, f"Configured SQLite table {table!r} is missing.")
        where = []
        params: list[Any] = []
        for item in request.filters:
            field = item.get("field")
            operation = item.get("op", "eq")
            value = item.get("value")
            if not isinstance(field, str):
                raise HTTPException(422, "Every filter must name a source field.")
            expr = _sqlite_expression(field, columns)
            if operation == "eq":
                where.append(f"{expr} = ?"); params.append(value)
            elif operation == "contains":
                where.append(f"instr(lower(CAST({expr} AS TEXT)), lower(?)) > 0"); params.append(str(value))
            elif operation == "in":
                if not isinstance(value, list) or not value:
                    raise HTTPException(422, "The 'in' filter requires a nonempty JSON array value.")
                where.append(f"{expr} IN ({','.join('?' for _ in value)})"); params.extend(value)
            elif operation in {"gt", "gte", "lt", "lte"}:
                comparator = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[operation]
                where.append(f"CAST({expr} AS REAL) {comparator} CAST(? AS REAL)"); params.append(value)
            else:
                raise HTTPException(422, f"Unsupported filter operation: {operation!r}.")
        clause = " WHERE " + " AND ".join(where) if where else ""
        total = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        matched = connection.execute(f'SELECT COUNT(*) FROM "{table}"{clause}', params).fetchone()[0]
        result = connection.execute(
            f'SELECT * FROM "{table}"{clause} ORDER BY rowid LIMIT ? OFFSET ?',
            [*params, request.limit, request.offset]).fetchall()
        records = []
        for raw in result:
            row = dict(raw)
            try:
                tags = json.loads(row.get("tags_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                tags = {}
            if not isinstance(tags, dict):
                tags = {}
            row["tags"] = tags
            row["amenity"] = tags.get("amenity")
            row["city"] = tags.get("addr:city")
            row["Name"] = tags.get("name") or row.get("name") or ""
            row["Lat"] = row.get("lat")
            row["Long"] = row.get("lon")
            values = [row["Name"], *[str(value) for value in tags.values() if value is not None]]
            row["content"] = " ".join(dict.fromkeys(value.strip() for value in values if value.strip()))
            row.pop("tags_json", None)
            if request.fields:
                available = set(row)
                unknown = set(request.fields) - available
                if unknown:
                    raise HTTPException(422, f"Unknown selected field(s): {', '.join(sorted(unknown))}.")
                row = {field: row.get(field) for field in request.fields}
            records.append(row)
        next_offset = request.offset + len(records)
        if next_offset >= matched:
            next_offset = None
        return {"kind": "records", "dataset": request.dataset,
                "ref": {"dataset": request.dataset, "source_file": path.name,
                        "source_table": table, "total_rows": total, "matched_rows": matched},
                "data": records, "offset": request.offset, "next_offset": next_offset}
    except sqlite3.Error as exc:
        raise HTTPException(503, f"Could not query the configured SQLite source {path.name!r}.") from exc
    finally:
        if "connection" in locals():
            connection.close()


def _matches(row: dict, item: dict) -> bool:
    field = item.get("field")
    operation = item.get("op", "eq")
    expected = item.get("value")
    if not isinstance(field, str) or field not in row:
        raise HTTPException(422, "Every filter must name a field present in the selected source.")
    actual = row[field]
    if operation == "eq":
        return str(actual) == str(expected)
    if operation == "contains":
        return str(expected).casefold() in str(actual).casefold()
    if operation == "in":
        if not isinstance(expected, list):
            raise HTTPException(422, "The 'in' filter requires a JSON array value.")
        return str(actual) in {str(value) for value in expected}
    if operation in {"gt", "gte", "lt", "lte"}:
        try:
            left, right = float(actual), float(expected)
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, f"Numeric filter {field!r} contains a non-numeric value.") from exc
        return {"gt": left > right, "gte": left >= right, "lt": left < right, "lte": left <= right}[operation]
    raise HTTPException(422, f"Unsupported filter operation: {operation!r}.")


def native_capabilities():
    from dataset_resources import ROOT

    capabilities = []
    if os.getenv("ALGORITHM_POSTGIS_DSN"):
        capabilities.extend((dataset, capability) for dataset in ("mapqa_il", "mapqa_ame")
                            for capability in ("mapqa_osm", "mapqa_spatial"))
    graph = Path(os.getenv("GEOGRAPHRAG_GRAPH_DB", ROOT / "GeoGraphRAG/data/sgmkg.db"))
    index = Path(os.getenv("GEOGRAPHRAG_VECTOR_DB", ROOT / "GeoGraphRAG/data/schema_vector.db"))
    if graph.is_file() and (index / "chroma.sqlite3").is_file():
        capabilities.append(("sgmkg", "sgmkg_workflows"))
    if os.getenv("GEOQA2_YAGO_ENDPOINT"):
        capabilities.append(("geoquestions1089", "yago2geo_facts"))
    if os.getenv("GEOQA2_CLASSPATH"):
        capabilities.append(("geoquestions1089", "geoqa2_relations"))
    return [{"dataset": dataset, "capability": capability}
            for dataset, capability in sorted(capabilities)]


@app.get("/health")
def health():
    return {"service": "structured-records",
            "configured": bool(os.getenv("DATASET_SOURCES") or os.getenv("DATASET_QUESTION_SOURCES")
                               or native_capabilities()
                               or os.getenv("QTROUTE_BACKEND_URL"))}


@app.get("/datasets")
def datasets():
    sources = _sources() if os.getenv("DATASET_SOURCES") else {}
    return {"datasets": [{"dataset": dataset, "source_file": Path(spec["path"]).name,
                           "table": spec["table"], "available": Path(spec["path"]).is_file()}
                          for dataset, spec in sorted(sources.items())],
            "native_capabilities": native_capabilities()}


@app.get("/question-datasets")
def question_datasets():
    """List question sets registered for the shared ordered question API."""
    return {"datasets": configured_question_datasets()}


@app.post("/questions")
def questions(request: QuestionPageRequest):
    """Return full question records by default, or a selected field projection."""
    page = question_page(request.dataset, request.offset, request.limit,
                         request.fields, request.gold_field, request.filters)
    return {"status": "ok", "dataset": request.dataset,
            "result": {"questions": page["questions"], "source_ref": page["source_ref"]},
            "other": {"offset": page["offset"], "next_offset": page["next_offset"]}}


def _query_records(request: QueryRequest):
    """Internal record-page implementation used only by the shared /run API."""
    spec = _sources().get(request.dataset)
    if spec is None:
        raise HTTPException(404, f"Unknown configured dataset {request.dataset!r}.")
    path = Path(spec["path"])
    if not path.is_file():
        raise HTTPException(503, f"Configured source for {request.dataset!r} is missing.")
    if path.suffix.casefold() in {".sqlite", ".sqlite3", ".db"}:
        return _query_sqlite(path, spec["table"], request)
    try:
        stat = path.stat()
        rows = _read(str(path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(503, f"Could not read the configured source file {path.name!r}.") from exc
    if rows:
        available_fields = set(rows[0])
    else:
        available_fields = set()
    unknown_fields = set(request.fields) - available_fields
    if unknown_fields:
        raise HTTPException(422, f"Unknown selected field(s): {', '.join(sorted(unknown_fields))}.")
    selected = [row for row in rows if all(_matches(row, condition) for condition in request.filters)]
    page = selected[request.offset:request.offset + request.limit]
    if request.fields:
        page = [{field: row.get(field) for field in request.fields} for row in page]
    next_offset = request.offset + len(page)
    if next_offset >= len(selected):
        next_offset = None
    return {"kind": "records", "dataset": request.dataset,
            "ref": {"dataset": request.dataset, "source_file": path.name,
                    "total_rows": len(rows), "matched_rows": len(selected)},
            "data": page, "offset": request.offset, "next_offset": next_offset}



class DatasetRequest(QueryRequest):
    capability: str = "records"
    region: str | None = None
    operation: str = "describe"
    parameters: dict = Field(default_factory=dict)
    question: str = Field(min_length=1)


@run_endpoint(app, "dataset")
def read_dataset(request: DatasetRequest):
    if request.capability != "records":
        from dataset_resources import describe

        reference = describe(request.dataset, request.capability)
        if request.operation == "describe":
            return {"source_ref": reference}
        if request.operation == "answer" and request.capability == "qtroute_qa":
            from dataset_resources import query_qtroute

            return query_qtroute(request.dataset, request.question, request.region, reference,
                                 ablation=request.parameters.get("ablation"))
        if request.operation == "workflow_evidence" and request.capability == "sgmkg_workflows":
            from GeoGraphRAG.api import WorkflowSearch, workflow_evidence

            return {"source_ref": reference, "evidence": workflow_evidence(
                WorkflowSearch.model_validate(request.parameters))}
        if request.operation == "answer_query" and request.capability == "yago2geo_facts":
            from yago_data import AnswerQuery, execute_answer

            return {"source_ref": reference, "answer": execute_answer(
                AnswerQuery.model_validate(request.parameters))}
        if request.operation == "subject_facts" and request.capability == "yago2geo_facts":
            from yago_data import SubjectLookup, subject_facts

            return {"source_ref": reference, "records": subject_facts(
                SubjectLookup.model_validate(request.parameters))}
        from postgis_client import db
        from spatial_data import OsmCandidates, SpatialCandidates, categories_for, indexed_candidates, osm_candidates

        if request.operation == "categories" and request.capability in {"mapqa_spatial", "mapqa_osm"}:
            return {"source_ref": reference, "records": [
                {"category": value} for value in categories_for(db, request.capability)
            ]}
        if request.operation == "indexed_candidates" and request.capability == "mapqa_spatial":
            parameters = SpatialCandidates.model_validate(request.parameters)
            return {"source_ref": reference, "records": indexed_candidates(db, **parameters.model_dump())}
        if request.operation == "osm_candidates" and request.capability == "mapqa_osm":
            parameters = OsmCandidates.model_validate(request.parameters)
            records, origin = osm_candidates(db, **parameters.model_dump())
            return {"source_ref": reference, "records": records, "excluded_origin": origin}
        raise HTTPException(422, "Unsupported operation for this dataset capability.")
    page = _query_records(request)
    return {"records": page["data"], "source_ref": page["ref"],
            "offset": page["offset"], "next_offset": page["next_offset"]}
