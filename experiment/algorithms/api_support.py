import asyncio
import logging
import time
import uuid
from typing import Any, Literal, get_type_hints
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import json, os
import inspect
from queue import Queue, Empty
from functools import lru_cache
from pathlib import Path
from runpy import run_path
from random import Random
from urllib.request import Request as HTTPRequest, urlopen
from urllib.error import HTTPError, URLError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).parent

class Request(BaseModel):
    question: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0)
    evidence_k: int = Field(default=5, ge=0, le=100)
    region: str | None = None
    filters: list[dict] = Field(default_factory=list)
    text_field: str = "Name"
    seed: int = 0
    records: list[dict] | None = None
    source_ref: dict | None = None
    ablation: dict | None = None

class Point(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)

class SpatialRequest(Request):
    input_coords: list[Point] = Field(default_factory=list)
    source_file: str = ""
    reference_name: str | None = None

def setting(name):
    if value := os.getenv(name):
        return value
    raise HTTPException(503, f"Configure {name}.")

def service(name, *settings):
    app = FastAPI(title=f"{name} algorithm API")

    @app.get("/health")
    def health():
        return {"algorithm": name, "missing_configuration": [key for key in settings if not any(os.getenv(option) for option in key.split(" or "))]}
    return app

@lru_cache
def code(path):
    return run_path(str(ROOT / path))

def post(base, route, payload, *, contract_errors=False):
    request = HTTPRequest(base.rstrip("/") + route, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=600) as response:
            return json.load(response)
    except HTTPError as exc:
        if contract_errors:
            try:
                envelope = json.loads(exc.read(16384))
                error = envelope.get("error")
                if (envelope.get("status") == "error" and isinstance(error, dict)
                        and error.get("code") == exc.code and "detail" in error):
                    raise HTTPException(exc.code, error["detail"]) from exc
            except (ValueError, AttributeError):
                pass
        raise HTTPException(502, "Configured upstream request failed.") from exc
    except URLError as exc:
        raise HTTPException(502, "Configured upstream request failed.") from exc

def rows(request):
    if request.records is not None:
        records = request.records
        ref = request.source_ref or {"kind": "request_records", "dataset": request.dataset}
        if ref.get("dataset") != request.dataset:
            raise HTTPException(422, "source_ref.dataset must match the requested dataset.")
    else:
        base = os.getenv("ALGORITHM_DATA_URL")
        if not base:
            raise HTTPException(422, "Supply records or configure ALGORITHM_DATA_URL for a structured-record adapter.")
        route = os.getenv("ALGORITHM_DATA_ROUTE", "/run")
        page_size = int(os.getenv("ALGORITHM_DATA_PAGE_SIZE", "5000"))
        offset = 0
        records = []
        ref = None
        while True:
            envelope = post(base, route, {"question": request.question, "dataset": request.dataset,
                                          "filters": request.filters,
                                          "other": {"offset": offset, "limit": page_size}},
                            contract_errors=True)
            result = envelope.get("result") or {}
            page = envelope.get("other") or {}
            page_ref = result.get("source_ref")
            if (envelope.get("status") != "ok" or not isinstance(result.get("records"), list)
                    or not isinstance(page_ref, dict) or page_ref.get("dataset") != request.dataset
                    or page.get("offset") != offset or "next_offset" not in page):
                raise HTTPException(502, "Data service returned an invalid record page or a different dataset.")
            if ref is None:
                ref = page_ref
            elif ref != page_ref:
                raise HTTPException(502, "The dataset reference changed during pagination.")
            records.extend(result["records"])
            next_offset = page["next_offset"]
            if next_offset is None:
                break
            if not isinstance(next_offset, int) or next_offset <= offset:
                raise HTTPException(502, "The configured data adapter returned a non-advancing page cursor.")
            offset = next_offset
    if not isinstance(records, list) or any(not isinstance(row, dict) or request.text_field not in row for row in records):
        raise HTTPException(422, f"Expected record objects containing {request.text_field!r}.")
    return records, ref

def candidates(records, field):
    output = []
    for i, row in enumerate(records):
        candidate = {"id": str(row.get("feature_key", row.get("id", i))),
                     "title": str(row[field] or ""),
                     "content": str(row.get("content") or row[field] or ""),
                     "metadata": row, "base_score": 0.0, "source_rank": i + 1}
        try:
            lat = float(row.get("Lat", row.get("lat")))
            lon = float(row.get("Long", row.get("lon")))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                candidate["geometry"] = {"type": "Point", "coordinates": [lon, lat]}
        except (TypeError, ValueError):
            pass
        output.append(candidate)
    return output

def spatial_case(request):
    return {"question": request.question, "source_file": request.source_file, "reference_name": request.reference_name,
            "input_coords": [p.model_dump() for p in request.input_coords]}

def rank(method, question, rows, field, top_k, seed):
    if not isinstance(rows, list) or any(not isinstance(row, dict) or field not in row for row in rows):
        raise ValueError(f"Expected records containing {field!r}.")
    if method == "BM25":
        path = Path(__file__).parent / "BM25/mapqa/reproduce_mapqa_bm25.py"
        bm25 = run_path(str(path))["BM25"]
        order = bm25([str(row[field] or "") for row in rows]).rank(question)
    elif method == "Random":
        order = list(range(len(rows)))
        Random(seed).shuffle(order)
    else:
        raise ValueError(f"Unsupported ranking method: {method}")
    return [rows[index] for index in order[:top_k]]




class AlgorithmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    region: str | None = None
    top_k: int | None = Field(default=None, gt=0)
    filters: list[dict] | None = None
    records: list[dict] | None = None
    source_ref: dict | None = None
    other: dict = Field(default_factory=dict)


class SourceReference(BaseModel):
    """Common provenance envelope; adapters may add capability-specific fields."""

    model_config = ConfigDict(extra="allow")

    dataset: str = Field(min_length=1)


class AlgorithmResult(BaseModel):
    answer: Any = None
    candidates: list[Any] | None = None
    records: list[dict] | None = None
    evidence: Any = None
    source_ref: SourceReference


class AlgorithmError(BaseModel):
    code: int
    detail: Any


class AlgorithmResponse(BaseModel):
    algorithm: str
    status: Literal["ok", "error"]
    result: AlgorithmResult | None = None
    error: AlgorithmError | None = None
    other: dict = Field(default_factory=dict)


# Each adapter accepts the shared envelope, but only fields with defined
# behavior for that method. Reject unsupported fields instead of silently
# dropping caller intent during request normalization.
SUPPORTED_COMMON_FIELDS = {
    "BM25": {"question", "dataset", "top_k", "filters", "records", "source_ref"},
    "DPR": {"question", "dataset", "top_k", "filters", "records", "source_ref"},
    "GeoAgenticRAG": {"question", "dataset", "region", "top_k", "filters", "records", "source_ref"},
    "GeoGraphRAG": {"question", "dataset", "top_k"},
    "GeoQA2": {"question", "dataset"},
    "MapQA-OSM": {"question", "dataset", "top_k"},
    "QTroute": {"question", "dataset", "region"},
    "Random": {"question", "dataset", "top_k", "filters", "records", "source_ref"},
    "SpatialRAG": {"question", "dataset", "top_k"},
    "dataset": {"question", "dataset", "region", "filters"},
}
SUPPORTED_OTHER_FIELDS = {
    "BM25": {"text_field"},
    "DPR": {"text_field", "encoder"},
    "GeoAgenticRAG": {"text_field"},
    "GeoGraphRAG": {"max_steps", "generate_code", "environment", "language",
                    "input_data", "output_data"},
    "GeoQA2": {"mode"},
    "MapQA-OSM": {"input_coords", "source_file", "reference_name"},
    "QTroute": {"ablation"},
    "Random": {"text_field", "seed"},
    "SpatialRAG": {"input_coords", "source_file", "reference_name", "spatial", "semantic"},
    "dataset": {"capability", "fields", "offset", "limit", "operation", "parameters"},
}


def run_endpoint(app, algorithm):
    """Expose one algorithm through the shared HTTP envelope."""
    if algorithm not in SUPPORTED_COMMON_FIELDS:
        raise ValueError(f"No common request contract is registered for {algorithm!r}.")

    def failure(code, detail, headers=None):
        body = AlgorithmResponse(algorithm=algorithm, status="error",
                                 error=AlgorithmError(code=code, detail=detail))
        return JSONResponse(body.model_dump(mode="json"), status_code=code, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        if request.url.path.rstrip("/") not in {"/run", "/run/stream"}:
            return await request_validation_exception_handler(request, exc)
        return failure(422, [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()])

    def register(operation):
        request_type = get_type_hints(operation)["request"]
        common = AlgorithmRequest.model_fields.keys() - {"other"}
        private = request_type.model_fields.keys() - common

        accepts_progress = "on_event" in inspect.signature(operation).parameters

        def invoke(request: AlgorithmRequest, on_event=None):
            try:
                accepted_common = set(SUPPORTED_COMMON_FIELDS[algorithm])
                if algorithm == "dataset":
                    capability = request.other.get("capability", "records")
                    operation_name = request.other.get("operation", "describe")
                    accepted_common = {"question", "dataset"}
                    if capability == "records":
                        accepted_common.add("filters")
                    if capability == "qtroute_qa" and operation_name == "answer":
                        accepted_common.add("region")
                supplied_common = request.model_fields_set.intersection(
                    AlgorithmRequest.model_fields.keys() - {"other"}
                )
                unsupported_common = supplied_common - accepted_common
                if unsupported_common:
                    raise HTTPException(422, f"Unsupported common fields for {algorithm}: "
                                             f"{', '.join(sorted(unsupported_common))}.")
                unknown = request.other.keys() - SUPPORTED_OTHER_FIELDS[algorithm]
                if unknown:
                    raise HTTPException(422, f"Unsupported other fields: {', '.join(sorted(unknown))}")
                params = {key: value for key, value in request.model_dump(exclude_none=True, exclude={"other"}).items()
                          if key in request_type.model_fields}
                args = request_type.model_validate({**params, **request.other})
                output = dict(operation(args, on_event=on_event) if accepts_progress else operation(args))
                output.pop("algorithm", None)
                source_ref = output.get("source_ref")
                if not isinstance(source_ref, dict) or source_ref.get("dataset") != request.dataset:
                    raise HTTPException(
                        502,
                        "Algorithm result source_ref must be an object identifying the requested dataset.",
                    )
                if "candidates" not in output and isinstance(output.get("ranked"), list):
                    output["candidates"] = output.pop("ranked")
                result = {key: output.pop(key) for key in AlgorithmResult.model_fields if key in output}
                return AlgorithmResponse(algorithm=algorithm, status="ok", result=AlgorithmResult(**result),
                                         other=output)
            except ValidationError as exc:
                return failure(422, [{"loc": (("other",) if e["loc"][0] in private else ()) + e["loc"],
                                      "msg": e["msg"]} for e in exc.errors()])
            except HTTPException as exc:
                return failure(exc.status_code, jsonable_encoder(exc.detail), exc.headers)
            except Exception:
                logging.getLogger(__name__).exception("%s algorithm failed", algorithm)
                return failure(500, "Algorithm execution failed.")

        invoke.__doc__ = (
            f"Supported common fields: {', '.join(sorted(SUPPORTED_COMMON_FIELDS[algorithm]))}. "
            f"Supported other fields: {', '.join(sorted(SUPPORTED_OTHER_FIELDS[algorithm])) or 'none'}."
        )
        app.post("/run", response_model=AlgorithmResponse,
                 responses={code: {"model": AlgorithmResponse} for code in (422, 500, 502, 503)})(invoke)

        if algorithm != "dataset":
            async def stream_run(request: AlgorithmRequest):
                run_id = str(uuid.uuid4())
                progress_events: Queue = Queue()

                def event(name, data):
                    return "data: " + json.dumps(
                        {"event": name, "data": data}, ensure_ascii=False, default=str
                    ) + "\n\n"

                def publish_progress(item):
                    if not isinstance(item, dict):
                        return
                    name = str(item.get("event", "progress"))
                    if name in {"done", "result", "error"}:
                        name = {"done": "query_done", "result": "query_result", "error": "query_error"}[name]
                    data = dict(item.get("data") or {})
                    data.setdefault("run_id", run_id)
                    data.setdefault("algorithm", algorithm)
                    data.setdefault("dataset", request.dataset)
                    progress_events.put((name, data))

                async def events():
                    started = time.monotonic()
                    yield event("started", {
                        "run_id": run_id,
                        "algorithm": algorithm,
                        "dataset": request.dataset,
                    })

                    yield event("stage", {"run_id": run_id, "algorithm": algorithm,
                                           "dataset": request.dataset, "stage": "algorithm_execution",
                                           "state": "started"})
                    task = asyncio.create_task(asyncio.to_thread(invoke, request, publish_progress))
                    last_heartbeat = started
                    while not task.done() or not progress_events.empty():
                        try:
                            name, data = progress_events.get_nowait()
                            yield event(name, data)
                            continue
                        except Empty:
                            if task.done():
                                break
                            await asyncio.sleep(0.05)
                        now = time.monotonic()
                        if now - last_heartbeat >= 15:
                            yield event("heartbeat", {
                                "run_id": run_id,
                                "state": "running",
                                "elapsed_seconds": round(now - started, 1),
                            })
                            last_heartbeat = now

                    try:
                        response = task.result()
                    except Exception:
                        logging.getLogger(__name__).exception("%s SSE execution failed", algorithm)
                        response = failure(500, "Algorithm execution failed.")

                    if isinstance(response, JSONResponse):
                        http_status = response.status_code
                        payload = json.loads(response.body)
                    else:
                        http_status = 200
                        payload = jsonable_encoder(response)

                    succeeded = http_status < 400 and payload.get("status") == "ok"
                    if succeeded:
                        yield event("stage", {"run_id": run_id, "algorithm": algorithm,
                                               "dataset": request.dataset, "stage": "algorithm_execution",
                                               "state": "completed"})
                        yield event("result", {"run_id": run_id, "response": payload})
                    else:
                        yield event("stage", {"run_id": run_id, "algorithm": algorithm,
                                               "dataset": request.dataset, "stage": "algorithm_execution",
                                               "state": "failed"})
                        yield event("error", {
                            "run_id": run_id,
                            "http_status": http_status,
                            "response": payload,
                        })
                    yield event("done", {
                        "run_id": run_id,
                        "status": "ok" if succeeded else "error",
                        "http_status": http_status,
                        "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                    })

                return StreamingResponse(
                    events(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            app.post("/run/stream")(stream_run)
        return operation
    return register
