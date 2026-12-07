"""Capability discovery for datasets with native storage engines."""
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from fastapi import HTTPException

from api_support import post, setting

ROOT = Path(__file__).resolve().parent
QTROUTE_BACKEND_DEFAULT = "http://127.0.0.1:8080"
POSTGIS_TABLES = {
    "mapqa_osm": "mapqa_osm_features_full_20261124",
    "mapqa_spatial": "mapqa_osm_entity_tags_20261124",
}


def _qtroute_backend_url() -> str:
    return os.getenv("QTROUTE_BACKEND_URL", QTROUTE_BACKEND_DEFAULT)


def describe(dataset: str, capability: str) -> dict:
    if capability in POSTGIS_TABLES and dataset in {"mapqa_il", "mapqa_ame"}:
        from postgis_client import db

        table = POSTGIS_TABLES[capability]
        try:
            rows = db.execute_query("SELECT to_regclass(%s) AS relation", (table,))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "Cannot connect to the configured PostGIS dataset.") from exc
        if not rows or rows[0]["relation"] is None:
            raise HTTPException(503, f"Required PostGIS table {table} is missing.")
        return {"dataset": dataset, "capability": capability, "table": table}
    if capability == "sgmkg_workflows" and dataset == "sgmkg":
        graph = Path(os.getenv("GEOGRAPHRAG_GRAPH_DB", ROOT / "GeoGraphRAG/data/sgmkg.db"))
        index = Path(os.getenv("GEOGRAPHRAG_VECTOR_DB", ROOT / "GeoGraphRAG/data/schema_vector.db"))
        if not graph.is_file() or not (index / "chroma.sqlite3").is_file():
            raise HTTPException(503, "The S-GMKG graph or vector index is missing.")
        return {"dataset": dataset, "capability": capability, "graph": graph.name, "index": index.name}
    if capability == "qtroute_qa":
        base = _qtroute_backend_url()
        try:
            with urlopen(base.rstrip("/") + "/api/v1/datasets", timeout=10) as response:
                datasets = json.load(response)["datasets"]
        except (URLError, TimeoutError, ValueError, KeyError) as exc:
            raise HTTPException(502, "Cannot read the QTroute dataset catalog.") from exc
        for item in datasets:
            if item["dataset_id"] == dataset:
                return {"dataset": dataset, "capability": capability}
    if capability == "yago2geo_facts" and dataset == "geoquestions1089":
        setting("GEOQA2_YAGO_ENDPOINT")
        return {"dataset": dataset, "capability": capability, "graph": "YAGO2geo"}
    if capability == "geoqa2_relations" and dataset == "geoquestions1089":
        setting("GEOQA2_CLASSPATH")
        return {"dataset": dataset, "capability": capability, "scope": "question relation detection"}
    raise HTTPException(422, f"Dataset {dataset!r} does not support {capability!r}.")


def require_resource(dataset: str, capability: str) -> dict:
    base = os.getenv("ALGORITHM_DATA_URL")
    if not base:
        return describe(dataset, capability)
    reply = post(base, "/run", {"question": "Describe dataset capability", "dataset": dataset,
                                "other": {"capability": capability}}, contract_errors=True)
    reference = (reply.get("result") or {}).get("source_ref")
    if (reply.get("status") != "ok" or not isinstance(reference, dict)
            or reference.get("dataset") != dataset or reference.get("capability") != capability):
        raise HTTPException(502, "Dataset service did not confirm the requested dataset capability.")
    return reference


def query_qtroute(dataset, question, region, reference, *, ablation=None, on_event=None):
    if on_event is not None:
        from urllib.request import Request as HTTPRequest, urlopen
        from urllib.error import HTTPError

        payload = {"query": question, "dataset_id": dataset, "region": region,
                   "mode": "fast", "ablation": ablation or {}}
        request = HTTPRequest(
            _qtroute_backend_url().rstrip("/") + "/api/v1/query/stream?include_result=true",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        backend_result = None
        backend_error = None
        try:
            with urlopen(request, timeout=600) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        item = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    event_name = str(item.get("event", "progress"))
                    event_data = item.get("data") or {}
                    if event_name == "result":
                        backend_result = event_data
                    elif event_name == "error":
                        backend_error = event_data
                        on_event(item)
                    else:
                        on_event(item)
        except HTTPError as exc:
            detail = exc.read(16384).decode("utf-8", errors="replace")
            raise HTTPException(502, {"stage": "qtroute_stream", "upstream_status": exc.code,
                                      "upstream_message": detail[:800]}) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise HTTPException(502, {"stage": "qtroute_stream", "upstream_error": type(exc).__name__}) from exc

        if not isinstance(backend_result, dict):
            raise HTTPException(502, {"stage": "qtroute_stream",
                                      "upstream_error": backend_error or "QTroute stream ended without a result event."})
        result = backend_result
        if result.get("dataset_id") != dataset:
            raise HTTPException(502, "QTroute returned a different dataset.")
        upstream_ref = result.get("source_ref")
        if not isinstance(upstream_ref, dict):
            evidence_report = result.get("evidence_report")
            evidence_report = evidence_report if isinstance(evidence_report, dict) else {}
            upstream_ref = {
                "query_id": result.get("query_id"),
                "source_files": evidence_report.get("source_files", []),
                "tools_used": evidence_report.get("tools_used", []),
            }
        return {**result, "source_ref": {**reference, "upstream": upstream_ref}}

    try:
        result = post(_qtroute_backend_url(), "/api/v1/query",
                      {"query": question, "dataset_id": dataset, "region": region, "mode": "fast",
                       "ablation": ablation or {}})
    except HTTPException as exc:
        upstream = exc.__cause__
        if not isinstance(upstream, HTTPError):
            raise
        detail = {"stage": "qtroute_query", "upstream_status": upstream.code}
        try:
            body = json.loads(upstream.read(16384)).get("detail")
        except (ValueError, AttributeError):
            body = None
        if isinstance(body, dict):
            detail.update({key: body[key] for key in ("component", "query_id", "error_type")
                           if isinstance(body.get(key), str)})
            message = body.get("message")
            if isinstance(message, str) and message.strip():
                message = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[redacted]", message)
                detail["upstream_message"] = message[:800]
        raise HTTPException(502, detail) from exc
    if result.get("dataset_id") != dataset:
        raise HTTPException(502, "QTroute returned a different dataset.")
    upstream_ref = result.get("source_ref")
    if not isinstance(upstream_ref, dict):
        evidence_report = result.get("evidence_report")
        evidence_report = evidence_report if isinstance(evidence_report, dict) else {}
        upstream_ref = {
            "query_id": result.get("query_id"),
            "source_files": evidence_report.get("source_files", []),
            "tools_used": evidence_report.get("tools_used", []),
        }
    return {**result, "source_ref": {**reference, "upstream": upstream_ref}}
