#!/usr/bin/env python3
"""HTTP front door that starts API workers on demand and stops them when idle.

The gateway itself remains available. Heavy API worker processes are spawned
when the first request arrives and are stopped after SERVICE_IDLE_SECONDS with
no active requests. Clients continue to use ordinary URLs through this gateway.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest, urlopen

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse


MODULES = {
    "data": ("datasets.data_api:app", 18700),
    "bm25": ("BM25.api:app", 18701),
    "dpr": ("DPR.api:app", 18702),
    "geoagenticrag": ("GeoAgenticRAG.api:app", 18703),
    "geographrag": ("GeoGraphRAG.api:app", 18704),
    "mapqa-osm": ("MapQA-OSM.api:app", 18705),
    "qtroute": ("QTroute.api:app", 18706),
    "random": ("Random.api:app", 18707),
    "spatialrag": ("SpatialRAG.api:app", 18708),
    "geoqa2": ("GeoQA2.api:app", 18709),
    "scorer": ("scoring.scoring_api:app", 18710),
}

IDLE_SECONDS = max(0, int(os.getenv("SERVICE_IDLE_SECONDS", "600")))
START_TIMEOUT_SECONDS = max(1, int(os.getenv("SERVICE_START_TIMEOUT_SECONDS", "300")))
REQUEST_TIMEOUT_SECONDS = max(1, int(os.getenv("SERVICE_REQUEST_TIMEOUT_SECONDS", "3600")))
COMMAND_OVERRIDES: dict[str, Any] = {}
ENV_OVERRIDES: dict[str, Any] = {}
try:
    COMMAND_OVERRIDES = json.loads(os.getenv("SERVICE_COMMANDS", "{}"))
    ENV_OVERRIDES = json.loads(os.getenv("SERVICE_ENV", "{}"))
except json.JSONDecodeError as exc:
    raise RuntimeError("SERVICE_COMMANDS and SERVICE_ENV must be valid JSON objects.") from exc
if not isinstance(COMMAND_OVERRIDES, dict) or not isinstance(ENV_OVERRIDES, dict):
    raise RuntimeError("SERVICE_COMMANDS and SERVICE_ENV must be JSON objects.")


@dataclass
class Worker:
    name: str
    module: str
    port: int
    lock: threading.RLock = field(default_factory=threading.RLock)
    process: subprocess.Popen | None = None
    active: int = 0
    last_used: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    startup_error: str | None = None
    launching: bool = False


workers = {name: Worker(name, module, port) for name, (module, port) in MODULES.items()}
app = FastAPI(title="QTroute on-demand API gateway", version="1.0.0")


def _command(worker: Worker) -> list[str]:
    override = COMMAND_OVERRIDES.get(worker.name)
    if isinstance(override, str):
        import shlex
        return shlex.split(override)
    if isinstance(override, list) and override and all(isinstance(part, str) for part in override):
        return override
    return [sys.executable, "-m", "uvicorn", worker.module, "--host", "127.0.0.1",
            "--port", str(worker.port), "--no-access-log"]


def _stop(worker: Worker, *, force: bool = False) -> None:
    process = worker.process
    if process is None:
        return
    if process.poll() is None:
        try:
            if force:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    worker.process = None
    worker.started_at = None


def _ensure_running(worker: Worker) -> None:
    with worker.lock:
        if worker.process is not None and worker.process.poll() is None:
            event = worker.ready
            is_launcher = False
        else:
            _stop(worker, force=True)
            env = os.environ.copy()
            experiment_root = str(Path(__file__).resolve().parents[1])
            algorithms_root = str(Path(__file__).resolve().parent)
            existing_path = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(
                item for item in (experiment_root, algorithms_root, existing_path) if item
            )
            service_env = ENV_OVERRIDES.get(worker.name, {})
            if not isinstance(service_env, dict):
                raise HTTPException(500, f"SERVICE_ENV[{worker.name!r}] must be a JSON object.")
            env.update({str(key): str(value) for key, value in service_env.items()})
            worker.ready = threading.Event()
            worker.startup_error = None
            worker.launching = True
            event = worker.ready
            process = subprocess.Popen(_command(worker), env=env, start_new_session=True)
            worker.process = process
            worker.started_at = time.monotonic()
            worker.last_used = worker.started_at
            is_launcher = True

    if not is_launcher:
        if not event.wait(START_TIMEOUT_SECONDS):
            raise HTTPException(503, f"Service {worker.name!r} did not become ready within {START_TIMEOUT_SECONDS}s.")
        if worker.startup_error:
            raise HTTPException(503, worker.startup_error)
        return

    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    health_url = f"http://127.0.0.1:{worker.port}/health"
    while time.monotonic() < deadline:
        with worker.lock:
            process = worker.process
            if process is None or process.poll() is not None:
                exit_code = process.returncode if process is not None else "stopped"
                worker.startup_error = f"Service {worker.name!r} failed to start (exit={exit_code})."
                _stop(worker, force=True)
                worker.launching = False
                event.set()
                raise HTTPException(503, worker.startup_error)
        try:
            with urlopen(health_url, timeout=1) as response:
                if 200 <= response.status < 500:
                    with worker.lock:
                        worker.launching = False
                    event.set()
                    return
        except (URLError, TimeoutError, OSError):
            time.sleep(0.2)
    with worker.lock:
        worker.startup_error = f"Service {worker.name!r} did not become ready within {START_TIMEOUT_SECONDS}s."
        _stop(worker, force=True)
        worker.launching = False
        event.set()
    raise HTTPException(503, worker.startup_error)


def _acquire(worker: Worker) -> None:
    _ensure_running(worker)
    with worker.lock:
        if worker.process is None or worker.process.poll() is not None:
            raise HTTPException(503, f"Service {worker.name!r} exited during startup.")
        worker.active += 1
        worker.last_used = time.monotonic()


def _release(worker: Worker) -> None:
    with worker.lock:
        worker.active = max(0, worker.active - 1)
        worker.last_used = time.monotonic()


async def _idle_reaper() -> None:
    while True:
        await asyncio.sleep(1)
        if IDLE_SECONDS <= 0:
            continue
        now = time.monotonic()
        for worker in workers.values():
            with worker.lock:
                if (worker.process is not None and worker.process.poll() is None
                        and worker.active == 0 and now - worker.last_used >= IDLE_SECONDS):
                    await asyncio.to_thread(_stop, worker)


@app.on_event("startup")
async def start_reaper() -> None:
    app.state.reaper = asyncio.create_task(_idle_reaper())


@app.on_event("shutdown")
async def stop_workers() -> None:
    task = getattr(app.state, "reaper", None)
    if task is not None:
        task.cancel()
    for worker in workers.values():
        with worker.lock:
            _stop(worker)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"service": "qtroute-on-demand-gateway", "status": "ok",
            "idle_timeout_seconds": IDLE_SECONDS, "workers": len(workers)}


@app.get("/services")
def service_status() -> dict[str, Any]:
    now = time.monotonic()
    services = []
    for worker in workers.values():
        with worker.lock:
            running = worker.process is not None and worker.process.poll() is None
            status = "running" if running and worker.ready.is_set() else "starting" if running else "stopped"
            services.append({"service": worker.name, "status": status,
                             "active_requests": worker.active,
                             "idle_seconds": round(now - worker.last_used, 1) if running else None,
                             "idle_timeout_seconds": IDLE_SECONDS,
                             "url_prefix": f"/v1/{worker.name}"})
    return {"status": "ok", "services": services}


def _upstream_headers(headers) -> dict[str, str]:
    excluded = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                "te", "trailers", "transfer-encoding", "upgrade", "content-encoding"}
    return {key: value for key, value in headers.items() if key.casefold() not in excluded}


async def _proxy(service: str, path: str, request: Request) -> StreamingResponse:
    worker = workers.get(service.casefold())
    if worker is None:
        raise HTTPException(404, f"Unknown service {service!r}. Check GET /services.")
    body = await request.body()
    await asyncio.to_thread(_acquire, worker)
    query = f"?{request.url.query}" if request.url.query else ""
    url = f"http://127.0.0.1:{worker.port}/{path}{query}"
    headers = {key: value for key, value in request.headers.items()
               if key.casefold() not in {"host", "connection", "content-length"}}
    upstream_request = URLRequest(url, data=body if request.method not in {"GET", "HEAD"} else None,
                                  headers=headers, method=request.method)
    try:
        try:
            upstream = await asyncio.to_thread(urlopen, upstream_request, timeout=REQUEST_TIMEOUT_SECONDS)
        except HTTPError as exc:
            upstream = exc
    except (URLError, TimeoutError, OSError) as exc:
        _release(worker)
        raise HTTPException(502, f"Service {worker.name!r} request failed: {type(exc).__name__}.") from exc

    if path in {"docs", "redoc"}:
        try:
            document = upstream.read()
            content_type = upstream.headers.get_content_type()
            if content_type == "text/html":
                html = document.decode("utf-8", errors="replace")
                html = html.replace("url: '/openapi.json'", f"url: '/v1/{worker.name}/openapi.json'")
                html = html.replace('url: "/openapi.json"', f'url: "/v1/{worker.name}/openapi.json"')
                document = html.encode("utf-8")
            response_headers = _upstream_headers(upstream.headers)
            response_headers.pop("content-length", None)
            return Response(document, status_code=upstream.status, headers=response_headers,
                            media_type=content_type)
        finally:
            upstream.close()
            _release(worker)

    async def stream_body():
        try:
            while True:
                reader = getattr(upstream, "read1", upstream.read)
                chunk = await asyncio.to_thread(reader, 65536)
                if not chunk:
                    break
                with worker.lock:
                    worker.last_used = time.monotonic()
                yield chunk
        finally:
            upstream.close()
            _release(worker)

    return StreamingResponse(stream_body(), status_code=upstream.status,
                             headers=_upstream_headers(upstream.headers),
                             media_type=upstream.headers.get_content_type())


@app.api_route("/v1/{service}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_root(service: str, request: Request):
    return await _proxy(service, "", request)


@app.api_route("/v1/{service}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_path(service: str, path: str, request: Request):
    return await _proxy(service, path, request)
