"""
FastAPI Server — Smart City Tree-RAG

Endpoints:
- POST /api/v1/ingest           上传文件 → 摄入描述树
- GET  /api/v1/ingest/files    文件列表
- GET  /api/v1/stats           系统统计
- POST /api/v1/query           查询 (非流式)
- POST /api/v1/query/stream    查询 (SSE 流式)
- GET  /api/v1/tree/description 描述树结构
- DELETE /api/v1/ingest/{file} 删除文件
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Literal

# 加载 .env
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ICDM_ROOT = Path(__file__).resolve().parents[2]
env_path = Path(os.getenv("CITY_ENV_FILE", str(PROJECT_ROOT / ".env.local")))
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            if os.getenv("CITY_LLM_PROVIDER", "longcat").strip().lower() == "local-jev" and key.strip().startswith("LONGCAT_"):
                continue
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

DATA_DIR = Path(os.getenv("CITY_DATA_DIR", str(PROJECT_ROOT / "runtime")))

# 设置路径
sys.path.insert(0, str(ICDM_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "mst-rag"))

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from ..token_budget import count_payload_tokens

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ─── App ──────────────────────────────────────────
app = FastAPI(title="Smart City Tree-RAG", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── State ────────────────────────────────────────
description_tree = None
orchestrator = None
dataset_trees: dict[str, object] = {}
dataset_orchestrators: dict[str, object] = {}
file_registry: dict[str, dict] = {}  # file_id → {name, path, status, node_count, tree}


# ─── Models ───────────────────────────────────────
class QueryAblation(BaseModel):
    """Per-request ablation controls that change the real query execution."""
    model_config = ConfigDict(extra="forbid")

    remove: list[Literal["reranker", "dynamic_addition", "jev", "pruning"]] = Field(
        default_factory=list, max_length=4
    )

    @field_validator("remove")
    @classmethod
    def unique_components(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("ablation.remove cannot contain duplicate components")
        return values


class QueryRequest(BaseModel):
    query: str
    scenario: Optional[dict] = None
    mode: Literal["fast", "report"] = "report"
    dataset_id: Literal["mapqa", "tourismqa", "singapore"] = "mapqa"
    region: Optional[str] = None
    answer_format: Literal["text", "ranked_pois"] = "text"
    ablation: QueryAblation = Field(default_factory=QueryAblation)


# ─── Startup ──────────────────────────────────────
@app.on_event("startup")
async def startup():
    global description_tree, orchestrator, dataset_trees, dataset_orchestrators

    # 确保绝对路径工作目录
    os.chdir(ICDM_ROOT)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from smart_city_agentic_tree_rag.agent.orchestrator import Orchestrator
    from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
    from smart_city_agentic_tree_rag.tools.table_tool import TableTool
    from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
    from smart_city_agentic_tree_rag.tools.document_tool import DocumentTool
    from smart_city_agentic_tree_rag.tools.vision_tool import VisionTool
    from smart_city_agentic_tree_rag.tools.tabicl_tool import TabICLTool
    from smart_city_agentic_tree_rag.embedding import EmbeddingService

    # One explicitly selected provider; initialization errors must not switch
    # to another vendor or a heuristic planner. Local JEV generation shares
    # the already loaded decision model, so it is initialized before its chat
    # adapter and is never duplicated in memory.
    if os.getenv("CITY_LLM_PROVIDER", "longcat").strip().lower() == "local-jev":
        jev_tree_decider = _load_jev_tree_decider()
        llm = _load_configured_llm(jev_tree_decider)
    else:
        llm = _load_configured_llm()
        jev_tree_decider = _load_jev_tree_decider()

    # 多模态
    vision_client = None
    vision_api_key = os.getenv("VISION_API_KEY", "").strip()
    vision_base_url = os.getenv("VISION_BASE_URL", "").strip()
    if vision_api_key:
        if not vision_base_url:
            raise RuntimeError("VISION_API_KEY is set but VISION_BASE_URL is empty.")
        from openai import OpenAI
        vision_client = OpenAI(
            base_url=vision_base_url,
            api_key=vision_api_key,
        )

    # Embedding (BGE, 不用 hash)
    embedding_service = EmbeddingService(method="bge")
    embedding_backend = embedding_service.service
    if embedding_backend is None or getattr(embedding_backend, "_model", None) is None:
        raise RuntimeError(
            "BGE embedding failed to load; refusing to start query service with hash vectors."
        )
    logger.info(
        "Embedding backend ready: %s (dim=%s)",
        type(embedding_backend).__name__, embedding_service.dim,
    )

    # Cross-Encoder Reranker (strictly required)
    from smart_city_agentic_tree_rag.retrieval.reranker import CrossEncoderReranker
    reranker_model = os.getenv(
        "CITY_RERANKER_MODEL",
        "",
    ).strip()
    if not reranker_model:
        raise RuntimeError("CITY_RERANKER_MODEL must name the required cross-encoder model.")
    reranker = CrossEncoderReranker(
        model_name=os.getenv("CITY_RERANKER_BACKEND", "local").strip().casefold(),
        model_path=reranker_model,
        llm_client=llm,
    )
    reranker.ensure_ready()
    logger.info("Required city cross-encoder ready: %s", reranker_model)

    # Description Tree (绝对路径持久化 + 精排)
    db_path = os.getenv("TREE_DB_PATH", str(DATA_DIR / "description_tree.db"))
    index_dir = os.getenv("TREE_INDEX_DIR", str(DATA_DIR / "indices"))
    description_tree = DescriptionTree(
        db_path=db_path,
        index_dir=index_dir,
        embedding_service=embedding_service,
        llm_client=llm,
        reranker=reranker,
    )

    # 启动时加载已有索引
    description_tree.load()
    logger.info(f"Loaded existing indices: {description_tree.index_registry.stats}")

    # Tools
    tool_registry = ToolRegistry()
    tool_registry.register(TableTool())
    tool_registry.register(GeoTool(embedding_service=embedding_service))
    tool_registry.register(DocumentTool(llm))
    tool_registry.register(VisionTool(vision_client=vision_client))
    tool_registry.register(TabICLTool())
    if os.getenv("CITY_GEOSPARQL_ENABLED", "0") == "1":
        from ..tools.geosparql_tool import GeoSPARQLTool
        tool_registry.register(GeoSPARQLTool(
            endpoint=os.environ["CITY_GEOSPARQL_ENDPOINT"],
            timeout=float(os.getenv("CITY_GEOSPARQL_TIMEOUT_SECONDS", "60")),
        ))

    # Orchestrator
    orchestrator = Orchestrator(
        description_tree=description_tree,
        tool_registry=tool_registry,
        llm_client=llm,
        embedding_service=embedding_service,
        jev_tree_decider=jev_tree_decider,
        max_rounds=3,
        max_parallel_nodes=int(os.getenv(
            "CITY_MAX_PARALLEL_NODES", os.getenv("CITY_JEV_PARALLEL_INSTANCES", "3")
        )),
    )

    # Keep each dataset's Description Tree, DuckDB file, and vector indices
    # isolated while sharing the already loaded model/tool services.
    dataset_trees = {"mapqa": description_tree}
    dataset_orchestrators = {"mapqa": orchestrator}
    tourismqa_dir_value = os.getenv("CITY_TOURISMQA_DATA_DIR", "").strip()
    if tourismqa_dir_value:
        tourismqa_dir = Path(tourismqa_dir_value).resolve()
        mapqa_db = Path(db_path).resolve()
        mapqa_index = Path(index_dir).resolve()
        tourismqa_dir.mkdir(parents=True, exist_ok=True)
        tourismqa_db = (tourismqa_dir / "description_tree.db").resolve()
        tourismqa_index = (tourismqa_dir / "indices").resolve()
        if tourismqa_db == mapqa_db or tourismqa_index == mapqa_index:
            raise RuntimeError("TourismQA and MapQA must use separate tree databases and vector indices.")
        tourismqa_tree = DescriptionTree(
            db_path=str(tourismqa_db),
            index_dir=str(tourismqa_index),
            embedding_service=embedding_service,
            llm_client=llm,
            reranker=reranker,
        )
        tourismqa_manifest = tourismqa_index / "index_registry.json"
        if tourismqa_manifest.is_file():
            tourismqa_tree.load()
        elif tourismqa_tree.store.count_nodes() == 0:
            logger.info("TourismQA Description Tree is isolated and empty; it is ready for ingestion.")
        else:
            raise RuntimeError(
                "TourismQA tree has stored nodes but no persisted vector-index manifest; refusing partial load."
            )
        dataset_trees["tourismqa"] = tourismqa_tree
        dataset_orchestrators["tourismqa"] = Orchestrator(
            description_tree=tourismqa_tree,
            tool_registry=tool_registry,
            llm_client=llm,
            embedding_service=embedding_service,
            jev_tree_decider=jev_tree_decider,
            max_rounds=3,
            max_parallel_nodes=int(os.getenv(
                "CITY_MAX_PARALLEL_NODES", os.getenv("CITY_JEV_PARALLEL_INSTANCES", "3")
            )),
        )
        from ..tourismqa_adapter import install_tourismqa_adapter
        install_tourismqa_adapter(dataset_orchestrators["tourismqa"], tool_registry)
        logger.info("Loaded isolated TourismQA Description Tree: %s", tourismqa_tree.index_registry.stats)

    singapore_dir_value = os.getenv("CITY_SINGAPORE_DATA_DIR", "").strip()
    if singapore_dir_value:
        singapore_dir = Path(singapore_dir_value).resolve()
        singapore_db = (singapore_dir / "description_tree.db").resolve()
        singapore_index = (singapore_dir / "indices").resolve()
        existing_dbs = {Path(os.getenv("TREE_DB_PATH", str(DATA_DIR / "description_tree.db"))).resolve()}
        existing_indexes = {Path(os.getenv("TREE_INDEX_DIR", str(DATA_DIR / "indices"))).resolve()}
        tourismqa_dir = os.getenv("CITY_TOURISMQA_DATA_DIR", "").strip()
        if tourismqa_dir:
            existing_dbs.add((Path(tourismqa_dir).resolve() / "description_tree.db").resolve())
            existing_indexes.add((Path(tourismqa_dir).resolve() / "indices").resolve())
        if singapore_db in existing_dbs or singapore_index in existing_indexes:
            raise RuntimeError("Singapore must use a separate tree database and vector indices.")
        singapore_tree = DescriptionTree(
            db_path=str(singapore_db),
            index_dir=str(singapore_index),
            embedding_service=embedding_service,
            llm_client=llm,
            reranker=reranker,
        )
        singapore_manifest = singapore_index / "index_registry.json"
        if not singapore_manifest.is_file():
            raise RuntimeError("Singapore Description Tree has no persisted vector-index manifest.")
        singapore_tree.load()
        dataset_trees["singapore"] = singapore_tree
        dataset_orchestrators["singapore"] = Orchestrator(
            description_tree=singapore_tree,
            tool_registry=tool_registry,
            llm_client=llm,
            embedding_service=embedding_service,
            jev_tree_decider=jev_tree_decider,
            max_rounds=3,
            max_parallel_nodes=int(os.getenv(
                "CITY_MAX_PARALLEL_NODES", os.getenv("CITY_JEV_PARALLEL_INSTANCES", "3")
            )),
        )
        logger.info("Loaded isolated Singapore Description Tree: %s", singapore_tree.index_registry.stats)

    logger.info("Server initialized with dataset runtimes: %s", sorted(dataset_trees))


def get_dataset_tree(dataset_id: str):
    tree = dataset_trees.get(dataset_id)
    if tree is None:
        raise HTTPException(404, f"Dataset runtime is not configured: {dataset_id}")
    return tree


def get_dataset_orchestrator(dataset_id: str):
    selected = dataset_orchestrators.get(dataset_id)
    if selected is None:
        raise HTTPException(404, f"Dataset runtime is not configured: {dataset_id}")
    return selected


def get_dataset_data_dir(dataset_id: str) -> Path:
    if dataset_id == "mapqa":
        return DATA_DIR
    if dataset_id == "tourismqa":
        configured = os.getenv("CITY_TOURISMQA_DATA_DIR", "").strip()
        if configured:
            return Path(configured).resolve()
    if dataset_id == "singapore":
        configured = os.getenv("CITY_SINGAPORE_DATA_DIR", "").strip()
        if configured:
            return Path(configured).resolve()
    raise HTTPException(404, f"Dataset runtime is not configured: {dataset_id}")


def run_dataset_query(selected_orchestrator, request: QueryRequest, on_event=None, query_id=""):
    """Run a query with dataset-scoped region context inside its worker thread."""
    from smart_city_agentic_tree_rag.llm_mode import (
        ANSWER_FORMAT, DATASET_REGION, QUERY_ID, QUERY_USAGE, QueryUsageLedger,
    )
    # Region is an explicit request scope for every dataset. Preserve the
    # configured context only when the caller leaves it unset.
    region = request.region or DATASET_REGION.get()
    token = DATASET_REGION.set(str(region or ""))
    answer_format_token = ANSWER_FORMAT.set(request.answer_format)
    query_id_token = QUERY_ID.set(str(query_id or ""))
    usage_ledger = QueryUsageLedger()
    usage_token = QUERY_USAGE.set(usage_ledger)
    try:
        result = selected_orchestrator.run(
            request.query, on_event=on_event,
            prediction_scenario=request.scenario,
            mode=request.mode,
            ablation=request.ablation.model_dump(),
        )
        result["llm_usage"] = usage_ledger.snapshot()
        return result
    finally:
        logger.info("Query LLM usage query_id=%s totals=%s", query_id or "untracked",
                    json.dumps(usage_ledger.snapshot(), ensure_ascii=False))
        QUERY_USAGE.reset(usage_token)
        QUERY_ID.reset(query_id_token)
        ANSWER_FORMAT.reset(answer_format_token)
        DATASET_REGION.reset(token)


def _load_configured_llm(jev_tree_decider=None):
    provider = os.getenv("CITY_LLM_PROVIDER", "longcat").strip().lower()
    if provider == "local-jev":
        if jev_tree_decider is None or not getattr(jev_tree_decider, "models", None):
            raise RuntimeError("local-jev requires the in-process JEVTreeDecider instance.")
        from smart_city_agentic_tree_rag.agent.jev_model import JEVChatModel
        return JEVChatModel(jev_tree_decider.models[0])
    timeout_raw = os.getenv("CITY_LLM_TIMEOUT_SECONDS", "90").strip().lower()
    timeout_seconds = None if timeout_raw in {"none", "unlimited"} else float(timeout_raw)
    if timeout_seconds is not None and not 1 <= timeout_seconds <= 600:
        raise ValueError("CITY_LLM_TIMEOUT_SECONDS must be between 1 and 600, or 'none'.")
    max_retries = int(os.getenv("CITY_LLM_MAX_RETRIES", "2"))
    if not 0 <= max_retries <= 5:
        raise ValueError("CITY_LLM_MAX_RETRIES must be between 0 and 5.")
    if provider == "longcat":
        api_key = os.getenv("LONGCAT_API_KEY", "").strip()
        base_url = os.getenv("LONGCAT_BASE_URL", "").strip()
        model = os.getenv("LONGCAT_MODEL", "").strip()
        if not api_key or not base_url or not model:
            raise RuntimeError("LongCat requires LONGCAT_API_KEY, LONGCAT_BASE_URL and LONGCAT_MODEL.")
        from langchain_openai import ChatOpenAI
        import httpx

        def log_longcat_request(request):
            if request.method == "POST":
                from ..llm_mode import current_query_id, record_current_llm_request
                body = request.content.decode("utf-8")
                body_tokens = count_payload_tokens(body, envelope_tokens=256)
                max_request_tokens = int(os.getenv("CITY_LONGCAT_MAX_REQUEST_TOKENS", "50000"))
                if max_request_tokens < 1024:
                    raise ValueError("CITY_LONGCAT_MAX_REQUEST_TOKENS must be at least 1024.")
                query_id = current_query_id()
                record_current_llm_request()
                logger.info("LongCat outbound query_id=%s estimated_body_tokens=%d limit_tokens=%d",
                            query_id or "untracked", body_tokens, max_request_tokens)
                if body_tokens > max_request_tokens:
                    # Last-line invariant: never transmit an over-budget request.
                    # Call sites must compact semantically before reaching this
                    # hook; this is not a truncation or fallback path.
                    raise ValueError(
                        f"LongCat request preflight rejected an estimated {body_tokens} tokens "
                        f"(limit {max_request_tokens}); "
                        "semantic compaction is required before sending."
                    )

        def log_longcat_usage(response):
            if response.is_success and "application/json" in response.headers.get("content-type", ""):
                try:
                    response.read()
                    usage = response.json().get("usage")
                except (ValueError, AttributeError):
                    return
                if isinstance(usage, dict):
                    from ..llm_mode import current_query_id, record_current_llm_usage
                    query_id = current_query_id()
                    record_current_llm_usage(usage)
                    logger.info("LongCat usage query_id=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                                query_id or "untracked",
                                usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                usage.get("total_tokens"))

        llm = ChatOpenAI(
            model=model, api_key=api_key, base_url=base_url,
            temperature=0.0, max_tokens=4096,
            http_client=httpx.Client(event_hooks={
                "request": [log_longcat_request], "response": [log_longcat_usage],
            }),
            timeout=timeout_seconds, max_retries=max_retries,
        )
    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        model = os.getenv("ANTHROPIC_MODEL", "").strip()
        if not api_key or not model:
            raise RuntimeError("Anthropic requires ANTHROPIC_API_KEY and ANTHROPIC_MODEL.")
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(
            model=model, api_key=api_key, temperature=0.0, max_tokens=4096,
            timeout=timeout_seconds, max_retries=max_retries,
        )
    else:
        raise ValueError(f"Unsupported CITY_LLM_PROVIDER: {provider!r}.")
    logger.info(
        "Configured LLM provider ready: %s (timeout=%s, retries=%s, max_concurrent=%s)",
        provider, "unlimited" if timeout_seconds is None else f"{timeout_seconds}s", max_retries,
        os.getenv("CITY_LLM_MAX_CONCURRENT_REQUESTS", "3"),
    )
    return llm


def _load_jev_tree_decider():
    """Load parallel local Qwen3.5-0.8B instances for JEV decisions."""
    if os.getenv("CITY_JEV_TREE_DECISIONS_ENABLED", "1").strip().lower() not in {"1", "true", "yes"}:
        raise RuntimeError("JEV Query Tree decisions are mandatory; disabling JEV is prohibited.")
    endpoints = os.getenv("CITY_JEV_ENDPOINTS", "").strip()
    if endpoints:
        from smart_city_agentic_tree_rag.agent.jev_rpc import remote_decider
        decider = remote_decider(endpoints)
        logger.info("Distributed JEV ready: %s (%s remote replicas)", decider.model_id, len(decider.models))
        return decider
    from smart_city_agentic_tree_rag.agent.jev_tree_decider import JEVTreeDecider
    decider = JEVTreeDecider.from_pretrained(
        model_id=os.getenv("CITY_JEV_MODEL", "Qwen/Qwen3.5-0.8B"),
        device_name=os.getenv("CITY_JEV_DEVICE", "cpu"),
    )
    logger.info("JEV model loaded: %s (%s parallel instances)", decider.model_id, len(decider.models))
    return decider


# ─── Ingest ───────────────────────────────────────
import asyncio
import functools

# Thread pool for blocking operations (PDF/MinerU processing)
_ingest_executor = None

def get_ingest_executor():
    global _ingest_executor
    if _ingest_executor is None:
        from concurrent.futures import ThreadPoolExecutor
        _ingest_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")
    return _ingest_executor


@app.post("/api/v1/ingest")
async def ingest_file(file: UploadFile = File(...), dataset_id: str = Form("mapqa")):
    """Upload file → ingest description tree"""
    tree = get_dataset_tree(dataset_id)
    if not file.filename:
        raise HTTPException(400, "No filename")

    file_id = f"file_{uuid.uuid4().hex[:8]}"
    upload_dir = get_dataset_data_dir(dataset_id) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / f"{file_id}_{file.filename}"

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    file_registry[file_id] = {
        "name": file.filename,
        "path": str(file_path),
        "dataset_id": dataset_id,
        "status": "processing",
        "node_count": 0,
    }

    try:
        # Run blocking ingest in thread pool (MinerU can take minutes)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            get_ingest_executor(),
            functools.partial(tree.ingest_file, str(file_path))
        )
        if result:
            tree.save()
            file_registry[file_id]["status"] = "processed"
            file_registry[file_id]["node_count"] = len(result.all_nodes)
            return {
                "file_id": file_id,
                "name": file.filename,
                "nodes": len(result.all_nodes),
                "dataset_id": dataset_id,
                "tree": tree.get_tree_structure(result.root_node.node_id),
            }
        else:
            file_registry[file_id]["status"] = "error"
            raise HTTPException(400, f"No agent for file: {file.filename}")
    except Exception as e:
        file_registry[file_id]["status"] = "error"
        raise HTTPException(500, str(e))


@app.post("/api/v1/ingest/batch")
async def ingest_batch(files: list[UploadFile] = File(...), dataset_id: str = Form("mapqa")):
    """Batch upload files → ingest description tree"""
    tree = get_dataset_tree(dataset_id)
    results = []
    loop = asyncio.get_event_loop()
    executor = get_ingest_executor()

    for file in files:
        if not file.filename:
            raise HTTPException(400, "Every uploaded file must have a filename.")
        file_id = f"file_{uuid.uuid4().hex[:8]}"
        upload_dir = get_dataset_data_dir(dataset_id) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / f"{file_id}_{file.filename}"

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        file_registry[file_id] = {
            "name": file.filename,
            "path": str(file_path),
            "dataset_id": dataset_id,
            "status": "processing",
            "node_count": 0,
        }

        try:
            # Run blocking ingest in thread pool
            result = await loop.run_in_executor(
                executor,
                functools.partial(tree.ingest_file, str(file_path))
            )
            if result:
                tree.save()
                file_registry[file_id]["status"] = "processed"
                file_registry[file_id]["node_count"] = len(result.all_nodes)
                results.append({
                    "file_id": file_id,
                    "name": file.filename,
                    "dataset_id": dataset_id,
                    "nodes": len(result.all_nodes),
                    "status": "ok",
                })
            else:
                file_registry[file_id]["status"] = "error"
                raise HTTPException(400, f"No configured DataAgent for file: {file.filename}")
        except Exception as e:
            file_registry[file_id]["status"] = "error"
            if isinstance(e, HTTPException):
                raise
            raise HTTPException(500, f"Batch ingestion failed for {file.filename}: {e}") from e

    return {"results": results, "total": len(results), "ok": sum(1 for r in results if r["status"] == "ok")}


@app.get("/api/v1/ingest/files")
async def list_files(dataset_id: str = Query("mapqa")):
    """文件列表 — 从数据库读取所有已摄入的源文件，附带描述子树"""
    tree = get_dataset_tree(dataset_id)
    source_files = tree.store.get_distinct_source_files()
    full_tree = tree.get_tree_structure()
    # 按 source_file 组织子树
    file_trees = {}
    for root in full_tree.get("roots", []):
        sf = root.get("source_file", "")
        if sf:
            file_trees.setdefault(sf, []).append(root)
    return {
        "dataset_id": dataset_id,
        "files": [
            {
                "name": Path(f["source_file"]).name,
                "path": f["source_file"],
                "status": "processed",
                "node_count": f["node_count"],
                "tree": file_trees.get(f["source_file"], []),
            }
            for f in source_files
        ]
    }


@app.delete("/api/v1/ingest/{file_id}")
async def delete_file(file_id: str):
    """删除文件"""
    if file_id in file_registry:
        dataset_id = file_registry[file_id].get("dataset_id", "mapqa")
        get_dataset_tree(dataset_id).delete_file(file_registry[file_id]["path"])
        del file_registry[file_id]
        return {"status": "deleted"}
    raise HTTPException(404, "File not found")


# ─── Stats ─────────────────────────────────────────
@app.get("/api/v1/stats")
async def get_stats(dataset_id: str = Query("mapqa")):
    """系统统计 — 全部从数据库读取，不依赖内存状态"""
    tree = get_dataset_tree(dataset_id)
    distinct_files = tree.store.get_distinct_source_files()
    return {
        "dataset_id": dataset_id,
        "total_nodes": tree.store.count_nodes(),
        "total_communities": len(tree.store.get_all_communities()),
        "total_files": len(distinct_files),
        "index_stats": tree.index_registry.stats,
    }


@app.get("/api/v1/datasets")
async def list_datasets():
    """List loaded dataset runtimes and their source files."""
    return {"datasets": [
        {"dataset_id": dataset_id,
         "total_nodes": tree.store.count_nodes(),
         "source_files": [item["source_file"] for item in tree.store.get_distinct_source_files()],
         "index_stats": tree.index_registry.stats}
        for dataset_id, tree in sorted(dataset_trees.items())
    ]}


# ─── Query ─────────────────────────────────────────
from concurrent.futures import ThreadPoolExecutor

_memory_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="query-memory")


def _save_query_memory(db_path, query_id, notes):
    import sqlite3
    from contextlib import closing

    try:
        with closing(sqlite3.connect(str(db_path), timeout=10)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS query_memory_history (
                         query_id TEXT PRIMARY KEY, notes_json TEXT NOT NULL)""")
            conn.execute("INSERT OR REPLACE INTO query_memory_history VALUES (?, ?)",
                         (query_id, json.dumps(notes, ensure_ascii=False)))
    except (OSError, sqlite3.Error):
        logger.exception("Could not persist query memory for %s", query_id)


def _queue_query_memory(tree, query_id, result):
    _memory_writer.submit(_save_query_memory, tree.store.db_path, query_id,
                          result.get("short_term_memory", []))


@app.get("/api/v1/query/{query_id}/memory")
async def read_query_memory(query_id: str, dataset_id: str = Query("mapqa")):
    """Read saved notes for one query. These records are not used for recall."""
    def read():
        import sqlite3
        from contextlib import closing

        path = get_dataset_tree(dataset_id).store.db_path.resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'query_memory_history'").fetchone():
                return None
            return conn.execute("SELECT notes_json FROM query_memory_history WHERE query_id = ?",
                                (query_id,)).fetchone()

    row = await asyncio.to_thread(read)
    if row is None:
        raise HTTPException(404, "Query memory is not yet available.")
    return {"query_id": query_id, "short_term_memory": json.loads(row[0])}


@app.post("/api/v1/query")
async def query(request: QueryRequest):
    """Query (non-streaming)"""
    tree = get_dataset_tree(request.dataset_id)
    selected_orchestrator = get_dataset_orchestrator(request.dataset_id)
    query_id = str(uuid.uuid4())[:12]
    query_dataset_registry[query_id] = request.dataset_id
    def on_event(event):
        if event.get("event") == "tree":
            query_tree_registry[query_id] = event.get("data", {})
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            get_ingest_executor(),
            functools.partial(run_dataset_query, selected_orchestrator, request, on_event, query_id)
        )
    except Exception as exc:
        logger.exception("Query pipeline failed for query_id=%s", query_id)
        raise HTTPException(
            status_code=500,
            detail={
                "component": "query_pipeline",
                "query_id": query_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
            },
        ) from exc
    result["query_id"] = query_id
    result["dataset_id"] = request.dataset_id
    result["region"] = request.region
    query_tree_registry[query_id] = result.get("query_tree", {})
    # Save to history (persistent)
    tree.store.save_query(
        query_id=query_id,
        query_text=request.query,
        answer=result.get("answer", ""),
        evidence_count=result.get("evidence_count", 0),
        rounds=result.get("rounds", 0),
        query_tree=json.dumps(result.get("query_tree", {}), ensure_ascii=False),
    )
    _queue_query_memory(tree, query_id, result)
    return result


@app.post("/api/v1/query/stream")
async def query_stream(request: QueryRequest, include_result: bool = Query(False)):
    """查询 (SSE 流式) — 实时输出每个节点执行进度"""
    import asyncio
    from queue import Queue, Empty

    event_queue = Queue()
    tree = get_dataset_tree(request.dataset_id)
    selected_orchestrator = get_dataset_orchestrator(request.dataset_id)
    query_id = str(uuid.uuid4())[:12]
    query_dataset_registry[query_id] = request.dataset_id
    event_queue.put({"event": "query_started", "data": {
        "query_id": query_id, "dataset_id": request.dataset_id, "region": request.region,
        "mode": request.mode, "question": request.query,
    }})

    def on_event(event):
        """Orchestrator 回调: 把事件放入队列"""
        if event.get("event") == "tree":
            query_tree_registry[query_id] = event.get("data", {})
        elif isinstance(event.get("data"), dict):
            event["data"].setdefault("query_id", query_id)
            event["data"].setdefault("dataset_id", request.dataset_id)
            event["data"].setdefault("region", request.region)
        event_queue.put(event)

    def run_orchestrator():
        """Run orchestrator in background thread"""
        try:
            result = run_dataset_query(selected_orchestrator, request, on_event, query_id)
            result["query_id"] = query_id
            result["dataset_id"] = request.dataset_id
            result["region"] = request.region
            query_tree_registry[query_id] = result.get("query_tree", {})
            # Save to persistent history
            tree.store.save_query(
                query_id=query_id,
                query_text=request.query,
                answer=result.get("answer", ""),
                evidence_count=result.get("evidence_count", 0),
                rounds=result.get("rounds", 0),
                query_tree=json.dumps(result.get("query_tree", {}), ensure_ascii=False),
            )
            _queue_query_memory(tree, query_id, result)
            event_queue.put({"event": "answer", "data": {
                "answer": result.get('answer', ''),
                "query_id": query_id,
            }})
            event_queue.put({"event": "done", "data": {
                "rounds": result.get("rounds", 0),
                "evidence_count": result.get("evidence_count", 0),
                "query_id": query_id,
                "execution_timing": result.get("execution_timing", {}),
            }})
            if include_result:
                event_queue.put({"event": "result", "data": result})
        except Exception as e:
            logger.exception("Streaming query failed for query_id=%s", query_id)
            event_queue.put({"event": "query_stage", "data": {
                "query_id": query_id, "dataset_id": request.dataset_id,
                "stage": "failed", "state": "failed", "message": str(e)[:500],
            }})
            event_queue.put({"event": "error", "data": {"message": str(e)}})
        finally:
            event_queue.put(None)  # End signal

    async def event_generator():
        # 在后台线程启动 orchestrator
        import threading
        t = threading.Thread(target=run_orchestrator, daemon=True)
        t.start()

        # 从队列中读取事件并 yield
        while True:
            try:
                event = event_queue.get_nowait()
            except Empty:
                await asyncio.sleep(0.05)
                continue

            if event is None:
                break

            # Tool results may contain backend-native scalar/container values
            # (for example NumPy values from spatial tools). Keep the SSE
            # stream alive through the final `result` event so CLI clients can
            # persist the completed query artifact instead of mistaking a
            # successful answer for a truncated stream.
            yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Tree ──────────────────────────────────────────
@app.get("/api/v1/tree/description")
async def get_description_tree(dataset_id: str = Query("mapqa")):
    """描述树结构"""
    return get_dataset_tree(dataset_id).get_tree_structure()


# ─── Query Tree (in-memory) ────────────────────────
query_tree_registry: dict[str, dict] = {}  # query_id → query tree structure
query_dataset_registry: dict[str, str] = {}  # query_id → dataset id


@app.get("/api/v1/tree/query/{query_id}")
async def get_query_tree(query_id: str, dataset_id: Optional[str] = Query(None)):
    """Query tree structure (try memory first, then DB)"""
    if query_id in query_tree_registry:
        return query_tree_registry[query_id]
    # Try loading from persistent storage
    selected_id = dataset_id or query_dataset_registry.get(query_id, "mapqa")
    tree_json = get_dataset_tree(selected_id).store.get_query_tree(query_id)
    if tree_json:
        return json.loads(tree_json)
    raise HTTPException(404, f"Query tree not found: {query_id}")


# ─── History ────────────────────────────────────────
@app.get("/api/v1/history")
async def get_history(limit: int = 50, dataset_id: str = Query("mapqa")):
    """Query history list"""
    queries = get_dataset_tree(dataset_id).store.get_queries(limit=limit)
    return {"dataset_id": dataset_id, "queries": queries, "total": len(queries)}


@app.get("/health")
async def health():
    return {
        "status": "ok" if dataset_orchestrators else "starting",
        "datasets": sorted(dataset_orchestrators),
        "planner_provider": os.getenv("CITY_LLM_PROVIDER"),
        "planner_model": os.getenv("LONGCAT_MODEL"),
        "jev_model": os.getenv("CITY_JEV_MODEL"),
        "jev_device": os.getenv("CITY_JEV_DEVICE"),
        "jev_transport": "remote_rpc" if os.getenv("CITY_JEV_ENDPOINTS", "").strip() else "in_process",
        "reranker": os.getenv("CITY_RERANKER_MODEL"),
        "reranker_device": os.getenv("CITY_RERANKER_DEVICE", "auto"),
        "reranker_batch_size": int(os.getenv("CITY_RERANKER_BATCH_SIZE", "1")),
        "jev_instances": int(os.getenv("CITY_JEV_PARALLEL_INSTANCES", "1")),
        "max_parallel_nodes": int(os.getenv("CITY_MAX_PARALLEL_NODES", "2")),
        "geosparql_enabled": bool(orchestrator and orchestrator.main_agent.tool_registry.has_tool("geosparql")),
    }


# ─── Frontend (static files) ────────────────────────
frontend_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
    logger.info(f"Frontend mounted: {frontend_dist}")
else:
    logger.warning(f"Frontend dist not found: {frontend_dist}, run 'npm run build' first")

# ─── Run ───────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("API_PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)

