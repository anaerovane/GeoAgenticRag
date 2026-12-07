"""GeoGraphRAG workflow-generation API over the upstream S-GMKG assets.

This follows the public repository's demand -> dense graph -> solution graph
-> modeling solution/code flow. Model calls use the configured local JEV
OpenAI-compatible endpoint; graph nodes and edges always come from S-GMKG.
"""
from __future__ import annotations

from api_support import post, run_endpoint
from dataset_resources import require_resource

import json
import os
import re
import sqlite3
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as HTTPRequest, urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
GRAPH_DB = Path(os.getenv("GEOGRAPHRAG_GRAPH_DB", str(ROOT / "data/sgmkg.db")))
VECTOR_DB = Path(os.getenv("GEOGRAPHRAG_VECTOR_DB", str(ROOT / "data/schema_vector.db")))
JEV_URL = os.getenv("GEOGRAPHRAG_JEV_URL", "http://127.0.0.1:8100/v1/chat/completions")
JEV_MODEL = os.getenv("GEOGRAPHRAG_JEV_MODEL", "jev")


class GeoGraphRequest(BaseModel):
    dataset: str = "sgmkg"
    question: str = Field(min_length=8, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)
    max_steps: int = Field(default=8, ge=1, le=12)
    generate_code: bool = True
    environment: str = "Google Earth Engine"
    language: str = "JavaScript"
    input_data: list[str] = Field(default_factory=list, max_length=5)
    output_data: list[str] = Field(default_factory=list, max_length=3)


app = FastAPI(title="GeoGraphRAG S-GMKG Workflow API", version="1.0.0")


@lru_cache(maxsize=1)
def collection():
    import chromadb
    if not VECTOR_DB.exists():
        raise HTTPException(503, f"GeoGraphRAG vector index is missing: {VECTOR_DB}")
    try:
        return chromadb.PersistentClient(path=str(VECTOR_DB)).get_collection("schema_collection")
    except Exception as exc:
        raise HTTPException(503, "Unable to open the upstream schema_collection vector index.") from exc


@lru_cache(maxsize=1)
def graph():
    if not GRAPH_DB.is_file():
        raise HTTPException(503, f"GeoGraphRAG graph database is missing: {GRAPH_DB}")
    con = sqlite3.connect(f"file:{GRAPH_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    entities = {row["id"]: dict(row) for row in con.execute(
        "SELECT id, entity_type, raw_short_name, short_name FROM schema_entity")}
    adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
    edges: set[tuple[str, str, str]] = set()
    relation_count = 0
    for row in con.execute("SELECT output_entity_id, input_entity_id, relation_type FROM schema_relation"):
        relation_count += 1
        src, dst, relation = str(row[0]), str(row[1]), str(row[2])
        if relation in {"transfer", "invoke"}:
            adjacency[src].append((dst, relation))
            edges.add((src, dst, relation))
    con.close()
    return {"entities": entities, "adjacency": adjacency, "edges": edges,
            "relation_rows": relation_count}


def _content(response: dict) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("JEV response did not contain a chat completion message") from exc
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content).strip()


def llm_json(task: str, *, max_tokens: int = 512, endpoint: str | None = None,
             model: str | None = None, api_key: str | None = None) -> tuple[dict, dict]:
    endpoint = endpoint or JEV_URL
    model = model or JEV_MODEL
    payload = {"model": model, "messages": [{"role": "user", "content": task}],
               "temperature": 0, "max_tokens": max_tokens,
               "response_format": {"type": "json_object"}}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = HTTPRequest(endpoint, data=json.dumps(payload).encode(),
                      headers=headers, method="POST")
    try:
        with urlopen(req, timeout=300) as response:
            raw = json.load(response)
    except HTTPError as exc:
        try:
            detail = exc.read(512).decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise HTTPException(502, f"Configured model endpoint returned HTTP {exc.code}: {detail[:300]}") from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(502, f"Configured JEV request failed: {type(exc).__name__}") from exc
    text = _content(raw)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HTTPException(502, f"JEV returned invalid JSON: {text[:240]}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(502, "JEV JSON response must be an object.")
    usage = raw.get("usage") or {}
    return parsed, {"model": raw.get("model", model),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens")}


def _phrases(value: Any, cap: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out, seen = [], set()
    for item in value:
        phrase = re.sub(r"\s+", " ", str(item)).strip()[:180]
        key = phrase.casefold()
        if phrase and key not in seen:
            seen.add(key)
            out.append(phrase)
        if len(out) >= cap:
            break
    return out


_VERSIONED_SATELLITES = re.compile(
    r"\b(landsat|sentinel|modis|aster|spot|worldview|planet\s*scope)\s*[- ]?\s*(\d+)\b",
    re.IGNORECASE,
)


def _conflicts_with_explicit_version(phrase: str, candidate: str) -> bool:
    """Reject a graph item naming a different numbered satellite than requested."""
    requested = {(name.casefold().replace(" ", ""), number)
                 for name, number in _VERSIONED_SATELLITES.findall(phrase)}
    if not requested:
        return False
    found = {(name.casefold().replace(" ", ""), number)
             for name, number in _VERSIONED_SATELLITES.findall(candidate)}
    return any(family in {item[0] for item in found} and (family, number) not in found
               for family, number in requested)


def identify_demand(request: GeoGraphRequest) -> tuple[dict, list[dict]]:
    prompt = ("Identify only the concrete geospatial modeling demand in the user request. "
              "Do not invent datasets or outputs. Return JSON with keys clarity (explicit, semi_explicit, or implicit), "
              "task (short faithful restatement), inputs (array of named datasets/parameters actually present), "
              "outputs (array of result objects actually requested), and output_type (Vector, Raster, Remote Sensing, "
              "Text, Numerical, or Unknown). If data is not named, say so in clarity/task and leave inputs empty. "
              "No explanation outside JSON.\nRequest: " + request.question)
    parsed, usage = llm_json(prompt, max_tokens=256)
    inputs = request.input_data or _phrases(parsed.get("inputs"), 5)
    outputs = request.output_data or _phrases(parsed.get("outputs"), 3)
    clarity = str(parsed.get("clarity", "implicit")).lower()
    if clarity not in {"explicit", "semi_explicit", "implicit"}:
        clarity = "implicit"
    demand = {"clarity": clarity, "task": str(parsed.get("task", request.question)).strip()[:500],
              "inputs": inputs, "outputs": outputs,
              "output_type": str(parsed.get("output_type", "Unknown"))[:40]}
    if not inputs or not outputs:
        raise HTTPException(422, {"message": "GeoGraphRAG requires identifiable input and output data before graph planning.",
                                  "demand": demand, "model_usage": usage})
    return demand, [usage]


def retrieve_io(phrases: list[str], top_k: int) -> list[list[dict]]:
    coll = collection()
    all_results = []
    for phrase in phrases:
        try:
            result = coll.query(query_texts=[phrase], n_results=min(max(top_k * 6, 12), 60),
                                include=["distances", "metadatas"])
        except Exception as exc:
            raise HTTPException(503, "Chroma could not embed/query the official IO schema index; check the Chroma embedding cache/network.") from exc
        selected, seen = [], set()
        for rank, node_id in enumerate(result["ids"][0]):
            if not str(node_id).startswith("iodata") or node_id in seen:
                continue
            entity = graph()["entities"].get(str(node_id))
            if not entity or entity["entity_type"] != "io_data":
                continue
            candidate_text = f"{entity['short_name']} {entity['raw_short_name'] or ''}"
            if _conflicts_with_explicit_version(phrase, candidate_text):
                continue
            seen.add(node_id)
            selected.append({"id": str(node_id), "name": entity["short_name"],
                             "description": str(entity["raw_short_name"] or "")[:360],
                             "distance": float(result["distances"][0][rank]) if result.get("distances") else None,
                             "rank": len(selected) + 1})
            if len(selected) >= top_k:
                break
        all_results.append(selected)
    return all_results


def retrieve_paths(source_ids: list[str], target_ids: list[str], max_steps: int,
                   max_paths: int = 8) -> list[list[str]]:
    g = graph()
    found: list[list[str]] = []
    targets = set(target_ids)
    for source in source_ids:
        # The paper's valid path shape is IO --transfer--> step --invoke*-->
        # step --transfer--> IO. Never expand intermediate IO nodes. Mark a
        # functional node visited once so dense S-GMKG hubs cannot explode the
        # search queue; BFS still returns shortest routes first.
        queue = deque([(source, [source], 0)])
        visited = {source}
        while queue and len(found) < max_paths:
            node, path, invoke_count = queue.popleft()
            for neighbor, relation in g["adjacency"].get(node, []):
                if relation == "transfer":
                    if node == source and g["entities"].get(neighbor, {}).get("entity_type") == "functional_step":
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append((neighbor, path + [neighbor], 0))
                    elif node != source and neighbor in targets and invoke_count >= 0:
                        found.append(path + [neighbor])
                        if len(found) >= max_paths:
                            break
                elif relation == "invoke" and g["entities"].get(neighbor, {}).get("entity_type") == "functional_step":
                    if len(path) - 1 < max_steps and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor], invoke_count + 1))
        if len(found) >= max_paths:
            break
    # Distinct route IDs only; retrieval order is shortest-first due BFS.
    return list(dict.fromkeys(tuple(path) for path in found)) and [list(p) for p in dict.fromkeys(tuple(p) for p in found)]


def node_label(node_id: str) -> dict:
    entity = graph()["entities"].get(node_id, {})
    description = str(entity.get("raw_short_name") or "")
    return {"id": node_id, "type": entity.get("entity_type"),
            "name": str(entity.get("short_name") or node_id)[:180],
            "description": description[:220],
            "description_truncated": len(description) > 220}


def generate_solution(question: str, demand: dict, paths: list[list[str]], max_steps: int,
                      model_usage: list[dict], nodes: dict) -> tuple[list[list[str]], list[dict]]:
    """Greedy JEV node selection constrained to retrieved official graph routes."""
    selected_paths = []
    # Model selection follows the best-ranked IO path first. Other retrieved
    # dense-graph paths remain visible in the response for inspection; we do
    # not spend a separate model trajectory on every alternative.
    endpoint_pairs = list(dict.fromkeys((path[0], path[-1]) for path in paths))[:1]
    for source, target in endpoint_pairs:
        route_options = [path for path in paths if path[0] == source and path[-1] == target]
        chosen = [source]
        current = source
        visited = {source}
        for _ in range(max_steps + 2):
            if current == target:
                selected_paths.append(chosen)
                break
            options = []
            for path in route_options:
                try:
                    idx = path.index(current)
                except ValueError:
                    continue
                if idx + 1 < len(path) and path[idx + 1] not in visited:
                    candidate = path[idx + 1]
                    if candidate not in [x["id"] for x in options]:
                        options.append(nodes[candidate])
            if not options:
                break
            target_names = [nodes[target]["name"]]
            prompt = ("You are selecting the next node in a geospatial workflow graph. Select exactly one candidate ID. "
                      "Never invent an ID. Prefer a candidate that advances from input data toward the requested output. "
                      "Return JSON {\"next_id\":\"...\"}.\n"
                      f"Task: {question}\nInputs/outputs: {json.dumps(demand, ensure_ascii=False)}\n"
                      f"Current path: {json.dumps([nodes[x] for x in chosen], ensure_ascii=False)}\n"
                      f"Target data: {json.dumps(target_names, ensure_ascii=False)}\n"
                      f"Candidates: {json.dumps(options, ensure_ascii=False)}")
            parsed, usage = llm_json(prompt, max_tokens=96)
            model_usage.append(usage)
            next_id = str(parsed.get("next_id", ""))
            valid = {o["id"] for o in options}
            # Invalid model output triggers one constrained correction attempt.
            if next_id not in valid:
                fix_prompt = ("Select one next_id from this exact candidate list. Return JSON only. "
                              f"Candidates: {json.dumps(options, ensure_ascii=False)}")
                parsed, usage = llm_json(fix_prompt, max_tokens=96)
                model_usage.append(usage)
                next_id = str(parsed.get("next_id", ""))
            if next_id not in valid:
                raise HTTPException(502, "JEV selected a node outside the retrieved S-GMKG edges after correction.")
            chosen.append(next_id)
            visited.add(next_id)
            current = next_id
        # An incomplete, model-selected route is not reported as a solution.
    # Preserve unique completed graph routes only.
    return list(dict.fromkeys(tuple(p) for p in selected_paths)) and [list(p) for p in dict.fromkeys(tuple(p) for p in selected_paths)], model_usage


def describe_solution(question: str, path: list[str], demand: dict, environment: str,
                      language: str, generate_code: bool, usage: list[dict], nodes: dict) -> dict:
    labels = [nodes[node_id] for node_id in path]
    prompt = ("Using the request and supplied S-GMKG entities, write a concise geospatial modeling plan for exactly the requested task. "
              "Do not add unrelated sensors, datasets, operations, or outputs. Do not claim that code was run. "
              "Return JSON with keys solution (an ordered array of steps) and code "
              "(a complete code string if requested, otherwise empty). If graph evidence is insufficient, state that in solution. "
              "Do not fabricate APIs or input assets. Keep solution steps relevant to the user request, even if the graph nodes "
              "contain unrelated descriptions.\n"
              f"Task: {question}\nDemand: {json.dumps(demand, ensure_ascii=False)}\n"
              f"Graph route: {json.dumps(labels, ensure_ascii=False)}\n"
              f"Target environment: {environment}; language: {language}; generate code: {generate_code}.")
    parsed, stats = llm_json(prompt, max_tokens=1800 if generate_code else 600)
    usage.append(stats)
    solution = parsed.get("solution", [])
    if isinstance(solution, str):
        solution = [solution]
    if not isinstance(solution, list):
        solution = []
    code_text = str(parsed.get("code", "")) if generate_code else ""
    if code_text.startswith("```"):
        code_text = re.sub(r"^```(?:javascript|js)?\s*|\s*```$", "", code_text.strip(), flags=re.I)
    def code_looks_executable(value: str) -> bool:
        if not value.strip():
            return False
        if language.lower() in {"javascript", "js"} and "earth engine" in environment.lower():
            return bool(re.search(r"\bee\.", value)
                        and re.search(r"\b(?:var|let|const)\s+[A-Za-z_$][\w$]*", value)
                        and ";" in value)
        return bool(re.search(r"[;{}()]", value) and len(value.splitlines()) > 1)
    def code_is_grounded(value: str) -> bool:
        requested_dates = set(re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", question))
        generated_dates = set(re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", value))
        if generated_dates - requested_dates:
            return False
        has_region = bool(re.search(r"\b(region|area|aoi|county|city|province|state|country|boundary|location)\b", question, re.I))
        if not has_region and re.search(r"ee\.Geometry\.(?:Rectangle|Point|Polygon)|filterBounds\s*\(", value):
            return False
        return True
    if generate_code and (not code_looks_executable(code_text) or not code_is_grounded(code_text)):
        code_prompt = ("The previous code field was empty, plain prose, or introduced unsupported parameters. Produce a concise "
                       "modeling solution AND executable Google Earth Engine JavaScript for exactly the request. "
                       "Return JSON with keys solution (an array of 1-5 steps) and code (JavaScript string). "
                       "The plan and code must describe the same operations. Include valid ee.* operations for the task. "
                       "Use only dates and locations explicitly present in the request. If time and region are absent, do not "
                       "invent them: use the first image from the named collection, omit spatial filters, and state that scope "
                       "in the plan. Do not invent coordinates, dates, region names, or extra datasets. "
                       "Return JSON {\"code\":\"...\"}; escape newlines. Do not claim execution.\n"
                       f"Request: {question}\nDemand: {json.dumps(demand, ensure_ascii=False)}\n"
                       f"Retrieved workflow evidence: {json.dumps(labels, ensure_ascii=False)}")
        code_url = os.getenv("GEOGRAPHRAG_CODEGEN_URL", JEV_URL)
        code_model = os.getenv("GEOGRAPHRAG_CODEGEN_MODEL", JEV_MODEL)
        code_key = os.getenv("GEOGRAPHRAG_CODEGEN_API_KEY")
        key_file = os.getenv("GEOGRAPHRAG_CODEGEN_API_KEY_FILE")
        if not code_key and key_file:
            try:
                code_key = Path(key_file).read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise HTTPException(503, "Configured code-generation key file could not be read.") from exc
        parsed_code, stats = llm_json(code_prompt, max_tokens=1400,
                                      endpoint=code_url, model=code_model,
                                      api_key=code_key)
        usage.append(stats)
        code_text = str(parsed_code.get("code", ""))
        code_plan = parsed_code.get("solution")
        if isinstance(code_plan, list) and code_plan:
            solution = code_plan[:5]
        if code_text.startswith("```"):
            code_text = re.sub(r"^```(?:javascript|js)?\s*|\s*```$", "", code_text.strip(), flags=re.I)
    code_valid = code_looks_executable(code_text) and code_is_grounded(code_text) if generate_code else False
    if generate_code and not code_valid:
        code_text = ""
    return {"solution": [str(step)[:1000] for step in solution[:12]],
            "code": code_text,
            "code_generation_status": ("generated_unexecuted" if code_valid else "model_returned_invalid_code") if generate_code else "not_requested",
            "environment": environment, "language": language,
            "execution_status": "not_executed"}


@app.get("/health")
def health():
    missing = []
    if not os.getenv("ALGORITHM_DATA_URL") and not GRAPH_DB.is_file(): missing.append("GEOGRAPHRAG_GRAPH_DB")
    if not os.getenv("ALGORITHM_DATA_URL") and not (VECTOR_DB / "chroma.sqlite3").is_file(): missing.append("GEOGRAPHRAG_VECTOR_DB")
    return {"algorithm": "GeoGraphRAG", "mode": "S-GMKG geospatial workflow generation",
            "missing_configuration": missing, "jev_url_configured": bool(JEV_URL),
            "graph_db": str(GRAPH_DB), "vector_db": str(VECTOR_DB)}


class WorkflowSearch(BaseModel):
    inputs: list[str] = Field(min_length=1, max_length=5)
    outputs: list[str] = Field(min_length=1, max_length=3)
    top_k: int = Field(ge=1, le=10)
    max_steps: int = Field(ge=1, le=12)


def workflow_evidence(query: WorkflowSearch) -> dict:
    input_matches = retrieve_io(query.inputs, query.top_k)
    output_matches = retrieve_io(query.outputs, query.top_k)
    sources = list(dict.fromkeys(match["id"] for group in input_matches for match in group))
    targets = list(dict.fromkeys(match["id"] for group in output_matches for match in group))
    paths = retrieve_paths(sources, targets, query.max_steps)
    pairs = dict.fromkeys((a, b) for path in paths for a, b in zip(path, path[1:]))
    adjacency = graph()["adjacency"]
    return {
        "input_matches": input_matches, "output_matches": output_matches, "paths": paths,
        "nodes": {node: node_label(node) for node in sorted({n for path in paths for n in path})},
        "edges": [{"source": a, "target": b,
                   "relation": next(rel for dst, rel in adjacency[a] if dst == b)} for a, b in pairs],
        "graph_entities": len(graph()["entities"]), "graph_relations": graph()["relation_rows"],
    }


@run_endpoint(app, "GeoGraphRAG")
def run(request: GeoGraphRequest):
    base = os.getenv("ALGORITHM_DATA_URL")
    reference = require_resource(request.dataset, "sgmkg_workflows")
    demand, usage = identify_demand(request)
    query = WorkflowSearch(inputs=demand["inputs"], outputs=demand["outputs"],
                           top_k=request.top_k, max_steps=request.max_steps)
    if base:
        reply = post(base, "/run", {"dataset": request.dataset, "question": request.question,
                                   "other": {"capability": "sgmkg_workflows", "operation": "workflow_evidence",
                                             "parameters": query.model_dump()}},
                     contract_errors=True)
        result = reply.get("result") or {}
        reference = result.get("source_ref") or {}
        evidence = result.get("evidence")
        if (reply.get("status") != "ok" or reference.get("dataset") != request.dataset
                or reference.get("capability") != "sgmkg_workflows" or not isinstance(evidence, dict)):
            raise HTTPException(502, "Dataset service did not return the requested graph evidence.")
    else:
        evidence = workflow_evidence(query)
    paths, nodes = evidence["paths"], evidence["nodes"]
    edges = evidence["edges"]
    relation_by_pair = {(edge["source"], edge["target"]): edge["relation"] for edge in edges}
    chosen_routes, usage = generate_solution(request.question, demand, paths, request.max_steps, usage, nodes)
    outputs = [
        {"node_ids": route, "nodes": [nodes[node] for node in route],
         "relations": [relation_by_pair[a, b] for a, b in zip(route, route[1:])]}
        for route in chosen_routes[:request.top_k]
    ]
    modeling = describe_solution(request.question, chosen_routes[0], demand, request.environment,
                                 request.language, request.generate_code, usage, nodes) if chosen_routes else None
    return {"source_ref": reference, "demand": demand,
            "input_matches": evidence["input_matches"], "output_matches": evidence["output_matches"],
            "dense_graph": {"nodes": list(nodes.values()), "edges": edges, "complete_paths": len(paths)},
            "solution_graph": outputs, "modeling_solution": modeling, "model_usage": usage,
            "source_refs": {**reference, "graph_entities": evidence["graph_entities"],
                            "graph_relations": evidence["graph_relations"]},
            **({"message": "No complete input-to-output route was found in the retrieved S-GMKG subgraph."}
               if not paths else {})}
