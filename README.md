# GeoAgenticRag

**JEV-driven Geographic Tree-RAG** — adaptive spatial question answering over an inspectable query tree.

A question becomes a **query tree** of small tasks. Each task runs one tool
(SQL / keyword search / reasoning) and returns a result. **JEV**, the branch
controller, then decides what happens next: finish the branch, spawn a
follow-up task, prune the remaining branches, or fail the run. Every
observation is kept in an **evidence tree** — even when its branch is later
pruned — and the final answer cites only that evidence.

```
question ──► planner ──► query tree
                            │  branch result
                            ▼
                     ┌────────────┐   decision   ┌────────────────┐
                     │    JEV     │─────────────►│ QueryTree.apply │
                     └────────────┘              └────────────────┘
                            │  evidence
                            ▼
                     evidence tree ──► answer [e1] [e2] …
```

## Highlights

- **JEV is the centerpiece.** One small model (or any OpenAI-compatible
  endpoint) receives the branch result plus the declared routes and emits one
  constrained JSON decision — `complete | add_child | prune | fail` + a route
  id. See [docs/jev.md](docs/jev.md).
- **Ontology is the semantic backbone.** Record alignment, a grounded domain
  model (concepts / hierarchy / relations / field links) and TriG export with
  axioms strictly separated from evidence power the pipeline: the ontology
  materializes the RDF graph that the GeoSPARQL tool queries. See
  [docs/ontology.md](docs/ontology.md).
- **GeoSPARQL retrieval.** Branches can query the materialized graph through a
  JSON query spec (never raw SPARQL) under a GEOF allowlist — in-process
  rdflib + shapely, or a Jena GeoSPARQL Fuseki endpoint. Spatial functions
  stay disabled until the geometry CRS is verified.
- **Concise prompts.** All six prompts (planner / JEV / SQL / geosparql /
  ontology / answer) live in [`jevrag/prompts.py`](jevrag/prompts.py) — a few
  hundred characters each, no mode-specific variants. Structure is enforced in
  code, not prose.
- **Validated mutations.** Only `QueryTree.apply` writes tree state; it
  rejects unknown routes, unknown actions and out-of-budget nodes.
- **Evidence survives pruning.** Observations are immutable once recorded.
- **No silent fallback.** A failed branch fails the run (`fail` → error
  propagates). Read-only SQL is enforced by a SQLite authorizer.
- **Parallel branches.** Independent branches run concurrently on a thread
  pool (`JEVRAG_MAX_WORKERS`, default 4); tree mutations and events are
  serialized through the single write gate.
- **Offline mode.** `JEVRAG_MOCK=1` runs the whole pipeline with a
  deterministic stand-in — no GPU, no network.

## Quick start

```bash
pip install -e .

# 1. Build a dataset index from CSV/GeoJSON
jevrag index examples/city_poi.csv --out .runtime/data --id demo

# 2a. Ask a question offline (mock models)
JEVRAG_MOCK=1 jevrag query "Which parks are in the West End?"

# 2b. Ask against real models (OpenAI-compatible endpoints)
JEVRAG_PLANNER_URL=http://127.0.0.1:8000/v1 \
JEVRAG_JEV_URL=http://127.0.0.1:8100/v1 \
jevrag query "Which parks are in the West End?"

# 3. Serve the API (and the frontend if built)
jevrag serve --port 8080
curl -X POST http://127.0.0.1:8080/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which parks are in the West End?"}'
```

## HTTP API

| Route | Purpose |
|---|---|
| `GET /health` | readiness + dataset list |
| `GET /api/v1/datasets` | registered dataset ids |
| `POST /api/v1/query` | run one question, return full result |
| `POST /api/v1/query/stream` | same, as server-sent events |
| `GET /api/v1/queries/{id}/artifacts/{name}` | `request / events / query_tree / evidence / result / status` |
| `GET /api/v1/history` | recent queries |

SSE events: `query_started`, `tree`, `node_start`, `node_result`,
`jev_decision`, `evidence`, `answer`, `done`, `error`.

## Frontend

`frontend/` is a React + Vite app (query composer, live query tree, JEV
decision timeline, evidence panel):

```bash
cd frontend && npm install && npm run build   # served at /
```

## Layout

```
jevrag/
  prompts.py     all prompts (planner, JEV, SQL, geosparql, ontology, answer)
  ontology.py    domain model + evidence grounding + TriG export
  geosparql.py   manifest, RDF materialization, spec -> SPARQL, engines
  jev.py         JEV decision contract + client
  tree.py        query tree model; single write gate (QueryTree.apply)
  planner.py     question -> validated tree (with one repair retry)
  retrieval.py   BM25 source index (+ optional cross-encoder rerank)
  tools.py       sql / search / geosparql / none; read-only SQLite + haversine()
  evidence.py    evidence tree + answer synthesis
  orchestrator.py the run loop
  dataset.py     CSV/GeoJSON -> sqlite + profiles + index
  server.py      FastAPI app
  cli.py         jevrag index | query | serve
```

## Configuration

| Env | Default | Meaning |
|---|---|---|
| `JEVRAG_MOCK` | off | deterministic offline models |
| `JEVRAG_PLANNER_URL` / `_MODEL` / `_KEY` | `:8000/v1` / `planner` / `local` | planner LLM |
| `JEVRAG_JEV_URL` / `_MODEL` / `_KEY` | `:8100/v1` / `jev` / `local` | JEV endpoint |
| `JEVRAG_ANSWER_URL` / `_MODEL` | planner's | answer LLM |
| `JEVRAG_RERANK_URL` | — | optional rerank endpoint |
| `JEVRAG_MAX_WORKERS` | `4` | concurrent branch executions |
| `JEVRAG_DATASETS` | `.runtime/data/datasets.json` | dataset registry |
| `JEVRAG_ARTIFACTS` | `.runtime/artifacts` | per-query artifacts |

## License

MIT — see [LICENSE](LICENSE).


## MapQA Illinois component ablation (100-question sample)

Exploratory component study dated 2026-11-10: 50 MapQA-ADJ and 50 MapQA-AME questions. Each metric is averaged over that method's completed cases only; the table shows completed and failed counts out of 100. Values are percentages. This is separate from the four-dataset benchmark comparison.

| Method | Completed | Failed | Recall@1 | Recall@5 | Recall@10 | MRR | NDCG@10 | Hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full system | 93 | 7 | 62.63 | 74.19 | 74.73 | 70.81 | 71.36 | 76.34 |
| Without dynamic append | 89 | 11 | 62.08 | 75.28 | 75.84 | 71.19 | 71.91 | 77.53 |
| Without reranker | 88 | 12 | 66.19 | 76.70 | 77.27 | 73.89 | 74.33 | 78.41 |
| Without pruning | 90 | 10 | 63.61 | 75.56 | 76.11 | 72.06 | 72.63 | 77.78 |
| Without JEV | 89 | 11 | 62.64 | 73.03 | 73.60 | 70.25 | 70.56 | 75.28 |
| Oracle routing | 97 | 3 | 66.24 | 77.32 | 77.84 | 74.08 | 74.61 | 79.38 |
| Seeded random routing | 95 | 5 | 41.32 | 49.47 | 49.47 | 47.52 | 47.57 | 50.53 |
| Paired baseline (base JEV + base reranker) | 93 | 7 | 63.71 | 75.27 | 75.81 | 71.89 | 72.44 | 77.42 |
| Paired trained JEV (trained JEV + base reranker) | 95 | 5 | 64.47 | 74.74 | 75.26 | 72.27 | 72.61 | 76.84 |
| Paired trained reranker (base JEV + trained reranker) | 95 | 5 | 65.53 | 75.79 | 76.32 | 73.32 | 73.66 | 77.89 |
| Paired trained JEV + reranker | 94 | 6 | 64.10 | 75.53 | 76.06 | 72.19 | 72.73 | 77.66 |

Configuration caveat: Paired trained JEV + reranker uses merged trained component checkpoints and `max_replans=0`; Full system uses the GRPO-v2 JEV with the base reranker and `max_replans=1`. Both component weights and replanning configuration differ, so the comparison does not isolate a training effect. Completed-only rates are descriptive; failures are shown separately.
