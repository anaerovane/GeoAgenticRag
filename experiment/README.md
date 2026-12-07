# Unified dataset, algorithm, and scoring APIs

This package adds three HTTP protocols to QTroute's repository: question/data access, algorithm execution, and scoring. The common gateway listens on port `18090` by default and starts each API worker on its first request. Idle workers stop after 600 seconds and start again on the next request. Runtime logs and benchmark JSONL output are written under `experiment/log/`, which is ignored by Git.

The gateway implements real adapters; it does not fabricate query results. A successful response means that the selected adapter ran. A supported HTTP contract does not mean every algorithm can run on every dataset: each method still needs its real data, indexes, model files, or external services. Missing configuration returns an error response.

## Start the gateway

Use Python 3.10 or newer and install the gateway dependencies into the Python environment you intend to use:

```bash
python3 -m pip install -r experiment/requirements.txt
```

Question and candidate data are configured as trusted server-side paths. Copy the examples and change the paths to real data mounted on the server:

```bash
cp experiment/config/question_sources.example.json experiment/config/question_sources.json
cp experiment/config/dataset_sources.example.json experiment/config/dataset_sources.json
```

Then start the gateway:

```bash
export DATASET_QUESTION_SOURCES="$PWD/experiment/config/question_sources.json"
export DATASET_SOURCES="$PWD/experiment/config/dataset_sources.json"
export SERVICE_IDLE_SECONDS=600
./experiment/start_gateway.sh
```

The example files contain placeholders and are not datasets. Register only actual local files and valid field names. For a remote client, set `EXPERIMENT_HOST=0.0.0.0`, publish the port, and use the host's reachable DNS name or IP in the client URL. The service itself does not configure firewall or cloud security-group rules.

Check the gateway and registered services:

```bash
curl -fsS http://127.0.0.1:18090/health
curl -fsS http://127.0.0.1:18090/services
curl -fsS http://127.0.0.1:18090/v1/data/question-datasets
```

The gateway schema is available at `/openapi.json`. Each proxied worker schema is available at `/v1/<service>/openapi.json` (for example `/v1/data/openapi.json`).

## Protocol 1: dataset questions and records

The same data service provides the ordered question bank and read-only structured-record access.

### Discover and page through questions

`GET /v1/data/question-datasets` lists question sets in `DATASET_QUESTION_SOURCES`. `POST /v1/data/questions` retrieves a page:

```bash
curl -fsS -X POST http://127.0.0.1:18090/v1/data/questions \
  -H 'Content-Type: application/json' \
  -d '{
    "dataset": "example_dataset",
    "offset": 0,
    "limit": 10,
    "filters": [{"field":"difficulty","op":"==","value":"Complex"}],
    "fields": ["question_id","dataset","question","difficulty"]
  }'
```

Request fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `dataset` | string, required | Registered question-set ID. |
| `offset` | integer, optional | Zero-based start index; default `0`. |
| `limit` | integer, optional | Page size from 1 to 500; default `10`. |
| `filters` | array, optional | Exact field filter(s): `{"field":"difficulty","op":"==","value":"Complex"}`. Currently `==` is supported. |
| `fields` | string array, optional | Project the returned record. `question_id`, `dataset`, and `question` are always included. Add `gold` or `gold_record` only when the caller needs evaluator data. |
| `gold_field` | string, optional | Select a configured answer field for evaluator lookup. |

The success envelope contains `status`, `dataset`, `result.questions`, `result.source_ref`, and `other.offset` / `other.next_offset`. `next_offset: null` means the filtered question set is exhausted. Full question records may include `gold` and `gold_record`; send only question and permitted metadata to the algorithm endpoint. The included `benchmark_one.py` does this separation and loads scoring data after inference.

### Read structured candidate data

`GET /v1/data/datasets` lists configured candidate sources. `POST /v1/data/run` reads a page from a configured CSV, TSV, JSONL, GeoJSON, or read-only SQLite source. The caller chooses a registered dataset ID, fields, filters, and page size; it cannot submit a server path or SQL statement.

```bash
curl -fsS -X POST http://127.0.0.1:18090/v1/data/run \
  -H 'Content-Type: application/json' \
  -d '{
    "question":"pharmacies near a transport hub",
    "dataset":"example_dataset",
    "filters":[{"field":"amenity","op":"eq","value":"pharmacy"}],
    "other":{"fields":["Name","Lat","Long","amenity"],"offset":0,"limit":100}
  }'
```

Structured-record filters support `eq`, `contains`, `in`, `gt`, `gte`, `lt`, and `lte`. A success response returns `result.records`, `result.source_ref`, and `other.next_offset`. Source references preserve the dataset ID and source identity through downstream algorithm and score responses.

## Protocol 2: algorithms

Each registered algorithm has the same routes and outer response envelope:

```text
POST /v1/<algorithm>/run
POST /v1/<algorithm>/run/stream
GET  /v1/<algorithm>/health
```

Registered route names are `bm25`, `dpr`, `geoagenticrag`, `geographrag`, `geoqa2`, `mapqa-osm`, `qtroute`, `random`, and `spatialrag`. Example request:

```bash
curl -fsS -X POST http://127.0.0.1:18090/v1/bm25/run \
  -H 'Content-Type: application/json' \
  -d '{
    "question":"pharmacies in Springfield",
    "dataset":"example_dataset",
    "top_k":5,
    "filters":[],
    "other":{"text_field":"Name"}
  }'
```

The common request uses `question` and `dataset`; `region`, `top_k`, `filters`, `records`, `source_ref`, and algorithm-specific `other` fields are accepted only where declared by that adapter. `records` can provide the actual records directly. Otherwise, adapters that use tabular data read records through `ALGORITHM_DATA_URL`, which defaults to the gateway's own `/v1/data` route. Unknown or unsupported fields fail validation rather than being silently ignored.

Success responses have `algorithm`, `status: "ok"`, `result`, `error: null`, and `other`. Errors use the same shape with `status: "error"`, `result: null`, and an `error.code` / `error.detail`. The result includes a dataset-matching `source_ref` plus an answer, ranked candidates, or evidence depending on the method.

QTroute also offers `POST /v1/qtroute/answer`, which returns its answer and a short explanation extracted from the same run's real structured evidence. It does not make a second model call. Use `/run` for the complete result and `/run/stream` for progress.

### Algorithm SSE

`/run/stream` accepts the same JSON body. Each SSE `data:` line contains a JSON object with `event` and `data`. Events include `started`, `stage`, `heartbeat`, optional adapter progress events, `result` or `error`, and `done`. QTroute forwards query-tree and tool progress emitted by the backend. Other adapters may only emit lifecycle events if they do not publish internal progress.

```bash
curl -N -X POST http://127.0.0.1:18090/v1/qtroute/run/stream \
  -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"question":"How many bus stops are in the dataset?","dataset":"singapore","region":"Singapore"}'
```

### Required external resources

| Adapter | Main external configuration |
| --- | --- |
| BM25, Random | Registered structured-record dataset. |
| DPR | `DPR_ENCODER_DIR` with the expected tokenizer and encoder weights; weights are not in this repository. |
| GeoAgenticRAG | Registered records, `GEOAGENTIC_JEV_URL`, and `GEOAGENTIC_RERANK_URL`. This adapter is the included local adaptation and does not claim to reproduce the paper's full multi-agent GIS system. |
| GeoGraphRAG | S-GMKG graph and vector-index paths, plus configured JEV endpoint/model. Graph/index data are external. |
| GeoQA2 | Java relation-detector classpath for `relations`; Qanary/annotation services and data endpoint for `sparql` or `answer`. |
| MapQA-OSM | PostGIS source with the required OSM tables, or a configured dataset service that provides the capability. |
| QTroute | A running QTroute backend and a dataset loaded by that backend. Set `QTROUTE_BACKEND_URL` if it is not at `http://127.0.0.1:8080`. |
| SpatialRAG | PostGIS capability, local embedding model via `SPATIALRAG_EMBEDDING_MODEL`; natural-language mode also needs `LONGCAT_API_KEY` and optionally `LONGCAT_BASE_URL` / `LONGCAT_MODEL`. |

The repository includes adapter code, not the benchmark data, OSM snapshot, PostGIS database, graph/vector indexes, private model weights, or model-service credentials. `GET /health` reports missing configuration per adapter. Each dataset/method pair still has to satisfy that method's actual requirements.

## Protocol 3: scoring

Scoring is independent of algorithm and dataset labels. It accepts the question, reference answer, algorithm prediction, and explicitly selected criteria. Main routes:

```text
POST /v1/scorer/score
POST /v1/scorer/aggregate
GET  /v1/scorer/health
```

Score one prediction:

```bash
curl -fsS -X POST http://127.0.0.1:18090/v1/scorer/score \
  -H 'Content-Type: application/json' \
  -d '{
    "contract_version":"2.0.0",
    "question_id":"example_dataset:001",
    "question":"How many objects are in the reference set?",
    "gold":42,
    "gold_record":{"answer":42},
    "prediction":{"answer":42,"candidates":[]},
    "prediction_context":{},
    "criteria":["answer"],
    "execution_status":"ok",
    "http_status":200
  }'
```

Required fields are `question_id`, `gold`, `prediction`, and one or more `criteria`; `question`, `gold_record`, `prediction_context`, `execution_status`, and `http_status` provide scorer context. Criteria may be names such as `answer`, `retrieval`, `name_ranking`, `relation_f1`, `geoqa2_exact`, or a dataset/task-specific registered profile. A criterion may be sent as a string or as `{ "name": "...", "options": {}, "metrics": ["..."] }`. Unsupported criteria or metric fields return HTTP 422. The response gives each criterion's status, metrics, denominator metadata, and any reason it could not be scored.

Aggregate rows returned by the scorer:

```bash
curl -fsS -X POST http://127.0.0.1:18090/v1/scorer/aggregate \
  -H 'Content-Type: application/json' \
  -d '{"contract_version":"2.0.0","rows":[{"question_id":"example_dataset:001","scoring_response":{"status":"scored","metrics":{"exact_match":1.0},"metric_denominators":{"exact_match":1}}}],"failure_policy":"scored_only","aggregation":"macro"}'
```

`failure_policy` is `scored_only` or `all_attempted_zero`; aggregation is `macro` or `micro`. Unselected criteria do not enter metric denominators. Aggregates report attempted/scored/unscorable counts and per-metric denominators.

## Run one question end-to-end

`benchmark_one.py` composes the three protocols in order: fetch question, call one algorithm, then submit gold and prediction to scoring and aggregate. The algorithm request omits `gold` and `gold_record`.

```bash
PYTHONPATH="$PWD/experiment:$PWD/experiment/algorithms" \
python3 experiment/algorithms/benchmark_one.py \
  --base-url http://127.0.0.1:18090 \
  --dataset example_dataset --algorithm BM25 \
  --criteria retrieval --offset 0 --limit 1
```

The JSONL run record is appended to `experiment/log/benchmark_runs.jsonl`. The API gateway log is `experiment/log/gateway.log`. Neither is committed.
