# QTroute

QTroute is a geographic question-answering application built around a query-tree planning and execution pipeline. It combines a web interface, a FastAPI service, dataset tools, retrieval models, JEV decisions, and a configured language-model provider to produce evidence-backed answers.

## What is included

- **Frontend:** React/Vite pages for Pipeline, Storage, and Query.
- **Backend:** FastAPI endpoints for querying, streaming execution progress, dataset ingestion, dataset status, and query-tree inspection.
- **Inference components:** JEV for query-tree decisions and a MapQA reranker, alongside the configured Planner/Answer provider and retrieval components.
- **Published image:** the runnable Docker release is published at [Docker Hub](https://hub.docker.com/r/aerovane/geoagenticrag).

The current release container reports MapQA and TourismQA as loaded datasets. Use the dataset IDs returned by the service instead of assuming every selectable dataset is present.

## Open the web interface

The application listens on container port **8080**. The image reads the Planner/Answer provider key from `/run/secrets/longcat_api_key`; mount that secret when starting the image:

```bash
read -rsp "Provider API key: " QTROUTE_PROVIDER_KEY
printf '\n'
install -m 600 /dev/null /tmp/qtroute-provider-key
printf '%s' "$QTROUTE_PROVIDER_KEY" > /tmp/qtroute-provider-key
unset QTROUTE_PROVIDER_KEY

docker run -d --name qtroute \
  -p 18080:8080 \
  --mount type=bind,src=/tmp/qtroute-provider-key,dst=/run/secrets/longcat_api_key,readonly \
  --mount type=volume,src=qtroute-runtime,dst=/data \
  aerovane/geoagenticrag:qtroute-20261127
```

The key is entered interactively and is not placed in the command history or query request. Store the mounted secret according to your server's secret-management policy.

Then open:

- Web interface: `http://HOST:18080/`
- API reference: `http://HOST:18080/docs`
- Health check: `http://HOST:18080/health`

Replace `HOST` with the Docker host’s address. For access from another machine, the host must be reachable and inbound TCP port 18080 must be allowed by its firewall and any cloud security group. Do not expose a development or production service directly to the public internet without applying your deployment’s access controls.

The image needs the provider and JEV service configuration required by your deployment. Configure credentials on the server using its secret/environment configuration. Never put API keys in browser code, README examples, or client-side query requests. Planner and Answer use the same configured provider URL, model, and key.

## CLI inference

The CLI sends a real query to QTroute’s running backend. It does not run a mock response or load the model weights in the client process.

Set the address of your server:

```bash
export QTROUTE_URL=http://127.0.0.1:18080
```

Check service health and which datasets are actually loaded:

```bash
curl -fsS "$QTROUTE_URL/health"
curl -fsS "$QTROUTE_URL/api/v1/datasets"
```

Submit a query through the same backend pipeline used by the web interface:

```bash
curl -fsS -X POST "$QTROUTE_URL/api/v1/query" \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "How many kindergartens are in the selected area?",
    "dataset_id": "mapqa",
    "mode": "report",
    "answer_format": "text"
  }'
```

Use a `dataset_id` returned by `GET /api/v1/datasets`. Available request options are:

- `mode`: `report` or `fast` (default: `report`)
- `answer_format`: `text` or `ranked_pois` (default: `text`)
- `region`: optional region constraint
- `scenario`: optional JSON object for a prediction scenario

To receive execution progress as server-sent events:

```bash
curl -N -X POST "$QTROUTE_URL/api/v1/query/stream" \
  -H 'Content-Type: application/json' \
  -d '{"query":"Find facilities in the selected area","dataset_id":"mapqa","mode":"report","answer_format":"text"}'
```

Other useful endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health and loaded inference configuration |
| `GET /api/v1/datasets` | Loaded datasets and index status |
| `POST /api/v1/query` | Run a query and return its final response |
| `POST /api/v1/query/stream` | Run a query and stream execution events |
| `POST /api/v1/ingest` | Upload/index a supported file |
| `GET /api/v1/ingest/files` | List ingested files |
| `GET /api/v1/stats` | Runtime and storage statistics |
| `GET /api/v1/tree/description` | Inspect the active description tree |
| `GET /docs` | Interactive OpenAPI documentation |

## Model repositories

The fine-tuned weights are published separately from the Docker image:

- [JEV LongCat GRPO v2](https://huggingface.co/Windmi1l/geoagenticrag-jev)
- [QTroute MapQA reranker v6](https://huggingface.co/Windmi1l/geoagenticrag-reranker-v6)

These are model components used by QTroute. For end-to-end inference, send a query to the QTroute API shown above. The API key for the Planner/Answer provider stays on the server and is not part of the request.

## Run from source

```bash
cd frontend
npm ci
npm run build
```

The backend serves `frontend/dist` when launched from the project root. Install backend dependencies from `backend/requirements.txt`, configure the provider, JEV transport, and dataset/runtime paths on the server, then start the service with `run_backend.sh`.

## Token budgets

LongCat request preflight and automatic compaction use token counts. The bundled tokenizer is pinned to `meituan-longcat/LongCat-2.0` revision `834bf5ffe3047aa9f6cc7a64a9bc068b146b8274`. Preflight values are estimates; provider-reported `usage.prompt_tokens` is authoritative.

| Environment variable | Default |
| --- | ---: |
| `CITY_LONGCAT_MAX_REQUEST_TOKENS` | `50000` |
| `CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS` | `44000` |
| `CITY_LONGCAT_EVIDENCE_COMPACT_THRESHOLD_TOKENS` | `15000` |
| `CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS` | `46000` |

## Release and engine notes

Docker Hub release tags: [`qtroute-20261127`](https://hub.docker.com/layers/aerovane/geoagenticrag/qtroute-20261127/images/) and [`latest`](https://hub.docker.com/layers/aerovane/geoagenticrag/latest/images/).

The pinned Jena GeoSPARQL Fuseki version and checksum are recorded in `backend/engines/jena/installation.json`. A source deployment must download and verify that pinned Maven artifact before enabling the standalone Fuseki engine; the Docker release includes it.
