# QTroute

Single consolidated frontend and backend source tree.

- `frontend/`: React/Vite application.
- `backend/smart_city_agentic_tree_rag/`: FastAPI application and query pipeline.
- `backend/agentic_tree_rag/`: shared CLI and ontology helpers imported by the backend.
- `backend/requirements.txt`: strict runtime dependencies.
- `run_backend.sh`: backend entry point; configure providers and dataset paths in the environment before starting.

Build the frontend with `cd frontend && npm ci && npm run build`. The backend serves the generated `frontend/dist` directory from this project root.

LongCat request-size checks and automatic compaction use token counts. The bundled LongCat tokenizer is pinned to `meituan-longcat/LongCat-2.0` revision `834bf5ffe3047aa9f6cc7a64a9bc068b146b8274`; the hosted LongCat API does not publish a tokenizer endpoint, so preflight counts are estimates and response `usage.prompt_tokens` remains authoritative. Configure `CITY_LONGCAT_MAX_REQUEST_TOKENS` (default `50000`), `CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS` (default `44000`), and `CITY_LONGCAT_EVIDENCE_COMPACT_THRESHOLD_TOKENS` (default `15000`) to change token budgets.

The same QTroute backend and frontend are published at [Docker Hub](https://hub.docker.com/r/aerovane/geoagenticrag) as `aerovane/geoagenticrag:qtroute-20261127` and `aerovane/geoagenticrag:latest`. The post-compaction guard defaults to `46000` tokens and can be changed with `CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS`.

The Jena GeoSPARQL Fuseki version and checksum are recorded in `backend/engines/jena/installation.json`. A GitHub source checkout must download that pinned Maven artifact and verify its SHA-1 before enabling the standalone Fuseki engine; the Docker image includes it already.
