#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
exec python -m uvicorn smart_city_agentic_tree_rag.server.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8080}"
