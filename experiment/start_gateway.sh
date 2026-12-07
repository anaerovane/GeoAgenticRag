#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALGORITHMS_DIR="$EXPERIMENT_ROOT/algorithms"
PYTHON_BIN="${PYTHON:-python3}"
PORT="${EXPERIMENT_PORT:-18090}"
LOG_DIR="$EXPERIMENT_ROOT/log"
mkdir -p "$LOG_DIR"

if ! "$PYTHON_BIN" -c 'import fastapi, pydantic, uvicorn; assert int(pydantic.__version__.split(".", 1)[0]) >= 2' >/dev/null 2>&1; then
  echo "Install experiment/requirements.txt into the Python environment selected by PYTHON." >&2
  exit 2
fi

export PYTHONPATH="$EXPERIMENT_ROOT:$ALGORITHMS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export ALGORITHM_DATA_URL="${ALGORITHM_DATA_URL:-http://127.0.0.1:$PORT/v1/data}"
export SERVICE_IDLE_SECONDS="${SERVICE_IDLE_SECONDS:-600}"
export SERVICE_START_TIMEOUT_SECONDS="${SERVICE_START_TIMEOUT_SECONDS:-300}"

cd "$ALGORITHMS_DIR"
echo "Starting Experiment gateway on ${EXPERIMENT_HOST:-0.0.0.0}:$PORT; logs: $LOG_DIR/gateway.log"
exec "$PYTHON_BIN" -m uvicorn service_gateway:app \
  --host "${EXPERIMENT_HOST:-0.0.0.0}" --port "$PORT" --no-access-log \
  >>"$LOG_DIR/gateway.log" 2>&1
