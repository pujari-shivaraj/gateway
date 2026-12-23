#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"

python -m worker.main &
WORKER_PID=$!

uvicorn gateway.main:app --host 0.0.0.0 --port "$PORT" --loop uvloop --http httptools --no-access-log --backlog 2048 &
GATEWAY_PID=$!

cleanup() {
  kill -TERM "$WORKER_PID" "$GATEWAY_PID" 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM

wait -n "$WORKER_PID" "$GATEWAY_PID" && EXIT_CODE=0 || EXIT_CODE=$?

cleanup
wait || true

if [ "$EXIT_CODE" -eq 0 ]; then
  exit 1
fi
exit "$EXIT_CODE"
