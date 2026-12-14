#!/usr/bin/env bash
# NexusStitch 360 launcher: sets up the environment, builds pipeline artifacts on first
# run, then starts the FastAPI backend (port 8000) and the Vite dev server (port 3000).
#
#   ./run.sh               # small dataset (~35k events) if no artifacts exist yet
#   SCALE=full ./run.sh    # full dataset (~527k events, about 6 minutes on an M1) on first run
set -euo pipefail
cd "$(dirname "$0")"

[ -x .venv/bin/python ] || ./scripts/setup.sh

for port in 8000 3000; do
  if lsof -ti tcp:$port -sTCP:LISTEN >/dev/null 2>&1; then  # listeners only, not browser tabs
    echo "Port $port is already in use; stop that process first (lsof -i tcp:$port -sTCP:LISTEN)."
    exit 1
  fi
done

if [ ! -f artifacts/metrics.json ]; then
  echo "No artifacts yet: running the pipeline (scale=${SCALE:-small})..."
  .venv/bin/python -m backend.pipeline --scale "${SCALE:-small}"
fi

[ -d frontend/node_modules ] || npm install --prefix frontend

.venv/bin/uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!
npm run dev --prefix frontend -- --port 3000 --host 127.0.0.1 &
FRONTEND_PID=$!

echo "Dashboard: http://localhost:3000   API docs: http://127.0.0.1:8000/docs   (Ctrl+C to stop)"
trap 'kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo; echo "stopped"; exit' INT TERM
wait
