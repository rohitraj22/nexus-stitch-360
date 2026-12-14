#!/usr/bin/env bash
# Create .venv with Python 3.11 and install everything the pipeline and API need.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3.11}
command -v "$PY" >/dev/null || { echo "Python 3.11 is required (set PYTHON=/path/to/python3.11)"; exit 1; }
java -version >/dev/null 2>&1 || echo "warning: no Java runtime found; the Flink step needs Java 11 or 17"

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
if [ "$(uname -s)" = "Linux" ]; then
  # CPU-only PyTorch: the default Linux wheel pulls several GB of CUDA libraries
  .venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -r requirements.txt
# PyFlink without Apache Beam: only Flink SQL runs, no Python UDFs
.venv/bin/pip install --no-deps apache-flink==1.20.6 apache-flink-libraries==1.20.6

if [ -d frontend ] && command -v npm >/dev/null; then
  npm install --prefix frontend
fi
echo "done. next: .venv/bin/python -m backend.pipeline --scale small"
