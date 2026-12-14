"""Central paths and settings for NexusStitch 360."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# local settings from .env (never committed); real environment variables win
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

ARTIFACTS = Path(os.environ.get("NEXUS_ARTIFACTS", ROOT / "artifacts"))

DATA_DIR = ARTIFACTS / "data"            # generator output (parquet + flink stream csv)
GRAPH_DIR = ARTIFACTS / "graph"          # identity graph tensors, resolved identity map
MODEL_DIR = ARTIFACTS / "models"         # trained GNN + churn model
FLINK_DIR = ARTIFACTS / "flink"          # Flink job outputs
CLICKHOUSE_DIR = ARTIFACTS / "clickhouse"  # chDB on-disk database
METRICS_PATH = ARTIFACTS / "metrics.json"

# Neo4j (optional at serve time; the API falls back to the local graph files)
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

# GNNExplainer loads PyTorch, which roughly doubles the API's memory. A host with 512 MB (Render's free plan,
# see render.yaml) sets NEXUS_EXPLAINER=off: the endpoint then answers 503 and the dashboard says why.
EXPLAINER_ENABLED = os.environ.get("NEXUS_EXPLAINER", "on").strip().lower() not in {"off", "0", "false", "no"}

# Stitching windows (shared by the Flink job and the online ingest path)
SESSION_GAP_MINUTES = 30
SLIDE_SIZE_MINUTES = 30
SLIDE_STEP_MINUTES = 5
MAX_OUT_OF_ORDER_SECONDS = 300

# Identity resolution
LINK_THRESHOLD = 0.7  # chosen on the small dev dataset (seed 2026), see README

SCALES = {
    "tiny": 300,      # unit tests
    "small": 2_000,   # quick local runs
    "full": 30_000,   # resume-scale run (~500k events)
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, GRAPH_DIR, MODEL_DIR, FLINK_DIR, CLICKHOUSE_DIR):
        d.mkdir(parents=True, exist_ok=True)
