"""
End-to-end NexusStitch 360 pipeline.

    generate  -> synthetic multi-channel events (parquet + out-of-order stream CSV)
    identity  -> identity graph, GNN training, resolution vs baselines, identity map
    flink     -> Flink SQL job: temporal-join enrichment, session + sliding windows
    churn     -> LightGBM churn model on stitched sessions, SHAP explanations
    olap      -> load ClickHouse (chDB), benchmark timeline queries
    graph     -> load Neo4j, run deterministic Cypher detections (skipped if Neo4j is down)

Every step writes its measured numbers to artifacts/metrics.json; the API and
README read them from there.

    python -m backend.pipeline --scale small            # ~35k events, ~1-2 min
    python -m backend.pipeline --scale full             # ~520k events
    python -m backend.pipeline --from churn             # re-run from a step
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings

from backend import config

STEPS = ["generate", "identity", "flink", "churn", "olap", "graph"]


def _log(msg: str) -> None:
    print(msg, flush=True)


def run(scale: str = "small", start: str = "generate", only: str | None = None, skip_neo4j: bool = False,
        seed: int = 2026) -> dict:
    warnings.filterwarnings("ignore", category=FutureWarning)
    config.ensure_dirs()
    fresh = (only or start) == "generate"
    metrics = {} if fresh or not config.METRICS_PATH.exists() else json.loads(config.METRICS_PATH.read_text())
    steps = [only] if only else STEPS[STEPS.index(start):]
    if len(steps) > 1:
        # Each step in its own process: PyTorch and LightGBM ship separate OpenMP runtimes that
        # crash when both initialise in one macOS process, and Flink starts its own JVM.
        for step in steps:
            cmd = [sys.executable, "-m", "backend.pipeline", "--only", step, "--scale", scale, "--seed", str(seed)]
            if skip_neo4j:
                cmd.append("--skip-neo4j")
            if subprocess.run(cmd).returncode != 0:
                raise SystemExit(f"pipeline step '{step}' failed")
        return json.loads(config.METRICS_PATH.read_text())
    timings = metrics.get("step_seconds", {})

    for step in steps:
        _log(f"\n=== {step} ===")
        t0 = time.time()
        if step == "generate":
            from backend.data.generator import generate
            metrics["dataset"] = generate(config.SCALES[scale], seed=seed)
            metrics["scale"] = scale
            _log(json.dumps(metrics["dataset"], indent=2))
        elif step == "identity":
            from backend.identity import gnn
            metrics["identity"] = gnn.run(log=_log)
        elif step == "flink":
            from backend.streaming import flink_job
            metrics["flink"] = flink_job.run(log=_log)
        elif step == "churn":
            from backend.ml import churn
            metrics["churn"] = churn.run(log=_log)
        elif step == "olap":
            from backend.storage import clickhouse_store
            metrics["clickhouse"] = clickhouse_store.run(log=_log)
        elif step == "graph":
            if skip_neo4j or not config.NEO4J_PASSWORD:
                _log("skipped: set NEO4J_PASSWORD (and start Neo4j) to load the graph and run Cypher detections")
                metrics.setdefault("neo4j", {"skipped": True})
            else:
                from backend.storage import neo4j_store
                try:
                    metrics["neo4j"] = neo4j_store.run(log=_log)
                except Exception as exc:  # Neo4j down: keep the rest of the run
                    _log(f"Neo4j step failed: {exc}")
                    metrics["neo4j"] = {"skipped": True, "error": str(exc)}
        timings[step] = round(time.time() - t0, 1)
        metrics["step_seconds"] = timings
        metrics["machine"] = {"platform": platform.platform(), "python": platform.python_version(),
                              "processor": platform.machine()}
        config.METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
    _log(f"\nmetrics written to {config.METRICS_PATH}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the NexusStitch 360 pipeline")
    ap.add_argument("--scale", choices=list(config.SCALES), default="small")
    ap.add_argument("--from", dest="start", choices=STEPS, default="generate")
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--skip-neo4j", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    run(args.scale, args.start, args.only, args.skip_neo4j, args.seed)


if __name__ == "__main__":
    main()
