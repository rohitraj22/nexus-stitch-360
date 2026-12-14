"""
Apache Flink event-stitching job (PyFlink Table API / Flink SQL).

Reads the raw multi-channel event stream (ordered by *arrival* time, so events
are out of order in event time) and runs three continuous queries in one Flink
job on a local MiniCluster:

1. Identity enrichment
   Each event's strongest identifier is normalised into a resolution key and
   joined (event-time temporal join) against the identity map the GNN
   produced, giving every event a resolved person_id.

2. Session stitching (event-time SESSION windows, 30 min gap, keyed by person)
   Cross-channel touches by the same person close together in time (a web
   checkout error, then a call 4 minutes later) become one stitched session.
   Watermarks tolerate events up to 5 minutes late.

3. Sliding-window friction alerts (HOP windows: 30 min size, 5 min slide)
   Flags windows where a person hit a failure on a digital channel and also
   contacted an assisted channel: the cross-channel breakpoints analysts care
   about.

Only SQL runs inside Flink (no Python UDFs), so the job needs Java but not
Apache Beam. Results land as CSV part files under artifacts/flink/ and are
post-processed into session ids per event.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend import config

_NAME_NORM = "TRIM(REGEXP_REPLACE(LOWER(COALESCE(observed_name, '')), '[^a-z ]', ''))"

RESOLUTION_KEY_SQL = f"""
COALESCE(
  CONCAT('cust:', observed_cust_id),
  CONCAT('email:', LOWER(TRIM(observed_email))),
  CONCAT('phone:', REGEXP_REPLACE(observed_phone, '[^0-9]', '')),
  CONCAT('device:', observed_device_id),
  CASE WHEN observed_card_last4 IS NOT NULL OR observed_name IS NOT NULL
       THEN CONCAT('cardname:', COALESCE(observed_card_last4, '????'), '|', {_NAME_NORM}) END,
  CONCAT('cookie:', observed_cookie_id),
  CONCAT('ip:', observed_ip)
)"""


def _java_env() -> None:
    os.environ["_python_worker_execution_mode"] = "process"  # SQL only: no Beam loopback worker
    if not os.environ.get("JAVA_HOME"):
        try:
            os.environ["JAVA_HOME"] = subprocess.check_output(["/usr/libexec/java_home"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass


def _uri(p: Path) -> str:
    return "file://" + str(p.resolve())


def run_job(stream_csv: Path, identity_map_csv: Path, out_dir: Path, parallelism: int = 2,
            log=print) -> dict:
    _java_env()
    from pyflink.table import EnvironmentSettings, TableEnvironment

    for sub in ("events", "sessions", "alerts", "checkpoints"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # the temporal join needs a version time on the map; everything is valid from epoch 0
    vmap = out_dir / "identity_map_versioned.csv"
    m = pd.read_csv(identity_map_csv, header=None, names=["identifier", "person_id"], dtype=str)
    m.assign(valid_from_ms=0).to_csv(vmap, index=False, header=False)

    t_env = TableEnvironment.create(EnvironmentSettings.in_streaming_mode())
    conf = t_env.get_config()
    conf.set("parallelism.default", str(parallelism))
    conf.set("table.local-time-zone", "UTC")
    # sinks commit on checkpoints; the final checkpoint at end of input commits the last files.
    # Checkpoints go to disk: the identity-map state outgrows the 5 MB in-memory checkpoint limit.
    conf.set("execution.checkpointing.interval", "60 s")
    conf.set("state.checkpoint-storage", "filesystem")
    conf.set("state.checkpoints.dir", _uri(out_dir / "checkpoints"))
    conf.set("restart-strategy.type", "none")  # fail fast instead of restarting forever
    conf.set("pipeline.name", "nexusstitch-event-stitching")
    conf.set("taskmanager.memory.process.size", "1600m")

    t_env.execute_sql(f"""
        CREATE TABLE raw_events (
            event_id STRING, arrival_ts DOUBLE, ts_ms BIGINT, channel STRING, event_type STRING,
            friction_score DOUBLE, sentiment STRING, resolution_status STRING,
            observed_cust_id STRING, observed_email STRING, observed_phone STRING,
            observed_device_id STRING, observed_cookie_id STRING, observed_card_last4 STRING,
            observed_name STRING, observed_ip STRING,
            rt AS TO_TIMESTAMP_LTZ(ts_ms, 3),
            WATERMARK FOR rt AS rt - INTERVAL '{config.MAX_OUT_OF_ORDER_SECONDS}' SECOND(3)
        ) WITH ('connector' = 'filesystem', 'path' = '{_uri(stream_csv)}', 'format' = 'csv',
                'csv.null-literal' = '')""")
    t_env.execute_sql(f"""
        CREATE TABLE identity_map (
            identifier STRING, person_id STRING, valid_from_ms BIGINT,
            vt AS TO_TIMESTAMP_LTZ(valid_from_ms, 3),
            WATERMARK FOR vt AS vt
        ) WITH ('connector' = 'filesystem', 'path' = '{_uri(vmap)}', 'format' = 'csv')""")
    t_env.execute_sql("""
        CREATE TEMPORARY VIEW identity_versions AS
        SELECT identifier, person_id, vt FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY identifier ORDER BY vt DESC) AS rn
            FROM identity_map) WHERE rn = 1""")
    t_env.execute_sql(f"""
        CREATE TEMPORARY VIEW keyed AS
        SELECT *, {RESOLUTION_KEY_SQL} AS resolution_key FROM raw_events""")
    t_env.execute_sql("""
        CREATE TEMPORARY VIEW enriched AS
        SELECT k.event_id, k.ts_ms, k.channel, k.event_type, k.friction_score, k.resolution_status,
               k.resolution_key, k.rt,
               COALESCE(m.person_id, CONCAT('UNRESOLVED_', COALESCE(k.resolution_key, k.event_id))) AS person_id
        FROM keyed AS k
        LEFT JOIN identity_versions FOR SYSTEM_TIME AS OF k.rt AS m
        ON k.resolution_key = m.identifier""")

    for name, cols in {
        "events_sink": "event_id STRING, person_id STRING, resolution_key STRING, ts_ms BIGINT",
        "sessions_sink": ("person_id STRING, session_start TIMESTAMP(3), session_end TIMESTAMP(3), "
                          "n_events BIGINT, n_channels BIGINT, max_friction DOUBLE, mean_friction DOUBLE, "
                          "n_failed INT, n_resolved INT, event_ids STRING"),
        "alerts_sink": ("person_id STRING, window_start TIMESTAMP(3), window_end TIMESTAMP(3), "
                        "n_events BIGINT, n_channels BIGINT, max_friction DOUBLE, n_failed INT, "
                        "n_digital INT, n_assisted INT"),
    }.items():
        folder = name.replace("_sink", "")
        t_env.execute_sql(f"""CREATE TABLE {name} ({cols}) WITH (
            'connector' = 'filesystem', 'path' = '{_uri(out_dir / folder)}', 'format' = 'csv')""")

    stmt = t_env.create_statement_set()
    stmt.add_insert_sql("INSERT INTO events_sink SELECT event_id, person_id, resolution_key, ts_ms FROM enriched")
    stmt.add_insert_sql(f"""
        INSERT INTO sessions_sink
        SELECT person_id, window_start, window_end, COUNT(*), COUNT(DISTINCT channel),
               MAX(friction_score), AVG(friction_score),
               CAST(SUM(CASE WHEN resolution_status = 'failed' THEN 1 ELSE 0 END) AS INT),
               CAST(SUM(CASE WHEN resolution_status = 'resolved' THEN 1 ELSE 0 END) AS INT),
               LISTAGG(event_id, ' ')
        FROM TABLE(SESSION(TABLE enriched PARTITION BY person_id, DESCRIPTOR(rt),
                           INTERVAL '{config.SESSION_GAP_MINUTES}' MINUTES))
        GROUP BY person_id, window_start, window_end""")
    stmt.add_insert_sql(f"""
        INSERT INTO alerts_sink
        SELECT * FROM (
            SELECT person_id, window_start, window_end, COUNT(*) AS n_events,
                   COUNT(DISTINCT channel) AS n_channels, MAX(friction_score) AS max_friction,
                   CAST(SUM(CASE WHEN resolution_status = 'failed' AND channel IN ('app', 'web')
                                 THEN 1 ELSE 0 END) AS INT) AS n_failed,
                   CAST(SUM(CASE WHEN channel IN ('app', 'web') THEN 1 ELSE 0 END) AS INT) AS n_digital,
                   CAST(SUM(CASE WHEN channel IN ('call_center', 'in_person') THEN 1 ELSE 0 END) AS INT)
                       AS n_assisted
            FROM TABLE(HOP(TABLE enriched, DESCRIPTOR(rt), INTERVAL '{config.SLIDE_STEP_MINUTES}' MINUTES,
                           INTERVAL '{config.SLIDE_SIZE_MINUTES}' MINUTES))
            GROUP BY person_id, window_start, window_end)
        WHERE n_failed >= 1 AND n_assisted >= 1""")

    t0 = time.time()
    log("submitting Flink job (local MiniCluster)...")
    result = stmt.execute()
    result.wait()
    seconds = time.time() - t0
    return {"flink_job_seconds": round(seconds, 1), "parallelism": parallelism}


def _read_parts(folder: Path, names: list[str]) -> pd.DataFrame:
    files = [f for f in glob.glob(str(folder / "**" / "*"), recursive=True)
             if os.path.isfile(f) and not os.path.basename(f).startswith(".")]
    if not files:
        return pd.DataFrame(columns=names)
    return pd.concat([pd.read_csv(f, header=None, names=names, dtype={"person_id": str}) for f in files],
                     ignore_index=True)


def load_outputs(out_dir: Path) -> dict[str, pd.DataFrame]:
    enriched = _read_parts(out_dir / "events", ["event_id", "person_id", "resolution_key", "ts_ms"])
    sessions = _read_parts(out_dir / "sessions", ["person_id", "session_start", "session_end", "n_events",
                                                  "n_channels", "max_friction", "mean_friction",
                                                  "n_failed", "n_resolved", "event_ids"])
    alerts = _read_parts(out_dir / "alerts", ["person_id", "window_start", "window_end", "n_events",
                                              "n_channels", "max_friction", "n_failed", "n_digital",
                                              "n_assisted"])
    for c in ("session_start", "session_end"):
        sessions[c] = pd.to_datetime(sessions[c], utc=True, format="ISO8601")
    for c in ("window_start", "window_end"):
        alerts[c] = pd.to_datetime(alerts[c], utc=True, format="ISO8601")
    sessions["session_id"] = sessions["person_id"] + "#" + (
        sessions["session_start"].astype("int64") // 10**6).astype(str)
    return {"enriched": enriched, "sessions": sessions, "alerts": alerts}


def merge_alert_windows(alerts: pd.DataFrame) -> pd.DataFrame:
    """Overlapping sliding windows report the same incident several times; merge them."""
    if alerts.empty:
        return alerts.assign(incident_id=pd.Series(dtype=str))
    a = alerts.sort_values(["person_id", "window_start"]).copy()
    new = (a["person_id"] != a["person_id"].shift()) | (a["window_start"] > a["window_end"].shift())
    a["grp"] = new.cumsum()
    inc = a.groupby("grp").agg(person_id=("person_id", "first"), start=("window_start", "min"),
                               end=("window_end", "max"), max_friction=("max_friction", "max"),
                               windows=("window_start", "size"), n_failed=("n_failed", "max"),
                               n_assisted=("n_assisted", "max")).reset_index(drop=True)
    inc["incident_id"] = inc["person_id"] + "@" + (inc["start"].astype("int64") // 10**6).astype(str)
    return inc


def stitching_quality(events: pd.DataFrame, event_session: pd.Series) -> dict:
    """Score the stitched sessions against ground truth (evaluation only)."""
    e = events[["event_id", "true_cust_id", "true_journey_id", "ts", "channel"]].copy()
    e["session_id"] = e["event_id"].map(event_session)
    e = e.sort_values(["true_journey_id", "ts"])
    prev = e.groupby("true_journey_id").shift(1)
    handoff = (prev["channel"].notna() & (prev["channel"] != e["channel"])
               & ((e["ts"] - prev["ts"]) <= config.SESSION_GAP_MINUTES * 60))
    same = (e["session_id"] == prev["session_id"]) & e["session_id"].notna()
    counts = e.dropna(subset=["session_id"]).groupby(["session_id", "true_cust_id"]).size()
    purity = counts.groupby(level=0).max() / counts.groupby(level=0).sum()
    return {
        "cross_channel_handoffs": int(handoff.sum()),
        "handoffs_stitched_into_one_session": int((handoff & same).sum()),
        "cross_channel_stitch_recall": round(float((handoff & same).sum() / max(1, handoff.sum())), 4),
        "session_purity": round(float(purity.mean()), 4),
        "events_with_session": int(e["session_id"].notna().sum()),
    }


def run(log=print, execute: bool = True) -> dict:
    config.ensure_dirs()
    stats = run_job(config.DATA_DIR / "event_stream.csv", config.GRAPH_DIR / "identity_map.csv",
                    config.FLINK_DIR, log=log) if execute else {"flink_job_seconds": None, "parallelism": None}
    out = load_outputs(config.FLINK_DIR)
    sessions, enriched = out["sessions"], out["enriched"]
    exploded = sessions[["session_id", "event_ids"]].assign(event_id=sessions["event_ids"].str.split(" "))
    exploded = exploded.explode("event_id")[["event_id", "session_id"]]
    event_session = exploded.drop_duplicates("event_id").set_index("event_id")["session_id"]
    incidents = merge_alert_windows(out["alerts"])

    events = pd.read_parquet(config.DATA_DIR / "events.parquet")
    stitched = enriched[["event_id", "person_id"]].assign(session_id=lambda d: d["event_id"].map(event_session))
    stitched.to_parquet(config.FLINK_DIR / "stitched_events.parquet", index=False)
    sessions.drop(columns=["event_ids"]).to_parquet(config.FLINK_DIR / "sessions.parquet", index=False)
    incidents.to_parquet(config.FLINK_DIR / "incidents.parquet", index=False)

    metrics = {
        **stats,
        "events_in": int(len(events)),
        "events_out": int(len(enriched)),
        "events_per_second": round(len(enriched) / stats["flink_job_seconds"]) if stats["flink_job_seconds"] else None,
        "sessions": int(len(sessions)),
        "cross_channel_sessions": int((sessions["n_channels"] >= 2).sum()),
        "sliding_alert_windows": int(len(out["alerts"])),
        "friction_incidents": int(len(incidents)),
        "unresolved_events": int(enriched["person_id"].str.startswith("UNRESOLVED_").sum()),
        **stitching_quality(events, event_session),
    }
    log(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run()
