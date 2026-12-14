"""
ClickHouse column store for 360-degree timelines and analytics, via chDB.

chDB is the ClickHouse engine embedded in-process: real MergeTree tables on
disk, real ClickHouse SQL, no server to run. The events table is ordered by
(person_id, ts), so pulling one customer's full timeline is a primary-key
range read rather than a scan.

Latency is reported two ways: ``engine_ms`` is ClickHouse's own elapsed time
for the query, ``wall_ms`` includes the Python round trip and result
conversion.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from backend import config

DB = "nexus"

SCHEMA = {
    "events": f"""
        CREATE TABLE IF NOT EXISTS {DB}.events (
            event_id String, person_id String, session_id String,
            ts DateTime64(3, 'UTC'), channel LowCardinality(String), event_type LowCardinality(String),
            issue_type LowCardinality(String), friction_score Float32, sentiment LowCardinality(String),
            resolution_status LowCardinality(String), amount_usd Nullable(Float64),
            observed_cust_id Nullable(String), observed_email Nullable(String), observed_phone Nullable(String),
            observed_device_id Nullable(String), observed_cookie_id Nullable(String),
            observed_card_last4 Nullable(String), observed_name Nullable(String), observed_ip Nullable(String),
            duration_sec UInt32, agent_id Nullable(String), location String, payload_json String
        ) ENGINE = MergeTree ORDER BY (person_id, ts)
          -- point-lookup table: small granules and small compressed blocks so a timeline read
          -- decompresses ~8 KB per column instead of up to 1 MB (measured p50 5.3 -> 3.6 ms on 528k rows)
          SETTINGS index_granularity = 128, min_compress_block_size = 2048, max_compress_block_size = 8192""",
    "sessions": f"""
        CREATE TABLE IF NOT EXISTS {DB}.sessions (
            session_id String, person_id String, session_start DateTime64(3, 'UTC'),
            session_end DateTime64(3, 'UTC'), n_events UInt32, n_channels UInt8, max_friction Float32,
            mean_friction Float32, n_failed UInt32, n_resolved UInt32
        ) ENGINE = MergeTree ORDER BY (person_id, session_start)
          SETTINGS index_granularity = 256""",
    "incidents": f"""
        CREATE TABLE IF NOT EXISTS {DB}.incidents (
            incident_id String, person_id String, start DateTime64(3, 'UTC'), end DateTime64(3, 'UTC'),
            max_friction Float32, windows UInt32, n_failed UInt32, n_assisted UInt32
        ) ENGINE = MergeTree ORDER BY (person_id, start)""",
    "customers": f"""
        CREATE TABLE IF NOT EXISTS {DB}.customers (
            cust_id String, name String, tier LowCardinality(String), email String, phone String,
            card_last4 String, location String, household_id String, tenure_months UInt32,
            annual_spend_usd Float64, preferred_channel LowCardinality(String), churn_prob Float32,
            risk_level LowCardinality(String), next_best_action String, friction_index Float32,
            friction_risk_points Float32, shap String
        ) ENGINE = MergeTree ORDER BY cust_id""",
}


def lit(value: str) -> str:
    """Quote a string literal for ClickHouse SQL."""
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


class ClickHouseStore:
    def __init__(self, path: Path | None = None):
        import chdb.session as chs

        self.path = Path(path or config.CLICKHOUSE_DIR)
        self.path.mkdir(parents=True, exist_ok=True)
        self._session = chs.Session(str(self.path))
        self._lock = threading.Lock()
        self.query_log: list[float] = []

    # ── low level ──
    def _run(self, sql: str, fmt: str = "CSV"):
        with self._lock:
            return self._session.query(sql, fmt)

    def df(self, sql: str) -> tuple[pd.DataFrame, dict]:
        t0 = time.perf_counter()
        res = self._run(sql, "Arrow")
        if res.has_error():
            raise RuntimeError(res.error_message())
        frame = pa.ipc.open_file(pa.py_buffer(res.bytes())).read_all().to_pandas()
        wall = (time.perf_counter() - t0) * 1000
        engine = res.elapsed() * 1000
        self.query_log.append(engine)
        self.query_log = self.query_log[-500:]
        return frame, {"engine_ms": round(engine, 3), "wall_ms": round(wall, 3), "rows_returned": res.rows_read()}  # chdb counts result rows

    def execute(self, sql: str) -> None:
        self._run(sql)

    def scalar(self, sql: str):
        frame, _ = self.df(sql)
        return frame.iat[0, 0] if len(frame) else None

    # ── loading ──
    def reset(self) -> None:
        self.execute(f"DROP DATABASE IF EXISTS {DB}")
        self.execute(f"CREATE DATABASE {DB}")
        for ddl in SCHEMA.values():
            self.execute(ddl)

    def load_parquet(self, table: str, frame: pd.DataFrame, staging_dir: Path) -> int:
        staging_dir.mkdir(parents=True, exist_ok=True)
        f = staging_dir / f"{table}.parquet"
        frame.to_parquet(f, index=False)
        cols = ", ".join(frame.columns)
        self.execute(f"INSERT INTO {DB}.{table} ({cols}) SELECT {cols} FROM file({lit(str(f.resolve()))}, Parquet)")
        self.execute(f"OPTIMIZE TABLE {DB}.{table} FINAL")
        return int(self.scalar(f"SELECT count() FROM {DB}.{table}"))

    # ── queries used by the API ──
    def timeline(self, person_id: str) -> tuple[pd.DataFrame, dict]:
        return self.df(f"""
            SELECT event_id, session_id, toUnixTimestamp64Milli(ts) / 1000 AS ts, channel, event_type,
                   issue_type, friction_score, sentiment, resolution_status, amount_usd, location,
                   agent_id, duration_sec, payload_json, observed_cust_id, observed_email, observed_phone,
                   observed_device_id, observed_cookie_id, observed_card_last4, observed_name, observed_ip
            FROM {DB}.events WHERE person_id = {lit(person_id)} ORDER BY ts
            SETTINGS max_threads = 1""")

    def sessions_for(self, person_id: str) -> pd.DataFrame:
        frame, _ = self.df(f"""
            SELECT session_id, toUnixTimestamp64Milli(session_start) / 1000 AS start,
                   toUnixTimestamp64Milli(session_end) / 1000 AS end, n_events, n_channels,
                   max_friction, mean_friction, n_failed, n_resolved
            FROM {DB}.sessions WHERE person_id = {lit(person_id)} ORDER BY session_start""")
        return frame

    def incidents_for(self, person_id: str) -> pd.DataFrame:
        frame, _ = self.df(f"""
            SELECT incident_id, toUnixTimestamp64Milli(start) / 1000 AS start,
                   toUnixTimestamp64Milli(end) / 1000 AS end, max_friction, windows, n_failed, n_assisted
            FROM {DB}.incidents WHERE person_id = {lit(person_id)} ORDER BY start""")
        return frame

    def customer(self, cust_id: str) -> dict | None:
        frame, _ = self.df(f"SELECT * FROM {DB}.customers WHERE cust_id = {lit(cust_id)}")
        return frame.iloc[0].to_dict() if len(frame) else None

    def search_customers(self, q: str = "", risk: str = "", tier: str = "", sort: str = "risk",
                         limit: int = 50, offset: int = 0) -> tuple[pd.DataFrame, int]:
        where = ["1"]
        if q:
            pat = lit(f"%{q}%")
            where.append(f"(name ILIKE {pat} OR cust_id ILIKE {pat} OR email ILIKE {pat} OR location ILIKE {pat})")
        if risk and risk != "ALL":
            where.append(f"risk_level = {lit(risk)}")
        if tier and tier != "ALL":
            where.append(f"tier = {lit(tier)}")
        order = {"risk": "churn_prob DESC", "friction": "friction_index DESC", "name": "name ASC",
                 "id": "cust_id ASC", "spend": "annual_spend_usd DESC", "tenure": "tenure_months DESC"
                 }.get(sort, "churn_prob DESC")
        w = " AND ".join(where)
        frame, _ = self.df(f"""
            SELECT cust_id, name, tier, email, location, tenure_months, annual_spend_usd, preferred_channel,
                   churn_prob, risk_level, friction_index
            FROM {DB}.customers WHERE {w} ORDER BY {order}, cust_id ASC
            LIMIT {int(limit)} OFFSET {int(offset)}""")
        total = int(self.scalar(f"SELECT count() FROM {DB}.customers WHERE {w}"))
        return frame, total

    def last_event(self, person_id: str) -> dict | None:
        frame, _ = self.df(f"""
            SELECT session_id, toUnixTimestamp64Milli(ts) / 1000 AS ts FROM {DB}.events
            WHERE person_id = {lit(person_id)} ORDER BY ts DESC LIMIT 1""")
        return frame.iloc[0].to_dict() if len(frame) else None

    def insert_event(self, e: dict) -> None:
        def v(x):
            return "NULL" if x is None or (isinstance(x, float) and np.isnan(x)) else lit(x)

        self.execute(f"""
            INSERT INTO {DB}.events (event_id, person_id, session_id, ts, channel, event_type, issue_type,
                friction_score, sentiment, resolution_status, amount_usd, observed_cust_id, observed_email,
                observed_phone, observed_device_id, observed_cookie_id, observed_card_last4, observed_name,
                observed_ip, duration_sec, agent_id, location, payload_json)
            VALUES ({lit(e['event_id'])}, {lit(e['person_id'])}, {lit(e['session_id'])},
                fromUnixTimestamp64Milli(toInt64({int(e['ts'] * 1000)}), 'UTC'), {lit(e['channel'])},
                {lit(e['event_type'])}, {lit(e.get('issue_type', 'live_event'))}, {float(e['friction_score'])},
                {lit(e['sentiment'])}, {lit(e.get('resolution_status', 'pending'))}, NULL,
                {v(e.get('observed_cust_id'))}, {v(e.get('observed_email'))}, {v(e.get('observed_phone'))},
                {v(e.get('observed_device_id'))}, {v(e.get('observed_cookie_id'))},
                {v(e.get('observed_card_last4'))}, {v(e.get('observed_name'))}, {v(e.get('observed_ip'))},
                0, NULL, {lit(e.get('location', 'Live'))}, {lit(e.get('payload_json', '{}'))})""")

    def analytics_summary(self) -> dict:
        totals, meta = self.df(f"""
            SELECT count() AS events, uniqExact(person_id) AS persons, uniqExact(session_id) AS sessions,
                   countIf(resolution_status = 'failed') AS failed_events,
                   round(avg(friction_score), 4) AS avg_friction
            FROM {DB}.events""")
        by_channel, _ = self.df(f"""
            SELECT channel, count() AS events, round(avg(friction_score), 4) AS avg_friction,
                   round(countIf(resolution_status = 'failed') / count(), 4) AS failure_rate,
                   round(countIf(resolution_status = 'resolved') / count(), 4) AS resolution_rate
            FROM {DB}.events GROUP BY channel ORDER BY events DESC""")
        issues, _ = self.df(f"""
            SELECT issue_type, count() AS events, round(avg(friction_score), 4) AS avg_friction,
                   round(countIf(resolution_status = 'failed') / count(), 4) AS failure_rate
            FROM {DB}.events WHERE issue_type != 'live_event' GROUP BY issue_type ORDER BY events DESC LIMIT 12""")
        hotspots, _ = self.df(f"""
            SELECT channel, event_type, count() AS events, round(avg(friction_score), 4) AS avg_friction
            FROM {DB}.events WHERE friction_score >= 0.6 GROUP BY channel, event_type
            ORDER BY events DESC LIMIT 10""")
        sess, _ = self.df(f"""
            SELECT count() AS sessions, countIf(n_channels >= 2) AS cross_channel,
                   countIf(n_resolved > 0) AS resolved, countIf(n_resolved = 0 AND n_failed > 0) AS unresolved,
                   countIf(n_resolved = 0 AND n_failed = 0) AS pending
            FROM {DB}.sessions""")
        transitions, _ = self.df(f"""
            SELECT concat(prev, ' → ', channel) AS transition, count() AS n FROM (
                SELECT channel, lagInFrame(channel) OVER (PARTITION BY session_id ORDER BY ts
                    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS prev,
                    row_number() OVER (PARTITION BY session_id ORDER BY ts) AS rn
                FROM {DB}.events)
            WHERE rn > 1 AND prev != channel GROUP BY transition ORDER BY n DESC LIMIT 8""")
        risk, _ = self.df(f"SELECT risk_level, count() AS customers FROM {DB}.customers GROUP BY risk_level")
        hourly, _ = self.df(f"""
            SELECT toHour(ts) AS hour, count() AS events, round(avg(friction_score), 4) AS avg_friction
            FROM {DB}.events GROUP BY hour ORDER BY hour""")
        incidents = int(self.scalar(f"SELECT count() FROM {DB}.incidents"))
        return {
            "totals": {**totals.iloc[0].to_dict(), **sess.iloc[0].to_dict(), "friction_incidents": incidents},
            "by_channel": by_channel.to_dict("records"),
            "issues": issues.to_dict("records"),
            "hotspots": hotspots.to_dict("records"),
            "transitions": transitions.to_dict("records"),
            "risk_distribution": dict(zip(risk["risk_level"], risk["customers"].astype(int))),
            "hourly": hourly.to_dict("records"),
            "query_ms": meta,
        }

    def benchmark_timelines(self, person_ids: list[str], repeats: int = 1) -> dict:
        engine, wall, rows = [], [], []
        for _ in range(repeats):
            for pid in person_ids:
                frame, m = self.timeline(pid)
                engine.append(m["engine_ms"])
                wall.append(m["wall_ms"])
                rows.append(len(frame))
        e, w = np.array(engine), np.array(wall)
        return {
            "queries": len(engine), "avg_rows": round(float(np.mean(rows)), 1),
            "engine_ms_p50": round(float(np.percentile(e, 50)), 3),
            "engine_ms_p95": round(float(np.percentile(e, 95)), 3),
            "engine_ms_mean": round(float(e.mean()), 3),
            "wall_ms_p50": round(float(np.percentile(w, 50)), 3),
            "wall_ms_p95": round(float(np.percentile(w, 95)), 3),
        }


def run(log=print) -> dict:
    """Pipeline step: load events, sessions, incidents and scored customers into ClickHouse."""
    events = pd.read_parquet(config.DATA_DIR / "events.parquet")
    stitched = pd.read_parquet(config.FLINK_DIR / "stitched_events.parquet")
    sessions = pd.read_parquet(config.FLINK_DIR / "sessions.parquet")
    incidents = pd.read_parquet(config.FLINK_DIR / "incidents.parquet")
    customers = pd.read_parquet(config.DATA_DIR / "customers.parquet")
    scores = pd.read_parquet(config.MODEL_DIR / "churn_scores.parquet")

    ev = events.drop(columns=["true_cust_id", "true_journey_id", "journey_step", "arrival_ts", "is_breakpoint",
                              "ts_iso"]).merge(stitched, on="event_id", how="left")
    ev["session_id"] = ev["session_id"].fillna(ev["person_id"] + "#late")
    ev["ts"] = pd.to_datetime(ev["ts"], unit="s", utc=True)
    ev["duration_sec"] = ev["duration_sec"].astype("uint32")
    ev["friction_score"] = ev["friction_score"].astype("float32")

    sess = sessions.rename(columns={})[["session_id", "person_id", "session_start", "session_end", "n_events",
                                        "n_channels", "max_friction", "mean_friction", "n_failed", "n_resolved"]]
    inc = incidents[["incident_id", "person_id", "start", "end", "max_friction", "windows", "n_failed",
                     "n_assisted"]]
    cust = customers[["cust_id", "name", "tier", "email", "phone", "card_last4", "location", "household_id",
                      "tenure_months", "annual_spend_usd", "preferred_channel"]].merge(scores, on="cust_id")

    store = ClickHouseStore()
    store.reset()
    staging = config.ARTIFACTS / "staging"
    t0 = time.time()
    counts = {
        "events": store.load_parquet("events", ev, staging),
        "sessions": store.load_parquet("sessions", sess, staging),
        "incidents": store.load_parquet("incidents", inc, staging),
        "customers": store.load_parquet("customers", cust, staging),
    }
    load_seconds = time.time() - t0

    # timeline latency: warm up, then time 500 random customers
    rng = np.random.default_rng(0)
    sample = rng.choice(cust["cust_id"].values, size=min(500, len(cust)), replace=False).tolist()
    store.benchmark_timelines(sample[:50])
    bench = store.benchmark_timelines(sample)
    agg_sql = f"SELECT channel, avg(friction_score) FROM {DB}.events GROUP BY channel"
    agg_runs = [store.df(agg_sql)[1] for _ in range(7)][2:]  # 2 warm-up runs, median of 5
    agg_meta = {"query": "avg friction by channel over every event row",
                "engine_ms_median": round(float(np.median([r["engine_ms"] for r in agg_runs])), 3),
                "wall_ms_median": round(float(np.median([r["wall_ms"] for r in agg_runs])), 3)}
    metrics = {"engine": "ClickHouse (chDB embedded, MergeTree ORDER BY (person_id, ts))",
               "rows": counts, "load_seconds": round(load_seconds, 1), "timeline_query": bench,
               "full_scan_aggregation_ms": agg_meta}
    log(str(metrics))
    return metrics
