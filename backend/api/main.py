"""
NexusStitch 360 API.

Serves the analyst dashboard from the artifacts the pipeline produced:
ClickHouse (chDB) for timelines and analytics, Neo4j (or the local parquet
fallback) for identity subgraphs, the trained GNN for on-demand GNNExplainer
attributions, and LightGBM churn scores with SHAP contributions.

Run the pipeline first:  python -m backend.pipeline --scale small
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import config
from backend.identity.graph import RESOLUTION_PRIORITY, identifier_keys
from backend.storage.clickhouse_store import ClickHouseStore
from backend.storage.neo4j_store import connect_graph_store

app = FastAPI(title="NexusStitch 360", version="3.0.0",
              description="Cross-channel identity resolution and event-stitching platform")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class _State:
    def __init__(self):
        if not (config.CLICKHOUSE_DIR / "data").exists() and not any(config.CLICKHOUSE_DIR.glob("*")):
            raise RuntimeError("No pipeline artifacts found. Run: python -m backend.pipeline --scale small")
        self.ch = ClickHouseStore()
        self.graph = connect_graph_store()
        self.metrics = json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else {}
        meta = config.DATA_DIR / "dataset_metadata.json"
        self.dataset = json.loads(meta.read_text()) if meta.exists() else {}
        nodes = pd.read_parquet(config.GRAPH_DIR / "nodes.parquet", columns=["key", "person_id"])
        self.key_to_person = dict(zip(nodes["key"], nodes["person_id"]))
        self.key_to_idx = {k: i for i, k in enumerate(nodes["key"])}
        self._explain = None
        self._explain_lock = threading.Lock()
        self.sockets: list[WebSocket] = []

    def explainer(self):
        """Load the GNN and graph tensors on first use (imports torch)."""
        with self._explain_lock:
            if self._explain is None:
                from backend.identity.gnn import IdentityResolver, _standardise

                resolver = IdentityResolver.load(config.MODEL_DIR / "identity_gnn.pt")
                x, _ = _standardise(np.load(config.GRAPH_DIR / "x.npy"), resolver.stats)
                edges = pd.read_parquet(config.GRAPH_DIR / "edges.parquet", columns=["src", "dst"])
                keys = pd.read_parquet(config.GRAPH_DIR / "nodes.parquet", columns=["key"])["key"].values
                self._explain = (resolver, x, edges, np.load(config.GRAPH_DIR / "edge_attr.npy"), keys)
            return self._explain


STATE: _State | None = None


def state() -> _State:
    global STATE
    if STATE is None:
        STATE = _State()
    return STATE


def _clean(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        # float32 columns come back as e.g. 0.25819998; 4 decimals is plenty for display
        return None if (math.isnan(v) or math.isinf(v)) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


def _records(frame: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in frame.to_dict("records")]


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    s = state()
    return {
        "status": "ok",
        "time": time.time(),
        "components": {
            "olap_store": "ClickHouse (chDB embedded)",
            "graph_store": "Neo4j" if s.graph.kind == "neo4j" else "local parquet (Neo4j not reachable)",
            "identity_model": "PyTorch Geometric GraphSAGE link predictor + GNNExplainer",
            "gnn_explainer": "on" if config.EXPLAINER_ENABLED else "off",
            "churn_model": "LightGBM + SHAP",
            "stream_processor": "Apache Flink (batch replay of the event stream in the pipeline)",
        },
        "dataset": s.dataset,
    }


@app.get("/api/customers")
def list_customers(q: str = "", risk: str = "ALL", tier: str = "ALL", sort: str = "risk",
                   limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    frame, total = state().ch.search_customers(q=q.strip(), risk=risk.upper(), tier=tier, sort=sort,
                                               limit=limit, offset=offset)
    frame = frame.assign(churn_risk_pct=(frame["churn_prob"].astype(float) * 100).round(1),
                         friction_index=frame["friction_index"].astype(float).round(1)).drop(columns=["churn_prob"])
    return {"total": total, "offset": offset, "limit": limit, "customers": _records(frame)}


@app.get("/api/customer/{cust_id}")
def customer_detail(cust_id: str):
    s = state()
    row = s.ch.customer(cust_id)
    if row is None:
        raise HTTPException(404, "Customer not found")
    timeline, t_meta = s.ch.timeline(cust_id)
    events = []
    id_cols = [c for c in timeline.columns if c.startswith("observed_")]
    for r in _records(timeline):
        r["identifiers"] = {c.replace("observed_", ""): r.pop(c) for c in id_cols if r.get(c) is not None}
        for c in id_cols:
            r.pop(c, None)
        try:
            r["payload"] = json.loads(r.pop("payload_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            r["payload"] = {}
        events.append(r)
    graph = s.graph.subgraph(cust_id)
    base = s.metrics.get("churn", {}).get("explanations", {}).get("base_risk_pct")
    return {
        "cust_id": cust_id,
        "profile": {k: _clean(row[k]) for k in ("cust_id", "name", "tier", "email", "phone", "card_last4",
                                                "location", "household_id", "tenure_months",
                                                "annual_spend_usd", "preferred_channel")},
        "analytics": {
            "churn_risk_pct": round(float(row["churn_prob"]) * 100, 1),
            "risk_level": row["risk_level"],
            "friction_index": round(float(row["friction_index"]), 1),
            "next_best_action": row["next_best_action"],
            "friction_risk_points": round(float(row["friction_risk_points"]), 2),
            "base_risk_pct": base,
            "shap": json.loads(row["shap"]),
            "model": "LightGBM churn model, SHAP TreeExplainer",
        },
        "timeline": events,
        "sessions": _records(s.ch.sessions_for(cust_id)),
        "incidents": _records(s.ch.incidents_for(cust_id)),
        "identity_graph": graph,
        "query_ms": {"clickhouse_timeline": t_meta, "graph_subgraph": graph.get("query_ms")},
    }


@app.get("/api/identity/explain")
def explain_link(node_a: str = Query(...), node_b: str = Query(...)):
    if not config.EXPLAINER_ENABLED:  # checked before the import below, which loads PyTorch
        raise HTTPException(503, "GNNExplainer is turned off on this server (NEXUS_EXPLAINER=off) because PyTorch "
                                 "needs more memory than the host has. Run the project locally to use it.")
    from backend.identity.gnn import explain_pair

    s = state()
    if node_a not in s.key_to_idx or node_b not in s.key_to_idx:
        raise HTTPException(404, "Unknown identifier key (expected e.g. 'cust:CUST_100001')")
    resolver, x, edges, edge_attr, keys = s.explainer()
    return explain_pair(resolver, x, edges, edge_attr, keys, s.key_to_idx[node_a], s.key_to_idx[node_b])


@app.get("/api/analytics/summary")
def analytics_summary():
    return json.loads(json.dumps(state().ch.analytics_summary(), default=_clean))


@app.get("/api/benchmark")
def benchmark():
    s = state()
    recent = np.array(s.ch.query_log[-200:]) if s.ch.query_log else np.array([])
    return {
        "pipeline": s.metrics,
        "dataset": s.dataset,
        "live": {
            "graph_store": s.graph.kind,
            "clickhouse_queries_since_start": len(s.ch.query_log),
            "clickhouse_engine_ms_p50": round(float(np.percentile(recent, 50)), 3) if len(recent) else None,
        },
    }


class LiveEvent(BaseModel):
    channel: str = Field(pattern="^(app|web|call_center|in_person)$")
    event_type: str
    friction_score: float = Field(0.2, ge=0, le=1)
    sentiment: str = "neutral"
    resolution_status: str = "pending"
    cust_id: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    device_id: Optional[str] = None
    cookie_id: Optional[str] = None
    card_last4: Optional[str] = None
    name: Optional[str] = None
    ip: Optional[str] = None
    payload: Optional[dict] = None


@app.post("/api/events")
async def ingest_event(evt: LiveEvent):
    """Online ingest: resolve identity with the GNN's identifier map, then apply the same
    30-minute session rule the Flink job uses, and write the event to ClickHouse."""
    s = state()
    now = time.time()
    event_id = f"live_{int(now * 1000)}"
    row = pd.DataFrame([{
        "event_id": event_id, "observed_cust_id": evt.cust_id, "observed_email": evt.email,
        "observed_phone": evt.phone, "observed_device_id": evt.device_id, "observed_cookie_id": evt.cookie_id,
        "observed_card_last4": evt.card_last4, "observed_name": evt.name, "observed_ip": evt.ip,
    }])
    keys = identifier_keys(row)
    if keys.empty:
        raise HTTPException(422, "Provide at least one identifier")
    keys["prio"] = keys["type"].map({t: i for i, t in enumerate(RESOLUTION_PRIORITY)})
    keys = keys.sort_values("prio")
    matched = [(k, s.key_to_person[k]) for k in keys["key"] if k in s.key_to_person]
    resolution_key, person_id = matched[0] if matched else (keys["key"].iloc[0], f"UNRESOLVED_{keys['key'].iloc[0]}")

    last = s.ch.last_event(person_id)
    gap_ok = last is not None and now - float(last["ts"]) <= config.SESSION_GAP_MINUTES * 60
    session_id = last["session_id"] if gap_ok else f"{person_id}#{int(now * 1000)}"
    record = {
        "event_id": event_id, "person_id": person_id, "session_id": session_id, "ts": now,
        "channel": evt.channel, "event_type": evt.event_type, "friction_score": evt.friction_score,
        "sentiment": evt.sentiment, "resolution_status": evt.resolution_status,
        "observed_cust_id": evt.cust_id, "observed_email": evt.email, "observed_phone": evt.phone,
        "observed_device_id": evt.device_id, "observed_cookie_id": evt.cookie_id,
        "observed_card_last4": evt.card_last4, "observed_name": evt.name, "observed_ip": evt.ip,
        "location": {"app": "Mobile App", "web": "Web Portal", "call_center": "Contact Center",
                     "in_person": "Service Desk"}[evt.channel],
        "payload_json": json.dumps(evt.payload or {}),
    }
    s.ch.insert_event(record)
    result = {
        "status": "ingested", "event_id": event_id, "person_id": person_id, "resolution_key": resolution_key,
        "matched_identifiers": [k for k, _ in matched], "session_id": session_id,
        "stitched_into_existing_session": bool(gap_ok),
        "seconds_since_previous_event": round(now - float(last["ts"]), 1) if last else None,
    }
    message = json.dumps({"type": "LIVE_EVENT", **result, "channel": evt.channel, "event_type": evt.event_type})
    for ws in list(s.sockets):
        try:
            await ws.send_text(message)
        except Exception:
            s.sockets.remove(ws)
    return result


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    s = state()
    s.sockets.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        if ws in s.sockets:
            s.sockets.remove(ws)


# ── built frontend (production: single service) ──────────────────────────────
_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
if os.path.isdir(_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        return FileResponse(os.path.join(_DIST, "index.html"))
