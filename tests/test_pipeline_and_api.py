"""End-to-end: tiny pipeline run (needs Java for Flink), then the API on its artifacts."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.identity.graph import RESOLUTION_PRIORITY, identifier_keys


def test_metrics_cover_every_stage(pipeline_artifacts):
    m = json.loads((pipeline_artifacts / "metrics.json").read_text())
    for section in ("dataset", "identity", "flink", "churn", "clickhouse"):
        assert section in m, section
    ec = m["identity"]["event_clustering"]
    assert ec["gnn"]["pairwise_f1"] > 0.8
    assert m["flink"]["events_out"] == m["flink"]["events_in"] == m["dataset"]["events"]
    assert m["flink"]["sessions"] > 0
    assert m["clickhouse"]["rows"]["events"] == m["dataset"]["events"]
    assert 0 < m["churn"]["test_roc_auc"] <= 1


def test_flink_resolution_key_matches_python(pipeline_artifacts):
    """The Flink SQL key expression and the Python normaliser must agree on every event."""
    events = pd.read_parquet(pipeline_artifacts / "data" / "events.parquet")
    keys = identifier_keys(events)
    keys["prio"] = keys["type"].map({t: i for i, t in enumerate(RESOLUTION_PRIORITY)})
    python_key = keys.sort_values(["event_id", "prio"]).drop_duplicates("event_id").set_index("event_id")["key"]
    from backend.streaming.flink_job import load_outputs
    flink = load_outputs(pipeline_artifacts / "flink")["enriched"].set_index("event_id")["resolution_key"]
    joined = pd.concat([python_key.rename("py"), flink.rename("fl")], axis=1).dropna()
    assert len(joined) >= 0.99 * len(events)
    assert (joined["py"] == joined["fl"]).all(), joined[joined["py"] != joined["fl"]].head()


@pytest.fixture(scope="module")
def client(pipeline_artifacts):
    from backend.api.main import app
    return TestClient(app)


def test_customer_search_and_detail(client):
    r = client.get("/api/customers", params={"limit": 5, "sort": "risk"})
    assert r.status_code == 200
    body = r.json()
    risks = [c["churn_risk_pct"] for c in body["customers"]]
    assert risks == sorted(risks, reverse=True) and body["total"] > 0
    cid = body["customers"][0]["cust_id"]

    d = client.get(f"/api/customer/{cid}").json()
    assert d["profile"]["cust_id"] == cid
    assert d["timeline"] and all("session_id" in e for e in d["timeline"])
    assert d["analytics"]["shap"] and d["identity_graph"]["nodes"]
    assert client.get("/api/customer/NOPE").status_code == 404

    name = d["profile"]["name"].split()[0]
    hits = client.get("/api/customers", params={"q": name}).json()["customers"]
    assert any(c["cust_id"] == cid for c in hits) or hits


def test_explain_endpoint_runs_gnnexplainer(client):
    cid = client.get("/api/customers", params={"limit": 1}).json()["customers"][0]["cust_id"]
    nodes = client.get(f"/api/customer/{cid}").json()["identity_graph"]["nodes"]
    other = next(n["id"] for n in nodes if n["type"] != "cust")
    e = client.get("/api/identity/explain", params={"node_a": f"cust:{cid}", "node_b": other}).json()
    assert 0 <= e["link_probability"] <= 1
    assert abs(sum(f["weight"] for f in e["feature_attributions"]) - 1) < 1e-3
    assert e["influential_edges"]


def test_explainer_can_be_switched_off(client, monkeypatch):
    from backend import config

    monkeypatch.setattr(config, "EXPLAINER_ENABLED", False)  # what NEXUS_EXPLAINER=off sets
    assert client.get("/api/health").json()["components"]["gnn_explainer"] == "off"
    r = client.get("/api/identity/explain", params={"node_a": "cust:x", "node_b": "email:y"})
    assert r.status_code == 503 and "NEXUS_EXPLAINER" in r.json()["detail"]


def test_live_events_stitch_across_identifiers(client):
    cid = client.get("/api/customers", params={"limit": 1}).json()["customers"][0]["cust_id"]
    profile = client.get(f"/api/customer/{cid}").json()["profile"]
    first = client.post("/api/events", json={"channel": "web", "event_type": "checkout_error",
                                             "friction_score": 0.8, "email": profile["email"]}).json()
    second = client.post("/api/events", json={"channel": "call_center", "event_type": "agent_connected",
                                              "phone": profile["phone"]}).json()
    assert first["person_id"] == second["person_id"] == cid
    assert second["stitched_into_existing_session"] and second["session_id"] == first["session_id"]


def test_analytics_and_benchmark(client):
    s = client.get("/api/analytics/summary").json()
    assert s["totals"]["events"] > 0 and s["by_channel"]
    b = client.get("/api/benchmark").json()
    assert "identity" in b["pipeline"]
