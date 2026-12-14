import numpy as np
import pandas as pd

from backend.data.generator import generate
from backend.identity.gnn import deterministic_links
from backend.identity.graph import build_identity_graph, identifier_keys, pairwise_scores, resolve_events


def _events(rows):
    cols = ["event_id", "true_cust_id", "channel", "ts", "observed_cust_id", "observed_email", "observed_phone",
            "observed_device_id", "observed_cookie_id", "observed_card_last4", "observed_name", "observed_ip"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])


def test_identifier_keys_are_normalised():
    df = _events([{"event_id": "e1", "observed_email": " Isla.Sato@Gmail.com ", "observed_phone": "+1 (718) 354-1000",
                   "observed_card_last4": "0042", "observed_name": "Isla O'Sato"}])
    keys = set(identifier_keys(df)["key"])
    assert keys == {"email:isla.sato@gmail.com", "phone:17183541000", "cardname:0042|isla osato"}


def test_graph_edges_and_sharing_signal():
    df = _events([
        {"event_id": "e1", "true_cust_id": "A", "channel": "app", "ts": 1.0, "observed_cust_id": "A",
         "observed_device_id": "d1"},
        {"event_id": "e2", "true_cust_id": "A", "channel": "web", "ts": 2.0, "observed_device_id": "d1",
         "observed_cookie_id": "c1", "observed_ip": "1.1.1.1"},
        {"event_id": "e3", "true_cust_id": "B", "channel": "web", "ts": 3.0, "observed_cust_id": "B",
         "observed_ip": "1.1.1.1"},
    ])
    g = build_identity_graph(df)
    nodes, edges = g["nodes"], g["edges"]
    key = dict(zip(nodes["key"], nodes.index))
    pairs = {(nodes["key"][s], nodes["key"][d]) for s, d in zip(edges["src"], edges["dst"])}
    pairs = {tuple(sorted(p)) for p in pairs}
    assert ("cust:A", "device:d1") in pairs
    assert ("cookie:c1", "ip:1.1.1.1") in pairs and ("cust:B", "ip:1.1.1.1") in pairs
    assert len(edges) == 5
    # the IP is seen with A's device and B's account: impure, so links through it are negatives
    assert nodes.loc[key["ip:1.1.1.1"], "purity"] == 0.5
    ip_edges = edges[(edges["src"] == key["ip:1.1.1.1"]) | (edges["dst"] == key["ip:1.1.1.1"])]
    assert (ip_edges["label"] == 0).all()
    assert g["x"].shape == (len(nodes), 32)


def test_pairwise_scores_known_answer():
    s = pairwise_scores(pd.Series([1, 1, 2, 2]), pd.Series([1, 1, 1, 2]))
    assert s["pairwise_precision"] == round(1 / 3, 4)  # 3 predicted pairs, 1 correct
    assert s["pairwise_recall"] == 0.5                 # 2 true pairs, 1 found


def test_deterministic_rules():
    nodes = pd.DataFrame({"type": ["cust", "device", "ip", "device", "cust", "cookie"],
                          "customer_neighbours": [0, 1, 1, 2, 0, 0]})
    edges = pd.DataFrame({"src": [0, 0, 0, 4, 1], "dst": [1, 2, 3, 3, 5]})
    # keep cust-device; drop cust-IP, the device shared by two customers, and unanchored device-cookie
    assert deterministic_links(nodes, edges).tolist() == [True, False, False, False, False]


def test_resolve_events_prefers_strongest_identifier():
    en = pd.DataFrame({"event_id": ["e1", "e1", "e2"], "node": [0, 1, 2], "type": ["ip", "cust", "cookie"]})
    clusters = np.array([10, 20, 30])
    assert resolve_events(en, clusters).to_dict() == {"e1": 20, "e2": 30}


def test_generator_is_deterministic_and_noisy(tmp_path):
    m1 = generate(150, seed=11, out_dir=tmp_path / "a")
    m2 = generate(150, seed=11, out_dir=tmp_path / "b")
    e1 = pd.read_parquet(tmp_path / "a" / "events.parquet")
    e2 = pd.read_parquet(tmp_path / "b" / "events.parquet")
    pd.testing.assert_frame_equal(e1, e2)
    assert m1 == {**m2, "generation_seconds": m1["generation_seconds"]}
    assert m1["events_arriving_out_of_order"] > 0
    assert 0.2 < m1["anonymous_event_share"] < 0.6
    assert set(e1["channel"]) == {"app", "web", "call_center", "in_person"}


def test_pairwise_scores_held_out_subset_counts_cross_merges():
    # customer A is held out; one of B's events was wrongly merged into A's cluster
    s = pairwise_scores(pd.Series(["A", "A", "B", "B"]), pd.Series([1, 1, 1, 2]),
                        eval_mask=[True, True, False, False])
    assert s["pairwise_recall"] == 1.0
    assert s["pairwise_precision"] == round(1 / 3, 4)  # the A-B pairs count as false merges
