"""
Identity graph construction.

Every distinct observed identifier value becomes a node (``email:...``,
``device:...``, ``cardname:4821|isla sato`` ...). Two identifiers are joined by
an edge when they were captured together on the same event. The edge records
how often that happened, how many of those events were authenticated, and
across how many channels.

Ground truth is attached for training only: a node's *owner* is the customer
behind most of its events, and *purity* is that customer's share. An edge is a
positive (same identity) when both endpoints have the same owner and both are
pure (>= 0.8). Links into shared hubs (carrier CGNAT IPs, office IPs, a
household's shared tablet) are negatives: merging through them would fuse
different people.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

ID_TYPES = ["cust", "email", "phone", "device", "cookie", "cardname", "ip"]
# when an event's identifiers end up in different clusters, the strongest wins
RESOLUTION_PRIORITY = ["cust", "email", "phone", "device", "cardname", "cookie", "ip"]
CHANNELS = ["app", "web", "call_center", "in_person"]
STRING_DIMS = 16
PURITY_THRESHOLD = 0.8

FEATURE_NAMES = (
    [f"type_{t}" for t in ID_TYPES]
    + ["log_event_count", "log_degree", "log_customer_neighbours"]
    + [f"share_{c}" for c in CHANNELS]
    + ["share_authenticated", "log_active_days"]
    + [f"string_sig_{i}" for i in range(STRING_DIMS)]
)
EDGE_FEATURE_NAMES = ["log_cooccurrence", "share_authenticated", "n_channels", "log_span_days"]


def _norm_name(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()


def identifier_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Long table (event_id, type, key) of normalised identifier keys for each event."""
    parts = []

    def add(t: str, values: pd.Series) -> None:
        m = values.notna() & (values.astype(str) != "")
        parts.append(pd.DataFrame({"event_id": df.loc[m, "event_id"].values, "type": t,
                                   "key": t + ":" + values[m].astype(str).values}))

    add("cust", df["observed_cust_id"])
    add("email", df["observed_email"].str.lower().str.strip())
    add("phone", df["observed_phone"].str.replace(r"\D", "", regex=True))
    add("device", df["observed_device_id"])
    add("cookie", df["observed_cookie_id"])
    add("ip", df["observed_ip"])
    card = df["observed_card_last4"].fillna("????").astype(str).str.zfill(4).str[-4:]
    name = _norm_name(df["observed_name"].fillna(""))
    has = df["observed_card_last4"].notna() | df["observed_name"].notna()
    add("cardname", (card + "|" + name).where(has))
    return pd.concat(parts, ignore_index=True)


def _string_signature(keys: pd.Series, types: pd.Series) -> np.ndarray:
    """Hashed character-trigram vector for typed identifiers (email local part, names).

    Typo variants of the same email or name land close together, which lets the
    GNN see that ``isla.sato@`` and ``isla.stao@`` are probably the same person.
    Random IDs (cookies, devices, IPs) get a zero vector.
    """
    out = np.zeros((len(keys), STRING_DIMS), dtype=np.float32)
    for i, (k, t) in enumerate(zip(keys, types)):
        if t == "email":
            s = k.split(":", 1)[1].split("@")[0]
        elif t == "cardname":
            s = k.split("|", 1)[1]
        else:
            continue
        s = re.sub(r"[^a-z]", "", s)
        grams = [s[j:j + 3] for j in range(max(1, len(s) - 2))]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest()[:8], 16)
            out[i, h % STRING_DIMS] += 1.0
        n = np.linalg.norm(out[i])
        if n:
            out[i] /= n
    return out


def build_identity_graph(events: pd.DataFrame, with_labels: bool = True) -> dict:
    """Build node/edge tables and model-ready arrays from an events frame."""
    ids = identifier_keys(events)
    ev = events.set_index("event_id")
    ids = ids.join(ev[["channel", "ts", "true_cust_id"]] if "true_cust_id" in ev else ev[["channel", "ts"]],
                   on="event_id")
    authed = events.set_index("event_id")["observed_cust_id"].notna()
    ids["auth"] = ids["event_id"].map(authed).astype(bool)

    node_keys, node_codes = np.unique(ids["key"].values, return_inverse=True)
    ids["node"] = node_codes
    n_nodes = len(node_keys)

    nodes = pd.DataFrame({"key": node_keys})
    nodes["type"] = nodes["key"].str.split(":", n=1).str[0]
    nodes["value"] = nodes["key"].str.split(":", n=1).str[1]
    g = ids.groupby("node")
    nodes["n_events"] = g.size()
    nodes["share_authenticated"] = g["auth"].mean()
    nodes["first_ts"] = g["ts"].min()
    nodes["last_ts"] = g["ts"].max()
    ch = pd.crosstab(ids["node"], ids["channel"], normalize="index").reindex(columns=CHANNELS, fill_value=0)
    for c in CHANNELS:
        nodes[f"share_{c}"] = ch[c].values

    # edges: identifier pairs captured on the same event (integer codes keep the self-join small)
    m = pd.DataFrame({"ev": pd.factorize(ids["event_id"])[0].astype(np.int32),
                      "node": ids["node"].astype(np.int32).values,
                      "ch": pd.Categorical(ids["channel"], categories=CHANNELS).codes.astype(np.int8),
                      "ts": ids["ts"].values, "auth": ids["auth"].values})
    pairs = m.merge(m[["ev", "node"]], on="ev", suffixes=("_a", "_b"))
    pairs = pairs[pairs["node_a"] < pairs["node_b"]]
    eg = pairs.groupby(["node_a", "node_b"])
    edges = eg.agg(count=("ev", "size"), auth=("auth", "mean"), n_channels=("ch", "nunique"),
                   first_ts=("ts", "min"), last_ts=("ts", "max")).reset_index()
    del pairs
    edges = edges.rename(columns={"node_a": "src", "node_b": "dst"})

    deg = np.bincount(np.concatenate([edges["src"], edges["dst"]]), minlength=n_nodes)
    nodes["degree"] = deg
    is_cust = (nodes["type"] == "cust").values
    cust_nb = np.bincount(edges["dst"][is_cust[edges["src"]]], minlength=n_nodes) + \
        np.bincount(edges["src"][is_cust[edges["dst"]]], minlength=n_nodes)
    nodes["customer_neighbours"] = cust_nb

    # features
    type_onehot = pd.get_dummies(nodes["type"]).reindex(columns=ID_TYPES, fill_value=0).values.astype(np.float32)
    numeric = np.column_stack([
        np.log1p(nodes["n_events"]), np.log1p(nodes["degree"]), np.log1p(nodes["customer_neighbours"]),
        nodes[[f"share_{c}" for c in CHANNELS]].values, nodes["share_authenticated"],
        np.log1p((nodes["last_ts"] - nodes["first_ts"]) / 86400),
    ]).astype(np.float32)
    x = np.hstack([type_onehot, numeric, _string_signature(nodes["key"], nodes["type"])]).astype(np.float32)
    edge_attr = np.column_stack([
        np.log1p(edges["count"]), edges["auth"], edges["n_channels"],
        np.log1p((edges["last_ts"] - edges["first_ts"]) / 86400),
    ]).astype(np.float32)

    out = {"nodes": nodes, "edges": edges, "x": x, "edge_attr": edge_attr,
           "event_nodes": ids[["event_id", "node", "type"]]}

    if with_labels and "true_cust_id" in ids:
        own = ids.groupby(["node", "true_cust_id"]).size().rename("n").reset_index()
        own = own.sort_values(["node", "n"], ascending=[True, False])
        top = own.drop_duplicates("node").set_index("node")
        nodes["owner"] = top["true_cust_id"]
        nodes["purity"] = top["n"] / nodes["n_events"]
        o, p = nodes["owner"].values, nodes["purity"].values
        s, d = edges["src"].values, edges["dst"].values
        edges["label"] = ((o[s] == o[d]) & (p[s] >= PURITY_THRESHOLD) & (p[d] >= PURITY_THRESHOLD)).astype(np.int8)
    return out


def components(n_nodes: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Connected-component label per node (union-find with path halving)."""
    parent = np.arange(n_nodes)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(src.tolist(), dst.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n_nodes)])


def resolve_events(event_nodes: pd.DataFrame, node_cluster: np.ndarray) -> pd.Series:
    """Cluster id per event: the cluster of its highest-priority identifier."""
    en = event_nodes.copy()
    en["prio"] = en["type"].map({t: i for i, t in enumerate(RESOLUTION_PRIORITY)})
    en = en.sort_values(["event_id", "prio"]).drop_duplicates("event_id")
    return pd.Series(node_cluster[en["node"].values], index=en["event_id"].values, name="cluster")


def pairwise_scores(true_ids: pd.Series, pred_ids: pd.Series, eval_mask=None) -> dict:
    """Exact pairwise precision / recall / F1 of an event clustering against ground truth.

    With ``eval_mask`` (whole customers only), scores are restricted to pairs that involve at
    least one evaluated event, so a held-out customer wrongly merged into a training
    customer's cluster still counts as a false merge.
    """
    df = pd.DataFrame({"t": true_ids.values, "p": pred_ids.values})
    df["e"] = True if eval_mask is None else np.asarray(eval_mask, dtype=bool)

    def pairs(counts: pd.Series) -> float:
        c = counts.values.astype(np.float64)
        return float((c * (c - 1) / 2).sum())

    ev = df[df["e"]]
    tp = pairs(ev.groupby(["t", "p"]).size())
    true_pairs = pairs(ev.groupby("t").size())
    pred_pairs = pairs(df.groupby("p").size()) - pairs(df[~df["e"]].groupby("p").size())
    precision = tp / pred_pairs if pred_pairs else 1.0
    recall = tp / true_pairs if true_pairs else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"pairwise_precision": round(precision, 4), "pairwise_recall": round(recall, 4),
            "pairwise_f1": round(f1, 4), "n_clusters": int(ev["p"].nunique()),
            "n_true_customers": int(ev["t"].nunique()), "n_events": int(len(ev))}
