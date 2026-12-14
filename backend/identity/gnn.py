"""
PyTorch Geometric GNN for probabilistic identity link prediction.

Model
    GraphSAGE encoder (2 layers, mean aggregation) over the identifier
    co-occurrence graph, followed by an MLP decoder that scores a candidate
    identifier pair from [h_u * h_v, |h_u - h_v|, edge features].
    Output is P(same person) for that pair.

Training
    Supervised on observed co-occurrence edges labelled with ground truth
    (see graph.py). Random 70/15/15 edge split; best epoch picked on
    validation PR-AUC. Full-batch on CPU.

Resolution
    Keep edges with P >= threshold, take connected components: each component
    is one resolved person. Compared against two baselines on the same events:
    naive components over every co-occurrence, and the deterministic rule set
    (anchored to an authenticated customer ID, no IPs, no shared identifiers)
    that the Neo4j layer runs as Cypher.

Explanation
    torch_geometric.explain.GNNExplainer on the pair's 2-hop neighbourhood,
    returning feature-group attributions and the identifier edges that drove
    the score.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch_geometric.nn import SAGEConv

from backend import config
from backend.identity.graph import (EDGE_FEATURE_NAMES, FEATURE_NAMES, build_identity_graph,
                                    pairwise_scores, resolve_events)


class IdentityLinkGNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.convs = nn.ModuleList(
            [SAGEConv(in_dim if i == 0 else hidden, hidden) for i in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = dropout
        self.decoder = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = F.relu(norm(x))
            x = F.dropout(x, self.dropout, self.training)
        return x

    def forward(self, x, edge_index, edge_label_index, edge_label_attr):
        h = self.encode(x, edge_index)
        hs, hd = h[edge_label_index[0]], h[edge_label_index[1]]
        return self.decoder(torch.cat([hs * hd, (hs - hd).abs(), edge_label_attr], dim=-1)).squeeze(-1)


def _standardise(x: np.ndarray, stats: dict | None = None) -> tuple[np.ndarray, dict]:
    if stats is None:
        stats = {"mean": x.mean(0).tolist(), "std": (x.std(0) + 1e-6).tolist()}
    return ((x - np.array(stats["mean"], dtype=np.float32)) / np.array(stats["std"], dtype=np.float32)
            ).astype(np.float32), stats


def _components(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    adj = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    return connected_components(adj, directed=False)[1]


def _event_scores(events: pd.DataFrame, event_nodes: pd.DataFrame, labels: np.ndarray,
                  eval_customers: set | None = None) -> dict:
    pred = resolve_events(event_nodes, labels)
    e = events[["event_id", "true_cust_id"]].copy()
    e["pred"] = e["event_id"].map(pred)
    missing = e["pred"].isna()  # events with no identifiers at all stay singletons
    e.loc[missing, "pred"] = -(np.arange(missing.sum()) + 1)
    mask = None if eval_customers is None else e["true_cust_id"].isin(eval_customers).values
    return pairwise_scores(e["true_cust_id"], e["pred"].astype(np.int64), mask)


def household_split(nodes: pd.DataFrame, edges: pd.DataFrame, customers: pd.DataFrame,
                    seed: int = 7) -> tuple[np.ndarray, set]:
    """Edge split (0 train / 1 val / 2 test) grouped by household, so no household spans splits.

    An edge belongs to its endpoints' household when both endpoints are owned by members of
    the same household; edges that cross households (carrier NAT IPs, office IPs) are split at
    random. Returns the edge split and the set of held-out test customers.
    """
    hh = customers.set_index("cust_id")["household_id"]
    households = hh.unique()
    rng = np.random.default_rng(seed)
    r = rng.random(len(households))
    assign = pd.Series(np.where(r < 0.7, 0, np.where(r < 0.85, 1, 2)), index=households)
    owner_hh = nodes["owner"].map(hh).values
    s_h, d_h = owner_hh[edges["src"].values], owner_hh[edges["dst"].values]
    same = s_h == d_h
    split = rng.choice(3, size=len(edges), p=[0.7, 0.15, 0.15])
    split[same] = assign.reindex(s_h[same]).values
    test_customers = set(hh.index[hh.map(assign).values == 2])
    return split.astype(int), test_customers


def deterministic_links(nodes: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    """Mask of edges the deterministic rules accept (mirrors the Neo4j Cypher rules)."""
    t = nodes["type"].values
    s, d = edges["src"].values, edges["dst"].values
    cust_s, cust_d = t[s] == "cust", t[d] == "cust"
    other = np.where(cust_s, d, s)
    anchored = cust_s ^ cust_d
    not_ip = t[other] != "ip"
    shared = nodes["customer_neighbours"].values[other] > 1
    return anchored & not_ip & ~shared


class IdentityResolver:
    """Train, evaluate, apply and explain the identity GNN."""

    def __init__(self, hidden: int = 64, layers: int = 2, epochs: int = 200, lr: float = 0.01,
                 threshold: float = config.LINK_THRESHOLD, seed: int = 7):
        self.hidden, self.layers, self.epochs, self.lr = hidden, layers, epochs, lr
        self.threshold, self.seed = threshold, seed
        self.model: IdentityLinkGNN | None = None
        self.stats: dict | None = None

    # ── data → tensors ──
    def _tensors(self, g: dict):
        x, self.stats = _standardise(g["x"], self.stats)
        ei = torch.tensor(np.vstack([g["edges"]["src"].values, g["edges"]["dst"].values]), dtype=torch.long)
        edge_index = torch.cat([ei, ei.flip(0)], dim=1)  # undirected message passing
        return torch.tensor(x), edge_index, ei, torch.tensor(g["edge_attr"])

    # ── training ──
    def fit(self, g: dict, split: np.ndarray | None = None, log=print) -> dict:
        torch.manual_seed(self.seed)
        x, edge_index, label_index, edge_attr = self._tensors(g)
        y = torch.tensor(g["edges"]["label"].values, dtype=torch.float32)
        n = len(y)
        if split is None:
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed))
            split = np.zeros(n, dtype=int)
            split[perm[int(0.7 * n): int(0.85 * n)].numpy()] = 1
            split[perm[int(0.85 * n):].numpy()] = 2
        tr, va, te = (torch.tensor(np.where(split == k)[0]) for k in (0, 1, 2))

        self.model = IdentityLinkGNN(x.shape[1], edge_attr.shape[1], self.hidden, self.layers)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        pos_weight = torch.tensor((y[tr] == 0).sum().item() / max(1, (y[tr] == 1).sum().item()))
        best = {"ap": -1.0}
        t0 = time.time()
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            opt.zero_grad()
            logits = self.model(x, edge_index, label_index[:, tr], edge_attr[tr])
            loss = F.binary_cross_entropy_with_logits(logits, y[tr], pos_weight=pos_weight)
            loss.backward()
            opt.step()
            if epoch % 5 == 0 or epoch == self.epochs:
                self.model.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(self.model(x, edge_index, label_index[:, va], edge_attr[va])).numpy()
                # model selection on PR-AUC of the rarer "different person" class
                ap = average_precision_score(1 - y[va].numpy(), 1 - pv)
                if ap > best["ap"]:
                    best = {"ap": ap, "epoch": epoch,
                            "state": {k: v.clone() for k, v in self.model.state_dict().items()}}
                if epoch % 20 == 0:
                    log(f"  epoch {epoch:3d}  loss {loss.item():.4f}  val PR-AUC(neg) {ap:.4f}")
        self.model.load_state_dict(best["state"])
        train_seconds = time.time() - t0

        self.model.eval()
        with torch.no_grad():
            p_all = torch.sigmoid(self.model(x, edge_index, label_index, edge_attr)).numpy()
        yt, pt = y[te].numpy(), p_all[te.numpy()]
        pred = (pt >= self.threshold).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
        metrics = {
            "model": f"GraphSAGE x{self.layers} (hidden {self.hidden}) + MLP link decoder, PyTorch Geometric",
            "nodes": int(x.shape[0]), "edges": int(n), "node_features": int(x.shape[1]),
            "train_edges": int(len(tr)), "val_edges": int(len(va)), "test_edges": int(len(te)),
            "split": "by household (70/15/15); cross-household edges split at random",
            "negative_edge_share": round(float(1 - y.mean().item()), 4),
            "best_epoch": int(best["epoch"]), "train_seconds": round(train_seconds, 1),
            "test_roc_auc": round(float(roc_auc_score(yt, pt)), 4),
            "test_pr_auc": round(float(average_precision_score(yt, pt)), 4),
            "test_pr_auc_negative_class": round(float(average_precision_score(1 - yt, 1 - pt)), 4),
            "test_precision": round(float(prec), 4), "test_recall": round(float(rec), 4),
            "test_f1": round(float(f1), 4), "threshold": self.threshold,
        }
        self._edge_probs = p_all
        return metrics

    def predict_edges(self, g: dict) -> np.ndarray:
        x, edge_index, label_index, edge_attr = self._tensors(g)
        self.model.eval()
        with torch.no_grad():
            return torch.sigmoid(self.model(x, edge_index, label_index, edge_attr)).numpy()

    # ── resolution + evaluation against baselines ──
    def resolve(self, g: dict, events: pd.DataFrame, edge_probs: np.ndarray,
                eval_customers: set | None = None) -> tuple[pd.DataFrame, dict]:
        nodes, edges = g["nodes"], g["edges"]
        n = len(nodes)
        s, d = edges["src"].values, edges["dst"].values

        keep = edge_probs >= self.threshold
        gnn_labels = _components(n, s[keep], d[keep])
        det = deterministic_links(nodes, edges)
        det_labels = _components(n, s[det], d[det])
        naive_labels = _components(n, s, d)

        comparison = {}
        if "true_cust_id" in events:
            comparison = {
                "evaluated_on": "events of held-out test-household customers" if eval_customers
                else "all events",
                "naive_connected_components": _event_scores(events, g["event_nodes"], naive_labels,
                                                            eval_customers),
                "deterministic_rules": _event_scores(events, g["event_nodes"], det_labels, eval_customers),
                "gnn": _event_scores(events, g["event_nodes"], gnn_labels, eval_customers),
            }

        # name each resolved person after the CRM customer ID it contains (most events wins)
        nodes = nodes.assign(cluster=gnn_labels)
        cust_nodes = nodes[nodes["type"] == "cust"].sort_values("n_events", ascending=False)
        cluster_to_cust = cust_nodes.drop_duplicates("cluster").set_index("cluster")["value"]
        persons = pd.Series(gnn_labels).map(cluster_to_cust)
        anon = persons.isna()
        persons[anon] = "ANON_" + pd.Series(gnn_labels[anon.values]).astype(str).values
        nodes["person_id"] = persons.values
        return nodes, comparison

    # ── persistence ──
    def save(self, path: Path) -> None:
        torch.save({"state": self.model.state_dict(), "stats": self.stats,
                    "cfg": {"hidden": self.hidden, "layers": self.layers, "threshold": self.threshold,
                            "in_dim": self.model.convs[0].in_channels,
                            "edge_dim": self.model.decoder[0].in_features - 2 * self.hidden}}, path)

    @classmethod
    def load(cls, path: Path) -> "IdentityResolver":
        ck = torch.load(path, weights_only=False)
        r = cls(hidden=ck["cfg"]["hidden"], layers=ck["cfg"]["layers"], threshold=ck["cfg"]["threshold"])
        r.model = IdentityLinkGNN(ck["cfg"]["in_dim"], ck["cfg"]["edge_dim"], r.hidden, r.layers)
        r.model.load_state_dict(ck["state"])
        r.model.eval()
        r.stats = ck["stats"]
        return r


# ── GNNExplainer ──────────────────────────────────────────────────────────────

class _ExplainWrapper(nn.Module):
    """Edge-level wrapper so torch_geometric.explain can mask x and edge_index."""

    def __init__(self, model: IdentityLinkGNN, pair_attr: torch.Tensor):
        super().__init__()
        self.model, self.pair_attr = model, pair_attr

    def forward(self, x, edge_index, edge_label_index):
        return self.model(x, edge_index, edge_label_index, self.pair_attr.expand(edge_label_index.shape[1], -1))


def _feature_group(name: str) -> str:
    if name.startswith("type_"):
        return "identifier type"
    if name.startswith("string_sig_"):
        return "string similarity (typo-tolerant trigrams)"
    if name.startswith("share_") and name != "share_authenticated":
        return "channel mix"
    return {"log_event_count": "event volume", "log_degree": "graph degree",
            "log_customer_neighbours": "linked customer IDs (sharing signal)",
            "share_authenticated": "authenticated sightings",
            "log_active_days": "active time span"}[name]


def explain_pair(resolver: IdentityResolver, x_std: np.ndarray, edges: pd.DataFrame, edge_attr: np.ndarray,
                 node_keys: np.ndarray, a: int, b: int, epochs: int = 150, max_neighbours: int = 25,
                 seed: int = 0) -> dict:
    """Run GNNExplainer for the pair (a, b) on a capped 2-hop neighbourhood."""
    from torch_geometric.explain import Explainer, GNNExplainer

    rng = np.random.default_rng(seed)
    src, dst = edges["src"].values, edges["dst"].values
    # adjacency lists (both directions) — cap hubs so the subgraph stays small
    both_s = np.concatenate([src, dst])
    both_d = np.concatenate([dst, src])
    order = np.argsort(both_s, kind="stable")
    both_s, both_d = both_s[order], both_d[order]
    starts = np.searchsorted(both_s, np.arange(len(x_std) + 1))

    def nbrs(u: int) -> np.ndarray:
        nb = both_d[starts[u]:starts[u + 1]]
        return rng.choice(nb, max_neighbours, replace=False) if len(nb) > max_neighbours else nb

    hop1 = set([a, b])
    for u in (a, b):
        hop1.update(nbrs(u).tolist())
    keep = set(hop1)
    for u in list(hop1):
        keep.update(nbrs(u).tolist())
    keep = np.array(sorted(keep))
    remap = {int(n): i for i, n in enumerate(keep)}
    in_sub = np.isin(src, keep) & np.isin(dst, keep)
    ss = np.array([remap[int(v)] for v in src[in_sub]])
    dd = np.array([remap[int(v)] for v in dst[in_sub]])
    sub_ei = torch.tensor(np.vstack([np.concatenate([ss, dd]), np.concatenate([dd, ss])]), dtype=torch.long)
    sub_x = torch.tensor(x_std[keep])

    pair_rows = np.where(((src == min(a, b)) & (dst == max(a, b))))[0]
    pair_attr = torch.tensor(edge_attr[pair_rows[0]] if len(pair_rows) else np.zeros(edge_attr.shape[1],
                                                                                     dtype=np.float32))
    wrapper = _ExplainWrapper(resolver.model, pair_attr.unsqueeze(0))
    wrapper.eval()
    label_index = torch.tensor([[remap[a]], [remap[b]]])
    with torch.no_grad():
        prob = float(torch.sigmoid(wrapper(sub_x, sub_ei, label_index))[0])

    torch.manual_seed(seed)
    explainer = Explainer(
        model=wrapper, algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model", node_mask_type="attributes", edge_mask_type="object",
        model_config=dict(mode="binary_classification", task_level="edge", return_type="raw"))
    t0 = time.time()
    exp = explainer(sub_x, sub_ei, edge_label_index=label_index, index=0)
    seconds = time.time() - t0

    node_mask = exp.node_mask.detach().numpy()          # [n_sub, F]
    feat_imp = node_mask.sum(0)
    groups: dict[str, float] = {}
    for name, v in zip(FEATURE_NAMES, feat_imp):
        groups[_feature_group(name)] = groups.get(_feature_group(name), 0.0) + float(v)
    total = sum(groups.values()) or 1.0
    feature_attr = sorted(({"feature": k, "weight": round(v / total, 4)} for k, v in groups.items()),
                          key=lambda r: -r["weight"])

    edge_mask = exp.edge_mask.detach().numpy()
    m = len(ss)
    und = edge_mask[:m] + edge_mask[m:]
    top = np.argsort(-und)[:8]
    top_edges = [{"source": str(node_keys[keep[ss[i]]]), "target": str(node_keys[keep[dd[i]]]),
                  "importance": round(float(und[i] / (und.max() or 1)), 4)} for i in top]
    node_imp = node_mask.sum(1)
    top_nodes = [{"identifier": str(node_keys[keep[i]]), "importance": round(float(node_imp[i] / (node_imp.max() or 1)), 4)}
                 for i in np.argsort(-node_imp)[:6]]

    return {
        "node_a": str(node_keys[a]), "node_b": str(node_keys[b]),
        "link_probability": round(prob, 4),
        "decision": "LINK" if prob >= resolver.threshold else "NO_LINK",
        "method": "GNNExplainer (torch_geometric.explain), 2-hop subgraph",
        "subgraph": {"nodes": int(len(keep)), "edges": int(m)},
        "feature_attributions": feature_attr,
        "influential_edges": top_edges,
        "influential_identifiers": top_nodes,
        "explain_seconds": round(seconds, 2),
    }


# ── pipeline step ─────────────────────────────────────────────────────────────

def run(events: pd.DataFrame | None = None, epochs: int = 200, log=print) -> dict:
    config.ensure_dirs()
    if events is None:
        events = pd.read_parquet(config.DATA_DIR / "events.parquet")
    t0 = time.time()
    g = build_identity_graph(events)
    log(f"identity graph: {len(g['nodes']):,} nodes, {len(g['edges']):,} edges "
        f"({time.time() - t0:.1f}s)")

    customers = pd.read_parquet(config.DATA_DIR / "customers.parquet", columns=["cust_id", "household_id"])
    split, test_customers = household_split(g["nodes"], g["edges"], customers)
    resolver = IdentityResolver(epochs=epochs)
    metrics = resolver.fit(g, split=split, log=log)
    probs = resolver.predict_edges(g)
    nodes, comparison = resolver.resolve(g, events, probs, eval_customers=test_customers)
    metrics["event_clustering"] = comparison
    log(json.dumps(comparison, indent=2))

    resolver.save(config.MODEL_DIR / "identity_gnn.pt")
    edges = g["edges"].assign(prob=probs.round(4), deterministic=deterministic_links(g["nodes"], g["edges"]))
    # ground truth goes in its own file so serving code never reads it by accident
    if "owner" in nodes:
        nodes[["key", "owner", "purity"]].to_parquet(config.GRAPH_DIR / "node_truth.parquet", index=False)
    nodes.drop(columns=[c for c in ("owner", "purity") if c in nodes]).to_parquet(
        config.GRAPH_DIR / "nodes.parquet", index=False)
    edges = edges.drop(columns=["label"], errors="ignore")
    edges.to_parquet(config.GRAPH_DIR / "edges.parquet", index=False)
    np.save(config.GRAPH_DIR / "x.npy", g["x"])
    np.save(config.GRAPH_DIR / "edge_attr.npy", g["edge_attr"])
    g["event_nodes"].to_parquet(config.GRAPH_DIR / "event_nodes.parquet", index=False)

    # identifier -> resolved person map, consumed by the Flink job (temporal join)
    nodes[["key", "person_id"]].rename(columns={"key": "identifier"}).to_csv(
        config.GRAPH_DIR / "identity_map.csv", index=False, header=False)
    return metrics
