"""
Neo4j identity graph: persistence, deterministic detections and traversal.

Graph model
    (:Identifier {key, type, value, n_events, customer_neighbours})
    (:Identifier)-[:SEEN_WITH {count, auth, prob, deterministic}]-(:Identifier)
    (:Identifier)-[:RESOLVES_TO]->(:Person {id})

Deterministic detections (pure Cypher, no ML)
    * identity links: an identifier captured alongside exactly one customer
      ID (and never an IP) is deterministically that customer's
    * shared identifiers: devices / IPs / card+name keys seen with 2+ customer
      IDs (households, shared tablets, carrier NAT, possible account sharing)
    * household candidates: customer pairs joined through a low-fan-out
      shared device or home IP

The resolved persons (GNN output) are written as Person nodes, so the API can
fetch a customer's identity subgraph with a single traversal.

If Neo4j is not reachable, ``LocalGraphStore`` answers the same subgraph
queries from the parquet files so the dashboard still works.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from backend import config

DETERMINISTIC_LINKS = """
MATCH (c:Identifier {type: 'cust'})-[:SEEN_WITH]-(i:Identifier)
WHERE i.type <> 'ip' AND i.type <> 'cust'
WITH i, collect(DISTINCT c.value) AS custs
WHERE size(custs) = 1
RETURN custs[0] AS cust_id, i.key AS identifier, i.type AS type
"""

SHARED_IDENTIFIERS = """
MATCH (c:Identifier {type: 'cust'})-[:SEEN_WITH]-(i:Identifier)
WHERE i.type <> 'cust'
WITH i, count(DISTINCT c) AS customers
WHERE customers >= 2
RETURN i.type AS type, count(*) AS identifiers, max(customers) AS max_customers,
       percentileCont(customers, 0.5) AS median_customers
ORDER BY identifiers DESC
"""

HOUSEHOLD_CANDIDATES = """
MATCH (c1:Identifier {type: 'cust'})-[:SEEN_WITH]-(x:Identifier)-[:SEEN_WITH]-(c2:Identifier {type: 'cust'})
WHERE c1.value < c2.value AND x.type IN ['device', 'ip'] AND x.customer_neighbours <= 4
WITH c1.value AS a, c2.value AS b, collect(DISTINCT x.type) AS via, count(DISTINCT x) AS shared
RETURN a, b, via, shared
"""

SUBGRAPH = """
MATCH (p:Person {id: $pid})<-[:RESOLVES_TO]-(i:Identifier)
WITH p, collect(i) AS ids
UNWIND ids AS i
OPTIONAL MATCH (i)-[r:SEEN_WITH]-(j:Identifier)
WHERE j IN ids AND i.key < j.key
WITH ids, collect(DISTINCT {source: i.key, target: j.key, count: r.count, prob: r.prob,
                            deterministic: r.deterministic}) AS rels
RETURN [n IN ids | {id: n.key, type: n.type, value: n.value, n_events: n.n_events}] AS nodes,
       [x IN rels WHERE x.target IS NOT NULL] AS edges
"""

REJECTED_NEIGHBOURS = """
MATCH (p:Person {id: $pid})<-[:RESOLVES_TO]-(i:Identifier)-[r:SEEN_WITH]-(j:Identifier)-[:RESOLVES_TO]->(q:Person)
WHERE q.id <> $pid
RETURN i.key AS source, j.key AS target, j.type AS type, r.count AS count, r.prob AS prob, q.id AS other_person
ORDER BY r.count DESC LIMIT $limit
"""


class Neo4jStore:
    def __init__(self, uri: str = config.NEO4J_URI, user: str = config.NEO4J_USER,
                 password: str = config.NEO4J_PASSWORD):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver.verify_connectivity()
        self.kind = "neo4j"

    def close(self) -> None:
        self.driver.close()

    def query(self, cypher: str, **params) -> list[dict]:
        with self.driver.session() as s:
            return [r.data() for r in s.run(cypher, **params)]

    def timed(self, cypher: str, **params) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        rows = self.query(cypher, **params)
        return rows, round((time.perf_counter() - t0) * 1000, 2)

    # ── loading ──
    def load(self, nodes: pd.DataFrame, edges: pd.DataFrame, batch: int = 20_000, log=print) -> dict:
        t0 = time.time()
        self.query("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 20000 ROWS")
        self.query("CREATE CONSTRAINT identifier_key IF NOT EXISTS FOR (i:Identifier) REQUIRE i.key IS UNIQUE")
        self.query("CREATE CONSTRAINT person_id IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE")
        self.query("CREATE INDEX identifier_type IF NOT EXISTS FOR (i:Identifier) ON (i.type)")

        rows = nodes[["key", "type", "value", "n_events", "customer_neighbours", "person_id"]].copy()
        rows["n_events"] = rows["n_events"].astype(int)
        rows["customer_neighbours"] = rows["customer_neighbours"].astype(int)
        recs = rows.to_dict("records")
        for i in range(0, len(recs), batch):
            self.query("""UNWIND $rows AS r
                          CREATE (:Identifier {key: r.key, type: r.type, value: r.value, n_events: r.n_events,
                                               customer_neighbours: r.customer_neighbours})""",
                       rows=recs[i:i + batch])
        persons = [{"id": p} for p in rows["person_id"].unique().tolist()]
        for i in range(0, len(persons), batch):
            self.query("UNWIND $rows AS r CREATE (:Person {id: r.id})", rows=persons[i:i + batch])
        for i in range(0, len(recs), batch):
            self.query("""UNWIND $rows AS r
                          MATCH (i:Identifier {key: r.key}), (p:Person {id: r.person_id})
                          CREATE (i)-[:RESOLVES_TO]->(p)""", rows=recs[i:i + batch])
        log(f"  neo4j: {len(recs):,} identifiers, {len(persons):,} persons ({time.time() - t0:.0f}s)")

        keys = nodes["key"].values
        e = pd.DataFrame({"a": keys[edges["src"].values], "b": keys[edges["dst"].values],
                          "count": edges["count"].astype(int).values, "auth": edges["auth"].round(4).values,
                          "prob": edges["prob"].astype(float).round(4).values,
                          "det": edges["deterministic"].astype(bool).values})
        erecs = e.to_dict("records")
        for i in range(0, len(erecs), batch):
            self.query("""UNWIND $rows AS r
                          MATCH (a:Identifier {key: r.a}), (b:Identifier {key: r.b})
                          CREATE (a)-[:SEEN_WITH {count: r.count, auth: r.auth, prob: r.prob,
                                                  deterministic: r.det}]->(b)""", rows=erecs[i:i + batch])
        seconds = time.time() - t0
        log(f"  neo4j: {len(erecs):,} relationships ({seconds:.0f}s total)")
        return {"identifiers": len(recs), "persons": len(persons), "relationships": len(erecs),
                "load_seconds": round(seconds, 1)}

    # ── deterministic detections ──
    def detections(self) -> dict:
        links, t_links = self.timed(DETERMINISTIC_LINKS)
        shared, t_shared = self.timed(SHARED_IDENTIFIERS)
        households, t_hh = self.timed(HOUSEHOLD_CANDIDATES)
        return {
            "deterministic_links": links, "shared_identifiers": shared, "household_candidates": households,
            "query_ms": {"deterministic_links": t_links, "shared_identifiers": t_shared,
                         "household_candidates": t_hh},
        }

    # ── API reads ──
    def subgraph(self, person_id: str) -> dict:
        rows, ms = self.timed(SUBGRAPH, pid=person_id)
        rejected, _ = self.timed(REJECTED_NEIGHBOURS, pid=person_id, limit=12)
        out = rows[0] if rows else {"nodes": [], "edges": []}
        return {"nodes": out["nodes"], "edges": out["edges"], "rejected_links": rejected,
                "source": "neo4j", "query_ms": ms}


class LocalGraphStore:
    """Same reads as Neo4jStore, served from the parquet graph files."""

    def __init__(self):
        self.kind = "local"
        self.nodes = pd.read_parquet(config.GRAPH_DIR / "nodes.parquet")
        self.edges = pd.read_parquet(config.GRAPH_DIR / "edges.parquet")
        self.by_person = self.nodes.groupby("person_id").indices
        self.keys = self.nodes["key"].values
        self.person = self.nodes["person_id"].values

    def subgraph(self, person_id: str) -> dict:
        t0 = time.perf_counter()
        idx = self.by_person.get(person_id, np.array([], dtype=int))
        members = set(idx.tolist())
        n = self.nodes.iloc[idx]
        nodes = [{"id": r.key, "type": r.type, "value": r.value, "n_events": int(r.n_events)}
                 for r in n.itertuples()]
        s, d = self.edges["src"].values, self.edges["dst"].values
        touch = np.isin(s, idx) | np.isin(d, idx)
        e = self.edges[touch]
        inner = e[e["src"].isin(members) & e["dst"].isin(members)]
        outer = e[~(e["src"].isin(members) & e["dst"].isin(members))].sort_values("count", ascending=False)
        edges = [{"source": self.keys[r.src], "target": self.keys[r.dst], "count": int(r.count),
                  "prob": float(r.prob), "deterministic": bool(r.deterministic)} for r in inner.itertuples()]
        rejected = []
        for r in outer.head(12).itertuples():
            inside, other = (r.src, r.dst) if r.src in members else (r.dst, r.src)
            rejected.append({"source": self.keys[inside], "target": self.keys[other],
                             "type": self.keys[other].split(":", 1)[0], "count": int(r.count),
                             "prob": float(r.prob), "other_person": self.person[other]})
        return {"nodes": nodes, "edges": edges, "rejected_links": rejected, "source": "local-parquet",
                "query_ms": round((time.perf_counter() - t0) * 1000, 2)}


def connect_graph_store():
    """Neo4j when it is reachable and configured, otherwise the local fallback."""
    if config.NEO4J_PASSWORD:
        try:
            return Neo4jStore()
        except Exception:
            pass
    return LocalGraphStore()


def run(log=print) -> dict:
    """Pipeline step: load the resolved identity graph into Neo4j and run the deterministic detections."""
    from backend.identity.gnn import deterministic_links

    nodes = pd.read_parquet(config.GRAPH_DIR / "nodes.parquet")
    edges = pd.read_parquet(config.GRAPH_DIR / "edges.parquet")
    store = Neo4jStore()
    try:
        load = store.load(nodes, edges, log=log)
        det = store.detections()
    finally:
        store.close()

    # consistency check: Cypher rules vs the vectorised rule used in GNN evaluation
    mask = deterministic_links(nodes, edges)
    keys = nodes["key"].values
    other = np.where(nodes["type"].values[edges["src"].values] == "cust", edges["dst"].values, edges["src"].values)
    python_ids = set(keys[other[mask]])
    cypher_ids = {r["identifier"] for r in det["deterministic_links"]}
    hh = det["household_candidates"]
    metrics = {
        **load,
        "deterministic_identifier_links": len(cypher_ids),
        "cypher_matches_python_rule": python_ids == cypher_ids,
        "shared_identifiers": det["shared_identifiers"],
        "household_candidate_pairs": len(hh),
        "detection_query_ms": det["query_ms"],
    }
    truth_path = config.DATA_DIR / "customers.parquet"
    if truth_path.exists() and hh:
        c = pd.read_parquet(truth_path, columns=["cust_id", "household_id"]).set_index("cust_id")["household_id"]
        same = [c.get(r["a"]) == c.get(r["b"]) for r in hh]
        metrics["household_candidate_precision"] = round(float(np.mean(same)), 4)
    log(str({k: v for k, v in metrics.items() if k != "shared_identifiers"}))
    return metrics
