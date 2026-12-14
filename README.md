# NexusStitch 360: Cross-Channel Identity Resolution & Event-Stitching Platform

[![CI](https://github.com/rohitraj22/nexus-stitch-360/actions/workflows/ci.yml/badge.svg)](https://github.com/rohitraj22/nexus-stitch-360/actions/workflows/ci.yml)

**Live demo:** <https://nexus-stitch-360.onrender.com> (free hosting: it can take about a minute to wake up; details under [Quick start](#quick-start))

Customer interactions are scattered across a mobile app, a website, a call center and in-person
service desks. Each channel sees different identifiers: a cookie, a device, a caller's phone number,
a card's last four digits and a spoken name. NexusStitch 360 figures out which of those identifiers
belong to the same person, stitches their events into cross-channel sessions, and predicts who is
about to churn because of friction along the way. Every prediction comes with an explanation.

| Layer | Technology | What it does here |
|---|---|---|
| Identity resolution | **PyTorch Geometric** (GraphSAGE) + **GNNExplainer** | Probabilistic link prediction over a 259,796-node identifier graph |
| Event stitching | **Apache Flink** SQL (PyFlink) | Event-time temporal join, 30-min session windows, 30/5-min sliding windows |
| Churn risk | **LightGBM** (GBDT) + **SHAP** | 30-day churn from journey friction, with per-customer risk points |
| 360° timelines and analytics | **ClickHouse** (chDB, embedded) | MergeTree ordered by (person_id, ts) |
| Identity graph store | **Neo4j** (Cypher) | Deterministic detections, household detection, 360 subgraph traversal |
| API and dashboard | FastAPI, React 19 + Vite | Timeline, identity graph with GNNExplainer, insights, benchmarks, live events |

All data is synthetic (see [Data](#data)). Every number below was measured by
`python -m backend.pipeline --scale full` on an 8 GB M1 MacBook Air (Python 3.11.15) and is written to `artifacts/metrics.json`.

---

## Results (full run: 30,000 customers, 526,695 events)

### Identity resolution: held-out households

Event-level pairwise clustering quality on **80,555 events from 4,610 customers in held-out
test households**. The GNN never trained on those households' edges.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Naive connected components (all co-occurrences) | 0.000 | 0.986 | 0.000 |
| Deterministic rules (also run as Neo4j Cypher) | 0.986 | 0.881 | 0.930 |
| **GNN link prediction (GraphSAGE, threshold 0.7)** | **0.974** | **0.928** | **0.950** |

The GNN recovers **4.7 points of recall** over the deterministic rules (anonymous web sessions,
unverified calls, typo'd emails) at a precision cost of 1.3 points. Naive merging over shared IPs
collapses nearly everyone into a few giant clusters. Edge-level test metrics on 91,202 held-out
identifier pairs: ROC-AUC 0.999, PR-AUC 0.999 (high, because most negative edges are easy hub links).
Training took 214 s on CPU for 259,796 nodes and 596,838 edges.

### Event stitching: Apache Flink

| | |
|---|---|
| Events in → out (none dropped as late) | 526,695 → 526,695 |
| Events arriving out of order in event time | 183,730 |
| Stitched sessions (session windows, 30-min gap) | 325,847 (98,204 cross-channel) |
| Cross-channel hand-offs (≤ 30 min) stitched into one session | 90.6% of 145,996 |
| Session purity (one true customer per session) | 100.0% |
| Friction incidents from sliding windows | 39,300 |
| Job time / throughput (local MiniCluster, parallelism 2) | 22 s / 24,160 events/s |

### Churn model: LightGBM + SHAP

| Model (test set, 6,000 customers, churn rate 13.9%) | ROC-AUC | PR-AUC |
|---|---|---|
| **LightGBM GBDT, 28 features** | **0.726** | **0.329** |
| Logistic regression, same features | 0.731 | |
| Original hand-written Friction Index formula | 0.628 | |
| *Ceiling: the generator's true churn probability* | *0.805* | |

LightGBM does no better than logistic regression here, because the generator's latent churn model is additive in log-odds
(see [docs/architecture.md](docs/architecture.md)). Both close a little over half the gap between the old formula
and the ceiling.
The top risk decile has **3.0×** the base churn rate. Journey-friction features account for **61.7%**
of total SHAP attribution. Top drivers: sessions with no resolution, last 45 days; tenure (months); mean friction of the 3 worst sessions; annual spend (log).

### ClickHouse 360° timeline queries

One customer's full timeline (avg 16 events) from a 526,695-row MergeTree table, over 500
random customers: **3.80 ms p50 / 4.02 ms p95** ClickHouse engine time, and 4.50 ms p50
including the Python round trip, measured after a 50-query warm-up. The table is sorted by `(person_id, ts)` with 128-row granules and 2–8 KB
compressed blocks, so a lookup reads one granule per column. What's left is mostly the fixed cost of reading
22 columns. A full-table aggregation (average friction by channel over all 526,695 rows) takes 2.8 ms.

### Neo4j

259,796 identifiers and 596,838 relationships loaded in 41 s. The deterministic
Cypher rule links 164,189 identifiers, exactly the set the Python rule produces.
Household detection finds 18,276 customer pairs that share a low-fan-out device or home IP, and
72.5% of them really are in the same household.

---

## Architecture

```
                 ┌───────────────── synthetic generator ─────────────────┐
                 │ 4 channels, noisy identifiers, out-of-order arrival    │
                 └──────────────┬──────────────────────────┬─────────────┘
                                │ events                   │ event stream (arrival order)
                                ▼                          │
      identifier co-occurrence graph ──► GraphSAGE GNN     │
                │                          │ P(same person) per edge
                │                          ▼               ▼
                │                   identity map ──► Flink SQL: temporal join → SESSION + HOP windows
                ▼                                            │ stitched events, sessions, incidents
        Neo4j (Cypher detections,                             ▼
         360 identity subgraph)               LightGBM churn model + SHAP risk points
                │                                            │
                │                                            ▼
                │                    ClickHouse (chDB): events, sessions, incidents, scored customers
                └──────────────────────────────┬─────────────┘
                                               ▼
                          FastAPI ──► React dashboard (+ GNNExplainer on demand)
```

Design notes, labelling, splits and limitations: [docs/architecture.md](docs/architecture.md).

## Quick start

Requirements: Python 3.11, Java 11 or 17 (for Flink), Node 20.19+ or 22.12+ (for Vite). Neo4j is optional.

```bash
./scripts/setup.sh                                    # .venv + Python deps + frontend deps
```

```bash
.venv/bin/python -m backend.pipeline --scale small    # ~35k events, about 2 minutes
```

```bash
./run.sh                                              # API on :8000, dashboard on http://localhost:3000
```

`--scale full` reproduces the numbers above (526,695 events; about 6 minutes on the machine above).
Re-run from a step with `--from churn`, or run a single step with `--only flink`.

**Neo4j (optional).** Install it (`brew install neo4j`), set a password, and put it in `.env`
(see `.env.example`). The pipeline's `graph` step then loads the graph and runs the Cypher detections,
and the API reads identity subgraphs from Neo4j. Without it, the step is skipped and the API serves
subgraphs from the local parquet files.

```bash
.venv/bin/python -m pytest      # unit tests + an end-to-end tiny pipeline run (needs Java); CI runs it on every push
```

**Docker.** `NEO4J_PASSWORD=choose-a-password docker compose up --build` builds the image (running the small
pipeline inside the build), starts Neo4j, loads the identity graph into it and serves the API and dashboard on
http://localhost:8000. CI builds and smoke-tests exactly this on x86_64 Linux. The image is x86_64-only because
PyFlink publishes no Linux arm64 wheel, so on Apple Silicon Docker runs it under emulation (not tested).

**Hosted demo (Render free plan).** <https://nexus-stitch-360.onrender.com> runs from [`render.yaml`](render.yaml), a
Render Blueprint for a free web service built from the same Dockerfile (in the Render dashboard: New → Blueprint, connect
this repository, deploy). The free plan has 512 MB of RAM and 0.1 CPU. The API fits, but GNNExplainer loads PyTorch,
which does not, so the Blueprint sets `NEXUS_EXPLAINER=off` and the dashboard shows a note in its place; everything else
works. CI runs the image the same way on every push (512 MB, 0.1 CPU, no Neo4j) and fails if peak memory reaches
450 MB; it peaked at 406 MB when this was added. The image builds the small dataset (2,000 customers), so the demo's
Model & Benchmarks tab shows that run's numbers, not the full-run results above. Free services sleep after 15 idle
minutes and take about a minute to wake.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/customers?q=&risk=&tier=&sort=` | Server-side customer search (ClickHouse) |
| `GET /api/customer/{id}` | Profile, churn risk with SHAP risk points, timeline grouped by stitched session, Flink incidents, identity subgraph |
| `GET /api/identity/explain?node_a=&node_b=` | GNNExplainer run for an identifier pair: probability, feature attributions, influential edges (503 when `NEXUS_EXPLAINER=off`) |
| `GET /api/analytics/summary` | ClickHouse aggregates: friction by channel, issues, hotspots, transitions, risk mix |
| `GET /api/benchmark` | Everything in `artifacts/metrics.json` |
| `POST /api/events` | Online ingest: resolve identifiers → person, apply the 30-min session rule, write to ClickHouse |
| `WS /ws/stream` | Live ingest feed |

Interactive docs: http://127.0.0.1:8000/docs

## Data

`backend/data/generator.py` creates the customers, journeys and events, seeded for reproducibility. Each
channel records only the identifiers it would really capture, with typos, cookie rotation, shared household
IPs and tablets, carrier NAT IPs, unregistered work phones and card last-4 collisions. Churn comes from a
latent model of friction, unresolved issues, escalations, tenure, tier and a hidden patience trait. Ground
truth is used only for training labels and evaluation. Full run: 19,555 households, 249,723 journeys,
38.0% of events without a customer ID, 13.9% churn rate.

## Repository layout

```
backend/
  data/generator.py          synthetic multi-channel data
  identity/graph.py          identifier graph, labels, clustering metrics
  identity/gnn.py            GraphSAGE link predictor, resolution, baselines, GNNExplainer
  streaming/flink_job.py     Flink SQL job (temporal join, SESSION + HOP windows)
  ml/churn.py                LightGBM churn model, SHAP risk points
  storage/clickhouse_store.py chDB tables, queries, latency benchmark
  storage/neo4j_store.py     Neo4j load, Cypher detections, subgraph reads (+ parquet fallback)
  api/main.py                FastAPI
  pipeline.py                runs every step, writes artifacts/metrics.json
frontend/                    React dashboard
tests/                       unit + end-to-end tests
.github/workflows/ci.yml     tests, dashboard build, Docker smoke test, Render free-plan check
render.yaml                  Render Blueprint for the free hosted demo
docs/architecture.md         design notes and limitations
```

## Limitations

- Synthetic data: the results show the approach on realistic noise, not on a real institution's data.
- Flink runs as a bounded replay on a local MiniCluster rather than a long-running cluster reading Kafka.
- Live-ingested identifiers the GNN has never seen stay unresolved until the next batch run.
- The free hosted demo runs without GNNExplainer (PyTorch does not fit in 512 MB) and sleeps when idle.
