# NexusStitch 360: architecture and design notes

This explains how the pieces fit together and why they were built this way.
Measured results live in [`artifacts/metrics.json`](../artifacts/metrics.json) after a pipeline run and are
summarised in the README.

## Data flow

```
generator ──► events.parquet ──────────────┐
    │         event_stream.csv (arrival order, out of order in event time)
    │                                       │
    ▼                                       │
identity graph ──► GNN (PyTorch Geometric)  │
    │                 │                     │
    │                 ▼                     ▼
    │          identity_map.csv ──► Flink SQL job ──► stitched events, sessions, friction incidents
    │                                                        │
    ▼                                                        ▼
  Neo4j  ◄── nodes / edges + GNN link probabilities     LightGBM churn model + SHAP
 (Cypher detections, 360 subgraph)                           │
                                                             ▼
                                        ClickHouse (chDB): events, sessions, incidents, scored customers
                                                             │
                                                             ▼
                                         FastAPI ──► React dashboard (timeline, identity graph,
                                                     GNNExplainer, insights, benchmarks, live events)
```

## 1. Synthetic data (`backend/data/generator.py`)

There is no public dataset of one person's events linked across app, web, call center and branch
visits, so the project generates one. What matters is that the noise is realistic enough to make
identity resolution hard:

| Channel | What it observes | Noise |
|---|---|---|
| App | device ID, customer ID when logged in (85%), sometimes email, IP | shared household tablets, device change mid-horizon |
| Web | cookie, IP, customer ID when logged in (50%), typed email (30%) | cookie rotation, 8% email typos, home/office/carrier IPs |
| Call center | caller phone, spoken name, card last-4, verified customer ID (60%) | calls from unregistered work phones, 10% misspelt names |
| In person | card last-4, name, sometimes customer ID or phone | name typos, card last-4 collisions across customers |

About 1% of authenticated events carry a household member's account number (agent error). Mobile
carrier NAT IPs and office IPs are shared by many customers, and household members share a home IP.
Channels deliver events with different latencies (call-center and branch events arrive minutes late),
so the stream file is ordered by arrival time and is out of order in event time.

Journeys move between channels as customers escalate. Each touch has a friction score, sentiment and
resolution status. A latent model turns friction, unresolved issues, escalations, tenure, tier and a
hidden *patience* trait into 30-day churn. The hidden trait and added noise cap how well any model can
predict churn.

Ground-truth columns (`true_cust_id`, `true_journey_id`) are used only for training labels and
evaluation, and are never loaded into ClickHouse.

## 2. Identity resolution (`backend/identity/`)

**Graph.** Each distinct normalised identifier value is a node: `email:`, `phone:` (digits only),
`device:`, `cookie:`, `ip:`, `cust:`, and `cardname:<last4>|<normalised name>`. Two identifiers seen on the
same event share an edge carrying the co-occurrence count, the authenticated share, the channel count
and the time span.

**Labels.** A node's owner is the customer behind most of its events, and its purity is that customer's
share. An edge is positive only if both endpoints share an owner and both have purity ≥ 0.8. Links into
shared hubs are negatives on purpose, because merging through them fuses different people.

**Model.** Two GraphSAGE layers (mean aggregation, LayerNorm, dropout) produce node embeddings, and an MLP
decodes `[h_u ⊙ h_v, |h_u − h_v|, edge features]` into P(same person). Node features cover identifier type,
event volume, degree, the number of linked customer IDs (a sharing signal), channel mix, authenticated
share, active span, and a 16-dimensional hashed character-trigram signature so typo variants of an email
or name look alike. Training is full-batch on CPU with class-balanced BCE, and the epoch is selected on
validation PR-AUC.

**Split.** Edges are split by household (70/15/15), and cross-household edges are split at random.
Event-level clustering is scored only on held-out test households, so a held-out customer merged into a
training customer's cluster still counts as an error.

**Resolution.** Keep edges with P ≥ 0.7 and take connected components. Each component is a person, named
after the customer ID it contains. The 0.7 threshold was picked on the small development dataset and then
applied unchanged to the full run.

**Baselines on the same events:**
- *Naive connected components* over all co-occurrences: shared IPs collapse almost everyone into one cluster.
- *Deterministic rules*: an identifier seen alongside exactly one authenticated customer ID, never an IP.
  This is precise but misses anonymous web sessions, unverified calls and typo variants.

**GNNExplainer.** `torch_geometric.explain.GNNExplainer` runs on the pair's 2-hop neighbourhood
(hubs capped at 25 sampled neighbours) and learns a node-feature mask and an edge mask. The API reports
feature-group attributions plus the neighbouring identifier edges that drove the score.

## 3. Event stitching (`backend/streaming/flink_job.py`)

The job is pure Flink SQL submitted through PyFlink to a local MiniCluster:

1. **Watermarks.** Event time comes from `ts_ms`, with `WATERMARK FOR rt AS rt - INTERVAL '300' SECOND`.
   Every out-of-order event arrives within that bound, so none are dropped.
2. **Identity enrichment.** Each event's strongest identifier is normalised in SQL (the same priority and
   normalisation as the Python code, which a test checks event by event) and joined to the GNN's identity
   map with an event-time temporal join against a versioned view.
3. **Session stitching.** `SESSION(TABLE enriched PARTITION BY person_id, DESCRIPTOR(rt), INTERVAL '30' MINUTES)`
   groups cross-channel touches into sessions.
4. **Sliding windows.** `HOP(..., INTERVAL '5' MINUTES, INTERVAL '30' MINUTES)` flags windows with a digital
   failure plus an assisted-channel contact. Overlapping windows are merged into incidents afterwards.

No Python UDFs run, so PyFlink is installed without Apache Beam (Beam has no Apple Silicon wheels).
`execution.checkpointing.interval` is set so the filesystem sinks commit their files.

## 4. Churn model (`backend/ml/churn.py`)

The features use only what the pipeline observed: events attributed by the GNN, sessions and incidents
from Flink, and CRM tenure, spend and tier. They cover friction (mean, max, p90, worst three sessions,
recent maximum), resolution (failed touches, sessions ending unresolved, sessions with no resolution in 45
days, abandonment share), escalations (digital-to-assisted sessions in 45 days), channel behaviour and recency.

LightGBM uses early stopping on a validation split. SHAP comes from `shap.TreeExplainer`, falling back to
LightGBM's built-in TreeSHAP. For display, each customer's log-odds SHAP values are rescaled into *risk
points* that sum exactly to predicted risk minus base risk. The baselines are logistic regression on the
same features and the project's original hand-written Friction Index formula.

The generator's latent churn logit is a weighted sum of its drivers plus Gaussian noise, so it is additive
in log-odds. Logistic regression is therefore close to the right model, and LightGBM can at best match it (on the full run it
scores about half a point lower). The
pipeline also reports the AUC of the generator's true churn probability on the same test split
(`oracle_true_probability_roc_auc`), which is the ceiling for any model. The gap between the models and the
ceiling comes from observation: the features see friction through stitched, partly misattributed
events, and patience is hidden.

## 5. Storage

**ClickHouse via chDB.** The ClickHouse engine runs in-process, so there's no server. `events` is a
MergeTree ordered by `(person_id, ts)`, so one customer's timeline is a primary-key range read. The table
is tuned for point lookups, with `index_granularity = 128` and 2–8 KB compressed blocks
(`min/max_compress_block_size`). Profiling showed the index already picked one granule out of about 2,000.
Most of the time went to decompressing the default 64 KB–1 MB blocks for each of the 22 columns read.
Smaller blocks cut p50 from 5.3 ms to about 4 ms for about 15% more disk (38 → 44 MB compressed). Point reads use `max_threads = 1`. Latency is reported as ClickHouse's own elapsed
time (`engine_ms`) and as wall time including the Python round trip (`wall_ms`).

**Neo4j.** The graph model is `(:Identifier)-[:SEEN_WITH {count, auth, prob, deterministic}]-(:Identifier)`
plus `(:Identifier)-[:RESOLVES_TO]->(:Person)`. It runs three Cypher detections: deterministic identity
links, shared identifiers (households, NAT, possible account sharing), and household candidate pairs.
The pipeline checks that the Cypher deterministic rule returns exactly the identifiers the Python rule
selects. The API reads a customer's identity subgraph with one traversal and falls back to the parquet
files when Neo4j isn't running.

## 6. Online path

`POST /api/events` resolves a live event by its identifiers using the GNN's identifier map, applies the
same 30-minute session rule in Python, writes the event to ClickHouse and pushes it over a WebSocket.
This is a demo path. Batch stitching at scale is the Flink job.

## Known limitations

- The data is synthetic. The numbers show the method works on realistic noise, not performance on a real bank's data.
- Flink runs as a bounded replay of the event stream on a local MiniCluster, not a long-running cluster
  reading from Kafka. Moving to Kafka means swapping the filesystem source for the Kafka connector.
- New identifiers seen only on the live path stay `UNRESOLVED_*` until the next batch identity run. The GNN
  isn't re-run online.
- Edge-level GNN metrics are very high because most negatives are easy hub edges. The event-level clustering
  comparison against the deterministic rules is the meaningful number.
