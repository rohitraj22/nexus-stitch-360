# NexusStitch 360 dashboard

React 19 + Vite front end for the NexusStitch 360 API. Every number it shows comes from the API
(ClickHouse queries, Neo4j subgraphs, GNNExplainer runs, `artifacts/metrics.json`); none are hard-coded.

| Tab | What it shows |
|---|---|
| Customer Journey | Profile, churn risk with SHAP risk points, timeline grouped by Flink-stitched session, friction incidents |
| Identity Graph | The customer's resolved identifier subgraph; click any identifier to run GNNExplainer on its link |
| Insights | Portfolio aggregates from ClickHouse: channels, issues, hotspots, transitions, risk mix |
| Model & Benchmarks | Everything the pipeline measured: identity, Flink, churn, ClickHouse, Neo4j |
| Live Events | Send an event with any identifiers and watch the API resolve and stitch it over the WebSocket |

## Running it

Requires Node 20.19+ or 22.12+. From the repository root, `./run.sh` starts the API on :8000 and this dev
server on http://localhost:3000. Vite proxies `/api` and `/ws` to the API (see `vite.config.js`).

To run the front end on its own against an API that is already running on :8000:

```bash
npm install
npm run dev
```

`npm run build` writes `dist/`, which FastAPI serves at http://localhost:8000 when it exists.
`npm run lint` runs oxlint. Set `VITE_API_URL` to point a build at an API on another origin.

## Layout

```
src/
  App.jsx                 header, tabs, selected customer, shared live stream
  components/
    CustomerPicker.jsx    server-side search, risk/tier filters, sorting, paging
    JourneyTab.jsx        profile, SHAP risk drivers, stitched timeline, incidents
    IdentityGraphTab.jsx  SVG identity graph, GNNExplainer panel, rejected links
    InsightsTab.jsx       ClickHouse aggregates (recharts; lazy-loaded)
    BenchmarksTab.jsx     pipeline metrics
    LiveEventsTab.jsx     live ingest form and WebSocket log
    ui.jsx                shared cards, badges, KPIs, query timings
  utils/
    api.js                fetch helpers and WebSocket URL
    useLiveStream.js      WebSocket subscription with reconnect backoff
    constants.js, format.js
```
