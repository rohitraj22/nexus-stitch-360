import { useCallback, useEffect, useState } from 'react';
import { Database, Waypoints, Workflow, TrendingUp, Server, Share2, RefreshCw, Timer, CircleCheck, CircleX } from 'lucide-react';
import { getJSON } from '../utils/api';
import { CHANNEL_ORDER, channelMeta, idTypeMeta } from '../utils/constants';
import { fmtInt, fmtNum, fmtPct, fmtMs, fmtSec, fmtScore, humanize, isNum, DASH } from '../utils/format';
import { Card, Loading, ErrorNote, NotRun, FactGrid, HBarList, Meter } from './ui';

/** A pipeline section, or why it is unavailable. */
function section(pipeline, key) {
  const s = pipeline?.[key];
  if (!s || typeof s !== 'object') return { missing: true, reason: 'This pipeline step has not produced metrics.' };
  if (s.skipped) return { missing: true, reason: s.error || s.reason || 'The step was skipped in this pipeline run.' };
  return { data: s };
}

const STEP_LABELS = {
  generate: 'Generate data', identity: 'Identity GNN', flink: 'Flink job', churn: 'Churn model',
  olap: 'ClickHouse load', graph: 'Neo4j load',
};
const stepRank = k => {
  const i = Object.keys(STEP_LABELS).indexOf(k);
  return i < 0 ? 99 : i;
};

const fmtLift = v => (isNum(v) ? `${fmtNum(v, 2)}×` : DASH);
const fmtRate = v => (isNum(v) ? `${fmtInt(v)} events/s` : DASH);

function YesNo({ value }) {
  if (value === true) return <span className="badge badge-green"><CircleCheck size={12} aria-hidden="true" />Yes</span>;
  if (value === false) return <span className="badge badge-red"><CircleX size={12} aria-hidden="true" />No</span>;
  return DASH;
}

function DatasetCard({ dataset, scale, machine, steps }) {
  if (!dataset) return <Card title="Dataset" icon={Database}><NotRun reason="No dataset metrics found." /></Card>;
  const mix = dataset.channel_mix || {};
  const mixRows = [...CHANNEL_ORDER.filter(c => c in mix), ...Object.keys(mix).filter(c => !CHANNEL_ORDER.includes(c))]
    .map(c => ({ key: c, label: channelMeta(c).label, value: mix[c], color: channelMeta(c).color }));
  return (
    <Card
      title="Dataset"
      icon={Database}
      subtitle={`Synthetic multi-channel event stream${scale ? ` · ${scale} scale` : ''}${isNum(dataset.seed) ? ` · seed ${dataset.seed}` : ''}`}
    >
      <FactGrid cols={4} items={[
        { label: 'Customers', value: fmtInt(dataset.customers) },
        { label: 'Households', value: fmtInt(dataset.households) },
        { label: 'Events', value: fmtInt(dataset.events) },
        { label: 'Journeys', value: fmtInt(dataset.journeys) },
        { label: 'Events arriving out of order', value: fmtInt(dataset.events_arriving_out_of_order),
          sub: isNum(dataset.events) && dataset.events ? `${fmtPct(dataset.events_arriving_out_of_order / dataset.events)} of events` : null },
        { label: 'Anonymous event share', value: fmtPct(dataset.anonymous_event_share) },
        { label: '30-day churn rate', value: fmtPct(dataset.churn_rate_30d) },
        { label: 'Journey resolution rate', value: fmtPct(dataset.journey_resolution_rate) },
      ]} />
      <div className="two-col" style={{ marginTop: 16 }}>
        <div>
          <div className="sub-title">Channel mix</div>
          <HBarList rows={mixRows} format={v => fmtPct(v)} max={1} labelWidth={110} />
        </div>
        <div>
          <div className="sub-title">Pipeline step wall time</div>
          {steps && Object.keys(steps).length ? (
            <HBarList
              rows={Object.entries(steps)
                .sort(([a], [b]) => stepRank(a) - stepRank(b))
                .map(([k, v]) => ({ key: k, label: STEP_LABELS[k] || humanize(k), value: v }))}
              format={fmtSec}
              labelWidth={130}
            />
          ) : <span className="text-muted">{DASH}</span>}
          {isNum(dataset.generation_seconds) && (
            <div className="small text-muted" style={{ marginTop: 8 }}>Data generation itself took {fmtSec(dataset.generation_seconds)}.</div>
          )}
          {machine && (
            <div className="small text-muted" style={{ marginTop: 8 }}>
              Measured on {machine.platform || DASH} · Python {machine.python || DASH}
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}

const CLUSTERING = [
  ['naive_connected_components', 'Naive connected components', 'Merge every identifier seen together'],
  ['deterministic_rules', 'Deterministic rules', 'Hand-written matching rules'],
  ['gnn', 'GraphSAGE GNN', 'Learned link prediction'],
];

function IdentityCard({ sec }) {
  if (sec.missing) return <Card title="Identity resolution" icon={Waypoints}><NotRun reason={sec.reason} /></Card>;
  const d = sec.data;
  const ec = d.event_clustering || {};
  const rows = CLUSTERING.filter(([k]) => ec[k]).map(([k, label, hint]) => ({ k, label, hint, ...ec[k] }));
  const best = metric => Math.max(...rows.map(r => (isNum(r[metric]) ? r[metric] : -Infinity)));
  const cell = (r, metric) => (
    <td className={`num mono ${r[metric] === best(metric) ? 'best' : ''}`}>
      <Meter value={r[metric]} color="#475569" label={fmtPct(r[metric])} />
    </td>
  );
  return (
    <Card title="Identity resolution" icon={Waypoints} subtitle={d.model}>
      <div className="sub-title">Event clustering against ground truth (pairwise: do two events belong to the same real customer?)</div>
      {rows.length ? (
        <div className="table-wrap">
          <table className="simple-table">
            <thead>
              <tr>
                <th>Method</th>
                <th>Pairwise precision</th>
                <th>Pairwise recall</th>
                <th>Pairwise F1</th>
                <th className="num">Clusters found</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(r => (
                <tr key={r.k} className={r.k === 'gnn' ? 'highlight' : ''}>
                  <td><div><strong>{r.label}</strong></div><div className="small text-muted">{r.hint}</div></td>
                  {cell(r, 'pairwise_precision')}
                  {cell(r, 'pairwise_recall')}
                  {cell(r, 'pairwise_f1')}
                  <td className="num">
                    {fmtInt(r.n_clusters)}
                    {isNum(r.n_true_customers) && <div className="small text-muted">true customers {fmtInt(r.n_true_customers)}</div>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="small text-muted note">Bold marks the best value in each column.</div>
        </div>
      ) : <NotRun reason="Event clustering comparison not in this run." />}

      <div className="two-col" style={{ marginTop: 16 }}>
        <div>
          <div className="sub-title">Edge-level link prediction (held-out test edges)</div>
          <FactGrid cols={3} items={[
            { label: 'ROC-AUC', value: fmtScore(d.test_roc_auc) },
            { label: 'PR-AUC', value: fmtScore(d.test_pr_auc) },
            { label: 'PR-AUC (negative class)', value: fmtScore(d.test_pr_auc_negative_class) },
            { label: 'Precision', value: fmtPct(d.test_precision) },
            { label: 'Recall', value: fmtPct(d.test_recall) },
            { label: 'F1', value: fmtPct(d.test_f1) },
          ]} />
        </div>
        <div>
          <div className="sub-title">Training</div>
          <FactGrid cols={3} items={[
            { label: 'Graph nodes', value: fmtInt(d.nodes) },
            { label: 'Graph edges', value: fmtInt(d.edges) },
            { label: 'Node features', value: fmtInt(d.node_features) },
            { label: 'Train / test edges', value: `${fmtInt(d.train_edges)} / ${fmtInt(d.test_edges)}` },
            { label: 'Negative edge share', value: fmtPct(d.negative_edge_share) },
            { label: 'Link threshold', value: fmtNum(d.threshold, 2) },
            { label: 'Best epoch', value: fmtInt(d.best_epoch) },
            { label: 'Train time', value: fmtSec(d.train_seconds) },
          ]} />
        </div>
      </div>
    </Card>
  );
}

function FlinkCard({ sec }) {
  if (sec.missing) return <Card title="Apache Flink stitching" icon={Workflow}><NotRun reason={sec.reason} /></Card>;
  const d = sec.data;
  return (
    <Card title="Apache Flink stitching" icon={Workflow} subtitle="Event-time session windows and sliding friction windows over the replayed stream">
      <FactGrid cols={3} items={[
        { label: 'Events in / out', value: `${fmtInt(d.events_in)} / ${fmtInt(d.events_out)}`, sub: `${fmtInt(d.events_with_session)} assigned a session` },
        { label: 'Stitched sessions', value: fmtInt(d.sessions), sub: `${fmtInt(d.cross_channel_sessions)} cross-channel` },
        { label: 'Cross-channel stitch recall', value: fmtPct(d.cross_channel_stitch_recall),
          sub: `${fmtInt(d.handoffs_stitched_into_one_session)} of ${fmtInt(d.cross_channel_handoffs)} true hand-offs in one session` },
        { label: 'Session purity', value: fmtPct(d.session_purity), sub: 'sessions holding one real customer' },
        { label: 'Throughput', value: fmtRate(d.events_per_second), sub: isNum(d.parallelism) ? `parallelism ${fmtInt(d.parallelism)}` : null },
        { label: 'Job time', value: fmtSec(d.flink_job_seconds) },
        { label: 'Sliding alert windows', value: fmtInt(d.sliding_alert_windows) },
        { label: 'Friction incidents', value: fmtInt(d.friction_incidents), sub: 'after merging overlapping windows' },
        { label: 'Unresolved events', value: fmtInt(d.unresolved_events), sub: 'events left without a resolved person' },
      ]} />
    </Card>
  );
}

function ChurnCard({ sec }) {
  if (sec.missing) return <Card title="Churn model" icon={TrendingUp}><NotRun reason={sec.reason} /></Card>;
  const d = sec.data;
  const b = d.baselines || {};
  const ex = d.explanations || {};
  const auc = [
    { key: 'lgbm', label: 'LightGBM (this model)', value: d.test_roc_auc },
    { key: 'lr', label: 'Logistic regression baseline', value: b.logistic_regression_roc_auc },
    { key: 'fi', label: 'Friction-index formula baseline', value: b.friction_index_formula_roc_auc },
    { key: 'oracle', label: "Generator's true churn probability", value: b?.oracle_true_probability_roc_auc, ceiling: true },
  ].filter(r => isNum(r.value));
  const top = (ex.global_importance || []).slice(0, 10);
  return (
    <Card title="Churn model" icon={TrendingUp} subtitle={d.model}>
      <FactGrid cols={4} items={[
        { label: 'Test ROC-AUC', value: fmtScore(d.test_roc_auc) },
        { label: 'Test PR-AUC', value: fmtScore(d.test_pr_auc), sub: isNum(d.churn_rate) ? `base rate ${fmtPct(d.churn_rate)}` : null },
        { label: 'Top-decile lift', value: fmtLift(d.top_decile_lift) },
        { label: 'Brier score', value: fmtScore(d.test_brier, 4) },
        { label: 'Customers', value: fmtInt(d.customers), sub: `train ${fmtInt(d.train)} · test ${fmtInt(d.test)}` },
        { label: 'Features', value: fmtInt(d.features) },
        { label: 'Best iteration', value: fmtInt(d.best_iteration) },
        { label: 'Train time', value: fmtSec(d.train_seconds) },
      ]} />

      <div className="two-col" style={{ marginTop: 16 }}>
        <div>
          <div className="sub-title">ROC-AUC against baselines (test set)</div>
          <table className="simple-table">
            <thead><tr><th>Model</th><th className="num">ROC-AUC</th><th className="num">vs LightGBM</th></tr></thead>
            <tbody>
              {auc.map(r => (
                <tr key={r.key} className={r.key === 'lgbm' ? 'highlight' : r.ceiling ? 'ceiling' : ''}>
                  <td>
                    {r.label}
                    {r.ceiling && <span className="badge badge-gray" style={{ marginLeft: 6 }}>ceiling</span>}
                  </td>
                  <td className="num mono">{fmtScore(r.value)}</td>
                  <td className="num mono">
                    {r.key === 'lgbm' || !isNum(d.test_roc_auc) ? DASH : `${r.value - d.test_roc_auc >= 0 ? '+' : '−'}${fmtScore(Math.abs(r.value - d.test_roc_auc))}`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="small text-muted note">
            {ex.explainer && <>Explanations: {ex.explainer}. </>}
            {isNum(ex.base_risk_pct) && <>Base risk {fmtNum(ex.base_risk_pct, 2)}%. </>}
            {isNum(ex.friction_share_of_shap) && <>Friction features carry {fmtPct(ex.friction_share_of_shap)} of total |SHAP|. </>}
            {isNum(ex.avg_friction_risk_points_high_risk) && <>Average friction risk points among high-risk customers: {fmtNum(ex.avg_friction_risk_points_high_risk, 2)}.</>}
          </div>
        </div>
        <div>
          <div className="sub-title">Top 10 global feature importance (mean |SHAP|, log-odds)</div>
          {top.length ? (
            <HBarList rows={top.map(f => ({ key: f.feature, label: f.label || humanize(f.feature), value: f.mean_abs_shap }))}
              format={v => fmtNum(v, 4)} labelWidth={230} />
          ) : <NotRun reason="No global SHAP importance in this run." />}
        </div>
      </div>
    </Card>
  );
}

function ClickHouseCard({ sec, live }) {
  if (sec.missing) return <Card title="ClickHouse" icon={Server}><NotRun reason={sec.reason} /></Card>;
  const d = sec.data;
  const tq = d.timeline_query || {};
  // Newer runs report medians ({query, engine_ms_median, wall_ms_median}); older runs a single sample.
  const fs = d.full_scan_aggregation_ms || {};
  const fsMedian = isNum(fs?.engine_ms_median) || isNum(fs?.wall_ms_median);
  const fsEngine = fs?.engine_ms_median ?? fs?.engine_ms;
  const fsWall = fs?.wall_ms_median ?? fs?.wall_ms;
  const rows = d.rows || {};
  return (
    <Card title="ClickHouse" icon={Server} subtitle={d.engine}>
      <div className="sub-title">Customer timeline query latency ({fmtInt(tq.queries)} queries, {fmtNum(tq.avg_rows, 1)} rows on average)</div>
      <table className="simple-table">
        <thead><tr><th /><th className="num">p50</th><th className="num">p95</th><th className="num">mean</th></tr></thead>
        <tbody>
          <tr><td>Engine (inside ClickHouse)</td><td className="num mono">{fmtMs(tq.engine_ms_p50)}</td><td className="num mono">{fmtMs(tq.engine_ms_p95)}</td><td className="num mono">{fmtMs(tq.engine_ms_mean)}</td></tr>
          <tr><td>Wall (including Python round trip)</td><td className="num mono">{fmtMs(tq.wall_ms_p50)}</td><td className="num mono">{fmtMs(tq.wall_ms_p95)}</td><td className="num mono">{fmtMs(tq.wall_ms_mean)}</td></tr>
        </tbody>
      </table>
      <FactGrid cols={3} items={[
        { label: `Full-scan aggregation${fsMedian ? ' (median)' : ''}`, value: fmtMs(fsEngine),
          sub: `engine · wall ${fmtMs(fsWall)}`, title: typeof fs?.query === 'string' ? fs.query : undefined },
        { label: 'Load time', value: fmtSec(d.load_seconds) },
        { label: 'Live queries since API start', value: fmtInt(live?.clickhouse_queries_since_start),
          sub: isNum(live?.clickhouse_engine_ms_p50) ? `live engine p50 ${fmtMs(live.clickhouse_engine_ms_p50)}` : 'no live latency sample yet' },
        ...Object.entries(rows).map(([k, v]) => ({ label: `${humanize(k)} rows`, value: fmtInt(v) })),
      ]} />
    </Card>
  );
}

function Neo4jCard({ sec, live }) {
  if (sec.missing) {
    return (
      <Card title="Neo4j identity graph" icon={Share2} subtitle={live?.graph_store ? `API currently reads the graph from: ${live.graph_store}` : null}>
        <NotRun reason={sec.reason} />
      </Card>
    );
  }
  const d = sec.data;
  const q = d.detection_query_ms || {};
  return (
    <Card title="Neo4j identity graph" icon={Share2}
      subtitle={`Graph load and deterministic Cypher detections${live?.graph_store ? ` · API currently reads the graph from: ${live.graph_store}` : ''}`}>
      <FactGrid cols={4} items={[
        { label: 'Identifier nodes', value: fmtInt(d.identifiers) },
        { label: 'Person nodes', value: fmtInt(d.persons) },
        { label: 'Relationships', value: fmtInt(d.relationships) },
        { label: 'Load time', value: fmtSec(d.load_seconds) },
        { label: 'Deterministic identifier links', value: fmtInt(d.deterministic_identifier_links) },
        { label: 'Cypher matches Python rule', value: <YesNo value={d.cypher_matches_python_rule} /> },
        { label: 'Household candidate pairs', value: fmtInt(d.household_candidate_pairs) },
        { label: 'Household candidate precision', value: fmtPct(d.household_candidate_precision) },
      ]} />
      <div className="two-col" style={{ marginTop: 16 }}>
        <div>
          <div className="sub-title">Detection query time</div>
          <HBarList rows={Object.entries(q).map(([k, v]) => ({ key: k, label: humanize(k), value: v }))} format={fmtMs} labelWidth={170} />
        </div>
        <div>
          <div className="sub-title">Identifiers shared by more than one customer</div>
          {(d.shared_identifiers || []).length ? (
            <table className="simple-table">
              <thead><tr><th>Type</th><th className="num">Identifiers</th><th className="num">Max customers</th><th className="num">Median</th></tr></thead>
              <tbody>
                {d.shared_identifiers.map(s => (
                  <tr key={s.type}>
                    <td>{idTypeMeta(s.type).label}</td>
                    <td className="num">{fmtInt(s.identifiers)}</td>
                    <td className="num">{fmtInt(s.max_customers)}</td>
                    <td className="num">{fmtNum(s.median_customers, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <span className="text-muted">{DASH}</span>}
        </div>
      </div>
    </Card>
  );
}

export default function BenchmarksTab() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(signal => {
    setLoading(true);
    setError(null);
    return getJSON('/api/benchmark', { signal })
      .then(d => { setData(d); setLoading(false); })
      .catch(err => { if (err.name !== 'AbortError') { setError(err); setLoading(false); } });
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    return () => ctrl.abort();
  }, [load]);

  if (!data && loading) return <Loading label="Loading pipeline metrics…" />;
  if (!data) return <ErrorNote error={error} onRetry={() => load()} />;

  const p = data.pipeline || {};
  return (
    <div className="stack">
      <div className="tab-toolbar">
        <div>
          <h2 className="tab-title">Model and pipeline benchmarks</h2>
          <div className="small text-muted">Every number below is read from the metrics the pipeline measured; nothing is hard-coded</div>
        </div>
        <div className="toolbar-right">
          <span className="query-time"><Timer size={12} aria-hidden="true" /> graph store: {data.live?.graph_store || DASH}</span>
          <button className="btn btn-outline btn-sm" onClick={() => load()} disabled={loading}>
            <RefreshCw size={13} className={loading ? 'spin' : ''} aria-hidden="true" /> Refresh
          </button>
        </div>
      </div>
      <ErrorNote error={error} />
      <DatasetCard dataset={data.dataset || p.dataset} scale={p.scale} machine={p.machine} steps={p.step_seconds} />
      <IdentityCard sec={section(p, 'identity')} />
      <div className="two-col">
        <FlinkCard sec={section(p, 'flink')} />
        <ClickHouseCard sec={section(p, 'clickhouse')} live={data.live} />
      </div>
      <ChurnCard sec={section(p, 'churn')} />
      <Neo4jCard sec={section(p, 'neo4j')} live={data.live} />
    </div>
  );
}
