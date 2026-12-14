import { Suspense, lazy, useCallback, useEffect, useState } from 'react';
import { Route, Waypoints, ChartColumn, FlaskConical, Radio } from 'lucide-react';
import { getCached, getJSON, isAbort } from './utils/api';
import { fmtInt } from './utils/format';
import useLiveStream from './utils/useLiveStream';
import CustomerPicker from './components/CustomerPicker';
import JourneyTab from './components/JourneyTab';
import IdentityGraphTab from './components/IdentityGraphTab';
import BenchmarksTab from './components/BenchmarksTab';
import LiveEventsTab from './components/LiveEventsTab';
import { ErrorNote, Loading } from './components/ui';

// recharts is only needed by the Insights tab; keep it out of the initial bundle.
const InsightsTab = lazy(() => import('./components/InsightsTab'));

const TABS = [
  { id: 'journey', label: 'Customer Journey', Icon: Route },
  { id: 'graph', label: 'Identity Graph', Icon: Waypoints },
  { id: 'insights', label: 'Insights', Icon: ChartColumn },
  { id: 'benchmarks', label: 'Model & Benchmarks', Icon: FlaskConical },
  { id: 'live', label: 'Live Events', Icon: Radio },
];

const STREAM_LABEL = { open: 'Live stream connected', connecting: 'Connecting to live stream', closed: 'Live stream offline' };

export default function App() {
  const [tab, setTab] = useState('journey');
  const [health, setHealth] = useState(null);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailError, setDetailError] = useState(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [startupError, setStartupError] = useState(null);
  const stream = useLiveStream();

  useEffect(() => {
    getCached('/api/health').then(setHealth).catch(() => setHealth(null));
  }, []);

  // Auto-select the highest-risk customer on load.
  useEffect(() => {
    const ctrl = new AbortController();
    getJSON('/api/customers?sort=risk&limit=1', { signal: ctrl.signal })
      .then(data => {
        const top = data.customers?.[0];
        if (top) setSelected(prev => prev || top);
      })
      .catch(err => { if (!isAbort(err)) setStartupError(err); });
    return () => ctrl.abort();
  }, []);

  const custId = selected?.cust_id;
  useEffect(() => {
    if (!custId) return undefined;
    const ctrl = new AbortController();
    setDetailError(null);
    getJSON(`/api/customer/${encodeURIComponent(custId)}`, { signal: ctrl.signal })
      .then(setDetail)
      .catch(err => { if (!isAbort(err)) setDetailError(err); });
    return () => ctrl.abort();
  }, [custId, refreshNonce]);

  // Detail is keyed by cust_id below, so a stale detail is never shown for a new selection.
  const selectCustomer = useCallback(c => setSelected(c), []);

  const selectById = useCallback(id => {
    selectCustomer({ cust_id: id });
    setTab('journey');
  }, [selectCustomer]);

  const refreshDetail = useCallback(() => setRefreshNonce(n => n + 1), []);

  // Picker shows the analytics from the detail once it has loaded (fresher than the list row).
  const pickerValue = selected && detail?.cust_id === selected.cust_id
    ? { ...selected, ...detail.profile, risk_level: detail.analytics?.risk_level }
    : selected;
  const currentDetail = detail?.cust_id === custId ? detail : null;

  const needsCustomer = tab === 'journey' || tab === 'graph';

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <Waypoints size={20} color="#fff" />
            </div>
            <div>
              <div className="brand-name">NexusStitch 360</div>
              <div className="brand-tag">Cross-channel identity resolution and journey stitching</div>
            </div>
          </div>

          <div className="header-right">
            <CustomerPicker selected={pickerValue} onSelect={selectCustomer} />
            <div className="header-status">
              <div>
                {health?.dataset?.customers !== undefined
                  ? `${fmtInt(health.dataset.customers)} customers · ${fmtInt(health.dataset.events)} events`
                  : 'Connecting to API…'}
              </div>
              <div className="stream-status" title={STREAM_LABEL[stream.status]}>
                <span className={`status-dot ${stream.status}`} aria-hidden="true" />
                {STREAM_LABEL[stream.status]}
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="container main">
        <nav className="tabs" role="tablist">
          {TABS.map(({ id, label, Icon }) => (
            <button
              key={id}
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={`tab-btn ${tab === id ? 'active' : ''}`}
            >
              <Icon size={15} aria-hidden="true" />
              {label}
            </button>
          ))}
        </nav>

        <ErrorNote error={startupError} />

        {needsCustomer && !custId && !startupError && <Loading label="Finding the highest-risk customer…" />}
        {needsCustomer && custId && detailError && <ErrorNote error={detailError} onRetry={refreshDetail} />}
        {needsCustomer && custId && !detailError && !currentDetail && <Loading label="Loading customer…" />}

        <div className="fade-up" key={tab}>
          {tab === 'journey' && currentDetail && <JourneyTab detail={currentDetail} />}
          {tab === 'graph' && currentDetail && (
            <IdentityGraphTab detail={currentDetail} explainerOff={health?.components?.gnn_explainer === 'off'} />
          )}
          {tab === 'insights' && <Suspense fallback={<Loading label="Loading charts…" />}><InsightsTab /></Suspense>}
          {tab === 'benchmarks' && <BenchmarksTab />}
          {tab === 'live' && (
            <LiveEventsTab
              detail={currentDetail}
              stream={stream}
              onIngested={result => { if (result.person_id === custId) refreshDetail(); }}
              onOpenCustomer={selectById}
            />
          )}
        </div>
      </main>

      <footer className="footer">
        <div className="container footer-inner">
          <span>NexusStitch 360</span>
          <span>
            {health?.components
              ? `${health.components.identity_model} · ${health.components.olap_store} · ${health.components.graph_store}`
              : ''}
          </span>
        </div>
      </footer>
    </div>
  );
}
