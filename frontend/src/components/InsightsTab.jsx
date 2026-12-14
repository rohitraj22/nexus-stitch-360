import { useCallback, useEffect, useState } from 'react';
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, Cell, LabelList,
} from 'recharts';
import { ChartColumn, RefreshCw, Flame, ArrowRightLeft, Clock3, ShieldAlert, ListOrdered } from 'lucide-react';
import { getJSON } from '../utils/api';
import { channelMeta, RISK, RISK_ORDER, PRIMARY, INK } from '../utils/constants';
import { fmtInt, fmtNum, fmtPct, humanize, isNum } from '../utils/format';
import { Card, Kpi, Loading, ErrorNote, QueryTime, ChannelTag, HBarList, Meter } from './ui';

const AXIS_TICK = { fontSize: 11, fill: INK.secondary };

function ChartTooltip({ active, payload, label, format, name }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tip">
      <div className="chart-tip-title">{label}</div>
      <div>{name}: <strong>{format(payload[0].value)}</strong></div>
    </div>
  );
}

function ChannelMetric({ data, dataKey, title, format, tickFormat }) {
  return (
    <div className="mini-chart">
      <div className="sub-title">{title}</div>
      <ResponsiveContainer width="100%" height={190}>
        <BarChart data={data} margin={{ top: 20, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={INK.grid} />
          <XAxis dataKey="label" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: INK.axis }} interval={0} />
          <YAxis tickFormatter={tickFormat || format} tick={AXIS_TICK} tickLine={false} axisLine={false} width={48} />
          <Tooltip cursor={{ fill: 'rgba(15,23,42,0.04)' }} content={<ChartTooltip format={format} name={title} />} />
          <Bar dataKey={dataKey} radius={[4, 4, 0, 0]} maxBarSize={44} isAnimationActive={false}>
            {data.map(d => <Cell key={d.channel} fill={d.color} />)}
            <LabelList dataKey={dataKey} position="top" formatter={format} style={{ fontSize: 11, fill: INK.primary }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function SessionOutcomes({ totals }) {
  const parts = [
    { key: 'resolved', label: 'Resolved', color: '#0aac23', n: totals.resolved },
    { key: 'unresolved', label: 'Failed, never resolved', color: '#dc3c3d', n: totals.unresolved },
    { key: 'pending', label: 'No outcome yet', color: '#94a3b8', n: totals.pending },
  ];
  const total = parts.reduce((s, p) => s + (isNum(p.n) ? p.n : 0), 0);
  if (!total) return null;
  return (
    <div>
      <div className="stacked-bar" role="img" aria-label="Session outcomes">
        {parts.map(p => (
          <div key={p.key} style={{ width: `${(p.n / total) * 100}%`, background: p.color }}
            title={`${p.label}: ${fmtInt(p.n)} (${fmtPct(p.n / total)})`} />
        ))}
      </div>
      <div className="stacked-legend small">
        {parts.map(p => (
          <span key={p.key}>
            <span className="swatch" style={{ background: p.color }} />
            {p.label} <strong>{fmtInt(p.n)}</strong> <span className="text-muted">({fmtPct(p.n / total)})</span>
          </span>
        ))}
      </div>
    </div>
  );
}

function transitionLabel(t) {
  const [a, b] = String(t).split(' → ');
  return b ? `${channelMeta(a).label} → ${channelMeta(b).label}` : t;
}

export default function InsightsTab() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(signal => {
    setLoading(true);
    setError(null);
    return getJSON('/api/analytics/summary', { signal })
      .then(d => { setData(d); setLoading(false); })
      .catch(err => { if (err.name !== 'AbortError') { setError(err); setLoading(false); } });
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    return () => ctrl.abort();
  }, [load]);

  if (!data && loading) return <Loading label="Running ClickHouse aggregations…" />;
  if (!data) return <ErrorNote error={error} onRetry={() => load()} />;

  const t = data.totals || {};
  const channels = (data.by_channel || []).map(c => ({ ...c, label: channelMeta(c.channel).label, color: channelMeta(c.channel).color }));
  const risk = data.risk_distribution || {};
  const riskTotal = RISK_ORDER.reduce((s, k) => s + (risk[k] || 0), 0);
  const riskData = RISK_ORDER.map(k => ({ level: k, label: RISK[k].label, customers: risk[k] || 0, color: RISK[k].color }));
  const hourly = (data.hourly || []).map(h => ({ ...h, label: String(h.hour).padStart(2, '0') }));

  return (
    <div className="stack">
      <div className="tab-toolbar">
        <div>
          <h2 className="tab-title">Portfolio insights</h2>
          <div className="small text-muted">Aggregated live from the ClickHouse event, session and customer tables</div>
        </div>
        <div className="toolbar-right">
          <QueryTime meta={data.query_ms} label="ClickHouse totals query" />
          <button className="btn btn-outline btn-sm" onClick={() => load()} disabled={loading}>
            <RefreshCw size={13} className={loading ? 'spin' : ''} aria-hidden="true" /> Refresh
          </button>
        </div>
      </div>
      <ErrorNote error={error} />

      <div className="kpi-grid-4">
        <Kpi label="Events" value={fmtInt(t.events)} sub={`${fmtInt(t.persons)} resolved persons`} />
        <Kpi label="Stitched sessions" value={fmtInt(t.sessions)}
          sub={`${fmtInt(t.cross_channel)} cross-channel (${fmtPct(t.cross_channel / t.sessions)})`} />
        <Kpi label="Average friction" value={fmtNum(t.avg_friction, 3)}
          sub={`${fmtInt(t.failed_events)} failed events (${fmtPct(t.failed_events / t.events)})`} />
        <Kpi label="Flink friction incidents" value={fmtInt(t.friction_incidents)}
          sub={isNum(t.persons) && t.persons ? `${fmtNum(t.friction_incidents / t.persons, 2)} per person` : null} />
      </div>

      <Card title="Session outcomes" icon={ListOrdered} subtitle="Every stitched session, by whether any touch resolved the customer's issue">
        <SessionOutcomes totals={t} />
      </Card>

      <Card title="Channels" icon={ChartColumn} subtitle="Volume, friction, failure and resolution per channel">
        <div className="mini-grid">
          <ChannelMetric data={channels} dataKey="events" title="Events" format={fmtInt} tickFormat={v => (v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: 1 })}k` : fmtInt(v))} />
          <ChannelMetric data={channels} dataKey="avg_friction" title="Average friction" format={v => fmtNum(v, 3)} tickFormat={v => fmtNum(v, 2)} />
          <ChannelMetric data={channels} dataKey="failure_rate" title="Failure rate" format={v => fmtPct(v)} tickFormat={v => fmtPct(v, 0)} />
          <ChannelMetric data={channels} dataKey="resolution_rate" title="Resolution rate" format={v => fmtPct(v)} tickFormat={v => fmtPct(v, 0)} />
        </div>
      </Card>

      <div className="two-col">
        <Card title="Top issues" icon={ListOrdered} subtitle="Issue types by event volume">
          <div className="table-wrap">
            <table className="simple-table">
              <thead><tr><th>Issue</th><th className="num">Events</th><th>Avg friction</th><th>Failure rate</th></tr></thead>
              <tbody>
                {(data.issues || []).map(i => (
                  <tr key={i.issue_type}>
                    <td>{humanize(i.issue_type)}</td>
                    <td className="num">{fmtInt(i.events)}</td>
                    <td><Meter value={i.avg_friction} color="#475569" label={fmtNum(i.avg_friction, 3)} /></td>
                    <td><Meter value={i.failure_rate} color="#475569" label={fmtPct(i.failure_rate)} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="High-friction hotspots" icon={Flame} subtitle="Channel and event type combinations among events with high friction scores">
          <div className="table-wrap">
            <table className="simple-table">
              <thead><tr><th>Channel</th><th>Event type</th><th className="num">Events</th><th className="num">Avg friction</th></tr></thead>
              <tbody>
                {(data.hotspots || []).map(h => (
                  <tr key={`${h.channel}-${h.event_type}`}>
                    <td><ChannelTag channel={h.channel} /></td>
                    <td>{humanize(h.event_type)}</td>
                    <td className="num">{fmtInt(h.events)}</td>
                    <td className="num mono">{fmtNum(h.avg_friction, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <div className="two-col">
        <Card title="Channel transitions" icon={ArrowRightLeft} subtitle="Consecutive touches inside a stitched session that switch channel">
          <HBarList
            rows={(data.transitions || []).map(tr => ({ key: tr.transition, label: transitionLabel(tr.transition), value: tr.n }))}
            format={fmtInt}
            labelWidth={210}
          />
        </Card>

        <Card title="Churn risk distribution" icon={ShieldAlert} subtitle={`${fmtInt(riskTotal)} scored customers by LightGBM risk level`}>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={riskData} margin={{ top: 22, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke={INK.grid} />
              <XAxis dataKey="label" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: INK.axis }} />
              <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={48} tickFormatter={fmtInt} />
              <Tooltip cursor={{ fill: 'rgba(15,23,42,0.04)' }} content={<ChartTooltip format={fmtInt} name="Customers" />} />
              <Bar dataKey="customers" radius={[4, 4, 0, 0]} maxBarSize={56} isAnimationActive={false}>
                {riskData.map(d => <Cell key={d.level} fill={d.color} />)}
                <LabelList dataKey="customers" position="top"
                  formatter={v => `${fmtInt(v)} (${riskTotal ? fmtPct(v / riskTotal) : '—'})`}
                  style={{ fontSize: 11, fill: INK.primary }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="Hourly pattern" icon={Clock3} subtitle="Events and average friction by hour of day of the event timestamp">
        <div className="two-col">
          <div className="mini-chart">
            <div className="sub-title">Events per hour</div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={hourly} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={INK.grid} />
                <XAxis dataKey="label" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: INK.axis }} interval={2} />
                <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={48} tickFormatter={fmtInt} />
                <Tooltip cursor={{ fill: 'rgba(15,23,42,0.04)' }} content={<ChartTooltip format={fmtInt} name="Events" />} />
                <Bar dataKey="events" fill={PRIMARY} radius={[3, 3, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mini-chart">
            <div className="sub-title">Average friction per hour</div>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={hourly} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={INK.grid} />
                <XAxis dataKey="label" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: INK.axis }} interval={2} />
                <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={48}
                  domain={[min => Math.floor(min * 50) / 50, max => Math.ceil(max * 50) / 50]} tickFormatter={v => fmtNum(v, 2)} />
                <Tooltip content={<ChartTooltip format={v => fmtNum(v, 4)} name="Avg friction" />} />
                <Line type="linear" dataKey="avg_friction" stroke={PRIMARY} strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>
    </div>
  );
}
