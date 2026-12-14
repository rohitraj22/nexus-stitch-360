import { useMemo, useState } from 'react';
import { Lightbulb, UserRound, Sigma, Layers, Siren, Clock } from 'lucide-react';
import { RISK, RESOLUTION_BADGE, IDENTIFIER_FIELDS, RAISES, LOWERS, CHANNEL_ORDER } from '../utils/constants';
import {
  fmtInt, fmtNum, fmtPctValue, fmtPts, fmtDateTime, fmtTime, fmtDuration, fmtMoney, humanize, isNum, DASH,
} from '../utils/format';
import { Card, Kpi, RiskBadge, ChannelTag, IdChip, Meter, QueryTime } from './ui';

const SESSIONS_SHOWN = 8;

function groupSessions(timeline, sessions) {
  const meta = new Map((sessions || []).map(s => [s.session_id, s]));
  const groups = new Map();
  for (const e of timeline || []) {
    const id = e.session_id || `unsessioned:${e.event_id}`;
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(e);
  }
  return [...groups.entries()].map(([id, events]) => {
    events.sort((a, b) => a.ts - b.ts);
    const m = meta.get(id);
    const channels = [...new Set(events.map(e => e.channel))]
      .sort((a, b) => CHANNEL_ORDER.indexOf(a) - CHANNEL_ORDER.indexOf(b));
    const frictions = events.map(e => e.friction_score).filter(isNum);
    return {
      id,
      events,
      channels,
      // Flink's session window ends one gap after the last event; show the span of the events themselves.
      start: events[0]?.ts ?? m?.start,
      end: events[events.length - 1]?.ts ?? m?.end,
      maxFriction: m?.max_friction ?? (frictions.length ? Math.max(...frictions) : null),
      nFailed: m?.n_failed ?? events.filter(e => e.resolution_status === 'failed').length,
      nResolved: m?.n_resolved ?? events.filter(e => e.resolution_status === 'resolved').length,
      fromFlink: Boolean(m),
    };
  }).sort((a, b) => b.start - a.start);
}

function eventIdentifiers(ids) {
  if (!ids) return [];
  const out = [];
  const card = ids.card_last4;
  const name = ids.name;
  for (const [field, value] of Object.entries(ids)) {
    if (value === null || value === undefined || value === '') continue;
    if (field === 'card_last4' || field === 'name') continue;
    out.push({ type: IDENTIFIER_FIELDS[field] || field, value: String(value), field });
  }
  if (card || name) {
    out.push({ type: 'cardname', value: `${card || '????'}|${name || ''}`, field: 'card_last4/name' });
  }
  return out;
}

function ProfileCard({ profile, analytics }) {
  const rows = [
    ['Email', profile.email],
    ['Phone', profile.phone],
    ['Card', profile.card_last4 ? `•••• ${profile.card_last4}` : null],
    ['Location', profile.location],
    ['Household', profile.household_id],
    ['Tenure', isNum(profile.tenure_months) ? `${fmtInt(profile.tenure_months)} months` : null],
    ['Annual spend', fmtMoney(profile.annual_spend_usd)],
    ['Preferred channel', profile.preferred_channel ? <ChannelTag key="pc" channel={profile.preferred_channel} /> : null],
  ];
  return (
    <Card title="Profile" icon={UserRound}>
      <div className="profile-head">
        <div className="avatar" aria-hidden="true">
          {(profile.name || profile.cust_id || '?').split(' ').map(p => p[0]).slice(0, 2).join('')}
        </div>
        <div>
          <div className="profile-name">{profile.name || profile.cust_id}</div>
          <div className="profile-badges">
            <span className="mono text-muted small">{profile.cust_id}</span>
            {profile.tier && <span className="badge badge-blue">{profile.tier}</span>}
            <RiskBadge level={analytics.risk_level} />
          </div>
        </div>
      </div>
      <dl className="kv">
        {rows.map(([k, v]) => (
          <div key={k} className="kv-row">
            <dt>{k}</dt>
            <dd>{v ?? DASH}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}

function ActionBanner({ analytics }) {
  const level = String(analytics.risk_level || '').toUpperCase();
  const meta = RISK[level];
  return (
    <div className="action-banner" style={{ borderLeftColor: meta?.color || '#cbd5e1' }}>
      <Lightbulb size={18} aria-hidden="true" />
      <div>
        <div className="action-title">Recommended next action</div>
        <div>{analytics.next_best_action || 'No action recommended.'}</div>
      </div>
    </div>
  );
}

function ShapPanel({ analytics }) {
  const drivers = Array.isArray(analytics.shap) ? analytics.shap : [];
  const predicted = analytics.churn_risk_pct;
  const base = analytics.base_risk_pct;
  const hasBase = isNum(predicted) && isNum(base);
  const delta = hasBase ? predicted - base : null;
  const shownSum = drivers.reduce((s, d) => s + (isNum(d.risk_points) ? d.risk_points : 0), 0);
  const rest = hasBase ? delta - shownSum : null;

  const rows = drivers.map(d => ({
    key: d.feature,
    label: d.label || humanize(d.feature),
    value: d.value,
    points: d.risk_points,
    logOdds: d.shap_log_odds,
  }));
  if (isNum(rest) && Math.abs(rest) >= 0.005) {
    rows.push({ key: '__rest', label: 'All other features (net)', points: rest, rest: true });
  }
  const maxAbs = Math.max(0.01, ...rows.map(r => Math.abs(r.points || 0)));
  // Put the zero line in the middle only when contributions go both ways.
  const hasPos = rows.some(r => r.points > 0);
  const hasNeg = rows.some(r => r.points < 0);
  const zero = hasPos && hasNeg ? 50 : hasNeg ? 100 : 0;
  const span = hasPos && hasNeg ? 50 : 100;

  return (
    <Card
      title="Why this risk score"
      icon={Sigma}
      subtitle={analytics.model || 'Churn model with SHAP explanations'}
    >
      {hasBase ? (
        <div className="shap-equation">
          <div><div className="eq-label">Base risk</div><div className="eq-value">{fmtPctValue(base, 2)}</div></div>
          <div className="eq-op">+</div>
          <div><div className="eq-label">Feature contributions</div><div className="eq-value">{fmtPts(delta)}</div></div>
          <div className="eq-op">=</div>
          <div><div className="eq-label">Predicted churn risk</div><div className="eq-value strong">{fmtPctValue(predicted)}</div></div>
        </div>
      ) : (
        <div className="text-muted small">Base risk is not available for this model run.</div>
      )}

      <div className="shap-legend small text-muted">
        <span><span className="swatch" style={{ background: RAISES }} /> raises risk</span>
        <span><span className="swatch" style={{ background: LOWERS }} /> lowers risk</span>
      </div>

      <div className="shap-rows">
        {rows.map(r => {
          const w = (Math.abs(r.points || 0) / maxAbs) * span;
          const up = (r.points || 0) >= 0;
          return (
            <div key={r.key} className={`shap-row ${r.rest ? 'rest' : ''}`}
              title={r.rest ? 'Remaining features combined, so the bars add up to predicted minus base risk' : `SHAP ${fmtNum(r.logOdds, 4)} log-odds`}>
              <div className="shap-label">
                <span>{r.label}</span>
                {!r.rest && <span className="text-muted mono"> = {isNum(r.value) ? fmtNum(r.value, Number.isInteger(r.value) ? 0 : 2) : DASH}</span>}
              </div>
              <div className="shap-bar">
                <div className="shap-axis" style={{ left: `${zero}%` }} />
                <div
                  className="shap-fill"
                  style={{
                    width: `${w}%`,
                    left: up ? `${zero}%` : `${zero - w}%`,
                    background: up ? RAISES : LOWERS,
                    opacity: r.rest ? 0.45 : 1,
                  }}
                />
              </div>
              <div className="shap-value mono">{fmtPts(r.points)}</div>
            </div>
          );
        })}
      </div>

      <p className="small text-muted note">
        Risk points are SHAP log-odds contributions rescaled so they add up to predicted risk minus base risk
        ({hasBase ? `${fmtPctValue(predicted)} − ${fmtPctValue(base, 2)} = ${fmtPts(delta)}` : 'n/a'}; small differences are rounding).
        {isNum(analytics.friction_risk_points) && <> Friction-related features account for <strong>{fmtPts(analytics.friction_risk_points)}</strong>.</>}
      </p>
    </Card>
  );
}

function EventRow({ e, sessionStart }) {
  const ids = eventIdentifiers(e.identifiers);
  const payload = e.payload && typeof e.payload === 'object' ? Object.entries(e.payload) : [];
  return (
    <li className="event-row">
      <div className="event-time">
        <div>{fmtTime(e.ts)}</div>
        {isNum(sessionStart) && e.ts > sessionStart && <div className="text-muted small">+{fmtDuration(e.ts - sessionStart)}</div>}
      </div>
      <ChannelTag channel={e.channel} compact />
      <div className="event-body">
        <div className="event-head">
          <strong>{humanize(e.event_type)}</strong>
          {e.issue_type && <span className="text-muted small">{humanize(e.issue_type)}</span>}
          {e.resolution_status && (
            <span className={`badge ${RESOLUTION_BADGE[e.resolution_status] || 'badge-gray'}`}>{humanize(e.resolution_status)}</span>
          )}
          {e.sentiment && <span className="text-muted small">Sentiment: {e.sentiment}</span>}
        </div>
        <div className="event-meta">
          <div className="event-friction">
            <span className="text-muted small">Friction</span>
            <Meter value={e.friction_score} color="#475569" label={fmtNum(e.friction_score, 2)} />
          </div>
          {e.location && <span className="small text-muted">{e.location}</span>}
          {e.agent_id && <span className="small text-muted">Agent <span className="mono">{e.agent_id}</span></span>}
          {isNum(e.duration_sec) && <span className="small text-muted">{fmtDuration(e.duration_sec)}</span>}
          {isNum(e.amount_usd) && <span className="small text-muted">{fmtMoney(e.amount_usd)}</span>}
        </div>
        {ids.length > 0 && (
          <div className="chip-row">
            {ids.map(id => <IdChip key={`${id.field}:${id.value}`} type={id.type} value={id.value} />)}
          </div>
        )}
        {payload.length > 0 && (
          <div className="payload mono small">
            {payload.map(([k, v]) => <span key={k}>{k}: {typeof v === 'object' ? JSON.stringify(v) : String(v)}</span>)}
          </div>
        )}
      </div>
    </li>
  );
}

function SessionTimeline({ detail, groups }) {
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? groups : groups.slice(0, SESSIONS_SHOWN);
  return (
    <Card
      title="Journey timeline by stitched session"
      icon={Layers}
      subtitle="Events from every channel, grouped by the session the Flink job stitched them into"
      right={<QueryTime meta={detail.query_ms?.clickhouse_timeline} />}
    >
      {groups.length === 0 && <div className="text-muted">No events recorded for this customer.</div>}
      <ol className="session-list">
        {shown.map(g => (
          <li key={g.id} className="session">
            <div className="session-head">
              <div className="session-title">
                <strong>{fmtDateTime(g.start)}</strong>
                <span className="text-muted small">
                  {fmtInt(g.events.length)} {g.events.length === 1 ? 'event' : 'events'}
                  {g.end > g.start && <> over {fmtDuration(g.end - g.start)}</>}
                </span>
                {g.channels.length > 1 && <span className="badge badge-purple">Cross-channel</span>}
                {!g.fromFlink && <span className="badge badge-gray" title="Ingested live, after the Flink batch run">Live</span>}
              </div>
              <div className="session-stats">
                <span className="channel-stack">{g.channels.map(c => <ChannelTag key={c} channel={c} compact />)}</span>
                <span className="small text-muted">max friction {fmtNum(g.maxFriction, 2)}</span>
                {g.nFailed > 0 && <span className="badge badge-red">{fmtInt(g.nFailed)} failed</span>}
                {g.nResolved > 0 && <span className="badge badge-green">{fmtInt(g.nResolved)} resolved</span>}
              </div>
            </div>
            <div className="session-id mono small text-muted">{g.id.startsWith('unsessioned:') ? 'no session' : g.id}</div>
            <ul className="event-list">
              {g.events.map(e => <EventRow key={e.event_id} e={e} sessionStart={g.start} />)}
            </ul>
          </li>
        ))}
      </ol>
      {groups.length > SESSIONS_SHOWN && (
        <button className="btn btn-outline btn-sm" onClick={() => setShowAll(s => !s)}>
          {showAll ? 'Show fewer sessions' : `Show all ${fmtInt(groups.length)} sessions`}
        </button>
      )}
    </Card>
  );
}

function Incidents({ incidents }) {
  return (
    <Card
      title="Flink friction incidents"
      icon={Siren}
      subtitle="Sliding-window alerts where a failed digital touch and an assisted-channel contact fall in the same window; overlapping windows are merged"
    >
      {incidents.length === 0 ? (
        <div className="text-muted">No friction incidents detected for this customer.</div>
      ) : (
        <ul className="incident-list">
          {[...incidents].sort((a, b) => b.start - a.start).map(inc => (
            <li key={inc.incident_id} className="incident">
              <div className="incident-head">
                <Clock size={13} aria-hidden="true" />
                <strong>{fmtDateTime(inc.start)}</strong>
                <span className="text-muted small">to {fmtTime(inc.end)} · {fmtDuration(inc.end - inc.start)}</span>
              </div>
              <div className="incident-stats small">
                <span>Max friction <strong>{fmtNum(inc.max_friction, 2)}</strong></span>
                <span>Failed digital <strong>{fmtInt(inc.n_failed)}</strong></span>
                <span>Assisted contacts <strong>{fmtInt(inc.n_assisted)}</strong></span>
                <span>Alert windows <strong>{fmtInt(inc.windows)}</strong></span>
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

export default function JourneyTab({ detail }) {
  const profile = detail.profile || {};
  const analytics = detail.analytics || {};
  const timeline = useMemo(() => detail.timeline || [], [detail.timeline]);
  const groups = useMemo(() => groupSessions(timeline, detail.sessions), [timeline, detail.sessions]);
  const incidents = detail.incidents || [];
  const channelsUsed = new Set(timeline.map(e => e.channel)).size;
  const crossChannel = groups.filter(g => g.channels.length > 1).length;

  return (
    <div className="stack">
      <div className="kpi-grid-4">
        <Kpi label="Churn risk (30 days)" value={fmtPctValue(analytics.churn_risk_pct)}>
          <div className="kpi-sub"><RiskBadge level={analytics.risk_level} /></div>
        </Kpi>
        <Kpi
          label="Friction index"
          value={<>{fmtNum(analytics.friction_index, 1)}<span className="kpi-unit">/100</span></>}
          sub={isNum(analytics.friction_risk_points) ? `friction drivers ${fmtPts(analytics.friction_risk_points)} of risk` : null}
        />
        <Kpi label="Touches" value={fmtInt(timeline.length)} sub={`across ${fmtInt(channelsUsed)} ${channelsUsed === 1 ? 'channel' : 'channels'}`} />
        <Kpi label="Stitched sessions" value={fmtInt(groups.length)} sub={`${fmtInt(crossChannel)} cross-channel`} />
      </div>

      <ActionBanner analytics={analytics} />

      <div className="grid-side">
        <ProfileCard profile={profile} analytics={analytics} />
        <ShapPanel analytics={analytics} />
      </div>

      <div className="grid-main-side">
        <SessionTimeline detail={detail} groups={groups} />
        <Incidents incidents={incidents} />
      </div>
    </div>
  );
}
