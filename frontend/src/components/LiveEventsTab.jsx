import { useMemo, useState } from 'react';
import { Send, Radio, Eraser, CircleCheck, Link2, Split, ExternalLink } from 'lucide-react';
import { postJSON } from '../utils/api';
import { CHANNELS, CHANNEL_ORDER, EVENT_TYPES, SENTIMENTS, RESOLUTIONS } from '../utils/constants';
import { fmtMs, fmtDuration, fmtTime, fmtNum, humanize, splitKey, isNum, DASH } from '../utils/format';
import { Card, ChannelTag, IdChip, ErrorNote } from './ui';

const ID_FIELDS = [
  { key: 'cust_id', label: 'Customer ID', placeholder: 'CUST_100001' },
  { key: 'email', label: 'Email', placeholder: 'name@example.com' },
  { key: 'phone', label: 'Phone', placeholder: '+1 (555) 010-0000' },
  { key: 'device_id', label: 'Device ID', placeholder: 'dev_…' },
  { key: 'cookie_id', label: 'Cookie ID', placeholder: 'ck_…' },
  { key: 'card_last4', label: 'Card last 4', placeholder: '1234' },
  { key: 'name', label: 'Name', placeholder: 'Full name' },
  { key: 'ip', label: 'IP address', placeholder: '203.0.113.7' },
];
const EMPTY_IDS = Object.fromEntries(ID_FIELDS.map(f => [f.key, '']));

function latestIdentifier(timeline, field) {
  const events = [...(timeline || [])].sort((a, b) => b.ts - a.ts);
  for (const e of events) {
    const v = e.identifiers?.[field];
    if (v) return String(v);
  }
  return '';
}

function ResultCard({ result, ms, selectedId, onOpenCustomer }) {
  const unresolved = String(result.person_id || '').startsWith('UNRESOLVED_');
  const isSelected = result.person_id === selectedId;
  return (
    <Card title="Resolution result" icon={CircleCheck} right={<span className="query-time">round trip {fmtMs(ms)}</span>}>
      <div className="result-grid">
        <div>
          <div className="kpi-label">Resolved to</div>
          <div className="result-person">
            <span className="mono">{result.person_id}</span>
            {unresolved && <span className="badge badge-gray">no known identifier matched</span>}
            {isSelected && <span className="badge badge-green">selected customer</span>}
            {!unresolved && result.person_id?.startsWith('CUST_') && (
              <button className="btn btn-ghost btn-sm" onClick={() => onOpenCustomer(result.person_id)}>
                <ExternalLink size={13} aria-hidden="true" /> Open journey
              </button>
            )}
          </div>
        </div>
        <div>
          <div className="kpi-label">Session</div>
          {result.stitched_into_existing_session ? (
            <div className="result-session">
              <span className="badge badge-blue"><Link2 size={12} aria-hidden="true" />Stitched into existing session</span>
              <span className="small text-muted">previous event {fmtDuration(result.seconds_since_previous_event)} earlier</span>
            </div>
          ) : (
            <div className="result-session">
              <span className="badge badge-gray"><Split size={12} aria-hidden="true" />Started a new session</span>
              <span className="small text-muted">
                {isNum(result.seconds_since_previous_event)
                  ? `previous event ${fmtDuration(result.seconds_since_previous_event)} earlier, outside the session gap`
                  : 'no earlier event for this person'}
              </span>
            </div>
          )}
          <div className="mono small text-muted">{result.session_id}</div>
        </div>
        <div>
          <div className="kpi-label">Resolution key</div>
          {result.resolution_key ? <IdChip {...splitKey(result.resolution_key)} /> : DASH}
        </div>
        <div>
          <div className="kpi-label">Matched identifiers</div>
          <div className="chip-row">
            {(result.matched_identifiers || []).length
              ? result.matched_identifiers.map(k => <IdChip key={k} {...splitKey(k)} />)
              : <span className="text-muted small">none</span>}
          </div>
        </div>
      </div>
      <div className="small text-muted note">Event <span className="mono">{result.event_id}</span> was written to ClickHouse and broadcast on the live stream.</div>
    </Card>
  );
}

export default function LiveEventsTab({ detail, stream, onIngested, onOpenCustomer }) {
  const [channel, setChannel] = useState('web');
  const [eventType, setEventType] = useState('checkout_error');
  const [friction, setFriction] = useState(0.8);
  const [sentiment, setSentiment] = useState('frustrated');
  const [resolution, setResolution] = useState('failed');
  const [ids, setIds] = useState(EMPTY_IDS);
  const [sending, setSending] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const profile = detail?.profile;
  const known = useMemo(() => ({
    cust_id: profile?.cust_id || '',
    email: profile?.email || latestIdentifier(detail?.timeline, 'email'),
    phone: profile?.phone || latestIdentifier(detail?.timeline, 'phone'),
    card_last4: profile?.card_last4 || '',
    name: profile?.name || '',
    device_id: latestIdentifier(detail?.timeline, 'device_id'),
    cookie_id: latestIdentifier(detail?.timeline, 'cookie_id'),
  }), [profile, detail?.timeline]);

  const presets = [
    { id: 'email', label: 'Email only', fields: ['email'] },
    { id: 'phone', label: 'Phone only', fields: ['phone'] },
    { id: 'card', label: 'Card + name', fields: ['card_last4', 'name'] },
    { id: 'device', label: 'Device only', fields: ['device_id'] },
    { id: 'cookie', label: 'Cookie only', fields: ['cookie_id'] },
    { id: 'cust', label: 'Customer ID', fields: ['cust_id'] },
  ];

  const applyPreset = fields => {
    setIds({ ...EMPTY_IDS, ...Object.fromEntries(fields.map(f => [f, known[f] || ''])) });
    setResult(null);
    setError(null);
  };

  const changeChannel = ch => {
    setChannel(ch);
    const belongsElsewhere = CHANNEL_ORDER.some(c => c !== ch && EVENT_TYPES[c].includes(eventType));
    if (belongsElsewhere && !EVENT_TYPES[ch].includes(eventType)) setEventType(EVENT_TYPES[ch][0]);
  };

  const filled = Object.entries(ids).filter(([, v]) => v.trim() !== '');

  const submit = async e => {
    e.preventDefault();
    if (!filled.length) {
      setError(new Error('Provide at least one identifier.'));
      return;
    }
    setSending(true);
    setError(null);
    const body = {
      channel,
      event_type: eventType.trim() || 'live_event',
      friction_score: Number(friction),
      sentiment,
      resolution_status: resolution,
      ...Object.fromEntries(filled.map(([k, v]) => [k, v.trim()])),
    };
    const t0 = performance.now();
    try {
      const res = await postJSON('/api/events', body);
      setResult({ data: res, ms: performance.now() - t0 });
      onIngested?.(res);
    } catch (err) {
      setError(err);
      setResult(null);
    }
    setSending(false);
  };

  return (
    <div className="grid-main-side">
      <div className="stack">
        <Card title="Send an event" icon={Send}
          subtitle="The API resolves identity with the GNN's identifier map, applies the Flink session-gap rule and writes the event to ClickHouse">
          <form onSubmit={submit} className="stack-sm">
            <div className="form-grid">
              <label className="form-group">
                <span className="form-label">Channel</span>
                <select className="form-select" value={channel} onChange={e => changeChannel(e.target.value)}>
                  {CHANNEL_ORDER.map(c => <option key={c} value={c}>{CHANNELS[c].label}</option>)}
                </select>
              </label>
              <label className="form-group">
                <span className="form-label">Event type</span>
                <input className="form-input" list="event-types" value={eventType} onChange={e => setEventType(e.target.value)} />
                <datalist id="event-types">
                  {EVENT_TYPES[channel].map(t => <option key={t} value={t}>{humanize(t)}</option>)}
                </datalist>
              </label>
              <label className="form-group">
                <span className="form-label">Sentiment</span>
                <select className="form-select" value={sentiment} onChange={e => setSentiment(e.target.value)}>
                  {SENTIMENTS.map(s => <option key={s} value={s}>{humanize(s)}</option>)}
                </select>
              </label>
              <label className="form-group">
                <span className="form-label">Resolution status</span>
                <select className="form-select" value={resolution} onChange={e => setResolution(e.target.value)}>
                  {RESOLUTIONS.map(s => <option key={s} value={s}>{humanize(s)}</option>)}
                </select>
              </label>
              <label className="form-group span-2">
                <span className="form-label">Friction score: <strong className="mono">{fmtNum(Number(friction), 2)}</strong></span>
                <input type="range" min="0" max="1" step="0.05" value={friction} onChange={e => setFriction(e.target.value)} />
              </label>
            </div>

            <div>
              <div className="form-label">Identifiers</div>
              <div className="preset-row">
                <span className="small text-muted">
                  Prefill from {profile ? <strong>{profile.name || profile.cust_id}</strong> : 'the selected customer'}:
                </span>
                {presets.map(p => {
                  const ok = p.fields.every(f => known[f]);
                  return (
                    <button key={p.id} type="button" className="pill" disabled={!ok} onClick={() => applyPreset(p.fields)}
                      title={ok ? p.fields.map(f => `${f}: ${known[f]}`).join('\n') : 'Not available for this customer'}>
                      {p.label}
                    </button>
                  );
                })}
                <button type="button" className="pill" onClick={() => setIds(EMPTY_IDS)}>
                  <Eraser size={12} aria-hidden="true" /> Clear
                </button>
              </div>
              <div className="form-grid">
                {ID_FIELDS.map(f => (
                  <label key={f.key} className="form-group">
                    <span className="form-label">{f.label}</span>
                    <input className="form-input mono" value={ids[f.key]} placeholder={f.placeholder}
                      onChange={e => setIds(prev => ({ ...prev, [f.key]: e.target.value }))} />
                  </label>
                ))}
              </div>
              <div className="small text-muted">
                Send only an email or a phone number to see the event stitched to the customer through a different identifier than the one on file.
              </div>
            </div>

            <div className="form-actions">
              <button className="btn btn-primary" type="submit" disabled={sending}>
                <Send size={14} aria-hidden="true" /> {sending ? 'Sending…' : 'Send event'}
              </button>
              <span className="small text-muted">{filled.length} identifier{filled.length === 1 ? '' : 's'} set</span>
            </div>
            <ErrorNote error={error} />
          </form>
        </Card>

        {result && (
          <ResultCard result={result.data} ms={result.ms} selectedId={detail?.cust_id} onOpenCustomer={onOpenCustomer} />
        )}
      </div>

      <Card
        title="Live stream"
        icon={Radio}
        subtitle="Every ingested event, pushed over the WebSocket"
        right={(
          <div className="toolbar-right">
            <span className="stream-status small">
              <span className={`status-dot ${stream.status}`} aria-hidden="true" />{stream.status === 'open' ? 'connected' : stream.status}
            </span>
            <button className="btn btn-ghost btn-sm" onClick={stream.clear} disabled={!stream.events.length}>Clear</button>
          </div>
        )}
      >
        {stream.events.length === 0 ? (
          <div className="text-muted small">Waiting for events. Send one from the form, or from any other client.</div>
        ) : (
          <ul className="live-log">
            {stream.events.map(ev => (
              <li key={`${ev.event_id}-${ev.received_at}`} className="live-item">
                <div className="live-item-head">
                  <ChannelTag channel={ev.channel} compact />
                  <strong>{humanize(ev.event_type)}</strong>
                  <span className="small text-muted">{fmtTime(ev.received_at)}</span>
                </div>
                <div className="live-item-body small">
                  {String(ev.person_id || '').startsWith('CUST_') ? (
                    <button className="link-btn mono" onClick={() => onOpenCustomer(ev.person_id)}>{ev.person_id}</button>
                  ) : <span className="mono">{ev.person_id || DASH}</span>}
                  {ev.stitched_into_existing_session
                    ? <span className="badge badge-blue">stitched</span>
                    : <span className="badge badge-gray">new session</span>}
                  {ev.resolution_key && <span className="text-muted">via <span className="mono">{ev.resolution_key}</span></span>}
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
