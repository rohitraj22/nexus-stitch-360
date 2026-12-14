import { LoaderCircle, CircleAlert, CircleSlash, Timer } from 'lucide-react';
import { RISK, PRIMARY, channelMeta, idTypeMeta } from '../utils/constants';
import { fmtMs, fmtInt, prettyIdentifier, isNum } from '../utils/format';

export function Card({ title, icon: Icon, subtitle, right, children, className = '', bodyClass = 'card-p' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="card-head">
          <div>
            {title && (
              <h3 className="card-title">
                {Icon && <Icon size={15} aria-hidden="true" />}
                {title}
              </h3>
            )}
            {subtitle && <p className="card-sub">{subtitle}</p>}
          </div>
          {right && <div className="card-right">{right}</div>}
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

export function Kpi({ label, value, sub, accent, children }) {
  return (
    <div className="kpi-box">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={accent ? { color: accent } : undefined}>{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
      {children}
    </div>
  );
}

export function Loading({ label = 'Loading…', hint }) {
  return (
    <div className="state-box" role="status">
      <LoaderCircle size={20} className="spin" aria-hidden="true" />
      <div>{label}</div>
      {hint && <div className="text-muted small">{hint}</div>}
    </div>
  );
}

export function ErrorNote({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="error-note" role="alert">
      <CircleAlert size={16} aria-hidden="true" />
      <span>{String(error.message || error)}</span>
      {onRetry && <button className="btn btn-outline btn-sm" onClick={onRetry}>Retry</button>}
    </div>
  );
}

export function NotRun({ reason }) {
  return (
    <div className="not-run">
      <CircleSlash size={16} aria-hidden="true" />
      <div>
        <strong>Not run</strong>
        {reason && <div className="text-muted small">{reason}</div>}
      </div>
    </div>
  );
}

export function RiskBadge({ level, suffix = ' risk' }) {
  const meta = RISK[String(level || '').toUpperCase()];
  if (!meta) return <span className="badge badge-gray">Unscored</span>;
  return (
    <span className={`badge ${meta.badge}`}>
      <span className="dot" style={{ background: meta.color }} aria-hidden="true" />
      {meta.label}{suffix}
    </span>
  );
}

export function ChannelTag({ channel, compact = false }) {
  const m = channelMeta(channel);
  const Icon = m.Icon;
  return (
    <span className="channel-tag" title={m.label}>
      <span className="channel-icon" style={{ background: m.color }} aria-hidden="true">
        <Icon size={12} color="#fff" />
      </span>
      {!compact && <span>{m.label}</span>}
    </span>
  );
}

export function IdChip({ type, value, title, compact = false }) {
  const m = idTypeMeta(type);
  const Icon = m.Icon;
  return (
    <span className="id-chip" title={title || `${m.label}: ${value}`}>
      <Icon size={11} aria-label={compact ? m.label : undefined} aria-hidden={compact ? undefined : 'true'} />
      {!compact && <span className="id-chip-type">{m.label}</span>}
      <span className="mono">{prettyIdentifier(type, value)}</span>
    </span>
  );
}

/** Horizontal 0–1 meter with the value printed beside it. */
export function Meter({ value, color, label, max = 1 }) {
  const w = isNum(value) ? Math.max(0, Math.min(1, value / max)) * 100 : 0;
  return (
    <div className="meter">
      <div className="meter-track"><div className="meter-fill" style={{ width: `${w}%`, background: color }} /></div>
      <span className="meter-label">{label}</span>
    </div>
  );
}

/**
 * ClickHouse query timing reported by the backend ({engine_ms, wall_ms, rows_returned}).
 * Older pipeline runs call the row count rows_read; it is the same number (result rows).
 */
export function QueryTime({ meta, label = 'ClickHouse' }) {
  if (!meta) return null;
  const rows = meta.rows_returned ?? meta.rows_read;
  return (
    <span className="query-time" title="Engine time is measured inside ClickHouse; wall time includes the Python round trip.">
      <Timer size={12} aria-hidden="true" />
      {label} {fmtMs(meta.engine_ms)} engine · {fmtMs(meta.wall_ms)} wall
      {isNum(rows) && <> · {fmtInt(rows)} {rows === 1 ? 'row' : 'rows'}</>}
    </span>
  );
}

/** Label/value grid used for model and pipeline facts. */
export function FactGrid({ items, cols = 3 }) {
  return (
    <dl className="fact-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
      {items.filter(Boolean).map(it => (
        <div key={it.label} className="fact" title={it.title}>
          <dt>{it.label}</dt>
          <dd>{it.value}</dd>
          {it.sub && <div className="fact-sub">{it.sub}</div>}
        </div>
      ))}
    </dl>
  );
}

/** Horizontal bar list in plain HTML: robust with long category labels. One series, so no legend. */
export function HBarList({ rows, format, color = PRIMARY, max, labelWidth = 220 }) {
  const m = max ?? Math.max(1e-9, ...rows.map(r => (isNum(r.value) ? r.value : 0)));
  return (
    <div className="hbar-list">
      {rows.map(r => {
        const w = isNum(r.value) ? Math.max(0, Math.min(1, r.value / m)) * 100 : 0;
        return (
          <div className="hbar-row" key={r.key ?? r.label} title={`${r.title || r.label}: ${format(r.value)}`}>
            <div className="hbar-label" style={{ flexBasis: labelWidth }}>
              {r.label}
              {r.sub && <span className="text-muted small"> {r.sub}</span>}
            </div>
            <div className="hbar-track">
              <div className="hbar-fill" style={{ width: `${w}%`, background: r.color || color }} />
            </div>
            <div className="hbar-value mono">{format(r.value)}</div>
          </div>
        );
      })}
    </div>
  );
}
