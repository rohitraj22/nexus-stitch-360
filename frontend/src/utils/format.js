// Number and text formatting. Every value rendered in the UI goes through here so
// missing fields show as an em dash instead of "NaN" or "undefined".
export const DASH = '—';

export const isNum = v => typeof v === 'number' && Number.isFinite(v);

export function fmtInt(v) {
  return isNum(v) ? Math.round(v).toLocaleString('en-US') : DASH;
}

export function fmtNum(v, digits = 2) {
  return isNum(v)
    ? v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
    : DASH;
}

/** A 0–1 fraction as a percentage. Values under 1% keep two decimals so they don't round to 0.0%. */
export function fmtPct(fraction, digits = 1) {
  if (!isNum(fraction)) return DASH;
  const p = fraction * 100;
  // keep two decimals near the ends so 0.06% or 99.97% don't collapse to 0.0% / 100.0%
  const nearEnd = (p !== 0 && Math.abs(p) < 1) || (p > 99.9 && p < 100);
  const d = nearEnd ? Math.max(digits, 2) : digits;
  return `${fmtNum(p, d)}%`;
}

/** A value that is already in percent (e.g. churn_risk_pct). */
export function fmtPctValue(pct, digits = 1) {
  return isNum(pct) ? `${fmtNum(pct, digits)}%` : DASH;
}

/** Signed percentage points, e.g. "+1.69 pts". */
export function fmtPts(v, digits = 2) {
  if (!isNum(v)) return DASH;
  const s = v > 0 ? '+' : v < 0 ? '−' : '±';
  return `${s}${fmtNum(Math.abs(v), digits)} pts`;
}

export function fmtMs(ms) {
  if (!isNum(ms)) return DASH;
  if (Math.abs(ms) >= 10000) return `${fmtNum(ms / 1000, 1)} s`;
  return `${fmtNum(ms, Math.abs(ms) < 10 ? 3 : Math.abs(ms) < 1000 ? 2 : 0)} ms`;
}

export function fmtSec(s) {
  if (!isNum(s)) return DASH;
  return `${fmtNum(s, Math.abs(s) < 10 ? 2 : 1)} s`;
}

export function fmtScore(v, digits = 3) {
  return isNum(v) ? fmtNum(v, digits) : DASH;
}

export function fmtMoney(v) {
  return isNum(v) ? v.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }) : DASH;
}

export function fmtDateTime(ts) {
  if (!isNum(ts)) return DASH;
  return new Date(ts * 1000).toLocaleString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

export function fmtTime(ts) {
  if (!isNum(ts)) return DASH;
  return new Date(ts * 1000).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

export function fmtDuration(seconds) {
  if (!isNum(seconds)) return DASH;
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${m % 60}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

/** snake_case → "Sentence case". */
export function humanize(str) {
  if (str === null || str === undefined || str === '') return DASH;
  const s = String(str).replace(/_/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Split an identity-graph key like "email:a@b.com" into type and value. */
export function splitKey(key) {
  const i = String(key).indexOf(':');
  return i < 0 ? { type: 'unknown', value: String(key) } : { type: key.slice(0, i), value: key.slice(i + 1) };
}

/** cardname keys look like "4638|valentina gonzalez" or "????|name" (card unknown). */
export function prettyIdentifier(type, value) {
  if (type === 'cardname') {
    const [card, name] = String(value).split('|');
    const cardTxt = card && card !== '????' ? `•••• ${card}` : 'card unknown';
    return name ? `${cardTxt} · ${name}` : cardTxt;
  }
  return value;
}
