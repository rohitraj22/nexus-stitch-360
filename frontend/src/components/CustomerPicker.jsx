import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Search, X } from 'lucide-react';
import { getJSON, isAbort } from '../utils/api';
import { RISK_ORDER, RISK, SORTS, TIERS } from '../utils/constants';
import { fmtInt, fmtPctValue, fmtNum } from '../utils/format';
import { RiskBadge } from './ui';

const PAGE = 50;

/**
 * Server-side customer search. The backend can hold tens of thousands of customers,
 * so the list is paged and filtered by /api/customers, never loaded in full.
 */
export default function CustomerPicker({ selected, onSelect }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [debounced, setDebounced] = useState('');
  const [risk, setRisk] = useState('ALL');
  const [tier, setTier] = useState('ALL');
  const [sort, setSort] = useState('risk');
  const [page, setPage] = useState({ key: '', items: [], total: 0 });
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const rootRef = useRef(null);

  // debounce typing
  useEffect(() => {
    const t = setTimeout(() => setDebounced(query.trim()), 250);
    return () => clearTimeout(t);
  }, [query]);

  const filterKey = `${debounced}|${risk}|${tier}|${sort}`;

  useEffect(() => {
    if (!open) return undefined;
    const ctrl = new AbortController();
    const params = new URLSearchParams({ q: debounced, risk, tier, sort, limit: String(PAGE), offset: String(offset) });
    setLoading(true);
    setError(null);
    getJSON(`/api/customers?${params}`, { signal: ctrl.signal })
      .then(data => {
        setPage(prev => ({
          key: filterKey,
          total: data.total,
          items: offset > 0 && prev.key === filterKey ? [...prev.items, ...data.customers] : data.customers,
        }));
        setLoading(false);
      })
      .catch(err => {
        if (isAbort(err)) return;
        setError(err);
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [open, debounced, risk, tier, sort, offset, filterKey]);

  // close on outside click / Escape
  useEffect(() => {
    if (!open) return undefined;
    const onDown = e => { if (rootRef.current && !rootRef.current.contains(e.target)) setOpen(false); };
    const onKey = e => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const changeFilter = setter => value => {
    setOffset(0);
    setter(value);
  };

  const items = page.key === filterKey ? page.items : [];
  const total = page.key === filterKey ? page.total : null;

  return (
    <div className="picker" ref={rootRef}>
      <button
        type="button"
        className="picker-trigger"
        onClick={() => {
          if (!open) setOffset(0);
          setOpen(!open);
        }}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <div className="picker-trigger-text">
          <span className="picker-name">{selected?.name || selected?.cust_id || 'Select a customer'}</span>
          {selected?.cust_id && <span className="mono text-muted small">{selected.cust_id}</span>}
        </div>
        {selected?.risk_level && <RiskBadge level={selected.risk_level} suffix="" />}
        <ChevronDown size={16} aria-hidden="true" />
      </button>

      {open && (
        <div className="picker-panel">
          <div className="picker-search">
            <Search size={14} aria-hidden="true" />
            <input
              type="text"
              placeholder="Search name, customer ID, email or location"
              value={query}
              onChange={e => { setOffset(0); setQuery(e.target.value); }}
              autoFocus
              aria-label="Search customers"
            />
            {query && (
              <button type="button" className="icon-btn" onClick={() => { setOffset(0); setQuery(''); }} aria-label="Clear search">
                <X size={14} />
              </button>
            )}
          </div>

          <div className="picker-filters">
            <label>
              <span>Sort</span>
              <select className="form-select" value={sort} onChange={e => changeFilter(setSort)(e.target.value)}>
                {SORTS.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}
              </select>
            </label>
            <label>
              <span>Tier</span>
              <select className="form-select" value={tier} onChange={e => changeFilter(setTier)(e.target.value)}>
                <option value="ALL">All tiers</option>
                {TIERS.map(t => <option key={t} value={t}>{t}</option>)}
              </select>
            </label>
          </div>

          <div className="pill-row" role="group" aria-label="Risk level">
            {['ALL', ...RISK_ORDER].map(r => (
              <button
                key={r}
                type="button"
                className={`pill ${risk === r ? 'active' : ''}`}
                onClick={() => changeFilter(setRisk)(r)}
              >
                {r === 'ALL' ? 'All risk levels' : RISK[r].label}
              </button>
            ))}
          </div>

          <div className="picker-count">
            {total === null
              ? (loading ? 'Searching…' : ' ')
              : `Showing ${fmtInt(items.length)} of ${fmtInt(total)} customers`}
          </div>

          {error && <div className="error-note small">{error.message}</div>}

          <ul className="picker-list" role="listbox">
            {items.map(c => {
              const isSel = selected?.cust_id === c.cust_id;
              return (
                <li key={c.cust_id}>
                  <button
                    type="button"
                    role="option"
                    aria-selected={isSel}
                    className={`picker-item ${isSel ? 'selected' : ''}`}
                    onClick={() => { onSelect(c); setOpen(false); }}
                  >
                    <div className="picker-item-main">
                      <div className="picker-item-name">{c.name || c.cust_id}</div>
                      <div className="picker-item-meta">
                        <span className="mono">{c.cust_id}</span> · {c.tier}{c.location ? ` · ${c.location}` : ''}
                      </div>
                    </div>
                    <div className="picker-item-side">
                      <RiskBadge level={c.risk_level} suffix="" />
                      <div className="picker-item-meta">
                        {fmtPctValue(c.churn_risk_pct)} churn · friction {fmtNum(c.friction_index, 1)}
                      </div>
                    </div>
                  </button>
                </li>
              );
            })}
            {!loading && total === 0 && <li className="picker-empty">No customers match these filters.</li>}
          </ul>

          {total !== null && items.length < total && (
            <button
              type="button"
              className="btn btn-outline btn-sm picker-more"
              disabled={loading}
              onClick={() => setOffset(items.length)}
            >
              {loading ? 'Loading…' : `Load ${fmtInt(Math.min(PAGE, total - items.length))} more`}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
