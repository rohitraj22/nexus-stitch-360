import { useEffect, useMemo, useRef, useState } from 'react';
import { Waypoints, Microscope, Unlink, CircleCheck, CircleX, ListTree, MousePointerClick, Info } from 'lucide-react';
import { getCached, getJSON } from '../utils/api';
import { ID_TYPES, idTypeMeta, RAISES, INK } from '../utils/constants';
import { fmtInt, fmtNum, fmtPct, fmtMs, fmtSec, humanize, prettyIdentifier, splitKey, isNum, DASH } from '../utils/format';
import { Card, Loading, ErrorNote, IdChip, HBarList, Meter } from './ui';

const W = 700;
const H = 580;
const CX = W / 2;
const CY = H / 2;
const R_INNER = 195;
const R_OUTER = 256;
const MAX_NODES = 80;
const NONE = [];

const DETERMINISTIC_STROKE = '#1e293b';
const GNN_STROKE = '#6b8fc7';

function shortLabel(key, max = 22) {
  const { type, value } = splitKey(key);
  const s = prettyIdentifier(type, value);
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

/**
 * Small deterministic force layout (repulsion + springs + gravity), the customer's
 * cust: node pinned at the centre. Rejected (unmerged) neighbours sit on an outer ring.
 */
function computeLayout(nodes, edges, rejected, centerId) {
  const ids = nodes.map(n => n.id);
  const index = new Map(ids.map((id, i) => [id, i]));
  const n = ids.length;
  const ci = index.has(centerId) ? index.get(centerId) : -1;
  const pos = ids.map((id, i) => {
    if (i === ci) return { x: 0, y: 0 };
    const a = (2 * Math.PI * i) / Math.max(1, n) + 0.3;
    return { x: Math.cos(a) * 110, y: Math.sin(a) * 110 };
  });
  const links = edges
    .map(e => [index.get(e.source), index.get(e.target)])
    .filter(([a, b]) => a !== undefined && b !== undefined && a !== b);

  let temp = 40;
  for (let it = 0; it < 320; it += 1) {
    const disp = pos.map(() => ({ x: 0, y: 0 }));
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) {
        let dx = pos[i].x - pos[j].x;
        let dy = pos[i].y - pos[j].y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 0.01) { dx = 0.1 * (i - j); dy = 0.1; d2 = dx * dx + dy * dy; }
        const d = Math.sqrt(d2);
        const f = 5200 / d2;
        disp[i].x += (dx / d) * f; disp[i].y += (dy / d) * f;
        disp[j].x -= (dx / d) * f; disp[j].y -= (dy / d) * f;
      }
    }
    for (const [a, b] of links) {
      const dx = pos[a].x - pos[b].x;
      const dy = pos[a].y - pos[b].y;
      const d = Math.max(0.01, Math.hypot(dx, dy));
      const f = (d - 80) * 0.08;
      disp[a].x -= (dx / d) * f; disp[a].y -= (dy / d) * f;
      disp[b].x += (dx / d) * f; disp[b].y += (dy / d) * f;
    }
    for (let i = 0; i < n; i += 1) {
      if (i === ci) continue;
      const gx = disp[i].x - pos[i].x * 0.03;
      const gy = disp[i].y - pos[i].y * 0.03;
      const m = Math.hypot(gx, gy);
      if (m === 0) continue;
      const s = Math.min(m, temp) / m;
      pos[i].x += gx * s;
      pos[i].y += gy * s;
    }
    temp = Math.max(1, temp * 0.985);
  }

  const maxR = Math.max(1, ...pos.map(p => Math.hypot(p.x, p.y)));
  const scale = R_INNER / maxR;
  const placed = new Map(ids.map((id, i) => [id, { x: CX + pos[i].x * scale, y: CY + pos[i].y * scale }]));

  // outer ring: one node per distinct rejected identifier, near the inner node it was seen with
  const ext = [];
  const seen = new Set();
  rejected.forEach((r, k) => {
    if (seen.has(r.target) || placed.has(r.target)) return;
    seen.add(r.target);
    const src = placed.get(r.source);
    const ang = src && (Math.abs(src.x - CX) > 1 || Math.abs(src.y - CY) > 1)
      ? Math.atan2(src.y - CY, src.x - CX)
      : (2 * Math.PI * k) / Math.max(1, rejected.length);
    ext.push({ id: r.target, want: ang });
  });
  ext.sort((a, b) => a.want - b.want);
  const m = ext.length;
  const offset = m ? ext[0].want : 0;
  ext.forEach((e, k) => {
    const a = offset + (2 * Math.PI * k) / Math.max(m, 8);
    placed.set(e.id, { x: CX + Math.cos(a) * R_OUTER, y: CY + Math.sin(a) * R_OUTER, external: true });
  });
  return placed;
}

function nodeRadius(node, isCenter) {
  if (isCenter) return 20;
  return Math.min(16, 7 + 1.6 * Math.sqrt(node.n_events || 1));
}

function GraphCanvas({ graph, centerId, threshold, activeId, onPick }) {
  const [hover, setHover] = useState(null);
  const nodes = graph.nodes;
  const edges = graph.edges;
  const rejected = graph.rejected_links || NONE;
  const layout = useMemo(() => computeLayout(nodes, edges, rejected, centerId), [nodes, edges, rejected, centerId]);
  const focus = hover || activeId;
  const showAllLabels = nodes.length <= 30;
  const externalIds = [...new Set(rejected.map(r => r.target))].filter(id => layout.get(id)?.external);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="graph-svg" role="img" aria-label="Identity subgraph">
      <circle cx={CX} cy={CY} r={R_OUTER} fill="none" stroke="#e2e8f0" strokeDasharray="2 6" />

      {rejected.map((r, i) => {
        const a = layout.get(r.source);
        const b = layout.get(r.target);
        if (!a || !b) return null;
        const hot = focus === r.source || focus === r.target;
        return (
          <g key={`rej-${i}`}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={RAISES} strokeWidth={hot ? 1.8 : 1}
              strokeDasharray="3 4" opacity={hot ? 0.9 : 0.4} />
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth={10}>
              <title>{`Not merged: ${r.source} ↔ ${r.target}\nGNN link probability ${fmtPct(r.prob)} · seen together ${r.count}× · belongs to ${r.other_person}`}</title>
            </line>
          </g>
        );
      })}

      {edges.map((e, i) => {
        const a = layout.get(e.source);
        const b = layout.get(e.target);
        if (!a || !b) return null;
        const p = isNum(e.prob) ? e.prob : 0;
        const below = isNum(threshold) && p < threshold;
        const hot = focus === e.source || focus === e.target;
        return (
          <g key={`e-${i}`}>
            <line
              x1={a.x} y1={a.y} x2={b.x} y2={b.y}
              stroke={e.deterministic ? DETERMINISTIC_STROKE : GNN_STROKE}
              strokeWidth={1 + 3 * p}
              strokeDasharray={below ? '5 4' : undefined}
              opacity={focus && !hot ? 0.18 : 0.35 + 0.6 * p}
            />
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth={10}>
              <title>{`${e.source} ↔ ${e.target}\nGNN link probability ${fmtPct(e.prob)}${below ? ' (below threshold)' : ''}\nDeterministic rule: ${e.deterministic ? 'yes' : 'no'} · seen together ${e.count}×`}</title>
            </line>
            {hot && (
              <g transform={`translate(${(a.x + b.x) / 2}, ${(a.y + b.y) / 2})`} pointerEvents="none">
                <rect x={-21} y={-9} width={42} height={18} rx={4} fill="#fff" stroke="#cbd5e1" />
                <text textAnchor="middle" dy={4} fontSize={10} fill={INK.primary}>{fmtNum(p, 2)}</text>
              </g>
            )}
          </g>
        );
      })}

      {externalIds.map(id => {
        const p = layout.get(id);
        const { type } = splitKey(id);
        const meta = idTypeMeta(type);
        const active = activeId === id;
        return (
          <g key={id} className="graph-node" transform={`translate(${p.x}, ${p.y})`}
            onClick={() => onPick(id)} onMouseEnter={() => setHover(id)} onMouseLeave={() => setHover(null)}>
            <circle r={active ? 10 : 8} fill="#fff" stroke={meta.color} strokeWidth={2} strokeDasharray="2 2" />
            <text y={20} textAnchor="middle" fontSize={9} fill={INK.secondary}>{shortLabel(id, 18)}</text>
            <title>{`${meta.label}: ${id}\nSeen with this customer but not merged. Click to explain.`}</title>
          </g>
        );
      })}

      {nodes.map(node => {
        const p = layout.get(node.id);
        const isCenter = node.id === centerId;
        const meta = idTypeMeta(node.type);
        const Icon = meta.Icon;
        const r = nodeRadius(node, isCenter);
        const active = activeId === node.id;
        const showLabel = isCenter || showAllLabels || focus === node.id;
        return (
          <g key={node.id} className={`graph-node ${isCenter ? 'center' : ''}`} transform={`translate(${p.x}, ${p.y})`}
            onClick={() => !isCenter && onPick(node.id)}
            onMouseEnter={() => setHover(node.id)} onMouseLeave={() => setHover(null)}>
            {active && <circle r={r + 5} fill="none" stroke={INK.primary} strokeWidth={2} />}
            <circle r={r} fill={meta.color} stroke="#fff" strokeWidth={2} />
            <g transform={`translate(${-(isCenter ? 9 : 6)}, ${-(isCenter ? 9 : 6)})`} pointerEvents="none">
              <Icon size={isCenter ? 18 : 12} color="#fff" strokeWidth={2.2} />
            </g>
            {showLabel && (
              <text y={r + 12} textAnchor="middle" fontSize={isCenter ? 11 : 10}
                fontWeight={isCenter ? 600 : 400} fill={INK.primary} className="graph-label">
                {isCenter ? splitKey(node.id).value : shortLabel(node.id)}
              </text>
            )}
            <title>{`${meta.label}: ${node.id}\n${fmtInt(node.n_events)} events${isCenter ? '' : '\nClick to explain the link to the customer ID'}`}</title>
          </g>
        );
      })}
    </svg>
  );
}

function Legend({ types, threshold }) {
  return (
    <div className="graph-legend small">
      {types.map(t => {
        const m = idTypeMeta(t);
        return <span key={t}><span className="swatch round" style={{ background: m.color }} />{m.label}</span>;
      })}
      <span className="legend-sep" />
      <span><svg width="26" height="8" aria-hidden="true"><line x1="0" y1="4" x2="26" y2="4" stroke={DETERMINISTIC_STROKE} strokeWidth="3" /></svg>also linked by deterministic rules</span>
      <span><svg width="26" height="8" aria-hidden="true"><line x1="0" y1="4" x2="26" y2="4" stroke={GNN_STROKE} strokeWidth="3" /></svg>GNN only</span>
      <span>Line width = GNN link probability</span>
      {isNum(threshold) && (
        <span><svg width="26" height="8" aria-hidden="true"><line x1="0" y1="4" x2="26" y2="4" stroke={GNN_STROKE} strokeWidth="2" strokeDasharray="5 4" /></svg>below link threshold ({fmtNum(threshold, 2)})</span>
      )}
      <span><svg width="26" height="8" aria-hidden="true"><line x1="0" y1="4" x2="26" y2="4" stroke={RAISES} strokeWidth="1.5" strokeDasharray="3 4" /></svg>seen together, not merged</span>
    </div>
  );
}

function ExplainPanel({ pair, state, off }) {
  if (off) {
    return (
      <Card title="GNNExplainer" icon={Microscope}>
        <div className="state-box">
          <Info size={20} aria-hidden="true" />
          <div>GNNExplainer is turned off on this hosted demo: it loads PyTorch, which needs more memory than the
            free server has. Run the project locally to try it.</div>
        </div>
      </Card>
    );
  }
  if (!pair) {
    return (
      <Card title="GNNExplainer" icon={Microscope}>
        <div className="state-box">
          <MousePointerClick size={20} aria-hidden="true" />
          <div>Click any identifier in the graph to explain how the GNN scores its link to this customer.</div>
        </div>
      </Card>
    );
  }
  const d = state.data;
  return (
    <Card
      title="GNNExplainer"
      icon={Microscope}
      subtitle={<span className="pair"><IdChip {...splitKey(pair.a)} /> ↔ <IdChip {...splitKey(pair.b)} /></span>}
    >
      {state.status === 'loading' && <Loading label="Running GNNExplainer…" hint="This trains an explanation mask over the subgraph and usually takes a few seconds." />}
      {state.status === 'error' && <ErrorNote error={state.error} />}
      {state.status === 'done' && d && (
        <div className="stack-sm">
          <div className="explain-head">
            <div>
              <div className="kpi-label">Link probability</div>
              <div className="kpi-value">{fmtPct(d.link_probability)}</div>
            </div>
            {d.decision === 'LINK' ? (
              <span className="badge badge-green big"><CircleCheck size={14} aria-hidden="true" />Link</span>
            ) : (
              <span className="badge badge-red big"><CircleX size={14} aria-hidden="true" />{humanize(String(d.decision || '').toLowerCase())}</span>
            )}
          </div>
          <div className="small text-muted">
            {d.method}
            {d.subgraph && <> · {fmtInt(d.subgraph.nodes)} nodes, {fmtInt(d.subgraph.edges)} edges</>}
            {' · '}explained in {fmtSec(d.explain_seconds)} (round trip {fmtMs(state.ms)})
          </div>

          <div>
            <div className="sub-title">Node-feature attribution</div>
            <HBarList
              rows={(d.feature_attributions || []).map(f => ({ key: f.feature, label: humanize(f.feature), value: f.weight }))}
              format={v => fmtPct(v)}
              labelWidth={200}
            />
          </div>

          <div>
            <div className="sub-title">Most influential edges</div>
            <ul className="influence-list">
              {(d.influential_edges || []).map((e, i) => (
                <li key={`${e.source}-${e.target}-${i}`}>
                  <span className="pair"><IdChip compact {...splitKey(e.source)} /><span className="text-muted">↔</span><IdChip compact {...splitKey(e.target)} /></span>
                  <Meter value={e.importance} color="#475569" label={fmtNum(e.importance, 2)} />
                </li>
              ))}
            </ul>
          </div>

          <div>
            <div className="sub-title">Most influential identifiers</div>
            <ul className="influence-list">
              {(d.influential_identifiers || []).map(e => (
                <li key={e.identifier}>
                  <span className="pair"><IdChip {...splitKey(e.identifier)} /></span>
                  <Meter value={e.importance} color="#475569" label={fmtNum(e.importance, 2)} />
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </Card>
  );
}

function RejectedLinks({ rejected, onExplain }) {
  return (
    <Card
      title="Seen together but not merged"
      icon={Unlink}
      subtitle="Identifiers that appeared in the same events as this customer, but the GNN refused to link; they resolve to another person"
    >
      {rejected.length === 0 ? (
        <div className="text-muted">No rejected links for this customer.</div>
      ) : (
        <div className="table-wrap">
          <table className="simple-table">
            <thead>
              <tr>
                <th>This customer's identifier</th>
                <th>Seen with</th>
                <th className="num">Times together</th>
                <th className="num">GNN probability</th>
                <th>Resolved to</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rejected.map((r, i) => (
                <tr key={`${r.source}-${r.target}-${i}`}>
                  <td><IdChip {...splitKey(r.source)} /></td>
                  <td><IdChip {...splitKey(r.target)} /></td>
                  <td className="num">{fmtInt(r.count)}</td>
                  <td className="num mono">{fmtPct(r.prob, 2)}</td>
                  <td className="mono small">{r.other_person || DASH}</td>
                  <td><button className="btn btn-ghost btn-sm" onClick={() => onExplain(r.source, r.target)}>Explain</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function LinkTable({ edges, threshold }) {
  const [all, setAll] = useState(false);
  const sorted = [...edges].sort((a, b) => (a.prob ?? 0) - (b.prob ?? 0));
  const shown = all ? sorted : sorted.slice(0, 10);
  return (
    <Card title="Links inside this identity" icon={ListTree} subtitle="Every edge in the resolved cluster, weakest GNN probability first">
      <div className="table-wrap">
        <table className="simple-table">
          <thead>
            <tr><th>Identifier</th><th>Identifier</th><th className="num">GNN probability</th><th>Deterministic rule</th><th className="num">Times together</th></tr>
          </thead>
          <tbody>
            {shown.map((e, i) => (
              <tr key={`${e.source}-${e.target}-${i}`}>
                <td><IdChip {...splitKey(e.source)} /></td>
                <td><IdChip {...splitKey(e.target)} /></td>
                <td className="num mono">
                  {fmtPct(e.prob, 2)}
                  {isNum(threshold) && e.prob < threshold && <span className="badge badge-gray" style={{ marginLeft: 6 }}>below threshold</span>}
                </td>
                <td>{e.deterministic ? <span className="badge badge-blue">Yes</span> : <span className="text-muted">No</span>}</td>
                <td className="num">{fmtInt(e.count)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sorted.length > 10 && (
        <button className="btn btn-outline btn-sm" style={{ marginTop: 10 }} onClick={() => setAll(a => !a)}>
          {all ? 'Show fewer' : `Show all ${fmtInt(sorted.length)} links`}
        </button>
      )}
    </Card>
  );
}

export default function IdentityGraphTab({ detail, explainerOff = false }) {
  const graph = detail.identity_graph || { nodes: [], edges: [], rejected_links: [] };
  const centerId = `cust:${detail.cust_id}`;
  const [threshold, setThreshold] = useState(null);
  const [pair, setPair] = useState(null);
  const [state, setState] = useState({ status: 'idle' });
  const reqId = useRef(0);

  useEffect(() => {
    let live = true;
    getCached('/api/benchmark')
      .then(b => { if (live && isNum(b?.pipeline?.identity?.threshold)) setThreshold(b.pipeline.identity.threshold); })
      .catch(() => {});
    return () => { live = false; reqId.current += 1; };
  }, []);

  const shown = useMemo(() => {
    const nodes = graph.nodes || [];
    if (nodes.length <= MAX_NODES) return { nodes, edges: graph.edges || [], hidden: 0 };
    const keep = [...nodes].sort((a, b) => (b.id === centerId) - (a.id === centerId) || (b.n_events || 0) - (a.n_events || 0)).slice(0, MAX_NODES);
    const ids = new Set(keep.map(n => n.id));
    return { nodes: keep, edges: (graph.edges || []).filter(e => ids.has(e.source) && ids.has(e.target)), hidden: nodes.length - keep.length };
  }, [graph.nodes, graph.edges, centerId]);

  const panelRef = useRef(null);
  const explain = async (a, b, { scroll = false } = {}) => {
    if (explainerOff) return;
    const id = ++reqId.current;
    if (scroll) panelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    setPair({ a, b });
    setState({ status: 'loading' });
    const t0 = performance.now();
    try {
      const data = await getJSON(`/api/identity/explain?node_a=${encodeURIComponent(a)}&node_b=${encodeURIComponent(b)}`);
      if (id === reqId.current) setState({ status: 'done', data, ms: performance.now() - t0 });
    } catch (error) {
      if (id === reqId.current) setState({ status: 'error', error });
    }
  };

  const edges = graph.edges || [];
  const probs = edges.map(e => e.prob).filter(isNum);
  const types = Object.keys(ID_TYPES).filter(t => (graph.nodes || []).some(n => n.type === t)
    || (graph.rejected_links || []).some(r => splitKey(r.target).type === t));
  const rejected = graph.rejected_links || NONE;

  return (
    <div className="stack">
      <div className="grid-main-side wide-side">
        <Card
          title="Resolved identity subgraph"
          icon={Waypoints}
          subtitle="Every identifier the GraphSAGE link model resolved to this customer"
          right={<span className="query-time">{graph.source || 'graph'} · {fmtMs(graph.query_ms)}</span>}
        >
          <div className="graph-stats small">
            <span><strong>{fmtInt((graph.nodes || []).length)}</strong> identifiers</span>
            <span><strong>{fmtInt(edges.length)}</strong> links</span>
            <span><strong>{fmtInt(edges.filter(e => e.deterministic).length)}</strong> deterministic</span>
            <span>weakest link <strong>{probs.length ? fmtPct(Math.min(...probs)) : DASH}</strong></span>
            <span><strong>{fmtInt(rejected.length)}</strong> rejected neighbours</span>
            {shown.hidden > 0 && <span className="text-muted">showing the {MAX_NODES} busiest identifiers ({fmtInt(shown.hidden)} hidden)</span>}
          </div>
          {(graph.nodes || []).length === 0 ? (
            <div className="text-muted">No identity graph available for this customer.</div>
          ) : (
            <GraphCanvas
              graph={{ nodes: shown.nodes, edges: shown.edges, rejected_links: rejected }}
              centerId={centerId}
              threshold={threshold}
              activeId={pair?.a === centerId ? pair?.b : null}
              onPick={id => explain(centerId, id)}
            />
          )}
          <Legend types={types} threshold={threshold} />
        </Card>
        <div ref={panelRef} className="scroll-target"><ExplainPanel pair={pair} state={state} off={explainerOff} /></div>
      </div>

      <RejectedLinks rejected={rejected} onExplain={(a, b) => explain(a, b, { scroll: true })} />
      <LinkTable edges={edges} threshold={threshold} />
    </div>
  );
}
