// Thin fetch helpers. In production FastAPI serves the built app from the same
// origin; in development the Vite proxy forwards /api and /ws to the backend.
export const API = import.meta.env.VITE_API_URL || '';

function errorMessage(body, res) {
  const detail = body && body.detail;
  if (Array.isArray(detail)) {
    return detail.map(d => [d.loc?.slice(1).join('.'), d.msg].filter(Boolean).join(': ')).join('; ');
  }
  if (typeof detail === 'string') return detail;
  return `${res.status} ${res.statusText || 'request failed'}`;
}

async function handle(res) {
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) throw new Error(errorMessage(body, res));
  return body;
}

export async function getJSON(path, { signal } = {}) {
  return handle(await fetch(`${API}${path}`, { signal }));
}

export async function postJSON(path, payload) {
  return handle(await fetch(`${API}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }));
}

// Responses that do not change while the backend runs (pipeline metrics, health).
const cache = new Map();
export function getCached(path) {
  if (!cache.has(path)) {
    const p = getJSON(path).catch(err => {
      cache.delete(path);
      throw err;
    });
    cache.set(path, p);
  }
  return cache.get(path);
}

export function wsURL(path) {
  if (API) return API.replace(/^http/, 'ws') + path;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

export function isAbort(err) {
  return err && err.name === 'AbortError';
}
