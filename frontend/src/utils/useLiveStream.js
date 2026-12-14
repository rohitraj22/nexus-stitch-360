import { useEffect, useRef, useState } from 'react';
import { wsURL } from './api';

const MAX_EVENTS = 100;

/** Subscribes to /ws/stream and keeps the most recent LIVE_EVENT messages. Reconnects with backoff. */
export default function useLiveStream() {
  const [status, setStatus] = useState('connecting');
  const [events, setEvents] = useState([]);
  const retry = useRef(0);

  useEffect(() => {
    let ws = null;
    let timer = null;
    let closed = false;

    const connect = () => {
      setStatus('connecting');
      ws = new WebSocket(wsURL('/ws/stream'));
      ws.onopen = () => {
        retry.current = 0;
        setStatus('open');
      };
      ws.onmessage = e => {
        let msg;
        try {
          msg = JSON.parse(e.data);
        } catch {
          return;
        }
        if (msg && msg.type === 'LIVE_EVENT') {
          setEvents(prev => [{ ...msg, received_at: Date.now() / 1000 }, ...prev].slice(0, MAX_EVENTS));
        }
      };
      ws.onclose = () => {
        if (closed) return;
        setStatus('closed');
        const delay = Math.min(15000, 1000 * 2 ** retry.current);
        retry.current += 1;
        timer = setTimeout(connect, delay);
      };
      ws.onerror = () => ws.close();
    };

    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      if (ws) {
        ws.onclose = null;
        ws.onerror = null;
        ws.close();
      }
    };
  }, []);

  return { status, events, clear: () => setEvents([]) };
}
