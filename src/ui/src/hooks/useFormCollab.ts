import { useCallback, useEffect, useRef, useState } from 'react';
import * as Y from 'yjs';

/** Subscribe to a session's Y.Doc form state via a plain WebSocket.
 *
 * The backend's `WS /api/v1/sessions/{sid}/form-collab` speaks a loose
 * y-websocket framing:
 *   - server → client: `b"\x00" + Y.encodeStateAsUpdate(doc)` on connect
 *   - client → server: any binary; server applies `data[1:]` to its Y.Doc
 *
 * We can't use `WebsocketProvider` from `y-websocket` because its
 * constructor appends the room name to the URL, producing
 * `/api/v1/sessions/{sid}/form-collab/{sid}` which the backend rejects
 * with 403 (the session id is already baked into the path).
 *
 * Returns the live form fields (`Record<string, unknown>`), a
 * `connected` flag, and a `setField(name, value)` setter that mutates
 * the local Y.Map and lets the existing `doc.on('update')` observer
 * echo the change back to the server.
 */
export function useFormCollab(sessionId: string | null) {
  const [fields, setFields] = useState<Record<string, unknown>>({});
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const docRef = useRef<Y.Doc | null>(null);
  const mapRef = useRef<Y.Map<unknown> | null>(null);

  useEffect(() => {
    if (!sessionId) return;

    const doc = new Y.Doc();
    docRef.current = doc;

    const map = doc.getMap('form');
    mapRef.current = map;
    const onUpdate = () => setFields({ ...map.toJSON() });
    map.observe(onUpdate);
    onUpdate();

    // 'remote' is the sentinel we pass to Y.applyUpdate() for inbound
    // messages; the doc.on('update') handler below skips echoes for it.
    const wsProto = typeof location !== 'undefined' && location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = typeof location !== 'undefined' ? location.host : 'localhost';
    const url = `${wsProto}//${host}/api/v1/sessions/${encodeURIComponent(sessionId)}/form-collab`;
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      // Send our current state to the server. The backend applies
      // data[1:] as a Y.Doc update on its end.
      const update = Y.encodeStateAsUpdate(doc);
      const out = new Uint8Array(update.length + 1);
      out[0] = 0;
      out.set(update, 1);
      ws.send(out);
    };

    ws.onclose = () => {
      setConnected(false);
    };

    ws.onerror = () => {
      setConnected(false);
    };

    ws.onmessage = (e) => {
      const buf = e.data instanceof ArrayBuffer ? new Uint8Array(e.data) : null;
      if (!buf || buf.length === 0) return;
      // Strip the leading message-type byte; apply the rest as a Y.Doc
      // update. Tag the origin as 'remote' so the doc.on('update')
      // observer can skip echoing it back to the server.
      Y.applyUpdate(doc, buf.slice(1), 'remote');
    };

    const onLocalUpdate = (update: Uint8Array, origin: unknown) => {
      if (origin === 'remote' || origin === ws) return;
      if (ws.readyState !== WebSocket.OPEN) return;
      const out = new Uint8Array(update.length + 1);
      out[0] = 0;
      out.set(update, 1);
      ws.send(out);
    };
    doc.on('update', onLocalUpdate);

    return () => {
      map.unobserve(onUpdate);
      doc.off('update', onLocalUpdate);
      try { ws.close(); } catch (_) { /* ignore */ }
      wsRef.current = null;
      docRef.current = null;
      mapRef.current = null;
      setConnected(false);
    };
  }, [sessionId]);

  // Stable setter: reads the live map from `mapRef`. Empty values
  // (`null`, `""`, `[]`) delete the key so empty fields read as "—" in
  // the UI instead of persisting as empty strings.
  const setField = useCallback((name: string, value: unknown): void => {
    const map = mapRef.current;
    if (!map) return;
    if (value == null || value === '' || (Array.isArray(value) && value.length === 0)) {
      if (map.has(name)) map.delete(name);
      return;
    }
    map.set(name, value);
  }, []);

  return { fields, connected, setField };
}