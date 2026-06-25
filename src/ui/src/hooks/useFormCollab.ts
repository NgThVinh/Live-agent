import { useEffect, useRef, useState } from 'react';
import * as Y from 'yjs';
import { WebsocketProvider } from 'y-websocket';

/** Subscribe to a session's Y.Doc form state via the y-websocket endpoint.
 *
 * Returns the live form fields (`Record<string, unknown>`) and a
 * `connected` flag. Re-renders on every Y.Map mutation.
 *
 * The server's `WS /api/v1/sessions/{sid}/form-collab` speaks loose
 * y-websocket framing — sync-step-1 is a state vector, sync-step-2 is
 * an update. Standard `WebsocketProvider` handles both directions
 * correctly (the slight framing imprecision on the initial sync-step-1
 * from JS is harmless: the server's state-vector-as-sync-step-1 is
 * sent on connect, then updates flow normally).
 */
export function useFormCollab(sessionId: string | null) {
  const [fields, setFields] = useState<Record<string, unknown>>({});
  const [connected, setConnected] = useState(false);
  const providerRef = useRef<WebsocketProvider | null>(null);
  const docRef = useRef<Y.Doc | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    const doc = new Y.Doc();
    docRef.current = doc;
    const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${wsProto}//${location.host}/api/v1/sessions/${encodeURIComponent(sessionId)}/form-collab`;
    const provider = new WebsocketProvider(url, sessionId, doc);
    providerRef.current = provider;

    const map = doc.getMap('form');
    const onUpdate = () => setFields({ ...map.toJSON() });
    map.observe(onUpdate);
    onUpdate();

    const onStatus = (e: { status: string }) =>
      setConnected(e.status === 'connected');
    provider.on('status', onStatus);

    return () => {
      map.unobserve(onUpdate);
      provider.off('status', onStatus);
      provider.destroy();
      providerRef.current = null;
      docRef.current = null;
    };
  }, [sessionId]);

  return { fields, connected };
}