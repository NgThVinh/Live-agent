import { useEffect, useRef } from 'react';
import { pushFormConflict } from './useTelemetryStore';
import type { FormConflictEvent } from '../types/forms';

/** Subscribe to the AG-UI SSE endpoint for a session and surface
 * `form_conflict` events into the store. Other events are ignored —
 * the debug UI observes conflicts and form state via Y.Doc, not the
 * AG-UI's STATE_SNAPSHOT.
 */
export function useAguiSse(sessionId: string | null) {
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    const controller = new AbortController();
    abortRef.current = controller;
    void (async () => {
      try {
        const resp = await fetch(`/api/v1/sessions/${encodeURIComponent(sessionId)}/agent`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ state: { components: [] }, messages: [] }),
          signal: controller.signal,
        });
        if (!resp.ok || !resp.body) return;
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          let idx: number;
          while ((idx = buf.indexOf('\n\n')) >= 0) {
            const frame = buf.slice(0, idx);
            buf = buf.slice(idx + 2);
            const ev = parseSseFrame(frame);
            if (!ev) continue;
            if (ev.event === 'form_conflict') {
              try {
                const data = JSON.parse(ev.data) as FormConflictEvent;
                pushFormConflict(data);
              } catch { /* malformed payload — ignore */ }
            }
          }
        }
      } catch (e) {
        if ((e as Error)?.name !== 'AbortError') {
          // Non-fatal — keep the rest of the UI alive.
          // eslint-disable-next-line no-console
          console.warn('AG-UI SSE error', e);
        }
      }
    })();

    return () => {
      controller.abort();
      abortRef.current = null;
    };
  }, [sessionId]);
}

interface ParsedFrame { event: string; data: string }

function parseSseFrame(frame: string): ParsedFrame | null {
  let event: string | null = null;
  let data = '';
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) data += line.slice(5).trim();
  }
  if (!event || !data) return null;
  return { event, data };
}