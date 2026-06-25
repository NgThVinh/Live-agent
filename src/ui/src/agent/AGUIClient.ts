import { AppState } from './AppState';
import type { AGUIEvent, AppStateSnapshot, StateSnapshotEvent } from './types';

type Listener = (event: AGUIEvent, state: AppState) => void;

/** SSE client for the AG-UI endpoint. */
export class AGUIClient {
  private state = new AppState();
  private listeners = new Set<Listener>();
  private abort: AbortController | null = null;
  private lastEventOffset: string | null = null;

  constructor(
    private sessionId: string,
    private baseUrl: string,
  ) {}

  getState(): AppState {
    return this.state;
  }

  on(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async connect(snapshot: AppStateSnapshot = { components: [] }): Promise<void> {
    this.abort = new AbortController();
    const resp = await fetch(`${this.baseUrl}/api/v1/sessions/${this.sessionId}/agent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        state: {
          components: snapshot.components,
          last_event_offset: snapshot.lastEventOffset ?? this.lastEventOffset,
        },
        messages: [],
      }),
      signal: this.abort.signal,
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`AGUIClient connect failed: ${resp.status}`);
    }
    this.consumeStream(resp.body);
  }

  disconnect(): void {
    this.abort?.abort();
    this.abort = null;
  }

  private async consumeStream(body: ReadableStream<Uint8Array>): Promise<void> {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx: number;
      while ((idx = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const parsed = parseFrame(frame);
        if (parsed) this.handleEvent(parsed);
      }
    }
  }

  private handleEvent(event: AGUIEvent): void {
    if (event.type === 'STATE_SNAPSHOT') {
      const snap = event as StateSnapshotEvent;
      // Build a fresh AppState for this snapshot so React's setState
      // sees a new reference and re-renders. Spreading the existing
      // instance into a plain object would drop the prototype methods
      // (getForm, getInsights) and crash the listener.
      const next = new AppState();
      next.reconcile(snap.snapshot);
      this.state = next;
      if (typeof snap.snapshot?.last_event_offset === 'string') {
        this.lastEventOffset = snap.snapshot.last_event_offset;
      }
      for (const cb of this.listeners) cb(event, next);
      return;
    }
    for (const cb of this.listeners) cb(event, this.state);
  }
}

function parseFrame(frame: string): AGUIEvent | null {
  let type: string | null = null;
  let data = '';
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) type = line.slice(6).trim();
    else if (line.startsWith('data:')) data += line.slice(5).trim();
  }
  if (!type || !data) return null;
  try {
    return JSON.parse(data) as AGUIEvent;
  } catch {
    return null;
  }
}
