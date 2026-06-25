import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';

// ─────────────────────────────────────────────────────────────────────
// Test infrastructure — runs before any vi.mock factory.
// ─────────────────────────────────────────────────────────────────────
//
// `vi.hoisted` makes shared mutable state available inside the mock
// factory, because vi.mock factories are themselves hoisted to the top
// of the file. We expose the shared arrays through the returned object
// and the mock factory uses them by referring to local variables
// declared inside the hoisted block.

const shared = vi.hoisted(() => {
  class FakeWebSocket {
    static instances: FakeWebSocket[] = [];
    static OPEN = 1;
    static CLOSED = 3;

    url: string;
    binaryType = 'arraybuffer';
    readyState: number = 0;
    sent: Array<Uint8Array> = [];
    onopen: ((ev?: any) => void) | null = null;
    onmessage: ((ev: { data: ArrayBuffer | Uint8Array }) => void) | null = null;
    onclose: ((ev?: any) => void) | null = null;
    onerror: ((ev?: any) => void) | null = null;

    constructor(url: string) {
      this.url = url;
      FakeWebSocket.instances.push(this);
    }

    send(data: any) {
      if (data instanceof Uint8Array) this.sent.push(data);
      else if (data instanceof ArrayBuffer) this.sent.push(new Uint8Array(data));
      else this.sent.push(new Uint8Array(0));
    }

    close() {
      this.readyState = FakeWebSocket.CLOSED;
      if (this.onclose) this.onclose({});
    }

    _emitOpen() {
      this.readyState = FakeWebSocket.OPEN;
      if (this.onopen) this.onopen({});
    }
    _emitMessage(bytes: Uint8Array) {
      if (!this.onmessage) return;
      const ab = new ArrayBuffer(bytes.length);
      new Uint8Array(ab).set(bytes);
      this.onmessage({ data: ab });
    }
    _emitClose() {
      this.readyState = FakeWebSocket.CLOSED;
      if (this.onclose) this.onclose({});
    }
  }

  const docs: any[] = [];
  const maps: any[] = [];

  return { FakeWebSocket, docs, maps };
});

vi.mock('yjs', () => {
  // The mock factory body runs during module evaluation, after
  // `vi.hoisted` has set up `shared`. We close over `shared` via a
  // helper that runs at call-time.
  function getShared() { return shared; }

  return {
    Doc: function (this: any) {
      this._updateObservers = [] as Array<(u: Uint8Array, origin: any) => void>;
      this._currentOrigin = this;
      this.transact = (fn: () => void, origin?: any) => {
        const prev = this._currentOrigin;
        this._currentOrigin = origin === undefined ? this : origin;
        try { fn(); } finally { this._currentOrigin = prev; }
      };
      this.getMap = (_name: string) => {
        const doc = this;
        const m: any = {
          name: _name,
          _doc: doc,
          _set: new Map<string, any>(),
          _observers: [] as Function[],
          set(k: string, v: any) {
            this._set.set(k, v);
            // Simulate a doc-level update fired with the current
            // transaction origin (mirrors real yjs behaviour).
            const payload = new Uint8Array([1, 2, 3]);
            doc._updateObservers.forEach((cb: any) => cb(payload, doc._currentOrigin));
            this._observers.forEach((o: any) => o([]));
          },
          get(k: string) { return this._set.get(k); },
          has(k: string) { return this._set.has(k); },
          delete(k: string) {
            const had = this._set.delete(k);
            if (!had) return false;
            const payload = new Uint8Array([2, 2, 2]);
            doc._updateObservers.forEach((cb: any) => cb(payload, doc._currentOrigin));
            this._observers.forEach((o: any) => o([]));
            return true;
          },
          toJSON() { return Object.fromEntries(this._set); },
          observe(cb: () => void) { this._observers.push(cb); },
          unobserve(cb: () => void) {
            this._observers = this._observers.filter((o: any) => o !== cb);
          },
        };
        getShared().maps.push(m);
        return m;
      };
      this.on = (ev: string, cb: any) => {
        if (ev === 'update') this._updateObservers.push(cb);
      };
      this.off = (ev: string, cb: any) => {
        if (ev === 'update') {
          this._updateObservers = this._updateObservers.filter((o: any) => o !== cb);
        }
      };
      getShared().docs.push(this);
      return this;
    },
    encodeStateAsUpdate: (_doc: any) => new Uint8Array([9, 9, 9]),
    applyUpdate: (doc: any, update: Uint8Array, origin?: any) => {
      // Re-emit through doc.on('update') with the supplied origin.
      const payload = update instanceof Uint8Array ? update : new Uint8Array(update || []);
      doc._updateObservers.forEach((cb: any) => cb(payload, origin));
    },
  };
});

beforeEach(() => {
  shared.FakeWebSocket.instances.length = 0;
  shared.docs.length = 0;
  shared.maps.length = 0;
  (global as any).WebSocket = shared.FakeWebSocket;
});

const loadHook = () => import('../useFormCollab');

describe('useFormCollab', () => {
  beforeEach(() => {
    shared.FakeWebSocket.instances.length = 0;
    shared.docs.length = 0;
    shared.maps.length = 0;
  });

  it('opens a WebSocket with the right URL', async () => {
    const { useFormCollab } = await loadHook();
    renderHook(() => useFormCollab('s-abc'));
    expect(shared.FakeWebSocket.instances).toHaveLength(1);
    expect(shared.FakeWebSocket.instances[0].url).toMatch(
      /\/api\/v1\/sessions\/s-abc\/form-collab$/,
    );
  });

  it('does nothing when sessionId is null', async () => {
    const { useFormCollab } = await loadHook();
    renderHook(() => useFormCollab(null));
    expect(shared.FakeWebSocket.instances).toHaveLength(0);
  });

  it('sends the initial doc state after the socket opens', async () => {
    const { useFormCollab } = await loadHook();
    const { result } = renderHook(() => useFormCollab('s-abc'));
    expect(result.current.connected).toBe(false);

    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });
    expect(result.current.connected).toBe(true);
    expect(ws.sent).toHaveLength(1);
    expect(ws.sent[0][0]).toBe(0); // sync-step-1 marker
    expect(ws.sent[0].length).toBeGreaterThan(1); // payload follows
  });

  it('applies received updates to the doc and re-renders fields', async () => {
    const { useFormCollab } = await loadHook();
    const { result } = renderHook(() => useFormCollab('s-abc'));

    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });
    const m = shared.maps[0];
    act(() => { m.set('chief_complaint', 'headache'); });

    await waitFor(() => {
      expect(result.current.fields.chief_complaint).toBe('headache');
    });
  });

  it('does NOT echo remote updates back to the server', async () => {
    const { useFormCollab } = await loadHook();
    renderHook(() => useFormCollab('s-abc'));
    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });
    const sentAfterOpen = ws.sent.length;

    // Inbound WS frame. The hook's ws.onmessage calls
    // applyUpdate(doc, payload, 'remote'); the mock re-fires
    // doc.on('update') with origin='remote', which the hook's
    // listener MUST skip.
    const msg = new Uint8Array([0, 7, 7, 7]);
    act(() => { ws._emitMessage(msg); });

    expect(ws.sent.length).toBe(sentAfterOpen);
  });

  it('sends local updates back over the socket', async () => {
    const { useFormCollab } = await loadHook();
    renderHook(() => useFormCollab('s-abc'));
    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });
    const sentAfterOpen = ws.sent.length;

    // Drive a local Y.Map mutation. The mock fires doc.on('update')
    // with origin === doc (NOT 'remote', NOT ws) so the hook's
    // listener echoes a frame over the WS.
    const m = shared.maps[0];
    act(() => { m.set('pmh', 'hypertension'); });

    await waitFor(() => {
      expect(ws.sent.length).toBeGreaterThan(sentAfterOpen);
    });
    const last = ws.sent[ws.sent.length - 1];
    expect(last[0]).toBe(0); // sync-step-1 framing
    expect(last.length).toBeGreaterThan(1);
  });

  it('closes the socket on unmount', async () => {
    const { useFormCollab } = await loadHook();
    const { unmount } = renderHook(() => useFormCollab('s-abc'));
    const ws = shared.FakeWebSocket.instances[0];
    const closeSpy = vi.spyOn(ws, 'close');
    unmount();
    expect(closeSpy).toHaveBeenCalled();
  });

  it('swaps sockets when sessionId changes and closes the previous one', async () => {
    const { useFormCollab } = await loadHook();
    const { rerender } = renderHook(({ sid }) => useFormCollab(sid), {
      initialProps: { sid: 's-1' },
    });
    expect(shared.FakeWebSocket.instances).toHaveLength(1);
    const first = shared.FakeWebSocket.instances[0];
    const firstClose = vi.spyOn(first, 'close');

    rerender({ sid: 's-2' });

    expect(shared.FakeWebSocket.instances).toHaveLength(2);
    expect(firstClose).toHaveBeenCalled();
    expect(shared.FakeWebSocket.instances[1].url).toMatch(
      /\/api\/v1\/sessions\/s-2\/form-collab$/,
    );
  });

  it('setField writes to the Y.Map, re-renders, and echoes to the server', async () => {
    const { useFormCollab } = await loadHook();
    const { result } = renderHook(() => useFormCollab('s-abc'));
    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });
    const sentAfterOpen = ws.sent.length;

    act(() => { result.current.setField('chief_complaint', 'chest pain'); });

    await waitFor(() => {
      expect(result.current.fields.chief_complaint).toBe('chest pain');
    });
    await waitFor(() => {
      expect(ws.sent.length).toBeGreaterThan(sentAfterOpen);
    });
    const last = ws.sent[ws.sent.length - 1];
    expect(last[0]).toBe(0); // sync-step-1 framing
  });

  it('setField with empty string deletes the key from the Y.Map', async () => {
    const { useFormCollab } = await loadHook();
    const { result } = renderHook(() => useFormCollab('s-abc'));
    const ws = shared.FakeWebSocket.instances[0];
    act(() => { ws._emitOpen(); });

    act(() => { result.current.setField('chief_complaint', 'headache'); });
    await waitFor(() => {
      expect(result.current.fields.chief_complaint).toBe('headache');
    });

    act(() => { result.current.setField('chief_complaint', ''); });
    await waitFor(() => {
      expect(result.current.fields.chief_complaint).toBeUndefined();
    });

    // Re-set after delete still works.
    act(() => { result.current.setField('chief_complaint', 'fever'); });
    await waitFor(() => {
      expect(result.current.fields.chief_complaint).toBe('fever');
    });
  });

  it('setField is a no-op before the WS is connected', async () => {
    const { useFormCollab } = await loadHook();
    const { result } = renderHook(() => useFormCollab('s-abc'));
    // Don't _emitOpen — ws is still in CONNECTING state.
    act(() => { result.current.setField('chief_complaint', 'x'); });
    // The mock's getMap stores locally even without a send, so the
    // local fields snapshot DOES reflect the write — that's intentional,
    // it just won't be echoed until the socket opens.
    expect(result.current.fields.chief_complaint).toBe('x');
    const ws = shared.FakeWebSocket.instances[0];
    expect(ws.sent.length).toBe(0);
  });
});