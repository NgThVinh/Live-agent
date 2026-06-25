import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor, act } from '@testing-library/react';

// Stub the y-websocket module so we don't open a real socket.
const providers: any[] = [];
vi.mock('y-websocket', () => {
  return {
    WebsocketProvider: vi.fn(function (this: any, url: string, room: string, opts: any) {
      this.url = url; this.room = room; this.opts = opts;
      this._doc = opts.doc;
      const handlers: Record<string, Function[]> = {};
      this.on = (ev: string, cb: Function) => {
        (handlers[ev] ||= []).push(cb);
      };
      this.off = (ev: string, cb: Function) => {
        handlers[ev] = (handlers[ev] || []).filter((h: Function) => h !== cb);
      };
      this.emit = (ev: string, ...args: any[]) => {
        (handlers[ev] || []).forEach((cb) => cb(...args));
      };
      this.awareness = {
        setLocalState: vi.fn(),
        getStates: () => new Map(),
        on: vi.fn(),
        off: vi.fn(),
      };
      this.destroy = vi.fn();
      providers.push(this);
      return this;
    }),
  };
});

// Stub Y.Map
const maps: any[] = [];
vi.mock('yjs', () => {
  return {
    Doc: vi.fn(function (this: any) {
      this._observers = [] as Function[];
      this.transact = (fn: Function) => fn();
      this.getMap = (name: string) => {
        const m: any = {
          name,
          _set: new Map<string, any>(),
          _observers: [] as Function[],
          set(k: string, v: any) { this._set.set(k, v); this._observers.forEach((o: Function) => o([])); },
          get(k: string) { return this._set.get(k); },
          toJSON() { return Object.fromEntries(this._set); },
          observe(cb: Function) { this._observers.push(cb); },
          unobserve(cb: Function) { this._observers = this._observers.filter((o: Function) => o !== cb); },
        };
        maps.push(m);
        return m;
      };
      return this;
    }),
  };
});

describe('useFormCollab', () => {
  beforeEach(() => {
    providers.length = 0;
    maps.length = 0;
  });

  it('opens a provider with the right URL and room', async () => {
    const { useFormCollab } = await import('../useFormCollab');
    renderHook(() => useFormCollab('s-abc'));
    expect(providers).toHaveLength(1);
    expect(providers[0].url).toMatch(/\/api\/v1\/sessions\/s-abc\/form-collab$/);
    expect(providers[0].room).toBe('s-abc');
  });

  it('exposes fields when the Y.Map changes', async () => {
    const { useFormCollab } = await import('../useFormCollab');
    const { result } = renderHook(() => useFormCollab('s-abc'));
    // Simulate a peer setting a field via Y.Map.
    const m = maps[0];
    act(() => { m.set('chief_complaint', 'headache'); });
    expect(result.current.fields).toEqual({ chief_complaint: 'headache' });
  });

  it('does not connect when sessionId is null', async () => {
    const { useFormCollab } = await import('../useFormCollab');
    renderHook(() => useFormCollab(null));
    expect(providers).toHaveLength(0);
  });

  it('disconnects on unmount', async () => {
    const { useFormCollab } = await import('../useFormCollab');
    const { unmount } = renderHook(() => useFormCollab('s-abc'));
    expect(providers).toHaveLength(1);
    unmount();
    expect(providers[0].destroy).toHaveBeenCalled();
  });

  it('switches providers when sessionId changes', async () => {
    const { useFormCollab } = await import('../useFormCollab');
    const { rerender } = renderHook(({ sid }) => useFormCollab(sid), {
      initialProps: { sid: 's-1' },
    });
    rerender({ sid: 's-2' });
    expect(providers).toHaveLength(2);
    expect(providers[0].destroy).toHaveBeenCalled();
    expect(providers[1].room).toBe('s-2');
  });
});