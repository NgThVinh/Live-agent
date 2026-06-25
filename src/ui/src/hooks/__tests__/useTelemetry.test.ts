import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// The store is a module-scoped singleton — reset it via the public
// mutators between tests so each one starts from a clean baseline.
import { getState } from '../useTelemetryStore';
import {
  loadSession,
  mintSession,
  refreshSessionsList,
  connectWS,
  reconnectWS,
} from '../useTelemetry';

function makeSessionSummary(sid: string, status: string = 'live', last = '2026-06-25T10:00:00Z') {
  return {
    session_id: sid,
    form_type: 'form.outpatient_exam',
    status,
    created_at: '2026-06-25T09:55:00Z',
    last_event_at: last,
    event_count: 7,
  };
}

function streamFromLines(lines: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  const data = lines.join('\n') + '\n';
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(data));
      controller.close();
    },
  });
}

describe('loadSession / mintSession / refreshSessionsList', () => {
  beforeEach(() => {
    // Default fetch implementation: GET /sessions returns an empty list,
    // POST returns a fresh session. Tests override per-case.
    global.fetch = vi.fn(async (url: string, init?: RequestInit) => {
      const u = url as string;
      if (u.endsWith('/api/v1/sessions') && (!init || init.method === undefined || init.method === 'GET')) {
        return new Response(JSON.stringify({ sessions: [] }), {
          status: 200, headers: { 'Content-Type': 'application/json' },
        });
      }
      if (u.endsWith('/api/v1/sessions') && init?.method === 'POST') {
        return new Response(JSON.stringify({ session_id: 's-minted', form_type: 'form.outpatient_exam', created_at: '2026-06-25T10:00:00Z' }), {
          status: 201, headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response('{}', { status: 200 });
    }) as any;
    // connectWS requires a WebSocket global; stub it so the URL is just recorded.
    class FakeWS {
      static instances: FakeWS[] = [];
      url: string;
      constructor(url: string) { this.url = url; FakeWS.instances.push(this); }
      close() {}
    }
    (global as any).WebSocket = FakeWS;
    FakeWS.instances.length = 0;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('mintSession POSTs and returns the new session id', async () => {
    const sid = await mintSession();
    expect(sid).toBe('s-minted');
    expect(global.fetch).toHaveBeenCalledWith(
      '/api/v1/sessions',
      expect.objectContaining({ method: 'POST' }),
    );
  });

  it('mintSession sends a JSON body with Content-Type (regression: bare POST returned 422)', async () => {
    // Regression: `fetch(url, { method: 'POST' })` with no body and no
    // Content-Type header made FastAPI return 422 because
    // SessionMintRequest is a body-required model. The fix sends a
    // JSON body (now carrying the catalog defaults) plus the header.
    await mintSession();
    const call = (global.fetch as any).mock.calls.find(
      (c: any[]) => c[0] === '/api/v1/sessions' && (c[1]?.method ?? 'GET') === 'POST',
    );
    expect(call).toBeTruthy();
    expect(call[1].headers['Content-Type']).toBe('application/json');
    const body = JSON.parse(call[1].body);
    expect(body.form_type).toBe('form.outpatient_exam');
    expect(body.form_sha).toBe('');
  });

  it('refreshSessionsList stores the list from GET /sessions', async () => {
    (global.fetch as any).mockResolvedValueOnce(new Response(
      JSON.stringify({ sessions: [makeSessionSummary('s-a'), makeSessionSummary('s-b', 'closed')] }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    ));
    await refreshSessionsList();
    expect(getState().sessions.map((s) => s.session_id)).toEqual(['s-a', 's-b']);
    expect(getState().sessionsLoading).toBe(false);
  });

  it('loadSession updates sessionId, clears data, replays history into the store', async () => {
    // Pre-populate so we can assert "cleared" later.
    const { pushTranscript, updateForm } = await import('../useTelemetryStore');
    pushTranscript({ session_id: 'old', speaker: 'doctor', text: 'old transcript' } as any);
    updateForm({ chief_complaint: 'old value' });

    // History endpoint streams two JSONL lines: one transcript, one form_update.
    const lines = [
      JSON.stringify({
        kind: 'transcript',
        session_id: 's-target',
        ts: '2026-06-25T10:00:00Z',
        segment: { session_id: 's-target', speaker: 'doctor', text: 'hello patient' },
      }),
      JSON.stringify({
        kind: 'form_update',
        session_id: 's-target',
        ts: '2026-06-25T10:00:01Z',
        form_update: { session_id: 's-target', fields: { chief_complaint: 'headache' } },
      }),
    ];
    (global.fetch as any).mockImplementation(async (url: string, init?: RequestInit) => {
      const u = url as string;
      if (u.includes('/history')) {
        return new Response(streamFromLines(lines), { status: 200 });
      }
      if (u.endsWith('/memory')) {
        return new Response(JSON.stringify({ short_term: [{ id: 'mem-1', text: 'remembered' }], mid_term: [], long_term: [] }), { status: 200 });
      }
      if (u.endsWith('/api/v1/sessions')) {
        return new Response(JSON.stringify({ sessions: [makeSessionSummary('s-target')] }), { status: 200 });
      }
      return new Response('{}', { status: 200 });
    });

    await loadSession('s-target');

    // sessionId was set.
    expect(getState().sessionId).toBe('s-target');
    // Old data was cleared before replay.
    expect(getState().transcript).toHaveLength(1);
    expect(getState().transcript[0].text).toBe('hello patient');
    expect(getState().form.chief_complaint).toBe('headache');
    expect(getState().form['chief_complaint']).not.toBe('old value');
    // Memory landed.
    expect(getState().memory.short_term[0].text).toBe('remembered');
    // WS was reconnected to the new session id.
    const WS = (global as any).WebSocket;
    expect(WS.instances.at(-1)?.url).toContain('/api/v1/sessions/s-target/insights');
    // Sessions list refreshed.
    expect(getState().sessions.map((s) => s.session_id)).toEqual(['s-target']);
    // A trace event was logged.
    const msgs = getState().events.map((e) => e.msg);
    expect(msgs.some((m) => m.includes('loading session'))).toBe(true);
  });

  it('loadSession is a no-op when the new sid equals the current one', async () => {
    // Force a known starting sid.
    await loadSession('s-keep');
    const fetchCallsBefore = (global.fetch as any).mock.calls.length;
    const WS = (global as any).WebSocket;
    const wsCountBefore = WS.instances.length;
    await loadSession('s-keep');
    // The store's sessionId didn't change → no extra fetch should fire
    // (refreshSessionsList is awaited inside loadSession unconditionally;
    // the only fetch that should fire is the list refresh, not the
    // history/memory ones).
    const calledUrls = (global.fetch as any).mock.calls.slice(fetchCallsBefore).map((c: any[]) => c[0]);
    expect(calledUrls.some((u: string) => u.includes('/history'))).toBe(false);
    expect(calledUrls.some((u: string) => u.includes('/memory'))).toBe(false);
    // And we didn't reconnect the WS (no new FakeWS instance).
    expect(WS.instances.length).toBe(wsCountBefore);
  });

  it('reconnectWS and connectWS are callable exports', () => {
    // Just assert no-throw — these are the public surface used by
    // CommandBar and any future integration tests.
    expect(() => reconnectWS()).not.toThrow();
    expect(() => connectWS()).not.toThrow();
  });
});
