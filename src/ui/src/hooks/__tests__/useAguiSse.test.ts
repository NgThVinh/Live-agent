import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';

function streamFromFrames(frames: Array<{ event: string; data: string }>): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  const text = frames.map((f) =>
    `event: ${f.event}\ndata: ${f.data}\n\n`,
  ).join('');
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(text));
      controller.close();
    },
  });
}

describe('useAguiSse', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('POSTs to /agent and consumes SSE frames', async () => {
    const frames = [
      { event: 'RUN_STARTED', data: JSON.stringify({ type: 'RUN_STARTED', run_id: 'r1' }) },
      { event: 'STATE_SNAPSHOT', data: JSON.stringify({ type: 'STATE_SNAPSHOT', snapshot: { ui: { components: [] } } }) },
      { event: 'form_conflict', data: JSON.stringify({
        type: 'form_conflict', field: 'chief_complaint',
        value_user: 'chest pain', value_agent: 'headache',
        ts_user: 1.0, ts_agent: 1.5,
      }) },
      { event: 'RUN_FINISHED', data: JSON.stringify({ type: 'RUN_FINISHED', run_id: 'r1' }) },
    ];
    global.fetch = vi.fn(async (_url: string, init?: RequestInit) => {
      return new Response(streamFromFrames(frames), { status: 200 });
    }) as any;

    const { useAguiSse } = await import('../useAguiSse');
    const { getState } = await import('../useTelemetryStore');
    renderHook(() => useAguiSse('s-abc'));

    await waitFor(() => {
      expect(getState().formConflicts).toHaveLength(1);
    });
    const c = getState().formConflicts[0];
    expect(c.field).toBe('chief_complaint');
    expect(c.value_user).toBe('chest pain');
  });

  it('does nothing when sessionId is null', async () => {
    const spy = vi.fn();
    global.fetch = spy as any;
    const { useAguiSse } = await import('../useAguiSse');
    renderHook(() => useAguiSse(null));
    // Allow microtasks to flush.
    await new Promise((r) => setTimeout(r, 0));
    expect(spy).not.toHaveBeenCalled();
  });
});