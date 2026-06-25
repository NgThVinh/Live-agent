import { describe, it, expect, vi } from 'vitest';
import { AppState } from '../AppState';
import { AGUIClient } from '../AGUIClient';
import type { UIComponent } from '../types';

describe('AppState', () => {
  it('starts empty', () => {
    const s = new AppState();
    expect(s.components).toEqual([]);
  });

  it('reconcile merges new components', () => {
    const s = new AppState();
    s.reconcile({
      ui: {
        components: [
          { id: 'form', surface: 'workspace', type: 'form.outpatient_exam', version: 1, props: { fields: { chief_complaint: 'headache' } } } as unknown as UIComponent,
        ],
      },
    });
    const form = s.getForm();
    expect((form?.props as { fields: Record<string, string> }).fields.chief_complaint).toBe('headache');
  });

  it('reconcile replaces by id when version is higher', () => {
    const s = new AppState();
    s.reconcile({ ui: { components: [{ id: 'form', surface: 'workspace', version: 1, type: 'form.outpatient_exam', props: { fields: {} } } as unknown as UIComponent] } });
    s.reconcile({ ui: { components: [{ id: 'form', surface: 'workspace', version: 2, type: 'form.outpatient_exam', props: { fields: { chief_complaint: 'x' } } } as unknown as UIComponent] } });
    expect(s.getForm()?.version).toBe(2);
    expect((s.getForm()?.props as { fields: Record<string, string> }).fields.chief_complaint).toBe('x');
  });

  it('reconcile skips stale version', () => {
    const s = new AppState();
    s.reconcile({ ui: { components: [{ id: 'form', surface: 'workspace', version: 5, type: 'form.outpatient_exam', props: { fields: { a: '1' } } } as unknown as UIComponent] } });
    s.reconcile({ ui: { components: [{ id: 'form', surface: 'workspace', version: 3, type: 'form.outpatient_exam', props: { fields: { a: '2' } } } as unknown as UIComponent] } });
    expect((s.getForm()?.props as { fields: Record<string, string> }).fields.a).toBe('1');
  });
});

describe('AGUIClient.handleEvent', () => {
  // Regression for the blank-page bug: AGUIClient used to deliver
  // a plain object to listeners (losing the AppState prototype), and
  // PractitionerApp crashed on `state.getForm()` because the method
  // was gone. The fix delivers a fresh AppState instance instead.
  it('delivers a fresh AppState instance to listeners (regression)', async () => {
    // Mock fetch to return a SSE stream with a single STATE_SNAPSHOT frame.
    const frame =
      'event: STATE_SNAPSHOT\n' +
      'data: {"type":"STATE_SNAPSHOT","snapshot":{"ui":{"components":[]},"turn":0,"last_event_offset":"2026-06-25/00/1"}}\n\n';
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(frame));
        controller.close();
      },
    });
    const fetchMock = vi.fn(async () =>
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new AGUIClient('s-test', 'http://localhost:8000');
    let received: unknown = null;
    client.on((_event, s) => {
      received = s;
    });

    await client.connect();
    // Give the SSE consumer microtask a chance to read the frame.
    await new Promise((r) => setTimeout(r, 0));

    expect(received).not.toBeNull();
    // The delivered value must be an AppState instance, not a plain
    // object — i.e. it must have getForm/getInsights on it.
    expect(received).toBeInstanceOf(AppState);
    const s = received as AppState;
    expect(typeof s.getForm).toBe('function');
    expect(typeof s.getInsights).toBe('function');
    expect(s.components).toEqual([]);

    vi.unstubAllGlobals();
  });
});
