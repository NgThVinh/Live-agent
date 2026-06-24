import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';

describe('useAgentSession', () => {
  beforeEach(() => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ sessions: [] }),
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('starts in idle phase', async () => {
    const { useAgentSession } = await import('../useAgentSession');
    const { result } = renderHook(() => useAgentSession('http://x'));
    expect(result.current.phase).toBe('idle');
    expect(result.current.sessionId).toBeNull();
  });

  it('startNew mints a session and enters listening', async () => {
    (global.fetch as any).mockResolvedValueOnce({
      ok: true,
      json: async () => ({ session_id: 's-new', form_type: 'form.outpatient_exam', created_at: new Date().toISOString() }),
    });
    const { useAgentSession } = await import('../useAgentSession');
    const { result } = renderHook(() => useAgentSession('http://x'));
    await act(async () => {
      await result.current.startNew();
    });
    expect(result.current.sessionId).toBe('s-new');
    expect(result.current.phase).toBe('listening');
  });
});
