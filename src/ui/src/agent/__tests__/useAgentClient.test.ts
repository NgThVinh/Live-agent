import { describe, it, expect, vi } from 'vitest';
import { renderHook, act } from '@testing-library/react';

vi.mock('../AGUIClient', () => {
  return {
    AGUIClient: class {
      state = { components: [], getForm: () => undefined, getInsights: () => [] };
      on(cb: any) { return () => {}; }
      async connect() {}
      disconnect() {}
    },
  };
});

describe('useAgentClient', () => {
  it('returns initial empty state', async () => {
    const { useAgentClient } = await import('../useAgentClient');
    const { result } = renderHook(() => useAgentClient('s1', 'http://x'));
    expect(result.current.state.components).toEqual([]);
  });
});