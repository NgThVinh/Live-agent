import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';

describe('useFormCatalog', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('fetches /api/v1/forms and returns the list', async () => {
    global.fetch = vi.fn(async (url: string) => {
      if (url === '/api/v1/forms') {
        return new Response(JSON.stringify({
          forms: [
            { type: 'form.outpatient_exam', title: 'Outpatient Examination',
              description: 'x', field_count: 7 },
          ],
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response('{}', { status: 200 });
    }) as any;

    const { useFormCatalog } = await import('../useFormCatalog');
    const { result } = renderHook(() => useFormCatalog());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.forms).toHaveLength(1);
    expect(result.current.forms[0].type).toBe('form.outpatient_exam');
  });

  it('returns empty list + error on 500', async () => {
    global.fetch = vi.fn(async () => new Response('boom', { status: 500 })) as any;
    const { useFormCatalog } = await import('../useFormCatalog');
    const { result } = renderHook(() => useFormCatalog());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.forms).toEqual([]);
    expect(result.current.error).toMatch(/500/);
  });
});