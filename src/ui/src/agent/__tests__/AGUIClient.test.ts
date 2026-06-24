import { describe, it, expect } from 'vitest';
import { AppState } from '../AppState';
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
