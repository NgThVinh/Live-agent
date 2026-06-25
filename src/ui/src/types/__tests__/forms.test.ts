import { describe, it, expect } from 'vitest';
import type { FormDetail, FormConflictEvent } from '../forms';

describe('types/forms', () => {
  it('FormDetail satisfies a typical catalog entry', () => {
    const d: FormDetail = {
      type: 'form.outpatient_exam',
      title: 'Outpatient Examination',
      description: 'Single-visit outpatient exam form.',
      fields: [
        { name: 'chief_complaint', type: 'string', required: true, description: '' },
        { name: 'symptoms', type: 'string_list', required: false, description: '' },
      ],
      output_schema: { type: 'object' },
    };
    expect(d.fields).toHaveLength(2);
  });

  it('FormConflictEvent carries both sides of a divergence', () => {
    const c: FormConflictEvent = {
      type: 'form_conflict',
      field: 'chief_complaint',
      value_user: 'chest pain',
      value_agent: 'headache',
      ts_user: 1.0,
      ts_agent: 1.5,
    };
    expect(c.field).toBe('chief_complaint');
  });
});
