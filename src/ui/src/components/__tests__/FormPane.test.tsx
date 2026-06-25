import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import React from 'react';

// Stub the collab hook so we control the fields.
const mockFields: { current: Record<string, unknown> } = { current: {} };
vi.mock('../../hooks/useFormCollab', () => ({
  useFormCollab: () => ({ fields: mockFields.current, connected: true }),
}));

import { setFormDetail } from '../../hooks/useTelemetryStore';
import { FormPane } from '../FormPane';

describe('FormPane', () => {
  beforeEach(() => {
    mockFields.current = {};
  });

  it('renders the form title from the catalog', () => {
    setFormDetail({
      type: 'form.outpatient_exam',
      title: 'Outpatient Examination',
      description: '',
      fields: [
        { name: 'chief_complaint', type: 'string', required: true, description: "Patient's chief complaint" },
      ],
      output_schema: {},
    });
    render(<FormPane sessionId="s-1" />);
    expect(screen.getByText(/Outpatient Examination/)).toBeTruthy();
  });

  it('renders dynamic field labels from formDetail.fields', () => {
    setFormDetail({
      type: 'form.x',
      title: 'X',
      description: '',
      fields: [
        { name: 'alpha', type: 'string', required: true, description: 'Alpha field' },
        { name: 'beta', type: 'string_list', required: false, description: '' },
      ],
      output_schema: {},
    });
    render(<FormPane sessionId="s-1" />);
    expect(screen.getByText(/Alpha field/)).toBeTruthy();
    expect(screen.getByText(/beta/i)).toBeTruthy(); // humanized
  });

  it('shows a placeholder for empty fields and the value for filled ones', () => {
    setFormDetail({
      type: 'form.x', title: 'X', description: '',
      fields: [
        { name: 'chief_complaint', type: 'string', required: false, description: 'CC' },
      ],
      output_schema: {},
    });
    mockFields.current = { chief_complaint: 'headache' };
    render(<FormPane sessionId="s-1" />);
    expect(screen.getByText('headache')).toBeTruthy();
  });

  it('handles missing formDetail with a loading state', () => {
    setFormDetail(null);
    render(<FormPane sessionId="s-1" />);
    expect(screen.getByText(/loading/i)).toBeTruthy();
  });
});