import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import React from 'react';

// Stub the collab hook so we control the fields + can spy on setField.
const mockFields: { current: Record<string, unknown> } = { current: {} };
const mockSetField = vi.fn();
vi.mock('../../hooks/useFormCollab', () => ({
  useFormCollab: () => ({
    fields: mockFields.current,
    connected: true,
    setField: mockSetField,
  }),
}));

import { setFormDetail } from '../../hooks/useTelemetryStore';
import { FormPane } from '../FormPane';

describe('FormPane', () => {
  beforeEach(() => {
    mockFields.current = {};
    mockSetField.mockClear();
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

  it('renders an editable input prefilled with the existing value', () => {
    setFormDetail({
      type: 'form.x', title: 'X', description: '',
      fields: [
        { name: 'chief_complaint', type: 'string', required: false, description: 'CC' },
      ],
      output_schema: {},
    });
    mockFields.current = { chief_complaint: 'headache' };
    render(<FormPane sessionId="s-1" />);
    const input = screen.getByDisplayValue('headache') as HTMLInputElement;
    expect(input).toBeTruthy();
    expect(input.tagName).toBe('INPUT');
  });

  it('calls setField on input change', () => {
    setFormDetail({
      type: 'form.x', title: 'X', description: '',
      fields: [
        { name: 'chief_complaint', type: 'string', required: true, description: 'CC' },
      ],
      output_schema: {},
    });
    render(<FormPane sessionId="s-1" />);
    const input = screen.getByPlaceholderText('—') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'migraine' } });
    expect(mockSetField).toHaveBeenCalledWith('chief_complaint', 'migraine');
  });

  it('renders a textarea for long-form fields (HPI, plan, etc.)', () => {
    setFormDetail({
      type: 'form.outpatient_exam', title: 'X', description: '',
      fields: [
        { name: 'hpi', type: 'string', required: false, description: '' },
      ],
      output_schema: {},
    });
    render(<FormPane sessionId="s-1" />);
    const ta = screen.getByPlaceholderText('—') as HTMLTextAreaElement;
    expect(ta.tagName).toBe('TEXTAREA');
  });

  it('renders a select for boolean fields', () => {
    setFormDetail({
      type: 'form.x', title: 'X', description: '',
      fields: [
        { name: 'smoker', type: 'boolean', required: false, description: '' },
      ],
      output_schema: {},
    });
    render(<FormPane sessionId="s-1" />);
    const sel = document.querySelector('select[data-field="smoker"]') as HTMLSelectElement;
    expect(sel.tagName).toBe('SELECT');
    fireEvent.change(sel, { target: { value: 'true' } });
    expect(mockSetField).toHaveBeenCalledWith('smoker', true);
  });

  it('renders a number input for integer/number fields', () => {
    setFormDetail({
      type: 'form.x', title: 'X', description: '',
      fields: [
        { name: 'bp_systolic', type: 'integer', required: false, description: '' },
      ],
      output_schema: {},
    });
    mockFields.current = { bp_systolic: 120 };
    render(<FormPane sessionId="s-1" />);
    const input = screen.getByDisplayValue('120') as HTMLInputElement;
    expect(input.type).toBe('number');
  });

  it('handles missing formDetail with a loading state', () => {
    setFormDetail(null);
    render(<FormPane sessionId="s-1" />);
    expect(screen.getByText(/loading/i)).toBeTruthy();
  });
});