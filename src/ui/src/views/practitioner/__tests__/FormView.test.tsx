import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { FormView } from '../FormView';

describe('FormView', () => {
  it('renders all fields as rows', () => {
    render(<FormView form={{
      id: 'form', surface: 'workspace', type: 'form.outpatient_exam',
      props: {
        fields: {
          chief_complaint: 'headache',
          symptoms: ['nausea'],
          diagnosis: null,
        },
      },
      version: 1,
    }} />);
    expect(screen.getByText(/Chief Complaint/i)).toBeTruthy();
    expect(screen.getByText(/headache/)).toBeTruthy();
    expect(screen.getByText(/nausea/)).toBeTruthy();
    expect(screen.getByText(/Diagnosis/i)).toBeTruthy();
  });

  it('returns null if no form component', () => {
    const { container } = render(<FormView form={undefined} />);
    expect(container.firstChild).toBeNull();
  });
});
