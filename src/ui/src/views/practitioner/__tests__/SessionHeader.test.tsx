import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { SessionHeader } from '../SessionHeader';

describe('SessionHeader', () => {
  it('shows session id and form type', () => {
    render(<SessionHeader sessionId="s-1" formType="form.outpatient_exam" status="listening" onStop={() => {}} onNew={() => {}} />);
    expect(screen.getByText(/s-1/)).toBeTruthy();
    expect(screen.getByText(/outpatient/i)).toBeTruthy();
  });

  it('Stop button calls onStop', () => {
    const onStop = vi.fn();
    render(<SessionHeader sessionId="s-1" formType="form.outpatient_exam" status="listening" onStop={onStop} onNew={() => {}} />);
    fireEvent.click(screen.getByText(/Stop/i));
    expect(onStop).toHaveBeenCalled();
  });
});