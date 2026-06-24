import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { StartScreen } from '../StartScreen';

describe('StartScreen', () => {
  it('Start new session button calls onStartNew', () => {
    const onStartNew = vi.fn();
    render(<StartScreen sessions={[]} onStartNew={onStartNew} onResume={() => {}} />);
    fireEvent.click(screen.getByText(/Start new session/i));
    expect(onStartNew).toHaveBeenCalled();
  });
});