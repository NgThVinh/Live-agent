import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { StartScreen } from '../StartScreen';

describe('StartScreen', () => {
  it('Start new session button calls onStartNew', () => {
    const onStartNew = vi.fn();
    render(
      <StartScreen
        sessions={[]}
        baseUrl=""
        onBaseUrlChange={() => {}}
        onStartNew={onStartNew}
        onResume={() => {}}
      />,
    );
    fireEvent.click(screen.getByText(/Start new session/i));
    expect(onStartNew).toHaveBeenCalled();
  });

  it('Apply button is disabled until the input changes', () => {
    render(
      <StartScreen
        sessions={[]}
        baseUrl="http://localhost:8000"
        onBaseUrlChange={() => {}}
        onStartNew={() => {}}
        onResume={() => {}}
      />,
    );
    const apply = screen.getByRole('button', { name: /apply/i }) as HTMLButtonElement;
    expect(apply.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText(/api base url/i), {
      target: { value: 'http://10.0.0.5:8000' },
    });
    expect(apply.disabled).toBe(false);
  });

  it('Apply flushes the typed URL to onBaseUrlChange', () => {
    const onBaseUrlChange = vi.fn();
    render(
      <StartScreen
        sessions={[]}
        baseUrl=""
        onBaseUrlChange={onBaseUrlChange}
        onStartNew={() => {}}
        onResume={() => {}}
      />,
    );
    fireEvent.change(screen.getByLabelText(/api base url/i), {
      target: { value: 'http://10.0.0.5:8000' },
    });
    fireEvent.click(screen.getByRole('button', { name: /apply/i }));
    expect(onBaseUrlChange).toHaveBeenCalledWith('http://10.0.0.5:8000');
  });
});
