import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';

// The store is module-scoped; reset its sessionId between tests so we
// always start from a known baseline.
import { setSessionId, setSessions, getState } from '../../hooks/useTelemetryStore';

// Stub the useTelemetry module so we can observe calls without spinning
// up a real fetch / WebSocket.
vi.mock('../../hooks/useTelemetry', () => ({
  loadSession: vi.fn(async (sid: string) => { setSessionId(sid); }),
  mintSession: vi.fn(async () => 's-minted'),
  refreshSessionsList: vi.fn(async () => {}),
  connectWS: vi.fn(),
  reconnectWS: vi.fn(),
}));

import { CommandBar } from '../CommandBar';
import { loadSession, mintSession, refreshSessionsList } from '../../hooks/useTelemetry';

describe('CommandBar · sessions dropdown', () => {
  beforeEach(() => {
    setSessionId('s-current');
    setSessions([]);
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders the session id input and sessions button on mount', () => {
    render(<CommandBar />);
    expect(screen.getByDisplayValue('s-current')).toBeTruthy();
    expect(screen.getByText(/Sessions · 0/)).toBeTruthy();
  });

  it('shows the dropdown with session rows when opened', () => {
    setSessions([
      {
        session_id: 's-aaa', form_type: 'form.outpatient_exam', status: 'live',
        created_at: '2026-06-25T09:00:00Z', last_event_at: '2026-06-25T10:00:00Z', event_count: 12,
        form_sha: '',
      },
      {
        session_id: 's-bbb', form_type: 'form.outpatient_exam', status: 'closed',
        created_at: '2026-06-25T08:00:00Z', last_event_at: '2026-06-25T08:30:00Z', event_count: 4,
        form_sha: '',
      },
    ]);
    render(<CommandBar />);
    fireEvent.click(screen.getByText(/Sessions · 2/));
    // The menu shows the "+ New session" CTA at the top.
    expect(screen.getByText(/\+ New session/)).toBeTruthy();
    // And both session ids.
    expect(screen.getByText('s-aaa')).toBeTruthy();
    expect(screen.getByText('s-bbb')).toBeTruthy();
    // Most recent first (last_event_at desc).
    const menuEl = document.getElementById('sessionsMenu')!;
    const rowSids = Array.from(menuEl.querySelectorAll('.sessions-row .sid')).map((e) => e.textContent);
    expect(rowSids).toEqual(['s-aaa', 's-bbb']);
  });

  it('clicking a session row calls loadSession with that id', () => {
    setSessions([
      {
        session_id: 's-aaa', form_type: 'form.outpatient_exam', status: 'live',
        created_at: '2026-06-25T09:00:00Z', last_event_at: '2026-06-25T10:00:00Z', event_count: 12,
        form_sha: '',
      },
    ]);
    render(<CommandBar />);
    fireEvent.click(screen.getByText(/Sessions · 1/));
    fireEvent.click(screen.getByTestId('session-row-s-aaa'));
    expect(loadSession).toHaveBeenCalledWith('s-aaa');
  });

  it('"+ New session" mints and loads the new id', async () => {
    render(<CommandBar />);
    fireEvent.click(screen.getByText(/Sessions · 0/));
    fireEvent.click(screen.getByTestId('mint-session'));
    // mintSession → loadSession(s-minted) → setSessionId('s-minted')
    expect(mintSession).toHaveBeenCalled();
    // Allow the awaited promise to flush.
    await new Promise((r) => setTimeout(r, 0));
    expect(loadSession).toHaveBeenCalledWith('s-minted');
    expect(getState().sessionId).toBe('s-minted');
  });

  it('committing the input with a new value calls loadSession', () => {
    render(<CommandBar />);
    const input = screen.getByDisplayValue('s-current') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 's-new' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(loadSession).toHaveBeenCalledWith('s-new');
  });

  it('committing the input with the SAME value does not call loadSession', () => {
    render(<CommandBar />);
    const input = screen.getByDisplayValue('s-current') as HTMLInputElement;
    // No change → no load.
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(loadSession).not.toHaveBeenCalled();
    // Force a change then revert.
    fireEvent.change(input, { target: { value: 's-tmp' } });
    fireEvent.change(input, { target: { value: 's-current' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(loadSession).not.toHaveBeenCalled();
  });

  it('opening the dropdown refreshes the sessions list', () => {
    render(<CommandBar />);
    expect(refreshSessionsList).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText(/Sessions · 0/));
    expect(refreshSessionsList).toHaveBeenCalledTimes(1);
  });

  it('marks the active session row distinctly', () => {
    setSessionId('s-current');
    setSessions([
      {
        session_id: 's-current', form_type: 'form.outpatient_exam', status: 'live',
        created_at: '2026-06-25T09:00:00Z', last_event_at: '2026-06-25T10:00:00Z', event_count: 12,
        form_sha: '',
      },
      {
        session_id: 's-other', form_type: 'form.outpatient_exam', status: 'closed',
        created_at: '2026-06-25T08:00:00Z', last_event_at: '2026-06-25T08:30:00Z', event_count: 4,
        form_sha: '',
      },
    ]);
    render(<CommandBar />);
    fireEvent.click(screen.getByText(/Sessions · 2/));
    const menu = document.getElementById('sessionsMenu')!;
    const activeRow = menu.querySelector('.sessions-row.active');
    expect(activeRow).toBeTruthy();
    expect(activeRow?.querySelector('.sid')?.textContent).toBe('s-current');
  });
});
