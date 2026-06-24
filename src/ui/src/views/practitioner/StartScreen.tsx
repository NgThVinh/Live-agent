interface SessionSummary {
  session_id: string;
  form_type: string;
  status: string;
  created_at: string;
  last_event_at?: string | null;
}

interface Props {
  sessions: SessionSummary[];
  onStartNew: () => void;
  onResume: (sessionId: string) => void;
}

export function StartScreen({ sessions, onStartNew, onResume }: Props) {
  return (
    <div style={{ padding: 32, maxWidth: 720, margin: '0 auto', textAlign: 'center' }}>
      <h1>Clinical Scribe</h1>
      <p>Create a new session to begin, or resume an existing one.</p>
      <button onClick={onStartNew} style={{ fontSize: 18, padding: '12px 24px', margin: '16px 0' }}>
        Start new session
      </button>
      {sessions.length > 0 && (
        <>
          <h3>Resume</h3>
          <ul style={{ listStyle: 'none', padding: 0 }}>
            {sessions.map((s) => (
              <li key={s.session_id} style={{ margin: '8px 0' }}>
                <button onClick={() => onResume(s.session_id)}>
                  {s.session_id} — {s.form_type} ({s.status}) — {s.last_event_at ?? s.created_at}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}