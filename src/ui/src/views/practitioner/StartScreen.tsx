import { useEffect, useState } from 'react';
import { BASE_URL_STORAGE_KEY } from './useAgentSession';

interface SessionSummary {
  session_id: string;
  form_type: string;
  status: string;
  created_at: string;
  last_event_at?: string | null;
}

interface Props {
  sessions: SessionSummary[];
  baseUrl: string;
  onBaseUrlChange: (next: string) => void;
  onStartNew: () => void;
  onResume: (sessionId: string) => void;
}

export function StartScreen({ sessions, baseUrl, onBaseUrlChange, onStartNew, onResume }: Props) {
  // Local edit state — only flushed to baseUrl/localStorage on Apply,
  // so a half-typed URL doesn't break the running session.
  const [draft, setDraft] = useState<string>(baseUrl);

  useEffect(() => {
    setDraft(baseUrl);
  }, [baseUrl]);

  const dirty = draft !== baseUrl;

  return (
    <div style={{ padding: 32, maxWidth: 720, margin: '0 auto', textAlign: 'center' }}>
      <h1>Clinical Scribe</h1>
      <p>Create a new session to begin, or resume an existing one.</p>

      <div style={{ margin: '16px auto', maxWidth: 480, textAlign: 'left' }}>
        <label
          htmlFor="api-base-url"
          style={{ display: 'block', fontSize: 12, color: '#666', marginBottom: 4 }}
        >
          API base URL
        </label>
        <div style={{ display: 'flex', gap: 8 }}>
          <input
            id="api-base-url"
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="(default — same origin via Vite proxy)"
            style={{ flex: 1, padding: '8px 10px', fontSize: 14 }}
            spellCheck={false}
            autoComplete="off"
          />
          <button
            type="button"
            disabled={!dirty}
            onClick={() => onBaseUrlChange(draft)}
            style={{ padding: '8px 12px' }}
          >
            Apply
          </button>
          {baseUrl && (
            <button
              type="button"
              onClick={() => {
                setDraft('');
                onBaseUrlChange('');
              }}
              style={{ padding: '8px 12px' }}
              title="Clear override and use the Vite proxy default"
            >
              Clear
            </button>
          )}
        </div>
        <div style={{ fontSize: 11, color: '#999', marginTop: 4 }}>
          Persisted in <code>localStorage</code> under <code>{BASE_URL_STORAGE_KEY}</code>.
          Leave blank to use <code>VITE_API_BASE_URL</code> (or the Vite proxy default).
        </div>
      </div>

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
