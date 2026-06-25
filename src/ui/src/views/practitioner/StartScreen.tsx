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

function humanizeFormType(formType: string): string {
  return formType
    .replace(/^form\./, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function shortDate(iso?: string | null): string {
  if (!iso) return '—';
  // Render as e.g. "06-25 09:11" without timezone drama.
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mi = String(d.getMinutes()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${mi}`;
}

function statusBadgeClass(status: string): string {
  if (status === 'listening') return 'status listening';
  if (status === 'complete') return 'status complete';
  if (status === 'stopped') return 'status stopped';
  return 'status idle';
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
    <div className="emr-start">
      <header className="emr-header">
        <div className="emr-brand">
          <span className="emr-mark">
            <span className="dim">St. Mary General</span>
            Clinical Scribe
          </span>
        </div>

        <div className="emr-crumbs" aria-label="Encounter context">
          <span>Encounters</span>
          <span className="sep">›</span>
          <span className="current">Scribe</span>
        </div>

        <div className="emr-header-right" />
      </header>

      <div className="emr-start-body">
        <div className="emr-start-card">
          <div className="emr-start-card-head">
            <div className="emr-start-card-title">New encounter</div>
            <div className="emr-start-card-sub">Outpatient · Documentation assistant</div>
          </div>

          <div className="emr-start-card-body">
            <p>
              Open a new encounter to begin a live, AI-assisted documentation session.
              The scribe listens to the conversation, fills out the chart in real time,
              and resumes from any device if the session is interrupted.
            </p>

            <div className="emr-start-cta">
              <button
                type="button"
                className="emr-btn primary"
                onClick={onStartNew}
                data-testid="start-new-session"
              >
                Start new session
              </button>
            </div>
          </div>

          <details className="emr-disclose">
            <summary>
              <span className="chev" aria-hidden="true">▶</span>
              API server
            </summary>
            <div className="api-row">
              <label htmlFor="api-base-url" style={{ position: 'absolute', left: -9999, top: -9999 }}>
                API base URL
              </label>
              <input
                id="api-base-url"
                type="text"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder="(default — same origin via Vite proxy)"
                spellCheck={false}
                autoComplete="off"
              />
              <button
                type="button"
                className="emr-btn"
                disabled={!dirty}
                onClick={() => onBaseUrlChange(draft)}
              >
                Apply
              </button>
              {baseUrl && (
                <button
                  type="button"
                  className="emr-btn"
                  onClick={() => {
                    setDraft('');
                    onBaseUrlChange('');
                  }}
                  title="Clear override and use the Vite proxy default"
                >
                  Clear
                </button>
              )}
            </div>
            <div className="api-hint">
              Persisted in <code>localStorage</code> under <code>{BASE_URL_STORAGE_KEY}</code>.
              Leave blank to use <code>VITE_API_BASE_URL</code> (or the Vite proxy default).
            </div>
          </details>
        </div>

        {sessions.length > 0 && (
          <section className="emr-recent" aria-label="Recent encounters">
            <div className="emr-recent-head">
              <span>Recent encounters</span>
              <span className="count">{sessions.length} session{sessions.length === 1 ? '' : 's'}</span>
            </div>
            <ul className="emr-recent-list">
              {sessions.map((s) => (
                <li key={s.session_id}>
                  <button
                    type="button"
                    className="emr-recent-row"
                    onClick={() => onResume(s.session_id)}
                  >
                    <span className="meta">
                      <span className="id">{s.session_id}</span>
                      <span className="form-name">{humanizeFormType(s.form_type)}</span>
                    </span>
                    <span className="ts">{shortDate(s.last_event_at ?? s.created_at)}</span>
                    <span className={statusBadgeClass(s.status)}>{s.status}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </div>
  );
}