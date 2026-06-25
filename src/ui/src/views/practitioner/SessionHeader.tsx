import { MOCK_PATIENT } from '../../lib/patient';

interface Props {
  sessionId: string;
  formType: string;
  status: 'idle' | 'listening' | 'stopped' | 'complete';
  onStop: () => void;
  onNew: () => void;
}

function statusClass(status: Props['status']): string {
  if (status === 'listening') return 'emr-status-pill listening';
  if (status === 'complete') return 'emr-status-pill complete';
  if (status === 'stopped') return 'emr-status-pill stopped';
  return 'emr-status-pill idle';
}

function statusLabel(status: Props['status']): string {
  if (status === 'listening') return 'Listening';
  if (status === 'complete') return 'Complete';
  if (status === 'stopped') return 'Stopped';
  return status;
}

/** Human-readable form type: "form.outpatient_exam" → "Outpatient Exam" */
function humanizeFormType(formType: string): string {
  return formType
    .replace(/^form\./, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function SessionHeader({ sessionId, formType, status, onStop, onNew }: Props) {
  return (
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
        <span>Scribe</span>
        <span className="sep">›</span>
        <span className="current">{humanizeFormType(formType)}</span>
        <span className="sep">·</span>
        <span>Session&nbsp;<code style={{ fontFamily: 'var(--font-mono)' }}>{sessionId}</code></span>
      </div>

      <div className="emr-patient-chip" aria-label="Patient">
        <span className="emr-patient-avatar">{MOCK_PATIENT.name.split(' ').map((p) => p[0]).join('')}</span>
        <span className="emr-patient-meta">
          <span className="name">{MOCK_PATIENT.name} · {MOCK_PATIENT.sex}{MOCK_PATIENT.age}</span>
          <span className="sub">MRN {MOCK_PATIENT.mrn}</span>
        </span>
      </div>

      <div className="emr-header-right">
        <span className={statusClass(status)} role="status" aria-live="polite">
          <span className="emr-pulse-dot" aria-hidden="true" />
          {statusLabel(status)}
        </span>
        <div className="emr-actions">
          <button
            type="button"
            className="emr-btn danger"
            onClick={onStop}
            disabled={status !== 'listening'}
          >
            Stop
          </button>
          <button type="button" className="emr-btn" onClick={onNew}>
            Save &amp; New
          </button>
        </div>
      </div>
    </header>
  );
}