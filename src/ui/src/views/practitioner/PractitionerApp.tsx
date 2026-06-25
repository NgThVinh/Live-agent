import { useCallback, useState } from 'react';
import { resolveBaseUrl, useAgentSession, BASE_URL_STORAGE_KEY } from './useAgentSession';
import { SessionHeader } from './SessionHeader';
import { StartScreen } from './StartScreen';
import { FormView } from './FormView';
import { CaptionsView } from './CaptionsView';
import { MOCK_PATIENT } from '../../lib/patient';

interface Props { baseUrl: string }

// Section labels mirror the FormView's FIELD_LABELS for the left rail.
const RAIL_SECTIONS: Array<{ key: string; label: string }> = [
  { key: 'chief_complaint',    label: 'Chief Complaint' },
  { key: 'medical_history',    label: 'HPI' },
  { key: 'symptoms',           label: 'Symptoms' },
  { key: 'clinical_findings',  label: 'Findings' },
  { key: 'diagnosis',          label: 'Dx' },
  { key: 'lab_orders',         label: 'Labs' },
  { key: 'prescriptions',      label: 'Rx' },
];

function EncounterRail({ filledKeys }: { filledKeys: Set<string> }) {
  return (
    <nav className="emr-rail" aria-label="Encounter sections">
      <div className="emr-rail-section">
        <div className="emr-rail-label">Encounter</div>
        <div className="emr-rail-list">
          {RAIL_SECTIONS.map((s) => {
            const filled = filledKeys.has(s.key);
            return (
              <a
                key={s.key}
                href={`#field-${s.key}`}
                className={`emr-rail-item ${filled ? 'filled' : 'collapsed'}`}
                onClick={(e) => {
                  e.preventDefault();
                  const el = document.querySelector(`details.emr-section > summary`);
                  // Best-effort: open the matching <details> by walking the chart.
                  const details = Array.from(
                    document.querySelectorAll('details.emr-section'),
                  );
                  const target = details.find((d) => {
                    const sum = d.querySelector('summary .emr-section-title');
                    return sum?.textContent?.toLowerCase().includes(s.label.toLowerCase());
                  });
                  if (target) (target as HTMLDetailsElement).open = true;
                }}
              >
                <span className="marker" aria-hidden="true" />
                <span>{s.label}</span>
              </a>
            );
          })}
        </div>
      </div>

      <div className="emr-rail-section">
        <div className="emr-rail-label">Patient</div>
        <div className="emr-rail-patient">
          <div className="row"><span className="k">Name</span><span className="v">{MOCK_PATIENT.name}</span></div>
          <div className="row"><span className="k">MRN</span><span className="v">{MOCK_PATIENT.mrn}</span></div>
          <div className="row"><span className="k">DOB</span><span className="v">{MOCK_PATIENT.dob}</span></div>
          <div className="row"><span className="k">Allergy</span><span className="v">{MOCK_PATIENT.allergies.join(', ')}</span></div>
        </div>
      </div>
    </nav>
  );
}

export function PractitionerApp({ baseUrl: propBaseUrl }: Props) {
  // Resolve the active URL: localStorage override > prop > '' (same-origin).
  // Owner is PractitionerApp so StartScreen can edit it and the resolved
  // value flows into the listening view too.
  const [baseUrl, setBaseUrlState] = useState<string>(() => resolveBaseUrl(propBaseUrl));

  const setBaseUrl = useCallback((next: string) => {
    const trimmed = next.trim();
    if (trimmed === '') {
      window.localStorage.removeItem(BASE_URL_STORAGE_KEY);
    } else {
      window.localStorage.setItem(BASE_URL_STORAGE_KEY, trimmed);
    }
    setBaseUrlState(resolveBaseUrl(propBaseUrl));
  }, [propBaseUrl]);

  const s = useAgentSession(baseUrl);

  if (s.phase === 'idle' || !s.sessionId) {
    return (
      <StartScreen
        sessions={s.sessions}
        baseUrl={baseUrl}
        onBaseUrlChange={setBaseUrl}
        onStartNew={s.startNew}
        onResume={s.resume}
      />
    );
  }

  const form = s.state.getForm();
  const fields = (form?.props.fields ?? {}) as Record<string, string | string[] | null | undefined>;
  const filledKeys = new Set(
    Object.entries(fields)
      .filter(([, v]) => v != null && v !== '' && !(Array.isArray(v) && v.length === 0))
      .map(([k]) => k),
  );

  return (
    <div className="emr-app">
      <SessionHeader
        sessionId={s.sessionId}
        formType={s.formType}
        status={s.phase}
        onStop={s.stop}
        onNew={s.exit}
      />
      <EncounterRail filledKeys={filledKeys} />
      <main className="emr-main">
        <FormView form={form} />
      </main>
      <CaptionsView segments={s.segments} active={s.phase === 'listening'} />
    </div>
  );
}