import type { UIComponent } from '../../agent/types';

const FIELD_LABELS: Record<string, string> = {
  chief_complaint: 'Chief Complaint',
  medical_history: 'History of Present Illness',
  symptoms: 'Symptoms',
  clinical_findings: 'Clinical Findings',
  diagnosis: 'Diagnosis',
  lab_orders: 'Lab Orders',
  prescriptions: 'Prescriptions',
};

// Field metadata used by the rail. Only `chief_complaint` and `hpi` open
// by default — the rest are collapsed to keep the chart scannable.
const FIELD_ORDER: Array<{ key: string; open: boolean }> = [
  { key: 'chief_complaint', open: true },
  { key: 'medical_history', open: true },
  { key: 'symptoms', open: false },
  { key: 'clinical_findings', open: false },
  { key: 'diagnosis', open: false },
  { key: 'lab_orders', open: false },
  { key: 'prescriptions', open: false },
];

interface Props { form: UIComponent | undefined }

export function FormView({ form }: Props) {
  if (!form) return null;
  const fields = (form.props.fields ?? {}) as Record<string, string | string[] | null | undefined>;

  return (
    <section className="emr-chart" aria-label="Outpatient examination chart">
      <header className="emr-chart-head">
        <div className="emr-chart-title">{form.title ?? 'Outpatient Examination'}</div>
        <div className="emr-chart-sub">Encounter · AI-assisted documentation</div>
      </header>

      <div className="emr-chart-body">
        {FIELD_ORDER.map(({ key, open }) => {
          const v = fields[key];
          const filled = v != null && v !== '' && !(Array.isArray(v) && v.length === 0);
          return (
            <details key={key} className="emr-section" open={open}>
              <summary>
                <span className="emr-section-chevron" aria-hidden="true">▶</span>
                <span className="emr-section-title">{FIELD_LABELS[key]}</span>
                <span className={`emr-section-flag ${filled ? 'filled' : 'empty'}`}>
                  {filled ? '✓ AI-filled' : 'pending'}
                </span>
              </summary>
              <div className="emr-section-body">
                {Array.isArray(v) ? (
                  v.length === 0 ? (
                    <div className="emr-section-value empty">—</div>
                  ) : (
                    <div className="emr-section-value">
                      <ul>
                        {v.map((item, i) => <li key={i}>{item}</li>)}
                      </ul>
                    </div>
                  )
                ) : (
                  <div className={`emr-section-value ${filled ? '' : 'empty'}`}>
                    {filled ? v : '—'}
                  </div>
                )}
              </div>
            </details>
          );
        })}
      </div>
    </section>
  );
}