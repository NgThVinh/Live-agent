import type { UIComponent } from '../../agent/types';

const FIELD_LABELS: Record<string, string> = {
  chief_complaint: 'Chief Complaint',
  medical_history: 'Medical History',
  symptoms: 'Symptoms',
  clinical_findings: 'Clinical Findings',
  diagnosis: 'Diagnosis',
  lab_orders: 'Lab Orders',
  prescriptions: 'Prescriptions',
};

interface Props { form: UIComponent | undefined }

export function FormView({ form }: Props) {
  if (!form) return null;
  const fields = (form.props.fields ?? {}) as Record<string, string | string[] | null | undefined>;
  return (
    <section style={{ padding: 24 }}>
      <h2>{form.title ?? 'Outpatient Examination'}</h2>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <tbody>
          {Object.keys(FIELD_LABELS).map((k) => {
            const v = fields[k];
            const filled = v != null && v !== '' && !(Array.isArray(v) && v.length === 0);
            return (
              <tr key={k} style={{ borderBottom: '1px solid #eee' }}>
                <td style={{ padding: 12, width: 200, fontWeight: 500 }}>{FIELD_LABELS[k]}</td>
                <td style={{ padding: 12 }}>
                  {Array.isArray(v) ? (
                    <ul style={{ margin: 0, paddingLeft: 16 }}>
                      {v.map((item, i) => <li key={i}>{item}</li>)}
                    </ul>
                  ) : (
                    <span>{v ?? <em style={{ color: '#999' }}>—</em>}</span>
                  )}
                </td>
                <td style={{ padding: 12, width: 120, textAlign: 'right' }}>
                  {filled ? <span style={{ color: '#0a0' }}>✓ AI-filled</span> : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
