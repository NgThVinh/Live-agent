import { useFormCollab } from '../hooks/useFormCollab';
import { useStore } from '../hooks/useTelemetryStore';

function humanize(name: string): string {
  return name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

function renderValue(v: unknown): string {
  if (v == null) return '—';
  if (Array.isArray(v)) return v.length === 0 ? '—' : v.join(', ');
  if (typeof v === 'string') return v === '' ? '—' : v;
  return String(v);
}

interface Props { sessionId: string | null }

export function FormPane({ sessionId }: Props) {
  const detail = useStore((s) => s.formDetail);
  const { fields, connected } = useFormCollab(sessionId);

  if (!detail) {
    return (
      <div className="stage-pane active" data-pane="form">
        <div className="form-pane">
          <h2>Form</h2>
          <div className="form-sub">loading form definition…</div>
        </div>
      </div>
    );
  }

  return (
    <div className="stage-pane active" data-pane="form">
      <div className="form-pane">
        <h2>{detail.title}</h2>
        <div className="form-sub">
          {detail.type} · {connected ? 'Y.Doc connected' : 'Y.Doc offline'}
          {' · '}
          {detail.fields.length} fields
        </div>
        <div className="form-grid" id="formGrid">
          {detail.fields.map((f) => {
            const value = fields[f.name];
            const isEmpty = value == null || value === '' ||
              (Array.isArray(value) && value.length === 0);
            const label = f.description && f.description.trim().length > 0
              ? f.description : humanize(f.name);
            return (
              <div key={f.name} className={`form-field`}>
                <label>{label}{f.required ? ' *' : ''}</label>
                <div
                  className={`value ${isEmpty ? 'empty' : ''}`}
                  data-field={f.name}
                >
                  {renderValue(value)}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}