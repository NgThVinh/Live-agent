import { useFormCollab } from '../hooks/useFormCollab';
import { useStore } from '../hooks/useTelemetryStore';
import type { FormFieldSummary } from '../types/forms';

function humanize(name: string): string {
  return name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Fields conventionally rendered as a multi-line textarea (long narrative
 * content). Keep this list narrow — adding field names here changes UI
 * affordance without any backend validation. */
const LONG_FIELDS = new Set([
  'hpi', 'ros', 'assessment', 'plan', 'history', 'exam', 'notes',
  'physical_exam', 'review_of_systems',
]);

function isLongField(f: FormFieldSummary): boolean {
  if (LONG_FIELDS.has(f.name)) return true;
  const desc = (f.description ?? '').toLowerCase();
  return desc.includes('paragraph') || desc.includes('long form') || desc.includes('narrative');
}

function joinList(v: unknown): string {
  return Array.isArray(v) ? v.join(', ') : v == null ? '' : String(v);
}

function splitList(s: string): string[] {
  return s.split(',').map((x) => x.trim()).filter((x) => x.length > 0);
}

interface Props { sessionId: string | null }

export function FormPane({ sessionId }: Props) {
  const detail = useStore((s) => s.formDetail);
  const { fields, connected, setField } = useFormCollab(sessionId);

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
            const raw = fields[f.name];
            const value = raw as unknown;
            const label = f.description && f.description.trim().length > 0
              ? f.description : humanize(f.name);
            const long = isLongField(f);
            const placeholder = connected
              ? '—'
              : 'Y.Doc offline — edits will buffer locally';
            return (
              <div key={f.name} className={`form-field${long ? ' full' : ''}`}>
                <label>
                  {label}
                  {f.required ? ' *' : ''}
                  <span className="field-type">{f.type}</span>
                </label>
                <FieldControl
                  field={f}
                  value={value}
                  placeholder={placeholder}
                  long={long}
                  onChange={(next) => setField(f.name, next)}
                />
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

interface ControlProps {
  field: FormFieldSummary;
  value: unknown;
  placeholder: string;
  long: boolean;
  onChange: (next: unknown) => void;
}

function FieldControl({ field, value, placeholder, long, onChange }: ControlProps) {
  // Enum → <select> with the allowed values + a "—" placeholder.
  if (field.enum && field.enum.length > 0) {
    const stringified = value == null ? '' : String(value);
    return (
      <select
        className="value"
        data-field={field.name}
        value={stringified}
        onChange={(e) => onChange(e.target.value || null)}
      >
        <option value="">—</option>
        {field.enum.map((opt) => (
          <option key={opt} value={opt}>{opt}</option>
        ))}
      </select>
    );
  }

  switch (field.type) {
    case 'boolean': {
      const v = value === true;
      return (
        <select
          className="value"
          data-field={field.name}
          value={v ? 'true' : ''}
          onChange={(e) => onChange(e.target.value === 'true')}
        >
          <option value="">—</option>
          <option value="true">yes</option>
          <option value="false">no</option>
        </select>
      );
    }
    case 'integer':
    case 'number': {
      const v = typeof value === 'number' ? value : (value == null || value === '' ? '' : Number(value));
      const s = Number.isFinite(v) ? String(v) : '';
      return (
        <input
          type="number"
          step={field.type === 'integer' ? '1' : 'any'}
          className="value"
          data-field={field.name}
          value={s}
          placeholder={placeholder}
          onChange={(e) => {
            const raw = e.target.value;
            if (raw === '') { onChange(null); return; }
            const n = Number(raw);
            onChange(Number.isFinite(n) ? n : raw);
          }}
        />
      );
    }
    case 'string_list': {
      const s = joinList(value);
      return (
        <input
          type="text"
          className="value"
          data-field={field.name}
          value={s}
          placeholder={long ? placeholder : `${placeholder} · comma-separated`}
          onChange={(e) => onChange(splitList(e.target.value))}
        />
      );
    }
    case 'string':
    default: {
      const s = typeof value === 'string' ? value : value == null ? '' : String(value);
      if (long) {
        return (
          <textarea
            className="value"
            data-field={field.name}
            value={s}
            placeholder={placeholder}
            rows={4}
            onChange={(e) => onChange(e.target.value)}
          />
        );
      }
      return (
        <input
          type="text"
          className="value"
          data-field={field.name}
          value={s}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)}
        />
      );
    }
  }
}