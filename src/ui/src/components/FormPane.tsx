// Form pane — auto-filling clinical form, fields light up when set.

import { useEffect, useRef, useState } from 'react';
import { useStore } from '../hooks/useTelemetryStore';
import { FORM_FIELDS } from '../types';

export function FormPane() {
  const form = useStore((s) => s.form);
  const prevRef = useRef<Record<string, string>>({});
  const [, force] = useState(0);

  // After a field is set, retrigger animation by removing/adding the class.
  useEffect(() => {
    const id = setTimeout(() => force((x) => x + 1), 1300);
    return () => clearTimeout(id);
  }, [form]);

  return (
    <div className="stage-pane active" data-pane="form">
      <div className="form-pane">
        <h2>Outpatient Examination</h2>
        <div className="form-sub">auto-filling · extractor output</div>
        <div className="form-grid" id="formGrid">
          {FORM_FIELDS.map((f) => {
            const value = form[f.key];
            const prev = prevRef.current[f.key] || '';
            const isEmpty = value == null || value === '';
            const isJustSet = value != null && value !== '' && value !== prev;
            if (isJustSet) prevRef.current[f.key] = value;
            return (
              <div key={f.key} className={`form-field ${f.full ? 'full' : ''}`}>
                <label>{f.label}</label>
                <div
                  className={`value ${isEmpty ? 'empty' : ''} ${isJustSet ? 'just-set' : ''}`}
                  data-field={f.key}
                >
                  {isEmpty ? '—' : String(value)}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
