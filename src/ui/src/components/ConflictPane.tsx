import { useStore } from '../hooks/useTelemetryStore';
import { fmtTs } from '../utils/format';
import type { FormConflictEvent } from '../types/forms';

function formatValue(v: unknown): string {
  if (v == null) return '—';
  if (typeof v === 'string') return v === '' ? '—' : v;
  return JSON.stringify(v);
}

export function ConflictPane() {
  const conflicts = useStore((s) => s.formConflicts);
  if (conflicts.length === 0) {
    return (
      <div className="stage-pane active" data-pane="conflicts">
        <div className="form-pane">
          <h2>Form conflicts</h2>
          <div className="form-sub">
            no conflicts yet · conflicts appear when the agent and the user
            write to the same field with different values
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="stage-pane active" data-pane="conflicts">
      <div className="form-pane">
        <h2>Form conflicts · {conflicts.length}</h2>
        <div className="form-sub">
          last writer wins on the Y.Doc; review and resolve manually below
        </div>
        <ul className="conflict-list" id="conflictList">
          {conflicts.map((c: FormConflictEvent, i: number) => (
            <li key={i} className="conflict-row" data-field={c.field}>
              <div className="conflict-field">
                <strong>{c.field}</strong>
                <span className="ts">{fmtTs(c.ts_user * 1000)} · user · {fmtTs(c.ts_agent * 1000)} · agent</span>
              </div>
              <div className="conflict-sides">
                <div className="side user">
                  <div className="label">user</div>
                  <div className="value">{formatValue(c.value_user)}</div>
                </div>
                <div className="side agent">
                  <div className="label">agent</div>
                  <div className="value">{formatValue(c.value_agent)}</div>
                </div>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}