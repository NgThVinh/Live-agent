// Trace Inspector modal — opened by clicking a trace row or a live card.

import { useStore, closeModal } from '../hooks/useTelemetryStore';
import { fmtTs, syntaxHighlight } from '../utils/format';
import { showToast } from '../hooks/useTelemetryStore';

export function ModalLayer() {
  const modal = useStore((s) => s.modal);
  const events = useStore((s) => s.events);

  if (!modal) return null;

  const { event } = modal;
  const payload = event.payload || {};
  const json = JSON.stringify(payload, null, 2);

  const related = event.correlation_id
    ? events.filter((e) => e.correlation_id === event.correlation_id && e.id !== event.id)
    : [];

  const onCopyJson = () => {
    navigator.clipboard.writeText(json).then(() => showToast('copied JSON'));
  };

  const onCopyPrompt = () => {
    const prompt = payload.prompt || payload.prompt_text;
    if (prompt) navigator.clipboard.writeText(prompt).then(() => showToast('copied prompt'));
    else showToast('no prompt in payload');
  };

  return (
    <div
      className="modal-bg"
      onClick={(e) => { if (e.target === e.currentTarget) closeModal(); }}
    >
      <div className="modal">
        <div className="modal-head">
          <div className="modal-title">{event.type} · {event.stage}</div>
          <button className="modal-close" onClick={closeModal}>×</button>
        </div>
        <div className="modal-body">
          <div className="modal-section">
            <div className="label">metadata</div>
            <div className="kv">
              <div className="k">time</div><div className="v">{fmtTs(event.ts)}</div>
              <div className="k">type</div><div className="v">{event.type}</div>
              <div className="k">stage</div><div className="v">{event.stage}</div>
              <div className="k">correlation_id</div>
              <div className={`v ${!event.correlation_id ? 'empty' : ''}`}>
                {event.correlation_id || '—'}
              </div>
              <div className="k">event_id</div><div className="v">{event.id}</div>
            </div>
          </div>
          <div className="modal-section">
            <div className="label">payload</div>
            <div
              className="payload"
              dangerouslySetInnerHTML={{ __html: syntaxHighlight(json) }}
            />
          </div>
          {related.length > 0 && (
            <div className="modal-section">
              <div className="label">related events ({related.length})</div>
              <div style={{ fontSize: 11, color: 'var(--text-mute)' }}>
                {related.slice(0, 8).map((r, i) => (
                  <div key={i} style={{ padding: '4px 0', borderBottom: '1px solid var(--border)' }}>
                    <span className={`pill ${r.type === 'crash' ? 'red' : r.type === 'insight' ? 'green' : ''}`}>{r.type}</span>{' '}
                    {r.stage} · {fmtTs(r.ts)}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
        <div className="modal-foot">
          <button className="pill" onClick={onCopyJson}>copy JSON</button>
          <button className="pill" onClick={onCopyPrompt}>copy prompt (if any)</button>
        </div>
      </div>
    </div>
  );
}
