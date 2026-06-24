interface Props {
  sessionId: string;
  formType: string;
  status: 'idle' | 'listening' | 'stopped' | 'complete';
  onStop: () => void;
  onNew: () => void;
}

export function SessionHeader({ sessionId, formType, status, onStop, onNew }: Props) {
  const statusLabel = status === 'listening' ? 'Listening…' : status === 'complete' ? 'Complete' : status;
  return (
    <header style={{ display: 'flex', alignItems: 'center', gap: 16, padding: 12, borderBottom: '1px solid #eee' }}>
      <strong>Clinical Scribe</strong>
      <span>Session: <code>{sessionId}</code></span>
      <span>Form: {formType.replace('form.', '').replace(/_/g, ' ')}</span>
      <span style={{
        padding: '2px 8px', borderRadius: 12,
        background: status === 'listening' ? '#0a0' : status === 'complete' ? '#06c' : '#999',
        color: 'white', fontSize: 12,
      }}>
        {statusLabel}
      </span>
      <div style={{ marginLeft: 'auto', display: 'flex', gap: 8 }}>
        <button onClick={onStop} disabled={status !== 'listening'}>Stop</button>
        <button onClick={onNew}>Save & New</button>
      </div>
    </header>
  );
}