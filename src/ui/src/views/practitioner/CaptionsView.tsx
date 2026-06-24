import type { TranscriptSegment } from '../../types';

interface Props { segments: TranscriptSegment[] }

export function CaptionsView({ segments }: Props) {
  return (
    <section style={{ padding: 16, borderTop: '1px solid #eee', maxHeight: 240, overflowY: 'auto' }}>
      <h3>Live Captions</h3>
      <ul style={{ listStyle: 'none', padding: 0, margin: 0 }}>
        {segments.map((s, i) => (
          <li key={i} style={{ padding: '4px 0' }}>
            <strong>{s.speaker}:</strong> {s.text}
          </li>
        ))}
      </ul>
    </section>
  );
}
