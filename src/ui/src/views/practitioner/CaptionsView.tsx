import type { TranscriptSegment } from '../../types';

interface Props { segments: TranscriptSegment[] }

// Deterministic speaker -> sp-N index mapping. The same speaker always
// gets the same accent colour for the whole session.
function speakerIndex(speaker: string): number {
  let h = 0;
  for (let i = 0; i < speaker.length; i++) h = (h * 31 + speaker.charCodeAt(i)) >>> 0;
  return h % 6;
}

function formatTime(ms?: number): string {
  if (ms == null) return '';
  const total = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(total / 60)).padStart(2, '0');
  const ss = String(total % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

interface PropsWithActive extends Props { active?: boolean }

export function CaptionsView({ segments, active = false }: PropsWithActive) {
  const titleClass = active ? 'emr-side-title listening' : 'emr-side-title';
  return (
    <aside className="emr-side" aria-label="Live captions">
      <header className="emr-side-head">
        <div className={titleClass}>
          <span className="emr-pulse-dot" aria-hidden="true" />
          <span>Live Captions</span>
        </div>
        <div className="emr-side-sub">Speaker-separated transcript</div>
      </header>

      <div className="emr-side-body">
        {segments.length === 0 ? (
          <div className="emr-empty">
            Awaiting audio…
            <span className="hint">Transcript appears here as the encounter progresses</span>
          </div>
        ) : (
          segments.map((s, i) => {
            const idx = speakerIndex(s.speaker || 'speaker');
            const ts = formatTime(s.start_ms);
            return (
              <article key={`${s.produced_at ?? i}-${i}`} className={`emr-caption sp-${idx}`}>
                <div className="head">
                  <span className="speaker-chip">{s.speaker || 'Speaker'}</span>
                  {ts && <span className="ts">{ts}</span>}
                </div>
                <div className="text">{s.text}</div>
              </article>
            );
          })
        )}
      </div>

      <footer className="emr-side-foot">
        <span className="label">AI Insights</span>
        <span className="emr-insights-empty">none yet</span>
      </footer>
    </aside>
  );
}