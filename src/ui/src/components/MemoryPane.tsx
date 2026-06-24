// Memory pane — short/mid/long-term memory.

import { useStore } from '../hooks/useTelemetryStore';
import { speakerColor } from '../utils/format';

export function MemoryPane() {
  const mem = useStore((s) => s.memory);

  return (
    <div className="stage-pane active" data-pane="memory">
      <div className="memory-grid">
        <div className="mem-col" id="memShortCol">
          <h3>Short-term</h3>
          {mem.short_term.length === 0 ? (
            <div className="live-empty">no turns</div>
          ) : (
            mem.short_term.slice().reverse().map((t, i) => {
              const color = speakerColor(t.speaker);
              return (
                <div key={i} className="mem-turn" style={{ borderLeftColor: color }}>
                  <div className="head">
                    <span className="speaker-dot" style={{ background: color }} />
                    <span>{t.speaker || '—'}</span>
                    <span style={{ marginLeft: 'auto' }}>#{t.turn_index != null ? t.turn_index : '?'}</span>
                  </div>
                  <div className="text">{t.text || ''}</div>
                </div>
              );
            })
          )}
        </div>

        <div className="mem-col" id="memMidCol">
          <h3>Mid-term</h3>
          {mem.mid_term.length === 0 ? (
            <div className="live-empty">no summaries</div>
          ) : (
            mem.mid_term.slice().reverse().map((s, i) => (
              <div key={i} className="mem-summary">
                <div className="head">
                  <span>SUMMARY</span>
                  <span>covers {s.covers_until_ms != null ? (s.covers_until_ms / 1000).toFixed(0) + 's' : '—'}</span>
                </div>
                <div className="text">{s.text || ''}</div>
              </div>
            ))
          )}
        </div>

        <div className="mem-col" id="memLongCol">
          <h3>Long-term facts</h3>
          {mem.long_term.length === 0 ? (
            <div className="live-empty">empty</div>
          ) : (
            mem.long_term.map((f, i) => (
              <div key={i} className="mem-fact">
                <div className="title">{f.title || ''}</div>
                <div className="body">{f.body || ''}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
