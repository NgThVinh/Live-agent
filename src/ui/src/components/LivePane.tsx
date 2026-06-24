// Live pane — two-column: transcript + insights, both real-time.

import { useStore, openTraceInspector } from '../hooks/useTelemetryStore';
import { speakerColor, hexToRgba, fmtTs, esc } from '../utils/format';
import type { TraceEvent } from '../types';

export function LivePane() {
  const transcript = useStore((s) => s.transcript);
  const insights = useStore((s) => s.insights);

  return (
    <div className="stage-pane active" data-pane="live">
      <div className="live-grid">
        <div className="live-col" id="liveTranscriptCol">
          <h3>Transcript</h3>
          {transcript.length === 0 ? (
            <div className="live-empty">awaiting audio…</div>
          ) : (
            transcript.slice().reverse().map((seg, i) => {
              const color = speakerColor(seg.speaker);
              const rgba = hexToRgba(color, 0.16);
              const rgba2 = hexToRgba(color, 0.05);
              const cardId = seg.session_id + ':' + (seg.end_ms || 0);
              const dur = seg.end_ms != null
                ? ((seg.end_ms - (seg.start_ms || 0)) / 1000).toFixed(1)
                : null;
              return (
                <div
                  key={cardId + i}
                  className="card transcript-card"
                  data-card-type="transcript"
                  data-card-id={cardId}
                  style={{
                    borderLeft: '4px solid ' + color,
                    background: 'linear-gradient(135deg,' + rgba + ' 0%, ' + rgba2 + ' 60%, var(--surface) 100%)',
                  }}
                  onClick={() => {
                    openTraceInspector({
                      ts: Date.now(),
                      id: 'transcript-' + i,
                      type: 'final',
                      stage: 'st',
                      msg: '',
                      payload: seg,
                    } as TraceEvent);
                  }}
                >
                  <div className="card-meta">
                    <span className="speaker-dot" style={{ background: color, color }} />
                    <span style={{ color, fontWeight: 600 }}>{seg.speaker}</span>
                    <span style={{ marginLeft: 'auto' }}>{seg.produced_at ? fmtTs(seg.produced_at) : '—'}</span>
                  </div>
                  <div className="card-body">{seg.text}</div>
                  {dur != null && (
                    <div className="card-footer">
                      <span>duration {dur}s</span>
                      <span>confidence {seg.confidence != null ? seg.confidence.toFixed(2) : '—'}</span>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        <div className="live-col" id="liveInsightCol">
          <h3>Insights</h3>
          {insights.length === 0 ? (
            <div className="live-empty">awaiting finals…</div>
          ) : (
            insights.slice().reverse().map((ins, i) => {
              const urg = ins.urgency || 'low';
              const sourceColor = ins.source?.speaker ? speakerColor(ins.source.speaker) : null;
              return (
                <div
                  key={i}
                  className={`card insight-card urgency-${urg}`}
                  data-card-type="insight"
                  onClick={() => {
                    openTraceInspector({
                      ts: Date.now(),
                      id: 'insight-' + i,
                      type: 'insight',
                      stage: 'cp',
                      msg: '',
                      payload: ins,
                    } as TraceEvent);
                  }}
                >
                  <div className="card-meta">
                    <span className={`pill ${urg === 'high' ? 'red' : urg === 'medium' ? 'amber' : 'green'}`}>{urg}</span>
                    <span>{ins.type || '—'}</span>
                    {sourceColor && ins.source?.speaker && (
                      <span style={{ marginLeft: 'auto', color: sourceColor, fontWeight: 600 }}>
                        <span className="speaker-dot" style={{ background: sourceColor, color: sourceColor }} />{' '}
                        {ins.source.speaker}
                      </span>
                    )}
                  </div>
                  <div className="insight-title">{ins.title || ''}</div>
                  <div className="card-body">{ins.body || ''}</div>
                  {ins.rationale && (
                    <div className="insight-rationale">↳ {ins.rationale}</div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
