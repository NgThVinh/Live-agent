// Right probe inspector — shows per-stage detail (state, counters, etc.).
// The "audio-ingress" and "stt" stages have rich detail blocks (RMS
// sparkline, ingress log, STT buffer).

import { useEffect, useState } from 'react';
import { RmsSparkline, rmsPeak } from './RmsSparkline';
import { useStore, getState } from '../hooks/useTelemetryStore';
import { STAGE_CONFIGS, WORKER_TO_RAIL } from '../types';
import type { StageSnapshot, ServiceStatus } from '../types';
import { fmtAge, fmtClock, fmtTs, speakerColor, hexToRgba } from '../utils/format';

function getStageSnapshot(stage: string, status: ServiceStatus | null, wsOpen: boolean, eventsLen: number): StageSnapshot | null {
  if (!status) return null;
  if (stage === 'audio-ingress') {
    let total = 0, invalid = 0, clients = 0, lastAge: number | null = null;
    (status.workers?.stt_sessions || []).forEach((s) => {
      if (s.ingress) {
        total += s.ingress.chunks_received || 0;
        invalid += s.ingress.chunks_invalid || 0;
        clients += s.ingress.ingest_clients || 0;
      }
      if (s.snapshot?.last_activity_age_s != null) {
        if (lastAge == null || s.snapshot.last_activity_age_s < lastAge) lastAge = s.snapshot.last_activity_age_s;
      }
    });
    return {
      running: clients > 0,
      last_activity_age_s: lastAge,
      counters: { audio_chunks_received: total, audio_chunks_invalid: invalid, ingest_clients: clients },
      extras: { sessions: (status.workers?.stt_sessions || []).length },
      crash_count: 0,
    };
  }
  if (stage === 'stt') {
    const counters: Record<string, number> = { finals_received: 0, partials_received: 0, turns_emitted: 0 };
    let lastAge: number | null = null;
    let running = false;
    (status.workers?.stt_sessions || []).forEach((s) => {
      if (s.snapshot?.counters) {
        Object.entries(s.snapshot.counters).forEach(([k, v]) => {
          if (typeof v === 'number') counters[k] = (counters[k] || 0) + v;
        });
      }
      if (s.snapshot?.last_activity_age_s != null) {
        if (lastAge == null || s.snapshot.last_activity_age_s < lastAge) lastAge = s.snapshot.last_activity_age_s;
      }
      if (s.running) running = true;
    });
    return { last_activity_age_s: lastAge, counters, extras: {}, running, crash_count: 0 };
  }
  if (stage === 'egress') {
    return {
      running: wsOpen,
      last_activity_age_s: 0,
      counters: { frames_sent: eventsLen },
      extras: {},
      crash_count: 0,
    };
  }
  const w = (status.workers?.global || []).find((w) => WORKER_TO_RAIL[w.name] === stage);
  return w?.snapshot ?? null;
}

function KvRow({ k, v, empty }: { k: string; v: any; empty?: boolean }) {
  return (
    <>
      <div className="k">{k}</div>
      <div className={`v ${empty ? 'empty' : ''}`}>{v == null || v === '' ? '—' : String(v)}</div>
    </>
  );
}

function AudioIngressDetail() {
  const recMode = useStore((s) => s.recMode);
  const recActive = useStore((s) => s.recActive);
  const ingressLog = useStore((s) => s.ingressLog);
  const rmsHistory = useStore((s) => s.rmsHistory);
  const status = useStore((s) => s.status);
  const sessionId = useStore((s) => s.sessionId);
  const wsOpen = useStore((s) => s.wsOpen);

  const mode = recMode || (recActive ? 'unknown' : 'idle');
  const modeLabel = mode === 'mic' ? 'mic live' : mode === 'file' ? 'file ready' : mode === 'synthetic' ? 'synthetic' : 'idle';
  const wsLabel = !wsOpen && mode !== 'file' ? 'never opened' : wsOpen ? 'open' : 'connecting…';

  const peak = rmsPeak(rmsHistory);
  const peakText = peak ? 'peak ' + (peak.v * 100).toFixed(0) + '%' : 'peak —';

  const stt = status?.workers?.stt_sessions || [];
  const rows = ingressLog.slice().reverse().slice(0, 20);

  return (
    <>
      <div className="divider" />
      <div className="section-label">Ingress detail</div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
        <span className={`ing-mode-pill ${mode}`}>
          <span className="dot" />
          {modeLabel}
        </span>
        <span className={`pill ${wsOpen ? 'green' : ''}`}>ws · {wsLabel}</span>
        <span className="pill">session · {sessionId}</span>
      </div>

      <div className="ing-rms-wrap">
        <div className="lbl">
          <span>mic RMS (last 10s)</span>
          <span>{peakText}</span>
        </div>
        <RmsSparkline series={rmsHistory} />
      </div>

      <div className="section-label" style={{ marginTop: 12 }}>
        Recent chunks ({ingressLog.length} in ring buffer)
      </div>
      {rows.length === 0 ? (
        <div className="probe-empty" style={{ padding: 14 }}>no chunks sent yet</div>
      ) : (
        <div className="ing-chunks">
          {rows.map((r, i) => {
            const ms = r.bytes != null ? (r.bytes / 32).toFixed(0) : '—';
            const d = new Date(r.t);
            const stamp = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}.${String(d.getUTCMilliseconds()).padStart(3, '0')}`;
            return (
              <div key={i} className={`ing-chunk-row ${r.invalid ? 'invalid' : ''}`}>
                <span className="seq">#{r.seq}</span>
                <span className="ms">{ms}ms</span>
                <span className={`src ${r.source}`}>{r.source}{r.final ? ' · final' : ''}</span>
                <span className="size">{stamp}</span>
              </div>
            );
          })}
        </div>
      )}

      {stt.length > 0 && (
        <>
          <div className="divider" />
          <div className="section-label">LiveKit bridges ({stt.length})</div>
          <div className="probe-list">
            {stt.map((s, i) => {
              const br = s.bridge || {};
              return (
                <div key={i} className="probe-list-item">
                  <div className="head">
                    <span>{s.session_id}</span>
                    <span>{br.room_connected ? 'connected' : 'idle'}</span>
                  </div>
                  <div className="meta">
                    <span>frames {br.audio_frames_received || 0}</span>
                    <span>stream {br.recognize_stream_alive ? 'alive' : 'idle'}</span>
                    <span>closed {br.closed ? 'yes' : 'no'}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}
    </>
  );
}

function pad2(n: number) { return n < 10 ? '0' + n : '' + n; }

function SttBufferDetail() {
  const buf = useStore((s) => s.sttBuffer);
  const [, force] = useState(0);
  // Tick once a second so the "X old" ages stay accurate.
  useEffect(() => {
    const id = setInterval(() => force((x) => x + 1), 1000);
    return () => clearInterval(id);
  }, []);

  if (!buf || !buf.exists) {
    return (
      <>
        <div className="divider" />
        <div className="section-label">Speaker turn buffer — pending partials</div>
        <div className="probe-empty" style={{ padding: 14 }}>no STT worker for this session yet — send audio to spin one up</div>
      </>
    );
  }

  const entries = buf.entries || [];
  if (entries.length === 0) {
    return (
      <>
        <div className="divider" />
        <div className="section-label">Speaker turn buffer — pending partials</div>
        <div className="probe-empty" style={{ padding: 14 }}>buffer empty — partials arrive during a turn, final on endpoint</div>
      </>
    );
  }

  const now = Date.now();
  return (
    <>
      <div className="divider" />
      <div className="section-label">Speaker turn buffer — pending partials</div>
      <div className="buffer-cards">
        {entries.map((e, i) => {
          const color = speakerColor(e.speaker);
          const rgbaBg = hexToRgba(color, 0.06);
          const ageMs = e.end_ms != null ? Math.max(0, now - (e.end_ms || 0)) : null;
          const ageStr =
            ageMs == null ? '—' :
            ageMs < 1000 ? ageMs + 'ms' :
            (ageMs / 1000).toFixed(1) + 's';
          return (
            <div
              key={i}
              className="buffer-card"
              style={{ borderLeftColor: color, background: `linear-gradient(90deg, ${rgbaBg} 0%, var(--surface) 80%)` }}
            >
              <div className="head">
                <span className="speaker-dot" style={{ background: color, color }} />
                <span className="speaker-name" style={{ color }}>{e.speaker}</span>
                <span className="age">{ageStr} old<span className="blink" /></span>
              </div>
              <div className="preview">{e.text_preview || ''}</div>
              <div className="meta">
                <span>{e.buffered_chars || 0} chars</span>
                <span>{e.buffered_words || 0} words</span>
                <span>{e.start_ms || 0}ms → {e.end_ms || 0}ms</span>
              </div>
            </div>
          );
        })}
      </div>
      <div className="section-label" style={{ marginTop: 10 }}>Note</div>
      <div style={{
        fontSize: 10, color: 'var(--text-mute)', fontFamily: 'var(--font-display)',
        fontStyle: 'italic', lineHeight: 1.5, padding: '6px 10px',
        background: 'var(--surface-2)', borderLeft: '2px solid var(--blue)', borderRadius: 2,
      }}>
        Partials accumulate here until the matching <code style={{ fontFamily: 'var(--font-mono)', background: 'var(--surface-3)', padding: '0 3px' }}>final</code> arrives.
        On final, the buffer stitches accumulated text with the final text and emits one <code style={{ fontFamily: 'var(--font-mono)', background: 'var(--surface-3)', padding: '0 3px' }}>SpeakerTurn</code>, clearing this card.
      </div>
    </>
  );
}

export function ProbeInspector() {
  const selectedStage = useStore((s) => s.selectedStage);
  const status = useStore((s) => s.status);
  const wsOpen = useStore((s) => s.wsOpen);
  const eventsLen = useStore((s) => s.events.length);

  const cfg = STAGE_CONFIGS.find((c) => c.stage === selectedStage);
  const label = cfg?.label ?? selectedStage;
  const sub = cfg?.sub ?? selectedStage;
  const snap = getStageSnapshot(selectedStage, status, wsOpen, eventsLen);

  return (
    <aside className="probe-inspector" id="probeInspector">
      <div className="probe-head">
        <div className="probe-title" id="probeTitle">{label}</div>
      </div>
      <div className="probe-sub" id="probeSub">{sub}</div>
      <div id="probeBody">
        {!snap ? (
          <div className="probe-empty">no data yet</div>
        ) : (
          <>
            <div className="section-label">State</div>
            <div className="kv">
              <KvRow k="running" v={snap.running ? 'yes' : 'no'} />
              <KvRow k="uptime" v={status?.service ? fmtClock((status.service.uptime_s ?? 0) * 1000) : '—'} />
              <KvRow k="crashes" v={snap.crash_count || 0} />
              <KvRow k="last error" v={snap.last_crash_error || '—'} empty={!snap.last_crash_error} />
              <KvRow k="last activity" v={fmtAge(snap.last_activity_age_s ?? null)} />
            </div>
            <div className="divider" />
            <div className="section-label">Counters</div>
            <div className="kv">
              {Object.entries(snap.counters || {}).map(([k, v]) => (
                <KvRow key={k} k={k} v={v} />
              ))}
            </div>

            {(() => {
              const extras = snap.extras || {};
              if (selectedStage === 'gatekeeper' && extras.pending_sessions) {
                return (
                  <>
                    <div className="divider" />
                    <div className="section-label">Pending sessions ({extras.pending_sessions.length})</div>
                    {extras.pending_sessions.length === 0 ? (
                      <div className="probe-empty">none</div>
                    ) : (
                      <div className="probe-list">
                        {extras.pending_sessions.map((p: any, i: number) => (
                          <div key={i} className="probe-list-item buffer">
                            <div className="head">
                              <span>{p.session_id}</span>
                              <span>{(p.age_ms || 0)}ms</span>
                            </div>
                            <div className="preview">{p.preview || ''}</div>
                            <div className="meta">
                              <span>{(p.segment_count || 0)} segs</span>
                              <span>{(p.chars || 0)} chars</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                );
              }
              if (selectedStage === 'copilot' && extras.last_urgency) {
                return (
                  <>
                    <div className="divider" />
                    <div className="section-label">Last insight</div>
                    <div className="kv">
                      <KvRow k="urgency" v={extras.last_urgency} />
                      <KvRow k="type" v={extras.last_insight_type || '—'} />
                    </div>
                  </>
                );
              }
              if (selectedStage === 'extractor' && extras.last_fields) {
                return (
                  <>
                    <div className="divider" />
                    <div className="section-label">Last form update</div>
                    <div className="kv">
                      <KvRow k="fields" v={(extras.last_fields || []).join(', ') || '—'} />
                    </div>
                  </>
                );
              }
              return null;
            })()}

            {selectedStage === 'audio-ingress' && <AudioIngressDetail />}
            {selectedStage === 'stt' && <SttBufferDetail />}
          </>
        )}
      </div>
    </aside>
  );
}
