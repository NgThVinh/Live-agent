// Wires up the status polling loop, WebSocket connection, and STT-buffer
// inspector refresh. Lives in a useEffect inside the App so it runs once
// at mount and tears down on unmount.

import { useEffect } from 'react';
import {
  getState,
  setSessionId,
  setStatus,
  setWsOpen,
  pushTranscript,
  pushInsight,
  updateForm,
  setSttBuffer,
  setMemory,
  setSessions,
  setSessionsLoading,
  setFormDetail,
  clearSessionData,
  logEvent,
  pushThroughput,
  bumpInspectorTick,
  showToast,
  useStore as useStoreS,
} from './useTelemetryStore';
import { useAguiSse } from './useAguiSse';
import { speakerColor, esc } from '../utils/format';
import type { ServiceStatus } from '../types';

let _pollId: ReturnType<typeof setInterval> | null = null;
let _inspectorId: ReturnType<typeof setInterval> | null = null;
let _ws: WebSocket | null = null;
let _lastAiChunks = 0;

async function pollStatus() {
  try {
    const r = await fetch('/api/v1/status');
    if (!r.ok) return;
    const data: ServiceStatus = await r.json();
    setStatus(data);
    bumpThroughputFromCounters(data);
  } catch (e) {
    /* network error — leave UI alone */
  }
}

function bumpThroughputFromCounters(data: ServiceStatus) {
  // Audio chunks delta
  let total = 0;
  (data.workers?.stt_sessions || []).forEach((s) => {
    if (s.ingress) total += s.ingress.chunks_received || 0;
  });
  const transcriptCount = getState().transcript.length;
  const insightCount = getState().insights.length;
  const formCount = Object.keys(getState().form).length;

  pushThroughput('audio', total);
  pushThroughput('transcript', transcriptCount);
  pushThroughput('insight', insightCount);
  pushThroughput('form', formCount);
}

function connectWS() {
  if (_ws) {
    try { _ws.close(); } catch (_) {}
  }
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const sid = getState().sessionId;
  const url = `${proto}://${location.host}/api/v1/sessions/${encodeURIComponent(sid)}/insights`;
  const ws = new WebSocket(url);
  _ws = ws;
  setWsOpen(false);
  ws.onopen = () => {
    setWsOpen(true);
    logEvent({ type: 'egress', stage: 'eg', msg: 'WS connected · ' + sid });
  };
  ws.onclose = () => {
    setWsOpen(false);
    logEvent({ type: 'egress', stage: 'eg', msg: 'WS disconnected' });
  };
  ws.onerror = () => {
    logEvent({ type: 'egress', stage: 'eg', msg: 'WS error' });
  };
  ws.onmessage = (ev) => {
    let frame;
    try { frame = JSON.parse(ev.data); } catch (_) { return; }
    handleStreamFrame(frame);
  };
}

function handleStreamFrame(frame: any) {
  const { stream, payload } = frame;
  if (!stream || !payload) return;
  if (stream === 'transcript') {
    pushTranscript(payload);
    logEvent({
      type: 'final',
      stage: 'st',
      msg: `<span class="speaker-dot" style="background:${speakerColor(payload.speaker)}"></span> ${esc(payload.speaker)} · ${esc((payload.text || '').slice(0, 80))}`,
      payload,
    });
  } else if (stream === 'insight') {
    pushInsight(payload);
    const urg = payload.urgency || 'low';
    logEvent({
      type: 'insight',
      stage: 'cp',
      msg: `${esc(payload.title || '(no title)')} · <span class="muted">${esc(payload.type || '')} · ${esc(urg)}</span>`,
      payload,
    });
  } else if (stream === 'form_update') {
    const fields = payload.fields || {};
    updateForm(fields);
    logEvent({
      type: 'form',
      stage: 'ex',
      msg: 'fields: ' + Object.keys(fields).join(', '),
      payload,
    });
  }
}

async function refreshSttBuffer() {
  const sid = getState().sessionId;
  try {
    const r = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/stt-buffer`);
    if (!r.ok) return;
    const data = await r.json();
    setSttBuffer(data);
  } catch (_) { /* swallow */ }
}

export function useTelemetry() {
  useEffect(() => {
    // Boot sequence
    pollStatus();
    _pollId = setInterval(pollStatus, 1000);
    connectWS();
    logEvent({ type: 'egress', stage: 'eg', msg: 'telemetry lab · session ' + getState().sessionId });
    // Populate the sessions dropdown lazily — fire-and-forget.
    void refreshSessionsList();

    // Inspector auto-refresh: STT buffer every 500ms while STT is selected
    _inspectorId = setInterval(() => {
      const stage = getState().selectedStage;
      if (stage === 'stt') refreshSttBuffer();
      else if (stage === 'audio-ingress') bumpInspectorTick();
    }, 500);

    return () => {
      if (_pollId) clearInterval(_pollId);
      if (_inspectorId) clearInterval(_inspectorId);
      if (_ws) try { _ws.close(); } catch (_) {}
    };
  }, []);
}

export function reconnectWS() {
  connectWS();
}

export { connectWS };

// ──────────────────────────────────────────────────────────────
// Session loading
// ──────────────────────────────────────────────────────────────

/** Fetch the list of sessions known to the backend and store it. */
export async function refreshSessionsList() {
  setSessionsLoading(true);
  try {
    const r = await fetch('/api/v1/sessions');
    if (!r.ok) return;
    const data = await r.json();
    setSessions(data.sessions || []);
  } catch {
    /* network error — leave the previous list in place */
  } finally {
    setSessionsLoading(false);
  }
}

/** Mint a new session via POST /api/v1/sessions.
 *
 * `opts.form_type` defaults to "form.outpatient_exam" if omitted.
 * `opts.form_sha` is the catalog sha (the catalog returns a sha on
 * the catalog entry; today the dashboard forwards empty string).
 */
export async function mintSession(
  opts: { form_type?: string; form_sha?: string; name?: string } = {},
): Promise<string | null> {
  try {
    const body = {
      form_type: opts.form_type ?? 'form.outpatient_exam',
      form_sha: opts.form_sha ?? '',
      ...(opts.name ? { name: opts.name } : {}),
    };
    const r = await fetch('/api/v1/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok) return null;
    const data = await r.json();
    await refreshSessionsList();
    return data.session_id ?? null;
  } catch {
    return null;
  }
}

/** Fetch the form definition for a session's form_type and store it.
 * Called by `loadSession` after the session id is set.
 */
export async function loadFormDetail(formType: string) {
  try {
    const r = await fetch(`/api/v1/forms/${encodeURIComponent(formType)}`);
    if (!r.ok) {
      setFormDetail(null);
      return;
    }
    const data = await r.json();
    setFormDetail(data);
  } catch {
    setFormDetail(null);
  }
}

/**
 * Switch the dashboard to a different session:
 *  1. Clear the in-memory live data (transcript/insights/form/events).
 *  2. Update the store's `sessionId`.
 *  3. Reconnect the WebSocket so the egress subscribes to the new session.
 *  4. Replay the JSONL history (transcripts, form_updates, summaries,
 *     session_close) so the panels reflect what already happened.
 *  5. Pull memory (short/mid/long term).
 *  6. Refresh the sessions list.
 *
 * Errors are non-fatal — the dashboard keeps working with whatever made
 * it through.
 */
export async function loadSession(sid: string) {
  if (!sid) return;
  // Short-circuit when the target session is already active — avoids
  // a needless clear/replay/WS-reconnect flicker. Callers that want
  // a force-reload can poke the store directly.
  if (sid === getState().sessionId) return;
  setSessionId(sid);
  clearSessionData();
  setFormDetail(null);
  connectWS();
  logEvent({ type: 'egress', stage: 'eg', msg: 'loading session · ' + sid });

  // Resolve form_type for this session so FormPane can render labels.
  let formType = 'form.outpatient_exam';
  try {
    const r = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}`);
    if (r.ok) {
      const cfg = await r.json();
      if (cfg.form_type) formType = cfg.form_type;
    }
  } catch { /* fall through to default */ }
  void loadFormDetail(formType);

  await Promise.all([
    replayHistory(sid).catch((e) => logEvent({
      type: 'crash', stage: 'eg', msg: 'history replay failed: ' + (e?.message || e),
    })),
    refreshMemory(sid).catch(() => { /* ignore — memory endpoint is optional */ }),
  ]);
  await refreshSessionsList();
}

async function replayHistory(sid: string) {
  const r = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/history`);
  if (!r.ok || !r.body) return;
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (!line) continue;
      try {
        applyHistoryEvent(JSON.parse(line));
      } catch {
        /* malformed line — skip */
      }
    }
  }
}

function applyHistoryEvent(ev: any) {
  if (!ev || typeof ev !== 'object') return;
  if (ev.kind === 'transcript' && ev.segment) {
    pushTranscript(ev.segment);
  } else if (ev.kind === 'form_update' && ev.form_update?.fields) {
    updateForm(ev.form_update.fields);
  } else if (ev.kind === 'summary' && ev.summary) {
    logEvent({
      type: 'summary',
      stage: 'sm',
      msg: ev.summary.headline || 'summary',
      payload: ev.summary,
    });
  } else if (ev.kind === 'session_close') {
    logEvent({
      type: 'egress',
      stage: 'eg',
      msg: 'session closed · ' + (ev.transcript_count ?? 0) + ' transcripts',
      payload: ev,
    });
  }
}

async function refreshMemory(sid: string) {
  const r = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/memory`);
  if (!r.ok) return;
  const data = await r.json();
  setMemory({
    short_term: data.short_term || [],
    mid_term: data.mid_term || [],
    long_term: data.long_term || [],
  });
}

/** Toast helper re-export so callers don't have to reach into the store. */
export { showToast };

/** Wire AG-UI SSE + Y.Doc subscriptions to follow the active session.
 * Called from App.tsx so it tracks `sessionId` changes. */
export function useAguiFollow() {
  const sessionId = useStoreS((s) => s.sessionId);
  useAguiSse(sessionId);
}
