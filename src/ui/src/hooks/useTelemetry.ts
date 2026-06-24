// Wires up the status polling loop, WebSocket connection, and STT-buffer
// inspector refresh. Lives in a useEffect inside the App so it runs once
// at mount and tears down on unmount.

import { useEffect } from 'react';
import {
  getState,
  setStatus,
  setWsOpen,
  pushTranscript,
  pushInsight,
  updateForm,
  setSttBuffer,
  logEvent,
  pushThroughput,
  bumpInspectorTick,
} from './useTelemetryStore';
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
