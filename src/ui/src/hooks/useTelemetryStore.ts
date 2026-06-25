// Centralized state store for the Telemetry Lab UI.
// Uses a lightweight pub/sub pattern so components can subscribe to slices
// of state and re-render only when those slices change.

import { useEffect, useState, useRef } from 'react';
import type {
  TraceEvent,
  TranscriptSegment,
  CopilotInsight,
  ServiceStatus,
  SttBufferPayload,
  RecMode,
  EventType,
  MemorySnapshot,
} from '../types';
import type { FormSummary, FormDetail, SessionSummary, FormConflictEvent } from '../types/forms';
import { shortId } from '../utils/format';

export interface IngressLogEntry {
  seq: number;
  source: 'mic' | 'file' | 'synthetic' | 'test';
  bytes: number;
  t: number;
  final?: boolean;
  invalid?: boolean;
}

export interface RmsPoint {
  t: number;
  v: number;
}

export interface FilePlaybackState {
  name: string;
  size: number;
  type: string;
  duration_s: number;
  sample_rate: number;
  channels: number;
  pcm: Int16Array;
  chunkCount: number;
}

export interface FileUiState {
  status: 'ready' | 'streaming' | 'paused' | 'done' | 'error' | 'aborted';
  statusText: string;
  pct: number;
  now: number;
  chunks: number;
}

export interface TelemetryState {
  // Configuration
  sessionId: string;
  startTime: number;

  // UI
  traceCollapsed: boolean;
  selectedStage: string;
  activeTab: 'live' | 'timeline' | 'memory' | 'form' | 'conflicts';
  filter: string;
  modal: { event: TraceEvent } | null;

  // Recording
  recMode: RecMode;
  recActive: boolean;

  // Sessions list (for the CommandBar dropdown + auto-populated on mount).
  sessions: SessionSummary[];
  sessionsLoading: boolean;

  // Form catalog (server-side list of available forms).
  formCatalog: FormSummary[];
  formCatalogLoading: boolean;
  // Currently selected form detail (per session).
  formDetail: FormDetail | null;

  // Live data
  status: ServiceStatus | null;
  transcript: TranscriptSegment[];
  insights: CopilotInsight[];
  form: Record<string, string>;
  memory: MemorySnapshot;
  events: TraceEvent[];

  // Stage data
  sttBuffer: SttBufferPayload | null;

  // Audio
  rmsHistory: RmsPoint[];
  ingressLog: IngressLogEntry[];
  vuLevel: number;
  file: FilePlaybackState | null;
  fileUi: FileUiState;

  // Throughput
  throughput: {
    audio: number[];
    transcript: number[];
    insight: number[];
    form: number[];
  };

  // Timeline
  timelineEvents: TraceEvent[];
  timelineZoom: number;

  // WebSocket
  wsOpen: boolean;

  // Form conflicts surfaced by the AG-UI SSE stream.
  formConflicts: FormConflictEvent[];

  // Inspector auto-refresh
  inspectorTick: number;

  // Toast
  toast: { msg: string; id: string } | null;
}

const MAX_EVENTS = 500;
const MAX_TRANSCRIPT = 50;
const MAX_INSIGHTS = 50;
const MAX_INGRESS = 50;
const MAX_RMS = 200;
const MAX_TIMELINE_EVENTS = 1000;

let _state: TelemetryState = {
  sessionId: 'abc-12345',
  startTime: Date.now(),
  traceCollapsed: false,
  selectedStage: 'audio-ingress',
  activeTab: 'live',
  filter: 'all',
  modal: null,
  recMode: null,
  recActive: false,
  sessions: [],
  sessionsLoading: false,
  formCatalog: [],
  formCatalogLoading: false,
  formDetail: null,
  status: null,
  transcript: [],
  insights: [],
  form: {},
  memory: { short_term: [], mid_term: [], long_term: [] },
  events: [],
  sttBuffer: null,
  rmsHistory: [],
  ingressLog: [],
  vuLevel: 0,
  file: null,
  fileUi: { status: 'ready', statusText: 'ready', pct: 0, now: 0, chunks: 0 },
  throughput: { audio: [], transcript: [], insight: [], form: [] },
  timelineEvents: [],
  timelineZoom: 300,
  wsOpen: false,
  formConflicts: [],
  inspectorTick: 0,
  toast: null,
};

type Listener = (state: TelemetryState) => void;
const _listeners = new Set<Listener>();

export function getState(): TelemetryState {
  return _state;
}

function setState(patch: Partial<TelemetryState> | ((s: TelemetryState) => Partial<TelemetryState>)) {
  const next = typeof patch === 'function' ? patch(_state) : patch;
  _state = { ..._state, ...next };
  _listeners.forEach((l) => l(_state));
}

export function subscribe(listener: Listener): () => void {
  _listeners.add(listener);
  return () => _listeners.delete(listener);
}

// React hook for selecting a slice of state.
export function useStore<T>(selector: (s: TelemetryState) => T): T {
  const [value, setValue] = useState<T>(() => selector(_state));
  const selectorRef = useRef(selector);
  selectorRef.current = selector;
  useEffect(() => {
    return subscribe((s) => {
      const next = selectorRef.current(s);
      // useState doesn't allow comparison without setState callback
      setValue((prev) => (Object.is(prev, next) ? prev : next));
    });
  }, []);
  return value;
}

// ──────────────────────────────────────────────────────────────
// Mutators
// ──────────────────────────────────────────────────────────────

export function setSessionId(id: string) {
  setState({ sessionId: id });
}

export function setSelectedStage(stage: string) {
  setState({ selectedStage: stage });
}

export function setActiveTab(tab: TelemetryState['activeTab']) {
  setState({ activeTab: tab });
}

export function setTraceCollapsed(v: boolean) {
  setState({ traceCollapsed: v });
}

export function setRecMode(mode: RecMode) {
  setState({ recMode: mode, recActive: mode != null });
}

export function setSessions(list: SessionSummary[]) {
  setState({ sessions: list });
}

export function setSessionsLoading(loading: boolean) {
  setState({ sessionsLoading: loading });
}

export function setFormCatalog(forms: FormSummary[]) {
  setState({ formCatalog: forms, formCatalogLoading: false });
}

export function setFormCatalogLoading(loading: boolean) {
  setState({ formCatalogLoading: loading });
}

export function setFormDetail(detail: FormDetail | null) {
  setState({ formDetail: detail });
}

/**
 * Clear the per-session live data (transcript, insights, form, memory,
 * trace events, STT buffer). Called when switching sessions so the old
 * session's data doesn't bleed into the new one before the history
 * replay lands.
 */
export function clearSessionData() {
  setState({
    transcript: [],
    insights: [],
    form: {},
    memory: { short_term: [], mid_term: [], long_term: [] },
    events: [],
    timelineEvents: [],
    sttBuffer: null,
    formDetail: null,
    formConflicts: [],
  });
}

export function setStatus(status: ServiceStatus) {
  setState({ status });
}

export function setWsOpen(open: boolean) {
  setState({ wsOpen: open });
}

export function pushTranscript(seg: TranscriptSegment) {
  setState((s) => {
    const next = [...s.transcript, seg];
    if (next.length > MAX_TRANSCRIPT) next.shift();
    return { transcript: next };
  });
}

export function pushInsight(ins: CopilotInsight) {
  setState((s) => {
    const next = [...s.insights, ins];
    if (next.length > MAX_INSIGHTS) next.shift();
    return { insights: next };
  });
}

export function updateForm(fields: Record<string, string>) {
  setState((s) => ({ form: { ...s.form, ...fields } }));
}

export function setMemory(mem: MemorySnapshot) {
  setState({ memory: mem });
}

export function logEvent(ev: {
  type: EventType;
  stage: string;
  msg: string;
  payload?: any;
  correlation_id?: string;
}) {
  const event: TraceEvent = {
    id: shortId(),
    ts: Date.now(),
    type: ev.type,
    stage: ev.stage,
    msg: ev.msg,
    correlation_id: ev.correlation_id ?? ev.payload?.correlation_id ?? undefined,
    payload: ev.payload ?? null,
  };
  setState((s) => {
    const events = [...s.events, event];
    if (events.length > MAX_EVENTS) events.shift();
    const timeline = [...s.timelineEvents, event];
    if (timeline.length > MAX_TIMELINE_EVENTS) timeline.shift();
    return { events, timelineEvents: timeline };
  });
  return event;
}

export function setSttBuffer(b: SttBufferPayload | null) {
  setState({ sttBuffer: b });
}

export function pushRms(v: number) {
  const now = performance.now();
  setState((s) => {
    const rmsHistory = [...s.rmsHistory, { t: now, v }];
    if (rmsHistory.length > MAX_RMS) rmsHistory.shift();
    return { rmsHistory, vuLevel: Math.min(100, Math.round(v * 200)) };
  });
}

export function setVuLevel(v: number) {
  setState({ vuLevel: v });
}

export function clearRms() {
  setState({ rmsHistory: [], vuLevel: 0 });
}

export function pushIngressLog(entry: Omit<IngressLogEntry, 't'>) {
  setState((s) => {
    const next = [...s.ingressLog, { ...entry, t: Date.now() }];
    if (next.length > MAX_INGRESS) next.shift();
    return { ingressLog: next };
  });
}

export function pushFormConflict(ev: FormConflictEvent) {
  setState((s) => {
    const next = [ev, ...s.formConflicts].slice(0, 50);
    return { formConflicts: next };
  });
  // Also surface in the trace log.
  logEvent({
    type: 'conflict',
    stage: 'ex',
    msg: `${ev.field} · user=${shortVal(ev.value_user)} vs agent=${shortVal(ev.value_agent)}`,
    payload: ev,
  });
}

function shortVal(v: unknown): string {
  if (v == null) return '—';
  if (typeof v === 'string') return v.length > 40 ? v.slice(0, 40) + '…' : v;
  return JSON.stringify(v).slice(0, 40);
}

export function pushThroughput(key: keyof TelemetryState['throughput'], value: number) {
  setState((s) => {
    const series = s.throughput[key];
    const last = series[series.length - 1];
    const next = last == null ? value : value - last;
    series.push(Math.max(0, next));
    if (series.length > 60) series.shift();
    return { throughput: { ...s.throughput } };
  });
}

export function bumpInspectorTick() {
  setState((s) => ({ inspectorTick: s.inspectorTick + 1 }));
}

export function setTimelineZoom(z: number) {
  setState({ timelineZoom: z });
}

export function setFile(f: FilePlaybackState | null) {
  setState({ file: f });
}

export function setFileUi(patch: Partial<FileUiState>) {
  setState((s) => ({ fileUi: { ...s.fileUi, ...patch } }));
}

export function showToast(msg: string) {
  setState({ toast: { msg, id: shortId() } });
}

export function clearToast() {
  setState({ toast: null });
}

export function setFilter(f: string) {
  setState({ filter: f });
}

export function openTraceInspector(event: TraceEvent) {
  setState({ modal: { event } });
}

export function closeModal() {
  setState({ modal: null });
}

let _lastMemoryFetch = 0;
export async function refreshMemoryIfNeeded() {
  const now = Date.now();
  if (now - _lastMemoryFetch < 1500) return;
  _lastMemoryFetch = now;
  const sid = _state.sessionId;
  try {
    const r = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/memory`);
    if (!r.ok) return;
    const data = await r.json();
    setMemory({
      short_term: data.short_term || [],
      mid_term: data.mid_term || [],
      long_term: data.long_term || [],
    });
  } catch (e) {
    /* swallow */
  }
}
