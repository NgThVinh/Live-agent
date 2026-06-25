// Type definitions matching the FastAPI backend payloads.

export type RecMode = 'mic' | 'file' | 'synthetic' | null;

export type EventType =
  | 'partial'
  | 'final'
  | 'release'
  | 'insight'
  | 'form'
  | 'summary'
  | 'context'
  | 'crash'
  | 'audio'
  | 'egress'
  | 'conflict';

export interface TraceEvent {
  id: string;
  ts: number;
  type: EventType;
  stage: string;
  msg: string;
  correlation_id?: string;
  payload?: any;
}

export interface TranscriptSegment {
  session_id: string;
  speaker: string;
  text: string;
  start_ms?: number;
  end_ms?: number;
  produced_at?: number;
  confidence?: number;
}

export interface CopilotInsight {
  title?: string;
  body?: string;
  type?: string;
  urgency?: 'low' | 'medium' | 'high';
  rationale?: string;
  source?: { speaker?: string };
  correlation_id?: string;
}

export interface ServiceStatus {
  service?: {
    env?: string;
    uptime_s?: number;
  };
  workers?: {
    global?: Array<{ name: string; snapshot?: StageSnapshot }>;
    stt_sessions?: SttSession[];
  };
  livekit?: {
    url?: string;
    sessions?: LivekitSession[];
  };
}

export interface StageSnapshot {
  running?: boolean;
  last_activity_age_s?: number | null;
  counters?: Record<string, number>;
  extras?: Record<string, any>;
  crash_count?: number;
  last_crash_error?: string;
}

export interface SttSession {
  session_id: string;
  snapshot?: StageSnapshot;
  bridge?: {
    audio_frames_received?: number;
    room_connected?: boolean;
    recognize_stream_alive?: boolean;
    closed?: boolean;
  };
  ingress?: {
    chunks_received?: number;
    chunks_invalid?: number;
    ingest_clients?: number;
  };
  running?: boolean;
}

export interface LivekitSession extends SttSession {}

export interface SttBufferEntry {
  speaker: string;
  text_preview?: string;
  buffered_chars?: number;
  buffered_words?: number;
  start_ms?: number;
  end_ms?: number;
}

export interface SttBufferPayload {
  exists: boolean;
  entries?: SttBufferEntry[];
}

export interface MemorySnapshot {
  short_term: Array<{
    turn_index?: number;
    speaker?: string;
    text?: string;
  }>;
  mid_term: Array<{
    text?: string;
    covers_until_ms?: number;
  }>;
  long_term: Array<{
    title?: string;
    body?: string;
  }>;
}

export interface StageConfig {
  code: string;
  stage: string;
  label: string;
  sub: string;
  primary: string;
  sparklineColor: string;
}

export const STAGE_CONFIGS: StageConfig[] = [
  { code: 'AI', stage: 'audio-ingress', label: 'audio ingress',  sub: 'AI · upstream audio source',  primary: 'audio_chunks_received', sparklineColor: '#1565c0' },
  { code: 'ST', stage: 'stt',           label: 'speech → text',   sub: 'ST · speech-to-text engine',  primary: 'finals_received',        sparklineColor: '#4dabf7' },
  { code: 'GK', stage: 'gatekeeper',    label: 'gatekeeper',      sub: 'GK · semantic release filter', primary: 'releases_emitted',     sparklineColor: '#c47b00' },
  { code: 'CX', stage: 'context',       label: 'context',         sub: 'CX · short-term memory writer', primary: 'turns_appended',       sparklineColor: '#1a8754' },
  { code: 'CP', stage: 'copilot',       label: 'copilot',         sub: 'CP · Gemini insight generator', primary: 'insights_emitted',    sparklineColor: '#1a8754' },
  { code: 'EX', stage: 'extractor',     label: 'extractor',       sub: 'EX · Gemini form extractor',    primary: 'form_updates_emitted',sparklineColor: '#1565c0' },
  { code: 'SM', stage: 'summarizer',    label: 'summarizer',      sub: 'SM · mid-term summarizer',      primary: 'summaries_emitted',  sparklineColor: '#6b46c1' },
  { code: 'EG', stage: 'egress',        label: 'egress',          sub: 'EG · downstream WebSocket',     primary: 'frames_sent',        sparklineColor: '#6b6358' },
];

export const STALL_THRESHOLDS: Record<string, number> = {
  'audio-ingress': 30,
  'stt': 15,
  'gatekeeper': 30,
  'context': 30,
  'copilot': 30,
  'extractor': 30,
  'summarizer': 120,
  'egress': 15,
};

export const WORKER_TO_RAIL: Record<string, string> = {
  'context': 'context',
  'gatekeeper': 'gatekeeper',
  'copilot': 'copilot',
  'extractor': 'extractor',
  'summarization': 'summarizer',
};

export const FORM_FIELDS: Array<{ key: string; label: string; full?: boolean }> = [
  { key: 'chief_complaint', label: 'Chief complaint' },
  { key: 'hpi', label: 'HPI' },
  { key: 'ros', label: 'Review of systems', full: true },
  { key: 'pmh', label: 'Past medical history' },
  { key: 'medications', label: 'Medications' },
  { key: 'allergies', label: 'Allergies' },
  { key: 'family_history', label: 'Family history' },
  { key: 'assessment', label: 'Assessment', full: true },
  { key: 'plan', label: 'Plan', full: true },
];

export const TRACE_FILTERS: Array<{ key: string; label: string }> = [
  { key: 'all', label: 'all' },
  { key: 'final', label: 'final' },
  { key: 'release', label: 'release' },
  { key: 'insight', label: 'insight' },
  { key: 'form', label: 'form' },
  { key: 'summary', label: 'summary' },
  { key: 'crash', label: 'crash' },
];

export const TIMELINE_TRACKS = [
  { code: 'AI', label: 'audio-ingress', color: '#4dabf7' },
  { code: 'ST', label: 'stt',           color: '#d62828' },
  { code: 'GK', label: 'gatekeeper',    color: '#c47b00' },
  { code: 'CP', label: 'copilot',       color: '#1a8754' },
  { code: 'EX', label: 'extractor',     color: '#1565c0' },
  { code: 'SM', label: 'summarizer',    color: '#6b46c1' },
];

export const EVENT_TO_TRACK: Record<string, number> = {
  audio: 0,
  final: 1,
  release: 2,
  insight: 3,
  form: 4,
  summary: 5,
};

export const EVENT_COLOR: Record<string, string> = {
  audio: '#6b6358',
  final: '#d62828',
  release: '#c47b00',
  insight: '#1a8754',
  form: '#1565c0',
  summary: '#6b46c1',
  crash: '#d62828',
  context: '#6b6358',
  egress: '#6b6358',
};
