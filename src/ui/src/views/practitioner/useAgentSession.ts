import { useCallback, useEffect, useState } from 'react';
import { useAgentClient } from '../../agent/useAgentClient';
import { useTranscripts } from '../../agent/useTranscripts';

export interface SessionSummary {
  session_id: string;
  form_type: string;
  status: string;
  created_at: string;
  last_event_at?: string | null;
  event_count?: number;
}

export type Phase = 'idle' | 'listening' | 'stopped' | 'complete';

/** localStorage key for the runtime backend URL override. */
export const BASE_URL_STORAGE_KEY = 'clinical_scribe_base_url';

/** Resolve the active backend URL: localStorage override > prop > empty (same-origin). */
export function resolveBaseUrl(propBaseUrl: string): string {
  if (typeof window !== 'undefined') {
    const stored = window.localStorage.getItem(BASE_URL_STORAGE_KEY);
    if (stored != null && stored !== '') return stored;
  }
  return propBaseUrl ?? '';
}

export function useAgentSession(baseUrl: string) {
  const [phase, setPhase] = useState<Phase>('idle');
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [formType, setFormType] = useState<string>('form.outpatient_exam');
  const [sessions, setSessions] = useState<SessionSummary[]>([]);

  const agent = useAgentClient(sessionId ?? '', baseUrl);
  const transcripts = useTranscripts(sessionId ?? '', baseUrl);

  useEffect(() => {
    if (sessionId) {
      void agent.connect()?.catch(() => {});
    }
    return () => agent.disconnect();
  }, [sessionId, agent.connect, agent.disconnect]);

  const refreshSessions = useCallback(async () => {
    const r = await fetch(`${baseUrl}/api/v1/sessions`);
    if (r.ok) {
      const data = await r.json();
      setSessions(data.sessions ?? []);
    }
  }, [baseUrl]);

  useEffect(() => {
    if (sessionId) refreshSessions();
  }, [sessionId, refreshSessions]);

  const startNew = useCallback(async () => {
    const r = await fetch(`${baseUrl}/api/v1/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!r.ok) throw new Error(`mint failed: ${r.status}`);
    const cfg = await r.json();
    setSessionId(cfg.session_id);
    setFormType(cfg.form_type);
    setPhase('listening');
    refreshSessions();
  }, [baseUrl, refreshSessions]);

  const resume = useCallback((sid: string) => {
    setSessionId(sid);
    setPhase('listening');
  }, []);

  const stop = useCallback(() => {
    agent.disconnect();
    setPhase('stopped');
  }, [agent]);

  const exit = useCallback(() => {
    agent.disconnect();
    setSessionId(null);
    setPhase('idle');
    refreshSessions();
  }, [agent, refreshSessions]);

  return {
    phase, sessionId, formType, sessions,
    state: agent.state,
    segments: transcripts.segments,
    startNew, resume, stop, exit,
  };
}
