import { useEffect, useRef, useState } from 'react';
import type { TranscriptSegment } from '../types';

/** React hook for the transcripts WebSocket. */
export function useTranscripts(sessionId: string, baseUrl: string) {
  const wsRef = useRef<WebSocket | null>(null);
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);

  useEffect(() => {
    if (!sessionId) return;
    const wsUrl = baseUrl.replace(/^http/, 'ws') + `/api/v1/sessions/${sessionId}/transcripts`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onmessage = (ev) => {
      try {
        const env = JSON.parse(ev.data);
        if (env.stream !== 'transcript') return;
        setSegments((prev) => [env.payload, ...prev].slice(0, 50));
      } catch {}
    };
    return () => ws.close();
  }, [sessionId, baseUrl]);

  return { segments };
}