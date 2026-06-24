import { useEffect, useRef, useState } from 'react';
import { AppState } from './AppState';
import { AGUIClient } from './AGUIClient';
import type { AppStateSnapshot } from './types';

/** React hook for the AG-UI SSE stream. */
export function useAgentClient(sessionId: string, baseUrl: string) {
  const clientRef = useRef<AGUIClient | null>(null);
  const [state, setState] = useState<AppState>(() => new AppState());

  useEffect(() => {
    if (!sessionId) return;
    const client = new AGUIClient(sessionId, baseUrl);
    clientRef.current = client;
    const off = client.on((_event, s) => {
      setState({ ...s, components: [...s.components] } as AppState);
    });
    return () => {
      off();
      client.disconnect();
    };
  }, [sessionId, baseUrl]);

  return {
    state,
    connect: (snapshot?: AppStateSnapshot) => clientRef.current?.connect(snapshot),
    disconnect: () => clientRef.current?.disconnect(),
  };
}