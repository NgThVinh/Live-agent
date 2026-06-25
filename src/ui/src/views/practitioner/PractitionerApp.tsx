import { useCallback, useState } from 'react';
import { resolveBaseUrl, useAgentSession, BASE_URL_STORAGE_KEY } from './useAgentSession';
import { SessionHeader } from './SessionHeader';
import { StartScreen } from './StartScreen';
import { FormView } from './FormView';
import { CaptionsView } from './CaptionsView';

interface Props { baseUrl: string }

export function PractitionerApp({ baseUrl: propBaseUrl }: Props) {
  // Resolve the active URL: localStorage override > prop > '' (same-origin).
  // Owner is PractitionerApp so StartScreen can edit it and the resolved
  // value flows into the listening view too.
  const [baseUrl, setBaseUrlState] = useState<string>(() => resolveBaseUrl(propBaseUrl));

  const setBaseUrl = useCallback((next: string) => {
    const trimmed = next.trim();
    if (trimmed === '') {
      window.localStorage.removeItem(BASE_URL_STORAGE_KEY);
    } else {
      window.localStorage.setItem(BASE_URL_STORAGE_KEY, trimmed);
    }
    setBaseUrlState(resolveBaseUrl(propBaseUrl));
  }, [propBaseUrl]);

  const s = useAgentSession(baseUrl);

  if (s.phase === 'idle' || !s.sessionId) {
    return (
      <StartScreen
        sessions={s.sessions}
        baseUrl={baseUrl}
        onBaseUrlChange={setBaseUrl}
        onStartNew={s.startNew}
        onResume={s.resume}
      />
    );
  }

  const form = s.state.getForm();

  return (
    <div>
      <SessionHeader
        sessionId={s.sessionId}
        formType={s.formType}
        status={s.phase}
        onStop={s.stop}
        onNew={s.exit}
      />
      <FormView form={form} />
      <CaptionsView segments={s.segments} />
    </div>
  );
}
