import { useAgentSession } from './useAgentSession';
import { SessionHeader } from './SessionHeader';
import { StartScreen } from './StartScreen';
import { FormView } from './FormView';
import { CaptionsView } from './CaptionsView';

interface Props { baseUrl: string }

export function PractitionerApp({ baseUrl }: Props) {
  const s = useAgentSession(baseUrl);

  if (s.phase === 'idle' || !s.sessionId) {
    return (
      <StartScreen
        sessions={s.sessions}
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
