// Main stage — tabs + active pane.

import { StageTabs } from './StageTabs';
import { LivePane } from './LivePane';
import { TimelinePane } from './TimelinePane';
import { MemoryPane } from './MemoryPane';
import { FormPane } from './FormPane';
import { ConflictPane } from './ConflictPane';
import { useStore } from '../hooks/useTelemetryStore';

export function MainStage() {
  const activeTab = useStore((s) => s.activeTab);
  const sessionId = useStore((s) => s.sessionId);

  return (
    <main className="main-stage" id="mainStage">
      <StageTabs />
      <div className="stage-body" id="stageBody">
        {activeTab === 'live' && <LivePane />}
        {activeTab === 'timeline' && <TimelinePane />}
        {activeTab === 'memory' && <MemoryPane />}
        {activeTab === 'form' && <FormPane sessionId={sessionId} />}
        {activeTab === 'conflicts' && <ConflictPane />}
      </div>
    </main>
  );
}
