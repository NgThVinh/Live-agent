// Main stage — tabs + active pane.

import { StageTabs } from './StageTabs';
import { LivePane } from './LivePane';
import { TimelinePane } from './TimelinePane';
import { MemoryPane } from './MemoryPane';
import { FormPane } from './FormPane';
import { useStore } from '../hooks/useTelemetryStore';

export function MainStage() {
  const activeTab = useStore((s) => s.activeTab);

  return (
    <main className="main-stage" id="mainStage">
      <StageTabs />
      <div className="stage-body" id="stageBody">
        {activeTab === 'live' && <LivePane />}
        {activeTab === 'timeline' && <TimelinePane />}
        {activeTab === 'memory' && <MemoryPane />}
        {activeTab === 'form' && <FormPane />}
      </div>
    </main>
  );
}
