// Tab list for the main stage — switches between Live / Timeline / Memory / Form.

import { useStore, setActiveTab, refreshMemoryIfNeeded } from '../hooks/useTelemetryStore';

export function StageTabs() {
  const activeTab = useStore((s) => s.activeTab);
  const liveCount = useStore((s) => s.transcript.length);
  const memoryCount = useStore((s) => s.memory.short_term.length);
  const conflictCount = useStore((s) => s.formConflicts.length);

  return (
    <div className="stage-tabs" role="tablist">
      <div
        className={`stage-tab ${activeTab === 'live' ? 'active' : ''}`}
        data-tab="live"
        onClick={() => setActiveTab('live')}
      >
        live <span className="count">({liveCount})</span>
      </div>
      <div
        className={`stage-tab ${activeTab === 'timeline' ? 'active' : ''}`}
        data-tab="timeline"
        onClick={() => setActiveTab('timeline')}
      >
        timeline
      </div>
      <div
        className={`stage-tab ${activeTab === 'memory' ? 'active' : ''}`}
        data-tab="memory"
        onClick={() => {
          setActiveTab('memory');
          refreshMemoryIfNeeded();
        }}
      >
        memory <span className="count">({memoryCount})</span>
      </div>
      <div
        className={`stage-tab ${activeTab === 'form' ? 'active' : ''}`}
        data-tab="form"
        onClick={() => setActiveTab('form')}
      >
        form
      </div>
      <div
        className={`stage-tab ${activeTab === 'conflicts' ? 'active' : ''}`}
        data-tab="conflicts"
        onClick={() => setActiveTab('conflicts')}
      >
        conflicts <span className="count">({conflictCount})</span>
      </div>
    </div>
  );
}
