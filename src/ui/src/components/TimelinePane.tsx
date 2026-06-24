// Timeline pane — multi-track canvas of events.

import { useEffect, useState } from 'react';
import { TimelineCanvas } from './TimelineCanvas';
import { useStore, setTimelineZoom, getState } from '../hooks/useTelemetryStore';

const ZOOM_LEVELS = [
  { key: 60, label: '60s' },
  { key: 300, label: '5m' },
  { key: 1800, label: '30m' },
];

export function TimelinePane() {
  const zoom = useStore((s) => s.timelineZoom);
  const events = useStore((s) => s.timelineEvents);
  const [, force] = useState(0);

  // Force a re-paint once per second to keep the time axis moving.
  useEffect(() => {
    const id = setInterval(() => force((x) => x + 1), 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="stage-pane active" data-pane="timeline">
      <div className="timeline-pane">
        <div className="timeline-toolbar">
          <div className="timeline-legend">
            <span className="leg"><span className="swatch" style={{ background: 'var(--red)' }} />ST final</span>
            <span className="leg"><span className="swatch" style={{ background: 'var(--amber)' }} />GK release</span>
            <span className="leg"><span className="swatch" style={{ background: 'var(--green)' }} />CP insight</span>
            <span className="leg"><span className="swatch" style={{ background: 'var(--blue)' }} />EX form</span>
            <span className="leg"><span className="swatch" style={{ background: 'var(--purple)' }} />SM summary</span>
          </div>
          <div style={{ flex: 1 }} />
          {ZOOM_LEVELS.map((z) => (
            <button
              key={z.key}
              className={`pill ${zoom === z.key ? 'active' : ''}`}
              onClick={() => setTimelineZoom(z.key)}
            >
              {z.label}
            </button>
          ))}
        </div>
        <TimelineCanvas events={events} zoom={zoom} />
      </div>
    </div>
  );
}
