// Trace log — bottom strip with filterable event list.

import { useEffect, useRef } from 'react';
import { useStore, setTraceCollapsed, setFilter, openTraceInspector } from '../hooks/useTelemetryStore';
import { TRACE_FILTERS } from '../types';
import type { TraceEvent } from '../types';
import { fmtTs } from '../utils/format';

export function TraceLog() {
  const events = useStore((s) => s.events);
  const filter = useStore((s) => s.filter);
  const traceCollapsed = useStore((s) => s.traceCollapsed);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  // Auto-scroll on new events.
  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [events.length]);

  const filtered =
    filter === 'all' ? events : events.filter((e) => e.type === filter);

  return (
    <section className={`trace-log ${traceCollapsed ? 'collapsed' : ''}`} id="traceLog">
      <div className="trace-head">
        <span className="title">Trace</span>
        <div className="filters" id="traceFilters">
          {TRACE_FILTERS.map((f) => (
            <span
              key={f.key}
              className={`pill ${filter === f.key ? 'active' : ''}`}
              onClick={() => setFilter(f.key)}
            >
              {f.label}
            </span>
          ))}
        </div>
        <button
          className="trace-toggle"
          onClick={() => setTraceCollapsed(!traceCollapsed)}
        >
          {traceCollapsed ? '▴ expand' : '▾ collapse'}
        </button>
      </div>
      <div className="trace-body" id="traceBody" ref={bodyRef}>
        {filtered.length === 0 ? (
          <div style={{ padding: 20, textAlign: 'center', color: 'var(--text-dim)', fontSize: 11, fontStyle: 'italic', fontFamily: 'var(--font-display)' }}>
            trace is empty — start a session to capture events
          </div>
        ) : (
          filtered.map((e) => (
            <div
              key={e.id}
              className="trace-row"
              data-event-id={e.id}
              data-type={e.type}
              data-corr={e.correlation_id || ''}
              onClick={() => openTraceInspector(e)}
            >
              <span className="ts">{fmtTs(e.ts)}</span>
              <span className="stage">{e.stage}</span>
              <span className={`type ${e.type}`}>{e.type}</span>
              <span />
              <span className="msg" dangerouslySetInnerHTML={{ __html: e.msg }} />
            </div>
          ))
        )}
      </div>
    </section>
  );
}
