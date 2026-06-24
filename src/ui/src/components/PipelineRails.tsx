// Left rail — per-stage status cards with sparklines. Click to select
// a stage and update the probe inspector.

import { useEffect, useRef, useState } from 'react';
import { Sparkline } from './Sparkline';
import {
  useStore,
  setSelectedStage,
} from '../hooks/useTelemetryStore';
import { STAGE_CONFIGS, STALL_THRESHOLDS } from '../types';
import type { StageSnapshot, ServiceStatus } from '../types';
import { fmtAge } from '../utils/format';

function aggregateLivekitSnapshots(sessions: any[] = []) {
  const counters: Record<string, number> = {
    finals_received: 0,
    partials_received: 0,
    turns_emitted: 0,
    audio_frames_received: 0,
    recognize_stream_alive: 0,
  };
  let running = false;
  sessions.forEach((s) => {
    const br = s.bridge || {};
    counters.audio_frames_received += br.audio_frames_received || 0;
    if (br.recognize_stream_alive) {
      counters.recognize_stream_alive += 1;
      running = true;
    }
  });
  return {
    last_activity_age_s: counters.audio_frames_received > 0 ? 0 : null,
    counters,
    extras: { sessions: sessions.length },
    crash_count: 0,
    running,
  };
}

function aggregateSttSnapshots(sttSessions: any[] = []) {
  const counters: Record<string, number> = { finals_received: 0, partials_received: 0, turns_emitted: 0 };
  let lastAge: number | null = null;
  let running = false;
  sttSessions.forEach((s) => {
    if (s.snapshot?.counters) {
      Object.entries(s.snapshot.counters).forEach(([k, v]) => {
        if (typeof v === 'number') counters[k] = (counters[k] || 0) + v;
      });
    }
    if (s.snapshot?.last_activity_age_s != null) {
      if (lastAge == null || s.snapshot.last_activity_age_s < lastAge) {
        lastAge = s.snapshot.last_activity_age_s;
      }
    }
    if (s.running) running = true;
  });
  return { last_activity_age_s: lastAge, counters, extras: {}, running, crash_count: 0 };
}

function buildStageSnapshots(status: ServiceStatus | null, wsOpen: boolean) {
  if (!status) return {} as Record<string, StageSnapshot>;

  const global: Record<string, any> = {};
  (status.workers?.global || []).forEach((w) => { global[w.name] = w; });

  const livekitSessions = status.livekit?.sessions || [];
  let totalFrames = 0;
  let activeBridges = 0;
  let latestIngressActivity: number | null = null;
  livekitSessions.forEach((s) => {
    const br = s.bridge || {};
    totalFrames += br.audio_frames_received || 0;
    if (br.room_connected) activeBridges += 1;
    if ((br.audio_frames_received || 0) > 0 && latestIngressActivity == null) {
      latestIngressActivity = 0;
    }
  });

  const aiSnapshot: StageSnapshot = {
    last_activity_age_s: latestIngressActivity,
    counters: {
      audio_chunks_received: totalFrames,
      audio_chunks_invalid: 0,
      ingest_clients: activeBridges,
    },
    extras: { sessions: livekitSessions.length, livekit_url: status.livekit?.url || '' },
    crash_count: 0,
    running: activeBridges > 0,
  };

  const stSnapshot = aggregateLivekitSnapshots(livekitSessions);

  return {
    'audio-ingress': aiSnapshot,
    stt: stSnapshot,
    gatekeeper: global.gatekeeper?.snapshot,
    context: global.context?.snapshot,
    copilot: global.copilot?.snapshot,
    extractor: global.extractor?.snapshot,
    summarizer: global.summarization?.snapshot,
    egress: { last_activity_age_s: 0, counters: { frames_sent: 0 }, extras: {}, running: wsOpen, crash_count: 0 },
  };
}

interface RailRowProps {
  stageKey: string;
  code: string;
  label: string;
  primaryKey: string;
  color: string;
  series: number[];
  snapshot: StageSnapshot | undefined;
  selected: boolean;
  onClick: () => void;
}

function RailRow({ code, label, primaryKey, color, series, snapshot, selected, onClick }: RailRowProps) {
  const isRunning = !!snapshot?.running;
  const isStalled =
    isRunning &&
    snapshot?.last_activity_age_s != null &&
    snapshot.last_activity_age_s > (STALL_THRESHOLDS[code === 'AI' ? 'audio-ingress' : code === 'ST' ? 'stt' : code === 'GK' ? 'gatekeeper' : code === 'CX' ? 'context' : code === 'CP' ? 'copilot' : code === 'EX' ? 'extractor' : code === 'SM' ? 'summarizer' : 'egress'] || 60);
  const crashed = (snapshot?.crash_count || 0) > 0;
  const primaryCount = (snapshot?.counters?.[primaryKey]) || 0;

  let ledClass = '';
  if (crashed) ledClass = 'red';
  else if (isStalled) ledClass = 'amber';
  else if (isRunning) ledClass = 'green';
  else if (snapshot?.last_activity_age_s != null && snapshot.last_activity_age_s < 5) ledClass = 'blue';

  const lastText = crashed
    ? 'crashed ' + snapshot?.crash_count + '×'
    : fmtAge(snapshot?.last_activity_age_s ?? null);

  return (
    <div
      className={`rail ${selected ? 'selected' : ''} ${isStalled ? 'stalled' : ''}`}
      onClick={onClick}
    >
      <div className="rail-code">
        <span className={`led ${ledClass}`} />
        <span className="code">{code}</span>
      </div>
      <div className="rail-body">
        <div className="rail-name">{label}</div>
        <Sparkline values={series} color={color} height={22} className="rail-canvas" />
        <div className="rail-counters">
          <span className="num">{primaryCount}</span> {primaryKey.replace(/_/g, ' ')}
        </div>
        <div className="rail-last">{lastText}</div>
      </div>
    </div>
  );
}

export function PipelineRails() {
  const status = useStore((s) => s.status);
  const selectedStage = useStore((s) => s.selectedStage);
  const wsOpen = useStore((s) => s.wsOpen);

  const stageMap = buildStageSnapshots(status, wsOpen);
  const seriesRef = useRef<Record<string, number[]>>({});
  // Force a refresh tick so the sparklines re-render with new data.
  const [, force] = useState(0);
  useEffect(() => {
    const id = setInterval(() => force((x) => x + 1), 1000);
    return () => clearInterval(id);
  }, []);

  // Append a fresh "freshness ratio" data point per stage.
  Object.entries(stageMap).forEach(([stage, snap]) => {
    if (!snap) return;
    const series = seriesRef.current[stage] || (seriesRef.current[stage] = []);
    const expected = STALL_THRESHOLDS[stage] || 30;
    const ratio = expected ? Math.max(0, 1 - (snap.last_activity_age_s || expected) / expected) : 0;
    series.push(ratio);
    if (series.length > 60) series.shift();
  });

  return (
    <aside className="pipeline-rails" id="pipelineRails">
      {STAGE_CONFIGS.map((cfg) => {
        const stageKey: string = cfg.stage === 'audio-ingress' ? 'audio-ingress' : cfg.stage === 'egress' ? 'egress' : cfg.stage;
        return (
          <RailRow
            key={cfg.stage}
            stageKey={stageKey}
            code={cfg.code}
            label={cfg.label}
            primaryKey={cfg.primary}
            color={cfg.sparklineColor}
            series={seriesRef.current[stageKey] || []}
            snapshot={(stageMap as Record<string, StageSnapshot | undefined>)[stageKey]}
            selected={selectedStage === stageKey}
            onClick={() => setSelectedStage(stageKey)}
          />
        );
      })}
    </aside>
  );
}

// Expose for the probe inspector.
export { buildStageSnapshots, aggregateSttSnapshots };
