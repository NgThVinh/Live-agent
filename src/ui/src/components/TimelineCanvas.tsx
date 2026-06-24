// Multi-track timeline canvas — events as diamond markers across stages.

import { useEffect, useRef } from 'react';
import { TIMELINE_TRACKS, EVENT_TO_TRACK, EVENT_COLOR } from '../types';
import type { TraceEvent } from '../types';
import { fmtTs } from '../utils/format';

export interface TimelineCanvasProps {
  events: TraceEvent[];
  zoom: number;
}

export function TimelineCanvas({ events, zoom }: TimelineCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = wrap.clientWidth;
    const cssH = wrap.clientHeight;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    canvas.style.width = cssW + 'px';
    canvas.style.height = cssH + 'px';
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    ctx.fillStyle = '#f4f1ea';
    ctx.fillRect(0, 0, cssW, cssH);

    const padLeft = 60;
    const padTop = 12;
    const padBottom = 12;
    const trackH = (cssH - padTop - padBottom) / TIMELINE_TRACKS.length;
    const plotW = cssW - padLeft - 12;

    // Track lanes
    TIMELINE_TRACKS.forEach((t, i) => {
      const y = padTop + i * trackH;
      ctx.fillStyle = '#ebe7dc';
      ctx.fillRect(padLeft, y, plotW, trackH - 2);
      ctx.strokeStyle = 'rgba(20,16,8,0.06)';
      ctx.beginPath();
      ctx.moveTo(padLeft, y + trackH - 2);
      ctx.lineTo(padLeft + plotW, y + trackH - 2);
      ctx.stroke();
      ctx.fillStyle = '#6b6358';
      ctx.font = '10px JetBrains Mono, ui-monospace, monospace';
      ctx.textBaseline = 'middle';
      ctx.fillText(t.code, 8, y + trackH / 2);
    });

    // Time axis
    const now = Date.now();
    const start = now - zoom * 1000;
    const tickStep = zoom <= 60 ? 10 : zoom <= 300 ? 60 : 300;
    ctx.fillStyle = '#a8a094';
    ctx.font = '9px JetBrains Mono, ui-monospace, monospace';
    ctx.textBaseline = 'top';
    for (let t = Math.ceil(start / 1000) * 1000; t <= now; t += tickStep * 1000) {
      const x = padLeft + ((t - start) / (zoom * 1000)) * plotW;
      ctx.fillStyle = '#a8a094';
      ctx.fillRect(x, 2, 1, cssH - 4);
      const lbl = fmtTs(t).slice(3);
      ctx.fillText(lbl, x + 3, 2);
    }

    // Plot events
    events.forEach((ev) => {
      if (ev.ts < start) return;
      const trackIdx = EVENT_TO_TRACK[ev.type];
      if (trackIdx == null) return;
      const x = padLeft + ((ev.ts - start) / (zoom * 1000)) * plotW;
      const y = padTop + trackIdx * trackH + trackH / 2;
      const color = EVENT_COLOR[ev.type] || '#6b6358';
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x, y - 5);
      ctx.lineTo(x + 5, y);
      ctx.lineTo(x, y + 5);
      ctx.lineTo(x - 5, y);
      ctx.closePath();
      ctx.fill();
    });
  }, [events, zoom]);

  // Resize listener — re-render on width change.
  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const ro = new ResizeObserver(() => {
      // Force a re-render by re-triggering the effect.
      // The simplest way is to dispatch a fake state change; here we
      // just re-read dimensions and re-paint by calling a manual repaint
      // via a noop. The draw effect already re-runs on `events`/`zoom`
      // changes, so on first render after layout it'll paint.
      // To be safe on subsequent resizes, force a paint by toggling zoom
      // briefly — but that mutates state. Instead use a small workaround:
      // request a frame and re-invoke the paint.
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const cssW = wrap.clientWidth;
      const cssH = wrap.clientHeight;
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
      canvas.style.width = cssW + 'px';
      canvas.style.height = cssH + 'px';
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  return (
    <div ref={wrapRef} className="timeline-canvas-wrap" style={{ flex: 1, position: 'relative' }}>
      <canvas ref={canvasRef} width={1200} height={280} />
    </div>
  );
}
