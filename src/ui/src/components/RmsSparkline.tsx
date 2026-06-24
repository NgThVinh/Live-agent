// RMS sparkline — draws a rolling 10s window of mic RMS with a 0.25 threshold guide.

import { useEffect, useRef } from 'react';
import type { RmsPoint } from '../hooks/useTelemetryStore';

export interface RmsSparklineProps {
  series: RmsPoint[];
  height?: number;
  peakLabel?: string;
  className?: string;
}

export function RmsSparkline({ series, height = 36, className }: RmsSparklineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.width;
    const h = canvas.clientHeight || height;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (series.length < 2) {
      ctx.fillStyle = '#a8a094';
      ctx.font = '10px JetBrains Mono, ui-monospace, monospace';
      ctx.fillText('awaiting mic…', 8, h / 2 + 4);
      return;
    }

    const now = performance.now();
    const win = 10000;
    const xFor = (t: number) => ((now - t) / win) * w; // 0 = rightmost, w = oldest
    const yFor = (v: number) => h - Math.min(1, v * 4) * (h - 4) - 2;

    // Threshold guide at 0.25 RMS
    ctx.strokeStyle = 'rgba(168,160,148,0.35)';
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, yFor(0.25));
    ctx.lineTo(w, yFor(0.25));
    ctx.stroke();
    ctx.setLineDash([]);

    // Filled area
    ctx.beginPath();
    ctx.moveTo(w, h);
    series.forEach((p) => ctx.lineTo(xFor(p.t), yFor(p.v)));
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = 'rgba(214,40,40,0.18)';
    ctx.fill();

    // Stroke
    ctx.beginPath();
    series.forEach((p, i) => {
      const x = xFor(p.t);
      const y = yFor(p.v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#d62828';
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }, [series, height]);

  return (
    <canvas
      ref={canvasRef}
      width={320}
      height={height}
      className={className}
      style={{ display: 'block', width: '100%', height }}
    />
  );
}

export function rmsPeak(series: RmsPoint[]): RmsPoint | null {
  if (!series.length) return null;
  return series.reduce((m, p) => (p.v > m.v ? p : m), series[0]);
}
