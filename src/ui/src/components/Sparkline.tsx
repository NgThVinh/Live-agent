// Sparkline canvas renderer. Drawn on a 2D canvas, normalized 0..1.

import { useEffect, useRef } from 'react';
import { hexToCanvasAlpha } from '../utils/format';

export interface SparklineProps {
  values: number[];
  color: string;
  height?: number;
  className?: string;
  maxOverride?: number;
}

export function Sparkline({ values, color, height = 20, className, maxOverride }: SparklineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const dpr = window.devicePixelRatio || 1;
    // Read CSS dimensions; if not yet laid out, use the attribute width/height.
    const cssW = canvas.clientWidth || canvas.width;
    const cssH = canvas.clientHeight || canvas.height;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    if (!values || values.length === 0) {
      ctx.strokeStyle = 'rgba(20,16,8,0.08)';
      ctx.beginPath();
      ctx.moveTo(0, cssH / 2);
      ctx.lineTo(cssW, cssH / 2);
      ctx.stroke();
      return;
    }

    const max = maxOverride ?? Math.max(...values, 0.001);
    const step = cssW / Math.max(values.length - 1, 1);

    // Filled area
    const grad = ctx.createLinearGradient(0, 0, 0, cssH);
    grad.addColorStop(0, hexToCanvasAlpha(color, 0.35));
    grad.addColorStop(1, hexToCanvasAlpha(color, 0));
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, cssH);
    values.forEach((v, i) => {
      const y = cssH - (v / max) * cssH * 0.9 - cssH * 0.05;
      ctx.lineTo(i * step, y);
    });
    ctx.lineTo(cssW, cssH);
    ctx.closePath();
    ctx.fill();

    // Stroke
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    values.forEach((v, i) => {
      const y = cssH - (v / max) * cssH * 0.9 - cssH * 0.05;
      if (i === 0) ctx.moveTo(i * step, y);
      else ctx.lineTo(i * step, y);
    });
    ctx.stroke();
  }, [values, color, maxOverride]);

  return (
    <canvas
      ref={canvasRef}
      width={120}
      height={height}
      className={className}
      style={{ display: 'block' }}
    />
  );
}
