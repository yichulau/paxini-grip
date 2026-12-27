"use client";

import React, { useEffect, useRef } from "react";
import type { CalibratedFrameSample } from "@/lib/capture";

export interface LiveTactileCanvasProps {
  frame: CalibratedFrameSample | null;
  fingerNames: string[];
  /** Text drawn when no frames are arriving (already translated). */
  waitingText: string;
  /** Accessible description of the canvas (already translated). */
  ariaLabel: string;
}

const COLS = 10;
const FULL_SCALE_LSB = 25;

function heatColor(norm: number): string {
  // Dark blue -> cyan -> yellow -> red ramp (readable on the dark live background)
  const n = Math.max(0, Math.min(1, norm));
  const stops: Array<[number, [number, number, number]]> = [
    [0, [30, 41, 59]],
    [0.25, [14, 116, 189]],
    [0.5, [34, 197, 194]],
    [0.75, [250, 204, 21]],
    [1, [239, 68, 68]],
  ];
  for (let i = 1; i < stops.length; i++) {
    const [p1, c1] = stops[i];
    const [p0, c0] = stops[i - 1];
    if (n <= p1) {
      const f = (n - p0) / (p1 - p0);
      const c = c0.map((v, k) => Math.round(v + (c1[k] - v) * f));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return "rgb(239,68,68)";
}

/**
 * Live per-fingertip taxel pressure map (85 taxels per GEN4 fingertip).
 *
 * Rerun's web viewer needs an `.rrd` stream produced by the Rerun SDK or a gRPC
 * bridge, which a zero-backend Vercel page cannot provide; this lightweight 2D
 * canvas gives the worker immediate touch feedback instead. Desktop Worker Mode
 * keeps the full Rerun viewer.
 */
export function LiveTactileCanvas({ frame, fingerNames, waitingText, ariaLabel }: LiveTactileCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const nFingers = Math.max(1, fingerNames.length);
  const cssWidth = 640;
  const cssHeight = 190;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = typeof window !== "undefined" ? Math.min(2, window.devicePixelRatio || 1) : 1;
    if (canvas.width !== cssWidth * dpr) {
      canvas.width = cssWidth * dpr;
      canvas.height = cssHeight * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    if (!frame || fingerNames.length === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(waitingText, cssWidth / 2, cssHeight / 2);
      ctx.textAlign = "start";
      return;
    }

    const colW = cssWidth / nFingers;
    for (let fi = 0; fi < fingerNames.length; fi++) {
      const name = fingerNames[fi];
      const pts = frame.calibratedTaxelsLsb[name] ?? [];
      const rows = Math.max(1, Math.ceil(Math.max(pts.length, 85) / COLS));
      const gap = 2;
      const cell = Math.floor(Math.min((colW - 24) / COLS, (cssHeight - 34) / rows) - gap);
      const gridW = COLS * (cell + gap);
      const x0 = fi * colW + (colW - gridW) / 2;
      const y0 = 26;

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "600 12px system-ui, sans-serif";
      ctx.fillText(name, x0, 16);

      for (let i = 0; i < Math.max(pts.length, 85); i++) {
        const z = pts[i] ? Math.max(0, pts[i][2]) : 0;
        ctx.fillStyle = z > 0 ? heatColor(z / FULL_SCALE_LSB) : "#1e293b";
        const cx = x0 + (i % COLS) * (cell + gap);
        const cy = y0 + Math.floor(i / COLS) * (cell + gap);
        ctx.fillRect(cx, cy, cell, cell);
      }
    }
  }, [frame, fingerNames, nFingers, waitingText]);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={ariaLabel}
      style={{ width: "100%", aspectRatio: `${cssWidth} / ${cssHeight}` }}
    />
  );
}
