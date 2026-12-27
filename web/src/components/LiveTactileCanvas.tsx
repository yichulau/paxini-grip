"use client";

import React, { useEffect, useRef } from "react";
import type { CalibratedFrameSample } from "@/lib/capture";
import { computeContactMetrics } from "@/lib/capture";

export interface LiveTactileCanvasProps {
  frame: CalibratedFrameSample | null;
  fingerNames: string[];
  measuredHz: number;
}

/**
 * Minimal live tactile 85-taxel heatmap & 3-axis force readout canvas.
 *
 * Note: Rerun's browser viewer (`@rerun-io/web-viewer`) expects streaming `.rrd`
 * chunks from a Rust/Python SDK or gRPC/WS bridge rather than direct zero-backend
 * browser JS pushes. This lightweight 2D canvas gives zero-latency 91 Hz visual
 * feedback on Vercel Hobby without any extra services, and exposes clean props for
 * Phase 2 UX styling.
 */
export function LiveTactileCanvas({
  frame,
  fingerNames,
  measuredHz,
}: LiveTactileCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    if (!frame || fingerNames.length === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px monospace";
      ctx.fillText("Waiting for GEN4 tactile frames...", 16, h / 2);
      return;
    }

    const colW = Math.floor(w / fingerNames.length);
    for (let fIdx = 0; fIdx < fingerNames.length; fIdx++) {
      const name = fingerNames[fIdx];
      const f = frame.calibratedForcesN[name] ?? [0, 0, 0];
      const pts = frame.calibratedTaxelsLsb[name] ?? [];
      const [area, kpa, shear] = computeContactMetrics(f, pts);

      const x0 = fIdx * colW;
      ctx.strokeStyle = "#334155";
      ctx.strokeRect(x0 + 4, 4, colW - 8, h - 8);

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 12px monospace";
      ctx.fillText(name, x0 + 12, 22);

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px monospace";
      ctx.fillText(
        `Fz:${f[2].toFixed(1)}N  Fxy:${shear.toFixed(1)}N`,
        x0 + 12,
        38,
      );
      ctx.fillText(
        `Area:${area.toFixed(0)}mm²  Peak:${kpa.toFixed(0)}kPa`,
        x0 + 12,
        52,
      );

      // Draw 85-taxel grid (10 cols x 9 rows)
      const cols = 10;
      const cell = Math.min(14, Math.floor((colW - 28) / cols));
      const gx0 = x0 + 12;
      const gy0 = 64;
      for (let i = 0; i < pts.length; i++) {
        const z = Math.max(0, pts[i][2]);
        const norm = Math.min(1, z / 25);
        const r = Math.round(30 + norm * 225);
        const g = Math.round(41 + (1 - Math.abs(norm - 0.5) * 2) * 180);
        const b = Math.round(59 + (1 - norm) * 140);
        ctx.fillStyle = z > 0 ? `rgb(${r},${g},${b})` : "#1e293b";
        const cx = gx0 + (i % cols) * (cell + 2);
        const cy = gy0 + Math.floor(i / cols) * (cell + 2);
        ctx.fillRect(cx, cy, cell, cell);
      }
    }

    ctx.fillStyle = "#38bdf8";
    ctx.font = "11px monospace";
    ctx.fillText(`${measuredHz.toFixed(1)} Hz`, w - 70, 20);
  }, [frame, fingerNames, measuredHz]);

  return (
    <canvas
      ref={canvasRef}
      width={560}
      height={220}
      style={{
        width: "100%",
        maxWidth: 560,
        borderRadius: 6,
        border: "1px solid #334155",
      }}
    />
  );
}
