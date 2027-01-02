/**
 * 3D curved fingertip dome coordinates, outward normals, and pressure colormap
 * matching `paxini_grip/rerun_ui.py` (`resolve_surface_coords`,
 * `compute_dome_normals`, `pressure_colors`, `log_finger_frame`).
 */

import type { TaxelLsbTriple } from "../protocol/codec";

export interface DomeGeometry {
  /** Number of taxels (85 for GEN4 DP-S2015-Elite, 52 for GEN3). */
  count: number;
  /** Flat `[x0, y0, z0, ...]` positions in mm on a curved fingertip dome. */
  positions: Float32Array;
  /** Flat `[nx0, ny0, nz0, ...]` unit outward normals from dome centroid. */
  normals: Float32Array;
}

const GOLDEN_ANGLE = Math.PI * (3.0 - Math.sqrt(5.0));

/**
 * Generate a 3D curved fingertip dome matching PaXini DP-S2015-Elite (15 mm
 * diameter, 85 taxels for GEN4 or 52 for GEN3).
 *
 * Uses the same Fibonacci disc layout as `paxini_grip/registry.py` lifted onto
 * a smooth hemispherical fingertip dome so 3D rotation and radial force arrows
 * match desktop `paxini_grip/rerun_ui.py`.
 */
export function buildFingertipDomeGeometry(
  nTaxels = 85,
  nominalDiameterMm = 15,
): DomeGeometry {
  const count = Math.max(1, Math.floor(nTaxels));
  const radius = nominalDiameterMm / 2.0;
  const domeHeightMm = 4.2;

  const positions = new Float32Array(count * 3);
  let sumX = 0;
  let sumY = 0;
  let minZ = Number.POSITIVE_INFINITY;

  for (let i = 0; i < count; i++) {
    const idx = i + 0.5;
    const normR = Math.sqrt(idx / count);
    const r = radius * normR;
    const theta = idx * GOLDEN_ANGLE;
    const x = r * Math.cos(theta);
    const y = r * Math.sin(theta);
    // Smooth dome curvature: apex at center (z = domeHeightMm), curving gently down at rim
    const z = domeHeightMm * Math.sqrt(Math.max(0, 1.0 - 0.85 * normR * normR));
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
    sumX += x;
    sumY += y;
    if (z < minZ) minZ = z;
  }

  // Outward radial normals matching `paxini_grip/rerun_ui.py::compute_dome_normals`
  const cx = sumX / count;
  const cy = sumY / count;
  const cz = minZ - 4.0;
  const normals = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const vx = positions[i * 3] - cx;
    const vy = positions[i * 3 + 1] - cy;
    const vz = positions[i * 3 + 2] - cz;
    const len = Math.hypot(vx, vy, vz);
    if (len > 1e-6) {
      normals[i * 3] = vx / len;
      normals[i * 3 + 1] = vy / len;
      normals[i * 3 + 2] = vz / len;
    } else {
      normals[i * 3] = 0;
      normals[i * 3 + 1] = 0;
      normals[i * 3 + 2] = 1;
    }
  }

  return { count, positions, normals };
}

/**
 * Teal (idle) -> bright cyan -> yellow/amber -> coral-red industrial pressure ramp.
 * Exact port of `paxini_grip/rerun_ui.py::pressure_colors`.
 */
export function pressureColorRgb(
  fzLsb: number,
  fzFull = 25.0,
): [number, number, number] {
  if (fzLsb <= 0) {
    return [46, 128, 132];
  }
  const t = Math.max(0, Math.min(1, fzLsb / Math.max(1.0, fzFull)));
  if (t <= 0.5) {
    const s = t * 2.0;
    return [
      Math.round(68 + (245 - 68) * s),
      Math.round(206 + (196 - 206) * s),
      Math.round(188 + (81 - 188) * s),
    ];
  }
  const s = (t - 0.5) * 2.0;
  return [
    Math.round(245 + (242 - 245) * s),
    Math.round(196 + (78 - 196) * s),
    Math.round(81 + (72 - 81) * s),
  ];
}

export interface FingerVisualPayload {
  slug: string;
  fz_n: number;
  shear_n: number;
  area_mm2: number;
  positions: number[];
  colors: number[];
  radii: number[];
  arrow_origins: number[];
  arrow_vectors: number[];
  arrow_colors: number[];
}

/**
 * Build per-finger 3D taxel cloud + outward radial force/shear arrows for RRD encoding.
 * Matches `paxini_grip/rerun_ui.py::log_finger_frame`.
 */
export function buildFingerVisualPayload(params: {
  slug: string;
  dome: DomeGeometry;
  fzN: number;
  shearN: number;
  areaMm2: number;
  taxelsLsb: readonly TaxelLsbTriple[];
  showArrows?: boolean;
}): FingerVisualPayload {
  const { slug, dome, fzN, shearN, areaMm2, taxelsLsb } = params;
  const showArrows = params.showArrows ?? true;
  const n = Math.min(dome.count, taxelsLsb.length > 0 ? taxelsLsb.length : dome.count);

  const positions: number[] = new Array(n * 3);
  const colors: number[] = new Array(n * 3);
  const radii: number[] = new Array(n);
  const arrowOrigins: number[] = [];
  const arrowVectors: number[] = [];
  const arrowColors: number[] = [];

  for (let i = 0; i < n; i++) {
    const px = dome.positions[i * 3];
    const py = dome.positions[i * 3 + 1];
    const pz = dome.positions[i * 3 + 2];
    positions[i * 3] = px;
    positions[i * 3 + 1] = py;
    positions[i * 3 + 2] = pz;

    const pt = taxelsLsb[i];
    const fx = pt ? pt[0] : 0;
    const fy = pt ? pt[1] : 0;
    const fz = pt ? Math.max(0, pt[2]) : 0;
    const [r, g, b] = pressureColorRgb(fz);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
    radii[i] = 0.32 + Math.min(0.95, Math.max(0, fz * 0.035));

    if (showArrows && fz > 0) {
      const mag = Math.max(0.6, Math.min(7.0, fz * 0.28));
      const nx = dome.normals[i * 3];
      const ny = dome.normals[i * 3 + 1];
      const nz = dome.normals[i * 3 + 2];
      arrowOrigins.push(px, py, pz);
      arrowVectors.push(nx * mag + fx * 0.14, ny * mag + fy * 0.14, nz * mag);
      arrowColors.push(r, g, b);
    }
  }

  return {
    slug,
    fz_n: Number.isFinite(fzN) ? fzN : 0,
    shear_n: Number.isFinite(shearN) ? shearN : 0,
    area_mm2: Number.isFinite(areaMm2) ? areaMm2 : 0,
    positions,
    colors,
    radii,
    arrow_origins: arrowOrigins,
    arrow_vectors: arrowVectors,
    arrow_colors: arrowColors,
  };
}

/** Stable entity slug matching `paxini_grip/rerun_ui.py` (`name.lower().replace("-", "_")`). */
export function fingerSlug(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "finger";
}

/** Palette matching `paxini_grip/rerun_ui.py::WorkerRerunHud.set_fingers`. */
export const FINGER_SERIES_PALETTE: readonly [number, number, number][] = [
  [68, 206, 188],
  [245, 180, 72],
  [120, 175, 255],
  [242, 102, 102],
];
