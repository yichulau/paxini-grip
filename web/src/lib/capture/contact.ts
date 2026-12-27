/**
 * Canonical GEN4 85-taxel fingertip contact detector, contact metrics,
 * and loading-phase-only crust crackle drop counter.
 *
 * Matches `paxini_grip/voxel_map.py::is_fingertip_contact`,
 * `paxini_grip/blind_classifier.py::_fallback_metrics_from_raw`, and
 * `paxini_grip/features.py::count_drops`.
 */

import { FORCE_SCALE_N } from "../protocol/constants";
import type { ForceTriple, TaxelLsbTriple } from "../protocol/codec";

export const FINGERTIP_AREA_M2 = 1.77e-4; // pi * (0.0075 m)^2 ≈ 1.77 cm²
export const DEFAULT_CONTACT_THRESHOLD_N = 0.35;
export const DEFAULT_CONTACT_THRESHOLD_LSB = 3;

export interface ContactDetectorOptions {
  thresholdN?: number;
  thresholdLsb?: number;
  holding?: boolean;
  relaxed?: boolean;
}

/**
 * Single canonical fingertip contact detector (1:1 port of
 * `paxini_grip.voxel_map.is_fingertip_contact`).
 */
export function isFingertipContact(
  fz: number,
  points: readonly TaxelLsbTriple[],
  options?: ContactDetectorOptions,
): boolean {
  const thresholdN = options?.thresholdN ?? DEFAULT_CONTACT_THRESHOLD_N;
  const thresholdLsb = options?.thresholdLsb ?? DEFAULT_CONTACT_THRESHOLD_LSB;
  const holding = options?.holding ?? false;
  const relaxed = options?.relaxed ?? false;

  if (fz < thresholdN) {
    return false;
  }

  let hot = 0;
  let anyActive = 0;
  let maxZ = 0;
  for (let i = 0; i < points.length; i++) {
    const v = Math.trunc(points[i][2]);
    if (v >= thresholdLsb) hot++;
    if (v >= 1) anyActive++;
    if (v > maxZ) maxZ = v;
  }

  if (relaxed) {
    return hot >= 1 || anyActive >= 4 || fz >= 0.7;
  }
  return hot >= 2 && maxZ >= thresholdLsb + (holding ? 0 : 1);
}

/**
 * Compute per-finger contact metrics `(area_mm2, peak_kpa, shear_n)` matching
 * `paxini_grip/blind_classifier.py::_fallback_metrics_from_raw`.
 */
export function computeContactMetrics(
  forceN: ForceTriple,
  points: readonly TaxelLsbTriple[],
): [number, number, number] {
  const nTaxSafe = Math.max(1, points.length);
  const areaPerTaxelMm2 = (FINGERTIP_AREA_M2 * 1e6) / nTaxSafe;
  const areaPerTaxelM2 = FINGERTIP_AREA_M2 / nTaxSafe;

  let activeCounts = 0;
  let maxTaxelFzN = 0;
  for (let i = 0; i < points.length; i++) {
    const zN = Math.max(0, points[i][2]) * FORCE_SCALE_N;
    if (zN > 0) activeCounts++;
    if (zN > maxTaxelFzN) maxTaxelFzN = zN;
  }

  const areaMm2 = activeCounts * areaPerTaxelMm2;
  const peakKpa = maxTaxelFzN / Math.max(areaPerTaxelM2, 1e-12) / 1000.0;
  const shearN = Math.hypot(forceN[0], forceN[1]);
  return [areaMm2, peakKpa, shearN];
}

/**
 * Count 91 Hz crust micro-fracture drops STRICTLY on the loading phase
 * `0..argmax(fz)` (never on the unloading ramp).
 */
export function countLoadingCrackleDrops(
  fzSeries: readonly number[],
  options?: { minDropN?: number; relFrac?: number },
): number {
  if (fzSeries.length < 3) return 0;
  let peakIdx = 0;
  let peakVal = fzSeries[0];
  for (let i = 1; i < fzSeries.length; i++) {
    if (fzSeries[i] > peakVal) {
      peakVal = fzSeries[i];
      peakIdx = i;
    }
  }
  if (peakIdx < 2 || peakVal <= 0.1) return 0;

  const minDrop = Math.max(
    options?.minDropN ?? 0.08,
    (options?.relFrac ?? 0.03) * peakVal,
  );

  let drops = 0;
  let runningPeak = fzSeries[0];
  let inDrop = false;
  for (let i = 1; i <= peakIdx; i++) {
    const v = fzSeries[i];
    if (v > runningPeak) {
      runningPeak = v;
      inDrop = false;
    } else if (!inDrop && runningPeak - v >= minDrop) {
      drops++;
      inDrop = true;
      runningPeak = v;
    }
  }
  return drops;
}
