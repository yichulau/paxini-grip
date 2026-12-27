/**
 * Safe zero/tare calibration manager for PaXini GEN4 web collector.
 *
 * HARD SAFETY INVARIANT (mirrors `paxini_grip/worker_hardware.py::SafeCalibrationManager`):
 * NEVER silently recalibrates while pressure is applied to an object. If any fingertip
 * is under load during calibration, calibration is explicitly refused and prior valid
 * offsets are preserved.
 */

import type { ForceTriple, HardwareFrameSample, TaxelLsbTriple } from "../protocol";
import {
  DEFAULT_CONTACT_THRESHOLD_LSB,
  DEFAULT_CONTACT_THRESHOLD_N,
  isFingertipContact,
} from "./contact";

export type CalibrationStatus =
  | "uncalibrated"
  | "calibrating"
  | "ready"
  | "refused_under_load"
  | "hand_moved"
  | "drift_warning";

export interface CalibrationSnapshot {
  calibrationId: string;
  calibrationTimestamp: string | null;
  calibrationValid: boolean;
  tareOffsetsN: Record<string, ForceTriple>;
  taxelOffsetsLsb: Record<string, TaxelLsbTriple[]>;
  status: CalibrationStatus;
  promptKey: string;
}

export interface CalibratedFrameSample {
  raw: HardwareFrameSample;
  calibratedForcesN: Record<string, ForceTriple>;
  calibratedTaxelsLsb: Record<string, TaxelLsbTriple[]>;
  calibrationId: string;
  calibrationValid: boolean;
}

export interface SafeCalibrationOptions {
  sampleCount?: number;
  unloadedForceThresholdN?: number;
  unloadedTaxelLsb?: number;
  maxMotionSpreadN?: number;
  driftWarningThresholdN?: number;
}

export class SafeCalibrationManager {
  private readonly sampleCount: number;
  private readonly unloadedForceThresholdN: number;
  private readonly unloadedTaxelLsb: number;
  private readonly maxMotionSpreadN: number;
  private readonly driftWarningThresholdN: number;

  private status: CalibrationStatus = "uncalibrated";
  private promptKey = "hold_hand_open";
  private calibrationId = "cal_uncalibrated";
  private calibrationTimestamp: string | null = null;
  private calibrationValid = false;
  private tareOffsetsN: Record<string, ForceTriple> = {};
  private taxelOffsetsLsb: Record<string, TaxelLsbTriple[]> = {};

  private collecting = false;
  private buffer: HardwareFrameSample[] = [];
  private seq = 0;

  constructor(options?: SafeCalibrationOptions) {
    this.sampleCount = options?.sampleCount ?? 20;
    this.unloadedForceThresholdN =
      options?.unloadedForceThresholdN ?? DEFAULT_CONTACT_THRESHOLD_N;
    this.unloadedTaxelLsb =
      options?.unloadedTaxelLsb ?? DEFAULT_CONTACT_THRESHOLD_LSB;
    this.maxMotionSpreadN = options?.maxMotionSpreadN ?? 0.35;
    this.driftWarningThresholdN = options?.driftWarningThresholdN ?? 0.45;
  }

  getSnapshot(): CalibrationSnapshot {
    const tareCopy: Record<string, ForceTriple> = {};
    for (const [k, v] of Object.entries(this.tareOffsetsN)) {
      tareCopy[k] = [v[0], v[1], v[2]];
    }
    const taxCopy: Record<string, TaxelLsbTriple[]> = {};
    for (const [k, pts] of Object.entries(this.taxelOffsetsLsb)) {
      taxCopy[k] = pts.map((p) => [p[0], p[1], p[2]]);
    }
    return {
      calibrationId: this.calibrationId,
      calibrationTimestamp: this.calibrationTimestamp,
      calibrationValid: this.calibrationValid,
      tareOffsetsN: tareCopy,
      taxelOffsetsLsb: taxCopy,
      status: this.status,
      promptKey: this.promptKey,
    };
  }

  /**
   * Check whether a raw frame is safe (unloaded) to calibrate against.
   */
  isFrameUnloaded(frame: HardwareFrameSample): boolean {
    for (const [name, force] of Object.entries(frame.forcesN)) {
      const pts = frame.distributedLsb[name] ?? [];
      if (Math.abs(force[2]) >= this.unloadedForceThresholdN) {
        return false;
      }
      if (
        isFingertipContact(force[2], pts, {
          thresholdN: this.unloadedForceThresholdN,
          thresholdLsb: this.unloadedTaxelLsb,
          holding: false,
          relaxed: false,
        })
      ) {
        return false;
      }
    }
    return true;
  }

  /**
   * Request software tare calibration. If `latestFrame` is already under load,
   * refuses immediately while keeping any prior valid calibration intact.
   */
  beginCalibration(latestFrame?: HardwareFrameSample): {
    accepted: boolean;
    promptKey: string;
  } {
    if (latestFrame && !this.isFrameUnloaded(latestFrame)) {
      this.status = "refused_under_load";
      this.promptKey = "pressure_detected_release";
      return { accepted: false, promptKey: this.promptKey };
    }
    this.collecting = true;
    this.buffer = [];
    this.status = "calibrating";
    this.promptKey = "hold_hand_open";
    return { accepted: true, promptKey: this.promptKey };
  }

  /**
   * Feed a live frame. While calibrating, collects `sampleCount` unloaded frames
   * and finalizes software tare offsets (refusing if load or motion is detected).
   */
  processFrame(frame: HardwareFrameSample): {
    calibrated: CalibratedFrameSample;
    calibrationCompleted: boolean;
    calibrationRefused: boolean;
    promptKey: string;
  } {
    let calibrationCompleted = false;
    let calibrationRefused = false;

    if (this.collecting) {
      if (!this.isFrameUnloaded(frame)) {
        // Hard safety invariant: refuse under load, preserve prior valid calibration!
        this.collecting = false;
        this.buffer = [];
        this.status = "refused_under_load";
        this.promptKey = "pressure_detected_release";
        calibrationRefused = true;
      } else {
        this.buffer.push(frame);
        if (this.buffer.length >= this.sampleCount) {
          const outcome = this.finalizeCalibration(this.buffer);
          this.collecting = false;
          this.buffer = [];
          calibrationCompleted = outcome === "ok";
          calibrationRefused = outcome !== "ok";
        }
      }
    }

    const calibrated = this.apply(frame);
    return {
      calibrated,
      calibrationCompleted,
      calibrationRefused,
      promptKey: this.promptKey,
    };
  }

  private finalizeCalibration(
    samples: HardwareFrameSample[],
  ): "ok" | "hand_moved" {
    const fingerNames = Object.keys(samples[0]?.forcesN ?? {});
    for (const name of fingerNames) {
      let minFz = Infinity;
      let maxFz = -Infinity;
      for (const fr of samples) {
        const fz = fr.forcesN[name]?.[2] ?? 0;
        if (fz < minFz) minFz = fz;
        if (fz > maxFz) maxFz = fz;
      }
      if (maxFz - minFz > this.maxMotionSpreadN) {
        this.status = "hand_moved";
        this.promptKey = "hand_moved_retry";
        return "hand_moved";
      }
    }

    const newForceOffsets: Record<string, ForceTriple> = {};
    const newTaxelOffsets: Record<string, TaxelLsbTriple[]> = {};

    for (const name of fingerNames) {
      let sx = 0;
      let sy = 0;
      let sz = 0;
      const n = samples.length;
      const nTax = samples[0].distributedLsb[name]?.length ?? 0;
      const taxSumX = new Float64Array(nTax);
      const taxSumY = new Float64Array(nTax);
      const taxSumZ = new Float64Array(nTax);

      for (const fr of samples) {
        const f = fr.forcesN[name] ?? [0, 0, 0];
        sx += f[0];
        sy += f[1];
        sz += f[2];
        const pts = fr.distributedLsb[name] ?? [];
        for (let i = 0; i < Math.min(nTax, pts.length); i++) {
          taxSumX[i] += pts[i][0];
          taxSumY[i] += pts[i][1];
          taxSumZ[i] += pts[i][2];
        }
      }

      newForceOffsets[name] = [
        Math.round((sx / n) * 1000) / 1000,
        Math.round((sy / n) * 1000) / 1000,
        Math.round((sz / n) * 1000) / 1000,
      ];
      const taxOff: TaxelLsbTriple[] = new Array(nTax);
      for (let i = 0; i < nTax; i++) {
        taxOff[i] = [
          Math.round(taxSumX[i] / n),
          Math.round(taxSumY[i] / n),
          Math.round(taxSumZ[i] / n),
        ];
      }
      newTaxelOffsets[name] = taxOff;
    }

    this.seq += 1;
    const nowIso = new Date().toISOString();
    this.tareOffsetsN = newForceOffsets;
    this.taxelOffsetsLsb = newTaxelOffsets;
    this.calibrationId = `cal_web_${nowIso.replace(/[-:.]/g, "").slice(0, 15)}_${this.seq}`;
    this.calibrationTimestamp = nowIso;
    this.calibrationValid = true;
    this.status = "ready";
    this.promptKey = "calibration_complete";
    return "ok";
  }

  apply(frame: HardwareFrameSample): CalibratedFrameSample {
    const calibratedForcesN: Record<string, ForceTriple> = {};
    const calibratedTaxelsLsb: Record<string, TaxelLsbTriple[]> = {};

    for (const [name, f] of Object.entries(frame.forcesN)) {
      const off = this.tareOffsetsN[name];
      if (off) {
        calibratedForcesN[name] = [
          Math.round((f[0] - off[0]) * 1000) / 1000,
          Math.round((f[1] - off[1]) * 1000) / 1000,
          Math.max(0, Math.round((f[2] - off[2]) * 1000) / 1000),
        ];
      } else {
        calibratedForcesN[name] = [f[0], f[1], f[2]];
      }

      const rawPts = frame.distributedLsb[name] ?? [];
      const taxOff = this.taxelOffsetsLsb[name];
      if (taxOff && taxOff.length === rawPts.length) {
        calibratedTaxelsLsb[name] = rawPts.map((p, i) => [
          p[0] - taxOff[i][0],
          p[1] - taxOff[i][1],
          Math.max(0, p[2] - taxOff[i][2]),
        ]);
      } else {
        calibratedTaxelsLsb[name] = rawPts.map((p) => [p[0], p[1], p[2]]);
      }
    }

    return {
      raw: frame,
      calibratedForcesN,
      calibratedTaxelsLsb,
      calibrationId: this.calibrationId,
      calibrationValid: this.calibrationValid,
    };
  }

  /**
   * Check for unloaded baseline drift relative to the stored calibration.
   */
  checkDrift(frame: HardwareFrameSample): boolean {
    if (!this.calibrationValid) return false;
    for (const [name, off] of Object.entries(this.tareOffsetsN)) {
      const f = frame.forcesN[name];
      if (!f) continue;
      if (Math.abs(f[2] - off[2]) >= this.driftWarningThresholdN) {
        this.status = "drift_warning";
        this.promptKey = "baseline_drift";
        return true;
      }
    }
    return false;
  }
}
