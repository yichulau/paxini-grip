/**
 * Six-phase tactile pinch capture & segmentation machine.
 *
 * 1:1 port of `paxini_grip/episode_qc.py::segment_six_phases` and
 * `SixPhaseEpisodeCapture`, plus worker-friendly pinch quality checks.
 */

import type { ForceTriple, TaxelLsbTriple } from "../protocol";
import type { CalibratedFrameSample } from "./calibration";
import {
  DEFAULT_CONTACT_THRESHOLD_LSB,
  DEFAULT_CONTACT_THRESHOLD_N,
  computeContactMetrics,
  countLoadingCrackleDrops,
  isFingertipContact,
} from "./contact";

export const SIX_PHASES = [
  "pre_contact_baseline",
  "initial_contact",
  "compression",
  "hold",
  "release",
  "post_contact_recovery",
] as const;

export type SixPhaseName = (typeof SIX_PHASES)[number];

export interface SixPhaseSegmentation {
  phaseLabels: Int8Array; // length T, values 0..5
  segments: Record<SixPhaseName, [number, number]>;
  contactStartIdx: number;
  peakIdx: number;
  releaseEndIdx: number;
}

export function segmentationToMetadata(seg: SixPhaseSegmentation): {
  phases: string[];
  segments: Record<string, [number, number]>;
  contact_start_idx: number;
  peak_idx: number;
  release_end_idx: number;
  phase_frame_counts: Record<string, number>;
} {
  const counts: Record<string, number> = {};
  for (const name of SIX_PHASES) {
    const [s, e] = seg.segments[name];
    counts[name] = Math.max(0, e - s);
  }
  return {
    phases: [...SIX_PHASES],
    segments: { ...seg.segments },
    contact_start_idx: seg.contactStartIdx,
    peak_idx: seg.peakIdx,
    release_end_idx: seg.releaseEndIdx,
    phase_frame_counts: counts,
  };
}

/**
 * Segment a native tactile pinch into all 6 canonical interaction phases.
 * Matches `paxini_grip.episode_qc.segment_six_phases`.
 */
export function segmentSixPhases(
  timestampsS: readonly number[],
  wrenchSeq: readonly (readonly ForceTriple[])[],
  options?: { contactThresholdN?: number; holdPlateauFrac?: number },
): SixPhaseSegmentation {
  const contactThresholdN = options?.contactThresholdN ?? 0.2;
  const holdPlateauFrac = options?.holdPlateauFrac ?? 0.85;

  const tLen = Math.min(timestampsS.length, wrenchSeq.length);
  const labels = new Int8Array(tLen);
  if (tLen === 0) {
    return {
      phaseLabels: labels,
      segments: {
        pre_contact_baseline: [0, 0],
        initial_contact: [0, 0],
        compression: [0, 0],
        hold: [0, 0],
        release: [0, 0],
        post_contact_recovery: [0, 0],
      },
      contactStartIdx: 0,
      peakIdx: 0,
      releaseEndIdx: 0,
    };
  }

  const fzMaxPerFrame = new Float64Array(tLen);
  let peakIdx = 0;
  let peakFz = 0;

  for (let t = 0; t < tLen; t++) {
    let fmax = 0;
    const row = wrenchSeq[t];
    for (let f = 0; f < row.length; f++) {
      const fz = Number.isFinite(row[f][2]) ? Math.max(0, row[f][2]) : 0;
      if (fz > fmax) fmax = fz;
    }
    fzMaxPerFrame[t] = fmax;
    if (fmax > peakFz) {
      peakFz = fmax;
      peakIdx = t;
    }
  }

  const effThr = Math.max(
    0.05,
    Math.min(contactThresholdN, 0.15 * Math.max(peakFz, 0.05)),
  );

  let cStart = -1;
  let cEnd = 0;
  for (let t = 0; t < tLen; t++) {
    if (fzMaxPerFrame[t] >= effThr) {
      if (cStart < 0) cStart = t;
      cEnd = t + 1;
    }
  }

  if (cStart < 0) {
    return {
      phaseLabels: labels,
      segments: {
        pre_contact_baseline: [0, tLen],
        initial_contact: [0, 0],
        compression: [0, 0],
        hold: [0, 0],
        release: [0, 0],
        post_contact_recovery: [0, 0],
      },
      contactStartIdx: 0,
      peakIdx,
      releaseEndIdx: 0,
    };
  }

  let initEnd = cStart;
  if (peakFz > 1e-6) {
    for (let t = cStart; t <= peakIdx; t++) {
      if (fzMaxPerFrame[t] >= 0.25 * peakFz) {
        initEnd = t;
        break;
      }
    }
    if (initEnd <= cStart && peakIdx > cStart) {
      initEnd = Math.min(peakIdx, cStart + Math.max(1, Math.floor((peakIdx - cStart) / 5)));
    }
  }

  const holdThr = holdPlateauFrac * peakFz;
  let holdStart = peakIdx;
  while (holdStart > initEnd && fzMaxPerFrame[holdStart - 1] >= holdThr) {
    holdStart--;
  }
  let holdEnd = peakIdx + 1;
  while (holdEnd < cEnd && fzMaxPerFrame[holdEnd] >= holdThr) {
    holdEnd++;
  }

  initEnd = Math.max(cStart, Math.min(initEnd, holdStart));
  holdStart = Math.max(initEnd, Math.min(holdStart, peakIdx));
  holdEnd = Math.max(holdStart + 1, Math.min(holdEnd, cEnd));

  const segments: Record<SixPhaseName, [number, number]> = {
    pre_contact_baseline: [0, cStart],
    initial_contact: [cStart, initEnd],
    compression: [initEnd, holdStart],
    hold: [holdStart, holdEnd],
    release: [holdEnd, cEnd],
    post_contact_recovery: [cEnd, tLen],
  };

  for (let phaseIdx = 0; phaseIdx < SIX_PHASES.length; phaseIdx++) {
    const [s, e] = segments[SIX_PHASES[phaseIdx]];
    for (let t = s; t < e; t++) {
      labels[t] = phaseIdx;
    }
  }

  return {
    phaseLabels: labels,
    segments,
    contactStartIdx: cStart,
    peakIdx,
    releaseEndIdx: cEnd,
  };
}

export interface PinchQualitySummary {
  accepted: boolean;
  rejectReasonKey: string | null;
  peakFzN: number;
  durationS: number;
  contactDurationS: number;
  nFrames: number;
  activeFingers: number;
  crackleDrops: number;
  maxShearN: number;
  maxAreaMm2: number;
  maxPeakKpa: number;
}

export interface CapturedPinch {
  fingerNames: string[];
  nTaxelsPerFinger: number;
  timestampsS: number[]; // relative starting at 0
  rawWrenchN: ForceTriple[][]; // [T][F][3]
  calibratedWrenchN: ForceTriple[][]; // [T][F][3]
  rawTaxelsLsb: TaxelLsbTriple[][][]; // [T][F][N_taxels][3]
  contactMetrics: [number, number, number][][]; // [T][F][3] (area_mm2, peak_kpa, shear_n)
  segmentation: SixPhaseSegmentation;
  quality: PinchQualitySummary;
  calibrationId: string;
  calibrationValid: boolean;
  sensorFaults: string[];
  isMock: boolean;
  sourceProvenance: "original_physical" | "synthetic_fixture";
  forcedTimeout: boolean;
}

export interface PinchCaptureOptions {
  fingerNames: string[];
  nTaxelsPerFinger?: number;
  thresholdN?: number;
  thresholdLsb?: number;
  preContactFrames?: number;
  postRecoveryS?: number;
  releaseHysteresisS?: number;
  maxContactS?: number;
  minPeakFzN?: number;
  maxPeakFzN?: number;
  minContactDurationS?: number;
  /**
   * Hard cap on buffered frames per pinch (independent of timestamps), so a stalled
   * clock or a stuck contact can never grow one episode past the upload size limit.
   * Pinches hitting the cap are force-finalized and rejected as `quality_too_long`.
   */
  maxCaptureFrames?: number;
}

/**
 * Default hard frame cap per pinch: ~11 s at 91 Hz. A worst-case 4-finger x 85-taxel
 * episode at this cap is ~2.1 MB uncompressed, safely below the 3.5 MB upload part
 * limit even before compression (see `tests/collectorLogic.test.ts`).
 */
export const DEFAULT_MAX_CAPTURE_FRAMES = 1000;

type BufferedCaptureFrame = {
  t: number;
  rawWrench: ForceTriple[];
  calWrench: ForceTriple[];
  rawTaxels: TaxelLsbTriple[][];
  metrics: [number, number, number][];
};

export type PinchState = "idle" | "contact" | "releasing" | "post_recovery";

export class SixPhasePinchCapture {
  readonly fingerNames: string[];
  readonly nTaxelsPerFinger: number;
  private readonly thresholdN: number;
  private readonly thresholdLsb: number;
  private readonly preContactFrames: number;
  private readonly postRecoveryS: number;
  private readonly releaseHysteresisS: number;
  private readonly maxContactS: number;
  private readonly minPeakFzN: number;
  private readonly maxPeakFzN: number;
  private readonly minContactDurationS: number;
  private readonly maxCaptureFrames: number;

  private preRing: BufferedCaptureFrame[] = [];
  private wasActive: Record<string, boolean> = {};
  private state: PinchState = "idle";
  private contactStartT = 0;
  private releaseStartT: number | null = null;
  private recoveryStartT: number | null = null;
  private forcedTimeout = false;
  private faults = new Set<string>();
  private calibrationId = "cal_uncalibrated";
  private calibrationValid = false;
  private anyMock = false;
  private frames: BufferedCaptureFrame[] = [];

  constructor(options: PinchCaptureOptions) {
    this.fingerNames = [...options.fingerNames];
    this.nTaxelsPerFinger = options.nTaxelsPerFinger ?? 85;
    this.thresholdN = options.thresholdN ?? DEFAULT_CONTACT_THRESHOLD_N;
    this.thresholdLsb = options.thresholdLsb ?? DEFAULT_CONTACT_THRESHOLD_LSB;
    this.preContactFrames = Math.max(1, options.preContactFrames ?? 20);
    this.postRecoveryS = Math.max(0, options.postRecoveryS ?? 0.22);
    this.releaseHysteresisS = Math.max(0, options.releaseHysteresisS ?? 0.12);
    this.maxContactS = options.maxContactS ?? 4.5;
    this.minPeakFzN = options.minPeakFzN ?? 0.45;
    this.maxPeakFzN = options.maxPeakFzN ?? 22.0;
    this.minContactDurationS = options.minContactDurationS ?? 0.22;
    this.maxCaptureFrames = Math.max(
      this.preContactFrames + 10,
      options.maxCaptureFrames ?? DEFAULT_MAX_CAPTURE_FRAMES,
    );
    for (const f of this.fingerNames) {
      this.wasActive[f] = false;
    }
  }

  get currentState(): PinchState {
    return this.state;
  }

  get isCapturing(): boolean {
    return this.state !== "idle";
  }

  reset(): void {
    this.preRing = [];
    for (const f of this.fingerNames) {
      this.wasActive[f] = false;
    }
    this.state = "idle";
    this.contactStartT = 0;
    this.releaseStartT = null;
    this.recoveryStartT = null;
    this.forcedTimeout = false;
    this.faults.clear();
    this.frames = [];
    this.anyMock = false;
  }

  step(sample: CalibratedFrameSample): {
    state: PinchState;
    inContact: boolean;
    completedPinch: CapturedPinch | null;
  } {
    const t = sample.raw.timestampS;
    const rawWrench: ForceTriple[] = [];
    const calWrench: ForceTriple[] = [];
    const rawTaxels: TaxelLsbTriple[][] = [];
    const metrics: [number, number, number][] = [];

    let anyContact = false;
    for (const name of this.fingerNames) {
      const rf = sample.raw.forcesN[name] ?? [0, 0, 0];
      const cf = sample.calibratedForcesN[name] ?? rf;
      const rpts = sample.raw.distributedLsb[name] ?? [];
      const cpts = sample.calibratedTaxelsLsb[name] ?? rpts;

      const paddedRaw: TaxelLsbTriple[] = new Array(this.nTaxelsPerFinger);
      for (let i = 0; i < this.nTaxelsPerFinger; i++) {
        const p = rpts[i];
        paddedRaw[i] = p ? [p[0], p[1], p[2]] : [0, 0, 0];
      }

      rawWrench.push([rf[0], rf[1], rf[2]]);
      calWrench.push([cf[0], cf[1], cf[2]]);
      rawTaxels.push(paddedRaw);
      metrics.push(computeContactMetrics(cf, cpts));

      const touching = isFingertipContact(cf[2], cpts, {
        thresholdN: this.thresholdN,
        thresholdLsb: this.thresholdLsb,
        holding: this.wasActive[name] ?? false,
        relaxed: false,
      });
      this.wasActive[name] = touching;
      if (touching) anyContact = true;
    }

    const row: BufferedCaptureFrame = {
      t,
      rawWrench,
      calWrench,
      rawTaxels,
      metrics,
    };

    if (this.state === "idle") {
      if (anyContact) {
        this.state = "contact";
        this.contactStartT = t;
        this.releaseStartT = null;
        this.recoveryStartT = null;
        this.forcedTimeout = false;
        this.faults = new Set(sample.raw.faultedFingers);
        this.calibrationId = sample.calibrationId;
        this.calibrationValid = sample.calibrationValid;
        this.anyMock = sample.raw.isMock;
        this.frames = [...this.preRing, row];
        this.preRing = [];
      } else {
        this.preRing.push(row);
        if (this.preRing.length > this.preContactFrames) {
          this.preRing.shift();
        }
      }
      return { state: this.state, inContact: anyContact, completedPinch: null };
    }

    // Actively capturing
    this.frames.push(row);
    for (const f of sample.raw.faultedFingers) this.faults.add(f);
    if (sample.raw.isMock) this.anyMock = true;

    if (this.frames.length >= this.maxCaptureFrames) {
      this.forcedTimeout = true;
      return {
        state: "idle",
        inContact: false,
        completedPinch: this.finalize(),
      };
    }

    if (this.state === "contact") {
      if (!anyContact) {
        this.state = "releasing";
        this.releaseStartT = t;
      } else if (t - this.contactStartT >= this.maxContactS) {
        this.forcedTimeout = true;
        return {
          state: "idle",
          inContact: false,
          completedPinch: this.finalize(),
        };
      }
    } else if (this.state === "releasing") {
      if (anyContact) {
        this.state = "contact";
        this.releaseStartT = null;
      } else if (
        this.releaseStartT !== null &&
        t - this.releaseStartT >= this.releaseHysteresisS
      ) {
        if (this.postRecoveryS <= 0) {
          return {
            state: "idle",
            inContact: false,
            completedPinch: this.finalize(),
          };
        }
        this.state = "post_recovery";
        this.recoveryStartT = t;
      }
    } else if (this.state === "post_recovery") {
      if (
        anyContact ||
        (this.recoveryStartT !== null &&
          t - this.recoveryStartT >= this.postRecoveryS)
      ) {
        return {
          state: "idle",
          inContact: anyContact,
          completedPinch: this.finalize(),
        };
      }
    }

    return {
      state: this.state,
      inContact: this.state === "contact" || this.state === "releasing",
      completedPinch: null,
    };
  }

  private finalize(): CapturedPinch {
    const frames = this.frames;
    const t0 = frames[0]?.t ?? 0;
    const timestampsS = frames.map((f) => Math.max(0, Math.round((f.t - t0) * 1e6) / 1e6));
    const rawWrenchN = frames.map((f) => f.rawWrench);
    const calibratedWrenchN = frames.map((f) => f.calWrench);
    const rawTaxelsLsb = frames.map((f) => f.rawTaxels);
    const contactMetrics = frames.map((f) => f.metrics);

    const seg = segmentSixPhases(timestampsS, calibratedWrenchN, {
      contactThresholdN: this.thresholdN,
    });

    const nF = this.fingerNames.length;
    const perFingerPeak = new Array<number>(nF).fill(0);
    const maxFzSeries: number[] = [];
    let maxShearN = 0;
    let maxAreaMm2 = 0;
    let maxPeakKpa = 0;

    for (let ti = 0; ti < calibratedWrenchN.length; ti++) {
      let frameMax = 0;
      for (let fi = 0; fi < nF; fi++) {
        const fz = Math.max(0, calibratedWrenchN[ti][fi][2]);
        if (fz > perFingerPeak[fi]) perFingerPeak[fi] = fz;
        if (fz > frameMax) frameMax = fz;
        const [area, kpa, shear] = contactMetrics[ti][fi];
        if (area > maxAreaMm2) maxAreaMm2 = area;
        if (kpa > maxPeakKpa) maxPeakKpa = kpa;
        if (shear > maxShearN) maxShearN = shear;
      }
      maxFzSeries.push(frameMax);
    }

    const peakFzN = Math.max(0, ...perFingerPeak);
    const durationS =
      timestampsS.length >= 2 ? timestampsS[timestampsS.length - 1] : 0;
    const contactDurationS =
      seg.releaseEndIdx > seg.contactStartIdx && seg.releaseEndIdx <= timestampsS.length
        ? timestampsS[seg.releaseEndIdx - 1] - timestampsS[seg.contactStartIdx]
        : 0;
    const activeFingers = perFingerPeak.filter(
      (p) => p >= this.thresholdN,
    ).length;
    const crackleDrops = countLoadingCrackleDrops(maxFzSeries);

    let rejectReasonKey: string | null = null;
    if (this.faults.size > 0) {
      rejectReasonKey = "quality_sensor_fault";
    } else if (this.forcedTimeout) {
      rejectReasonKey = "quality_too_long";
    } else if (peakFzN < this.minPeakFzN) {
      rejectReasonKey = "quality_too_light";
    } else if (peakFzN > this.maxPeakFzN) {
      rejectReasonKey = "quality_too_hard";
    } else if (contactDurationS < this.minContactDurationS) {
      rejectReasonKey = "quality_too_short";
    } else if (nF >= 2 && activeFingers < 2) {
      rejectReasonKey = "quality_one_finger";
    }

    const out: CapturedPinch = {
      fingerNames: [...this.fingerNames],
      nTaxelsPerFinger: this.nTaxelsPerFinger,
      timestampsS,
      rawWrenchN,
      calibratedWrenchN,
      rawTaxelsLsb,
      contactMetrics,
      segmentation: seg,
      quality: {
        accepted: rejectReasonKey === null,
        rejectReasonKey,
        peakFzN: Math.round(peakFzN * 1000) / 1000,
        durationS: Math.round(durationS * 1000) / 1000,
        contactDurationS: Math.round(contactDurationS * 1000) / 1000,
        nFrames: timestampsS.length,
        activeFingers,
        crackleDrops,
        maxShearN: Math.round(maxShearN * 1000) / 1000,
        maxAreaMm2: Math.round(maxAreaMm2 * 100) / 100,
        maxPeakKpa: Math.round(maxPeakKpa * 100) / 100,
      },
      calibrationId: this.calibrationId,
      calibrationValid: this.calibrationValid,
      sensorFaults: Array.from(this.faults).sort(),
      isMock: this.anyMock,
      sourceProvenance: this.anyMock ? "synthetic_fixture" : "original_physical",
      forcedTimeout: this.forcedTimeout,
    };

    this.state = "idle";
    this.releaseStartT = null;
    this.recoveryStartT = null;
    this.forcedTimeout = false;
    this.faults.clear();
    this.frames = [];
    this.anyMock = false;
    return out;
  }
}
