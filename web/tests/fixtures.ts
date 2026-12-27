import { segmentSixPhases, type CapturedPinch } from "@/lib/capture";
import type { ForceTriple, TaxelLsbTriple } from "@/lib/protocol";

export function makeSyntheticCapturedPinch(opts: {
  stiff: boolean;
  seed: number;
  isMock?: boolean;
  tLen?: number;
}): CapturedPinch {
  const tLen = opts.tLen ?? 80;
  const dt = 1 / 91;
  const fingerNames = ["Thumb-Tip", "Index-Tip"];
  const nTaxels = 85;
  const peakFz = opts.stiff ? 5.4 : 1.8;
  const peakArea = opts.stiff ? 26.0 : 92.0;
  const peakKpa = opts.stiff ? 320.0 : 95.0;
  const nAct = opts.stiff ? 10 : 36;
  const taxAmp = opts.stiff ? 14 : 5;

  const timestampsS: number[] = [];
  const rawWrenchN: ForceTriple[][] = [];
  const calibratedWrenchN: ForceTriple[][] = [];
  const rawTaxelsLsb: TaxelLsbTriple[][][] = [];
  const contactMetrics: [number, number, number][][] = [];

  for (let ti = 0; ti < tLen; ti++) {
    timestampsS.push(Math.round(ti * dt * 1e6) / 1e6);
    const e = Math.sin((ti / (tLen - 1)) * Math.PI);
    const rf: ForceTriple[] = [];
    const cf: ForceTriple[] = [];
    const rt: TaxelLsbTriple[][] = [];
    const mt: [number, number, number][] = [];

    for (let fi = 0; fi < fingerNames.length; fi++) {
      const jitter = (((opts.seed * 31 + ti * 17 + fi * 13) % 11) - 5) * 0.005;
      const fz = Math.max(0, Math.round((peakFz * e + jitter) * 100) / 100);
      const fx = Math.round((opts.stiff ? 0.3 : 0.8) * fz * 100) / 100;
      const fy = Math.round(0.1 * fz * 100) / 100;
      rf.push([fx, fy, fz]);
      cf.push([fx, fy, fz]);

      const zVal = Math.round(Math.max(0, taxAmp * e));
      const pts: TaxelLsbTriple[] = new Array(nTaxels);
      for (let j = 0; j < nTaxels; j++) {
        if (j < nAct && e > 0.05) {
          pts[j] = [
            Math.round(fx * 2),
            Math.round(fy * 2),
            Math.max(1, zVal + ((j + opts.seed) % 3)),
          ];
        } else {
          pts[j] = [0, 0, 0];
        }
      }
      rt.push(pts);
      mt.push([Math.max(0, peakArea * e), Math.max(0, peakKpa * e), Math.abs(fx)]);
    }

    rawWrenchN.push(rf);
    calibratedWrenchN.push(cf);
    rawTaxelsLsb.push(rt);
    contactMetrics.push(mt);
  }

  const seg = segmentSixPhases(timestampsS, calibratedWrenchN);
  const isMock = opts.isMock ?? false;

  return {
    fingerNames,
    nTaxelsPerFinger: nTaxels,
    timestampsS,
    rawWrenchN,
    calibratedWrenchN,
    rawTaxelsLsb,
    contactMetrics,
    segmentation: seg,
    quality: {
      accepted: true,
      rejectReasonKey: null,
      peakFzN: peakFz,
      durationS: timestampsS[timestampsS.length - 1],
      contactDurationS: 0.72,
      nFrames: tLen,
      activeFingers: 2,
      crackleDrops: opts.stiff ? 3 : 0,
      maxShearN: peakFz * 0.8,
      maxAreaMm2: peakArea,
      maxPeakKpa: peakKpa,
    },
    calibrationId: "cal_web_test_v1",
    calibrationValid: true,
    sensorFaults: [],
    isMock,
    sourceProvenance: isMock ? "synthetic_fixture" : "original_physical",
    forcedTimeout: false,
  };
}
