import { describe, expect, it } from "vitest";
import {
  SafeCalibrationManager,
  SixPhasePinchCapture,
  countLoadingCrackleDrops,
  isFingertipContact,
} from "@/lib/capture";
import { CATALOG, SUPPORTED_LANGUAGES, allTranslationKeys, normalizeLanguage, t } from "@/lib/i18n";
import type { HardwareFrameSample, TaxelLsbTriple } from "@/lib/protocol";

function makeFrame(
  tSec: number,
  fzThumb: number,
  fzIndex: number,
  taxelPeak = 0,
  isMock = false,
): HardwareFrameSample {
  const makeTaxels = (peak: number): TaxelLsbTriple[] =>
    Array.from({ length: 85 }, (_, i) => [0, 0, i < 12 ? peak : 0]);
  return {
    timestampS: tSec,
    forcesN: {
      "Thumb-Tip": [fzThumb * 0.2, 0.1, fzThumb],
      "Index-Tip": [fzIndex * 0.2, -0.1, fzIndex],
    },
    distributedLsb: {
      "Thumb-Tip": makeTaxels(taxelPeak),
      "Index-Tip": makeTaxels(taxelPeak),
    },
    errorCode: 0,
    faultedFingers: [],
    isMock,
    sourceProvenance: isMock ? "synthetic_fixture" : "original_physical",
  };
}

describe("Contact detection, safe calibration, pinch capture, and i18n", () => {
  it("matches canonical isFingertipContact onset & hold hysteresis", () => {
    const lowNoise: TaxelLsbTriple[] = Array.from({ length: 85 }, () => [0, 0, 1]);
    expect(isFingertipContact(0.5, lowNoise)).toBe(false);

    const onset: TaxelLsbTriple[] = [
      [0, 0, 4],
      [0, 0, 3],
      ...Array.from({ length: 83 }, (): TaxelLsbTriple => [0, 0, 0]),
    ];
    expect(isFingertipContact(0.34, onset)).toBe(false);
    expect(isFingertipContact(0.35, onset, { holding: false })).toBe(true);

    const borderlineHold: TaxelLsbTriple[] = [
      [0, 0, 3],
      [0, 0, 3],
      ...Array.from({ length: 83 }, (): TaxelLsbTriple => [0, 0, 0]),
    ];
    expect(isFingertipContact(0.4, borderlineHold, { holding: false })).toBe(false);
    expect(isFingertipContact(0.4, borderlineHold, { holding: true })).toBe(true);
  });

  it("counts crust crackle drops strictly on loading phase 0..argmax(fz)", () => {
    // Loading has 2 crisp drops; unloading has 4 noisy drops that MUST NOT be counted
    const series = [0.1, 0.8, 1.4, 1.1, 1.8, 2.3, 1.9, 2.9, 3.4, 2.5, 2.8, 1.5, 1.9, 0.8, 1.1, 0.2];
    expect(countLoadingCrackleDrops(series)).toBe(2);
  });

  it("refuses calibration while under load and preserves prior valid tare offsets", () => {
    const mgr = new SafeCalibrationManager({ sampleCount: 5 });

    // First perform a clean unloaded calibration with 0.1 N baseline offset
    expect(mgr.beginCalibration(makeFrame(0, 0.1, 0.1, 0)).accepted).toBe(true);
    for (let i = 0; i < 5; i++) {
      mgr.processFrame(makeFrame(i * 0.011, 0.1, 0.1, 0));
    }
    const snap1 = mgr.getSnapshot();
    expect(snap1.calibrationValid).toBe(true);
    expect(snap1.status).toBe("ready");
    expect(snap1.tareOffsetsN["Thumb-Tip"][2]).toBeCloseTo(0.1, 3);

    // Attempt recalibration while pressing bread (fz = 2.0 N) -> MUST REFUSE!
    const refused = mgr.beginCalibration(makeFrame(1.0, 2.0, 2.0, 12));
    expect(refused.accepted).toBe(false);
    expect(refused.promptKey).toBe("pressure_detected_release");

    // Prior valid offsets MUST be preserved untouched
    const snap2 = mgr.getSnapshot();
    expect(snap2.calibrationValid).toBe(true);
    expect(snap2.calibrationId).toBe(snap1.calibrationId);
    expect(snap2.tareOffsetsN["Thumb-Tip"][2]).toBeCloseTo(0.1, 3);
  });

  it("captures a clean 6-phase bread pinch with release hysteresis", () => {
    const mgr = new SafeCalibrationManager({ sampleCount: 3 });
    mgr.beginCalibration();
    const capture = new SixPhasePinchCapture({
      fingerNames: ["Thumb-Tip", "Index-Tip"],
      preContactFrames: 10,
      postRecoveryS: 0.15,
      releaseHysteresisS: 0.1,
    });

    let completed = null;
    for (let i = 0; i < 120; i++) {
      const tSec = i * (1 / 91);
      let fz = 0;
      let tax = 0;
      if (i >= 15 && i <= 75) {
        const u = (i - 15) / 60;
        const env = Math.sin(u * Math.PI);
        fz = Math.round(env * 3.0 * 10) / 10;
        tax = Math.round(env * 14);
      }
      const { calibrated } = mgr.processFrame(makeFrame(tSec, fz, fz, tax));
      const res = capture.step(calibrated);
      if (res.completedPinch) {
        completed = res.completedPinch;
        break;
      }
    }

    expect(completed).not.toBeNull();
    expect(completed!.quality.accepted).toBe(true);
    expect(completed!.quality.peakFzN).toBeGreaterThan(2.5);
    expect(completed!.isMock).toBe(false);
    expect(completed!.sourceProvenance).toBe("original_physical");
    expect(completed!.segmentation.segments.pre_contact_baseline[1]).toBeGreaterThan(0);
    expect(completed!.segmentation.segments.post_contact_recovery[1]).toBeGreaterThan(
      completed!.segmentation.releaseEndIdx,
    );
  });

  it("keeps 100% i18n key and placeholder parity across en, zh, ms, id", () => {
    const keys = allTranslationKeys();
    expect(keys.length).toBeGreaterThan(100);
    expect(normalizeLanguage("id-ID")).toBe("id");
    expect(normalizeLanguage("BM")).toBe("ms");
    expect(normalizeLanguage("zh-CN")).toBe("zh");
    expect(normalizeLanguage("unknown-xx")).toBe("en");

    const extractPlaceholders = (s: string) =>
      Array.from(s.matchAll(/\{(\w+)\}/g), (m) => m[1]).sort();

    for (const lang of SUPPORTED_LANGUAGES) {
      const table = CATALOG[lang] as Record<string, string>;
      for (const key of keys) {
        expect(table[key], `${lang}.${key} missing`).toBeTruthy();
        expect(extractPlaceholders(table[key])).toEqual(
          extractPlaceholders(CATALOG.en[key]),
        );
      }
    }
    expect(t("pinch_bread", "id-ID")).toBe("Cubit roti perlahan.");
  });
});
