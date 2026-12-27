/**
 * Local Demo / Mock GEN4 Board for UI development and dry-run testing without hardware.
 *
 * SAFETY INVARIANT: Every frame emitted by `MockGen4Stream` is irreversibly stamped
 * `isMock: true` and `sourceProvenance: "synthetic_fixture"`. Both the browser upload
 * client AND the Vercel upload API hard-block mock/synthetic data from ever reaching
 * `YiChuLau/paxini-paper-bag-tactile-91hz`.
 */

import { GEN4_TAXELS_PER_FINGER } from "./constants";
import type { ForceTriple, TaxelLsbTriple } from "./codec";
import type { BoardInfo, HardwareFrameSample } from "./webSerialBoard";

export class MockGen4Stream {
  private timer: ReturnType<typeof setInterval> | null = null;
  private startMs = 0;
  private pinchTriggerMs: number | null = null;
  private pinchStiff = false;
  readonly fingers: string[];
  readonly info: BoardInfo;

  constructor(fingers: string[] = ["Thumb-Tip", "Index-Tip"]) {
    this.fingers = [...fingers];
    const pointCounts: Record<number, number> = {};
    const pointCountsByFinger: Record<string, number> = {};
    const activeModules = fingers.map((_, idx) => idx * 4 + 2);
    for (let i = 0; i < fingers.length; i++) {
      pointCounts[activeModules[i]] = GEN4_TAXELS_PER_FINGER;
      pointCountsByFinger[fingers[i]] = GEN4_TAXELS_PER_FINGER;
    }
    this.info = {
      firmware: "MOCK_GEN4_DEMO_ONLY",
      config: {
        activeModules,
        hasResultant: true,
        hasDistributed: true,
        pointCounts,
      },
      fingerNames: [...fingers],
      pointCountsByFinger,
      generation: 4,
      nominalRateHz: 91,
    };
  }

  /** Trigger a simulated ~1.1s bread pinch in demo mode. */
  triggerSimulatedPinch(stiff = false): void {
    this.pinchTriggerMs = performance.now();
    this.pinchStiff = stiff;
  }

  start(onFrame: (sample: HardwareFrameSample) => void): void {
    if (this.timer !== null) return;
    this.startMs = performance.now();
    this.timer = setInterval(() => {
      const now = performance.now();
      const t = Math.round(now - this.startMs) / 1000;
      let env = 0;
      if (this.pinchTriggerMs !== null) {
        const dt = (now - this.pinchTriggerMs) / 1000;
        if (dt >= 0 && dt <= 1.1) {
          env = Math.sin((dt / 1.1) * Math.PI);
        } else if (dt > 1.1) {
          this.pinchTriggerMs = null;
        }
      }

      const peakFz = this.pinchStiff ? 5.2 : 2.1;
      const nActiveTaxels = this.pinchStiff ? 12 : 34;
      const taxAmp = this.pinchStiff ? 14 : 6;
      const forcesN: Record<string, ForceTriple> = {};
      const distributedLsb: Record<string, TaxelLsbTriple[]> = {};

      for (const fname of this.fingers) {
        const fz = Math.round(peakFz * env * 10) / 10;
        const fx = Math.round(fz * (this.pinchStiff ? 0.28 : 0.72) * 10) / 10;
        const fy = Math.round(fz * 0.1 * 10) / 10;
        forcesN[fname] = [fx, fy, fz];
        const pts: TaxelLsbTriple[] = new Array(GEN4_TAXELS_PER_FINGER);
        const zVal = Math.round(taxAmp * env);
        for (let j = 0; j < GEN4_TAXELS_PER_FINGER; j++) {
          if (j < nActiveTaxels && env > 0.06) {
            pts[j] = [
              Math.round(fx * 2),
              Math.round(fy * 2),
              Math.max(1, zVal + (j % 3)),
            ];
          } else {
            pts[j] = [0, 0, 0];
          }
        }
        distributedLsb[fname] = pts;
      }

      onFrame({
        timestampS: t,
        forcesN,
        distributedLsb,
        errorCode: 0,
        faultedFingers: [],
        isMock: true,
        sourceProvenance: "synthetic_fixture",
      });
    }, 11); // ~91 Hz
  }

  stop(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }
}
