import { readFileSync } from "node:fs";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import type { CalibratedFrameSample } from "@/lib/capture";
import { SUPPORTED_LANGUAGES } from "@/lib/i18n";
import {
  RerunWorkerStreamController,
  buildControlTileSpecs,
  buildFingerVisualPayload,
  buildFingertipDomeGeometry,
  formatWorkerInstructionMarkdown,
  formatWorkerLanguageBarMarkdown,
  formatWorkerStatusMarkdown,
  initRrdEncoderFromBytes,
  languageCodeForControlKey,
  nextCollectorTask,
  nextFreshnessLabel,
  nextProductIdentity,
  pressureColorRgb,
  renderWorkerBannerRgba,
  renderWorkerControlTileRgba,
  visibleControlKeys,
  type ControlTilesState,
  type LogChannelLike,
  type WebViewerLike,
  type WorkerHudSnapshot,
} from "@/lib/rerun";

const ENCODER_WASM_PATH = path.resolve(
  __dirname,
  "..",
  "public",
  "rerun",
  "rrd_encoder_bg.wasm",
);

beforeAll(() => {
  initRrdEncoderFromBytes(readFileSync(ENCODER_WASM_PATH));
});

function makeMockViewer() {
  const channels: Array<{
    name: string;
    packets: Uint8Array[];
    closed: boolean;
  }> = [];
  const panelOverrides: Array<{ panel: string; state: string | null }> = [];
  const closedTargets: string[] = [];

  const viewer: WebViewerLike = {
    ready: true,
    openChannel(channelName = "default"): LogChannelLike {
      const rec = { name: channelName, packets: [] as Uint8Array[], closed: false };
      channels.push(rec);
      return {
        get ready() {
          return !rec.closed;
        },
        sendRrd(bytes: Uint8Array) {
          rec.packets.push(bytes);
        },
        close() {
          rec.closed = true;
        },
      };
    },
    async close(target) {
      closedTargets.push(target);
    },
    overridePanelState(panel, state) {
      panelOverrides.push({ panel, state });
    },
  };

  return { viewer, channels, panelOverrides, closedTargets };
}

function makeSnapshot(overrides: Partial<WorkerHudSnapshot> = {}): WorkerHudSnapshot {
  return {
    lang: "en",
    mode: "real",
    instructionKey: "pinch_bread",
    instructionKind: "action",
    feedbackKind: "",
    feedbackKey: null,
    guidanceKey: null,
    alerts: [],
    gloveStatus: "connected",
    calibrationStatus: "ready",
    firmware: "ADAPTER_FW02.40",
    measuredHz: 91,
    task: "freshness",
    productIdentity: "baguette",
    batchId: "B20261228-01",
    operatorId: "worker_07",
    verifiedCondition: "verified_fresh",
    nextSpecimenId: "B20261228-01-S0001",
    accepted: 0,
    rejected: 0,
    syncStatus: "synced",
    syncPending: 0,
    demoCount: 0,
    recordingArmed: true,
    pinchPhase: "idle",
    labelProblems: [],
    liveMetrics: [
      { name: "Thumb-Tip", fzN: 1.5, shearN: 0.3, areaMm2: 65, peakKpa: 120 },
      { name: "Index-Tip", fzN: 1.4, shearN: 0.25, areaMm2: 60, peakKpa: 115 },
    ],
    lastPinch: null,
    shiftId: "20261228_web_test",
    ...overrides,
  };
}

function makeControlState(overrides: Partial<ControlTilesState> = {}): ControlTilesState {
  return {
    lang: "en",
    mode: "real",
    connected: true,
    calibrationReady: true,
    calibrating: false,
    canRecord: true,
    recordingArmed: true,
    canUndo: false,
    pinchActive: false,
    task: "freshness",
    freshness: "verified_fresh",
    productIdentity: "baguette",
    ...overrides,
  };
}

function makeCalibratedFrame(t: number, fz: number): CalibratedFrameSample {
  const pts = Array.from({ length: 85 }, (_, i): [number, number, number] => [
    i < 20 ? 2 : 0,
    i < 20 ? -1 : 0,
    i < 20 ? Math.round(fz * 4) : 0,
  ]);
  return {
    raw: {
      timestampS: t,
      forcesN: { "Thumb-Tip": [0.2, 0.1, fz], "Index-Tip": [-0.1, 0.2, fz * 0.9] },
      distributedLsb: { "Thumb-Tip": pts, "Index-Tip": pts },
      errorCode: 0,
      faultedFingers: [],
      isMock: false,
      sourceProvenance: "original_physical",
    },
    calibratedForcesN: { "Thumb-Tip": [0.2, 0.1, fz], "Index-Tip": [-0.1, 0.2, fz * 0.9] },
    calibratedTaxelsLsb: { "Thumb-Tip": pts, "Index-Tip": pts },
    calibrationId: "cal_test",
    calibrationValid: true,
  };
}

describe("Rerun Worker Mode geometry, HUD formatting, and controls", () => {
  it("builds 85-taxel curved dome coordinates, outward normals, and teal->amber->red ramp", () => {
    const dome = buildFingertipDomeGeometry(85);
    expect(dome.count).toBe(85);
    expect(dome.positions.length).toBe(85 * 3);
    expect(dome.normals.length).toBe(85 * 3);

    // Every normal is unit length and points outward (+z component > 0)
    for (let i = 0; i < 85; i++) {
      const nx = dome.normals[i * 3];
      const ny = dome.normals[i * 3 + 1];
      const nz = dome.normals[i * 3 + 2];
      expect(Math.hypot(nx, ny, nz)).toBeCloseTo(1.0, 5);
      expect(nz).toBeGreaterThan(0);
    }

    expect(pressureColorRgb(0)).toEqual([46, 128, 132]); // idle teal
    expect(pressureColorRgb(12.5)).toEqual([245, 196, 81]); // mid amber
    expect(pressureColorRgb(25)).toEqual([242, 78, 72]); // high red

    const vis = buildFingerVisualPayload({
      slug: "thumb_tip",
      dome,
      fzN: 3.1,
      shearN: 0.4,
      areaMm2: 75,
      taxelsLsb: Array.from({ length: 85 }, (_, i) => [1, -1, i < 10 ? 12 : 0]),
    });
    expect(vis.positions.length).toBe(85 * 3);
    expect(vis.arrow_origins.length).toBe(10 * 3);
    expect(vis.arrow_vectors.length).toBe(10 * 3);
  });

  it("localizes Worker Mode HUD, pilot banner, and language bar across EN, id-ID, ZH, and BM", () => {
    for (const lang of SUPPORTED_LANGUAGES) {
      const snap = makeSnapshot({ lang });
      const statusMd = formatWorkerStatusMarkdown(snap);
      const instrMd = formatWorkerInstructionMarkdown(snap);
      const langBar = formatWorkerLanguageBarMarkdown(lang);

      expect(statusMd).toContain("Bahasa Indonesia");
      expect(statusMd).toContain("English");
      expect(statusMd).toContain("中文");
      expect(statusMd).toContain("Bahasa Melayu");
      expect(statusMd).toContain("L/R Imbalance");
      expect(instrMd.length).toBeGreaterThan(10);
      expect(langBar).toContain("🟢");

      const banner = renderWorkerBannerRgba(snap, 64, 16);
      expect(banner.rgba.byteLength).toBe(64 * 16 * 4);
      const tile = renderWorkerControlTileRgba("Test", { width: 32, height: 16 });
      expect(tile.rgba.byteLength).toBe(32 * 16 * 4);
    }
  });

  it("cycles task, freshness, and product SKU cleanly and exposes demo simulation tiles only in demo mode", () => {
    expect(nextCollectorTask("freshness")).toBe("product_identity");
    expect(nextCollectorTask("product_identity")).toBe("freshness");
    expect(nextFreshnessLabel("", "freshness")).toBe("verified_fresh");
    expect(nextFreshnessLabel("verified_fresh", "freshness")).toBe("verified_stale");
    expect(nextFreshnessLabel("verified_stale", "product_identity")).toBe("");
    const firstProd = nextProductIdentity("");
    expect(firstProd.length).toBeGreaterThan(0);
    expect(nextProductIdentity(firstProd)).not.toBe(firstProd);

    expect(visibleControlKeys("real")).not.toContain("sim_soft");
    expect(visibleControlKeys("demo")).toContain("sim_soft");
    expect(visibleControlKeys("demo")).toContain("sim_firm");

    const demoSpecs = buildControlTileSpecs(makeControlState({ mode: "demo" }));
    expect(demoSpecs.map((s) => s.key)).toContain("sim_soft");
    expect(demoSpecs.map((s) => s.key)).toContain("lang_id");
    expect(languageCodeForControlKey("lang_id")).toBe("id");
    expect(languageCodeForControlKey("lang_zh")).toBe("zh");
    expect(languageCodeForControlKey("calibrate")).toBeNull();
  });
});

describe("RerunWorkerStreamController: selection_change, deduplication, throttling, and bounded-memory recycling", () => {
  it("opens a channel, collapses side panels, deduplicates HUD updates, and handles repeated selection_change clicks via token swap", () => {
    const mock = makeMockViewer();
    let clockMs = 1000;
    const ctrl = new RerunWorkerStreamController({
      viewer: mock.viewer,
      nowMs: () => clockMs,
    });

    ctrl.openFreshSession();
    expect(mock.channels.length).toBe(1);
    expect(mock.panelOverrides).toEqual([
      { panel: "blueprint", state: "collapsed" },
      { panel: "selection", state: "collapsed" },
      { panel: "time", state: "collapsed" },
    ]);

    ctrl.configureFingers(["Thumb-Tip", "Index-Tip"], 85);
    const snap = makeSnapshot();
    const ctl = makeControlState();
    ctrl.syncHudAndControls(snap, ctl);
    const packetsAfterFirstSync = mock.channels[0].packets.length;
    expect(packetsAfterFirstSync).toBeGreaterThan(10);

    // Calling syncHudAndControls with unchanged state must NOT send duplicate packets
    ctrl.syncHudAndControls(snap, ctl);
    expect(mock.channels[0].packets.length).toBe(packetsAfterFirstSync);

    // Clicking the active calibrate tile returns "calibrate" and swaps its entity path token
    const initialCalPath = ctrl.activeTilePathMap.get("calibrate")!;
    expect(initialCalPath).toMatch(/^worker\/controls\/calibrate\/\d+$/);

    const action1 = ctrl.handleSelectionChange([
      { type: "entity", entityPath: `/${initialCalPath}` },
    ]);
    expect(action1).toBe("calibrate");

    const swappedCalPath = ctrl.activeTilePathMap.get("calibrate")!;
    expect(swappedCalPath).not.toBe(initialCalPath);

    // Re-delivering the stale old path must be ignored (no double-trigger)
    expect(
      ctrl.handleSelectionChange([{ type: "entity", entityPath: `/${initialCalPath}` }]),
    ).toBeNull();

    // Clicking the new swapped path fires "calibrate" again!
    expect(
      ctrl.handleSelectionChange([{ type: "entity", entityPath: `/${swappedCalPath}` }]),
    ).toBe("calibrate");

    // Clicking a language tile triggers language switch
    const langIdPath = ctrl.activeTilePathMap.get("lang_id")!;
    expect(
      ctrl.handleSelectionChange([{ type: "entity", entityPath: `/${langIdPath}` }]),
    ).toBe("lang_id");

    // Non-control entity selections (e.g. clicking a 3D dome) are ignored cleanly
    expect(
      ctrl.handleSelectionChange([
        { type: "entity", entityPath: "/sensor/thumb_tip/surface/taxels" },
      ]),
    ).toBeNull();

    ctrl.dispose();
    expect(mock.channels[0].closed).toBe(true);
  });

  it("repaints only the control tiles whose label/accent changed (fast selection feedback)", () => {
    const mock = makeMockViewer();
    const ctrl = new RerunWorkerStreamController({ viewer: mock.viewer, nowMs: () => 0 });
    ctrl.openFreshSession();
    const snap = makeSnapshot();
    ctrl.syncHudAndControls(snap, makeControlState({ canUndo: false }));
    const before = new Map(ctrl.activeTilePathMap);
    const packetsBefore = mock.channels[0].packets.length;

    // Only the Undo tile changes (disabled -> red): exactly one Clear + one Image packet.
    ctrl.syncHudAndControls(snap, makeControlState({ canUndo: true }));
    const after = new Map(ctrl.activeTilePathMap);
    for (const [key, path] of before) {
      if (key === "undo") expect(after.get(key)).not.toBe(path);
      else expect(after.get(key)).toBe(path);
    }
    expect(mock.channels[0].packets.length - packetsBefore).toBe(2);

    // A language switch repaints every tile (labels change) and stays clickable.
    ctrl.syncHudAndControls({ ...snap, lang: "zh" }, makeControlState({ canUndo: true, lang: "zh" }));
    for (const [key, path] of after) {
      if (!key.startsWith("lang_")) expect(ctrl.activeTilePathMap.get(key)).not.toBe(path);
    }
    const langMs = ctrl.activeTilePathMap.get("lang_ms")!;
    expect(ctrl.handleSelectionChange([{ type: "entity", entityPath: `/${langMs}` }])).toBe("lang_ms");
    ctrl.dispose();
  });

  it("throttles 91 Hz tactile frames to 20 Hz and recycles the recording channel at maxVisualFramesPerSession", () => {
    const mock = makeMockViewer();
    let clockMs = 0;
    const ctrl = new RerunWorkerStreamController({
      viewer: mock.viewer,
      minFrameIntervalMs: 50, // 20 Hz visual cap
      maxVisualFramesPerSession: 5, // small cap to test clean recycling
      nowMs: () => clockMs,
    });

    ctrl.openFreshSession();
    ctrl.configureFingers(["Thumb-Tip", "Index-Tip"], 85);
    ctrl.syncHudAndControls(makeSnapshot(), makeControlState());

    // Push 25 frames at 91 Hz (11 ms apart = 0..264 ms -> sent at 0, 55, 110, 165, 220 ms = 5 frames)
    let sent = 0;
    for (let i = 0; i < 25; i++) {
      clockMs = i * 11;
      if (ctrl.pushTactileFrame(makeCalibratedFrame(clockMs / 1000, 1.8))) {
        sent += 1;
      }
    }
    expect(sent).toBe(5);
    expect(ctrl.recyclesCount).toBe(0);
    expect(mock.channels.length).toBe(1);

    // One more frame past the 50 ms throttle hits maxVisualFramesPerSession -> recycles channel cleanly!
    clockMs += 60;
    expect(ctrl.pushTactileFrame(makeCalibratedFrame(clockMs / 1000, 2.2))).toBe(true);
    expect(ctrl.recyclesCount).toBe(1);
    expect(mock.closedTargets).toEqual(["current"]);
    expect(mock.channels.length).toBe(2);
    expect(mock.channels[0].closed).toBe(true);
    expect(mock.channels[1].closed).toBe(false);
    expect(ctrl.currentVisualFrameCount).toBe(1);

    ctrl.dispose();
  });
});
