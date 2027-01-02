import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildFingerVisualPayload,
  buildFingertipDomeGeometry,
  createRrdSession,
  initRrdEncoderFromBytes,
  renderWorkerBannerRgba,
  renderWorkerControlTileRgba,
  type WorkerHudSnapshot,
} from "@/lib/rerun";

const WEB_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_ROOT, "..");
const ENCODER_WASM_PATH = path.join(WEB_ROOT, "public", "rerun", "rrd_encoder_bg.wasm");

function findPythonWithRerun(): { pythonBin: string; rerunCli: string | null } | null {
  const candidates: string[] = [];
  if (process.env.PAXINI_PYTHON?.trim()) {
    candidates.push(process.env.PAXINI_PYTHON.trim());
  }
  candidates.push(path.join(REPO_ROOT, ".venv", "bin", "python"));
  candidates.push("python3");

  for (const py of candidates) {
    if (py !== "python3" && !existsSync(py)) continue;
    try {
      execFileSync(py, ["-c", "import rerun, rerun_bindings"], {
        cwd: REPO_ROOT,
        stdio: "ignore",
      });
      const maybeCli =
        py === "python3" ? "rerun" : path.join(path.dirname(py), "rerun");
      const hasCli =
        maybeCli === "rerun" ? true : existsSync(maybeCli);
      return { pythonBin: py, rerunCli: hasCli ? maybeCli : null };
    } catch {
      continue;
    }
  }
  return null;
}

const RERUN_ENV = findPythonWithRerun();
const REQUIRE_PYTHON_INTEROP =
  Boolean(process.env.CI) || process.env.PAXINI_REQUIRE_PYTHON_INTEROP === "1";
const rerunInteropIt = !RERUN_ENV && !REQUIRE_PYTHON_INTEROP ? it.skip : it;

function sampleSnapshot(): WorkerHudSnapshot {
  return {
    lang: "en",
    mode: "real",
    instructionKey: "pinch_bread",
    instructionKind: "action",
    feedbackKind: "success",
    feedbackKey: "sample_recorded",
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
    nextSpecimenId: "B20261228-01-S0002",
    accepted: 1,
    rejected: 0,
    syncStatus: "queued_offline",
    syncPending: 1,
    demoCount: 0,
    recordingArmed: true,
    pinchPhase: "idle",
    labelProblems: [],
    liveMetrics: [
      { name: "Thumb-Tip", fzN: 2.4, shearN: 0.45, areaMm2: 92.5, peakKpa: 185 },
      { name: "Index-Tip", fzN: 2.2, shearN: 0.41, areaMm2: 88.0, peakKpa: 170 },
    ],
    lastPinch: {
      kind: "accepted",
      specimenId: "B20261228-01-S0001",
      peakFzN: 2.6,
      crackleDrops: 3,
      maxShearN: 0.5,
      maxAreaMm2: 96,
      maxPeakKpa: 192,
      contactDurationS: 1.2,
    },
    shiftId: "20261228_web_test",
  };
}

describe("WASM RRD 0.47.0 encoder output & Python rerun SDK verification", () => {
  it("initializes from public/rerun/rrd_encoder_bg.wasm and emits RRF2-framed .rrd bytes", () => {
    expect(existsSync(ENCODER_WASM_PATH)).toBe(true);
    initRrdEncoderFromBytes(readFileSync(ENCODER_WASM_PATH));

    const session = createRrdSession("paxini_worker_web", "rec_unit_01");
    try {
      const initBytes = session.encodeSessionInit();
      expect(Buffer.from(initBytes.slice(0, 4)).toString("ascii")).toBe("RRF2");

      const bpBytes = session.encodeWorkerBlueprint({
        app_title: "Paxini Grip · Worker Mode",
        instruction_title: "Instruction",
        tactile_title: "Live touch",
        worker_title: "Worker",
        force_title: "Fz (N)",
        fingers: [
          { name: "Thumb-Tip", slug: "thumb_tip" },
          { name: "Index-Tip", slug: "index_tip" },
        ],
        control_keys: ["calibrate", "record", "undo", "task", "condition", "product"],
        language_keys: ["lang_id", "lang_en", "lang_zh", "lang_ms"],
        banner: true,
      });
      expect(Buffer.from(bpBytes.slice(0, 4)).toString("ascii")).toBe("RRF2");
      expect(bpBytes.byteLength).toBeGreaterThan(1000);

      const dome = buildFingertipDomeGeometry(85);
      const payload = buildFingerVisualPayload({
        slug: "thumb_tip",
        dome,
        fzN: 2.4,
        shearN: 0.45,
        areaMm2: 92.5,
        taxelsLsb: Array.from({ length: 85 }, (_, i) => [
          i < 20 ? 2 : 0,
          i < 20 ? -1 : 0,
          i < 20 ? 12 : 0,
        ]),
      });
      const frameBytes = session.encodeTactileFrame(0.25, [payload]);
      expect(Buffer.from(frameBytes.slice(0, 4)).toString("ascii")).toBe("RRF2");
      expect(frameBytes.byteLength).toBeGreaterThan(2000);
    } finally {
      session.free();
    }
  });

  rerunInteropIt(
    "produces .rrd and .rbl bytes verified by Python rerun 0.47.0 SDK & CLI with expected entities and archetypes",
    () => {
      if (!RERUN_ENV) {
        throw new Error(
          "Python rerun verification required, but Python with rerun + rerun_bindings was not found.",
        );
      }
      initRrdEncoderFromBytes(readFileSync(ENCODER_WASM_PATH));

      const session = createRrdSession("paxini_worker_web", "rec_py_verify_01");
      const tmpDir = mkdtempSync(path.join(tmpdir(), "paxini-rrd-interop-"));
      try {
        const dome = buildFingertipDomeGeometry(85);
        const snap = sampleSnapshot();
        const bannerImg = renderWorkerBannerRgba(snap, 64, 16);
        const tileImg = renderWorkerControlTileRgba("Calibrate", {
          accent: "mint",
          width: 32,
          height: 16,
        });

        const artifacts: Record<string, Uint8Array> = {
          "blueprint.rbl": session.encodeWorkerBlueprint({
            app_title: "Paxini Grip · Worker Mode",
            instruction_title: "Instruction",
            tactile_title: "Live touch",
            worker_title: "Worker",
            force_title: "Fz (N)",
            fingers: [
              { name: "Thumb-Tip", slug: "thumb_tip" },
              { name: "Index-Tip", slug: "index_tip" },
            ],
            control_keys: ["calibrate", "record", "undo", "task", "condition", "product"],
            language_keys: ["lang_id", "lang_en", "lang_zh", "lang_ms"],
            banner: true,
          }),
          "series.rrd": session.encodeSeriesLinesStatic(
            "signals/fz/thumb_tip",
            "S1 · Thumb-Tip",
            [68, 206, 188],
            2.0,
          ),
          "shell.rrd": session.encodeShellPoints3DStatic(
            "sensor/thumb_tip/surface/shell",
            dome.positions,
            [34, 72, 78],
            0.22,
          ),
          "status.rrd": session.encodeTextDocument(
            "worker/status",
            0.1,
            "## Paxini Grip · Worker Mode\nReady",
          ),
          "banner.rrd": session.encodeImage(
            "worker/banner",
            0.1,
            bannerImg.width,
            bannerImg.height,
            bannerImg.rgba,
          ),
          "tile.rrd": session.encodeImageStatic(
            "worker/controls/calibrate/1",
            tileImg.width,
            tileImg.height,
            tileImg.rgba,
          ),
          "clear.rrd": session.encodeClearStatic("worker/controls/calibrate/1"),
          "tactile.rrd": session.encodeTactileFrame(0.25, [
            buildFingerVisualPayload({
              slug: "thumb_tip",
              dome,
              fzN: 2.4,
              shearN: 0.45,
              areaMm2: 92.5,
              taxelsLsb: Array.from({ length: 85 }, (_, i) => [
                i < 25 ? 3 : 0,
                i < 25 ? -2 : 0,
                i < 25 ? 14 : 0,
              ]),
            }),
            buildFingerVisualPayload({
              slug: "index_tip",
              dome,
              fzN: 2.1,
              shearN: 0.38,
              areaMm2: 80.0,
              taxelsLsb: Array.from({ length: 85 }, (_, i) => [
                i < 20 ? -2 : 0,
                i < 20 ? 1 : 0,
                i < 20 ? 10 : 0,
              ]),
            }),
          ]),
        };

        for (const [filename, bytes] of Object.entries(artifacts)) {
          const fullPath = path.join(tmpDir, filename);
          writeFileSync(fullPath, bytes);
          if (RERUN_ENV.rerunCli) {
            execFileSync(RERUN_ENV.rerunCli, ["rrd", "verify", fullPath], {
              cwd: REPO_ROOT,
              stdio: "pipe",
            });
          }
        }

        // Inspect decoded stores, entities, and components via Python rerun_bindings.RrdReaderInternal
        const pyInspect = `
import json, sys
from pathlib import Path
import rerun_bindings as rb

tmp = Path(sys.argv[1])
summary = {}
for name in ("blueprint.rbl", "series.rrd", "shell.rrd", "status.rrd", "banner.rrd", "tile.rrd", "clear.rrd", "tactile.rrd"):
    reader = rb.RrdReaderInternal(str(tmp / name))
    entries = reader.store_entries()
    entities = {}
    for entry in entries:
        store = reader.store(entry)
        schema = store.schema()
        for col in schema.component_columns():
            ep = str(col.entity_path)
            entities.setdefault(ep, []).append(str(col.component))
    summary[name] = {
        "n_stores": len(entries),
        "entities": {k: sorted(set(v)) for k, v in entities.items()},
    }
print(json.dumps(summary))
`;
        const stdout = execFileSync(RERUN_ENV.pythonBin, ["-c", pyInspect, tmpDir], {
          cwd: REPO_ROOT,
          encoding: "utf-8",
        });
        const decoded = JSON.parse(stdout) as Record<
          string,
          { n_stores: number; entities: Record<string, string[]> }
        >;

        // Verify blueprint entities & components
        expect(decoded["blueprint.rbl"].n_stores).toBe(1);
        expect(decoded["blueprint.rbl"].entities["/viewport"]).toEqual(
          expect.arrayContaining([
            "ViewportBlueprint:root_container",
            "ViewportBlueprint:auto_layout",
            "ViewportBlueprint:auto_views",
          ]),
        );
        expect(decoded["blueprint.rbl"].entities["/time_panel"]).toContain(
          "TimePanelBlueprint:state",
        );
        expect(decoded["blueprint.rbl"].entities["/blueprint_panel"]).toContain(
          "PanelBlueprint:state",
        );
        expect(decoded["blueprint.rbl"].entities["/selection_panel"]).toContain(
          "PanelBlueprint:state",
        );

        // Verify SeriesLines, Shell Points3D, TextDocument, Banner/Tile Images, Clear
        expect(decoded["series.rrd"].entities["/signals/fz/thumb_tip"]).toEqual(
          expect.arrayContaining([
            "SeriesLines:colors",
            "SeriesLines:names",
            "SeriesLines:widths",
          ]),
        );
        expect(decoded["shell.rrd"].entities["/sensor/thumb_tip/surface/shell"]).toEqual(
          expect.arrayContaining(["Points3D:positions", "Points3D:colors", "Points3D:radii"]),
        );
        expect(decoded["status.rrd"].entities["/worker/status"]).toContain(
          "TextDocument:text",
        );
        expect(decoded["banner.rrd"].entities["/worker/banner"]).toContain("Image:buffer");
        expect(decoded["tile.rrd"].entities["/worker/controls/calibrate/1"]).toContain(
          "Image:buffer",
        );
        expect(decoded["clear.rrd"].entities["/worker/controls/calibrate/1"]).toContain(
          "Clear:is_recursive",
        );

        // Verify full multi-finger tactile frame (Points3D + Arrows3D + Scalars)
        const tac = decoded["tactile.rrd"].entities;
        for (const slug of ["thumb_tip", "index_tip"]) {
          expect(tac[`/signals/fz/${slug}`]).toContain("Scalars:scalars");
          expect(tac[`/signals/shear/${slug}`]).toContain("Scalars:scalars");
          expect(tac[`/signals/area/${slug}`]).toContain("Scalars:scalars");
          expect(tac[`/sensor/${slug}/surface/taxels`]).toEqual(
            expect.arrayContaining(["Points3D:positions", "Points3D:colors", "Points3D:radii"]),
          );
          expect(tac[`/sensor/${slug}/surface/arrows`]).toEqual(
            expect.arrayContaining([
              "Arrows3D:origins",
              "Arrows3D:vectors",
              "Arrows3D:colors",
              "Arrows3D:radii",
            ]),
          );
        }
      } finally {
        session.free();
        rmSync(tmpDir, { recursive: true, force: true });
      }
    },
    30_000,
  );
});
