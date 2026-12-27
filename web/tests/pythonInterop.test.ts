import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildEpisodeBundle,
  packShiftArchive,
  type BuiltEpisodeBundle,
} from "@/lib/archive";
import {
  AUTO_PUSH_HEAD,
  DATA_TYPE_DISTRIBUTED,
  DATA_TYPE_RESULTANT,
  buildAutoPushConfig,
  buildHsCalibrateFrame,
  computeLrc,
  decodeAutoPushFrame,
  toHex,
} from "@/lib/protocol";
import { makeSyntheticCapturedPinch } from "./fixtures";

const REPO_ROOT = path.resolve(__dirname, "..", "..");

function findPythonWithPaxiniDeps(): string | null {
  const candidates = [
    path.join(REPO_ROOT, ".venv", "bin", "python"),
    path.resolve(REPO_ROOT, "..", "fix-paxini-worker-e2e-t-8ab2f3c58a23a948", ".venv", "bin", "python"),
    path.resolve(REPO_ROOT, "..", "..", "..", "Desktop", "paxini-grip", ".venv", "bin", "python"),
    "python3",
  ];
  for (const py of candidates) {
    if (py !== "python3" && !existsSync(py)) continue;
    try {
      execFileSync(py, ["-c", "import numpy, scipy, paxini_grip"], {
        cwd: REPO_ROOT,
        stdio: "ignore",
      });
      return py;
    } catch {
      continue;
    }
  }
  return null;
}

const PYTHON_BIN = findPythonWithPaxiniDeps();

describe("Cross-language interop with Python GEN4 protocol, Lightsail sync & task trainer", () => {
  it.skipIf(!PYTHON_BIN)(
    "matches Python paxini_grip.protocol byte-for-byte on calibration frame and 2x85 GEN4 auto-push packet",
    () => {
      // Active: Ring-Tip (14), Little-Tip (18), 85 taxels each
      const bitmap = new Uint8Array([0x00, 1 << 6, 1 << 2, 0x00]);
      const counts = new Uint8Array(56);
      counts[14 * 2] = 85;
      counts[18 * 2] = 85;
      const cfg = buildAutoPushConfig(
        bitmap,
        DATA_TYPE_RESULTANT | DATA_TYPE_DISTRIBUTED,
        counts,
      );

      // Build deterministic 2 x (6 + 85*3) = 522 byte payload
      const payload = new Uint8Array(522);
      // Ring-Tip resultant: Fx=-14, Fy=9, Fz=48
      payload[0] = (-14) & 0xff;
      payload[2] = 9;
      payload[4] = 48;
      for (let i = 0; i < 85; i++) {
        const base = 6 + i * 3;
        payload[base] = (i % 7 - 3) & 0xff;
        payload[base + 1] = (i % 5 - 2) & 0xff;
        payload[base + 2] = (i * 3) % 40;
      }
      // Little-Tip resultant: Fx=11, Fy=-19, Fz=63
      const off2 = 6 + 85 * 3;
      payload[off2] = 11;
      payload[off2 + 2] = (-19) & 0xff;
      payload[off2 + 4] = 63;
      for (let i = 0; i < 85; i++) {
        const base = off2 + 6 + i * 3;
        payload[base] = (i % 9 - 4) & 0xff;
        payload[base + 1] = (i % 3 - 1) & 0xff;
        payload[base + 2] = (i * 5) % 50;
      }

      const validLen = payload.length + 1;
      const rawFrame = new Uint8Array(6 + payload.length + 1);
      rawFrame[0] = AUTO_PUSH_HEAD[0];
      rawFrame[1] = AUTO_PUSH_HEAD[1];
      rawFrame[2] = 0x00;
      rawFrame[3] = validLen & 0xff;
      rawFrame[4] = (validLen >> 8) & 0xff;
      rawFrame[5] = 0x00;
      rawFrame.set(payload, 6);
      rawFrame[6 + payload.length] = computeLrc(
        rawFrame.subarray(0, 6 + payload.length),
      );

      const tsDecoded = decodeAutoPushFrame(rawFrame, cfg);
      const tsCalHex = toHex(buildHsCalibrateFrame());

      const pyScript = `
import json, sys
from paxini_grip.protocol import (
    AutoPushLayout, build_hs_calibrate_frame, parse_active_modules, parse_auto_push
)

raw = bytes.fromhex(sys.argv[1])
bitmap = bytes.fromhex(sys.argv[2])
active = parse_active_modules(bitmap)
layout = AutoPushLayout(
    active_modules=active,
    has_resultant=True,
    has_distributed=True,
    point_counts={m: 85 for m in active},
)
pkt = parse_auto_push(raw)
decoded = layout.decode_payload(pkt.payload)
out = {
    "cal_hex": build_hs_calibrate_frame().hex(),
    "error_code": pkt.error_code,
    "modules": {
        name: {
            "res_n": list(res_n),
            "dist_0": [round(float(x), 4) for x in dist[0].tolist()],
            "dist_84": [round(float(x), 4) for x in dist[84].tolist()],
            "n_points": int(dist.shape[0]),
        }
        for name, (res_n, dist) in decoded.items()
    },
}
print(json.dumps(out))
`;

      const pyOut = JSON.parse(
        execFileSync(
          PYTHON_BIN!,
          ["-c", pyScript, toHex(rawFrame), toHex(bitmap)],
          { cwd: REPO_ROOT, encoding: "utf-8" },
        ),
      );

      expect(tsCalHex).toBe(pyOut.cal_hex);
      expect(tsDecoded.errorCode).toBe(pyOut.error_code);

      for (const name of ["Ring-Tip", "Little-Tip"]) {
        const tsMod = tsDecoded.modules[name];
        const pyMod = pyOut.modules[name];
        expect(tsMod.resultantN).toEqual(pyMod.res_n);
        expect(tsMod.nPoints).toBe(pyMod.n_points);
        expect(
          [
            Math.round(tsMod.distributedN[0] * 10000) / 10000,
            Math.round(tsMod.distributedN[1] * 10000) / 10000,
            Math.round(tsMod.distributedN[2] * 10000) / 10000,
          ],
        ).toEqual(pyMod.dist_0);
        const last = 84 * 3;
        expect(
          [
            Math.round(tsMod.distributedN[last] * 10000) / 10000,
            Math.round(tsMod.distributedN[last + 1] * 10000) / 10000,
            Math.round(tsMod.distributedN[last + 2] * 10000) / 10000,
          ],
        ).toEqual(pyMod.dist_84);
      }
    },
  );

  it.skipIf(!PYTHON_BIN)(
    "produces a web shift zip accepted end-to-end by Lightsail paxini_data_sync and task_training (freshness candidate)",
    async () => {
      // Build 4 unique fresh specimens + 4 unique stale specimens (2 touches each = 16 episodes)
      const episodes: BuiltEpisodeBundle[] = [];
      let seq = 1;
      for (let i = 1; i <= 4; i++) {
        for (let k = 0; k < 2; k++) {
          episodes.push(
            await buildEpisodeBundle({
              pinch: makeSyntheticCapturedPinch({
                stiff: false,
                seed: 100 + i * 20 + k,
                isMock: false,
              }),
              selection: {
                task: "freshness",
                freshness: "verified_fresh",
                productIdentity: "white_sandwich_bread",
                batchId: "B20261227-WEB-FRESH",
                specimenId: `WEB-FRESH-S${String(i).padStart(3, "0")}`,
                operatorId: "web_operator_01",
                deviceId: "ADAPTER_FW02.40",
              },
              firmwareVersion: "ADAPTER_FW02.40",
              shiftId: "20261227_web_e2e",
              episodeSeq: seq++,
              recordedAtUtc: `2026-12-27T12:00:${String(seq).padStart(2, "0")}.000Z`,
            }),
          );
          episodes.push(
            await buildEpisodeBundle({
              pinch: makeSyntheticCapturedPinch({
                stiff: true,
                seed: 500 + i * 20 + k,
                isMock: false,
              }),
              selection: {
                task: "freshness",
                freshness: "verified_stale",
                productIdentity: "white_sandwich_bread",
                batchId: "B20261227-WEB-STALE",
                specimenId: `WEB-STALE-S${String(i).padStart(3, "0")}`,
                operatorId: "web_operator_01",
                deviceId: "ADAPTER_FW02.40",
              },
              firmwareVersion: "ADAPTER_FW02.40",
              shiftId: "20261227_web_e2e",
              episodeSeq: seq++,
              recordedAtUtc: `2026-12-27T12:01:${String(seq).padStart(2, "0")}.000Z`,
            }),
          );
        }
      }

      const packed = await packShiftArchive({
        episodes,
        shiftId: "20261227_web_e2e",
        workerId: "op_web_e2e",
        dateUtc: "2026-12-27",
      });

      const tmpDir = mkdtempSync(path.join(tmpdir(), "paxini-web-interop-"));
      try {
        const zipPath = path.join(tmpDir, "20261227_web_e2e.zip");
        writeFileSync(zipPath, packed.zipBytes);

        const pyScript = `
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from paxini_grip.episode_qc import (
    compute_raw_tactile_sha256_from_npz,
    compute_active_contact_tactile_sha256_from_npz,
)
from paxini_grip.hf_sync import unpack_shift_archives
from paxini_grip.task_training import (
    load_task_samples_from_dataset_dirs,
    train_and_evaluate_task,
)
from paxini_grip.worker_collection_schema import validate_worker_collection_record

zip_path = Path(sys.argv[1])
work_dir = Path(sys.argv[2])

# 1. Inspect via Lightsail deploy/paxini_data_sync.py::_inspect_zip
spec = importlib.util.spec_from_file_location("paxini_data_sync", Path("deploy/paxini_data_sync.py"))
sync_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync_mod)
inspected = sync_mod._inspect_zip(zip_path, is_baseline=False)

# 2. Unpack via paxini_grip.hf_sync.unpack_shift_archives
dataset_dirs = unpack_shift_archives([zip_path], work_dir / "unpacked")

# 3. Verify .npz loading + byte-exact SHA-256 parity + canonical v2.0.0 schema validation
hash_matches = 0
active_hash_matches = 0
schema_errors = []
for d in dataset_dirs:
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for ep in man["episodes"]:
        npz_p = d / ep["npz_file"]
        meta_p = d / ep["meta_file"]
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        with np.load(npz_p) as z:
            assert z["tactile_taxels"].dtype == np.int16
            assert z["resultant_wrench"].dtype == np.float32
            assert z["timestamps_s"].dtype == np.float64
            assert z["phase_labels"].dtype == np.int8
        py_raw_sha = compute_raw_tactile_sha256_from_npz(npz_p)
        py_act_sha = compute_active_contact_tactile_sha256_from_npz(npz_p)
        if py_raw_sha == meta["raw_tactile_sha256"]:
            hash_matches += 1
        if py_act_sha == meta["active_contact_tactile_sha256"]:
            active_hash_matches += 1
        errs = validate_worker_collection_record(meta["worker_collection_record"])
        schema_errors.extend(errs)

# 4. Load & train freshness candidate in strict collection-only mode
samples, load_meta = load_task_samples_from_dataset_dirs(dataset_dirs)
train_res = train_and_evaluate_task(
    "freshness",
    samples,
    models_root=work_dir / "models",
    pilot_collection_only=True,
    allow_auto_promote=False,
)

print(json.dumps({
    "inspect_valid": inspected["valid"],
    "inspect_episode_count": inspected["episode_count"],
    "inspect_skipped_non_physical": inspected["skipped_non_physical"],
    "inspect_unique_specimens": len(inspected["specimens"]),
    "hash_matches": hash_matches,
    "active_hash_matches": active_hash_matches,
    "schema_errors": schema_errors,
    "loaded_samples": len(samples),
    "train_status": train_res.status,
    "train_promoted": train_res.promoted,
    "train_accuracy": train_res.candidate_metrics["accuracy"] if train_res.candidate_metrics else None,
    "artifact_exists": bool(train_res.artifact_path and Path(train_res.artifact_path).exists()),
}))
`;

        const result = JSON.parse(
          execFileSync(PYTHON_BIN!, ["-c", pyScript, zipPath, tmpDir], {
            cwd: REPO_ROOT,
            encoding: "utf-8",
          }),
        );

        expect(result.inspect_valid).toBe(true);
        expect(result.inspect_episode_count).toBe(16);
        expect(result.inspect_skipped_non_physical).toBe(0);
        expect(result.inspect_unique_specimens).toBe(8);
        expect(result.hash_matches).toBe(16);
        expect(result.active_hash_matches).toBe(16);
        expect(result.schema_errors).toEqual([]);
        expect(result.loaded_samples).toBe(16);
        expect(result.train_status).toBe("HELD_COLLECTION_ONLY_MODE");
        expect(result.train_promoted).toBe(false);
        expect(result.train_accuracy).toBeGreaterThanOrEqual(0.85);
        expect(result.artifact_exists).toBe(true);
      } finally {
        rmSync(tmpDir, { recursive: true, force: true });
      }
    },
    30_000,
  );
});
