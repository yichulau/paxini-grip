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
import { validateShiftArchiveBytes } from "@/lib/server";
import { makeSyntheticCapturedPinch } from "./fixtures";

const REPO_ROOT = path.resolve(__dirname, "..", "..");

function findPythonWithPaxiniDeps(): string | null {
  const candidates: string[] = [];
  if (process.env.PAXINI_PYTHON?.trim()) {
    candidates.push(process.env.PAXINI_PYTHON.trim());
  }
  candidates.push(path.join(REPO_ROOT, ".venv", "bin", "python"));
  candidates.push("python3");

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
const REQUIRE_PYTHON_INTEROP =
  Boolean(process.env.CI) || process.env.PAXINI_REQUIRE_PYTHON_INTEROP === "1";

function requirePythonBin(): string {
  if (!PYTHON_BIN) {
    throw new Error(
      "Python interop test required (CI or PAXINI_REQUIRE_PYTHON_INTEROP=1), " +
        "but no Python with numpy/scipy/paxini_grip was found via PAXINI_PYTHON, <repo>/.venv/bin/python, or python3.",
    );
  }
  return PYTHON_BIN;
}

const interopIt = !PYTHON_BIN && !REQUIRE_PYTHON_INTEROP ? it.skip : it;

describe("Cross-language interop with current master Python protocol, hf_sync, Lightsail sync & trainer", () => {
  interopIt(
    "matches Python paxini_grip.protocol byte-for-byte on calibration frame and 2x85 GEN4 auto-push packet",
    () => {
      const pythonBin = requirePythonBin();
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
          pythonBin,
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

  interopIt(
    "matches paxini_grip/hf_sync.py hashes byte-for-byte (incl. undone corrections.jsonl) and runs end-to-end through Lightsail sync + scheduled trainer",
    async () => {
      const pythonBin = requirePythonBin();
      // Build 4 unique fresh specimens + 4 unique stale specimens (2 touches each = 16 active episodes)
      // PLUS 1 undone episode (should emit `<finger_slug>/corrections.jsonl` and be cleanly excluded by sync & trainer!)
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

      // Add 1 undone episode that must write corrections.jsonl and be excluded from training
      const undoneEp = await buildEpisodeBundle({
        pinch: makeSyntheticCapturedPinch({
          stiff: true,
          seed: 999,
          isMock: false,
        }),
        selection: {
          task: "freshness",
          freshness: "verified_fresh",
          productIdentity: "white_sandwich_bread",
          batchId: "B20261227-WEB-UNDO",
          specimenId: "WEB-UNDO-S001",
          operatorId: "web_operator_01",
          deviceId: "ADAPTER_FW02.40",
        },
        firmwareVersion: "ADAPTER_FW02.40",
        shiftId: "20261227_web_e2e",
        episodeSeq: seq++,
        recordedAtUtc: "2026-12-27T12:02:00.000Z",
      });
      undoneEp.undone = true;
      undoneEp.undoneAtUtc = "2026-12-27T12:02:05.000Z";
      episodes.push(undoneEp);

      const packed = await packShiftArchive({
        episodes,
        shiftId: "20261227_web_e2e",
        workerId: "op_web_e2e",
        dateUtc: "2026-12-27",
        packedAtUtc: "2026-12-27T12:03:00.000Z",
      });

      // Server-side archive validator must accept this shift including corrections.jsonl
      const serverValidated = validateShiftArchiveBytes(packed.zipBytes, {
        dateUtcHeader: "2026-12-27",
        shiftIdHeader: "20261227_web_e2e",
        expectedZipSha256: packed.zipSha256,
      });
      expect(serverValidated.episodeCount).toBe(17);

      const tmpDir = mkdtempSync(path.join(tmpdir(), "paxini-web-interop-"));
      try {
        const zipPath = path.join(tmpDir, "20261227_web_e2e.zip");
        writeFileSync(zipPath, packed.zipBytes);

        const pyScript = `
import hashlib, importlib.util, json, os, shutil, sys, zipfile
from pathlib import Path
import numpy as np
from paxini_grip.episode_qc import (
    compute_raw_tactile_sha256_from_npz,
    compute_active_contact_tactile_sha256_from_npz,
)
from paxini_grip.hf_sync import (
    DEFAULT_PUBLIC_DATASET_REPO,
    LocalStagingHFBackend,
    pack_shift_archive,
    unpack_shift_archives,
)
from paxini_grip.worker_collection_schema import validate_worker_collection_record

zip_path = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
repo_root = Path.cwd()

# 1. Extract web shift zip into a clean directory (without shift_meta.json) and re-pack
#    with Python paxini_grip.hf_sync.pack_shift_archive to assert BYTE-EXACT hash parity!
web_extract = work_dir / "web_extract"
with zipfile.ZipFile(zip_path, "r") as zf:
    web_shift_meta = json.loads(zf.read("shift_meta.json"))
    for name in zf.namelist():
        if name == "shift_meta.json":
            continue
        dest = web_extract / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zf.read(name))

py_repacked = pack_shift_archive(
    web_extract,
    work_dir / "py_repacked.zip",
    worker_id=web_shift_meta["worker_id"],
    shift_id=web_shift_meta["shift_id"],
    mode=web_shift_meta["mode"],
)

# 2. Verify every .npz, tactile hashes, and canonical schema v2.0.0 validation
dataset_dirs = unpack_shift_archives([zip_path], work_dir / "unpacked")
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
        if compute_raw_tactile_sha256_from_npz(npz_p) == meta["raw_tactile_sha256"]:
            hash_matches += 1
        if compute_active_contact_tactile_sha256_from_npz(npz_p) == meta["active_contact_tactile_sha256"]:
            active_hash_matches += 1
        schema_errors.extend(validate_worker_collection_record(meta["worker_collection_record"]))

# 3. Full Lightsail run_data_sync() (tokenless public pull via LocalStagingHFBackend)
#    + run_scheduled_trainer() (collection-only pilot mode)!
for k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "PAXINI_HF_CENTRAL_TRAINING_TOKEN", "HF_CENTRAL_TRAINING_TOKEN"):
    os.environ.pop(k, None)
os.environ["PAXINI_PILOT_COLLECTION_ONLY"] = "1"
os.environ["PAXINI_HF_PUSH_ENABLED"] = "false"

staging = LocalStagingHFBackend(work_dir / "hf_staging")
staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)
staging.upload_file(
    path_or_fileobj=str(zip_path),
    path_in_repo="shifts/2026-12-27/20261227_web_e2e.zip",
    repo_id=DEFAULT_PUBLIC_DATASET_REPO,
    repo_type="dataset",
    commit_message="Upload web shift",
)

var_dir = work_dir / "var_lib_paxini"
log_dir = work_dir / "var_log_paxini"
prod_model = var_dir / "models" / "production" / "paper_bag_tacnet.npz"
prod_model.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(repo_root / "models" / "paper_bag_tacnet.npz", prod_model)
shutil.copy2(repo_root / "models" / "paper_bag_tacnet_meta.json", prod_model.with_name("paper_bag_tacnet_meta.json"))
prod_sha_before = hashlib.sha256(prod_model.read_bytes()).hexdigest()

sync_spec = importlib.util.spec_from_file_location("paxini_data_sync", repo_root / "deploy" / "paxini_data_sync.py")
sync_mod = importlib.util.module_from_spec(sync_spec)
sync_spec.loader.exec_module(sync_mod)

trainer_spec = importlib.util.spec_from_file_location("paxini_trainer", repo_root / "deploy" / "paxini_trainer.py")
trainer_mod = importlib.util.module_from_spec(trainer_spec)
trainer_spec.loader.exec_module(trainer_mod)

sync_state = sync_mod.run_data_sync(
    var_dir=var_dir,
    log_dir=log_dir,
    dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
    specimen_trigger=100,
    api_client=staging,
)

trainer_rc = trainer_mod.run_scheduled_trainer(
    repo_dir=repo_root,
    venv_python=Path(sys.executable),
    var_dir=var_dir,
    log_dir=log_dir,
    specimen_trigger=100,
    pilot_collection_only=True,
    hf_push_enabled=False,
)

trainer_state = json.loads((var_dir / "state" / "trainer_state.json").read_text(encoding="utf-8"))
task_summary = json.loads((var_dir / "reports" / "task_training_summary.json").read_text(encoding="utf-8"))
prod_sha_after = hashlib.sha256(prod_model.read_bytes()).hexdigest()

print("__RESULT_JSON__" + json.dumps({
    "web_shift_content_sha256": web_shift_meta["shift_content_sha256"],
    "py_shift_content_sha256": py_repacked["shift_content_sha256"],
    "web_corrections_count": web_shift_meta["corrections_count"],
    "py_corrections_count": py_repacked["corrections_count"],
    "web_corrections_sha256": web_shift_meta["corrections_sha256"],
    "py_corrections_sha256": py_repacked["corrections_sha256"],
    "web_episode_state_hashes": web_shift_meta["episode_state_hashes"],
    "py_episode_state_hashes": py_repacked["episode_state_hashes"],
    "web_source_provenance_counts": web_shift_meta["source_provenance_counts"],
    "py_source_provenance_counts": py_repacked["source_provenance_counts"],
    "hash_matches": hash_matches,
    "active_hash_matches": active_hash_matches,
    "schema_errors": schema_errors,
    "sync_mode": sync_state["sync_mode"],
    "hf_status": sync_state["hf_status"],
    "hf_token_present": sync_state["hf_token_present"],
    "invalid_archive_count": sync_state["invalid_archive_count"],
    "skipped_non_physical_episodes": sync_state["skipped_non_physical_episodes"],
    "skipped_unverified_episodes": sync_state["skipped_unverified_episodes"],
    "total_dedup_episodes": sync_state["total_dedup_episodes"],
    "total_unique_specimens": sync_state["total_unique_specimens"],
    "task_retrain_trigger_ready": sync_state["task_retrain_trigger_ready"],
    "task_ready_tasks": sync_state["task_ready_tasks"],
    "freshness_specimens_by_class": sync_state["task_data_gates"]["freshness"]["unique_specimens_by_class"],
    "trainer_rc": trainer_rc,
    "trainer_last_action": trainer_state["last_action"],
    "freshness_train_status": task_summary["task_results"]["freshness"]["status"],
    "freshness_promoted": task_summary["task_results"]["freshness"]["promoted"],
    "freshness_accuracy": task_summary["task_results"]["freshness"]["candidate_metrics"]["accuracy"],
    "prod_sha_unchanged": prod_sha_before == prod_sha_after,
}))
`;

        const stdout = execFileSync(pythonBin, ["-c", pyScript, zipPath, tmpDir], {
          cwd: REPO_ROOT,
          encoding: "utf-8",
        });
        const markerLine = stdout
          .split(/\r?\n/)
          .find((ln) => ln.startsWith("__RESULT_JSON__"));
        expect(markerLine).toBeTruthy();
        const result = JSON.parse(markerLine!.slice("__RESULT_JSON__".length));

        // Exact hash & metadata parity against paxini_grip/hf_sync.py::pack_shift_archive
        expect(result.web_shift_content_sha256).toBe(result.py_shift_content_sha256);
        expect(result.web_corrections_count).toBe(1);
        expect(result.py_corrections_count).toBe(1);
        expect(result.web_corrections_sha256).toBe(result.py_corrections_sha256);
        expect(result.web_episode_state_hashes).toEqual(result.py_episode_state_hashes);
        expect(result.web_source_provenance_counts).toEqual(result.py_source_provenance_counts);

        // Exact tactile hashes & schema v2.0.0 validation on all 17 episodes (16 active + 1 undone)
        expect(result.hash_matches).toBe(17);
        expect(result.active_hash_matches).toBe(17);
        expect(result.schema_errors).toEqual([]);

        // Full Lightsail run_data_sync() checks (undone episode cleanly excluded!)
        expect(result.sync_mode).toBe("public_hf_synced");
        expect(result.hf_status).toBe("ok");
        expect(result.hf_token_present).toBe(false);
        expect(result.invalid_archive_count).toBe(0);
        expect(result.skipped_non_physical_episodes).toBe(0);
        expect(result.skipped_unverified_episodes).toBe(1); // the undone episode
        expect(result.total_dedup_episodes).toBe(16);
        expect(result.total_unique_specimens).toBe(8);
        expect(result.task_retrain_trigger_ready).toBe(true);
        expect(result.task_ready_tasks).toContain("freshness");
        expect(result.freshness_specimens_by_class).toEqual({
          verified_fresh: 4,
          verified_stale: 4,
        });

        // Full Lightsail run_scheduled_trainer() checks
        expect(result.trainer_rc).toBe(0);
        expect(result.trainer_last_action).toBe("trained_task_candidates");
        expect(result.freshness_train_status).toBe("HELD_COLLECTION_ONLY_MODE");
        expect(result.freshness_promoted).toBe(false);
        expect(result.freshness_accuracy).toBeGreaterThanOrEqual(0.85);
        expect(result.prod_sha_unchanged).toBe(true);
      } finally {
        rmSync(tmpDir, { recursive: true, force: true });
      }
    },
    60_000,
  );
});
