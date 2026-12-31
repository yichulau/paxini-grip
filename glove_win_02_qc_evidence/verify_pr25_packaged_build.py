#!/usr/bin/env python3
"""Verify PR #25 (ed69418d409a6d4ecdf474a090a7ed37d058863b) packaged build & 5 fixes.

1. Queries public GitHub REST API for PR #25, workflow run 52960746968, job 163972831973,
   and artifact metadata (recording clearly that gh is not installed / unauthenticated so
   Actions artifact zips and job logs return HTTP 401/403 and cannot be downloaded here,
   and that Windows x64 PE binaries cannot execute natively on macOS).
2. Reproduces build_standalone_windows.py Step [2/9] strictly from
   `git archive ed69418d409a6d4ecdf474a090a7ed37d058863b` into an isolated staging directory,
   builds the non-editable wheel, unpacks `paxini_grip/` from the built wheel, and asserts
   0 `.py` diffs against `git archive HEAD` (matching verify_windows_installer.py Step [6/7]).
3. Runs a scripted end-to-end worker session in a clean subprocess importing EXCLUSIVELY
   from the unpacked wheel staging directory (zero repo checkout on sys.path) verifying
   all 5 required PR #25 fixes across simulated restarts.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
TARGET_SHA = "ed69418d409a6d4ecdf474a090a7ed37d058863b"
RUN_ID = 52960746968
PYTHON_EXE = Path("/Users/yclau/Desktop/paxini-grip/.venv/bin/python")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_github_evidence() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "gh_cli_installed": shutil.which("gh") is not None,
        "platform": sys.platform,
        "windows_exe_executed_locally": False,
        "artifact_download_status": {},
    }
    for key, url in (
        ("pr_25", "https://api.github.com/repos/YiChuLau/paxini-grip/pulls/25"),
        ("workflow_run", f"https://api.github.com/repos/YiChuLau/paxini-grip/actions/runs/{RUN_ID}"),
        ("artifacts", f"https://api.github.com/repos/YiChuLau/paxini-grip/actions/runs/{RUN_ID}/artifacts"),
        ("jobs", f"https://api.github.com/repos/YiChuLau/paxini-grip/actions/runs/{RUN_ID}/jobs"),
    ):
        req = urllib.request.Request(url, headers={"User-Agent": "paxini-qc-audit"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        if key == "pr_25":
            out[key] = {
                "number": data["number"],
                "state": data["state"],
                "title": data["title"],
                "head_ref": data["head"]["ref"],
                "head_sha": data["head"]["sha"],
                "base_ref": data["base"]["ref"],
                "mergeable_state": data.get("mergeable_state"),
            }
        elif key == "workflow_run":
            out[key] = {
                "id": data["id"],
                "name": data["name"],
                "status": data["status"],
                "conclusion": data["conclusion"],
                "head_branch": data["head_branch"],
                "head_sha": data["head_sha"],
                "created_at": data["created_at"],
                "updated_at": data["updated_at"],
                "html_url": data["html_url"],
            }
        elif key == "artifacts":
            out[key] = [
                {
                    "id": a["id"],
                    "name": a["name"],
                    "size_in_bytes": a["size_in_bytes"],
                    "expired": a["expired"],
                    "created_at": a["created_at"],
                    "expires_at": a["expires_at"],
                    "archive_download_url": a["archive_download_url"],
                }
                for a in data.get("artifacts", [])
            ]
        elif key == "jobs":
            out[key] = [
                {
                    "id": j["id"],
                    "name": j["name"],
                    "status": j["status"],
                    "conclusion": j["conclusion"],
                    "started_at": j["started_at"],
                    "completed_at": j["completed_at"],
                    "steps": [
                        {
                            "number": s["number"],
                            "name": s["name"],
                            "conclusion": s["conclusion"],
                            "started_at": s["started_at"],
                            "completed_at": s["completed_at"],
                        }
                        for s in j.get("steps", [])
                    ],
                }
                for j in data.get("jobs", [])
            ]

    # Record exact anonymous access errors for artifact zips & job logs
    for a in out.get("artifacts", []):
        try:
            req = urllib.request.Request(a["archive_download_url"], headers={"User-Agent": "paxini-qc-audit"})
            with urllib.request.urlopen(req, timeout=15) as r:
                out["artifact_download_status"][a["name"]] = f"HTTP {r.status}"
        except Exception as e:
            out["artifact_download_status"][a["name"]] = str(e)
    for j in out.get("jobs", []):
        log_url = f"https://api.github.com/repos/yichulau/paxini-grip/actions/jobs/{j['id']}/logs"
        try:
            req = urllib.request.Request(log_url, headers={"User-Agent": "paxini-qc-audit"})
            with urllib.request.urlopen(req, timeout=15) as r:
                out["artifact_download_status"][f"job_{j['id']}_logs"] = f"HTTP {r.status}"
        except Exception as e:
            out["artifact_download_status"][f"job_{j['id']}_logs"] = str(e)
    return out


def build_and_verify_wheel_from_git_archive() -> Dict[str, Any]:
    stage_root = OUT_DIR / "pr25_git_archive_stage"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    src_dir = stage_root / "src"
    wheels_dir = stage_root / "wheels"
    unpacked_dir = stage_root / "unpacked_wheel"
    for d in (src_dir, wheels_dir, unpacked_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Exact git archive of ed69418d409a6d4ecdf474a090a7ed37d058863b
    tar_path = stage_root / "ed69418d.tar"
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(tar_path), TARGET_SHA],
        check=True,
    )
    with tarfile.open(tar_path, "r:") as tf:
        tf.extractall(src_dir, filter="data")

    # 2. Build non-editable wheel (mirrors build_standalone_windows.py Step [2/9])
    subprocess.run(
        [
            str(PYTHON_EXE),
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "-w",
            str(wheels_dir),
            str(src_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(wheels_dir.glob("paxini_grip-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
    wheel_path = wheels[0]

    with zipfile.ZipFile(wheel_path) as zf:
        zf.extractall(unpacked_dir)

    # 3. Verify 0 .py diffs between unpacked wheel paxini_grip/ and git archive TARGET_SHA
    expected_py: Dict[str, bytes] = {}
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.startswith("paxini_grip/") and m.name.endswith(".py"):
                rel = m.name.split("paxini_grip/", 1)[1]
                fh = tf.extractfile(m)
                assert fh is not None
                expected_py[rel] = fh.read().replace(b"\r\n", b"\n")

    pkg_dir = unpacked_dir / "paxini_grip"
    actual_py: Dict[str, bytes] = {}
    for p in sorted(pkg_dir.rglob("*.py")):
        rel = p.relative_to(pkg_dir).as_posix()
        actual_py[rel] = p.read_bytes().replace(b"\r\n", b"\n")

    missing = sorted(set(expected_py) - set(actual_py))
    extra = sorted(set(actual_py) - set(expected_py))
    changed = sorted(k for k in (set(expected_py) & set(actual_py)) if expected_py[k] != actual_py[k])
    assert not (missing or extra or changed), f"Wheel diff: missing={missing} extra={extra} changed={changed}"

    # 4. Code-presence assertions for all 5 fixes inside the unpacked wheel
    spec_src = (pkg_dir / "specimen_identity.py").read_text(encoding="utf-8")
    wm_src = (pkg_dir / "worker_mode.py").read_text(encoding="utf-8")
    neg_src = (pkg_dir / "negative_collection.py").read_text(encoding="utf-8")
    hf_src = (pkg_dir / "hf_sync.py").read_text(encoding="utf-8")

    code_checks = {
        "fix1_persistent_specimen_limit": {
            "hierarchy_piece_touch_limit_in_worker_mode": "piece_touch_limit_reached" in wm_src and "accepted_touches" in spec_src,
            "persistent_journal_load": "def _load_or_init" in spec_src or "journal" in spec_src,
        },
        "fix2_per_specimen_touch_counter": {
            "hud_touch_index_and_target_in_worker_mode": "touch_index" in wm_src and "touches_per_piece" in wm_src,
        },
        "fix3_negative_qc_and_separate_sync": {
            "evaluate_episode_qc_in_negative_collection": "evaluate_episode_qc" in neg_src,
            "pack_negative_archive_in_hf_sync": "def pack_negative_archive" in hf_src,
            "push_negative_dataset_in_hf_sync": "def push_negative_dataset" in hf_src,
            "validate_negative_remote_path": "def _validate_negative_remote_path" in hf_src,
            "exclude_quarantined_negatives": "quarantine" in hf_src and "negative_shift_meta.json" in hf_src,
        },
        "fix4_no_stale_age_inheritance": {
            "missing_specimen_age_error": "class MissingSpecimenAgeError" in spec_src,
            "no_inherit_on_aged_or_stale": "AGE_H is required for new specimen" in spec_src,
        },
        "fix5_missing_age_refusal_durable_and_deactivates": {
            "pending_age_required_bag_id_field": '"pending_age_required_bag_id"' in spec_src,
            "unresolved_age_required_bags_field": '"unresolved_age_required_bags"' in spec_src,
            "piece_selection_blocked_event": "piece_selection_blocked_age_required" in spec_src,
            "worker_mode_checks_pending_age_bag": "_pending_age_required_bag_id" in wm_src,
        },
    }

    # 5. Run scripted end-to-end worker session in a clean subprocess importing ONLY from unpacked_dir!
    harness_script = r'''
import json, sys, tempfile, zipfile
from pathlib import Path

# Confirm paxini_grip is imported strictly from the unpacked wheel!
import paxini_grip
pkg_file = str(Path(paxini_grip.__file__).resolve())
assert "pr25_git_archive_stage/unpacked_wheel/paxini_grip" in pkg_file, f"Wrong import path: {pkg_file}"

from paxini_grip.batch_collection import BatchCollectionSession
from paxini_grip.hf_sync import pack_negative_archive, _validate_negative_remote_path
from paxini_grip.negative_collection import NegativeCollectionSession
from paxini_grip.specimen_identity import HierarchicalCollectionStateMachine
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import WorkerDatasetSink, WorkerModeController, WorkerQualityConfig

fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
zero_pts = [(0, 0, 0)] * 85

def pts(lsb: int):
    return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

results = {"imported_from": pkg_file, "fixes": {}}

with tempfile.TemporaryDirectory(prefix="pr25_scripted_") as td:
    root = Path(td)
    hier_dir = root / "hier"
    batch_dir = root / "batch"
    shift_dir = root / "shift"
    neg_dir = root / "negatives"

    def start_worker(session_id: str, with_neg: bool = True):
        bs = BatchCollectionSession(batch_dir, worker_id="op_scripted")
        hi = HierarchicalCollectionStateMachine(hier_dir, worker_id="op_scripted", session_id=session_id, glove_id="glove_win_01")
        sink = WorkerDatasetSink(shift_dir, device_id="glove_win_01", run_qc=True)
        neg = NegativeCollectionSession(neg_dir, session_id=session_id, operator_id="op_scripted", glove_id="glove_win_01") if with_neg else None
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang="id",
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            negative_session=neg,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
        t = 0.02
        for _ in range(10):
            ctrl.process_frame(HardwareFrameSample(t, {f: (0.0, 0.0, 0.01) for f in fingers}, {f: zero_pts for f in fingers}), now=t)
            t += 0.02
        ctrl.tick(t + 0.1)
        return ctrl, hi, bs, sink, neg, t + 0.12

    def do_pinch(ctrl, t0: float, scale: float = 1.0, incomplete_release: bool = False):
        t = t0
        profile = [x * scale for x in (0.7, 1.4, 2.2, 2.8, 2.9, 2.6, 2.1, 1.5, 0.9, 0.5)]
        tail = [1.4] * 10 if incomplete_release else [0.01] * 10
        for fz in profile + tail:
            p = pts(int(round(12 * scale))) if fz >= 0.4 and not (incomplete_release and fz == 1.4) else zero_pts
            ctrl.process_frame(HardwareFrameSample(t, {f: (0.05, 0.0, fz) for f in fingers}, {f: p for f in fingers}), now=t)
            t += 0.03
        ctrl.tick(t + 0.1)
        return t + 0.12

    # --- FIX 1 & FIX 2: Persistent 3-touch limit across restart + exact HUD per-specimen counter ---
    ctrl1, hi1, bs1, sink1, neg1, t = start_worker("sess_1")
    batch_a = "PROD=white_sandwich_bread|BATCH=B20261231-A|COND=verified_fresh|TARGET=20"
    bag_p1 = "toko_jkt-BKG01-L01-P01"
    ctrl1.handle_scan(batch_a, now=t)
    ctrl1.handle_scan(f"BAG={bag_p1}|AGE_H=0", now=t)
    ctrl1.tick(t + 0.1); t += 0.12

    counters = []
    snap0 = ctrl1.hud_snapshot()
    counters.append((snap0.touch_index, snap0.touches_per_piece))
    for k, sc in enumerate((1.0, 1.15, 1.3), start=1):
        t = do_pinch(ctrl1, t, scale=sc)
        hud = ctrl1.hud_snapshot()
        counters.append((hud.touch_index, hud.touches_per_piece))
    assert counters == [(0, 3), (1, 3), (2, 3), (3, 3)], f"Fix 2 counter mismatch: {counters}"

    # Restart worker completely (new controller, new state machine reloaded from disk)
    ctrl2, hi2, bs2, sink2, neg2, t = start_worker("sess_2")
    ctrl2.handle_scan(batch_a, now=t)
    ctrl2.handle_scan(f"BAG={bag_p1}|AGE_H=0", now=t)
    ctrl2.tick(t + 0.1); t += 0.12
    hud_after_restart = ctrl2.hud_snapshot()
    t = do_pinch(ctrl2, t, scale=1.45)  # 4th touch on same piece after restart -> MUST BE REFUSED!
    hud_after_4th = ctrl2.hud_snapshot()
    assert hi2.summary()["total_accepted_touches"] == 3, f"Fix 1 failed: {hi2.summary()}"
    assert hud_after_4th.touch_index == 3 and hud_after_4th.touches_per_piece == 3
    results["fixes"]["fix1_persistent_specimen_touch_limit"] = {
        "passed": True,
        "touches_after_4th_pinch_post_restart": hi2.summary()["total_accepted_touches"],
        "instruction_key_on_4th_touch": ctrl2.instruction_key,
    }
    results["fixes"]["fix2_per_specimen_touch_counter"] = {
        "passed": True,
        "counters_0_to_3": counters,
        "counter_after_restart": [hud_after_restart.touch_index, hud_after_restart.touches_per_piece],
        "counter_after_refused_4th": [hud_after_4th.touch_index, hud_after_4th.touches_per_piece],
    }

    # --- FIX 3: Negative QC & separate negatives sync (excluding quarantined negatives) ---
    ctrl2.handle_scan("NEG=negative|table", now=t)
    ctrl2.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl2, t, scale=1.1, incomplete_release=False)  # clean GOLD negative
    t = do_pinch(ctrl2, t, scale=1.2, incomplete_release=True)   # REVIEW incomplete_release negative -> quarantined!
    ctrl2.handle_scan("NEG=EXIT", now=t)
    ctrl2.tick(t + 0.1); t += 0.12

    neg_zip = root / "neg_out.zip"
    neg_meta = pack_negative_archive(neg_dir, neg_zip, worker_id="glove_win_01", shift_id="20261231_neg_test")
    with zipfile.ZipFile(neg_zip) as zf:
        znames = zf.namelist()
    neg_remote = _validate_negative_remote_path("negatives/2026-12-31/20261231_neg_test.zip")
    assert neg_meta["is_bread"] is False
    assert neg_meta["dataset_partition"] == "negatives"
    assert neg_meta["episode_count"] == 1, f"Expected 1 clean negative packed (quarantined excluded), got {neg_meta}"
    assert neg_meta["excluded_quarantine_count"] == 1, f"Expected 1 quarantined negative excluded, got {neg_meta}"
    assert not any("quarantine" in n for n in znames), f"Quarantined negative leaked into zip: {znames}"
    assert hi2.summary()["total_accepted_touches"] == 3  # bread count untouched!
    results["fixes"]["fix3_negative_qc_and_separate_sync"] = {
        "passed": True,
        "packed_clean_negatives": neg_meta["episode_count"],
        "excluded_quarantine_count": neg_meta["excluded_quarantine_count"],
        "quarantined_excluded_from_zip": not any("quarantine" in n for n in znames),
        "validated_remote_path": neg_remote,
        "bread_touches_untouched": hi2.summary()["total_accepted_touches"] == 3,
        "zip_files": znames,
    }

    # --- FIX 4 & FIX 5: No stale age inheritance + durable refusal across batch switch & restart ---
    bag_aged = "toko_jkt-BKG01-L01-P02"
    bag_refused = "toko_jkt-BKG01-L01-P03"
    batch_b = "PROD=baguette|BATCH=B20261231-B|COND=verified_fresh|TARGET=20"

    ctrl2.handle_scan(f"BAG={bag_aged}|AGE_H=24", now=t)
    ctrl2.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl2, t, scale=1.05)  # 4th total bread touch (on P02 @ 24h)
    assert hi2.summary()["total_accepted_touches"] == 4

    # Bare scan P03 without AGE_H -> MUST refuse (Fix 4: no stale 24h inheritance) & deactivate P02 (Fix 5)
    ctrl2.handle_scan(bag_refused, now=t)
    assert ctrl2.instruction_key == "specimen_age_required"
    assert hi2.active_identity() is None
    assert hi2.pending_age_required_bag_id == bag_refused
    assert bag_refused in hi2.unresolved_age_required_bags

    # Pinch immediately after refusal -> MUST NOT record on previous piece P02
    ctrl2.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl2, t, scale=1.18)
    assert hi2.summary()["total_accepted_touches"] == 4

    # Batch switch B -> A -> bare rescan P03 -> MUST STILL refuse
    ctrl2.handle_scan(batch_b, now=t)
    ctrl2.handle_scan(batch_a, now=t)
    ctrl2.handle_scan(bag_refused, now=t)
    assert hi2.active_identity() is None
    assert ctrl2.instruction_key == "specimen_age_required"
    ctrl2.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl2, t, scale=1.22)
    assert hi2.summary()["total_accepted_touches"] == 4

    # App restart -> batch B -> bare rescan P03 -> MUST STILL refuse!
    ctrl3, hi3, bs3, sink3, neg3, t = start_worker("sess_3")
    assert bag_refused in hi3.unresolved_age_required_bags
    ctrl3.handle_scan(batch_b, now=t)
    ctrl3.handle_scan(bag_refused, now=t)
    assert hi3.active_identity() is None
    assert ctrl3.instruction_key == "specimen_age_required"
    ctrl3.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl3, t, scale=1.28)
    assert hi3.summary()["total_accepted_touches"] == 4

    # Explicit AGE_H resolves the refusal and records cleanly!
    ctrl3.handle_scan(f"BAG={bag_refused}|AGE_H=24", now=t)
    ctrl3.tick(t + 0.1); t += 0.12
    t = do_pinch(ctrl3, t, scale=1.35)
    assert hi3.summary()["total_accepted_touches"] == 5
    assert bag_refused not in hi3.unresolved_age_required_bags

    results["fixes"]["fix4_no_stale_age_inheritance"] = {
        "passed": True,
        "refused_bag_after_24h_piece": bag_refused,
        "instruction_key": "specimen_age_required",
    }
    results["fixes"]["fix5_missing_age_refusal_durable_across_rescan_and_restart"] = {
        "passed": True,
        "blocked_recording_on_previous_piece": True,
        "survived_batch_switch_and_restart": True,
        "resolved_only_on_explicit_age_h": True,
        "final_accepted_touches": hi3.summary()["total_accepted_touches"],
    }

print(json.dumps(results, indent=2))
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(unpacked_dir)
    proc = subprocess.run(
        [str(PYTHON_EXE), "-c", harness_script],
        cwd=str(stage_root),  # NOT repo root!
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Scripted harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    scripted_result = json.loads(proc.stdout)

    return {
        "git_archive_sha": TARGET_SHA,
        "wheel_filename": wheel_path.name,
        "wheel_sha256": sha256_file(wheel_path),
        "py_files_verified_zero_diffs": len(expected_py),
        "code_presence_checks": code_checks,
        "scripted_worker_session": scripted_result,
    }


def main() -> None:
    report = {
        "github_ci_evidence": fetch_github_evidence(),
        "packaged_wheel_verification": build_and_verify_wheel_from_git_archive(),
    }
    out_path = OUT_DIR / "pr25_windows_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
