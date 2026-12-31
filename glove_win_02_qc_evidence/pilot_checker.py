#!/usr/bin/env python3
"""Automatic Pass/Fail Pre-Shift Pilot Checker (Zero-Relaxation, Read-Only).

Inspects raw recorded files from a pre-shift pilot (either a local shift directory
or one or more uploaded shift `.zip` archives — requiring ZERO new worker commands)
and, when remote ingestion metadata or an HF snapshot directory is supplied, checks
that the pilot files arrived intact (matching shift zip / `raw_tactile_sha256`).

Strictly uses existing unmodified `paxini_grip.episode_qc.QCConfig` thresholds and
`paxini_grip.sensor_health` named 4-sensor layout rules — NEVER relaxes any QC gate.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.episode_qc import (
    QC_STATUS_GOLD,
    QC_STATUS_UNLABELLED,
    QCConfig,
    compute_raw_tactile_sha256,
    compute_raw_tactile_sha256_from_npz,
    evaluate_episode_qc,
)
from paxini_grip.sensor_health import VERIFIED_FOUR_SENSOR_LAYOUTS


def _is_verified_four_sensor_layout(finger_names: Sequence[str]) -> bool:
    clean = [str(f).strip() for f in finger_names if str(f).strip()]
    if len(clean) != 4 or len(set(clean)) != 4:
        return False
    fset = set(clean)
    return any(fset == set(layout) for layout in VERIFIED_FOUR_SENSOR_LAYOUTS)


def _load_episodes_from_zip(zip_path: Path, *, layout_filter: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    shift_meta: Dict[str, Any] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        if "shift_meta.json" in names:
            shift_meta = json.loads(zf.read("shift_meta.json"))
        meta_files = sorted(
            n for n in names
            if n.endswith("_meta.json") and not n.endswith("shift_meta.json")
        )
        for mf in meta_files:
            npz_f = mf.replace("_meta.json", ".npz")
            if npz_f not in names:
                continue
            meta = json.loads(zf.read(mf))
            fnames = list(meta.get("finger_names") or (meta.get("finger_configuration") or {}).get("finger_names") or [])
            # --layout must not hide episodes. A non-matching layout stays in the evaluation.
            episodes.append({
                "source": f"{zip_path.name}::{mf}",
                "zip_path": str(zip_path),
                "meta": meta,
                "npz_bytes": zf.read(npz_f),
            })
    return episodes, shift_meta


def _load_episodes_from_dir(dir_path: Path, *, layout_filter: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    shift_meta: Dict[str, Any] = {}
    sm_path = dir_path / "shift_meta.json"
    if sm_path.is_file():
        shift_meta = json.loads(sm_path.read_text(encoding="utf-8"))
    for mf in sorted(dir_path.rglob("*_meta.json")):
        if mf.name == "shift_meta.json":
            continue
        npz_p = mf.with_name(mf.name.replace("_meta.json", ".npz"))
        if not npz_p.is_file():
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        fnames = list(meta.get("finger_names") or (meta.get("finger_configuration") or {}).get("finger_names") or [])
        # --layout must not hide episodes. A non-matching layout stays in the evaluation.
        episodes.append({
            "source": str(mf.relative_to(dir_path)),
            "zip_path": None,
            "meta": meta,
            "npz_bytes": npz_p.read_bytes(),
        })
    return episodes, shift_meta


def _check_remote_ingestion(
    pilot_hashes: List[str],
    *,
    remote_snapshot_dir: Optional[Path] = None,
    remote_manifest_json: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    device_id: Optional[str] = None,
    shift_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Check whether pilot files arrived in remote ingestion metadata (read-only)."""
    result: Dict[str, Any] = {
        "checked": False,
        "mode": None,
        "passed": None,
        "expected_unique_hashes": len(set(pilot_hashes)),
        "found_unique_hashes": 0,
        "missing_hashes": [],
        "matching_remote_archives": [],
        "detail": "No remote ingestion source supplied.",
    }

    if remote_manifest_json is not None:
        result["checked"] = True
        result["mode"] = "remote_manifest_json"
        if not remote_manifest_json.is_file():
            result["passed"] = False
            result["detail"] = f"Remote manifest not found: {remote_manifest_json}"
            return result
        raw = json.loads(remote_manifest_json.read_text(encoding="utf-8"))
        remote_hashes = set()
        if isinstance(raw, dict):
            for k in ("raw_tactile_hashes", "content_hashes"):
                for h in raw.get(k) or []:
                    remote_hashes.add(str(h))
            for ep in raw.get("episodes") or []:
                if isinstance(ep, dict):
                    h = ep.get("raw_tactile_sha256") or ep.get("content_sha256")
                    if h:
                        remote_hashes.add(str(h))
        missing = sorted(set(pilot_hashes) - remote_hashes)
        result["found_unique_hashes"] = len(set(pilot_hashes) - set(missing))
        result["missing_hashes"] = missing[:20]
        result["passed"] = len(missing) == 0 and len(pilot_hashes) > 0
        result["detail"] = (
            f"Matched {result['found_unique_hashes']}/{result['expected_unique_hashes']} pilot hashes in {remote_manifest_json.name}."
        )
        return result

    if remote_snapshot_dir is not None:
        result["checked"] = True
        result["mode"] = "remote_snapshot_dir"
        if not remote_snapshot_dir.is_dir():
            result["passed"] = False
            result["detail"] = f"Remote snapshot directory not found: {remote_snapshot_dir}"
            return result
        remote_hashes = set()
        matched_zips: List[str] = []
        pilot_set = set(pilot_hashes)
        for zp in sorted(remote_snapshot_dir.rglob("*.zip")):
            if device_id and device_id not in zp.name:
                continue
            try:
                with zipfile.ZipFile(zp) as zf:
                    if "shift_meta.json" not in zf.namelist():
                        continue
                    sm = json.loads(zf.read("shift_meta.json"))
                    z_hashes = set(str(h) for h in (sm.get("raw_tactile_hashes") or sm.get("content_hashes") or []))
                    overlap = pilot_set & z_hashes
                    if overlap:
                        remote_hashes.update(overlap)
                        matched_zips.append(str(zp.relative_to(remote_snapshot_dir)))
            except Exception:
                continue
        missing = sorted(pilot_set - remote_hashes)
        result["found_unique_hashes"] = len(pilot_set - set(missing))
        result["missing_hashes"] = missing[:20]
        result["matching_remote_archives"] = matched_zips[:20]
        result["passed"] = len(missing) == 0 and len(pilot_set) > 0
        result["detail"] = (
            f"Found {result['found_unique_hashes']}/{result['expected_unique_hashes']} pilot episode hashes "
            f"across {len(matched_zips)} ingested remote shift zip(s)."
        )
        return result

    if hf_repo:
        result["checked"] = True
        result["mode"] = "hf_hub_api"
        try:
            import huggingface_hub
            api = huggingface_hub.HfApi()
            info = api.dataset_info(hf_repo)
            files = [s.rfilename for s in (info.siblings or [])]
            matched = [
                f for f in files
                if f.startswith("shifts/") and f.endswith(".zip")
                and (not shift_id or shift_id in f)
                and (not device_id or device_id in f)
            ]
            result["matching_remote_archives"] = matched[:20]
            result["passed"] = len(matched) > 0
            result["detail"] = (
                f"HF repo {hf_repo} @ {info.sha}: {len(matched)} matching shift archive(s) found."
            )
        except Exception as exc:
            result["passed"] = False
            result["detail"] = f"HF API query failed (read-only): {exc}"
        return result

    return result




def _fresh_hf_remote_check(
    pilot_hashes: List[str],
    *,
    hf_repo: str,
    pre_pilot_revision: Optional[str] = None,
    download_dir: Optional[Path] = None,
    device_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Prove remote arrival with a live revision and a brand-new empty download directory."""
    import os
    import tempfile
    import urllib.request
    from datetime import datetime

    result: Dict[str, Any] = {
        "checked": True,
        "mode": "fresh_hf_download",
        "independent_of_local_cache": False,
        "passed": False,
        "expected_unique_hashes": len(set(pilot_hashes)),
        "found_unique_hashes": 0,
        "missing_hashes": [],
        "matching_remote_archives": [],
        "remote_revision": None,
        "pre_pilot_revision": pre_pilot_revision,
        "download_dir": None,
        "detail": "",
    }
    if download_dir is not None:
        supplied = Path(download_dir)
        if supplied.exists() and any(supplied.iterdir()):
            result["detail"] = "Refusing pre-existing or cached download directory as remote evidence."
            result["download_dir"] = str(supplied)
            return result
        if supplied.exists() and supplied.is_symlink():
            result["detail"] = "Refusing symlink download directory as remote evidence."
            return result

    if not pre_pilot_revision:
        result["detail"] = "Pre-pilot revision is required. Missing pre-pilot revision fails remote verification."
        return result

    temp_dir = Path(tempfile.mkdtemp(prefix="paxini_pilot_remote_"))
    result["download_dir"] = str(temp_dir)
    result["independent_of_local_cache"] = True
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0")
    os.environ["HF_HUB_OFFLINE"] = "0"

    def _get_json(url: str) -> Any:
        req = urllib.request.Request(url, headers={"Cache-Control": "no-cache", "Pragma": "no-cache"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        info = _get_json(f"https://huggingface.co/api/datasets/{hf_repo}?cb={datetime.utcnow().timestamp()}")
    except Exception as exc:
        result["detail"] = f"Live HF API listing failed: {exc}"
        return result
    revision = str(info.get("sha") or "")
    result["remote_revision"] = revision
    if not revision:
        result["detail"] = "Live HF API listing returned no revision."
        return result
    if revision == pre_pilot_revision:
        result["detail"] = f"Remote revision {revision} is unchanged from the pre-pilot revision."
        return result

    def _commit_date(rev: str) -> Optional[str]:
        try:
            commits = _get_json(f"https://huggingface.co/api/datasets/{hf_repo}/commits/{rev}")
        except Exception:
            return None
        if isinstance(commits, list) and commits:
            for item in commits:
                if str(item.get("id") or "").startswith(rev) or str(item.get("id") or "") == rev:
                    return str(item.get("date") or "")
            return str(commits[0].get("date") or "")
        return None

    live_date = _commit_date(revision)
    pre_date = _commit_date(pre_pilot_revision)
    result["remote_revision_date"] = live_date
    result["pre_pilot_revision_date"] = pre_date
    if not live_date or not pre_date or live_date <= pre_date:
        result["detail"] = (
            f"Remote revision {revision} is not newer than pre-pilot revision {pre_pilot_revision}."
        )
        return result

    files = []
    for item in info.get("siblings") or []:
        path = str(item.get("rfilename") or "")
        if path.startswith("shifts/") and path.endswith(".zip"):
            if device_id and device_id not in Path(path).name:
                continue
            files.append(path)
    if not files:
        result["detail"] = f"No shift archives listed at revision {revision}."
        return result

    remote_hashes = set()
    matched = []
    for rel in files:
        dest = temp_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            result["detail"] = f"Refusing pre-existing download {dest}."
            return result
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/{revision}/{rel}?download=true&force_download=true"
        try:
            req = urllib.request.Request(url, headers={"Cache-Control": "no-cache", "Pragma": "no-cache"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
                out.write(resp.read())
        except Exception as exc:
            result["detail"] = f"Fresh download failed for {rel}: {exc}"
            return result
        try:
            with zipfile.ZipFile(dest) as zf:
                z_hashes = set()
                for name in zf.namelist():
                    if not name.endswith(".npz"):
                        continue
                    try:
                        z_hashes.add(compute_raw_tactile_sha256_from_npz(io.BytesIO(zf.read(name))))
                    except Exception:
                        continue
                overlap = set(pilot_hashes) & z_hashes
                if overlap:
                    remote_hashes.update(overlap)
                    matched.append(rel)
        except Exception:
            continue
    missing = sorted(set(pilot_hashes) - remote_hashes)
    result["found_unique_hashes"] = len(set(pilot_hashes) - set(missing))
    result["missing_hashes"] = missing[:20]
    result["matching_remote_archives"] = matched[:20]
    result["downloaded_archives"] = len(files)
    result["passed"] = len(missing) == 0 and len(pilot_hashes) > 0
    result["detail"] = (
        f"Brand-new download of {len(files)} shift archive(s) at live revision {revision} into {temp_dir}: "
        f"matched {result['found_unique_hashes']}/{result['expected_unique_hashes']} pilot hashes."
    )
    return result


def evaluate_pilot(
    inputs: Sequence[Path],
    *,
    min_episodes: int = 10,
    layout_filter: Optional[str] = None,
    remote_snapshot_dir: Optional[Path] = None,
    remote_manifest_json: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    fresh_hf_download_dir: Optional[Path] = None,
    pre_pilot_revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Run strict zero-relaxation pilot pass/fail verification on collected raw files."""
    cfg = QCConfig()  # UNMODIFIED canonical QC thresholds — NEVER relaxed!

    raw_items: List[Dict[str, Any]] = []
    shift_metas: List[Dict[str, Any]] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_file() and p.suffix.lower() == ".zip":
            eps, sm = _load_episodes_from_zip(p, layout_filter=layout_filter)
            raw_items.extend(eps)
            if sm:
                shift_metas.append(sm)
        elif p.is_dir():
            eps, sm = _load_episodes_from_dir(p, layout_filter=layout_filter)
            raw_items.extend(eps)
            if sm:
                shift_metas.append(sm)
        else:
            raise FileNotFoundError(f"Input path not found or unsupported: {p}")

    # Deduplicate by canonical raw_tactile_sha256, keeping chronological order
    unique_items: Dict[str, Dict[str, Any]] = {}
    duplicate_input_count = 0
    for item in raw_items:
        with np.load(io.BytesIO(item["npz_bytes"])) as arrs:
            tax = np.asarray(arrs["tactile_taxels"])
            wr = np.asarray(arrs["resultant_wrench"])
            ts = np.asarray(arrs["timestamps_s"], dtype=np.float64)
            met = np.asarray(arrs["contact_metrics"]) if "contact_metrics" in arrs.files else None
        raw_sha = compute_raw_tactile_sha256(tax, wr)
        if raw_sha in unique_items:
            duplicate_input_count += 1
            continue
        item["raw_sha"] = raw_sha
        item["ts"] = ts
        item["tax"] = tax
        item["wr"] = wr
        item["met"] = met
        unique_items[raw_sha] = item

    ordered = sorted(
        unique_items.values(),
        key=lambda x: (
            str(x["meta"].get("timestamp") or x["meta"].get("recorded_at_utc") or ""),
            str(x["meta"].get("episode_id") or ""),
        ),
    )

    if not ordered:
        return {
            "verdict": "FAIL",
            "reason_summary": ["No episodes found in input(s)."],
            "n_unique_episodes": 0,
            "qc_thresholds_used": cfg.__dict__,
        }

    # Evaluate every episode with UNMODIFIED evaluate_episode_qc()
    seen_hashes_raw: set[str] = set()
    seen_hashes_cal: set[str] = set()
    layouts_seen = Counter()
    devices_seen = Counter()
    shift_ids_seen = Counter()

    per_finger_peak_fz: Dict[str, float] = {}
    per_finger_peak_hot: Dict[str, int] = {}
    per_finger_elev_flat_eps: Counter = Counter()
    per_finger_zero_stuck_eps: Counter = Counter()
    per_finger_broad_2lsb_tail_eps: Counter = Counter()

    raw_qc_failures: List[Dict[str, Any]] = []
    cal_qc_failures: List[Dict[str, Any]] = []
    raw_ir_count = 0
    cal_ir_count = 0
    reason_counts_raw = Counter()
    reason_counts_cal = Counter()
    tail3_cal_series: List[float] = []
    tail3_raw_series: List[float] = []
    unloaded_start_elevated_eps = 0
    per_ep_reports: List[Dict[str, Any]] = []

    for item in ordered:
        meta = item["meta"]
        ts = item["ts"]
        tax = item["tax"]
        wr = item["wr"]
        met = item["met"]
        raw_sha = item["raw_sha"]

        fnames = list(meta.get("finger_names") or (meta.get("finger_configuration") or {}).get("finger_names") or [])
        layouts_seen["|".join(fnames)] += 1
        dev = str(meta.get("worker_id") or meta.get("device_id") or "unknown")
        devices_seen[dev] += 1
        shid = str(meta.get("session_id") or meta.get("shift_id") or "")
        if shid:
            shift_ids_seen[shid] += 1

        cal_wr_raw = meta.get("calibrated_wrench_n")
        cal_wr = None
        if isinstance(cal_wr_raw, list) and len(cal_wr_raw) == len(ts):
            arr = np.asarray(cal_wr_raw, dtype=np.float64)
            if arr.shape == wr.shape:
                cal_wr = arr

        gt_lbl = meta.get("ground_truth_label")
        gt_src = meta.get("ground_truth_source")
        cal_health = meta.get("calibration_and_sensor_health") or {}
        cal_valid = bool(cal_health.get("calibration_valid", True))
        faults = tuple(cal_health.get("sensor_faults") or ())

        # 1. Exact raw QC (exact existing QCConfig)
        qc_raw = evaluate_episode_qc(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            qc_wrench_seq=None,
            ground_truth_label=gt_lbl,
            ground_truth_source=gt_src,
            calibration_valid=cal_valid,
            sensor_faults=faults,
            seen_content_hashes=seen_hashes_raw,
            content_sha256=raw_sha,
            config=cfg,
        )
        seen_hashes_raw.add(raw_sha)

        # 2. Exact calibrated-wrench QC (PR #25 evaluate_episode_qc with qc_wrench_seq, same QCConfig)
        qc_cal = evaluate_episode_qc(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            qc_wrench_seq=cal_wr,
            ground_truth_label=gt_lbl,
            ground_truth_source=gt_src,
            calibration_valid=cal_valid,
            sensor_faults=faults,
            seen_content_hashes=seen_hashes_cal,
            content_sha256=raw_sha,
            config=cfg,
        )
        seen_hashes_cal.add(raw_sha)

        for r in qc_raw.reason_codes:
            reason_counts_raw[r] += 1
        for r in qc_cal.reason_codes:
            reason_counts_cal[r] += 1
        if "incomplete_release" in qc_raw.reason_codes:
            raw_ir_count += 1
        if "incomplete_release" in qc_cal.reason_codes:
            cal_ir_count += 1

        raw_ok = qc_raw.status in (QC_STATUS_GOLD, QC_STATUS_UNLABELLED) and len(qc_raw.reason_codes) == 0
        cal_ok = qc_cal.status in (QC_STATUS_GOLD, QC_STATUS_UNLABELLED) and len(qc_cal.reason_codes) == 0
        if not raw_ok:
            raw_qc_failures.append({
                "episode_id": meta.get("episode_id"),
                "source": item["source"],
                "status": qc_raw.status,
                "reason_codes": list(qc_raw.reason_codes),
                "tail_fz_n": qc_raw.diagnostics.get("tail_fz_n"),
                "peak_fz_n": qc_raw.diagnostics.get("peak_fz_n"),
            })
        if not cal_ok:
            cal_qc_failures.append({
                "episode_id": meta.get("episode_id"),
                "source": item["source"],
                "status": qc_cal.status,
                "reason_codes": list(qc_cal.reason_codes),
                "tail_fz_n": qc_cal.diagnostics.get("tail_fz_n"),
                "peak_fz_n": qc_cal.diagnostics.get("peak_fz_n"),
            })

        wr_eval = cal_wr if cal_wr is not None else wr.astype(np.float64)
        cal_fz = np.clip(np.nan_to_num(wr_eval[:, :, 2], nan=0.0), 0.0, None)
        raw_fz = np.clip(np.nan_to_num(wr[:, :, 2].astype(np.float64), nan=0.0), 0.0, None)
        tz = np.nan_to_num(tax[:, :, :, 2].astype(np.float64), nan=0.0)
        tail_k = max(1, min(3, len(ts)))
        start_k = max(1, min(3, len(ts)))

        tail3_cal_series.append(float(np.mean(np.max(cal_fz[-tail_k:], axis=1))))
        tail3_raw_series.append(float(np.mean(np.max(raw_fz[-tail_k:], axis=1))))

        ep_unloaded_start_elev = False
        for fi, fn in enumerate(fnames):
            if fi >= cal_fz.shape[1]:
                continue
            f_cfz = cal_fz[:, fi]
            f_rfz = raw_fz[:, fi]
            f_tz = tz[:, fi, :]
            hot_pf = np.sum(f_tz >= 3.0, axis=1)
            f_pk = float(np.max(f_cfz))
            f_min = float(np.min(f_cfz))
            f_hot_pk = int(np.max(hot_pf))
            per_finger_peak_fz[fn] = max(per_finger_peak_fz.get(fn, 0.0), f_pk)
            per_finger_peak_hot[fn] = max(per_finger_peak_hot.get(fn, 0), f_hot_pk)

            if float(np.max(f_rfz)) <= 1e-6 and float(np.max(np.abs(f_tz))) <= 1e-6:
                per_finger_zero_stuck_eps[fn] += 1
            if f_min >= cfg.incomplete_release_min_n and (f_pk - f_min) <= 0.20:
                per_finger_elev_flat_eps[fn] += 1
            f_tail3 = float(np.mean(f_cfz[-tail_k:]))
            f_tail_hot = float(np.mean(hot_pf[-tail_k:]))
            if f_tail3 >= cfg.incomplete_release_min_n and f_tail_hot < 2.0:
                per_finger_broad_2lsb_tail_eps[fn] += 1
            f_start3 = float(np.mean(f_cfz[:start_k]))
            f_start_hot = float(np.mean(hot_pf[:start_k]))
            if f_start3 >= cfg.incomplete_release_min_n and f_start_hot < 2.0:
                ep_unloaded_start_elev = True

        if ep_unloaded_start_elev:
            unloaded_start_elevated_eps += 1

        per_ep_reports.append({
            "episode_id": meta.get("episode_id"),
            "timestamp": meta.get("timestamp"),
            "finger_names": fnames,
            "qc_raw_status": qc_raw.status,
            "qc_raw_reasons": list(qc_raw.reason_codes),
            "qc_cal_status": qc_cal.status,
            "qc_cal_reasons": list(qc_cal.reason_codes),
            "tail3_cal_fz": round(tail3_cal_series[-1], 3),
            "tail3_raw_fz": round(tail3_raw_series[-1], 3),
        })

    # Gate checks (strict, zero-relaxation)
    all_layouts = list(layouts_seen.keys())
    primary_layout = layouts_seen.most_common(1)[0][0]
    expected_fingers = primary_layout.split("|") if primary_layout else []

    gate_1_named_4_sensors = (
        len(all_layouts) == 1 and _is_verified_four_sensor_layout(expected_fingers)
    )
    unresponsive_fingers = [
        fn for fn in expected_fingers
        if per_finger_peak_fz.get(fn, 0.0) < cfg.incomplete_release_min_n
        or per_finger_peak_hot.get(fn, 0) < cfg.min_active_taxels
    ]
    gate_2_all_4_responsive = gate_1_named_4_sensors and len(unresponsive_fingers) == 0

    half = max(1, len(tail3_cal_series) // 2)
    tail_first_half_med = float(np.median(tail3_cal_series[:half]))
    tail_second_half_med = float(np.median(tail3_cal_series[half:]))
    gate_3_baseline_and_drift = (
        sum(per_finger_elev_flat_eps.values()) == 0
        and unloaded_start_elevated_eps == 0
        and tail_second_half_med < cfg.incomplete_release_min_n
    )
    gate_4_qc_no_failures = len(cal_qc_failures) == 0 and len(raw_qc_failures) == 0
    gate_5_complete_release = (
        raw_ir_count == 0
        and cal_ir_count == 0
        and sum(per_finger_broad_2lsb_tail_eps.values()) == 0
        and float(np.median(tail3_cal_series)) < cfg.incomplete_release_min_n
    )
    accepted_gold = 0
    for item in ordered:
        dq = item["meta"].get("data_quality_status") or {}
        if str(dq.get("status", "")).upper() == "GOLD":
            accepted_gold += 1
    gate_6_repeated_count = 10 <= accepted_gold <= 15
    specimen_counts: Dict[str, int] = {}
    missing_specimen_id = 0
    for item in ordered:
        dq = item["meta"].get("data_quality_status") or {}
        if str(dq.get("status", "")).upper() != "GOLD":
            continue
        sid = (
            item["meta"].get("physical_specimen_id")
            or item["meta"].get("specimen_id")
            or item["meta"].get("bag_id")
        )
        if not sid:
            missing_specimen_id += 1
            continue
        specimen_counts[str(sid)] = specimen_counts.get(str(sid), 0) + 1
    over_limit = {k: v for k, v in specimen_counts.items() if v > 3}
    gate_8_specimen_limit = missing_specimen_id == 0 and not over_limit and accepted_gold > 0

    calibration_ids = set()
    missing_calibration_id = 0
    for item in ordered:
        cid = item['meta'].get('calibration_id') or item['meta'].get('calibration_version')
        if not cid:
            missing_calibration_id += 1
        else:
            calibration_ids.add(str(cid))
    gate_9_no_recalibration = missing_calibration_id == 0 and len(calibration_ids) == 1

    primary_dev = devices_seen.most_common(1)[0][0] if devices_seen else None
    primary_shift = shift_ids_seen.most_common(1)[0][0] if shift_ids_seen else None
    if hf_repo:
        remote_check = _fresh_hf_remote_check(
            [x["raw_sha"] for x in ordered],
            hf_repo=hf_repo,
            pre_pilot_revision=pre_pilot_revision,
            download_dir=Path(fresh_hf_download_dir) if fresh_hf_download_dir else None,
            device_id=primary_dev,
        )
    else:
        remote_check = _check_remote_ingestion(
            [x["raw_sha"] for x in ordered],
            remote_snapshot_dir=remote_snapshot_dir,
            remote_manifest_json=remote_manifest_json,
            hf_repo=hf_repo,
            device_id=primary_dev,
            shift_id=primary_shift,
        )
        remote_check["independent_of_local_cache"] = False
        if remote_check.get("mode") in ("remote_snapshot_dir", "remote_manifest_json", "hf_hub_api", None):
            remote_check["passed"] = False
            remote_check["detail"] = (
                str(remote_check.get("detail") or "")
                + " Local cache, local manifest, and filename-only HF listing are not independent proof of remote arrival."
            )
    gate_7_remote = (
        bool(remote_check.get("checked"))
        and bool(remote_check.get("passed"))
        and remote_check.get("mode") == "fresh_hf_download"
        and bool(remote_check.get("independent_of_local_cache"))
    )

    gates = {
        "1_named_4_sensor_layout": {
            "passed": gate_1_named_4_sensors,
            "layouts_seen": dict(layouts_seen),
        },
        "2_all_4_sensors_responsive": {
            "passed": gate_2_all_4_responsive,
            "unresponsive_fingers": unresponsive_fingers,
            "per_finger_peak_fz_n": {k: round(v, 3) for k, v in per_finger_peak_fz.items()},
            "per_finger_peak_hot_taxels": dict(per_finger_peak_hot),
            "per_finger_zero_stuck_episodes": dict(per_finger_zero_stuck_eps),
        },
        "3_open_hand_baseline_and_drift": {
            "passed": gate_3_baseline_and_drift,
            "unloaded_start_elevated_episodes": unloaded_start_elevated_eps,
            "elevated_flat_finger_episodes": dict(per_finger_elev_flat_eps),
            "tail3_cal_first_half_median_n": round(tail_first_half_med, 3),
            "tail3_cal_second_half_median_n": round(tail_second_half_med, 3),
            "threshold_n": cfg.incomplete_release_min_n,
        },
        "4_existing_qc_zero_failures": {
            "passed": gate_4_qc_no_failures,
            "raw_qc_failure_count": len(raw_qc_failures),
            "cal_qc_failure_count": len(cal_qc_failures),
            "raw_qc_reason_counts": dict(reason_counts_raw),
            "cal_qc_reason_counts": dict(reason_counts_cal),
            "sample_failures": cal_qc_failures[:10] if cal_qc_failures else raw_qc_failures[:10],
        },
        "5_complete_release": {
            "passed": gate_5_complete_release,
            "raw_incomplete_release_count": raw_ir_count,
            "cal_incomplete_release_count": cal_ir_count,
            "tail3_cal_median_n": round(float(np.median(tail3_cal_series)), 3),
            "tail3_raw_median_n": round(float(np.median(tail3_raw_series)), 3),
            "broad_2lsb_tail_finger_episodes": dict(per_finger_broad_2lsb_tail_eps),
        },
        "9_no_recalibration": {
            "passed": gate_9_no_recalibration,
            "calibration_ids": sorted(calibration_ids),
            "missing_calibration_id": missing_calibration_id,
        },
        "8_max_three_per_specimen": {
            "passed": gate_8_specimen_limit,
            "missing_specimen_id": missing_specimen_id,
            "over_limit": over_limit,
            "specimen_counts": specimen_counts,
            "max_accepted_per_specimen": 3,
        },
        "6_repeated_collection_count": {
            "passed": gate_6_repeated_count,
            "n_unique_episodes": len(ordered),
            "accepted_gold_episodes": accepted_gold,
            "accepted_required_min": 10,
            "accepted_required_max": 15,
            "duplicate_inputs_skipped": duplicate_input_count,
        },
        "7_remote_ingestion_arrival": {**remote_check, "passed": gate_7_remote},
    }

    failed_gates = [k for k, v in gates.items() if v.get("passed") is False]
    verdict = "PASS" if not failed_gates else "FAIL"

    return {
        "verdict": verdict,
        "failed_gates": failed_gates,
        "device_id": primary_dev,
        "shift_id": primary_shift,
        "n_unique_episodes": len(ordered),
        "qc_thresholds_used": {
            "min_frames": cfg.min_frames,
            "min_contact_duration_s": cfg.min_contact_duration_s,
            "max_contact_duration_s": cfg.max_contact_duration_s,
            "min_peak_fz_n": cfg.min_peak_fz_n,
            "min_active_taxels": cfg.min_active_taxels,
            "incomplete_release_frac": cfg.incomplete_release_frac,
            "incomplete_release_min_n": cfg.incomplete_release_min_n,
            "saturation_fz_n": cfg.saturation_fz_n,
            "saturation_taxel_lsb": cfg.saturation_taxel_lsb,
            "max_sampling_gap_s": cfg.max_sampling_gap_s,
            "max_baseline_offset_n": cfg.max_baseline_offset_n,
            "max_movement_jerk_n_per_s": cfg.max_movement_jerk_n_per_s,
            "max_movement_spike_ratio": cfg.max_movement_spike_ratio,
        },
        "gates": gates,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", "-i", type=Path, nargs="+", required=True, help="Shift .zip file(s) or directory(ies) to inspect.")
    ap.add_argument("--min-episodes", type=int, default=10, help="Deprecated compatibility flag. Accepted GOLD count is fixed at 10-15.")
    ap.add_argument("--layout", type=str, default=None, help="Deprecated. Layout is no longer filtered; non-matching episodes stay in the evaluation.")
    ap.add_argument("--remote-snapshot", type=Path, default=None, help="Optional local HF snapshot dir to verify remote arrival.")
    ap.add_argument("--remote-manifest", type=Path, default=None, help="Optional remote shift_meta.json / manifest.json to verify arrival.")
    ap.add_argument("--hf-repo", type=str, default=None, help="HF dataset repo id. Independent arrival requires --fresh-hf-download-dir.")
    ap.add_argument("--fresh-hf-download-dir", type=Path, default=None, help="If supplied and non-empty, remote verification fails. Downloads always use a brand-new temp directory.")
    ap.add_argument("--pre-pilot-revision", type=str, default=None, help="Dataset revision recorded before the pilot. Live revision must be newer.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path.")
    args = ap.parse_args(argv)

    report = evaluate_pilot(
        args.input,
        min_episodes=args.min_episodes,
        layout_filter=args.layout,
        remote_snapshot_dir=args.remote_snapshot,
        remote_manifest_json=args.remote_manifest,
        hf_repo=args.hf_repo,
        fresh_hf_download_dir=args.fresh_hf_download_dir,
        pre_pilot_revision=args.pre_pilot_revision,
    )
    txt = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
