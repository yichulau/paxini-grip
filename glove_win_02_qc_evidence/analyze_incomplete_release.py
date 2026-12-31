#!/usr/bin/env python3
"""Comprehensive read-only raw-trace forensic analysis of glove_win_02 incomplete_release.

Audits all shift .zip archives in the pinned Hugging Face dataset snapshot
YiChuLau/paxini-paper-bag-tactile-91hz (f5e872b406ffda029930e7fd7c828658adadd386).
Does NOT modify datasets, QC thresholds, or source files.
"""
from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.episode_qc import QCConfig, evaluate_episode_qc
from paxini_grip.voxel_map import is_fingertip_contact

HF_SNAPSHOT = Path(
    "/Users/yclau/.cache/paxini-hf-shared/"
    "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/"
    "snapshots/f5e872b406ffda029930e7fd7c828658adadd386"
)
OUT_DIR = Path(__file__).resolve().parent

ALL_FINGER_NAMES = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
QC_CFG = QCConfig()


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _compute_slope(t: np.ndarray, y: np.ndarray) -> float:
    if len(t) < 2:
        return 0.0
    dt = float(t[-1] - t[0])
    if dt <= 1e-4:
        return 0.0
    t0 = t - t[0]
    denom = float(np.sum((t0 - np.mean(t0)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((t0 - np.mean(t0)) * (y - np.mean(y))) / denom)


def _analyze_episode(
    *,
    meta: Dict[str, Any],
    npz_bytes: bytes,
    shift_rel: str,
    shift_date: str,
    shift_id: str,
    packed_at_utc: str,
    layout_dir: str,
    ep_rel: str,
) -> Dict[str, Any]:
    with np.load(io.BytesIO(npz_bytes)) as arrs:
        ts = np.asarray(arrs["timestamps_s"], dtype=np.float64)
        tax = np.asarray(arrs["tactile_taxels"], dtype=np.int16)
        raw_wr = np.asarray(arrs["resultant_wrench"], dtype=np.float64)

    t_len = int(len(ts))
    finger_names: List[str] = list(
        meta.get("finger_names")
        or (meta.get("finger_configuration") or {}).get("finger_names")
        or []
    )
    n_fingers = int(raw_wr.shape[1]) if raw_wr.ndim == 3 else len(finger_names)
    if len(finger_names) != n_fingers:
        finger_names = [f"Finger-{i}" for i in range(n_fingers)]

    cal_wr_raw = meta.get("calibrated_wrench_n")
    has_cal_wr = False
    if isinstance(cal_wr_raw, list) and len(cal_wr_raw) == t_len:
        cal_wr_arr = np.asarray(cal_wr_raw, dtype=np.float64)
        if cal_wr_arr.shape == raw_wr.shape:
            has_cal_wr = True
        else:
            cal_wr_arr = raw_wr.copy()
    else:
        cal_wr_arr = raw_wr.copy()

    raw_fz = np.clip(np.nan_to_num(raw_wr[:, :, 2], nan=0.0), 0.0, None) if t_len > 0 else np.zeros((1, max(1, n_fingers)))
    raw_fz_signed = np.nan_to_num(raw_wr[:, :, 2], nan=0.0) if t_len > 0 else np.zeros((1, max(1, n_fingers)))
    cal_fz = np.clip(np.nan_to_num(cal_wr_arr[:, :, 2], nan=0.0), 0.0, None) if t_len > 0 else np.zeros((1, max(1, n_fingers)))
    tax_z = np.nan_to_num(tax[:, :, :, 2].astype(np.float64), nan=0.0) if (tax.ndim == 4 and t_len > 0) else np.zeros((1, max(1, n_fingers), 85))

    # Sampling stats
    if t_len >= 2:
        ts_rel = ts - ts[0]
        dts = np.diff(ts)
        dur_s = float(ts_rel[-1])
        median_dt_ms = float(np.median(dts) * 1000.0)
        p95_dt_ms = float(np.percentile(dts, 95) * 1000.0)
        max_gap_s = float(np.max(dts))
        min_dt_ms = float(np.min(dts) * 1000.0)
        burst_frac = float(np.mean(dts < 0.005))
        eff_hz = float((t_len - 1) / dur_s) if dur_s > 1e-4 else 0.0
    else:
        ts_rel = np.zeros((t_len,), dtype=np.float64)
        dur_s = median_dt_ms = p95_dt_ms = max_gap_s = min_dt_ms = burst_frac = eff_hz = 0.0

    # Global max across fingers (mirrors evaluate_episode_qc)
    raw_fz_max = np.max(raw_fz, axis=1)
    cal_fz_max = np.max(cal_fz, axis=1)

    raw_peak_idx = int(np.argmax(raw_fz_max))
    cal_peak_idx = int(np.argmax(cal_fz_max))
    raw_peak_fz = float(raw_fz_max[raw_peak_idx])
    cal_peak_fz = float(cal_fz_max[cal_peak_idx])

    tail_k = max(1, min(3, t_len))
    raw_tail3_fz = float(np.mean(raw_fz_max[-tail_k:]))
    raw_last1_fz = float(raw_fz_max[-1])
    cal_tail3_fz = float(np.mean(cal_fz_max[-tail_k:]))
    cal_last1_fz = float(cal_fz_max[-1])

    raw_thresh = max(QC_CFG.incomplete_release_min_n, QC_CFG.incomplete_release_frac * raw_peak_fz)
    cal_thresh = max(QC_CFG.incomplete_release_min_n, QC_CFG.incomplete_release_frac * cal_peak_fz)

    raw_triggers_ir = bool(raw_peak_fz >= QC_CFG.min_peak_fz_n and raw_tail3_fz >= raw_thresh)
    cal_triggers_ir = bool(cal_peak_fz >= QC_CFG.min_peak_fz_n and cal_tail3_fz >= cal_thresh)
    raw_last1_triggers_ir = bool(raw_peak_fz >= QC_CFG.min_peak_fz_n and raw_last1_fz >= raw_thresh)
    cal_last1_triggers_ir = bool(cal_peak_fz >= QC_CFG.min_peak_fz_n and cal_last1_fz >= cal_thresh)

    # Strict contact trace using exact is_fingertip_contact on calibrated wrench & raw taxels
    # (note: we also check raw wrench)
    holding_cal = [False] * n_fingers
    any_contact_cal_frames: List[int] = []
    finger_ever_strict_contact = [False] * n_fingers
    finger_last_strict_contact_idx = [-1] * n_fingers
    finger_strict_contact_frames = [0] * n_fingers
    for ti in range(t_len):
        any_c = False
        for fi in range(n_fingers):
            pts = tax[ti, fi] if (tax.ndim == 4 and ti < tax.shape[0] and fi < tax.shape[1]) else ()
            c = is_fingertip_contact(
                float(cal_fz[ti, fi]),
                pts,
                threshold_n=0.35,
                threshold_lsb=3,
                holding=holding_cal[fi],
                relaxed=False,
            )
            holding_cal[fi] = c
            if c:
                any_c = True
                finger_ever_strict_contact[fi] = True
                finger_last_strict_contact_idx[fi] = ti
                finger_strict_contact_frames[fi] += 1
        if any_c:
            any_contact_cal_frames.append(ti)

    time_peak_to_end_raw_s = float(ts_rel[-1] - ts_rel[raw_peak_idx]) if t_len > 0 else 0.0
    time_peak_to_end_cal_s = float(ts_rel[-1] - ts_rel[cal_peak_idx]) if t_len > 0 else 0.0
    if any_contact_cal_frames:
        last_strict_idx = any_contact_cal_frames[-1]
        time_since_last_strict_contact_s = float(ts_rel[-1] - ts_rel[last_strict_idx])
        first_strict_idx = any_contact_cal_frames[0]
        strict_contact_dur_s = float(ts_rel[last_strict_idx] - ts_rel[first_strict_idx])
    else:
        last_strict_idx = -1
        time_since_last_strict_contact_s = float("nan")
        strict_contact_dur_s = 0.0

    # Per-finger detailed telemetry by NAME
    per_finger: Dict[str, Dict[str, Any]] = {}
    start_k = max(1, min(3, t_len))
    tail_slope_k = max(2, min(15, t_len))  # ~0.16s tail slope

    for fi, fname in enumerate(finger_names):
        rfz = raw_fz[:, fi]
        rfz_s = raw_fz_signed[:, fi]
        cfz = cal_fz[:, fi]
        tz = tax_z[:, fi, :]  # (T, 85)

        hot_per_frame = np.sum(tz >= 3.0, axis=1)
        ge1_per_frame = np.sum(tz >= 1.0, axis=1)
        max_lsb_per_frame = np.max(tz, axis=1)

        # Estimate exact tare offset off_z = raw_fz - cal_fz on frames where cal_fz > 0.05 (unclamped)
        unclamped = cfz > 0.05
        if has_cal_wr and np.any(unclamped):
            tare_off_z = float(np.median(rfz_s[unclamped] - cfz[unclamped]))
        elif has_cal_wr:
            # All frames clamped to 0 in cal_fz -> offset >= max(raw_fz_s)
            tare_off_z = float(np.median(rfz_s - cfz))
        else:
            tare_off_z = 0.0

        # Also check Fx/Fy tare offset (never clamped at 0!)
        if has_cal_wr and t_len > 0:
            tare_off_x = float(np.median(raw_wr[:, fi, 0] - cal_wr_arr[:, fi, 0]))
            tare_off_y = float(np.median(raw_wr[:, fi, 1] - cal_wr_arr[:, fi, 1]))
            clamped_zero_frac = float(np.mean((cfz <= 1e-6) & (rfz_s > 0.05)))
        else:
            tare_off_x = tare_off_y = clamped_zero_frac = 0.0

        # Stuck-constant taxels (std == 0 and value >= 3 across whole episode)
        if t_len >= 5:
            t_std = np.std(tz, axis=0)
            t_mean = np.mean(tz, axis=0)
            stuck_const_taxels = int(np.sum((t_std <= 1e-6) & (np.abs(t_mean) >= 3.0)))
            dead_taxels = int(np.sum(np.max(np.abs(tz), axis=0) == 0))
        else:
            stuck_const_taxels = 0
            dead_taxels = 0

        raw_start = float(np.mean(rfz[:start_k]))
        cal_start = float(np.mean(cfz[:start_k]))
        raw_tail3 = float(np.mean(rfz[-tail_k:]))
        cal_tail3 = float(np.mean(cfz[-tail_k:]))
        raw_last1 = float(rfz[-1])
        cal_last1 = float(cfz[-1])
        raw_peak = float(np.max(rfz))
        cal_peak = float(np.max(cfz))
        cal_min = float(np.min(cfz))
        raw_min = float(np.min(rfz))
        cal_range = cal_peak - cal_min
        raw_range = raw_peak - raw_min
        cal_std = float(np.std(cfz))
        raw_std = float(np.std(rfz))

        tail_slope_cal = _compute_slope(ts_rel[-tail_slope_k:], cfz[-tail_slope_k:]) if t_len >= 2 else 0.0
        tail_slope_raw = _compute_slope(ts_rel[-tail_slope_k:], rfz[-tail_slope_k:]) if t_len >= 2 else 0.0

        is_zero_stuck = bool(raw_peak <= 1e-6 and float(np.max(np.abs(tz))) <= 1e-6)
        is_elevated_flat_cal = bool(cal_min >= 0.35 and cal_range <= 0.20)
        is_elevated_flat_raw = bool(raw_min >= 0.35 and raw_range <= 0.20)
        was_active = bool(finger_ever_strict_contact[fi] or (cal_range >= 0.30 and cal_peak >= 0.60))

        # Check time since this finger's peak to end
        f_peak_idx = int(np.argmax(cfz))
        f_drop_from_peak = cal_peak - cal_tail3
        f_drop_frac = (f_drop_from_peak / cal_peak) if cal_peak > 1e-6 else 0.0

        per_finger[fname] = {
            "raw_start_fz": raw_start,
            "cal_start_fz": cal_start,
            "raw_peak_fz": raw_peak,
            "cal_peak_fz": cal_peak,
            "raw_min_fz": raw_min,
            "cal_min_fz": cal_min,
            "raw_tail3_fz": raw_tail3,
            "cal_tail3_fz": cal_tail3,
            "raw_last1_fz": raw_last1,
            "cal_last1_fz": cal_last1,
            "raw_range_fz": raw_range,
            "cal_range_fz": cal_range,
            "raw_std_fz": raw_std,
            "cal_std_fz": cal_std,
            "tare_off_z": tare_off_z,
            "tare_off_x": tare_off_x,
            "tare_off_y": tare_off_y,
            "clamped_zero_frac": clamped_zero_frac,
            "tail3_hot_taxels": float(np.mean(hot_per_frame[-tail_k:])),
            "tail3_ge1_taxels": float(np.mean(ge1_per_frame[-tail_k:])),
            "tail3_max_lsb": float(np.mean(max_lsb_per_frame[-tail_k:])),
            "last1_hot_taxels": int(hot_per_frame[-1]),
            "last1_max_lsb": float(max_lsb_per_frame[-1]),
            "peak_hot_taxels": int(np.max(hot_per_frame)),
            "peak_max_lsb": float(np.max(max_lsb_per_frame)),
            "start_hot_taxels": float(np.mean(hot_per_frame[:start_k])),
            "tail_slope_cal": tail_slope_cal,
            "tail_slope_raw": tail_slope_raw,
            "stuck_const_taxels": stuck_const_taxels,
            "dead_taxels": dead_taxels,
            "is_zero_stuck": is_zero_stuck,
            "is_elevated_flat_cal": is_elevated_flat_cal,
            "is_elevated_flat_raw": is_elevated_flat_raw,
            "ever_strict_contact": bool(finger_ever_strict_contact[fi]),
            "strict_contact_frames": int(finger_strict_contact_frames[fi]),
            "was_active": was_active,
            "drop_from_peak_frac": f_drop_frac,
            "time_peak_to_end_s": float(ts_rel[-1] - ts_rel[f_peak_idx]) if t_len > 0 else 0.0,
        }

    # Offending finger (raw & cal)
    off_raw_fi = int(np.argmax([per_finger[n]["raw_tail3_fz"] for n in finger_names]))
    off_cal_fi = int(np.argmax([per_finger[n]["cal_tail3_fz"] for n in finger_names]))
    off_raw_name = finger_names[off_raw_fi]
    off_cal_name = finger_names[off_cal_fi]
    off_raw = per_finger[off_raw_name]
    off_cal = per_finger[off_cal_name]

    n_fingers_raw_ge_thresh = sum(1 for n in finger_names if per_finger[n]["raw_tail3_fz"] >= raw_thresh)
    n_fingers_cal_ge_thresh = sum(1 for n in finger_names if per_finger[n]["cal_tail3_fz"] >= cal_thresh)
    n_fingers_raw_ge_035 = sum(1 for n in finger_names if per_finger[n]["raw_tail3_fz"] >= 0.35)
    n_fingers_cal_ge_035 = sum(1 for n in finger_names if per_finger[n]["cal_tail3_fz"] >= 0.35)

    any_zero_stuck = any(per_finger[n]["is_zero_stuck"] for n in finger_names)
    any_elevated_flat_cal = any(per_finger[n]["is_elevated_flat_cal"] for n in finger_names)
    any_elevated_flat_raw = any(per_finger[n]["is_elevated_flat_raw"] for n in finger_names)
    any_stuck_const_taxel = any(per_finger[n]["stuck_const_taxels"] > 0 for n in finger_names)
    max_tare_off_z = max((per_finger[n]["tare_off_z"] for n in finger_names), default=0.0)
    min_tare_off_z = min((per_finger[n]["tare_off_z"] for n in finger_names), default=0.0)
    max_abs_tare_off_z = max((abs(per_finger[n]["tare_off_z"]) for n in finger_names), default=0.0)
    any_clamped_zero = any(per_finger[n]["clamped_zero_frac"] >= 0.05 for n in finger_names)

    # Stored QC
    dq = meta.get("data_quality_status") or {}
    qc_status = str(dq.get("status", "UNKNOWN")).upper()
    qc_reasons = list(dq.get("reason_codes") or [])
    qc_diag = dq.get("diagnostics") or {}
    has_ir = "incomplete_release" in qc_reasons

    # Classify primary root cause for incomplete_release episodes (mutually exclusive hierarchy + multi-label flags)
    # Using exact physical & algorithmic signatures
    cause_primary = "not_flagged"
    if has_ir:
        if raw_triggers_ir and not cal_triggers_ir:
            cause_primary = "raw_vs_calibrated_tare_mismatch"
        elif dur_s >= 4.4 or (time_peak_to_end_cal_s < 0.08 and off_cal["cal_tail3_fz"] >= 0.85 * off_cal["cal_peak_fz"]):
            cause_primary = "timeout_or_truncated_near_peak"
        elif (not off_cal["was_active"]) or off_cal["is_elevated_flat_cal"]:
            cause_primary = "non_contact_finger_stuck_or_drifted_baseline"
        elif off_cal["tail3_hot_taxels"] >= 2.0 or off_cal["last1_hot_taxels"] >= 2:
            cause_primary = "physical_incomplete_release_or_recontact"
        elif off_cal["tail_slope_cal"] <= -0.5:
            cause_primary = "active_finger_still_unloading_debounce_cutoff"
        elif off_cal["cal_start_fz"] >= 0.35 and off_cal["cal_tail3_fz"] <= off_cal["cal_start_fz"] + 0.25:
            cause_primary = "active_finger_preexisting_baseline_drift"
        else:
            cause_primary = "active_finger_post_pinch_broad_residual_zero_local_taxels"

    # Check if ALL fingers have zero hot taxels (z>=3) in tail3 -> physically released from bread in local taxel space
    all_tail3_zero_hot = all(per_finger[n]["tail3_hot_taxels"] < 0.5 for n in finger_names)
    all_tail3_lt2_hot = all(per_finger[n]["tail3_hot_taxels"] < 2.0 for n in finger_names)
    max_tail3_hot_any = max(per_finger[n]["tail3_hot_taxels"] for n in finger_names)
    max_tail3_lsb_any = max(per_finger[n]["tail3_max_lsb"] for n in finger_names)

    # Check whether last-3-frames averaging vs last-1-frame disagrees
    tail3_vs_last1_disagree_raw = bool(raw_triggers_ir and not raw_last1_triggers_ir)
    tail3_vs_last1_disagree_cal = bool(cal_triggers_ir and not cal_last1_triggers_ir)

    # Check whether baseline was already elevated at start on offending finger
    off_cal_elevated_at_start = bool(off_cal["cal_start_fz"] >= 0.35)
    off_raw_elevated_at_start = bool(off_raw["raw_start_fz"] >= 0.35)

    cal_health = meta.get("calibration_and_sensor_health") or {}
    row: Dict[str, Any] = {
        "raw_tactile_sha256": str(meta.get("raw_tactile_sha256") or meta.get("content_sha256") or ""),
        "device_id": str(meta.get("worker_id") or meta.get("device_id") or ""),
        "date": shift_date,
        "shift_id": shift_id,
        "session_id": str(meta.get("session_id") or ""),
        "shift_zip": shift_rel,
        "packed_at_utc": packed_at_utc,
        "layout_dir": layout_dir,
        "finger_names": "|".join(finger_names),
        "n_fingers": n_fingers,
        "episode_id": str(meta.get("episode_id") or ""),
        "ep_rel": ep_rel,
        "timestamp": str(meta.get("timestamp") or meta.get("recorded_at_utc") or ""),
        "batch_id": str(meta.get("batch_id") or ""),
        "physical_specimen_id": str(meta.get("physical_specimen_id") or ""),
        "ground_truth_label": str(meta.get("ground_truth_label") or ""),
        "calibration_id": str(meta.get("calibration_id") or meta.get("calibration_version") or ""),
        "software_version": str(meta.get("software_version") or ""),
        "driver_version": str(cal_health.get("driver_version") or ""),
        "firmware_version": str(cal_health.get("firmware_version") or ""),
        "model_version": str(meta.get("model_version") or ""),
        "schema_version": str(meta.get("schema_version") or ""),
        "calibration_valid": bool(cal_health.get("calibration_valid", True)),
        "has_cal_wr": has_cal_wr,
        "qc_status": qc_status,
        "qc_reasons": "|".join(qc_reasons),
        "has_incomplete_release": has_ir,
        "has_movement_artefacts": "excessive_movement_artefacts" in qc_reasons,
        "has_sampling_gaps": "abnormal_sampling_gaps" in qc_reasons,
        "has_unusable_duration": "unusable_contact_duration" in qc_reasons,
        "stored_tail_fz_n": _safe_float(qc_diag.get("tail_fz_n")),
        "stored_peak_fz_n": _safe_float(qc_diag.get("peak_fz_n")),
        "stored_baseline_offset_n": _safe_float(qc_diag.get("baseline_offset_n")),
        "stored_max_jerk": _safe_float(qc_diag.get("max_jerk_n_per_s")),
        "used_calibrated_qc_wrench": qc_diag.get("used_calibrated_qc_wrench"),
        "n_frames": t_len,
        "duration_s": round(dur_s, 4),
        "eff_hz": round(eff_hz, 2),
        "median_dt_ms": round(median_dt_ms, 3),
        "p95_dt_ms": round(p95_dt_ms, 3),
        "min_dt_ms": round(min_dt_ms, 3),
        "max_gap_s": round(max_gap_s, 4),
        "burst_dt_lt5ms_frac": round(burst_frac, 4),
        "time_peak_to_end_raw_s": round(time_peak_to_end_raw_s, 4),
        "time_peak_to_end_cal_s": round(time_peak_to_end_cal_s, 4),
        "time_since_last_strict_contact_s": round(time_since_last_strict_contact_s, 4) if math.isfinite(time_since_last_strict_contact_s) else None,
        "strict_contact_dur_s": round(strict_contact_dur_s, 4),
        "raw_peak_fz": round(raw_peak_fz, 4),
        "raw_tail3_fz": round(raw_tail3_fz, 4),
        "raw_last1_fz": round(raw_last1_fz, 4),
        "cal_peak_fz": round(cal_peak_fz, 4),
        "cal_tail3_fz": round(cal_tail3_fz, 4),
        "cal_last1_fz": round(cal_last1_fz, 4),
        "raw_start_max_fz": round(float(np.max(raw_fz[:start_k].mean(axis=0))), 4),
        "cal_start_max_fz": round(float(np.max(cal_fz[:start_k].mean(axis=0))), 4),
        "raw_triggers_ir": raw_triggers_ir,
        "cal_triggers_ir": cal_triggers_ir,
        "raw_last1_triggers_ir": raw_last1_triggers_ir,
        "cal_last1_triggers_ir": cal_last1_triggers_ir,
        "tail3_vs_last1_disagree_raw": tail3_vs_last1_disagree_raw,
        "tail3_vs_last1_disagree_cal": tail3_vs_last1_disagree_cal,
        "offending_finger_raw": off_raw_name,
        "offending_finger_cal": off_cal_name,
        "off_raw_tail3_fz": round(off_raw["raw_tail3_fz"], 4),
        "off_cal_tail3_fz": round(off_cal["cal_tail3_fz"], 4),
        "off_cal_start_fz": round(off_cal["cal_start_fz"], 4),
        "off_raw_start_fz": round(off_raw["raw_start_fz"], 4),
        "off_cal_peak_fz": round(off_cal["cal_peak_fz"], 4),
        "off_cal_min_fz": round(off_cal["cal_min_fz"], 4),
        "off_cal_range_fz": round(off_cal["cal_range_fz"], 4),
        "off_cal_tare_off_z": round(off_cal["tare_off_z"], 4),
        "off_raw_tare_off_z": round(off_raw["tare_off_z"], 4),
        "off_cal_tail3_hot_taxels": round(off_cal["tail3_hot_taxels"], 2),
        "off_cal_tail3_ge1_taxels": round(off_cal["tail3_ge1_taxels"], 2),
        "off_cal_tail3_max_lsb": round(off_cal["tail3_max_lsb"], 2),
        "off_cal_tail_slope_n_per_s": round(off_cal["tail_slope_cal"], 3),
        "off_cal_was_active": off_cal["was_active"],
        "off_cal_is_elevated_flat": off_cal["is_elevated_flat_cal"],
        "off_cal_elevated_at_start": off_cal_elevated_at_start,
        "off_raw_elevated_at_start": off_raw_elevated_at_start,
        "off_cal_drop_frac": round(off_cal["drop_from_peak_frac"], 4),
        "n_fingers_raw_ge_thresh": n_fingers_raw_ge_thresh,
        "n_fingers_cal_ge_thresh": n_fingers_cal_ge_thresh,
        "n_fingers_raw_ge_035": n_fingers_raw_ge_035,
        "n_fingers_cal_ge_035": n_fingers_cal_ge_035,
        "all_tail3_zero_hot": all_tail3_zero_hot,
        "all_tail3_lt2_hot": all_tail3_lt2_hot,
        "max_tail3_hot_any": round(max_tail3_hot_any, 2),
        "max_tail3_lsb_any": round(max_tail3_lsb_any, 2),
        "any_zero_stuck": any_zero_stuck,
        "any_elevated_flat_cal": any_elevated_flat_cal,
        "any_elevated_flat_raw": any_elevated_flat_raw,
        "any_stuck_const_taxel": any_stuck_const_taxel,
        "max_tare_off_z": round(max_tare_off_z, 4),
        "min_tare_off_z": round(min_tare_off_z, 4),
        "max_abs_tare_off_z": round(max_abs_tare_off_z, 4),
        "any_clamped_zero": any_clamped_zero,
        "cause_primary": cause_primary,
    }

    # Add named per-finger columns
    for fn in ALL_FINGER_NAMES:
        key = fn.lower().replace("-tip", "")
        pf = per_finger.get(fn)
        if pf is None:
            row[f"f_{key}_present"] = False
            row[f"f_{key}_cal_tail3"] = None
            row[f"f_{key}_raw_tail3"] = None
            row[f"f_{key}_cal_start"] = None
            row[f"f_{key}_raw_start"] = None
            row[f"f_{key}_cal_peak"] = None
            row[f"f_{key}_tare_off_z"] = None
            row[f"f_{key}_tail3_hot"] = None
            row[f"f_{key}_zero_stuck"] = None
            row[f"f_{key}_elev_flat"] = None
        else:
            row[f"f_{key}_present"] = True
            row[f"f_{key}_cal_tail3"] = round(pf["cal_tail3_fz"], 4)
            row[f"f_{key}_raw_tail3"] = round(pf["raw_tail3_fz"], 4)
            row[f"f_{key}_cal_start"] = round(pf["cal_start_fz"], 4)
            row[f"f_{key}_raw_start"] = round(pf["raw_start_fz"], 4)
            row[f"f_{key}_cal_peak"] = round(pf["cal_peak_fz"], 4)
            row[f"f_{key}_tare_off_z"] = round(pf["tare_off_z"], 4)
            row[f"f_{key}_tail3_hot"] = round(pf["tail3_hot_taxels"], 2)
            row[f"f_{key}_zero_stuck"] = pf["is_zero_stuck"]
            row[f"f_{key}_elev_flat"] = pf["is_elevated_flat_cal"]

    return row


def main() -> None:
    zips = sorted(glob.glob(str(HF_SNAPSHOT / "shifts" / "**" / "*.zip"), recursive=True))
    print(f"Scanning {len(zips)} shift zips in {HF_SNAPSHOT}...", flush=True)

    # First pass: inspect shift_meta.json on all zips and sort chronologically by packed_at_utc
    zip_entries: List[Tuple[str, str, Dict[str, Any]]] = []
    for z in zips:
        rel = os.path.relpath(z, HF_SNAPSHOT)
        with zipfile.ZipFile(z) as zf:
            sm = json.loads(zf.read("shift_meta.json")) if "shift_meta.json" in zf.namelist() else {}
        zip_entries.append((str(sm.get("packed_at_utc") or ""), z, sm))
    zip_entries.sort(key=lambda x: (x[0], x[1]))

    unique_eps: Dict[str, Dict[str, Any]] = {}
    ep_shift_appearances: Dict[str, List[str]] = defaultdict(list)
    shift_rows: List[Dict[str, Any]] = []
    latest_by_device: Dict[str, Dict[str, Any]] = {}

    total_raw_entries = 0

    for packed_at, zpath, sm in zip_entries:
        rel = os.path.relpath(zpath, HF_SNAPSHOT)
        parts = Path(rel).parts  # shifts / YYYY-MM-DD / file.zip
        shift_date = parts[1] if len(parts) >= 3 else "unknown"
        shift_id = str(sm.get("shift_id") or Path(zpath).stem)
        worker_id = str(sm.get("worker_id") or "unknown")

        new_in_zip = 0
        ir_in_zip_total = 0
        ir_in_zip_new = 0
        ep_in_zip = 0
        sw_versions = Counter()
        model_versions = Counter()
        schema_versions = Counter()
        layouts_in_zip = Counter()
        policy_data: Optional[Dict[str, Any]] = None

        with zipfile.ZipFile(zpath) as zf:
            names = set(zf.namelist())
            if "pilot_session_policy.json" in names:
                try:
                    policy_data = json.loads(zf.read("pilot_session_policy.json"))
                except Exception:
                    policy_data = None

            meta_files = sorted(
                n for n in names
                if n.endswith("_meta.json") and not n.endswith("shift_meta.json")
            )
            for mf in meta_files:
                npz_f = mf.replace("_meta.json", ".npz")
                if npz_f not in names:
                    continue
                total_raw_entries += 1
                ep_in_zip += 1
                meta = json.loads(zf.read(mf))
                sha = str(meta.get("raw_tactile_sha256") or meta.get("content_sha256") or "")
                if not sha:
                    # fallback hash of npz bytes
                    import hashlib
                    sha = hashlib.sha256(zf.read(npz_f)).hexdigest()

                dq = meta.get("data_quality_status") or {}
                is_ir = "incomplete_release" in (dq.get("reason_codes") or [])
                if is_ir:
                    ir_in_zip_total += 1
                sw_versions[str(meta.get("software_version") or "")] += 1
                model_versions[str(meta.get("model_version") or "")] += 1
                schema_versions[str(meta.get("schema_version") or "")] += 1
                layout_dir = mf.split("/")[0] if "/" in mf else "root"
                layouts_in_zip[layout_dir] += 1

                ep_shift_appearances[sha].append(rel)
                if sha not in unique_eps:
                    new_in_zip += 1
                    if is_ir:
                        ir_in_zip_new += 1
                    row = _analyze_episode(
                        meta=meta,
                        npz_bytes=zf.read(npz_f),
                        shift_rel=rel,
                        shift_date=shift_date,
                        shift_id=shift_id,
                        packed_at_utc=packed_at,
                        layout_dir=layout_dir,
                        ep_rel=mf,
                    )
                    unique_eps[sha] = row

        shift_row = {
            "shift_zip": rel,
            "date": shift_date,
            "worker_id": worker_id,
            "shift_id": shift_id,
            "packed_at_utc": packed_at,
            "meta_episode_count": sm.get("episode_count"),
            "actual_ep_files": ep_in_zip,
            "new_unique_eps": new_in_zip,
            "ir_total_in_zip": ir_in_zip_total,
            "ir_new_in_zip": ir_in_zip_new,
            "software_versions": dict(sw_versions),
            "model_versions": dict(model_versions),
            "schema_versions": dict(schema_versions),
            "layouts": dict(layouts_in_zip),
            "shift_schema": sm.get("schema"),
            "shift_content_sha256": sm.get("shift_content_sha256"),
            "policy": policy_data,
        }
        shift_rows.append(shift_row)
        latest_by_device[worker_id] = shift_row

    rows = list(unique_eps.values())
    # Sort chronologically by timestamp
    rows.sort(key=lambda r: (r["device_id"], r["timestamp"], r["episode_id"]))

    # Save episode_metrics.csv
    ep_csv = OUT_DIR / "episode_metrics.csv"
    fieldnames = list(rows[0].keys())
    with ep_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Save shift_inventory.csv
    shift_csv = OUT_DIR / "shift_inventory.csv"
    s_fields = [k for k in shift_rows[0].keys() if k != "policy"]
    with shift_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=s_fields)
        w.writeheader()
        for sr in shift_rows:
            r2 = {k: (json.dumps(sr[k]) if isinstance(sr[k], dict) else sr[k]) for k in s_fields}
            w.writerow(r2)

    # Save summary JSON
    summary: Dict[str, Any] = {
        "dataset": "YiChuLau/paxini-paper-bag-tactile-91hz",
        "revision": "f5e872b406ffda029930e7fd7c828658adadd386",
        "n_shift_zips": len(zips),
        "total_raw_episode_entries_across_zips": total_raw_entries,
        "total_unique_episodes": len(rows),
        "by_device": {},
        "latest_by_device": latest_by_device,
    }

    for dev in sorted({r["device_id"] for r in rows}):
        drows = [r for r in rows if r["device_id"] == dev]
        ir_rows = [r for r in drows if r["has_incomplete_release"]]
        ok_rows = [r for r in drows if not r["has_incomplete_release"]]

        def _stats(sub: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
            vals = [float(r[key]) for r in sub if r.get(key) is not None and math.isfinite(float(r[key]))]
            if not vals:
                return {"n": 0}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "n": len(vals),
                "mean": round(float(np.mean(arr)), 4),
                "median": round(float(np.median(arr)), 4),
                "p25": round(float(np.percentile(arr, 25)), 4),
                "p75": round(float(np.percentile(arr, 75)), 4),
                "p90": round(float(np.percentile(arr, 90)), 4),
                "max": round(float(np.max(arr)), 4),
            }

        qc_status_c = Counter(r["qc_status"] for r in drows)
        reason_c = Counter()
        for r in drows:
            for rc in (r["qc_reasons"].split("|") if r["qc_reasons"] else []):
                reason_c[rc] += 1

        cause_c = Counter(r["cause_primary"] for r in ir_rows)
        off_cal_c = Counter(r["offending_finger_cal"] for r in ir_rows)
        off_raw_c = Counter(r["offending_finger_raw"] for r in ir_rows)
        layout_stats = {}
        for lay in sorted({r["finger_names"] for r in drows}):
            lrows = [r for r in drows if r["finger_names"] == lay]
            lir = [r for r in lrows if r["has_incomplete_release"]]
            layout_stats[lay] = {
                "total": len(lrows),
                "ir": len(lir),
                "ir_pct": round(100.0 * len(lir) / max(1, len(lrows)), 2),
                "gold": sum(1 for r in lrows if r["qc_status"] == "GOLD"),
                "causes": dict(Counter(r["cause_primary"] for r in lir)),
                "offending_cal": dict(Counter(r["offending_finger_cal"] for r in lir)),
            }

        session_stats = {}
        for key_tuple in sorted({(r["date"], r["shift_id"], r["session_id"], r["finger_names"]) for r in drows}):
            dt, shid, sessid, lay = key_tuple
            srows = [r for r in drows if (r["date"], r["shift_id"], r["session_id"], r["finger_names"]) == key_tuple]
            sir = [r for r in srows if r["has_incomplete_release"]]
            k_str = f"{dt} | {shid} | {sessid} | {lay}"
            session_stats[k_str] = {
                "date": dt,
                "shift_id": shid,
                "session_id": sessid,
                "finger_names": lay,
                "total": len(srows),
                "gold": sum(1 for r in srows if r["qc_status"] == "GOLD"),
                "review": sum(1 for r in srows if r["qc_status"] == "REVIEW"),
                "rejected": sum(1 for r in srows if r["qc_status"] == "REJECTED"),
                "ir": len(sir),
                "ir_pct": round(100.0 * len(sir) / max(1, len(srows)), 2),
                "zero_stuck": sum(1 for r in srows if r["any_zero_stuck"]),
                "elev_flat_cal": sum(1 for r in srows if r["any_elevated_flat_cal"]),
                "raw_cal_mismatch_ir": sum(1 for r in sir if r["raw_triggers_ir"] and not r["cal_triggers_ir"]),
                "cal_tail3_median_ir": round(float(np.median([r["cal_tail3_fz"] for r in sir])), 3) if sir else 0.0,
                "causes": dict(Counter(r["cause_primary"] for r in sir)),
                "offending_cal": dict(Counter(r["offending_finger_cal"] for r in sir)),
            }

        # Per-finger residual summary (flagged vs unflagged)
        pf_summary = {}
        for fn in ALL_FINGER_NAMES:
            k = fn.lower().replace("-tip", "")
            ir_present = [r for r in ir_rows if r[f"f_{k}_present"]]
            ok_present = [r for r in ok_rows if r[f"f_{k}_present"]]
            pf_summary[fn] = {
                "ir_present_n": len(ir_present),
                "ir_cal_tail3_median": round(float(np.median([r[f"f_{k}_cal_tail3"] for r in ir_present])), 3) if ir_present else None,
                "ir_cal_tail3_mean": round(float(np.mean([r[f"f_{k}_cal_tail3"] for r in ir_present])), 3) if ir_present else None,
                "ir_raw_tail3_median": round(float(np.median([r[f"f_{k}_raw_tail3"] for r in ir_present])), 3) if ir_present else None,
                "ir_cal_start_median": round(float(np.median([r[f"f_{k}_cal_start"] for r in ir_present])), 3) if ir_present else None,
                "ir_tare_off_z_median": round(float(np.median([r[f"f_{k}_tare_off_z"] for r in ir_present])), 3) if ir_present else None,
                "ir_tare_off_z_p90": round(float(np.percentile([r[f"f_{k}_tare_off_z"] for r in ir_present], 90)), 3) if ir_present else None,
                "ir_ge_035_count": sum(1 for r in ir_present if r[f"f_{k}_cal_tail3"] >= 0.35),
                "ir_zero_stuck_count": sum(1 for r in ir_present if r[f"f_{k}_zero_stuck"]),
                "ir_elev_flat_count": sum(1 for r in ir_present if r[f"f_{k}_elev_flat"]),
                "ok_present_n": len(ok_present),
                "ok_cal_tail3_median": round(float(np.median([r[f"f_{k}_cal_tail3"] for r in ok_present])), 3) if ok_present else None,
                "ok_cal_tail3_mean": round(float(np.mean([r[f"f_{k}_cal_tail3"] for r in ok_present])), 3) if ok_present else None,
                "ok_cal_start_median": round(float(np.median([r[f"f_{k}_cal_start"] for r in ok_present])), 3) if ok_present else None,
                "ok_tare_off_z_median": round(float(np.median([r[f"f_{k}_tare_off_z"] for r in ok_present])), 3) if ok_present else None,
                "ok_zero_stuck_count": sum(1 for r in ok_present if r[f"f_{k}_zero_stuck"]),
                "ok_elev_flat_count": sum(1 for r in ok_present if r[f"f_{k}_elev_flat"]),
            }

        summary["by_device"][dev] = {
            "total": len(drows),
            "qc_status": dict(qc_status_c),
            "qc_reasons": dict(reason_c),
            "ir_count": len(ir_rows),
            "ir_pct": round(100.0 * len(ir_rows) / max(1, len(drows)), 2),
            "causes": dict(cause_c),
            "offending_finger_cal": dict(off_cal_c),
            "offending_finger_raw": dict(off_raw_c),
            "single_sensor_residual_cal_in_ir": sum(1 for r in ir_rows if r["n_fingers_cal_ge_035"] == 1),
            "multi_sensor_residual_cal_in_ir": sum(1 for r in ir_rows if r["n_fingers_cal_ge_035"] >= 2),
            "zero_sensor_cal_ge_035_in_ir": sum(1 for r in ir_rows if r["n_fingers_cal_ge_035"] == 0),
            "single_sensor_residual_raw_in_ir": sum(1 for r in ir_rows if r["n_fingers_raw_ge_035"] == 1),
            "raw_triggers_ir_but_cal_passes": sum(1 for r in ir_rows if r["raw_triggers_ir"] and not r["cal_triggers_ir"]),
            "cal_triggers_ir_and_raw_triggers_ir": sum(1 for r in ir_rows if r["raw_triggers_ir"] and r["cal_triggers_ir"]),
            "tail3_vs_last1_disagree_raw_in_ir": sum(1 for r in ir_rows if r["tail3_vs_last1_disagree_raw"]),
            "tail3_vs_last1_disagree_cal_in_ir": sum(1 for r in ir_rows if r["tail3_vs_last1_disagree_cal"]),
            "all_tail3_zero_hot_in_ir": sum(1 for r in ir_rows if r["all_tail3_zero_hot"]),
            "all_tail3_lt2_hot_in_ir": sum(1 for r in ir_rows if r["all_tail3_lt2_hot"]),
            "off_cal_elevated_at_start_in_ir": sum(1 for r in ir_rows if r["off_cal_elevated_at_start"]),
            "off_raw_elevated_at_start_in_ir": sum(1 for r in ir_rows if r["off_raw_elevated_at_start"]),
            "any_zero_stuck_all": sum(1 for r in drows if r["any_zero_stuck"]),
            "any_zero_stuck_ir": sum(1 for r in ir_rows if r["any_zero_stuck"]),
            "any_elevated_flat_cal_all": sum(1 for r in drows if r["any_elevated_flat_cal"]),
            "any_elevated_flat_cal_ir": sum(1 for r in ir_rows if r["any_elevated_flat_cal"]),
            "any_stuck_const_taxel_all": sum(1 for r in drows if r["any_stuck_const_taxel"]),
            "any_stuck_const_taxel_ir": sum(1 for r in ir_rows if r["any_stuck_const_taxel"]),
            "tare_off_ge_035_all": sum(1 for r in drows if r["max_tare_off_z"] >= 0.35),
            "tare_off_ge_035_ir": sum(1 for r in ir_rows if r["max_tare_off_z"] >= 0.35),
            "tare_off_neg_le_m010_all": sum(1 for r in drows if r["min_tare_off_z"] <= -0.10),
            "any_clamped_zero_all": sum(1 for r in drows if r["any_clamped_zero"]),
            "n_calibrations": len({r["calibration_id"] for r in drows}),
            "flagged_stats": {
                "raw_tail3_fz": _stats(ir_rows, "raw_tail3_fz"),
                "cal_tail3_fz": _stats(ir_rows, "cal_tail3_fz"),
                "cal_last1_fz": _stats(ir_rows, "cal_last1_fz"),
                "raw_peak_fz": _stats(ir_rows, "raw_peak_fz"),
                "cal_peak_fz": _stats(ir_rows, "cal_peak_fz"),
                "cal_start_max_fz": _stats(ir_rows, "cal_start_max_fz"),
                "raw_start_max_fz": _stats(ir_rows, "raw_start_max_fz"),
                "time_peak_to_end_cal_s": _stats(ir_rows, "time_peak_to_end_cal_s"),
                "time_since_last_strict_contact_s": _stats(ir_rows, "time_since_last_strict_contact_s"),
                "duration_s": _stats(ir_rows, "duration_s"),
                "eff_hz": _stats(ir_rows, "eff_hz"),
                "max_gap_s": _stats(ir_rows, "max_gap_s"),
                "max_tare_off_z": _stats(ir_rows, "max_tare_off_z"),
                "off_cal_tail_slope_n_per_s": _stats(ir_rows, "off_cal_tail_slope_n_per_s"),
            },
            "unflagged_stats": {
                "raw_tail3_fz": _stats(ok_rows, "raw_tail3_fz"),
                "cal_tail3_fz": _stats(ok_rows, "cal_tail3_fz"),
                "cal_last1_fz": _stats(ok_rows, "cal_last1_fz"),
                "raw_peak_fz": _stats(ok_rows, "raw_peak_fz"),
                "cal_peak_fz": _stats(ok_rows, "cal_peak_fz"),
                "cal_start_max_fz": _stats(ok_rows, "cal_start_max_fz"),
                "raw_start_max_fz": _stats(ok_rows, "raw_start_max_fz"),
                "time_peak_to_end_cal_s": _stats(ok_rows, "time_peak_to_end_cal_s"),
                "time_since_last_strict_contact_s": _stats(ok_rows, "time_since_last_strict_contact_s"),
                "duration_s": _stats(ok_rows, "duration_s"),
                "eff_hz": _stats(ok_rows, "eff_hz"),
                "max_gap_s": _stats(ok_rows, "max_gap_s"),
                "max_tare_off_z": _stats(ok_rows, "max_tare_off_z"),
                "off_cal_tail_slope_n_per_s": _stats(ok_rows, "off_cal_tail_slope_n_per_s"),
            },
            "per_finger": pf_summary,
            "by_layout": layout_stats,
            "by_session": session_stats,
        }

    sum_json = OUT_DIR / "analysis_summary.json"
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Unique episodes: {len(rows)} (raw entries across zips: {total_raw_entries})")
    for dev, ds in summary["by_device"].items():
        print(f"  {dev}: {ds['ir_count']}/{ds['total']} incomplete_release ({ds['ir_pct']}%), GOLD={ds['qc_status'].get('GOLD',0)}, REVIEW={ds['qc_status'].get('REVIEW',0)}, REJECTED={ds['qc_status'].get('REJECTED',0)}")
        print(f"    causes: {ds['causes']}")
        print(f"    offending_cal: {ds['offending_finger_cal']}")


if __name__ == "__main__":
    main()
