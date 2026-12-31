#!/usr/bin/env python3
"""Deep forensic follow-up:
1. Within-calibration drift curves (episode #1 vs later episodes, elapsed minutes since calibration_id).
2. Unloaded taxel LSB signature (z==0,1,2,3+ when hot==0 and Fz>=0.35 N) -> broad 2-LSB preload vs local contact.
3. Exact separation of pre-existing unloaded baseline offset vs active-pinch non-release vs unloading cutoff vs tare mismatch vs QC last-3-frames rule.
4. Deployed software build / commit fingerprinting per device from latest shift zips.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HF_SNAPSHOT = Path(
    "/Users/yclau/.cache/paxini-hf-shared/"
    "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/"
    "snapshots/f5e872b406ffda029930e7fd7c828658adadd386"
)
OUT_DIR = Path(__file__).resolve().parent


def _parse_iso(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _parse_cal_time(cal_id: str) -> Optional[datetime]:
    m = re.search(r"cal_(\d{8}T\d{6}Z)", cal_id or "")
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def main() -> None:
    with (OUT_DIR / "episode_metrics.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # 1. Analyze within-calibration drift curves per device
    by_cal: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cal[(r["device_id"], r["calibration_id"])].append(r)

    drift_buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    time_buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    cal_epoch_summaries: List[Dict[str, Any]] = []

    for (dev, cal_id), eps in sorted(by_cal.items()):
        eps.sort(key=lambda x: (x["timestamp"], x["episode_id"]))
        cal_t = _parse_cal_time(cal_id)
        ir_first3 = sum(1 for e in eps[:3] if e["has_incomplete_release"] == "True")
        ir_rest = sum(1 for e in eps[3:] if e["has_incomplete_release"] == "True")
        tail_first3 = [float(e["cal_tail3_fz"]) for e in eps[:3]]
        tail_last3 = [float(e["cal_tail3_fz"]) for e in eps[-3:]]
        max_tare = max(float(e["max_tare_off_z"]) for e in eps)
        cal_epoch_summaries.append({
            "device_id": dev,
            "calibration_id": cal_id,
            "date": eps[0]["date"],
            "finger_names": eps[0]["finger_names"],
            "n_eps": len(eps),
            "ir_total": sum(1 for e in eps if e["has_incomplete_release"] == "True"),
            "ir_pct": round(100.0 * sum(1 for e in eps if e["has_incomplete_release"] == "True") / max(1, len(eps)), 1),
            "ir_first3": ir_first3,
            "tail_first3_med": round(float(np.median(tail_first3)), 3),
            "tail_last3_med": round(float(np.median(tail_last3)), 3),
            "max_tare_off_z": round(max_tare, 3),
            "first_ts": eps[0]["timestamp"],
            "last_ts": eps[-1]["timestamp"],
        })

        for idx, e in enumerate(eps):
            if idx == 0:
                bk = "01_ep1"
            elif idx <= 2:
                bk = "02_ep2_3"
            elif idx <= 9:
                bk = "03_ep4_10"
            elif idx <= 29:
                bk = "04_ep11_30"
            elif idx <= 99:
                bk = "05_ep31_100"
            else:
                bk = "06_ep101+"
            drift_buckets[dev][bk].append(e)

            ep_t = _parse_iso(e["timestamp"])
            if cal_t and ep_t:
                mins = (ep_t - cal_t).total_seconds() / 60.0
                if mins < 1.0:
                    tb = "01_lt1m"
                elif mins < 5.0:
                    tb = "02_1_5m"
                elif mins < 15.0:
                    tb = "03_5_15m"
                elif mins < 30.0:
                    tb = "04_15_30m"
                elif mins < 60.0:
                    tb = "05_30_60m"
                else:
                    tb = "06_60m+"
                time_buckets[dev][tb].append(e)

    # Save calibration epoch summary CSV
    cal_csv = OUT_DIR / "calibration_epochs.csv"
    with cal_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cal_epoch_summaries[0].keys()))
        w.writeheader()
        w.writerows(cal_epoch_summaries)

    # 2. Scan raw taxel z-value distribution on unloaded-but-elevated tails (tail3_hot == 0, cal_tail3 >= 0.35)
    # and check pre-existing unloaded baseline (start_hot == 0 AND start_fz >= 0.35 on offending finger!)
    taxel_z_hist_ir_unloaded = Counter()
    taxel_z_hist_ok_unloaded = Counter()
    preexisting_unloaded_count = Counter()  # per device
    preexisting_loaded_count = Counter()    # per device
    unloaded_tail_ge1_counts: Dict[str, List[float]] = defaultdict(list)

    # Group by zip so we open each zip only once for unique episodes
    by_zip: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_zip[r["shift_zip"]].append(r)

    # Also inspect detailed QC-rule counterfactuals (read-only analysis, NOT changing thresholds!)
    qc_rule_stats: Dict[str, Counter] = defaultdict(Counter)

    # Track per-finger start_hot & tail_hot on offending finger
    refined_causes: Dict[str, Counter] = defaultdict(Counter)
    # Detailed quarantine candidates (by date, shift_id, session_id, layout, calibration_id)
    bad_cal_epochs_w02 = []

    for zrel, zrows in sorted(by_zip.items()):
        zp = HF_SNAPSHOT / zrel
        with zipfile.ZipFile(zp) as zf:
            for r in zrows:
                dev = r["device_id"]
                has_ir = r["has_incomplete_release"] == "True"
                if not has_ir:
                    # Sample subset of unflagged for unloaded taxel z histogram
                    if len(taxel_z_hist_ok_unloaded) < 50000:
                        npz_rel = r["ep_rel"].replace("_meta.json", ".npz")
                        with np.load(io.BytesIO(zf.read(npz_rel))) as arrs:
                            tz = arrs["tactile_taxels"][-3:, :, :, 2]
                            vals, cnts = np.unique(tz, return_counts=True)
                            for v, c in zip(vals.tolist(), cnts.tolist()):
                                taxel_z_hist_ok_unloaded[int(v)] += int(c)
                    continue

                meta = json.loads(zf.read(r["ep_rel"]))
                npz_rel = r["ep_rel"].replace("_meta.json", ".npz")
                with np.load(io.BytesIO(zf.read(npz_rel))) as arrs:
                    ts = np.asarray(arrs["timestamps_s"], dtype=np.float64)
                    tax = np.asarray(arrs["tactile_taxels"], dtype=np.int16)
                    raw_wr = np.asarray(arrs["resultant_wrench"], dtype=np.float64)
                cal_wr = np.asarray(meta.get("calibrated_wrench_n", raw_wr), dtype=np.float64)
                fnames = list(meta.get("finger_names") or [])
                off_name = r["offending_finger_cal"]
                fi = fnames.index(off_name) if off_name in fnames else 0

                tz_off = tax[:, fi, :, 2]
                start_hot = float(np.mean(np.sum(tz_off[:3] >= 3, axis=1)))
                tail_hot = float(np.mean(np.sum(tz_off[-3:] >= 3, axis=1)))
                tail_ge1 = float(np.mean(np.sum(tz_off[-3:] >= 1, axis=1)))
                tail_z2_frac = float(np.mean(tz_off[-3:][tz_off[-3:] >= 1] == 2)) if np.any(tz_off[-3:] >= 1) else 0.0

                cal_start = float(np.mean(np.clip(cal_wr[:3, fi, 2], 0.0, None)))
                cal_tail3 = float(np.mean(np.clip(cal_wr[-3:, fi, 2], 0.0, None)))
                cal_peak_f = float(np.max(np.clip(cal_wr[:, fi, 2], 0.0, None)))
                cal_min_f = float(np.min(np.clip(cal_wr[:, fi, 2], 0.0, None)))

                if tail_hot < 0.5:
                    vals, cnts = np.unique(tz_off[-3:], return_counts=True)
                    for v, c in zip(vals.tolist(), cnts.tolist()):
                        taxel_z_hist_ir_unloaded[int(v)] += int(c)
                    unloaded_tail_ge1_counts[dev].append(tail_ge1)

                if cal_start >= 0.35 and start_hot < 2.0:
                    preexisting_unloaded_count[dev] += 1
                elif cal_start >= 0.35:
                    preexisting_loaded_count[dev] += 1

                # Refined mutually-exclusive physical/algorithmic classification:
                raw_ir = r["raw_triggers_ir"] == "True"
                cal_ir = r["cal_triggers_ir"] == "True"
                dur_s = float(r["duration_s"])
                t_pk_end = float(r["time_peak_to_end_cal_s"])
                slope = float(r["off_cal_tail_slope_n_per_s"])
                was_active = r["off_cal_was_active"] == "True"
                elev_flat = r["off_cal_is_elevated_flat"] == "True"
                all_lt2_hot = r["all_tail3_lt2_hot"] == "True"
                all_zero_hot = r["all_tail3_zero_hot"] == "True"

                # Check if ALL active fingers released cleanly (<0.35 N) and ONLY non-active finger had residual
                cal_fz_all = np.clip(cal_wr[:, :, 2], 0.0, None)
                per_f_peak = np.max(cal_fz_all, axis=0)
                per_f_min = np.min(cal_fz_all, axis=0)
                per_f_tail3 = np.mean(cal_fz_all[-3:], axis=0)
                per_f_ever_hot2 = np.max(np.sum(tax[:, :, :, 2] >= 3, axis=2), axis=0) >= 2
                active_mask = per_f_ever_hot2 | ((per_f_peak - per_f_min >= 0.30) & (per_f_peak >= 0.60))
                cal_peak_global = float(np.max(cal_fz_all))
                cal_thresh = max(0.35, 0.30 * cal_peak_global)
                active_max_tail3 = float(np.max(per_f_tail3[active_mask])) if np.any(active_mask) else 0.0
                only_inactive_triggered = bool(cal_ir and active_max_tail3 < cal_thresh)

                if raw_ir and not cal_ir:
                    rc = "1_raw_vs_cal_tare_mismatch"
                elif dur_s >= 4.4 or (t_pk_end < 0.08 and cal_tail3 >= 0.85 * max(cal_peak_f, 1e-6)):
                    rc = "6_timeout_or_truncated_near_peak"
                elif only_inactive_triggered or (not was_active) or elev_flat:
                    rc = "2_non_contact_or_flat_stuck_baseline"
                elif not all_lt2_hot:
                    rc = "5_physical_incomplete_release_or_recontact"
                elif slope <= -0.5:
                    rc = "4_unloading_cutoff_at_0.15s_debounce"
                elif cal_start >= 0.35 and start_hot < 2.0:
                    rc = "3a_drifted_unloaded_baseline_present_before_pinch"
                else:
                    rc = "3b_post_pinch_broad_2lsb_residual_no_local_contact"
                refined_causes[dev][rc] += 1

                # QC rule analysis (without changing thresholds!)
                qc_rule_stats[dev]["total_ir"] += 1
                if raw_ir and not cal_ir:
                    qc_rule_stats[dev]["raw_only_cal_passes"] += 1
                if r["tail3_vs_last1_disagree_cal"] == "True":
                    qc_rule_stats[dev]["tail3_above_but_last1_below_cal"] += 1
                if r["tail3_vs_last1_disagree_raw"] == "True":
                    qc_rule_stats[dev]["tail3_above_but_last1_below_raw"] += 1
                if all_zero_hot:
                    qc_rule_stats[dev]["tail3_zero_hot_taxels_all_fingers"] += 1
                if all_lt2_hot:
                    qc_rule_stats[dev]["tail3_lt2_hot_taxels_all_fingers"] += 1
                if all_zero_hot and tail_z2_frac >= 0.90:
                    qc_rule_stats[dev]["tail3_pure_2lsb_broad_offset"] += 1
                if only_inactive_triggered:
                    qc_rule_stats[dev]["only_non_contact_finger_above_thresh"] += 1
                if slope <= -0.5 and all_lt2_hot:
                    qc_rule_stats[dev]["still_unloading_fast_when_015s_ended"] += 1
                # Check if 0.30*peak vs 0.35N floor triggered
                if cal_peak_global >= 0.60 and cal_ir:
                    if 0.30 * cal_peak_global > 0.35:
                        qc_rule_stats[dev]["thresh_was_30pct_peak"] += 1
                    else:
                        qc_rule_stats[dev]["thresh_was_035N_floor"] += 1
                # Check if cal_tail3 >= 0.35 AND < 0.30*peak vs >= 0.30*peak
                if cal_tail3 >= 1.0:
                    qc_rule_stats[dev]["cal_tail3_ge_1_0N"] += 1
                elif cal_tail3 >= 0.5:
                    qc_rule_stats[dev]["cal_tail3_0_5_to_1_0N"] += 1
                else:
                    qc_rule_stats[dev]["cal_tail3_lt_0_5N"] += 1

    # 3. Deployed build fingerprinting across devices & dates
    version_evidence: Dict[str, Any] = {}
    for dev in sorted({r["device_id"] for r in rows}):
        drows = [r for r in rows if r["device_id"] == dev]
        by_date = {}
        for dt in sorted({r["date"] for r in drows}):
            dtrows = [r for r in drows if r["date"] == dt]
            jerks = [float(r["stored_max_jerk"]) for r in dtrows if r["stored_max_jerk"] and r["stored_max_jerk"] != "nan"]
            max_j = max(jerks) if jerks else 0.0
            gt_180_j = sum(1 for j in jerks if j > 180.0)
            # Check if burst dt (<5ms) caused huge jerk (>500 N/s, impossible after fbc738f floor unless huge jump)
            gt_500_j = sum(1 for j in jerks if j > 500.0)
            batches = sorted({r["batch_id"] for r in dtrows})
            has_laptopv2_ns = any("LAPTOPV2" in b or dev.upper() in b.upper() for b in batches)
            used_cal_qc_vals = Counter(r["used_calibrated_qc_wrench"] for r in dtrows)
            by_date[dt] = {
                "n_eps": len(dtrows),
                "first_ts": min(r["timestamp"] for r in dtrows),
                "last_ts": max(r["timestamp"] for r in dtrows),
                "software_versions": dict(Counter(r["software_version"] for r in dtrows)),
                "driver_versions": dict(Counter(r["driver_version"] for r in dtrows)),
                "firmware_versions": dict(Counter(r["firmware_version"] for r in dtrows)),
                "model_versions": dict(Counter(r["model_version"] for r in dtrows)),
                "schema_versions": dict(Counter(r["schema_version"] for r in dtrows)),
                "used_calibrated_qc_wrench": dict(used_cal_qc_vals),
                "movement_artefacts_count": sum(1 for r in dtrows if r["has_movement_artefacts"] == "True"),
                "movement_artefacts_pct": round(100.0 * sum(1 for r in dtrows if r["has_movement_artefacts"] == "True") / max(1, len(dtrows)), 1),
                "stored_max_jerk_max": round(max_j, 1),
                "stored_jerk_gt_500_count": gt_500_j,
                "sample_batch_ids": batches[:5],
                "has_device_namespaced_batch": has_laptopv2_ns,
            }
        version_evidence[dev] = by_date

    # Summarize drift buckets
    drift_summary = {}
    for dev, bmap in drift_buckets.items():
        drift_summary[dev] = {}
        for bk, eps in sorted(bmap.items()):
            ir_n = sum(1 for e in eps if e["has_incomplete_release"] == "True")
            drift_summary[dev][bk] = {
                "n": len(eps),
                "ir": ir_n,
                "ir_pct": round(100.0 * ir_n / max(1, len(eps)), 1),
                "cal_tail3_med": round(float(np.median([float(e["cal_tail3_fz"]) for e in eps])), 3),
                "cal_start_med": round(float(np.median([float(e["cal_start_max_fz"]) for e in eps])), 3),
            }

    time_summary = {}
    for dev, bmap in time_buckets.items():
        time_summary[dev] = {}
        for tb, eps in sorted(bmap.items()):
            ir_n = sum(1 for e in eps if e["has_incomplete_release"] == "True")
            time_summary[dev][tb] = {
                "n": len(eps),
                "ir": ir_n,
                "ir_pct": round(100.0 * ir_n / max(1, len(eps)), 1),
                "cal_tail3_med": round(float(np.median([float(e["cal_tail3_fz"]) for e in eps])), 3),
            }

    out = {
        "refined_causes": {d: dict(sorted(c.items())) for d, c in refined_causes.items()},
        "preexisting_unloaded_at_start_in_ir": dict(preexisting_unloaded_count),
        "preexisting_loaded_at_start_in_ir": dict(preexisting_loaded_count),
        "qc_rule_stats": {d: dict(sorted(c.items())) for d, c in qc_rule_stats.items()},
        "taxel_z_hist_ir_unloaded_top10": taxel_z_hist_ir_unloaded.most_common(10),
        "taxel_z_hist_ok_unloaded_top10": taxel_z_hist_ok_unloaded.most_common(10),
        "unloaded_tail_ge1_taxels_median": {
            d: round(float(np.median(v)), 1) for d, v in unloaded_tail_ge1_counts.items() if v
        },
        "drift_by_ep_index_since_cal": drift_summary,
        "drift_by_minutes_since_cal": time_summary,
        "version_evidence_by_device_and_date": version_evidence,
    }
    (OUT_DIR / "deep_forensics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
