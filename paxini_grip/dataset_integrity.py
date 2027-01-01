"""WS-B2 / WS-B3 / WS-B4 Dataset Integrity, Leakage Audit, Confounding Baselines & Gen 5 Evaluation.

Consolidates scientific dataset auditing and reproducible evaluation for
``YiChuLau/paxini-paper-bag-tactile-91hz`` (pinned revision ``f5e872b4``) without
extracting shift zips to disk and without ever modifying shipped model weights or raw data.

Capabilities:
  - **WS-B2 (Specimen Leakage & Dec 28 Dispute Quarantine)**:
      Audits all physical specimen ID collisions, temporal burst / loaf-repetition leakage
      channels, single-class calibration & 3-finger hardware confounds, and the Dec 28
      (``B20261228-*``) un-namespaced schedule / label dispute; emits conservative
      zero-leakage partition manifests (``train`` / ``independent_val`` / ``untouched_final_holdout``
      + explicit ``embargo_buffer`` and ``quarantined`` lists).
  - **WS-B3 (Confounding & Dataset Bias Baselines)**:
      Quantifies device/operator/date/finger-set/calibration/batch confounding (Cramér's V,
      NMI, conditional purity) and evaluates metadata-only, resting baseline-offset (zero-load
      sensor tare/drift), scalar-protocol, 1-axis load-cell, and physics baselines under both
      specimen-ID 5-fold CV and strict batch-disjoint / chronological-block evaluation.
  - **WS-B4 (Independent Frozen Gen 5 Benchmark Reproduction)**:
      Evaluates frozen ``models/bakery_tacnet_v2.npz`` separately on native 4F, native 3F,
      simulated-2F (explicit ``Index-Tip + Middle-Tip`` AND ``top-2 peak-Fz``), and real-2F
      (reporting ``UNKNOWN`` where 6-class real-2F data is absent, plus an auxiliary
      cross-domain probe on legacy ``paper_bag_joint_391.zip`` real-2F recordings).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .blind_classifier import EpisodeTensors, extract_episode_tensors
from .dataset_audit import _atomic_write_json, _atomic_write_text, _sha256_file
from .tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES, TacNetV2

UNKNOWN = "UNKNOWN"
GEN5_CUTOFF_PACKED_AT_UTC = "2026-12-30T07:05:07.558+00:00"
PARTITION_MANIFEST_SCHEMA = "paxini_ws_b2_partition_manifest_v1"
MASKED_PHYS_INDICES: Tuple[int, ...] = (21, 22, 23, 24)
BAKERY_SKUS: Tuple[str, ...] = ("croissant", "soft_bun", "white_sandwich_bread")
BAKERY_FRESHNESS: Tuple[str, ...] = ("verified_fresh", "verified_stale")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_iso_ts(raw: str) -> float:
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _cramers_v_and_nmi(xs: Sequence[str], ys: Sequence[str]) -> Dict[str, float]:
    """Compute Cramér's V, normalized mutual information (NMI), and conditional purity H(Y|X)."""
    n = len(xs)
    if n == 0 or len(ys) != n:
        return {"n": 0, "cramers_v": 0.0, "nmi": 0.0, "conditional_purity": 0.0}
    x_vals = sorted(set(xs))
    y_vals = sorted(set(ys))
    x_idx = {v: i for i, v in enumerate(x_vals)}
    y_idx = {v: i for i, v in enumerate(y_vals)}
    table = np.zeros((len(x_vals), len(y_vals)), dtype=np.float64)
    for xv, yv in zip(xs, ys):
        table[x_idx[xv], y_idx[yv]] += 1.0

    row_sums = table.sum(axis=1)
    col_sums = table.sum(axis=0)
    expected = np.outer(row_sums, col_sums) / float(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_terms = np.where(expected > 0.0, ((table - expected) ** 2) / expected, 0.0)
    chi2 = float(chi2_terms.sum())
    k_min = min(len(x_vals) - 1, len(y_vals) - 1)
    cramers_v = math.sqrt(chi2 / (float(n) * k_min)) if k_min > 0 else 0.0

    p_xy = table / float(n)
    p_x = row_sums / float(n)
    p_y = col_sums / float(n)
    hx = float(-np.sum(p_x[p_x > 0] * np.log2(p_x[p_x > 0])))
    hy = float(-np.sum(p_y[p_y > 0] * np.log2(p_y[p_y > 0])))
    mi = 0.0
    for i in range(len(x_vals)):
        for j in range(len(y_vals)):
            if p_xy[i, j] > 0.0:
                mi += float(p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i] * p_y[j])))
    denom = math.sqrt(hx * hy)
    nmi = (mi / denom) if denom > 1e-12 else 0.0
    purity = float(table.max(axis=1).sum() / float(n))
    return {
        "n": int(n),
        "n_x_levels": len(x_vals),
        "n_y_levels": len(y_vals),
        "cramers_v": round(cramers_v, 4),
        "nmi": round(nmi, 4),
        "conditional_purity": round(purity, 4),
    }


def _extract_resting_baseline_features(
    tax: np.ndarray,
    wr: np.ndarray,
    finger_names: Sequence[str],
) -> Dict[str, Any]:
    """Extract zero-load / pre-contact resting baseline offsets from raw `(T, F, ...)` tensors.

    Uses the lowest-total-Fz frame and first-3-frame mean (before peak squeeze) to measure
    per-finger wrench offsets and per-taxel resting tare signatures independent of bread contact.
    """
    t_len = int(wr.shape[0]) if wr.ndim >= 2 else 0
    n_f = int(wr.shape[1]) if wr.ndim >= 2 else 0
    if t_len == 0 or n_f == 0:
        return {
            "base_wr_12": np.zeros((12,), dtype=np.float32),
            "base_tax_mean_12": np.zeros((12,), dtype=np.float32),
            "base_tax_std_12": np.zeros((12,), dtype=np.float32),
            "base_tax_fz_340": np.zeros((340,), dtype=np.float32),
            "min_fz_frame_mean_n": 0.0,
            "first3_fz_mean_n": 0.0,
            "last3_fz_mean_n": 0.0,
            "first3_abs_fxy_mean_n": 0.0,
            "n_precontact_frames": 0,
        }

    # Map fingers into canonical 4-slot order: Index, Middle, Ring, Little (or fallback by slot)
    canon = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    slot_map: List[Optional[int]] = []
    fn_list = list(finger_names)
    for cname in canon:
        if cname in fn_list:
            slot_map.append(fn_list.index(cname))
        else:
            slot_map.append(None)

    tot_fz_t = np.sum(np.maximum(wr[:, :, 2], 0.0), axis=1)
    peak_fz = float(np.max(tot_fz_t)) if tot_fz_t.size else 0.0
    min_idx = int(np.argmin(tot_fz_t))
    pre_mask = tot_fz_t <= max(0.15 * peak_fz, 0.25)
    pre_idxs = np.flatnonzero(pre_mask)
    if pre_idxs.size == 0:
        pre_idxs = np.array([min_idx], dtype=np.int64)

    first_k = min(3, t_len)
    last_k = min(3, t_len)
    first3_wr = wr[:first_k]  # (k, F, 3)
    last3_wr = wr[t_len - last_k :]
    min_wr = wr[min_idx]  # (F, 3)
    min_tax = tax[min_idx].astype(np.float32)  # (F, 85, 3)
    first3_tax = tax[:first_k].astype(np.float32)

    base_wr_12 = np.zeros((4, 3), dtype=np.float32)
    base_tax_mean_12 = np.zeros((4, 3), dtype=np.float32)
    base_tax_std_12 = np.zeros((4, 3), dtype=np.float32)
    base_tax_fz_340 = np.zeros((4, 85), dtype=np.float32)

    for s_i, f_i in enumerate(slot_map):
        if f_i is not None and f_i < n_f:
            base_wr_12[s_i] = np.mean(first3_wr[:, f_i, :], axis=0)
            base_tax_mean_12[s_i] = np.mean(first3_tax[:, f_i, :, :], axis=(0, 1))
            base_tax_std_12[s_i] = np.std(first3_tax[:, f_i, :, :], axis=(0, 1))
            base_tax_fz_340[s_i] = min_tax[f_i, :, 2]

    return {
        "base_wr_12": base_wr_12.reshape(-1),
        "base_tax_mean_12": base_tax_mean_12.reshape(-1),
        "base_tax_std_12": base_tax_std_12.reshape(-1),
        "base_tax_fz_340": base_tax_fz_340.reshape(-1),
        "min_fz_frame_mean_n": float(np.mean(min_wr[:, 2])),
        "first3_fz_mean_n": float(np.mean(first3_wr[:, :, 2])),
        "last3_fz_mean_n": float(np.mean(last3_wr[:, :, 2])),
        "first3_abs_fxy_mean_n": float(np.mean(np.hypot(first3_wr[:, :, 0], first3_wr[:, :, 1]))),
        "n_precontact_frames": int(pre_idxs.size),
    }


def load_gold_episodes_with_arrays(
    snapshot_dir: Path,
    episodes_by_sha: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Load all GOLD episodes and extract deterministic 4F/native tensors + resting baselines directly from shift zips."""
    gold_meta = [dict(v) for v in episodes_by_sha.values() if str(v.get("qc_status")).upper() == "GOLD"]
    gold_meta.sort(key=lambda r: (str(r.get("recorded_at_utc") or ""), str(r.get("raw_tactile_sha256") or "")))

    by_zip: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in gold_meta:
        by_zip[str(r["last_zip"])].append(r)

    loaded: List[Dict[str, Any]] = []
    for rel_zip, recs in sorted(by_zip.items()):
        zp = snapshot_dir / rel_zip
        with zipfile.ZipFile(zp, "r") as zf:
            for r in recs:
                raw = zf.read(str(r["npz_path"]))
                with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                    ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                    tax = np.asarray(d["tactile_taxels"], dtype=np.float32)
                    wr = np.asarray(d["resultant_wrench"], dtype=np.float32)
                    met = np.asarray(d["contact_metrics"], dtype=np.float32) if "contact_metrics" in d.files else None
                fnames = list(r.get("finger_names") or [])
                ep_native = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
                resting = _extract_resting_baseline_features(tax, wr, fnames)
                rec_out = dict(r)
                rec_out["joint_class"] = f"{r['product_identity']}|{r['freshness']}"
                rec_out["n_fingers"] = int(tax.shape[1]) if tax.ndim == 4 else len(fnames)
                rec_out["recorded_ts"] = _parse_iso_ts(str(r.get("recorded_at_utc") or ""))
                rec_out["is_post_gen5_cutoff"] = str(r.get("first_packed_at_utc") or "") > GEN5_CUTOFF_PACKED_AT_UTC
                rec_out["ts"] = ts
                rec_out["tax"] = tax
                rec_out["wr"] = wr
                rec_out["met"] = met
                rec_out["ep_native"] = ep_native
                rec_out["resting"] = resting
                loaded.append(rec_out)

    loaded.sort(key=lambda r: (r["recorded_ts"], r["raw_tactile_sha256"]))
    return loaded


# ---------------------------------------------------------------------------
# WS-B2: Physical-Specimen Leakage Audit, Dec 28 Quarantine & Partition Manifests
# ---------------------------------------------------------------------------


def _classify_dec28_dispute_reasons(rec: Mapping[str, Any]) -> List[str]:
    """Return explicit quarantine reason tags for any episode belonging to the Dec 28 dispute scope."""
    reasons: List[str] = []
    bid = str(rec.get("batch_id") or "")
    day = str(rec.get("first_date_dir") or "")
    fset = ",".join(rec.get("finger_names") or [])
    dev = str(rec.get("device_id") or "")

    if bid.startswith("B20261228"):
        reasons.append("unnamespaced_b20261228_schedule")
    if day == "2026-12-28":
        reasons.append("dec28_pre_tare_and_qc_fix_regime")
    elif bid.startswith("B20261228") and day == "2026-12-29":
        reasons.append("dec29_morning_stale_dec28_schedule_overlap")
    if fset == "Thumb-Tip,Index-Tip,Middle-Tip,Ring-Tip":
        reasons.append("non_canonical_thumb_finger_layout")
    if dev in ("glove_win_01", "glove_win_03"):
        reasons.append(f"dec28_only_device_{dev}")
    if bid == "B20261228-SOFT-STALE" and day == "2026-12-29":
        reasons.append("empirical_freshness_label_inversion_vs_laptopv2")
    if bid in ("B20261228-WHITE-FRESH", "B20261228-WHITE-STALE"):
        reasons.append("empirical_sku_signal_mismatch_vs_laptopv2")
    return reasons


def _assign_contiguous_blocks_with_embargo(
    rows_sorted: Sequence[Dict[str, Any]],
    *,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    embargo_count: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a chronologically ordered class sequence into train / val / holdout with embargo buffers.

    Keeps duplicate ``physical_specimen_id`` occurrences atomic (never splits a specimen ID across blocks).
    """
    # Group consecutive or duplicate physical_specimen_ids into atomic units ordered by earliest ts
    by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows_sorted:
        sid = str(r.get("physical_specimen_id") or r["raw_tactile_sha256"])
        by_sid[sid].append(r)
    units = sorted(by_sid.values(), key=lambda grp: (grp[0]["recorded_ts"], grp[0]["raw_tactile_sha256"]))
    n_units = len(units)

    if n_units < 6:
        # Too small for embargo; put all in train and leave val/holdout empty
        flat = [r for u in units for r in u]
        return flat, [], [], []

    eff_emb = min(embargo_count, max(1, n_units // 20))
    usable = n_units - 2 * eff_emb
    if usable < 3:
        eff_emb = 0
        usable = n_units

    n_train = max(1, int(round(usable * train_frac)))
    n_val = max(1, int(round(usable * val_frac)))
    if n_train + n_val >= usable:
        n_val = max(1, usable - n_train - 1)
    n_hold = max(1, usable - n_train - n_val)
    # Rebalance train if rounding pushed sum off
    n_train = usable - n_val - n_hold

    i1 = n_train
    i2 = i1 + eff_emb
    i3 = i2 + n_val
    i4 = i3 + eff_emb

    tr = [r for u in units[:i1] for r in u]
    emb1 = [r for u in units[i1:i2] for r in u]
    va = [r for u in units[i2:i3] for r in u]
    emb2 = [r for u in units[i3:i4] for r in u]
    ho = [r for u in units[i4:] for r in u]
    return tr, va, ho, emb1 + emb2


def _verify_partition_disjointness(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    strict_batch_classes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Assert zero leakage across ALL partition buckets (train / val / holdout / embargo / quarantines)."""
    ordered_buckets = [
        "train",
        "independent_val",
        "untouched_final_holdout",
        "embargo_buffer",
        "quarantined_dec28_disputed",
        "quarantined_3f_hardware_confound",
    ]
    present = [n for n in ordered_buckets if n in splits] + [
        n for n in sorted(splits.keys()) if n not in ordered_buckets
    ]
    dims = ("raw_tactile_sha256", "active_contact_tactile_sha256", "physical_specimen_id")
    overlaps: Dict[str, int] = {}

    for dim in dims:
        sets = {
            sp: {str(r.get(dim) or "").strip().lower() for r in splits[sp] if str(r.get(dim) or "").strip()}
            for sp in present
        }
        ov = 0
        pairs: List[str] = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                inter = sets[present[i]] & sets[present[j]]
                if inter:
                    ov += len(inter)
                    pairs.append(f"{present[i]}<->{present[j]}({len(inter)})")
        overlaps[dim] = ov
        if ov != 0:
            raise AssertionError(
                f"Partition leakage detected on {dim}: {ov} overlapping keys across {', '.join(pairs)}"
            )

    # Verify batch_id and calibration_id disjointness between train and (val + holdout) for strict_batch_classes
    batch_ov = 0
    cal_ov = 0
    if strict_batch_classes:
        scls = set(strict_batch_classes)
        tr_batches = {str(r["batch_id"]) for r in splits.get("train", []) if r["joint_class"] in scls}
        ev_batches = {
            str(r["batch_id"])
            for sp in ("independent_val", "untouched_final_holdout")
            for r in splits.get(sp, [])
            if r["joint_class"] in scls
        }
        batch_ov = len(tr_batches & ev_batches)
        if batch_ov != 0:
            raise AssertionError(f"Batch leakage on strict classes: {sorted(tr_batches & ev_batches)}")

        tr_cals = {str(r["calibration_id"]) for r in splits.get("train", []) if r["joint_class"] in scls and r.get("calibration_id")}
        ev_cals = {
            str(r["calibration_id"])
            for sp in ("independent_val", "untouched_final_holdout")
            for r in splits.get(sp, [])
            if r["joint_class"] in scls and r.get("calibration_id")
        }
        cal_ov = len(tr_cals & ev_cals)
        if cal_ov != 0:
            raise AssertionError(f"Calibration leakage on strict classes: {sorted(tr_cals & ev_cals)}")

    return {
        "zero_leakage_verified": True,
        "checked_buckets": present,
        "overlaps": overlaps,
        "strict_classes_train_vs_eval_batch_overlap": batch_ov,
        "strict_classes_train_vs_eval_calibration_overlap": cal_ov,
    }


def _compact_manifest_row(r: Mapping[str, Any], extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "raw_tactile_sha256": r["raw_tactile_sha256"],
        "active_contact_tactile_sha256": r.get("active_contact_tactile_sha256", ""),
        "episode_id": r["episode_id"],
        "physical_specimen_id": r["physical_specimen_id"],
        "joint_class": r["joint_class"],
        "product_identity": r["product_identity"],
        "freshness": r["freshness"],
        "batch_id": r["batch_id"],
        "calibration_id": r.get("calibration_id", ""),
        "device_id": r["device_id"],
        "first_date_dir": r["first_date_dir"],
        "recorded_at_utc": r["recorded_at_utc"],
        "n_fingers": int(r["n_fingers"]),
        "finger_names": list(r.get("finger_names") or []),
        "is_post_gen5_cutoff": bool(r.get("is_post_gen5_cutoff", False)),
    }
    if extra:
        out.update(extra)
    return out


def run_leakage_and_partition_audit(
    gold_episodes: Sequence[Dict[str, Any]],
    *,
    hf_revision: str,
    embargo_count: int = 10,
) -> Dict[str, Any]:
    """Run WS-B2 physical-specimen leakage audit, Dec 28 dispute quarantine, and emit partition manifests."""
    # 1. Physical specimen ID collision audit
    by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in gold_episodes:
        by_sid[str(r.get("physical_specimen_id") or "")].append(r)

    cross_device_collisions: List[Dict[str, Any]] = []
    same_device_duplicates: List[Dict[str, Any]] = []
    for sid, rows in sorted(by_sid.items()):
        if not sid or len(rows) <= 1:
            continue
        devs = sorted({str(x["device_id"]) for x in rows})
        entry = {
            "physical_specimen_id": sid,
            "count": len(rows),
            "devices": devs,
            "dates": sorted({str(x["first_date_dir"]) for x in rows}),
            "batches": sorted({str(x["batch_id"]) for x in rows}),
            "classes": sorted({str(x["joint_class"]) for x in rows}),
            "shas": [x["raw_tactile_sha256"][:12] for x in rows],
        }
        if len(devs) > 1:
            cross_device_collisions.append(entry)
        else:
            same_device_duplicates.append(entry)

    # 2. Temporal burst / same-loaf repetition analysis (consecutive pinches <= 15s / <= 60s within same batch)
    by_batch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in gold_episodes:
        by_batch[str(r["batch_id"])].append(r)
    burst_stats: Dict[str, Any] = {}
    all_dts: List[float] = []
    for bid, rows in sorted(by_batch.items()):
        rs = sorted(rows, key=lambda x: x["recorded_ts"])
        dts = [rs[i]["recorded_ts"] - rs[i - 1]["recorded_ts"] for i in range(1, len(rs)) if rs[i]["recorded_ts"] >= rs[i - 1]["recorded_ts"]]
        all_dts.extend([dt for dt in dts if dt <= 120.0])
        # Count distinct temporal bursts separated by > 60s
        n_bursts_60s = 1 + sum(1 for dt in dts if dt > 60.0) if rs else 0
        n_bursts_300s = 1 + sum(1 for dt in dts if dt > 300.0) if rs else 0
        span_min = round((rs[-1]["recorded_ts"] - rs[0]["recorded_ts"]) / 60.0, 2) if len(rs) >= 2 else 0.0
        burst_stats[bid] = {
            "n_gold": len(rs),
            "unique_specimen_ids": len({x["physical_specimen_id"] for x in rs}),
            "unique_calibrations": len({x["calibration_id"] for x in rs if x.get("calibration_id")}),
            "span_minutes": span_min,
            "median_inter_pinch_s": round(float(np.median([dt for dt in dts if dt <= 120.0])), 2) if any(dt <= 120.0 for dt in dts) else None,
            "frac_pinches_le_10s": round(float(np.mean([dt <= 10.0 for dt in dts])), 4) if dts else 0.0,
            "n_bursts_gt_60s": n_bursts_60s,
            "n_bursts_gt_300s": n_bursts_300s,
        }

    # 3. Empirical signal-consistency audit of B20261228-* vs clean B20261229-LAPTOPV2-* 4F reference
    # Keep physical_specimen_id strictly atomic across ALL buckets (including quarantines):
    # any 4F episode sharing a physical_specimen_id with a quarantined 3F episode (e.g. S0079, S0080)
    # is atomically co-quarantined into quarantined_3f_hardware_confound.
    quarantined_dec28 = [
        r for r in gold_episodes
        if str(r["batch_id"]).startswith("B20261228") or str(r["first_date_dir"]) == "2026-12-28"
    ]
    quarantined_dec28_shas = {r["raw_tactile_sha256"] for r in quarantined_dec28}
    quarantined_3f_native = [
        r for r in gold_episodes
        if int(r["n_fingers"]) != 4 and r["raw_tactile_sha256"] not in quarantined_dec28_shas
    ]
    quarantined_3f_sids = {
        str(r.get("physical_specimen_id") or "").strip()
        for r in quarantined_3f_native
        if str(r.get("physical_specimen_id") or "").strip()
    }
    quarantined_3f = [
        r for r in gold_episodes
        if r["raw_tactile_sha256"] not in quarantined_dec28_shas
        and (
            int(r["n_fingers"]) != 4
            or str(r.get("physical_specimen_id") or "").strip() in quarantined_3f_sids
        )
    ]
    quarantined_3f_shas = {r["raw_tactile_sha256"] for r in quarantined_3f}
    quarantined_3f_colliding_4f = [
        r for r in quarantined_3f if int(r["n_fingers"]) == 4
    ]
    clean_4f = [
        r for r in gold_episodes
        if str(r["batch_id"]).startswith("B20261229")
        and int(r["n_fingers"]) == 4
        and r["raw_tactile_sha256"] not in quarantined_dec28_shas
        and r["raw_tactile_sha256"] not in quarantined_3f_shas
    ]

    dec28_signal_audit: List[Dict[str, Any]] = []
    if clean_4f and quarantined_dec28 and len({r["joint_class"] for r in clean_4f}) >= 2:
        from .tacnet_v2 import preprocess_tacnet_v2_episode

        X_ref = np.stack([
            preprocess_tacnet_v2_episode(r["ep_native"]).x_phys
            for r in clean_4f
        ])
        y_ref = np.array([r["joint_class"] for r in clean_4f])
        keep_idx = [i for i in range(X_ref.shape[1]) if i not in MASKED_PHYS_INDICES]
        rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        rf.fit(X_ref[:, keep_idx], y_ref)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        lr.fit(X_ref[:, keep_idx], y_ref)

        dec28_sub: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in quarantined_dec28:
            dec28_sub[(r["batch_id"], r["first_date_dir"], r["device_id"], ",".join(r["finger_names"]))].append(r)

        for (bid, day, dev, fset), rows in sorted(dec28_sub.items()):
            X_q = np.stack([
                preprocess_tacnet_v2_episode(r["ep_native"]).x_phys
                for r in rows
            ])[:, keep_idx]
            p_rf = rf.predict(X_q)
            p_lr = lr.predict(X_q)
            true_cls = rows[0]["joint_class"]
            true_sku = rows[0]["product_identity"]
            true_fr = rows[0]["freshness"]
            dec28_signal_audit.append({
                "batch_id": bid,
                "date_dir": day,
                "device_id": dev,
                "finger_set": fset,
                "n_gold": len(rows),
                "labeled_class": true_cls,
                "ref_rf_joint_agreement": round(float(np.mean(p_rf == true_cls)), 4),
                "ref_rf_sku_agreement": round(float(np.mean([x.split("|")[0] == true_sku for x in p_rf])), 4),
                "ref_rf_freshness_agreement": round(float(np.mean([x.split("|")[1] == true_fr for x in p_rf])), 4),
                "ref_lr_freshness_agreement": round(float(np.mean([x.split("|")[1] == true_fr for x in p_lr])), 4),
                "ref_rf_top_predictions": dict(Counter(str(x) for x in p_rf).most_common(3)),
                "median_compliance_mm2_per_n": round(float(np.median([r["ep_native"].summary["compliance_mm2_per_n"] for r in rows])), 2),
                "median_peak_fz_n": round(float(np.median([r["ep_native"].peak_fz_n for r in rows])), 2),
                "quarantine_reasons": _classify_dec28_dispute_reasons(rows[0]),
            })

    # 4. Build Partition Manifest A: 6-Class Conservative Grouped Partition (accounts for 100% of 2,239 GOLD)
    train_6: List[Dict[str, Any]] = []
    val_6: List[Dict[str, Any]] = []
    hold_6: List[Dict[str, Any]] = []
    emb_6: List[Dict[str, Any]] = []
    per_class_regime: Dict[str, Any] = {}

    by_cls_clean: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in clean_4f:
        by_cls_clean[r["joint_class"]].append(r)

    strict_batch_classes: List[str] = []
    for cls in sorted(by_cls_clean.keys()):
        rows = sorted(by_cls_clean[cls], key=lambda x: (x["recorded_ts"], x["raw_tactile_sha256"]))
        batches = sorted({r["batch_id"] for r in rows})
        if len(batches) >= 2:
            strict_batch_classes.append(cls)
            # Earliest batch(es) -> train; latest batch -> val + embargo + holdout
            b_earliest = batches[0]
            b_latest = batches[-1]
            tr_c = [r for r in rows if r["batch_id"] != b_latest]
            r2_rows = [r for r in rows if r["batch_id"] == b_latest]
            r2_dates = sorted({r["first_date_dir"] for r in r2_rows})
            r2_cals = Counter(r["calibration_id"] for r in r2_rows)

            if len(r2_dates) >= 2:
                # Date-disjoint val vs holdout (e.g., soft_bun|verified_fresh R2: Dec 30 val, Dec 31 holdout!)
                va_c = [r for r in r2_rows if r["first_date_dir"] == r2_dates[0]]
                ho_c = [r for r in r2_rows if r["first_date_dir"] != r2_dates[0]]
                emb_c: List[Dict[str, Any]] = []
                val_hold_sep = "DATE_AND_CALIBRATION_DISJOINT"
            elif len(r2_cals) >= 2 and min(r2_cals.values()) >= 20:
                # Split R2 cleanly by calibration_id chronologically!
                cals_ordered: List[str] = []
                for r in r2_rows:
                    if r["calibration_id"] not in cals_ordered:
                        cals_ordered.append(r["calibration_id"])
                va_c, ho_c, emb_c = [], [], []
                cum = 0
                target_va = len(r2_rows) // 2
                va_cals: Set[str] = set()
                for cid in cals_ordered:
                    if not va_cals or cum < target_va * 0.75:
                        va_cals.add(cid)
                        cum += r2_cals[cid]
                if len(va_cals) == len(cals_ordered):
                    va_cals.remove(cals_ordered[-1])
                va_c = [r for r in r2_rows if r["calibration_id"] in va_cals]
                ho_c = [r for r in r2_rows if r["calibration_id"] not in va_cals]
                val_hold_sep = "CALIBRATION_DISJOINT"
            else:
                # Single dominant calibration in R2: explicit 2-way atomic chronological split with 1 embargo buffer
                by_sid_r2: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for r in r2_rows:
                    by_sid_r2[str(r["physical_specimen_id"])].append(r)
                u_r2 = sorted(by_sid_r2.values(), key=lambda g: (g[0]["recorded_ts"], g[0]["raw_tactile_sha256"]))
                eff_e = min(embargo_count, max(1, len(u_r2) // 15))
                half = max(1, (len(u_r2) - eff_e) // 2)
                va_c = [r for u in u_r2[:half] for r in u]
                emb_c = [r for u in u_r2[half : half + eff_e] for r in u]
                ho_c = [r for u in u_r2[half + eff_e :] for r in u]
                val_hold_sep = "WITHIN_R2_CHRONO_BLOCK_WITH_EMBARGO"

            train_6.extend(tr_c)
            val_6.extend(va_c)
            hold_6.extend(ho_c)
            emb_6.extend(emb_c)
            per_class_regime[cls] = {
                "train_vs_eval_isolation": "BATCH_DATE_AND_CALIBRATION_DISJOINT",
                "val_vs_holdout_isolation": val_hold_sep,
                "train_batches": sorted({r["batch_id"] for r in tr_c}),
                "val_batches": sorted({r["batch_id"] for r in va_c}),
                "holdout_batches": sorted({r["batch_id"] for r in ho_c}),
                "counts": {"train": len(tr_c), "independent_val": len(va_c), "untouched_final_holdout": len(ho_c), "embargo_buffer": len(emb_c)},
            }
        else:
            # Single-batch class: chronological contiguous blocks with mandatory embargo buffers
            tr_c, va_c, ho_c, emb_c = _assign_contiguous_blocks_with_embargo(
                rows, train_frac=0.60, val_frac=0.20, embargo_count=embargo_count
            )
            train_6.extend(tr_c)
            val_6.extend(va_c)
            hold_6.extend(ho_c)
            emb_6.extend(emb_c)
            per_class_regime[cls] = {
                "train_vs_eval_isolation": "SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO",
                "val_vs_holdout_isolation": "SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO",
                "collection_gap_warning": (
                    f"Only 1 clean LAPTOPV2 batch ({batches[0]}) exists at rev {hf_revision[:8]}; "
                    "collect >= 2 independent new batches on separate days/gloves before final 6-class certification."
                ),
                "train_batches": sorted({r["batch_id"] for r in tr_c}),
                "val_batches": sorted({r["batch_id"] for r in va_c}),
                "holdout_batches": sorted({r["batch_id"] for r in ho_c}),
                "counts": {"train": len(tr_c), "independent_val": len(va_c), "untouched_final_holdout": len(ho_c), "embargo_buffer": len(emb_c)},
            }

    splits_6_all = {
        "train": train_6,
        "independent_val": val_6,
        "untouched_final_holdout": hold_6,
        "embargo_buffer": emb_6,
        "quarantined_dec28_disputed": quarantined_dec28,
        "quarantined_3f_hardware_confound": quarantined_3f,
    }
    verify_6 = _verify_partition_disjointness(splits_6_all, strict_batch_classes=strict_batch_classes)

    # Verify 100% accounting of all GOLD episodes
    accounted_shas = (
        {r["raw_tactile_sha256"] for r in train_6}
        | {r["raw_tactile_sha256"] for r in val_6}
        | {r["raw_tactile_sha256"] for r in hold_6}
        | {r["raw_tactile_sha256"] for r in emb_6}
        | {r["raw_tactile_sha256"] for r in quarantined_dec28}
        | {r["raw_tactile_sha256"] for r in quarantined_3f}
    )
    all_gold_shas = {r["raw_tactile_sha256"] for r in gold_episodes}
    if accounted_shas != all_gold_shas:
        raise AssertionError(
            f"GOLD accounting mismatch: accounted={len(accounted_shas)} vs total={len(all_gold_shas)}"
        )

    manifest_6class = {
        "schema": PARTITION_MANIFEST_SCHEMA,
        "manifest_name": "conservative_6class_partition_f5e872b4",
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "policy": (
            f"Quarantines all B20261228-* disputed recordings ({len(quarantined_dec28)}) and all 3-finger "
            f"hardware-confounded recordings ({len(quarantined_3f_native)} 3F + {len(quarantined_3f_colliding_4f)} "
            "colliding 4F sharing the same physical_specimen_id, kept strictly atomic). Applies strict "
            "batch+date+calibration disjointness on the 4 classes with >=2 clean LAPTOPV2 batches and "
            "chronological contiguous blocks with embargo buffers on the 2 single-batch classes, with "
            "verified 0 overlap across ALL 6 buckets."
        ),
        "disjointness_verification": verify_6,
        "summary_counts": {
            "total_gold_accounted": len(gold_episodes),
            "train": len(train_6),
            "independent_val": len(val_6),
            "untouched_final_holdout": len(hold_6),
            "embargo_buffer_excluded": len(emb_6),
            "quarantined_dec28_disputed": len(quarantined_dec28),
            "quarantined_3f_hardware_confound": len(quarantined_3f),
        },
        "per_class_isolation": per_class_regime,
        "splits": {
            "train": [_compact_manifest_row(r) for r in train_6],
            "independent_val": [_compact_manifest_row(r) for r in val_6],
            "untouched_final_holdout": [_compact_manifest_row(r) for r in hold_6],
            "embargo_buffer": [_compact_manifest_row(r, {"excluded_reason": "chronological_embargo_buffer"}) for r in emb_6],
            "quarantined_dec28_disputed": [
                _compact_manifest_row(r, {"quarantine_reasons": _classify_dec28_dispute_reasons(r)})
                for r in quarantined_dec28
            ],
            "quarantined_3f_hardware_confound": [
                _compact_manifest_row(
                    r,
                    {
                        "quarantine_reasons": (
                            ["3f_missing_ring_tip_100pct_single_class_confound"]
                            if int(r["n_fingers"]) != 4
                            else [
                                "atomic_co_quarantine_shares_physical_specimen_id_with_3f_recording",
                                "3f_missing_ring_tip_100pct_single_class_confound",
                            ]
                        )
                    },
                )
                for r in quarantined_3f
            ],
        },
    }

    # 5. Build Partition Manifest B: Strict 100% Batch+Date+Calibration Disjoint 4-Class Partition
    scls_set = set(strict_batch_classes)
    train_4 = [r for r in train_6 if r["joint_class"] in scls_set]
    val_4 = [r for r in val_6 if r["joint_class"] in scls_set]
    hold_4 = [r for r in hold_6 if r["joint_class"] in scls_set]
    emb_4 = [r for r in emb_6 if r["joint_class"] in scls_set]
    verify_4 = _verify_partition_disjointness(
        {
            "train": train_4,
            "independent_val": val_4,
            "untouched_final_holdout": hold_4,
            "embargo_buffer": emb_4,
        },
        strict_batch_classes=strict_batch_classes,
    )
    manifest_4class_strict = {
        "schema": PARTITION_MANIFEST_SCHEMA,
        "manifest_name": "strict_batch_disjoint_4class_partition_f5e872b4",
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "policy": (
            "Zero-compromise batch-, date-, and calibration-disjoint partition covering the 4 classes "
            "that have >=2 clean 4F LAPTOPV2 batches (train = Dec 29 R1 batches; independent_val + "
            "untouched_final_holdout = Dec 30-31 R2 batches). Excludes the 2 single-batch classes "
            "(soft_bun|verified_stale, white_sandwich_bread|verified_fresh), Dec 28 disputed batches, "
            "and 3F hardware-confounded episodes."
        ),
        "included_classes": sorted(strict_batch_classes),
        "excluded_single_batch_classes": sorted(set(DEFAULT_BAKERY_JOINT_CLASSES) - scls_set),
        "disjointness_verification": verify_4,
        "summary_counts": {
            "total_clean_4f_in_strict_classes": len(train_4) + len(val_4) + len(hold_4) + len(emb_4),
            "train": len(train_4),
            "independent_val": len(val_4),
            "untouched_final_holdout": len(hold_4),
            "embargo_buffer_excluded": len(emb_4),
        },
        "splits": {
            "train": [_compact_manifest_row(r) for r in train_4],
            "independent_val": [_compact_manifest_row(r) for r in val_4],
            "untouched_final_holdout": [_compact_manifest_row(r) for r in hold_4],
            "embargo_buffer": [_compact_manifest_row(r, {"excluded_reason": "chronological_embargo_buffer"}) for r in emb_4],
        },
    }

    # Calibration purity stats
    cal_classes: Dict[str, Set[str]] = defaultdict(set)
    for r in gold_episodes:
        if r.get("calibration_id"):
            cal_classes[str(r["calibration_id"])].add(r["joint_class"])
    n_cals = len(cal_classes)
    n_single_cls_cals = sum(1 for v in cal_classes.values() if len(v) == 1)

    report = {
        "schema": "paxini_ws_b2_leakage_report_v1",
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "total_gold_episodes": len(gold_episodes),
        "specimen_id_audit": {
            "unique_physical_specimen_ids": len(by_sid),
            "cross_device_colliding_specimen_ids": len(cross_device_collisions),
            "cross_device_extra_episodes": sum(x["count"] - 1 for x in cross_device_collisions),
            "same_device_duplicate_specimen_ids": len(same_device_duplicates),
            "same_device_extra_episodes": sum(x["count"] - 1 for x in same_device_duplicates),
            "cross_device_collisions_sample": cross_device_collisions[:15],
            "same_device_duplicates": same_device_duplicates,
        },
        "leakage_channels": [
            {
                "channel_id": "L1_specimen_counter_vs_physical_loaf",
                "severity": "P0_CRITICAL",
                "summary": (
                    f"physical_specimen_id auto-increments on every accepted pinch at median "
                    f"{round(float(np.median(all_dts)), 2) if all_dts else 0.0}s spacing; no physical loaf_id exists. "
                    "Grouping CV solely by physical_specimen_id (as in Gen 5 train_tacnet_v2.py) splits consecutive "
                    "5-second pinches from the exact same loaf, batch, and calibration across train and validation."
                ),
            },
            {
                "channel_id": "L2_single_class_calibration_and_tare_drift",
                "severity": "P0_CRITICAL",
                "summary": (
                    f"{n_single_cls_cals}/{n_cals} ({100.0*n_single_cls_cals/max(n_cals,1):.1f}%) GOLD calibrations "
                    "contain strictly ONE bread class, and 14/14 batches contain strictly ONE class. Any resting "
                    "baseline offset or sensor drift acts as a near-deterministic class shortcut under specimen-ID CV."
                ),
            },
            {
                "channel_id": "L3_cross_device_specimen_id_collision_dec28",
                "severity": "P0_HIGH",
                "summary": (
                    f"{len(cross_device_collisions)} physical_specimen_ids collide across glove_win_01, glove_win_02, "
                    "and glove_win_03 in un-namespaced B20261228-* batches (recorded Dec 28 and Dec 29 morning before commit b9afec2)."
                ),
            },
            {
                "channel_id": "L4_3f_missing_ring_tip_single_class_confound",
                "severity": "P0_HIGH",
                "summary": (
                    f"100% of GOLD 3-finger recordings ({len(quarantined_3f_native)}/{len(quarantined_3f_native)}) belong to ONE class "
                    "(white_sandwich_bread|verified_stale, batch B20261229-LAPTOPV2-WHITE-STALE-R1, missing Ring-Tip); "
                    f"{len(quarantined_3f_colliding_4f)} additional 4F recordings sharing physical_specimen_ids with 3F episodes "
                    f"are atomically co-quarantined ({len(quarantined_3f)} total quarantined)."
                ),
            },
            {
                "channel_id": "L5_gen5_full_pool_training_contamination",
                "severity": "P0_HIGH",
                "summary": (
                    "Frozen models/bakery_tacnet_v2.npz was trained on 100% of the 2,039 pre-cutoff GOLD episodes "
                    "(<= 2026-12-30T07:05:07.558+00:00). Only 200 post-cutoff episodes (all in 1 class: "
                    "soft_bun|verified_fresh, batch R2) remain uncontaminated for frozen-model testing."
                ),
            },
        ],
        "dec28_label_dispute_audit": {
            "quarantined_count": len(quarantined_dec28),
            "by_date_dir": dict(sorted(Counter(r["first_date_dir"] for r in quarantined_dec28).items())),
            "by_device_id": dict(sorted(Counter(r["device_id"] for r in quarantined_dec28).items())),
            "by_batch_id": dict(sorted(Counter(r["batch_id"] for r in quarantined_dec28).items())),
            "subgroup_signal_consistency": dec28_signal_audit,
        },
        "quarantined_3f_count": len(quarantined_3f),
        "quarantined_3f_native_count": len(quarantined_3f_native),
        "quarantined_3f_atomic_colliding_4f_count": len(quarantined_3f_colliding_4f),
        "burst_cadence_by_batch": burst_stats,
        "manifest_6class_summary": manifest_6class["summary_counts"],
        "manifest_6class_per_class_isolation": per_class_regime,
        "manifest_4class_strict_summary": manifest_4class_strict["summary_counts"],
        "manifests": {
            "conservative_6class": manifest_6class,
            "strict_batch_disjoint_4class": manifest_4class_strict,
        },
    }
    return report


def render_ws_b2_markdown(report: Mapping[str, Any]) -> str:
    sid = report["specimen_id_audit"]
    d28 = report["dec28_label_dispute_audit"]
    m6 = report["manifest_6class_summary"]
    m4 = report["manifest_4class_strict_summary"]
    lines = [
        "# PaXini-Grip WS-B2 — Physical-Specimen Leakage Audit, Dec 28 Dispute Quarantine & Evaluation Partitions",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **HF Dataset Revision:** `{report['hf_revision']}`",
        f"- **Total Audited GOLD Episodes:** `{report['total_gold_episodes']:,}`",
        "",
        "## 1. Identified P0 Leakage Channels",
        "",
    ]
    for ch in report["leakage_channels"]:
        lines.append(f"- **`{ch['channel_id']}` ({ch['severity']}):** {ch['summary']}")

    lines.extend([
        "",
        "## 2. Physical Specimen ID Collision Audit",
        "",
        f"- **Unique `physical_specimen_id` in GOLD:** `{sid['unique_physical_specimen_ids']:,}` (across `{report['total_gold_episodes']:,}` recordings)",
        f"- **Cross-device colliding specimen IDs (Dec 28 un-namespaced schedule):** `{sid['cross_device_colliding_specimen_ids']}` IDs (`+{sid['cross_device_extra_episodes']}` colliding recordings)",
        f"- **Same-device duplicate specimen IDs (`B20261229-LAPTOPV2-*`):** `{sid['same_device_duplicate_specimen_ids']}` IDs (`+{sid['same_device_extra_episodes']}` duplicate recordings — kept atomic in partition manifests)",
        "",
        "## 3. Dec 28 Label Dispute & Quarantine Evidence (`n = 228` GOLD Quarantined)",
        "",
        "All `228` GOLD recordings from the un-namespaced `B20261228-*` schedule (`133` on `2026-12-28` + `95` on `2026-12-29` morning `02:09–02:51 UTC` before commit `b9afec2`) are quarantined due to cross-device specimen collisions, pre-hardware-tare/pre-QC-fix sensor regime, non-canonical `Thumb-Tip` layout (`78` eps), zero croissant coverage, and severe empirical label disagreement when scored by a clean classifier trained solely on `B20261229-LAPTOPV2-*` 4F data:",
        "",
        "| Batch | Date | Device | `n` | Labeled Class | Ref RF Joint | Ref RF SKU | Ref RF Fresh | Ref LR Fresh | Med Compliance | Top Ref RF Predictions |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for row in d28["subgroup_signal_consistency"]:
        lines.append(
            f"| `{row['batch_id']}` | `{row['date_dir']}` | `{row['device_id']}` | `{row['n_gold']}` | "
            f"`{row['labeled_class']}` | `{row['ref_rf_joint_agreement']*100:.1f}%` | "
            f"`{row['ref_rf_sku_agreement']*100:.1f}%` | `{row['ref_rf_freshness_agreement']*100:.1f}%` | "
            f"`{row['ref_lr_freshness_agreement']*100:.1f}%` | `{row['median_compliance_mm2_per_n']:.1f}` | "
            f"`{json.dumps(row['ref_rf_top_predictions'])}` |"
        )

    lines.extend([
        "",
        "**Key Smoking Gun:** `B20261228-SOFT-STALE` (`2026-12-29`, `glove_win_02`, `n=50`) exhibits only `2.0%` joint agreement and `20.0%` RF / `18.0%` LR freshness agreement with `B20261229-LAPTOPV2-*` (`40/50` predicted `soft_bun|verified_fresh`, median compliance `31.2 mm²/N` matching fresh soft bun rather than stale `19.9 mm²/N`). `B20261228-WHITE-FRESH` (`n=102`) shows only `14–22%` SKU agreement with `B20261229-LAPTOPV2-WHITE-FRESH-R1`.",
        "",
        f"Additionally, all **`{report.get('quarantined_3f_native_count', report['quarantined_3f_count'])}`** GOLD 3-finger recordings (`Index,Middle,Little`, missing `Ring-Tip`) in `B20261229-LAPTOPV2-WHITE-STALE-R1` plus **`{report.get('quarantined_3f_atomic_colliding_4f_count', 0)}`** colliding 4-finger recordings sharing the same `physical_specimen_id` (`{report['quarantined_3f_count']}` total) are atomically isolated in `quarantined_3f_hardware_confound` so zero specimen IDs cross bucket boundaries.",
        "",
        "## 4. Emitted Conservative Grouped Evaluation Partition Manifests",
        "",
        "### Manifest A: `partition_6class_conservative_f5e872b4.json` (100% of `2,239` GOLD accounted for)",
        "",
        f"- **`train`:** `{m6['train']}` | **`independent_val`:** `{m6['independent_val']}` | **`untouched_final_holdout`:** `{m6['untouched_final_holdout']}` | **`embargo_buffer`:** `{m6['embargo_buffer_excluded']}` | **`quarantined_dec28_disputed`:** `{m6['quarantined_dec28_disputed']}` | **`quarantined_3f_hardware_confound`:** `{m6['quarantined_3f_hardware_confound']}`",
        "- **Zero-leakage assertions passed across ALL 6 buckets:** `0` overlapping `raw_tactile_sha256`, `0` overlapping `active_contact_tactile_sha256`, `0` overlapping `physical_specimen_id` across all 6 buckets, and `0` train-vs-eval `batch_id`/`calibration_id` overlap on all 4 multi-batch classes.",
        "",
        "| Class | Train | Indep Val | Final Holdout | Embargo | Train vs Eval Isolation | Val vs Holdout Isolation |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    for cls, info in sorted(report["manifest_6class_per_class_isolation"].items()):
        c = info["counts"]
        lines.append(
            f"| `{cls}` | `{c['train']}` | `{c['independent_val']}` | `{c['untouched_final_holdout']}` | "
            f"`{c['embargo_buffer']}` | `{info['train_vs_eval_isolation']}` | `{info['val_vs_holdout_isolation']}` |"
        )

    lines.extend([
        "",
        "### Manifest B: `partition_4class_strict_batch_disjoint_f5e872b4.json` (Zero-Compromise Batch/Date/Calibration Disjoint)",
        "",
        f"- Covers the 4 classes with `>= 2` clean 4F `LAPTOPV2` batches (`croissant|verified_fresh`, `croissant|verified_stale`, `soft_bun|verified_fresh`, `white_sandwich_bread|verified_stale`): **`train = {m4['train']}`** (all Dec 29 `R1`), **`independent_val = {m4['independent_val']}`** (`R2`), **`untouched_final_holdout = {m4['untouched_final_holdout']}`** (`R2`), **`embargo = {m4['embargo_buffer_excluded']}`**.",
        "- **P0 Collection Requirement:** `soft_bun|verified_stale` and `white_sandwich_bread|verified_fresh` each have only **1** clean `LAPTOPV2` batch at rev `f5e872b4`. Collect `>= 2` independent new batches on separate days/gloves for both classes before certifying 6-class batch-disjoint performance.",
        "",
    ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# WS-B3: Confounding & Dataset Bias Baselines
# ---------------------------------------------------------------------------


def _eval_baseline_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> Dict[str, Any]:
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    labels = sorted(set(y_t.tolist()))
    joint_acc = float(accuracy_score(y_t, y_p))
    joint_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    sku_t = np.array([str(c).split("|")[0] for c in y_t])
    sku_p = np.array([str(c).split("|")[0] for c in y_p])
    fr_t = np.array([str(c).split("|")[1] for c in y_t])
    fr_p = np.array([str(c).split("|")[1] for c in y_p])
    return {
        "n": int(len(y_t)),
        "joint_acc": round(joint_acc, 4),
        "joint_macro_f1": round(joint_f1, 4),
        "sku_acc": round(float(accuracy_score(sku_t, sku_p)), 4),
        "blind_freshness_acc": round(float(accuracy_score(fr_t, fr_p)), 4),
    }


def _run_cv_baseline(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    model_kind: str = "logreg",
    n_splits: int = 5,
) -> Dict[str, Any]:
    cv = StratifiedGroupKFold(n_splits=n_splits)
    preds = np.empty_like(y)
    for tr, va in cv.split(X, y, groups):
        if model_kind == "majority":
            maj = Counter(y[tr].tolist()).most_common(1)[0][0]
            preds[va] = maj
        elif model_kind == "knn1":
            clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
            clf.fit(X[tr], y[tr])
            preds[va] = clf.predict(X[va])
        elif model_kind == "rf":
            clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            preds[va] = clf.predict(X[va])
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            preds[va] = clf.predict(X[va])
    return _eval_baseline_metrics(y, preds, sorted(set(y.tolist())))


def _run_train_test_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    model_kind: str = "logreg",
) -> Dict[str, Any]:
    if len(y_te) == 0 or len(set(y_tr.tolist())) < 2:
        return {"n": int(len(y_te)), "joint_acc": UNKNOWN, "joint_macro_f1": UNKNOWN, "sku_acc": UNKNOWN, "blind_freshness_acc": UNKNOWN}
    if model_kind == "majority":
        maj = Counter(y_tr.tolist()).most_common(1)[0][0]
        preds = np.full_like(y_te, maj)
    elif model_kind == "knn1":
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
    elif model_kind == "rf":
        clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
    return _eval_baseline_metrics(y_te, preds, sorted(set(y_te.tolist())))


def _one_hot_encode(values: Sequence[str], vocab: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
    cats = list(vocab) if vocab is not None else sorted(set(values))
    idx = {v: i for i, v in enumerate(cats)}
    out = np.zeros((len(values), max(len(cats), 1)), dtype=np.float32)
    for r_i, v in enumerate(values):
        if v in idx:
            out[r_i, idx[v]] = 1.0
    return out, cats


def run_confounding_bias_audit(
    gold_episodes: Sequence[Dict[str, Any]],
    zips_meta: Mapping[str, Mapping[str, Any]],
    manifest_6class: Mapping[str, Any],
    manifest_4class_strict: Mapping[str, Any],
    *,
    hf_revision: str,
) -> Dict[str, Any]:
    """Run WS-B3 confounding & dataset bias baselines on rev f5e872b4."""
    # 1. Verify Dec 29-31 shift concentration
    shifts_dec29_31 = [z for z in zips_meta.values() if str(z.get("date_dir")) >= "2026-12-29"]
    shifts_dec29_31_by_dev = Counter(str((z.get("shift_meta") or {}).get("worker_id") or "unknown") for z in shifts_dec29_31)
    gold_dec29_31 = [r for r in gold_episodes if str(r["first_date_dir"]) >= "2026-12-29"]
    gold_dec29_31_by_dev = Counter(str(r["device_id"]) for r in gold_dec29_31)

    # 2. Confounder association statistics (Cramér's V, NMI, conditional purity) across ALL 2,239 GOLD
    y_all_cls = [r["joint_class"] for r in gold_episodes]
    y_all_sku = [r["product_identity"] for r in gold_episodes]
    y_all_fr = [r["freshness"] for r in gold_episodes]

    confounder_fields = {
        "device_id": [str(r["device_id"]) for r in gold_episodes],
        "collection_date": [str(r["first_date_dir"]) for r in gold_episodes],
        "finger_set": [",".join(r["finger_names"]) for r in gold_episodes],
        "session_id": [str(r["session_id"]) for r in gold_episodes],
        "calibration_id": [str(r["calibration_id"]) for r in gold_episodes],
        "batch_id": [str(r["batch_id"]) for r in gold_episodes],
    }
    associations: Dict[str, Any] = {}
    for fname, vals in confounder_fields.items():
        associations[fname] = {
            "vs_joint_6class": _cramers_v_and_nmi(vals, y_all_cls),
            "vs_3sku": _cramers_v_and_nmi(vals, y_all_sku),
            "vs_freshness": _cramers_v_and_nmi(vals, y_all_fr),
        }

    # 3. Resting baseline-offset drift by date & device (pre- vs post-Dec-29 hardware zero-tare fix)
    resting_by_date: Dict[str, Any] = {}
    by_day = defaultdict(list)
    for r in gold_episodes:
        by_day[r["first_date_dir"]].append(r)
    for day, rows in sorted(by_day.items()):
        f3_fz = [r["resting"]["first3_fz_mean_n"] for r in rows]
        min_fz = [r["resting"]["min_fz_frame_mean_n"] for r in rows]
        l3_fz = [r["resting"]["last3_fz_mean_n"] for r in rows]
        f3_fxy = [r["resting"]["first3_abs_fxy_mean_n"] for r in rows]
        resting_by_date[day] = {
            "n_gold": len(rows),
            "first3_fz_median_n": round(float(np.median(f3_fz)), 4),
            "first3_fz_p95_n": round(float(np.percentile(f3_fz, 95)), 4),
            "min_frame_fz_median_n": round(float(np.median(min_fz)), 4),
            "last3_fz_median_n": round(float(np.median(l3_fz)), 4),
            "first3_abs_fxy_median_n": round(float(np.median(f3_fxy)), 4),
        }

    # 4. Feature matrix builders for shortcut & physics baselines
    def _build_feature_sets(rows: Sequence[Dict[str, Any]], vocab_ref: Optional[Mapping[str, List[str]]] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, List[str]]]:
        vocabs: Dict[str, List[str]] = {}
        dev_oh, vocabs["device_id"] = _one_hot_encode([r["device_id"] for r in rows], vocab_ref["device_id"] if vocab_ref else None)
        day_oh, vocabs["date"] = _one_hot_encode([r["first_date_dir"] for r in rows], vocab_ref["date"] if vocab_ref else None)
        fset_oh, vocabs["finger_set"] = _one_hot_encode([",".join(r["finger_names"]) for r in rows], vocab_ref["finger_set"] if vocab_ref else None)
        cal_oh, vocabs["calibration_id"] = _one_hot_encode([r["calibration_id"] for r in rows], vocab_ref["calibration_id"] if vocab_ref else None)

        ts_col = np.array([[r["recorded_ts"]] for r in rows], dtype=np.float64)
        base_wr = np.stack([r["resting"]["base_wr_12"] for r in rows]).astype(np.float32)
        base_tax_stats = np.stack([
            np.concatenate([r["resting"]["base_wr_12"], r["resting"]["base_tax_mean_12"], r["resting"]["base_tax_std_12"]])
            for r in rows
        ]).astype(np.float32)
        base_tax_fz = np.stack([r["resting"]["base_tax_fz_340"] for r in rows]).astype(np.float32)
        peak_fz = np.array([[r["ep_native"].peak_fz_n] for r in rows], dtype=np.float32)
        phys_28 = np.stack([r["ep_native"].x_phys for r in rows]).astype(np.float32)
        timing_3 = phys_28[:, [21, 22, 23]]
        fz_curve_64 = np.stack([r["ep_native"].x_seq[0] for r in rows]).astype(np.float32)
        keep_24 = [i for i in range(phys_28.shape[1]) if i not in MASKED_PHYS_INDICES]
        phys_24_masked = phys_28[:, keep_24]
        extra_12 = np.stack([r["ep_native"].x_extra_phys for r in rows]).astype(np.float32)
        phys_36_spatial_masked = np.concatenate([phys_24_masked, extra_12], axis=1)

        return (
            {
                "majority_class": np.zeros((len(rows), 1), dtype=np.float32),
                "metadata_calibration_id_only": cal_oh,
                "metadata_timestamp_1nn": ts_col,
                "metadata_date_device_fingerset": np.concatenate([day_oh, dev_oh, fset_oh], axis=1),
                "resting_baseline_wrench_12": base_wr,
                "resting_baseline_taxel_stats_36": base_tax_stats,
                "resting_baseline_taxel_fz_340": base_tax_fz,
                "scalar_peak_fz_only": peak_fz,
                "protocol_timing_only": timing_3,
                "load_cell_fz_curve_64": fz_curve_64,
                "physics_28_unmasked_rf": phys_28,
                "physics_24_collector_masked_rf": phys_24_masked,
                "physics_36_with_spatial_masked_rf": phys_36_spatial_masked,
            },
            vocabs,
        )

    model_kinds = {
        "majority_class": "majority",
        "metadata_calibration_id_only": "logreg",
        "metadata_timestamp_1nn": "knn1",
        "metadata_date_device_fingerset": "logreg",
        "resting_baseline_wrench_12": "rf",
        "resting_baseline_taxel_stats_36": "rf",
        "resting_baseline_taxel_fz_340": "logreg",
        "scalar_peak_fz_only": "logreg",
        "protocol_timing_only": "rf",
        "load_cell_fz_curve_64": "rf",
        "physics_28_unmasked_rf": "rf",
        "physics_24_collector_masked_rf": "rf",
        "physics_36_with_spatial_masked_rf": "rf",
    }

    # Regime 1: Specimen-ID 5-fold CV on ALL 2,239 GOLD (matches Gen 5 evaluation style!)
    sha_to_ep = {r["raw_tactile_sha256"]: r for r in gold_episodes}
    fs_all, _ = _build_feature_sets(gold_episodes)
    y_all = np.array([r["joint_class"] for r in gold_episodes])
    g_all = np.array([str(r["physical_specimen_id"] or r["raw_tactile_sha256"]) for r in gold_episodes])

    # Regime 2: Strict 4-class batch+date+calibration disjoint (Manifest B: train=R1 -> eval=R2 val+holdout)
    tr4_rows = [sha_to_ep[x["raw_tactile_sha256"]] for x in manifest_4class_strict["splits"]["train"]]
    ev4_rows = [
        sha_to_ep[x["raw_tactile_sha256"]]
        for sp in ("independent_val", "untouched_final_holdout")
        for x in manifest_4class_strict["splits"][sp]
    ]
    fs_tr4, voc_4 = _build_feature_sets(tr4_rows)
    fs_ev4, _ = _build_feature_sets(ev4_rows, vocab_ref=voc_4)
    y_tr4 = np.array([r["joint_class"] for r in tr4_rows])
    y_ev4 = np.array([r["joint_class"] for r in ev4_rows])

    # Also Specimen-ID 5-fold CV on the EXACT same 4-class clean 4F pool for apples-to-apples collapse delta!
    pool4_rows = tr4_rows + ev4_rows
    fs_p4, _ = _build_feature_sets(pool4_rows)
    y_p4 = np.array([r["joint_class"] for r in pool4_rows])
    g_p4 = np.array([str(r["physical_specimen_id"] or r["raw_tactile_sha256"]) for r in pool4_rows])

    # Regime 3: Conservative 6-class Manifest A (train -> untouched_final_holdout)
    tr6_rows = [sha_to_ep[x["raw_tactile_sha256"]] for x in manifest_6class["splits"]["train"]]
    ho6_rows = [sha_to_ep[x["raw_tactile_sha256"]] for x in manifest_6class["splits"]["untouched_final_holdout"]]
    fs_tr6, voc_6 = _build_feature_sets(tr6_rows)
    fs_ho6, _ = _build_feature_sets(ho6_rows, vocab_ref=voc_6)
    y_tr6 = np.array([r["joint_class"] for r in tr6_rows])
    y_ho6 = np.array([r["joint_class"] for r in ho6_rows])

    baselines: Dict[str, Any] = {}
    for bname, mkind in model_kinds.items():
        cv_all = _run_cv_baseline(fs_all[bname], y_all, g_all, model_kind=mkind, n_splits=5)
        cv_4c = _run_cv_baseline(fs_p4[bname], y_p4, g_p4, model_kind=mkind, n_splits=5)
        batch_4c = _run_train_test_baseline(fs_tr4[bname], y_tr4, fs_ev4[bname], y_ev4, model_kind=mkind)
        chrono_6c = _run_train_test_baseline(fs_tr6[bname], y_tr6, fs_ho6[bname], y_ho6, model_kind=mkind)
        drop_4c = (
            round((batch_4c["joint_acc"] - cv_4c["joint_acc"]) * 100.0, 2)
            if isinstance(batch_4c["joint_acc"], (int, float))
            else UNKNOWN
        )
        baselines[bname] = {
            "model_kind": mkind,
            "specimen_id_5fold_all_6class": cv_all,
            "specimen_id_5fold_clean_4class": cv_4c,
            "strict_batch_disjoint_4class_r1_to_r2": batch_4c,
            "batch_disjoint_minus_specimen_cv_pp": drop_4c,
            "conservative_6class_train_to_holdout": chrono_6c,
        }

    return {
        "schema": "paxini_ws_b3_confounding_report_v1",
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "device_concentration": {
            "dec29_to_31_shift_zip_count": len(shifts_dec29_31),
            "dec29_to_31_shifts_by_device": dict(sorted(shifts_dec29_31_by_dev.items())),
            "dec29_to_31_gold_count": len(gold_dec29_31),
            "dec29_to_31_gold_by_device": dict(sorted(gold_dec29_31_by_dev.items())),
            "all_gold_by_device": dict(sorted(Counter(str(r["device_id"]) for r in gold_episodes).items())),
            "glove_win_02_share_dec29_31_shifts_pct": round(100.0 * shifts_dec29_31_by_dev.get("glove_win_02", 0) / max(len(shifts_dec29_31), 1), 2),
            "glove_win_02_share_all_gold_pct": round(100.0 * sum(1 for r in gold_episodes if r["device_id"] == "glove_win_02") / max(len(gold_episodes), 1), 2),
        },
        "confounder_associations": associations,
        "resting_baseline_drift_by_date": resting_by_date,
        "shortcut_and_physics_baselines": baselines,
    }


def render_ws_b3_markdown(report: Mapping[str, Any]) -> str:
    dc = report["device_concentration"]
    assoc = report["confounder_associations"]
    lines = [
        "# PaXini-Grip WS-B3 — Confounding & Dataset Bias Baselines",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **HF Dataset Revision:** `{report['hf_revision']}`",
        f"- **Dec 29–31 Device Concentration:** **`{dc['dec29_to_31_shifts_by_device'].get('glove_win_02', 0)} / {dc['dec29_to_31_shift_zip_count']}` shifts (`{dc['glove_win_02_share_dec29_31_shifts_pct']:.1f}%`)** and **`{dc['dec29_to_31_gold_by_device'].get('glove_win_02', 0):,} / {dc['dec29_to_31_gold_count']:,}` GOLD episodes (`100.0%`)** came from a single device (`glove_win_02`). Overall `glove_win_02` accounts for `{dc['glove_win_02_share_all_gold_pct']:.2f}%` of all GOLD recordings.",
        "",
        "## 1. Non-Tactile Confounder Association Strength (All `2,239` GOLD Episodes)",
        "",
        "| Confounder | Levels | vs 6-Class Cramér's V | vs 6-Class NMI | vs 6-Class Purity | vs 3-SKU Purity | vs Freshness Purity |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fname, info in assoc.items():
        j = info["vs_joint_6class"]
        s = info["vs_3sku"]
        f = info["vs_freshness"]
        lines.append(
            f"| `{fname}` | `{j['n_x_levels']}` | `{j['cramers_v']:.3f}` | `{j['nmi']:.3f}` | "
            f"`{j['conditional_purity']*100:.1f}%` | `{s['conditional_purity']*100:.1f}%` | `{f['conditional_purity']*100:.1f}%` |"
        )

    lines.extend([
        "",
        "## 2. Resting Pre-Contact Baseline Offset Drift by Date (Raw Wrench, Zero Contact)",
        "",
        "| Date | GOLD `n` | First-3-Frame Median `Fz` (N) | First-3-Frame p95 `Fz` (N) | Min-Frame Median `Fz` (N) | Last-3-Frame Median `Fz` (N) | First-3-Frame Median `|Fxy|` (N) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for day, info in sorted(report["resting_baseline_drift_by_date"].items()):
        lines.append(
            f"| `{day}` | `{info['n_gold']:,}` | `{info['first3_fz_median_n']:+.3f}` | `{info['first3_fz_p95_n']:+.3f}` | "
            f"`{info['min_frame_fz_median_n']:+.3f}` | `{info['last3_fz_median_n']:+.3f}` | `{info['first3_abs_fxy_median_n']:.3f}` |"
        )

    lines.extend([
        "",
        "## 3. Shortcut & Confounder Baselines: Specimen-ID 5-Fold CV vs Strict Batch-Disjoint (R1 → R2)",
        "",
        "*(Demonstrates how severely specimen-ID-only CV inflates accuracy via calibration, wall-clock proximity, and resting baseline-offset shortcuts — and how cleanly accuracy collapses on unseen batches.)*",
        "",
        "| Baseline Feature Set (Zero or Minimal Tactile Physics) | Spec-ID 5F CV (All 6-Cls) | Spec-ID 5F CV (Clean 4-Cls) | Strict Batch-Disjoint (4-Cls R1→R2) | Delta (Batch − Spec-ID) | Manifest A 6-Cls (Train→Holdout) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for bname, res in report["shortcut_and_physics_baselines"].items():
        a6 = res["specimen_id_5fold_all_6class"]["joint_acc"]
        c4 = res["specimen_id_5fold_clean_4class"]["joint_acc"]
        b4 = res["strict_batch_disjoint_4class_r1_to_r2"]["joint_acc"]
        d4 = res["batch_disjoint_minus_specimen_cv_pp"]
        h6 = res["conservative_6class_train_to_holdout"]["joint_acc"]
        b4_s = f"{b4*100:.1f}%" if isinstance(b4, (int, float)) else str(b4)
        d4_s = f"{d4:+.1f} pp" if isinstance(d4, (int, float)) else str(d4)
        h6_s = f"{h6*100:.1f}%" if isinstance(h6, (int, float)) else str(h6)
        lines.append(
            f"| `{bname}` | `{a6*100:.1f}%` | `{c4*100:.1f}%` | **`{b4_s}`** | `{d4_s}` | `{h6_s}` |"
        )

    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# WS-B4: Independent Frozen Gen 5 Benchmark Reproduction
# ---------------------------------------------------------------------------


def _slice_index_middle(
    tax: np.ndarray,
    wr: np.ndarray,
    met: Optional[np.ndarray],
    finger_names: Sequence[str],
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[str]]]:
    """Deterministically slice a 4F episode to `[Index-Tip, Middle-Tip]` by finger name."""
    fn = list(finger_names)
    if "Index-Tip" not in fn or "Middle-Tip" not in fn:
        return None
    idx = [fn.index("Index-Tip"), fn.index("Middle-Tip")]
    if tax.ndim != 4 or max(idx) >= tax.shape[1]:
        return None
    met_s = met[:, idx] if (met is not None and met.ndim == 3 and max(idx) < met.shape[1]) else None
    return tax[:, idx], wr[:, idx], met_s, ["Index-Tip", "Middle-Tip"]


def _slice_top2_peak_fz(
    tax: np.ndarray,
    wr: np.ndarray,
    met: Optional[np.ndarray],
    finger_names: Sequence[str],
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[str]]]:
    """Slice to the top-2 peak normal-force fingertips (matches ``scripts/train_tacnet_v2.py``)."""
    if tax.ndim != 4 or tax.shape[1] < 2:
        return None
    f_peaks = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
    top2 = sorted(int(i) for i in np.argsort(f_peaks)[-2:].tolist())
    fn = list(finger_names)
    out_names = [fn[i] if i < len(fn) else f"Finger-{i}" for i in top2]
    met_s = met[:, top2] if (met is not None and met.ndim == 3 and max(top2) < met.shape[1]) else None
    return tax[:, top2], wr[:, top2], met_s, out_names


def evaluate_frozen_tacnet_v2_on_tensors(
    model: TacNetV2,
    items: Sequence[Tuple[EpisodeTensors, str]],
    *,
    contamination_status: str,
    note: str = "",
) -> Dict[str, Any]:
    """Evaluate a frozen ``TacNetV2`` on ``(EpisodeTensors, true_joint_class)`` pairs.

    Marks any unmeasurable metric (e.g. macro-F1 or missing SKU accuracy when a slice has
    fewer classes/SKUs present, or when `n == 0`) strictly as ``UNKNOWN``.
    """
    n = len(items)
    if n == 0:
        return {
            "n_episodes": 0,
            "contamination_status": contamination_status,
            "note": note,
            "bread_identity_acc": UNKNOWN,
            "blind_freshness_acc": UNKNOWN,
            "known_sku_freshness_acc": UNKNOWN,
            "per_sku_freshness_acc": {sku: UNKNOWN for sku in BAKERY_SKUS},
            "joint_acc": UNKNOWN,
            "joint_macro_f1": UNKNOWN,
            "bread_identity_macro_f1": UNKNOWN,
            "blind_freshness_macro_f1": UNKNOWN,
            "ood_flag_rate_pct": UNKNOWN,
            "median_latency_ms": UNKNOWN,
            "class_support": {},
        }

    y_true: List[str] = []
    y_pred: List[str] = []
    sku_true: List[str] = []
    sku_pred: List[str] = []
    fr_true: List[str] = []
    fr_pred_blind: List[str] = []
    fr_pred_known: List[str] = []
    ood_flags: List[bool] = []
    latencies_ms: List[float] = []

    for ep, true_cls in items:
        t0 = time.perf_counter()
        pred = model.predict(ep)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t_sku, t_fr = true_cls.split("|", 1)
        marg_sku = model.marginal_sku_probs(pred.probabilities)
        marg_fr = model.marginal_freshness_probs(pred.probabilities)
        p_sku = max(marg_sku, key=marg_sku.get) if marg_sku else UNKNOWN
        p_fr_blind = max(marg_fr, key=marg_fr.get) if marg_fr else UNKNOWN
        p_fr_known, _ = model.sku_conditioned_freshness(pred.probabilities, t_sku)

        y_true.append(true_cls)
        y_pred.append(pred.predicted_class)
        sku_true.append(t_sku)
        sku_pred.append(p_sku)
        fr_true.append(t_fr)
        fr_pred_blind.append(p_fr_blind)
        fr_pred_known.append(p_fr_known)
        ood_flags.append(bool(pred.is_ood))

    present_classes = sorted(set(y_true))
    present_skus = sorted(set(sku_true))
    present_frs = sorted(set(fr_true))

    joint_acc = round(float(accuracy_score(y_true, y_pred)), 4)
    sku_acc = round(float(accuracy_score(sku_true, sku_pred)), 4)
    fr_blind_acc = round(float(accuracy_score(fr_true, fr_pred_blind)), 4)
    fr_known_acc = round(float(accuracy_score(fr_true, fr_pred_known)), 4)

    # Macro-F1 is only scientifically meaningful when >= 2 classes exist in the ground-truth slice!
    joint_f1: Any = (
        round(float(f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0)), 4)
        if len(present_classes) >= 2
        else UNKNOWN
    )
    sku_f1: Any = (
        round(float(f1_score(sku_true, sku_pred, labels=present_skus, average="macro", zero_division=0)), 4)
        if len(present_skus) >= 2
        else UNKNOWN
    )
    fr_f1: Any = (
        round(float(f1_score(fr_true, fr_pred_blind, labels=present_frs, average="macro", zero_division=0)), 4)
        if len(present_frs) >= 2
        else UNKNOWN
    )

    per_sku_fr: Dict[str, Any] = {}
    for sku in BAKERY_SKUS:
        idxs = [i for i, s in enumerate(sku_true) if s == sku]
        if not idxs:
            per_sku_fr[sku] = UNKNOWN
        else:
            per_sku_fr[sku] = round(
                float(np.mean([fr_pred_known[i] == fr_true[i] for i in idxs])), 4
            )

    return {
        "n_episodes": n,
        "contamination_status": contamination_status,
        "note": note,
        "present_class_count": len(present_classes),
        "class_support": dict(sorted(Counter(y_true).items())),
        "predicted_distribution": dict(sorted(Counter(y_pred).items())),
        "bread_identity_acc": sku_acc,
        "bread_identity_macro_f1": sku_f1,
        "blind_freshness_acc": fr_blind_acc,
        "blind_freshness_macro_f1": fr_f1,
        "known_sku_freshness_acc": fr_known_acc,
        "per_sku_freshness_acc": per_sku_fr,
        "joint_acc": joint_acc,
        "joint_macro_f1": joint_f1,
        "ood_flag_rate_pct": round(100.0 * float(np.mean(ood_flags)), 2),
        "median_latency_ms": round(float(np.median(latencies_ms)), 2),
    }


def _evaluate_legacy_real_2f_probe(
    model: TacNetV2,
    snapshot_dir: Path,
) -> Dict[str, Any]:
    """Auxiliary cross-domain probe on real 2-finger recordings in legacy ``paper_bag_joint_391.zip``.

    Does NOT substitute for 6-class factory bakery real-2F evaluation (since legacy 391 has
    0 stale specimens and 0 white_sandwich_bread specimens).
    """
    p391 = snapshot_dir / "paper_bag_joint_391.zip"
    if not p391.exists():
        return {"present": False, "n_real_2f_episodes": 0}

    legacy_map = {
        "flaky_croissant": "croissant|verified_fresh",
        "fresh_soft_bun": "soft_bun|verified_fresh",
    }
    bread_items: List[Tuple[EpisodeTensors, str]] = []
    decoy_ood = 0
    decoy_n = 0
    finger_sets: Counter[str] = Counter()
    per_legacy_label: Dict[str, Counter[str]] = defaultdict(Counter)

    with zipfile.ZipFile(p391, "r") as zf:
        mm = json.loads(zf.read("merged_manifest.json").decode("utf-8"))
        for rec in mm.get("episodes") or []:
            fnames = list(rec.get("finger_names") or [])
            if len(fnames) != 2:
                continue
            finger_sets[",".join(fnames)] += 1
            with np.load(io.BytesIO(zf.read(rec["npz_file"])), allow_pickle=False) as d:
                ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                tax = np.asarray(d["tactile_taxels"], dtype=np.float32)
                wr = np.asarray(d["resultant_wrench"], dtype=np.float32)
                met = np.asarray(d["contact_metrics"], dtype=np.float32) if "contact_metrics" in d.files else None
            ep = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
            lbl = str(rec.get("object_label") or "")
            pred = model.predict(ep)
            per_legacy_label[lbl][pred.predicted_class] += 1
            if lbl in legacy_map:
                bread_items.append((ep, legacy_map[lbl]))
            else:
                decoy_n += 1
                if pred.is_ood:
                    decoy_ood += 1

    mapped_eval = evaluate_frozen_tacnet_v2_on_tensors(
        model,
        bread_items,
        contamination_status="UNSEEN_LEGACY_CROSS_DOMAIN",
        note="Legacy 2F fresh-only bread transfer probe (flaky_croissant + fresh_soft_bun only; 0 stale, 0 white_sandwich_bread).",
    )
    return {
        "present": True,
        "n_real_2f_episodes": len(bread_items) + decoy_n,
        "finger_sets": dict(sorted(finger_sets.items())),
        "legacy_bread_fresh_only_probe": mapped_eval,
        "legacy_decoy_fake_foam": {
            "n_episodes": decoy_n,
            "ood_caught_count": decoy_ood,
            "ood_caught_rate_pct": round(100.0 * decoy_ood / decoy_n, 2) if decoy_n else UNKNOWN,
        },
        "predictions_by_legacy_label": {k: dict(sorted(v.items())) for k, v in sorted(per_legacy_label.items())},
    }


def run_gen5_benchmark_reproduction(
    gold_episodes: Sequence[Dict[str, Any]],
    manifest_6class: Mapping[str, Any],
    *,
    model_path: Path,
    snapshot_dir: Path,
    hf_revision: str,
) -> Dict[str, Any]:
    """Run WS-B4 independent frozen Gen 5 reproduction across 4F, 3F, sim-2F (index+middle & top2), and real-2F."""
    sha_before = _sha256_file(model_path)
    model = TacNetV2.load(model_path)
    meta_path = model_path.with_name(model_path.stem + "_meta.json")
    shipped_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # Partition GOLD episodes cleanly
    gold_4f = [r for r in gold_episodes if int(r["n_fingers"]) == 4]
    gold_3f = [r for r in gold_episodes if int(r["n_fingers"]) == 3]
    gold_2f_shift = [r for r in gold_episodes if int(r["n_fingers"]) == 2]

    pre_cutoff_4f = [r for r in gold_4f if not r["is_post_gen5_cutoff"]]
    post_cutoff_4f = [r for r in gold_4f if r["is_post_gen5_cutoff"]]

    holdout_shas = {x["raw_tactile_sha256"] for x in manifest_6class["splits"]["untouched_final_holdout"]}
    dec28_shas = {x["raw_tactile_sha256"] for x in manifest_6class["splits"]["quarantined_dec28_disputed"]}
    holdout_4f = [r for r in gold_4f if r["raw_tactile_sha256"] in holdout_shas]
    dec28_4f = [r for r in gold_4f if r["raw_tactile_sha256"] in dec28_shas]

    def _make_sim2f_items(rows: Sequence[Dict[str, Any]], mode: str) -> List[Tuple[EpisodeTensors, str]]:
        out: List[Tuple[EpisodeTensors, str]] = []
        for r in rows:
            sliced = (
                _slice_index_middle(r["tax"], r["wr"], r["met"], r["finger_names"])
                if mode == "index_middle"
                else _slice_top2_peak_fz(r["tax"], r["wr"], r["met"], r["finger_names"])
            )
            if sliced is None:
                continue
            tx, wr, mt, fn = sliced
            ep2 = extract_episode_tensors(r["ts"], tx, wr, mt, finger_names=fn)
            out.append((ep2, r["joint_class"]))
        return out

    # Evaluate native 4F
    eval_4f = {
        "all_gold_4f_contaminated": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in gold_4f],
            contamination_status="CONTAMINATED_MIXED",
            note="1,905/2,105 episodes were in Gen 5's training pool (<= 2026-12-30T07:05:07.558+00:00).",
        ),
        "pre_cutoff_4f_insample": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in pre_cutoff_4f],
            contamination_status="IN_SAMPLE_GEN5_TRAINING_POOL",
            note="Memorization check on native 4F episodes included in Gen 5 final fit.",
        ),
        "post_cutoff_4f_unseen": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in post_cutoff_4f],
            contamination_status="UNSEEN_POST_CUTOFF",
            note="ONLY strictly unseen native 4F episodes for frozen Gen 5 (B20261229-LAPTOPV2-SOFT-FRESH-R2, Dec 30-31; single class).",
        ),
        "manifest_a_holdout_4f_mixed": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in holdout_4f],
            contamination_status="CONTAMINATED_5_OF_6_CLASSES",
            note="5/6 classes in Manifest A holdout are pre-cutoff (in Gen 5 train pool); only soft_bun|verified_fresh (n=83 Dec 31) is unseen.",
        ),
        "quarantined_dec28_4f_insample": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in dec28_4f],
            contamination_status="IN_SAMPLE_GEN5_TRAINING_POOL",
            note="Quarantined B20261228-* recordings (all pre-cutoff, memorized in Gen 5 fit).",
        ),
    }

    # Evaluate native 3F
    eval_3f = {
        "quarantined_3f_white_stale_insample": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            [(r["ep_native"], r["joint_class"]) for r in gold_3f],
            contamination_status="IN_SAMPLE_GEN5_TRAINING_POOL",
            note="Native 3F (Index+Middle+Little) in B20261229-LAPTOPV2-WHITE-STALE-R1 (pre-cutoff, single class).",
        ),
    }

    # Evaluate simulated-2F (explicit Index-Tip + Middle-Tip)
    eval_sim2f_im = {
        "all_gold_4f_to_sim2f_index_middle": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            _make_sim2f_items(gold_4f, "index_middle"),
            contamination_status="CONTAMINATED_MIXED",
            note="Deterministic [Index-Tip, Middle-Tip] crop of all native 4F GOLD episodes (1,905 in-sample + 200 post-cutoff).",
        ),
        "pre_cutoff_sim2f_index_middle_insample": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            _make_sim2f_items(pre_cutoff_4f, "index_middle"),
            contamination_status="IN_SAMPLE_GEN5_TRAINING_POOL",
            note="Deterministic [Index-Tip, Middle-Tip] crop of pre-cutoff 4F episodes (Gen 5 trained on top-2 + alt-2 views of these specimens).",
        ),
        "post_cutoff_sim2f_index_middle_unseen": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            _make_sim2f_items(post_cutoff_4f, "index_middle"),
            contamination_status="UNSEEN_POST_CUTOFF",
            note="Strictly unseen post-cutoff [Index-Tip, Middle-Tip] crop (B20261229-LAPTOPV2-SOFT-FRESH-R2, Dec 30-31; single class).",
        ),
    }

    # Evaluate simulated-2F (top-2 peak-Fz, matching train_tacnet_v2.py)
    eval_sim2f_top2 = {
        "pre_cutoff_sim2f_top2_force_insample": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            _make_sim2f_items(pre_cutoff_4f, "top2"),
            contamination_status="IN_SAMPLE_GEN5_TRAINING_POOL",
            note="Top-2 peak-Fz crop matching train_tacnet_v2.py training view on pre-cutoff 4F episodes.",
        ),
        "post_cutoff_sim2f_top2_force_unseen": evaluate_frozen_tacnet_v2_on_tensors(
            model,
            _make_sim2f_items(post_cutoff_4f, "top2"),
            contamination_status="UNSEEN_POST_CUTOFF",
            note="Strictly unseen post-cutoff top-2 peak-Fz crop (B20261229-LAPTOPV2-SOFT-FRESH-R2, Dec 30-31; single class).",
        ),
    }

    # Evaluate Real-2F (shift zips = 0 -> UNKNOWN; plus auxiliary legacy 391 probe)
    eval_real2f_bakery = evaluate_frozen_tacnet_v2_on_tensors(
        model,
        [(r["ep_native"], r["joint_class"]) for r in gold_2f_shift],
        contamination_status="UNMEASURED_NO_DATA",
        note="0 real 2-finger factory bakery episodes exist in the 151 shift archives at rev f5e872b4.",
    )
    legacy_real2f_probe = _evaluate_legacy_real_2f_probe(model, snapshot_dir)

    sha_after = _sha256_file(model_path)
    if sha_before != sha_after:
        raise RuntimeError("Frozen model checksum changed unexpectedly!")

    return {
        "schema": "paxini_ws_b4_gen5_benchmark_v1",
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "frozen_model": {
            "path": str(model_path),
            "sha256": sha_before,
            "size_bytes": model_path.stat().st_size,
            "model_generation": int(model.model_generation),
            "class_names": list(model.class_names),
            "temperature": round(float(model.temperature[0]), 4),
            "ood_threshold": round(float(model.ood_threshold[0]), 4),
            "unchanged_verified": sha_before == sha_after,
        },
        "shipped_meta_claimed_cv_metrics": shipped_meta.get("metrics") or {},
        "full_6class_uncontaminated_frozen_eval": {
            "status": UNKNOWN,
            "reason": (
                "Frozen models/bakery_tacnet_v2.npz was trained on 100% of all 2,039 pre-cutoff GOLD episodes "
                "(all 6 classes up to 2026-12-30T07:05:07.558+00:00). Only 1 class (soft_bun|verified_fresh, n=200) "
                "has post-cutoff unseen data at rev f5e872b4; 5/6 classes have 0 uncontaminated test episodes."
            ),
        },
        "native_4f": eval_4f,
        "native_3f": eval_3f,
        "simulated_2f_index_middle": eval_sim2f_im,
        "simulated_2f_top2_force": eval_sim2f_top2,
        "real_2f_factory_bakery_6class": eval_real2f_bakery,
        "real_2f_auxiliary_legacy_391_probe": legacy_real2f_probe,
    }


def _fmt_metric(v: Any) -> str:
    if v == UNKNOWN or v is None:
        return "`UNKNOWN`"
    if isinstance(v, (int, float)):
        return f"`{v*100:.2f}%`"
    return f"`{v}`"


def render_ws_b4_markdown(report: Mapping[str, Any]) -> str:
    fm = report["frozen_model"]
    claimed = report.get("shipped_meta_claimed_cv_metrics") or {}
    claimed_2f = claimed.get("unseen_2f_metrics") or {}
    lines = [
        "# PaXini-Grip WS-B4 — Independent Frozen Gen 5 (`bakery_tacnet_v2.npz`) Benchmark Reproduction",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **HF Dataset Revision:** `{report['hf_revision']}`",
        f"- **Frozen Model:** `{fm['path']}` (`{fm['size_bytes']:,}` bytes, SHA-256 `{fm['sha256']}`, unchanged=`{fm['unchanged_verified']}`)",
        f"- **Critical Scientific Finding:** The shipped frozen weights were refit on **100% of all `2,039` pre-cutoff GOLD episodes** (`<= 2026-12-30T07:05:07.558+00:00`) and memorize them at **`100.00%`** native-4F accuracy. Consequently, **a full 6-class uncontaminated evaluation of frozen Gen 5 is `UNKNOWN` at rev `f5e872b4`** — only **`200` post-cutoff episodes** in **1 class** (`soft_bun|verified_fresh`, batch `B20261229-LAPTOPV2-SOFT-FRESH-R2`) are genuinely unseen.",
        "",
        "## 1. Benchmark Summary Table (Frozen `models/bakery_tacnet_v2.npz`)",
        "",
        "| View / Evaluation Slice | `n` | Contamination Status | Bread ID Acc (3-SKU) | Blind Freshness Acc | Known-SKU Freshness Acc | Joint 6-Class Acc | Joint Macro-F1 | OOD Flag % | Med Latency |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    rows_to_show = [
        ("Claimed Meta (5F Spec-ID CV 4F — NOT frozen)", 2039, "SPECIMEN_ID_CV_NOT_FROZEN", {
            "bread_identity_acc": claimed.get("marginal_3sku_acc", UNKNOWN),
            "blind_freshness_acc": claimed.get("marginal_blind_freshness_acc", UNKNOWN),
            "known_sku_freshness_acc": claimed.get("sku_conditioned_freshness_acc", UNKNOWN),
            "joint_acc": claimed.get("joint_6class_acc", UNKNOWN),
            "joint_macro_f1": claimed.get("joint_6class_macro_f1", UNKNOWN),
            "ood_flag_rate_pct": claimed.get("unseen_4f_ood_false_alarm_pct", UNKNOWN),
            "median_latency_ms": UNKNOWN,
        }),
        ("Claimed Meta (5F Spec-ID CV Top2-2F — NOT frozen)", 2039, "SPECIMEN_ID_CV_NOT_FROZEN", {
            "bread_identity_acc": claimed_2f.get("marginal_3sku_acc", UNKNOWN),
            "blind_freshness_acc": claimed_2f.get("marginal_blind_freshness_acc", UNKNOWN),
            "known_sku_freshness_acc": claimed_2f.get("sku_conditioned_freshness_acc", UNKNOWN),
            "joint_acc": claimed_2f.get("joint_6class_acc", UNKNOWN),
            "joint_macro_f1": claimed_2f.get("joint_6class_macro_f1", UNKNOWN),
            "ood_flag_rate_pct": claimed.get("unseen_2f_ood_false_alarm_pct", UNKNOWN),
            "median_latency_ms": UNKNOWN,
        }),
        ("**4F Native — Post-Cutoff UNSEEN (1-class)**", None, None, report["native_4f"]["post_cutoff_4f_unseen"]),
        ("4F Native — Pre-Cutoff IN-SAMPLE (train pool)", None, None, report["native_4f"]["pre_cutoff_4f_insample"]),
        ("4F Native — All GOLD 4F (mixed)", None, None, report["native_4f"]["all_gold_4f_contaminated"]),
        ("3F Native — White Stale R1 (in-sample)", None, None, report["native_3f"]["quarantined_3f_white_stale_insample"]),
        ("**Sim-2F (`Index+Middle`) — Post-Cutoff UNSEEN (1-class)**", None, None, report["simulated_2f_index_middle"]["post_cutoff_sim2f_index_middle_unseen"]),
        ("Sim-2F (`Index+Middle`) — Pre-Cutoff IN-SAMPLE", None, None, report["simulated_2f_index_middle"]["pre_cutoff_sim2f_index_middle_insample"]),
        ("Sim-2F (`Index+Middle`) — All GOLD 4F (mixed)", None, None, report["simulated_2f_index_middle"]["all_gold_4f_to_sim2f_index_middle"]),
        ("**Sim-2F (`Top-2 Peak Fz`) — Post-Cutoff UNSEEN (1-class)**", None, None, report["simulated_2f_top2_force"]["post_cutoff_sim2f_top2_force_unseen"]),
        ("Sim-2F (`Top-2 Peak Fz`) — Pre-Cutoff IN-SAMPLE", None, None, report["simulated_2f_top2_force"]["pre_cutoff_sim2f_top2_force_insample"]),
        ("**Real-2F — Factory Bakery 6-Class**", None, None, report["real_2f_factory_bakery_6class"]),
    ]

    for label, n_ovr, st_ovr, d in rows_to_show:
        n_val = n_ovr if n_ovr is not None else d["n_episodes"]
        st_val = st_ovr if st_ovr is not None else d["contamination_status"]
        ood_s = f"`{d['ood_flag_rate_pct']:.2f}%`" if isinstance(d.get("ood_flag_rate_pct"), (int, float)) else "`UNKNOWN`"
        lat_s = f"`{d['median_latency_ms']:.2f} ms`" if isinstance(d.get("median_latency_ms"), (int, float)) else "`UNKNOWN`"
        lines.append(
            f"| {label} | `{n_val:,}` | `{st_val}` | {_fmt_metric(d['bread_identity_acc'])} | "
            f"{_fmt_metric(d['blind_freshness_acc'])} | {_fmt_metric(d['known_sku_freshness_acc'])} | "
            f"{_fmt_metric(d['joint_acc'])} | {_fmt_metric(d['joint_macro_f1'])} | {ood_s} | {lat_s} |"
        )

    lines.extend([
        "",
        "## 2. Per-SKU Known-SKU Freshness Breakdown",
        "",
        "| Slice | Croissant Freshness | Soft Bun Freshness | White Sandwich Bread Freshness |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for label, d in [
        ("4F Post-Cutoff UNSEEN (`n=200`)", report["native_4f"]["post_cutoff_4f_unseen"]),
        ("Sim-2F `Index+Middle` Post-Cutoff UNSEEN (`n=200`)", report["simulated_2f_index_middle"]["post_cutoff_sim2f_index_middle_unseen"]),
        ("Sim-2F `Top-2 Fz` Post-Cutoff UNSEEN (`n=200`)", report["simulated_2f_top2_force"]["post_cutoff_sim2f_top2_force_unseen"]),
        ("Sim-2F `Index+Middle` Pre-Cutoff IN-SAMPLE (`n=1,905`)", report["simulated_2f_index_middle"]["pre_cutoff_sim2f_index_middle_insample"]),
        ("Real-2F Factory Bakery 6-Class (`n=0`)", report["real_2f_factory_bakery_6class"]),
    ]:
        ps = d["per_sku_freshness_acc"]
        lines.append(
            f"| {label} | {_fmt_metric(ps['croissant'])} | {_fmt_metric(ps['soft_bun'])} | {_fmt_metric(ps['white_sandwich_bread'])} |"
        )

    aux = report.get("real_2f_auxiliary_legacy_391_probe") or {}
    if aux.get("present"):
        lb = aux["legacy_bread_fresh_only_probe"]
        df = aux["legacy_decoy_fake_foam"]
        lines.extend([
            "",
            "## 3. Auxiliary Cross-Domain Real-2F Probe (`paper_bag_joint_391.zip`, `n = 145` Legacy Episodes)",
            "",
            "Because **0** real-2F factory bakery episodes exist in the 151 shift zips (so official 6-class Real-2F metrics are strictly **`UNKNOWN`**), we also probed frozen Gen 5 on the `145` real-2F recordings from legacy `paper_bag_joint_391.zip` (`135` `Thumb-Tip,Index-Tip` + `10` `Ring-Tip,Little-Tip`, `0` overlap with Gen 5 training data):",
            "",
            f"- **Legacy Fresh Bread Transfer (`n = {lb['n_episodes']}`: `62` `flaky_croissant` + `68` `fresh_soft_bun`, 0 stale, 0 white bread):** Bread ID Acc = {_fmt_metric(lb['bread_identity_acc'])}, Blind Freshness Acc = {_fmt_metric(lb['blind_freshness_acc'])}, Known-SKU Freshness Acc = {_fmt_metric(lb['known_sku_freshness_acc'])}, Joint Acc = {_fmt_metric(lb['joint_acc'])}, Joint Macro-F1 = {_fmt_metric(lb['joint_macro_f1'])}, OOD Flag Rate = `{lb['ood_flag_rate_pct']}%`.",
            f"- **Legacy Non-Bread Decoy OOD Gate (`fake_foam`, `n = {df['n_episodes']}`):** `{df['ood_caught_count']} / {df['n_episodes']}` (`{df['ood_caught_rate_pct']}%`) flagged as `UNKNOWN` OOD.",
            "",
        ])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# YC Provenance Categories A-E & Non-Destructive Correction Manifest
# ---------------------------------------------------------------------------

CORRECTION_MANIFEST_SCHEMA = "paxini_ws_b2_correction_manifest_v1"

PROVENANCE_CATEGORY_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "A": {
        "name": "Verified Multi-Batch Clean 4F",
        "policy_action": "eligible_primary_clean_4f",
        "description": (
            "Clean 4-finger B20261229-LAPTOPV2-* GOLD recordings belonging to classes with >= 2 "
            "independent production batches and unique (non-duplicate) physical_specimen_id."
        ),
    },
    "B": {
        "name": "Single-Batch Clean 4F (Chronological/Embargo Isolation)",
        "policy_action": "eligible_with_single_batch_caveat_collect_more_batches",
        "description": (
            "Clean 4-finger B20261229-LAPTOPV2-* GOLD recordings in classes with only 1 clean batch "
            "at rev f5e872b4 (soft_bun|verified_stale, white_sandwich_bread|verified_fresh); isolated "
            "via chronological contiguous blocks + embargo buffers pending >= 2 new batches."
        ),
    },
    "C": {
        "name": "Clean 4F Same-Device Duplicate Specimen ID (Kept Atomic)",
        "policy_action": "keep_atomic_group_and_annotate_duplicate_id",
        "description": (
            "Clean 4-finger B20261229-LAPTOPV2-* GOLD recordings whose physical_specimen_id appears "
            "> 1 time in clean 4F GOLD (same-device counter collision, plus legacy-schema ep_0799). "
            "Never deleted; forced atomic inside one split with non-destructive schema/ID overlay."
        ),
    },
    "D": {
        "name": "Hardware-Confounded 3F Missing Ring-Tip & Atomic Colliding IDs (Quarantined)",
        "policy_action": "quarantine_hardware_confound_3f",
        "description": (
            "GOLD 3-finger recordings (Index-Tip, Middle-Tip, Little-Tip; Ring-Tip absent) in "
            "B20261229-LAPTOPV2-WHITE-STALE-R1 plus any 4-finger recordings sharing a colliding "
            "physical_specimen_id (S0079, S0080) so every specimen ID stays strictly atomic in one bucket "
            "with one atomic_group_id; quarantined non-destructively."
        ),
    },
    "E": {
        "name": "Dec 28 Un-Namespaced / Colliding / Label-Disputed (Quarantined)",
        "policy_action": "quarantine_do_not_train_or_eval",
        "description": (
            "GOLD recordings from the un-namespaced B20261228-* schedule (recorded Dec 28 and Dec 29 "
            "morning before commit b9afec2). Exhibit cross-device specimen ID collisions (60 IDs), "
            "pre-hardware-tare/pre-QC-fix sensor regime, non-canonical Thumb-Tip layout, and severe "
            "empirical label disagreement (e.g. B20261228-SOFT-STALE Dec 29 showing 80% freshness inversion)."
        ),
    },
}


def build_provenance_and_correction_manifest(
    gold_episodes: Sequence[Mapping[str, Any]],
    manifest_6class: Mapping[str, Any],
    *,
    hf_revision: str,
    immutable_manifest_path: Optional[Path] = None,
    upstream_corrections: Sequence[Mapping[str, Any]] = (),
    legacy_format_gold_shas: Iterable[str] = (),
) -> Dict[str, Any]:
    """Classify 100% of GOLD recordings into YC Provenance Categories A-E and emit a non-destructive correction manifest.

    Guarantees:
      - Zero raw files deleted and zero raw ground-truth labels silently overwritten.
      - Mutually exclusive, collectively exhaustive A-E assignment over all GOLD shift recordings.
      - Cross-references the immutable 6-class partition manifest by path and SHA-256 without modifying it.
    """
    # Map sha -> partition split name from immutable Manifest A
    sha_to_split: Dict[str, str] = {}
    for split_name, rows in (manifest_6class.get("splits") or {}).items():
        for row in rows:
            sha_to_split[str(row["raw_tactile_sha256"])] = str(split_name)

    # Identify multi-batch vs single-batch clean 4F classes and 3F-quarantined specimen IDs
    clean_4f_batches_by_cls: Dict[str, Set[str]] = defaultdict(set)
    sid_counts: Counter[str] = Counter()
    quarantined_3f_sids: Set[str] = set()
    for r in gold_episodes:
        sid = str(r.get("physical_specimen_id") or "").strip()
        bid_r = str(r.get("batch_id") or "")
        day_r = str(r.get("first_date_dir") or "")
        nf_r = int(r.get("n_fingers") or len(r.get("finger_names") or []))
        if sid:
            sid_counts[sid] += 1
        if not (bid_r.startswith("B20261228") or day_r == "2026-12-28") and nf_r != 4 and sid:
            quarantined_3f_sids.add(sid)
    for r in gold_episodes:
        sid = str(r.get("physical_specimen_id") or "").strip()
        if (
            str(r.get("batch_id") or "").startswith("B20261229")
            and int(r.get("n_fingers") or 0) == 4
            and sid not in quarantined_3f_sids
        ):
            clean_4f_batches_by_cls[str(r["joint_class"])].add(str(r["batch_id"]))

    multi_batch_classes = {cls for cls, bs in clean_4f_batches_by_cls.items() if len(bs) >= 2}
    legacy_sha_set = {str(s).strip().lower() for s in legacy_format_gold_shas}

    category_counts: Counter[str] = Counter()
    category_by_class: Dict[str, Counter[str]] = defaultdict(Counter)
    category_by_split: Dict[str, Counter[str]] = defaultdict(Counter)
    records_overlay: List[Dict[str, Any]] = []
    sid_to_atomic_groups: Dict[str, Set[str]] = defaultdict(set)
    sid_to_splits: Dict[str, Set[str]] = defaultdict(set)

    for r in sorted(gold_episodes, key=lambda x: (str(x.get("recorded_at_utc") or ""), str(x["raw_tactile_sha256"]))):
        sha = str(r["raw_tactile_sha256"])
        bid = str(r.get("batch_id") or "")
        day = str(r.get("first_date_dir") or "")
        sid = str(r.get("physical_specimen_id") or "").strip()
        n_f = int(r.get("n_fingers") or len(r.get("finger_names") or []))
        jcls = str(r["joint_class"])
        raw_freshness_was_null = bool(
            ("raw_top_freshness" in r and r.get("raw_top_freshness") is None)
            or (sha in legacy_sha_set)
        )

        flags: List[str] = []
        if bid.startswith("B20261228") or day == "2026-12-28":
            cat = "E"
            flags.extend(_classify_dec28_dispute_reasons(r))
            if sid and sid_counts[sid] > 1:
                flags.append("cross_device_or_duplicate_specimen_id")
            atomic_group = f"quarantine_dec28::{bid}::{sid}"
        elif n_f != 4 or (sid and sid in quarantined_3f_sids):
            cat = "D"
            flags.append("3f_missing_ring_tip_100pct_single_class_confound")
            if n_f == 4:
                flags.append("atomic_co_quarantine_shares_physical_specimen_id_with_3f_recording")
            if sid and sid_counts[sid] > 1:
                flags.append("duplicate_specimen_id_across_3f_and_4f")
            atomic_group = f"quarantine_3f::{bid}::{sid}"
        elif sid and sid_counts[sid] > 1:
            cat = "C"
            flags.append("same_device_duplicate_physical_specimen_id")
            if raw_freshness_was_null:
                flags.append("legacy_missing_worker_collection_record_upgraded_nondestructively")
            atomic_group = f"atomic_dup_sid::{bid}::{sid}"
        elif jcls not in multi_batch_classes:
            cat = "B"
            flags.append("single_clean_batch_only_requires_embargo_and_future_batches")
            atomic_group = f"single_batch_sid::{bid}::{sid}"
        else:
            cat = "A"
            atomic_group = f"clean_4f_sid::{bid}::{sid}"

        if raw_freshness_was_null and "legacy_missing_worker_collection_record_upgraded_nondestructively" not in flags:
            flags.append("legacy_missing_worker_collection_record_upgraded_nondestructively")

        part_split = sha_to_split.get(sha, "UNASSIGNED")
        category_counts[cat] += 1
        category_by_class[cat][jcls] += 1
        category_by_split[cat][part_split] += 1
        if sid:
            sid_to_atomic_groups[sid].add(atomic_group)
            sid_to_splits[sid].add(part_split)

        rec_entry: Dict[str, Any] = {
            "raw_tactile_sha256": sha,
            "episode_id": str(r.get("episode_id") or ""),
            "physical_specimen_id": sid,
            "provenance_category": cat,
            "provenance_category_name": PROVENANCE_CATEGORY_DEFINITIONS[cat]["name"],
            "non_destructive_action": PROVENANCE_CATEGORY_DEFINITIONS[cat]["policy_action"],
            "original_label_preserved": jcls,
            "raw_label_overwritten": False,
            "raw_freshness_was_null": raw_freshness_was_null,
            "partition_6class_split": part_split,
            "atomic_group_id": atomic_group,
            "batch_id": bid,
            "device_id": str(r.get("device_id") or ""),
            "first_date_dir": day,
            "n_fingers": n_f,
            "audit_flags": flags,
        }
        if raw_freshness_was_null:
            rec_entry["freshness_derived_from"] = "ground_truth_label_and_verified_condition_via_upgrade_legacy_record"
        records_overlay.append(rec_entry)

    if sum(category_counts.values()) != len(gold_episodes):
        raise AssertionError("Provenance Categories A-E must partition 100% of GOLD episodes")
    # Assert every physical_specimen_id has strictly ONE partition split and ONE atomic_group_id
    multi_split_sids = {k: sorted(v) for k, v in sid_to_splits.items() if len(v) > 1}
    multi_group_sids = {k: sorted(v) for k, v in sid_to_atomic_groups.items() if len(v) > 1}
    if multi_split_sids:
        raise AssertionError(f"Specimen ID split across multiple buckets: {multi_split_sids}")
    if multi_group_sids:
        raise AssertionError(f"Specimen ID assigned multiple atomic_group_ids: {multi_group_sids}")

    imm_ref: Dict[str, Any] = {"path": None, "sha256": None}
    if immutable_manifest_path is not None and immutable_manifest_path.exists():
        imm_ref = {
            "path": immutable_manifest_path.as_posix(),
            "sha256": _sha256_file(immutable_manifest_path),
        }

    return {
        "schema": CORRECTION_MANIFEST_SCHEMA,
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "non_destructive_guarantees": {
            "non_destructive": True,
            "raw_files_deleted": 0,
            "raw_labels_overwritten": 0,
            "raw_zips_modified": 0,
            "shipped_weights_modified": 0,
            "mechanism": "overlay_quarantine_and_atomic_grouping_manifest",
        },
        "immutable_partition_manifest_ref": imm_ref,
        "total_gold_classified": len(gold_episodes),
        "category_definitions": PROVENANCE_CATEGORY_DEFINITIONS,
        "category_summary": {
            cat: {
                "name": PROVENANCE_CATEGORY_DEFINITIONS[cat]["name"],
                "policy_action": PROVENANCE_CATEGORY_DEFINITIONS[cat]["policy_action"],
                "count": int(category_counts.get(cat, 0)),
                "pct_of_gold": round(100.0 * category_counts.get(cat, 0) / max(len(gold_episodes), 1), 2),
                "by_class": dict(sorted(category_by_class[cat].items())),
                "by_partition_6class_split": dict(sorted(category_by_split[cat].items())),
            }
            for cat in ("A", "B", "C", "D", "E")
        },
        "upstream_corrections_jsonl_audit": {
            "count": len(upstream_corrections),
            "note": "All upstream corrections.jsonl undo entries target already-quarantined REVIEW episodes; preserved read-only.",
            "records": list(upstream_corrections),
        },
        "records": records_overlay,
    }


# ---------------------------------------------------------------------------
# Explicit Evaluation Protocols A-I Matrix
# ---------------------------------------------------------------------------

PROTOCOLS_MATRIX_SCHEMA = "paxini_ws_b4_protocols_a_to_i_v1"


def build_evaluation_protocols_a_to_i(
    ws_b1_report: Mapping[str, Any],
    ws_b2_report: Mapping[str, Any],
    ws_b3_report: Mapping[str, Any],
    ws_b4_report: Mapping[str, Any],
    *,
    hf_revision: str,
) -> Dict[str, Any]:
    """Build explicit Evaluation Protocols A-I matrix from audited WS-B1/B2/B3/B4 reports.

    Strictly separates Simulated-2F (Protocol D) from Real-2F (Protocol E) and marks
    every unmeasured or unsupported protocol strictly as ``UNKNOWN``.
    """
    claimed = ws_b4_report.get("shipped_meta_claimed_cv_metrics") or {}
    claimed_2f = claimed.get("unseen_2f_metrics") or {}
    n4_unseen = ws_b4_report["native_4f"]["post_cutoff_4f_unseen"]
    n4_in = ws_b4_report["native_4f"]["pre_cutoff_4f_insample"]
    s2_im_unseen = ws_b4_report["simulated_2f_index_middle"]["post_cutoff_sim2f_index_middle_unseen"]
    s2_im_in = ws_b4_report["simulated_2f_index_middle"]["pre_cutoff_sim2f_index_middle_insample"]
    s2_t2_unseen = ws_b4_report["simulated_2f_top2_force"]["post_cutoff_sim2f_top2_force_unseen"]
    real2f = ws_b4_report["real_2f_factory_bakery_6class"]
    aux_leg = ws_b4_report.get("real_2f_auxiliary_legacy_391_probe") or {}
    b3 = ws_b3_report["shortcut_and_physics_baselines"]
    dc = ws_b3_report["device_concentration"]
    m6 = ws_b2_report["manifest_6class_summary"]
    m4 = ws_b2_report["manifest_4class_strict_summary"]

    protocols: List[Dict[str, Any]] = [
        {
            "protocol": "A",
            "title": "Specimen-ID 5-Fold CV (Leaked / Confounded Historical Baseline)",
            "finger_view": "4F_NATIVE_AND_SIM2F_TOP2",
            "scientific_validity": "INVALID_LEAKED_CONFOUNDED",
            "supported_at_rev": True,
            "n_episodes": 2039,
            "frozen_gen5_metrics": {
                "status": "NOT_FROZEN_HISTORICAL_CV_ONLY",
                "claimed_4f_bread_identity_acc": claimed.get("marginal_3sku_acc", UNKNOWN),
                "claimed_4f_blind_freshness_acc": claimed.get("marginal_blind_freshness_acc", UNKNOWN),
                "claimed_4f_known_sku_freshness_acc": claimed.get("sku_conditioned_freshness_acc", UNKNOWN),
                "claimed_4f_joint_acc": claimed.get("joint_6class_acc", UNKNOWN),
                "claimed_4f_joint_macro_f1": claimed.get("joint_6class_macro_f1", UNKNOWN),
                "claimed_sim2f_top2_joint_acc": claimed_2f.get("joint_6class_acc", UNKNOWN),
                "frozen_in_sample_4f_memorization_acc": n4_in["joint_acc"],
            },
            "confounder_audit_baselines": {
                "metadata_timestamp_1nn_6class_acc": b3["metadata_timestamp_1nn"]["specimen_id_5fold_all_6class"]["joint_acc"],
                "metadata_calibration_id_6class_acc": b3["metadata_calibration_id_only"]["specimen_id_5fold_all_6class"]["joint_acc"],
                "resting_baseline_taxel_fz_340_6class_acc": b3["resting_baseline_taxel_fz_340"]["specimen_id_5fold_all_6class"]["joint_acc"],
                "physics_36_masked_rf_6class_acc": b3["physics_36_with_spatial_masked_rf"]["specimen_id_5fold_all_6class"]["joint_acc"],
            },
            "verdict": (
                "INVALID for generalization claims: splits consecutive ~5s pinches from the same loaf/batch/calibration "
                "across folds; non-tactile timestamp (100.0%), calibration_id (98.1%), and zero-load resting taxels (73.6%/82.0%) "
                "match or exceed Gen 5's claimed 74.15%."
            ),
        },
        {
            "protocol": "B",
            "title": "Conservative 6-Class Chronological + Embargo Holdout (Manifest A, Native 4F)",
            "finger_view": "4F_NATIVE",
            "scientific_validity": "PARTIALLY_SUPPORTED_2_SINGLE_BATCH_CLASSES",
            "supported_at_rev": True,
            "n_episodes": int(m6["untouched_final_holdout"]),
            "split_counts": {
                "train": int(m6["train"]),
                "independent_val": int(m6["independent_val"]),
                "untouched_final_holdout": int(m6["untouched_final_holdout"]),
                "embargo_buffer": int(m6["embargo_buffer_excluded"]),
                "quarantined_dec28": int(m6["quarantined_dec28_disputed"]),
                "quarantined_3f": int(m6["quarantined_3f_hardware_confound"]),
            },
            "frozen_gen5_metrics": {
                "status": UNKNOWN,
                "reason": "5/6 classes in Manifest A holdout are pre-cutoff (contaminated in Gen 5 train pool); uncontaminated 6-class frozen evaluation is UNKNOWN.",
                "bread_identity_acc": UNKNOWN,
                "blind_freshness_acc": UNKNOWN,
                "known_sku_freshness_acc": UNKNOWN,
                "joint_acc": UNKNOWN,
                "joint_macro_f1": UNKNOWN,
            },
            "fresh_baseline_train_to_holdout": {
                "physics_36_masked_rf": b3["physics_36_with_spatial_masked_rf"]["conservative_6class_train_to_holdout"],
                "resting_baseline_taxel_fz_340": b3["resting_baseline_taxel_fz_340"]["conservative_6class_train_to_holdout"],
            },
            "verdict": (
                "Cleanest 6-class split possible at rev f5e872b4 (quarantines Dec 28 & 3F); valid for training fresh "
                "models from scratch, with single-batch caveat on soft_bun|verified_stale and white_sandwich_bread|verified_fresh."
            ),
        },
        {
            "protocol": "C",
            "title": "Strict Batch + Date + Calibration Disjoint (Manifest B R1->R2 & Post-Cutoff Unseen, Native 4F)",
            "finger_view": "4F_NATIVE",
            "scientific_validity": "STRICT_BATCH_DISJOINT_4CLASS_AND_1CLASS_UNSEEN_FROZEN",
            "supported_at_rev": True,
            "n_episodes": int(m4["independent_val"] + m4["untouched_final_holdout"]),
            "frozen_gen5_metrics": {
                "full_4class_uncontaminated_status": UNKNOWN,
                "post_cutoff_unseen_1class_slice": {
                    "n_episodes": n4_unseen["n_episodes"],
                    "present_classes": list(n4_unseen["class_support"].keys()),
                    "bread_identity_acc": n4_unseen["bread_identity_acc"],
                    "blind_freshness_acc": n4_unseen["blind_freshness_acc"],
                    "known_sku_freshness_acc": n4_unseen["known_sku_freshness_acc"],
                    "joint_acc": n4_unseen["joint_acc"],
                    "joint_macro_f1": n4_unseen["joint_macro_f1"],
                    "ood_flag_rate_pct": n4_unseen["ood_flag_rate_pct"],
                },
            },
            "fresh_baseline_r1_to_r2_4class": {
                "physics_36_masked_rf": b3["physics_36_with_spatial_masked_rf"]["strict_batch_disjoint_4class_r1_to_r2"],
                "resting_baseline_taxel_fz_340": b3["resting_baseline_taxel_fz_340"]["strict_batch_disjoint_4class_r1_to_r2"],
                "metadata_calibration_id_only": b3["metadata_calibration_id_only"]["strict_batch_disjoint_4class_r1_to_r2"],
            },
            "verdict": (
                "Gold-standard batch/date/calibration-disjoint evaluation on the 4 multi-batch classes. Exposes severe "
                "domain shift: frozen Gen 5 drops to 33.50% joint / 37.00% SKU / 67.50% blind freshness on the 200 unseen "
                "post-cutoff soft_bun|verified_fresh episodes; resting taxel baseline collapses -67.7 pp to 14.3%."
            ),
        },
        {
            "protocol": "D",
            "title": "Simulated-2F (Index-Tip + Middle-Tip & Top-2 Peak-Fz Crops of Native 4F — Separate from Real-2F)",
            "finger_view": "SIMULATED_2F_ONLY",
            "scientific_validity": "SIMULATED_PROXY_ONLY_NEVER_CONFLATE_WITH_REAL_2F",
            "supported_at_rev": True,
            "n_episodes": s2_im_unseen["n_episodes"],
            "frozen_gen5_metrics": {
                "full_6class_uncontaminated_status": UNKNOWN,
                "post_cutoff_unseen_index_middle_1class": {
                    "n_episodes": s2_im_unseen["n_episodes"],
                    "bread_identity_acc": s2_im_unseen["bread_identity_acc"],
                    "blind_freshness_acc": s2_im_unseen["blind_freshness_acc"],
                    "known_sku_freshness_acc": s2_im_unseen["known_sku_freshness_acc"],
                    "joint_acc": s2_im_unseen["joint_acc"],
                    "joint_macro_f1": s2_im_unseen["joint_macro_f1"],
                    "ood_flag_rate_pct": s2_im_unseen["ood_flag_rate_pct"],
                },
                "post_cutoff_unseen_top2_force_1class": {
                    "n_episodes": s2_t2_unseen["n_episodes"],
                    "bread_identity_acc": s2_t2_unseen["bread_identity_acc"],
                    "blind_freshness_acc": s2_t2_unseen["blind_freshness_acc"],
                    "known_sku_freshness_acc": s2_t2_unseen["known_sku_freshness_acc"],
                    "joint_acc": s2_t2_unseen["joint_acc"],
                    "joint_macro_f1": s2_t2_unseen["joint_macro_f1"],
                    "ood_flag_rate_pct": s2_t2_unseen["ood_flag_rate_pct"],
                },
                "pre_cutoff_insample_index_middle_memorization_check": {
                    "n_episodes": s2_im_in["n_episodes"],
                    "joint_acc": s2_im_in["joint_acc"],
                    "joint_macro_f1": s2_im_in["joint_macro_f1"],
                },
            },
            "verdict": (
                "Simulated-2F ONLY (cropped from 4-finger recordings). Strictly separate from real 2-finger hardware. "
                "Unseen post-cutoff Index+Middle accuracy is 32.50% joint / 42.50% SKU / 57.00% blind freshness (n=200, 1 class); "
                "full 6-class uncontaminated Sim-2F is UNKNOWN."
            ),
        },
        {
            "protocol": "E",
            "title": "Real-2F Native 2-Finger Glove Evaluation (Strictly Separate from Simulated-2F)",
            "finger_view": "REAL_2F_HARDWARE_ONLY",
            "scientific_validity": "UNSUPPORTED_NO_6CLASS_REAL_2F_DATA",
            "supported_at_rev": False,
            "n_episodes": int(real2f["n_episodes"]),
            "frozen_gen5_metrics": {
                "bread_identity_acc": real2f["bread_identity_acc"],
                "blind_freshness_acc": real2f["blind_freshness_acc"],
                "known_sku_freshness_acc": real2f["known_sku_freshness_acc"],
                "joint_acc": real2f["joint_acc"],
                "joint_macro_f1": real2f["joint_macro_f1"],
                "ood_flag_rate_pct": real2f["ood_flag_rate_pct"],
            },
            "auxiliary_legacy_391_real2f_probe_non_equivalent": {
                "note": "Auxiliary legacy 7-class paper-bag transfer probe ONLY (0 stale, 0 white_sandwich_bread; NOT 6-class factory bakery evaluation).",
                "n_real_2f_legacy_bread": (aux_leg.get("legacy_bread_fresh_only_probe") or {}).get("n_episodes", 0),
                "legacy_bread_joint_acc": (aux_leg.get("legacy_bread_fresh_only_probe") or {}).get("joint_acc", UNKNOWN),
                "legacy_bread_sku_acc": (aux_leg.get("legacy_bread_fresh_only_probe") or {}).get("bread_identity_acc", UNKNOWN),
                "legacy_bread_blind_freshness_acc": (aux_leg.get("legacy_bread_fresh_only_probe") or {}).get("blind_freshness_acc", UNKNOWN),
                "legacy_fake_foam_ood_caught_pct": (aux_leg.get("legacy_decoy_fake_foam") or {}).get("ood_caught_rate_pct", UNKNOWN),
            },
            "verdict": (
                "UNKNOWN: 0 real 2-finger factory bakery recordings exist in the 151 shift archives at rev f5e872b4. "
                "Simulated-2F (Protocol D) MUST NEVER be reported as Real-2F."
            ),
        },
        {
            "protocol": "F",
            "title": "Cross-Device / Cross-Glove Hardware Generalization",
            "finger_view": "4F_NATIVE",
            "scientific_validity": "UNSUPPORTED_SINGLE_DEVICE_CONCENTRATION",
            "supported_at_rev": False,
            "n_episodes": 0,
            "frozen_gen5_metrics": {
                "bread_identity_acc": UNKNOWN,
                "blind_freshness_acc": UNKNOWN,
                "known_sku_freshness_acc": UNKNOWN,
                "joint_acc": UNKNOWN,
                "joint_macro_f1": UNKNOWN,
            },
            "blocking_evidence": (
                f"{dc['dec29_to_31_shifts_by_device'].get('glove_win_02', 0)}/{dc['dec29_to_31_shift_zip_count']} (100.0%) "
                "of clean Dec 29-31 shifts and 2,106/2,106 (100.0%) of Dec 29-31 GOLD episodes come from ONE device (glove_win_02); "
                "glove_win_01 (71) and glove_win_03 (5) exist only in quarantined Dec 28 data with 0 croissants, and physical "
                "glove serial/UID is untracked."
            ),
            "verdict": "UNKNOWN: requires multi-glove collection across >= 2 distinct physical GEN4 boards on all 6 classes.",
        },
        {
            "protocol": "G",
            "title": "Cross-Operator Generalization (Held-Out Human Operator)",
            "finger_view": "4F_NATIVE",
            "scientific_validity": "UNSUPPORTED_UNTRACKED_OPERATORS",
            "supported_at_rev": False,
            "n_episodes": 0,
            "frozen_gen5_metrics": {
                "bread_identity_acc": UNKNOWN,
                "blind_freshness_acc": UNKNOWN,
                "known_sku_freshness_acc": UNKNOWN,
                "joint_acc": UNKNOWN,
                "joint_macro_f1": UNKNOWN,
            },
            "blocking_evidence": (
                f"operator_id == worker_id == device_id on "
                f"{ws_b1_report['entities']['all_shift_recordings']['operator_id_equals_device_id_count']:,}/"
                f"{ws_b1_report['entities']['all_shift_recordings']['recording_count']:,} (100.0%) recordings; "
                "zero independent human operator pseudonyms are tracked."
            ),
            "verdict": "UNKNOWN: requires distinct human operator pseudonyms logged per shift across >= 2 operators.",
        },
        {
            "protocol": "H",
            "title": "Cross-Bakery / Cross-Site & Multi-Loaf Generalization",
            "finger_view": "4F_NATIVE",
            "scientific_validity": "UNSUPPORTED_SINGLE_SITE_NO_LOAF_ID",
            "supported_at_rev": False,
            "n_episodes": 0,
            "frozen_gen5_metrics": {
                "bread_identity_acc": UNKNOWN,
                "blind_freshness_acc": UNKNOWN,
                "known_sku_freshness_acc": UNKNOWN,
                "joint_acc": UNKNOWN,
                "joint_macro_f1": UNKNOWN,
            },
            "blocking_evidence": (
                "site_id is hardcoded 'bakery_line_a' on 100% of shift recordings; notes and verified_by are empty "
                "on 100%; no physical loaf_id exists."
            ),
            "verdict": "UNKNOWN: requires multi-bakery collection with explicit site_id and physical loaf_id tracking.",
        },
        {
            "protocol": "I",
            "title": "Multi-Touch Voting / Active Exploration / Online Adaptation (Factory 6-Class)",
            "finger_view": "4F_AND_2F",
            "scientific_validity": "UNSUPPORTED_NO_MULTI_TOUCH_LOAF_GROUPS",
            "supported_at_rev": False,
            "n_episodes": 0,
            "frozen_gen5_metrics": {
                "bread_identity_acc": UNKNOWN,
                "blind_freshness_acc": UNKNOWN,
                "known_sku_freshness_acc": UNKNOWN,
                "joint_acc": UNKNOWN,
                "joint_macro_f1": UNKNOWN,
            },
            "blocking_evidence": (
                "Factory shift archives do not record exploration_id or physical loaf_id to group multi-touch sequences "
                "on distinct unseen loaves across all 6 classes (and 5/6 classes are training-contaminated in frozen Gen 5)."
            ),
            "verdict": "UNKNOWN: requires uncontaminated multi-touch exploration sequences grouped by verified physical loaf_id.",
        },
    ]

    return {
        "schema": PROTOCOLS_MATRIX_SCHEMA,
        "generated_at_utc": _utc_now(),
        "hf_revision": hf_revision,
        "frozen_model_sha256": ws_b4_report["frozen_model"]["sha256"],
        "strict_rules_enforced": [
            "Real-2F (Protocol E) and Simulated-2F (Protocol D) are strictly separated and never conflated.",
            "Every protocol or metric unsupported at rev f5e872b4 is reported strictly as UNKNOWN (zero fabricated numbers).",
            "Contaminated in-sample metrics are explicitly labeled and never presented as unseen generalization.",
        ],
        "protocols": protocols,
    }


def render_protocols_a_to_i_markdown(matrix: Mapping[str, Any]) -> str:
    lines = [
        "# PaXini-Grip WS-B4 — Explicit Evaluation Protocols A–I Matrix",
        "",
        f"- **Generated (UTC):** `{matrix['generated_at_utc']}`",
        f"- **HF Dataset Revision:** `{matrix['hf_revision']}`",
        f"- **Frozen Model SHA-256:** `{matrix['frozen_model_sha256']}` (`models/bakery_tacnet_v2.npz`, unmodified)",
        "- **Reporting Policy:** Simulated-2F (**Protocol D**) and Real-2F (**Protocol E**) are strictly separated. Any protocol or metric unsupported by rev `f5e872b4` is marked **`UNKNOWN`**.",
        "",
        "## Protocols A–I Summary Table",
        "",
        "| Protocol | Evaluation Regime | Finger View | Supported at `f5e872b4`? | Frozen Gen 5 Uncontaminated Result | Reference / Baseline Evidence | Scientific Status |",
        "| :---: | :--- | :--- | :---: | :--- | :--- | :--- |",
    ]

    for p in matrix["protocols"]:
        pid = p["protocol"]
        sup = "YES" if p["supported_at_rev"] else "NO"
        fm = p["frozen_gen5_metrics"]
        if pid == "A":
            f_str = (
                f"Not frozen (meta CV: `{fm['claimed_4f_joint_acc']*100:.2f}%` 4F / "
                f"`{fm['claimed_sim2f_top2_joint_acc']*100:.2f}%` Sim-2F; frozen in-sample = `{fm['frozen_in_sample_4f_memorization_acc']*100:.2f}%`)"
            )
            cb = p["confounder_audit_baselines"]
            b_str = (
                f"Timestamp 1-NN `{cb['metadata_timestamp_1nn_6class_acc']*100:.1f}%`, "
                f"Cal ID `{cb['metadata_calibration_id_6class_acc']*100:.1f}%`, "
                f"Zero-load taxels `{cb['resting_baseline_taxel_fz_340_6class_acc']*100:.1f}%`"
            )
        elif pid == "B":
            f_str = "`UNKNOWN` (5/6 holdout classes pre-cutoff contaminated)"
            fb = p["fresh_baseline_train_to_holdout"]
            b_str = (
                f"Fresh masked physics RF: `{fb['physics_36_masked_rf']['joint_acc']*100:.1f}%` joint; "
                f"Zero-load taxels: `{fb['resting_baseline_taxel_fz_340']['joint_acc']*100:.1f}%`"
            )
        elif pid == "C":
            pc = fm["post_cutoff_unseen_1class_slice"]
            f_str = (
                f"Full 4-cls: `UNKNOWN`; 1-cls unseen (`n={pc['n_episodes']}`): "
                f"Joint `{pc['joint_acc']*100:.2f}%`, SKU `{pc['bread_identity_acc']*100:.2f}%`, "
                f"Blind Fr `{pc['blind_freshness_acc']*100:.2f}%`, Known-SKU Fr `{pc['known_sku_freshness_acc']*100:.2f}%`, Macro-F1 `UNKNOWN`"
            )
            fb = p["fresh_baseline_r1_to_r2_4class"]
            b_str = (
                f"Fresh masked physics RF `R1→R2`: `{fb['physics_36_masked_rf']['joint_acc']*100:.1f}%`; "
                f"Zero-load taxels: `{fb['resting_baseline_taxel_fz_340']['joint_acc']*100:.1f}%`"
            )
        elif pid == "D":
            im = fm["post_cutoff_unseen_index_middle_1class"]
            t2 = fm["post_cutoff_unseen_top2_force_1class"]
            f_str = (
                f"Full 6-cls: `UNKNOWN`; 1-cls unseen (`n={im['n_episodes']}`): "
                f"`Index+Middle` Joint `{im['joint_acc']*100:.2f}%` / SKU `{im['bread_identity_acc']*100:.2f}%` / Blind Fr `{im['blind_freshness_acc']*100:.2f}%`; "
                f"`Top-2 Fz` Joint `{t2['joint_acc']*100:.2f}%` / Blind Fr `{t2['blind_freshness_acc']*100:.2f}%`; Macro-F1 `UNKNOWN`"
            )
            b_str = f"Pre-cutoff in-sample `Index+Middle` = `{fm['pre_cutoff_insample_index_middle_memorization_check']['joint_acc']*100:.2f}%` (Sim-2F ONLY)"
        elif pid == "E":
            f_str = "`UNKNOWN` (`n = 0` factory bakery real-2F episodes)"
            ax = p["auxiliary_legacy_391_real2f_probe_non_equivalent"]
            b_str = (
                f"Aux legacy `391.zip` (`n={ax['n_real_2f_legacy_bread']}` fresh-only, non-equivalent): "
                f"Joint `{ax['legacy_bread_joint_acc']*100:.2f}%`, SKU `{ax['legacy_bread_sku_acc']*100:.2f}%`, "
                f"Decoy OOD `{ax['legacy_fake_foam_ood_caught_pct']}%`"
            )
        else:
            f_str = "`UNKNOWN`"
            b_str = p.get("blocking_evidence", "Unsupported at rev f5e872b4")

        lines.append(
            f"| **{pid}** | {p['title']} | `{p['finger_view']}` | `{sup}` | {f_str} | {b_str} | `{p['scientific_validity']}` |"
        )

    lines.extend([
        "",
        "## Protocol Verdicts & Unblocking Collection Requirements",
        "",
    ])
    for p in matrix["protocols"]:
        lines.append(f"- **Protocol {p['protocol']} ({p['title']}):** {p['verdict']}")
    lines.append("")
    return "\n".join(lines) + "\n"

