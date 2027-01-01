#!/usr/bin/env python3
"""Isolated Synthetic Staging Fixture Generator (Workstream B1).

Generates a strictly isolated synthetic staging fixture in a user-specified staging/temp
directory — NEVER inside repo ``data/``, ``models/``, or any real production registry path.

Fixture contents:
  - **42 independent physical bread specimens** across 4 synthetic bakeries
    (``BK_STG1``..``BK_STG4``), covering all 6 bread classes
    (``croissant``, ``soft_bun``, ``white_sandwich_bread`` x ``verified_fresh``/``verified_stale``),
    with 2-3 pinches per specimen.
  - **6 negative-object specimens** (``negative|table``, ``negative|sponge``,
    ``negative|fabric``, ``negative|mouse_pad``, ``negative|laptop``,
    ``negative|finger_on_finger``), with 2-3 pinches per specimen.
  - Valid 91 Hz 4-sensor tactile sequences (``Index-Tip``, ``Middle-Tip``, ``Ring-Tip``,
    ``Little-Tip`` x 85 3-axis taxels) with distinct per-class force, stiffness,
    viscoelastic relaxation, tangential shear, and loading-phase-only micro-crackle
    signatures plus clean complete release.
  - **2 deliberately bad recordings** in the primary shift batch that MUST be quarantined:
      1. Dead channel (``Ring-Tip`` zero-stuck across all frames while peers load).
      2. Incomplete release (active fingertip stays heavily loaded at tail frames).
  - **Duplicate upload batch** (``duplicate_shifts/stg_shift_duplicate_upload.zip``)
    containing re-uploaded identical episodes (both exact same ``episode_id`` and a
    renamed ``episode_id`` carrying identical raw tactile arrays) that MUST deduplicate
    to ``0`` new eligible specimens and an identical dataset fingerprint.

Packaged using ``paxini_grip.hf_sync.pack_shift_archive`` so it matches the exact shift
``.zip`` / episode format consumed by ``paxini_grip`` ingestion and trainers.

Usage:
    .venv/bin/python scripts/clp_staging_fixture.py --out-dir /tmp/paxini_clp_staging
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.dataset_recorder import _atomic_savez_compressed, _atomic_write_text
from paxini_grip.episode_qc import (
    SourceProvenance,
    build_episode_record,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
    evaluate_episode_qc,
    segment_six_phases,
)
from paxini_grip.hf_sync import pack_shift_archive
from paxini_grip.negative_collection import evaluate_negative_episode_qc
from paxini_grip.prospective_admission import (
    BREAD_CLASSES_6,
    REGISTRY_FILENAME,
    StagingIsolationError,
)

FOUR_SENSOR_FINGERS: Tuple[str, ...] = (
    "Index-Tip",
    "Middle-Tip",
    "Ring-Tip",
    "Little-Tip",
)

NEGATIVE_SURFACES_6: Tuple[str, ...] = (
    "negative|table",
    "negative|sponge",
    "negative|fabric",
    "negative|mouse_pad",
    "negative|laptop",
    "negative|finger_on_finger",
)

# 4 synthetic bakeries summing to exactly 42 independent physical bread specimens,
# with all 6 bread classes represented in every single bakery (12 + 18 + 6 + 6 = 42).
BAKERY_SPECIMENS_PER_CLASS: Tuple[Tuple[str, int], ...] = (
    ("BK_STG1", 2),  # 2 x 6 = 12 specimens
    ("BK_STG2", 3),  # 3 x 6 = 18 specimens
    ("BK_STG3", 1),  # 1 x 6 = 6 specimens
    ("BK_STG4", 1),  # 1 x 6 = 6 specimens
)

# Distinct realistic tactile biomechanics profiles per class (91 Hz, 4-sensor x 85 taxels)
_CLASS_PROFILES: Dict[str, Dict[str, float]] = {
    "croissant|verified_fresh": {
        "peak_fz": 2.45,
        "area_mm2": 58.0,
        "peak_kpa": 165.0,
        "shear_ratio": 0.42,
        "crackle_drops": 4.0,
        "crackle_amp": 0.28,
        "relax_decay": 0.08,
        "load_s": 0.34,
        "hold_s": 0.28,
        "release_s": 0.24,
        "active_taxels": 20.0,
        "lsb_peak": 26.0,
    },
    "croissant|verified_stale": {
        "peak_fz": 4.35,
        "area_mm2": 36.0,
        "peak_kpa": 295.0,
        "shear_ratio": 0.26,
        "crackle_drops": 1.0,
        "crackle_amp": 0.08,
        "relax_decay": 0.22,
        "load_s": 0.40,
        "hold_s": 0.34,
        "release_s": 0.34,
        "active_taxels": 13.0,
        "lsb_peak": 44.0,
    },
    "soft_bun|verified_fresh": {
        "peak_fz": 1.75,
        "area_mm2": 86.0,
        "peak_kpa": 92.0,
        "shear_ratio": 0.56,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.05,
        "load_s": 0.30,
        "hold_s": 0.26,
        "release_s": 0.22,
        "active_taxels": 30.0,
        "lsb_peak": 17.0,
    },
    "soft_bun|verified_stale": {
        "peak_fz": 3.70,
        "area_mm2": 44.0,
        "peak_kpa": 245.0,
        "shear_ratio": 0.30,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.24,
        "load_s": 0.38,
        "hold_s": 0.34,
        "release_s": 0.32,
        "active_taxels": 16.0,
        "lsb_peak": 36.0,
    },
    "white_sandwich_bread|verified_fresh": {
        "peak_fz": 1.45,
        "area_mm2": 96.0,
        "peak_kpa": 78.0,
        "shear_ratio": 0.62,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.04,
        "load_s": 0.28,
        "hold_s": 0.25,
        "release_s": 0.20,
        "active_taxels": 34.0,
        "lsb_peak": 15.0,
    },
    "white_sandwich_bread|verified_stale": {
        "peak_fz": 3.35,
        "area_mm2": 50.0,
        "peak_kpa": 225.0,
        "shear_ratio": 0.48,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.20,
        "load_s": 0.36,
        "hold_s": 0.32,
        "release_s": 0.30,
        "active_taxels": 18.0,
        "lsb_peak": 33.0,
    },
    "negative|table": {
        "peak_fz": 7.20,
        "area_mm2": 18.0,
        "peak_kpa": 520.0,
        "shear_ratio": 0.14,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.01,
        "load_s": 0.24,
        "hold_s": 0.30,
        "release_s": 0.18,
        "active_taxels": 8.0,
        "lsb_peak": 78.0,
    },
    "negative|sponge": {
        "peak_fz": 1.15,
        "area_mm2": 102.0,
        "peak_kpa": 60.0,
        "shear_ratio": 0.72,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.12,
        "load_s": 0.36,
        "hold_s": 0.30,
        "release_s": 0.30,
        "active_taxels": 38.0,
        "lsb_peak": 12.0,
    },
    "negative|fabric": {
        "peak_fz": 2.90,
        "area_mm2": 64.0,
        "peak_kpa": 180.0,
        "shear_ratio": 0.68,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.06,
        "load_s": 0.30,
        "hold_s": 0.28,
        "release_s": 0.24,
        "active_taxels": 24.0,
        "lsb_peak": 28.0,
    },
    "negative|mouse_pad": {
        "peak_fz": 4.90,
        "area_mm2": 42.0,
        "peak_kpa": 340.0,
        "shear_ratio": 0.52,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.03,
        "load_s": 0.26,
        "hold_s": 0.30,
        "release_s": 0.22,
        "active_taxels": 15.0,
        "lsb_peak": 52.0,
    },
    "negative|laptop": {
        "peak_fz": 6.60,
        "area_mm2": 20.0,
        "peak_kpa": 480.0,
        "shear_ratio": 0.18,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.01,
        "load_s": 0.24,
        "hold_s": 0.28,
        "release_s": 0.20,
        "active_taxels": 9.0,
        "lsb_peak": 70.0,
    },
    "negative|finger_on_finger": {
        "peak_fz": 2.60,
        "area_mm2": 52.0,
        "peak_kpa": 175.0,
        "shear_ratio": 0.38,
        "crackle_drops": 0.0,
        "crackle_amp": 0.0,
        "relax_decay": 0.09,
        "load_s": 0.30,
        "hold_s": 0.28,
        "release_s": 0.24,
        "active_taxels": 20.0,
        "lsb_peak": 25.0,
    },
}


def _assert_safe_staging_out_dir(out_dir: Path) -> Path:
    """Refuse writing synthetic staging fixtures into repo data/, models/, or a real registry."""
    resolved = out_dir.resolve()
    for forbidden in (REPO_ROOT / "data", REPO_ROOT / "models", REPO_ROOT / "paxini_grip"):
        f_res = forbidden.resolve()
        if resolved == f_res or resolved.is_relative_to(f_res):
            raise StagingIsolationError(
                f"Refusing to generate synthetic staging fixture inside protected repo path {f_res}: {resolved}"
            )
    reg_file = resolved / REGISTRY_FILENAME
    if reg_file.exists():
        for line in reg_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("record_type") == "registry_header" and not bool(rec.get("is_staging", False)):
                raise StagingIsolationError(
                    f"Refusing to write staging fixture into non-staging registry directory: {resolved}"
                )
    return resolved


def synthesize_tactile_episode(
    *,
    class_key: str,
    seed: int,
    hz: float = 91.0,
    fault_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic 91 Hz 4-sensor x 85-taxel tactile episode with full 6-phase envelope.

    ``fault_mode``:
      - ``None``                : valid clean grasp with complete release back to 0 N.
      - ``"dead_channel"``      : ``Ring-Tip`` (channel 2) stuck at exact 0 across all frames.
      - ``"incomplete_release"``: active fingertips stay heavily loaded through tail frames.
    """
    prof = _CLASS_PROFILES[class_key]
    rng = np.random.default_rng(seed)

    n_pre = 16
    n_load = max(16, int(round(prof["load_s"] * hz)))
    n_hold = max(14, int(round(prof["hold_s"] * hz)))
    n_rel = max(14, int(round(prof["release_s"] * hz)))
    n_post = 18

    # Build smooth loading, hold (with viscoelastic relaxation), and release envelope
    t_load = np.linspace(0.0, 1.0, n_load)
    load_env = np.power(t_load, 1.15)

    # Loading-phase-only crust micro-fracture drops (strictly inside 0..peak!)
    n_drops = int(prof["crackle_drops"])
    if n_drops > 0 and prof["crackle_amp"] > 0.0:
        drop_locs = np.linspace(0.32, 0.84, n_drops)
        for loc in drop_locs:
            ci = int(round(loc * (n_load - 1)))
            if 2 <= ci < n_load - 2:
                load_env[ci] = max(0.15, load_env[ci] - prof["crackle_amp"] * 0.55)
                load_env[ci + 1] = max(0.15, load_env[ci + 1] - prof["crackle_amp"] * 0.25)

    hold_t = np.linspace(0.0, 1.0, n_hold)
    hold_env = 1.0 - prof["relax_decay"] * (1.0 - np.exp(-2.8 * hold_t))

    if fault_mode == "incomplete_release":
        # Never releases: stays loaded at ~72% of peak through the end of capture
        rel_env = np.linspace(float(hold_env[-1]), 0.72, n_rel)
        post_env = np.full(n_post, 0.72, dtype=np.float64)
    else:
        rel_t = np.linspace(0.0, 1.0, n_rel)
        rel_env = float(hold_env[-1]) * np.power(1.0 - rel_t, 1.45)
        post_env = np.zeros(n_post, dtype=np.float64)

    env = np.concatenate([np.zeros(n_pre), load_env, hold_env, rel_env, post_env])
    t_len = len(env)
    ts = np.arange(t_len, dtype=np.float64) / hz

    n_fingers = len(FOUR_SENSOR_FINGERS)
    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)

    finger_scales = [1.00, 0.94, 0.72, 0.54]
    specimen_jitter = float(rng.uniform(0.93, 1.07))
    peak_fz_base = prof["peak_fz"] * specimen_jitter
    n_act_base = max(6, min(60, int(round(prof["active_taxels"] * float(rng.uniform(0.9, 1.1))))))

    for fi in range(n_fingers):
        if fault_mode == "dead_channel" and fi == 2:
            # Ring-Tip completely dead (exact 0 across every frame and every taxel)
            continue

        f_scale = finger_scales[fi] * float(rng.uniform(0.95, 1.05))
        fz_curve = np.clip(env * peak_fz_base * f_scale, 0.0, 22.0)
        # Tiny realistic sensor micro-noise on non-dead channels during active phase
        noise_fz = np.where(env > 0.02, rng.normal(0.0, 0.015, size=t_len), 0.0)
        fz = np.clip(fz_curve + noise_fz, 0.0, 22.0).astype(np.float32)

        fx = (prof["shear_ratio"] * 0.80 * fz * float(rng.uniform(0.85, 1.15))).astype(np.float32)
        fy = (prof["shear_ratio"] * 0.45 * fz * float(rng.uniform(-1.0, 1.0))).astype(np.float32)
        wr[:, fi, 0] = fx
        wr[:, fi, 1] = fy
        wr[:, fi, 2] = fz

        # Spatial 85-taxel dome pattern (gaussian-like cluster around finger-specific center)
        center = (18 + fi * 13 + (seed * 7) % 17) % 85
        dists = np.abs(np.arange(85) - center)
        order = np.argsort(dists)
        act_idx = order[:n_act_base]
        spatial_w = np.exp(-0.5 * (np.arange(n_act_base) / max(3.0, n_act_base / 2.6)) ** 2)

        lsb_peak_f = prof["lsb_peak"] * f_scale
        z_mat = np.outer(env, spatial_w * lsb_peak_f)
        z_noise = np.where(env[:, None] > 0.05, rng.integers(-1, 2, size=z_mat.shape), 0)
        z_vals = np.clip(np.rint(z_mat + z_noise), 0, 210).astype(np.int16)
        # Ensure clean zero on pre/post baseline for normal release
        if fault_mode != "incomplete_release":
            z_vals[env < 0.02] = 0

        tax[:, fi, act_idx, 2] = z_vals
        tax[:, fi, act_idx, 0] = np.clip(np.rint(z_vals * prof["shear_ratio"] * 0.5), -150, 150).astype(np.int16)
        tax[:, fi, act_idx, 1] = np.clip(np.rint(z_vals * prof["shear_ratio"] * 0.25), -150, 150).astype(np.int16)

        met[:, fi, 0] = (prof["area_mm2"] * env * f_scale).astype(np.float32)
        met[:, fi, 1] = (prof["peak_kpa"] * env * f_scale).astype(np.float32)
        met[:, fi, 2] = np.hypot(fx, fy).astype(np.float32)

    return ts, tax, wr, met


def _write_episode_to_shift(
    shift_root: Path,
    manifest_episodes: List[Dict[str, Any]],
    *,
    episode_id: str,
    timestamps_s: np.ndarray,
    taxels: np.ndarray,
    wrench: np.ndarray,
    metrics: np.ndarray,
    is_negative: bool,
    canonical_label: str,
    physical_specimen_id: Optional[str],
    bakery_id: Optional[str],
    production_batch_id: str,
    pack_id: Optional[str],
    loaf_id: Optional[str],
    slice_id: Optional[str],
    age_hours: float,
    pinch_index: int,
    session_id: str,
    operator_id: str,
    device_id: str,
    negative_specimen_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Write one staging episode (.npz + _meta.json) in canonical paxini_grip shift format."""
    ep_dir = shift_root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    npz_rel = f"episodes/{episode_id}.npz"
    meta_rel = f"episodes/{episode_id}_meta.json"

    seg = segment_six_phases(timestamps_s, wrench)
    _atomic_savez_compressed(
        shift_root / npz_rel,
        timestamps_s=timestamps_s.astype(np.float64),
        tactile_taxels=taxels.astype(np.int16),
        resultant_wrench=wrench.astype(np.float32),
        contact_metrics=metrics.astype(np.float32),
        phase_labels=seg.phase_labels.astype(np.int8),
    )

    if is_negative:
        qc_res = evaluate_negative_episode_qc(
            negative_label=canonical_label,
            timestamps_s=timestamps_s,
            taxels_seq=taxels,
            wrench_seq=wrench,
            metrics_seq=metrics,
        )
        surface = canonical_label.split("|", 1)[1]
        extra: Dict[str, Any] = {
            "is_staging": True,
            "is_bread": False,
            "is_negative_control": True,
            "negative_label": canonical_label,
            "negative_specimen_id": negative_specimen_id,
            "negative_recording_id": f"{negative_specimen_id}-P{pinch_index:02d}",
            "surface": surface,
            "label_source": "independent_batch_verification",
            "pinch_index": pinch_index,
            "touch_index": pinch_index,
            "exploration_action": "squeeze",
        }
        rec = build_episode_record(
            episode_id=episode_id,
            timestamps_s=timestamps_s,
            taxels_arr=taxels,
            wrench_arr=wrench,
            finger_names=FOUR_SENSOR_FINGERS,
            npz_rel_path=npz_rel,
            device_id=device_id,
            operator_id=operator_id,
            session_id=session_id,
            product_id=canonical_label,
            batch_id=production_batch_id,
            physical_specimen_id=negative_specimen_id,
            ground_truth_label=canonical_label,
            ground_truth_source="independent_batch_verification",
            calibration_version="cal_staging_v1",
            qc_result=qc_res,
            phase_segmentation=seg,
            source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
            original_source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
            source_specimen_id=negative_specimen_id,
            extra=extra,
        )
    else:
        sku, freshness = canonical_label.split("|", 1)
        qc_res = evaluate_episode_qc(
            timestamps_s=timestamps_s,
            taxels_seq=taxels,
            wrench_seq=wrench,
            metrics_seq=metrics,
            ground_truth_label=canonical_label,
            ground_truth_source="independent_batch_verification",
        )
        qr_code = f"BAG={physical_specimen_id}|AGE_H={int(age_hours)}"
        extra = {
            "is_staging": True,
            "is_bread": True,
            "is_negative_control": False,
            "bakery_id": bakery_id,
            "production_batch_id": production_batch_id,
            "pack_id": pack_id,
            "loaf_id": loaf_id,
            "slice_id": slice_id,
            "qr_code": qr_code,
            "storage_duration_hours": age_hours,
            "age_hours": age_hours,
            "pinch_index": pinch_index,
            "touch_index": pinch_index,
            "product_identity": sku,
            "freshness": freshness,
            "verified_condition": freshness,
            "label_source": "independent_batch_verification",
            "exploration_action": "squeeze",
        }
        rec = build_episode_record(
            episode_id=episode_id,
            timestamps_s=timestamps_s,
            taxels_arr=taxels,
            wrench_arr=wrench,
            finger_names=FOUR_SENSOR_FINGERS,
            npz_rel_path=npz_rel,
            device_id=device_id,
            operator_id=operator_id,
            session_id=session_id,
            product_id=sku,
            batch_id=production_batch_id,
            physical_specimen_id=qr_code,
            ground_truth_label=canonical_label,
            ground_truth_source="independent_batch_verification",
            calibration_version="cal_staging_v1",
            qc_result=qc_res,
            phase_segmentation=seg,
            source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
            original_source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
            source_specimen_id=physical_specimen_id,
            extra=extra,
        )

    rec["meta_file"] = meta_rel
    _atomic_write_text(shift_root / meta_rel, json.dumps(rec, indent=2) + "\n")

    raw_sha = compute_raw_tactile_sha256(taxels, wrench)
    active_sha = compute_active_contact_tactile_sha256(taxels, wrench)
    manifest_episodes.append(
        {
            "episode_id": episode_id,
            "npz_file": npz_rel,
            "meta_file": meta_rel,
            "physical_specimen_id": rec["physical_specimen_id"],
            "ground_truth_label": canonical_label,
            "data_quality_status": qc_res.status,
            "source_provenance": SourceProvenance.SYNTHETIC_FIXTURE.value,
            "raw_tactile_sha256": raw_sha,
            "active_contact_tactile_sha256": active_sha,
            "content_sha256": raw_sha,
            "n_frames": int(len(timestamps_s)),
        }
    )
    return rec


def generate_staging_fixture(
    out_dir: Path,
    *,
    seed: int = 20270101,
) -> Dict[str, Any]:
    """Generate the complete isolated synthetic staging fixture and return its summary."""
    dst = _assert_safe_staging_out_dir(Path(out_dir))
    shifts_dir = dst / "shifts" / "2027-01-01"
    dup_shifts_dir = dst / "duplicate_shifts" / "2027-01-02"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    dup_shifts_dir.mkdir(parents=True, exist_ok=True)

    primary_zip = shifts_dir / "stg_shift_01.zip"
    duplicate_zip = dup_shifts_dir / "stg_shift_duplicate_upload.zip"

    bread_specimen_count = 0
    bread_episode_count = 0
    negative_specimen_count = 0
    negative_episode_count = 0
    bad_episode_ids: List[str] = []
    duplicate_source_episodes: List[Tuple[str, Path, Path]] = []

    with tempfile.TemporaryDirectory(prefix="paxini_stg_build_") as td:
        work_primary = Path(td) / "primary"
        work_dup = Path(td) / "duplicate"
        work_primary.mkdir(parents=True, exist_ok=True)
        work_dup.mkdir(parents=True, exist_ok=True)

        primary_manifest_eps: List[Dict[str, Any]] = []
        ep_seq = 0

        # 1. Generate 42 independent physical bread specimens across BK_STG1..4
        for bk_idx, (bakery_code, specs_per_cls) in enumerate(BAKERY_SPECIMENS_PER_CLASS, start=1):
            for cls_idx, joint_cls in enumerate(BREAD_CLASSES_6):
                is_stale = joint_cls.endswith("verified_stale")
                age_h = 24.0 if is_stale else 0.0
                for s_i in range(1, specs_per_cls + 1):
                    bread_specimen_count += 1
                    pack_id = f"BKG{cls_idx + 1:02d}"
                    loaf_id = f"L{s_i:02d}"
                    slice_id = f"P01{'S' if is_stale else 'F'}"
                    bag_id = f"{bakery_code}-{pack_id}-{loaf_id}-{slice_id}"
                    batch_id = f"B_{bakery_code}_0{(s_i % 2) + 1}"
                    n_pinches = 2 if (bread_specimen_count % 2 == 0) else 3

                    for p_idx in range(1, n_pinches + 1):
                        ep_seq += 1
                        ep_id = f"stg_bread_{ep_seq:04d}"
                        ts, tax, wr, met = synthesize_tactile_episode(
                            class_key=joint_cls,
                            seed=seed + ep_seq * 97 + bk_idx * 13 + cls_idx * 7,
                        )
                        _write_episode_to_shift(
                            work_primary,
                            primary_manifest_eps,
                            episode_id=ep_id,
                            timestamps_s=ts,
                            taxels=tax,
                            wrench=wr,
                            metrics=met,
                            is_negative=False,
                            canonical_label=joint_cls,
                            physical_specimen_id=bag_id,
                            bakery_id=bakery_code,
                            production_batch_id=batch_id,
                            pack_id=pack_id,
                            loaf_id=loaf_id,
                            slice_id=slice_id,
                            age_hours=age_h,
                            pinch_index=p_idx,
                            session_id=f"sess_stg_{bakery_code.lower()}",
                            operator_id=f"op_stg{bk_idx:02d}",
                            device_id=f"dev_stg0{(bk_idx % 2) + 1}",
                        )
                        bread_episode_count += 1
                        if len(duplicate_source_episodes) < 6 and p_idx == 1:
                            duplicate_source_episodes.append(
                                (
                                    ep_id,
                                    work_primary / "episodes" / f"{ep_id}.npz",
                                    work_primary / "episodes" / f"{ep_id}_meta.json",
                                )
                            )

        # 2. Generate 6 independent negative-object specimens (2-3 pinches each)
        for neg_idx, neg_label in enumerate(NEGATIVE_SURFACES_6, start=1):
            negative_specimen_count += 1
            surface = neg_label.split("|", 1)[1]
            neg_spec_id = f"NEG-{surface}-stg{neg_idx:02d}"
            n_pinches = 2 if (neg_idx % 2 == 0) else 3
            for p_idx in range(1, n_pinches + 1):
                ep_seq += 1
                ep_id = f"stg_neg_{ep_seq:04d}"
                ts, tax, wr, met = synthesize_tactile_episode(
                    class_key=neg_label,
                    seed=seed + 50000 + ep_seq * 101,
                )
                _write_episode_to_shift(
                    work_primary,
                    primary_manifest_eps,
                    episode_id=ep_id,
                    timestamps_s=ts,
                    taxels=tax,
                    wrench=wr,
                    metrics=met,
                    is_negative=True,
                    canonical_label=neg_label,
                    physical_specimen_id=None,
                    bakery_id=None,
                    production_batch_id=f"B_NEG_STG_{neg_idx:02d}",
                    pack_id=None,
                    loaf_id=None,
                    slice_id=None,
                    age_hours=0.0,
                    pinch_index=p_idx,
                    session_id="sess_stg_negatives",
                    operator_id="op_stg01",
                    device_id="dev_stg01",
                    negative_specimen_id=neg_spec_id,
                )
                negative_episode_count += 1

        # 3. Generate 2 deliberately bad recordings that MUST be quarantined
        for bad_idx, (bad_mode, bad_ep_id, bad_cls) in enumerate(
            [
                ("dead_channel", "stg_bad_dead_channel_0001", "croissant|verified_fresh"),
                ("incomplete_release", "stg_bad_incomplete_release_0002", "soft_bun|verified_stale"),
            ],
            start=1,
        ):
            ts, tax, wr, met = synthesize_tactile_episode(
                class_key=bad_cls,
                seed=seed + 90000 + bad_idx * 17,
                fault_mode=bad_mode,
            )
            _write_episode_to_shift(
                work_primary,
                primary_manifest_eps,
                episode_id=bad_ep_id,
                timestamps_s=ts,
                taxels=tax,
                wrench=wr,
                metrics=met,
                is_negative=False,
                canonical_label=bad_cls,
                physical_specimen_id=f"BK_STG1-BKG99-L0{bad_idx}-P01F",
                bakery_id="BK_STG1",
                production_batch_id="B_BK_STG1_BAD",
                pack_id="BKG99",
                loaf_id=f"L0{bad_idx}",
                slice_id="P01F",
                age_hours=0.0,
                pinch_index=1,
                session_id="sess_stg_bad",
                operator_id="op_stg01",
                device_id="dev_stg01",
            )
            bad_episode_ids.append(bad_ep_id)

        primary_manifest = {
            "schema": "paxini_tactile_dataset_v2",
            "is_staging": True,
            "task": "wearable_bread_qa_staging",
            "finger_names": list(FOUR_SENSOR_FINGERS),
            "n_taxels_per_finger": 85,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "episodes": primary_manifest_eps,
        }
        _atomic_write_text(work_primary / "manifest.json", json.dumps(primary_manifest, indent=2) + "\n")
        pack_shift_archive(
            work_primary,
            primary_zip,
            worker_id="staging_worker_01",
            shift_id="staging-shift-01",
            mode="staging_fixture",
        )

        # 4. Build second "duplicate upload" shift batch (exact ID duplicates + renamed-ID raw-hash duplicates)
        dup_ep_dir = work_dup / "episodes"
        dup_ep_dir.mkdir(parents=True, exist_ok=True)
        dup_manifest_eps: List[Dict[str, Any]] = []
        for idx, (orig_ep_id, npz_p, meta_p) in enumerate(duplicate_source_episodes):
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            if idx < 3:
                # Exact duplicate episode_id + identical raw tactile bytes
                dup_id = orig_ep_id
            else:
                # Re-uploaded under a fresh episode_id with identical raw tactile arrays
                dup_id = f"{orig_ep_id}_reupload"
                meta_obj["episode_id"] = dup_id
            shutil.copy2(npz_p, dup_ep_dir / f"{dup_id}.npz")
            meta_obj["npz_file"] = f"episodes/{dup_id}.npz"
            meta_obj["meta_file"] = f"episodes/{dup_id}_meta.json"
            _atomic_write_text(dup_ep_dir / f"{dup_id}_meta.json", json.dumps(meta_obj, indent=2) + "\n")
            dup_manifest_eps.append(
                {
                    "episode_id": dup_id,
                    "npz_file": f"episodes/{dup_id}.npz",
                    "meta_file": f"episodes/{dup_id}_meta.json",
                    "physical_specimen_id": meta_obj["physical_specimen_id"],
                    "ground_truth_label": meta_obj["ground_truth_label"],
                    "data_quality_status": "GOLD",
                    "source_provenance": SourceProvenance.SYNTHETIC_FIXTURE.value,
                    "raw_tactile_sha256": meta_obj["raw_tactile_sha256"],
                    "active_contact_tactile_sha256": meta_obj.get("active_contact_tactile_sha256", ""),
                    "content_sha256": meta_obj["raw_tactile_sha256"],
                    "n_frames": int(meta_obj["n_frames"]),
                }
            )

        dup_manifest = {
            "schema": "paxini_tactile_dataset_v2",
            "is_staging": True,
            "task": "wearable_bread_qa_staging",
            "finger_names": list(FOUR_SENSOR_FINGERS),
            "n_taxels_per_finger": 85,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "episodes": dup_manifest_eps,
        }
        _atomic_write_text(work_dup / "manifest.json", json.dumps(dup_manifest, indent=2) + "\n")
        pack_shift_archive(
            work_dup,
            duplicate_zip,
            worker_id="staging_worker_01",
            shift_id="staging-shift-duplicate-upload",
            mode="staging_fixture",
        )

    summary: Dict[str, Any] = {
        "schema": "paxini_clp_staging_fixture_v1",
        "is_staging": True,
        "out_dir": str(dst),
        "primary_shifts_dir": str(dst / "shifts"),
        "primary_shift_zip": str(primary_zip),
        "duplicate_shifts_dir": str(dst / "duplicate_shifts"),
        "duplicate_shift_zip": str(duplicate_zip),
        "bakeries": [bk for bk, _ in BAKERY_SPECIMENS_PER_CLASS],
        "bread_classes": list(BREAD_CLASSES_6),
        "negative_classes": list(NEGATIVE_SURFACES_6),
        "bread_physical_specimens": bread_specimen_count,
        "bread_episodes": bread_episode_count,
        "negative_physical_specimens": negative_specimen_count,
        "negative_episodes": negative_episode_count,
        "bad_episodes": bad_episode_ids,
        "duplicate_upload_episodes": len(duplicate_source_episodes),
    }
    _atomic_write_text(dst / "fixture_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Generate an isolated synthetic staging fixture (42 bread specimens across BK_STG1..4, "
            "6 negative specimens, 2 bad quarantined recordings, and a duplicate upload batch)."
        )
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Target staging/temp directory (MUST NOT be inside repo data/, models/, or a real registry).",
    )
    ap.add_argument("--seed", type=int, default=20270101, help="Deterministic RNG seed.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        summary = generate_staging_fixture(args.out_dir, seed=args.seed)
    except (StagingIsolationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("Staging Fixture Generated:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
