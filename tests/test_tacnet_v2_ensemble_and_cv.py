"""Tests for TacNetV2 multi-member ensemble + TTA support and stuck-specimen CV chunking."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict

import numpy as np

from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_JOINT_CLASSES,
    ENSEMBLE_MEMBER_WEIGHT_KEYS,
    SPATIAL_CHANNELS,
    V2_EMBED_DIM,
    V2_PHYS_DIM,
    TacNetV2,
    load_tactile_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_member_weights(n_classes: int = 6, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    shapes = {
        "seq_stem_w": (64, 6, 5), "seq_stem_b": (64,),
        "seq_b1_c1_w": (64, 64, 5), "seq_b1_c1_b": (64,), "seq_b1_c2_w": (64, 64, 5), "seq_b1_c2_b": (64,),
        "seq_b2_c1_w": (64, 64, 5), "seq_b2_c1_b": (64,), "seq_b2_c2_w": (64, 64, 5), "seq_b2_c2_b": (64,),
        "seq_b3_c1_w": (64, 64, 3), "seq_b3_c1_b": (64,), "seq_b3_c2_w": (64, 64, 3), "seq_b3_c2_b": (64,),
        "seq_attn1_w": (32, 64, 1), "seq_attn1_b": (32,), "seq_attn2_w": (1, 32, 1), "seq_attn2_b": (1,),
        "sp_stem_w": (48, SPATIAL_CHANNELS, 5), "sp_stem_b": (48,),
        "sp_b1_c1_w": (48, 48, 5), "sp_b1_c1_b": (48,), "sp_b1_c2_w": (48, 48, 5), "sp_b1_c2_b": (48,),
        "sp_b2_c1_w": (48, 48, 3), "sp_b2_c1_b": (48,), "sp_b2_c2_w": (48, 48, 3), "sp_b2_c2_b": (48,),
        "sp_attn1_w": (24, 48, 1), "sp_attn1_b": (24,), "sp_attn2_w": (1, 24, 1), "sp_attn2_b": (1,),
        "phys_l1_w": (96, V2_PHYS_DIM), "phys_l1_b": (96,), "phys_l2_w": (64, 96), "phys_l2_b": (64,),
        "fuse_l1_w": (128, 64 * 3 + 48 * 3 + 64), "fuse_l1_b": (128,),
        "fuse_l2_w": (V2_EMBED_DIM, 128), "fuse_l2_b": (V2_EMBED_DIM,),
        "head_w": (n_classes, V2_EMBED_DIM), "head_b": (n_classes,),
        "phys_mean": (V2_PHYS_DIM,), "phys_std": (V2_PHYS_DIM,),
        "seq_mean": (6,), "seq_std": (6,),
        "sp_mean": (SPATIAL_CHANNELS,), "sp_std": (SPATIAL_CHANNELS,),
        "temperature": (1,),
        "class_centroids": (n_classes, V2_EMBED_DIM),
        "ood_inv_cov": (V2_EMBED_DIM, V2_EMBED_DIM),
        "ood_threshold": (1,),
    }
    w: Dict[str, np.ndarray] = {}
    for k, sh in shapes.items():
        if k.endswith("_std") or k == "temperature":
            w[k] = np.ones(sh, dtype=np.float32)
        elif k == "ood_inv_cov":
            w[k] = np.eye(V2_EMBED_DIM, dtype=np.float32)
        elif k == "ood_threshold":
            w[k] = np.array([15.0], dtype=np.float32)
        elif k.endswith("_mean"):
            w[k] = np.zeros(sh, dtype=np.float32)
        else:
            w[k] = (rng.standard_normal(sh) * 0.08).astype(np.float32)
    return w


def test_tacnet_v2_ensemble_tta_roundtrip_and_exact_averaging(tmp_path: Path):
    w0 = _make_member_weights(seed=10)
    w1 = _make_member_weights(seed=20)
    w2 = _make_member_weights(seed=30)

    meta_single = {"class_names": list(DEFAULT_BAKERY_JOINT_CLASSES), "model_generation": 8}
    m0 = TacNetV2(weights=w0, meta=meta_single)
    m1 = TacNetV2(weights=w1, meta=meta_single)
    m2 = TacNetV2(weights=w2, meta=meta_single)

    ens_w = dict(w0)
    for k in ENSEMBLE_MEMBER_WEIGHT_KEYS:
        ens_w[f"m1__{k}"] = w1[k]
        ens_w[f"m2__{k}"] = w2[k]
    meta_ens = {**meta_single, "tta_shifts": [-2, 0, 2]}
    ens = TacNetV2(weights=ens_w, meta=meta_ens)

    rng = np.random.default_rng(7)
    xp = rng.standard_normal((V2_PHYS_DIM,)).astype(np.float32)
    xs = rng.standard_normal((6, 64)).astype(np.float32)
    xsp = rng.standard_normal((SPATIAL_CHANNELS, 85)).astype(np.float32)

    lg_ens, probs_ens, z_ens, _, _ = ens.forward(xp, xs, xsp)

    # Verify exact match against manual average of 3 members x 3 TTA shifts
    lg_ref = np.zeros_like(lg_ens, dtype=np.float64)
    z_ref = np.zeros_like(z_ens, dtype=np.float64)
    for m in (m0, m1, m2):
        for sh in (-2, 0, 2):
            lg_i, _, z_i, _, _ = m.forward(xp, np.roll(xs, shift=sh, axis=1), xsp)
            lg_ref += lg_i.astype(np.float64) / 9.0
            z_ref += z_i.astype(np.float64) / 9.0

    assert np.max(np.abs(lg_ens - lg_ref)) < 1e-5
    assert np.max(np.abs(z_ens - z_ref)) < 1e-5
    assert np.isclose(float(probs_ens.sum()), 1.0, atol=1e-5)

    # Save / reload preserves ensemble weights, TTA shifts, fingerprint, and predictions
    saved_npz, _ = ens.save(tmp_path / "ens_v2.npz")
    reloaded = load_tactile_model(saved_npz)
    assert isinstance(reloaded, TacNetV2)
    assert len(reloaded._extra_members) == 2
    assert reloaded.tta_shifts == (-2, 0, 2)
    assert reloaded.backbone_fingerprint() == ens.backbone_fingerprint()
    assert reloaded.backbone_fingerprint() != m0.backbone_fingerprint()
    lg_re, _, z_re, _, _ = reloaded.forward(xp, xs, xsp)
    assert np.max(np.abs(lg_re - lg_ens)) < 1e-6
    assert np.max(np.abs(z_re - z_ens)) < 1e-6


def test_build_cv_groups_preserves_normal_specimens_and_chunks_stuck_p0001():
    spec = importlib.util.spec_from_file_location("train_tacnet_v2", REPO_ROOT / "scripts" / "train_tacnet_v2.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw_groups = (
        ["normal_loaf_A"] * 3
        + ["normal_loaf_B"] * 2
        + ["bakery_line_a-B20270102_CROISSANT_FRESH_PINCH_1-L01-P0001"] * 12
    )
    timestamps = [f"2027-01-02T05:{i:02d}:00Z" for i in range(len(raw_groups))]
    out = mod._build_cv_groups(raw_groups, timestamps, max_per_specimen=8, chunk_size=3)

    # Normal loaves unchanged
    assert list(out[:3]) == ["normal_loaf_A"] * 3
    assert list(out[3:5]) == ["normal_loaf_B"] * 2
    # Stuck P0001 (12 repeats) split chronologically into 4 contiguous 3-touch chunks
    stuck_chunks = list(out[5:])
    assert len(set(stuck_chunks)) == 4
    assert stuck_chunks[0] == stuck_chunks[1] == stuck_chunks[2]
    assert stuck_chunks[3] == stuck_chunks[4] == stuck_chunks[5]
    assert stuck_chunks[0] != stuck_chunks[3]


def test_select_minimal_covering_zips_skips_redundant_cumulative_snapshots(tmp_path: Path):
    import json
    import zipfile

    spec = importlib.util.spec_from_file_location("train_tacnet_v2", REPO_ROOT / "scripts" / "train_tacnet_v2.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _make_zip(name: str, shas):
        zp = tmp_path / name
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("shift/manifest.json", json.dumps({"episodes": [{"raw_tactile_sha256": s} for s in shas]}))
        return zp

    z1 = _make_zip("snap1.zip", ["a", "b"])
    z2 = _make_zip("snap2.zip", ["a", "b", "c", "d"])
    z3 = _make_zip("snap3.zip", ["a", "b", "c"])
    z4 = _make_zip("other_worker.zip", ["e", "f"])

    selected = mod._select_minimal_covering_zips([z1, z2, z3, z4])
    assert selected == sorted([z2, z4])


def test_is_clean_review_recoverable_allows_safe_3f_and_blocks_hard_faults():
    spec = importlib.util.spec_from_file_location("train_tacnet_v2", REPO_ROOT / "scripts" / "train_tacnet_v2.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base = {
        "data_quality_status": "REVIEW",
        "source_provenance": "original_physical",
        "label_provenance": "preassigned_task_schedule",
        "qc_reason_codes": ["degraded_finger_layout:degraded_3_finger", "drift_minor"],
    }
    assert mod._is_clean_review_recoverable(base) is True
    assert mod._is_clean_review_recoverable({**base, "qc_reason_codes": ["degraded_finger_layout:degraded_3_finger", "incomplete_release"]}) is True
    assert mod._is_clean_review_recoverable({**base, "data_quality_status": "REJECTED"}) is False
    assert mod._is_clean_review_recoverable({**base, "qc_reason_codes": ["degraded_finger_layout:degraded_3_finger", "quality_one_finger"]}) is False
    assert mod._is_clean_review_recoverable({**base, "qc_reason_codes": ["drift_moderate"]}) is False
    assert mod._is_clean_review_recoverable({**base, "source_provenance": "synthetic"}) is False
    # Canonical nested dict format returned by upgrade_legacy_record / load_task_samples_from_dataset_dirs
    nested = {
        "data_quality_status": {
            "status": "REVIEW",
            "reason_codes": ["degraded_finger_layout:degraded_3_finger", "drift_minor"],
        },
        "source_provenance": "original_physical",
        "label_source": "preassigned_task_schedule",
    }
    assert mod._is_clean_review_recoverable(nested) is True
    assert mod._is_clean_review_recoverable({**nested, "data_quality_status": {"status": "REVIEW", "reason_codes": ["quality_one_finger"]}}) is False



