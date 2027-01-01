"""Regression tests for immutable source provenance & anti-contamination guards (Section 3).

Covers:
  1. Canonical raw_tactile_sha256 & active_contact_tactile_sha256 deduplication across
     different filenames, episode_ids, newly minted physical_specimen_ids, dtypes,
     zip compression, and replay re-segmentation -> 0 episode inflation, 0 unique specimen
     inflation, 0 train/val/test split overlap.
  2. Fail-closed production training & evaluation eligibility:
     - recorded_replay, synthetic_fixture, derived, augmented, unknown, and missing shift
       provenance are hard-blocked by default (allow_non_physical_provenance=False).
     - Trusted historical legacy base archives (e.g. paper_bag_joint_391.zip) are explicitly
       tagged as original_physical when declared via trusted_legacy_base_dirs / seed_bundles.
     - Explicit staging opt-in (allow_non_physical_provenance=True / --allow-non-physical-staging-ONLY)
       allows non-physical provenance only when explicitly requested.
  3. corrected_label on an original_physical recording:
     - Allowed into production training, preserves original_source_provenance == "original_physical",
       original raw_tactile_sha256, and original physical_specimen_id, never duplicates.
     - corrected_label on a recorded_replay / synthetic_fixture stays hard-blocked.
  4. Worker Mode & VisuoTactileDatasetRecorder replay provenance stamping:
     - Replay mode (controller replay_mode=True, frame.is_replay=True, sink replay_mode=True,
       or recorder replay_mode=True) ALWAYS stamps source_provenance="recorded_replay".
     - End-to-end replay-of-archive simulation prevents specimen inflation (0 inflation, 0 leakage).
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession
from paxini_grip.blind_classifier import merge_and_export_colab_bundle
from paxini_grip.cli import build_parser as build_cli_parser
from paxini_grip.dataset_recorder import (
    VisuoTactileDatasetRecorder,
    correct_episode_label,
    load_correction_audit,
)
from paxini_grip.episode_qc import (
    SourceProvenance,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
    compute_raw_tactile_sha256_from_npz,
    is_production_eligible_provenance,
    resolve_provenance_fields,
)
from paxini_grip.hf_sync import pack_shift_archive
from paxini_grip.validation import (
    GroupLeakageError,
    assert_zero_group_leakage,
    build_strict_group_splits,
)
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_mode import (
    AudioFeedback,
    WorkerDatasetSink,
    WorkerModeController,
)
from scripts.continuous_train import (
    build_parser as build_ct_parser,
    run_continuous_training,
)

FINGERS_2 = ("Ring-Tip", "Little-Tip")


def _make_episode_arrays(
    seed: int,
    *,
    stiff: bool = False,
    n_fingers: int = 2,
    n_pre: int = 8,
    n_contact: int = 36,
    n_post: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 6-phase tactile arrays with distinct pre/contact/post regions."""
    rng = np.random.default_rng(seed)
    t_len = n_pre + n_contact + n_post
    ts = np.arange(t_len, dtype=np.float64) / 91.0
    env = np.zeros(t_len, dtype=np.float64)
    c_rise = max(4, n_contact // 4)
    c_fall = max(4, n_contact // 4)
    c_hold = max(2, n_contact - c_rise - c_fall)
    c_profile = np.concatenate(
        [
            np.linspace(0.45, 1.0, c_rise),
            np.ones(c_hold) + 0.02 * rng.standard_normal(c_hold),
            np.linspace(1.0, 0.45, c_fall),
        ]
    )
    env[n_pre : n_pre + len(c_profile)] = np.clip(c_profile, 0.36, 1.2)

    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)

    peak_fz = (4.4 if stiff else 2.1) + float(rng.uniform(-0.15, 0.15))
    peak_area = 30.0 if stiff else 82.0
    peak_kpa = 290.0 if stiff else 100.0

    for fi in range(n_fingers):
        f_scale = 1.0 + 0.06 * fi + 0.002 * (seed % 53)
        fz = np.clip(env * peak_fz * f_scale, 0.0, 20.0).astype(np.float32)
        wr[:, fi, 2] = fz
        wr[:, fi, 0] = (0.30 if stiff else 0.65) * fz
        wr[:, fi, 1] = 0.12 * fz
        active_start = (seed * 3 + fi * 5) % 45
        n_act = 12 if stiff else 28
        lsb_base = np.rint(np.clip(env * (14.0 if stiff else 9.0), 0.0, 90.0))[:, None]
        noise = rng.integers(0, 4, size=(t_len, n_act))
        tax[:, fi, active_start : active_start + n_act, 2] = np.where(
            env[:, None] > 0.0,
            np.clip(lsb_base + noise, 4, 110),
            0,
        ).astype(np.int16)
        met[:, fi, 0] = (peak_area * env).astype(np.float32)
        met[:, fi, 1] = (peak_kpa * env).astype(np.float32)
        met[:, fi, 2] = np.hypot(wr[:, fi, 0], wr[:, fi, 1]).astype(np.float32)

    return ts, tax, wr, met


def _write_physical_dataset(
    root: Path,
    specimens: list[tuple[str, str, bool, int]],
    *,
    source_provenance: str | SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
    replay_mode: bool = False,
) -> tuple[VisuoTactileDatasetRecorder, list[dict]]:
    rec = VisuoTactileDatasetRecorder(
        root,
        task="worker_batch_ground_truth",
        finger_names=FINGERS_2,
        source_provenance=source_provenance,
        replay_mode=replay_mode,
    )
    saved = []
    for label, sid, stiff, seed in specimens:
        ts, tax, wr, met = _make_episode_arrays(seed, stiff=stiff)
        meta = rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            run_qc=True,
            metadata={
                "object_label": label,
                "ground_truth_label": label,
                "ground_truth_source": "independent_batch_verification",
                "sample_id": sid,
                "physical_specimen_id": sid,
                "batch_id": f"B_ORIG_{seed // 10}",
                "operator_id": f"op_{seed % 3}",
                "device_id": f"dev_{seed % 2}",
                "site_id": "site_a",
                "trust_tier": "GOLD",
            },
        )
        saved.append(meta)
    return rec, saved


# ---------------------------------------------------------------------------
# 1. Canonical Raw Tactile Content Hash & Zero Inflation / Zero Split Leakage
# ---------------------------------------------------------------------------


def test_raw_tactile_sha256_invariance_and_zero_specimen_inflation(tmp_path: Path):
    """Identical raw tactile data under a new filename, episode_id, and physical_specimen_id
    MUST deduplicate with 0 episode inflation, 0 unique specimen inflation, and 0 split overlap.
    """
    ts, tax, wr, met = _make_episode_arrays(101, stiff=False)

    # Canonical hash is invariant to dtype widening, negative zeros, memory layout, and zip compression
    h_base = compute_raw_tactile_sha256(tax, wr)
    wr_neg_zero = wr.astype(np.float64).copy()
    wr_neg_zero[wr_neg_zero == 0.0] = -0.0
    h_widened = compute_raw_tactile_sha256(np.asfortranarray(tax.astype(np.int32)), np.asfortranarray(wr_neg_zero))
    assert h_base == h_widened

    p1 = tmp_path / "alpha.npz"
    p2 = tmp_path / "omega_renamed.npz"
    np.savez(p1, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
    np.savez_compressed(
        p2,
        timestamps_s=ts + 12345.0,
        tactile_taxels=tax.astype(np.float32),
        resultant_wrench=wr_neg_zero,
        contact_metrics=met * 2.0,
    )
    assert compute_raw_tactile_sha256_from_npz(p1) == compute_raw_tactile_sha256_from_npz(p2) == h_base

    # Build base dataset with 6 distinct physical specimens (3 fresh, 3 stale)
    base_specs = [
        ("fresh_soft_bun", "PHYS_FRESH_01", False, 10),
        ("fresh_soft_bun", "PHYS_FRESH_02", False, 11),
        ("fresh_soft_bun", "PHYS_FRESH_03", False, 12),
        ("stale_baguette", "PHYS_STALE_01", True, 20),
        ("stale_baguette", "PHYS_STALE_02", True, 21),
        ("stale_baguette", "PHYS_STALE_03", True, 22),
    ]
    _rec_base, _ = _write_physical_dataset(tmp_path / "ds_base", base_specs)

    # Build a second dataset containing clones of ALL 6 recordings with brand-new filenames,
    # brand-new episode_ids, AND newly minted physical_specimen_ids (B20261225-01-S0001..S0006)
    # — even with spoofed original_physical provenance to prove raw_tactile_sha256 catches them!
    dup_rec = VisuoTactileDatasetRecorder(
        tmp_path / "ds_dups",
        task="worker_batch_ground_truth",
        finger_names=FINGERS_2,
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    for idx, (label, _orig_sid, stiff, seed) in enumerate(base_specs, start=1):
        ts_c, tax_c, wr_c, met_c = _make_episode_arrays(seed, stiff=stiff)
        # Also test re-segmented replay framing on half the duplicates (trimmed pre/post quiet frames)
        if idx % 2 == 0:
            ts_c = ts_c[6:-4]
            tax_c = tax_c[6:-4]
            wr_c = wr_c[6:-4]
            met_c = met_c[6:-4]
        dup_rec.save_episode(
            timestamps_s=ts_c,
            taxels_seq=tax_c,
            wrench_seq=wr_c,
            metrics_seq=met_c,
            episode_id=f"wep_clone_{idx:04d}",
            run_qc=True,
            metadata={
                "object_label": label,
                "ground_truth_label": label,
                "ground_truth_source": "independent_batch_verification",
                "sample_id": f"B20261225-01-S{idx:04d}",
                "physical_specimen_id": f"B20261225-01-S{idx:04d}",
                "trust_tier": "GOLD",
            },
        )

    merged_zip = tmp_path / "merged.zip"
    split_json = tmp_path / "split.json"
    summary = merge_and_export_colab_bundle(
        [tmp_path / "ds_base", tmp_path / "ds_dups"],
        merged_zip,
        benchmark_split_path=split_json,
        test_fraction=0.33,
        seed=42,
        worker_compatibility=WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="unit_test_reviewer",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_raw_tactile_sha256_invariance",
            allowed_specimen_ids=frozenset(
                {s for _, s, _, _ in base_specs} | {f"B20261225-01-S{i:04d}" for i in range(1, 7)}
            ),
        ),
    )

    # Zero episode inflation, zero specimen inflation!
    assert summary["total_episodes"] == 6
    assert summary["unique_physical_specimens"] == 6
    assert summary["skipped_duplicates"] == 6
    dup_reasons = summary["duplicate_reasons"]
    assert dup_reasons.get("raw_tactile_sha256", 0) == 3
    assert dup_reasons.get("active_contact_tactile_sha256", 0) == 3

    with zipfile.ZipFile(merged_zip, "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    eps = man["episodes"]
    assert len(eps) == 6
    assert len({e["physical_specimen_id"] for e in eps}) == 6
    assert len({e["raw_tactile_sha256"] for e in eps}) == 6
    assert all(not e["physical_specimen_id"].startswith("B20261225") for e in eps)

    # Zero train/test overlap on BOTH physical_specimen_id and raw_tactile_sha256
    train_eps = [e for e in eps if e["split"] != "test"]
    test_eps = [e for e in eps if e["split"] == "test"]
    assert train_eps and test_eps
    audit = assert_zero_group_leakage(
        {"train": train_eps, "benchmark": test_eps},
        dimensions=("physical_specimen_id", "raw_tactile_sha256"),
    )
    assert audit["leakage_count"] == 0
    assert "raw_tactile_sha256" in audit["checked_dimensions"]


def test_splitter_hard_assertion_catches_raw_tactile_hash_leakage_across_different_specimens():
    """assert_zero_group_leakage MUST raise GroupLeakageError if identical raw_tactile_sha256
    appears in two splits even when physical_specimen_id differs.
    """
    shared_hash = "a" * 64
    bad_splits = {
        "train": [{"episode_id": "ep_1", "physical_specimen_id": "SPEC_ORIG", "raw_tactile_sha256": shared_hash}],
        "benchmark": [{"episode_id": "ep_2", "physical_specimen_id": "B20261225-01-S0001", "raw_tactile_sha256": shared_hash}],
    }
    with pytest.raises(GroupLeakageError, match="raw_tactile_sha256"):
        assert_zero_group_leakage(bad_splits, dimensions=("physical_specimen_id",))

    # build_strict_group_splits also clusters by raw_tactile_sha256 so duplicates can never split
    items = [
        {"episode_id": f"e{i}", "label": "fresh" if i % 2 == 0 else "stale", "physical_specimen_id": f"S{i}", "raw_tactile_sha256": f"{i:064x}"}
        for i in range(10)
    ]
    # Add an item with a brand-new physical_specimen_id but identical raw_tactile_sha256 to item 0
    items.append(
        {"episode_id": "e_clone", "label": "fresh", "physical_specimen_id": "B20261225-01-S9999", "raw_tactile_sha256": f"{0:064x}"}
    )
    splits, audit = build_strict_group_splits(items, val_fraction=0.2, test_fraction=0.2, seed=42)
    assert audit["leakage_count"] == 0
    assert "raw_tactile_sha256" in audit["checked_dimensions"]


# ---------------------------------------------------------------------------
# 2. Fail-Closed Production Eligibility & Staging Opt-In
# ---------------------------------------------------------------------------


def test_non_physical_and_missing_shift_provenance_hard_blocked_by_default(tmp_path: Path):
    """recorded_replay, synthetic_fixture, derived, augmented, and missing shift provenance
    MUST be hard-blocked in production mode and only admitted with explicit staging opt-in.
    """
    # 1. Valid original_physical base dataset
    _write_physical_dataset(
        tmp_path / "ds_phys",
        [
            ("fresh_soft_bun", "PHYS_1", False, 101),
            ("stale_baguette", "PHYS_2", True, 102),
        ],
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )

    # 2. recorded_replay dataset
    _write_physical_dataset(
        tmp_path / "ds_replay",
        [("fresh_soft_bun", "REP_1", False, 201)],
        source_provenance=SourceProvenance.RECORDED_REPLAY,
    )

    # 3. synthetic_fixture dataset
    _write_physical_dataset(
        tmp_path / "ds_synth",
        [("stale_baguette", "SYN_1", True, 202)],
        source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
    )

    # 4. derived & augmented datasets
    _write_physical_dataset(
        tmp_path / "ds_derived",
        [("fresh_soft_bun", "DER_1", False, 203)],
        source_provenance=SourceProvenance.DERIVED,
    )
    _write_physical_dataset(
        tmp_path / "ds_aug",
        [("stale_baguette", "AUG_1", True, 204)],
        source_provenance=SourceProvenance.AUGMENTED,
    )

    # 5. Shift dataset with missing source_provenance (simulating untrusted/stripped shift upload)
    missing_dir = tmp_path / "shifts" / "20261225_missing_prov"
    _write_physical_dataset(
        missing_dir,
        [("fresh_soft_bun", "MISS_1", False, 205)],
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    # Strip source_provenance & original_source_provenance from both manifest and _meta.json
    man_p = missing_dir / "manifest.json"
    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
    for ep in man_obj["episodes"]:
        ep.pop("source_provenance", None)
        ep.pop("original_source_provenance", None)
        mp = missing_dir / ep["meta_file"]
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.pop("source_provenance", None)
        m.pop("original_source_provenance", None)
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    man_p.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")

    all_dirs = [
        tmp_path / "ds_phys",
        tmp_path / "ds_replay",
        tmp_path / "ds_synth",
        tmp_path / "ds_derived",
        tmp_path / "ds_aug",
        missing_dir,
    ]

    # Production default (allow_non_physical_provenance=False): ONLY the 2 original_physical episodes enter!
    prod_zip = tmp_path / "prod_merged.zip"
    compat_nonphys = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_non_physical_blocked",
        allowed_specimen_ids=frozenset({"PHYS_1", "PHYS_2", "REP_1", "SYN_1", "DER_1", "AUG_1", "MISS_1"}),
    )
    prod_summary = merge_and_export_colab_bundle(all_dirs, prod_zip, worker_compatibility=compat_nonphys)
    assert prod_summary["total_episodes"] == 2
    assert prod_summary["unique_physical_specimens"] == 2
    assert prod_summary["skipped_non_physical"] == 5
    reasons = prod_summary["skipped_provenance_reasons"]
    assert reasons["non_physical_provenance:recorded_replay"] == 1
    assert reasons["non_physical_provenance:synthetic_fixture"] == 1
    assert reasons["non_physical_provenance:derived"] == 1
    assert reasons["non_physical_provenance:augmented"] == 1
    assert reasons["missing_source_provenance"] == 1

    # Explicit staging opt-in (allow_non_physical_provenance=True): all 7 episodes allowed for staging tests
    staging_zip = tmp_path / "staging_merged.zip"
    staging_summary = merge_and_export_colab_bundle(
        all_dirs,
        staging_zip,
        allow_non_physical_provenance=True,
        worker_compatibility=compat_nonphys,
    )
    assert staging_summary["total_episodes"] == 7
    assert staging_summary["skipped_non_physical"] == 0
    assert staging_summary["allow_non_physical_provenance"] is True


def test_legacy_base_archive_accepted_only_when_declared_trusted_seed(tmp_path: Path):
    """Historical v1 base archive (e.g. paper_bag_joint_391.zip) without source_provenance
    is tagged original_physical when declared as trusted_legacy_base_dirs, while an untrusted
    shift archive with missing provenance is hard-blocked.
    """
    # Create a legacy v1 base archive without source_provenance
    legacy_dir = tmp_path / "legacy_base_391"
    ep_dir = legacy_dir / "episodes"
    ep_dir.mkdir(parents=True)
    ts, tax, wr, met = _make_episode_arrays(301, stiff=False)
    np.savez_compressed(ep_dir / "ep_0001.npz", timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
    legacy_meta = {
        "episode_id": "ep_0001",
        "object_label": "fresh_soft_bun",
        "sample_id": "LEGACY_BUN_01",
        "trust_tier": "GOLD",
        "npz_file": "episodes/ep_0001.npz",
        "meta_file": "episodes/ep_0001_meta.json",
    }
    (ep_dir / "ep_0001_meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
    (legacy_dir / "manifest.json").write_text(
        json.dumps({"schema": "paxini_paper_bag_bundle_v1", "episodes": [legacy_meta]}),
        encoding="utf-8",
    )

    # Create an untrusted shift directory that ALSO claims v1 schema & omits source_provenance
    untrusted_shift = tmp_path / "shift_untrusted"
    (untrusted_shift / "episodes").mkdir(parents=True)
    ts2, tax2, wr2, met2 = _make_episode_arrays(302, stiff=True)
    np.savez_compressed(
        untrusted_shift / "episodes" / "ep_0001.npz",
        timestamps_s=ts2,
        tactile_taxels=tax2,
        resultant_wrench=wr2,
        contact_metrics=met2,
    )
    shift_meta_ep = {
        "episode_id": "ep_0001",
        "object_label": "stale_baguette",
        "sample_id": "UNTRUSTED_01",
        "trust_tier": "GOLD",
        "npz_file": "episodes/ep_0001.npz",
        "meta_file": "episodes/ep_0001_meta.json",
    }
    (untrusted_shift / "episodes" / "ep_0001_meta.json").write_text(json.dumps(shift_meta_ep), encoding="utf-8")
    (untrusted_shift / "manifest.json").write_text(
        json.dumps({"schema": "paxini_paper_bag_bundle_v1", "episodes": [shift_meta_ep]}),
        encoding="utf-8",
    )
    (untrusted_shift / "shift_meta.json").write_text(json.dumps({"shift_id": "shift_untrusted"}), encoding="utf-8")

    out_zip = tmp_path / "merged_legacy_and_shift.zip"
    summary = merge_and_export_colab_bundle(
        [legacy_dir, untrusted_shift],
        out_zip,
        trusted_legacy_base_dirs=[legacy_dir],
    )
    assert summary["total_episodes"] == 1
    assert summary["skipped_non_physical"] == 1
    assert summary["skipped_provenance_reasons"] == {"missing_source_provenance": 1}

    with zipfile.ZipFile(out_zip, "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    ep = man["episodes"][0]
    assert ep["physical_specimen_id"] == "LEGACY_BUN_01"
    assert ep["source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert ep["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value


def test_provenance_laundering_blocked():
    """Cannot promote recorded_replay or synthetic_fixture to original_physical."""
    with pytest.raises(ValueError, match="original_physical"):
        resolve_provenance_fields(
            source_provenance="original_physical",
            original_source_provenance="recorded_replay",
        )
    ok, reason = is_production_eligible_provenance(
        {"source_provenance": "corrected_label", "original_source_provenance": "recorded_replay"}
    )
    assert ok is False
    assert "recorded_replay" in reason


# ---------------------------------------------------------------------------
# 3. corrected_label on original_physical Preserves Provenance & Never Duplicates
# ---------------------------------------------------------------------------


def test_corrected_label_preserves_original_physical_provenance_hash_and_specimen(tmp_path: Path):
    """correct-label on an original_physical recording MUST:
    - remain eligible for production training
    - stamp source_provenance="corrected_label" with original_source_provenance="original_physical"
    - preserve original raw_tactile_sha256 and original physical_specimen_id
    - never create duplicate episodes even when pre-correction and post-correction archives are merged.
    """
    ds_dir = tmp_path / "shift_orig"
    _rec, saved = _write_physical_dataset(
        ds_dir,
        [
            ("fresh_soft_bun", "SPEC_CORR_01", False, 401),
            ("stale_baguette", "SPEC_CORR_02", True, 402),
        ],
    )
    ep1_before = saved[0]
    orig_sha = ep1_before["raw_tactile_sha256"]
    assert ep1_before["source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert ep1_before["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert ep1_before["physical_specimen_id"] == "SPEC_CORR_01"

    # Archive snapshot BEFORE correction
    pre_zip = tmp_path / "shift_pre.zip"
    pack_shift_archive(ds_dir, pre_zip, worker_id="w1", shift_id="shift_corr")

    # Apply supervisor label correction in-place
    corr_res = correct_episode_label(
        ds_dir,
        ep1_before["episode_id"],
        "stale_baguette",
        supervisor_id="sup_alice",
        reason="verified_stale_on_cut_test",
    )
    ep_after = corr_res["episode"]
    assert ep_after["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert ep_after["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert ep_after["raw_tactile_sha256"] == orig_sha
    assert ep_after["physical_specimen_id"] == "SPEC_CORR_01"
    assert ep_after["source_specimen_id"] == "SPEC_CORR_01"

    audit = load_correction_audit(ds_dir)
    assert len(audit) == 1
    assert audit[0]["raw_tactile_sha256"] == orig_sha
    assert audit[0]["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert audit[0]["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert audit[0]["physical_specimen_id"] == "SPEC_CORR_01"

    # Unpack pre-correction zip alongside post-correction directory and merge!
    pre_unpacked = tmp_path / "pre_unpacked"
    with zipfile.ZipFile(pre_zip, "r") as zf:
        zf.extractall(pre_unpacked)

    merged_zip = tmp_path / "merged_corrected.zip"
    summary = merge_and_export_colab_bundle(
        [pre_unpacked, ds_dir],
        merged_zip,
        worker_compatibility=WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="unit_test_reviewer",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_corrected_label_preserves_provenance",
            allowed_specimen_ids=frozenset({"SPEC_CORR_01", "SPEC_CORR_02"}),
        ),
    )
    assert summary["total_episodes"] == 2
    assert summary["unique_physical_specimens"] == 2
    assert summary["skipped_duplicates"] == 2
    assert summary["correction_count"] == 1
    assert summary["provenance_counts"]["corrected_label"] == 1
    assert summary["provenance_counts"]["original_physical"] == 1

    with zipfile.ZipFile(merged_zip, "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    by_spec = {e["physical_specimen_id"]: e for e in man["episodes"]}
    c_ep = by_spec["SPEC_CORR_01"]
    assert c_ep["object_label"] == "stale_baguette"
    assert c_ep["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert c_ep["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert c_ep["raw_tactile_sha256"] == orig_sha
    assert c_ep["sample_weight"] == pytest.approx(2.0)

    # Also verify that correcting a recorded_replay episode STILL keeps it blocked from production!
    rep_dir = tmp_path / "shift_replay"
    _rec_r, saved_r = _write_physical_dataset(
        rep_dir,
        [("fresh_soft_bun", "REP_CORR_01", False, 499)],
        source_provenance=SourceProvenance.RECORDED_REPLAY,
    )
    correct_episode_label(rep_dir, saved_r[0]["episode_id"], "stale_baguette", supervisor_id="sup_alice")
    rep_merged = merge_and_export_colab_bundle([rep_dir], tmp_path / "rep_corr_merged.zip")
    assert rep_merged["total_episodes"] == 0
    assert rep_merged["skipped_non_physical"] == 1
    assert "corrected_non_physical_origin:recorded_replay" in rep_merged["skipped_provenance_reasons"]


# ---------------------------------------------------------------------------
# 4. Worker Mode & Recorder Replay Stamping + End-to-End 391/94 Incident Simulation
# ---------------------------------------------------------------------------


def _run_worker_pinch_sequence(
    ctrl: WorkerModeController,
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    *,
    t_offset: float,
    is_replay_frame: bool = False,
    source_specimen_id: str | None = None,
) -> float:
    """Feed one recorded episode's frames through WorkerModeController.process_frame."""
    dt = 1.0 / 91.0
    t = t_offset
    for k in range(len(ts)):
        t += dt
        forces = {
            FINGERS_2[fi]: (float(wr[k, fi, 0]), float(wr[k, fi, 1]), float(wr[k, fi, 2]))
            for fi in range(2)
        }
        dist = {
            FINGERS_2[fi]: [(int(p[0]), int(p[1]), int(p[2])) for p in tax[k, fi]]
            for fi in range(2)
        }
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n=forces,
                distributed_lsb=dist,
                is_replay=is_replay_frame,
                source_specimen_id=source_specimen_id,
            ),
            t,
        )
    # Release & feedback hold quiet frames
    for _ in range(int(2.0 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                is_replay=is_replay_frame,
            ),
            t,
        )
    return t


def test_worker_mode_replay_stamps_recorded_replay_and_blocks_specimen_inflation_end_to_end(tmp_path: Path):
    """Simulates the exact 391/94 -> 409/112 replay incident end-to-end:
    - Base physical dataset has 8 unique specimens (4 fresh, 4 stale) packed as a seed zip.
    - 4 of those episodes are replayed through WorkerModeController (minting B20261225-01-S0001..S0004).
    - Worker Mode stamps source_provenance="recorded_replay" (never original_physical).
    - Continuous training merges seed + replay shift -> 0 episode inflation, 0 unique specimen
      inflation, 0 train/val/benchmark leakage.
    """
    # 1. Create physical seed archive (8 unique physical specimens)
    seed_raw_dir = tmp_path / "seed_raw"
    base_specs = [
        ("fresh_soft_bun", f"ORIG_FRESH_{i:02d}", False, 500 + i) for i in range(1, 5)
    ] + [
        ("stale_baguette", f"ORIG_STALE_{i:02d}", True, 600 + i) for i in range(1, 5)
    ]
    _write_physical_dataset(seed_raw_dir, base_specs)
    seed_zip = tmp_path / "seed_bundle.zip"
    merge_and_export_colab_bundle(
        [seed_raw_dir],
        seed_zip,
        test_fraction=0.25,
        seed=42,
        worker_compatibility=WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="unit_test_reviewer",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_replay_seed_bundle",
            allowed_specimen_ids=frozenset(s for _, s, _, _ in base_specs),
        ),
    )

    # 2. Replay 4 base episodes through Worker Mode (both via replay_mode=True and frame.is_replay=True)
    replay_shift_dir = tmp_path / "replay_shift"
    sink = WorkerDatasetSink(
        replay_shift_dir,
        device_id="mac_studio_replay",
        site_id="lab",
        session_id="20261225_replay",
        run_qc=True,
        replay_mode=True,
    )
    session = BatchCollectionSession(tmp_path / "worker_batch_state", worker_id="mac_studio_replay")
    ctrl = WorkerModeController(
        session,
        audio=AudioFeedback(enabled=False),
        episode_sink=sink,
        replay_mode=True,
    )
    dt = 1.0 / 91.0
    t = 0.0
    ctrl.on_glove_connected(FINGERS_2, now=t)
    for _ in range(int(2.4 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                is_replay=True,
            ),
            t,
        )
    sel = ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=10", now=t)
    assert sel is not None
    for _ in range(int(2.0 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                is_replay=True,
            ),
            t,
        )

    for _lbl, orig_sid, stiff, seed in base_specs[:4]:
        ts, tax, wr, _met = _make_episode_arrays(seed, stiff=stiff)
        t = _run_worker_pinch_sequence(
            ctrl, ts, tax, wr, t_offset=t, is_replay_frame=True, source_specimen_id=orig_sid
        )

    accepted_eps = [e for e in session.episodes() if e.status == "accepted"]
    assert len(accepted_eps) == 4
    # Verify Worker Mode stamped recorded_replay (NEVER original_physical) and preserved source_specimen_id
    for ep_rec in accepted_eps:
        npz_p = Path(ep_rec.data_ref)
        meta_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        assert m["source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
        assert m["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
        assert m["physical_specimen_id"].startswith("B20261225-01-S")
        assert m["source_specimen_id"].startswith("ORIG_FRESH_")
        assert len(m["raw_tactile_sha256"]) == 64

    # Pack replay shift into inbox/shifts/
    inbox = tmp_path / "inbox"
    shift_zip = inbox / "shifts" / "20261225_replay_shift.zip"
    pack_meta = pack_shift_archive(replay_shift_dir, shift_zip, worker_id="mac_studio_replay", shift_id="20261225_replay")
    assert pack_meta["source_provenance_counts"].get("recorded_replay", 0) == 4

    # 3. Run continuous training with seed_zip + replay shift zip in inbox!
    res = run_continuous_training(
        prod_model_path=tmp_path / "models" / "paper_bag_tacnet.npz",
        state_dir=tmp_path / "factory_state",
        inbox_dir=inbox,
        seed_bundles=[seed_zip],
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evolution_log.json",
        report_md_path=tmp_path / "models" / "FACTORY_REPORT.md",
        min_eval_episodes=2,
        min_eval_specimens=2,
        prefer_torch=False,
    )
    # 0 episode inflation (still 8, NOT 12), 0 unique specimen inflation (still 8, NOT 12)!
    ms = res["merge_summary"]
    assert ms["total_episodes"] == 8
    assert ms["unique_physical_specimens"] == 8
    assert res["unique_physical_specimens"] == 8
    assert res["leakage_audit"]["leakage_count"] == 0
    assert (ms["skipped_duplicates"] + ms["skipped_non_physical"]) >= 4


def test_recorder_replay_mode_refuses_original_physical_override(tmp_path: Path):
    """VisuoTactileDatasetRecorder(replay_mode=True) ALWAYS stamps recorded_replay."""
    rec = VisuoTactileDatasetRecorder(
        tmp_path / "rec_replay",
        finger_names=FINGERS_2,
        replay_mode=True,
    )
    ts, tax, wr, met = _make_episode_arrays(777, stiff=False)
    saved = rec.save_episode(
        timestamps_s=ts,
        taxels_seq=tax,
        wrench_seq=wr,
        metrics_seq=met,
        source_provenance="original_physical",
        metadata={"object_label": "fresh_soft_bun", "sample_id": "S_777", "trust_tier": "GOLD"},
    )
    assert saved["source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
    assert saved["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value


def test_cli_staging_opt_in_flags_default_false():
    ct_parser = build_ct_parser()
    a_def = ct_parser.parse_args([])
    assert a_def.allow_non_physical_provenance is False
    a_opt = ct_parser.parse_args(["--allow-non-physical-staging-ONLY"])
    assert a_opt.allow_non_physical_provenance is True

    cli_parser = build_cli_parser()
    e_def = cli_parser.parse_args(["export-colab"])
    assert e_def.allow_non_physical_provenance is False
    e_opt = cli_parser.parse_args(["export-colab", "--allow-non-physical-staging-ONLY"])
    assert e_opt.allow_non_physical_provenance is True


# ---------------------------------------------------------------------------
# 5. Independent Review Regression Tests (Blocking Findings #1-#5 + Nit #6)
# ---------------------------------------------------------------------------


def test_finding1_no_provenance_laundering_via_correct_label_or_authoritative_correction(tmp_path: Path):
    """Blocking Finding #1:
    - resolve_provenance_fields refuses bare corrected_label without explicit original_source_provenance.
    - correct_episode_label on a missing-provenance shift episode NEVER defaults origin to original_physical.
    - _apply_authoritative_correction NEVER lets a correction record overwrite recorded_replay or missing origin.
    """
    from paxini_grip.blind_classifier import _apply_authoritative_correction

    # 1a. resolve_provenance_fields must fail closed on bare corrected_label
    with pytest.raises(ValueError, match="original_source_provenance"):
        resolve_provenance_fields(source_provenance="corrected_label")

    # 1b. correct_episode_label on a missing-provenance shift episode must NOT launder into original_physical
    shift_dir = tmp_path / "shifts" / "20261225_missing_origin"
    _rec, saved = _write_physical_dataset(
        shift_dir,
        [("fresh_soft_bun", "MISS_ORIG_01", False, 801)],
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    # Strip provenance from manifest and _meta.json to simulate untrusted missing-provenance shift
    man_p = shift_dir / "manifest.json"
    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
    for ep in man_obj["episodes"]:
        ep.pop("source_provenance", None)
        ep.pop("original_source_provenance", None)
        mp = shift_dir / ep["meta_file"]
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.pop("source_provenance", None)
        m.pop("original_source_provenance", None)
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    man_p.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")

    res = correct_episode_label(
        shift_dir,
        saved[0]["episode_id"],
        "stale_baguette",
        supervisor_id="sup_bob",
        reason="attempt_correct_missing_provenance",
    )
    assert res["episode"]["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert res["episode"]["original_source_provenance"] is None

    # Merging this corrected missing-provenance shift MUST fail closed (0 episodes admitted!)
    merged = merge_and_export_colab_bundle([shift_dir], tmp_path / "launder_attempt.zip")
    assert merged["total_episodes"] == 0
    assert merged["skipped_non_physical"] == 1
    assert "corrected_non_physical_origin:missing" in merged["skipped_provenance_reasons"]

    # 1c. _apply_authoritative_correction must NEVER let corr overwrite recorded_replay or missing origin
    replay_meta = {
        "episode_id": "ep_0001",
        "source_provenance": "recorded_replay",
        "original_source_provenance": "recorded_replay",
        "physical_specimen_id": "REP_1",
    }
    forged_corr = {
        "action": "correct_label",
        "new_label": "stale_baguette",
        "original_source_provenance": "original_physical",
        "supervisor_id": "sup_x",
        "timestamp_utc": "2026-12-25T20:00:00Z",
    }
    updated_replay = _apply_authoritative_correction(replay_meta, forged_corr)
    assert updated_replay["source_provenance"] == "corrected_label"
    assert updated_replay["original_source_provenance"] == "recorded_replay"

    missing_meta = {"episode_id": "ep_0002", "physical_specimen_id": "MISS_2"}
    updated_missing = _apply_authoritative_correction(missing_meta, forged_corr)
    assert updated_missing["source_provenance"] == "corrected_label"
    assert updated_missing["original_source_provenance"] is None


def test_finding2_eval_gen4_matrix_fails_closed_on_missing_provenance_and_trimmed_replay_leakage(tmp_path: Path):
    """Blocking Finding #2:
    - _load_bundle_episodes must NOT infer trust_legacy_missing=True just from schema=='paxini_paper_bag_bundle_v1'.
    - Must detect trimmed/padded replay duplicates across train/test via active_contact_tactile_sha256
      and raise ValueError by default (fail_on_leakage=True).
    """
    from scripts.eval_gen4_matrix import _load_bundle_episodes

    # 2a. Missing-provenance bundle with paxini_paper_bag_bundle_v1 schema MUST fail closed by default
    ts1, tax1, wr1, met1 = _make_episode_arrays(810, stiff=False)
    missing_zip = tmp_path / "missing_prov_v1.zip"
    with zipfile.ZipFile(missing_zip, "w") as zf:
        np.savez_compressed(tmp_path / "m1.npz", timestamps_s=ts1, tactile_taxels=tax1, resultant_wrench=wr1, contact_metrics=met1)
        zf.write(tmp_path / "m1.npz", arcname="episodes/ep_0001.npz")
        zf.writestr(
            "merged_manifest.json",
            json.dumps({
                "schema": "paxini_paper_bag_bundle_v1",
                "episodes": [{
                    "episode_id": "ep_0001",
                    "object_label": "fresh_soft_bun",
                    "sample_id": "S1",
                    "physical_specimen_id": "S1",
                    "split": "test",
                    "npz_file": "episodes/ep_0001.npz",
                }],
            }),
        )

    recs_default, audit_default = _load_bundle_episodes(missing_zip, split="test")
    assert len(recs_default) == 0
    assert audit_default["skipped_non_physical"] == 1

    # Explicit trust_legacy_bundle=True works ONLY when provenance_enforced is absent/False
    recs_legacy, audit_legacy = _load_bundle_episodes(missing_zip, split="test", trust_legacy_bundle=True)
    assert len(recs_legacy) == 1
    assert audit_legacy["skipped_non_physical"] == 0

    # If provenance_enforced=True is stamped, even trust_legacy_bundle=True still fails closed!
    enforced_missing_zip = tmp_path / "enforced_missing.zip"
    with zipfile.ZipFile(enforced_missing_zip, "w") as zf:
        zf.write(tmp_path / "m1.npz", arcname="episodes/ep_0001.npz")
        zf.writestr(
            "merged_manifest.json",
            json.dumps({
                "schema": "paxini_paper_bag_bundle_v1",
                "provenance_enforced": True,
                "episodes": [{
                    "episode_id": "ep_0001",
                    "object_label": "fresh_soft_bun",
                    "sample_id": "S1",
                    "physical_specimen_id": "S1",
                    "split": "test",
                    "npz_file": "episodes/ep_0001.npz",
                }],
            }),
        )
    recs_enf, audit_enf = _load_bundle_episodes(enforced_missing_zip, split="test", trust_legacy_bundle=True)
    assert len(recs_enf) == 0
    assert audit_enf["skipped_non_physical"] == 1

    # 2b. Trimmed replay of a train episode placed into test with a new specimen_id & spoofed original_physical
    # MUST be caught by active_contact_tactile_sha256 and raise ValueError!
    leaked_zip = tmp_path / "trimmed_replay_leaked.zip"
    np.savez_compressed(tmp_path / "train_orig.npz", timestamps_s=ts1, tactile_taxels=tax1, resultant_wrench=wr1, contact_metrics=met1)
    np.savez_compressed(
        tmp_path / "test_trimmed.npz",
        timestamps_s=ts1[6:-4],
        tactile_taxels=tax1[6:-4],
        resultant_wrench=wr1[6:-4],
        contact_metrics=met1[6:-4],
    )
    with zipfile.ZipFile(leaked_zip, "w") as zf:
        zf.write(tmp_path / "train_orig.npz", arcname="episodes/ep_0001.npz")
        zf.write(tmp_path / "test_trimmed.npz", arcname="episodes/ep_0002.npz")
        zf.writestr(
            "merged_manifest.json",
            json.dumps({
                "schema": "paxini_paper_bag_bundle_v1",
                "provenance_enforced": True,
                "episodes": [
                    {
                        "episode_id": "ep_0001",
                        "object_label": "fresh_soft_bun",
                        "sample_id": "ORIG_SPEC_1",
                        "physical_specimen_id": "ORIG_SPEC_1",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "split": "train",
                        "npz_file": "episodes/ep_0001.npz",
                    },
                    {
                        "episode_id": "ep_0002",
                        "object_label": "fresh_soft_bun",
                        "sample_id": "B20261225-01-S0001",
                        "physical_specimen_id": "B20261225-01-S0001",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "split": "test",
                        "npz_file": "episodes/ep_0002.npz",
                    },
                ],
            }),
        )

    with pytest.raises(ValueError, match="active_contact_hash_leakage_count=1"):
        _load_bundle_episodes(leaked_zip, split="test")


def test_finding3_active_contact_hash_onset_matches_worker_mode_and_downstream_guards(tmp_path: Path):
    """Blocking Finding #3:
    - Initial-touch ramp frames where fz >= 0.35 precedes max(z) >= 4 produce the EXACT same
      active_contact_tactile_sha256 before and after replay through WorkerModeController.
    - continuous_train._load_tensors_from_bundle deduplicates trimmed replays by active_contact_tactile_sha256.
    - validation.assert_zero_group_leakage & build_strict_group_splits enforce active_contact_tactile_sha256.
    """
    from scripts.continuous_train import _load_tensors_from_bundle

    # Construct an episode with 3 ramp frames where fz = 0.50 >= 0.35 but max(z) = 3 (< 4 onset!)
    ts, tax, wr, met = _make_episode_arrays(820, stiff=False, n_pre=8, n_contact=36, n_post=12)
    # Inject sub-onset ramp at frames 5, 6, 7 (fz=0.50 N, taxel z=3 -> is_fingertip_contact(holding=False) is False!)
    for k in (5, 6, 7):
        wr[k, :, 2] = 0.50
        tax[k, :, :10, 2] = 3

    orig_active_sha = compute_active_contact_tactile_sha256(tax, wr)
    assert len(orig_active_sha) == 64

    # Replay this exact episode through WorkerModeController
    replay_dir = tmp_path / "onset_replay_shift"
    sink = WorkerDatasetSink(replay_dir, device_id="dev_r", run_qc=True, replay_mode=True)
    session = BatchCollectionSession(tmp_path / "onset_batch_state", worker_id="dev_r")
    ctrl = WorkerModeController(session, audio=AudioFeedback(enabled=False), episode_sink=sink, replay_mode=True)
    dt = 1.0 / 91.0
    t = 0.0
    ctrl.on_glove_connected(FINGERS_2, now=t)
    for _ in range(int(2.4 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                is_replay=True,
            ),
            t,
        )
    assert ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-09|COND=verified_fresh|TARGET=5", now=t)
    for _ in range(int(2.0 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                is_replay=True,
            ),
            t,
        )
    _run_worker_pinch_sequence(ctrl, ts, tax, wr, t_offset=t, is_replay_frame=True, source_specimen_id="ORIG_RAMP")
    accepted = [e for e in session.episodes() if e.status == "accepted"]
    assert len(accepted) == 1
    with np.load(accepted[0].data_ref) as replayed_npz:
        replayed_active_sha = compute_active_contact_tactile_sha256(
            replayed_npz["tactile_taxels"], replayed_npz["resultant_wrench"]
        )
    # Exact match despite sub-onset fz>=0.35 / max(z)==3 ramp frames being skipped by WorkerModeController!
    assert replayed_active_sha == orig_active_sha

    # Downstream defense-in-depth: _load_tensors_from_bundle deduplicates trimmed clone by active_contact_tactile_sha256
    dup_bundle = tmp_path / "dup_active_bundle.zip"
    np.savez_compressed(tmp_path / "orig_ramp.npz", timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
    with zipfile.ZipFile(dup_bundle, "w") as zf:
        zf.write(tmp_path / "orig_ramp.npz", arcname="episodes/ep_0001.npz")
        zf.write(accepted[0].data_ref, arcname="episodes/ep_0002.npz")
        zf.writestr(
            "merged_manifest.json",
            json.dumps({
                "schema": "paxini_paper_bag_bundle_v1",
                "provenance_enforced": True,
                "episodes": [
                    {
                        "episode_id": "ep_0001",
                        "object_label": "fresh_soft_bun",
                        "sample_id": "SPEC_A",
                        "physical_specimen_id": "SPEC_A",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "split": "train",
                        "npz_file": "episodes/ep_0001.npz",
                    },
                    {
                        "episode_id": "ep_0002",
                        "object_label": "fresh_soft_bun",
                        "sample_id": "SPEC_B_CLONE",
                        "physical_specimen_id": "SPEC_B_CLONE",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "split": "test",
                        "npz_file": "episodes/ep_0002.npz",
                    },
                ],
            }),
        )
    loaded_items, _ = _load_tensors_from_bundle(dup_bundle)
    assert len(loaded_items) == 1
    assert loaded_items[0]["active_contact_tactile_sha256"] == orig_active_sha

    # validation.assert_zero_group_leakage & build_strict_group_splits catch active_contact_tactile_sha256 overlap
    bad_active_splits = {
        "train": [{
            "episode_id": "ep_1",
            "physical_specimen_id": "S_ORIG",
            "raw_tactile_sha256": "1" * 64,
            "active_contact_tactile_sha256": orig_active_sha,
        }],
        "benchmark": [{
            "episode_id": "ep_2",
            "physical_specimen_id": "S_REPLAY",
            "raw_tactile_sha256": "2" * 64,
            "active_contact_tactile_sha256": orig_active_sha,
        }],
    }
    with pytest.raises(GroupLeakageError, match="active_contact_tactile_sha256"):
        assert_zero_group_leakage(bad_active_splits, dimensions=("physical_specimen_id",))


def test_finding4_replay_undo_or_correction_cannot_hijack_original_physical_episode(tmp_path: Path):
    """Blocking Finding #4:
    An undo, invalidation, or label correction recorded in a recorded_replay shift MUST record
    provenance in corrections.jsonl and MUST NEVER hijack, exclude, or relabel the matching
    original_physical episode during merge_and_export_colab_bundle.
    """
    from paxini_grip.dataset_recorder import invalidate_recorded_episode, undo_recorded_episode

    # 1. Physical shift with 2 original_physical episodes
    phys_dir = tmp_path / "shift_physical"
    _rec_p, saved_p = _write_physical_dataset(
        phys_dir,
        [
            ("fresh_soft_bun", "PHYS_PROTECTED_01", False, 840),
            ("stale_baguette", "PHYS_PROTECTED_02", True, 841),
        ],
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )

    # 2. Replay shift with exact clones of the same 2 tactile recordings
    replay_dir = tmp_path / "shift_replay"
    _rec_r, saved_r = _write_physical_dataset(
        replay_dir,
        [
            ("fresh_soft_bun", "B20261225-REP-S0001", False, 840),
            ("stale_baguette", "B20261225-REP-S0002", True, 841),
        ],
        source_provenance=SourceProvenance.RECORDED_REPLAY,
        replay_mode=True,
    )
    # Undo replay episode 1 AND correct/invalidate replay episode 2!
    undo_res = undo_recorded_episode(replay_dir, saved_r[0]["episode_id"], actor="tester", reason="replay_undo")
    assert undo_res["audit"]["raw_tactile_sha256"] == saved_p[0]["raw_tactile_sha256"]
    assert undo_res["audit"]["source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
    assert undo_res["audit"]["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
    assert undo_res["audit"]["physical_specimen_id"] == "B20261225-REP-S0001"

    corr_res = correct_episode_label(
        replay_dir, saved_r[1]["episode_id"], "fresh_soft_bun", supervisor_id="sup_replay", reason="replay_relabel"
    )
    assert corr_res["audit"]["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value

    inv_res = invalidate_recorded_episode(
        replay_dir, saved_r[1]["episode_id"], supervisor_id="sup_replay", reason="replay_invalid"
    )
    assert inv_res["audit"]["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value

    # Merge physical shift + replay shift -> BOTH original_physical episodes MUST survive completely intact!
    merged_zip = tmp_path / "merged_no_hijack.zip"
    summary = merge_and_export_colab_bundle(
        [phys_dir, replay_dir],
        merged_zip,
        worker_compatibility=WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="unit_test_reviewer",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_finding4_replay_no_hijack",
            allowed_specimen_ids=frozenset({"PHYS_PROTECTED_01", "PHYS_PROTECTED_02"}),
        ),
    )
    assert summary["total_episodes"] == 2
    assert summary["unique_physical_specimens"] == 2
    with zipfile.ZipFile(merged_zip, "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    by_spec = {e["physical_specimen_id"]: e for e in man["episodes"]}
    assert set(by_spec.keys()) == {"PHYS_PROTECTED_01", "PHYS_PROTECTED_02"}
    assert by_spec["PHYS_PROTECTED_01"]["object_label"] == "fresh_soft_bun"
    assert by_spec["PHYS_PROTECTED_02"]["object_label"] == "stale_baguette"
    assert by_spec["PHYS_PROTECTED_01"]["source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert by_spec["PHYS_PROTECTED_02"]["source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value


def test_finding5_worker_mode_replay_does_not_mutate_tier1_online_learning(tmp_path: Path):
    """Blocking Finding #5:
    Replaying pinches through WorkerModeController MUST NOT call online_worker.submit_update()
    or mutate worker_online_state.npz by default (allow_replay_online_learning=False).
    """
    from paxini_grip.blind_classifier import AsyncOnlineLearningWorker, OnlineRecursiveAdapter, TacNet91Hz

    backbone = TacNet91Hz.load(Path("models/paper_bag_tacnet.npz"))
    adapter = OnlineRecursiveAdapter(backbone)
    online_state = tmp_path / "worker_online_state.npz"
    online_worker = AsyncOnlineLearningWorker(adapter, state_path=online_state)

    try:
        sink = WorkerDatasetSink(tmp_path / "replay_tier1_shift", device_id="dev_rep", run_qc=True, replay_mode=True)
        session = BatchCollectionSession(tmp_path / "replay_tier1_state", worker_id="dev_rep")
        ctrl = WorkerModeController(
            session,
            audio=AudioFeedback(enabled=False),
            episode_sink=sink,
            online_worker=online_worker,
            replay_mode=True,
        )
        dt = 1.0 / 91.0
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / dt)):
            t += dt
            ctrl.process_frame(
                HardwareFrameSample(
                    timestamp_s=t,
                    forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                    distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                    is_replay=True,
                ),
                t,
            )
        assert ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-11|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / dt)):
            t += dt
            ctrl.process_frame(
                HardwareFrameSample(
                    timestamp_s=t,
                    forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS_2},
                    distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS_2},
                    is_replay=True,
                ),
                t,
            )

        ts, tax, wr, _met = _make_episode_arrays(860, stiff=False)
        t = _run_worker_pinch_sequence(ctrl, ts, tax, wr, t_offset=t, is_replay_frame=True, source_specimen_id="ORIG_860")
        assert online_worker.flush(timeout=5.0)
        assert len([e for e in session.episodes() if e.status == "accepted"]) == 1
        # Replay pinch MUST NOT train Tier-1 online adapter or persist worker_online_state.npz!
        assert adapter.online_updates == 0
        assert not online_state.exists()
    finally:
        online_worker.close(timeout=2.0)


def test_nit6_merge_groups_split_by_physical_specimen_id_when_sample_id_differs(tmp_path: Path):
    """Nit #6: Episodes sharing physical_specimen_id with different sample_id values stay in one split."""
    rec = VisuoTactileDatasetRecorder(
        tmp_path / "ds_nit6",
        finger_names=FINGERS_2,
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    # 4 distinct episodes across 2 physical specimens, where specimen 1 has two different sample_id aliases
    specs = [
        ("fresh_soft_bun", "ALIAS_1A", "PHYS_SHARED_1", False, 870),
        ("fresh_soft_bun", "ALIAS_1B", "PHYS_SHARED_1", False, 871),
        ("fresh_soft_bun", "ALIAS_2A", "PHYS_SHARED_2", False, 872),
        ("fresh_soft_bun", "ALIAS_3A", "PHYS_SHARED_3", False, 873),
    ]
    for label, sid, phys_sid, stiff, seed in specs:
        ts, tax, wr, met = _make_episode_arrays(seed, stiff=stiff)
        rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            run_qc=True,
            metadata={
                "object_label": label,
                "ground_truth_label": label,
                "ground_truth_source": "independent_batch_verification",
                "sample_id": sid,
                "physical_specimen_id": phys_sid,
                "trust_tier": "GOLD",
            },
        )
    out_zip = tmp_path / "nit6_merged.zip"
    summary = merge_and_export_colab_bundle(
        [tmp_path / "ds_nit6"],
        out_zip,
        test_fraction=0.33,
        seed=42,
        worker_compatibility=WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="unit_test_reviewer",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_nit6_merge_groups",
            allowed_specimen_ids=frozenset({"PHYS_SHARED_1", "PHYS_SHARED_2", "PHYS_SHARED_3"}),
        ),
    )
    assert summary["total_episodes"] == 4
    assert summary["unique_physical_specimens"] == 3
    with zipfile.ZipFile(out_zip, "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    shared_splits = {e["split"] for e in man["episodes"] if e["physical_specimen_id"] == "PHYS_SHARED_1"}
    assert len(shared_splits) == 1


def test_repair_cycle2_monotonic_fail_closed_correction_blocks_derived_augmented_replay_and_missing_src(
    tmp_path: Path,
):
    """Repair Cycle 2 regression test:
    - augmented / derived / recorded_replay with original_source_provenance="original_physical"
      MUST NEVER launder into production-eligible corrected_label via correct_episode_label,
      _apply_authoritative_correction, or merge_and_export_colab_bundle.
    - source_provenance=None with original_source_provenance="original_physical"
      MUST NEVER launder into production-eligible corrected_label.
    """
    from paxini_grip.blind_classifier import _apply_authoritative_correction

    # 1. Direct _apply_authoritative_correction checks for non-physical & missing source_provenance
    for bad_src in ("augmented", "derived", "recorded_replay", "synthetic_fixture", "unknown_src"):
        out = _apply_authoritative_correction(
            {
                "episode_id": "ep_bad",
                "source_provenance": bad_src,
                "original_source_provenance": "original_physical",
                "physical_specimen_id": "SPEC_BAD",
            },
            {
                "action": "correct_label",
                "new_label": "stale_baguette",
                "supervisor_id": "sup_rc2",
                "timestamp_utc": "2026-12-25T20:30:00Z",
            },
        )
        assert out["source_provenance"] == "corrected_label"
        assert out["original_source_provenance"] == bad_src
        ok, _ = is_production_eligible_provenance(out)
        assert ok is False

    out_missing_src = _apply_authoritative_correction(
        {
            "episode_id": "ep_missing_src",
            "source_provenance": None,
            "original_source_provenance": "original_physical",
            "physical_specimen_id": "SPEC_MISS",
        },
        {
            "action": "correct_label",
            "new_label": "stale_baguette",
            "supervisor_id": "sup_rc2",
            "timestamp_utc": "2026-12-25T20:30:00Z",
        },
    )
    assert out_missing_src["source_provenance"] == "corrected_label"
    assert out_missing_src["original_source_provenance"] is None
    ok_miss, _ = is_production_eligible_provenance(out_missing_src)
    assert ok_miss is False

    # 2. End-to-end correct_episode_label + merge_and_export_colab_bundle for augmented/derived/recorded_replay
    #    carrying original_source_provenance="original_physical"
    for idx, non_phys in enumerate(("augmented", "derived", "recorded_replay"), start=1):
        ds_dir = tmp_path / f"shift_{non_phys}"
        rec = VisuoTactileDatasetRecorder(
            ds_dir,
            finger_names=FINGERS_2,
            source_provenance=non_phys,
        )
        ts, tax, wr, met = _make_episode_arrays(910 + idx, stiff=False)
        saved = rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            run_qc=True,
            source_provenance=non_phys,
            original_source_provenance="original_physical",
            metadata={
                "object_label": "fresh_soft_bun",
                "ground_truth_label": "fresh_soft_bun",
                "ground_truth_source": "independent_batch_verification",
                "sample_id": f"SPEC_{non_phys.upper()}",
                "physical_specimen_id": f"SPEC_{non_phys.upper()}",
                "trust_tier": "GOLD",
            },
        )
        assert saved["source_provenance"] == non_phys
        assert saved["original_source_provenance"] == "original_physical"

        corr_res = correct_episode_label(
            ds_dir,
            saved["episode_id"],
            "stale_baguette",
            supervisor_id="sup_rc2",
            reason=f"attempt_correct_{non_phys}",
        )
        assert corr_res["episode"]["source_provenance"] == "corrected_label"
        assert corr_res["episode"]["original_source_provenance"] == non_phys

        merged = merge_and_export_colab_bundle([ds_dir], tmp_path / f"merged_{non_phys}.zip")
        assert merged["total_episodes"] == 0
        assert merged["skipped_non_physical"] == 1
        assert f"corrected_non_physical_origin:{non_phys}" in merged["skipped_provenance_reasons"]

    # 3. End-to-end correct_episode_label + merge_and_export_colab_bundle for source_provenance=None
    #    + original_source_provenance="original_physical"
    miss_dir = tmp_path / "shifts" / "shift_missing_src_with_orig_phys"
    _rec_m, saved_m = _write_physical_dataset(
        miss_dir,
        [("fresh_soft_bun", "SPEC_MISS_WITH_ORIG", False, 920)],
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    # Remove ONLY source_provenance while leaving original_source_provenance="original_physical"
    man_p = miss_dir / "manifest.json"
    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
    for ep in man_obj["episodes"]:
        ep.pop("source_provenance", None)
        ep["original_source_provenance"] = "original_physical"
        mp = miss_dir / ep["meta_file"]
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.pop("source_provenance", None)
        m["original_source_provenance"] = "original_physical"
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    man_p.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")

    corr_miss = correct_episode_label(
        miss_dir,
        saved_m[0]["episode_id"],
        "stale_baguette",
        supervisor_id="sup_rc2",
        reason="attempt_correct_missing_src_with_orig_phys",
    )
    assert corr_miss["episode"]["source_provenance"] == "corrected_label"
    assert corr_miss["episode"]["original_source_provenance"] is None

    merged_miss = merge_and_export_colab_bundle([miss_dir], tmp_path / "merged_missing_src_with_orig.zip")
    assert merged_miss["total_episodes"] == 0
    assert merged_miss["skipped_non_physical"] == 1
    assert "corrected_non_physical_origin:missing" in merged_miss["skipped_provenance_reasons"]
