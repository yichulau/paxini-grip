"""Comprehensive unit and E2E tests for Workstream B1: Prospective Training Admission,
Deterministic Partition Policy, Per-Recording Ingestion QC & Isolated Staging Fixture.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from paxini_grip.episode_qc import (
    SourceProvenance,
    build_episode_record,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
    evaluate_episode_qc,
    segment_six_phases,
)
from paxini_grip.hf_sync import pack_shift_archive
from paxini_grip.prospective_admission import (
    BREAD_CLASSES_6,
    HISTORICAL_EXPECTED_COUNTS,
    HISTORICAL_HF_REVISION,
    HISTORICAL_SPLIT_SHA256,
    REGISTRY_FILENAME,
    EligibilityDecision,
    ProspectivePartition,
    RevisionValidationError,
    StagingIsolationError,
    admit_prospective_cohort,
    extract_specimen_identity,
    load_registry_state,
    validate_manifest_revision,
)
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from scripts.clp_staging_fixture import (
    FOUR_SENSOR_FINGERS,
    generate_staging_fixture,
    synthesize_tactile_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_COMMIT_SHA_1 = "1111111111111111111111111111111111111111"
VALID_COMMIT_SHA_2 = "2222222222222222222222222222222222222222"


def _write_physical_episode(
    shift_root: Path,
    *,
    episode_id: str,
    class_key: str = "croissant|verified_fresh",
    seed: int = 100,
    physical_specimen_id: str = "BAG=BK1-BKG01-L01-P01F|AGE_H=0",
    bakery_id: str = "BK1",
    production_batch_id: str = "B_BK1_01",
    pack_id: str = "BKG01",
    loaf_id: str = "L01",
    slice_id: str = "P01F",
    age_hours: float = 0.0,
    pinch_index: int = 1,
    finger_names: tuple[str, ...] = FOUR_SENSOR_FINGERS,
    source_provenance: str | SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
    original_source_provenance: str | SourceProvenance | None = None,
    ground_truth_source: str = "independent_batch_verification",
    fault_mode: str | None = None,
    custom_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    extra_meta: dict | None = None,
) -> tuple[Path, Path, str, str]:
    """Write one real-provenance physical bread episode into a shift directory."""
    ep_dir = shift_root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    if custom_arrays is not None:
        ts, tax, wr, met = custom_arrays
    else:
        ts, tax, wr, met = synthesize_tactile_episode(
            class_key=class_key,
            seed=seed,
            fault_mode=fault_mode,
        )
        if len(finger_names) < tax.shape[1]:
            n_f = len(finger_names)
            tax = np.ascontiguousarray(tax[:, :n_f, :, :])
            wr = np.ascontiguousarray(wr[:, :n_f, :])
            met = np.ascontiguousarray(met[:, :n_f, :])

    npz_rel = f"episodes/{episode_id}.npz"
    meta_rel = f"episodes/{episode_id}_meta.json"
    seg = segment_six_phases(ts, wr)
    np.savez_compressed(
        shift_root / npz_rel,
        timestamps_s=ts.astype(np.float64),
        tactile_taxels=tax.astype(np.int16),
        resultant_wrench=wr.astype(np.float32),
        contact_metrics=met.astype(np.float32),
        phase_labels=seg.phase_labels.astype(np.int8),
    )

    sku, freshness = class_key.split("|", 1) if "|" in class_key else (class_key, "verified_fresh")
    raw_sha = compute_raw_tactile_sha256(tax, wr)
    active_sha = compute_active_contact_tactile_sha256(tax, wr)

    meta: dict = {
        "schema": "paxini_tactile_episode_v2",
        "episode_id": episode_id,
        "timestamp": "2027-01-01T10:00:00.000+00:00",
        "device_id": "dev_factory01",
        "operator_id": "op_factory01",
        "session_id": f"sess_{bakery_id.lower()}",
        "product_id": sku,
        "product_identity": sku,
        "freshness": freshness,
        "verified_condition": freshness,
        "batch_id": production_batch_id,
        "production_batch_id": production_batch_id,
        "bakery_id": bakery_id,
        "pack_id": pack_id,
        "loaf_id": loaf_id,
        "slice_id": slice_id,
        "physical_specimen_id": physical_specimen_id,
        "storage_duration_hours": age_hours,
        "age_hours": age_hours,
        "pinch_index": pinch_index,
        "ground_truth_label": class_key,
        "ground_truth_source": ground_truth_source,
        "label_source": ground_truth_source,
        "finger_names": list(finger_names),
        "n_taxels_per_finger": 85,
        "n_frames": int(len(ts)),
        "npz_file": npz_rel,
        "meta_file": meta_rel,
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "content_sha256": raw_sha,
        "source_provenance": (
            source_provenance.value if isinstance(source_provenance, SourceProvenance) else str(source_provenance)
        ),
        "original_source_provenance": (
            original_source_provenance.value
            if isinstance(original_source_provenance, SourceProvenance)
            else (
                original_source_provenance
                if original_source_provenance is not None
                else (
                    source_provenance.value
                    if isinstance(source_provenance, SourceProvenance)
                    else str(source_provenance)
                )
            )
        ),
        "calibration_and_sensor_health": {
            "calibration_id": "cal_factory_v1",
            "calibration_valid": True,
            "dead_finger_flags": {fn: False for fn in finger_names},
            "sensor_faults": [],
        },
        "data_quality_status": {
            "status": "GOLD",
            "reason_codes": [],
            "training_eligible": True,
        },
    }
    if extra_meta:
        meta.update(extra_meta)

    (shift_root / meta_rel).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return shift_root / npz_rel, shift_root / meta_rel, raw_sha, active_sha


# ---------------------------------------------------------------------------
# 1. Historical Lock Constants, Revision Validation & 440 Holdout Exclusion
# ---------------------------------------------------------------------------


def test_historical_constants_and_revision_validation():
    assert HISTORICAL_HF_REVISION == "f5e872b406ffda029930e7fd7c828658adadd386"
    assert HISTORICAL_SPLIT_SHA256 == "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
    assert HISTORICAL_EXPECTED_COUNTS == {
        "train": 890,
        "independent_val": 475,
        "untouched_final_holdout": 440,
        "embargo": 70,
        "dec28_quarantine": 228,
        "three_finger_quarantine": 136,
    }

    # Floating refs like "main" are ALWAYS rejected (production AND staging)
    for bad_rev in ("main", "MAIN", "master", "HEAD", "latest", "", "f5e872b4", "not-a-sha"):
        with pytest.raises(RevisionValidationError):
            validate_manifest_revision(bad_rev, is_staging=False)
        with pytest.raises((RevisionValidationError, StagingIsolationError)):
            validate_manifest_revision(bad_rev, is_staging=True)

    # Non-staging accepts exact 40-char lowercase hex SHA and rejects staging-*
    assert validate_manifest_revision(VALID_COMMIT_SHA_1, is_staging=False) == VALID_COMMIT_SHA_1
    with pytest.raises(StagingIsolationError):
        validate_manifest_revision("staging-001", is_staging=False)

    # Staging accepts staging-* and rejects non-staging 40-char SHA
    assert validate_manifest_revision("staging-smoke-001", is_staging=True) == "staging-smoke-001"
    with pytest.raises(StagingIsolationError):
        validate_manifest_revision(VALID_COMMIT_SHA_1, is_staging=True)


def test_historical_440_holdout_val_quarantine_cannot_enter_prospective_train(tmp_path: Path):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"

    # Build 6 valid physical episodes across 3 bakeries + 5 episodes that collide with historical splits
    hist_holdout_hashes = []
    hist_val_hashes = []
    hist_embargo_hashes = []
    hist_dec28_hashes = []
    hist_3f_hashes = []

    # Clean prospective episodes (6 specimens across 3 bakeries)
    for idx, bk in enumerate(("BK1", "BK2", "BK3", "BK1", "BK2", "BK3"), start=1):
        cls = BREAD_CLASSES_6[(idx - 1) % len(BREAD_CLASSES_6)]
        _write_physical_episode(
            shifts,
            episode_id=f"prosp_ep_{idx:03d}",
            class_key=cls,
            seed=1000 + idx,
            physical_specimen_id=f"BAG={bk}-BKG01-L0{idx}-P01F|AGE_H=0",
            bakery_id=bk,
            production_batch_id=f"B_{bk}_01",
            pack_id="BKG01",
            loaf_id=f"L0{idx}",
        )

    # Historical colliding episodes (one from each historical protected bucket)
    colliding_specs = [
        ("hist_holdout_ep", "untouched_final_holdout", hist_holdout_hashes, 2001),
        ("hist_val_ep", "independent_val", hist_val_hashes, 2002),
        ("hist_embargo_ep", "embargo", hist_embargo_hashes, 2003),
        ("hist_dec28_ep", "dec28_quarantine", hist_dec28_hashes, 2004),
        ("hist_3f_ep", "3f_quarantine", hist_3f_hashes, 2005),
    ]
    for ep_id, _bucket, target_list, seed in colliding_specs:
        _, _, raw_sha, _ = _write_physical_episode(
            shifts,
            episode_id=ep_id,
            class_key="croissant|verified_fresh",
            seed=seed,
            physical_specimen_id=f"BAG=BK1-BKG90-L{seed}-P01F|AGE_H=0",
            bakery_id="BK1",
            production_batch_id="B_BK1_HIST",
            pack_id="BKG90",
            loaf_id=f"L{seed}",
        )
        target_list.append(raw_sha)

    # Also simulate 440 untouched_final_holdout hashes (1 colliding + 439 additional historical hashes)
    while len(hist_holdout_hashes) < 440:
        hist_holdout_hashes.append(hashlib.sha256(f"holdout_{len(hist_holdout_hashes)}".encode()).hexdigest())

    hist_splits_path = tmp_path / "f5e872b4_splits.json"
    hist_splits_path.write_text(
        json.dumps(
            {
                "hf_revision": HISTORICAL_HF_REVISION,
                "split_sha256": HISTORICAL_SPLIT_SHA256,
                "untouched_final_holdout": hist_holdout_hashes,
                "independent_val": hist_val_hashes,
                "embargo": hist_embargo_hashes,
                "dec28_quarantine": hist_dec28_hashes,
                "3f_quarantine": hist_3f_hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_splits_path,
        is_staging=False,
    )

    m = res.manifest
    admitted_ids = {e["episode_id"] for e in m["admitted_episodes"]}
    for ep_id, _, _, _ in colliding_specs:
        assert ep_id not in admitted_ids

    assert m["total_admitted_episodes"] == 6
    assert m["quarantined_episodes_this_run"] == 5
    assert m["historical_guard"]["historical_excluded_this_run"] == 5
    assert m["historical_guard"]["matches_canonical_historical_split_sha256"] is True

    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}
    assert any(r.startswith("historical_holdout_excluded:untouched_final_holdout") for r in by_ep["hist_holdout_ep"]["reason_codes"])
    assert any(r.startswith("historical_val_excluded:independent_val") for r in by_ep["hist_val_ep"]["reason_codes"])
    assert any(r.startswith("historical_quarantine_excluded:embargo") for r in by_ep["hist_embargo_ep"]["reason_codes"])
    assert any(r.startswith("historical_quarantine_excluded:dec28_quarantine") for r in by_ep["hist_dec28_ep"]["reason_codes"])
    assert any(r.startswith("historical_quarantine_excluded:three_finger_quarantine") for r in by_ep["hist_3f_ep"]["reason_codes"])


# ---------------------------------------------------------------------------
# 2. Specimen Identity Parsing & Zero Cross-Partition Leakage
# ---------------------------------------------------------------------------


def test_bag_qr_specimen_identity_parsing_and_ageing_dedup():
    ident_0 = extract_specimen_identity(
        {"physical_specimen_id": "BAG=BK1-BKG02-L01-P01F|AGE_H=0", "batch_id": "B01"},
        recording_domain="bread",
        episode_id="ep_0",
    )
    ident_24 = extract_specimen_identity(
        {"physical_specimen_id": "BAG=BK1-BKG02-L01-P01F|AGE_H=24", "batch_id": "B01"},
        recording_domain="bread",
        episode_id="ep_24",
    )
    ident_stale_pair = extract_specimen_identity(
        {"physical_specimen_id": "BAG=BK1-BKG02-L01-P01S|AGE_H=48", "batch_id": "B01"},
        recording_domain="bread",
        episode_id="ep_48",
    )

    assert ident_0.bakery_id == "bk1"
    assert ident_0.pack_id == "BKG02"
    assert ident_0.loaf_id == "L01"
    assert ident_0.slice_id == "P01F"
    assert ident_0.age_hours == 0.0
    assert ident_24.age_hours == 24.0
    # Same physical piece at 0h and 24h -> identical physical_specimen_id!
    assert ident_0.physical_specimen_id == ident_24.physical_specimen_id == "bk1-BKG02-L01-P01F"
    # Matched fresh/stale ageing pair P01F & P01S share loaf_group_key and ageing_group_key!
    assert ident_0.loaf_group_key == ident_stale_pair.loaf_group_key == "bk1/BKG02/L01"
    assert ident_0.ageing_group_key == ident_stale_pair.ageing_group_key


def test_zero_leakage_across_bakery_batch_loaf_ageing_pinches_and_derived(tmp_path: Path):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"

    # 4 bakeries, each with 2 batches, matched ageing (AGE_H=0 & AGE_H=24), multiple slices in a loaf,
    # and repeated pinches per specimen
    seq = 0
    for bk_i in range(1, 5):
        bk = f"BK{bk_i}"
        for batch_i in (1, 2):
            batch_id = f"B_{bk}_{batch_i:02d}"
            for slice_tag, age_h, cls in (
                ("P01F", 0.0, "soft_bun|verified_fresh"),
                ("P01F", 24.0, "soft_bun|verified_stale"),   # same physical piece aged 24h!
                ("P02S", 24.0, "soft_bun|verified_stale"),   # sibling slice from same loaf!
            ):
                for pinch in (1, 2):
                    seq += 1
                    _write_physical_episode(
                        shifts,
                        episode_id=f"ep_leak_{seq:04d}",
                        class_key=cls,
                        seed=3000 + seq,
                        physical_specimen_id=f"BAG={bk}-BKG01-L0{batch_i}-{slice_tag}|AGE_H={int(age_h)}",
                        bakery_id=bk,
                        production_batch_id=batch_id,
                        pack_id="BKG01",
                        loaf_id=f"L0{batch_i}",
                        slice_id=slice_tag,
                        age_hours=age_h,
                        pinch_index=pinch,
                        extra_meta={"ageing_group_id": f"AGE_EXP_{bk}_{batch_i}"},
                    )

    # Also add a derived-representation episode referencing an existing recording -> MUST be quarantined
    _write_physical_episode(
        shifts,
        episode_id="ep_derived_view",
        class_key="soft_bun|verified_fresh",
        seed=3999,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
        source_provenance=SourceProvenance.DERIVED,
        original_source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
        extra_meta={"derived_view": "index_middle_pair", "is_new_specimen": False, "source_episode_id": "ep_leak_0001"},
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        is_staging=False,
    )
    m = res.manifest

    # Derived episode quarantined
    assert m["quarantined_episodes_this_run"] == 1
    assert "ep_derived_view" not in {e["episode_id"] for e in m["admitted_episodes"]}

    # True physical specimen count: 4 bakeries * 2 batches * 2 physical pieces (P01F counted ONCE across 0h+24h, plus P02S) = 16!
    assert m["total_eligible_bread_specimens"] == 16
    assert m["total_admitted_episodes"] == 48

    # Zero leakage across every dimension & unseen bakery reserved for LOCKED_FINAL_EVALUATION
    assert m["leakage_audit"]["ok"] is True
    assert m["external_generalisation_check"]["reserved_unseen_bakery_or_batch"] is True
    assert len(m["external_generalisation_check"]["unseen_eval_bakeries"]) >= 1

    # Explicitly assert pairwise disjointness of bakeries, batches, loaves, specimens across partitions
    by_p = {p: [e for e in m["admitted_episodes"] if e["partition"] == p] for p in ("TRAIN", "DEVELOPMENT_VALIDATION", "LOCKED_FINAL_EVALUATION")}
    for field in ("bakery_id", "production_batch_id", "physical_specimen_id"):
        sets = [set(e[field] for e in by_p[p]) for p in by_p]
        assert not (sets[0] & sets[1])
        assert not (sets[0] & sets[2])
        assert not (sets[1] & sets[2])


def test_single_bakery_multi_batch_reserves_unseen_production_batch(tmp_path: Path):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"

    seq = 0
    for batch_i in range(1, 5):
        for loaf_i in (1, 2):
            seq += 1
            _write_physical_episode(
                shifts,
                episode_id=f"ep_b_{seq:03d}",
                class_key=BREAD_CLASSES_6[seq % len(BREAD_CLASSES_6)],
                seed=4000 + seq,
                physical_specimen_id=f"BAG=BK1-BKG0{batch_i}-L0{loaf_i}-P01F|AGE_H=0",
                bakery_id="BK1",
                production_batch_id=f"BATCH_0{batch_i}",
                pack_id=f"BKG0{batch_i}",
                loaf_id=f"L0{loaf_i}",
            )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        is_staging=False,
    )
    m = res.manifest
    assert m["partition_policy"]["bread_grouping_granularity"] == "production_batch"
    assert m["external_generalisation_check"]["reserved_unseen_bakery_or_batch"] is True
    assert len(m["external_generalisation_check"]["unseen_eval_batches"]) >= 1
    assert m["leakage_audit"]["ok"] is True


# ---------------------------------------------------------------------------
# 3. Deterministic Partition Stability & Immutability Across Cohorts
# ---------------------------------------------------------------------------


def test_deterministic_partition_stability_and_immutability_across_reruns(tmp_path: Path):
    fx_dir = tmp_path / "fixture"
    generate_staging_fixture(fx_dir, seed=777)

    # Two independent fresh registries MUST produce identical partitions & identical fingerprint
    res_a = admit_prospective_cohort(
        shifts_dir=fx_dir / "shifts",
        hf_revision="staging-det-001",
        registry_dir=tmp_path / "reg_a",
        is_staging=True,
    )
    res_b = admit_prospective_cohort(
        shifts_dir=fx_dir / "shifts",
        hf_revision="staging-det-001",
        registry_dir=tmp_path / "reg_b",
        is_staging=True,
    )
    assert res_a.manifest["dataset_fingerprint"] == res_b.manifest["dataset_fingerprint"]
    map_a = {e["episode_id"]: e["partition"] for e in res_a.manifest["admitted_episodes"]}
    map_b = {e["episode_id"]: e["partition"] for e in res_b.manifest["admitted_episodes"]}
    assert map_a == map_b

    # Now add a Cohort 2 with a new bakery BK_STG5 AND a new pinch for existing BK_STG4:
    # Existing group partitions MUST remain 100% immutable!
    cohort2 = tmp_path / "cohort2"
    _write_physical_episode(
        cohort2,
        episode_id="stg_c2_new_bakery_01",
        class_key="croissant|verified_fresh",
        seed=8881,
        physical_specimen_id="BAG=BK_STG5-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK_STG5",
        production_batch_id="B_BK_STG5_01",
        source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
        extra_meta={"is_staging": True},
    )
    _write_physical_episode(
        cohort2,
        episode_id="stg_c2_existing_bk4_pinch",
        class_key="soft_bun|verified_fresh",
        seed=8882,
        physical_specimen_id="BAG=BK_STG4-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK_STG4",
        production_batch_id="B_BK_STG4_01",
        pinch_index=4,
        source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
        extra_meta={"is_staging": True},
    )

    res_a2 = admit_prospective_cohort(
        shifts_dir=cohort2,
        hf_revision="staging-det-002",
        registry_dir=tmp_path / "reg_a",
        is_staging=True,
    )
    map_a2 = {e["episode_id"]: e["partition"] for e in res_a2.manifest["admitted_episodes"]}
    for ep_id, old_part in map_a.items():
        assert map_a2[ep_id] == old_part

    # The new pinch for BK_STG4 MUST inherit BK_STG4's locked partition
    bk4_locked = next(
        e["partition"] for e in res_a.manifest["admitted_episodes"] if e["bakery_id"] == "bk_stg4"
    )
    assert map_a2["stg_c2_existing_bk4_pinch"] == bk4_locked


# ---------------------------------------------------------------------------
# 4. Duplicate Upload Idempotency (Exact + Active-Contact Core Duplicates)
# ---------------------------------------------------------------------------


def test_duplicate_upload_produces_identical_fingerprint_and_zero_new_specimens(tmp_path: Path):
    fx_dir = tmp_path / "fixture"
    reg_dir = tmp_path / "registry"
    generate_staging_fixture(fx_dir, seed=999)

    r1 = admit_prospective_cohort(
        shifts_dir=fx_dir / "shifts",
        hf_revision="staging-dup-001",
        registry_dir=reg_dir,
        is_staging=True,
    )
    assert r1.manifest["new_eligible_bread_specimens"] == 42
    assert r1.manifest["new_eligible_negative_specimens"] == 6
    assert r1.manifest["new_eligible_specimens"] == 48
    assert r1.manifest["quarantined_episodes_this_run"] == 2

    # Re-run on the duplicate upload batch -> identical fingerprint & 0 new specimens
    r2 = admit_prospective_cohort(
        shifts_dir=fx_dir / "duplicate_shifts",
        hf_revision="staging-dup-002",
        registry_dir=reg_dir,
        is_staging=True,
    )
    assert r2.manifest["dataset_fingerprint"] == r1.manifest["dataset_fingerprint"]
    assert r2.manifest["new_eligible_specimens"] == 0
    assert r2.manifest["new_admitted_episodes"] == 0
    assert r2.manifest["duplicate_skipped_episodes"] == 6
    assert all(d["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value for d in r2.decisions_this_run)

    # Also test active-contact core duplicate (extra silent pre/post zero frames around identical pinch)
    with zipfile.ZipFile(fx_dir / "shifts" / "2027-01-01" / "stg_shift_01.zip", "r") as zf:
        ep_npz_bytes = zf.read("episodes/stg_bread_0001.npz")
    with np.load(Path(tmp_path / "tmp_ep.npz").write_bytes(ep_npz_bytes) and (tmp_path / "tmp_ep.npz")) as d:
        ts_o = d["timestamps_s"]
        tax_o = d["tactile_taxels"]
        wr_o = d["resultant_wrench"]
        met_o = d["contact_metrics"]

    # Pad 5 zero frames before and after -> raw_tactile_sha256 changes, active_contact_tactile_sha256 stays IDENTICAL!
    pad_n = 5
    tax_pad = np.concatenate(
        [np.zeros((pad_n, *tax_o.shape[1:]), dtype=tax_o.dtype), tax_o, np.zeros((pad_n, *tax_o.shape[1:]), dtype=tax_o.dtype)],
        axis=0,
    )
    wr_pad = np.concatenate(
        [np.zeros((pad_n, *wr_o.shape[1:]), dtype=wr_o.dtype), wr_o, np.zeros((pad_n, *wr_o.shape[1:]), dtype=wr_o.dtype)],
        axis=0,
    )
    met_pad = np.concatenate(
        [np.zeros((pad_n, *met_o.shape[1:]), dtype=met_o.dtype), met_o, np.zeros((pad_n, *met_o.shape[1:]), dtype=met_o.dtype)],
        axis=0,
    )
    ts_pad = np.arange(len(tax_pad), dtype=np.float64) / 91.0
    assert compute_raw_tactile_sha256(tax_pad, wr_pad) != compute_raw_tactile_sha256(tax_o, wr_o)
    assert compute_active_contact_tactile_sha256(tax_pad, wr_pad) == compute_active_contact_tactile_sha256(tax_o, wr_o)

    reseg_dir = tmp_path / "resegmented_dup"
    _write_physical_episode(
        reseg_dir,
        episode_id="stg_resegmented_clone",
        class_key="croissant|verified_fresh",
        physical_specimen_id="BAG=BK_STG1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK_STG1",
        production_batch_id="B_BK_STG1_01",
        source_provenance=SourceProvenance.SYNTHETIC_FIXTURE,
        custom_arrays=(ts_pad, tax_pad, wr_pad, met_pad),
        extra_meta={"is_staging": True},
    )
    r3 = admit_prospective_cohort(
        shifts_dir=reseg_dir,
        hf_revision="staging-dup-003",
        registry_dir=reg_dir,
        is_staging=True,
    )
    assert r3.manifest["dataset_fingerprint"] == r1.manifest["dataset_fingerprint"]
    assert r3.manifest["new_eligible_specimens"] == 0
    assert r3.manifest["duplicate_skipped_episodes"] == 1
    assert "duplicate_active_contact_tactile_sha256" in r3.decisions_this_run[0]["reason_codes"]


# ---------------------------------------------------------------------------
# 5. Per-Recording QC Fault Quarantine & Native 2F Allowance
# ---------------------------------------------------------------------------


def test_qc_quarantines_dead_channel_flatline_drift_incomplete_release_pred_gt_and_bad_layout(tmp_path: Path):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"

    # 1. Valid 4F episode -> ADMITTED
    _write_physical_episode(
        shifts,
        episode_id="ep_valid_4f",
        class_key="croissant|verified_fresh",
        seed=5001,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
    )

    # 2. Valid explicit native 2F episode -> ADMITTED
    _write_physical_episode(
        shifts,
        episode_id="ep_valid_native_2f",
        class_key="soft_bun|verified_fresh",
        seed=5002,
        physical_specimen_id="BAG=BK2-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK2",
        production_batch_id="B_BK2_01",
        finger_names=("Thumb-Tip", "Index-Tip"),
        extra_meta={"genuine_two_finger": True},
    )

    # 3. Dead channel (Ring-Tip zero-stuck) -> QUARANTINED
    _write_physical_episode(
        shifts,
        episode_id="ep_dead_channel",
        seed=5003,
        physical_specimen_id="BAG=BK1-BKG02-L01-P01F|AGE_H=0",
        fault_mode="dead_channel",
    )

    # 4. Incomplete release -> QUARANTINED
    _write_physical_episode(
        shifts,
        episode_id="ep_incomplete_release",
        seed=5004,
        physical_specimen_id="BAG=BK1-BKG02-L02-P01F|AGE_H=0",
        fault_mode="incomplete_release",
    )

    # 5. Flatline non-zero channel -> QUARANTINED
    ts_f, tax_f, wr_f, met_f = synthesize_tactile_episode(class_key="soft_bun|verified_stale", seed=5005)
    wr_f[:, 3, :] = np.array([0.05, 0.02, 0.25], dtype=np.float32)
    tax_f[:, 3, :, :] = 0
    tax_f[:, 3, :4, 2] = 6
    _write_physical_episode(
        shifts,
        episode_id="ep_flatline",
        physical_specimen_id="BAG=BK1-BKG02-L03-P01F|AGE_H=0",
        custom_arrays=(ts_f, tax_f, wr_f, met_f),
    )

    # 6. Sensor baseline drift (> 0.45 N resting baseline) -> QUARANTINED
    ts_d, tax_d, wr_d, met_d = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_fresh", seed=5006)
    wr_d[:, 0, 2] += 0.90
    _write_physical_episode(
        shifts,
        episode_id="ep_sensor_drift",
        physical_specimen_id="BAG=BK1-BKG02-L04-P01F|AGE_H=0",
        custom_arrays=(ts_d, tax_d, wr_d, met_d),
    )

    # 7. Prediction used as ground truth -> QUARANTINED
    _write_physical_episode(
        shifts,
        episode_id="ep_pred_as_gt",
        seed=5007,
        physical_specimen_id="BAG=BK1-BKG02-L05-P01F|AGE_H=0",
        ground_truth_source="model_prediction",
    )

    # 8. Broken 3-sensor layout -> QUARANTINED
    _write_physical_episode(
        shifts,
        episode_id="ep_three_sensor",
        seed=5008,
        physical_specimen_id="BAG=BK1-BKG02-L06-P01F|AGE_H=0",
        finger_names=("Index-Tip", "Middle-Tip", "Little-Tip"),
    )

    # 9. 2-sensor WITHOUT explicit native 2F metadata -> QUARANTINED
    _write_physical_episode(
        shifts,
        episode_id="ep_unmarked_2f",
        seed=5009,
        physical_specimen_id="BAG=BK1-BKG02-L07-P01F|AGE_H=0",
        finger_names=("Thumb-Tip", "Index-Tip"),
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        is_staging=False,
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    assert by_ep["ep_valid_4f"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )
    assert by_ep["ep_valid_native_2f"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )

    assert by_ep["ep_dead_channel"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "dead_channel_zero_stuck:Ring-Tip" in by_ep["ep_dead_channel"]["reason_codes"]

    assert by_ep["ep_incomplete_release"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "qc:incomplete_release" in by_ep["ep_incomplete_release"]["reason_codes"]

    assert by_ep["ep_flatline"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "flatline_channel:Little-Tip" in by_ep["ep_flatline"]["reason_codes"]

    assert by_ep["ep_sensor_drift"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert any(
        r.startswith("sensor_drift_") or r == "qc:invalid_calibration"
        for r in by_ep["ep_sensor_drift"]["reason_codes"]
    )

    assert by_ep["ep_pred_as_gt"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert any(r.startswith("prediction_as_ground_truth_rejected") for r in by_ep["ep_pred_as_gt"]["reason_codes"])

    assert by_ep["ep_three_sensor"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "unsupported_sensor_count:3" in by_ep["ep_three_sensor"]["reason_codes"]

    assert by_ep["ep_unmarked_2f"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "two_sensor_missing_explicit_native_2f_metadata" in by_ep["ep_unmarked_2f"]["reason_codes"]


# ---------------------------------------------------------------------------
# 6. Staging Isolation & CLI E2E
# ---------------------------------------------------------------------------


def test_staging_fixture_cannot_mix_into_non_staging_registry(tmp_path: Path):
    fx_dir = tmp_path / "staging_fixture"
    generate_staging_fixture(fx_dir, seed=4242)

    # 1. Attempting to ingest staging fixture into non-staging run MUST raise StagingIsolationError
    prod_reg = tmp_path / "prod_registry"
    with pytest.raises(StagingIsolationError):
        admit_prospective_cohort(
            shifts_dir=fx_dir / "shifts",
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=prod_reg,
            is_staging=False,
        )
    # Registry must remain uncreated / uncontaminated
    assert not (prod_reg / REGISTRY_FILENAME).exists()

    # 2. Initialize real non-staging registry with one real physical episode, then try --staging against it
    real_shifts = tmp_path / "real_shifts"
    _write_physical_episode(real_shifts, episode_id="real_ep_01", seed=6001)
    admit_prospective_cohort(
        shifts_dir=real_shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=prod_reg,
        is_staging=False,
    )
    with pytest.raises(StagingIsolationError):
        admit_prospective_cohort(
            shifts_dir=fx_dir / "shifts",
            hf_revision="staging-mix-attempt",
            registry_dir=prod_reg,
            is_staging=True,
        )

    # 3. Initialize staging registry, then try non-staging run against it -> StagingIsolationError
    stg_reg = tmp_path / "stg_registry"
    admit_prospective_cohort(
        shifts_dir=fx_dir / "shifts",
        hf_revision="staging-ok-001",
        registry_dir=stg_reg,
        is_staging=True,
    )
    with pytest.raises(StagingIsolationError):
        admit_prospective_cohort(
            shifts_dir=real_shifts,
            hf_revision=VALID_COMMIT_SHA_2,
            registry_dir=stg_reg,
            is_staging=False,
        )

    # 4. Staging fixture generator refuses repo data/ and models/ paths
    with pytest.raises(StagingIsolationError):
        generate_staging_fixture(REPO_ROOT / "data" / "forbidden_staging_test")
    with pytest.raises(StagingIsolationError):
        generate_staging_fixture(REPO_ROOT / "models" / "forbidden_staging_test")


def test_cli_e2e_staging_fixture_admit_dedup_and_trainer_compatibility(tmp_path: Path):
    py = sys.executable
    fx_dir = tmp_path / "fx"
    reg_dir = tmp_path / "reg"
    man_dir = tmp_path / "manifests"

    # 1. Generate staging fixture via CLI
    r_fx = subprocess.run(
        [py, str(REPO_ROOT / "scripts" / "clp_staging_fixture.py"), "--out-dir", str(fx_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    fx_summary = json.loads((fx_dir / "fixture_summary.json").read_text(encoding="utf-8"))
    assert fx_summary["bread_physical_specimens"] == 42
    assert fx_summary["negative_physical_specimens"] == 6
    assert len(fx_summary["bad_episodes"]) == 2
    assert fx_summary["is_staging"] is True
    assert "Staging Fixture Generated" in r_fx.stdout

    # 2. Admit primary staging shift via CLI
    r_ad1 = subprocess.run(
        [
            py,
            str(REPO_ROOT / "scripts" / "clp_admit.py"),
            "--shifts-dir",
            str(fx_dir / "shifts"),
            "--hf-revision",
            "staging-e2e-001",
            "--registry-dir",
            str(reg_dir),
            "--out-manifest",
            str(man_dir),
            "--staging",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out1 = json.loads(r_ad1.stdout)
    assert out1["is_staging"] is True
    assert out1["new_eligible_bread_specimens"] == 42
    assert out1["new_eligible_negative_specimens"] == 6
    assert out1["quarantined_episodes_this_run"] == 2
    manifest_file = Path(out1["manifest_path"])
    assert manifest_file.exists()
    assert manifest_file.name.startswith("prospective_manifest_staging-e2e-001_")
    full_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert full_manifest["is_staging"] is True
    assert full_manifest["external_generalisation_check"]["reserved_unseen_bakery_or_batch"] is True
    assert full_manifest["leakage_audit"]["ok"] is True

    # 3. Admit duplicate batch via CLI -> identical fingerprint, 0 new specimens
    r_ad2 = subprocess.run(
        [
            py,
            str(REPO_ROOT / "scripts" / "clp_admit.py"),
            "--shifts-dir",
            str(fx_dir / "duplicate_shifts"),
            "--hf-revision",
            "staging-e2e-002",
            "--registry-dir",
            str(reg_dir),
            "--out-manifest",
            str(man_dir),
            "--staging",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out2 = json.loads(r_ad2.stdout)
    assert out2["dataset_fingerprint"] == out1["dataset_fingerprint"]
    assert out2["new_eligible_specimens"] == 0
    assert out2["duplicate_skipped_episodes"] == 6

    # 4. Reject "main" revision via CLI
    r_main = subprocess.run(
        [
            py,
            str(REPO_ROOT / "scripts" / "clp_admit.py"),
            "--shifts-dir",
            str(fx_dir / "shifts"),
            "--hf-revision",
            "main",
            "--registry-dir",
            str(tmp_path / "reg_main"),
        ],
        capture_output=True,
        text=True,
    )
    assert r_main.returncode != 0
    assert "main" in r_main.stderr.lower()

    # 5. Reject staging shift without --staging via CLI
    r_mix = subprocess.run(
        [
            py,
            str(REPO_ROOT / "scripts" / "clp_admit.py"),
            "--shifts-dir",
            str(fx_dir / "shifts"),
            "--hf-revision",
            VALID_COMMIT_SHA_1,
            "--registry-dir",
            str(tmp_path / "reg_prod_reject"),
        ],
        capture_output=True,
        text=True,
    )
    assert r_mix.returncode != 0
    assert "staging" in r_mix.stderr.lower()

    # 6. Verify shift zip format is natively consumable by paxini_grip task_training loader
    unpacked = tmp_path / "unpacked_shift"
    with zipfile.ZipFile(fx_summary["primary_shift_zip"], "r") as zf:
        zf.extractall(unpacked)
    samples_prod, _ = load_task_samples_from_dataset_dirs([unpacked], allow_non_physical_provenance=False)
    prod_eligible = sum(
        1
        for s in samples_prod
        if s.record.get("training_eligibility_by_task", {}).get("product_identity", {}).get("eligible")
    )
    assert prod_eligible == 0

    samples_stg, _ = load_task_samples_from_dataset_dirs([unpacked], allow_non_physical_provenance=True)
    stg_eligible_bread = sum(
        1
        for s in samples_stg
        if s.record.get("training_eligibility_by_task", {}).get("product_identity", {}).get("eligible")
        and s.record.get("training_eligibility_by_task", {}).get("freshness", {}).get("eligible")
    )
    assert stg_eligible_bread >= 105

    # Verify append-only registry state reloads cleanly
    state = load_registry_state(reg_dir)
    assert state.initialized is True
    assert state.is_staging is True
    assert len(state.admitted_records) == 120
