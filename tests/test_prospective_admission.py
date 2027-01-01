"""Comprehensive unit and E2E tests for Workstream B1: Prospective Training Admission,
Deterministic Partition Policy, Per-Recording Ingestion QC & Isolated Staging Fixture.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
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
import paxini_grip.prospective_admission as pa
from paxini_grip.prospective_admission import (
    BREAD_CLASSES_6,
    GROUPING_LEVEL_BAKERY,
    GROUPING_LEVEL_LOAF_PACKAGE,
    GROUPING_LEVEL_PRODUCTION_BATCH,
    HISTORICAL_EXPECTED_COUNTS,
    HISTORICAL_HF_REVISION,
    HISTORICAL_SPLIT_SHA256,
    REGISTRY_FILENAME,
    EligibilityDecision,
    GroupingInvariantError,
    HistoricalLockError,
    PartitionLeakageError,
    ProspectivePartition,
    RevisionValidationError,
    StagingIsolationError,
    admit_prospective_cohort,
    discover_shift_episodes,
    extract_specimen_identity,
    load_historical_split_index,
    load_registry_state,
    validate_manifest_revision,
)
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from scripts.clp_staging_fixture import (
    FOUR_SENSOR_FINGERS,
    generate_staging_fixture,
    synthesize_tactile_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_COMMIT_SHA_1 = "1111111111111111111111111111111111111111"
VALID_COMMIT_SHA_2 = "2222222222222222222222222222222222222222"


def _scoped_compat(
    *,
    batch_ids: tuple[str, ...] = (),
    session_ids: tuple[str, ...] = (),
    evidence: str = "test_prospective_admission_scoped",
) -> WorkerCompatibilityConfirmation:
    return WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_prospective",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence=evidence,
        allowed_batch_ids=frozenset(batch_ids),
        allowed_session_ids=frozenset(session_ids),
    )


def _write_canonical_historical_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    filename: str = "partition_6class_conservative_f5e872b4.json",
    bucket_injections: dict[str, list] | None = None,
    pin_sha: bool = True,
) -> tuple[Path, str]:
    """Create a historical splits JSON matching the real f5e872b4 schema & exact 890/475/440/70/228/136 counts.

    When ``pin_sha=True``, monkeypatches ``pa.HISTORICAL_SPLIT_SHA256`` to the actual file SHA-256
    so production code exercises its real cryptographic SHA-256 + expected counts checks without
    any bypass flag.
    """
    injections = bucket_injections or {}
    # Use the real partition_6class_conservative_f5e872b4.json bucket keys
    real_key_map = {
        "train": "train",
        "independent_val": "independent_val",
        "untouched_final_holdout": "untouched_final_holdout",
        "embargo": "embargo_buffer",
        "dec28_quarantine": "quarantined_dec28_disputed",
        "three_finger_quarantine": "quarantined_3f_hardware_confound",
    }
    splits: dict[str, list] = {}
    for canon_bucket, expected_n in HISTORICAL_EXPECTED_COUNTS.items():
        items = list(injections.get(canon_bucket, []))
        assert len(items) <= expected_n
        idx = 0
        while len(items) < expected_n:
            items.append(hashlib.sha256(f"{canon_bucket}_pad_{idx}".encode("utf-8")).hexdigest())
            idx += 1
        splits[real_key_map[canon_bucket]] = items

    payload = {
        "schema": "paxini_ws_b_partition_manifest_v1",
        "manifest_name": "partition_6class_conservative_f5e872b4",
        "generated_at_utc": "2026-12-31T17:00:00.000+00:00",
        "hf_revision": HISTORICAL_HF_REVISION,
        "policy": {"note": "test canonical historical splits"},
        "disjointness_verification": {"zero_leakage_verified": True},
        "summary_counts": {
            "total_gold_accounted": sum(HISTORICAL_EXPECTED_COUNTS.values()),
            "train": 890,
            "independent_val": 475,
            "untouched_final_holdout": 440,
            "embargo_buffer_excluded": 70,
            "quarantined_dec28_disputed": 228,
            "quarantined_3f_hardware_confound": 136,
        },
        "per_class_isolation": {},
        "splits": splits,
    }
    out_path = tmp_path / filename
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    real_sha = hashlib.sha256(raw_bytes).hexdigest()
    if pin_sha:
        monkeypatch.setattr(pa, "HISTORICAL_SPLIT_SHA256", real_sha)
    return out_path, real_sha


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


def test_historical_440_holdout_val_quarantine_cannot_enter_prospective_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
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
        ("hist_3f_ep", "three_finger_quarantine", hist_3f_hashes, 2005),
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

    hist_splits_path, _ = _write_canonical_historical_splits(
        tmp_path,
        monkeypatch,
        bucket_injections={
            "untouched_final_holdout": hist_holdout_hashes,
            "independent_val": hist_val_hashes,
            "embargo": hist_embargo_hashes,
            "dec28_quarantine": hist_dec28_hashes,
            "three_finger_quarantine": hist_3f_hashes,
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_splits_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01", "B_BK2_01", "B_BK3_01", "B_BK1_HIST"),
            evidence="test_historical_440_holdout",
        ),
    )

    m = res.manifest
    admitted_ids = {e["episode_id"] for e in m["admitted_episodes"]}
    for ep_id, _, _, _ in colliding_specs:
        assert ep_id not in admitted_ids

    assert m["total_admitted_episodes"] == 6
    assert m["quarantined_episodes_this_run"] == 5
    assert m["historical_guard"]["historical_excluded_this_run"] == 5
    assert m["historical_guard"]["matches_canonical_historical_split_sha256"] is True
    assert m["historical_guard"]["matches_expected_historical_counts"] is True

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


def test_zero_leakage_across_bakery_batch_loaf_ageing_pinches_and_derived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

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
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=tuple(f"B_BK{bk}_{b:02d}" for bk in range(1, 5) for b in (1, 2)),
            evidence="test_zero_leakage",
        ),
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


def test_single_bakery_multi_batch_reserves_unseen_production_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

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
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("BATCH_01", "BATCH_02", "BATCH_03", "BATCH_04"),
            evidence="test_single_bakery_multi_batch",
        ),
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


def test_qc_quarantines_dead_channel_flatline_drift_incomplete_release_pred_gt_and_bad_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "registry"
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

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
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01", "B_BK2_01"),
            evidence="test_qc_quarantines",
        ),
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


def test_staging_fixture_cannot_mix_into_non_staging_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fx_dir = tmp_path / "staging_fixture"
    generate_staging_fixture(fx_dir, seed=4242)
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

    # 1. Attempting to ingest staging fixture into non-staging run MUST raise StagingIsolationError
    prod_reg = tmp_path / "prod_registry"
    with pytest.raises(StagingIsolationError):
        admit_prospective_cohort(
            shifts_dir=fx_dir / "shifts",
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=prod_reg,
            historical_splits=hist_path,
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
        historical_splits=hist_path,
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
            historical_splits=hist_path,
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


# ---------------------------------------------------------------------------
# 7. P0 G6 Review Regression Tests (Findings 1 through 6)
# ---------------------------------------------------------------------------


def test_g6_f1_production_historical_splits_mandatory_fail_closed(tmp_path: Path):
    """Finding 1: Production runs (is_staging=False) MUST fail closed if historical_splits
    is omitted or missing on disk, without creating or mutating the registry."""
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "prod_registry"
    _write_physical_episode(shifts, episode_id="prod_ep_001", seed=7101)

    # 1a. Omitted historical_splits -> fails closed with ValueError / HistoricalLockError
    with pytest.raises((HistoricalLockError, ValueError)):
        admit_prospective_cohort(
            shifts_dir=shifts,
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=reg_dir,
            historical_splits=None,
            is_staging=False,
        )
    assert not (reg_dir / REGISTRY_FILENAME).exists()

    # 1b. Missing file on disk -> fails closed with ValueError / HistoricalLockError
    with pytest.raises((HistoricalLockError, ValueError)):
        admit_prospective_cohort(
            shifts_dir=shifts,
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=reg_dir,
            historical_splits=tmp_path / "nonexistent_f5e872b4_splits.json",
            is_staging=False,
        )
    assert not (reg_dir / REGISTRY_FILENAME).exists()

    # 1c. CLI also fails closed in production when --historical-splits is omitted
    r_cli = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "clp_admit.py"),
            "--shifts-dir",
            str(shifts),
            "--hf-revision",
            VALID_COMMIT_SHA_1,
            "--registry-dir",
            str(reg_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert r_cli.returncode != 0
    assert "historical_splits" in r_cli.stderr.lower() or "historical" in r_cli.stderr.lower()
    assert not (reg_dir / REGISTRY_FILENAME).exists()


def test_g6_f2_real_file_sha256_and_expected_counts_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Finding 2: NEVER trust a self-declared split_sha256 field inside the JSON.
    In production, require actual file SHA-256 == HISTORICAL_SPLIT_SHA256 AND exact
    HISTORICAL_EXPECTED_COUNTS (890/475/440/70/228/136)."""
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "prod_registry"
    _write_physical_episode(shifts, episode_id="prod_ep_sha_01", seed=7201)

    # 2a. Spoofed self-declared split_sha256 inside JSON with wrong actual file SHA-256 -> REJECTED!
    spoofed_path = tmp_path / "spoofed_splits.json"
    spoofed_path.write_text(
        json.dumps(
            {
                "hf_revision": HISTORICAL_HF_REVISION,
                "split_sha256": HISTORICAL_SPLIT_SHA256,  # Self-declared spoof!
                "splits": {
                    "train": [hashlib.sha256(f"t_{i}".encode()).hexdigest() for i in range(890)],
                    "independent_val": [hashlib.sha256(f"v_{i}".encode()).hexdigest() for i in range(475)],
                    "untouched_final_holdout": [hashlib.sha256(f"h_{i}".encode()).hexdigest() for i in range(440)],
                    "embargo_buffer": [hashlib.sha256(f"e_{i}".encode()).hexdigest() for i in range(70)],
                    "quarantined_dec28_disputed": [hashlib.sha256(f"d_{i}".encode()).hexdigest() for i in range(228)],
                    "quarantined_3f_hardware_confound": [hashlib.sha256(f"f_{i}".encode()).hexdigest() for i in range(136)],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Even in non-canonical load, matches_canonical_sha256 MUST be False (never trust JSON field)
    idx_non_canon = load_historical_split_index(spoofed_path, require_canonical=False)
    assert idx_non_canon.file_sha256 != HISTORICAL_SPLIT_SHA256
    assert idx_non_canon.matches_canonical_sha256 is False
    assert idx_non_canon.matches_expected_counts is True
    assert idx_non_canon.bucket_counts == HISTORICAL_EXPECTED_COUNTS

    # Production MUST reject spoofed file SHA-256
    with pytest.raises(HistoricalLockError, match="SHA-256 mismatch"):
        admit_prospective_cohort(
            shifts_dir=shifts,
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=reg_dir,
            historical_splits=spoofed_path,
            is_staging=False,
        )
    assert not (reg_dir / REGISTRY_FILENAME).exists()

    # 2b. Even if real file SHA-256 matches, wrong bucket counts (e.g. 439 holdout) MUST fail closed!
    bad_counts_path = tmp_path / "bad_counts_splits.json"
    bad_counts_bytes = json.dumps(
        {
            "hf_revision": HISTORICAL_HF_REVISION,
            "splits": {
                "train": [hashlib.sha256(f"t_{i}".encode()).hexdigest() for i in range(890)],
                "independent_val": [hashlib.sha256(f"v_{i}".encode()).hexdigest() for i in range(475)],
                "untouched_final_holdout": [hashlib.sha256(f"h_{i}".encode()).hexdigest() for i in range(439)],
                "embargo_buffer": [hashlib.sha256(f"e_{i}".encode()).hexdigest() for i in range(70)],
                "quarantined_dec28_disputed": [hashlib.sha256(f"d_{i}".encode()).hexdigest() for i in range(228)],
                "quarantined_3f_hardware_confound": [hashlib.sha256(f"f_{i}".encode()).hexdigest() for i in range(136)],
            },
        },
        indent=2,
    ).encode("utf-8")
    bad_counts_path.write_bytes(bad_counts_bytes)
    bad_counts_sha = hashlib.sha256(bad_counts_bytes).hexdigest()
    monkeypatch.setattr(pa, "HISTORICAL_SPLIT_SHA256", bad_counts_sha)

    with pytest.raises(HistoricalLockError, match="bucket counts mismatch"):
        admit_prospective_cohort(
            shifts_dir=shifts,
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=reg_dir,
            historical_splits=bad_counts_path,
            is_staging=False,
        )
    assert not (reg_dir / REGISTRY_FILENAME).exists()


def test_g6_f3_historical_id_normalization_loaf_and_ageing_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Finding 3: Normalize historical specimen IDs with the exact same normalizer as incoming IDs
    (case-insensitive / canonical lowercase bakery), AND extract & exclude historical loaf IDs
    and ageing-group IDs so aged re-pinches (P01S) or sibling slices (P02F) of any historical
    holdout/val/quarantined loaf can NEVER enter prospective TRAIN."""
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "prod_registry"

    # Historical entries using uppercase bakery IDs, QR strings, explicit ageing_group_id, and legacy ID
    hist_path, _ = _write_canonical_historical_splits(
        tmp_path,
        monkeypatch,
        bucket_injections={
            "untouched_final_holdout": [
                {"physical_specimen_id": "BK1-BKG90-L01-P01F", "episode_id": "hist_h_01"},
                {"physical_specimen_id": "BAG=BK2-BKG91-L02-P01F|AGE_H=0", "episode_id": "hist_h_02"},
                {
                    "physical_specimen_id": "B20261229-LAPTOPV2-CROIS-FRESH-R2-S0106",
                    "episode_id": "hist_h_03",
                },
            ],
            "independent_val": [
                {
                    "physical_specimen_id": "BK3-BKG92-L03-P01F",
                    "ageing_group_id": "AGE_HIST_VAL_99",
                    "episode_id": "hist_v_01",
                },
            ],
            "dec28_quarantine": [
                {"physical_specimen_id": "BK4-BKG93-L04-P01F", "episode_id": "hist_q_01"},
            ],
        },
    )

    # 1. Exact specimen with different case (bk1 vs BK1) -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_case_collision",
        seed=7301,
        physical_specimen_id="BAG=bk1-BKG90-L01-P01F|AGE_H=0",
        bakery_id="bk1",
        production_batch_id="B_BK1_NEW",
        pack_id="BKG90",
        loaf_id="L01",
        slice_id="P01F",
    )
    # 2. Aged re-pinch (P01S at AGE_H=24) of historical holdout loaf L01 -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_aged_repinch_p01s",
        class_key="croissant|verified_stale",
        seed=7302,
        physical_specimen_id="BAG=BK1-BKG90-L01-P01S|AGE_H=24",
        bakery_id="BK1",
        production_batch_id="B_BK1_NEW",
        pack_id="BKG90",
        loaf_id="L01",
        slice_id="P01S",
        age_hours=24.0,
    )
    # 3. Sibling slice (P02F) of historical holdout loaf L01 -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_sibling_slice_p02f",
        seed=7303,
        physical_specimen_id="BAG=BK1-BKG90-L01-P02F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_NEW",
        pack_id="BKG90",
        loaf_id="L01",
        slice_id="P02F",
    )
    # 4. Aged re-pinch of QR-encoded historical holdout loaf BK2-BKG91-L02 -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_qr_aged_repinch",
        class_key="soft_bun|verified_stale",
        seed=7304,
        physical_specimen_id="BAG=bk2-BKG91-L02-P01S|AGE_H=48",
        bakery_id="bk2",
        production_batch_id="B_BK2_NEW",
        pack_id="BKG91",
        loaf_id="L02",
        slice_id="P01S",
        age_hours=48.0,
    )
    # 5. Different bag/loaf sharing explicit historical val ageing_group_id (case-insensitive) -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_explicit_ageing_collision",
        class_key="soft_bun|verified_stale",
        seed=7305,
        physical_specimen_id="BAG=BK9-BKG50-L50-P01S|AGE_H=24",
        bakery_id="BK9",
        production_batch_id="B_BK9_NEW",
        pack_id="BKG50",
        loaf_id="L50",
        slice_id="P01S",
        age_hours=24.0,
        extra_meta={"ageing_group_id": "age_hist_val_99"},
    )
    # 6. Sibling slice of historical dec28 quarantine loaf BK4-BKG93-L04 -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_quarantine_loaf_sibling",
        seed=7306,
        physical_specimen_id="BAG=bk4-BKG93-L04-P02F|AGE_H=0",
        bakery_id="bk4",
        production_batch_id="B_BK4_NEW",
        pack_id="BKG93",
        loaf_id="L04",
        slice_id="P02F",
    )
    # 7. Lowercase match of legacy non-4-part historical holdout specimen ID -> MUST BE BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="inc_legacy_case_collision",
        seed=7307,
        physical_specimen_id="b20261229-laptopv2-crois-fresh-r2-s0106",
        bakery_id="BK5",
        production_batch_id="B_BK5_NEW",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
    )
    # 8. Unrelated clean loaf from same bakery BK1 (L09 != L01) + two more clean bakeries -> MUST BE ADMITTED
    for idx, (bk, lf) in enumerate((("BK1", "L09"), ("BK6", "L01"), ("BK7", "L01")), start=1):
        _write_physical_episode(
            shifts,
            episode_id=f"inc_clean_ep_{idx:02d}",
            class_key=BREAD_CLASSES_6[idx % len(BREAD_CLASSES_6)],
            seed=7350 + idx,
            physical_specimen_id=f"BAG={bk}-BKG90-{lf}-P01F|AGE_H=0",
            bakery_id=bk,
            production_batch_id=f"B_{bk}_CLEAN",
            pack_id="BKG90",
            loaf_id=lf,
            slice_id="P01F",
        )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_CLEAN", "B_BK6_CLEAN", "B_BK7_CLEAN"),
            evidence="test_g6_f3_clean_loaves",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}
    admitted_ids = {e["episode_id"] for e in res.manifest["admitted_episodes"]}

    blocked = (
        "inc_case_collision",
        "inc_aged_repinch_p01s",
        "inc_sibling_slice_p02f",
        "inc_qr_aged_repinch",
        "inc_explicit_ageing_collision",
        "inc_quarantine_loaf_sibling",
        "inc_legacy_case_collision",
    )
    for ep_id in blocked:
        assert ep_id not in admitted_ids
        assert by_ep[ep_id]["decision"] == EligibilityDecision.QUARANTINED.value
        assert any(r.startswith("historical_") for r in by_ep[ep_id]["reason_codes"]), by_ep[ep_id]

    assert admitted_ids == {"inc_clean_ep_01", "inc_clean_ep_02", "inc_clean_ep_03"}


def test_g6_f4_order_independent_lineage_and_derivative_linkage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Finding 4: Two-pass batch + registry lineage index ensures derivatives ALWAYS link to
    their parent regardless of scan order (alphabetically before OR after parent, and across runs)
    and NEVER shadow the parent or land in TRAIN when parent is in DEV_VAL/LOCKED_FINAL."""
    shifts_r1 = tmp_path / "shifts_r1"
    reg_dir = tmp_path / "prod_registry"
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

    # Create 4 clean parent episodes across 4 bakeries with z_-prefixed IDs so derivatives
    # named a_deriv_* ALWAYS sort alphabetically BEFORE their parents!
    parent_info: dict[str, tuple[str, str, str]] = {}
    for idx, bk in enumerate(("BK1", "BK2", "BK3", "BK4"), start=1):
        ep_id = f"z_parent_ep_{idx:02d}"
        spec = f"BAG={bk}-BKG01-L01-P01F|AGE_H=0"
        _, _, raw_sha, active_sha = _write_physical_episode(
            shifts_r1,
            episode_id=ep_id,
            class_key=BREAD_CLASSES_6[idx % len(BREAD_CLASSES_6)],
            seed=7400 + idx,
            physical_specimen_id=spec,
            bakery_id=bk,
            production_batch_id=f"B_{bk}_01",
            pack_id="BKG01",
            loaf_id="L01",
            slice_id="P01F",
        )
        parent_info[ep_id] = (raw_sha, active_sha, f"{bk}-BKG01-L01-P01F")

    # Add 5 derivatives that sort ALPHABETICALLY BEFORE z_parent_ep_*, masquerading with
    # ORIGINAL_PHYSICAL provenance and a different bakery (BK1) to try to sneak into TRAIN!
    p1_raw, p1_act, p1_spec = parent_info["z_parent_ep_01"]
    p2_raw, p2_act, p2_spec = parent_info["z_parent_ep_02"]
    p3_raw, p3_act, p3_spec = parent_info["z_parent_ep_03"]
    p4_raw, p4_act, p4_spec = parent_info["z_parent_ep_04"]

    deriv_cases_r1 = [
        ("a_deriv_by_parent_id", 7451, {"parent_episode_id": "z_parent_ep_01"}, "derivative_parent_episode_leakage"),
        ("a_deriv_by_derived_from", 7452, {"derived_from_episode_id": "z_parent_ep_02"}, "derivative_parent_episode_leakage"),
        ("a_deriv_by_source_spec", 7453, {"source_specimen_id": p3_spec}, "derivative_source_specimen_leakage"),
        ("a_deriv_by_raw_sha", 7454, {"source_raw_tactile_sha256": p4_raw}, "derivative_source_hash_leakage"),
        ("a_deriv_by_active_sha", 7455, {"source_active_contact_tactile_sha256": p2_act}, "derivative_source_active_hash_leakage"),
    ]
    for dep_id, seed, extra, _expected_rc in deriv_cases_r1:
        _write_physical_episode(
            shifts_r1,
            episode_id=dep_id,
            class_key="croissant|verified_fresh",
            seed=seed,
            physical_specimen_id=f"BAG=BK9-BKG88-L{seed}-P01F|AGE_H=0",
            bakery_id="BK9",
            production_batch_id="B_BK9_DERIV",
            pack_id="BKG88",
            loaf_id=f"L{seed}",
            slice_id="P01F",
            extra_meta=extra,
        )

    compat_f4 = _scoped_compat(
        batch_ids=("B_BK1_01", "B_BK2_01", "B_BK3_01", "B_BK4_01", "B_BK9_DERIV"),
        evidence="test_g6_f4_lineage",
    )
    res1 = admit_prospective_cohort(
        shifts_dir=shifts_r1,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_f4,
    )
    by_ep1 = {d["episode_id"]: d for d in res1.decisions_this_run}
    admitted1 = {e["episode_id"]: e["partition"] for e in res1.manifest["admitted_episodes"]}

    # All 4 parents MUST be admitted cleanly (never shadowed!) and span TRAIN + non-TRAIN partitions
    assert set(admitted1.keys()) == set(parent_info.keys())
    non_train_parents = [
        ep_id for ep_id, part in admitted1.items()
        if part in (ProspectivePartition.DEVELOPMENT_VALIDATION.value, ProspectivePartition.LOCKED_FINAL_EVALUATION.value)
    ]
    assert len(non_train_parents) >= 2

    # All 5 earlier-scanning derivatives MUST be quarantined with exact lineage reasons (0 in TRAIN)
    for dep_id, _, _, expected_rc in deriv_cases_r1:
        assert dep_id not in admitted1
        assert by_ep1[dep_id]["decision"] == EligibilityDecision.QUARANTINED.value
        assert expected_rc in by_ep1[dep_id]["reason_codes"], by_ep1[dep_id]

    # Run 2: Submit cross-run derivatives referencing a non-TRAIN parent from Run 1 -> MUST be quarantined!
    target_parent = non_train_parents[0]
    tp_raw, tp_act, tp_spec = parent_info[target_parent]
    train_parent = next(ep_id for ep_id, part in admitted1.items() if part == ProspectivePartition.TRAIN.value)
    train_bk = next(e["bakery_id"] for e in res1.manifest["admitted_episodes"] if e["episode_id"] == train_parent)

    shifts_r2 = tmp_path / "shifts_r2"
    cross_run_derivs = [
        ("r2_deriv_parent_id", 7481, {"parent_episode_id": target_parent}),
        ("r2_deriv_derived_from", 7482, {"derived_from_episode_id": target_parent}),
        ("r2_deriv_source_spec", 7483, {"source_specimen_id": tp_spec}),
        ("r2_deriv_raw_sha", 7484, {"source_raw_tactile_sha256": tp_raw}),
        ("r2_deriv_active_sha", 7485, {"source_active_contact_tactile_sha256": tp_act}),
    ]
    for dep_id, seed, extra in cross_run_derivs:
        _write_physical_episode(
            shifts_r2,
            episode_id=dep_id,
            class_key="soft_bun|verified_fresh",
            seed=seed,
            physical_specimen_id=f"BAG={train_bk.upper()}-BKG77-L{seed}-P01F|AGE_H=0",
            bakery_id=train_bk.upper(),
            production_batch_id=f"B_{train_bk.upper()}_DERIV",
            pack_id="BKG77",
            loaf_id=f"L{seed}",
            slice_id="P01F",
            extra_meta=extra,
        )

    res2 = admit_prospective_cohort(
        shifts_dir=shifts_r2,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=(f"B_{train_bk.upper()}_DERIV",),
            evidence="test_g6_f4_r2_lineage",
        ),
    )
    admitted2 = {e["episode_id"] for e in res2.manifest["admitted_episodes"]}
    by_ep2 = {d["episode_id"]: d for d in res2.decisions_this_run}
    for dep_id, _, _ in cross_run_derivs:
        assert dep_id not in admitted2
        assert by_ep2[dep_id]["decision"] == EligibilityDecision.QUARANTINED.value
    assert res2.manifest["dataset_fingerprint"] == res1.manifest["dataset_fingerprint"]


def test_g6_f5_locked_grouping_level_in_registry_header_and_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Finding 5: Persist chosen grouping level in prospective_registry.jsonl header on creation
    and enforce it across all subsequent runs (fail closed on mismatch/violation, and ALWAYS
    audit bakery/batch separation without bypassing preexisting splits)."""
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)

    # 5a. Run 1 with 1 bakery and 4 batches locks grouping_level == 'production_batch' in header
    shifts_r1 = tmp_path / "shifts_batch_r1"
    reg_batch = tmp_path / "reg_batch"
    for b_i in range(1, 5):
        _write_physical_episode(
            shifts_r1,
            episode_id=f"b_ep_{b_i:02d}",
            class_key=BREAD_CLASSES_6[b_i % len(BREAD_CLASSES_6)],
            seed=7500 + b_i,
            physical_specimen_id=f"BAG=BK1-BKG0{b_i}-L01-P01F|AGE_H=0",
            bakery_id="BK1",
            production_batch_id=f"BATCH_0{b_i}",
            pack_id=f"BKG0{b_i}",
            loaf_id="L01",
        )
    compat_f5_batch = _scoped_compat(
        batch_ids=("BATCH_01", "BATCH_02", "BATCH_03", "BATCH_04", "BATCH_BK2_01", "BATCH_BK3_01"),
        evidence="test_g6_f5_batch",
    )
    res_b1 = admit_prospective_cohort(
        shifts_dir=shifts_r1,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_batch,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_f5_batch,
    )
    assert res_b1.manifest["partition_policy"]["grouping_level"] == GROUPING_LEVEL_PRODUCTION_BATCH
    assert res_b1.manifest["partition_policy"]["locked_in_registry_header"] is True

    header_line = json.loads((reg_batch / REGISTRY_FILENAME).read_text(encoding="utf-8").splitlines()[0])
    assert header_line["record_type"] == "registry_header"
    assert header_line["grouping_level"] == GROUPING_LEVEL_PRODUCTION_BATCH
    assert load_registry_state(reg_batch).grouping_level == GROUPING_LEVEL_PRODUCTION_BATCH

    # Run 2 adds 2 new bakeries (now 3 bakeries total): MUST stay locked to 'production_batch',
    # and explicitly requesting grouping_level='bakery' MUST fail closed!
    shifts_r2 = tmp_path / "shifts_batch_r2"
    for idx, bk in enumerate(("BK2", "BK3"), start=1):
        _write_physical_episode(
            shifts_r2,
            episode_id=f"b_r2_ep_{idx:02d}",
            seed=7520 + idx,
            physical_specimen_id=f"BAG={bk}-BKG01-L01-P01F|AGE_H=0",
            bakery_id=bk,
            production_batch_id=f"BATCH_{bk}_01",
            pack_id="BKG01",
            loaf_id="L01",
        )
    with pytest.raises(GroupingInvariantError):
        admit_prospective_cohort(
            shifts_dir=shifts_r2,
            hf_revision=VALID_COMMIT_SHA_2,
            registry_dir=reg_batch,
            historical_splits=hist_path,
            is_staging=False,
            grouping_level=GROUPING_LEVEL_BAKERY,
        )

    res_b2 = admit_prospective_cohort(
        shifts_dir=shifts_r2,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_batch,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_f5_batch,
    )
    assert res_b2.manifest["partition_policy"]["grouping_level"] == GROUPING_LEVEL_PRODUCTION_BATCH
    assert "bread:batch_group_key" in res_b2.manifest["leakage_audit"]["checked_dimensions"]

    # 5b. Registry locked to 'bakery' MUST fail closed with PartitionLeakageError if any bakery
    #     is ever split across partitions (proving no silent audit bypass exists!)
    shifts_bk = tmp_path / "shifts_bakery"
    reg_bk = tmp_path / "reg_bakery"
    for idx, bk in enumerate(("BK1", "BK2", "BK3", "BK4"), start=1):
        _write_physical_episode(
            shifts_bk,
            episode_id=f"bk_ep_{idx:02d}",
            seed=7540 + idx,
            physical_specimen_id=f"BAG={bk}-BKG01-L01-P01F|AGE_H=0",
            bakery_id=bk,
            production_batch_id=f"B_{bk}_01",
            pack_id="BKG01",
            loaf_id="L01",
        )
    compat_f5_bk = _scoped_compat(
        batch_ids=("B_BK1_01", "B_BK2_01", "B_BK3_01", "B_BK4_01"),
        evidence="test_g6_f5_bakery",
    )
    res_bk = admit_prospective_cohort(
        shifts_dir=shifts_bk,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_bk,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_f5_bk,
    )
    assert res_bk.manifest["partition_policy"]["grouping_level"] == GROUPING_LEVEL_BAKERY
    assert "bread:bakery_id" in res_bk.manifest["leakage_audit"]["checked_dimensions"]

    # Requesting a different grouping level on a 'bakery'-locked registry fails closed
    with pytest.raises(GroupingInvariantError):
        admit_prospective_cohort(
            shifts_dir=shifts_bk,
            hf_revision=VALID_COMMIT_SHA_2,
            registry_dir=reg_bk,
            historical_splits=hist_path,
            is_staging=False,
            grouping_level=GROUPING_LEVEL_LOAF_PACKAGE,
        )

    # Inject a bakery-split tampering record directly into the JSONL registry -> next run MUST fail closed!
    first_admitted = res_bk.manifest["admitted_episodes"][0]
    conflicting_part = (
        ProspectivePartition.LOCKED_FINAL_EVALUATION.value
        if first_admitted["partition"] != ProspectivePartition.LOCKED_FINAL_EVALUATION.value
        else ProspectivePartition.TRAIN.value
    )
    tampered_rec = {
        "schema": pa.PROSPECTIVE_REGISTRY_SCHEMA,
        "record_type": "episode_decision",
        "timestamp_utc": "2027-01-01T12:00:00.000+00:00",
        "hf_revision": VALID_COMMIT_SHA_1,
        "is_staging": False,
        "episode_id": "tampered_split_ep",
        "decision": pa.PARTITION_TO_DECISION[conflicting_part],
        "partition": conflicting_part,
        "reason_codes": [],
        "recording_domain": "bread",
        "canonical_label": "croissant|verified_fresh",
        "physical_specimen_id": f"{first_admitted['bakery_id']}-BKG99-L99-P01F",
        "bakery_id": first_admitted["bakery_id"],
        "production_batch_id": "B_TAMPER",
        "loaf_group_key": f"{first_admitted['bakery_id']}/BKG99/L99",
        "batch_group_key": f"{first_admitted['bakery_id']}/B_TAMPER",
        "ageing_group_key": f"ageing:{first_admitted['bakery_id']}/BKG99/L99/P01",
        "raw_tactile_sha256": hashlib.sha256(b"tampered_raw").hexdigest(),
        "active_contact_tactile_sha256": hashlib.sha256(b"tampered_act").hexdigest(),
    }
    with (reg_bk / REGISTRY_FILENAME).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(tampered_rec) + "\n")

    with pytest.raises(PartitionLeakageError, match="bread:bakery_id"):
        admit_prospective_cohort(
            shifts_dir=shifts_bk,
            hf_revision=VALID_COMMIT_SHA_2,
            registry_dir=reg_bk,
            historical_splits=hist_path,
            is_staging=False,
        )

    # 5c. Registry header missing grouping_level MUST fail closed
    reg_no_gl = tmp_path / "reg_missing_grouping_level"
    reg_no_gl.mkdir(parents=True, exist_ok=True)
    (reg_no_gl / REGISTRY_FILENAME).write_text(
        json.dumps(
            {
                "schema": pa.PROSPECTIVE_REGISTRY_SCHEMA,
                "record_type": "registry_header",
                "created_at_utc": "2027-01-01T00:00:00.000+00:00",
                "is_staging": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GroupingInvariantError, match="grouping_level"):
        admit_prospective_cohort(
            shifts_dir=shifts_bk,
            hf_revision=VALID_COMMIT_SHA_1,
            registry_dir=reg_no_gl,
            historical_splits=hist_path,
            is_staging=False,
        )


def test_g6_f6_windows_nested_zip_manifest_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Finding 6: Nested zip manifests MUST use POSIX path handling (posixpath.dirname)
    rather than OS-dependent Path(mn).parent so nested zip manifests match zip entries on Windows."""
    from pathlib import PureWindowsPath

    # Build a raw episode without finger_names in *_meta.json — finger_names lives ONLY in
    # the nested shift manifest.json, proving manifest-to-entry path matching actually succeeded!
    stage = tmp_path / "stage_ep"
    npz1, meta1, _, _ = _write_physical_episode(stage, episode_id="nested_ep_01", seed=7601)
    npz2, meta2, _, _ = _write_physical_episode(stage, episode_id="nested_ep_02", seed=7602)

    m1_data = json.loads(meta1.read_text(encoding="utf-8"))
    m2_data = json.loads(meta2.read_text(encoding="utf-8"))
    del m1_data["finger_names"]
    del m2_data["finger_names"]

    nested_manifest = {
        "finger_names": list(FOUR_SENSOR_FINGERS),
        "is_staging": True,
        "episodes": [
            {"npz_file": "episodes/nested_ep_01.npz", "meta_file": "episodes/nested_ep_01_meta.json"},
            # Also verify Windows backslash relative paths inside manifest.json are normalized cleanly
            {"npz_file": r"episodes\nested_ep_02.npz", "meta_file": r"episodes\nested_ep_02_meta.json"},
        ],
    }

    zp = tmp_path / "nested_windows_shift.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("shifts/2027-01-01/sub/manifest.json", json.dumps(nested_manifest))
        zf.writestr("shifts/2027-01-01/sub/episodes/nested_ep_01.npz", npz1.read_bytes())
        zf.writestr("shifts/2027-01-01/sub/episodes/nested_ep_01_meta.json", json.dumps(m1_data))
        zf.writestr("shifts/2027-01-01/sub/episodes/nested_ep_02.npz", npz2.read_bytes())
        zf.writestr("shifts/2027-01-01/sub/episodes/nested_ep_02_meta.json", json.dumps(m2_data))

    # Simulate Windows Path behavior for any accidental Path(mn) usage inside _discover_episodes_from_zip
    orig_path = pa.Path

    def _windows_trap_path(arg):
        if isinstance(arg, str) and arg.endswith("manifest.json"):
            return PureWindowsPath(arg)
        return orig_path(arg)

    monkeypatch.setattr(pa, "Path", _windows_trap_path)

    eps = discover_shift_episodes(zp)
    by_id = {e.episode_id: e for e in eps}
    assert set(by_id.keys()) == {"nested_ep_01", "nested_ep_02"}
    for ep_id in ("nested_ep_01", "nested_ep_02"):
        # Finger names and is_staging were inherited from nested shifts/2027-01-01/sub/manifest.json!
        assert by_id[ep_id].meta["finger_names"] == list(FOUR_SENSOR_FINGERS)
        assert by_id[ep_id].meta["is_staging"] is True
        assert by_id[ep_id].manifest_meta["finger_names"] == list(FOUR_SENSOR_FINGERS)


# ---------------------------------------------------------------------------
# 8. Scoped Episode Identity Regressions (Per-Shift Sequential ep_0001..ep_N)
# ---------------------------------------------------------------------------


def test_scoped_episode_id_admits_new_worker_specimen_despite_historical_holdout_bare_ep_0012(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """(a) Recorders generate sequential ep_0001..ep_N per shift; a brand-new worker specimen
    BAG=BK15-BKG01-L01-P01F recorded as episode_id='ep_0012' with a fresh tactile hash MUST be
    ADMITTED even when bare 'ep_0012' (and a historical dict with ep_0012 from another specimen)
    is in historical holdout, while true historical hash/specimen/scoped matches stay blocked."""
    shifts = tmp_path / "worker_shift_bk15"
    reg_dir = tmp_path / "prod_registry"

    # Also build one truly colliding historical episode (matching hash) and one scoped historical match
    _, _, hist_colliding_sha, _ = _write_physical_episode(
        shifts,
        episode_id="ep_0099",
        class_key="croissant|verified_fresh",
        seed=8101,
        physical_specimen_id="BAG=BK16-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK16",
        production_batch_id="B_BK16_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_worker_20270102"},
    )
    _write_physical_episode(
        shifts,
        episode_id="ep_0012",
        class_key="croissant|verified_fresh",
        seed=8102,
        physical_specimen_id="BAG=BK15-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK15",
        production_batch_id="B_BK15_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_worker_20270102"},
    )
    # Exact historical session+episode match (re-ingestion of a historical session's ep_0013) -> BLOCKED
    _write_physical_episode(
        shifts,
        episode_id="ep_0013",
        class_key="soft_bun|verified_fresh",
        seed=8103,
        physical_specimen_id="BAG=BK17-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK17",
        production_batch_id="B_BK17_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_hist_20261229"},
    )

    hist_path, _ = _write_canonical_historical_splits(
        tmp_path,
        monkeypatch,
        bucket_injections={
            "untouched_final_holdout": [
                # Bare sequential episode_id in historical holdout (like canonical ep_0001..ep_1680)
                "ep_0012",
                # Dict entry also carrying ep_0012 for a DIFFERENT historical specimen + hash
                {
                    "episode_id": "ep_0012",
                    "physical_specimen_id": "BK1-BKG90-L01-P01F",
                    "raw_tactile_sha256": hashlib.sha256(b"hist_ep_0012_bytes").hexdigest(),
                },
                # True hash hit for ep_0099
                hist_colliding_sha,
                # Scoped historical session+episode hit for ep_0013
                {
                    "episode_id": "ep_0013",
                    "session_id": "sess_hist_20261229",
                },
            ],
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK15_01", "B_BK16_01", "B_BK17_01"),
            evidence="test_scoped_ep_0012",
        ),
    )

    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}
    assert by_ep["ep_0012"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), by_ep["ep_0012"]
    assert by_ep["ep_0012"]["physical_specimen_id"] == "bk15-BKG01-L01-P01F"
    assert res.manifest["total_admitted_episodes"] == 1
    assert res.manifest["total_eligible_bread_specimens"] == 1

    # True historical hash match and exact scoped historical session match MUST still be quarantined
    assert by_ep["ep_0099"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert any(
        r.startswith("historical_holdout_excluded:untouched_final_holdout:raw_tactile_sha256")
        for r in by_ep["ep_0099"]["reason_codes"]
    )
    assert by_ep["ep_0013"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert any(
        r.startswith("historical_holdout_excluded:untouched_final_holdout:scoped_episode_id")
        for r in by_ep["ep_0013"]["reason_codes"]
    )


def test_scoped_episode_id_admits_second_shift_reusing_ep_9001_while_deduping_true_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """(b) A different specimen in a second shift reusing episode_id='ep_9001' with a different
    tactile hash MUST be ADMITTED (not DUPLICATE_SKIPPED), while true hash duplicates and
    within-archive re-ingestions remain DUPLICATE_SKIPPED."""
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)
    reg_dir = tmp_path / "prod_registry"

    # Shift 1: 3 bakeries (so grouping_level locks to 'bakery'), with BK1 recorded as ep_9001
    shift1 = tmp_path / "shift_01"
    npz_s1_9001, _, sha_s1_9001, _ = _write_physical_episode(
        shift1,
        episode_id="ep_9001",
        class_key="croissant|verified_fresh",
        seed=8201,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_shift_01"},
    )
    for idx, bk in enumerate(("BK2", "BK3"), start=2):
        _write_physical_episode(
            shift1,
            episode_id=f"ep_900{idx}",
            class_key=BREAD_CLASSES_6[idx % len(BREAD_CLASSES_6)],
            seed=8200 + idx,
            physical_specimen_id=f"BAG={bk}-BKG01-L01-P01F|AGE_H=0",
            bakery_id=bk,
            production_batch_id=f"B_{bk}_01",
            pack_id="BKG01",
            loaf_id="L01",
            slice_id="P01F",
            extra_meta={"session_id": "sess_shift_01"},
        )

    compat_s9001 = _scoped_compat(
        session_ids=("sess_shift_01", "sess_shift_02"),
        evidence="test_scoped_ep_9001",
    )
    r1 = admit_prospective_cohort(
        shifts_dir=shift1,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_s9001,
    )
    assert r1.manifest["total_admitted_episodes"] == 3
    assert r1.manifest["total_eligible_bread_specimens"] == 3

    # Shift 2: Brand-new specimen (BK4, different tactile hash) reusing ep_9001, PLUS a true
    # hash duplicate of Shift 1's ep_9001 recorded under ep_9005
    shift2 = tmp_path / "shift_02"
    _, _, sha_s2_9001, _ = _write_physical_episode(
        shift2,
        episode_id="ep_9001",
        class_key="soft_bun|verified_stale",
        seed=8299,
        physical_specimen_id="BAG=BK4-BKG01-L01-P01F|AGE_H=24",
        bakery_id="BK4",
        production_batch_id="B_BK4_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        age_hours=24.0,
        extra_meta={"session_id": "sess_shift_02"},
    )
    assert sha_s2_9001 != sha_s1_9001

    with np.load(npz_s1_9001) as d:
        dup_arrays = (
            d["timestamps_s"].copy(),
            d["tactile_taxels"].copy(),
            d["resultant_wrench"].copy(),
            d["contact_metrics"].copy(),
        )
    _write_physical_episode(
        shift2,
        episode_id="ep_9005",
        class_key="croissant|verified_fresh",
        physical_specimen_id="BAG=BK5-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK5",
        production_batch_id="B_BK5_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        custom_arrays=dup_arrays,
        extra_meta={"session_id": "sess_shift_02"},
    )

    r2 = admit_prospective_cohort(
        shifts_dir=shift2,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_s9001,
    )
    by_ep2 = {d["episode_id"]: d for d in r2.decisions_this_run}
    assert by_ep2["ep_9001"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), by_ep2["ep_9001"]
    assert by_ep2["ep_9005"]["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value
    assert "duplicate_raw_tactile_sha256" in by_ep2["ep_9005"]["reason_codes"]

    assert r2.manifest["new_admitted_episodes"] == 1
    assert r2.manifest["new_eligible_bread_specimens"] == 1
    assert r2.manifest["duplicate_skipped_episodes"] == 1
    assert r2.manifest["total_admitted_episodes"] == 4
    assert r2.manifest["total_eligible_bread_specimens"] == 4
    admitted_9001_shas = {
        e["raw_tactile_sha256"]
        for e in r2.manifest["admitted_episodes"]
        if e["episode_id"] == "ep_9001"
    }
    assert admitted_9001_shas == {sha_s1_9001, sha_s2_9001}
    assert r2.manifest["leakage_audit"]["ok"] is True

    # Re-ingesting Shift 1 (exact within-archive re-ingestion) MUST still be 100% DUPLICATE_SKIPPED
    r3 = admit_prospective_cohort(
        shifts_dir=shift1,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_s9001,
    )
    assert r3.manifest["dataset_fingerprint"] == r2.manifest["dataset_fingerprint"]
    assert r3.manifest["new_admitted_episodes"] == 0
    assert r3.manifest["duplicate_skipped_episodes"] == 3
    assert all(d["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value for d in r3.decisions_this_run)


def test_scoped_lineage_prevents_bare_ep_0012_cross_shift_linking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Lineage pointers (parent_episode_id / derived_from_episode_id / source_episode_id) MUST
    match scoped (source_archive/session_id, parent_id) or aligned specimen/hash lineage so bare
    ep_0012 in a new shift never cross-links to an unrelated shift's or historical holdout's ep_0012."""
    hist_path, _ = _write_canonical_historical_splits(
        tmp_path,
        monkeypatch,
        bucket_injections={"untouched_final_holdout": ["ep_0012"]},
    )
    reg_dir = tmp_path / "prod_registry"

    # Shift 1 records ep_0012 for BK1
    shift1 = tmp_path / "shift_lineage_01"
    _write_physical_episode(
        shift1,
        episode_id="ep_0012",
        class_key="croissant|verified_fresh",
        seed=8301,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_lin_01"},
    )
    compat_lin = _scoped_compat(
        session_ids=("sess_lin_01", "sess_lin_02", "sess_lin_03"),
        evidence="test_scoped_lineage",
    )
    r1 = admit_prospective_cohort(
        shifts_dir=shift1,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_lin,
    )
    assert r1.manifest["total_admitted_episodes"] == 1

    # Shift 2 has:
    #  - ep_0012 (brand new specimen BK2) -> ADMITTED
    #  - ep_s2_child (same shift, parent_episode_id='ep_0012') -> derivative_parent_episode_leakage
    #    (linked to Shift 2's ep_0012, NOT historical_derivative_parent_leakage!)
    shift2 = tmp_path / "shift_lineage_02"
    _write_physical_episode(
        shift2,
        episode_id="ep_0012",
        class_key="soft_bun|verified_fresh",
        seed=8302,
        physical_specimen_id="BAG=BK2-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK2",
        production_batch_id="B_BK2_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_lin_02"},
    )
    _write_physical_episode(
        shift2,
        episode_id="ep_s2_child",
        class_key="soft_bun|verified_fresh",
        seed=8303,
        physical_specimen_id="BAG=BK2-BKG01-L02-P01F|AGE_H=0",
        bakery_id="BK2",
        production_batch_id="B_BK2_01",
        pack_id="BKG01",
        loaf_id="L02",
        slice_id="P01F",
        extra_meta={"session_id": "sess_lin_02", "parent_episode_id": "ep_0012"},
    )
    r2 = admit_prospective_cohort(
        shifts_dir=shift2,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_lin,
    )
    by_ep2 = {d["episode_id"]: d for d in r2.decisions_this_run}
    assert by_ep2["ep_0012"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )
    assert by_ep2["ep_s2_child"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "derivative_parent_episode_leakage" in by_ep2["ep_s2_child"]["reason_codes"]
    assert "historical_derivative_parent_leakage" not in by_ep2["ep_s2_child"]["reason_codes"]

    # Shift 3 has NO ep_0012 of its own:
    #  - ep_s3_unlinked references bare parent_episode_id='ep_0012' with unrelated specimen BK3 ->
    #    MUST NOT cross-link to Shift 1/2 or historical ep_0012 (blocked as unlinked only!)
    #  - ep_s3_aligned references parent_episode_id='ep_0012' AND aligns on BK1's specimen ->
    #    MUST link to Shift 1's ep_0012 as derivative_parent_episode_leakage!
    shift3 = tmp_path / "shift_lineage_03"
    _write_physical_episode(
        shift3,
        episode_id="ep_s3_unlinked",
        class_key="white_sandwich_bread|verified_fresh",
        seed=8304,
        physical_specimen_id="BAG=BK3-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK3",
        production_batch_id="B_BK3_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_lin_03", "parent_episode_id": "ep_0012"},
    )
    _write_physical_episode(
        shift3,
        episode_id="ep_s3_aligned",
        class_key="croissant|verified_fresh",
        seed=8305,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_lin_03", "source_episode_id": "ep_0012"},
    )
    r3 = admit_prospective_cohort(
        shifts_dir=shift3,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_lin,
    )
    by_ep3 = {d["episode_id"]: d for d in r3.decisions_this_run}
    assert by_ep3["ep_s3_unlinked"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "derivative_parent_episode_unlinked_blocked" in by_ep3["ep_s3_unlinked"]["reason_codes"]
    assert "derivative_parent_episode_leakage" not in by_ep3["ep_s3_unlinked"]["reason_codes"]
    assert "historical_derivative_parent_leakage" not in by_ep3["ep_s3_unlinked"]["reason_codes"]

    assert by_ep3["ep_s3_aligned"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "derivative_parent_episode_leakage" in by_ep3["ep_s3_aligned"]["reason_codes"]


def test_scoped_episode_id_content_conflict_quarantined_after_folder_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """If a worker resets a local shift folder on the same day and restarts numbering so
    Shift B reuses the exact same path, session_id, and episode_id ('ep_0012') with a
    DIFFERENT tactile hash, Pass 1a MUST quarantine it as 'scoped_episode_id_content_conflict'
    rather than silently dropping it as DUPLICATE_SKIPPED, while re-ingesting the same
    scoped ID with the same tactile hash remains DUPLICATE_SKIPPED."""
    hist_path, _ = _write_canonical_historical_splits(tmp_path, monkeypatch)
    reg_dir = tmp_path / "prod_registry"
    shift_dir = tmp_path / "shift_same_day"

    # Shift A: admit ep_0012 under session 'sess_2027_01_01'
    _, _, sha_a, active_a = _write_physical_episode(
        shift_dir,
        episode_id="ep_0012",
        class_key="croissant|verified_fresh",
        seed=8401,
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK1",
        production_batch_id="B_BK1_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        extra_meta={"session_id": "sess_2027_01_01"},
    )

    compat_conflict = _scoped_compat(
        session_ids=("sess_2027_01_01",),
        evidence="test_scoped_content_conflict",
    )
    r1 = admit_prospective_cohort(
        shifts_dir=shift_dir,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_conflict,
    )
    assert r1.manifest["total_admitted_episodes"] == 1
    assert r1.manifest["total_quarantined_episodes"] == 0

    # Re-ingest Shift A unchanged (same scoped ID + same tactile hash) -> DUPLICATE_SKIPPED
    r2 = admit_prospective_cohort(
        shifts_dir=shift_dir,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_conflict,
    )
    assert len(r2.decisions_this_run) == 1
    assert r2.decisions_this_run[0]["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value
    assert "duplicate_scoped_episode_id" in r2.decisions_this_run[0]["reason_codes"]
    assert "duplicate_raw_tactile_sha256" in r2.decisions_this_run[0]["reason_codes"]
    assert r2.manifest["dataset_fingerprint"] == r1.manifest["dataset_fingerprint"]
    assert r2.manifest["duplicate_skipped_episodes"] == 1
    assert r2.manifest["quarantined_episodes_this_run"] == 0

    # Simulate local shift folder reset -> Shift B writes at the EXACT same path, session_id,
    # and episode_id ('ep_0012'), but with DIFFERENT tactile content (new specimen / hash).
    shutil.rmtree(shift_dir)
    _, _, sha_b, active_b = _write_physical_episode(
        shift_dir,
        episode_id="ep_0012",
        class_key="soft_bun|verified_stale",
        seed=8499,
        physical_specimen_id="BAG=BK2-BKG01-L01-P01F|AGE_H=24",
        bakery_id="BK2",
        production_batch_id="B_BK2_01",
        pack_id="BKG01",
        loaf_id="L01",
        slice_id="P01F",
        age_hours=24.0,
        extra_meta={"session_id": "sess_2027_01_01"},
    )
    assert sha_b != sha_a
    assert active_b != active_a

    r3 = admit_prospective_cohort(
        shifts_dir=shift_dir,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_conflict,
    )
    assert len(r3.decisions_this_run) == 1
    dec_b = r3.decisions_this_run[0]
    assert dec_b["episode_id"] == "ep_0012"
    assert dec_b["decision"] == EligibilityDecision.QUARANTINED.value
    assert dec_b["partition"] == ProspectivePartition.QUARANTINE.value
    assert dec_b["reason_codes"] == ["scoped_episode_id_content_conflict"]
    assert r3.manifest["new_admitted_episodes"] == 0
    assert r3.manifest["duplicate_skipped_episodes"] == 0
    assert r3.manifest["quarantined_episodes_this_run"] == 1
    assert r3.manifest["total_admitted_episodes"] == 1
    assert r3.manifest["total_quarantined_episodes"] == 1
    assert r3.manifest["dataset_fingerprint"] == r1.manifest["dataset_fingerprint"]
    assert r3.manifest["quarantine_reason_breakdown"]["this_run"]["scoped_episode_id_content_conflict"] == 1

    # Re-ingesting Shift B unchanged is idempotent (same scoped ID + already-recorded Shift B hash)
    r4 = admit_prospective_cohort(
        shifts_dir=shift_dir,
        hf_revision=VALID_COMMIT_SHA_2,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=compat_conflict,
    )
    assert len(r4.decisions_this_run) == 1
    assert r4.decisions_this_run[0]["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value
    assert r4.manifest["quarantined_episodes_this_run"] == 0
    assert r4.manifest["total_quarantined_episodes"] == 1
    assert r4.manifest["dataset_fingerprint"] == r1.manifest["dataset_fingerprint"]


# ---------------------------------------------------------------------------
# P0-A Regression Tests: Pre-Contact Buffer & Calibrated-Wrench Ingestion QC
# ---------------------------------------------------------------------------


def _trim_to_strong_contact_onset(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    met: np.ndarray,
    *,
    min_onset_fz: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice a synthesized episode so frame 0 starts directly in strong contact (>= min_onset_fz),
    matching 43191c8f / f5e872b4 unbuffered worker_mode recordings (pre_contact_frames == 0).
    """
    fz_max = np.max(np.clip(wr[:, :, 2], 0.0, None), axis=1)
    hits = np.flatnonzero(fz_max >= min_onset_fz)
    assert hits.size > 0
    s = int(hits[0])
    ts_sub = (ts[s:] - ts[s]).astype(np.float64)
    return ts_sub, tax[s:].copy(), wr[s:].copy(), met[s:].copy()


def test_p0a_strong_initial_contact_without_pre_contact_buffer_admitted(tmp_path: Path):
    """P0-A: Valid strong initial contact (head_fz > 0.45 N) without pre-contact buffer + clean release -> ADMITTED."""
    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"

    ts, tax, wr, met = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9101)
    ts_c, tax_c, wr_c, met_c = _trim_to_strong_contact_onset(ts, tax, wr, met, min_onset_fz=0.90)
    assert float(np.mean(np.max(wr_c[:3, :, 2], axis=1))) > 0.85
    assert float(np.mean(np.max(wr_c[-3:, :, 2], axis=1))) < 0.25

    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_unbuffered_strong_onset",
        physical_specimen_id="BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        custom_arrays=(ts_c, tax_c, wr_c, met_c),
        extra_meta={"calibrated_wrench_n": wr_c.tolist()},
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01",),
            evidence="test_p0a_unbuffered_strong_onset",
        ),
    )
    dec = res.decisions_this_run[0]
    assert dec["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), f"Valid unbuffered strong onset should be ADMITTED, got {dec}"


def test_p0a_strong_initial_contact_with_pre_contact_buffer_and_drift_detection(tmp_path: Path):
    """P0-A: Buffered recording with clean pre_contact_frames -> ADMITTED; elevated pre_contact_frames -> QUARANTINED."""
    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"

    # Build a 12-frame unloaded pre-contact prefix followed by immediate strong contact (> 1.0 N)
    ts, tax, wr, met = synthesize_tactile_episode(class_key="soft_bun|verified_fresh", seed=9102)
    ts_c, tax_c, wr_c, met_c = _trim_to_strong_contact_onset(ts, tax, wr, met, min_onset_fz=0.90)
    n_pre = 12
    dt = 1.0 / 91.0
    pre_ts = np.arange(n_pre, dtype=np.float64) * dt
    full_ts = np.concatenate([pre_ts, ts_c + n_pre * dt])
    pre_tax = np.zeros((n_pre, tax_c.shape[1], tax_c.shape[2], tax_c.shape[3]), dtype=tax_c.dtype)
    pre_wr = np.full((n_pre, wr_c.shape[1], 3), 0.02, dtype=np.float32)
    pre_met = np.zeros((n_pre, met_c.shape[1], 3), dtype=np.float32)

    good_tax = np.concatenate([pre_tax, tax_c], axis=0)
    good_wr = np.concatenate([pre_wr, wr_c], axis=0)
    good_met = np.concatenate([pre_met, met_c], axis=0)

    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_buffered_clean",
        physical_specimen_id="BAG=BK1-BKG01-L02-P01F|AGE_H=0",
        custom_arrays=(full_ts, good_tax, good_wr, good_met),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": good_wr.tolist(),
        },
    )

    # Genuinely elevated unloaded baseline (> 0.45 N) on pre_contact_frames -> QUARANTINED as drift
    # Use a distinct recording seed so active_contact_tactile_sha256 does not deduplicate against good_wr.
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="soft_bun|verified_fresh", seed=9103)
    ts2_c, tax2_c, wr2_c, met2_c = _trim_to_strong_contact_onset(ts2, tax2, wr2, met2, min_onset_fz=0.90)
    full_ts2 = np.concatenate([pre_ts, ts2_c + n_pre * dt])
    bad_tax = np.concatenate([pre_tax, tax2_c], axis=0)
    bad_wr = np.concatenate([pre_wr, wr2_c], axis=0)
    bad_met = np.concatenate([pre_met, met2_c], axis=0)
    bad_wr[:n_pre, 0, 2] = 0.80
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_buffered_elevated_pre_drift",
        physical_specimen_id="BAG=BK1-BKG01-L03-P01F|AGE_H=0",
        custom_arrays=(full_ts2, bad_tax, bad_wr, bad_met),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": bad_wr.tolist(),
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01",),
            evidence="test_p0a_buffered_drift",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}
    assert by_ep["ep_p0a_buffered_clean"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )
    assert by_ep["ep_p0a_buffered_elevated_pre_drift"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_elevated_baseline:Index-Tip" in by_ep["ep_p0a_buffered_elevated_pre_drift"]["reason_codes"]


def test_p0a_preserves_post_release_drift_incomplete_release_dead_and_saturation_and_uses_calibrated_wrench(
    tmp_path: Path,
):
    """P0-A: Genuine post-release drift, incomplete release, dead channel, and raw saturation STILL quarantine;
    valid tared calibrated_wrench_n matching live worker QC is ADMITTED.
    """
    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"

    # 1. Raw wrench has a valid 0.30 N untared resting offset (<= DEFAULT_UNLOADED_FORCE_THRESHOLD_N=0.35 N),
    # lifting raw post-release tail above 0.45 N, while calibrated_wrench_n cleanly tares it via
    # SoftwareTare.apply -> ADMITTED
    ts0, tax0, wr0, met0 = synthesize_tactile_episode(class_key="croissant|verified_stale", seed=9110)
    ts0, tax0, wr0, met0 = _trim_to_strong_contact_onset(ts0, tax0, wr0, met0, min_onset_fz=0.90)
    wr0[-5:, 1, 2] = 0.20  # clean calibrated tail (0.20 N), whereas untared raw tail is 0.50 N (> 0.45 N!)
    raw_offset_wr = wr0.copy()
    raw_offset_wr[:, 1, 2] += 0.30
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_calibrated_tared_ok",
        physical_specimen_id="BAG=BK1-BKG02-L01-P01F|AGE_H=0",
        custom_arrays=(ts0, tax0, raw_offset_wr, met0),
        extra_meta={"calibrated_wrench_n": wr0.tolist()},
    )

    # 2. Genuinely elevated post-release baseline on unbuffered recording (tail_fz > 0.45 N) -> QUARANTINED
    ts1, tax1, wr1, met1 = synthesize_tactile_episode(class_key="soft_bun|verified_stale", seed=9111)
    ts1, tax1, wr1, met1 = _trim_to_strong_contact_onset(ts1, tax1, wr1, met1, min_onset_fz=0.80)
    wr1[-5:, 2, 2] = 0.78
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_elevated_post_release",
        physical_specimen_id="BAG=BK1-BKG02-L02-P01F|AGE_H=0",
        custom_arrays=(ts1, tax1, wr1, met1),
        extra_meta={"calibrated_wrench_n": wr1.tolist()},
    )

    # 3. Incomplete release -> QUARANTINED
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_fresh", seed=9112)
    wr2[-12:, :, 2] = np.maximum(wr2[-12:, :, 2], 1.4)
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_incomplete_release",
        physical_specimen_id="BAG=BK1-BKG02-L03-P01F|AGE_H=0",
        custom_arrays=(ts2, tax2, wr2, met2),
        extra_meta={"calibrated_wrench_n": wr2.tolist()},
    )

    # 4. Dead sensor channel -> QUARANTINED
    ts3, tax3, wr3, met3 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_stale", seed=9113)
    wr3[:, 3, :] = 0.0
    tax3[:, 3, :, :] = 0
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_dead_channel",
        physical_specimen_id="BAG=BK1-BKG02-L04-P01F|AGE_H=0",
        custom_arrays=(ts3, tax3, wr3, met3),
        extra_meta={"calibrated_wrench_n": wr3.tolist()},
    )

    # 5. Hardware saturation rail on raw wrench (even with a valid 0.30 N tare offset that pulls
    #    calibrated Fz below 24.5 N) -> QUARANTINED
    ts4, tax4, wr4, met4 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9114)
    raw_sat = wr4.copy()
    raw_sat[20:40, 0, 2] = 24.7
    cal_sat = raw_sat.copy()
    cal_sat[:, 0, 2] = np.maximum(0.0, raw_sat[:, 0, 2] - 0.30)  # 24.4 N < 24.5 N after valid tare!
    _write_physical_episode(
        shifts,
        episode_id="ep_p0a_raw_saturation",
        physical_specimen_id="BAG=BK1-BKG02-L05-P01F|AGE_H=0",
        custom_arrays=(ts4, tax4, raw_sat, met4),
        extra_meta={"calibrated_wrench_n": cal_sat.tolist()},
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01",),
            evidence="test_p0a_post_release_and_tare",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    assert by_ep["ep_p0a_calibrated_tared_ok"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )
    assert by_ep["ep_p0a_elevated_post_release"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_elevated_baseline:Ring-Tip" in by_ep["ep_p0a_elevated_post_release"]["reason_codes"]

    assert by_ep["ep_p0a_incomplete_release"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "qc:incomplete_release" in by_ep["ep_p0a_incomplete_release"]["reason_codes"]

    assert by_ep["ep_p0a_dead_channel"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert "dead_channel_zero_stuck:Little-Tip" in by_ep["ep_p0a_dead_channel"]["reason_codes"]

    assert by_ep["ep_p0a_raw_saturation"]["decision"] == EligibilityDecision.QUARANTINED.value
    assert any(
        r in ("saturated_channel:Index-Tip", "qc:excessive_sensor_saturation")
        for r in by_ep["ep_p0a_raw_saturation"]["reason_codes"]
    )


def test_p0a_worker_mode_pre_contact_buffer_metadata_and_duration(tmp_path: Path):
    """P0-A: WorkerModeController prepends unloaded pre-contact frames and persists metadata."""
    from paxini_grip.batch_collection import BatchCollectionSession
    from paxini_grip.worker_hardware import HardwareFrameSample
    from paxini_grip.worker_mode import (
        AudioFeedback,
        WorkerDatasetSink,
        WorkerModeController,
        WorkerQualityConfig,
    )

    fingers = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    dt = 1.0 / 91.0
    sink = WorkerDatasetSink(tmp_path / "shift")
    session = BatchCollectionSession(tmp_path / "batch", worker_id="glove_01")
    ctrl = WorkerModeController(
        session,
        audio=AudioFeedback(enabled=False),
        episode_sink=sink,
        quality=WorkerQualityConfig(pre_contact_buffer_frames=10),
    )
    ctrl.on_glove_connected(fingers, ports=["/dev/cu.usbmodemTEST"], now=0.0)

    t = 0.0
    rest_pts = [(0, 0, 0)] * 85
    for _ in range(int(2.4 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.05) for n in fingers},
                distributed_lsb={n: list(rest_pts) for n in fingers},
            ),
            t,
        )
    assert ctrl.calibration_status == "ready"
    ctrl.handle_scan("PROD=croissant|BATCH=B20270101-01|COND=verified_fresh|TARGET=2", now=t)
    # Idle frames before contact (populates the 10-frame pre-contact ring buffer)
    for _ in range(int(2.0 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.06) for n in fingers},
                distributed_lsb={n: list(rest_pts) for n in fingers},
            ),
            t,
        )

    pinch_pts = [(0, 0, 14)] * 16 + [(0, 0, 0)] * 69
    for _ in range(int(0.55 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.2, 0.0, 2.2) for n in fingers},
                distributed_lsb={n: list(pinch_pts) for n in fingers},
            ),
            t,
        )
    for _ in range(int(0.35 / dt)):
        t += dt
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.05) for n in fingers},
                distributed_lsb={n: list(rest_pts) for n in fingers},
            ),
            t,
        )

    eps = session.episodes()
    assert len(eps) == 1 and eps[0].accepted is True
    meta_path = Path(eps[0].data_ref).with_name(f"{Path(eps[0].data_ref).stem}_meta.json")
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert saved_meta["pre_contact_frames"] == 10
    assert set(saved_meta["pre_contact_baseline_fz_n"].keys()) == set(fingers)
    assert all(v <= 0.1 for v in saved_meta["pre_contact_baseline_fz_n"].values())
    assert set(saved_meta["post_release_recovery_fz_n"].keys()) == set(fingers)
    assert all(v <= 0.1 for v in saved_meta["post_release_recovery_fz_n"].values())


def test_p0a_calibrated_wrench_consistency_blocks_spoofing_and_accepts_valid_tare(tmp_path: Path):
    """PR #37 guard: spoofed calibrated_wrench_n cannot mask raw incomplete release or drift;
    legitimate constant SoftwareTare (<= 0.35 N) with matching tare_offset ADMITS cleanly.
    """
    from paxini_grip.tare import SoftwareTare

    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"
    fingers = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")

    # 1. Spoofed clean calibrated_wrench_n over dirty raw incomplete release (raw tail 1.4 N)
    #    -> QUARANTINED with calibrated_wrench_inconsistent AND qc:incomplete_release
    ts1, tax1, wr1_clean, met1 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9201)
    ts1, tax1, wr1_clean, met1 = _trim_to_strong_contact_onset(ts1, tax1, wr1_clean, met1, min_onset_fz=0.90)
    wr1_dirty_raw = wr1_clean.copy()
    wr1_dirty_raw[-12:, :, 2] = np.maximum(wr1_dirty_raw[-12:, :, 2], 1.4)
    _write_physical_episode(
        shifts,
        episode_id="ep_spoof_incomplete_release",
        physical_specimen_id="BAG=BK2-BKG01-L01-P01F|AGE_H=0",
        custom_arrays=(ts1, tax1, wr1_dirty_raw, met1),
        extra_meta={"calibrated_wrench_n": wr1_clean.tolist()},
    )

    # 2. Spoofed clean calibrated_wrench_n over dirty raw post-release drift (raw tail 0.78 N)
    #    -> QUARANTINED with calibrated_wrench_inconsistent AND sensor_drift_elevated_baseline
    ts2, tax2, wr2_clean, met2 = synthesize_tactile_episode(class_key="soft_bun|verified_stale", seed=9202)
    ts2, tax2, wr2_clean, met2 = _trim_to_strong_contact_onset(ts2, tax2, wr2_clean, met2, min_onset_fz=0.90)
    wr2_dirty_raw = wr2_clean.copy()
    wr2_dirty_raw[-5:, 2, 2] = 0.78
    _write_physical_episode(
        shifts,
        episode_id="ep_spoof_post_release_drift",
        physical_specimen_id="BAG=BK2-BKG01-L02-P01F|AGE_H=0",
        custom_arrays=(ts2, tax2, wr2_dirty_raw, met2),
        extra_meta={"calibrated_wrench_n": wr2_clean.tolist()},
    )

    # 3. Spoofed excessive constant offset (0.65 N > 0.35 + 0.05 N) -> QUARANTINED with calibrated_wrench_inconsistent
    ts3, tax3, wr3_clean, met3 = synthesize_tactile_episode(class_key="croissant|verified_stale", seed=9203)
    ts3, tax3, wr3_clean, met3 = _trim_to_strong_contact_onset(ts3, tax3, wr3_clean, met3, min_onset_fz=0.90)
    wr3_raw_excess = wr3_clean.copy()
    wr3_raw_excess[:, 1, 2] += 0.65
    _write_physical_episode(
        shifts,
        episode_id="ep_spoof_excess_constant_offset",
        physical_specimen_id="BAG=BK2-BKG01-L03-P01F|AGE_H=0",
        custom_arrays=(ts3, tax3, wr3_raw_excess, met3),
        extra_meta={"calibrated_wrench_n": wr3_clean.tolist()},
    )

    # 4. Mismatched calibration_and_sensor_health.tare_offset -> QUARANTINED with calibrated_wrench_inconsistent
    ts4, tax4, wr4_clean, met4 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_fresh", seed=9204)
    ts4, tax4, wr4_clean, met4 = _trim_to_strong_contact_onset(ts4, tax4, wr4_clean, met4, min_onset_fz=0.90)
    wr4_raw = wr4_clean.copy()
    wr4_raw[:, 0, 2] += 0.25
    wr4_cal = wr4_raw.copy()
    wr4_cal[:, 0, 2] = np.maximum(0.0, wr4_raw[:, 0, 2] - 0.25)
    _write_physical_episode(
        shifts,
        episode_id="ep_spoof_tare_meta_mismatch",
        physical_specimen_id="BAG=BK2-BKG01-L04-P01F|AGE_H=0",
        custom_arrays=(ts4, tax4, wr4_raw, met4),
        extra_meta={
            "calibrated_wrench_n": wr4_cal.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_mismatch",
                "calibration_valid": True,
                "tare_offset": {
                    "Index-Tip": [0.0, 0.0, 0.02],  # claims 0.02 N, actual subtraction was 0.25 N!
                    "Middle-Tip": [0.0, 0.0, 0.0],
                    "Ring-Tip": [0.0, 0.0, 0.0],
                    "Little-Tip": [0.0, 0.0, 0.0],
                },
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    # 5. Legitimate constant SoftwareTare (0.25 N offset with clamped-at-0 frames and matching tare_offset)
    #    -> uses calibrated_wrench_n cleanly and ADMITS
    ts5, tax5, wr5_base, met5 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_stale", seed=9205)
    ts5, tax5, wr5_base, met5 = _trim_to_strong_contact_onset(ts5, tax5, wr5_base, met5, min_onset_fz=0.90)
    # Elevate raw tail to 0.48 N (> 0.45 N) via a valid 0.25 N resting offset so raw WOULD fail without tare,
    # and include a near-zero frame on Little-Tip that gets clamped to 0.0 by SoftwareTare.apply.
    wr5_base[-5:, 1, 2] = 0.23
    wr5_base[-3:, 3, 2] = 0.0
    tare_vecs = {
        "Index-Tip": (0.05, -0.04, 0.15),
        "Middle-Tip": (-0.02, 0.03, 0.25),
        "Ring-Tip": (0.0, 0.0, 0.10),
        "Little-Tip": (0.01, -0.01, 0.25),
    }
    wr5_raw = wr5_base.copy()
    for fi, fname in enumerate(fingers):
        ox, oy, oz = tare_vecs[fname]
        wr5_raw[:, fi, 0] += ox
        wr5_raw[:, fi, 1] += oy
        wr5_raw[:, fi, 2] += oz
    # Make last 3 frames of Little-Tip raw_fz = 0.12 N (< oz=0.25 N) so SoftwareTare clamps them to 0.0
    wr5_raw[-3:, 3, 2] = 0.12

    tare = SoftwareTare()
    dummy_dist = np.zeros((85, 3), dtype=np.float32)
    for fname, vec in tare_vecs.items():
        tare.set_zero(fname, vec, dummy_dist)
    wr5_cal = np.zeros_like(wr5_raw)
    for ti in range(wr5_raw.shape[0]):
        for fi, fname in enumerate(fingers):
            res_f, _ = tare.apply(
                fname,
                (float(wr5_raw[ti, fi, 0]), float(wr5_raw[ti, fi, 1]), float(wr5_raw[ti, fi, 2])),
                dummy_dist,
                auto_track=False,
            )
            wr5_cal[ti, fi, :] = res_f

    _write_physical_episode(
        shifts,
        episode_id="ep_valid_software_tare_admit",
        physical_specimen_id="BAG=BK2-BKG01-L05-P01F|AGE_H=0",
        custom_arrays=(ts5, tax5, wr5_raw, met5),
        extra_meta={
            "calibrated_wrench_n": wr5_cal.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_valid_025",
                "calibration_valid": True,
                "tare_offset": {f: list(v) for f, v in tare_vecs.items()},
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01",),
            evidence="test_p0a_cal_wrench_consistency",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    d1 = by_ep["ep_spoof_incomplete_release"]
    assert d1["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d1["reason_codes"]
    assert "qc:incomplete_release" in d1["reason_codes"]

    d2 = by_ep["ep_spoof_post_release_drift"]
    assert d2["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d2["reason_codes"]
    assert "sensor_drift_elevated_baseline:Ring-Tip" in d2["reason_codes"]

    d3 = by_ep["ep_spoof_excess_constant_offset"]
    assert d3["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d3["reason_codes"]

    d4 = by_ep["ep_spoof_tare_meta_mismatch"]
    assert d4["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d4["reason_codes"]

    d5 = by_ep["ep_valid_software_tare_admit"]
    assert d5["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), f"Valid 0.25 N SoftwareTare should ADMIT, got {d5}"


def test_p0a_unbuffered_leading_zero_taxel_drift_and_legacy_pre_contact_baseline_meta(tmp_path: Path):
    """PR #37 non-blocking note 1 + legacy pre_contact_baseline_fz_n metadata path."""
    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"
    fingers = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    dt = 1.0 / 91.0

    # 1. pre_contact_frames == 0 with leading zero-hot-taxel frames (all taxels < 3 LSB) AND
    #    elevated fz = 0.72 N on Index-Tip, even though post-release tail recovers to ~0.05 N
    #    -> QUARANTINED with sensor_drift_elevated_baseline:Index-Tip
    ts1, tax1, wr1, met1 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9211)
    ts1_c, tax1_c, wr1_c, met1_c = _trim_to_strong_contact_onset(ts1, tax1, wr1, met1, min_onset_fz=0.90)
    n_lead = 8
    lead_ts = np.arange(n_lead, dtype=np.float64) * dt
    full_ts1 = np.concatenate([lead_ts, ts1_c + n_lead * dt])
    lead_tax1 = np.zeros((n_lead, tax1_c.shape[1], tax1_c.shape[2], tax1_c.shape[3]), dtype=tax1_c.dtype)
    lead_wr1 = np.full((n_lead, wr1_c.shape[1], 3), 0.03, dtype=np.float32)
    lead_wr1[:, 0, 2] = 0.72  # elevated baseline while 0 hot taxels!
    lead_met1 = np.zeros((n_lead, met1_c.shape[1], 3), dtype=np.float32)
    full_tax1 = np.concatenate([lead_tax1, tax1_c], axis=0)
    full_wr1 = np.concatenate([lead_wr1, wr1_c], axis=0)
    full_met1 = np.concatenate([lead_met1, met1_c], axis=0)
    _write_physical_episode(
        shifts,
        episode_id="ep_unbuffered_zero_taxel_elevated_lead",
        physical_specimen_id="BAG=BK2-BKG02-L01-P01F|AGE_H=0",
        custom_arrays=(full_ts1, full_tax1, full_wr1, full_met1),
        extra_meta={"calibrated_wrench_n": full_wr1.tolist()},
    )

    # 2. Legacy pre_contact_baseline_fz_n metadata path: pre_contact_frames == 0, strong contact
    #    onset and clean release, but pre_contact_baseline_fz_n reports 0.62 N on Middle-Tip -> QUARANTINED
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="soft_bun|verified_fresh", seed=9212)
    ts2_c, tax2_c, wr2_c, met2_c = _trim_to_strong_contact_onset(ts2, tax2, wr2, met2, min_onset_fz=0.90)
    _write_physical_episode(
        shifts,
        episode_id="ep_legacy_pre_baseline_meta_elevated",
        physical_specimen_id="BAG=BK2-BKG02-L02-P01F|AGE_H=0",
        custom_arrays=(ts2_c, tax2_c, wr2_c, met2_c),
        extra_meta={
            "calibrated_wrench_n": wr2_c.tolist(),
            "pre_contact_baseline_fz_n": {
                "Index-Tip": 0.08,
                "Middle-Tip": 0.62,
                "Ring-Tip": 0.05,
                "Little-Tip": 0.04,
            },
        },
    )

    # 3. Legacy pre_contact_baseline_fz_n metadata path: all fingers <= 0.45 N -> ADMITTED
    ts3, tax3, wr3, met3 = synthesize_tactile_episode(class_key="soft_bun|verified_stale", seed=9213)
    ts3_c, tax3_c, wr3_c, met3_c = _trim_to_strong_contact_onset(ts3, tax3, wr3, met3, min_onset_fz=0.90)
    _write_physical_episode(
        shifts,
        episode_id="ep_legacy_pre_baseline_meta_clean",
        physical_specimen_id="BAG=BK2-BKG02-L03-P01F|AGE_H=0",
        custom_arrays=(ts3_c, tax3_c, wr3_c, met3_c),
        extra_meta={
            "calibrated_wrench_n": wr3_c.tolist(),
            "pre_contact_baseline_fz_n": {f: 0.12 for f in fingers},
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK1_01",),
            evidence="test_p0a_unbuffered_zero_taxel",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    d1 = by_ep["ep_unbuffered_zero_taxel_elevated_lead"]
    assert d1["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_elevated_baseline:Index-Tip" in d1["reason_codes"]

    d2 = by_ep["ep_legacy_pre_baseline_meta_elevated"]
    assert d2["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_elevated_baseline:Middle-Tip" in d2["reason_codes"]

    d3 = by_ep["ep_legacy_pre_baseline_meta_clean"]
    assert d3["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), f"Clean legacy pre_contact_baseline_fz_n should ADMIT, got {d3}"


def test_p0a_buffered_clamp_spoof_rejected_and_genuine_buffered_tare_admitted(tmp_path: Path):
    """PR #37 regression: forged positive Fz tare offset larger than raw pre-contact baseline
    cannot use max(0, raw_fz - oz) clamping to mask post-contact drift; tightened 0.36 N Fz
    bound rejects 0.38 N while genuine buffered tare (including valid shear <= 0.60 N) admits.
    """
    from paxini_grip.tare import SoftwareTare

    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"
    fingers = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    n_pre = 21
    dt = 1.0 / 91.0

    # 1. Exact buffered clamp-spoof case:
    #    pre_contact_frames=21, raw pre-contact Fz ~0.04 N, raw tail ~0.75 N,
    #    fake cal = max(0, raw_fz - 0.35) with matching tare_offset=0.35
    #    (would zero out pre-contact and shrink tail 0.75 -> 0.40 N to bypass drift!)
    #    -> MUST be QUARANTINED with calibrated_wrench_inconsistent AND sensor_drift_post_contact_shift
    ts1, tax1, wr1, met1 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9301)
    ts1_c, tax1_c, wr1_c, met1_c = _trim_to_strong_contact_onset(ts1, tax1, wr1, met1, min_onset_fz=0.90)
    pre_ts = np.arange(n_pre, dtype=np.float64) * dt
    pre_tax = np.zeros((n_pre, tax1_c.shape[1], tax1_c.shape[2], tax1_c.shape[3]), dtype=tax1_c.dtype)
    pre_wr1 = np.zeros((n_pre, wr1_c.shape[1], 3), dtype=np.float32)
    pre_wr1[:, :, 2] = 0.04
    pre_met = np.zeros((n_pre, met1_c.shape[1], 3), dtype=np.float32)

    raw_ts1 = np.concatenate([pre_ts, ts1_c + n_pre * dt])
    raw_tax1 = np.concatenate([pre_tax, tax1_c], axis=0)
    raw_wr1 = np.concatenate([pre_wr1, wr1_c], axis=0)
    raw_met1 = np.concatenate([pre_met, met1_c], axis=0)
    raw_wr1[-5:, 0, 2] = 0.75

    fake_cal1 = raw_wr1.copy()
    fake_cal1[:, 0, 2] = np.maximum(0.0, raw_wr1[:, 0, 2] - 0.35)
    _write_physical_episode(
        shifts,
        episode_id="ep_buffered_clamp_spoof",
        physical_specimen_id="BAG=BK3-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK3",
        production_batch_id="B_BK3_01",
        custom_arrays=(raw_ts1, raw_tax1, raw_wr1, raw_met1),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": fake_cal1.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_forged_035",
                "calibration_valid": True,
                "tare_offset": {
                    "Index-Tip": [0.0, 0.0, 0.35],
                    "Middle-Tip": [0.0, 0.0, 0.0],
                    "Ring-Tip": [0.0, 0.0, 0.0],
                    "Little-Tip": [0.0, 0.0, 0.0],
                },
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    # 2. Genuine buffered recording: pre_contact_frames=21, raw pre-contact Fz ~0.25 N
    #    (plus legitimate shear offsets 0.45 / -0.42 N <= 0.60 N) and matching tare_offset
    #    applied via SoftwareTare -> MUST ADMIT cleanly
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="soft_bun|verified_fresh", seed=9302)
    ts2_c, tax2_c, wr2_c, met2_c = _trim_to_strong_contact_onset(ts2, tax2, wr2, met2, min_onset_fz=0.90)
    pre_wr2 = np.zeros((n_pre, wr2_c.shape[1], 3), dtype=np.float32)
    pre_wr2[:, :, 2] = 0.02

    base_ts2 = np.concatenate([pre_ts, ts2_c + n_pre * dt])
    base_tax2 = np.concatenate([pre_tax, tax2_c], axis=0)
    base_wr2 = np.concatenate([pre_wr2, wr2_c], axis=0)
    base_met2 = np.concatenate([pre_met, met2_c], axis=0)
    base_wr2[:n_pre, 0, :] = 0.0
    base_wr2[-5:, 0, 2] = 0.05

    tare_vecs2 = {
        "Index-Tip": (0.45, -0.42, 0.25),
        "Middle-Tip": (0.0, 0.0, 0.02),
        "Ring-Tip": (0.0, 0.0, 0.02),
        "Little-Tip": (0.0, 0.0, 0.02),
    }
    raw_wr2 = base_wr2.copy()
    for fi, fname in enumerate(fingers):
        ox, oy, oz = tare_vecs2[fname]
        raw_wr2[:, fi, 0] += ox
        raw_wr2[:, fi, 1] += oy
        raw_wr2[:, fi, 2] += oz

    tare = SoftwareTare()
    dummy_dist = np.zeros((85, 3), dtype=np.float32)
    for fname, vec in tare_vecs2.items():
        tare.set_zero(fname, vec, dummy_dist)
    cal_wr2 = np.zeros_like(raw_wr2)
    for ti in range(raw_wr2.shape[0]):
        for fi, fname in enumerate(fingers):
            res_f, _ = tare.apply(
                fname,
                (float(raw_wr2[ti, fi, 0]), float(raw_wr2[ti, fi, 1]), float(raw_wr2[ti, fi, 2])),
                dummy_dist,
                auto_track=False,
            )
            cal_wr2[ti, fi, :] = res_f

    _write_physical_episode(
        shifts,
        episode_id="ep_buffered_genuine_tare_admit",
        physical_specimen_id="BAG=BK3-BKG01-L02-P01F|AGE_H=0",
        bakery_id="BK3",
        production_batch_id="B_BK3_01",
        custom_arrays=(base_ts2, base_tax2, raw_wr2, base_met2),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": cal_wr2.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_genuine_buffered_025",
                "calibration_valid": True,
                "tare_offset": {f: list(v) for f, v in tare_vecs2.items()},
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    # 3. Tightened Fz tare bound check: oz = 0.38 N (> 0.35 + 0.01 = 0.36 N) on unbuffered
    #    recording -> MUST be QUARANTINED with calibrated_wrench_inconsistent
    ts3, tax3, wr3, met3 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_fresh", seed=9303)
    ts3_c, tax3_c, wr3_c, met3_c = _trim_to_strong_contact_onset(ts3, tax3, wr3, met3, min_onset_fz=0.90)
    raw_wr3 = wr3_c.copy()
    raw_wr3[:, 0, 2] += 0.38
    cal_wr3 = raw_wr3.copy()
    cal_wr3[:, 0, 2] = np.maximum(0.0, raw_wr3[:, 0, 2] - 0.38)
    _write_physical_episode(
        shifts,
        episode_id="ep_unbuffered_fz_above_036_rejected",
        physical_specimen_id="BAG=BK3-BKG01-L03-P01F|AGE_H=0",
        bakery_id="BK3",
        production_batch_id="B_BK3_01",
        custom_arrays=(ts3_c, tax3_c, raw_wr3, met3_c),
        extra_meta={
            "calibrated_wrench_n": cal_wr3.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_over_036",
                "calibration_valid": True,
                "tare_offset": {
                    "Index-Tip": [0.0, 0.0, 0.38],
                    "Middle-Tip": [0.0, 0.0, 0.0],
                    "Ring-Tip": [0.0, 0.0, 0.0],
                    "Little-Tip": [0.0, 0.0, 0.0],
                },
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK3_01",),
            evidence="test_p0a_buffered_clamp_spoof",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    d1 = by_ep["ep_buffered_clamp_spoof"]
    assert d1["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d1["reason_codes"]
    assert "sensor_drift_post_contact_shift:Index-Tip" in d1["reason_codes"]

    d2 = by_ep["ep_buffered_genuine_tare_admit"]
    assert d2["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), f"Genuine buffered recording with 0.25 N Fz tare & valid shear should ADMIT, got {d2}"

    d3 = by_ep["ep_unbuffered_fz_above_036_rejected"]
    assert d3["decision"] == EligibilityDecision.QUARANTINED.value
    assert "calibrated_wrench_inconsistent" in d3["reason_codes"]


def test_p0a_buffered_raw_shift_catches_in_tolerance_clamp_bypass_and_admits_clean_tare(tmp_path: Path):
    """PR #37 regression: even when forged oz=0.35 N lies within the 0.25 N tolerance of raw
    pre-contact Fz=0.10 N (so calibrated_wrench_n passes tare consistency and clamps pre=0,
    tail=0.35 N), evaluating the tare-invariant raw shift (0.70 - 0.10 = 0.60 N > 0.40 N)
    MUST quarantine with sensor_drift_post_contact_shift:Index-Tip, while a genuine clean
    buffered tare (raw pre=0.25 N, raw tail=0.28 N, oz=0.25 N) MUST admit.
    """
    from paxini_grip.tare import SoftwareTare

    hist_path = REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
    shifts = tmp_path / "shifts"
    reg_dir = tmp_path / "reg"
    fingers = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    n_pre = 21
    dt = 1.0 / 91.0
    pre_ts = np.arange(n_pre, dtype=np.float64) * dt

    # 1. Exact in-tolerance clamp bypass:
    #    pre_contact_frames=21, raw pre-contact Fz=0.10 N, raw tail Fz=0.70 N,
    #    forged oz=0.35 N (|0.35 - 0.10| = 0.25 <= 0.25, cal = max(0, raw_fz - 0.35),
    #    tare_offset=0.35 -> cal pre=0.0 N, cal tail=0.35 N)
    #    -> MUST be QUARANTINED with sensor_drift_post_contact_shift:Index-Tip
    ts1, tax1, wr1, met1 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9401)
    ts1_c, tax1_c, wr1_c, met1_c = _trim_to_strong_contact_onset(ts1, tax1, wr1, met1, min_onset_fz=0.90)
    pre_tax1 = np.zeros((n_pre, tax1_c.shape[1], tax1_c.shape[2], tax1_c.shape[3]), dtype=tax1_c.dtype)
    pre_wr1 = np.zeros((n_pre, wr1_c.shape[1], 3), dtype=np.float32)
    pre_wr1[:, :, 2] = 0.02
    pre_wr1[:, 0, 2] = 0.10
    pre_met1 = np.zeros((n_pre, met1_c.shape[1], 3), dtype=np.float32)

    raw_ts1 = np.concatenate([pre_ts, ts1_c + n_pre * dt])
    raw_tax1 = np.concatenate([pre_tax1, tax1_c], axis=0)
    raw_wr1 = np.concatenate([pre_wr1, wr1_c], axis=0)
    raw_met1 = np.concatenate([pre_met1, met1_c], axis=0)
    raw_wr1[-5:, 0, 2] = 0.70

    forged_cal1 = raw_wr1.copy()
    forged_cal1[:, 0, 2] = np.maximum(0.0, raw_wr1[:, 0, 2] - 0.35)
    _write_physical_episode(
        shifts,
        episode_id="ep_buffered_in_tol_clamp_bypass",
        physical_specimen_id="BAG=BK4-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK4",
        production_batch_id="B_BK4_01",
        custom_arrays=(raw_ts1, raw_tax1, raw_wr1, raw_met1),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": forged_cal1.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_forged_in_tol_035",
                "calibration_valid": True,
                "tare_offset": {
                    "Index-Tip": [0.0, 0.0, 0.35],
                    "Middle-Tip": [0.0, 0.0, 0.0],
                    "Ring-Tip": [0.0, 0.0, 0.0],
                    "Little-Tip": [0.0, 0.0, 0.0],
                },
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    # 2. Genuine clean buffered tare:
    #    pre_contact_frames=21, raw pre-contact Fz=0.25 N, raw tail Fz=0.28 N, oz=0.25 N
    #    -> raw shift = 0.03 N -> MUST ADMIT
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="soft_bun|verified_fresh", seed=9402)
    ts2_c, tax2_c, wr2_c, met2_c = _trim_to_strong_contact_onset(ts2, tax2, wr2, met2, min_onset_fz=0.90)
    pre_tax2 = np.zeros((n_pre, tax2_c.shape[1], tax2_c.shape[2], tax2_c.shape[3]), dtype=tax2_c.dtype)
    pre_wr2 = np.zeros((n_pre, wr2_c.shape[1], 3), dtype=np.float32)
    pre_wr2[:, :, 2] = 0.02
    pre_met2 = np.zeros((n_pre, met2_c.shape[1], 3), dtype=np.float32)

    base_ts2 = np.concatenate([pre_ts, ts2_c + n_pre * dt])
    base_tax2 = np.concatenate([pre_tax2, tax2_c], axis=0)
    base_wr2 = np.concatenate([pre_wr2, wr2_c], axis=0)
    base_met2 = np.concatenate([pre_met2, met2_c], axis=0)
    base_wr2[:n_pre, 0, :] = 0.0
    base_wr2[-5:, 0, 2] = 0.03  # raw tail = 0.25 + 0.03 = 0.28 N

    tare_vecs2 = {
        "Index-Tip": (0.0, 0.0, 0.25),
        "Middle-Tip": (0.0, 0.0, 0.02),
        "Ring-Tip": (0.0, 0.0, 0.02),
        "Little-Tip": (0.0, 0.0, 0.02),
    }
    raw_wr2 = base_wr2.copy()
    for fi, fname in enumerate(fingers):
        ox, oy, oz = tare_vecs2[fname]
        raw_wr2[:, fi, 0] += ox
        raw_wr2[:, fi, 1] += oy
        raw_wr2[:, fi, 2] += oz

    tare = SoftwareTare()
    dummy_dist = np.zeros((85, 3), dtype=np.float32)
    for fname, vec in tare_vecs2.items():
        tare.set_zero(fname, vec, dummy_dist)
    cal_wr2 = np.zeros_like(raw_wr2)
    for ti in range(raw_wr2.shape[0]):
        for fi, fname in enumerate(fingers):
            res_f, _ = tare.apply(
                fname,
                (float(raw_wr2[ti, fi, 0]), float(raw_wr2[ti, fi, 1]), float(raw_wr2[ti, fi, 2])),
                dummy_dist,
                auto_track=False,
            )
            cal_wr2[ti, fi, :] = res_f

    _write_physical_episode(
        shifts,
        episode_id="ep_buffered_clean_tare_025_028",
        physical_specimen_id="BAG=BK4-BKG01-L02-P01F|AGE_H=0",
        bakery_id="BK4",
        production_batch_id="B_BK4_01",
        custom_arrays=(base_ts2, base_tax2, raw_wr2, base_met2),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": cal_wr2.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_clean_025",
                "calibration_valid": True,
                "tare_offset": {f: list(v) for f, v in tare_vecs2.items()},
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    # 3. Downward post-contact drift after tare masked by max(0, raw_fz - oz) clamping:
    #    raw pre-contact Fz=0.25 N, raw tail Fz=-0.25 N, oz=0.25 N (cal pre=0, cal tail=0)
    #    -> raw shift = -0.50 N (|shift| > 0.40) -> MUST be QUARANTINED
    ts3, tax3, wr3, met3 = synthesize_tactile_episode(class_key="white_sandwich_bread|verified_fresh", seed=9403)
    ts3_c, tax3_c, wr3_c, met3_c = _trim_to_strong_contact_onset(ts3, tax3, wr3, met3, min_onset_fz=0.90)
    pre_tax3 = np.zeros((n_pre, tax3_c.shape[1], tax3_c.shape[2], tax3_c.shape[3]), dtype=tax3_c.dtype)
    pre_wr3 = np.zeros((n_pre, wr3_c.shape[1], 3), dtype=np.float32)
    pre_wr3[:, :, 2] = 0.02
    pre_wr3[:, 0, 2] = 0.25
    pre_met3 = np.zeros((n_pre, met3_c.shape[1], 3), dtype=np.float32)

    raw_ts3 = np.concatenate([pre_ts, ts3_c + n_pre * dt])
    raw_tax3 = np.concatenate([pre_tax3, tax3_c], axis=0)
    raw_wr3 = np.concatenate([pre_wr3, wr3_c], axis=0)
    raw_met3 = np.concatenate([pre_met3, met3_c], axis=0)
    raw_wr3[n_pre:, 0, 2] += 0.25
    raw_wr3[-5:, 0, 2] = -0.25
    cal_wr3 = raw_wr3.copy()
    cal_wr3[:, 0, 2] = np.maximum(0.0, raw_wr3[:, 0, 2] - 0.25)

    _write_physical_episode(
        shifts,
        episode_id="ep_buffered_downward_drift_after_tare",
        physical_specimen_id="BAG=BK4-BKG01-L03-P01F|AGE_H=0",
        bakery_id="BK4",
        production_batch_id="B_BK4_01",
        custom_arrays=(raw_ts3, raw_tax3, raw_wr3, raw_met3),
        extra_meta={
            "pre_contact_frames": n_pre,
            "calibrated_wrench_n": cal_wr3.tolist(),
            "calibration_and_sensor_health": {
                "calibration_id": "cal_downward_drift_025",
                "calibration_valid": True,
                "tare_offset": {
                    "Index-Tip": [0.0, 0.0, 0.25],
                    "Middle-Tip": [0.0, 0.0, 0.0],
                    "Ring-Tip": [0.0, 0.0, 0.0],
                    "Little-Tip": [0.0, 0.0, 0.0],
                },
                "dead_finger_flags": {f: False for f in fingers},
                "sensor_faults": [],
            },
        },
    )

    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision=VALID_COMMIT_SHA_1,
        registry_dir=reg_dir,
        historical_splits=hist_path,
        is_staging=False,
        worker_compatibility=_scoped_compat(
            batch_ids=("B_BK4_01",),
            evidence="test_p0a_buffered_raw_shift",
        ),
    )
    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}

    d1 = by_ep["ep_buffered_in_tol_clamp_bypass"]
    assert d1["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_post_contact_shift:Index-Tip" in d1["reason_codes"]

    d2 = by_ep["ep_buffered_clean_tare_025_028"]
    assert d2["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ), f"Genuine clean buffered tare (0.25 -> 0.28 N, oz=0.25 N) should ADMIT, got {d2}"

    d3 = by_ep["ep_buffered_downward_drift_after_tare"]
    assert d3["decision"] == EligibilityDecision.QUARANTINED.value
    assert "sensor_drift_post_contact_shift:Index-Tip" in d3["reason_codes"]


def test_discover_shift_episodes_lazy_arrays_matches_eager_hashes(tmp_path: Path):
    """load_arrays=False must compute identical tactile hashes while keeping O(1) placeholder arrays."""
    shifts = tmp_path / "lazy_shift"
    _write_physical_episode(
        shifts,
        episode_id="ep_lazy_01",
        physical_specimen_id="BAG=BK9-BKG01-L01-P01F|AGE_H=0",
        bakery_id="BK9",
        production_batch_id="B_BK9_01",
    )
    eager = discover_shift_episodes(shifts, load_arrays=True)
    lazy = discover_shift_episodes(shifts, load_arrays=False)
    assert len(eager) == len(lazy) == 1
    assert lazy[0].raw_tactile_sha256 == eager[0].raw_tactile_sha256
    assert lazy[0].active_contact_tactile_sha256 == eager[0].active_contact_tactile_sha256
    assert lazy[0].tactile_taxels.size == 0
    assert lazy[0]._arrays_loaded is False
    lazy[0]._load_arrays_from_source()
    assert lazy[0]._arrays_loaded is True
    assert lazy[0].tactile_taxels.shape == eager[0].tactile_taxels.shape
    lazy[0].release_arrays()
    assert lazy[0].tactile_taxels.size == 0
    assert lazy[0]._arrays_loaded is False


