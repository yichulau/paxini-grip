"""Comprehensive tests for Section 4 (Task-Scoped Classification Architecture)
and Section 5 (Future-Proof 13-Field Worker Data Collection Schema v2.0.0).

Covers:
  1. Orthogonal multi-property specimens (simultaneous product_identity, freshness,
     proofing_condition, texture_firmness, and physical_properties).
  2. Fail-closed missing/unknown label discipline & anti-inference guard (model
     predictions cannot populate ground truth; label_source='model_prediction' rejected;
     product_identity never auto-infers freshness).
  3. Strict per-task isolation across vocabularies, model artifacts & paths, training
     eligibility, online adaptation state, specimen-grouped evaluation & metrics,
     promotion gates, and independent rollback state (never a merged softmax).
  4. Gating of proofing_condition and texture_firmness returning INSUFFICIENT_DATA
     below unique physical specimen thresholds, and succeeding once thresholds are met.
  5. Canonical 13-field worker collection schema v2.0.0 serialization, validation,
     PII pseudonym rejection, append-only label_corrections (no provenance laundering),
     backward-compatible legacy v1 upgrading, and WorkerDatasetSink integration.
  6. Legacy Gen-3 baseline preservation (models/paper_bag_tacnet.npz untouched & write-protected).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    EpisodeTensors,
    TacNet91Hz,
    extract_episode_tensors,
)
from paxini_grip.episode_qc import (
    SourceProvenance,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from paxini_grip.task_classifiers import (
    LEGACY_GEN3_META_PATH,
    LEGACY_GEN3_MODEL_PATH,
    TaskClassifierSuite,
    TaskModelStore,
    TaskScopedClassifier,
    TaskScopedOnlineAdapter,
    TaskStorageLayout,
)
from paxini_grip.task_schema import (
    DEFAULT_TASK_REGISTRY,
    FRESHNESS_LABELS,
    LEGACY_GEN3_PRODUCT_IDENTITIES,
    PROOFING_CONDITION_LABELS,
    TEXTURE_FIRMNESS_LABELS,
    GroundTruthViolationError,
    SpecimenGroundTruth,
    TaskDataGateConfig,
    TaskDefinition,
    TaskName,
    TaskVocabularyError,
    build_default_task_registry,
    evaluate_task_data_gate,
)
from paxini_grip.task_training import (
    TaskLabeledSample,
    train_and_evaluate_task,
)
from paxini_grip.validation import NoRegressionGateConfig
from paxini_grip.worker_collection_schema import (
    REQUIRED_WORKER_COLLECTION_FIELDS,
    WORKER_COLLECTION_SCHEMA_ID,
    WORKER_COLLECTION_SCHEMA_VERSION,
    PseudonymValidationError,
    apply_label_correction,
    build_calibration_health_snapshot,
    build_worker_collection_record,
    evaluate_training_eligibility_by_task,
    load_worker_collection_record,
    pseudonymize_device,
    pseudonymize_operator,
    upgrade_legacy_record,
    validate_pseudonym,
    validate_worker_collection_record,
)
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from paxini_grip.worker_mode import WorkerDatasetSink
from tests.test_worker_mode import Rig

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_GEN3_MODEL = REPO_ROOT / LEGACY_GEN3_MODEL_PATH
REAL_GEN3_META = REPO_ROOT / LEGACY_GEN3_META_PATH


def _scoped_compat(
    *,
    batch_ids: Tuple[str, ...] = (),
    specimen_ids: Tuple[str, ...] = (),
    evidence: str = "unit_test_task_schema",
) -> WorkerCompatibilityConfirmation:
    return WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence=evidence,
        allowed_batch_ids=frozenset(batch_ids),
        allowed_specimen_ids=frozenset(specimen_ids),
    )


def _make_tactile_episode(
    seed: int,
    *,
    profile: str = "soft_fresh",
    n_fingers: int = 2,
) -> Tuple[EpisodeTensors, str, str]:
    """Deterministic CPU-only tactile episode with separable physical signatures per profile."""
    rng = np.random.default_rng(seed)
    t_len = 54
    ts = np.arange(t_len, dtype=np.float64) / 91.0
    env = np.zeros(t_len, dtype=np.float64)
    env[8:44] = np.sin(np.linspace(0.15, np.pi - 0.15, 36))

    profiles = {
        "soft_fresh": dict(fz=2.0, area=86.0, kpa=92.0, shear=0.58, lsb=10.0, n_act=30, crackle=False),
        "hard_stale": dict(fz=5.2, area=26.0, kpa=310.0, shear=0.22, lsb=22.0, n_act=10, crackle=False),
        "flaky_crisp": dict(fz=3.1, area=55.0, kpa=165.0, shear=0.42, lsb=15.0, n_act=20, crackle=True),
        "dense_under": dict(fz=4.5, area=32.0, kpa=250.0, shear=0.30, lsb=18.0, n_act=14, crackle=False),
        "airy_over": dict(fz=1.4, area=95.0, kpa=68.0, shear=0.72, lsb=8.0, n_act=36, crackle=False),
    }
    cfg = profiles[profile]

    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)

    for fi in range(n_fingers):
        jitter = 1.0 + float(rng.uniform(-0.05, 0.05)) + 0.03 * fi
        fz = (env * cfg["fz"] * jitter).astype(np.float32)
        if cfg["crackle"]:
            # Loading-phase micro-fracture drops strictly before peak
            fz[14] *= 0.72
            fz[19] *= 0.75
            fz[23] *= 0.78
        wr[:, fi, 2] = np.clip(fz, 0.0, 20.0)
        wr[:, fi, 0] = (cfg["shear"] * fz).astype(np.float32)
        wr[:, fi, 1] = (0.12 * fz).astype(np.float32)

        start = (seed * 3 + fi * 7) % 40
        n_act = int(cfg["n_act"])
        lsb_vals = np.rint(np.clip(env * cfg["lsb"] * jitter, 0.0, 120.0))[:, None]
        noise = rng.integers(0, 3, size=(t_len, n_act))
        tax[:, fi, start : start + n_act, 2] = np.where(
            env[:, None] > 0.05,
            np.clip(lsb_vals + noise, 4, 120),
            0,
        ).astype(np.int16)
        met[:, fi, 0] = (cfg["area"] * env * jitter).astype(np.float32)
        met[:, fi, 1] = (cfg["kpa"] * env * jitter).astype(np.float32)
        met[:, fi, 2] = np.hypot(wr[:, fi, 0], wr[:, fi, 1]).astype(np.float32)

    raw_sha = compute_raw_tactile_sha256(tax, wr)
    active_sha = compute_active_contact_tactile_sha256(tax, wr)
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=("Ring-Tip", "Little-Tip")[:n_fingers])
    return ep, raw_sha, active_sha


def _make_sample(
    seed: int,
    *,
    specimen_id: str,
    profile: str,
    product_identity: Optional[str] = None,
    freshness: Optional[str] = None,
    proofing_condition: Optional[str] = None,
    texture_firmness: Optional[str] = None,
    physical_properties: Optional[Dict[str, object]] = None,
    label_source: str = "human_worker_verified",
    source_provenance: SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
    batch_id: str = "B20261225-01",
    operator_pseudonym: str = "op_0123456789abcdef",
    device_pseudonym: str = "dev_0123456789abcdef",
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> TaskLabeledSample:
    ep, raw_sha, active_sha = _make_tactile_episode(seed, profile=profile)
    rec = build_worker_collection_record(
        physical_specimen_id=specimen_id,
        original_recording_id=f"rec_{seed:04d}",
        batch_id=batch_id,
        operator_pseudonym=operator_pseudonym,
        device_pseudonym=device_pseudonym,
        raw_tactile_measurements={
            "npz_file": f"episodes/rec_{seed:04d}.npz",
            "taxels_shape": [54, 2, 85, 3],
            "taxels_dtype": "int16",
            "wrench_shape": [54, 2, 3],
            "wrench_dtype": "float32",
            "raw_tactile_sha256": raw_sha,
            "active_contact_tactile_sha256": active_sha,
            "n_frames": 54,
            "sample_rate_hz": 91.0,
        },
        product_identity=product_identity,
        freshness=freshness,
        proofing_condition=proofing_condition,
        texture_firmness=texture_firmness,
        physical_properties=physical_properties,
        label_source=label_source,
        source_provenance=source_provenance,
        raw_tactile_sha256=raw_sha,
        active_contact_tactile_sha256=active_sha,
        calibration_and_sensor_health=build_calibration_health_snapshot(
            calibration_id="cal_20261225_01",
            calibration_timestamp="2026-12-25T08:00:00+00:00",
            tare_offset={"Ring-Tip": [0.01, -0.02, 0.05], "Little-Tip": [0.0, 0.01, 0.04]},
            dead_finger_flags={"Ring-Tip": False, "Little-Tip": False},
            active_taxel_count=170,
            firmware_version="ADAPTER_FW02.40",
            driver_version="paxini_grip_0.1.0",
            calibration_valid=True,
        ),
        worker_compatibility=worker_compatibility,
    )
    return TaskLabeledSample(record=rec, tensors=ep)


# ---------------------------------------------------------------------------
# 1. Orthogonal Multi-Property Specimens & Missing-Label / Anti-Inference Guards
# ---------------------------------------------------------------------------


def test_multi_property_specimen_supports_all_orthogonal_fields_simultaneously():
    compat = _scoped_compat(specimen_ids=("SPEC_MULTI_001",), evidence="test_multi_property")
    sample = _make_sample(
        1,
        specimen_id="SPEC_MULTI_001",
        profile="flaky_crisp",
        product_identity="flaky_croissant",
        freshness="verified_fresh",
        proofing_condition="verified_normal_proof",
        texture_firmness="verified_soft",
        physical_properties={
            "mass_g": 64.2,
            "moisture_pct": 35.8,
            "durometer": 19.5,
            "bake_temp_c": {"value": 205.0, "unit": "C"},
        },
        label_source="qa_supervisor",
        worker_compatibility=compat,
    )
    rec = sample.record
    assert validate_worker_collection_record(rec, worker_compatibility=compat) == []
    assert rec["product_identity"] == "flaky_croissant"
    assert rec["freshness"] == "verified_fresh"
    assert rec["proofing_condition"] == "verified_normal_proof"
    assert rec["texture_firmness"] == "verified_soft"
    assert rec["physical_properties"]["mass_g"] == 64.2
    assert rec["physical_properties"]["bake_temp_c"] == {"value": 205.0, "unit": "C"}

    # All 5 missing_label_indicators are False when verified
    assert rec["missing_label_indicators"] == {
        "product_identity": False,
        "freshness": False,
        "proofing_condition": False,
        "texture_firmness": False,
        "physical_properties": False,
    }
    # Eligible across all 4 independent tasks simultaneously
    for task in ("product_identity", "freshness", "proofing_condition", "texture_firmness"):
        assert rec["training_eligibility_by_task"][task]["eligible"] is True
        assert rec["training_eligibility_by_task"][task]["reasons"] == []


def test_missing_label_discipline_and_anti_inference_guard():
    # Unknown / missing tokens stay strictly None (never coerced to a fake class)
    gt = SpecimenGroundTruth(
        product_identity="stale_baguette",
        freshness="unknown",
        proofing_condition="",
        texture_firmness="unlabelled",
        physical_properties={},
        label_source="human_worker_verified",
    )
    assert gt.product_identity == "stale_baguette"
    # Product name containing 'stale' MUST NOT auto-infer freshness!
    assert gt.freshness is None
    assert gt.proofing_condition is None
    assert gt.texture_firmness is None
    assert gt.missing_label_indicators() == {
        "product_identity": False,
        "freshness": True,
        "proofing_condition": True,
        "texture_firmness": True,
        "physical_properties": True,
    }

    # Anti-inference guard rejects model_prediction, inferred, predicted, pseudo_label, etc.
    for bad_src in (
        "model_prediction",
        "inferred",
        "predicted",
        "model_output",
        "pseudo_label",
        "self_label",
        "inferred_from_product",
        "model_v3",
    ):
        with pytest.raises(GroundTruthViolationError):
            SpecimenGroundTruth(freshness="verified_fresh", label_source=bad_src)

        with pytest.raises(GroundTruthViolationError):
            _make_sample(
                2,
                specimen_id="SPEC_BAD_SRC",
                profile="soft_fresh",
                freshness="verified_fresh",
                label_source=bad_src,
            )

    # Supplying verified labels with label_source="unlabelled" is also rejected fail-closed
    with pytest.raises(GroundTruthViolationError):
        SpecimenGroundTruth(product_identity="flaky_croissant", label_source="unlabelled")

    # Non-finite or model-prediction smuggling in physical_properties is rejected
    with pytest.raises(GroundTruthViolationError):
        SpecimenGroundTruth(
            product_identity="pretzel",
            physical_properties={"mass_g": float("nan")},
            label_source="lab_reference_test",
        )
    with pytest.raises(GroundTruthViolationError):
        SpecimenGroundTruth(
            product_identity="pretzel",
            physical_properties={"model_prediction": "verified_fresh"},
            label_source="lab_reference_test",
        )


# ---------------------------------------------------------------------------
# 2. Strict Per-Task Isolation (Vocabularies, Artifacts, Adaptation, Eval, Promotion, Rollback)
# ---------------------------------------------------------------------------


def test_vocabulary_isolation_forbids_cross_task_labels_and_merged_softmax():
    # Product identity rejects any condition label
    for cond_lbl in FRESHNESS_LABELS + PROOFING_CONDITION_LABELS + TEXTURE_FIRMNESS_LABELS:
        with pytest.raises(TaskVocabularyError):
            DEFAULT_TASK_REGISTRY.validate_label(TaskName.PRODUCT_IDENTITY, cond_lbl)

    # Condition tasks reject product labels & other condition tasks' labels
    with pytest.raises(TaskVocabularyError):
        DEFAULT_TASK_REGISTRY.validate_label(TaskName.FRESHNESS, "flaky_croissant")
    with pytest.raises(TaskVocabularyError):
        DEFAULT_TASK_REGISTRY.validate_label(TaskName.FRESHNESS, "verified_underproofed")
    with pytest.raises(TaskVocabularyError):
        DEFAULT_TASK_REGISTRY.validate_label(TaskName.PROOFING_CONDITION, "verified_fresh")
    with pytest.raises(TaskVocabularyError):
        DEFAULT_TASK_REGISTRY.validate_label(TaskName.TEXTURE_FIRMNESS, "verified_stale")

    # Merged product + condition softmax is strictly rejected by TaskScopedClassifier
    base = TacNet91Hz.create_bootstrap_model()
    merged_model = TacNet91Hz(
        base.weight_dict(),
        {
            **base.metadata_dict(),
            "class_names": ["flaky_croissant", "verified_fresh", "stale_baguette", "verified_stale", "fake_foam"],
        },
    )
    with pytest.raises(TaskVocabularyError):
        TaskScopedClassifier(TaskName.PRODUCT_IDENTITY, merged_model)
    with pytest.raises(TaskVocabularyError):
        TaskScopedClassifier(TaskName.FRESHNESS, merged_model)


def test_task_scoped_training_evaluation_promotion_and_independent_rollback(tmp_path: Path):
    models_root = tmp_path / "models"

    # Build multi-property physical dataset: 12 unique specimens (6 fresh flaky_croissant, 6 stale stale_baguette)
    # with 2 pinches per specimen (24 physical recordings) plus 4 non-physical replays that MUST be excluded.
    samples: List[TaskLabeledSample] = []
    seed = 100
    for i in range(6):
        sid = f"SPEC_FRESH_{i:02d}"
        for _pinch in range(2):
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=sid,
                    profile="soft_fresh",
                    product_identity="flaky_croissant",
                    freshness="verified_fresh",
                )
            )
    for i in range(6):
        sid = f"SPEC_STALE_{i:02d}"
        for _pinch in range(2):
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=sid,
                    profile="hard_stale",
                    product_identity="stale_baguette",
                    freshness="verified_stale",
                )
            )
    # Add ineligible replays & synthetic fixtures that MUST be filtered out fail-closed
    for bad_prov in (SourceProvenance.RECORDED_REPLAY, SourceProvenance.SYNTHETIC_FIXTURE):
        seed += 1
        samples.append(
            _make_sample(
                seed,
                specimen_id=f"SPEC_BAD_{seed}",
                profile="soft_fresh",
                product_identity="flaky_croissant",
                freshness="verified_fresh",
                source_provenance=bad_prov,
            )
        )

    # Train freshness independently (Gen 1)
    compat = _scoped_compat(batch_ids=("B20261225-01",), evidence="test_task_scoped_training")
    fresh_res1 = train_and_evaluate_task(
        TaskName.FRESHNESS,
        samples,
        models_root=models_root,
        seed=7,
        worker_compatibility=compat,
    )
    assert fresh_res1.promoted is True
    assert fresh_res1.status == "PROMOTED"
    assert fresh_res1.generation == 1
    assert fresh_res1.eligibility_summary["eligible_samples"] == 24
    assert fresh_res1.split_audit is not None and fresh_res1.split_audit["leakage_count"] == 0
    assert set(fresh_res1.candidate_metrics["per_class"].keys()) == {"verified_fresh", "verified_stale"}

    # Train product_identity independently (Gen 1)
    prod_res1 = train_and_evaluate_task(
        TaskName.PRODUCT_IDENTITY,
        samples,
        models_root=models_root,
        seed=7,
        worker_compatibility=compat,
    )
    assert prod_res1.promoted is True
    assert prod_res1.generation == 1
    assert set(prod_res1.candidate_metrics["per_class"].keys()) == {"flaky_croissant", "stale_baguette"}

    # Separate per-task directories & artifacts
    fresh_layout = TaskStorageLayout(models_root, TaskName.FRESHNESS.value)
    prod_layout = TaskStorageLayout(models_root, TaskName.PRODUCT_IDENTITY.value)
    assert fresh_layout.active_model_path.exists()
    assert prod_layout.active_model_path.exists()
    assert fresh_layout.registry_path != prod_layout.registry_path
    assert fresh_layout.benchmark_split_path != prod_layout.benchmark_split_path
    assert fresh_layout.rollback_state_path != prod_layout.rollback_state_path

    # Cross-loading freshness artifact as product_identity MUST fail closed
    with pytest.raises(TaskVocabularyError):
        TaskScopedClassifier.load(
            TaskName.PRODUCT_IDENTITY,
            fresh_layout.active_model_path,
            meta_path=fresh_layout.active_meta_path,
        )

    # Add 4 more unique specimens and promote Gen 2 for BOTH tasks independently
    for i in range(2):
        seed += 1
        samples.append(
            _make_sample(
                seed,
                specimen_id=f"SPEC_FRESH_NEW_{i:02d}",
                profile="soft_fresh",
                product_identity="flaky_croissant",
                freshness="verified_fresh",
            )
        )
        seed += 1
        samples.append(
            _make_sample(
                seed,
                specimen_id=f"SPEC_STALE_NEW_{i:02d}",
                profile="hard_stale",
                product_identity="stale_baguette",
                freshness="verified_stale",
            )
        )

    fresh_res2 = train_and_evaluate_task(
        TaskName.FRESHNESS, samples, models_root=models_root, seed=11, worker_compatibility=compat
    )
    prod_res2 = train_and_evaluate_task(
        TaskName.PRODUCT_IDENTITY, samples, models_root=models_root, seed=11, worker_compatibility=compat
    )
    assert fresh_res2.promoted is True and fresh_res2.generation == 2
    assert prod_res2.promoted is True and prod_res2.generation == 2

    # Independent rollback: roll back ONLY freshness -> product_identity stays untouched at Gen 2!
    fresh_store = TaskModelStore(models_root, TaskName.FRESHNESS)
    prod_store = TaskModelStore(models_root, TaskName.PRODUCT_IDENTITY)
    prod_rb_before = prod_store.load_rollback_state()
    prod_sha_before = prod_rb_before["active"]["artifact_checksum"]

    rb_out = fresh_store.rollback(reason="freshness calibration anomaly")
    assert rb_out["rolled_back"] is True
    assert rb_out["restored_generation"] == 1
    assert fresh_store.load_active_classifier().model.model_generation == 1

    # Verify product_identity is 100% untouched
    prod_rb_after = prod_store.load_rollback_state()
    assert prod_rb_after["active"]["generation"] == 2
    assert prod_rb_after["active"]["artifact_checksum"] == prod_sha_before
    assert prod_store.load_active_classifier().model.model_generation == 2


def test_online_adaptation_strict_per_task_isolation_and_independent_inference(tmp_path: Path):
    models_root = tmp_path / "models"
    # Build freshness active model first (12 unique specimens x 2 pinches = 24 episodes -> >=8 benchmark episodes)
    samples: List[TaskLabeledSample] = []
    seed = 200
    for i in range(6):
        for _p in range(2):
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=f"FS_{i}",
                    profile="soft_fresh",
                    freshness="verified_fresh",
                )
            )
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=f"ST_{i}",
                    profile="hard_stale",
                    freshness="verified_stale",
                )
            )
    compat = _scoped_compat(batch_ids=("B20261225-01",), evidence="test_online_adaptation")
    res = train_and_evaluate_task(
        TaskName.FRESHNESS, samples, models_root=models_root, seed=3, worker_compatibility=compat
    )
    assert res.promoted is True

    # Phase-1 suite: untouched legacy Gen-3 product_identity + independent freshness classifier
    suite = TaskClassifierSuite(models_root=models_root)
    loaded = suite.load_phase1_defaults(legacy_gen3_model_path=REAL_GEN3_MODEL)
    assert set(loaded) == {"product_identity", "freshness"}

    ep_probe, _, _ = _make_tactile_episode(999, profile="soft_fresh")

    # Independent multi-task predictions (two separate softmax distributions, NEVER merged)
    preds_before = suite.predict_all(ep_probe)
    assert set(preds_before.keys()) == {"product_identity", "freshness"}
    assert set(preds_before["product_identity"].probabilities.keys()) == set(LEGACY_GEN3_PRODUCT_IDENTITIES)
    assert set(preds_before["freshness"].probabilities.keys()) == set(FRESHNESS_LABELS)
    assert abs(sum(preds_before["product_identity"].probabilities.values()) - 1.0) < 1e-4
    assert abs(sum(preds_before["freshness"].probabilities.values()) - 1.0) < 1e-4

    # Cross-task label updates MUST be rejected without mutating state
    with pytest.raises(TaskVocabularyError):
        suite.update_task(TaskName.PRODUCT_IDENTITY, ep_probe, "verified_fresh")
    with pytest.raises(TaskVocabularyError):
        suite.update_task(TaskName.FRESHNESS, ep_probe, "flaky_croissant")

    # Model-predicted label_source and recorded_replay provenance MUST be rejected
    with pytest.raises(GroundTruthViolationError):
        suite.update_task(
            TaskName.FRESHNESS,
            ep_probe,
            "verified_fresh",
            label_source="model_prediction",
        )
    with pytest.raises(GroundTruthViolationError):
        suite.update_task(
            TaskName.FRESHNESS,
            ep_probe,
            "verified_fresh",
            source_provenance=SourceProvenance.RECORDED_REPLAY,
        )

    # Update ONLY freshness adapter -> product_identity adapter & state file MUST stay untouched
    prod_pred_before = suite.predict_task(TaskName.PRODUCT_IDENTITY, ep_probe)
    changed = suite.update_task(TaskName.FRESHNESS, ep_probe, "verified_fresh", label_source="qa_supervisor")
    assert changed is True
    assert suite.get_adapter(TaskName.FRESHNESS).online_updates == 1
    assert suite.get_adapter(TaskName.PRODUCT_IDENTITY).online_updates == 0
    assert TaskStorageLayout(models_root, "freshness").online_state_path.exists()
    assert not TaskStorageLayout(models_root, "product_identity").online_state_path.exists()
    assert suite.predict_task(TaskName.PRODUCT_IDENTITY, ep_probe) == prod_pred_before

    # Closed vocabulary task (freshness) refuses arbitrary class enrollment; product_identity allows new SKU
    with pytest.raises(TaskVocabularyError):
        suite.get_adapter(TaskName.FRESHNESS).enroll_new_class("flaky_croissant", [ep_probe])
    with pytest.raises(TaskVocabularyError):
        suite.get_adapter(TaskName.PRODUCT_IDENTITY).enroll_new_class("verified_fresh", [ep_probe])
    enrolled = suite.get_adapter(TaskName.PRODUCT_IDENTITY).enroll_new_class("sourdough_loaf", [ep_probe])
    assert enrolled["label"] == "sourdough_loaf"
    assert suite.get_adapter(TaskName.FRESHNESS).online_updates == 1  # untouched!


# ---------------------------------------------------------------------------
# 3. Gated Tasks (proofing_condition & texture_firmness) Fail-Closed -> Unlocked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_name,field_name,cls_a,cls_b,prof_a,prof_b",
    [
        (
            TaskName.PROOFING_CONDITION,
            "proofing_condition",
            "verified_underproofed",
            "verified_overproofed",
            "dense_under",
            "airy_over",
        ),
        (
            TaskName.TEXTURE_FIRMNESS,
            "texture_firmness",
            "verified_soft",
            "verified_firm",
            "soft_fresh",
            "hard_stale",
        ),
    ],
)
def test_gated_tasks_return_insufficient_data_below_threshold_and_unlock_when_met(
    tmp_path: Path,
    task_name: TaskName,
    field_name: str,
    cls_a: str,
    cls_b: str,
    prof_a: str,
    prof_b: str,
):
    models_root = tmp_path / "models"
    layout = TaskStorageLayout(models_root, task_name.value)

    # 1. Many repeated pinches across ONLY 6 unique physical specimens (well below default 20 threshold)
    below_samples: List[TaskLabeledSample] = []
    seed = 500
    for i in range(3):
        for _rep in range(5):
            seed += 1
            below_samples.append(
                _make_sample(seed, specimen_id=f"S_{cls_a}_{i}", profile=prof_a, **{field_name: cls_a})
            )
            seed += 1
            below_samples.append(
                _make_sample(seed, specimen_id=f"S_{cls_b}_{i}", profile=prof_b, **{field_name: cls_b})
            )

    compat = _scoped_compat(batch_ids=("B20261225-01",), evidence="test_gated_tasks")
    res_blocked = train_and_evaluate_task(
        task_name, below_samples, models_root=models_root, worker_compatibility=compat
    )
    assert res_blocked.status == "INSUFFICIENT_DATA"
    assert res_blocked.promoted is False
    assert res_blocked.data_gate["passed"] is False
    assert res_blocked.data_gate["unique_specimens_total"] == 6
    assert not layout.active_model_path.exists()
    assert not layout.registry_path.exists()

    # 2. Meet default threshold: 20 unique physical specimens (10 per class across 2 classes, 2 pinches each -> >=8 bench eps)
    full_samples: List[TaskLabeledSample] = []
    for i in range(10):
        for _rep in range(2):
            seed += 1
            full_samples.append(
                _make_sample(seed, specimen_id=f"U_{cls_a}_{i:02d}", profile=prof_a, **{field_name: cls_a})
            )
            seed += 1
            full_samples.append(
                _make_sample(seed, specimen_id=f"U_{cls_b}_{i:02d}", profile=prof_b, **{field_name: cls_b})
            )

    res_unlocked = train_and_evaluate_task(
        task_name, full_samples, models_root=models_root, seed=13, worker_compatibility=compat
    )
    assert res_unlocked.data_gate["passed"] is True
    assert res_unlocked.data_gate["status"] == "READY"
    assert res_unlocked.promoted is True
    assert res_unlocked.status == "PROMOTED"
    assert layout.active_model_path.exists()
    clf = TaskModelStore(models_root, task_name).load_active_classifier()
    assert clf is not None
    assert set(clf.class_names) == {cls_a, cls_b}


def test_extensible_future_task_registration_and_disjointness():
    reg = build_default_task_registry()
    reg.register(
        TaskDefinition(
            name="crust_hydration",
            field_name="crust_hydration",
            phase_enabled=False,
            gated=True,
            closed_vocabulary=("verified_dry_crust", "verified_soggy_crust"),
            data_gate=TaskDataGateConfig(min_unique_specimens_total=12, min_unique_specimens_per_class=6),
        )
    )
    assert "crust_hydration" in reg.list_tasks()

    # Overlapping vocabulary with existing task is rejected
    with pytest.raises(TaskVocabularyError):
        reg.register(
            TaskDefinition(
                name="duplicate_freshness",
                field_name="duplicate_freshness",
                phase_enabled=False,
                gated=True,
                closed_vocabulary=("verified_fresh", "verified_other"),
            )
        )


# ---------------------------------------------------------------------------
# 4. Section 5: 13-Field Worker Collection Schema, PII Guard, Append-Only Corrections & Legacy Upgrade
# ---------------------------------------------------------------------------


def test_worker_collection_schema_13_fields_pii_guard_and_append_only_corrections():
    # Reject raw PII in operator / device pseudonyms
    for bad_pii in (
        "alice@artisanbakery.com",
        "/Users/alice/Documents/shift1",
        r"C:\Users\bob\data",
        "Alice Tan",
        "+6012-345-6789",
        "192.168.1.44",
    ):
        with pytest.raises(PseudonymValidationError):
            validate_pseudonym(bad_pii, field_name="operator_pseudonym")

    op_p = pseudonymize_operator("alice@artisanbakery.com")
    dev_p = pseudonymize_device("/Users/alice/glove_01")
    assert op_p.startswith("op_") and dev_p.startswith("dev_")
    assert "@" not in op_p and "/" not in dev_p

    sample = _make_sample(
        701,
        specimen_id="SPEC_CORR_001",
        profile="soft_fresh",
        product_identity="white_sandwich_bread",
        freshness="verified_fresh",
        operator_pseudonym=op_p,
        device_pseudonym=dev_p,
    )
    rec = sample.record

    # Verify all 13 required fields & schema version 2.0.0
    assert rec["schema"] == WORKER_COLLECTION_SCHEMA_ID
    assert rec["schema_version"] == WORKER_COLLECTION_SCHEMA_VERSION
    for req_key in REQUIRED_WORKER_COLLECTION_FIELDS:
        assert req_key in rec, f"Missing required field {req_key}"
    assert validate_worker_collection_record(rec) == []

    # JSON round-trip preserves exact schema validity
    roundtripped = json.loads(json.dumps(rec))
    assert validate_worker_collection_record(roundtripped) == []

    # Append-only label corrections preserve history & immutable IDs/hashes
    compat_c = _scoped_compat(
        specimen_ids=(str(rec["physical_specimen_id"]),),
        evidence="test_schema_corrections",
    )
    c1 = apply_label_correction(
        roundtripped,
        field="freshness",
        new_value="verified_stale",
        reason="Lab moisture test confirmed stale crumb",
        actor_pseudonym=pseudonymize_operator("supervisor_01"),
        label_source="qa_supervisor",
        worker_compatibility=compat_c,
    )
    c2 = apply_label_correction(
        c1,
        field="texture_firmness",
        new_value="verified_firm",
        reason="Durometer reading >= 45",
        actor_pseudonym=pseudonymize_operator("supervisor_02"),
        label_source="lab_reference_test",
        worker_compatibility=compat_c,
    )
    assert validate_worker_collection_record(c2, worker_compatibility=compat_c) == []
    assert len(c2["label_corrections"]) == 2
    assert c2["label_corrections"][0]["field"] == "freshness"
    assert c2["label_corrections"][0]["old_value"] == "verified_fresh"
    assert c2["label_corrections"][0]["new_value"] == "verified_stale"
    assert c2["label_corrections"][1]["field"] == "texture_firmness"
    assert c2["label_corrections"][1]["old_value"] is None
    assert c2["label_corrections"][1]["new_value"] == "verified_firm"
    # Immutable fields unchanged
    assert c2["physical_specimen_id"] == rec["physical_specimen_id"]
    assert c2["original_recording_id"] == rec["original_recording_id"]
    assert c2["provenance"]["raw_tactile_sha256"] == rec["provenance"]["raw_tactile_sha256"]
    assert c2["provenance"]["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert c2["provenance"]["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert c2["missing_label_indicators"]["texture_firmness"] is False
    assert c2["training_eligibility_by_task"]["texture_firmness"]["eligible"] is True

    # Anti-inference & PII guards enforced on corrections too
    with pytest.raises(GroundTruthViolationError):
        apply_label_correction(
            c2,
            field="freshness",
            new_value="verified_fresh",
            reason="model guessed fresh",
            actor_pseudonym="op_0123456789abcdef",
            label_source="model_prediction",
        )
    with pytest.raises(PseudonymValidationError):
        apply_label_correction(
            c2,
            field="freshness",
            new_value="verified_fresh",
            reason="re-check",
            actor_pseudonym="bob@bakery.com",
            label_source="qa_supervisor",
        )

    # Monotonic provenance guard: correcting a recorded_replay MUST NEVER launder it to original_physical
    replay_sample = _make_sample(
        702,
        specimen_id="SPEC_REPLAY_001",
        profile="soft_fresh",
        freshness="verified_fresh",
        source_provenance=SourceProvenance.RECORDED_REPLAY,
    )
    assert replay_sample.record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    replay_corrected = apply_label_correction(
        replay_sample.record,
        field="freshness",
        new_value="verified_stale",
        reason="Correction on replay",
        actor_pseudonym="op_0123456789abcdef",
        label_source="qa_supervisor",
    )
    assert replay_corrected["provenance"]["original_source_provenance"] == SourceProvenance.RECORDED_REPLAY.value
    assert replay_corrected["training_eligibility_by_task"]["freshness"]["eligible"] is False


def test_backward_compatible_legacy_v1_loader_never_guesses_unverified_fields():
    # 1. Legacy paper_bag_joint_391 recording with flat object_label='stale_baguette'
    legacy_391 = {
        "episode_id": "ep_0042",
        "object_label": "stale_baguette",
        "sample_id": "baguette_07",
        "npz_file": "episodes/ep_0042.npz",
        "content_sha256": "a" * 64,
        "trust_tier": "GOLD",
        "operator_id": "winnie@bakery.org",  # raw email PII in legacy data
        "device_id": "/Users/winnie/glove",
        "finger_names": ["Ring-Tip", "Little-Tip"],
        "n_taxels_per_finger": 85,
        "n_frames": 60,
        "sample_rate_hz": 91.0,
    }
    # Without trust_legacy_provenance, missing provenance fails closed for training eligibility
    upgraded_strict = upgrade_legacy_record(legacy_391, trust_legacy_provenance=False)
    assert validate_worker_collection_record(upgraded_strict) == []
    assert upgraded_strict["product_identity"] == "stale_baguette"
    # NEVER guesses freshness='verified_stale' from product_identity='stale_baguette'!
    assert upgraded_strict["freshness"] is None
    assert upgraded_strict["proofing_condition"] is None
    assert upgraded_strict["texture_firmness"] is None
    assert upgraded_strict["missing_label_indicators"]["product_identity"] is False
    assert upgraded_strict["missing_label_indicators"]["freshness"] is True
    assert "@" not in upgraded_strict["operator_pseudonym"]
    assert "/" not in upgraded_strict["device_pseudonym"]
    assert upgraded_strict["training_eligibility_by_task"]["product_identity"]["eligible"] is False

    # With explicit trust_legacy_provenance=True (trusted historical archive), product_identity is eligible
    upgraded_trusted = upgrade_legacy_record(legacy_391, trust_legacy_provenance=True)
    assert upgraded_trusted["training_eligibility_by_task"]["product_identity"]["eligible"] is True
    assert upgraded_trusted["training_eligibility_by_task"]["freshness"]["eligible"] is False

    # 2. Legacy flat condition recording (object_label='verified_fresh') maps ONLY to freshness
    legacy_cond = {
        "episode_id": "ep_0099",
        "object_label": "verified_fresh",
        "product_id": "verified_fresh",  # legacy recorder defaulted product_id to gt_lbl
        "sample_id": "loaf_09",
        "npz_file": "episodes/ep_0099.npz",
        "raw_tactile_sha256": "b" * 64,
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "ground_truth_source": "independent_batch_verification",
        "trust_tier": "GOLD",
    }
    # Unwrapped: new prospective physical recording stays quarantined fail-closed by default
    upgraded_cond_unconfirmed = upgrade_legacy_record(legacy_cond)
    assert validate_worker_collection_record(upgraded_cond_unconfirmed) == []
    assert upgraded_cond_unconfirmed["freshness"] == "verified_fresh"
    assert upgraded_cond_unconfirmed["product_identity"] is None
    assert upgraded_cond_unconfirmed["training_eligibility_by_task"]["freshness"]["eligible"] is False
    # With explicit narrow confirmation for loaf_09, freshness becomes eligible while product stays None
    compat_loaf = _scoped_compat(specimen_ids=("loaf_09",), evidence="test_legacy_cond_confirmed")
    upgraded_cond = upgrade_legacy_record(legacy_cond, worker_compatibility=compat_loaf)
    assert validate_worker_collection_record(upgraded_cond, worker_compatibility=compat_loaf) == []
    assert upgraded_cond["freshness"] == "verified_fresh"
    assert upgraded_cond["product_identity"] is None
    assert upgraded_cond["training_eligibility_by_task"]["freshness"]["eligible"] is True
    assert upgraded_cond["training_eligibility_by_task"]["product_identity"]["eligible"] is False


def test_worker_dataset_sink_emits_canonical_13_field_record_and_tracks_undo_and_correction(tmp_path: Path):
    rig = Rig(tmp_path, episode_sink=None, target=2)
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="glove_station_01")
    rig.c.episode_sink = sink
    rig.c.on_undo = sink.mark_undone

    rig.pinch()
    ep = rig.session.episodes()[0]
    npz = Path(ep.data_ref)
    meta_path = npz.with_name(f"{npz.stem}_meta.json")

    assert sink.last_canonical_record is not None
    assert validate_worker_collection_record(sink.last_canonical_record) == []
    # WorkerDatasetSink itself never marks new recordings compatible (fail-closed quarantine)
    assert sink.last_canonical_record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    compat_sink = _scoped_compat(
        specimen_ids=(str(sink.last_canonical_record["physical_specimen_id"]),),
        evidence="test_worker_dataset_sink",
    )
    loaded = load_worker_collection_record(meta_path, worker_compatibility=compat_sink)
    assert validate_worker_collection_record(loaded, worker_compatibility=compat_sink) == []
    assert loaded["schema_version"] == WORKER_COLLECTION_SCHEMA_VERSION
    assert loaded["product_identity"] == "white_sandwich_bread"
    assert loaded["freshness"] == "verified_fresh"
    assert loaded["proofing_condition"] is None
    assert loaded["texture_firmness"] is None
    assert loaded["training_eligibility_by_task"]["product_identity"]["eligible"] is True
    assert loaded["training_eligibility_by_task"]["freshness"]["eligible"] is True
    assert loaded["training_eligibility_by_task"]["proofing_condition"]["eligible"] is False

    # Supervisor label correction updates canonical record & appends to label_corrections
    sink.correct_episode_label(
        npz,
        "verified_stale",
        supervisor_id="sup_01",
        reason="Batch verified stale on audit",
    )
    after_corr = load_worker_collection_record(meta_path, worker_compatibility=compat_sink)
    assert validate_worker_collection_record(after_corr, worker_compatibility=compat_sink) == []
    assert after_corr["freshness"] == "verified_stale"
    assert len(after_corr["label_corrections"]) == 1
    assert after_corr["provenance"]["source_provenance"] == SourceProvenance.CORRECTED_LABEL.value
    assert after_corr["provenance"]["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value
    assert after_corr["training_eligibility_by_task"]["freshness"]["eligible"] is True

    # Undo marks episode ineligible for every task (even with explicit compatibility confirmation)
    rig.c.undo(now=rig.t)
    after_undo = load_worker_collection_record(meta_path, worker_compatibility=compat_sink)
    for task in ("product_identity", "freshness", "proofing_condition", "texture_firmness"):
        assert after_undo["training_eligibility_by_task"][task]["eligible"] is False


# ---------------------------------------------------------------------------
# 5. Legacy Gen-3 Classifier Preservation & Write Protection
# ---------------------------------------------------------------------------


def test_legacy_gen3_production_model_preserved_and_write_protected():
    assert REAL_GEN3_MODEL.exists() and REAL_GEN3_META.exists()
    sha_before = hashlib.sha256(REAL_GEN3_MODEL.read_bytes()).hexdigest()
    meta_sha_before = hashlib.sha256(REAL_GEN3_META.read_bytes()).hexdigest()

    clf = TaskScopedClassifier.load_legacy_gen3_product_identity(
        REAL_GEN3_MODEL,
        meta_path=REAL_GEN3_META,
    )
    assert clf.task_name == TaskName.PRODUCT_IDENTITY.value
    assert clf.source_tag == "legacy_gen3_baseline"
    assert clf.model.model_generation == 3
    assert tuple(clf.class_names) == LEGACY_GEN3_PRODUCT_IDENTITIES

    ep, _, _ = _make_tactile_episode(42, profile="flaky_crisp")
    pred = clf.predict(ep)
    assert pred.task_name == TaskName.PRODUCT_IDENTITY.value
    assert pred.predicted_class in LEGACY_GEN3_PRODUCT_IDENTITIES

    # Attempting to overwrite paper_bag_tacnet.npz via TaskScopedClassifier.save MUST fail
    with pytest.raises(PermissionError):
        clf.save(REAL_GEN3_MODEL)

    assert hashlib.sha256(REAL_GEN3_MODEL.read_bytes()).hexdigest() == sha_before
    assert hashlib.sha256(REAL_GEN3_META.read_bytes()).hexdigest() == meta_sha_before


def test_independent_promotion_gate_holds_unchanged_candidate_and_deduplicates_raw_hashes(tmp_path: Path):
    models_root = tmp_path / "models"
    samples: List[TaskLabeledSample] = []
    seed = 800
    for i in range(6):
        for _rep in range(2):
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=f"H_FR_{i}",
                    profile="soft_fresh",
                    product_identity="flaky_croissant",
                    freshness="verified_fresh",
                )
            )
            seed += 1
            samples.append(
                _make_sample(
                    seed,
                    specimen_id=f"H_ST_{i}",
                    profile="hard_stale",
                    product_identity="stale_baguette",
                    freshness="verified_stale",
                )
            )

    # Duplicate raw tactile arrays under brand-new specimen IDs MUST be deduplicated (zero inflation)
    dup_ep, dup_raw_sha, dup_active_sha = _make_tactile_episode(801, profile="soft_fresh")
    dup_rec = build_worker_collection_record(
        physical_specimen_id="FORGED_NEW_SPECIMEN_ID",
        original_recording_id="rec_dup_001",
        batch_id="B_DUP",
        operator_pseudonym="op_0123456789abcdef",
        device_pseudonym="dev_0123456789abcdef",
        raw_tactile_measurements={
            "npz_file": "episodes/rec_dup_001.npz",
            "raw_tactile_sha256": dup_raw_sha,
            "active_contact_tactile_sha256": dup_active_sha,
        },
        product_identity="flaky_croissant",
        freshness="verified_fresh",
        label_source="human_worker_verified",
        raw_tactile_sha256=dup_raw_sha,
        active_contact_tactile_sha256=dup_active_sha,
    )
    samples_with_dup = list(samples) + [TaskLabeledSample(record=dup_rec, tensors=dup_ep)]

    compat_dup = _scoped_compat(
        batch_ids=("B20261225-01", "B_DUP"),
        evidence="test_independent_promotion_gate",
    )
    res1 = train_and_evaluate_task(
        TaskName.FRESHNESS,
        samples_with_dup,
        models_root=models_root,
        val_fraction=0.0,
        seed=42,
        worker_compatibility=compat_dup,
    )
    assert res1.promoted is True
    assert res1.generation == 1
    assert res1.eligibility_summary["dedup_skipped"] == 1
    assert res1.data_gate["unique_specimens_total"] == 12

    # Re-running with exact same data & zero improvement is HELD fail-closed (Gen 1 stays active)
    res2 = train_and_evaluate_task(
        TaskName.FRESHNESS,
        samples_with_dup,
        models_root=models_root,
        val_fraction=0.0,
        seed=42,
        worker_compatibility=compat_dup,
    )
    assert res2.promoted is False
    assert res2.status == "HELD_NO_IMPROVEMENT"
    assert res2.generation == 2
    assert TaskModelStore(models_root, TaskName.FRESHNESS).load_active_classifier().model.model_generation == 1
    # product_identity was never even touched
    assert TaskModelStore(models_root, TaskName.PRODUCT_IDENTITY).load_active_classifier() is None


# ---------------------------------------------------------------------------
# 6. Repair Cycle 1 Adversarial Regression Tests (All 6 Blocking Findings + Nits)
# ---------------------------------------------------------------------------


def test_regression_finding1_worker_sink_on_disk_sync_and_mixed_corrections(tmp_path: Path):
    """Finding 1: raw _meta.json on disk stays 100% consistent after correct_episode_label() and mark_undone(),
    mixed product_identity corrections record the true prior product value (never stale freshness),
    and prior apply_label_correction entries never mask new correction_history entries.
    """
    rig = Rig(tmp_path, episode_sink=None, target=2)
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="glove_station_01")
    rig.c.episode_sink = sink
    rig.c.on_undo = sink.mark_undone

    rig.pinch()
    ep = rig.session.episodes()[0]
    npz = Path(ep.data_ref)
    meta_path = npz.with_name(f"{npz.stem}_meta.json")

    # 1. Freshness correction updates RAW _meta.json on disk immediately (top-level + embedded)
    sink.correct_episode_label(npz, "verified_stale", supervisor_id="sup_01", reason="Moisture test failed")
    raw_disk = json.loads(meta_path.read_text(encoding="utf-8"))
    assert raw_disk["freshness"] == "verified_stale"
    assert raw_disk["worker_collection_record"]["freshness"] == "verified_stale"
    assert len(raw_disk["label_corrections"]) == 1
    assert raw_disk["label_corrections"][0]["field"] == "freshness"
    assert raw_disk["label_corrections"][0]["old_value"] == "verified_fresh"
    assert raw_disk["label_corrections"][0]["new_value"] == "verified_stale"
    assert validate_worker_collection_record(raw_disk["worker_collection_record"]) == []

    # 2. Mixed product_identity correction records true prior product ('white_sandwich_bread'), NOT 'verified_stale'
    sink.correct_episode_label(npz, "brioche_bun", supervisor_id="sup_02", reason="Wrong SKU scanned")
    raw_disk2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert raw_disk2["product_identity"] == "brioche_bun"
    assert raw_disk2["freshness"] == "verified_stale"
    assert raw_disk2["worker_collection_record"]["product_identity"] == "brioche_bun"
    assert raw_disk2["worker_collection_record"]["freshness"] == "verified_stale"
    assert len(raw_disk2["label_corrections"]) == 2
    assert raw_disk2["label_corrections"][1]["field"] == "product_identity"
    assert raw_disk2["label_corrections"][1]["old_value"] == "white_sandwich_bread"
    assert raw_disk2["label_corrections"][1]["new_value"] == "brioche_bun"
    assert validate_worker_collection_record(raw_disk2["worker_collection_record"]) == []

    # 3. Prior apply_label_correction entries must NEVER suppress syncing a newer correction_history entry
    wcr_with_extra = apply_label_correction(
        raw_disk2["worker_collection_record"],
        field="texture_firmness",
        new_value="verified_firm",
        reason="Manual durometer audit",
        actor_pseudonym="op_0123456789abcdef",
        label_source="lab_reference_test",
    )
    raw_disk2["worker_collection_record"] = wcr_with_extra
    raw_disk2["correction_history"].append(
        {
            "action": "correct_label",
            "old_label": "brioche_bun",
            "new_label": "pretzel",
            "supervisor_id": "sup_03",
            "reason": "Re-verified pretzel",
            "timestamp_utc": "2026-12-25T15:00:00.000+00:00",
        }
    )
    synced = upgrade_legacy_record(raw_disk2)
    assert synced["product_identity"] == "pretzel"
    assert synced["texture_firmness"] == "verified_firm"
    assert len(synced["label_corrections"]) == 4
    assert synced["label_corrections"][-1]["field"] == "product_identity"
    assert synced["label_corrections"][-1]["old_value"] == "brioche_bun"
    assert synced["label_corrections"][-1]["new_value"] == "pretzel"

    # 4. mark_undone() updates RAW _meta.json on disk immediately so eligibility is False on disk
    rig.c.undo(now=rig.t)
    raw_undone = json.loads(meta_path.read_text(encoding="utf-8"))
    assert raw_undone["excluded_from_training"] is True
    for task in ("product_identity", "freshness", "proofing_condition", "texture_firmness"):
        assert raw_undone["training_eligibility_by_task"][task]["eligible"] is False
        assert raw_undone["worker_collection_record"]["training_eligibility_by_task"][task]["eligible"] is False
    assert validate_worker_collection_record(raw_undone["worker_collection_record"]) == []


def test_regression_finding2_no_bread_fabrication_no_source_laundering_and_strict_orthogonal_upgrade(tmp_path: Path):
    """Finding 2 (+ Nit 3): WorkerDatasetSink never fabricates product_identity='bread',
    never launders ground_truth_source='model_prediction', respects calibration_valid,
    and upgrade_legacy_record rejects cross-task values in explicit orthogonal fields.
    """
    from paxini_grip.worker_mode import CapturedPinch

    sink = WorkerDatasetSink(tmp_path / "shift", device_id="glove_station_02")
    pinch = CapturedPinch(finger_names=("Ring-Tip", "Little-Tip"), calibration_id="cal_01")
    for i in range(25):
        t = i / 91.0
        fz = 2.2 if 4 <= i <= 20 else 0.0
        pts = [(0, 0, 12)] * 15 + [(0, 0, 0)] * 70 if fz > 0 else [(0, 0, 0)] * 85
        pinch.timestamps_s.append(t)
        pinch.raw_forces.append({"Ring-Tip": (0.2, 0.0, fz), "Little-Tip": (0.2, 0.0, fz)})
        pinch.cal_forces.append({"Ring-Tip": (0.2, 0.0, fz), "Little-Tip": (0.2, 0.0, fz)})
        pinch.raw_taxels.append({"Ring-Tip": pts, "Little-Tip": pts})
        pinch.metrics.append({"Ring-Tip": (50.0, 100.0, 0.2), "Little-Tip": (50.0, 100.0, 0.2)})

    # (a) Freshness-only meta (product_identity omitted) MUST keep product_identity=None (NEVER 'bread'!)
    sink(
        pinch,
        {
            "specimen_id": "SPEC_FRESH_ONLY_01",
            "batch_id": "B_FRESH_ONLY",
            "ground_truth_label": "verified_fresh",
            "label_provenance": "independent_batch_verification",
            "worker_id": "worker_01",
        },
    )
    assert sink.last_canonical_record is not None
    assert sink.last_canonical_record["product_identity"] is None
    assert sink.last_canonical_record["freshness"] == "verified_fresh"
    # WorkerDatasetSink stays fail-closed quarantined; narrow confirmation unlocks freshness only
    assert sink.last_canonical_record["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert sink.last_canonical_record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    compat_f = _scoped_compat(batch_ids=("B_FRESH_ONLY",), evidence="test_finding2_fresh_only")
    elig_f = evaluate_training_eligibility_by_task(sink.last_canonical_record, worker_compatibility=compat_f)
    assert elig_f["product_identity"]["eligible"] is False
    assert elig_f["freshness"]["eligible"] is True

    # (b) Explicit ground_truth_source='model_prediction' MUST raise GroundTruthViolationError (never laundered!)
    with pytest.raises(GroundTruthViolationError):
        sink(
            pinch,
            {
                "specimen_id": "SPEC_BAD_SRC_01",
                "batch_id": "B_BAD",
                "ground_truth_label": "verified_fresh",
                "ground_truth_source": "model_prediction",
                "worker_id": "worker_01",
            },
        )

    # (c) Nit 3: calibration_valid=False in meta is respected (not hardcoded True)
    sink(
        pinch,
        {
            "specimen_id": "SPEC_BAD_CAL_01",
            "batch_id": "B_CAL",
            "ground_truth_label": "verified_fresh",
            "label_provenance": "independent_batch_verification",
            "calibration_valid": False,
            "worker_id": "worker_01",
        },
    )
    assert sink.last_canonical_record["calibration_and_sensor_health"]["calibration_valid"] is False
    assert sink.last_canonical_record["training_eligibility_by_task"]["freshness"]["eligible"] is False

    # (d) upgrade_legacy_record MUST reject cross-task labels in explicit orthogonal fields
    with pytest.raises(TaskVocabularyError):
        upgrade_legacy_record(
            {
                "episode_id": "ep_cross_01",
                "freshness": "flaky_croissant",
                "product_identity": None,
                "ground_truth_source": "human_worker_verified",
                "source_provenance": "original_physical",
                "raw_tactile_sha256": "c" * 64,
            }
        )
    with pytest.raises(TaskVocabularyError):
        upgrade_legacy_record(
            {
                "episode_id": "ep_cross_02",
                "product_identity": "verified_fresh",
                "ground_truth_source": "human_worker_verified",
                "source_provenance": "original_physical",
                "raw_tactile_sha256": "d" * 64,
            }
        )


def test_regression_finding3_double_rollback_symmetry_and_post_rollback_training_lineage(tmp_path: Path):
    """Finding 3: second rollback cleanly restores Gen 2 with exact matching model_id/generation/SHA-256,
    and retraining after rolling back Gen 2 -> Gen 1 uses active Gen 1 as parent & specimen baseline.
    """
    models_root = tmp_path / "models"
    samples: List[TaskLabeledSample] = []
    seed = 1200

    def _add_specimen_pair(tag: str, count: int) -> None:
        nonlocal seed
        for i in range(count):
            for _rep in range(2):
                seed += 1
                samples.append(
                    _make_sample(seed, specimen_id=f"{tag}_FR_{i:02d}", profile="soft_fresh", freshness="verified_fresh")
                )
                seed += 1
                samples.append(
                    _make_sample(seed, specimen_id=f"{tag}_ST_{i:02d}", profile="hard_stale", freshness="verified_stale")
                )

    # Gen 1: 12 unique specimens (24 episodes)
    compat_rb = _scoped_compat(batch_ids=("B20261225-01",), evidence="test_finding3_rollback")
    _add_specimen_pair("G1", 6)
    res1 = train_and_evaluate_task(
        TaskName.FRESHNESS, samples, models_root=models_root, seed=17, worker_compatibility=compat_rb
    )
    assert res1.promoted is True and res1.generation == 1

    store = TaskModelStore(models_root, TaskName.FRESHNESS)
    gen1_sha = store.load_rollback_state()["active"]["artifact_checksum"]

    # Gen 2: 16 unique specimens (32 episodes)
    _add_specimen_pair("G2", 2)
    res2 = train_and_evaluate_task(
        TaskName.FRESHNESS, samples, models_root=models_root, seed=19, worker_compatibility=compat_rb
    )
    assert res2.promoted is True and res2.generation == 2
    gen2_sha = store.load_rollback_state()["active"]["artifact_checksum"]
    assert gen1_sha != gen2_sha

    # 1st rollback: Gen 2 -> Gen 1
    rb1 = store.rollback(reason="first rollback")
    assert rb1["rolled_back"] is True
    assert rb1["restored_generation"] == 1
    assert rb1["restored_model_id"] == "tacnet91_gen_001"
    assert rb1["restored_checksum"] == gen1_sha

    # 2nd rollback: Gen 1 -> Gen 2 (symmetric swap must preserve Gen 2 weights, generation, model_id, SHA-256!)
    rb2 = store.rollback(reason="second rollback back to gen 2")
    assert rb2["rolled_back"] is True
    assert rb2["restored_generation"] == 2
    assert rb2["restored_model_id"] == "tacnet91_gen_002"
    assert rb2["restored_checksum"] == gen2_sha
    reg_after_rb2 = store.model_registry.load()
    assert reg_after_rb2["active_generation"] == 2
    assert reg_after_rb2["active_model_id"] == "tacnet91_gen_002"
    assert store.load_active_classifier().model.model_generation == 2

    # 3rd rollback: back to Gen 1 (12 specimens)
    rb3 = store.rollback(reason="stay on gen 1")
    assert rb3["restored_generation"] == 1
    assert store.active_registry_entry()["generation"] == 1
    assert store.active_registry_entry()["unique_physical_specimen_count"] == 12

    # Retrain Gen 3 on 14 unique specimens (> active Gen 1's 12, < rolled-back Gen 2's 16)
    samples_14 = list(samples[:24])  # original 12 specimens
    for _rep in range(2):
        seed += 1
        samples_14.append(_make_sample(seed, specimen_id="G3_FR_00", profile="soft_fresh", freshness="verified_fresh"))
        seed += 1
        samples_14.append(_make_sample(seed, specimen_id="G3_ST_00", profile="hard_stale", freshness="verified_stale"))

    res3 = train_and_evaluate_task(
        TaskName.FRESHNESS, samples_14, models_root=models_root, seed=23, worker_compatibility=compat_rb
    )
    assert res3.promoted is True
    assert res3.generation == 3
    assert res3.registry_entry is not None
    assert res3.registry_entry["parent_model"] == "tacnet91_gen_001"
    assert res3.registry_entry["rollback_reference"]["generation"] == 1


def test_regression_finding4_fail_closed_provenance_mismatch_qc_and_validator():
    """Finding 4: evaluate_training_eligibility_by_task blocks top/nested provenance mismatch and
    UNLABELLED / training_eligible=False QC; validate_worker_collection_record catches laundered
    provenance and contradictory eligibility.
    """
    sample = _make_sample(1401, specimen_id="SPEC_F4", profile="soft_fresh", freshness="verified_fresh")
    rec = dict(sample.record)

    # (a) Top-level recorded_replay vs stale nested original_physical MUST fail closed
    mismatched = json.loads(json.dumps(rec))
    mismatched["source_provenance"] = SourceProvenance.RECORDED_REPLAY.value
    elig_mis = evaluate_training_eligibility_by_task(mismatched)
    assert elig_mis["freshness"]["eligible"] is False
    assert any("provenance_mismatch" in r or "ineligible_provenance" in r for r in elig_mis["freshness"]["reasons"])
    assert validate_worker_collection_record(mismatched) != []

    # (b) data_quality_status UNLABELLED or training_eligible=False MUST fail closed
    for bad_qc in (
        {"status": "UNLABELLED", "training_eligible": False},
        {"status": "GOLD", "training_eligible": False},
        {"status": "UNLABELLED"},
    ):
        rec_qc = json.loads(json.dumps(rec))
        rec_qc["data_quality_status"] = bad_qc
        elig_qc = evaluate_training_eligibility_by_task(rec_qc)
        assert elig_qc["freshness"]["eligible"] is False

    # (c) Laundered provenance MUST fail validate_worker_collection_record
    laundered = json.loads(json.dumps(rec))
    laundered["provenance"]["source_provenance"] = SourceProvenance.ORIGINAL_PHYSICAL.value
    laundered["provenance"]["original_source_provenance"] = SourceProvenance.RECORDED_REPLAY.value
    laundered["source_provenance"] = SourceProvenance.ORIGINAL_PHYSICAL.value
    laundered["original_source_provenance"] = SourceProvenance.RECORDED_REPLAY.value
    errs_launder = validate_worker_collection_record(laundered)
    assert any("Laundered provenance" in e for e in errs_launder)

    # (d) Tampered recorded_replay record claiming eligible=True MUST fail validate_worker_collection_record
    replay_rec = json.loads(
        json.dumps(
            _make_sample(
                1402,
                specimen_id="SPEC_F4_REPLAY",
                profile="soft_fresh",
                freshness="verified_fresh",
                source_provenance=SourceProvenance.RECORDED_REPLAY,
            ).record
        )
    )
    assert validate_worker_collection_record(replay_rec) == []
    replay_rec["training_eligibility_by_task"]["freshness"]["eligible"] = True
    errs_tamper = validate_worker_collection_record(replay_rec)
    assert any("contradicts computed eligibility" in e for e in errs_tamper)


def test_regression_finding5_online_enroll_provenance_and_eager_load_state_validation(tmp_path: Path):
    """Finding 5 (+ Nit 5): enroll_new_class enforces physical-original provenance guard, and
    load_state eagerly rejects tampered cross-task enrolled_classes.
    """
    clf = TaskScopedClassifier.load_legacy_gen3_product_identity(REAL_GEN3_MODEL, meta_path=REAL_GEN3_META)
    state_path = tmp_path / "tasks" / "product_identity" / "online_state.npz"
    adapter = TaskScopedOnlineAdapter(TaskName.PRODUCT_IDENTITY, clf, state_path=state_path)
    ep, _, _ = _make_tactile_episode(1501, profile="flaky_crisp")

    # Replays / synthetic fixtures MUST be blocked on enroll_new_class
    for bad_prov in (
        SourceProvenance.RECORDED_REPLAY,
        SourceProvenance.SYNTHETIC_FIXTURE,
        SourceProvenance.AUGMENTED,
        SourceProvenance.DERIVED,
    ):
        with pytest.raises(GroundTruthViolationError):
            adapter.enroll_new_class("sourdough_loaf", [ep], source_provenance=bad_prov)
    assert adapter.online_updates == 0
    assert not state_path.exists()

    # Physical-original enrollment succeeds and persists
    adapter.enroll_new_class("sourdough_loaf", [ep], source_provenance=SourceProvenance.ORIGINAL_PHYSICAL)
    assert state_path.exists()

    # Nit 5: tampering online_state.npz with a cross-task class ('verified_fresh') fails eagerly on load_state()
    with np.load(state_path, allow_pickle=False) as d:
        phis = d["sample_phis"].copy()
        zs = d["sample_zs"].copy()
        meta = json.loads(str(d["state_json"].item()))
    meta["enrolled_classes"].append("verified_fresh")
    np.savez_compressed(state_path, sample_phis=phis, sample_zs=zs, state_json=np.array(json.dumps(meta), dtype=np.str_))

    fresh_adapter = TaskScopedOnlineAdapter(TaskName.PRODUCT_IDENTITY, clf, state_path=state_path)
    with pytest.raises(TaskVocabularyError):
        fresh_adapter.load_state()


def test_regression_finding6_custom_task_only_correction_and_hardened_nits(tmp_path: Path):
    """Finding 6 (+ Nits 1, 2, 4): apply_label_correction works on custom-task-only records,
    evaluate_task_data_gate fails closed on raw replay/model_prediction dicts, custom closed
    vocabularies without verified_ prefix are blocked in product_identity, and default
    NoRegressionGateConfig keeps min_eval_episodes=8.
    """
    reg = build_default_task_registry()
    reg.register(
        TaskDefinition(
            name="crumb_density",
            field_name="crumb_density",
            phase_enabled=False,
            gated=True,
            closed_vocabulary=("dense_crumb", "open_crumb"),  # intentionally no `verified_` prefix (Nit 4)
            data_gate=TaskDataGateConfig(min_unique_specimens_total=4, min_unique_specimens_per_class=2),
        )
    )

    # Nit 4: custom closed vocabulary without `verified_` prefix is rejected in product_identity
    with pytest.raises(TaskVocabularyError):
        reg.validate_label(TaskName.PRODUCT_IDENTITY, "dense_crumb")

    # Finding 6: custom-task-only record (all 4 built-in fields None) corrected cleanly without crash
    _, raw_sha, active_sha = _make_tactile_episode(1601, profile="soft_fresh")
    compat_custom = _scoped_compat(batch_ids=("B_CUSTOM",), evidence="test_finding6_custom")
    custom_rec = build_worker_collection_record(
        physical_specimen_id="SPEC_CUSTOM_01",
        original_recording_id="rec_custom_01",
        batch_id="B_CUSTOM",
        operator_pseudonym="op_0123456789abcdef",
        device_pseudonym="dev_0123456789abcdef",
        raw_tactile_measurements={"npz_file": "episodes/rec_custom_01.npz", "raw_tactile_sha256": raw_sha},
        extra_task_labels={"crumb_density": "dense_crumb"},
        label_source="qa_supervisor",
        raw_tactile_sha256=raw_sha,
        active_contact_tactile_sha256=active_sha,
        registry=reg,
        worker_compatibility=compat_custom,
    )
    assert validate_worker_collection_record(custom_rec, registry=reg, worker_compatibility=compat_custom) == []
    assert custom_rec["training_eligibility_by_task"]["crumb_density"]["eligible"] is True

    corrected = apply_label_correction(
        custom_rec,
        field="crumb_density",
        new_value="open_crumb",
        reason="Cross-section inspection showed open crumb",
        actor_pseudonym="op_0123456789abcdef",
        label_source="qa_supervisor",
        registry=reg,
        worker_compatibility=compat_custom,
    )
    assert validate_worker_collection_record(corrected, registry=reg, worker_compatibility=compat_custom) == []
    assert corrected["extra_task_labels"]["crumb_density"] == "open_crumb"
    assert corrected["label_source"] == "qa_supervisor"
    assert corrected["label_corrections"][0]["field"] == "crumb_density"
    assert corrected["label_corrections"][0]["old_value"] == "dense_crumb"
    assert corrected["label_corrections"][0]["new_value"] == "open_crumb"
    assert corrected["training_eligibility_by_task"]["crumb_density"]["eligible"] is True

    # Nit 1: direct evaluate_task_data_gate on raw dicts fails closed on recorded_replay / model_prediction
    raw_bad_dicts = [
        {
            "physical_specimen_id": f"BAD_R_{i}",
            "freshness": "verified_fresh" if i % 2 == 0 else "verified_stale",
            "source_provenance": "recorded_replay",
            "label_source": "human_worker_verified",
        }
        for i in range(12)
    ] + [
        {
            "physical_specimen_id": f"BAD_M_{i}",
            "freshness": "verified_fresh" if i % 2 == 0 else "verified_stale",
            "source_provenance": "original_physical",
            "label_source": "model_prediction",
        }
        for i in range(12)
    ]
    gate_bad = evaluate_task_data_gate(TaskName.FRESHNESS, raw_bad_dicts)
    assert gate_bad.status == "INSUFFICIENT_DATA"
    assert gate_bad.passed is False
    assert gate_bad.unique_specimens_total == 0

    # Nit 2: default NoRegressionGateConfig enforces min_eval_episodes=8 (holds when benchmark n=4 < 8)
    small_samples = [
        _make_sample(1700 + i, specimen_id=f"SM_FR_{i}", profile="soft_fresh", freshness="verified_fresh")
        for i in range(6)
    ] + [
        _make_sample(1800 + i, specimen_id=f"SM_ST_{i}", profile="hard_stale", freshness="verified_stale")
        for i in range(6)
    ]
    res_small = train_and_evaluate_task(
        TaskName.FRESHNESS,
        small_samples,
        models_root=tmp_path / "models_nit2",
        seed=3,
        worker_compatibility=_scoped_compat(batch_ids=("B20261225-01",), evidence="test_finding6_nit2"),
    )
    assert res_small.promoted is False
    assert res_small.status == "HELD_INSUFFICIENT_DATA"


