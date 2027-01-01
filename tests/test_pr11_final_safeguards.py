"""Focused fail-closed regression tests for PR #11 final merge safeguards & protected benchmark integrity.

Covers:
  Section 1 — Four Collection-First Pilot Boundaries:
    1. Condition labels (`verified_*`) and any out-of-vocabulary labels are blocked from
       updating legacy Gen-3 product-classifier weights in Tier-1 (`OnlineRecursiveAdapter`,
       `WorkerModeController`, `batch_collection`) with explicit rejection reasons and 0 state mutation.
    2. Incompatible label vocabularies (including `verified_*` condition labels) are excluded
       fail-closed from existing product-classifier merges and `continuous_train.py` training
       (never silently expanding 7 product classes into 12 mixed product+condition classes).
    3. Experimental candidates and collection-only / pilot mode cannot automatically replace
       the production model (in `evaluate_promotion_gate`, `run_continuous_training`, and
       `WorkerModelUpdater`).
    4. Collection-only mode remains 100% functional (recording, QC, labelling, undo, supervisor
       corrections, and export) when adaptive learning (`--disable-online-learning` / Tier-1
       disabled) and model promotion are disabled.

  Section 2 — Protected Benchmark Integrity (`continuous_train.py` & `validation.py`):
    5. Reproduces the exact previous 79/109 contamination scenario (where fresh
       `build_strict_group_splits` placed 79/109 episodes / 23/24 specimens from Gen-3's
       286-ep / 75-spec training pool into the evaluation benchmark) and proves reconciliation
       and hard exclusion block it (0/105 contamination).
    6. Unknown pretrained model training membership fails closed (`independent_evaluation=False`,
       `HELD_UNVERIFIED_EVALUATION`, refuses to claim independent benchmark).
    7. Historical benchmarks are clearly tagged `historical_reference` while fresh prospective
       physical worker evaluation datasets are tagged `prospective_physical` and strictly
       exclude all historical specimens.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from paxini_grip.batch_collection import (
    VERIFIED_CONDITION_LABELS,
    BatchCollectionSession,
    VerifiedCondition,
    check_label_vocabulary_compatibility,
    is_verified_condition_label,
)
from paxini_grip.blind_classifier import (
    AsyncOnlineLearningWorker,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)
from paxini_grip.cli import build_parser as build_cli_parser
from paxini_grip.dataset_recorder import (
    VisuoTactileDatasetRecorder,
    load_correction_audit,
)
from paxini_grip.episode_qc import SourceProvenance
from paxini_grip.hf_sync import LocalStagingHFBackend, pack_shift_archive
from paxini_grip.model_registry import CentralModelRegistry, WorkerModelUpdater
from paxini_grip.validation import (
    BENCHMARK_ROLE_HISTORICAL_REFERENCE,
    BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
    BenchmarkContaminationError,
    ForcePromoteForbiddenError,
    NoRegressionGateConfig,
    ProtectedBenchmarkSplit,
    assert_no_pretrained_training_contamination,
    build_prospective_physical_benchmark,
    build_strict_group_splits,
    evaluate_promotion_gate,
)
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from paxini_grip.worker_mode import (
    AudioFeedback,
    WorkerDatasetSink,
    WorkerModeController,
)
from scripts.continuous_train import (
    build_parser as build_ct_parser,
    run_continuous_training,
)

REAL_GEN3_MODEL_NPZ = Path("models/paper_bag_tacnet.npz")
FINGERS_2 = ("Thumb-Tip", "Index-Tip")
DT = 1.0 / 91.0

# Exact 94-specimen / 391-episode Gen-3 historical split descriptor
# (75 train specimens = 286 eps, 19 test specimens = 105 eps)
GEN3_391_SPECIMEN_TABLE = [
    ("pretzel_A", "pretzel", "test", 30),
    ("pretzel_B", "pretzel", "train", 15),
    ("fake_A", "fake_foam", "train", 30),
    ("fake_B", "fake_foam", "test", 30),
    ("fresh_dough_raw_dough_ep_0001", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0002", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0003", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0004", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0005", "raw_dough", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0008", "flaky_croissant", "test", 1),
    ("fresh_dough_flaky_croissant_ep_0009", "flaky_croissant", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0010", "flaky_croissant", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0011", "flaky_croissant", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0012", "flaky_croissant", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0013", "flaky_croissant", "train", 1),
    ("fresh_dough_flaky_croissant_ep_0014", "flaky_croissant", "train", 1),
    ("fresh_dough_raw_dough_ep_0015", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0016", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0017", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0018", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0019", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0020", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0021", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0022", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0023", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0024", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0025", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0026", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0027", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0028", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0029", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0030", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0031", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0032", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0033", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0034", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0035", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0036", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0037", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0038", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0039", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0040", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0041", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0042", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0043", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0044", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0045", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0046", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0047", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0048", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0049", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0050", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0051", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0052", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0053", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0054", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0055", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0056", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0057", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0058", "raw_dough", "train", 1),
    ("fresh_dough_raw_dough_ep_0059", "raw_dough", "test", 1),
    ("fresh_dough_raw_dough_ep_0060", "raw_dough", "test", 1),
    ("croissant_A", "flaky_croissant", "train", 15),
    ("wearable_qa_fresh_soft_bun_ep_0001", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0002", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0003", "fresh_soft_bun", "test", 1),
    ("wearable_qa_flaky_croissant_ep_0004", "flaky_croissant", "test", 1),
    ("wearable_qa_flaky_croissant_ep_0005", "flaky_croissant", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0006", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0007", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0008", "fresh_soft_bun", "test", 1),
    ("wearable_qa_fresh_soft_bun_ep_0009", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0010", "fresh_soft_bun", "test", 1),
    ("wearable_qa_flaky_croissant_ep_0015", "flaky_croissant", "train", 1),
    ("wearable_qa_flaky_croissant_ep_0016", "flaky_croissant", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0017", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0018", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0019", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0020", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0021", "fresh_soft_bun", "train", 1),
    ("wearable_qa_fresh_soft_bun_ep_0022", "fresh_soft_bun", "train", 1),
    ("stale_baguette_01", "stale_baguette", "train", 15),
    ("fresh_soft_bun_01", "fresh_soft_bun", "train", 15),
    ("flaky_croissant_01", "flaky_croissant", "train", 15),
    ("water_bottle_01", "water_bottle", "train", 15),
    ("g2_fake_foam_01", "fake_foam", "train", 15),
    ("g2_flaky_croissant_01", "flaky_croissant", "train", 15),
    ("g2_flaky_croissant_02", "flaky_croissant", "train", 15),
    ("g2_flaky_croissant_03", "flaky_croissant", "train", 15),
    ("g2_flaky_croissant_05", "flaky_croissant", "test", 15),
    ("g2_fresh_soft_bun_01", "fresh_soft_bun", "train", 15),
    ("g2_fresh_soft_bun_02", "fresh_soft_bun", "train", 15),
    ("g2_fresh_soft_bun_03", "fresh_soft_bun", "train", 15),
    ("g2_fresh_soft_bun_05", "fresh_soft_bun", "test", 15),
]


def _make_hw_frame(t: float, fz: float, z_lsb: int) -> HardwareFrameSample:
    forces = {n: (0.2 * fz, 0.1 * fz, float(fz)) for n in FINGERS_2}
    dist = {
        n: [(0, 0, int(z_lsb) if i < 24 else 0) for i in range(85)]
        for n in FINGERS_2
    }
    return HardwareFrameSample(timestamp_s=t, forces_n=forces, distributed_lsb=dist)


def _synth_episode_arrays(stiff: bool, seed: int, n_fingers: int = 2):
    rng = np.random.default_rng(seed)
    t_len = 64
    ts = np.arange(t_len, dtype=np.float64) / 91.0
    env = np.sin(np.linspace(0.0, np.pi, t_len))
    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    peak_fz = 4.6 if stiff else 2.0
    peak_area = 28.0 if stiff else 85.0
    peak_kpa = 305.0 if stiff else 102.0
    for fi in range(n_fingers):
        scale = 1.0 + 0.05 * rng.standard_normal()
        fz = np.clip(peak_fz * scale * env, 0.0, 20.0).astype(np.float32)
        wr[:, fi, 2] = fz
        wr[:, fi, 0] = (0.32 if stiff else 0.72) * fz
        met[:, fi, 0] = (peak_area * env).astype(np.float32)
        met[:, fi, 1] = (peak_kpa * env).astype(np.float32)
        met[:, fi, 2] = np.abs(wr[:, fi, 0])
        n_act = 12 if stiff else 30
        tax[:, fi, :n_act, 2] = np.rint(np.clip((14.0 if stiff else 9.0) * env, 0, 110))[:, None].astype(np.int16)
    return ts, tax, wr, met


def _write_physical_shift(
    root: Path,
    specimens: list[tuple[str, str, bool]],
    *,
    touches_per_specimen: int = 3,
    seed_base: int = 100,
    source_provenance: SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
) -> Path:
    rec = VisuoTactileDatasetRecorder(
        root,
        task="worker_batch_ground_truth",
        finger_names=FINGERS_2,
        source_provenance=source_provenance,
    )
    for si, (label, sid, stiff) in enumerate(specimens):
        for k in range(touches_per_specimen):
            ts, tax, wr, met = _synth_episode_arrays(stiff=stiff, seed=seed_base + si * 30 + k)
            rec.save_episode(
                timestamps_s=ts,
                taxels_seq=tax,
                wrench_seq=wr,
                metrics_seq=met,
                metadata={
                    "object_label": label,
                    "ground_truth_label": label,
                    "ground_truth_source": "independent_batch_verification",
                    "sample_id": sid,
                    "physical_specimen_id": sid,
                    "trust_tier": "GOLD",
                    "operator_id": "op_a",
                    "device_id": "dev_a",
                    "site_id": "site_a",
                },
            )
    return root


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ===========================================================================
# SECTION 1 — Four Fail-Closed Collection-First Pilot Boundaries
# ===========================================================================


def test_guard1_condition_labels_blocked_from_updating_legacy_gen3_tier1(tmp_path: Path):
    """Guard 1: No verified_* condition label (or out-of-vocab label) may update Gen-3 Tier-1."""
    backbone = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    assert len(backbone.class_names) == 7
    assert not any(is_verified_condition_label(c) for c in backbone.class_names)

    # 1a. Helper vocabulary checks
    for cond in VerifiedCondition:
        assert is_verified_condition_label(cond.value) is True
        ok, reason = check_label_vocabulary_compatibility(cond.value, backbone.class_names)
        assert ok is False
        assert reason == f"condition_label_incompatible_with_model_vocabulary:{cond.value}"
        # Even when allow_new_non_condition_classes=True, verified_* condition labels remain blocked
        ok2, reason2 = check_label_vocabulary_compatibility(
            cond.value, backbone.class_names, allow_new_non_condition_classes=True
        )
        assert ok2 is False
        assert "condition_label_incompatible" in reason2

    # 1b. Direct OnlineRecursiveAdapter fail-closed enforcement (0 state mutation)
    adapter = OnlineRecursiveAdapter(backbone)
    ts, tax, wr, met = _synth_episode_arrays(stiff=False, seed=42)
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=list(FINGERS_2))

    state_sha_before = adapter.state_sha256()
    pred_before = adapter.predict(ep)

    bad_labels = list(sorted(VERIFIED_CONDITION_LABELS)) + ["unregistered_sku_xyz"]
    for idx, lbl in enumerate(bad_labels):
        assert adapter.update(ep, lbl, trust_tier="GOLD", was_correction=False, episode_id=f"ep_u_{idx}") is False
        assert adapter.update_exploration([ep, ep], lbl, trust_tier="GOLD", exploration_id=f"exp_{idx}") == 0

    assert adapter.online_updates == 0
    assert adapter.gold_updates == 0
    assert adapter.silver_updates == 0
    assert adapter.corrections == 0
    assert adapter.enrolled_classes == []
    assert adapter._samples == []
    assert adapter.pre_update_predictions == []
    assert adapter.state_sha256() == state_sha_before
    assert adapter.predict(ep).probabilities == pred_before.probabilities
    assert len(adapter.rejected_updates) == 2 * len(bad_labels)
    assert adapter.telemetry()["rejected_update_count"] == 2 * len(bad_labels)
    assert adapter.last_rejection_reason == "label_outside_model_vocabulary:unregistered_sku_xyz"

    # enroll_new_class also blocks verified_* condition labels on a product classifier
    with pytest.raises(ValueError, match="Refusing to enroll condition label"):
        adapter.enroll_new_class("verified_fresh", [ep])
    assert adapter.state_sha256() == state_sha_before
    assert adapter.enrolled_classes == []

    # check_state_compatibility rejects a poisoned persisted state containing verified_fresh
    poisoned_state = tmp_path / "poisoned_online_state.npz"
    adapter.save_state(poisoned_state)
    with np.load(poisoned_state, allow_pickle=False) as d:
        meta = json.loads(str(d["state_json"].item()))
        phis, zs = d["sample_phis"], d["sample_zs"]
    meta["enrolled_classes"] = ["verified_fresh"]
    np.savez_compressed(poisoned_state, sample_phis=phis, sample_zs=zs, state_json=np.array(json.dumps(meta)))
    compat = adapter.check_state_compatibility(poisoned_state)
    assert compat["compatible"] is False
    assert "verified_fresh" in compat["reason"]

    # 1c. End-to-end WorkerModeController + AsyncOnlineLearningWorker against legacy Gen-3
    online_state_path = tmp_path / "worker_online_state.npz"
    online_worker = AsyncOnlineLearningWorker(adapter, state_path=online_state_path)
    try:
        sink = WorkerDatasetSink(tmp_path / "shift_g1", device_id="glove_01", run_qc=True)
        session = BatchCollectionSession(tmp_path / "batch_g1", worker_id="glove_01")
        ctrl = WorkerModeController(
            session,
            audio=AudioFeedback(enabled=False),
            episode_sink=sink,
            on_undo=sink.mark_undone,
            validate_undo=sink.validate_undo,
            online_worker=online_worker,
            pilot_collection=True,
        )
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        assert ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

        # Perform a valid physical pinch with condition label `verified_fresh`
        for _ in range(int(0.5 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 2.2, 12), t)
        for _ in range(int(0.5 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        for _ in range(int(2.0 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

        assert online_worker.flush(timeout=5.0)
        assert online_worker.errors == []
        # Recording & QC succeeded cleanly...
        assert session.progress().accepted == 1
        # ...while Tier-1 legacy Gen-3 stayed 100% untouched!
        assert adapter.online_updates == 0
        assert adapter.state_sha256() == state_sha_before
        assert not online_state_path.exists()
        assert len(ctrl.tier1_rejected_updates) == 1
        assert (
            ctrl.tier1_rejected_updates[0]["reason"]
            == "condition_label_incompatible_with_model_vocabulary:verified_fresh"
        )

        # Subsequent undo also succeeds cleanly without erroring on the skipped Tier-1 update
        undone = ctrl.undo(now=t)
        assert undone is not None
        assert online_worker.flush(timeout=5.0)
        assert adapter.online_updates == 0
        assert adapter.state_sha256() == state_sha_before
    finally:
        online_worker.close(timeout=3.0)


def test_guard2_incompatible_vocab_and_condition_labels_excluded_from_product_training(tmp_path: Path):
    """Guard 2: Incompatible/condition labels cannot enter product merges or continuous training."""
    prod_dir = _write_physical_shift(
        tmp_path / "prod_shift",
        [
            ("fresh_soft_bun", "pb_1", False),
            ("fresh_soft_bun", "pb_2", False),
            ("fresh_soft_bun", "pb_3", False),
            ("fresh_soft_bun", "pb_4", False),
            ("stale_baguette", "sb_1", True),
            ("stale_baguette", "sb_2", True),
            ("stale_baguette", "sb_3", True),
            ("stale_baguette", "sb_4", True),
        ],
        touches_per_specimen=4,
        seed_base=10,
    )
    cond_and_oob_dir = _write_physical_shift(
        tmp_path / "cond_shift",
        [
            ("verified_fresh", "cf_1", False),
            ("verified_stale", "cs_1", True),
            ("verified_underproofed", "cu_1", False),
            ("verified_overproofed", "co_1", True),
            ("verified_soft", "cso_1", False),
            ("verified_firm", "cfi_1", True),
            ("unexpected_extra_sku", "oob_1", True),
        ],
        touches_per_specimen=1,
        seed_base=500,
    )

    # 2a. Explicit target vocabulary allowlist blocks ALL 6 verified_* + unexpected_extra_sku
    gen3_classes = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ).class_names
    compat_g2 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_guard2_scoped_specimens",
        allowed_specimen_ids=frozenset(
            {
                "pb_1", "pb_2", "pb_3", "pb_4", "pb_5",
                "sb_1", "sb_2", "sb_3", "sb_4", "sb_5",
                "cf_1", "cs_1", "cu_1", "co_1", "cso_1", "cfi_1", "oob_1",
            }
        ),
    )
    z1 = tmp_path / "merged_explicit.zip"
    s1 = merge_and_export_colab_bundle(
        [prod_dir, cond_and_oob_dir],
        z1,
        allowed_labels=gen3_classes,
        worker_compatibility=compat_g2,
    )
    assert s1["skipped_incompatible_labels"] == 7
    assert set(s1["class_counts"].keys()) == {"fresh_soft_bun", "stale_baguette"}
    assert "label_outside_model_vocabulary:unexpected_extra_sku" in s1["skipped_label_reasons"]
    for cond in VerifiedCondition:
        assert f"condition_label_incompatible_with_model_vocabulary:{cond.value}" in s1["skipped_label_reasons"]

    # 2b. Even WITHOUT explicit allowed_labels, mixed product+condition merge rejects ALL verified_*
    z2 = tmp_path / "merged_mixed.zip"
    s2 = merge_and_export_colab_bundle(
        [prod_dir, cond_and_oob_dir],
        z2,
        worker_compatibility=compat_g2,
    )
    assert s2["skipped_incompatible_labels"] == 6
    assert not any(is_verified_condition_label(k) for k in s2["class_counts"].keys())

    # 2c. continuous_train.py against an active 2-class product model rejects BOTH condition & OOB labels
    prod_model = tmp_path / "models" / "paper_bag_tacnet.npz"
    state_dir = tmp_path / "state"
    inbox_dir = tmp_path / "inbox"
    pack_shift_archive(prod_dir, inbox_dir / "shifts" / "prod_1.zip", worker_id="w1", shift_id="prod_1")

    r1 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        worker_compatibility=compat_g2,
    )
    assert r1["promoted"] is True
    assert r1["classes"] == ["fresh_soft_bun", "stale_baguette"]

    # Add new valid product specimens + incompatible condition & out-of-vocab shift
    prod_dir_2 = _write_physical_shift(
        tmp_path / "prod_shift_2",
        [
            ("fresh_soft_bun", "pb_5", False),
            ("stale_baguette", "sb_5", True),
        ],
        touches_per_specimen=3,
        seed_base=900,
    )
    pack_shift_archive(prod_dir_2, inbox_dir / "shifts" / "prod_2.zip", worker_id="w2", shift_id="prod_2")
    pack_shift_archive(cond_and_oob_dir, inbox_dir / "shifts" / "cond_oob.zip", worker_id="w3", shift_id="cond_oob")

    r2 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        worker_compatibility=compat_g2,
    )
    assert r2["classes"] == ["fresh_soft_bun", "stale_baguette"]
    assert r2["merge_summary"]["skipped_incompatible_labels"] == 7
    assert not any(is_verified_condition_label(c) for c in r2["classes"])
    assert "unexpected_extra_sku" not in r2["classes"]
    assert set(TacNet91Hz.load(prod_model).class_names) == {"fresh_soft_bun", "stale_baguette"}


def test_guard3_experimental_candidate_and_collection_only_cannot_replace_production_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guard 3: Experimental candidates and collection-only mode cannot auto-replace prod."""
    perfect = {
        "n": 20,
        "unique_specimens": 6,
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "false_acceptance_rate": 0.0,
        "calibration": {"ece": 0.01},
        "per_class": {
            "fresh_soft_bun": {"recall": 1.0, "f1": 1.0, "support": 10},
            "stale_baguette": {"recall": 1.0, "f1": 1.0, "support": 10},
        },
    }
    baseline = {
        **perfect,
        "accuracy": 0.85,
        "macro_f1": 0.85,
        "calibration": {"ece": 0.05},
    }

    # 3a. Direct promotion gate guards
    dec_pilot = evaluate_promotion_gate(perfect, baseline, pilot_collection_only=True)
    assert dec_pilot.promoted is False
    assert dec_pilot.decision_code == "HELD_COLLECTION_ONLY_MODE"

    dec_disabled = evaluate_promotion_gate(
        perfect, baseline, config=NoRegressionGateConfig(allow_auto_promote=False)
    )
    assert dec_disabled.promoted is False
    assert dec_disabled.decision_code == "HELD_COLLECTION_ONLY_MODE"

    dec_exp = evaluate_promotion_gate(perfect, baseline, candidate_is_experimental=True)
    assert dec_exp.promoted is False
    assert dec_exp.decision_code == "HELD_EXPERIMENTAL_CANDIDATE"

    with pytest.raises(ForcePromoteForbiddenError):
        evaluate_promotion_gate(perfect, baseline, force_promote=True)

    # 3b. End-to-end run_continuous_training preserves prod model bytes unchanged
    s1 = _write_physical_shift(
        tmp_path / "s1",
        [
            ("fresh_soft_bun", "p3_b1", False),
            ("fresh_soft_bun", "p3_b2", False),
            ("fresh_soft_bun", "p3_b3", False),
            ("fresh_soft_bun", "p3_b4", False),
            ("stale_baguette", "p3_s1", True),
            ("stale_baguette", "p3_s2", True),
            ("stale_baguette", "p3_s3", True),
            ("stale_baguette", "p3_s4", True),
        ],
        touches_per_specimen=4,
        seed_base=11,
    )
    inbox = tmp_path / "inbox"
    pack_shift_archive(s1, inbox / "shifts" / "s1.zip", worker_id="w1", shift_id="s1")

    prod_model = tmp_path / "models" / "paper_bag_tacnet.npz"
    state_dir = tmp_path / "state"
    compat_g3 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_guard3_scoped_specimens",
        allowed_specimen_ids=frozenset(
            {
                "p3_b1", "p3_b2", "p3_b3", "p3_b4", "p3_b5",
                "p3_s1", "p3_s2", "p3_s3", "p3_s4", "p3_s5",
            }
        ),
    )
    r1 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        worker_compatibility=compat_g3,
    )
    assert r1["promoted"] is True
    prod_sha_before = _file_sha256(prod_model)

    # Add more valid data that would otherwise promote Gen 2
    s2 = _write_physical_shift(
        tmp_path / "s2",
        [("fresh_soft_bun", "p3_b5", False), ("stale_baguette", "p3_s5", True)],
        touches_per_specimen=3,
        seed_base=411,
    )
    pack_shift_archive(s2, inbox / "shifts" / "s2.zip", worker_id="w2", shift_id="s2")

    # (i) pilot_collection_only=True
    r_pilot = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        pilot_collection_only=True,
        prevent_duplicate_runs=False,
        worker_compatibility=compat_g3,
    )
    assert r_pilot["promoted"] is False
    assert r_pilot["decision_code"] == "HELD_COLLECTION_ONLY_MODE"
    assert _file_sha256(prod_model) == prod_sha_before

    # (ii) allow_auto_promote=False
    r_no_promo = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        allow_auto_promote=False,
        prevent_duplicate_runs=False,
        worker_compatibility=compat_g3,
    )
    assert r_no_promo["promoted"] is False
    assert r_no_promo["decision_code"] == "HELD_COLLECTION_ONLY_MODE"
    assert _file_sha256(prod_model) == prod_sha_before

    # (iii) candidate_is_experimental=True
    r_exp = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        candidate_is_experimental=True,
        prevent_duplicate_runs=False,
        worker_compatibility=compat_g3,
    )
    assert r_exp["promoted"] is False
    assert r_exp["decision_code"] == "HELD_EXPERIMENTAL_CANDIDATE"
    assert _file_sha256(prod_model) == prod_sha_before

    # (iv) PAXINI_PILOT_COLLECTION_ONLY=1 environment lock
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    r_env = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=tmp_path / "models" / "archive",
        evolution_log_path=tmp_path / "models" / "evo.json",
        report_md_path=tmp_path / "models" / "REPORT.md",
        prefer_torch=False,
        prevent_duplicate_runs=False,
        worker_compatibility=compat_g3,
    )
    assert r_env["promoted"] is False
    assert r_env["decision_code"] == "HELD_COLLECTION_ONLY_MODE"
    assert _file_sha256(prod_model) == prod_sha_before
    assert TacNet91Hz.load(prod_model).model_generation == 1

    # 3c. WorkerModelUpdater refuses to activate experimental / FORCED_NONPROD entries
    staging = LocalStagingHFBackend(tmp_path / "staging_exp")
    model_repo = "YiChuLau/private-exp-guard"
    staging.create_repo(repo_id=model_repo, repo_type="model", private=True)
    reg_p = tmp_path / "exp_reg.json"
    reg = CentralModelRegistry(reg_p)
    gen1_model = TacNet91Hz.load(prod_model)
    reg.register_generation(
        generation=99,
        model_path=prod_model,
        model=gen1_model,
        parent_model="tacnet91_gen_001",
        training_dataset_version="ds_exp",
        training_code_commit="deadbeef",
        training_configuration={"candidate_is_experimental": True},
        unique_episode_count=10,
        unique_physical_specimen_count=4,
        class_distribution={"fresh_soft_bun": 5, "stale_baguette": 5},
        evaluation_metrics=perfect,
        promotion_decision={"promoted": True, "decision_code": "FORCED_NONPROD", "reasons": ["manual"]},
        experimental=True,
    )
    staging.upload_file(path_or_fileobj=str(reg_p), path_in_repo="models/model_registry.json", repo_id=model_repo, repo_type="model")
    updater = WorkerModelUpdater(
        model_repo=model_repo,
        active_model_path=tmp_path / "worker_live" / "paper_bag_tacnet.npz",
        backup_dir=tmp_path / "worker_live" / "backup",
        api_client=staging,
    )
    upd = updater.check_and_apply_update(is_pinch_active=False)
    assert upd["updated"] is False
    assert not (tmp_path / "worker_live" / "paper_bag_tacnet.npz").exists()


def test_guard4_collection_only_fully_functional_with_online_learning_and_promotion_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guard 4: Recording, QC, labelling, undo, corrections, and export work with Tier-1 & promotion off."""
    # 4a. CLI flags parse & forward cleanly
    cli_parser = build_cli_parser()
    args_w = cli_parser.parse_args(["worker", "--pilot-collection", "--disable-online-learning", "--no-sync"])
    assert args_w.pilot_collection is True
    assert args_w.disable_online_learning is True

    import paxini_grip.worker_mode as wm

    seen_kw = {}
    monkeypatch.setattr(wm, "run_worker_mode", lambda **kw: seen_kw.update(kw) or 0)
    args_w.func(args_w)
    assert seen_kw["pilot_collection"] is True
    assert seen_kw["disable_online_learning"] is True

    ct_args = build_ct_parser().parse_args(["--pilot-collection-only", "--disable-promotion", "--benchmark-role", "prospective_physical"])
    assert ct_args.pilot_collection_only is True
    assert ct_args.disable_promotion is True
    assert ct_args.benchmark_role == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL

    # 4b. Full collection lifecycle with online_learning_enabled=False (Tier-1 disabled)
    backbone = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    adapter = OnlineRecursiveAdapter(backbone)
    state_sha_before = adapter.state_sha256()
    online_worker = AsyncOnlineLearningWorker(adapter, state_path=tmp_path / "state" / "online.npz")

    try:
        shift_dir = tmp_path / "shifts" / "20261225_collection_only"
        sink = WorkerDatasetSink(
            shift_dir,
            device_id="glove_col",
            site_id="bakery_pilot",
            session_id="20261225_collection_only",
            model_version="gen3",
            run_qc=True,
            pilot_collection=True,
            model_production_certified=False,
        )
        session = BatchCollectionSession(tmp_path / "batch_col", worker_id="glove_col")
        ctrl = WorkerModeController(
            session,
            audio=AudioFeedback(enabled=False),
            episode_sink=sink,
            on_undo=sink.mark_undone,
            validate_undo=sink.validate_undo,
            online_worker=online_worker,
            online_learning_enabled=False,
            pilot_collection=True,
            model_production_certified=False,
        )
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        assert ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-88|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / DT)):
            t += DT
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

        def _pinch(peak: float, z: int):
            nonlocal t
            for _ in range(int(0.5 / DT)):
                t += DT
                ctrl.process_frame(_make_hw_frame(t, peak, z), t)
            for _ in range(int(0.5 / DT)):
                t += DT
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
            for _ in range(int(2.0 / DT)):
                t += DT
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

        # Bad pinch rejected by QC
        _pinch(0.45, 5)
        assert session.progress().rejected == 1
        assert session.progress().accepted == 0

        # 3 valid physical pinches recorded with QC GOLD
        _pinch(2.0, 10)
        _pinch(2.8, 14)
        _pinch(3.5, 18)
        assert session.progress().accepted == 3

        # Undo 3rd pinch
        undone = ctrl.undo(now=t)
        assert undone is not None
        assert session.progress().accepted == 2

        # Supervisor correction on 2nd pinch (verified_fresh -> verified_stale)
        active_eps = [e for e in session.episodes(include_undone=False) if e.accepted]
        assert len(active_eps) == 2
        corr = sink.correct_episode_label(
            active_eps[1].data_ref,
            "verified_stale",
            supervisor_id="sup_qa_1",
            reason="sensory_panel_verification",
        )
        assert corr["audit"]["new_label"] == "verified_stale"
        assert corr["audit"]["original_source_provenance"] == SourceProvenance.ORIGINAL_PHYSICAL.value

        # Verify audit log has both undo + correction
        ds_root = WorkerDatasetSink._dataset_root_for_npz(Path(active_eps[0].data_ref))
        audit = load_correction_audit(ds_root)
        assert [a["action"] for a in audit] == ["undo", "correct_label"]

        # Export shift archive & merge bundle cleanly
        shift_zip = tmp_path / "export" / "shift_col.zip"
        pack_info = pack_shift_archive(shift_dir, shift_zip, worker_id="glove_col", shift_id="col_01")
        assert shift_zip.exists() and pack_info["episode_count"] >= 2

        merged_zip = tmp_path / "export" / "merged_col.zip"
        compat_g4 = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="qa_test_pr11",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_guard4_scoped_batch",
            allowed_batch_ids=frozenset({"B20261225-88"}),
        )
        m_sum = merge_and_export_colab_bundle([ds_root], merged_zip, worker_compatibility=compat_g4)
        assert m_sum["total_episodes"] == 2
        assert m_sum["class_counts"] == {"verified_fresh": 1, "verified_stale": 1}

        # Tier-1 adapter remained 100% untouched throughout
        assert online_worker.flush(timeout=5.0)
        assert adapter.online_updates == 0
        assert adapter.state_sha256() == state_sha_before
        assert not (tmp_path / "state" / "online.npz").exists()
    finally:
        online_worker.close(timeout=3.0)


# ===========================================================================
# SECTION 2 — Protected Benchmark Integrity (79/109 Contamination & Roles)
# ===========================================================================


def _build_gen3_391_metadata_items():
    items = []
    train_sids = set()
    test_sids = set()
    ep_idx = 0
    for sid, lbl, split_name, count in GEN3_391_SPECIMEN_TABLE:
        if split_name == "train":
            train_sids.add(sid)
        else:
            test_sids.add(sid)
        for k in range(count):
            ep_idx += 1
            items.append(
                {
                    "episode_id": f"ep_{ep_idx:05d}",
                    "label": lbl,
                    "object_label": lbl,
                    "sample_id": sid,
                    "physical_specimen_id": sid,
                    "raw_tactile_sha256": hashlib.sha256(f"{sid}:{k}".encode()).hexdigest(),
                    "source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
                    "original_source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
                }
            )
    assert len(items) == 391
    assert len(train_sids) == 75
    assert len(test_sids) == 19
    return items, train_sids, test_sids


def test_section2_reproduces_exact_79_of_109_contamination_and_blocks_it(tmp_path: Path):
    """Section 2: Reproduces exact 79/109 historical Gen-3 training contamination and proves fix."""
    items, gen3_train_sids, gen3_test_sids = _build_gen3_391_metadata_items()

    # 1. Reproduce the exact PREVIOUS un-reconciled fresh build_strict_group_splits bug:
    #    Without locked benchmark reconciliation or forbidden_benchmark_specimens, 79/109 benchmark
    #    episodes (23/24 specimens) come from Gen-3's 286-ep / 75-spec training pool!
    unreconciled_splits, _ = build_strict_group_splits(
        items,
        protected_benchmark_specimens=None,
        forbidden_benchmark_specimens=None,
        val_fraction=0.15,
        test_fraction=0.25,
        seed=42,
        enforce_dimensions=("physical_specimen_id",),
    )
    old_bench = unreconciled_splits["benchmark"]
    old_contaminated = [it for it in old_bench if it["physical_specimen_id"] in gen3_train_sids]
    assert len(old_bench) == 109
    assert len(old_contaminated) == 79
    assert len({it["physical_specimen_id"] for it in old_contaminated}) == 23

    # 2. Hard contamination assertion catches the exact 79/109 contamination!
    with pytest.raises(BenchmarkContaminationError, match="79/109"):
        assert_no_pretrained_training_contamination(
            old_bench,
            known_train_specimens=gen3_train_sids,
            context="Gen-3 evaluation benchmark",
        )

    # 3. Reconciled split with protected_benchmark_specimens=gen3_test_sids and
    #    forbidden_benchmark_specimens=gen3_train_sids -> ZERO contamination (0/105)!
    clean_splits, audit = build_strict_group_splits(
        items,
        protected_benchmark_specimens=gen3_test_sids,
        forbidden_benchmark_specimens=gen3_train_sids,
        val_fraction=0.15,
        test_fraction=0.25,
        seed=42,
        enforce_dimensions=("physical_specimen_id",),
    )
    clean_bench = clean_splits["benchmark"]
    assert len(clean_bench) == 105
    assert {it["physical_specimen_id"] for it in clean_bench} == gen3_test_sids
    assert {it["physical_specimen_id"] for it in clean_bench}.isdisjoint(gen3_train_sids)
    assert audit["pretrained_contamination_check"]["contaminated_episodes"] == 0

    # 4. Pre-contaminated protected_benchmark_split is also caught fail-closed
    contaminated_sids = {it["physical_specimen_id"] for it in old_bench}
    with pytest.raises(BenchmarkContaminationError):
        build_strict_group_splits(
            items,
            protected_benchmark_specimens=contaminated_sids,
            forbidden_benchmark_specimens=gen3_train_sids,
            val_fraction=0.15,
            test_fraction=0.25,
            seed=42,
            enforce_dimensions=("physical_specimen_id",),
        )
    pb = ProtectedBenchmarkSplit(tmp_path / "prot_bench.json")
    with pytest.raises(BenchmarkContaminationError):
        pb.save_or_verify(
            benchmark_specimen_ids=contaminated_sids,
            excluded_specimen_ids=gen3_train_sids,
            benchmark_role=BENCHMARK_ROLE_HISTORICAL_REFERENCE,
        )

    # 5. End-to-end continuous_train.py reconciliation of bundled benchmark_split.json ->
    #    protected_benchmark_split.json against a pretrained model whose training membership matches!
    seed_raw = _write_physical_shift(
        tmp_path / "seed_raw",
        [
            ("fresh_soft_bun", "hist_bun_1", False),
            ("fresh_soft_bun", "hist_bun_2", False),
            ("fresh_soft_bun", "hist_bun_3", False),
            ("fresh_soft_bun", "hist_bun_4", False),
            ("stale_baguette", "hist_bag_1", True),
            ("stale_baguette", "hist_bag_2", True),
            ("stale_baguette", "hist_bag_3", True),
            ("stale_baguette", "hist_bag_4", True),
        ],
        touches_per_specimen=3,
        seed_base=77,
    )
    seed_zip = tmp_path / "seed_bundle.zip"
    seed_split_path = tmp_path / "seed_benchmark_split.json"
    compat_sec2_seed = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_section2_seed_specimens",
        allowed_specimen_ids=frozenset(
            {
                "hist_bun_1", "hist_bun_2", "hist_bun_3", "hist_bun_4",
                "hist_bag_1", "hist_bag_2", "hist_bag_3", "hist_bag_4",
            }
        ),
    )
    merge_and_export_colab_bundle(
        [seed_raw],
        seed_zip,
        benchmark_split_path=seed_split_path,
        test_fraction=0.25,
        seed=42,
        worker_compatibility=compat_sec2_seed,
    )
    seed_bs = json.loads(seed_split_path.read_text(encoding="utf-8"))
    hist_train_sids = set(seed_bs["train_sample_ids"])
    hist_test_sids = set(seed_bs["test_sample_ids"])
    assert len(hist_train_sids) == 6 and len(hist_test_sids) == 2

    # Build a pretrained model claiming total_episodes == 24 matching seed_bundle's benchmark_split.json
    base_m = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    w = base_m.weight_dict()
    w["head_w"] = w["head_w"][:2].copy()
    w["head_b"] = w["head_b"][:2].copy()
    w["class_centroids"] = w["class_centroids"][:2].copy()
    pretrained = TacNet91Hz(
        weights=w,
        meta={
            **base_m.metadata_dict(),
            "model_generation": 3,
            "class_names": ["fresh_soft_bun", "stale_baguette"],
            "total_episodes": 24,
            "accuracy_history": [{"generation": 3, "train_episodes": 18, "test_episodes": 6}],
        },
    )
    prod_model_p = tmp_path / "deploy_models" / "paper_bag_tacnet.npz"
    pretrained.save(prod_model_p)

    # Fresh deployment (no protected_benchmark_split.json yet!)
    fresh_state = tmp_path / "fresh_state"
    res = run_continuous_training(
        prod_model_path=prod_model_p,
        state_dir=fresh_state,
        inbox_dir=tmp_path / "empty_inbox",
        seed_bundles=[seed_zip],
        archive_dir=tmp_path / "deploy_models" / "archive",
        evolution_log_path=tmp_path / "deploy_models" / "evo.json",
        report_md_path=tmp_path / "deploy_models" / "REPORT.md",
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_sec2_seed,
    )
    assert res["benchmark_role"] == BENCHMARK_ROLE_HISTORICAL_REFERENCE
    assert res["independent_evaluation"] is True
    assert res["evaluation_independence_status"] == "verified_historical_reference_excluding_pretrained_train"
    assert res["leakage_audit"]["pretrained_contamination_check"]["contaminated_episodes"] == 0

    prot_saved = json.loads((fresh_state / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    assert prot_saved["benchmark_role"] == BENCHMARK_ROLE_HISTORICAL_REFERENCE
    assert prot_saved["independent_evaluation"] is True
    assert set(prot_saved["benchmark_specimen_ids"]) == hist_test_sids
    assert set(prot_saved["benchmark_specimen_ids"]).isdisjoint(hist_train_sids)


def test_section2_unknown_pretrained_membership_fails_closed_no_independent_claim(tmp_path: Path):
    """Section 2: Unknown pretrained model training membership refuses independent_evaluation=True."""
    shift_dir = _write_physical_shift(
        tmp_path / "shift_u",
        [
            ("fresh_soft_bun", "unk_b1", False),
            ("fresh_soft_bun", "unk_b2", False),
            ("fresh_soft_bun", "unk_b3", False),
            ("fresh_soft_bun", "unk_b4", False),
            ("stale_baguette", "unk_s1", True),
            ("stale_baguette", "unk_s2", True),
            ("stale_baguette", "unk_s3", True),
            ("stale_baguette", "unk_s4", True),
        ],
        touches_per_specimen=3,
        seed_base=123,
    )
    # Create a pretrained 2-class model with NO registry entry, NO sidecar, NO matching benchmark_split.json
    base_m = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    w = base_m.weight_dict()
    w["head_w"] = w["head_w"][:2].copy()
    w["head_b"] = w["head_b"][:2].copy()
    w["class_centroids"] = w["class_centroids"][:2].copy()
    mystery_pretrained = TacNet91Hz(
        weights=w,
        meta={
            **base_m.metadata_dict(),
            "model_generation": 3,
            "class_names": ["fresh_soft_bun", "stale_baguette"],
            "total_episodes": 999,
            "accuracy_history": [],
        },
    )
    prod_model_p = tmp_path / "mystery_models" / "paper_bag_tacnet.npz"
    mystery_pretrained.save(prod_model_p)
    sha_before = _file_sha256(prod_model_p)

    state_dir = tmp_path / "mystery_state"
    compat_unk = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_unknown_pretrained_specimens",
        allowed_specimen_ids=frozenset(
            {"unk_b1", "unk_b2", "unk_b3", "unk_b4", "unk_s1", "unk_s2", "unk_s3", "unk_s4"}
        ),
    )
    res = run_continuous_training(
        prod_model_path=prod_model_p,
        state_dir=state_dir,
        inbox_dir=tmp_path / "mystery_inbox",
        extra_datasets=[shift_dir],
        archive_dir=tmp_path / "mystery_models" / "archive",
        evolution_log_path=tmp_path / "mystery_models" / "evo.json",
        report_md_path=tmp_path / "mystery_models" / "REPORT.md",
        prefer_torch=False,
        worker_compatibility=compat_unk,
    )
    assert res["independent_evaluation"] is False
    assert res["evaluation_independence_status"] == "unverified_unknown_pretrained_training_membership"
    assert res["pretrained_membership_source"] == "unknown"
    assert res["promoted"] is False
    assert res["decision_code"] == "HELD_UNVERIFIED_EVALUATION"
    assert _file_sha256(prod_model_p) == sha_before

    prot_saved = json.loads((state_dir / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    assert prot_saved["independent_evaluation"] is False


def test_section2_historical_reference_vs_prospective_physical_benchmark(tmp_path: Path):
    """Section 2: Separate historical_reference vs prospective_physical benchmark roles."""
    # 1. Unit test build_prospective_physical_benchmark
    hist_items, gen3_train_sids, gen3_test_sids = _build_gen3_391_metadata_items()
    prospective_worker_items = [
        {
            "episode_id": "wep_new_1",
            "label": "fresh_soft_bun",
            "physical_specimen_id": "WORKER_NEW_01",
            "raw_tactile_sha256": "1" * 64,
            "source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
            "original_source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
        },
        {
            "episode_id": "wep_new_2",
            "label": "stale_baguette",
            "physical_specimen_id": "WORKER_NEW_02",
            "raw_tactile_sha256": "2" * 64,
            "source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
            "original_source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
        },
        {
            "episode_id": "wep_replay_bad",
            "label": "fresh_soft_bun",
            "physical_specimen_id": "WORKER_REPLAY_01",
            "raw_tactile_sha256": "3" * 64,
            "source_provenance": SourceProvenance.RECORDED_REPLAY.value,
            "original_source_provenance": SourceProvenance.RECORDED_REPLAY.value,
        },
    ]
    prosp = build_prospective_physical_benchmark(
        hist_items + prospective_worker_items,
        historical_specimen_ids=gen3_train_sids | gen3_test_sids,
        known_train_specimens=gen3_train_sids,
    )
    assert prosp["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
    assert prosp["independent_evaluation"] is True
    assert prosp["n_episodes"] == 2
    assert prosp["unique_specimens"] == 2
    assert prosp["specimen_ids"] == ["WORKER_NEW_01", "WORKER_NEW_02"]
    assert prosp["excluded_historical_episodes"] == 391
    assert prosp["excluded_non_physical_episodes"] == 1

    # 2. End-to-end prospective_physical in continuous_train.py
    hist_raw = _write_physical_shift(
        tmp_path / "hist_raw",
        [
            ("fresh_soft_bun", "h_b1", False),
            ("fresh_soft_bun", "h_b2", False),
            ("fresh_soft_bun", "h_b3", False),
            ("stale_baguette", "h_s1", True),
            ("stale_baguette", "h_s2", True),
            ("stale_baguette", "h_s3", True),
        ],
        touches_per_specimen=3,
        seed_base=200,
    )
    hist_zip = tmp_path / "hist_seed.zip"
    compat_prosp = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_prospective_physical_specimens",
        allowed_specimen_ids=frozenset(
            {
                "h_b1", "h_b2", "h_b3", "h_s1", "h_s2", "h_s3",
                "prosp_worker_b1", "prosp_worker_b2", "prosp_worker_s1", "prosp_worker_s2",
            }
        ),
    )
    merge_and_export_colab_bundle(
        [hist_raw],
        hist_zip,
        test_fraction=0.33,
        seed=42,
        worker_compatibility=compat_prosp,
    )

    # 2a. With ONLY historical specimens, prospective_physical fails closed (0 benchmark eps!)
    r_empty = run_continuous_training(
        prod_model_path=tmp_path / "pm" / "paper_bag_tacnet.npz",
        state_dir=tmp_path / "st_prosp_empty",
        inbox_dir=tmp_path / "in_prosp_empty",
        seed_bundles=[hist_zip],
        archive_dir=tmp_path / "pm" / "archive",
        evolution_log_path=tmp_path / "pm" / "evo.json",
        report_md_path=tmp_path / "pm" / "REPORT.md",
        benchmark_role=BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
        prefer_torch=False,
        worker_compatibility=compat_prosp,
    )
    assert r_empty["promoted"] is False
    assert r_empty["decision_code"] == "HELD_INSUFFICIENT_DATA"
    assert r_empty["test_episodes"] == 0
    assert r_empty["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL

    # 2b. Adding newly collected physical worker specimens builds prospective_physical benchmark
    #     with ZERO historical specimens in benchmark_specimen_ids!
    new_worker_shift = _write_physical_shift(
        tmp_path / "new_worker_shift",
        [
            ("fresh_soft_bun", "prosp_worker_b1", False),
            ("fresh_soft_bun", "prosp_worker_b2", False),
            ("stale_baguette", "prosp_worker_s1", True),
            ("stale_baguette", "prosp_worker_s2", True),
        ],
        touches_per_specimen=3,
        seed_base=800,
    )
    prosp_state = tmp_path / "st_prosp_live"
    r_prosp = run_continuous_training(
        prod_model_path=tmp_path / "pm2" / "paper_bag_tacnet.npz",
        state_dir=prosp_state,
        inbox_dir=tmp_path / "in_prosp_live",
        seed_bundles=[hist_zip],
        extra_datasets=[new_worker_shift],
        archive_dir=tmp_path / "pm2" / "archive",
        evolution_log_path=tmp_path / "pm2" / "evo.json",
        report_md_path=tmp_path / "pm2" / "REPORT.md",
        benchmark_role=BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_prosp,
    )
    assert r_prosp["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
    assert r_prosp["test_episodes"] >= 4
    prot_prosp = json.loads((prosp_state / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    assert prot_prosp["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
    hist_all = {"h_b1", "h_b2", "h_b3", "h_s1", "h_s2", "h_s3"}
    assert set(prot_prosp["benchmark_specimen_ids"]).isdisjoint(hist_all)
    assert all(s.startswith("prosp_worker_") for s in prot_prosp["benchmark_specimen_ids"])

    # 2c. Refuses silent role switch on an existing locked protected benchmark
    pb_locked = ProtectedBenchmarkSplit(prosp_state / "protected_benchmark_split.json")
    with pytest.raises(ValueError, match="role mismatch"):
        pb_locked.save_or_verify(
            benchmark_specimen_ids=prot_prosp["benchmark_specimen_ids"],
            benchmark_role=BENCHMARK_ROLE_HISTORICAL_REFERENCE,
        )


# ===========================================================================
# REPAIR CYCLE 1 — Independent Review Blocking Findings Regression Tests
# ===========================================================================


def test_rc1_finding1_persisted_online_state_validates_sample_meta_and_fails_closed_on_load_state(
    tmp_path: Path,
):
    """RC1 Finding #1: check_state_compatibility() inspects sample_meta & load_state() fails closed."""
    backbone = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    adapter = OnlineRecursiveAdapter(backbone)
    state_sha_before = adapter.state_sha256()

    base_state = tmp_path / "base_state.npz"
    adapter.save_state(base_state)
    with np.load(base_state, allow_pickle=False) as d:
        base_meta = json.loads(str(d["state_json"].item()))

    # (a) Poisoned state: enrolled_classes=[] + sample_meta contains verified_fresh
    poisoned_cond = tmp_path / "poisoned_sample_cond.npz"
    meta_cond = {
        **base_meta,
        "enrolled_classes": [],
        "online_updates": 1,
        "gold_updates": 1,
        "sample_meta": [
            {"label": "verified_fresh", "weight": 1.0, "trust_tier": "GOLD", "was_correction": False}
        ],
    }
    np.savez_compressed(
        poisoned_cond,
        sample_phis=np.ones((1, 60), dtype=np.float32),
        sample_zs=np.ones((1, 32), dtype=np.float32),
        state_json=np.array(json.dumps(meta_cond), dtype=np.str_),
    )

    compat_cond = adapter.check_state_compatibility(poisoned_cond)
    assert compat_cond["compatible"] is False
    assert "verified_fresh" in compat_cond["reason"]

    # Direct load_state() MUST fail closed (returns False, 0 state mutation)
    assert adapter.load_state(poisoned_cond) is False
    assert adapter.online_updates == 0
    assert adapter._samples == []
    assert adapter.enrolled_classes == []
    assert adapter.state_sha256() == state_sha_before
    assert "verified_fresh" in (adapter.last_rejection_reason or "")

    # (b) Poisoned state: enrolled_classes=[] + sample_meta contains out-of-vocabulary non-condition label
    poisoned_oob = tmp_path / "poisoned_sample_oob.npz"
    meta_oob = {
        **base_meta,
        "enrolled_classes": [],
        "online_updates": 1,
        "gold_updates": 1,
        "sample_meta": [
            {"label": "unregistered_sku_xyz", "weight": 1.0, "trust_tier": "GOLD", "was_correction": False}
        ],
    }
    np.savez_compressed(
        poisoned_oob,
        sample_phis=np.ones((1, 60), dtype=np.float32),
        sample_zs=np.ones((1, 32), dtype=np.float32),
        state_json=np.array(json.dumps(meta_oob), dtype=np.str_),
    )

    compat_oob = adapter.check_state_compatibility(poisoned_oob)
    assert compat_oob["compatible"] is False
    assert "unregistered_sku_xyz" in compat_oob["reason"]
    assert adapter.load_state(poisoned_oob) is False
    assert adapter.state_sha256() == state_sha_before


def test_rc1_finding2_run2_preserves_historical_seed_membership_and_prospective_physical(
    tmp_path: Path,
):
    """RC1 Finding #2: Run 2+ preserves immutable historical seed split in BOTH historical_reference and prospective_physical."""
    # --- Part A: historical_reference (held Run 1 + new shift Run 2) ---
    seed_raw = _write_physical_shift(
        tmp_path / "rc1_seed_raw",
        [
            ("fresh_soft_bun", "rc1_hb1", False),
            ("fresh_soft_bun", "rc1_hb2", False),
            ("fresh_soft_bun", "rc1_hb3", False),
            ("fresh_soft_bun", "rc1_hb4", False),
            ("stale_baguette", "rc1_hs1", True),
            ("stale_baguette", "rc1_hs2", True),
            ("stale_baguette", "rc1_hs3", True),
            ("stale_baguette", "rc1_hs4", True),
        ],
        touches_per_specimen=3,
        seed_base=1100,
    )
    seed_zip = tmp_path / "rc1_seed.zip"
    seed_split_path = tmp_path / "rc1_seed_split.json"
    compat_rc1 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr11",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="test_rc1_finding2_specimens",
        allowed_specimen_ids=frozenset(
            {
                "rc1_hb1", "rc1_hb2", "rc1_hb3", "rc1_hb4",
                "rc1_hs1", "rc1_hs2", "rc1_hs3", "rc1_hs4",
                "rc1_new_b1", "rc1_new_s1",
                "prosp_r1_b1", "prosp_r1_b2", "prosp_r1_s1", "prosp_r1_s2",
                "prosp_r2_b1", "prosp_r2_s1",
            }
        ),
    )
    merge_and_export_colab_bundle(
        [seed_raw],
        seed_zip,
        benchmark_split_path=seed_split_path,
        test_fraction=0.25,
        seed=42,
        worker_compatibility=compat_rc1,
    )
    seed_bs = json.loads(seed_split_path.read_text(encoding="utf-8"))
    hist_train_sids = set(seed_bs["train_sample_ids"])
    hist_test_sids = set(seed_bs["test_sample_ids"])
    assert len(hist_train_sids) == 6 and len(hist_test_sids) == 2

    base_m = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    w = base_m.weight_dict()
    w["head_w"] = w["head_w"][:2].copy()
    w["head_b"] = w["head_b"][:2].copy()
    w["class_centroids"] = w["class_centroids"][:2].copy()
    pretrained = TacNet91Hz(
        weights=w,
        meta={
            **base_m.metadata_dict(),
            "model_generation": 3,
            "class_names": ["fresh_soft_bun", "stale_baguette"],
            "total_episodes": 24,
            "accuracy_history": [{"generation": 3, "train_episodes": 18, "test_episodes": 6}],
        },
    )
    prod_model_p = tmp_path / "hist_models" / "paper_bag_tacnet.npz"
    pretrained.save(prod_model_p)
    hist_state = tmp_path / "hist_state"
    hist_inbox = tmp_path / "hist_inbox"

    # Run 1 (held in collection-only mode; prod_model remains Gen-3 24-ep pretrained)
    r1 = run_continuous_training(
        prod_model_path=prod_model_p,
        state_dir=hist_state,
        inbox_dir=hist_inbox,
        seed_bundles=[seed_zip],
        archive_dir=tmp_path / "hist_models" / "archive",
        evolution_log_path=tmp_path / "hist_models" / "evo.json",
        report_md_path=tmp_path / "hist_models" / "REPORT.md",
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_rc1,
    )
    assert r1["independent_evaluation"] is True
    assert (hist_state / "historical_seed_benchmark_split.json").exists()

    # Run 2: add new physical shift (mutating state_dir/benchmark_split.json to 30 eps)
    shift_new = _write_physical_shift(
        tmp_path / "rc1_shift_new",
        [
            ("fresh_soft_bun", "rc1_new_b1", False),
            ("stale_baguette", "rc1_new_s1", True),
        ],
        touches_per_specimen=3,
        seed_base=1400,
    )
    pack_shift_archive(shift_new, hist_inbox / "shifts" / "new_shift.zip", worker_id="w1", shift_id="new_shift")

    r2 = run_continuous_training(
        prod_model_path=prod_model_p,
        state_dir=hist_state,
        inbox_dir=hist_inbox,
        seed_bundles=[seed_zip],
        archive_dir=tmp_path / "hist_models" / "archive",
        evolution_log_path=tmp_path / "hist_models" / "evo.json",
        report_md_path=tmp_path / "hist_models" / "REPORT.md",
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_rc1,
    )
    assert r2["independent_evaluation"] is True
    assert r2["evaluation_independence_status"] == "verified_historical_reference_excluding_pretrained_train"
    assert r2["leakage_audit"]["pretrained_contamination_check"]["known_train_specimens_checked"] == 6
    assert r2["leakage_audit"]["pretrained_contamination_check"]["contaminated_episodes"] == 0
    prot_r2 = json.loads((hist_state / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    assert set(prot_r2["benchmark_specimen_ids"]) == hist_test_sids

    # --- Part B: prospective_physical (Run 1 + Run 2 without classifying Run 1 prospective specimens as historical) ---
    prosp_state = tmp_path / "prosp_rc1_state"
    worker_shift_1 = _write_physical_shift(
        tmp_path / "prosp_w1",
        [
            ("fresh_soft_bun", "prosp_r1_b1", False),
            ("fresh_soft_bun", "prosp_r1_b2", False),
            ("stale_baguette", "prosp_r1_s1", True),
            ("stale_baguette", "prosp_r1_s2", True),
        ],
        touches_per_specimen=3,
        seed_base=1700,
    )
    rp1 = run_continuous_training(
        prod_model_path=tmp_path / "prosp_models" / "paper_bag_tacnet.npz",
        state_dir=prosp_state,
        inbox_dir=tmp_path / "prosp_inbox",
        seed_bundles=[seed_zip],
        extra_datasets=[worker_shift_1],
        archive_dir=tmp_path / "prosp_models" / "archive",
        evolution_log_path=tmp_path / "prosp_models" / "evo.json",
        report_md_path=tmp_path / "prosp_models" / "REPORT.md",
        benchmark_role=BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_rc1,
    )
    assert rp1["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
    prot_p1 = json.loads((prosp_state / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    locked_p1_sids = set(prot_p1["benchmark_specimen_ids"])
    assert locked_p1_sids and all(s.startswith("prosp_r1_") for s in locked_p1_sids)

    # Run 2: add worker_shift_2 -> state_dir/benchmark_split.json now contains prosp_r1_*,
    # yet immutable historical_seed_benchmark_split.json ensures Run 2 succeeds with 0 contamination error!
    worker_shift_2 = _write_physical_shift(
        tmp_path / "prosp_w2",
        [
            ("fresh_soft_bun", "prosp_r2_b1", False),
            ("stale_baguette", "prosp_r2_s1", True),
        ],
        touches_per_specimen=3,
        seed_base=2000,
    )
    rp2 = run_continuous_training(
        prod_model_path=tmp_path / "prosp_models" / "paper_bag_tacnet.npz",
        state_dir=prosp_state,
        inbox_dir=tmp_path / "prosp_inbox",
        seed_bundles=[seed_zip],
        extra_datasets=[worker_shift_1, worker_shift_2],
        archive_dir=tmp_path / "prosp_models" / "archive",
        evolution_log_path=tmp_path / "prosp_models" / "evo.json",
        report_md_path=tmp_path / "prosp_models" / "REPORT.md",
        benchmark_role=BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
        min_eval_episodes=4,
        min_eval_specimens=2,
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_rc1,
    )
    assert rp2["benchmark_role"] == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
    assert rp2["leakage_audit"]["pretrained_contamination_check"]["contaminated_episodes"] == 0
    prot_p2 = json.loads((prosp_state / "protected_benchmark_split.json").read_text(encoding="utf-8"))
    assert set(prot_p2["benchmark_specimen_ids"]) == locked_p1_sids
    assert locked_p1_sids.isdisjoint(hist_train_sids | hist_test_sids)


def test_rc1_finding3_evaluate_promotion_gate_blocks_unverified_evaluation_when_prod_metrics_is_none():
    """RC1 Finding #3: independent_evaluation=False fails closed even when prod_metrics is None."""
    perfect = {
        "n": 20,
        "unique_specimens": 6,
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "false_acceptance_rate": 0.0,
        "calibration": {"ece": 0.01},
        "per_class": {
            "fresh_soft_bun": {"recall": 1.0, "f1": 1.0, "support": 10},
            "stale_baguette": {"recall": 1.0, "f1": 1.0, "support": 10},
        },
    }
    dec = evaluate_promotion_gate(
        perfect,
        None,
        independent_evaluation=False,
        evaluation_independence_reason="unknown training membership",
    )
    assert dec.promoted is False
    assert dec.decision_code == "HELD_UNVERIFIED_EVALUATION"
    assert "unknown training membership" in "; ".join(dec.reasons)


def test_rc1_finding4_registry_never_marks_experimental_or_forced_nonprod_as_active_or_latest(
    tmp_path: Path,
):
    """RC1 Finding #4: Experimental / FORCED_NONPROD entries never become active or latest_promoted."""
    model = TacNet91Hz.load(REAL_GEN3_MODEL_NPZ)
    model_p = tmp_path / "gen_model.npz"
    model.save(model_p)
    metrics = {"n": 20, "accuracy": 0.95, "macro_f1": 0.94}

    # 1. Empty registry: registering experimental / FORCED_NONPROD leaves active=None & latest_promoted=None
    empty_reg = CentralModelRegistry(tmp_path / "empty_registry.json")
    empty_reg.register_generation(
        generation=1,
        model_path=model_p,
        model=model,
        parent_model="none",
        training_dataset_version="ds_exp",
        training_code_commit="abc123",
        training_configuration={"candidate_is_experimental": True},
        unique_episode_count=20,
        unique_physical_specimen_count=6,
        class_distribution={"fresh_soft_bun": 10, "stale_baguette": 10},
        evaluation_metrics=metrics,
        promotion_decision={"promoted": True, "decision_code": "FORCED_NONPROD", "reasons": ["nonprod"]},
        experimental=True,
    )
    loaded_empty = empty_reg.load()
    assert loaded_empty["active_generation"] is None
    assert loaded_empty["active_model_id"] is None
    assert empty_reg.latest_promoted() is None

    # 2. Registry with real production-promoted Gen-1: subsequent experimental & FORCED_NONPROD
    #    registrations NEVER overwrite active_generation / active_model_id / latest_promoted()
    reg = CentralModelRegistry(tmp_path / "prod_registry.json")
    reg.register_generation(
        generation=1,
        model_path=model_p,
        model=model,
        parent_model="none",
        training_dataset_version="ds_prod_1",
        training_code_commit="abc123",
        training_configuration={"candidate_is_experimental": False},
        unique_episode_count=20,
        unique_physical_specimen_count=6,
        class_distribution={"fresh_soft_bun": 10, "stale_baguette": 10},
        evaluation_metrics=metrics,
        promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["ok"]},
        experimental=False,
    )
    assert reg.load()["active_generation"] == 1
    assert reg.load()["active_model_id"] == "tacnet91_gen_001"
    assert reg.latest_promoted()["generation"] == 1

    # Gen-2: experimental=True
    reg.register_generation(
        generation=2,
        model_path=model_p,
        model=model,
        parent_model="tacnet91_gen_001",
        training_dataset_version="ds_exp_2",
        training_code_commit="abc124",
        training_configuration={},
        unique_episode_count=22,
        unique_physical_specimen_count=7,
        class_distribution={"fresh_soft_bun": 11, "stale_baguette": 11},
        evaluation_metrics=metrics,
        promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["exp"]},
        experimental=True,
    )
    # Gen-3: training_configuration.candidate_is_experimental=True
    reg.register_generation(
        generation=3,
        model_path=model_p,
        model=model,
        parent_model="tacnet91_gen_001",
        training_dataset_version="ds_exp_3",
        training_code_commit="abc125",
        training_configuration={"candidate_is_experimental": True},
        unique_episode_count=24,
        unique_physical_specimen_count=8,
        class_distribution={"fresh_soft_bun": 12, "stale_baguette": 12},
        evaluation_metrics=metrics,
        promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["exp_cfg"]},
        experimental=False,
    )
    # Gen-4: FORCED_NONPROD
    reg.register_generation(
        generation=4,
        model_path=model_p,
        model=model,
        parent_model="tacnet91_gen_001",
        training_dataset_version="ds_forced_4",
        training_code_commit="abc126",
        training_configuration={},
        unique_episode_count=26,
        unique_physical_specimen_count=9,
        class_distribution={"fresh_soft_bun": 13, "stale_baguette": 13},
        evaluation_metrics=metrics,
        promotion_decision={"promoted": True, "decision_code": "FORCED_NONPROD", "reasons": ["manual"]},
        experimental=False,
    )

    loaded_after = reg.load()
    assert len(loaded_after["generations"]) == 4
    assert loaded_after["active_generation"] == 1
    assert loaded_after["active_model_id"] == "tacnet91_gen_001"
    assert reg.latest_promoted()["generation"] == 1
    assert reg.latest_promoted()["model_id"] == "tacnet91_gen_001"
