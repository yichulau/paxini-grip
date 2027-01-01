"""Comprehensive Offline Regression & Acceptance Tests for Workstreams D, E, & F.

Verification Levels:
  - UNIT TESTED: Deterministic synthetic 91 Hz tactile fixtures & local staging backend
    covering Sections 11, 12, 14, 15, 17, 18 and Acceptance Tests C, D, and E.
  - REAL CHECKPOINT VERIFIED: Uses the repository's real Gen-3 trained weights
    (`models/paper_bag_tacnet.npz`, `models/soft_bread_tacnet.npz`) for self-test,
    compatibility, and worker distribution verification (no raw recorded GEN4 .npz
    episode files are committed inside the git repository).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    AsyncOnlineLearningWorker,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)
from paxini_grip.worker_compatibility import (
    WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
    WorkerCompatibilityConfirmation,
)
from paxini_grip.dataset_recorder import (
    VisuoTactileDatasetRecorder,
    load_dataset_manifest,
    load_episode_bundle,
)
from paxini_grip.episode_qc import (
    ALL_QC_REASON_CODES,
    QC_REASON_ABNORMAL_SAMPLING_GAPS,
    QC_REASON_ACCIDENTAL_TOUCHES,
    QC_REASON_DUPLICATE_RECORDINGS,
    QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS,
    QC_REASON_EXCESSIVE_SENSOR_SATURATION,
    QC_REASON_FAILED_SENSOR_COMMUNICATION,
    QC_REASON_INCOMPLETE_RELEASE,
    QC_REASON_INSUFFICIENT_CONTACT,
    QC_REASON_INVALID_CALIBRATION,
    QC_REASON_MISSING_SENSOR_FRAMES,
    QC_REASON_UNUSABLE_CONTACT_DURATION,
    QC_STATUS_GOLD,
    QC_STATUS_REJECTED,
    QC_STATUS_REVIEW,
    QC_STATUS_SILVER,
    QC_STATUS_UNLABELLED,
    REQUIRED_EPISODE_FIELDS,
    SIX_PHASES,
    SixPhaseEpisodeCapture,
    evaluate_episode_qc,
    normalize_legacy_episode_meta,
    pseudonymize_identifier,
    segment_six_phases,
    validate_episode_record,
)
from paxini_grip.hf_sync import (
    CredentialPermissionError,
    CredentialRole,
    IncrementalSyncManager,
    IntegrityCheckError,
    LocalStagingHFBackend,
    RepoPrivacyError,
    authorize_role_action,
    bootstrap_private_repos,
    check_storage_capacity,
    load_hf_token,
    publish_promoted_model,
    pull_all_shifts,
    push_shift_dataset,
    verify_repo_private,
)
from paxini_grip.model_registry import (
    REQUIRED_PROVENANCE_FIELDS,
    CentralModelRegistry,
    ModelCompatibilityError,
    ProvenanceValidationError,
    WorkerModelUpdater,
    run_candidate_self_test,
    validate_registry_entry,
)
from paxini_grip.validation import (
    GROUP_SPLIT_DIMENSIONS,
    ForcePromoteForbiddenError,
    GroupLeakageError,
    NoRegressionGateConfig,
    ProtectedBenchmarkSplit,
    assert_zero_group_leakage,
    build_strict_group_splits,
    compute_comprehensive_metrics,
    evaluate_promotion_gate,
)
from scripts.continuous_train import TrainingRunLock, run_continuous_training

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERS_4 = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip")


# ---------------------------------------------------------------------------
# Deterministic 91 Hz 6-Phase Synthetic Tactile Episode Fixture Builders
# ---------------------------------------------------------------------------


def _make_six_phase_episode(
    *,
    n_fingers: int = 4,
    stiff: bool = False,
    seed: int = 0,
    fps: float = 91.0,
    pre_frames: int = 18,
    rise_frames: int = 28,
    hold_frames: int = 18,
    release_frames: int = 26,
    post_frames: int = 18,
    peak_fz: float | None = None,
):
    """Build a realistic 91 Hz 6-phase episode (340 3-axis taxels for 4 fingers)."""
    rng = np.random.default_rng(seed)
    t_len = pre_frames + rise_frames + hold_frames + release_frames + post_frames
    ts = np.arange(t_len, dtype=np.float64) / fps

    p_fz = (4.2 if stiff else 2.2) if peak_fz is None else float(peak_fz)
    p_area = 28.0 if stiff else 88.0
    p_kpa = 290.0 if stiff else 105.0

    env = np.zeros((t_len,), dtype=np.float64)
    i0 = pre_frames
    i1 = i0 + rise_frames
    i2 = i1 + hold_frames
    i3 = i2 + release_frames
    env[i0:i1] = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, rise_frames))
    env[i1:i2] = 1.0 - 0.04 * np.linspace(0.0, 1.0, hold_frames)
    env[i2:i3] = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, release_frames)) * env[i2 - 1]
    env[i3:] = 0.0

    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)

    for fi in range(n_fingers):
        f_scale = 1.0 + 0.04 * rng.standard_normal()
        fz = np.clip(p_fz * f_scale * env, 0.0, None)
        wr[:, fi, 2] = fz.astype(np.float32)
        wr[:, fi, 0] = ((0.32 if stiff else 0.72) * fz).astype(np.float32)
        met[:, fi, 0] = (p_area * env).astype(np.float32)
        met[:, fi, 1] = (p_kpa * env).astype(np.float32)
        met[:, fi, 2] = np.abs(wr[:, fi, 0])
        n_act = 12 if stiff else 34
        tax[:, fi, :n_act, 2] = np.rint(np.clip((10.0 if stiff else 5.0) * env, 0, 120))[:, None].astype(np.int16)
    return ts, tax, wr, met


def _write_verified_shift(
    root: Path,
    specimens: list[tuple[str, str, bool, str, str, str, str]],
    *,
    seed_base: int = 100,
    touches_per_specimen: int = 4,
) -> Path:
    """Write a 22-field QC-verified shift dataset.

    specimens tuples: (label, specimen_id, stiff, batch_id, operator_id, device_id, site_id)
    """
    rec = VisuoTactileDatasetRecorder(
        root,
        task="factory_qa_shift",
        finger_names=FINGERS_4,
        n_taxels=85,
    )
    for si, (label, sid, stiff, batch_id, op_id, dev_id, site_id) in enumerate(specimens):
        for k in range(touches_per_specimen):
            ts, tax, wr, met = _make_six_phase_episode(
                n_fingers=4, stiff=stiff, seed=seed_base + si * 25 + k
            )
            rec.save_episode(
                timestamps_s=ts,
                taxels_seq=tax,
                wrench_seq=wr,
                metrics_seq=met,
                run_qc=True,
                metadata={
                    "object_label": label,
                    "ground_truth_label": label,
                    "ground_truth_source": "human_confirmed",
                    "sample_id": sid,
                    "physical_specimen_id": sid,
                    "batch_id": batch_id,
                    "operator_id": op_id,
                    "device_id": dev_id,
                    "site_id": site_id,
                    "product_id": label,
                    "trust_tier": "GOLD",
                    "qa_code": "PASS" if not stiff else "REJECT",
                },
            )
    return root


# ===========================================================================
# 1. Sections 11 & 12: 22-Field Schema, 6-Phase Capture & Automated QC (UNIT TESTED)
# ===========================================================================


class TestEpisodeCollectionAndAutomatedQC:
    def test_22_required_fields_backwards_compat_and_camera_off_by_default(self, tmp_path: Path):
        rec = VisuoTactileDatasetRecorder(
            tmp_path / "ds",
            finger_names=FINGERS_4,
            n_taxels=85,
            device_id="macbook_glove_07",
            session_id="sess_001",
            calibration_version="cal_2026_12",
            software_version="0.1.0",
            model_version="tacnet91_gen_003",
            pseudonymize_ids=True,
        )
        ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, stiff=False, seed=1)
        meta = rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            run_qc=True,
            metadata={
                "ground_truth_label": "fresh_soft_bun",
                "ground_truth_source": "human_confirmed",
                "operator_id": "alice_worker",
                "product_id": "milk_bun_sku01",
                "batch_id": "batch_20261225_am",
                "physical_specimen_id": "bun_spec_001",
                "prediction": {"predicted_class": "fresh_soft_bun", "qa_status": "PASS"},
                "confidence": 0.91,
            },
        )
        # Verify all 22 required fields present and valid
        assert len(REQUIRED_EPISODE_FIELDS) == 22
        assert validate_episode_record(meta) == []
        for f in REQUIRED_EPISODE_FIELDS:
            assert f in meta, f"Missing required field {f}"

        # Pseudonymous IDs & camera disabled by default
        assert meta["device_id"].startswith("dev_") and "macbook_glove_07" not in meta["device_id"]
        assert meta["operator_id"].startswith("op_") and "alice_worker" not in meta["operator_id"]
        assert meta["camera_enabled"] is False
        assert meta["keyframes"] == {}
        assert meta["data_quality_status"]["status"] == QC_STATUS_GOLD

        # Native 91 Hz 340-taxel (4 x 85 x 3) stream & 6-phase labels preserved in .npz
        bundle = load_episode_bundle(tmp_path / "ds", load_dataset_manifest(tmp_path / "ds")["episodes"][0])
        assert bundle["arrays"]["tactile_taxels"].shape == (len(ts), 4, 85, 3)
        assert bundle["arrays"]["phase_labels"].shape == (len(ts),)
        assert set(meta["raw_tactile_measurements"]["six_phase_segmentation"]["phases"]) == set(SIX_PHASES)

        # Backwards-compatible legacy normalization fills all 22 required fields
        legacy = {
            "episode_id": "ep_legacy_01",
            "recorded_at_utc": "2026-12-18T10:00:00+00:00",
            "object_label": "pretzel",
            "sample_id": "pretzel_A",
            "trust_tier": "GOLD",
            "finger_names": ["Ring-Tip", "Little-Tip"],
            "n_frames": 90,
            "duration_s": 1.0,
            "npz_file": "episodes/ep_legacy_01.npz",
        }
        norm = normalize_legacy_episode_meta(legacy)
        assert validate_episode_record(norm) == []
        assert norm["physical_specimen_id"] == "pretzel_A"
        assert norm["ground_truth_label"] == "pretzel"

    def test_six_phase_state_machine_capture_reuses_contact_hysteresis(self):
        cap = SixPhaseEpisodeCapture(
            FINGERS_4,
            threshold_n=0.35,
            threshold_lsb=3,
            pre_contact_frames=12,
            post_recovery_s=0.15,
            release_hysteresis_s=0.10,
        )
        ts, tax, wr, met = _make_six_phase_episode(
            n_fingers=4, stiff=False, seed=42, pre_frames=15, rise_frames=24, hold_frames=16, release_frames=22, post_frames=28
        )
        completed = None
        for ti in range(len(ts)):
            f_forces = {name: tuple(float(v) for v in wr[ti, fi]) for fi, name in enumerate(FINGERS_4)}
            f_pts = {name: [tuple(int(v) for v in p) for p in tax[ti, fi]] for fi, name in enumerate(FINGERS_4)}
            f_met = {name: tuple(float(v) for v in met[ti, fi]) for fi, name in enumerate(FINGERS_4)}
            res = cap.step(float(ts[ti]), f_forces, f_pts, f_met)
            if res is not None:
                completed = res
                break

        assert completed is not None
        counts = completed.segmentation.to_metadata()["phase_frame_counts"]
        for phase in SIX_PHASES:
            assert counts[phase] > 0, f"Phase {phase!r} had 0 frames: {counts}"
        assert len(completed.taxels_seq) == len(completed.timestamps_s)
        assert len(completed.taxels_seq[0]) == 4 and len(completed.taxels_seq[0][0]) == 85

    def test_automated_qc_all_5_statuses_and_all_11_reason_codes(self, tmp_path: Path):
        ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, stiff=False, seed=9)

        # 5 statuses: GOLD, SILVER, UNLABELLED, REJECTED, REVIEW
        q_gold = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="human_confirmed",
        )
        assert q_gold.status == QC_STATUS_GOLD and q_gold.training_eligible is True and q_gold.reason_codes == ()

        q_silver = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="cross_modal_vlm_agreed",
        )
        assert q_silver.status == QC_STATUS_SILVER and q_silver.training_eligible is True

        q_unlab = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            ground_truth_label=None, ground_truth_source="unlabelled",
        )
        assert q_unlab.status == QC_STATUS_UNLABELLED and q_unlab.training_eligible is False

        # Test all 11 explicit reason codes individually
        triggered: set[str] = set()

        # 1. insufficient_contact
        wr_low = wr * 0.05
        tax_low = (tax * 0).astype(np.int16)
        r = evaluate_episode_qc(timestamps_s=ts, taxels_seq=tax_low, wrench_seq=wr_low, metrics_seq=met)
        assert QC_REASON_INSUFFICIENT_CONTACT in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_INSUFFICIENT_CONTACT)

        # 2. incomplete_release (-> REVIEW)
        wr_no_rel = wr.copy()
        wr_no_rel[-25:, :, 2] = 2.0
        r = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr_no_rel, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="human_confirmed",
        )
        assert QC_REASON_INCOMPLETE_RELEASE in r.reason_codes and r.status == QC_STATUS_REVIEW
        triggered.add(QC_REASON_INCOMPLETE_RELEASE)

        # 3. excessive_sensor_saturation
        wr_sat = wr.copy()
        wr_sat[20:40, 0, 2] = 25.5
        r = evaluate_episode_qc(timestamps_s=ts, taxels_seq=tax, wrench_seq=wr_sat, metrics_seq=met)
        assert QC_REASON_EXCESSIVE_SENSOR_SATURATION in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_EXCESSIVE_SENSOR_SATURATION)

        # 4. missing_sensor_frames
        wr_miss = wr.copy()
        wr_miss[25:45, :, :] = np.nan
        r = evaluate_episode_qc(timestamps_s=ts, taxels_seq=tax, wrench_seq=wr_miss, metrics_seq=met)
        assert QC_REASON_MISSING_SENSOR_FRAMES in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_MISSING_SENSOR_FRAMES)

        # 5. abnormal_sampling_gaps (-> REVIEW)
        ts_gap = ts.copy()
        ts_gap[35:] += 0.25
        r = evaluate_episode_qc(
            timestamps_s=ts_gap, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="human_confirmed",
        )
        assert QC_REASON_ABNORMAL_SAMPLING_GAPS in r.reason_codes and r.status == QC_STATUS_REVIEW
        triggered.add(QC_REASON_ABNORMAL_SAMPLING_GAPS)

        # 6. invalid_calibration
        r = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met, calibration_valid=False
        )
        assert QC_REASON_INVALID_CALIBRATION in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_INVALID_CALIBRATION)

        # 7. excessive_movement_artefacts (-> REVIEW)
        wr_jerk = wr.copy()
        wr_jerk[35, :, 2] = 5.5
        wr_jerk[36, :, 2] = 0.6
        wr_jerk[37, :, 2] = 5.4
        r = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr_jerk, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="human_confirmed",
        )
        assert QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS in r.reason_codes and r.status == QC_STATUS_REVIEW
        triggered.add(QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS)

        # 7b. Windows USB burst timestamps (1 ms apart) with normal 0.3 N step MUST NOT false-trigger movement artefacts
        ts_burst = ts.copy()
        wr_burst = wr.copy()
        ts_burst[36] = ts_burst[35] + 0.001
        wr_burst[36, :, 2] = wr_burst[35, :, 2] + 0.3
        r_burst = evaluate_episode_qc(
            timestamps_s=ts_burst, taxels_seq=tax, wrench_seq=wr_burst, metrics_seq=met,
            ground_truth_label="fresh_soft_bun", ground_truth_source="human_confirmed",
        )
        assert QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS not in r_burst.reason_codes
        assert r_burst.status == QC_STATUS_GOLD and r_burst.training_eligible is True

        # 8. duplicate_recordings
        r = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            episode_id="ep_dup_1", seen_episode_ids={"ep_dup_1"},
        )
        assert QC_REASON_DUPLICATE_RECORDINGS in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_DUPLICATE_RECORDINGS)

        # 9 & 10. accidental_touches + unusable_contact_duration
        ts_short, tax_short, wr_short, met_short = _make_six_phase_episode(
            n_fingers=4, pre_frames=10, rise_frames=4, hold_frames=2, release_frames=4, post_frames=10, peak_fz=0.35
        )
        r = evaluate_episode_qc(timestamps_s=ts_short, taxels_seq=tax_short, wrench_seq=wr_short, metrics_seq=met_short)
        assert QC_REASON_ACCIDENTAL_TOUCHES in r.reason_codes
        assert QC_REASON_UNUSABLE_CONTACT_DURATION in r.reason_codes
        assert r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_ACCIDENTAL_TOUCHES)
        triggered.add(QC_REASON_UNUSABLE_CONTACT_DURATION)

        # 11. failed_sensor_communication
        r = evaluate_episode_qc(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            sensor_comm_ok=False, sensor_faults=("Index-Tip:0x17",),
        )
        assert QC_REASON_FAILED_SENSOR_COMMUNICATION in r.reason_codes and r.status == QC_STATUS_REJECTED
        triggered.add(QC_REASON_FAILED_SENSOR_COMMUNICATION)

        assert triggered == set(ALL_QC_REASON_CODES)

    def test_never_silently_discards_invalid_or_review_and_blocks_prediction_as_gt(self, tmp_path: Path):
        rec = VisuoTactileDatasetRecorder(tmp_path / "quarantine_ds", finger_names=FINGERS_4)
        ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, seed=12)

        # Model prediction as ground truth MUST raise ValueError
        with pytest.raises(ValueError, match="model predictions must NEVER"):
            rec.save_episode(
                timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
                run_qc=True,
                metadata={
                    "ground_truth_label": "fresh_soft_bun",
                    "ground_truth_source": "model_prediction",
                },
            )

        # Saturated episode is quarantined under quarantine/rejected/ (NOT silently deleted!)
        wr_sat = wr.copy()
        wr_sat[20:45, 0, 2] = 25.5
        m_rej = rec.save_episode(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr_sat, metrics_seq=met,
            run_qc=True,
            metadata={"ground_truth_label": "fresh_soft_bun", "ground_truth_source": "human_confirmed"},
        )
        assert m_rej["data_quality_status"]["status"] == QC_STATUS_REJECTED
        assert str(m_rej["npz_file"]).startswith("quarantine/rejected/")
        assert (tmp_path / "quarantine_ds" / m_rej["npz_file"]).exists()

        # Unlabelled episode is stored under unlabelled/ (NOT dropped, NOT GOLD!)
        m_unlab = rec.save_episode(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            run_qc=True,
            metadata={"prediction": {"predicted_class": "fresh_soft_bun"}, "confidence": 0.94},
        )
        assert m_unlab["data_quality_status"]["status"] == QC_STATUS_UNLABELLED
        assert m_unlab["ground_truth_label"] is None
        assert str(m_unlab["npz_file"]).startswith("unlabelled/")
        assert (tmp_path / "quarantine_ds" / m_unlab["npz_file"]).exists()

        # Verify rejected & unlabelled recordings are excluded from training bundle merge
        m_good = rec.save_episode(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
            run_qc=True,
            metadata={
                "ground_truth_label": "fresh_soft_bun",
                "ground_truth_source": "human_confirmed",
                "sample_id": "bun_good_1",
            },
        )
        # Note: same raw array as m_unlab -> triggers duplicate_recordings if identical! Use fresh seed:
        ts2, tax2, wr2, met2 = _make_six_phase_episode(n_fingers=4, seed=99)
        m_good2 = rec.save_episode(
            timestamps_s=ts2, taxels_seq=tax2, wrench_seq=wr2, metrics_seq=met2,
            run_qc=True,
            metadata={
                "ground_truth_label": "fresh_soft_bun",
                "ground_truth_source": "human_confirmed",
                "sample_id": "bun_good_2",
            },
        )
        assert m_good["data_quality_status"]["status"] == QC_STATUS_REJECTED  # caught dup!
        assert m_good2["data_quality_status"]["status"] == QC_STATUS_GOLD
        compat_good = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="qa_test_workstreams",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_never_silently_discards",
            allowed_specimen_ids=frozenset({"bun_good_2"}),
        )
        summary = merge_and_export_colab_bundle(
            [tmp_path / "quarantine_ds"],
            tmp_path / "merged.zip",
            worker_compatibility=compat_good,
        )
        assert summary["total_episodes"] == 1
        assert summary["skipped_unverified"] == 3


# ===========================================================================
# 2. Section 14: Tier-1 Async Non-Blocking Learning, Pre-Update Log & Shadow Eval
# ===========================================================================


class TestTier1LocalOnlineLearning:
    def test_async_non_blocking_pre_update_log_atomic_persist_undo_and_shadow_isolation(self, tmp_path: Path):
        backbone = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        adapter = OnlineRecursiveAdapter(backbone, shadow_mode=True)
        state_p = tmp_path / "online_state.npz"
        worker = AsyncOnlineLearningWorker(adapter, state_path=state_p)

        ts1, tax1, wr1, met1 = _make_six_phase_episode(n_fingers=4, stiff=False, seed=21)
        ep1 = extract_episode_tensors(ts1, tax1, wr1, met1, finger_names=FINGERS_4)
        frozen_before = adapter.predict_frozen(ep1)

        # Non-blocking submit returns quickly and records pre-update prediction
        t0 = time.perf_counter()
        pre_pred = worker.submit_update(
            ep1, "stale_baguette", trust_tier="GOLD", was_correction=True, episode_id="ep_async_01"
        )
        submit_ms = (time.perf_counter() - t0) * 1000.0
        assert submit_ms < 50.0  # non-blocking enqueue
        assert pre_pred.predicted_class == frozen_before.predicted_class

        assert worker.flush(timeout=5.0) is True
        assert worker.errors == []
        assert adapter.online_updates == 1
        assert state_p.exists()
        assert len(adapter.pre_update_predictions) == 1
        assert adapter.pre_update_predictions[0]["episode_id"] == "ep_async_01"
        assert adapter.pre_update_predictions[0]["pre_update_class"] == pre_pred.predicted_class
        assert adapter.pre_update_predictions[0]["true_label"] == "stale_baguette"

        # Shadow mode isolation: operational QA prediction remains STRICTLY frozen despite online update!
        op_pred, shadow_pred = adapter.predict_with_shadow(ep1, episode_id="ep_eval_01")
        assert op_pred.predicted_class == frozen_before.predicted_class
        assert op_pred.probabilities == frozen_before.probabilities
        assert shadow_pred.source in ("tacnet91+online", "online_enrolled")
        assert len(adapter.shadow_eval_log) == 1

        # Durable atomic persistence roundtrip
        reloaded = OnlineRecursiveAdapter(backbone, shadow_mode=True)
        assert reloaded.check_state_compatibility(state_p)["compatible"] is True
        assert reloaded.load_state(state_p) is True
        assert reloaded.online_updates == 1
        assert len(reloaded.pre_update_predictions) == 1

        # Undo via async worker reverts update cleanly
        worker.submit_undo()
        assert worker.flush(timeout=5.0) is True
        assert adapter.online_updates == 0
        assert adapter.pre_update_predictions == []
        worker.close()


# ===========================================================================
# 3. Section 17: Multi-Dimension Group Splits, Protected Benchmark & Hardened Gate
# ===========================================================================


class TestTier2ValidationIntegrityAndGate:
    def test_strict_six_dimension_group_splits_and_leakage_assertion(self, tmp_path: Path):
        items = []
        # 6 completely distinct groups across specimen, batch, date, operator, device, site
        for gi in range(6):
            lbl = "fresh_soft_bun" if gi % 2 == 0 else "stale_baguette"
            for touch in range(3):
                ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, stiff=(gi % 2 == 1), seed=200 + gi * 10 + touch)
                items.append({
                    "episode_id": f"g{gi}_t{touch}",
                    "label": lbl,
                    "physical_specimen_id": f"spec_{gi}",
                    "batch_id": f"batch_{gi}",
                    "collection_date": f"2026-12-{10 + gi:02d}",
                    "operator_id": f"op_{gi}",
                    "device_id": f"dev_{gi}",
                    "site_id": f"site_{gi}",
                    "tensors": extract_episode_tensors(ts, tax, wr, met),
                })

        splits, audit = build_strict_group_splits(
            items,
            val_fraction=0.25,
            test_fraction=0.33,
            seed=42,
            enforce_dimensions=GROUP_SPLIT_DIMENSIONS,
        )
        assert audit["leakage_count"] == 0
        assert len(splits["train"]) > 0 and len(splits["val"]) > 0 and len(splits["benchmark"]) > 0

        # Deliberate leakage of one pinch of the same specimen into train MUST raise GroupLeakageError!
        bad_splits = {
            "train": splits["train"] + [splits["benchmark"][0]],
            "val": splits["val"],
            "benchmark": splits["benchmark"],
        }
        with pytest.raises(GroupLeakageError, match="physical_specimen_id"):
            assert_zero_group_leakage(bad_splits, dimensions=GROUP_SPLIT_DIMENSIONS)

        # Protected benchmark split locks specimens & detects tampering
        pb = ProtectedBenchmarkSplit(tmp_path / "protected_bench.json")
        bench_sids = {it["physical_specimen_id"] for it in splits["benchmark"]}
        meta = pb.save_or_verify(benchmark_specimen_ids=bench_sids)
        assert meta["locked"] is True and meta["version"] == "v1"
        with pytest.raises(ValueError, match="cannot remove locked specimens"):
            pb.save_or_verify(benchmark_specimen_ids=set())

    def test_comprehensive_metrics_suite_and_hardened_no_regression_gate(self):
        model = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        train_items = []
        eval_items = []
        for idx in range(10):
            stiff = idx % 2 == 1
            lbl = "stale_baguette" if stiff else "fresh_soft_bun"
            ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, stiff=stiff, seed=400 + idx)
            row = {
                "episode_id": f"ev_{idx}",
                "label": lbl,
                "physical_specimen_id": f"spec_{idx // 2}",
                "operator_id": "op_unseen" if idx >= 4 else "op_train",
                "device_id": "dev_unseen" if idx >= 4 else "dev_train",
                "tensors": extract_episode_tensors(ts, tax, wr, met),
            }
            if idx < 4:
                train_items.append(row)
            else:
                eval_items.append(row)

        metrics = compute_comprehensive_metrics(model, eval_items, train_items=train_items, unknown_items=eval_items[:2])
        for req_key in (
            "accuracy", "macro_f1", "per_class", "confusion_matrix",
            "false_acceptance_rate", "false_rejection_rate",
            "unknown_object_detection", "calibration",
            "unseen_operator_metrics", "unseen_glove_metrics",
            "inference_latency_ms", "prediction_stability",
        ):
            assert req_key in metrics, f"Missing required metric {req_key}"
        assert "ece" in metrics["calibration"] and "brier_score" in metrics["calibration"]
        assert "p50" in metrics["inference_latency_ms"] and "p95" in metrics["inference_latency_ms"]
        assert metrics["unseen_operator_metrics"]["n"] == 6
        assert metrics["unseen_glove_metrics"]["n"] == 6

        # Default NoRegressionGateConfig enforces 0.0 pp max drop & blocks --force-promote in production
        cfg = NoRegressionGateConfig()
        assert cfg.max_drop_pp == 0.0
        assert cfg.production_mode is True

        base_m = {
            "n": 20, "unique_specimens": 6, "accuracy": 0.90, "macro_f1": 0.88,
            "false_acceptance_rate": 0.05, "calibration": {"ece": 0.06, "brier_score": 0.08},
            "per_class": {
                "fresh_soft_bun": {"precision": 0.90, "recall": 0.90, "f1": 0.90, "support": 10},
                "stale_baguette": {"precision": 0.90, "recall": 0.90, "f1": 0.90, "support": 10},
            },
        }
        # 1. Forbid promoting solely on unchanged aggregate accuracy with zero gain
        d_same = evaluate_promotion_gate(base_m, base_m, config=cfg)
        assert d_same.promoted is False and d_same.decision_code == "HELD_NO_IMPROVEMENT"

        # 2. Forbid material per-class recall drop even if aggregate accuracy is identical!
        per_class_reg = json.loads(json.dumps(base_m))
        per_class_reg["per_class"]["fresh_soft_bun"]["recall"] = 1.00
        per_class_reg["per_class"]["stale_baguette"]["recall"] = 0.80  # -10 pp drop!
        per_class_reg["macro_f1"] = 0.89  # even if macro_f1 ticked up slightly
        d_pc = evaluate_promotion_gate(per_class_reg, base_m, config=cfg)
        assert d_pc.promoted is False and d_pc.decision_code == "HELD_REGRESSION"
        assert any("stale_baguette" in r for r in d_pc.reasons)

        # 3. Reject insufficient specimen evidence
        low_ev = dict(base_m, n=3, unique_specimens=1)
        d_low = evaluate_promotion_gate(low_ev, None, config=cfg)
        assert d_low.promoted is False and d_low.decision_code == "HELD_INSUFFICIENT_DATA"

        # 4. Block --force-promote in production mode; allow only with explicit non-prod manual override
        with pytest.raises(ForcePromoteForbiddenError):
            evaluate_promotion_gate(base_m, base_m, config=cfg, force_promote=True)
        nonprod_cfg = NoRegressionGateConfig(production_mode=False)
        d_force = evaluate_promotion_gate(
            base_m, base_m, config=nonprod_cfg, force_promote=True,
            manual_override_nonprod=True, override_reason="offline staging SKU bootstrap test",
        )
        assert d_force.promoted is True and d_force.decision_code == "FORCED_NONPROD"


# ===========================================================================
# 4. Acceptance Test C (Synchronisation, Privacy Gate & Credential Separation)
# ===========================================================================


class TestAcceptanceC_SynchronisationAndRoles:
    def test_credential_role_separation_enforced(self, monkeypatch: pytest.MonkeyPatch):
        # Worker roles can NEVER publish central models
        for wr in (CredentialRole.WORKER_UPLOAD, CredentialRole.WORKER_MODEL_DOWNLOAD):
            with pytest.raises(CredentialPermissionError):
                authorize_role_action(wr, "publish_central_model")
            with pytest.raises(CredentialPermissionError):
                publish_promoted_model(
                    model_repo="YiChuLau/paxini-factory-model",
                    model_path=REPO_ROOT / "models" / "paper_bag_tacnet.npz",
                    meta_path=REPO_ROOT / "models" / "paper_bag_tacnet_meta.json",
                    generation=4,
                    role=wr,
                )

        # Admin role/tokens strictly rejected in worker contexts
        with pytest.raises(CredentialPermissionError):
            authorize_role_action(CredentialRole.ADMIN, "upload_shift_data", worker_context=True)

        admin_tok = "tok_admin_secret_9876543210"
        monkeypatch.setenv("PAXINI_HF_ADMIN_TOKEN", admin_tok)
        monkeypatch.setenv("PAXINI_HF_WORKER_UPLOAD_TOKEN", admin_tok)
        with pytest.raises(CredentialPermissionError, match="admin/master"):
            load_hf_token(role=CredentialRole.WORKER_UPLOAD, worker_context=True)

    def test_acceptance_c_incremental_sync_privacy_gate_dedup_and_training_eligibility(self, tmp_path: Path):
        staging = LocalStagingHFBackend(tmp_path / "staging_hf")
        ds_repo = "YiChuLau/paxini-factory-shifts"

        # 1. Fail-closed privacy gate: PUBLIC repo MUST refuse upload BEFORE transferring anything!
        staging.create_repo(repo_id=ds_repo, repo_type="dataset", private=False)
        shift_dir = _write_verified_shift(
            tmp_path / "shift_01",
            [
                ("fresh_soft_bun", "bun_c1", False, "b1", "op1", "dev1", "site1"),
                ("stale_baguette", "bag_c1", True, "b1", "op1", "dev1", "site1"),
            ],
            seed_base=10,
        )
        mgr = IncrementalSyncManager(
            tmp_path / "sync_q",
            dataset_repo=ds_repo,
            worker_id="worker_01",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        enq = mgr.enqueue_shift_batch(shift_dir, shift_id="shift_01_batch1", mode="collect")
        assert enq["enqueued"] is True and enq["episode_count"] == 8

        with pytest.raises(RepoPrivacyError, match="private=False"):
            mgr.flush()
        assert staging.upload_calls == 0  # Zero data leaked to public repo!

        # 2. Switch repo to PRIVATE -> incremental sync succeeds with SHA-256 verification
        staging.set_repo_privacy(repo_id=ds_repo, repo_type="dataset", private=True)
        fl = mgr.flush()
        assert len(fl["synced"]) == 1 and fl["pending_count"] == 0
        assert staging.upload_calls == 1

        # 3. Duplicate upload idempotency: re-enqueuing identical shift is deduplicated
        enq_dup = mgr.enqueue_shift_batch(shift_dir, shift_id="shift_01_batch1_retry", mode="collect")
        assert enq_dup["enqueued"] is False and enq_dup["duplicate"] is True

        # 4. Cloud discovery (`pull_all_shifts`) with central_training role verifies SHA-256 & updates eligibility
        pulled = pull_all_shifts(
            dataset_repo=ds_repo,
            inbox_dir=tmp_path / "central_inbox",
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert len(pulled["shift_zips"]) == 1

        # 5. Storage capacity monitoring + never deleting only existing copy
        cap = check_storage_capacity(tmp_path)
        assert cap["total_bytes"] > 0 and "free_bytes" in cap
        # While offline (remote copy unverifiable), safe_prune MUST refuse to delete!
        staging.online = False
        assert mgr.safe_prune_staged_copy(enq["item_id"]) is False
        assert Path(mgr.entries()[0].local_path).exists()
        staging.online = True


# ===========================================================================
# 5. Acceptance Test D (Model Distribution, Safe Boundary, Rollback & State Rebuild)
# ===========================================================================


class TestAcceptanceD_ModelDistributionAndRegistry:
    def test_acceptance_d_publish_verify_selftest_safe_boundary_rollback_and_adaptive_rebuild(self, tmp_path: Path):
        staging = LocalStagingHFBackend(tmp_path / "staging_hf")
        model_repo = "YiChuLau/paxini-factory-model"
        staging.create_repo(repo_id=model_repo, repo_type="model", private=True)

        # Use real repo Gen-3 checkpoint as starting active worker model (REAL CHECKPOINT VERIFIED)
        worker_model = tmp_path / "worker" / "paper_bag_tacnet.npz"
        worker_meta = tmp_path / "worker" / "paper_bag_tacnet_meta.json"
        worker_model.parent.mkdir(parents=True, exist_ok=True)
        real_gen3 = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        real_gen3.save(worker_model, worker_meta)
        assert run_candidate_self_test(worker_model, worker_meta)["passed"] is True

        # Create Tier-1 online state tied to Gen-3 backbone
        online_state_p = tmp_path / "worker" / "online_state.npz"
        adapter_g3 = OnlineRecursiveAdapter(real_gen3)
        ts_h, tax_h, wr_h, met_h = _make_six_phase_episode(n_fingers=4, stiff=False, seed=77)
        ep_hist = extract_episode_tensors(ts_h, tax_h, wr_h, met_h, finger_names=FINGERS_4)
        adapter_g3.update(ep_hist, "fresh_soft_bun", trust_tier="GOLD", was_correction=False)
        adapter_g3.save_state(online_state_p)

        # Build & publish a Gen-4 candidate with all 13 provenance fields into private staging
        cand_dir = tmp_path / "central_cand"
        cand_model = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        cand_model.model_generation = 4
        cand_model.head_b = (cand_model.head_b + 0.01).astype(np.float32)  # distinct weights/fingerprint
        cand_npz = cand_dir / "paper_bag_tacnet.npz"
        cand_meta = cand_dir / "paper_bag_tacnet_meta.json"
        cand_model.save(cand_npz, cand_meta)

        reg_path = cand_dir / "model_registry.json"
        registry = CentralModelRegistry(reg_path)
        entry = registry.register_generation(
            generation=4,
            model_path=cand_npz,
            model=cand_model,
            parent_model="tacnet91_gen_003",
            training_dataset_version="ds_factory_20261225",
            training_code_commit="0f63452",
            training_configuration={"epochs": 90, "max_drop_pp": 0.0},
            unique_episode_count=420,
            unique_physical_specimen_count=48,
            class_distribution={"fresh_soft_bun": 210, "stale_baguette": 210},
            evaluation_metrics={"accuracy": 0.91, "macro_f1": 0.90},
            promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["improved"]},
        )
        assert len(REQUIRED_PROVENANCE_FIELDS) == 13
        assert validate_registry_entry(entry) == []

        pub = publish_promoted_model(
            model_repo=model_repo,
            model_path=cand_npz,
            meta_path=cand_meta,
            generation=4,
            registry_path=reg_path,
            role=CredentialRole.MODEL_PUBLICATION,
            api_client=staging,
        )
        assert pub["published"] is True

        updater = WorkerModelUpdater(
            model_repo=model_repo,
            active_model_path=worker_model,
            backup_dir=tmp_path / "worker" / "backup",
            online_state_path=online_state_p,
            current_software_version="0.1.0",
            role=CredentialRole.WORKER_MODEL_DOWNLOAD,
            api_client=staging,
        )

        # 1. Safe-boundary enforcement: NEVER update mid-pinch!
        mid_pinch = updater.check_and_apply_update(is_pinch_active=True)
        assert mid_pinch["updated"] is False and mid_pinch["deferred"] is True
        assert TacNet91Hz.load(worker_model).model_generation == 3

        # 2. Activation failure triggers automatic rollback to previous known-good Gen-3!
        def _boom(_m):
            raise RuntimeError("Simulated post-activation smoke check failure")

        rb_res = updater.check_and_apply_update(is_pinch_active=False, post_activate_hook=_boom)
        assert rb_res["updated"] is False and rb_res["rolled_back"] is True
        assert TacNet91Hz.load(worker_model).model_generation == 3

        # 3. Clean safe-boundary activation succeeds, preserves backup, and rebuilds incompatible adaptive state!
        auth_history = [
            (ep_hist, "fresh_soft_bun", "GOLD", False),
            (ep_hist, "fake_foam", "UNVERIFIED", False),  # unverified must be ignored during rebuild
        ]
        ok_res = updater.check_and_apply_update(is_pinch_active=False, authorised_history=auth_history)
        assert ok_res["updated"] is True
        assert ok_res["generation"] == 4
        assert ok_res["self_test"]["passed"] is True
        assert TacNet91Hz.load(worker_model).model_generation == 4
        assert ok_res["adaptive_state"]["status"] == "rebuilt_from_authorised_history"
        assert ok_res["adaptive_state"]["replayed_count"] == 1
        assert OnlineRecursiveAdapter(TacNet91Hz.load(worker_model)).check_state_compatibility(online_state_p)["compatible"] is True

        # 4. Incompatible software version rejected cleanly
        old_sw_updater = WorkerModelUpdater(
            model_repo=model_repo,
            active_model_path=tmp_path / "old_worker" / "paper_bag_tacnet.npz",
            backup_dir=tmp_path / "old_worker" / "backup",
            current_software_version="0.0.1",
            role=CredentialRole.WORKER_MODEL_DOWNLOAD,
            api_client=staging,
        )
        with pytest.raises(ModelCompatibilityError):
            old_sw_updater.check_and_apply_update(is_pinch_active=False)


# ===========================================================================
# 6. Acceptance Test E (Failure Recovery: Network, Interrupted Upload, Corrupt Artifact, Crash, Stale Lock)
# ===========================================================================


class TestAcceptanceE_FailureRecovery:
    def test_network_interruption_backoff_and_interrupted_upload_recovery(self, tmp_path: Path):
        staging = LocalStagingHFBackend(tmp_path / "staging_hf")
        ds_repo = "YiChuLau/paxini-factory-shifts"
        staging.create_repo(repo_id=ds_repo, repo_type="dataset", private=True)

        shift_dir = _write_verified_shift(
            tmp_path / "shift_e1",
            [("fresh_soft_bun", "bun_e1", False, "b1", "op1", "dev1", "site1")],
            seed_base=111,
        )

        now_t = [1000.0]
        mgr = IncrementalSyncManager(
            tmp_path / "sync_q",
            dataset_repo=ds_repo,
            worker_id="worker_e1",
            api_client=staging,
            base_backoff_s=5.0,
            clock_fn=lambda: now_t[0],
        )
        enq = mgr.enqueue_shift_batch(shift_dir, shift_id="shift_e1", mode="collect")

        # 1. Offline mode: full offline resilience without losing queued shift
        staging.online = False
        with pytest.raises(RepoPrivacyError):
            mgr.flush()
        assert mgr.entries()[0].status == "pending"

        # 2. Online but transient upload failure -> schedules exponential backoff
        staging.online = True
        staging.fail_next_uploads = 1
        r1 = mgr.flush()
        assert len(r1["failed"]) == 1 and r1["pending_count"] == 1
        # Immediately retrying before backoff expires defers cleanly
        r_def = mgr.flush(respect_backoff=True)
        assert enq["item_id"] in r_def["deferred_backoff"]

        # 3. Simulate crash/power loss mid-upload (entry stuck in 'uploading' on disk)
        q_data = json.loads((tmp_path / "sync_q" / "sync_queue.json").read_text(encoding="utf-8"))
        q_data["entries"][0]["status"] = "uploading"
        (tmp_path / "sync_q" / "sync_queue.json").write_text(json.dumps(q_data), encoding="utf-8")

        # Restart manager -> automatically recovers 'uploading' -> 'pending' and completes sync!
        now_t[0] += 30.0
        mgr_restarted = IncrementalSyncManager(
            tmp_path / "sync_q",
            dataset_repo=ds_repo,
            worker_id="worker_e1",
            api_client=staging,
            clock_fn=lambda: now_t[0],
        )
        assert mgr_restarted.entries()[0].status == "pending"
        assert mgr_restarted.entries()[0].last_error == "recovered_after_interrupted_upload"
        r_ok = mgr_restarted.flush()
        assert enq["item_id"] in r_ok["synced"] and r_ok["pending_count"] == 0

    def test_corrupted_candidate_artifact_rejected_without_touching_active_model(self, tmp_path: Path):
        staging = LocalStagingHFBackend(tmp_path / "staging_hf")
        model_repo = "YiChuLau/paxini-factory-model"
        staging.create_repo(repo_id=model_repo, repo_type="model", private=True)

        active_p = tmp_path / "active" / "paper_bag_tacnet.npz"
        TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz").save(active_p)

        cand_p = tmp_path / "cand" / "paper_bag_tacnet.npz"
        cand_m = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        cand_m.model_generation = 5
        cand_m.head_b = (cand_m.head_b + 0.02).astype(np.float32)
        cand_p, cand_meta = cand_m.save(cand_p)

        reg_p = tmp_path / "cand" / "model_registry.json"
        CentralModelRegistry(reg_p).register_generation(
            generation=5, model_path=cand_p, model=cand_m,
            parent_model="tacnet91_gen_003", training_dataset_version="ds_v5",
            training_code_commit="abc123", training_configuration={},
            unique_episode_count=100, unique_physical_specimen_count=20,
            class_distribution={"fresh_soft_bun": 50, "stale_baguette": 50},
            evaluation_metrics={"accuracy": 0.92},
            promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["ok"]},
        )
        publish_promoted_model(
            model_repo=model_repo, model_path=cand_p, meta_path=cand_meta,
            generation=5, registry_path=reg_p, role=CredentialRole.MODEL_PUBLICATION, api_client=staging,
        )

        # Inject bit-flip corruption on candidate .npz download (2nd download after registry.json)
        orig_dl = staging.download_file
        dl_count = [0]

        def _corrupt_npz(*, repo_id, repo_type, filename):
            dl_count[0] += 1
            if filename.endswith(".npz"):
                staging.corrupt_next_download = True
            return orig_dl(repo_id=repo_id, repo_type=repo_type, filename=filename)

        staging.download_file = _corrupt_npz  # type: ignore[method-assign]
        updater = WorkerModelUpdater(
            model_repo=model_repo, active_model_path=active_p, backup_dir=tmp_path / "bak",
            role=CredentialRole.WORKER_MODEL_DOWNLOAD, api_client=staging,
        )
        with pytest.raises(IntegrityCheckError, match="SHA-256"):
            updater.check_and_apply_update(is_pinch_active=False)
        # Active Gen-3 model remains completely untouched and loadable!
        assert TacNet91Hz.load(active_p).model_generation == 3

    def test_training_lock_stale_recovery_live_contention_and_insufficient_data(self, tmp_path: Path):
        lock_p = tmp_path / "state" / "training.lock"
        lock_p.parent.mkdir(parents=True, exist_ok=True)

        # 1. Stale lock from dead/crashed process is automatically recovered
        lock_p.write_text(json.dumps({"pid": 99999999, "created_epoch": 1.0}), encoding="utf-8")
        with TrainingRunLock(lock_p):
            assert lock_p.exists()
            # 2. Live lock prevents concurrent duplicate training run
            with pytest.raises(RuntimeError, match="already active"):
                TrainingRunLock(lock_p).acquire()
        assert not lock_p.exists()

        # 3. Insufficient training/eval data held cleanly by No-Regression Gate
        tiny_shift = _write_verified_shift(
            tmp_path / "tiny",
            [
                ("fresh_soft_bun", "bun_tiny_1", False, "b1", "op1", "dev1", "site1"),
                ("stale_baguette", "bag_tiny_1", True, "b1", "op1", "dev1", "site1"),
            ],
            touches_per_specimen=2,
            seed_base=88,
        )
        compat_tiny = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="qa_test_workstreams",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_training_lock_tiny_shift",
            allowed_specimen_ids=frozenset({"bun_tiny_1", "bag_tiny_1"}),
        )
        res = run_continuous_training(
            prod_model_path=tmp_path / "models" / "paper_bag_tacnet.npz",
            state_dir=tmp_path / "state",
            inbox_dir=tmp_path / "inbox",
            extra_datasets=[tiny_shift],
            archive_dir=tmp_path / "models" / "archive",
            evolution_log_path=tmp_path / "models" / "evo.json",
            report_md_path=tmp_path / "models" / "REPORT.md",
            min_eval_episodes=10,
            min_eval_specimens=4,
            prefer_torch=False,
            worker_compatibility=compat_tiny,
        )
        assert res["promoted"] is False
        assert res["decision_code"] == "HELD_INSUFFICIENT_DATA"
        assert not (tmp_path / "models" / "paper_bag_tacnet.npz").exists()

    def test_end_to_end_worker_sync_central_train_and_worker_distribution(self, tmp_path: Path):
        """End-to-end offline pipeline: Worker Incremental Sync (C) -> Central Continuous Train -> Worker Update (D)."""
        staging = LocalStagingHFBackend(tmp_path / "staging_e2e")
        model_repo = "YiChuLau/paxini-factory-model"
        ds_repo = "YiChuLau/paxini-factory-shifts"

        # Admin bootstraps both private repos (verifies private == True)
        boot = bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=ds_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )
        assert boot["private"] is True

        # Worker collects 2 shifts across 8 distinct physical specimens & syncs incrementally
        s1 = _write_verified_shift(
            tmp_path / "w_s1",
            [
                ("fresh_soft_bun", "e2e_bun_1", False, "b1", "op1", "dev1", "siteA"),
                ("fresh_soft_bun", "e2e_bun_2", False, "b1", "op1", "dev1", "siteA"),
                ("stale_baguette", "e2e_bag_1", True, "b1", "op1", "dev1", "siteA"),
                ("stale_baguette", "e2e_bag_2", True, "b1", "op1", "dev1", "siteA"),
            ],
            seed_base=10,
        )
        s2 = _write_verified_shift(
            tmp_path / "w_s2",
            [
                ("fresh_soft_bun", "e2e_bun_3", False, "b2", "op2", "dev2", "siteB"),
                ("fresh_soft_bun", "e2e_bun_4", False, "b2", "op2", "dev2", "siteB"),
                ("stale_baguette", "e2e_bag_3", True, "b2", "op2", "dev2", "siteB"),
                ("stale_baguette", "e2e_bag_4", True, "b2", "op2", "dev2", "siteB"),
            ],
            seed_base=200,
        )
        sync_mgr = IncrementalSyncManager(
            tmp_path / "w_queue",
            dataset_repo=ds_repo,
            worker_id="worker_e2e",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert sync_mgr.enqueue_shift_batch(s1, shift_id="e2e_s1", mode="collect")["enqueued"] is True
        assert sync_mgr.enqueue_shift_batch(s2, shift_id="e2e_s2", mode="collect")["enqueued"] is True
        fl = sync_mgr.flush()
        assert len(fl["synced"]) == 2 and fl["pending_count"] == 0

        # Central continuous trainer pulls from private dataset repo, trains, validates, registers 13 fields & publishes
        central_model = tmp_path / "central" / "paper_bag_tacnet.npz"
        compat_e2e = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="qa_test_workstreams",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_e2e_worker_sync_central_train",
            allowed_specimen_ids=frozenset(
                {
                    "e2e_bun_1", "e2e_bun_2", "e2e_bun_3", "e2e_bun_4",
                    "e2e_bag_1", "e2e_bag_2", "e2e_bag_3", "e2e_bag_4",
                }
            ),
        )
        train_res = run_continuous_training(
            prod_model_path=central_model,
            state_dir=tmp_path / "central_state",
            inbox_dir=tmp_path / "central_inbox",
            archive_dir=tmp_path / "central" / "archive",
            evolution_log_path=tmp_path / "central" / "evolution_log.json",
            report_md_path=tmp_path / "central" / "FACTORY_REPORT.md",
            prefer_torch=False,
            pull_hf=True,
            push_hf=True,
            model_repo=model_repo,
            dataset_repo=ds_repo,
            api_client=staging,
            worker_compatibility=compat_e2e,
        )
        assert train_res["promoted"] is True
        assert train_res["publish_info"]["published"] is True
        assert validate_registry_entry(train_res["registry_entry"]) == []

        # Worker autonomously downloads, verifies checksum & 13 provenance fields, self-tests & activates Gen-1
        worker_model = tmp_path / "worker_live" / "paper_bag_tacnet.npz"
        updater = WorkerModelUpdater(
            model_repo=model_repo,
            active_model_path=worker_model,
            backup_dir=tmp_path / "worker_live" / "backup",
            role=CredentialRole.WORKER_MODEL_DOWNLOAD,
            api_client=staging,
        )
        upd = updater.check_and_apply_update(is_pinch_active=False)
        assert upd["updated"] is True and upd["generation"] == 1
        assert upd["self_test"]["passed"] is True
        assert TacNet91Hz.load(worker_model).model_generation == 1

        # Also verify real soft_bread_tacnet.npz checkpoint passes candidate self-test
        soft_p = REPO_ROOT / "models" / "soft_bread_tacnet.npz"
        assert run_candidate_self_test(soft_p)["passed"] is True


# ===========================================================================
# 7. Independent Review Regressions (Findings #1 - #8)
# ===========================================================================


class TestReviewFindingsRegressions:
    def test_finding_1_factory_shift_startup_fails_closed_and_reconciles_online_state(self, tmp_path: Path):
        from paxini_grip.cli import _sync_worker_model_at_startup, build_parser

        # CLI exposes --online-state on factory-shift
        args = build_parser().parse_args([
            "factory-shift", "--worker", "w1", "--online-state", str(tmp_path / "custom_state.npz"),
        ])
        assert args.online_state == tmp_path / "custom_state.npz"

        staging = LocalStagingHFBackend(tmp_path / "staging_f1")
        model_repo = "YiChuLau/paxini-factory-model"
        staging.create_repo(repo_id=model_repo, repo_type="model", private=True)

        active_p = tmp_path / "worker" / "paper_bag_tacnet.npz"
        online_p = tmp_path / "worker" / "online_state.npz"
        gen3 = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        gen3.save(active_p)

        # Save Gen-3 online state
        ts_h, tax_h, wr_h, met_h = _make_six_phase_episode(n_fingers=4, stiff=False, seed=31)
        ep_h = extract_episode_tensors(ts_h, tax_h, wr_h, met_h, finger_names=FINGERS_4)
        ad3 = OnlineRecursiveAdapter(gen3)
        ad3.update(ep_h, "fresh_soft_bun", trust_tier="GOLD")
        ad3.save_state(online_p)

        # Publish Gen-4 candidate
        cand_m = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        cand_m.model_generation = 4
        cand_m.head_b = (cand_m.head_b + 0.03).astype(np.float32)
        cand_p, cand_meta = cand_m.save(tmp_path / "cand" / "paper_bag_tacnet.npz")
        reg_p = tmp_path / "cand" / "model_registry.json"
        CentralModelRegistry(reg_p).register_generation(
            generation=4, model_path=cand_p, model=cand_m,
            parent_model="tacnet91_gen_003", training_dataset_version="ds_f1",
            training_code_commit="abc", training_configuration={},
            unique_episode_count=100, unique_physical_specimen_count=20,
            class_distribution={"fresh_soft_bun": 50, "stale_baguette": 50},
            evaluation_metrics={"accuracy": 0.92},
            promotion_decision={"promoted": True, "decision_code": "PROMOTED", "reasons": ["ok"]},
        )
        publish_promoted_model(
            model_repo=model_repo, model_path=cand_p, meta_path=cand_meta,
            generation=4, registry_path=reg_p, role=CredentialRole.MODEL_PUBLICATION, api_client=staging,
        )

        # Corrupt .npz download -> startup sync MUST fail closed and NEVER fall back to unverified pull!
        orig_dl = staging.download_file

        def _corrupt_npz(*, repo_id, repo_type, filename):
            if filename.endswith(".npz"):
                staging.corrupt_next_download = True
            return orig_dl(repo_id=repo_id, repo_type=repo_type, filename=filename)

        staging.download_file = _corrupt_npz  # type: ignore[method-assign]
        res_bad = _sync_worker_model_at_startup(
            model_repo=model_repo,
            local_model_path=active_p,
            online_state_path=online_p,
            api_client=staging,
        )
        assert res_bad["updated"] is False
        assert res_bad["rejected"] is True
        assert res_bad["error_type"] == "IntegrityCheckError"
        assert TacNet91Hz.load(active_p).model_generation == 3

        # Restore clean download -> startup sync upgrades to Gen-4 AND reconciles online_state_path!
        staging.download_file = orig_dl  # type: ignore[method-assign]
        res_ok = _sync_worker_model_at_startup(
            model_repo=model_repo,
            local_model_path=active_p,
            online_state_path=online_p,
            api_client=staging,
        )
        assert res_ok["updated"] is True and res_ok["generation"] == 4
        assert res_ok["adaptive_state"]["rebuilt"] is True
        assert OnlineRecursiveAdapter(TacNet91Hz.load(active_p)).check_state_compatibility(online_p)["compatible"] is True

    def test_finding_2_sync_queue_never_overwrites_staged_zip_and_quarantines_corrupt_entry(self, tmp_path: Path):
        staging = LocalStagingHFBackend(tmp_path / "staging_f2")
        ds_repo = "YiChuLau/paxini-factory-shifts"
        staging.create_repo(repo_id=ds_repo, repo_type="dataset", private=True)

        shift_dir = _write_verified_shift(
            tmp_path / "shift_f2",
            [("fresh_soft_bun", "f2_bun_1", False, "b1", "op1", "dev1", "site1")],
            touches_per_specimen=2,
            seed_base=10,
        )
        mgr = IncrementalSyncManager(
            tmp_path / "q_f2", dataset_repo=ds_repo, worker_id="w_f2", api_client=staging
        )
        r1 = mgr.enqueue_shift_batch(shift_dir, shift_id="same_shift_id", mode="collect")
        assert r1["enqueued"] is True
        p1 = Path(mgr.entries()[0].local_path)
        assert p1.name == f"same_shift_id_{r1['zip_sha256'][:12]}.zip"
        p1_bytes_before = p1.read_bytes()

        # Re-enqueuing identical shift is duplicate and NEVER overwrites or deletes p1
        r_dup = mgr.enqueue_shift_batch(shift_dir, shift_id="same_shift_id", mode="collect")
        assert r_dup["enqueued"] is False and r_dup["duplicate"] is True
        assert p1.exists() and p1.read_bytes() == p1_bytes_before

        # Add a fresh episode into shift_dir and re-enqueue with the SAME shift_id -> new distinct staged zip!
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_4)
        ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, stiff=True, seed=999)
        rec.save_episode(
            timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met, run_qc=True,
            metadata={"ground_truth_label": "stale_baguette", "ground_truth_source": "human_confirmed", "sample_id": "f2_bag_2"},
        )
        r2 = mgr.enqueue_shift_batch(shift_dir, shift_id="same_shift_id", mode="collect")
        assert r2["enqueued"] is True
        assert r2["item_id"] != r1["item_id"]
        assert p1.read_bytes() == p1_bytes_before  # First staged archive was NEVER overwritten!

        # Corrupt p1 on disk -> flush() MUST quarantine p1 and STILL sync healthy r2!
        p1.write_bytes(b"corrupted-zip-bytes")
        fl = mgr.flush()
        assert r2["item_id"] in fl["synced"]
        assert any(f["item_id"] == r1["item_id"] and f.get("quarantined") for f in fl["failed"])
        e1 = [e for e in mgr.entries() if e.item_id == r1["item_id"]][0]
        assert e1.status == "failed" and "quarantined_corrupt_local" in e1.last_error

    def test_finding_3_legacy_online_state_missing_fingerprint_fails_closed(self, tmp_path: Path):
        backbone = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        legacy_p = tmp_path / "legacy_online_state.npz"
        # Legacy state missing `backbone_fingerprint`
        legacy_meta = {
            "schema": "paxini_online_adapter_v1",
            "base_classes": list(backbone.class_names),
            "enrolled_classes": [],
            "online_updates": 2,
            "sample_meta": [],
        }
        np.savez_compressed(
            legacy_p,
            sample_phis=np.zeros((0, 60), dtype=np.float32),
            sample_zs=np.zeros((0, 32), dtype=np.float32),
            state_json=np.array(json.dumps(legacy_meta), dtype=np.str_),
        )
        compat = OnlineRecursiveAdapter(backbone).check_state_compatibility(legacy_p)
        assert compat["compatible"] is False
        assert "Missing backbone_fingerprint" in compat["reason"]

    def test_finding_4_new_class_zero_recall_blocks_promotion(self):
        cfg = NoRegressionGateConfig(min_per_class_recall=0.40)
        prod_m = {
            "n": 20, "unique_specimens": 6, "accuracy": 0.90, "macro_f1": 0.90,
            "false_acceptance_rate": 0.05, "calibration": {"ece": 0.05, "brier_score": 0.07},
            "per_class": {
                "fresh_soft_bun": {"precision": 0.90, "recall": 0.90, "f1": 0.90, "support": 10},
                "stale_baguette": {"precision": 0.90, "recall": 0.90, "f1": 0.90, "support": 10},
            },
        }
        # Overlap metrics look great (100% on existing classes!)
        cand_overlap_m = {
            "n": 20, "unique_specimens": 6, "accuracy": 1.00, "macro_f1": 1.00,
            "false_acceptance_rate": 0.00, "calibration": {"ece": 0.02, "brier_score": 0.03},
            "per_class": {
                "fresh_soft_bun": {"precision": 1.00, "recall": 1.00, "f1": 1.00, "support": 10},
                "stale_baguette": {"precision": 1.00, "recall": 1.00, "f1": 1.00, "support": 10},
            },
        }
        # Full candidate metrics include newly added class `pretzel` at 0.0% recall!
        cand_full_m = {
            "n": 24, "unique_specimens": 8, "accuracy": 0.8333, "macro_f1": 0.6667,
            "false_acceptance_rate": 0.00, "calibration": {"ece": 0.04, "brier_score": 0.06},
            "per_class": {
                "fresh_soft_bun": {"precision": 1.00, "recall": 1.00, "f1": 1.00, "support": 10},
                "stale_baguette": {"precision": 1.00, "recall": 1.00, "f1": 1.00, "support": 10},
                "pretzel": {"precision": 0.00, "recall": 0.00, "f1": 0.00, "support": 4},
            },
        }
        dec = evaluate_promotion_gate(
            cand_full_m,
            prod_m,
            cand_overlap_metrics=cand_overlap_m,
            config=cfg,
            cand_classes=["fresh_soft_bun", "stale_baguette", "pretzel"],
            prod_classes=["fresh_soft_bun", "stale_baguette"],
        )
        assert dec.promoted is False
        assert dec.decision_code == "HELD_REGRESSION"
        assert any("pretzel" in r for r in dec.reasons)

    def test_finding_5_and_6_matrix_split_alignment_no_val_fallback_cli_dims_and_locked_bench(self, tmp_path: Path):
        from scripts.continuous_train import build_parser as ct_build_parser

        # Finding #6: CLI exposes --enforce-group-dimensions
        parsed = ct_build_parser().parse_args([
            "--enforce-group-dimensions",
            "physical_specimen_id,batch_id,collection_date,operator_id,device_id,site_id",
        ])
        assert "site_id" in parsed.enforce_group_dimensions

        # Finding #6: When enforced dimensions leave 0 benchmark specimens, fail closed (NEVER substitute val!)
        single_site_ds = _write_verified_shift(
            tmp_path / "single_site",
            [
                ("fresh_soft_bun", "ss_bun_1", False, "b1", "op1", "dev1", "only_site"),
                ("fresh_soft_bun", "ss_bun_2", False, "b2", "op2", "dev2", "only_site"),
                ("stale_baguette", "ss_bag_1", True, "b3", "op3", "dev3", "only_site"),
                ("stale_baguette", "ss_bag_2", True, "b4", "op4", "dev4", "only_site"),
            ],
            seed_base=50,
        )
        compat_f56 = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by="qa_test_workstreams",
            confirmed_at_utc="2027-01-01T00:00:00+00:00",
            verification_evidence="test_finding_5_and_6_specimens",
            allowed_specimen_ids=frozenset(
                {
                    "ss_bun_1", "ss_bun_2", "ss_bag_1", "ss_bag_2",
                    "al_bun_1", "al_bun_2", "al_bun_3", "al_bun_4",
                    "al_bag_1", "al_bag_2", "al_bag_3", "al_bag_4",
                }
            ),
        )
        res_empty_bench = run_continuous_training(
            prod_model_path=tmp_path / "m_empty" / "paper_bag_tacnet.npz",
            state_dir=tmp_path / "st_empty",
            inbox_dir=tmp_path / "in_empty",
            extra_datasets=[single_site_ds],
            archive_dir=tmp_path / "m_empty" / "archive",
            evolution_log_path=tmp_path / "m_empty" / "evo.json",
            report_md_path=tmp_path / "m_empty" / "REPORT.md",
            enforce_group_dimensions=("physical_specimen_id", "site_id"),
            prefer_torch=False,
            worker_compatibility=compat_f56,
        )
        assert res_empty_bench["promoted"] is False
        assert res_empty_bench["decision_code"] == "HELD_INSUFFICIENT_DATA"
        assert res_empty_bench["test_episodes"] == 0
        assert "refusing to substitute val split" in res_empty_bench["gate_reason"]

        # Finding #5 & #6: Aligned matrix split (ZERO train/val specimens) + locked benchmark immutability without new classes
        ds1 = _write_verified_shift(
            tmp_path / "aligned_ds1",
            [
                ("fresh_soft_bun", "al_bun_1", False, "b1", "op1", "dev1", "site1"),
                ("fresh_soft_bun", "al_bun_2", False, "b2", "op2", "dev2", "site2"),
                ("fresh_soft_bun", "al_bun_3", False, "b3", "op3", "dev3", "site3"),
                ("stale_baguette", "al_bag_1", True, "b4", "op4", "dev4", "site4"),
                ("stale_baguette", "al_bag_2", True, "b5", "op5", "dev5", "site5"),
                ("stale_baguette", "al_bag_3", True, "b6", "op6", "dev6", "site6"),
            ],
            seed_base=10,
        )
        state_d = tmp_path / "st_aligned"
        r1 = run_continuous_training(
            prod_model_path=tmp_path / "m_al" / "paper_bag_tacnet.npz",
            state_dir=state_d,
            inbox_dir=tmp_path / "in_al",
            extra_datasets=[ds1],
            archive_dir=tmp_path / "m_al" / "archive",
            evolution_log_path=tmp_path / "m_al" / "evo.json",
            report_md_path=tmp_path / "m_al" / "REPORT.md",
            prefer_torch=False,
            worker_compatibility=compat_f56,
        )
        assert r1["promoted"] is True
        assert r1["matrix_report"]["audit"]["specimen_leakage_count"] == 0
        assert r1["matrix_report"]["audit"]["n_episodes"] == r1["test_episodes"]

        # Verify merged_zip's test episodes strictly match protected_benchmark_split.json
        pb_before = json.loads((state_d / "protected_benchmark_split.json").read_text(encoding="utf-8"))
        with zipfile.ZipFile(state_d / "factory_merged_latest.zip", "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
        test_sids_in_zip = {e["physical_specimen_id"] for e in man["episodes"] if e["split"] == "test"}
        non_test_sids_in_zip = {e["physical_specimen_id"] for e in man["episodes"] if e["split"] != "test"}
        assert test_sids_in_zip == set(pb_before["benchmark_specimen_ids"])
        assert test_sids_in_zip.isdisjoint(non_test_sids_in_zip)

        # Add more specimens of the SAME existing classes -> locked benchmark MUST NOT mutate (version stays v1!)
        ds2 = _write_verified_shift(
            tmp_path / "aligned_ds2",
            [
                ("fresh_soft_bun", "al_bun_4", False, "b7", "op7", "dev7", "site7"),
                ("stale_baguette", "al_bag_4", True, "b8", "op8", "dev8", "site8"),
            ],
            seed_base=400,
        )
        r2 = run_continuous_training(
            prod_model_path=tmp_path / "m_al" / "paper_bag_tacnet.npz",
            state_dir=state_d,
            inbox_dir=tmp_path / "in_al",
            extra_datasets=[ds1, ds2],
            archive_dir=tmp_path / "m_al" / "archive",
            evolution_log_path=tmp_path / "m_al" / "evo.json",
            report_md_path=tmp_path / "m_al" / "REPORT.md",
            prefer_torch=False,
            worker_compatibility=compat_f56,
        )
        assert r2["promoted"] is True
        pb_after = json.loads((state_d / "protected_benchmark_split.json").read_text(encoding="utf-8"))
        assert pb_after["benchmark_specimen_ids"] == pb_before["benchmark_specimen_ids"]
        assert pb_after["benchmark_sha256"] == pb_before["benchmark_sha256"]
        assert pb_after["version"] == "v1"

    def test_finding_7_worker_rejects_dotenv_role_and_privileged_server_tokens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from paxini_grip.hf_sync import validate_token_not_admin_for_worker

        monkeypatch.delenv("PAXINI_HF_TOKEN_ROLE", raising=False)
        monkeypatch.delenv("PAXINI_HF_MODEL_PUBLISH_TOKEN", raising=False)
        monkeypatch.delenv("PAXINI_HF_CENTRAL_TRAINING_TOKEN", raising=False)

        # 1. PAXINI_HF_TOKEN_ROLE=admin in .env rejected in worker context
        (tmp_path / ".env").write_text("PAXINI_HF_TOKEN_ROLE=admin\n", encoding="utf-8")
        with pytest.raises(CredentialPermissionError, match=r"\.env"):
            validate_token_not_admin_for_worker("worker_tok_1234567890", repo_root=tmp_path)

        # 2. Privileged server tokens (MODEL_PUBLISH & CENTRAL_TRAINING) in .env / env rejected in worker context
        pub_tok = "tok_publish_server_0011223344"
        train_tok = "tok_central_train_5566778899"
        (tmp_path / ".env").write_text(
            f"PAXINI_HF_MODEL_PUBLISH_TOKEN={pub_tok}\nPAXINI_HF_CENTRAL_TRAINING_TOKEN={train_tok}\n",
            encoding="utf-8",
        )
        with pytest.raises(CredentialPermissionError, match="privileged server"):
            validate_token_not_admin_for_worker(pub_tok, repo_root=tmp_path)
        with pytest.raises(CredentialPermissionError, match="privileged server"):
            validate_token_not_admin_for_worker(train_tok, repo_root=tmp_path)

    def test_finding_8_merge_bundle_reuses_forbidden_gt_sources_including_auto_model(self, tmp_path: Path):
        ds_dir = tmp_path / "auto_model_ds"
        ep_dir = ds_dir / "episodes"
        ep_dir.mkdir(parents=True, exist_ok=True)
        ts, tax, wr, met = _make_six_phase_episode(n_fingers=4, seed=55)
        np.savez_compressed(
            ep_dir / "ep_0001.npz",
            timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met,
        )
        meta = {
            "episode_id": "ep_0001",
            "object_label": "fresh_soft_bun",
            "sample_id": "spec_auto_1",
            "trust_tier": "GOLD",
            "ground_truth_source": "auto_model",
            "npz_file": "episodes/ep_0001.npz",
            "meta_file": "episodes/ep_0001_meta.json",
        }
        (ep_dir / "ep_0001_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (ds_dir / "manifest.json").write_text(json.dumps({"episodes": [meta]}), encoding="utf-8")

        summary = merge_and_export_colab_bundle([ds_dir], tmp_path / "out.zip")
        assert summary["total_episodes"] == 0
        assert summary["skipped_unverified"] == 1

    def test_rereview_cli_empty_benchmark_main_and_null_base_classes_hardening(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        from scripts.continuous_train import main as ct_main

        # 1. CLI main() handles empty-benchmark HELD_INSUFFICIENT_DATA cleanly without KeyError
        single_site_ds = _write_verified_shift(
            tmp_path / "cli_single_site",
            [
                ("fresh_soft_bun", "cs_bun_1", False, "b1", "op1", "dev1", "only_site"),
                ("fresh_soft_bun", "cs_bun_2", False, "b2", "op2", "dev2", "only_site"),
                ("stale_baguette", "cs_bag_1", True, "b3", "op3", "dev3", "only_site"),
                ("stale_baguette", "cs_bag_2", True, "b4", "op4", "dev4", "only_site"),
            ],
            seed_base=77,
        )
        compat_cli_path = tmp_path / "compat_cli.json"
        compat_cli_path.write_text(
            json.dumps(
                {
                    "schema": WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
                    "confirmed": True,
                    "confirmed_by": "qa_test_workstreams",
                    "confirmed_at_utc": "2027-01-01T00:00:00+00:00",
                    "verification_evidence": "test_cli_empty_benchmark",
                    "allowed_specimen_ids": ["cs_bun_1", "cs_bun_2", "cs_bag_1", "cs_bag_2"],
                }
            ),
            encoding="utf-8",
        )
        rc = ct_main([
            "--prod-model", str(tmp_path / "m_cli" / "paper_bag_tacnet.npz"),
            "--state-dir", str(tmp_path / "st_cli"),
            "--inbox-dir", str(tmp_path / "in_cli"),
            "--extra-datasets", str(single_site_ds),
            "--archive-dir", str(tmp_path / "m_cli" / "archive"),
            "--evolution-log", str(tmp_path / "m_cli" / "evo.json"),
            "--report-md", str(tmp_path / "m_cli" / "REPORT.md"),
            "--enforce-group-dimensions", "physical_specimen_id,site_id",
            "--worker-compatibility-confirmation", str(compat_cli_path),
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "HELD_INSUFFICIENT_DATA" in out
        assert not (tmp_path / "m_cli" / "paper_bag_tacnet.npz").exists()

        # 2. Legacy/corrupt online state with `"base_classes": null` returns compatible=False cleanly (no TypeError)
        backbone = TacNet91Hz.load(REPO_ROOT / "models" / "paper_bag_tacnet.npz")
        null_p = tmp_path / "null_base_online_state.npz"
        null_meta = {
            "schema": "paxini_online_adapter_v1",
            "backbone_fingerprint": backbone.backbone_fingerprint(),
            "base_classes": None,
            "enrolled_classes": [],
            "online_updates": 1,
            "sample_meta": [],
        }
        np.savez_compressed(
            null_p,
            sample_phis=np.zeros((0, 60), dtype=np.float32),
            sample_zs=np.zeros((0, 32), dtype=np.float32),
            state_json=np.array(json.dumps(null_meta), dtype=np.str_),
        )
        compat = OnlineRecursiveAdapter(backbone).check_state_compatibility(null_p)
        assert compat["compatible"] is False
        assert "Base class list mismatch" in compat["reason"]
