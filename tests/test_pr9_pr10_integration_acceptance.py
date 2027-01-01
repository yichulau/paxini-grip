"""Phase 1 Integration & Deployment Acceptance Tests for PR #9 + PR #10.

Covers:
  1. PR #9 + PR #10 native integration (Worker Mode -> 22-field durable capture, QC,
     Tier-1 async learning + undo, hardened WorkerModelUpdater without duplicate releases).
  2. Section 2: Incremental synchronisation integrity (20 -> 200 episodes in same shift,
     zero duplicates, zero missing, updated archive reconciliation for same-filename &
     versioned archives, interrupted upload/download recovery, identical re-upload
     SKIPPED_DUPLICATE idempotency).
  3. Section 3: Ground-truth undo & supervisor correction propagation end-to-end
     (before sync and after sync, fail-closed atomic `_meta.json` + `manifest.json`,
     append-only `corrections.jsonl` audit trail, never deleting raw tactile `.npz`,
     CLI `correct-label` subcommand, zero stale/undone leakage into cloud training).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession
from paxini_grip.blind_classifier import (
    AsyncOnlineLearningWorker,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    merge_and_export_colab_bundle,
)
from paxini_grip.cli import build_parser
from paxini_grip.dataset_recorder import (
    CORRECTIONS_FILENAME,
    VisuoTactileDatasetRecorder,
    correct_episode_label,
    load_correction_audit,
    undo_recorded_episode,
)
from paxini_grip.episode_qc import REQUIRED_EPISODE_FIELDS
from paxini_grip.hf_sync import (
    CredentialRole,
    IncrementalSyncManager,
    IntegrityCheckError,
    LocalStagingHFBackend,
    bootstrap_private_repos,
    publish_promoted_model,
    pull_all_shifts,
    push_shift_dataset,
    unpack_shift_archives,
)
from paxini_grip.model_registry import CentralModelRegistry
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_lifecycle import (
    ModelReleaseManager,
    WorkerPaths,
    provision_worker,
)
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from paxini_grip.worker_mode import (
    AudioFeedback,
    PendingSyncQueue,
    SyncStatusTracker,
    WorkerDatasetSink,
    WorkerModeController,
    _flush_pending_sync_queue,
    _handle_shift_correction,
    _handle_shift_undo,
)
from scripts.continuous_train import run_continuous_training

FINGERS_2 = ("Ring-Tip", "Little-Tip")
REAL_MODEL_NPZ = Path("models/paper_bag_tacnet.npz")
REAL_MODEL_META = Path("models/paper_bag_tacnet_meta.json")
REAL_SOFT_MODEL_NPZ = Path("models/soft_bread_tacnet.npz")


def _make_distinct_episode(
    seed: int,
    *,
    peak_fz: float = 2.4,
    n_frames: int = 36,
    n_fingers: int = 2,
    n_taxels: int = 85,
):
    """Build a valid, deterministic, unique 6-phase tactile episode for a given seed."""
    rng = np.random.default_rng(seed)
    ts = np.arange(n_frames, dtype=np.float64) / 91.0
    env = np.zeros(n_frames, dtype=np.float64)
    # Pre-contact (0..4), loading (4..14), hold (14..24), release (24..31), post (31..36)
    env[4:14] = np.linspace(0.0, 1.0, 10)
    env[14:24] = 1.0 + 0.02 * rng.standard_normal(10)
    env[24:31] = np.linspace(1.0, 0.0, 7)

    wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((n_frames, n_fingers, n_taxels, 3), dtype=np.int16)
    met = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)

    jitter = float(rng.uniform(-0.12, 0.12))
    eff_peak = max(1.0, peak_fz + jitter)
    for fi in range(n_fingers):
        f_scale = 1.0 + 0.05 * fi + 0.001 * (seed % 97)
        fz = np.clip(env * eff_peak * f_scale, 0.0, 20.0)
        wr[:, fi, 2] = fz.astype(np.float32)
        wr[:, fi, 0] = (0.18 * fz + 0.01 * rng.standard_normal(n_frames)).astype(np.float32)
        wr[:, fi, 1] = (0.10 * fz + 0.01 * rng.standard_normal(n_frames)).astype(np.float32)

        # Unique taxel pattern per seed so every episode has a distinct content SHA-256
        active_start = seed % 30
        active_slice = slice(active_start, active_start + 22)
        base_lsb = np.rint(np.clip(env * (12.0 + (seed % 7)), 0.0, 80.0))[:, None]
        tax[:, fi, active_slice, 2] = np.clip(
            base_lsb + rng.integers(0, 3, size=(n_frames, 22)), 0, 100
        ).astype(np.int16)
        # Ensure pre/post frames remain cleanly unloaded
        tax[:4, fi, :, :] = 0
        tax[31:, fi, :, :] = 0

        met[:, fi, 0] = (55.0 * np.clip(env, 0.0, 1.2)).astype(np.float32)
        met[:, fi, 1] = (95.0 * np.clip(env, 0.0, 1.2)).astype(np.float32)
        met[:, fi, 2] = np.hypot(wr[:, fi, 0], wr[:, fi, 1]).astype(np.float32)

    return ts, tax, wr, met


def _record_n_eligible_episodes(
    rec: VisuoTactileDatasetRecorder,
    *,
    start_idx: int,
    count: int,
    shift_tag: str = "S1",
    classes: tuple[str, ...] = ("fresh_soft_bun", "stale_baguette"),
) -> list[dict]:
    """Record `count` distinct GOLD episodes spanning `classes` and distinct specimens."""
    saved: list[dict] = []
    for k in range(start_idx, start_idx + count):
        cls = classes[k % len(classes)]
        peak = 1.8 if cls == classes[0] else 4.2
        ts, tax, wr, met = _make_distinct_episode(seed=10000 + k, peak_fz=peak)
        ep_id = f"{shift_tag}_ep_{k:04d}"
        meta = rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            episode_id=ep_id,
            run_qc=True,
            metadata={
                "ground_truth_label": cls,
                "object_label": cls,
                "ground_truth_source": "independent_batch_verification",
                "sample_id": f"{cls}_spec_{k:04d}",
                "physical_specimen_id": f"{cls}_spec_{k:04d}",
                "batch_id": f"B_{k // 5:03d}",
                "operator_id": f"op_{k % 4}",
                "device_id": f"dev_{k % 3}",
                "site_id": f"site_{k % 3}",
                "trust_tier": "GOLD",
            },
        )
        assert meta["data_quality_status"]["status"] == "GOLD", f"Expected GOLD for {ep_id}: {meta['data_quality_status']}"
        saved.append(meta)
    return saved


def _scoped_compat_for_batches(count: int, *, evidence: str) -> WorkerCompatibilityConfirmation:
    n_batches = max(1, (int(count) + 4) // 5)
    return WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_test_pr9_pr10",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence=evidence,
        allowed_batch_ids=frozenset(f"B_{i:03d}" for i in range(n_batches)),
    )


def _make_hw_frame(t: float, fz_val: float, z_lsb: int) -> HardwareFrameSample:
    forces = {n: (0.15 * fz_val, 0.08 * fz_val, fz_val) for n in FINGERS_2}
    dist = {}
    for n in FINGERS_2:
        pts = [(0, 0, z_lsb) if i < 20 else (0, 0, 0) for i in range(85)]
        dist[n] = pts
    return HardwareFrameSample(timestamp_s=t, forces_n=forces, distributed_lsb=dist)


# ---------------------------------------------------------------------------
# Section 1: PR #9 + PR #10 Native Integration
# ---------------------------------------------------------------------------


def _make_condition_backbone_from_gen3() -> TacNet91Hz:
    """Create a 2-class condition-vocabulary backbone (`verified_fresh`, `verified_stale`) for Tier-1 tests.

    Legacy Gen-3 (`REAL_MODEL_NPZ`) uses 7 product classes and intentionally blocks `verified_*`
    condition labels via fail-closed vocabulary compatibility checks.
    """
    base = TacNet91Hz.load(REAL_MODEL_NPZ)
    w = base.weight_dict()
    w["head_w"] = w["head_w"][:2].copy()
    w["head_b"] = w["head_b"][:2].copy()
    w["class_centroids"] = w["class_centroids"][:2].copy()
    meta = {
        **base.metadata_dict(),
        "class_names": ["verified_fresh", "verified_stale"],
        "display_names": {
            "verified_fresh": "Independently verified fresh",
            "verified_stale": "Independently verified stale",
        },
        "qa_status_map": {"verified_fresh": "PASS", "verified_stale": "REJECT"},
        "spoken_templates": {
            "verified_fresh": "Verified fresh",
            "verified_stale": "Verified stale",
        },
    }
    return TacNet91Hz(weights=w, meta=meta)


class TestPR9PR10NativeIntegration:
    def test_worker_mode_22_field_capture_qc_tier1_async_learning_and_undo(self, tmp_path: Path):
        """Worker Mode recordings flow natively through 22-field capture, QC, Tier-1 async learning & undo."""
        shift_dir = tmp_path / "shifts" / "20261225_glove_01"
        sink = WorkerDatasetSink(
            shift_dir,
            device_id="glove_01",
            site_id="bakery_a",
            session_id="20261225_glove_01",
            model_version="v1_test",
            run_qc=True,
        )
        session = BatchCollectionSession(tmp_path / "batch_state", worker_id="glove_01")
        backbone = _make_condition_backbone_from_gen3()
        adapter = OnlineRecursiveAdapter(backbone)
        online_state = tmp_path / "state" / "worker_online_state.npz"
        online_worker = AsyncOnlineLearningWorker(adapter, state_path=online_state)

        try:
            ctrl = WorkerModeController(
                session,
                audio=AudioFeedback(enabled=False),
                episode_sink=sink,
                on_undo=sink.mark_undone,
                validate_undo=sink.validate_undo,
                online_worker=online_worker,
            )
            dt = 1.0 / 91.0
            t = 0.0
            ctrl.on_glove_connected(FINGERS_2, now=t)
            for _ in range(int(2.4 / dt)):
                t += dt
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
            ctrl.handle_scan(
                "PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=5",
                now=t,
            )
            for _ in range(int(2.0 / dt)):
                t += dt
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

            # Perform two distinct pinches
            for peak, z in ((2.0, 10), (3.2, 16)):
                for _ in range(int(0.5 / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, peak, z), t)
                for _ in range(int(0.5 / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
                for _ in range(int(2.0 / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

            assert online_worker.flush(timeout=5.0)
            assert online_worker.errors == []
            assert adapter.online_updates == 2
            assert len(adapter.pre_update_predictions) == 2
            assert online_state.exists()

            eps = session.episodes()
            assert len(eps) == 2
            ep1_npz = Path(eps[0].data_ref)
            ep1_meta = json.loads(ep1_npz.with_name(f"{ep1_npz.stem}_meta.json").read_text(encoding="utf-8"))
            for req_field in REQUIRED_EPISODE_FIELDS:
                assert req_field in ep1_meta, f"Missing PR #9 22-field key: {req_field}"
            assert ep1_meta["camera_enabled"] is False
            assert ep1_meta["data_quality_status"]["status"] == "GOLD"
            assert ep1_meta["prediction"] is not None  # pre-update prediction logged separately
            assert ep1_meta["ground_truth_label"] == "verified_fresh"
            with np.load(ep1_npz) as arrs:
                assert "phase_labels" in arrs.files

            # Undo 2nd pinch -> rolls back BOTH local dataset (with corrections.jsonl) AND Tier-1 adapter
            undone = ctrl.undo(now=t)
            assert undone is not None
            assert online_worker.flush(timeout=5.0)
            assert adapter.online_updates == 1
            ds_root = WorkerDatasetSink._dataset_root_for_npz(Path(eps[1].data_ref))
            audit = load_correction_audit(ds_root)
            assert len(audit) == 1
            assert audit[0]["action"] == "undo"
            assert audit[0]["episode_id"] == Path(eps[1].data_ref).stem
        finally:
            online_worker.close(timeout=3.0)

    def test_worker_lifecycle_uses_hardened_model_updater_without_duplicate_releases(self, tmp_path: Path):
        """ModelReleaseManager pulls via hardened WorkerModelUpdater (13-field provenance, no dup releases, fail-closed)."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        model_repo = "org/paxini-private-model"
        dataset_repo = "org/paxini-private-shifts"
        bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        # Publish Gen 2 with full 13-field CentralModelRegistry provenance
        reg_path = tmp_path / "central_registry.json"
        registry = CentralModelRegistry(reg_path)
        m_gen2 = TacNet91Hz.load(REAL_MODEL_NPZ)
        m_gen2.model_generation = 2
        gen2_path = tmp_path / "gen2" / "paper_bag_tacnet.npz"
        m_gen2.save(gen2_path)
        gen2_meta = gen2_path.with_name("paper_bag_tacnet_meta.json")
        registry.register_generation(
            generation=2,
            model_path=gen2_path,
            model=m_gen2,
            parent_model="tacnet91_gen_001",
            training_dataset_version="ds_test_v2",
            training_code_commit="abc1234",
            training_configuration={"backend": "numpy-lbfgs", "epochs": 10},
            unique_episode_count=40,
            unique_physical_specimen_count=20,
            class_distribution={c: 10 for c in m_gen2.class_names},
            evaluation_metrics={"accuracy": 0.95, "macro_f1": 0.95},
            promotion_decision={"promoted": True, "decision_code": "PROMOTED"},
        )
        publish_promoted_model(
            model_repo=model_repo,
            model_path=gen2_path,
            meta_path=gen2_meta,
            generation=2,
            registry_path=reg_path,
            role=CredentialRole.MODEL_PUBLICATION,
            api_client=staging,
        )

        paths = WorkerPaths.resolve(tmp_path / "worker_home")
        provision_worker(
            paths,
            device_id="glove_01",
            site_id="bakery_a",
            hf_model_repo=model_repo,
            hf_token="worker_download_token_0001",
        )
        mgr = ModelReleaseManager(paths)
        assert mgr.install_release(version_id="v1_initial", model_path=REAL_SOFT_MODEL_NPZ).ok

        # 1. Pull verified Gen 2 -> activates cleanly and keeps v1_initial as previous
        res1 = mgr.load_active_model(pull_from_hf=True, api_client=staging)
        assert res1.ok is True
        assert res1.source == "hf_sync"
        assert res1.version_id is not None and res1.version_id.startswith("hf_gen_2_")
        assert mgr.previous_version_id() == "v1_initial"
        releases_after_first = sorted(p.name for p in paths.releases_dir.iterdir() if p.is_dir())

        # 2. Pull again when unchanged -> MUST NOT create duplicate release or clobber previous
        res2 = mgr.load_active_model(pull_from_hf=True, api_client=staging)
        assert res2.ok is True
        assert res2.source == "release_current"
        assert res2.version_id == res1.version_id
        assert mgr.previous_version_id() == "v1_initial"
        assert sorted(p.name for p in paths.releases_dir.iterdir() if p.is_dir()) == releases_after_first

        # 3. Corrupted remote candidate -> rejected fail-closed, known-good release retained
        staging.corrupt_next_download = True
        # Publish Gen 3 so checksum differs and triggers download (which gets corrupted)
        m_gen3 = TacNet91Hz.load(REAL_SOFT_MODEL_NPZ)
        m_gen3.model_generation = 3
        gen3_path = tmp_path / "gen3" / "paper_bag_tacnet.npz"
        m_gen3.save(gen3_path)
        gen3_meta = gen3_path.with_name("paper_bag_tacnet_meta.json")
        registry.register_generation(
            generation=3,
            model_path=gen3_path,
            model=m_gen3,
            parent_model="tacnet91_gen_002",
            training_dataset_version="ds_test_v3",
            training_code_commit="def5678",
            training_configuration={"backend": "numpy-lbfgs", "epochs": 10},
            unique_episode_count=60,
            unique_physical_specimen_count=30,
            class_distribution={c: 10 for c in m_gen3.class_names},
            evaluation_metrics={"accuracy": 0.97, "macro_f1": 0.97},
            promotion_decision={"promoted": True, "decision_code": "PROMOTED"},
        )
        publish_promoted_model(
            model_repo=model_repo,
            model_path=gen3_path,
            meta_path=gen3_meta,
            generation=3,
            registry_path=reg_path,
            role=CredentialRole.MODEL_PUBLICATION,
            api_client=staging,
        )
        # First download is model_registry.json; corrupt the .npz download by flipping corrupt flag on 2nd call
        orig_dl = staging.download_file
        dl_seen = {"n": 0}

        def corrupt_npz_only(*, repo_id, repo_type, filename):
            dl_seen["n"] += 1
            if filename.endswith(".npz"):
                staging.corrupt_next_download = True
            return orig_dl(repo_id=repo_id, repo_type=repo_type, filename=filename)

        staging.download_file = corrupt_npz_only  # type: ignore[method-assign]
        res3 = mgr.load_active_model(pull_from_hf=True, api_client=staging)
        assert res3.ok is True
        assert res3.source == "release_current"
        assert res3.version_id == res1.version_id  # Known-good Gen 2 retained fail-closed!


# ---------------------------------------------------------------------------
# Section 2: Incremental Synchronisation Integrity (20 -> 200)
# ---------------------------------------------------------------------------


class TestIncrementalSyncReconciliation:
    def test_same_filename_updated_shift_20_to_200_reconciles_all_200_zero_dups_zero_missing(self, tmp_path: Path):
        """Updated shift zip with the SAME remote/local filename is NEVER skipped (20 -> 200 episodes)."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        model_repo = "org/paxini-factory-model"
        bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_glove_01"
        shift_dir = tmp_path / "worker_shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_01")

        # 1. Worker records 20 eligible episodes in the shift.
        first_20 = _record_n_eligible_episodes(rec, start_idx=0, count=20, shift_tag="SH1")
        assert len(first_20) == 20

        # 2. Worker synchronises the shift (remote path: shifts/<day>/20261225_glove_01.zip).
        push1 = push_shift_dataset(
            shift_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            shift_id=shift_id,
            mode="worker_batch",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert push1["uploaded"] is True
        assert push1["episode_count"] == 20

        # 3. Cloud trainer downloads and ingests the shift (discovers 20 episodes).
        inbox_dir = tmp_path / "cloud_inbox"
        unpack_dir = tmp_path / "cloud_unpacked"
        pull1 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox_dir,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert len(pull1["shift_zips"]) == 1
        assert pull1["reconciled_count"] == 1
        unpacked1 = unpack_shift_archives(pull1["shift_zips"], unpack_dir)
        merged1_zip = tmp_path / "merged_20.zip"
        compat_200 = _scoped_compat_for_batches(200, evidence="test_same_filename_20_to_200")
        m1 = merge_and_export_colab_bundle(unpacked1, merged1_zip, worker_compatibility=compat_200)
        assert m1["total_episodes"] == 20
        assert m1["skipped_duplicates"] == 0

        # 4. Worker records ANOTHER 180 eligible episodes in the SAME shift (total 200).
        next_180 = _record_n_eligible_episodes(rec, start_idx=20, count=180, shift_tag="SH1")
        assert len(next_180) == 180
        expected_ids = {f"SH1_ep_{k:04d}" for k in range(200)}
        expected_hashes = {
            str(e["raw_tactile_measurements"]["content_sha256"]) for e in (first_20 + next_180)
        }
        assert len(expected_hashes) == 200

        # 5. Worker synchronises the updated shift under the EXACT same remote filename!
        push2 = push_shift_dataset(
            shift_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            shift_id=shift_id,
            mode="worker_batch",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert push2["uploaded"] is True
        assert push2["episode_count"] == 200
        assert push2["remote_path"] == push1["remote_path"]
        assert push2["zip_sha256"] != push1["zip_sha256"]

        # 6. Cloud trainer pulls & ingests again — MUST detect & reconcile updated archive (never skip)!
        pull2 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox_dir,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert len(pull2["shift_zips"]) == 1
        assert pull2["reconciled_count"] == 1
        assert len(pull2["updated_shifts"]) == 1

        unpacked2 = unpack_shift_archives(pull2["shift_zips"], unpack_dir)
        merged2_zip = tmp_path / "merged_200.zip"
        m2 = merge_and_export_colab_bundle(unpacked2, merged2_zip, worker_compatibility=compat_200)

        # Assertions: ALL 200 eligible episodes present, ZERO duplicates, ZERO missing!
        assert m2["total_episodes"] == 200
        assert m2["skipped_duplicates"] == 0
        assert m2["skipped_unverified"] == 0
        with zipfile.ZipFile(merged2_zip, "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
            eps = man["episodes"]
            assert len(eps) == 200
            actual_src_ids = [ep["source_episode_id"] for ep in eps]
            actual_hashes = [ep["content_sha256"] for ep in eps]
            assert len(actual_src_ids) == len(set(actual_src_ids)) == 200
            assert len(actual_hashes) == len(set(actual_hashes)) == 200
            assert set(actual_src_ids) == expected_ids
            assert set(actual_hashes) == expected_hashes

    def test_incremental_sync_manager_20_to_200_zero_dups_and_idempotent_reupload_skips_retraining(
        self, tmp_path: Path
    ):
        """IncrementalSyncManager (20 -> 200) converges cleanly to 200 with zero dups; identical re-upload -> SKIPPED_DUPLICATE."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        model_repo = "org/paxini-factory-model"
        bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_glove_02"
        shift_dir = tmp_path / "worker_shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_02")
        sync_mgr = IncrementalSyncManager(
            tmp_path / "sync_queue",
            dataset_repo=dataset_repo,
            worker_id="glove_02",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )

        # 1-2. Record 20 episodes & sync via IncrementalSyncManager
        _record_n_eligible_episodes(rec, start_idx=0, count=20, shift_tag="SH2")
        enq1 = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, mode="worker_batch", day_tag="2026-12-25")
        assert enq1["enqueued"] is True
        assert enq1["episode_count"] == 20
        fl1 = sync_mgr.flush()
        assert len(fl1["synced"]) == 1

        # Identical re-enqueue immediately prevented as duplicate
        enq_dup = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, mode="worker_batch", day_tag="2026-12-25")
        assert enq_dup["enqueued"] is False
        assert enq_dup["duplicate"] is True

        # 3. Cloud training run #1 discovers 20 episodes
        state_dir = tmp_path / "cloud_state"
        inbox_dir = tmp_path / "cloud_inbox"
        prod_model = tmp_path / "cloud_models" / "paper_bag_tacnet.npz"
        compat_inc = _scoped_compat_for_batches(200, evidence="test_incremental_sync_20_to_200")
        train1 = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_inc,
        )
        assert train1["skipped_duplicate"] is False
        assert train1["merge_summary"]["total_episodes"] == 20

        # Identical re-run with no new data -> SKIPPED_DUPLICATE (no unnecessary retraining!)
        train1_dup = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_inc,
        )
        assert train1_dup["skipped_duplicate"] is True
        assert train1_dup["decision_code"] == "SKIPPED_DUPLICATE"

        # 4-5. Record another 180 episodes (total 200) & sync updated shift
        _record_n_eligible_episodes(rec, start_idx=20, count=180, shift_tag="SH2")
        enq2 = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, mode="worker_batch", day_tag="2026-12-25")
        assert enq2["enqueued"] is True
        assert enq2["episode_count"] == 200
        fl2 = sync_mgr.flush()
        assert len(fl2["synced"]) == 1

        # 6. Cloud training run #2 pulls BOTH versioned archives, deduplicates the 20 overlapping
        # episodes cleanly, and ingests ALL 200 unique episodes (zero dups, zero missing)!
        train2 = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_inc,
        )
        assert train2["skipped_duplicate"] is False
        assert train2["merge_summary"]["total_episodes"] == 200
        assert train2["merge_summary"]["skipped_duplicates"] == 20
        assert (train2["train_episodes"] + train2["val_episodes"] + train2["test_episodes"]) == 200

        # Identical re-upload via push_shift_dataset (same 200 episodes) -> MUST still return SKIPPED_DUPLICATE!
        push_dup = push_shift_dataset(
            shift_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_02",
            shift_id=f"{shift_id}_reupload",
            mode="worker_batch",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert push_dup["uploaded"] is True
        train2_dup = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_inc,
        )
        assert train2_dup["skipped_duplicate"] is True
        assert train2_dup["decision_code"] == "SKIPPED_DUPLICATE"

    def test_interrupted_upload_and_download_recover_safely_to_all_200(self, tmp_path: Path):
        """Simulated crash mid-upload and mid-download leaves zero corrupt state and converges to all 200 on retry."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        model_repo = "org/paxini-factory-model"
        bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_glove_03"
        shift_dir = tmp_path / "worker_shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_03")
        queue_dir = tmp_path / "sync_queue"
        sync_mgr = IncrementalSyncManager(
            queue_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_03",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
            base_backoff_s=0.01,
        )

        # Initial 20 episodes synced and pulled cleanly
        _record_n_eligible_episodes(rec, start_idx=0, count=20, shift_tag="SH3")
        sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")
        assert len(sync_mgr.flush()["synced"]) == 1

        inbox_dir = tmp_path / "cloud_inbox"
        unpack_dir = tmp_path / "cloud_unpacked"
        pull1 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox_dir,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        compat_int = _scoped_compat_for_batches(200, evidence="test_interrupted_upload_download_200")
        m1 = merge_and_export_colab_bundle(
            unpack_shift_archives(pull1["shift_zips"], unpack_dir),
            tmp_path / "m20.zip",
            worker_compatibility=compat_int,
        )
        assert m1["total_episodes"] == 20

        # Record 180 more episodes -> total 200
        _record_n_eligible_episodes(rec, start_idx=20, count=180, shift_tag="SH3")
        enq2 = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")
        assert enq2["enqueued"] is True

        # 1. Simulate crash mid-upload
        staging.interrupt_next_upload = True
        fl_fail = sync_mgr.flush(respect_backoff=False)
        assert len(fl_fail["failed"]) == 1
        assert fl_fail["pending_count"] == 1

        # Simulate hard process crash leaving status='uploading' in sync_queue.json -> reload recovers cleanly
        q_raw = json.loads((queue_dir / "sync_queue.json").read_text(encoding="utf-8"))
        for e in q_raw["entries"]:
            if e["item_id"] == enq2["item_id"]:
                e["status"] = "uploading"
        (queue_dir / "sync_queue.json").write_text(json.dumps(q_raw, indent=2), encoding="utf-8")

        recovered_mgr = IncrementalSyncManager(
            queue_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_03",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        rec_entry = [e for e in recovered_mgr.entries() if e.item_id == enq2["item_id"]][0]
        assert rec_entry.status == "pending"
        fl_ok = recovered_mgr.flush(respect_backoff=False)
        assert fl_ok["synced"] == [enq2["item_id"]]

        # 2. Simulate crash mid-download -> raises IOError, leaves zero .part files and zero corrupt zips
        staging.interrupt_next_download = True
        with pytest.raises(IOError, match="interrupted download"):
            pull_all_shifts(
                dataset_repo=dataset_repo,
                inbox_dir=inbox_dir,
                include_seed=False,
                role=CredentialRole.CENTRAL_TRAINING,
                api_client=staging,
            )
        assert list((inbox_dir / "shifts").glob("*.part*")) == []
        # Previous 20-episode local archive remains completely valid!
        for z in (inbox_dir / "shifts").glob("*.zip"):
            assert zipfile.is_zipfile(z)

        # 3. Simulate corrupted download -> raises IntegrityCheckError, leaves zero corrupt zips
        staging.corrupt_next_download = True
        with pytest.raises(IntegrityCheckError):
            pull_all_shifts(
                dataset_repo=dataset_repo,
                inbox_dir=inbox_dir,
                include_seed=False,
                role=CredentialRole.CENTRAL_TRAINING,
                api_client=staging,
            )
        assert list((inbox_dir / "shifts").glob("*.part*")) == []

        # 4. Retry download -> converges cleanly to ALL 200 episodes with zero duplicates and zero missing!
        pull_retry = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox_dir,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert len(pull_retry["shift_zips"]) == 2
        m_final = merge_and_export_colab_bundle(
            unpack_shift_archives(pull_retry["shift_zips"], unpack_dir),
            tmp_path / "m200.zip",
            worker_compatibility=compat_int,
        )
        assert m_final["total_episodes"] == 200
        assert m_final["skipped_duplicates"] == 20
        assert m_final["skipped_unverified"] == 0


# ---------------------------------------------------------------------------
# Section 3: Ground-Truth Correction & Undo Propagation Integrity
# ---------------------------------------------------------------------------


class TestGroundTruthCorrectionAndUndoIntegrity:
    def test_undo_before_sync_excluded_from_cloud_training_and_audit_preserved(self, tmp_path: Path):
        """Undo BEFORE sync -> excluded from cloud training, raw .npz preserved, corrections.jsonl synced."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        bootstrap_private_repos(
            model_repo="org/paxini-factory-model",
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_undo_before"
        shift_dir = tmp_path / "shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_01")
        _record_n_eligible_episodes(rec, start_idx=0, count=6, shift_tag="UB")

        # Undo ep 2 BEFORE sync
        undo_res = undo_recorded_episode(shift_dir, "UB_ep_0002", actor="worker_01", reason="dropped_loaf")
        assert undo_res["audit"]["action"] == "undo"
        assert undo_res["audit"]["episode_id"] == "UB_ep_0002"
        assert undo_res["audit"]["old_label"] == "fresh_soft_bun"
        assert undo_res["audit"]["new_label"] is None
        # Raw tactile .npz is NEVER deleted!
        assert (shift_dir / "episodes" / "UB_ep_0002.npz").exists()
        assert (shift_dir / CORRECTIONS_FILENAME).exists()

        # Sync -> Cloud pull -> Merge
        push_shift_dataset(
            shift_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            shift_id=shift_id,
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        pulled = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=tmp_path / "inbox",
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        merged_zip = tmp_path / "merged.zip"
        summary = merge_and_export_colab_bundle(
            unpack_shift_archives(pulled["shift_zips"], tmp_path / "unpacked"),
            merged_zip,
            worker_compatibility=_scoped_compat_for_batches(6, evidence="test_undo_before_sync"),
        )
        assert summary["total_episodes"] == 5
        assert summary["skipped_unverified"] == 1
        assert summary["correction_audit_count"] == 1
        with zipfile.ZipFile(merged_zip, "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
            src_ids = {ep["source_episode_id"] for ep in man["episodes"]}
            assert "UB_ep_0002" not in src_ids
            assert len(src_ids) == 5
            audit_lines = [json.loads(ln) for ln in zf.read(CORRECTIONS_FILENAME).decode("utf-8").splitlines() if ln.strip()]
            assert len(audit_lines) == 1
            assert audit_lines[0]["action"] == "undo"
            assert audit_lines[0]["episode_id"] == "UB_ep_0002"

    def test_undo_after_sync_resyncs_and_excludes_from_cloud_training(self, tmp_path: Path):
        """Undo AFTER sync -> shift re-queued & re-synced -> excluded from cloud training across old & new archives."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        bootstrap_private_repos(
            model_repo="org/paxini-factory-model",
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_undo_after"
        shift_dir = tmp_path / "shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_01")
        _record_n_eligible_episodes(rec, start_idx=0, count=8, shift_tag="UA")

        # Sync via BOTH PendingSyncQueue + IncrementalSyncManager to verify both mutable & versioned archives!
        queue_path = tmp_path / "state" / "pending_queue.json"
        sync_mgr = IncrementalSyncManager(
            tmp_path / "inc_queue",
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")["enqueued"] is True
        assert len(sync_mgr.flush()["synced"]) == 1

        # Cloud pull #1 sees all 8 episodes (including UA_ep_0003)
        inbox = tmp_path / "inbox"
        unpacked_root = tmp_path / "unpacked"
        p1 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        compat_ua = _scoped_compat_for_batches(8, evidence="test_undo_after_sync")
        m1 = merge_and_export_colab_bundle(
            unpack_shift_archives(p1["shift_zips"], unpacked_root),
            tmp_path / "m1.zip",
            worker_compatibility=compat_ua,
        )
        assert m1["total_episodes"] == 8

        # Undo UA_ep_0003 AFTER sync (automatically marks PendingSyncQueue dirty!)
        undo_res = undo_recorded_episode(
            shift_dir,
            "UA_ep_0003",
            actor="worker_01",
            reason="wrong_tray",
            sync_queue_path=queue_path,
            shift_id=shift_id,
            shift_dir=shift_dir,
        )
        assert undo_res["requeued_for_sync"] is True
        assert PendingSyncQueue(queue_path).total() == 1
        assert (shift_dir / "episodes" / "UA_ep_0003.npz").exists()  # raw recording preserved

        # Re-sync updated shift via IncrementalSyncManager (MUST NOT be treated as duplicate!)
        enq_undo = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")
        assert enq_undo["enqueued"] is True
        assert enq_undo["duplicate"] is False
        assert len(sync_mgr.flush()["synced"]) == 1

        # Cloud pull #2 now has BOTH the pre-undo archive AND the post-undo archive!
        p2 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert len(p2["shift_zips"]) == 2
        merged2 = tmp_path / "m2.zip"
        m2 = merge_and_export_colab_bundle(
            unpack_shift_archives(p2["shift_zips"], unpacked_root),
            merged2,
            worker_compatibility=compat_ua,
        )
        # UA_ep_0003 MUST be excluded (never resurrected from archive #1!), zero duplicates!
        assert m2["total_episodes"] == 7
        assert m2["skipped_unverified"] == 1
        assert m2["correction_audit_count"] == 1
        with zipfile.ZipFile(merged2, "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
            src_ids = [ep["source_episode_id"] for ep in man["episodes"]]
            assert "UA_ep_0003" not in src_ids
            assert len(src_ids) == len(set(src_ids)) == 7

    def test_supervisor_correction_before_sync_uses_corrected_label_only_and_preserves_audit(self, tmp_path: Path):
        """Supervisor correction BEFORE sync (via API & CLI) -> corrected label only, old label absent, audit intact."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        bootstrap_private_repos(
            model_repo="org/paxini-factory-model",
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_corr_before"
        shift_dir = tmp_path / "shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_01")
        # Record 4 episodes all initially labelled fresh_soft_bun
        _record_n_eligible_episodes(rec, start_idx=0, count=4, shift_tag="CB", classes=("fresh_soft_bun",))

        # Correct CB_ep_0001 via Python API and CB_ep_0002 via CLI `correct-label` BEFORE sync
        c1 = correct_episode_label(
            shift_dir,
            "CB_ep_0001",
            "stale_baguette",
            supervisor_id="sup_alice",
            reason="lab_moisture_test_failed",
        )
        assert c1["audit"]["action"] == "correct_label"
        assert c1["audit"]["old_label"] == "fresh_soft_bun"
        assert c1["audit"]["new_label"] == "stale_baguette"
        assert c1["audit"]["supervisor_id"] == "sup_alice"

        parser = build_parser()
        args = parser.parse_args(
            [
                "correct-label",
                "--dataset-dir",
                str(shift_dir),
                "--episode-id",
                "CB_ep_0002",
                "--new-label",
                "stale_baguette",
                "--supervisor-id",
                "sup_bob",
                "--reason",
                "crust_audit",
            ]
        )
        args.func(args)

        # Raw .npz untouched; audit log has both entries
        assert (shift_dir / "episodes" / "CB_ep_0001.npz").exists()
        assert (shift_dir / "episodes" / "CB_ep_0002.npz").exists()
        audit = load_correction_audit(shift_dir)
        assert len(audit) == 2
        assert [a["episode_id"] for a in audit] == ["CB_ep_0001", "CB_ep_0002"]

        # Sync -> Cloud pull -> Merged training dataset
        push_shift_dataset(
            shift_dir,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            shift_id=shift_id,
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        pulled = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=tmp_path / "inbox",
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        merged_zip = tmp_path / "merged_cb.zip"
        summary = merge_and_export_colab_bundle(
            unpack_shift_archives(pulled["shift_zips"], tmp_path / "unpacked"),
            merged_zip,
            worker_compatibility=_scoped_compat_for_batches(4, evidence="test_supervisor_corr_before_sync"),
        )
        assert summary["total_episodes"] == 4
        assert summary["skipped_duplicates"] == 0
        assert summary["class_counts"] == {"fresh_soft_bun": 2, "stale_baguette": 2}
        assert summary["correction_count"] == 2
        assert summary["correction_audit_count"] == 2

        with zipfile.ZipFile(merged_zip, "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
            by_src = {ep["source_episode_id"]: ep for ep in man["episodes"]}
            assert len(man["episodes"]) == 4
            assert by_src["CB_ep_0001"]["object_label"] == "stale_baguette"
            assert by_src["CB_ep_0001"]["sample_weight"] == 2.0
            assert by_src["CB_ep_0002"]["object_label"] == "stale_baguette"
            assert by_src["CB_ep_0002"]["sample_weight"] == 2.0
            assert by_src["CB_ep_0000"]["object_label"] == "fresh_soft_bun"
            assert by_src["CB_ep_0003"]["object_label"] == "fresh_soft_bun"
            audit_in_zip = [
                json.loads(ln)
                for ln in zf.read(CORRECTIONS_FILENAME).decode("utf-8").splitlines()
                if ln.strip()
            ]
            assert len(audit_in_zip) == 2

    def test_supervisor_correction_after_sync_reconciles_and_retrains_with_corrected_label_only(self, tmp_path: Path):
        """Supervisor correction AFTER sync -> re-syncs -> cloud reconciles & retrains with corrected label only (zero dups)."""
        staging = LocalStagingHFBackend(tmp_path / "staging")
        dataset_repo = "org/paxini-factory-shifts"
        model_repo = "org/paxini-factory-model"
        bootstrap_private_repos(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )

        shift_id = "20261225_corr_after"
        shift_dir = tmp_path / "shifts" / shift_id
        rec = VisuoTactileDatasetRecorder(shift_dir, finger_names=FINGERS_2, device_id="glove_01")
        # 20 episodes: even indices = fresh_soft_bun (10), odd indices = stale_baguette (10)
        _record_n_eligible_episodes(rec, start_idx=0, count=20, shift_tag="CA")

        sync_mgr = IncrementalSyncManager(
            tmp_path / "inc_queue",
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            role=CredentialRole.WORKER_UPLOAD,
            api_client=staging,
        )
        assert sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")["enqueued"] is True
        assert len(sync_mgr.flush()["synced"]) == 1

        # Also sync via Worker Mode's PendingSyncQueue + push_shift_dataset path
        pending_q = PendingSyncQueue(tmp_path / "state" / "worker_sync_queue.json")
        sync_tracker = SyncStatusTracker(enabled=True)
        pending_q.add(shift_id, shift_dir, 20)
        sync_tracker.mark_new_data(20)
        assert _flush_pending_sync_queue(
            sync_queue=pending_q,
            sync=sync_tracker,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            extra_files=[],
            token="worker_upload_token_1234",
            push_fn=lambda q_dir, **kw: push_shift_dataset(
                q_dir, role=CredentialRole.WORKER_UPLOAD, api_client=staging, **kw
            ),
        )
        assert pending_q.total() == 0

        # Cloud training run #1 (pre-correction: 10 fresh, 10 stale)
        state_dir = tmp_path / "cloud_state"
        inbox_dir = tmp_path / "cloud_inbox"
        prod_model = tmp_path / "cloud_models" / "paper_bag_tacnet.npz"
        compat_ca = _scoped_compat_for_batches(20, evidence="test_supervisor_corr_after_sync")
        t1 = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_ca,
        )
        assert t1["skipped_duplicate"] is False
        assert t1["merge_summary"]["total_episodes"] == 20
        assert t1["merge_summary"]["class_counts"] == {"fresh_soft_bun": 10, "stale_baguette": 10}

        # Pick a training episode (not in protected benchmark) to correct AFTER sync!
        with zipfile.ZipFile(state_dir / "factory_merged_latest.zip", "r") as zf:
            m_before = json.loads(zf.read("merged_manifest.json"))
        target_ep = next(
            ep["source_episode_id"]
            for ep in m_before["episodes"]
            if ep["split"] == "train" and ep["object_label"] == "fresh_soft_bun"
        )

        # Supervisor corrects target_ep from fresh_soft_bun -> stale_baguette AFTER sync
        corr_res = correct_episode_label(
            shift_dir,
            target_ep,
            "stale_baguette",
            supervisor_id="sup_charlie",
            reason="post_sync_qa_reinspection",
            sync_queue_path=tmp_path / "state" / "worker_sync_queue.json",
            shift_id=shift_id,
            shift_dir=shift_dir,
        )
        assert corr_res["requeued_for_sync"] is True
        assert corr_res["audit"]["old_label"] == "fresh_soft_bun"
        assert corr_res["audit"]["new_label"] == "stale_baguette"
        assert (shift_dir / "episodes" / f"{target_ep}.npz").exists()

        # Re-sync BOTH via IncrementalSyncManager AND PendingSyncQueue (same-filename overwrite)
        enq_corr = sync_mgr.enqueue_shift_batch(shift_dir, shift_id=shift_id, day_tag="2026-12-25")
        assert enq_corr["enqueued"] is True
        assert enq_corr["duplicate"] is False
        assert len(sync_mgr.flush()["synced"]) == 1

        reloaded_q = PendingSyncQueue(tmp_path / "state" / "worker_sync_queue.json")
        assert reloaded_q.total() == 1
        assert _flush_pending_sync_queue(
            sync_queue=reloaded_q,
            sync=sync_tracker,
            dataset_repo=dataset_repo,
            worker_id="glove_01",
            extra_files=[],
            token="worker_upload_token_1234",
            push_fn=lambda q_dir, **kw: push_shift_dataset(
                q_dir, role=CredentialRole.WORKER_UPLOAD, api_client=staging, **kw
            ),
        )
        assert reloaded_q.total() == 0

        # Cloud training run #2 pulls updated archive + new versioned archive ->
        # MUST NOT skip as duplicate, MUST reconcile to corrected label ONLY, ZERO duplicates, audit preserved!
        t2 = run_continuous_training(
            prod_model_path=prod_model,
            state_dir=state_dir,
            inbox_dir=inbox_dir,
            archive_dir=tmp_path / "cloud_models" / "archive",
            evolution_log_path=tmp_path / "cloud_models" / "evolution_log.json",
            report_md_path=tmp_path / "cloud_models" / "FACTORY_REPORT.md",
            prefer_torch=False,
            min_eval_episodes=2,
            min_eval_specimens=2,
            min_per_class_recall=0.0,
            pull_hf=True,
            push_hf=False,
            dataset_repo=dataset_repo,
            model_repo=model_repo,
            api_client=staging,
            enforce_group_dimensions=("physical_specimen_id",),
            worker_compatibility=compat_ca,
        )
        assert t2["skipped_duplicate"] is False
        assert t2["merge_summary"]["total_episodes"] == 20
        assert t2["merge_summary"]["class_counts"] == {"fresh_soft_bun": 9, "stale_baguette": 11}
        assert t2["merge_summary"]["correction_audit_count"] == 1

        with zipfile.ZipFile(state_dir / "factory_merged_latest.zip", "r") as zf:
            m_after = json.loads(zf.read("merged_manifest.json"))
            matches = [ep for ep in m_after["episodes"] if ep["source_episode_id"] == target_ep]
            assert len(matches) == 1  # NEVER both old and new labels!
            assert matches[0]["object_label"] == "stale_baguette"
            assert matches[0]["was_correction"] is True
            assert matches[0]["sample_weight"] == 2.0
            audit_lines = [
                json.loads(ln)
                for ln in zf.read(CORRECTIONS_FILENAME).decode("utf-8").splitlines()
                if ln.strip()
            ]
            assert len(audit_lines) == 1
            assert audit_lines[0]["episode_id"] == target_ep
            assert audit_lines[0]["old_label"] == "fresh_soft_bun"
            assert audit_lines[0]["new_label"] == "stale_baguette"
            assert audit_lines[0]["supervisor_id"] == "sup_charlie"

    def test_mark_episode_and_correction_fail_closed_on_meta_errors_and_forbid_model_prediction(self, tmp_path: Path):
        """Local dataset updates fail closed on missing/corrupt _meta.json and forbid model_prediction as GT."""
        ds_dir = tmp_path / "fail_closed_ds"
        rec = VisuoTactileDatasetRecorder(ds_dir, finger_names=FINGERS_2, device_id="glove_01")
        _record_n_eligible_episodes(rec, start_idx=0, count=2, shift_tag="FC")

        # 1. Model prediction as ground truth source is strictly rejected
        with pytest.raises(ValueError, match="model predictions must NEVER"):
            rec.correct_episode_label(
                "FC_ep_0000",
                "stale_baguette",
                supervisor_id="sup_01",
                ground_truth_source="model_prediction",
            )

        # 2. Corrupt _meta.json MUST raise (never silently ignored) and leave manifest unchanged!
        manifest_before = (ds_dir / "manifest.json").read_text(encoding="utf-8")
        meta0 = ds_dir / "episodes" / "FC_ep_0000_meta.json"
        meta0.write_text("{corrupt json", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            rec.mark_episode("FC_ep_0000", ground_truth_status="undone")
        with pytest.raises(json.JSONDecodeError):
            rec.correct_episode_label("FC_ep_0000", "stale_baguette", supervisor_id="sup_01")
        assert (ds_dir / "manifest.json").read_text(encoding="utf-8") == manifest_before

        # 3. Missing _meta.json MUST fail closed with FileNotFoundError!
        meta1 = ds_dir / "episodes" / "FC_ep_0001_meta.json"
        meta1.unlink()
        with pytest.raises(FileNotFoundError):
            rec.undo_episode("FC_ep_0001", actor="worker_01", reason="test")
        assert (ds_dir / "manifest.json").read_text(encoding="utf-8") == manifest_before

        # 4. Worker Mode _handle_shift_correction helper marks PendingSyncQueue dirty cleanly
        shift_dir = tmp_path / "worker_shift_corr"
        sink = WorkerDatasetSink(shift_dir, device_id="glove_01")
        session = BatchCollectionSession(tmp_path / "batch_corr", worker_id="glove_01")
        ctrl = WorkerModeController(session, audio=AudioFeedback(enabled=False), episode_sink=sink)
        dt = 1.0 / 91.0
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-99|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 2.2, 12), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        ep_ref = session.episodes()[0].data_ref
        assert ep_ref is not None
        pq = PendingSyncQueue(tmp_path / "pq.json")
        st = SyncStatusTracker(enabled=True)
        res = _handle_shift_correction(
            ep_ref,
            "verified_stale",
            supervisor_id="sup_dana",
            reason="tray_swap",
            sink=sink,
            sync_queue=pq,
            sync=st,
        )
        assert res["audit"]["action"] == "correct_label"
        assert pq.total() == 1
        assert st.status == "queued_offline"


# ---------------------------------------------------------------------------
# Repair Cycle 1: Independent Review Findings & Clean Nits Regression Tests
# ---------------------------------------------------------------------------


class TestRepairCycle1ReviewFixes:
    def test_worker_undo_fails_closed_on_corrupt_or_missing_meta_without_session_divergence(
        self, tmp_path: Path
    ):
        """Blocking Finding 1a: corrupt or missing _meta.json refuses WorkerModeController.undo() before session mutates."""
        shift_dir = tmp_path / "shift_undo_guard"
        sink = WorkerDatasetSink(shift_dir, device_id="glove_01")
        session = BatchCollectionSession(tmp_path / "batch_guard", worker_id="glove_01")
        ctrl = WorkerModeController(
            session,
            audio=AudioFeedback(enabled=False),
            episode_sink=sink,
            on_undo=sink.mark_undone,
            validate_undo=sink.validate_undo,
        )
        dt = 1.0 / 91.0
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-55|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 2.2, 12), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

        assert session.progress().accepted == 1
        ep_npz = Path(session.episodes()[0].data_ref)
        meta_path = ep_npz.with_name(f"{ep_npz.stem}_meta.json")
        manifest_path = WorkerDatasetSink._dataset_root_for_npz(ep_npz) / "manifest.json"
        manifest_before = manifest_path.read_text(encoding="utf-8")

        # 1. Corrupt _meta.json -> undo MUST fail closed before committing to session journal
        meta_path.write_text("{corrupt json", encoding="utf-8")
        assert ctrl.undo(now=t) is None
        assert ctrl.feedback_key == "undo_failed"
        assert session.progress().accepted == 1
        assert session.episodes()[0].status == "accepted"
        assert manifest_path.read_text(encoding="utf-8") == manifest_before

        # 2. Missing _meta.json -> undo MUST also fail closed without session divergence
        meta_path.unlink()
        assert ctrl.undo(now=t) is None
        assert ctrl.feedback_key == "undo_failed"
        assert session.progress().accepted == 1
        assert session.episodes()[0].status == "accepted"
        assert manifest_path.read_text(encoding="utf-8") == manifest_before

        # 3. Invalid UTF-8 bytes in _meta.json -> UnicodeDecodeError wraps cleanly into RuntimeError
        meta_path.write_bytes(b"\xff\xfe\xfd")
        with pytest.raises(RuntimeError, match="unreadable or corrupt"):
            sink.validate_undo(session.episodes()[0])
        assert ctrl.undo(now=t) is None
        assert session.progress().accepted == 1

    def test_merge_bundle_fails_closed_on_corrupt_or_missing_meta_json(self, tmp_path: Path):
        """Blocking Finding 1b: corrupt or missing _meta.json (with OR without manifest.json) is NEVER silently treated as GOLD."""
        ds_dir = tmp_path / "corrupt_meta_ds"
        rec = VisuoTactileDatasetRecorder(ds_dir, finger_names=FINGERS_2, device_id="glove_01")
        _record_n_eligible_episodes(rec, start_idx=0, count=3, shift_tag="CM")

        # Corrupt ep 0 _meta.json, delete ep 1 _meta.json, keep ep 2 healthy
        (ds_dir / "episodes" / "CM_ep_0000_meta.json").write_text("{broken_json", encoding="utf-8")
        (ds_dir / "episodes" / "CM_ep_0001_meta.json").unlink()

        merged_zip = tmp_path / "merged_cm.zip"
        summary = merge_and_export_colab_bundle(
            [ds_dir],
            merged_zip,
            worker_compatibility=_scoped_compat_for_batches(3, evidence="test_corrupt_meta_fail_closed"),
        )
        assert summary["total_episodes"] == 1
        assert summary["skipped_unverified"] == 2
        with zipfile.ZipFile(merged_zip, "r") as zf:
            man = json.loads(zf.read("merged_manifest.json"))
            assert [ep["source_episode_id"] for ep in man["episodes"]] == ["CM_ep_0002"]

        # Manifest-absent fallback scan: orphan .npz without _meta.json MUST fail closed (never default to GOLD!)
        orphan_dir = tmp_path / "manifest_absent_orphan_ds"
        rec_orphan = VisuoTactileDatasetRecorder(orphan_dir, finger_names=FINGERS_2, device_id="glove_01")
        _record_n_eligible_episodes(rec_orphan, start_idx=50, count=1, shift_tag="ORPH")
        (orphan_dir / "manifest.json").unlink()
        (orphan_dir / "episodes" / "ORPH_ep_0050_meta.json").unlink()
        orphan_merged = tmp_path / "merged_orphan.zip"
        orphan_summary = merge_and_export_colab_bundle([orphan_dir], orphan_merged)
        assert orphan_summary["total_episodes"] == 0
        assert orphan_summary["skipped_unverified"] == 1

    def test_qc_rejected_pinches_never_accepted_and_never_train_tier1_online_worker(self, tmp_path: Path):
        """Blocking Finding 2: QC-rejected pinches (0.55N, 5.0s, or QC-quarantined duplicate) are not accepted & never train Tier-1."""
        shift_dir = tmp_path / "shift_qc_gate"
        sink = WorkerDatasetSink(shift_dir, device_id="glove_01", run_qc=True)
        session = BatchCollectionSession(tmp_path / "batch_qc_gate", worker_id="glove_01")
        backbone = _make_condition_backbone_from_gen3()
        adapter = OnlineRecursiveAdapter(backbone)
        online_worker = AsyncOnlineLearningWorker(adapter, state_path=tmp_path / "state" / "online.npz")

        try:
            ctrl = WorkerModeController(
                session,
                audio=AudioFeedback(enabled=False),
                episode_sink=sink,
                online_worker=online_worker,
            )
            dt = 1.0 / 91.0
            t = 0.0
            ctrl.on_glove_connected(FINGERS_2, now=t)
            for _ in range(int(2.4 / dt)):
                t += dt
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
            ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-66|COND=verified_fresh|TARGET=5", now=t)
            for _ in range(int(2.0 / dt)):
                t += dt
                ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

            def _do_pinch(peak_n: float, hold_s: float, z_lsb: int) -> None:
                nonlocal t
                for _ in range(int(hold_s / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, peak_n, z_lsb), t)
                for _ in range(int(0.4 / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
                for _ in range(int(2.0 / dt)):
                    t += dt
                    ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)

            # 1. 0.55 N pinch (< QCConfig.min_peak_fz_n=0.60 N) -> rejected, zero Tier-1 updates
            _do_pinch(peak_n=0.55, hold_s=0.5, z_lsb=6)
            assert online_worker.flush(timeout=5.0)
            assert session.progress().accepted == 0
            assert session.progress().rejected == 1
            assert adapter.online_updates == 0

            # 2. 5.0 s pinch (> QCConfig.max_contact_duration_s=4.5 s) -> rejected, zero Tier-1 updates
            _do_pinch(peak_n=2.0, hold_s=5.0, z_lsb=10)
            assert online_worker.flush(timeout=5.0)
            assert session.progress().accepted == 0
            assert session.progress().rejected == 2
            assert adapter.online_updates == 0

            # 3. Genuine valid pinch -> accepted (1) and trains Tier-1 once (1)
            _do_pinch(peak_n=2.2, hold_s=0.5, z_lsb=12)
            assert online_worker.flush(timeout=5.0)
            assert session.progress().accepted == 1
            assert session.progress().rejected == 2
            assert adapter.online_updates == 1

            # 4. Exact duplicate pinch -> passes assess_pinch_quality, quarantined by evaluate_episode_qc
            # as REJECTED (duplicate_recordings) -> MUST NOT count as accepted & MUST NOT train Tier-1!
            _do_pinch(peak_n=2.2, hold_s=0.5, z_lsb=12)
            assert online_worker.flush(timeout=5.0)
            assert sink.last_qc_status == "REJECTED"
            assert sink.last_qc_training_eligible is False
            assert session.progress().accepted == 1
            assert session.progress().rejected == 3
            assert adapter.online_updates == 1
        finally:
            online_worker.close(timeout=3.0)

    def test_clean_nits_object_label_orphan_prune_and_unpack_stem_disambiguation(self, tmp_path: Path):
        """Clean Nits 1-3: ground-truth object_label on run_qc=False, pull_all_shifts orphan prune, unpack stem disambiguation."""
        from paxini_grip.hf_sync import pack_shift_archive

        # Nit 1: WorkerDatasetSink(run_qc=False) uses ground_truth_label as object_label
        shift_dir = tmp_path / "nit1_shift"
        sink = WorkerDatasetSink(shift_dir, device_id="glove_01", run_qc=False)
        session = BatchCollectionSession(tmp_path / "nit1_batch", worker_id="glove_01")
        ctrl = WorkerModeController(session, audio=AudioFeedback(enabled=False), episode_sink=sink)
        dt = 1.0 / 91.0
        t = 0.0
        ctrl.on_glove_connected(FINGERS_2, now=t)
        for _ in range(int(2.4 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-77|COND=verified_fresh|TARGET=5", now=t)
        for _ in range(int(2.0 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 2.2, 12), t)
        for _ in range(int(0.5 / dt)):
            t += dt
            ctrl.process_frame(_make_hw_frame(t, 0.0, 0), t)
        ep_npz = Path(session.episodes()[0].data_ref)
        saved_meta = json.loads(ep_npz.with_name(f"{ep_npz.stem}_meta.json").read_text(encoding="utf-8"))
        assert saved_meta["object_label"] == "verified_fresh"
        assert saved_meta["product_identity"] == "white_sandwich_bread"

        # Nit 2: pull_all_shifts prunes orphaned unprefixed zip when cross-day basename collision arises
        staging = LocalStagingHFBackend(tmp_path / "nit2_staging")
        dataset_repo = "org/paxini-factory-shifts"
        bootstrap_private_repos(
            model_repo="org/paxini-factory-model",
            dataset_repo=dataset_repo,
            seed_model_path=None,
            seed_dataset_zip=None,
            role=CredentialRole.ADMIN,
            api_client=staging,
        )
        d1 = tmp_path / "day1_ds"
        d2 = tmp_path / "day2_ds"
        _record_n_eligible_episodes(VisuoTactileDatasetRecorder(d1, finger_names=FINGERS_2), start_idx=0, count=2, shift_tag="D1")
        _record_n_eligible_episodes(VisuoTactileDatasetRecorder(d2, finger_names=FINGERS_2), start_idx=2, count=2, shift_tag="D2")
        z1 = tmp_path / "src_a" / "shift_same.zip"
        z2 = tmp_path / "src_b" / "shift_same.zip"
        pack_shift_archive(d1, z1, worker_id="g1", shift_id="shift_same")
        pack_shift_archive(d2, z2, worker_id="g1", shift_id="shift_same")

        staging.upload_file(
            path_or_fileobj=str(z1),
            path_in_repo="shifts/2026-12-25/shift_same.zip",
            repo_id=dataset_repo,
            repo_type="dataset",
        )
        inbox = tmp_path / "nit2_inbox"
        p1 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert [p.name for p in p1["shift_zips"]] == ["shift_same.zip"]
        assert (inbox / "shifts" / "shift_same.zip").exists()

        # Upload second archive with colliding basename under another day
        staging.upload_file(
            path_or_fileobj=str(z2),
            path_in_repo="shifts/2026-12-26/shift_same.zip",
            repo_id=dataset_repo,
            repo_type="dataset",
        )
        p2 = pull_all_shifts(
            dataset_repo=dataset_repo,
            inbox_dir=inbox,
            include_seed=False,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=staging,
        )
        assert sorted(p.name for p in p2["shift_zips"]) == [
            "2026-12-25__shift_same.zip",
            "2026-12-26__shift_same.zip",
        ]
        # Orphaned unprefixed zip MUST have been pruned!
        assert not (inbox / "shifts" / "shift_same.zip").exists()

        # Nit 3: unpack_shift_archives disambiguates two input zips sharing the same stem from different dirs
        unpacked = unpack_shift_archives([z1, z2], tmp_path / "nit3_unpacked")
        assert len(unpacked) == 2
        assert unpacked[0] != unpacked[1]
        merged_nit3 = merge_and_export_colab_bundle(
            unpacked,
            tmp_path / "nit3_merged.zip",
            worker_compatibility=_scoped_compat_for_batches(4, evidence="test_clean_nits_unpack"),
        )
        assert merged_nit3["total_episodes"] == 4

