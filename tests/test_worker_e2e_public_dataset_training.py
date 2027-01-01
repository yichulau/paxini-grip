"""End-to-end regression tests for Worker Mode -> Public HF Dataset -> Lightsail Sync & Task Training.

Covers:
  1. Real ``WorkerDatasetSink`` recording format (schema v2 orthogonal ``product_identity`` +
     ``freshness``), including recordings saved BEFORE provisioning, worker undo, supervisor
     label correction, and ``recorded_replay`` exclusion.
  2. Public dataset ``YiChuLau/paxini-paper-bag-tactile-91hz`` upload & collision safety:
     - Writes strictly under ``shifts/<date>/<shift_id>.zip`` (never touches baseline
       ``paper_bag_joint_391.zip``, ``data/``, or ``README.md``).
     - Prevents overwriting existing shift archives on collision.
     - Keeps non-allowlisted public dataset repos and public model repos fail-closed.
  3. Tokenless pull on Lightsail (``deploy/paxini_data_sync.py``) with no ``HF_TOKEN``,
     nested ``<fingers>/manifest.json`` parsing, zero baseline double-ingestion, and
     task-scoped trigger evaluation below the legacy 100-specimen threshold.
  4. Scheduled trainer (``deploy/paxini_trainer.py``) and central entry point
     (``scripts/continuous_train.py``):
     - Trains CPU-only ``freshness`` (and ``product_identity`` when >=2 SKUs) candidates
       in strict collection-only mode (``PAXINI_PILOT_COLLECTION_ONLY=1``), never auto-promoting
       or activating any model, and keeping Gen-3 ``paper_bag_tacnet.npz`` SHA-256 unchanged.
     - Handles worker-only datasets (0 legacy eligible episodes) and first-deployment
       ``skipped_unchanged`` / ``SKIPPED_DUPLICATE`` states without crashing or skipping tasks.
     - Reports ``INSUFFICIENT_DATA`` clearly with counts needed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from typing import List, Tuple

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchTask, ProductIdentity, VerifiedCondition
from paxini_grip.hf_sync import (
    DEFAULT_PUBLIC_DATASET_REPO,
    CredentialRole,
    LocalStagingHFBackend,
    RepoPrivacyError,
    pack_shift_archive,
    publish_promoted_model,
    pull_all_shifts,
    push_shift_dataset,
)
from paxini_grip.task_classifiers import TaskScopedClassifier
from paxini_grip.worker_compatibility import (
    WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
    WorkerCompatibilityConfirmation,
)
from paxini_grip.worker_lifecycle import WorkerPaths, provision_worker
from paxini_grip.worker_mode import (
    CapturedPinch,
    PendingSyncQueue,
    WorkerDatasetSink,
    sync_worker_pending_shifts,
)
from scripts.continuous_train import run_continuous_training

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_GEN3_MODEL = REPO_ROOT / "models" / "paper_bag_tacnet.npz"
REAL_GEN3_META = REPO_ROOT / "models" / "paper_bag_tacnet_meta.json"
EXPECTED_GEN3_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"
FINGERS = ("Thumb-Tip", "Index-Tip")


def _scoped_compat(
    *,
    batch_ids: Tuple[str, ...] = (),
    specimen_ids: Tuple[str, ...] = (),
    evidence: str = "unit_test_worker_e2e",
) -> WorkerCompatibilityConfirmation:
    return WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence=evidence,
        allowed_batch_ids=frozenset(batch_ids),
        allowed_specimen_ids=frozenset(specimen_ids),
    )


def _write_scoped_compat_json(
    path: Path,
    *,
    batch_ids: Tuple[str, ...] = (),
    specimen_ids: Tuple[str, ...] = (),
    evidence: str = "unit_test_worker_e2e",
) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema": WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
                "confirmed": True,
                "confirmed_by": "unit_test_reviewer",
                "confirmed_at_utc": "2027-01-01T00:00:00+00:00",
                "verification_evidence": evidence,
                "allowed_batch_ids": list(batch_ids),
                "allowed_specimen_ids": list(specimen_ids),
            }
        ),
        encoding="utf-8",
    )
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_captured_pinch(
    *,
    stiff: bool,
    seed: int,
    product_bias: float = 0.0,
    is_replay: bool = False,
) -> CapturedPinch:
    """Create a realistic synthetic 91 Hz 2-finger CapturedPinch passing WorkerDatasetSink QC."""
    rng = np.random.default_rng(seed)
    t_len = 80
    dt = 1.0 / 91.0
    ts = [round(i * dt, 6) for i in range(t_len)]
    env = np.sin(np.linspace(0.0, np.pi, t_len))
    peak_fz = (5.4 if stiff else 1.8) + product_bias
    peak_area = (26.0 if stiff else 92.0) - 4.0 * product_bias
    peak_kpa = (320.0 if stiff else 95.0) + 20.0 * product_bias

    raw_forces: List[dict] = []
    cal_forces: List[dict] = []
    raw_taxels: List[dict] = []
    metrics: List[dict] = []

    f_scales = [1.0 + 0.03 * float(rng.standard_normal()) for _ in FINGERS]
    n_act = 10 if stiff else 36
    tax_amp = 14.0 if stiff else 5.0

    for ti in range(t_len):
        e = float(env[ti])
        rf = {}
        cf = {}
        rt = {}
        mt = {}
        for fi, fname in enumerate(FINGERS):
            fz = max(0.0, peak_fz * f_scales[fi] * e + float(rng.normal(0.0, 0.03)))
            fx = (0.30 if stiff else 0.80) * fz
            fy = 0.10 * fz
            rf[fname] = (fx, fy, fz)
            cf[fname] = (fx, fy, fz)
            pts = []
            z_val = int(round(max(0.0, tax_amp * e)))
            for j in range(85):
                if j < n_act and e > 0.05:
                    pts.append((int(round(fx * 2)), int(round(fy * 2)), max(1, z_val + (j % 3))))
                else:
                    pts.append((0, 0, 0))
            rt[fname] = pts
            mt[fname] = (max(0.0, peak_area * e), max(0.0, peak_kpa * e), abs(fx))
        raw_forces.append(rf)
        cal_forces.append(cf)
        raw_taxels.append(rt)
        metrics.append(mt)

    return CapturedPinch(
        finger_names=FINGERS,
        timestamps_s=ts,
        raw_forces=raw_forces,
        cal_forces=cal_forces,
        raw_taxels=raw_taxels,
        metrics=metrics,
        calibration_id="cal_test_v1",
        is_replay=is_replay,
        source_provenance="recorded_replay" if is_replay else "original_physical",
    )


def _record_worker_specimen(
    sink: WorkerDatasetSink,
    *,
    product: str,
    batch_id: str,
    condition: VerifiedCondition,
    specimen_id: str,
    stiff: bool,
    seed: int,
    touches: int = 3,
    product_bias: float = 0.0,
    is_replay: bool = False,
) -> List[str]:
    task = BatchTask(
        batch_id=batch_id,
        product=ProductIdentity.parse(product),
        verified_condition=condition,
        target_specimens=50,
    )
    refs: List[str] = []
    for k in range(touches):
        pinch = _make_captured_pinch(
            stiff=stiff,
            seed=seed + k * 7,
            product_bias=product_bias,
            is_replay=is_replay,
        )
        meta = {
            **task.to_dict(),
            "specimen_id": specimen_id,
            "specimen_index": k + 1,
            "ground_truth_label": task.ground_truth_label,
            "quality": {"peak_fz_n": 5.4 if stiff else 1.8, "duration_s": 0.88},
            "calibration_id": "cal_test_v1",
            "worker_id": "glove_win_01",
            "is_replay": is_replay,
            "source_provenance": "recorded_replay" if is_replay else "original_physical",
            "original_source_provenance": "recorded_replay" if is_replay else "original_physical",
        }
        refs.append(sink(pinch, meta))
    return refs


def _seed_public_dataset_repo(staging: LocalStagingHFBackend, tmp_path: Path) -> Tuple[Path, Path, Path]:
    """Create mocked public YiChuLau/paxini-paper-bag-tactile-91hz with existing baseline files."""
    staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)
    rdir = staging._repo_dir(DEFAULT_PUBLIC_DATASET_REPO, "dataset")
    baseline_stub = rdir / "paper_bag_joint_391.zip"
    baseline_stub.write_bytes(b"BASELINE_ZIP_SENTINEL_DO_NOT_OVERWRITE")
    readme = rdir / "README.md"
    readme.write_text("# Public Paper Bag Tactile 91Hz Dataset\n", encoding="utf-8")
    data_file = rdir / "data" / "train-00000.parquet"
    data_file.parent.mkdir(parents=True, exist_ok=True)
    data_file.write_bytes(b"PARQUET_SENTINEL_DO_NOT_OVERWRITE")
    return baseline_stub, readme, data_file


def test_e2e_worker_sink_public_dataset_lightsail_sync_and_scheduled_task_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Full loop: pre-provisioning WorkerDatasetSink -> public HF upload -> tokenless sync -> scheduled trainer."""
    assert _sha256(REAL_GEN3_MODEL) == EXPECTED_GEN3_SHA256

    # 1. Mock public HF dataset repo with existing baseline assets that must never be modified
    staging = LocalStagingHFBackend(tmp_path / "hf_staging")
    baseline_stub, readme_file, data_file = _seed_public_dataset_repo(staging, tmp_path)
    baseline_sha_before = _sha256(baseline_stub)
    readme_sha_before = _sha256(readme_file)
    data_sha_before = _sha256(data_file)

    # Privacy guard check: non-allowlisted public dataset & public model repos remain fail-closed!
    staging.create_repo(repo_id="YiChuLau/other-private-dataset", repo_type="dataset", private=False)
    staging.create_repo(repo_id="YiChuLau/paxini-factory-model", repo_type="model", private=False)

    # 2. Simulate recordings saved on Windows worker BEFORE provisioning (no worker_config, no sync_queue!)
    worker_home = tmp_path / "win_worker_home"
    paths = WorkerPaths.resolve(worker_home)
    paths.ensure_dirs()
    shift_id = "20261227_preprov_worker"
    shift_dir = paths.shifts_dir / shift_id
    sink = WorkerDatasetSink(
        shift_dir,
        device_id="preprov_worker",
        site_id="",
        session_id=shift_id,
        model_version="v0_initial",
        run_qc=True,
        pilot_collection=True,
    )

    # 4 unique fresh specimens + 4 unique stale specimens (meets freshness gate: 8 total, 4 per class)
    fresh_refs: List[str] = []
    stale_refs: List[str] = []
    for i in range(4):
        fresh_refs.extend(
            _record_worker_specimen(
                sink,
                product="white_sandwich_bread",
                batch_id="B20261227-FRESH",
                condition=VerifiedCondition.FRESH,
                specimen_id=f"B20261227-FRESH-S{i+1:04d}",
                stiff=False,
                seed=100 + i * 50,
                touches=3,
            )
        )
        stale_refs.extend(
            _record_worker_specimen(
                sink,
                product="white_sandwich_bread",
                batch_id="B20261227-STALE",
                condition=VerifiedCondition.STALE,
                specimen_id=f"B20261227-STALE-S{i+1:04d}",
                stiff=True,
                seed=500 + i * 50,
                touches=3,
            )
        )

    # Record 1 extra specimen to be UNDONE, 1 specimen to be CORRECTED (fresh -> stale), and 1 REPLAY
    undone_refs = _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B20261227-UNDO",
        condition=VerifiedCondition.FRESH,
        specimen_id="B20261227-UNDO-S0001",
        stiff=True,
        seed=900,
        touches=2,
    )
    from paxini_grip.batch_collection import EpisodeRecord

    for idx_u, ref in enumerate(undone_refs, start=1):
        sink.mark_undone(
            EpisodeRecord(
                episode_id=Path(ref).stem,
                seq=idx_u,
                recorded_at_utc="2026-12-27T00:00:00+00:00",
                status="undone",
                batch_id="B20261227-UNDO",
                task_id="",
                product_identity="white_sandwich_bread",
                product_name="White sandwich bread",
                verified_condition="verified_fresh",
                ground_truth_label="verified_fresh",
                label_provenance="independent_batch_verification",
                specimen_id="B20261227-UNDO-S0001",
                specimen_index=idx_u,
                worker_id="preprov_worker",
                data_ref=ref,
            )
        )

    corr_refs = _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B20261227-CORR",
        condition=VerifiedCondition.FRESH,
        specimen_id="B20261227-CORR-S0001",
        stiff=True,
        seed=950,
        touches=2,
    )
    for ref in corr_refs:
        sink.correct_episode_label(
            ref,
            "verified_stale",
            supervisor_id="sup_qa_01",
            reason="Verified day-old loaf mislabelled fresh",
        )

    _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B20261227-REPLAY",
        condition=VerifiedCondition.FRESH,
        specimen_id="B20261227-REPLAY-S0001",
        stiff=False,
        seed=980,
        touches=2,
        is_replay=True,
    )

    # Verify non-allowlisted public dataset & public model still fail closed!
    with pytest.raises(RepoPrivacyError, match="private=False"):
        push_shift_dataset(
            shift_dir,
            dataset_repo="YiChuLau/other-private-dataset",
            worker_id="glove_win_01",
            shift_id=shift_id,
            token="test_worker_write_token_12345",
            api_client=staging,
        )
    with pytest.raises(RepoPrivacyError, match="private=False"):
        publish_promoted_model(
            model_repo="YiChuLau/paxini-factory-model",
            model_path=REAL_GEN3_MODEL,
            meta_path=REAL_GEN3_META,
            generation=4,
            token="test_publish_token_12345",
            api_client=staging,
        )

    # 3. Provision Windows worker with dataset-only config (NO --model-repo)
    prov = provision_worker(
        paths,
        device_id="glove_win_01",
        site_id="pabrik_roti_a",
        default_language="id-ID",
        hf_model_repo="",
        hf_dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        hf_token="test_public_dataset_write_token_001",
        seed_model_path=REAL_GEN3_MODEL,
    )
    assert prov["provisioned"] is True
    assert prov["token_stored"] is True

    # 4. Sync pre-provisioning recordings via sync_worker_pending_shifts -> public HF dataset
    uploaded_paths: List[str] = []

    def _mock_push(q_dir, **kw):
        res = push_shift_dataset(q_dir, api_client=staging, **kw)
        if res.get("remote_path"):
            uploaded_paths.append(str(res["remote_path"]))
        return res

    sync_res = sync_worker_pending_shifts(worker_home=worker_home, push_fn=_mock_push)
    assert sync_res["ok"] is True
    assert sync_res["discovered_untracked_episodes"] > 0
    assert sync_res["pending_after"] == 0
    assert len(uploaded_paths) == 1
    assert uploaded_paths[0].startswith("shifts/") and uploaded_paths[0].endswith(f"/{shift_id}.zip")

    # Verify baseline files in public repo were NEVER touched
    assert _sha256(baseline_stub) == baseline_sha_before
    assert _sha256(readme_file) == readme_sha_before
    assert _sha256(data_file) == data_sha_before

    # Verify worker sync idempotency: re-running sync_worker_pending_shifts on unchanged data does 0 uploads
    sync_again = sync_worker_pending_shifts(worker_home=worker_home, push_fn=_mock_push)
    assert sync_again["ok"] is True
    assert sync_again["discovered_untracked_episodes"] == 0
    assert sync_again["pending_before"] == 0
    assert len(uploaded_paths) == 1

    # Verify collision safety: modified re-push creates a new content-addressed path without overwriting!
    first_remote_sha = staging.get_remote_sha256(
        repo_id=DEFAULT_PUBLIC_DATASET_REPO,
        repo_type="dataset",
        filename=uploaded_paths[0],
    )
    _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B20261227-FRESH",
        condition=VerifiedCondition.FRESH,
        specimen_id="B20261227-FRESH-S0005",
        stiff=False,
        seed=1200,
        touches=2,
    )
    repush_updated = push_shift_dataset(
        shift_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        worker_id="glove_win_01",
        shift_id=shift_id,
        token="test_public_dataset_write_token_001",
        api_client=staging,
    )
    assert repush_updated["uploaded"] is True
    assert repush_updated["remote_path"] != uploaded_paths[0]
    assert repush_updated["remote_path"].startswith("shifts/")
    # Original uploaded shift archive MUST remain intact (never overwritten!)
    assert (
        staging.get_remote_sha256(
            repo_id=DEFAULT_PUBLIC_DATASET_REPO,
            repo_type="dataset",
            filename=uploaded_paths[0],
        )
        == first_remote_sha
    )
    # Re-pushing identical updated shift deduplicates via content-addressed collision path!
    repush_dup = push_shift_dataset(
        shift_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        worker_id="glove_win_01",
        shift_id=shift_id,
        token="test_public_dataset_write_token_001",
        api_client=staging,
    )
    assert repush_dup["uploaded"] is False
    assert repush_dup.get("deduplicated_remote") is True

    # 5. Lightsail data sync with NO HF_TOKEN at all (anonymous public pull!)
    for env_k in (
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "PAXINI_HF_CENTRAL_TRAINING_TOKEN",
        "HF_CENTRAL_TRAINING_TOKEN",
        "PAXINI_HF_MODEL_PUBLISH_TOKEN",
        "HF_MODEL_PUBLISH_TOKEN",
    ):
        monkeypatch.delenv(env_k, raising=False)
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    monkeypatch.setenv("PAXINI_HF_PUSH_ENABLED", "false")

    var_dir = tmp_path / "var_lib_paxini"
    log_dir = tmp_path / "var_log_paxini"
    prod_model_copy = var_dir / "models" / "production" / "paper_bag_tacnet.npz"
    prod_model_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_GEN3_MODEL, prod_model_copy)
    shutil.copy2(REAL_GEN3_META, prod_model_copy.with_name("paper_bag_tacnet_meta.json"))

    data_sync_mod = _load_module("deploy/paxini_data_sync.py", "deploy_paxini_data_sync")
    trainer_mod = _load_module("deploy/paxini_trainer.py", "deploy_paxini_trainer")

    # Simulate first-deployment edge case: legacy trainer_state.json already exists with empty task hash
    e2e_batches = ("B20261227-FRESH", "B20261227-STALE", "B20261227-UNDO", "B20261227-CORR", "B20261227-REPLAY")
    e2e_compat = _scoped_compat(batch_ids=e2e_batches, evidence="test_e2e_worker_sink_lightsail")
    sync_state = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=e2e_compat,
    )
    assert sync_state["sync_mode"] == "public_hf_synced"
    assert sync_state["hf_status"] == "ok"
    assert sync_state["hf_token_present"] is False
    assert sync_state["pulled_shift_zips"] == 2
    assert sync_state["pulled_seed_zips"] == 0
    assert sync_state["invalid_archive_count"] == 0
    # Legacy 100-specimen trigger is NOT met (only 10 unique worker specimens < 100),
    # yet task trigger IS ready because freshness has 5 fresh + 5 stale >= 8 total & >= 4 per class!
    assert sync_state["retrain_trigger_ready"] is False
    assert sync_state["task_retrain_trigger_ready"] is True
    assert "freshness" in sync_state["task_ready_tasks"]
    assert sync_state["task_data_gates"]["freshness"]["passed"] is True
    assert sync_state["task_data_gates"]["freshness"]["unique_specimens_by_class"] == {
        "verified_fresh": 5,
        "verified_stale": 5,
    }
    assert sync_state["task_data_gates"]["product_identity"]["passed"] is False
    assert sync_state["task_data_gates"]["proofing_condition"]["passed"] is False

    # 6. Run scheduled trainer (deploy/paxini_trainer.py) -> trains freshness candidate in collection-only mode!
    import sys

    compat_json = _write_scoped_compat_json(
        tmp_path / "e2e_compat.json", batch_ids=e2e_batches, evidence="test_e2e_worker_sink_lightsail"
    )
    rc = trainer_mod.run_scheduled_trainer(
        repo_dir=REPO_ROOT,
        venv_python=Path(sys.executable),
        var_dir=var_dir,
        log_dir=log_dir,
        specimen_trigger=100,
        pilot_collection_only=True,
        hf_push_enabled=False,
        worker_compatibility_confirmation_path=compat_json,
    )
    assert rc == 0

    trainer_state = json.loads((var_dir / "state" / "trainer_state.json").read_text(encoding="utf-8"))
    assert trainer_state["last_action"] == "trained_task_candidates"
    assert trainer_state["active_prod_sha256"] == EXPECTED_GEN3_SHA256
    assert _sha256(prod_model_copy) == EXPECTED_GEN3_SHA256

    # Verify freshness candidate artifact, registry, metrics, and NO automatic activation
    task_summary_path = var_dir / "reports" / "task_training_summary.json"
    task_report_path = var_dir / "reports" / "TASK_CANDIDATES_REPORT.md"
    assert task_summary_path.exists()
    assert task_report_path.exists()

    summary = json.loads(task_summary_path.read_text(encoding="utf-8"))
    assert summary["pilot_collection_only"] is True
    fresh_res = summary["task_results"]["freshness"]
    assert fresh_res["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert fresh_res["promoted"] is False
    assert fresh_res["generation"] == 1
    assert fresh_res["candidate_metrics"]["accuracy"] >= 0.90
    cand_npz = Path(fresh_res["artifact_path"])
    assert cand_npz.exists()
    # Must NEVER activate into tasks/freshness/active/
    active_fresh = var_dir / "models" / "tasks" / "freshness" / "active" / "freshness_tacnet.npz"
    assert not active_fresh.exists()

    # Candidate loads cleanly via TaskScopedClassifier with strict freshness vocabulary
    clf = TaskScopedClassifier.load("freshness", cand_npz)
    assert set(clf.class_names) == {"verified_fresh", "verified_stale"}

    # Gated / single-SKU tasks clearly report INSUFFICIENT_DATA with counts needed
    assert summary["task_results"]["product_identity"]["status"] == "INSUFFICIENT_DATA"
    assert summary["task_results"]["proofing_condition"]["status"] == "INSUFFICIENT_DATA"
    assert summary["task_results"]["texture_firmness"]["status"] == "INSUFFICIENT_DATA"
    report_txt = task_report_path.read_text(encoding="utf-8")
    assert "INSUFFICIENT_DATA" in report_txt
    assert "HELD_COLLECTION_ONLY_MODE" in report_txt
    assert "freshness" in report_txt


def test_continuous_train_worker_only_and_first_deployment_legacy_duplicate_runs_task_trainers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Central entry point handles worker-only datasets AND first-deployment legacy SKIPPED_DUPLICATE cleanly."""
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    monkeypatch.setenv("PAXINI_HF_PUSH_ENABLED", "false")

    staging = LocalStagingHFBackend(tmp_path / "hf_staging_2")
    _seed_public_dataset_repo(staging, tmp_path)

    # Record multi-SKU worker dataset (white_sandwich_bread + brioche_bun, fresh + stale)
    shift_dir = tmp_path / "worker_shift_multi"
    sink = WorkerDatasetSink(
        shift_dir,
        device_id="glove_win_02",
        site_id="pabrik_roti_a",
        session_id="20261227_glove_win_02",
        model_version="v0_initial",
        run_qc=True,
        pilot_collection=True,
    )
    for i in range(4):
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-WSB-FRESH",
            condition=VerifiedCondition.FRESH,
            specimen_id=f"WSB-F-{i+1:02d}",
            stiff=False,
            seed=200 + i * 30,
            touches=3,
            product_bias=0.0,
        )
        _record_worker_specimen(
            sink,
            product="brioche_bun",
            batch_id="B-BRI-STALE",
            condition=VerifiedCondition.STALE,
            specimen_id=f"BRI-S-{i+1:02d}",
            stiff=True,
            seed=600 + i * 30,
            touches=3,
            product_bias=1.5,
        )

    push_shift_dataset(
        shift_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        worker_id="glove_win_02",
        shift_id="20261227_glove_win_02",
        token="test_public_dataset_write_token_002",
        api_client=staging,
    )

    # Pull anonymously (no HF_TOKEN!)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    inbox_dir = tmp_path / "inbox"
    pull_res = pull_all_shifts(
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        inbox_dir=inbox_dir,
        include_seed=False,
        api_client=staging,
    )
    assert len(pull_res["shift_zips"]) == 1

    # Copy untouched Gen-3 production model into temp models dir
    models_dir = tmp_path / "models"
    prod_model = models_dir / "production" / "paper_bag_tacnet.npz"
    prod_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_GEN3_MODEL, prod_model)
    shutil.copy2(REAL_GEN3_META, prod_model.with_name("paper_bag_tacnet_meta.json"))
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"

    # Case A: Worker-only dataset against Gen-3 product model -> legacy has 0 eligible episodes,
    # MUST NOT crash; trains BOTH freshness and product_identity candidates in collection-only mode!
    compat_wo = _scoped_compat(
        batch_ids=("B-WSB-FRESH", "B-BRI-STALE"),
        specimen_ids=("leg_bun_1", "leg_bun_2", "leg_bag_1", "leg_bag_2"),
        evidence="test_worker_only_and_first_deploy",
    )
    res = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "archive",
        evolution_log_path=reports_dir / "evolution_log.json",
        report_md_path=reports_dir / "FACTORY_REPORT.md",
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_wo,
    )
    assert res["promoted"] is False
    assert res["legacy_skipped_no_eligible"] is True
    assert res["decision_code"] == "TASK_CANDIDATES_TRAINED"
    assert res["task_results"]["freshness"]["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert res["task_results"]["product_identity"]["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert res["task_results"]["proofing_condition"]["status"] == "INSUFFICIENT_DATA"
    assert res["task_results"]["texture_firmness"]["status"] == "INSUFFICIENT_DATA"
    assert Path(res["task_results"]["freshness"]["artifact_path"]).exists()
    assert Path(res["task_results"]["product_identity"]["artifact_path"]).exists()
    assert not (models_dir / "tasks" / "freshness" / "active" / "freshness_tacnet.npz").exists()
    assert not (models_dir / "tasks" / "product_identity" / "active" / "product_identity_tacnet.npz").exists()
    assert _sha256(prod_model) == EXPECTED_GEN3_SHA256

    # Case B: First-deployment case where legacy completed_fingerprints already marks legacy unchanged,
    # while task fingerprints have NOT been recorded yet -> task training MUST still execute!
    runs_state_p = state_dir / "training_runs_state.json"
    runs_state = json.loads(runs_state_p.read_text(encoding="utf-8"))
    runs_state["completed_task_fingerprints"] = {}
    runs_state_p.write_text(json.dumps(runs_state, indent=2), encoding="utf-8")

    # Add a legacy-compatible product shift alongside the worker shift and pre-mark its legacy fp done
    from tests.test_continuous_training import _write_shift_dataset

    legacy_dir = _write_shift_dataset(
        tmp_path / "legacy_shift",
        [
            ("fresh_soft_bun", "leg_bun_1", False),
            ("fresh_soft_bun", "leg_bun_2", False),
            ("stale_baguette", "leg_bag_1", True),
            ("stale_baguette", "leg_bag_2", True),
        ],
        seed_base=700,
    )
    pack_shift_archive(
        legacy_dir,
        inbox_dir / "shifts" / "legacy_shift.zip",
        worker_id="legacy_w",
        shift_id="legacy_shift",
    )

    # First run computes & records both legacy + task fingerprints
    r_full = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "archive",
        evolution_log_path=reports_dir / "evolution_log.json",
        report_md_path=reports_dir / "FACTORY_REPORT.md",
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_wo,
    )
    assert r_full["promoted"] is False
    assert _sha256(prod_model) == EXPECTED_GEN3_SHA256

    # Now erase ONLY completed_task_fingerprints (simulating first deploy where legacy already ran!)
    runs_state = json.loads(runs_state_p.read_text(encoding="utf-8"))
    assert len(runs_state["completed_fingerprints"]) >= 1
    runs_state["completed_task_fingerprints"] = {}
    runs_state_p.write_text(json.dumps(runs_state, indent=2), encoding="utf-8")

    r_first_deploy = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "archive",
        evolution_log_path=reports_dir / "evolution_log.json",
        report_md_path=reports_dir / "FACTORY_REPORT.md",
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_wo,
    )
    assert r_first_deploy["skipped_duplicate"] is False
    assert r_first_deploy["legacy_skipped_duplicate"] is True
    assert r_first_deploy["promoted"] is False
    assert r_first_deploy["task_results"]["freshness"]["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert Path(r_first_deploy["task_results"]["freshness"]["artifact_path"]).exists()
    assert _sha256(prod_model) == EXPECTED_GEN3_SHA256


def test_first_deployment_lightsail_sync_triggers_tasks_when_legacy_hash_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """If Lightsail already had synced worker data and trainer_state matched legacy hash, task training still triggers."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)

    var_dir = tmp_path / "var_lib_paxini_first_deploy"
    log_dir = tmp_path / "var_log_paxini_first_deploy"
    inbox_shifts = var_dir / "data" / "inbox" / "shifts"
    inbox_shifts.mkdir(parents=True, exist_ok=True)

    shift_dir = tmp_path / "existing_shift"
    sink = WorkerDatasetSink(
        shift_dir,
        device_id="glove_win_01",
        site_id="pabrik_roti_a",
        session_id="20261226_glove_win_01",
        run_qc=True,
        pilot_collection=True,
    )
    for i in range(4):
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-F",
            condition=VerifiedCondition.FRESH,
            specimen_id=f"PRE-F-{i+1:02d}",
            stiff=False,
            seed=300 + i * 20,
            touches=2,
        )
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-S",
            condition=VerifiedCondition.STALE,
            specimen_id=f"PRE-S-{i+1:02d}",
            stiff=True,
            seed=700 + i * 20,
            touches=2,
        )
    pack_shift_archive(
        shift_dir,
        inbox_shifts / "20261226_glove_win_01.zip",
        worker_id="glove_win_01",
        shift_id="20261226_glove_win_01",
    )

    staging = LocalStagingHFBackend(tmp_path / "hf_staging_3")
    staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)

    data_sync_mod = _load_module("deploy/paxini_data_sync.py", "deploy_paxini_data_sync_fd")
    compat_fd = _scoped_compat(batch_ids=("B-F", "B-S"), evidence="test_first_deploy_sync")
    first_sync = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=compat_fd,
    )

    # Pre-populate trainer_state.json as if legacy trainer already saw this exact dataset_hash
    # (and had NO last_task_trained_dataset_hash because task training never ran before!)
    (var_dir / "state" / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema": "paxini_trainer_state_v1",
                "last_trained_dataset_hash": first_sync["dataset_hash"],
                "last_trained_specimens": first_sync["all_specimens"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    second_sync = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=compat_fd,
    )
    assert second_sync["dataset_changed"] is False
    assert second_sync["retrain_trigger_ready"] is False
    assert second_sync["task_dataset_changed"] is True
    assert second_sync["task_retrain_trigger_ready"] is True
    assert "freshness" in second_sync["task_ready_tasks"]


def test_provisioning_defaults_and_windows_launcher_worker_sync_support(tmp_path: Path):
    """CLI provisioning defaults to public dataset without requiring a model repo, and launcher supports worker-sync."""
    from paxini_grip.cli import build_parser

    parser = build_parser()
    prov_args = parser.parse_args(
        ["provision-worker", "--device-id", "glove_win_01", "--site-id", "pabrik_roti_a"]
    )
    assert prov_args.dataset_repo == DEFAULT_PUBLIC_DATASET_REPO
    assert prov_args.model_repo == ""

    sync_args = parser.parse_args(["worker-sync"])
    assert sync_args.cmd == "worker-sync"

    launcher = _load_module("packaging/windows/launcher/paxini_app_launcher.py", "win_launcher_check")
    prepared = launcher._prepare_cli_args(["worker-sync"], app_root=tmp_path, worker_home=tmp_path / "wh")
    assert prepared == ["worker-sync", "--worker-home", str(tmp_path / "wh")]


def test_cross_archive_undo_tombstone_and_out_of_order_hash_correction_in_data_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression (Finding 1): post-upload undo tombstones earlier zip & out-of-order-hash correction wins."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    monkeypatch.setenv("PAXINI_HF_PUSH_ENABLED", "false")

    var_dir = tmp_path / "var_cross_archive"
    log_dir = tmp_path / "log_cross_archive"
    inbox_shifts = var_dir / "data" / "inbox" / "shifts"
    inbox_shifts.mkdir(parents=True, exist_ok=True)

    shift_dir = tmp_path / "shift_live"
    sink = WorkerDatasetSink(
        shift_dir,
        device_id="glove_win_01",
        site_id="pabrik_roti_a",
        session_id="20261227_glove_win_01",
        run_qc=True,
        pilot_collection=True,
    )

    fresh_refs_by_spec = {}
    for i in range(5):
        sid = f"CA-F-{i+1:02d}"
        fresh_refs_by_spec[sid] = _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-CA-F",
            condition=VerifiedCondition.FRESH,
            specimen_id=sid,
            stiff=False,
            seed=1000 + i * 25,
            touches=2,
        )
    for i in range(4):
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-CA-S",
            condition=VerifiedCondition.STALE,
            specimen_id=f"CA-S-{i+1:02d}",
            stiff=True,
            seed=2000 + i * 25,
            touches=2,
        )

    # First archive sorts AFTER the later update archive alphabetically (simulating hash suffix ordering)
    zip1 = inbox_shifts / "20261227_glove_win_01_zzzzzzzzzzzz.zip"
    pack_shift_archive(shift_dir, zip1, worker_id="glove_win_01", shift_id="20261227_glove_win_01")

    staging = LocalStagingHFBackend(tmp_path / "hf_staging_ca")
    staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)
    data_sync_mod = _load_module("deploy/paxini_data_sync.py", "deploy_paxini_data_sync_ca")

    compat_ca = _scoped_compat(batch_ids=("B-CA-F", "B-CA-S"), evidence="test_cross_archive_undo")
    sync1 = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=compat_ca,
    )
    assert sync1["task_data_gates"]["freshness"]["passed"] is True
    assert sync1["task_data_gates"]["freshness"]["unique_specimens_by_class"] == {
        "verified_fresh": 5,
        "verified_stale": 4,
    }
    assert "CA-F-05" in sync1["all_specimens"]

    # Record trainer_state as already trained on sync1's task_dataset_hash
    (var_dir / "state" / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema": "paxini_trainer_state_v1",
                "last_trained_dataset_hash": sync1["dataset_hash"],
                "last_task_trained_dataset_hash": sync1["task_dataset_hash"],
                "last_trained_specimens": sync1["all_specimens"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Post-upload mutations: undo CA-F-05 AND supervisor-correct CA-F-04 (fresh -> stale)
    from paxini_grip.batch_collection import EpisodeRecord

    for idx_u, ref in enumerate(fresh_refs_by_spec["CA-F-05"], start=1):
        sink.mark_undone(
            EpisodeRecord(
                episode_id=Path(ref).stem,
                seq=idx_u,
                recorded_at_utc="2026-12-27T01:00:00+00:00",
                status="undone",
                batch_id="B-CA-F",
                task_id="",
                product_identity="white_sandwich_bread",
                product_name="White sandwich bread",
                verified_condition="verified_fresh",
                ground_truth_label="verified_fresh",
                label_provenance="independent_batch_verification",
                specimen_id="CA-F-05",
                specimen_index=idx_u,
                worker_id="glove_win_01",
                data_ref=ref,
            )
        )
    for ref in fresh_refs_by_spec["CA-F-04"]:
        sink.correct_episode_label(
            ref,
            "verified_stale",
            supervisor_id="sup_qa_02",
            reason="Post-upload correction: day-old loaf",
        )

    # Second append-only archive sorts alphabetically BEFORE zip1!
    zip2 = inbox_shifts / "20261227_glove_win_01_000000000001.zip"
    pack_shift_archive(shift_dir, zip2, worker_id="glove_win_01", shift_id="20261227_glove_win_01")

    sync2 = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=compat_ca,
    )
    # Undo tombstoned CA-F-05 across archives & out-of-order correction flipped CA-F-04 to stale!
    assert "CA-F-05" not in sync2["all_specimens"]
    assert sync2["task_dataset_hash"] != sync1["task_dataset_hash"]
    assert sync2["task_dataset_changed"] is True
    assert sync2["task_data_gates"]["freshness"]["unique_specimens_by_class"] == {
        "verified_fresh": 3,
        "verified_stale": 5,
    }
    assert sync2["task_data_gates"]["freshness"]["passed"] is False
    assert sync2["task_retrain_trigger_ready"] is False

    # Add 1 new fresh specimen -> freshness returns to 4 fresh + 5 stale and retriggers cleanly!
    _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B-CA-F",
        condition=VerifiedCondition.FRESH,
        specimen_id="CA-F-06",
        stiff=False,
        seed=1500,
        touches=2,
    )
    zip3 = inbox_shifts / "20261227_glove_win_01_000000000002.zip"
    pack_shift_archive(shift_dir, zip3, worker_id="glove_win_01", shift_id="20261227_glove_win_01")

    sync3 = data_sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=100,
        api_client=staging,
        worker_compatibility=compat_ca,
    )
    assert sync3["task_data_gates"]["freshness"]["unique_specimens_by_class"] == {
        "verified_fresh": 4,
        "verified_stale": 5,
    }
    assert sync3["task_data_gates"]["freshness"]["passed"] is True
    assert sync3["task_retrain_trigger_ready"] is True


def test_continuous_train_falls_back_to_task_training_when_legacy_has_single_class(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression (Finding 2): 1 legacy-compatible class alongside worker schema-v2 shifts must not crash."""
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    monkeypatch.setenv("PAXINI_HF_PUSH_ENABLED", "false")

    inbox_dir = tmp_path / "inbox_single_legacy"
    worker_shift = tmp_path / "worker_shift"
    sink = WorkerDatasetSink(
        worker_shift,
        device_id="glove_win_03",
        site_id="pabrik_roti_a",
        session_id="20261227_glove_win_03",
        run_qc=True,
        pilot_collection=True,
    )
    for i in range(4):
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-F",
            condition=VerifiedCondition.FRESH,
            specimen_id=f"SL-F-{i+1:02d}",
            stiff=False,
            seed=3100 + i * 20,
            touches=3,
        )
        _record_worker_specimen(
            sink,
            product="white_sandwich_bread",
            batch_id="B-S",
            condition=VerifiedCondition.STALE,
            specimen_id=f"SL-S-{i+1:02d}",
            stiff=True,
            seed=3500 + i * 20,
            touches=3,
        )
    pack_shift_archive(
        worker_shift,
        inbox_dir / "shifts" / "worker_shift.zip",
        worker_id="glove_win_03",
        shift_id="worker_shift",
    )

    # Add a single-class legacy-compatible shift (only fresh_soft_bun -> < 2 legacy classes!)
    from tests.test_continuous_training import _write_shift_dataset

    one_cls_dir = _write_shift_dataset(
        tmp_path / "one_cls_legacy",
        [
            ("fresh_soft_bun", "solo_bun_1", False),
            ("fresh_soft_bun", "solo_bun_2", False),
            ("fresh_soft_bun", "solo_bun_3", False),
        ],
        seed_base=3900,
    )
    pack_shift_archive(
        one_cls_dir,
        inbox_dir / "shifts" / "one_cls_legacy.zip",
        worker_id="legacy_w",
        shift_id="one_cls_legacy",
    )

    models_dir = tmp_path / "models"
    prod_model = models_dir / "production" / "paper_bag_tacnet.npz"
    prod_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_GEN3_MODEL, prod_model)
    shutil.copy2(REAL_GEN3_META, prod_model.with_name("paper_bag_tacnet_meta.json"))
    reports_dir = tmp_path / "reports"

    compat_sl = _scoped_compat(
        batch_ids=("B-F", "B-S"),
        specimen_ids=("solo_bun_1", "solo_bun_2", "solo_bun_3"),
        evidence="test_single_class_legacy_fallback",
    )
    res = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=tmp_path / "state",
        inbox_dir=inbox_dir,
        archive_dir=tmp_path / "archive",
        evolution_log_path=reports_dir / "evolution_log.json",
        report_md_path=reports_dir / "FACTORY_REPORT.md",
        prefer_torch=False,
        pilot_collection_only=True,
        worker_compatibility=compat_sl,
    )
    assert res["promoted"] is False
    assert res["legacy_skipped_no_eligible"] is True
    assert res["decision_code"] == "TASK_CANDIDATES_TRAINED"
    assert res["task_results"]["freshness"]["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert Path(res["task_results"]["freshness"]["artifact_path"]).exists()
    assert res["task_results"]["product_identity"]["status"] == "HELD_COLLECTION_ONLY_MODE"
    assert Path(res["task_results"]["product_identity"]["artifact_path"]).exists()
    assert _sha256(prod_model) == EXPECTED_GEN3_SHA256


def test_worker_sync_and_provisioning_handle_missing_token_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression (Finding 3): default public dataset repo without HF token degrades gracefully to local-only."""
    for env_k in (
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "PAXINI_HF_WORKER_UPLOAD_TOKEN",
        "HF_WORKER_UPLOAD_TOKEN",
    ):
        monkeypatch.delenv(env_k, raising=False)

    worker_home = tmp_path / "offline_default_repo_home"
    paths = WorkerPaths.resolve(worker_home)
    prov = provision_worker(
        paths,
        device_id="glove_id_01",
        site_id="pabrik_roti_a",
        default_language="id-ID",
        hf_dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        hf_token=None,
    )
    assert prov["provisioned"] is True
    assert prov["hf_dataset_repo"] == DEFAULT_PUBLIC_DATASET_REPO
    assert prov["token_stored"] is False
    assert prov["sync_ready"] is False

    shift_dir = paths.shifts_dir / "20261227_glove_id_01"
    sink = WorkerDatasetSink(
        shift_dir,
        device_id="glove_id_01",
        site_id="pabrik_roti_a",
        session_id="20261227_glove_id_01",
        run_qc=True,
        pilot_collection=True,
    )
    _record_worker_specimen(
        sink,
        product="white_sandwich_bread",
        batch_id="B-LOCAL",
        condition=VerifiedCondition.FRESH,
        specimen_id="LOC-01",
        stiff=False,
        seed=4200,
        touches=2,
    )

    res = sync_worker_pending_shifts(worker_home=worker_home)
    assert res["ok"] is False
    assert res["status"] == "missing_token"
    assert res["pending_after"] == 2
    assert "--hf-token-env HF_TOKEN" in res["reason"]


def test_sync_and_dataset_discovery_strip_calibrated_wrench_n_bloat(tmp_path: Path):
    """Regression: scanning cumulative shift zips drops bulk `calibrated_wrench_n` arrays to prevent OOM."""
    import zipfile
    from paxini_grip.blind_classifier import _discover_dataset_episodes

    ds_dir = tmp_path / "ds"
    (ds_dir / "episodes").mkdir(parents=True)
    npz_p = ds_dir / "episodes" / "ep_0001.npz"
    npz_p.write_bytes(b"dummy")
    meta_p = ds_dir / "episodes" / "ep_0001_meta.json"
    meta_payload = {
        "episode_id": "ep_0001",
        "object_label": "white_sandwich_bread",
        "raw_tactile_sha256": "a" * 64,
        "calibrated_wrench_n": [[[0.1, 0.2, 0.3]] * 4 for _ in range(400)],
    }
    meta_p.write_text(json.dumps(meta_payload), encoding="utf-8")
    (ds_dir / "manifest.json").write_text(
        json.dumps({"episodes": [{"episode_id": "ep_0001", "npz_file": "episodes/ep_0001.npz", "meta_file": "episodes/ep_0001_meta.json"}]}),
        encoding="utf-8",
    )

    discovered = _discover_dataset_episodes(ds_dir)
    assert len(discovered) == 1
    assert "calibrated_wrench_n" not in discovered[0][2]
    assert discovered[0][2]["object_label"] == "white_sandwich_bread"

    zp = tmp_path / "shift.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.write(ds_dir / "manifest.json", "manifest.json")
        zf.write(npz_p, "episodes/ep_0001.npz")
        zf.write(meta_p, "episodes/ep_0001_meta.json")

    data_sync_mod = _load_module("deploy/paxini_data_sync.py", "deploy_paxini_data_sync_strip_wrench")
    info = data_sync_mod._inspect_zip(zp)
    assert info["valid"] is True
    assert len(info["occurrences"]) == 1
    assert "calibrated_wrench_n" not in info["occurrences"][0]["meta"]
    assert info["occurrences"][0]["meta"]["object_label"] == "white_sandwich_bread"



