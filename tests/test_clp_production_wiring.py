"""End-to-end tests for CLP production wiring, legacy inbox scoping, dispatch bridge,
Studio fallback routing, clp_eval integration (Gen 5 + B'/C'/E' + Mechanical Baseline +
Bahasa Indonesia tasks), staging template isolation, and Windows compatibility.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import plistlib
import zipfile

import numpy as np
import pytest

from paxini_grip.clp_evaluator import (
    CANONICAL_6_CLASSES,
    GEN5_DEFAULT_MODEL_PATH,
    MechanicalFeatureBaseline,
    _sha256_file,
    load_prospective_manifest,
    select_eligible_train_episodes,
)
from paxini_grip.clp_production import (
    DECISION_HISTORICAL_NOT_PROSPECTIVE,
    DECISION_PROSPECTIVE_CANDIDATE,
    DEFAULT_HISTORICAL_SPLITS_PATH,
    DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    DISPATCH_BRANCH_DEFAULT,
    DISPATCH_RESULT_SCHEMA,
    HFArchiveResolutionError,
    RESULT_CONSUMED_MARKER,
    _extract_path_date,
    build_outbox_compute_probe,
    mark_result_consumed,
    read_studio_heartbeat,
    resolve_hf_archive_paths,
    run_production_clp_tick,
    sanitize_public_dispatch_job,
    scope_inbox_archives,
    validate_git_dispatch_tree,
)
from paxini_grip.clp_queue import (
    CLPQueue,
    ComputeProbeResult,
    ComputeTarget,
    JobState,
    TriggerConfig,
    atomic_write_json,
    select_compute_target,
)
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
    HISTORICAL_HF_REVISION,
    HISTORICAL_SPLIT_SHA256,
)
from scripts.clp_dispatch_git_sync import (
    _SUDO_LIST_OUTBOX_SCRIPT,
    _SUDO_READ_FILE_META_SCRIPT,
    _list_outbox_job_files,
    _read_local_file_meta,
    run_git_dispatch_sync,
)
from scripts.clp_eval import ROUND2_REFERENCE_MODELS, resolve_round2_reference_models
from scripts.clp_loop import main as clp_loop_main, resolve_instance_paths
from scripts.clp_production_tick import main as clp_production_tick_main
from scripts.clp_staging_fixture import (
    FOUR_SENSOR_FINGERS,
    generate_staging_fixture,
    synthesize_tactile_episode,
)
from scripts.clp_studio_worker import (
    GitDispatchBridge,
    LocalBridge,
    build_studio_heartbeat_payload,
    ensure_verified_archive,
    main as clp_studio_worker_main,
    resolve_studio_instance_work_dirs,
    run_studio_worker_poll,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POST_CUTOFF_SHA = "11223344556677889900aabbccddeeff00112233"


def _write_legacy_historical_zip(
    zip_path: Path,
    *,
    recorded_at_utc: str = "2026-12-28T06:15:00Z",
    hf_revision: str | None = None,
    raw_tactile_sha256: str = "",
    episode_count: int = 5,
) -> Path:
    """Create a realistic legacy historical zip with object_label/ground_truth_label keys."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    for i in range(episode_count):
        ep = {
            "episode_id": f"legacy_ep_{i:04d}",
            "object_label": "croissant|verified_fresh",
            "ground_truth_label": "croissant|verified_fresh",
            "recorded_at_utc": recorded_at_utc,
            "npz_file": f"episodes/legacy_ep_{i:04d}.npz",
            "meta_file": f"episodes/legacy_ep_{i:04d}_meta.json",
        }
        if raw_tactile_sha256 and i == 0:
            ep["raw_tactile_sha256"] = raw_tactile_sha256
        episodes.append(ep)

    manifest: dict = {
        "schema": "paxini_shift_manifest_v1",
        "uploaded_at": recorded_at_utc,
        "episodes": episodes,
    }
    if hf_revision:
        manifest["hf_revision"] = hf_revision

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("4f/manifest.json", json.dumps(manifest, indent=2))
        if hf_revision:
            zf.writestr(
                "shift_meta.json",
                json.dumps({"shift_id": zip_path.stem, "hf_revision": hf_revision, "started_at_utc": recorded_at_utc}),
            )
    return zip_path


def _build_post_cutoff_prospective_shift_zip(
    zip_path: Path,
    *,
    recorded_at_utc: str = "2027-01-02T08:00:00Z",
    seed: int = 20270102,
) -> Path:
    """Build a valid production-eligible (original_physical) post-cutoff shift zip.

    4 bakeries x (2, 3, 1, 1) specimens per class x 6 classes = 42 physical bread specimens
    -> deterministically partitions into 30 TRAIN + 6 DEVELOPMENT_VALIDATION + 6 LOCKED_FINAL_EVALUATION.
    """
    rng = np.random.default_rng(seed)
    stage_dir = zip_path.parent / f"._build_{zip_path.stem}"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    bakery_plan = (
        ("PROSP_BK1", 2),  # 12 specimens
        ("PROSP_BK2", 3),  # 18 specimens
        ("PROSP_BK3", 1),  # 6 specimens
        ("PROSP_BK4", 1),  # 6 specimens
    )

    manifest_episodes = []
    ep_idx = 0
    for bk_idx, (bakery_id, specs_per_cls) in enumerate(bakery_plan):
        batch_id = f"B20270102_{bk_idx + 1:02d}"
        pack_num = 1
        for cls_name in BREAD_CLASSES_6:
            prod, fresh = cls_name.split("|", 1)
            for s_i in range(specs_per_cls):
                pack_id = f"BKG{pack_num:02d}"
                pack_num += 1
                loaf_id = f"L{s_i + 1:02d}"
                slice_id = "P01F" if fresh == "verified_fresh" else "P01S"
                phys_id = f"{bakery_id}-{pack_id}-{loaf_id}-{slice_id}"
                for pinch in range(1, 3):
                    ep_idx += 1
                    ep_id = f"ep_{ep_idx:04d}"
                    ts, tax, wr, met = synthesize_tactile_episode(class_key=cls_name, seed=seed + ep_idx)
                    npz_path = ep_dir / f"{ep_id}.npz"
                    np.savez_compressed(
                        npz_path,
                        timestamps_s=ts,
                        tactile_taxels=tax,
                        resultant_wrench=wr,
                        contact_metrics=met,
                    )
                    raw_sha = compute_raw_tactile_sha256(tax, wr)
                    act_sha = compute_active_contact_tactile_sha256(tax, wr)
                    seg = segment_six_phases(ts, wr)
                    qc_res = evaluate_episode_qc(
                        timestamps_s=ts,
                        taxels_seq=tax,
                        wrench_seq=wr,
                        metrics_seq=met,
                        ground_truth_label=cls_name,
                        ground_truth_source="independent_batch_verification",
                    )
                    meta = build_episode_record(
                        episode_id=ep_id,
                        timestamps_s=ts,
                        taxels_arr=tax,
                        wrench_arr=wr,
                        finger_names=FOUR_SENSOR_FINGERS,
                        npz_rel_path=f"episodes/{ep_id}.npz",
                        device_id="glove_4f_prod_01",
                        operator_id="op_prod_01",
                        session_id=zip_path.stem,
                        product_id=cls_name,
                        batch_id=batch_id,
                        physical_specimen_id=phys_id,
                        ground_truth_label=cls_name,
                        ground_truth_source="independent_batch_verification",
                        calibration_version="cal_prod_v1",
                        qc_result=qc_res,
                        phase_segmentation=seg,
                        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
                        original_source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
                        source_specimen_id=phys_id,
                        extra={
                            "recorded_at_utc": recorded_at_utc,
                            "product_identity": prod,
                            "freshness": fresh,
                            "bakery_id": bakery_id,
                            "production_batch_id": batch_id,
                            "pack_id": pack_id,
                            "loaf_id": loaf_id,
                            "slice_id": slice_id,
                            "age_hours": 0.0 if fresh == "verified_fresh" else 48.0,
                            "pinch_index": pinch,
                            "finger_names": list(FOUR_SENSOR_FINGERS),
                            "raw_tactile_sha256": raw_sha,
                            "active_contact_tactile_sha256": act_sha,
                            "is_staging": False,
                            "is_bread": True,
                            "is_negative_control": False,
                            "calibration_and_sensor_health": {"calibration_valid": True},
                        },
                    )
                    meta_path = ep_dir / f"{ep_id}_meta.json"
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    manifest_episodes.append(
                        {
                            "episode_id": ep_id,
                            "npz_file": f"episodes/{ep_id}.npz",
                            "meta_file": f"episodes/{ep_id}_meta.json",
                            "recorded_at_utc": recorded_at_utc,
                            "raw_tactile_sha256": raw_sha,
                        }
                    )

    (stage_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "paxini_shift_manifest_v2",
                "shift_id": zip_path.stem,
                "started_at_utc": recorded_at_utc,
                "finger_names": list(FOUR_SENSOR_FINGERS),
                "is_staging": False,
                "episodes": manifest_episodes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    pack_shift_archive(
        stage_dir,
        zip_path,
        worker_id="worker_prod_test",
        shift_id=zip_path.stem,
    )
    import shutil

    shutil.rmtree(stage_dir, ignore_errors=True)
    return zip_path


# ---------------------------------------------------------------------------
# 1. Vendored Round 2 B'/C'/E' Verification
# ---------------------------------------------------------------------------


def test_vendored_round2_models_exist_and_match_sha256_prefixes():
    resolved = resolve_round2_reference_models(REPO_ROOT)
    assert len(resolved) == len(ROUND2_REFERENCE_MODELS) == 3
    by_name = {name: (path, sha) for name, path, sha in resolved}
    assert by_name["b_prime_finetune"][1].startswith("287f06517288fb8a")
    assert by_name["c_prime_finetune"][1].startswith("1c23502930ab2f49")
    assert by_name["e_prime_finetune"][1].startswith("03812a6724547310")
    for name, (path, _) in by_name.items():
        meta_path = path.with_name(f"{path.stem}_meta.json")
        assert meta_path.exists(), f"Missing metadata JSON for {name}: {meta_path}"


# ---------------------------------------------------------------------------
# 2. Legacy Inbox Scoping (0 False Integrity Failures on Real Historical Zips)
# ---------------------------------------------------------------------------


def test_legacy_inbox_scoping_records_historical_not_prospective_with_zero_integrity_failures(tmp_path):
    inbox = tmp_path / "inbox"
    state_dir = tmp_path / "clp"

    # Pull one real historical hash from canonical f5e872b4 split manifest
    hist_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    assert _sha256_file(DEFAULT_HISTORICAL_SPLITS_PATH) == HISTORICAL_SPLIT_SHA256
    real_hist_sha = hist_doc["splits"]["train"][0]["raw_tactile_sha256"]

    # 3 distinct legacy historical zip shapes matching live Lightsail inbox
    _write_legacy_historical_zip(
        inbox / "shifts" / "2026-12-28" / "shift_legacy_pre_cutoff.zip",
        recorded_at_utc="2026-12-28T10:00:00Z",
    )
    _write_legacy_historical_zip(
        inbox / "baseline" / "paper_bag_joint_391.zip",
        recorded_at_utc="2026-12-20T09:00:00Z",
    )
    _write_legacy_historical_zip(
        inbox / "legacy_f5e872b4_flat.zip",
        recorded_at_utc="2026-12-29T11:30:00Z",
        hf_revision=HISTORICAL_HF_REVISION,
        raw_tactile_sha256=real_hist_sha,
    )

    # Fresh Studio heartbeat so health reflects clean idle state (not escalated)
    hb_path = state_dir / "dispatch" / "heartbeats" / "studio_worker.json"
    atomic_write_json(
        hb_path,
        build_studio_heartbeat_payload(
            ComputeProbeResult(
                colab_available=False,
                torch_available=True,
                mps_available=True,
                cpu_available=True,
                load_avg_1m=1.0,
                cpu_count=16,
                available_ram_gb=32.0,
            )
        ),
    )

    res = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=HISTORICAL_HF_REVISION,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        prospective_cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
        staging=False,
        dispatch_mode="outbox",
    )

    assert res["status"] == "ok"
    dash = res["dashboard"]
    assert dash["data"]["integrity_failures"] == 0
    assert dash["data"]["historical_not_prospective"] == 3
    assert dash["data"]["prospective_candidates"] == 0
    assert dash["data"]["total_eligible_specimens"] == 0
    assert dash["health"]["status"] == "healthy"
    assert dash["health"]["escalation_required"] is False

    # Verify append-only scoping decisions JSONL recorded HISTORICAL_NOT_PROSPECTIVE deterministically
    scoping_log = Path(res["scoping"]["scoping_log_path"])
    assert scoping_log.exists()
    rows = [json.loads(line) for line in scoping_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    assert all(r["decision"] == DECISION_HISTORICAL_NOT_PROSPECTIVE for r in rows)

    # Idempotent re-run does not duplicate scoping log entries
    res2 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=HISTORICAL_HF_REVISION,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        prospective_cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
        staging=False,
        dispatch_mode="outbox",
    )
    rows2 = [json.loads(line) for line in scoping_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows2) == 3
    assert res2["dashboard"]["data"]["integrity_failures"] == 0


# ---------------------------------------------------------------------------
# 3. Full Production Chain: Scoping -> Admission -> Trigger -> Outbox ->
#    Studio MPS Fallback -> Result Ingestion -> clp_eval (Gen5+B'/C'/E'+Mech)
#    -> Bahasa Indonesia Tasks -> Atomic Dashboard
# ---------------------------------------------------------------------------


def test_full_production_chain_post_cutoff_admission_dispatch_studio_fallback_and_eval(tmp_path):
    inbox = tmp_path / "inbox"
    state_dir = tmp_path / "clp"
    studio_work = tmp_path / "studio_work"

    # Mix legacy historical zip + valid post-cutoff prospective shift zip (42 specimens -> 30 TRAIN + 6 DEV_VAL + 6 LOCKED)
    _write_legacy_historical_zip(
        inbox / "shifts" / "2026-12-28" / "legacy_pre_cutoff.zip",
        recorded_at_utc="2026-12-28T10:00:00Z",
    )
    _build_post_cutoff_prospective_shift_zip(
        inbox / "shifts" / "2027-01-02" / "shift_prospective_01.zip",
        recorded_at_utc="2027-01-02T08:00:00Z",
    )

    # Reject literal 'main' fail-closed
    with pytest.raises(ValueError, match="main"):
        run_production_clp_tick(
            state_dir=state_dir,
            shifts_dir=inbox,
            hf_revision="main",
            historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        )

    # Step A: Studio worker publishes fresh heartbeat (Colab unavailable, MPS available)
    bridge = LocalBridge(state_dir)
    mps_probe = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.2,
        cpu_count=16,
        available_ram_gb=48.0,
        colab_detail="colab_noninteractive_driver_unavailable",
    )
    bridge.push_heartbeat(build_studio_heartbeat_payload(mps_probe, worker_host="mac-studio-test"))

    # Step B: Lightsail Tick 1 -> scopes legacy + admits post-cutoff + triggers + writes outbox job.json
    tick1 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        trigger_config=TriggerConfig(min_new_specimens=30, min_classes=6, min_domains=2, min_dev_val_specimens=6),
    )

    assert tick1["status"] == "ok"
    assert tick1["scoping"]["historical_not_prospective"] == 1
    assert tick1["scoping"]["prospective_candidates"] == 1
    assert tick1["scoping"]["integrity_failures"] == 0
    assert tick1["trigger"]["should_trigger"] is True
    assert tick1["trigger"]["new_eligible_specimens"] == 30
    assert tick1["trigger"]["dev_val_specimens"] == 6
    assert tick1["routing"]["selected_target"] == ComputeTarget.MAC_STUDIO_MPS.value
    assert tick1["routing"]["escalation_required"] is False
    run_id = tick1["enqueued_run_id"]
    assert run_id is not None
    assert len(tick1["dispatched_bundles"]) == 1

    # Verify dispatch outbox job.json contents & zero LOCKED_FINAL_EVALUATION leakage
    job_bundle_path = Path(tick1["dispatched_bundles"][0])
    assert job_bundle_path.exists()
    job_doc = json.loads(job_bundle_path.read_text(encoding="utf-8"))
    assert job_doc["run_id"] == run_id
    assert job_doc["hf_revision"] == POST_CUTOFF_SHA
    assert job_doc["manifest_sha256"] == _sha256_file(Path(job_doc["manifest_path"]))
    assert len(job_doc["train_specimen_ids"]) == 30
    assert len(job_doc["dev_val_specimen_ids"]) == 6
    assert set(job_doc["train_specimen_ids"]).isdisjoint(set(job_doc["dev_val_specimen_ids"]))
    assert job_doc["candidate_only"] is True
    assert job_doc["allow_auto_promote"] is False
    assert job_doc["checkpoint_path"]

    # Confirm LOCKED_FINAL_EVALUATION specimens never appear in train or dev-val job lists
    prosp_manifest = json.loads(Path(job_doc["manifest_path"]).read_text(encoding="utf-8"))
    locked_sids = {
        ep["physical_specimen_id"]
        for ep in prosp_manifest["admitted_episodes"]
        if ep["partition"] == "LOCKED_FINAL_EVALUATION"
    }
    assert len(locked_sids) == 6
    assert locked_sids.isdisjoint(set(job_doc["train_specimen_ids"]))
    assert locked_sids.isdisjoint(set(job_doc["dev_val_specimen_ids"]))

    # Step C: Mac Studio Worker polls outbox -> routes to mac_studio_mps -> trains real candidate .npz -> pushes inbox
    def _fast_mps_candidate_trainer(
        *,
        manifest_path: Path,
        shifts_dir: Path,
        out_npz: Path,
        checkpoint_path: Path,
        run_id: str,
        dataset_fingerprint: str,
        compute_target: str,
        epochs: int,
        max_threads: int,
    ) -> dict:
        assert compute_target == ComputeTarget.MAC_STUDIO_MPS.value
        loaded = load_prospective_manifest(manifest_path, shifts_dirs=[shifts_dir])
        train_bread, _neg, _audit = select_eligible_train_episodes(
            loaded["episodes"], forbidden_sha256s=loaded.get("forbidden_holdout_sha256s")
        )
        model = MechanicalFeatureBaseline.fit_from_episodes(train_bread, class_names=CANONICAL_6_CLASSES)
        model.save(out_npz)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("ckpt_ok", encoding="utf-8")
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "checkpoint_path": str(checkpoint_path),
            "compute_target": compute_target,
            "n_train_episodes": len(train_bread),
            "champion_promoted": False,
        }

    poll_res = run_studio_worker_poll(
        bridge=bridge,
        work_dir=studio_work,
        max_threads=4,
        compute_probe=mps_probe,
        local_trainer=_fast_mps_candidate_trainer,
    )
    assert poll_res["status"] == "completed"
    assert poll_res["processed_run_id"] == run_id
    assert poll_res["compute_target"] == ComputeTarget.MAC_STUDIO_MPS.value

    # Step D: Lightsail Tick 2 -> ingests result, runs REAL clp_eval.py vs Gen 5 + B'/C'/E' + Mechanical Baseline
    tick2 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        gen5_path=REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
        compare_round2_refs=True,
        n_bootstrap=50,
    )

    assert tick2["status"] == "ok"
    assert len(tick2["ingested_results"]) == 1
    ing = tick2["ingested_results"][0]
    assert ing["run_id"] == run_id
    assert ing["action"] == "completed_and_evaluated"

    eval_sum = ing["eval_summary"]
    assert eval_sum["split_role"] == "DEVELOPMENT_VALIDATION"
    assert eval_sum["holdout_leakage_checked"] is True
    assert eval_sum["champion_promoted"] is False
    assert eval_sum["gen5_pretraining_overlap_disclosure"]["historical_overlap_ratio"] == "358/475"
    models_evaluated = set(eval_sum["models_evaluated"])
    assert f"candidate_{run_id}" in models_evaluated
    assert "gen5_frozen" in models_evaluated
    assert "mechanical_baseline" in models_evaluated
    assert "b_prime_finetune" in models_evaluated
    assert "c_prime_finetune" in models_evaluated
    assert "e_prime_finetune" in models_evaluated
    assert eval_sum["active_learning_instructions_id_count"] >= 1
    assert Path(eval_sum["worker_tasks_path"]).exists()
    assert Path(eval_sum["eval_report_path"]).exists()

    dash2 = tick2["dashboard"]
    assert dash2["training"]["total_completed_runs"] == 1
    assert dash2["performance"]["champion_promoted"] is False
    assert dash2["data"]["integrity_failures"] == 0
    assert dash2["data"]["historical_not_prospective"] == 1
    assert dash2["data"]["prospective_candidates"] == 1

    # Step E: Lightsail Tick 3 (idempotency check) -> no duplicate job, no re-ingestion
    tick3 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert tick3["ingested_results"] == []
    assert tick3["enqueued_run_id"] is None
    assert tick3["trigger"]["duplicate_fingerprint"] is True
    assert tick3["trigger"]["new_eligible_specimens"] == 0


# ---------------------------------------------------------------------------
# 4. Fallback Routing & Escalation (Colab -> Studio MPS -> CPU -> WAITING_FOR_GPU)
# ---------------------------------------------------------------------------


def test_fallback_routing_and_waiting_for_gpu_escalation_when_both_unavailable(tmp_path):
    state_dir = tmp_path / "clp"
    inbox = tmp_path / "inbox"
    studio_work = tmp_path / "studio_work"

    _build_post_cutoff_prospective_shift_zip(
        inbox / "shifts" / "2027-01-02" / "shift_01.zip",
        recorded_at_utc="2027-01-02T09:00:00Z",
    )

    # Case 1: No Studio heartbeat + Colab unavailable -> WAITING_FOR_GPU + escalation_required=True
    tick_no_hb = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert tick_no_hb["routing"]["selected_target"] == ComputeTarget.NONE.value
    assert tick_no_hb["routing"]["job_state_hint"] == JobState.WAITING_FOR_GPU.value
    assert tick_no_hb["routing"]["escalation_required"] is True
    assert tick_no_hb["dashboard"]["health"]["status"] == "waiting_for_gpu"
    assert tick_no_hb["dashboard"]["health"]["escalation_required"] is True
    run_id = tick_no_hb["enqueued_run_id"]
    assert run_id is not None

    # Case 2: Stale Studio heartbeat (older than max_age_s) -> still WAITING_FOR_GPU + escalation
    hb_path = state_dir / "dispatch" / "heartbeats" / "studio_worker.json"
    stale_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
    atomic_write_json(
        hb_path,
        {
            "timestamp_utc": stale_ts,
            "worker_host": "mac-studio-stale",
            "colab_available": False,
            "torch_available": True,
            "mps_available": True,
            "cpu_available": True,
            "load_avg_1m": 1.0,
            "cpu_count": 16,
            "available_ram_gb": 32.0,
        },
    )
    hb_stale = read_studio_heartbeat(hb_path, max_age_s=1200.0)
    assert hb_stale["fresh"] is False
    probe_stale = build_outbox_compute_probe(heartbeat_info=hb_stale)
    decision_stale = select_compute_target(probe_stale, allow_local_fallback=True)
    assert decision_stale.job_state_hint == JobState.WAITING_FOR_GPU.value
    assert decision_stale.escalation_required is True

    # Case 3: Studio heartbeat fresh with Colab failing at runtime -> falls back cleanly to Studio MPS
    bridge = LocalBridge(state_dir)
    colab_and_mps_probe = ComputeProbeResult(
        colab_available=True,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=16,
        available_ram_gb=48.0,
    )

    def _failing_colab(**_kwargs):
        raise RuntimeError("colab_quota_exhausted")

    def _stub_mps_trainer(**kwargs):
        out_npz = Path(kwargs["out_npz"])
        out_npz.write_bytes(b"fake_npz_for_routing_test")
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "compute_target": kwargs["compute_target"],
            "champion_promoted": False,
        }

    poll_fb = run_studio_worker_poll(
        bridge=bridge,
        work_dir=studio_work,
        compute_probe=colab_and_mps_probe,
        colab_runner=_failing_colab,
        local_trainer=_stub_mps_trainer,
    )
    assert poll_fb["status"] == "completed"
    assert poll_fb["compute_target"] == ComputeTarget.MAC_STUDIO_MPS.value
    assert "colab_quota_exhausted" in poll_fb["result"]["metrics"]["fallback_from_colab_reason"]

    # Case 4: Both Colab and Studio unavailable on Studio worker -> WAITING_FOR_GPU + escalation
    state_dir_2 = tmp_path / "clp_wait"
    tick_wait = run_production_clp_tick(
        state_dir=state_dir_2,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    run_id_2 = tick_wait["enqueued_run_id"]
    unavailable_probe = ComputeProbeResult(
        colab_available=False,
        torch_available=False,
        mps_available=False,
        cpu_available=False,
        load_avg_1m=16.0,
        cpu_count=4,
        available_ram_gb=0.5,
    )
    poll_wait = run_studio_worker_poll(
        bridge=LocalBridge(state_dir_2),
        work_dir=tmp_path / "studio_work_2",
        compute_probe=unavailable_probe,
    )
    assert poll_wait["status"] == "waiting_for_gpu"
    assert poll_wait["processed_run_id"] == run_id_2
    assert poll_wait["result"]["escalation_required"] is True
    assert poll_wait["result"]["checkpoint_path"]


# ---------------------------------------------------------------------------
# 5. Staging Isolation & Systemd Template Unit + LaunchAgent Plist Contracts
# ---------------------------------------------------------------------------


def test_staging_isolation_end_to_end_and_deploy_unit_contracts(tmp_path):
    # 5a. Verify template unit, prod unit, and launchd plist contracts
    prod_svc = (REPO_ROOT / "deploy" / "paxini-clp-loop.service").read_text(encoding="utf-8")
    tmpl_svc = (REPO_ROOT / "deploy" / "paxini-clp-loop@.service").read_text(encoding="utf-8")
    tmpl_tmr = (REPO_ROOT / "deploy" / "paxini-clp-loop@.timer").read_text(encoding="utf-8")
    plist_bytes = (REPO_ROOT / "deploy" / "com.paxini.clp-studio-worker.plist").read_bytes()

    assert "--production-chain" in prod_svc
    assert "--no-local-fallback" not in prod_svc
    assert "--historical-splits" in prod_svc
    assert "partition_6class_conservative_f5e872b4.json" in prod_svc
    assert "--dispatch-mode outbox" in prod_svc

    assert "--instance %i" in tmpl_svc
    assert "--production-chain" in tmpl_svc
    assert "--no-local-fallback" not in tmpl_svc
    assert "/var/lib/paxini/clp-%i" in tmpl_svc
    assert "/var/lib/paxini/state/clp_service_%i.lock" in tmpl_svc
    assert "PAXINI_ALLOW_AUTO_PROMOTE=0" in tmpl_svc
    assert "PAXINI_CLP_CANDIDATE_ONLY=1" in tmpl_svc
    assert "Unit=paxini-clp-loop@%i.service" in tmpl_tmr

    plist = plistlib.loads(plist_bytes)
    assert plist["Label"] == "com.paxini.clp-studio-worker"
    assert int(plist["StartInterval"]) == 300
    assert plist["EnvironmentVariables"]["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert plist["EnvironmentVariables"]["PAXINI_CLP_CANDIDATE_ONLY"] == "1"
    assert int(plist["EnvironmentVariables"]["OMP_NUM_THREADS"]) <= 8
    prog_args = plist["ProgramArguments"]
    assert "--bridge-mode" in prog_args
    assert prog_args[prog_args.index("--bridge-mode") + 1] == "git"
    assert "--git-branch" in prog_args
    assert prog_args[prog_args.index("--git-branch") + 1] == DISPATCH_BRANCH_DEFAULT
    plist_instances = [
        prog_args[i + 1] for i, tok in enumerate(prog_args[:-1]) if tok == "--instance"
    ]
    assert "production" in plist_instances
    assert "staging" in plist_instances

    sync_svc = (REPO_ROOT / "deploy" / "paxini-clp-dispatch-sync.service").read_text(encoding="utf-8")
    sync_tmr = (REPO_ROOT / "deploy" / "paxini-clp-dispatch-sync.timer").read_text(encoding="utf-8")
    assert "User=ubuntu" in sync_svc
    assert "clp_dispatch_git_sync.py" in sync_svc
    assert "--branch clp-dispatch" in sync_svc
    assert "--use-sudo" in sync_svc
    assert "production=/var/lib/paxini/clp" in sync_svc
    assert "staging=/var/lib/paxini/clp-staging" in sync_svc
    assert "Unit=paxini-clp-dispatch-sync.service" in sync_tmr

    # 5b. Staging instance refuses production inbox, subdirectories, AND symlinks to production inbox
    with pytest.raises(ValueError, match="Staging instance refused"):
        resolve_instance_paths(
            instance="staging",
            state_dir=tmp_path / "clp-staging",
            shifts_dir=Path("/var/lib/paxini/data/inbox"),
            dashboard_out=None,
            staging=False,
        )
    with pytest.raises(ValueError, match="Staging instance refused"):
        resolve_instance_paths(
            instance="staging",
            state_dir=tmp_path / "clp-staging",
            shifts_dir=Path("/var/lib/paxini/data/inbox/shifts/2027-01-02"),
            dashboard_out=None,
            staging=False,
        )
    fake_prod_inbox = tmp_path / "prod_inbox"
    (fake_prod_inbox / "shifts" / "2027-01-02").mkdir(parents=True)
    symlink_to_prod = tmp_path / "sneaky_link"
    symlink_to_prod.symlink_to(fake_prod_inbox / "shifts" / "2027-01-02")
    with pytest.raises(ValueError, match="Staging instance refused"):
        resolve_instance_paths(
            instance="staging",
            state_dir=tmp_path / "clp-staging",
            shifts_dir=symlink_to_prod,
            dashboard_out=None,
            staging=False,
            production_shifts_dir=fake_prod_inbox,
        )

    # 5b-ii. Verify .gitattributes locks historical manifests to LF without changing expected SHA-256
    gitattrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "reports/ws_b/manifests/*.json text eol=lf" in gitattrs
    assert _sha256_file(DEFAULT_HISTORICAL_SPLITS_PATH) == HISTORICAL_SPLIT_SHA256

    # 5c. Run real synthetic staging fixture (>=30 TRAIN specimens) through --instance staging
    prod_state = tmp_path / "prod_clp"
    stg_root = tmp_path / "staging_fixture"
    stg_state = tmp_path / "clp-staging"
    generate_staging_fixture(stg_root)

    rc = clp_loop_main(
        [
            "--instance",
            "staging",
            "--production-chain",
            "--state-dir",
            str(stg_state),
            "--shifts-dir",
            str(stg_root / "shifts"),
            "--hf-revision",
            POST_CUTOFF_SHA,
            "--dispatch-mode",
            "outbox",
            "--trigger-min-specimens",
            "30",
        ]
    )
    assert rc == 0
    assert not prod_state.exists(), "Staging run must NEVER create or mutate production state dir!"
    stg_dash = json.loads((stg_state / "dashboard.json").read_text(encoding="utf-8"))
    assert stg_dash["staging"] is True
    assert stg_dash["data"]["integrity_failures"] == 0
    assert stg_dash["data"]["new_eligible_specimens"] == 30
    assert stg_dash["data"]["trigger_ready"] is True
    assert stg_dash["training"]["queue_depth"] == 1

    # Also verify clp_production_tick.py wrapper CLI works cleanly
    rc2 = clp_production_tick_main(
        [
            "--instance",
            "staging",
            "--state-dir",
            str(stg_state),
            "--shifts-dir",
            str(stg_root / "shifts"),
            "--hf-revision",
            POST_CUTOFF_SHA,
            "--dispatch-mode",
            "outbox",
            "--trigger-min-specimens",
            "30",
        ]
    )
    assert rc2 == 0


# ---------------------------------------------------------------------------
# 6. Windows Compatibility (Zero Unconditional POSIX-Only Top-Level Imports)
# ---------------------------------------------------------------------------


def test_clp_production_modules_have_no_unconditional_posix_only_imports():
    posix_only_modules = {"fcntl", "pwd", "grp", "termios", "resource", "posix", "pty", "tty"}
    targets = [
        REPO_ROOT / "paxini_grip" / "clp_production.py",
        REPO_ROOT / "paxini_grip" / "clp_queue.py",
        REPO_ROOT / "paxini_grip" / "clp_evaluator.py",
        REPO_ROOT / "scripts" / "clp_dispatch_git_sync.py",
        REPO_ROOT / "scripts" / "clp_loop.py",
        REPO_ROOT / "scripts" / "clp_production_tick.py",
        REPO_ROOT / "scripts" / "clp_studio_worker.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # Inspect top-level statements only (guarded try/except or `if os.name != "nt":` inside functions are allowed)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in posix_only_modules, (
                        f"Unconditional POSIX-only import {root_mod!r} in {path}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in posix_only_modules, (
                    f"Unconditional POSIX-only import {root_mod!r} in {path}:{node.lineno}"
                )


# ---------------------------------------------------------------------------
# 7. G6 Repair Regressions: Real-Writer Legacy Scoping, Public-Safe Git
#    Control-Plane Bridge, Idempotent Ingestion, Head-of-Line Starvation,
#    Frozen Job-to-Manifest Binding & Restart-Safe Archive Verification
# ---------------------------------------------------------------------------


def _write_real_writer_shift_zip(
    zip_path: Path,
    *,
    packed_at_utc: str | None = None,
    updated_at_utc: str | None = None,
    hf_revision_stamp: str | None = None,
    episode_raw_shas: list[str] | None = None,
) -> Path:
    """Create a shift zip using the REAL writer layout: packed_at_utc in shift_meta.json,
    updated_at_utc in manifest.json, object_label/ground_truth_label keys, NO recorded_at_utc.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    raw_shas = episode_raw_shas if episode_raw_shas is not None else ["a" * 64, "b" * 64]
    episodes = []
    for i, rsha in enumerate(raw_shas):
        ep: dict = {
            "episode_id": f"ep_{i + 1:04d}",
            "object_label": "baguette|verified_fresh",
            "ground_truth_label": "baguette|verified_fresh",
            "npz_file": f"episodes/ep_{i + 1:04d}.npz",
            "meta_file": f"episodes/ep_{i + 1:04d}_meta.json",
        }
        if rsha:
            ep["raw_tactile_sha256"] = rsha
        episodes.append(ep)

    shift_meta: dict = {
        "schema": "paxini_factory_shift_v2",
        "shift_id": zip_path.stem,
        "worker_id": "glove_win_02",
    }
    if packed_at_utc is not None:
        shift_meta["packed_at_utc"] = packed_at_utc
    if hf_revision_stamp is not None:
        shift_meta["hf_revision"] = hf_revision_stamp

    manifest: dict = {
        "schema": "paxini_shift_manifest_v1",
        "episodes": episodes,
    }
    if updated_at_utc is not None:
        manifest["updated_at_utc"] = updated_at_utc
    if hf_revision_stamp is not None:
        manifest["hf_revision"] = hf_revision_stamp

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("shift_meta.json", json.dumps(shift_meta, indent=2))
        zf.writestr("4f/manifest.json", json.dumps(manifest, indent=2))
    return zip_path


def test_g6_legacy_scoping_real_writer_layout_never_hides_post_cutoff_shifts(tmp_path):
    inbox = tmp_path / "inbox"
    reg_dir = tmp_path / "registry"

    # Compact date extraction must NEVER match hex inside content-addressed filenames
    assert _extract_path_date("shifts/sid_ab20261105cd.zip") is None
    assert _extract_path_date("shifts/20261231_glove_win_02.zip") == datetime(2026, 12, 31, tzinfo=timezone.utc)
    assert _extract_path_date("shifts/2027-01-02/shift_x.zip") == datetime(2027, 1, 2, tzinfo=timezone.utc)

    # Case 1: Undated post-cutoff archive packed 2027-01-02 (no recorded_at_utc) under frozen f5e872b4 inbox rev
    _write_real_writer_shift_zip(
        inbox / "shifts" / "undated_shift_post_cutoff.zip",
        packed_at_utc="2027-01-02T04:10:00.123+00:00",
        updated_at_utc="2027-01-02T04:09:50Z",
    )

    # Case 2: Post-cutoff dir with per-archive hf_revision=f5e872b4 stamp -> MUST still be prospective
    _write_real_writer_shift_zip(
        inbox / "shifts" / "2027-01-02" / "stamped_f5e872b4.zip",
        packed_at_utc="2027-01-02T05:00:00Z",
        updated_at_utc="2027-01-02T05:00:00Z",
        hf_revision_stamp=HISTORICAL_HF_REVISION,
    )

    # Case 3: Hex filename containing 20261105 with post-cutoff packed time -> MUST be prospective
    _write_real_writer_shift_zip(
        inbox / "shifts" / "sid_ab20261105cd.zip",
        packed_at_utc="2027-01-02T06:00:00Z",
        updated_at_utc="2027-01-02T06:00:00Z",
    )

    # Case 4: Real legacy archive naming 20261231_glove_win_02.zip -> MUST remain HISTORICAL_NOT_PROSPECTIVE
    _write_real_writer_shift_zip(
        inbox / "shifts" / "20261231_glove_win_02.zip",
        packed_at_utc="2026-12-31T23:55:00Z",
        updated_at_utc="2026-12-31T23:50:00Z",
    )

    # Case 5: Undated archive with NO timestamps where EVERY episode matches canonical historical split -> historical
    hist_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    hist_shas = [
        hist_doc["splits"]["train"][0]["raw_tactile_sha256"],
        hist_doc["splits"]["train"][1]["raw_tactile_sha256"],
    ]
    _write_real_writer_shift_zip(
        inbox / "shifts" / "undated_all_historical.zip",
        packed_at_utc=None,
        updated_at_utc=None,
        episode_raw_shas=hist_shas,
    )

    # Case 6: Undated archive with NO date evidence and non-historical episodes -> fail toward PROSPECTIVE_CANDIDATE
    _write_real_writer_shift_zip(
        inbox / "shifts" / "undated_no_dates_new.zip",
        packed_at_utc=None,
        updated_at_utc=None,
        episode_raw_shas=["f" * 64],
    )

    res = scope_inbox_archives(
        inbox,
        registry_dir=reg_dir,
        hf_revision=HISTORICAL_HF_REVISION,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
        is_staging=False,
    )
    by_rel = {d.archive_rel_path: d.decision for d in res.decisions}
    assert res.integrity_failures == 0
    assert by_rel["shifts/undated_shift_post_cutoff.zip"] == DECISION_PROSPECTIVE_CANDIDATE
    assert by_rel["shifts/2027-01-02/stamped_f5e872b4.zip"] == DECISION_PROSPECTIVE_CANDIDATE
    assert by_rel["shifts/sid_ab20261105cd.zip"] == DECISION_PROSPECTIVE_CANDIDATE
    assert by_rel["shifts/20261231_glove_win_02.zip"] == DECISION_HISTORICAL_NOT_PROSPECTIVE
    assert by_rel["shifts/undated_all_historical.zip"] == DECISION_HISTORICAL_NOT_PROSPECTIVE
    assert by_rel["shifts/undated_no_dates_new.zip"] == DECISION_PROSPECTIVE_CANDIDATE


def test_g6_git_control_plane_e2e_public_repo_safety_and_reference_hf_transfer(tmp_path):
    """End-to-end test using a local bare git repo + HF local mirror:
    Lightsail tick -> clp_dispatch_git_sync publishes ONLY control job.json ->
    Studio worker git mode downloads referenced archive by SHA-256, trains & evaluates locally ->
    pushes ONLY small result.json + heartbeat -> sync installs -> Lightsail tick 2 ingests & updates dashboard.
    Verifies ZERO .zip, .npz, .pt, manifests, or locked-eval IDs exist anywhere in the git tree/history.
    """
    import subprocess

    bare_remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare_remote)], check=True, capture_output=True)

    lightsail_inbox = tmp_path / "lightsail_inbox"
    lightsail_state = tmp_path / "lightsail_clp"
    lightsail_clone = tmp_path / "lightsail_git_clone"
    studio_work = tmp_path / "studio_work"
    studio_clone = tmp_path / "studio_git_clone"
    hf_mirror = tmp_path / "hf_mirror"

    # Create post-cutoff shift archive in Lightsail FLAT inbox layout (`shifts/<filename>.zip`)
    # AND mirror it into HF in the DATED layout (`shifts/YYYY-MM-DD/<filename>.zip`) at POST_CUTOFF_SHA
    flat_rel_shift = "shifts/shift_git_e2e.zip"
    dated_hf_rel_shift = "shifts/2027-01-02/shift_git_e2e.zip"
    shift_zip = _build_post_cutoff_prospective_shift_zip(
        lightsail_inbox / flat_rel_shift,
        recorded_at_utc="2027-01-02T10:00:00Z",
        seed=20270109,
    )
    mirror_dst = hf_mirror / POST_CUTOFF_SHA / dated_hf_rel_shift
    mirror_dst.parent.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(shift_zip, mirror_dst)

    # Step 1: Studio publishes fresh heartbeat over git clp-dispatch branch
    mps_probe = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=16,
        available_ram_gb=48.0,
    )
    git_bridge = GitDispatchBridge(
        repo_url=str(bare_remote),
        clone_dir=studio_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instance="production",
        hf_local_mirror=hf_mirror,
    )
    git_bridge.push_heartbeat(build_studio_heartbeat_payload(mps_probe, worker_host="mac-studio-git"))

    # Step 2: Lightsail git sync pulls heartbeat into Lightsail dispatch/heartbeats
    sync0 = run_git_dispatch_sync(
        repo_url=str(bare_remote),
        clone_dir=lightsail_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": lightsail_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert sync0["status"] == "ok"
    assert "production/studio_worker.json" in sync0["installed_heartbeats"]

    # Step 3: Lightsail Tick 1 admits shift from FLAT inbox, enqueues job, writes local outbox job.json
    tick1 = run_production_clp_tick(
        state_dir=lightsail_state,
        shifts_dir=lightsail_inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        trigger_config=TriggerConfig(min_new_specimens=30, min_classes=6, min_domains=2, min_dev_val_specimens=6),
    )
    run_id = tick1["enqueued_run_id"]
    assert run_id is not None

    # Step 4: Lightsail git sync resolves flat inbox -> dated HF path (basename + sha256)
    # and publishes ONLY sanitized control job.json (with hf_path) to clp-dispatch
    sync1 = run_git_dispatch_sync(
        repo_url=str(bare_remote),
        clone_dir=lightsail_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": lightsail_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert sync1["status"] == "ok"
    assert sync1["pushed"] is True
    assert f"production/{run_id}" in sync1["published_jobs"]

    # Verify resolved dated hf_path is stored in job.json control metadata on clp-dispatch
    published_job = json.loads(
        (lightsail_clone / "production" / "outbox" / run_id / "job.json").read_text(encoding="utf-8")
    )
    assert published_job["prospective_archives"] == [flat_rel_shift]
    assert published_job["hf_path"] == dated_hf_rel_shift
    assert published_job["archive_hf_paths"] == {flat_rel_shift: dated_hf_rel_shift}
    assert published_job["hf_archives"][0]["hf_path"] == dated_hf_rel_shift

    # Idempotency: immediate re-run makes no duplicate commit
    sync1_again = run_git_dispatch_sync(
        repo_url=str(bare_remote),
        clone_dir=lightsail_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": lightsail_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert sync1_again["pushed"] is False

    # Step 5: Studio worker polls in git mode -> downloads archive from HF mirror -> verifies SHA ->
    # trains locally -> runs real clp_eval locally on Studio -> pushes ONLY result.json (no weights!)
    def _fast_studio_trainer(
        *,
        manifest_path: Path,
        shifts_dir: Path,
        out_npz: Path,
        checkpoint_path: Path,
        run_id: str,
        dataset_fingerprint: str,
        compute_target: str,
        epochs: int,
        max_threads: int,
        train_specimen_ids: list[str],
        dev_val_specimen_ids: list[str],
        train_dev_val_fingerprint: str,
    ) -> dict:
        assert len(train_specimen_ids) == 30
        assert len(dev_val_specimen_ids) == 6
        assert set(train_specimen_ids).isdisjoint(set(dev_val_specimen_ids))
        assert train_dev_val_fingerprint
        loaded = load_prospective_manifest(manifest_path, shifts_dirs=[shifts_dir])
        train_bread, _neg, _audit = select_eligible_train_episodes(
            loaded["episodes"], forbidden_sha256s=loaded.get("forbidden_holdout_sha256s")
        )
        # Verify zero LOCKED_FINAL_EVALUATION specimens ever entered Studio's local working manifest
        all_parts = {str(ep.get("partition") or "") for ep in loaded["episodes"]}
        assert "LOCKED_FINAL_EVALUATION" not in all_parts
        model = MechanicalFeatureBaseline.fit_from_episodes(train_bread, class_names=CANONICAL_6_CLASSES)
        model.save(out_npz)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("ckpt_git_ok", encoding="utf-8")
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "checkpoint_path": str(checkpoint_path),
            "compute_target": compute_target,
            "n_train_episodes": len(train_bread),
            "champion_promoted": False,
        }

    poll = run_studio_worker_poll(
        bridge=git_bridge,
        work_dir=studio_work,
        max_threads=4,
        compute_probe=mps_probe,
        local_trainer=_fast_studio_trainer,
        gen5_path=REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
        compare_round2_refs=True,
        n_bootstrap=30,
    )
    assert poll["status"] == "completed"
    assert poll["processed_run_id"] == run_id
    assert poll["eval_summary"] is not None
    assert poll["eval_summary"]["split_role"] == "DEVELOPMENT_VALIDATION"
    assert poll["eval_summary"]["holdout_leakage_checked"] is True
    assert poll["eval_summary"]["champion_promoted"] is False
    # Candidate weights remain strictly local on Studio
    assert (studio_work / "jobs" / run_id / "candidate.npz").exists()

    # CRITICAL PUBLIC-REPO SAFETY CHECK: inspect EVERY object ever committed to bare remote
    branches = subprocess.check_output(
        ["git", "--git-dir", str(bare_remote), "for-each-ref", "--format=%(refname:short)", "refs/heads"],
        text=True,
    ).splitlines()
    assert branches == [DISPATCH_BRANCH_DEFAULT], f"Expected only clp-dispatch branch, got {branches}"

    tree_files = subprocess.check_output(
        ["git", "--git-dir", str(bare_remote), "ls-tree", "-r", "--name-only", DISPATCH_BRANCH_DEFAULT],
        text=True,
    ).splitlines()
    assert tree_files, "Expected control metadata JSON files on clp-dispatch"
    for fpath in tree_files:
        low = fpath.lower()
        assert not low.endswith((".zip", ".npz", ".pt", ".pth", ".npy")), f"Forbidden artifact in git tree: {fpath}"
        assert "manifest" not in low, f"Forbidden manifest in git tree: {fpath}"
        assert low.endswith(".json"), f"Unexpected non-JSON file in git tree: {fpath}"

    # Verify validate_git_dispatch_tree FAILS CLOSED if forbidden files appear in the tree
    for bad_name in ("evil.zip", "candidate.npz", "checkpoint.pt", "prospective_manifest_abc.json"):
        bad_dir = tmp_path / f"bad_tree_{bad_name}"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / bad_name).write_bytes(b"bad")
        with pytest.raises(ValueError):
            validate_git_dispatch_tree(bad_dir)

    # Step 6: Lightsail git sync fetches result.json into Lightsail dispatch/inbox
    sync2 = run_git_dispatch_sync(
        repo_url=str(bare_remote),
        clone_dir=lightsail_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": lightsail_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert f"production/{run_id}" in sync2["installed_results"]
    assert not (lightsail_state / "dispatch" / "inbox" / run_id / "candidate.npz").exists()

    # Step 7: Lightsail Tick 2 ingests Studio eval summary, marks job COMPLETED, writes dashboard.json
    tick2 = run_production_clp_tick(
        state_dir=lightsail_state,
        shifts_dir=lightsail_inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert len(tick2["ingested_results"]) == 1
    assert tick2["ingested_results"][0]["action"] == "completed_and_evaluated"
    dash2 = tick2["dashboard"]
    assert dash2["training"]["total_completed_runs"] == 1
    assert dash2["performance"]["champion_promoted"] is False
    ev_dash = dash2["performance"]["latest_eval_summary"]
    assert ev_dash["split_role"] == "DEVELOPMENT_VALIDATION"
    assert "gen5_frozen" in ev_dash["models_evaluated"]
    assert "mechanical_baseline" in ev_dash["models_evaluated"]
    assert ev_dash["active_learning_instructions_id_count"] >= 1


def test_g6_result_ingestion_idempotent_no_retry_burn_and_stale_running_recovers(tmp_path):
    inbox = tmp_path / "inbox"
    state_dir = tmp_path / "clp"
    _build_post_cutoff_prospective_shift_zip(
        inbox / "shifts" / "2027-01-02" / "shift_idem.zip",
        recorded_at_utc="2027-01-02T08:00:00Z",
        seed=20270110,
    )
    hb_path = state_dir / "dispatch" / "heartbeats" / "studio_worker.json"
    atomic_write_json(
        hb_path,
        build_studio_heartbeat_payload(
            ComputeProbeResult(
                colab_available=False,
                torch_available=True,
                mps_available=True,
                cpu_available=True,
                load_avg_1m=1.0,
                cpu_count=16,
                available_ram_gb=32.0,
            )
        ),
    )

    t1 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    run_id = t1["enqueued_run_id"]
    assert run_id is not None

    # 1. Single FAILED_RETRYABLE result.json must increment retry_count ONCE (not burn retries across ticks)
    res_path = state_dir / "dispatch" / "inbox" / run_id / "result.json"
    atomic_write_json(
        res_path,
        {
            "schema": DISPATCH_RESULT_SCHEMA,
            "run_id": run_id,
            "status": JobState.FAILED_RETRYABLE.value,
            "compute_target": ComputeTarget.MAC_STUDIO_MPS.value,
            "error": "transient_oom",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "champion_promoted": False,
        },
    )
    t2 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert len(t2["ingested_results"]) == 1
    assert res_path.with_name(RESULT_CONSUMED_MARKER).exists()
    q = CLPQueue(state_dir, staging=False)
    assert q.get_job(run_id).retry_count == 1
    assert q.get_job(run_id).state == JobState.FAILED_RETRYABLE.value

    # Re-running tick with the SAME result.json MUST NOT reprocess or burn retry #2
    t3 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert t3["ingested_results"] == []
    assert q.get_job(run_id).retry_count == 1

    # 2. Stale RUNNING result.json must NOT keep refreshing heartbeat on later ticks -> recover_stale_jobs recovers it
    stale_time = datetime.now(timezone.utc) - timedelta(hours=2)
    atomic_write_json(
        res_path,
        {
            "schema": DISPATCH_RESULT_SCHEMA,
            "run_id": run_id,
            "status": JobState.RUNNING.value,
            "compute_target": ComputeTarget.MAC_STUDIO_MPS.value,
            "updated_at_utc": stale_time.isoformat(timespec="seconds"),
            "champion_promoted": False,
        },
    )
    # First tick ingests RUNNING (anchored to stale_time) and stale recovery triggers cleanly
    t4 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        stale_timeout_s=1800.0,
    )
    assert run_id in t4["recovered_run_ids"]
    # Next tick with same RUNNING result.json does NOT re-ingest or re-enter RUNNING
    t5 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        stale_timeout_s=1800.0,
    )
    assert t5["ingested_results"] == []
    assert q.get_job(run_id).state != JobState.RUNNING.value


def test_g6_studio_worker_avoids_head_of_line_starvation(tmp_path):
    state_dir = tmp_path / "clp"
    work_dir = tmp_path / "studio_work"
    bridge = LocalBridge(state_dir)

    # Job 1: already COMPLETED in inbox -> must be skipped
    atomic_write_json(
        state_dir / "dispatch" / "outbox" / "run_01_done" / "job.json",
        {"run_id": "run_01_done", "state": "PENDING"},
    )
    atomic_write_json(
        state_dir / "dispatch" / "inbox" / "run_01_done" / "result.json",
        {"run_id": "run_01_done", "status": "COMPLETED"},
    )

    # Job 2: broken pull (missing manifest file) -> must fail gracefully, record error, and continue
    atomic_write_json(
        state_dir / "dispatch" / "outbox" / "run_02_bad_pull" / "job.json",
        {
            "run_id": "run_02_bad_pull",
            "state": "PENDING",
            "manifest_path": str(tmp_path / "does_not_exist.json"),
            "shifts_dir": str(tmp_path / "shifts"),
        },
    )

    # Job 3: valid job -> MUST be processed in the same poll tick despite Job 1 & Job 2 ahead of it
    good_man = tmp_path / "good_manifest.json"
    atomic_write_json(
        good_man,
        {
            "dataset_fingerprint": "aa" * 32,
            "admitted_episodes": [],
        },
    )
    good_shifts = tmp_path / "good_shifts"
    good_shifts.mkdir()
    atomic_write_json(
        state_dir / "dispatch" / "outbox" / "run_03_good" / "job.json",
        {
            "run_id": "run_03_good",
            "state": "PENDING",
            "hf_revision": POST_CUTOFF_SHA,
            "dataset_fingerprint": "aa" * 32,
            "manifest_path": str(good_man),
            "manifest_sha256": _sha256_file(good_man),
            "shifts_dir": str(good_shifts),
            "train_specimen_ids": ["S1"],
            "dev_val_specimen_ids": ["S2"],
        },
    )

    mps_probe = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=16,
        available_ram_gb=32.0,
    )

    def _stub_trainer(**kwargs):
        out_npz = Path(kwargs["out_npz"])
        out_npz.write_bytes(b"ok_candidate")
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "compute_target": kwargs["compute_target"],
            "champion_promoted": False,
        }

    poll = run_studio_worker_poll(
        bridge=bridge,
        work_dir=work_dir,
        compute_probe=mps_probe,
        local_trainer=_stub_trainer,
    )
    assert poll["status"] == "completed"
    assert poll["processed_run_id"] == "run_03_good"
    assert any(e["run_id"] == "run_02_bad_pull" for e in poll["skipped_errors"])
    bad_res = json.loads((state_dir / "dispatch" / "inbox" / "run_02_bad_pull" / "result.json").read_text())
    assert bad_res["status"] == JobState.FAILED_RETRYABLE.value


def test_g6_frozen_job_manifest_binding_and_content_stable_snapshot(tmp_path):
    inbox = tmp_path / "inbox"
    state_dir = tmp_path / "clp"
    _build_post_cutoff_prospective_shift_zip(
        inbox / "shifts" / "2027-01-02" / "shift_a.zip",
        recorded_at_utc="2027-01-02T08:00:00Z",
        seed=20270111,
    )
    hb_path = state_dir / "dispatch" / "heartbeats" / "studio_worker.json"
    atomic_write_json(
        hb_path,
        build_studio_heartbeat_payload(
            ComputeProbeResult(
                colab_available=False,
                torch_available=True,
                mps_available=True,
                cpu_available=True,
                load_avg_1m=1.0,
                cpu_count=16,
                available_ram_gb=32.0,
            )
        ),
    )

    t1 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    run_id_1 = t1["enqueued_run_id"]
    assert run_id_1 is not None
    man_path_1 = t1["admission"]["manifest_path"]
    man_sha_1 = t1["admission"]["manifest_sha256"]
    assert man_path_1 and man_sha_1

    # Tick 2 on unchanged inbox -> content-stable snapshot SHA MUST be byte-identical
    t2 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
    )
    assert t2["admission"]["manifest_sha256"] == man_sha_1
    assert t2["admission"]["manifest_path"] == man_path_1

    # Now a second shift arrives -> produces a NEW manifest (different SHA), while Job 1 stays
    # bound to its original manifest_path & manifest_sha256 (NEVER rebound!)
    _build_post_cutoff_prospective_shift_zip(
        inbox / "shifts" / "2027-01-03" / "shift_b.zip",
        recorded_at_utc="2027-01-03T08:00:00Z",
        seed=20270112,
    )
    # Use a high trigger threshold so Job 1 isn't superseded, verifying Job 1 is never rebound
    t3 = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=inbox,
        hf_revision=POST_CUTOFF_SHA,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        staging=False,
        dispatch_mode="outbox",
        trigger_config=TriggerConfig(min_new_specimens=999),
    )
    assert t3["admission"]["manifest_sha256"] != man_sha_1
    job1_bundle = json.loads((state_dir / "dispatch" / "outbox" / run_id_1 / "job.json").read_text())
    assert job1_bundle["manifest_path"] == man_path_1
    assert job1_bundle["manifest_sha256"] == man_sha_1
    q = CLPQueue(state_dir, staging=False)
    j1 = q.get_job(run_id_1)
    assert j1.manifest_path == man_path_1
    assert j1.manifest_sha256 == man_sha_1


def test_g6_archive_transfer_restart_safety_redownloads_on_sha_mismatch(tmp_path):
    good_bytes = b"valid_shift_archive_payload_12345"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    dst = tmp_path / "shifts" / "2027-01-02" / "shift.zip"
    dst.parent.mkdir(parents=True)
    # Pre-seed truncated/corrupted archive from interrupted previous transfer
    dst.write_bytes(b"corrupted_partial")

    downloads = []

    def _fetch_good(part_p: Path) -> None:
        downloads.append(str(part_p))
        part_p.write_bytes(good_bytes)

    out = ensure_verified_archive(dst_path=dst, expected_sha256=good_sha, fetch_to_part=_fetch_good)
    assert out == dst
    assert len(downloads) == 1
    assert dst.read_bytes() == good_bytes

    # Second call with valid cached file -> zero re-downloads
    ensure_verified_archive(dst_path=dst, expected_sha256=good_sha, fetch_to_part=_fetch_good)
    assert len(downloads) == 1

    # Remote serving mismatched bytes -> fail closed!
    dst2 = tmp_path / "shifts" / "2027-01-02" / "bad.zip"
    with pytest.raises(RuntimeError, match="archive_sha256_mismatch"):
        ensure_verified_archive(
            dst_path=dst2,
            expected_sha256=good_sha,
            fetch_to_part=lambda p: p.write_bytes(b"still_wrong"),
        )
    assert not dst2.exists()


# ---------------------------------------------------------------------------
# 8. G6 Re-Review Blockers: HF Flat-to-Dated Path Resolution & Staging Guards,
#    --use-sudo Script Execution, Git-Mode Head-of-Line + Bounded Retries +
#    Terminal State Propagation, and Studio Production+Staging Isolation
# ---------------------------------------------------------------------------


def test_g6_r2_hf_path_resolution_flat_inbox_dated_hf_missing_sha_mismatch_and_staging_guard(tmp_path):
    """Verify Blocker 1 end-to-end:
    - Flat Lightsail inbox (`shifts/<file>.zip`) resolves to dated HF path (`shifts/YYYY-MM-DD/<file>.zip`)
      by matching BOTH basename AND sha256 against the HF dataset tree at the frozen revision.
    - Missing archive on HF or SHA-256 mismatch fails that job cleanly with terminal REJECTED reason,
      never uploads archive bytes to git, and continues processing later valid jobs.
    - Staging: historical TRAIN copies on HF at f5e872b4 resolve cleanly; independent_val / frozen holdout
      are strictly forbidden; synthetic staging archives absent from HF fail clearly rather than uploading.
    """
    import shutil
    import subprocess

    good_sha = "a" * 64
    wrong_sha = "b" * 64
    tree_calls: list[tuple[str, str]] = []

    def _mock_hf_tree(dataset: str, rev: str):
        tree_calls.append((dataset, rev))
        if rev == HISTORICAL_HF_REVISION:
            return [
                {
                    "type": "file",
                    "path": "shifts/2026-12-29/20261229_hist_train.zip",
                    "lfs": {"oid": good_sha, "size": 1024},
                },
                {
                    "type": "file",
                    "path": "independent_val/20261230_eval.zip",
                    "lfs": {"oid": "c" * 64, "size": 1024},
                },
            ]
        return [
            {
                "type": "file",
                "path": "shifts/2027-01-02/20270102_shift_a.zip",
                "lfs": {"oid": good_sha, "size": 2048},
            },
            {
                "type": "file",
                "path": "shifts/2027-01-03/20270103_wrong_sha.zip",
                "lfs": {"oid": wrong_sha, "size": 2048},
            },
        ]

    # 1. Flat inbox path resolves to dated HF path when BOTH basename and sha256 match
    resolved = resolve_hf_archive_paths(
        ["shifts/20270102_shift_a.zip"],
        {"shifts/20270102_shift_a.zip": good_sha},
        hf_dataset="YiChuLau/paxini-paper-bag-tactile-91hz",
        hf_revision=POST_CUTOFF_SHA,
        hf_tree_lister=_mock_hf_tree,
    )
    assert resolved["hf_path"] == "shifts/2027-01-02/20270102_shift_a.zip"
    assert resolved["archive_hf_paths"] == {"shifts/20270102_shift_a.zip": "shifts/2027-01-02/20270102_shift_a.zip"}

    # 2. Missing archive at frozen revision -> clear HFArchiveResolutionError
    with pytest.raises(HFArchiveResolutionError, match="hf_archive_not_found_at_revision"):
        resolve_hf_archive_paths(
            ["shifts/synthetic_not_on_hf.zip"],
            {"shifts/synthetic_not_on_hf.zip": good_sha},
            hf_dataset="YiChuLau/paxini-paper-bag-tactile-91hz",
            hf_revision=POST_CUTOFF_SHA,
            hf_tree_lister=_mock_hf_tree,
        )

    # 3. Basename matches but SHA-256 mismatches -> clear HFArchiveResolutionError
    with pytest.raises(HFArchiveResolutionError, match="hf_archive_sha256_mismatch"):
        resolve_hf_archive_paths(
            ["shifts/20270103_wrong_sha.zip"],
            {"shifts/20270103_wrong_sha.zip": good_sha},
            hf_dataset="YiChuLau/paxini-paper-bag-tactile-91hz",
            hf_revision=POST_CUTOFF_SHA,
            hf_tree_lister=_mock_hf_tree,
        )

    # 4. Staging: historical TRAIN copy on HF at f5e872b4 resolves cleanly
    stg_res = resolve_hf_archive_paths(
        ["shifts/20261229_hist_train.zip"],
        {"shifts/20261229_hist_train.zip": good_sha},
        hf_dataset="YiChuLau/paxini-paper-bag-tactile-91hz",
        hf_revision=HISTORICAL_HF_REVISION,
        hf_tree_lister=_mock_hf_tree,
    )
    assert stg_res["hf_path"] == "shifts/2026-12-29/20261229_hist_train.zip"

    # 5. Never allow referencing independent_val or frozen holdout (path OR canonical specimen IDs)
    with pytest.raises(HFArchiveResolutionError, match="hf_archive_forbidden_path"):
        resolve_hf_archive_paths(
            ["shifts/20261230_eval.zip"],
            {"shifts/20261230_eval.zip": "c" * 64},
            hf_dataset="YiChuLau/paxini-paper-bag-tactile-91hz",
            hf_revision=HISTORICAL_HF_REVISION,
            hf_tree_lister=_mock_hf_tree,
        )

    hist_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    val_sid = hist_doc["splits"]["independent_val"][0]["physical_specimen_id"]
    ho_sid = hist_doc["splits"]["untouched_final_holdout"][0]["physical_specimen_id"]
    for forbidden_sid in (val_sid, ho_sid):
        with pytest.raises(ValueError, match="independent_val/untouched_final_holdout"):
            sanitize_public_dispatch_job(
                {
                    "run_id": "stg_bad_eval_ref",
                    "hf_revision": HISTORICAL_HF_REVISION,
                    "train_specimen_ids": [forbidden_sid],
                    "dev_val_specimen_ids": [],
                    "prospective_archives": ["shifts/20261229_hist_train.zip"],
                    "archive_sha256s": {"shifts/20261229_hist_train.zip": good_sha},
                },
                instance="staging",
            )

    # 6. End-to-end sync + Studio poll: synthetic staging archive absent from HF fails clearly
    #    (NO zip uploaded to git), while a second valid job with flat inbox -> dated HF succeeds!
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    stg_state = tmp_path / "clp-staging"
    ls_clone = tmp_path / "ls_clone"
    st_clone = tmp_path / "st_clone"
    hf_mirror = tmp_path / "hf_mirror"

    # Build a valid archive in flat Lightsail inbox and place it in dated layout in HF mirror
    flat_dir = tmp_path / "flat_inbox"
    valid_zip = _build_post_cutoff_prospective_shift_zip(
        flat_dir / "shifts" / "valid_shift.zip",
        recorded_at_utc="2027-01-02T11:00:00Z",
        seed=20270121,
    )
    valid_sha = _sha256_file(valid_zip).lower()
    dated_hf = hf_mirror / POST_CUTOFF_SHA / "shifts" / "2027-01-02" / "valid_shift.zip"
    dated_hf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(valid_zip, dated_hf)

    # Job 1: synthetic staging archive NOT present on HF
    atomic_write_json(
        stg_state / "dispatch" / "outbox" / "stg_01_missing_hf" / "job.json",
        {
            "run_id": "stg_01_missing_hf",
            "state": "PENDING",
            "staging": True,
            "hf_revision": POST_CUTOFF_SHA,
            "dataset_fingerprint": "1" * 64,
            "prospective_archives": ["shifts/synthetic_only_local.zip"],
            "archive_sha256s": {"shifts/synthetic_only_local.zip": "d" * 64},
            "train_specimen_ids": ["STG_S1"],
            "dev_val_specimen_ids": ["STG_S2"],
        },
    )
    # Job 2: valid archive in flat layout matching dated HF layout
    atomic_write_json(
        stg_state / "dispatch" / "outbox" / "stg_02_valid_hf" / "job.json",
        {
            "run_id": "stg_02_valid_hf",
            "state": "PENDING",
            "staging": True,
            "hf_revision": POST_CUTOFF_SHA,
            "dataset_fingerprint": "2" * 64,
            "prospective_archives": ["shifts/valid_shift.zip"],
            "archive_sha256s": {"shifts/valid_shift.zip": valid_sha},
            "train_specimen_ids": ["PROSP_BK1-BKG01-L01-P01F"],
            "dev_val_specimen_ids": ["PROSP_BK1-BKG02-L01-P01S"],
        },
    )

    sync = run_git_dispatch_sync(
        repo_url=str(bare),
        clone_dir=ls_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"staging": stg_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert sync["status"] == "ok"
    assert sync["pushed"] is True
    assert "staging/stg_02_valid_hf" in sync["published_jobs"]
    assert any(f["run_id"] == "stg_01_missing_hf" and "hf_archive_not_found_at_revision" in f["error"] for f in sync["failed_hf_resolution_jobs"])

    # Verify stg_01_missing_hf was marked REJECTED with clear reason and ZERO zip bytes exist on git
    rej_res = json.loads((ls_clone / "staging" / "inbox" / "stg_01_missing_hf" / "result.json").read_text())
    assert rej_res["status"] == JobState.REJECTED.value
    assert "hf_archive_not_found_at_revision" in rej_res["error"]

    ok_job = json.loads((ls_clone / "staging" / "outbox" / "stg_02_valid_hf" / "job.json").read_text())
    assert ok_job["hf_path"] == "shifts/2027-01-02/valid_shift.zip"

    tree_files = subprocess.check_output(
        ["git", "--git-dir", str(bare), "ls-tree", "-r", "--name-only", DISPATCH_BRANCH_DEFAULT],
        text=True,
    ).splitlines()
    assert all(f.endswith(".json") for f in tree_files)

    # Studio bridge sees only stg_02_valid_hf as pending (stg_01_missing_hf already REJECTED)
    st_bridge = GitDispatchBridge(
        repo_url=str(bare),
        clone_dir=st_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instance="staging",
        hf_local_mirror=hf_mirror,
    )
    assert st_bridge.list_pending_run_ids() == ["stg_02_valid_hf"]


def test_g6_r2_git_sync_use_sudo_executes_listing_and_metadata_without_syntax_errors(tmp_path, monkeypatch):
    """Verify Blocker 2: --use-sudo python3 -c helpers compile cleanly and execute real
    outbox listing and file metadata/consumed checks via mocked sudo."""
    import subprocess
    import sys

    # Confirm scripts parse cleanly as valid Python AST
    ast.parse(_SUDO_LIST_OUTBOX_SCRIPT)
    ast.parse(_SUDO_READ_FILE_META_SCRIPT)

    state_dir = tmp_path / "clp"
    j1_path = state_dir / "dispatch" / "outbox" / "run_sudo_01" / "job.json"
    j2_path = state_dir / "dispatch" / "outbox" / "run_sudo_02" / "job.json"
    atomic_write_json(j1_path, {"run_id": "run_sudo_01", "state": "PENDING"})
    atomic_write_json(j2_path, {"run_id": "run_sudo_02", "state": "COMPLETED"})

    res_path = state_dir / "dispatch" / "inbox" / "run_sudo_01" / "result.json"
    atomic_write_json(res_path, {"run_id": "run_sudo_01", "status": "COMPLETED"})
    res_sha = _sha256_file(res_path).lower()

    real_run = subprocess.run
    seen_sudo_cmds: list[list[str]] = []

    def _mock_sudo_run(cmd, *args, **kwargs):
        cmd_list = [str(c) for c in cmd]
        if cmd_list[:4] == ["sudo", "-n", "-u", "paxini"] and cmd_list[4] == "python3":
            seen_sudo_cmds.append(cmd_list)
            # Execute the exact python -c script and args in a real Python subprocess!
            return real_run([sys.executable, *cmd_list[5:]], *args, **kwargs)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_sudo_run)

    # 1. Listing outbox jobs through --use-sudo path
    listed = _list_outbox_job_files(state_dir, use_sudo=True, owner_user="paxini")
    assert [rid for rid, _ in listed] == ["run_sudo_01", "run_sudo_02"]
    assert json.loads(listed[0][1])["run_id"] == "run_sudo_01"
    assert json.loads(listed[1][1])["state"] == "COMPLETED"

    # 2. Reading file metadata through --use-sudo path: missing, unconsumed, consumed, mutated
    missing_meta = _read_local_file_meta(
        state_dir / "dispatch" / "inbox" / "missing" / "result.json",
        use_sudo=True,
        owner_user="paxini",
    )
    assert missing_meta == (False, "", False)

    unconsumed_meta = _read_local_file_meta(res_path, use_sudo=True, owner_user="paxini")
    assert unconsumed_meta == (True, res_sha, False)

    mark_result_consumed(
        res_path,
        run_id="run_sudo_01",
        result_sha256=res_sha,
        status="COMPLETED",
        action="completed_and_evaluated",
    )
    consumed_meta = _read_local_file_meta(res_path, use_sudo=True, owner_user="paxini")
    assert consumed_meta == (True, res_sha, True)

    # Mutate result.json -> consumed must become False because sha256 changed
    atomic_write_json(res_path, {"run_id": "run_sudo_01", "status": "REJECTED"})
    new_sha = _sha256_file(res_path).lower()
    mutated_meta = _read_local_file_meta(res_path, use_sudo=True, owner_user="paxini")
    assert mutated_meta == (True, new_sha, False)
    assert len(seen_sudo_cmds) == 5


def test_g6_r2_git_mode_head_of_line_terminal_state_and_bounded_retries_no_commit_spam(tmp_path):
    """Verify Blocker 3:
    - A job that fails training does NOT block a later valid job in git mode.
    - Bounded local retry count prevents infinite retries and does NOT push a new failure commit
      on every poll when the same failure repeats.
    - Terminal job state (REJECTED/COMPLETED/consumed) is published to clp-dispatch and skipped
      even by a fresh Studio worker with no local failure ledger.
    """
    import shutil
    import subprocess

    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    ls_state = tmp_path / "ls_state"
    ls_clone = tmp_path / "ls_clone"
    st_clone = tmp_path / "st_clone"
    st_work = tmp_path / "st_work"
    hf_mirror = tmp_path / "hf_mirror"

    # Build a flat archive + dated HF mirror copy
    flat_inbox = tmp_path / "flat_inbox"
    z = _build_post_cutoff_prospective_shift_zip(
        flat_inbox / "shifts" / "hol_shift.zip",
        recorded_at_utc="2027-01-02T12:00:00Z",
        seed=20270130,
    )
    z_sha = _sha256_file(z).lower()
    dated_hf = hf_mirror / POST_CUTOFF_SHA / "shifts" / "2027-01-02" / "hol_shift.zip"
    dated_hf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(z, dated_hf)

    # Create two pending jobs on Lightsail outbox: job_01 will fail training, job_02 will succeed
    for rid, fp in (("run_01_fail_train", "1" * 64), ("run_02_good_train", "2" * 64)):
        atomic_write_json(
            ls_state / "dispatch" / "outbox" / rid / "job.json",
            {
                "run_id": rid,
                "state": "PENDING",
                "hf_revision": POST_CUTOFF_SHA,
                "dataset_fingerprint": fp,
                "prospective_archives": ["shifts/hol_shift.zip"],
                "archive_sha256s": {"shifts/hol_shift.zip": z_sha},
                "train_specimen_ids": ["PROSP_BK1-BKG01-L01-P01F"],
                "dev_val_specimen_ids": ["PROSP_BK1-BKG02-L01-P01S"],
                "max_retries": 3,
            },
        )

    sync1 = run_git_dispatch_sync(
        repo_url=str(bare),
        clone_dir=ls_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": ls_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert sorted(sync1["published_jobs"]) == ["production/run_01_fail_train", "production/run_02_good_train"]

    mps_probe = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=16,
        available_ram_gb=48.0,
    )
    bridge = GitDispatchBridge(
        repo_url=str(bare),
        clone_dir=st_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instance="production",
        hf_local_mirror=hf_mirror,
    )

    train_calls: list[str] = []

    def _selective_trainer(**kwargs):
        rid = kwargs["run_id"]
        train_calls.append(rid)
        if rid == "run_01_fail_train":
            raise RuntimeError("deterministic_train_oom")
        out_npz = Path(kwargs["out_npz"])
        out_npz.write_bytes(b"good_candidate_bytes")
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "compute_target": kwargs["compute_target"],
            "champion_promoted": False,
        }

    def _stub_eval(**_kwargs):
        return {
            "report_path": None,
            "worker_tasks_path": None,
            "registry_path": None,
            "report": {
                "split_role": "DEVELOPMENT_VALIDATION",
                "holdout_leakage_checked": True,
                "eval_set_fingerprint": "ef" * 32,
                "evaluations": {},
                "comparisons": [],
            },
            "worker_tasks": {"bahasa_indonesia_instructions": ["Ambil sampel baru"]},
        }

    def _count_failure_commits() -> int:
        log_lines = subprocess.check_output(
            ["git", "--git-dir", str(bare), "log", "--format=%s", DISPATCH_BRANCH_DEFAULT],
            text=True,
        ).splitlines()
        return sum(1 for line in log_lines if "run_01_fail_train" in line and ("FAILED_RETRYABLE" in line or "REJECTED" in line))

    # Poll 1: run_01_fail_train fails training -> MUST NOT block run_02_good_train!
    p1 = run_studio_worker_poll(
        bridge=bridge,
        work_dir=st_work,
        max_local_retries=3,
        compute_probe=mps_probe,
        local_trainer=_selective_trainer,
        eval_runner=_stub_eval,
    )
    assert p1["status"] == "completed"
    assert p1["processed_run_id"] == "run_02_good_train"
    assert any(e["run_id"] == "run_01_fail_train" for e in p1["skipped_errors"])
    assert _count_failure_commits() == 1

    # Poll 2: run_01_fail_train retries (attempt 2/3) with SAME error -> NO duplicate failure commit pushed!
    p2 = run_studio_worker_poll(
        bridge=bridge,
        work_dir=st_work,
        max_local_retries=3,
        compute_probe=mps_probe,
        local_trainer=_selective_trainer,
        eval_runner=_stub_eval,
    )
    assert p2["status"] == "failed_retryable"
    assert _count_failure_commits() == 1, "Repeated identical failure must NOT push a new failure commit!"

    # Poll 3: run_01_fail_train hits max_local_retries=3 -> transitions ONCE to terminal REJECTED!
    p3 = run_studio_worker_poll(
        bridge=bridge,
        work_dir=st_work,
        max_local_retries=3,
        compute_probe=mps_probe,
        local_trainer=_selective_trainer,
        eval_runner=_stub_eval,
    )
    assert p3["status"] == "rejected"
    assert p3["result"]["status"] == JobState.REJECTED.value
    assert _count_failure_commits() == 2  # 1 FAILED_RETRYABLE + 1 terminal REJECTED

    # Poll 4: skipped completely (idle) with ZERO additional commits or trainer invocations!
    calls_before_p4 = len(train_calls)
    p4 = run_studio_worker_poll(
        bridge=bridge,
        work_dir=st_work,
        max_local_retries=3,
        compute_probe=mps_probe,
        local_trainer=_selective_trainer,
        eval_runner=_stub_eval,
    )
    assert p4["status"] == "idle"
    assert len(train_calls) == calls_before_p4
    assert _count_failure_commits() == 2

    # Lightsail propagates terminal REJECTED state to outbox/run_01_fail_train/job.json on clp-dispatch
    atomic_write_json(
        ls_state / "dispatch" / "outbox" / "run_01_fail_train" / "job.json",
        {
            "run_id": "run_01_fail_train",
            "state": JobState.REJECTED.value,
            "consumed": True,
            "hf_revision": POST_CUTOFF_SHA,
            "dataset_fingerprint": "1" * 64,
            "prospective_archives": ["shifts/hol_shift.zip"],
            "archive_sha256s": {"shifts/hol_shift.zip": z_sha},
            "train_specimen_ids": ["PROSP_BK1-BKG01-L01-P01F"],
            "dev_val_specimen_ids": ["PROSP_BK1-BKG02-L01-P01S"],
        },
    )
    sync_term = run_git_dispatch_sync(
        repo_url=str(bare),
        clone_dir=ls_clone,
        branch=DISPATCH_BRANCH_DEFAULT,
        instances={"production": ls_state},
        use_sudo=False,
        hf_local_mirror=hf_mirror,
    )
    assert "production/run_01_fail_train:REJECTED" in sync_term["published_terminal_jobs"]
    git_job_term = json.loads(
        (ls_clone / "production" / "outbox" / "run_01_fail_train" / "job.json").read_text()
    )
    assert git_job_term["state"] == JobState.REJECTED.value
    assert git_job_term["terminal"] is True
    assert git_job_term["consumed"] is True

    # Even a BRAND-NEW Studio worker (empty local failure ledger) skips both terminal jobs!
    fresh_bridge = GitDispatchBridge(
        repo_url=str(bare),
        clone_dir=tmp_path / "fresh_clone",
        branch=DISPATCH_BRANCH_DEFAULT,
        instance="production",
        hf_local_mirror=hf_mirror,
    )
    assert fresh_bridge.list_pending_run_ids() == []


def test_g6_r2_studio_worker_polls_both_production_and_staging_with_isolated_dirs(tmp_path):
    """Verify Studio worker CLI polls BOTH production and staging instances on clp-dispatch
    while keeping their working directories and git clones strictly separate."""
    import subprocess

    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    work_root = tmp_path / "studio_root"

    resolved = resolve_studio_instance_work_dirs(work_root, ["production", "staging"])
    prod_work, prod_clone = resolved["production"]
    stg_work, stg_clone = resolved["staging"]
    assert prod_work != stg_work
    assert prod_clone != stg_clone
    assert prod_work.name == "production"
    assert stg_work.name == "staging"

    rc = clp_studio_worker_main(
        [
            "--bridge-mode",
            "git",
            "--git-repo-url",
            str(bare),
            "--git-branch",
            DISPATCH_BRANCH_DEFAULT,
            "--work-dir",
            str(work_root),
            "--instance",
            "production",
            "--instance",
            "staging",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (work_root / "production").is_dir()
    assert (work_root / "staging").is_dir()
    assert (work_root / "production" / "dispatch_repo").is_dir()
    assert (work_root / "staging" / "dispatch_repo").is_dir()

    tree_files = set(
        subprocess.check_output(
            ["git", "--git-dir", str(bare), "ls-tree", "-r", "--name-only", DISPATCH_BRANCH_DEFAULT],
            text=True,
        ).splitlines()
    )
    assert "production/heartbeats/studio_worker.json" in tree_files
    assert "staging/heartbeats/studio_worker.json" in tree_files


# ---------------------------------------------------------------------------
# P0-B Tests: Isolated Staging Mode, Historical Guard, Domain Applicability & Git E2E
# ---------------------------------------------------------------------------


def test_p0b_production_hard_refuses_staging_marked_archives(tmp_path: Path):
    """P0-B: Production (is_staging=False) MUST hard-refuse any archive marked is_staging=True
    or staging_source_mode (across scoping, admission, and public dispatch sanitization).
    """
    from paxini_grip.clp_production import sanitize_public_dispatch_job, scope_inbox_archives
    from paxini_grip.prospective_admission import (
        HISTORICAL_HF_REVISION,
        STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
        StagingIsolationError,
        admit_prospective_cohort,
    )
    from scripts.clp_staging_fixture import synthesize_tactile_episode

    shifts = tmp_path / "prod_shifts"
    shifts.mkdir(parents=True, exist_ok=True)
    reg_dir = tmp_path / "prod_reg"

    # Build a zip archive marked ONLY with staging_source_mode (even if is_staging omitted on ep)
    ts, tax, wr, met = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=9201)
    stg_zip = shifts / "20270102_repack.zip"
    import io as _io

    buf = _io.BytesIO()
    np.savez_compressed(buf, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
    ep_meta = {
        "episode_id": "ep_stg_0001",
        "physical_specimen_id": "BAG=BK1-BKG01-L01-P01F|AGE_H=0",
        "product_identity": "croissant",
        "freshness": "verified_fresh",
        "ground_truth_label": "croissant|verified_fresh",
        "ground_truth_source": "independent_batch_verification",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    }
    with zipfile.ZipFile(stg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("episodes/ep_stg_0001.npz", buf.getvalue())
        zf.writestr("episodes/ep_stg_0001_meta.json", json.dumps(ep_meta))
        zf.writestr(
            "shift_meta.json",
            json.dumps(
                {
                    "shift_id": "staging-repack-test",
                    "is_staging": True,
                    "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                }
            ),
        )

    # 1. Production inbox scoping MUST hard-refuse
    with pytest.raises(StagingIsolationError):
        scope_inbox_archives(
            shifts,
            registry_dir=reg_dir,
            hf_revision=HISTORICAL_HF_REVISION,
            historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
            is_staging=False,
        )

    # 2. Production prospective admission MUST hard-refuse
    with pytest.raises(StagingIsolationError):
        admit_prospective_cohort(
            shifts_dir=shifts,
            hf_revision=HISTORICAL_HF_REVISION,
            registry_dir=reg_dir,
            historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
            is_staging=False,
        )

    # 3. Public dispatch job sanitizer MUST hard-refuse staging_source_mode on production
    with pytest.raises(ValueError, match="staging_source_mode"):
        sanitize_public_dispatch_job(
            {
                "run_id": "clp_prod_bad",
                "hf_revision": HISTORICAL_HF_REVISION,
                "staging": False,
                "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                "train_specimen_ids": ["S1"],
                "dev_val_specimen_ids": ["S2"],
            },
            instance="production",
        )


def test_p0b_staging_historical_guard_active_blocks_non_train_splits(tmp_path: Path):
    """P0-B: In staging mode, historical_guard_active=True (staging_train_only_lock) MUST block
    independent_val, untouched_final_holdout, embargo_buffer, and quarantined_* episodes even
    when marked is_staging=True + staging_source_mode='hf_historical_train_repack'.
    """
    from paxini_grip.clp_production import run_production_clp_tick
    from paxini_grip.prospective_admission import (
        EligibilityDecision,
        HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY,
        HISTORICAL_HF_REVISION,
        STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
        admit_prospective_cohort,
    )
    from scripts.clp_staging_fixture import synthesize_tactile_episode

    splits_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    val_spec = splits_doc["splits"]["independent_val"][0]["physical_specimen_id"]
    holdout_spec = splits_doc["splits"]["untouched_final_holdout"][0]["physical_specimen_id"]
    embargo_spec = splits_doc["splits"]["embargo_buffer"][0]["physical_specimen_id"]
    dec28_spec = splits_doc["splits"]["quarantined_dec28_disputed"][0]["physical_specimen_id"]
    three_f_spec = splits_doc["splits"]["quarantined_3f_hardware_confound"][0]["physical_specimen_id"]
    train_spec = splits_doc["splits"]["train"][0]["physical_specimen_id"]

    shifts = tmp_path / "stg_shifts"
    shifts.mkdir(parents=True, exist_ok=True)
    stg_zip = shifts / "staging_repack_mixed.zip"

    import io as _io

    cases = [
        ("ep_val_leak", val_spec, 9210),
        ("ep_holdout_leak", holdout_spec, 9211),
        ("ep_embargo_leak", embargo_spec, 9212),
        ("ep_dec28_leak", dec28_spec, 9213),
        ("ep_3f_leak", three_f_spec, 9214),
        ("ep_train_allowed", train_spec, 9215),
    ]
    with zipfile.ZipFile(stg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for ep_id, phys_id, seed in cases:
            ts, tax, wr, met = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=seed)
            buf = _io.BytesIO()
            np.savez_compressed(buf, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
            zf.writestr(f"episodes/{ep_id}.npz", buf.getvalue())
            zf.writestr(
                f"episodes/{ep_id}_meta.json",
                json.dumps(
                    {
                        "episode_id": ep_id,
                        "physical_specimen_id": phys_id,
                        "product_identity": "croissant",
                        "freshness": "verified_fresh",
                        "ground_truth_label": "croissant|verified_fresh",
                        "ground_truth_source": "independent_batch_verification",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
                        "is_staging": True,
                        "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                    }
                ),
            )
        zf.writestr(
            "shift_meta.json",
            json.dumps(
                {
                    "shift_id": "staging-guard-check",
                    "is_staging": True,
                    "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                }
            ),
        )

    reg_dir = tmp_path / "stg_reg"
    res = admit_prospective_cohort(
        shifts_dir=shifts,
        hf_revision="staging-guard-check",
        registry_dir=reg_dir,
        historical_splits=DEFAULT_HISTORICAL_SPLITS_PATH,
        is_staging=True,
    )
    assert res.manifest["historical_guard"]["historical_guard_active"] is True
    assert res.manifest["historical_guard"]["historical_guard_mode"] == HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY

    by_ep = {d["episode_id"]: d for d in res.decisions_this_run}
    for blocked_id in ("ep_val_leak", "ep_holdout_leak", "ep_embargo_leak", "ep_dec28_leak", "ep_3f_leak"):
        assert by_ep[blocked_id]["decision"] == EligibilityDecision.QUARANTINED.value
        assert any(r.startswith("historical_") for r in by_ep[blocked_id]["reason_codes"])

    assert by_ep["ep_train_allowed"]["decision"] in (
        EligibilityDecision.ADMITTED_TRAIN.value,
        EligibilityDecision.ADMITTED_DEV_VAL.value,
        EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    )

    # Also verify run_production_clp_tick(staging=True) reports historical_guard_active=True on dashboard
    state_dir = tmp_path / "stg_state"
    tick = run_production_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts,
        hf_revision=HISTORICAL_HF_REVISION,
        staging=True,
        dispatch_mode="outbox",
        dry_run=True,
    )
    assert tick["dashboard"]["health"]["historical_guard_active"] is True
    assert tick["dashboard"]["health"]["historical_guard_mode"] == HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY


def test_p0b_staging_domain_coverage_applicability_rule_vs_production_strict():
    """P0-B: Single-domain ('bakery_unknown') fails production min_domains=2 unconditionally,
    while staging hf_historical_train_repack marks domain_coverage_status='NOT_APPLICABLE_STAGING_HISTORICAL_REPACK'.
    """
    from paxini_grip.clp_queue import (
        DOMAIN_COVERAGE_FAIL,
        DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK,
        EligibleSpecimenRecord,
        TriggerConfig,
        evaluate_training_trigger,
    )
    from paxini_grip.prospective_admission import STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK

    classes = (
        "croissant|verified_fresh",
        "croissant|verified_stale",
        "soft_bun|verified_fresh",
        "soft_bun|verified_stale",
        "white_sandwich_bread|verified_fresh",
        "white_sandwich_bread|verified_stale",
    )
    recs = [
        EligibleSpecimenRecord(
            specimen_id=f"S_TR_{i:03d}",
            class_label=classes[i % 6],
            domain="bakery_unknown",
            content_hashes=(f"{i:064x}",),
            split="train",
        )
        for i in range(36)
    ] + [
        EligibleSpecimenRecord(
            specimen_id=f"S_DV_{i:03d}",
            class_label=classes[i % 6],
            domain="bakery_unknown",
            content_hashes=(f"{1000 + i:064x}",),
            split="dev_val",
        )
        for i in range(12)
    ]

    # 1. Production MUST fail min_domains=2
    ev_prod = evaluate_training_trigger(recs, config=TriggerConfig(), staging=False)
    assert ev_prod.should_trigger is False
    assert ev_prod.domain_coverage_status == DOMAIN_COVERAGE_FAIL
    assert any("insufficient_domain_coverage:1<2" in r for r in ev_prod.reasons)

    # 2. Production MUST ignore staging_source_mode even if erroneously passed with staging=False
    ev_prod_spoof = evaluate_training_trigger(
        recs,
        config=TriggerConfig(),
        staging=False,
        staging_source_mode=STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    )
    assert ev_prod_spoof.should_trigger is False
    assert ev_prod_spoof.domain_coverage_status == DOMAIN_COVERAGE_FAIL

    # 3. Staging WITHOUT hf_historical_train_repack still requires min_domains=2
    ev_stg_other = evaluate_training_trigger(recs, config=TriggerConfig(), staging=True)
    assert ev_stg_other.should_trigger is False
    assert ev_stg_other.domain_coverage_status == DOMAIN_COVERAGE_FAIL

    # 4. Staging WITH hf_historical_train_repack marks NOT_APPLICABLE (NOT fake PASS) and allows trigger
    ev_stg_repack = evaluate_training_trigger(
        recs,
        config=TriggerConfig(),
        staging=True,
        staging_source_mode=STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    )
    assert ev_stg_repack.should_trigger is True
    assert ev_stg_repack.domain_coverage_status == DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK
    assert any(
        DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK in note
        for note in ev_stg_repack.applicability_notes
    )


def test_p0b_bare_repo_git_e2e_hf_historical_train_repack(tmp_path: Path, monkeypatch):
    """P0-B: Full offline bare-repo git clp-dispatch E2E for staging hf_historical_train_repack:
    prepare repack -> Lightsail staging tick -> git dispatch sync (control JSON only!) ->
    Studio worker git poll (downloads original HF archive from mirror, verifies ZERO non-train,
    runs clp_eval with episode+specimen metrics + staging_not_generalization_claim=True + ID tasks) ->
    git dispatch sync -> Lightsail staging ingest COMPLETED.
    """
    import io as _io
    import shutil
    import subprocess
    from paxini_grip.clp_evaluator import _sha256_file
    from paxini_grip.clp_production import (
        run_production_clp_tick,
        validate_git_dispatch_tree,
    )
    from paxini_grip.clp_queue import ComputeProbeResult
    from paxini_grip.episode_qc import compute_active_contact_tactile_sha256, compute_raw_tactile_sha256
    from paxini_grip.prospective_admission import (
        BREAD_CLASSES_6,
        HISTORICAL_HF_REVISION,
        STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
        load_historical_split_index,
    )
    from scripts.clp_dispatch_git_sync import run_git_dispatch_sync
    from scripts.clp_staging_fixture import synthesize_tactile_episode
    from scripts.clp_staging_prepare import prepare_staging_historical_train_repack
    from scripts.clp_studio_worker import GitDispatchBridge, run_studio_worker_poll

    # 1. Build a realistic local HF f5e872b4 mirror containing 60 TRAIN + 6 VAL episodes
    hf_mirror = tmp_path / "hf_mirror"
    hf_arch_rel = "shifts/2026-12-29/20261229_glove_win_02_testrepack.zip"
    hf_arch_path = hf_mirror / HISTORICAL_HF_REVISION / hf_arch_rel
    hf_arch_path.parent.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    ep_idx = 0
    with zipfile.ZipFile(hf_arch_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cls_i, cls_key in enumerate(BREAD_CLASSES_6):
            prod, fresh = cls_key.split("|")
            for k in range(10):
                ep_idx += 1
                ts, tax, wr, met = synthesize_tactile_episode(class_key=cls_key, seed=9300 + ep_idx)
                buf = _io.BytesIO()
                np.savez_compressed(buf, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
                rsha = compute_raw_tactile_sha256(tax, wr).lower()
                asha = compute_active_contact_tactile_sha256(tax, wr).lower()
                ep_id = f"ep_{ep_idx:04d}"
                spec_id = f"B20261229-STGTEST-C{cls_i}-R1-S{k + 1:04d}"
                zf.writestr(f"episodes/{ep_id}.npz", buf.getvalue())
                zf.writestr(
                    f"episodes/{ep_id}_meta.json",
                    json.dumps(
                        {
                            "episode_id": ep_id,
                            "physical_specimen_id": spec_id,
                            "product_identity": prod,
                            "freshness": fresh,
                            "ground_truth_label": cls_key,
                            "ground_truth_source": "independent_batch_verification",
                            "source_provenance": "original_physical",
                            "original_source_provenance": "original_physical",
                            "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
                            "raw_tactile_sha256": rsha,
                            "active_contact_tactile_sha256": asha,
                            "calibrated_wrench_n": wr.tolist(),
                        }
                    ),
                )
                train_rows.append(
                    {
                        "raw_tactile_sha256": rsha,
                        "active_contact_tactile_sha256": asha,
                        "episode_id": ep_id,
                        "physical_specimen_id": spec_id,
                        "joint_class": cls_key,
                        "product_identity": prod,
                        "freshness": fresh,
                        "batch_id": f"B20261229-STGTEST-C{cls_i}-R1",
                        "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
                    }
                )
            # Also embed 1 independent_val episode per class in the same HF archive to prove it NEVER leaks
            ep_idx += 1
            ts_v, tax_v, wr_v, met_v = synthesize_tactile_episode(class_key=cls_key, seed=9600 + ep_idx)
            buf_v = _io.BytesIO()
            np.savez_compressed(
                buf_v, timestamps_s=ts_v, tactile_taxels=tax_v, resultant_wrench=wr_v, contact_metrics=met_v
            )
            rsha_v = compute_raw_tactile_sha256(tax_v, wr_v).lower()
            asha_v = compute_active_contact_tactile_sha256(tax_v, wr_v).lower()
            ep_id_v = f"ep_val_{ep_idx:04d}"
            spec_id_v = f"B20261229-STGTEST-C{cls_i}-VAL-S0001"
            zf.writestr(f"episodes/{ep_id_v}.npz", buf_v.getvalue())
            zf.writestr(
                f"episodes/{ep_id_v}_meta.json",
                json.dumps(
                    {
                        "episode_id": ep_id_v,
                        "physical_specimen_id": spec_id_v,
                        "product_identity": prod,
                        "freshness": fresh,
                        "ground_truth_label": cls_key,
                        "ground_truth_source": "independent_batch_verification",
                        "source_provenance": "original_physical",
                        "original_source_provenance": "original_physical",
                        "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
                        "raw_tactile_sha256": rsha_v,
                        "active_contact_tactile_sha256": asha_v,
                        "calibrated_wrench_n": wr_v.tolist(),
                    }
                ),
            )
            val_rows.append(
                {
                    "raw_tactile_sha256": rsha_v,
                    "active_contact_tactile_sha256": asha_v,
                    "episode_id": ep_id_v,
                    "physical_specimen_id": spec_id_v,
                    "joint_class": cls_key,
                }
            )

    synth_splits = tmp_path / "synth_historical_splits.json"
    synth_splits.write_text(
        json.dumps(
            {
                "hf_revision": HISTORICAL_HF_REVISION,
                "splits": {
                    "train": train_rows,
                    "independent_val": val_rows,
                    "untouched_final_holdout": [],
                    "embargo_buffer": [],
                    "quarantined_dec28_disputed": [],
                    "quarantined_3f_hardware_confound": [],
                },
            }
        ),
        encoding="utf-8",
    )
    real_hf_zip_sha = _sha256_file(hf_arch_path).lower()

    # Point canonical splits check in this isolated offline test to synth_splits
    import paxini_grip.clp_production as _clp_prod
    import paxini_grip.prospective_admission as _prosp
    import scripts.clp_staging_prepare as _stg_prep
    import scripts.clp_studio_worker as _studio_w

    from dataclasses import replace as _dc_replace

    orig_loader = load_historical_split_index

    def _test_load_hist(path, *, require_canonical=True):
        if path is None:
            return orig_loader(None, require_canonical=False)
        idx = orig_loader(path, require_canonical=False)
        return _dc_replace(idx, matches_canonical_sha256=True, matches_expected_counts=True)

    monkeypatch.setattr(_prosp, "load_historical_split_index", _test_load_hist)
    monkeypatch.setattr(_clp_prod, "load_historical_split_index", _test_load_hist)
    monkeypatch.setattr(_stg_prep, "load_historical_split_index", _test_load_hist)
    monkeypatch.setattr(_studio_w, "load_historical_split_index", _test_load_hist)
    monkeypatch.setattr(_clp_prod, "DEFAULT_HISTORICAL_SPLITS_PATH", synth_splits)
    monkeypatch.setattr(_studio_w, "DEFAULT_HISTORICAL_SPLITS_PATH", synth_splits)

    # 2. Prepare staging repack (ONLY TRAIN episodes; 6 independent_val episodes MUST be excluded!)
    staging_root = tmp_path / "clp-staging"
    repack_summary = prepare_staging_historical_train_repack(
        source_archives=[hf_arch_path],
        source_root=hf_mirror / HISTORICAL_HF_REVISION,
        out_dir=staging_root,
        historical_splits=synth_splits,
    )
    assert repack_summary["counts"]["selected_episodes"] == 60
    assert repack_summary["counts"]["skipped_non_train_episodes"] == 6
    assert repack_summary["local_staging_archive"]["matches_hf_archive_sha256"] is False
    assert repack_summary["hf_source_archives"] == [{"hf_path": hf_arch_rel, "sha256": real_hf_zip_sha}]

    # 3. Bare git remote for clp-dispatch
    bare_repo = tmp_path / "bare.git"
    subprocess.run(["git", "init", "--bare", str(bare_repo)], check=True, capture_output=True)
    ls_clone = tmp_path / "ls_clone"
    st_clone = tmp_path / "st_clone"
    st_work = tmp_path / "st_work"

    # 4. Lightsail staging tick -> scopes repack, admits with historical_guard_active=True, triggers, writes job.json
    probe_mps = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=0.5,
        cpu_count=8,
        available_ram_gb=32.0,
    )
    tick1 = run_production_clp_tick(
        state_dir=staging_root,
        shifts_dir=staging_root / "shifts",
        hf_revision=HISTORICAL_HF_REVISION,
        historical_splits=synth_splits,
        staging=True,
        dispatch_mode="outbox",
        compute_probe=probe_mps,
    )
    assert tick1["enqueued_run_id"] is not None
    assert tick1["dashboard"]["health"]["historical_guard_active"] is True
    assert tick1["dashboard"]["health"]["historical_guard_mode"] == "staging_train_only_lock"
    assert tick1["trigger"]["domain_coverage_status"] == "NOT_APPLICABLE_STAGING_HISTORICAL_REPACK"

    # 5. Lightsail git sync -> pushes control-JSON-only job.json referencing REAL HF archive + sha256
    sync1 = run_git_dispatch_sync(
        repo_url=str(bare_repo),
        clone_dir=ls_clone,
        instances={"staging": staging_root},
        hf_local_mirror=hf_mirror,
    )
    assert sync1["pushed"] is True
    tree_files = validate_git_dispatch_tree(ls_clone)
    assert len(tree_files) == 1
    pub_job = json.loads((ls_clone / tree_files[0]).read_text(encoding="utf-8"))
    assert pub_job["staging_source_mode"] == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
    assert pub_job["hf_revision"] == HISTORICAL_HF_REVISION
    assert pub_job["hf_archives"] == [{"inbox_path": hf_arch_rel, "hf_path": hf_arch_rel, "sha256": real_hf_zip_sha}]
    val_sha_set = {r["raw_tactile_sha256"] for r in val_rows}
    assert set(pub_job["whitelisted_raw_tactile_sha256s"]).isdisjoint(val_sha_set)

    # 6. Mac Studio worker in git mode -> downloads original HF archive from mirror, verifies ZERO non-train,
    #    trains candidate, evaluates vs Gen 5 + Mechanical Baseline on staging DEV_VAL, emits ID tasks, pushes result.json
    def _stub_trainer(*, out_npz, compute_target, **kw):
        gen5 = Path(__file__).resolve().parents[1] / "models" / "bakery_tacnet_v2.npz"
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gen5, out_npz)
        return {
            "candidate_path": str(out_npz),
            "candidate_sha256": _sha256_file(out_npz),
            "compute_target": compute_target,
            "champion_promoted": False,
        }

    bridge = GitDispatchBridge(
        repo_url=str(bare_repo),
        clone_dir=st_clone,
        instance="staging",
        hf_local_mirror=hf_mirror,
    )
    poll = run_studio_worker_poll(
        bridge=bridge,
        work_dir=st_work,
        compute_probe=probe_mps,
        local_trainer=_stub_trainer,
        compare_round2_refs=False,
        n_bootstrap=10,
    )
    assert poll["status"] == "completed", f"Studio staging poll failed: {poll}"
    assert poll["result"]["staging_not_generalization_claim"] is True
    assert poll["result"]["staging_source_mode"] == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
    ev_sum = poll["eval_summary"]
    assert ev_sum["staging_not_generalization_claim"] is True
    assert ev_sum["active_learning_instructions_id_count"] > 0
    for m_scores in ev_sum["model_scores"].values():
        assert m_scores["episode_6class_acc"] is not None
        assert m_scores["specimen_6class_acc"] is not None
        assert m_scores["episode_macro_f1"] is not None
        assert m_scores["specimen_macro_f1"] is not None

    # Verify clp-dispatch branch STILL contains ONLY control JSON (zero zips/npz/pt/manifests)
    validate_git_dispatch_tree(st_clone)

    # 7. Lightsail sync2 + tick2 -> ingests result.json, marks job COMPLETED (never auto-promotes)
    sync2 = run_git_dispatch_sync(
        repo_url=str(bare_repo),
        clone_dir=ls_clone,
        instances={"staging": staging_root},
        hf_local_mirror=hf_mirror,
    )
    assert len(sync2["installed_results"]) == 1
    tick2 = run_production_clp_tick(
        state_dir=staging_root,
        shifts_dir=staging_root / "shifts",
        hf_revision=HISTORICAL_HF_REVISION,
        historical_splits=synth_splits,
        staging=True,
        dispatch_mode="outbox",
        compute_probe=probe_mps,
    )
    assert tick2["dashboard"]["training"]["total_completed_runs"] == 1
    assert tick2["dashboard"]["performance"]["champion_promoted"] is False


# ---------------------------------------------------------------------------
# Regression: train_tacnet_v2_on_device 40-dim physics (28 x_phys + 12 x_extra_phys)
# ---------------------------------------------------------------------------


def _build_small_train_dev_val_manifest(root: Path) -> tuple[Path, Path, list[str], list[str]]:
    """Build a minimal 12-TRAIN / 6-DEV_VAL manifest with real 28+12=40 dim EpisodeTensors."""
    shifts_dir = root / "shifts"
    ep_dir = shifts_dir / "ep_npz"
    ep_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    train_sids: list[str] = []
    dev_val_sids: list[str] = []
    ep_i = 0

    for cls_idx, cls_key in enumerate(CANONICAL_6_CLASSES):
        for role, count in (("TRAIN", 2), ("DEVELOPMENT_VALIDATION", 1)):
            for k in range(count):
                ep_i += 1
                sid = f"SPEC_{role[:2]}_{cls_idx}_{k}"
                if role == "TRAIN":
                    train_sids.append(sid)
                else:
                    dev_val_sids.append(sid)
                ep_id = f"ep_{ep_i:03d}"
                ts, tax, wr, met = synthesize_tactile_episode(class_key=cls_key, seed=7100 + ep_i)
                npz_p = ep_dir / f"{ep_id}.npz"
                np.savez_compressed(
                    npz_p,
                    timestamps_s=ts,
                    tactile_taxels=tax,
                    resultant_wrench=wr,
                    contact_metrics=met,
                )
                episodes.append(
                    {
                        "episode_id": ep_id,
                        "physical_specimen_id": sid,
                        "partition": role,
                        "split_role": role,
                        "recording_domain": "bread",
                        "canonical_label": cls_key,
                        "label": cls_key,
                        "raw_tactile_sha256": compute_raw_tactile_sha256(tax, wr).lower(),
                        "finger_names": list(FOUR_SENSOR_FINGERS),
                        "npz_path": str(npz_p),
                    }
                )

    manifest_path = root / "work_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "paxini_studio_local_work_manifest_v1",
                "dataset_fingerprint": "fp_40dim_regression",
                "admitted_episodes": episodes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path, shifts_dir, train_sids, dev_val_sids


def test_train_tacnet_v2_on_device_40dim_phys_regression(tmp_path: Path, monkeypatch):
    """Regression test: train_tacnet_v2_on_device must concatenate 28-dim x_phys + 12-dim
    x_extra_phys into 40-dim vectors in BOTH TRAIN and DEV_VAL loops so broadcasting against
    40-dim TacNetV2 checkpoint stats (models/bakery_tacnet_v2.npz) never raises ValueError.
    Runs with real PyTorch when installed, and with a lightweight NumPy shim otherwise so
    verify_repo.py always guards both loops.
    """
    import importlib.util
    import sys
    import types

    from paxini_grip.blind_classifier import PHYS_FEATURE_DIM, extract_episode_tensors
    from paxini_grip.tacnet_v2 import EXTRA_PHYS_DIM, V2_PHYS_DIM, TacNetV2
    from scripts.clp_studio_worker import (
        _extract_tacnet_v2_episode_arrays,
        train_tacnet_v2_on_device,
    )

    # 1. Unit check: 28 + 12 -> 40 matches TacNetV2._compose_full_phys exactly
    ts, tax, wr, met = synthesize_tactile_episode(class_key=CANONICAL_6_CLASSES[0], seed=4242)
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=list(FOUR_SENSOR_FINGERS))
    assert ep.x_phys.shape == (PHYS_FEATURE_DIM,)
    assert ep.x_extra_phys is not None and ep.x_extra_phys.shape == (EXTRA_PHYS_DIM,)
    xp_40, xs, xsp = _extract_tacnet_v2_episode_arrays(ep)
    assert xp_40.shape == (V2_PHYS_DIM,)
    assert np.allclose(xp_40[:PHYS_FEATURE_DIM], ep.x_phys)
    assert np.allclose(xp_40[PHYS_FEATURE_DIM:], ep.x_extra_phys)
    assert xs.shape == ep.x_seq.shape
    assert xsp.shape == ep.x_spatial.shape

    gen5_npz = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH
    base_np = TacNetV2.load(gen5_npz)
    assert base_np.phys_mean.shape == (V2_PHYS_DIM,)
    assert base_np.phys_std.shape == (V2_PHYS_DIM,)
    assert np.allclose(xp_40, base_np._compose_full_phys(ep.x_phys, ep.x_extra_phys))

    # 2. End-to-end 1-epoch train_tacnet_v2_on_device check across TRAIN + DEV_VAL loops
    manifest_path, shifts_dir, train_sids, dev_val_sids = _build_small_train_dev_val_manifest(tmp_path)
    out_npz = tmp_path / "candidate.npz"
    ckpt_path = tmp_path / "checkpoint.pt"

    if importlib.util.find_spec("torch") is not None:
        res = train_tacnet_v2_on_device(
            manifest_path=manifest_path,
            shifts_dir=shifts_dir,
            out_npz=out_npz,
            checkpoint_path=ckpt_path,
            run_id="reg_40dim_torch",
            dataset_fingerprint="fp_40dim_regression",
            compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
            init_model_npz=gen5_npz,
            epochs=1,
            batch_size=6,
            max_threads=2,
            train_specimen_ids=train_sids,
            dev_val_specimen_ids=dev_val_sids,
        )
        assert res["n_train_episodes"] == 12
        assert res["n_dev_val_episodes"] == 6
        assert res["dev_val_episode_acc"] is not None
        assert 0.0 <= float(res["dev_val_episode_acc"]) <= 1.0
        reloaded = TacNetV2.load(out_npz)
        assert reloaded.phys_mean.shape == (V2_PHYS_DIM,)
        assert reloaded.phys_std.shape == (V2_PHYS_DIM,)
        assert reloaded.phys_l1_w.shape == (96, V2_PHYS_DIM)
        return

    # Minimal NumPy-backed torch shim so CI/venv without torch still exercises the real
    # 40-dim broadcast in both TRAIN (Xp - pm) and DEV_VAL (dv_xp - pm) loops.
    seen_xp_shapes: list[tuple[int, ...]] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.asarray(arr)
            self.requires_grad = True

        @property
        def shape(self):
            return self._arr.shape

        def __len__(self):
            return len(self._arr)

        def __getitem__(self, idx):
            raw_idx = idx._arr if isinstance(idx, _FakeTensor) else idx
            return _FakeTensor(self._arr[raw_idx])

        def to(self, _dev):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self._arr)

        def item(self):
            return float(np.asarray(self._arr).reshape(-1)[0])

        def backward(self):
            return None

        def argmax(self, dim=1):
            return _FakeTensor(np.argmax(self._arr, axis=dim))

    class _FakeBatchNorm1d:
        def eval(self):
            return self

    class _FakeModel:
        def to(self, _dev):
            return self

        def cpu(self):
            return self

        def train(self):
            return self

        def eval(self):
            return self

        def modules(self):
            return []

        def parameters(self):
            return [_FakeTensor(np.zeros((1,), dtype=np.float32))]

        def state_dict(self):
            return {}

        def load_state_dict(self, _sd):
            return None

        def __call__(self, xp_t, xs_t, xsp_t):
            seen_xp_shapes.append(tuple(xp_t.shape))
            assert xp_t.shape[1] == V2_PHYS_DIM, f"Expected 40-dim xp_t, got {xp_t.shape}"
            n = xp_t.shape[0]
            logits = np.zeros((n, len(CANONICAL_6_CLASSES)), dtype=np.float32)
            emb = np.linspace(0.0, 1.0, n * 32, dtype=np.float32).reshape(n, 32)
            return _FakeTensor(logits), _FakeTensor(emb)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *_a):
            return False

    class _FakeOptim:
        def __init__(self, *_a, **_kw):
            pass

        def zero_grad(self):
            pass

        def step(self):
            pass

        def state_dict(self):
            return {}

    class _FakeSched:
        def __init__(self, *_a, **_kw):
            pass

        def step(self):
            pass

        def state_dict(self):
            return {}

    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_f = types.ModuleType("torch.nn.functional")
    fake_optim = types.ModuleType("torch.optim")
    fake_lr_sched = types.ModuleType("torch.optim.lr_scheduler")
    fake_utils = types.ModuleType("torch.nn.utils")
    fake_backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    fake_nn.BatchNorm1d = _FakeBatchNorm1d
    fake_nn.utils = fake_utils
    fake_utils.clip_grad_norm_ = lambda *_a, **_kw: 0.0
    fake_f.cross_entropy = lambda *_a, **_kw: _FakeTensor(np.array(0.5, dtype=np.float32))
    fake_optim.AdamW = _FakeOptim
    fake_lr_sched.CosineAnnealingLR = _FakeSched
    fake_optim.lr_scheduler = fake_lr_sched

    fake_torch.backends = fake_backends
    fake_torch.device = lambda d: d
    fake_torch.manual_seed = lambda _s: None
    fake_torch.from_numpy = lambda a: _FakeTensor(np.asarray(a))
    fake_torch.randperm = lambda n, device=None: _FakeTensor(np.arange(n, dtype=np.int64))
    fake_torch.no_grad = _NoGrad
    fake_torch.save = lambda _obj, p: Path(p).write_bytes(b"fake_ckpt")
    fake_torch.load = lambda *_a, **_kw: {}
    fake_torch.nn = fake_nn
    fake_torch.optim = fake_optim

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    monkeypatch.setitem(sys.modules, "torch.optim", fake_optim)
    monkeypatch.setitem(sys.modules, "torch.optim.lr_scheduler", fake_lr_sched)

    import scripts.clp_colab_train as _colab_train

    def _fake_load_folded(np_model: TacNetV2):
        stats = (
            np.asarray(np_model.phys_mean, dtype=np.float32).copy(),
            np.asarray(np_model.phys_std, dtype=np.float32).copy(),
            np.asarray(np_model.seq_mean, dtype=np.float32).copy(),
            np.asarray(np_model.seq_std, dtype=np.float32).copy(),
            np.asarray(np_model.sp_mean, dtype=np.float32).copy(),
            np.asarray(np_model.sp_std, dtype=np.float32).copy(),
        )
        return _FakeModel(), stats

    def _fake_export(_model, stats, **kw):
        assert stats[0].shape == (V2_PHYS_DIM,)
        assert stats[1].shape == (V2_PHYS_DIM,)
        target = Path(kw["out_npz"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake_exported_40dim_npz")
        return base_np, {"npz_path": str(target)}

    monkeypatch.setattr(_colab_train, "load_folded_tacnet_into_torch", _fake_load_folded)
    monkeypatch.setattr(_colab_train, "_export_tacnet_v2_artifact", _fake_export)

    res = train_tacnet_v2_on_device(
        manifest_path=manifest_path,
        shifts_dir=shifts_dir,
        out_npz=out_npz,
        checkpoint_path=ckpt_path,
        run_id="reg_40dim_shim",
        dataset_fingerprint="fp_40dim_regression",
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
        init_model_npz=gen5_npz,
        epochs=1,
        batch_size=6,
        max_threads=2,
        train_specimen_ids=train_sids,
        dev_val_specimen_ids=dev_val_sids,
    )
    assert res["n_train_episodes"] == 12
    assert res["n_dev_val_episodes"] == 6
    assert res["dev_val_episode_acc"] is not None
    # Verify both TRAIN (12, 40) and DEV_VAL (6, 40) tensors reached the model
    assert (12, V2_PHYS_DIM) in seen_xp_shapes
    assert (6, V2_PHYS_DIM) in seen_xp_shapes


