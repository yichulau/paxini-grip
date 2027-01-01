"""End-to-end tests for CLP production wiring, legacy inbox scoping, dispatch bridge,
Studio fallback routing, clp_eval integration (Gen 5 + B'/C'/E' + Mechanical Baseline +
Bahasa Indonesia tasks), staging template isolation, and Windows compatibility.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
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
    build_outbox_compute_probe,
    read_studio_heartbeat,
    run_production_clp_tick,
    scope_inbox_archives,
)
from paxini_grip.clp_queue import (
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
from scripts.clp_eval import ROUND2_REFERENCE_MODELS, resolve_round2_reference_models
from scripts.clp_loop import main as clp_loop_main, resolve_instance_paths
from scripts.clp_production_tick import main as clp_production_tick_main
from scripts.clp_staging_fixture import (
    FOUR_SENSOR_FINGERS,
    generate_staging_fixture,
    synthesize_tactile_episode,
)
from scripts.clp_studio_worker import (
    LocalBridge,
    build_studio_heartbeat_payload,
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

    # 5b. Staging instance refuses production inbox
    with pytest.raises(ValueError, match="Staging instance refused"):
        resolve_instance_paths(
            instance="staging",
            state_dir=tmp_path / "clp-staging",
            shifts_dir=Path("/var/lib/paxini/data/inbox"),
            dashboard_out=None,
            staging=False,
        )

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
