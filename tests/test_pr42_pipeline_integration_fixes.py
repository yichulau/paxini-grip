"""Regression tests for data-pipeline integration gaps found on PR #42.

Covers:
1. Unknown storage duration stays None (never fabricated as 0.0) across worker metadata,
   specimen_hierarchy, and prospective admission manifests.
2. Verified product_identity + verified_condition survive on QC-degraded recordings while
   keeping excluded_from_training=True and training_eligibility_by_task[*].eligible=False.
3. SILVER and BRONZE/DEGRADED recordings cannot silently become GOLD in WorkerDatasetSink
   or prospective_admission._evaluate_single_episode_qc.
4. Bundled default_batch_tasks.json matches the canonical 6-class training vocabulary.
5. clp_studio_worker._compose_phys_40 / train_tacnet_v2_on_device handles 40-dim TacNetV2
   physical vectors (28 x_phys + 12 x_extra_phys) when fine-tuning from Gen 5.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, load_task_schedule
from paxini_grip.blind_classifier import merge_and_export_colab_bundle
from paxini_grip.clp_evaluator import select_eligible_train_episodes
from paxini_grip.dataset_audit import run_incremental_audit
from paxini_grip.episode_qc import QCConfig
from paxini_grip.hf_sync import pack_shift_archive
from paxini_grip.prospective_admission import (
    BREAD_CLASSES_6,
    _evaluate_single_episode_qc,
    _resolve_domain_and_label,
    admit_prospective_cohort,
    discover_shift_episodes,
    load_historical_split_index,
)
from paxini_grip.sensor_health import (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    SensorHealthConfig,
    SensorHealthMonitor,
)
from paxini_grip.specimen_identity import HierarchicalCollectionStateMachine
from paxini_grip.task_training import load_task_samples_from_dataset_dirs, train_and_evaluate_task
from paxini_grip.worker_collection_schema import (
    evaluate_training_eligibility_by_task,
    upgrade_legacy_record,
)
from paxini_grip.worker_compatibility import (
    DEFAULT_HISTORICAL_SPLITS_PATH,
    PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED,
    WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
    WorkerCompatibilityConfirmation,
    evaluate_prospective_worker_compatibility,
    load_worker_compatibility_confirmation,
)
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import (
    CapturedPinch,
    WorkerDatasetSink,
    WorkerModeController,
    WorkerQualityConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERS = DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
DT = 1.0 / 91.0


def _make_clean_pinch(*, scale: float = 1.0) -> CapturedPinch:
    t_len = 72
    ts = [round(i * DT, 6) for i in range(t_len)]
    env = np.zeros(t_len, dtype=np.float64)
    env[12:56] = np.sin(np.linspace(0.0, np.pi, 44))
    raw_f, cal_f, raw_t, mets = [], [], [], []
    for i in range(t_len):
        e = float(env[i])
        rf, rt, mt = {}, {}, {}
        for fi, fname in enumerate(FINGERS):
            fz = max(0.01, (2.2 + 0.15 * fi) * scale * e)
            fx = 0.12 * fz
            fy = 0.05 * fz
            rf[fname] = (fx, fy, fz)
            z_lsb = int(round(12 * e)) if e > 0.05 else 0
            pts = tuple((0, 0, z_lsb) if k < 14 and z_lsb > 0 else (0, 0, 0) for k in range(85))
            rt[fname] = pts
            mt[fname] = (30.0 * e, 110.0 * e, float(np.hypot(fx, fy)))
        raw_f.append(rf)
        cal_f.append(rf)
        raw_t.append(rt)
        mets.append(mt)
    return CapturedPinch(
        finger_names=FINGERS,
        calibration_id="cal_test_v1",
        timestamps_s=ts,
        raw_forces=raw_f,
        cal_forces=cal_f,
        raw_taxels=raw_t,
        metrics=mets,
        contact_fingers=set(FINGERS),
        pre_contact_frames=12,
    )


def test_unknown_storage_duration_never_fabricated_through_admission(tmp_path: Path):
    sched_path = tmp_path / "batch_tasks.json"
    sched_path.write_text(
        json.dumps(
            {
                "site_id": "toko_test",
                "tasks": [
                    {
                        "task_id": "T1",
                        "product": "croissant",
                        "batch_id": "B20270101-STALE-UNK",
                        "verified_condition": "verified_stale",
                        "target": 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_w1")
    hier = HierarchicalCollectionStateMachine(
        tmp_path / "hier", worker_id="op_w1", session_id="s1", glove_id="glove_1"
    )
    shift_dir = tmp_path / "shift"
    sink = WorkerDatasetSink(shift_dir, device_id="glove_1", site_id="toko_test", run_qc=True)
    ctrl = WorkerModeController(
        session,
        lang="id",
        calibration=SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8),
        sensor_health=SensorHealthMonitor(FINGERS, config=SensorHealthConfig(steady_window_frames=8)),
        quality=WorkerQualityConfig(
            min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05, pre_contact_buffer_frames=10
        ),
        schedule=load_task_schedule(sched_path),
        episode_sink=sink,
        hierarchy=hier,
        expected_fingers=FINGERS,
        enforce_pre_shift_gate=True,
    )
    probe = [
        HardwareFrameSample(
            timestamp_s=0.01 * i,
            forces_n={f: (0.0, 0.0, 0.02) for f in FINGERS},
            distributed_lsb={f: [(0, 0, 1)] * 2 + [(0, 0, 0)] * 83 for f in FINGERS},
        )
        for i in range(3)
    ]
    ctrl.on_glove_connected(FINGERS, now=0.03, probe_frames=probe, require_probe_frames=True)
    t = 0.05
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={f: (0.0, 0.0, 0.01) for f in FINGERS},
                distributed_lsb={f: [(0, 0, 0)] * 85 for f in FINGERS},
            ),
            now=t,
        )
        t += DT
    ctrl.tick(t + 0.15)
    t += 0.2
    ctrl.handle_action("next_task", now=t)
    ctrl.tick(t + 0.1)
    t += 0.2

    # Replay one clean pinch
    for _ in range(12):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={f: (0.0, 0.0, 0.01) for f in FINGERS},
                distributed_lsb={f: [(0, 0, 0)] * 85 for f in FINGERS},
            ),
            now=t,
        )
        t += DT
    for _ in range(35):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={f: (0.05, 0.0, 2.2) for f in FINGERS},
                distributed_lsb={f: [(0, 0, 12)] * 10 + [(0, 0, 0)] * 75 for f in FINGERS},
            ),
            now=t,
        )
        t += DT
    for _ in range(18):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={f: (0.0, 0.0, 0.01) for f in FINGERS},
                distributed_lsb={f: [(0, 0, 0)] * 85 for f in FINGERS},
            ),
            now=t,
        )
        t += DT
    ctrl.tick(t + 0.15)

    meta = sink.last_saved_meta
    assert meta is not None
    assert meta["storage_duration_hours"] is None
    assert meta["age_hours"] is None
    assert meta["storage_age_known"] is False
    assert meta["storage_age_status"] == "unknown"
    assert meta["specimen_hierarchy"]["storage_duration_hours"] is None
    assert meta["specimen_hierarchy"]["age_hours"] is None

    zp = tmp_path / "20270101_shift.zip"
    pack_shift_archive(shift_dir, zp, worker_id="glove_1", shift_id="20270101_shift")

    # Fail-closed by default: unconfirmed new worker recording is quarantined!
    res_unconfirmed = admit_prospective_cohort(
        shifts_dir=[zp],
        hf_revision="staging-unknown-age-unconfirmed",
        registry_dir=tmp_path / "reg_unconfirmed",
        is_staging=True,
    )
    assert len(res_unconfirmed.manifest["admitted_episodes"]) == 0
    assert res_unconfirmed.manifest["quarantined_episodes_this_run"] == 1
    assert PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED in res_unconfirmed.decisions_this_run[0]["reason_codes"]

    # With explicit out-of-band compatibility confirmation, admission succeeds and preserves age_hours=None
    compat = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_reviewer_test",
        confirmed_at_utc="2027-01-01T12:00:00+00:00",
        verification_evidence="test_unknown_age_compat_check",
        allowed_shift_ids=frozenset({"20270101_shift"}),
    )
    res = admit_prospective_cohort(
        shifts_dir=[zp],
        hf_revision="staging-unknown-age-check",
        registry_dir=tmp_path / "reg",
        is_staging=True,
        worker_compatibility=compat,
    )
    admitted = res.manifest["admitted_episodes"]
    assert len(admitted) == 1
    assert admitted[0]["age_hours"] is None
    assert admitted[0]["storage_duration_hours"] is None


def test_silver_and_bronze_never_silently_become_gold_and_degraded_keeps_product_identity(tmp_path: Path):
    pinch = _make_clean_pinch()

    # 1. SILVER recording stays SILVER and is NOT promoted to GOLD by prospective_admission
    sil_dir = tmp_path / "silver_shift"
    sil_sink = WorkerDatasetSink(sil_dir, device_id="glove_1", site_id="toko_s", run_qc=True)
    sil_sink(
        pinch,
        {
            "batch_id": "B20270101-SILVER",
            "product_identity": "croissant",
            "verified_condition": "verified_fresh",
            "freshness": "verified_fresh",
            "ground_truth_label": "verified_fresh",
            "ground_truth_source": "silver_verified",
            "label_source": "silver_verified",
            "physical_specimen_id": "toko_s-B20270101_SILVER-L01-P0001",
            "bakery_id": "toko_s",
            "pack_id": "B20270101_SILVER",
            "loaf_id": "L01",
            "slice_id": "P0001",
            "pre_contact_frames": 12,
            "quality_grade": "SILVER",
            "training_eligible": True,
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
        },
    )
    assert sil_sink.last_saved_meta is not None
    assert sil_sink.last_saved_meta["trust_tier"] == "SILVER"
    assert sil_sink.last_saved_meta["data_quality_status"]["status"] == "SILVER"

    sil_zip = tmp_path / "20270101_silver.zip"
    pack_shift_archive(sil_dir, sil_zip, worker_id="glove_1", shift_id="20270101_silver")
    eps = discover_shift_episodes(sil_zip)
    _, _, _, reasons, _, diag = _evaluate_single_episode_qc(
        eps[0],
        is_staging=True,
        historical_index=load_historical_split_index(None, require_canonical=False),
        qc_config=QCConfig(),
    )
    assert diag["episode_qc"]["status"] == "SILVER"
    assert any("SILVER" in r for r in reasons)

    sil_admit = admit_prospective_cohort(
        shifts_dir=[sil_zip],
        hf_revision="staging-silver-guard",
        registry_dir=tmp_path / "reg_sil",
        is_staging=True,
    )
    assert len(sil_admit.manifest["admitted_episodes"]) == 0
    assert sil_admit.manifest["quarantined_episodes_this_run"] == 1

    # 2. QC-degraded (BRONZE / DEGRADED_MINOR) recording keeps verified product_identity & freshness
    #    while remaining excluded_from_training=True and never entering GOLD admission!
    br_dir = tmp_path / "bronze_shift"
    br_sink = WorkerDatasetSink(br_dir, device_id="glove_1", site_id="toko_b", run_qc=True)
    br_sink(
        pinch,
        {
            "batch_id": "B20270101-BRONZE",
            "product_identity": "white_sandwich_bread",
            "verified_condition": "verified_fresh",
            "freshness": "verified_fresh",
            "ground_truth_label": "verified_fresh",
            "ground_truth_source": "independent_batch_verification",
            "label_source": "independent_batch_verification",
            "physical_specimen_id": "toko_b-B20270101_BRONZE-L01-P0001",
            "bakery_id": "toko_b",
            "pack_id": "B20270101_BRONZE",
            "loaf_id": "L01",
            "slice_id": "P0001",
            "pre_contact_frames": 12,
            "quality_grade": "DEGRADED_MINOR",
            "training_eligible": False,
            "training_eligibility_reasons": ["drift_minor"],
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
        },
    )
    bm = br_sink.last_saved_meta
    assert bm is not None
    assert bm["product_identity"] == "white_sandwich_bread"
    assert bm["freshness"] == "verified_fresh"
    assert bm["excluded_from_training"] is True
    assert bm["training_eligibility_by_task"]["freshness"]["eligible"] is False
    assert bm["training_eligibility_by_task"]["product_identity"]["eligible"] is False


def test_default_batch_tasks_matches_canonical_six_class_vocabulary():
    default_path = REPO_ROOT / "packaging" / "windows" / "default_batch_tasks.json"
    doc = json.loads(default_path.read_text(encoding="utf-8"))
    tasks = doc["tasks"]
    assert len(tasks) == 12
    assert [t["task_id"] for t in tasks] == [f"T{i}" for i in range(101, 113)]
    resolved_classes = set()
    for task in tasks:
        prod = task.get("product_identity") or task.get("product")
        dom, lbl, errs = _resolve_domain_and_label(
            {
                "product_identity": prod,
                "verified_condition": task["verified_condition"],
                "label_source": "preassigned_task_schedule",
            }
        )
        assert dom == "bread"
        assert errs == [], f"Task {task['task_id']} rejected by admission: {errs}"
        assert lbl in BREAD_CLASSES_6
        resolved_classes.add(lbl)
        assert "storage_duration_hours" not in task or task["storage_duration_hours"] is None
    assert resolved_classes == set(BREAD_CLASSES_6)


def test_clp_studio_worker_working_manifest_preserves_unknown_age_hours(tmp_path: Path):
    import zipfile

    from scripts.clp_studio_worker import build_local_working_manifest_from_archives

    shifts_dir = tmp_path / "shifts"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    rel_arch = "20270101_unknown_age.zip"
    zp = shifts_dir / rel_arch

    cases = [
        (
            "ep_none",
            "toko_u-B01-L01-P0001",
            {
                "episode_id": "ep_none",
                "physical_specimen_id": "toko_u-B01-L01-P0001",
                "product_identity": "croissant",
                "verified_condition": "verified_stale",
                "label_source": "preassigned_task_schedule",
                "age_hours": None,
                "storage_duration_hours": None,
                "storage_age_known": False,
                "storage_age_status": "unknown",
                "raw_tactile_sha256": "a" * 64,
                "pinch_index": 1,
            },
            None,
        ),
        (
            "ep_omitted",
            "toko_u-B01-L01-P0002",
            {
                "episode_id": "ep_omitted",
                "physical_specimen_id": "toko_u-B01-L01-P0002",
                "product_identity": "soft_bun",
                "verified_condition": "verified_fresh",
                "label_source": "preassigned_task_schedule",
                "raw_tactile_sha256": "b" * 64,
                "pinch_index": 1,
            },
            None,
        ),
        (
            "ep_zero_known",
            "toko_u-B01-L01-P0003",
            {
                "episode_id": "ep_zero_known",
                "physical_specimen_id": "toko_u-B01-L01-P0003",
                "product_identity": "white_sandwich_bread",
                "verified_condition": "verified_fresh",
                "label_source": "preassigned_task_schedule",
                "age_hours": 0.0,
                "storage_age_known": True,
                "raw_tactile_sha256": "c" * 64,
                "pinch_index": 1,
            },
            0.0,
        ),
        (
            "ep_known_24h",
            "toko_u-B01-L01-P0004",
            {
                "episode_id": "ep_known_24h",
                "physical_specimen_id": "toko_u-B01-L01-P0004",
                "product_identity": "croissant",
                "verified_condition": "verified_stale",
                "label_source": "preassigned_task_schedule",
                "storage_duration_hours": 24.0,
                "raw_tactile_sha256": "d" * 64,
                "pinch_index": 1,
            },
            24.0,
        ),
    ]

    with zipfile.ZipFile(zp, "w") as zf:
        for ep_id, _sid, meta, _exp in cases:
            zf.writestr(f"episodes/{ep_id}_meta.json", json.dumps(meta))
            zf.writestr(f"episodes/{ep_id}.npz", b"")

    out_manifest = tmp_path / "work_manifest.json"
    job_doc = {
        "run_id": "test_unknown_age_manifest",
        "hf_revision": "rev_test",
        "staging": True,
        "prospective_archives": [rel_arch],
        "train_specimen_ids": [sid for _, sid, _, _ in cases],
        "dev_val_specimen_ids": [],
    }

    # Fail-closed by default when compatibility is not explicitly confirmed
    with pytest.raises(ValueError, match=PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED):
        build_local_working_manifest_from_archives(
            job_doc=job_doc,
            local_shifts_dir=shifts_dir,
            out_manifest_path=out_manifest,
        )

    # With explicit out-of-band confirmation for this archive, unknown age is preserved as None
    compat = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_reviewer_test",
        confirmed_at_utc="2027-01-01T12:00:00+00:00",
        verification_evidence="test_unknown_age_manifest",
        allowed_source_archives=frozenset({rel_arch}),
    )
    build_local_working_manifest_from_archives(
        job_doc=job_doc,
        local_shifts_dir=shifts_dir,
        out_manifest_path=out_manifest,
        worker_compatibility=compat,
    )

    doc = json.loads(out_manifest.read_text(encoding="utf-8"))
    by_ep = {row["episode_id"]: row for row in doc["admitted_episodes"]}
    assert set(by_ep.keys()) == {ep_id for ep_id, _, _, _ in cases}
    for ep_id, _sid, _meta, exp_age in cases:
        assert by_ep[ep_id]["age_hours"] == exp_age
        assert by_ep[ep_id]["storage_duration_hours"] == exp_age


def test_unverified_trust_tier_without_exclusion_flag_remains_ineligible_across_paths(tmp_path: Path):
    """Regression test for blocking review finding:
    A record with trust_tier='UNVERIFIED', NO excluded_from_training flag, and
    label_source='preassigned_task_schedule' MUST remain ineligible for all tasks
    (even if compatibility is explicitly confirmed), matching master.
    """
    compat_all = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_reviewer_test",
        confirmed_at_utc="2027-01-01T12:00:00+00:00",
        verification_evidence="regression_test_unverified_tier",
        allow_all_in_scope=True,
    )
    raw_unverified = {
        "episode_id": "ep_unverified_only_01",
        "physical_specimen_id": "toko_u-B01-L01-P0001",
        "batch_id": "B20270101-UNV",
        "operator_id": "op_w1",
        "device_id": "dev_g1",
        "product_identity": "croissant",
        "freshness": "verified_fresh",
        "verified_condition": "verified_fresh",
        "ground_truth_label": "verified_fresh",
        "label_source": "preassigned_task_schedule",
        "trust_tier": "UNVERIFIED",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "raw_tactile_sha256": "e" * 64,
        "data_quality_status": {"status": "GOLD", "reason_codes": [], "training_eligible": True},
        # Deliberately omit excluded_from_training!
    }
    upgraded = upgrade_legacy_record(raw_unverified, worker_compatibility=compat_all)
    assert upgraded["trust_tier"] == "UNVERIFIED"
    assert upgraded["product_identity"] is None
    assert upgraded["freshness"] is None
    assert upgraded["label_source"] == "unlabelled"
    for task_name, entry in upgraded["training_eligibility_by_task"].items():
        assert entry["eligible"] is False, f"UNVERIFIED record leaked into eligible task {task_name}"
        assert "trust_tier:UNVERIFIED" in entry["reasons"]

    # Defense in depth: even a directly constructed canonical record with trust_tier='UNVERIFIED'
    # and non-None labels MUST evaluate ineligible in evaluate_training_eligibility_by_task!
    direct_canonical = dict(upgraded)
    direct_canonical["product_identity"] = "croissant"
    direct_canonical["freshness"] = "verified_fresh"
    direct_canonical["label_source"] = "preassigned_task_schedule"
    direct_elig = evaluate_training_eligibility_by_task(direct_canonical, worker_compatibility=compat_all)
    assert direct_elig["product_identity"]["eligible"] is False
    assert direct_elig["freshness"]["eligible"] is False
    assert "trust_tier:UNVERIFIED" in direct_elig["product_identity"]["reasons"]
    assert "trust_tier:UNVERIFIED" in direct_elig["freshness"]["reasons"]

    # Downstream task_training.py must also keep this UNVERIFIED record ineligible
    shift_dir = tmp_path / "unverified_shift"
    sink = WorkerDatasetSink(shift_dir, device_id="glove_1", site_id="toko_u", run_qc=True)
    sink(
        _make_clean_pinch(),
        {
            "batch_id": "B20270101-UNV",
            "product_identity": "croissant",
            "verified_condition": "verified_fresh",
            "freshness": "verified_fresh",
            "ground_truth_label": "verified_fresh",
            "ground_truth_source": "preassigned_task_schedule",
            "label_source": "preassigned_task_schedule",
            "physical_specimen_id": "toko_u-B20270101_UNV-L01-P0001",
            "bakery_id": "toko_u",
            "pack_id": "B20270101_UNV",
            "loaf_id": "L01",
            "slice_id": "P0001",
            "pre_contact_frames": 12,
            "trust_tier": "UNVERIFIED",
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
        },
    )
    # Strip excluded_from_training on disk to simulate an UNVERIFIED-only archive
    meta_files = list(shift_dir.rglob("*_meta.json"))
    assert len(meta_files) == 1
    dm = json.loads(meta_files[0].read_text(encoding="utf-8"))
    dm.pop("excluded_from_training", None)
    dm["trust_tier"] = "UNVERIFIED"
    if isinstance(dm.get("worker_collection_record"), dict):
        dm["worker_collection_record"].pop("excluded_from_training", None)
        dm["worker_collection_record"]["trust_tier"] = "UNVERIFIED"
    meta_files[0].write_text(json.dumps(dm), encoding="utf-8")

    ds_dirs = [p.parent for p in shift_dir.rglob("manifest.json")]
    samples, _ = load_task_samples_from_dataset_dirs(ds_dirs, worker_compatibility=compat_all)
    assert len(samples) == 1
    assert samples[0].record["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert samples[0].record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    tt_res = train_and_evaluate_task(
        "freshness",
        samples,
        models_root=tmp_path / "models_unv",
        worker_compatibility=compat_all,
    )
    assert tt_res.status == "INSUFFICIENT_DATA"
    assert tt_res.eligibility_summary["eligible_samples"] == 0


def test_prospective_worker_compatibility_guard_fail_closed_across_all_paths(tmp_path: Path):
    """Fail-closed quarantine guard covers worker sink, prospective admission, task training,
    dataset audit, clp_evaluator, clp_studio_worker, and merge_and_export_colab_bundle;
    cannot be self-attested; preserves authorised historical TRAIN while never exempting holdout.
    """
    from scripts.clp_studio_worker import (
        _verify_manifest_and_specimens_fail_closed,
        build_local_working_manifest_from_archives,
    )

    # 1. WorkerDatasetSink saves a clean GOLD recording with preassigned_task_schedule,
    #    and MUST NOT automatically mark it training-eligible (stays quarantined fail-closed).
    shift_dir = tmp_path / "clean_gold_shift"
    sink = WorkerDatasetSink(shift_dir, device_id="glove_1", site_id="toko_q", run_qc=True)
    sink(
        _make_clean_pinch(),
        {
            "batch_id": "B20270101-QGOLD",
            "product_identity": "croissant",
            "verified_condition": "verified_fresh",
            "freshness": "verified_fresh",
            "ground_truth_label": "verified_fresh",
            "ground_truth_source": "preassigned_task_schedule",
            "label_source": "preassigned_task_schedule",
            "physical_specimen_id": "toko_q-B20270101_QGOLD-L01-P0001",
            "bakery_id": "toko_q",
            "pack_id": "B20270101_QGOLD",
            "loaf_id": "L01",
            "slice_id": "P0001",
            "pre_contact_frames": 12,
            "quality_grade": "GOLD",
            "trust_tier": "GOLD",
            "training_eligible": True,
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
            # Attempt self-attestation inside recording metadata — MUST be ignored!
            "compatibility_confirmed": True,
            "worker_compatibility_confirmed": True,
        },
    )
    saved = sink.last_saved_meta
    assert saved is not None
    assert saved["data_quality_status"]["status"] == "GOLD"
    assert saved["trust_tier"] == "GOLD"
    assert saved["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert saved["training_eligibility_by_task"]["freshness"]["eligible"] is False
    assert PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED in saved["training_eligibility_by_task"]["freshness"]["reasons"]

    # Pack shift zip under shifts/<date>/ for audit & admission & studio worker
    snap_dir = tmp_path / "hf_snap"
    zp = snap_dir / "shifts" / "2027-01-01" / "20270101_qgold.zip"
    zp.parent.mkdir(parents=True, exist_ok=True)
    pack_shift_archive(shift_dir, zp, worker_id="glove_1", shift_id="20270101_qgold")

    # 2. prospective_admission.py: quarantined by default (even with GOLD + preassigned_task_schedule)
    admit_blocked = admit_prospective_cohort(
        shifts_dir=[zp],
        hf_revision="staging-compat-guard-blocked",
        registry_dir=tmp_path / "reg_blocked",
        is_staging=True,
    )
    assert len(admit_blocked.manifest["admitted_episodes"]) == 0
    assert admit_blocked.manifest["quarantined_episodes_this_run"] == 1
    assert PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED in admit_blocked.decisions_this_run[0]["reason_codes"]

    # 3. task_training.py: 0 eligible samples by default
    ds_dirs = [p.parent for p in shift_dir.rglob("manifest.json")]
    samples_blocked, _ = load_task_samples_from_dataset_dirs(ds_dirs)
    assert len(samples_blocked) == 1
    assert samples_blocked[0].record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    tt_blocked = train_and_evaluate_task("freshness", samples_blocked, models_root=tmp_path / "models_blocked")
    assert tt_blocked.status == "INSUFFICIENT_DATA"
    assert tt_blocked.eligibility_summary["eligible_samples"] == 0

    # 4. dataset_audit.py: GOLD count accurately reflects QC, but eligible_joint_bakery_6class_gold == 0
    audit_blocked = run_incremental_audit(
        snapshot_dir=snap_dir,
        revision="rev_qgold",
        verify_npz=False,
    )
    assert audit_blocked["summary"]["gold"] == 1
    assert audit_blocked["integrity_checks"]["eligible_joint_bakery_6class_gold"] == 0

    # 5. clp_evaluator.py: select_eligible_train_episodes excludes unconfirmed recording
    tr_b, _tr_n, tr_aud = select_eligible_train_episodes(
        [
            {
                "episode_id": saved["episode_id"],
                "physical_specimen_id": saved["physical_specimen_id"],
                "partition": "TRAIN",
                "label": "croissant|verified_fresh",
                "raw_tactile_sha256": saved["raw_tactile_sha256"],
                "source_provenance": "original_physical",
                "qc_status": "GOLD",
                "compatibility_confirmed": True,
            }
        ]
    )
    assert tr_b == []
    assert tr_aud["excluded_unconfirmed_worker_compatibility"] == 1

    # 6. clp_studio_worker.py: BOTH build_local_working_manifest_from_archives AND
    #    _verify_manifest_and_specimens_fail_closed fail closed when unconfirmed!
    with pytest.raises(ValueError, match=PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED):
        build_local_working_manifest_from_archives(
            job_doc={
                "run_id": "run_unconfirmed_guard",
                "hf_revision": "rev_qgold",
                "staging": False,
                "prospective_archives": ["2027-01-01/20270101_qgold.zip"],
                "train_specimen_ids": [saved["physical_specimen_id"]],
                "dev_val_specimen_ids": [],
            },
            local_shifts_dir=snap_dir / "shifts",
            out_manifest_path=tmp_path / "studio_blocked.json",
        )
    with pytest.raises(RuntimeError, match=PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED):
        _verify_manifest_and_specimens_fail_closed(
            loaded={
                "manifest_meta": {"dataset_fingerprint": "fp1", "is_staging": False},
                "episodes": [
                    {
                        "episode_id": saved["episode_id"],
                        "physical_specimen_id": saved["physical_specimen_id"],
                        "partition": "TRAIN",
                        "label": "croissant|verified_fresh",
                        "raw_tactile_sha256": saved["raw_tactile_sha256"],
                        "source_provenance": "original_physical",
                        "qc_status": "GOLD",
                    }
                ],
                "forbidden_holdout_sha256s": set(),
            },
            dataset_fingerprint="fp1",
            train_specimen_ids=[saved["physical_specimen_id"]],
            dev_val_specimen_ids=[],
        )

    # 7. blind_classifier.merge_and_export_colab_bundle: excludes unconfirmed recording
    merge_blocked = merge_and_export_colab_bundle(
        dataset_dirs=ds_dirs,
        out_zip=tmp_path / "merged_blocked.zip",
        reject_mixed_condition_labels=False,
    )
    assert merge_blocked["total_episodes"] == 0
    assert merge_blocked["skipped_provenance_reasons"][PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED] == 1

    # 8. Invalid / self-attested confirmation objects MUST fail closed
    for bad_actor in ("worker", "auto", "qc", "gold", "preassigned_task_schedule", ""):
        bad_conf = WorkerCompatibilityConfirmation(
            confirmed=True,
            confirmed_by=bad_actor,
            confirmed_at_utc="2027-01-01T12:00:00+00:00",
            verification_evidence="attempt",
            allow_all_in_scope=True,
        )
        ok, _ = evaluate_prospective_worker_compatibility(saved, confirmation=bad_conf)
        assert ok is False

    wrong_batch_conf = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_lead",
        confirmed_at_utc="2027-01-01T12:00:00+00:00",
        verification_evidence="compat_report_other_batch",
        allowed_batch_ids=frozenset({"B20270101-OTHER"}),
    )
    ok_wrong, _ = evaluate_prospective_worker_compatibility(saved, confirmation=wrong_batch_conf)
    assert ok_wrong is False

    # 9. Valid out-of-band JSON confirmation file unlocks scoped cohort cleanly
    conf_path = tmp_path / "compat_confirm.json"
    conf_path.write_text(
        json.dumps(
            {
                "schema": WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
                "confirmed": True,
                "confirmed_by": "qa_lead_review",
                "confirmed_at_utc": "2027-01-01T12:30:00+00:00",
                "verification_evidence": "compat_audit_20270101_001",
                "allowed_batch_ids": ["B20270101-QGOLD"],
            }
        ),
        encoding="utf-8",
    )
    valid_conf = load_worker_compatibility_confirmation(conf_path)
    admit_ok = admit_prospective_cohort(
        shifts_dir=[zp],
        hf_revision="staging-compat-guard-confirmed",
        registry_dir=tmp_path / "reg_confirmed",
        is_staging=True,
        worker_compatibility=valid_conf,
    )
    assert len(admit_ok.manifest["admitted_episodes"]) == 1
    assert admit_ok.manifest["worker_compatibility_confirmation"]["confirmed"] is True

    audit_ok = run_incremental_audit(
        snapshot_dir=snap_dir,
        revision="rev_qgold",
        verify_npz=False,
        worker_compatibility=valid_conf,
    )
    assert audit_ok["integrity_checks"]["eligible_joint_bakery_6class_gold"] == 1

    # 10. Previously authorised canonical historical TRAIN hashes pass automatically;
    #     historical untouched_final_holdout & independent_val hashes NEVER pass!
    splits_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    hist_train_sha = splits_doc["splits"]["train"][0]["raw_tactile_sha256"]
    hist_holdout_sha = splits_doc["splits"]["untouched_final_holdout"][0]["raw_tactile_sha256"]
    hist_val_sha = splits_doc["splits"]["independent_val"][0]["raw_tactile_sha256"]

    ok_tr, r_tr = evaluate_prospective_worker_compatibility({"raw_tactile_sha256": hist_train_sha})
    assert ok_tr is True
    assert r_tr == "authorised_historical_train"

    ok_ho, r_ho = evaluate_prospective_worker_compatibility({"raw_tactile_sha256": hist_holdout_sha})
    assert ok_ho is False
    assert r_ho == PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED

    ok_va, r_va = evaluate_prospective_worker_compatibility({"raw_tactile_sha256": hist_val_sha})
    assert ok_va is False
    assert r_va == PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED
