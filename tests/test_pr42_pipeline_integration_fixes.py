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
    assert int(doc.get("schedule_version", 0)) >= 3
    tasks = doc["tasks"]
    assert len(tasks) == 36
    assert [t["task_id"] for t in tasks] == [f"T{i}" for i in range(301, 337)]
    resolved_classes = set()
    by_class_target: Dict[str, int] = {}
    by_product_target: Dict[str, int] = {}
    by_mode_target: Dict[str, int] = {}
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
        qty = int(task["target_specimens"])
        by_class_target[lbl] = by_class_target.get(lbl, 0) + qty
        by_product_target[prod] = by_product_target.get(prod, 0) + qty
        mode = "BRUSH" if "-BRUSH-" in str(task["batch_id"]) else "PINCH"
        by_mode_target[mode] = by_mode_target.get(mode, 0) + qty
        assert str(task.get("notes") or "").strip(), f"Task {task['task_id']} missing pinch/brush instruction note"
        assert "storage_duration_hours" not in task or task["storage_duration_hours"] is None
    assert resolved_classes == set(BREAD_CLASSES_6)
    assert sum(by_product_target.values()) == 1800
    assert by_product_target == {
        "croissant": 600,
        "white_sandwich_bread": 600,
        "soft_bun": 600,
    }
    assert by_mode_target == {"PINCH": 900, "BRUSH": 900}
    assert all(count == 300 for count in by_class_target.values())


def test_clp_studio_worker_working_manifest_preserves_unknown_age_hours(tmp_path: Path):
    import io as _io
    import zipfile

    from paxini_grip.episode_qc import compute_raw_tactile_sha256
    from scripts.clp_staging_fixture import synthesize_tactile_episode
    from scripts.clp_studio_worker import build_local_working_manifest_from_archives

    shifts_dir = tmp_path / "shifts"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    rel_arch = "20270101_unknown_age.zip"
    zp = shifts_dir / rel_arch

    cases = [
        (
            "ep_none",
            "toko_u-B01-L01-P0001",
            "croissant|verified_stale",
            8801,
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
                "pinch_index": 1,
            },
            None,
        ),
        (
            "ep_omitted",
            "toko_u-B01-L01-P0002",
            "soft_bun|verified_fresh",
            8802,
            {
                "episode_id": "ep_omitted",
                "physical_specimen_id": "toko_u-B01-L01-P0002",
                "product_identity": "soft_bun",
                "verified_condition": "verified_fresh",
                "label_source": "preassigned_task_schedule",
                "pinch_index": 1,
            },
            None,
        ),
        (
            "ep_zero_known",
            "toko_u-B01-L01-P0003",
            "white_sandwich_bread|verified_fresh",
            8803,
            {
                "episode_id": "ep_zero_known",
                "physical_specimen_id": "toko_u-B01-L01-P0003",
                "product_identity": "white_sandwich_bread",
                "verified_condition": "verified_fresh",
                "label_source": "preassigned_task_schedule",
                "age_hours": 0.0,
                "storage_age_known": True,
                "pinch_index": 1,
            },
            0.0,
        ),
        (
            "ep_known_24h",
            "toko_u-B01-L01-P0004",
            "croissant|verified_stale",
            8804,
            {
                "episode_id": "ep_known_24h",
                "physical_specimen_id": "toko_u-B01-L01-P0004",
                "product_identity": "croissant",
                "verified_condition": "verified_stale",
                "label_source": "preassigned_task_schedule",
                "storage_duration_hours": 24.0,
                "pinch_index": 1,
            },
            24.0,
        ),
    ]

    with zipfile.ZipFile(zp, "w") as zf:
        for ep_id, _sid, cls_key, seed, meta, _exp in cases:
            ts, tax, wr, met = synthesize_tactile_episode(class_key=cls_key, seed=seed)
            buf = _io.BytesIO()
            np.savez_compressed(buf, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
            ep_meta = dict(meta)
            ep_meta["raw_tactile_sha256"] = compute_raw_tactile_sha256(tax, wr).lower()
            zf.writestr(f"episodes/{ep_id}_meta.json", json.dumps(ep_meta))
            zf.writestr(f"episodes/{ep_id}.npz", buf.getvalue())

    out_manifest = tmp_path / "work_manifest.json"
    job_doc = {
        "run_id": "test_unknown_age_manifest",
        "hf_revision": "rev_test",
        "staging": True,
        "prospective_archives": [rel_arch],
        "train_specimen_ids": [sid for _, sid, _, _, _, _ in cases],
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
    assert set(by_ep.keys()) == {ep_id for ep_id, _, _, _, _, _ in cases}
    for ep_id, _sid, _cls, _seed, _meta, exp_age in cases:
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
    # 1. Unwrapped (zero confirmation): UNVERIFIED record MUST strip labels & stay ineligible
    upgraded_unwrapped = upgrade_legacy_record(raw_unverified)
    assert upgraded_unwrapped["trust_tier"] == "UNVERIFIED"
    assert upgraded_unwrapped["product_identity"] is None
    assert upgraded_unwrapped["freshness"] is None
    assert upgraded_unwrapped["label_source"] == "unlabelled"
    for task_name, entry in upgraded_unwrapped["training_eligibility_by_task"].items():
        assert entry["eligible"] is False
        assert "trust_tier:UNVERIFIED" in entry["reasons"]

    # 2. Even with an explicit allow-all confirmation, UNVERIFIED MUST remain ineligible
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
    audit_conf = admit_ok.manifest["worker_compatibility_confirmation"]
    assert audit_conf["confirmed"] is True
    assert "confirmation_digest_sha256" in audit_conf
    # Privacy minimisation: raw confirmed_by & verification_evidence MUST NOT leak into manifests
    assert "confirmed_by" not in audit_conf
    assert "verification_evidence" not in audit_conf
    assert "qa_lead_review" not in json.dumps(audit_conf)
    assert "compat_audit_20270101_001" not in json.dumps(audit_conf)

    audit_ok = run_incremental_audit(
        snapshot_dir=snap_dir,
        revision="rev_qgold",
        verify_npz=False,
        worker_compatibility=valid_conf,
    )
    assert audit_ok["integrity_checks"]["eligible_joint_bakery_6class_gold"] == 1

    # 10. Previously authorised canonical historical TRAIN hashes pass ONLY when recomputed
    #     from actual .npz content (hashes_verified_from_content=True); unverified metadata
    #     hashes fail closed, and untouched_final_holdout / independent_val NEVER pass!
    splits_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    hist_train_sha = splits_doc["splits"]["train"][0]["raw_tactile_sha256"]
    hist_holdout_sha = splits_doc["splits"]["untouched_final_holdout"][0]["raw_tactile_sha256"]
    hist_val_sha = splits_doc["splits"]["independent_val"][0]["raw_tactile_sha256"]

    ok_tr_unver, r_tr_unver = evaluate_prospective_worker_compatibility({"raw_tactile_sha256": hist_train_sha})
    assert ok_tr_unver is False
    assert r_tr_unver == PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED

    ok_tr, r_tr = evaluate_prospective_worker_compatibility(
        {"raw_tactile_sha256": hist_train_sha},
        hashes_verified_from_content=True,
    )
    assert ok_tr is True
    assert r_tr == "authorised_historical_train"

    ok_ho, r_ho = evaluate_prospective_worker_compatibility(
        {"raw_tactile_sha256": hist_holdout_sha},
        hashes_verified_from_content=True,
    )
    assert ok_ho is False
    assert r_ho == PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED

    ok_va, r_va = evaluate_prospective_worker_compatibility(
        {"raw_tactile_sha256": hist_val_sha},
        hashes_verified_from_content=True,
    )
    assert ok_va is False
    assert r_va == PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED


def test_trusted_legacy_v1_historical_admission_before_and_after_upgrade_unwrapped(tmp_path: Path):
    """Regression test (Opus Blocking Finding #1):
    Trusted legacy v1 historical archives (e.g. paper_bag_joint_391) MUST remain training-eligible
    WITHOUT any WorkerCompatibilityConfirmation both BEFORE and AFTER upgrade_legacy_record,
    across worker_collection_schema.py, task_training.py, and deploy/paxini_data_sync.py.
    """
    import importlib.util
    import zipfile

    from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
    from scripts.clp_staging_fixture import synthesize_tactile_episode

    raw_legacy = {
        "episode_id": "ep_0001",
        "recorded_at_utc": "2026-12-20T09:00:00+00:00",
        "object_label": "baguette",
        "sample_id": "baguette_01",
        "trust_tier": "GOLD",
        "finger_names": ["Ring-Tip", "Little-Tip"],
        "n_frames": 80,
        "duration_s": 0.9,
        "npz_file": "episodes/ep_0001.npz",
        "raw_tactile_sha256": "1" * 64,
    }

    # 1. Before upgrade: explicitly caller-declared legacy archive passes without confirmation
    ok_before, reason_before = evaluate_prospective_worker_compatibility(
        raw_legacy,
        trust_legacy_historical=True,
    )
    assert ok_before is True
    assert reason_before == "authorised_legacy_historical"

    # 2. After upgrade_legacy_record (which stamps schema='paxini_worker_collection_v2'):
    #    product_identity MUST remain eligible with worker_compatibility=None!
    upgraded = upgrade_legacy_record(raw_legacy, trust_legacy_provenance=True)
    assert upgraded["schema"] == "paxini_worker_collection_v2"
    assert upgraded["product_identity"] == "baguette"
    assert upgraded["training_eligibility_by_task"]["product_identity"]["eligible"] is True
    assert upgraded["training_eligibility_by_task"]["freshness"]["eligible"] is False

    # Re-evaluating canonical upgraded record with trust_legacy_missing=True stays eligible
    re_elig = evaluate_training_eligibility_by_task(upgraded, trust_legacy_missing=True)
    assert re_elig["product_identity"]["eligible"] is True

    # Without caller-declared trust_legacy_missing=True, the SAME record stays fail-closed!
    untrusted_elig = evaluate_training_eligibility_by_task(upgraded, trust_legacy_missing=False)
    assert untrusted_elig["product_identity"]["eligible"] is False
    assert PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED in untrusted_elig["product_identity"]["reasons"]

    # 3. End-to-end through load_task_samples_from_dataset_dirs -> train_and_evaluate_task (ZERO confirmation!)
    legacy_dir = tmp_path / "legacy_v1_archive"
    ep_dir = legacy_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    manifest_eps = []
    specs = [
        ("baguette", f"leg_bag_{i:02d}") for i in range(1, 5)
    ] + [
        ("croissant", f"leg_crois_{i:02d}") for i in range(1, 5)
    ]
    idx = 0
    for prod, sid in specs:
        for touch in range(2):
            idx += 1
            cls_key = "croissant|verified_fresh" if prod == "croissant" else "soft_bun|verified_stale"
            ts, tax, wr, met = synthesize_tactile_episode(class_key=cls_key, seed=7100 + idx)
            ep_id = f"ep_{idx:04d}"
            np.savez_compressed(
                ep_dir / f"{ep_id}.npz",
                timestamps_s=ts,
                tactile_taxels=tax,
                resultant_wrench=wr,
                contact_metrics=met,
            )
            meta = {
                "episode_id": ep_id,
                "recorded_at_utc": "2026-12-20T09:00:00+00:00",
                "object_label": prod,
                "sample_id": sid,
                "trust_tier": "GOLD",
                "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
                "npz_file": f"episodes/{ep_id}.npz",
                "meta_file": f"episodes/{ep_id}_meta.json",
            }
            (ep_dir / f"{ep_id}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            manifest_eps.append(meta)
    (legacy_dir / "manifest.json").write_text(
        json.dumps({"schema": "paxini_visuo_tactile_v1", "episodes": manifest_eps}),
        encoding="utf-8",
    )

    samples, audit = load_task_samples_from_dataset_dirs(
        [legacy_dir],
        trusted_legacy_base_dirs=[legacy_dir],
    )
    assert len(samples) == 16
    assert all(s.trusted_legacy_historical is True for s in samples)
    assert all(s.record["training_eligibility_by_task"]["product_identity"]["eligible"] is True for s in samples)
    tt = train_and_evaluate_task(
        "product_identity",
        samples,
        models_root=tmp_path / "models_legacy_unwrapped",
    )
    assert tt.eligibility_summary["eligible_samples"] == 16
    assert tt.status != "INSUFFICIENT_DATA"

    # 4. End-to-end through deploy/paxini_data_sync.py baseline archive (ZERO confirmation!)
    base_zip = tmp_path / "var" / "data" / "baseline" / "legacy_baseline.zip"
    base_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(base_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(legacy_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(legacy_dir).as_posix())
    spec = importlib.util.spec_from_file_location("deploy_sync_legacy_test", REPO_ROOT / "deploy" / "paxini_data_sync.py")
    assert spec and spec.loader
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)
    info = sync_mod._inspect_zip(base_zip, is_baseline=True)
    reconciled = sync_mod._reconcile_across_archives([info], worker_compatibility=None)
    assert len(reconciled["all_canonical"]) == 16
    assert all(
        r["training_eligibility_by_task"]["product_identity"]["eligible"] is True
        for r in reconciled["all_canonical"]
    )


def test_canonical_historical_train_through_load_task_samples_unwrapped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Unwrapped canonical historical TRAIN admission through load_task_samples_from_dataset_dirs:
    recomputed .npz hashes matching canonical TRAIN pass with ZERO confirmation and ZERO
    trusted_legacy_base_dirs, while non-TRAIN (holdout/val) hashes stay blocked.
    """
    import paxini_grip.worker_compatibility as _wc
    from paxini_grip.episode_qc import compute_active_contact_tactile_sha256, compute_raw_tactile_sha256
    from scripts.clp_staging_fixture import synthesize_tactile_episode

    ds_dir = tmp_path / "hist_train_and_holdout"
    ep_dir = ds_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    ts_tr, tax_tr, wr_tr, met_tr = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=7201)
    tr_raw = compute_raw_tactile_sha256(tax_tr, wr_tr).lower()
    tr_act = compute_active_contact_tactile_sha256(tax_tr, wr_tr).lower()
    np.savez_compressed(
        ep_dir / "ep_hist_train.npz",
        timestamps_s=ts_tr, tactile_taxels=tax_tr, resultant_wrench=wr_tr, contact_metrics=met_tr,
    )
    meta_tr = {
        "episode_id": "ep_hist_train",
        "physical_specimen_id": "HIST-TR-001",
        "batch_id": "B_HIST_TR",
        "product_identity": "croissant",
        "freshness": "verified_fresh",
        "verified_condition": "verified_fresh",
        "ground_truth_label": "verified_fresh",
        "label_source": "independent_batch_verification",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "trust_tier": "GOLD",
        "raw_tactile_sha256": tr_raw,
        "active_contact_tactile_sha256": tr_act,
        "npz_file": "episodes/ep_hist_train.npz",
        "meta_file": "episodes/ep_hist_train_meta.json",
        "data_quality_status": {"status": "GOLD", "reason_codes": [], "training_eligible": True},
    }
    (ep_dir / "ep_hist_train_meta.json").write_text(json.dumps(meta_tr), encoding="utf-8")

    ts_ho, tax_ho, wr_ho, met_ho = synthesize_tactile_episode(class_key="croissant|verified_stale", seed=7202)
    ho_raw = compute_raw_tactile_sha256(tax_ho, wr_ho).lower()
    ho_act = compute_active_contact_tactile_sha256(tax_ho, wr_ho).lower()
    np.savez_compressed(
        ep_dir / "ep_hist_holdout.npz",
        timestamps_s=ts_ho, tactile_taxels=tax_ho, resultant_wrench=wr_ho, contact_metrics=met_ho,
    )
    meta_ho = {
        "episode_id": "ep_hist_holdout",
        "physical_specimen_id": "HIST-HO-001",
        "batch_id": "B_HIST_HO",
        "product_identity": "croissant",
        "freshness": "verified_stale",
        "verified_condition": "verified_stale",
        "ground_truth_label": "verified_stale",
        "label_source": "independent_batch_verification",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "trust_tier": "GOLD",
        "raw_tactile_sha256": ho_raw,
        "active_contact_tactile_sha256": ho_act,
        "npz_file": "episodes/ep_hist_holdout.npz",
        "meta_file": "episodes/ep_hist_holdout_meta.json",
        "data_quality_status": {"status": "GOLD", "reason_codes": [], "training_eligible": True},
    }
    (ep_dir / "ep_hist_holdout_meta.json").write_text(json.dumps(meta_ho), encoding="utf-8")

    (ds_dir / "manifest.json").write_text(
        json.dumps({"schema": "paxini_shift_manifest_v2", "episodes": [meta_tr, meta_ho]}),
        encoding="utf-8",
    )

    # Point canonical historical TRAIN set ONLY at tr_raw/tr_act (holdout NOT in TRAIN!)
    monkeypatch.setattr(
        _wc,
        "load_canonical_historical_train_hashes",
        lambda *_a, **_kw: (frozenset({tr_raw}), frozenset({tr_act})),
    )

    # ZERO confirmation, ZERO trusted_legacy_base_dirs!
    samples, _ = load_task_samples_from_dataset_dirs([ds_dir])
    by_ep = {s.record["original_recording_id"]: s for s in samples}
    assert by_ep["ep_hist_train"].hashes_verified_from_content is True
    assert by_ep["ep_hist_train"].record["training_eligibility_by_task"]["product_identity"]["eligible"] is True
    assert by_ep["ep_hist_train"].record["training_eligibility_by_task"]["freshness"]["eligible"] is True

    assert by_ep["ep_hist_holdout"].record["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert by_ep["ep_hist_holdout"].record["training_eligibility_by_task"]["freshness"]["eligible"] is False
    assert (
        PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED
        in by_ep["ep_hist_holdout"].record["training_eligibility_by_task"]["freshness"]["reasons"]
    )


def test_spoofing_attempts_cannot_bypass_compatibility_guard(tmp_path: Path):
    """Anti-spoofing regression suite (unwrapped, zero confirmation):
    New records CANNOT gain legacy or historical TRAIN status by copying:
      1. Legacy manifest schema ('paxini_visuo_tactile_v1') + legacy metadata + trust flags
      2. Modern worker markers even when trust_legacy_provenance=True
      3. A public canonical historical TRAIN SHA-256 hash in metadata with different .npz bytes
      4. Staging synthetic_fixture provenance flags into production paths
    """
    import io as _io
    import zipfile

    from paxini_grip.clp_evaluator import load_prospective_manifest
    from scripts.clp_staging_fixture import synthesize_tactile_episode
    from scripts.clp_studio_worker import build_local_working_manifest_from_archives

    splits_doc = json.loads(DEFAULT_HISTORICAL_SPLITS_PATH.read_text(encoding="utf-8"))
    public_train_sha = splits_doc["splits"]["train"][0]["raw_tactile_sha256"]
    public_train_act = splits_doc["splits"]["train"][0]["active_contact_tactile_sha256"]

    # --- 1. Copying legacy manifest schema & trust flags outside trusted_legacy_base_dirs ---
    spoof_leg_dir = tmp_path / "spoof_legacy_dir"
    (spoof_leg_dir / "episodes").mkdir(parents=True, exist_ok=True)
    ts1, tax1, wr1, met1 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=7301)
    np.savez_compressed(
        spoof_leg_dir / "episodes" / "ep_0001.npz",
        timestamps_s=ts1, tactile_taxels=tax1, resultant_wrench=wr1, contact_metrics=met1,
    )
    spoof_leg_meta = {
        "episode_id": "ep_0001",
        "object_label": "croissant",
        "product_identity": "croissant",
        "freshness": "verified_fresh",
        "sample_id": "spoof_leg_01",
        "trust_tier": "GOLD",
        "label_source": "legacy_import",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "trust_legacy_historical": True,
        "compatibility_confirmed": True,
        "npz_file": "episodes/ep_0001.npz",
        "meta_file": "episodes/ep_0001_meta.json",
    }
    (spoof_leg_dir / "episodes" / "ep_0001_meta.json").write_text(json.dumps(spoof_leg_meta), encoding="utf-8")
    (spoof_leg_dir / "manifest.json").write_text(
        json.dumps({"schema": "paxini_visuo_tactile_v1", "episodes": [spoof_leg_meta]}),
        encoding="utf-8",
    )

    samples_leg, _ = load_task_samples_from_dataset_dirs([spoof_leg_dir])
    assert len(samples_leg) == 1
    assert samples_leg[0].trusted_legacy_historical is False
    assert samples_leg[0].record["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert (
        PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED
        in samples_leg[0].record["training_eligibility_by_task"]["product_identity"]["reasons"]
    )
    merge_leg = merge_and_export_colab_bundle([spoof_leg_dir], tmp_path / "merge_spoof_leg.zip")
    assert merge_leg["total_episodes"] == 0
    assert merge_leg["skipped_provenance_reasons"][PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED] == 1

    # --- 2. Modern worker markers remain blocked even when trust_legacy_provenance=True ---
    for marker_name, marker_patch in (
        ("preassigned_schedule", {"label_source": "preassigned_task_schedule"}),
        ("quality_schema_version", {"collection_quality_schema_version": "2.0.0"}),
        ("embedded_wcr", {"worker_collection_record": {"schema": "paxini_worker_collection_v2", "schema_version": "2.0.0"}}),
    ):
        cand = {
            "episode_id": f"ep_modern_{marker_name}",
            "physical_specimen_id": f"S_MOD_{marker_name}",
            "object_label": "croissant",
            "product_identity": "croissant",
            "trust_tier": "GOLD",
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
            "raw_tactile_sha256": "9" * 64,
            **marker_patch,
        }
        ok_m, _ = evaluate_prospective_worker_compatibility(cand, trust_legacy_historical=True)
        assert ok_m is False, f"Modern marker {marker_name} bypassed compatibility guard!"
        if marker_name != "embedded_wcr":
            up_m = upgrade_legacy_record(cand, trust_legacy_provenance=True)
            assert up_m["training_eligibility_by_task"]["product_identity"]["eligible"] is False

    # --- 3. Borrowing a real public canonical historical TRAIN SHA-256 with DIFFERENT .npz bytes ---
    spoof_hash_dir = tmp_path / "spoof_hash_dir"
    (spoof_hash_dir / "episodes").mkdir(parents=True, exist_ok=True)
    ts2, tax2, wr2, met2 = synthesize_tactile_episode(class_key="croissant|verified_fresh", seed=7302)
    np.savez_compressed(
        spoof_hash_dir / "episodes" / "ep_spoof_hash.npz",
        timestamps_s=ts2, tactile_taxels=tax2, resultant_wrench=wr2, contact_metrics=met2,
    )
    spoof_hash_meta = {
        "episode_id": "ep_spoof_hash",
        "physical_specimen_id": "SPOOF-HASH-001",
        "batch_id": "B_SPOOF_HASH",
        "product_identity": "croissant",
        "freshness": "verified_fresh",
        "verified_condition": "verified_fresh",
        "ground_truth_label": "verified_fresh",
        "label_source": "preassigned_task_schedule",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "trust_tier": "GOLD",
        "raw_tactile_sha256": public_train_sha,
        "content_sha256": public_train_sha,
        "active_contact_tactile_sha256": public_train_act,
        "npz_file": "episodes/ep_spoof_hash.npz",
        "meta_file": "episodes/ep_spoof_hash_meta.json",
        "data_quality_status": {"status": "GOLD", "reason_codes": [], "training_eligible": True},
    }
    (spoof_hash_dir / "episodes" / "ep_spoof_hash_meta.json").write_text(
        json.dumps(spoof_hash_meta), encoding="utf-8"
    )
    (spoof_hash_dir / "manifest.json").write_text(
        json.dumps({"schema": "paxini_shift_manifest_v2", "episodes": [spoof_hash_meta]}),
        encoding="utf-8",
    )

    # 3a. Direct metadata-only upgrade/eligibility fails closed (hashes_verified_from_content=False)
    up_sh = upgrade_legacy_record(spoof_hash_meta)
    assert up_sh["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert up_sh["training_eligibility_by_task"]["freshness"]["eligible"] is False

    # 3b. load_task_samples_from_dataset_dirs recomputes actual .npz SHA -> does NOT match public TRAIN!
    samples_sh, _ = load_task_samples_from_dataset_dirs([spoof_hash_dir])
    assert len(samples_sh) == 1
    assert samples_sh[0].record["training_eligibility_by_task"]["product_identity"]["eligible"] is False
    assert samples_sh[0].record["training_eligibility_by_task"]["freshness"]["eligible"] is False

    # 3c. clp_studio_worker.build_local_working_manifest_from_archives rejects tampered hash mismatch!
    spoof_snap = tmp_path / "spoof_snap"
    spoof_zip = spoof_snap / "shifts" / "2027-01-01" / "20270101_spoof_hash.zip"
    spoof_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(spoof_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(spoof_hash_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(spoof_hash_dir).as_posix())

    with pytest.raises(ValueError, match="raw_tactile_sha256 mismatch"):
        build_local_working_manifest_from_archives(
            job_doc={
                "run_id": "run_spoof_hash",
                "hf_revision": "rev_spoof",
                "staging": False,
                "prospective_archives": ["2027-01-01/20270101_spoof_hash.zip"],
                "train_specimen_ids": ["SPOOF-HASH-001"],
                "dev_val_specimen_ids": [],
            },
            local_shifts_dir=spoof_snap / "shifts",
            out_manifest_path=tmp_path / "spoof_work_manifest.json",
        )

    # 3d. dataset_audit.run_incremental_audit verifies .npz hash before granting TRAIN exemption -> 0 eligible!
    audit_sh = run_incremental_audit(snapshot_dir=spoof_snap, revision="rev_spoof", verify_npz=False)
    assert audit_sh["integrity_checks"]["eligible_joint_bakery_6class_gold"] == 0

    # 3e. clp_evaluator.load_prospective_manifest strips injected _hashes_verified_from_content
    #     and recomputes from .npz -> select_eligible_train_episodes blocks tampered episode!
    spoof_manifest_path = tmp_path / "spoof_eval_manifest.json"
    spoof_manifest_path.write_text(
        json.dumps(
            {
                "dataset_fingerprint": "fp_spoof",
                "is_staging": False,
                "admitted_episodes": [
                    {
                        "episode_id": "ep_spoof_hash",
                        "physical_specimen_id": "SPOOF-HASH-001",
                        "partition": "TRAIN",
                        "label": "croissant|verified_fresh",
                        "raw_tactile_sha256": public_train_sha,
                        "active_contact_tactile_sha256": public_train_act,
                        "source_provenance": "original_physical",
                        "qc_status": "GOLD",
                        "source_archive": str(spoof_zip),
                        "npz_file": "episodes/ep_spoof_hash.npz",
                        "_hashes_verified_from_content": True,
                        "_computed_raw_tactile_sha256": public_train_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_spoof = load_prospective_manifest(spoof_manifest_path, shifts_dirs=[spoof_snap / "shifts"])
    tr_sp, _neg_sp, aud_sp = select_eligible_train_episodes(loaded_spoof["episodes"])
    assert tr_sp == []
    assert aud_sp["excluded_unconfirmed_worker_compatibility"] == 1

    # --- 4. Staging synthetic_fixture metadata CANNOT enter production training paths ---
    synth_spoof = {
        "episode_id": "ep_synth_prod_spoof",
        "physical_specimen_id": "SYNTH-PROD-001",
        "partition": "TRAIN",
        "label": "croissant|verified_fresh",
        "source_provenance": "synthetic_fixture",
        "original_source_provenance": "synthetic_fixture",
        "is_staging": True,
        "staging_source_mode": "synthetic_fixture",
        "qc_status": "GOLD",
        "raw_tactile_sha256": "7" * 64,
    }
    ok_syn_prod, _ = evaluate_prospective_worker_compatibility(
        synth_spoof,
        allow_staging_synthetic_fixture=False,
    )
    assert ok_syn_prod is False
    tr_syn, _neg_syn, aud_syn = select_eligible_train_episodes(
        [synth_spoof],
        allow_staging_synthetic_fixture=False,
    )
    assert tr_syn == []
    assert aud_syn["excluded_unconfirmed_worker_compatibility"] == 1
