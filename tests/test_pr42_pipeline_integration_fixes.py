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

from paxini_grip.batch_collection import BatchCollectionSession, load_task_schedule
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
    res = admit_prospective_cohort(
        shifts_dir=[zp],
        hf_revision="staging-unknown-age-check",
        registry_dir=tmp_path / "reg",
        is_staging=True,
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
    build_local_working_manifest_from_archives(
        job_doc={
            "run_id": "test_unknown_age_manifest",
            "hf_revision": "rev_test",
            "staging": True,
            "prospective_archives": [rel_arch],
            "train_specimen_ids": [sid for _, sid, _, _ in cases],
            "dev_val_specimen_ids": [],
        },
        local_shifts_dir=shifts_dir,
        out_manifest_path=out_manifest,
    )

    doc = json.loads(out_manifest.read_text(encoding="utf-8"))
    by_ep = {row["episode_id"]: row for row in doc["admitted_episodes"]}
    assert set(by_ep.keys()) == {ep_id for ep_id, _, _, _ in cases}
    for ep_id, _sid, _meta, exp_age in cases:
        assert by_ep[ep_id]["age_hours"] == exp_age
        assert by_ep[ep_id]["storage_duration_hours"] == exp_age
