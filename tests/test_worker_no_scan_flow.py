"""Regression tests for the zero-scan worker flow: press 'Tugas berikutnya' (N) -> squeeze.

Covers:
1. Fresh start with schedule + specimen hierarchy -> press N -> squeeze records immediately.
2. Restart mid-batch -> press N -> resumes the same incomplete batch (never skips) and records.
3. 4th squeeze on a piece auto-advances silently to the next auto-generated piece in the same
   batch (preserving 3-touch limit semantics per piece and storage age without blocking on AGE_H).
4. Completing task 1 -> pressing N advances to task 2 (including verified_stale) -> squeezes record.
5. Optional explicit bag-ID scan still works when scanned.
6. No-batch message tells the worker to press 'Tugas berikutnya' (ID/EN/ZH/MS) and product name
   is shown prominently in the instruction panel.
"""

from __future__ import annotations

import json
from pathlib import Path

from paxini_grip.batch_collection import BatchCollectionSession, load_task_schedule
from paxini_grip.i18n import t
from paxini_grip.rerun_ui import format_worker_instruction_markdown
from paxini_grip.sensor_health import (
    SensorHealthConfig,
    SensorHealthMonitor,
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
)
from paxini_grip.specimen_identity import HierarchicalCollectionStateMachine
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import (
    WorkerDatasetSink,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
)

DT = 1.0 / 91.0
FINGERS = THUMB_FOUR_SENSOR_GLOVE_FINGERS


def _pts(lsb: int = 0, n_hot: int = 0, n: int = 85):
    return [(0, 0, lsb)] * n_hot + [(0, 0, 0)] * (n - n_hot)


def _mk_frame(t: float, fz: float, *, hot_lsb: int = 0, n_hot: int = 0) -> HardwareFrameSample:
    return HardwareFrameSample(
        timestamp_s=t,
        forces_n={f: (0.04 if fz >= 0.4 else 0.0, 0.0, float(fz)) for f in FINGERS},
        distributed_lsb={f: _pts(hot_lsb, n_hot) for f in FINGERS},
    )


def _write_schedule(path: Path, *, target_1: int = 5, target_2: int = 4) -> Path:
    path.write_text(
        json.dumps(
            {
                "site_id": "toko_jkt",
                "tasks": [
                    {
                        "task_id": "T1",
                        "product": "white_sandwich_bread",
                        "batch_id": "B20270101-FRESH",
                        "verified_condition": "verified_fresh",
                        "target": target_1,
                    },
                    {
                        "task_id": "T2",
                        "product": "brioche_bun",
                        "batch_id": "B20270101-STALE",
                        "verified_condition": "verified_stale",
                        "target": target_2,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _make_controller(
    batch_dir: Path,
    hier_dir: Path,
    shift_dir: Path,
    sched_path: Path,
    *,
    session_id: str = "sess_1",
):
    session = BatchCollectionSession(batch_dir, worker_id="op_worker")
    hierarchy = HierarchicalCollectionStateMachine(
        hier_dir, worker_id="op_worker", session_id=session_id, glove_id="glove_win_01"
    )
    sink = WorkerDatasetSink(shift_dir, device_id="glove_win_01", site_id="toko_jkt", run_qc=True)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8)
    mon = SensorHealthMonitor(FINGERS, config=SensorHealthConfig(steady_window_frames=8))
    ctrl = WorkerModeController(
        session,
        lang="id",
        calibration=cal,
        sensor_health=mon,
        quality=WorkerQualityConfig(
            min_pinch_s=0.25,
            release_debounce_s=0.10,
            feedback_hold_s=0.05,
            pre_contact_buffer_frames=10,
        ),
        schedule=load_task_schedule(sched_path),
        episode_sink=sink,
        hierarchy=hierarchy,
        expected_fingers=FINGERS,
        enforce_pre_shift_gate=True,
    )
    probe = [_mk_frame(0.01 * i, 0.02, hot_lsb=1, n_hot=2) for i in range(3)]
    ctrl.on_glove_connected(FINGERS, now=0.03, probe_frames=probe, require_probe_frames=True)
    t = 0.05
    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, 0.01), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.calibration_status == "ready"
    return ctrl, session, hierarchy, sink, t


def _squeeze(ctrl: WorkerModeController, t: float, peak: float = 2.4) -> float:
    for _ in range(12):
        ctrl.process_frame(_mk_frame(t, 0.01), now=t)
        t += DT
    for _ in range(32):
        ctrl.process_frame(_mk_frame(t, peak, hot_lsb=12, n_hot=10), now=t)
        t += DT
    for _ in range(18):
        ctrl.process_frame(_mk_frame(t, 0.01), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    return t + 0.25


def test_fresh_start_press_n_squeeze_records_and_4th_auto_advances_piece(tmp_path: Path):
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=5, target_2=4)
    ctrl, session, hierarchy, sink, t = _make_controller(
        tmp_path / "batch", tmp_path / "hier", tmp_path / "shift", sched_path
    )

    # Fresh start -> press N ("Tugas berikutnya") -> auto-starts P01 and shows product prominently
    ctrl.handle_action("next_task", now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert session.active_task is not None
    assert session.active_task.batch_id == "B20270101-FRESH"
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().slice_id == "P0001"
    instr_md = format_worker_instruction_markdown(ctrl.hud_snapshot())
    assert "White sandwich bread" in instr_md

    # Squeezes 1..3 record on P01 (pinch_index 1, 2, 3); 4th squeeze auto-advances to P02 (pinch_index 1)!
    recorded = []
    for peak in (2.2, 2.35, 2.5, 2.65, 2.8):
        t = _squeeze(ctrl, t, peak=peak)
        assert sink.last_saved_meta is not None
        recorded.append(
            (
                sink.last_saved_meta["physical_specimen_id"],
                sink.last_saved_meta["pinch_index"],
                sink.last_saved_meta["storage_duration_hours"],
            )
        )

    assert session.progress().accepted == 5
    assert session.progress().complete is True
    assert ctrl.phase == WorkerPhase.BATCH_COMPLETE
    assert recorded[:3] == [
        ("toko_jkt-BKG01-L01-P0001", 1, 0.0),
        ("toko_jkt-BKG01-L01-P0001", 2, 0.0),
        ("toko_jkt-BKG01-L01-P0001", 3, 0.0),
    ]
    assert recorded[3] == ("toko_jkt-BKG01-L01-P0002", 1, 0.0)
    assert recorded[4] == ("toko_jkt-BKG01-L01-P0002", 2, 0.0)

    # Task 1 complete -> press N advances to Task 2 (verified_stale) without asking for scan or AGE_H!
    ctrl.handle_action("next_task", now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert session.active_task.batch_id == "B20270101-STALE"
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().storage_duration_hours == 24.0
    assert "Brioche bun" in format_worker_instruction_markdown(ctrl.hud_snapshot())

    # 4 squeezes on verified_stale task: 3 on P01 + auto-advance to P02 at 24h (never blocks on AGE_H!)
    stale_rec = []
    for peak in (2.1, 2.25, 2.4, 2.55):
        t = _squeeze(ctrl, t, peak=peak)
        assert sink.last_saved_meta is not None
        stale_rec.append(
            (
                sink.last_saved_meta["physical_specimen_id"],
                sink.last_saved_meta["pinch_index"],
                sink.last_saved_meta["storage_duration_hours"],
            )
        )
    assert session.progress().accepted == 4
    assert session.progress().complete is True
    assert stale_rec[0] == ("toko_jkt-BKG01-L01-P0001", 1, 24.0)
    assert stale_rec[2] == ("toko_jkt-BKG01-L01-P0001", 3, 24.0)
    assert stale_rec[3] == ("toko_jkt-BKG01-L01-P0002", 1, 24.0)


def test_restart_mid_batch_press_n_resumes_same_batch_and_records(tmp_path: Path):
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=5, target_2=4)
    batch_dir = tmp_path / "batch"
    hier_dir = tmp_path / "hier"

    # Launch 1: press N, record 2 squeezes on Task 1 (incomplete: 2/5)
    ctrl1, session1, _hier1, _sink1, t1 = _make_controller(
        batch_dir, hier_dir, tmp_path / "shift_1", sched_path, session_id="launch_1"
    )
    ctrl1.handle_action("next_task", now=t1)
    ctrl1.tick(t1 + 0.2)
    t1 += 0.25
    t1 = _squeeze(ctrl1, t1, peak=2.2)
    t1 = _squeeze(ctrl1, t1, peak=2.4)
    assert session1.progress().accepted == 2
    assert session1.active_task.batch_id == "B20270101-FRESH"

    # Launch 2 (app restart mid-batch): pressing N MUST resume B20270101-FRESH (NOT jump to T2) and record!
    ctrl2, session2, hier2, sink2, t2 = _make_controller(
        batch_dir, hier_dir, tmp_path / "shift_2", sched_path, session_id="launch_2"
    )
    ctrl2.handle_action("next_task", now=t2)
    ctrl2.tick(t2 + 0.2)
    t2 += 0.25
    assert session2.active_task is not None
    assert session2.active_task.batch_id == "B20270101-FRESH"
    assert hier2.active_identity() is not None

    # Squeeze 3 finishes P01 (3/3); Squeeze 4 auto-advances to P02 and records!
    t2 = _squeeze(ctrl2, t2, peak=2.55)
    assert sink2.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG01-L01-P0001"
    assert sink2.last_saved_meta["pinch_index"] == 3
    t2 = _squeeze(ctrl2, t2, peak=2.7)
    assert sink2.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG01-L01-P0002"
    assert sink2.last_saved_meta["pinch_index"] == 1
    assert session2.progress().accepted == 4


def test_optional_bag_scan_still_works_and_no_batch_message_mentions_next_task(tmp_path: Path):
    # i18n check across all 4 languages: no 'pindai'/'scan' in batch_not_ready_no_record
    assert "Tugas berikutnya" in t("batch_not_ready_no_record", "id")
    assert "pindai" not in t("batch_not_ready_no_record", "id").lower()
    assert "Next task" in t("batch_not_ready_no_record", "en")
    assert "下一个任务" in t("batch_not_ready_no_record", "zh")
    assert "Tugasan seterusnya" in t("batch_not_ready_no_record", "ms")

    # Optional explicit bag scan still binds the scanned bag ID when the worker scans one
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=5, target_2=4)
    ctrl, session, hierarchy, sink, t_now = _make_controller(
        tmp_path / "batch", tmp_path / "hier", tmp_path / "shift", sched_path
    )
    ctrl.handle_action("next_task", now=t_now)
    ctrl.tick(t_now + 0.2)
    t_now += 0.25
    ctrl.handle_scan("toko_jkt-BKG09-L02-P07", now=t_now)
    ctrl.tick(t_now + 0.2)
    t_now += 0.25
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().physical_specimen_id == "toko_jkt-BKG09-L02-P07"
    t_now = _squeeze(ctrl, t_now, peak=2.3)
    assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG09-L02-P07"
    assert session.progress().accepted == 1
