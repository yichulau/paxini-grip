"""End-to-end tests for the zero-scan preassigned-task worker flow & specimen integrity.

Covers YC's exact specification:
1. Open app -> assigned product + condition auto-displayed -> 3 pinches -> 'Ganti ke roti berikutnya.'
   with [Sudah ganti roti] -> 4th pinch before confirmation REFUSED (no silent specimen ID minting) ->
   confirm -> continues on same product/condition/task -> reaches target -> 'Tugas selesai!' ->
   press 'Tugas berikutnya' -> next assigned bread + condition (unknown storage age NEVER fabricated) ->
   all tasks done -> 'Semua tugas selesai!'.
2. Mid-batch restart (both mid-piece 2/3 and awaiting-bread-change 3/3) resumes cleanly.
3. Windows installer schedule provisioning: fresh install provisions approved schedule; upgrade of an
   existing install preserves valid schedule and existing progress, and restores missing/empty schedule
   without clobbering progress.
4. Schedule missing / empty -> clear Indonesian supervisor block, collection blocked, pressing
   'Tugas berikutnya' never tells worker to press 'Tugas berikutnya' again.
5. Zero scanning instructions ('pindai'/'scan'/'imbas'/'扫描') in any ordinary Worker Mode prompt
   across ID/EN/ZH/MS.
6. Optional explicit bag-ID scan still works if scanned.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from paxini_grip.batch_collection import BatchCollectionSession, TaskSchedule, load_task_schedule
from paxini_grip.i18n import SUPPORTED_LANGUAGES, all_keys, t
from paxini_grip.prospective_admission import extract_specimen_identity
from paxini_grip.rerun_ui import format_worker_instruction_markdown, format_worker_status_markdown
from paxini_grip.sensor_health import (
    SensorHealthConfig,
    SensorHealthMonitor,
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
)
from paxini_grip.specimen_identity import HierarchicalCollectionStateMachine
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import (
    WORKER_KEY_ACTIONS,
    WorkerDatasetSink,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def _write_schedule(path: Path, *, target_1: int = 4, target_2: int = 4) -> Path:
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
                        "storage_duration_hours": 0,
                        "target": target_1,
                    },
                    {
                        "task_id": "T2",
                        "product": "brioche_bun",
                        "batch_id": "B20270101-STALE",
                        "verified_condition": "verified_stale",
                        # Deliberately omit storage_duration_hours: must stay unknown, NEVER fabricated!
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
    sched_path: Path | None,
    *,
    session_id: str = "sess_1",
    auto_load_first_task: bool = True,
):
    session = BatchCollectionSession(batch_dir, worker_id="op_worker")
    hierarchy = HierarchicalCollectionStateMachine(
        hier_dir, worker_id="op_worker", session_id=session_id, glove_id="glove_win_01"
    )
    sink = WorkerDatasetSink(shift_dir, device_id="glove_win_01", site_id="toko_jkt", run_qc=True)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8)
    mon = SensorHealthMonitor(FINGERS, config=SensorHealthConfig(steady_window_frames=8))
    schedule = load_task_schedule(sched_path) if sched_path is not None else None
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
        schedule=schedule,
        episode_sink=sink,
        hierarchy=hierarchy,
        expected_fingers=FINGERS,
        enforce_pre_shift_gate=True,
    )
    if auto_load_first_task and ctrl._has_valid_schedule() and ctrl.session.active_task is None:
        ctrl.select_next_task(now=0.0)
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


def test_end_to_end_preassigned_flow_with_explicit_bread_change_and_unknown_age(tmp_path: Path):
    """Full end-to-end flow:
    open app -> assigned product+condition auto-displayed -> 3 pinches -> 'Ganti ke roti berikutnya.'
    (4th pinch before confirmation blocked, no silent piece minting) -> [Sudah ganti roti] ->
    continue -> reach target -> 'Tugas selesai!' -> Tugas berikutnya -> next bread+condition
    (missing age stays 'unknown', never fabricated) -> complete all -> 'Semua tugas selesai!'.
    """
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=4, target_2=4)
    ctrl, session, hierarchy, sink, t = _make_controller(
        tmp_path / "batch", tmp_path / "hier", tmp_path / "shift", sched_path
    )

    # 1. Open app: Task 1 auto-displayed with product + condition (no scan!)
    assert session.active_task is not None
    assert session.active_task.batch_id == "B20270101-FRESH"
    assert ctrl.phase == WorkerPhase.READY
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().slice_id == "P0001"
    snap_open = ctrl.hud_snapshot()
    assert snap_open.awaiting_bread_change is False
    status_open = format_worker_status_markdown(snap_open)
    assert "White sandwich bread" in status_open

    # 2. 3 pinches on P0001 -> after 3rd pinch, prompt 'Ganti ke roti berikutnya.' + [Sudah ganti roti]
    for idx, peak in enumerate((2.2, 2.35, 2.5), start=1):
        t = _squeeze(ctrl, t, peak=peak)
        assert sink.last_saved_meta is not None
        assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_FRESH-L01-P0001"
        assert sink.last_saved_meta["pinch_index"] == idx
        assert sink.last_saved_meta["storage_duration_hours"] == 0.0
        assert sink.last_saved_meta["storage_age_status"] == "known"

    assert session.progress().accepted == 3
    snap_change = ctrl.hud_snapshot()
    assert snap_change.awaiting_bread_change is True
    assert ctrl.instruction_key == "change_bread_prompt"
    assert "Ganti ke roti berikutnya." in format_worker_instruction_markdown(snap_change)
    assert hierarchy.active_identity().slice_id == "P0001"  # NOT silently incremented!

    # 3. 4th pinch BEFORE confirming [Sudah ganti roti] MUST be refused (specimen integrity!)
    prev_saved_meta = sink.last_saved_meta
    t = _squeeze(ctrl, t, peak=2.6)
    assert session.progress().accepted == 3
    assert hierarchy.active_identity().slice_id == "P0001"
    assert sink.last_saved_meta is prev_saved_meta
    assert ctrl.instruction_key == "change_bread_prompt"

    # 4. Worker confirms [Sudah ganti roti] -> advances to P0002 on SAME product/condition/task
    ctrl.handle_action("confirm", now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.hud_snapshot().awaiting_bread_change is False
    assert session.active_task.batch_id == "B20270101-FRESH"
    assert hierarchy.active_identity().slice_id == "P0002"

    # 5. 4th pinch now records on P0002 and completes Task 1 -> 'Tugas selesai! ... Tekan Tugas berikutnya.'
    t = _squeeze(ctrl, t, peak=2.65)
    assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_FRESH-L01-P0002"
    assert sink.last_saved_meta["pinch_index"] == 1
    assert session.progress().accepted == 4
    assert session.progress().complete is True
    assert ctrl.phase == WorkerPhase.BATCH_COMPLETE
    done_md = format_worker_instruction_markdown(ctrl.hud_snapshot())
    assert "Tugas selesai!" in done_md
    assert "Tugas berikutnya" in done_md
    assert "pindai" not in done_md.lower()

    # 6. Worker presses 'Tugas berikutnya' -> Task 2 (Brioche bun, verified_stale, NO assigned age)
    ctrl.handle_action("next_task", now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert session.active_task.batch_id == "B20270101-STALE"
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().slice_id == "P0001"
    snap_t2 = ctrl.hud_snapshot()
    assert snap_t2.age_hours is None  # NEVER fabricated as 24h or 0h!
    status_t2 = format_worker_status_markdown(snap_t2)
    assert "Brioche bun" in status_t2
    assert "belum diketahui" in status_t2

    # 7. Complete Task 2: 3 pinches -> change-bread prompt -> confirm -> 4th pinch -> 'Semua tugas selesai!'
    # Verify unknown age stays None / HUNK (NEVER 0.0 / H000) in SpecimenIdentity, hierarchy state,
    # saved episode metadata, AND prospective admission extraction!
    ident_t2 = hierarchy.active_identity()
    assert ident_t2 is not None
    assert ident_t2.age_hours is None
    assert ident_t2.storage_duration_hours is None
    assert ident_t2.age_tag == "HUNK"
    assert "/H000" not in ident_t2.checkpoint_uid
    for idx, peak in enumerate((2.1, 2.25, 2.4), start=1):
        t = _squeeze(ctrl, t, peak=peak)
        assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_STALE-L01-P0001"
        assert sink.last_saved_meta["pinch_index"] == idx
        assert sink.last_saved_meta["storage_age_status"] == "unknown"
        assert sink.last_saved_meta["storage_duration_hours"] is None  # NEVER fabricated!
        assert sink.last_saved_meta["age_hours"] is None
        assert sink.last_saved_meta["specimen_hierarchy"]["age_hours"] is None
        assert sink.last_saved_meta["specimen_hierarchy"]["age_tag"] == "HUNK"
        parsed_adm = extract_specimen_identity(
            sink.last_saved_meta, episode_id=f"ep_t2_{idx}", recording_domain="bread"
        )
        assert parsed_adm.age_hours is None

    # All 3 touches sit under the single HUNK checkpoint (never H000) on P0001
    hist_t2_p1 = hierarchy.piece_history("toko_jkt-B20270101_STALE-L01-P0001")
    assert "HUNK" in hist_t2_p1["checkpoints"]
    assert "H000" not in hist_t2_p1["checkpoints"]
    assert hist_t2_p1["checkpoints"]["HUNK"]["accepted_touches"] == 3
    assert hist_t2_p1["checkpoints"]["HUNK"]["age_hours"] is None
    assert hist_t2_p1["last_age_hours"] is None

    assert ctrl.hud_snapshot().awaiting_bread_change is True
    ctrl.handle_action("changed_bread", now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert hierarchy.active_identity().slice_id == "P0002"
    t = _squeeze(ctrl, t, peak=2.55)
    assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_STALE-L01-P0002"
    assert sink.last_saved_meta["storage_age_status"] == "unknown"
    assert sink.last_saved_meta["storage_duration_hours"] is None

    assert ctrl.shift_complete() is True
    assert ctrl.phase == WorkerPhase.BATCH_COMPLETE
    all_done_md = format_worker_instruction_markdown(ctrl.hud_snapshot())
    assert "Semua tugas selesai!" in all_done_md


def test_restart_mid_batch_resumes_piece_and_change_bread_state(tmp_path: Path):
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=5, target_2=4)
    batch_dir = tmp_path / "batch"
    hier_dir = tmp_path / "hier"

    # Launch 1: record 2/3 pinches on P0001 (Task 1 incomplete: 2/5)
    ctrl1, session1, _h1, _s1, t1 = _make_controller(
        batch_dir, hier_dir, tmp_path / "shift_1", sched_path, session_id="launch_1"
    )
    t1 = _squeeze(ctrl1, t1, peak=2.2)
    t1 = _squeeze(ctrl1, t1, peak=2.4)
    assert session1.progress().accepted == 2

    # Launch 2 (restart mid-piece): pressing N resumes Task 1 on P0001 at 2/3 (does NOT skip to Task 2!)
    ctrl2, session2, hier2, sink2, t2 = _make_controller(
        batch_dir, hier_dir, tmp_path / "shift_2", sched_path, session_id="launch_2"
    )
    ctrl2.handle_action("next_task", now=t2)
    ctrl2.tick(t2 + 0.2)
    t2 += 0.25
    assert session2.active_task.batch_id == "B20270101-FRESH"
    assert hier2.active_identity().slice_id == "P0001"
    t2 = _squeeze(ctrl2, t2, peak=2.55)
    assert sink2.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_FRESH-L01-P0001"
    assert sink2.last_saved_meta["pinch_index"] == 3
    assert ctrl2.hud_snapshot().awaiting_bread_change is True

    # Launch 3 (restart while awaiting bread change at 3/3): STILL prompts 'Ganti ke roti berikutnya.'
    ctrl3, session3, hier3, sink3, t3 = _make_controller(
        batch_dir, hier_dir, tmp_path / "shift_3", sched_path, session_id="launch_3"
    )
    assert session3.active_task.batch_id == "B20270101-FRESH"
    assert hier3.active_identity().slice_id == "P0001"
    assert ctrl3.hud_snapshot().awaiting_bread_change is True
    assert ctrl3.instruction_key == "change_bread_prompt"

    # Confirm bread changed -> advances to P0002 and records pinch 4
    ctrl3.handle_action("confirm", now=t3)
    ctrl3.tick(t3 + 0.2)
    t3 += 0.25
    t3 = _squeeze(ctrl3, t3, peak=2.7)
    assert sink3.last_saved_meta["physical_specimen_id"] == "toko_jkt-B20270101_FRESH-L01-P0002"
    assert sink3.last_saved_meta["pinch_index"] == 1
    assert session3.progress().accepted == 4


def test_missing_or_empty_schedule_shows_supervisor_block_and_blocks_collection(tmp_path: Path):
    # No schedule at all (schedule=None) -> clear Indonesian supervisor message, collection blocked!
    ctrl, session, _hier, sink, t_now = _make_controller(
        tmp_path / "batch", tmp_path / "hier", tmp_path / "shift", None, auto_load_first_task=False
    )
    assert ctrl.phase == WorkerPhase.NEEDS_BATCH
    instr_md = format_worker_instruction_markdown(ctrl.hud_snapshot())
    assert "supervisor" in instr_md.lower()
    assert "pindai" not in instr_md.lower()

    # Pressing Tugas berikutnya when schedule is None must NOT loop to "tekan 'Tugas berikutnya'"
    ctrl.handle_action("next_task", now=t_now)
    assert ctrl.feedback_key == "schedule_missing_supervisor"
    assert ctrl.guidance_key == "schedule_missing_supervisor_detail"
    msg = t(ctrl.feedback_key, "id")
    assert "supervisor" in msg.lower()
    assert "tugas berikutnya" not in msg.lower()

    # Squeezing without an assigned schedule is strictly blocked (0 recordings)
    t_now = _squeeze(ctrl, t_now, peak=2.4)
    assert session.episodes() == []
    assert sink.last_saved_meta is None
    assert ctrl.feedback_key == "schedule_missing_supervisor"

    # Empty schedule (tasks=[]) also triggers supervisor block
    ctrl.schedule = TaskSchedule(tasks=())
    ctrl.handle_action("next_task", now=t_now)
    assert ctrl.feedback_key == "schedule_missing_supervisor"


def test_windows_installer_provisions_and_upgrades_schedule_without_clobbering_progress(tmp_path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "win_launcher_sched_test",
        REPO_ROOT / "packaging" / "windows" / "launcher" / "paxini_app_launcher.py",
    )
    assert spec and spec.loader
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    app_root = tmp_path / "app"
    (app_root / "resources").mkdir(parents=True)
    default_src = REPO_ROOT / "packaging" / "windows" / "default_batch_tasks.json"
    assert default_src.is_file()
    (app_root / "resources" / "default_batch_tasks.json").write_text(
        default_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    worker_home = tmp_path / "worker_home"
    monkeypatch.setenv("COMPUTERNAME", "STATION-01")

    # 1. Fresh install provisions approved 12-task schedule (T101..T112) with zero fabricated age
    launcher._ensure_worker_dirs(worker_home)
    launcher._seed_bundled_config(app_root, worker_home)
    dst_tasks = worker_home / "config" / "batch_tasks.json"
    assert dst_tasks.is_file()
    sched = load_task_schedule(dst_tasks)
    assert len(sched.tasks) == 12
    assert sched.tasks[0].task_id == "T101"
    assert sched.tasks[0].batch_id == "B20261229-WHITE-STALE-1"
    assert all(task.storage_duration_hours is None for task in sched.tasks)
    assert all("__DEV__" not in task.batch_id for task in sched.tasks)

    # 2. Simulate existing worker progress + existing custom schedule of same version
    progress_file = worker_home / "state" / "batch_collection" / "batch_session_state.json"
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file.write_text('{"accepted": 7}', encoding="utf-8")
    custom_sched = json.loads(dst_tasks.read_text(encoding="utf-8"))
    custom_sched["tasks"][0]["notes"] = "keep_me_on_upgrade"
    dst_tasks.write_text(json.dumps(custom_sched), encoding="utf-8")

    # Upgrade run: preserves existing valid schedule AND existing progress!
    launcher._seed_bundled_config(app_root, worker_home)
    assert json.loads(dst_tasks.read_text(encoding="utf-8"))["tasks"][0]["notes"] == "keep_me_on_upgrade"
    assert json.loads(progress_file.read_text(encoding="utf-8"))["accepted"] == 7

    # 3. Existing install with empty/corrupt schedule -> restored cleanly WITHOUT touching progress!
    dst_tasks.write_text(json.dumps({"tasks": []}), encoding="utf-8")
    launcher._seed_bundled_config(app_root, worker_home)
    restored = load_task_schedule(dst_tasks)
    assert len(restored.tasks) >= 2
    assert json.loads(progress_file.read_text(encoding="utf-8"))["accepted"] == 7


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_zero_scanning_instructions_in_ordinary_worker_mode_across_all_languages(lang: str):
    ordinary_keys = (
        "batch_scan_prompt",
        "batch_select_prompt",
        "batch_selected",
        "batch_resumed",
        "batch_complete",
        "batch_invalid_code",
        "batch_conflict",
        "batch_not_ready_no_record",
        "no_assigned_tasks",
        "change_bread_prompt",
        "change_bread_detail",
        "bread_changed_ready",
        "piece_touch_limit_reached",
        "piece_touch_limit_detail",
        "schedule_missing_supervisor",
        "schedule_missing_supervisor_detail",
        "all_tasks_complete",
        "shift_complete",
        "shortcuts_help",
    )
    banned_tokens = ("pindai", "scan", "imbas", "扫描")
    for key in ordinary_keys:
        txt = t(key, lang, target=30, batch_id="B1", product="White sandwich bread", index=1, limit=3, piece="P0001")
        low = txt.lower()
        for tok in banned_tokens:
            assert tok not in low, f"{lang}.{key} still mentions scanning ({tok!r}): {txt!r}"

    # Exact batch_complete string parity + zero S-key scan_prompt reachable in Worker Mode
    assert t("batch_complete", "id") == "Tugas selesai! Tekan Tugas berikutnya."
    assert t("batch_complete", "en") == "Task complete! Press Next task."
    assert "s" not in WORKER_KEY_ACTIONS
    assert "scan_prompt" not in WORKER_KEY_ACTIONS.values()
    assert "scan_manual_prompt" not in all_keys()


def test_optional_bag_scan_still_works_when_explicitly_scanned(tmp_path: Path):
    sched_path = _write_schedule(tmp_path / "batch_tasks.json", target_1=5, target_2=4)
    ctrl, session, hierarchy, sink, t_now = _make_controller(
        tmp_path / "batch", tmp_path / "hier", tmp_path / "shift", sched_path
    )
    ctrl.handle_scan("toko_jkt-BKG09-L02-P07", now=t_now)
    ctrl.tick(t_now + 0.2)
    t_now += 0.25
    assert hierarchy.active_identity() is not None
    assert hierarchy.active_identity().physical_specimen_id == "toko_jkt-BKG09-L02-P07"
    t_now = _squeeze(ctrl, t_now, peak=2.3)
    assert sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG09-L02-P07"
    assert session.progress().accepted == 1
