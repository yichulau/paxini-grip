"""Regression tests for the dedicated hands-free Rerun Worker Mode (Section 10).

Unit tests drive ``WorkerModeController`` with synthetic ``HardwareFrameSample`` objects;
the live runner (``run_worker_mode``) has no synthetic data path (real hardware only).
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import urllib.error

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession
from paxini_grip.cli import build_parser
from paxini_grip.i18n import CATALOG
from paxini_grip.rerun_ui import (
    WorkerHudSnapshot,
    build_worker_mode_blueprint,
    format_worker_admin_markdown,
    format_worker_instruction_markdown,
    format_worker_status_markdown,
    log_worker_hud,
    worker_mode_layout_spec,
)
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_mode import (
    AudioFeedback,
    CapturedPinch,
    ScannerKeyBuffer,
    SyncStatusTracker,
    WorkerDatasetSink,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
    assess_pinch_quality,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERS = ("Thumb-Tip", "Index-Tip")
DT = 1.0 / 91.0
CODE = "PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET={target}"


def _frame(t, fz=None, *, z=0, fingers=FINGERS):
    fz = fz or {}
    forces = {n: (0.0, 0.0, float(fz.get(n, 0.0))) for n in fingers}
    dist = {n: [(0, 0, (z if fz.get(n, 0.0) > 0 else 0))] * 85 for n in fingers}
    return HardwareFrameSample(timestamp_s=t, forces_n=forces, distributed_lsb=dist)


class Rig:
    """Feeds synthetic 91 Hz frames into a controller and records the instruction trail."""

    def __init__(self, tmp_path: Path, *, lang="en", target=3, scan=True, connect=True, **kw):
        self.session = BatchCollectionSession(tmp_path / "batch", worker_id="glove_01")
        self.audio = AudioFeedback(enabled=True, player=lambda cue, path: None)
        self.saved = []
        self.undone = []
        kw.setdefault("episode_sink", lambda pinch, meta: self.saved.append((pinch, meta)) or f"/data/ep_{len(self.saved):04d}.npz")
        self.c = WorkerModeController(self.session, lang=lang, audio=self.audio,
                                      on_undo=self.undone.append, **kw)
        self.t = 0.0
        self.trail = []
        if connect:
            self.c.on_glove_connected(FINGERS, ports=["/dev/cu.usbmodemTEST"], now=0.0)
            self.idle(3.0)
        if scan:
            self.c.handle_scan(CODE.format(target=target), now=self.t)
            self.idle(2.0)

    def step(self, fz=None, z=0, fingers=FINGERS):
        self.t += DT
        r = self.c.process_frame(_frame(self.t, fz, z=z, fingers=fingers), self.t)
        if not self.trail or self.trail[-1] != self.c.instruction_key:
            self.trail.append(self.c.instruction_key)
        return r

    def idle(self, seconds):
        for _ in range(int(seconds / DT)):
            self.step()

    def pinch(self, peak=2.0, hold_s=0.6, z=8, fingers=FINGERS, settle_s=2.0):
        for _ in range(int(hold_s / DT)):
            self.step({n: peak for n in fingers}, z=z)
        self.idle(settle_s)


# ---------------------------------------------------------------------------
# Hands-free progression
# ---------------------------------------------------------------------------


def test_hands_free_calibrate_scan_pinch_release_flow(tmp_path: Path):
    rig = Rig(tmp_path, scan=False)
    c = rig.c
    assert c.glove_status == "connected"
    assert "hold_hand_open" in rig.trail and "calibration_complete" in rig.trail
    assert c.calibration_status == "ready"
    assert c.phase == WorkerPhase.NEEDS_BATCH and c.instruction_key == "batch_scan_prompt"

    c.handle_scan(CODE.format(target=3), now=rig.t)
    rig.idle(2.0)
    assert c.phase == WorkerPhase.READY and c.instruction_key == "pinch_bread"
    assert c.feedback_key == "next_specimen" and c.feedback_kwargs == {"index": 1, "target": 3}

    rig.trail.clear()
    rig.pinch()
    assert rig.trail[:4] == ["pinch_bread", "release_bread", "sample_recorded", "pinch_bread"]
    prog = rig.session.progress()
    assert prog.accepted == 1 and prog.next_specimen_id == "B20261225-01-S0002"

    rig.pinch()
    rig.pinch()
    prog = rig.session.progress()
    assert prog.complete and prog.accepted == 3
    assert c.phase == WorkerPhase.BATCH_COMPLETE and c.instruction_key == "batch_complete"
    assert [m["specimen_id"] for _, m in rig.saved] == [
        "B20261225-01-S0001", "B20261225-01-S0002", "B20261225-01-S0003"]
    for pinch, meta in rig.saved:
        assert meta["product_identity"] == "white_sandwich_bread"
        assert meta["ground_truth_label"] == "verified_fresh"
        assert pinch.raw_forces and pinch.cal_forces and len(pinch.timestamps_s) > 20
    for cue in ("connected", "calibrated", "scan", "sample_accepted", "batch_complete"):
        assert cue in rig.audio.history
    eps = rig.session.episodes()
    assert all(e.data_ref and e.data_ref.endswith(".npz") for e in eps)

    # Extra pinches after completion are never recorded.
    rig.pinch()
    assert rig.session.progress().accepted == 3 and len(rig.session.episodes()) == 3


def test_pinch_without_batch_is_not_recorded(tmp_path: Path):
    rig = Rig(tmp_path, scan=False)
    rig.pinch(settle_s=0.3)
    assert rig.c.feedback_key == "schedule_missing_supervisor"
    assert rig.session.episodes() == [] and rig.saved == []
    assert "error" in rig.audio.history


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"peak": 0.45}, "quality_too_light"),
        ({"hold_s": 0.12}, "quality_too_short"),
        ({"fingers": ("Thumb-Tip",)}, "quality_one_finger"),
        ({"peak": 24.8}, "quality_too_hard"),
        ({"peak": 30.0}, "quality_sensor_fault"),  # saturated FPC reading
    ],
)
def test_quality_rejections_guide_worker_and_do_not_advance(tmp_path: Path, kwargs, reason):
    rig = Rig(tmp_path)
    rig.pinch(settle_s=0.4, **kwargs)
    assert rig.c.guidance_key == reason
    assert rig.c.feedback_key == "try_again"
    assert "sample_rejected" in rig.audio.history
    prog = rig.session.progress()
    assert prog.accepted == 0 and prog.rejected == 1 and prog.next_specimen_id == "B20261225-01-S0001"
    # Hotfix Req 2 & 4: raw attempt is still persisted with QC flags/grade and training_eligible=False
    assert prog.saved == 1 and prog.training_eligible == 0
    assert len(rig.saved) == 1
    _pinch, meta = rig.saved[0]
    assert meta["recording_saved"] is True
    assert meta["training_eligible"] is False
    assert meta["quality_grade"] in ("DEGRADED_MODERATE", "BLOCKED")
    assert len(meta["qc_flags"]) >= 1


def test_calibration_refused_under_pressure_then_completes_hands_free(tmp_path: Path):
    rig = Rig(tmp_path, connect=False, scan=False)
    rig.c.on_glove_connected(FINGERS, now=0.0)
    for _ in range(40):
        rig.step({n: 1.5 for n in FINGERS}, z=6)
    assert rig.c.instruction_key == "release_bread"
    assert rig.c.guidance_key == "pressure_detected_release"
    assert rig.c.calibration.active_calibration is None
    rig.idle(3.0)
    assert rig.c.calibration_status == "ready"
    assert rig.c.calibration.active_calibration is not None


def test_manual_recalibration_refused_under_load_preserves_calibration(tmp_path: Path):
    rig = Rig(tmp_path)
    cal_id = rig.c.calibration.active_calibration.calibration_id
    # Bread resting on the glove (low, steady pressure below a full pinch).
    for _ in range(5):
        rig.step({n: 0.6 for n in FINGERS}, z=0)
    assert rig.c.request_recalibration(now=rig.t) is False
    assert "alert_recalibration_refused_under_load" in rig.c.alerts
    assert rig.c.calibration.active_calibration.calibration_id == cal_id
    rig.idle(2.5)
    assert rig.c.request_recalibration(now=rig.t) is True
    rig.idle(2.5)
    assert rig.c.calibration.active_calibration.calibration_id != cal_id
    assert "alert_recalibration_refused_under_load" not in rig.c.alerts


def test_undo_action_rolls_back_specimen_and_dataset_hook(tmp_path: Path):
    rig = Rig(tmp_path, target=2)
    rig.pinch()
    rig.pinch()
    assert rig.session.progress().complete
    rig.c.handle_action("undo", now=rig.t)
    assert rig.c.feedback_key == "undo_done"
    assert rig.c.feedback_kwargs == {"specimen_id": "B20261225-01-S0002"}
    assert rig.undone and rig.undone[-1].specimen_id == "B20261225-01-S0002"
    rig.idle(2.0)
    assert rig.c.phase == WorkerPhase.READY
    rig.pinch()
    assert rig.session.progress().complete
    assert [s.specimen_id for s in rig.session.specimens()] == ["B20261225-01-S0001", "B20261225-01-S0002"]


def test_confirm_pause_language_and_next_task_actions(tmp_path: Path):
    sched = tmp_path / "tasks.json"
    sched.write_text(json.dumps({"tasks": [
        {"task_id": "T1", "product": "baguette", "batch_id": "BG-1", "verified_condition": "verified_firm", "target": 2},
        {"task_id": "T2", "product": "brioche_bun", "batch_id": "BR-1", "verified_condition": "verified_soft", "target": 2},
    ]}), encoding="utf-8")
    from paxini_grip.batch_collection import load_task_schedule

    rig = Rig(tmp_path, scan=False, schedule=load_task_schedule(sched))
    assert rig.c.instruction_key == "batch_select_prompt"
    rig.c.handle_action("next_task", now=rig.t)
    assert rig.session.active_task.batch_id == "BG-1"
    rig.idle(2.0)
    rig.pinch()
    rig.c.handle_action("confirm", now=rig.t)
    assert rig.session.specimens()[0].confirmed is True

    rig.c.handle_action("pause", now=rig.t)
    assert rig.c.phase == WorkerPhase.PAUSED
    rig.pinch()
    assert rig.session.progress().accepted == 1
    rig.c.handle_action("pause", now=rig.t)
    rig.idle(0.2)
    assert rig.c.phase in (WorkerPhase.READY, WorkerPhase.FEEDBACK)

    assert rig.c.switch_language() == "zh"
    assert rig.c.calibration.prompt("pinch_bread") == CATALOG["zh"]["pinch_bread"]
    rig.c.handle_action("language", now=rig.t)
    assert rig.c.lang == "ms" and rig.c.hud_snapshot().lang == "ms"

    # Pressing next_task while BG-1 is incomplete resumes BG-1; once BG-1 completes, next_task advances to BR-1.
    rig.c.handle_action("next_task", now=rig.t)
    assert rig.session.active_task.batch_id == "BG-1"
    rig.idle(2.0)
    rig.pinch()
    assert rig.session.progress().complete is True
    rig.c.handle_action("next_task", now=rig.t)
    assert rig.session.active_task.batch_id == "BR-1"


def test_disconnect_reconnect_requires_fresh_calibration(tmp_path: Path):
    rig = Rig(tmp_path)
    for _ in range(10):
        rig.step({n: 2.0 for n in FINGERS}, z=8)
    rig.c.on_glove_disconnected(reconnecting=True, now=rig.t)
    assert rig.c.glove_status == "reconnecting" and rig.c.instruction_key == "reconnecting_glove"
    assert rig.c.phase == WorkerPhase.DISCONNECTED
    assert rig.session.episodes() == []  # half pinch dropped, never recorded
    assert rig.c.process_frame(_frame(rig.t)) is None
    rig.c.on_glove_connected(FINGERS, now=rig.t)
    assert rig.c.phase == WorkerPhase.CALIBRATING
    rig.idle(3.0)
    assert rig.c.calibration_status == "ready" and rig.c.phase == WorkerPhase.READY


def test_invalid_and_conflicting_scans_give_clear_feedback(tmp_path: Path):
    rig = Rig(tmp_path)
    rig.c.handle_scan("garbage-without-schedule", now=rig.t)
    assert rig.c.feedback_key == "batch_invalid_code"
    rig.c.handle_scan("PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_stale", now=rig.t)
    assert rig.c.feedback_key == "batch_conflict"
    assert rig.session.active_task.verified_condition.value == "verified_fresh"


def test_model_prediction_logged_separately_never_as_ground_truth(tmp_path: Path):
    rig = Rig(tmp_path, predictor=lambda pinch: {"label": "verified_stale", "p": 0.9})
    rig.pinch()
    ep = rig.session.episodes()[0]
    # Raw model output preserved verbatim; Section 6 pilot policy stamp added alongside it.
    assert ep.model_prediction_before_update == {
        "label": "verified_stale",
        "p": 0.9,
        "pilot_collection_mode": True,
        "autonomous_decision_allowed": False,
        "decision_mode": "experimental_feedback_only",
    }
    assert ep.ground_truth_label == "verified_fresh"
    assert rig.saved[0][1]["model_prediction_before_update"]["label"] == "verified_stale"
    assert rig.saved[0][1]["ground_truth_label"] == "verified_fresh"


def test_episode_save_failure_rejects_instead_of_recording_unbacked_specimen(tmp_path: Path):
    def broken_sink(pinch, meta):
        raise OSError("disk full")

    rig = Rig(tmp_path, episode_sink=broken_sink)
    rig.pinch(settle_s=0.4)
    prog = rig.session.progress()
    assert prog.accepted == 0 and prog.rejected == 1
    assert rig.c.guidance_key == "quality_sensor_fault"


def test_restart_resumes_batch_progress(tmp_path: Path):
    rig = Rig(tmp_path, target=5)
    rig.pinch()
    rig.pinch()
    rig2 = Rig(tmp_path, scan=False)
    assert rig2.c.phase == WorkerPhase.READY
    snap = rig2.c.hud_snapshot()
    assert (snap.batch_id, snap.task_done, snap.task_target, snap.next_specimen_id) == (
        "B20261225-01", 2, 5, "B20261225-01-S0003")


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------


def test_crackle_drops_counted_on_loading_phase_only():
    p = CapturedPinch(finger_names=("A", "B"), calibration_id="cal")
    load = [0.5, 1.0, 1.6, 1.2, 2.0, 2.6, 2.1, 3.0, 4.0]  # 2 loading drops
    unload = [3.0, 3.5, 2.0, 2.5, 1.0, 1.5, 0.4]  # drops after peak must be ignored
    for i, v in enumerate(load + unload):
        p.timestamps_s.append(i * DT * 10)
        p.cal_forces.append({"A": (0.0, 0.0, v / 2), "B": (0.0, 0.0, v / 2)})
        p.contact_fingers.update({"A", "B"})
    ok, reason, summary = assess_pinch_quality(p, WorkerQualityConfig())
    assert ok and reason == ""
    assert summary["loading_phase_crackle_drops"] == 2
    assert summary["lr_imbalance_pct"] == 0.0
    assert summary["peak_fz_n"] == pytest.approx(2.0)


def test_sensor_fault_during_pinch_is_rejected():
    p = CapturedPinch(finger_names=("A", "B"), calibration_id=None)
    for i in range(30):
        p.timestamps_s.append(i * DT)
        p.cal_forces.append({"A": (0.0, 0.0, 2.0), "B": (0.0, 0.0, 2.0)})
    p.contact_fingers.update({"A", "B"})
    p.sensor_faults.add("B")
    assert assess_pinch_quality(p, WorkerQualityConfig())[1] == "quality_sensor_fault"


# ---------------------------------------------------------------------------
# HUD rendering: primary worker view vs admin diagnostic view
# ---------------------------------------------------------------------------


class FakeRR:
    def __init__(self):
        self.logged = {}

    def TextDocument(self, text, media_type=None):
        return ("text", text)

    def Image(self, arr):
        return ("image", np.asarray(arr).shape)

    def log(self, path, obj, static=False):
        self.logged[path] = obj


def _diag_snapshot(**kw):
    base = dict(
        lang="en", instruction_key="pinch_bread", glove_status="connected", calibration_status="drift_warning",
        product_name="White sandwich bread", batch_id="B20261225-01", verified_condition="verified_fresh",
        task_done=12, task_target=50, next_specimen_id="B20261225-01-S0013", accepted=12, rejected=2,
        today_accepted=40, today_rejected=5, sync_status="queued_offline", sync_pending=3,
        alerts=("alert_baseline_drift",),
        diagnostics={"ports": ["/dev/cu.usbmodem101"], "frame_rate_hz": 91.2, "model_sha256": "abc123def",
                     "per_finger": {"Thumb-Tip": {"raw_fz_n": 0.41, "baseline_fz_n": 0.1, "drift_max_n": 0.31,
                                                  "drift": True, "taxel_var": 1.7}},
                     "sync_log": ["2026-12-25T10:00:00 sync queued_offline: URLError"]},
    )
    base.update(kw)
    return WorkerHudSnapshot(**base)


def test_primary_status_hides_technical_details_admin_view_shows_them():
    s = _diag_snapshot()
    primary = format_worker_status_markdown(s) + format_worker_instruction_markdown(s)
    for must in ("White sandwich bread", "B20261225-01", "12 / 50 specimens", "Independently verified fresh",
                 "Queued offline (3)", "Drift warning", "40 accepted · 5 rejected today", "🟢", "🟡"):
        assert must in primary, must
    for forbidden in ("/dev/cu", "usbmodem", "abc123def", "91.2", "Hz", "taxel", "URLError", "sha"):
        assert forbidden not in primary, forbidden
    admin = format_worker_admin_markdown(s)
    for must in ("/dev/cu.usbmodem101", "91.2", "abc123def", "Thumb-Tip", "URLError", "Administrator"):
        assert must in admin, must


def test_status_markdown_is_localised():
    zh = format_worker_status_markdown(_diag_snapshot(lang="zh"))
    ms = format_worker_status_markdown(_diag_snapshot(lang="ms"))
    assert CATALOG["zh"]["hud_glove_status"] in zh and CATALOG["zh"]["condition_verified_fresh"] in zh
    assert CATALOG["ms"]["hud_batch"] in ms and "12 / 50 spesimen" in ms
    no_batch = format_worker_status_markdown(WorkerHudSnapshot(lang="en"))
    assert "No batch selected." in no_batch and "🔴" in no_batch


def test_layout_spec_and_blueprint_primary_vs_admin():
    specs = [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip")]
    prim = worker_mode_layout_spec(specs)
    assert prim["diagnostics"] is None
    assert prim["primary"]["domes"] == ["sensor/thumb_tip/surface", "sensor/index_tip/surface"]
    assert prim["primary"]["status"] == "worker/status"
    admin = worker_mode_layout_spec(specs, admin_diagnostics=True, control_keys=("undo",))
    assert admin["diagnostics"]["text"] == "admin/diagnostics"
    assert admin["primary"]["controls"] == ["worker/controls/undo"]
    assert type(build_worker_mode_blueprint(specs).root_container).__name__ == "Vertical"
    bp = build_worker_mode_blueprint(specs, lang="zh", admin_diagnostics=True, show_diagnostics=True)
    assert type(bp.root_container).__name__ == "Tabs"
    build_worker_mode_blueprint([], banner=False)


def test_log_worker_hud_primary_vs_admin_entities():
    rr = FakeRR()
    log_worker_hud(rr, _diag_snapshot(), banner=True, admin_diagnostics=False)
    assert set(rr.logged) == {"worker/instruction", "worker/status", "worker/banner"}
    assert rr.logged["worker/banner"][1][2] == 3
    rr2 = FakeRR()
    log_worker_hud(rr2, _diag_snapshot(lang="zh"), banner=False, admin_diagnostics=True)
    assert "admin/diagnostics" in rr2.logged and "worker/banner" not in rr2.logged


def test_controller_snapshot_omits_diagnostics_unless_admin(tmp_path: Path):
    rig = Rig(tmp_path)
    assert rig.c.hud_snapshot().diagnostics == {}
    rig_admin = Rig(tmp_path / "admin", admin_diagnostics=True)
    diag = rig_admin.c.hud_snapshot().diagnostics
    assert "per_finger" in diag and "recent_events" in diag and diag["calibration_id"]


# ---------------------------------------------------------------------------
# Audio, scanner keys, sync status
# ---------------------------------------------------------------------------


def test_audio_feedback_silent_fallback_and_mockable_player(monkeypatch):
    silent = AudioFeedback(platform="linux", env={})
    assert silent.backend == "silent" and silent.play("sample_accepted") is False
    assert silent.history == ["sample_accepted"]
    muted = AudioFeedback(platform="darwin", which=lambda _: "/usr/bin/afplay", env={"PAXINI_AUDIO": "0"})
    assert muted.backend == "silent"
    played = []
    custom = AudioFeedback(player=lambda cue, path: played.append((cue, path.name)), env={})
    assert custom.play("batch_complete") is True and played == [("batch_complete", "Purr.aiff")]
    with pytest.raises(ValueError):
        custom.play("fanfare")
    no_afplay = AudioFeedback(platform="darwin", which=lambda _: None, env={})
    assert no_afplay.backend == "silent"

    calls = []
    monkeypatch.setattr("paxini_grip.worker_mode.subprocess.Popen", lambda args, **kw: calls.append(args))
    mac = AudioFeedback(platform="darwin", which=lambda _: "/usr/bin/afplay", env={},
                        sounds_dir=Path(__file__).parent)
    # Missing sound file -> graceful no-op.
    assert mac.backend == "afplay" and mac.play("error") is False and calls == []
    if Path("/System/Library/Sounds/Pop.aiff").exists():
        real = AudioFeedback(platform="darwin", which=lambda _: "/usr/bin/afplay", env={})
        assert real.play("sample_accepted") is True
        assert calls[-1] == ["/usr/bin/afplay", "/System/Library/Sounds/Pop.aiff"]
    distinct = {AudioFeedback(env={}).sound_path(c).name for c in
                ("connected", "calibrated", "sample_accepted", "sample_rejected", "batch_complete", "error")}
    assert len(distinct) == 6


def test_scanner_key_buffer_distinguishes_scans_from_shortcuts():
    kb = ScannerKeyBuffer(single_key_timeout_s=0.25)
    ev = []
    t = 0.0
    for ch in "PROD=white_sandwich_bread|BATCH=B1|COND=fresh":
        t += 0.005
        ev += kb.feed(ch, t)
    ev += kb.feed("\r", t + 0.005)
    assert ev == [("scan", "PROD=white_sandwich_bread|BATCH=B1|COND=fresh")]
    assert kb.feed("U", 1.0) == [] and kb.poll(1.1) == []
    assert kb.poll(1.3) == [("key", "undo")]
    assert kb.feed("l", 2.0) == [] and kb.feed("\n", 2.01) == [("key", "language")]
    assert kb.feed("z", 3.0) == [] and kb.poll(3.5) == []
    # A key followed (after a pause) by a new burst flushes the key first.
    assert kb.feed("p", 4.0) == []
    assert kb.feed("T", 4.5) == [("key", "pause")]


def test_sync_status_tracker_states():
    off = SyncStatusTracker(enabled=False)
    off.mark_new_data()
    assert off.status == "disabled" and off.begin() is False
    s = SyncStatusTracker(enabled=True)
    assert s.status == "synced"
    s.mark_new_data(2)
    assert (s.status, s.pending) == ("queued_offline", 2)
    assert s.begin() is True and s.status == "syncing"
    s.fail(urllib.error.URLError("no route"))
    assert s.status == "queued_offline" and "URLError" in s.last_error
    s.begin()
    s.fail(ValueError("401 unauthorized"))
    assert s.status == "error"
    s.begin()
    s.record_upload(1, note="shift A")
    assert (s.status, s.pending) == ("syncing", 1)
    s.succeed(1)
    assert (s.status, s.pending) == ("synced", 0) and s.last_ok_utc
    s.mark_new_data(1)
    s.mark_removed(1)
    assert s.status == "synced"


# ---------------------------------------------------------------------------
# Dataset sink (real recorder files) & undo marking
# ---------------------------------------------------------------------------


def test_dataset_sink_writes_verified_episode_and_marks_undo(tmp_path: Path):
    rig = Rig(tmp_path, episode_sink=None, target=2)
    sink = WorkerDatasetSink(tmp_path / "shift")
    rig.c.episode_sink = sink
    rig.c.on_undo = sink.mark_undone
    rig.pinch()
    ep = rig.session.episodes()[0]
    npz = Path(ep.data_ref)
    assert npz.is_file()
    with np.load(npz) as z:
        assert z["tactile_taxels"].shape[1:] == (2, 85, 3)
        assert z["resultant_wrench"].shape[1:] == (2, 3)
    meta = json.loads(npz.with_name(npz.stem + "_meta.json").read_text(encoding="utf-8"))
    assert meta["batch_id"] == "B20261225-01" and meta["specimen_id"] == "B20261225-01-S0001"
    assert meta["ground_truth_label"] == "verified_fresh" and meta["product_identity"] == "white_sandwich_bread"
    manifest = json.loads((npz.parent.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["episodes"][0]["specimen_id"] == "B20261225-01-S0001"

    rig.c.undo(now=rig.t)
    manifest = json.loads((npz.parent.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["episodes"][0]["ground_truth_status"] == "undone"
    assert manifest["episodes"][0]["excluded_from_training"] is True
    assert npz.is_file()  # tensors kept: undo stays reversible & auditable


# ---------------------------------------------------------------------------
# CLI, policy guard & macOS launcher smoke test
# ---------------------------------------------------------------------------


def test_worker_cli_subcommand_parses():
    a = build_parser().parse_args([
        "worker", "--lang", "ms", "--batch-qr", CODE.format(target=50), "--admin-diagnostics",
        "--port", "/dev/cu.usbmodem1", "--port", "/dev/cu.usbmodem2", "--no-sync",
    ])
    assert a.lang == "ms" and a.admin_diagnostics and a.no_sync
    assert a.port == ["/dev/cu.usbmodem1", "/dev/cu.usbmodem2"]
    assert a.func.__name__ == "cmd_worker"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["worker", "--lang", "fr"])
    b = build_parser().parse_args(["provision-worker", "--device-id", "g", "--site-id", "s", "--language", "ms"])
    assert b.language == "ms"


def test_worker_mode_is_guarded_as_real_hardware_runner(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("verify_repo", REPO_ROOT / "scripts" / "verify_repo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pkg = tmp_path / "paxini_grip"
    pkg.mkdir()
    (pkg / "rerun_ui.py").write_text("import rerun as rr\n", encoding="utf-8")
    (pkg / "worker_mode.py").write_text("FLAGS = ['--mock']\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('dependencies = ["rerun-sdk"]\n', encoding="utf-8")
    errs = mod.check_rerun_only_policy(tmp_path)
    assert any("worker_mode.py" in e and "hardware-only" in e for e in errs)
    src = (REPO_ROOT / "paxini_grip" / "worker_mode.py").read_text(encoding="utf-8")
    assert "stream_auto_push(" not in src and "_open_boards" in src


@pytest.mark.skipif(sys.platform == "win32", reason="macOS bash launcher test requires POSIX /bin/bash")
def test_macos_launcher_starts_worker_mode_with_zero_args(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("build_macos_worker_app", REPO_ROOT / "scripts" / "build_macos_worker_app.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    res = builder.build_macos_app_bundle(out_dir=tmp_path / "dist", repo_root=REPO_ROOT,
                                         python_path=Path(sys.executable), bundle_model=False, check_signing=False)
    launcher = Path(res["launcher"])
    assert launcher.stat().st_mode & stat.S_IXUSR
    fake_py = tmp_path / "fakepy"
    out = tmp_path / "args.txt"
    fake_py.write_text('#!/bin/sh\necho "$@" > "$FAKE_OUT"\n', encoding="utf-8")
    fake_py.chmod(0o755)
    env = dict(os.environ, PAXINI_WORKER_HOME=str(tmp_path / "home"), PAXINI_PYTHON=str(fake_py), FAKE_OUT=str(out))
    # Plain double-click: no arguments (also exercises bash 3.2 empty-array handling under `set -u`).
    proc = subprocess.run(["/bin/bash", str(launcher)], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    args = out.read_text(encoding="utf-8").split()
    assert args[:3] == ["-m", "paxini_grip.cli", "worker"]
    assert "--worker-home" in args and str(tmp_path / "home") in args and "--fallback-model" in args
    proc2 = subprocess.run(["/bin/bash", str(launcher), "--lang", "zh", "--admin-diagnostics"], env=env,
                           capture_output=True, text=True, timeout=30)
    assert proc2.returncode == 0, proc2.stderr
    args2 = out.read_text(encoding="utf-8").split()
    assert args2[-3:] == ["--lang", "zh", "--admin-diagnostics"]
    # LaunchServices -psn_* arguments must be stripped before forwarding to paxini-grip worker.
    proc3 = subprocess.run(["/bin/bash", str(launcher), "-psn_0_123456"], env=env,
                           capture_output=True, text=True, timeout=30)
    assert proc3.returncode == 0, proc3.stderr
    args3 = out.read_text(encoding="utf-8").split()
    assert args3[:3] == ["-m", "paxini_grip.cli", "worker"]
    assert all(not a.startswith("-psn_") for a in args3)
    assert (tmp_path / "home" / "logs" / "launcher.log").exists()


def test_live_runner_starts_and_waits_for_glove_without_hardware(tmp_path: Path, monkeypatch):
    """Smoke test of the real runner loop with NO glove attached (no synthetic frames are injected)."""
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh
    from paxini_grip.worker_mode import run_worker_mode

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", headless)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: [])
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    renders = []
    orig = ui.WorkerRerunHud.render
    monkeypatch.setattr(ui.WorkerRerunHud, "render", lambda self, s: (renders.append(s), orig(self, s)))
    rc = run_worker_mode(worker_home=tmp_path / "home", no_sync=True, audio=False, controls=False,
                         duration=1.2, lang="zh", admin_diagnostics=True, batch_qr=CODE.format(target=50))
    assert rc == 0
    assert renders and all(s.glove_status == "disconnected" for s in renders)
    assert renders[-1].instruction_key == "connect_glove" and renders[-1].lang == "zh"
    assert renders[-1].batch_id == "B20261225-01" and renders[-1].feedback_key == "batch_selected"
    assert renders[-1].diagnostics.get("worker_home") == str((tmp_path / "home").resolve())
    assert (tmp_path / "home" / "state" / "batch_collection" / "batch_events.jsonl").is_file()


def test_pending_sync_queue_survives_restart(tmp_path: Path):
    from paxini_grip.worker_mode import PendingSyncQueue

    q = PendingSyncQueue(tmp_path / "sync_queue.json")
    q.add("20261224_glove_01", tmp_path / "d1", 3)
    q.add("20261225_glove_01", tmp_path / "d2", 2)
    q.remove("20261225_glove_01", 1)  # undo
    q2 = PendingSyncQueue(tmp_path / "sync_queue.json")
    assert q2.total() == 4
    assert {k: n for k, _, n in q2.items()} == {"20261224_glove_01": 3, "20261225_glove_01": 1}
    q2.clear("20261224_glove_01", 3)
    assert PendingSyncQueue(tmp_path / "sync_queue.json").total() == 1


# ---------------------------------------------------------------------------
# Regression tests for review findings (metrics, masked faults, HF round-trip,
# HUD quit on viewer close, recalibration guidance, HUD init order)
# ---------------------------------------------------------------------------


def test_worker_mode_records_nonzero_contact_metrics_from_calibrated_readings_preserving_raw(tmp_path: Path):
    from paxini_grip.blind_classifier import extract_episode_tensors
    from paxini_grip.rerun_ui import resolve_surface_coords
    from paxini_grip.worker_mode import make_contact_metrics_fn

    coords_by_name = {n: resolve_surface_coords(85, None)[0] for n in FINGERS}
    n_pts_by_name = {n: 85 for n in FINGERS}
    sink = WorkerDatasetSink(tmp_path / "shift")
    session = BatchCollectionSession(tmp_path / "batch", worker_id="glove_01")
    ctrl = WorkerModeController(
        session,
        audio=AudioFeedback(enabled=False),
        episode_sink=sink,
        metrics_fn=make_contact_metrics_fn(coords_by_name, n_pts_by_name),
    )
    ctrl.on_glove_connected(FINGERS, ports=["/dev/cu.usbmodemTEST"], now=0.0)

    # Calibrate with a small resting offset (fz=0.12 N, taxel z=2 LSB across all 85 taxels).
    t = 0.0
    rest_pts = [(0, 0, 2)] * 85
    for _ in range(int(2.5 / DT)):
        t += DT
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.05, 0.0, 0.12) for n in FINGERS},
                distributed_lsb={n: list(rest_pts) for n in FINGERS},
            ),
            t,
        )
    assert ctrl.calibration_status == "ready"
    ctrl.handle_scan(CODE.format(target=2), now=t)
    for _ in range(int(2.0 / DT)):
        t += DT
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.05, 0.0, 0.12) for n in FINGERS},
                distributed_lsb={n: list(rest_pts) for n in FINGERS},
            ),
            t,
        )

    # Pinch with 20 active taxels at 12 LSB (65 resting taxels remain at 2 LSB).
    pinch_pts = [(0, 0, 12)] * 20 + [(0, 0, 2)] * 65
    for _ in range(int(0.6 / DT)):
        t += DT
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.45, 0.0, 2.12) for n in FINGERS},
                distributed_lsb={n: list(pinch_pts) for n in FINGERS},
            ),
            t,
        )
    for _ in range(int(0.5 / DT)):
        t += DT
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.05, 0.0, 0.12) for n in FINGERS},
                distributed_lsb={n: list(rest_pts) for n in FINGERS},
            ),
            t,
        )

    eps = session.episodes()
    assert len(eps) == 1 and eps[0].accepted is True
    npz = Path(eps[0].data_ref)
    with np.load(npz) as z:
        metrics = z["contact_metrics"]
        wrench = z["resultant_wrench"]
        taxels = z["tactile_taxels"]
        ts = z["timestamps_s"]

    # Contact metrics must be non-zero for contact frames and reflect calibrated (20 active taxels, not 85).
    assert float(metrics[:, :, 0].max()) > 0.0
    assert float(metrics[:, :, 1].max()) > 0.0
    assert float(metrics[:, :, 2].max()) > 0.0
    # 20/85 of FINGERTIP_AREA_M2 (2.25e-4 m^2 = 225 mm^2) ~= 52.9 mm^2 (definitely < 100 mm^2, unlike 225 mm^2 raw).
    assert 40.0 < float(metrics[:, :, 0].max()) < 70.0
    # Raw measurements in .npz MUST remain preserved verbatim (un-tared), including both
    # the prepended pre-contact baseline frames and the contact-onset frames.
    meta_p = npz.with_name(f"{npz.stem}_meta.json")
    saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    pre_n = int(saved_meta.get("pre_contact_frames", 0))
    assert pre_n > 0
    assert float(wrench[0, 0, 2]) == pytest.approx(0.12, abs=1e-4)
    assert float(wrench[pre_n, 0, 2]) == pytest.approx(2.12, abs=1e-4)
    assert int(taxels[pre_n, 0, 0, 2]) == 12
    assert int(taxels[pre_n, 0, 84, 2]) == 2

    # Downstream feature extractor reads non-zero area and pressure from saved contact_metrics.
    extracted = extract_episode_tensors(ts, taxels, wrench, metrics, finger_names=FINGERS)
    assert extracted.x_phys[1] > 0.0   # peak_compliance_mm2_per_n
    assert extracted.x_phys[19] > 0.0  # peak_kpa_per_n
    assert float(extracted.x_seq[3].max()) > 0.0  # area_norm channel
    assert float(extracted.x_seq[4].max()) > 0.0  # kpa_norm channel


def test_masked_saturated_fpc_fault_refuses_calibration_and_rejects_multifinger_pinch(tmp_path: Path):
    from paxini_grip.worker_hardware import evaluate_frame_sensor_health
    from paxini_grip.worker_mode import _frame_from_workers

    class _FakeWorker:
        def __init__(self, faults):
            self._faults = tuple(faults)

        def snapshot_faults(self):
            return self._faults

    # 1. _frame_from_workers maps worker module faults to display names via finger_binding.
    w1 = _FakeWorker(faults=("Ring-Tip",))
    w2 = _FakeWorker(faults=())
    snaps = [
        (w1, (1, {"Ring-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 0.02)},
              {"Ring-Tip": [(0, 0, 0)] * 85, "Little-Tip": [(0, 0, 0)] * 85})),
        (w2, (1, {"Ring-Tip": (0.0, 0.0, 0.02), "Little-Tip": (0.0, 0.0, 0.02)},
              {"Ring-Tip": [(0, 0, 0)] * 85, "Little-Tip": [(0, 0, 0)] * 85})),
    ]
    binding = {
        "B1-Ring-Tip": (w1, "Ring-Tip"),
        "B1-Little-Tip": (w1, "Little-Tip"),
        "B2-Ring-Tip": (w2, "Ring-Tip"),
        "B2-Little-Tip": (w2, "Little-Tip"),
    }
    mapped = _frame_from_workers(snaps, binding, 1.0, faults_by_worker={id(w1): w1.snapshot_faults(), id(w2): w2.snapshot_faults()})
    assert mapped.faulted_fingers == ("B1-Ring-Tip",)
    health = evaluate_frame_sensor_health(mapped, expected_fingers=tuple(binding.keys()))
    assert health["B1-Ring-Tip"].ok is False and health["B1-Ring-Tip"].issue == "saturated"
    assert health["B2-Ring-Tip"].ok is True

    # 2. During open-hand calibration, a saturated-and-masked fingertip (clamped to 0 N) MUST NOT pass calibration.
    four_fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip")
    rig = Rig(tmp_path / "cal", connect=False, scan=False)
    rig.c.on_glove_connected(four_fingers, now=0.0)
    t = 0.0
    for _ in range(int(2.5 / DT)):
        t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in four_fingers},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in four_fingers},
                faulted_fingers=("Little-Tip",),
            ),
            t,
        )
    assert rig.c.calibration.active_calibration is None
    assert rig.c.phase == WorkerPhase.CALIBRATING
    assert rig.c.guidance_key == "sensor_fault_check"

    # 3. On a 4-finger glove (min_fingers_in_contact=2), a pinch with 3 clean fingers and 1 masked faulted finger
    #    MUST be rejected with quality_sensor_fault rather than accepted as ground truth.
    for _ in range(int(2.5 / DT)):
        t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in four_fingers},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in four_fingers},
            ),
            t,
        )
    assert rig.c.calibration_status == "ready"
    rig.c.handle_scan(CODE.format(target=3), now=t)
    for _ in range(int(2.0 / DT)):
        t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in four_fingers},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in four_fingers},
            ),
            t,
        )
    for _ in range(int(0.6 / DT)):
        t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={
                    "Thumb-Tip": (0.0, 0.0, 2.0),
                    "Index-Tip": (0.0, 0.0, 2.0),
                    "Middle-Tip": (0.0, 0.0, 2.0),
                    "Little-Tip": (0.0, 0.0, 0.0),
                },
                distributed_lsb={
                    "Thumb-Tip": [(0, 0, 8)] * 85,
                    "Index-Tip": [(0, 0, 8)] * 85,
                    "Middle-Tip": [(0, 0, 8)] * 85,
                    "Little-Tip": [(0, 0, 0)] * 85,
                },
                faulted_fingers=("Little-Tip",),
            ),
            t,
        )
    for _ in range(int(0.5 / DT)):
        t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={n: (0.0, 0.0, 0.0) for n in four_fingers},
                distributed_lsb={n: [(0, 0, 0)] * 85 for n in four_fingers},
            ),
            t,
        )
    assert rig.c.guidance_key == "quality_sensor_fault"
    assert rig.session.progress().accepted == 0 and rig.session.progress().rejected == 1
    # Hotfix Req 1 & 2: hardware fault stays blocking (accepted=0, training_eligible=False),
    # while raw attempt is persisted with blocking_fault=True & quality_grade=BLOCKED (never dropped silently).
    assert rig.session.progress().training_eligible == 0
    assert len(rig.saved) == 1
    assert rig.saved[0][1]["blocking_fault"] is True
    assert rig.saved[0][1]["training_eligible"] is False
    assert rig.saved[0][1]["quality_grade"] == "BLOCKED"


def test_worker_shift_roundtrip_pack_unpack_merge_excludes_undone_and_preserves_flat_archives(tmp_path: Path):
    import zipfile
    from paxini_grip.blind_classifier import merge_and_export_colab_bundle
    from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
    from paxini_grip.hf_sync import pack_shift_archive, unpack_shift_archives
    from paxini_grip.rerun_ui import resolve_surface_coords
    from paxini_grip.worker_mode import make_contact_metrics_fn

    coords_by_name = {n: resolve_surface_coords(85, None)[0] for n in FINGERS}
    n_pts_by_name = {n: 85 for n in FINGERS}
    shift_dir = tmp_path / "worker_shift"
    sink = WorkerDatasetSink(shift_dir)
    rig = Rig(
        tmp_path / "session",
        episode_sink=sink,
        target=5,
        metrics_fn=make_contact_metrics_fn(coords_by_name, n_pts_by_name),
    )
    rig.c.on_undo = sink.mark_undone

    # Record 3 distinct accepted pinches, then undo the 3rd.
    rig.pinch(peak=1.8, hold_s=0.5, z=6)
    rig.pinch(peak=2.4, hold_s=0.5, z=10)
    rig.pinch(peak=3.1, hold_s=0.5, z=14)
    undone_ep = rig.c.undo(now=rig.t)
    assert undone_ep is not None and undone_ep.specimen_id == "B20261225-01-S0003"

    # Verify trust_tier & undo metadata on disk.
    eps = rig.session.episodes()
    accepted_meta = json.loads(Path(eps[0].data_ref).with_name("ep_0001_meta.json").read_text(encoding="utf-8"))
    assert accepted_meta["trust_tier"] == "GOLD"
    assert accepted_meta["verified_condition"] == "verified_fresh"
    assert accepted_meta["label_provenance"] == "independent_batch_verification"
    undone_meta = json.loads(Path(eps[2].data_ref).with_name("ep_0003_meta.json").read_text(encoding="utf-8"))
    assert undone_meta["trust_tier"] == "UNVERIFIED"
    assert undone_meta["ground_truth_status"] == "undone"
    assert undone_meta["excluded_from_training"] is True

    # Pack -> Unpack -> Merge round-trip for nested Worker Mode shift directory.
    zip_out = tmp_path / "inbox" / "worker_shift.zip"
    pack_meta = pack_shift_archive(shift_dir, zip_out, worker_id="glove_01", shift_id="worker_shift", mode="worker_batch")
    assert pack_meta["episode_count"] == 3

    unpacked = unpack_shift_archives([zip_out], tmp_path / "unpacked")
    assert len(unpacked) == 1
    assert (unpacked[0] / "manifest.json").is_file()

    merged_zip = tmp_path / "merged_worker.zip"
    from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation

    shift_compat = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_worker_shift_roundtrip",
        allowed_specimen_ids=frozenset(
            {"B20261225-01-S0001", "B20261225-01-S0002", "B20261225-01-S0003"}
        ),
    )
    merge_res = merge_and_export_colab_bundle(unpacked, merged_zip, worker_compatibility=shift_compat)
    assert merge_res["total_episodes"] == 2
    assert merge_res["skipped_unverified"] == 1
    with zipfile.ZipFile(merged_zip, "r") as zf:
        m = json.loads(zf.read("merged_manifest.json"))
        assert m["episode_count"] == 2
        sids = sorted(ep["sample_id"] for ep in m["episodes"])
        assert sids == ["B20261225-01-S0001", "B20261225-01-S0002"]

    # Defense-in-depth: even if trust_tier were still GOLD, excluded_from_training / undone MUST be skipped.
    guard_dir = tmp_path / "guard_ds"
    rec = VisuoTactileDatasetRecorder(guard_dir, finger_names=FINGERS, n_taxels=85)
    ts = np.linspace(0.0, 0.5, 20, dtype=np.float64)
    tax = np.zeros((20, 2, 85, 3), dtype=np.int16)
    tax[:, :, :10, 2] = 8
    wr = np.zeros((20, 2, 3), dtype=np.float32)
    wr[:, :, 2] = 2.0
    met = np.full((20, 2, 3), 10.0, dtype=np.float32)
    rec.save_episode(timestamps_s=ts, taxels_seq=tax, wrench_seq=wr, metrics_seq=met,
                     metadata={"object_label": "baguette", "sample_id": "G1", "trust_tier": "GOLD"})
    rec.save_episode(timestamps_s=ts, taxels_seq=tax + 1, wrench_seq=wr + 0.2, metrics_seq=met,
                     metadata={"object_label": "baguette", "sample_id": "G2", "trust_tier": "GOLD",
                               "excluded_from_training": True})
    rec.save_episode(timestamps_s=ts, taxels_seq=tax + 2, wrench_seq=wr + 0.4, metrics_seq=met,
                     metadata={"object_label": "baguette", "sample_id": "G3", "trust_tier": "GOLD",
                               "ground_truth_status": "undone"})
    guard_zip = tmp_path / "guard_merged.zip"
    guard_compat = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_worker_shift_guard",
        allowed_specimen_ids=frozenset({"G1", "G2", "G3"}),
    )
    guard_res = merge_and_export_colab_bundle([guard_dir], guard_zip, worker_compatibility=guard_compat)
    assert guard_res["total_episodes"] == 1
    assert guard_res["skipped_unverified"] == 2

    # Regression check: existing flat shift archives (top-level manifest.json) still round-trip unchanged.
    flat_zip = tmp_path / "inbox" / "flat_shift.zip"
    flat_meta = pack_shift_archive(guard_dir, flat_zip, worker_id="w_flat", shift_id="flat_shift", mode="collect")
    assert flat_meta["episode_count"] == 3
    flat_unpacked = unpack_shift_archives([flat_zip], tmp_path / "unpacked_flat")
    assert len(flat_unpacked) == 1 and (flat_unpacked[0] / "manifest.json").is_file()


def test_worker_rerun_hud_enqueues_quit_when_viewer_closes_but_not_on_deliberate_close():
    from paxini_grip.rerun_ui import WorkerRerunHud

    class _InstantEvent:
        def __init__(self):
            self._set = False

        def set(self):
            self._set = True

        def is_set(self):
            return self._set

        def wait(self, _timeout=None):
            return self._set

    class _ClosedViewer:
        def __init__(self, on_call=None):
            self.calls = 0
            self._on_call = on_call

        def get_selection(self):
            self.calls += 1
            if self._on_call:
                self._on_call(self.calls)
            raise RuntimeError("viewer window closed")

    # Case 1: Viewer closes unexpectedly -> after 4 misses, "quit" is enqueued.
    hud = WorkerRerunHud(FakeRR(), controls=True)
    hud._closing = _InstantEvent()
    hud._viewer = _ClosedViewer()
    hud._listen()
    assert hud._viewer.calls == 4
    assert hud.poll_action() == "quit"

    # Case 2: Deliberate hud.close() -> _listen() exits cleanly without enqueueing "quit".
    hud2 = WorkerRerunHud(FakeRR(), controls=True)
    hud2._closing = _InstantEvent()
    hud2._viewer = _ClosedViewer(on_call=lambda n: hud2.close() if n == 2 else None)
    hud2._listen()
    assert hud2.poll_action() is None


def test_recalibration_refusal_preserves_localized_guidance_key_for_missing_and_fault(tmp_path: Path):
    from paxini_grip.i18n import t as tr

    rig = Rig(tmp_path)
    # Missing finger on last frame -> guidance_key must be "missing_finger", not pressure alert.
    rig.c.process_frame(
        HardwareFrameSample(
            timestamp_s=rig.t + DT,
            forces_n={"Thumb-Tip": (0.0, 0.0, 0.0)},
            distributed_lsb={"Thumb-Tip": [(0, 0, 0)] * 85},
        ),
        rig.t + DT,
    )
    assert rig.c.request_recalibration(now=rig.t + DT) is False
    assert rig.c.guidance_key == "missing_finger"
    assert "alert_recalibration_refused_under_load" not in rig.c.alerts
    for lang in ("en", "zh", "ms"):
        assert tr(rig.c.guidance_key, lang)

    # Sensor fault (masked saturation) on last frame -> guidance_key must be "sensor_fault_check".
    rig.c.process_frame(
        HardwareFrameSample(
            timestamp_s=rig.t + 2 * DT,
            forces_n={n: (0.0, 0.0, 0.0) for n in FINGERS},
            distributed_lsb={n: [(0, 0, 0)] * 85 for n in FINGERS},
            faulted_fingers=("Index-Tip",),
        ),
        rig.t + 2 * DT,
    )
    assert rig.c.request_recalibration(now=rig.t + 2 * DT) is False
    assert rig.c.guidance_key == "sensor_fault_check"
    assert "alert_recalibration_refused_under_load" not in rig.c.alerts
    for lang in ("en", "zh", "ms"):
        assert tr(rig.c.guidance_key, lang)


def test_live_runner_calls_hud_listen_before_set_fingers_and_wires_metrics_fn(tmp_path: Path, monkeypatch):
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh
    import paxini_grip.worker_mode as wm

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    call_order = []
    controls_at_set_fingers = []
    captured_controllers = []

    orig_listen = ui.WorkerRerunHud.listen
    orig_set_fingers = ui.WorkerRerunHud.set_fingers
    orig_ctrl_init = wm.WorkerModeController.__init__

    def tracked_listen(self, *a, **kw):
        call_order.append("listen")
        # Simulate failed Viewer.connect (as happens in headless or non-gRPC environments).
        self.controls_enabled = False
        return False

    def tracked_set_fingers(self, *a, **kw):
        call_order.append("set_fingers")
        controls_at_set_fingers.append(self.controls_enabled)
        return orig_set_fingers(self, *a, **kw)

    def tracked_ctrl_init(self, *a, **kw):
        orig_ctrl_init(self, *a, **kw)
        captured_controllers.append(self)

    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", headless)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: [])
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    monkeypatch.setattr(ui.WorkerRerunHud, "listen", tracked_listen)
    monkeypatch.setattr(ui.WorkerRerunHud, "set_fingers", tracked_set_fingers)
    monkeypatch.setattr(wm.WorkerModeController, "__init__", tracked_ctrl_init)

    rc = wm.run_worker_mode(
        worker_home=tmp_path / "home",
        no_sync=True,
        audio=False,
        controls=True,
        duration=0.2,
    )
    assert rc == 0
    assert call_order[:2] == ["listen", "set_fingers"]
    assert controls_at_set_fingers == [False]
    assert captured_controllers and captured_controllers[0].metrics_fn is not wm._default_metrics


# ---------------------------------------------------------------------------
# Regression tests for repair cycle 2: restart + undo manifest preservation,
# mismatched cache defense, missing/corrupt manifest refusal, undo-after-sync
# ---------------------------------------------------------------------------


def _make_4finger_pinch(fingers, *, t0=0.0, n_frames=10, taxel_z=12):
    p = CapturedPinch(finger_names=tuple(fingers), calibration_id="cal_4f")
    for i in range(n_frames):
        p.timestamps_s.append(t0 + i * DT)
        p.raw_forces.append({n: (0.1, -0.1, 2.0) for n in fingers})
        p.cal_forces.append({n: (0.1, -0.1, 2.0) for n in fingers})
        p.raw_taxels.append({n: tuple((0, 0, taxel_z + idx) for _ in range(85)) for idx, n in enumerate(fingers)})
        p.metrics.append({n: (55.0, 120.0, 0.14) for n in fingers})
    p.contact_fingers.update(fingers)
    p.last_contact_s = p.timestamps_s[-1]
    return p


def test_four_finger_restart_undo_then_record_preserves_manifest_and_shapes(tmp_path: Path):
    four_fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip")
    shift_dir = tmp_path / "shifts" / "20261225_glove_01"
    batch_dir = tmp_path / "state" / "batch_collection"

    # Session 1: record 1st 4-finger episode.
    sink1 = WorkerDatasetSink(shift_dir)
    sess1 = BatchCollectionSession(batch_dir, worker_id="glove_01")
    ctrl1 = WorkerModeController(sess1, audio=AudioFeedback(enabled=False), episode_sink=sink1, on_undo=sink1.mark_undone)
    ctrl1.on_glove_connected(four_fingers, ports=["/dev/cu.usbmodem1", "/dev/cu.usbmodem2"], now=0.0)
    t = 0.0
    for _ in range(int(2.5 / DT)):
        t += DT
        ctrl1.process_frame(_frame(t, fingers=four_fingers), t)
    ctrl1.handle_scan(CODE.format(target=5), now=t)
    for _ in range(int(2.0 / DT)):
        t += DT
        ctrl1.process_frame(_frame(t, fingers=four_fingers), t)
    for _ in range(int(0.5 / DT)):
        t += DT
        ctrl1.process_frame(_frame(t, {n: 2.0 for n in four_fingers}, z=10, fingers=four_fingers), t)
    for _ in range(int(0.5 / DT)):
        t += DT
        ctrl1.process_frame(_frame(t, fingers=four_fingers), t)

    ep1 = sess1.episodes()[0]
    assert ep1.accepted and ep1.data_ref
    ds_root = Path(ep1.data_ref).parent.parent
    m1 = json.loads((ds_root / "manifest.json").read_text(encoding="utf-8"))
    assert m1["task"] == "worker_batch_ground_truth"
    assert m1["finger_names"] == list(four_fingers)
    assert m1["n_taxels_per_finger"] == 85

    # Simulate process restart: brand-new sink (empty _recorders) + reloaded session -> Undo BEFORE any new record.
    sink2 = WorkerDatasetSink(shift_dir)
    sess2 = BatchCollectionSession(batch_dir, worker_id="glove_01")
    ctrl2 = WorkerModeController(sess2, audio=AudioFeedback(enabled=False), episode_sink=sink2, on_undo=sink2.mark_undone)
    ctrl2.on_glove_connected(four_fingers, ports=["/dev/cu.usbmodem1", "/dev/cu.usbmodem2"], now=0.0)
    t2 = 0.0
    for _ in range(int(2.5 / DT)):
        t2 += DT
        ctrl2.process_frame(_frame(t2, fingers=four_fingers), t2)

    undone = ctrl2.undo(now=t2)
    assert undone is not None and undone.episode_id == ep1.episode_id
    # Undo recorder must NOT be cached in sink2._recorders.
    assert sink2._recorders == {}

    m_after_undo = json.loads((ds_root / "manifest.json").read_text(encoding="utf-8"))
    assert m_after_undo["task"] == "worker_batch_ground_truth"
    assert m_after_undo["finger_names"] == list(four_fingers)
    assert m_after_undo["n_taxels_per_finger"] == 85
    assert m_after_undo["episodes"][0]["ground_truth_status"] == "undone"
    assert m_after_undo["episodes"][0]["excluded_from_training"] is True
    assert m_after_undo["episodes"][0]["trust_tier"] == "UNVERIFIED"

    # Now record the next 4-finger episode on the restarted sink2.
    for _ in range(int(2.0 / DT)):
        t2 += DT
        ctrl2.process_frame(_frame(t2, fingers=four_fingers), t2)
    for _ in range(int(0.5 / DT)):
        t2 += DT
        ctrl2.process_frame(_frame(t2, {n: 2.2 for n in four_fingers}, z=14, fingers=four_fingers), t2)
    for _ in range(int(0.5 / DT)):
        t2 += DT
        ctrl2.process_frame(_frame(t2, fingers=four_fingers), t2)

    ep2 = sess2.episodes()[-1]
    assert ep2.accepted and ep2.data_ref and Path(ep2.data_ref).name == "ep_0002.npz"
    with np.load(ep2.data_ref) as z:
        assert z["tactile_taxels"].shape[1] == 4
        assert z["resultant_wrench"].shape[1] == 4
        assert z["contact_metrics"].shape[1] == 4
        assert z["tactile_taxels"].shape[2:] == (85, 3)
        # Fingers 3 and 4 taxels must NOT be dropped/zeroed.
        assert int(z["tactile_taxels"][:, 2, :, 2].max()) == 14
        assert int(z["tactile_taxels"][:, 3, :, 2].max()) == 14

    ep2_meta = json.loads(Path(ep2.data_ref).with_name("ep_0002_meta.json").read_text(encoding="utf-8"))
    assert ep2_meta["finger_names"] == list(four_fingers)
    assert ep2_meta["task"] == "worker_batch_ground_truth"
    assert ep2_meta["n_taxels_per_finger"] == 85

    m_final = json.loads((ds_root / "manifest.json").read_text(encoding="utf-8"))
    assert m_final["task"] == "worker_batch_ground_truth"
    assert m_final["finger_names"] == list(four_fingers)
    assert m_final["episode_count"] == 2
    assert m_final["episodes"][0]["ground_truth_status"] == "undone"
    assert "ground_truth_status" not in m_final["episodes"][1]


def test_sink_mismatched_cached_recorder_is_rebuilt_and_never_truncates(tmp_path: Path):
    from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder

    four_fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip")
    shift_dir = tmp_path / "shift"
    sink = WorkerDatasetSink(shift_dir)
    meta = {"product_identity": "baguette", "specimen_id": "B1-S0001", "worker_id": "g1"}
    ref1 = sink(_make_4finger_pinch(four_fingers, taxel_z=10), meta)
    ds_root = Path(ref1).parent.parent

    # Poison the cache with a mismatched 2-finger default recorder.
    sink._recorders[ds_root] = VisuoTactileDatasetRecorder(
        root_dir=ds_root,
        task="wearable_bread_qa",
        finger_names=("Ring-Tip", "Little-Tip"),
        n_taxels=85,
    )
    # Next 4-finger save must detect the mismatch, evict the stale recorder, and rebuild cleanly.
    ref2 = sink(_make_4finger_pinch(four_fingers, t0=1.0, taxel_z=15), {**meta, "specimen_id": "B1-S0002"})
    with np.load(ref2) as z:
        assert z["tactile_taxels"].shape == (10, 4, 85, 3)
        assert z["resultant_wrench"].shape == (10, 4, 3)
        assert z["contact_metrics"].shape == (10, 4, 3)
        assert int(z["tactile_taxels"][0, 3, 0, 2]) == 18  # 15 + idx=3
    ep2_meta = json.loads(Path(ref2).with_name("ep_0002_meta.json").read_text(encoding="utf-8"))
    assert ep2_meta["finger_names"] == list(four_fingers)
    assert ep2_meta["task"] == "worker_batch_ground_truth"

    # Also verify VisuoTactileDatasetRecorder(ds_root) with no kwargs restores existing manifest metadata.
    reopened = VisuoTactileDatasetRecorder(root_dir=ds_root)
    assert reopened.task == "worker_batch_ground_truth"
    assert reopened.finger_names == list(four_fingers)
    assert reopened.n_taxels == 85


def test_undo_refuses_safely_when_manifest_missing_or_unreadable(tmp_path: Path):
    from paxini_grip.i18n import t as tr

    four_fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip")
    shift_dir = tmp_path / "shift"
    batch_dir = tmp_path / "batch"
    sink1 = WorkerDatasetSink(shift_dir)
    sess = BatchCollectionSession(batch_dir, worker_id="glove_01")
    audio = AudioFeedback(enabled=True, player=lambda cue, path: None)
    ctrl = WorkerModeController(sess, audio=audio, episode_sink=sink1, on_undo=sink1.mark_undone)
    ctrl.on_glove_connected(four_fingers, now=0.0)
    t = 0.0
    for _ in range(int(2.5 / DT)):
        t += DT
        ctrl.process_frame(_frame(t, fingers=four_fingers), t)
    ctrl.handle_scan(CODE.format(target=3), now=t)
    for _ in range(int(2.0 / DT)):
        t += DT
        ctrl.process_frame(_frame(t, fingers=four_fingers), t)
    for _ in range(int(0.5 / DT)):
        t += DT
        ctrl.process_frame(_frame(t, {n: 2.0 for n in four_fingers}, z=10, fingers=four_fingers), t)
    for _ in range(int(0.5 / DT)):
        t += DT
        ctrl.process_frame(_frame(t, fingers=four_fingers), t)

    ep1 = sess.episodes()[0]
    ds_root = Path(ep1.data_ref).parent.parent
    manifest_path = ds_root / "manifest.json"
    manifest_path.unlink()

    # Restarted sink must raise and NOT create a bogus default 2-finger manifest.
    sink2 = WorkerDatasetSink(shift_dir)
    with pytest.raises(RuntimeError, match="manifest missing or unreadable"):
        sink2.mark_undone(ep1)
    assert not manifest_path.exists()
    assert sink2._recorders == {}

    # Through WorkerModeController: undo is refused cleanly without mutating session counters.
    ctrl2 = WorkerModeController(
        BatchCollectionSession(batch_dir, worker_id="glove_01"),
        audio=audio,
        episode_sink=sink2,
        on_undo=sink2.mark_undone,
    )
    assert ctrl2.undo(now=1.0) is None
    assert ctrl2.feedback_key == "undo_failed"
    assert ctrl2.session.progress().accepted == 1
    assert not manifest_path.exists()
    assert any("undo refused" in ev for ev in ctrl2.events)
    for lang in ("en", "zh", "ms"):
        assert tr("undo_failed", lang).strip()

    # Corrupt (non-JSON) manifest must also be refused without overwriting the file.
    manifest_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest missing or unreadable"):
        sink2.mark_undone(ep1)
    assert manifest_path.read_text(encoding="utf-8") == "{corrupt json"


def test_undo_after_shift_synced_requeues_shift_so_undo_flags_propagate(tmp_path: Path):
    from paxini_grip.worker_mode import (
        PendingSyncQueue,
        _flush_pending_sync_queue,
        _handle_shift_undo,
    )

    shift_id = "20261225_glove_01"
    shift_dir = tmp_path / "shifts" / shift_id
    queue_path = tmp_path / "state" / "sync_queue.json"
    sync_queue = PendingSyncQueue(queue_path)
    sync = SyncStatusTracker(enabled=True)
    sink = WorkerDatasetSink(shift_dir)

    def queued_sink(pinch, meta):
        ref = sink(pinch, meta)
        sync_queue.add(shift_id, shift_dir, 1)
        return ref

    rig = Rig(
        tmp_path / "session",
        target=5,
        sync=sync,
        episode_sink=queued_sink,
        validate_undo=sink.validate_undo,
    )
    rig.c.on_undo = lambda ep: _handle_shift_undo(ep, sink=sink, sync_queue=sync_queue, sync=sync)

    # Record 2 specimens and sync them to HF (sync_queue becomes empty).
    rig.pinch()
    rig.pinch()
    assert sync_queue.total() == 2
    assert (sync.status, sync.pending) == ("queued_offline", 2)

    pushed: list[dict] = []

    def fake_push(q_dir, *, dataset_repo, worker_id, shift_id, mode, extra_files, token):
        man_path = next(Path(q_dir).rglob("manifest.json"))
        pushed.append({
            "shift_id": shift_id,
            "manifest": json.loads(man_path.read_text(encoding="utf-8")),
        })

    assert _flush_pending_sync_queue(
        sync_queue=sync_queue,
        sync=sync,
        dataset_repo="org/private-ds",
        worker_id="glove_01",
        extra_files=[rig.session.journal_path],
        token="tok",
        push_fn=fake_push,
    )
    assert len(pushed) == 1
    assert sync_queue.total() == 0
    assert (sync.status, sync.pending) == ("synced", 0)
    assert "ground_truth_status" not in pushed[0]["manifest"]["episodes"][1]

    # Undo the last specimen WITHOUT recording another specimen.
    undone = rig.c.undo(now=rig.t)
    assert undone is not None and undone.specimen_id == "B20261225-01-S0002"

    # Shift must be re-enqueued (dirty) and persisted across restart.
    assert sync_queue.total() == 1
    assert (sync.status, sync.pending) == ("queued_offline", 1)
    reloaded_queue = PendingSyncQueue(queue_path)
    assert reloaded_queue.items() == [(shift_id, shift_dir, 1)]

    # Next sync uploads the shift again with the undo flags set in manifest.json.
    assert _flush_pending_sync_queue(
        sync_queue=reloaded_queue,
        sync=sync,
        dataset_repo="org/private-ds",
        worker_id="glove_01",
        extra_files=[rig.session.journal_path],
        token="tok",
        push_fn=fake_push,
    )
    assert len(pushed) == 2
    assert pushed[1]["shift_id"] == shift_id
    assert pushed[1]["manifest"]["episodes"][1]["ground_truth_status"] == "undone"
    assert pushed[1]["manifest"]["episodes"][1]["excluded_from_training"] is True
    assert pushed[1]["manifest"]["episodes"][1]["trust_tier"] == "UNVERIFIED"
    assert reloaded_queue.total() == 0
    assert (sync.status, sync.pending) == ("synced", 0)

    # Multi-shift accounting check: unsynced shift A (2 pending) + undo on already-synced shift B -> total 3.
    other_dir = tmp_path / "shifts" / "20261224_glove_01"
    other_dir.mkdir(parents=True, exist_ok=True)
    sync_queue2 = PendingSyncQueue(tmp_path / "state" / "sync_queue2.json")
    sync_queue2.add("20261224_glove_01", other_dir, 2)
    sync2 = SyncStatusTracker(enabled=True)
    sync2.mark_new_data(2)
    ep1 = rig.session.episodes()[0]
    _handle_shift_undo(ep1, sink=sink, sync_queue=sync_queue2, sync=sync2)
    assert sync_queue2.total() == 3
    assert (sync2.status, sync2.pending) == ("queued_offline", 3)


def test_recalibration_triggers_hardware_rezero_for_stationary_drift_only(tmp_path: Path):
    """Explicit Recalibrate clears stationary mid-shift drift via hardware zero-tare, but still refuses active/heavy load."""
    rig = Rig(tmp_path, target=5)

    rezero_calls = []
    rig.c.on_hardware_rezero = lambda: (rezero_calls.append(rig.t) or True)

    # 1. Heavy active press (3.5 N) -> MUST refuse and MUST NOT call hardware re-zero
    for _ in range(10):
        rig.step({n: 3.5 for n in FINGERS}, z=12)
    assert rig.c.request_recalibration(now=rig.t) is False
    assert rezero_calls == []
    assert "alert_recalibration_refused_under_load" in rig.c.alerts

    # Release back to zero and finish feedback timer
    rig.idle(2.0)

    # 2. Moving hand (ramp 0.4 -> 1.3 N, ptp > 0.25 N) -> MUST refuse and MUST NOT call hardware re-zero
    for i in range(10):
        val = 0.4 + 0.1 * i
        rig.step({n: val for n in FINGERS}, z=4)
    assert rig.c.request_recalibration(now=rig.t) is False
    assert rezero_calls == []

    # 3. Stationary elastomer drift (0.55 N flat across 16 frames, even stuck in PINCHING) -> MUST invoke hardware re-zero
    for _ in range(16):
        rig.step({n: 0.55 for n in FINGERS}, z=3)
    assert rig.c.phase == WorkerPhase.PINCHING
    assert rig.c.request_recalibration(now=rig.t) is True
    assert len(rezero_calls) == 1
    assert rig.c.phase == WorkerPhase.CALIBRATING
    assert "alert_recalibration_refused_under_load" not in rig.c.alerts
    assert "alert_baseline_drift" not in rig.c.alerts

    # Fresh post-zero frames at 0.0 N complete calibration cleanly back to READY
    rig.idle(3.0)
    assert rig.c.calibration_status == "ready"
    assert rig.c.phase in (WorkerPhase.READY, WorkerPhase.FEEDBACK)

    # 4. Saturated/faulted finger (25.5 N) -> MUST refuse and MUST NOT call hardware re-zero
    for _ in range(10):
        rig.t += DT
        rig.c.process_frame(
            HardwareFrameSample(
                timestamp_s=rig.t,
                forces_n={"Index-Tip": (0.0, 0.0, 25.5), "Middle-Tip": (0.0, 0.0, 0.0)},
                distributed_lsb={"Index-Tip": [(0, 0, 255)] * 85, "Middle-Tip": [(0, 0, 0)] * 85},
            ),
            rig.t,
        )
    assert rig.c.request_recalibration(now=rig.t) is False
    assert len(rezero_calls) == 1


def test_worker_rerun_hud_restores_3d_domes_by_default_and_supports_opt_in_lite_2d(monkeypatch):
    """Worker Mode renders 3D tactile domes by default and supports opt-in 2D-lite mode."""
    import numpy as np
    from paxini_grip.rerun_ui import WorkerRerunHud, detect_low_ram_windows

    monkeypatch.setenv("PAXINI_LITE_UI", "1")
    assert detect_low_ram_windows() is True
    monkeypatch.setenv("PAXINI_LITE_UI", "0")
    assert detect_low_ram_windows() is False

    class _StubRR:
        def __init__(self):
            self.logged = []
            self.blueprints = []

        def SeriesLines(self, **kw):
            return ("SeriesLines", kw)

        def Points3D(self, **kw):
            return ("Points3D", kw)

        def log(self, path, obj, **kw):
            self.logged.append((path, obj))

        def send_blueprint(self, bp, **kw):
            self.blueprints.append(bp)

    specs = [("Index-Tip", "index"), ("Middle-Tip", "middle")]
    coords = {name: np.zeros((85, 3), dtype=np.float32) for name, _ in specs}

    rr_3d = _StubRR()
    hud_3d = WorkerRerunHud(rr_3d, lang="id", controls=True)
    hud_3d.set_fingers(specs, coords)
    paths_3d = [p for p, _ in rr_3d.logged]
    assert "signals/fz/index" in paths_3d
    assert "signals/fz/middle" in paths_3d
    assert "sensor/index/surface/shell" in paths_3d
    assert "sensor/middle/surface/shell" in paths_3d
    assert rr_3d.blueprints, "Default 3D dome HUD must send a valid Rerun blueprint"

    rr_lite = _StubRR()
    hud_lite = WorkerRerunHud(rr_lite, lang="id", controls=True, lite_2d=True)
    hud_lite.set_fingers(specs, coords)
    paths_lite = [p for p, _ in rr_lite.logged]
    assert "signals/fz/index" in paths_lite
    assert "signals/fz/middle" in paths_lite
    assert not any("/surface/shell" in p for p in paths_lite)
    assert rr_lite.blueprints, "Opt-in 2D-lite HUD must still send a valid Rerun blueprint"
