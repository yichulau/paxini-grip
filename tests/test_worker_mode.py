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
    assert rig.c.feedback_key == "batch_not_ready_no_record"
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
    assert rig.saved == []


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
    assert ep.model_prediction_before_update == {"label": "verified_stale", "p": 0.9}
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
