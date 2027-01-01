"""Focused unit tests for Emergency Worker Collection Hotfix (Requirements 1-8).

Covers every requirement directly:
  1. Minor and moderate drift are NON-blocking for raw collection (recorded with QC flags
     and quality grade); severe drift, saturation, and hardware-fault protections stay BLOCKING.
  2. Every detected pinch attempt is saved with raw sensor data (including pre-contact frames)
     and QC flags/grade; never silently dropped.
  3. 2/3/4-finger recordings allowed with explicit quality classification (finger_count,
     active_fingers, finger_layout_grade); <2 fingers or silent/zero-stuck sensors remain blocked.
  4. Recording acceptance (saved) is strictly separated from training_eligible + reasons;
     degraded recordings are NEVER auto-admitted to training or Tier-1 online updates.
  5. Repeated rejection counting prevented during one continuous contact (one attempt = one
     event until full release).
  6. Full-release detection preserved; recalibration/tare strictly refused under load.
  7. Indonesian & English HUD counters/text clearly distinguish saved vs training-eligible.
  8. Additive, versioned schema (2.1.0) preserves backward compatibility with existing
     recordings, settings, pending uploads, and HF credentials.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask
from paxini_grip.prospective_admission import (
    HistoricalSplitIndex,
    _evaluate_single_episode_qc,
    discover_shift_episodes,
)
from paxini_grip.episode_qc import QCConfig
from paxini_grip.rerun_ui import WorkerHudSnapshot, format_worker_status_markdown
from paxini_grip.sensor_health import (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    SensorHealthConfig,
    SensorHealthMonitor,
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    TWO_FINGER_PINCH_GLOVE_FINGERS,
    classify_finger_layout,
    evaluate_pre_shift_sensor_gate,
)
from paxini_grip.worker_collection_schema import (
    COLLECTION_QUALITY_SCHEMA_VERSION,
    WORKER_COLLECTION_SCHEMA_VERSION,
    evaluate_training_eligibility_by_task,
    upgrade_legacy_record,
    validate_worker_collection_record,
)
from paxini_grip.worker_hardware import (
    DRIFT_SEVERITY_MINOR,
    DRIFT_SEVERITY_MODERATE,
    DRIFT_SEVERITY_NONE,
    DRIFT_SEVERITY_SEVERE,
    HardwareFrameSample,
    SafeCalibrationManager,
    classify_drift_severity,
)
from paxini_grip.worker_lifecycle import (
    WorkerPaths,
    load_worker_config,
    load_worker_secret_token,
    provision_worker,
)
from paxini_grip.worker_mode import (
    PendingSyncQueue,
    QUALITY_GRADE_BLOCKED,
    QUALITY_GRADE_DEGRADED_MINOR,
    QUALITY_GRADE_DEGRADED_MODERATE,
    QUALITY_GRADE_GOLD,
    WorkerDatasetSink,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
)

DT = 1.0 / 91.0
BATCH_QR = "PROD=white_sandwich_bread|BATCH=B20270101-HF|COND=verified_fresh|TARGET=20"


def _pts(lsb: int = 0, n_hot: int = 0, n: int = 85) -> List[Tuple[int, int, int]]:
    return [(0, 0, lsb)] * n_hot + [(0, 0, 0)] * (n - n_hot)


def _mk_frame(
    t: float,
    fingers: Sequence[str],
    fz_by_finger: Dict[str, float],
    *,
    hot_lsb: int = 0,
    n_hot: int = 0,
    per_finger_taxels: Optional[Dict[str, List[Tuple[int, int, int]]]] = None,
    faulted_fingers: Tuple[str, ...] = (),
) -> HardwareFrameSample:
    forces = {f: (0.04 if fz_by_finger.get(f, 0.0) >= 0.4 else 0.0, 0.0, float(fz_by_finger.get(f, 0.0))) for f in fingers}
    dist = {
        f: (per_finger_taxels[f] if per_finger_taxels and f in per_finger_taxels else _pts(hot_lsb, n_hot))
        for f in fingers
    }
    return HardwareFrameSample(
        timestamp_s=t,
        forces_n=forces,
        distributed_lsb=dist,
        faulted_fingers=faulted_fingers,
    )


def _setup_controller(
    tmp_path: Path,
    *,
    fingers: Sequence[str] = THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    run_qc: bool = True,
    enforce_pre_shift_gate: bool = True,
    online_worker=None,
) -> Tuple[WorkerModeController, BatchCollectionSession, WorkerDatasetSink, float]:
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_hotfix")
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="glove_win_02", site_id="bakery_jkt", run_qc=run_qc)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8)
    mon = SensorHealthMonitor(fingers, config=SensorHealthConfig(steady_window_frames=8))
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
        episode_sink=sink,
        online_worker=online_worker,
        enforce_pre_shift_gate=enforce_pre_shift_gate,
    )
    probe = [
        _mk_frame(0.01 * i, fingers, {f: 0.02 for f in fingers}, hot_lsb=1, n_hot=2)
        for i in range(3)
    ]
    ctrl.on_glove_connected(fingers, now=0.03, probe_frames=probe, require_probe_frames=True)
    assert ctrl.pre_shift_blocked is False
    t = 0.05
    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.calibration_status == "ready"
    ctrl.handle_scan(BATCH_QR, now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.phase == WorkerPhase.READY
    return ctrl, session, sink, t


def _do_pinch(
    ctrl: WorkerModeController,
    fingers: Sequence[str],
    t: float,
    *,
    peak_fz: float = 2.4,
    baseline_by_finger: Optional[Dict[str, float]] = None,
    active_fingers: Optional[Sequence[str]] = None,
    hold_frames: int = 35,
    pre_frames: int = 10,
    post_frames: int = 18,
    hot_lsb: int = 12,
    n_hot: int = 10,
    faulted_fingers: Tuple[str, ...] = (),
) -> float:
    base = baseline_by_finger or {f: 0.01 for f in fingers}
    act = set(active_fingers if active_fingers is not None else fingers)
    # Pre-contact unloaded frames
    for _ in range(pre_frames):
        ctrl.process_frame(_mk_frame(t, fingers, base), now=t)
        t += DT
    # Active pinch frames (ramp up, hold, ramp down)
    for i in range(hold_frames):
        frac = min(1.0, (i + 1) / 6.0) if i < 6 else (max(0.25, (hold_frames - i) / 6.0) if i >= hold_frames - 6 else 1.0)
        fz_map = {f: base.get(f, 0.01) + (peak_fz * frac if f in act else 0.0) for f in fingers}
        tx_map = {f: (_pts(hot_lsb, n_hot) if f in act else _pts(0, 0)) for f in fingers}
        ctrl.process_frame(
            _mk_frame(t, fingers, fz_map, per_finger_taxels=tx_map, faulted_fingers=faulted_fingers),
            now=t,
        )
        t += DT
    # Release frames back to baseline
    for _ in range(post_frames):
        ctrl.process_frame(_mk_frame(t, fingers, base), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    return t


# ---------------------------------------------------------------------------
# Req 1: Minor & moderate drift NON-blocking; severe drift, saturation, faults BLOCKING
# ---------------------------------------------------------------------------


def test_drift_severity_classifier_boundaries():
    assert classify_drift_severity(0.0) == DRIFT_SEVERITY_NONE
    assert classify_drift_severity(0.24) == DRIFT_SEVERITY_NONE
    assert classify_drift_severity(0.25) == DRIFT_SEVERITY_MINOR
    assert classify_drift_severity(0.79) == DRIFT_SEVERITY_MINOR
    assert classify_drift_severity(0.80) == DRIFT_SEVERITY_MODERATE
    assert classify_drift_severity(2.49) == DRIFT_SEVERITY_MODERATE
    assert classify_drift_severity(2.50) == DRIFT_SEVERITY_SEVERE
    assert classify_drift_severity(3.50) == DRIFT_SEVERITY_SEVERE


@pytest.mark.parametrize(
    "drift_n,expected_sev,expected_flag,expected_grade",
    [
        (0.45, DRIFT_SEVERITY_MINOR, "drift_minor", QUALITY_GRADE_DEGRADED_MINOR),
        (1.25, DRIFT_SEVERITY_MODERATE, "drift_moderate", QUALITY_GRADE_DEGRADED_MODERATE),
    ],
)
def test_minor_and_moderate_drift_are_non_blocking_saved_with_qc_flags_and_not_training_eligible(
    tmp_path: Path,
    drift_n: float,
    expected_sev: str,
    expected_flag: str,
    expected_grade: str,
):
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, sink, t = _setup_controller(tmp_path, fingers=fingers)
    # Induce steady unloaded baseline drift on Ring-Tip (broad 0-LSB offset, no local contact)
    drifted_base = {f: (drift_n if f == "Ring-Tip" else 0.01) for f in fingers}
    for _ in range(12):
        ctrl.process_frame(_mk_frame(t, fingers, drifted_base), now=t)
        t += DT
    assert ctrl._drift is True
    assert ctrl._drift_severity == expected_sev

    # Perform a real pinch under minor/moderate drift -> MUST NOT be blocked!
    t = _do_pinch(ctrl, fingers, t, peak_fz=2.4, baseline_by_finger=drifted_base)

    prog = session.progress()
    assert prog.accepted == 1
    assert prog.saved == 1
    assert prog.rejected == 0
    assert prog.training_eligible == 0  # Degraded drift must NOT be auto-admitted to training!
    ep = session.episodes()[-1]
    assert ep.recording_saved is True
    assert ep.training_eligible is False
    assert ep.quality_grade == expected_grade
    assert expected_flag in ep.qc_flags
    assert ep.data_ref is not None and Path(ep.data_ref).is_file()

    saved_meta = sink.last_saved_meta
    assert saved_meta is not None
    assert saved_meta["recording_saved"] is True
    assert saved_meta["training_eligible"] is False
    assert saved_meta["drift_severity"] == expected_sev
    assert expected_flag in saved_meta["qc_flags"]
    assert saved_meta["data_quality_status"]["training_eligible"] is False
    # Canonical v2 per-task eligibility MUST be False across all tasks
    elig_map = evaluate_training_eligibility_by_task(saved_meta["worker_collection_record"])
    assert all(not entry["eligible"] for entry in elig_map.values())


def test_severe_drift_saturation_and_hardware_fault_remain_blocking(tmp_path: Path):
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS

    # 1. Severe drift (>= 2.50 N) -> BLOCKING
    ctrl_s, sess_s, sink_s, t_s = _setup_controller(tmp_path / "severe", fingers=fingers)
    severe_base = {f: (2.65 if f == "Ring-Tip" else 0.01) for f in fingers}
    for _ in range(12):
        ctrl_s.process_frame(_mk_frame(t_s, fingers, severe_base), now=t_s)
        t_s += DT
    assert ctrl_s._drift_severity == DRIFT_SEVERITY_SEVERE
    t_s = _do_pinch(ctrl_s, fingers, t_s, peak_fz=2.4, baseline_by_finger=severe_base)
    assert sess_s.progress().accepted == 0
    assert sess_s.progress().rejected == 1
    assert sess_s.progress().training_eligible == 0
    assert sess_s.episodes()[-1].quality_grade == QUALITY_GRADE_BLOCKED
    assert "drift_severe" in sess_s.episodes()[-1].qc_flags
    assert sink_s.last_saved_meta is not None and sink_s.last_saved_meta["training_eligible"] is False

    # 2. Saturation (>= 25.4 N) -> BLOCKING
    ctrl_sat, sess_sat, _sink_sat, t_sat = _setup_controller(tmp_path / "sat", fingers=fingers)
    t_sat = _do_pinch(ctrl_sat, fingers, t_sat, peak_fz=26.0, hot_lsb=255, n_hot=85)
    assert sess_sat.progress().accepted == 0
    assert sess_sat.progress().rejected == 1
    assert sess_sat.progress().training_eligible == 0
    assert sess_sat.episodes()[-1].quality_grade == QUALITY_GRADE_BLOCKED

    # 3. Hardware fault (faulted_fingers) -> BLOCKING
    ctrl_hw, sess_hw, _sink_hw, t_hw = _setup_controller(tmp_path / "hw", fingers=fingers)
    t_hw = _do_pinch(ctrl_hw, fingers, t_hw, peak_fz=2.4, faulted_fingers=("Ring-Tip",))
    assert sess_hw.progress().accepted == 0
    assert sess_hw.progress().rejected == 1
    assert sess_hw.progress().training_eligible == 0
    assert sess_hw.episodes()[-1].quality_grade == QUALITY_GRADE_BLOCKED
    assert "hardware_fault" in sess_hw.episodes()[-1].qc_flags


# ---------------------------------------------------------------------------
# Req 2: Save EVERY detected pinch attempt (raw data + pre-contact + QC flags/grade)
# ---------------------------------------------------------------------------


def test_every_detected_pinch_attempt_saved_with_raw_data_pre_contact_frames_and_qc_grade(tmp_path: Path):
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, sink, t = _setup_controller(tmp_path, fingers=fingers)

    # 1. Too-light pinch (peak 0.45 N)
    t = _do_pinch(ctrl, fingers, t, peak_fz=0.45, hold_frames=35, hot_lsb=6, n_hot=4)
    # 2. Too-short pinch (5 frames ~ 0.05 s)
    t = _do_pinch(ctrl, fingers, t, peak_fz=2.0, hold_frames=5)
    # 3. Single-finger pinch
    t = _do_pinch(ctrl, fingers, t, peak_fz=2.0, active_fingers=("Thumb-Tip",), hold_frames=35)
    # 4. Clean pinch
    t = _do_pinch(ctrl, fingers, t, peak_fz=2.4, hold_frames=35)

    eps = session.episodes()
    assert len(eps) == 4
    prog = session.progress()
    assert prog.saved == 4
    assert prog.accepted == 1
    assert prog.training_eligible == 1
    assert prog.rejected == 3

    for ep in eps:
        assert ep.recording_saved is True
        assert ep.data_ref is not None
        npz_p = Path(ep.data_ref)
        assert npz_p.is_file()
        meta_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
        assert meta_p.is_file()
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta["recording_saved"] is True
        assert int(meta["pre_contact_frames"]) >= 5
        assert meta["quality_grade"] in (
            QUALITY_GRADE_GOLD,
            QUALITY_GRADE_DEGRADED_MINOR,
            QUALITY_GRADE_DEGRADED_MODERATE,
            QUALITY_GRADE_BLOCKED,
        )
        with np.load(npz_p) as d:
            assert d["tactile_taxels"].shape[0] > meta["pre_contact_frames"]
            assert d["resultant_wrench"].shape[1:] == (4, 3)

    # First 3 degraded/rejected attempts are NOT training-eligible; 4th clean attempt IS
    assert [ep.training_eligible for ep in eps] == [False, False, False, True]


# ---------------------------------------------------------------------------
# Req 3: 2/3/4-finger recordings allowed with explicit classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fingers,expected_grade,expected_degraded,expected_elig",
    [
        (THUMB_FOUR_SENSOR_GLOVE_FINGERS, "full_4_finger", False, True),
        (DEFAULT_FOUR_SENSOR_GLOVE_FINGERS, "full_4_finger", False, True),
        (("Index-Tip", "Middle-Tip", "Little-Tip"), "degraded_3_finger", True, False),
        (TWO_FINGER_PINCH_GLOVE_FINGERS, "pinch_2_finger", False, True),
        (("Ring-Tip", "Little-Tip"), "pinch_2_finger", False, True),
        (("Index-Tip", "Little-Tip"), "degraded_2_finger", True, False),
    ],
)
def test_two_three_and_four_finger_recordings_allowed_with_explicit_classification(
    tmp_path: Path,
    fingers: Tuple[str, ...],
    expected_grade: str,
    expected_degraded: bool,
    expected_elig: bool,
):
    cnt, active, grade, degraded = classify_finger_layout(fingers)
    assert (cnt, active, grade, degraded) == (len(fingers), fingers, expected_grade, expected_degraded)

    ctrl, session, sink, t = _setup_controller(tmp_path, fingers=fingers)
    assert ctrl.pre_shift_blocked is False
    assert ctrl.pre_shift_gate is not None
    assert ctrl.pre_shift_gate.finger_count == len(fingers)
    assert ctrl.pre_shift_gate.finger_layout_grade == expected_grade
    assert ctrl.pre_shift_gate.degraded_layout is expected_degraded

    t = _do_pinch(ctrl, fingers, t, peak_fz=2.4)
    prog = session.progress()
    assert prog.accepted == 1
    assert prog.saved == 1
    assert prog.training_eligible == (1 if expected_elig else 0)
    ep = session.episodes()[-1]
    assert ep.finger_count == len(fingers)
    assert set(ep.active_fingers) == set(fingers)
    assert ep.training_eligible is expected_elig
    meta = sink.last_saved_meta
    assert meta is not None
    assert meta["finger_count"] == len(fingers)
    assert meta["finger_layout_grade"] == expected_grade
    assert set(meta["active_fingers"]) == set(fingers)
    assert meta["training_eligible"] is expected_elig
    with np.load(Path(ep.data_ref)) as d:
        assert d["tactile_taxels"].shape[1:] == (len(fingers), 85, 3)


def test_single_finger_and_silent_sensor_remain_blocked():
    g1 = evaluate_pre_shift_sensor_gate(("Index-Tip",))
    assert g1.passed is False
    assert g1.finger_layout_grade == "insufficient_fingers"

    # 3-finger glove with one silent/zero-stuck sensor -> STILL blocked!
    fingers3 = ("Index-Tip", "Middle-Tip", "Little-Tip")
    frames = [
        HardwareFrameSample(
            timestamp_s=0.01 * i,
            forces_n={"Index-Tip": (0.0, 0.0, 0.05), "Middle-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 0.04)},
            distributed_lsb={"Index-Tip": _pts(1, 2), "Middle-Tip": _pts(0, 0), "Little-Tip": _pts(1, 2)},
        )
        for i in range(4)
    ]
    g3_fault = evaluate_pre_shift_sensor_gate(fingers3, probe_frames=frames)
    assert g3_fault.passed is False
    assert "Middle-Tip" in g3_fault.silent_or_zero_fingers


# ---------------------------------------------------------------------------
# Req 4: Training admission safeguards unchanged; degraded never auto-admitted
# ---------------------------------------------------------------------------


def test_degraded_recordings_never_auto_admitted_to_training_or_online_worker(tmp_path: Path):
    class _SpyOnlineWorker:
        class _Adapter:
            class_names = ("verified_fresh", "verified_stale")
            backbone = type("B", (), {"model_generation": 1})()

            def predict(self, _ep):
                return type("P", (), {"predicted_class": "verified_fresh", "confidence": 0.9, "is_ood": False})()

        adapter = _Adapter()

        def __init__(self) -> None:
            self.submitted: List[str] = []

        def submit_update(self, _ep, label, **_kw) -> None:
            self.submitted.append(label)

    spy = _SpyOnlineWorker()
    # 3-finger degraded glove -> saved raw recording, NEVER submitted to online worker or prospective admission!
    fingers3 = ("Index-Tip", "Middle-Tip", "Little-Tip")
    ctrl, session, sink, t = _setup_controller(tmp_path, fingers=fingers3, online_worker=spy)
    t = _do_pinch(ctrl, fingers3, t, peak_fz=2.4)

    assert session.progress().saved == 1
    assert session.progress().training_eligible == 0
    assert spy.submitted == []
    ep = session.episodes()[-1]
    npz_p = Path(ep.data_ref)
    meta_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["data_quality_status"]["status"] == "REVIEW"
    assert meta["data_quality_status"]["training_eligible"] is False
    assert meta["trust_tier"] == "UNVERIFIED"
    # Prospective admission / ingestion QC check still operates unchanged and never marks degraded as eligible
    elig_by_task = evaluate_training_eligibility_by_task(meta["worker_collection_record"])
    assert all(not v["eligible"] for v in elig_by_task.values())
    assert meta.get("excluded_from_training") is True
    discovered = discover_shift_episodes(tmp_path / "shift")
    assert len(discovered) == 1
    _dom, _lbl, _ident, qc_reasons, _fnames, _diag = _evaluate_single_episode_qc(
        discovered[0],
        is_staging=False,
        historical_index=HistoricalSplitIndex(source_path="", file_sha256="", matches_canonical_sha256=False),
        qc_config=QCConfig(),
    )
    assert len(qc_reasons) >= 1
    assert "excluded_from_training" in qc_reasons

    # Also verify a 4-finger minor-drift recording is saved but blocked from prospective admission!
    fingers4 = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl4, sess4, sink4, t4 = _setup_controller(tmp_path / "minor4", fingers=fingers4, online_worker=spy)
    drifted4 = {f: (0.40 if f == "Ring-Tip" else 0.01) for f in fingers4}
    for _ in range(12):
        ctrl4.process_frame(_mk_frame(t4, fingers4, drifted4), now=t4)
        t4 += DT
    t4 = _do_pinch(ctrl4, fingers4, t4, peak_fz=2.4, baseline_by_finger=drifted4)
    assert sess4.progress().saved == 1 and sess4.progress().training_eligible == 0
    assert spy.submitted == []
    disc4 = discover_shift_episodes(tmp_path / "minor4" / "shift")
    assert len(disc4) == 1
    _d4, _l4, _i4, reasons4, _fn4, _dg4 = _evaluate_single_episode_qc(
        disc4[0],
        is_staging=False,
        historical_index=HistoricalSplitIndex(source_path="", file_sha256="", matches_canonical_sha256=False),
        qc_config=QCConfig(),
    )
    assert "excluded_from_training" in reasons4


# ---------------------------------------------------------------------------
# Req 5 & 6: Single continuous contact = 1 event; full release preserved; no tare under load
# ---------------------------------------------------------------------------


def test_continuous_contact_with_flickers_does_not_repeat_rejection_until_full_release(tmp_path: Path):
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, _sink, t = _setup_controller(tmp_path, fingers=fingers)

    # Start a light pinch (< 0.60 N so it rejects), then flicker taxels off for > release_debounce_s
    # while residual force on active fingers stays elevated (worker never released the bread!).
    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    # Active contact burst (0.50 N, hot=6)
    for _ in range(30):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.50 for f in fingers}, hot_lsb=6, n_hot=4), now=t)
        t += DT
    # Taxels flicker to 1 hot taxel (below strict hot>=2) while Fz stays 0.52 N (still holding!)
    for _ in range(15):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.52 for f in fingers}, hot_lsb=4, n_hot=1), now=t)
        t += DT
    assert session.progress().rejected == 1
    assert ctrl._awaiting_full_release is True

    # Worker continues holding & bouncing contact 3 more times WITHOUT releasing -> MUST stay 1 event!
    for _cycle in range(3):
        for _ in range(25):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.50 for f in fingers}, hot_lsb=6, n_hot=4), now=t)
            t += DT
        for _ in range(15):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.52 for f in fingers}, hot_lsb=4, n_hot=1), now=t)
            t += DT
    assert session.progress().rejected == 1
    assert len(session.episodes()) == 1

    # Now perform a genuine FULL RELEASE to 0.01 N / 0 LSB for > release_debounce_s
    for _ in range(20):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}, hot_lsb=0, n_hot=0), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl._awaiting_full_release is False

    # Subsequent genuine clean pinch IS recorded cleanly as attempt #2
    t = _do_pinch(ctrl, fingers, t, peak_fz=2.4)
    assert session.progress().accepted == 1
    assert session.progress().training_eligible == 1
    assert session.progress().rejected == 1
    assert session.progress().saved == 2


def test_recalibration_and_tare_strictly_refused_under_load(tmp_path: Path):
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, _session, _sink, t = _setup_controller(tmp_path, fingers=fingers)
    cal_id = ctrl.calibration.active_calibration.calibration_id

    # Apply load and attempt recalibration -> strictly REFUSED, baseline untouched
    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 1.8 for f in fingers}, hot_lsb=10, n_hot=8), now=t)
        t += DT
    assert ctrl.request_recalibration(now=t) is False
    assert "alert_recalibration_refused_under_load" in ctrl.alerts
    assert ctrl.calibration.active_calibration.calibration_id == cal_id

    # Full release -> recalibration succeeds cleanly
    for _ in range(25):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.request_recalibration(now=t) is True
    for _ in range(15):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    assert ctrl.calibration.active_calibration.calibration_id != cal_id


# ---------------------------------------------------------------------------
# Req 7: UI counters/text clearly distinguish "saved" vs "training-eligible" (ID + EN)
# ---------------------------------------------------------------------------


def test_indonesian_and_english_hud_clearly_distinguish_saved_vs_training_eligible():
    snap_id = WorkerHudSnapshot(
        lang="id",
        instruction_key="pinch_bread",
        glove_status="connected",
        calibration_status="ready",
        product_name="White sandwich bread",
        batch_id="B20270101-HF",
        verified_condition="verified_fresh",
        task_done=6,
        task_target=20,
        accepted=6,
        saved=10,
        training_eligible=4,
        rejected=4,
        today_accepted=6,
        today_saved=10,
        today_training_eligible=4,
        today_rejected=4,
    )
    md_id = format_worker_status_markdown(snap_id)
    assert "Rekaman tersimpan" in md_id and "**10**" in md_id
    assert "Siap pelatihan" in md_id and "**4**" in md_id
    assert "Hari ini: 10 tersimpan · 4 ditolak · Siap pelatihan: **4**" in md_id

    snap_en = WorkerHudSnapshot(
        lang="en",
        instruction_key="pinch_bread",
        glove_status="connected",
        calibration_status="ready",
        product_name="White sandwich bread",
        batch_id="B20270101-HF",
        verified_condition="verified_fresh",
        task_done=6,
        task_target=20,
        accepted=6,
        saved=10,
        training_eligible=4,
        rejected=4,
        today_accepted=6,
        today_saved=10,
        today_training_eligible=4,
        today_rejected=4,
    )
    md_en = format_worker_status_markdown(snap_en)
    assert "Saved recordings" in md_en and "**10**" in md_en
    assert "Training-eligible" in md_en and "**4**" in md_en


# ---------------------------------------------------------------------------
# Req 8: Backward compatibility & additive versioned schema
# ---------------------------------------------------------------------------


def test_backward_compatibility_with_legacy_recordings_settings_pending_uploads_and_credentials(tmp_path: Path):
    # 1. Existing worker config + HF credentials remain readable unchanged
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    provision_worker(
        paths,
        device_id="glove_win_02",
        site_id="bakery_jkt",
        default_language="id",
        hf_dataset_repo="YiChuLau/paxini-paper-bag-tactile-91hz",
        hf_token="worker_compat_test_token_placeholder",
    )
    cfg = load_worker_config(paths)
    assert cfg is not None and cfg.device_id == "glove_win_02" and cfg.default_language == "id"
    assert load_worker_secret_token(paths, config=cfg) == "worker_compat_test_token_placeholder"

    # 2. Existing pending sync queue JSON stays compatible
    q_path = paths.state_dir / "sync_queue.json"
    q_path.write_text(
        json.dumps({"schema": PendingSyncQueue.SCHEMA, "shifts": {"20261231_glove_win_02": {"dir": str(paths.shifts_dir / "20261231_glove_win_02"), "pending": 5}}}),
        encoding="utf-8",
    )
    q = PendingSyncQueue(q_path)
    assert q.total() == 5

    # 3. Legacy batch_session_state.json (without saved/training_eligible fields) loads cleanly
    b_dir = tmp_path / "legacy_batch"
    b_dir.mkdir(parents=True, exist_ok=True)
    legacy_state = {
        "schema": "paxini_batch_collection_state_v1",
        "seq": 2,
        "active_batch_id": "B-OLD",
        "batches": {
            "B-OLD": {
                "task": BatchTask(batch_id="B-OLD", product="baguette", verified_condition="verified_fresh", target_specimens=10).to_dict(),
                "accepted": 3,
                "rejected": 2,
                "next_index": 4,
                "complete": False,
                "started_at_utc": "2026-12-31T01:00:00.000+00:00",
                "completed_at_utc": None,
                "supervisor_signoffs": [],
                "resumed_count": 0,
            }
        },
        "specimens": {},
        "episodes": [],
        "daily": {"2026-12-31": {"accepted": 3, "rejected": 2, "undone": 0}},
        "updated_at_utc": "2026-12-31T02:00:00.000+00:00",
    }
    (b_dir / "batch_session_state.json").write_text(json.dumps(legacy_state), encoding="utf-8")
    sess = BatchCollectionSession(b_dir, worker_id="op_old", local_day_fn=lambda _dt: "2026-12-31")
    prog = sess.progress()
    assert (prog.accepted, prog.saved, prog.training_eligible, prog.rejected) == (3, 3, 3, 2)
    assert (prog.today_accepted, prog.today_saved, prog.today_training_eligible, prog.today_rejected) == (3, 3, 3, 2)

    # 4. Legacy v1/v2.0.0 recording metadata upgrades cleanly AND additive v2.1 fields validate cleanly
    legacy_meta = {
        "episode_id": "ep_legacy_0001",
        "physical_specimen_id": "toko01-BKG01-L01-P01",
        "batch_id": "B-OLD",
        "product_identity": "white_sandwich_bread",
        "ground_truth_label": "verified_fresh",
        "ground_truth_source": "independent_batch_verification",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "raw_tactile_sha256": "a" * 64,
        "finger_names": list(THUMB_FOUR_SENSOR_GLOVE_FINGERS),
    }
    upgraded_old = upgrade_legacy_record(legacy_meta)
    assert upgraded_old["schema_version"] == WORKER_COLLECTION_SCHEMA_VERSION
    assert validate_worker_collection_record(upgraded_old) == []

    v21_meta = {
        **legacy_meta,
        "collection_quality_schema_version": COLLECTION_QUALITY_SCHEMA_VERSION,
        "recording_saved": True,
        "training_eligible": False,
        "training_eligibility_reasons": ["drift_minor"],
        "quality_grade": QUALITY_GRADE_DEGRADED_MINOR,
        "qc_flags": ["drift_minor"],
        "finger_count": 3,
        "active_fingers": ["Index-Tip", "Middle-Tip", "Little-Tip"],
        "finger_layout_grade": "degraded_3_finger",
        "drift_severity": DRIFT_SEVERITY_MINOR,
    }
    upgraded_v21 = upgrade_legacy_record(v21_meta)
    assert upgraded_v21["schema_version"] == WORKER_COLLECTION_SCHEMA_VERSION
    assert upgraded_v21["collection_quality_schema_version"] == COLLECTION_QUALITY_SCHEMA_VERSION
    assert upgraded_v21["recording_saved"] is True
    assert upgraded_v21["training_eligible"] is False
    assert upgraded_v21["finger_count"] == 3
    assert validate_worker_collection_record(upgraded_v21) == []
    assert all(not v["eligible"] for v in upgraded_v21["training_eligibility_by_task"].values())


# ---------------------------------------------------------------------------
# Review & Replay Blockers (D1, C1, C2, C3)
# ---------------------------------------------------------------------------


def test_d1_post_release_creep_with_one_hot_taxel_clears_lock_and_saves_later_pinches(tmp_path: Path):
    """D1: Post-release creep (~0.45-0.60 N with 1 hot taxel >=3 LSB) must clear the full-release lock
    so subsequent real 2.0-2.6 N pinches are never dropped."""
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, _sink, t = _setup_controller(tmp_path, fingers=fingers)
    # Use realistic feedback hold and shorter stationary timeout for fast deterministic test
    ctrl.cfg = WorkerQualityConfig(
        min_pinch_s=0.25,
        release_debounce_s=0.10,
        feedback_hold_s=0.20,
        pre_contact_buffer_frames=10,
        stationary_release_timeout_s=0.50,
    )

    # Initial clean pinch (2.5 N), then release leaves Ring-Tip creeping at 0.56 N with 1 hot taxel (z=4)
    creep_fz = {f: (0.56 if f == "Ring-Tip" else 0.02) for f in fingers}
    creep_tx = {f: (_pts(4, 1) if f == "Ring-Tip" else _pts(0, 0)) for f in fingers}
    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    for _ in range(35):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 2.5 for f in fingers}, hot_lsb=12, n_hot=10), now=t)
        t += DT
    # Release to creeping baseline (0.56 N, 1 hot taxel >= 3 LSB) and rest stationary for ~0.8 s
    for _ in range(75):
        ctrl.process_frame(_mk_frame(t, fingers, creep_fz, per_finger_taxels=creep_tx), now=t)
        t += DT
    assert session.progress().saved == 1
    assert ctrl._awaiting_full_release is False
    assert ctrl.phase == WorkerPhase.READY

    # Perform 3 subsequent real 2.0-2.6 N pinches returning to the same creeping baseline -> ALL 3 MUST SAVE!
    for peak in (2.0, 2.3, 2.6):
        for _ in range(35):
            ctrl.process_frame(
                _mk_frame(t, fingers, {f: peak for f in fingers}, hot_lsb=12, n_hot=10),
                now=t,
            )
            t += DT
        for _ in range(40):
            ctrl.process_frame(_mk_frame(t, fingers, creep_fz, per_finger_taxels=creep_tx), now=t)
            t += DT
        ctrl.tick(t + 0.3)
        t += 0.35

    prog = session.progress()
    assert prog.saved == 4
    assert prog.accepted == 4
    assert len(session.episodes()) == 4
    for ep in session.episodes():
        assert ep.data_ref is not None and Path(ep.data_ref).is_file()


def test_c1_mid_pinch_bread_force_never_classified_as_resting_drift_or_permanently_latched(tmp_path: Path):
    """C1: Mid-pinch bread force on a finger (e.g. steady 0.90 N, z=2 during PINCHING) must NEVER be
    classified as resting baseline drift or permanently latch drift_severity across clean pinches."""
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, _sink, t = _setup_controller(tmp_path, fingers=fingers)

    for peak in (2.1, 2.4, 2.7):
        # Clean unloaded pre-contact frames
        for _ in range(12):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
            t += DT
        # Pinch where Thumb/Index/Middle press bread cleanly while Ring-Tip holds steady 0.90 N, z=2 for 30 frames
        for _ in range(30):
            fz_map = {f: (0.90 if f == "Ring-Tip" else peak) for f in fingers}
            tx_map = {f: (_pts(2, 10) if f == "Ring-Tip" else _pts(12, 10)) for f in fingers}
            ctrl.process_frame(_mk_frame(t, fingers, fz_map, per_finger_taxels=tx_map), now=t)
            t += DT
        # Clean release
        for _ in range(18):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
            t += DT
        ctrl.tick(t + 0.2)
        t += 0.25

    assert ctrl._drift is False
    assert ctrl._drift_severity == DRIFT_SEVERITY_NONE
    prog = session.progress()
    assert prog.accepted == 3
    assert prog.training_eligible == 3
    for ep in session.episodes():
        assert ep.training_eligible is True
        assert ep.quality_grade == QUALITY_GRADE_GOLD
        assert "drift_minor" not in ep.qc_flags and "drift_moderate" not in ep.qc_flags


def test_c2_unbroken_hold_at_0p8n_z2_for_15_frames_with_repeated_pulses_emits_only_one_event(tmp_path: Path):
    """C2: Holding unbroken at 0.80 N, z=2 for 15+ frames must NOT classify as drift or bypass
    _awaiting_full_release; repeated pulses during one continuous hold emit strictly 1 event."""
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    ctrl, session, _sink, t = _setup_controller(tmp_path, fingers=fingers)

    for _ in range(10):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT

    # Initial short contact pulse (12 frames ~ 0.12 s -> quality_too_short rejected), then
    # unbroken hold at 0.80 N, z=2 for 20 frames
    for _ in range(12):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.52 for f in fingers}, hot_lsb=6, n_hot=4), now=t)
        t += DT
    for _ in range(20):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.80 for f in fingers}, hot_lsb=2, n_hot=10), now=t)
        t += DT

    assert session.progress().rejected == 1
    assert ctrl._awaiting_full_release is True
    assert ctrl._drift_fingers == ()
    assert ctrl.instruction_key == "release_bread"

    # 3 more pulses inside the same unbroken 0.80 N, z=2 hold -> MUST remain strictly 1 event!
    for _ in range(3):
        for _ in range(12):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.55 for f in fingers}, hot_lsb=6, n_hot=4), now=t)
            t += DT
        for _ in range(20):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.80 for f in fingers}, hot_lsb=2, n_hot=10), now=t)
            t += DT

    assert session.progress().rejected == 1
    assert len(session.episodes()) == 1
    assert ctrl._awaiting_full_release is True

    # Full release to 0.01 N clears the lock; next real pinch records cleanly as training-eligible!
    for _ in range(20):
        ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl._awaiting_full_release is False

    t = _do_pinch(ctrl, fingers, t, peak_fz=2.4)
    assert session.progress().accepted == 1
    assert session.progress().training_eligible == 1
    assert session.progress().rejected == 1


def test_d1_post_release_creep_0p75_to_1p5n_clears_lock_and_saves_later_pinches(tmp_path: Path):
    """D1 regression: Post-release creep at 0.75, 0.90, 1.00, and 1.50 N (no canonical contact,
    below severe 2.50 N threshold) must clear the full-release lock, record drift, and save all
    subsequent pinches; severe >= 2.50 N stays locked."""
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    for creep_n in (0.75, 0.90, 1.00, 1.50):
        sub = tmp_path / f"creep_{int(round(creep_n * 100))}"
        ctrl, session, _sink, t = _setup_controller(sub, fingers=fingers)
        # Clean pinch #1, then release creeps to creep_n with no canonical contact (0 hot taxels)
        creep_fz = {f: (creep_n if f == "Ring-Tip" else 0.02) for f in fingers}
        for _ in range(10):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 0.01 for f in fingers}), now=t)
            t += DT
        for _ in range(35):
            ctrl.process_frame(_mk_frame(t, fingers, {f: 2.5 for f in fingers}, hot_lsb=12, n_hot=10), now=t)
            t += DT
        # Rest stationary at creep_n for ~0.85 s (exceeds default stationary_release_timeout_s=0.60 s)
        for _ in range(78):
            ctrl.process_frame(_mk_frame(t, fingers, creep_fz), now=t)
            t += DT
        ctrl.tick(t + 0.1)
        t += 0.12
        assert session.progress().saved == 1, f"creep={creep_n}: first pinch not saved"
        assert ctrl._awaiting_full_release is False, f"creep={creep_n}: full-release lock stuck!"
        assert ctrl.phase == WorkerPhase.READY, f"creep={creep_n}: phase stuck in {ctrl.phase}"
        assert ctrl._drift is True, f"creep={creep_n}: creep must be recorded as drift"

        # 3 more real pinches returning to creep_fz -> ALL 3 MUST SAVE (total 4)
        for peak in (2.0, 2.3, 2.6):
            for _ in range(35):
                ctrl.process_frame(
                    _mk_frame(t, fingers, {f: peak for f in fingers}, hot_lsb=12, n_hot=10),
                    now=t,
                )
                t += DT
            for _ in range(25):
                ctrl.process_frame(_mk_frame(t, fingers, creep_fz), now=t)
                t += DT
            ctrl.tick(t + 0.1)
            t += 0.12
        prog = session.progress()
        assert prog.saved == 4, f"creep={creep_n}: expected 4 saved, got {prog.saved}"
        assert prog.accepted == 4, f"creep={creep_n}: expected 4 accepted, got {prog.accepted}"

    # Severe post-release baseline (>= 2.50 N) must STAY locked and prompt release_bread
    ctrl_sev, _sess_sev, _sink_sev, ts = _setup_controller(tmp_path / "creep_severe", fingers=fingers)
    for _ in range(10):
        ctrl_sev.process_frame(_mk_frame(ts, fingers, {f: 0.01 for f in fingers}), now=ts)
        ts += DT
    for _ in range(35):
        ctrl_sev.process_frame(_mk_frame(ts, fingers, {f: 3.0 for f in fingers}, hot_lsb=12, n_hot=10), now=ts)
        ts += DT
    for _ in range(90):
        ctrl_sev.process_frame(
            _mk_frame(ts, fingers, {f: (2.60 if f == "Ring-Tip" else 0.02) for f in fingers}),
            now=ts,
        )
        ts += DT
    assert ctrl_sev._awaiting_full_release is True
    assert ctrl_sev.instruction_key == "release_bread"


def test_c3_zero_stuck_dead_channel_on_4f_glove_blocked_and_not_training_eligible(tmp_path: Path):
    """C3: A truly dead/zero-stuck fingertip channel that has NEVER responded in probe or session
    frames while peers load must be blocked as hardware_fault/zero_stuck and NEVER training_eligible."""
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_hotfix")
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="glove_win_02", site_id="bakery_jkt", run_qc=True)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8)
    mon = SensorHealthMonitor(fingers, config=SensorHealthConfig(steady_window_frames=8))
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
        episode_sink=sink,
        enforce_pre_shift_gate=False,
    )
    ctrl.on_glove_connected(fingers, now=0.01)
    t = 0.05
    # Calibration + pre-contact frames where Ring-Tip NEVER responds (exact 0.0 from t=0)
    for _ in range(15):
        fz_map = {f: (0.0 if f == "Ring-Tip" else 0.01) for f in fingers}
        ctrl.process_frame(_mk_frame(t, fingers, fz_map), now=t)
        t += DT
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.calibration_status == "ready"
    ctrl.handle_scan(BATCH_QR, now=t)
    ctrl.tick(t + 0.2)
    t += 0.25
    assert ctrl.phase == WorkerPhase.READY

    # Pre-contact unloaded frames where Ring-Tip is still dead (exact 0)
    for _ in range(10):
        fz_map = {f: (0.0 if f == "Ring-Tip" else 0.01) for f in fingers}
        ctrl.process_frame(_mk_frame(t, fingers, fz_map), now=t)
        t += DT
    # Active 4-finger pinch where 3 fingers load to 2.2 N while Ring-Tip stays exact (0,0,0) for 35 frames
    for _ in range(35):
        fz_map = {f: (0.0 if f == "Ring-Tip" else 2.2) for f in fingers}
        tx_map = {f: (_pts(0, 0) if f == "Ring-Tip" else _pts(12, 10)) for f in fingers}
        ctrl.process_frame(_mk_frame(t, fingers, fz_map, per_finger_taxels=tx_map), now=t)
        t += DT
    for _ in range(18):
        fz_map = {f: (0.0 if f == "Ring-Tip" else 0.01) for f in fingers}
        ctrl.process_frame(_mk_frame(t, fingers, fz_map), now=t)
        t += DT
    ctrl.tick(t + 0.2)

    prog = session.progress()
    assert prog.accepted == 0
    assert prog.rejected == 1
    assert prog.training_eligible == 0
    ep = session.episodes()[-1]
    assert ep.training_eligible is False
    assert ep.quality_grade == QUALITY_GRADE_BLOCKED
    assert "hardware_fault" in ep.qc_flags
    assert "zero_stuck" in ep.qc_flags
    assert sink.last_saved_meta is not None
    assert sink.last_saved_meta["training_eligible"] is False
    assert sink.last_saved_meta["excluded_from_training"] is True


def test_c3_idle_working_finger_at_exact_zero_after_tare_is_flagged_not_blocked(tmp_path: Path):
    """D2/C3 regression: A working fingertip that already responded in probe frames or earlier in
    the session reading exact 0.0 during a 2-of-4 or 3-of-4 pinch (e.g. after hardware zero-tare,
    or field fixture white_bread_stale_4f.npz after soft_bun_fresh_4f.npz) must be flagged as an
    idle finger, NOT blocked as hardware_fault / zero_stuck / failed_sensor_communication."""
    import numpy as np

    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS

    # Part 1: Synthetic 2-finger pinch on a 4-finger glove after normal probe/calibration
    # with idle Middle-Tip & Ring-Tip at exact (0.0, 0.0, 0.0)
    ctrl, session, sink, t = _setup_controller(tmp_path / "synth_2of4", fingers=fingers)
    for _ in range(12):
        ctrl.process_frame(
            _mk_frame(t, fingers, {"Thumb-Tip": 0.0, "Index-Tip": 0.0, "Middle-Tip": 0.0, "Ring-Tip": 0.0}),
            now=t,
        )
        t += DT
    for _ in range(35):
        fz_map = {"Thumb-Tip": 2.2, "Index-Tip": 2.1, "Middle-Tip": 0.0, "Ring-Tip": 0.0}
        tx_map = {
            "Thumb-Tip": _pts(12, 10),
            "Index-Tip": _pts(12, 10),
            "Middle-Tip": _pts(0, 0),
            "Ring-Tip": _pts(0, 0),
        }
        ctrl.process_frame(_mk_frame(t, fingers, fz_map, per_finger_taxels=tx_map), now=t)
        t += DT
    for _ in range(18):
        ctrl.process_frame(
            _mk_frame(t, fingers, {"Thumb-Tip": 0.0, "Index-Tip": 0.0, "Middle-Tip": 0.0, "Ring-Tip": 0.0}),
            now=t,
        )
        t += DT
    ctrl.tick(t + 0.2)

    prog = session.progress()
    assert prog.saved == 1
    assert prog.accepted == 1
    assert prog.rejected == 0
    assert prog.training_eligible == 1
    ep = session.episodes()[-1]
    assert ep.quality_grade == QUALITY_GRADE_GOLD
    assert ep.training_eligible is True
    assert "idle_finger" in ep.qc_flags
    assert "hardware_fault" not in ep.qc_flags
    assert "zero_stuck" not in ep.qc_flags
    assert sink.last_saved_meta is not None
    assert "failed_sensor_communication" not in (sink.last_saved_meta.get("data_quality_status", {}).get("reason_codes") or ())

    # Part 2: Field fixtures soft_bun_fresh_4f.npz (Thumb active) -> white_bread_stale_4f.npz (Thumb exact 0.0)
    # Use exact-zero calibration & NO probe frames so ONLY soft_bun_fresh_4f.npz proves Thumb-Tip is alive!
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "recorded_tactile"
    soft_bun = fixtures_dir / "soft_bun_fresh_4f.npz"
    white_stale = fixtures_dir / "white_bread_stale_4f.npz"
    assert soft_bun.is_file() and white_stale.is_file()

    session2 = BatchCollectionSession(tmp_path / "field_replay" / "batch", worker_id="op_hotfix")
    sink2 = WorkerDatasetSink(tmp_path / "field_replay" / "shift", device_id="glove_win_01", site_id="bakery_jkt", run_qc=True)
    ctrl2 = WorkerModeController(
        session2,
        lang="id",
        calibration=SafeCalibrationManager(min_samples=5, min_duration_s=0.05, drift_window_samples=8),
        sensor_health=SensorHealthMonitor(fingers, config=SensorHealthConfig(steady_window_frames=8)),
        quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05, pre_contact_buffer_frames=10),
        episode_sink=sink2,
        enforce_pre_shift_gate=False,
    )
    ctrl2.on_glove_connected(fingers, now=0.01)
    t2 = 0.05
    for _ in range(10):
        ctrl2.process_frame(_mk_frame(t2, fingers, {f: 0.0 for f in fingers}), now=t2)
        t2 += DT
    ctrl2.tick(t2 + 0.2)
    t2 += 0.25
    assert ctrl2.calibration_status == "ready"
    ctrl2.handle_scan(BATCH_QR, now=t2)
    ctrl2.tick(t2 + 0.2)
    t2 += 0.25
    for npz_path in (soft_bun, white_stale):
        d = np.load(npz_path, allow_pickle=True)
        ts_arr = np.asarray(d["timestamps_s"], dtype=np.float64)
        wr_arr = np.asarray(d["resultant_wrench"], dtype=np.float64)
        tx_arr = np.asarray(d["tactile_taxels"], dtype=np.int32)
        base_t = t2
        for i in range(len(ts_arr)):
            dt_i = float(ts_arr[i] - ts_arr[0]) if len(ts_arr) > 0 else i * DT
            t_cur = base_t + dt_i
            forces = {
                fingers[fi]: (float(wr_arr[i, fi, 0]), float(wr_arr[i, fi, 1]), float(wr_arr[i, fi, 2]))
                for fi in range(len(fingers))
            }
            dist = {
                fingers[fi]: [(int(p[0]), int(p[1]), int(p[2])) for p in tx_arr[i, fi]]
                for fi in range(len(fingers))
            }
            ctrl2.process_frame(HardwareFrameSample(timestamp_s=t_cur, forces_n=forces, distributed_lsb=dist), now=t_cur)
            t2 = t_cur + DT
        # Clean unloaded release gap between recordings
        for _ in range(25):
            ctrl2.process_frame(_mk_frame(t2, fingers, {f: 0.0 for f in fingers}), now=t2)
            t2 += DT
        ctrl2.tick(t2 + 0.2)
        t2 += 0.25

    prog2 = session2.progress()
    assert prog2.saved == 2
    assert prog2.accepted == 2
    assert prog2.rejected == 0
    ep_white = session2.episodes()[-1]
    assert ep_white.quality_grade != QUALITY_GRADE_BLOCKED
    assert "idle_finger" in ep_white.qc_flags
    assert "hardware_fault" not in ep_white.qc_flags
    assert "zero_stuck" not in ep_white.qc_flags
    assert sink2.last_saved_meta is not None
    dq_reasons = tuple(sink2.last_saved_meta.get("data_quality_status", {}).get("reason_codes") or ())
    assert "failed_sensor_communication" not in dq_reasons

