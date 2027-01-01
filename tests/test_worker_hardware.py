"""Regression tests for automatic PaXini glove detection & safe calibration (Section 9)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from paxini_grip.transport import PortInfo
from paxini_grip.worker_hardware import (
    PROMPT_KEYS,
    BoardDiscoveryInfo,
    CalibrationState,
    GloveConnectionSupervisor,
    HardwareAutoDetector,
    HardwareFrameSample,
    SafeCalibrationManager,
    detect_zero_stuck_sensors,
    discover_candidate_ports,
    evaluate_frame_sensor_health,
    get_prompt,
    load_hardware_state,
)


def _make_frame(
    t_s: float,
    fz_by_finger: Dict[str, float],
    *,
    n_taxels: int = 85,
    taxel_z: int = 0,
    fx: float = 0.0,
    fy: float = 0.0,
    custom_taxels: Dict[str, List[Tuple[int, int, int]]] | None = None,
) -> HardwareFrameSample:
    forces = {name: (fx, fy, float(fz)) for name, fz in fz_by_finger.items()}
    dist = {}
    for name in fz_by_finger:
        if custom_taxels and name in custom_taxels:
            dist[name] = list(custom_taxels[name])
        else:
            dist[name] = [(0, 0, taxel_z)] * n_taxels
    return HardwareFrameSample(timestamp_s=t_s, forces_n=forces, distributed_lsb=dist)


def _make_board_prober(
    boards_by_port: Dict[str, Tuple[BoardDiscoveryInfo, List[HardwareFrameSample]]]
):
    def _probe(port_info: PortInfo, *, is_paxini_usb: bool, baudrate: int, probe_duration_s: float):
        if port_info.device not in boards_by_port:
            raise RuntimeError(f"No response on {port_info.device}")
        return boards_by_port[port_info.device]

    return _probe


def test_canonical_plain_language_prompts_and_i18n_override():
    expected = {
        "connect_glove": "Please connect your glove.",
        "glove_connected": "Glove connected.",
        "hold_hand_open": "Hold your hand open and keep still.",
        "calibration_complete": "Calibration complete.",
        "pinch_bread": "Please gently pinch the bread.",
        "release_bread": "Please release the bread.",
        "sample_recorded": "Sample recorded successfully.",
        "try_again": "Please try again.",
    }
    for key, text in expected.items():
        assert PROMPT_KEYS[key] == text
        assert get_prompt(key) == text

    assert get_prompt("connect_glove", overrides={"connect_glove": "请连接手套。"}) == "请连接手套。"


def test_port_discovery_filters_non_paxini_and_prioritizes_vid_pid():
    ports = [
        PortInfo("/dev/cu.Bluetooth-Incoming-Port", "Bluetooth-Incoming-Port", "n/a"),
        PortInfo("/dev/cu.debug-console", "Debug Console", "n/a"),
        PortInfo("/dev/cu.usbserial-0001", "Generic USB Serial", "USB VID:PID=1A86:7523"),
        PortInfo("/dev/cu.usbmodem2101", "Paxini__Adapter", "USB VID:PID=28E9:018A"),
    ]
    found = discover_candidate_ports(port_lister=lambda: ports)
    assert [p.device for p, _ in found] == ["/dev/cu.usbmodem2101", "/dev/cu.usbserial-0001"]
    assert found[0][1] is True
    assert found[1][1] is False


def test_auto_discovery_missing_hardware():
    det = HardwareAutoDetector(port_lister=lambda: [])
    res = det.discover()
    assert res.connected is False
    assert res.config is None
    assert res.prompt_key == "connect_glove"
    assert res.prompt_text == "Please connect your glove."


def test_auto_discovery_2finger_and_4finger_gen4_and_rate_bounds():
    p1 = PortInfo("/dev/cu.usbmodem101", "Paxini__Adapter", "USB VID:PID=28E9:018A")
    p2 = PortInfo("/dev/cu.usbmodem102", "Paxini__Adapter", "USB VID:PID=28E9:018A")

    b1 = BoardDiscoveryInfo(
        port=p1.device,
        description=p1.description,
        hwid=p1.hwid,
        firmware="ADAPTER_FW02.40",
        active_modules=("Thumb-Tip", "Index-Tip"),
        point_counts={"Thumb-Tip": 85, "Index-Tip": 85},
        measured_rate_hz=91.2,
        comms_ok=True,
        is_paxini_usb=True,
    )
    b2 = BoardDiscoveryInfo(
        port=p2.device,
        description=p2.description,
        hwid=p2.hwid,
        firmware="ADAPTER_FW02.40",
        active_modules=("Middle-Tip", "Ring-Tip"),
        point_counts={"Middle-Tip": 85, "Ring-Tip": 85},
        measured_rate_hz=90.4,
        comms_ok=True,
        is_paxini_usb=True,
    )
    f1 = [_make_frame(0.0, {"Thumb-Tip": 0.05, "Index-Tip": 0.04})]
    f2 = [_make_frame(0.0, {"Middle-Tip": 0.03, "Ring-Tip": 0.02})]

    # 2-finger pinch (170 taxels)
    det_2f = HardwareAutoDetector(
        port_lister=lambda: [p1],
        board_prober=_make_board_prober({p1.device: (b1, f1)}),
    )
    res_2f = det_2f.discover()
    assert res_2f.healthy is True
    assert res_2f.config is not None
    assert res_2f.config.glove_mode == "2finger_pinch"
    assert res_2f.config.total_taxels == 170
    assert res_2f.rate_within_bounds is True
    assert res_2f.prompt_text == "Glove connected."

    # 4-finger full glove (340 taxels)
    det_4f = HardwareAutoDetector(
        port_lister=lambda: [p1, p2],
        board_prober=_make_board_prober({p1.device: (b1, f1), p2.device: (b2, f2)}),
    )
    res_4f = det_4f.discover()
    assert res_4f.healthy is True
    assert res_4f.config is not None
    assert res_4f.config.glove_mode == "4finger_340"
    assert res_4f.config.total_taxels == 340
    assert len(res_4f.available_fingers) == 4

    # Out-of-tolerance sampling rate (e.g. degraded 20 Hz bus)
    b1_slow = BoardDiscoveryInfo(
        port=p1.device,
        description=p1.description,
        hwid=p1.hwid,
        firmware="ADAPTER_FW02.40",
        active_modules=("Thumb-Tip", "Index-Tip"),
        point_counts={"Thumb-Tip": 85, "Index-Tip": 85},
        measured_rate_hz=20.0,
        comms_ok=True,
        is_paxini_usb=True,
    )
    det_slow = HardwareAutoDetector(
        port_lister=lambda: [p1],
        board_prober=_make_board_prober({p1.device: (b1_slow, f1)}),
    )
    res_slow = det_slow.discover()
    assert res_slow.connected is True
    assert res_slow.rate_within_bounds is False
    assert res_slow.healthy is False
    assert res_slow.prompt_key == "sampling_rate_warning"


def test_calibration_happy_path_and_raw_measurement_preservation():
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        glove_config_id="gen4_2finger_pinch_170",
        ports=("/dev/cu.usbmodem101",),
        min_samples=10,
        min_duration_s=0.4,
    )
    assert mgr.state == CalibrationState.DISCONNECTED
    assert mgr.current_prompt == "Please connect your glove."

    o_conn = mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))
    assert o_conn.state == CalibrationState.CONNECTED
    assert o_conn.prompt_text == "Glove connected."

    open_frame = _make_frame(0.0, {"Thumb-Tip": 0.12, "Index-Tip": 0.08}, taxel_z=1)
    o_start = mgr.start_calibration(current_frame=open_frame)
    assert o_start.accepted is True
    assert o_start.state == CalibrationState.CALIBRATING
    assert o_start.prompt_text == "Hold your hand open and keep still."

    outcome = None
    for i in range(12):
        fr = _make_frame(
            i * 0.05,
            {"Thumb-Tip": 0.12 + 0.01 * (i % 2), "Index-Tip": 0.08 + 0.01 * (i % 2)},
            taxel_z=1,
        )
        outcome = mgr.feed_calibration_sample(fr)
        if outcome.completed:
            break

    assert outcome is not None and outcome.completed is True
    assert outcome.state == CalibrationState.CALIBRATED
    assert outcome.prompt_text == "Calibration complete."
    assert outcome.calibration is not None
    assert outcome.calibration.calibration_id.startswith("cal_")
    assert outcome.calibration.is_valid is True

    # Verify guided pinch prompts
    assert mgr.prompt_pinch_bread().prompt_text == "Please gently pinch the bread."
    assert mgr.prompt_release_bread().prompt_text == "Please release the bread."
    assert mgr.mark_sample_recorded().prompt_text == "Sample recorded successfully."

    # Verify raw measurement preservation (never mutated or overwritten!)
    pinch_frame = _make_frame(
        2.0,
        {"Thumb-Tip": 2.42, "Index-Tip": 2.18},
        taxel_z=6,
        fx=0.35,
        fy=-0.20,
    )
    raw_snapshot_before = copy.deepcopy(pinch_frame)
    reading = mgr.apply(pinch_frame)

    # Original input frame untouched
    assert pinch_frame.forces_n == raw_snapshot_before.forces_n
    assert pinch_frame.distributed_lsb == raw_snapshot_before.distributed_lsb

    # Raw measurements preserved verbatim in output alongside calibrated values & metadata
    assert reading.raw_forces_n["Thumb-Tip"] == pytest.approx((0.35, -0.20, 2.42))
    assert reading.raw_distributed_lsb["Thumb-Tip"][0] == (0, 0, 6)
    assert reading.calibrated_forces_n["Thumb-Tip"][2] == pytest.approx(2.30, abs=0.02)
    assert reading.calibrated_distributed_lsb["Thumb-Tip"][0] == (0, 0, 5)
    assert reading.calibration_id == outcome.calibration.calibration_id
    assert reading.drift_detected is False


def test_hard_invariant_refuses_calibration_under_pressure():
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=8,
        min_duration_s=0.2,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))

    # First establish a known-good calibration at rest
    mgr.start_calibration(_make_frame(0.0, {"Thumb-Tip": 0.05, "Index-Tip": 0.05}, taxel_z=0))
    for i in range(10):
        res = mgr.feed_calibration_sample(_make_frame(i * 0.04, {"Thumb-Tip": 0.05, "Index-Tip": 0.05}, taxel_z=0))
        if res.completed:
            break
    assert mgr.active_calibration is not None
    original_cal_id = mgr.active_calibration.calibration_id
    original_baseline = dict(mgr.active_calibration.baseline_forces_n)

    # Case 1: Refusal at start_calibration() when worker is squeezing bread
    loaded_frame = _make_frame(1.0, {"Thumb-Tip": 1.80, "Index-Tip": 1.65}, taxel_z=8)
    start_refusal = mgr.start_calibration(current_frame=loaded_frame)
    assert start_refusal.accepted is False
    assert start_refusal.refused_under_pressure is True
    assert start_refusal.state == CalibrationState.RELEASE_BREAD
    assert start_refusal.prompt_text == "Please release the bread."
    assert start_refusal.guidance_key == "pressure_detected_release"
    # Prior calibration MUST remain completely untouched!
    assert mgr.active_calibration.calibration_id == original_cal_id
    assert mgr.active_calibration.baseline_forces_n == original_baseline

    # Case 2: Refusal mid-calibration if worker starts pressing bread during open-hand hold
    assert mgr.start_calibration(_make_frame(2.0, {"Thumb-Tip": 0.05, "Index-Tip": 0.05})).accepted is True
    mgr.feed_calibration_sample(_make_frame(2.05, {"Thumb-Tip": 0.05, "Index-Tip": 0.05}))
    mid_refusal = mgr.feed_calibration_sample(_make_frame(2.10, {"Thumb-Tip": 0.95, "Index-Tip": 0.05}, taxel_z=5))
    assert mid_refusal.accepted is False
    assert mid_refusal.refused_under_pressure is True
    assert mid_refusal.state == CalibrationState.RELEASE_BREAD
    assert mid_refusal.prompt_text == "Please release the bread."
    assert mgr.active_calibration.calibration_id == original_cal_id


def test_invalid_calibration_motion_missing_finger_and_malfunctioning_sensors():
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=8,
        min_duration_s=0.25,
        max_fz_ptp_n=0.18,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))

    # 1. Excessive motion during tare (stays below load threshold, but fluctuates > 0.18 N)
    mgr.start_calibration(_make_frame(0.0, {"Thumb-Tip": 0.05, "Index-Tip": 0.05}))
    motion_res = None
    for i in range(10):
        fz_val = 0.02 if i % 2 == 0 else 0.30
        motion_res = mgr.feed_calibration_sample(_make_frame(i * 0.04, {"Thumb-Tip": fz_val, "Index-Tip": 0.05}))
        if motion_res.state != CalibrationState.CALIBRATING:
            break
    assert motion_res is not None
    assert motion_res.accepted is False
    assert motion_res.state == CalibrationState.ERROR_RETRY
    assert motion_res.prompt_text == "Please try again."
    assert motion_res.guidance_key == "hand_moved_retry"
    assert mgr.active_calibration is None

    # 2. Missing finger detection
    mgr.start_calibration()
    miss_res = mgr.feed_calibration_sample(_make_frame(1.0, {"Thumb-Tip": 0.04}))
    assert miss_res.accepted is False
    assert miss_res.guidance_key == "missing_finger"

    # 3. Saturated / NaN / empty-taxel sensor detection
    sat_health = evaluate_frame_sensor_health(
        _make_frame(1.0, {"Thumb-Tip": 25.5, "Index-Tip": float("nan")}),
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        expected_taxels=85,
    )
    assert sat_health["Thumb-Tip"].issue == "saturated"
    assert sat_health["Index-Tip"].issue == "nan_or_inf"

    # 4. Zero-stuck channel during active multi-finger pinch
    active_frames = [
        _make_frame(
            i * 0.01,
            {"Thumb-Tip": 2.4, "Index-Tip": 0.0},
            custom_taxels={"Thumb-Tip": [(0, 0, 7)] * 85, "Index-Tip": [(0, 0, 0)] * 85},
        )
        for i in range(15)
    ]
    stuck = detect_zero_stuck_sensors(active_frames, expected_fingers=("Thumb-Tip", "Index-Tip"))
    assert stuck["Thumb-Tip"].ok is True
    assert stuck["Index-Tip"].ok is False
    assert stuck["Index-Tip"].issue == "zero_stuck"


def test_baseline_drift_detection_guides_safe_recalibration_without_silent_mutation():
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=6,
        min_duration_s=0.15,
        drift_threshold_n=0.22,
        drift_window_samples=8,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))
    mgr.start_calibration()
    for i in range(8):
        mgr.feed_calibration_sample(_make_frame(i * 0.03, {"Thumb-Tip": 0.04, "Index-Tip": 0.04}))
    assert mgr.active_calibration is not None
    orig_base = dict(mgr.active_calibration.baseline_forces_n)

    # Simulate slow thermal drift on Thumb-Tip (+0.32 N steady unloaded offset, taxels=0)
    last_reading = None
    for i in range(10):
        fr = _make_frame(
            5.0 + i * 0.05,
            {"Thumb-Tip": 0.34, "Index-Tip": 0.04},
            taxel_z=0,
        )
        last_reading = mgr.apply(fr, in_contact=False)

    assert last_reading is not None
    assert last_reading.drift_detected is True
    assert "Thumb-Tip" in last_reading.drift_fingers
    assert last_reading.recalibration_recommended is True
    assert last_reading.guidance_prompt_key == "baseline_drift"
    # Baseline offset was NOT silently mutated!
    assert mgr.active_calibration.baseline_forces_n == orig_base
    assert mgr.active_calibration.drift_flags["Thumb-Tip"] is True


def test_cable_disconnect_auto_reconnect_and_application_restart_recovery(tmp_path: Path):
    state_path = tmp_path / "state" / "hardware_state.json"
    p1 = PortInfo("/dev/cu.usbmodem101", "Paxini__Adapter", "USB VID:PID=28E9:018A")
    b1 = BoardDiscoveryInfo(
        port=p1.device,
        description=p1.description,
        hwid=p1.hwid,
        firmware="ADAPTER_FW02.40",
        active_modules=("Thumb-Tip", "Index-Tip"),
        point_counts={"Thumb-Tip": 85, "Index-Tip": 85},
        measured_rate_hz=91.0,
        comms_ok=True,
        is_paxini_usb=True,
    )
    f1 = [_make_frame(0.0, {"Thumb-Tip": 0.06, "Index-Tip": 0.05})]

    # Toggleable connection state for disconnect -> reconnect simulation
    plug_state = {"connected_after": 1, "calls": 0}

    def dynamic_ports():
        plug_state["calls"] += 1
        return [p1] if plug_state["calls"] >= plug_state["connected_after"] else []

    det = HardwareAutoDetector(
        port_lister=dynamic_ports,
        board_prober=_make_board_prober({p1.device: (b1, f1)}),
    )
    cal = SafeCalibrationManager(min_samples=6, min_duration_s=0.15)
    sup = GloveConnectionSupervisor(det, cal, state_path=state_path, sleep_fn=lambda _: None)

    # Initial launch connects & requests calibration
    st1 = sup.connect_or_recover()
    assert st1.connected is True
    assert st1.needs_calibration is True

    # Complete open-hand calibration and persist
    cal.start_calibration()
    for i in range(8):
        cal.feed_calibration_sample(_make_frame(i * 0.03, {"Thumb-Tip": 0.06, "Index-Tip": 0.05}))
    assert cal.active_calibration is not None
    saved_cal_id = cal.active_calibration.calibration_id
    sup.save_active_state()
    assert load_hardware_state(state_path) is not None

    # Simulate temporary cable unplug (fails 2 polls, reconnects on 3rd attempt)
    plug_state["calls"] = 0
    plug_state["connected_after"] = 3
    rec = sup.handle_disconnect_and_reconnect(
        max_attempts=5,
        resting_frame=_make_frame(10.0, {"Thumb-Tip": 0.07, "Index-Tip": 0.05}),
    )
    assert rec.connected is True
    assert rec.reconnected is True
    assert rec.attempts == 3
    assert rec.restored_calibration is True
    assert rec.calibration is not None and rec.calibration.calibration_id == saved_cal_id

    # Simulate full application restart (brand-new supervisor + calibration manager reading state_path)
    plug_state["calls"] = 0
    plug_state["connected_after"] = 1
    cal_restart = SafeCalibrationManager(min_samples=6, min_duration_s=0.15)
    sup_restart = GloveConnectionSupervisor(det, cal_restart, state_path=state_path, sleep_fn=lambda _: None)
    st_restart = sup_restart.connect_or_recover(
        resting_frame=_make_frame(20.0, {"Thumb-Tip": 0.08, "Index-Tip": 0.06})
    )
    assert st_restart.connected is True
    assert st_restart.restored_calibration is True
    assert st_restart.needs_calibration is False
    assert cal_restart.active_calibration is not None
    assert cal_restart.active_calibration.calibration_id == saved_cal_id

    # Restart under pressure MUST NOT blindly trust/restore calibration silently!
    cal_restart_loaded = SafeCalibrationManager(min_samples=6, min_duration_s=0.15)
    sup_restart_loaded = GloveConnectionSupervisor(det, cal_restart_loaded, state_path=state_path, sleep_fn=lambda _: None)
    st_loaded = sup_restart_loaded.connect_or_recover(
        resting_frame=_make_frame(30.0, {"Thumb-Tip": 2.10, "Index-Tip": 0.06}, taxel_z=7)
    )
    assert st_loaded.connected is True
    assert st_loaded.restored_calibration is False
    assert st_loaded.needs_calibration is True


def test_baseline_drift_detected_when_unloaded_resting_force_reaches_1_5_n():
    """Regression: drift monitoring must not go blind once abs(fz) >= 1.5 N."""
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=6,
        min_duration_s=0.15,
        drift_threshold_n=0.22,
        drift_window_samples=8,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))
    mgr.start_calibration()
    for i in range(8):
        mgr.feed_calibration_sample(_make_frame(i * 0.03, {"Thumb-Tip": 0.04, "Index-Tip": 0.04}))
    assert mgr.active_calibration is not None

    last_reading = None
    for i in range(10):
        fr = _make_frame(
            5.0 + i * 0.05,
            {"Thumb-Tip": 1.60, "Index-Tip": 0.04},
            taxel_z=0,
        )
        last_reading = mgr.apply(fr, in_contact=False)

    assert last_reading is not None
    assert last_reading.drift_detected is True
    assert "Thumb-Tip" in last_reading.drift_fingers


def test_clear_calibration_resets_baseline_and_drift_state():
    """clear_calibration() clears stale software tare and drift flags without weakening drift detection."""
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=6,
        min_duration_s=0.15,
        drift_threshold_n=0.22,
        drift_window_samples=8,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))
    mgr.start_calibration()
    for i in range(8):
        mgr.feed_calibration_sample(_make_frame(i * 0.03, {"Thumb-Tip": 0.12, "Index-Tip": 0.08}))
    assert mgr.active_calibration is not None

    # Trigger drift >= 1.5 N before clearing.
    for i in range(10):
        r = mgr.apply(
            _make_frame(5.0 + i * 0.05, {"Thumb-Tip": 1.60, "Index-Tip": 0.08}, taxel_z=0),
            in_contact=False,
        )
    assert r.drift_detected is True

    mgr.clear_calibration()
    assert mgr.active_calibration is None
    uncal = mgr.apply(_make_frame(10.0, {"Thumb-Tip": 0.02, "Index-Tip": 0.02}, taxel_z=0))
    assert uncal.calibration_id is None
    assert uncal.drift_detected is False
    assert uncal.drift_fingers == ()
    assert uncal.calibrated_forces_n["Thumb-Tip"][2] == pytest.approx(0.02)


def test_can_recalibrate_reports_saturation_fault_before_load_pressure():
    """Saturated or missing sensors must report sensor_fault_check/missing_finger, while healthy load still refuses."""
    mgr = SafeCalibrationManager(
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        min_samples=6,
        min_duration_s=0.15,
    )
    mgr.on_connected(fingers=("Thumb-Tip", "Index-Tip"))

    # Saturated fingertip (25.5 N) -> sensor_fault_check (NOT pressure_detected_release)
    sat_frame = _make_frame(1.0, {"Thumb-Tip": 25.5, "Index-Tip": 0.02}, taxel_z=255)
    allowed, _reason, key = mgr.can_recalibrate(sat_frame)
    assert allowed is False
    assert key == "sensor_fault_check"

    # Missing fingertip even while peer has pressure -> missing_finger
    miss_frame = _make_frame(2.0, {"Thumb-Tip": 1.2}, taxel_z=4)
    allowed, _reason, key = mgr.can_recalibrate(miss_frame)
    assert allowed is False
    assert key == "missing_finger"

    # Healthy sensors under resting load (0.6 N > 0.35 N) -> strict pressure_detected_release
    load_frame = _make_frame(3.0, {"Thumb-Tip": 0.6, "Index-Tip": 0.02}, taxel_z=0)
    allowed, _reason, key = mgr.can_recalibrate(load_frame)
    assert allowed is False
    assert key == "pressure_detected_release"
