"""WS-C Additional Scope tests:
1. Pre-shift four-sensor named health gate in Worker Mode (all 4 allow, missing Index-Tip refuse,
   missing Ring-Tip refuse, silent/zero-stuck refuse, bilingual EN/ID refusal text, unchanged 91 Hz).
2. Separate non-bread negative-class collection namespace (`negative|table`, `negative|laptop`,
   `negative|mouse_pad`, `negative|sponge`, `negative|fabric`, `negative|air_pinch`,
   `negative|finger_on_finger`) strictly isolated from bread physical_specimen_id & counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask, ProductIdentity
from paxini_grip.i18n import t as tr
from paxini_grip.negative_collection import (
    KNOWN_NEGATIVE_LABELS,
    NegativeCollectionError,
    NegativeCollectionSession,
    assert_not_bread_specimen_id,
    is_negative_label,
    is_negative_recording_id,
    validate_negative_label,
)
from paxini_grip.rerun_ui import (
    format_worker_instruction_markdown,
    format_worker_status_markdown,
    render_worker_banner,
)
from paxini_grip.sensor_health import (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    SensorHealthLevel,
    evaluate_pre_shift_sensor_gate,
)
from paxini_grip.specimen_identity import (
    HierarchicalCollectionStateMachine,
    SpecimenIdentity,
    SpecimenIdentityError,
    parse_physical_bag_id,
)
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import (
    WorkerDatasetSink,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
)


def _pts(lsb: int = 1, n_hot: int = 4, n: int = 85) -> list[tuple[int, int, int]]:
    return [(0, 0, lsb)] * n_hot + [(0, 0, 0)] * (n - n_hot)


# ---------------------------------------------------------------------------
# 1. Pre-Shift Four-Sensor Named Health Gate
# ---------------------------------------------------------------------------


def test_pre_shift_gate_allows_when_all_four_expected_named_sensors_respond():
    expected = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    frames = [
        HardwareFrameSample(
            timestamp_s=0.01 * i,
            forces_n={name: (0.0, 0.0, 0.02) for name in expected},
            distributed_lsb={name: _pts(1, 2) for name in expected},
        )
        for i in range(3)
    ]
    gate = evaluate_pre_shift_sensor_gate(expected, expected_fingers=expected, probe_frames=frames)
    assert gate.passed is True
    assert gate.missing_fingers == ()
    assert gate.silent_or_zero_fingers == ()
    assert gate.unresponsive_fingers == ()


def test_pre_shift_gate_refuses_missing_index_tip_even_with_four_sensors_present():
    """Matches glove_win_01 Dec 28 bug: 4 fingers present (Thumb/Middle/Ring/Little), NO Index-Tip."""
    discovered = ("Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    gate = evaluate_pre_shift_sensor_gate(
        discovered, expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    )
    assert gate.passed is False
    assert gate.missing_fingers == ("Index-Tip",)
    assert gate.unresponsive_fingers == ("Index-Tip",)
    # Bilingual English + Bahasa Indonesia messages must both explicitly name Index-Tip
    assert "Index-Tip" in gate.message_en
    assert "Recording blocked" in gate.message_en
    assert "Index-Tip" in gate.message_id
    assert "Rekaman diblokir" in gate.message_id


def test_pre_shift_gate_refuses_missing_ring_tip_three_sensor_glove():
    """Matches glove_win_02 61-shift bug: 3 fingers (Index/Middle/Little), NO Ring-Tip."""
    discovered = ("Index-Tip", "Middle-Tip", "Little-Tip")
    gate = evaluate_pre_shift_sensor_gate(
        discovered, expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    )
    assert gate.passed is False
    assert gate.missing_fingers == ("Ring-Tip",)
    assert gate.unresponsive_fingers == ("Ring-Tip",)
    assert "Ring-Tip" in gate.message_en
    assert "Ring-Tip" in gate.message_id


def test_pre_shift_gate_refuses_silent_or_zero_stuck_expected_sensor():
    """All 4 names appear, but Ring-Tip is stuck at exact zero while peers respond -> REFUSE."""
    expected = DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    zero_pts = [(0, 0, 0)] * 85
    frames = [
        HardwareFrameSample(
            timestamp_s=0.01 * i,
            forces_n={
                "Index-Tip": (0.0, 0.0, 0.05),
                "Middle-Tip": (0.0, 0.0, 0.04),
                "Ring-Tip": (0.0, 0.0, 0.0),
                "Little-Tip": (0.0, 0.0, 0.03),
            },
            distributed_lsb={
                "Index-Tip": _pts(1, 2),
                "Middle-Tip": _pts(1, 2),
                "Ring-Tip": zero_pts,
                "Little-Tip": _pts(1, 2),
            },
        )
        for i in range(4)
    ]
    gate = evaluate_pre_shift_sensor_gate(expected, expected_fingers=expected, probe_frames=frames)
    assert gate.passed is False
    assert gate.missing_fingers == ()
    assert gate.silent_or_zero_fingers == ("Ring-Tip",)
    assert "Ring-Tip" in gate.message_en and "Ring-Tip" in gate.message_id


@pytest.mark.parametrize("lang", ["en", "id"])
def test_worker_controller_blocks_recording_and_renders_bilingual_refusal_on_missing_sensor(
    tmp_path: Path, lang: str
):
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_gate")
    hierarchy = HierarchicalCollectionStateMachine(tmp_path / "hier", worker_id="op_gate")
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="dev_gate", run_qc=True)
    ctrl = WorkerModeController(
        session,
        lang=lang,
        episode_sink=sink,
        hierarchy=hierarchy,
        expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    )
    ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-GATE|COND=verified_fresh|TARGET=10", now=0.0)
    ctrl.select_physical_bag("toko01-BKG01-L01-P01", now=0.0)

    # Connect a 3-sensor glove missing Ring-Tip (glove_win_02 failure mode)
    ctrl.on_glove_connected(("Index-Tip", "Middle-Tip", "Little-Tip"), now=0.1)
    assert ctrl.pre_shift_blocked is True
    assert ctrl.pre_shift_gate is not None and ctrl.pre_shift_gate.missing_fingers == ("Ring-Tip",)
    assert ctrl.phase == WorkerPhase.DISCONNECTED
    assert ctrl.sensor_health_status == SensorHealthLevel.FAULT.value

    # Feed pinch frames — MUST NOT calibrate or record!
    t = 0.2
    for fz in [0.01] * 10 + [1.5] * 15 + [0.01] * 10:
        out = ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={"Index-Tip": (0.0, 0.0, fz), "Middle-Tip": (0.0, 0.0, fz), "Little-Tip": (0.0, 0.0, fz)},
                distributed_lsb={"Index-Tip": _pts(10, 8), "Middle-Tip": _pts(10, 8), "Little-Tip": _pts(10, 8)},
            ),
            now=t,
        )
        assert out is None
        t += 0.03
    assert sink.last_saved_meta is None
    assert session.progress().accepted == 0

    # Verify Rerun HUD instruction, status, and banner clearly name Ring-Tip in EN and ID
    snap = ctrl.hud_snapshot()
    instr_md = format_worker_instruction_markdown(snap)
    status_md = format_worker_status_markdown(snap)
    assert "Ring-Tip" in instr_md
    assert tr("pre_shift_sensor_blocked", lang, sensors="Ring-Tip") in instr_md
    assert tr("pre_shift_sensor_blocked_detail", lang, sensors="Ring-Tip") in instr_md
    assert ("Sensor fault" if lang == "en" else "Sensor bermasalah") in status_md
    assert render_worker_banner(snap).shape == (230, 1600, 3)


def test_run_worker_mode_pre_shift_gate_refuses_3_sensors_and_allows_all_4_unchanged(
    tmp_path: Path, monkeypatch
):
    """End-to-end through run_worker_mode:
    - 3-sensor glove (missing Ring-Tip) is REFUSED with zero recordings.
    - 4-sensor glove (all expected named sensors present) PASSES and records full raw 91 Hz 4-finger NPZ unchanged.
    """
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh
    import paxini_grip.worker_mode as wm
    from paxini_grip.worker_lifecycle import WorkerPaths

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    def _run_case(case_name: str, finger_names: tuple[str, ...]):
        zero_pts = [(0, 0, 0)] * 85
        idle_pts = _pts(1, 2)
        hot_pts = _pts(12, 10)
        scripted = []
        for _ in range(35):
            scripted.append(
                ({f: (0.0, 0.0, 0.01) for f in finger_names}, {f: idle_pts for f in finger_names})
            )
        for _ in range(25):
            scripted.append(
                ({f: (0.0, 0.0, 0.01) for f in finger_names}, {f: zero_pts for f in finger_names})
            )
        for fz in (0.7, 1.4, 2.2, 2.6, 2.5, 2.4, 2.2, 1.8, 1.2, 0.7, 0.45):
            scripted.append(
                ({f: (0.05, 0.0, fz) for f in finger_names}, {f: hot_pts for f in finger_names})
            )
        for _ in range(15):
            scripted.append(
                ({f: (0.0, 0.0, 0.01) for f in finger_names}, {f: zero_pts for f in finger_names})
            )

        class _FakeWorker:
            port = "/dev/fake_4f"
            firmware = "ADAPTER_FW02.40"
            error = None

            def __init__(self) -> None:
                self._seq = 0

            def snapshot(self):
                idx = min(self._seq, len(scripted) - 1)
                forces, dist = scripted[idx]
                if self._seq < len(scripted):
                    self._seq += 1
                return (self._seq, forces, dist)

            def snapshot_faults(self):
                return ()

            def close(self) -> None:
                pass

        fw = _FakeWorker()
        orig_init = wm.WorkerModeController.__init__
        ctrls = []

        def _cap_init(self, *a, **kw):
            orig_init(self, *a, **kw)
            self.calibration.min_samples = 5
            self.calibration.min_duration_s = 0.05
            self.cfg = WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05)
            ctrls.append(self)

        clk = {"t": 0.0}

        def _mono() -> float:
            clk["t"] += 0.03
            return clk["t"]

        monkeypatch.setattr(ui, "_connect_or_spawn_rerun", headless)
        monkeypatch.setattr(tm, "detect_paxini_ports", lambda: ["/dev/fake_4f"])
        monkeypatch.setattr(
            tm,
            "_open_boards",
            lambda ports, baud, cal: (
                [fw],
                [(f, f.lower().replace("-", "_")) for f in finger_names],
                {f: (fw, f) for f in finger_names},
                {f: 85 for f in finger_names},
            ),
        )
        monkeypatch.setattr(wh, "list_ports", lambda: [])
        monkeypatch.setattr(wm.WorkerModeController, "__init__", _cap_init)
        monkeypatch.setattr(wm.time, "monotonic", _mono)
        monkeypatch.setattr(wm.time, "sleep", lambda _s: None)

        home = tmp_path / case_name
        rc = wm.run_worker_mode(
            worker_home=home,
            no_sync=True,
            audio=False,
            controls=False,
            language_selector=False,
            lang="id",
            batch_qr="PROD=white_sandwich_bread|BATCH=B20261231-4F|COND=verified_fresh|TARGET=10",
            physical_bag_id="toko_4f-BKG01-L01-P01",
            duration=15.0,
        )
        assert rc == 0
        shifts = WorkerPaths.resolve(home).shifts_dir
        npzs = sorted(shifts.rglob("*.npz"))
        return ctrls[0], npzs

    # Case A: 3 sensors (missing Ring-Tip) -> BLOCKED, 0 recordings!
    ctrl_bad, npzs_bad = _run_case("missing_ring", ("Index-Tip", "Middle-Tip", "Little-Tip"))
    assert ctrl_bad.pre_shift_blocked is True
    assert ctrl_bad.pre_shift_gate.missing_fingers == ("Ring-Tip",)
    assert len(npzs_bad) == 0

    # Case B: All 4 expected named sensors present -> ALLOWED, raw 4-finger NPZ saved unchanged!
    ctrl_ok, npzs_ok = _run_case("all_four", DEFAULT_FOUR_SENSOR_GLOVE_FINGERS)
    assert ctrl_ok.pre_shift_blocked is False
    assert ctrl_ok.pre_shift_gate.passed is True
    assert len(npzs_ok) == 1
    with np.load(npzs_ok[0]) as d:
        assert d["tactile_taxels"].shape[1:] == (4, 85, 3)
        assert d["resultant_wrench"].shape[1:] == (4, 3)


# ---------------------------------------------------------------------------
# 2. Isolated Non-Bread Negative-Class Collection Support
# ---------------------------------------------------------------------------


def test_negative_label_namespace_and_bread_exclusion_guards():
    assert set(KNOWN_NEGATIVE_LABELS) >= {
        "negative|table",
        "negative|laptop",
        "negative|mouse_pad",
        "negative|sponge",
        "negative|fabric",
        "negative|air_pinch",
        "negative|finger_on_finger",
    }
    for lbl in KNOWN_NEGATIVE_LABELS:
        assert is_negative_label(lbl) is True
        assert validate_negative_label(lbl) == lbl

    # Bread terms inside negative| namespace MUST fail closed
    for bad in ("table", "negative|", "negative|bread", "negative|verified_fresh", "negative|baguette"):
        with pytest.raises(NegativeCollectionError):
            validate_negative_label(bad)

    # Negative labels CANNOT become a bread ProductIdentity or BatchTask
    with pytest.raises(ValueError, match="negative"):
        ProductIdentity.parse("negative|table")
    with pytest.raises(ValueError, match="negative"):
        BatchTask(batch_id="B01", product="negative|laptop", verified_condition="verified_fresh")

    # NEG-* IDs CANNOT be parsed as bread physical_specimen_id
    with pytest.raises(SpecimenIdentityError):
        parse_physical_bag_id("NEG-table-sess01-0001")
    with pytest.raises(SpecimenIdentityError):
        SpecimenIdentity.from_bag_id("NEG-table-sess01-0001", production_batch_id="B01")

    # Bread physical_specimen_id CANNOT be accepted as a negative recording ID
    with pytest.raises(NegativeCollectionError):
        assert_not_bread_specimen_id("toko01-BKG01-L01-P01")
    with pytest.raises(NegativeCollectionError):
        assert_not_bread_specimen_id("B20261231-01-S0001")


def test_negative_recording_cannot_get_bread_specimen_id_and_cannot_increment_bread_counts(tmp_path: Path):
    """Negative recordings are strictly isolated:
    - Refuses any bread physical_specimen_id.
    - Never increments bread BatchCollectionSession accepted count or HierarchicalCollectionStateMachine pieces/touches.
    - Never alters or relabels existing bread recordings.
    """
    fingers = DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    bread_session = BatchCollectionSession(tmp_path / "bread_batch", worker_id="op_neg")
    bread_hierarchy = HierarchicalCollectionStateMachine(tmp_path / "bread_hier", worker_id="op_neg")
    neg_session = NegativeCollectionSession(
        tmp_path / "neg_ctrl", session_id="sess_neg_01", operator_id="op_neg", glove_id="glove_win_01"
    )
    bread_sink = WorkerDatasetSink(tmp_path / "bread_shift", device_id="dev_01", run_qc=True)

    # Direct NegativeCollectionSession refuses bread physical_specimen_id!
    with pytest.raises(NegativeCollectionError):
        neg_session.record_negative("negative|table", physical_specimen_id="toko01-BKG01-L01-P01")
    with pytest.raises(NegativeCollectionError):
        neg_session.record_negative("negative|laptop", physical_specimen_id="B20261231-01-S0001")

    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
    ctrl = WorkerModeController(
        bread_session,
        lang="id",
        calibration=cal,
        quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
        episode_sink=bread_sink,
        hierarchy=bread_hierarchy,
        expected_fingers=fingers,
        negative_session=neg_session,
    )
    ctrl.on_glove_connected(fingers, now=0.0)

    # Calibrate
    t = 0.02
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={f: (0.0, 0.0, 0.01) for f in fingers},
                distributed_lsb={f: [(0, 0, 0)] * 85 for f in fingers},
            ),
            now=t,
        )
        t += 0.02
    ctrl.tick(t + 0.1)
    t += 0.12

    # Active bread batch + physical specimen
    ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-BREAD|COND=verified_fresh|TARGET=20", now=t)
    ctrl.select_physical_bag("toko_jkt-BKG01-L01-P01", now=t)
    ctrl.tick(t + 0.1)
    t += 0.12

    def _pinch(start_t: float, scale: float) -> float:
        cur_t = start_t
        for fz in [x * scale for x in (0.7, 1.3, 2.0, 2.5, 2.6, 2.4, 2.1, 1.6, 1.0, 0.5)] + [0.01] * 10:
            pts = _pts(int(round(10 * scale)), 10) if fz >= 0.4 else [(0, 0, 0)] * 85
            ctrl.process_frame(
                HardwareFrameSample(
                    timestamp_s=cur_t,
                    forces_n={f: (0.05, 0.0, fz) for f in fingers},
                    distributed_lsb={f: pts for f in fingers},
                ),
                now=cur_t,
            )
            cur_t += 0.03
        ctrl.tick(cur_t + 0.1)
        return cur_t + 0.12

    # Record 1 real bread pinch first
    t = _pinch(t, 1.0)
    assert bread_session.progress().accepted == 1
    assert bread_hierarchy.summary()["total_accepted_touches"] == 1
    assert bread_sink.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG01-L01-P01"
    bread_meta_before = dict(bread_sink.last_saved_meta)

    # Switch into isolated negative-class mode and record 3 different non-bread surfaces
    for idx, neg_lbl in enumerate(("negative|table", "negative|mouse_pad", "negative|finger_on_finger"), start=1):
        ctrl.start_negative_collection(neg_lbl)
        t = _pinch(t, 1.05 + 0.1 * idx)
    ctrl.stop_negative_collection()

    # Bread counts, bread physical_specimen_id, and existing bread recording are 100% UNCHANGED!
    assert bread_session.progress().accepted == 1
    assert bread_hierarchy.summary()["total_accepted_touches"] == 1
    assert bread_hierarchy.active_identity().physical_specimen_id == "toko_jkt-BKG01-L01-P01"
    assert bread_hierarchy.active_identity().pinch_index == 2  # next bread pinch is still 2!
    assert bread_sink.last_saved_meta == bread_meta_before

    # Negative session captured all 3 under NEG-* IDs with physical_specimen_id=None
    assert neg_session.total_recordings == 3
    assert neg_session.counts_by_label() == {
        "negative|table": 1,
        "negative|mouse_pad": 1,
        "negative|finger_on_finger": 1,
    }
    for rec in neg_session.recordings():
        assert is_negative_recording_id(rec.negative_recording_id)
        d = rec.to_dict()
        assert d["is_bread"] is False and d["is_negative_control"] is True
        assert d["physical_specimen_id"] is None
        assert d["product_identity"] is None and d["verified_condition"] is None
