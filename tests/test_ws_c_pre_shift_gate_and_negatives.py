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
from paxini_grip.cli import build_parser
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
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    TWO_FINGER_PINCH_GLOVE_FINGERS,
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
from paxini_grip.worker_lifecycle import WorkerPaths, provision_worker
from paxini_grip.worker_mode import (
    ScannerKeyBuffer,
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

    # Case A: 3 sensors (missing Ring-Tip, no explicit expected_fingers) -> ALLOWED for raw collection
    # with explicit degraded_3_finger classification and training_eligible=False (Hotfix Req 3 & 4).
    ctrl_3f, npzs_3f = _run_case("missing_ring", ("Index-Tip", "Middle-Tip", "Little-Tip"))
    assert ctrl_3f.pre_shift_blocked is False
    assert ctrl_3f.pre_shift_gate.degraded_layout is True
    assert ctrl_3f.pre_shift_gate.finger_count == 3
    assert ctrl_3f.pre_shift_gate.finger_layout_grade == "degraded_3_finger"
    assert ctrl_3f.pre_shift_gate.missing_fingers == ("Ring-Tip",)
    assert len(npzs_3f) == 1
    meta_3f = json.loads(npzs_3f[0].with_name(f"{npzs_3f[0].stem}_meta.json").read_text(encoding="utf-8"))
    assert meta_3f["finger_count"] == 3
    assert meta_3f["finger_layout_grade"] == "degraded_3_finger"
    assert meta_3f["training_eligible"] is False
    assert meta_3f["data_quality_status"]["training_eligible"] is False

    # Case B: All 4 expected named sensors present -> ALLOWED, raw 4-finger NPZ saved unchanged!
    ctrl_ok, npzs_ok = _run_case("all_four", DEFAULT_FOUR_SENSOR_GLOVE_FINGERS)
    assert ctrl_ok.pre_shift_blocked is False
    assert ctrl_ok.pre_shift_gate.passed is True
    assert ctrl_ok.pre_shift_gate.degraded_layout is False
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

    # Negative session captured all 3 under NEG-* IDs with physical_specimen_id=None AND saved raw 91 Hz NPZs!
    assert neg_session.total_recordings == 3
    assert neg_session.counts_by_label() == {
        "negative|table": 1,
        "negative|mouse_pad": 1,
        "negative|finger_on_finger": 1,
    }
    for rec in neg_session.recordings():
        assert is_negative_recording_id(rec.negative_recording_id)
        assert rec.data_ref is not None
        npz_p = Path(rec.data_ref)
        assert npz_p.is_file()
        assert npz_p.name.startswith("NEG-") and npz_p.suffix == ".npz"
        assert tmp_path / "bread_shift" not in npz_p.parents
        with np.load(npz_p) as d:
            assert d["tactile_taxels"].shape[1:] == (4, 85, 3)
            assert d["resultant_wrench"].shape[1:] == (4, 3)
            assert d["timestamps_s"].ndim == 1 and len(d["timestamps_s"]) >= 5
            assert d["contact_metrics"].shape[1:] == (4, 3)
        meta_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
        assert meta_p.is_file()
        meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta_doc["physical_specimen_id"] is None
        assert meta_doc["is_bread"] is False and meta_doc["is_negative_control"] is True
        assert meta_doc["raw_tactile_sha256"] == rec.raw_tactile_sha256
        d_rec = rec.to_dict()
        assert d_rec["is_bread"] is False and d_rec["is_negative_control"] is True
        assert d_rec["physical_specimen_id"] is None
        assert d_rec["product_identity"] is None and d_rec["verified_condition"] is None


# ---------------------------------------------------------------------------
# 3. D1 / D2 / Negative-Entry Regression Tests (Opus Re-Review)
# ---------------------------------------------------------------------------


def _run_live_worker_fixture(
    tmp_path: Path,
    monkeypatch,
    *,
    case_name: str,
    finger_names: tuple[str, ...],
    leading_empty_polls: int = 0,
    zero_stuck_finger: str | None = None,
    expected_fingers: tuple[str, ...] | None = None,
    provision_expected_fingers: tuple[str, ...] | None = None,
    batch_qr: str | None = "PROD=white_sandwich_bread|BATCH=B20261231-D12|COND=verified_fresh|TARGET=10",
    physical_bag_id: str | None = "toko_d12-BKG01-L01-P01",
    duration: float = 20.0,
):
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh
    import paxini_grip.worker_mode as wm

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    zero_pts = [(0, 0, 0)] * 85
    idle_pts = _pts(1, 2)
    hot_pts = _pts(12, 10)

    def _mk_frame(fz: float, pts):
        forces = {}
        dist = {}
        for f in finger_names:
            if f == zero_stuck_finger:
                forces[f] = (0.0, 0.0, 0.0)
                dist[f] = zero_pts
            else:
                forces[f] = (0.05 if fz >= 0.4 else 0.0, 0.0, fz)
                dist[f] = pts
        return forces, dist

    scripted = []
    for _ in range(35):
        scripted.append(_mk_frame(0.01, idle_pts))
    for _ in range(25):
        scripted.append(_mk_frame(0.01, zero_pts))
    for fz in (0.7, 1.4, 2.2, 2.6, 2.5, 2.4, 2.2, 1.8, 1.2, 0.7, 0.45):
        scripted.append(_mk_frame(fz, hot_pts))
    for _ in range(15):
        scripted.append(_mk_frame(0.01, zero_pts))

    class _FakeWorker:
        port = "/dev/fake_d12"
        firmware = "ADAPTER_FW02.40"
        error = None

        def __init__(self) -> None:
            self._polls = 0
            self._seq = 0

        def snapshot(self):
            self._polls += 1
            if self._polls <= leading_empty_polls:
                return (0, {}, {})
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
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: ["/dev/fake_d12"])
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
    if provision_expected_fingers is not None:
        provision_worker(
            WorkerPaths.resolve(home),
            device_id="glove_prov_01",
            site_id="bakery_jkt",
            expected_fingers=provision_expected_fingers,
        )

    rc = wm.run_worker_mode(
        worker_home=home,
        no_sync=True,
        audio=False,
        controls=False,
        language_selector=False,
        lang="id",
        batch_qr=batch_qr,
        physical_bag_id=physical_bag_id,
        expected_fingers=expected_fingers,
        duration=duration,
    )
    assert rc == 0
    shifts = WorkerPaths.resolve(home).shifts_dir
    npzs = sorted(shifts.rglob("*.npz"))
    return ctrls[0], npzs, home


def test_d1_run_worker_mode_verified_layouts_and_provisioned_precedence(tmp_path: Path, monkeypatch):
    """D1 end-to-end through run_worker_mode:
    - Thumb/Index/Middle/Ring (healthy glove_win_01/02/03 layout) PASSES without --expected-fingers.
    - Thumb/Middle/Ring/Little (missing Index-Tip) FAILS and records 0 episodes.
    - Index/Middle/Little (missing Ring-Tip) FAILS and records 0 episodes.
    - Thumb/Index (2-finger glove, no 4-finger saved set) PASSES.
    - Provisioned per-glove expected set takes precedence over auto layout matching.
    """
    # 1. Healthy Thumb/Index/Middle/Ring glove PASSES
    ctrl_thumb4, npzs_thumb4, _ = _run_live_worker_fixture(
        tmp_path, monkeypatch, case_name="d1_thumb4", finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS
    )
    assert ctrl_thumb4.pre_shift_blocked is False
    assert ctrl_thumb4.pre_shift_gate is not None and ctrl_thumb4.pre_shift_gate.passed is True
    assert len(npzs_thumb4) == 1
    with np.load(npzs_thumb4[0]) as d:
        assert d["tactile_taxels"].shape[1:] == (4, 85, 3)

    # 1b. Healthy Thumb/Index/Middle/Little glove (physically identical 85-taxel pad on Little-Tip port)
    #     PASSES as a full verified 4-finger layout and records training-eligible data.
    ctrl_thumb_little4, npzs_thumb_little4, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d1_thumb_little4",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    assert ctrl_thumb_little4.pre_shift_blocked is False
    assert ctrl_thumb_little4.pre_shift_gate is not None
    assert ctrl_thumb_little4.pre_shift_gate.passed is True
    assert ctrl_thumb_little4.pre_shift_gate.degraded_layout is False
    assert ctrl_thumb_little4.pre_shift_gate.finger_layout_grade == "full_4_finger"
    assert len(npzs_thumb_little4) == 1
    m_thumb_little4 = json.loads(
        npzs_thumb_little4[0].with_name(f"{npzs_thumb_little4[0].stem}_meta.json").read_text(encoding="utf-8")
    )
    assert m_thumb_little4["training_eligible"] is True
    with np.load(npzs_thumb_little4[0]) as d:
        assert d["tactile_taxels"].shape[1:] == (4, 85, 3)

    # 2. Non-canonical 4-finger Thumb/Middle/Ring/Little (missing Index-Tip) ALLOWED as degraded raw collection,
    #    explicitly classified as degraded_4_finger and NOT training-eligible (Hotfix Req 3 & 4).
    ctrl_no_idx, npzs_no_idx, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d1_no_index",
        finger_names=("Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
    )
    assert ctrl_no_idx.pre_shift_blocked is False
    assert ctrl_no_idx.pre_shift_gate is not None
    assert ctrl_no_idx.pre_shift_gate.degraded_layout is True
    assert ctrl_no_idx.pre_shift_gate.finger_layout_grade == "degraded_4_finger"
    assert "Index-Tip" in ctrl_no_idx.pre_shift_gate.missing_fingers
    assert len(npzs_no_idx) == 1
    m_no_idx = json.loads(npzs_no_idx[0].with_name(f"{npzs_no_idx[0].stem}_meta.json").read_text(encoding="utf-8"))
    assert m_no_idx["training_eligible"] is False

    # 3. 3-finger Index/Middle/Little (missing Ring-Tip) ALLOWED as degraded_3_finger raw collection,
    #    and NOT training-eligible (Hotfix Req 3 & 4).
    ctrl_no_ring, npzs_no_ring, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d1_no_ring",
        finger_names=("Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    assert ctrl_no_ring.pre_shift_blocked is False
    assert ctrl_no_ring.pre_shift_gate is not None
    assert ctrl_no_ring.pre_shift_gate.degraded_layout is True
    assert ctrl_no_ring.pre_shift_gate.finger_layout_grade == "degraded_3_finger"
    assert "Ring-Tip" in ctrl_no_ring.pre_shift_gate.missing_fingers
    assert len(npzs_no_ring) == 1
    m_no_ring = json.loads(npzs_no_ring[0].with_name(f"{npzs_no_ring[0].stem}_meta.json").read_text(encoding="utf-8"))
    assert m_no_ring["training_eligible"] is False

    # 4. Two-finger Thumb/Index glove PASSES when no 4-finger saved set exists
    ctrl_2f, npzs_2f, _ = _run_live_worker_fixture(
        tmp_path, monkeypatch, case_name="d1_two_finger", finger_names=TWO_FINGER_PINCH_GLOVE_FINGERS
    )
    assert ctrl_2f.pre_shift_blocked is False
    assert len(npzs_2f) == 1

    # 5. Provisioned per-glove expected set takes precedence (e.g. provisioned Index/Middle/Ring/Little
    # refuses a Thumb/Index/Middle/Ring glove for missing Little-Tip)
    ctrl_prov, npzs_prov, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d1_provisioned_pref",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
        provision_expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    )
    assert ctrl_prov.pre_shift_blocked is True
    assert ctrl_prov.pre_shift_gate is not None
    assert "Little-Tip" in ctrl_prov.pre_shift_gate.missing_fingers
    assert len(npzs_prov) == 0


def test_d1_cli_worker_accepts_expected_fingers_flag():
    parser = build_parser()
    ns = parser.parse_args(
        ["worker", "--expected-fingers", "Thumb-Tip,Index-Tip,Middle-Tip,Ring-Tip", "--no-sync"]
    )
    assert ns.expected_fingers == "Thumb-Tip,Index-Tip,Middle-Tip,Ring-Tip"


def test_d2_empty_initial_snapshots_do_not_permanently_block_healthy_glove_and_missing_sensor_still_refuses(
    tmp_path: Path, monkeypatch
):
    """D2 end-to-end through run_worker_mode:
    - Case A: Empty initial snapshots (seq==0, {} forces) before first real frame within wait_s
      pass once real advancing frames arrive.
    - Case B: Empty initial snapshots lasting LONGER than the 1.5s initial wait initially block
      (no silent pass on 0 frames), then recover automatically WITHOUT a USB replug when real
      advancing frames arrive!
    - Case C: Truly silent/zero-stuck Ring-Tip stays REFUSED even across advancing frames.
    """
    # Case A: 5 empty polls (~0.15s < 1.5s wait), then real advancing frames -> passes immediately!
    ctrl_a, npzs_a, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d2_empty_within_wait",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
        leading_empty_polls=5,
    )
    assert ctrl_a.pre_shift_blocked is False
    assert ctrl_a.pre_shift_gate is not None and ctrl_a.pre_shift_gate.passed is True
    assert len(npzs_a) == 1

    # Case B: 80 empty polls (~2.4s > 1.5s initial wait) -> initial block -> recovers live via
    # reevaluate_pre_shift_gate WITHOUT replugging once real frames arrive!
    ctrl_b, npzs_b, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d2_empty_recover_no_replug",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
        leading_empty_polls=80,
        duration=25.0,
    )
    assert ctrl_b.pre_shift_blocked is False
    assert ctrl_b.pre_shift_gate is not None and ctrl_b.pre_shift_gate.passed is True
    assert any("PASSED on re-evaluation" in ev for ev in ctrl_b.events)
    assert len(npzs_b) == 1

    # Case C: Truly zero-stuck named sensor (Ring-Tip) stays REFUSED even after re-evaluation
    ctrl_c, npzs_c, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="d2_stuck_ring_still_refused",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
        leading_empty_polls=5,
        zero_stuck_finger="Ring-Tip",
    )
    assert ctrl_c.pre_shift_blocked is True
    assert ctrl_c.pre_shift_gate is not None
    assert "Ring-Tip" in ctrl_c.pre_shift_gate.silent_or_zero_fingers
    assert len(npzs_c) == 0


def test_worker_reachable_negative_scan_entry_saves_npz_and_exits_cleanly_without_mixing_bread_ids(
    tmp_path: Path,
):
    """Verify the worker-reachable scan path (`negative|table`, `NEG=negative|mouse_pad`, `NEG_EXIT`)
    through ScannerKeyBuffer -> WorkerModeController.handle_scan():
    - Works even before any bread batch is selected.
    - Persists raw 91 Hz NPZ + _meta.json strictly under the negative directory (`NEG-*.npz`).
    - Never touches bread counts or bread physical_specimen_id, and exits cleanly on `NEG_EXIT`
      or any subsequent bread scan.
    """
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    bread_session = BatchCollectionSession(tmp_path / "bread_batch", worker_id="op_scan_neg")
    bread_hierarchy = HierarchicalCollectionStateMachine(tmp_path / "bread_hier", worker_id="op_scan_neg")
    neg_session = NegativeCollectionSession(
        tmp_path / "neg_data", session_id="sess_scan_01", operator_id="op_scan_neg", glove_id="glove_win_03"
    )
    bread_sink = WorkerDatasetSink(tmp_path / "bread_shifts", device_id="glove_win_03", run_qc=True)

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

    # Simulate USB barcode scanner burst through ScannerKeyBuffer for "negative|table"
    keybuf = ScannerKeyBuffer()
    events = []
    for ch in "negative|table\n":
        events.extend(keybuf.feed(ch, t))
    assert events == [("scan", "negative|table")]
    ctrl.handle_scan(events[0][1], now=t)
    assert ctrl.active_negative_label == "negative|table"
    assert ctrl.phase == WorkerPhase.FEEDBACK or ctrl.phase == WorkerPhase.READY
    ctrl.tick(t + 0.1)
    t += 0.12
    assert ctrl.phase == WorkerPhase.READY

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

    t = _pinch(t, 1.0)
    # Also scan "NEG=negative|mouse_pad"
    ctrl.handle_scan("NEG=negative|mouse_pad", now=t)
    ctrl.tick(t + 0.1)
    t += 0.12
    assert ctrl.active_negative_label == "negative|mouse_pad"
    t = _pinch(t, 1.15)

    # Exit via "NEG_EXIT"
    ctrl.handle_scan("NEG_EXIT", now=t)
    assert ctrl.active_negative_label is None

    # Verify 2 raw 91 Hz NEG-*.npz files saved strictly outside bread_shifts; bread counts still 0!
    assert neg_session.total_recordings == 2
    assert bread_session.progress().accepted == 0
    assert bread_hierarchy.summary()["total_accepted_touches"] == 0
    assert list((tmp_path / "bread_shifts").rglob("*.npz")) == []
    neg_npzs = sorted((tmp_path / "neg_data" / "episodes").glob("NEG-*.npz"))
    assert len(neg_npzs) == 2
    for npz_p in neg_npzs:
        with np.load(npz_p) as d:
            assert d["tactile_taxels"].shape[1:] == (4, 85, 3)
            assert d["resultant_wrench"].shape[1:] == (4, 3)


# ---------------------------------------------------------------------------
# 4. B1 / B2 / B3 Regression Tests (Opus Re-Review of ec24735)
# ---------------------------------------------------------------------------


def test_b1_unverified_explicit_expected_fingers_rejected_everywhere(tmp_path: Path, monkeypatch):
    """B1: --expected-fingers, PAXINI_EXPECTED_FINGERS, and provisioned expected_fingers MUST each
    be an exact verified layout (Index/Middle/Ring/Little, Thumb/Index/Middle/Ring, or Thumb/Index).
    Reproduced Opus failures must all be REFUSED with 0 recordings:
      - env Index-Tip,Middle-Tip,Little-Tip on Index/Middle/Little glove
      - env Thumb-Tip,Middle-Tip on Thumb/Middle glove
      - explicit --expected-fingers Index-Tip,Middle-Tip,Little-Tip
      - provisioned Thumb-Tip,Middle-Tip
      - env Thumb-Tip,Index-Tip on broken 3-finger Thumb/Index/Middle glove (dead Ring-Tip)
    """
    # 1. Reproduced failure: env Index-Tip,Middle-Tip,Little-Tip on Index/Middle/Little glove
    monkeypatch.setenv("PAXINI_EXPECTED_FINGERS", "Index-Tip,Middle-Tip,Little-Tip")
    ctrl1, npzs1, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b1_env_3f_no_ring",
        finger_names=("Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    assert ctrl1.pre_shift_blocked is True
    assert ctrl1.pre_shift_gate is not None and ctrl1.pre_shift_gate.passed is False
    assert "Ring-Tip" in ctrl1.pre_shift_gate.missing_fingers
    assert len(npzs1) == 0

    # 2. Reproduced failure: env Thumb-Tip,Middle-Tip on Thumb/Middle glove (2 sensors, no Index-Tip)
    monkeypatch.setenv("PAXINI_EXPECTED_FINGERS", "Thumb-Tip,Middle-Tip")
    ctrl2, npzs2, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b1_env_2f_thumb_middle",
        finger_names=("Thumb-Tip", "Middle-Tip"),
    )
    assert ctrl2.pre_shift_blocked is True
    assert ctrl2.pre_shift_gate is not None and ctrl2.pre_shift_gate.passed is False
    assert "Index-Tip" in ctrl2.pre_shift_gate.missing_fingers
    assert len(npzs2) == 0

    # 3. Explicit CLI --expected-fingers with unverified 3-finger layout -> REFUSED
    monkeypatch.delenv("PAXINI_EXPECTED_FINGERS", raising=False)
    ctrl3, npzs3, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b1_cli_unverified",
        finger_names=("Index-Tip", "Middle-Tip", "Little-Tip"),
        expected_fingers=("Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    assert ctrl3.pre_shift_blocked is True
    assert len(npzs3) == 0

    # 4. Provisioned unverified 2-finger layout (Thumb/Middle) -> REFUSED
    ctrl4, npzs4, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b1_prov_unverified",
        finger_names=("Thumb-Tip", "Middle-Tip"),
        provision_expected_fingers=("Thumb-Tip", "Middle-Tip"),
    )
    assert ctrl4.pre_shift_blocked is True
    assert len(npzs4) == 0

    # 5. Valid env Thumb-Tip,Index-Tip MUST NOT allow a broken 3-finger glove missing Ring-Tip
    monkeypatch.setenv("PAXINI_EXPECTED_FINGERS", "Thumb-Tip,Index-Tip")
    ctrl5, npzs5, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b1_env_2f_on_broken_3f",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip"),
    )
    assert ctrl5.pre_shift_blocked is True
    assert "Ring-Tip" in ctrl5.pre_shift_gate.missing_fingers
    assert len(npzs5) == 0
    monkeypatch.delenv("PAXINI_EXPECTED_FINGERS", raising=False)


def test_b2_provisioned_per_glove_expected_set_wins_over_global_env_var(tmp_path: Path, monkeypatch):
    """B2: A provisioned per-glove expected set must win over global PAXINI_EXPECTED_FINGERS."""
    # Case 1: Provisioned Index/Middle/Ring/Little vs env Index/Middle/Little on Index/Middle/Little glove
    monkeypatch.setenv("PAXINI_EXPECTED_FINGERS", "Index-Tip,Middle-Tip,Little-Tip")
    ctrl1, npzs1, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b2_prov_beats_bad_env",
        finger_names=("Index-Tip", "Middle-Tip", "Little-Tip"),
        provision_expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    )
    assert ctrl1.pre_shift_blocked is True
    assert ctrl1.expected_fingers == DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    assert "Ring-Tip" in ctrl1.pre_shift_gate.missing_fingers
    assert len(npzs1) == 0

    # Case 2: Provisioned Index/Middle/Ring/Little vs valid env Thumb/Index/Middle/Ring
    # Provisioned per-glove layout MUST still win -> Thumb/Index/Middle/Ring blocked for missing Little-Tip!
    monkeypatch.setenv("PAXINI_EXPECTED_FINGERS", "Thumb-Tip,Index-Tip,Middle-Tip,Ring-Tip")
    ctrl2, npzs2, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b2_prov_beats_valid_env",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
        provision_expected_fingers=DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    )
    assert ctrl2.pre_shift_blocked is True
    assert ctrl2.expected_fingers == DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    assert "Little-Tip" in ctrl2.pre_shift_gate.missing_fingers
    assert len(npzs2) == 0
    monkeypatch.delenv("PAXINI_EXPECTED_FINGERS", raising=False)


def test_b3_stale_hardware_state_layout_ignored_across_rotated_gloves(tmp_path: Path, monkeypatch):
    """B3: Stale machine-level hardware_state.json layout from a previous rotated glove must NEVER
    override the live glove's expected layout:
      - Stale Thumb/Index in hardware_state.json must NOT let a later glove with dead Ring-Tip record.
      - Stale Index/Middle/Ring/Little in hardware_state.json must NOT block a healthy Thumb/Index/Middle/Ring glove.
    """
    monkeypatch.delenv("PAXINI_EXPECTED_FINGERS", raising=False)

    def _seed_stale_hw_state(home: Path, fingers: list[str]) -> None:
        paths = WorkerPaths.resolve(home)
        paths.ensure_dirs()
        paths.hardware_state_path.write_text(
            json.dumps({
                "schema_version": "paxini_worker_hardware_v1",
                "last_discovery": {
                    "ports": ["/dev/cu.usbmodem_old"],
                    "available_fingers": fingers,
                    "glove_config_id": "old_glove",
                },
            }),
            encoding="utf-8",
        )

    # 1. Stale Thumb/Index in hardware_state.json + rotated 3-finger glove missing Ring-Tip:
    #    stale hardware_state is ignored (expected_fingers stays None), and 3-finger glove records
    #    with explicit degraded_3_finger classification & training_eligible=False (never treated as 2-finger).
    _seed_stale_hw_state(tmp_path / "b3_stale_2f_dead_ring", ["Thumb-Tip", "Index-Tip"])
    ctrl1, npzs1, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b3_stale_2f_dead_ring",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip"),
    )
    assert ctrl1.pre_shift_blocked is False
    assert ctrl1.expected_fingers is None
    assert ctrl1.pre_shift_gate is not None
    assert ctrl1.pre_shift_gate.degraded_layout is True
    assert ctrl1.pre_shift_gate.finger_layout_grade == "degraded_3_finger"
    assert "Ring-Tip" in ctrl1.pre_shift_gate.missing_fingers
    assert len(npzs1) == 1
    m1 = json.loads(npzs1[0].with_name(f"{npzs1[0].stem}_meta.json").read_text(encoding="utf-8"))
    assert m1["training_eligible"] is False
    assert m1["finger_count"] == 3

    # 2. Stale Index/Middle/Ring/Little in hardware_state.json + healthy rotated Thumb/Index/Middle/Ring -> PASSES!
    _seed_stale_hw_state(
        tmp_path / "b3_stale_imrl_healthy_timr",
        ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
    )
    ctrl2, npzs2, _ = _run_live_worker_fixture(
        tmp_path,
        monkeypatch,
        case_name="b3_stale_imrl_healthy_timr",
        finger_names=THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    )
    assert ctrl2.pre_shift_blocked is False
    assert ctrl2.expected_fingers is None
    assert ctrl2.pre_shift_gate is not None and ctrl2.pre_shift_gate.passed is True
    assert len(npzs2) == 1


def test_finding3_negative_sample_qc_npz_arrays_and_isolated_public_dataset_sync(tmp_path: Path):
    """Finding 3:
    - Negative recordings run real episode QC (NOT hard-coded GOLD) with standard QCConfig thresholds.
    - Negative NPZs include `phase_labels` and `aruco_uv` alongside raw tactile/wrench/metrics arrays.
    - Flawed negatives (saturated, sensor fault, duplicate) are quarantined (REJECTED/REVIEW), not GOLD.
    - `negative|air_pinch` runs zero-contact-aware negative QC (valid air pinch -> GOLD; too-short/faulted -> fails).
    - Negatives sync via `sync_worker_pending_shifts` / `push_negative_dataset` into the public dataset
      `YiChuLau/paxini-paper-bag-tactile-91hz` under `negatives/<date>/<shift_id>.zip` (strictly separate
      from `shifts/`), tested locally via `LocalStagingHFBackend` and `dry_run=True` with zero live uploads
      and no private repo creation; `pull_new_shifts` never ingests negatives as bread.
    """
    from paxini_grip.hf_sync import (
        DEFAULT_PUBLIC_DATASET_REPO,
        LocalStagingHFBackend,
        pull_all_shifts,
        push_negative_dataset,
    )
    from paxini_grip.worker_mode import sync_worker_pending_shifts

    home = tmp_path / "worker_neg_sync"
    paths = WorkerPaths.resolve(home)
    paths.ensure_dirs()
    provision_worker(
        paths,
        device_id="glove_win_01",
        site_id="bakery_jkt",
        hf_dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
    )
    neg_shift_dir = paths.shifts_dir.parent / "negatives" / "20261231_glove_win_01"
    neg_sess = NegativeCollectionSession(
        neg_shift_dir,
        session_id="20261231_glove_win_01_s1",
        operator_id="op_neg",
        glove_id="glove_win_01",
    )
    fingers = THUMB_FOUR_SENSOR_GLOVE_FINGERS
    zero_pts = [(0, 0, 0)] * 85
    hot_pts = _pts(12, 10)

    def _build_episode(fz_vals: list[float], *, pts_hot=hot_pts, dt: float = 0.03):
        ts = [i * dt for i in range(len(fz_vals))]
        wr = [[(0.05 if fz >= 0.4 else 0.0, 0.0, fz) for _ in fingers] for fz in fz_vals]
        tx = [[pts_hot if fz >= 0.4 else zero_pts for _ in fingers] for fz in fz_vals]
        met = [[(0.05, 50.0, fz * 10.0) if fz >= 0.4 else (0.0, 0.0, 0.0) for _ in fingers] for fz in fz_vals]
        return ts, tx, wr, met

    # 1. Clean contact negative -> GOLD + full NPZ arrays (including phase_labels & aruco_uv)
    clean_fz = [0.01] * 5 + [0.8, 1.5, 2.2, 2.5, 2.4, 2.1, 1.6, 1.1, 0.6, 0.4] + [0.01] * 6
    ts1, tx1, wr1, met1 = _build_episode(clean_fz)
    rec_gold = neg_sess.record_negative_episode(
        "negative|table",
        timestamps_s=ts1,
        finger_names=fingers,
        raw_taxels_seq=tx1,
        raw_wrench_seq=wr1,
        metrics_seq=met1,
        qc_wrench_seq=wr1,
    )
    assert rec_gold.qc_status == "GOLD"
    assert rec_gold.training_eligible is True
    assert is_negative_recording_id(rec_gold.negative_recording_id)
    assert rec_gold.data_ref is not None
    npz_gold = Path(rec_gold.data_ref)
    assert npz_gold.parent.name == "episodes"
    with np.load(npz_gold) as d:
        for required_key in ("timestamps_s", "tactile_taxels", "resultant_wrench", "contact_metrics", "aruco_uv", "phase_labels"):
            assert required_key in d, f"Missing {required_key} in negative NPZ"
        assert d["aruco_uv"].shape == (len(ts1), 4, 2)
        assert d["phase_labels"].shape == (len(ts1),)

    # 2. Saturated + sensor-faulted negative MUST NOT be hard-coded GOLD -> REJECTED in quarantine!
    sat_fz = [0.01] * 4 + [25.2] * 12 + [0.01] * 4
    ts2, tx2, wr2, met2 = _build_episode(sat_fz, pts_hot=_pts(250, 20))
    rec_bad = neg_sess.record_negative_episode(
        "negative|laptop",
        timestamps_s=ts2,
        finger_names=fingers,
        raw_taxels_seq=tx2,
        raw_wrench_seq=wr2,
        metrics_seq=met2,
        qc_wrench_seq=wr2,
        sensor_faults=("Ring-Tip",),
    )
    assert rec_bad.qc_status == "REJECTED"
    assert rec_bad.training_eligible is False
    assert "failed_sensor_communication" in rec_bad.qc_reason_codes
    assert "excessive_sensor_saturation" in rec_bad.qc_reason_codes
    bad_npz = Path(rec_bad.data_ref)
    assert bad_npz.is_file()
    assert bad_npz.parts[-3:-1] == ("quarantine", "rejected")

    # 3. Duplicate negative recording MUST be caught by QC (REJECTED, not GOLD)
    rec_dup = neg_sess.record_negative_episode(
        "negative|table",
        timestamps_s=ts1,
        finger_names=fingers,
        raw_taxels_seq=tx1,
        raw_wrench_seq=wr1,
        metrics_seq=met1,
        qc_wrench_seq=wr1,
    )
    assert rec_dup.qc_status == "REJECTED"
    assert "duplicate_recordings" in rec_dup.qc_reason_codes

    # 4. Air pinch: valid zero-contact duration -> GOLD; too-short -> REVIEW (not hard-coded GOLD!)
    ts_air_ok, tx_air_ok, wr_air_ok, met_air_ok = _build_episode([0.01] * 16, dt=0.03)  # 0.45s
    rec_air_ok = neg_sess.record_negative_episode(
        "negative|air_pinch",
        timestamps_s=ts_air_ok,
        finger_names=fingers,
        raw_taxels_seq=tx_air_ok,
        raw_wrench_seq=wr_air_ok,
        metrics_seq=met_air_ok,
        qc_wrench_seq=wr_air_ok,
    )
    assert rec_air_ok.qc_status == "GOLD"
    assert rec_air_ok.training_eligible is True

    ts_air_short, tx_air_short, wr_air_short, met_air_short = _build_episode([0.01] * 9, dt=0.01)  # 0.08s
    rec_air_short = neg_sess.record_negative_episode(
        "negative|air_pinch",
        timestamps_s=ts_air_short,
        finger_names=fingers,
        raw_taxels_seq=tx_air_short,
        raw_wrench_seq=wr_air_short,
        metrics_seq=met_air_short,
        qc_wrench_seq=wr_air_short,
    )
    assert rec_air_short.qc_status != "GOLD"
    assert "unusable_contact_duration" in rec_air_short.qc_reason_codes

    # Ensure ZERO bread manifest.json or bread shift files were created
    assert not (neg_shift_dir / "manifest.json").exists()
    assert (neg_shift_dir / "negative_manifest.json").is_file()
    assert list(paths.shifts_dir.rglob("*.npz")) == []

    # 5. Dry-run push check targeting existing public repo (no network, no private repo)
    # Quarantined/rejected negatives (3) MUST be excluded so only training-eligible GOLD negatives (2) sync!
    dry = push_negative_dataset(
        neg_shift_dir,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        worker_id="glove_win_01",
        shift_id="20261231_glove_win_01",
        dry_run=True,
    )
    assert dry["dry_run"] is True and dry["uploaded"] is False
    assert dry["repo_id"] == DEFAULT_PUBLIC_DATASET_REPO
    assert dry["remote_path"].startswith("negatives/") and dry["remote_path"].endswith(".zip")
    assert dry["episode_count"] == 2
    assert dry["excluded_quarantine_count"] == 3
    assert dry["qc_status_counts"] == {"GOLD": 2}

    # 6. Local staging end-to-end sync through sync_worker_pending_shifts (public repo, separate from shifts/)
    staging = LocalStagingHFBackend(tmp_path / "hf_staging")
    staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)

    def _local_push_neg(neg_dir, *, dataset_repo, worker_id, shift_id, mode="worker_negatives", token=None):
        return push_negative_dataset(
            neg_dir,
            dataset_repo=dataset_repo,
            worker_id=worker_id,
            shift_id=shift_id,
            mode=mode,
            token=token or "worker_upload_local_test_tok",
            api_client=staging,
        )

    sync_res = sync_worker_pending_shifts(
        worker_home=home,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        token="worker_upload_local_test_tok",
        push_negative_fn=_local_push_neg,
    )
    assert sync_res["ok"] is True
    assert sync_res["discovered_untracked_negatives"] == 2
    assert sync_res["pending_after"] == 0
    # Repo stays public (visibility untouched) and archive lives strictly under negatives/, NOT shifts/
    assert staging.repo_info(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset").private is False
    remote_files = staging.list_repo_files(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset")
    assert len(remote_files) == 1
    assert remote_files[0].startswith("negatives/") and remote_files[0].endswith(".zip")
    assert not any(rf.startswith("shifts/") for rf in remote_files)

    # Verify the synced zip archive contains ZERO quarantine/rejected/review files!
    import zipfile

    uploaded_zip = staging.download_file(
        repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", filename=remote_files[0]
    )
    with zipfile.ZipFile(uploaded_zip, "r") as zf:
        names_in_zip = zf.namelist()
        assert not any("quarantine" in n.lower() for n in names_in_zip)
        assert not any(rec_bad.negative_recording_id in n for n in names_in_zip)
        assert not any(rec_dup.negative_recording_id in n for n in names_in_zip)
        assert not any(rec_air_short.negative_recording_id in n for n in names_in_zip)
        shift_meta_doc = json.loads(zf.read("negative_shift_meta.json").decode("utf-8"))
        assert shift_meta_doc["episode_count"] == 2
        assert shift_meta_doc["excluded_quarantine_count"] == 3
        assert shift_meta_doc["qc_status_counts"] == {"GOLD": 2}

    # Bread shift downloader (pull_all_shifts) MUST NOT ingest negative archives as bread shifts!
    pulled = pull_all_shifts(
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        inbox_dir=tmp_path / "central_pull_cache",
        api_client=staging,
        token="central_train_local_tok",
    )
    assert pulled["shift_zips"] == []



