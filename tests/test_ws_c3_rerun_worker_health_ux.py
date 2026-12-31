"""WS-C3 regression tests: Rerun worker UX, sensor-health display, and EN/ID collection status cues."""
from __future__ import annotations

from pathlib import Path
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask
from paxini_grip.episode_qc import QCConfig
from paxini_grip.i18n import t
from paxini_grip.rerun_ui import (
    COLLECTION_ROTATION_GLOVES,
    WorkerHudSnapshot,
    WorkerRerunHud,
    format_worker_admin_markdown,
    format_worker_instruction_markdown,
    format_worker_status_markdown,
    render_worker_banner,
)
from paxini_grip.sensor_health import SensorHealthConfig, SensorHealthMonitor
from paxini_grip.specimen_identity import HierarchicalCollectionStateMachine
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import WorkerDatasetSink, WorkerModeController, WorkerQualityConfig


class _FakeRR:
    """Minimal Rerun mock capturing logged entities without opening a viewer."""

    def __init__(self) -> None:
        self.logged: dict[str, object] = {}
        self.blueprints: int = 0

    class TextDocument:
        def __init__(self, text: str, media_type: str = "text/markdown") -> None:
            self.text = text
            self.media_type = media_type

    class Image:
        def __init__(self, data) -> None:
            self.data = data

    class SeriesLines:
        def __init__(self, **kw) -> None:
            self.kw = kw

    class Points3D:
        def __init__(self, **kw) -> None:
            self.kw = kw

    def log(self, path: str, obj: object, static: bool = False) -> None:
        self.logged[path] = obj

    def send_blueprint(self, bp, **kw) -> None:
        self.blueprints += 1


@pytest.mark.parametrize("lang,expected_health_label,expected_ok,expected_degraded,expected_fault", [
    ("en", "Sensor health", "Healthy", "Check sensors", "Sensor fault"),
    ("id", "Kondisi sensor", "Baik", "Periksa sensor", "Sensor bermasalah"),
])
def test_rerun_worker_status_surfaces_sensor_health_and_piece_progress_in_en_and_id(
    lang: str,
    expected_health_label: str,
    expected_ok: str,
    expected_degraded: str,
    expected_fault: str,
):
    for status, badge, expected_txt in (
        ("healthy", "🟢", expected_ok),
        ("degraded", "🟡", expected_degraded),
        ("fault", "🔴", expected_fault),
    ):
        snap = WorkerHudSnapshot(
            lang=lang,
            instruction_key="pinch_bread",
            glove_status="connected",
            calibration_status="ready",
            sensor_health_status=status,
            product_name="White sandwich bread",
            batch_id="B20261231-01",
            verified_condition="verified_fresh",
            task_done=3,
            task_target=20,
            next_specimen_id="B20261231-01-S0004",
            piece_id="P0002",
            age_hours=6.0,
            touch_index=2,
            touches_per_piece=3,
            alerts=("alert_stuck_baseline",) if status == "degraded" else (),
        )
        status_md = format_worker_status_markdown(snap)
        instr_md = format_worker_instruction_markdown(snap)
        assert expected_health_label in status_md
        assert f"{badge} {expected_txt}" in status_md
        assert "P0002" in status_md and "2/3" in status_md
        # Primary worker card must NEVER leak low-level technical terms
        for forbidden in ("taxel", "Hz", "/dev/cu", "sha256"):
            assert forbidden not in status_md
            assert forbidden not in instr_md
        if status == "degraded":
            assert t("alert_stuck_baseline", lang) in instr_md
        # Banner renders valid RGB image for both EN and ID
        img = render_worker_banner(snap)
        assert img.shape == (230, 1600, 3)


def test_rerun_admin_diagnostics_displays_per_finger_sensor_health_table():
    snap = WorkerHudSnapshot(
        lang="id",
        glove_status="connected",
        calibration_status="drift_warning",
        sensor_health_status="degraded",
        diagnostics={
            "frame_rate_hz": 91.1,
            "sensor_health": {
                "status": "degraded",
                "per_finger": {
                    "Little-Tip": {
                        "status": "degraded",
                        "n_taxels": 85,
                        "dead_taxel_count": 12,
                        "stuck_constant_taxel_count": 3,
                        "drift_n": 1.85,
                        "stuck_baseline": True,
                        "stuck_baseline_fz_n": 1.85,
                        "issues": ["stuck_baseline", "baseline_drift"],
                    }
                },
            },
        },
    )
    admin_md = format_worker_admin_markdown(snap)
    assert "Sensor Health Diagnostics (`degraded`)" in admin_md
    assert "Little-Tip" in admin_md
    assert "12/85" in admin_md
    assert "+1.850" in admin_md
    assert "1.85N" in admin_md
    assert "stuck_baseline" in admin_md


def test_worker_controller_surfaces_stuck_baseline_health_to_rerun_hud(tmp_path: Path):
    """Live stuck-baseline condition flows from SensorHealthMonitor -> WorkerModeController -> WorkerRerunHud."""
    fingers = ("Thumb-Tip", "Little-Tip")
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_ux")
    session.select_batch(
        BatchTask(
            batch_id="B20261231-03",
            product="baguette",
            verified_condition="verified_fresh",
            target_specimens=5,
        )
    )
    hierarchy = HierarchicalCollectionStateMachine(tmp_path / "hier", worker_id="op_ux")
    hierarchy.select_batch(
        bakery_id="bakery_bdg_01",
        batch_id="B20261231-03",
        product_identity="baguette",
        verified_condition="verified_fresh",
        target_pieces=5,
        touches_per_piece=3,
        age_hours=0.0,
    )
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
    mon = SensorHealthMonitor(
        fingers, config=SensorHealthConfig(steady_window_frames=8, stuck_baseline_fz_n=0.35)
    )
    ctrl = WorkerModeController(
        session,
        lang="id",
        calibration=cal,
        sensor_health=mon,
        hierarchy=hierarchy,
        admin_diagnostics=True,
    )
    ctrl.on_glove_connected(fingers, now=0.0)

    zero_pts = [(0, 0, 0)] * 85
    strap_pts = [(0, 0, 2)] * 40 + [(0, 0, 0)] * 45

    # Calibrate cleanly at 0 N
    t = 0.02
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={"Thumb-Tip": (0.0, 0.0, 0.01), "Little-Tip": (0.0, 0.0, 0.01)},
                distributed_lsb={"Thumb-Tip": zero_pts, "Little-Tip": zero_pts},
            ),
            now=t,
        )
        t += 0.02
    ctrl.tick(t + 2.0)
    t += 2.1

    # Simulate Little-Tip developing a 1.9 N stuck Velcro-strap baseline
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={"Thumb-Tip": (0.0, 0.0, 0.02), "Little-Tip": (0.0, 0.0, 1.90)},
                distributed_lsb={"Thumb-Tip": zero_pts, "Little-Tip": strap_pts},
            ),
            now=t,
        )
        t += 0.02

    snap = ctrl.hud_snapshot()
    assert snap.sensor_health_status == "degraded"
    assert "alert_stuck_baseline" in snap.alerts
    assert "sensor_health" in snap.diagnostics

    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="id", admin_diagnostics=True, controls=False, banner=True)
    hud.render(snap)
    assert "worker/status" in rr.logged
    assert "worker/banner" in rr.logged
    assert "admin/diagnostics" in rr.logged
    status_doc = rr.logged["worker/status"].text
    assert "Periksa sensor" in status_doc
    assert "bakery_bdg_01-BKG01-L01-P01" in status_doc
    admin_doc = rr.logged["admin/diagnostics"].text
    assert "Sensor Health Diagnostics (`degraded`)" in admin_doc
    assert "Little-Tip" in admin_doc


@pytest.mark.parametrize("lang", ["en", "id", "zh"])
def test_anti_shortcut_protocol_prompts_rendered_in_en_id_and_zh(lang: str):
    """WS-B bcf34fa6 anti-shortcut prompts must appear in Rerun Worker HUD in EN, ID, and ZH."""
    snap = WorkerHudSnapshot(
        lang=lang,
        instruction_key="pinch_bread",
        guidance_key="protocol_interleave_prompt",
        glove_status="connected",
        calibration_status="ready",
        product_name="Baguette",
        batch_id="B20261231-ANTI",
        verified_condition="verified_fresh",
        task_done=1,
        task_target=10,
        next_specimen_id="toko01-BKG01-L01-P01",
    )
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang=lang, admin_diagnostics=False, controls=False, banner=True)
    hud.render(snap)

    status_md = rr.logged["worker/status"].text
    instr_md = rr.logged["worker/instruction"].text
    assert t("hud_collection_protocol", lang) in status_md
    assert t("protocol_interleave_prompt", lang) in status_md
    assert t("protocol_rotation_prompt", lang, gloves=COLLECTION_ROTATION_GLOVES) in status_md
    for glove_id in ("glove_win_01", "glove_win_02", "glove_win_03"):
        assert glove_id in status_md
    assert t("protocol_interleave_prompt", lang) in instr_md
    assert render_worker_banner(snap).shape == (230, 1600, 3)


@pytest.mark.parametrize("lang", ["en", "id", "zh"])
def test_worker_controller_calibration_interleave_prompt_three_touch_limit_and_pinned_specimen_id(
    tmp_path: Path, lang: str
):
    """Verify anti-shortcut-leakage workflow on WorkerModeController:
    - Calibration completion surfaces the interleaving prompt.
    - physical_specimen_id (toko-bungkus-loaf-potong) NEVER auto-increments per pinch.
    - 3-touch session limit per piece accepts touches 1..3, refuses touch 4 while keeping
      physical_specimen_id pinned, and records again only after explicit piece switch.
    - Single-class streak (>=3) surfaces single_class_interleave_warning and clears once
      a different bread class / freshness state is interleaved.
    - QC thresholds remain unchanged.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    session = BatchCollectionSession(tmp_path / f"batch_{lang}", worker_id="op_anti")
    hierarchy = HierarchicalCollectionStateMachine(tmp_path / f"hier_{lang}", worker_id="op_anti")
    sink = WorkerDatasetSink(tmp_path / f"shift_{lang}", device_id="glove_win_01", run_qc=True)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
    ctrl = WorkerModeController(
        session,
        lang=lang,
        calibration=cal,
        quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
        episode_sink=sink,
        hierarchy=hierarchy,
        expected_fingers=fingers,
    )
    ctrl.on_glove_connected(fingers, now=0.0)

    zero_pts = [(0, 0, 0)] * 85

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    # Calibrate -> immediately surfaces protocol_interleave_prompt
    now = 0.02
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=now,
                forces_n={f: (0.0, 0.0, 0.01) for f in fingers},
                distributed_lsb={f: zero_pts for f in fingers},
            ),
            now=now,
        )
        now += 0.02
    assert ctrl.guidance_key == "protocol_interleave_prompt"
    assert t("protocol_interleave_prompt", lang) in format_worker_instruction_markdown(ctrl.hud_snapshot())
    ctrl.tick(now + 0.1)
    now += 0.12

    bag_p1 = "toko_jkt-BKG02-L01-P01"
    ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-MIX1|COND=verified_fresh|TARGET=20", now=now)
    ctrl.select_physical_bag(bag_p1, now=now)
    ctrl.tick(now + 0.1)
    now += 0.12

    def _pinch(start_t: float, scale: float) -> float:
        cur_t = start_t
        for fz in [x * scale for x in (0.7, 1.3, 2.0, 2.5, 2.6, 2.4, 2.1, 1.6, 1.0, 0.5)] + [0.01] * 10:
            pts = _pts(int(round(10 * scale))) if fz >= 0.4 else zero_pts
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

    # 3 accepted touches on the SAME physical piece — physical_specimen_id NEVER auto-increments!
    recorded_ids = []
    for idx, sc in enumerate((1.0, 1.15, 1.3), start=1):
        now = _pinch(now, sc)
        assert sink.last_saved_meta is not None
        recorded_ids.append((sink.last_saved_meta["physical_specimen_id"], sink.last_saved_meta["pinch_index"]))
        assert hierarchy.active_identity().physical_specimen_id == bag_p1
    assert recorded_ids == [(bag_p1, 1), (bag_p1, 2), (bag_p1, 3)]
    assert ctrl.guidance_key == "piece_touch_limit_detail"

    # 4th pinch on the same piece in this session MUST be refused without auto-incrementing the ID!
    cur_t = now
    for fz in [x * 1.45 for x in (0.7, 1.3, 2.0, 2.5, 2.6, 2.4, 2.1, 1.6, 1.0, 0.5)] + [0.01] * 10:
        pts = _pts(15) if fz >= 0.4 else zero_pts
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=cur_t,
                forces_n={f: (0.05, 0.0, fz) for f in fingers},
                distributed_lsb={f: pts for f in fingers},
            ),
            now=cur_t,
        )
        cur_t += 0.03
    assert ctrl.instruction_key == "piece_touch_limit_reached"
    assert ctrl.guidance_key == "piece_touch_limit_detail"
    assert session.progress().accepted == 3
    assert hierarchy.summary()["total_accepted_touches"] == 3
    assert hierarchy.active_identity().physical_specimen_id == bag_p1
    ctrl.tick(cur_t + 0.1)
    now = cur_t + 0.12

    # Explicitly switch to piece P02 on the SAME class -> surfaces single_class_interleave_warning
    bag_p2 = "toko_jkt-BKG02-L01-P02"
    ctrl.select_physical_bag(bag_p2, now=now)
    assert ctrl.guidance_key == "single_class_interleave_warning"
    assert t("single_class_interleave_warning", lang, count=3) in format_worker_instruction_markdown(ctrl.hud_snapshot())

    # Interleave a different freshness state (verified_stale) -> records cleanly and clears streak warning!
    bag_stale = "toko_jkt-BKG02-L02-P01"
    ctrl.handle_scan("PROD=baguette|BATCH=B20261231-MIX2|COND=verified_stale|TARGET=20", now=now)
    ctrl.select_physical_bag(bag_stale, now=now)
    ctrl.tick(now + 0.1)
    now += 0.12
    now = _pinch(now, 1.2)
    assert sink.last_saved_meta["physical_specimen_id"] == bag_stale
    assert sink.last_saved_meta["pinch_index"] == 1
    assert ctrl.guidance_key is None

    # Sanity check: default QC thresholds remain untouched
    default_qcfg = WorkerQualityConfig()
    default_eqc = QCConfig()
    assert default_qcfg.min_pinch_s == 0.25 and default_qcfg.min_peak_n == 0.60
    assert default_eqc.min_contact_duration_s == 0.25 and default_eqc.incomplete_release_min_n == 0.35

