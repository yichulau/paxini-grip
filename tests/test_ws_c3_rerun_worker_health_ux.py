"""WS-C3 regression tests: Rerun worker UX, sensor-health display, and EN/ID collection status cues."""
from __future__ import annotations

from pathlib import Path
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask
from paxini_grip.i18n import t
from paxini_grip.rerun_ui import (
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
from paxini_grip.worker_mode import WorkerModeController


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
