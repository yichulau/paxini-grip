"""WS-C3 regression tests: Rerun worker UX, sensor-health display, and EN/ID collection status cues."""
from __future__ import annotations

from pathlib import Path
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask
from paxini_grip.episode_qc import QCConfig
from paxini_grip.i18n import t
from paxini_grip.negative_collection import NegativeCollectionSession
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

    # Interleave a different freshness state (verified_stale with explicit AGE_H=24) -> records cleanly and clears streak warning!
    bag_stale = "toko_jkt-BKG02-L02-P01"
    ctrl.handle_scan("PROD=baguette|BATCH=B20261231-MIX2|COND=verified_stale|TARGET=20", now=now)
    ctrl.select_physical_bag(bag_stale, storage_duration_hours=24.0, now=now)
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


def test_finding1_persistent_physical_specimen_touch_limit_survives_app_restart(
    tmp_path: Path, monkeypatch
):
    """Finding 1: max-touches limit (3) per physical specimen at an age persists across app restarts.
    - Launch 1 records 3 touches on piece P01 at 0h and refuses touch 4.
    - Launch 2 (app restart with a NEW session ID on the same worker home) MUST refuse any
      further touch on P01 at 0h and keep physical_specimen_id pinned (never auto-increment).
    - Genuine paired-ageing revisit at 24h opens a new 24h checkpoint (3 touches), which also
      persists across a subsequent restart at 24h.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    hier_dir = tmp_path / "shared_hier"
    batch_dir = tmp_path / "shared_batch"
    bag_id = "toko_jkt-BKG01-L01-P01"
    zero_pts = [(0, 0, 0)] * 85

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    def _make_launch(session_id: str, op_id: str, glove_id: str):
        bs = BatchCollectionSession(batch_dir, worker_id=op_id)
        hi = HierarchicalCollectionStateMachine(
            hier_dir, worker_id=op_id, session_id=session_id, glove_id=glove_id
        )
        sink = WorkerDatasetSink(tmp_path / f"shift_{session_id}", device_id=glove_id, run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang="id",
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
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
        ctrl.tick(now + 0.1)
        now += 0.12
        return ctrl, hi, sink, now

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    # --- Launch 1 (0h): 3 accepted touches, 4th refused ---
    ctrl1, hi1, sink1, now1 = _make_launch("launch_01", "op_a", "glove_win_01")
    ctrl1.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-F1|COND=verified_fresh|TARGET=30", now=now1)
    ctrl1.select_physical_bag(bag_id, storage_duration_hours=0.0, now=now1)
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12

    for idx, sc in enumerate((1.0, 1.15, 1.3), start=1):
        now1 = _pinch(ctrl1, now1, sc)
        assert sink1.last_saved_meta["physical_specimen_id"] == bag_id
        assert sink1.last_saved_meta["pinch_index"] == idx
    now1 = _pinch(ctrl1, now1, 1.45)
    assert ctrl1.instruction_key == "piece_touch_limit_reached"
    assert hi1.summary()["accepted_touches_on_checkpoint"] == 3
    assert hi1.active_identity().physical_specimen_id == bag_id

    # --- Launch 2 (APP RESTART with new session ID, same piece at same 0h age) -> MUST REFUSE! ---
    ctrl2, hi2, sink2, now2 = _make_launch("launch_02_restarted", "op_a", "glove_win_01")
    ctrl2.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-F1|COND=verified_fresh|TARGET=30", now=now2)
    ctrl2.select_physical_bag(bag_id, now=now2)
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    assert hi2.summary()["accepted_touches_on_checkpoint"] == 3
    assert hi2.active_identity().storage_duration_hours == 0.0
    assert ctrl2.instruction_key == "piece_touch_limit_reached"

    now2 = _pinch(ctrl2, now2, 1.55)
    assert sink2.last_saved_meta is None, "Restart MUST NOT allow more touches on same piece at same age!"
    assert ctrl2.instruction_key == "piece_touch_limit_reached"
    assert hi2.summary()["accepted_touches_on_checkpoint"] == 3
    assert hi2.active_identity().physical_specimen_id == bag_id

    # --- Genuine paired-ageing revisit at 24h: new 24h checkpoint allows 3 touches, persists on restart ---
    ctrl3, hi3, sink3, now3 = _make_launch("launch_03_24h", "op_b", "glove_win_02")
    ctrl3.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-F1|COND=verified_fresh|TARGET=30", now=now3)
    ctrl3.select_physical_bag(bag_id, storage_duration_hours=24.0, now=now3)
    ctrl3.tick(now3 + 0.1)
    now3 += 0.12
    assert hi3.summary()["accepted_touches_on_checkpoint"] == 0
    for idx, sc in enumerate((1.02, 1.18, 1.32), start=1):
        now3 = _pinch(ctrl3, now3, sc)
        assert sink3.last_saved_meta["physical_specimen_id"] == bag_id
        assert sink3.last_saved_meta["storage_duration_hours"] == 24.0
        assert sink3.last_saved_meta["pinch_index"] == idx
    now3 = _pinch(ctrl3, now3, 1.48)
    assert ctrl3.instruction_key == "piece_touch_limit_reached"
    assert hi3.summary()["accepted_touches_on_checkpoint"] == 3

    # Restart at 24h -> STILL refused!
    ctrl4, hi4, sink4, now4 = _make_launch("launch_04_24h_restart", "op_b", "glove_win_02")
    ctrl4.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-F1|COND=verified_fresh|TARGET=30", now=now4)
    ctrl4.select_physical_bag(bag_id, storage_duration_hours=24.0, now=now4)
    ctrl4.tick(now4 + 0.1)
    now4 += 0.12
    now4 = _pinch(ctrl4, now4, 1.62)
    assert sink4.last_saved_meta is None
    assert hi4.summary()["accepted_touches_on_checkpoint"] == 3
    assert hi4.active_identity().physical_specimen_id == bag_id


def test_finding2_hud_touch_counter_matches_persisted_limit_and_never_exceeds_max(tmp_path: Path):
    """Finding 2: HUD touch counter must show accepted touches under the same persisted limit
    used to refuse the next touch (0/3 -> 1/3 -> 2/3 -> 3/3), must NEVER read 4/3, and must
    stay 3/3 matching refusal after an app restart.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    hier_dir = tmp_path / "hud_hier"
    batch_dir = tmp_path / "hud_batch"
    bag_id = "toko_jkt-BKG03-L01-P01"
    zero_pts = [(0, 0, 0)] * 85

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    def _start(sess: str):
        bs = BatchCollectionSession(batch_dir, worker_id="op_hud")
        hi = HierarchicalCollectionStateMachine(hier_dir, worker_id="op_hud", session_id=sess, glove_id="glove_win_01")
        sink = WorkerDatasetSink(tmp_path / f"shift_{sess}", device_id="glove_win_01", run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang="en",
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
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
        ctrl.tick(now + 0.1)
        now += 0.12
        return ctrl, sink, now

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    ctrl1, _sink1, now1 = _start("hud_sess_1")
    ctrl1.handle_scan("PROD=baguette|BATCH=B20261231-HUD|COND=verified_fresh|TARGET=20", now=now1)
    ctrl1.select_physical_bag(bag_id, storage_duration_hours=0.0, now=now1)
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12

    # Before any accepted touch -> 0/3
    snap0 = ctrl1.hud_snapshot()
    assert snap0.touch_index == 0 and snap0.touches_per_piece == 3
    assert "Touch 0/3" in format_worker_status_markdown(snap0)

    # After touches 1, 2, 3 -> 1/3, 2/3, 3/3 (never exceeding 3!)
    for expected_cnt, sc in ((1, 1.0), (2, 1.15), (3, 1.3)):
        now1 = _pinch(ctrl1, now1, sc)
        snap = ctrl1.hud_snapshot()
        assert snap.touch_index == expected_cnt and snap.touches_per_piece == 3
        assert snap.touch_index <= snap.touches_per_piece
        assert f"Touch {expected_cnt}/3" in format_worker_status_markdown(snap)

    # Attempt 4th touch -> refused, HUD stays 3/3 (NEVER 4/3!)
    now1 = _pinch(ctrl1, now1, 1.45)
    snap4 = ctrl1.hud_snapshot()
    assert snap4.touch_index == 3 and snap4.touches_per_piece == 3
    md4 = format_worker_status_markdown(snap4)
    assert "Touch 3/3" in md4 and "4/3" not in md4

    # App restart -> HUD STILL shows 3/3 matching immediate refusal!
    ctrl2, sink2, now2 = _start("hud_sess_2_restart")
    ctrl2.handle_scan("PROD=baguette|BATCH=B20261231-HUD|COND=verified_fresh|TARGET=20", now=now2)
    ctrl2.select_physical_bag(bag_id, now=now2)
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    snap_r = ctrl2.hud_snapshot()
    assert snap_r.touch_index == 3 and snap_r.touches_per_piece == 3
    assert "Touch 3/3" in format_worker_status_markdown(snap_r)
    assert "4/3" not in format_worker_status_markdown(snap_r)
    assert ctrl2.instruction_key == "piece_touch_limit_reached"
    now2 = _pinch(ctrl2, now2, 1.6)
    assert sink2.last_saved_meta is None


def test_finding4_new_specimen_never_inherits_previous_specimen_stale_age_label(tmp_path: Path):
    """Finding 4 (fresh batch isolation + same-specimen age preservation):
    - After a 24h session on P01, starting a NEW fresh/0h batch and bare-scanning a new specimen
      P02 MUST NOT inherit the previous specimen's 24h age (gets 0h + verified_fresh).
    - Re-selecting the SAME physical specimen P01 (no explicit age) preserves THAT specimen's
      own recorded 24h age.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    hier_dir = tmp_path / "age_hier"
    batch_dir = tmp_path / "age_batch"
    bag_old_24h = "toko_jkt-BKG01-L01-P01"
    bag_new_fresh_batch = "toko_jkt-BKG02-L01-P01"
    zero_pts = [(0, 0, 0)] * 85

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    def _start(sess: str, lang: str = "id"):
        bs = BatchCollectionSession(batch_dir, worker_id="op_age")
        hi = HierarchicalCollectionStateMachine(hier_dir, worker_id="op_age", session_id=sess, glove_id="glove_win_01")
        sink = WorkerDatasetSink(tmp_path / f"shift_{sess}", device_id="glove_win_01", run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang=lang,
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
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
        ctrl.tick(now + 0.1)
        now += 0.12
        return ctrl, hi, sink, now

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    # Session 1: record piece P01 explicitly at 24h in stale batch AGE1
    ctrl1, hi1, sink1, now1 = _start("age_sess_1_24h")
    ctrl1.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-AGE1|COND=verified_stale|TARGET=20", now=now1)
    ctrl1.select_physical_bag(bag_old_24h, storage_duration_hours=24.0, now=now1)
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12
    now1 = _pinch(ctrl1, now1, 1.0)
    assert sink1.last_saved_meta["storage_duration_hours"] == 24.0
    assert sink1.last_saved_meta["age_hours"] == 24.0

    # Launch 2 with newly bought FRESH batch (no explicit age) -> MUST be 0h + verified_fresh (never copies 24h!)
    ctrl2, hi2, sink2, now2 = _start("age_sess_2_fresh_bread")
    ctrl2.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-FRESH|COND=verified_fresh|TARGET=20", now=now2)
    ident_fresh = ctrl2.select_physical_bag(bag_new_fresh_batch, now=now2)
    assert ident_fresh is not None
    assert ident_fresh.storage_duration_hours == 0.0
    assert ident_fresh.age_tag == "H000"
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.25)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_new_fresh_batch
    assert sink2.last_saved_meta["storage_duration_hours"] == 0.0
    assert sink2.last_saved_meta["verified_condition"] == "verified_fresh"

    # Re-selecting the SAME 24h physical specimen in its batch (bare scan, no AGE_H) keeps ITS OWN 24h age!
    ctrl2.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-AGE1|COND=verified_stale|TARGET=20", now=now2)
    ident_same = ctrl2.select_physical_bag(bag_old_24h, now=now2)
    assert ident_same is not None
    assert ident_same.physical_specimen_id == bag_old_24h
    assert ident_same.storage_duration_hours == 24.0
    assert ident_same.age_tag == "H024"


@pytest.mark.parametrize("lang", ["en", "id"])
def test_finding4_aged_batch_and_verified_stale_bare_scan_require_age_h_or_use_explicit_batch_age(
    tmp_path: Path, lang: str
):
    """Finding 4 (24h batch & verified_stale bare-scan regression tests):
    1. A batch with an explicit 24h age (`select_batch(..., age_hours=24.0)` or batch QR `AGE_H=24`):
       bare-scanning a new specimen P02 uses the batch's explicit 24h (`H024`), NEVER silently 0h!
    2. A `COND=verified_stale` batch with NO batch-level `AGE_H`: bare-scanning new specimen P02
       MUST be refused, ask for `AGE_H` in EN and Bahasa Indonesia, and MUST NOT record.
    3. After scanning `BAG=toko-BKG01-L01-P01|AGE_H=24` inside a batch with no batch-level age,
       bare-scanning a new specimen P02 (no `AGE_H`) MUST be refused (ask for `AGE_H` in EN/ID,
       do NOT silently label 0h, do NOT record), until re-scanned with explicit `AGE_H`.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    zero_pts = [(0, 0, 0)] * 85

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    # --- Case 1: State machine batch explicitly at 24h -> bare scan of new bag P02 returns H024 ---
    sm = HierarchicalCollectionStateMachine(tmp_path / f"sm_24h_{lang}", worker_id="op_24")
    sm.select_batch(
        bakery_id="toko_jkt",
        batch_id="B20261231-24H",
        product_identity="white_sandwich_bread",
        verified_condition="verified_stale",
        age_hours=24.0,
        start_first_piece=False,
    )
    ident_p2 = sm.select_physical_bag("toko_jkt-BKG01-L01-P02")
    assert ident_p2.storage_duration_hours == 24.0
    assert ident_p2.age_tag == "H024"

    # Helper for controller scenarios
    def _make_ctrl(tag: str):
        bs = BatchCollectionSession(tmp_path / f"bs_{tag}_{lang}", worker_id="op_4")
        hi = HierarchicalCollectionStateMachine(tmp_path / f"hi_{tag}_{lang}", worker_id="op_4")
        sink = WorkerDatasetSink(tmp_path / f"sh_{tag}_{lang}", device_id="glove_win_01", run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang=lang,
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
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
        ctrl.tick(now + 0.1)
        now += 0.12
        return ctrl, hi, sink, now

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    # --- Case 1b: Controller batch QR with explicit AGE_H=24 -> bare scan of P02 uses 24h ---
    ctrl_b24, hi_b24, sink_b24, now = _make_ctrl("batch_qr_24h")
    ctrl_b24.handle_scan(
        "PROD=white_sandwich_bread|BATCH=B20261231-QR24|COND=verified_stale|AGE_H=24|TARGET=20",
        now=now,
    )
    ctrl_b24.handle_scan("toko_jkt-BKG01-L01-P02", now=now)
    assert hi_b24.active_identity() is not None
    assert hi_b24.active_identity().storage_duration_hours == 24.0
    assert hi_b24.active_identity().age_tag == "H024"
    ctrl_b24.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl_b24, now, 1.0)
    assert sink_b24.last_saved_meta["storage_duration_hours"] == 24.0

    # --- Case 2: COND=verified_stale batch WITHOUT AGE_H -> bare scan REFUSED, asks for AGE_H, 0 recordings ---
    ctrl_st, hi_st, sink_st, now = _make_ctrl("stale_no_age")
    ctrl_st.handle_scan(
        "PROD=white_sandwich_bread|BATCH=B20261231-STALE|COND=verified_stale|TARGET=20",
        now=now,
    )
    ctrl_st.handle_scan("toko_jkt-BKG01-L01-P02", now=now)
    assert ctrl_st.instruction_key == "specimen_age_required"
    assert ctrl_st.guidance_key == "specimen_age_required_detail"
    instr_md = format_worker_instruction_markdown(ctrl_st.hud_snapshot())
    assert "AGE_H" in instr_md
    assert t("specimen_age_required", lang) in instr_md
    assert t("specimen_age_required_detail", lang, piece="toko_jkt-BKG01-L01-P02") in instr_md
    # Attempting to pinch MUST NOT record!
    ctrl_st.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl_st, now, 1.1)
    assert sink_st.last_saved_meta is None
    assert hi_st.summary()["total_accepted_touches"] == 0

    # --- Case 3: BAG=...P01|AGE_H=24 followed by bare scan of P02 -> REFUSED (asks AGE_H), does NOT record 0h! ---
    ctrl_ag, hi_ag, sink_ag, now = _make_ctrl("aged_ckpt_bare_p02")
    ctrl_ag.handle_scan(
        "PROD=white_sandwich_bread|BATCH=B20261231-PAIRED|COND=verified_fresh|TARGET=20",
        now=now,
    )
    ctrl_ag.handle_scan("BAG=toko_jkt-BKG01-L01-P01|AGE_H=24", now=now)
    assert hi_ag.active_identity().storage_duration_hours == 24.0
    # Now bare-scan new specimen P02 without AGE_H -> MUST refuse and block recording!
    ctrl_ag.handle_scan("toko_jkt-BKG01-L01-P02", now=now)
    assert ctrl_ag.instruction_key == "specimen_age_required"
    assert "AGE_H" in format_worker_instruction_markdown(ctrl_ag.hud_snapshot())
    ctrl_ag.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl_ag, now, 1.1)
    assert sink_ag.last_saved_meta is None
    # Once re-scanned with explicit AGE_H=24, P02 records cleanly at 24h!
    ctrl_ag.handle_scan("BAG=toko_jkt-BKG01-L01-P02|AGE_H=24", now=now)
    assert hi_ag.active_identity().physical_specimen_id == "toko_jkt-BKG01-L01-P02"
    assert hi_ag.active_identity().storage_duration_hours == 24.0
    ctrl_ag.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl_ag, now, 1.2)
    assert sink_ag.last_saved_meta["physical_specimen_id"] == "toko_jkt-BKG01-L01-P02"
    assert sink_ag.last_saved_meta["storage_duration_hours"] == 24.0


def test_finding5_refused_missing_age_scan_deactivates_piece_survives_all_transitions_and_restart(
    tmp_path: Path,
):
    """Finding 5 regression test through the real `handle_scan()` path:
    1. Same fresh batch, P01 explicitly scanned at AGE_H=24 and 1 touch recorded on P01.
    2. Bare scan of new bag P02 is REFUSED for missing AGE_H:
       - Deactivates P01 immediately (`active_identity() is None`, HUD no longer shows P01 24h 1/3).
       - Persists the block durably in `HierarchicalCollectionStateMachine`.
    3. NONE of these non-bag transitions may clear the block or save a pinch on P01 or P02:
       - Rescanning the same batch QR (without a bag)
       - Scanning a different batch QR (without a bag)
       - Negative-mode entry (`negative|table`) and exit (`NEG_EXIT`)
       - Recalibration (`request_recalibration` + open-hand frames)
       - Another invalid scan (`GARBAGE_CODE`)
       - Undo (`ctrl.undo()`)
       - App restart (fresh `WorkerModeController` + `HierarchicalCollectionStateMachine` on same dir)
    4. Only a valid bag scan — tested for BOTH deliberate rescan of original P01 AND explicit
       `BAG=toko_jkt-BKG01-L01-P02|AGE_H=24` — clears the block and resumes recording cleanly.
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    hier_dir = tmp_path / "f5_hier"
    batch_dir = tmp_path / "f5_batch"
    neg_dir = tmp_path / "f5_neg"
    shift_dir = tmp_path / "f5_shift"
    zero_pts = [(0, 0, 0)] * 85
    batch_qr_same = "PROD=white_sandwich_bread|BATCH=B20261231-F5|COND=verified_fresh|TARGET=20"
    batch_qr_other = "PROD=baguette|BATCH=B20261231-F5B|COND=verified_fresh|TARGET=20"
    bag_p1 = "toko_jkt-BKG01-L01-P01"
    bag_p2 = "toko_jkt-BKG01-L01-P02"

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    def _calibrate(ctrl: WorkerModeController, start_t: float) -> float:
        now = start_t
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
        ctrl.tick(now + 0.1)
        return now + 0.12

    def _start_controller(session_id: str):
        bs = BatchCollectionSession(batch_dir, worker_id="op_f5")
        hi = HierarchicalCollectionStateMachine(hier_dir, worker_id="op_f5", session_id=session_id, glove_id="glove_win_01")
        ns = NegativeCollectionSession(neg_dir, session_id=session_id, operator_id="op_f5", glove_id="glove_win_01")
        sink = WorkerDatasetSink(shift_dir, device_id="glove_win_01", run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang="en",
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
            negative_session=ns,
            validate_undo=sink.validate_undo,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
        now = _calibrate(ctrl, 0.02)
        return ctrl, hi, bs, sink, now

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    # 1. Record touch 1/3 on P01 explicitly at AGE_H=24 inside fresh batch B20261231-F5
    ctrl, hi, bs, sink, now = _start_controller("f5_launch_1")
    ctrl.handle_scan(batch_qr_same, now=now)
    ctrl.handle_scan(f"BAG={bag_p1}|AGE_H=24", now=now)
    ctrl.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl, now, 1.0)
    assert bs.progress().accepted == 1
    assert sink.last_saved_meta["physical_specimen_id"] == bag_p1
    assert sink.last_saved_meta["storage_duration_hours"] == 24.0
    snap_p1 = ctrl.hud_snapshot()
    assert snap_p1.piece_id == bag_p1 and snap_p1.touch_index == 1

    # 2. Bare scan of new bag P02 -> REFUSED; P01 MUST be deactivated immediately!
    ctrl.handle_scan(bag_p2, now=now)
    assert ctrl.instruction_key == "specimen_age_required"
    assert ctrl.guidance_key == "specimen_age_required_detail"
    assert hi.active_identity() is None
    assert hi.pending_age_required_bag_id == bag_p2
    snap_blocked = ctrl.hud_snapshot()
    assert snap_blocked.piece_id is None
    assert snap_blocked.next_specimen_id is None
    assert snap_blocked.touch_index is None
    status_blocked_md = format_worker_status_markdown(snap_blocked)
    assert bag_p1 not in status_blocked_md
    assert "Touch 1/3" not in status_blocked_md

    # 3a. Exact reviewer repro: rescan the SAME batch QR (not a bag) -> MUST stay blocked, pinch NOT saved!
    ctrl.handle_scan(batch_qr_same, now=now)
    assert ctrl.instruction_key == "specimen_age_required"
    assert hi.active_identity() is None
    assert hi.pending_age_required_bag_id == bag_p2
    ctrl.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl, now, 1.1)
    assert bs.progress().accepted == 1
    assert hi.summary()["total_accepted_touches"] == 1

    # 3b. Scan a DIFFERENT batch QR (without a bag) -> MUST stay blocked, pinch NOT saved!
    ctrl.handle_scan(batch_qr_other, now=now)
    assert ctrl.instruction_key == "specimen_age_required"
    assert hi.active_identity() is None
    assert hi.pending_age_required_bag_id == bag_p2
    ctrl.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl, now, 1.15)
    assert hi.summary()["total_accepted_touches"] == 1
    # Return to original batch QR (still without a bag) -> STILL blocked!
    ctrl.handle_scan(batch_qr_same, now=now)
    assert hi.pending_age_required_bag_id == bag_p2

    # 3c. Negative-mode entry + exit -> MUST NOT clear the bread block or restore P01!
    ctrl.handle_scan("negative|table", now=now)
    ctrl.handle_scan("NEG_EXIT", now=now)
    assert ctrl.active_negative_label is None
    assert ctrl.instruction_key == "specimen_age_required"
    assert hi.active_identity() is None
    ctrl.tick(now + 0.1)
    now += 0.12
    now = _pinch(ctrl, now, 1.2)
    assert bs.progress().accepted == 1
    assert hi.summary()["total_accepted_touches"] == 1

    # 3d. Recalibration -> MUST NOT clear the block or restore P01!
    ctrl.request_recalibration(now=now)
    now = _calibrate(ctrl, now + 0.02)
    assert ctrl.instruction_key == "specimen_age_required"
    assert hi.active_identity() is None
    now = _pinch(ctrl, now, 1.25)
    assert bs.progress().accepted == 1
    assert hi.summary()["total_accepted_touches"] == 1

    # 3e. Another invalid scan -> MUST NOT clear the block or restore P01!
    ctrl.handle_scan("INVALID_NOT_A_BAG", now=now)
    ctrl.tick(now + 0.1)
    now += 0.12
    assert ctrl.instruction_key == "specimen_age_required"
    assert hi.active_identity() is None
    now = _pinch(ctrl, now, 1.3)
    assert bs.progress().accepted == 1
    assert hi.summary()["total_accepted_touches"] == 1

    # 3f. App restart while blocked -> block MUST survive restart, P01 MUST NOT be restored!
    ctrl2, hi2, bs2, sink2, now2 = _start_controller("f5_launch_2_restarted")
    assert hi2.pending_age_required_bag_id == bag_p2
    assert hi2.active_identity() is None
    assert ctrl2.instruction_key == "specimen_age_required"
    snap_r = ctrl2.hud_snapshot()
    assert snap_r.piece_id is None
    assert bag_p1 not in format_worker_status_markdown(snap_r)
    now2 = _pinch(ctrl2, now2, 1.35)
    assert bs2.progress().accepted == 1
    assert hi2.summary()["total_accepted_touches"] == 1

    # 3g. Undo while blocked -> undoes P01's touch count WITHOUT clearing the block or restoring P01!
    ctrl2.undo(now=now2)
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    assert hi2.pending_age_required_bag_id == bag_p2
    assert hi2.active_identity() is None
    assert ctrl2.instruction_key == "specimen_age_required"
    now2 = _pinch(ctrl2, now2, 1.4)
    assert bs2.progress().accepted == 0
    assert hi2.summary()["total_accepted_touches"] == 0

    # 4a. Valid scan of P02 WITH explicit AGE_H=24 -> clears block and resumes recording on P02 at 24h!
    ctrl2.handle_scan(f"BAG={bag_p2}|AGE_H=24", now=now2)
    assert hi2.pending_age_required_bag_id is None
    assert hi2.active_identity() is not None
    assert hi2.active_identity().physical_specimen_id == bag_p2
    assert hi2.active_identity().storage_duration_hours == 24.0
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.45)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_p2
    assert sink2.last_saved_meta["storage_duration_hours"] == 24.0
    assert bs2.progress().accepted == 1

    # 4b. Trigger block again with bare P03, then deliberate rescan of original P01 -> resumes P01 at its own 24h!
    ctrl2.handle_scan("toko_jkt-BKG01-L01-P03", now=now2)
    assert hi2.pending_age_required_bag_id == "toko_jkt-BKG01-L01-P03"
    assert hi2.active_identity() is None
    ctrl2.handle_scan(bag_p1, now=now2)
    assert hi2.pending_age_required_bag_id is None
    assert hi2.active_identity() is not None
    assert hi2.active_identity().physical_specimen_id == bag_p1
    assert hi2.active_identity().storage_duration_hours == 24.0
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.55)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_p1
    assert sink2.last_saved_meta["storage_duration_hours"] == 24.0
    assert bs2.progress().accepted == 2


def test_finding5_batch_switch_restart_and_multi_bag_refusal_never_bypass_unresolved_age_required(
    tmp_path: Path,
):
    """Finding 5 delta-review regression tests through the real `handle_scan()` path:
    1. Fresh batch A -> BAG=P01|AGE_H=24 (1 pinch) -> bare P02 refused ->
       batch B -> batch A -> bare P02 -> pinch MUST save NOTHING (NOT P02 at 0h!).
    2. Same sequence across app restart: restart -> batch B -> bare P02 -> pinch saves NOTHING!
    3. Multiple unresolved refused bags: refuse bare P02 AND bare P03, then switch to fresh batch B
       and bare-scan P02 -> P02 is STILL remembered as refused and blocked!
    4. Selecting another valid never-refused bag (P04 in fresh batch B) succeeds and records at 0h,
       WHILE still remembering P02 and P03 so a later bare scan of P02 still refuses!
    5. Scanning P02 with an explicit age (`BAG=P02|AGE_H=0` as deliberate choice, or `AGE_H=24`)
       clears P02's unresolved refusal and resumes recording cleanly (leaving P03 still tracked).
    """
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    hier_dir = tmp_path / "f5d_hier"
    batch_dir = tmp_path / "f5d_batch"
    shift_dir = tmp_path / "f5d_shift"
    zero_pts = [(0, 0, 0)] * 85
    batch_a = "PROD=white_sandwich_bread|BATCH=B20261231-F5A|COND=verified_fresh|TARGET=20"
    batch_b = "PROD=baguette|BATCH=B20261231-F5B|COND=verified_fresh|TARGET=20"
    bag_p1 = "toko_jkt-BKG01-L01-P01"
    bag_p2 = "toko_jkt-BKG01-L01-P02"
    bag_p3 = "toko_jkt-BKG01-L01-P03"
    bag_p4_fresh = "toko_jkt-BKG02-L01-P04"

    def _pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    def _start(session_id: str):
        bs = BatchCollectionSession(batch_dir, worker_id="op_f5d")
        hi = HierarchicalCollectionStateMachine(hier_dir, worker_id="op_f5d", session_id=session_id, glove_id="glove_win_01")
        sink = WorkerDatasetSink(shift_dir, device_id="glove_win_01", run_qc=True)
        cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
        ctrl = WorkerModeController(
            bs,
            lang="en",
            calibration=cal,
            quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
            episode_sink=sink,
            hierarchy=hi,
            expected_fingers=fingers,
        )
        ctrl.on_glove_connected(fingers, now=0.0)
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
        ctrl.tick(now + 0.1)
        return ctrl, hi, bs, sink, now + 0.12

    def _pinch(ctrl: WorkerModeController, start_t: float, scale: float) -> float:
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

    # 1. Exact Opus repro: fresh batch A -> BAG=P01|AGE_H=24 (1 pinch) -> bare P02 refused ->
    #    batch B -> batch A -> bare P02 -> pinch MUST save NOTHING!
    ctrl1, hi1, bs1, sink1, now1 = _start("f5d_s1")
    ctrl1.handle_scan(batch_a, now=now1)
    ctrl1.handle_scan(f"BAG={bag_p1}|AGE_H=24", now=now1)
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12
    now1 = _pinch(ctrl1, now1, 1.0)
    assert hi1.summary()["total_accepted_touches"] == 1

    # Refuse bare P02
    ctrl1.handle_scan(bag_p2, now=now1)
    assert hi1.pending_age_required_bag_id == bag_p2
    assert bag_p2 in hi1.unresolved_age_required_bags
    assert hi1.active_identity() is None

    # Switch B -> A -> bare P02 -> MUST STILL REFUSE and save NOTHING!
    ctrl1.handle_scan(batch_b, now=now1)
    ctrl1.handle_scan(batch_a, now=now1)
    ctrl1.handle_scan(bag_p2, now=now1)
    assert ctrl1.instruction_key == "specimen_age_required"
    assert hi1.active_identity() is None
    assert hi1.pending_age_required_bag_id == bag_p2
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12
    now1 = _pinch(ctrl1, now1, 1.1)
    assert hi1.summary()["total_accepted_touches"] == 1

    # Also test fresh batch B directly -> bare P02 -> MUST STILL REFUSE!
    ctrl1.handle_scan(batch_b, now=now1)
    ctrl1.handle_scan(bag_p2, now=now1)
    assert ctrl1.instruction_key == "specimen_age_required"
    assert hi1.active_identity() is None
    ctrl1.tick(now1 + 0.1)
    now1 += 0.12
    now1 = _pinch(ctrl1, now1, 1.15)
    assert hi1.summary()["total_accepted_touches"] == 1

    # 2. Refuse a second bare bag P03 (under aged context) -> BOTH P02 and P03 must be tracked!
    ctrl1.handle_scan(batch_a, now=now1)
    ctrl1.handle_scan(bag_p1, now=now1)  # deliberate rescan of P01@24h
    assert hi1.active_identity().physical_specimen_id == bag_p1
    assert bag_p2 in hi1.unresolved_age_required_bags  # P02 NOT forgotten!
    ctrl1.handle_scan(bag_p3, now=now1)  # bare P03 refused
    assert set(hi1.unresolved_age_required_bags) == {bag_p2, bag_p3}
    assert hi1.pending_age_required_bag_id == bag_p3

    # 3. App restart -> batch B -> bare P02 MUST STILL BE REFUSED and save NOTHING!
    ctrl2, hi2, bs2, sink2, now2 = _start("f5d_s2_restart")
    assert set(hi2.unresolved_age_required_bags) == {bag_p2, bag_p3}
    ctrl2.handle_scan(batch_b, now=now2)
    ctrl2.handle_scan(bag_p2, now=now2)
    assert ctrl2.instruction_key == "specimen_age_required"
    assert hi2.active_identity() is None
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.2)
    assert hi2.summary()["total_accepted_touches"] == 1

    # 4. A genuinely new, NEVER-refused bag P04 in fresh batch B works cleanly at 0h,
    #    while P02 and P03 remain tracked as unresolved!
    ctrl2.handle_scan(bag_p4_fresh, now=now2)
    assert hi2.pending_age_required_bag_id is None
    assert hi2.active_identity().physical_specimen_id == bag_p4_fresh
    assert hi2.active_identity().storage_duration_hours == 0.0
    assert set(hi2.unresolved_age_required_bags) == {bag_p2, bag_p3}
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.25)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_p4_fresh
    assert sink2.last_saved_meta["storage_duration_hours"] == 0.0
    assert hi2.summary()["total_accepted_touches"] == 2

    # Bare P02 STILL refused even after P04 succeeded in fresh batch B!
    ctrl2.handle_scan(bag_p2, now=now2)
    assert ctrl2.instruction_key == "specimen_age_required"
    assert hi2.active_identity() is None
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.3)
    assert hi2.summary()["total_accepted_touches"] == 2

    # 5. Explicit AGE_H=0 on P02 (deliberate operator choice) resolves P02 and resumes recording,
    #    while P03 remains unresolved!
    ctrl2.handle_scan(f"BAG={bag_p2}|AGE_H=0", now=now2)
    assert hi2.pending_age_required_bag_id is None
    assert bag_p2 not in hi2.unresolved_age_required_bags
    assert bag_p3 in hi2.unresolved_age_required_bags
    assert hi2.active_identity().physical_specimen_id == bag_p2
    assert hi2.active_identity().storage_duration_hours == 0.0
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.35)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_p2
    assert sink2.last_saved_meta["storage_duration_hours"] == 0.0
    assert hi2.summary()["total_accepted_touches"] == 3

    # Bare P03 STILL refused until scanned with explicit AGE_H=24!
    ctrl2.handle_scan(bag_p3, now=now2)
    assert ctrl2.instruction_key == "specimen_age_required"
    assert hi2.active_identity() is None
    ctrl2.handle_scan(f"BAG={bag_p3}|AGE_H=24", now=now2)
    assert hi2.unresolved_age_required_bags == ()
    assert hi2.active_identity().physical_specimen_id == bag_p3
    assert hi2.active_identity().storage_duration_hours == 24.0
    ctrl2.tick(now2 + 0.1)
    now2 += 0.12
    now2 = _pinch(ctrl2, now2, 1.45)
    assert sink2.last_saved_meta["physical_specimen_id"] == bag_p3
    assert sink2.last_saved_meta["storage_duration_hours"] == 24.0
    assert hi2.summary()["total_accepted_touches"] == 4






