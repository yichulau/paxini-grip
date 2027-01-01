from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any, List

import numpy as np
import psutil
import rerun as rr

import paxini_grip.rerun_ui as ui
import paxini_grip.tactile_mapper as tm
import paxini_grip.worker_hardware as wh
import paxini_grip.worker_mode as wm
from paxini_grip.worker_lifecycle import WorkerPaths


def test_worker_loop_survives_past_60s_gc_tick_and_supervisor_is_busy_tracks_pinching(
    tmp_path: Path, monkeypatch
):
    captured_controllers: List[Any] = []
    captured_is_busy: List[Any] = []
    gc_calls: List[bool] = []
    orig_ctrl_init = wm.WorkerModeController.__init__

    def _capture_ctrl(self, *a, **kw):
        orig_ctrl_init(self, *a, **kw)
        captured_controllers.append(self)

    class _StubSupervisor:
        def __init__(self, rerun_exe, **kw):
            self.viewer_url = "rerun+http://127.0.0.1:19877/proxy"
            self.relay_port = 19876
            self.viewer_port = 19877
            self.user_closed = False
            self.closed = False
            captured_is_busy.append(kw.get("is_busy"))

        def start(self, r, app_id: str) -> bool:
            r.init(app_id, spawn=False)
            r.memory_recording()
            return True

        def close(self) -> None:
            self.closed = True

    clock = {"t": 0.0}

    def _fast_mono() -> float:
        clock["t"] += 15.0
        return clock["t"]

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(wm, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(ui, "ensure_rerun_on_path", lambda: None)
    monkeypatch.setattr(ui, "_require_rerun_executable", lambda: Path("rerun.exe"))
    monkeypatch.setattr(ui, "WindowsRerunViewerSupervisor", _StubSupervisor)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: [])
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    monkeypatch.setattr(wm.WorkerModeController, "__init__", _capture_ctrl)
    monkeypatch.setattr(wm.time, "monotonic", _fast_mono)
    monkeypatch.setattr(wm.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(True) or 0)

    rc = wm.run_worker_mode(
        worker_home=tmp_path / "home_60s",
        no_sync=True,
        audio=False,
        voice=False,
        controls=False,
        duration=90.0,
    )
    assert rc == 0
    assert gc_calls
    assert captured_controllers and captured_is_busy and callable(captured_is_busy[0])
    ctrl = captured_controllers[0]
    is_busy = captured_is_busy[0]
    ctrl.phase = wm.WorkerPhase.READY
    assert is_busy() is False
    ctrl.phase = wm.WorkerPhase.PINCHING
    assert is_busy() is True


def test_windows_supervisor_detaches_before_killing_relay_retries_and_rate_limits_local_log(
    tmp_path: Path, monkeypatch
):
    order: List[str] = []

    class _FakeProc:
        def __init__(self, tag: str, exit_code: Any = None) -> None:
            self.tag = tag
            self.pid = 4242
            self._exit_code = exit_code

        def poll(self):
            return self._exit_code

        def terminate(self):
            order.append(f"terminate:{self.tag}")
            self._exit_code = 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self._exit_code = -9

    class _FakeRR:
        def init(self, app_id: str, **kw):
            order.append("rr.init")

        def connect_grpc(self, url: str):
            order.append("rr.connect_grpc")

        def disconnect(self):
            order.append("rr.disconnect")

    log_file = tmp_path / "logs" / "rerun_supervisor.log"
    sup = ui.WindowsRerunViewerSupervisor(
        Path("rerun.exe"),
        relay_port=19881,
        viewer_port=19882,
        popen_fn=lambda cmd, **kw: _FakeProc("relay" if "--serve-relay" in cmd else "viewer"),
        wait_ready_fn=lambda port, timeout_s: True,
        log_path=log_file,
        error_log_interval_s=30.0,
    )
    monkeypatch.setattr(sup, "_launch_viewer", lambda: (_ for _ in ()).throw(OSError("dx12 failed")))
    assert sup.start(_FakeRR(), "test_app") is False
    assert "rr.disconnect" in order and "terminate:relay" in order
    assert order.index("rr.disconnect") < order.index("terminate:relay")
    assert log_file.is_file()
    assert "start_failed" in log_file.read_text(encoding="utf-8")

    retry_log = tmp_path / "logs" / "retry_supervisor.log"
    launch_calls = {"n": 0}
    restarted_urls: List[str] = []

    def _flaky_popen(cmd, **kw):
        if "--serve-relay" in cmd:
            return _FakeProc("relay")
        launch_calls["n"] += 1
        if launch_calls["n"] <= 4:
            raise OSError("transient viewer spawn error")
        return _FakeProc("viewer")

    sup2 = ui.WindowsRerunViewerSupervisor(
        Path("rerun.exe"),
        relay_port=19883,
        viewer_port=19884,
        popen_fn=_flaky_popen,
        wait_ready_fn=lambda port, timeout_s: True,
        on_viewer_restarted=lambda url: restarted_urls.append(url),
        log_path=retry_log,
        error_log_interval_s=30.0,
    )
    sup2.viewer_proc = _FakeProc("viewer", exit_code=102)
    assert sup2.step_once(now=100.0) == "restart_failed(OSError)"
    assert sup2.viewer_proc is None
    assert sup2.step_once(now=105.0) == "restart_failed(OSError)"
    assert sup2.step_once(now=110.0) == "restart_failed(OSError)"
    lines_before = retry_log.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == 1
    assert sup2.step_once(now=135.0) == "restart_failed(OSError)"
    lines_after = retry_log.read_text(encoding="utf-8").splitlines()
    assert len(lines_after) == 2
    assert "(+2 suppressed)" in lines_after[-1]
    assert sup2.step_once(now=140.0) == "restarted_after_crash(retry)"
    assert sup2.viewer_proc is not None
    assert restarted_urls == [sup2.viewer_url]


def test_worker_mode_fallback_drops_rerun_logs_without_memory_growth_and_saves_tactile_recordings(
    tmp_path: Path, monkeypatch
):
    instances: List[Any] = []

    class _ExplodingSupervisor:
        def __init__(self, *a, **kw):
            self.started = False
            self.closed = False
            self.log_path = kw.get("log_path")
            instances.append(self)

        def start(self, r, app_id: str) -> bool:
            self.started = True
            raise RuntimeError("gRPC connection severed: rerun+http://127.0.0.1:9876/relay")

        def close(self) -> None:
            self.closed = True

    def _severed_fallback(*a, **kw):
        raise RuntimeError("gRPC connection severed: rerun+http://127.0.0.1:9876/relay")

    zero_pts = [(0, 0, 0)] * 85
    hot_pts = [(0, 0, 12)] * 10 + [(0, 0, 0)] * 75
    scripted = []
    for _ in range(25):
        scripted.append(
            ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
        )
    for _ in range(20):
        scripted.append(
            ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
        )
    for fz in (0.7, 1.3, 2.0, 2.5, 2.6, 2.5, 2.4, 2.2, 1.8, 1.3, 0.8, 0.5):
        scripted.append(
            ({"Thumb-Tip": (0.05, 0.0, fz), "Index-Tip": (-0.05, 0.0, fz * 0.95)}, {"Thumb-Tip": hot_pts, "Index-Tip": hot_pts})
        )
    for _ in range(20):
        scripted.append(
            ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
        )

    class _FakeBoardWorker:
        port = "/dev/fake_paxini_0"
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

    orig_ctrl_init = wm.WorkerModeController.__init__

    def _fast_ctrl_init(self, *a, **kw):
        orig_ctrl_init(self, *a, **kw)
        self.calibration.min_samples = 5
        self.calibration.min_duration_s = 0.05
        self.cfg = wm.WorkerQualityConfig(
            min_pinch_s=0.25,
            release_debounce_s=0.10,
            feedback_hold_s=0.05,
            guided_hold_s=0.0,
        )

    clock = {"t": 0.0}

    def _step_mono() -> float:
        clock["t"] += 0.03
        return clock["t"]

    fake_worker = _FakeBoardWorker()
    home = tmp_path / "home_severed_saved"
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(wm, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(ui, "ensure_rerun_on_path", lambda: None)
    monkeypatch.setattr(ui, "_require_rerun_executable", lambda: Path("rerun.exe"))
    monkeypatch.setattr(ui, "WindowsRerunViewerSupervisor", _ExplodingSupervisor)
    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", _severed_fallback)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: ["/dev/fake_paxini_0"])
    monkeypatch.setattr(
        tm,
        "_open_boards",
        lambda ports, baud, cal: (
            [fake_worker],
            [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip")],
            {"Thumb-Tip": (fake_worker, "Thumb-Tip"), "Index-Tip": (fake_worker, "Index-Tip")},
            {"Thumb-Tip": 85, "Index-Tip": 85},
        ),
    )
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    monkeypatch.setattr(wm.WorkerModeController, "__init__", _fast_ctrl_init)
    monkeypatch.setattr(wm.time, "monotonic", _step_mono)
    monkeypatch.setattr(wm.time, "sleep", lambda _s: None)

    rc = wm.run_worker_mode(
        worker_home=home,
        no_sync=True,
        audio=False,
        voice=False,
        controls=False,
        language_selector=False,
        lang="id",
        batch_qr="PROD=white_sandwich_bread|BATCH=B20270101-FB|COND=verified_fresh|TARGET=20",
        physical_bag_id="toko_live_01-BKG05-L02-P01",
        exploration_action="P2",
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        duration=25.0,
    )
    try:
        assert rc == 0
        assert len(instances) == 1
        assert instances[0].started is True
        assert instances[0].closed is True
        assert rr.is_enabled() is False

        paths = WorkerPaths(home)
        sup_log = paths.logs_dir / "rerun_supervisor.log"
        assert sup_log.is_file()
        assert "Rerun viewer connection failed" in sup_log.read_text(encoding="utf-8")

        saved_npz = list(paths.shifts_dir.rglob("*.npz"))
        saved_meta = list(paths.shifts_dir.rglob("*_meta.json"))
        assert len(saved_npz) >= 1
        assert len(saved_meta) >= 1

        img = np.zeros((256, 256, 3), dtype=np.uint8)
        rr.set_time("session_s", duration=0.0)
        rr.log("worker/mem_probe", rr.Image(img))
        gc.collect()
        proc = psutil.Process(os.getpid())
        rss_before_mib = proc.memory_info().rss / (1024.0 * 1024.0)
        for i in range(2000):
            rr.set_time("session_s", duration=i * 0.01)
            rr.log("worker/mem_probe", rr.Image(img))
        gc.collect()
        rss_after_mib = proc.memory_info().rss / (1024.0 * 1024.0)
        assert (rss_after_mib - rss_before_mib) < 32.0
    finally:
        rr.init("paxini_test_reset", spawn=False)
        rr.memory_recording()
