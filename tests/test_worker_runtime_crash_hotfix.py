from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, List

import paxini_grip.rerun_ui as ui
import paxini_grip.tactile_mapper as tm
import paxini_grip.worker_hardware as wh
import paxini_grip.worker_mode as wm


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

        def start(self, rr, app_id: str) -> bool:
            rr.init(app_id, spawn=False)
            rr.memory_recording()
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


def test_windows_supervisor_detaches_before_killing_relay_and_retries_failed_restart(
    monkeypatch,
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

    sup = ui.WindowsRerunViewerSupervisor(
        Path("rerun.exe"),
        relay_port=19881,
        viewer_port=19882,
        popen_fn=lambda cmd, **kw: _FakeProc("relay" if "--serve-relay" in cmd else "viewer"),
        wait_ready_fn=lambda port, timeout_s: True,
    )
    monkeypatch.setattr(sup, "_launch_viewer", lambda: (_ for _ in ()).throw(OSError("dx12 failed")))
    assert sup.start(_FakeRR(), "test_app") is False
    assert "rr.disconnect" in order and "terminate:relay" in order
    assert order.index("rr.disconnect") < order.index("terminate:relay")

    launch_calls = {"n": 0}
    restarted_urls: List[str] = []

    def _flaky_popen(cmd, **kw):
        if "--serve-relay" in cmd:
            return _FakeProc("relay")
        launch_calls["n"] += 1
        if launch_calls["n"] == 1:
            raise OSError("transient viewer spawn error")
        return _FakeProc("viewer")

    sup2 = ui.WindowsRerunViewerSupervisor(
        Path("rerun.exe"),
        relay_port=19883,
        viewer_port=19884,
        popen_fn=_flaky_popen,
        wait_ready_fn=lambda port, timeout_s: True,
        on_viewer_restarted=lambda url: restarted_urls.append(url),
    )
    sup2.viewer_proc = _FakeProc("viewer", exit_code=102)
    ev1 = sup2.step_once()
    assert ev1 == "restart_failed(OSError)"
    assert sup2.viewer_proc is None
    ev2 = sup2.step_once()
    assert ev2 == "restarted_after_crash(retry)"
    assert sup2.viewer_proc is not None
    assert restarted_urls == [sup2.viewer_url]


def test_worker_mode_survives_severed_grpc_in_supervisor_and_fallback(
    tmp_path: Path, monkeypatch
):
    instances: List[Any] = []

    class _ExplodingSupervisor:
        def __init__(self, *a, **kw):
            self.started = False
            self.closed = False
            instances.append(self)

        def start(self, rr, app_id: str) -> bool:
            self.started = True
            raise RuntimeError("gRPC connection severed: rerun+http://127.0.0.1:9876/relay")

        def close(self) -> None:
            self.closed = True

    def _severed_fallback(*a, **kw):
        raise RuntimeError("gRPC connection severed: rerun+http://127.0.0.1:9876/relay")

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(wm, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(ui, "ensure_rerun_on_path", lambda: None)
    monkeypatch.setattr(ui, "_require_rerun_executable", lambda: Path("rerun.exe"))
    monkeypatch.setattr(ui, "WindowsRerunViewerSupervisor", _ExplodingSupervisor)
    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", _severed_fallback)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: [])
    monkeypatch.setattr(wh, "list_ports", lambda: [])

    rc = wm.run_worker_mode(
        worker_home=tmp_path / "home_severed",
        no_sync=True,
        audio=False,
        voice=False,
        controls=False,
        duration=0.2,
    )
    assert rc == 0
    assert len(instances) == 1
    assert instances[0].started is True
    assert instances[0].closed is True
