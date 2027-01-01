from __future__ import annotations

from pathlib import Path
from typing import Any, List
import numpy as np
import pytest

from paxini_grip import rerun_ui
from paxini_grip.rerun_ui import (
    WindowsRerunViewerSupervisor,
    WorkerRerunHud,
    _image_entity,
    log_finger_frame,
)
from paxini_grip.worker_mode import AudioFeedback, SyncStatusTracker


class _FakeProc:
    def __init__(self, pid: int, rc=None):
        self.pid = pid
        self._rc = rc
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        if self._rc is None:
            self._rc = 0

    def wait(self, timeout=None):
        return self._rc

    def kill(self):
        self.killed = True
        self._rc = -9


def test_windows_viewer_supervisor_survives_dx12_oom_crash_and_never_uses_gl(tmp_path):
    """Non-zero viewer exit (DX12 OOM code 102) respawns ONLY rerun.exe with --renderer=dx12."""
    spawned: List[tuple[List[str], _FakeProc]] = []
    restarted_urls: List[str] = []

    def fake_popen(cmd, **kw):
        p = _FakeProc(pid=1000 + len(spawned))
        spawned.append((list(cmd), p))
        return p

    sup = WindowsRerunViewerSupervisor(
        tmp_path / "rerun.exe",
        relay_port=19876,
        viewer_port=19877,
        popen_fn=fake_popen,
        rss_fn=lambda _pid: 300.0,
        avail_ram_fn=lambda: 3200.0,
        wait_ready_fn=lambda _port, _t: True,
        on_viewer_restarted=lambda url: restarted_urls.append(url),
    )

    class _StubRR:
        def __init__(self):
            self.inits = []
            self.connects = []

        def init(self, app_id, spawn=False):
            self.inits.append((app_id, spawn))

        def connect_grpc(self, url):
            self.connects.append(url)

    rr = _StubRR()
    assert sup.start(rr, "paxini_worker_mode_v3") is True
    assert len(spawned) == 2
    assert "--serve-relay" in spawned[0][0]
    assert "--renderer=dx12" in spawned[1][0]
    assert not any("=gl" in arg for arg in spawned[1][0])

    # Simulate DX12 OOM crash (exit code 102) on viewer process
    spawned[1][1]._rc = 102
    ev = sup.step_once()
    assert ev == "restarted_after_crash(rc=102)"
    assert sup.user_closed is False
    assert sup.restart_count == 1
    assert len(spawned) == 3
    assert "--renderer=dx12" in spawned[2][0]
    assert restarted_urls == [sup.viewer_url]

    # Simulate clean user window close (exit code 0)
    spawned[2][1]._rc = 0
    ev2 = sup.step_once()
    assert ev2 == "user_closed"
    assert sup.user_closed is True
    sup.close()


def test_windows_viewer_supervisor_proactive_recycle_defers_while_recording_pinch(tmp_path):
    """Proactive RAM recycle waits until is_busy() is False so active pinches are never interrupted."""
    spawned: List[_FakeProc] = []
    busy_state = {"recording": True}
    rss_state = {"mb": 1350.0}

    def fake_popen(cmd, **kw):
        p = _FakeProc(pid=2000 + len(spawned))
        spawned.append(p)
        return p

    sup = WindowsRerunViewerSupervisor(
        tmp_path / "rerun.exe",
        relay_port=19886,
        viewer_port=19887,
        soft_rss_limit_mib=1200.0,
        min_uptime_before_soft_recycle_s=60.0,
        is_busy=lambda: busy_state["recording"],
        popen_fn=fake_popen,
        rss_fn=lambda _pid: rss_state["mb"],
        avail_ram_fn=lambda: 2000.0,
        wait_ready_fn=lambda _port, _t: True,
    )

    class _StubRR:
        def init(self, *a, **k):
            pass

        def connect_grpc(self, *a, **k):
            pass

    assert sup.start(_StubRR(), "paxini_worker_mode_v3") is True
    t_after = sup.viewer_started_at + 120.0

    # While mid-pinch, recycle MUST be deferred
    ev_busy = sup.step_once(now=t_after)
    assert ev_busy is not None and ev_busy.startswith("deferred_busy:")
    assert sup.recycle_count == 0
    assert len(spawned) == 2

    # Once pinch finishes, recycle proceeds cleanly
    busy_state["recording"] = False
    ev_idle = sup.step_once(now=t_after + 1.0)
    assert ev_idle is not None and ev_idle.startswith("recycled:viewer_rss_soft")
    assert sup.recycle_count == 1
    assert sup.restart_count == 1
    assert len(spawned) == 3
    sup.close()


def test_log_finger_frame_optimizations_skip_idle_churn_and_extra_signals():
    """Change-gated state_cache + static positions + min_arrow_lsb dramatically cut 3D log churn."""

    class _Points3D:
        def __init__(self, **kw):
            self.kw = kw
            self.kind = "full"

        @classmethod
        def from_fields(cls, **kw):
            obj = cls(**kw)
            obj.kind = "fields"
            return obj

    class _StubRR:
        Points3D = _Points3D

        def __init__(self):
            self.logged: List[tuple[str, Any]] = []

        def Scalars(self, v):
            return ("Scalars", v)

        def Arrows3D(self, **kw):
            return ("Arrows3D", kw)

        def log(self, path, obj, **kw):
            self.logged.append((path, obj))

    rr = _StubRR()
    coords, _ = rerun_ui.resolve_surface_coords(85)
    normals = rerun_ui.compute_dome_normals(coords)
    cache: dict = {}
    idle_pts = [(0, 0, 0)] * 85
    jitter_pts = [(0, 0, 1)] + [(0, 0, 0)] * 84
    pressed_pts = [(2, -1, 10)] + [(0, 0, 0)] * 84
    metrics = {"fz_n": 0.0, "shear_n": 0.0, "area_mm2": 0.0}

    # First idle frame logs taxels (via from_fields), skips unused shear/area, emits NO empty arrows
    log_finger_frame(
        rr, "index_tip", coords, normals, metrics, idle_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    paths1 = [p for p, _ in rr.logged]
    assert paths1 == ["signals/fz/index_tip", "sensor/index_tip/surface/taxels"]
    assert rr.logged[1][1].kind == "fields"

    # Second identical idle frame logs ONLY Fz scalar (0 GPU 3D updates!)
    rr.logged.clear()
    log_finger_frame(
        rr, "index_tip", coords, normals, metrics, idle_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    assert [p for p, _ in rr.logged] == ["signals/fz/index_tip"]

    # 1-LSB idle jitter updates taxel colors but does NOT emit Arrows3D when min_arrow_lsb=2.0
    rr.logged.clear()
    log_finger_frame(
        rr, "index_tip", coords, normals, metrics, jitter_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    assert [p for p, _ in rr.logged] == ["signals/fz/index_tip", "sensor/index_tip/surface/taxels"]

    # Real press emits taxels + Arrows3D
    rr.logged.clear()
    log_finger_frame(
        rr, "index_tip", coords, normals, {"fz_n": 1.8, "shear_n": 0.2, "area_mm2": 50.0}, pressed_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    assert [p for p, _ in rr.logged] == [
        "signals/fz/index_tip",
        "sensor/index_tip/surface/taxels",
        "sensor/index_tip/surface/arrows",
    ]

    # Release back to idle emits empty Arrows3D ONCE to clear previous arrows
    rr.logged.clear()
    log_finger_frame(
        rr, "index_tip", coords, normals, metrics, idle_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    assert [p for p, _ in rr.logged] == [
        "signals/fz/index_tip",
        "sensor/index_tip/surface/taxels",
        "sensor/index_tip/surface/arrows",
    ]
    assert len(rr.logged[2][1][1]["origins"]) == 0

    # Subsequent idle frame emits ONLY Fz scalar again (no repeated empty Arrows3D spam!)
    rr.logged.clear()
    log_finger_frame(
        rr, "index_tip", coords, normals, metrics, idle_pts,
        show_arrows=True, log_extra_signals=False, min_arrow_lsb=2.0,
        use_static_positions=True, state_cache=cache,
    )
    assert [p for p, _ in rr.logged] == ["signals/fz/index_tip"]


def test_image_entity_uses_jpeg_compression_when_supported():
    class _Compressible:
        def __init__(self, img):
            self.img = img
            self.quality = None

        def compress(self, jpeg_quality=85):
            self.quality = jpeg_quality
            return ("compressed", jpeg_quality)

    class _RR:
        Image = _Compressible

    out = _image_entity(_RR(), np.zeros((16, 16, 3), dtype=np.uint8), jpeg_quality=82)
    assert out == ("compressed", 82)


def test_windows_slim_runtime_removes_broken_scripts_rerun_shim(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "packaging" / "windows" / "build_standalone_windows.py"
    spec = importlib.util.spec_from_file_location("paxini_build_win_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rt = tmp_path / "runtime"
    scripts_exe = rt / "Scripts" / "rerun.exe"
    native_exe = rt / "Lib" / "site-packages" / "rerun_cli" / "rerun.exe"
    scripts_exe.parent.mkdir(parents=True)
    native_exe.parent.mkdir(parents=True)
    scripts_exe.write_bytes(b"broken-pip-shim")
    native_exe.write_bytes(b"native-rust-rerun")

    mod._slim_windows_runtime(rt)
    assert not scripts_exe.exists(), "Scripts/rerun.exe pip shim must be pruned when rerun_cli/rerun.exe exists"
    assert native_exe.exists(), "Native rerun_cli/rerun.exe must be preserved"


def test_windows_resolve_rerun_executable_prefers_native_rerun_cli_over_scripts_shim(monkeypatch, tmp_path):
    import types

    rt = tmp_path / "runtime"
    scripts_exe = rt / "Scripts" / "rerun.exe"
    native_dir = rt / "Lib" / "site-packages" / "rerun_cli"
    native_exe = native_dir / "rerun.exe"
    py_exe = rt / "python.exe"
    scripts_exe.parent.mkdir(parents=True)
    native_dir.mkdir(parents=True)
    scripts_exe.write_bytes(b"shim")
    native_exe.write_bytes(b"native")
    py_exe.write_bytes(b"py")

    fake_cli = types.ModuleType("rerun_cli")
    fake_cli.__file__ = str(native_dir / "__init__.py")
    monkeypatch.setitem(__import__("sys").modules, "rerun_cli", fake_cli)
    monkeypatch.setattr(rerun_ui.sys, "platform", "win32")
    monkeypatch.setattr(rerun_ui.sys, "executable", str(py_exe))
    monkeypatch.setattr(rerun_ui.sys, "prefix", str(rt))

    resolved = rerun_ui.resolve_rerun_executable(env={"PATH": ""}, include_rerun_cli=True)
    assert resolved is not None and resolved.resolve() == native_exe.resolve()


def test_bounded_worker_history_and_sync_logs_prevent_10h_ram_growth():
    audio = AudioFeedback(enabled=False)
    for _ in range(700):
        audio.play("sample_accepted")
    assert len(audio.history) <= 500

    tracker = SyncStatusTracker(enabled=True)
    for i in range(350):
        tracker.record_upload(1, note=f"shift_{i}")
    assert len(tracker.log) <= 200


def test_all_worker_phase_attribute_references_are_valid():
    """Guard against typos like WorkerPhase.RECORDING that only trigger after 60s runtime."""
    import ast
    from paxini_grip.worker_mode import WorkerPhase

    wm_path = Path(__file__).resolve().parents[1] / "paxini_grip" / "worker_mode.py"
    tree = ast.parse(wm_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "WorkerPhase"
        ):
            assert hasattr(WorkerPhase, node.attr), (
                f"Invalid WorkerPhase.{node.attr} at worker_mode.py:{node.lineno}"
            )
