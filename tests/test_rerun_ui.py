"""Tests for the 100% Rerun industrial Bread QA viewer."""
import numpy as np
import pytest

pytest.importorskip("rerun")

from paxini_grip import rerun_ui


def test_resolve_surface_coords_and_normals_gen4():
    coords, label = rerun_ui.resolve_surface_coords(85)
    assert coords.shape[0] >= 85 and coords.shape[1] == 3
    assert "PXSR-STDDP03E" in label or "85" in label
    normals = rerun_ui.compute_dome_normals(coords)
    assert normals.shape == coords.shape
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)


def test_compute_contact_metrics():
    coords, _ = rerun_ui.resolve_surface_coords(85)
    pts = [(0, 0, 0)] * 80 + [(1, -1, 4)] * 5
    m = rerun_ui.compute_contact_metrics(coords, 0.2, -0.1, 2.0, pts, 85)
    assert m["fz_n"] == pytest.approx(2.0)
    assert m["shear_n"] == pytest.approx(np.hypot(0.2, -0.1))
    assert m["area_mm2"] > 8.0  # 5 active taxels * ~2.08 mm²
    assert m["peak_kpa"] > 100.0  # 0.4 N on ~2.08 mm² ≈ 192 kPa


def test_build_blueprint_three_column_industrial():
    bp = rerun_ui.build_blueprint([("Ring-Tip", "ring_tip"), ("Little-Tip", "little_tip")])
    assert bp is not None


def test_score_press_episode_and_markdown():
    # Stale: high force, smooth unloading ramp must NOT trigger crackle drops
    stale = {
        "Ring-Tip": [(0.0, 0.0, x, 40.0) for x in (0.5, 1.5, 2.5, 3.4, 3.4, 2.0, 0.5)],
        "Little-Tip": [(0.0, 0.0, x, 38.0) for x in (0.5, 1.4, 2.4, 3.2, 3.2, 1.9, 0.4)],
    }
    v, s = rerun_ui.score_press_episode(stale, recovery_override=0.65)
    assert v["code"] == "REJECT" and s["crackle"] == 0.0 and s["peak_area"] == pytest.approx(39.0)

    # Hollow cavity: big L/R mismatch
    hollow = {
        "Ring-Tip": [(0.1, 0.0, x, 65.0) for x in (0.3, 0.9, 1.5, 1.5, 0.8, 0.3)],
        "Little-Tip": [(0.1, 0.0, x, 15.0) for x in (0.1, 0.2, 0.35, 0.35, 0.2, 0.1)],
    }
    v2, s2 = rerun_ui.score_press_episode(hollow, recovery_override=0.80)
    assert v2["code"] == "WARN"

    s["id"], s2["id"] = "#1", "#2"
    md = rerun_ui.format_qa_markdown([s, s2], v2)
    assert "WARN — Hollow / Uneven Crumb" in md and "Yield:" in md


def test_ensure_rerun_on_path_preserves_symlinked_venv_bin_dir(tmp_path):
    """When a venv python symlinks to a base interpreter, ensure_rerun_on_path must still find the venv rerun binary."""
    import os
    import shutil
    import sys

    is_win = sys.platform == "win32"
    base_bin = tmp_path / ("python_base" if is_win else "homebrew") / ("Scripts" if is_win else "bin")
    base_bin.mkdir(parents=True)
    base_py = base_bin / ("python.exe" if is_win else "python3.14")
    base_py.write_text("" if is_win else "#!/bin/sh\n", encoding="utf-8")
    if not is_win:
        base_py.chmod(0o755)

    venv_bin = tmp_path / ".venv" / ("Scripts" if is_win else "bin")
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / ("python.exe" if is_win else "python")
    try:
        venv_py.symlink_to(base_py)
    except OSError:
        if not is_win:
            raise
        venv_py.write_text("", encoding="utf-8")

    rerun_name = "rerun.exe" if is_win else "rerun"
    venv_rerun = venv_bin / rerun_name
    venv_rerun.write_text("" if is_win else "#!/bin/sh\n", encoding="utf-8")
    if not is_win:
        venv_rerun.chmod(0o755)

    minimal_path = str(tmp_path / "empty_sys_bin") if is_win else "/usr/bin:/bin"
    env = {"PATH": minimal_path}
    added = rerun_ui.ensure_rerun_on_path(executable=venv_py, env=env)
    path_entries = [os.path.normcase(p) for p in env["PATH"].split(os.pathsep) if p]
    assert os.path.normcase(str(venv_bin)) in path_entries or os.path.normcase(str(venv_bin.resolve())) in path_entries
    assert added
    found = shutil.which("rerun", path=env["PATH"])
    assert found is not None
    assert os.path.samefile(found, venv_rerun)

    resolved = rerun_ui.resolve_rerun_executable(executable=venv_py, env={"PATH": minimal_path})
    assert resolved is not None
    assert os.path.samefile(resolved, venv_rerun)


def test_resolve_rerun_executable_prefers_windows_exe_in_scripts_dir(monkeypatch, tmp_path):
    """On Windows, resolve_rerun_executable prioritizes Scripts/rerun.exe over extensionless shims."""
    venv_scripts = tmp_path / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    venv_py = venv_scripts / "python.exe"
    venv_py.write_text("", encoding="utf-8")
    shim = venv_scripts / "rerun"
    shim.write_text("#!/bin/sh\n", encoding="utf-8")
    win_exe = venv_scripts / "rerun.exe"
    win_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr(rerun_ui.sys, "platform", "win32")
    assert rerun_ui._rerun_executable_names()[0] == "rerun.exe"
    resolved = rerun_ui.resolve_rerun_executable(
        executable=venv_py,
        env={"PATH": str(tmp_path / "nonexistent")},
        include_rerun_cli=False,
    )
    assert resolved is not None
    assert resolved.name == "rerun.exe"
    assert resolved == win_exe


def test_resolve_rerun_executable_env_override_and_missing_error(tmp_path):
    """RERUN_CLI_PATH override wins; missing executable produces a clear actionable FileNotFoundError."""
    import sys

    is_win = sys.platform == "win32"
    custom_bin = tmp_path / "custom" / ("rerun.exe" if is_win else "rerun")
    custom_bin.parent.mkdir(parents=True)
    custom_bin.write_text("" if is_win else "#!/bin/sh\n", encoding="utf-8")
    if not is_win:
        custom_bin.chmod(0o755)

    empty_bin = tmp_path / "empty_venv" / ("Scripts" if is_win else "bin")
    empty_bin.mkdir(parents=True)
    fake_py = empty_bin / ("python.exe" if is_win else "python")
    fake_py.write_text("" if is_win else "#!/bin/sh\n", encoding="utf-8")
    if not is_win:
        fake_py.chmod(0o755)

    # 1. Explicit RERUN_CLI_PATH wins even with minimal PATH
    found = rerun_ui.resolve_rerun_executable(
        executable=fake_py,
        env={"PATH": "/nonexistent", "RERUN_CLI_PATH": str(custom_bin)},
        include_rerun_cli=False,
    )
    assert found == custom_bin

    # 2. Missing executable raises clear FileNotFoundError (never cryptic subprocess failure)
    assert (
        rerun_ui.resolve_rerun_executable(
            executable=fake_py,
            env={"PATH": "/nonexistent"},
            include_rerun_cli=False,
        )
        is None
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        rerun_ui._require_rerun_executable(
            executable=fake_py,
            env={"PATH": "/nonexistent"},
            include_rerun_cli=False,
        )
    msg = str(exc_info.value)
    assert "Could not locate the Rerun viewer executable" in msg
    assert "RERUN_CLI_PATH" in msg


def test_connect_or_spawn_rerun_existing_fresh_and_missing(monkeypatch, tmp_path):
    """Verify _connect_or_spawn_rerun handles existing viewer, fresh spawn with executable_path, and missing binary."""
    import socket

    calls = []

    class _FakeRR:
        def init(self, app_id, spawn=False):
            calls.append(("init", app_id, spawn))

        def connect_grpc(self):
            calls.append(("connect_grpc",))

        def spawn(self, **kwargs):
            calls.append(("spawn", kwargs))

    # 1. Existing listener on 9876 + spawn=False -> connect_grpc (no spawn)
    fake_sock = type("_DummySock", (), {"__enter__": lambda self: self, "__exit__": lambda *a: False})()
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: fake_sock)
    rerun_ui._connect_or_spawn_rerun(_FakeRR(), "app_existing", spawn=False, no_viewer=False)
    assert calls == [("init", "app_existing", False), ("connect_grpc",)]

    # 2. Fresh spawn -> passes resolved executable_path explicitly
    calls.clear()
    fake_rerun = tmp_path / "rerun"
    fake_rerun.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_rerun.chmod(0o755)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(OSError("refused")))
    monkeypatch.setattr(rerun_ui, "ensure_rerun_on_path", lambda *a, **k: [])
    monkeypatch.setattr(rerun_ui, "_require_rerun_executable", lambda *a, **k: fake_rerun)
    rerun_ui._connect_or_spawn_rerun(_FakeRR(), "app_fresh", spawn=True, no_viewer=False)
    assert calls[0] == ("init", "app_fresh", False)
    assert calls[1][0] == "spawn"
    assert calls[1][1]["executable_path"] == str(fake_rerun)

    # 3. Missing executable -> raises clear FileNotFoundError before rr.spawn
    calls.clear()
    monkeypatch.setattr(
        rerun_ui,
        "_require_rerun_executable",
        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("Could not locate the Rerun viewer executable")),
    )
    with pytest.raises(FileNotFoundError, match="Could not locate the Rerun viewer executable"):
        rerun_ui._connect_or_spawn_rerun(_FakeRR(), "app_missing", spawn=True, no_viewer=False)


def test_rerun_headless_spawn_disconnect_and_reconnect_under_minimal_path():
    """Real Rerun SDK check: resolves binary under minimal PATH, spawns headless viewer, connects, exits, reconnects."""
    import socket
    import rerun as rr

    exe = rerun_ui.resolve_rerun_executable(env={"PATH": "/usr/bin:/bin"})
    assert exe is not None and exe.is_file()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    viewer = rr.Viewer.spawn(
        headless=True,
        port=port,
        executable_path=str(exe),
        detach_process=False,
    )
    try:
        rr.init("paxini_rerun_test_session_1", spawn=False)
        rr.connect_grpc(viewer.url)
        rr.log("test/ping", rr.Scalars(1.0))
        rr.disconnect()

        # Reconnect a second recording session cleanly to the existing viewer
        rr.init("paxini_rerun_test_session_2", spawn=False)
        rr.connect_grpc(viewer.url)
        rr.log("test/ping", rr.Scalars(2.0))
        rr.disconnect()
    finally:
        viewer.quit(wait=False)
