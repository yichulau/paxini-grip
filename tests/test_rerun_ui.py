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
    """When .venv/bin/python symlinks to Homebrew Python, ensure_rerun_on_path must still find .venv/bin/rerun."""
    import os
    import shutil

    brew_bin = tmp_path / "homebrew" / "bin"
    brew_bin.mkdir(parents=True)
    brew_py = brew_bin / "python3.14"
    brew_py.write_text("#!/bin/sh\n", encoding="utf-8")
    brew_py.chmod(0o755)

    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(brew_py)
    venv_rerun = venv_bin / "rerun"
    venv_rerun.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_rerun.chmod(0o755)

    env = {"PATH": "/usr/bin:/bin"}
    added = rerun_ui.ensure_rerun_on_path(executable=venv_py, env=env)
    assert str(venv_bin) in env["PATH"].split(os.pathsep) or str(venv_bin.resolve()) in env["PATH"].split(os.pathsep)
    assert added
    found = shutil.which("rerun", path=env["PATH"])
    assert found is not None
    assert os.path.samefile(found, venv_rerun)

    resolved = rerun_ui.resolve_rerun_executable(executable=venv_py, env={"PATH": "/usr/bin:/bin"})
    assert resolved is not None
    assert os.path.samefile(resolved, venv_rerun)


def test_resolve_rerun_executable_env_override_and_missing_error(tmp_path):
    """RERUN_CLI_PATH override wins; missing executable produces a clear actionable FileNotFoundError."""
    custom_bin = tmp_path / "custom" / "rerun"
    custom_bin.parent.mkdir(parents=True)
    custom_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    custom_bin.chmod(0o755)

    empty_bin = tmp_path / "empty_venv" / "bin"
    empty_bin.mkdir(parents=True)
    fake_py = empty_bin / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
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
