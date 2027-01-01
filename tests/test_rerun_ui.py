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


def test_ensure_rerun_on_path_preserves_symlinked_venv_bin_dir(tmp_path, monkeypatch):
    """When .venv/bin/python symlinks to Homebrew/system Python, ensure_rerun_on_path must still find .venv/bin/rerun."""
    import os
    import shutil
    import sys
    from pathlib import Path

    brew_bin = tmp_path / "homebrew" / "bin"
    brew_bin.mkdir(parents=True)
    brew_py = brew_bin / ("python3.14.exe" if sys.platform == "win32" else "python3.14")
    brew_py.write_text("#!/bin/sh\n", encoding="utf-8")
    brew_py.chmod(0o755)

    venv_bin = tmp_path / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / ("python.exe" if sys.platform == "win32" else "python")
    try:
        venv_py.symlink_to(brew_py)
    except OSError:
        # Windows hosts without SeCreateSymbolicLinkPrivilege: simulate symlink dereferencing.
        venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
        orig_resolve = Path.resolve

        def fake_resolve(self, strict=False):
            if os.path.normcase(os.path.abspath(str(self))) == os.path.normcase(os.path.abspath(str(venv_py))):
                return orig_resolve(brew_py, strict=strict)
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", fake_resolve)

    rerun_name = "rerun.exe" if sys.platform == "win32" else "rerun"
    venv_rerun = venv_bin / rerun_name
    venv_rerun.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_rerun.chmod(0o755)

    env = {"PATH": "/usr/bin"}
    added = rerun_ui.ensure_rerun_on_path(executable=venv_py, env=env)
    path_entries = [os.path.normcase(p) for p in env["PATH"].split(os.pathsep)]
    assert (
        os.path.normcase(str(venv_bin)) in path_entries
        or os.path.normcase(str(venv_bin.resolve())) in path_entries
    )
    assert added
    found = shutil.which("rerun", path=env["PATH"])
    assert found is not None
    assert os.path.samefile(found, venv_rerun)


def test_ensure_rerun_on_path_checks_sys_prefix_when_executable_omitted(tmp_path, monkeypatch):
    """When executable=None, ensure_rerun_on_path also inspects sys.prefix/{bin,Scripts}."""
    import os
    import sys

    prefix = tmp_path / "custom_venv"
    prefix_bin = prefix / ("Scripts" if sys.platform == "win32" else "bin")
    prefix_bin.mkdir(parents=True)

    sys_bin = tmp_path / "system" / "bin"
    sys_bin.mkdir(parents=True)
    sys_py = sys_bin / ("python.exe" if sys.platform == "win32" else "python")
    sys_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "executable", str(sys_py))
    monkeypatch.setattr(sys, "prefix", str(prefix))

    env = {"PATH": "/usr/bin"}
    added = rerun_ui.ensure_rerun_on_path(env=env)
    path_entries = [os.path.normcase(p) for p in env["PATH"].split(os.pathsep)]
    assert os.path.normcase(str(prefix_bin)) in path_entries
    assert added
