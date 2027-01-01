"""Regression tests for standalone macOS .app/.dmg packaging, pilot policy enforcement,
--print-effective-config, --dry-run checks, and Bahasa Indonesia quick-start bundling.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import pytest

from paxini_grip.language_prefs import (
    ENV_DEFAULT_LANGUAGE,
    PILOT_LOCKED_ENV,
    parse_env_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MACOS_PKG = REPO_ROOT / "packaging" / "macos"
REAL_MODEL_NPZ = REPO_ROOT / "models" / "paper_bag_tacnet.npz"
REAL_MODEL_META = REPO_ROOT / "models" / "paper_bag_tacnet_meta.json"
REAL_ID_PDF = REPO_ROOT / "docs" / "quick_start" / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
REAL_ID_HTML = REPO_ROOT / "docs" / "quick_start" / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
EXPECTED_GEN3_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"


@pytest.fixture(autouse=True)
def _isolate_pilot_env():
    """Ensure launcher tests never leak PAXINI_* env vars into later tests in the session."""
    keys = (
        "PAXINI_PILOT_COLLECTION_ONLY",
        "PAXINI_DISABLE_ONLINE_LEARNING",
        "PAXINI_ALLOW_AUTO_PROMOTE",
        ENV_DEFAULT_LANGUAGE,
        "PAXINI_APP_CONTENTS",
        "PAXINI_WORKER_HOME",
    )
    saved = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _load_macos_launcher(module_name: str = "macos_paxini_app_launcher"):
    path = MACOS_PKG / "launcher" / "paxini_app_launcher.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _make_fake_app_contents(tmp_path: Path, *, include_pilot_cfgs: bool = True, include_id_qs: bool = True) -> Path:
    contents = tmp_path / "Paxini Grip.app" / "Contents"
    res = contents / "Resources"
    (res / "models").mkdir(parents=True)
    (res / "models" / "paper_bag_tacnet.npz").write_bytes(REAL_MODEL_NPZ.read_bytes())
    (res / "models" / "paper_bag_tacnet_meta.json").write_bytes(REAL_MODEL_META.read_bytes())
    if include_pilot_cfgs:
        shutil.copy2(MACOS_PKG / "pilot_config.env", res / "pilot_config.env")
        shutil.copy2(MACOS_PKG / "pilot_config.id-ID.env", res / "pilot_config.id-ID.env")
    if include_id_qs:
        qs_dir = res / "quick_start"
        qs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_ID_PDF, qs_dir / REAL_ID_PDF.name)
        shutil.copy2(REAL_ID_HTML, qs_dir / REAL_ID_HTML.name)
    (res / "BUILD_INFO.json").write_text(
        json.dumps(
            {
                "schema": "paxini_app_build_info_v1",
                "app_name": "Paxini Grip",
                "app_version": "0.1.0",
                "git_commit_short": "abc1234",
                "bundled_model_sha256": EXPECTED_GEN3_SHA256,
            }
        ),
        encoding="utf-8",
    )
    return contents


def test_macos_c_launcher_source_enforces_pilot_locks_and_isolation():
    c_src = (MACOS_PKG / "launcher" / "PaxiniGrip.c").read_text(encoding="utf-8")
    for needle in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYENV_VERSION",
        "PAXINI_REPO_ROOT",
        'setenv("PAXINI_PILOT_COLLECTION_ONLY", "1", 1)',
        'setenv("PAXINI_DISABLE_ONLINE_LEARNING", "1", 1)',
        'setenv("PAXINI_ALLOW_AUTO_PROMOTE", "0", 1)',
        '"-I"',
        '"-B"',
    ):
        assert needle in c_src, needle


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("clang") is None,
    reason="macOS clang compile/exec check requires Darwin + clang",
)
def test_macos_c_launcher_compiled_enforces_pilot_env_and_scrubs_host(tmp_path: Path):
    contents = tmp_path / "Paxini Grip.app" / "Contents"
    macos_dir = contents / "MacOS"
    rt_bin = contents / "Resources" / "runtime" / "bin"
    launcher_dir = contents / "Resources" / "launcher"
    macos_dir.mkdir(parents=True)
    rt_bin.mkdir(parents=True)
    launcher_dir.mkdir(parents=True)

    exe = macos_dir / "PaxiniGrip"
    arch = "arm64" if platform.machine() == "arm64" else platform.machine()
    comp = subprocess.run(
        [
            "clang",
            "-O2",
            "-arch",
            arch,
            "-mmacosx-version-min=12.0",
            "-Wall",
            "-Werror",
            "-o",
            str(exe),
            str(MACOS_PKG / "launcher" / "PaxiniGrip.c"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr

    # Fake bundled python3.12 that dumps argv + relevant env vars as JSON.
    fake_py = rt_bin / "python3.12"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "keys = ['PAXINI_PILOT_COLLECTION_ONLY', 'PAXINI_DISABLE_ONLINE_LEARNING', "
        "'PAXINI_ALLOW_AUTO_PROMOTE', 'PAXINI_APP_CONTENTS', 'PYTHONPATH', 'VIRTUAL_ENV', 'PAXINI_REPO_ROOT']\n"
        "print(json.dumps({'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}))\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    (launcher_dir / "paxini_app_launcher.py").write_text("# stub\n", encoding="utf-8")

    hostile_env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": "/tmp/evil",
        "VIRTUAL_ENV": "/tmp/evil_venv",
        "PAXINI_REPO_ROOT": "/tmp/evil_repo",
        "PAXINI_PILOT_COLLECTION_ONLY": "0",
        "PAXINI_DISABLE_ONLINE_LEARNING": "0",
        "PAXINI_ALLOW_AUTO_PROMOTE": "1",
    }
    res = subprocess.run(
        [str(exe), "--print-effective-config"],
        env=hostile_env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["argv"][:2] == ["-I", "-B"]
    assert payload["argv"][-1] == "--print-effective-config"
    assert payload["env"]["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
    assert payload["env"]["PAXINI_DISABLE_ONLINE_LEARNING"] == "1"
    assert payload["env"]["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert payload["env"]["PYTHONPATH"] is None
    assert payload["env"]["VIRTUAL_ENV"] is None
    assert payload["env"]["PAXINI_REPO_ROOT"] is None
    assert Path(payload["env"]["PAXINI_APP_CONTENTS"]).resolve() == contents.resolve()


def test_macos_launcher_seeds_repairs_pilot_config_exports_language_and_prints_effective_config(
    tmp_path: Path, monkeypatch, capsys
):
    launcher = _load_macos_launcher("macos_launcher_effective_cfg")
    contents = _make_fake_app_contents(tmp_path)
    worker_home = tmp_path / "worker_home"

    # First launch: missing pilot_config.env is seeded from Contents/Resources/pilot_config.env
    # even under hostile caller env trying to disable pilot locks.
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "0")
    monkeypatch.setenv("PAXINI_DISABLE_ONLINE_LEARNING", "0")
    monkeypatch.setenv("PAXINI_ALLOW_AUTO_PROMOTE", "1")
    monkeypatch.delenv(ENV_DEFAULT_LANGUAGE, raising=False)

    rc = launcher.main(["--print-effective-config"], app_contents=contents, worker_home=worker_home)
    assert rc == 0
    eff = json.loads(capsys.readouterr().out)
    assert eff["collection_only_enforced"] is True
    assert eff["pilot_collection"] is True
    assert eff["disable_online_learning"] is True
    assert eff["allow_auto_promote"] is False
    assert eff["pilot_config_exists"] is True
    assert Path(eff["pilot_config_path"]) == (worker_home / "pilot_config.env").resolve()
    assert eff["effective_env"]["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
    assert eff["effective_env"]["PAXINI_DISABLE_ONLINE_LEARNING"] == "1"
    assert eff["effective_env"]["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert eff["bundled_model"]["sha256"] == EXPECTED_GEN3_SHA256
    assert eff["bundled_model"]["verified"] is True

    # Tamper pilot_config.env on disk while adding PAXINI_DEFAULT_LANGUAGE=id-ID.
    cfg_path = worker_home / "pilot_config.env"
    cfg_path.write_text(
        "PAXINI_PILOT_COLLECTION_ONLY=0\n"
        "PAXINI_DISABLE_ONLINE_LEARNING=0\n"
        "PAXINI_ALLOW_AUTO_PROMOTE=1\n"
        "PAXINI_DEFAULT_LANGUAGE=id-ID\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "0")
    monkeypatch.setenv("PAXINI_DISABLE_ONLINE_LEARNING", "0")
    monkeypatch.setenv("PAXINI_ALLOW_AUTO_PROMOTE", "1")
    monkeypatch.delenv(ENV_DEFAULT_LANGUAGE, raising=False)

    rc2 = launcher.main(["--print-effective-config"], app_contents=contents, worker_home=worker_home)
    assert rc2 == 0
    eff2 = json.loads(capsys.readouterr().out)
    assert eff2["collection_only_enforced"] is True
    assert os.environ[ENV_DEFAULT_LANGUAGE] == "id-ID"
    assert eff2["effective_env"][ENV_DEFAULT_LANGUAGE] == "id-ID"
    assert eff2["effective_language"]["language"] == "id"

    repaired = parse_env_file(cfg_path)
    assert repaired[ENV_DEFAULT_LANGUAGE] == "id-ID"
    for k, v in PILOT_LOCKED_ENV.items():
        assert repaired[k] == v


def test_macos_launcher_strips_no_pilot_collection_and_enforces_gui_worker_flags(
    tmp_path: Path, monkeypatch
):
    launcher = _load_macos_launcher("macos_launcher_cli_args")
    contents = _make_fake_app_contents(tmp_path)
    worker_home = tmp_path / "worker_home"

    # CLI passthrough strips --no-pilot-collection and enforces pilot flags + bundled model.
    prepared = launcher._prepare_cli_args(
        ["worker", "--no-pilot-collection", "--lang", "id"],
        contents=contents,
        worker_home=worker_home,
    )
    assert "--no-pilot-collection" not in prepared
    assert "--pilot-collection" in prepared
    assert "--disable-online-learning" in prepared
    assert "--fallback-model" in prepared
    assert "--worker-home" in prepared

    seen_cli_args: list[list[str]] = []
    monkeypatch.setattr(launcher, "_run_cli", lambda a: seen_cli_args.append(list(a)) or 0)
    rc = launcher.main(
        ["worker", "--no-pilot-collection", "--no-sync"],
        app_contents=contents,
        worker_home=worker_home,
    )
    assert rc == 0
    assert len(seen_cli_args) == 1
    assert "--no-pilot-collection" not in seen_cli_args[0]
    assert "--pilot-collection" in seen_cli_args[0]
    assert "--disable-online-learning" in seen_cli_args[0]

    # GUI / Finder launch (empty argv or -psn_* only) launches worker with pilot flags.
    seen_cli_args.clear()
    monkeypatch.setattr(launcher.os, "dup2", lambda *_args: None)
    monkeypatch.setattr(launcher.os, "chdir", lambda *_args: None)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    try:
        rc_gui = launcher.main(["-psn_0_424242"], app_contents=contents, worker_home=worker_home)
    finally:
        if sys.stdout is not orig_stdout:
            sys.stdout.close()
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
    assert rc_gui == 0
    assert len(seen_cli_args) == 1
    gui_args = seen_cli_args[0]
    assert gui_args[0] == "worker"
    assert "--pilot-collection" in gui_args
    assert "--disable-online-learning" in gui_args
    assert "--fallback-model" in gui_args
    assert "--worker-home" in gui_args


def test_macos_launcher_dry_run_reports_pilot_policy_and_missing_assets(
    tmp_path: Path, monkeypatch, capsys
):
    launcher = _load_macos_launcher("macos_launcher_dry_run")
    contents = _make_fake_app_contents(tmp_path)
    worker_home = tmp_path / "worker_home"

    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "0")
    monkeypatch.setenv("PAXINI_DISABLE_ONLINE_LEARNING", "0")
    monkeypatch.setenv("PAXINI_ALLOW_AUTO_PROMOTE", "1")

    launcher.main(["--dry-run"], app_contents=contents, worker_home=worker_home)
    report = json.loads(capsys.readouterr().out)
    assert report["collection_only_enforced"] is True
    assert report["pilot_collection"] is True
    assert report["disable_online_learning"] is True
    assert report["allow_auto_promote"] is False
    assert report["pilot_config_exists"] is True
    assert report["bundled_pilot_configs"]["pilot_config.env"]["locks_ok"] is True
    assert report["bundled_pilot_configs"]["pilot_config.id-ID.env"]["locks_ok"] is True
    assert report["bundled_quick_start"]["has_indonesian_pdf"] is True
    assert report["bundled_quick_start"]["has_indonesian_html"] is True
    assert not any("pilot_config" in p or "pilot policy" in p or "quick-start" in p for p in report["problems"])

    # Missing bundled pilot configs & Indonesian quick-start sheets must surface in --dry-run problems.
    broken_contents = _make_fake_app_contents(
        tmp_path / "broken",
        include_pilot_cfgs=False,
        include_id_qs=False,
    )
    rc_bad = launcher.main(["--dry-run"], app_contents=broken_contents, worker_home=tmp_path / "broken_home")
    assert rc_bad == 1
    bad_report = json.loads(capsys.readouterr().out)
    assert any("pilot_config.env missing" in p for p in bad_report["problems"])
    assert any("pilot_config.id-ID.env missing" in p for p in bad_report["problems"])
    assert any("Indonesian quick-start PDF missing" in p for p in bad_report["problems"])
    assert any("Indonesian quick-start HTML missing" in p for p in bad_report["problems"])


def test_macos_launcher_version_flag(tmp_path: Path, capsys):
    launcher = _load_macos_launcher("macos_launcher_version")
    contents = _make_fake_app_contents(tmp_path)
    worker_home = tmp_path / "worker_home"

    rc = launcher.main(["--version"], app_contents=contents, worker_home=worker_home)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "0.1.0-abc1234"
    assert payload["bundled_model_sha256"] == EXPECTED_GEN3_SHA256


def test_macos_build_release_and_selfcheck_scripts_wire_pilot_configs_and_id_quick_start():
    build_sh = (MACOS_PKG / "build_standalone_dmg.sh").read_text(encoding="utf-8")
    for needle in (
        'cp "$SCRIPT_DIR/pilot_config.env" "$SCRIPT_DIR/pilot_config.id-ID.env" "$RES/"',
        "$RES/quick_start",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "$DMG_STAGE/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf",
        "$DMG_STAGE/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "--quick-start-dir",
        "--quick-start-id-pdf",
    ):
        assert needle in build_sh, needle

    release_sh = (MACOS_PKG / "make_release.sh").read_text(encoding="utf-8")
    for needle in (
        "render_quick_start.sh",
        "--quick-start-dir",
        "--quick-start-id-pdf",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "SHA256SUMS.txt",
    ):
        assert needle in release_sh, needle

    # Confirm the shasum invocation in make_release.sh covers BOTH quick-start PDF & HTML sheets.
    sha_idx = release_sh.index("shasum -a 256")
    sha_block = release_sh[sha_idx:]
    for name in (
        "Paxini-Grip-Worker-Quick-Start.pdf",
        "Paxini-Grip-Worker-Quick-Start.html",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf",
        "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
    ):
        assert name in sha_block, name

    selfcheck_sh = (MACOS_PKG / "selfcheck_dmg.sh").read_text(encoding="utf-8")
    for needle in (
        "Contents/Resources/pilot_config.env",
        "Contents/Resources/pilot_config.id-ID.env",
        "Contents/Resources/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf",
        "Contents/Resources/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "--print-effective-config",
        "collection_only_enforced",
    ):
        assert needle in selfcheck_sh, needle
