"""Comprehensive cross-platform & Windows x64 compatibility and packaging tests.

Covers:
  1. Windows USB-C / serial COM* port discovery (PaXini VID/PID 28E9:018A, FTDI, CP210x,
     CH340, USB-CDC heuristics, Bluetooth/ACPI/AMT filtering, numeric COM sorting, and
     `detect_paxini_ports()` / `detect_paxini_port()` returning COM*).
  2. Native Windows offline TTS discovery (SAPI5 + WinRT/OneCore voices for en-US / id-ID /
     zh-CN / ms-MY), voice selection without cross-language fallback, graceful offline earcon
     fallback, Base64 shell-injection immunity, CREATE_NO_WINDOW invocation, and `winsound`
     earcons in `AudioFeedback`.
  3. Windows paths (`%LOCALAPPDATA%\\PaxiniGrip`), non-admin symlink-fallback atomic release
     pointers (`WinError 1314` simulation) in `ModelReleaseManager`, and bundled `rerun.exe`
     PATH resolution in `ensure_rerun_on_path()`.
  4. Collection-Only Pilot persistence, tamper repair, and hostile env override resistance.
  5. Windows standalone packaging assets (`PaxiniGrip.c`, `paxini_app_launcher.py`,
     `paxini_grip.iss`, `build_standalone_windows.py`, `verify_windows_installer.py`,
     `pilot_config.env`, `ADMIN_PROVISIONING.md`, and GitHub Actions workflow).
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from paxini_grip.i18n import CATALOG
from paxini_grip.language_prefs import (
    ENV_DEFAULT_LANGUAGE,
    PILOT_LOCKED_ENV,
    enforce_pilot_collection_env,
    ensure_pilot_config,
    parse_env_file,
    resolve_worker_language,
    set_admin_default_language,
)
from paxini_grip.rerun_ui import ensure_rerun_on_path
from paxini_grip.sensor import detect_paxini_port
from paxini_grip.tactile_mapper import detect_paxini_ports
from paxini_grip.transport import PortInfo
from paxini_grip.voice_guidance import (
    FALLBACK_EARCONS,
    REQUIRED_INDONESIAN_PHRASES,
    REQUIRED_VOICE_KEYS,
    WINDOWS_CREATE_NO_WINDOW,
    WINDOWS_TTS_SPEAK_PS,
    InstalledVoice,
    SpokenGuidance,
    build_windows_tts_command,
    encode_windows_tts_payload,
    parse_windows_voices,
    select_voice,
    voice_install_hint,
)
from paxini_grip.worker_hardware import discover_candidate_ports
from paxini_grip.worker_lifecycle import ModelReleaseManager, WorkerPaths
from paxini_grip.worker_mode import AudioFeedback

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL_NPZ = REPO_ROOT / "models" / "paper_bag_tacnet.npz"
REAL_SOFT_MODEL_NPZ = REPO_ROOT / "models" / "soft_bread_tacnet.npz"
EXPECTED_GEN3_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"


def _load_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Windows USB-C / Serial COM* Port Detection
# ---------------------------------------------------------------------------


def test_windows_com_port_discovery_vid_pid_heuristics_and_filtering():
    ports = [
        PortInfo("COM1", "Communications Port (COM1)", "ACPI\\PNP0501\\1"),
        PortInfo("COM3", "Intel(R) Active Management Technology - SOL (COM3)", "PCI\\VEN_8086&DEV_9D3D"),
        PortInfo("COM8", "Standard Serial over Bluetooth link (COM8)", "BTHENUM\\{00001101-0000-1000-8000-00805F9B34FB}"),
        PortInfo("COM12", "USB-SERIAL CH340 (COM12)", "USB VID:PID=1A86:7523 LOCATION=1-2"),
        PortInfo("COM4", "Silicon Labs CP210x USB to UART Bridge (COM4)", "USB VID:PID=10C4:EA60 SER=0001"),
        PortInfo("COM6", "USB Serial Port (COM6)", "USB VID:PID=0403:6001 SER=FT12345"),
        PortInfo("COM10", "USB Serial Device (COM10)", "USB VID:PID=28E9:018A SER=PX002"),
        PortInfo("COM5", "Paxini__Adapter (COM5)", "USB VID:PID=28E9:018A SER=PX001"),
        PortInfo("COM15", "Generic USB-CDC Device", "USB\\VID_CAFE&PID_4001"),
    ]
    found = discover_candidate_ports(port_lister=lambda: ports)
    devices = [p.device for p, _ in found]
    confirmed = [c for _, c in found]

    # Legacy ACPI COM1, Intel AMT COM3, and Bluetooth COM8 must be excluded.
    assert "COM1" not in devices
    assert "COM3" not in devices
    assert "COM8" not in devices

    # Confirmed PaXini adapters come first in natural numeric order (COM5 before COM10),
    # followed by known USB-serial bridge VIDs (CP210x COM4, FTDI COM6, CH340 COM12),
    # then generic USB-CDC (COM15).
    assert devices == ["COM5", "COM10", "COM4", "COM6", "COM12", "COM15"]
    assert confirmed == [True, True, False, False, False, False]


def test_detect_paxini_ports_and_port_use_com_ports_on_windows(monkeypatch):
    import paxini_grip.worker_hardware as wh

    win_ports = [
        PortInfo("COM1", "Communications Port (COM1)", "ACPI\\PNP0501\\1"),
        PortInfo("COM7", "USB-SERIAL CH340 (COM7)", "USB VID:PID=1A86:7523"),
        PortInfo("COM4", "USB Serial Device (COM4)", "USB VID:PID=28E9:018A"),
    ]
    monkeypatch.setattr(wh, "list_ports", lambda: win_ports)
    assert detect_paxini_ports() == ["COM4", "COM7"]
    assert detect_paxini_port("") == "COM4"


def test_detect_paxini_ports_empty_on_windows_never_returns_posix_default(monkeypatch):
    import paxini_grip.sensor as sensor_mod
    import paxini_grip.tactile_mapper as tm_mod
    import paxini_grip.worker_hardware as wh

    monkeypatch.setattr(wh, "list_ports", lambda: [])
    monkeypatch.setattr(sensor_mod.sys, "platform", "win32")
    monkeypatch.setattr(tm_mod.sys, "platform", "win32")
    assert detect_paxini_ports() == []
    assert detect_paxini_port("") == ""


# ---------------------------------------------------------------------------
# 2. Native Windows Offline TTS & Earcon Fallback
# ---------------------------------------------------------------------------

WINDOWS_VOICES_OUTPUT = "\n".join([
    "sapi5\tMicrosoft David Desktop\ten-US",
    "sapi5\tMicrosoft Zira Desktop\ten-US",
    "sapi5\tMicrosoft Huihui Desktop\tzh-CN",
    "winrt\tMicrosoft Andika\tid-ID\tMicrosoft.Speech.Voice.Andika",
    "winrt\tMicrosoft Rizwan\tms-MY\tMicrosoft.Speech.Voice.Rizwan",
    "winrt\tMicrosoft Zira Desktop\ten-US\tMicrosoft.Speech.Voice.Zira",
])
WINDOWS_VOICES_ALL = parse_windows_voices(WINDOWS_VOICES_OUTPUT)
WINDOWS_VOICES_NO_ID = [v for v in WINDOWS_VOICES_ALL if v.locale != "id_ID"]


def test_parse_windows_voices_normalizes_locales_and_deduplicates():
    by_name = {v.name: v for v in WINDOWS_VOICES_ALL}
    assert by_name["Microsoft Zira Desktop"].locale == "en_US"
    # SAPI5 comes first and deduplicates duplicate WinRT Zira entry.
    assert by_name["Microsoft Zira Desktop"].engine == "sapi5"
    assert by_name["Microsoft Andika"].locale == "id_ID"
    assert by_name["Microsoft Andika"].engine == "winrt"
    assert by_name["Microsoft Huihui Desktop"].locale == "zh_CN"
    assert by_name["Microsoft Rizwan"].locale == "ms_MY"
    assert len(WINDOWS_VOICES_ALL) == 5


def test_windows_voice_selection_prefers_native_and_never_crosses_languages():
    assert select_voice("en-US", WINDOWS_VOICES_ALL) == "Microsoft Zira Desktop"
    assert select_voice("id-ID", WINDOWS_VOICES_ALL) == "Microsoft Andika"
    assert select_voice("zh-CN", WINDOWS_VOICES_ALL) == "Microsoft Huihui Desktop"
    assert select_voice("ms-MY", WINDOWS_VOICES_ALL) == "Microsoft Rizwan"
    # When Indonesian speech pack is missing, NEVER fall back to English or Malay voice.
    assert select_voice("id-ID", WINDOWS_VOICES_NO_ID) is None
    assert select_voice("en-US", WINDOWS_VOICES_NO_ID) == "Microsoft Zira Desktop"


def test_windows_tts_invocation_payload_escaping_and_no_shell_injection():
    dispatched: list[list[str]] = []
    guide = SpokenGuidance(
        enabled=True,
        platform="win32",
        which=lambda name: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" if "powershell" in name else None,
        env={},
        voices=WINDOWS_VOICES_ALL,
        runner=lambda argv: dispatched.append(list(argv)) or 0,
        synchronous=True,
        repeat_suppress_s=0.0,
    )

    for key in REQUIRED_VOICE_KEYS:
        assert guide.say_key(key, "id-ID") == "windows_tts"

    assert len(dispatched) == len(REQUIRED_VOICE_KEYS)
    expected_cmd = list(build_windows_tts_command(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"))
    for argv in dispatched:
        # Command line is strictly constant: zero text/voice interpolation!
        assert argv == expected_cmd
        assert argv[-1] == WINDOWS_TTS_SPEAK_PS

    # Decode Base64 payloads and verify verbatim Indonesian phrases + winrt engine.
    decoded = [json.loads(base64.b64decode(p).decode("utf-8")) for p in guide.last_payloads]
    assert [d["text"] for d in decoded] == [REQUIRED_INDONESIAN_PHRASES[k] for k in REQUIRED_VOICE_KEYS]
    assert all(d["voice"] == "Microsoft Andika" and d["engine"] == "winrt" for d in decoded)

    # Injection safety check: malicious text/voice cannot escape Base64 JSON payload.
    hostile_text = '"; Start-Process calc.exe; $(whoami) `n \'quoted\' — roti'
    b64 = encode_windows_tts_payload(voice='Bad";$(rm -rf /)', text=hostile_text, rate_wpm=170, engine="sapi5")
    assert all(ch.isascii() and (ch.isalnum() or ch in "+/=") for ch in b64)
    decoded_hostile = json.loads(base64.b64decode(b64).decode("utf-8"))
    assert decoded_hostile["text"] == hostile_text
    assert decoded_hostile["voice"] == 'Bad";$(rm -rf /)'
    assert hostile_text not in WINDOWS_TTS_SPEAK_PS


def test_windows_tts_passes_create_no_window_and_env_payload(monkeypatch):
    popen_calls = []

    class _FakeProc:
        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def fake_popen(argv, **kwargs):
        popen_calls.append((list(argv), dict(kwargs)))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    guide = SpokenGuidance(
        enabled=True,
        platform="win32",
        which=lambda name: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" if "powershell" in name else None,
        env={},
        voices=WINDOWS_VOICES_ALL,
        synchronous=True,
        repeat_suppress_s=0.0,
    )
    assert guide.say_key("pinch_bread", "en-US") == "windows_tts"
    assert len(popen_calls) == 1
    argv, kwargs = popen_calls[0]
    assert argv[-1] == WINDOWS_TTS_SPEAK_PS
    assert kwargs["creationflags"] == WINDOWS_CREATE_NO_WINDOW
    assert "start_new_session" not in kwargs
    payload = json.loads(base64.b64decode(kwargs["env"]["PAXINI_TTS_PAYLOAD_B64"]).decode("utf-8"))
    assert payload["voice"] == "Microsoft Zira Desktop"
    assert payload["engine"] == "sapi5"
    assert payload["text"] == CATALOG["en"]["pinch_bread"]


def test_windows_tts_graceful_fallback_and_install_diagnostics_when_id_missing():
    earcons_played: list[str] = []
    guide = SpokenGuidance(
        enabled=True,
        platform="win32",
        which=lambda name: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" if "powershell" in name else None,
        env={},
        voices=WINDOWS_VOICES_NO_ID,
        runner=lambda argv: 0,
        earcon_player=lambda key: earcons_played.append(key) or True,
        synchronous=True,
        repeat_suppress_s=0.0,
    )
    assert guide.voice_for("id-ID") is None
    assert guide.say_key("pinch_bread", "id-ID") == "earcon"
    assert earcons_played == ["pinch_bread"]
    # Event-only cue without fallback earcon stays silent (AudioFeedback plays its own earcon).
    assert guide.say_key("sample_recorded", "id-ID") == "silent"
    # English still speaks with SAPI5 voice on the same Windows machine.
    assert guide.say_key("pinch_bread", "en-US") == "windows_tts"

    st = guide.status()
    assert st["platform"] == "win32"
    assert st["windows_tts_available"] is True
    assert st["languages"]["id"]["voice"] is None
    assert st["languages"]["id"]["backend"] == "earcon"
    assert st["languages"]["en"]["voice"] == "Microsoft Zira Desktop"
    assert "Settings -> Time & language -> Speech" in st["install_hints"]["id"]
    assert "Indonesian" in voice_install_hint("id", platform="win32")


def test_windows_audio_feedback_uses_winsound_backend_and_respects_mute():
    win_audio = AudioFeedback(platform="win32", env={})
    assert win_audio.backend == "winsound"
    muted = AudioFeedback(platform="win32", env={"PAXINI_AUDIO": "0"})
    assert muted.backend == "silent" and muted.play("sample_accepted") is False


# ---------------------------------------------------------------------------
# 3. Windows Paths, Symlink-Fallback Release Pointers & Rerun PATH Resolution
# ---------------------------------------------------------------------------


def test_worker_paths_uses_localappdata_on_windows(tmp_path: Path, monkeypatch):
    import paxini_grip.worker_lifecycle as wl

    fake_local = tmp_path / "LocalAppData"
    monkeypatch.setattr(wl.sys, "platform", "win32")
    monkeypatch.delenv("PAXINI_WORKER_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    paths = WorkerPaths.resolve()
    assert paths.root == (fake_local / "PaxiniGrip").resolve()


def test_model_release_manager_works_without_windows_symlink_privilege(tmp_path: Path, monkeypatch):
    """Simulate non-admin Windows (WinError 1314) where os.symlink raises PermissionError."""
    import paxini_grip.worker_lifecycle as wl

    monkeypatch.setattr(wl.sys, "platform", "win32")

    def deny_symlink(*args, **kwargs):
        raise PermissionError("[WinError 1314] A required privilege is not held by the client")

    monkeypatch.setattr(wl.os, "symlink", deny_symlink)

    paths = WorkerPaths.resolve(tmp_path / "win_worker_home")
    mgr = ModelReleaseManager(paths)

    r1 = mgr.install_release(version_id="v1_gen3", model_path=REAL_MODEL_NPZ)
    assert r1.ok is True and mgr.active_version_id() == "v1_gen3"
    assert paths.current_link.is_file() and not paths.current_link.is_symlink()

    r2 = mgr.install_release(version_id="v2_soft", model_path=REAL_SOFT_MODEL_NPZ)
    assert r2.ok is True
    assert mgr.active_version_id() == "v2_soft"
    assert mgr.previous_version_id() == "v1_gen3"

    # Self-test failure must auto-rollback cleanly via pointer file.
    r_fail = mgr.install_release(
        version_id="v3_bad",
        model_path=REAL_MODEL_NPZ,
        self_test_fn=lambda _d: (False, "simulated failure"),
    )
    assert r_fail.ok is False and r_fail.rolled_back is True
    assert mgr.active_version_id() == "v2_soft"

    # Manual rollback restores v1_gen3 cleanly.
    rb = mgr.rollback()
    assert rb.ok is True and mgr.active_version_id() == "v1_gen3"

    # Active release corruption triggers automatic rollback on load_active_model.
    cur_model = mgr.active_release_dir() / "paper_bag_tacnet.npz"  # type: ignore[operator]
    cur_model.write_bytes(b"tampered")
    loaded = mgr.load_active_model(fallback_model_path=REAL_MODEL_NPZ, pull_from_hf=False)
    assert loaded.ok is True and loaded.source == "rolled_back" and loaded.version_id == "v2_soft"


def test_ensure_rerun_on_path_discovers_windows_scripts_dir(tmp_path: Path):
    rt = tmp_path / "runtime"
    scripts = rt / "Scripts"
    scripts.mkdir(parents=True)
    fake_py = rt / "python.exe"
    fake_py.write_bytes(b"")
    (scripts / "rerun.exe").write_bytes(b"")

    env = {"PATH": str(tmp_path / "system32")}
    added = ensure_rerun_on_path(executable=fake_py, env=env)
    path_entries = env["PATH"].split(os.pathsep)
    assert str(rt.resolve()) in path_entries
    assert str(scripts.resolve()) in path_entries
    assert str(scripts.resolve()) in added


# ---------------------------------------------------------------------------
# 4. Collection-Only Persistence & Tamper Resistance
# ---------------------------------------------------------------------------


def test_pilot_config_seeded_persists_repairs_tampering_and_resists_env_overrides(tmp_path: Path):
    home = tmp_path / "worker_home"
    tpl = REPO_ROOT / "packaging" / "windows" / "pilot_config.env"

    # 1. Seed from bundled Windows template on first run
    vals = ensure_pilot_config(home, seed_template=tpl, enforce_locks=True)
    assert vals == PILOT_LOCKED_ENV
    cfg_path = home / "pilot_config.env"
    assert cfg_path.is_file()

    # 2. Admin configures Bahasa Indonesia default; locks remain intact
    set_admin_default_language(home, "id-ID")
    vals2 = parse_env_file(cfg_path)
    assert vals2[ENV_DEFAULT_LANGUAGE] == "id-ID"
    for k, v in PILOT_LOCKED_ENV.items():
        assert vals2[k] == v

    # 3. Simulate tampering on disk AND hostile environment override
    cfg_path.write_text(
        "PAXINI_PILOT_COLLECTION_ONLY=0\n"
        "PAXINI_DISABLE_ONLINE_LEARNING=0\n"
        "PAXINI_ALLOW_AUTO_PROMOTE=1\n"
        "PAXINI_DEFAULT_LANGUAGE=id-ID\n",
        encoding="utf-8",
    )
    hostile_env = {
        "PAXINI_PILOT_COLLECTION_ONLY": "0",
        "PAXINI_DISABLE_ONLINE_LEARNING": "0",
        "PAXINI_ALLOW_AUTO_PROMOTE": "1",
    }
    effective = enforce_pilot_collection_env(hostile_env, worker_home=home, seed_template=tpl)
    for k, v in PILOT_LOCKED_ENV.items():
        assert hostile_env[k] == v
        assert effective[k] == v
    assert hostile_env[ENV_DEFAULT_LANGUAGE] == "id-ID"

    # Tampered file on disk must have been repaired while keeping PAXINI_DEFAULT_LANGUAGE=id-ID
    repaired = parse_env_file(cfg_path)
    assert repaired[ENV_DEFAULT_LANGUAGE] == "id-ID"
    for k, v in PILOT_LOCKED_ENV.items():
        assert repaired[k] == v

    # Language resolution still resolves Indonesian cleanly across launches
    res = resolve_worker_language(worker_home=home, env={})
    assert res.language == "id" and res.source == "pilot_config"


# ---------------------------------------------------------------------------
# 5. Windows Packaging Assets, Launcher & Verifier Checks
# ---------------------------------------------------------------------------


def test_windows_packaging_assets_and_pinned_invariants(tmp_path: Path):
    builder = _load_module("packaging/windows/build_standalone_windows.py", "build_standalone_windows")
    verifier = _load_module("packaging/windows/verify_windows_installer.py", "verify_windows_installer")
    launcher = _load_module("packaging/windows/launcher/paxini_app_launcher.py", "win_paxini_app_launcher")

    # Pinned Gen-3 SHA-256 and python-build-standalone SHA-256
    assert builder.EXPECTED_GEN3_MODEL_SHA256 == EXPECTED_GEN3_SHA256
    assert verifier.EXPECTED_GEN3_MODEL_SHA256 == EXPECTED_GEN3_SHA256
    assert launcher.EXPECTED_GEN3_MODEL_SHA256 == EXPECTED_GEN3_SHA256
    assert builder.sha256_file(REAL_MODEL_NPZ) == EXPECTED_GEN3_SHA256
    assert len(builder.PBS_SHA256) == 64
    assert "x86_64-pc-windows-msvc-install_only" in builder.PBS_FILENAME
    assert builder.installer_filename("0.1.0", "32067bb") == "Paxini-Grip-Setup-0.1.0-32067bb-win64.exe"

    # Multi-resolution Windows .ico generation works cleanly with Pillow
    ico_res = builder.generate_windows_icon(tmp_path / "icons")
    ico_p = Path(ico_res["ico"])
    assert ico_p.is_file() and ico_p.read_bytes()[:4] == b"\x00\x00\x01\x00"

    # Inno Setup script enforces zero-UAC per-user install + Desktop/Start Menu shortcuts
    iss = (REPO_ROOT / "packaging" / "windows" / "paxini_grip.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in iss
    assert r"DefaultDirName={localappdata}\Programs\Paxini Grip" in iss
    assert "PaxiniGrip.exe" in iss
    assert "{userdesktop}" in iss

    # Native C launcher scrubs host Python env, enforces collection-only locks, supports GUI + CLI
    c_src = (REPO_ROOT / "packaging" / "windows" / "launcher" / "PaxiniGrip.c").read_text(encoding="utf-8")
    for needle in (
        "PAXINI_GUI_LAUNCHER",
        "CREATE_NO_WINDOW",
        "pythonw.exe",
        "python.exe",
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PAXINI_REPO_ROOT",
        "PAXINI_PILOT_COLLECTION_ONLY",
        "PAXINI_DISABLE_ONLINE_LEARNING",
        "PAXINI_ALLOW_AUTO_PROMOTE",
        "-I -B",
    ):
        assert needle in c_src, needle

    # Pilot config templates match invariants
    for name in ("pilot_config.env", "pilot_config.id-ID.env"):
        vals = parse_env_file(REPO_ROOT / "packaging" / "windows" / name)
        assert vals["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
        assert vals["PAXINI_DISABLE_ONLINE_LEARNING"] == "1"
        assert vals["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert parse_env_file(REPO_ROOT / "packaging" / "windows" / "pilot_config.id-ID.env")[ENV_DEFAULT_LANGUAGE] == "id-ID"

    # Admin guide documents Windows paths, PowerShell commands, voice-check, and Gen-3 SHA-256
    admin = (REPO_ROOT / "packaging" / "windows" / "ADMIN_PROVISIONING.md").read_text(encoding="utf-8")
    for needle in (
        r"%LOCALAPPDATA%\PaxiniGrip",
        "PrivilegesRequired=lowest",
        "PaxiniGripCLI.exe",
        "voice-check --language id",
        "set-default-language id-ID",
        EXPECTED_GEN3_SHA256,
    ):
        assert needle in admin, needle

    # GitHub Actions workflow exists and covers required triggers/steps
    wf = (REPO_ROOT / ".github" / "workflows" / "build-windows-installer.yml").read_text(encoding="utf-8")
    for needle in (
        "windows-latest",
        "actions/upload-artifact@v4",
        "build_standalone_windows.py",
        "verify_windows_installer.py",
        "scripts/verify_repo.py",
        "GITHUB_STEP_SUMMARY",
        "SHA256SUMS.txt",
        "BUILD_INFO.json",
    ):
        assert needle in wf, needle


def test_windows_launcher_version_effective_config_and_override_resistance(tmp_path: Path, monkeypatch, capsys):
    launcher = _load_module("packaging/windows/launcher/paxini_app_launcher.py", "win_paxini_app_launcher_run")

    app_root = tmp_path / "app"
    res = app_root / "resources"
    (res / "models").mkdir(parents=True)
    (res / "models" / "paper_bag_tacnet.npz").write_bytes(REAL_MODEL_NPZ.read_bytes())
    (res / "pilot_config.env").write_text(
        (REPO_ROOT / "packaging" / "windows" / "pilot_config.env").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (res / "BUILD_INFO.json").write_text(
        json.dumps(
            {
                "app_version": "0.1.0",
                "git_commit_short": "32067bb",
                "bundled_model_sha256": EXPECTED_GEN3_SHA256,
            }
        ),
        encoding="utf-8",
    )
    worker_home = tmp_path / "worker_home"

    # Hostile caller env attempting to disable collection-only pilot mode
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "0")
    monkeypatch.setenv("PAXINI_DISABLE_ONLINE_LEARNING", "0")
    monkeypatch.setenv("PAXINI_ALLOW_AUTO_PROMOTE", "1")

    rc_ver = launcher.main(["--version"], app_root=app_root, worker_home=worker_home)
    assert rc_ver == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["version"] == "0.1.0-32067bb"

    rc_eff = launcher.main(["--print-effective-config"], app_root=app_root, worker_home=worker_home)
    assert rc_eff == 0
    eff_payload = json.loads(capsys.readouterr().out)
    assert eff_payload["collection_only_enforced"] is True
    assert eff_payload["effective_env"] == PILOT_LOCKED_ENV
    assert eff_payload["bundled_model"]["sha256"] == EXPECTED_GEN3_SHA256
    assert eff_payload["bundled_model"]["verified"] is True

    # Prepare CLI args for worker strips --no-pilot-collection and forces pilot flags
    prepared = launcher._prepare_cli_args(
        ["worker", "--no-pilot-collection", "--lang", "id"],
        app_root=app_root,
        worker_home=worker_home,
    )
    assert "--no-pilot-collection" not in prepared
    assert "--pilot-collection" in prepared
    assert "--disable-online-learning" in prepared
    assert "--no-voice" in prepared
    assert "--no-audio" in prepared
    assert "--fallback-model" in prepared
    assert "--worker-home" in prepared


def test_verify_windows_installer_pe_subsystem_parser(tmp_path: Path):
    verifier = _load_module("packaging/windows/verify_windows_installer.py", "verify_windows_installer_pe")
    for sub in (2, 3):
        buf = bytearray(0x200)
        buf[0:2] = b"MZ"
        struct.pack_into("<I", buf, 0x3C, 0x80)
        buf[0x80:0x84] = b"PE\x00\x00"
        opt_off = 0x80 + 4 + 20
        struct.pack_into("<H", buf, opt_off, 0x20B)  # PE32+
        struct.pack_into("<H", buf, opt_off + 68, sub)
        p = tmp_path / f"sample_{sub}.exe"
        p.write_bytes(bytes(buf))
        assert verifier.read_pe_subsystem(p) == sub


def test_no_readonly_fsync_calls_in_repo():
    """Windows raises EBADF when os.fsync() is called on a read-only ('r'/'rb') file handle."""
    import ast

    offenders: list[str] = []
    for folder in ("paxini_grip", "scripts", "packaging"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for py in sorted(base.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if not isinstance(node, ast.With):
                    continue
                ro_vars: set[str] = set()
                for item in node.items:
                    call = item.context_expr
                    if not isinstance(call, ast.Call):
                        continue
                    func = call.func
                    is_open = (isinstance(func, ast.Name) and func.id == "open") or (
                        isinstance(func, ast.Attribute) and func.attr == "open"
                    )
                    if not is_open:
                        continue
                    mode_arg = None
                    if isinstance(func, ast.Attribute) and call.args:
                        mode_arg = call.args[0]
                    elif isinstance(func, ast.Name) and len(call.args) >= 2:
                        mode_arg = call.args[1]
                    for kw in call.keywords:
                        if kw.arg == "mode":
                            mode_arg = kw.value
                    mode_val = mode_arg.value if isinstance(mode_arg, ast.Constant) else "r"
                    if isinstance(mode_val, str) and mode_val in ("r", "rb", "rt"):
                        if isinstance(item.optional_vars, ast.Name):
                            ro_vars.add(item.optional_vars.id)
                if not ro_vars:
                    continue
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "fsync"
                        and sub.args
                        and isinstance(sub.args[0], ast.Call)
                        and isinstance(sub.args[0].func, ast.Attribute)
                        and sub.args[0].func.attr == "fileno"
                        and isinstance(sub.args[0].func.value, ast.Name)
                        and sub.args[0].func.value.id in ro_vars
                    ):
                        rel = py.relative_to(REPO_ROOT).as_posix()
                        offenders.append(f"{rel}:{sub.lineno}")
    assert offenders == [], f"Found Windows-incompatible os.fsync() on read-only handle(s): {offenders}"


def test_windows_installer_auto_uninstall_and_seed_config(tmp_path: Path, monkeypatch):
    """Inno Setup script auto-uninstalls prior versions cleanly and launcher seeds optional private seed_config."""
    iss = (REPO_ROOT / "packaging" / "windows" / "paxini_grip.iss").read_text(encoding="utf-8")
    for needle in ("PrepareToInstall", "GetUninstallString", "taskkill.exe", "/VERYSILENT /NORESTART /SUPPRESSMSGBOXES"):
        assert needle in iss, needle

    launcher = _load_module("packaging/windows/launcher/paxini_app_launcher.py", "win_launcher_seed_test")
    app_root = tmp_path / "app"
    seed = app_root / "resources" / "seed_config"
    seed.mkdir(parents=True)
    worker_home = tmp_path / "worker_home"

    (seed / "worker_config.json").write_text(
        json.dumps({"device_id": "__AUTO_COMPUTERNAME__", "site_id": "bakery_line_a", "hf_dataset_repo": "org/ds"}),
        encoding="utf-8",
    )
    (seed / "credentials.json").write_text(json.dumps({"hf_token": "tok_dummy_123"}), encoding="utf-8")
    (seed / "batch_tasks.json").write_text(json.dumps({"tasks": []}), encoding="utf-8")

    monkeypatch.setenv("COMPUTERNAME", "OPS-LAPTOP-02")
    launcher._ensure_worker_dirs(worker_home)
    launcher._seed_bundled_config(app_root, worker_home)

    cfg = json.loads((worker_home / "config" / "worker_config.json").read_text(encoding="utf-8"))
    assert cfg["device_id"] == "glove_win_OPS-LAPTOP-02"
    assert cfg["hf_dataset_repo"] == "org/ds"
    assert json.loads((worker_home / "secrets" / "credentials.json").read_text(encoding="utf-8"))["hf_token"] == "tok_dummy_123"
    assert (worker_home / "config" / "batch_tasks.json").is_file()

    # Newer schedule_version in bundled seed_config upgrades stale batch_tasks.json automatically
    # and substitutes __DEV__ so two workers on different laptops never collide on batch/specimen IDs.
    (seed / "batch_tasks.json").write_text(
        json.dumps({"schedule_version": 2, "date": "2026-12-29", "tasks": [{"task_id": "T201", "batch_id": "B20261229-__DEV__-CROIS-1"}]}),
        encoding="utf-8",
    )
    launcher._seed_bundled_config(app_root, worker_home)
    upgraded = json.loads((worker_home / "config" / "batch_tasks.json").read_text(encoding="utf-8"))
    assert upgraded["schedule_version"] == 2 and upgraded["tasks"][0]["task_id"] == "T201"
    assert upgraded["tasks"][0]["batch_id"] == "B20261229-OPSLAPTO-CROIS-1"


def test_windows_ci_workflow_parallel_jobs_and_release_gate():
    """Windows CI splits tests (xdist) and installer build in parallel, gated by release-gate."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "build-windows-installer.yml"
    wf_text = wf_path.read_text(encoding="utf-8")

    try:
        import yaml
    except ImportError:
        yaml = None

    if yaml is not None:
        doc = yaml.safe_load(wf_text)
        jobs = doc["jobs"]
        assert {"tests", "build-and-verify-windows", "release-gate"} <= set(jobs.keys())
        # Parallel execution: neither tests nor build-and-verify-windows waits on the other
        assert "needs" not in jobs["tests"]
        assert "needs" not in jobs["build-and-verify-windows"]
        # Preserve build job display name for existing references
        assert jobs["build-and-verify-windows"]["name"] == "Windows x64 Standalone .exe Build & Clean-Env Verification"
        # Release gate requires both parallel jobs
        assert set(jobs["release-gate"]["needs"]) == {"tests", "build-and-verify-windows"}
        # Shallow checkout + pip cache keyed on pyproject.toml in tests job
        test_steps = jobs["tests"]["steps"]
        checkout_step = next(s for s in test_steps if str(s.get("uses", "")).startswith("actions/checkout"))
        assert checkout_step["with"]["fetch-depth"] == 1
        setup_py = next(s for s in test_steps if str(s.get("uses", "")).startswith("actions/setup-python"))
        assert setup_py["with"]["cache"] == "pip"
        assert setup_py["with"]["cache-dependency-path"] == "pyproject.toml"
        # Full history preserved in build job for git archive + build number
        build_steps = jobs["build-and-verify-windows"]["steps"]
        build_checkout = next(s for s in build_steps if str(s.get("uses", "")).startswith("actions/checkout"))
        assert build_checkout["with"]["fetch-depth"] == 0

    for needle in (
        "-n auto --dist loadfile",
        "cache-dependency-path: pyproject.toml",
        "fetch-depth: 1",
        "release-gate:",
        "needs: [tests, build-and-verify-windows]",
        "paxini-grip-windows-x64-installer",
        "paxini-grip-windows-x64-stage",
    ):
        assert needle in wf_text, needle

