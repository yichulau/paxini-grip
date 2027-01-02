"""Paxini Grip standalone Windows x64 in-bundle launcher.

Invoked by the native Win32 stubs ``PaxiniGrip.exe`` (GUI subsystem, zero console window)
and ``PaxiniGripCLI.exe`` (console subsystem for admin/CI commands) as::

    runtime\\python[w].exe -I -B resources\\launcher\\paxini_app_launcher.py [args...]

Modes
-----
* No args (Desktop / Start Menu double-click) -> hands-free Worker Mode
  (``paxini-grip worker --pilot-collection --disable-online-learning``) with the bundled
  Gen-3 model as fallback, output logged to ``%LOCALAPPDATA%\\PaxiniGrip\\logs\\launcher.log``.
* ``--dry-run`` / ``--self-test`` -> read-only self-check JSON (imports, runtime isolation,
  bundled model SHA-256, bundled ``rerun.exe`` viewer, Collection-Only Pilot enforcement,
  GEN4 USB COM-port detection, offline Windows TTS status). Opens no window.
* ``--version`` -> print version and ``BUILD_INFO.json`` (includes ``0.1.0-<sha7>``).
* ``--print-effective-config`` -> print effective Collection-Only Pilot config JSON.
* Anything else -> passed straight through to ``paxini-grip`` (``worker-status --no-sync``,
  ``voice-check --language id``, ``set-default-language id-ID``, ``provision-worker ...``),
  injecting the bundled model and enforcing Collection-Only Pilot defaults.

All mutable data lives in ``%LOCALAPPDATA%\\PaxiniGrip`` (never inside the install dir),
so upgrading or uninstalling preserves worker recordings and language preferences.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from typing import Any, Dict, List, Optional

# Disable XetHub (cas-server.xethub.hf.co) before huggingface_hub imports so worker
# shift uploads use reliable standard HTTPS directly to huggingface.co.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

EXPECTED_GEN3_MODEL_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"
PILOT_LOCKED_ENV: Dict[str, str] = {
    "PAXINI_PILOT_COLLECTION_ONLY": "1",
    "PAXINI_DISABLE_ONLINE_LEARNING": "1",
    "PAXINI_ALLOW_AUTO_PROMOTE": "0",
}

MODEL_INJECT = {
    "worker": "--fallback-model",
    "worker-status": "--fallback-model",
    "provision-worker": "--seed-model",
}

WORKER_HOME_INJECT = {
    "worker",
    "worker-status",
    "worker-sync",
    "worker-rollback",
    "provision-worker",
    "set-default-language",
}

# Native Win32 MessageBox text shown only if Worker Mode cannot start (EN / ID / 中文 / BM).
FAIL_DIALOG = (
    "Paxini Grip could not start. Check the glove USB-C data cable, then open the app again.\n\n"
    "Paxini Grip tidak dapat dibuka. Periksa kabel data USB-C sarung tangan, lalu buka aplikasi lagi.\n\n"
    "Paxini Grip 无法启动。请检查手套 USB-C 数据线，然后重新打开应用。\n\n"
    "Paxini Grip tidak dapat dimulakan. Periksa kabel data USB-C sarung tangan, kemudian buka semula aplikasi.\n\n"
    r"Log: %LOCALAPPDATA%\PaxiniGrip\logs\launcher.log"
)


def resolve_app_root(app_root: Optional[Path] = None) -> Path:
    if app_root is not None:
        return Path(app_root).resolve()
    env_root = os.environ.get("PAXINI_APP_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    # resources/launcher/paxini_app_launcher.py -> parents[2] is install dir
    return Path(__file__).resolve().parents[2]


def resolve_worker_home(worker_home: Optional[Path] = None) -> Path:
    if worker_home is not None:
        return Path(worker_home).expanduser().resolve()
    env_home = os.environ.get("PAXINI_WORKER_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (Path(local_app_data) / "PaxiniGrip").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "PaxiniGrip").resolve()
    return (Path.home() / "AppData" / "Local" / "PaxiniGrip").resolve()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_info(app_root: Path) -> Dict[str, Any]:
    info_path = app_root / "resources" / "BUILD_INFO.json"
    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": f"BUILD_INFO.json unreadable: {exc}"}
    return {"error": "BUILD_INFO.json invalid"}


def _ensure_worker_dirs(worker_home: Path) -> None:
    for sub in ("config", "releases", "logs", "cache", "state", "data/shifts", "secrets"):
        (worker_home / sub).mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            (worker_home / "secrets").chmod(0o700)
        except OSError:
            pass


def _seed_bundled_config(app_root: Path, worker_home: Path) -> None:
    """Seed approved task schedule and optional private-build config/credentials on install & upgrade.

    - Always provisions or restores ``config/batch_tasks.json`` from ``resources/seed_config/batch_tasks.json``
      (if bundled) or ``resources/default_batch_tasks.json`` on fresh install AND upgrade whenever the
      schedule is missing, unreadable, empty, or older than the bundled ``schedule_version`` — WITHOUT
      touching existing batch progress, specimen hierarchy, or recordings in ``state/`` and ``data/``.
    - Public GitHub CI builds do not ship private ``seed_config`` credentials.
    """
    seed_dir = app_root / "resources" / "seed_config"
    if seed_dir.is_dir():
        src_cfg = seed_dir / "worker_config.json"
        dst_cfg = worker_home / "config" / "worker_config.json"
        if src_cfg.is_file():
            need_cfg = not dst_cfg.is_file()
            if not need_cfg:
                try:
                    existing = json.loads(dst_cfg.read_text(encoding="utf-8"))
                    if not isinstance(existing, dict) or not str(existing.get("hf_dataset_repo", "")).strip():
                        need_cfg = True
                except Exception:
                    need_cfg = True
            if need_cfg:
                try:
                    cfg_data = json.loads(src_cfg.read_text(encoding="utf-8"))
                    if isinstance(cfg_data, dict):
                        raw_dev = str(cfg_data.get("device_id", "")).strip()
                        if raw_dev in ("", "__AUTO_COMPUTERNAME__"):
                            host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "01"
                            safe_host = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in host).strip("_-")
                            cfg_data["device_id"] = f"glove_win_{safe_host or '01'}"
                        dst_cfg.parent.mkdir(parents=True, exist_ok=True)
                        dst_cfg.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass

        src_cred = seed_dir / "credentials.json"
        dst_cred = worker_home / "secrets" / "credentials.json"
        if src_cred.is_file():
            need_cred = (not dst_cred.is_file()) or (dst_cred.stat().st_size == 0)
            if need_cred:
                try:
                    dst_cred.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_cred, dst_cred)
                except Exception:
                    pass

    src_tasks = seed_dir / "batch_tasks.json"
    if not src_tasks.is_file():
        src_tasks = app_root / "resources" / "default_batch_tasks.json"
    dst_tasks = worker_home / "config" / "batch_tasks.json"
    if src_tasks.is_file():
        need_tasks = not dst_tasks.is_file()
        if not need_tasks:
            try:
                src_j = json.loads(src_tasks.read_text(encoding="utf-8"))
                dst_j = json.loads(dst_tasks.read_text(encoding="utf-8"))
                src_list = src_j.get("tasks", []) if isinstance(src_j, dict) else (src_j if isinstance(src_j, list) else [])
                dst_list = dst_j.get("tasks", []) if isinstance(dst_j, dict) else (dst_j if isinstance(dst_j, list) else [])
                if not isinstance(dst_list, list) or (len(dst_list) == 0 and len(src_list) > 0):
                    need_tasks = True
                elif isinstance(src_j, dict) and isinstance(dst_j, dict):
                    src_ver = (int(src_j.get("schedule_version", 0)), str(src_j.get("date", "")))
                    dst_ver = (int(dst_j.get("schedule_version", 0)), str(dst_j.get("date", "")))
                    if src_ver > dst_ver:
                        need_tasks = True
            except Exception:
                need_tasks = True
        if need_tasks:
            try:
                host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "W1"
                dev_tag = "".join(ch for ch in host.upper() if ch.isalnum())[:8] or "W1"
                raw_tasks = src_tasks.read_text(encoding="utf-8").replace("__DEV__", dev_tag)
                dst_tasks.parent.mkdir(parents=True, exist_ok=True)
                dst_tasks.write_text(raw_tasks, encoding="utf-8")
            except Exception:
                pass


def _enforce_pilot_policy(app_root: Path, worker_home: Path) -> Dict[str, str]:
    """Seed/repair pilot_config.env and enforce collection-only locks against hostile env overrides."""
    template = app_root / "resources" / "pilot_config.env"
    try:
        from paxini_grip.language_prefs import enforce_pilot_collection_env

        return enforce_pilot_collection_env(
            os.environ,
            worker_home=worker_home,
            seed_template=template if template.is_file() else None,
        )
    except Exception:
        # Pure-stdlib fallback if paxini_grip isn't importable yet.
        cfg_path = worker_home / "pilot_config.env"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if not cfg_path.exists():
            if template.is_file():
                cfg_path.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                cfg_path.write_text(
                    "\n".join(f"{k}={v}" for k, v in PILOT_LOCKED_ENV.items()) + "\n",
                    encoding="utf-8",
                )
        for k, v in PILOT_LOCKED_ENV.items():
            os.environ[k] = v
        return dict(PILOT_LOCKED_ENV)


def _prepare_cli_args(args: List[str], *, app_root: Path, worker_home: Path) -> List[str]:
    if not args:
        return args
    cmd = args[0]
    rest = list(args[1:])

    # Strip any attempt to relax Collection-Only Pilot mode on standalone worker launches,
    # and keep voice-over / audio cues completely disabled.
    if cmd == "worker":
        rest = [a for a in rest if a != "--no-pilot-collection"]
        if "--pilot-collection" not in rest:
            rest = ["--pilot-collection", *rest]
        if "--disable-online-learning" not in rest:
            rest = ["--disable-online-learning", *rest]
        if "--no-voice" not in rest:
            rest = ["--no-voice", *rest]
        if "--no-audio" not in rest:
            rest = ["--no-audio", *rest]

    bundled_model = app_root / "resources" / "models" / "paper_bag_tacnet.npz"
    model_flag = MODEL_INJECT.get(cmd)
    if model_flag and bundled_model.exists():
        if not any(a == model_flag or a.startswith(model_flag + "=") for a in rest):
            rest = [model_flag, str(bundled_model), *rest]

    if cmd in WORKER_HOME_INJECT:
        if not any(a == "--worker-home" or a.startswith("--worker-home=") for a in rest):
            rest = ["--worker-home", str(worker_home), *rest]

    return [cmd, *rest]


def _run_cli(args: List[str]) -> int:
    from paxini_grip.cli import main as cli_main

    try:
        rc = cli_main(args)
    except SystemExit as exc:
        code = exc.code
        rc = code if isinstance(code, int) else (0 if code is None else 1)
    return int(rc or 0)


def _alert(message: str) -> None:
    """Best-effort native Win32 MessageBox dialog (zero third-party UI frameworks)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        MB_OK = 0x00000000
        MB_ICONERROR = 0x00000010
        ctypes.windll.user32.MessageBoxW(None, str(message), "Paxini Grip", MB_OK | MB_ICONERROR)
    except Exception:
        pass


def _is_path_within(child: Path, parent: Path) -> bool:
    try:
        c = os.path.normcase(str(child.resolve()))
        p = os.path.normcase(str(parent.resolve()))
        return c == p or c.startswith(p + os.sep)
    except Exception:
        return False


def _effective_config_report(app_root: Path, worker_home: Path, pilot_vals: Dict[str, str]) -> Dict[str, Any]:
    info = _build_info(app_root)
    bundled_model = app_root / "resources" / "models" / "paper_bag_tacnet.npz"
    model_sha = _sha256(bundled_model) if bundled_model.is_file() else ""
    effective_lang: Dict[str, Any] = {}
    try:
        from paxini_grip.language_prefs import resolve_worker_language
        from paxini_grip.worker_lifecycle import WorkerPaths, load_worker_config

        cfg = load_worker_config(WorkerPaths.resolve(worker_home))
        effective_lang = resolve_worker_language(
            worker_home=worker_home,
            provisioned_language=(cfg.default_language if cfg else None),
        ).to_dict()
    except Exception as exc:
        effective_lang = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "schema": "paxini_windows_effective_config_v1",
        "version": f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}",
        "collection_only_enforced": (
            os.environ.get("PAXINI_PILOT_COLLECTION_ONLY") == "1"
            and os.environ.get("PAXINI_DISABLE_ONLINE_LEARNING") == "1"
            and os.environ.get("PAXINI_ALLOW_AUTO_PROMOTE") == "0"
        ),
        "pilot_collection": True,
        "disable_online_learning": True,
        "allow_auto_promote": False,
        "worker_home": str(worker_home),
        "pilot_config_path": str(worker_home / "pilot_config.env"),
        "pilot_config_values": dict(pilot_vals),
        "effective_env": {k: os.environ.get(k, "") for k in PILOT_LOCKED_ENV},
        "effective_language": effective_lang,
        "bundled_model": {
            "path": str(bundled_model),
            "sha256": model_sha,
            "verified": model_sha == EXPECTED_GEN3_MODEL_SHA256,
        },
    }


def _self_test(app_root: Path, worker_home: Path, pilot_vals: Dict[str, str]) -> int:
    """Read-only bundle self-check; prints JSON, never opens a window or writes the install dir."""
    info = _build_info(app_root)
    runtime = (app_root / "runtime").resolve()
    bundled_model = app_root / "resources" / "models" / "paper_bag_tacnet.npz"
    version_tag = f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}"

    report: Dict[str, Any] = {
        "schema": "paxini_windows_selftest_v1",
        "version": version_tag,
        "build": info,
    }
    problems: List[str] = []

    exe = Path(sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    report["python"] = {
        "version": sys.version.split()[0],
        "executable": str(exe),
        "prefix": str(prefix),
        "isolated_flag": bool(sys.flags.isolated),
        "no_user_site": bool(sys.flags.no_user_site),
    }
    if not _is_path_within(exe, runtime) or not _is_path_within(prefix, runtime):
        problems.append("interpreter is not the bundled runtime")
    if not sys.flags.isolated:
        problems.append("interpreter not started in isolated (-I) mode")
    foreign = [p for p in sys.path if p and not _is_path_within(Path(p), app_root)]
    report["sys_path_outside_bundle"] = foreign
    if foreign:
        problems.append(f"sys.path entries outside bundle: {foreign}")

    imports: Dict[str, str] = {}
    for mod in (
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "joblib",
        "serial",
        "rerun",
        "PIL",
        "huggingface_hub",
        "requests",
        "paxini_sdk",
        "paxini_grip",
        "paxini_grip.cli",
        "paxini_grip.worker_mode",
        "paxini_grip.worker_lifecycle",
        "paxini_grip.worker_hardware",
        "paxini_grip.rerun_ui",
        "paxini_grip.hf_sync",
        "paxini_grip.voice_guidance",
        "paxini_grip.language_prefs",
    ):
        try:
            m = __import__(mod, fromlist=["__name__"])
            mod_file = getattr(m, "__file__", "") or ""
            if mod_file and not _is_path_within(Path(mod_file), app_root):
                problems.append(f"{mod} imported from outside bundle: {mod_file}")
            imports[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            imports[mod] = f"FAIL: {type(exc).__name__}: {exc}"
            problems.append(f"import {mod} failed")
    report["imports"] = imports

    # Rerun viewer check: ensure bundled rerun.exe is on PATH and inside app_root.
    try:
        from paxini_grip.rerun_ui import ensure_rerun_on_path
        import rerun_cli  # type: ignore[import-not-found]

        ensure_rerun_on_path()
        cli_dir = Path(rerun_cli.__file__).resolve().parent
        viewer = cli_dir / ("rerun.exe" if sys.platform == "win32" else "rerun")
        on_path = shutil.which("rerun")
        entry: Dict[str, Any] = {
            "viewer": str(viewer),
            "exists": viewer.exists(),
            "rerun_on_path": on_path,
        }
        if not viewer.exists():
            problems.append("Rerun viewer binary missing")
        if not on_path or not _is_path_within(Path(on_path), app_root):
            problems.append(f"`rerun` on PATH is not the bundled one: {on_path}")
        else:
            run_kw: Dict[str, Any] = {"capture_output": True, "text": True, "timeout": 60, "check": False}
            if sys.platform == "win32":
                run_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            res = subprocess.run([on_path, "--version"], **run_kw)
            entry["version_output"] = (res.stdout or res.stderr).strip().splitlines()[:1]
            if res.returncode != 0:
                problems.append(f"bundled rerun --version failed rc={res.returncode}")
        report["rerun_viewer"] = entry
    except Exception as exc:
        problems.append(f"rerun viewer check failed: {type(exc).__name__}: {exc}")

    # Gen-3 model SHA-256 + TacNet91Hz structural load check.
    if bundled_model.exists():
        sha = _sha256(bundled_model)
        expected = str(info.get("bundled_model_sha256", EXPECTED_GEN3_MODEL_SHA256))
        ok = sha == EXPECTED_GEN3_MODEL_SHA256 and sha == expected
        report["bundled_model"] = {"path": str(bundled_model), "sha256": sha, "verified": ok}
        if not ok:
            problems.append(f"bundled model SHA-256 mismatch: {sha} != {EXPECTED_GEN3_MODEL_SHA256}")
        try:
            import numpy as np
            from paxini_grip.blind_classifier import REQUIRED_WEIGHT_KEYS, TacNet91Hz

            with np.load(bundled_model, allow_pickle=False) as z:
                missing = sorted(set(REQUIRED_WEIGHT_KEYS) - set(z.files))
            meta = bundled_model.with_name("paper_bag_tacnet_meta.json")
            TacNet91Hz.load(bundled_model, meta if meta.exists() else None)
            report["bundled_model"]["missing_weight_keys"] = missing
            report["bundled_model"]["tacnet_load"] = "ok"
            if missing:
                problems.append(f"bundled model missing keys {missing}")
        except Exception as exc:
            problems.append(f"bundled model failed to load: {type(exc).__name__}: {exc}")
    else:
        problems.append("bundled model missing")

    # Collection-Only Pilot enforcement check.
    eff = _effective_config_report(app_root, worker_home, pilot_vals)
    report["collection_only_enforced"] = eff["collection_only_enforced"]
    report["pilot_collection"] = eff["pilot_collection"]
    report["disable_online_learning"] = eff["disable_online_learning"]
    report["allow_auto_promote"] = eff["allow_auto_promote"]
    report["pilot_config_path"] = eff["pilot_config_path"]
    report["pilot_config_values"] = eff["pilot_config_values"]
    if not eff["collection_only_enforced"]:
        problems.append("collection-only pilot policy is not enforced")

    try:
        from paxini_grip.worker_hardware import discover_candidate_ports

        ports = [
            {"device": p.device, "description": p.description, "confirmed_paxini": c}
            for p, c in discover_candidate_ports()
        ]
        report["hardware_detection"] = {"candidate_ports": ports, "glove_detected": bool(ports)}
    except Exception as exc:
        report["hardware_detection"] = {"error": f"{type(exc).__name__}: {exc}"}

    try:
        from paxini_grip.voice_guidance import SpokenGuidance

        report["voice_guidance"] = SpokenGuidance(enabled=True).status()
    except Exception as exc:
        report["voice_guidance"] = {"error": f"{type(exc).__name__}: {exc}"}

    report["worker_home"] = str(worker_home)
    report["problems"] = problems
    report["ok"] = not problems
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


def _gui_worker_mode(app_root: Path, worker_home: Path) -> int:
    _ensure_worker_dirs(worker_home)
    os.chdir(worker_home)
    log_path = worker_home / "logs" / "launcher.log"
    log = open(log_path, "a", buffering=1, encoding="utf-8")
    try:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    except OSError:
        pass
    sys.stdout = sys.stderr = log
    info = _build_info(app_root)
    print(
        f"[{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}] "
        f"Paxini Grip {info.get('app_version')} ({info.get('git_commit_short')}) "
        f"Windows Worker Mode via {sys.executable}"
    )
    _import_one_time_provisioning(worker_home)
    try:
        args = _prepare_cli_args(["worker"], app_root=app_root, worker_home=worker_home)
        rc = _run_cli(args)
    except Exception:
        traceback.print_exc()
        rc = 1
    print(f"Worker Mode exited rc={rc}")
    if rc != 0:
        _alert(FAIL_DIALOG)
    return rc


def _import_one_time_provisioning(worker_home: Path) -> Optional[Dict[str, Any]]:
    """Import and shred an optional one-time paxini_provision.json drop file (never logs tokens)."""
    try:
        from paxini_grip.worker_lifecycle import WorkerPaths, import_one_time_provisioning_file

        res = import_one_time_provisioning_file(WorkerPaths.resolve(worker_home))
        if res.get("imported"):
            print(
                f"[launcher] Imported one-time provisioning for {res.get('device_id')} "
                f"-> {res.get('hf_dataset_repo')} (deleted_source={res.get('deleted_source')})",
                flush=True,
            )
        elif res.get("found"):
            print(
                f"[launcher] Skipped one-time provisioning file ({res.get('reason')})",
                flush=True,
            )
        return res
    except Exception as exc:
        print(f"[launcher] One-time provisioning check skipped ({type(exc).__name__})", flush=True)
        return None


def main(
    argv: Optional[List[str]] = None,
    *,
    app_root: Optional[Path] = None,
    worker_home: Optional[Path] = None,
) -> int:
    root = resolve_app_root(app_root)
    home = resolve_worker_home(worker_home)
    _ensure_worker_dirs(home)
    _seed_bundled_config(root, home)
    pilot_vals = _enforce_pilot_policy(root, home)

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return _gui_worker_mode(root, home)
    if args[0] in ("--dry-run", "--self-test"):
        return _self_test(root, home, pilot_vals)
    if args[0] == "--version":
        info = _build_info(root)
        version_str = f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}"
        payload = {"version": version_str, **info}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if args[0] == "--print-effective-config":
        print(json.dumps(_effective_config_report(root, home, pilot_vals), indent=2, ensure_ascii=False))
        return 0
    if args[0] in ("worker", "worker-sync"):
        _import_one_time_provisioning(home)
    return _run_cli(_prepare_cli_args(args, app_root=root, worker_home=home))


if __name__ == "__main__":
    raise SystemExit(main())
