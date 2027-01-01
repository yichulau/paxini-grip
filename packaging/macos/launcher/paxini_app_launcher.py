"""Paxini Grip.app in-bundle launcher (runs inside the bundled standalone CPython).

Invoked by the native stub ``Contents/MacOS/PaxiniGrip`` as::

    runtime/bin/python3.12 -I -B Resources/launcher/paxini_app_launcher.py [args...]

Modes
-----
* No args (Finder / Dock double-click, ``-psn_*`` stripped) -> hands-free Worker Mode
  (``paxini-grip worker --pilot-collection --disable-online-learning``) with the bundled
  Gen-3 model as fallback, output logged to
  ``~/Library/Application Support/PaxiniGrip/logs/launcher.log``.
* ``--dry-run`` / ``--self-test`` -> read-only bundle self-check JSON (imports, runtime
  isolation, bundled model SHA-256, Rerun viewer binary, Collection-Only Pilot policy &
  ``pilot_config.env`` checks, bundled quick-start sheets, GEN4 USB port detection, offline
  macOS voice status). Opens no window and never writes inside the ``.app`` bundle.
* ``--version`` -> print version and ``BUILD_INFO.json``.
* ``--print-effective-config`` -> print effective Collection-Only Pilot config & language JSON.
* Anything else -> passed straight through to ``paxini-grip`` (``worker-status --no-sync``,
  ``voice-check --language id``, ``set-default-language id-ID``, ``provision-worker ...``),
  injecting the bundled model and enforcing Collection-Only Pilot defaults (stripping
  ``--no-pilot-collection``).

All mutable data lives in ``~/Library/Application Support/PaxiniGrip`` (never inside the
signed ``.app``), so replacing the app upgrades cleanly without losing recordings.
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
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_GEN3_MODEL_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"
PILOT_LOCKED_ENV: Dict[str, str] = {
    "PAXINI_PILOT_COLLECTION_ONLY": "1",
    "PAXINI_DISABLE_ONLINE_LEARNING": "1",
    "PAXINI_ALLOW_AUTO_PROMOTE": "0",
}


def resolve_app_contents(app_contents: Optional[Path] = None) -> Path:
    if app_contents is not None:
        return Path(app_contents).resolve()
    env_contents = os.environ.get("PAXINI_APP_CONTENTS", "").strip()
    if env_contents:
        return Path(env_contents).resolve()
    return Path(__file__).resolve().parents[2]


def resolve_worker_home(worker_home: Optional[Path] = None) -> Path:
    if worker_home is not None:
        return Path(worker_home).expanduser().resolve()
    env_home = os.environ.get("PAXINI_WORKER_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / "Library" / "Application Support" / "PaxiniGrip").expanduser().resolve()


CONTENTS = resolve_app_contents()
RESOURCES = CONTENTS / "Resources"
RUNTIME = RESOURCES / "runtime"
BUNDLED_MODEL = RESOURCES / "models" / "paper_bag_tacnet.npz"
BUILD_INFO_PATH = RESOURCES / "BUILD_INFO.json"
WORKER_HOME = resolve_worker_home()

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

# Dialog text shown only if Worker Mode cannot start (EN / ID / 中文 / BM).
FAIL_DIALOG = (
    "Paxini Grip could not start. Check the glove USB-C data cable, then open the app again.\\n\\n"
    "Paxini Grip tidak dapat dibuka. Periksa kabel data USB-C sarung tangan, lalu buka aplikasi lagi.\\n\\n"
    "Paxini Grip 无法启动。请检查手套 USB-C 数据线，然后重新打开应用。\\n\\n"
    "Paxini Grip tidak dapat dimulakan. Periksa kabel data USB-C sarung tangan, kemudian buka semula aplikasi.\\n\\n"
    "Log: ~/Library/Application Support/PaxiniGrip/logs/launcher.log"
)


def _build_info(contents: Optional[Path] = None) -> Dict[str, Any]:
    info_path = (resolve_app_contents(contents) / "Resources" / "BUILD_INFO.json") if contents is not None else BUILD_INFO_PATH
    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": f"BUILD_INFO.json unreadable: {exc}"}
    return {"error": "BUILD_INFO.json invalid"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_env_file_stdlib(path: Path) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return parsed
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def _ensure_worker_dirs(worker_home: Optional[Path] = None) -> None:
    home = resolve_worker_home(worker_home)
    for sub in ("config", "releases", "logs", "cache", "state", "shifts", "data/shifts"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    secrets = home / "secrets"
    secrets.mkdir(parents=True, exist_ok=True)
    try:
        secrets.chmod(0o700)
    except OSError:
        pass


def _enforce_pilot_policy(contents: Path, worker_home: Path) -> Dict[str, str]:
    """Seed/repair pilot_config.env, export PAXINI_DEFAULT_LANGUAGE, and enforce pilot locks."""
    template = contents / "Resources" / "pilot_config.env"
    try:
        from paxini_grip.language_prefs import enforce_pilot_collection_env

        vals = enforce_pilot_collection_env(
            os.environ,
            worker_home=worker_home,
            seed_template=template if template.is_file() else None,
        )
        # Also populate PAXINI_DEFAULT_LANGUAGE when caller left an empty string in env.
        if vals.get("PAXINI_DEFAULT_LANGUAGE") and not os.environ.get("PAXINI_DEFAULT_LANGUAGE", "").strip():
            os.environ["PAXINI_DEFAULT_LANGUAGE"] = vals["PAXINI_DEFAULT_LANGUAGE"]
        return vals
    except Exception:
        # Pure-stdlib fallback if paxini_grip isn't importable yet.
        cfg_path = worker_home / "pilot_config.env"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg_path.is_file():
            lines = cfg_path.read_text(encoding="utf-8").splitlines()
        elif template.is_file():
            lines = template.read_text(encoding="utf-8").splitlines()
        else:
            lines = [f"{k}={v}" for k, v in PILOT_LOCKED_ENV.items()]

        seen: Dict[str, bool] = {k: False for k in PILOT_LOCKED_ENV}
        rebuilt: List[str] = []
        for line in lines:
            bare = line.strip()
            if bare.startswith("export "):
                bare = bare[len("export "):].strip()
            key = bare.split("=", 1)[0].strip() if "=" in bare else ""
            if key in PILOT_LOCKED_ENV:
                if not seen[key]:
                    rebuilt.append(f"{key}={PILOT_LOCKED_ENV[key]}")
                    seen[key] = True
            else:
                rebuilt.append(line)
        for k, v in PILOT_LOCKED_ENV.items():
            if not seen[k]:
                rebuilt.append(f"{k}={v}")
        cfg_path.write_text("\n".join(rebuilt) + "\n", encoding="utf-8")

        parsed = _parse_env_file_stdlib(cfg_path)
        for k, v in parsed.items():
            if k not in PILOT_LOCKED_ENV and not os.environ.get(k, "").strip():
                os.environ[k] = v
        for k, v in PILOT_LOCKED_ENV.items():
            os.environ[k] = v
        return {**parsed, **PILOT_LOCKED_ENV}


def _prepare_cli_args(
    args: List[str],
    *,
    contents: Optional[Path] = None,
    worker_home: Optional[Path] = None,
) -> List[str]:
    if not args:
        return args
    resolved_contents = resolve_app_contents(contents)
    resolved_home = resolve_worker_home(worker_home)
    cmd = args[0]
    rest = list(args[1:])

    # Strip any attempt to relax Collection-Only Pilot mode on standalone worker launches.
    if cmd == "worker":
        rest = [
            a for a in rest
            if a != "--no-pilot-collection" and not a.startswith("--no-pilot-collection=")
        ]
        if "--pilot-collection" not in rest:
            rest = ["--pilot-collection", *rest]
        if "--disable-online-learning" not in rest:
            rest = ["--disable-online-learning", *rest]

    bundled_model = resolved_contents / "Resources" / "models" / "paper_bag_tacnet.npz"
    model_flag = MODEL_INJECT.get(cmd)
    if model_flag and bundled_model.exists():
        if not any(a == model_flag or a.startswith(model_flag + "=") for a in rest):
            rest = [model_flag, str(bundled_model), *rest]

    if cmd in WORKER_HOME_INJECT:
        if not any(a == "--worker-home" or a.startswith("--worker-home=") for a in rest):
            rest = ["--worker-home", str(resolved_home), *rest]

    return [cmd, *rest]


def _inject_model(args: List[str]) -> List[str]:
    """Legacy wrapper retained for backward compatibility."""
    return _prepare_cli_args(args)


def _run_cli(args: List[str]) -> int:
    from paxini_grip.cli import main as cli_main

    try:
        rc = cli_main(args)
    except SystemExit as exc:
        code = exc.code
        rc = code if isinstance(code, int) else (0 if code is None else 1)
    return int(rc or 0)


def _alert(message: str) -> None:
    """Best-effort native macOS dialog (no third-party UI framework)."""
    try:
        subprocess.run(
            [
                "/usr/bin/osascript",
                "-e",
                f'display dialog "{message}" with title "Paxini Grip" buttons {{"OK"}} '
                "default button 1 with icon caution",
            ],
            check=False,
            timeout=600,
            capture_output=True,
        )
    except Exception:
        pass


def _check_bundled_pilot_configs(contents: Path) -> Tuple[Dict[str, Any], List[str]]:
    res_dir = contents / "Resources"
    details: Dict[str, Any] = {}
    problems: List[str] = []
    for name in ("pilot_config.env", "pilot_config.id-ID.env"):
        cfg = res_dir / name
        exists = cfg.is_file()
        vals = _parse_env_file_stdlib(cfg) if exists else {}
        locks_ok = exists and all(vals.get(k) == v for k, v in PILOT_LOCKED_ENV.items())
        lang_ok = True if name == "pilot_config.env" else (vals.get("PAXINI_DEFAULT_LANGUAGE") == "id-ID")
        details[name] = {
            "path": str(cfg),
            "exists": exists,
            "locks_ok": locks_ok,
            "values": vals,
        }
        if not exists:
            problems.append(f"bundled {name} missing from Contents/Resources/")
        elif not locks_ok:
            problems.append(f"bundled {name} missing required collection-only locks")
        if exists and not lang_ok:
            problems.append(f"bundled {name} must set PAXINI_DEFAULT_LANGUAGE=id-ID")
    return details, problems


def _effective_config_report(
    contents: Path,
    worker_home: Path,
    pilot_vals: Dict[str, str],
) -> Dict[str, Any]:
    info = _build_info(contents)
    bundled_model = contents / "Resources" / "models" / "paper_bag_tacnet.npz"
    model_sha = _sha256(bundled_model) if bundled_model.is_file() else ""
    pilot_cfg_path = worker_home / "pilot_config.env"
    pilot_cfg_exists = pilot_cfg_path.is_file()
    disk_vals = _parse_env_file_stdlib(pilot_cfg_path) if pilot_cfg_exists else {}

    env_locked = all(os.environ.get(k) == v for k, v in PILOT_LOCKED_ENV.items())
    disk_locked = pilot_cfg_exists and all(disk_vals.get(k) == v for k, v in PILOT_LOCKED_ENV.items())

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
        "schema": "paxini_macos_effective_config_v1",
        "version": f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}",
        "collection_only_enforced": bool(env_locked and disk_locked),
        "pilot_collection": True,
        "disable_online_learning": True,
        "allow_auto_promote": False,
        "worker_collection_schema": "paxini_worker_collection_v2",
        "worker_collection_schema_version": "2.0.0",
        "enforced_worker_cli_args": ["--pilot-collection", "--disable-online-learning"],
        "worker_home": str(worker_home),
        "pilot_config_path": str(pilot_cfg_path),
        "pilot_config_exists": pilot_cfg_exists,
        "pilot_config_values": dict(pilot_vals),
        "effective_env": {
            **{k: os.environ.get(k, "") for k in PILOT_LOCKED_ENV},
            **(
                {"PAXINI_DEFAULT_LANGUAGE": os.environ["PAXINI_DEFAULT_LANGUAGE"]}
                if os.environ.get("PAXINI_DEFAULT_LANGUAGE")
                else {}
            ),
        },
        "effective_language": effective_lang,
        "bundled_model": {
            "path": str(bundled_model),
            "sha256": model_sha,
            "verified": model_sha == EXPECTED_GEN3_MODEL_SHA256,
        },
    }


def _self_test(
    contents: Optional[Path] = None,
    worker_home: Optional[Path] = None,
    pilot_vals: Optional[Dict[str, str]] = None,
) -> int:
    """Read-only bundle self-check; prints JSON, never opens a window or writes the bundle."""
    resolved_contents = resolve_app_contents(contents)
    resolved_home = resolve_worker_home(worker_home)
    if pilot_vals is None:
        pilot_vals = _enforce_pilot_policy(resolved_contents, resolved_home)

    resources = resolved_contents / "Resources"
    runtime = (resources / "runtime").resolve()
    bundled_model = resources / "models" / "paper_bag_tacnet.npz"
    info = _build_info(resolved_contents)

    report: Dict[str, Any] = {
        "schema": "paxini_app_selftest_v1",
        "version": f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}",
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
    if not str(exe).startswith(str(runtime)) or prefix != runtime:
        problems.append("interpreter is not the bundled runtime")
    if not sys.flags.isolated:
        problems.append("interpreter not started in isolated (-I) mode")
    foreign = [p for p in sys.path if p and not str(Path(p).resolve()).startswith(str(resolved_contents))]
    report["sys_path_outside_bundle"] = foreign
    if foreign:
        problems.append(f"sys.path entries outside bundle: {foreign}")

    imports: Dict[str, str] = {}
    for mod in (
        "numpy", "scipy", "pandas", "sklearn", "joblib", "serial", "rerun", "PIL",
        "huggingface_hub", "requests", "paxini_sdk", "paxini_grip", "paxini_grip.cli",
        "paxini_grip.worker_mode", "paxini_grip.worker_lifecycle", "paxini_grip.worker_hardware",
        "paxini_grip.rerun_ui", "paxini_grip.hf_sync", "paxini_grip.voice_guidance",
        "paxini_grip.language_prefs",
    ):
        try:
            m = __import__(mod, fromlist=["__name__"])
            where = str(Path(getattr(m, "__file__", "") or "").resolve())
            if where and not where.startswith(str(resolved_contents)):
                problems.append(f"{mod} imported from outside bundle: {where}")
            imports[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            imports[mod] = f"FAIL: {type(exc).__name__}: {exc}"
            problems.append(f"import {mod} failed")
    report["imports"] = imports

    # Rerun viewer: rr.spawn() resolves `rerun` on PATH -> runtime/bin/rerun (bundle-relative
    # trampoline) -> rerun_cli -> nested Rerun.app binary. Check the whole chain.
    try:
        import rerun_cli  # type: ignore

        cli_dir = Path(rerun_cli.__file__).resolve().parent
        viewer = cli_dir / "Rerun.app" / "Contents" / "MacOS" / "Rerun"
        if not viewer.exists():
            viewer = cli_dir / "rerun"
        on_path = shutil.which("rerun")
        entry: Dict[str, Any] = {
            "viewer": str(viewer),
            "exists": viewer.exists(),
            "rerun_on_path": on_path,
        }
        if not viewer.exists():
            problems.append("Rerun viewer binary missing")
        if not on_path or not str(Path(on_path).resolve()).startswith(str(resolved_contents)):
            problems.append(f"`rerun` on PATH is not the bundled one: {on_path}")
        else:
            res = subprocess.run([on_path, "--version"], capture_output=True, text=True, timeout=60)
            entry["version_output"] = (res.stdout or res.stderr).strip().splitlines()[:1]
            if res.returncode != 0:
                problems.append(f"bundled rerun --version failed rc={res.returncode}")
        report["rerun_viewer"] = entry
    except Exception as exc:
        problems.append(f"rerun viewer check failed: {type(exc).__name__}: {exc}")

    if bundled_model.exists():
        sha = _sha256(bundled_model)
        expected = str(info.get("bundled_model_sha256", EXPECTED_GEN3_MODEL_SHA256))
        ok = sha == EXPECTED_GEN3_MODEL_SHA256 and (not expected or sha == expected)
        report["bundled_model"] = {"path": str(bundled_model), "sha256": sha, "verified": ok}
        if not ok:
            problems.append("bundled model SHA-256 mismatch")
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

    # Bundled pilot_config templates and persistent Collection-Only Pilot policy checks.
    bundled_cfgs, cfg_problems = _check_bundled_pilot_configs(resolved_contents)
    report["bundled_pilot_configs"] = bundled_cfgs
    problems.extend(cfg_problems)

    eff = _effective_config_report(resolved_contents, resolved_home, pilot_vals)
    report["collection_only_enforced"] = eff["collection_only_enforced"]
    report["pilot_collection"] = eff["pilot_collection"]
    report["disable_online_learning"] = eff["disable_online_learning"]
    report["allow_auto_promote"] = eff["allow_auto_promote"]
    report["pilot_config_path"] = eff["pilot_config_path"]
    report["pilot_config_exists"] = eff["pilot_config_exists"]
    report["pilot_config_values"] = eff["pilot_config_values"]
    report["effective_env"] = eff["effective_env"]
    report["effective_language"] = eff["effective_language"]
    if not eff["pilot_config_exists"]:
        problems.append("persistent pilot_config.env missing")
    if not eff["collection_only_enforced"]:
        problems.append("collection-only pilot policy is not enforced")

    qs_dir = resources / "quick_start"
    qs_files = sorted(p.name for p in qs_dir.iterdir() if p.is_file()) if qs_dir.is_dir() else []
    report["bundled_quick_start"] = {
        "dir": str(qs_dir),
        "files": qs_files,
        "has_indonesian_pdf": "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf" in qs_files,
        "has_indonesian_html": "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html" in qs_files,
    }
    if not report["bundled_quick_start"]["has_indonesian_pdf"]:
        problems.append("bundled Indonesian quick-start PDF missing from Contents/Resources/quick_start/")
    if not report["bundled_quick_start"]["has_indonesian_html"]:
        problems.append("bundled Indonesian quick-start HTML missing from Contents/Resources/quick_start/")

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

    report["worker_home"] = str(resolved_home)
    report["problems"] = problems
    report["ok"] = not problems
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


def _gui_worker_mode(
    contents: Optional[Path] = None,
    worker_home: Optional[Path] = None,
) -> int:
    resolved_contents = resolve_app_contents(contents)
    resolved_home = resolve_worker_home(worker_home)
    _ensure_worker_dirs(resolved_home)
    os.chdir(resolved_home)
    log_path = resolved_home / "logs" / "launcher.log"
    log = open(log_path, "a", buffering=1, encoding="utf-8")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = sys.stderr = log
    info = _build_info(resolved_contents)
    print(
        f"[{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}] "
        f"Paxini Grip {info.get('app_version')} ({info.get('git_commit_short')}) "
        f"Worker Mode via {sys.executable}"
    )
    try:
        worker_args = _prepare_cli_args(
            ["worker", "--pilot-collection", "--disable-online-learning"],
            contents=resolved_contents,
            worker_home=resolved_home,
        )
        rc = _run_cli(worker_args)
    except Exception:
        traceback.print_exc()
        rc = 1
    print(f"Worker Mode exited rc={rc}")
    if rc != 0:
        _alert(FAIL_DIALOG)
    return rc


def main(
    argv: Optional[List[str]] = None,
    *,
    app_contents: Optional[Path] = None,
    worker_home: Optional[Path] = None,
) -> int:
    contents = resolve_app_contents(app_contents)
    home = resolve_worker_home(worker_home)
    _ensure_worker_dirs(home)
    pilot_vals = _enforce_pilot_policy(contents, home)

    args = [a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("-psn_")]
    if not args:
        return _gui_worker_mode(contents, home)
    if args[0] in ("--dry-run", "--self-test"):
        return _self_test(contents, home, pilot_vals)
    if args[0] == "--version":
        info = _build_info(contents)
        version_str = f"{info.get('app_version', '0.1.0')}-{info.get('git_commit_short', 'unknown')}"
        payload = {"version": version_str, **info}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if args[0] == "--print-effective-config":
        print(json.dumps(_effective_config_report(contents, home, pilot_vals), indent=2, ensure_ascii=False))
        return 0
    return _run_cli(_prepare_cli_args(args, contents=contents, worker_home=home))


if __name__ == "__main__":
    raise SystemExit(main())
