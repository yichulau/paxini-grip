"""Paxini Grip.app in-bundle launcher (runs inside the bundled standalone CPython).

Invoked by the native stub ``Contents/MacOS/PaxiniGrip`` as::

    runtime/bin/python3.12 -I -B Resources/launcher/paxini_app_launcher.py [args...]

Modes
-----
* No args (Finder / Dock double-click, ``-psn_*`` stripped) -> hands-free Worker Mode
  (``paxini-grip worker``) with the bundled Gen-3 model as fallback, output logged to
  ``~/Library/Application Support/PaxiniGrip/logs/launcher.log``.
* ``--dry-run`` / ``--self-test`` -> read-only self-check JSON (imports, runtime isolation,
  bundled model SHA-256, Rerun viewer binary, GEN4 USB port detection). Opens no window.
* ``--version`` -> print ``BUILD_INFO.json``.
* Anything else -> passed straight through to ``paxini-grip`` (``worker-status --no-sync``,
  ``provision-worker ...``), injecting the bundled model for ``--fallback-model`` /
  ``--seed-model`` when not given.

All mutable data lives in ``~/Library/Application Support/PaxiniGrip`` (never inside the
signed ``.app``), so replacing the app upgrades cleanly without losing recordings.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Dict, List, Optional

CONTENTS = Path(os.environ.get("PAXINI_APP_CONTENTS") or Path(__file__).resolve().parents[2]).resolve()
RESOURCES = CONTENTS / "Resources"
RUNTIME = RESOURCES / "runtime"
BUNDLED_MODEL = RESOURCES / "models" / "paper_bag_tacnet.npz"
BUILD_INFO_PATH = RESOURCES / "BUILD_INFO.json"

WORKER_HOME = Path(
    os.environ.get("PAXINI_WORKER_HOME")
    or (Path.home() / "Library" / "Application Support" / "PaxiniGrip")
).expanduser()

MODEL_INJECT = {
    "worker": "--fallback-model",
    "worker-status": "--fallback-model",
    "provision-worker": "--seed-model",
}

# Dialog text shown only if Worker Mode cannot start (EN / 中文 / BM).
FAIL_DIALOG = (
    "Paxini Grip could not start. Check the glove USB-C data cable, then open the app again.\\n\\n"
    "Paxini Grip 无法启动。请检查手套 USB-C 数据线，然后重新打开应用。\\n\\n"
    "Paxini Grip tidak dapat dimulakan. Periksa kabel data USB-C sarung tangan, kemudian buka semula aplikasi.\\n\\n"
    "Log: ~/Library/Application Support/PaxiniGrip/logs/launcher.log"
)


def _build_info() -> Dict[str, object]:
    try:
        return json.loads(BUILD_INFO_PATH.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": f"BUILD_INFO.json unreadable: {exc}"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_worker_dirs() -> None:
    for sub in ("config", "releases", "logs", "cache", "state", "shifts"):
        (WORKER_HOME / sub).mkdir(parents=True, exist_ok=True)
    secrets = WORKER_HOME / "secrets"
    secrets.mkdir(parents=True, exist_ok=True)
    try:
        secrets.chmod(0o700)
    except OSError:
        pass


def _inject_model(args: List[str]) -> List[str]:
    if not args:
        return args
    flag = MODEL_INJECT.get(args[0])
    if flag and not any(a == flag or a.startswith(flag + "=") for a in args[1:]):
        if BUNDLED_MODEL.exists():
            return [args[0], flag, str(BUNDLED_MODEL), *args[1:]]
    return args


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


def _self_test() -> int:
    """Read-only bundle self-check; prints JSON, never opens a window or writes the bundle."""
    report: Dict[str, object] = {"schema": "paxini_app_selftest_v1", "build": _build_info()}
    problems: List[str] = []

    exe = Path(sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    runtime = RUNTIME.resolve()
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
    foreign = [p for p in sys.path if p and not str(Path(p).resolve()).startswith(str(CONTENTS))]
    report["sys_path_outside_bundle"] = foreign
    if foreign:
        problems.append(f"sys.path entries outside bundle: {foreign}")

    imports: Dict[str, str] = {}
    for mod in (
        "numpy", "scipy", "pandas", "sklearn", "joblib", "serial", "rerun", "PIL",
        "huggingface_hub", "requests", "paxini_sdk", "paxini_grip", "paxini_grip.cli",
        "paxini_grip.worker_mode", "paxini_grip.worker_lifecycle", "paxini_grip.worker_hardware",
        "paxini_grip.rerun_ui", "paxini_grip.hf_sync",
    ):
        try:
            m = __import__(mod, fromlist=["__name__"])
            where = str(Path(getattr(m, "__file__", "") or "").resolve())
            if where and not where.startswith(str(CONTENTS)):
                problems.append(f"{mod} imported from outside bundle: {where}")
            imports[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:
            imports[mod] = f"FAIL: {type(exc).__name__}: {exc}"
            problems.append(f"import {mod} failed")
    report["imports"] = imports

    # Rerun viewer: rr.spawn() resolves `rerun` on PATH -> runtime/bin/rerun (bundle-relative
    # trampoline) -> rerun_cli -> nested Rerun.app binary. Check the whole chain.
    try:
        import shutil as _shutil
        import rerun_cli  # type: ignore

        cli_dir = Path(rerun_cli.__file__).resolve().parent
        viewer = cli_dir / "Rerun.app" / "Contents" / "MacOS" / "Rerun"
        if not viewer.exists():
            viewer = cli_dir / "rerun"
        on_path = _shutil.which("rerun")
        entry: Dict[str, object] = {
            "viewer": str(viewer),
            "exists": viewer.exists(),
            "rerun_on_path": on_path,
        }
        if not viewer.exists():
            problems.append("Rerun viewer binary missing")
        if not on_path or not str(Path(on_path).resolve()).startswith(str(CONTENTS)):
            problems.append(f"`rerun` on PATH is not the bundled one: {on_path}")
        else:
            res = subprocess.run([on_path, "--version"], capture_output=True, text=True, timeout=60)
            entry["version_output"] = (res.stdout or res.stderr).strip().splitlines()[:1]
            if res.returncode != 0:
                problems.append(f"bundled rerun --version failed rc={res.returncode}")
        report["rerun_viewer"] = entry
    except Exception as exc:
        problems.append(f"rerun viewer check failed: {type(exc).__name__}: {exc}")

    if BUNDLED_MODEL.exists():
        sha = _sha256(BUNDLED_MODEL)
        expected = str(_build_info().get("bundled_model_sha256", ""))
        ok = sha.startswith("618add74") and (not expected or sha == expected)
        report["bundled_model"] = {"path": str(BUNDLED_MODEL), "sha256": sha, "verified": ok}
        if not ok:
            problems.append("bundled model SHA-256 mismatch")
        try:
            import numpy as np
            from paxini_grip.blind_classifier import REQUIRED_WEIGHT_KEYS, TacNet91Hz

            with np.load(BUNDLED_MODEL, allow_pickle=False) as z:
                missing = sorted(set(REQUIRED_WEIGHT_KEYS) - set(z.files))
            meta = BUNDLED_MODEL.with_name("paper_bag_tacnet_meta.json")
            TacNet91Hz.load(BUNDLED_MODEL, meta if meta.exists() else None)
            report["bundled_model"]["missing_weight_keys"] = missing  # type: ignore[index]
            report["bundled_model"]["tacnet_load"] = "ok"  # type: ignore[index]
            if missing:
                problems.append(f"bundled model missing keys {missing}")
        except Exception as exc:
            problems.append(f"bundled model failed to load: {type(exc).__name__}: {exc}")
    else:
        problems.append("bundled model missing")

    try:
        from paxini_grip.worker_hardware import discover_candidate_ports

        ports = [
            {"device": p.device, "description": p.description, "confirmed_paxini": c}
            for p, c in discover_candidate_ports()
        ]
        report["hardware_detection"] = {"candidate_ports": ports, "glove_detected": bool(ports)}
    except Exception as exc:
        report["hardware_detection"] = {"error": f"{type(exc).__name__}: {exc}"}

    report["worker_home"] = str(WORKER_HOME)
    report["problems"] = problems
    report["ok"] = not problems
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


def _gui_worker_mode() -> int:
    _ensure_worker_dirs()
    os.chdir(WORKER_HOME)
    log_path = WORKER_HOME / "logs" / "launcher.log"
    log = open(log_path, "a", buffering=1, encoding="utf-8")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = sys.stderr = log
    info = _build_info()
    print(
        f"[{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}] "
        f"Paxini Grip {info.get('app_version')} ({info.get('git_commit_short')}) "
        f"Worker Mode via {sys.executable}"
    )
    try:
        rc = _run_cli(["worker", "--fallback-model", str(BUNDLED_MODEL)])
    except Exception:
        traceback.print_exc()
        rc = 1
    print(f"Worker Mode exited rc={rc}")
    if rc != 0:
        _alert(FAIL_DIALOG)
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    args = [a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("-psn_")]
    if not args:
        return _gui_worker_mode()
    if args[0] in ("--dry-run", "--self-test"):
        return _self_test()
    if args[0] == "--version":
        print(json.dumps(_build_info(), indent=2))
        return 0
    return _run_cli(_inject_model(args))


if __name__ == "__main__":
    raise SystemExit(main())
