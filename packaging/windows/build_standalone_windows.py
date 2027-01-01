#!/usr/bin/env python3
"""Reproducible standalone Windows x64 installer builder (`Paxini-Grip-Setup-*.exe`).

Produces a genuinely self-contained, zero-UAC Windows x64 installer:
    <out>/
      Paxini-Grip-Setup-<ver>-<sha7>-win64.exe   (Inno Setup 6, PrivilegesRequired=lowest)
      SHA256SUMS.txt
      BUILD_INFO.json

Everything needed by factory workers ships inside the installer:
  - Pinned `python-build-standalone` CPython 3.12 (`x86_64-pc-windows-msvc` `install_only`),
    SHA-256 verified before extraction.
  - `paxini-grip` installed as a non-editable wheel built strictly from `git archive HEAD`.
  - Binary runtime wheels: `rerun-sdk` (`rerun.exe`), `numpy`, `scipy`, `pandas`,
    `scikit-learn`, `joblib`, `pyserial`, `paxini-sdk`, `huggingface_hub`, `Pillow`,
    `pyarrow`, `requests`.
  - Native Win32 launchers compiled from `packaging/windows/launcher/PaxiniGrip.c`:
      * `PaxiniGrip.exe`    (/SUBSYSTEM:WINDOWS — ZERO console window popup)
      * `PaxiniGripCLI.exe` (/SUBSYSTEM:CONSOLE — admin & CI verification entrypoint)
  - Verified Gen-3 TacNet-91Hz model (`618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b`).
  - Collection-Only Pilot configs (`pilot_config.env`, `pilot_config.id-ID.env`).
  - EN/ZH/BM & Bahasa Indonesia quick-start guides + `ADMIN_PROVISIONING.md`.

Usage (on Windows x64):
    python packaging/windows/build_standalone_windows.py --out dist/windows-standalone
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

APP_NAME = "Paxini Grip"
EXPECTED_GEN3_MODEL_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"

# Pinned astral-sh/python-build-standalone CPython 3.12.16 Windows x64 (install_only)
PBS_RELEASE_TAG = "20261215"
PBS_FILENAME = "cpython-3.12.16+20261215-x86_64-pc-windows-msvc-install_only.tar.gz"
PBS_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    "20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz"
)
PBS_SHA256 = "b5bd28026facbca690b9bd546d98e638a1fa9351298de0896f0d31073c4e7a81"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_project_version(repo_root: Path = REPO_ROOT) -> str:
    txt = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.MULTILINE)
    if not m:
        raise RuntimeError("Could not parse project version from pyproject.toml")
    return m.group(1)


def git_metadata(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    def _git(*args: str) -> str:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "sha7": _git("rev-parse", "--short=7", "HEAD"),
        "build_number": _git("rev-list", "--count", "HEAD"),
    }


def installer_filename(version: str, sha7: str) -> str:
    return f"Paxini-Grip-Setup-{version}-{sha7}-win64.exe"


def generate_windows_icon(out_dir: Path) -> Dict[str, str]:
    """Generate a crisp multi-resolution Windows `.ico` and 1024px `.png` tactile-dome icon."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "PaxiniGrip.png"
    ico_path = out_dir / "PaxiniGrip.ico"

    size = 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-teal industrial tile matching macOS Paxini Grip.app icon
    draw.rounded_rectangle((48, 48, size - 48, size - 48), radius=210, fill=(16, 38, 44, 255))
    draw.rounded_rectangle(
        (72, 72, size - 72, size - 72),
        radius=190,
        outline=(112, 232, 190, 220),
        width=16,
    )
    draw.ellipse((190, 220, 834, 780), fill=(36, 74, 82, 255), outline=(112, 232, 190, 255), width=14)
    draw.ellipse((280, 320, 744, 680), fill=(245, 196, 81, 255), outline=(255, 236, 179, 255), width=10)
    for gx in (-130, 0, 130):
        for gy in (-90, 0, 90):
            cx, cy = 512 + gx, 500 + gy
            r = 26 if (gx == 0 and gy == 0) else 18
            fill = (242, 78, 72, 255) if (gx == 0 and gy == 0) else (16, 38, 44, 255)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill)

    img.save(png_path, format="PNG")
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return {"png": str(png_path), "ico": str(ico_path)}


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
    print(f"  $ {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env, check=True)


def _download_and_verify_pbs(
    cache_dir: Path,
    *,
    url: str = PBS_URL,
    expected_sha256: str = PBS_SHA256,
    filename: str = PBS_FILENAME,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tarball = cache_dir / filename
    if tarball.is_file():
        actual = sha256_file(tarball)
        if actual.lower() == expected_sha256.lower():
            print(f"  Using cached verified runtime archive: {tarball} ({actual})", flush=True)
            return tarball
        print(f"  Cached runtime checksum mismatch ({actual}); re-downloading...", flush=True)
        tarball.unlink()

    print(f"  Downloading {url} ...", flush=True)
    tmp = tarball.with_suffix(".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "paxini-grip-windows-builder/0.1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    actual = sha256_file(tmp)
    if actual.lower() != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"python-build-standalone SHA-256 verification FAILED!\n"
            f"  Expected: {expected_sha256}\n"
            f"  Actual  : {actual}"
        )
    tmp.replace(tarball)
    print(f"  Verified python-build-standalone SHA-256: {actual}", flush=True)
    return tarball


def _extract_tarball_safe(tarball: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "r:gz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
    py_root = dest_dir / "python"
    if not (py_root / "python.exe").is_file():
        raise RuntimeError(f"Expected python.exe inside extracted archive at {py_root}")
    return py_root


def _find_vcvars64() -> Optional[Path]:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.is_file():
        res = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            vs_root = Path(res.stdout.strip())
            cand = vs_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    for year in ("2022", "2019"):
        for edition in ("Enterprise", "Professional", "Community", "BuildTools"):
            cand = Path(rf"C:\Program Files\Microsoft Visual Studio\{year}\{edition}\VC\Auxiliary\Build\vcvars64.bat")
            if cand.is_file():
                return cand
    return None


def _compile_windows_launchers(
    *,
    c_source: Path,
    ico_path: Path,
    stage_dir: Path,
    work_dir: Path,
) -> Tuple[Path, Path]:
    """Compile PaxiniGrip.exe (GUI, zero console) and PaxiniGripCLI.exe (console)."""
    build_c = work_dir / "launcher_build"
    build_c.mkdir(parents=True, exist_ok=True)
    gui_exe = stage_dir / "PaxiniGrip.exe"
    cli_exe = stage_dir / "PaxiniGripCLI.exe"

    rc_file = build_c / "PaxiniGrip.rc"
    ico_copy = build_c / "PaxiniGrip.ico"
    shutil.copy2(ico_path, ico_copy)
    rc_file.write_text('1 ICON "PaxiniGrip.ico"\n', encoding="utf-8")

    vcvars = _find_vcvars64()
    if shutil.which("cl.exe") is not None or vcvars is not None:
        res_file = build_c / "PaxiniGrip.res"
        bat_lines: List[str] = ["@echo off", "setlocal"]
        if vcvars is not None and shutil.which("cl.exe") is None:
            bat_lines.append(f'call "{vcvars}"')
            bat_lines.append("if errorlevel 1 exit /b 1")
        bat_lines.extend([
            f'rc.exe /nologo /fo "{res_file}" "{rc_file}"',
            f'if exist "{res_file}" goto with_res',
            f'cl.exe /nologo /O2 /W4 /WX /DUNICODE /D_UNICODE /DPAXINI_GUI_LAUNCHER "{c_source}" /Fe:"{gui_exe}" /link /SUBSYSTEM:WINDOWS kernel32.lib user32.lib shell32.lib',
            "if errorlevel 1 exit /b 1",
            f'cl.exe /nologo /O2 /W4 /WX /DUNICODE /D_UNICODE "{c_source}" /Fe:"{cli_exe}" /link /SUBSYSTEM:CONSOLE kernel32.lib user32.lib shell32.lib',
            "if errorlevel 1 exit /b 1",
            "exit /b 0",
            ":with_res",
            f'cl.exe /nologo /O2 /W4 /WX /DUNICODE /D_UNICODE /DPAXINI_GUI_LAUNCHER "{c_source}" "{res_file}" /Fe:"{gui_exe}" /link /SUBSYSTEM:WINDOWS kernel32.lib user32.lib shell32.lib',
            "if errorlevel 1 exit /b 1",
            f'cl.exe /nologo /O2 /W4 /WX /DUNICODE /D_UNICODE "{c_source}" "{res_file}" /Fe:"{cli_exe}" /link /SUBSYSTEM:CONSOLE kernel32.lib user32.lib shell32.lib',
            "if errorlevel 1 exit /b 1",
            "exit /b 0",
        ])
        bat_path = build_c / "compile_msvc.cmd"
        bat_path.write_bytes(("\r\n".join(bat_lines) + "\r\n").encode("utf-8"))
        print("  Compiling PaxiniGrip.exe (GUI) & PaxiniGripCLI.exe (CLI) via MSVC ...", flush=True)
        subprocess.run(["cmd.exe", "/d", "/c", str(bat_path)], cwd=str(build_c), check=True)
        return gui_exe, cli_exe

    gcc = shutil.which("gcc")
    if gcc is not None:
        res_args: List[str] = []
        windres = shutil.which("windres")
        if windres:
            res_obj = build_c / "PaxiniGrip.o"
            res_w = subprocess.run([windres, str(rc_file), "-O", "coff", "-o", str(res_obj)], cwd=str(build_c))
            if res_w.returncode == 0 and res_obj.is_file():
                res_args = [str(res_obj)]
        print("  Compiling PaxiniGrip.exe (MinGW -mwindows) ...", flush=True)
        _run([
            gcc, "-O2", "-Wall", "-Werror", "-municode", "-mwindows",
            "-DPAXINI_GUI_LAUNCHER", str(c_source), *res_args,
            "-o", str(gui_exe), "-lkernel32", "-luser32", "-lshell32",
        ], cwd=build_c)
        print("  Compiling PaxiniGripCLI.exe (MinGW -mconsole) ...", flush=True)
        _run([
            gcc, "-O2", "-Wall", "-Werror", "-municode", "-mconsole",
            str(c_source), *res_args,
            "-o", str(cli_exe), "-lkernel32", "-luser32", "-lshell32",
        ], cwd=build_c)
        return gui_exe, cli_exe

    raise RuntimeError(
        "No C compiler found on Windows (MSVC cl.exe or MinGW gcc required to build PaxiniGrip.exe)."
    )


def _find_iscc() -> Path:
    found = shutil.which("ISCC.exe") or shutil.which("iscc")
    if found:
        return Path(found)
    for base in (
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("LOCALAPPDATA", ""),
    ):
        if not base:
            continue
        for rel in (r"Inno Setup 6\ISCC.exe", r"Programs\Inno Setup 6\ISCC.exe"):
            cand = Path(base) / rel
            if cand.is_file():
                return cand
    raise RuntimeError("Inno Setup 6 compiler (ISCC.exe) not found. Install via `choco install innosetup -y`.")


def _slim_windows_runtime(rt: Path) -> None:
    """Remove dev/test/GUI-framework bloat from the bundled Windows CPython runtime."""
    lib = rt / "Lib"
    sp = lib / "site-packages"
    dlls = rt / "DLLs"

    remove_dirs = [
        rt / "include",
        rt / "tcl",
        lib / "test",
        lib / "idlelib",
        lib / "tkinter",
        lib / "turtledemo",
        lib / "ensurepip",
        lib / "lib2to3",
        lib / "pydoc_data",
        lib / "unittest" / "test",
    ]
    for d in remove_dirs:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    for rel in ("Lib/turtle.py",):
        p = rt / rel
        if p.exists():
            p.unlink(missing_ok=True)

    if dlls.is_dir():
        for pat in ("_tkinter*.pyd", "tcl*.dll", "tk*.dll"):
            for f in dlls.glob(pat):
                f.unlink(missing_ok=True)

    # Remove build tooling (pip / setuptools / wheel) not needed at runtime.
    if sp.is_dir():
        for pat in ("pip", "pip-*", "setuptools", "setuptools-*", "wheel", "wheel-*", "pkg_resources", "_distutils_hack", "distutils-precedence.pth"):
            for p in sp.glob(pat):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)

        for p in list(sp.rglob("*")):
            if not p.exists():
                continue
            if p.is_dir() and p.name in ("tests", "testing_tests", "__pycache__"):
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file() and (
                p.name == "direct_url.json"
                or p.suffix in (".pyc", ".pyo", ".pyi", ".pyx", ".pxd", ".pxi")
            ):
                p.unlink(missing_ok=True)

    # Remove pip's Scripts/rerun.exe wrapper shim when the native Rust rerun_cli/rerun.exe
    # binary is present; pip entry-point .exe wrappers hardcode the build-runner Python path.
    native_rerun = sp / "rerun_cli" / "rerun.exe"
    scripts_rerun = rt / "Scripts" / "rerun.exe"
    if native_rerun.is_file() and scripts_rerun.is_file():
        scripts_rerun.unlink(missing_ok=True)

    for p in list(rt.rglob("__pycache__")):
        shutil.rmtree(p, ignore_errors=True)
    for ext in ("*.pyc", "*.pyo"):
        for p in list(rt.rglob(ext)):
            p.unlink(missing_ok=True)


def _bundle_quick_start_docs(
    *,
    src_archive: Path,
    res_dir: Path,
    version: str,
    sha7: str,
) -> List[str]:
    """Copy EN/ZH/BM & Bahasa Indonesia quick-start sheets and Windows ADMIN_PROVISIONING.md."""
    qs_out = res_dir / "quick_start"
    qs_out.mkdir(parents=True, exist_ok=True)
    bundled: List[str] = []

    # 1. Pre-rendered committed Bahasa Indonesia A4 PDF & HTML from docs/quick_start/
    docs_qs = src_archive / "docs" / "quick_start"
    if docs_qs.is_dir():
        for src in sorted(docs_qs.iterdir()):
            if src.is_file() and src.suffix.lower() in (".pdf", ".html"):
                dst = qs_out / src.name
                if src.suffix.lower() == ".html":
                    txt = src.read_text(encoding="utf-8")
                    txt = txt.replace("__VERSION__", version).replace("__SHA__", sha7)
                    dst.write_text(txt, encoding="utf-8")
                else:
                    shutil.copy2(src, dst)
                bundled.append(f"resources/quick_start/{src.name}")

    # 2. Trilingual EN / 中文 / BM quick-start template (rendered HTML with version/SHA)
    en_tpl = src_archive / "packaging" / "macos" / "quick_start" / "Paxini-Grip-Worker-Quick-Start.html"
    if en_tpl.is_file():
        dst = qs_out / en_tpl.name
        txt = en_tpl.read_text(encoding="utf-8").replace("__VERSION__", version).replace("__SHA__", sha7)
        dst.write_text(txt, encoding="utf-8")
        if f"resources/quick_start/{en_tpl.name}" not in bundled:
            bundled.append(f"resources/quick_start/{en_tpl.name}")

    # 3. Windows ADMIN_PROVISIONING.md (with version/SHA substituted)
    admin_src = src_archive / "packaging" / "windows" / "ADMIN_PROVISIONING.md"
    if admin_src.is_file():
        admin_txt = admin_src.read_text(encoding="utf-8").replace("__VERSION__", version).replace("__SHA__", sha7)
        (res_dir / "ADMIN_PROVISIONING.md").write_text(admin_txt, encoding="utf-8")
        bundled.append("resources/ADMIN_PROVISIONING.md")

    return bundled


def _leak_audit(stage_dir: Path, *, repo_root: Path, work_dir: Path) -> None:
    """Verify no build-host paths, direct_url.json, or stray editable .pth leaks ship."""
    problems: List[str] = []
    for p in stage_dir.rglob("direct_url.json"):
        problems.append(f"direct_url.json present: {p.relative_to(stage_dir)}")

    needles = [
        str(repo_root.resolve()).lower(),
        str(work_dir.resolve()).lower(),
        "paxini_repo_root",
    ]
    for p in list(stage_dir.rglob("*.pth")) + list(stage_dir.rglob("*.cfg")) + list((stage_dir / "resources" / "launcher").rglob("*.py")):
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for needle in needles[:2]:
            if needle and needle in txt:
                problems.append(f"build host path leak ({needle}) in {p.relative_to(stage_dir)}")

    if problems:
        raise RuntimeError("Leak audit FAILED:\n  - " + "\n  - ".join(problems))
    print("  Leak audit: CLEAN", flush=True)


def build_windows_installer(
    *,
    out_dir: Path,
    repo_root: Path = REPO_ROOT,
    pbs_tarball: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    skip_iscc: bool = False,
) -> Dict[str, Any]:
    if sys.platform != "win32":
        raise RuntimeError("build_standalone_windows.py must run on Windows x64 (win32).")

    version = read_project_version(repo_root)
    git_info = git_metadata(repo_root)
    git_sha = git_info["git_sha"]
    sha7 = git_info["sha7"]
    build_number = git_info["build_number"]
    build_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    setup_name = installer_filename(version, sha7)

    out_root = Path(out_dir).resolve()
    work = out_root / "work"
    if work.exists():
        shutil.rmtree(work)
    src_dir = work / "src"
    wheels_dir = work / "wheels"
    stage_dir = work / "stage"
    rt_dir = stage_dir / "runtime"
    res_dir = stage_dir / "resources"
    for d in (out_root, src_dir, wheels_dir, stage_dir, res_dir / "launcher", res_dir / "models"):
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n==> [1/9] Verify & extract pinned python-build-standalone ({PBS_FILENAME})", flush=True)
    if pbs_tarball is not None:
        tarball = Path(pbs_tarball).resolve()
        actual = sha256_file(tarball)
        if actual.lower() != PBS_SHA256.lower():
            raise RuntimeError(f"Provided PBS tarball SHA-256 mismatch: {actual} != {PBS_SHA256}")
    else:
        tarball = _download_and_verify_pbs(cache_dir or (out_root / ".cache"))
    extracted_py = _extract_tarball_safe(tarball, work / "pbs")
    shutil.copytree(extracted_py, rt_dir)
    py_exe = rt_dir / "python.exe"
    pyw_exe = rt_dir / "pythonw.exe"
    if not py_exe.is_file() or not pyw_exe.is_file():
        raise RuntimeError("Bundled Windows runtime must contain both python.exe and pythonw.exe")

    # Start from a clean site-packages inside the private runtime
    sp_dir = rt_dir / "Lib" / "site-packages"
    if sp_dir.is_dir():
        for entry in sp_dir.iterdir():
            if entry.name == "README.txt":
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    _run([py_exe, "-I", "-m", "ensurepip", "--default-pip"])

    print(f"\n==> [2/9] Export committed git archive HEAD ({sha7}) & build non-editable wheel", flush=True)
    archive_tar = work / "head.tar"
    _run(["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(archive_tar), "HEAD"])
    with tarfile.open(archive_tar, "r:") as tf:
        try:
            tf.extractall(src_dir, filter="data")
        except TypeError:
            tf.extractall(src_dir)
    _run([
        py_exe, "-I", "-m", "pip", "wheel",
        "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
        "-w", str(wheels_dir), str(src_dir),
    ])
    wheels = list(wheels_dir.glob("paxini_grip-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected 1 paxini_grip wheel, found: {wheels}")
    wheel_path = wheels[0]
    wheel_sha = sha256_file(wheel_path)
    print(f"  Built wheel: {wheel_path.name} sha256={wheel_sha}", flush=True)

    print("\n==> [3/9] Install wheel + runtime dependencies (binary wheels only, no cache)", flush=True)
    _run([
        py_exe, "-I", "-m", "pip", "install",
        "--no-cache-dir", "--disable-pip-version-check", "--no-compile",
        "--only-binary=:all:",
        f"{wheel_path}[game,factory]",
        "scipy",
        "requests",
    ])
    _run([py_exe, "-I", "-m", "pip", "check"])
    freeze_res = subprocess.run(
        [str(py_exe), "-I", "-m", "pip", "list", "--format=freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    packages = sorted(line.strip() for line in freeze_res.stdout.splitlines() if line.strip())
    (work / "freeze.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")

    # Verify rerun.exe is present inside the bundled runtime
    rerun_candidates = [
        rt_dir / "Scripts" / "rerun.exe",
        rt_dir / "Lib" / "site-packages" / "rerun_cli" / "rerun.exe",
    ]
    if not any(p.is_file() for p in rerun_candidates):
        raise RuntimeError(f"Bundled rerun.exe not found in {[str(p) for p in rerun_candidates]}")

    print("\n==> [4/9] Generate Windows multi-resolution PaxiniGrip.ico", flush=True)
    ico_out = subprocess.run(
        [
            str(py_exe),
            "-I",
            "-c",
            (
                "import importlib.util, json; from pathlib import Path; "
                f"spec = importlib.util.spec_from_file_location('b', r'{Path(__file__).resolve()}'); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                f"print(json.dumps(m.generate_windows_icon(Path(r'{res_dir}'))))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    icon_paths = json.loads(ico_out.stdout.strip())
    print(f"  Generated icon: {icon_paths['ico']}", flush=True)

    print("\n==> [5/9] Slim runtime (strip tests, tkinter, pip/setuptools, bytecode)", flush=True)
    _slim_windows_runtime(rt_dir)

    print("\n==> [6/9] Stage launcher, Gen-3 model, pilot configs, quick-start guides", flush=True)
    shutil.copy2(src_dir / "packaging" / "windows" / "launcher" / "paxini_app_launcher.py", res_dir / "launcher" / "paxini_app_launcher.py")
    shutil.copy2(src_dir / "packaging" / "windows" / "pilot_config.env", res_dir / "pilot_config.env")
    shutil.copy2(src_dir / "packaging" / "windows" / "pilot_config.id-ID.env", res_dir / "pilot_config.id-ID.env")
    default_tasks_src = src_dir / "packaging" / "windows" / "default_batch_tasks.json"
    if default_tasks_src.is_file():
        shutil.copy2(default_tasks_src, res_dir / "default_batch_tasks.json")
    shutil.copy2(src_dir / "LICENSE", res_dir / "LICENSE.txt")

    model_src = src_dir / "models" / "paper_bag_tacnet.npz"
    model_meta_src = src_dir / "models" / "paper_bag_tacnet_meta.json"
    model_dst = res_dir / "models" / model_src.name
    shutil.copy2(model_src, model_dst)
    if model_meta_src.is_file():
        shutil.copy2(model_meta_src, res_dir / "models" / model_meta_src.name)
    model_sha = sha256_file(model_dst)
    if model_sha != EXPECTED_GEN3_MODEL_SHA256:
        raise RuntimeError(
            f"Bundled Gen-3 model SHA-256 mismatch!\n"
            f"  Expected: {EXPECTED_GEN3_MODEL_SHA256}\n"
            f"  Actual  : {model_sha}"
        )
    print(f"  Verified Gen-3 model SHA-256: {model_sha}", flush=True)

    quick_start_files = _bundle_quick_start_docs(
        src_archive=src_dir,
        res_dir=res_dir,
        version=version,
        sha7=sha7,
    )

    py_ver = subprocess.run(
        [str(py_exe), "-I", "-c", "import platform; print(platform.python_version())"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    build_info: Dict[str, Any] = {
        "schema": "paxini_windows_build_info_v1",
        "app_name": APP_NAME,
        "app_version": version,
        "version": f"{version}-{sha7}",
        "bundle_version": build_number,
        "git_commit": git_sha,
        "git_commit_short": sha7,
        "source": f"git archive {sha7} (non-editable wheel install)",
        "paxini_grip_wheel_sha256": wheel_sha,
        "build_utc": build_utc,
        "python_version": py_ver,
        "python_runtime": f"python-build-standalone {PBS_RELEASE_TAG} x86_64-pc-windows-msvc install_only",
        "python_runtime_sha256": PBS_SHA256,
        "architecture": "win64",
        "installer_filename": setup_name,
        "install_dir_default": r"%LOCALAPPDATA%\Programs\Paxini Grip",
        "privileges_required": "lowest",
        "worker_data_dir": r"%LOCALAPPDATA%\PaxiniGrip",
        "collection_only_defaults": {
            "PAXINI_PILOT_COLLECTION_ONLY": "1",
            "PAXINI_DISABLE_ONLINE_LEARNING": "1",
            "PAXINI_ALLOW_AUTO_PROMOTE": "0",
        },
        "bundled_model": "resources/models/paper_bag_tacnet.npz",
        "bundled_model_generation": "Gen-3",
        "bundled_model_sha256": model_sha,
        "quick_start": quick_start_files,
        "packages": packages,
    }
    (res_dir / "BUILD_INFO.json").write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")

    print("\n==> [7/9] Compile native Win32 launchers (PaxiniGrip.exe GUI + PaxiniGripCLI.exe)", flush=True)
    _compile_windows_launchers(
        c_source=src_dir / "packaging" / "windows" / "launcher" / "PaxiniGrip.c",
        ico_path=Path(icon_paths["ico"]),
        stage_dir=stage_dir,
        work_dir=work,
    )

    print("\n==> [8/9] Leak audit (no host build paths or editable metadata)", flush=True)
    _leak_audit(stage_dir, repo_root=repo_root, work_dir=work)

    setup_exe = out_root / setup_name
    if not skip_iscc:
        print("\n==> [9/9] Compile Inno Setup 6 installer (zero-UAC per-user .exe)", flush=True)
        iscc = _find_iscc()
        iss_path = src_dir / "packaging" / "windows" / "paxini_grip.iss"
        _run([
            iscc,
            f"/DMyAppVersion={version}",
            f"/DMyAppSha7={sha7}",
            f"/DMySourceDir={stage_dir}",
            f"/DMyOutputDir={out_root}",
            f"/DMyOutputBaseFilename={setup_exe.stem}",
            f"/DMyIconFile={icon_paths['ico']}",
            str(iss_path),
        ])
        if not setup_exe.is_file():
            raise RuntimeError(f"Inno Setup finished but expected installer not found: {setup_exe}")
        exe_sha = sha256_file(setup_exe)
        exe_bytes = setup_exe.stat().st_size
        build_info["installer_sha256"] = exe_sha
        build_info["installer_bytes"] = exe_bytes
    else:
        exe_sha = ""
        exe_bytes = 0

    out_build_info = out_root / "BUILD_INFO.json"
    out_build_info.write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")

    sums_lines: List[str] = []
    if setup_exe.is_file():
        sums_lines.append(f"{exe_sha}  {setup_exe.name}")
    sums_lines.append(f"{sha256_file(out_build_info)}  {out_build_info.name}")
    sums_path = out_root / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    print("\n==> Build complete:", flush=True)
    if setup_exe.is_file():
        print(f"  Installer  : {setup_exe} ({exe_bytes:,} bytes)", flush=True)
        print(f"  SHA-256    : {exe_sha}", flush=True)
    print(f"  SHA256SUMS : {sums_path}", flush=True)
    print(f"  BUILD_INFO : {out_build_info}", flush=True)
    return build_info


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "dist" / "windows-standalone",
        help="Output directory for the Windows installer, SHA256SUMS.txt, and BUILD_INFO.json.",
    )
    ap.add_argument(
        "--pbs-tarball",
        type=Path,
        default=None,
        help="Optional pre-downloaded python-build-standalone Windows x64 install_only tarball.",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional cache directory for python-build-standalone downloads.",
    )
    ap.add_argument(
        "--skip-iscc",
        action="store_true",
        help="Stage bundle and compile launchers only without running Inno Setup.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    build_windows_installer(
        out_dir=args.out,
        repo_root=REPO_ROOT,
        pbs_tarball=args.pbs_tarball,
        cache_dir=args.cache_dir,
        skip_iscc=args.skip_iscc,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
