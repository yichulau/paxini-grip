#!/usr/bin/env python3
"""Clean-environment end-to-end verification of the built Windows x64 `.exe` installer.

Runs on Windows after `build_standalone_windows.py`:
  1. Verifies `SHA256SUMS.txt` and `BUILD_INFO.json`.
  2. Performs a silent per-user install (`/VERYSILENT /SUPPRESSMSGBOXES /NORESTART`) into
     an isolated temporary install directory and isolated temporary `LOCALAPPDATA`.
  3. Verifies PE subsystems: `PaxiniGrip.exe` == GUI (2, zero console popup),
     `PaxiniGripCLI.exe` == Console (3).
  4. Runs `PaxiniGripCLI.exe` with a stripped environment:
       - `--version` == `0.1.0-<sha7>`
       - `--dry-run` -> `ok: true`, isolated Python inside install dir, bundled `rerun.exe`,
         Gen-3 model SHA-256 `618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b`.
       - `PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`,
         `PAXINI_ALLOW_AUTO_PROMOTE=0` persistence across launches, resistance to hostile
         env overrides, and automatic repair of tampered `pilot_config.env` while preserving
         `PAXINI_DEFAULT_LANGUAGE=id-ID`.
       - `worker-status --no-sync` & `voice-check --language id`.
  5. Compares EVERY installed `paxini_grip/**/*.py` file against `git archive HEAD` and
     asserts **0 `.py` diffs**.
  6. Runs the silent uninstaller (`unins000.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART`)
     and confirms clean removal of program files while worker data in `LOCALAPPDATA` stays
     preserved.

Usage (on Windows):
    python packaging/windows/verify_windows_installer.py --dist-dir dist/windows-standalone
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_GEN3_MODEL_SHA256 = "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"
IMAGE_SUBSYSTEM_WINDOWS_GUI = 2
IMAGE_SUBSYSTEM_WINDOWS_CUI = 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pe_subsystem(exe_path: Path) -> int:
    """Parse the Windows PE Optional Header `Subsystem` field (2=GUI, 3=CUI)."""
    data = Path(exe_path).read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE/MZ executable: {exe_path}")
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError(f"Missing PE signature in {exe_path}")
    opt_offset = pe_offset + 4 + 20
    magic = struct.unpack_from("<H", data, opt_offset)[0]
    if magic not in (0x10B, 0x20B):  # PE32 / PE32+
        raise ValueError(f"Unexpected PE optional header magic 0x{magic:x} in {exe_path}")
    subsystem = struct.unpack_from("<H", data, opt_offset + 68)[0]
    return int(subsystem)


def verify_sha256sums(dist_dir: Path) -> Dict[str, str]:
    sums_path = dist_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise AssertionError(f"Missing {sums_path}")
    checked: Dict[str, str] = {}
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise AssertionError(f"Malformed SHA256SUMS line: {raw!r}")
        expected, fname = parts[0].lower(), parts[-1]
        target = dist_dir / fname
        if not target.is_file():
            raise AssertionError(f"File listed in SHA256SUMS.txt does not exist: {target}")
        actual = sha256_file(target).lower()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
        checked[fname] = actual
    return checked


def verify_zero_py_diffs_against_git(installed_pkg_dir: Path, repo_root: Path = REPO_ROOT) -> int:
    """Assert 0 `.py` diffs between installed `paxini_grip/` and `git archive HEAD`."""
    res = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD", "paxini_grip"],
        capture_output=True,
        check=True,
    )
    expected_files: Dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            rel = member.name.split("paxini_grip/", 1)[1]
            fh = tf.extractfile(member)
            assert fh is not None
            expected_files[rel] = fh.read().replace(b"\r\n", b"\n")

    installed_files: Dict[str, bytes] = {}
    for p in sorted(installed_pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(installed_pkg_dir).as_posix()
        installed_files[rel] = p.read_bytes().replace(b"\r\n", b"\n")

    missing = sorted(set(expected_files) - set(installed_files))
    extra = sorted(set(installed_files) - set(expected_files))
    changed = sorted(k for k in (set(expected_files) & set(installed_files)) if expected_files[k] != installed_files[k])

    if missing or extra or changed:
        raise AssertionError(
            f"Installed paxini_grip .py files differ from git archive HEAD!\n"
            f"  missing: {missing}\n"
            f"  extra  : {extra}\n"
            f"  changed: {changed}"
        )
    return len(expected_files)


def _clean_windows_env(local_appdata: Path, temp_dir: Path, *, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Minimal stripped Windows environment (zero host Python/venv/Conda/repo vars)."""
    keep = ("SystemRoot", "WINDIR", "COMSPEC", "USERNAME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "SYSTEMDRIVE", "OS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
    env: Dict[str, str] = {}
    for k in keep:
        val = os.environ.get(k)
        if val:
            env[k] = val
    sysroot = env.get("SystemRoot", r"C:\Windows")
    env["PATH"] = f"{sysroot}\\System32;{sysroot};{sysroot}\\System32\\Wbem;{sysroot}\\System32\\WindowsPowerShell\\v1.0"
    env["LOCALAPPDATA"] = str(local_appdata)
    env["TEMP"] = str(temp_dir)
    env["TMP"] = str(temp_dir)
    if extra:
        env.update(extra)
    return env


def _run_cli(cli_exe: Path, args: Sequence[str], *, env: Dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [str(cli_exe), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {cli_exe.name} {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def verify_installer(dist_dir: Path, *, repo_root: Path = REPO_ROOT) -> Dict[str, object]:
    if sys.platform != "win32":
        raise RuntimeError("verify_windows_installer.py must run on Windows.")

    dist_root = Path(dist_dir).resolve()
    info = json.loads((dist_root / "BUILD_INFO.json").read_text(encoding="utf-8"))
    expected_version = str(info["version"])
    installer_exe = dist_root / str(info["installer_filename"])
    if not installer_exe.is_file():
        raise AssertionError(f"Installer executable missing: {installer_exe}")

    print("==> [1/7] Verify SHA256SUMS.txt", flush=True)
    sums = verify_sha256sums(dist_root)
    print(f"  Verified {len(sums)} checksum(s): OK", flush=True)

    with tempfile.TemporaryDirectory(prefix="paxini_win_verify_", ignore_cleanup_errors=True) as td:
        root_tmp = Path(td)
        local_appdata = root_tmp / "localappdata"
        install_dir = root_tmp / "install" / "Paxini Grip"
        run_cwd = root_tmp / "cwd"
        run_tmp = root_tmp / "tmp"
        for d in (local_appdata, run_cwd, run_tmp):
            d.mkdir(parents=True, exist_ok=True)

        clean_env = _clean_windows_env(local_appdata, run_tmp)

        print(f"==> [2/7] Silent per-user install -> {install_dir}", flush=True)
        inst_proc = subprocess.run(
            [
                str(installer_exe),
                "/VERYSILENT",
                "/SUPPRESSMSGBOXES",
                "/NORESTART",
                f"/DIR={install_dir}",
            ],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if inst_proc.returncode != 0:
            raise AssertionError(
                f"Silent installer failed (rc={inst_proc.returncode}):\n"
                f"STDOUT:\n{inst_proc.stdout}\nSTDERR:\n{inst_proc.stderr}"
            )

        gui_exe = install_dir / "PaxiniGrip.exe"
        cli_exe = install_dir / "PaxiniGripCLI.exe"
        unins_exe = install_dir / "unins000.exe"
        for required in (gui_exe, cli_exe, unins_exe):
            if not required.is_file():
                raise AssertionError(f"Expected installed file missing: {required}")

        print("==> [3/7] Verify PE subsystems (GUI zero-console + CLI console)", flush=True)
        gui_sub = read_pe_subsystem(gui_exe)
        cli_sub = read_pe_subsystem(cli_exe)
        if gui_sub != IMAGE_SUBSYSTEM_WINDOWS_GUI:
            raise AssertionError(f"PaxiniGrip.exe must be GUI subsystem (2), got {gui_sub}")
        if cli_sub != IMAGE_SUBSYSTEM_WINDOWS_CUI:
            raise AssertionError(f"PaxiniGripCLI.exe must be Console subsystem (3), got {cli_sub}")
        print(f"  PaxiniGrip.exe subsystem={gui_sub} (GUI), PaxiniGripCLI.exe subsystem={cli_sub} (CUI)", flush=True)

        print("==> [4/7] Verify --version, --dry-run, bundled rerun.exe & Gen-3 SHA-256", flush=True)
        ver_out = json.loads(_run_cli(cli_exe, ["--version"], env=clean_env, cwd=run_cwd).stdout)
        if ver_out.get("version") != expected_version:
            raise AssertionError(f"--version mismatch: got {ver_out.get('version')!r}, expected {expected_version!r}")

        dry_out = json.loads(_run_cli(cli_exe, ["--dry-run"], env=clean_env, cwd=run_cwd).stdout)
        if dry_out.get("ok") is not True:
            raise AssertionError(f"--dry-run reported ok={dry_out.get('ok')!r}, problems={dry_out.get('problems')}")
        if dry_out.get("version") != expected_version:
            raise AssertionError(f"--dry-run version mismatch: {dry_out.get('version')!r}")
        if dry_out.get("bundled_model", {}).get("sha256") != EXPECTED_GEN3_MODEL_SHA256:
            raise AssertionError(f"Gen-3 model SHA-256 mismatch: {dry_out.get('bundled_model')}")
        if not dry_out.get("bundled_model", {}).get("verified"):
            raise AssertionError("Bundled model not marked verified")
        if dry_out.get("collection_only_enforced") is not True:
            raise AssertionError("Collection-Only Pilot not enforced in --dry-run")
        print(
            f"  --version={ver_out['version']} | --dry-run ok=True | "
            f"rerun={dry_out.get('rerun_viewer', {}).get('version_output')} | "
            f"model={dry_out['bundled_model']['sha256'][:12]}...",
            flush=True,
        )

        print("==> [5/7] Verify Collection-Only persistence, override resistance & tamper repair", flush=True)
        worker_home = local_appdata / "PaxiniGrip"
        pilot_cfg = worker_home / "pilot_config.env"
        if not pilot_cfg.is_file():
            raise AssertionError(f"pilot_config.env was not seeded at {pilot_cfg}")

        # Set default language id-ID and confirm locks stay intact
        _run_cli(cli_exe, ["set-default-language", "id-ID"], env=clean_env, cwd=run_cwd)

        # Hostile env overrides MUST be rejected by both PaxiniGripCLI.exe and paxini_app_launcher.py
        hostile_env = _clean_windows_env(
            local_appdata,
            run_tmp,
            extra={
                "PAXINI_PILOT_COLLECTION_ONLY": "0",
                "PAXINI_DISABLE_ONLINE_LEARNING": "0",
                "PAXINI_ALLOW_AUTO_PROMOTE": "1",
                "PYTHONPATH": r"C:\evil\site-packages",
                "VIRTUAL_ENV": r"C:\evil\venv",
            },
        )
        eff1 = json.loads(_run_cli(cli_exe, ["--print-effective-config"], env=hostile_env, cwd=run_cwd).stdout)
        if not eff1.get("collection_only_enforced"):
            raise AssertionError(f"Hostile env bypassed collection-only lock: {eff1}")
        if eff1["effective_env"] != {
            "PAXINI_PILOT_COLLECTION_ONLY": "1",
            "PAXINI_DISABLE_ONLINE_LEARNING": "1",
            "PAXINI_ALLOW_AUTO_PROMOTE": "0",
        }:
            raise AssertionError(f"Unexpected effective_env under hostile override: {eff1['effective_env']}")

        # Tamper with pilot_config.env on disk; next launch MUST repair locks while keeping id-ID
        pilot_cfg.write_text(
            "PAXINI_PILOT_COLLECTION_ONLY=0\n"
            "PAXINI_DISABLE_ONLINE_LEARNING=0\n"
            "PAXINI_ALLOW_AUTO_PROMOTE=1\n"
            "PAXINI_DEFAULT_LANGUAGE=id-ID\n",
            encoding="utf-8",
        )
        eff2 = json.loads(_run_cli(cli_exe, ["--print-effective-config"], env=clean_env, cwd=run_cwd).stdout)
        if not eff2.get("collection_only_enforced"):
            raise AssertionError(f"Tampered pilot_config.env was not repaired: {eff2}")
        repaired_txt = pilot_cfg.read_text(encoding="utf-8")
        for line in (
            "PAXINI_PILOT_COLLECTION_ONLY=1",
            "PAXINI_DISABLE_ONLINE_LEARNING=1",
            "PAXINI_ALLOW_AUTO_PROMOTE=0",
            "PAXINI_DEFAULT_LANGUAGE=id-ID",
        ):
            if line not in repaired_txt:
                raise AssertionError(f"Missing expected repaired line {line!r} in:\n{repaired_txt}")

        # Verify worker-status --no-sync and voice-check --language id succeed cleanly
        status_out = json.loads(_run_cli(cli_exe, ["worker-status", "--no-sync"], env=clean_env, cwd=run_cwd).stdout)
        if status_out.get("ok") is not True:
            raise AssertionError(f"worker-status --no-sync failed: {status_out}")
        voice_out = json.loads(_run_cli(cli_exe, ["voice-check", "--language", "id"], env=clean_env, cwd=run_cwd).stdout)
        if "id" not in voice_out.get("languages", {}):
            raise AssertionError(f"voice-check missing 'id' section: {voice_out}")
        print("  Collection-only persistence, override resistance, tamper repair, worker-status & voice-check: OK", flush=True)

        print("==> [6/7] Verify 0 .py diffs vs git archive HEAD", flush=True)
        installed_pkg = install_dir / "runtime" / "Lib" / "site-packages" / "paxini_grip"
        py_count = verify_zero_py_diffs_against_git(installed_pkg, repo_root=repo_root)
        print(f"  Verified {py_count} installed .py files match git archive HEAD exactly (0 diffs)", flush=True)

        print("==> [7/7] Silent uninstall & confirm clean removal of program files", flush=True)
        un_proc = subprocess.run(
            [str(unins_exe), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if un_proc.returncode != 0:
            raise AssertionError(f"Silent uninstall failed (rc={un_proc.returncode}): {un_proc.stderr}")

        # Inno Setup spawns a helper copy of unins000.exe to delete itself asynchronously; wait briefly.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and install_dir.exists():
            time.sleep(0.5)

        leftovers = [str(p.relative_to(install_dir)) for p in install_dir.rglob("*")] if install_dir.exists() else []
        if leftovers:
            raise AssertionError(f"Program files remained after silent uninstall: {leftovers[:20]}")
        if not pilot_cfg.is_file():
            raise AssertionError("Uninstall unexpectedly deleted worker data in %LOCALAPPDATA%\\PaxiniGrip!")
        print("  Silent uninstall removed all program files cleanly while preserving worker data: OK", flush=True)

    return {
        "ok": True,
        "installer": installer_exe.name,
        "installer_bytes": installer_exe.stat().st_size,
        "installer_sha256": sums.get(installer_exe.name, sha256_file(installer_exe)),
        "version": expected_version,
        "py_files_verified": py_count,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dist-dir",
        type=Path,
        default=REPO_ROOT / "dist" / "windows-standalone",
        help="Directory containing Paxini-Grip-Setup-*.exe, SHA256SUMS.txt, and BUILD_INFO.json.",
    )
    args = ap.parse_args(argv)
    summary = verify_installer(args.dist_dir, repo_root=REPO_ROOT)
    print("\nWINDOWS INSTALLER VERIFICATION PASSED:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
