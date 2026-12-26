#!/usr/bin/env python3
"""Reproducible macOS `Paxini Grip.app` bundle builder for everyday factory workers.

Generates a clean, self-contained macOS `.app` bundle:
    <out>/Paxini Grip.app/
      Contents/
        Info.plist
        MacOS/paxini-grip-launcher          (0o755 executable, zero terminal needed)
        Resources/PaxiniGrip.png            (and PaxiniGrip.icns when macOS iconutil is available)
        Resources/version_manifest.json     (app version, build SHA, signing instructions)
        Resources/quick_start/*.pdf|*.html  (worker quick-start sheets, incl. Bahasa Indonesia)

Security & Apple Gatekeeper compliance:
- NEVER removes `com.apple.quarantine` extended attributes or weakens Gatekeeper.
- Detects whether a `Developer ID Application` signing identity is installed on the
  build host. If absent, creates a clean interim local-use launcher and prints/records
  the exact `codesign` and `xcrun notarytool` commands needed for production distribution.

Usage:
    .venv/bin/python scripts/build_macos_worker_app.py --out dist
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "Paxini Grip"
BUNDLE_ID = "com.paxini.grip.worker"
EXECUTABLE_NAME = "paxini-grip-launcher"
ICON_BASENAME = "PaxiniGrip"


def _read_app_version() -> str:
    try:
        from paxini_grip import __version__

        return str(__version__)
    except Exception:
        return "0.1.0"


def _git_head_sha(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def detect_developer_id_identities() -> List[str]:
    """Return installed macOS `Developer ID Application` signing identities (empty if none)."""
    if sys.platform != "darwin" or shutil.which("security") is None:
        return []
    try:
        res = subprocess.run(
            ["security", "find-identity", "-v", "-p", "codesigning"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode != 0:
            return []
        identities: List[str] = []
        for line in res.stdout.splitlines():
            if "Developer ID Application:" in line:
                parts = line.split('"')
                if len(parts) >= 2:
                    identities.append(parts[1])
        return identities
    except Exception:
        return []


def signing_and_notarization_commands(
    app_bundle_path: Path,
    identity: str = "Developer ID Application: YOUR ORG NAME (TEAMID)",
) -> Dict[str, str]:
    """Exact Apple-compliant codesign + notarytool commands (zero Gatekeeper bypass)."""
    app_str = str(app_bundle_path)
    zip_str = str(app_bundle_path.with_suffix(".zip"))
    return {
        "codesign": (
            f'codesign --deep --force --options runtime --timestamp '
            f'--sign "{identity}" "{app_str}"'
        ),
        "verify_signature": f'codesign --verify --deep --strict --verbose=2 "{app_str}"',
        "package_zip": f'ditto -c -k --keepParent "{app_str}" "{zip_str}"',
        "notarize": (
            f'xcrun notarytool submit "{zip_str}" '
            '--keychain-profile "paxini-notary" --wait'
        ),
        "staple": f'xcrun stapler staple "{app_str}"',
        "assess_gatekeeper": f'spctl --assess --type execute --verbose=4 "{app_str}"',
    }


def generate_app_icon(resources_dir: Path) -> Dict[str, Optional[str]]:
    """Generate a crisp 1024x1024 geometric tactile-dome app icon (PNG + macOS .icns if available)."""
    resources_dir.mkdir(parents=True, exist_ok=True)
    png_path = resources_dir / f"{ICON_BASENAME}.png"
    icns_path: Optional[Path] = None

    from PIL import Image, ImageDraw

    size = 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-teal industrial macOS tile background
    draw.rounded_rectangle((48, 48, size - 48, size - 48), radius=210, fill=(16, 38, 44, 255))
    draw.rounded_rectangle(
        (72, 72, size - 72, size - 72),
        radius=190,
        outline=(112, 232, 190, 220),
        width=16,
    )

    # Tactile fingertip dome contour + golden bread ellipse + 3x3 taxel grid dots
    draw.ellipse((190, 220, 834, 780), fill=(36, 74, 82, 255), outline=(112, 232, 190, 255), width=14)
    draw.ellipse((280, 320, 744, 680), fill=(245, 196, 81, 255), outline=(255, 236, 179, 255), width=10)

    # Stylized 85-taxel pressure nodes in mint & amber
    for gx in (-130, 0, 130):
        for gy in (-90, 0, 90):
            cx, cy = 512 + gx, 500 + gy
            r = 26 if (gx == 0 and gy == 0) else 18
            fill = (242, 78, 72, 255) if (gx == 0 and gy == 0) else (16, 38, 44, 255)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill)

    img.save(png_path, format="PNG")

    # Convert to macOS .icns when iconutil is present
    if sys.platform == "darwin" and shutil.which("iconutil") is not None:
        with tempfile.TemporaryDirectory(prefix="paxini_iconset_") as td:
            iconset = Path(td) / f"{ICON_BASENAME}.iconset"
            iconset.mkdir()
            for px in (16, 32, 128, 256, 512):
                img.resize((px, px), Image.Resampling.LANCZOS).save(iconset / f"icon_{px}x{px}.png")
                img.resize((px * 2, px * 2), Image.Resampling.LANCZOS).save(
                    iconset / f"icon_{px}x{px}@2x.png"
                )
            candidate_icns = resources_dir / f"{ICON_BASENAME}.icns"
            res = subprocess.run(
                ["iconutil", "-c", "icns", str(iconset), "-o", str(candidate_icns)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and candidate_icns.exists():
                icns_path = candidate_icns

    return {
        "png": str(png_path),
        "icns": str(icns_path) if icns_path else None,
    }


QUICK_START_DIR_CANDIDATES = ("docs/quick_start",)
QUICK_START_SUFFIXES = (".pdf", ".html")


def bundle_quick_start_sheets(resources_dir: Path, repo_root: Path = REPO_ROOT) -> List[str]:
    """Copy pre-rendered worker quick-start sheets (e.g. the Indonesian 1-page A4 PDF) into the app.

    Sheets are rendered & verified (exactly 1 A4 page, no overflow) by
    ``packaging/macos/quick_start/render_quick_start.sh``; this only copies existing files.
    """
    copied: List[str] = []
    for rel in QUICK_START_DIR_CANDIDATES:
        src_dir = repo_root / rel
        if not src_dir.is_dir():
            continue
        for src in sorted(src_dir.iterdir()):
            if src.suffix.lower() in QUICK_START_SUFFIXES and src.is_file():
                dst_dir = resources_dir / "quick_start"
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_dir / src.name)
                copied.append(f"Contents/Resources/quick_start/{src.name}")
    return copied


def _render_launcher_script(*, default_repo_dir: Path, default_python: Optional[Path]) -> str:
    py_hint = str(default_python) if default_python else ""
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Everyday worker launcher for Paxini Grip.app
# Zero terminal, zero manual Python/venv/API keys/serial ports required.
# Security: Never modifies macOS Gatekeeper or quarantine extended attributes.

APP_CONTENTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKER_HOME="${{PAXINI_WORKER_HOME:-$HOME/Library/Application Support/PaxiniGrip}}"
LOG_DIR="$WORKER_HOME/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/launcher.log"

DEFAULT_REPO_DIR="{default_repo_dir}"
DEFAULT_PYTHON="{py_hint}"

resolve_python() {{
  if [[ -n "${{PAXINI_PYTHON:-}}" && -x "${{PAXINI_PYTHON}}" ]]; then
    echo "${{PAXINI_PYTHON}}"
    return 0
  fi
  if [[ -x "$APP_CONTENTS_DIR/Resources/venv/bin/python" ]]; then
    echo "$APP_CONTENTS_DIR/Resources/venv/bin/python"
    return 0
  fi
  if [[ -x "$WORKER_HOME/venv/bin/python" ]]; then
    echo "$WORKER_HOME/venv/bin/python"
    return 0
  fi
  if [[ -n "$DEFAULT_PYTHON" && -x "$DEFAULT_PYTHON" ]]; then
    echo "$DEFAULT_PYTHON"
    return 0
  fi
  if [[ -x "$DEFAULT_REPO_DIR/.venv/bin/python" ]]; then
    echo "$DEFAULT_REPO_DIR/.venv/bin/python"
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi
  return 1
}}

PYTHON_BIN="$(resolve_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[Paxini Grip] ERROR: Python runtime not found. Ask an administrator to run install_worker_macos.sh." | tee -a "$LOG_FILE" >&2
  exit 2
fi

export PATH="$(dirname "$PYTHON_BIN"):$PATH"
if [[ -d "$DEFAULT_REPO_DIR/paxini_grip" ]]; then
  export PYTHONPATH="$DEFAULT_REPO_DIR:${{PYTHONPATH:-}}"
fi

FALLBACK_MODEL="$DEFAULT_REPO_DIR/models/paper_bag_tacnet.npz"
if [[ -f "$APP_CONTENTS_DIR/Resources/models/paper_bag_tacnet.npz" ]]; then
  FALLBACK_MODEL="$APP_CONTENTS_DIR/Resources/models/paper_bag_tacnet.npz"
fi

MODE="launch"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    -psn_*)
      # Ignore macOS LaunchServices process serial number argument on Finder/Dock launch.
      ;;
    --dry-run|--self-test)
      MODE="status"
      EXTRA_ARGS+=(--dry-run --no-sync)
      ;;
    --status)
      MODE="status"
      EXTRA_ARGS+=(--no-sync)
      ;;
    --rollback)
      MODE="rollback"
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting Paxini Grip ($MODE) via $PYTHON_BIN" >> "$LOG_FILE"
if [[ "$MODE" == "launch" ]]; then
  # Everyday double-click: `paxini-grip worker` runs the worker_lifecycle startup check
  # (environment, model integrity/rollback, update check, glove discovery) and then opens
  # the hands-free Rerun Worker Mode directly. Output goes to the log (no terminal needed).
  exec "$PYTHON_BIN" -m paxini_grip.cli worker \\
    --worker-home "$WORKER_HOME" \\
    --fallback-model "$FALLBACK_MODEL" \\
    ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}} >> "$LOG_FILE" 2>&1
fi
exec "$PYTHON_BIN" -m paxini_grip.worker_lifecycle "$MODE" \\
  --worker-home "$WORKER_HOME" \\
  --fallback-model "$FALLBACK_MODEL" \\
  ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
"""


def build_macos_app_bundle(
    *,
    out_dir: Path,
    repo_root: Path = REPO_ROOT,
    python_path: Optional[Path] = None,
    version: Optional[str] = None,
    bundle_model: bool = True,
    check_signing: bool = True,
) -> Dict[str, Any]:
    """Build a reproducible `Paxini Grip.app` macOS application bundle."""
    app_version = version or _read_app_version()
    git_sha = _git_head_sha(repo_root)

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    app_bundle = out_root / f"{APP_NAME}.app"
    if app_bundle.exists():
        shutil.rmtree(app_bundle)

    contents_dir = app_bundle / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    # 1. Info.plist
    info_plist: Dict[str, Any] = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP_NAME,
        "CFBundleExecutable": EXECUTABLE_NAME,
        "CFBundleIconFile": ICON_BASENAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": app_version,
        "CFBundleVersion": f"{app_version}+{git_sha}",
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": (
            "Optional bread scanning during guided factory collection shifts."
        ),
    }
    plist_path = contents_dir / "Info.plist"
    with plist_path.open("wb") as fh:
        plistlib.dump(info_plist, fh, fmt=plistlib.FMT_XML, sort_keys=True)

    # 2. Generated app icon
    icon_paths = generate_app_icon(resources_dir)

    # 3. Optional offline baseline model copy inside Resources/models/
    bundled_model_rel: Optional[str] = None
    src_model = repo_root / "models" / "paper_bag_tacnet.npz"
    if bundle_model and src_model.exists():
        res_models = resources_dir / "models"
        res_models.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_model, res_models / src_model.name)
        src_meta = repo_root / "models" / "paper_bag_tacnet_meta.json"
        if src_meta.exists():
            shutil.copy2(src_meta, res_models / src_meta.name)
        bundled_model_rel = f"Contents/Resources/models/{src_model.name}"

    # 3b. Worker quick-start sheets (EN/ZH/BM + Bahasa Indonesia), shipped offline with the app
    quick_start_files = bundle_quick_start_sheets(resources_dir, repo_root)

    # 4. Executable launcher script (0o755)
    # Preserve venv symlink paths (abspath, NOT resolve) so Python locates pyvenv.cfg.
    launcher_path = macos_dir / EXECUTABLE_NAME
    launcher_src = _render_launcher_script(
        default_repo_dir=repo_root.resolve(),
        default_python=Path(os.path.abspath(python_path)) if python_path else None,
    )
    launcher_path.write_text(launcher_src, encoding="utf-8")
    launcher_path.chmod(
        stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR
        | stat.S_IRGRP | stat.S_IXGRP
        | stat.S_IROTH | stat.S_IXOTH
    )

    # 5. Signing identity check (never bypasses Gatekeeper or quarantine)
    identities = detect_developer_id_identities() if check_signing else []
    signing_status = "developer_id_available" if identities else "unsigned_interim_local"
    commands = signing_and_notarization_commands(
        app_bundle,
        identity=identities[0] if identities else "Developer ID Application: YOUR ORG NAME (TEAMID)",
    )

    # 6. Version manifest
    manifest = {
        "schema": "paxini_macos_app_manifest_v1",
        "app_name": APP_NAME,
        "bundle_identifier": BUNDLE_ID,
        "app_version": app_version,
        "git_sha": git_sha,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "signing_status": signing_status,
        "developer_id_identities_found": identities,
        "bundled_model": bundled_model_rel,
        "quick_start": quick_start_files,
        "icons": icon_paths,
        "signing_commands": commands,
    }
    manifest_path = resources_dir / "version_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "app_bundle": str(app_bundle),
        "info_plist": str(plist_path),
        "launcher": str(launcher_path),
        "manifest": str(manifest_path),
        "icons": icon_paths,
        "signing_status": signing_status,
        "developer_id_identities": identities,
        "signing_commands": commands,
        "quick_start": quick_start_files,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory where `Paxini Grip.app` will be created (default: dist/).",
    )
    ap.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter path embedded as default runtime fallback.",
    )
    ap.add_argument("--version", default=None, help="Override CFBundleShortVersionString.")
    ap.add_argument("--no-bundle-model", action="store_true", help="Do not copy baseline .npz model into app Resources.")
    ap.add_argument("--no-sign-check", action="store_true", help="Skip macOS Keychain Developer ID lookup.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    res = build_macos_app_bundle(
        out_dir=args.out,
        repo_root=REPO_ROOT,
        python_path=args.python,
        version=args.version,
        bundle_model=not args.no_bundle_model,
        check_signing=not args.no_sign_check,
    )
    print(f"Built macOS bundle: {res['app_bundle']}")
    print(f"  Info.plist : {res['info_plist']}")
    print(f"  Launcher   : {res['launcher']}")
    print(f"  Manifest   : {res['manifest']}")
    print(f"  Signing    : {res['signing_status']}")
    if res["signing_status"] != "developer_id_available":
        print("\nNo Apple Developer ID Application certificate found on this machine.")
        print("Built clean interim local launcher (Gatekeeper/quarantine untouched).")
        print("When a Developer ID certificate is available, sign & notarize with:")
        for step, cmd in res["signing_commands"].items():
            print(f"  [{step}] {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
