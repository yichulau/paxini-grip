#!/usr/bin/env bash
# Build the genuinely self-contained macOS arm64 `Paxini Grip.app` + versioned UDZO `.dmg`.
#
#   bash packaging/macos/build_standalone_dmg.sh [--out DIR] [--quick-start-dir DIR] \
#        [--quick-start-pdf PDF] [--quick-start-html HTML] \
#        [--quick-start-id-pdf PDF] [--quick-start-id-html HTML]
#
# Result: <out>/Paxini-Grip-<ver>-<sha7>-macos-arm64-standalone.dmg containing
#   Paxini Grip.app            (bundled relocatable CPython 3.12 + all deps, non-editable,
#                               pilot_config.env, pilot_config.id-ID.env, quick_start sheets)
#   Applications -> /Applications   (drag-and-drop install)
#   Extras/Uninstall Paxini Grip.command,
#   Extras/Paxini-Grip-Worker-Quick-Start.{pdf,html},
#   Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.{pdf,html}
#
# Inputs (env):
#   PBS_PYTHON_DIR  python-build-standalone CPython 3.12 aarch64-apple-darwin install dir
#                   ("install_only" layout: bin/ lib/ include/ share/). If unset, the local
#                   ~/.local/share/.../cpython-3.12*-macos-aarch64-none is used, else the
#                   release tarball at PBS_URL is downloaded (free, public GitHub release).
#   PBS_URL         override download URL for the install_only tarball.
#
# The paxini-grip wheel is built from `git archive HEAD` (exactly the committed source),
# never from the working tree and never `pip install -e`.
# Security: never strips quarantine attributes or touches Gatekeeper. Without an Apple
# Developer ID the app is ad-hoc signed only; see sign_and_notarize_macos.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="$REPO_ROOT/dist/macos-standalone"
QS_DIR=""
QS_PDF=""
QS_HTML=""
QS_ID_PDF=""
QS_ID_HTML=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --quick-start-dir) QS_DIR="$2"; shift 2 ;;
    --quick-start-pdf) QS_PDF="$2"; shift 2 ;;
    --quick-start-html) QS_HTML="$2"; shift 2 ;;
    --quick-start-id-pdf) QS_ID_PDF="$2"; shift 2 ;;
    --quick-start-id-html) QS_ID_HTML="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
if [[ -n "$QS_DIR" ]]; then
  [[ -z "$QS_PDF" && -f "$QS_DIR/Paxini-Grip-Worker-Quick-Start.pdf" ]] && QS_PDF="$QS_DIR/Paxini-Grip-Worker-Quick-Start.pdf"
  [[ -z "$QS_HTML" && -f "$QS_DIR/Paxini-Grip-Worker-Quick-Start.html" ]] && QS_HTML="$QS_DIR/Paxini-Grip-Worker-Quick-Start.html"
  [[ -z "$QS_ID_PDF" && -f "$QS_DIR/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf" ]] && QS_ID_PDF="$QS_DIR/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
  [[ -z "$QS_ID_HTML" && -f "$QS_DIR/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html" ]] && QS_ID_HTML="$QS_DIR/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
fi

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || { echo "Build on Apple Silicon macOS." >&2; exit 1; }

APP_NAME="Paxini Grip"
BUNDLE_ID="com.paxini.grip.worker"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
SHA7="$(git -C "$REPO_ROOT" rev-parse --short=7 HEAD)"
BUILD_NUMBER="$(git -C "$REPO_ROOT" rev-list --count HEAD)"
VERSION="$(sed -nE 's/^version = "([^"]+)"/\1/p' "$REPO_ROOT/pyproject.toml" | head -1)"
DMG_NAME="Paxini-Grip-${VERSION}-${SHA7}-macos-arm64-standalone.dmg"
BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
EXPECTED_MODEL_PREFIX="618add74"

WORK="$OUT_DIR/work"
APP="$WORK/stage/$APP_NAME.app"
CONTENTS="$APP/Contents"
RES="$CONTENTS/Resources"
RT="$RES/runtime"
PY="$RT/bin/python3.12"

log() { printf '\n==> %s\n' "$*"; }

rm -rf "$WORK"
mkdir -p "$WORK/src" "$WORK/wheels" "$WORK/stage" "$OUT_DIR"

# ---------------------------------------------------------------------------
log "1/9 Locate python-build-standalone CPython 3.12 aarch64-apple-darwin"
PBS="${PBS_PYTHON_DIR:-}"
if [[ -z "$PBS" ]]; then
  PBS="$(ls -d "$HOME"/.local/share/*/python/cpython-3.12.*-macos-aarch64-none 2>/dev/null | sort -V | tail -1 || true)"
fi
if [[ -z "$PBS" || ! -x "$PBS/bin/python3.12" ]]; then
  if [[ -z "${PBS_URL:-}" ]]; then
    echo "ERROR: no local standalone CPython found. Set PBS_PYTHON_DIR, or PBS_URL to a" >&2
    echo "  cpython-3.12.*-aarch64-apple-darwin-install_only*.tar.gz asset from" >&2
    echo "  https://github.com/astral-sh/python-build-standalone/releases" >&2
    exit 1
  fi
  echo "Downloading $PBS_URL"
  mkdir -p "$WORK/pbs" && curl -fL --retry 3 -o "$WORK/pbs/pbs.tgz" "$PBS_URL"
  tar -xzf "$WORK/pbs/pbs.tgz" -C "$WORK/pbs"
  PBS="$WORK/pbs/python"
fi
echo "runtime source: $PBS"
"$PBS/bin/python3.12" -c 'import sys,sysconfig; assert sys.version_info[:2]==(3,12); assert sysconfig.get_platform().endswith("arm64"), sysconfig.get_platform()'
# Must be relocatable: link only against macOS system libraries.
if otool -L "$PBS/bin/python3.12" | tail -n +2 | grep -vE '^\s*/(System/Library|usr/lib)/' ; then
  echo "ERROR: runtime links non-system libraries (not relocatable)" >&2; exit 1
fi

# ---------------------------------------------------------------------------
log "2/9 Assemble .app skeleton + copy runtime"
mkdir -p "$CONTENTS/MacOS" "$RES/launcher" "$RES/models" "$RES/quick_start"
# -R with -P keeps the runtime's internal relative symlinks (python3 -> python3.12).
cp -RP "$PBS" "$RT"
# Our private copy is no longer managed by uv/the source installer (PEP 668 marker).
rm -f "$RT/lib/python3.12/EXTERNALLY-MANAGED"
# Never ship a foreign site-packages: start from the pristine stdlib.
find "$RT/lib/python3.12/site-packages" -mindepth 1 -maxdepth 1 ! -name README.txt -exec rm -rf {} +
"$PY" -I -m ensurepip --default-pip >/dev/null

# ---------------------------------------------------------------------------
log "3/9 Build paxini-grip wheel from git archive HEAD ($SHA7)"
git -C "$REPO_ROOT" archive --format=tar HEAD | tar -x -C "$WORK/src"
"$PY" -I -m pip wheel --no-deps --no-cache-dir --disable-pip-version-check -w "$WORK/wheels" "$WORK/src" >"$WORK/wheel.log" 2>&1 \
  || { cat "$WORK/wheel.log"; exit 1; }
WHEEL="$(ls "$WORK"/wheels/paxini_grip-*.whl)"
WHEEL_SHA="$(shasum -a 256 "$WHEEL" | awk '{print $1}')"
echo "wheel: $(basename "$WHEEL") sha256=$WHEEL_SHA"

# ---------------------------------------------------------------------------
log "4/9 Install wheel + runtime deps (binary wheels only, CPU-only, no cache)"
"$PY" -I -m pip install --no-cache-dir --disable-pip-version-check --no-compile --only-binary=:all: \
  "${WHEEL}[game,factory]" scipy requests >"$WORK/install.log" 2>&1 || { cat "$WORK/install.log"; exit 1; }
"$PY" -I -m pip check
"$PY" -I -m pip list --format=freeze >"$WORK/freeze.txt"
cat "$WORK/freeze.txt"
# Build tooling is not needed at runtime.
"$PY" -I -m pip uninstall -y -q pip setuptools wheel >/dev/null 2>&1 || true
rm -rf "$RT"/lib/python3.12/site-packages/{pip,setuptools,wheel,pkg_resources,_distutils_hack}* "$RT"/lib/python3.12/site-packages/distutils-precedence.pth

# ---------------------------------------------------------------------------
log "5/9 Slim the runtime"
SP="$RT/lib/python3.12/site-packages"
STD="$RT/lib/python3.12"
rm -rf "$RT/include" "$RT/share" "$STD"/config-3.12-darwin "$STD"/{test,idlelib,tkinter,turtledemo,ensurepip,lib2to3,pydoc_data} \
       "$STD"/turtle.py "$STD"/lib-dynload/_tkinter*.so "$RT"/lib/{tcl,tk,itcl,thread,Tix}* "$RT"/lib/libtcl* "$RT"/lib/libtk* \
       "$RT"/lib/pkgconfig "$RT/BUILD" 2>/dev/null || true
rm -f "$RT"/bin/{2to3,2to3-3.12,idle3,idle3.12,pydoc3,pydoc3.12,python3-config,python3.12-config,pip,pip3,pip3.12}
# Embedding-only shared libpython (python3.12 is statically linked; nothing loads it).
# uv also rewrote its install name to the host path, so it must not ship.
rm -f "$RT/lib/libpython3.12.dylib" "$RT/lib/libpython3.12.tbd.in"
# uv patched build-time sysconfig with the host install prefix; restore the neutral
# python-build-standalone prefix (/install) so no host path ships.
for f in "$STD"/_sysconfigdata_*.py "$STD"/_sysconfig_vars_*.json; do
  [[ -f "$f" ]] && LC_ALL=C sed -i '' -e "s#${PBS}#/install#g" "$f"
done
# Test suites inside third-party packages (never imported at runtime).
find "$SP" -type d \( -name tests -o -name testing_tests \) -prune -exec rm -rf {} +
find "$RT" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$RT" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
find "$SP" -name 'direct_url.json' -delete
rm -rf "$STD"/unittest/test 2>/dev/null || true
# pyarrow (pulled in by rerun-sdk): keep the core + compute/parquet/dataset used by Rerun;
# drop C++ headers/Cython sources, Flight RPC, cloud filesystems (S3/GCS/Azure; pyarrow.fs
# guards these imports) and the C++ test module.
PA="$SP/pyarrow"
if [[ -d "$PA" ]]; then
  rm -rf "$PA/include" "$PA/src" "$PA"/*.pyx "$PA"/*.pxd "$PA"/includes "$PA"/lib*.h \
         "$PA"/_flight.*.so "$PA"/libarrow_flight.*.dylib "$PA"/libarrow_python_flight*.dylib "$PA"/flight.py \
         "$PA"/_s3fs.*.so "$PA"/libarrow_s3.*.dylib "$PA"/_gcsfs.*.so "$PA"/libarrow_gcs.*.dylib \
         "$PA"/_azurefs.*.so "$PA"/libarrow_azure.*.dylib "$PA"/_pyarrow_cpp_tests.*.so
  # Wheels cannot carry symlinks, so versioned dylib aliases ship as 3 identical copies.
  for base in libarrow_python libarrow_python_parquet_encryption; do
    real="$PA/$base.2700.0.0.dylib"
    if [[ -f "$real" ]]; then
      for alias in "$PA/$base.2700.dylib" "$PA/$base.dylib"; do
        if [[ -f "$alias" ]] && cmp -s "$real" "$alias"; then ln -sf "$(basename "$real")" "$alias"; fi
      done
    fi
  done
fi
# Type stubs / Cython sources are never needed at runtime.
find "$SP" -type f \( -name '*.pyi' -o -name '*.pyx' -o -name '*.pxd' -o -name '*.pxi' \) -delete

# ---------------------------------------------------------------------------
log "6/9 Rewrite console-script shebangs to bundle-relative resolution"
# (cd + pwd -P instead of realpath(1), which macOS 12 lacks.)
TRAMP=$'#!/bin/sh\n\'\'\'exec\' "$(cd -- "$(dirname -- "$0")" && pwd -P)/python3.12" -I "$0" "$@"\n\' \'\'\''
for f in "$RT"/bin/*; do
  [[ -L "$f" || ! -f "$f" ]] && continue
  if head -c 2 "$f" | grep -q '#!'; then
    first="$(head -1 "$f")"
    second="$(sed -n 2p "$f")"
    if [[ "$first" == "#!/bin/sh" && "$second" == "'''exec'"* ]]; then
      body="$(tail -n +4 "$f")"
    else
      body="$(tail -n +2 "$f")"
    fi
    printf '%s\n%s\n' "$TRAMP" "$body" >"$f.tmp" && mv "$f.tmp" "$f" && chmod 755 "$f"
  fi
done

# ---------------------------------------------------------------------------
log "7/9 Launcher, model, pilot config, quick-start sheets, icon, Info.plist, BUILD_INFO.json"
clang -O2 -arch arm64 -mmacosx-version-min=12.0 -Wall -Werror \
  -o "$CONTENTS/MacOS/PaxiniGrip" "$SCRIPT_DIR/launcher/PaxiniGrip.c"
strip -x "$CONTENTS/MacOS/PaxiniGrip"
cp "$SCRIPT_DIR/launcher/paxini_app_launcher.py" "$RES/launcher/"
cp "$SCRIPT_DIR/pilot_config.env" "$SCRIPT_DIR/pilot_config.id-ID.env" "$RES/"
cp "$WORK/src/models/paper_bag_tacnet.npz" "$WORK/src/models/paper_bag_tacnet_meta.json" "$RES/models/"
cp "$WORK/src/LICENSE" "$RES/LICENSE.txt"

# Fallback to committed Indonesian quick-start sheets when not overridden by render_quick_start.sh.
if [[ -z "$QS_ID_PDF" && -f "$WORK/src/docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf" ]]; then
  QS_ID_PDF="$WORK/src/docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
fi
if [[ -z "$QS_ID_HTML" && -f "$WORK/src/docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html" ]]; then
  QS_ID_HTML="$WORK/src/docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
fi
if [[ -n "$QS_PDF" && -f "$QS_PDF" ]]; then
  cp "$QS_PDF" "$RES/quick_start/Paxini-Grip-Worker-Quick-Start.pdf"
fi
if [[ -n "$QS_HTML" && -f "$QS_HTML" ]]; then
  cp "$QS_HTML" "$RES/quick_start/Paxini-Grip-Worker-Quick-Start.html"
fi
if [[ -n "$QS_ID_PDF" && -f "$QS_ID_PDF" ]]; then
  cp "$QS_ID_PDF" "$RES/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
else
  echo "ERROR: missing Bahasa Indonesia quick-start PDF (Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf)" >&2; exit 1
fi
if [[ -n "$QS_ID_HTML" && -f "$QS_ID_HTML" ]]; then
  cp "$QS_ID_HTML" "$RES/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
else
  echo "ERROR: missing Bahasa Indonesia quick-start HTML (Paxini-Grip-Panduan-Cepat-Pekerja-ID.html)" >&2; exit 1
fi
MODEL_SHA="$(shasum -a 256 "$RES/models/paper_bag_tacnet.npz" | awk '{print $1}')"
[[ "$MODEL_SHA" == "$EXPECTED_MODEL_PREFIX"* ]] || { echo "ERROR: bundled model SHA $MODEL_SHA != $EXPECTED_MODEL_PREFIX*" >&2; exit 1; }
echo "bundled model sha256=$MODEL_SHA"

# Icon generated by the repo's existing builder (Pillow is now in the bundled runtime).
"$PY" -I -c "
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('b', '$WORK/src/scripts/build_macos_worker_app.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
r = m.generate_app_icon(Path('$WORK/icon'))
assert r['icns'], 'iconutil failed'
print(r['icns'])
"
cp "$WORK/icon/PaxiniGrip.icns" "$RES/PaxiniGrip.icns"

PY_VERSION="$("$PY" -I -c 'import platform;print(platform.python_version())')"
PBS_TAG="$(cat "$PBS/BUILD" 2>/dev/null || echo unknown)"
"$PY" -I - "$CONTENTS" <<PYEOF
import json, plistlib, sys
from importlib import metadata
from pathlib import Path
contents = Path(sys.argv[1])
plist = {
    "CFBundleDevelopmentRegion": "en",
    "CFBundleDisplayName": "$APP_NAME",
    "CFBundleName": "$APP_NAME",
    "CFBundleExecutable": "PaxiniGrip",
    "CFBundleIconFile": "PaxiniGrip",
    "CFBundleIdentifier": "$BUNDLE_ID",
    "CFBundleInfoDictionaryVersion": "6.0",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": "$VERSION",
    "CFBundleVersion": "$BUILD_NUMBER",
    "PXGitCommit": "$GIT_SHA",
    "LSMinimumSystemVersion": "12.0",
    "LSArchitecturePriority": ["arm64"],
    "LSRequiresNativeExecution": True,
    "LSApplicationCategoryType": "public.app-category.utilities",
    "NSHighResolutionCapable": True,
    "NSHumanReadableCopyright": "MIT License. Paxini Grip collection-first pilot build.",
}
with (contents / "Info.plist").open("wb") as fh:
    plistlib.dump(plist, fh, sort_keys=True)
pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
info = {
    "schema": "paxini_app_build_info_v1",
    "app_name": "$APP_NAME",
    "bundle_identifier": "$BUNDLE_ID",
    "app_version": "$VERSION",
    "bundle_version": "$BUILD_NUMBER",
    "git_commit": "$GIT_SHA",
    "git_commit_short": "$SHA7",
    "source": "git archive $SHA7 (non-editable wheel install)",
    "paxini_grip_wheel_sha256": "$WHEEL_SHA",
    "build_utc": "$BUILD_UTC",
    "python_version": "$PY_VERSION",
    "python_runtime": "python-build-standalone $PBS_TAG aarch64-apple-darwin",
    "architecture": "arm64",
    "min_macos": "12.0",
    "bundled_model": "Contents/Resources/models/paper_bag_tacnet.npz",
    "bundled_model_generation": "Gen-3",
    "bundled_model_sha256": "$MODEL_SHA",
    "pilot_collection_only": True,
    "pilot_config_templates": [
        "Contents/Resources/pilot_config.env",
        "Contents/Resources/pilot_config.id-ID.env",
    ],
    "quick_start_sheets": sorted(
        f"Contents/Resources/quick_start/{p.name}"
        for p in (contents / "Resources" / "quick_start").iterdir()
        if p.is_file()
    ),
    "worker_data_dir": "~/Library/Application Support/PaxiniGrip",
    "signing": "ad-hoc (no Developer ID); see sign_and_notarize_macos.sh",
    "packages": pkgs,
}
(contents / "Resources" / "BUILD_INFO.json").write_text(json.dumps(info, indent=2) + "\n")
PYEOF
find "$RT" -type d -name __pycache__ -prune -exec rm -rf {} +

# Upstream wheels carry dead absolute LC_RPATHs from their CI build hosts
# (/opt/homebrew/Cellar/gcc@13, /Users/runner/..., micromamba). They can never resolve
# on a worker Mac and are a dylib-planting vector, so delete them, then re-seal the
# modified binary with an ad-hoc signature (arm64 requires a valid signature).
log "7b/9 Remove dead absolute LC_RPATHs from bundled Mach-O files"
scrubbed=0
while IFS= read -r -d '' f; do
  file -b "$f" | grep -q 'Mach-O' || continue
  changed=0
  while IFS= read -r rp; do
    [[ -z "$rp" ]] && continue
    install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null && changed=1
  done < <(otool -l "$f" | awk '/cmd LC_RPATH/{getline; getline; print $2}' | grep -E '^/' || true)
  if [[ $changed -eq 1 ]]; then codesign --force --sign - "$f" >/dev/null 2>&1; scrubbed=$((scrubbed+1)); fi
done < <(find "$RT" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0)
echo "rpath-scrubbed binaries: $scrubbed"

# ---------------------------------------------------------------------------
log "8/9 Leak audit (no host paths in shebangs / .pth / direct_url.json / launchers)"
LEAK_RE='/Users/|/\.t3/worktrees|/opt/homebrew|/usr/local/Cellar|conda|pyenv|exchange-backend-tools'
fail=0
while IFS= read -r -d '' f; do
  if LC_ALL=C grep -IEq "$LEAK_RE" "$f"; then echo "LEAK: $f"; LC_ALL=C grep -IEn "$LEAK_RE" "$f" | head -3; fail=1; fi
done < <(find "$RT/bin" "$CONTENTS/MacOS" "$RES/launcher" -type f -print0; find "$RT" \( -name '*.pth' -o -name 'direct_url.json' -o -name 'INSTALLER' -o -name '*.cfg' \) -type f -print0)
# Text-file sweep across the whole bundle (excludes compiled binaries).
HOST_RE="${HOME}/|/\.t3/worktrees|exchange-backend-tools|${REPO_ROOT}"
if LC_ALL=C grep -rIlE "$HOST_RE" "$APP" ; then echo "LEAK in text files above"; fail=1; fi
# Mach-O load commands / rpaths must not reference the build host.
while IFS= read -r -d '' f; do
  if file -b "$f" | grep -q 'Mach-O'; then
    # No host path anywhere in load commands, and no absolute rpath/dylib outside the OS.
    if otool -l "$f" 2>/dev/null | grep -E '^\s+(name|path) ' | awk '{print $2}' \
         | grep -E '^/' | grep -vE '^/(System/Library|usr/lib|DLC)/' | grep -q .; then
      echo "LEAK (Mach-O load cmd): $f"; otool -l "$f" | grep -E '^\s+(name|path) /' | grep -vE ' /(System/Library|usr/lib)/'; fail=1
    fi
  fi
done < <(find "$APP" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0)
[[ $fail -eq 0 ]] || { echo "ERROR: leak audit failed" >&2; exit 1; }
echo "leak audit: clean"

# Ad-hoc signature only (local integrity seal). Not a Gatekeeper bypass; distribution
# signing with Developer ID is done by sign_and_notarize_macos.sh.
codesign --force --sign - "$CONTENTS/MacOS/PaxiniGrip"
codesign --force --sign - "$APP"
codesign --verify --strict --verbose=1 "$APP"

# ---------------------------------------------------------------------------
log "9/9 Create compressed UDZO DMG"
DMG_STAGE="$WORK/dmg"
mkdir -p "$DMG_STAGE/Extras"
mv "$APP" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"
cp "$SCRIPT_DIR/Uninstall Paxini Grip.command" "$DMG_STAGE/Extras/"
chmod 755 "$DMG_STAGE/Extras/Uninstall Paxini Grip.command"
if [[ -n "$QS_PDF" && -f "$QS_PDF" ]]; then cp "$QS_PDF" "$DMG_STAGE/Extras/Paxini-Grip-Worker-Quick-Start.pdf"; fi
if [[ -n "$QS_HTML" && -f "$QS_HTML" ]]; then cp "$QS_HTML" "$DMG_STAGE/Extras/Paxini-Grip-Worker-Quick-Start.html"; fi
cp "$QS_ID_PDF" "$DMG_STAGE/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
cp "$QS_ID_HTML" "$DMG_STAGE/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
cat >"$DMG_STAGE/Extras/README.txt" <<TXT
Paxini Grip $VERSION ($SHA7) - macOS Apple Silicon, standalone
Install : drag "Paxini Grip.app" onto the Applications folder.
Upgrade : drag the newer app onto Applications and choose Replace.
          Recordings stay in ~/Library/Application Support/PaxiniGrip.
Sheets  : print Extras/Paxini-Grip-Worker-Quick-Start.pdf (EN/中文/BM) or
          Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf (Bahasa Indonesia).
Remove  : double-click "Uninstall Paxini Grip.command" (keeps recordings unless you type DELETE).
Pilot   : Collection-Only Pilot mode is enforced; model predictions are experimental
          feedback only - do not use them for autonomous production quality decisions.
TXT
du -sh "$DMG_STAGE/$APP_NAME.app"
rm -f "$OUT_DIR/$DMG_NAME"
hdiutil create -quiet -volname "$APP_NAME $VERSION" -srcfolder "$DMG_STAGE" -fs HFS+ \
  -format UDZO -imagekey zlib-level=9 -ov "$OUT_DIR/$DMG_NAME"
hdiutil verify -quiet "$OUT_DIR/$DMG_NAME"
ls -l "$OUT_DIR/$DMG_NAME"
shasum -a 256 "$OUT_DIR/$DMG_NAME"
echo "DMG=$OUT_DIR/$DMG_NAME"
