#!/usr/bin/env bash
# Sign, notarise and staple the Paxini Grip standalone macOS release - the Apple way.
#
#   APPLE_SIGNING_IDENTITY="Developer ID Application: Your Org (TEAMID)" \
#   APPLE_NOTARY_PROFILE="paxini-notary" \
#   bash sign_and_notarize_macos.sh Paxini-Grip-0.1.0-<sha7>-macos-arm64-standalone.dmg [--out DIR]
#
#   bash sign_and_notarize_macos.sh <dmg|app> --check       # preflight only, no identity needed
#   bash sign_and_notarize_macos.sh <dmg|app> --adhoc-test  # rehearse the full bottom-up signing
#        with the ad-hoc identity "-" + hardened runtime (no timestamp, no notarisation). Output is
#        NOT distributable; it proves the bundle still runs under the hardened runtime.
#
# Required environment
#   APPLE_SIGNING_IDENTITY  Full name (or SHA-1) of a "Developer ID Application" identity in the
#                           login keychain (see: security find-identity -v -p codesigning).
#   APPLE_NOTARY_PROFILE    notarytool keychain profile, created once with:
#                             xcrun notarytool store-credentials paxini-notary \
#                               --apple-id <apple-id> --team-id <TEAMID> --password <app-specific-pw>
#                           (credentials stay in the keychain; never pass secrets on the CLI here).
# Optional
#   ENTITLEMENTS            default: entitlements.plist next to this script.
#   SKIP_NOTARIZE=1         sign only (e.g. offline test of the signing step).
#
# Pipeline (bottom-up, every nested Mach-O first):
#   1. unpack the unsigned .dmg into a staging folder (layout preserved)
#   2. codesign every Mach-O (.so/.dylib/executables) in Contents/Resources/runtime, deepest first
#   3. codesign nested bundles (rerun_cli/Rerun.app), then Contents/MacOS/PaxiniGrip, then the .app
#      (all with --force --options runtime --timestamp; entitlements on the interpreter + app)
#   4. codesign the Extras/*.command helper, rebuild UDZO .dmg, codesign the .dmg
#   5. xcrun notarytool submit --wait  ->  xcrun stapler staple  ->  spctl --assess
#
# Security: this script NEVER removes quarantine attributes (xattr -d), never runs
# `spctl --master-disable`, and never weakens Gatekeeper. Users get the stapled ticket.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENTITLEMENTS="${ENTITLEMENTS:-$SCRIPT_DIR/entitlements.plist}"
APP_NAME="Paxini Grip.app"
INPUT=""
OUT_DIR=""
CHECK_ONLY=0
ADHOC_TEST=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    --adhoc-test) ADHOC_TEST=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) INPUT="$1"; shift ;;
  esac
done
[[ -n "$INPUT" && -e "$INPUT" ]] || { echo "usage: $0 <unsigned.dmg|Paxini Grip.app> [--out DIR] [--check]" >&2; exit 2; }
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
OUT_DIR="${OUT_DIR:-$(dirname "$INPUT")/signed}"

log() { printf '\n==> %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

for tool in codesign hdiutil ditto xcrun spctl plutil security file; do
  command -v "$tool" >/dev/null || die "missing tool: $tool"
done
plutil -lint "$ENTITLEMENTS" >/dev/null || die "invalid entitlements: $ENTITLEMENTS"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/paxini-sign.XXXXXX")"
MNT=""
cleanup() { [[ -n "$MNT" ]] && hdiutil detach -quiet "$MNT" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

# ---------------------------------------------------------------------------
log "Stage input"
STAGE="$WORK/stage"
mkdir -p "$STAGE"
if [[ "$INPUT" == *.dmg ]]; then
  MNT="$WORK/mnt"; mkdir -p "$MNT"
  hdiutil attach -quiet -nobrowse -readonly -noautoopen -mountpoint "$MNT" "$INPUT"
  ditto "$MNT" "$STAGE"
  hdiutil detach -quiet "$MNT"; MNT=""
  VOLNAME="$(basename "$INPUT" .dmg)"
  DMG_NAME="$(basename "$INPUT")"
elif [[ -d "$INPUT" && "$INPUT" == *.app ]]; then
  ditto "$INPUT" "$STAGE/$APP_NAME"
  ln -s /Applications "$STAGE/Applications"
  VOLNAME="Paxini Grip"
  DMG_NAME="Paxini-Grip-signed.dmg"
else
  die "input must be a .dmg or a .app"
fi
APP="$STAGE/$APP_NAME"
[[ -x "$APP/Contents/MacOS/PaxiniGrip" ]] || die "not a Paxini Grip standalone bundle: $APP"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"
VOLNAME="Paxini Grip $VERSION"

# Collect Mach-O files, deepest path first (bottom-up). Nested bundle main executables are
# signed via their bundle in step 3.
MACHO_LIST="$WORK/macho.txt"
: >"$MACHO_LIST"
while IFS= read -r -d '' f; do
  if file -b "$f" | grep -q 'Mach-O'; then
    printf '%s\t%s\n' "$(awk -F/ '{print NF}' <<<"$f")" "$f" >>"$MACHO_LIST"
  fi
done < <(find "$APP/Contents/Resources" -type f -print0)
sort -t$'\t' -k1,1nr "$MACHO_LIST" | cut -f2- >"$MACHO_LIST.sorted"
NESTED_BUNDLES=()
while IFS= read -r -d '' b; do NESTED_BUNDLES+=("$b"); done < <(find "$APP/Contents/Resources" -type d -name '*.app' -print0)
echo "Mach-O files to sign: $(wc -l <"$MACHO_LIST.sorted" | tr -d ' ')"
echo "Nested bundles      : ${#NESTED_BUNDLES[@]}"
for b in "${NESTED_BUNDLES[@]+"${NESTED_BUNDLES[@]}"}"; do echo "   ${b#"$STAGE/"}"; done

IDENTITIES="$(security find-identity -v -p codesigning || true)"
DEVID_COUNT="$(grep -c '"Developer ID Application:' <<<"$IDENTITIES" || true)"
echo "Developer ID Application identities in keychain: $DEVID_COUNT"

if [[ $CHECK_ONLY -eq 1 ]]; then
  echo "Entitlements: $ENTITLEMENTS (valid)"
  [[ $DEVID_COUNT -gt 0 ]] || echo "NOTE: no Developer ID Application certificate installed - signing will not run."
  [[ -n "${APPLE_SIGNING_IDENTITY:-}" ]] && echo "APPLE_SIGNING_IDENTITY is set" || echo "APPLE_SIGNING_IDENTITY: not set"
  [[ -n "${APPLE_NOTARY_PROFILE:-}" ]] && echo "APPLE_NOTARY_PROFILE is set" || echo "APPLE_NOTARY_PROFILE: not set"
  echo "Preflight finished (--check: nothing signed)."
  exit 0
fi

TS_FLAG=(--timestamp)
if [[ $ADHOC_TEST -eq 1 ]]; then
  APPLE_SIGNING_IDENTITY="-"; TS_FLAG=(--timestamp=none); SKIP_NOTARIZE=1
  OUT_DIR="$OUT_DIR-adhoc-test"
  # Ad-hoc signatures carry no Team ID, so hardened-runtime library validation would reject
  # every bundled .so. Rehearsal-only entitlements copy adds disable-library-validation;
  # the real Developer ID pass keeps the strict shipped entitlements (same Team ID everywhere).
  REHEARSAL_ENT="$WORK/entitlements-adhoc-rehearsal.plist"
  cp "$ENTITLEMENTS" "$REHEARSAL_ENT"
  plutil -insert 'com\.apple\.security\.cs\.disable-library-validation' -bool true "$REHEARSAL_ENT"
  ENTITLEMENTS="$REHEARSAL_ENT"
  echo "AD-HOC REHEARSAL: identity '-', hardened runtime, no timestamp, no notarisation"
else
  : "${APPLE_SIGNING_IDENTITY:?set APPLE_SIGNING_IDENTITY to your Developer ID Application identity}"
  grep -F "$APPLE_SIGNING_IDENTITY" <<<"$IDENTITIES" | grep -q 'Developer ID Application:' \
    || die "APPLE_SIGNING_IDENTITY is not a valid Developer ID Application identity in this keychain"
fi
if [[ "${SKIP_NOTARIZE:-0}" != "1" ]]; then
  : "${APPLE_NOTARY_PROFILE:?set APPLE_NOTARY_PROFILE (xcrun notarytool store-credentials ...)}"
  xcrun notarytool history --keychain-profile "$APPLE_NOTARY_PROFILE" >/dev/null \
    || die "notarytool keychain profile '$APPLE_NOTARY_PROFILE' is not usable"
fi

sign() { codesign --force --options runtime "${TS_FLAG[@]}" --sign "$APPLE_SIGNING_IDENTITY" "$@"; }

# ---------------------------------------------------------------------------
log "Sign nested Mach-O files (bottom-up)"
PYBIN="$APP/Contents/Resources/runtime/bin/python3.12"
n=0
while IFS= read -r f; do
  in_nested_main=0
  for b in "${NESTED_BUNDLES[@]+"${NESTED_BUNDLES[@]}"}"; do
    [[ "$f" == "$b/Contents/MacOS/"* ]] && in_nested_main=1
  done
  [[ $in_nested_main -eq 1 ]] && continue
  if [[ "$f" == "$PYBIN" ]]; then
    sign --entitlements "$ENTITLEMENTS" "$f"
  else
    sign "$f"
  fi
  n=$((n+1))
done <"$MACHO_LIST.sorted"
echo "signed $n Mach-O files"

log "Sign nested bundles"
for b in "${NESTED_BUNDLES[@]+"${NESTED_BUNDLES[@]}"}"; do sign "$b"; done

# Record the distribution signature in BUILD_INFO.json *before* the bundle seal is made.
"$PYBIN" -I -B - "$APP/Contents/Resources/BUILD_INFO.json" "$APPLE_SIGNING_IDENTITY" <<'PY'
import json, sys
p, ident = sys.argv[1], sys.argv[2]
d = json.load(open(p))
team = ident.rsplit("(", 1)[-1].rstrip(")") if "(" in ident else ""
d["signing"] = "ad-hoc hardened-runtime rehearsal (NOT distributable)" if ident == "-" else f"Developer ID Application (team {team}), hardened runtime, notarised + stapled DMG"
open(p, "w").write(json.dumps(d, indent=2) + "\n")
PY

log "Sign main executable and app bundle"
sign --entitlements "$ENTITLEMENTS" "$APP/Contents/MacOS/PaxiniGrip"
sign --entitlements "$ENTITLEMENTS" "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
codesign --display --entitlements - "$APP" >/dev/null

log "Sign Extras helpers"
while IFS= read -r -d '' c; do
  codesign --force "${TS_FLAG[@]}" --sign "$APPLE_SIGNING_IDENTITY" "$c"
done < <(find "$STAGE/Extras" -type f -name '*.command' -print0 2>/dev/null)

# ---------------------------------------------------------------------------
log "Rebuild and sign DMG"
mkdir -p "$OUT_DIR"
DMG="$OUT_DIR/$DMG_NAME"
rm -f "$DMG"
hdiutil create -quiet -volname "$VOLNAME" -srcfolder "$STAGE" -fs HFS+ -format UDZO \
  -imagekey zlib-level=9 -ov "$DMG"
codesign --force "${TS_FLAG[@]}" --sign "$APPLE_SIGNING_IDENTITY" "$DMG"
codesign --verify --strict --verbose=2 "$DMG"

if [[ "${SKIP_NOTARIZE:-0}" == "1" ]]; then
  [[ $ADHOC_TEST -eq 1 ]] && { shasum -a 256 "$DMG"; echo "AD-HOC REHEARSAL ONLY (not distributable): $DMG"; exit 0; }
  echo "SKIP_NOTARIZE=1: signed but NOT notarised: $DMG"
  exit 0
fi

# ---------------------------------------------------------------------------
log "Notarise (xcrun notarytool submit --wait)"
RESULT="$WORK/notary.json"
xcrun notarytool submit "$DMG" --keychain-profile "$APPLE_NOTARY_PROFILE" --wait --output-format json | tee "$RESULT"
STATUS="$(plutil -extract status raw -o - "$RESULT" 2>/dev/null || true)"
SUB_ID="$(plutil -extract id raw -o - "$RESULT" 2>/dev/null || true)"
if [[ "$STATUS" != "Accepted" ]]; then
  [[ -n "$SUB_ID" ]] && xcrun notarytool log "$SUB_ID" --keychain-profile "$APPLE_NOTARY_PROFILE" || true
  die "notarisation status: ${STATUS:-unknown}"
fi

log "Staple + validate"
xcrun stapler staple "$DMG"
xcrun stapler validate "$DMG"

log "Gatekeeper assessment (spctl)"
spctl --assess --type open --context context:primary-signature --verbose=4 "$DMG"
MNT="$WORK/mnt-signed"; mkdir -p "$MNT"
hdiutil attach -quiet -nobrowse -readonly -noautoopen -mountpoint "$MNT" "$DMG"
spctl --assess --type execute --verbose=4 "$MNT/$APP_NAME"
hdiutil detach -quiet "$MNT"; MNT=""

shasum -a 256 "$DMG"
echo "Signed + notarised + stapled: $DMG"
