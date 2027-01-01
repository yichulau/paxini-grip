#!/usr/bin/env bash
# One-command standalone macOS release:
#   bash packaging/macos/make_release.sh [RELEASE_ROOT]   (default: ~/paxini-grip-releases)
# Produces RELEASE_ROOT/<version>-<sha7>-standalone/ with the .dmg, quick-start PDF/HTML,
# ADMIN_PROVISIONING.md, the signing kit and SHA256SUMS.txt.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
SHA7="$(git -C "$REPO_ROOT" rev-parse --short=7 HEAD)"
VERSION="$(sed -nE 's/^version = "([^"]+)"/\1/p' "$REPO_ROOT/pyproject.toml" | head -1)"
REL="${1:-$HOME/paxini-grip-releases}/${VERSION}-${SHA7}-standalone"
DMG="Paxini-Grip-${VERSION}-${SHA7}-macos-arm64-standalone.dmg"
mkdir -p "$REL"

bash "$HERE/quick_start/render_quick_start.sh" "$REL" "$VERSION" "$SHA7"
bash "$HERE/build_standalone_dmg.sh" --out "$REPO_ROOT/dist/macos-standalone" \
  --quick-start-dir "$REL" \
  --quick-start-pdf "$REL/Paxini-Grip-Worker-Quick-Start.pdf" \
  --quick-start-id-pdf "$REL/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
cp "$REPO_ROOT/dist/macos-standalone/$DMG" "$REL/"
sed -e "s/__VERSION__/$VERSION/g" -e "s/__SHA__/$SHA7/g" "$HERE/ADMIN_PROVISIONING.md" >"$REL/ADMIN_PROVISIONING.md"
cp "$HERE/sign_and_notarize_macos.sh" "$HERE/entitlements.plist" "$REL/"
chmod 755 "$REL/sign_and_notarize_macos.sh"
(
  cd "$REL"
  shasum -a 256 "$DMG" \
    Paxini-Grip-Worker-Quick-Start.pdf Paxini-Grip-Worker-Quick-Start.html \
    Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf Paxini-Grip-Panduan-Cepat-Pekerja-ID.html \
    ADMIN_PROVISIONING.md sign_and_notarize_macos.sh entitlements.plist >SHA256SUMS.txt
  shasum -a 256 -c SHA256SUMS.txt
)
echo "RELEASE=$REL"
