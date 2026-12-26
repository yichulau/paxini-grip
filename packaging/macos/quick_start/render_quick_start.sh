#!/usr/bin/env bash
# Render the 1-page A4 worker quick-start sheets (HTML -> PDF) with headless Chrome, then verify
# each is EXACTLY 1 A4 page with no clipped / overflowing box (check_quick_start.py).
#
#   bash packaging/macos/quick_start/render_quick_start.sh <out_dir> <version> <sha7>
#
# Outputs (both always rendered so every DMG / release ships them):
#   Paxini-Grip-Worker-Quick-Start.{html,pdf}           EN / 中文 / BM trilingual sheet (unchanged)
#   Paxini-Grip-Panduan-Cepat-Pekerja-ID.{html,pdf}     Bahasa Indonesia (id-ID) illustrated sheet
# 100% offline: local headless Chrome print-to-PDF; no network, no paid services.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?out dir}"; VERSION="${2:?version}"; SHA7="${3:?sha7}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PYTHON_BIN="${PYTHON:-$(command -v python3)}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

SHEETS=(
  "Paxini-Grip-Worker-Quick-Start"
  "Paxini-Grip-Panduan-Cepat-Pekerja-ID"
)
for name in "${SHEETS[@]}"; do
  HTML="$OUT/$name.html"
  PDF="$OUT/$name.pdf"
  sed -e "s/__VERSION__/$VERSION/g" -e "s/__SHA__/$SHA7/g" "$HERE/$name.html" >"$HTML"
  PROFILE="$(mktemp -d)"
  "$CHROME" --headless --disable-gpu --no-first-run --no-default-browser-check --user-data-dir="$PROFILE" \
    --no-pdf-header-footer --print-to-pdf="$PDF" "file://$HTML" >/dev/null 2>&1
  rm -rf "$PROFILE"
  echo "rendered $PDF"
done

CHROME="$CHROME" "$PYTHON_BIN" "$HERE/check_quick_start.py" \
  "$OUT/Paxini-Grip-Worker-Quick-Start.html" "$OUT/Paxini-Grip-Worker-Quick-Start.pdf" \
  "$OUT/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html" "$OUT/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
