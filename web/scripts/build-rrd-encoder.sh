#!/usr/bin/env bash
# Reproducibly build the client-side Rerun 0.47.0 RRD WASM encoder.
# Outputs:
#   - web/src/lib/rerun/wasm/paxini_rrd_encoder.js & .d.ts (committed)
#   - web/public/rerun/rrd_encoder_bg.wasm (committed so Vercel builds need no rustc)
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CRATE_DIR="$WEB_DIR/rrd-encoder-wasm"
OUT_JS_DIR="$WEB_DIR/src/lib/rerun/wasm"
OUT_WASM_DIR="$WEB_DIR/public/rerun"
TMP_OUT="$CRATE_DIR/target/wasm-bindgen-out"

echo "[build-rrd-encoder] Building paxini-rrd-encoder for wasm32-unknown-unknown..."
cargo build \
  --manifest-path "$CRATE_DIR/Cargo.toml" \
  --target wasm32-unknown-unknown \
  --release

rm -rf "$TMP_OUT"
mkdir -p "$TMP_OUT" "$OUT_JS_DIR" "$OUT_WASM_DIR"

echo "[build-rrd-encoder] Running wasm-bindgen..."
wasm-bindgen \
  --target web \
  --out-dir "$TMP_OUT" \
  --out-name paxini_rrd_encoder \
  "$CRATE_DIR/target/wasm32-unknown-unknown/release/paxini_rrd_encoder.wasm"

cp "$TMP_OUT/paxini_rrd_encoder.js" "$OUT_JS_DIR/paxini_rrd_encoder.js"
# Point the default fallback URL directly at the static /rerun/ asset so webpack
# never tries to resolve a non-existent sibling .wasm inside src/lib/rerun/wasm/.
node -e '
const fs = require("node:fs");
const p = process.argv[1];
const src = fs.readFileSync(p, "utf8");
const patched = src.replace(
  /new URL\([\x27"]paxini_rrd_encoder_bg\.wasm[\x27"],\s*import\.meta\.url\)/g,
  "\"/rerun/rrd_encoder_bg.wasm\""
);
if (patched === src) {
  throw new Error("Expected wasm-bindgen fallback URL pattern not found in " + p);
}
fs.writeFileSync(p, patched);
' "$OUT_JS_DIR/paxini_rrd_encoder.js"
cp "$TMP_OUT/paxini_rrd_encoder.d.ts" "$OUT_JS_DIR/paxini_rrd_encoder.d.ts"
cp "$TMP_OUT/paxini_rrd_encoder_bg.wasm" "$OUT_WASM_DIR/rrd_encoder_bg.wasm"

ls -lh "$OUT_WASM_DIR/rrd_encoder_bg.wasm" "$OUT_JS_DIR/paxini_rrd_encoder.js"
echo "[build-rrd-encoder] Done."
