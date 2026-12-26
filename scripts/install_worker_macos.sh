#!/usr/bin/env bash
# One-command macOS worker installation script for IT / Admin setup.
#
# Installs an isolated Python environment, installs paxini-grip with worker extras,
# builds `Paxini Grip.app`, and places it in /Applications (or ~/Applications).
#
# Everyday factory workers never run this script — they only double-click `Paxini Grip.app`.
# Security compliance: NEVER strips com.apple.quarantine or disables macOS Gatekeeper.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKER_HOME="${PAXINI_WORKER_HOME:-$HOME/Library/Application Support/PaxiniGrip}"
VENV_DIR="$WORKER_HOME/venv"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: install_worker_macos.sh is intended for macOS (Darwin)." >&2
  exit 1
fi

find_python() {
  for cand in "${PAXINI_BOOTSTRAP_PYTHON:-}" "$HOME/.local/bin/python3.12" /opt/homebrew/bin/python3 /usr/local/bin/python3 "$(command -v python3 || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if "$cand" -c 'import sys; assert sys.version_info >= (3, 9)' >/dev/null 2>&1; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

BOOTSTRAP_PY="$(find_python || true)"
if [[ -z "$BOOTSTRAP_PY" ]]; then
  echo "ERROR: Python >= 3.9 is required to install Paxini Grip." >&2
  exit 1
fi

echo "[1/4] Preparing worker runtime directory: $WORKER_HOME"
mkdir -p "$WORKER_HOME/config" "$WORKER_HOME/secrets" "$WORKER_HOME/releases" "$WORKER_HOME/logs" "$WORKER_HOME/cache" "$WORKER_HOME/state"
chmod 700 "$WORKER_HOME/secrets"

echo "[2/4] Creating/updating isolated Python virtual environment ($BOOTSTRAP_PY) ..."
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$BOOTSTRAP_PY" -m venv "$VENV_DIR"
fi

echo "[3/4] Installing paxini-grip worker runtime (Rerun + PaXini SDK + HF Sync) ..."
"$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
"$VENV_DIR/bin/pip" install -e "$REPO_ROOT[game,vision,factory]"

echo "[4/4] Building Paxini Grip.app ..."
TARGET_APPS="/Applications"
if [[ ! -w "$TARGET_APPS" ]]; then
  TARGET_APPS="$HOME/Applications"
  mkdir -p "$TARGET_APPS"
fi

"$VENV_DIR/bin/python" "$REPO_ROOT/scripts/build_macos_worker_app.py" \
  --out "$TARGET_APPS" \
  --python "$VENV_DIR/bin/python"

if [[ -n "${PAXINI_DEFAULT_LANGUAGE:-}" ]]; then
  # Admin preconfiguration, e.g. PAXINI_DEFAULT_LANGUAGE=id-ID bash scripts/install_worker_macos.sh
  echo "[+] Setting worker default language: $PAXINI_DEFAULT_LANGUAGE (pilot_config.env)"
  "$VENV_DIR/bin/paxini-grip" set-default-language "$PAXINI_DEFAULT_LANGUAGE" --worker-home "$WORKER_HOME" >/dev/null
fi

echo ""
echo "Installation complete!"
echo "  App bundle : $TARGET_APPS/Paxini Grip.app"
echo "  Next (Admin): $VENV_DIR/bin/paxini-grip provision-worker --device-id glove_01 --site-id bakery_main"
echo "  Language (Admin): $VENV_DIR/bin/paxini-grip set-default-language id-ID   # Bahasa Indonesia default"
echo "  Voice check (Admin): $VENV_DIR/bin/paxini-grip voice-check --language id   # Damayanti offline voice"
echo "  Daily Worker: Double-click '$TARGET_APPS/Paxini Grip.app' (no terminal required)."
echo "  Pekerja: klik dua kali 'Paxini Grip' — panduan cepat ada di Contents/Resources/quick_start/."
