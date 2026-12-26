#!/bin/bash
# Uninstall Paxini Grip (macOS).
#
# Removes the Paxini Grip.app bundle from /Applications (and ~/Applications).
# Recorded worker datasets, state, logs and config in
#   ~/Library/Application Support/PaxiniGrip/
# are PRESERVED BY DEFAULT. They are removed only if you type DELETE when asked.
# Items are moved to the Trash (recoverable), never silently erased.
# This script never changes Gatekeeper or quarantine settings.
set -u

APP_NAME="Paxini Grip.app"
DATA_DIR="$HOME/Library/Application Support/PaxiniGrip"
CANDIDATES=("/Applications/$APP_NAME" "$HOME/Applications/$APP_NAME")

say() { printf '%s\n' "$*"; }

move_to_trash() {
  # Finder "delete" = move to Trash; Finder prompts for an admin password if required.
  local target="$1"
  /usr/bin/osascript -e "tell application \"Finder\" to delete (POSIX file \"$target\" as alias)" >/dev/null 2>&1
}

say "=============================================="
say " Paxini Grip – Uninstaller"
say "=============================================="

found=()
for c in "${CANDIDATES[@]}"; do
  [[ -d "$c" ]] && found+=("$c")
done

if [[ ${#found[@]} -eq 0 ]]; then
  say "Paxini Grip.app is not installed in /Applications or ~/Applications."
else
  if /usr/bin/pgrep -f "$APP_NAME/Contents/" >/dev/null 2>&1; then
    say "Paxini Grip is running. Close its window first, then run this uninstaller again."
    read -r -p "Press Return to exit." _
    exit 1
  fi
  for app in "${found[@]}"; do
    read -r -p "Remove $app ? [y/N] " ans
    if [[ "$ans" =~ ^[Yy]$ ]]; then
      if move_to_trash "$app"; then
        say "  Moved to Trash: $app"
      else
        say "  Could not move $app to Trash (permission?). Drag it to the Trash in Finder instead."
      fi
    else
      say "  Kept: $app"
    fi
  done
fi

say ""
if [[ -d "$DATA_DIR" ]]; then
  say "Recorded data is KEPT at:"
  say "  $DATA_DIR"
  say "(recordings, shifts, model releases, logs, config)."
  say ""
  say "To ALSO delete all recorded data, type DELETE (in capitals) and press Return."
  read -r -p "Anything else keeps your data: " confirm
  if [[ "$confirm" == "DELETE" ]]; then
    read -r -p "Are you absolutely sure? Recordings cannot be re-collected. [y/N] " sure
    if [[ "$sure" =~ ^[Yy]$ ]] && move_to_trash "$DATA_DIR"; then
      say "  Worker data moved to Trash: $DATA_DIR"
    else
      say "  Worker data kept."
    fi
  else
    say "  Worker data kept."
  fi
else
  say "No worker data folder found ($DATA_DIR)."
fi

say ""
say "Done. You can close this window."
