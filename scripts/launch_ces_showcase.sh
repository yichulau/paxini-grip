#!/usr/bin/env bash
# One-click offline-first macOS launcher for the PaXini GEN4 CES Showcase.
#
# Resolves .venv/bin/python and .venv/bin/rerun automatically without requiring an
# activated shell (including inside git worktrees), enforces offline-only execution
# (zero internet, zero webcam), verifies the selected model checksum & self-test,
# and launches in blind | inspect | explore mode or offline REPLAY fixture playback.
#
# Usage:
#   scripts/launch_ces_showcase.sh [--mode blind|inspect|explore] [--replay <fixture>]
#                                  [--model <path>] [--expected-sha256 <hex>]
#                                  [--ports <p1,p2>] [--check-only] [--no-viewer]
#                                  [--spawn] [--audio] [--speed <mult>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/launch_ces_showcase.sh [OPTIONS]

Options:
  --mode blind|inspect|explore   Showcase mode (default: blind)
  --replay <fixture>             Recorded tactile .npz file or dataset dir (REPLAY mode; no glove needed)
  --episode <id>                 Optional episode ID filter when --replay is a dataset dir
  --speed <float>                Replay speed multiplier (default: 1.0; 0 = instant)
  --model <path>                 Verified model .npz path (default: models/bakery_tacnet_v2.npz)
  --expected-sha256 <hex>        Optional expected SHA-256 prefix/full digest for --model
  --online-state <path>          Optional Tier-1 online state .npz (fail-closed checked; omitted = frozen)
  --ports <p1,p2>                Optional serial port override (auto-detected if omitted)
  --no-calibrate                 Skip hardware zero-tare on live launch
  --audio                        Enable offline macOS speech/chime cues
  --spawn                        Force spawning a fresh Rerun window
  --no-viewer                    Run headless without spawning a Rerun window
  --check-only                   Verify model, offline readiness, and ports/replay, print JSON, then exit
  -h, --help                     Show this help message
EOF
}

resolve_venv_dir() {
  local cand
  if [[ -n "${PAXINI_VENV:-}" && -x "${PAXINI_VENV}/bin/python" ]]; then
    echo "${PAXINI_VENV}"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    echo "${REPO_ROOT}/.venv"
    return 0
  fi
  # Git worktree fallback: check the main checkout root alongside the shared .git dir
  if command -v git >/dev/null 2>&1; then
    local common_git_dir main_root
    common_git_dir="$(git -C "${REPO_ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "${common_git_dir}" ]]; then
      if [[ "${common_git_dir}" != /* ]]; then
        common_git_dir="${REPO_ROOT}/${common_git_dir}"
      fi
      main_root="$(cd "${common_git_dir}/.." && pwd)"
      if [[ -x "${main_root}/.venv/bin/python" ]]; then
        echo "${main_root}/.venv"
        return 0
      fi
    fi
  fi
  return 1
}

MODE="blind"
MODEL_PATH="${REPO_ROOT}/models/bakery_tacnet_v2.npz"
REPLAY_PATH=""
CHECK_ONLY=0
NO_VIEWER=0
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires a value (blind|inspect|explore)." >&2; exit 2; }
      MODE="$2"
      case "$MODE" in
        blind|inspect|explore) ;;
        *) echo "ERROR: invalid --mode '$MODE' (expected blind, inspect, or explore)." >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --replay)
      [[ $# -ge 2 ]] || { echo "ERROR: --replay requires a fixture path." >&2; exit 2; }
      REPLAY_PATH="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "ERROR: --model requires a path." >&2; exit 2; }
      MODEL_PATH="$2"
      shift 2
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --no-viewer)
      NO_VIEWER=1
      FORWARD_ARGS+=("--no-viewer")
      shift
      ;;
    --episode|--speed|--expected-sha256|--online-state|--ports|--baud|--min-confidence|--min-margin|--checkpoint)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
      FORWARD_ARGS+=("$1" "$2")
      shift 2
      ;;
    --no-calibrate|--audio|--spawn)
      FORWARD_ARGS+=("$1")
      shift
      ;;
    *)
      echo "ERROR: unrecognized argument '$1'. Run with --help for usage." >&2
      exit 2
      ;;
  esac
done

VENV_DIR="$(resolve_venv_dir || true)"
if [[ -z "${VENV_DIR}" ]]; then
  echo "ERROR: Could not locate .venv/bin/python in ${REPO_ROOT} (or main git worktree)." >&2
  echo "Recovery: Run 'python3 -m venv .venv && .venv/bin/pip install -e \".[dev]\"' or set PAXINI_VENV." >&2
  exit 2
fi

VENV_PYTHON="${VENV_DIR}/bin/python"
VENV_RERUN="${VENV_DIR}/bin/rerun"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "ERROR: Resolved Python interpreter is not executable: ${VENV_PYTHON}" >&2
  exit 2
fi

if [[ "${NO_VIEWER}" -eq 0 && ! -x "${VENV_RERUN}" ]]; then
  echo "ERROR: Rerun viewer binary missing at ${VENV_RERUN}." >&2
  echo "Recovery: Install rerun-sdk in .venv ('.venv/bin/pip install rerun-sdk') or pass --no-viewer." >&2
  exit 2
fi

# Put .venv/bin first so rerun-sdk spawns the exact pinned local Rerun binary without shell activation
export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Strict offline-first guarantees: zero internet calls, zero webcam access
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PAXINI_OFFLINE=1
export PAXINI_NO_CAMERA=1

CMD=(
  "${VENV_PYTHON}" -m paxini_grip.showcase_runtime
  --mode "${MODE}"
  --model "${MODEL_PATH}"
)

if [[ -n "${REPLAY_PATH}" ]]; then
  CMD+=(--replay "${REPLAY_PATH}")
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  CMD+=(--check-only)
fi

if [[ ${#FORWARD_ARGS[@]} -gt 0 ]]; then
  CMD+=("${FORWARD_ARGS[@]}")
fi

cd "${REPO_ROOT}"
if [[ "${CHECK_ONLY}" -eq 0 ]]; then
  if [[ -n "${REPLAY_PATH}" ]]; then
    echo "[CES LAUNCHER] Mode=${MODE} | Source=REPLAY (${REPLAY_PATH}) | Offline=YES | Python=${VENV_PYTHON}"
  else
    echo "[CES LAUNCHER] Mode=${MODE} | Source=LIVE GLOVE (auto-detect) | Offline=YES | Python=${VENV_PYTHON}"
  fi
fi

exec "${CMD[@]}"
