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
  --mode blind|inspect|explore   Showcase mode (default: blind; inspect = Mode B known-product QA)
  --product <sku>                Operator-declared product for --mode inspect (e.g. croissant, soft_bun, white_sandwich_bread)
  --replay <fixture>             Recorded tactile .npz file or dataset dir (REPLAY mode; no glove needed)
  --derive-2f                    Derive a clearly-labelled DERIVED 2-finger (Index/Middle) view from a 4F replay
  --save-rrd <path>              Optional path to record the 8-stage Rerun session to a local .rrd file
  --episode <id>                 Optional episode ID filter when --replay is a dataset dir
  --speed <float>                Replay speed multiplier (default: 1.0; 0 = instant)
  --model <path>                 Verified model .npz path (default: models/bakery_tacnet_v2.npz)
  --expected-sha256 <hex>        Optional expected SHA-256 prefix/full digest for --model
  --online-state <path>          Optional Tier-1 online state .npz (fail-closed checked; omitted = frozen)
  --ports <p1,p2>                Optional serial port override (auto-detected without opening ports if omitted)
  --no-calibrate                 Skip hardware zero-tare on live launch
  --audio                        Enable offline macOS speech/chime cues
  --spawn                        Force spawning a fresh Rerun window
  --no-viewer                    Run headless without spawning a Rerun window
  --check-only                   Verify model, offline readiness, and ports/replay, print JSON, then exit
  -h, --help                     Show this help message
EOF
}

# Handle -h/--help immediately before any python, venv, or git resolution (never invokes Windows Store aliases).
for _arg in "$@"; do
  case "${_arg}" in
    -h|--help)
      usage
      exit 0
      ;;
  esac
done

IS_MSYS=0
REPO_ROOT_PY="${REPO_ROOT}"
PY_PATH_SEP=":"
if [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* ]] && command -v cygpath >/dev/null 2>&1; then
  IS_MSYS=1
  REPO_ROOT_PY="$(cygpath -m "${REPO_ROOT}")"
  PY_PATH_SEP=";"
fi

is_usable_python() {
  local py="$1"
  [[ -n "${py}" && -f "${py}" && -x "${py}" ]] || return 1
  # Never invoke Windows Microsoft Store App Execution Aliases (...\Microsoft\WindowsApps\python*.exe)
  case "${py}" in
    *WindowsApps*|*windowsapps*) return 1 ;;
  esac
  "${py}" -c "import sys; raise SystemExit(0)" >/dev/null 2>&1
}

resolve_python_in_venv() {
  local vdir="$1"
  local cand
  [[ -n "${vdir}" ]] || return 1
  if [[ "${IS_MSYS}" -eq 1 && "${vdir}" == *\\* ]]; then
    vdir="$(cygpath -u "${vdir}")"
  fi
  for cand in \
    "${vdir}/bin/python" \
    "${vdir}/Scripts/python.exe" \
    "${vdir}/Scripts/python" \
    "${vdir}/python.exe"
  do
    if is_usable_python "${cand}"; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

resolve_python() {
  local cand py_override
  if [[ -n "${PAXINI_PYTHON:-}" ]]; then
    py_override="${PAXINI_PYTHON}"
    if [[ "${IS_MSYS}" -eq 1 && "${py_override}" == *\\* ]]; then
      py_override="$(cygpath -u "${py_override}")"
    fi
    if is_usable_python "${py_override}"; then
      echo "${py_override}"
      return 0
    fi
  fi
  if [[ -n "${PAXINI_VENV:-}" ]]; then
    if cand="$(resolve_python_in_venv "${PAXINI_VENV}")"; then
      echo "${cand}"
      return 0
    fi
  fi
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    if cand="$(resolve_python_in_venv "${VIRTUAL_ENV}")"; then
      echo "${cand}"
      return 0
    fi
  fi
  if cand="$(resolve_python_in_venv "${REPO_ROOT}/.venv")"; then
    echo "${cand}"
    return 0
  fi
  # Git worktree fallback: check the main checkout root alongside the shared .git dir
  if command -v git >/dev/null 2>&1; then
    local common_git_dir main_root
    common_git_dir="$(git -C "${REPO_ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "${common_git_dir}" ]]; then
      if [[ "${IS_MSYS}" -eq 1 && "${common_git_dir}" == *\\* ]]; then
        common_git_dir="$(cygpath -u "${common_git_dir}")"
      fi
      if [[ "${common_git_dir}" != /* ]]; then
        common_git_dir="${REPO_ROOT}/${common_git_dir}"
      fi
      main_root="$(cd "${common_git_dir}/.." && pwd)"
      if cand="$(resolve_python_in_venv "${main_root}/.venv")"; then
        echo "${cand}"
        return 0
      fi
    fi
  fi
  return 1
}

resolve_rerun_binary() {
  local bin_dir="$1"
  local cand
  for cand in \
    "${bin_dir}/rerun" \
    "${bin_dir}/rerun.exe" \
    "${bin_dir}/rerun.cmd" \
    "${bin_dir}/rerun.bat" \
    "${bin_dir}/Scripts/rerun.exe" \
    "${bin_dir}/Scripts/rerun.cmd" \
    "${bin_dir}/Scripts/rerun.bat" \
    "${bin_dir}/Scripts/rerun"
  do
    if [[ -f "${cand}" && -x "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

MODE="blind"
MODEL_PATH="${REPO_ROOT_PY}/models/bakery_tacnet_v2.npz"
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
    --product|--save-rrd|--episode|--speed|--expected-sha256|--online-state|--ports|--baud|--min-confidence|--min-margin|--checkpoint)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
      FORWARD_ARGS+=("$1" "$2")
      shift 2
      ;;
    --derive-2f|--no-calibrate|--audio|--spawn)
      FORWARD_ARGS+=("$1")
      shift
      ;;
    *)
      echo "ERROR: unrecognized argument '$1'. Run with --help for usage." >&2
      exit 2
      ;;
  esac
done

VENV_PYTHON="$(resolve_python || true)"
if [[ -z "${VENV_PYTHON}" ]]; then
  echo "ERROR: Could not locate a usable Python interpreter in ${REPO_ROOT}/.venv (or main git worktree)." >&2
  echo "Recovery: Run 'python3 -m venv .venv && .venv/bin/pip install -e \".[dev]\"' or set PAXINI_VENV / PAXINI_PYTHON." >&2
  exit 2
fi

VENV_BIN_DIR="$(dirname "${VENV_PYTHON}")"
VENV_RERUN="$(resolve_rerun_binary "${VENV_BIN_DIR}" || true)"

if [[ "${NO_VIEWER}" -eq 0 && -z "${VENV_RERUN}" ]]; then
  echo "ERROR: Rerun viewer binary missing next to ${VENV_PYTHON}." >&2
  echo "Recovery: Install rerun-sdk in .venv ('.venv/bin/pip install rerun-sdk') or pass --no-viewer." >&2
  exit 2
fi

# Put resolved Python bin/Scripts dir first so rerun-sdk spawns the exact pinned local Rerun binary
export PATH="${VENV_BIN_DIR}:${PATH}"
export PYTHONPATH="${REPO_ROOT_PY}${PYTHONPATH:+${PY_PATH_SEP}${PYTHONPATH}}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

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
    echo "[CES LAUNCHER] 8-Stage Showcase | Mode=${MODE} | Source=REPLAY (${REPLAY_PATH}) | Model=${MODEL_PATH} | Offline=YES | Python=${VENV_PYTHON}"
  else
    echo "[CES LAUNCHER] 8-Stage Showcase | Mode=${MODE} | Source=LIVE GLOVE (auto-detect, no port open during scan) | Model=${MODEL_PATH} | Offline=YES | Python=${VENV_PYTHON}"
  fi
fi

exec "${CMD[@]}"
