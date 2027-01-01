"""Sensor-Health Diagnostics, Incomplete-Release Trace Analysis, and Pipeline Parity Audit (WS-C1).

Provides three reusable engineering capabilities for PaXini GEN4 tactile gloves:

1. **Online & Batch Sensor-Health Diagnostics** (`SensorHealthMonitor`, `analyze_episode_sensor_health`):
   - Dead taxel detection (taxels stuck at 0 LSB across active pinches while peers respond).
   - Stuck-constant non-zero taxel detection (taxels frozen at a non-zero LSB across loaded/unloaded cycles).
   - Saturated taxel / rail detection (>= 240 LSB or >= 24.5 N).
   - Resting baseline drift tracking (unbounded above 1.5 N — closes the `abs(fz) < 1.5` blind spot).
   - Stuck elevated baseline detection (steady Fz >= 0.35 N with broad low-LSB strap/elastomer preload
     where `hot_taxels < 2`, the primary root cause of `incomplete_release` quarantine in factory shifts).
   - Zero-stuck fingertip detection (dead FPC channel reading exact 0 while peer fingers load).

2. **Incomplete-Release Trace Analyzer** (`analyze_incomplete_release_trace`, `audit_shifts_incomplete_release`):
   - Directly scans compressed shift `.zip` archives (without extracting to disk) and deduplicates by
     `raw_tactile_sha256` to quantify exact `incomplete_release` root causes across recorded shifts.

3. **Worker Mode vs Challenge Mode Pipeline Parity Audit** (`build_pipeline_parity_audit`):
   - Structured specification and Markdown generator comparing feature extraction, calibration, taring,
     contact/release gating, and QC between `worker_mode.py` and `challenge_runner.py`.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
import io
import json
import math
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import zipfile

import numpy as np

from .voxel_map import is_fingertip_contact
from .worker_hardware import (
    DEFAULT_DRIFT_MINOR_THRESHOLD_N,
    DEFAULT_DRIFT_MODERATE_THRESHOLD_N,
    DEFAULT_DRIFT_SEVERE_THRESHOLD_N,
    DRIFT_SEVERITY_NONE,
    DRIFT_SEVERITY_SEVERE,
    classify_drift_severity,
)

# Canonical four-sensor Indonesian bakery glove expected fingertip layouts (checked by NAME, never index).
DEFAULT_FOUR_SENSOR_GLOVE_FINGERS: Tuple[str, ...] = (
    "Index-Tip",
    "Middle-Tip",
    "Ring-Tip",
    "Little-Tip",
)
THUMB_FOUR_SENSOR_GLOVE_FINGERS: Tuple[str, ...] = (
    "Thumb-Tip",
    "Index-Tip",
    "Middle-Tip",
    "Ring-Tip",
)
THUMB_LITTLE_FOUR_SENSOR_GLOVE_FINGERS: Tuple[str, ...] = (
    "Thumb-Tip",
    "Index-Tip",
    "Middle-Tip",
    "Little-Tip",
)
TWO_FINGER_PINCH_GLOVE_FINGERS: Tuple[str, ...] = (
    "Thumb-Tip",
    "Index-Tip",
)
VERIFIED_FOUR_SENSOR_LAYOUTS: Tuple[Tuple[str, ...], ...] = (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    THUMB_LITTLE_FOUR_SENSOR_GLOVE_FINGERS,
)
VERIFIED_GLOVE_LAYOUTS: Tuple[Tuple[str, ...], ...] = (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    THUMB_FOUR_SENSOR_GLOVE_FINGERS,
    THUMB_LITTLE_FOUR_SENSOR_GLOVE_FINGERS,
    TWO_FINGER_PINCH_GLOVE_FINGERS,
)


def is_verified_glove_layout(fingers: Sequence[str]) -> bool:
    """Return True iff ``fingers`` is an exact set match to a verified 4-sensor or 2-sensor layout."""
    fset = {str(f).strip() for f in fingers if str(f).strip()}
    if len(fset) != len(fingers):
        return False
    return any(fset == set(layout) for layout in VERIFIED_GLOVE_LAYOUTS)


def classify_finger_layout(
    fingers: Sequence[str],
) -> Tuple[int, Tuple[str, ...], str, bool]:
    """Classify a connected fingertip set into ``(finger_count, active_fingers, grade, degraded)``.

    Explicitly supports 2-, 3-, and 4-finger recordings with deterministic quality classification:
      - Verified 4-finger layout -> ``("full_4_finger", False)``
      - Verified 2-finger pinch layout -> ``("pinch_2_finger", False)``
      - Non-standard 4-finger layout -> ``("degraded_4_finger", True)``
      - Any 3-finger layout -> ``("degraded_3_finger", True)``
      - Non-standard 2-finger layout -> ``("degraded_2_finger", True)``
      - <2 unique fingers -> ``("insufficient_fingers", True)``
    """
    present = tuple(dict.fromkeys(str(f).strip() for f in fingers if str(f).strip()))
    n = len(present)
    fset = set(present)
    if n < 2:
        return n, present, "insufficient_fingers", True
    if n == 4 and any(fset == set(layout) for layout in VERIFIED_FOUR_SENSOR_LAYOUTS):
        return n, present, "full_4_finger", False
    if n == 2 and fset in (set(TWO_FINGER_PINCH_GLOVE_FINGERS), {"Ring-Tip", "Little-Tip"}):
        return n, present, "pinch_2_finger", False
    if n >= 4:
        return n, present, "degraded_4_finger", True
    if n == 3:
        return n, present, "degraded_3_finger", True
    return n, present, "degraded_2_finger", True


def resolve_expected_fingers_for_glove(
    discovered_fingers: Sequence[str],
    *,
    configured_expected: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Resolve the expected named fingertip set for pre-shift gating.

    Precedence:
      1. Explicit / provisioned / saved per-glove ``configured_expected`` when provided.
      2. Exact match to a verified 4-sensor layout (``Index/Middle/Ring/Little`` OR
         ``Thumb/Index/Middle/Ring``) or 2-finger pinch layout (``Thumb/Index``).
      3. Closest verified 4-sensor layout (always requiring ``Index-Tip``, ``Middle-Tip``,
         and ``Ring-Tip``) so broken layouts like ``Thumb/Middle/Ring/Little`` (missing
         ``Index-Tip``) or 3-sensor ``Index/Middle/Little`` (missing ``Ring-Tip``) are
         explicitly refused with the exact missing sensor name.
    """
    if configured_expected:
        return tuple(str(f).strip() for f in configured_expected if str(f).strip())

    present = tuple(str(f).strip() for f in discovered_fingers if str(f).strip())
    present_set = set(present)
    for layout in VERIFIED_GLOVE_LAYOUTS:
        if present_set == set(layout) and len(present) == len(layout):
            return layout

    # Choose the closest verified 4-sensor layout (tie-break to DEFAULT_FOUR_SENSOR_GLOVE_FINGERS)
    # so the refusal message names the exact missing sensor (e.g. Index-Tip or Ring-Tip).
    if "Thumb-Tip" in present_set and "Little-Tip" not in present_set:
        return THUMB_FOUR_SENSOR_GLOVE_FINGERS
    if "Little-Tip" in present_set and "Thumb-Tip" not in present_set:
        return DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    # Both Thumb-Tip and Little-Tip (e.g. Thumb/Middle/Ring/Little missing Index-Tip)
    if "Thumb-Tip" in present_set and "Little-Tip" in present_set:
        return DEFAULT_FOUR_SENSOR_GLOVE_FINGERS
    return DEFAULT_FOUR_SENSOR_GLOVE_FINGERS


@dataclass(frozen=True)
class PreShiftSensorGateResult:
    """Result of the pre-shift named-sensor health gate (checked by sensor NAME, never array index)."""

    passed: bool
    expected_fingers: Tuple[str, ...]
    present_fingers: Tuple[str, ...]
    missing_fingers: Tuple[str, ...]
    silent_or_zero_fingers: Tuple[str, ...]
    unresponsive_fingers: Tuple[str, ...]
    message_en: str
    message_id: str
    detail: str
    finger_count: int = 0
    active_fingers: Tuple[str, ...] = ()
    finger_layout_grade: str = ""
    degraded_layout: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "expected_fingers": list(self.expected_fingers),
            "present_fingers": list(self.present_fingers),
            "missing_fingers": list(self.missing_fingers),
            "silent_or_zero_fingers": list(self.silent_or_zero_fingers),
            "unresponsive_fingers": list(self.unresponsive_fingers),
            "finger_count": int(self.finger_count),
            "active_fingers": list(self.active_fingers),
            "finger_layout_grade": self.finger_layout_grade,
            "degraded_layout": bool(self.degraded_layout),
            "message_en": self.message_en,
            "message_id": self.message_id,
            "detail": self.detail,
        }


def evaluate_pre_shift_sensor_gate(
    discovered_fingers: Sequence[str],
    *,
    expected_fingers: Optional[Sequence[str]] = None,
    probe_frames: Sequence[Any] = (),
    saturation_fz_n: float = 24.5,
    require_nonzero_response: bool = False,
    require_probe_frames: bool = False,
    allow_degraded_finger_counts: Optional[bool] = None,
) -> PreShiftSensorGateResult:
    """Validate pre-shift named fingertip sensor health before recording.

    - Supports 2-, 3-, and 4-finger recordings with explicit quality classification
      (``finger_count``, ``active_fingers``, ``finger_layout_grade``, ``degraded_layout``)
      when ``allow_degraded_finger_counts`` is enabled (default ``True`` when
      ``expected_fingers is None``; ``False`` when an explicit ``expected_fingers``
      contract is pinned).
    - Hardware-fault protections ALWAYS remain blocking: <2 responding sensors,
      duplicate sensor names, silent/zero-stuck sensors, 0-taxel, NaN/Inf, saturated,
      or board-faulted sensors are strictly REFUSED.
    - When ``expected_fingers`` is explicitly supplied (CLI ``--expected-fingers``,
      ``PAXINI_EXPECTED_FINGERS``, or provisioned per-glove set) with default strict mode,
      enforces exact membership in a verified layout.
    """
    present = tuple(str(f).strip() for f in discovered_fingers if str(f).strip())
    present_set = set(present)
    f_count, active_f, layout_grade, degraded_layout = classify_finger_layout(present)
    eff_allow_degraded = (
        bool(allow_degraded_finger_counts)
        if allow_degraded_finger_counts is not None
        else (expected_fingers is None)
    )

    # B1: An explicit expected-finger set must ITSELF be an exact verified layout.
    if expected_fingers is not None:
        cfg_exp = tuple(str(f).strip() for f in expected_fingers if str(f).strip())
        if not cfg_exp or not is_verified_glove_layout(cfg_exp):
            closest_exp = resolve_expected_fingers_for_glove(
                cfg_exp or present,
                configured_expected=None,
            )
            cfg_set = set(cfg_exp)
            bad_missing: List[str] = [
                name for name in closest_exp if name not in present_set or name not in cfg_set
            ]
            for req_name in ("Index-Tip", "Middle-Tip"):
                if (req_name not in present_set or req_name not in cfg_set) and req_name not in bad_missing:
                    bad_missing.append(req_name)
            if not bad_missing:
                bad_missing = list(closest_exp)
            missing_t = tuple(dict.fromkeys(bad_missing))
            names_str = ", ".join(missing_t)
            return PreShiftSensorGateResult(
                passed=False,
                expected_fingers=closest_exp,
                present_fingers=present,
                missing_fingers=missing_t,
                silent_or_zero_fingers=(),
                unresponsive_fingers=missing_t,
                message_en=(
                    f"Recording blocked: unverified expected sensor layout ({names_str} required). "
                    "Use a verified layout and check glove cables."
                ),
                message_id=(
                    f"Rekaman diblokir: konfigurasi sensor tidak valid ({names_str} wajib ada). "
                    "Gunakan susunan sensor resmi dan periksa kabel sarung tangan."
                ),
                detail=(
                    f"Pre-shift gate REFUSED: unverified expected_fingers={list(cfg_exp)}; "
                    f"missing={list(missing_t)}; present={list(present)}."
                ),
                finger_count=f_count,
                active_fingers=active_f,
                finger_layout_grade=layout_grade,
                degraded_layout=degraded_layout,
            )
        exp = cfg_exp
    else:
        exp = resolve_expected_fingers_for_glove(
            present,
            configured_expected=None,
        )

    missing: List[str] = [name for name in exp if name not in present_set]
    has_duplicates = len(present) != len(present_set)
    # In strict mode, live discovered sensors must match a verified layout exactly.
    if not eff_allow_degraded:
        if has_duplicates or present_set != set(exp) or not is_verified_glove_layout(present):
            fallback_exp = resolve_expected_fingers_for_glove(present, configured_expected=None)
            for name in fallback_exp:
                if name not in present_set and name not in missing:
                    missing.append(name)
            if not missing:
                for extra_name in present:
                    if extra_name not in set(exp) and extra_name not in missing:
                        missing.append(extra_name)
        # For any 3+ sensor layout in strict mode, Index-Tip and Middle-Tip are ALWAYS required
        if len(exp) >= 3 or len(present_set) >= 3:
            for req_name in ("Index-Tip", "Middle-Tip"):
                if req_name not in present_set and req_name not in missing:
                    missing.append(req_name)
                    if req_name not in exp:
                        exp = exp + (req_name,)
    silent_or_zero: List[str] = []

    # Probe frames check every responding sensor that must be healthy:
    # - In strict mode: check all `exp` sensors not in `missing`.
    # - In 2/3/4-finger degraded-allowed mode: check all `present` sensors (must be >=2 and healthy).
    sensors_to_probe = (
        tuple(dict.fromkeys(present))
        if (eff_allow_degraded and f_count >= 2 and not has_duplicates)
        else tuple(name for name in exp if name not in missing)
    )

    if require_probe_frames and not probe_frames:
        for name in sensors_to_probe:
            if name not in silent_or_zero:
                silent_or_zero.append(name)
    elif probe_frames:
        # Inspect probe frames per sensor by name
        any_peer_nonzero = False
        per_finger_all_zero: Dict[str, bool] = {}
        for name in sensors_to_probe:
            seen_in_any_frame = False
            any_bad_health = False
            any_nonzero = False
            for fr in probe_frames:
                faulted = set(getattr(fr, "faulted_fingers", ()) or ())
                if name in faulted:
                    any_bad_health = True
                    break
                forces_map = getattr(fr, "forces_n", {}) or {}
                dist_map = getattr(fr, "distributed_lsb", {}) or {}
                if name not in forces_map:
                    continue
                seen_in_any_frame = True
                fx, fy, fz = forces_map[name]
                pts = dist_map.get(name, ())
                if not (math.isfinite(float(fx)) and math.isfinite(float(fy)) and math.isfinite(float(fz))):
                    any_bad_health = True
                    break
                if max(abs(float(fx)), abs(float(fy)), abs(float(fz))) >= saturation_fz_n:
                    any_bad_health = True
                    break
                if len(pts) == 0:
                    any_bad_health = True
                    break
                if any(
                    not (math.isfinite(float(p[0])) and math.isfinite(float(p[1])) and math.isfinite(float(p[2])))
                    for p in pts
                ):
                    any_bad_health = True
                    break
                if (
                    abs(float(fx)) > 1e-6
                    or abs(float(fy)) > 1e-6
                    or abs(float(fz)) > 1e-6
                    or any(int(p[0]) != 0 or int(p[1]) != 0 or int(p[2]) != 0 for p in pts)
                ):
                    any_nonzero = True
            if not seen_in_any_frame:
                silent_or_zero.append(name)
            elif any_bad_health:
                silent_or_zero.append(name)
            else:
                per_finger_all_zero[name] = not any_nonzero
                if any_nonzero:
                    any_peer_nonzero = True

        # Detect sensors stuck at exact zero while peers respond (or when live response required)
        if len(probe_frames) >= 2 and (any_peer_nonzero or require_nonzero_response):
            for name in sensors_to_probe:
                if name not in silent_or_zero and per_finger_all_zero.get(name, False):
                    silent_or_zero.append(name)

    missing_t = tuple(dict.fromkeys(missing))
    silent_t = tuple(dict.fromkeys(silent_or_zero))

    if eff_allow_degraded and f_count in (2, 3, 4) and not has_duplicates:
        # 2/3/4-finger layouts are allowed for raw collection as long as all present sensors respond cleanly.
        unresponsive_t = silent_t
        passed = len(unresponsive_t) == 0
    else:
        unresponsive_t = tuple(dict.fromkeys([*missing_t, *silent_t]))
        passed = len(unresponsive_t) == 0 and f_count >= 2 and not has_duplicates

    if passed:
        if degraded_layout:
            msg_en = (
                f"{f_count} sensors ready ({', '.join(active_f)}) — degraded layout ({layout_grade}); "
                "raw collection allowed, excluded from auto-training."
            )
            msg_id = (
                f"{f_count} sensor aktif ({', '.join(active_f)}) — susunan terbatas ({layout_grade}); "
                "rekaman mentah tetap disimpan, tidak otomatis masuk pelatihan."
            )
            detail = (
                f"Pre-shift gate PASSED (degraded {f_count}-finger layout={layout_grade}; "
                f"missing={list(missing_t)}; active={list(active_f)})."
            )
        else:
            msg_en = f"All {len(active_f)} expected sensors ready ({', '.join(active_f)})."
            msg_id = f"Semua {len(active_f)} sensor siap ({', '.join(active_f)})."
            detail = "Pre-shift named-sensor gate passed."
    else:
        names_str = ", ".join(unresponsive_t)
        msg_en = (
            f"Recording blocked: expected sensor not responding ({names_str}). "
            "Check glove cables and reconnect."
        )
        msg_id = (
            f"Rekaman diblokir: sensor tidak merespons ({names_str}). "
            "Periksa kabel sarung tangan dan hubungkan ulang."
        )
        parts: List[str] = []
        if missing_t:
            parts.append(f"missing={list(missing_t)}")
        if silent_t:
            parts.append(f"silent_or_zero={list(silent_t)}")
        detail = f"Pre-shift gate REFUSED ({'; '.join(parts)}; present={list(present)})."

    return PreShiftSensorGateResult(
        passed=passed,
        expected_fingers=exp,
        present_fingers=present,
        missing_fingers=missing_t,
        silent_or_zero_fingers=silent_t,
        unresponsive_fingers=unresponsive_t,
        message_en=msg_en,
        message_id=msg_id,
        detail=detail,
        finger_count=f_count,
        active_fingers=active_f,
        finger_layout_grade=layout_grade,
        degraded_layout=degraded_layout,
    )


# ---------------------------------------------------------------------------
# 1. Sensor-Health Diagnostics (Dead Taxel / Drift / Stuck Baseline)
# ---------------------------------------------------------------------------


class SensorHealthLevel(str, Enum):
    """Coarse glove / fingertip health state suitable for both worker UX and admin telemetry."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAULT = "fault"


@dataclass(frozen=True)
class SensorHealthConfig:
    """Thresholds for live and offline PaXini GEN4 sensor-health diagnostics."""

    contact_threshold_n: float = 0.35
    contact_threshold_lsb: int = 3
    saturation_fz_n: float = 24.5
    saturation_taxel_lsb: int = 240
    # Baseline drift & stuck-baseline detection
    drift_threshold_n: float = DEFAULT_DRIFT_MINOR_THRESHOLD_N
    moderate_drift_threshold_n: float = DEFAULT_DRIFT_MODERATE_THRESHOLD_N
    severe_drift_threshold_n: float = DEFAULT_DRIFT_SEVERE_THRESHOLD_N
    stuck_baseline_fz_n: float = 0.35
    steady_delta_n: float = 0.06
    steady_window_frames: int = 15
    stuck_baseline_max_ptp_n: float = 0.15
    # Dead / stuck-constant taxel detection
    min_active_pinches_for_dead_taxel: int = 3
    active_finger_peak_lsb: int = 6
    dead_taxel_warn_ratio: float = 0.25
    dead_taxel_fault_ratio: float = 0.60
    stuck_taxel_min_lsb: int = 2
    stuck_taxel_window_frames: int = 45
    stuck_taxel_warn_count: int = 4
    # Zero-stuck finger detection
    zero_stuck_frames: int = 25
    active_peer_fz_n: float = 0.80


@dataclass(frozen=True)
class FingerHealthReport:
    """Per-fingertip health diagnostic snapshot."""

    finger_name: str
    status: SensorHealthLevel
    n_taxels: int
    raw_fz_n: float
    calibrated_fz_n: float
    baseline_fz_n: float
    drift_n: float
    drift_detected: bool
    stuck_baseline: bool
    stuck_baseline_fz_n: float
    zero_stuck: bool
    saturated: bool
    missing: bool
    dead_taxel_indices: Tuple[int, ...] = ()
    stuck_constant_taxel_indices: Tuple[int, ...] = ()
    saturated_taxel_indices: Tuple[int, ...] = ()
    ever_active_taxels: int = 0
    active_pinches_observed: int = 0
    issues: Tuple[str, ...] = ()
    drift_severity: str = DRIFT_SEVERITY_NONE

    @property
    def dead_taxel_count(self) -> int:
        return len(self.dead_taxel_indices)

    @property
    def dead_taxel_ratio(self) -> float:
        return (len(self.dead_taxel_indices) / self.n_taxels) if self.n_taxels > 0 else 0.0

    @property
    def stuck_constant_taxel_count(self) -> int:
        return len(self.stuck_constant_taxel_indices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "finger_name": self.finger_name,
            "status": self.status.value,
            "n_taxels": int(self.n_taxels),
            "raw_fz_n": round(float(self.raw_fz_n), 4),
            "calibrated_fz_n": round(float(self.calibrated_fz_n), 4),
            "baseline_fz_n": round(float(self.baseline_fz_n), 4),
            "drift_n": round(float(self.drift_n), 4),
            "drift_detected": bool(self.drift_detected),
            "drift_severity": self.drift_severity,
            "stuck_baseline": bool(self.stuck_baseline),
            "stuck_baseline_fz_n": round(float(self.stuck_baseline_fz_n), 4),
            "zero_stuck": bool(self.zero_stuck),
            "saturated": bool(self.saturated),
            "missing": bool(self.missing),
            "dead_taxel_count": int(self.dead_taxel_count),
            "dead_taxel_ratio": round(float(self.dead_taxel_ratio), 4),
            "dead_taxel_indices": list(self.dead_taxel_indices),
            "stuck_constant_taxel_count": int(self.stuck_constant_taxel_count),
            "stuck_constant_taxel_indices": list(self.stuck_constant_taxel_indices),
            "saturated_taxel_indices": list(self.saturated_taxel_indices),
            "ever_active_taxels": int(self.ever_active_taxels),
            "active_pinches_observed": int(self.active_pinches_observed),
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class GloveSensorHealthReport:
    """Aggregated glove-level sensor health report."""

    status: SensorHealthLevel
    per_finger: Dict[str, FingerHealthReport]
    alert_keys: Tuple[str, ...]
    issues: Tuple[str, ...]
    frames_observed: int

    @property
    def healthy(self) -> bool:
        return self.status == SensorHealthLevel.HEALTHY

    @property
    def has_drift(self) -> bool:
        return any(f.drift_detected for f in self.per_finger.values())

    @property
    def max_drift_n(self) -> float:
        return max((abs(float(f.drift_n)) for f in self.per_finger.values() if f.drift_detected), default=0.0)

    @property
    def drift_severity(self) -> str:
        order = {DRIFT_SEVERITY_NONE: 0, "minor": 1, "moderate": 2, DRIFT_SEVERITY_SEVERE: 3}
        worst = DRIFT_SEVERITY_NONE
        for f in self.per_finger.values():
            if order.get(f.drift_severity, 0) > order.get(worst, 0):
                worst = f.drift_severity
        return worst

    @property
    def has_severe_drift(self) -> bool:
        return self.drift_severity == DRIFT_SEVERITY_SEVERE

    @property
    def has_stuck_baseline(self) -> bool:
        return any(f.stuck_baseline for f in self.per_finger.values())

    @property
    def has_dead_taxels(self) -> bool:
        return any(f.dead_taxel_count > 0 for f in self.per_finger.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "healthy": self.healthy,
            "has_drift": self.has_drift,
            "drift_severity": self.drift_severity,
            "max_drift_n": round(float(self.max_drift_n), 4),
            "has_severe_drift": self.has_severe_drift,
            "has_stuck_baseline": self.has_stuck_baseline,
            "has_dead_taxels": self.has_dead_taxels,
            "alert_keys": list(self.alert_keys),
            "issues": list(self.issues),
            "frames_observed": int(self.frames_observed),
            "per_finger": {k: v.to_dict() for k, v in self.per_finger.items()},
        }


class _FingerAccumulator:
    """Internal per-finger rolling state for `SensorHealthMonitor`."""

    def __init__(self, name: str, cfg: SensorHealthConfig) -> None:
        self.name = name
        self.cfg = cfg
        self.n_taxels: int = 0
        self.baseline_fz_n: float = 0.0
        self.last_raw_fz_n: float = 0.0
        self.last_cal_fz_n: float = 0.0
        self.missing: bool = False
        self.saturated: bool = False
        self.saturated_taxels: Tuple[int, ...] = ()

        # Steady resting window for drift & stuck-baseline detection
        self.steady_raw_fz: Deque[float] = deque(maxlen=max(3, cfg.steady_window_frames))
        self.steady_cal_fz: Deque[float] = deque(maxlen=max(3, cfg.steady_window_frames))
        self.drift_detected: bool = False
        self.drift_n: float = 0.0
        self.stuck_baseline: bool = False
        self.stuck_baseline_fz_n: float = 0.0

        # Zero-stuck tracking while peer fingers are loaded (only if channel never responded)
        self.ever_responded: bool = False
        self.peer_loaded_zero_streak: int = 0
        self.zero_stuck: bool = False

        # Taxel liveness & stuck-constant tracking
        self.ever_active_mask: Optional[np.ndarray] = None
        self.active_pinches_observed: int = 0
        self._in_active_pinch: bool = False
        self._pinch_peak_lsb: int = 0
        self._taxel_z_window: Deque[np.ndarray] = deque(maxlen=max(5, cfg.stuck_taxel_window_frames))

    def reset_calibration(self, baseline_fz_n: float = 0.0) -> None:
        self.baseline_fz_n = float(baseline_fz_n)
        self.steady_raw_fz.clear()
        self.steady_cal_fz.clear()
        self.drift_detected = False
        self.drift_n = 0.0
        self.stuck_baseline = False
        self.stuck_baseline_fz_n = 0.0


class SensorHealthMonitor:
    """Real-time GEN4 sensor-health monitor for dead taxels, baseline drift, and stuck baselines.

    Unlike `SafeCalibrationManager`'s `abs(fz) < 1.5` drift guard, `SensorHealthMonitor` detects
    stuck elevated baselines at *any* steady force level (e.g. 0.4 N–3.0 N Velcro-strap preload)
    as long as local taxel contact (`is_fingertip_contact(..., relaxed=False)`) is absent and
    the signal is stationary.
    """

    def __init__(
        self,
        finger_names: Sequence[str] = (),
        *,
        config: Optional[SensorHealthConfig] = None,
    ) -> None:
        self.cfg = config or SensorHealthConfig()
        self._fingers: Dict[str, _FingerAccumulator] = {
            str(n): _FingerAccumulator(str(n), self.cfg) for n in finger_names
        }
        self._frames_observed: int = 0
        self._last_report: Optional[GloveSensorHealthReport] = None

    def set_fingers(self, finger_names: Sequence[str]) -> None:
        self._fingers = {str(n): _FingerAccumulator(str(n), self.cfg) for n in finger_names}
        self._frames_observed = 0
        self._last_report = None

    def on_calibrated(self, baseline_forces_n: Mapping[str, Tuple[float, float, float]]) -> None:
        for name, acc in self._fingers.items():
            bz = float(baseline_forces_n.get(name, (0.0, 0.0, 0.0))[2])
            acc.reset_calibration(bz)

    def mark_responded(self, finger_names: Iterable[str]) -> None:
        """Record channels that already produced non-zero readings in probe or session frames."""
        for raw_name in finger_names:
            name = str(raw_name)
            acc = self._fingers.get(name)
            if acc is None:
                acc = _FingerAccumulator(name, self.cfg)
                self._fingers[name] = acc
            acc.ever_responded = True
            acc.peer_loaded_zero_streak = 0
            acc.zero_stuck = False

    @property
    def last_report(self) -> Optional[GloveSensorHealthReport]:
        return self._last_report

    def update(
        self,
        *,
        raw_forces_n: Mapping[str, Tuple[float, float, float]],
        raw_taxels_lsb: Mapping[str, Sequence[Tuple[int, int, int]]],
        calibrated_forces_n: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        calibrated_taxels_lsb: Optional[Mapping[str, Sequence[Tuple[int, int, int]]]] = None,
        faulted_fingers: Sequence[str] = (),
        in_contact: Optional[bool] = None,
    ) -> GloveSensorHealthReport:
        """Ingest one multi-finger frame and return the updated glove sensor-health report."""
        self._frames_observed += 1
        cal_f = calibrated_forces_n if calibrated_forces_n is not None else raw_forces_n
        cal_t = calibrated_taxels_lsb if calibrated_taxels_lsb is not None else raw_taxels_lsb
        faulted_set = set(str(f) for f in faulted_fingers)

        # Register any dynamically discovered finger names
        for name in raw_forces_n:
            if name not in self._fingers:
                self._fingers[name] = _FingerAccumulator(name, self.cfg)

        any_peer_loaded = any(
            abs(float(cal_f.get(n, (0.0, 0.0, 0.0))[2])) >= self.cfg.active_peer_fz_n
            for n in self._fingers
            if n in raw_forces_n
        )

        per_finger: Dict[str, FingerHealthReport] = {}
        all_issues: List[str] = []
        alert_keys: List[str] = []

        for name, acc in self._fingers.items():
            if name not in raw_forces_n:
                acc.missing = True
                rep = FingerHealthReport(
                    finger_name=name,
                    status=SensorHealthLevel.FAULT,
                    n_taxels=acc.n_taxels,
                    raw_fz_n=0.0,
                    calibrated_fz_n=0.0,
                    baseline_fz_n=acc.baseline_fz_n,
                    drift_n=0.0,
                    drift_detected=False,
                    stuck_baseline=False,
                    stuck_baseline_fz_n=0.0,
                    zero_stuck=False,
                    saturated=False,
                    missing=True,
                    issues=("missing_finger",),
                )
                per_finger[name] = rep
                all_issues.append(f"{name}:missing_finger")
                if "alert_missing_finger" not in alert_keys:
                    alert_keys.append("alert_missing_finger")
                continue

            acc.missing = False
            rfx, rfy, rfz = raw_forces_n[name]
            cfx, cfy, cfz = cal_f.get(name, (rfx, rfy, rfz))
            raw_pts = raw_taxels_lsb.get(name, ())
            cal_pts = cal_t.get(name, raw_pts)

            finite_ok = all(math.isfinite(float(v)) for v in (rfx, rfy, rfz, cfx, cfy, cfz))
            if raw_pts:
                raw_arr = np.asarray(raw_pts, dtype=np.float64)
                n_tax = int(raw_arr.shape[0])
                z_raw = raw_arr[:, 2] if raw_arr.ndim == 2 and raw_arr.shape[1] >= 3 else np.zeros((0,))
                if not np.all(np.isfinite(raw_arr)):
                    finite_ok = False
            else:
                n_tax = 0
                raw_arr = np.zeros((0, 3), dtype=np.float64)
                z_raw = np.zeros((0,), dtype=np.float64)

            if n_tax > 0:
                if acc.ever_active_mask is None or acc.ever_active_mask.shape[0] != n_tax:
                    acc.ever_active_mask = np.zeros((n_tax,), dtype=bool)
                acc.n_taxels = n_tax

            acc.last_raw_fz_n = float(rfz) if math.isfinite(float(rfz)) else 0.0
            acc.last_cal_fz_n = float(cfz) if math.isfinite(float(cfz)) else 0.0

            # 1. Saturation / explicit board fault
            sat_idx = (
                tuple(int(i) for i in np.flatnonzero(np.abs(z_raw) >= self.cfg.saturation_taxel_lsb))
                if z_raw.size > 0
                else ()
            )
            acc.saturated_taxels = sat_idx
            acc.saturated = (
                (name in faulted_set)
                or (not finite_ok)
                or (max(abs(rfx), abs(rfy), abs(rfz)) >= self.cfg.saturation_fz_n)
                or (n_tax > 0 and len(sat_idx) >= max(1, int(0.1 * n_tax)))
            )

            # 2. Contact status using canonical detector (strict mode)
            in_local_contact = is_fingertip_contact(
                float(cfz) if math.isfinite(float(cfz)) else 0.0,
                cal_pts,
                threshold_n=self.cfg.contact_threshold_n,
                threshold_lsb=self.cfg.contact_threshold_lsb,
                holding=acc._in_active_pinch,
                relaxed=False,
            )

            # 3. Active pinch / taxel liveness tracking
            if z_raw.size > 0 and acc.ever_active_mask is not None:
                z_cal = (
                    np.asarray(cal_pts, dtype=np.float64)[:, 2]
                    if len(cal_pts) == n_tax
                    else z_raw
                )
                acc._taxel_z_window.append(z_raw.copy())
                max_z_cal = int(np.max(np.clip(z_cal, 0.0, None))) if z_cal.size else 0
                if in_local_contact:
                    acc._in_active_pinch = True
                    acc._pinch_peak_lsb = max(acc._pinch_peak_lsb, max_z_cal)
                    acc.ever_active_mask |= (np.abs(z_cal) >= 1.0) | (np.abs(z_raw) >= 1.0)
                elif acc._in_active_pinch:
                    if acc._pinch_peak_lsb >= self.cfg.active_finger_peak_lsb:
                        acc.active_pinches_observed += 1
                    acc._in_active_pinch = False
                    acc._pinch_peak_lsb = 0
                else:
                    # Still credit any taxel showing non-zero signal variance
                    acc.ever_active_mask |= (np.abs(z_cal) >= 1.0)

            # 4. Zero-stuck detection while peers load — treat as fault ONLY if the channel has
            # never responded in the session or probe frames (an idle working finger after zero-tare
            # reads exact 0.0 and must be flagged non-blockingly, not faulted).
            all_zero = (
                abs(rfx) <= 1e-6
                and abs(rfy) <= 1e-6
                and abs(rfz) <= 1e-6
                and (z_raw.size == 0 or float(np.max(np.abs(raw_arr))) <= 1e-6)
            )
            if finite_ok and not all_zero:
                acc.ever_responded = True
            if any_peer_loaded and all_zero and (not acc.ever_responded):
                acc.peer_loaded_zero_streak += 1
                if acc.peer_loaded_zero_streak >= self.cfg.zero_stuck_frames:
                    acc.zero_stuck = True
            else:
                acc.peer_loaded_zero_streak = 0
                acc.zero_stuck = False

            # 5. Resting baseline drift & stuck-baseline detection (STRICTLY only when unloaded —
            # never classify mid-pinch bread force as resting drift when in_contact is True!)
            suppress_resting_drift = bool(in_contact) or in_local_contact
            if (not suppress_resting_drift) and finite_ok and not acc.saturated:
                if acc.steady_raw_fz and abs(rfz - acc.steady_raw_fz[-1]) > self.cfg.steady_delta_n:
                    acc.steady_raw_fz.clear()
                    acc.steady_cal_fz.clear()
                acc.steady_raw_fz.append(float(rfz))
                acc.steady_cal_fz.append(float(cfz))

                # Fast clean-recovery clear once unloaded force returns cleanly near baseline
                clear_win = max(3, min(5, self.cfg.steady_window_frames))
                if len(acc.steady_raw_fz) >= clear_win and (acc.drift_detected or acc.stuck_baseline):
                    recent_raw_med = float(np.median(list(acc.steady_raw_fz)[-clear_win:]))
                    recent_cal_med = float(np.median(list(acc.steady_cal_fz)[-clear_win:]))
                    if abs(recent_raw_med - acc.baseline_fz_n) < self.cfg.drift_threshold_n * 0.5:
                        acc.drift_detected = False
                        acc.drift_n = recent_raw_med - acc.baseline_fz_n
                    if recent_cal_med < self.cfg.stuck_baseline_fz_n * 0.5:
                        acc.stuck_baseline = False
                        acc.stuck_baseline_fz_n = 0.0

                if len(acc.steady_raw_fz) >= self.cfg.steady_window_frames:
                    raw_med = float(np.median(acc.steady_raw_fz))
                    cal_med = float(np.median(acc.steady_cal_fz))
                    raw_ptp = float(np.ptp(acc.steady_raw_fz))
                    cal_ptp = float(np.ptp(acc.steady_cal_fz))
                    drift = raw_med - acc.baseline_fz_n
                    acc.drift_n = drift

                    if abs(drift) >= self.cfg.drift_threshold_n:
                        acc.drift_detected = True
                    elif abs(drift) < self.cfg.drift_threshold_n * 0.5:
                        acc.drift_detected = False

                    if (
                        cal_med >= self.cfg.stuck_baseline_fz_n
                        and cal_ptp <= self.cfg.stuck_baseline_max_ptp_n
                        and raw_ptp <= self.cfg.stuck_baseline_max_ptp_n
                    ):
                        acc.stuck_baseline = True
                        acc.stuck_baseline_fz_n = cal_med
                    elif cal_med < self.cfg.stuck_baseline_fz_n * 0.5:
                        acc.stuck_baseline = False
                        acc.stuck_baseline_fz_n = 0.0
            else:
                acc.steady_raw_fz.clear()
                acc.steady_cal_fz.clear()

            # 6. Dead taxels & stuck-constant non-zero taxels
            dead_indices: Tuple[int, ...] = ()
            ever_active_cnt = int(np.sum(acc.ever_active_mask)) if acc.ever_active_mask is not None else 0
            if (
                acc.ever_active_mask is not None
                and acc.active_pinches_observed >= self.cfg.min_active_pinches_for_dead_taxel
            ):
                dead_indices = tuple(int(i) for i in np.flatnonzero(~acc.ever_active_mask))

            stuck_const_indices: Tuple[int, ...] = ()
            if len(acc._taxel_z_window) >= self.cfg.stuck_taxel_window_frames and n_tax > 0:
                mat = np.asarray(acc._taxel_z_window, dtype=np.float64)  # (W, N)
                if mat.ndim == 2 and mat.shape[1] == n_tax:
                    # Only flag stuck-constant taxels when the finger actually experienced force variation
                    # across the window, or when a taxel is frozen at an unusually high value (>= 10 LSB)
                    ptp_per_taxel = np.ptp(mat, axis=0)
                    min_per_taxel = np.min(mat, axis=0)
                    finger_varied = float(np.max(ptp_per_taxel)) >= 3.0
                    if finger_varied:
                        stuck_mask = (ptp_per_taxel == 0.0) & (min_per_taxel >= self.cfg.stuck_taxel_min_lsb)
                    else:
                        stuck_mask = (ptp_per_taxel == 0.0) & (min_per_taxel >= max(10, self.cfg.stuck_taxel_min_lsb))
                    stuck_const_indices = tuple(int(i) for i in np.flatnonzero(stuck_mask))

            # 7. Classify per-finger health level & issue list
            f_issues: List[str] = []
            level = SensorHealthLevel.HEALTHY
            if not finite_ok:
                f_issues.append("non_finite_reading")
                level = SensorHealthLevel.FAULT
            if acc.saturated:
                f_issues.append("saturated")
                level = SensorHealthLevel.FAULT
            if acc.zero_stuck:
                f_issues.append("zero_stuck")
                level = SensorHealthLevel.FAULT
            dead_ratio = (len(dead_indices) / n_tax) if n_tax > 0 else 0.0
            if dead_indices and dead_ratio >= self.cfg.dead_taxel_fault_ratio:
                f_issues.append("dead_taxels_critical")
                level = SensorHealthLevel.FAULT
            elif dead_indices and dead_ratio >= self.cfg.dead_taxel_warn_ratio:
                f_issues.append("dead_taxels_degraded")
                if level == SensorHealthLevel.HEALTHY:
                    level = SensorHealthLevel.DEGRADED
            if len(stuck_const_indices) >= self.cfg.stuck_taxel_warn_count:
                f_issues.append("stuck_constant_taxels")
                if level == SensorHealthLevel.HEALTHY:
                    level = SensorHealthLevel.DEGRADED
            if acc.stuck_baseline:
                f_issues.append("stuck_baseline")
                if level == SensorHealthLevel.HEALTHY:
                    level = SensorHealthLevel.DEGRADED
            f_drift_severity = DRIFT_SEVERITY_NONE
            if acc.drift_detected:
                f_drift_severity = classify_drift_severity(
                    abs(acc.drift_n),
                    minor_threshold_n=self.cfg.drift_threshold_n,
                    moderate_threshold_n=self.cfg.moderate_drift_threshold_n,
                    severe_threshold_n=self.cfg.severe_drift_threshold_n,
                )
                f_issues.append("baseline_drift")
                if f_drift_severity == DRIFT_SEVERITY_SEVERE:
                    f_issues.append("severe_baseline_drift")
                    level = SensorHealthLevel.FAULT
                elif level == SensorHealthLevel.HEALTHY:
                    level = SensorHealthLevel.DEGRADED

            rep = FingerHealthReport(
                finger_name=name,
                status=level,
                n_taxels=n_tax,
                raw_fz_n=acc.last_raw_fz_n,
                calibrated_fz_n=acc.last_cal_fz_n,
                baseline_fz_n=acc.baseline_fz_n,
                drift_n=acc.drift_n,
                drift_detected=acc.drift_detected,
                stuck_baseline=acc.stuck_baseline,
                stuck_baseline_fz_n=acc.stuck_baseline_fz_n,
                zero_stuck=acc.zero_stuck,
                saturated=acc.saturated,
                missing=False,
                dead_taxel_indices=dead_indices,
                stuck_constant_taxel_indices=stuck_const_indices,
                saturated_taxel_indices=sat_idx,
                ever_active_taxels=ever_active_cnt,
                active_pinches_observed=acc.active_pinches_observed,
                issues=tuple(f_issues),
                drift_severity=f_drift_severity,
            )
            per_finger[name] = rep
            for iss in f_issues:
                all_issues.append(f"{name}:{iss}")
            if acc.stuck_baseline and "alert_stuck_baseline" not in alert_keys:
                alert_keys.append("alert_stuck_baseline")
            if acc.drift_detected and "alert_baseline_drift" not in alert_keys:
                alert_keys.append("alert_baseline_drift")
            if ("dead_taxels_critical" in f_issues or "dead_taxels_degraded" in f_issues) and "alert_dead_taxel" not in alert_keys:
                alert_keys.append("alert_dead_taxel")

        # Overall glove health level
        if any(f.status == SensorHealthLevel.FAULT for f in per_finger.values()):
            overall = SensorHealthLevel.FAULT
        elif any(f.status == SensorHealthLevel.DEGRADED for f in per_finger.values()):
            overall = SensorHealthLevel.DEGRADED
        else:
            overall = SensorHealthLevel.HEALTHY

        report = GloveSensorHealthReport(
            status=overall,
            per_finger=per_finger,
            alert_keys=tuple(alert_keys),
            issues=tuple(all_issues),
            frames_observed=self._frames_observed,
        )
        self._last_report = report
        return report


def analyze_episode_sensor_health(
    taxels_arr: np.ndarray,
    wrench_arr: np.ndarray,
    finger_names: Sequence[str],
    *,
    config: Optional[SensorHealthConfig] = None,
) -> Dict[str, Any]:
    """Offline sensor-health summary for one recorded `.npz` tactile episode."""
    cfg = config or SensorHealthConfig()
    tax = np.nan_to_num(np.asarray(taxels_arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wr = np.nan_to_num(np.asarray(wrench_arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if tax.ndim != 4 or wr.ndim != 3 or tax.shape[0] == 0:
        return {"status": SensorHealthLevel.FAULT.value, "per_finger": {}, "issues": ["invalid_tensor_shape"]}

    t_len, n_f, n_tax, _ = tax.shape
    names = list(finger_names) if len(finger_names) >= n_f else [f"Finger-{i}" for i in range(n_f)]
    fz_peaks = [float(np.max(np.clip(wr[:, fi, 2], 0.0, None))) for fi in range(n_f)]
    any_peer_loaded = any(pk >= cfg.active_peer_fz_n for pk in fz_peaks)

    per_finger: Dict[str, Dict[str, Any]] = {}
    issues: List[str] = []
    worst = SensorHealthLevel.HEALTHY

    for fi in range(n_f):
        fname = names[fi]
        fz = np.clip(wr[:, fi, 2], 0.0, None)
        tz = tax[:, fi, :, 2]
        peak_fz = float(np.max(fz))
        tail_k = max(1, min(3, t_len))
        tail_fz = float(np.mean(fz[-tail_k:]))
        head_fz = float(np.mean(fz[:tail_k]))
        hot_tail = int(np.max(np.sum(tz[-tail_k:] >= cfg.contact_threshold_lsb, axis=1)))
        ever_active_taxels = int(np.sum(np.max(np.abs(tz), axis=0) >= 1.0))
        sat_taxels = int(np.sum(np.max(np.abs(tz), axis=0) >= cfg.saturation_taxel_lsb))
        zero_stuck = bool(any_peer_loaded and peak_fz <= 1e-6 and ever_active_taxels == 0)
        stuck_baseline = bool(
            tail_fz >= cfg.stuck_baseline_fz_n
            and head_fz >= cfg.stuck_baseline_fz_n
            and hot_tail < 2
            and (peak_fz - min(head_fz, tail_fz)) <= 0.45
        )
        f_issues: List[str] = []
        f_status = SensorHealthLevel.HEALTHY
        if zero_stuck:
            f_issues.append("zero_stuck")
            f_status = SensorHealthLevel.FAULT
        if sat_taxels > 0 or peak_fz >= cfg.saturation_fz_n:
            f_issues.append("saturated")
            f_status = SensorHealthLevel.FAULT
        if stuck_baseline:
            f_issues.append("stuck_baseline")
            if f_status == SensorHealthLevel.HEALTHY:
                f_status = SensorHealthLevel.DEGRADED
        if f_status == SensorHealthLevel.FAULT:
            worst = SensorHealthLevel.FAULT
        elif f_status == SensorHealthLevel.DEGRADED and worst == SensorHealthLevel.HEALTHY:
            worst = SensorHealthLevel.DEGRADED

        per_finger[fname] = {
            "status": f_status.value,
            "head_fz_n": round(head_fz, 4),
            "peak_fz_n": round(peak_fz, 4),
            "tail_fz_n": round(tail_fz, 4),
            "ever_active_taxels": ever_active_taxels,
            "n_taxels": int(n_tax),
            "saturated_taxels": sat_taxels,
            "hot_taxels_tail": hot_tail,
            "zero_stuck": zero_stuck,
            "stuck_baseline": stuck_baseline,
            "issues": f_issues,
        }
        for iss in f_issues:
            issues.append(f"{fname}:{iss}")

    return {
        "status": worst.value,
        "per_finger": per_finger,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 2. Incomplete-Release Trace Root-Cause Analysis
# ---------------------------------------------------------------------------


class IncompleteReleaseCause(str, Enum):
    """Deterministic root-cause taxonomy for `incomplete_release` QC quarantines."""

    CLEAN_RELEASE = "clean_release"
    RAW_VS_CALIBRATED_MISMATCH = "raw_vs_calibrated_mismatch"
    NON_CONTACT_FINGER_STUCK_BASELINE = "non_contact_finger_stuck_baseline"
    ACTIVE_FINGER_BROAD_STRAP_OFFSET = "active_finger_broad_strap_offset"
    VISCOELASTIC_SLOW_REBOUND = "viscoelastic_slow_rebound"
    HELD_OR_PREMATURE_RECONTACT = "held_or_premature_recontact"
    TIMEOUT_OR_TRUNCATED = "timeout_or_truncated"


@dataclass(frozen=True)
class IncompleteReleaseTrace:
    """Root-cause diagnosis for a single recorded episode."""

    episode_id: str
    cause: IncompleteReleaseCause
    raw_peak_fz_n: float
    raw_tail_fz_n: float
    calibrated_tail_fz_n: Optional[float]
    active_finger_tail_fz_n: float
    offending_finger: str
    offending_finger_was_active_pinch: bool
    offending_finger_tail_hot_taxels: int
    offending_finger_tail_max_lsb: int
    tail_slope_n_per_s: float
    duration_s: float
    recoverable_with_calibrated_active_qc: bool
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "cause": self.cause.value,
            "raw_peak_fz_n": round(float(self.raw_peak_fz_n), 4),
            "raw_tail_fz_n": round(float(self.raw_tail_fz_n), 4),
            "calibrated_tail_fz_n": (
                round(float(self.calibrated_tail_fz_n), 4)
                if self.calibrated_tail_fz_n is not None
                else None
            ),
            "active_finger_tail_fz_n": round(float(self.active_finger_tail_fz_n), 4),
            "offending_finger": self.offending_finger,
            "offending_finger_was_active_pinch": bool(self.offending_finger_was_active_pinch),
            "offending_finger_tail_hot_taxels": int(self.offending_finger_tail_hot_taxels),
            "offending_finger_tail_max_lsb": int(self.offending_finger_tail_max_lsb),
            "tail_slope_n_per_s": round(float(self.tail_slope_n_per_s), 3),
            "duration_s": round(float(self.duration_s), 4),
            "recoverable_with_calibrated_active_qc": bool(self.recoverable_with_calibrated_active_qc),
            "detail": self.detail,
        }


def analyze_incomplete_release_trace(
    *,
    episode_id: str,
    timestamps_s: Sequence[float] | np.ndarray,
    wrench_arr: np.ndarray,
    taxels_arr: np.ndarray,
    finger_names: Sequence[str],
    calibrated_wrench_arr: Optional[np.ndarray] = None,
    incomplete_release_min_n: float = 0.35,
    incomplete_release_frac: float = 0.30,
    contact_threshold_lsb: int = 3,
    max_contact_duration_s: float = 4.4,
) -> IncompleteReleaseTrace:
    """Classify the exact physical/algorithmic cause of an `incomplete_release` trace."""
    ts = np.nan_to_num(np.asarray(timestamps_s, dtype=np.float64), nan=0.0)
    wr = np.nan_to_num(np.asarray(wrench_arr, dtype=np.float64), nan=0.0)
    tax = np.nan_to_num(np.asarray(taxels_arr, dtype=np.float64), nan=0.0)

    t_len = int(min(len(ts), wr.shape[0], tax.shape[0]))
    if t_len == 0 or wr.ndim != 3 or tax.ndim != 4:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.TIMEOUT_OR_TRUNCATED,
            raw_peak_fz_n=0.0,
            raw_tail_fz_n=0.0,
            calibrated_tail_fz_n=None,
            active_finger_tail_fz_n=0.0,
            offending_finger="",
            offending_finger_was_active_pinch=False,
            offending_finger_tail_hot_taxels=0,
            offending_finger_tail_max_lsb=0,
            tail_slope_n_per_s=0.0,
            duration_s=0.0,
            recoverable_with_calibrated_active_qc=False,
            detail="Empty or malformed episode tensors",
        )

    ts = ts[:t_len] - ts[0]
    dur_s = float(ts[-1]) if t_len >= 2 else 0.0
    n_f = int(wr.shape[1])
    names = list(finger_names) if len(finger_names) >= n_f else [f"Finger-{i}" for i in range(n_f)]

    fz_mat = np.clip(wr[:t_len, :, 2], 0.0, None)  # (T, F)
    tz_mat = np.clip(tax[:t_len, :, :, 2], 0.0, None)  # (T, F, N_tax)
    fz_max_t = np.max(fz_mat, axis=1)
    peak_fz = float(np.max(fz_max_t))
    tail_k = max(1, min(3, t_len))
    raw_tail_fz = float(np.mean(fz_max_t[-tail_k:]))
    thr = max(float(incomplete_release_min_n), float(incomplete_release_frac) * peak_fz)

    cal_tail_fz: Optional[float] = None
    if calibrated_wrench_arr is not None:
        c_arr = np.nan_to_num(np.asarray(calibrated_wrench_arr, dtype=np.float64), nan=0.0)
        if c_arr.ndim == 3 and c_arr.shape[0] >= tail_k:
            c_fz_t = np.max(np.clip(c_arr[:t_len, :, 2], 0.0, None), axis=1)
            cal_tail_fz = float(np.mean(c_fz_t[-tail_k:]))

    # Identify which finger caused the high tail_fz
    per_finger_tail = np.mean(fz_mat[-tail_k:, :], axis=0)
    off_idx = int(np.argmax(per_finger_tail))
    off_name = names[off_idx]
    off_fz = fz_mat[:, off_idx]
    off_tz = tz_mat[:, off_idx, :]
    off_hot_per_t = np.sum(off_tz >= contact_threshold_lsb, axis=1)
    off_max_per_t = np.max(off_tz, axis=1)
    off_tail_hot = int(np.max(off_hot_per_t[-tail_k:]))
    off_tail_max_lsb = int(np.max(off_max_per_t[-tail_k:]))

    # Identify which fingers actually participated in the pinch (local contact onset & dynamic modulation)
    active_pinch_fingers: List[int] = []
    for fi in range(n_f):
        f_fz = fz_mat[:, fi]
        f_tz = tz_mat[:, fi, :]
        hot_t = np.sum(f_tz >= contact_threshold_lsb, axis=1)
        max_t = np.max(f_tz, axis=1)
        had_strict_contact = bool(np.any((f_fz >= 0.35) & (hot_t >= 2) & (max_t >= contact_threshold_lsb + 1)))
        dynamic_range = float(np.max(f_fz) - np.min(f_fz))
        if had_strict_contact and dynamic_range >= 0.30:
            active_pinch_fingers.append(fi)

    off_was_active = off_idx in active_pinch_fingers
    if active_pinch_fingers:
        active_tail_fz = float(np.max(per_finger_tail[active_pinch_fingers]))
    else:
        active_tail_fz = float(per_finger_tail[off_idx])

    # Tail slope over last ~12 frames (~0.13 s at 91 Hz)
    win = min(t_len, 12)
    slope_n_per_s = 0.0
    if win >= 3:
        dt_win = float(ts[-1] - ts[-win])
        if dt_win > 1e-4:
            slope_n_per_s = float((off_fz[-1] - off_fz[-win]) / dt_win)

    if raw_tail_fz < thr:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.CLEAN_RELEASE,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=off_was_active,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=True,
            detail="Clean release below threshold",
        )

    # 1. Raw vs calibrated mismatch (calibrated released cleanly, raw baseline offset triggered QC)
    if cal_tail_fz is not None and cal_tail_fz < thr and (raw_tail_fz - cal_tail_fz) >= 0.10:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.RAW_VS_CALIBRATED_MISMATCH,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=off_was_active,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=True,
            detail=(
                f"Calibrated tail released ({cal_tail_fz:.2f}N < {thr:.2f}N), "
                f"but un-tared raw tail ({raw_tail_fz:.2f}N) tripped QC"
            ),
        )

    # 2. Timeout / truncated capture near peak
    peak_idx = int(np.argmax(fz_max_t))
    if dur_s >= max_contact_duration_s or peak_idx >= max(0, t_len - 4):
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.TIMEOUT_OR_TRUNCATED,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=off_was_active,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=False,
            detail=f"Episode ended near peak or at duration limit ({dur_s:.2f}s, peak_idx={peak_idx}/{t_len})",
        )

    # 3. Non-contact finger stuck elevated baseline (drifted strap preload on an idle finger!)
    if not off_was_active and active_pinch_fingers and active_tail_fz < thr:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.NON_CONTACT_FINGER_STUCK_BASELINE,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=False,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=True,
            detail=(
                f"Idle finger {off_name} stuck at {raw_tail_fz:.2f}N (hot_tail={off_tail_hot}, "
                f"max_lsb={off_tail_max_lsb}) while active pinch finger(s) released to {active_tail_fz:.2f}N"
            ),
        )

    # Also catch non-participating finger with flat elevated baseline even if all active fingers had mild drift
    off_head_fz = float(np.mean(off_fz[:tail_k]))
    off_dyn = float(np.max(off_fz) - np.min(off_fz))
    if not off_was_active and off_head_fz >= incomplete_release_min_n and off_dyn <= 0.45:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.NON_CONTACT_FINGER_STUCK_BASELINE,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=False,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=(active_tail_fz < thr),
            detail=(
                f"Non-contact finger {off_name} held flat stuck baseline "
                f"(head={off_head_fz:.2f}N, tail={raw_tail_fz:.2f}N, span={off_dyn:.2f}N)"
            ),
        )

    # 4. Active finger still unloading monotonically (viscoelastic rebound / debounce too short)
    if slope_n_per_s <= -0.50 and raw_tail_fz < 0.80 * peak_fz:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.VISCOELASTIC_SLOW_REBOUND,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=off_was_active,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=False,
            detail=(
                f"{off_name} still unloading at tail (slope={slope_n_per_s:.2f}N/s, "
                f"tail={raw_tail_fz:.2f}N of peak={peak_fz:.2f}N)"
            ),
        )

    # 5. Active finger released local taxels (hot < 2, max <= 2 LSB) but broad strap/elastomer Fz >= 0.35 N
    if off_tail_hot < 2:
        return IncompleteReleaseTrace(
            episode_id=episode_id,
            cause=IncompleteReleaseCause.ACTIVE_FINGER_BROAD_STRAP_OFFSET,
            raw_peak_fz_n=peak_fz,
            raw_tail_fz_n=raw_tail_fz,
            calibrated_tail_fz_n=cal_tail_fz,
            active_finger_tail_fz_n=active_tail_fz,
            offending_finger=off_name,
            offending_finger_was_active_pinch=off_was_active,
            offending_finger_tail_hot_taxels=off_tail_hot,
            offending_finger_tail_max_lsb=off_tail_max_lsb,
            tail_slope_n_per_s=slope_n_per_s,
            duration_s=dur_s,
            recoverable_with_calibrated_active_qc=False,
            detail=(
                f"{off_name} dropped below local taxel contact (hot={off_tail_hot}, "
                f"max_lsb={off_tail_max_lsb}) while broad offset kept Fz={raw_tail_fz:.2f}N"
            ),
        )

    # 6. Genuine held load or premature re-contact during release tail
    return IncompleteReleaseTrace(
        episode_id=episode_id,
        cause=IncompleteReleaseCause.HELD_OR_PREMATURE_RECONTACT,
        raw_peak_fz_n=peak_fz,
        raw_tail_fz_n=raw_tail_fz,
        calibrated_tail_fz_n=cal_tail_fz,
        active_finger_tail_fz_n=active_tail_fz,
        offending_finger=off_name,
        offending_finger_was_active_pinch=off_was_active,
        offending_finger_tail_hot_taxels=off_tail_hot,
        offending_finger_tail_max_lsb=off_tail_max_lsb,
        tail_slope_n_per_s=slope_n_per_s,
        duration_s=dur_s,
        recoverable_with_calibrated_active_qc=False,
        detail=(
            f"{off_name} still had active local load at tail "
            f"(Fz={raw_tail_fz:.2f}N, hot={off_tail_hot}, max_lsb={off_tail_max_lsb})"
        ),
    )


def audit_shifts_incomplete_release(
    shifts_root: Path | str,
    *,
    max_zips: Optional[int] = None,
) -> Dict[str, Any]:
    """Scan compressed shift `.zip` archives without extraction and quantify `incomplete_release` causes."""
    root = Path(shifts_root)
    zips = sorted(root.rglob("*.zip"))
    if max_zips is not None:
        zips = zips[: int(max_zips)]

    seen_sha: set[str] = set()
    qc_statuses: Counter[str] = Counter()
    qc_reasons: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    by_device: Dict[str, Counter[str]] = defaultdict(Counter)
    by_finger: Counter[str] = Counter()
    by_day: Dict[str, Counter[str]] = defaultdict(Counter)
    recoverable_count = 0
    zero_stuck_episodes = 0
    stuck_baseline_episodes = 0
    sample_traces: List[Dict[str, Any]] = []
    errors: List[str] = []

    for zp in zips:
        day_label = zp.parent.name
        try:
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                metas = sorted(
                    n for n in names
                    if n.endswith("_meta.json") and not n.endswith("shift_meta.json")
                )
                for mp in metas:
                    try:
                        m = json.loads(zf.read(mp).decode("utf-8"))
                    except Exception:
                        continue
                    if not isinstance(m, dict) or not (m.get("episode_id") or m.get("npz_file")):
                        continue
                    sha = str(
                        m.get("raw_tactile_sha256")
                        or m.get("content_sha256")
                        or f"{zp.name}:{mp}"
                    )
                    if sha in seen_sha:
                        continue
                    seen_sha.add(sha)

                    dq = m.get("data_quality_status")
                    status = str(dq.get("status", "UNKNOWN")) if isinstance(dq, dict) else str(dq or "UNKNOWN")
                    reasons = list(dq.get("reason_codes", ())) if isinstance(dq, dict) else []
                    qc_statuses[status] += 1
                    for r in reasons:
                        qc_reasons[str(r)] += 1

                    if "incomplete_release" not in reasons:
                        continue

                    npzp = mp[:-len("_meta.json")] + ".npz"
                    if npzp not in names:
                        continue
                    with np.load(io.BytesIO(zf.read(npzp))) as d:
                        ts = d["timestamps_s"]
                        wr = d["resultant_wrench"]
                        tax = d["tactile_taxels"]
                    cal_wr_raw = m.get("calibrated_wrench_n")
                    cal_wr = np.asarray(cal_wr_raw, dtype=np.float64) if cal_wr_raw else None
                    fingers = list(m.get("finger_names") or [])

                    trace = analyze_incomplete_release_trace(
                        episode_id=str(m.get("episode_id") or mp),
                        timestamps_s=ts,
                        wrench_arr=wr,
                        taxels_arr=tax,
                        finger_names=fingers,
                        calibrated_wrench_arr=cal_wr,
                    )
                    health = analyze_episode_sensor_health(tax, wr, fingers)
                    if any(v.get("zero_stuck") for v in health.get("per_finger", {}).values()):
                        zero_stuck_episodes += 1
                    if any(v.get("stuck_baseline") for v in health.get("per_finger", {}).values()):
                        stuck_baseline_episodes += 1

                    causes[trace.cause.value] += 1
                    dev = str(m.get("device_id") or m.get("device_pseudonym") or "unknown")
                    by_device[dev][trace.cause.value] += 1
                    by_day[day_label][trace.cause.value] += 1
                    if trace.offending_finger:
                        by_finger[trace.offending_finger] += 1
                    if trace.recoverable_with_calibrated_active_qc:
                        recoverable_count += 1
                    if len(sample_traces) < 25:
                        sample_traces.append(
                            {
                                "zip": zp.name,
                                "day": day_label,
                                "device_id": dev,
                                "qc_reasons": reasons,
                                **trace.to_dict(),
                            }
                        )
        except Exception as exc:
            errors.append(f"{zp.name}: {exc}")

    total_unique = len(seen_sha)
    total_incomp = sum(causes.values())
    return {
        "shifts_root": str(root),
        "zips_scanned": len(zips),
        "unique_episodes": total_unique,
        "qc_statuses": dict(qc_statuses),
        "qc_reason_counts": dict(qc_reasons),
        "incomplete_release_total": total_incomp,
        "incomplete_release_rate_pct": round(100.0 * total_incomp / max(1, total_unique), 2),
        "cause_counts": dict(causes),
        "cause_pct": {
            k: round(100.0 * v / max(1, total_incomp), 2) for k, v in causes.items()
        },
        "recoverable_with_calibrated_active_qc": recoverable_count,
        "recoverable_pct_of_incomplete_release": round(
            100.0 * recoverable_count / max(1, total_incomp), 2
        ),
        "zero_stuck_in_incomplete_release": zero_stuck_episodes,
        "stuck_baseline_in_incomplete_release": stuck_baseline_episodes,
        "by_offending_finger": dict(by_finger),
        "by_device": {k: dict(v) for k, v in sorted(by_device.items())},
        "by_day": {k: dict(v) for k, v in sorted(by_day.items())},
        "sample_traces": sample_traces,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 3. Worker Mode vs Challenge Mode Pipeline Parity Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParityDivergence:
    """One audited stage in the Worker Mode vs Challenge Mode pipeline comparison."""

    stage: str
    severity: str  # P0 | P1 | P2 | PARITY_OK
    worker_mode_behavior: str
    challenge_mode_behavior: str
    impact: str
    resolution_status: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "stage": self.stage,
            "severity": self.severity,
            "worker_mode_behavior": self.worker_mode_behavior,
            "challenge_mode_behavior": self.challenge_mode_behavior,
            "impact": self.impact,
            "resolution_status": self.resolution_status,
        }


def build_pipeline_parity_audit() -> List[ParityDivergence]:
    """Return the canonical WS-C1 Worker Mode vs Challenge Mode pipeline parity audit."""
    return [
        ParityDivergence(
            stage="1. Hardware connect & zero-tare",
            severity="PARITY_OK",
            worker_mode_behavior=(
                "run_worker_mode calls _open_boards(candidates, baud, True) with hardware zero-tare on connect; "
                "manual R key allows stationary drift hardware re-zero via _rezero_live_boards()."
            ),
            challenge_mode_behavior=(
                "run_collect_bag / run_paper_bag_challenge call _open_boards(ports, baud, calibrate) "
                "with optional --calibrate hardware zero-tare."
            ),
            impact="Consistent hardware initialization via single stream_auto_push_resilient gateway.",
            resolution_status="PARITY_OK",
        ),
        ParityDivergence(
            stage="2. Software taring & baseline drift tracking",
            severity="P1",
            worker_mode_behavior=(
                "SafeCalibrationManager uses SoftwareTare(auto_track=False) with per-taxel median subtraction "
                "and hard refusal under load; prior drift monitor stopped checking above abs(fz) >= 1.5 N."
            ),
            challenge_mode_behavior=(
                "AutoTareTracker (voxel_map.py) tracks resultant (Fx,Fy,Fz) drift only (taxels untouched except "
                "game.zero.apply); Challenge Mode AutoTareTracker sites (:2154,:2669,:2757-2764) owned by WS-A."
            ),
            impact=(
                "In Worker Mode, gradual glove-strap/elastomer drift > 0.35 N (and > 1.5 N) accumulated on "
                "non-pinching fingers (e.g. Little-Tip, Ring-Tip, Thumb-Tip) without alerting the worker, "
                "causing ~30% of recorded episodes to enter REVIEW quarantine as incomplete_release."
            ),
            resolution_status="FIXED_IN_WS_C (SensorHealthMonitor unbounded stuck-baseline & drift detection + Rerun UX)",
        ),
        ParityDivergence(
            stage="3. Feature extraction tensor inputs (extract_episode_tensors)",
            severity="P1",
            worker_mode_behavior=(
                "WorkerModeController._pinch_to_episode_tensors() feeds raw pinch.raw_taxels and "
                "pinch.raw_forces (matching the raw NPZ tensors consumed by offline trainers) alongside "
                "calibrated pinch.metrics; calibrated wrench (qc_wrench_seq) is used strictly for QC."
            ),
            challenge_mode_behavior=(
                "run_collect_bag and run_paper_bag_challenge pass AutoTareTracker tare-corrected "
                "ep_wrench with raw taxels (outside game mode) into extract_episode_tensors()."
            ),
            impact=(
                "Keeping live worker inference on raw_taxels/raw_forces prevents train/serve skew "
                "against offline trainers reading raw NPZ files; the remaining resultant-wrench tare "
                "difference vs Challenge Mode is tracked alongside WS-A's AutoTareTracker fix."
            ),
            resolution_status="DOCUMENTED (live worker inference kept on raw_taxels/raw_forces for offline-trainer parity; calibrated qc_wrench_seq used for QC only)",
        ),
        ParityDivergence(
            stage="4. Episode QC input & incomplete_release guidance",
            severity="P0",
            worker_mode_behavior=(
                "WorkerDatasetSink ran VisuoTactileDatasetRecorder.save_episode(run_qc=True) on raw un-tared "
                "wrench_seq; evaluate_episode_qc computed tail_fz via np.max across ALL fingers; "
                "_qc_reason_to_guidance() had no branch for incomplete_release and fell back to quality_sensor_fault."
            ),
            challenge_mode_behavior=(
                "run_collect_bag / run_paper_bag_challenge use evaluate_bag_entry_guard() on tare-corrected "
                "wrench and do not run evaluate_episode_qc(run_qc=True); release debounce frames are not appended."
            ),
            impact=(
                "Valid bread pinches were quarantined as incomplete_release whenever calibrated baselines differed "
                "from raw OR an idle finger had stuck strap offset, and workers were mistakenly told to check cables."
            ),
            resolution_status="FIXED_IN_WS_C (calibrated qc_wrench_seq support preserving raw NPZ + dedicated quality_incomplete_release cue)",
        ),
        ParityDivergence(
            stage="5. Contact detection & hysteresis",
            severity="P2",
            worker_mode_behavior=(
                "Calls canonical is_fingertip_contact(..., threshold_n=0.35, threshold_lsb=3, "
                "holding=self._contact[name], relaxed=False)."
            ),
            challenge_mode_behavior=(
                "run_paper_bag_challenge uses per-finger holding=was_active[name] (relaxed=is_slide_step); "
                "run_collect_bag passes global in_contact as holding."
            ),
            impact="Both obey single-contact-detector invariant; broad 1-2 LSB strap offsets never trigger local contact.",
            resolution_status="DOCUMENTED (canonical is_fingertip_contact preserved; paired with stuck-baseline detector)",
        ),
        ParityDivergence(
            stage="6. Release debounce & post-contact tail",
            severity="P2",
            worker_mode_behavior=(
                "release_debounce_s=0.15 s; appends debounce frames into CapturedPinch; no pre-contact ring buffer."
            ),
            challenge_mode_behavior=(
                "_RELEASE_S=0.12 s; does NOT append debounce frames into ep_ts/ep_wrench (last stored frame is "
                "still in-contact); SixPhaseEpisodeCapture in episode_qc.py provides 23-frame pre-contact + 0.25 s recovery."
            ),
            impact="Challenge Mode recordings lack a quiet post-release tail if later fed to evaluate_episode_qc.",
            resolution_status="DOCUMENTED (Worker Mode preserves debounce tail; Challenge Mode untouched per WS-A boundary)",
        ),
    ]


__all__ = [
    "DEFAULT_FOUR_SENSOR_GLOVE_FINGERS",
    "FingerHealthReport",
    "GloveSensorHealthReport",
    "IncompleteReleaseCause",
    "IncompleteReleaseTrace",
    "ParityDivergence",
    "PreShiftSensorGateResult",
    "SensorHealthConfig",
    "SensorHealthLevel",
    "SensorHealthMonitor",
    "THUMB_FOUR_SENSOR_GLOVE_FINGERS",
    "THUMB_LITTLE_FOUR_SENSOR_GLOVE_FINGERS",
    "TWO_FINGER_PINCH_GLOVE_FINGERS",
    "VERIFIED_FOUR_SENSOR_LAYOUTS",
    "VERIFIED_GLOVE_LAYOUTS",
    "analyze_episode_sensor_health",
    "analyze_incomplete_release_trace",
    "audit_shifts_incomplete_release",
    "build_pipeline_parity_audit",
    "classify_finger_layout",
    "evaluate_pre_shift_sensor_gate",
    "is_verified_glove_layout",
    "resolve_expected_fingers_for_glove",
]
