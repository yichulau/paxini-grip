"""Automatic PaXini glove hardware detection, health validation & safe calibration.

Designed for everyday factory worker operation (zero manual serial port selection)
and Phase 2 Worker Mode UX integration:

- Auto-discovers connected PaXini GEN4/GEN3 USB-serial adapters (1 board = 2-finger
  pinch 170-taxel, 2 boards = 4-finger 340-taxel, plus GEN3 52-taxel profiles).
- Validates board communications, fingertip inventory, sensor health, and nominal
  ~91 Hz sampling rate against configurable tolerance bounds.
- Drives a guided calibration & pinch state machine with canonical plain-language
  prompt keys and English defaults ready for Phase 2 i18n localization.
- Enforces the HARD SAFETY INVARIANT: **never silently recalibrates while pressure
  is being applied to an object**. Any attempt to calibrate under load is refused
  explicitly while preserving prior calibration and guiding the worker to open their
  hand and release the bread.
- Preserves original raw sensor measurements alongside calibrated outputs and full
  calibration metadata (timestamps, baseline offsets, sensor health, drift flags,
  calibration ID).
- Supports automatic reconnect after temporary USB cable disconnection and safe
  recovery across application restarts using atomic JSON state persistence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import glob
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from .sensor import read_high_speed_board_info, stream_auto_push_resilient
from .tare import SoftwareTare
from .transport import PortInfo, list_ports
from .voxel_map import is_fingertip_contact

# ---------------------------------------------------------------------------
# Canonical Plain-Language Prompts (i18n-ready for Phase 2)
# ---------------------------------------------------------------------------

PROMPT_KEYS: Dict[str, str] = {
    "connect_glove": "Please connect your glove.",
    "glove_connected": "Glove connected.",
    "hold_hand_open": "Hold your hand open and keep still.",
    "calibration_complete": "Calibration complete.",
    "pinch_bread": "Please gently pinch the bread.",
    "release_bread": "Please release the bread.",
    "sample_recorded": "Sample recorded successfully.",
    "try_again": "Please try again.",
    # Safety & recovery guidance keys
    "pressure_detected_release": (
        "Pressure detected on glove. Open your hand, release the bread, and try again."
    ),
    "hand_moved_retry": (
        "Hand moved during calibration. Hold your hand open and keep still, then please try again."
    ),
    "sensor_fault_check": (
        "Sensor fault detected. Check the glove cables and please try again."
    ),
    "missing_finger": (
        "A fingertip sensor is missing. Check the glove cables and please try again."
    ),
    "baseline_drift": (
        "Sensor baseline has drifted. Stop immediately and call the supervisor. Do not recalibrate."
    ),
    "reconnecting_glove": "Glove disconnected. Reconnecting — please connect your glove.",
    "sampling_rate_warning": (
        "Glove data rate is outside the expected range. Check the USB data cable."
    ),
}


def get_prompt(key: str, *, overrides: Optional[Mapping[str, str]] = None) -> str:
    """Resolve a canonical prompt key to plain-language text (with optional i18n overrides)."""
    if overrides and key in overrides:
        return str(overrides[key])
    return PROMPT_KEYS.get(key, PROMPT_KEYS["try_again"])


# ---------------------------------------------------------------------------
# Hardware Constants & Configuration Profiles
# ---------------------------------------------------------------------------

PAXINI_USB_VID_PID = "28E9:018A"
KNOWN_USB_SERIAL_VIDS: Tuple[str, ...] = (
    "28e9:",  # GigaDevice / PaXini USB-CDC
    "0403:",  # FTDI FT232 / FT2232
    "10c4:",  # Silicon Labs CP210x
    "1a86:",  # WCH CH340 / CH341 / CH9102
    "067b:",  # Prolific PL2303
    "0483:",  # STMicroelectronics Virtual COM Port
)
PAXINI_ADAPTER_KEYWORDS = (
    "paxini",
    "usbmodem",
    "usbserial",
    "usb serial",
    "usb-serial",
    "usb to uart",
    "ch340",
    "ch341",
    "ch9102",
    "cp210",
    "silicon labs",
    "ftdi",
    "gd32",
    "cdc",
)
IGNORED_PORT_SUBSTRINGS = (
    "bluetooth",
    "bthenum",
    "debug-console",
    "wlan-debug",
    "airpods",
    "communications port",
    "acpi\\pnp0501",
    "active management technology",
    "amt sol",
)
_WIN_COM_RE = re.compile(r"^com(\d+)$", re.IGNORECASE)

DEFAULT_GEN4_RATE_HZ = 91.0
DEFAULT_GEN3_RATE_HZ = 80.0
DEFAULT_SATURATION_THRESHOLD_N = 25.4
DEFAULT_UNLOADED_FORCE_THRESHOLD_N = 0.35
DEFAULT_UNLOADED_TAXEL_LSB = 3

DRIFT_SEVERITY_NONE = "none"
DRIFT_SEVERITY_MINOR = "minor"
DRIFT_SEVERITY_MODERATE = "moderate"
DRIFT_SEVERITY_SEVERE = "severe"
DEFAULT_DRIFT_MINOR_THRESHOLD_N = 0.25
DEFAULT_DRIFT_MODERATE_THRESHOLD_N = 0.80
DEFAULT_DRIFT_SEVERE_THRESHOLD_N = 2.50


def classify_drift_severity(
    drift_n: float,
    *,
    minor_threshold_n: float = DEFAULT_DRIFT_MINOR_THRESHOLD_N,
    moderate_threshold_n: float = DEFAULT_DRIFT_MODERATE_THRESHOLD_N,
    severe_threshold_n: float = DEFAULT_DRIFT_SEVERE_THRESHOLD_N,
) -> str:
    """Classify resting baseline drift magnitude into none / minor / moderate / severe.

    - ``minor`` & ``moderate`` drift are NON-blocking for raw collection (recorded with QC flags).
    - ``severe`` drift (>= ``severe_threshold_n``) remains a BLOCKING protection.
    """
    mag = abs(float(drift_n)) if math.isfinite(float(drift_n)) else float("inf")
    if mag >= float(severe_threshold_n):
        return DRIFT_SEVERITY_SEVERE
    if mag >= float(moderate_threshold_n):
        return DRIFT_SEVERITY_MODERATE
    if mag >= float(minor_threshold_n):
        return DRIFT_SEVERITY_MINOR
    return DRIFT_SEVERITY_NONE


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


@dataclass(frozen=True)
class GloveConfiguration:
    """Resolved tactile glove hardware profile."""

    config_id: str
    generation: int
    n_fingers: int
    n_taxels_per_finger: int
    total_taxels: int
    glove_mode: str
    expected_rate_hz: float
    rate_min_hz: float
    rate_max_hz: float
    baudrate: int = 921600
    sensor_part_code: str = "PXSR-STDDP03E"
    expected_fingers: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_id": self.config_id,
            "generation": int(self.generation),
            "n_fingers": int(self.n_fingers),
            "n_taxels_per_finger": int(self.n_taxels_per_finger),
            "total_taxels": int(self.total_taxels),
            "glove_mode": self.glove_mode,
            "expected_rate_hz": float(self.expected_rate_hz),
            "rate_min_hz": float(self.rate_min_hz),
            "rate_max_hz": float(self.rate_max_hz),
            "baudrate": int(self.baudrate),
            "sensor_part_code": self.sensor_part_code,
            "expected_fingers": list(self.expected_fingers),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GloveConfiguration":
        return cls(
            config_id=str(raw["config_id"]),
            generation=int(raw["generation"]),
            n_fingers=int(raw["n_fingers"]),
            n_taxels_per_finger=int(raw["n_taxels_per_finger"]),
            total_taxels=int(raw["total_taxels"]),
            glove_mode=str(raw["glove_mode"]),
            expected_rate_hz=float(raw["expected_rate_hz"]),
            rate_min_hz=float(raw["rate_min_hz"]),
            rate_max_hz=float(raw["rate_max_hz"]),
            baudrate=int(raw.get("baudrate", 921600)),
            sensor_part_code=str(raw.get("sensor_part_code", "PXSR-STDDP03E")),
            expected_fingers=tuple(str(x) for x in raw.get("expected_fingers", ())),
        )


def resolve_glove_configuration(
    finger_names: Sequence[str],
    point_counts: Mapping[str, int],
    *,
    rate_min_hz: Optional[float] = None,
    rate_max_hz: Optional[float] = None,
) -> GloveConfiguration:
    """Infer GEN4/GEN3 glove configuration from discovered fingertips and taxel counts."""
    names = tuple(finger_names)
    counts = [int(point_counts.get(n, 0)) for n in names if int(point_counts.get(n, 0)) > 0]
    n_fingers = len(names)
    if counts:
        dominant_taxels = int(round(float(np.median(counts))))
    else:
        dominant_taxels = 85

    generation = 4 if dominant_taxels >= 70 else 3
    nominal_hz = DEFAULT_GEN4_RATE_HZ if generation == 4 else DEFAULT_GEN3_RATE_HZ
    part_code = "PXSR-STDDP03E" if generation == 4 else "PXSR-STDDP03G"
    lo_hz = float(rate_min_hz) if rate_min_hz is not None else round(nominal_hz * 0.65, 1)
    hi_hz = float(rate_max_hz) if rate_max_hz is not None else round(nominal_hz * 1.35, 1)

    if n_fingers >= 4:
        mode = f"4finger_{n_fingers * dominant_taxels}" if generation == 4 else "4finger_gen3"
        cfg_id = f"gen{generation}_4finger_{n_fingers * dominant_taxels}"
    elif n_fingers == 3:
        mode = "3finger_degraded"
        cfg_id = f"gen{generation}_3finger_{n_fingers * dominant_taxels}"
    elif n_fingers == 2:
        mode = "2finger_pinch"
        cfg_id = f"gen{generation}_2finger_pinch_{n_fingers * dominant_taxels}"
    elif n_fingers == 1:
        mode = "1finger_degraded"
        cfg_id = f"gen{generation}_1finger_{dominant_taxels}"
    else:
        mode = "unknown"
        cfg_id = f"gen{generation}_unknown"

    return GloveConfiguration(
        config_id=cfg_id,
        generation=generation,
        n_fingers=n_fingers,
        n_taxels_per_finger=dominant_taxels,
        total_taxels=n_fingers * dominant_taxels,
        glove_mode=mode,
        expected_rate_hz=nominal_hz,
        rate_min_hz=lo_hz,
        rate_max_hz=hi_hz,
        baudrate=921600,
        sensor_part_code=part_code,
        expected_fingers=names,
    )


@dataclass(frozen=True)
class SensorHealthStatus:
    """Health report for a single fingertip sensor."""

    finger_name: str
    ok: bool
    issue: str
    peak_fz_n: float
    n_taxels: int
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "finger_name": self.finger_name,
            "ok": bool(self.ok),
            "issue": self.issue,
            "peak_fz_n": float(self.peak_fz_n) if math.isfinite(self.peak_fz_n) else None,
            "n_taxels": int(self.n_taxels),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BoardDiscoveryInfo:
    """Validated discovery snapshot for one PaXini USB board."""

    port: str
    description: str
    hwid: str
    firmware: str
    active_modules: Tuple[str, ...]
    point_counts: Dict[str, int]
    measured_rate_hz: float
    comms_ok: bool
    is_paxini_usb: bool
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "port": self.port,
            "description": self.description,
            "hwid": self.hwid,
            "firmware": self.firmware,
            "active_modules": list(self.active_modules),
            "point_counts": dict(self.point_counts),
            "measured_rate_hz": round(float(self.measured_rate_hz), 2),
            "comms_ok": bool(self.comms_ok),
            "is_paxini_usb": bool(self.is_paxini_usb),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BoardDiscoveryInfo":
        return cls(
            port=str(raw["port"]),
            description=str(raw.get("description", "")),
            hwid=str(raw.get("hwid", "")),
            firmware=str(raw.get("firmware", "")),
            active_modules=tuple(str(m) for m in raw.get("active_modules", ())),
            point_counts={str(k): int(v) for k, v in dict(raw.get("point_counts", {})).items()},
            measured_rate_hz=float(raw.get("measured_rate_hz", 0.0)),
            comms_ok=bool(raw.get("comms_ok", False)),
            is_paxini_usb=bool(raw.get("is_paxini_usb", False)),
            warnings=tuple(str(w) for w in raw.get("warnings", ())),
        )


@dataclass(frozen=True)
class HardwareFrameSample:
    """Immutable raw snapshot from one or more PaXini boards."""

    timestamp_s: float
    forces_n: Dict[str, Tuple[float, float, float]]
    distributed_lsb: Dict[str, List[Tuple[int, int, int]]]
    error_code: int = 0
    faulted_fingers: Tuple[str, ...] = ()
    is_replay: bool = False
    source_provenance: Optional[str] = None
    source_specimen_id: Optional[str] = None


@dataclass(frozen=True)
class HardwareDiscoveryResult:
    """Result of automatic glove discovery and launch-time validation."""

    connected: bool
    boards: Tuple[BoardDiscoveryInfo, ...]
    ports: Tuple[str, ...]
    available_fingers: Tuple[str, ...]
    missing_fingers: Tuple[str, ...]
    malfunctioning_fingers: Tuple[SensorHealthStatus, ...]
    config: Optional[GloveConfiguration]
    measured_rate_hz: float
    rate_within_bounds: bool
    prompt_key: str
    prompt_text: str
    issues: Tuple[str, ...] = ()
    discovered_at_utc: str = field(default_factory=_utc_now_iso)

    @property
    def healthy(self) -> bool:
        return (
            self.connected
            and self.config is not None
            and len(self.missing_fingers) == 0
            and len(self.malfunctioning_fingers) == 0
            and self.rate_within_bounds
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "connected": bool(self.connected),
            "boards": [b.to_dict() for b in self.boards],
            "ports": list(self.ports),
            "available_fingers": list(self.available_fingers),
            "missing_fingers": list(self.missing_fingers),
            "malfunctioning_fingers": [m.to_dict() for m in self.malfunctioning_fingers],
            "config": self.config.to_dict() if self.config is not None else None,
            "measured_rate_hz": round(float(self.measured_rate_hz), 2),
            "rate_within_bounds": bool(self.rate_within_bounds),
            "prompt_key": self.prompt_key,
            "prompt_text": self.prompt_text,
            "issues": list(self.issues),
            "discovered_at_utc": self.discovered_at_utc,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HardwareDiscoveryResult":
        cfg_raw = raw.get("config")
        malf = tuple(
            SensorHealthStatus(
                finger_name=str(m["finger_name"]),
                ok=bool(m.get("ok", False)),
                issue=str(m.get("issue", "unknown")),
                peak_fz_n=float(m["peak_fz_n"]) if m.get("peak_fz_n") is not None else float("nan"),
                n_taxels=int(m.get("n_taxels", 0)),
                detail=str(m.get("detail", "")),
            )
            for m in raw.get("malfunctioning_fingers", ())
        )
        return cls(
            connected=bool(raw.get("connected", False)),
            boards=tuple(BoardDiscoveryInfo.from_dict(b) for b in raw.get("boards", ())),
            ports=tuple(str(p) for p in raw.get("ports", ())),
            available_fingers=tuple(str(f) for f in raw.get("available_fingers", ())),
            missing_fingers=tuple(str(f) for f in raw.get("missing_fingers", ())),
            malfunctioning_fingers=malf,
            config=GloveConfiguration.from_dict(cfg_raw) if isinstance(cfg_raw, Mapping) else None,
            measured_rate_hz=float(raw.get("measured_rate_hz", 0.0)),
            rate_within_bounds=bool(raw.get("rate_within_bounds", False)),
            prompt_key=str(raw.get("prompt_key", "connect_glove")),
            prompt_text=str(raw.get("prompt_text", get_prompt("connect_glove"))),
            issues=tuple(str(i) for i in raw.get("issues", ())),
            discovered_at_utc=str(raw.get("discovered_at_utc", _utc_now_iso())),
        )


# ---------------------------------------------------------------------------
# Sensor Health & Validation Helpers
# ---------------------------------------------------------------------------


def evaluate_frame_sensor_health(
    frame: HardwareFrameSample,
    *,
    expected_fingers: Optional[Sequence[str]] = None,
    expected_taxels: Optional[int] = None,
    saturation_threshold_n: float = DEFAULT_SATURATION_THRESHOLD_N,
) -> Dict[str, SensorHealthStatus]:
    """Inspect a single raw frame for missing, NaN, saturated, or malformed fingertips."""
    faulted_set = set(frame.faulted_fingers)
    fingers_to_check: List[str] = []
    if expected_fingers:
        fingers_to_check.extend(expected_fingers)
    for name in frame.forces_n:
        if name not in fingers_to_check:
            fingers_to_check.append(name)
    for name in frame.faulted_fingers:
        if name not in fingers_to_check:
            fingers_to_check.append(name)

    results: Dict[str, SensorHealthStatus] = {}
    for name in fingers_to_check:
        if name in faulted_set:
            pts = frame.distributed_lsb.get(name, [])
            fz_val = float(frame.forces_n[name][2]) if name in frame.forces_n else 0.0
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="saturated",
                peak_fz_n=fz_val,
                n_taxels=len(pts),
                detail=f"{name} saturation-masked by board worker (loose/pinched FPC cable)",
            )
            continue

        if name not in frame.forces_n:
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="missing",
                peak_fz_n=0.0,
                n_taxels=0,
                detail=f"{name} missing from frame",
            )
            continue

        fx, fy, fz = frame.forces_n[name]
        pts = frame.distributed_lsb.get(name, [])
        n_pts = len(pts)

        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="nan_or_inf",
                peak_fz_n=float("nan"),
                n_taxels=n_pts,
                detail=f"{name} reported non-finite force ({fx}, {fy}, {fz})",
            )
            continue

        if any(
            not (math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(p[2]))
            for p in pts
        ):
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="nan_or_inf",
                peak_fz_n=float(fz),
                n_taxels=n_pts,
                detail=f"{name} reported non-finite taxel value",
            )
            continue

        if abs(fz) >= saturation_threshold_n or abs(fx) >= saturation_threshold_n or abs(fy) >= saturation_threshold_n:
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="saturated",
                peak_fz_n=float(fz),
                n_taxels=n_pts,
                detail=f"{name} pegged at saturation ({fz:.2f} N >= {saturation_threshold_n:.1f} N)",
            )
            continue

        if n_pts == 0:
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="zero_stuck",
                peak_fz_n=float(fz),
                n_taxels=0,
                detail=f"{name} returned 0 taxels",
            )
            continue

        if expected_taxels is not None and n_pts != expected_taxels:
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="wrong_taxel_count",
                peak_fz_n=float(fz),
                n_taxels=n_pts,
                detail=f"{name} returned {n_pts} taxels (expected {expected_taxels})",
            )
            continue

        # Detect all-max-LSB stuck taxels (e.g. 255 across the whole array)
        z_vals = [int(p[2]) for p in pts]
        if n_pts >= 10 and all(v >= 250 for v in z_vals):
            results[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="saturated",
                peak_fz_n=float(fz),
                n_taxels=n_pts,
                detail=f"{name} taxel array stuck at full-scale LSB (>=250)",
            )
            continue

        results[name] = SensorHealthStatus(
            finger_name=name,
            ok=True,
            issue="ok",
            peak_fz_n=float(fz),
            n_taxels=n_pts,
            detail="OK",
        )
    return results


def detect_zero_stuck_sensors(
    frames: Sequence[HardwareFrameSample],
    *,
    expected_fingers: Optional[Sequence[str]] = None,
    active_peer_threshold_n: float = 0.8,
) -> Dict[str, SensorHealthStatus]:
    """Detect sensors stuck at exact zero while peer fingertips experience active load.

    During an active multi-finger pinch or check sequence, a dead/unplugged FPC channel
    often reads exact ``(0, 0, 0)`` across every frame and every taxel even while
    peer fingertips record normal pinch forces.
    """
    if not frames:
        return {}
    fingers = list(expected_fingers) if expected_fingers else sorted(
        {name for fr in frames for name in fr.forces_n}
    )
    peak_by_finger: Dict[str, float] = {}
    all_zero_by_finger: Dict[str, bool] = {}
    taxel_len_by_finger: Dict[str, int] = {}

    for name in fingers:
        fzs: List[float] = []
        any_nonzero = False
        n_tax = 0
        for fr in frames:
            if name not in fr.forces_n:
                continue
            fx, fy, fz = fr.forces_n[name]
            fzs.append(abs(fz))
            if abs(fx) > 1e-6 or abs(fy) > 1e-6 or abs(fz) > 1e-6:
                any_nonzero = True
            pts = fr.distributed_lsb.get(name, [])
            n_tax = max(n_tax, len(pts))
            if any(p[0] != 0 or p[1] != 0 or p[2] != 0 for p in pts):
                any_nonzero = True
        peak_by_finger[name] = max(fzs) if fzs else 0.0
        all_zero_by_finger[name] = not any_nonzero
        taxel_len_by_finger[name] = n_tax

    any_peer_loaded = any(pk >= active_peer_threshold_n for pk in peak_by_finger.values())
    out: Dict[str, SensorHealthStatus] = {}
    for name in fingers:
        if any_peer_loaded and all_zero_by_finger[name]:
            out[name] = SensorHealthStatus(
                finger_name=name,
                ok=False,
                issue="zero_stuck",
                peak_fz_n=0.0,
                n_taxels=taxel_len_by_finger[name],
                detail=f"{name} remained exact zero across {len(frames)} active frames while peers recorded force",
            )
        else:
            out[name] = SensorHealthStatus(
                finger_name=name,
                ok=True,
                issue="ok",
                peak_fz_n=peak_by_finger[name],
                n_taxels=taxel_len_by_finger[name],
                detail="OK",
            )
    return out


# ---------------------------------------------------------------------------
# Auto-Discovery & Launch Validation
# ---------------------------------------------------------------------------


def _port_sort_key(item: Tuple[PortInfo, bool]) -> Tuple[int, int, str, int]:
    """Order confirmed PaXini adapters first, then known USB-serial VIDs, then natural COM/path order."""
    port_info, confirmed = item
    hwid_l = port_info.hwid.lower()
    known_vid = any(vid in hwid_l for vid in KNOWN_USB_SERIAL_VIDS)
    m = _WIN_COM_RE.match(port_info.device.strip())
    if m:
        return (0 if confirmed else 1, 0 if known_vid else 1, "com", int(m.group(1)))
    return (0 if confirmed else 1, 0 if known_vid else 1, port_info.device.lower(), 0)


def _is_candidate_paxini_port(port_info: PortInfo) -> Tuple[bool, bool]:
    """Return ``(is_candidate, is_confirmed_paxini_usb)`` for a serial port (macOS, Linux, Windows)."""
    dev_l = port_info.device.strip().lower()
    desc_l = port_info.description.lower()
    hwid_l = port_info.hwid.lower()

    if any(bad in dev_l or bad in desc_l or bad in hwid_l for bad in IGNORED_PORT_SUBSTRINGS):
        return False, False

    is_paxini_vid = PAXINI_USB_VID_PID.lower() in hwid_l or "paxini" in desc_l
    if is_paxini_vid:
        return True, True

    vid_match = any(vid in hwid_l for vid in KNOWN_USB_SERIAL_VIDS) or "usb vid:pid=" in hwid_l
    kw_match = any(kw in desc_l or kw in hwid_l for kw in PAXINI_ADAPTER_KEYWORDS)
    if vid_match or kw_match:
        return True, False

    posix_usb_match = (
        dev_l.startswith("/dev/cu.usbmodem")
        or dev_l.startswith("/dev/cu.usbserial")
        or dev_l.startswith("/dev/ttyacm")
        or dev_l.startswith("/dev/ttyusb")
    )
    if posix_usb_match:
        return True, False

    # Windows COM* port without ignored ACPI/PCI/Bluetooth markers: allow USB/unknown COM ports
    # (skip legacy PCI/ACPI motherboard UARTs that lack any USB descriptor).
    if _WIN_COM_RE.match(dev_l):
        if hwid_l.startswith(("acpi\\", "pci\\", "pnp\\")):
            return False, False
        return True, False

    return False, False


def discover_candidate_ports(
    *,
    port_lister: Optional[Callable[[], Sequence[PortInfo]]] = None,
) -> List[Tuple[PortInfo, bool]]:
    """Discover candidate PaXini USB-serial ports ordered with confirmed adapters first."""
    raw_ports: List[PortInfo] = []
    if port_lister is not None:
        raw_ports = list(port_lister())
    else:
        try:
            raw_ports = list(list_ports())
        except Exception:
            if sys.platform == "win32":
                raw_ports = []
            else:
                raw_ports = [
                    PortInfo(device=p, description="USB Serial", hwid="")
                    for p in sorted(
                        set(
                            glob.glob("/dev/cu.usbmodem*")
                            + glob.glob("/dev/cu.usbserial*")
                            + glob.glob("/dev/ttyACM*")
                            + glob.glob("/dev/ttyUSB*")
                        )
                    )
                ]

    candidates: List[Tuple[PortInfo, bool]] = []
    seen_devs: set[str] = set()
    for p in raw_ports:
        norm_dev = p.device.strip().upper() if _WIN_COM_RE.match(p.device.strip()) else p.device
        if norm_dev in seen_devs:
            continue
        ok, confirmed = _is_candidate_paxini_port(p)
        if ok:
            seen_devs.add(norm_dev)
            candidates.append((p, confirmed))

    candidates.sort(key=_port_sort_key)
    return candidates


def _default_probe_paxini_board(
    port_info: PortInfo,
    *,
    is_paxini_usb: bool,
    baudrate: int = 921600,
    probe_duration_s: float = 0.30,
) -> Tuple[BoardDiscoveryInfo, List[HardwareFrameSample]]:
    """Probe one physical PaXini High-Speed board through the canonical resilient gateway."""
    from paxini_sdk import HighSpeedHandBoard, registers

    frames: List[HardwareFrameSample] = []
    warnings: List[str] = []
    with HighSpeedHandBoard(port_info.device, baudrate=baudrate) as board:
        firmware, auto_cfg = read_high_speed_board_info(board, calibrate=False)
        active_ids = list(getattr(auto_cfg, "active_modules", ()) or ())
        modules = tuple(registers.MODULE_NAMES[m] for m in active_ids)
        point_counts = {
            registers.MODULE_NAMES[m]: int(auto_cfg.point_counts.get(m, 0))
            for m in active_ids
        }
        if not modules:
            warnings.append(f"Board on {port_info.device} reported zero active fingertip modules.")

        t_start = time.monotonic()
        for raw_frame in stream_auto_push_resilient(
            board, config=auto_cfg, duration=probe_duration_s
        ):
            t_rel = time.monotonic() - t_start
            frames.append(
                HardwareFrameSample(
                    timestamp_s=t_rel,
                    forces_n={
                        k: (float(v[0]), float(v[1]), float(v[2]))
                        for k, v in dict(raw_frame.resultant_forces_newtons).items()
                    },
                    distributed_lsb={
                        k: [(int(p[0]), int(p[1]), int(p[2])) for p in pts]
                        for k, pts in dict(raw_frame.distributed_forces).items()
                    },
                    error_code=int(getattr(raw_frame, "error_code", 0) or 0),
                )
            )
            if len(frames) >= 40:
                break

    rate_hz = 0.0
    if len(frames) >= 2:
        dt = frames[-1].timestamp_s - frames[0].timestamp_s
        if dt > 1e-4:
            rate_hz = (len(frames) - 1) / dt

    info = BoardDiscoveryInfo(
        port=port_info.device,
        description=port_info.description,
        hwid=port_info.hwid,
        firmware=str(firmware),
        active_modules=modules,
        point_counts=point_counts,
        measured_rate_hz=rate_hz,
        comms_ok=bool(modules),
        is_paxini_usb=is_paxini_usb,
        warnings=tuple(warnings),
    )
    return info, frames


class HardwareAutoDetector:
    """Automatic PaXini glove discovery, validation, and configuration resolver."""

    def __init__(
        self,
        *,
        baudrate: int = 921600,
        probe_duration_s: float = 0.30,
        rate_min_hz: Optional[float] = None,
        rate_max_hz: Optional[float] = None,
        expected_fingers: Optional[Sequence[str]] = None,
        saturation_threshold_n: float = DEFAULT_SATURATION_THRESHOLD_N,
        port_lister: Optional[Callable[[], Sequence[PortInfo]]] = None,
        board_prober: Optional[
            Callable[..., Tuple[BoardDiscoveryInfo, List[HardwareFrameSample]]]
        ] = None,
    ) -> None:
        self.baudrate = int(baudrate)
        self.probe_duration_s = float(probe_duration_s)
        self.rate_min_hz = rate_min_hz
        self.rate_max_hz = rate_max_hz
        self.expected_fingers = tuple(expected_fingers) if expected_fingers else None
        self.saturation_threshold_n = float(saturation_threshold_n)
        self._port_lister = port_lister
        self._board_prober = board_prober or _default_probe_paxini_board

    def discover(
        self,
        *,
        expected_fingers: Optional[Sequence[str]] = None,
        prompt_overrides: Optional[Mapping[str, str]] = None,
    ) -> HardwareDiscoveryResult:
        """Auto-detect connected PaXini boards, validate comms/rate/sensors, and resolve config."""
        target_expected = (
            tuple(expected_fingers)
            if expected_fingers is not None
            else self.expected_fingers
        )
        candidates = discover_candidate_ports(port_lister=self._port_lister)
        if not candidates:
            return HardwareDiscoveryResult(
                connected=False,
                boards=(),
                ports=(),
                available_fingers=(),
                missing_fingers=target_expected or (),
                malfunctioning_fingers=(),
                config=None,
                measured_rate_hz=0.0,
                rate_within_bounds=False,
                prompt_key="connect_glove",
                prompt_text=get_prompt("connect_glove", overrides=prompt_overrides),
                issues=("No PaXini USB-serial adapter detected.",),
            )

        boards: List[BoardDiscoveryInfo] = []
        probed_frames_by_board: List[Tuple[BoardDiscoveryInfo, List[HardwareFrameSample]]] = []
        issues: List[str] = []

        for port_info, is_paxini in candidates:
            try:
                info, frames = self._board_prober(
                    port_info,
                    is_paxini_usb=is_paxini,
                    baudrate=self.baudrate,
                    probe_duration_s=self.probe_duration_s,
                )
                if info.comms_ok:
                    boards.append(info)
                    probed_frames_by_board.append((info, frames))
                else:
                    issues.append(
                        f"Port {port_info.device} failed PaXini comms check: "
                        + ("; ".join(info.warnings) if info.warnings else "no active modules")
                    )
            except Exception as exc:
                issues.append(f"Port {port_info.device} probe failed: {exc}")

        if not boards:
            return HardwareDiscoveryResult(
                connected=False,
                boards=(),
                ports=(),
                available_fingers=(),
                missing_fingers=target_expected or (),
                malfunctioning_fingers=(),
                config=None,
                measured_rate_hz=0.0,
                rate_within_bounds=False,
                prompt_key="connect_glove",
                prompt_text=get_prompt("connect_glove", overrides=prompt_overrides),
                issues=tuple(issues) or ("No responsive PaXini glove board found.",),
            )

        # Disambiguate duplicate module names across 2-board (4-finger) setups
        raw_name_counts: Dict[str, int] = {}
        for b in boards:
            for m in b.active_modules:
                raw_name_counts[m] = raw_name_counts.get(m, 0) + 1

        available_fingers: List[str] = []
        point_counts: Dict[str, int] = {}
        malfunctioning: List[SensorHealthStatus] = []

        for b_idx, (b_info, b_frames) in enumerate(probed_frames_by_board):
            for m in b_info.active_modules:
                display = f"B{b_idx + 1}-{m}" if raw_name_counts[m] > 1 else m
                available_fingers.append(display)
                point_counts[display] = int(b_info.point_counts.get(m, 0))

            if b_frames:
                expected_tax = (
                    int(round(float(np.median(list(b_info.point_counts.values())))))
                    if b_info.point_counts
                    else None
                )
                last_health = evaluate_frame_sensor_health(
                    b_frames[-1],
                    expected_fingers=b_info.active_modules,
                    expected_taxels=expected_tax,
                    saturation_threshold_n=self.saturation_threshold_n,
                )
                for m, status in last_health.items():
                    if not status.ok:
                        display = f"B{b_idx + 1}-{m}" if raw_name_counts.get(m, 0) > 1 else m
                        malfunctioning.append(
                            SensorHealthStatus(
                                finger_name=display,
                                ok=False,
                                issue=status.issue,
                                peak_fz_n=status.peak_fz_n,
                                n_taxels=status.n_taxels,
                                detail=status.detail,
                            )
                        )
                        issues.append(status.detail)

        config = resolve_glove_configuration(
            available_fingers,
            point_counts,
            rate_min_hz=self.rate_min_hz,
            rate_max_hz=self.rate_max_hz,
        )

        # Missing fingers relative to expected fingers (if known)
        missing_fingers: Tuple[str, ...] = ()
        if target_expected:
            avail_set = set(available_fingers)
            missing_fingers = tuple(f for f in target_expected if f not in avail_set)
            if missing_fingers:
                issues.append(f"Missing expected fingertip(s): {', '.join(missing_fingers)}")

        rates = [b.measured_rate_hz for b in boards if b.measured_rate_hz > 0.0]
        measured_rate_hz = float(min(rates)) if rates else 0.0
        rate_ok = bool(rates) and all(
            config.rate_min_hz <= r <= config.rate_max_hz for r in rates
        )
        if not rate_ok:
            issues.append(
                f"Measured sampling rate {measured_rate_hz:.1f} Hz outside tolerance "
                f"[{config.rate_min_hz:.1f}, {config.rate_max_hz:.1f}] Hz"
            )

        if missing_fingers:
            prompt_key = "missing_finger"
        elif malfunctioning:
            prompt_key = "sensor_fault_check"
        elif not rate_ok:
            prompt_key = "sampling_rate_warning"
        else:
            prompt_key = "glove_connected"

        return HardwareDiscoveryResult(
            connected=True,
            boards=tuple(boards),
            ports=tuple(b.port for b in boards),
            available_fingers=tuple(available_fingers),
            missing_fingers=missing_fingers,
            malfunctioning_fingers=tuple(malfunctioning),
            config=config,
            measured_rate_hz=measured_rate_hz,
            rate_within_bounds=rate_ok,
            prompt_key=prompt_key,
            prompt_text=get_prompt(prompt_key, overrides=prompt_overrides),
            issues=tuple(issues),
        )


# ---------------------------------------------------------------------------
# Guided Calibration State Machine & Safe Calibration Manager
# ---------------------------------------------------------------------------


class CalibrationState(str, Enum):
    """Worker-facing guided hardware & calibration state machine states."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    CALIBRATING = "calibrating"
    CALIBRATED = "calibrated"
    READY_TO_PINCH = "ready_to_pinch"
    RELEASE_BREAD = "release_bread"
    SAMPLE_RECORDED = "sample_recorded"
    ERROR_RETRY = "error_retry"


STATE_DEFAULT_PROMPT_KEY: Dict[CalibrationState, str] = {
    CalibrationState.DISCONNECTED: "connect_glove",
    CalibrationState.CONNECTED: "glove_connected",
    CalibrationState.CALIBRATING: "hold_hand_open",
    CalibrationState.CALIBRATED: "calibration_complete",
    CalibrationState.READY_TO_PINCH: "pinch_bread",
    CalibrationState.RELEASE_BREAD: "release_bread",
    CalibrationState.SAMPLE_RECORDED: "sample_recorded",
    CalibrationState.ERROR_RETRY: "try_again",
}


@dataclass
class CalibrationMetadata:
    """Full auditable calibration metadata (never overwrites raw sensor streams)."""

    calibration_id: str
    calibrated_at_utc: str
    glove_config_id: str
    ports: Tuple[str, ...]
    fingers: Tuple[str, ...]
    n_samples: int
    duration_s: float
    baseline_forces_n: Dict[str, Tuple[float, float, float]]
    baseline_taxels_lsb: Dict[str, List[Tuple[int, int, int]]]
    resting_fz_std_n: Dict[str, float]
    resting_fz_ptp_n: Dict[str, float]
    sensor_health: Dict[str, Dict[str, Any]]
    drift_flags: Dict[str, bool] = field(default_factory=dict)
    drift_max_n: Dict[str, float] = field(default_factory=dict)
    is_valid: bool = True
    invalid_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "calibrated_at_utc": self.calibrated_at_utc,
            "glove_config_id": self.glove_config_id,
            "ports": list(self.ports),
            "fingers": list(self.fingers),
            "n_samples": int(self.n_samples),
            "duration_s": round(float(self.duration_s), 4),
            "baseline_forces_n": {
                k: [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
                for k, v in self.baseline_forces_n.items()
            },
            "baseline_taxels_lsb": {
                k: [[int(p[0]), int(p[1]), int(p[2])] for p in pts]
                for k, pts in self.baseline_taxels_lsb.items()
            },
            "resting_fz_std_n": {k: round(float(v), 5) for k, v in self.resting_fz_std_n.items()},
            "resting_fz_ptp_n": {k: round(float(v), 5) for k, v in self.resting_fz_ptp_n.items()},
            "sensor_health": dict(self.sensor_health),
            "drift_flags": {k: bool(v) for k, v in self.drift_flags.items()},
            "drift_max_n": {k: round(float(v), 4) for k, v in self.drift_max_n.items()},
            "is_valid": bool(self.is_valid),
            "invalid_reason": self.invalid_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CalibrationMetadata":
        return cls(
            calibration_id=str(raw["calibration_id"]),
            calibrated_at_utc=str(raw["calibrated_at_utc"]),
            glove_config_id=str(raw.get("glove_config_id", "")),
            ports=tuple(str(p) for p in raw.get("ports", ())),
            fingers=tuple(str(f) for f in raw.get("fingers", ())),
            n_samples=int(raw.get("n_samples", 0)),
            duration_s=float(raw.get("duration_s", 0.0)),
            baseline_forces_n={
                str(k): (float(v[0]), float(v[1]), float(v[2]))
                for k, v in dict(raw.get("baseline_forces_n", {})).items()
            },
            baseline_taxels_lsb={
                str(k): [(int(p[0]), int(p[1]), int(p[2])) for p in pts]
                for k, pts in dict(raw.get("baseline_taxels_lsb", {})).items()
            },
            resting_fz_std_n={
                str(k): float(v) for k, v in dict(raw.get("resting_fz_std_n", {})).items()
            },
            resting_fz_ptp_n={
                str(k): float(v) for k, v in dict(raw.get("resting_fz_ptp_n", {})).items()
            },
            sensor_health=dict(raw.get("sensor_health", {})),
            drift_flags={str(k): bool(v) for k, v in dict(raw.get("drift_flags", {})).items()},
            drift_max_n={str(k): float(v) for k, v in dict(raw.get("drift_max_n", {})).items()},
            is_valid=bool(raw.get("is_valid", True)),
            invalid_reason=str(raw.get("invalid_reason", "")),
        )


@dataclass(frozen=True)
class CalibratedReading:
    """Calibration output preserving immutable original raw readings and metadata."""

    timestamp_s: float
    raw_forces_n: Dict[str, Tuple[float, float, float]]
    raw_distributed_lsb: Dict[str, Tuple[Tuple[int, int, int], ...]]
    calibrated_forces_n: Dict[str, Tuple[float, float, float]]
    calibrated_distributed_lsb: Dict[str, List[Tuple[int, int, int]]]
    calibration_id: Optional[str]
    drift_detected: bool
    drift_fingers: Tuple[str, ...]
    sensor_health: Dict[str, SensorHealthStatus]
    recalibration_recommended: bool = False
    guidance_prompt_key: Optional[str] = None
    drift_severity: str = DRIFT_SEVERITY_NONE
    drift_max_n: float = 0.0
    severe_drift_detected: bool = False


@dataclass(frozen=True)
class CalibrationStepOutcome:
    """Structured result emitted by each transition of the guided calibration state machine."""

    state: CalibrationState
    prompt_key: str
    prompt_text: str
    accepted: bool = True
    refused_under_pressure: bool = False
    completed: bool = False
    reason: str = ""
    guidance_key: Optional[str] = None
    guidance_text: str = ""
    calibration: Optional[CalibrationMetadata] = None


class SafeCalibrationManager:
    """Guided calibration state machine with strict safety & drift invariants.

    HARD INVARIANT:
      Calibration/recalibration is **explicitly refused** whenever any fingertip
      experiences contact or normal force exceeding ``unloaded_force_threshold_n``.
      The manager never silently overwrites baselines while pressure is applied.
    """

    def __init__(
        self,
        *,
        expected_fingers: Optional[Sequence[str]] = None,
        glove_config_id: str = "",
        ports: Sequence[str] = (),
        unloaded_force_threshold_n: float = DEFAULT_UNLOADED_FORCE_THRESHOLD_N,
        unloaded_taxel_lsb: int = DEFAULT_UNLOADED_TAXEL_LSB,
        min_samples: int = 15,
        min_duration_s: float = 1.0,
        max_fz_ptp_n: float = 0.25,
        max_fz_std_n: float = 0.08,
        max_shear_ptp_n: float = 0.35,
        saturation_threshold_n: float = DEFAULT_SATURATION_THRESHOLD_N,
        drift_threshold_n: float = DEFAULT_DRIFT_MINOR_THRESHOLD_N,
        moderate_drift_threshold_n: float = DEFAULT_DRIFT_MODERATE_THRESHOLD_N,
        severe_drift_threshold_n: float = DEFAULT_DRIFT_SEVERE_THRESHOLD_N,
        drift_window_samples: int = 15,
        drift_steady_delta_n: float = 0.05,
        prompt_overrides: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.expected_fingers: Tuple[str, ...] = tuple(expected_fingers or ())
        self.glove_config_id = str(glove_config_id)
        self.ports: Tuple[str, ...] = tuple(ports)
        self.unloaded_force_threshold_n = float(unloaded_force_threshold_n)
        self.unloaded_taxel_lsb = int(unloaded_taxel_lsb)
        self.min_samples = max(3, int(min_samples))
        self.min_duration_s = max(0.05, float(min_duration_s))
        self.max_fz_ptp_n = float(max_fz_ptp_n)
        self.max_fz_std_n = float(max_fz_std_n)
        self.max_shear_ptp_n = float(max_shear_ptp_n)
        self.saturation_threshold_n = float(saturation_threshold_n)
        self.drift_threshold_n = float(drift_threshold_n)
        self.moderate_drift_threshold_n = max(self.drift_threshold_n, float(moderate_drift_threshold_n))
        self.severe_drift_threshold_n = max(self.moderate_drift_threshold_n, float(severe_drift_threshold_n))
        self.drift_window_samples = max(3, int(drift_window_samples))
        self.drift_steady_delta_n = float(drift_steady_delta_n)
        self._prompt_overrides = dict(prompt_overrides or {})

        self.state: CalibrationState = CalibrationState.DISCONNECTED
        self.active_calibration: Optional[CalibrationMetadata] = None
        self._tare = SoftwareTare()
        self._cal_buffer: List[HardwareFrameSample] = []
        self._drift_steady_streak: Dict[str, int] = {}
        self._drift_clear_streak: Dict[str, int] = {}
        self._drift_window_fz: Dict[str, List[float]] = {}
        self._last_raw_fz: Dict[str, float] = {}
        self._drift_flags: Dict[str, bool] = {}
        self._drift_max_n: Dict[str, float] = {}
        self._drift_current_n: Dict[str, float] = {}

    def prompt(self, key: str) -> str:
        return get_prompt(key, overrides=self._prompt_overrides)

    def set_prompt_overrides(self, overrides: Optional[Mapping[str, str]]) -> None:
        """Swap localised prompt text at runtime (e.g. Worker Mode language switch en/zh/ms)."""
        self._prompt_overrides = dict(overrides or {})

    @property
    def current_prompt_key(self) -> str:
        return STATE_DEFAULT_PROMPT_KEY[self.state]

    @property
    def current_prompt(self) -> str:
        return self.prompt(self.current_prompt_key)

    def _has_load_pressure(self, frame: HardwareFrameSample) -> Tuple[bool, List[str]]:
        """Check whether ANY fingertip currently has pressure/contact applied."""
        loaded_fingers: List[str] = []
        for name, (fx, fy, fz) in frame.forces_n.items():
            pts = frame.distributed_lsb.get(name, [])
            contact = is_fingertip_contact(
                float(fz),
                pts,
                threshold_n=self.unloaded_force_threshold_n,
                threshold_lsb=self.unloaded_taxel_lsb,
                holding=False,
                relaxed=True,
            )
            # Also check raw unloaded force ceiling directly so even low-LSB pre-load
            # (e.g. resting hand on bread) is caught and never silently tared away.
            if contact or abs(float(fz)) > self.unloaded_force_threshold_n:
                loaded_fingers.append(name)
        return bool(loaded_fingers), loaded_fingers

    def can_recalibrate(self, frame: HardwareFrameSample) -> Tuple[bool, str, str]:
        """Return ``(allowed, reason, guidance_prompt_key)`` for starting recalibration."""
        under_load, loaded = self._has_load_pressure(frame)
        if under_load:
            return (
                False,
                f"Refused recalibration under pressure on {', '.join(loaded)}",
                "pressure_detected_release",
            )
        health = evaluate_frame_sensor_health(
            frame,
            expected_fingers=self.expected_fingers or None,
            saturation_threshold_n=self.saturation_threshold_n,
        )
        missing = [k for k, v in health.items() if v.issue == "missing"]
        if missing:
            return (
                False,
                f"Missing fingertip sensor(s): {', '.join(missing)}",
                "missing_finger",
            )
        bad = [v for v in health.values() if not v.ok]
        if bad:
            return (
                False,
                "; ".join(b.detail for b in bad),
                "sensor_fault_check",
            )
        return True, "OK", "hold_hand_open"

    # ---- State Machine Transitions -----------------------------------------

    def on_disconnected(self) -> CalibrationStepOutcome:
        self._cal_buffer.clear()
        self.state = CalibrationState.DISCONNECTED
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="connect_glove",
            prompt_text=self.prompt("connect_glove"),
            accepted=True,
            reason="Glove disconnected",
        )

    def on_connected(
        self,
        *,
        fingers: Sequence[str],
        glove_config_id: str = "",
        ports: Sequence[str] = (),
    ) -> CalibrationStepOutcome:
        self.expected_fingers = tuple(fingers)
        if glove_config_id:
            self.glove_config_id = glove_config_id
        if ports:
            self.ports = tuple(ports)
        self._cal_buffer.clear()
        self.state = CalibrationState.CONNECTED
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="glove_connected",
            prompt_text=self.prompt("glove_connected"),
            accepted=True,
            reason=f"Connected {len(self.expected_fingers)} fingertips",
        )

    def start_calibration(
        self,
        current_frame: Optional[HardwareFrameSample] = None,
    ) -> CalibrationStepOutcome:
        """Begin open-hand calibration; REFUSES immediately if pressure is present."""
        if self.state == CalibrationState.DISCONNECTED:
            return CalibrationStepOutcome(
                state=CalibrationState.DISCONNECTED,
                prompt_key="connect_glove",
                prompt_text=self.prompt("connect_glove"),
                accepted=False,
                reason="Cannot calibrate while glove is disconnected",
            )

        if current_frame is not None:
            allowed, reason, guidance_key = self.can_recalibrate(current_frame)
            if not allowed:
                refused_pressure = guidance_key == "pressure_detected_release"
                self._cal_buffer.clear()
                self.state = (
                    CalibrationState.RELEASE_BREAD
                    if refused_pressure
                    else CalibrationState.ERROR_RETRY
                )
                primary_key = "release_bread" if refused_pressure else "try_again"
                return CalibrationStepOutcome(
                    state=self.state,
                    prompt_key=primary_key,
                    prompt_text=self.prompt(primary_key),
                    accepted=False,
                    refused_under_pressure=refused_pressure,
                    completed=False,
                    reason=reason,
                    guidance_key=guidance_key,
                    guidance_text=self.prompt(guidance_key),
                    calibration=self.active_calibration,
                )

        self._cal_buffer.clear()
        self.state = CalibrationState.CALIBRATING
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="hold_hand_open",
            prompt_text=self.prompt("hold_hand_open"),
            accepted=True,
            reason="Collecting open-hand calibration samples",
        )

    def feed_calibration_sample(self, frame: HardwareFrameSample) -> CalibrationStepOutcome:
        """Ingest one raw frame during open-hand calibration and validate safety/stability."""
        if self.state != CalibrationState.CALIBRATING:
            return CalibrationStepOutcome(
                state=self.state,
                prompt_key=self.current_prompt_key,
                prompt_text=self.current_prompt,
                accepted=False,
                reason=f"Not in CALIBRATING state (current={self.state.value})",
                calibration=self.active_calibration,
            )

        # 1. Check sensor health & missing fingers first
        health = evaluate_frame_sensor_health(
            frame,
            expected_fingers=self.expected_fingers or None,
            saturation_threshold_n=self.saturation_threshold_n,
        )
        missing = [k for k, v in health.items() if v.issue == "missing"]
        if missing:
            self._cal_buffer.clear()
            self.state = CalibrationState.ERROR_RETRY
            return CalibrationStepOutcome(
                state=self.state,
                prompt_key="try_again",
                prompt_text=self.prompt("try_again"),
                accepted=False,
                reason=f"Missing fingertip(s) during calibration: {', '.join(missing)}",
                guidance_key="missing_finger",
                guidance_text=self.prompt("missing_finger"),
                calibration=self.active_calibration,
            )

        bad_sensors = [v for v in health.values() if not v.ok]
        if bad_sensors:
            self._cal_buffer.clear()
            self.state = CalibrationState.ERROR_RETRY
            return CalibrationStepOutcome(
                state=self.state,
                prompt_key="try_again",
                prompt_text=self.prompt("try_again"),
                accepted=False,
                reason="; ".join(s.detail for s in bad_sensors),
                guidance_key="sensor_fault_check",
                guidance_text=self.prompt("sensor_fault_check"),
                calibration=self.active_calibration,
            )

        # 2. HARD INVARIANT: refuse immediately if pressure/contact is applied!
        under_load, loaded = self._has_load_pressure(frame)
        if under_load:
            self._cal_buffer.clear()
            self.state = CalibrationState.RELEASE_BREAD
            return CalibrationStepOutcome(
                state=self.state,
                prompt_key="release_bread",
                prompt_text=self.prompt("release_bread"),
                accepted=False,
                refused_under_pressure=True,
                reason=f"Calibration aborted: pressure detected on {', '.join(loaded)}",
                guidance_key="pressure_detected_release",
                guidance_text=self.prompt("pressure_detected_release"),
                calibration=self.active_calibration,
            )

        self._cal_buffer.append(frame)
        elapsed_s = self._cal_buffer[-1].timestamp_s - self._cal_buffer[0].timestamp_s
        if len(self._cal_buffer) < self.min_samples or elapsed_s < self.min_duration_s:
            return CalibrationStepOutcome(
                state=CalibrationState.CALIBRATING,
                prompt_key="hold_hand_open",
                prompt_text=self.prompt("hold_hand_open"),
                accepted=True,
                completed=False,
                reason=f"Collected {len(self._cal_buffer)}/{self.min_samples} samples ({elapsed_s:.2f}s)",
            )

        # 3. Validate variance / motion stillness across the full calibration window
        batch = list(self._cal_buffer)
        self._cal_buffer.clear()
        fingers = list(self.expected_fingers) if self.expected_fingers else sorted(batch[0].forces_n.keys())

        baseline_forces: Dict[str, Tuple[float, float, float]] = {}
        baseline_taxels: Dict[str, List[Tuple[int, int, int]]] = {}
        fz_stds: Dict[str, float] = {}
        fz_ptps: Dict[str, float] = {}

        for name in fingers:
            f_arr = np.asarray([fr.forces_n[name] for fr in batch], dtype=np.float64)
            t_list = [fr.distributed_lsb[name] for fr in batch]
            if len({len(pts) for pts in t_list}) != 1:
                self.state = CalibrationState.ERROR_RETRY
                return CalibrationStepOutcome(
                    state=self.state,
                    prompt_key="try_again",
                    prompt_text=self.prompt("try_again"),
                    accepted=False,
                    reason=f"Inconsistent taxel count on {name} during calibration",
                    guidance_key="sensor_fault_check",
                    guidance_text=self.prompt("sensor_fault_check"),
                    calibration=self.active_calibration,
                )

            fz_col = f_arr[:, 2]
            fz_ptp = float(np.ptp(fz_col))
            fz_std = float(np.std(fz_col))
            fx_ptp = float(np.ptp(f_arr[:, 0]))
            fy_ptp = float(np.ptp(f_arr[:, 1]))

            if (
                fz_ptp > self.max_fz_ptp_n
                or fz_std > self.max_fz_std_n
                or fx_ptp > self.max_shear_ptp_n
                or fy_ptp > self.max_shear_ptp_n
            ):
                self.state = CalibrationState.ERROR_RETRY
                return CalibrationStepOutcome(
                    state=self.state,
                    prompt_key="try_again",
                    prompt_text=self.prompt("try_again"),
                    accepted=False,
                    reason=(
                        f"Excessive hand motion on {name} during tare "
                        f"(fz_ptp={fz_ptp:.3f} N, fz_std={fz_std:.3f} N)"
                    ),
                    guidance_key="hand_moved_retry",
                    guidance_text=self.prompt("hand_moved_retry"),
                    calibration=self.active_calibration,
                )

            med_f = np.median(f_arr, axis=0)
            baseline_forces[name] = (float(med_f[0]), float(med_f[1]), float(med_f[2]))
            t_arr = np.asarray(t_list, dtype=np.float64)
            med_t = np.rint(np.median(t_arr, axis=0)).astype(int)
            baseline_taxels[name] = [(int(p[0]), int(p[1]), int(p[2])) for p in med_t]
            fz_stds[name] = fz_std
            fz_ptps[name] = fz_ptp

        cal_meta = CalibrationMetadata(
            calibration_id=f"cal_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}",
            calibrated_at_utc=_utc_now_iso(),
            glove_config_id=self.glove_config_id,
            ports=self.ports,
            fingers=tuple(fingers),
            n_samples=len(batch),
            duration_s=float(elapsed_s),
            baseline_forces_n=baseline_forces,
            baseline_taxels_lsb=baseline_taxels,
            resting_fz_std_n=fz_stds,
            resting_fz_ptp_n=fz_ptps,
            sensor_health={k: v.to_dict() for k, v in health.items()},
            drift_flags={name: False for name in fingers},
            drift_max_n={name: 0.0 for name in fingers},
            is_valid=True,
        )
        self.install_calibration(cal_meta)
        self.state = CalibrationState.CALIBRATED
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="calibration_complete",
            prompt_text=self.prompt("calibration_complete"),
            accepted=True,
            completed=True,
            reason="Calibration succeeded",
            calibration=cal_meta,
        )

    def install_calibration(self, meta: CalibrationMetadata) -> None:
        """Activate a validated CalibrationMetadata into the tare manager."""
        self.active_calibration = meta
        self._tare.clear()
        self._drift_steady_streak.clear()
        self._drift_clear_streak.clear()
        self._drift_window_fz.clear()
        self._drift_flags = {name: bool(meta.drift_flags.get(name, False)) for name in meta.fingers}
        self._drift_max_n = {name: float(meta.drift_max_n.get(name, 0.0)) for name in meta.fingers}
        self._drift_current_n = {
            name: (float(meta.drift_max_n.get(name, 0.0)) if meta.drift_flags.get(name, False) else 0.0)
            for name in meta.fingers
        }
        for name in meta.fingers:
            res = meta.baseline_forces_n[name]
            dist = np.asarray(meta.baseline_taxels_lsb[name], dtype=np.float32) * 0.1
            self._tare.set_zero(name, res, dist)

    def prompt_pinch_bread(self) -> CalibrationStepOutcome:
        self.state = CalibrationState.READY_TO_PINCH
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="pinch_bread",
            prompt_text=self.prompt("pinch_bread"),
            accepted=True,
            calibration=self.active_calibration,
        )

    def prompt_release_bread(self) -> CalibrationStepOutcome:
        self.state = CalibrationState.RELEASE_BREAD
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="release_bread",
            prompt_text=self.prompt("release_bread"),
            accepted=True,
            calibration=self.active_calibration,
        )

    def mark_sample_recorded(self) -> CalibrationStepOutcome:
        self.state = CalibrationState.SAMPLE_RECORDED
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="sample_recorded",
            prompt_text=self.prompt("sample_recorded"),
            accepted=True,
            calibration=self.active_calibration,
        )

    def mark_try_again(self, reason: str = "") -> CalibrationStepOutcome:
        self.state = CalibrationState.ERROR_RETRY
        return CalibrationStepOutcome(
            state=self.state,
            prompt_key="try_again",
            prompt_text=self.prompt("try_again"),
            accepted=False,
            reason=reason,
            calibration=self.active_calibration,
        )

    # ---- Calibration Application & Drift Monitoring ------------------------

    def apply(
        self,
        frame: HardwareFrameSample,
        *,
        in_contact: Optional[bool] = None,
    ) -> CalibratedReading:
        """Apply calibration WITHOUT mutating raw measurements; monitor resting drift."""
        raw_forces = {
            k: (float(v[0]), float(v[1]), float(v[2])) for k, v in frame.forces_n.items()
        }
        raw_dist = {
            k: tuple((int(p[0]), int(p[1]), int(p[2])) for p in pts)
            for k, pts in frame.distributed_lsb.items()
        }
        health = evaluate_frame_sensor_health(
            frame,
            expected_fingers=self.expected_fingers or None,
            saturation_threshold_n=self.saturation_threshold_n,
        )

        cal = self.active_calibration
        if cal is None or not cal.is_valid:
            return CalibratedReading(
                timestamp_s=frame.timestamp_s,
                raw_forces_n=raw_forces,
                raw_distributed_lsb=raw_dist,
                calibrated_forces_n=dict(raw_forces),
                calibrated_distributed_lsb={k: list(v) for k, v in raw_dist.items()},
                calibration_id=None,
                drift_detected=False,
                drift_fingers=(),
                sensor_health=health,
            )

        cal_forces: Dict[str, Tuple[float, float, float]] = {}
        cal_dist: Dict[str, List[Tuple[int, int, int]]] = {}

        for name, (fx, fy, fz) in raw_forces.items():
            pts = list(raw_dist.get(name, ()))
            if name in cal.baseline_forces_n:
                bx, by, bz = cal.baseline_forces_n[name]
                # Use SoftwareTare with auto_track=False so calibration is NEVER silently mutated!
                dist_n = np.asarray(pts, dtype=np.float32) * 0.1 if pts else np.zeros((0, 3), dtype=np.float32)
                corr_res, _ = self._tare.apply(name, (fx, fy, fz), dist_n, auto_track=False)
                cal_forces[name] = corr_res

                base_pts = cal.baseline_taxels_lsb.get(name, [])
                if len(pts) == len(base_pts) and pts:
                    sub = np.asarray(pts, dtype=int) - np.asarray(base_pts, dtype=int)
                    sub[:, 2] = np.maximum(0, sub[:, 2])
                    cal_dist[name] = [(int(p[0]), int(p[1]), int(p[2])) for p in sub]
                else:
                    cal_dist[name] = pts

                # Baseline drift monitoring (STRICTLY only when unloaded & steady — never during a pinch!)
                finger_contact = (
                    bool(in_contact)
                    if in_contact is not None
                    else is_fingertip_contact(
                        corr_res[2],
                        cal_dist[name],
                        threshold_n=self.unloaded_force_threshold_n,
                        threshold_lsb=self.unloaded_taxel_lsb,
                        holding=False,
                        relaxed=False,
                    )
                )
                prev_fz = self._last_raw_fz.get(name, fz)
                self._last_raw_fz[name] = fz
                steady = abs(fz - prev_fz) <= self.drift_steady_delta_n
                delta_base = abs(fz - bz)

                # Monitor drift on steady unloaded frames, including resting force at or above 1.5 N.
                # Never accumulate drift while in_contact is True, and compute live drift from the
                # current resting window rather than latching a monotonic historical maximum.
                clear_window = max(3, min(5, self.drift_window_samples))
                if finger_contact:
                    self._drift_steady_streak[name] = 0
                    self._drift_clear_streak[name] = 0
                    self._drift_window_fz.pop(name, None)
                elif steady and delta_base >= self.drift_threshold_n:
                    self._drift_clear_streak[name] = 0
                    streak = self._drift_steady_streak.get(name, 0) + 1
                    self._drift_steady_streak[name] = streak
                    win = self._drift_window_fz.setdefault(name, [])
                    win.append(float(fz))
                    if len(win) > self.drift_window_samples:
                        del win[:-self.drift_window_samples]
                    if streak >= self.drift_window_samples:
                        live_drift = abs(float(np.median(win)) - bz)
                        self._drift_flags[name] = True
                        self._drift_current_n[name] = live_drift
                        self._drift_max_n[name] = max(self._drift_max_n.get(name, 0.0), live_drift)
                        cal.drift_flags[name] = True
                        cal.drift_max_n[name] = round(self._drift_max_n[name], 4)
                elif steady and delta_base < self.drift_threshold_n * 0.5:
                    self._drift_steady_streak[name] = 0
                    self._drift_window_fz.pop(name, None)
                    if self._drift_flags.get(name, False):
                        c_streak = self._drift_clear_streak.get(name, 0) + 1
                        self._drift_clear_streak[name] = c_streak
                        if c_streak >= clear_window:
                            self._drift_flags[name] = False
                            self._drift_current_n[name] = 0.0
                elif delta_base < self.drift_threshold_n * 0.5:
                    self._drift_steady_streak[name] = 0
                    self._drift_window_fz.pop(name, None)
                else:
                    # Unsteady unloaded transition — reset streak so ramp frames don't accumulate drift.
                    self._drift_steady_streak[name] = 0
                    self._drift_window_fz.pop(name, None)
            else:
                cal_forces[name] = (fx, fy, fz)
                cal_dist[name] = pts

        drift_fingers = tuple(sorted(k for k, flagged in self._drift_flags.items() if flagged))
        drift_detected = bool(drift_fingers)
        drift_live_max = max((float(self._drift_current_n.get(k, 0.0)) for k in drift_fingers), default=0.0)
        drift_sev = (
            classify_drift_severity(
                drift_live_max,
                minor_threshold_n=self.drift_threshold_n,
                moderate_threshold_n=self.moderate_drift_threshold_n,
                severe_threshold_n=self.severe_drift_threshold_n,
            )
            if drift_detected
            else DRIFT_SEVERITY_NONE
        )
        return CalibratedReading(
            timestamp_s=frame.timestamp_s,
            raw_forces_n=raw_forces,
            raw_distributed_lsb=raw_dist,
            calibrated_forces_n=cal_forces,
            calibrated_distributed_lsb=cal_dist,
            calibration_id=cal.calibration_id,
            drift_detected=drift_detected,
            drift_fingers=drift_fingers,
            sensor_health=health,
            recalibration_recommended=drift_detected,
            guidance_prompt_key="baseline_drift" if drift_detected else None,
            drift_severity=drift_sev,
            drift_max_n=round(drift_live_max, 4),
            severe_drift_detected=(drift_sev == DRIFT_SEVERITY_SEVERE),
        )


# ---------------------------------------------------------------------------
# Persistent State & Automatic Reconnect / Restart Recovery Supervisor
# ---------------------------------------------------------------------------


@dataclass
class PersistedHardwareState:
    """Last-known-good glove hardware discovery & calibration state saved atomically."""

    schema: str = "paxini_worker_hardware_state_v1"
    saved_at_utc: str = field(default_factory=_utc_now_iso)
    last_discovery: Optional[HardwareDiscoveryResult] = None
    last_calibration: Optional[CalibrationMetadata] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "saved_at_utc": self.saved_at_utc,
            "last_discovery": self.last_discovery.to_dict() if self.last_discovery else None,
            "last_calibration": self.last_calibration.to_dict() if self.last_calibration else None,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PersistedHardwareState":
        disc_raw = raw.get("last_discovery")
        cal_raw = raw.get("last_calibration")
        return cls(
            schema=str(raw.get("schema", "paxini_worker_hardware_state_v1")),
            saved_at_utc=str(raw.get("saved_at_utc", _utc_now_iso())),
            last_discovery=(
                HardwareDiscoveryResult.from_dict(disc_raw)
                if isinstance(disc_raw, Mapping)
                else None
            ),
            last_calibration=(
                CalibrationMetadata.from_dict(cal_raw)
                if isinstance(cal_raw, Mapping)
                else None
            ),
        )


def save_hardware_state(path: Path, state: PersistedHardwareState) -> None:
    """Persist last-known-good hardware & calibration state atomically."""
    state.saved_at_utc = _utc_now_iso()
    _atomic_write_json(Path(path), state.to_dict())


def load_hardware_state(path: Path) -> Optional[PersistedHardwareState]:
    """Load persisted hardware state safely (returns None if absent or unreadable)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return None
        return PersistedHardwareState.from_dict(raw)
    except Exception:
        return None


@dataclass(frozen=True)
class RecoveryStatus:
    """Status returned by GloveConnectionSupervisor on launch, reconnect, or restart."""

    connected: bool
    reconnected: bool
    restored_calibration: bool
    needs_calibration: bool
    attempts: int
    discovery: HardwareDiscoveryResult
    calibration: Optional[CalibrationMetadata]
    prompt_key: str
    prompt_text: str
    detail: str


class GloveConnectionSupervisor:
    """Manages launch discovery, cable-disconnect auto-reconnect, and restart recovery."""

    def __init__(
        self,
        detector: HardwareAutoDetector,
        calibration_manager: SafeCalibrationManager,
        *,
        state_path: Path,
        restart_drift_tolerance_n: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.detector = detector
        self.calibration = calibration_manager
        self.state_path = Path(state_path)
        self.restart_drift_tolerance_n = float(restart_drift_tolerance_n)
        self._sleep = sleep_fn
        self.last_discovery: Optional[HardwareDiscoveryResult] = None
        self._persisted: Optional[PersistedHardwareState] = load_hardware_state(self.state_path)

    def _persist(self) -> None:
        save_hardware_state(
            self.state_path,
            PersistedHardwareState(
                last_discovery=self.last_discovery,
                last_calibration=self.calibration.active_calibration,
            ),
        )

    def _try_restore_calibration(
        self,
        discovery: HardwareDiscoveryResult,
        resting_frame: Optional[HardwareFrameSample] = None,
    ) -> Tuple[bool, str]:
        """Restore persisted calibration after reconnect/restart only if config matches & resting is clean."""
        saved_cal = self._persisted.last_calibration if self._persisted else None
        if saved_cal is None or not saved_cal.is_valid or discovery.config is None:
            return False, "No valid prior calibration available"

        if saved_cal.glove_config_id != discovery.config.config_id:
            return False, "Glove configuration changed; fresh calibration required"

        if set(saved_cal.fingers) != set(discovery.available_fingers):
            return False, "Connected fingertips changed; fresh calibration required"

        if resting_frame is not None:
            allowed, reason, _ = self.calibration.can_recalibrate(resting_frame)
            if not allowed:
                return False, f"Cannot verify restored calibration ({reason})"
            for fname in saved_cal.fingers:
                if fname not in resting_frame.forces_n:
                    return False, f"Missing {fname} while verifying restored calibration"
                _, _, fz = resting_frame.forces_n[fname]
                _, _, bz = saved_cal.baseline_forces_n[fname]
                if abs(fz - bz) > self.restart_drift_tolerance_n:
                    return (
                        False,
                        f"Baseline drifted on {fname} after restart ({abs(fz - bz):.2f} N); recalibration required",
                    )

        self.calibration.install_calibration(saved_cal)
        self.calibration.state = CalibrationState.CALIBRATED
        return True, f"Restored calibration {saved_cal.calibration_id}"

    def connect_or_recover(
        self,
        *,
        resting_frame: Optional[HardwareFrameSample] = None,
        max_attempts: int = 1,
        backoff_s: float = 0.25,
        is_reconnect: bool = False,
    ) -> RecoveryStatus:
        """Discover glove with bounded retry/backoff and restore persisted state when safe."""
        expected = (
            self._persisted.last_discovery.available_fingers
            if (self._persisted and self._persisted.last_discovery and self._persisted.last_discovery.available_fingers)
            else None
        )
        discovery: Optional[HardwareDiscoveryResult] = None
        attempts = 0
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            attempts = attempt
            discovery = self.detector.discover(expected_fingers=expected)
            if discovery.connected:
                break
            if attempt < max_attempts:
                self._sleep(min(2.0, backoff_s * (1.5 ** (attempt - 1))))

        assert discovery is not None
        self.last_discovery = discovery
        if not discovery.connected:
            self.calibration.on_disconnected()
            key = "reconnecting_glove" if is_reconnect else "connect_glove"
            return RecoveryStatus(
                connected=False,
                reconnected=False,
                restored_calibration=False,
                needs_calibration=True,
                attempts=attempts,
                discovery=discovery,
                calibration=self.calibration.active_calibration,
                prompt_key=key,
                prompt_text=self.calibration.prompt(key),
                detail="; ".join(discovery.issues) or "Glove not connected",
            )

        self.calibration.on_connected(
            fingers=discovery.available_fingers,
            glove_config_id=discovery.config.config_id if discovery.config else "",
            ports=discovery.ports,
        )

        # Reload latest persisted calibration from disk in case another session wrote it
        self._persisted = load_hardware_state(self.state_path)
        restored, restore_detail = self._try_restore_calibration(discovery, resting_frame=resting_frame)
        self._persist()

        if discovery.missing_fingers:
            pkey = "missing_finger"
        elif discovery.malfunctioning_fingers:
            pkey = "sensor_fault_check"
        elif restored:
            pkey = "calibration_complete"
        else:
            pkey = "glove_connected"

        return RecoveryStatus(
            connected=True,
            reconnected=is_reconnect,
            restored_calibration=restored,
            needs_calibration=not restored,
            attempts=attempts,
            discovery=discovery,
            calibration=self.calibration.active_calibration,
            prompt_key=pkey,
            prompt_text=self.calibration.prompt(pkey),
            detail=restore_detail,
        )

    def handle_disconnect_and_reconnect(
        self,
        *,
        max_attempts: int = 4,
        backoff_s: float = 0.2,
        resting_frame: Optional[HardwareFrameSample] = None,
    ) -> RecoveryStatus:
        """Handle a live cable disconnect event and automatically attempt recovery."""
        # Persist last known calibration before marking disconnected
        if self.calibration.active_calibration is not None:
            self._persist()
        self.calibration.on_disconnected()
        return self.connect_or_recover(
            resting_frame=resting_frame,
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            is_reconnect=True,
        )

    def save_active_state(self) -> None:
        """Explicitly persist current discovery + calibration metadata to disk."""
        self._persist()


__all__ = [
    "BoardDiscoveryInfo",
    "CalibratedReading",
    "CalibrationMetadata",
    "CalibrationState",
    "CalibrationStepOutcome",
    "DEFAULT_DRIFT_MINOR_THRESHOLD_N",
    "DEFAULT_DRIFT_MODERATE_THRESHOLD_N",
    "DEFAULT_DRIFT_SEVERE_THRESHOLD_N",
    "DEFAULT_GEN3_RATE_HZ",
    "DEFAULT_GEN4_RATE_HZ",
    "DEFAULT_SATURATION_THRESHOLD_N",
    "DEFAULT_UNLOADED_FORCE_THRESHOLD_N",
    "DEFAULT_UNLOADED_TAXEL_LSB",
    "DRIFT_SEVERITY_MINOR",
    "DRIFT_SEVERITY_MODERATE",
    "DRIFT_SEVERITY_NONE",
    "DRIFT_SEVERITY_SEVERE",
    "GloveConfiguration",
    "GloveConnectionSupervisor",
    "HardwareAutoDetector",
    "HardwareDiscoveryResult",
    "HardwareFrameSample",
    "PAXINI_USB_VID_PID",
    "PROMPT_KEYS",
    "PersistedHardwareState",
    "RecoveryStatus",
    "STATE_DEFAULT_PROMPT_KEY",
    "SafeCalibrationManager",
    "SensorHealthStatus",
    "classify_drift_severity",
    "detect_zero_stuck_sensors",
    "discover_candidate_ports",
    "evaluate_frame_sensor_health",
    "get_prompt",
    "load_hardware_state",
    "resolve_glove_configuration",
    "save_hardware_state",
]
