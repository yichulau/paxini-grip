#!/usr/bin/env python3
"""PaXini Tactile Bread Quality Assurance (QA) Engine.

Supports four input modes behind one unified TactileFrame stream:
  1. ``high-speed`` — Live PaXini High-Speed Communication Board (via paxini-sdk)
  2. ``serial``     — Live PaXini Serial Converter Board (via paxini-sdk)
  3. ``csv``        — Replay recorded CSV (native Newtons or vendor host-app LSB format)
  4. ``sim``        — Physics-based viscoelastic bread simulator (zero-hardware dev/demo)

Computes 12 bakery Texture Profile Analysis (TPA) + triaxial shear + spatial
taxel-grid features on each non-destructive press cycle and outputs a 0-100 QA
score, grade (A/B/C/F), PASS/WARN/REJECT verdict, and specific defect flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROFILES_PATH = SCRIPT_DIR / "bread_qa_profiles.json"

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class TactileFrame:
    """Normalized single tactile observation in Newtons."""

    timestamp_s: float
    fx: float  # Resultant tangential shear X (N)
    fy: float  # Resultant tangential shear Y (N)
    fz: float  # Resultant normal force Z (N)
    distributed: np.ndarray  # Shape (M, 3) float32 in Newtons [fx, fy, fz]
    sensor_variant: str = "PX6AX-GEN3-DP-S2015-Elite"


@dataclass
class BreadProfile:
    """Target tactile rheology bounds for a bread category."""

    name: str
    display_name: str
    ideal_peak_force_n: Tuple[float, float]
    max_safe_force_n: float
    min_peak_force_n: float
    min_resilience_ratio: float
    ideal_relaxation_ratio: Tuple[float, float]
    max_crust_fracture_index: float
    min_crust_fracture_index: float
    min_active_area_fraction: float
    min_spatial_uniformity: float
    max_cop_drift_mm: float
    max_friction_mu: float


@dataclass
class BreadQAFeatures:
    """12-dimensional tactile feature vector extracted from one press cycle."""

    peak_force_n: float
    loading_rate_n_s: float
    resilience_ratio: float
    relaxation_ratio: float
    crust_fracture_index: float
    effective_friction_mu: float
    active_area_fraction: float
    spatial_uniformity: float
    peak_to_mean_ratio: float
    cop_drift_mm: float
    contact_duration_s: float
    max_shear_n: float


@dataclass
class BreadQAResult:
    """Final QA grading verdict for a single inspected loaf."""

    sample_id: str
    timestamp_iso: str
    bread_type: str
    sensor_variant: str
    verdict: str  # PASS | WARN | REJECT
    grade: str  # A | B | C | F
    quality_score: float
    predicted_condition: str
    defect_flags: List[str]
    subscores: Dict[str, float]
    features: BreadQAFeatures


def load_bread_profiles(path: Path = DEFAULT_PROFILES_PATH) -> Dict[str, BreadProfile]:
    """Load tunable bread QA profiles from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    profiles: Dict[str, BreadProfile] = {}
    for key, cfg in raw["profiles"].items():
        profiles[key] = BreadProfile(
            name=key,
            display_name=cfg["display_name"],
            ideal_peak_force_n=(float(cfg["ideal_peak_force_n"][0]), float(cfg["ideal_peak_force_n"][1])),
            max_safe_force_n=float(cfg["max_safe_force_n"]),
            min_peak_force_n=float(cfg["min_peak_force_n"]),
            min_resilience_ratio=float(cfg["min_resilience_ratio"]),
            ideal_relaxation_ratio=(float(cfg["ideal_relaxation_ratio"][0]), float(cfg["ideal_relaxation_ratio"][1])),
            max_crust_fracture_index=float(cfg["max_crust_fracture_index"]),
            min_crust_fracture_index=float(cfg["min_crust_fracture_index"]),
            min_active_area_fraction=float(cfg["min_active_area_fraction"]),
            min_spatial_uniformity=float(cfg["min_spatial_uniformity"]),
            max_cop_drift_mm=float(cfg["max_cop_drift_mm"]),
            max_friction_mu=float(cfg["max_friction_mu"]),
        )
    return profiles


# ---------------------------------------------------------------------------
# Synthetic Taxel Coordinates (Fingertip Dome Layout for CoP Calculation)
# ---------------------------------------------------------------------------


def generate_fingertip_coords_mm(n_points: int = 52, radius_mm: float = 7.5) -> np.ndarray:
    """Generate concentric Fibonacci-disk (x, y) mm coordinates for M taxels.

    When real PaXini coordinate JSONs from paxini-sdk are loaded, pass those
    directly to ``extract_bread_features`` for exact physical CoP drift.
    """
    if n_points <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    idx = np.arange(n_points, dtype=np.float32) + 0.5
    r = radius_mm * np.sqrt(idx / float(n_points))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = idx * golden_angle
    return np.column_stack((r * np.cos(theta), r * np.sin(theta))).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature Extraction & Contact Segmentation
# ---------------------------------------------------------------------------


def _weighted_cop(fz_grid: np.ndarray, coords_mm: np.ndarray, taxel_thresh: float = 0.05) -> Tuple[float, float]:
    mask = fz_grid >= taxel_thresh
    if not np.any(mask):
        return 0.0, 0.0
    weights = fz_grid[mask]
    total = float(np.sum(weights))
    if total <= 1e-6:
        return 0.0, 0.0
    xy = coords_mm[mask]
    return float(np.sum(xy[:, 0] * weights) / total), float(np.sum(xy[:, 1] * weights) / total)


def extract_bread_features(
    frames: Sequence[TactileFrame],
    coords_mm: Optional[np.ndarray] = None,
    contact_threshold_n: float = 0.20,
    taxel_threshold_n: float = 0.05,
) -> BreadQAFeatures:
    """Compute the 12-D tactile QA feature vector from a segmented press cycle."""
    if len(frames) < 5:
        raise ValueError(f"Need at least 5 frames for feature extraction, got {len(frames)}")

    ts = np.array([f.timestamp_s for f in frames], dtype=np.float64)
    fx = np.array([f.fx for f in frames], dtype=np.float64)
    fy = np.array([f.fy for f in frames], dtype=np.float64)
    fz = np.array([f.fz for f in frames], dtype=np.float64)

    # Trim strictly to active contact window
    active_idx = np.where(fz >= contact_threshold_n)[0]
    if len(active_idx) < 5:
        start_i, end_i = 0, len(frames) - 1
    else:
        start_i, end_i = int(active_idx[0]), int(active_idx[-1])

    ts_c = ts[start_i : end_i + 1]
    fx_c = fx[start_i : end_i + 1]
    fy_c = fy[start_i : end_i + 1]
    fz_c = fz[start_i : end_i + 1]
    frames_c = frames[start_i : end_i + 1]

    contact_duration_s = max(float(ts_c[-1] - ts_c[0]), 1e-3)
    peak_rel = int(np.argmax(fz_c))
    peak_force_n = float(fz_c[peak_rel])

    # Loading phase: contact start -> peak
    load_dt = max(float(ts_c[peak_rel] - ts_c[0]), 1e-3)
    loading_rate_n_s = float((peak_force_n - fz_c[0]) / load_dt)

    # Identify hold plateau (frames after peak staying within 60% of peak before monotonic unload)
    # Approximate hold end as last frame before fz falls below 0.55 * peak (or 70% of post-peak span)
    post_fz = fz_c[peak_rel:]
    post_ts = ts_c[peak_rel:]
    if len(post_fz) >= 6:
        # Look for steepest negative slope region (unloading ramp)
        diffs = np.diff(post_fz)
        # Hold region ends where unloading accelerates past 35% of max drop rate
        min_diff = float(np.min(diffs))
        if min_diff < -0.02:
            unload_candidates = np.where(diffs <= 0.45 * min_diff)[0]
            hold_len = int(unload_candidates[0]) if len(unload_candidates) > 0 else len(post_fz) // 2
        else:
            hold_len = len(post_fz) // 2
        hold_len = max(1, min(hold_len, len(post_fz) - 2))
    else:
        hold_len = max(1, len(post_fz) // 2)

    hold_end_rel = min(peak_rel + hold_len, len(fz_c) - 1)
    # Use a short 5-frame median at hold start/end so single-frame crust fracture spikes
    # do not distort the viscoelastic relaxation measurement.
    hs_slice = fz_c[peak_rel : min(peak_rel + 5, hold_end_rel + 1)]
    he_slice = fz_c[max(peak_rel, hold_end_rel - 4) : hold_end_rel + 1]
    hold_start_f = max(float(np.median(hs_slice)), 1e-6)
    hold_end_f = float(np.median(he_slice))
    relaxation_ratio = float(np.clip(hold_end_f / hold_start_f, 0.0, 1.05))

    # Elastic Resilience Ratio: area under unload curve / area under load curve
    load_area = float(np.trapezoid(fz_c[: peak_rel + 1], ts_c[: peak_rel + 1])) if peak_rel >= 1 else 1e-6
    unload_area = (
        float(np.trapezoid(fz_c[hold_end_rel:], ts_c[hold_end_rel:]))
        if (len(fz_c) - hold_end_rel) >= 2
        else 0.0
    )
    resilience_ratio = float(np.clip(unload_area / max(load_area, 1e-6), 0.0, 1.2))

    # Crust Micro-Fracture Index: normalized RMS second difference of Fz during loading
    if peak_rel >= 4:
        d2 = np.diff(fz_c[: peak_rel + 1], n=2)
        crust_fracture_index = float(np.sqrt(np.mean(d2**2)) / max(peak_force_n, 0.1))
    else:
        crust_fracture_index = 0.0

    # 3-Axis Shear & Effective Friction Ratio
    shear_mag = np.sqrt(fx_c**2 + fy_c**2)
    max_shear_n = float(np.max(shear_mag))
    valid_fz = fz_c >= max(contact_threshold_n, 0.3)
    if np.any(valid_fz):
        effective_friction_mu = float(np.median(shear_mag[valid_fz] / np.maximum(fz_c[valid_fz], 1e-6)))
    else:
        effective_friction_mu = 0.0

    # Distributed Spatial Taxel Grid Metrics around Peak & Hold
    peak_grid = frames_c[peak_rel].distributed
    n_taxels = int(peak_grid.shape[0]) if peak_grid.ndim == 2 else 0
    if n_taxels > 0:
        if coords_mm is None or len(coords_mm) != n_taxels:
            coords_mm = generate_fingertip_coords_mm(n_taxels)
        fz_taxels_peak = peak_grid[:, 2].astype(np.float64)
        active_taxels = fz_taxels_peak[fz_taxels_peak >= taxel_threshold_n]
        active_area_fraction = float(len(active_taxels) / n_taxels)

        if len(active_taxels) >= 2:
            mean_t = float(np.mean(active_taxels))
            std_t = float(np.std(active_taxels))
            cv = std_t / max(mean_t, 1e-6)
            spatial_uniformity = float(np.clip(1.0 - cv, 0.0, 1.0))
            peak_to_mean_ratio = float(np.max(active_taxels) / max(mean_t, 1e-6))
        else:
            spatial_uniformity = 0.0
            peak_to_mean_ratio = 1.0

        # CoP drift between peak compression and end of hold
        cop_start = _weighted_cop(fz_taxels_peak, coords_mm, taxel_threshold_n)
        cop_end = _weighted_cop(frames_c[hold_end_rel].distributed[:, 2].astype(np.float64), coords_mm, taxel_threshold_n)
        cop_drift_mm = float(math.hypot(cop_end[0] - cop_start[0], cop_end[1] - cop_start[1]))
    else:
        active_area_fraction = 0.0
        spatial_uniformity = 0.0
        peak_to_mean_ratio = 1.0
        cop_drift_mm = 0.0

    return BreadQAFeatures(
        peak_force_n=round(peak_force_n, 3),
        loading_rate_n_s=round(loading_rate_n_s, 3),
        resilience_ratio=round(resilience_ratio, 3),
        relaxation_ratio=round(relaxation_ratio, 3),
        crust_fracture_index=round(crust_fracture_index, 4),
        effective_friction_mu=round(effective_friction_mu, 3),
        active_area_fraction=round(active_area_fraction, 3),
        spatial_uniformity=round(spatial_uniformity, 3),
        peak_to_mean_ratio=round(peak_to_mean_ratio, 3),
        cop_drift_mm=round(cop_drift_mm, 3),
        contact_duration_s=round(contact_duration_s, 3),
        max_shear_n=round(max_shear_n, 3),
    )


class ContactSegmenter:
    """Streaming FSM that segments continuous PaXini frames into bread press cycles."""

    def __init__(
        self,
        enter_threshold_n: float = 0.25,
        exit_threshold_n: float = 0.18,
        min_contact_frames: int = 12,
        exit_debounce_frames: int = 4,
    ) -> None:
        self.enter_threshold_n = enter_threshold_n
        self.exit_threshold_n = exit_threshold_n
        self.min_contact_frames = min_contact_frames
        self.exit_debounce_frames = exit_debounce_frames
        self._in_contact = False
        self._below_count = 0
        self._buffer: List[TactileFrame] = []

    def push(self, frame: TactileFrame) -> Optional[List[TactileFrame]]:
        """Feed one frame; returns the completed press cycle when contact ends."""
        if not self._in_contact:
            if frame.fz >= self.enter_threshold_n:
                self._in_contact = True
                self._below_count = 0
                self._buffer = [frame]
            return None

        self._buffer.append(frame)
        if frame.fz < self.exit_threshold_n:
            self._below_count += 1
            if self._below_count >= self.exit_debounce_frames:
                cycle = self._buffer[: -self._below_count]
                self._in_contact = False
                self._below_count = 0
                self._buffer = []
                if len(cycle) >= self.min_contact_frames:
                    return cycle
        else:
            self._below_count = 0
        return None


# ---------------------------------------------------------------------------
# Bread QA Scoring & Defect Diagnosis Engine
# ---------------------------------------------------------------------------


def _band_score(value: float, low: float, high: float, softness: float) -> float:
    """Return 1.0 inside [low, high], smoothly decaying outside with scale `softness`."""
    if low <= value <= high:
        return 1.0
    dist = (low - value) if value < low else (value - high)
    return float(math.exp(-((dist / max(softness, 1e-6)) ** 2)))


def evaluate_bread_qa(
    features: BreadQAFeatures,
    profile: BreadProfile,
    sample_id: str = "loaf_001",
    sensor_variant: str = "PX6AX-GEN3-DP-S2015-Elite",
) -> BreadQAResult:
    """Grade one inspected bread sample against its target rheology profile."""
    defects: List[str] = []

    # 1. Firmness subscore (30%)
    f_lo, f_hi = profile.ideal_peak_force_n
    firmness_score = _band_score(features.peak_force_n, f_lo, f_hi, softness=max(0.45 * (f_hi - f_lo), 0.5))
    if features.peak_force_n > profile.max_safe_force_n:
        defects.append("EXCESS_FORCE_BRUISE_RISK")
    if features.peak_force_n > f_hi * 1.25:
        defects.append("STALE_HARD")
    elif features.peak_force_n < profile.min_peak_force_n:
        defects.append("TOO_SOFT_OR_COLLAPSED")

    # 2. Resilience & viscoelastic relaxation subscore (30%)
    resilience_part = (
        1.0
        if features.resilience_ratio >= profile.min_resilience_ratio
        else max(0.0, features.resilience_ratio / max(profile.min_resilience_ratio, 1e-6)) ** 1.5
    )
    r_lo, r_hi = profile.ideal_relaxation_ratio
    relax_part = _band_score(features.relaxation_ratio, r_lo, r_hi, softness=0.12)
    springback_score = 0.65 * resilience_part + 0.35 * relax_part

    if features.peak_force_n <= f_hi * 1.15 and (
        features.resilience_ratio < profile.min_resilience_ratio * 0.72
        or features.relaxation_ratio < r_lo - 0.12
    ):
        defects.append("UNDERBAKED_SOGGY")

    # 3. Spatial uniformity & contact wrap subscore (20%)
    unif_part = (
        1.0
        if features.spatial_uniformity >= profile.min_spatial_uniformity
        else max(0.0, features.spatial_uniformity / max(profile.min_spatial_uniformity, 1e-6)) ** 1.6
    )
    area_part = (
        1.0
        if features.active_area_fraction >= profile.min_active_area_fraction
        else max(0.0, features.active_area_fraction / max(profile.min_active_area_fraction, 1e-6))
    )
    cop_part = (
        1.0
        if features.cop_drift_mm <= profile.max_cop_drift_mm
        else _band_score(features.cop_drift_mm, 0.0, profile.max_cop_drift_mm, softness=0.9)
    )
    spatial_score = 0.45 * unif_part + 0.25 * area_part + 0.30 * cop_part

    # Hollow / uneven cavities show BOTH low spatial uniformity AND asymmetric support
    # (either elevated CoP drift or sharp peak-to-mean concentration), distinguishing
    # them from a centered narrow contact patch on a stiff/stale loaf.
    is_asymmetric = (
        features.cop_drift_mm > profile.max_cop_drift_mm * 0.70
        or features.peak_to_mean_ratio > 3.2
    )
    if (
        (features.spatial_uniformity < profile.min_spatial_uniformity * 0.75 and is_asymmetric)
        or features.cop_drift_mm > profile.max_cop_drift_mm * 1.20
    ):
        defects.append("HOLLOW_OR_UNEVEN")

    # 4. Crust & surface shear subscore (20%)
    crust_part = _band_score(
        features.crust_fracture_index,
        profile.min_crust_fracture_index,
        profile.max_crust_fracture_index,
        softness=max(0.04, 0.5 * profile.max_crust_fracture_index),
    )
    mu_part = _band_score(features.effective_friction_mu, 0.02, profile.max_friction_mu, softness=0.22)
    crust_score = 0.65 * crust_part + 0.35 * mu_part

    if features.crust_fracture_index > profile.max_crust_fracture_index * 1.45:
        defects.append("OVERBAKED_BRITTLE")
    if features.effective_friction_mu > profile.max_friction_mu * 1.35:
        defects.append("HIGH_SHEAR_SLIP_OR_STICKY")

    # Weighted 0-100 score with critical-defect cap so REJECT never displays a misleading 90/100
    total_score = 100.0 * (
        0.30 * firmness_score + 0.30 * springback_score + 0.20 * spatial_score + 0.20 * crust_score
    )
    critical_defects = {"STALE_HARD", "UNDERBAKED_SOGGY", "OVERBAKED_BRITTLE", "HOLLOW_OR_UNEVEN"}
    critical_count = sum(1 for d in defects if d in critical_defects)
    if critical_count > 0:
        total_score = min(total_score, max(35.0, 64.0 - 8.0 * (critical_count - 1)))
    total_score = round(float(np.clip(total_score, 0.0, 100.0)), 1)

    # Condition diagnosis (priority ordered by clearest physical signature)
    if "HOLLOW_OR_UNEVEN" in defects and "UNDERBAKED_SOGGY" not in defects and "OVERBAKED_BRITTLE" not in defects:
        predicted_condition = "hollow_uneven"
    elif "UNDERBAKED_SOGGY" in defects:
        predicted_condition = "underbaked_soggy"
    elif "OVERBAKED_BRITTLE" in defects:
        predicted_condition = "overbaked_brittle"
    elif "STALE_HARD" in defects:
        predicted_condition = "stale_hard"
    elif total_score >= 80.0 and not defects:
        predicted_condition = "fresh_optimal"
    elif total_score >= 65.0:
        predicted_condition = "day_old_acceptable"
    else:
        predicted_condition = "defective_other"

    has_critical = critical_count > 0

    if total_score >= 80.0 and not has_critical:
        verdict, grade = "PASS", "A"
    elif total_score >= 65.0 and not has_critical:
        verdict, grade = "WARN", "B"
    elif total_score >= 50.0:
        verdict, grade = "REJECT", "C"
    else:
        verdict, grade = "REJECT", "F"

    return BreadQAResult(
        sample_id=sample_id,
        timestamp_iso=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        bread_type=profile.name,
        sensor_variant=sensor_variant,
        verdict=verdict,
        grade=grade,
        quality_score=total_score,
        predicted_condition=predicted_condition,
        defect_flags=defects,
        subscores={
            "firmness": round(firmness_score * 100.0, 1),
            "springback": round(springback_score * 100.0, 1),
            "spatial_uniformity": round(spatial_score * 100.0, 1),
            "crust_surface": round(crust_score * 100.0, 1),
        },
        features=features,
    )


# ---------------------------------------------------------------------------
# Viscoelastic Bread Simulator (Zero-Hardware Hackathon Dev & Demo)
# ---------------------------------------------------------------------------


def simulate_bread_press(
    condition: str = "fresh_optimal",
    n_points: int = 52,
    sample_rate_hz: float = 90.0,
    seed: Optional[int] = 42,
) -> List[TactileFrame]:
    """Simulate a realistic 3-second PaXini GEN3 squeeze-hold-release cycle.

    Conditions:
      - ``fresh_optimal``     : Soft elastic crumb, smooth dome pressure, strong rebound
      - ``day_old``           : Slightly firmer, modest resilience dip
      - ``stale_hard``        : High firmness, rigid hold, narrow contact area
      - ``underbaked_soggy``  : Soft peak, severe stress relaxation, near-zero rebound
      - ``overbaked_brittle`` : Rigid dry crust with high-frequency micro-fracture spikes
      - ``hollow_uneven``     : Asymmetric cavity -> low spatial uniformity + large CoP drift
    """
    rng = np.random.default_rng(seed)
    coords = generate_fingertip_coords_mm(n_points)
    radii = np.linalg.norm(coords, axis=1)

    presets = {
        "fresh_optimal": dict(
            peak_fz=1.85, relax_drop=0.14, unload_scale=0.76, fracture=0.012, mu=0.14, area_sigma=5.8, hollow=False
        ),
        "day_old": dict(
            peak_fz=2.95, relax_drop=0.09, unload_scale=0.45, fracture=0.025, mu=0.19, area_sigma=4.4, hollow=False
        ),
        "stale_hard": dict(
            peak_fz=3.95, relax_drop=0.05, unload_scale=0.44, fracture=0.028, mu=0.22, area_sigma=4.0, hollow=False
        ),
        "underbaked_soggy": dict(
            peak_fz=0.95, relax_drop=0.44, unload_scale=0.22, fracture=0.008, mu=0.38, area_sigma=6.4, hollow=False
        ),
        "overbaked_brittle": dict(
            peak_fz=4.40, relax_drop=0.04, unload_scale=0.34, fracture=0.220, mu=0.24, area_sigma=3.8, hollow=False
        ),
        "hollow_uneven": dict(
            peak_fz=1.95, relax_drop=0.22, unload_scale=0.64, fracture=0.018, mu=0.19, area_sigma=5.0, hollow=True
        ),
    }
    if condition not in presets:
        raise ValueError(f"Unknown condition {condition!r}. Choose from: {list(presets)}")
    p = presets[condition]

    # Timeline: 0.3s idle -> 0.65s load -> 0.95s hold -> 0.65s unload -> 0.3s idle
    dt = 1.0 / sample_rate_hz
    t_idle1, t_load, t_hold, t_unload, t_idle2 = 0.30, 0.65, 0.95, 0.65, 0.30
    total_t = t_idle1 + t_load + t_hold + t_unload + t_idle2
    n_frames = int(round(total_t * sample_rate_hz))

    frames: List[TactileFrame] = []
    for k in range(n_frames):
        t = k * dt
        phase_progress = 0.0
        if t < t_idle1:
            fz_val = 0.0
            in_load = False
        elif t < t_idle1 + t_load:
            u = (t - t_idle1) / t_load
            fz_val = p["peak_fz"] * (u**1.15)
            in_load = True
            phase_progress = u * 0.5
        elif t < t_idle1 + t_load + t_hold:
            u = (t - t_idle1 - t_load) / t_hold
            # Exponential Standard-Linear-Solid stress relaxation
            fz_val = p["peak_fz"] * (1.0 - p["relax_drop"] * (1.0 - math.exp(-3.2 * u)))
            in_load = False
            phase_progress = 0.5 + u * 0.5
        elif t < t_idle1 + t_load + t_hold + t_unload:
            u = (t - t_idle1 - t_load - t_hold) / t_unload
            hold_end_val = p["peak_fz"] * (1.0 - p["relax_drop"] * (1.0 - math.exp(-3.2)))
            # Elastic recovery tail controlled by unload_scale
            exponent = max(0.35, 1.8 - 1.3 * p["unload_scale"])
            fz_val = hold_end_val * max(0.0, (1.0 - u) ** exponent) * (0.45 + 0.55 * p["unload_scale"])
            if u > 0.72 and p["unload_scale"] < 0.35:
                fz_val = 0.0  # early detachment on soggy bread
            in_load = False
            phase_progress = 1.0
        else:
            fz_val = 0.0
            in_load = False

        # Add brittle crust micro-fracture jitter during loading
        if in_load and fz_val > 0.3:
            jitter = rng.normal(0.0, p["fracture"] * p["peak_fz"])
            if p["fracture"] > 0.15 and rng.random() < 0.25:
                jitter -= rng.uniform(0.25, 0.65) * p["peak_fz"] * p["fracture"]
            fz_val = max(0.0, fz_val + jitter)

        # Quantize slightly like real PaXini 0.1 N/LSB while preserving subtle taxel sum smoothness
        fz_val = max(0.0, round((fz_val + rng.normal(0.0, 0.015)) * 20.0) / 20.0)
        fx_val = round(fz_val * p["mu"] * 0.75 + rng.normal(0.0, 0.01), 3) if fz_val > 0.1 else 0.0
        fy_val = round(fz_val * p["mu"] * 0.65 + rng.normal(0.0, 0.01), 3) if fz_val > 0.1 else 0.0

        # Distributed 3-axis taxel grid
        grid = np.zeros((n_points, 3), dtype=np.float32)
        if fz_val > 0.05:
            if p["hollow"]:
                # Shift pressure toward one ridge as the hollow side collapses during hold
                shift_x = 1.6 + 2.8 * phase_progress
                dist = np.hypot(coords[:, 0] - shift_x, coords[:, 1] - 0.8)
                weights = np.exp(-0.5 * (dist / 2.2) ** 2)
                # Suppress the collapsed hollow half (x < -1 mm)
                weights[coords[:, 0] < -0.5] *= 0.08
                # Add local stiff rim spike
                weights[int(np.argmin(dist))] *= 2.8
            else:
                weights = np.exp(-0.5 * (radii / p["area_sigma"]) ** 2)
                weights *= rng.uniform(0.90, 1.10, size=n_points)

            weights = np.maximum(weights, 0.0)
            w_sum = float(np.sum(weights))
            if w_sum > 1e-6:
                taxel_fz = (fz_val * 2.4) * (weights / w_sum)
                # Realistic per-taxel activation cutoff
                taxel_fz[taxel_fz < 0.03] = 0.0
                grid[:, 2] = taxel_fz.astype(np.float32)
                grid[:, 0] = (taxel_fz * p["mu"] * 0.6).astype(np.float32)
                grid[:, 1] = (taxel_fz * p["mu"] * 0.5).astype(np.float32)

        frames.append(
            TactileFrame(
                timestamp_s=round(t, 4),
                fx=float(fx_val),
                fy=float(fy_val),
                fz=float(fz_val),
                distributed=grid,
            )
        )
    return frames


# ---------------------------------------------------------------------------
# CSV Recording & Replay (Native Newtons + Vendor pxsr-gen3 LSB Format)
# ---------------------------------------------------------------------------


def save_frames_csv(frames: Sequence[TactileFrame], out_path: Path) -> None:
    """Save tactile frames in clean Newtons CSV format."""
    if not frames:
        return
    n_points = int(frames[0].distributed.shape[0])
    header = ["timestamp_s", "fx_n", "fy_n", "fz_n"]
    for i in range(n_points):
        header.extend([f"t{i}_fx", f"t{i}_fy", f"t{i}_fz"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for f in frames:
            row = [f"{f.timestamp_s:.4f}", f"{f.fx:.3f}", f"{f.fy:.3f}", f"{f.fz:.3f}"]
            flat = f.distributed.reshape(-1)
            row.extend(f"{float(v):.3f}" for v in flat)
            writer.writerow(row)


def _parse_vendor_timestamp(raw_ts: str, idx: int) -> float:
    """Parse HH:MM:SS.ms or float seconds."""
    try:
        return float(raw_ts)
    except ValueError:
        parts = raw_ts.strip().split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        return idx * 0.02


def iter_csv_frames(csv_path: Path) -> Iterator[TactileFrame]:
    """Stream frames from either our native CSV or PaXini vendor host-app CSV."""
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        is_vendor_lsb = any("1x1-Z" in col or "NxN" in col for col in header)
        scale = 0.1 if is_vendor_lsb else 1.0
        t0: Optional[float] = None

        for idx, row in enumerate(reader):
            if len(row) < 4:
                continue
            t = _parse_vendor_timestamp(row[0], idx)
            if t0 is None:
                t0 = t
            fx = float(row[1]) * scale
            fy = float(row[2]) * scale
            fz = float(row[3]) * scale
            rem = [float(v) * scale for v in row[4:]]
            n_pts = len(rem) // 3
            grid = np.array(rem[: n_pts * 3], dtype=np.float32).reshape((n_pts, 3)) if n_pts > 0 else np.zeros((0, 3), dtype=np.float32)
            yield TactileFrame(timestamp_s=t - t0, fx=fx, fy=fy, fz=fz, distributed=grid)


# ---------------------------------------------------------------------------
# Live PaXini Hardware Sources (Powered by our in-house paxini_grip SDK)
# ---------------------------------------------------------------------------


def iter_high_speed_frames(
    port: str,
    calibrate: bool = True,
    duration_s: Optional[float] = None,
    module_name: Optional[str] = None,
) -> Iterator[TactileFrame]:
    """Stream live frames from PaXini High-Speed Communication Board via paxini_grip."""
    try:
        from paxini_grip import HighSpeedBoard
    except ImportError as exc:
        raise RuntimeError(
            "paxini_grip is not installed. Run `pip install -e .` from the repo root."
        ) from exc

    with HighSpeedBoard(port, auto_track_tare=True) as hand:
        if calibrate:
            hand.calibrate()
        for hframe in hand.stream(duration_s=duration_s):
            if not hframe.modules:
                continue
            mod = (
                hframe.modules[module_name]
                if (module_name and module_name in hframe.modules)
                else hframe.first_module()
            )
            variant = mod.sensor_spec.sensor_model if mod.sensor_spec else f"PaXini-HS-{mod.module_name}({mod.n_points}pts)"
            yield TactileFrame(
                timestamp_s=hframe.timestamp_s,
                fx=mod.fx,
                fy=mod.fy,
                fz=mod.fz,
                distributed=mod.distributed,
                sensor_variant=variant,
            )


def iter_serial_converter_frames(
    port: str,
    sensor_part_code: str = "PXSR-STDDP03G",
    calibrate: bool = True,
    duration_s: Optional[float] = None,
) -> Iterator[TactileFrame]:
    """Poll live frames from PaXini Single-Channel Serial Converter Board via paxini_grip."""
    try:
        from paxini_grip import SerialBoard
    except ImportError as exc:
        raise RuntimeError(
            "paxini_grip is not installed. Run `pip install -e .` from the repo root."
        ) from exc

    with SerialBoard(port, sensor=sensor_part_code, auto_track_tare=True) as board:
        if calibrate:
            board.calibrate()
        for hframe in board.stream(duration_s=duration_s):
            mod = hframe.first_module()
            variant = mod.sensor_spec.sensor_model if mod.sensor_spec else sensor_part_code
            yield TactileFrame(
                timestamp_s=hframe.timestamp_s,
                fx=mod.fx,
                fy=mod.fy,
                fz=mod.fz,
                distributed=mod.distributed,
                sensor_variant=variant,
            )


def iter_gen4_frames(
    port: str,
    sensor_model: str = "PX6AX-GEN4-DP-S2015-Elite",
    device_id: Optional[int] = None,
    calibrate: bool = True,
    duration_s: Optional[float] = None,
) -> Iterator[TactileFrame]:
    """Poll live frames from a PaXini PX6AX GEN4 sensor over UART via paxini_grip."""
    try:
        from paxini_grip import Gen4SerialBoard
    except ImportError as exc:
        raise RuntimeError(
            "paxini_grip is not installed. Run `pip install -e .` from the repo root."
        ) from exc

    with Gen4SerialBoard(port, sensor=sensor_model, device_id=device_id, auto_track_tare=True) as board:
        if device_id is None:
            board.probe_device_id()
        if calibrate:
            board.calibrate()
        for hframe in board.stream(duration_s=duration_s):
            mod = hframe.first_module()
            variant = mod.sensor_spec.sensor_model if mod.sensor_spec else sensor_model
            yield TactileFrame(
                timestamp_s=hframe.timestamp_s,
                fx=mod.fx,
                fy=mod.fy,
                fz=mod.fz,
                distributed=mod.distributed,
                sensor_variant=variant,
            )


# ---------------------------------------------------------------------------
# CLI & Pretty Reporting
# ---------------------------------------------------------------------------


def print_result(res: BreadQAResult) -> None:
    flags = ", ".join(res.defect_flags) if res.defect_flags else "NONE"
    print(
        f"[{res.verdict:6s} | Grade {res.grade} | {res.quality_score:5.1f}/100] "
        f"sample={res.sample_id}  cond={res.predicted_condition:18s}  "
        f"Fpeak={res.features.peak_force_n:4.2f}N  Resil={res.features.resilience_ratio:4.2f}  "
        f"Relax={res.features.relaxation_ratio:4.2f}  Unif={res.features.spatial_uniformity:4.2f}  "
        f"CoP={res.features.cop_drift_mm:4.2f}mm  Flags=[{flags}]"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PaXini Tactile Bread QA Engine (GEN3 + GEN4)")
    parser.add_argument("--mode", choices=["sim", "csv", "gen4", "high-speed", "serial"], default="sim")
    parser.add_argument("--bread-type", default="white_loaf", help="Bread profile key in bread_qa_profiles.json")
    parser.add_argument("--condition", default="fresh_optimal", help="Sim condition (fresh_optimal, stale_hard, underbaked_soggy, overbaked_brittle, hollow_uneven, day_old)")
    parser.add_argument("--demo-all", action="store_true", help="Run simulated QA across all 6 bread conditions")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial port for PaXini board")
    parser.add_argument("--sensor", default="PX6AX-GEN4-DP-S2015-Elite", help="Sensor model or vendor part code")
    parser.add_argument("--device-id", type=int, default=None, help="Optional GEN4 UART device ID (auto-probed if omitted)")
    parser.add_argument("--calibrate", action="store_true", help="Zero-calibrate PaXini sensor before streaming")
    parser.add_argument("--duration", type=float, default=None, help="Optional live capture duration in seconds")
    parser.add_argument("--csv", type=Path, default=None, help="Input CSV path for --mode csv")
    parser.add_argument("--record", type=Path, default=None, help="Optional path to save raw tactile frames CSV")
    parser.add_argument("--report-jsonl", type=Path, default=None, help="Optional JSONL file to append QA verdicts")
    args = parser.parse_args(argv)

    profiles = load_bread_profiles()
    if args.bread_type not in profiles:
        parser.error(f"Unknown --bread-type {args.bread_type!r}. Choices: {list(profiles)}")
    profile = profiles[args.bread_type]

    results: List[BreadQAResult] = []

    if args.mode == "sim" and args.demo_all:
        conditions = [
            "fresh_optimal",
            "day_old",
            "stale_hard",
            "underbaked_soggy",
            "overbaked_brittle",
            "hollow_uneven",
        ]
        print(f"=== PaXini Bread QA Demo ({profile.display_name}) ===")
        for idx, cond in enumerate(conditions, start=1):
            frames = simulate_bread_press(condition=cond, seed=100 + idx)
            feats = extract_bread_features(frames)
            res = evaluate_bread_qa(feats, profile, sample_id=f"sim_{idx:02d}_{cond}")
            print_result(res)
            results.append(res)
    else:
        if args.mode == "sim":
            stream: Iterator[TactileFrame] = iter(simulate_bread_press(condition=args.condition))
        elif args.mode == "csv":
            if args.csv is None:
                parser.error("--csv is required when --mode csv")
            stream = iter_csv_frames(args.csv)
        elif args.mode == "gen4":
            stream = iter_gen4_frames(
                args.port,
                sensor_model=args.sensor,
                device_id=args.device_id,
                calibrate=args.calibrate,
                duration_s=args.duration,
            )
        elif args.mode == "high-speed":
            stream = iter_high_speed_frames(args.port, calibrate=args.calibrate, duration_s=args.duration)
        else:
            stream = iter_serial_converter_frames(
                args.port, sensor_part_code=args.sensor, calibrate=args.calibrate, duration_s=args.duration
            )

        segmenter = ContactSegmenter()
        recorded: List[TactileFrame] = []
        sample_idx = 0
        print(f"=== PaXini Bread QA Live Engine ({args.mode} | {profile.display_name}) ===")
        try:
            for frame in stream:
                if args.record is not None:
                    recorded.append(frame)
                cycle = segmenter.push(frame)
                if cycle is not None:
                    sample_idx += 1
                    feats = extract_bread_features(cycle)
                    res = evaluate_bread_qa(
                        feats,
                        profile,
                        sample_id=f"loaf_{sample_idx:03d}",
                        sensor_variant=cycle[0].sensor_variant,
                    )
                    print_result(res)
                    results.append(res)
        except KeyboardInterrupt:
            print("\nStopped by user.")

        if args.record is not None and recorded:
            save_frames_csv(recorded, args.record)
            print(f"Saved {len(recorded)} frames to {args.record}")

    if args.report_jsonl is not None and results:
        args.report_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.report_jsonl.open("a", encoding="utf-8") as fh:
            for res in results:
                fh.write(json.dumps(asdict(res)) + "\n")
        print(f"Appended {len(results)} QA reports to {args.report_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
