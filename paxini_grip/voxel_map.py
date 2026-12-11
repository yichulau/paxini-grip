"""Pure-touch 2-Stage Column-Carving 3D Bread Voxel Map & Open-Set Bread Gate.

Stage 1 — Open-Set Bread Gate ("Is this actually bread?"):
  Evaluates every touch BEFORE carving the 3D voxel map or running QA:
  - Physics sanity gates reject brief taps (<0.22 s), rigid surfaces (desk/phone/metal),
    and low-hysteresis elastic pokes (human finger / rubber).
  - When calibrated on real hardware (`paxini-grip calibrate-gate` -> `data/bread_gate.json`),
    uses **pooled-variance, Fisher-weighted distance** (robust median + MAD statistics) so
    features that genuinely separate bread from finger/desk (e.g. hysteresis %, compliance
    mm²/N, 85-taxel CV) dominate and variable human squeeze strength never biases the gate.

Stage 2 — Column-Carving 3D Bread Voxel Map & Online Bread-Type / QA Classifier:
  Inspired by DimensionalOS's column-carving voxel map strategy:
  - Uses scale-invariant compliance (Area mm² / Force N), relative-threshold loading-phase
    91 Hz crust crackle drops (0..argmax(Fz)), loading/unloading hysteresis %, steady-hold
    relaxation %, shear ratio μ, and 85-taxel CV.
  - Accumulates carved evidence to converge on Bread Type + Whole-Loaf QA + Defect Location.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import count_drops

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "unexplored": (58, 68, 82),
    "fresh_crispy": (46, 204, 113),      # emerald green: crisp crackle + airy spring
    "fresh_soft": (56, 189, 248),        # cyan: soft airy bun/crumb
    "stale_hard": (239, 68, 68),         # coral red: hardened / leathery crust
    "underbaked_gummy": (245, 158, 11),  # amber: gummy / high-shear / stays dented
    "hollow_void": (139, 92, 246),       # violet: local hollow cavity / collapse
}

# Scale-invariant bread prototypes (rely on compliance mm²/N, crackle drops, shear μ, hysteresis %
# rather than raw squeeze force which varies wildly from person to person on a handheld glove).
DEFAULT_BREAD_PROFILES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "Crusty Baguette / Bánh Mì": {
        "compliance_mm2_per_n": (45.0, 20.0),
        "crackle_drops": (3.5, 2.0),
        "shear_ratio_mu": (0.45, 0.25),
        "hysteresis_pct": (24.0, 12.0),
    },
    "Soft Milk Bun / Brioche": {
        "compliance_mm2_per_n": (95.0, 32.0),
        "crackle_drops": (0.2, 0.6),
        "shear_ratio_mu": (0.25, 0.18),
        "hysteresis_pct": (22.0, 12.0),
    },
    "Dense Sourdough / Rustic": {
        "compliance_mm2_per_n": (26.0, 12.0),
        "crackle_drops": (1.2, 1.0),
        "shear_ratio_mu": (0.65, 0.28),
        "hysteresis_pct": (20.0, 12.0),
    },
    "Flaky Pastry / Croissant": {
        "compliance_mm2_per_n": (75.0, 28.0),
        "crackle_drops": (5.0, 2.5),
        "shear_ratio_mu": (0.30, 0.20),
        "hysteresis_pct": (38.0, 14.0),
    },
}

# Features used by the Stage-1 Open-Set Bread Gate (intentionally focused on scale-invariant
# material physics so squeezing lightly or hard still classifies reliably!)
GATE_FEATURE_KEYS: Tuple[str, ...] = (
    "compliance_mm2_per_n",
    "hysteresis_pct",
    "taxel_cv",
    "crackle_drops",
    "shear_ratio_mu",
    "spatial_roughness",
    "relax_pct",
    "rise_time_s",
)

GATE_MIN_STD: Dict[str, float] = {
    "compliance_mm2_per_n": 10.0,
    "hysteresis_pct": 5.0,
    "taxel_cv": 0.06,
    "crackle_drops": 0.8,
    "shear_ratio_mu": 0.10,
    "spatial_roughness": 0.25,
    "relax_pct": 5.0,
    "rise_time_s": 0.08,
}


@dataclass
class FingerTouchFeatures:
    """Scale-invariant tactile summary of one fingertip's contact episode."""

    finger_name: str
    peak_fz_n: float
    peak_kpa: float
    contact_area_mm2: float
    compliance_mm2_per_n: float
    crackle_drops: float
    shear_ratio_mu: float
    relax_pct: float = float("nan")
    taxel_cv: float = float("nan")
    hysteresis_pct: float = float("nan")
    contact_duration_s: float = float("nan")
    rise_time_s: float = float("nan")
    spatial_roughness: float = float("nan")
    mean_fx_n: float = 0.0
    mean_fy_n: float = 0.0
    springback_pct: float = float("nan")

    def to_dict(self) -> Dict[str, float]:
        return {
            "peak_fz_n": self.peak_fz_n,
            "peak_kpa": self.peak_kpa,
            "contact_area_mm2": self.contact_area_mm2,
            "compliance_mm2_per_n": self.compliance_mm2_per_n,
            "crackle_drops": self.crackle_drops,
            "shear_ratio_mu": self.shear_ratio_mu,
            "relax_pct": self.relax_pct,
            "taxel_cv": self.taxel_cv,
            "hysteresis_pct": self.hysteresis_pct,
            "springback_pct": self.springback_pct,
            "contact_duration_s": self.contact_duration_s,
            "rise_time_s": self.rise_time_s,
            "spatial_roughness": self.spatial_roughness,
        }


@dataclass
class BreadGateResult:
    """Output of Stage-1 open-set Bread vs. Not-Bread detection."""

    is_bread: bool
    bread_prob: float        # 0.0 .. 1.0
    category: str            # "Bread" or rejection class ("Finger / Non-Bread", "Rigid Surface", etc.)
    reason: str
    d_bread: float = float("nan")
    d_nonbread: float = float("nan")
    calibrated: bool = False


@dataclass
class BreadGate:
    """Stage-1 open-set detector that filters out non-bread touches before mapping/QA.

    Uses **pooled-variance, Fisher-weighted distance** when calibrated on real hardware
    so high-variance features never hide strong separators (like hysteresis %, compliance
    mm²/N, and 85-taxel CV).
    """

    enabled: bool = True
    max_bread_z: float = 2.8
    min_bread_prob: float = 0.55
    bread_stats: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    nonbread_stats: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)

    @property
    def is_calibrated(self) -> bool:
        return bool(self.bread_stats)

    @staticmethod
    def _rms_z_distance(obs: Dict[str, float], stats: Dict[str, Tuple[float, float]]) -> float:
        zs: List[float] = []
        for k, (mu, sd) in stats.items():
            if k not in GATE_FEATURE_KEYS:
                continue
            v = obs.get(k, float("nan"))
            if math.isfinite(v):
                zs.append(abs(v - mu) / max(sd, GATE_MIN_STD.get(k, 1e-3)))
        if not zs:
            return float("nan")
        return float(math.sqrt(float(np.mean(np.square(zs)))))

    @staticmethod
    def _pooled_fisher_distances(
        obs: Dict[str, float],
        bread_stats: Dict[str, Tuple[float, float]],
        nb_stats: Dict[str, Tuple[float, float]],
    ) -> Tuple[float, float, List[str]]:
        """Compare observation against Bread vs Non-Bread using shared pooled variance
        and Fisher separability weights w_k = ((mu_b - mu_nb) / sd_pool)^2.

        Prevents heteroscedastic bias (where one class having larger std always wins)
        and automatically focuses on features that genuinely separate Bread from Finger/Desk.
        """
        num_b = 0.0
        num_nb = 0.0
        w_sum = 0.0
        top_feats: List[Tuple[float, str]] = []

        for k in GATE_FEATURE_KEYS:
            if k not in bread_stats or k not in nb_stats:
                continue
            v = obs.get(k, float("nan"))
            if not math.isfinite(v):
                continue
            mu_b, sd_b = bread_stats[k]
            mu_nb, sd_nb = nb_stats[k]
            floor = GATE_MIN_STD.get(k, 1e-3)
            # Cap outlier stds using floor + robust pooled scale
            sd_pool = max(floor, math.sqrt(0.5 * (sd_b * sd_b + sd_nb * sd_nb)))
            fisher = ((mu_b - mu_nb) / sd_pool) ** 2
            # Give discriminating features high weight, ignore pure-noise features
            w = 0.15 + min(fisher, 6.0)
            zb = min(abs(v - mu_b) / sd_pool, 5.0)
            znb = min(abs(v - mu_nb) / sd_pool, 5.0)
            num_b += w * (zb * zb)
            num_nb += w * (znb * znb)
            w_sum += w
            top_feats.append((fisher, f"{k}={v:.2g}"))

        if w_sum <= 0:
            return float("nan"), float("nan"), []
        top_feats.sort(reverse=True)
        return math.sqrt(num_b / w_sum), math.sqrt(num_nb / w_sum), [s for _, s in top_feats[:3]]

    @staticmethod
    def _aggregate_grasp(feats: Sequence[FingerTouchFeatures]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        keys = (
            "peak_fz_n",
            "peak_kpa",
            "contact_area_mm2",
            "compliance_mm2_per_n",
            "crackle_drops",
            "shear_ratio_mu",
            "relax_pct",
            "taxel_cv",
            "hysteresis_pct",
            "contact_duration_s",
            "rise_time_s",
            "spatial_roughness",
        )
        for k in keys:
            vals = [getattr(f, k) for f in feats if math.isfinite(getattr(f, k))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        cr = [f.crackle_drops for f in feats if math.isfinite(f.crackle_drops)]
        if cr:
            out["crackle_drops"] = float(max(cr))
        return out

    def evaluate(self, feats: Sequence[FingerTouchFeatures]) -> BreadGateResult:
        if not feats:
            return BreadGateResult(False, 0.0, "No Contact", "No fingertip force above threshold", calibrated=self.is_calibrated)

        if not self.enabled:
            return BreadGateResult(True, 1.0, "Bread", "Stage-1 Bread Gate bypassed (--no-gate)", calibrated=self.is_calibrated)

        agg = self._aggregate_grasp(feats)
        dur = agg["contact_duration_s"]
        rise = agg["rise_time_s"]
        comp = agg["compliance_mm2_per_n"]
        crackle = agg["crackle_drops"]
        hyst = agg["hysteresis_pct"]
        relax = agg["relax_pct"]

        # --- Stage 1A: Physical sanity gates ---
        if math.isfinite(dur) and dur < 0.20:
            return BreadGateResult(
                False, 0.05, "Tap / Accidental Touch",
                f"Contact too brief ({dur * 1000:.0f} ms < 200 ms) — squeeze & hold >= 0.4 s",
                calibrated=self.is_calibrated,
            )

        if (
            math.isfinite(rise) and rise < 0.06
            and math.isfinite(comp) and comp < 12.0
            and (not math.isfinite(crackle) or crackle < 1.0)
            and (not math.isfinite(hyst) or hyst < 12.0)
        ):
            return BreadGateResult(
                False, 0.04, "Rigid Surface (Desk / Phone / Metal)",
                f"Instant rigid impact (rise={rise * 1000:.0f} ms, compliance={comp:.0f} mm²/N)",
                calibrated=self.is_calibrated,
            )

        # --- Stage 1B: Calibrated pooled-variance Fisher BreadGate ---
        if self.is_calibrated:
            if self.nonbread_stats:
                best_nb_name = "Non-Bread"
                best_pair: Optional[Tuple[float, float, List[str]]] = None
                for nb_label, nb_stats in self.nonbread_stats.items():
                    db, dnb, cues = self._pooled_fisher_distances(agg, self.bread_stats, nb_stats)
                    if math.isfinite(dnb) and (best_pair is None or dnb < best_pair[1]):
                        best_nb_name = nb_label
                        best_pair = (db, dnb, cues)

                if best_pair is not None:
                    d_b, d_nb, cues = best_pair
                    # Logistic probability from squared Fisher-pooled distance margin
                    margin = 1.25 * (d_nb * d_nb - d_b * d_b)
                    margin = max(-15.0, min(15.0, margin))
                    p_bread = 1.0 / (1.0 + math.exp(-margin))
                    cue_txt = ", ".join(cues)

                    if d_b > self.max_bread_z:
                        return BreadGateResult(
                            False, min(p_bread, 0.25), f"Not Bread (Out-of-Distribution)",
                            f"Far from calibrated bread ({d_b:.2f}σ > {self.max_bread_z:.1f}σ; {cue_txt})",
                            d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                        )
                    if p_bread < self.min_bread_prob:
                        return BreadGateResult(
                            False, p_bread, f"Not Bread ({best_nb_name})",
                            f"Matches '{best_nb_name}' ({d_nb:.2f}σ vs bread {d_b:.2f}σ; {cue_txt})",
                            d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                        )
                    return BreadGateResult(
                        True, p_bread, "Bread",
                        f"Matches calibrated bread ({d_b:.2f}σ vs '{best_nb_name}' {d_nb:.2f}σ; {cue_txt})",
                        d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                    )

            d_b = self._rms_z_distance(agg, self.bread_stats)
            p_bread = float(math.exp(-0.35 * d_b * d_b)) if math.isfinite(d_b) else 0.5
            is_b = math.isfinite(d_b) and d_b <= self.max_bread_z
            return BreadGateResult(
                is_b, p_bread, "Bread" if is_b else "Not Bread (Out-of-Distribution)",
                f"Distance to calibrated bread = {d_b:.2f}σ (limit {self.max_bread_z:.1f}σ)",
                d_bread=d_b, calibrated=True,
            )

        # --- Uncalibrated physics fallback (before `paxini-grip calibrate-gate`) ---
        has_crackle = math.isfinite(crackle) and crackle >= 1.0
        low_hyst = math.isfinite(hyst) and hyst < 10.0
        low_comp = math.isfinite(comp) and comp < 36.0
        if (not has_crackle) and low_hyst and low_comp:
            return BreadGateResult(
                False, 0.14, "Elastic / Finger Touch",
                f"Low hysteresis ({hyst:.0f}%) & low compliance ({comp:.0f} mm²/N) — looks like finger/rubber",
                calibrated=False,
            )

        score = 0.60
        if has_crackle:
            score += 0.18
        if math.isfinite(hyst) and hyst >= 14.0:
            score += 0.14
        if math.isfinite(comp) and comp >= 30.0:
            score += 0.10
        if math.isfinite(relax) and relax >= 10.0:
            score += 0.06
        return BreadGateResult(
            True, min(0.95, score), "Bread",
            "Passed Stage-1 physics gate (run `paxini-grip calibrate-gate` to lock to your sensors)",
            calibrated=False,
        )


def _fit_feature_stats(observations: Sequence[FingerTouchFeatures]) -> Dict[str, Tuple[float, float]]:
    """Robust center + scale (median + 1.4826*MAD) so one noisy squeeze never blows up std."""
    stats: Dict[str, Tuple[float, float]] = {}
    for k in GATE_FEATURE_KEYS:
        vals = np.array([getattr(o, k) for o in observations if math.isfinite(getattr(o, k))], dtype=float)
        if len(vals):
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            sd = max(mad if mad > 0 else float(np.std(vals)), GATE_MIN_STD[k])
            stats[k] = (round(med, 4), round(sd, 4))
    return stats


def save_bread_gate(
    path: Path,
    bread_obs: Sequence[FingerTouchFeatures],
    nonbread_by_label: Dict[str, Sequence[FingerTouchFeatures]],
) -> BreadGate:
    """Persist robust real-hardware Bread vs. Non-Bread gate statistics to JSON."""
    bread_stats = _fit_feature_stats(bread_obs)
    nb_stats = {
        label: _fit_feature_stats(obs)
        for label, obs in nonbread_by_label.items()
        if obs
    }
    payload = {
        "bread": {k: [v[0], v[1]] for k, v in bread_stats.items()},
        "non_bread": {
            lbl: {k: [v[0], v[1]] for k, v in st.items()}
            for lbl, st in nb_stats.items()
        },
        "n_bread": len(bread_obs),
        "n_non_bread": {lbl: len(obs) for lbl, obs in nonbread_by_label.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return BreadGate(bread_stats=bread_stats, nonbread_stats=nb_stats)


def load_bread_gate(path: Optional[Path], *, enabled: bool = True) -> BreadGate:
    if not enabled:
        return BreadGate(enabled=False)
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        b_raw = raw.get("bread", {})
        nb_raw = raw.get("non_bread", {})
        b_stats = {
            k: (float(v[0]), max(float(v[1]), GATE_MIN_STD.get(k, 1e-3)))
            for k, v in b_raw.items()
            if k in GATE_FEATURE_KEYS
        }
        nb_stats = {
            lbl: {
                k: (float(v[0]), max(float(v[1]), GATE_MIN_STD.get(k, 1e-3)))
                for k, v in st.items()
                if k in GATE_FEATURE_KEYS
            }
            for lbl, st in nb_raw.items()
            if isinstance(st, dict) and st
        }
        return BreadGate(enabled=True, bread_stats=b_stats, nonbread_stats=nb_stats)
    return BreadGate(enabled=True)


@dataclass
class VoxelColumn:
    """One vertical column in the 3D column-carving bread voxel grid."""

    ix: int
    iy: int
    x_mm: float
    y_mm: float
    nominal_height_mm: float
    carved_height_mm: float
    state: str = "unexplored"
    updates: int = 0
    peak_fz_n: float = float("nan")
    peak_kpa: float = float("nan")
    compliance_mm2_per_n: float = float("nan")
    crackle_drops: float = float("nan")
    shear_ratio_mu: float = float("nan")
    taxel_cv: float = float("nan")
    last_finger: str = ""


def extract_finger_touch_features(
    finger_name: str,
    samples: Sequence[Tuple[float, ...]],
    *,
    crackle_thr_n: Optional[float] = None,
) -> Optional[FingerTouchFeatures]:
    """Extract scale-invariant touch features from a sequence of frames for one fingertip.

    Accepted tuple layouts:
      - 6-tuple: ``(fx_n, fy_n, fz_n, area_mm2, peak_kpa, taxel_cv)``
      - 8-tuple: ``(fx_n, fy_n, fz_n, area_mm2, peak_kpa, taxel_cv, t_s, spatial_roughness)``
    """
    if not samples:
        return None
    arr = np.asarray(samples, dtype=float)
    fx, fy, fz = arr[:, 0], arr[:, 1], arr[:, 2]
    area = arr[:, 3]
    kpa = arr[:, 4]
    tcv = arr[:, 5]
    ts = arr[:, 6] if arr.shape[1] >= 7 else None
    rough = arr[:, 7] if arr.shape[1] >= 8 else None

    peak_idx = int(np.nanargmax(fz))
    peak_fz = float(fz[peak_idx])
    if peak_fz < 0.08:
        return None

    # Use values near the peak window for stable compliance & shear (avoids noisy tail frames)
    hi_mask = fz >= 0.70 * peak_fz
    peak_area = float(np.nanmedian(area[hi_mask])) if np.any(hi_mask) else float(np.nanmax(area))
    peak_kpa = float(np.nanmax(kpa))
    peak_shear = float(np.nanmax(np.hypot(fx[hi_mask], fy[hi_mask]))) if np.any(hi_mask) else float(np.nanmax(np.hypot(fx, fy)))
    compliance = peak_area / max(peak_fz, 0.15)
    shear_mu = peak_shear / max(peak_fz, 0.15)

    # Strictly loading-phase (0..peak_idx) crust micro-fracture drop count with relative threshold
    # so 0.2 N hand tremor on a 10 N finger squeeze doesn't count as 15 crust fractures!
    thr = crackle_thr_n if crackle_thr_n is not None else max(0.30, 0.06 * peak_fz)
    loading = fz[: peak_idx + 1]
    if len(loading) >= 5:
        pad = np.pad(loading, 2, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
        crackle = float(len(count_drops(med, thr=thr)))
    else:
        crackle = 0.0

    # Steady-hold viscoelastic relaxation ONLY on the top plateau (>= 75% of peak, excluding unloading ramp!)
    relax_pct = float("nan")
    post = fz[peak_idx:]
    plateau_end = int(np.argmax(post < 0.72 * peak_fz)) if np.any(post < 0.72 * peak_fz) else len(post)
    plateau = post[:plateau_end]
    if len(plateau) >= 15 and peak_fz > 0.2:
        f_start = float(np.nanmean(plateau[:3]))
        f_end = float(np.nanmean(plateau[-3:]))
        if f_start > 0.1:
            relax_pct = float(np.clip(100.0 * (f_start - f_end) / f_start, 0.0, 100.0))

    # Normalized loading vs. unloading hysteresis & elastic bounce-back (springiness %)
    hysteresis_pct = float("nan")
    springback_pct = float("nan")
    load_active = loading[loading >= 0.15 * peak_fz]
    unload_active = post[post >= 0.15 * peak_fz]
    if len(load_active) >= 3 and len(unload_active) >= 3:
        q = np.linspace(0.0, 1.0, 20)
        f_load_q = np.interp(q, np.linspace(0.0, 1.0, len(load_active)), load_active)
        f_unload_q = np.interp(q, np.linspace(0.0, 1.0, len(unload_active)), unload_active[::-1])
        a_load = float(np.mean(f_load_q))
        a_unload = float(np.mean(f_unload_q))
        if a_load > 0.05:
            hysteresis_pct = float(np.clip(100.0 * (a_load - a_unload) / a_load, 0.0, 100.0))
            springback_pct = float(np.clip(100.0 * (a_unload / a_load), 0.0, 100.0))

    # Timing features (duration & 10%->90% rise time)
    contact_duration_s = float("nan")
    rise_time_s = float("nan")
    if ts is not None and len(ts) >= 2 and np.isfinite(ts).all():
        contact_duration_s = float(max(0.0, ts[-1] - ts[0]))
        above_10 = np.flatnonzero(loading >= 0.10 * peak_fz)
        above_90 = np.flatnonzero(loading >= 0.90 * peak_fz)
        if len(above_10) and len(above_90):
            rise_time_s = float(max(0.0, ts[above_90[0]] - ts[above_10[0]]))

    finite_tcv = tcv[hi_mask & np.isfinite(tcv)] if np.any(hi_mask) else tcv[np.isfinite(tcv)]
    mean_tcv = float(np.median(finite_tcv)) if len(finite_tcv) else float("nan")

    mean_rough = float("nan")
    if rough is not None:
        fr = rough[hi_mask & np.isfinite(rough)] if np.any(hi_mask) else rough[np.isfinite(rough)]
        if len(fr):
            mean_rough = float(np.median(fr))

    return FingerTouchFeatures(
        finger_name=finger_name,
        peak_fz_n=peak_fz,
        peak_kpa=peak_kpa,
        contact_area_mm2=peak_area,
        compliance_mm2_per_n=compliance,
        crackle_drops=crackle,
        shear_ratio_mu=shear_mu,
        relax_pct=relax_pct,
        taxel_cv=mean_tcv,
        hysteresis_pct=hysteresis_pct,
        contact_duration_s=contact_duration_s,
        rise_time_s=rise_time_s,
        spatial_roughness=mean_rough,
        mean_fx_n=float(np.nanmean(fx)),
        mean_fy_n=float(np.nanmean(fy)),
        springback_pct=springback_pct,
    )


def classify_column_state(feat: FingerTouchFeatures) -> str:
    """Bakery Functional Test (Press/Pinch & Bounce-Back) texture classification.

    - Good Fresh Bread: yields smoothly under press AND bounces back elastically (>= 48%).
    - Gummy / Underbaked: collapses plastically (poor bounce-back < 48% or heavy creep >= 28%).
    - Stale / Hard: refuses to compress (< 22 mm²/N) with zero crisp crust crackle.
    - Hollow / Void: uneven 85-taxel drop-out (taxel_cv >= 1.15) or collapse under light load.
    """
    sb = feat.springback_pct
    if math.isnan(sb) and not math.isnan(feat.hysteresis_pct):
        sb = float(np.clip(100.0 - feat.hysteresis_pct, 0.0, 100.0))

    if not math.isnan(feat.taxel_cv) and feat.taxel_cv >= 1.15:
        return "hollow_void"
    if feat.compliance_mm2_per_n >= 145.0 and feat.peak_fz_n < 1.1:
        return "hollow_void"
    if (
        (not math.isnan(feat.relax_pct) and feat.relax_pct >= 28.0)
        or (not math.isnan(sb) and sb < 48.0 and feat.crackle_drops < 1.0)
    ):
        return "underbaked_gummy"
    # Stale / rock-hard: refuses to conform to the 85-taxel dome (< 10 mm²/N) with zero crust crackle
    if feat.crackle_drops < 1.0 and feat.compliance_mm2_per_n < 10.0:
        return "stale_hard"
    if feat.crackle_drops >= 1.0:
        return "fresh_crispy"
    return "fresh_soft"


def load_profiles(path: Optional[Path]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    profiles = {k: dict(v) for k, v in DEFAULT_BREAD_PROFILES.items()}
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for label, feats in raw.items():
            if isinstance(feats, dict) and feats:
                profiles[label] = {fk: (float(val[0]), max(float(val[1]), 1e-3)) for fk, val in feats.items()}
    return profiles


def save_calibrated_profile(
    path: Path,
    label: str,
    observations: Sequence[FingerTouchFeatures],
) -> Dict[str, Tuple[float, float]]:
    existing: Dict[str, Dict[str, List[float]]] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    keys = ("compliance_mm2_per_n", "crackle_drops", "shear_ratio_mu", "hysteresis_pct")
    proto: Dict[str, List[float]] = {}
    for k in keys:
        vals = np.array([getattr(o, k) for o in observations if math.isfinite(getattr(o, k))], dtype=float)
        if len(vals):
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            sd = max(mad if mad > 0 else float(np.std(vals)), GATE_MIN_STD[k])
            proto[k] = [round(med, 4), round(sd, 4)]
    existing[label] = proto
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {k: (v[0], v[1]) for k, v in proto.items()}


def finger_anatomical_offsets(n_fingers: int, pinch: bool = False) -> List[Tuple[float, float]]:
    if n_fingers == 1:
        return [(0.0, 0.0)]
    if n_fingers == 2:
        return [(0.0, -16.0), (0.0, 14.0)] if pinch else [(-13.0, 0.0), (13.0, 0.0)]
    if n_fingers == 3:
        return [(-22.0, 4.0), (0.0, 6.0), (22.0, 4.0)]
    base = [
        (0.0, -18.0),    # Thumb (opposing side/wall)
        (-22.0, 12.0),   # Index
        (0.0, 14.0),     # Middle
        (22.0, 12.0),    # Ring
    ]
    while len(base) < n_fingers:
        base.append((22.0 + 18.0 * (len(base) - 3), 10.0))
    return base[:n_fingers]


@dataclass
class ColumnCarvingBreadMap:
    """2-Stage 3D Column-Carving Bread Voxel Map (Stage-1 BreadGate + Stage-2 Voxel QA)."""

    length_mm: float = 180.0
    width_mm: float = 65.0
    height_mm: float = 42.0
    voxel_mm: float = 5.0
    footprint_radius_mm: float = 11.0
    profiles: Dict[str, Dict[str, Tuple[float, float]]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_BREAD_PROFILES.items()}
    )
    bread_gate: BreadGate = field(default_factory=BreadGate)

    columns: List[VoxelColumn] = field(init=False)
    grasp_count: int = field(default=0, init=False)
    rejected_touches: int = field(default=0, init=False)
    cursor_x_mm: float = field(default=30.0, init=False)
    touch_history: List[FingerTouchFeatures] = field(default_factory=list, init=False)
    last_gate: Optional[BreadGateResult] = field(default=None, init=False)
    shape_kind: str = field(default="elongated", init=False)
    shape_from_vision: bool = field(default=False, init=False)
    unexplored_rgb: Tuple[int, int, int] = field(default=(82, 74, 66), init=False)
    _log_posteriors: Dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.columns = []
        nx = max(1, int(round(self.length_mm / self.voxel_mm)))
        ny = max(1, int(round(self.width_mm / self.voxel_mm)))
        half_l = self.length_mm / 2.0
        half_w = self.width_mm / 2.0
        for ix in range(nx):
            x = (ix + 0.5) * self.voxel_mm
            u = (x - half_l) / max(half_l, 1e-6)
            for iy in range(ny):
                y = (iy + 0.5) * self.voxel_mm - half_w
                v = y / max(half_w, 1e-6)
                r2 = (abs(u) ** 2.6) + (v ** 2)
                if r2 > 1.02:
                    continue
                arch = max(0.30, math.sqrt(max(0.0, 1.0 - 0.85 * min(1.0, r2))))
                nom_h = self.height_mm * arch
                self.columns.append(
                    VoxelColumn(
                        ix=ix,
                        iy=iy,
                        x_mm=x,
                        y_mm=y,
                        nominal_height_mm=nom_h,
                        carved_height_mm=nom_h,
                    )
                )
        self.grasp_count = 0
        self.rejected_touches = 0
        self.cursor_x_mm = self.length_mm * 0.25
        self.touch_history = []
        self.last_gate = None
        self.shape_kind = "elongated"
        self.shape_from_vision = False
        self.unexplored_rgb = STATE_COLORS["unexplored"]
        self._log_posteriors = {name: 0.0 for name in self.profiles}

    def set_shape_from_vision(
        self,
        silhouette_mask: np.ndarray,
        *,
        length_mm: float,
        width_mm: float,
        height_mm: float,
        shape_kind: str = "elongated",
        crust_rgb: Optional[Tuple[int, int, int]] = None,
    ) -> int:
        """Rebuild the 3D column grid to match the real bread's silhouette, size, and crust tone.

        Preserves existing carved tactile states if the user already started mapping; otherwise
        sculpts a fresh high-resolution 3D bread mesh matching the exact camera contour.
        """
        l_mm = float(np.clip(length_mm, 35.0, 320.0))
        w_mm = float(np.clip(width_mm, 25.0, 220.0))
        h_mm = float(np.clip(height_mm, 12.0, 110.0))

        # Adaptive voxel pitch keeps ~28 columns along the longest axis for crisp detail at ANY bread size
        vox = float(np.clip(max(l_mm, w_mm) / 28.0, 2.2, 6.5))
        nx = max(8, int(round(l_mm / vox)))
        ny = max(6, int(round(w_mm / vox)))

        # Downsample binary silhouette mask to (ny, nx)
        mask_bin = (np.asarray(silhouette_mask) > 0).astype(np.uint8)
        try:
            import cv2

            grid_mask = cv2.resize(mask_bin * 255, (nx, ny), interpolation=cv2.INTER_AREA) > 96
            # Distance from real bread contour edge -> realistic 3D dome/slice elevation!
            dt = cv2.distanceTransform(grid_mask.astype(np.uint8), cv2.DIST_L2, 3)
            dt_max = float(dt.max())
            dist_norm = (dt / dt_max) if dt_max > 1e-6 else np.ones((ny, nx), dtype=float)
        except ImportError:
            # Pure-NumPy fallback resize + radial distance
            ys = np.linspace(0, mask_bin.shape[0] - 1, ny).astype(int)
            xs = np.linspace(0, mask_bin.shape[1] - 1, nx).astype(int)
            grid_mask = mask_bin[np.ix_(ys, xs)] > 0
            yy, xx = np.mgrid[0:ny, 0:nx]
            yn = (yy + 0.5) / ny * 2.0 - 1.0
            xn = (xx + 0.5) / nx * 2.0 - 1.0
            dist_norm = np.clip(1.0 - np.hypot(xn, yn), 0.0, 1.0)

        # Ensure we never create an empty grid
        if int(np.count_nonzero(grid_mask)) < max(8, int(0.10 * nx * ny)):
            yy, xx = np.mgrid[0:ny, 0:nx]
            yn = (yy + 0.5) / ny * 2.0 - 1.0
            xn = (xx + 0.5) / nx * 2.0 - 1.0
            grid_mask = (xn * xn + yn * yn) <= 0.92
            dist_norm = np.clip(1.0 - np.hypot(xn, yn), 0.0, 1.0)

        self.length_mm = l_mm
        self.width_mm = w_mm
        self.height_mm = h_mm
        self.voxel_mm = vox
        self.footprint_radius_mm = float(np.clip(min(l_mm, w_mm) * 0.23, 6.0, 15.0))
        self.shape_kind = shape_kind
        self.shape_from_vision = True
        if crust_rgb is not None:
            # Tasteful warm crust base tone (slightly muted so bright QA state colors POP)
            r, g, b = crust_rgb
            self.unexplored_rgb = (
                int(np.clip(0.55 * r + 0.45 * 92, 45, 195)),
                int(np.clip(0.55 * g + 0.45 * 74, 38, 168)),
                int(np.clip(0.55 * b + 0.45 * 52, 28, 135)),
            )

        half_w = w_mm / 2.0
        new_cols: List[VoxelColumn] = []
        for ix in range(nx):
            x = (ix + 0.5) * vox
            for iy in range(ny):
                if not grid_mask[iy, ix]:
                    continue
                # Camera top (iy=0) -> +y (back), camera bottom (iy=ny-1) -> -y (front)
                y = half_w - (iy + 0.5) * vox
                d = float(np.clip(dist_norm[iy, ix], 0.0, 1.0))
                if shape_kind == "slice":
                    # Flat-topped sliced bread crumb with slight crust bevel at rim
                    profile = 0.80 + 0.20 * math.sqrt(d)
                elif shape_kind == "rectangular":
                    profile = 0.70 + 0.30 * (d ** 0.35)
                else:
                    # Domed bakery arch (baguette, roll, croissant, boule)
                    profile = 0.36 + 0.64 * (d ** 0.45)
                nom_h = max(6.0, h_mm * profile)
                new_cols.append(
                    VoxelColumn(
                        ix=ix,
                        iy=iy,
                        x_mm=x,
                        y_mm=y,
                        nominal_height_mm=nom_h,
                        carved_height_mm=nom_h,
                    )
                )

        self.columns = new_cols
        self.cursor_x_mm = l_mm * 0.5
        return len(self.columns)

    def _carve_patch(self, cx_mm: float, cy_mm: float, feat: FingerTouchFeatures) -> int:
        state = classify_column_state(feat)
        indent_frac = float(np.clip(feat.compliance_mm2_per_n / 180.0, 0.05, 0.58))
        if state == "hollow_void":
            indent_frac = max(indent_frac, 0.52)
        elif state == "stale_hard":
            indent_frac = min(indent_frac, 0.14)

        r2_max = self.footprint_radius_mm ** 2
        carved = 0
        for col in self.columns:
            dx = col.x_mm - cx_mm
            dy = col.y_mm - cy_mm
            d2 = dx * dx + dy * dy
            if d2 <= r2_max:
                falloff = math.cos(0.5 * math.pi * math.sqrt(d2) / self.footprint_radius_mm)
                col.carved_height_mm = max(6.0, col.nominal_height_mm * (1.0 - indent_frac * (0.45 + 0.55 * falloff)))
                col.state = state
                col.updates += 1
                col.peak_fz_n = feat.peak_fz_n
                col.peak_kpa = feat.peak_kpa
                col.compliance_mm2_per_n = feat.compliance_mm2_per_n
                col.crackle_drops = feat.crackle_drops
                col.shear_ratio_mu = feat.shear_ratio_mu
                col.taxel_cv = feat.taxel_cv
                col.last_finger = feat.finger_name
                carved += 1
        return carved

    def _update_bayesian_posteriors(self, feat: FingerTouchFeatures) -> None:
        obs = feat.to_dict()
        for bread_name, proto in self.profiles.items():
            ll = 0.0
            for k, (mu, sd) in proto.items():
                val = obs.get(k, float("nan"))
                if not math.isfinite(val):
                    continue
                z = (val - mu) / max(sd, 1e-3)
                ll += -0.5 * min(z * z, 9.0) - math.log(max(sd, 1e-3))
            self._log_posteriors[bread_name] = self._log_posteriors.get(bread_name, 0.0) + ll * 0.65

    def record_grasp(
        self,
        finger_features: Sequence[FingerTouchFeatures],
        *,
        all_finger_names: Sequence[str],
        pinch: bool = False,
        advance_step_mm: Optional[float] = None,
        override_xy_mm: Optional[Tuple[float, float]] = None,
        vision_confirmed_bread: bool = False,
    ) -> Dict[str, object]:
        if not finger_features:
            return self.summary()

        gate_res = self.bread_gate.evaluate(finger_features)
        # When Gemini Vision + ROI contact confirmed a real touch ON the bread, accept any
        # firm press/pinch (>= 100 ms, >= 0.45 N) so real bread QA grades accurately (including
        # thin slices and rock-hard stale crusts). Reject tiny noise flickers.
        if vision_confirmed_bread and not gate_res.is_bread:
            max_dur = max(
                (f.contact_duration_s for f in finger_features if math.isfinite(f.contact_duration_s)),
                default=0.3,
            )
            max_fz = max((f.peak_fz_n for f in finger_features), default=0.0)
            if max_dur >= 0.10 and max_fz >= 0.45:
                gate_res = BreadGateResult(
                    True, max(0.88, gate_res.bread_prob), "Bread (Vision + Paxini)",
                    f"Vision confirmed bread + Paxini measured press ({max_fz:.2f} N, {max_dur * 1000:.0f} ms)",
                    d_bread=gate_res.d_bread, d_nonbread=gate_res.d_nonbread, calibrated=gate_res.calibrated,
                )
            else:
                gate_res = BreadGateResult(
                    False, 0.10, "Light Brush / Glitch — Press Firmly",
                    f"Too light/brief ({max_fz:.2f} N, {max_dur * 1000:.0f} ms) — press & release bread firmly",
                    d_bread=gate_res.d_bread, d_nonbread=gate_res.d_nonbread, calibrated=gate_res.calibrated,
                )

        self.last_gate = gate_res
        if not gate_res.is_bread:
            self.rejected_touches += 1
            out = self.summary()
            out["last_carved_cols"] = 0
            return out

        offsets = finger_anatomical_offsets(len(all_finger_names), pinch=pinch)
        # Scale finger spread down gracefully on small slices/rolls so contacts land inside the silhouette
        spread_scale = float(np.clip(min(self.length_mm, self.width_mm) / 65.0, 0.35, 1.0)) if override_xy_mm is not None else 1.0
        offset_map = {n: (dx * spread_scale, dy * spread_scale) for n, (dx, dy) in zip(all_finger_names, offsets)}

        x_center = float(np.clip(override_xy_mm[0], 4.0, self.length_mm - 4.0)) if override_xy_mm is not None else self.cursor_x_mm
        y_shift = float(np.clip(override_xy_mm[1], -self.width_mm * 0.46, self.width_mm * 0.46)) if override_xy_mm is not None else 0.0
        if override_xy_mm is not None:
            self.cursor_x_mm = x_center

        carved_cols = 0
        # Only carve with fingers that actually carried load (>= 35% of primary finger Fz),
        # so a lightly grazing secondary fingertip never corrupts the QA state!
        max_fz = max((f.peak_fz_n for f in finger_features), default=0.0)
        load_feats = [f for f in finger_features if f.peak_fz_n >= max(0.20, 0.35 * max_fz)] or list(finger_features)
        for feat in load_feats:
            dx, dy = offset_map.get(feat.finger_name, (0.0, 0.0))
            carved_cols += self._carve_patch(x_center + dx, y_shift + dy, feat)
            self.touch_history.append(feat)
            self._update_bayesian_posteriors(feat)

        self.grasp_count += 1

        if override_xy_mm is None:
            step = advance_step_mm if advance_step_mm is not None else (54.0 if len(all_finger_names) >= 3 else 46.0)
            next_x = self.cursor_x_mm + step
            if next_x > self.length_mm - 22.0:
                next_x = 30.0
            self.cursor_x_mm = next_x

        out = self.summary()
        out["last_grasp_x_mm"] = x_center
        out["last_carved_cols"] = carved_cols
        return out

    def glide_step(
        self,
        finger_features: Sequence[FingerTouchFeatures],
        *,
        all_finger_names: Sequence[str],
        dt_s: float,
        pinch: bool = False,
        nominal_speed_mm_s: float = 32.0,
    ) -> Dict[str, object]:
        if not finger_features:
            return self.summary()

        mean_fx = float(np.mean([f.mean_fx_n for f in finger_features]))
        direction = -1.0 if mean_fx > 0.25 else 1.0
        self.cursor_x_mm = float(np.clip(self.cursor_x_mm + direction * nominal_speed_mm_s * dt_s, 18.0, self.length_mm - 18.0))

        offsets = finger_anatomical_offsets(len(all_finger_names), pinch=pinch)
        offset_map = dict(zip(all_finger_names, offsets))
        for feat in finger_features:
            dx, dy = offset_map.get(feat.finger_name, (0.0, 0.0))
            self._carve_patch(self.cursor_x_mm + dx, dy, feat)
            self.touch_history.append(feat)
            self._update_bayesian_posteriors(feat)

        return self.summary()

    def bread_type_probabilities(self) -> Dict[str, float]:
        names = list(self.profiles.keys())
        if not self.touch_history:
            return {n: 1.0 / len(names) for n in names}
        logs = np.array([self._log_posteriors.get(n, 0.0) for n in names], dtype=float)
        logs -= logs.max()
        exps = np.exp(logs)
        probs = exps / max(float(exps.sum()), 1e-12)
        return {n: float(p) for n, p in zip(names, probs)}

    def summary(self) -> Dict[str, object]:
        total = len(self.columns)
        explored = [c for c in self.columns if c.updates > 0]
        coverage_pct = 100.0 * len(explored) / max(1, total)

        probs = self.bread_type_probabilities()
        top_bread, top_prob = max(probs.items(), key=lambda kv: kv[1])

        gate = self.last_gate
        gate_is_bread = gate.is_bread if gate is not None else None
        gate_prob_pct = (gate.bread_prob * 100.0) if gate is not None else 0.0
        gate_category = gate.category if gate is not None else "Waiting"
        gate_reason = gate.reason if gate is not None else "Touch bread (hold >= 0.4 s) for Stage-1 verification"

        if not explored:
            if gate is not None and not gate.is_bread:
                qa_code = "NOT_BREAD"
                qa_label = f"NOT BREAD — {gate.category}"
                qa_action = "Ignored (map untouched) — touch real bread to start QA"
            else:
                qa_code = "WAIT"
                qa_label = "READY — Waiting for confirmed bread touch"
                qa_action = "Squeeze & hold real bread (>= 0.4 s) to pass Stage-1 Bread Gate"
            return {
                "coverage_pct": 0.0,
                "explored_cols": 0,
                "total_cols": total,
                "grasp_count": self.grasp_count,
                "rejected_touches": self.rejected_touches,
                "cursor_x_mm": self.cursor_x_mm,
                "gate_is_bread": gate_is_bread,
                "gate_prob_pct": gate_prob_pct,
                "gate_category": gate_category,
                "gate_reason": gate_reason,
                "gate_calibrated": self.bread_gate.is_calibrated,
                "bread_type": "Not Bread / Unconfirmed",
                "bread_confidence_pct": 0.0,
                "bread_probs": probs,
                "qa_code": qa_code,
                "qa_label": qa_label,
                "qa_action": qa_action,
                "defect_zone": "None",
                "spatial_cv": float("nan"),
                "mean_crackle": float("nan"),
                "mean_compliance": float("nan"),
            }

        counts: Dict[str, int] = {}
        for c in explored:
            counts[c.state] = counts.get(c.state, 0) + 1
        n_exp = len(explored)

        comps = np.array([c.compliance_mm2_per_n for c in explored], dtype=float)
        spatial_cv = float(np.nanstd(comps) / np.nanmean(comps)) if np.nanmean(comps) > 1.0 else float("nan")
        mean_crackle = float(np.nanmean([c.crackle_drops for c in explored]))
        mean_comp = float(np.nanmean(comps))

        def _zone_text(state_name: str) -> str:
            xs = [c.x_mm for c in explored if c.state == state_name]
            if not xs:
                return "None"
            xm = float(np.mean(xs))
            zone = "Left End" if xm < self.length_mm / 3 else ("Center" if xm < 2 * self.length_mm / 3 else "Right End")
            return f"{zone} (x ≈ {xm:.0f} mm)"

        void_frac = counts.get("hollow_void", 0) / n_exp
        gummy_frac = counts.get("underbaked_gummy", 0) / n_exp
        stale_frac = counts.get("stale_hard", 0) / n_exp

        if void_frac >= 0.22 or (not math.isnan(spatial_cv) and spatial_cv >= 0.58 and self.grasp_count >= 3):
            qa_code = "WARN"
            qa_label = "WARN — Internal Hollow / Uneven Crumb"
            defect_zone = _zone_text("hollow_void") if void_frac > 0 else "Across loaf (high spatial variance)"
            qa_action = f"Check proofer/mixer — localized softness/void at {defect_zone}"
        elif gummy_frac >= 0.30:
            qa_code = "ALERT"
            qa_label = "ALERT — Poor Bounce-Back / Gummy Crumb"
            defect_zone = _zone_text("underbaked_gummy")
            qa_action = f"Crumb stayed squished — check bake time at {defect_zone}"
        elif stale_frac >= 0.30:
            qa_code = "REJECT"
            qa_label = "REJECT — Stale / Hard Crust"
            defect_zone = _zone_text("stale_hard")
            qa_action = f"Refused to compress — shelf-life risk at {defect_zone}"
        else:
            qa_code = "PASS"
            qa_label = "PASS — Fresh Press & Bounce-Back"
            defect_zone = "None"
            qa_action = "Release batch — uniform elastic spring-back verified"

        sbs = [
            (f.springback_pct if math.isfinite(f.springback_pct) else (100.0 - f.hysteresis_pct))
            for f in self.touch_history
            if math.isfinite(f.springback_pct) or math.isfinite(f.hysteresis_pct)
        ]
        mean_springback = float(np.mean(sbs)) if sbs else float("nan")

        return {
            "coverage_pct": coverage_pct,
            "explored_cols": n_exp,
            "total_cols": total,
            "grasp_count": self.grasp_count,
            "rejected_touches": self.rejected_touches,
            "cursor_x_mm": self.cursor_x_mm,
            "gate_is_bread": gate_is_bread,
            "gate_prob_pct": gate_prob_pct,
            "gate_category": gate_category,
            "gate_reason": gate_reason,
            "gate_calibrated": self.bread_gate.is_calibrated,
            "bread_type": top_bread,
            "bread_confidence_pct": top_prob * 100.0,
            "bread_probs": probs,
            "qa_code": qa_code,
            "qa_label": qa_label,
            "qa_action": qa_action,
            "defect_zone": defect_zone,
            "spatial_cv": spatial_cv,
            "mean_crackle": mean_crackle,
            "mean_compliance": mean_comp,
            "mean_springback_pct": mean_springback,
        }

    def to_voxel_boxes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.columns)
        centers = np.empty((n, 3), dtype=float)
        half_sizes = np.empty((n, 3), dtype=float)
        colors = np.empty((n, 3), dtype=np.uint8)
        half_xy = self.voxel_mm * 0.46
        base_r, base_g, base_b = self.unexplored_rgb
        h_ref = max(1.0, self.height_mm)
        for i, c in enumerate(self.columns):
            h = c.carved_height_mm
            centers[i] = (c.x_mm, c.y_mm, h * 0.5)
            half_sizes[i] = (half_xy, half_xy, h * 0.5)
            if c.state == "unexplored":
                # Subtle elevation shading highlights the sculpted 3D crust curvature
                shade = 0.78 + 0.22 * min(1.0, h / h_ref)
                colors[i] = (
                    int(min(255, base_r * shade)),
                    int(min(255, base_g * shade)),
                    int(min(255, base_b * shade)),
                )
            else:
                colors[i] = STATE_COLORS.get(c.state, STATE_COLORS["unexplored"])
        return centers, half_sizes, colors
