"""Feature extraction for each test. Input: the synced DataFrame from
``sync.merge``; output: a flat ``{name: float}`` dict (prefixed by test).

Conventions: depth is measured from the contact point (first frame where the
summed Fz across fingertips reaches CONTACT_THRESHOLD_N); "force" is the mean
Fz across the fingertips unless noted.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import CONTACT_THRESHOLD_N, FIRMNESS_STRAIN, FINGERTIP_AREA_M2, PASS_FAIL
from .sync import n_sensors, taxel_matrix
from .taxels import pad_center, taxel_xy

NAN = float("nan")


def _seg(df: pd.DataFrame, seg: int) -> pd.DataFrame:
    return df[df["seg"] == seg]


def _contact(d: pd.DataFrame, thr: float = CONTACT_THRESHOLD_N) -> Optional[int]:
    hit = np.flatnonzero(d["fz_sum"].to_numpy() >= thr - 1e-9)
    return int(hit[0]) if len(hit) else None


def contact_pos_fit(pos: np.ndarray, f: np.ndarray, thr: float = CONTACT_THRESHOLD_N, n: float = 1.2,
                    hi_frac: float = 0.6) -> Optional[float]:
    """Surface position from the loading curve: fit F^(1/n) linear in pos over thr..hi_frac*peak and
    extrapolate to F = 0. Removes the threshold lag (~1 mm on fresh bread at 0.1 N), see
    experiments/design_comparison. Returns None if the fit is not usable."""
    if len(f) < 4:
        return None
    kp = int(np.argmax(f))
    fp = f[kp]
    sel = np.flatnonzero((f[:kp + 1] >= thr) & (f[:kp + 1] <= hi_frac * fp))
    if len(sel) < 4:
        return None
    a, b = np.polyfit(pos[sel], np.clip(f[sel], 1e-6, None) ** (1 / n), 1)
    if a <= 0:
        return None
    x0 = -b / a
    first = pos[sel[0]]
    return float(x0) if first - 3.0 < x0 <= first + 1e-9 else None


def _area(f: np.ndarray, x: np.ndarray) -> float:
    """Work (N*mm) under a force-displacement curve, |∫F dx|."""
    if len(f) < 2:
        return 0.0
    return float(abs(np.trapezoid(f, x) if hasattr(np, "trapezoid") else np.trapz(f, x)))


def _force_at_depth(d: pd.DataFrame, c: int, depth: float, col: str = "fz_mean") -> float:
    pos = d["pos_mm"].to_numpy()[c:] - d["pos_mm"].to_numpy()[c]
    f = d[col].to_numpy()[c:]
    if len(pos) < 2 or pos.max() < depth:
        return NAN
    return float(np.interp(depth, pos, f))


# ---- 1. Firmness -------------------------------------------------------------
def _force_at_pos(d: pd.DataFrame, x0: float, depth: float, col: str = "fz_mean") -> float:
    pos = d["pos_mm"].to_numpy() - x0
    f = d[col].to_numpy()
    k = pos >= 0
    if k.sum() < 2 or pos.max() < depth:
        return NAN
    return float(np.interp(depth, pos[k], f[k]))


def firmness_features(df: pd.DataFrame, thickness_mm: float, prefix: str = "firm") -> Dict[str, float]:
    """F at 25 % strain measured from the *fitted* surface (threshold contact as fallback)."""
    d = _seg(df, 0)
    c = _contact(d)
    out = {f"{prefix}_f25": NAN, f"{prefix}_modulus_n_mm": NAN, f"{prefix}_contact_mm": NAN}
    if c is None:
        return out
    depth25 = FIRMNESS_STRAIN * thickness_mm
    x0 = contact_pos_fit(d["pos_mm"].to_numpy(), d["fz_mean"].to_numpy())
    if x0 is None:
        x0 = float(d["pos_mm"].iloc[c])
    out[f"{prefix}_contact_mm"] = x0
    out[f"{prefix}_contact_thr_mm"] = float(d["pos_mm"].iloc[c])
    out[f"{prefix}_f25"] = _force_at_pos(d, x0, depth25)
    for i in range(n_sensors(df)):
        out[f"{prefix}_f25_s{i}"] = _force_at_pos(d, x0, depth25, f"s{i}_fz")
    # secant modulus between 5 % and 25 % strain
    f5 = _force_at_pos(d, x0, 0.05 * thickness_mm)
    if not math.isnan(out[f"{prefix}_f25"]):
        out[f"{prefix}_modulus_n_mm"] = (out[f"{prefix}_f25"] - f5) / (0.20 * thickness_mm)
    return out


# ---- 2. TPA ------------------------------------------------------------------
def tpa_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    keys = ["hardness", "springiness", "cohesiveness", "gumminess", "chewiness", "resilience", "area1", "area2", "hardness2"]
    out = {f"tpa_{k}": NAN for k in keys}
    out.update(firmness_features(df, thickness_mm, prefix="tpa"))
    d1, u1, d2 = _seg(df, 0), _seg(df, 1), _seg(df, 3)
    c1, c2 = _contact(d1), _contact(d2)
    if c1 is None or c2 is None or len(u1) < 2:
        return out
    f1 = d1["fz_mean"].to_numpy()
    x1 = d1["pos_mm"].to_numpy()
    k1 = int(np.argmax(f1))
    hardness = float(f1.max())
    area1 = _area(f1[c1:], x1[c1:])
    fu = u1["fz_mean"].to_numpy()
    xu = u1["pos_mm"].to_numpy()
    area_up = _area(np.clip(fu, 0, None), xu)
    f2 = d2["fz_mean"].to_numpy()
    x2 = d2["pos_mm"].to_numpy()
    k2 = int(np.argmax(f2))
    area2 = _area(f2[c2:], x2[c2:])
    dist1 = x1[k1] - x1[c1]
    dist2 = x2[k2] - x2[c2]
    spring = dist2 / dist1 if dist1 > 0 else NAN
    coh = area2 / area1 if area1 > 0 else NAN
    out.update({
        "tpa_hardness": hardness,
        "tpa_hardness2": float(f2.max()),
        "tpa_area1": area1,
        "tpa_area2": area2,
        "tpa_springiness": float(spring),
        "tpa_cohesiveness": float(coh),
        "tpa_gumminess": hardness * coh,
        "tpa_chewiness": float(hardness * coh * spring),
        "tpa_resilience": area_up / area1 if area1 > 0 else NAN,
    })
    return out


# ---- 3. Stress relaxation ----------------------------------------------------
def relaxation_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    out = {"relax_f0": NAN, "relax_fend": NAN, "relax_pct": NAN, "relax_tau_s": NAN}
    out.update(firmness_features(df, thickness_mm, prefix="relax"))
    h = _seg(df, 1)
    if len(h) < 5 or (h["phase"] != "W").all():
        return out
    t = h["t_s"].to_numpy() - h["t_s"].iloc[0]
    f = h["fz_mean"].to_numpy()
    f0 = float(f[: max(3, len(f) // 50)].max())
    tail = f[t >= t[-1] - 0.5 * min(1.0, t[-1])]
    fend = float(tail.mean())
    out.update({"relax_f0": f0, "relax_fend": fend})
    if f0 > 0:
        out["relax_pct"] = 100.0 * (f0 - fend) / f0
        target = fend + (f0 - fend) / math.e
        below = np.flatnonzero(f <= target)
        out["relax_tau_s"] = float(t[below[0]]) if len(below) and f0 - fend > 0.05 else NAN
    return out


# ---- 4. Crumb uniformity ------------------------------------------------------
def taxel_map_stats(tax: np.ndarray) -> Dict[str, float]:
    """Stats for one mean taxel map (n_taxels,), N."""
    tax = np.nan_to_num(np.clip(tax, 0, None))
    xy = taxel_xy()
    tot = tax.sum()
    active = tax >= 0.05
    if tot <= 0:
        return {"active": 0.0, "spread_mm": NAN, "centroid_off_mm": NAN, "cv": NAN, "peak_ratio": NAN}
    w = tax / tot
    cen = (xy * w[:, None]).sum(axis=0)
    spread = float(np.sqrt((w * ((xy - cen) ** 2).sum(axis=1)).sum()))
    act = tax[active]
    return {
        "active": float(active.sum()),
        "spread_mm": spread,
        "centroid_off_mm": float(np.linalg.norm(cen - pad_center())),
        "cv": float(act.std() / act.mean()) if len(act) > 1 else NAN,
        "peak_ratio": float(tax.max() / tax[active].mean()) if active.any() else NAN,
    }


def uniformity_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    out = firmness_features(df, thickness_mm, prefix="unif")
    S = n_sensors(df)
    hold = df[(df["phase"] == "W")]
    if len(hold) < 3:  # no hold: use top-10 % force frames
        hold = df[df["fz_mean"] >= df["fz_mean"].quantile(0.9)]
    fz = np.array([hold[f"s{i}_fz"].mean() for i in range(S)])
    out["unif_force_mean"] = float(fz.mean())
    out["unif_sensor_cv"] = float(fz.std() / fz.mean()) if fz.mean() > 0 else NAN
    out["unif_sensor_range_ratio"] = float(fz.max() / fz.min()) if fz.min() > 0 else NAN
    stats = []
    for i in range(S):
        m = np.nanmean(taxel_matrix(hold, i), axis=0)
        st = taxel_map_stats(m)
        stats.append(st)
        for k, v in st.items():
            out[f"unif_s{i}_tax_{k}"] = v
    for k in ("active", "spread_mm", "cv", "peak_ratio"):
        vals = [s[k] for s in stats if not math.isnan(s[k])]
        out[f"unif_tax_{k}"] = float(np.mean(vals)) if vals else NAN
    return out


# ---- 5. Crust crispness ---------------------------------------------------------
def count_drops(f: np.ndarray, thr: float) -> np.ndarray:
    """Return magnitudes of sudden drops >= thr below the running peak."""
    drops = []
    peak = -np.inf
    for x in f:
        if x > peak:
            peak = x
        elif peak - x >= thr - 1e-9:
            drops.append(peak - x)
            peak = x
    return np.array(drops)


def crust_features(df: pd.DataFrame, thickness_mm: float, thr: float = 0.2) -> Dict[str, float]:
    d = _seg(df, 0)
    c = _contact(d)
    out = {
        "crust_drops": NAN,
        "crust_drops_per_mm": NAN,
        "crust_mean_drop_n": NAN,
        "crust_peak_n": NAN,
        "crust_shear_peak_n": NAN,
        "crust_sensor_cv": NAN,
        "crust_hysteresis_pct": NAN,
        "crust_springback": NAN,
    }
    if c is None:
        return out
    d = d.iloc[c:]
    travel = float(d["pos_mm"].iloc[-1] - d["pos_mm"].iloc[0])
    S = n_sensors(df)
    counts, mags, peaks, shears = [], [], [], []
    for i in range(S):
        # 5-frame median kills +-1 LSB flicker; a real fracture drop is sustained
        sig = d[f"s{i}_fz"].rolling(5, center=True, min_periods=1).median().to_numpy()
        dr = count_drops(sig, thr)
        counts.append(len(dr))
        mags.extend(dr.tolist())
        peaks.append(float(d[f"s{i}_fz"].max()))
        out[f"crust_drops_s{i}"] = float(len(dr))
        if f"s{i}_fx" in d.columns and f"s{i}_fy" in d.columns:
            shears.append(float(np.hypot(d[f"s{i}_fx"].to_numpy(), d[f"s{i}_fy"].to_numpy()).max()))
    out["crust_drops"] = float(np.mean(counts))
    out["crust_drops_per_mm"] = out["crust_drops"] / travel if travel > 0 else NAN
    out["crust_mean_drop_n"] = float(np.mean(mags)) if mags else 0.0
    out["crust_peak_n"] = float(d["fz_mean"].max())
    if shears:
        out["crust_shear_peak_n"] = float(np.mean(shears))
    peaks_arr = np.asarray(peaks, dtype=float)
    if len(peaks_arr) > 1 and peaks_arr.mean() > 0:
        out["crust_sensor_cv"] = float(peaks_arr.std() / peaks_arr.mean())

    # Loading/unloading energy loss (hysteresis) & springback if retract frames exist
    u = df[df["phase"] == "U"]
    if len(u) >= 3 and travel > 0.3:
        a_down = _area(d["fz_mean"].to_numpy(), d["pos_mm"].to_numpy())
        a_up = _area(np.clip(u["fz_mean"].to_numpy(), 0, None), u["pos_mm"].to_numpy())
        if a_down > 1e-6:
            out["crust_hysteresis_pct"] = float(np.clip(100.0 * (1.0 - a_up / a_down), 0.0, 100.0))
        in_contact = np.flatnonzero(u["fz_sum"].to_numpy() >= CONTACT_THRESHOLD_N - 1e-9)
        pmax = float(d["pos_mm"].max())
        loss_pos = float(u["pos_mm"].iloc[in_contact[-1]]) if len(in_contact) else pmax
        out["crust_springback"] = float(np.clip((pmax - loss_pos) / travel, 0.0, 1.0))
    return out


# ---- 6. Dough poke ---------------------------------------------------------------
POKE_THRESHOLDS = (0.25, 0.60)  # ASSUMPTION: calibrate with bakers' own poke calls


def proof_call(springback: float) -> str:
    lo, hi = POKE_THRESHOLDS
    if math.isnan(springback):
        return "unknown"
    if springback >= hi:
        return "under-proofed"
    if springback >= lo:
        return "proofed"
    return "over-proofed"


def stickiness_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    """Chen-Hoseney-style pull-off on the upstroke.

    Peak stickiness = most negative (tensile) mean Fz during retract, reported as a positive
    pull-off force. Adhesion work = area of tensile force vs distance while Fz < -trigger.

    IMPORTANT — Paxini tensile sensing (see docs/gen4_notes.md / hardware/mechanical.md):
    * GEN4 **resultant** Fz is signed int16 (0.05 N/LSB); pressing is negative on the wire and
      we flip it so pressing is positive in this package. Tensile/pull therefore appears as
      **negative Fz** here — detectable on the resultant.
    * Per-taxel Fz is **uint8** (compression only). Stickiness uses resultant Fz, not taxels.
    * Needs a food-safe flat/silicone cap so the dough can wet the contact face. Bare domes often
      release without a measurable pull.
    """
    out = {"stick_peak_pull_n": NAN, "stick_work_nj": NAN, "stick_contact_n": NAN,
           "stick_has_tension": 0.0}
    if len(df) < 5:
        return out
    d = df[df["phase"] == "D"]
    u = df[df["phase"] == "U"]
    w = df[df["phase"] == "W"]
    if len(d):
        out["stick_contact_n"] = float(d["fz_mean"].max())
    if not len(u):
        return out
    fz = u["fz_mean"].to_numpy()
    pos = u["pos_mm"].to_numpy()
    # tensile = negative Fz after our sign convention
    pull = -fz  # positive when pulling
    out["stick_peak_pull_n"] = float(max(0.0, pull.max()))
    out["stick_has_tension"] = 1.0 if (fz < -0.05).any() else 0.0
    # adhesion work ≈ ∫ max(pull,0) dx  (N·mm = mJ)
    mask = pull > 0.05
    if mask.any() and len(pos) > 1:
        dx = np.diff(pos, prepend=pos[0])
        # retract: pos decreases → use |dx|
        out["stick_work_nj"] = float(np.sum(np.clip(pull, 0, None) * np.abs(dx)))  # N·mm
    return out


def grip_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    """3-fingertip squeeze / soft-gripper handling metrics (same motion as uniformity)."""
    base = uniformity_features(df, thickness_mm)
    out = {k.replace("unif_", "grip_"): v for k, v in base.items() if k.startswith("unif_")}
    # also keep firmness-style F25 from the shared press
    out.update({k: v for k, v in base.items() if k.startswith("firm_") or k.startswith("unif_")})
    f = out.get("grip_force_mean", out.get("unif_force_mean", NAN))
    if f == f and FINGERTIP_AREA_M2 > 0:
        # mean pressure over one fingertip area, kPa
        out["grip_pressure_kpa"] = float(f / FINGERTIP_AREA_M2 / 1000.0)
    else:
        out["grip_pressure_kpa"] = NAN
    # peak shear from Fx/Fy if columns exist
    S = n_sensors(df)
    shears = []
    hold = df[df["phase"] == "W"]
    if len(hold) < 3:
        hold = df[df["fz_mean"] >= df["fz_mean"].quantile(0.9)]
    for i in range(S):
        if f"s{i}_fx" in hold.columns:
            shears.append(float(np.hypot(hold[f"s{i}_fx"].mean(), hold[f"s{i}_fy"].mean())))
    out["grip_shear_mean_n"] = float(np.mean(shears)) if shears else NAN
    return out


def pass_fail(test: str, feats: Dict[str, float]) -> Dict[str, object]:
    """Band check against PASS_FAIL thresholds. Returns {status, metric, value, lo, hi, reason}."""
    spec = PASS_FAIL.get(test)
    if not spec:
        return {"status": "n/a", "metric": None, "value": None, "lo": None, "hi": None,
                "reason": f"no pass/fail band for {test!r}"}
    key, lo, hi = spec["metric"], spec["lo"], spec["hi"]
    val = feats.get(key)
    if val is None or val != val:
        return {"status": "fail", "metric": key, "value": val, "lo": lo, "hi": hi,
                "reason": f"{key} missing"}
    if test == "stickiness" and not feats.get("stick_has_tension"):
        return {"status": "fail", "metric": key, "value": float(val), "lo": lo, "hi": hi,
                "reason": "no tensile Fz on retract — check food-safe cap / GEN4 resultant sign"}
    ok = lo <= float(val) <= hi
    return {"status": "pass" if ok else "fail", "metric": key, "value": float(val),
            "lo": lo, "hi": hi, "unit": spec.get("unit", ""),
            "reason": "in band" if ok else f"{key}={val:.3f} outside [{lo}, {hi}]"}


def poke_features(df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    d, w, u = _seg(df, 0), _seg(df, 1), _seg(df, 2)
    out = {"poke_peak_n": NAN, "poke_relax_pct": NAN, "poke_springback": NAN, "poke_depth_mm": NAN}
    c = _contact(d)
    if c is None or len(u) < 2:
        return out
    contact_pos = float(d["pos_mm"].iloc[c])
    hold_pos = float(d["pos_mm"].iloc[-1])
    out["poke_peak_n"] = float(d["fz_mean"].max())
    out["poke_depth_mm"] = hold_pos - contact_pos
    if len(w) > 2 and out["poke_peak_n"] > 0:
        out["poke_relax_pct"] = 100 * (out["poke_peak_n"] - float(w["fz_mean"].iloc[-5:].mean())) / out["poke_peak_n"]
    in_contact = np.flatnonzero(u["fz_sum"].to_numpy() >= CONTACT_THRESHOLD_N - 1e-9)
    loss_pos = float(u["pos_mm"].iloc[in_contact[-1]]) if len(in_contact) else hold_pos
    if out["poke_depth_mm"] > 0:
        out["poke_springback"] = float(np.clip((hold_pos - loss_pos) / out["poke_depth_mm"], 0, 1))
    return out


EXTRACTORS = {
    "firmness": firmness_features,
    "tpa": tpa_features,
    "relaxation": relaxation_features,
    "uniformity": uniformity_features,
    "crust": crust_features,
    "poke": poke_features,
    "stickiness": stickiness_features,
    "grip": grip_features,
}


def _squeeze(df, thickness_mm):
    from .gripper import squeeze_features
    return squeeze_features(df, thickness_mm)


def _probe(df, thickness_mm):
    from .handheld import probe_features
    return probe_features(df)


def aacc_features(df, thickness_mm):
    """Final-design press: firmness at 25 % strain + springback (fitted unloading) from one stroke."""
    out = firmness_features(df, thickness_mm, prefix="aacc")
    u = df[df["phase"] == "U"]
    x0 = out.get("aacc_contact_mm")
    d = _seg(df, 0)
    if x0 is None or x0 != x0 or len(u) < 4 or not len(d):
        out["aacc_springback"] = NAN
        return out
    pmax = float(d["pos_mm"].max())
    f, pos = u["fz_mean"].to_numpy(), u["pos_mm"].to_numpy()
    below = np.flatnonzero(f < CONTACT_THRESHOLD_N)
    kl = (below[0] - 1) if len(below) else len(f) - 1
    p_loss = float(pos[max(kl, 0)])
    sel = np.flatnonzero((f[:kl + 1] >= CONTACT_THRESHOLD_N) & (f[:kl + 1] <= 0.5 * f.max()))
    if len(sel) >= 3:
        a, b = np.polyfit(pos[sel], f[sel], 1)
        if a > 1e-3 and p_loss - 3 < -b / a < p_loss + 0.2:
            p_loss = float(-b / a)
    dmax = pmax - x0
    out["aacc_springback"] = float((pmax - p_loss) / dmax) if dmax > 0.3 else NAN
    out["aacc_depth_mm"] = dmax
    return out


EXTRACTORS.update({"squeeze": _squeeze, "probe": _probe, "aacc": aacc_features})


def _first_valid(feats: Dict[str, float], keys) -> float:
    for k in keys:
        v = feats.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            return float(v)
    return NAN


def factory_qa_verdict(feats: Dict[str, float]) -> Dict[str, object]:
    """Map tactile features to an actionable 4-class bakery QA verdict.

    Classes (prioritized for crusty artisan bread / baguette QA):
      1. WARN   — Hollow / Uneven Crumb (high L/R fingertip CV or taxel void variance)
      2. ALERT  — Underbaked / Gummy Core (low springback / resilience; stays dented)
      3. REJECT — Stale / Leathery (high firmness or rubbery crust with zero crackle drops)
      4. PASS   — Optimal Fresh
    """
    firm = _first_valid(feats, ("aacc_f25", "firm_f25", "tpa_f25", "relax_f25", "unif_f25", "crust_peak_n"))
    crackle = _first_valid(feats, ("crust_drops",))
    recovery = _first_valid(feats, ("aacc_springback", "crust_springback", "tpa_springiness", "poke_springback"))
    resilience = _first_valid(feats, ("tpa_resilience",))
    sensor_cv = _first_valid(feats, ("unif_sensor_cv", "grip_sensor_cv", "crust_sensor_cv"))
    tax_cv = _first_valid(feats, ("unif_tax_cv", "grip_tax_cv"))
    shear = _first_valid(feats, ("crust_shear_peak_n", "grip_shear_mean_n"))

    kpis = {
        "firmness_n": firm,
        "crackle_drops": crackle,
        "recovery_pct": recovery * 100.0 if not math.isnan(recovery) else NAN,
        "uniformity_cv": sensor_cv,
        "shear_n": shear,
    }

    if (not math.isnan(sensor_cv) and sensor_cv >= 0.35) or (not math.isnan(tax_cv) and tax_cv >= 1.2):
        return {
            "code": "WARN",
            "label": "WARN — Hollow / Uneven Crumb",
            "action": "Check proofer & mixer uniformity (spatial defect invisible to cameras)",
            "reason": f"High spatial mismatch across fingertips/taxels (sensor CV={sensor_cv:.2f})",
            "kpis": kpis,
        }

    if (
        (not math.isnan(recovery) and recovery < 0.45)
        or (not math.isnan(resilience) and resilience < 0.25)
    ) and (math.isnan(firm) or firm < 2.2):
        return {
            "code": "ALERT",
            "label": "ALERT — Underbaked / Gummy Core",
            "action": "Check oven belt speed & zone temperature (crumb stays dented)",
            "reason": f"Low elastic recovery ({kpis['recovery_pct']:.0f}%) with soft force ({firm:.2f} N)",
            "kpis": kpis,
        }

    if (not math.isnan(firm) and firm >= 2.5) or (
        not math.isnan(crackle) and crackle < 1.0 and not math.isnan(firm) and firm >= 1.5
    ):
        return {
            "code": "REJECT",
            "label": "REJECT — Stale / Leathery",
            "action": "Shelf-life risk: quarantine batch & check cooling/packaging humidity",
            "reason": (
                f"Elevated force ({firm:.2f} N) with smooth rubbery crust (crackle={crackle:.1f})"
                if not math.isnan(crackle)
                else f"Firmness {firm:.2f} N exceeds fresh band (<2.5 N)"
            ),
            "kpis": kpis,
        }

    return {
        "code": "PASS",
        "label": "PASS — Optimal Fresh",
        "action": "Release batch (crisp/springy tactile profile within spec)",
        "reason": "Firmness, recovery, and spatial uniformity within fresh band",
        "kpis": kpis,
    }


def extract(test: str, df: pd.DataFrame, thickness_mm: float) -> Dict[str, float]:
    return EXTRACTORS[test](df, thickness_mm)
