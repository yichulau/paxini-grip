"""Seeded Monte-Carlo: wearable glove vs the stepper-slide rig (SIMULATION, not hardware).

    python experiments/glove_vs_rig/glove_sim.py            # full study, seed 20261210
    python experiments/glove_vs_rig/glove_sim.py --quick    # small N, ~1 min

Reuses the bread model, sensor model and loaves of experiments/design_comparison/simulate.py, and the glove
feature code of paxini_grip/glove.py (the same functions the live software runs). What is new here is the hand:

  mode 0  naive glove  : the wearer squeezes to a comfortable depth, the software reads the peak force.
  mode 1  force-target : the laptop beeps at 1 N; the wearer reacts (0.1-0.5 s), holds ~2 s, releases.
                         Features: contact patch + time to 1 N + overshoot + relaxation + release shape.
  rig     final design : design_comparison F_final, re-run on the same loaves.

A pinch squeezes the slice between the two tips, so the force follows the same law as the rig's tip against its
platform, F = F25 (delta / 6.25 mm)^n (25 / h)^beta, with delta the closing distance of the tips. Both tips carry
the same force. Each tip's own indentation (which sets its contact patch) is a share of delta set by its local
stiffness. See README.md for every parameter.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "design_comparison"))
import simulate as rig  # noqa: E402  (design_comparison/simulate.py)
from paxini_grip.glove import (GLOVE_FEATURES, GloveConfig, feature_transform, patch_features,  # noqa: E402
                               trace_features)

OUT = HERE / "results"
TAX_XY = rig.TAX_XY


# --------------------------------------------------------------------------------------------
# Human model
# --------------------------------------------------------------------------------------------
@dataclass
class Human:
    # operators (drawn once per study): everyone squeezes a little differently
    n_ops: int = 6
    single_op: bool = False            # True: one trained wearer for every measurement
    speed_med: float = 2.2             # mm/s closing speed of the two tips together, median over operators
    speed_op_sd: float = 0.45          # lognormal sd between operators
    speed_press_cv: float = 0.25       # lognormal sd between squeezes of one operator
    speed_scale: float = 1.0           # sensitivity multiplier on every operator's speed
    speed_fixed: float = 0.0           # >0: everybody squeezes at this speed (speed sweep)
    speed_min: float = 0.5
    speed_max: float = 5.0
    react_lo: float = 0.15             # s, reaction time to the beep, drawn per operator in [lo, hi]
    react_hi: float = 0.40
    react_scale: float = 1.0
    react_sd: float = 0.08             # per squeeze
    decel_s: float = 0.15              # s to come to a stop after reacting
    hold_s: float = 2.0                # protocol hold after the beep (also used by the feature extractor)
    hold_sd: float = 0.25              # wearer's timing error on when to let go
    release_med: float = 3.0           # mm/s release speed (median over operators)
    tilt_lo: float = 4.0               # deg, finger-angle sd per operator in [lo, hi]
    tilt_hi: float = 12.0
    tilt_scale: float = 1.0
    tilt_k: float = 0.012              # fraction of tip stiffness lost per degree of tilt (ASSUMPTION)
    tilt_shift: float = 0.35           # mm patch-centre shift per degree of tilt (ASSUMPTION)
    tremor_lo: float = 0.04            # mm amplitude at 8-12 Hz, per operator
    tremor_hi: float = 0.18
    tremor_scale: float = 1.0
    sway_lo: float = 0.10              # mm amplitude at 0.7-1.5 Hz (slow hand sway)
    sway_hi: float = 0.40
    drift_mean: float = -0.05          # mm/s depth creep during the hold (negative = easing off)
    drift_op_sd: float = 0.05
    drift_press_sd: float = 0.12
    # naive glove: depth chosen "by feel"
    naive_depth: float = 10.0          # mm total closing, median over operators
    naive_depth_op_sd: float = 0.15
    naive_depth_press_sd: float = 0.25
    feel_gain: float = 0.30            # 0 = ignores the bread; 1 = squeezes to the same force every time
    naive_hold_s: float = 0.3
    # protocol / hardware
    target_n: float = 1.0
    n_squeeze: int = 3                 # squeezes averaged per measurement
    tax_noise: float = 0.02            # N rms noise per taxel (the rig study's value; GEN4 spec sheet says 0.005 N min detectable)
    glove_drift: float = 0.004         # N/s baseline drift sd (finger flex loads the tip), 2x the rig's
    pace: str = "none"                 # "none" | "force": wearer follows an on-screen force ramp
    pace_s: float = 4.0                # s for the pacing ramp 0 -> target
    pace_err: float = 0.20             # lognormal sd of how well the wearer tracks the ramp
    gap_sd: float = 0.0                # >0: glove also has a thumb-index gap sensor, mm error sd (extra hardware)


# --------------------------------------------------------------------------------------------
def make_ops(g: Human, rng) -> dict:
    n = 1 if g.single_op else g.n_ops
    o = dict(
        speed=np.exp(rng.normal(np.log(g.speed_med), g.speed_op_sd, n)) * g.speed_scale,
        react=rng.uniform(g.react_lo, g.react_hi, n) * g.react_scale,
        tilt=rng.uniform(g.tilt_lo, g.tilt_hi, n) * g.tilt_scale,
        tremor=rng.uniform(g.tremor_lo, g.tremor_hi, n) * g.tremor_scale,
        sway=rng.uniform(g.sway_lo, g.sway_hi, n),
        drift=g.drift_mean + rng.normal(0, g.drift_op_sd, n),
        vrel=np.exp(rng.normal(np.log(g.release_med), 0.3, n)),
        depth=g.naive_depth * np.exp(rng.normal(0, g.naive_depth_op_sd, n)),
    )
    if g.speed_fixed > 0:
        o["speed"] = np.full(n, g.speed_fixed)
    return o


def taxel_frame(d, F, tex, shift, lsb, tax_noise, rng):
    """(n,2) depth mm, (n,) force N, (n,2,85) crumb texture, (n,2,2) patch-centre shift mm -> (n,2,85) quantised N."""
    a = np.sqrt(8.0 * np.clip(d, 0, None)) + 1e-6                      # dome R ~ 8 mm, as in the rig study
    pos = TAX_XY[None, None] - shift[:, :, None, :]
    rr = np.hypot(pos[..., 0], pos[..., 1]) / a[..., None]
    wgt = np.sqrt(np.clip(1 - rr ** 2, 0, None)) * tex
    s = wgt.sum(-1, keepdims=True)
    tf = F[:, None, None] * wgt / np.where(s > 0, s, 1)
    q = np.clip(np.round((tf + rng.normal(0, tax_noise, tf.shape)) / lsb), 0, 255) * lsb
    return np.where(s > 0, q, 0.0)


# --------------------------------------------------------------------------------------------
def sim_presses(mode: int, w: rig.World, g: Human, W: dict, ops: dict, op_id: np.ndarray, seed: int):
    """All squeezes at once. mode 0 = naive (stop at a chosen depth), 1 = force-target beep.

    Returns per-squeeze arrays: Fm (K,N,2), end index, beep index, speed, taxel frame at beep, ...
    """
    L, M, P = W["spot"].shape[0], 2, g.n_squeeze
    li, mi, pi = [a.ravel() for a in np.meshgrid(np.arange(L), np.arange(M), np.arange(P), indexing="ij")]
    N = len(li)
    rng = np.random.default_rng(seed)
    oi = op_id[li, mi]
    n, beta, m_un = w.n_exp, w.beta, w.m_unload
    dt = 1.0 / w.hz

    # ---- stiffness of the pinched pair -------------------------------------------------------
    h0 = 25.0 + w.cut_sd_hand * W["z_cut"][li, mi]
    xt = np.array([-w.tip_pitch / 2, w.tip_pitch / 2])
    h = h0[:, None] + (w.wedge_hand * W["z_wedge"][li, mi])[:, None] * xt[None, :]
    f25 = W["f25"][li][:, None] * W["spot"][li, mi, pi]
    theta = rng.normal(0, 1, (N, 2)) * ops["tilt"][oi][:, None]
    tilt_fac = np.clip(1 - g.tilt_k * np.abs(theta), 0.5, 1.0)
    kf = f25 * (25.0 / h) ** beta / 6.25 ** n * tilt_fac                 # F = kf d^n per tip
    a_i = kf ** (-1.0 / n)
    keff = np.sqrt(kf[:, 0] * kf[:, 1])                                  # slice squeezed between two tips: same law as the rig
    share = a_i / a_i.sum(1, keepdims=True)                              # closing distance delta splits per tip (patch size)
    ri, rf, g1 = W["ri"][li], W["rf"][li], W["g1"][li]

    # ---- hand --------------------------------------------------------------------------------
    lg = lambda s: np.exp(rng.normal(0, s, N))  # noqa: E731
    v = np.clip(ops["speed"][oi] * lg(g.speed_press_cv if g.speed_fixed <= 0 else 0.08), g.speed_min, g.speed_max)
    react = np.clip(ops["react"][oi] + rng.normal(0, g.react_sd, N), 0.08, 1.0)
    hold_T = np.clip(g.hold_s + rng.normal(0, g.hold_sd, N), 1.0, 4.0)
    vrel = np.clip(ops["vrel"][oi] * lg(0.25), 1.0, 8.0)
    A_tr = ops["tremor"][oi] * lg(0.2); f_tr = rng.uniform(8, 12, N); ph_tr = rng.uniform(0, 2 * np.pi, N)
    A_sw = ops["sway"][oi] * lg(0.2); f_sw = rng.uniform(0.7, 1.5, N); ph_sw = rng.uniform(0, 2 * np.pi, N)
    drift = ops["drift"][oi] + rng.normal(0, g.drift_press_sd, N)
    kref = float(np.median(keff[W["age"][li] == 0]))
    dstar = (ops["depth"][oi] * lg(g.naive_depth_press_sd) * (keff / kref) ** (-g.feel_gain / n))
    pace_err = lg(g.pace_err)
    # sensor baseline per tip: residual tare offset + drift slope (flex of the finger loads the tip)
    off = rng.normal(0, w.tare_sd, (N, 2))
    slope = rng.normal(0, w.drift + g.glove_drift, (N, 2))
    nz = rng.normal(0, w.noise, (int(80 * w.hz) + 2, N, 2)).astype(np.float32)   # drawn up front: sized to Tmax

    # ---- state -------------------------------------------------------------------------------
    INF = np.inf
    delta_b = np.zeros(N); acc = np.zeros(N)
    phase = np.zeros(N, np.int8)
    t_stop = np.full(N, INF); t_rel_plan = np.full(N, INF); t_rel0 = np.zeros(N)
    t_beep = np.full(N, INF)
    unl = np.zeros(N, bool); cmax = np.zeros(N); tu = np.zeros(N); Fc = np.zeros(N)
    hq = np.zeros(N); Fel_prev = np.zeros(N)
    decay = np.exp(-dt / w.tau_relax)
    k_end = np.full(N, -1); k_beep = np.full(N, -1)
    d_beep = np.zeros((N, 2)); F_beep = np.zeros(N); delta_beep = np.zeros(N)
    tax_beep = np.zeros((N, 2, 85))
    Kmax = int(80 * w.hz)
    Fm_hist = []
    peak = np.zeros(N)
    Tpace = g.pace_s
    for k in range(Kmax):
        t = k * dt
        ramp = min(1.0, t / 0.3)
        vc = v * ramp
        if g.pace == "force" and mode == 1:
            # follow an on-screen force ramp: speed = (dF/dt wanted) / (dF/d delta of the pair), noisy tracking
            x = np.clip(delta_b, 0.3, None)
            dFdd = keff * n * x ** (n - 1) * (1 - 0.5 * g1)
            vc = np.clip(g.target_n / Tpace / dFdd * pace_err, g.speed_min, g.speed_max) * ramp
        vc = vc * np.where(t >= t_stop, np.clip(1 - (t - t_stop) / g.decel_s, 0, 1), 1.0)
        delta_b += np.where(phase == 0, vc * dt, 0.0)
        if mode == 0:
            ns = (phase == 0) & (t_stop == INF) & (delta_b >= dstar)
            t_stop[ns] = t
            t_rel_plan[ns] = t + g.decel_s + g.naive_hold_s
        to_hold = (phase == 0) & (t >= t_stop + g.decel_s)
        phase[to_hold] = 1
        acc += np.where(phase == 1, drift * dt, 0.0)
        delta_b -= np.where(phase == 2, vrel * np.minimum(1.0, (t - t_rel0) / 0.1) * dt, 0.0)
        contact_scale = np.clip(delta_b / 1.0, 0, 1)
        dtot = (delta_b + acc + contact_scale * (A_tr * np.sin(2 * np.pi * f_tr * t + ph_tr)
                                                  + A_sw * np.sin(2 * np.pi * f_sw * t + ph_sw)))
        to_rel = (phase == 1) & (t >= t_rel_plan)
        if to_rel.any():
            phase[to_rel] = 2; t_rel0[to_rel] = t
            unl |= to_rel
            cmax = np.where(to_rel, np.clip(dtot, 0.05, None), cmax)
            tu = np.where(to_rel, t, tu)
            Fc = np.where(to_rel, keff * cmax ** n, Fc)
        x = np.clip(dtot, 0, None)
        s = np.where(unl, cmax * (1 - rf) + cmax * (rf - ri) * np.exp(-(t - tu) / w.tau_rec), 0.0)
        load_F = keff * x ** n
        un_F = Fc * np.clip((x - s) / np.maximum(cmax - s, 1e-6), 0, None) ** m_un
        Fel = np.where(unl, un_F, load_F)
        inc = Fel > 0
        hq = hq * decay + g1 * (Fel - Fel_prev)
        Ft = np.where(inc, np.clip((1 - g1) * Fel + hq, 0, None), 0.0)
        hq = np.where(inc, hq, 0.0)
        Fel_prev = Fel
        # sensor: both tips carry the same force; independent baselines and noise
        Fm = np.round((Ft[:, None] + off + slope * t + nz[k]) / w.lsb) * w.lsb
        Fm_hist.append(Fm.astype(np.float32))
        fmean = Fm.mean(1)
        if mode == 0:
            peak = np.maximum(peak, fmean)
        else:
            nb = (phase == 0) & (t_beep == INF) & (fmean >= g.target_n)
            if nb.any():
                t_beep[nb] = t; t_stop[nb] = t + react[nb]; t_rel_plan[nb] = t + hold_T[nb]
                k_beep[nb] = k
                dd = dtot[nb][:, None] * share[nb]
                d_beep[nb] = dd; F_beep[nb] = Ft[nb]; delta_beep[nb] = dtot[nb]
                shift = np.zeros((nb.sum(), 2, 2))
                ang = rng.uniform(0, 2 * np.pi, (nb.sum(), 2))
                sh = g.tilt_shift * np.abs(theta[nb])
                shift[..., 0], shift[..., 1] = sh * np.cos(ang), sh * np.sin(ang)
                tax_beep[nb] = taxel_frame(dd, Ft[nb], W["tex"][li[nb], mi[nb], pi[nb]], shift, w.tax_lsb, g.tax_noise, rng)
        done = (phase == 2) & (dtot <= 0.0)
        phase[done] = 3
        k_end[done & (k_end < 0)] = k
        if (phase == 3).all():
            break
    Fm_all = np.stack(Fm_hist)
    k_end = np.where(k_end < 0, Fm_all.shape[0] - 1, k_end)
    return dict(Fm=Fm_all, k_end=k_end, k_beep=k_beep, v=v, react=react, peak=peak, tax_beep=tax_beep, dt=dt,
                li=li, mi=mi, pi=pi, L=L, P=P, delta_beep=delta_beep, F_beep=F_beep, share=share, n=n, hold_T=hold_T,
                dstar=dstar)


# --------------------------------------------------------------------------------------------
# Feature tables
# --------------------------------------------------------------------------------------------
FEATS = list(GLOVE_FEATURES)


def press_features(sim: dict, mode: int, g: Human, w: rig.World, rng) -> np.ndarray:
    """(N, k) transformed features per squeeze. mode 0: [log peak]. mode 1: GLOVE_FEATURES (+ gap feature)."""
    N = len(sim["li"])
    if mode == 0:
        return feature_transform("glove_peak_n", np.maximum(sim["peak"], 1e-3))[:, None]
    cfg = GloveConfig(target_n=g.target_n, hold_s=g.hold_s)
    ncol = len(FEATS) + 1
    X = np.full((N, ncol), np.nan)
    for j in range(N):
        K = sim["k_end"][j] + 1
        t = np.arange(K) * sim["dt"]
        F = sim["Fm"][:K, j, :].astype(float)
        f = trace_features(t, F, cfg)
        if sim["k_beep"][j] >= 0:
            f.update(patch_features(sim["tax_beep"][j], TAX_XY, cfg.taxel_min_n))
        for c, name in enumerate(FEATS):
            X[j, c] = feature_transform(name, f.get(name, np.nan)) if f.get(name, np.nan) == f.get(name, np.nan) else np.nan
        if g.gap_sd > 0 and sim["k_beep"][j] >= 0:
            # extra-hardware lever: the glove also reads the thumb-index gap with error sd; stiffness = F / gap^n
            gap = sim["delta_beep"][j] + rng.normal(0, g.gap_sd)
            X[j, -1] = np.log(max(sim["F_beep"][j], 1e-3)) - sim["n"] * np.log(max(gap, 0.5))
    if g.gap_sd <= 0:
        X = X[:, :-1]
    return X


def to_loaf_table(X: np.ndarray, sim: dict) -> np.ndarray:
    """Average each (loaf, measurement) over its squeezes: (L, 2, k)."""
    L, P = sim["L"], sim["P"]
    return np.nanmean(X.reshape(L, 2, P, X.shape[1]), axis=2)


def drop_cols(X, names, keep):
    idx = [i for i, n in enumerate(names) if n in keep]
    return X[..., idx]


# --------------------------------------------------------------------------------------------
# Metrics (same definitions as design_comparison.metrics)
# --------------------------------------------------------------------------------------------
def _pipe_lda():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LinearDiscriminantAnalysis())


def classify(X0, y, groups=None, seed=0, reps=5):
    """Repeated 5-fold CV accuracy with a bootstrap CI over loaves; leave-one-operator-out accuracy if groups."""
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
    corr = np.zeros(len(y))
    for r in range(reps):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        corr += cross_val_predict(_pipe_lda(), X0, y, cv=cv) == y
    corr /= reps
    rb = np.random.default_rng(seed)
    boots = [corr[rb.integers(0, len(y), len(y))].mean() for _ in range(1000)]
    out = dict(acc=float(corr.mean()), acc_lo=float(np.percentile(boots, 2.5)), acc_hi=float(np.percentile(boots, 97.5)),
               acc_new_op=np.nan)
    if groups is not None and len(np.unique(groups)) > 1:
        pred = cross_val_predict(_pipe_lda(), X0, y, cv=LeaveOneGroupOut(), groups=groups)
        out["acc_new_op"] = float(np.mean(pred == y))
    return out


def class_detail(X0, y, seed=0, reps=5):
    """Per-class recall (fresh / 1-day / 2-day) and the easy two-class question fresh vs 2-day (what a judge sees)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    hit = np.zeros(len(y))
    for r in range(reps):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        hit += cross_val_predict(_pipe_lda(), X0, y, cv=cv) == y
    hit /= reps
    out = {f"recall_{nm}": float(hit[y == a].mean()) for a, nm in enumerate(("fresh", "1d", "2d"))}
    m = y != 1
    h2 = np.zeros(m.sum())
    for r in range(reps):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        h2 += cross_val_predict(_pipe_lda(), X0[m], y[m], cv=cv) == y[m]
    out["acc_fresh_vs_2d"] = float((h2 / reps).mean())
    return out


def firm_estimate(Xtab, W):
    """Out-of-fold ridge from features to log(loaf F25): returns est (L, 2) in N and the rmse of the log error."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    L = Xtab.shape[0]
    Xr = Xtab.reshape(L * 2, -1)
    yr = np.repeat(np.log(W["f25"]), 2)
    grp = np.repeat(np.arange(L), 2)
    pipe = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), Ridge(alpha=1.0))
    pred = cross_val_predict(pipe, Xr, yr, cv=GroupKFold(5), groups=grp)
    return np.exp(pred).reshape(L, 2), float(np.sqrt(np.mean((pred - yr) ** 2)))


def retest_cv(firm):
    m = firm.mean(1)
    return float(np.sqrt(np.nanmean(((firm[:, 0] - firm[:, 1]) / np.sqrt(2) / m) ** 2)))


def false_passfail(firm0, W, seed):
    y = W["age"]
    T = np.sqrt(W["ratio"][0] * W["ratio"][1]) * np.median(W["f25"][y == 0] / W["ratio"][0])
    truth = W["f25"] > T
    errs = []
    rng = np.random.default_rng(seed)
    for _ in range(20):
        perm = rng.permutation(len(y)); a, b = perm[::2], perm[1::2]
        cands = np.unique(firm0[a][np.isfinite(firm0[a])])
        best = min(cands, key=lambda c: np.mean((firm0[a] > c) != truth[a]))
        errs.append(np.mean((firm0[b] > best) != truth[b]))
    return float(np.mean(errs))


def evaluate(name, label, Xtab, W, ops_id, seed, firm_direct=None, speed_m=None):
    """Xtab (L,2,k) transformed features. firm_direct (L,2) skips the ridge (the rig measures N directly)."""
    y = W["age"]
    row = dict(config=name, label=label)
    row.update(classify(Xtab[:, 0, :], y, groups=ops_id[:, 0], seed=seed))
    row.update(class_detail(Xtab[:, 0, :], y, seed=seed))
    if firm_direct is None:
        est, rmse = firm_estimate(Xtab, W)
    else:
        est = firm_direct
        r = np.log(est[:, 0]) - np.log(W["f25"])
        rmse = float(np.nanstd(r))                               # constant bias removable by calibration
    row.update(retest_cv=retest_cv(est), firm_rmse_log=rmse, false_pf=false_passfail(est[:, 0], W, seed))
    return row, est


# --------------------------------------------------------------------------------------------
# One study: rig + naive glove + force-target glove (+ ablations) on the same loaves
# --------------------------------------------------------------------------------------------
def run_glove_world(w: rig.World, g: Human, n_loaf: int, seed: int, modes=(0, 1), ablate=False):
    W = rig.make_world(w, n_loaf, g.n_squeeze, seed)
    rng = np.random.default_rng(seed + 31)
    ops = make_ops(g, rng)
    n_ops = len(ops["speed"])
    op_id = rng.integers(0, n_ops, (W["L"], 2))
    res = {}
    for mode in modes:
        sim = sim_presses(mode, w, g, W, ops, op_id, seed + 100 + mode)
        X = press_features(sim, mode, g, w, np.random.default_rng(seed + 7))
        res[mode] = (sim, X)
    return W, ops, op_id, res


def glove_rows(w, g, n_loaf, seed, tag="", ablate=False):
    W, ops, op_id, res = run_glove_world(w, g, n_loaf, seed, ablate=ablate)
    names = FEATS + (["gap"] if g.gap_sd > 0 else [])
    rows, extras = [], {}
    sim0, X0 = res[0]
    r, e0 = evaluate("G0_naive" + tag, "Glove, naive: peak force of a comfortable squeeze", to_loaf_table(X0, sim0), W, op_id, seed)
    rows.append(r)
    sim1, X1 = res[1]
    T1 = to_loaf_table(X1, sim1)
    r, e1 = evaluate("G1_target" + tag, "Glove, force-target: beep at 1 N, patch + rise + relaxation", T1, W, op_id, seed)
    rows.append(r)
    extras.update(W=W, ops=ops, op_id=op_id, sim0=sim0, sim1=sim1, X1=X1, T1=T1, e0=e0, e1=e1, names=names)
    if ablate:
        sets = {"G1a_no_patch": ("force-target without taxel map (time + overshoot + relaxation + release)",
                                 [n for n in names if n not in ("glove_patch_spread_mm", "glove_patch_n")]),
                "G1b_patch_only": ("force-target, taxel map only (patch spread + count)", ["glove_patch_spread_mm", "glove_patch_n"]),
                "G1c_relax_only": ("force-target, relaxation ratio only", ["glove_relax_ratio"]),
                "G1d_rise_only": ("force-target, time to 1 N only", ["glove_t_rise_s"])}
        for nm, (lab, keep) in sets.items():
            r, _ = evaluate(nm + tag, "Glove, " + lab, drop_cols(T1, names, keep), W, op_id, seed)
            rows.append(r)
    return rows, extras


def rig_row(w, n_loaf, seed):
    W = rig.make_world(w, n_loaf, 2, seed)
    res = rig.run_config(rig.FINAL, w, W, rig.FINAL.presses)
    firm, sb, ev = rig.loaf_table(rig.FINAL, res, W)
    X = np.stack([np.log(np.clip(firm, 1e-3, None)), sb, ev], axis=2)         # (L, 2, 3) as design_comparison.metrics
    op = np.zeros((W["L"], 2), int)
    row, est = evaluate("R_rig", "Rig (final design: slide + 2 tips, AACC 25 %)", X, W, op, seed, firm_direct=firm)
    return row


def perturb_h(g: Human, key: str, mult: float) -> Human:
    if key == "n_squeeze":
        return replace(g, n_squeeze=1 if mult < 1 else 5)
    if key == "tax_lsb":
        return g
    return replace(g, **{key: getattr(g, key) * mult})


H_SENS = ["tax_noise", "speed_scale", "speed_press_cv", "react_scale", "tilt_scale", "tilt_k", "tilt_shift", "tremor_scale",
          "drift_press_sd", "hold_sd", "glove_drift", "target_n", "n_squeeze", "feel_gain", "naive_depth_press_sd"]
W_SENS = ["stale_ratio_d2", "loaf_cv", "spot_cv", "noise", "tax_lsb", "tex_sigma", "n_exp", "beta", "g1"]


def perturb_w(w, key, mult):
    if key == "g1":
        return replace(w, g1=tuple(float(np.clip(x * mult, 0.05, 0.9)) for x in w.g1))
    return rig.perturb(w, key, mult) if key in rig.SENS else replace(w, **{key: getattr(w, key) * mult})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-sens", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n = 30
    OUT.mkdir(exist_ok=True)
    w, g = rig.World(), Human()

    # ---- 1 headline: rig vs naive vs force-target, plus ablations ----
    print("rig ...", flush=True)
    rows = [rig_row(w, a.n, a.seed)]
    print("glove ...", flush=True)
    r, ex = glove_rows(w, g, a.n, a.seed, ablate=True)
    rows += r
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    cols = ["config", "acc", "acc_lo", "acc_hi", "acc_new_op", "acc_fresh_vs_2d", "retest_cv", "firm_rmse_log", "false_pf"]
    print(df[cols].round(3).to_string(index=False))

    # per-class diagnostics for the plots
    np.savez_compressed(OUT / "diag.npz", age=ex["W"]["age"], X1=ex["T1"][:, 0, :], names=np.array(ex["names"]),
                        est0=ex["e0"], est1=ex["e1"], f25=ex["W"]["f25"], op=ex["op_id"][:, 0],
                        v=ex["sim1"]["v"].reshape(ex["W"]["L"], 2, -1).mean(2),
                        v0=ex["sim0"]["v"].reshape(ex["W"]["L"], 2, -1).mean(2))

    # ---- 2 levers: what makes the glove better ----
    lev = []
    clean_w = replace(w, tax_lsb=0.02)
    clean_g = replace(g, tax_noise=0.005)
    variants = [
        ("L0_base", "Force-target glove, as above", w, g),
        ("L1_clean_taxels", "+ clean taxel map (0.02 N/LSB, 0.005 N noise: GEN4 spec sheet; unverified)", clean_w, clean_g),
        ("L2_pace", "+ on-screen force-ramp pacing bar (4 s to 1 N)", w, replace(g, pace="force")),
        ("L3_one_wearer", "+ one trained wearer, classifier trained on them", w, replace(g, single_op=True)),
        ("L4_5squeezes", "+ 5 squeezes per sample instead of 3", w, replace(g, n_squeeze=5)),
        ("L5_software_best", "Clean taxels + one wearer + 5 squeezes", clean_w, replace(clean_g, single_op=True, n_squeeze=5)),
        ("L6_best_pace", "Clean taxels + one wearer + 5 squeezes + pacing bar", clean_w,
         replace(clean_g, single_op=True, n_squeeze=5, pace="force")),
        ("L7_gap", "Extra hardware: thumb-index gap sensor (0.5 mm error), base taxels", w, replace(g, gap_sd=0.5)),
        ("L8_gap_best", "Gap sensor + clean taxels + one wearer + 5 squeezes", clean_w,
         replace(clean_g, gap_sd=0.5, single_op=True, n_squeeze=5)),
    ]
    for nm, lab, ww, gg in variants:
        print("lever", nm, flush=True)
        rr, _ = glove_rows(ww, gg, a.n, a.seed, tag="")
        d = rr[1]; d.update(config=nm, label=lab)
        lev.append(d)
    pd.DataFrame(lev).to_csv(OUT / "levers.csv", index=False)
    print(pd.DataFrame(lev)[cols].round(3).to_string(index=False))

    # ---- 3 sensitivity (OFAT x0.5 / x1.5) on the force-target glove and naive glove ----
    sens = []
    if not a.no_sens:
        ns = max(a.n // 2, 30)
        base, _ = glove_rows(w, g, ns, a.seed + 1)
        for k, d in zip(("naive", "target"), base):
            sens.append(dict(param="BASE", mult=1.0, which=k, acc=d["acc"], retest_cv=d["retest_cv"], false_pf=d["false_pf"]))
        for key in H_SENS + W_SENS:
            for mult in (0.5, 1.5):
                if key in H_SENS:
                    ww, gg = w, perturb_h(g, key, mult)
                else:
                    ww, gg = perturb_w(w, key, mult), g
                rr, _ = glove_rows(ww, gg, ns, a.seed + 1)
                for k, d in zip(("naive", "target"), rr):
                    sens.append(dict(param=key, mult=mult, which=k, acc=d["acc"], retest_cv=d["retest_cv"], false_pf=d["false_pf"]))
                print(f"sens {key} x{mult}: naive {rr[0]['acc']:.3f} target {rr[1]['acc']:.3f}", flush=True)
        pd.DataFrame(sens).to_csv(OUT / "sensitivity.csv", index=False)

    json.dump(dict(seed=a.seed, n_per_age=a.n, world=w.__dict__, human=g.__dict__), open(OUT / "run_meta.json", "w"),
              indent=2, default=str)
    from glove_plots import make_plots
    make_plots(df, pd.DataFrame(lev), pd.DataFrame(sens) if sens else None, OUT)


if __name__ == "__main__":
    main()
