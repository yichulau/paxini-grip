"""Seeded Monte-Carlo comparison of bread-poke rig designs (SIMULATION, not hardware).

    python experiments/design_comparison/simulate.py            # full study (~2-4 min)
    python experiments/design_comparison/simulate.py --quick    # smaller N, for CI

Writes results/*.csv, results/*.json and results/*.png next to this file.
Every number in the README/docs comes from this script with --seed 20261210.

Model summary (details + citations in README.md):
  bread   per-tip force  F_el = F25 * (d / 6.25)^n * (25/h)^beta     (loading, d = indentation mm)
          unloading      F_el = F_el(cmax) * ((d - s(t)) / (cmax - s(t)))^m,  s(t) = residual dent:
                         s = cmax(1-Rf) + cmax(Rf-Ri) exp(-(t-tu)/tau_rec)   (Ri instant, Rf final recovery)
          viscoelastic   quasi-linear viscoelastic (Fung): G(t) = (1-g1) + g1 exp(-t/tau)
          variability    loaf-to-loaf + spot-to-spot lognormal on F25, crumb texture per taxel
  sensor  GEN4 resultant 0.05 N/LSB, 83.3 Hz + 1 ms jitter, white noise, tare offset + drift;
          taxels uint8 at 0.1 N/LSB, 85 per tip, Hertz-like pressure under a dome tip
  motion  A = ZK-SMC02-style open loop: trapezoid, systematic + per-press speed error, unknown
              reversal dwell; laptop has force only, depth = v_nominal * time since contact
          B = ESP32 + TMC2209 streaming commanded pos_mm at 100 Hz, host clock-sync error
  mount   VHB foam + Al strip (series spring + Kelvin damper) vs rigid printed head
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

# --------------------------------------------------------------------------------------------
# Parameters (baseline). Ranges for the +-50 % sensitivity study are applied as multipliers.
# --------------------------------------------------------------------------------------------
@dataclass
class World:
    # Bread (per fingertip, 25 mm slice). See README "Parameter grounding".
    f25_fresh: float = 0.75        # N per tip at 6.25 mm on fresh white bread (TA 36 mm probe ~3 N scaled by contact area)
    stale_ratio_d2: float = 2.2    # F25(day2)/F25(fresh): literature 1.5-3.4x (Foods 2024 13:224 wheat FB0->FB2 = 3.4x)
    stale_frac_d1: float = 0.5     # fraction of the day-2 change reached at day 1 (Avrami, k~0.5/day)
    n_exp: float = 1.2             # force-depth exponent (foam ~1, Hertz dome 1.5)
    beta: float = 1.0              # thickness exponent: 0 = half-space (depth only), n = pure strain
    m_unload: float = 1.8          # unloading-curve exponent
    g1: tuple = (0.40, 0.52, 0.56)  # QLV relaxing fraction fresh/d1/d2 (Masmoudi 2015 hold ratio 0.45->0.28->0.24)
    tau_relax: float = 3.0         # s
    r_inst: tuple = (0.49, 0.37, 0.26)  # instant recovery ~ TPA resilience (Foods 2024: 0.49 -> 0.26 at day 2)
    r_final: tuple = (0.94, 0.91, 0.88)  # final recovery ~ TPA springiness (0.94 -> 0.88)
    tau_rec: float = 1.0           # s, delayed recovery
    rec_delta: float = 1.0         # scales the fresh->stale change in recovery (sensitivity knob)
    loaf_cv: float = 0.12          # loaf-to-loaf F25 CV (Foods 2024 hardness CV 11-17 %, n=8, incl. spots)
    spot_cv: float = 0.08          # spot-to-spot within a slice
    rec_sd: float = 0.03           # loaf sd on recovery fractions
    tex_sigma: float = 0.30        # crumb texture (air cells) lognormal sigma per taxel
    # Sensor (Paxini GEN4)
    lsb: float = 0.05              # N/LSB resultant (m-va/EnchantingHand GEN4 reader: 0.05 N/LSB int16)
    tax_lsb: float = 0.10          # N/LSB taxel Fz uint8 (ASSUMPTION, unverified for GEN4)
    noise: float = 0.015           # N rms white noise on the resultant
    tare_sd: float = 0.02          # N residual offset after tare
    drift: float = 0.002           # N/s sd of baseline drift slope during a press
    hz: float = 83.3
    jitter_ms: float = 1.0
    # Motion
    v: float = 1.7                 # mm/s (AACC 74-09 / AIB)
    accel: float = 100.0           # mm/s^2
    speed_bias_A: float = 0.03     # ZK-SMC02: systematic speed error, uniform +-3 % (integer rpm/pulse rounding)
    speed_jit_A: float = 0.003     # per-press speed jitter
    dwell_A: float = 0.03          # s mean unknown reversal dwell (sd = dwell/3)
    start_walk_A: float = 0.03     # mm per press random walk of open-loop start height (re-zeroed each loaf)
    sync_ms_B: float = 3.0         # ESP32-host clock offset sd
    lead_err: float = 0.002        # lead-screw pitch error (both)
    # Slicing
    cut_sd_hand: float = 1.25      # mm, hand-cut slice thickness sd
    cut_sd_guide: float = 0.30     # mm, slicing guide
    wedge_hand: float = 0.03       # mm/mm slice taper sd (hand) -> tip-to-tip height difference
    wedge_guide: float = 0.008
    # Mount
    k_vhb: float = 30.0            # N/mm: 3M VHB 4991 (2.3 mm, E~0.5 MPa est.) in series with a 3x20 mm Al strip cantilever
    tau_vhb: float = 0.5           # s, VHB creep/hysteresis time constant
    k_rigid: float = 300.0         # N/mm, printed PETG head bolted to carriage
    tip_pitch: float = 30.0        # mm between the two tips


@dataclass
class Config:
    name: str
    motion: str = "A"              # "A" (time-based) | "B" (streamed pos)
    target: str = "5"              # "5" | "6.25" | "strain" (25 % of measured thickness, B only)
    readout: str = "peak"          # "peak" = peak force at end of fixed stroke | "interp" = F at target depth
    contact: str = "thr"           # "thr" = first sample >= 0.1 N | "fit" = extrapolate F^(1/n) to zero
    start: str = "fixed"           # "fixed" = 5 mm above a nominal 25 mm slice | "touchoff" = find surface first
    margin: float = 0.0            # extra stroke (mm) beyond the target
    mount: str = "vhb"             # "vhb" | "rigid"
    cut: str = "hand"              # "hand" | "guide"
    tips: int = 2
    presses: int = 1
    label: str = ""


AGES = (0, 1, 2)
AGE_NAMES = ("fresh", "1-day", "2-day")
THR = 0.1  # N contact threshold


# --------------------------------------------------------------------------------------------
# World generation (common random numbers: every config sees the same loaves, slices, noise)
# --------------------------------------------------------------------------------------------
def make_world(w: World, n_loaf: int, max_press: int, seed: int):
    rng = np.random.default_rng(seed)
    L = n_loaf * len(AGES)
    age = np.repeat(AGES, n_loaf)
    ratio = np.array([1.0, 1 + w.stale_frac_d1 * (w.stale_ratio_d2 - 1), w.stale_ratio_d2])
    sl = np.sqrt(np.log(1 + w.loaf_cv ** 2))
    f25_loaf = w.f25_fresh * ratio[age] * np.exp(rng.normal(-sl ** 2 / 2, sl, L))
    r_i = w.r_inst[0] + w.rec_delta * (np.array(w.r_inst) - w.r_inst[0])
    r_f = w.r_final[0] + w.rec_delta * (np.array(w.r_final) - w.r_final[0])
    ri = r_i[age] + rng.normal(0, w.rec_sd, L)
    rf = np.clip(r_f[age] + rng.normal(0, w.rec_sd / 2, L), ri + 0.05, 0.99)
    g1 = np.array(w.g1)[age] + rng.normal(0, 0.03, L)
    # measurements: 2 (test/retest) x max_press presses x 2 tips per loaf
    M = 2
    ss = np.sqrt(np.log(1 + w.spot_cv ** 2))
    spot = np.exp(rng.normal(-ss ** 2 / 2, ss, (L, M, max_press, 2)))
    z_cut = rng.normal(0, 1, (L, M))           # thickness (scaled by cut sd per config)
    z_wedge = rng.normal(0, 1, (L, M))
    tex = rng.lognormal(0, w.tex_sigma, (L, M, max_press, 2, 85))
    seeds = rng.integers(0, 2 ** 31, (L, M, max_press))
    bias_A = rng.uniform(-w.speed_bias_A, w.speed_bias_A)   # one rig, one systematic error
    lead = rng.normal(0, w.lead_err)
    return dict(age=age, f25=f25_loaf, ri=ri, rf=rf, g1=g1, spot=spot, z_cut=z_cut, z_wedge=z_wedge,
                tex=tex, seeds=seeds, bias_A=bias_A, lead=lead, L=L, ratio=ratio)


# --------------------------------------------------------------------------------------------
# Motion profile: trapezoid down S at v, dwell, back up S at v (vectorised over presses)
# --------------------------------------------------------------------------------------------
def trap_move(t, S, v, a):
    ta = v / a
    da = 0.5 * a * ta ** 2
    short = S < 2 * da
    vpk = np.where(short, np.sqrt(np.maximum(S, 0) * a), v)
    ta = vpk / a
    da = 0.5 * a * ta ** 2
    tc = np.where(short, 0.0, (S - 2 * da) / np.maximum(vpk, 1e-9))
    T = 2 * ta + tc
    t = np.clip(t, 0, T)
    p = np.where(t < ta, 0.5 * a * t ** 2,
                 np.where(t < ta + tc, da + vpk * (t - ta),
                          S - 0.5 * a * np.maximum(T - t, 0) ** 2))
    return p, T


def profile(t, S, v, a, dwell):
    """Carriage descent (mm) vs time for down-dwell-up."""
    p1, T1 = trap_move(t, S, v, a)
    p2, _ = trap_move(t - T1 - dwell, S, v, a)
    return np.where(t <= T1 + dwell, p1, S - p2), T1


# --------------------------------------------------------------------------------------------
# One batch of presses
# --------------------------------------------------------------------------------------------
TAX_XY = np.stack(np.meshgrid(np.linspace(-6.5, 6.5, 5), np.linspace(-12, 12, 17)), -1).reshape(-1, 2)  # 85 taxels


def run_config(cfg: Config, w: World, W: dict, n_press_used: int):
    L = W["L"]
    M = 2
    P = n_press_used
    idx = [(l, m, p) for l in range(L) for m in range(M) for p in range(P)]
    N = len(idx)
    li = np.array([i[0] for i in idx]); mi = np.array([i[1] for i in idx]); pi = np.array([i[2] for i in idx])
    age = W["age"][li]
    cut_sd = w.cut_sd_hand if cfg.cut == "hand" else w.cut_sd_guide
    wedge_sd = w.wedge_hand if cfg.cut == "hand" else w.wedge_guide
    h0 = 25.0 + cut_sd * W["z_cut"][li, mi]
    xt = np.array([-w.tip_pitch / 2, w.tip_pitch / 2])
    h = h0[:, None] + (wedge_sd * W["z_wedge"][li, mi])[:, None] * xt[None, :]       # (N,2) local thickness
    f25 = W["f25"][li][:, None] * W["spot"][li, mi, pi]                                # (N,2) at 25 mm
    n, beta, m_un = w.n_exp, w.beta, w.m_unload
    kf = f25 * (25.0 / h) ** beta / 6.25 ** n                                          # F_el = kf d^n
    ri = W["ri"][li][:, None] * np.ones((1, 2)); rf = W["rf"][li][:, None] * np.ones((1, 2))
    g1 = W["g1"][li][:, None] * np.ones((1, 2))
    rngs = [np.random.default_rng(s) for s in W["seeds"][li, mi, pi]]
    rn = np.random.default_rng(int(W["seeds"][0, 0, 0]) + 99)

    # ---- motion plan ----
    v_true = w.v * (1 + W["lead"]) * np.ones(N)
    dwell = np.zeros(N)
    if cfg.motion == "A":
        v_true = w.v * (1 + W["bias_A"]) * (1 + w.speed_jit_A * rn.standard_normal(N))
        dwell = np.clip(w.dwell_A + w.dwell_A / 3 * rn.standard_normal(N), 0, None)
    tgt_nom = 5.0 if cfg.target == "5" else 6.25
    surf_true = h.max(1)                                                               # highest tip touches first
    if cfg.start == "fixed":
        walk = w.start_walk_A * np.sqrt(pi + 1) * rn.standard_normal(N) if cfg.motion == "A" else 0
        z0 = np.full(N, 30.0) + walk                                                   # tip height at start
        S = np.full(N, 5.0 + tgt_nom + cfg.margin)
    else:  # touch-off: step 0.1 mm until either tip >= THR (static), park 2 mm above, press
        d_thr = (THR / kf) ** (1 / n)                                                  # (N,2) depth to reach THR
        zc = np.floor((h - d_thr).max(1) / 0.1) * 0.1
        z0 = zc + 2.0
        tg = 0.25 * zc if cfg.target == "strain" else np.full(N, tgt_nom)
        S = 2.0 + tg + 1.0 + cfg.margin                                                # +1 mm covers threshold lag
    gap = z0[:, None] - h                                                              # (N,2) air gap per tip
    dt = 0.004
    T1 = S / w.v + w.v / w.accel
    Ttot = float((2 * T1 + dwell).max() + 0.6)
    t = np.arange(0, Ttot, dt)
    K = len(t)

    # ---- physics loop ----
    k_m = w.k_vhb if cfg.mount == "vhb" else w.k_rigid
    tau_m = w.tau_vhb if cfg.mount == "vhb" else 0.0
    x_m = np.zeros((N, 2)); Fel_prev = np.zeros((N, 2)); hq = np.zeros((N, 2))
    cmax = np.zeros((N, 2)); unl = np.zeros((N, 2), bool); tu = np.zeros((N, 2)); Fc = np.zeros((N, 2))
    lost = np.zeros((N, 2), bool); d_loss_true = np.full((N, 2), np.nan)
    F = np.zeros((K, N, 2), np.float32); D = np.zeros((K, N, 2), np.float32)
    carriage = np.zeros((K, N), np.float32)
    F_prev = np.zeros((N, 2))
    decay = np.exp(-dt / w.tau_relax)
    for k, tk in enumerate(t):
        c, _ = profile(tk, S, v_true, w.accel, dwell)
        carriage[k] = c
        # mount compression (explicit, uses last force)
        if tau_m > 0:
            x_m += dt / tau_m * (F_prev / k_m - x_m)
        else:
            x_m = F_prev / k_m
        d = c[:, None] - x_m - gap                                                    # indentation (mm)
        start_unl = (~unl) & (cmax > 0.05) & (d < cmax - 0.01)
        tu = np.where(start_unl, tk, tu)
        Fc = np.where(start_unl, kf * cmax ** n, Fc)
        unl |= start_unl
        cmax = np.where(unl, cmax, np.maximum(cmax, d))
        s = np.where(unl, cmax * (1 - rf) + cmax * (rf - ri) * np.exp(-(tk - tu) / w.tau_rec), 0.0)
        load_F = kf * np.clip(d, 0, None) ** n
        un_F = Fc * np.clip((d - s) / np.maximum(cmax - s, 1e-6), 0, None) ** m_un
        Fel = np.where(unl, un_F, load_F)
        incontact = Fel > 0
        hq = hq * decay + g1 * (Fel - Fel_prev)
        Ft = np.where(incontact, (1 - g1) * Fel + hq, 0.0)
        hq = np.where(incontact, hq, 0.0)
        Ft = np.clip(Ft, 0, None)
        # ground truth: physical loss of contact = true force reaches ~0 after unloading started
        newloss = unl & ~lost & (Ft <= 1e-3)
        d_loss_true = np.where(newloss, d, d_loss_true)
        lost |= newloss
        Fel_prev = Fel; F_prev = Ft
        F[k] = Ft; D[k] = d
    sb_true = (cmax - d_loss_true) / cmax

    # ---- sensing + feature extraction per press ----
    nk = int(Ttot * w.hz)
    feats = np.full((N, 2, 3), np.nan)   # firmness, springback, (unused)
    even = np.full(N, np.nan)
    tax_nz = np.full(N, np.nan)
    sig_cnt = np.full((N, 2), np.nan)
    for j in range(N):
        r = rngs[j]
        ts = np.sort(np.arange(nk) / w.hz + r.normal(0, w.jitter_ms / 1000, nk))
        ts = ts[(ts > 0) & (ts < t[-1])]
        Fs = np.stack([np.interp(ts, t, F[:, j, i]) for i in range(2)], 1)
        base = r.normal(0, w.tare_sd, 2) + r.normal(0, w.drift, 2) * ts[:, None]
        Fm = np.round((Fs + base + r.normal(0, w.noise, Fs.shape)) / w.lsb) * w.lsb
        if cfg.motion == "B":
            tq = ts - r.normal(0, w.sync_ms_B / 1000)            # host maps sample to wrong fw time
            pos, _ = profile(tq, np.full(1, S[j]), np.full(1, w.v), w.accel, np.zeros(1))  # commanded pos
            zpos = z0[j] - pos                                   # tip height (commanded, no mount comp.)
        for i in range(2):
            f = Fm[:, i]
            above = np.flatnonzero(f >= THR)
            if len(above) < 3:
                continue
            kc = above[0]; kp = int(np.argmax(f)); fp = f[kp]
            if cfg.motion == "A":
                x = w.v * ts                                     # nominal-speed "distance" axis
            else:
                x = -zpos                                        # descent axis from streamed position
            x_c = x[kc]
            if cfg.contact == "fit":
                sel = np.arange(kc, kp + 1)
                sel = sel[(f[sel] >= THR) & (f[sel] <= 0.6 * fp)]
                if len(sel) >= 4:
                    y = np.clip(f[sel], 1e-6, None) ** (1 / 1.2)     # assumes n = 1.2 (sensitivity varies true n)
                    a_, b_ = np.polyfit(x[sel], y, 1)
                    if a_ > 0:
                        x_c = -b_ / a_
            dep = x - x_c                                        # depth from contact estimate
            d_pk = dep[kp]
            if cfg.readout == "peak":
                firm = fp
            else:
                if cfg.target == "strain":
                    h_est = -x_c if cfg.motion == "B" else 25.0      # B: surface height above platform (ZERO)
                    tgt = 0.25 * h_est
                else:
                    tgt = tgt_nom
                seg = slice(kc, kp + 1)
                firm = fp if d_pk < tgt else float(np.interp(tgt, dep[seg], f[seg]))
            # springback on retract
            below = np.flatnonzero(f[kp:] < THR)
            kl = kp + (below[0] - 1 if len(below) else len(f) - 1 - kp)   # last sample before first drop below THR
            if cfg.motion == "A":
                d_loss = d_pk - w.v * (ts[kl] - ts[kp])          # assumes reversal at force peak
            else:
                d_loss = dep[kl]
            if cfg.contact == "fit":   # extrapolate the last unloading points linearly to F = 0
                us = np.arange(kp, kl + 1)
                us = us[(f[us] <= 0.5 * fp) & (f[us] >= THR)]
                if len(us) >= 3:
                    xa = (d_pk - w.v * (ts[us] - ts[kp])) if cfg.motion == "A" else dep[us]
                    a_, b_ = np.polyfit(xa, f[us], 1)
                    if a_ > 1e-3:
                        root = -b_ / a_
                        if d_loss - 3.0 < root < d_loss + 0.2:
                            d_loss = root
            sb = (d_pk - d_loss) / d_pk if d_pk > 0.3 else np.nan
            feats[j, i, 0] = firm; feats[j, i, 1] = sb
            sig_cnt[j, i] = firm / w.lsb
        # taxel evenness at the peak frame (both tips), uint8 at tax_lsb
        kpk = int(np.argmax(F[:, j, :].sum(1)))
        vals = []
        for i in range(2):
            dpk = max(float(D[kpk, j, i]), 0)
            a = np.sqrt(8.0 * dpk) + 1e-6                         # contact radius, dome R ~ 8 mm
            rr = np.hypot(TAX_XY[:, 0], TAX_XY[:, 1]) / a
            wgt = np.sqrt(np.clip(1 - rr ** 2, 0, None)) * W["tex"][li[j], mi[j], pi[j], i]
            if wgt.sum() <= 0:
                continue
            tf = F[kpk, j, i] * wgt / wgt.sum()
            q = np.clip(np.round((tf + r.normal(0, 0.02, 85)) / w.tax_lsb), 0, 255) * w.tax_lsb
            vals.append(q[wgt > 0])
        if vals:
            v_ = np.concatenate(vals)
            tax_nz[j] = float((v_ > 0).mean())
            even[j] = v_.std() / v_.mean() if v_.mean() > 0 else np.nan
    return dict(li=li, mi=mi, pi=pi, feats=feats, even=even, tax_nz=tax_nz, sb_true=sb_true, sig=sig_cnt, age=age,
                d_thr_mean=float(np.nanmean((THR / kf) ** (1 / n))))


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def loaf_table(cfg, res, W):
    """Aggregate presses/tips -> one row per (loaf, measurement)."""
    L = W["L"]
    tips = slice(0, cfg.tips)
    firm = np.full((L, 2), np.nan); sb = np.full((L, 2), np.nan); ev = np.full((L, 2), np.nan)
    for l in range(L):
        for m in range(2):
            s = (res["li"] == l) & (res["mi"] == m)
            firm[l, m] = np.nanmean(res["feats"][s][:, tips, 0])
            sb[l, m] = np.nanmean(res["feats"][s][:, tips, 1])
            ev[l, m] = np.nanmean(res["even"][s])
    return firm, sb, ev


def cohen_d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / sp)


def metrics(cfg, res, W, seed=0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    firm, sb, ev = loaf_table(cfg, res, W)
    y = W["age"]
    lf = np.log(np.clip(firm[:, 0], 1e-3, None))
    X = np.column_stack([lf, sb[:, 0], ev[:, 0]])
    accs, accs_f = [], []
    for rep in range(5):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + rep)
        pipe = make_pipeline(SimpleImputer(), StandardScaler(), LinearDiscriminantAnalysis())
        accs.append(cross_val_score(pipe, X, y, cv=cv).mean())
        accs_f.append(cross_val_score(pipe, X[:, :1], y, cv=cv).mean())
    # test-retest CV (two independent measurements of the same loaf)
    m = firm.mean(1)
    trt = float(np.sqrt(np.nanmean(((firm[:, 0] - firm[:, 1]) / np.sqrt(2) / m) ** 2)))
    # springback error vs ground truth (press level)
    sb_err = res["feats"][:, :cfg.tips, 1] - res["sb_true"][:, :cfg.tips]
    sb_rmse = float(np.sqrt(np.nanmean(sb_err ** 2)))
    sb_bias = float(np.nanmean(sb_err))
    sb_sd = float(np.nanstd(sb_err))   # random part (a constant bias can be calibrated out)
    # false pass/fail: truth = loaf F25 above geometric-mean(fresh, day1) population F25
    T = np.sqrt(W["ratio"][0] * W["ratio"][1]) * np.median(W["f25"][y == 0] / W["ratio"][0])
    truth = W["f25"] > T
    errs = []
    rng = np.random.default_rng(seed)
    for rep in range(20):  # split-half: calibrate threshold on half, test on the other half
        perm = rng.permutation(len(y)); a, b = perm[::2], perm[1::2]
        cands = np.unique(firm[a, 0][np.isfinite(firm[a, 0])])
        best = min(cands, key=lambda c: np.mean((firm[a, 0] > c) != truth[a]))
        errs.append(np.mean((firm[b, 0] > best) != truth[b]))
    fresh = res["age"] == 0
    sig = float(np.nanmean(res["sig"][fresh][:, :cfg.tips]))
    return dict(config=cfg.name, label=cfg.label, acc=float(np.mean(accs)), acc_firm_only=float(np.mean(accs_f)),
                d_fresh_1d=cohen_d(lf[y == 0], lf[y == 1]), d_1d_2d=cohen_d(lf[y == 1], lf[y == 2]),
                retest_cv=trt, sb_rmse=sb_rmse, sb_bias=sb_bias, sb_sd=sb_sd, false_pf=float(np.mean(errs)),
                fresh_counts=sig, fresh_N=float(np.nanmean(firm[y == 0, 0])),
                even_mean=float(np.nanmean(ev)) if np.isfinite(ev).any() else float('nan'),
                taxel_nonzero=float(np.nanmean(res['tax_nz'][fresh])), d_thr_mm=res["d_thr_mean"])


# --------------------------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------------------------
CLAUDE = Config("C0_claude", "A", "5", "peak", "thr", "fixed", 0.0, "vhb", "hand", 2, 1,
                "Claude: ZK-SMC02, fixed 10 mm stroke (5 mm poke), peak force, VHB, hand-cut")
FINAL = Config("F_final", "B", "strain", "interp", "fit", "touchoff", 0.0, "rigid", "guide", 2, 2,
               "Final: ESP32 stream, touch-off, F at 25 % of measured h, rigid, guided cut, 2 presses")


def configs():
    c = CLAUDE
    return [
        c,
        replace(c, name="C1_guide", cut="guide", label="Claude + slicing guide"),
        replace(c, name="C2_rigid", mount="rigid", label="Claude + rigid mount"),
        replace(c, name="C3_6p25", target="6.25", label="Claude + 6.25 mm poke (11.25 mm stroke)"),
        replace(c, name="C4_2press", presses=2, label="Claude + 2 presses per loaf"),
        replace(c, name="C5_1tip", tips=1, label="Claude with 1 tip"),
        replace(c, name="C6_interp", readout="interp", contact="fit", margin=1.5,
                label="Claude + read F at 5 mm (time axis, fitted contact, +1.5 mm stroke)"),
        replace(c, name="B0_esp32_same", motion="B", label="ESP32 stream, otherwise identical to Claude"),
        replace(c, name="B1_touchoff", motion="B", start="touchoff", target="6.25", readout="interp", contact="fit",
                label="ESP32 + touch-off + F at 6.25 mm (fitted contact)"),
        replace(c, name="B2_strain", motion="B", start="touchoff", target="strain", readout="interp", contact="fit",
                label="ESP32 + touch-off + F at 25 % of measured h"),
        replace(FINAL, name="F1_final_1press", presses=1, label="Final with 1 press"),
        FINAL,
        replace(FINAL, name="F2_final_vhb", mount="vhb", label="Final but VHB mount"),
        replace(FINAL, name="F3_final_hand", cut="hand", label="Final but hand-cut"),
        replace(FINAL, name="F4_final_thr", contact="thr", label="Final but threshold contact"),
        replace(FINAL, name="F5_final_6p25", target="6.25", label="Final but fixed 6.25 mm (no strain norm.)"),
        replace(c, name="A_best", cut="guide", target="6.25", readout="interp", contact="fit", margin=1.5, presses=2,
                mount="vhb", label="Cheapest: ZK-SMC02 + guide + F at 6.25 mm via time + fit + 2 presses"),
    ]


def run_all(w: World, n_loaf: int, seed: int, cfgs=None):
    cfgs = cfgs or configs()
    W = make_world(w, n_loaf, 2, seed)
    rows, raw = [], {}
    for c in cfgs:
        res = run_config(c, w, W, c.presses)
        rows.append(metrics(c, res, W, seed))
        raw[c.name] = (res, W)
    return rows, raw


# --------------------------------------------------------------------------------------------
# Sensitivity: each uncertain parameter x0.5 and x1.5; does the ranking hold?
# --------------------------------------------------------------------------------------------
SENS = ["rec_delta", "rec_sd", "f25_fresh", "stale_ratio_d2", "n_exp", "beta", "loaf_cv", "spot_cv", "cut_sd_hand", "k_vhb",
        "noise", "speed_bias_A", "dwell_A", "tau_rec", "lsb", "tax_lsb", "drift"]


def perturb(w: World, key: str, mult: float) -> World:
    if key == "stale_ratio_d2":
        return replace(w, stale_ratio_d2=1 + (w.stale_ratio_d2 - 1) * mult)
    return replace(w, **{key: getattr(w, key) * mult})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--n", type=int, default=120, help="loaves per age")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-sens", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n = 30
    OUT.mkdir(exist_ok=True)
    w = World()
    rows, raw = run_all(w, a.n, a.seed)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    print(df[["config", "acc", "acc_firm_only", "d_fresh_1d", "d_1d_2d", "retest_cv", "sb_bias", "sb_sd", "false_pf",
              "fresh_counts"]].round(3).to_string(index=False))
    sens_rows = []
    if not a.no_sens:
        key_cfgs = [c for c in configs() if c.name in ("C0_claude", "C1_guide", "C4_2press", "A_best", "F_final",
                                                       "F2_final_vhb", "B0_esp32_same")]
        ns = max(a.n // 2, 30)
        for key in SENS:
            for mult in (0.5, 1.5):
                r, _ = run_all(perturb(w, key, mult), ns, a.seed + 1, key_cfgs)
                for row in r:
                    sens_rows.append(dict(param=key, mult=mult, **row))
                accs = {row["config"]: round(row["acc"], 3) for row in r}
                print(f"sens {key} x{mult}: {accs}")
        pd.DataFrame(sens_rows).to_csv(OUT / "sensitivity.csv", index=False)
    json.dump(dict(seed=a.seed, n_per_age=a.n, world=w.__dict__), open(OUT / "run_meta.json", "w"), indent=2,
              default=str)
    from plots import make_plots
    make_plots(df, pd.DataFrame(sens_rows) if sens_rows else None, raw, OUT)


if __name__ == "__main__":
    main()
