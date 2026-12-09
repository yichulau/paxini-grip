"""Squeeze test on the servo pinch gripper (board 2, two jaw fingertips).

Motion: jaws close at ~2 mm/s from fully open; the host watches the two jaw
fingertips and sends ``GHOLD`` once the mean Fz reaches the force limit (the
hobby servo has no force feedback), holds, then ``RELEASE``.

Output DataFrame uses the same column names as the press recordings
(``t_s, pos_mm, s{i}_fz, s{i}_fx, s{i}_fy, fz_mean, fz_sum, phase``) where
``pos_mm`` is jaw *closure* (mm travelled from fully open), so the shared
plotting code works unchanged.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd

from .bread_model import SampleSpec, make_spot_params
from .config import (GRIP_MAX_WIDTH_MM, GRIP_SPEED_MM_S, SQUEEZE_FORCE_LIMIT_N, SQUEEZE_HOLD_S,
                     TIPS_PER_BOARD)


def _frame(t, closure, fz, fx, fy, phase) -> pd.DataFrame:
    fz = np.asarray(fz)
    d = {"t_s": t, "pos_mm": closure, "phase": phase}
    for i in range(fz.shape[1]):
        d[f"s{i}_fz"], d[f"s{i}_fx"], d[f"s{i}_fy"] = fz[:, i], fx[:, i], fy[:, i]
    d["fz_mean"], d["fz_sum"] = fz.mean(axis=1), fz.sum(axis=1)
    return pd.DataFrame(d)


class MockGripper:
    """Simulated jaws squeezing a roll / slice of width ``sample_width_mm``."""

    def __init__(self, spec: Optional[SampleSpec] = None, sample_width_mm: float = 40.0, hz: float = 80.0):
        self.spec = spec or SampleSpec()
        self.w = sample_width_mm
        self.hz = hz
        rng = np.random.default_rng(self.spec.seed)
        self.params = make_spot_params(self.spec, rng, TIPS_PER_BOARD)
        self.rng = np.random.default_rng(None if self.spec.seed is None else self.spec.seed + 7)

    def squeeze(self, force_limit_n: float = SQUEEZE_FORCE_LIMIT_N, hold_s: float = SQUEEZE_HOLD_S,
                speed_mm_s: float = GRIP_SPEED_MM_S, min_width_mm: float = 5.0) -> pd.DataFrame:
        dt = 1.0 / self.hz
        gap0 = GRIP_MAX_WIDTH_MM
        rows_t, rows_c, rows_f, rows_p = [], [], [], []
        t, gap, phase = 0.0, gap0, "D"
        f_hold0 = None
        t_hold = None
        while True:
            # each jaw indents (w - gap)/2 into the sample; strain on the full width
            ind = max(self.w - gap, 0.0)
            strain = ind / self.w
            f = np.array([p.f25 * (strain / 0.25) ** p.n_exp if strain > 0 else 0.0 for p in self.params])
            if phase == "W":
                g1 = np.array([p.g1 for p in self.params])
                tau = np.array([p.tau_relax for p in self.params])
                f = f_hold0 * (1 - g1 * (1 - np.exp(-(t - t_hold) / tau)))
            f = f + self.rng.normal(0, 0.02, f.shape) * (f > 0.02)
            rows_t.append(t); rows_c.append(gap0 - gap); rows_f.append(np.clip(f, 0, None)); rows_p.append(phase)
            t += dt
            if phase == "D":
                if f.mean() >= force_limit_n or gap <= min_width_mm:
                    phase, t_hold, f_hold0 = "W", t, np.clip(f, 0, None)
                else:
                    gap -= speed_mm_s * dt
            elif phase == "W" and t - t_hold >= hold_s:
                break
        # release: jaws open fast, force drops to zero within ~0.2 s
        for k in range(int(0.5 * self.hz)):
            rows_t.append(t); gap = min(gap + 10 * dt, gap0); rows_c.append(gap0 - gap)
            rows_f.append(np.zeros(TIPS_PER_BOARD)); rows_p.append("U"); t += dt
        fz = np.array(rows_f)
        shear = self.rng.normal(0, 0.03, fz.shape)
        return _frame(np.array(rows_t), np.array(rows_c), fz, shear + 0.05 * fz, shear, np.array(rows_p))


class SerialGripper:
    """Hardware squeeze: ESP32 servo (``GRIP``/``GHOLD``/``RELEASE``) + board-2 reader."""

    def __init__(self, rig, reader, poll_s: float = 0.05):
        self.rig, self.reader, self.poll = rig, reader, poll_s

    def squeeze(self, force_limit_n: float = SQUEEZE_FORCE_LIMIT_N, hold_s: float = SQUEEZE_HOLD_S,
                speed_mm_s: float = GRIP_SPEED_MM_S, min_width_mm: float = 5.0, timeout_s: float = 40.0) -> pd.DataFrame:
        r = self.rig
        r.command("RELEASE"); time.sleep(1.5)
        self.reader.start_capture()
        t0 = time.monotonic(); marks = [(0.0, "D")]
        try:
            r.command(f"GRIP {min_width_mm:.1f} {force_limit_n:.2f}")
            while time.monotonic() - t0 < timeout_s:
                fz = np.asarray(self.reader.read_static_fz(0.03))
                if np.nanmean(fz) >= force_limit_n:
                    break
                time.sleep(self.poll)
            r.command("GHOLD"); marks.append((time.monotonic() - t0, "W"))
            time.sleep(hold_s)
            r.command("RELEASE"); marks.append((time.monotonic() - t0, "U"))
            time.sleep(0.5)
        finally:
            b = self.reader.stop_capture()
            try:
                r.command("RELEASE")
            except Exception:
                pass
        t = b.t - b.t[0] if len(b) else np.array([])
        phase = np.array(["D"] * len(t), dtype=object)
        for ts, ph in marks[1:]:
            phase[t >= ts] = ph
        # closure is not measured on a hobby servo: estimate from commanded ramp speed
        closure = np.where(phase == "D", t * speed_mm_s, np.nan)
        closure = pd.Series(closure).ffill().fillna(0).to_numpy()
        return _frame(t, closure, b.fz, b.fx, b.fy, phase)


def squeeze_features(df: pd.DataFrame, thickness_mm: float = 0.0) -> dict:
    nan = float("nan")
    from .config import FINGERTIP_AREA_M2
    out = {"squeeze_peak_n": nan, "squeeze_stiffness_n_mm": nan, "squeeze_relax_pct": nan,
           "squeeze_deform_mm": nan, "squeeze_pressure_kpa": nan, "squeeze_balance": nan}
    d = df[df["phase"] == "D"]
    w = df[df["phase"] == "W"]
    if len(d) < 5:
        return out
    c = np.flatnonzero(d["fz_mean"].to_numpy() >= 0.1)
    if not len(c):
        return out
    dd = d.iloc[c[0]:]
    out["squeeze_peak_n"] = float(df["fz_mean"].max())
    out["squeeze_deform_mm"] = float(dd["pos_mm"].iloc[-1] - dd["pos_mm"].iloc[0])
    if out["squeeze_deform_mm"] > 0.2:
        x, y = dd["pos_mm"].to_numpy(), dd["fz_mean"].to_numpy()
        out["squeeze_stiffness_n_mm"] = float(np.polyfit(x - x[0], y, 1)[0])
    if len(w) > 5 and w["fz_mean"].iloc[0] > 0:
        out["squeeze_relax_pct"] = float(100 * (1 - w["fz_mean"].iloc[-5:].mean() / w["fz_mean"].iloc[:5].mean()))
    out["squeeze_pressure_kpa"] = float(out["squeeze_peak_n"] / FINGERTIP_AREA_M2 / 1000)
    if len(w):
        f0, f1 = w["s0_fz"].mean(), w["s1_fz"].mean()
        out["squeeze_balance"] = float(abs(f0 - f1) / max((f0 + f1) / 2, 1e-6))
    return out
