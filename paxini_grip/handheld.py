"""Handheld baker probe (board 3, two fingertips in a 3D-printed pen).

Field use in Vietnam / Indonesia: the baker presses the probe into the loaf or
dough by hand while the laptop records both tips. No rig position exists, so
features are force/time only (peak, rise time, decay, tip balance). Each
recording is saved as CSV + JSON metadata in the same folder layout as rig data.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .bread_model import SampleSpec, make_spot_params
from .config import TIPS_PER_BOARD
from .logging_io import SampleMeta


def mock_hand_press(spec: Optional[SampleSpec] = None, duration_s: float = 4.0, hz: float = 80.0) -> pd.DataFrame:
    """One simulated hand poke: ramp ~1 s, wobbly hold ~1 s, release."""
    spec = spec or SampleSpec()
    rng = np.random.default_rng(spec.seed)
    p = make_spot_params(spec, rng, TIPS_PER_BOARD)
    t = np.arange(0, duration_s, 1 / hz)
    depth = np.interp(t, [0, 0.5, 1.5, 2.5, 3.0, duration_s], [0, 0, 6, 6, 0, 0])  # mm by hand
    depth = depth + 0.3 * np.sin(2 * np.pi * 3 * t) * (depth > 1)
    strain = np.clip(depth / spec.thickness_mm, 0, None)
    fz = np.stack([q.f25 * (strain / 0.25) ** q.n_exp for q in p], axis=1)
    tilt = rng.uniform(0.85, 1.15)  # hand never presses perfectly flat
    fz[:, 1] *= tilt
    fz += rng.normal(0, 0.02, fz.shape) * (fz > 0.02)
    d = {"t_s": t}
    for i in range(TIPS_PER_BOARD):
        d[f"s{i}_fz"] = np.clip(fz[:, i], 0, None)
    df = pd.DataFrame(d)
    df["fz_mean"] = df[[f"s{i}_fz" for i in range(TIPS_PER_BOARD)]].mean(axis=1)
    df["fz_sum"] = df["fz_mean"] * TIPS_PER_BOARD
    return df


def record_live(reader, duration_s: float) -> pd.DataFrame:
    reader.start_capture()
    time.sleep(duration_s)
    b = reader.stop_capture()
    d = {"t_s": b.t - (b.t[0] if len(b) else 0)}
    for i in range(b.fz.shape[1] if len(b) else TIPS_PER_BOARD):
        d[f"s{i}_fz"] = b.fz[:, i] if len(b) else []
    df = pd.DataFrame(d)
    cols = [c for c in df.columns if c.endswith("_fz")]
    df["fz_mean"] = df[cols].mean(axis=1)
    df["fz_sum"] = df[cols].sum(axis=1)
    return df


def probe_features(df: pd.DataFrame) -> dict:
    nan = float("nan")
    out = {"probe_peak_n": nan, "probe_rise_s": nan, "probe_hold_cv": nan, "probe_tilt": nan, "probe_impulse_ns": nan}
    f = df["fz_mean"].to_numpy()
    if len(f) < 5 or f.max() < 0.1:
        return out
    t = df["t_s"].to_numpy()
    k = int(f.argmax())
    c = int(np.argmax(f >= 0.1))
    out["probe_peak_n"] = float(f[k])
    out["probe_rise_s"] = float(t[k] - t[c])
    hold = f >= 0.8 * f[k]
    if hold.sum() > 3:
        out["probe_hold_cv"] = float(f[hold].std() / f[hold].mean())
        s0, s1 = df["s0_fz"].to_numpy()[hold].mean(), df["s1_fz"].to_numpy()[hold].mean()
        out["probe_tilt"] = float(abs(s0 - s1) / max((s0 + s1) / 2, 1e-6))
    out["probe_impulse_ns"] = float(np.trapezoid(f, t) if hasattr(np, "trapezoid") else np.trapz(f, t))
    return out


def save_handheld(df: pd.DataFrame, meta: SampleMeta, feats: dict, out_dir: str | Path,
                  site: str = "", baker: str = "") -> dict:
    out = Path(out_dir) / "handheld"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{meta.sample_id}_probe"
    csv = out / f"{stem}.csv"
    df.to_csv(csv, index=False)
    js = out / f"{stem}.json"
    js.write_text(json.dumps({"meta": asdict(meta), "site": site, "baker": baker, "features": feats,
                              "board": "board3", "role": "probe"}, indent=2, default=str))
    return {"csv": csv, "json": js}
