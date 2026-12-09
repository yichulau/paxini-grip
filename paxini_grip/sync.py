"""Merge the rig position stream with sensor frames on one timebase."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from .rig import RigSample
from .sensor import SensorBatch


def merge(rig: Sequence[RigSample], batch: SensorBatch) -> pd.DataFrame:
    """One row per sensor frame; position linearly interpolated from the rig
    stream, phase/segment taken from the most recent rig sample.

    Columns: t_s, t_host, pos_mm, phase, seg, s{i}_fx/fy/fz, fz_mean, fz_sum,
    s{i}_tax{00..51} (taxel Fz, N).
    """
    if len(batch) == 0:
        raise ValueError("no sensor frames captured")
    if not rig:
        raise ValueError("no rig samples captured")
    rt = np.array([s.t for s in rig])
    rp = np.array([s.pos_mm for s in rig])
    order = np.argsort(rt, kind="stable")
    rt, rp = rt[order], rp[order]
    phases = np.array([rig[i].phase for i in order])
    segs = np.array([rig[i].seg for i in order])

    t = batch.t
    idx = np.clip(np.searchsorted(rt, t, side="right") - 1, 0, len(rt) - 1)
    cols = {
        "t_s": t - t[0],
        "t_host": t,
        "pos_mm": np.interp(t, rt, rp),
        "phase": phases[idx],
        "seg": segs[idx],
    }
    S = batch.n_sensors
    for i in range(S):
        cols[f"s{i}_fx"] = batch.fx[:, i]
        cols[f"s{i}_fy"] = batch.fy[:, i]
        cols[f"s{i}_fz"] = batch.fz[:, i]
    cols["fz_mean"] = np.nanmean(batch.fz, axis=1)
    cols["fz_sum"] = np.nansum(batch.fz, axis=1)
    for i in range(S):
        for j in range(batch.taxels_fz.shape[2]):
            cols[f"s{i}_tax{j:02d}"] = batch.taxels_fz[:, i, j]
    # frames before the first rig sample belong to the idle lead-in
    lead = t < rt[0]
    cols["phase"] = np.where(lead, "I", cols["phase"])
    cols["seg"] = np.where(lead, -1, cols["seg"])
    return pd.DataFrame(cols)


def n_sensors(df: pd.DataFrame) -> int:
    return sum(1 for c in df.columns if c.endswith("_fz") and c[1:-3].isdigit())


def taxel_matrix(df: pd.DataFrame, sensor: int) -> np.ndarray:
    """(n_frames, n_taxels) taxel Fz for one sensor (52 on GEN3, 85 on GEN4; read from the columns)."""
    pre = f"s{sensor}_tax"
    cols = [c for c in df.columns if c.startswith(pre) and c[len(pre):].isdigit()]
    return df[sorted(cols)].to_numpy()
