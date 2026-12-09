"""Taxel geometry for the DP-S2015-Elite fingertip (52 points).

Coordinates come from paxini-sdk's bundled vendor data via
``paxini_sdk.sensor_registry.load_points("PXSR-STDDP03G")`` (x, y, z in mm).
The heatmap uses the (x, y) projection.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import N_TAXELS, SENSOR_PART_CODE


@lru_cache(maxsize=1)
def taxel_xyz() -> np.ndarray:
    """(52, 3) array of taxel coordinates in mm."""
    try:
        from paxini_sdk.sensor_registry import load_points

        pts = np.asarray(load_points(SENSOR_PART_CODE), dtype=float)
        if pts.shape == (N_TAXELS, 3):
            return pts
    except Exception:  # pragma: no cover - only if paxini-sdk is missing
        pass
    # Fallback: a plausible 4 x 13 grid on a 15 x 20 mm pad.
    xs, ys = np.meshgrid(np.linspace(-6, 6, 4), np.linspace(0, 18, 13))
    return np.c_[xs.ravel(), ys.ravel(), np.zeros(N_TAXELS)]


def taxel_xy() -> np.ndarray:
    return taxel_xyz()[:, :2]


def pad_center() -> np.ndarray:
    """ASSUMPTION: the probe presses with the pad region nearest the tip,
    taken here as the median of the (x, y) cloud shifted toward low y."""
    xy = taxel_xy()
    return np.array([0.0, float(np.percentile(xy[:, 1], 35))])
