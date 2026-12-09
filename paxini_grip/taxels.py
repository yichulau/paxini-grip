"""Taxel geometry of the DP-S2015-Elite fingertip.

* GEN3 (52 points): coordinates come from paxini-sdk's bundled vendor data via
  ``paxini_sdk.sensor_registry.load_points("PXSR-STDDP03G")`` (x, y, z in mm);
  falls back to the in-house registry approximation.
* GEN4 (85 points): **APPROXIMATION.** Paxini ships the real layout only in the
  product bundle (``PX6AX-GEN4-DP-S2015-Elite.xlsx``, folder "Coordinates of
  Taxels"). Until that file is loaded, a uniform Fibonacci disc of the right
  point count and nominal size is used. Good enough for the mock and for the
  heatmap shape, NOT for sub-millimetre contact localisation.

The heatmap uses the (x, y) projection. The active generation comes from
:mod:`paxini_grip.gen`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .gen import active_profile


@lru_cache(maxsize=4)
def _taxel_xyz(gen: int) -> np.ndarray:
    from .gen import get_profile
    from .registry import lookup_sensor

    prof = get_profile(gen)
    if gen == 3:
        try:
            from paxini_sdk.sensor_registry import load_points

            pts = np.asarray(load_points(prof.part_code), dtype=float)
            if pts.shape == (prof.n_taxels, 3):
                return pts
        except Exception:  # paxini-sdk not installed -> in-house registry approximation
            pass
    xy = np.asarray(lookup_sensor(prof.model).default_coords_mm(), dtype=float)[:, :2]
    return np.c_[xy, np.zeros(len(xy))]


def taxel_xyz() -> np.ndarray:
    """(n_taxels, 3) array of taxel coordinates in mm for the active generation."""
    return _taxel_xyz(active_profile().gen)


def taxel_xy() -> np.ndarray:
    return taxel_xyz()[:, :2]


def pad_center() -> np.ndarray:
    """ASSUMPTION: the probe presses with the pad region nearest the tip,
    taken here as the median of the (x, y) cloud shifted toward low y."""
    xy = taxel_xy()
    return np.array([0.0, float(np.percentile(xy[:, 1], 35))])
