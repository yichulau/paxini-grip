"""Host-side software zero-tare and thermal-drift compensation.

Warm bread coming off an oven or spiral cooler (28-35 C) slowly warms tactile
elastomers, causing small baseline offsets over long shifts. SoftwareTare
supports both explicit N-frame taring and automatic rolling baseline tracking
whenever the sensor is unloaded (between picks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ModuleOffset:
    resultant: np.ndarray  # shape (3,) float32
    distributed: np.ndarray  # shape (M, 3) float32


class SoftwareTare:
    """Per-module host-side baseline offset manager with optional rolling drift tracking."""

    def __init__(self, auto_track_threshold_n: float = 0.15, alpha: float = 0.05) -> None:
        self._offsets: Dict[str, ModuleOffset] = {}
        self._auto_track_threshold_n = auto_track_threshold_n
        self._alpha = alpha

    def set_zero(
        self,
        module_name: str,
        resultant_n: Tuple[float, float, float],
        distributed_n: np.ndarray,
    ) -> None:
        """Capture exact resting offset for one module."""
        self._offsets[module_name] = ModuleOffset(
            resultant=np.array(resultant_n, dtype=np.float32),
            distributed=distributed_n.astype(np.float32, copy=True),
        )

    def clear(self, module_name: str | None = None) -> None:
        if module_name is None:
            self._offsets.clear()
        else:
            self._offsets.pop(module_name, None)

    def apply(
        self,
        module_name: str,
        resultant_n: Tuple[float, float, float],
        distributed_n: np.ndarray,
        *,
        auto_track: bool = False,
    ) -> Tuple[Tuple[float, float, float], np.ndarray]:
        """Subtract stored zero-offset; optionally update offset slowly when unloaded."""
        res_arr = np.array(resultant_n, dtype=np.float32)
        dist_arr = distributed_n.astype(np.float32, copy=False)

        off = self._offsets.get(module_name)
        if off is None or off.distributed.shape != dist_arr.shape:
            return resultant_n, dist_arr

        corr_res = res_arr - off.resultant
        corr_dist = dist_arr - off.distributed
        # Normal force Fz cannot be physically negative after tare
        corr_res[2] = max(0.0, float(corr_res[2]))
        if corr_dist.size > 0:
            corr_dist[:, 2] = np.maximum(0.0, corr_dist[:, 2])

        if auto_track and float(corr_res[2]) < self._auto_track_threshold_n:
            a = self._alpha
            off.resultant = (1.0 - a) * off.resultant + a * res_arr
            off.distributed = (1.0 - a) * off.distributed + a * dist_arr

        return (
            round(float(corr_res[0]), 3),
            round(float(corr_res[1]), 3),
            round(float(corr_res[2]), 3),
        ), corr_dist
