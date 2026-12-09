"""Registry of PaXini PX-6AX tactile sensor variants (GEN3 verified list + GEN4 model list)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    """Hardware specification for one PaXini PX-6AX GEN3 sensor model."""

    vendor_part_code: str
    sensor_model: str
    sensor_class: str  # DP (fingertip), IP/CP (finger pad), MC (palm)
    geometry: str
    grade: str  # Elite | Core | Omega
    nominal_size_mm: Optional[int]
    n_points: Optional[int]  # None = unknown (GEN4 models whose taxel count is not public)
    generation: int = 3
    n_points_confirmed: bool = True  # False = estimate / unknown, see docs/gen4_notes.md
    source: str = ""

    def default_coords_mm(self) -> np.ndarray:
        """Approximate (x, y) mm taxel coordinates when vendor XLSX coordinates are not loaded."""
        if self.n_points is None:
            raise ValueError(f"{self.sensor_model}: taxel count is unknown (GEN4 manual not public); "
                             "pass the count from the Paxini bundle xlsx")
        radius = float(self.nominal_size_mm or 15) / 2.0
        idx = np.arange(self.n_points, dtype=np.float32) + 0.5
        r = radius * np.sqrt(idx / float(self.n_points))
        theta = idx * (math.pi * (3.0 - math.sqrt(5.0)))
        return np.column_stack((r * np.cos(theta), r * np.sin(theta))).astype(np.float32)


# Built-in fallback matching resources/sensor_registry.json so the package works even if installed as a wheel.
_BUILTIN_SENSORS: List[Dict[str, object]] = [
    {"vendor_part_code": "PXSR-STDMC03A", "sensor_model": "PX6AX-GEN3-MC-M2020-Elite", "sensor_class": "MC", "geometry": "palm", "grade": "Elite", "nominal_size_mm": 20, "n_points": 9},
    {"vendor_part_code": "PXSR-STDIP03B", "sensor_model": "PX6AX-GEN3-IP-S1610-Elite", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Elite", "nominal_size_mm": 16, "n_points": 25},
    {"vendor_part_code": "PXSR-STDDP03F", "sensor_model": "PX6AX-GEN3-DP-S1813-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 13, "n_points": 31},
    {"vendor_part_code": "PXSR-STDDP03D", "sensor_model": "PX6AX-GEN3-DP-S1813-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 13, "n_points": 51},
    {"vendor_part_code": "PXSR-STDDP03G", "sensor_model": "PX6AX-GEN3-DP-S2015-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 15, "n_points": 52},
    {"vendor_part_code": "PXSR-STDIP03A", "sensor_model": "PX6AX-GEN3-IP-M2324-Core", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 24, "n_points": 68},
    {"vendor_part_code": "PXSR-STDCP03B", "sensor_model": "PX6AX-GEN3-CP-M3025-Core", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 30, "n_points": 77},
    {"vendor_part_code": "PXSR-STDDP03E", "sensor_model": "PX6AX-GEN3-DP-S3013-Core", "sensor_class": "DP", "geometry": "integrated_tip_pad", "grade": "Core", "nominal_size_mm": 13, "n_points": 96},
    {"vendor_part_code": "PXSR-STDDP03C", "sensor_model": "PX6AX-GEN3-DP-S2716-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 16, "n_points": 116},
    {"vendor_part_code": "PXSR-STDDP03B", "sensor_model": "PX6AX-GEN3-DP-M2826-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 26, "n_points": 127},
    {"vendor_part_code": "PXSR-STDDP03A", "sensor_model": "PX6AX-GEN3-DP-L3530-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 30, "n_points": 135},
    {"vendor_part_code": "PXSR-STDCP03A", "sensor_model": "PX6AX-GEN3-CP-L5325-Omega", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Omega", "nominal_size_mm": 53, "n_points": 239},
]

_G4_SRC = "https://www.paxini.com/en/ax/gen4"
# GEN4 model list from paxini.com/en/ax/gen4 (Aug-2026 launch). The vendor page gives NO taxel counts; only
# two are known from third parties (see docs/gen4_notes.md). vendor_part_code is unknown for every GEN4 SKU.
# (model, class, geometry, grade, nominal_mm (2nd dimension in the model name), n_points, confirmed, source)
_GEN4_MODELS = [
    ("PX6AX-GEN4-DP-S1510-Superior", "DP", "fingertip", "Superior", 10, None, False, ""),
    ("PX6AX-GEN4-U-M3323-Superior", "U", "u_shaped_tip_pad", "Superior", 23, None, False, ""),
    ("PX6AX-GEN4-MC-M2723-Superior", "MC", "palm", "Superior", 23, None, False, ""),
    ("PX6AX-GEN4-DP-S1813-Elite", "DP", "fingertip", "Elite", 13, None, False, ""),
    ("PX6AX-GEN4-DP-S2015-Elite", "DP", "fingertip", "Elite", 15, 85, True,
     "https://github.com/m-va/EnchantingHand (software/README.md, GEN4 manual V1.0.5, real sensor)"),
    ("PX6AX-GEN4-IP-S1610-Elite", "IP", "finger_pad", "Elite", 10, None, False, ""),
    ("PX6AX-GEN4-MC-M2020-Elite", "MC", "palm", "Elite", 20, None, False, ""),
    ("PX6AX-GEN4-DP-L3530-Omega", "DP", "fingertip", "Omega", 30, None, False, ""),
    ("PX6AX-GEN4-IP-L5325-Omega", "IP", "finger_pad", "Omega", 25, None, False, ""),
    ("PX6AX-GEN4-DP-M2826-Omega", "DP", "fingertip", "Omega", 26, None, False, ""),
    ("PX6AX-GEN4-DP-S1813-Core", "DP", "fingertip", "Core", 13, None, False, ""),
    ("PX6AX-GEN4-DP-S2716-Core", "DP", "fingertip", "Core", 16, None, False, ""),
    ("PX6AX-GEN4-DP-S3013-Core", "DP", "integrated_tip_pad", "Core", 13, None, False, ""),
    ("PX6AX-GEN4-IP-M2015-Core", "IP", "finger_pad", "Core", 15, None, False, ""),
    ("PX6AX-GEN4-IP-M2324-Core", "IP", "finger_pad", "Core", 24, None, False, ""),
    ("PX6AX-GEN4-IP-M3025-Core", "IP", "finger_pad", "Core", 25, None, False, ""),
    ("PX6AX-GEN4-SK-S1010-Neuron", "SK", "skin", "Neuron", 10, None, False, ""),
    ("PX6AX-GEN4-GR-M2824-Gripper", "GR", "gripper_pad", "Gripper", 24, 135, True,
     "https://github.com/langxin11/adaptive_tactile_gripper_description (config/sensors/paxini_m2824.yaml, 135 taxel sites)"),
    ("PX6AX-GEN4-GR-M3525-Gripper", "GR", "gripper_pad", "Gripper", 25, None, False, ""),
]


def _gen4_entries() -> List[SensorSpec]:
    return [
        SensorSpec(
            vendor_part_code="",
            sensor_model=m, sensor_class=c, geometry=g, grade=gr, nominal_size_mm=size, n_points=n,
            generation=4, n_points_confirmed=ok, source=src or _G4_SRC,
        )
        for (m, c, g, gr, size, n, ok, src) in _GEN4_MODELS
    ]


def _load_entries() -> List[SensorSpec]:
    repo_json = Path(__file__).resolve().parent.parent / "resources" / "sensor_registry.json"
    if repo_json.exists():
        raw = json.loads(repo_json.read_text(encoding="utf-8")).get("sensors", _BUILTIN_SENSORS)
    else:
        raw = _BUILTIN_SENSORS
    gen3 = [
        SensorSpec(
            vendor_part_code=str(item["vendor_part_code"]),
            sensor_model=str(item["sensor_model"]),
            sensor_class=str(item["sensor_class"]),
            geometry=str(item["geometry"]),
            grade=str(item["grade"]),
            nominal_size_mm=int(item["nominal_size_mm"]) if item.get("nominal_size_mm") is not None else None,
            n_points=int(item["n_points"]),
        )
        for item in raw
    ]
    return gen3 + _gen4_entries()


SENSORS: List[SensorSpec] = _load_entries()
_BY_PART_CODE: Dict[str, SensorSpec] = {s.vendor_part_code.upper(): s for s in SENSORS if s.vendor_part_code}
_BY_MODEL: Dict[str, SensorSpec] = {s.sensor_model.upper(): s for s in SENSORS}
_BY_POINTS: Dict[tuple, SensorSpec] = {(s.generation, s.n_points): s for s in SENSORS if s.n_points}


def lookup_sensor(identifier: str) -> SensorSpec:
    """Look up a sensor by vendor part code (GEN3, e.g. 'PXSR-STDDP03G') or model name (GEN3 or GEN4)."""
    key = identifier.strip().upper()
    if key in _BY_PART_CODE:
        return _BY_PART_CODE[key]
    if key in _BY_MODEL:
        return _BY_MODEL[key]
    for spec in SENSORS:
        if key in spec.sensor_model.upper():
            return spec
    raise KeyError(
        f"Unknown PaXini sensor {identifier!r}. "
        f"Known part codes: {sorted(_BY_PART_CODE.keys())}"
    )


def lookup_by_point_count(n_points: int, generation: int = 3) -> Optional[SensorSpec]:
    """Resolve sensor variant uniquely from its distributed taxel count (per generation)."""
    return _BY_POINTS.get((int(generation), int(n_points)))


def list_sensors(generation: Optional[int] = 3) -> List[SensorSpec]:
    """Return registered PaXini PX-6AX sensor specs (GEN3 by default; ``generation=4`` for GEN4, ``None`` for all)."""
    return [s for s in SENSORS if generation is None or s.generation == generation]
