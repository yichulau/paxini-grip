"""Registry of PaXini PX-6AX GEN3 tactile sensor variants."""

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
    n_points: int

    def default_coords_mm(self) -> np.ndarray:
        """Approximate (x, y) mm taxel coordinates when vendor XLSX coordinates are not loaded."""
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


def _load_entries() -> List[SensorSpec]:
    repo_json = Path(__file__).resolve().parent.parent / "resources" / "sensor_registry.json"
    if repo_json.exists():
        raw = json.loads(repo_json.read_text(encoding="utf-8")).get("sensors", _BUILTIN_SENSORS)
    else:
        raw = _BUILTIN_SENSORS
    return [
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


SENSORS: List[SensorSpec] = _load_entries()
_BY_PART_CODE: Dict[str, SensorSpec] = {s.vendor_part_code.upper(): s for s in SENSORS}
_BY_MODEL: Dict[str, SensorSpec] = {s.sensor_model.upper(): s for s in SENSORS}
_BY_POINTS: Dict[int, SensorSpec] = {s.n_points: s for s in SENSORS}


def lookup_sensor(identifier: str) -> SensorSpec:
    """Look up a GEN3 sensor by vendor part code (e.g. 'PXSR-STDDP03G') or model name."""
    key = identifier.strip().upper()
    if key in _BY_PART_CODE:
        return _BY_PART_CODE[key]
    if key in _BY_MODEL:
        return _BY_MODEL[key]
    for spec in SENSORS:
        if key in spec.sensor_model.upper():
            return spec
    raise KeyError(
        f"Unknown PaXini GEN3 sensor {identifier!r}. "
        f"Known part codes: {sorted(_BY_PART_CODE.keys())}"
    )


def lookup_by_point_count(n_points: int) -> Optional[SensorSpec]:
    """Resolve sensor variant uniquely from its distributed taxel count."""
    return _BY_POINTS.get(int(n_points))


def list_sensors() -> List[SensorSpec]:
    """Return all registered PaXini PX-6AX GEN3 sensor specifications."""
    return list(SENSORS)
