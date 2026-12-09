"""Registry of PaXini PX-6AX GEN3 and GEN4 tactile sensor variants."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    """Hardware specification for one PaXini PX-6AX GEN3 or GEN4 sensor model."""

    vendor_part_code: str
    sensor_model: str
    sensor_class: str  # DP (fingertip), IP/CP (finger pad), MC (palm), U (wrap), GR (gripper)
    geometry: str
    grade: str  # Superior | Elite | Core | Omega | Gripper
    nominal_size_mm: Optional[int]
    n_points: int
    generation: str = "GEN3"  # "GEN3" | "GEN4"
    default_device_id: int = 0x01  # GEN4 factory UART address: DP=3, IP=2, CP/MC=1

    def default_coords_mm(self) -> np.ndarray:
        """Approximate (x, y) mm taxel coordinates when vendor XLSX coordinates are not loaded."""
        radius = float(self.nominal_size_mm or 15) / 2.0
        idx = np.arange(self.n_points, dtype=np.float32) + 0.5
        r = radius * np.sqrt(idx / float(self.n_points))
        theta = idx * (math.pi * (3.0 - math.sqrt(5.0)))
        return np.column_stack((r * np.cos(theta), r * np.sin(theta))).astype(np.float32)


# Verified GEN3 variants (12 models)
_GEN3_SENSORS: List[Dict[str, object]] = [
    {"vendor_part_code": "PXSR-STDMC03A", "sensor_model": "PX6AX-GEN3-MC-M2020-Elite", "sensor_class": "MC", "geometry": "palm", "grade": "Elite", "nominal_size_mm": 20, "n_points": 9, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDIP03B", "sensor_model": "PX6AX-GEN3-IP-S1610-Elite", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Elite", "nominal_size_mm": 16, "n_points": 25, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03F", "sensor_model": "PX6AX-GEN3-DP-S1813-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 13, "n_points": 31, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03D", "sensor_model": "PX6AX-GEN3-DP-S1813-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 13, "n_points": 51, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03G", "sensor_model": "PX6AX-GEN3-DP-S2015-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 15, "n_points": 52, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDIP03A", "sensor_model": "PX6AX-GEN3-IP-M2324-Core", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 24, "n_points": 68, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDCP03B", "sensor_model": "PX6AX-GEN3-CP-M3025-Core", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 30, "n_points": 77, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03E", "sensor_model": "PX6AX-GEN3-DP-S3013-Core", "sensor_class": "DP", "geometry": "integrated_tip_pad", "grade": "Core", "nominal_size_mm": 13, "n_points": 96, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03C", "sensor_model": "PX6AX-GEN3-DP-S2716-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 16, "n_points": 116, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03B", "sensor_model": "PX6AX-GEN3-DP-M2826-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 26, "n_points": 127, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDDP03A", "sensor_model": "PX6AX-GEN3-DP-L3530-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 30, "n_points": 135, "generation": "GEN3", "default_device_id": 1},
    {"vendor_part_code": "PXSR-STDCP03A", "sensor_model": "PX6AX-GEN3-CP-L5325-Omega", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Omega", "nominal_size_mm": 53, "n_points": 239, "generation": "GEN3", "default_device_id": 1},
]

# Official PX6AX GEN4 variants extracted from PX6AX_GEN4_Tactile_Sensor_User_Manual.pdf
# and PX6AX_GEN4_Gripper_Tactile_Sensor_User_Manual.pdf (18 models).
# Default UART device address = chip_select: DP=3, IP=2, CP=1, MC=1.
_GEN4_SENSORS: List[Dict[str, object]] = [
    {"vendor_part_code": "GEN4-DP-S1510-SUP", "sensor_model": "PX6AX-GEN4-DP-S1510-Superior", "sensor_class": "DP", "geometry": "fingertip", "grade": "Superior", "nominal_size_mm": 15, "n_points": 60, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-U-M3323-SUP", "sensor_model": "PX6AX-GEN4-U-M3323-Superior", "sensor_class": "U", "geometry": "finger_pad", "grade": "Superior", "nominal_size_mm": 33, "n_points": 126, "generation": "GEN4", "default_device_id": 2},
    {"vendor_part_code": "GEN4-MC-M2723-SUP", "sensor_model": "PX6AX-GEN4-MC-M2723-Superior", "sensor_class": "MC", "geometry": "palm", "grade": "Superior", "nominal_size_mm": 27, "n_points": 143, "generation": "GEN4", "default_device_id": 1},
    {"vendor_part_code": "GEN4-DP-S1813-ELITE", "sensor_model": "PX6AX-GEN4-DP-S1813-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 18, "n_points": 59, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-DP-S2015-ELITE", "sensor_model": "PX6AX-GEN4-DP-S2015-Elite", "sensor_class": "DP", "geometry": "fingertip", "grade": "Elite", "nominal_size_mm": 20, "n_points": 85, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-IP-S1610-ELITE", "sensor_model": "PX6AX-GEN4-IP-S1610-Elite", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Elite", "nominal_size_mm": 16, "n_points": 55, "generation": "GEN4", "default_device_id": 2},
    {"vendor_part_code": "GEN4-MC-M2020-ELITE", "sensor_model": "PX6AX-GEN4-MC-M2020-Elite", "sensor_class": "MC", "geometry": "palm", "grade": "Elite", "nominal_size_mm": 20, "n_points": 9, "generation": "GEN4", "default_device_id": 1},
    {"vendor_part_code": "GEN4-DP-S1813-CORE", "sensor_model": "PX6AX-GEN4-DP-S1813-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 18, "n_points": 86, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-DP-S2716-CORE", "sensor_model": "PX6AX-GEN4-DP-S2716-Core", "sensor_class": "DP", "geometry": "fingertip", "grade": "Core", "nominal_size_mm": 27, "n_points": 155, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-DP-S3013-CORE", "sensor_model": "PX6AX-GEN4-DP-S3013-Core", "sensor_class": "DP", "geometry": "integrated_tip_pad", "grade": "Core", "nominal_size_mm": 30, "n_points": 128, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-IP-M2015-CORE", "sensor_model": "PX6AX-GEN4-IP-M2015-Core", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 20, "n_points": 100, "generation": "GEN4", "default_device_id": 2},
    {"vendor_part_code": "GEN4-IP-M2324-CORE", "sensor_model": "PX6AX-GEN4-IP-M2324-Core", "sensor_class": "IP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 24, "n_points": 135, "generation": "GEN4", "default_device_id": 2},
    {"vendor_part_code": "GEN4-CP-M3025-CORE", "sensor_model": "PX6AX-GEN4-CP-M3025-Core", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Core", "nominal_size_mm": 30, "n_points": 144, "generation": "GEN4", "default_device_id": 1},
    {"vendor_part_code": "GEN4-DP-M2826-OMEGA", "sensor_model": "PX6AX-GEN4-DP-M2826-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 28, "n_points": 184, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-DP-L3530-OMEGA", "sensor_model": "PX6AX-GEN4-DP-L3530-Omega", "sensor_class": "DP", "geometry": "fingertip", "grade": "Omega", "nominal_size_mm": 35, "n_points": 203, "generation": "GEN4", "default_device_id": 3},
    {"vendor_part_code": "GEN4-CP-L5325-OMEGA", "sensor_model": "PX6AX-GEN4-CP-L5325-Omega", "sensor_class": "CP", "geometry": "finger_pad", "grade": "Omega", "nominal_size_mm": 53, "n_points": 246, "generation": "GEN4", "default_device_id": 1},
    {"vendor_part_code": "GEN4-GR-M2824", "sensor_model": "PX6AX-GEN4-GR-M2824-Gripper", "sensor_class": "GR", "geometry": "gripper_pad", "grade": "Gripper", "nominal_size_mm": 28, "n_points": 135, "generation": "GEN4", "default_device_id": 1},
    {"vendor_part_code": "GEN4-GR-M3525", "sensor_model": "PX6AX-GEN4-GR-M3525-Gripper", "sensor_class": "GR", "geometry": "gripper_pad", "grade": "Gripper", "nominal_size_mm": 35, "n_points": 150, "generation": "GEN4", "default_device_id": 1},
]


def _load_entries() -> List[SensorSpec]:
    repo_json = Path(__file__).resolve().parent.parent / "resources" / "sensor_registry.json"
    gen3_raw = _GEN3_SENSORS
    if repo_json.exists():
        loaded = json.loads(repo_json.read_text(encoding="utf-8")).get("sensors", [])
        if loaded:
            gen3_raw = loaded
    combined = list(gen3_raw) + list(_GEN4_SENSORS)
    return [
        SensorSpec(
            vendor_part_code=str(item["vendor_part_code"]),
            sensor_model=str(item["sensor_model"]),
            sensor_class=str(item["sensor_class"]),
            geometry=str(item["geometry"]),
            grade=str(item["grade"]),
            nominal_size_mm=int(item["nominal_size_mm"]) if item.get("nominal_size_mm") is not None else None,
            n_points=int(item["n_points"]),
            generation=str(item.get("generation", "GEN3")),
            default_device_id=int(item.get("default_device_id", 1)),
        )
        for item in combined
    ]


SENSORS: List[SensorSpec] = _load_entries()
_BY_PART_CODE: Dict[str, SensorSpec] = {s.vendor_part_code.upper(): s for s in SENSORS}
_BY_MODEL: Dict[str, SensorSpec] = {s.sensor_model.upper(): s for s in SENSORS}
_GEN3_BY_POINTS: Dict[int, SensorSpec] = {s.n_points: s for s in SENSORS if s.generation == "GEN3"}


def lookup_sensor(identifier: str, *, generation: Optional[str] = None) -> SensorSpec:
    """Look up a GEN3 or GEN4 sensor by part code (e.g. 'PXSR-STDDP03G') or model name."""
    key = identifier.strip().upper()
    if key in _BY_PART_CODE:
        return _BY_PART_CODE[key]
    if key in _BY_MODEL:
        return _BY_MODEL[key]
    candidates = [s for s in SENSORS if generation is None or s.generation.upper() == generation.upper()]
    for spec in candidates:
        if key in spec.sensor_model.upper() or key in spec.vendor_part_code.upper():
            return spec
    raise KeyError(
        f"Unknown PaXini sensor {identifier!r}. "
        f"Examples: 'PX6AX-GEN4-DP-S2015-Elite', 'PX6AX-GEN4-DP-S2716-Core', 'PXSR-STDDP03G'."
    )


def lookup_by_point_count(n_points: int, *, generation: str = "GEN3") -> Optional[SensorSpec]:
    """Resolve sensor variant from its distributed taxel count (unique for GEN3)."""
    if generation.upper() == "GEN3":
        return _GEN3_BY_POINTS.get(int(n_points))
    for s in SENSORS:
        if s.generation.upper() == generation.upper() and s.n_points == int(n_points):
            return s
    return None


def list_sensors(*, generation: Optional[str] = None) -> List[SensorSpec]:
    """Return registered PaXini sensor specs, optionally filtered by 'GEN3' or 'GEN4'."""
    if generation is None:
        return list(SENSORS)
    g = generation.upper()
    return [s for s in SENSORS if s.generation.upper() == g]
