"""Multi-finger tactile CSV recorder and vendor host-app CSV replayer."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

from .boards import HandFrame, ModuleReading
from .protocol import FORCE_SCALE_N


def save_hand_frames_csv(frames: Sequence[HandFrame], out_path: Path, module_name: Optional[str] = None) -> None:
    """Write a single-module stream (or first module) to clean Newtons CSV."""
    if not frames:
        return
    first_mod = frames[0].modules[module_name] if module_name else frames[0].first_module()
    target_name = first_mod.module_name
    n_pts = first_mod.n_points

    header = ["timestamp_s", "module", "fx_n", "fy_n", "fz_n"]
    for i in range(n_pts):
        header.extend([f"t{i}_fx", f"t{i}_fy", f"t{i}_fz"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for frame in frames:
            if target_name not in frame.modules:
                continue
            m = frame.modules[target_name]
            row = [f"{frame.timestamp_s:.4f}", target_name, f"{m.fx:.3f}", f"{m.fy:.3f}", f"{m.fz:.3f}"]
            row.extend(f"{float(v):.3f}" for v in m.distributed.reshape(-1))
            writer.writerow(row)


def _parse_ts(val: str, idx: int) -> float:
    try:
        return float(val)
    except ValueError:
        parts = val.strip().split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        return idx * 0.02


def replay_csv(csv_path: Path) -> Iterator[HandFrame]:
    """Replay either paxini_grip CSVs or PaXini vendor host-app (pxsr-gen3 LSB) CSVs."""
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        is_vendor = any("1x1-Z" in c or "NxN" in c for c in header)
        has_module_col = len(header) > 1 and header[1] == "module"
        scale = FORCE_SCALE_N if is_vendor else 1.0
        t0: Optional[float] = None

        for seq, row in enumerate(reader, start=1):
            if len(row) < 4:
                continue
            t = _parse_ts(row[0], seq - 1)
            if t0 is None:
                t0 = t
            if has_module_col:
                mod_name = row[1]
                fx, fy, fz = float(row[2]) * scale, float(row[3]) * scale, float(row[4]) * scale
                rest = [float(v) * scale for v in row[5:]]
            else:
                mod_name = "Sensor-0"
                fx, fy, fz = float(row[1]) * scale, float(row[2]) * scale, float(row[3]) * scale
                rest = [float(v) * scale for v in row[4:]]

            n_pts = len(rest) // 3
            grid = (
                np.array(rest[: n_pts * 3], dtype=np.float32).reshape((n_pts, 3))
                if n_pts > 0
                else np.zeros((0, 3), dtype=np.float32)
            )
            yield HandFrame(
                timestamp_s=round(t - t0, 4),
                seq=seq,
                modules={mod_name: ModuleReading(module_name=mod_name, fx=fx, fy=fy, fz=fz, distributed=grid)},
            )
