"""Board / fingertip layout: 3 GEN4 boards x 2 tips, each board with one role.

    board1  press  2 tips side by side on the Z press head
    board2  grip   2 tips on the servo pinch-gripper jaws
    board3  probe  2 tips in the handheld baker probe (field data + spare)

Override the defaults with ``hardware/boards.json`` or ``PAXINI_BOARDS=<file>``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .config import BOARDS, TIPS_PER_BOARD

ROLES = ("press", "grip", "probe")


@dataclass(frozen=True)
class BoardSpec:
    name: str
    role: str
    port: str
    tips: tuple

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: role must be one of {ROLES}, got {self.role!r}")
        if len(self.tips) != TIPS_PER_BOARD:
            raise ValueError(f"{self.name}: expected {TIPS_PER_BOARD} tips, got {len(self.tips)}")


def parse_layout(raw: Sequence[dict]) -> List[BoardSpec]:
    boards = [BoardSpec(b["name"], b["role"], b.get("port", ""), tuple(b["tips"])) for b in raw]
    roles = [b.role for b in boards]
    dup = {r for r in roles if roles.count(r) > 1}
    if dup:
        raise ValueError(f"duplicate roles in layout: {sorted(dup)}")
    return boards


def load_layout(path: Optional[str | Path] = None) -> List[BoardSpec]:
    p = path or os.environ.get("PAXINI_BOARDS")
    if p is None and Path("hardware/boards.json").exists():
        p = "hardware/boards.json"
    raw = json.loads(Path(p).read_text())["boards"] if p else BOARDS
    return parse_layout(raw)


def board_for(role: str, layout: Optional[List[BoardSpec]] = None) -> BoardSpec:
    for b in layout or load_layout():
        if b.role == role:
            return b
    raise KeyError(f"no board with role {role!r} in layout")


def open_role_reader(role: str, mock: bool = False, layout=None, **kw):
    """Open the sensor reader for one role's board (2 tips). Mock returns None —
    mock paths simulate their own tips (MockSensorReader / MockGripper / mock probe)."""
    b = board_for(role, layout)
    if mock:
        return None
    from .sensor import open_sensor_reader
    return open_sensor_reader(b.port, n_sensors=TIPS_PER_BOARD, **kw)
