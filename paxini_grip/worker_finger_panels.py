from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .voxel_map import is_fingertip_contact

FINGER_PANEL_ROOT = "worker/fingers"
ACTIVE_TAXEL_LSB = 3

HEALTH_GREEN = "green"
HEALTH_YELLOW = "yellow"
HEALTH_RED = "red"
HEALTH_GREY = "grey"

HEALTH_COLORS: Dict[str, Tuple[int, int, int]] = {
    HEALTH_GREEN: (46, 204, 113),
    HEALTH_YELLOW: (241, 196, 15),
    HEALTH_RED: (231, 76, 60),
    HEALTH_GREY: (149, 165, 166),
}

_UNWRAP_RADIUS_MM = 8.0
_UNWRAP_AXIS_Z_MM = -2.0
_FRAME_MARGIN_MM = 2.0
_FRAME_LINE_RADIUS = 0.35
_LABEL_ROOM_MM = 9.0
_TAXEL_RADIUS_MIN = 0.5
_TAXEL_RADIUS_MAX = 0.72
_DISCONNECTED_TAXEL_COLOR = (58, 64, 66)

_STATUS_TEXT: Dict[str, Dict[str, str]] = {
    "en": {
        "ok": "OK",
        "idle": "No contact",
        "drift": "Baseline drift",
        "fault": "Sensor fault",
        "disconnected": "DISCONNECTED",
        "taxels": "taxels",
    },
    "id": {
        "ok": "OK",
        "idle": "Tidak ada sentuhan",
        "drift": "Baseline bergeser",
        "fault": "Sensor bermasalah",
        "disconnected": "TERPUTUS",
        "taxels": "taksel",
    },
    "ms": {
        "ok": "OK",
        "idle": "Tiada sentuhan",
        "drift": "Garis dasar beralih",
        "fault": "Sensor rosak",
        "disconnected": "TERPUTUS",
        "taxels": "taksel",
    },
    "zh": {
        "ok": "正常",
        "idle": "无接触",
        "drift": "基线漂移",
        "fault": "传感器故障",
        "disconnected": "未连接",
        "taxels": "触点",
    },
}


def finger_slug(name: str) -> str:
    return str(name).lower().replace("-", "_")


def finger_panel_origin(slug: str) -> str:
    return f"{FINGER_PANEL_ROOT}/{slug}"


def unwrap_dome_to_2d(coords: np.ndarray) -> np.ndarray:
    c = np.asarray(coords, dtype=float)
    if c.ndim != 2 or c.shape[0] == 0:
        return np.zeros((0, 2), dtype=float)
    if c.shape[1] < 3:
        return np.column_stack([c[:, 0], -c[:, 1]])
    u = _UNWRAP_RADIUS_MM * np.arctan2(c[:, 0], c[:, 2] - _UNWRAP_AXIS_Z_MM)
    return np.column_stack([u, -c[:, 1]])


@dataclass(frozen=True)
class FingerHealth:
    name: str
    state: str
    status_key: str
    connected: bool
    force_n: float
    active_taxels: int
    total_taxels: int
    contact: bool
    drift: bool
    fault: bool

    @property
    def color(self) -> Tuple[int, int, int]:
        return HEALTH_COLORS[self.state]

    def label(self, lang: str = "id") -> str:
        text = _STATUS_TEXT.get(lang, _STATUS_TEXT["en"])
        if not self.connected:
            return text["disconnected"]
        return (
            f"{self.force_n:.2f} N · {self.active_taxels}/{self.total_taxels} {text['taxels']} · "
            f"{text[self.status_key]}"
        )


def classify_finger_health(
    name: str,
    *,
    connected: bool,
    force_n: Sequence[float] = (0.0, 0.0, 0.0),
    taxels: Sequence[Tuple[int, int, int]] = (),
    total_taxels: Optional[int] = None,
    drift: bool = False,
    fault: bool = False,
) -> FingerHealth:
    pts = list(taxels) if connected else []
    fz = float(force_n[2]) if connected and len(force_n) >= 3 else 0.0
    if not np.isfinite(fz):
        fault, fz = True, 0.0
    z = np.asarray([p[2] for p in pts], dtype=float) if pts else np.zeros(0)
    active = int(np.count_nonzero(z >= ACTIVE_TAXEL_LSB))
    total = int(total_taxels if total_taxels is not None else len(pts))
    contact = bool(connected and not fault and is_fingertip_contact(fz, pts))
    if not connected:
        state, key = HEALTH_RED, "disconnected"
    elif fault:
        state, key = HEALTH_RED, "fault"
    elif drift:
        state, key = HEALTH_YELLOW, "drift"
    elif contact:
        state, key = HEALTH_GREEN, "ok"
    else:
        state, key = HEALTH_GREY, "idle"
    return FingerHealth(
        name=str(name),
        state=state,
        status_key=key,
        connected=bool(connected),
        force_n=fz,
        active_taxels=active,
        total_taxels=total,
        contact=contact,
        drift=bool(drift) and bool(connected),
        fault=bool(fault) and bool(connected),
    )


def _frame_rect(positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(positions) == 0:
        return np.array([-10.0, -30.0]), np.array([20.0, 30.0])
    lo = positions.min(axis=0) - _FRAME_MARGIN_MM
    return lo, positions.max(axis=0) + _FRAME_MARGIN_MM - lo


@dataclass
class _Panel:
    name: str
    slug: str
    origin: str
    positions: np.ndarray
    total_taxels: int
    present: bool


class FingerPanelRenderer:
    def __init__(
        self,
        rr,
        *,
        lang: str = "id",
        default_coords: Optional[Callable[[], np.ndarray]] = None,
    ) -> None:
        self.rr = rr
        self.lang = lang
        self._default_coords = default_coords
        self._panels: List[_Panel] = []
        self._last_frame: Dict[str, Tuple[str, str]] = {}
        self.last_health: Dict[str, FingerHealth] = {}

    @property
    def layout(self) -> List[Tuple[str, str]]:
        return [(p.name, p.origin) for p in self._panels]

    @property
    def bounds(self) -> Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]:
        out = {}
        for p in self._panels:
            lo, size = _frame_rect(p.positions)
            hi = lo + size
            out[p.origin] = ((float(lo[0] - 1.0), float(hi[0] + 1.0)), (float(lo[1] - 1.0), float(hi[1] + _LABEL_ROOM_MM)))
        return out

    @property
    def missing(self) -> List[str]:
        return [p.name for p in self._panels if not p.present]

    def set_lang(self, lang: str) -> None:
        if lang != self.lang:
            self.lang = lang
            self._last_frame.clear()
            self._repaint_placeholders()

    def configure(
        self,
        specs: Sequence[Tuple[str, str]],
        coords_by_name: Mapping[str, np.ndarray],
        expected: Sequence[str] = (),
        n_pts_by_name: Optional[Mapping[str, int]] = None,
    ) -> List[Tuple[str, str]]:
        present_names = {name for name, _ in specs}
        panels: List[_Panel] = []
        for name, slug in specs:
            coords = coords_by_name.get(name)
            if coords is None and self._default_coords is not None:
                coords = self._default_coords()
            n = int((n_pts_by_name or {}).get(name, 0) or (0 if coords is None else len(coords)))
            positions = unwrap_dome_to_2d(coords[:n] if coords is not None else np.zeros((0, 3)))
            panels.append(_Panel(name, slug, finger_panel_origin(slug), positions, n, True))
        for name in expected:
            if name in present_names:
                continue
            coords = self._default_coords() if self._default_coords is not None else np.zeros((0, 3))
            slug = finger_slug(name)
            panels.append(_Panel(name, slug, finger_panel_origin(slug), unwrap_dome_to_2d(coords), len(coords), False))
        self._panels = panels
        self._last_frame.clear()
        self.last_health.clear()
        for p in panels:
            self._log_geometry(p)
        self._repaint_placeholders()
        return self.layout

    def _log_geometry(self, p: _Panel) -> None:
        rr = self.rr
        if len(p.positions):
            rr.log(f"{p.origin}/taxels", rr.Points2D(positions=p.positions), static=True)

    def _repaint_placeholders(self) -> None:
        for p in self._panels:
            if p.present:
                continue
            health = classify_finger_health(p.name, connected=False, total_taxels=p.total_taxels)
            self._log_panel(p, health, None)

    def _log_panel(self, p: _Panel, health: FingerHealth, taxels: Optional[Sequence[Tuple[int, int, int]]]) -> None:
        from .rerun_ui import pressure_colors

        rr = self.rr
        n = len(p.positions)
        self.last_health[p.name] = health
        if n:
            if health.connected and taxels is not None:
                fz = np.zeros(n, dtype=float)
                m = min(n, len(taxels))
                if m:
                    fz[:m] = np.clip(np.asarray([t[2] for t in taxels[:m]], dtype=float), 0.0, None)
                colors = pressure_colors(fz)
                radii = _TAXEL_RADIUS_MIN + np.clip(fz * 0.03, 0.0, _TAXEL_RADIUS_MAX - _TAXEL_RADIUS_MIN)
            else:
                colors = np.tile(np.asarray(_DISCONNECTED_TAXEL_COLOR, dtype=np.uint8), (n, 1))
                radii = np.full(n, _TAXEL_RADIUS_MIN)
            rr.log(f"{p.origin}/taxels", rr.Points2D.from_fields(colors=colors, radii=radii))
        label = health.label(self.lang)
        key = (health.state, label)
        if self._last_frame.get(p.name) == key:
            return
        self._last_frame[p.name] = key
        lo, size = _frame_rect(p.positions)
        rr.log(
            f"{p.origin}/frame",
            rr.Boxes2D(
                mins=[lo],
                sizes=[size],
                colors=[health.color],
                radii=_FRAME_LINE_RADIUS,
                labels=[label],
                show_labels=True,
            ),
        )

    def update(
        self,
        forces_n: Mapping[str, Sequence[float]],
        taxels_lsb: Mapping[str, Sequence[Tuple[int, int, int]]],
        *,
        drift: Sequence[str] = (),
        faults: Sequence[str] = (),
    ) -> Dict[str, FingerHealth]:
        drift_set, fault_set = set(drift), set(faults)
        for p in self._panels:
            if not p.present:
                continue
            connected = p.name in forces_n
            pts = list(taxels_lsb.get(p.name, ())) if connected else None
            health = classify_finger_health(
                p.name,
                connected=connected,
                force_n=forces_n.get(p.name, (0.0, 0.0, 0.0)),
                taxels=pts or (),
                total_taxels=p.total_taxels,
                drift=p.name in drift_set,
                fault=p.name in fault_set,
            )
            self._log_panel(p, health, pts)
        return dict(self.last_health)
