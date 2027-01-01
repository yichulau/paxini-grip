from __future__ import annotations

import numpy as np
import pytest

from paxini_grip.rerun_ui import (
    WORKER_RERUN_APP_ID,
    WorkerRerunHud,
    build_worker_mode_blueprint,
    resolve_surface_coords,
)
from paxini_grip.worker_finger_panels import (
    HEALTH_GREEN,
    HEALTH_GREY,
    HEALTH_RED,
    HEALTH_YELLOW,
    classify_finger_health,
    unwrap_dome_to_2d,
)


class _Points2D:
    def __init__(self, **kw):
        self.kw = kw

    @classmethod
    def from_fields(cls, **kw):
        return cls(**kw)


class _StubRR:
    Points2D = _Points2D

    def __init__(self):
        self.logged = []
        self.blueprints = []

    def SeriesLines(self, **kw):
        return ("SeriesLines", kw)

    def Boxes2D(self, **kw):
        return ("Boxes2D", kw)

    def log(self, path, obj, **kw):
        self.logged.append((path, obj, kw))

    def send_blueprint(self, bp, **kw):
        self.blueprints.append(bp)

    def frames(self, path):
        return [obj[1] for p, obj, _ in self.logged if p == path and isinstance(obj, tuple)]


def _spatial2d_names(container) -> list:
    out = []
    for child in getattr(container, "contents", []) or []:
        if type(child).__name__ == "Spatial2DView":
            out.append(child.name)
        out.extend(_spatial2d_names(child))
    return out


FOUR = [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip"), ("Ring-Tip", "ring_tip")]
TWO = [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip")]


def _dome():
    return resolve_surface_coords(85)[0][:85]


def _taxels(peak: int, n_hot: int = 10):
    pts = [(0, 0, 0)] * 85
    for i in range(n_hot):
        pts[i] = (0, 0, peak)
    return pts


def test_classify_finger_health_colour_priority():
    hot = _taxels(12)
    assert classify_finger_health("Index-Tip", connected=False).state == HEALTH_RED
    assert classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, 2.0), taxels=hot, fault=True).state == HEALTH_RED
    assert classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, 2.0), taxels=hot, drift=True).state == HEALTH_YELLOW
    touching = classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, 2.0), taxels=hot, total_taxels=85)
    assert touching.state == HEALTH_GREEN and touching.contact and touching.active_taxels == 10
    idle = classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, 0.02), taxels=[(0, 0, 0)] * 85)
    assert idle.state == HEALTH_GREY and not idle.contact and idle.active_taxels == 0
    assert classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, float("nan"))).state == HEALTH_RED


def test_health_labels_are_localised():
    off = classify_finger_health("Ring-Tip", connected=False)
    assert "TERPUTUS" in off.label("id")
    assert "DISCONNECTED" in off.label("en")
    on = classify_finger_health("Index-Tip", connected=True, force_n=(0, 0, 1.234), taxels=_taxels(12), total_taxels=85)
    assert on.label("id") == "1.23 N · 10/85 taksel · OK"


def test_unwrapped_dome_keeps_all_85_taxels_distinct():
    pos = unwrap_dome_to_2d(_dome())
    assert pos.shape == (85, 2)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(85) * 1e9
    assert d.min() > 1.0


@pytest.mark.parametrize("specs", [FOUR, TWO])
def test_blueprint_has_one_taxel_panel_per_detected_sensor(specs):
    bp = build_worker_mode_blueprint(specs, lang="id")
    names = [n for n in _spatial2d_names(bp.root_container) if n.endswith("-Tip")]
    assert names == [name for name, _ in specs]


def test_missing_expected_sensor_gets_explicit_disconnected_panel():
    rr = _StubRR()
    hud = WorkerRerunHud(rr, lang="id", controls=False)
    present = FOUR[:3]
    hud.set_fingers(
        present,
        {n: _dome() for n, _ in present},
        expected=[n for n, _ in FOUR],
        n_pts_by_name={n: 85 for n, _ in present},
    )
    assert [n for n, _ in hud.finger_panels.layout] == [n for n, _ in FOUR]
    assert hud.finger_panels.missing == ["Ring-Tip"]
    ring_frames = rr.frames("worker/fingers/ring_tip/frame")
    assert ring_frames and "TERPUTUS" in ring_frames[-1]["labels"][0]
    assert ring_frames[-1]["colors"][0] == (231, 76, 60)
    names = [n for n in _spatial2d_names(rr.blueprints[-1].root_container) if n.endswith("-Tip")]
    assert names == [n for n, _ in FOUR]


def test_panels_respond_independently_per_finger():
    rr = _StubRR()
    hud = WorkerRerunHud(rr, lang="en", controls=False)
    hud.set_fingers(FOUR, {n: _dome() for n, _ in FOUR}, n_pts_by_name={n: 85 for n, _ in FOUR})
    forces = {n: (0.0, 0.0, 0.0) for n, _ in FOUR}
    taxels = {n: [(0, 0, 0)] * 85 for n, _ in FOUR}
    forces["Index-Tip"] = (0.1, 0.0, 2.5)
    taxels["Index-Tip"] = _taxels(15, 12)
    health = hud.log_fingers(forces, taxels, drift=("Middle-Tip",), faults=())
    assert {n: h.state for n, h in health.items()} == {
        "Thumb-Tip": HEALTH_GREY,
        "Index-Tip": HEALTH_GREEN,
        "Middle-Tip": HEALTH_YELLOW,
        "Ring-Tip": HEALTH_GREY,
    }
    index_colors = [o.kw["colors"] for p, o, kw in rr.logged if p == "worker/fingers/index_tip/taxels" and "colors" in getattr(o, "kw", {})]
    thumb_colors = [o.kw["colors"] for p, o, kw in rr.logged if p == "worker/fingers/thumb_tip/taxels" and "colors" in getattr(o, "kw", {})]
    assert not np.array_equal(index_colors[-1][:12], thumb_colors[-1][:12])

    del forces["Ring-Tip"]
    health = hud.log_fingers(forces, taxels)
    assert health["Ring-Tip"].state == HEALTH_RED and not health["Ring-Tip"].connected
    assert health["Index-Tip"].state == HEALTH_GREEN


def test_taxel_positions_are_static_and_per_frame_updates_are_temporal():
    rr = _StubRR()
    hud = WorkerRerunHud(rr, lang="en", controls=False)
    hud.set_fingers(TWO, {n: _dome() for n, _ in TWO}, n_pts_by_name={n: 85 for n, _ in TWO})
    hud.log_fingers({n: (0.0, 0.0, 0.0) for n, _ in TWO}, {n: [(0, 0, 0)] * 85 for n, _ in TWO})
    for path, obj, kw in rr.logged:
        if not path.startswith("worker/fingers/"):
            continue
        if isinstance(obj, _Points2D) and "positions" in obj.kw:
            assert kw.get("static") is True
        else:
            assert not kw.get("static"), path


def test_worker_blueprint_app_id_is_versioned_to_reset_persisted_layouts():
    assert WORKER_RERUN_APP_ID != "paxini_worker_mode"
    assert WORKER_RERUN_APP_ID.startswith("paxini_worker_mode_v")
