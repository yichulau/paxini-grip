"""CES showcase — the single Rerun layout for the 8-stage flow (WS-E, PAXINI-CES-ML-001).

``showcase_flow`` owns the state machine and the honesty rules. This module only renders a
``ShowcaseSnapshot`` with ``rerun`` / ``rerun.blueprint`` and drives the session from a frame stream.
The same ``ShowcaseDirector`` runs live boards and recorded replays, so a replay looks exactly like a
live run except for the REPLAY banner, which is derived from the data source and cannot be turned off.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .showcase_flow import (
    DEFAULT_SHOWCASE_MODEL_PATH,
    STAGE_TITLES,
    CapturedTouch,
    DataSource,
    FingerConfiguration,
    HardwareHealth,
    InvalidTransition,
    MeasuredCharacteristics,
    ModelOutput,
    Predictor,
    PredictionOutcome,
    ReplaySession,
    RevealCard,
    ReplaySource,
    SegmentKind,
    SensorFrame,
    ShowcaseError,
    ShowcaseSession,
    ShowcaseSnapshot,
    ShowcaseStage,
    TouchRecording,
    TouchSegmenter,
    check_model_matches_identity,
    humanize,
    load_recorded_fixture,
    make_model_predictor,
    mode_profile,
    verify_showcase_model,
)

APP_ID = "paxini_ces_showcase"
TIMELINE = "showcase_time"
FRAME_TIMELINE = "sensor_frame"
ROOT = "showcase"
CARD_PATHS = {
    "header": f"{ROOT}/cards/header",
    "stages": f"{ROOT}/cards/stages",
    "health": f"{ROOT}/cards/health",
    "model": f"{ROOT}/cards/model",
    "progress": f"{ROOT}/cards/progress",
    "reveal": f"{ROOT}/cards/reveal",
    "measured": f"{ROOT}/cards/measured",
}
DOME_ROOT = f"{ROOT}/domes"
TIMELINE_ROOT = f"{ROOT}/timeline"
CURVES_ROOT = f"{ROOT}/curves"

CANVAS = (16, 18, 22)
LOADING_TEAL = (68, 206, 188)
RELEASE_AMBER = (245, 180, 72)
AXIS_GREY = (96, 104, 116)
FINGER_COLORS = ((68, 206, 188), (245, 180, 72), (120, 175, 255), (232, 121, 160))
TIMELINE_WINDOW_S = 8.0
CURVE_W, CURVE_H = 100.0, 80.0
DOME_EYE = (0.0, -6.0, 46.0)
DOME_TARGET = (0.0, 12.6, 3.0)


def _rr():
    from .rerun_ui import _import_rerun

    return _import_rerun()


# ---------------------------------------------------------------------------
# Markdown cards (pure functions of a snapshot — unit-tested without a viewer)
# ---------------------------------------------------------------------------


def _fmt(value: Optional[float], unit: str = "", digits: int = 2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}{(' ' + unit) if unit else ''}"


def replay_banner_lines(snap: ShowcaseSnapshot) -> List[str]:
    if snap.replay is None:
        return []
    line = f"**`{snap.replay.banner}`** recorded data, not a live glove"
    if snap.fingers.is_derived:
        line += f"  **`{snap.fingers.derived_badge}`** {snap.fingers.derived_detail}"
    return [line]


def view_suffix(snap_or_replay: object) -> str:
    replay = getattr(snap_or_replay, "replay", snap_or_replay)
    return " · REPLAY" if replay is not None else ""


def format_header(snap: ShowcaseSnapshot) -> str:
    p = snap.profile
    subtitle = p.subtitle
    if p.requires_product and snap.product:
        subtitle = (
            f"Product declared by the operator: **{humanize(snap.product)}** — freshness estimate only. "
            "Not a blind test."
        )
    lines = [f"## {p.badge}"]
    lines += replay_banner_lines(snap)
    f = snap.fingers
    lines.append(
        f"{subtitle}  ·  **Active fingers:** {f.label}  ·  "
        f"Demonstration {snap.demonstration}"
    )
    return "\n\n".join(lines)


def format_stage_tracker(snap: ShowcaseSnapshot) -> str:
    lines = [f"### Stage {int(snap.stage)} of 8", ""]
    for stage in ShowcaseStage:
        title = STAGE_TITLES[stage]
        if stage is snap.stage:
            lines.append(f"- **▶ {int(stage)} · {title}**")
        else:
            lines.append(f"- {int(stage)} · {title}")
    return "\n".join(lines)


def format_health(snap: ShowcaseSnapshot) -> str:
    h = snap.health
    lines = [f"### Hardware · `{snap.readiness.value}`", ""]
    if h.source is DataSource.REPLAY:
        lines.append("- **Source:** recorded replay file")
        if snap.replay is not None:
            lines.append(f"- **Episode:** `{snap.replay.episode_id}`")
        calib = "not recorded in fixture"
        fw = h.firmware or "not recorded in fixture"
    else:
        lines.append("- **Source:** Live Paxini GEN4 glove")
        calib = "zeroed in free air" if h.calibrated else "NOT zeroed"
        fw = h.firmware or "not reported"
    lines.append(f"- **Fingers:** {h.fingers.profile_name} · detected from {h.fingers.detected_from}")
    lines.append(f"- **Rate:** {_fmt(h.sample_rate_hz, 'Hz', 1)} · **Firmware:** {fw}")
    lines.append(f"- **Calibration:** {calib}")
    if h.faults:
        lines.append(f"- **Faults:** {', '.join(h.faults)}")
    for reason in snap.readiness_reasons:
        lines.append(f"- `{snap.readiness.value}` {reason}")
    return "\n".join(lines)


def format_model(snap: ShowcaseSnapshot) -> str:
    m = snap.model
    gen = f"Gen {m.generation}" if m.generation is not None else "generation unknown"
    calib = {
        "RELIABILITY_VERIFIED": f"reliability verified (ECE {_fmt(m.ece, '', 3)})",
        "TEMPERATURE_SCALED": f"temperature-scaled (T = {_fmt(m.temperature, '', 3)}); reliability not verified",
        "UNCALIBRATED": "uncalibrated — no percentages shown",
    }[m.calibration.value]
    acc = m.heldout_accuracy(snap.profile.mode, snap.fingers.count)
    lines = [
        f"### Model · `{m.short_sha}`",
        "",
        f"- **{m.name}** · {m.architecture} · {gen} · {len(m.class_names)} classes",
        f"- **Confidence:** {calib}",
        f"- **Held-out accuracy:** {f'{100.0 * acc[0]:.1f}% ({acc[1]})' if acc else 'not reported for this layout'}",
        f"- **OOD limit:** {_fmt(m.ood_threshold, '', 2) if m.ood_available else 'not available'} · non-bread rejection rate "
        + ("recorded" if m.non_bread_rejection_validated else "**not in model metadata**"),
    ]
    return "\n".join(lines)


def format_progress(snap: ShowcaseSnapshot) -> str:
    pr = snap.progress
    lines = [f"### Touches · {pr.done} of {pr.min_touches}" + (f" (max {pr.max_touches})" if pr.max_touches != pr.min_touches else "")]
    lines.append("")
    lines.append(f"**{snap.prompt}**")
    if snap.notice:
        lines.append("")
        lines.append(f"> {snap.notice}")
    return "\n".join(lines)


def format_reveal(snap: ShowcaseSnapshot) -> str:
    lines = replay_banner_lines(snap)
    if snap.stage is ShowcaseStage.RESET:
        lines += ["## Ready for the next sample", "", snap.notice or "Previous results cleared."]
        return "\n\n".join(lines)
    card = snap.reveal
    if card is None or snap.stage not in (ShowcaseStage.REVEAL, ShowcaseStage.MEASURED_CHARACTERISTICS):
        lines += ["### Result", "", "The result appears after the touch analysis. Nothing is predicted before then."]
        return "\n\n".join(lines)
    lines.append(f"## {card.headline}")
    if card.product_declared and card.product:
        lines.append(f"Declared product (operator): **{card.product}**")
    if card.outcome is PredictionOutcome.CONFIDENT:
        if card.confidence_text:
            lines.append(card.confidence_text)
        if card.accuracy_text:
            lines.append(card.accuracy_text)
    else:
        lines.extend(f"- {r}" for r in card.reasons)
    if card.verdict:
        lines.append(f"**Factory verdict:** `{card.verdict}`")
    basis = [f"{card.n_touches} touch" + ("es" if card.n_touches != 1 else "")]
    if card.probability_source:
        basis.append(card.probability_source)
    if card.ood_text:
        basis.append(card.ood_text)
    lines.append("Basis: " + " · ".join(basis))
    if card.gate_source:
        lines.append(f"Decision rule: {card.gate_source}")
    lines.append(f"Model: {card.model_label}")
    return "\n\n".join(lines)


def _measured_rows(m: MeasuredCharacteristics) -> List[Tuple[str, str]]:
    return [
        ("Peak normal force", _fmt(m.peak_fz_n, "N")),
        ("Peak tangential shear", _fmt(m.peak_shear_n, "N")),
        ("Shear / normal at peak", _fmt(m.shear_to_normal_at_peak, "", 2)),
        ("Peak contact area", _fmt(m.peak_area_mm2, "mm²", 0)),
        ("Active taxels at peak", str(m.active_taxels_at_peak)),
        ("Peak pressure", _fmt(m.peak_pressure_kpa, "kPa", 1)),
        ("Loading-phase force drops", str(m.loading_force_drops)),
        ("Loading time", _fmt(m.loading_time_s, "s")),
        ("Release time", _fmt(m.release_time_s, "s")),
        ("Area retention on release", _fmt(m.area_retention_on_release, "", 2)),
        ("Finger imbalance", _fmt(m.finger_imbalance, "", 2)),
    ]


def format_measured(snap: ShowcaseSnapshot) -> str:
    if not snap.touches:
        return "### Measured tactile characteristics\n\nMeasured values from the glove appear after each touch."
    lines = ["### Measured tactile characteristics", "", "Measured from the sensor arrays only — not model outputs.", ""]
    header = "| Quantity | " + " | ".join(f"Touch {t.index}" for t in snap.touches) + " |"
    lines.append(header)
    lines.append("|" + " --- |" * (len(snap.touches) + 1))
    rows = [_measured_rows(t.measured) for t in snap.touches]
    for i, (label, _v) in enumerate(rows[0]):
        lines.append(f"| {label} | " + " | ".join(r[i][1] for r in rows) + " |")
    last = snap.touches[-1].measured
    lines += ["", f"**Per finger · touch {snap.touches[-1].index}**", "", "| Finger | Peak Fz (N) | Peak shear (N) | Peak area (mm²) | CoP (mm) |", "| --- | --- | --- | --- | --- |"]
    for fm in last.per_finger:
        cop = f"{fm.cop_mm[0]:.1f}, {fm.cop_mm[1]:.1f}" if fm.cop_mm else "—"
        lines.append(f"| {fm.name} | {fm.peak_fz_n:.2f} | {fm.peak_shear_n:.2f} | {fm.peak_area_mm2:.0f} | {cop} |")
    return "\n".join(lines)


def format_all_cards(snap: ShowcaseSnapshot) -> Dict[str, str]:
    return {
        "header": format_header(snap),
        "stages": format_stage_tracker(snap),
        "health": format_health(snap),
        "model": format_model(snap),
        "progress": format_progress(snap),
        "reveal": format_reveal(snap),
        "measured": format_measured(snap),
    }


# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------


def dome_layout(fingers: FingerConfiguration) -> Tuple[str, int]:
    """4 domes as a 2 x 2 grid (readable size), 2 or 3 side by side."""
    return ("grid", 2) if fingers.count >= 4 else ("horizontal", fingers.count)


def build_showcase_blueprint(fingers: FingerConfiguration, *, replay: Optional[object]):
    _, rrb = _rr()
    sfx = view_suffix(replay)
    derived = " · DERIVED" if fingers.is_derived else ""
    domes = [
        rrb.Spatial3DView(
            origin=f"{DOME_ROOT}/{slug}",
            name=f"{name} · {n} taxels{derived}{sfx}",
            background=CANVAS,
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(position=DOME_EYE, look_target=DOME_TARGET, eye_up=(0.0, 1.0, 0.0)),
        )
        for (name, slug), n in zip(fingers.specs, fingers.taxels_per_finger)
    ]
    kind, cols = dome_layout(fingers)
    dome_block = rrb.Grid(*domes, grid_columns=cols) if kind == "grid" else rrb.Horizontal(*domes)
    window = rrb.VisibleTimeRange(
        TIMELINE,
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-TIMELINE_WINDOW_S),
        end=rrb.TimeRangeBoundary.cursor_relative(),
    )
    timeline = rrb.Vertical(
        rrb.TimeSeriesView(origin=f"{TIMELINE_ROOT}/fz", name=f"Contact timeline · Fz (N){sfx}", time_ranges=window),
        rrb.TimeSeriesView(origin=f"{TIMELINE_ROOT}/shear", name=f"|Fxy| shear (N){sfx}", time_ranges=window),
        rrb.TimeSeriesView(origin=f"{TIMELINE_ROOT}/area", name=f"Contact area (mm²){sfx}", time_ranges=window),
    )
    curves = rrb.Spatial2DView(
        origin=CURVES_ROOT,
        name=f"Loading / release · Fz vs area{sfx}",
        background=CANVAS,
        visual_bounds=rrb.VisualBounds2D(x_range=[-14.0, CURVE_W + 10.0], y_range=[-8.0, CURVE_H + 12.0]),
    )
    left = rrb.Vertical(
        rrb.TextDocumentView(origin=CARD_PATHS["stages"], name="Stage"),
        rrb.TextDocumentView(origin=CARD_PATHS["progress"], name="Touch progress"),
        rrb.TextDocumentView(origin=CARD_PATHS["health"], name="Hardware health"),
        rrb.TextDocumentView(origin=CARD_PATHS["model"], name="Model identity"),
        row_shares=[0.27, 0.17, 0.28, 0.28],
    )
    center = rrb.Vertical(
        dome_block,
        rrb.Horizontal(timeline, curves, column_shares=[0.56, 0.44]),
        row_shares=[0.52, 0.48],
    )
    right = rrb.Vertical(
        rrb.TextDocumentView(origin=CARD_PATHS["reveal"], name=f"Result{sfx}"),
        rrb.TextDocumentView(origin=CARD_PATHS["measured"], name=f"Measured characteristics{sfx}"),
        row_shares=[0.40, 0.60],
    )
    root = rrb.Vertical(
        rrb.TextDocumentView(origin=CARD_PATHS["header"], name=f"CES showcase{sfx}"),
        rrb.Horizontal(left, center, right, column_shares=[0.22, 0.50, 0.28]),
        row_shares=[0.14, 0.86],
    )
    return rrb.Blueprint(root, rrb.TimePanel(state="collapsed"), collapse_panels=True)


# ---------------------------------------------------------------------------
# Rerun view
# ---------------------------------------------------------------------------


def _curve_points(area: np.ndarray, fz: np.ndarray, area_max: float, fz_max: float) -> np.ndarray:
    x = np.clip(area / max(area_max, 1e-6), 0.0, 1.0) * CURVE_W
    y = CURVE_H - np.clip(fz / max(fz_max, 1e-6), 0.0, 1.0) * CURVE_H
    return np.column_stack([x, y])


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(value))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if value <= m * exp:
            return float(m * exp)
    return float(10 * exp)


class ShowcaseRerunView:
    def __init__(self, rec, fingers: FingerConfiguration, *, replay: Optional[object]) -> None:
        self.rec = rec
        self.fingers = fingers
        self.replay = replay
        self.rr, _ = _rr()
        from .rerun_ui import compute_dome_normals, pressure_colors, resolve_surface_coords

        self._pressure_colors = pressure_colors
        self.coords: Dict[str, np.ndarray] = {}
        self.normals: Dict[str, np.ndarray] = {}
        for (name, slug), n in zip(fingers.specs, fingers.taxels_per_finger):
            coords, _label = resolve_surface_coords(int(n))
            self.coords[slug] = np.asarray(coords, dtype=float)
            self.normals[slug] = compute_dome_normals(self.coords[slug])
        self._frame_index = 0
        self._curve_touch_count = 0

    @property
    def blueprint(self):
        return build_showcase_blueprint(self.fingers, replay=self.replay)

    def coords_for_measurement(self) -> Optional[np.ndarray]:
        first = self.coords.get(self.fingers.slugs[0])
        return first

    def set_time(self, t_s: float) -> None:
        self.rec.set_time(TIMELINE, duration=float(t_s))

    def log_static(self) -> None:
        rr = self.rr
        for idx, (name, slug) in enumerate(self.fingers.specs):
            coords = self.coords[slug]
            self.rec.log(f"{DOME_ROOT}/{slug}/shell", rr.Points3D(coords, colors=[(34, 72, 78)] * len(coords), radii=0.22), static=True)
            color = FINGER_COLORS[idx % len(FINGER_COLORS)]
            for metric in ("fz", "shear", "area"):
                self.rec.log(f"{TIMELINE_ROOT}/{metric}/{slug}", rr.SeriesLines(colors=color, names=name, widths=2.0), static=True)
        box = [[0.0, 0.0], [0.0, CURVE_H], [CURVE_W, CURVE_H]]
        self.rec.log(f"{CURVES_ROOT}/axes", rr.LineStrips2D([box], colors=AXIS_GREY, radii=0.25), static=True)

    def render(self, snap: ShowcaseSnapshot, t_s: float) -> None:
        self.set_time(t_s)
        for key, text in format_all_cards(snap).items():
            self.rec.log(CARD_PATHS[key], self.rr.TextDocument(text, media_type=self.rr.MediaType.MARKDOWN))
        if snap.stage is ShowcaseStage.RESET and self._curve_touch_count:
            for i in range(1, self._curve_touch_count + 1):
                for part in ("loading", "release"):
                    self.rec.log(f"{CURVES_ROOT}/touches/{i}/{part}", self.rr.Clear(recursive=False))
            self.rec.log(f"{CURVES_ROOT}/labels", self.rr.Clear(recursive=False))
            self._curve_touch_count = 0

    def log_frame(self, frame: SensorFrame) -> None:
        rr = self.rr
        self.set_time(frame.t_s)
        self.rec.set_time(FRAME_TIMELINE, sequence=self._frame_index)
        self._frame_index += 1
        tax = np.asarray(frame.taxels_lsb)
        wr = np.asarray(frame.wrench_n, dtype=float)
        met = None if frame.contact_metrics is None else np.asarray(frame.contact_metrics, dtype=float)
        for f, (name, slug) in enumerate(self.fingers.specs):
            coords = self.coords[slug]
            pts = tax[f].astype(float)
            n = min(len(pts), len(coords))
            fz_vals = np.clip(pts[:n, 2], 0.0, None)
            colors = self._pressure_colors(fz_vals)
            radii = 0.32 + np.clip(fz_vals * 0.035, 0.0, 0.95)
            self.rec.log(f"{DOME_ROOT}/{slug}/taxels", rr.Points3D(coords[:n], colors=colors, radii=radii))
            pressed = fz_vals > 0
            if np.any(pressed):
                mag = np.clip(fz_vals[pressed] * 0.28, 0.6, 7.0)[:, None]
                tilt = np.column_stack([pts[:n][pressed, 0] * 0.14, pts[:n][pressed, 1] * 0.14, np.zeros(int(pressed.sum()))])
                vecs = self.normals[slug][:n][pressed] * mag + tilt
                self.rec.log(f"{DOME_ROOT}/{slug}/arrows", rr.Arrows3D(origins=coords[:n][pressed], vectors=vecs, colors=colors[pressed], radii=0.12))
            else:
                self.rec.log(f"{DOME_ROOT}/{slug}/arrows", rr.Arrows3D(origins=np.zeros((0, 3)), vectors=np.zeros((0, 3))))
            fz = max(0.0, float(wr[f, 2]))
            shear = float(math.hypot(wr[f, 0], wr[f, 1]))
            if met is not None and met.shape[0] == self.fingers.count:
                area = float(np.nan_to_num(met[f, 0]))
            else:
                from .config import FINGERTIP_AREA_M2

                area = float((pts[:n, 2] > 0).sum()) * FINGERTIP_AREA_M2 * 1e6 / max(1, n)
            self.rec.log(f"{TIMELINE_ROOT}/fz/{slug}", rr.Scalars(fz))
            self.rec.log(f"{TIMELINE_ROOT}/shear/{slug}", rr.Scalars(shear))
            self.rec.log(f"{TIMELINE_ROOT}/area/{slug}", rr.Scalars(area))

    def mark_stream_gap(self, t_s: float) -> None:
        """No sensor data follows (end of a recording): break the timeline lines instead of interpolating."""
        self.set_time(t_s)
        for slug in self.fingers.slugs:
            for metric in ("fz", "shear", "area"):
                self.rec.log(f"{TIMELINE_ROOT}/{metric}/{slug}", self.rr.Clear(recursive=False))

    def log_touch_curves(self, touches: Sequence[CapturedTouch], t_s: float) -> None:
        rr = self.rr
        self.set_time(t_s)
        area_max = _nice_ceiling(max(float(t.recording.area_mm2().sum(axis=1).max()) for t in touches))
        fz_max = _nice_ceiling(max(max(t.measured.peak_fz_n, 0.1) for t in touches))
        for i, touch in enumerate(touches):
            m = touch.measured
            area = touch.recording.area_mm2().sum(axis=1)
            fz = np.clip(np.nan_to_num(np.asarray(touch.recording.wrench_n, dtype=float)[:, :, 2]), 0.0, None).sum(axis=1)
            load = _curve_points(area[m.onset_index : m.peak_index + 1], fz[m.onset_index : m.peak_index + 1], area_max, fz_max)
            rel = _curve_points(area[m.peak_index : m.end_index + 1], fz[m.peak_index : m.end_index + 1], area_max, fz_max)
            latest = i == len(touches) - 1
            alpha = 255 if latest else 90
            self.rec.log(f"{CURVES_ROOT}/touches/{touch.index}/loading", rr.LineStrips2D([load], colors=[(*LOADING_TEAL, alpha)], radii=0.7 if latest else 0.4))
            self.rec.log(f"{CURVES_ROOT}/touches/{touch.index}/release", rr.LineStrips2D([rel], colors=[(*RELEASE_AMBER, alpha)], radii=0.7 if latest else 0.4))
        self._curve_touch_count = len(touches)
        labels = [
            ((-8.0, 0.0), f"{fz_max:g} N"),
            ((-5.0, CURVE_H), "0"),
            ((CURVE_W, CURVE_H + 5.0), f"{area_max:g} mm²"),
            ((CURVE_W * 0.45, CURVE_H + 5.0), "total contact area"),
            ((10.0, -4.0), "total Fz"),
        ]
        self.rec.log(
            f"{CURVES_ROOT}/labels",
            rr.Points2D([p for p, _ in labels], labels=[s for _, s in labels], radii=0.01, colors=AXIS_GREY, show_labels=True),
        )


# ---------------------------------------------------------------------------
# Director — one driver for live and replay
# ---------------------------------------------------------------------------


@dataclass
class DirectorTiming:
    analysing_hold_s: float = 1.5
    reveal_hold_s: float = 6.0
    measured_hold_s: Optional[float] = 10.0
    reset_hold_s: float = 2.0
    auto_start: bool = True


class ShowcaseDirector:
    def __init__(
        self,
        session: ShowcaseSession,
        view: ShowcaseRerunView,
        predictor: Optional[Predictor],
        *,
        segmenter: Optional[TouchSegmenter] = None,
        timing: Optional[DirectorTiming] = None,
    ) -> None:
        self.session = session
        self.view = view
        self.predictor = predictor
        self.segmenter = segmenter or TouchSegmenter(session.health.fingers, sample_rate_hz=session.health.sample_rate_hz)
        self.timing = timing or DirectorTiming()
        self._stage_t = 0.0
        self._last_key: Optional[tuple] = None
        self._pending_output: Optional[ModelOutput] = None
        self.now = 0.0
        self.stage_log: List[Tuple[float, ShowcaseStage, str]] = []
        self.reveals: List[RevealCard] = []

    def _render(self, t: float, *, force: bool = False) -> None:
        s = self.session
        key = (s.stage, s.notice, len(s.touches), s.demonstration, s.profile.mode, id(s.reveal))
        if key == self._last_key and not force:
            return
        if self._last_key is None or key[0] != self._last_key[0]:
            self._stage_t = t
            reason = s.history[-1].reason if s.history else "session start"
            self.stage_log.append((t, s.stage, reason))
            if s.stage is ShowcaseStage.REVEAL and s.reveal is not None:
                self.reveals.append(s.reveal)
        self._last_key = key
        self.view.render(s.snapshot(), t)

    def start(self, t: float = 0.0) -> None:
        self.now = t
        self.view.log_static()
        self._render(t, force=True)
        self.tick(t)

    def _predict(self, recording: TouchRecording) -> Optional[ModelOutput]:
        if self.predictor is None:
            return None
        try:
            return self.predictor(recording)
        except Exception as exc:  # inference failure is shown, never papered over
            self.session.notice = f"Model inference failed: {exc}"
            return None

    def _handle(self, ev, t: float) -> None:
        if ev is None:
            return
        s = self.session
        if ev.kind is SegmentKind.ONSET and s.stage in (ShowcaseStage.AWAITING_CONTACT, ShowcaseStage.REQUEST_TOUCH):
            s.contact_onset()
        elif ev.kind is SegmentKind.RELEASE and s.stage is ShowcaseStage.LIVE_CONTACT:
            captured = s.contact_release(ev.recording, coords_mm=self.view.coords_for_measurement())
            if captured is not None:
                self.view.log_touch_curves(s.touches, t)
                self._pending_output = self._predict(ev.recording)
        elif ev.kind is SegmentKind.REJECT and s.stage is ShowcaseStage.LIVE_CONTACT:
            s.reject_touch(ev.reason)
        self._render(t)

    def frame(self, frame: SensorFrame) -> None:
        self.now = float(frame.t_s)
        self.view.log_frame(frame)
        self._handle(self.segmenter.push(frame), self.now)
        self.tick(self.now)

    def end_of_stream(self) -> None:
        self._handle(self.segmenter.flush(), self.now)
        self.view.mark_stream_gap(self.now + 1e-3)

    def tick(self, t: float) -> None:
        self.now = max(self.now, float(t))
        s = self.session
        dt = self.now - self._stage_t
        tm = self.timing
        if s.stage is ShowcaseStage.READY and tm.auto_start and s.health.is_ready:
            s.start()
        elif s.stage is ShowcaseStage.ANALYSING and dt >= tm.analysing_hold_s:
            s.analyse(self._pending_output)
            self._pending_output = None
        elif s.stage is ShowcaseStage.REVEAL and dt >= tm.reveal_hold_s:
            s.show_measured_characteristics()
        elif s.stage is ShowcaseStage.MEASURED_CHARACTERISTICS and tm.measured_hold_s is not None and dt >= tm.measured_hold_s:
            s.request_reset()
        elif s.stage is ShowcaseStage.RESET and dt >= tm.reset_hold_s:
            s.complete_reset()
        self._render(self.now)

    def operator_key(self, key: str) -> None:
        s = self.session
        try:
            if key == "r" and s.stage is not ShowcaseStage.READY:
                s.request_reset()
            elif key == "f" and s.stage is ShowcaseStage.REQUEST_TOUCH:
                s.finish_early("operator ended the touch sequence")
            elif key == "m" and s.stage is ShowcaseStage.REVEAL:
                s.show_measured_characteristics()
            elif key in ("a", "c"):
                s.mode_change(key.upper())
        except (InvalidTransition, ShowcaseError) as exc:
            s.notice = str(exc)
        self._render(self.now)


# ---------------------------------------------------------------------------
# Recorded replay (REPLAY is derived from the data source; no switch exists)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayScenario:
    name: str
    mode: str
    fixtures: Tuple[str, ...]
    fingers: Optional[Tuple[str, ...]] = None
    product: Optional[str] = None
    finish_early: bool = False
    note: str = ""


def load_scenario_touches(
    scenario: ReplayScenario, fixture_dir: Path
) -> Tuple[List[TouchRecording], HardwareHealth, ReplaySession]:
    touches: List[TouchRecording] = []
    sources: List[ReplaySource] = []
    health: Optional[HardwareHealth] = None
    for name in scenario.fixtures:
        touch, h, src = load_recorded_fixture(fixture_dir / name, fingers=scenario.fingers)
        if health is not None and touch.fingers.names != health.fingers.names:
            raise ShowcaseError(f"{name} has fingers {list(touch.fingers.names)}; the session uses {list(health.fingers.names)}")
        health = health or h
        touches.append(touch)
        sources.append(src)
    assert health is not None
    return touches, health, ReplaySession(tuple(sources))


def run_replay(
    director: ShowcaseDirector,
    touches: Sequence[TouchRecording],
    *,
    gap_s: float = 2.0,
    tick_hz: float = 20.0,
    finish_early: bool = False,
    settle_s: float = 30.0,
) -> float:
    """Feed recorded touches through the live director. Gaps between recordings carry no sensor data."""
    s = director.session

    def idle(t0: float, duration: float) -> float:
        n = max(1, int(round(duration * tick_hz)))
        t = t0
        for k in range(1, n + 1):
            t = t0 + k / tick_hz
            director.tick(t)
        return t

    t = 0.0
    director.start(t)
    for touch in touches:
        t = idle(t, gap_s)
        ts = np.asarray(touch.timestamps_s, dtype=float)
        offset = t + 1.0 / tick_hz - float(ts[0])
        for fr in touch.frames():
            director.frame(SensorFrame(fr.t_s + offset, fr.taxels_lsb, fr.wrench_n, fr.contact_metrics))
        director.end_of_stream()
        t = director.now
        while s.stage is ShowcaseStage.ANALYSING:
            t = idle(t, 1.0 / tick_hz)
    if s.stage is ShowcaseStage.REQUEST_TOUCH:
        t = idle(t, gap_s)
        if finish_early and s.progress.minimum_reached:
            s.finish_early("replay has no further recordings")
        else:
            s.notice = (
                f"Replay ended — {s.progress.done} of at least {s.progress.min_touches} touches recorded. "
                "No prediction is revealed."
            )
        director._render(t)
    idle(t, settle_s)
    return director.now


def record_replay_rrd(
    scenario: ReplayScenario,
    out_path: Path | str,
    *,
    fixture_dir: Path | str = Path("tests/fixtures/recorded_tactile"),
    model_path: Path | str = DEFAULT_SHOWCASE_MODEL_PATH,
    run_inference: bool = True,
    timing: Optional[DirectorTiming] = None,
    settle_s: float = 30.0,
) -> ShowcaseDirector:
    rr, _ = _rr()
    identity = verify_showcase_model(model_path)
    predictor: Optional[Predictor] = None
    if run_inference:
        from .tacnet_v2 import load_tactile_model

        model = load_tactile_model(model_path)
        check_model_matches_identity(model, identity)
        predictor = make_model_predictor(model)
    touches, health, replay = load_scenario_touches(scenario, Path(fixture_dir))
    session = ShowcaseSession(scenario.mode, identity, health, product=scenario.product, replay=replay)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(APP_ID, recording_id=scenario.name)
    view = ShowcaseRerunView(rec, health.fingers, replay=replay)
    rec.save(str(out), default_blueprint=view.blueprint)
    director = ShowcaseDirector(session, view, predictor, timing=timing)
    run_replay(director, touches, finish_early=scenario.finish_early, settle_s=settle_s)
    rec.flush()
    rec.disconnect()
    return director


REPLAY_SCENARIOS: Tuple[ReplayScenario, ...] = (
    ReplayScenario(
        "mode_a_imrl_croissant_fresh",
        "A",
        ("croissant_fresh_4f.npz",),
        note="Blind identification on a real 4-finger IMRL recording.",
    ),
    ReplayScenario(
        "mode_a_timr_soft_bun_fresh",
        "A",
        ("soft_bun_fresh_4f.npz",),
        note="Blind identification on a real 4-finger TIMR recording.",
    ),
    ReplayScenario(
        "mode_a_im_derived_croissant_stale",
        "A",
        ("croissant_stale_4f.npz",),
        fingers=("Index-Tip", "Middle-Tip"),
        note="Two-finger Index/Middle view DERIVED from a 4-finger IMRL recording (no real 2-finger fixture exists).",
    ),
    ReplayScenario(
        "mode_a_im_derived_croissant_fresh_gate_not_bread",
        "A",
        ("croissant_fresh_4f.npz",),
        fingers=("Index-Tip", "Middle-Tip"),
        note=(
            "Abstention case from WS-A's NOT_BREAD gate. The recording is a real croissant; its derived Index/Middle "
            "view lies outside the croissant class OOD envelope (11.3 > 8.61), so the gate rejects it and no class "
            "is shown. This is a real gate output (a false rejection worth knowing about), not a scripted one."
        ),
    ),
    ReplayScenario(
        "mode_b_timr_white_bread_stale",
        "B",
        ("white_bread_stale_4f.npz",),
        product="white_sandwich_bread",
        note="Known-product inspection; the operator declares the product that was recorded.",
    ),
    ReplayScenario(
        "mode_b_abstain_declared_soft_bun_on_white_bread",
        "B",
        ("white_bread_stale_4f.npz",),
        product="soft_bun",
        finish_early=True,
        note=(
            "Abstention case: the operator declares soft bun but the recording is white sandwich bread. "
            "The real model output gives the declared product almost no probability, so no freshness is shown."
        ),
    ),
    ReplayScenario(
        "mode_c_imrl_multitouch_progress",
        "C",
        ("croissant_fresh_4f.npz", "croissant_stale_4f.npz"),
        note=(
            "Active exploration progress UI. Only two IMRL recordings exist and they are different samples, "
            "so the replay ends below the 3-touch minimum and nothing is revealed."
        ),
    ),
)


def scenario_by_name(name: str) -> ReplayScenario:
    for sc in REPLAY_SCENARIOS:
        if sc.name == name:
            return sc
    raise ShowcaseError(f"unknown replay scenario {name!r}; choose from {[s.name for s in REPLAY_SCENARIOS]}")


# ---------------------------------------------------------------------------
# Live boards (reuses tactile_mapper._open_boards / _BoardWorker; never opened by tests or replays)
# ---------------------------------------------------------------------------


def frame_from_board_snapshots(
    t_s: float,
    fingers: FingerConfiguration,
    binding: Mapping[str, Tuple[object, str]],
    snaps: Mapping[int, Tuple[int, Mapping[str, Tuple[float, float, float]], Mapping[str, Sequence[Tuple[int, int, int]]]]],
    coords_by_name: Mapping[str, np.ndarray],
) -> SensorFrame:
    from .rerun_ui import compute_contact_metrics

    tax = np.zeros((fingers.count, max(fingers.taxels_per_finger), 3), dtype=np.int16)
    wr = np.zeros((fingers.count, 3), dtype=float)
    met = np.zeros((fingers.count, 3), dtype=float)
    for f, (name, n_pts) in enumerate(zip(fingers.names, fingers.taxels_per_finger)):
        worker, raw_mod = binding[name]
        _, forces, dist = snaps[int(getattr(worker, "board_idx"))]
        fx, fy, fz = forces.get(raw_mod, (0.0, 0.0, 0.0))
        pts = list(dist.get(raw_mod, []))[:n_pts]
        if pts:
            tax[f, : len(pts)] = np.asarray(pts, dtype=np.int16)
        wr[f] = (fx, fy, fz)
        m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts)
        met[f] = (m["area_mm2"], m["peak_kpa"], m["shear_n"])
    return SensorFrame(float(t_s), tax, wr, met)


class LiveBoardSource:
    def __init__(self, ports: Optional[List[str]], baud: int = 921600, calibrate: bool = True) -> None:
        self.ports = ports
        self.baud = int(baud)
        self.calibrate = bool(calibrate)
        self.workers: List[object] = []
        self.binding: Dict[str, Tuple[object, str]] = {}
        self.fingers: Optional[FingerConfiguration] = None
        self.coords_by_name: Dict[str, np.ndarray] = {}
        self._last_seqs: List[int] = []
        self._t0 = time.monotonic()
        self._rate_window: List[float] = []

    def open(self) -> FingerConfiguration:
        from .rerun_ui import resolve_surface_coords
        from .tactile_mapper import _open_boards

        workers, finger_specs, binding, n_pts_by_name = _open_boards(self.ports, self.baud, self.calibrate)
        self.workers = list(workers)
        self.binding = dict(binding)
        self.fingers = FingerConfiguration.from_board(finger_specs, n_pts_by_name)
        for name, n in zip(self.fingers.names, self.fingers.taxels_per_finger):
            self.coords_by_name[name] = np.asarray(resolve_surface_coords(int(n))[0], dtype=float)
        self._last_seqs = [-1] * len(self.workers)
        self._t0 = time.monotonic()
        return self.fingers

    def health(self, extra_faults: Sequence[str] = ()) -> HardwareHealth:
        assert self.fingers is not None
        faults: List[str] = list(extra_faults)
        for w in self.workers:
            faults.extend(f"{m} saturated" for m in getattr(w, "snapshot_faults")())
            if getattr(w, "error", None) is not None:
                faults.append(f"{getattr(w, 'port', '?')} stopped streaming")
        fws = sorted({str(getattr(w, "firmware", "")) for w in self.workers if getattr(w, "firmware", "")})
        rate = None
        if len(self._rate_window) >= 10 and self._rate_window[-1] > self._rate_window[0]:
            rate = (len(self._rate_window) - 1) / (self._rate_window[-1] - self._rate_window[0])
        return HardwareHealth(
            source=DataSource.LIVE,
            fingers=self.fingers,
            sample_rate_hz=rate,
            firmware=", ".join(fws) or None,
            calibrated=self.calibrate,
            faults=tuple(faults),
        )

    def poll(self) -> Optional[SensorFrame]:
        assert self.fingers is not None
        snaps = {int(getattr(w, "board_idx")): getattr(w, "snapshot")() for w in self.workers}
        seqs = [snaps[int(getattr(w, "board_idx"))][0] for w in self.workers]
        if seqs == self._last_seqs:
            return None
        self._last_seqs = seqs
        t = time.monotonic() - self._t0
        self._rate_window = (self._rate_window + [t])[-120:]
        return frame_from_board_snapshots(t, self.fingers, self.binding, snaps, self.coords_by_name)

    def close(self) -> None:
        for w in self.workers:
            try:
                getattr(w, "close")()
            except Exception:
                pass
        self.workers = []


def run_live_showcase(
    *,
    mode: str,
    product: Optional[str],
    model_path: Path,
    ports: Optional[List[str]],
    baud: int,
    calibrate: bool,
    spawn: bool,
    save_rrd: Optional[Path],
) -> int:
    rr, _ = _rr()
    from .challenge_runner import _TerminalKeyReader
    from .rerun_ui import _connect_or_spawn_rerun
    from .tacnet_v2 import load_tactile_model

    identity = verify_showcase_model(model_path)
    model = load_tactile_model(model_path)
    check_model_matches_identity(model, identity)
    mode_profile(mode)
    source = LiveBoardSource(ports, baud, calibrate)
    fingers = source.open()
    try:
        health = source.health()
        session = ShowcaseSession(mode, identity, health, product=product)
        _connect_or_spawn_rerun(rr, APP_ID, spawn=spawn, no_viewer=False)
        rec = rr.get_global_data_recording()
        view = ShowcaseRerunView(rec, fingers, replay=None)
        rec.send_blueprint(view.blueprint, make_active=True, make_default=True)
        if save_rrd is not None:
            rec.save(str(save_rrd), default_blueprint=view.blueprint)
        director = ShowcaseDirector(session, view, make_model_predictor(model), timing=DirectorTiming(measured_hold_s=None))
        director.start(0.0)
        print(f"CES showcase LIVE · {session.profile.badge} · {fingers.label} · model {identity.label}")
        print("Keys: r = reset · f = reveal with touches so far · m = measured characteristics · a / c = mode · q = quit")
        last_health = time.monotonic()
        with _TerminalKeyReader() as keys:
            while True:
                key = keys.poll_key()
                if key == "q":
                    break
                if key:
                    director.operator_key(key.lower())
                try:
                    frame = source.poll()
                except RuntimeError as exc:
                    session.update_health(source.health((str(exc).splitlines()[0],)))
                    director.tick(director.now)
                    print(f"[FAULT] {exc}", file=sys.stderr)
                    return 2
                if frame is None:
                    time.sleep(0.003)
                    director.tick(time.monotonic() - source._t0)
                    continue
                director.frame(frame)
                if time.monotonic() - last_health > 1.0:
                    last_health = time.monotonic()
                    session.update_health(source.health())
        return 0
    finally:
        source.close()


# ---------------------------------------------------------------------------
# CLI: python -m paxini_grip.showcase_rerun {replay,replay-suite,live}
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m paxini_grip.showcase_rerun", description="CES showcase (Rerun only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("replay", help="Record one labelled REPLAY scenario from real fixtures to an .rrd file.")
    rp.add_argument("--scenario", required=True, choices=[s.name for s in REPLAY_SCENARIOS])
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--fixture-dir", type=Path, default=Path("tests/fixtures/recorded_tactile"))
    rp.add_argument("--model", type=Path, default=DEFAULT_SHOWCASE_MODEL_PATH)
    rs = sub.add_parser("replay-suite", help="Record every replay scenario to a folder; optionally capture screenshots.")
    rs.add_argument("--out-dir", type=Path, required=True)
    rs.add_argument("--screenshots", type=Path, default=None, help="Folder for headless Rerun screenshots of key stages.")
    rs.add_argument("--fixture-dir", type=Path, default=Path("tests/fixtures/recorded_tactile"))
    rs.add_argument("--model", type=Path, default=DEFAULT_SHOWCASE_MODEL_PATH)
    lv = sub.add_parser("live", help="Run the 8-stage showcase on the connected Paxini GEN4 glove.")
    lv.add_argument("--mode", required=True, choices=["A", "B", "C"])
    lv.add_argument("--product", default=None, help="Mode B only: declared product (e.g. croissant).")
    lv.add_argument("--model", type=Path, default=DEFAULT_SHOWCASE_MODEL_PATH)
    lv.add_argument("--port", action="append", dest="ports", default=None)
    lv.add_argument("--baud", type=int, default=921600)
    lv.add_argument("--no-calibrate", action="store_true", help="Skip the free-air zero (the health badge then blocks the start).")
    lv.add_argument("--spawn", action="store_true")
    lv.add_argument("--save-rrd", type=Path, default=None)
    return ap


SCREENSHOT_STAGES: Dict[str, Tuple[ShowcaseStage, ...]] = {
    "mode_a_imrl_croissant_fresh": (
        ShowcaseStage.AWAITING_CONTACT,
        ShowcaseStage.LIVE_CONTACT,
        ShowcaseStage.ANALYSING,
        ShowcaseStage.REVEAL,
        ShowcaseStage.MEASURED_CHARACTERISTICS,
        ShowcaseStage.RESET,
    ),
    "mode_a_timr_soft_bun_fresh": (ShowcaseStage.LIVE_CONTACT, ShowcaseStage.REVEAL),
    "mode_a_im_derived_croissant_stale": (ShowcaseStage.LIVE_CONTACT, ShowcaseStage.REVEAL),
    "mode_a_im_derived_croissant_fresh_gate_not_bread": (ShowcaseStage.REVEAL,),
    "mode_b_timr_white_bread_stale": (ShowcaseStage.REVEAL,),
    "mode_b_abstain_declared_soft_bun_on_white_bread": (ShowcaseStage.REQUEST_TOUCH, ShowcaseStage.REVEAL),
    "mode_c_imrl_multitouch_progress": (ShowcaseStage.REQUEST_TOUCH,),
}
# Seconds after entering a stage at which to capture it (LIVE_CONTACT waits for real pressure on the domes).
SCREENSHOT_OFFSET_S: Dict[ShowcaseStage, float] = {ShowcaseStage.LIVE_CONTACT: 0.45}


def screenshot_times(director: ShowcaseDirector, stages: Iterable[ShowcaseStage]) -> List[Tuple[ShowcaseStage, float]]:
    wanted = list(stages)
    out: List[Tuple[ShowcaseStage, float]] = []
    log = director.stage_log
    for stage in wanted:
        hits = [i for i, (_t, st, _r) in enumerate(log) if st is stage]
        if not hits:
            continue
        # A repeated "another touch" stage is captured at its last visit (where the replay-ended notice shows).
        if stage is ShowcaseStage.REQUEST_TOUCH:
            i = hits[-1]
            t = log[i][0]
            out.append((stage, log[i + 1][0] - 0.05 if i + 1 < len(log) else t + 3.0))
            continue
        i = hits[0]
        t = log[i][0]
        t_next = log[i + 1][0] if i + 1 < len(log) else t + 5.0
        out.append((stage, min(t + SCREENSHOT_OFFSET_S.get(stage, 0.8), max(t, t_next - 0.05))))
    return out


def capture_screenshots(
    shots: Sequence[Tuple[Path, float, Path]],
    *,
    window_size: str = "1920x1080",
    port: int = 9877,
) -> List[Path]:
    """Render .rrd recordings at given showcase times with a headless Rerun viewer (needs a GPU stack)."""
    rr, _ = _rr()
    from .rerun_ui import _require_rerun_executable

    viewer = rr.Viewer.spawn(
        headless=True,
        port=port,
        hide_welcome_screen=True,
        executable_path=str(_require_rerun_executable()),
        extra_args=["--window-size", window_size],
    )
    written: List[Path] = []
    try:
        for rrd, t, png in shots:
            png.parent.mkdir(parents=True, exist_ok=True)
            opened = viewer.open(str(Path(rrd).resolve()))
            store = opened.store_ids[0] if opened.store_ids else None
            time.sleep(1.0)
            viewer.set_time(TIMELINE, duration=float(t), play_state="paused", recording=store)
            time.sleep(0.6)
            viewer.save_screenshot(str(Path(png).resolve()))
            written.append(Path(png))
            viewer.close("current")
    finally:
        viewer.quit()
    return written


def record_suite(out_dir: Path, *, fixture_dir: Path, model_path: Path) -> List[Tuple[Path, ShowcaseDirector]]:
    out: List[Tuple[Path, ShowcaseDirector]] = []
    for sc in REPLAY_SCENARIOS:
        path = out_dir / f"{sc.name}.rrd"
        out.append((path, record_replay_rrd(sc, path, fixture_dir=fixture_dir, model_path=model_path)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "replay":
        d = record_replay_rrd(scenario_by_name(args.scenario), args.out, fixture_dir=args.fixture_dir, model_path=args.model)
        print(f"wrote {args.out} · stages {' → '.join(str(int(st)) for _, st, _ in d.stage_log)}")
        return 0
    if args.cmd == "replay-suite":
        recorded = record_suite(args.out_dir, fixture_dir=args.fixture_dir, model_path=args.model)
        shots: List[Tuple[Path, float, Path]] = []
        for path, d in recorded:
            name = path.stem
            print(f"{path}  stages {' → '.join(str(int(st)) for _, st, _ in d.stage_log)}")
            if args.screenshots is not None:
                for stage, t in screenshot_times(d, SCREENSHOT_STAGES.get(name, ())):
                    shots.append((path, t, args.screenshots / f"{name}__{int(stage)}_{stage.name.lower()}.png"))
        if shots:
            for png in capture_screenshots(shots):
                print(f"screenshot {png}")
        return 0
    return run_live_showcase(
        mode=args.mode,
        product=args.product,
        model_path=args.model,
        ports=args.ports,
        baud=args.baud,
        calibrate=not args.no_calibrate,
        spawn=args.spawn,
        save_rrd=args.save_rrd,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
