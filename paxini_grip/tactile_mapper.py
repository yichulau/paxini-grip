"""100% Rerun, vision-free multi-board (2-to-4 finger) 2-Stage Bread Voxel Mapper.

Stage 1 — Open-Set Bread Gate:
  Filters out non-bread contacts (human fingers, desks, phones, quick taps) BEFORE carving
  the 3D voxel map or grading bread. Works immediately with physics gates, and locks tightly
  to your exact GEN4 sensors after a 30-second `paxini-grip calibrate-gate` run.

Stage 2 — Column-Carving 3D Bread Voxel Map & Online Bread-Type / QA Classifier:
  Connects to 1 or 2 Paxini GEN4 High-Speed boards (2 or 4 fingertips × 85 taxels @ ~91 Hz).
  Every confirmed bread touch carves voxel columns in Rerun and converges on Bread Type + QA.

Usage:
    paxini-grip calibrate-gate --calibrate               # 30-sec real finger/desk vs bread calibration
    paxini-grip map --calibrate                          # 2-stage vision-free 3D voxel mapper
    paxini-grip map --calibrate --mode glide             # continuous tactile stroke carving
    paxini-grip map --calibrate --save-profile Baguette  # save calibrated bread type profile
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rerun_ui import (
    _connect_or_spawn_rerun,
    _import_rerun,
    compute_contact_metrics,
    compute_dome_normals,
    log_finger_frame,
    resolve_surface_coords,
)
from .vision_vlm import (
    BreadVisionDetection,
    DEFAULT_GEMINI_MODEL,
    WebcamVisionWorker,
    load_gemini_api_key,
    load_gemini_model,
    locate_touch_in_roi,
)
from .voxel_map import (
    STATE_COLORS,
    ColumnCarvingBreadMap,
    FingerTouchFeatures,
    classify_column_state,
    extract_finger_touch_features,
    finger_anatomical_offsets,
    load_bread_gate,
    load_profiles,
    save_bread_gate,
    save_calibrated_profile,
)

DEFAULT_PROFILES_PATH = Path("data/bread_profiles.json")
DEFAULT_GATE_PATH = Path("data/bread_gate.json")
LIVE_LOG_PATH = Path("data/sessions/live_map.log")
LIVE_JSONL_PATH = Path("data/sessions/live_map.jsonl")


class _LiveSessionLogger:
    """Writes immediately-flushed session logs + JSONL telemetry so tests can be tailed live."""

    def __init__(self, log_path: Path = LIVE_LOG_PATH, jsonl_path: Path = LIVE_JSONL_PATH):
        self.log_path = log_path
        self.jsonl_path = jsonl_path
        self._f_log = None
        self._f_jsonl = None

    def open(self, header: str) -> "_LiveSessionLogger":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._f_log = self.log_path.open("w", encoding="utf-8")
        self._f_jsonl = self.jsonl_path.open("w", encoding="utf-8")
        self.log(header)
        return self

    def log(self, msg: str, event: Optional[Dict[str, object]] = None) -> None:
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        if self._f_log is not None:
            self._f_log.write(f"[{ts}] {msg}\n")
            self._f_log.flush()
        if event is not None and self._f_jsonl is not None:
            rec = {"ts": ts, **event}
            self._f_jsonl.write(json.dumps(rec, default=str) + "\n")
            self._f_jsonl.flush()

    def close(self) -> None:
        for fh in (self._f_log, self._f_jsonl):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
        self._f_log = None
        self._f_jsonl = None


def detect_paxini_ports() -> List[str]:
    """Return all attached Paxini USB serial ports (1 board = 2 tips, 2 boards = 4 tips)."""
    return sorted(
        set(
            glob.glob("/dev/cu.usbmodem*")
            + glob.glob("/dev/cu.usbserial*")
            + glob.glob("/dev/ttyACM*")
            + glob.glob("/dev/ttyUSB*")
        )
    )


class _BoardWorker:
    """Background streaming thread for one Paxini High-Speed Communication Board."""

    def __init__(self, port: str, board_idx: int, baud: int = 921600, calibrate: bool = False):
        self.port = port
        self.board_idx = board_idx
        self.baud = baud
        self.do_calibrate = calibrate
        self.board = None
        self.firmware = ""
        self.modules: List[str] = []
        self.point_counts: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._latest_forces: Dict[str, Tuple[float, float, float]] = {}
        self._latest_dist: Dict[str, List[Tuple[int, int, int]]] = {}
        self._frame_seq = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[BaseException] = None

    def open(self) -> "_BoardWorker":
        from paxini_sdk import HighSpeedHandBoard, registers

        self.board = HighSpeedHandBoard(self.port, baudrate=self.baud)
        self.board.open()
        try:
            self.firmware = self.board.read_version()
        except Exception:
            try:
                self.board.disable_auto_push()
            except Exception:
                pass
            self.firmware = self.board.read_version()

        active_ids = self.board.read_active_modules()
        if not active_ids:
            raise RuntimeError(f"Board on {self.port} reports no active modules")
        for m_id in active_ids:
            name = registers.MODULE_NAMES[m_id]
            self.modules.append(name)
            self.point_counts[name] = self.board.read_distribution_point_count(m_id)

        if self.do_calibrate:
            self.board.calibrate()

        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        gen = self.board.stream_auto_push()
        try:
            for frame in gen:
                if self._stop.is_set():
                    break
                forces = frame.resultant_forces_newtons
                dist = frame.distributed_forces
                with self._lock:
                    self._latest_forces = forces
                    self._latest_dist = dist
                    self._frame_seq += 1
        except BaseException as e:
            self.error = e
        finally:
            gen.close()

    def snapshot(self) -> Tuple[int, Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]:
        with self._lock:
            return self._frame_seq, dict(self._latest_forces), dict(self._latest_dist)

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.board:
            self.board.close()
            self.board = None


def _taxel_texture_stats(pts: Sequence[Tuple[int, int, int]]) -> Tuple[float, float]:
    """Return (taxel_cv, spatial_roughness) from active per-taxel Fz readings."""
    if not pts:
        return float("nan"), float("nan")
    tax_fz = np.array([p[2] for p in pts if p[2] > 0], dtype=float)
    if len(tax_fz) < 3:
        return float("nan"), float("nan")
    mean_v = float(tax_fz.mean())
    med_v = float(np.median(tax_fz))
    cv = float(tax_fz.std() / mean_v) if mean_v > 0 else float("nan")
    rough = float(tax_fz.max() / med_v) if med_v > 0 else float("nan")
    return cv, rough


def build_mapper_blueprint(finger_specs: List[Tuple[str, str]], *, with_camera: bool = False):
    """3-column Vision+Tactile (or Pure-Touch) SLAM Blueprint in Rerun."""
    _, rrb = _import_rerun()

    voxel_view = rrb.Spatial3DView(
        origin="slam/voxels",
        name="3D Column-Carving Bread Voxel Map",
        background=(16, 18, 22),
        line_grid=rrb.LineGrid3D(visible=True),
    )

    dome_views = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"sensor/{slug}/surface",
                name=f"F{idx + 1} · {name}",
                background=(18, 20, 24),
                line_grid=rrb.LineGrid3D(visible=False),
            )
            for idx, (name, slug) in enumerate(finger_specs)
        ]
    )

    center_col = rrb.Vertical(voxel_view, dome_views, row_shares=[0.58, 0.42])

    if with_camera:
        left_col = rrb.Vertical(
            rrb.Spatial2DView(origin="vision/camera", name="Live Webcam · Bread BBox & Tactile Pins"),
            rrb.TextDocumentView(origin="slam/summary", name="Camera Sees vs. Paxini Feels"),
            row_shares=[0.52, 0.48],
        )
        right_col = rrb.Vertical(
            rrb.TextDocumentView(origin="slam/fingers", name="Live Fingertips (85-Taxel)"),
            rrb.TimeSeriesView(origin="signals/fz", name="Fz · Normal Force (N)"),
            rrb.TimeSeriesView(origin="signals/compliance", name="Compliance (mm²/N)"),
            row_shares=[0.34, 0.34, 0.32],
        )
        return rrb.Blueprint(
            rrb.Horizontal(left_col, center_col, right_col, column_shares=[0.30, 0.45, 0.25]),
            rrb.BlueprintPanel(state="collapsed"),
            rrb.SelectionPanel(state="collapsed"),
        )

    left_col = rrb.Vertical(
        rrb.TextDocumentView(origin="slam/summary", name="Stage 1 Gate · Bread ID & QA"),
        rrb.TextDocumentView(origin="slam/fingers", name="Live Fingertips (85-Taxel)"),
        row_shares=[0.64, 0.36],
    )
    right_col = rrb.Vertical(
        rrb.TimeSeriesView(origin="signals/bread_conf", name="Bread Gate & Type Confidence (%)"),
        rrb.TimeSeriesView(origin="signals/fz", name="Fz · Normal Force (N)"),
        rrb.TimeSeriesView(origin="signals/compliance", name="Compliance (mm²/N)"),
        row_shares=[0.36, 0.34, 0.30],
    )
    return rrb.Blueprint(
        rrb.Horizontal(left_col, center_col, right_col, column_shares=[0.27, 0.47, 0.26]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def format_slam_summary_md(
    summary: Dict[str, object],
    active_fingers: List[str],
    *,
    mode: str,
    n_boards: int,
    n_fingers: int,
    vision_det: Optional[BreadVisionDetection] = None,
) -> str:
    """Markdown card showing Vision Sees vs. Paxini Feels, Stage-1 Gate, coverage & QA verdict."""
    cov = float(summary["coverage_pct"])
    grasps = int(summary["grasp_count"])
    rejected = int(summary.get("rejected_touches", 0))
    cursor_x = float(summary["cursor_x_mm"])
    qa_code = str(summary["qa_code"])
    icon = {
        "PASS": "🟢",
        "WARN": "🟡",
        "ALERT": "🟠",
        "REJECT": "🔴",
        "NOT_BREAD": "⛔",
        "WAIT": "⚪",
    }.get(qa_code, "⚪")

    gate_ok = summary.get("gate_is_bread")
    gate_pct = float(summary.get("gate_prob_pct", 0.0))
    gate_cat = str(summary.get("gate_category", "Waiting"))
    gate_reason = str(summary.get("gate_reason", ""))
    cal_tag = "calibrated" if summary.get("gate_calibrated") else "physics-default"

    lines = [f"*{n_boards} board(s) · {n_fingers}×85 = {n_fingers * 85} taxels · mode=`{mode}`*"]

    # Vision Sees vs. Paxini Feels header when webcam is active
    if vision_det is not None:
        if vision_det.has_bread:
            bi_txt = f" · BI `{vision_det.browning_index:.0f}`" if math.isfinite(vision_det.browning_index) else ""
            sz_txt = (
                f" · `{vision_det.est_size_mm[0]:.0f}×{vision_det.est_size_mm[1]:.0f}×{vision_det.est_size_mm[2]:.0f} mm` ({vision_det.shape})"
                if vision_det.est_size_mm is not None
                else ""
            )
            vis_icon = "✅" if vision_det.visual_ok else "⚠️"
            lines.append(
                f"📷 **CAMERA ({vision_det.source}):** **{vision_det.bread_type}** (`{vision_det.confidence * 100:.0f}%`{bi_txt}{sz_txt}) {vis_icon}  \n"
                f"*{vision_det.visual_quality}*"
            )
            if vision_det.visual_ok and qa_code in ("REJECT", "ALERT", "WARN"):
                lines.append("🚨 **CAMERA BLIND:** Surface looks fresh, but **Paxini GEN4 caught an internal/crust defect!**")
        else:
            lines.append(f"📷 **CAMERA ({vision_det.source}):** ⛔ **No bread in view** — place bread under webcam")
        if vision_det.error:
            lines.append(f"*VLM fallback note: {vision_det.error[:90]}*")
        lines.append("")

    if active_fingers and vision_det is not None and vision_det.has_bread:
        gate_banner = f"🟢 **SENSING BREAD ({vision_det.bread_type}):** Measuring crust & crumb..."
    elif gate_ok is True:
        gate_banner = f"✅ **STAGE 1 GATE ({cal_tag}):** BREAD CONFIRMED (`{gate_pct:.0f}%`)"
    elif gate_ok is False:
        gate_banner = f"⛔ **STAGE 1 GATE ({cal_tag}):** NOT BREAD — **{gate_cat}** (`{gate_pct:.0f}%` · map untouched)"
    else:
        gate_banner = f"⚪ **STAGE 1 GATE ({cal_tag}):** Waiting for touch (press & release on bread)"

    state_line = (
        f"🟢 **SENSING:** `{'`, `'.join(active_fingers)}` @ `x={cursor_x:.0f} mm`"
        if active_fingers
        else f"⚪ **NEXT ZONE:** `x={cursor_x:.0f} mm`"
    )

    bread_title = (
        f"{vision_det.bread_type} (Vision)"
        if (vision_det is not None and vision_det.has_bread and vision_det.source.startswith("gemini"))
        else f"{summary['bread_type']} (`{summary['bread_confidence_pct']:.0f}%`)"
    )

    sb = float(summary.get("mean_springback_pct", float("nan")))
    comp_m = float(summary.get("mean_compliance", float("nan")))
    crk_m = float(summary.get("mean_crackle", float("nan")))
    func_line = (
        f"**Press & Bounce-Back:** `{sb:.0f}%` spring-back · `{comp_m:.0f} mm²/N` yield · `{crk_m:.1f}` crackle"
        if math.isfinite(sb) and math.isfinite(comp_m)
        else "**Press & Bounce-Back:** Press/pinch bread firmly inside the green box & release"
    )

    lines.extend([
        gate_banner,
        f"*{gate_reason}*",
        "",
        state_line,
        func_line,
        f"**Map Coverage:** `{cov:.0f}%` (`{summary['explored_cols']}/{summary['total_cols']}` cols · `{grasps}` bread grasps · `{rejected}` rejected)",
        "",
        f"### {icon} {summary['qa_label']}",
        f"**Action:** {summary['qa_action']}  ",
        f"**Defect Zone:** `{summary['defect_zone']}`",
        "",
        f"### Bread Type: **{bread_title}**",
    ])
    if vision_det is None:
        lines.extend(["| Bread Archetype | Confidence |", "| :--- | :---: |"])
        probs: Dict[str, float] = summary["bread_probs"]  # type: ignore[assignment]
        for b_name, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
            bar_len = int(round(p * 10))
            bar = "█" * bar_len + "░" * (10 - bar_len)
            lines.append(f"| {b_name} | `{bar}` `{p * 100:.0f}%` |")

    lines.extend([
        "",
        "**Voxel Legend:** 🟢 Crispy · 🔵 Soft/Airy · 🔴 Stale · 🟠 Gummy · 🟣 Hollow · ⬛ Unexplored",
    ])
    return "\n".join(lines)


def format_fingers_md(
    finger_specs: List[Tuple[str, str]],
    metrics_by_name: Dict[str, Dict[str, float]],
) -> str:
    lines = [
        "| Finger | Fz (N) | Peak kPa | Area mm² | mm²/N | Shear μ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, (name, _) in enumerate(finger_specs):
        m = metrics_by_name[name]
        fz = m["fz_n"]
        comp = m["area_mm2"] / max(fz, 0.15) if fz >= 0.08 else 0.0
        mu = m["shear_n"] / max(fz, 0.15) if fz >= 0.08 else 0.0
        lines.append(
            f"| **F{idx + 1}** {name} | `{fz:.2f}` | `{m['peak_kpa']:.0f}` | `{m['area_mm2']:.0f}` | `{comp:.0f}` | `{mu:.2f}` |"
        )
    return "\n".join(lines)


def _log_voxel_map(
    rr,
    vmap: ColumnCarvingBreadMap,
    finger_names: Sequence[str],
    active_names: Sequence[str],
    pinch: bool,
) -> None:
    centers, half_sizes, colors = vmap.to_voxel_boxes()
    rr.log(
        "slam/voxels/loaf",
        rr.Boxes3D(centers=centers, half_sizes=half_sizes, colors=colors),
    )

    offsets = finger_anatomical_offsets(len(finger_names), pinch=pinch)
    spread_scale = float(np.clip(min(vmap.length_mm, vmap.width_mm) / 65.0, 0.35, 1.0)) if vmap.shape_from_vision else 1.0
    probe_pos = []
    probe_cols = []
    rejected = vmap.last_gate is not None and not vmap.last_gate.is_bread and not active_names
    for name, (dx, dy) in zip(finger_names, offsets):
        px = float(np.clip(vmap.cursor_x_mm + dx * spread_scale, 3.0, vmap.length_mm - 3.0))
        py = float(np.clip(dy * spread_scale, -vmap.width_mm * 0.45, vmap.width_mm * 0.45))
        probe_pos.append((px, py, vmap.height_mm + max(3.5, vmap.voxel_mm * 0.8)))
        if name in active_names:
            probe_cols.append((255, 220, 75))
        elif rejected:
            probe_cols.append((239, 68, 68))
        else:
            probe_cols.append((120, 145, 165))
    rr.log(
        "slam/voxels/probes",
        rr.Points3D(positions=probe_pos, colors=probe_cols, radii=max(1.8, vmap.voxel_mm * 0.58)),
    )


def _log_bread_conf(rr, summary: Dict[str, object]) -> None:
    rr.log("signals/bread_conf/is_bread_gate", rr.Scalars(float(summary.get("gate_prob_pct", 0.0))))
    probs: Dict[str, float] = summary["bread_probs"]  # type: ignore[assignment]
    for name, p in probs.items():
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
        rr.log(f"signals/bread_conf/{slug}", rr.Scalars(p * 100.0))


def _open_boards(ports: Optional[List[str]], baud: int, calibrate: bool):
    resolved_ports = ports if ports else detect_paxini_ports()
    if not resolved_ports:
        sys.exit(
            "No Paxini USB serial ports found (/dev/cu.usbmodem*, /dev/cu.usbserial*).\n"
            "Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry."
        )
    workers: List[_BoardWorker] = []
    for idx, p in enumerate(resolved_ports):
        w = _BoardWorker(p, board_idx=idx, baud=baud, calibrate=calibrate).open()
        workers.append(w)
        print(f"Board {idx + 1}: {p} | FW {w.firmware!r} | modules={w.modules}")

    raw_counts: Dict[str, int] = {}
    for w in workers:
        for m in w.modules:
            raw_counts[m] = raw_counts.get(m, 0) + 1

    finger_specs: List[Tuple[str, str]] = []
    finger_binding: Dict[str, Tuple[_BoardWorker, str]] = {}
    n_pts_by_name: Dict[str, int] = {}
    for w in workers:
        for m in w.modules:
            display = f"B{w.board_idx + 1}-{m}" if raw_counts[m] > 1 else m
            slug = display.lower().replace("-", "_")
            finger_specs.append((display, slug))
            finger_binding[display] = (w, m)
            n_pts_by_name[display] = w.point_counts[m]
    return workers, finger_specs, finger_binding, n_pts_by_name


def _collect_n_real_touches(
    workers: List[_BoardWorker],
    finger_specs: List[Tuple[str, str]],
    finger_binding: Dict[str, Tuple[_BoardWorker, str]],
    coords_by_name: Dict[str, np.ndarray],
    n_pts_by_name: Dict[str, int],
    *,
    label: str,
    target_count: int,
    threshold_n: float = 0.2,
    threshold_lsb: int = 3,
) -> List[FingerTouchFeatures]:
    """Capture `target_count` real physical touches (press & release) for gate calibration."""
    all_names = [n for n, _ in finger_specs]
    collected: List[FingerTouchFeatures] = []
    episode: Dict[str, List[Tuple[float, ...]]] = {n: [] for n in all_names}
    in_contact = False
    contact_start_t = 0.0
    release_start_t: Optional[float] = None
    last_seqs = [-1] * len(workers)
    t0 = time.monotonic()

    print(f"\n[{label}] Press & release {target_count} distinct times (~0.6–1.5 s each; lift completely between presses) ...")
    while len(collected) < target_count:
        snaps = [w.snapshot() for w in workers]
        if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
            time.sleep(0.005)
            continue
        last_seqs = [s[0] for s in snaps]
        t_now = time.monotonic() - t0

        active: List[str] = []
        for name in all_names:
            w, raw_mod = finger_binding[name]
            _, forces, dist = snaps[w.board_idx]
            fx, fy, fz = forces.get(raw_mod, (0.0, 0.0, 0.0))
            pts = dist.get(raw_mod, [])
            max_lsb = max((p[2] for p in pts), default=0)
            # Require real touch (> threshold_n) and cleanly distinguish release
            if (fz >= threshold_n) or (max_lsb >= threshold_lsb):
                active.append(name)

        if active:
            release_start_t = None
            if not in_contact:
                episode = {n: [] for n in all_names}
                in_contact = True
                contact_start_t = t_now
            # Guard against merged multi-second episodes if a fingertip sits slightly loaded
            if (t_now - contact_start_t) <= 4.5:
                for name in all_names:
                    w, raw_mod = finger_binding[name]
                    _, forces, dist = snaps[w.board_idx]
                    fx, fy, fz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                    pts = dist.get(raw_mod, [])
                    m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name])
                    tcv, rough = _taxel_texture_stats(pts)
                    episode[name].append((fx, fy, fz, m["area_mm2"], m["peak_kpa"], tcv, t_now, rough))
        elif in_contact:
            # Debounce release for 120 ms so micro-jitter doesn't split one squeeze
            if release_start_t is None:
                release_start_t = t_now
                continue
            if (t_now - release_start_t) < 0.12:
                continue
            in_contact = False
            release_start_t = None
            touch_feats = []
            for name in all_names:
                if len(episode[name]) >= 8:
                    ft = extract_finger_touch_features(name, episode[name])
                    if ft is not None and ft.peak_fz_n >= threshold_n and (
                        not math.isfinite(ft.contact_duration_s) or ft.contact_duration_s >= 0.22
                    ):
                        touch_feats.append(ft)
            if touch_feats:
                # Record the strongest fingertip per press so 1 physical press == 1 sample
                best = max(touch_feats, key=lambda x: x.peak_fz_n)
                collected.append(best)
                hyst_s = f"{best.hysteresis_pct:.0f}%" if math.isfinite(best.hysteresis_pct) else "—"
                rel_s = f"{best.relax_pct:.0f}%" if math.isfinite(best.relax_pct) else "—"
                dur_s = f"{best.contact_duration_s:.2f}s" if math.isfinite(best.contact_duration_s) else "—"
                print(
                    f"  Captured {len(collected)}/{target_count} ({best.finger_name}): "
                    f"Fz={best.peak_fz_n:.2f} N | mm²/N={best.compliance_mm2_per_n:.0f} | "
                    f"hyst={hyst_s} | tax_cv={best.taxel_cv:.2f} | crackle={best.crackle_drops:.0f} | "
                    f"relax={rel_s} | dur={dur_s}"
                )
    return collected


def run_calibrate_gate(
    *,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = True,
    n_samples: int = 5,
    out_path: Path = DEFAULT_GATE_PATH,
    threshold_n: float = 0.2,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
) -> int:
    """Guided 30-second real-hardware calibration for Stage-1 Bread vs. Not-Bread Gate."""
    workers: List[_BoardWorker] = []
    try:
        workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(ports, baud, calibrate)
        coords_by_name = {
            name: resolve_surface_coords(n_pts_by_name[name], sensor_part)[0]
            for name, _ in finger_specs
        }

        print("\n=== Stage-1 Open-Set Bread Gate Calibration (Real Hardware Only) ===")
        print("Step 1/2: Touch/poke the sensors with NOT-BREAD (your bare fingers / desk / phone).")
        finger_obs = _collect_n_real_touches(
            workers, finger_specs, finger_binding, coords_by_name, n_pts_by_name,
            label="NOT-BREAD (Finger / Non-Bread)",
            target_count=n_samples,
            threshold_n=threshold_n,
            threshold_lsb=threshold_lsb,
        )

        print("\nStep 2/2: Now press/squeeze your REAL BREAD onto the sensors.")
        bread_obs = _collect_n_real_touches(
            workers, finger_specs, finger_binding, coords_by_name, n_pts_by_name,
            label="REAL BREAD",
            target_count=n_samples,
            threshold_n=threshold_n,
            threshold_lsb=threshold_lsb,
        )

        gate = save_bread_gate(out_path, bread_obs, {"Finger / Non-Bread": finger_obs})
        print(f"\nSaved calibrated Stage-1 Bread Gate -> {out_path}")
        print("\nFeature separation (Bread vs. Finger / Non-Bread):")
        nb = gate.nonbread_stats.get("Finger / Non-Bread", {})
        for k, (b_mu, b_sd) in gate.bread_stats.items():
            nb_mu, nb_sd = nb.get(k, (float("nan"), float("nan")))
            print(f"  {k:22s} | Bread: {b_mu:7.2f} ± {b_sd:5.2f}  | Non-Bread: {nb_mu:7.2f} ± {nb_sd:5.2f}")
        print("\nRun `paxini-grip map --calibrate` now — your finger will be rejected and real bread will carve the 3D map!")
    except KeyboardInterrupt:
        print("\nCalibration cancelled.")
        return 1
    finally:
        for w in workers:
            w.close()
    return 0


def _hud_corner_strips(x1: float, y1: float, x2: float, y2: float) -> List[List[Tuple[float, float]]]:
    """Generate crisp AR corner-bracket L-strips + subtle 3-zone loaf divider ticks for Rerun LineStrips2D."""
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    c = float(min(26.0, max(10.0, 0.22 * min(bw, bh))))
    strips: List[List[Tuple[float, float]]] = [
        # Top-left, top-right, bottom-right, bottom-left corner brackets
        [(x1, y1 + c), (x1, y1), (x1 + c, y1)],
        [(x2 - c, y1), (x2, y1), (x2, y1 + c)],
        [(x2, y2 - c), (x2, y2), (x2 - c, y2)],
        [(x1 + c, y2), (x1, y2), (x1, y2 - c)],
    ]
    # Subtle 3-zone top/bottom tick marks (Left / Center / Right loaf QA zones)
    tick = float(min(8.0, max(4.0, 0.08 * bh)))
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        tx = x1 + frac * bw
        strips.append([(tx, y1), (tx, y1 + tick)])
        strips.append([(tx, y2 - tick), (tx, y2)])
    return strips


def _log_camera_frame(
    rr,
    frame_bgr: np.ndarray,
    det: Optional[BreadVisionDetection],
    tactile_pins: List[Tuple[float, float, Tuple[int, int, int], str]],
) -> None:
    """Log live 30 fps webcam RGB image, crisp AR HUD bread box, and bread-anchored tactile pins."""
    rgb = frame_bgr[:, :, ::-1]
    rr.log("vision/camera/frame", rr.Image(rgb))

    if det is not None and det.has_bread and det.bbox_xyxy is not None:
        x1, y1, x2, y2 = det.bbox_xyxy
        bw, bh = float(x2 - x1), float(y2 - y1)
        col_main = (46, 204, 113) if det.visual_ok else (245, 158, 11)
        col_frame = (46, 204, 113, 145) if det.visual_ok else (245, 158, 11, 145)
        label = f"{det.bread_type} {det.confidence * 100:.0f}%"

        # Thin full perimeter box + clean title label
        rr.log(
            "vision/camera/bread_box",
            rr.Boxes2D(
                mins=[(float(x1), float(y1))],
                sizes=[(bw, bh)],
                colors=[col_frame],
                labels=[label],
                show_labels=True,
                radii=0.9,
            ),
        )
        # Bold AR corner brackets + 3-zone loaf ticks
        rr.log(
            "vision/camera/bread_brackets",
            rr.LineStrips2D(
                _hud_corner_strips(float(x1), float(y1), float(x2), float(y2)),
                colors=[col_main],
                radii=2.6,
            ),
        )
        # Project normalized (u_norm, v_norm) tactile QA pins onto the LIVE tracked bread box!
        if tactile_pins:
            pts_px = [(x1 + p[0] * bw, y1 + p[1] * bh) for p in tactile_pins]
            rr.log(
                "vision/camera/tactile_pins_halo",
                rr.Points2D(
                    positions=pts_px,
                    colors=[(255, 255, 255)] * len(pts_px),
                    radii=9.5,
                    show_labels=False,
                ),
            )
            rr.log(
                "vision/camera/tactile_pins",
                rr.Points2D(
                    positions=pts_px,
                    colors=[p[2] for p in tactile_pins],
                    labels=[p[3] for p in tactile_pins],
                    radii=6.8,
                    show_labels=True,
                ),
            )
        else:
            rr.log("vision/camera/tactile_pins_halo", rr.Points2D(positions=[]))
            rr.log("vision/camera/tactile_pins", rr.Points2D(positions=[]))
    else:
        rr.log("vision/camera/bread_box", rr.Boxes2D(mins=[], sizes=[]))
        rr.log("vision/camera/bread_brackets", rr.LineStrips2D([]))
        rr.log("vision/camera/tactile_pins_halo", rr.Points2D(positions=[]))
        rr.log("vision/camera/tactile_pins", rr.Points2D(positions=[]))


def run_mapper(
    *,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = False,
    duration: Optional[float] = None,
    mode: str = "walk",
    pinch: bool = False,
    loaf_length_mm: float = 180.0,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    profiles_path: Optional[Path] = DEFAULT_PROFILES_PATH,
    save_profile_label: Optional[str] = None,
    gate_path: Optional[Path] = DEFAULT_GATE_PATH,
    no_gate: bool = False,
    camera_index: Optional[int] = None,
    vlm_model: Optional[str] = None,
    vlm_interval_s: float = 2.0,
    show_arrows: bool = True,
    spawn: bool = False,
    no_viewer: bool = False,
) -> int:
    rr, _ = _import_rerun()
    workers: List[_BoardWorker] = []
    cam_worker: Optional[WebcamVisionWorker] = None
    sess_log = _LiveSessionLogger()
    try:
        workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(ports, baud, calibrate)
        sess_log.open(
            f"SESSION START | boards={len(workers)} | fingers={[n for n, _ in finger_specs]} | "
            f"camera={camera_index} | threshold_n={threshold_n:.2f}N | mode={mode}"
        )
        print(f"Live log: {LIVE_LOG_PATH} (auto-flushed — tail anytime)")
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        for name, _ in finger_specs:
            coords, label = resolve_surface_coords(n_pts_by_name[name], sensor_part)
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            print(f"  - {name}: {n_pts_by_name[name]} pts -> {label}")

        if camera_index is not None:
            resolved_model = vlm_model or load_gemini_model(DEFAULT_GEMINI_MODEL)
            api_key = load_gemini_api_key()
            cam_worker = WebcamVisionWorker(
                camera_index=camera_index,
                api_key=api_key,
                model=resolved_model,
                vlm_interval_s=vlm_interval_s,
            ).open()
            vlm_status = f"Gemini ({resolved_model})" if api_key else "Local OpenCV (paste GEMINI_API_KEY in .env to enable Gemini VLM)"
            print(f"Webcam #{camera_index} active -> Vision detector: {vlm_status}")

        all_names = [n for n, _ in finger_specs]
        profiles = load_profiles(profiles_path)
        gate = load_bread_gate(gate_path, enabled=not no_gate)
        gate_desc = (
            f"calibrated ({gate_path})"
            if gate.is_calibrated
            else ("disabled (--no-gate)" if not gate.enabled else "physics-default (run `paxini-grip calibrate-gate` to lock to your sensors)")
        )
        print(f"Stage-1 Bread Gate: {gate_desc}")

        vmap = ColumnCarvingBreadMap(length_mm=loaf_length_mm, profiles=profiles, bread_gate=gate)

        _connect_or_spawn_rerun(rr, "paxini_tactile_slam", spawn=spawn, no_viewer=no_viewer)
        rr.send_blueprint(
            build_mapper_blueprint(finger_specs, with_camera=(cam_worker is not None)),
            make_active=True,
            make_default=True,
        )
        rr.set_time("session_s", duration=0.0)

        finger_palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
        metrics_by_name: Dict[str, Dict[str, float]] = {}
        for idx, (name, slug) in enumerate(finger_specs):
            col = finger_palette[idx % len(finger_palette)]
            rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=f"F{idx + 1} · {name}", widths=2.0), static=True)
            rr.log(f"signals/compliance/{slug}", rr.SeriesLines(colors=col, names=f"F{idx + 1} · {name}", widths=1.8), static=True)
            coords = coords_by_name[name]
            rr.log(
                f"sensor/{slug}/surface/shell",
                rr.Points3D(positions=coords, colors=[(34, 72, 78)] * len(coords), radii=0.22),
                static=True,
            )
            zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
            m = compute_contact_metrics(coords, 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name])
            metrics_by_name[name] = m
            log_finger_frame(rr, slug, coords, normals_by_name[name], m, zero_pts, show_arrows=show_arrows)

        rr.log(
            "signals/bread_conf/is_bread_gate",
            rr.SeriesLines(colors=(255, 255, 255), names="Stage-1 P(Is Bread)", widths=2.4),
            static=True,
        )
        bread_palette = [(46, 204, 113), (56, 189, 248), (245, 158, 11), (192, 132, 252)]
        for idx, b_name in enumerate(vmap.profiles.keys()):
            slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in b_name).strip("_")
            rr.log(
                f"signals/bread_conf/{slug}",
                rr.SeriesLines(colors=bread_palette[idx % len(bread_palette)], names=b_name, widths=1.8),
                static=True,
            )

        summary = vmap.summary()
        latest_det: Optional[BreadVisionDetection] = None
        tactile_pins: List[Tuple[float, float, Tuple[int, int, int], str]] = []
        episode_touch_uv: Optional[Tuple[float, float, float, float]] = None
        last_sil_id: Optional[int] = None
        no_bread_since: Optional[float] = None

        _log_voxel_map(rr, vmap, all_names, [], pinch)
        _log_bread_conf(rr, summary)
        rr.log(
            "slam/summary",
            rr.TextDocument(
                format_slam_summary_md(
                    summary, [], mode=mode, n_boards=len(workers), n_fingers=len(finger_specs), vision_det=latest_det
                ),
                media_type="text/markdown",
            ),
        )
        rr.log(
            "slam/fingers",
            rr.TextDocument(format_fingers_md(finger_specs, metrics_by_name), media_type="text/markdown"),
        )

        print(
            f"\n2-Stage Tactile{' + Vision' if cam_worker else ''} Mapper live "
            f"({len(workers)} board(s), {len(finger_specs)} fingers, mode={mode}). Ctrl+C to stop."
        )

        was_active: Dict[str, bool] = {n: False for n in all_names}
        episode: Dict[str, List[Tuple[float, ...]]] = {n: [] for n in all_names}
        in_contact = False
        contact_start_t = 0.0
        release_start_t: Optional[float] = None
        last_glide_t = time.monotonic()
        last_ui_t = 0.0
        last_cam_t = 0.0
        last_cam_seq = -1
        last_seqs = [-1] * len(workers)

        t0 = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                t_now = now - t0
                if duration is not None and t_now >= duration:
                    break

                # Stream live webcam + 30 fps tracked HUD bounding box into Rerun at ~25 fps
                if cam_worker is not None and (now - last_cam_t) >= 0.036:
                    c_seq, c_bgr, c_ref_roi, c_det = cam_worker.snapshot()
                    if c_det is not None:
                        latest_det = c_det
                        # Auto-reset map if bread left the frame for > 2.5 s so a new bread gets a fresh 3D mesh
                        if not c_det.has_bread:
                            if no_bread_since is None:
                                no_bread_since = now
                            elif (now - no_bread_since) >= 2.5 and (vmap.grasp_count > 0 or tactile_pins):
                                vmap.reset()
                                tactile_pins.clear()
                                last_sil_id = None
                                summary = vmap.summary()
                                rr.set_time("session_s", duration=t_now)
                                _log_voxel_map(rr, vmap, all_names, [], pinch)
                        else:
                            no_bread_since = None
                            # Dynamically morph 3D voxel mesh to this bread's real silhouette & size!
                            if (
                                (not in_contact)
                                and vmap.grasp_count == 0
                                and c_det.silhouette_mask is not None
                                and c_det.est_size_mm is not None
                                and id(c_det.silhouette_mask) != last_sil_id
                            ):
                                l_mm, w_mm, h_mm = c_det.est_size_mm
                                n_cols = vmap.set_shape_from_vision(
                                    c_det.silhouette_mask,
                                    length_mm=l_mm,
                                    width_mm=w_mm,
                                    height_mm=h_mm,
                                    shape_kind=c_det.shape,
                                    crust_rgb=c_det.crust_rgb,
                                )
                                last_sil_id = id(c_det.silhouette_mask)
                                summary = vmap.summary()
                                rr.set_time("session_s", duration=t_now)
                                _log_voxel_map(rr, vmap, all_names, [], pinch)
                                rr.log(
                                    "slam/summary",
                                    rr.TextDocument(
                                        format_slam_summary_md(
                                            summary, [], mode=mode,
                                            n_boards=len(workers), n_fingers=len(finger_specs), vision_det=latest_det,
                                        ),
                                        media_type="text/markdown",
                                    ),
                                )
                                shape_msg = (
                                    f"[3D SHAPE] Sculpted {c_det.bread_type} ({c_det.shape}): "
                                    f"{l_mm:.0f}×{w_mm:.0f}×{h_mm:.0f} mm ({n_cols} live voxels @ {vmap.voxel_mm:.1f} mm pitch)"
                                )
                                print(f"  {shape_msg}")
                                sess_log.log(shape_msg, {
                                    "event": "shape", "bread_type": c_det.bread_type, "shape": c_det.shape,
                                    "size_mm": [round(l_mm, 1), round(w_mm, 1), round(h_mm, 1)],
                                    "bbox": c_det.bbox_xyxy, "voxels": n_cols, "bi": c_det.browning_index,
                                })
                    if c_bgr is not None and c_seq != last_cam_seq:
                        rr.set_time("session_s", duration=t_now)
                        _log_camera_frame(rr, c_bgr, latest_det, tactile_pins)
                        last_cam_seq = c_seq
                        last_cam_t = now
                        # If currently touching bread, locate the exact (u_norm, v_norm) inside the live tracked box
                        if in_contact and latest_det is not None and latest_det.has_bread and latest_det.bbox_xyxy is not None:
                            loc = locate_touch_in_roi(c_bgr, latest_det.bbox_xyxy, c_ref_roi)
                            if loc is not None:
                                episode_touch_uv = loc

                snaps = [w.snapshot() for w in workers]
                if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                    time.sleep(0.005)
                    continue
                last_seqs = [s[0] for s in snaps]

                rr.set_time("session_s", duration=t_now)
                currently_active: List[str] = []

                for name, slug in finger_specs:
                    w, raw_mod = finger_binding[name]
                    _, forces, dist = snaps[w.board_idx]
                    fx, fy, fz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                    pts = dist.get(raw_mod, [])
                    n_hot = sum(1 for p in pts if p[2] >= threshold_lsb)

                    # Require real multi-taxel normal force (prevents 1-taxel wire-flex phantom touches!)
                    is_active = (fz >= threshold_n) and (n_hot >= 3 or fz >= max(0.55, threshold_n * 1.6))
                    if is_active:
                        currently_active.append(name)

                    if is_active or was_active[name]:
                        m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name])
                        metrics_by_name[name] = m
                        log_finger_frame(
                            rr, slug, coords_by_name[name], normals_by_name[name], m, pts, show_arrows=show_arrows
                        )
                        comp = m["area_mm2"] / max(m["fz_n"], 0.15) if m["fz_n"] >= 0.08 else 0.0
                        rr.log(f"signals/compliance/{slug}", rr.Scalars(comp))

                    was_active[name] = is_active

                if cam_worker is not None:
                    cam_worker.set_touch_active(bool(currently_active))

                if currently_active:
                    release_start_t = None
                    if not in_contact:
                        episode = {n: [] for n in all_names}
                        episode_touch_uv = None
                        in_contact = True
                        contact_start_t = t_now
                        last_glide_t = now

                    if (t_now - contact_start_t) <= 4.5:
                        for name in all_names:
                            w, raw_mod = finger_binding[name]
                            _, forces, dist = snaps[w.board_idx]
                            fx, fy, fz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                            pts = dist.get(raw_mod, [])
                            m = metrics_by_name[name]
                            tcv, rough = _taxel_texture_stats(pts)
                            episode[name].append((fx, fy, fz, m["area_mm2"], m["peak_kpa"], tcv, t_now, rough))

                    if mode == "glide" and (now - last_glide_t) >= 0.25:
                        dt_g = now - last_glide_t
                        last_glide_t = now
                        feats = []
                        for name in currently_active:
                            ft = extract_finger_touch_features(name, episode[name][-25:])
                            if ft is not None:
                                feats.append(ft)
                        if feats:
                            g_res = vmap.bread_gate.evaluate(feats)
                            vmap.last_gate = g_res
                            if g_res.is_bread or (latest_det is not None and latest_det.has_bread):
                                summary = vmap.glide_step(feats, all_finger_names=all_names, dt_s=dt_g, pinch=pinch)
                            else:
                                summary = vmap.summary()
                            _log_voxel_map(rr, vmap, all_names, currently_active, pinch)
                            _log_bread_conf(rr, summary)

                    if (t_now - last_ui_t) >= 0.14:
                        rr.log(
                            "slam/summary",
                            rr.TextDocument(
                                format_slam_summary_md(
                                    summary, currently_active, mode=mode,
                                    n_boards=len(workers), n_fingers=len(finger_specs), vision_det=latest_det,
                                ),
                                media_type="text/markdown",
                            ),
                        )
                        rr.log(
                            "slam/fingers",
                            rr.TextDocument(format_fingers_md(finger_specs, metrics_by_name), media_type="text/markdown"),
                        )
                        _log_voxel_map(rr, vmap, all_names, currently_active, pinch)
                        last_ui_t = t_now

                elif in_contact:
                    # 120 ms release debounce prevents noisy split episodes
                    if release_start_t is None:
                        release_start_t = t_now
                        continue
                    if (t_now - release_start_t) < 0.12:
                        continue
                    release_start_t = None

                    if mode == "walk":
                        feats: List[FingerTouchFeatures] = []
                        for name in all_names:
                            if len(episode[name]) >= 5:
                                ft = extract_finger_touch_features(name, episode[name])
                                if ft is not None and ft.peak_fz_n >= threshold_n:
                                    feats.append(ft)
                        if feats:
                            best_ft = max(feats, key=lambda x: x.peak_fz_n)
                            sb_val = (
                                best_ft.springback_pct
                                if math.isfinite(best_ft.springback_pct)
                                else (100.0 - best_ft.hysteresis_pct if math.isfinite(best_ft.hysteresis_pct) else float("nan"))
                            )
                            sb_str = f"{sb_val:.0f}%" if math.isfinite(sb_val) else "—"
                            dur_ms = best_ft.contact_duration_s * 1000.0 if math.isfinite(best_ft.contact_duration_s) else 0.0
                            feat_summary = (
                                f"Fz={best_ft.peak_fz_n:.2f}N | area={best_ft.contact_area_mm2:.0f}mm² | "
                                f"comp={best_ft.compliance_mm2_per_n:.0f}mm²/N | bounce={sb_str} | "
                                f"crackle={best_ft.crackle_drops:.0f} | relax={best_ft.relax_pct:.0f}% | "
                                f"tcv={best_ft.taxel_cv:.2f} | dur={dur_ms:.0f}ms"
                            )

                            # 1. Camera sees NO bread in frame -> reject immediately
                            if cam_worker is not None and latest_det is not None and not latest_det.has_bread:
                                vmap.rejected_touches += 1
                                summary = vmap.summary()
                                summary["gate_is_bread"] = False
                                summary["gate_category"] = "No Bread in Camera Frame"
                                summary["gate_reason"] = "Webcam sees no bread — place bread under camera before pressing"
                                msg = f"[REJECTED — NO BREAD IN CAMERA] {feat_summary}"
                                print(f"  {msg}")
                                sess_log.log(msg, {"event": "rejected_no_bread", **best_ft.to_dict()})
                            # 2. Camera sees bread, but ZERO fingertip/deformation motion occurred INSIDE the bread box!
                            elif cam_worker is not None and latest_det is not None and latest_det.has_bread and episode_touch_uv is None:
                                vmap.rejected_touches += 1
                                summary = vmap.summary()
                                summary["gate_is_bread"] = False
                                summary["gate_category"] = "Off-Bread Touch (Not Inside Bread Box)"
                                summary["gate_reason"] = "No finger contact seen on the bread — press/pinch directly inside the green box"
                                msg = f"[IGNORED — NOT ON BREAD IN CAMERA] {feat_summary}"
                                print(f"  {msg}")
                                sess_log.log(msg, {"event": "ignored_off_bread", **best_ft.to_dict()})
                            else:
                                override_xy = None
                                vis_ok_bread = False
                                touch_uv_norm: Optional[Tuple[float, float]] = None
                                if episode_touch_uv is not None and latest_det is not None and latest_det.has_bread and latest_det.bbox_xyxy is not None:
                                    _, _, u_norm, v_norm = episode_touch_uv
                                    touch_uv_norm = (u_norm, v_norm)
                                    override_xy = (
                                        u_norm * vmap.length_mm,
                                        (0.5 - v_norm) * vmap.width_mm,
                                    )
                                    vis_ok_bread = True

                                summary = vmap.record_grasp(
                                    feats,
                                    all_finger_names=all_names,
                                    pinch=pinch,
                                    override_xy_mm=override_xy,
                                    vision_confirmed_bread=vis_ok_bread,
                                )
                                _log_voxel_map(rr, vmap, all_names, [], pinch)
                                _log_bread_conf(rr, summary)

                                col_state = classify_column_state(best_ft)
                                # Anchor colored tactile QA pin in bread-relative coords so it tracks with the loaf!
                                if summary["gate_is_bread"] and touch_uv_norm is not None:
                                    u_n, v_n = touch_uv_norm
                                    pin_rgb = STATE_COLORS.get(col_state, (46, 204, 113))
                                    short_state = {
                                        "fresh_crispy": "CRISPY",
                                        "fresh_soft": "SOFT",
                                        "stale_hard": "STALE",
                                        "underbaked_gummy": "GUMMY",
                                        "hollow_void": "HOLLOW",
                                    }.get(col_state, col_state.upper())
                                    pin_lbl = f"#{summary['grasp_count']} {short_state} {sb_str}"
                                    tactile_pins.append((u_n, v_n, pin_rgb, pin_lbl))

                                if summary["gate_is_bread"]:
                                    msg = (
                                        f"[BREAD Grasp #{summary['grasp_count']}] {feat_summary} | "
                                        f"local={col_state} | cov={summary['coverage_pct']:.0f}% | QA: {summary['qa_label']}"
                                    )
                                    print(f"  {msg}")
                                    sess_log.log(msg, {
                                        "event": "bread_grasp", "grasp": summary["grasp_count"],
                                        "local_state": col_state, "qa_code": summary["qa_code"],
                                        "qa_label": summary["qa_label"], "touch_uv": touch_uv_norm,
                                        **best_ft.to_dict(),
                                    })
                                else:
                                    msg = (
                                        f"[REJECTED — {summary['gate_category']}] {feat_summary} — {summary['gate_reason']}"
                                    )
                                    print(f"  {msg}")
                                    sess_log.log(msg, {
                                        "event": "rejected_gate", "category": summary["gate_category"],
                                        "reason": summary["gate_reason"], **best_ft.to_dict(),
                                    })
                    in_contact = False
                    rr.log(
                        "slam/summary",
                        rr.TextDocument(
                            format_slam_summary_md(
                                summary, [], mode=mode,
                                n_boards=len(workers), n_fingers=len(finger_specs), vision_det=latest_det,
                            ),
                            media_type="text/markdown",
                        ),
                    )
                    rr.log(
                        "slam/fingers",
                        rr.TextDocument(format_fingers_md(finger_specs, metrics_by_name), media_type="text/markdown"),
                    )
                    last_ui_t = t_now
        except KeyboardInterrupt:
            pass

        final = vmap.summary()
        print(
            f"\n=== Final Bread Map ({final['grasp_count']} bread grasps, "
            f"{final['rejected_touches']} non-bread rejected, {final['coverage_pct']:.0f}% coverage) ===\n"
            f"  Bread Type : {(latest_det.bread_type if (latest_det and latest_det.has_bread) else final['bread_type'])}\n"
            f"  QA Verdict : {final['qa_label']}\n"
            f"  Defect Zone: {final['defect_zone']}\n"
            f"  Action     : {final['qa_action']}"
        )

        if save_profile_label and vmap.touch_history:
            out_path = profiles_path or DEFAULT_PROFILES_PATH
            proto = save_calibrated_profile(out_path, save_profile_label, vmap.touch_history)
            print(f"  Saved calibrated profile {save_profile_label!r} to {out_path}: {proto}")
    finally:
        if cam_worker is not None:
            cam_worker.close()
        sess_log.close()
        for w in workers:
            w.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ports", default=None, help="Comma-separated Paxini ports (auto-detects all boards if omitted).")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="Zero all connected boards before mapping.")
    p.add_argument("--duration", type=float, default=None, help="Stop after N seconds (default: Ctrl+C).")
    p.add_argument("--mode", choices=["walk", "glide"], default="walk", help="Multi-grasp walk or continuous glide.")
    p.add_argument("--pinch", action="store_true", help="For 2 fingertips: opposing pinch geometry.")
    p.add_argument("--loaf-length", type=float, default=180.0, help="Nominal loaf length in mm (default: 180).")
    p.add_argument("--threshold-n", type=float, default=0.35, help="Normal force Fz threshold (N) to detect touch (default: 0.35).")
    p.add_argument("--threshold-lsb", type=int, default=3, help="Per-taxel Fz LSB threshold to detect touch.")
    p.add_argument("--sensor-part", default=None, help="Override 3D dome geometry (default: PXSR-STDDP03E for 85-pt).")
    p.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_PATH, help="JSON path for calibrated bread profiles.")
    p.add_argument("--save-profile", default=None, help="Save captured real bread touches under this label.")
    p.add_argument("--gate", type=Path, default=DEFAULT_GATE_PATH, help="JSON path for Stage-1 Bread Gate calibration.")
    p.add_argument("--no-gate", action="store_true", help="Bypass Stage-1 Bread vs. Not-Bread gate.")
    p.add_argument("--camera", type=int, nargs="?", const=0, default=None, help="Enable live webcam + Gemini VLM bread detection (default index 0).")
    p.add_argument("--vlm-model", default=None, help="Gemini model name (default: gemini-flash-lite-latest from .env).")
    p.add_argument("--vlm-interval", type=float, default=2.0, help="Seconds between Gemini anchor refreshes (default: 2.0).")
    p.add_argument("--no-arrows", action="store_true", help="Hide 3D per-taxel force arrows on fingertip domes.")
    p.add_argument("--spawn", action="store_true", help="Spawn a fresh Rerun window instead of connecting.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    ports = [s.strip() for s in args.ports.split(",") if s.strip()] if args.ports else None
    return run_mapper(
        ports=ports,
        baud=args.baud,
        calibrate=args.calibrate,
        duration=args.duration,
        mode=args.mode,
        pinch=args.pinch,
        loaf_length_mm=args.loaf_length,
        threshold_n=args.threshold_n,
        threshold_lsb=args.threshold_lsb,
        sensor_part=args.sensor_part,
        profiles_path=args.profiles,
        save_profile_label=args.save_profile,
        gate_path=args.gate,
        no_gate=args.no_gate,
        camera_index=args.camera,
        vlm_model=args.vlm_model,
        vlm_interval_s=args.vlm_interval,
        show_arrows=not args.no_arrows,
        spawn=args.spawn,
    )


if __name__ == "__main__":
    sys.exit(main())
