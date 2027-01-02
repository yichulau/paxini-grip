"""100% Rerun industrial Bread QA viewer for Paxini GEN4/GEN3 tactile fingertips.

Usage:
    paxini-grip viewer --calibrate                     # auto-detect port & zero baseline
    paxini-grip viewer --port /dev/cu.usbmodem...      # explicit serial port

Industrial 3-column Rerun Blueprint:
    Left   (24%): Live S1 vs S2 Contact & Texture Table (Resultant N, Peak kPa,
                  Contact Area mm², CoP x/y, Shear N, L/R Delta)
                  + Factory Batch QA Verdict, Actionable Root Cause & Batch Yield Log
    Center (52%): Dual 3D Curved Tactile Fingertip Domes (S1 | S2) with 3D force
                  arrows & teal -> amber -> red pressure colormap
    Right  (24%): Live S1 vs S2 Overlaid Traces:
                  1) Normal Force Fz (N)   — firmness + 91 Hz crust crackle drops
                  2) Shear Force Fxy (N)   — 3-axis crust friction / stickiness
                  3) Contact Area (mm²)    — soft airy wrap vs hard stale crust

Active-only capture (default): pressing one finger updates only that finger's 3D
dome and signals while the untouched finger stays idle/stale. When a press ends,
the stroke is auto-scored into the Factory Batch QA Verdict & Batch Yield Log.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field as _dc_field
import math
import os
from pathlib import Path
import sys
from functools import lru_cache
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .features import count_drops, factory_qa_verdict
from .sensor import detect_paxini_port
from .voxel_map import is_fingertip_contact


def _import_rerun():
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError:
        sys.exit(
            "rerun-sdk is not installed. Install it with:\n"
            "    pip install rerun-sdk"
        )
    return rr, rrb


def resolve_surface_coords(
    n_points: int, sensor_part_override: Optional[str] = None
) -> Tuple[np.ndarray, str]:
    """Load 3D curved fingertip dome coordinates as an (N, 3) float array in mm."""
    try:
        from paxini_sdk import sensor_registry

        if sensor_part_override:
            v = sensor_registry.find_by_part_code(sensor_part_override)
            if v is None:
                raise LookupError(
                    f"Unknown sensor part code: {sensor_part_override!r}. "
                    f"Available: {[s.vendor_part_code for s in sensor_registry.list_sensors()]}"
                )
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} ({v.sensor_model})"

        v = sensor_registry.find_by_point_count(n_points)
        if v is not None:
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} ({v.sensor_model})"

        v = sensor_registry.find_by_part_code("PXSR-STDDP03E")
        if v is not None:
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} (3D dome, {n_points} active pts)"
    except ImportError:
        pass

    from .taxels import _taxel_xyz

    pts = _taxel_xyz(4 if n_points == 85 else 3)
    return np.asarray(pts, dtype=float), f"Approx {len(pts)}-pt layout"


def compute_dome_normals(coords: np.ndarray) -> np.ndarray:
    """Unit outward normals from the fingertip dome centroid so 3D force arrows fan radially."""
    center = coords.mean(axis=0)
    # Shift centroid slightly behind the pad face so vectors point outward
    center = np.array([center[0], center[1], coords[:, 2].min() - 4.0])
    vecs = coords - center
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.where(norms > 1e-6, vecs / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0]))


def pressure_colors(fz_lsb: np.ndarray, fz_full: float = 25.0) -> np.ndarray:
    """Teal (idle) -> bright cyan -> yellow/amber -> coral-red industrial pressure ramp."""
    n = len(fz_lsb)
    colors = np.empty((n, 3), dtype=np.uint8)
    idle = fz_lsb <= 0
    colors[idle] = (46, 128, 132)  # cool industrial teal when resting

    active = ~idle
    if np.any(active):
        t = np.clip(fz_lsb[active].astype(float) / max(1.0, fz_full), 0.0, 1.0)
        # 0.0 -> bright teal (68, 206, 188), 0.5 -> amber (245, 196, 81), 1.0 -> red (242, 78, 72)
        low = t <= 0.5
        s = np.where(low, t * 2.0, (t - 0.5) * 2.0)
        r = np.where(low, 68 + (245 - 68) * s, 245 + (242 - 245) * s)
        g = np.where(low, 206 + (196 - 206) * s, 196 + (78 - 196) * s)
        b = np.where(low, 188 + (81 - 188) * s, 81 + (72 - 81) * s)
        colors[active] = np.column_stack([r, g, b]).round().astype(np.uint8)
    return colors


def compute_contact_metrics(
    coords: np.ndarray,
    fx_n: float,
    fy_n: float,
    fz_n: float,
    pts_xyz_lsb: Sequence[Tuple[int, int, int]],
    n_total_taxels: int,
) -> Dict[str, float]:
    """Compute industrial contact metrics (Resultant N, Peak kPa, Area mm², CoP x/y, Shear N)."""
    n = min(len(pts_xyz_lsb), len(coords))
    area_per_taxel_mm2 = (FINGERTIP_AREA_M2 * 1e6) / max(1, n_total_taxels)
    area_per_taxel_m2 = FINGERTIP_AREA_M2 / max(1, n_total_taxels)

    if n <= 0:
        return {
            "resultant_n": float(math.hypot(fx_n, fy_n, fz_n)),
            "fz_n": float(fz_n),
            "shear_n": float(math.hypot(fx_n, fy_n)),
            "peak_kpa": 0.0,
            "area_mm2": 0.0,
            "cop_x": 0.0,
            "cop_y": 0.0,
            "active_taxels": 0.0,
        }

    arr = np.asarray(pts_xyz_lsb[:n], dtype=float)
    fz_tax_n = np.clip(arr[:, 2], 0.0, None) * FORCE_LSB_N
    active_mask = fz_tax_n > 0.0
    n_active = int(active_mask.sum())
    area_mm2 = n_active * area_per_taxel_mm2
    peak_kpa = float((fz_tax_n.max() / area_per_taxel_m2) / 1000.0) if n_active else 0.0

    tot = float(fz_tax_n.sum())
    if tot > 1e-6:
        w = fz_tax_n / tot
        cop = (coords[:n, :2] * w[:, None]).sum(axis=0)
        cop_x, cop_y = float(cop[0]), float(cop[1])
    else:
        cop_x, cop_y = 0.0, 0.0

    return {
        "resultant_n": float(math.hypot(fx_n, fy_n, fz_n)),
        "fz_n": float(fz_n),
        "shear_n": float(math.hypot(fx_n, fy_n)),
        "peak_kpa": peak_kpa,
        "area_mm2": area_mm2,
        "cop_x": cop_x,
        "cop_y": cop_y,
        "active_taxels": float(n_active),
    }


def build_blueprint(finger_specs: List[Tuple[str, str]]):
    """3-column industrial QA layout: Contact+Verdict | Dual 3D Domes | Overlaid Fz/Fxy/Area."""
    _, rrb = _import_rerun()

    left_col = rrb.Vertical(
        rrb.TextDocumentView(origin="qa/contact", name="Contact & Texture Metrics"),
        rrb.TextDocumentView(origin="qa/verdict", name="Factory Batch QA Verdict"),
        row_shares=[0.40, 0.60],
    )

    center_domes = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"sensor/{slug}/surface",
                name=f"S{idx + 1} · {name}",
                background=(18, 20, 24),
                line_grid=rrb.LineGrid3D(visible=False),
            )
            for idx, (name, slug) in enumerate(finger_specs)
        ]
    )

    right_col = rrb.Vertical(
        rrb.TimeSeriesView(origin="signals/fz", name="Fz · Normal Force (N)"),
        rrb.TimeSeriesView(origin="signals/shear", name="Fxy · Crust Shear (N)"),
        rrb.TimeSeriesView(origin="signals/area", name="Contact Area (mm²)"),
        row_shares=[0.36, 0.32, 0.32],
    )

    return rrb.Blueprint(
        rrb.Horizontal(left_col, center_domes, right_col, column_shares=[0.26, 0.48, 0.26]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def format_contact_markdown(
    finger_specs: List[Tuple[str, str]],
    metrics_by_name: Dict[str, Dict[str, float]],
    active_names: List[str],
    header_info: str = "",
) -> str:
    """Compact S1 vs S2 industrial contact & texture table (Resultant, Peak kPa, Area, CoP, Shear)."""
    cols = [f"S{i + 1} ({name.split('-')[0]})" for i, (name, _) in enumerate(finger_specs)]
    header = "| Metric | " + " | ".join(cols) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(cols)) + " |"

    def row(label: str, fn) -> str:
        vals = [fn(metrics_by_name[name]) for name, _ in finger_specs]
        return f"| **{label}** | " + " | ".join(vals) + " |"

    fzs = [metrics_by_name[n]["fz_n"] for n, _ in finger_specs]
    imbalance = "—"
    if len(fzs) >= 2 and max(fzs) >= 0.1:
        imbalance = f"{100.0 * abs(fzs[0] - fzs[1]) / max(fzs):.0f}%"

    state_str = (
        f"🟢 **ACTIVE:** `{'`, `'.join(active_names)}`"
        if active_names
        else "⚪ **IDLE** *(untouched tips held stale)*"
    )
    lines = [
        f"*{header_info}*" if header_info else "",
        state_str,
        "",
        header,
        sep,
        row("Resultant (N)", lambda m: f"`{m['resultant_n']:.2f}`"),
        row("Normal Fz (N)", lambda m: f"`{m['fz_n']:.2f}`"),
        row("Peak Pressure (kPa)", lambda m: f"`{m['peak_kpa']:.0f}`"),
        row("Contact Area (mm²)", lambda m: f"`{m['area_mm2']:.0f}`"),
        row("Shear Fxy (N)", lambda m: f"`{m['shear_n']:.2f}`"),
        row("CoP x, y (mm)", lambda m: f"`{m['cop_x']:+.1f}, {m['cop_y']:+.1f}`"),
        f"\n**L/R Force Imbalance:** `{imbalance}`",
    ]
    return "\n".join(line for line in lines if line is not None)


def format_qa_markdown(
    batch_log: List[Dict[str, object]],
    latest_verdict: Optional[Dict[str, object]] = None,
) -> str:
    """Factory Batch QA verdict, actionable bakery root cause, batch yield %, and log table."""
    lines = []
    if latest_verdict:
        icon = {"PASS": "🟢", "WARN": "🟡", "ALERT": "🟠", "REJECT": "🔴"}.get(latest_verdict["code"], "⚪")
        kpis = latest_verdict["kpis"]
        f_str = "—" if math.isnan(kpis["firmness_n"]) else f"{kpis['firmness_n']:.2f} N"
        c_str = "—" if math.isnan(kpis["crackle_drops"]) else f"{kpis['crackle_drops']:.0f}"
        cv_str = "—" if math.isnan(kpis["uniformity_cv"]) else f"{kpis['uniformity_cv']:.2f}"
        sh_str = "—" if math.isnan(kpis["shear_n"]) else f"{kpis['shear_n']:.2f} N"
        lines.extend([
            f"### {icon} {latest_verdict['label']}",
            f"**Factory Action:** {latest_verdict['action']}  ",
            f"**Evidence:** {latest_verdict['reason']}",
            "",
            "| Firmness | Crackle | L/R CV | Shear |",
            "| :---: | :---: | :---: | :---: |",
            f"| `{f_str}` | `{c_str}` | `{cv_str}` | `{sh_str}` |",
        ])
    else:
        lines.extend([
            "### Ready for Bread Inspection",
            "Press a crusty roll or crumb slice onto the fingertips.",
            "Release to auto-score **Firmness · Crackle · Area · Cavity CV**.",
        ])

    if batch_log:
        n_total = len(batch_log)
        n_pass = sum(1 for r in batch_log if r["code"] == "PASS")
        yield_pct = 100.0 * n_pass / n_total
        lines.extend([
            f"\n### Batch Log — Yield: **{yield_pct:.0f}%** (`{n_pass}/{n_total}` PASS)",
            "| # | Verdict | Peak N | Area mm² | Crackle | L/R CV |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ])
        for r in reversed(batch_log[-8:]):
            lines.append(
                f"| {r['id']} | **{r['code']}** | {r['peak_fz']:.2f} | {r['peak_area']:.0f} | {r['crackle']:.0f} | {r['cv']} |"
            )
    return "\n".join(lines)


def score_press_episode(
    episode: Dict[str, List[Tuple[float, float, float, float]]],
    *,
    recovery_override: Optional[float] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Score one completed bread press episode.

    Each sample tuple is ``(fx_n, fy_n, fz_n, area_mm2)`` (3-tuples without area are also accepted).
    Crust crackle drops are counted strictly on the **loading** ramp (0..peak) so unloading never
    creates false fracture counts.
    """
    peaks: List[float] = []
    areas: List[float] = []
    drops_list: List[float] = []
    shears: List[float] = []
    active_names: List[str] = []

    for name, samples in episode.items():
        if not samples:
            continue
        arr = np.asarray(samples, dtype=float)
        fz = arr[:, 2]
        peak_fz = float(np.nanmax(fz))
        if peak_fz < 0.05:
            continue
        active_names.append(name)
        peaks.append(peak_fz)
        areas.append(float(np.nanmax(arr[:, 3])) if arr.shape[1] >= 4 else 0.0)
        shears.append(float(np.nanmax(np.hypot(arr[:, 0], arr[:, 1]))))

        peak_idx = int(np.nanargmax(fz))
        loading = fz[: peak_idx + 1]
        if len(loading) >= 5:
            pad = np.pad(loading, 2, mode="edge")
            med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
            drops = count_drops(med, thr=0.2)
        else:
            drops = np.zeros(0)
        drops_list.append(float(len(drops)))

    all_peaks = [
        float(np.nanmax(np.asarray(v, dtype=float)[:, 2])) if v else 0.0
        for v in episode.values()
    ]
    cv = float("nan")
    if len(all_peaks) >= 2 and sum(1 for p in all_peaks if p >= 0.05) >= 2:
        pa = np.asarray(all_peaks, dtype=float)
        if pa.mean() > 0:
            cv = float(pa.std() / pa.mean())

    feats: Dict[str, float] = {
        "crust_peak_n": float(np.mean(peaks)) if peaks else float("nan"),
        "crust_drops": float(np.mean(drops_list)) if drops_list else float("nan"),
        "crust_shear_peak_n": float(np.mean(shears)) if shears else float("nan"),
        "crust_sensor_cv": cv,
    }
    if recovery_override is not None:
        feats["crust_springback"] = recovery_override

    verdict = factory_qa_verdict(feats)
    summary = {
        "code": verdict["code"],
        "fingers": ", ".join(active_names) or "none",
        "peak_fz": float(np.mean(peaks)) if peaks else 0.0,
        "peak_area": float(np.mean(areas)) if areas else 0.0,
        "crackle": float(np.mean(drops_list)) if drops_list else 0.0,
        "cv": "—" if math.isnan(cv) else f"{cv:.2f}",
    }
    return verdict, summary


def log_finger_frame(
    rr,
    slug: str,
    coords: np.ndarray,
    normals: np.ndarray,
    metrics: Dict[str, float],
    pts_xyz_lsb: Sequence[Tuple[int, int, int]],
    *,
    show_arrows: bool = True,
    log_extra_signals: bool = True,
    min_arrow_lsb: float = 0.0,
    use_static_positions: bool = False,
    state_cache: Optional[Dict[str, Any]] = None,
) -> None:
    """Log one finger's 3D curved dome taxels, 3D force arrows, and overlaid right-column signals.

    Optimization flags (all backwards-compatible defaults):
      - ``log_extra_signals=False`` skips unused ``signals/shear`` and ``signals/area`` time series
        when admin diagnostics are hidden.
      - ``use_static_positions=True`` updates only ``colors`` + ``radii`` via ``Points3D.from_fields``
        (assuming static ``positions`` were already logged once in ``set_fingers``).
      - ``min_arrow_lsb`` filters out tiny idle jitter taxels from 3D arrow geometry.
      - ``state_cache`` skips redundant 3D ``Points3D`` / ``Arrows3D`` submissions when a finger's
        taxels are unchanged (drastically cutting DX12 command-list churn on 8 GB Intel UHD 620).
    """
    rr.log(f"signals/fz/{slug}", rr.Scalars(metrics["fz_n"]))
    if log_extra_signals:
        rr.log(f"signals/shear/{slug}", rr.Scalars(metrics["shear_n"]))
        rr.log(f"signals/area/{slug}", rr.Scalars(metrics["area_mm2"]))

    n = min(len(pts_xyz_lsb), len(coords))
    if n <= 0:
        return
    arr = np.asarray(pts_xyz_lsb[:n], dtype=np.float32)
    fz_vals = np.clip(arr[:, 2], 0.0, None)

    arrow_thresh = max(0.0, float(min_arrow_lsb))
    pressed = (fz_vals >= arrow_thresh) if arrow_thresh > 0.0 else (fz_vals > 0.0)
    has_arrows = bool(show_arrows and np.any(pressed))

    if state_cache is not None:
        fz_q = np.rint(fz_vals).astype(np.int16, copy=False)
        if has_arrows:
            fx_q = np.rint(arr[pressed, 0]).astype(np.int16, copy=False)
            fy_q = np.rint(arr[pressed, 1]).astype(np.int16, copy=False)
            sig = (fz_q.tobytes(), fx_q.tobytes(), fy_q.tobytes(), True)
        else:
            sig = (fz_q.tobytes(), b"", b"", False)
        prev = state_cache.get(slug)
        if prev is not None and prev[0] == sig:
            return
        prev_had_arrows = bool(prev[1]) if prev is not None else False
        state_cache[slug] = (sig, has_arrows)
    else:
        prev_had_arrows = True

    pos = np.asarray(coords[:n], dtype=np.float32)
    colors = pressure_colors(fz_vals)
    radii = (0.32 + np.clip(fz_vals * 0.035, 0.0, 0.95)).astype(np.float32, copy=False)

    if use_static_positions and hasattr(rr.Points3D, "from_fields"):
        rr.log(
            f"sensor/{slug}/surface/taxels",
            rr.Points3D.from_fields(colors=colors, radii=radii),
        )
    else:
        rr.log(
            f"sensor/{slug}/surface/taxels",
            rr.Points3D(positions=pos, colors=colors, radii=radii),
        )

    if show_arrows:
        if has_arrows:
            # Outward radial force arrows tilted by per-taxel tangential shear (Fx, Fy)
            mag = np.clip(fz_vals[pressed] * 0.28, 0.6, 7.0).astype(np.float32, copy=False)[:, None]
            shear_tilt = np.column_stack([
                arr[pressed, 0] * np.float32(0.14),
                arr[pressed, 1] * np.float32(0.14),
                np.zeros(int(pressed.sum()), dtype=np.float32),
            ])
            vecs = np.asarray(normals[:n][pressed], dtype=np.float32) * mag + shear_tilt
            rr.log(
                f"sensor/{slug}/surface/arrows",
                rr.Arrows3D(
                    origins=pos[pressed],
                    vectors=vecs,
                    colors=colors[pressed],
                    radii=0.12,
                ),
            )
        elif prev_had_arrows:
            rr.log(
                f"sensor/{slug}/surface/arrows",
                rr.Arrows3D(
                    origins=np.zeros((0, 3), dtype=np.float32),
                    vectors=np.zeros((0, 3), dtype=np.float32),
                ),
            )


def _rerun_executable_names() -> Tuple[str, ...]:
    """Return platform-appropriate Rerun executable filenames in search priority order."""
    if sys.platform == "win32":
        return ("rerun.exe", "rerun.cmd", "rerun.bat", "rerun")
    return ("rerun",)


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if sys.platform == "win32":
        return True
    return os.access(str(path), os.X_OK)


def _rerun_candidate_dirs(
    *,
    executable: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    include_rerun_cli: Optional[bool] = None,
) -> List[Path]:
    """Collect candidate directories containing the ``rerun`` viewer binary, preserving symlinked venv paths."""
    target_env = os.environ if env is None else env
    use_rerun_cli = (executable is None) if include_rerun_cli is None else bool(include_rerun_cli)

    base_dirs: List[Path] = []
    override = str(target_env.get("RERUN_CLI_PATH") or "").strip()
    if override:
        ov_path = Path(override).expanduser()
        if ov_path.is_file():
            base_dirs.append(ov_path.parent)
        elif ov_path.is_dir():
            base_dirs.append(ov_path)

    raw_exe = Path(os.path.abspath(str(executable or sys.executable)))
    venv_exe_dir = raw_exe.parent
    resolved_exe_dir = raw_exe.resolve().parent

    for d in (venv_exe_dir, venv_exe_dir.resolve(), resolved_exe_dir):
        if d.is_dir():
            base_dirs.append(d)
    if executable is None:
        prefix = Path(os.path.abspath(sys.prefix))
        for sub in ("bin", "Scripts"):
            sub_dir = prefix / sub
            if sub_dir.is_dir():
                base_dirs.append(sub_dir)
                base_dirs.append(sub_dir.resolve())

    cli_dirs: List[Path] = []
    if use_rerun_cli:
        try:
            import rerun_cli  # type: ignore[import-not-found]

            cli_file = getattr(rerun_cli, "__file__", None)
            if cli_file:
                cli_dir = Path(cli_file).resolve().parent
                if cli_dir.is_dir():
                    cli_dirs.append(cli_dir)
                    macos_dir = cli_dir / "Rerun.app" / "Contents" / "MacOS"
                    if macos_dir.is_dir():
                        cli_dirs.append(macos_dir)
        except Exception:
            pass

    prefer_cli_first = sys.platform == "win32" and executable is None and bool(cli_dirs)
    candidate_dirs: List[Path] = []
    # On Windows default runtime (executable is None), prefer the native Rust rerun_cli/rerun.exe
    # binary ahead of pip's Scripts/rerun.exe wrapper shim (which can embed a stale build-host path).
    if prefer_cli_first:
        candidate_dirs.extend(cli_dirs)
    for d in base_dirs:
        candidate_dirs.append(d)
        for sub in ("Scripts", "bin"):
            sub_dir = d / sub
            if sub_dir.is_dir():
                candidate_dirs.append(sub_dir)
    if (not prefer_cli_first) and cli_dirs:
        candidate_dirs.extend(cli_dirs)

    deduped: List[Path] = []
    seen: set[str] = set()
    for d in candidate_dirs:
        key = os.path.normcase(str(d))
        if key not in seen:
            seen.add(key)
            deduped.append(d)
    return deduped


def ensure_rerun_on_path(
    *,
    executable: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Prepend bundled/venv Python bin/Scripts and ``rerun_cli`` dirs to PATH so ``rerun`` / ``rerun.exe`` resolves.

    Preserves symlinked virtual-environment paths (e.g. ``.venv/bin/python -> /opt/homebrew/.../python3.14``)
    by inspecting ``abspath(executable).parent`` and ``sys.prefix/{bin,Scripts}`` before dereferencing the
    Python binary symlink, so ``.venv/bin/rerun`` is found even when the venv is not activated or PATH is minimal.
    """
    target_env = os.environ if env is None else env
    candidate_dirs = _rerun_candidate_dirs(executable=executable, env=target_env, include_rerun_cli=True)

    existing = [p for p in target_env.get("PATH", "").split(os.pathsep) if p]
    existing_norm = {os.path.normcase(p) for p in existing}
    prepended: List[str] = []
    for d in candidate_dirs:
        s = str(d)
        norm = os.path.normcase(s)
        if norm not in existing_norm:
            prepended.append(s)
            existing_norm.add(norm)
    if prepended:
        target_env["PATH"] = os.pathsep.join(prepended + existing)
    return prepended


def resolve_rerun_executable(
    *,
    executable: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    include_rerun_cli: Optional[bool] = None,
) -> Optional[Path]:
    """Resolve the exact path to the Rerun viewer executable across activated, unactivated, and minimal-PATH shells.

    Search priority:
      1. ``RERUN_CLI_PATH`` environment variable override (when pointing to an executable file).
      2. Unresolved Python venv / executable directory (``<venv>/bin/rerun`` or ``Scripts/rerun.exe``)
         and ``sys.prefix/{bin,Scripts}`` before following Python symlinks.
      3. Bundled ``rerun_cli`` native binary (``Rerun.app/Contents/MacOS/Rerun`` on macOS, ``rerun(.exe)`` elsewhere).
      4. Resolved Python executable directory and ``PATH`` lookup.
    """
    import shutil

    target_env = os.environ if env is None else env
    use_rerun_cli = (executable is None) if include_rerun_cli is None else bool(include_rerun_cli)

    override = str(target_env.get("RERUN_CLI_PATH") or "").strip()
    if override:
        ov_path = Path(override).expanduser()
        if _is_executable_file(ov_path):
            return ov_path

    exe_names = _rerun_executable_names()

    def _find_in_rerun_cli() -> Optional[Path]:
        if not use_rerun_cli:
            return None
        try:
            import rerun_cli  # type: ignore[import-not-found]

            cli_file = getattr(rerun_cli, "__file__", None)
            if cli_file:
                cli_dir = Path(cli_file).resolve().parent
                bundled_candidates: List[Path] = []
                if sys.platform == "darwin":
                    bundled_candidates.extend(
                        [
                            cli_dir / "Rerun.app" / "Contents" / "MacOS" / "Rerun",
                            cli_dir / "rerun",
                        ]
                    )
                elif sys.platform == "win32":
                    bundled_candidates.extend(cli_dir / name for name in exe_names)
                else:
                    bundled_candidates.append(cli_dir / "rerun")
                for cand in bundled_candidates:
                    if _is_executable_file(cand):
                        return cand
        except Exception:
            pass
        return None

    # On Windows default runtime (executable is None), prefer the native Rust rerun_cli/rerun.exe
    # ahead of Scripts/rerun.exe so pip entry-point shims with build-machine paths never shadow it.
    prefer_cli_first = sys.platform == "win32" and executable is None
    if prefer_cli_first:
        cli_hit = _find_in_rerun_cli()
        if cli_hit is not None:
            return cli_hit

    for d in _rerun_candidate_dirs(executable=executable, env=target_env, include_rerun_cli=False):
        for name in exe_names:
            cand = d / name
            if _is_executable_file(cand):
                return cand

    if not prefer_cli_first:
        cli_hit = _find_in_rerun_cli()
        if cli_hit is not None:
            return cli_hit

    path_str = target_env.get("PATH", "")
    for name in exe_names:
        found = shutil.which(name, path=path_str)
        if found:
            found_p = Path(found)
            if _is_executable_file(found_p):
                return found_p
    return None


def _require_rerun_executable(
    *,
    executable: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    include_rerun_cli: Optional[bool] = None,
) -> Path:
    """Resolve the Rerun viewer executable or raise an actionable ``FileNotFoundError``."""
    exe = resolve_rerun_executable(
        executable=executable,
        env=env,
        include_rerun_cli=include_rerun_cli,
    )
    if exe is not None:
        return exe
    target_env = os.environ if env is None else env
    searched = [
        str(d)
        for d in _rerun_candidate_dirs(
            executable=executable,
            env=target_env,
            include_rerun_cli=include_rerun_cli,
        )
    ]
    path_val = target_env.get("PATH", "")
    raise FileNotFoundError(
        "Could not locate the Rerun viewer executable ('rerun').\n"
        f"  Python executable : {executable or sys.executable}\n"
        f"  Searched dirs     : {searched or ['<none>']}\n"
        f"  PATH              : {path_val or '<empty>'}\n"
        "Fix: install rerun-sdk into your virtual environment (`pip install rerun-sdk`) "
        "or set RERUN_CLI_PATH=/path/to/rerun."
    )


def detect_low_ram_windows(*, threshold_gib: float = 9.0) -> bool:
    """Return True on Windows hosts with <= threshold_gib total RAM (or PAXINI_LITE_UI=1).

    8 GB integrated-GPU laptops (e.g. Intel UHD 620 with 2021 DX12 drivers) can leak
    tens of MB/s inside DX12 command lists when rendering 4 live 3D dome viewports.
    """
    override = os.environ.get("PAXINI_LITE_UI", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_gib = float(stat.ullTotalPhys) / float(1024 ** 3)
            return total_gib <= float(threshold_gib)
    except Exception:
        return False
    return False


def _safe_detach_rerun(rr) -> None:
    if rr is None:
        return
    disconnect = getattr(rr, "disconnect", None)
    if callable(disconnect):
        try:
            disconnect()
        except Exception:
            pass


def _safe_rr_init(rr, app_id: str, **kwargs) -> None:
    try:
        rr.init(app_id, **kwargs)
    except Exception:
        _safe_detach_rerun(rr)
        rr.init(app_id, **kwargs)


def _connect_or_spawn_rerun(rr, app_id: str, *, spawn: bool, no_viewer: bool) -> None:
    """Attach to an already-running Rerun viewer on 127.0.0.1:9876, else spawn one."""
    import socket

    if no_viewer:
        _safe_rr_init(rr, app_id, spawn=False)
        return

    viewer_listening = False
    if not spawn:
        try:
            with socket.create_connection(("127.0.0.1", 9876), timeout=0.15):
                viewer_listening = True
        except OSError:
            viewer_listening = False

    if viewer_listening:
        _safe_rr_init(rr, app_id, spawn=False)
        rr.connect_grpc()
    else:
        ensure_rerun_on_path()
        rerun_exe = _require_rerun_executable()
        _safe_rr_init(rr, app_id, spawn=False)
        mem_limit = "256MiB" if sys.platform == "win32" else "512MiB"
        srv_limit = "64MiB" if sys.platform == "win32" else "128MiB"
        try:
            # Cap Rerun RAM so 10-hour continuous factory shifts never OOM-crash rerun.exe.
            rr.spawn(
                memory_limit=mem_limit,
                server_memory_limit=srv_limit,
                executable_path=str(rerun_exe),
            )
        except TypeError:
            try:
                rr.spawn(memory_limit=mem_limit, server_memory_limit=srv_limit)
            except TypeError:
                rr.spawn()


def _pick_local_tcp_port(preferred: int) -> int:
    """Return ``preferred`` if free on 127.0.0.1, else an OS-assigned free local port."""
    import socket

    for port in (int(preferred), 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
        except OSError:
            continue
    return int(preferred)


def _wait_tcp_ready(port: int, *, timeout_s: float = 10.0) -> bool:
    import socket

    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.15):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def _process_rss_mib(pid: int) -> Optional[float]:
    """Return process working-set RSS in MiB (Win32 ctypes first, optional psutil fallback)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            h = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid)
            )
            if h:
                try:
                    pmc = _PMC()
                    pmc.cb = ctypes.sizeof(_PMC)
                    if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                        return float(pmc.WorkingSetSize) / float(1024 * 1024)
                finally:
                    ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            pass
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process(int(pid)).memory_info().rss) / float(1024 * 1024)
    except Exception:
        return None


def _system_available_ram_mib() -> Optional[float]:
    """Return available physical RAM in MiB (Win32 GlobalMemoryStatusEx or psutil)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / float(1024 * 1024)
        except Exception:
            pass
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.virtual_memory().available) / float(1024 * 1024)
    except Exception:
        return None


class WindowsRerunViewerSupervisor:
    """Decoupled Rerun relay + self-healing DX12 viewer supervisor for 8 GB Windows laptops.

    On Intel UHD Graphics 620 (e.g. 2021 driver 30.0.100.9805 on 8 GB Windows 11),
    DX12 command-list memory in ``rerun.exe`` can steadily climb while OpenGL deadlocks
    and Vulkan is unavailable. Running a tiny headless relay (~15 MB, zero GPU) decoupled
    from the DX12 GUI viewer lets this supervisor:
      1. Survive unexpected viewer OOM crashes (non-zero exit code like 102) by
         respawning ONLY ``rerun.exe`` without killing ``worker_mode`` or losing
         calibration / active batch state.
      2. Proactively recycle ``rerun.exe`` when its RSS crosses a safe threshold
         (or system free RAM runs low) ONLY while the worker is idle between pinches.
      3. Respect a clean user window close (exit code 0) as a normal app exit.
    """

    def __init__(
        self,
        rerun_exe: Path,
        *,
        relay_port: Optional[int] = None,
        viewer_port: Optional[int] = None,
        renderer: str = "dx12",
        viewer_memory_limit: str = "150MiB",
        viewer_server_memory_limit: str = "32MiB",
        relay_memory_limit: str = "8MiB",
        soft_rss_limit_mib: float = 1200.0,
        hard_rss_limit_mib: float = 1800.0,
        min_free_ram_mib: float = 750.0,
        min_uptime_before_soft_recycle_s: float = 90.0,
        poll_interval_s: float = 3.0,
        is_busy: Optional[Callable[[], bool]] = None,
        on_viewer_restarted: Optional[Callable[[str], None]] = None,
        popen_fn: Optional[Callable[..., Any]] = None,
        rss_fn: Optional[Callable[[int], Optional[float]]] = None,
        avail_ram_fn: Optional[Callable[[], Optional[float]]] = None,
        wait_ready_fn: Optional[Callable[[int, float], bool]] = None,
        log_path: Optional[Path] = None,
        error_log_interval_s: float = 30.0,
    ) -> None:
        import subprocess
        import threading

        self.rerun_exe = Path(rerun_exe)
        self.relay_port = _pick_local_tcp_port(9876) if relay_port is None else int(relay_port)
        self.viewer_port = _pick_local_tcp_port(9877 if self.relay_port != 9877 else 9878) if viewer_port is None else int(viewer_port)
        self.renderer = str(renderer or "dx12")
        self.viewer_memory_limit = str(viewer_memory_limit)
        self.viewer_server_memory_limit = str(viewer_server_memory_limit)
        self.relay_memory_limit = str(relay_memory_limit)
        self.soft_rss_limit_mib = float(soft_rss_limit_mib)
        self.hard_rss_limit_mib = float(hard_rss_limit_mib)
        self.min_free_ram_mib = float(min_free_ram_mib)
        self.min_uptime_before_soft_recycle_s = float(min_uptime_before_soft_recycle_s)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self._is_busy = is_busy or (lambda: False)
        self._on_viewer_restarted = on_viewer_restarted
        self._popen = popen_fn or subprocess.Popen
        self._rss_fn = rss_fn or _process_rss_mib
        self._avail_ram_fn = avail_ram_fn or _system_available_ram_mib
        self._wait_ready_fn = wait_ready_fn or (lambda port, timeout_s: _wait_tcp_ready(port, timeout_s=timeout_s))

        self.relay_proc: Any = None
        self.viewer_proc: Any = None
        self._rr: Any = None
        self.viewer_started_at: float = 0.0
        self.restart_count: int = 0
        self.recycle_count: int = 0
        self.user_closed: bool = False
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        self._error_log_interval_s: float = max(0.0, float(error_log_interval_s))
        self._last_error_log_at: Dict[str, float] = {}
        self._suppressed_errors: Dict[str, int] = {}

    def _record_error(
        self,
        event: str,
        exc: Optional[BaseException] = None,
        *,
        now: Optional[float] = None,
    ) -> bool:
        t_now = time.monotonic() if now is None else float(now)
        last_t = self._last_error_log_at.get(event)
        if last_t is not None and (t_now - last_t) < self._error_log_interval_s:
            self._suppressed_errors[event] = self._suppressed_errors.get(event, 0) + 1
            return False
        suppressed = self._suppressed_errors.pop(event, 0)
        self._last_error_log_at[event] = t_now
        detail = f": {type(exc).__name__}: {exc}" if exc is not None else ""
        suppressed_note = f" (+{suppressed} suppressed)" if suppressed > 0 else ""
        msg = f"[worker] Rerun supervisor {event}{detail}{suppressed_note}"
        print(msg, flush=True)
        if self._log_path is not None:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"{ts} {msg}\n")
            except Exception:
                pass
        return True

    @property
    def relay_url(self) -> str:
        return f"rerun+http://127.0.0.1:{self.relay_port}/relay"

    @property
    def viewer_url(self) -> str:
        return f"rerun+http://127.0.0.1:{self.viewer_port}/proxy"

    def relay_cmd(self) -> List[str]:
        return [
            str(self.rerun_exe),
            "--serve-relay",
            f"--port={self.relay_port}",
            f"--server-memory-limit={self.relay_memory_limit}",
        ]

    def viewer_cmd(self) -> List[str]:
        return [
            str(self.rerun_exe),
            "--connect",
            self.relay_url,
            f"--port={self.viewer_port}",
            f"--memory-limit={self.viewer_memory_limit}",
            f"--server-memory-limit={self.viewer_server_memory_limit}",
            f"--renderer={self.renderer}",
        ]

    def _spawn_proc(self, cmd: List[str], *, hidden: bool = False) -> Any:
        import subprocess

        kw: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if hidden and sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        return self._popen(cmd, **kw)

    @staticmethod
    def _terminate_proc(proc: Any, *, timeout_s: float = 3.0) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except Exception:
                proc.kill()
        except Exception:
            pass

    def start(self, rr, app_id: str) -> bool:
        """Start headless relay, connect SDK, launch DX12 viewer, and start watchdog."""
        import threading

        self._rr = rr
        try:
            self.relay_proc = self._spawn_proc(self.relay_cmd(), hidden=True)
            if not self._wait_ready_fn(self.relay_port, 10.0):
                self._record_error("relay_not_ready")
                self.close()
                return False
            _safe_rr_init(rr, app_id, spawn=False)
            rr.connect_grpc(self.relay_url)
            self._launch_viewer()
            self._thread = threading.Thread(
                target=self._watch_loop, name="paxini-rerun-supervisor", daemon=True
            )
            self._thread.start()
            return True
        except Exception as exc:
            self._record_error("start_failed", exc)
            self.close()
            return False

    def _launch_viewer(self) -> None:
        self.viewer_proc = self._spawn_proc(self.viewer_cmd(), hidden=False)
        self.viewer_started_at = time.monotonic()
        self._wait_ready_fn(self.viewer_port, 6.0)

    def should_recycle_viewer(self, *, now: Optional[float] = None) -> Optional[str]:
        """Return recycle reason string when viewer should be proactively recycled, else None."""
        proc = self.viewer_proc
        if proc is None or proc.poll() is not None:
            return None
        t_now = time.monotonic() if now is None else float(now)
        uptime = max(0.0, t_now - self.viewer_started_at)
        pid = getattr(proc, "pid", None)
        rss = self._rss_fn(int(pid)) if pid else None
        avail = self._avail_ram_fn()

        if rss is not None and rss >= self.hard_rss_limit_mib:
            return f"viewer_rss_hard({rss:.0f}MiB>={self.hard_rss_limit_mib:.0f}MiB)"
        if avail is not None and avail <= self.min_free_ram_mib and uptime >= 30.0:
            return f"low_system_ram({avail:.0f}MiB<={self.min_free_ram_mib:.0f}MiB)"
        if rss is not None and rss >= self.soft_rss_limit_mib and uptime >= self.min_uptime_before_soft_recycle_s:
            return f"viewer_rss_soft({rss:.0f}MiB>={self.soft_rss_limit_mib:.0f}MiB)"
        return None

    def step_once(self, *, now: Optional[float] = None) -> Optional[str]:
        """Single synchronous supervisor tick (also directly unit-testable)."""
        with self._lock:
            if self._closing.is_set():
                return None
            proc = self.viewer_proc
            if proc is None:
                if self.user_closed or self.restart_count <= 0:
                    return None
                try:
                    self._launch_viewer()
                except Exception as exc:
                    self.viewer_proc = None
                    self._record_error("restart_failed", exc, now=now)
                    return f"restart_failed({type(exc).__name__})"
                if self._on_viewer_restarted is not None:
                    try:
                        self._on_viewer_restarted(self.viewer_url)
                    except Exception:
                        pass
                return "restarted_after_crash(retry)"
            rc = proc.poll()
            if rc is not None:
                if int(rc) == 0:
                    self.user_closed = True
                    return "user_closed"
                # Unexpected viewer crash (e.g. DX12 OOM code 102) -> self-heal viewer only!
                self.restart_count += 1
                try:
                    self._launch_viewer()
                except Exception as exc:
                    self.viewer_proc = None
                    self._record_error("restart_failed", exc, now=now)
                    return f"restart_failed({type(exc).__name__})"
                if self._on_viewer_restarted is not None:
                    try:
                        self._on_viewer_restarted(self.viewer_url)
                    except Exception:
                        pass
                return f"restarted_after_crash(rc={rc})"

            reason = self.should_recycle_viewer(now=now)
            if reason is not None:
                # Never interrupt an active pinch recording! Wait until idle between loaves.
                try:
                    busy = bool(self._is_busy())
                except Exception:
                    busy = False
                if busy:
                    return f"deferred_busy:{reason}"
                self._terminate_proc(proc, timeout_s=3.0)
                self.recycle_count += 1
                self.restart_count += 1
                try:
                    self._launch_viewer()
                except Exception as exc:
                    self.viewer_proc = None
                    self._record_error("recycle_failed", exc, now=now)
                    return f"recycle_failed({type(exc).__name__})"
                if self._on_viewer_restarted is not None:
                    try:
                        self._on_viewer_restarted(self.viewer_url)
                    except Exception:
                        pass
                return f"recycled:{reason}"
            return None

    def _watch_loop(self) -> None:
        while not self._closing.wait(self.poll_interval_s):
            try:
                event = self.step_once()
            except Exception as exc:
                self._record_error("watch_loop_error", exc)
                continue
            if event == "user_closed":
                return
            if event and (event.startswith("restarted_after_crash") or event.startswith("recycled:")):
                print(
                    f"[worker] Rerun viewer self-healed ({event}; restarts={self.restart_count}); "
                    "calibration & recording session preserved.",
                    flush=True,
                )

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            _safe_detach_rerun(self._rr)
            self._rr = None
            self._terminate_proc(self.viewer_proc, timeout_s=2.0)
            self._terminate_proc(self.relay_proc, timeout_s=2.0)
            self.viewer_proc = None
            self.relay_proc = None


def _init_rerun_session(
    rr,
    finger_specs: List[Tuple[str, str]],
    coords_by_name: Dict[str, np.ndarray],
    normals_by_name: Dict[str, np.ndarray],
    n_pts_by_name: Dict[str, int],
    *,
    spawn: bool,
    no_viewer: bool,
    show_arrows: bool,
    header_info: str,
) -> Dict[str, Dict[str, float]]:
    _connect_or_spawn_rerun(rr, "paxini_bread_qa", spawn=spawn, no_viewer=no_viewer)

    rr.send_blueprint(build_blueprint(finger_specs), make_active=True, make_default=True)
    rr.set_time("session_s", duration=0.0)

    palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
    metrics_by_name: Dict[str, Dict[str, float]] = {}

    for idx, (name, slug) in enumerate(finger_specs):
        col = palette[idx % len(palette)]
        label = f"S{idx + 1} · {name}"
        rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=label, widths=2.0), static=True)
        rr.log(f"signals/shear/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.8), static=True)
        rr.log(f"signals/area/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.8), static=True)

        coords = coords_by_name[name]
        # Subtle full fingertip shell geometry (keeps dome silhouette visible even when unloaded)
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
        "qa/contact",
        rr.TextDocument(
            format_contact_markdown(finger_specs, metrics_by_name, [], header_info=header_info),
            media_type="text/markdown",
        ),
    )
    rr.log(
        "qa/verdict",
        rr.TextDocument(format_qa_markdown([], None), media_type="text/markdown"),
    )
    return metrics_by_name


def run_live(
    *,
    port: Optional[str],
    baud: int,
    calibrate: bool,
    duration: Optional[float],
    sensor_part: Optional[str],
    threshold_n: float,
    threshold_lsb: int,
    stream_all: bool,
    spawn: bool,
    show_arrows: bool = True,
    no_viewer: bool = False,
) -> int:
    from paxini_sdk import HighSpeedHandBoard, registers

    from .sensor import board_call_with_retry, read_high_speed_board_info

    rr, _ = _import_rerun()
    resolved_port = port or detect_paxini_port("")
    if not resolved_port:
        sys.exit(
            "No Paxini USB serial port found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).\n"
            "Plug the board in or pass --port explicitly."
        )
    active_only = not stream_all

    with HighSpeedHandBoard(resolved_port, baudrate=baud) as hand:
        firmware, auto_cfg = read_high_speed_board_info(hand, calibrate=False)
        active_ids = auto_cfg.active_modules
        if not active_ids:
            sys.exit("No active modules found on board.")

        finger_specs: List[Tuple[str, str]] = []
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        n_pts_by_name: Dict[str, int] = {}

        print(f"Port: {resolved_port} | Firmware: {firmware!r}")
        for m_id in active_ids:
            name = registers.MODULE_NAMES[m_id]
            slug = name.lower().replace("-", "_")
            n_pts = int(auto_cfg.point_counts.get(m_id, 0))
            coords, label = resolve_surface_coords(n_pts, sensor_part)
            finger_specs.append((name, slug))
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            n_pts_by_name[name] = n_pts
            print(f"  - {name}: {n_pts} pts -> {label}")

        if calibrate:
            print("Calibrating (don't touch sensors) ...")
            board_call_with_retry(hand, hand.calibrate)
            print("Calibration successful.")

        header = f"FW {firmware} · {len(finger_specs)}×{next(iter(n_pts_by_name.values()))} taxels"
        metrics_by_name = _init_rerun_session(
            rr,
            finger_specs,
            coords_by_name,
            normals_by_name,
            n_pts_by_name,
            spawn=spawn,
            no_viewer=no_viewer,
            show_arrows=show_arrows,
            header_info=header,
        )

        mode = "active-only (untouched finger stays stale)" if active_only else "stream-all"
        print(f"Streaming 100% Rerun Industrial QA -> [{mode}]. Press Ctrl+C to stop.")

        was_active: Dict[str, bool] = {name: False for name, _ in finger_specs}
        captured: Dict[str, int] = {name: 0 for name, _ in finger_specs}
        episode: Dict[str, List[Tuple[float, float, float, float]]] = {name: [] for name, _ in finger_specs}
        in_press = False
        batch_log: List[Dict[str, object]] = []
        latest_verdict: Optional[Dict[str, object]] = None
        last_ui_t = 0.0

        from .sensor import stream_auto_push_resilient

        t0 = time.monotonic()
        total_frames = 0
        try:
            for frame in stream_auto_push_resilient(hand, config=auto_cfg, duration=duration):
                t_now = time.monotonic() - t0
                rr.set_time("session_s", duration=t_now)

                forces_n = frame.resultant_forces_newtons
                distributed = frame.distributed_forces
                currently_active: List[str] = []

                for name, slug in finger_specs:
                    fx, fy, fz = forces_n.get(name, (0.0, 0.0, 0.0))
                    pts = distributed.get(name, [])

                    is_active = is_fingertip_contact(
                        fz,
                        pts,
                        threshold_n=threshold_n,
                        threshold_lsb=threshold_lsb,
                        holding=was_active[name],
                        relaxed=True,
                    )
                    if is_active:
                        currently_active.append(name)

                    if (not active_only) or is_active or was_active[name]:
                        if is_active or not active_only:
                            captured[name] += 1
                        m = compute_contact_metrics(
                            coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name]
                        )
                        metrics_by_name[name] = m
                        log_finger_frame(
                            rr,
                            slug,
                            coords_by_name[name],
                            normals_by_name[name],
                            m,
                            pts,
                            show_arrows=show_arrows,
                        )

                    was_active[name] = is_active

                if currently_active:
                    if not in_press:
                        episode = {n: [] for n, _ in finger_specs}
                        in_press = True
                    for name, _ in finger_specs:
                        fx, fy, fz = forces_n.get(name, (0.0, 0.0, 0.0))
                        episode[name].append((fx, fy, fz, metrics_by_name[name]["area_mm2"]))
                    if t_now - last_ui_t >= 0.12:
                        rr.log(
                            "qa/contact",
                            rr.TextDocument(
                                format_contact_markdown(
                                    finger_specs, metrics_by_name, currently_active, header_info=header
                                ),
                                media_type="text/markdown",
                            ),
                        )
                        last_ui_t = t_now
                elif in_press:
                    max_ep_fz = max(
                        (max((s[2] for s in v), default=0.0) for v in episode.values()),
                        default=0.0,
                    )
                    if any(len(v) >= 5 for v in episode.values()) and max_ep_fz >= threshold_n:
                        latest_verdict, summary = score_press_episode(episode)
                        summary["id"] = f"#{len(batch_log) + 1}"
                        batch_log.append(summary)
                        print(
                            f"  [Batch {summary['id']}] {latest_verdict['label']} "
                            f"(peak={summary['peak_fz']:.2f} N, area={summary['peak_area']:.0f} mm², "
                            f"crackle={summary['crackle']:.0f}, CV={summary['cv']})"
                        )
                    in_press = False
                    rr.log(
                        "qa/contact",
                        rr.TextDocument(
                            format_contact_markdown(finger_specs, metrics_by_name, [], header_info=header),
                            media_type="text/markdown",
                        ),
                    )
                    rr.log(
                        "qa/verdict",
                        rr.TextDocument(format_qa_markdown(batch_log, latest_verdict), media_type="text/markdown"),
                    )
                    last_ui_t = t_now

                total_frames += 1
        except KeyboardInterrupt:
            pass

        elapsed = time.monotonic() - t0
        rate = total_frames / elapsed if elapsed > 0 else 0.0
        counts = ", ".join(f"{n}={captured[n]}" for n, _ in finger_specs)
        print(
            f"Done: {total_frames} frames in {elapsed:.1f} s (~{rate:.0f} Hz) "
            f"| captured: {counts} | scored presses: {len(batch_log)}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=None, help="Serial port (auto-detected if omitted).")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="Zero baseline before streaming.")
    p.add_argument("--duration", type=float, default=None, help="Stop after N seconds (default: Ctrl+C).")
    p.add_argument("--sensor-part", default=None, help="Override 3D dome layout (default: PXSR-STDDP03E for 85-pt).")
    p.add_argument("--threshold-n", type=float, default=0.2, help="Normal force Fz threshold (N) to mark a finger active.")
    p.add_argument("--threshold-lsb", type=int, default=3, help="Per-taxel Fz LSB threshold to mark a finger active.")
    p.add_argument("--stream-all", action="store_true", help="Log all fingers continuously instead of freezing idle ones.")
    p.add_argument("--no-arrows", action="store_true", help="Hide 3D per-taxel force arrows.")
    p.add_argument("--spawn", action="store_true", help="Spawn a fresh Rerun window instead of connecting to an open one.")
    p.add_argument("--no-viewer", action="store_true", help="Log in-memory without spawning/connecting a viewer.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return run_live(
        port=args.port,
        baud=args.baud,
        calibrate=args.calibrate,
        duration=args.duration,
        sensor_part=args.sensor_part,
        threshold_n=args.threshold_n,
        threshold_lsb=args.threshold_lsb,
        stream_all=args.stream_all,
        spawn=args.spawn,
        show_arrows=not args.no_arrows,
        no_viewer=args.no_viewer,
    )


# Blind Challenge — all visible controls are native Rerun entity selections.
_GAME_INK = "#10262C"
_GAME_MINT = "#70E8BE"
_GAME_PAPER = "#F2F7F4"
_GAME_MUTED = "#A4C2BF"
_GAME_AMBER = "#FFCE7C"


@lru_cache(maxsize=100)
def _game_font(size, bold=False):
    from PIL import ImageFont
    face = "Arial Bold.ttf" if bold else "Arial.ttf"
    for path in ("/System/Library/Fonts/Supplemental/" + face, face,
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _tile(w, h, background):
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (w, h), background)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, color=_GAME_PAPER, bold=False, width=None, anchor="lm"):
        font = _game_font(size, bold)
        while width and font.getlength(str(text)) > width and size > 12:
            size -= 1
            font = _game_font(size, bold)
        draw.text((x, y), str(text), font=font, fill=color, anchor=anchor)
    return image, draw, label


def _game_button(label, width, color, dark=False):
    image, draw, text = _tile(width, 84, _GAME_INK)
    draw.rounded_rectangle((5, 5, width-6, 78), radius=15, fill=color)
    text(width//2, 41, label, 31, _GAME_INK if dark else "white", True, width-34, "mm")
    return image


def _game_card_content(game, explorer, pred, names, faults=()):
    """Build structured text fields for the game-mode Rerun card.

    Guarantees abstaining states (NOT BREAD / OOD / UNCERTAIN) never expose a predicted
    bread class name or confidence percentage, while accepted bread reveals clearly
    distinguish STALE BREAD (QA REJECT) from FRESH BREAD (QA PASS).
    """
    phase = game.phase
    reveal = phase in ("result", "choose", "confirm", "scored")
    out = {
        "phase": phase,
        "reveal": reveal,
        "abstained": False,
        "is_not_bread": False,
        "is_uncertain": False,
        "intro": "",
        "title": "",
        "bars": [],
        "abstain_lines": [],
        "metrics": [],
        "hint": "",
    }
    if reveal:
        pending = game.pending or {}
        is_not_bread = bool(pending.get("is_not_bread") or pending.get("is_ood"))
        is_uncertain = bool(pending.get("is_uncertain")) and not is_not_bread
        abstained = is_not_bread or is_uncertain
        out["abstained"] = abstained
        out["is_not_bread"] = is_not_bread
        out["is_uncertain"] = is_uncertain
        if is_not_bread:
            title = "NOT BREAD"
            intro = "ABSTENTION   /   NO BREAD DETECTED"
            out["abstain_lines"] = [
                "Contact outside bread tactile envelope.",
                "Not a bakery loaf QA verdict — no class revealed.",
            ]
        elif is_uncertain:
            title = "UNCERTAIN"
            intro = "ABSTENTION   /   AMBIGUOUS TOUCH"
            out["abstain_lines"] = [
                "Ambiguous touch — squeeze once more.",
                "No bread class or confidence revealed.",
            ]
        else:
            qa = str(getattr(pred, "qa_status", "") or "").upper()
            title = names.get(pred.predicted_class, pred.predicted_class)
            if qa == "REJECT":
                intro = "STALE BREAD   /   QA REJECT"
            elif qa == "PASS":
                intro = "FRESH BREAD   /   QA PASS"
            else:
                intro = "AI PREDICTION"
            for key, p in sorted(pred.probabilities.items(), key=lambda kv: -kv[1])[:3]:
                out["bars"].append((names.get(key, key), float(p)))
        if phase == "choose":
            title, intro = "Select the actual object", "LABEL ACTUAL OBJECT"
        elif phase == "confirm":
            title, intro = names.get(game.choice, str(game.choice)), "CONFIRM ACTUAL OBJECT"
        elif phase == "scored":
            title = names.get(game.choice, str(game.choice)) if game.choice else "Round skipped"
            intro = (
                ("RECORDED   /   CORRECT" if game.records[-1].get("correct") else "RECORDED   /   MISSED")
                if game.choice
                else "NOT SCORED"
            )
        out["title"] = title
        out["intro"] = intro
        s = getattr(pred, "summary", None) or {}
        rebound_val = (
            f"{float(s.get('springback_pct', 0)) / 100.0:.2f}"
            if abstained
            else f"{float(s.get('springback_pct', 0)):.0f}%"
        )
        out["metrics"] = [
            (38, "TOUCHES", str(game.touch_count)),
            (224, "REBOUND INDEX" if abstained else "REBOUND", rebound_val),
            (407, "SHEAR RATIO", f"{float(s.get('shear_ratio_mu', 0)):.2f}"),
            (621, "AREA / FORCE", f"{float(s.get('compliance_mm2_per_n', 0)):.1f} mm²/N"),
        ]
        result_hint = (
            "Non-bread touch — choose actual object or skip."
            if is_not_bread
            else ("Ambiguous touch — choose actual object or skip." if is_uncertain else "Is the prediction correct?")
        )
        out["hint"] = {
            "result": result_hint,
            "choose": "Choose a class below. You can review before saving.",
            "confirm": "Submit this label to score the round.",
            "scored": "Saved locally. Model unchanged. Ready for another object.",
        }[phase]
    return out


def _game_card(game, explorer, pred, names, faults=()):
    image, d, text = _tile(816, 590, _GAME_INK)
    mint, muted, amber = _GAME_MINT, _GAME_MUTED, _GAME_AMBER
    phase = game.phase
    reveal = phase in ("result", "choose", "confirm", "scored")
    text(38, 43, f"ROUND   {max(1, game.round):02d}", 22, mint, True)
    text(775, 43, "FROZEN EVAL    /    CAMERA OFF", 19, muted, True, anchor="rm")
    d.line((38, 78, 777, 78), fill="#355157", width=2)
    if reveal:
        content = _game_card_content(game, explorer, pred, names, faults)
        abstained = content["abstained"]
        text(38, 115, content["intro"], 22, amber if abstained else mint, True)
        text(38, 176, content["title"], 53, bold=True, width=740)
        if abstained:
            for j, line in enumerate(content["abstain_lines"]):
                text(38, 255 + j * 48, line, 27, muted if j else "white", width=732)
        else:
            for j, (label_txt, p) in enumerate(content["bars"]):
                y = 245 + j * 50
                text(38, y, label_txt, 24, width=269)
                d.rounded_rectangle((321, y - 7, 670, y + 7), 7, fill="#29464A")
                d.rounded_rectangle(
                    (321, y - 7, 321 + max(2, int(349 * p)), y + 7),
                    7,
                    fill=mint if j == 0 else "#95B4B8",
                )
                text(777, y, f"{100 * p:.1f}%", 24, bold=True, anchor="rm")
        for x, lab, val in content["metrics"]:
            text(x, 416, lab, 18, muted, True)
            text(x, 455, val, 27, bold=True)
        hint = content["hint"]
    else:
        index = len(explorer.observations)
        region, action, prompt = explorer.planned_step()
        title = {"zeroing":"Hold still", "ready": "Ready to play?", "arming": "Lift your fingers",
                 "playing": region.replace("_", " ").title(), "paused": "Round paused",
                 "stopped": "Session saved"}[phase]
        intro = {"zeroing":"ZEROING ALL FINGERS", "ready": "PURE TOUCH   /   BLIND CHALLENGE", "arming": "WAITING FOR RELEASE",
                 "paused": "ON HOLD", "playing": f"TOUCH  {index+1:02d}    /    {action.upper()}",
                 "stopped": "FINISHED"}[phase]
        text(38, 132, intro, 22, mint, True)
        text(38, 211, title, 59, bold=True, width=740)
        if phase in ("ready", "stopped"):
            lines = [f"Explore one object in {explorer.min_touches} to {explorer.max_touches} touches.",
                     "Release fully after each touch.", "Check the prediction and score the round."]
            if phase == "stopped":
                lines = ["Session closed.", "Scores saved in data/sessions.", game.path.name]
            for j, line in enumerate(lines):
                y = 302 + 64*j
                d.ellipse((38, y-20, 78, y+20), fill="#264B49")
                text(58, y, j+1, 22, mint, True, anchor="mm")
                text(98, y, line, 27, width=660)
        else:
            for j in range(explorer.max_touches):
                step = 738 / explorer.max_touches
                d.rounded_rectangle((38+j*step, 277, 38+(j+1)*step-6, 291), 5,
                                    fill=mint if j<index else amber if j==index else "#345056")
            text(38, 338, f"{index} accepted    /    {explorer.min_touches} required    /    {explorer.max_touches} max", 23, muted)
            import textwrap
            lines = textwrap.wrap(prompt if phase == "playing" else "Keep all fingers clear until the next cue.", 47)
            for j,line in enumerate(lines):
                text(38, 402+40*j, line, 29, width=732)
        hint = game.message or {"zeroing":"Hold still.", "ready":"Place the object within reach. Click Start round.",
               "arming":"Wait for a steady baseline.", "playing":"Release fully before moving to the next point.",
               "paused":"Resume to continue this round.", "stopped":"You can close the viewer."}[phase]
    if phase == "arming" and game.blocked and game.message in ("", "Zero complete.", "Contact too long. Release fully and retry."):
        hint = game.blocked + " active. If clear, click Zero."
    if phase == "playing" and game.blocked:
        hint = game.blocked + " detected. Release fully."
    if faults:
        hint = "Check sensor: " + ", ".join(faults)
    d.rounded_rectangle((29, 506, 786, 563), 12, fill="#233F43")
    text(50, 535, game.error or hint, 24, amber if faults or game.error or game.message else mint, True, 697)
    return image


class GameViewer:
    """Use a dedicated local Rerun viewer. Never block the sensor loop on a selection RPC."""
    def __init__(self, rr, specs, game, names, dev_blueprint):
        import socket
        import threading
        from queue import SimpleQueue
        self.rr, self.specs, self.game = rr, specs, game
        self.names, self.dev_blueprint = names, dev_blueprint
        self.last_layout = self.last_card = self.last_score = None
        self.events = SimpleQueue()
        self.closing = threading.Event()
        self.visible = ()
        self.last_meter = 0.
        self.last_readings = None
        ensure_rerun_on_path()
        rerun_exe = _require_rerun_executable()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        try:
            self.viewer = rr.Viewer.spawn(
                port=port,
                memory_limit="700MiB",
                server_memory_limit="100MiB",
                hide_welcome_screen=True,
                detach_process=False,
                executable_path=str(rerun_exe),
            )
        except TypeError:
            self.viewer = rr.Viewer.spawn(
                port=port,
                memory_limit="700MiB",
                server_memory_limit="100MiB",
                hide_welcome_screen=True,
                detach_process=False,
            )
        rr.init("PaXini Blind Challenge")
        rr.connect_grpc(self.viewer.url)
        print(f"[GAME] Rerun {self.viewer.url} | Scores: {game.path}", flush=True)
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()

    def _listen(self):
        previous = ""
        misses = 0
        while not self.closing.wait(.08):
            try:
                items = self.viewer.get_selection().items
                misses = 0
            except Exception:
                misses += 1
                if misses >= 4:
                    self.events.put("closed")
                    return
                continue
            path = getattr(items[0], "entity_path", "").strip("/") if len(items)==1 else ""
            if path != previous and path.startswith("controls/"):
                action = path.split("/")[-1]
                if action in self.visible:
                    self.events.put(action)
            previous = path

    def poll(self):
        if not self.events.empty():
            action = self.events.get()
            if action == "closed" or action in self.visible:
                return action
        return None

    def image(self, entity, img, static=False):
        frame = self.rr.Image(np.array(img))
        # Buttons can resize between screens. JPEG streams require fixed dimensions.
        self.rr.log(entity, frame if static else frame.compress(jpeg_quality=93), static=static)

    def _layout(self):
        rr, bp, game = self.rr, self.rr.blueprint, self.game
        def panel(path):
            return bp.Spatial2DView(origin=path, titlebar=False, tooltips=False, rulers=False,
                                    background=(16, 38, 44))
        actions = game.actions()
        labels = {"zero":"Zero  /  fingers clear", "cancel":"Cancel", "dev":"Dev Mode", "game":"Game Mode", "stop":"Stop & Save", "yes":"Correct",
                  "no":"Incorrect", "next":"Next round", "start":"Start round", "skip":"Skip",
                  "back":"Back", "resume":"Resume", "pause":"Pause", "choose":"True class", "submit":"Confirm label"}
        labels.update({"pick_"+str(i):self.names[k] for i,k in enumerate(game.classes)})
        def button(key, width):
            color = {"zero":"#315263","stop":"#873D42","no":"#943E44","back":"#35525D","skip":"#35525D",
                     "dev":"#315263","pause":"#855815"}.get(key,_GAME_MINT)
            self.image("controls/"+key, _game_button(labels[key], width, color, color==_GAME_MINT), True)
            return panel("controls/"+key)
        switch = "game" if game.dev else "dev"
        self.visible = tuple(set(actions + [switch, "stop"]))
        top = bp.Horizontal(panel("play/score"),button(switch,262),button("stop",262),column_shares=[970,262,262])
        if game.dev:
            body = self.dev_blueprint(self.specs).root_container
            rows, shares = [top,body],[.1,.9]
        else:
            domes = [bp.Spatial3DView(origin=f"sensor/{slug}/surface", name=name.replace("-Tip",""),
                      line_grid=bp.LineGrid3D(visible=False), background=(16,38,44)) for name,slug in self.specs]
            mid = (len(domes)+1)//2
            sensors = [bp.Horizontal(*domes[:mid])]
            if domes[mid:]:
                sensors.append(bp.Horizontal(*domes[mid:]))
            left = bp.Vertical(*sensors, panel("play/forces"), row_shares=[1]*len(sensors)+[.42])
            body = bp.Horizontal(left,panel("play/card"),column_shares=[.47,.53])
            rows, shares = [top,body], [1,7]
            if game.phase == "choose":
                cut = (len(actions)+1)//2
                for group in [actions[:cut],actions[cut:]]:
                    rows.append(bp.Horizontal(*[button(k,380) for k in group]))
                    shares.append(1)
            else:
                rows.append(bp.Horizontal(*[button(k,1490//len(actions)) for k in actions]))
                shares.append(1)
        rr.send_blueprint(bp.Blueprint(bp.Vertical(*rows,row_shares=shares),
                          bp.TimePanel(state="collapsed"), bp.BlueprintPanel(state="collapsed"),
                          bp.SelectionPanel(state="collapsed"),auto_layout=False,auto_views=False),
                          make_active=True,make_default=True)

    def render(self, explorer, pred, faults=()):
        g = self.game
        layout = (g.dev,tuple(g.actions()))
        if layout != self.last_layout:
            self._layout()
            self.last_layout = layout
        score = (g.dev,len(g.records),len(g.tracker.records),g.phase)
        if score != self.last_score:
            img, d, txt = _tile(970,84,_GAME_INK)
            txt(23,29,"PaXini    /    "+("DEV MODE" if g.dev else "GAME MODE"),26,_GAME_MINT,True)
            txt(23,61,"Switching modes ends an unfinished round.",20,_GAME_MUTED)
            correct = sum(bool(r['correct']) for r in g.tracker.records)
            total = len(g.tracker.records)
            txt(942,41,f"SCORE    {correct} / {total}      "+(f"{correct/total:.0%}" if total else "—"),30,bold=True,anchor="rm")
            self.image("play/score",img)
            self.last_score=score
        card = (g.phase,g.blocked if g.phase in ("playing","arming") else "",g.round,g.choice,g.error,g.message,len(explorer.observations),faults)
        if not g.dev and card != self.last_card:
            self.image("play/card",_game_card(g,explorer,pred,self.names,faults))
            self.last_card=card

    def meter(self, t, forces, metrics):
        if self.game.dev or t-self.last_meter < .12:
            return
        self.last_meter=t
        readings = tuple((name.split("-")[0],round(forces[name][2],1),round(metrics[name]["area_mm2"])) for name,_ in self.specs)
        if self.last_readings == readings:
            return
        self.last_readings=readings
        img,d,txt=_tile(690,96,_GAME_INK)
        w=690/len(readings)
        for i,(name,fz,area) in enumerate(readings):
            x=w*i+17
            txt(x,24,name+"   "+str(area)+" mm²",17,_GAME_MUTED,width=w-26)
            txt(x,60,f"{fz:.1f} N",29,_GAME_MINT,True)
            d.rectangle((x,84,x+w-30,88),fill="#395458")
            d.rectangle((x,84,x+(w-30)*min(1,max(0,fz)/15),88),fill=_GAME_MINT)
        self.image("play/forces",img)

    def close(self):
        self.closing.set()
        try:
            self.rr.disconnect()
        finally:
            self.viewer.quit(wait=False)



# Guided Gen-4 collection. Zone numbers describe a plan, never measured contacts.
def _zone_centers(vertices, count):
    """Place targets on the actual top mesh, ordered in the camera's orientation."""
    xy = vertices[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    uv = (xy - low) / span
    # Long loaves use end-to-end sections. Round loaves use a clockwise tour.
    if count == 5 and max(span) < 1.75 * min(span):
        goals = [(.27, .73), (.73, .73), (.50, .50), (.73, .27), (.27, .27)]
    else:
        goals = [((i + .5) / count, .5) if span[0] >= span[1]
                 else (.5, 1 - (i + .5) / count) for i in range(count)]
    chosen = []
    for goal in goals:
        distances = ((uv - goal) ** 2).sum(axis=1)
        distances[chosen] = np.inf
        chosen.append(int(distances.argmin()))
    return vertices[chosen]


def _bread_guide_mesh(det, label, count):
    from .voxel_map import ColumnCarvingBreadMap

    if det is None or not det.has_bread or det.silhouette_mask is None or not det.est_size_mm:
        return None
    if np.count_nonzero(det.silhouette_mask) < 64 or det.track_score < .45:
        return None
    loaf = ColumnCarvingBreadMap()
    length, width, height = det.est_size_mm
    mask, texture, shape = det.silhouette_mask, det.texture_rgb, det.shape
    from .vision_vlm import verify_collection_bread
    if verify_collection_bread(det):
        return None
    loaf.set_shape_from_vision(
        mask, length_mm=length, width_mm=width, height_mm=height,
        shape_kind=shape, crust_rgb=det.crust_rgb, texture_rgb=texture,
    )
    vertices, triangles, colors = loaf.to_deformable_mesh()
    if len(loaf.columns) < count or not len(triangles):
        return None
    # Stable framing makes rescans comparable and keeps the camera axes consistent.
    vertices = vertices.copy()
    vertices[:, :2] -= (vertices[:, :2].min(0) + vertices[:, :2].max(0)) / 2
    vertices *= 150 / max(np.ptp(vertices, axis=0))
    centers = _zone_centers(vertices[:len(loaf.columns)], count)
    return vertices, triangles, colors, centers


class CollectionGuide:
    """Rerun controls and a stable camera-derived reference for one physical sample."""
    def __init__(self, rr, specs, label, rounds, steps, camera):
        import threading
        from queue import SimpleQueue

        self.rr, self.label = rr, label
        self.rounds, self.steps = rounds, steps
        self.camera = camera
        self.bread = camera and label not in ("water_bottle", "fake_foam", "human_hand")
        self.mesh = self.last = self.last_zone = None
        self.events = SimpleQueue()
        self.closing = threading.Event()
        self.viewer_closed = threading.Event()
        self.token = 0
        self.phase = "waiting" if self.bread else "active"
        self.detected_name = ""
        self.scan_results = SimpleQueue()
        self.scan_message = "Place bread in view. Scan sends a camera snapshot to Gemini."
        self.buttons = {}
        self.disabled = set()
        bp = rr.blueprint

        def panel(path):
            return bp.Spatial2DView(origin=path, titlebar=False, tooltips=False,
                                    rulers=False, background=(16, 38, 44))

        self.button("zero", "Zero  /  hands off")
        top = bp.Horizontal(panel("guide/status"), panel("guide/zero"), column_shares=[1100, 300])
        left = bp.TextDocumentView(origin="collect/progress", name="Action checklist")
        if camera:
            left = bp.Vertical(bp.Spatial2DView(origin="collect/camera", name="Live camera"),
                               left, row_shares=[.43,.57])
        domes = bp.Horizontal(*[
            bp.Spatial3DView(origin=f"sensor/{slug}/surface", name=name.split("-")[0],
                             line_grid=bp.LineGrid3D(visible=False), background=(16,38,44))
            for name, slug in specs])
        plots = bp.Vertical(bp.TimeSeriesView(origin="signals/fz", name="Normal force · N"),
                            bp.TimeSeriesView(origin="signals/shear", name="Shear · N"))
        middle = domes
        if self.bread:
            self.button("scan", "Scan bread")
            title, draw, text = _tile(590, 84, _GAME_INK)
            text(18, 42, "3D Guide", 36, bold=True)
            for x, color, label in [(205, _GAME_AMBER, "Current"), (375, _GAME_MINT, "Completed")]:
                draw.ellipse((x, 33, x+18, 51), fill=color)
                text(x+29, 42, label, 28)
            rr.log("guide/title", rr.Image(np.array(title)), static=True)
            toolbar = bp.Horizontal(panel("guide/title"), panel("guide/scan"), column_shares=[590, 300])
            surface = bp.Spatial3DView(
                origin="guide/loaf", name="3D Guide", titlebar=False,
                line_grid=bp.LineGrid3D(visible=False), background=(16,38,44),
                eye_controls=bp.EyeControls3D(position=[0,-130,265], look_target=[0,0,20],
                                               eye_up=[0,0,1]))
            middle = bp.Vertical(toolbar, surface, domes, row_shares=[.10, .62, .28])
        body = bp.Horizontal(left, middle, plots, column_shares=[.31,.46,.23])
        self.layout = bp.Blueprint(
            bp.Vertical(top,body,row_shares=[1,8]), bp.TimePanel(state="collapsed"),
            bp.BlueprintPanel(state="collapsed"), bp.SelectionPanel(state="collapsed"),
            auto_layout=False, auto_views=False)

    def listen(self):
        import threading
        self.viewer = self.rr.Viewer.connect("rerun+http://127.0.0.1:9876/proxy")
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        previous = ""
        misses = 0
        while not self.closing.wait(.1):
            try:
                items = self.viewer.get_selection().items
                misses = 0
            except Exception:
                misses += 1
                if misses >= 4:
                    self.viewer_closed.set()
                    return
                if self.closing.wait(1):
                    return
                continue
            path = getattr(items[0], "entity_path", "").strip("/") if len(items) == 1 else ""
            if path != previous and path in self.buttons.values():
                self.events.put(path)
            previous = path

    def button(self, key, label, enabled=True):
        # Swap entity after each click so the same control is selectable again.
        rr = self.rr
        previous = self.buttons.get(key)
        if previous:
            rr.log(previous, rr.Clear.flat(), static=True)
        self.token += 1
        path = f"guide/{key}/{self.token}"
        primary = label == "Next Sample"
        color = _GAME_MINT if primary else ("#315263" if enabled else "#233F43")
        tile = _game_button(label, 300, color, dark=primary)
        rr.log(path, rr.Image(np.array(tile)), static=True)
        self.buttons[key] = path
        if enabled:
            self.disabled.discard(key)
        else:
            self.disabled.add(key)

    def poll(self):
        if not self.events.empty():
            path = self.events.get()
            if path in self.buttons.values() and path.split("/")[1] not in self.disabled:
                key = path.split("/")[1]
                if key == "zero" and self.phase == "complete":
                    return "next"
                return key

    def reset_sample(self):
        """Retire the completed sample's controls and clear its reference geometry."""
        if self.phase != "complete":
            raise RuntimeError("Finish the current sample before switching.")
        self.mesh = self.last = self.last_zone = None
        self.detected_name = ""
        self.phase = "waiting" if self.bread else "release"
        self.button("zero", "Zero  /  hands off")
        if self.bread:
            self.scan_message = "Place the next bread in view and select Scan bread."
            self.button("scan", "Scan bread")
            self.clear_loaf()

    def clear_loaf(self):
        for entity in ("bread", "zones", "numbers"):
            self.rr.log("guide/loaf/" + entity, self.rr.Clear.flat())

    def scan(self, frame):
        import threading
        from .vision_vlm import scan_collection_bread

        if not self.bread or self.phase in ("scanning", "complete"):
            return
        self.mesh = self.last = self.last_zone = None
        self.clear_loaf()
        if frame is None:
            self.phase = "waiting"
            self.scan_message = "Camera not ready. Wait for a live frame and retry."
            self.button("scan", "Scan bread")
            return
        self.phase = "scanning"
        self.button("scan", "Scanning…", False)
        self.scan_message = "Checking the camera snapshot with Gemini. No touches are recorded."

        def check(snapshot):
            self.scan_results.put(scan_collection_bread(snapshot))

        threading.Thread(target=check, args=(frame.copy(),), daemon=True).start()

    def finish_scan(self):
        if self.phase != "scanning" or self.scan_results.empty():
            return
        from .vision_vlm import collection_bread_family

        det, reason = self.scan_results.get()
        if not reason:
            family = collection_bread_family(det.bread_type)
            self.mesh = _bread_guide_mesh(det, family, self.rounds)
        self.button("scan", "Rescan")
        if self.mesh is None:
            self.phase = "waiting"
            self.scan_message = reason or "Unclear outline. Show the whole bread and retry."
        else:
            self.label = family
            self.detected_name = det.bread_type
            self.phase = "release"
            self.rr.log("guide/loaf", self.rr.ViewCoordinates.RIGHT_HAND_Z_UP)
            self.scan_message = f"{det.bread_type} · {det.confidence:.0%}. Ready after release."
        print("[collect]", self.scan_message, flush=True)
        return self.mesh is not None

    def accepts(self, touching):
        # The placement grip must never become the first saved action.
        if self.phase == "release" and not touching:
            self.phase = "active"
        return self.phase == "active"

    def paint(self, saved, instruction, note=""):
        done = saved == self.rounds * self.steps
        zone, step = divmod(saved, self.steps)
        key = saved, note, instruction, self.mesh is not None, self.phase, self.scan_message
        if self.last == key:
            return
        self.last = key
        rr = self.rr
        if self.mesh is not None and self.last_zone != zone:
            vertices, faces, rgb, centers = self.mesh
            self.last_zone = zone
            colors = rgb.copy()
            delta = vertices[:, None, :2] - centers[None, :, :2]
            nearest = np.argmin((delta**2).sum(axis=2), axis=1)
            complete = nearest < zone
            colors[complete] = .58*colors[complete] + .42*np.array([35,195,135])
            active = nearest == zone
            colors[active] = .35*colors[active] + .65*np.array([255,190,40])
            rr.log("guide/loaf/bread", rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                                                vertex_colors=colors))
            points = centers.copy()
            points[:,2] += 10
            rr.log("guide/loaf/zones", rr.Points3D(
                positions=points, radii=[7 if i == zone else 4 for i in range(self.rounds)],
                colors=[(64,225,166) if i < zone else (255,192,48) if i == zone
                        else (169,189,209) for i in range(self.rounds)]))
            rr.log("guide/loaf/numbers", rr.Points3D(
                positions=points, radii=.1, colors=[(8,30,36)],
                labels=[str(i+1) for i in range(self.rounds)], show_labels=True))
        img, draw, text = _tile(1100,100,_GAME_INK)
        text(20,49,f"{saved}/{self.rounds*self.steps}",43,_GAME_MINT,True,width=178)
        if done:
            self.phase = "complete"
            self.button("zero", "Next Sample")
            if self.bread:
                self.button("scan","Done",False)
            headline = f"Collection complete   ·   {self.rounds}/{self.rounds} rounds"
            note = "Saved locally. Choose Next Sample or close the window to finish."
        elif self.phase != "active":
            state = {"waiting":"Waiting for bread", "scanning":"Identifying bread…",
                     "release":"Lift all fingers"}[self.phase]
            headline = state + ("    ·    " + self.detected_name if self.phase == "release" else "")
            if not note.startswith(("Zeroing", "Zero failed")):
                note = "Release fully. Collection starts automatically." if self.phase == "release" else self.scan_message
        else:
            region = f"    ·    Zone {zone+1}" if self.mesh is not None else ""
            title = self.label.replace("_", " ").title()
            headline = f"Collecting    ·    {title}    ·    Round {zone+1}/{self.rounds}    ·    Step {step+1}/{self.steps}{region}"
            note = note or instruction
        text(214,30,headline,32,bold=True,width=858)
        text(214,73,note,24,_GAME_MUTED if done else _GAME_AMBER,width=858)
        rr.log("guide/status",rr.Image(np.array(img)),static=True)

    def close(self):
        self.closing.set()
        recording = self.rr.get_data_recording()
        if recording is not None:
            try:
                recording.flush(timeout_sec=3)
            except RuntimeError as exc:
                print(f"Could not refresh the final viewer frame: {exc}")



# ---------------------------------------------------------------------------
# Dedicated Worker Mode (Section 10): simplified hands-free primary screen.
# Technical telemetry lives ONLY in the Administrator / Diagnostic view.
# ---------------------------------------------------------------------------


WORKER_GLOVE_BADGES = {"connected": "🟢", "reconnecting": "🟡", "disconnected": "🔴"}
WORKER_CAL_BADGES = {"ready": "🟢", "calibrating": "🔵", "drift_warning": "🟡", "required": "🔴"}
WORKER_SYNC_BADGES = {"synced": "🟢", "syncing": "🔵", "queued_offline": "🟡", "error": "🔴", "disabled": "⚪"}
WORKER_FEEDBACK_BADGES = {"success": "✅", "error": "❌", "warning": "⚠️", "info": "ℹ️", "": ""}
WORKER_INSTRUCTION_BADGES = {"success": "🟢", "error": "🔴", "warning": "🟡", "action": "🔵", "info": "⚪"}
WORKER_CONTROL_KEYS = ("next_task", "undo", "recalibrate", "pause", "language", "confirm")
# One large native-name tile per language (Indonesian first for id-ID sites). These tiles are the
# whole control row on the first-launch selector AND a persistent direct-select language bar
# (no cycling) throughout Worker Mode; keys 1-4 select the same languages directly.
WORKER_LANGUAGE_CHOICES = ("id", "en", "zh", "ms")
WORKER_LANGUAGE_CONTROL_KEYS = tuple(f"lang_{code}" for code in WORKER_LANGUAGE_CHOICES)


def format_worker_language_bar_markdown(lang: str) -> str:
    """Always-visible direct-select line: ``🌐 1 Bahasa Indonesia · 2 **English** · 3 中文 · 4 Bahasa Melayu``."""
    from .i18n import t

    parts = []
    for idx, code in enumerate(WORKER_LANGUAGE_CHOICES, start=1):
        name = t("language_name", code)
        parts.append(f"`{idx}` 🟢 **{name}**" if code == lang else f"`{idx}` {name}")
    return "🌐 " + " · ".join(parts)

_WORKER_BANNER_COLORS = {
    "success": (32, 158, 104),
    "error": (176, 52, 58),
    "warning": (196, 132, 24),
    "action": (28, 96, 150),
    "info": (40, 64, 72),
}


@dataclass(frozen=True)
class WorkerHudSnapshot:
    """Render-ready Worker Mode view-model (pure data; no hardware or Rerun handles)."""

    lang: str = "en"
    instruction_key: str = "connect_glove"
    instruction_kwargs: Dict[str, object] = _dc_field(default_factory=dict)
    instruction_kind: str = "action"
    guidance_key: Optional[str] = None
    guidance_kwargs: Dict[str, object] = _dc_field(default_factory=dict)
    feedback_kind: str = ""
    feedback_key: Optional[str] = None
    feedback_kwargs: Dict[str, object] = _dc_field(default_factory=dict)
    glove_status: str = "disconnected"
    calibration_status: str = "required"
    sensor_health_status: str = "healthy"
    product_name: str = ""
    batch_id: Optional[str] = None
    verified_condition: str = ""
    task_id: str = ""
    task_done: int = 0
    task_target: int = 0
    task_notes: str = ""
    next_specimen_id: Optional[str] = None
    piece_id: Optional[str] = None
    age_hours: Optional[float] = None
    touch_index: Optional[int] = None
    touches_per_piece: int = 0
    accepted: int = 0
    rejected: int = 0
    today_accepted: int = 0
    today_rejected: int = 0
    saved: Optional[int] = None
    training_eligible: Optional[int] = None
    today_saved: Optional[int] = None
    today_training_eligible: Optional[int] = None
    sync_status: str = "disabled"
    sync_pending: int = 0
    sync_last_ok_utc: str = ""
    sync_last_error: str = ""
    paused: bool = False
    batch_complete: bool = False
    awaiting_bread_change: bool = False
    alerts: Tuple[str, ...] = ()
    diagnostics: Dict[str, object] = _dc_field(default_factory=dict)
    # Section 6 Collection-First Pilot Mode (safe defaults: experimental feedback only)
    pilot_collection: bool = True
    autonomous_decision_allowed: bool = False
    decision_mode: str = "experimental_feedback_only"
    model_feedback: Optional[Dict[str, object]] = None
    # First-launch language selector (large 4-language tiles replace the normal controls)
    language_selection: bool = False


def format_worker_pilot_banner_markdown(s: WorkerHudSnapshot) -> str:
    """Localised Collection-First Pilot banner / experimental-feedback disclaimer (blockquote).

    Shown whenever pilot collection mode is on OR autonomous decisions are not allowed.
    Returns ``""`` only for an explicitly production-certified, non-pilot session.
    """
    from .i18n import t

    if not s.pilot_collection and s.autonomous_decision_allowed:
        return ""
    lines = []
    if s.pilot_collection:
        lines += [f"> ### {t('pilot_banner_title', s.lang)}", ">",
                  f"> 🎯 {t('pilot_banner_objective', s.lang)}", ">"]
    lines.append(f"> ⚠️ **{t('pilot_banner_disclaimer', s.lang)}**")
    return "\n".join(lines)


def format_worker_model_feedback(s: WorkerHudSnapshot) -> Optional[str]:
    """Last model prediction framed as experimental feedback (never a PASS / FAIL gate verdict)."""
    from .i18n import has_key, t

    fb = s.model_feedback
    if not isinstance(fb, dict):
        return None
    label = str(fb.get("predicted_class") or fb.get("label") or t("value_none", s.lang))
    if has_key("condition_" + label):
        label = t("condition_" + label, s.lang)
    conf = fb.get("confidence")
    try:
        conf_pct = f"{float(conf) * 100:.0f}" if conf is not None else "?"
    except (TypeError, ValueError):
        conf_pct = "?"
    experimental = (
        not s.autonomous_decision_allowed
        or not bool(fb.get("autonomous_decision_allowed", False))
        or fb.get("decision_mode") != "production_certified"
    )
    if experimental:
        return t("model_feedback_value", s.lang, label=label, confidence=conf_pct)
    return f"{label} · {conf_pct}%"


def worker_progress_bar(done: int, target: int, width: int = 20) -> str:
    if target <= 0:
        return "░" * width
    frac = max(0.0, min(1.0, float(done) / float(target)))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled) + f"  {frac * 100:.0f}%"


def format_worker_instruction_markdown(s: WorkerHudSnapshot) -> str:
    """Large, colour-coded instruction panel in the worker's language."""
    from .i18n import t

    if s.language_selection:
        order = [s.lang] + [c for c in WORKER_LANGUAGE_CHOICES if c != s.lang]
        lines = ["# 🌐 " + " · ".join(t("choose_language", c) for c in order)]
        lines.append(f"## {t('choose_language_hint', s.lang)}")
        for idx, code in enumerate(WORKER_LANGUAGE_CHOICES, start=1):
            mark = "🟢 " if code == s.lang else ""
            lines.append(f"### {mark}{idx} · {t('language_name', code)}")
        return "\n\n".join(lines)
    badge = WORKER_INSTRUCTION_BADGES.get(s.instruction_kind, "🔵")
    lines = [f"# {badge} {t(s.instruction_key, s.lang, **s.instruction_kwargs)}"]
    if s.feedback_key:
        fb = WORKER_FEEDBACK_BADGES.get(s.feedback_kind, "")
        lines.append(f"## {fb} {t(s.feedback_key, s.lang, **s.feedback_kwargs)}".rstrip())
    if s.guidance_key:
        lines.append(f"### ⚠️ {t(s.guidance_key, s.lang, **s.guidance_kwargs)}")
    for key in s.alerts:
        lines.append(f"### 🟡 {t(key, s.lang)}")
    return "\n\n".join(lines)


COLLECTION_ROTATION_GLOVES = "glove_win_01, glove_win_02, glove_win_03"


def format_worker_protocol_markdown(lang: str) -> str:
    """Anti-shortcut-leakage collection protocol reminder (interleaving + glove/operator/bakery rotation)."""
    from .i18n import t

    return "\n".join([
        f"> **🧭 {t('hud_collection_protocol', lang)}**",
        f"> - {t('protocol_interleave_prompt', lang)}",
        f"> - {t('protocol_rotation_prompt', lang, gloves=COLLECTION_ROTATION_GLOVES)}",
    ])


def format_worker_status_markdown(s: WorkerHudSnapshot) -> str:
    """Primary worker status card: glove, calibration, product, batch, task, counts, sync.

    Deliberately contains NO serial ports, taxel variances, drift vectors, Hz telemetry,
    model hashes or sync logs (those live in :func:`format_worker_admin_markdown`).
    """
    from .i18n import t

    lang = s.lang
    none = t("value_none", lang)
    glove = f"{WORKER_GLOVE_BADGES.get(s.glove_status, '⚪')} {t('status_glove_' + s.glove_status, lang)}"
    cal = f"{WORKER_CAL_BADGES.get(s.calibration_status, '⚪')} {t('status_cal_' + s.calibration_status, lang)}"
    health_badges = {"healthy": "🟢", "degraded": "🟡", "fault": "🔴"}
    health_key = s.sensor_health_status if s.sensor_health_status in health_badges else "healthy"
    health = f"{health_badges[health_key]} {t('status_health_' + health_key, lang)}"
    if s.sync_status == "disabled" and s.sync_pending > 0:
        sync_txt = t("status_sync_disabled_pending", lang, count=s.sync_pending)
        sync_badge = "🟠"
    elif s.sync_status == "error" and s.sync_pending > 0:
        sync_txt = t("status_sync_error_pending", lang, count=s.sync_pending)
        sync_badge = WORKER_SYNC_BADGES.get("error", "🔴")
    else:
        sync_txt = t("status_sync_" + s.sync_status, lang, count=s.sync_pending)
        sync_badge = WORKER_SYNC_BADGES.get(s.sync_status, "⚪")
    sync_parts = [f"{sync_badge} {sync_txt}"]
    if s.sync_last_ok_utc:
        raw_ts = str(s.sync_last_ok_utc).strip()
        short_ts = raw_ts.replace("T", " ").replace("+00:00", " UTC")
        sync_parts.append(f"{t('hud_sync_last_ok', lang)}: {short_ts}")
    if s.sync_last_error and s.sync_status == "error":
        clean_err = " ".join(str(s.sync_last_error).split())[:90]
        sync_parts.append(f"{t('hud_sync_error_detail', lang)}: {clean_err}")
    sync = " · ".join(sync_parts)
    cond = t("condition_" + s.verified_condition, lang) if s.verified_condition else none
    if s.batch_id:
        task = t("task_progress", lang, done=s.task_done, target=s.task_target)
        if s.batch_complete:
            task = f"✅ {task} · {t('status_batch_complete', lang)}"
    else:
        task = none
    rows = [
        ("🧤", t("hud_glove_status", lang), glove),
        ("🩺", t("hud_sensor_health", lang), health),
        ("🎯", t("hud_calibration_status", lang), cal),
        ("🍞", t("hud_product", lang), s.product_name or none),
        ("📦", t("hud_batch", lang), f"`{s.batch_id}`" if s.batch_id else f"🔴 {t('batch_none_selected', lang)}"),
        ("🔬", t("hud_condition", lang), cond),
        ("📋", t("hud_task", lang), task),
        ("🔢", t("hud_specimen", lang), f"`{s.next_specimen_id}`" if s.next_specimen_id else none),
    ]
    if s.task_notes:
        rows.insert(7, ("✋", t("hud_instruction", lang), s.task_notes))
    if s.piece_id and s.touch_index is not None and s.touches_per_piece > 0:
        if s.age_hours is None:
            piece_val = (
                f"{s.piece_id} ({t('storage_age_unknown', lang)}) · "
                f"{s.touch_index}/{s.touches_per_piece}"
            )
        else:
            age_str = f"{float(s.age_hours):g}"
            piece_val = t(
                "piece_touch_progress",
                lang,
                piece=s.piece_id,
                age_h=age_str,
                touch=s.touch_index,
                touches_target=s.touches_per_piece,
            )
        rows.append(("🥖", t("hud_piece_progress", lang), piece_val))
    saved_cnt = s.accepted if s.saved is None else int(s.saved)
    elig_cnt = s.accepted if s.training_eligible is None else int(s.training_eligible)
    today_saved_cnt = s.today_accepted if s.today_saved is None else int(s.today_saved)
    today_elig_cnt = s.today_accepted if s.today_training_eligible is None else int(s.today_training_eligible)
    rows += [
        ("💾", t("hud_saved", lang), f"**{saved_cnt}**"),
        ("🎓", t("hud_training_eligible", lang), f"**{elig_cnt}**"),
        ("❌", t("hud_rejected", lang), f"**{s.rejected}**"),
        (
            "📅",
            t("hud_today", lang),
            f"{t('today_progress', lang, accepted=today_saved_cnt, rejected=s.today_rejected)} · "
            f"{t('hud_training_eligible', lang)}: **{today_elig_cnt}**",
        ),
        ("☁️", t("hud_sync", lang), sync),
    ]
    feedback = format_worker_model_feedback(s)
    if feedback is not None:
        rows.append(("🧪", t("hud_model_feedback", lang), feedback))
    out = [f"## {t('app_title', lang)}"]
    banner = format_worker_pilot_banner_markdown(s)
    if banner:
        out += ["", banner, ""]
    out += ["", format_worker_protocol_markdown(lang), ""]
    if s.paused:
        out.append(f"### ⏸️ {t('status_paused', lang)}")
    out += ["", "| | | |", "| :---: | :--- | :--- |"]
    out += [f"| {icon} | **{label}** | {value} |" for icon, label, value in rows]
    if s.batch_id and s.task_target:
        out += ["", f"`{worker_progress_bar(s.task_done, s.task_target)}`"]
    out += ["", f"*{t('hud_shortcuts', lang)}: {t('shortcuts_help', lang)}*",
            f"*{t('hud_language', lang)}: {t('language_name', lang)}*",
            "", format_worker_language_bar_markdown(lang)]
    return "\n".join(out)


def format_worker_admin_markdown(s: WorkerHudSnapshot) -> str:
    """Administrator / Diagnostic view: raw ports, Hz, drift, taxel variance, model SHA, sync log."""
    from .i18n import t

    d = dict(s.diagnostics or {})
    lines = [f"## 🛠️ {t('admin_title', s.lang)}", "", "| Key | Value |", "| :--- | :--- |"]
    simple_keys = (
        "worker_home", "device_id", "site_id", "ports", "firmware", "fingers", "glove_config_id",
        "frame_rate_hz", "calibration_id", "calibration_phase", "model_version", "model_sha256",
        "model_source", "app_version", "batch_journal", "recovered_events", "dataset_dir",
        "sync_last_error", "sync_last_ok_utc", "startup_issues",
        "pilot_collection_mode", "decision_mode", "autonomous_decision_allowed", "model_production_certified",
    )
    for key in simple_keys:
        if key in d and d[key] not in (None, "", [], ()):
            val = d[key]
            if isinstance(val, (list, tuple)):
                val = ", ".join(str(v) for v in val)
            lines.append(f"| `{key}` | `{val}` |")
    per_finger = d.get("per_finger") or {}
    if per_finger:
        lines += ["", "| Finger | Raw Fz (N) | Baseline Fz (N) | Drift max (N) | Drift | Taxel z var |",
                  "| :--- | ---: | ---: | ---: | :---: | ---: |"]
        for name, row in per_finger.items():
            lines.append(
                f"| {name} | {float(row.get('raw_fz_n', 0.0)):.3f} | {float(row.get('baseline_fz_n', 0.0)):.3f} | "
                f"{float(row.get('drift_max_n', 0.0)):.3f} | {'⚠️' if row.get('drift') else '—'} | "
                f"{float(row.get('taxel_var', 0.0)):.2f} |"
            )
    sensor_health = d.get("sensor_health") if isinstance(d.get("sensor_health"), dict) else None
    if sensor_health and isinstance(sensor_health.get("per_finger"), dict) and sensor_health["per_finger"]:
        lines += [
            "",
            f"**Sensor Health Diagnostics (`{sensor_health.get('status', 'healthy')}`)**",
            "",
            "| Finger | Status | Dead taxels | Stuck taxels | Drift (N) | Stuck baseline | Issues |",
            "| :--- | :---: | ---: | ---: | ---: | :---: | :--- |",
        ]
        for name, frow in sensor_health["per_finger"].items():
            dead_cnt = int(frow.get("dead_taxel_count", 0))
            n_tax = int(frow.get("n_taxels", 85))
            stuck_cnt = int(frow.get("stuck_constant_taxel_count", 0))
            drift_v = float(frow.get("drift_n", 0.0))
            stuck_b = f"⚠️ {float(frow.get('stuck_baseline_fz_n', 0.0)):.2f}N" if frow.get("stuck_baseline") else "—"
            iss = ", ".join(str(x) for x in (frow.get("issues") or ())) or "ok"
            lines.append(
                f"| {name} | `{frow.get('status', 'healthy')}` | {dead_cnt}/{n_tax} | "
                f"{stuck_cnt} | {drift_v:+.3f} | {stuck_b} | `{iss}` |"
            )
    sync_log = list(d.get("sync_log") or [])
    if sync_log:
        lines += ["", "**Sync log**", ""] + [f"- `{entry}`" for entry in sync_log[-8:]]
    events = list(d.get("recent_events") or [])
    if events:
        lines += ["", "**Recent events**", ""] + [f"- `{entry}`" for entry in events[-10:]]
    return "\n".join(lines)


def worker_mode_layout_spec(
    finger_specs: Sequence[Tuple[str, str]],
    *,
    admin_diagnostics: bool = False,
    banner: bool = True,
    control_keys: Sequence[str] = (),
) -> Dict[str, object]:
    """Plain-data description of the Worker Mode Rerun layout (used by the blueprint & tests)."""
    primary = {
        "instruction": "worker/banner" if banner else "worker/instruction",
        "status": "worker/status",
        "domes": [f"sensor/{slug}/surface" for _, slug in finger_specs],
        "force_trace": "signals/fz",
        "controls": [f"worker/controls/{k}" for k in control_keys if k not in WORKER_LANGUAGE_CONTROL_KEYS],
        # Persistent native-name direct-select language tiles (own row, never cycles).
        "language_bar": [f"worker/controls/{k}" for k in control_keys if k in WORKER_LANGUAGE_CONTROL_KEYS],
    }
    spec: Dict[str, object] = {"primary": primary, "diagnostics": None}
    if admin_diagnostics:
        spec["diagnostics"] = {
            "text": "admin/diagnostics",
            "series": ["signals/fz", "signals/shear", "signals/area"],
        }
    return spec


def build_worker_mode_blueprint(
    finger_specs: Sequence[Tuple[str, str]],
    *,
    lang: str = "en",
    admin_diagnostics: bool = False,
    show_diagnostics: bool = False,
    banner: bool = True,
    control_keys: Sequence[str] = (),
    lite_2d: bool = False,
):
    """Simplified Worker Mode blueprint; diagnostics tab ONLY with ``--admin-diagnostics``."""
    from .i18n import t

    _, rrb = _import_rerun()
    spec = worker_mode_layout_spec(
        finger_specs, admin_diagnostics=admin_diagnostics, banner=banner, control_keys=control_keys
    )
    prim = spec["primary"]  # type: ignore[index]

    def tile(origin: str):
        return rrb.Spatial2DView(origin=origin, name=origin.split("/")[-1], background=(16, 38, 44))

    if banner:
        instruction_view = rrb.Spatial2DView(
            origin=prim["instruction"], name=t("hud_instruction", lang), background=(16, 38, 44)
        )
    else:
        instruction_view = rrb.TextDocumentView(origin=prim["instruction"], name=t("hud_instruction", lang))
    status_view = rrb.TextDocumentView(origin=prim["status"], name=t("app_title", lang))
    if prim["domes"] and not lite_2d:
        domes = rrb.Horizontal(
            *[
                rrb.Spatial3DView(
                    origin=origin,
                    name=name.split("-")[0],
                    background=(16, 38, 44),
                    line_grid=rrb.LineGrid3D(visible=False),
                )
                for (name, _), origin in zip(finger_specs, prim["domes"])
            ]
        )
        tactile = rrb.Vertical(
            domes,
            rrb.TimeSeriesView(origin=prim["force_trace"], name="Fz (N)"),
            row_shares=[0.74, 0.26],
            name=t("view_tactile", lang),
        )
    elif prim["domes"]:
        tactile = rrb.TimeSeriesView(origin=prim["force_trace"], name="Fz (N)")
    else:
        tactile = rrb.TextDocumentView(origin="worker/instruction", name=t("view_tactile", lang))
    body = rrb.Horizontal(status_view, tactile, column_shares=[0.38, 0.62])
    rows = [instruction_view, body]
    shares = [0.22, 0.78]
    control_rows = [o for o in (prim["controls"], prim["language_bar"]) if o]
    for origins in control_rows:
        rows.append(rrb.Horizontal(*[tile(o) for o in origins]))
    if len(control_rows) == 1:
        shares = [0.20, 0.68, 0.12]
    elif len(control_rows) == 2:
        shares = [0.19, 0.61, 0.10, 0.10]
    primary = rrb.Vertical(*rows, row_shares=shares, name=t("view_worker", lang))

    root = primary
    diag = spec["diagnostics"]
    if diag:
        diagnostics = rrb.Horizontal(
            rrb.TextDocumentView(origin=diag["text"], name=t("admin_title", lang)),  # type: ignore[index]
            rrb.Vertical(
                *[rrb.TimeSeriesView(origin=o, name=o.split("/")[-1]) for o in diag["series"]]  # type: ignore[index]
            ),
            column_shares=[0.5, 0.5],
            name=t("view_diagnostics", lang),
        )
        root = rrb.Tabs(primary, diagnostics, active_tab=1 if show_diagnostics else 0)
    return rrb.Blueprint(
        root,
        rrb.TimePanel(state="collapsed"),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        auto_layout=False,
        auto_views=False,
    )


_WORKER_FONT_CANDIDATES_BOLD = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)
_WORKER_FONT_CANDIDATES = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)


@lru_cache(maxsize=32)
def _worker_font(size: int, bold: bool = False):
    """CJK-capable font (Hiragino / STHeiti / Arial Unicode / Noto CJK) so zh prompts never render as tofu."""
    from PIL import ImageFont

    for path in (_WORKER_FONT_CANDIDATES_BOLD if bold else _WORKER_FONT_CANDIDATES):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _wrap_text(draw, text: str, font, max_width: int) -> List[str]:
    """Word wrap for Latin scripts, per-character wrap for CJK (no spaces)."""
    words = text.split(" ")
    if len(words) == 1:
        units, joiner = list(text), ""
    else:
        units, joiner = words, " "
    lines: List[str] = []
    cur = ""
    for u in units:
        cand = (cur + joiner + u) if cur else u
        if draw.textlength(cand, font=font) <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = u
    if cur:
        lines.append(cur)
    return lines


def worker_banner_text(s: WorkerHudSnapshot) -> Tuple[str, List[str]]:
    """Headline + secondary lines shown on the big banner (pure text; used by layout tests)."""
    from .i18n import t

    if s.language_selection:
        others = [t("choose_language", c) for c in WORKER_LANGUAGE_CHOICES if c != s.lang]
        return t("choose_language", s.lang), [" · ".join(others), t("choose_language_hint", s.lang)]
    headline = t(s.instruction_key, s.lang, **s.instruction_kwargs)
    sub_parts = []
    if s.task_notes:
        sub_parts.append(s.task_notes)
    if s.feedback_key:
        sub_parts.append(t(s.feedback_key, s.lang, **s.feedback_kwargs))
    if s.guidance_key:
        sub_parts.append(t(s.guidance_key, s.lang, **s.guidance_kwargs))
    sub_parts += [t(k, s.lang) for k in s.alerts]
    return headline, sub_parts


WORKER_BANNER_HEADLINE_PT = 68
WORKER_BANNER_SUB_PT = 32
WORKER_BANNER_MAX_HEADLINE_LINES = 2


WORKER_BANNER_MIN_HEADLINE_PT = 44


def fit_worker_headline(draw, text: str, max_width: int) -> Tuple[int, List[str]]:
    """Largest headline size (68 -> 44 pt) whose word-wrap fits in 2 lines; never truncates silently
    above the minimum size. Returns ``(font_size, lines)``; lines are capped at 2 only as a last resort."""
    size = WORKER_BANNER_HEADLINE_PT
    while True:
        lines = _wrap_text(draw, text, _worker_font(size, True), max_width)
        if len(lines) <= WORKER_BANNER_MAX_HEADLINE_LINES or size <= WORKER_BANNER_MIN_HEADLINE_PT:
            return size, lines[:WORKER_BANNER_MAX_HEADLINE_LINES]
        size -= 4


def render_worker_banner(s: WorkerHudSnapshot, width: int = 1600, height: int = 230) -> np.ndarray:
    """Large high-contrast instruction banner (RGB uint8) readable from arm's length with gloves on."""
    from PIL import Image, ImageDraw

    from .i18n import t

    kind = s.feedback_kind if s.feedback_kind in ("success", "error", "warning") else s.instruction_kind
    bg = _WORKER_BANNER_COLORS.get(kind, _WORKER_BANNER_COLORS["action"])
    img = Image.new("RGB", (width, height), (16, 38, 44))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((8, 8, width - 8, height - 8), radius=26, fill=bg)
    headline, sub_parts = worker_banner_text(s)
    sub = "  ·  ".join(p for p in sub_parts if p and p != headline)
    size, lines = fit_worker_headline(draw, headline, width - 80)
    big = _worker_font(size, True)
    step = int(round(size * 1.2))
    y = 30 if sub else (height - step * len(lines)) // 2
    for line in lines:
        draw.text((40, y), line, font=big, fill=(255, 255, 255))
        y += step
    if sub:
        small = _worker_font(WORKER_BANNER_SUB_PT, False)
        for line in _wrap_text(draw, sub, small, width - 80)[: max(1, 3 - len(lines))]:
            draw.text((40, y + 4), line, font=small, fill=(240, 246, 244))
            y += 40
    return np.asarray(img, dtype=np.uint8)


def render_worker_control_tile(label: str, *, primary: bool = False, enabled: bool = True,
                               width: int = 300, height: int = 96) -> np.ndarray:
    from PIL import Image, ImageDraw

    color = (112, 232, 190) if primary else ((49, 82, 99) if enabled else (35, 63, 67))
    ink = (16, 38, 44) if primary else (255, 255, 255)
    img = Image.new("RGB", (width, height), (16, 38, 44))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((5, 5, width - 6, height - 6), radius=18, fill=color)
    size = 34
    font = _worker_font(size, True)
    while size > 16 and draw.textlength(label, font=font) > width - 32:
        size -= 2
        font = _worker_font(size, True)
    tw = draw.textlength(label, font=font)
    draw.text(((width - tw) / 2, height / 2 - size * 0.6), label, font=font, fill=ink)
    return np.asarray(img, dtype=np.uint8)


def _pil_available() -> bool:
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _image_entity(rr, img: np.ndarray, *, compress_jpeg: bool = True, jpeg_quality: int = 85):
    """Build a Rerun Image entity, JPEG-compressing when supported (1.1 MB RGB -> ~25 KB)."""
    ent = rr.Image(img)
    if compress_jpeg and hasattr(ent, "compress"):
        try:
            return ent.compress(jpeg_quality=int(jpeg_quality))
        except Exception:
            return ent
    return ent


def log_worker_hud(rr, s: WorkerHudSnapshot, *, banner: bool = True, admin_diagnostics: bool = False) -> None:
    """Log the Worker Mode HUD (Markdown panels + optional banner image + admin-only diagnostics)."""
    rr.log("worker/instruction", rr.TextDocument(format_worker_instruction_markdown(s), media_type="text/markdown"))
    rr.log("worker/status", rr.TextDocument(format_worker_status_markdown(s), media_type="text/markdown"))
    if banner:
        rr.log("worker/banner", _image_entity(rr, render_worker_banner(s)))
    if admin_diagnostics:
        rr.log("admin/diagnostics", rr.TextDocument(format_worker_admin_markdown(s), media_type="text/markdown"))


WORKER_BLUEPRINT_VERSION = 3
WORKER_RERUN_APP_ID = f"paxini_worker_mode_v{WORKER_BLUEPRINT_VERSION}"


class WorkerRerunHud:
    """Owns the Worker Mode blueprint, HUD logging, and optional clickable Rerun control tiles."""

    def __init__(self, rr, *, lang: str = "en", admin_diagnostics: bool = False,
                 controls: bool = True, banner: bool = True, lite_2d: bool = False,
                 low_ram: bool = False, supervised: bool = False) -> None:
        import threading
        from queue import SimpleQueue

        self.rr = rr
        self.lang = lang
        self.admin = bool(admin_diagnostics)
        self.lite_2d = bool(lite_2d)
        self.low_ram = bool(low_ram)
        self.supervised = bool(supervised)
        self.show_diagnostics = False
        self.banner = bool(banner) and _pil_available()
        self.controls_enabled = bool(controls) and self.banner and hasattr(rr, "Viewer")
        self.specs: List[Tuple[str, str]] = []
        self._coords_by_name: Dict[str, np.ndarray] = {}
        self._last_text: Optional[Tuple[str, str, str]] = None
        self._last_banner_key: Optional[Tuple[object, ...]] = None
        self._last_controls_key: Optional[Tuple[object, ...]] = None
        self._buttons: Dict[str, str] = {}
        self._token = 0
        self._events: "SimpleQueue[str]" = SimpleQueue()
        self._closing = threading.Event()
        self._viewer = None
        self._viewer_url = ""
        self.language_selection = False
        self.expected_fingers: Tuple[str, ...] = ()
        self._dome_state_cache: Dict[str, Any] = {}

    # ---- layout -----------------------------------------------------------
    def control_keys(self) -> Tuple[str, ...]:
        if not self.controls_enabled:
            return ()
        if self.language_selection:
            return WORKER_LANGUAGE_CONTROL_KEYS
        # Normal Worker Mode: worker buttons + the persistent direct-select language bar.
        return WORKER_CONTROL_KEYS + WORKER_LANGUAGE_CONTROL_KEYS

    def set_language_selection(self, active: bool) -> None:
        """Swap the control row between the 4 language tiles and the normal worker buttons."""
        active = bool(active)
        if active == self.language_selection:
            return
        self.language_selection = active
        if self.controls_enabled:
            for path in self._buttons.values():
                self.rr.log(path, self.rr.Clear.flat(), static=True)
            self._buttons.clear()
            self._last_controls_key = None
        self.send_blueprint()

    def send_blueprint(self) -> None:
        is_enabled = getattr(self.rr, "is_enabled", None)
        if callable(is_enabled) and not is_enabled():
            return
        self.rr.send_blueprint(
            build_worker_mode_blueprint(
                self.specs,
                lang=self.lang,
                admin_diagnostics=self.admin,
                show_diagnostics=self.show_diagnostics,
                banner=self.banner,
                control_keys=self.control_keys(),
                lite_2d=self.lite_2d,
            ),
            make_active=True,
            make_default=True,
        )

    def set_fingers(
        self,
        specs: Sequence[Tuple[str, str]],
        coords_by_name: Optional[Dict[str, np.ndarray]] = None,
        *,
        expected: Optional[Sequence[str]] = None,
        n_pts_by_name: Optional[Dict[str, int]] = None,
    ) -> None:
        rr = self.rr
        self.specs = list(specs)
        self._coords_by_name = dict(coords_by_name or {})
        self._dome_state_cache.clear()
        if expected is not None:
            self.expected_fingers = tuple(str(f) for f in expected)
        palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
        for idx, (name, slug) in enumerate(self.specs):
            col = palette[idx % len(palette)]
            label = f"S{idx + 1} · {name}"
            rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=label, widths=2.0), static=True)
            if self.admin:
                rr.log(f"signals/shear/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.6), static=True)
                rr.log(f"signals/area/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.6), static=True)
            if (not self.lite_2d) and coords_by_name and name in coords_by_name:
                coords = np.asarray(coords_by_name[name], dtype=np.float32)
                rr.log(
                    f"sensor/{slug}/surface/shell",
                    rr.Points3D(positions=coords, colors=[(34, 72, 78)] * len(coords), radii=0.22),
                    static=True,
                )
                if hasattr(rr.Points3D, "from_fields"):
                    rr.log(
                        f"sensor/{slug}/surface/taxels",
                        rr.Points3D(positions=coords),
                        static=True,
                    )
        self.send_blueprint()

    def on_viewer_restarted(self, viewer_url: Optional[str] = None) -> None:
        """Re-sync blueprint, static 3D dome shells, and HUD state after a supervised viewer restart."""
        if viewer_url:
            self._viewer_url = viewer_url
        self._last_text = None
        self._last_banner_key = None
        self._last_controls_key = None
        self._dome_state_cache.clear()
        if self.specs:
            self.set_fingers(self.specs, self._coords_by_name)
        else:
            self.send_blueprint()

    def set_language(self, lang: str) -> None:
        if lang != self.lang:
            self.lang = lang
            self._last_controls_key = None
            self.send_blueprint()

    def toggle_diagnostics(self) -> bool:
        if not self.admin:
            return False
        self.show_diagnostics = not self.show_diagnostics
        self.send_blueprint()
        return self.show_diagnostics

    # ---- rendering ----------------------------------------------------------
    def render(self, s: WorkerHudSnapshot) -> None:
        rr = self.rr
        is_enabled = getattr(rr, "is_enabled", None)
        if callable(is_enabled) and not is_enabled():
            return
        self.set_language(s.lang)
        self.set_language_selection(s.language_selection)
        instr = format_worker_instruction_markdown(s)
        status = format_worker_status_markdown(s)
        admin = format_worker_admin_markdown(s) if self.admin else ""
        if self._last_text != (instr, status, admin):
            rr.log("worker/instruction", rr.TextDocument(instr, media_type="text/markdown"), static=True)
            rr.log("worker/status", rr.TextDocument(status, media_type="text/markdown"), static=True)
            if self.admin:
                rr.log("admin/diagnostics", rr.TextDocument(admin, media_type="text/markdown"), static=True)
            self._last_text = (instr, status, admin)
        if self.banner:
            key = (s.lang, s.language_selection, s.instruction_key,
                   tuple(sorted(s.instruction_kwargs.items())), s.instruction_kind,
                   s.feedback_kind, s.feedback_key, tuple(sorted(s.feedback_kwargs.items())), s.guidance_key,
                   tuple(sorted(s.guidance_kwargs.items())), s.alerts)
            if key != self._last_banner_key:
                bw, bh = (1200, 176) if self.low_ram else (1600, 230)
                rr.log("worker/banner", _image_entity(rr, render_worker_banner(s, width=bw, height=bh)), static=True)
                self._last_banner_key = key
        if self.controls_enabled:
            ckey = (s.lang, s.paused, s.language_selection, s.awaiting_bread_change)
            if ckey != self._last_controls_key:
                self._paint_controls(s)
                self._last_controls_key = ckey

    def _paint_controls(self, s: WorkerHudSnapshot) -> None:
        from .i18n import t

        for code, key in zip(WORKER_LANGUAGE_CHOICES, WORKER_LANGUAGE_CONTROL_KEYS):
            self._button(key, t("language_name", code), primary=(code == s.lang))
        if self.language_selection:
            return
        labels = {
            "next_task": t("button_next_task", s.lang),
            "undo": t("button_undo", s.lang),
            "recalibrate": t("button_recalibrate", s.lang),
            "pause": t("button_resume" if s.paused else "button_pause", s.lang),
            "language": f"{t('button_language', s.lang)} (L)",  # cycle key; direct tiles are below
            "confirm": t("button_changed_bread" if s.awaiting_bread_change else "button_confirm", s.lang),
        }
        for key in WORKER_CONTROL_KEYS:
            self._button(key, labels[key], primary=(key == "confirm"))

    def _button(self, key: str, label: str, *, primary: bool = False) -> None:
        # Swap the entity path after each paint so the same tile can be re-selected (clicked) again.
        rr = self.rr
        prev = self._buttons.get(key)
        if prev:
            rr.log(prev, rr.Clear.flat(), static=True)
        self._token += 1
        path = f"worker/controls/{key}/{self._token}"
        rr.log(path, _image_entity(rr, render_worker_control_tile(label, primary=primary), jpeg_quality=90), static=True)
        self._buttons[key] = path

    # ---- control input (viewer selection; never blocks the 91 Hz sensor loop) ---
    def listen(self, url: str = "rerun+http://127.0.0.1:9876/proxy") -> bool:
        import threading

        if not self.controls_enabled:
            return False
        self._viewer_url = url
        try:
            self._viewer = self.rr.Viewer.connect(url)
        except Exception:
            self.controls_enabled = False
            return False
        threading.Thread(target=self._listen, daemon=True).start()
        return True

    def _listen(self) -> None:
        previous = ""
        misses = 0
        while not self._closing.wait(0.1):
            url = getattr(self, "_viewer_url", "")
            try:
                items = self._viewer.get_selection().items
                misses = 0
            except Exception:
                # Try reconnecting before treating a transient Windows RPC stall as a closed viewer.
                if url and hasattr(self.rr, "Viewer") and hasattr(self.rr.Viewer, "connect"):
                    try:
                        self._viewer = self.rr.Viewer.connect(url)
                        items = self._viewer.get_selection().items
                        misses = 0
                        path = getattr(items[0], "entity_path", "").strip("/") if len(items) == 1 else ""
                        if path != previous and path in self._buttons.values():
                            self._events.put(path.split("/")[2])
                        previous = path
                        continue
                    except Exception:
                        pass
                misses += 1
                # In supervised mode, the viewer supervisor handles crash/recycle vs clean user close,
                # so transient RPC drops during viewer restart must NEVER kill worker_mode.
                if (not self.supervised) and misses >= 4:
                    if not self._closing.is_set():
                        self._events.put("quit")
                    return
                if self._closing.wait(2.0 if url else 1.0):
                    return
                continue
            path = getattr(items[0], "entity_path", "").strip("/") if len(items) == 1 else ""
            if path != previous and path in self._buttons.values():
                self._events.put(path.split("/")[2])
            previous = path

    def poll_action(self) -> Optional[str]:
        if self._events.empty():
            return None
        return self._events.get()

    def repaint_after_click(self, action: str) -> None:
        """Re-issue a tile under a fresh entity path so repeated clicks register."""
        if self.controls_enabled:
            self._last_controls_key = None

    def close(self) -> None:
        self._closing.set()


if __name__ == "__main__":
    sys.exit(main())
