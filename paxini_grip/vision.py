"""Camera features for the bread QA station (USB UVC camera + LED ring light).

Three measurements, all from one top-down frame (or a second frame of a cut slice):

* **Crust colour** — loaf segmented from the background, mean CIE L*a*b* and
  the browning index BI = 100 (x − 0.31) / 0.17 with
  x = (a* + 1.75 L*) / (5.645 L* + a* − 3.012 b*)  (Buera et al. / Maskan 2001).
* **Crumb cells** on a cut slice — CLAHE + adaptive threshold → dark gas cells;
  cell count, mean cell area (mm²), cell-area CV and porosity (cell area / slice area).
* **Size / shape** — largest contour: width, height (mm), area, aspect W/H, solidity.

``synthetic_crust`` / ``synthetic_crumb`` make deterministic test images so
the whole pipeline (and the dashboard) runs with no camera.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .config import CAMERA_INDEX, CAMERA_RES, MM_PER_PX, VISION_PASS_FAIL

try:
    import cv2
except ImportError:  # pragma: no cover - vision is optional on the host
    cv2 = None


def _need_cv2():
    if cv2 is None:
        raise ImportError("vision needs OpenCV: pip install opencv-python-headless")


# ---- synthetic images (mock mode) ------------------------------------------------
def synthetic_crust(browning: float = 0.6, size: Tuple[int, int] = (640, 480), aspect: float = 1.8,
                    seed: Optional[int] = 0) -> np.ndarray:
    """Top-down BGR photo: a loaf on a light grey board. browning 0 pale … 1 dark."""
    _need_cv2()
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w, 3), (205, 208, 210), np.uint8)
    img = (img + rng.normal(0, 3, img.shape)).clip(0, 255).astype(np.uint8)
    # crust colour: pale (230,200,150 RGB) -> dark brown (110,60,25 RGB)
    pale, dark = np.array([150, 200, 230.0]), np.array([25, 60, 110.0])  # BGR
    col = pale + (dark - pale) * float(np.clip(browning, 0, 1))
    ax = int(min(w * 0.40, h * 0.40 * aspect)); ay = int(ax / aspect)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (ax, ay), 0, 0, 360, 255, -1)
    shade = rng.normal(0, 8, (h, w, 1))
    yy = np.linspace(-1, 1, h)[:, None, None]
    loaf = (col + shade - 15 * yy).clip(0, 255)
    img[mask > 0] = loaf[mask > 0].astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def synthetic_crumb(uniformity: float = 0.8, n_cells: int = 260, size: Tuple[int, int] = (640, 480),
                    seed: Optional[int] = 0) -> np.ndarray:
    """Cut-slice BGR photo: cream crumb with dark gas cells; low uniformity = mixed big/small cells."""
    _need_cv2()
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w, 3), (60, 60, 60), np.uint8)
    slice_mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(slice_mask, (int(w * .1), int(h * .1)), (int(w * .9), int(h * .9)), 255, -1)
    img[slice_mask > 0] = (170, 215, 235)
    sigma = 0.15 + 0.9 * (1 - float(np.clip(uniformity, 0, 1)))
    for _ in range(n_cells):
        r = float(np.clip(rng.lognormal(np.log(5.0), sigma), 1.5, 30))
        x = int(rng.uniform(w * .1 + r, w * .9 - r)); y = int(rng.uniform(h * .1 + r, h * .9 - r))
        cv2.ellipse(img, (x, y), (int(r * rng.uniform(1, 1.6)), int(r)), float(rng.uniform(0, 180)), 0, 360,
                    (95, 125, 145), -1)
    img = (img + rng.normal(0, 4, img.shape)).clip(0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


# ---- segmentation helpers ----------------------------------------------------------
def segment_object(img_bgr: np.ndarray) -> np.ndarray:
    """Foreground mask (largest blob) — Otsu on saturation, which separates bread from a grey board."""
    _need_cv2()
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(m)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == k, 255, 0).astype(np.uint8)


def crust_colour(img_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    _need_cv2()
    mask = segment_object(img_bgr) if mask is None else mask
    if mask.sum() == 0:
        return {"vis_L": np.nan, "vis_a": np.nan, "vis_b": np.nan, "vis_browning_index": np.nan}
    lab = cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)  # true L*a*b* for float input
    L, a, b = (float(lab[:, :, i][mask > 0].mean()) for i in range(3))
    x = (a + 1.75 * L) / (5.645 * L + a - 3.012 * b)
    return {"vis_L": L, "vis_a": a, "vis_b": b, "vis_browning_index": float(100 * (x - 0.31) / 0.17)}


def crumb_cells(img_bgr: np.ndarray, mm_per_px: float = MM_PER_PX, min_cell_px: int = 6) -> Dict[str, float]:
    _need_cv2()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, slice_m = cv2.threshold(cv2.GaussianBlur(gray, (21, 21), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    slice_m = cv2.erode(slice_m, np.ones((7, 7), np.uint8))
    eq = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    cells = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8)
    cells = cv2.bitwise_and(cells, slice_m)
    cells = cv2.morphologyEx(cells, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(cells)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    areas = areas[areas >= min_cell_px]
    slice_area = float((slice_m > 0).sum())
    a_mm = areas * mm_per_px ** 2
    return {
        "vis_cell_count": float(len(areas)),
        "vis_cell_area_mm2": float(a_mm.mean()) if len(a_mm) else np.nan,
        "vis_cell_area_cv": float(a_mm.std() / a_mm.mean()) if len(a_mm) > 1 else np.nan,
        "vis_cell_density_cm2": float(len(areas) / (slice_area * mm_per_px ** 2 / 100)) if slice_area else np.nan,
        "vis_porosity": float(areas.sum() / slice_area) if slice_area else np.nan,
    }


def size_shape(img_bgr: np.ndarray, mm_per_px: float = MM_PER_PX, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    _need_cv2()
    mask = segment_object(img_bgr) if mask is None else mask
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return {k: np.nan for k in ("vis_width_mm", "vis_height_mm", "vis_area_cm2", "vis_aspect", "vis_solidity")}
    c = max(cs, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    w, h = max(w, h), min(w, h)
    area = cv2.contourArea(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    return {"vis_width_mm": float(w * mm_per_px), "vis_height_mm": float(h * mm_per_px),
            "vis_area_cm2": float(area * mm_per_px ** 2 / 100), "vis_aspect": float(w / max(h, 1)),
            "vis_solidity": float(area / hull) if hull else np.nan}


def analyse(top_bgr: Optional[np.ndarray] = None, slice_bgr: Optional[np.ndarray] = None,
            mm_per_px: float = MM_PER_PX) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if top_bgr is not None:
        m = segment_object(top_bgr)
        out.update(crust_colour(top_bgr, m))
        out.update(size_shape(top_bgr, mm_per_px, m))
    if slice_bgr is not None:
        out.update(crumb_cells(slice_bgr, mm_per_px))
    return out


def vision_pass_fail(feats: Dict[str, float]) -> Dict[str, Dict[str, object]]:
    res = {}
    for name, spec in VISION_PASS_FAIL.items():
        v = feats.get(spec["metric"])
        if v is None:
            continue
        ok = v == v and spec["lo"] <= v <= spec["hi"]
        res[name] = {"status": "pass" if ok else "fail", "metric": spec["metric"], "value": v,
                     "lo": spec["lo"], "hi": spec["hi"], "unit": spec["unit"],
                     "reason": "in band" if ok else f"{spec['metric']}={v:.3g} outside [{spec['lo']}, {spec['hi']}]"}
    return res


# ---- cameras -------------------------------------------------------------------------
@dataclass
class Frames:
    top: np.ndarray
    slice: Optional[np.ndarray] = None


class MockCamera:
    """Synthetic frames whose crust colour / crumb follow the mock SampleSpec.

    ASSUMPTION (mock only): browning ~ bread type; staling dulls/lightens the crust
    a little; crumb evenness follows ``spec.uniformity``. Real correlations must
    come from baker photos."""

    BROWNING = {"white_sandwich": 0.45, "whole_wheat": 0.7, "baguette": 0.8, "brioche": 0.6, "banh_mi": 0.65,
                "roti": 0.4}

    mm_per_px = 0.4  # synthetic 640 px frame ≈ 256 mm field of view

    def __init__(self, spec=None):
        from .bread_model import SampleSpec
        self.spec = spec or SampleSpec()

    def grab(self) -> Frames:
        s = self.spec
        seed = 0 if s.seed is None else s.seed
        br = self.BROWNING.get(s.bread_type, 0.55) - 0.1 * min(s.age_h, 96) / 96
        aspect = 1.9 if s.bread_type == "baguette" else 1.6
        return Frames(synthetic_crust(br, aspect=aspect, seed=seed),
                      synthetic_crumb(s.uniformity, seed=seed + 1))


class UsbCamera:
    mm_per_px = MM_PER_PX

    """1080p UVC camera above the platform. Fixed exposure keeps colour comparable
    run to run (the LED ring light provides all the light)."""

    def __init__(self, index: int = CAMERA_INDEX, res: Tuple[int, int] = CAMERA_RES, exposure: Optional[float] = -6):
        _need_cv2()
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0]); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
        if exposure is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual (V4L2 convention)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} not found")

    def grab(self, slice_prompt=None) -> Frames:
        for _ in range(5):  # flush stale buffered frames
            self.cap.read()
        ok, top = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        sl = None
        if slice_prompt:
            slice_prompt()  # operator swaps in the cut slice
            for _ in range(5):
                self.cap.read()
            ok, sl = self.cap.read()
        return Frames(top, sl if ok else None)

    def close(self):
        self.cap.release()
