"""Orchestrates rig + sensors: find the surface, run a test, sync, extract, log."""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from . import features as feat
from .bread_model import BreadModel, SampleSpec
from .config import CONTACT_THRESHOLD_N, PRE_TRAVEL_MM, SAMPLE_THICKNESS_MM
from .logging_io import SampleMeta, save_recording
from .qa_protocols import PANEL, PROTOCOLS
from .rig import MockRig, RigBase, RigSample
from .sensor import MockSensorReader
from .sync import merge


@dataclass
class TestResult:
    test: str
    command: str
    df: pd.DataFrame
    features: Dict[str, float]
    paths: Dict[str, Path] = field(default_factory=dict)


class Session:
    def __init__(self, rig: RigBase, sensor, out_dir: str | Path = "data/sessions",
                 pre_travel_mm: float = PRE_TRAVEL_MM, surface_hint_mm: Optional[float] = None,
                 save: bool = True):
        self.rig, self.sensor = rig, sensor
        self.out_dir = Path(out_dir)
        self.pre = pre_travel_mm
        self.surface_hint = surface_hint_mm
        self.surface_mm: Optional[float] = None
        self.save = save
        self.is_mock = isinstance(rig, MockRig)

    # ---- construction ------------------------------------------------------------
    @classmethod
    def mock(cls, spec: Optional[SampleSpec] = None, **kw) -> "Session":
        spec = spec or SampleSpec()
        rig = MockRig()
        sensor = MockSensorReader(rig, BreadModel(spec))
        s = cls(rig, sensor, **kw)
        s.spec = spec
        return s

    def load_mock_sample(self, spec: SampleSpec):
        """Mock only: put a new (simulated) sample on the platform."""
        self.spec = spec
        self.sensor.set_model(BreadModel(spec))
        self.surface_mm = None

    def fresh_spot(self):
        """Mock: simulate moving the same loaf to an untouched spot."""
        if self.is_mock:
            self.sensor.set_model(BreadModel(self.spec))

    # ---- positioning ---------------------------------------------------------------
    def find_surface(self, coarse_step: float = 1.0, fine_step: float = 0.1, max_mm: float = 75.0,
                     thr: float = CONTACT_THRESHOLD_N) -> float:
        """Step down until any fingertip reads >= thr; return the surface position (mm)."""
        rig = self.rig
        if self.is_mock and not rig.homed:
            rig.home()
        start = rig.position()
        if self.surface_hint is not None:
            start = max(start, self.surface_hint - 5.0)
            rig.move_to(start, 10.0)

        def touching() -> bool:
            return float(np.nanmax(self.sensor.read_static_fz())) >= thr - 1e-9

        if touching():
            raise RuntimeError("sensor already loaded at start position: raise the probe or re-calibrate")
        pos = start
        while pos < max_mm and not touching():
            pos = min(pos + coarse_step, max_mm)
            rig.move_to(pos, 10.0)
        if pos >= max_mm:
            raise RuntimeError("no surface found within travel")
        pos = max(pos - coarse_step - 1.0, start)
        rig.move_to(pos, 5.0)
        while pos < max_mm and not touching():
            pos += fine_step
            rig.move_to(pos, 2.0)
        self.surface_mm = pos - fine_step / 2
        return self.surface_mm

    def prepare(self):
        """Home if needed, find the surface, park pre_travel above it, settle."""
        if self.is_mock and not self.rig.homed:
            self.rig.home()
        surf = self.find_surface()
        self.rig.move_to(max(surf - self.pre, 0.0), 5.0)
        if self.is_mock:
            self.rig.idle(2.0)  # let the simulated crumb recover from the touch
            self.fresh_spot()
        else:
            time.sleep(1.0)

    # ---- tests ---------------------------------------------------------------------
    def run_test(self, test: str, meta: SampleMeta, on_sample: Optional[Callable[[RigSample], None]] = None,
                 prepare: bool = True) -> TestResult:
        proto = PROTOCOLS[test]
        if prepare:
            self.prepare()
        cmd = proto.build(meta.thickness_mm, self.pre)
        self.sensor.start_capture()
        try:
            rig_samples = self.rig.execute(cmd, on_sample=on_sample)
        finally:
            batch = self.sensor.stop_capture()
        df = merge(rig_samples, batch)
        f = feat.extract(test, df, meta.thickness_mm)
        res = TestResult(test, cmd, df, f)
        if self.save:
            res.paths = save_recording(df, meta, test, f, self.out_dir)
        return res

    def run_panel(self, meta: SampleMeta, between: Optional[Callable[[str], None]] = None) -> Dict[str, TestResult]:
        """Standard per-sample panel (TPA + relaxation) used for the ML features.
        ``between(test)`` is called before each test so an operator can move the
        sample to a fresh spot (hardware); the mock does it automatically."""
        out = {}
        for t in PANEL:
            if between:
                between(t)
            out[t] = self.run_test(t, meta)
        return out

    # ---- board 2: squeeze on the servo gripper --------------------------------------
    gripper = None  # hardware: set to gripper.SerialGripper(rig, board2_reader)
    camera = None   # hardware: set to vision.UsbCamera()

    def run_squeeze(self, meta: SampleMeta, **kw) -> TestResult:
        from .gripper import MockGripper
        g = MockGripper(self.spec) if self.is_mock else self.gripper
        if g is None:
            raise RuntimeError("no gripper configured (Session.gripper = SerialGripper(rig, board2_reader))")
        df = g.squeeze(**kw)
        f = feat.extract("squeeze", df, meta.thickness_mm)
        res = TestResult("squeeze", "GRIP/GHOLD/RELEASE", df, f)
        if self.save:
            res.paths = save_recording(df, meta, "squeeze", f, self.out_dir)
        return res

    # ---- vision ------------------------------------------------------------------------
    def capture_vision(self, slice_prompt=None):
        """Grab top (+ cut slice) frames and return (features, frames)."""
        from .vision import MockCamera, analyse
        cam = MockCamera(self.spec) if self.is_mock else self.camera
        if cam is None:
            raise RuntimeError("no camera configured (Session.camera = vision.UsbCamera())")
        fr = cam.grab() if self.is_mock else cam.grab(slice_prompt)
        return analyse(fr.top, fr.slice, cam.mm_per_px), fr

    def close(self):
        for x in (self.sensor, self.rig, self.camera):
            if x is None:
                continue
            try:
                x.close()
            except Exception:
                pass


def panel_features(results: Dict[str, TestResult]) -> Dict[str, float]:
    f: Dict[str, float] = {}
    for r in results.values():
        f.update(r.features)
    return f


def meta_from_spec(spec: SampleSpec, baker_rating: Optional[int] = None, notes: str = "") -> SampleMeta:
    return SampleMeta(sample_id=spec.sample_id, bread_type=spec.bread_type, age_h=spec.age_h,
                      baker_rating=baker_rating, notes=notes, product=spec.product,
                      side="crust" if spec.crust else "crumb", thickness_mm=spec.thickness_mm, source="mock")
