"""Wearable glove (board 2 on a wrist strap, one GEN4 tip on the thumb pad, one on the index pad).

The wearer pinches a slice between the two tips. The laptop beeps when the mean tip force reaches the target
(default 1 N); the wearer keeps the squeeze for ``hold_s`` seconds, then lets go. Nothing here depends on how deep
the hand squeezed, because the hand has no position sensor. The features are read *at the moment the target force
is reached* (contact patch, time to reach it) and *during the hold* (force relaxation), plus the shape of the
release. See docs/glove_design.md and experiments/glove_vs_rig/ for the simulation that motivates the choices.

Everything is plain numpy so the same functions run on live frames, on mock squeezes and inside the simulation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FRESHNESS_CLASSES, TIPS_PER_BOARD

NAN = float("nan")

GLOVE_TARGET_N = 1.0     # beep when the mean tip force reaches this
GLOVE_HOLD_S = 2.0       # hold after the beep before letting go
GLOVE_CONTACT_N = 0.1    # contact threshold (same as the rig)

# Features fed to the classifier (all strictly positive or logged before use).
GLOVE_FEATURES: List[str] = ["glove_t_rise_s", "glove_patch_spread_mm", "glove_patch_n", "glove_overshoot",
                             "glove_relax_ratio", "glove_unload_shape"]
# Subset that needs the taxel map (needs a fine taxel LSB to be useful, see docs/glove_design.md)
GLOVE_PATCH_FEATURES = ("glove_patch_spread_mm", "glove_patch_n")


@dataclass(frozen=True)
class GloveConfig:
    target_n: float = GLOVE_TARGET_N
    hold_s: float = GLOVE_HOLD_S
    contact_n: float = GLOVE_CONTACT_N
    timeout_s: float = 45.0           # give up if the target force is never reached
    min_rise_s: float = 1.0           # faster than this = "too fast" (hand is far from a controlled squeeze)
    max_rise_s: float = 12.0          # slower than this = "too slow"
    max_overshoot: float = 2.5        # peak / target above this = "pressed past the beep"
    max_imbalance: float = 0.35       # |F_thumb - F_index| / mean during the squeeze (series force: should match)
    taxel_min_n: float = 0.03         # a taxel counts as loaded above this (below the 1-LSB step, rejects mock noise)


def _trapz(y, x) -> float:
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


# ---------------------------------------------------------------------------------------------------------------
# Live state machine
# ---------------------------------------------------------------------------------------------------------------
class SqueezeTracker:
    """Causal state machine fed one frame at a time. States: idle -> closing -> hold -> release -> done.

    ``update`` returns the events raised by this frame: ``contact``, ``beep`` (target force reached: play the
    sound, the wearer holds), ``release`` (hold time over: let go) and ``done`` (force back to zero).
    The taxel frame at the beep sample is kept, so the patch features are available without storing every frame.
    """

    def __init__(self, cfg: GloveConfig = GloveConfig()):
        self.cfg = cfg
        self.state = "idle"
        self.t_contact = self.t_beep = None
        self.i = -1
        self.i_beep: Optional[int] = None
        self.beep_taxels: Optional[np.ndarray] = None
        self._above = 0
        self._below = 0
        self.t0: Optional[float] = None

    def update(self, t: float, fz: Sequence[float], taxels: Optional[np.ndarray] = None) -> List[str]:
        self.i += 1
        f = float(np.mean(fz))
        if self.t0 is None:
            self.t0 = t
        ev: List[str] = []
        c = self.cfg
        if self.state == "idle":
            self._above = self._above + 1 if f >= c.contact_n else 0
            if self._above >= 2:
                self.state, self.t_contact = "closing", t
                ev.append("contact")
        elif self.state == "closing":
            if f >= c.target_n:
                self.state, self.t_beep, self.i_beep = "hold", t, self.i
                self.beep_taxels = None if taxels is None else np.array(taxels, dtype=float)
                ev.append("beep")
            elif t - self.t_contact > c.timeout_s:
                self.state = "done"
                ev.append("timeout")
        elif self.state == "hold":
            if t - self.t_beep >= c.hold_s:
                self.state = "release"
                ev.append("release")
        elif self.state == "release":
            self._below = self._below + 1 if f < c.contact_n else 0
            if self._below >= 2:
                self.state = "done"
                ev.append("done")
        return ev


def find_beep(t: np.ndarray, fz: np.ndarray, cfg: GloveConfig = GloveConfig()) -> Tuple[Optional[int], Optional[int]]:
    """Offline version of the tracker: (index of first contact, index of the beep) for a recording."""
    f = np.asarray(fz, dtype=float)
    f = f.mean(axis=1) if f.ndim == 2 else f
    above = f >= cfg.contact_n
    ic = next((i for i in range(len(f) - 1) if above[i] and above[i + 1]), None)
    if ic is None:
        return None, None
    ib = next((i for i in range(ic, len(f)) if f[i] >= cfg.target_n), None)
    return ic, ib


# ---------------------------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------------------------
def patch_features(taxels: Optional[np.ndarray], xy: np.ndarray, min_n: float = 0.03) -> Dict[str, float]:
    """Contact patch from one taxel frame ``(S, A)`` (newtons per taxel) and taxel coordinates ``(A, 2)`` in mm.

    * ``glove_patch_n``: taxels reading above ``min_n``, mean over the tips.
    * ``glove_patch_area_mm2``: that count times the mean cell area (bounding box / A).
    * ``glove_patch_spread_mm``: force-weighted RMS distance from the force centroid, mean over the tips.
    """
    out = {"glove_patch_n": NAN, "glove_patch_area_mm2": NAN, "glove_patch_spread_mm": NAN}
    if taxels is None:
        return out
    tx = np.atleast_2d(np.asarray(taxels, dtype=float))
    xy = np.asarray(xy, dtype=float)
    cell = float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]) / len(xy))
    cnt, spr = [], []
    for v in tx:
        v = np.nan_to_num(v)
        m = v > min_n
        cnt.append(int(m.sum()))
        if m.sum() == 0:
            spr.append(0.0)
            continue
        w = v[m]
        p = xy[m]
        c = (w[:, None] * p).sum(0) / w.sum()
        spr.append(float(np.sqrt((w * ((p - c) ** 2).sum(1)).sum() / w.sum())))
    out["glove_patch_n"] = float(np.mean(cnt))
    out["glove_patch_area_mm2"] = out["glove_patch_n"] * cell
    out["glove_patch_spread_mm"] = float(np.mean(spr))
    return out


def trace_features(t: np.ndarray, fz: np.ndarray, cfg: GloveConfig = GloveConfig()) -> Dict[str, float]:
    """Force-trace features of one squeeze. ``fz`` is ``(n, S)`` (both tips) or ``(n,)``. None needs position."""
    nan_out = {"glove_t_rise_s": NAN, "glove_peak_n": NAN, "glove_overshoot": NAN, "glove_relax_ratio": NAN,
               "glove_relax_rate_s": NAN, "glove_unload_shape": NAN, "glove_balance": NAN, "glove_beep_t_s": NAN}
    t = np.asarray(t, dtype=float)
    F = np.asarray(fz, dtype=float)
    f = F.mean(axis=1) if F.ndim == 2 else F
    ic, ib = find_beep(t, f, cfg)
    if ib is None:
        return nan_out
    out = dict(nan_out)
    tb = t[ib]
    out["glove_beep_t_s"] = float(tb - t[0])
    out["glove_t_rise_s"] = float(tb - t[ic])
    # peak just after the beep (the wearer keeps going for their reaction time)
    win = (t >= tb) & (t <= tb + 1.0)
    kp = int(np.flatnonzero(win)[np.argmax(f[win])])
    fp = float(f[kp])
    out["glove_peak_n"] = fp
    out["glove_overshoot"] = fp / cfg.target_n
    # relaxation over the hold: level at the end of the hold window relative to the peak
    t_end = tb + cfg.hold_s
    if t[-1] >= t_end:
        we = (t >= t_end - 0.15) & (t <= t_end)
        if we.any() and fp > 0:
            f_end = float(f[we].mean())
            out["glove_relax_ratio"] = f_end / fp
            seg = np.arange(kp, int(np.flatnonzero(we)[-1]) + 1)
            seg = seg[f[seg] > 0.05]
            if len(seg) >= 5 and t[seg[-1]] - t[seg[0]] > 0.5:
                out["glove_relax_rate_s"] = float(-np.polyfit(t[seg], np.log(f[seg]), 1)[0])
            # release: shape of the final decline from 0.9 x hold level to contact loss
            after = np.arange(int(np.flatnonzero(we)[0]), len(f))
            lost = after[f[after] < cfg.contact_n]
            if len(lost) and f_end > 0:
                j1 = int(lost[0])
                pre = np.arange(kp, j1 + 1)
                j0 = int(pre[f[pre] >= 0.9 * f_end][-1]) if (f[pre] >= 0.9 * f_end).any() else kp
                if t[j1] - t[j0] >= 0.1 and f[j0] > 0:
                    out["glove_unload_shape"] = _trapz(f[j0:j1 + 1], t[j0:j1 + 1]) / (f[j0] * (t[j1] - t[j0]))
    if F.ndim == 2 and F.shape[1] >= 2:
        w = (t >= tb) & (t <= tb + 0.5)
        m = F[w].mean(axis=0)
        out["glove_balance"] = float(abs(m[0] - m[1]) / max(m.mean(), 1e-6))
    return out


def analyze_squeeze(t: np.ndarray, fz: np.ndarray, taxels: Optional[np.ndarray], xy: np.ndarray,
                    cfg: GloveConfig = GloveConfig()) -> Dict[str, float]:
    """All features of one recorded squeeze. ``taxels`` is ``(n, S, A)`` or ``None`` (then no patch features)."""
    feats = trace_features(t, fz, cfg)
    _, ib = find_beep(np.asarray(t), np.asarray(fz), cfg)
    tx = None if (taxels is None or ib is None) else np.asarray(taxels)[ib]
    feats.update(patch_features(tx, xy, cfg.taxel_min_n))
    return feats


def quality_flags(feats: Dict[str, float], cfg: GloveConfig = GloveConfig()) -> List[str]:
    """Reasons to redo a squeeze (empty list = usable). Wording is what the live display shows the wearer."""
    flags = []
    tr = feats.get("glove_t_rise_s", NAN)
    if tr != tr:
        return ["target force not reached, squeeze harder"]
    if tr < cfg.min_rise_s:
        flags.append(f"too fast ({tr:.1f} s to the beep, aim for {cfg.min_rise_s:.0f}-{cfg.max_rise_s:.0f} s): squeeze slowly")
    if tr > cfg.max_rise_s:
        flags.append(f"too slow ({tr:.1f} s to the beep): squeeze a little quicker")
    ov = feats.get("glove_overshoot", NAN)
    if ov == ov and ov > cfg.max_overshoot:
        flags.append(f"pressed past the beep ({ov:.1f}x the target): stop as soon as you hear it")
    rr = feats.get("glove_relax_ratio", NAN)
    if rr != rr:
        flags.append("hold too short: keep squeezing until told to release")
    bal = feats.get("glove_balance", NAN)
    if bal == bal and bal > cfg.max_imbalance:
        flags.append("tips unevenly loaded: keep thumb and index pads flat against the slice")
    return flags


# ---------------------------------------------------------------------------------------------------------------
# Mock hand (BreadModel driven by a human-like closing trajectory) for the demo, tests and the CLI
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class MockHand:
    """One wearer: closing speed of the two tips together, reaction time to the beep, and release speed."""
    speed_mm_s: float = 2.0
    react_s: float = 0.25
    release_mm_s: float = 3.0
    hold_s: float = GLOVE_HOLD_S
    decel_s: float = 0.15
    hz: float = 83.3


def _trajectory(t: np.ndarray, hand: MockHand, t_beep: Optional[float]) -> np.ndarray:
    """Closing distance (mm) of the pair. Constant speed until beep + reaction, short stop, hold, release."""
    d = np.zeros_like(t)
    if t_beep is None:
        return hand.speed_mm_s * t
    t_stop = t_beep + hand.react_s
    t_hold_end = t_beep + hand.hold_s
    dt = np.diff(t, prepend=t[0])
    v = np.where(t < t_stop, hand.speed_mm_s, hand.speed_mm_s * np.clip(1 - (t - t_stop) / hand.decel_s, 0, 1))
    d = np.cumsum(v * dt)
    d_stop = float(d[np.searchsorted(t, t_stop + hand.decel_s) - 1]) if t[-1] > t_stop + hand.decel_s else float(d[-1])
    rel = t >= t_hold_end
    d = np.where(t < t_stop + hand.decel_s, d, d_stop)
    d = np.where(rel, np.clip(d_stop - hand.release_mm_s * (t - t_hold_end), -1.0, None), d)
    return d


def mock_squeeze(spec=None, hand: Optional[MockHand] = None, cfg: GloveConfig = GloveConfig(),
                 taxel_lsb_n: Optional[float] = None, seed: int = 0):
    """Simulate one pinch squeeze with ``BreadModel`` (both tips on the same slice). Returns a ``SensorBatch``.

    Closed loop: the beep time is found from the simulated force, then the wearer keeps closing for their reaction
    time, holds ``hold_s`` and releases. The resultant is quantised to the GEN4 0.05 N; taxels are left unquantised
    unless ``taxel_lsb_n`` is given (the real taxel scale is unverified, see docs/glove_design.md).
    """
    from .bread_model import BreadModel, SampleSpec, frame_times
    from .gen import active_profile
    from .sensor import SensorBatch

    spec = spec or SampleSpec(seed=seed)
    if spec.seed is None:
        spec = SampleSpec(**{**spec.__dict__, "seed": seed})
    hand = hand or MockHand()
    prof = active_profile()
    rng = np.random.default_rng(spec.seed + 11)

    def run(horizon_s: float, t_beep: Optional[float]):
        model = BreadModel(spec, TIPS_PER_BOARD)
        t = frame_times(0.0, horizon_s, rng=np.random.default_rng(spec.seed + 5), hz=hand.hz, jitter_s=0.001)
        delta = _trajectory(t, hand, t_beep)
        # each tip indents half of the closing distance; surface_mm is the rig coordinate of the top surface
        out = model.simulate(t, spec.surface_mm + 0.5 * delta, quantize=False)
        return t, out

    t1, o1 = run(30.0, None)
    fz1 = np.round(o1["fz"] / prof.resultant_lsb_n) * prof.resultant_lsb_n
    _, ib = find_beep(t1, fz1, cfg)
    if ib is None:
        raise RuntimeError("mock squeeze never reached the target force; lower the target or speed up the hand")
    t_beep = float(t1[ib])
    horizon = t_beep + hand.hold_s + 1.0 + 0.5 * (t_beep / max(hand.speed_mm_s, 0.3)) + 4.0
    t, out = run(horizon, t_beep)
    fz = np.clip(np.round(out["fz"] / prof.resultant_lsb_n) * prof.resultant_lsb_n, 0, None)
    tax = out["taxels_fz"]
    if taxel_lsb_n:
        tax = np.clip(np.round(tax / taxel_lsb_n) * taxel_lsb_n, 0, 25.5)
    else:
        tax = np.clip(tax, 0, None)
    tax = tax * (fz[:, :, None] > 0)
    z = np.zeros_like(fz)
    return SensorBatch(t, z, z.copy(), fz, tax, ["thumb", "index"])


# ---------------------------------------------------------------------------------------------------------------
# Live capture
# ---------------------------------------------------------------------------------------------------------------
def capture_squeeze(reader, cfg: GloveConfig = GloveConfig(), on_event: Optional[Callable[[str, float], None]] = None,
                    poll_s: float = 0.01, clock: Callable[[], float] = time.monotonic,
                    sleep: Callable[[float], None] = time.sleep):
    """Feed live frames from ``reader`` (anything with ``latest(seconds)``) to a tracker until the squeeze is done.

    ``on_event(name, t)`` is called for contact / beep / release / done; the CLI rings the terminal bell on
    ``beep`` and again on ``release``. Returns the recorded ``SensorBatch``.
    """
    from .sensor import SensorBatch

    tracker = SqueezeTracker(cfg)
    rows_t, rows_f, rows_tax = [], [], []
    last_t = -np.inf
    t_start = clock()
    while tracker.state != "done" and clock() - t_start < cfg.timeout_s + cfg.hold_s + 10:
        b = reader.latest(0.25)
        for k in range(len(b)):
            if b.t[k] <= last_t:
                continue
            last_t = float(b.t[k])
            rows_t.append(last_t)
            rows_f.append(b.fz[k])
            rows_tax.append(b.taxels_fz[k])
            for ev in tracker.update(last_t, b.fz[k], b.taxels_fz[k]):
                if on_event:
                    on_event(ev, last_t)
        sleep(poll_s)
    if not rows_t:
        return SensorBatch.empty(TIPS_PER_BOARD)
    z = np.zeros((len(rows_t), len(rows_f[0])))
    return SensorBatch(np.array(rows_t), z, z.copy(), np.array(rows_f), np.array(rows_tax), list(getattr(reader, "modules", [])))


def average_features(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Mean of each feature over several squeezes (nan-aware). The demo uses 3 squeezes per sample."""
    keys = {k for r in rows for k in r}
    out = {}
    for k in sorted(keys):
        v = np.array([r.get(k, NAN) for r in rows], dtype=float)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else NAN
    return out


# ---------------------------------------------------------------------------------------------------------------
# Classifier + live verdict
# ---------------------------------------------------------------------------------------------------------------
def feature_transform(name: str, v):
    """Variable change applied before the classifier: log for positive scales, log1p for the patch counts (which can
    be zero), identity for the two ratios already in (0, 1)."""
    v = np.asarray(v, dtype=float)
    if name in ("glove_relax_ratio", "glove_unload_shape"):
        return v
    if name in GLOVE_PATCH_FEATURES:
        return np.log1p(np.clip(v, 0, None))
    return np.log(np.clip(v, 1e-3, None))


def _log_matrix(df, features: Sequence[str]) -> np.ndarray:
    return np.column_stack([feature_transform(f, df[f]) for f in features])


class GloveClassifier:
    """LDA on glove features -> freshness class (fresh / day_old / stale). Mock-trained until real data exists."""

    def __init__(self, features: Sequence[str] = tuple(GLOVE_FEATURES)):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.features = list(features)
        self.pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                  LinearDiscriminantAnalysis())

    def fit(self, df, labels) -> "GloveClassifier":
        self.pipe.fit(_log_matrix(df, self.features), np.asarray(labels))
        return self

    def predict_one(self, feats: Dict[str, float]) -> Tuple[str, Dict[str, float]]:
        import pandas as pd
        X = _log_matrix(pd.DataFrame([{f: feats.get(f, NAN) for f in self.features}]), self.features)
        p = self.pipe.predict_proba(X)[0]
        cls = list(self.pipe.classes_)
        return cls[int(np.argmax(p))], {c: float(x) for c, x in zip(cls, p)}

    def save(self, path: str | Path) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "GloveClassifier":
        import joblib
        return joblib.load(path)


def mock_glove_dataset(n_per_class: int = 30, seed: int = 0, cfg: GloveConfig = GloveConfig(),
                       taxel_lsb_n: Optional[float] = None, squeezes: int = 1):
    """Simulate labelled squeezes by random wearers on fresh / day-old / stale mock slices (pandas DataFrame)."""
    import pandas as pd
    from .bread_model import SampleSpec
    from .config import freshness_from_age
    from .taxels import taxel_xy

    rng = np.random.default_rng(seed)
    xy = taxel_xy()
    ages = {"fresh": (1, 20), "day_old": (26, 46), "stale": (52, 100)}
    rows = []
    for label in FRESHNESS_CLASSES:
        for k in range(n_per_class):
            spec = SampleSpec(sample_id=f"g-{label}-{k}", age_h=float(rng.uniform(*ages[label])),
                              seed=int(rng.integers(1 << 30)))
            assert freshness_from_age(spec.age_h) == label
            fs = []
            for _ in range(squeezes):
                hand = MockHand(speed_mm_s=float(np.exp(rng.normal(np.log(2.2), 0.35))),
                                react_s=float(np.clip(rng.normal(0.28, 0.07), 0.12, 0.5)),
                                release_mm_s=float(np.exp(rng.normal(np.log(3.0), 0.3))))
                b = mock_squeeze(spec, hand, cfg, taxel_lsb_n)
                fs.append(analyze_squeeze(b.t, b.fz, b.taxels_fz, xy, cfg))
            rows.append({"label": label, "age_h": spec.age_h, **average_features(fs)})
    return pd.DataFrame(rows)


def glove_verdict(feats: Dict[str, float], clf: Optional[GloveClassifier] = None,
                  cfg: GloveConfig = GloveConfig()) -> Dict[str, object]:
    """Live verdict: ``retry`` (with reasons) if the squeeze was not usable, else pass / fail from the classifier.

    pass = predicted fresh or day_old, fail = predicted stale (same bands as the rig: fresh..1-day passes).
    Without a classifier only the quality check runs.
    """
    flags = quality_flags(feats, cfg)
    if flags:
        return {"status": "retry", "label": None, "proba": {}, "reasons": flags}
    if clf is None:
        return {"status": "n/a", "label": None, "proba": {}, "reasons": ["no model loaded"]}
    label, proba = clf.predict_one(feats)
    return {"status": "fail" if label == "stale" else "pass", "label": label, "proba": proba,
            "reasons": [f"classified {label} ({proba[label]:.0%})"]}
