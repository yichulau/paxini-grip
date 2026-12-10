"""Wearable glove: beep tracker, features, quality flags, mock hand, live capture, classifier, CLI."""
import numpy as np
import pytest

from paxini_grip.bread_model import SampleSpec
from paxini_grip.gen import set_generation
from paxini_grip.glove import (GloveClassifier, GloveConfig, MockHand, SqueezeTracker, analyze_squeeze, average_features,
                               capture_squeeze, find_beep, glove_verdict, mock_glove_dataset, mock_squeeze,
                               patch_features, quality_flags, trace_features)
from paxini_grip.sensor import SensorBatch
from paxini_grip.taxels import taxel_xy

HZ = 83.3


@pytest.fixture(autouse=True)
def gen4():
    set_generation(4)


def synthetic(rise_s=3.0, tau=3.0, g=0.5, hold_s=2.0, peak=1.1, react_s=0.25, release_s=0.6):
    """Force ramp to 1 N, 0.25 s of overshoot to ``peak``, exponential relaxation, linear release. Both tips equal."""
    t = np.arange(0, rise_s + react_s + hold_s + release_s + 1.0, 1 / HZ)
    f = np.zeros_like(t)
    t0 = 0.5
    for k, tk in enumerate(t):
        if tk < t0:
            f[k] = 0.0
        elif tk < t0 + rise_s:
            f[k] = 1.0 * ((tk - t0) / rise_s) ** 1.0
        elif tk < t0 + rise_s + react_s:
            f[k] = 1.0 + (peak - 1.0) * (tk - t0 - rise_s) / react_s
        else:
            f[k] = np.nan
    tb = t0 + rise_s
    tp = tb + react_s
    t_rel = tb + hold_s
    for k, tk in enumerate(t):
        if np.isnan(f[k]):
            if tk < t_rel:
                f[k] = peak * ((1 - g) + g * np.exp(-(tk - tp) / tau))
            else:
                f_rel = peak * ((1 - g) + g * np.exp(-(t_rel - tp) / tau))
                f[k] = max(f_rel * (1 - (tk - t_rel) / release_s), 0.0)
    return t, np.stack([f, f], axis=1)


def test_tracker_event_order_on_synthetic_squeeze():
    t, F = synthetic()
    tr = SqueezeTracker()
    events = []
    for k in range(len(t)):
        events += [(e, t[k]) for e in tr.update(t[k], F[k])]
    names = [e for e, _ in events]
    assert names == ["contact", "beep", "release", "done"]
    t_beep = dict(events)["beep"]
    assert abs(t_beep - (0.5 + 3.0)) < 0.1
    assert abs(dict(events)["release"] - t_beep - 2.0) < 0.05          # hold_s after the beep


def test_find_beep_matches_tracker():
    t, F = synthetic()
    ic, ib = find_beep(t, F)
    assert F[ib].mean() >= 1.0 > F[ib - 1].mean()
    assert t[ic] < t[ib]


def test_trace_features_recover_known_relaxation_and_rise():
    g, tau, peak = 0.5, 3.0, 1.1
    t, F = synthetic(g=g, tau=tau, peak=peak)
    f = trace_features(t, F)
    assert f["glove_t_rise_s"] == pytest.approx(2.7, abs=0.1)     # contact (0.1 N) is 10 % into the linear ramp
    assert f["glove_peak_n"] == pytest.approx(peak, abs=0.02)
    assert f["glove_overshoot"] == pytest.approx(peak, abs=0.02)
    # at hold end: (1-g) + g exp(-(hold - react)/tau) of the peak
    expect = (1 - g) + g * np.exp(-(2.0 - 0.25) / tau)
    assert f["glove_relax_ratio"] == pytest.approx(expect, abs=0.03)
    assert f["glove_relax_rate_s"] > 0
    assert 0.0 < f["glove_unload_shape"] < 1.0
    assert f["glove_balance"] == pytest.approx(0.0, abs=1e-9)


def test_stiffer_relaxation_gives_lower_ratio():
    a = trace_features(*synthetic(g=0.3))["glove_relax_ratio"]
    b = trace_features(*synthetic(g=0.6))["glove_relax_ratio"]
    assert b < a


def test_no_beep_gives_nan_and_a_message():
    t = np.arange(0, 5, 1 / HZ)
    F = np.stack([np.minimum(t * 0.1, 0.5)] * 2, axis=1)           # never reaches 1 N
    f = trace_features(t, F)
    assert np.isnan(f["glove_t_rise_s"])
    assert quality_flags(f) == ["target force not reached, squeeze harder"]


def test_quality_flags_fast_overshoot_and_short_hold():
    t, F = synthetic(rise_s=0.4, peak=1.0 * 3.0)
    flags = quality_flags(trace_features(t, F))
    text = " ".join(flags)
    assert "too fast" in text and "pressed past the beep" in text
    t, F = synthetic()
    f = trace_features(t[: int(4.0 * HZ)], F[: int(4.0 * HZ)])      # recording cut off before the hold ends
    assert "hold too short" in " ".join(quality_flags(f))
    assert quality_flags(trace_features(*synthetic())) == []


def test_patch_features_count_spread_and_empty():
    xy = taxel_xy()
    tax = np.zeros((2, len(xy)))
    centre = np.argsort(np.hypot(*xy.T))[:5]
    tax[:, centre] = 0.2
    p = patch_features(tax, xy)
    assert p["glove_patch_n"] == 5 and p["glove_patch_area_mm2"] > 0
    wide = np.zeros((2, len(xy)))
    wide[:, np.argsort(np.hypot(*xy.T))[:40]] = 0.2
    assert patch_features(wide, xy)["glove_patch_spread_mm"] > p["glove_patch_spread_mm"]
    assert patch_features(np.zeros((2, len(xy))), xy)["glove_patch_n"] == 0
    assert np.isnan(patch_features(None, xy)["glove_patch_n"])


def test_mock_squeeze_stale_reaches_target_sooner_than_fresh():
    cfg, xy = GloveConfig(), taxel_xy()
    t_rise = {}
    for name, age in (("fresh", 3.0), ("stale", 80.0)):
        b = mock_squeeze(SampleSpec(age_h=age, seed=11), MockHand(speed_mm_s=2.0), cfg)
        f = analyze_squeeze(b.t, b.fz, b.taxels_fz, xy, cfg)
        t_rise[name] = f["glove_t_rise_s"]
        assert f["glove_overshoot"] < 1.5 and not np.isnan(f["glove_relax_ratio"])
    assert t_rise["stale"] < t_rise["fresh"]


def test_mock_squeeze_is_deterministic_and_honours_the_hand():
    spec = SampleSpec(age_h=30.0, seed=3)
    a = mock_squeeze(spec, MockHand(speed_mm_s=2.0))
    b = mock_squeeze(spec, MockHand(speed_mm_s=2.0))
    assert np.array_equal(a.fz, b.fz)
    fast = mock_squeeze(spec, MockHand(speed_mm_s=5.0, react_s=0.4))
    f_fast = trace_features(fast.t, fast.fz)
    f_slow = trace_features(a.t, a.fz)
    assert f_fast["glove_t_rise_s"] < f_slow["glove_t_rise_s"]
    assert f_fast["glove_overshoot"] > f_slow["glove_overshoot"]


class ReplayReader:
    """Plays a SensorBatch back on a fake clock, exposing the ``latest(seconds)`` the live reader has."""

    def __init__(self, batch):
        self.b, self.now, self.modules = batch, float(batch.t[0]), batch.modules

    def clock(self):
        return self.now

    def sleep(self, dt):
        self.now += dt

    def latest(self, seconds=2.0):
        m = (self.b.t <= self.now) & (self.b.t >= self.now - seconds)
        return SensorBatch(self.b.t[m], self.b.fx[m], self.b.fy[m], self.b.fz[m], self.b.taxels_fz[m], self.b.modules)


def test_capture_squeeze_live_events_and_features():
    b = mock_squeeze(SampleSpec(age_h=30.0, seed=2), MockHand())
    rd = ReplayReader(b)
    ev = []
    got = capture_squeeze(rd, on_event=lambda e, t: ev.append(e), clock=rd.clock, sleep=rd.sleep)
    assert ev == ["contact", "beep", "release", "done"]
    f = analyze_squeeze(got.t, got.fz, got.taxels_fz, taxel_xy())
    ref = analyze_squeeze(b.t, b.fz, b.taxels_fz, taxel_xy())
    assert f["glove_t_rise_s"] == pytest.approx(ref["glove_t_rise_s"], abs=0.05)
    assert f["glove_relax_ratio"] == pytest.approx(ref["glove_relax_ratio"], abs=0.02)


def test_average_features_ignores_nan():
    a = {"x": 1.0, "y": float("nan")}
    b = {"x": 3.0, "y": 2.0}
    out = average_features([a, b])
    assert out["x"] == 2.0 and out["y"] == 2.0


@pytest.fixture(scope="module")
def mock_clf():
    set_generation(4)
    df = mock_glove_dataset(30, seed=0)
    return GloveClassifier().fit(df, df["label"]), df


def test_classifier_generalises_on_mock_squeezes(mock_clf):
    clf, _ = mock_clf
    test = mock_glove_dataset(10, seed=99)
    pred = [clf.predict_one(r.to_dict())[0] for _, r in test.iterrows()]
    acc = np.mean(np.array(pred) == test["label"].to_numpy())
    assert acc >= 0.8


def test_verdict_pass_fail_and_retry(mock_clf):
    clf, df = mock_clf
    fresh = df[df.label == "fresh"].iloc[0].to_dict()
    stale = df[df.label == "stale"].iloc[0].to_dict()
    assert glove_verdict(fresh, clf)["status"] == "pass"
    assert glove_verdict(stale, clf)["status"] == "fail"
    bad = dict(fresh, glove_t_rise_s=0.3)
    v = glove_verdict(bad, clf)
    assert v["status"] == "retry" and "too fast" in v["reasons"][0]
    assert glove_verdict(fresh, None)["status"] == "n/a"


def test_classifier_save_load_roundtrip(mock_clf, tmp_path):
    clf, df = mock_clf
    clf.save(tmp_path / "g.joblib")
    again = GloveClassifier.load(tmp_path / "g.joblib")
    row = df.iloc[0].to_dict()
    assert again.predict_one(row)[0] == clf.predict_one(row)[0]


def test_cli_glove_mock(capsys, tmp_path):
    from paxini_grip.cli import main
    rc = main(["glove", "--mock", "--age-h", "80", "--train-mock", "10", "--out", str(tmp_path), "--squeezes", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "BEEP" in out and "verdict (2 usable squeezes)" in out
    assert (tmp_path / "glove_G0001.json").exists()
