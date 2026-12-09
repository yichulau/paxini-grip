"""Six-tip layout (3 boards x 2 tips), gripper squeeze, handheld probe, vision, fusion."""
import json

import numpy as np
import pytest

from paxini_grip.bread_model import SampleSpec
from paxini_grip.config import TIPS_PER_BOARD

cv2 = pytest.importorskip("cv2")


def test_layout_three_boards_two_tips(tmp_path, monkeypatch):
    from paxini_grip.layout import board_for, load_layout, parse_layout
    monkeypatch.delenv("PAXINI_BOARDS", raising=False)
    monkeypatch.chdir(tmp_path)
    lay = load_layout()
    assert [b.role for b in lay] == ["press", "grip", "probe"]
    assert all(len(b.tips) == TIPS_PER_BOARD == 2 for b in lay)
    f = tmp_path / "b.json"
    f.write_text(json.dumps({"boards": [{"name": "x", "role": "probe", "port": "COM9", "tips": ["a", "b"]}]}))
    assert board_for("probe", load_layout(f)).port == "COM9"
    with pytest.raises(ValueError):
        parse_layout([{"name": "x", "role": "press", "tips": ["a", "b", "c"]}])
    with pytest.raises(ValueError):
        parse_layout([{"name": "x", "role": "press", "tips": ["a", "b"]}] * 2)


def test_press_mock_uses_two_tips():
    from paxini_grip.logging_io import SampleMeta
    from paxini_grip.session import Session
    from paxini_grip.sync import n_sensors
    s = Session.mock(SampleSpec(seed=1), save=False)
    r = s.run_test("firmness", SampleMeta(sample_id="t"))
    assert n_sensors(r.df) == 2 and r.features["firm_f25"] > 0


def test_squeeze_separates_fresh_from_stale():
    from paxini_grip.features import pass_fail
    from paxini_grip.gripper import MockGripper, squeeze_features
    fresh = squeeze_features(MockGripper(SampleSpec(age_h=3, seed=1)).squeeze())
    stale = squeeze_features(MockGripper(SampleSpec(age_h=90, seed=1)).squeeze())
    assert stale["squeeze_stiffness_n_mm"] > 1.5 * fresh["squeeze_stiffness_n_mm"]
    assert fresh["squeeze_deform_mm"] > stale["squeeze_deform_mm"]
    assert pass_fail("squeeze", fresh)["status"] in ("pass", "fail")
    assert fresh["squeeze_peak_n"] == pytest.approx(3.0, abs=0.3)  # host GHOLD at the force limit


def test_session_squeeze_and_vision_mock(tmp_path):
    from paxini_grip.logging_io import SampleMeta
    from paxini_grip.session import Session
    s = Session.mock(SampleSpec(seed=2), out_dir=tmp_path)
    r = s.run_squeeze(SampleMeta(sample_id="sq"))
    assert r.paths and "squeeze_stiffness_n_mm" in r.features
    feats, frames = s.capture_vision()
    assert frames.top.shape[2] == 3 and frames.slice is not None
    assert feats["vis_cell_count"] > 20


def test_handheld_probe_mock(tmp_path):
    from paxini_grip.handheld import mock_hand_press, probe_features, save_handheld
    from paxini_grip.logging_io import SampleMeta
    df = mock_hand_press(SampleSpec(seed=3))
    f = probe_features(df)
    assert 0.1 < f["probe_peak_n"] < 10 and f["probe_rise_s"] > 0.5
    p = save_handheld(df, SampleMeta(sample_id="h"), f, tmp_path, site="Jakarta-ID")
    assert json.loads(p["json"].read_text())["site"] == "Jakarta-ID"


def test_crust_colour_tracks_browning():
    from paxini_grip.vision import crust_colour, synthetic_crust
    bi = [crust_colour(synthetic_crust(b))["vis_browning_index"] for b in (0.2, 0.5, 0.8)]
    L = [crust_colour(synthetic_crust(b))["vis_L"] for b in (0.2, 0.5, 0.8)]
    assert bi[0] < bi[1] < bi[2] and L[0] > L[1] > L[2]


def test_crumb_cells_uniform_vs_uneven():
    from paxini_grip.vision import crumb_cells, synthetic_crumb
    even = crumb_cells(synthetic_crumb(1.0, seed=4))
    uneven = crumb_cells(synthetic_crumb(0.3, seed=4))
    assert even["vis_cell_count"] > 50
    assert uneven["vis_cell_area_cv"] > even["vis_cell_area_cv"]
    assert 0 < even["vis_porosity"] < 1


def test_size_shape_aspect():
    from paxini_grip.vision import size_shape, synthetic_crust
    s = size_shape(synthetic_crust(0.5, aspect=2.0), mm_per_px=0.4)
    assert s["vis_aspect"] == pytest.approx(2.0, rel=0.1) and s["vis_solidity"] > 0.95


def test_fused_verdict_needs_both():
    from paxini_grip.fusion import fused_verdict, vision_vs_touch
    touch = {"firm_f25": 1.0}
    good_vis = {"vis_browning_index": 70, "vis_cell_area_cv": 0.5, "vis_porosity": 0.2, "vis_aspect": 1.6}
    assert fused_verdict(touch, good_vis, tests_run=["firmness"])["status"] == "pass"
    bad_vis = dict(good_vis, vis_browning_index=150)
    v = fused_verdict(touch, bad_vis, tests_run=["firmness"])
    assert v["status"] == "fail" and v["touch_ok"] and not v["vision_ok"]
    assert fused_verdict({"firm_f25": 9.0}, good_vis, tests_run=["firmness"])["status"] == "fail"
    rows = vision_vs_touch(good_vis, touch)
    assert any(r["question"] == "Stickiness" and r["vision"] is None for r in rows)


def test_classifier_uses_vision_and_squeeze_features():
    from paxini_grip import ml
    df = ml.generate_mock_dataset(18, seed=1)
    b = ml.train(df, cv=2)
    assert "vis_browning_index" in b["features"] and "squeeze_stiffness_n_mm" in b["features"]
    p = ml.predict(b, df.iloc[0].to_dict())
    assert p["freshness"] in ("fresh", "day_old", "stale")


def test_fake_firmware_gripper_commands():
    from paxini_grip.rig import FakeFirmwareSerial, SerialRig
    r = SerialRig(ser=FakeFirmwareSerial())
    assert r.command("GRIP 20 3").startswith("OK GRIP")
    assert r.command("GHOLD") == "OK GHOLD"
    assert r.command("GRIP?").startswith("GRIP angle=")
    assert r.command("RELEASE") == "OK RELEASE"
