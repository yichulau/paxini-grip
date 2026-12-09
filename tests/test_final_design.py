"""Final design: AACC preset, platform calibration (no-switch), fitted contact."""
import numpy as np
import pytest

from paxini_grip.bread_model import SampleSpec
from paxini_grip.logging_io import SampleMeta


def test_aacc_plan_matches_firmware_defaults():
    from paxini_grip.rig import RigSettings, plan_command
    name, segs = plan_command("AACC", 10.0, RigSettings(require_home=False), homed=True)
    assert name == "AACC" and segs[0].target_mm == pytest.approx(10 + 2 + 6.25 + 1)
    assert segs[0].speed == pytest.approx(1.7) and segs[-1].target_mm == pytest.approx(10.0)
    _, segs = plan_command("AACC 5.5 3", 0.0, RigSettings(require_home=False), homed=True)
    assert segs[0].target_mm == pytest.approx(3 + 5.5 + 1)


def test_fake_firmware_accepts_aacc():
    from paxini_grip.rig import FakeFirmwareSerial, SerialRig
    r = SerialRig(ser=FakeFirmwareSerial())
    r.home()
    s = r.execute("AACC 6.25 2")
    assert max(x.pos_mm for x in s) == pytest.approx(0.5 + 9.25, abs=0.05)


def test_contact_fit_removes_threshold_lag():
    from paxini_grip.features import contact_pos_fit
    pos = np.linspace(0, 10, 600)
    surf = 3.0
    f = 0.75 * np.clip((pos - surf) / 6.25, 0, None) ** 1.2
    x0 = contact_pos_fit(pos, f)
    thr_pos = pos[np.argmax(f >= 0.1)]
    assert thr_pos - surf > 0.8          # threshold contact is ~1 mm late on soft bread
    assert abs(x0 - surf) < 0.05


def test_aacc_uses_measured_thickness(tmp_path, monkeypatch):
    from paxini_grip.session import Session
    monkeypatch.chdir(tmp_path)
    s = Session.mock(SampleSpec(seed=4, thickness_mm=23.0), save=False)
    assert s.platform_mm is None
    s.calibrate_platform()
    r = s.run_test("aacc", SampleMeta(sample_id="a", thickness_mm=25.0))
    assert r.features["thickness_measured_mm"] == pytest.approx(23.0, abs=0.3)
    assert r.features["aacc_f25"] > 0 and 0 < r.features["aacc_springback"] < 1
    assert (tmp_path / "data" / "platform.json").exists()


def test_aacc_firmness_rises_with_age(tmp_path, monkeypatch):
    from paxini_grip.session import Session
    monkeypatch.chdir(tmp_path)
    vals = []
    for age in (3, 80):
        s = Session.mock(SampleSpec(seed=7, age_h=age), save=False)
        s.calibrate_platform(save=False)
        vals.append(s.run_test("aacc", SampleMeta(sample_id="a"))["features"] if False else
                    s.run_test("aacc", SampleMeta(sample_id="a")).features["aacc_f25"])
    assert vals[1] > 1.3 * vals[0]
