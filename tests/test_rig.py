import re
from pathlib import Path

import pytest

from paxini_grip.rig import (POKE_DEFAULTS, POKE_RETRACT_MM_S, FakeFirmwareSerial, MockRig, RigError,
                             RigSettings, SerialRig, plan_command)

ROOT = Path(__file__).resolve().parents[1]


def test_plan_tpa_matches_firmware_segments():
    name, segs = plan_command("TPA 10 1.7 5", 30.0, RigSettings(), homed=True)
    assert name == "TPA"
    assert [s.phase for s in segs] == ["D", "U", "W", "D", "U"]
    assert segs[0].target_mm == 40.0 and segs[1].target_mm == 30.0 and segs[2].dwell_s == 5.0


def test_plan_press_and_poke():
    _, s = plan_command("PRESS 6 1.7 10", 0.0, RigSettings(), True)
    assert [x.phase for x in s] == ["D", "W", "U"]
    _, s = plan_command("PRESS 6 1.7 0", 0.0, RigSettings(), True)
    assert [x.phase for x in s] == ["D", "U"]
    _, s = plan_command("POKE", 0.0, RigSettings(), True)
    assert s[0].target_mm == POKE_DEFAULTS[0] and s[-1].speed == POKE_RETRACT_MM_S


def test_requires_home_and_soft_limits():
    with pytest.raises(RigError, match="not homed"):
        plan_command("MOVE 5 5", 0.0, RigSettings(), homed=False)
    with pytest.raises(RigError, match="outside"):
        plan_command("PRESS 90 1 0", 0.0, RigSettings(), homed=True)


def test_mock_rig_trajectory():
    r = MockRig()
    r.home()
    r.move_to(20, 10)
    s = r.press(5, 2.0, 1.0)
    assert abs(s[-1].pos_mm - 20) < 1e-6
    assert max(x.pos_mm for x in s) == pytest.approx(25, abs=1e-6)
    assert {x.phase for x in s} >= {"D", "W", "U"}
    # ~ (5/2)*2 + 1 s of motion, streamed at ~100 Hz
    assert 5.5 < s[-1].t - s[0].t < 6.5
    assert 500 < len(s) < 700


def test_serial_rig_parses_fake_firmware():
    rig = SerialRig(ser=FakeFirmwareSerial())
    with pytest.raises(RigError):
        rig.execute("PRESS 5 1 0")  # not homed yet
    rig.home()
    samples = rig.execute("TPA 4 2 1")
    assert samples and samples[-1].pos_mm == pytest.approx(0.5, abs=1e-3)
    assert {s.seg for s in samples} == {0, 1, 2, 3, 4}
    assert rig.position() == pytest.approx(0.5, abs=1e-3)


def test_firmware_and_python_agree():
    cfg = (ROOT / "firmware/include/config.h").read_text()
    main = (ROOT / "firmware/src/main.cpp").read_text()
    val = lambda k: float(re.search(rf"#define {k}\s+([\d.]+)", cfg).group(1))
    assert (val("POKE_DEPTH_MM"), val("POKE_SPEED_MM_S"), val("POKE_HOLD_S")) == POKE_DEFAULTS
    assert val("POKE_RETRACT_MM_S") == POKE_RETRACT_MM_S
    for cmd in ("HOME", "MOVE", "PRESS", "TPA", "POKE", "POS?", "STOP", "SET", "MICROSTEPS", "STEPS_PER_MM"):
        assert f'"{cmd}"' in main
