"""The sensor adapter is checked against the *real* paxini-sdk classes."""
import time

import numpy as np
import pytest

from paxini_sdk.boards.high_speed import AutoPushConfig, AutoPushFrame
from paxini_sdk import registers

from paxini_grip import sensor as sensor_mod
from paxini_grip.sensor import PaxiniSensorReader, frame_to_row

MODS = [2, 6, 10]  # Thumb-Tip, Index-Tip, Middle-Tip


def make_frame(fz_counts=(10, 20, 30), taxel_fz=5):
    cfg = AutoPushConfig(active_modules=MODS, has_resultant=True, has_distributed=True,
                         point_counts={m: 52 for m in MODS})
    payload = b""
    for fz in fz_counts:
        payload += bytes([0xFF, 0x00, 0x01, 0x00, fz, 0x00])  # Fx=-1, Fy=+1, Fz=fz counts
        payload += bytes([0, 0, taxel_fz]) * 52
    assert len(payload) == cfg.expected_payload_size()
    return AutoPushFrame(config=cfg, error_code=0, valid_data=payload, raw=payload)


def test_module_names():
    assert [registers.MODULE_NAMES[m] for m in MODS] == ["Thumb-Tip", "Index-Tip", "Middle-Tip"]


def test_frame_to_row_decodes_sdk_frame():
    names = [registers.MODULE_NAMES[m] for m in MODS]
    t, res, tax = frame_to_row(make_frame(), names, t=1.0)
    assert res.shape == (3, 3) and tax.shape == (3, 52)
    np.testing.assert_allclose(res[:, 2], [1.0, 2.0, 3.0])  # 0.1 N / count
    np.testing.assert_allclose(res[:, 0], -0.1)
    np.testing.assert_allclose(tax, 0.5)


def test_reader_with_fake_board(monkeypatch):
    class FakeBoard:
        def __init__(self, port, baud):
            self.calibrated = False

        def open(self):
            return self

        def read_version(self):
            return "FW02.22"

        def calibrate(self):
            self.calibrated = True

        def read_auto_push_config(self):
            return make_frame().config

        def stream_auto_push(self, config=None, **kw):
            try:
                while True:
                    time.sleep(0.005)
                    yield make_frame()
            finally:
                pass

        def close(self):
            pass

    import paxini_sdk

    monkeypatch.setattr(paxini_sdk, "HighSpeedHandBoard", FakeBoard)
    r = PaxiniSensorReader("FAKE").open()
    try:
        assert r.modules == ["Thumb-Tip", "Index-Tip", "Middle-Tip"]
        assert r.board.calibrated
        r.start_capture()
        time.sleep(0.15)
        b = r.stop_capture()
        assert len(b) > 5
        np.testing.assert_allclose(b.fz[-1], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(r.read_static_fz(0.05), [1.0, 2.0, 3.0])
    finally:
        r.close()


def test_reader_rejects_missing_module(monkeypatch):
    class FakeBoard:
        def __init__(self, *a):
            pass

        open = lambda self: self
        read_version = lambda self: "x"
        calibrate = lambda self: None
        read_auto_push_config = lambda self: make_frame().config
        close = lambda self: None

    import paxini_sdk

    monkeypatch.setattr(paxini_sdk, "HighSpeedHandBoard", FakeBoard)
    with pytest.raises(RuntimeError, match="not active"):
        PaxiniSensorReader("FAKE", modules=["Ring-Tip"]).open()
