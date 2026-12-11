"""GEN4 support: registry, protocol bits confirmed on real hardware by a third party, mock device,
the ``sniff`` protocol-identification tool, the ``--sensor-gen 4`` switch and the GEN4 mock pipeline.

Anything about the GEN4 *UART* link is tested against OUR ASSUMED model (paxini_grip.mock_gen4), not
against real hardware -- see docs/gen4_notes.md.
"""
import json
import sys
import time

import numpy as np
import pytest

from paxini_grip import cli
from paxini_grip.boards import SerialBoard
from paxini_grip.gen import GEN3, GEN4, active_profile, generation, get_profile, set_generation
from paxini_grip.mock_gen4 import FakeGen4Serial, Gen4FakeDevice
from paxini_grip.protocol import (
    FIN_ADDR_RESULTANT_GEN4,
    build_fin_request,
    build_fin_response,
    build_spi_read,
    build_spi_write,
    decode_resultant_gen4,
    paxini_crc8,
    parse_fin_response,
)
from paxini_grip.registry import list_sensors, lookup_by_point_count, lookup_sensor
from paxini_grip.sniff import DEFAULT_BAUDS, analyze, find_frames, generic_candidates, parse_bauds, sniff
from paxini_grip.transport import InMemoryTransport


# ---- registry ------------------------------------------------------------------
def test_gen4_registry():
    g4 = list_sensors(4)
    assert len(g4) == 19 and all(s.generation == 4 for s in g4)
    assert len(list_sensors()) == 12 and len(list_sensors(None)) == 12 + 19  # GEN3 default unchanged
    s = lookup_sensor("PX6AX-GEN4-DP-S2015-Elite")
    assert s.n_points == 85 and s.n_points_confirmed and s.nominal_size_mm == 15
    assert lookup_sensor("px6ax-gen4-gr-m2824-gripper").n_points == 135
    unknown = lookup_sensor("PX6AX-GEN4-DP-S1813-Elite")
    assert unknown.n_points is None and not unknown.n_points_confirmed
    with pytest.raises(ValueError, match="unknown"):
        unknown.default_coords_mm()
    assert lookup_sensor("PXSR-STDDP03G").generation == 3  # GEN3 untouched


def test_point_count_lookup_is_per_generation():
    assert lookup_by_point_count(135).sensor_model == "PX6AX-GEN3-DP-L3530-Omega"
    assert lookup_by_point_count(135, generation=4).sensor_model == "PX6AX-GEN4-GR-M2824-Gripper"
    assert lookup_by_point_count(85, generation=4).sensor_model == "PX6AX-GEN4-DP-S2015-Elite"
    assert lookup_by_point_count(85) is None


def test_profiles_and_switch():
    assert active_profile() is GEN3
    assert (GEN3.n_taxels, GEN4.n_taxels) == (52, 85)
    with generation(4):
        assert active_profile() is GEN4
    assert active_profile() is GEN3
    with pytest.raises(ValueError):
        get_profile(5)
    set_generation(4)
    assert active_profile().gen == 4


# ---- protocol pieces confirmed by the third-party GEN4 reports ---------------------
def test_crc8_matches_the_manual_table():
    # entries of the table printed in Paxini's manual (as published in m-va/EnchantingHand Paxini.h)
    from paxini_grip.protocol import _CRC8_TABLE

    assert _CRC8_TABLE[:16].hex() == "00c0c101c3030 2c2c60607c705c5c404".replace(" ", "")
    assert _CRC8_TABLE[16:20].hex() == "cc0c0dcd"
    assert _CRC8_TABLE[240:].hex() == "4484 8545 8747 4686 8242 4383 4181 8040".replace(" ", "")


def test_crc8_roundtrip_on_spi_frames():
    cmd = build_spi_read(20050, 6)
    assert cmd.hex() == "fb524e0600"
    status_data = bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0xFF])  # status + Fx,Fy=0, Fz=-2
    crc = paxini_crc8(cmd + status_data)
    assert paxini_crc8(cmd + status_data + bytes([crc])) == 0  # receive-side check, as the Teensy sketch does
    w = build_spi_write(3, b"\x01")  # zeroing
    assert w[:5].hex() == "7903000100" and w[5] == 0x01 and len(w) == 7 and paxini_crc8(w) == 0


def test_decode_resultant_gen4_sign_and_scale():
    raw = (10).to_bytes(2, "little", signed=True) + (-4).to_bytes(2, "little", signed=True) + (-60).to_bytes(2, "little", signed=True)
    assert decode_resultant_gen4(raw) == (10, -4, 60)  # pressing (negative Fz) flipped to positive
    assert decode_resultant_gen4(raw, flip_fz=False) == (10, -4, -60)
    with pytest.raises(Exception):
        decode_resultant_gen4(b"\x00" * 5)


def test_fin_response_builder_roundtrip():
    f = build_fin_response(0xFB, 20050, b"\x01\x00\x02\x00\x03\x00", device_id=2)
    r = parse_fin_response(f)
    assert (r.device_id, r.addr, r.data_len, r.status, r.data) == (2, 20050, 6, 0, b"\x01\x00\x02\x00\x03\x00")


# ---- GEN4 serial board against the mock device ----------------------------------------
def _gen4_board(dev):
    tr = InMemoryTransport(responder=dev.handle)
    return SerialBoard("fake", generation=4, transport=tr)


def test_serial_board_gen4_reads_resultant_and_85_taxels():
    dev = Gen4FakeDevice()
    dev.set_load(fz_n=4.0, fx_n=0.5, fy_n=-0.25)
    with _gen4_board(dev) as b:
        assert b.n_points == 85 and b.spec.sensor_model == "PX6AX-GEN4-DP-S2015-Elite"
        f = b.read_once().first_module()
    assert f.fz == pytest.approx(4.0, abs=0.05) and f.fx == pytest.approx(0.5, abs=0.05) and f.fy == pytest.approx(-0.25, abs=0.05)
    assert f.distributed.shape == (85, 3)
    assert f.distributed[:, 2].sum() == pytest.approx(4.0, abs=0.5)


def test_serial_board_gen4_calibrate_zeroes():
    dev = Gen4FakeDevice()
    dev.set_load(fz_n=1.0)
    with _gen4_board(dev) as b:
        b.calibrate()
        assert b.read_once(apply_tare=False).first_module().fz == pytest.approx(0.0, abs=0.05)


def test_serial_board_gen4_needs_known_taxel_count():
    with pytest.raises(ValueError, match="taxel count unknown"):
        SerialBoard("fake", generation=4, sensor="PX6AX-GEN4-DP-L3530-Omega", transport=InMemoryTransport())
    b = SerialBoard("fake", generation=4, sensor="PX6AX-GEN4-DP-L3530-Omega", n_points=130, transport=InMemoryTransport())
    assert b.n_points == 130
    with pytest.raises(ValueError):
        SerialBoard("fake", generation=5, transport=InMemoryTransport())


def test_serial_board_gen3_default_unchanged():
    b = SerialBoard("fake", transport=InMemoryTransport())
    assert b.generation == 3 and b.n_points == 52 and b.spec.sensor_model == "PX6AX-GEN3-DP-S2015-Elite"


# ---- sniff ----------------------------------------------------------------------------------------
def _opener(dev, ok_baud=921600, garbage=True):
    return lambda port, baud: FakeGen4Serial(dev, baud, ok_baud, garbage_when_wrong=garbage)


def test_sniff_finds_the_right_baud_and_logs(tmp_path):
    dev = Gen4FakeDevice()
    dev.set_load(2.0)
    s = sniff("fake", [115200, 460800, 921600], listen_s=0.02, probe_wait_s=0.1, out_dir=tmp_path,
              opener=_opener(dev), log=lambda *_: None)
    assert s["best_baud"] == 921600
    best = s["results"][0]
    assert best["analysis"]["n_valid_frames"] >= 3
    assert any("GEN4 resultant" in f["detail"] and "+2.00" in f["detail"] for f in best["analysis"]["frames"])
    assert any("85 taxels" in f["detail"] for f in best["analysis"]["frames"])
    wrong = [r for r in s["results"] if r["baud"] == 115200][0]
    assert wrong["analysis"]["n_valid_frames"] == 0 and "wrong-baud" in wrong["analysis"]["verdict"]
    assert (tmp_path / "rx_921600.bin").stat().st_size > 50
    log = (tmp_path / "sniff.log").read_text()
    assert " TX " in log and " RX " in log and "55 aa" in log
    assert json.loads((tmp_path / "summary.json").read_text())["best_baud"] == 921600
    assert any("GEN4 register map is confirmed" in a for a in s["advice"])


def test_sniff_other_baud_is_found():
    dev = Gen4FakeDevice()
    s = sniff("fake", [921600, 115200, 1000000], listen_s=0.01, probe_wait_s=0.08, opener=_opener(dev, ok_baud=1000000),
              log=lambda *_: None)
    assert s["best_baud"] == 1000000


def test_sniff_silent_gives_checklist():
    s = sniff("fake", [921600, 115200], listen_s=0.01, probe_wait_s=0.03,
              opener=lambda p, b: FakeGen4Serial(Gen4FakeDevice(), b, ok_baud=0, garbage_when_wrong=False),
              log=lambda *_: None)
    assert s["best_baud"] is None
    text = "\n".join(s["advice"])
    assert "Nothing received" in text and "USB-UART adapter" in text and "CS3/CS2/CS1" in text


def test_sniff_no_probe_never_transmits():
    sers = []

    def op(port, baud):
        s = FakeGen4Serial(Gen4FakeDevice(), baud)
        sers.append(s)
        return s

    sniff("fake", [921600], listen_s=0.01, probe=False, opener=op, log=lambda *_: None)
    assert sers[0].tx_log == []


def test_sniff_open_failure_is_reported_not_fatal():
    def op(port, baud):
        if baud == 2000000:
            raise OSError("baud not supported")
        return FakeGen4Serial(Gen4FakeDevice(), baud)

    s = sniff("fake", [2000000, 921600], listen_s=0.01, probe_wait_s=0.05, opener=op, log=lambda *_: None)
    assert s["best_baud"] == 921600
    assert any("baud not supported" in r["error"] for r in s["results"])


def test_analyze_autopush_and_bad_lrc():
    from paxini_grip.protocol import AUTO_PUSH_HEAD, compute_lrc

    payload = bytes(range(12))
    body = bytearray(AUTO_PUSH_HEAD) + b"\x00" + (len(payload) + 1).to_bytes(2, "little") + b"\x00" + payload
    body.append(compute_lrc(bytes(body)))
    a = analyze(b"\x01\x02" + bytes(body) + bytes(body))
    assert a["n_valid_frames"] == 2 and a["frames"][0]["kind"] == "gen3-autopush"
    bad = bytearray(body)
    bad[-1] ^= 0xFF
    a2 = analyze(bytes(bad))
    assert a2["n_valid_frames"] == 0 and a2["n_bad_head"] == 1


def test_generic_candidates_identify_unknown_framing():
    def frame(i):
        body = bytes([0x5A, 0xA5, 0x0A, i & 0xFF, 1, 2, 3, 4, 5])
        return body + bytes([sum(body) & 0xFF])

    stream = b"".join(frame(i) for i in range(30))
    g = generic_candidates(stream)
    assert g and g[0]["header"] == "5a a5" and g[0]["period"] == 10 and g[0]["best_checksum"] == "sum8"
    a = analyze(stream)
    assert a["n_valid_frames"] == 0 and "repeating frames" in a["verdict"]


def test_analyze_text_and_empty():
    assert analyze(b"")["verdict"] == "no data"
    assert "ASCII" in analyze(b"PAXINI GEN4 boot v1.0.2\r\n" * 4)["verdict"]
    assert find_frames(b"\x00" * 100) == []


def test_parse_bauds():
    assert parse_bauds("all") == list(DEFAULT_BAUDS) and parse_bauds("") == list(DEFAULT_BAUDS)
    assert parse_bauds("921600, 115200") == [921600, 115200]
    assert DEFAULT_BAUDS[0] == 921600


# ---- CLI -----------------------------------------------------------------------------------------
def test_cli_sniff_fake_and_analyze(tmp_path, capsys):
    rc = cli.main(["sniff", "--fake", "--baud", "115200,921600", "--listen", "0.01", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "BEST: baud=921600" in out and "GEN4 resultant" in out
    run = next(tmp_path.iterdir())
    cli.main(["sniff", "--analyze", str(run / "rx_921600.bin")])
    assert '"n_valid_frames"' in capsys.readouterr().out


def test_cli_sniff_fake_with_odd_baud(tmp_path, capsys):
    cli.main(["sniff", "--fake", "--fake-baud", "460800", "--baud", "921600,460800", "--listen", "0.01", "--out", str(tmp_path)])
    assert "BEST: baud=460800" in capsys.readouterr().out


def test_cli_sensors_gen4(capsys):
    cli.main(["sensors", "--sensor-gen", "4"])
    out = capsys.readouterr().out
    assert "PX6AX-GEN4-DP-S2015-Elite" in out and " 85" in out and "135" in out and "?" in out
    cli.main(["sensors"])
    out = capsys.readouterr().out
    assert "PXSR-STDDP03G" in out and "GEN4" not in out


def test_cli_smoke_mock_gen4(capsys):
    cli.main(["smoke", "--board", "mock", "--sensor-gen", "4", "--duration", "0.5", "--print-every", "20"])
    assert "85pts" in capsys.readouterr().out


def test_env_var_selects_gen4(monkeypatch, capsys):
    monkeypatch.setenv("PAXINI_SENSOR_GEN", "4")
    cli.main(["smoke", "--board", "mock", "--duration", "0.2"])
    assert "85pts" in capsys.readouterr().out and active_profile().gen == 4


# ---- GEN4 mock pipeline -----------------------------------------------------------------------------
def test_gen4_mock_run_has_85_taxels_and_quantisation(run_mock):
    set_generation(4)
    res = run_mock("tpa", age_h=10)
    taxcols = [c for c in res.df.columns if c.startswith("s0_tax")]
    assert len(taxcols) == 85
    fz = res.df["s0_fz"].to_numpy()
    assert np.allclose(np.round(fz / 0.05) * 0.05, fz, atol=1e-9)  # 0.05 N/LSB resultant
    assert fz.max() <= 25.0 + 1e-9
    tax = res.df[taxcols].to_numpy()
    assert np.allclose(np.round(tax / 0.1) * 0.1, tax, atol=1e-9)  # taxels stay 0.1 N/LSB (assumed)
    assert res.features["tpa_hardness"] > 0


def test_gen3_mock_unchanged_by_gen4_code(run_mock):
    res = run_mock("tpa", age_h=10)
    assert len([c for c in res.df.columns if c.startswith("s0_tax")]) == 52
    fz = res.df["s0_fz"].to_numpy()
    assert np.allclose(np.round(fz / 0.1) * 0.1, fz, atol=1e-9)


def test_gen4_save_load_features_roundtrip(tmp_path, capsys):
    cli.main(["run", "tpa", "--mock", "--sensor-gen", "4", "--seed", "5", "--out", str(tmp_path), "--sample-id", "G4"])
    out = capsys.readouterr().out
    csv = next(tmp_path.rglob("*tpa*.csv"))
    cli.main(["features", str(csv)])
    assert "tpa_hardness" in capsys.readouterr().out
    from paxini_grip.logging_io import load_recording
    from paxini_grip.sync import taxel_matrix

    df, meta, test = load_recording(csv)
    assert taxel_matrix(df, 0).shape[1] == 85


def test_gen4_taxel_geometry_is_85_points():
    from paxini_grip.taxels import taxel_xy

    set_generation(4)
    xy = taxel_xy()
    assert xy.shape == (85, 2) and np.isfinite(xy).all()
    set_generation(3)
    assert taxel_xy().shape == (52, 2)


# ---- readers -----------------------------------------------------------------------------------------
def test_open_sensor_reader_gen4_supports_paxini_sdk_high_speed(monkeypatch):
    pytest.importorskip("paxini_sdk")
    import paxini_sdk
    from paxini_sdk.boards.high_speed import AutoPushConfig, AutoPushFrame
    from paxini_grip.sensor import PaxiniSensorReader, open_sensor_reader

    mods = [14, 18]  # Ring-Tip, Little-Tip (matches real ADAPTER_FW02.40 board)
    cfg = AutoPushConfig(active_modules=mods, has_resultant=True, has_distributed=True,
                         point_counts={m: 85 for m in mods})
    payload = b"".join(bytes([0, 0, 0, 0, 15, 0]) + bytes([0, 0, 3]) * 85 for _ in mods)
    frame = AutoPushFrame(config=cfg, error_code=0, valid_data=payload, raw=payload)

    class FakeHS:
        def __init__(self, port, baud):
            pass

        open = lambda self: self
        disable_auto_push = lambda self: None
        read_version = lambda self: "ADAPTER_FW02.40"
        calibrate = lambda self: None
        read_auto_push_config = lambda self: cfg
        close = lambda self: None

        def stream_auto_push(self, config=None, **kw):
            while True:
                time.sleep(0.005)
                yield frame

    monkeypatch.setattr(paxini_sdk, "HighSpeedHandBoard", FakeHS)
    with generation(4):
        r = open_sensor_reader("FAKE", backend="paxini-sdk", gen=4)
        try:
            assert isinstance(r, PaxiniSensorReader)
            assert r.modules == ["Ring-Tip", "Little-Tip"]
            r.start_capture()
            time.sleep(0.08)
            b = r.stop_capture()
            assert len(b) >= 2 and b.taxels_fz.shape[2] == 85
            np.testing.assert_allclose(b.fz[-1], [1.5, 1.5])
        finally:
            r.close()


def test_inhouse_reader_gen4_serial_with_fake_device(monkeypatch):
    import paxini_grip.boards as boards
    from paxini_grip.sensor import InhouseSensorReader, open_sensor_reader

    dev = Gen4FakeDevice()
    dev.set_load(3.0)
    Real = boards.SerialBoard

    def fake_board(port, **kw):
        return Real(port, transport=InMemoryTransport(responder=dev.handle), **kw)

    monkeypatch.setattr(boards, "SerialBoard", fake_board)
    r = open_sensor_reader("FAKE", backend="auto", gen=4, board="serial", calibrate=False)
    try:
        assert isinstance(r, InhouseSensorReader) and r.board_kind == "serial" and r.prof.gen == 4
        r.start_capture()
        time.sleep(0.2)
        b = r.stop_capture()
        assert len(b) > 3 and b.taxels_fz.shape[2] == 85
        np.testing.assert_allclose(b.fz[-1], 3.0, atol=0.06)
    finally:
        r.close()


def test_factory_qa_verdict_four_classes():
    from paxini_grip.features import factory_qa_verdict

    assert factory_qa_verdict({"aacc_f25": 1.1, "crust_drops": 4.0, "aacc_springback": 0.85, "unif_sensor_cv": 0.08})["code"] == "PASS"
    assert factory_qa_verdict({"aacc_f25": 3.2, "crust_drops": 0.0, "aacc_springback": 0.70, "unif_sensor_cv": 0.10})["code"] == "REJECT"
    assert factory_qa_verdict({"aacc_f25": 0.9, "aacc_springback": 0.30, "unif_sensor_cv": 0.10})["code"] == "ALERT"
    assert factory_qa_verdict({"aacc_f25": 1.2, "aacc_springback": 0.80, "unif_sensor_cv": 0.45})["code"] == "WARN"


# ---- rerun viewer --------------------------------------------------------------------------------------
def test_rerun_viewer_gen4_blueprint_and_coords():
    pytest.importorskip("rerun")
    from paxini_grip import rerun_ui

    coords, _ = rerun_ui.resolve_surface_coords(85)
    assert len(coords) >= 85
    assert rerun_ui.build_blueprint([("Ring-Tip", "ring_tip"), ("Little-Tip", "little_tip")]) is not None
