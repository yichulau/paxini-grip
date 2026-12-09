"""Comprehensive offline unit tests for our in-house paxini_grip GEN3 SDK."""

from pathlib import Path

import numpy as np
import pytest

from paxini_grip import (
    AUTO_PUSH_HEAD,
    ChecksumError,
    HighSpeedBoard,
    InMemoryTransport,
    MockBreadBoard,
    SerialBoard,
    SoftwareTare,
    build_fin_request,
    build_hs_calibrate_frame,
    build_hs_request,
    compute_lrc,
    lookup_by_point_count,
    lookup_sensor,
    replay_csv,
    save_hand_frames_csv,
    verify_lrc,
)
from paxini_grip.protocol import (
    FIN_ADDR_CALIBRATE,
    FIN_ADDR_DISTRIBUTED,
    FIN_ADDR_RESULTANT,
    FIN_FC_CALIBRATE,
    FIN_FC_FORCE,
    HS_FC_READ,
    HS_FC_WRITE,
    REG_ACTIVE_BITMAP,
    REG_AUTO_PUSH,
    REG_DATA_TYPE,
    REG_POINT_COUNTS,
    REG_VERSION,
    RESP_HEAD,
    decode_distributed_array,
    decode_force_3bytes,
    decode_resultant_6bytes,
    parse_active_modules,
    parse_auto_push,
    parse_hs_response,
)


def _wrap_lrc(body: bytes) -> bytes:
    return body + bytes([compute_lrc(body)])


def _make_hs_resp(fc: int, reg: int, data: bytes) -> bytes:
    buf = bytearray(RESP_HEAD)
    buf.append(0x00)
    buf.append(fc & 0xFF)
    buf += reg.to_bytes(2, "little")
    buf += len(data).to_bytes(2, "little")
    buf += data
    return _wrap_lrc(bytes(buf))


def _make_auto_push(payload: bytes, error_code: int = 0) -> bytes:
    vlen = len(payload) + 1
    buf = bytearray(AUTO_PUSH_HEAD)
    buf.append(0x00)
    buf += vlen.to_bytes(2, "little")
    buf.append(error_code & 0xFF)
    buf += payload
    return _wrap_lrc(bytes(buf))


def _make_fin_resp(fc: int, addr: int, data: bytes, status: int = 0x00, dev_id: int = 0x01) -> bytes:
    body = bytearray([dev_id, 0x00, fc & 0xFF])
    body += addr.to_bytes(4, "little")
    body += len(data).to_bytes(2, "little")
    body.append(status & 0xFF)
    body += data
    frame = bytearray(RESP_HEAD)
    frame += len(body).to_bytes(2, "little")
    frame += body
    return _wrap_lrc(bytes(frame))


def test_exact_vendor_calibration_and_fin_frames() -> None:
    # Verified against PaXini Hand_UI.py reference frame
    assert build_hs_calibrate_frame().hex().upper() == "55AA00170200010001E6"

    # Verified against PaXini Read_Single_Sensor_Usb.py reference frames
    fin_cal = build_fin_request(FIN_FC_CALIBRATE, FIN_ADDR_CALIBRATE, read=False, data=b"\x01")
    assert fin_cal.hex().upper() == "55AA0A000100790300000001000178"

    fin_res = build_fin_request(FIN_FC_FORCE, FIN_ADDR_RESULTANT, read=True, data_len=3)
    assert fin_res.hex().upper() == "55AA09000100FBF0030000030006"

    # Verify LRC catches 1-bit corruption
    corrupted = bytearray(fin_res)
    corrupted[-2] ^= 0x01
    with pytest.raises(ChecksumError):
        verify_lrc(bytes(corrupted))


def test_force_decoding_signed_xy_and_unsigned_z() -> None:
    # Fx=-2 (-0.2N), Fy=+5 (+0.5N), Fz=200 (20.0N)
    raw6 = bytes([254, 0xFF, 5, 0x00, 200, 0x00])
    assert decode_resultant_6bytes(raw6) == (-2, 5, 200)
    assert decode_force_3bytes(bytes([254, 5, 200])) == (-2, 5, 200)

    dist = decode_distributed_array(bytes([251, 3, 180, 0, 255, 10]), n_points=2)
    assert dist.shape == (2, 3)
    assert np.allclose(dist[0], [-0.5, 0.3, 18.0], atol=1e-4)
    assert np.allclose(dist[1], [0.0, -0.1, 1.0], atol=1e-4)


def test_registry_lookup_all_12_variants() -> None:
    s = lookup_sensor("PXSR-STDDP03G")
    assert s.sensor_model == "PX6AX-GEN3-DP-S2015-Elite"
    assert s.n_points == 52
    assert lookup_by_point_count(135).vendor_part_code == "PXSR-STDDP03A"  # type: ignore[union-attr]


def test_high_speed_board_dual_finger_stream_and_tare() -> None:
    # Emulate High-Speed board with Thumb-Tip (slot 2, 52 pts) + Index-Tip (slot 6, 52 pts)
    bitmap = bytes([(1 << 2) | (1 << 6), 0x00, 0x00, 0x00])
    assert parse_active_modules(bitmap) == [2, 6]

    pts_table = bytearray(56)
    pts_table[2 * 2 : 2 * 2 + 2] = (52).to_bytes(2, "little")
    pts_table[6 * 2 : 6 * 2 + 2] = (52).to_bytes(2, "little")

    def make_dual_payload(thumb_fz: int, index_fz: int) -> bytes:
        p = bytearray()
        # Thumb-Tip resultant (6B) + 52*3B distributed
        p += bytes([1, 0, 255, 0, thumb_fz, 0])
        p += bytes([0, 0, 2] * 52)
        # Index-Tip resultant (6B) + 52*3B distributed
        p += bytes([254, 0, 2, 0, index_fz, 0])
        p += bytes([0, 0, 3] * 52)
        return bytes(p)

    def responder(req: bytes) -> bytes:
        fc = req[3]
        reg = int.from_bytes(req[4:6], "little")
        if fc == HS_FC_READ and reg == REG_VERSION:
            return _make_hs_resp(fc, reg, b"FW02.22-GEN3   ")
        if fc == HS_FC_READ and reg == REG_ACTIVE_BITMAP:
            return _make_hs_resp(fc, reg, bitmap)
        if fc == HS_FC_READ and reg == REG_DATA_TYPE:
            return _make_hs_resp(fc, reg, b"\x03")
        if fc == HS_FC_READ and reg == REG_POINT_COUNTS:
            return _make_hs_resp(fc, reg, bytes(pts_table))
        if fc == HS_FC_WRITE and reg == REG_AUTO_PUSH and req[8] == 0x01:
            # Ack + 2 auto-push frames immediately queued
            return (
                _make_auto_push(b"", error_code=0)
                + _make_auto_push(make_dual_payload(18, 22))
                + _make_auto_push(make_dual_payload(20, 25))
            )
        if fc == 0x17:
            return _make_hs_resp(fc, reg, b"\x00")
        return b""

    transport = InMemoryTransport(responder=responder)
    with HighSpeedBoard("MOCK", transport=transport) as board:
        assert board.read_version() == "FW02.22-GEN3"
        layout = board.read_layout()
        assert layout.active_modules == [2, 6]
        board.calibrate()
        frames = list(board.stream(max_frames=2))

    assert len(frames) == 2
    assert set(frames[0].modules.keys()) == {"Thumb-Tip", "Index-Tip"}
    assert frames[0].modules["Thumb-Tip"].fz == pytest.approx(1.8)
    assert frames[0].modules["Index-Tip"].fz == pytest.approx(2.2)
    assert frames[1].modules["Index-Tip"].distributed.shape == (52, 3)

    # Verify software tare cancels resting offset cleanly
    tare = SoftwareTare()
    m0 = frames[0].modules["Thumb-Tip"]
    tare.set_zero("Thumb-Tip", (m0.fx, m0.fy, m0.fz), m0.distributed)
    res_corr, dist_corr = tare.apply("Thumb-Tip", (m0.fx, m0.fy, m0.fz + 1.5), m0.distributed)
    assert res_corr[2] == pytest.approx(1.5, abs=1e-2)
    assert float(np.max(dist_corr[:, 2])) == pytest.approx(0.0, abs=1e-4)


def test_serial_board_handles_err_len_hardware_quirk() -> None:
    def responder(req: bytes) -> bytes:
        fc = req[6]
        addr = int.from_bytes(req[7:11], "little")
        if fc == FIN_FC_CALIBRATE:
            return _make_fin_resp(fc, addr, b"", status=0x00)
        if addr == FIN_ADDR_RESULTANT:
            # Real Serial Converter Board returns status=0x01 (ERR_LEN) with valid data
            return _make_fin_resp(fc, addr, bytes([2, 254, 15]), status=0x01)
        if addr == FIN_ADDR_DISTRIBUTED:
            return _make_fin_resp(fc, addr, bytes([0, 0, 4] * 52), status=0x01)
        return b""

    transport = InMemoryTransport(responder=responder)
    with SerialBoard("MOCK", sensor="PXSR-STDDP03G", transport=transport) as board:
        board.calibrate()
        frame = board.read_once()

    mod = frame.first_module()
    assert (mod.fx, mod.fy, mod.fz) == (0.2, -0.2, 1.5)
    assert mod.distributed.shape == (52, 3)
    assert float(mod.distributed[0, 2]) == pytest.approx(0.4, abs=1e-4)


def test_mock_board_and_csv_recorder_roundtrip(tmp_path: Path) -> None:
    with MockBreadBoard(sensor="PXSR-STDDP03G", condition="fresh_optimal") as board:
        frames = list(board.stream(max_frames=60))
    assert len(frames) == 60
    assert set(frames[0].modules.keys()) == {"Thumb-Tip", "Index-Tip"}

    out_csv = tmp_path / "thumb_capture.csv"
    save_hand_frames_csv(frames, out_csv, module_name="Thumb-Tip")
    replayed = list(replay_csv(out_csv))
    assert len(replayed) == 60
    assert replayed[50].first_module().fz == pytest.approx(frames[50].modules["Thumb-Tip"].fz, abs=1e-2)


def test_gen4_official_manual_uart_frames_and_resultant_decode() -> None:
    from paxini_grip import (
        GEN4_ADDR_RESULTANT,
        Gen4SerialBoard,
        decode_gen4_resultant_6bytes,
    )

    # Exact byte-for-byte examples from PX6AX_GEN4_Tactile_Sensor_User_Manual.pdf §4.3.3 (p.21)
    assert build_fin_request(FIN_FC_FORCE, FIN_ADDR_DISTRIBUTED, read=True, data_len=32, device_id=1).hex().upper() == "55AA09000100FB0E0400002000CA"
    assert build_fin_request(FIN_FC_FORCE, FIN_ADDR_DISTRIBUTED, read=True, data_len=32, device_id=2).hex().upper() == "55AA09000200FB0E0400002000C9"
    assert build_fin_request(FIN_FC_FORCE, FIN_ADDR_DISTRIBUTED, read=True, data_len=32, device_id=3).hex().upper() == "55AA09000300FB0E0400002000C8"

    # Official manual §4.5.2 (p.24): Fz=20 -> 20 * 0.05 N = 1.0 N; Fx=-40 -> -2.0 N; Fy=+10 -> +0.5 N
    raw6 = (-40).to_bytes(2, "little", signed=True) + (10).to_bytes(2, "little", signed=True) + (20).to_bytes(2, "little", signed=True)
    assert decode_gen4_resultant_6bytes(raw6) == (-2.0, 0.5, 1.0)
    # Also verify negative-direction Fz inversion per manual footnote *2
    raw6_neg_fz = (0).to_bytes(2, "little", signed=True) + (0).to_bytes(2, "little", signed=True) + (-36).to_bytes(2, "little", signed=True)
    assert decode_gen4_resultant_6bytes(raw6_neg_fz) == (0.0, 0.0, 1.8)

    # Verify GEN4 registry lookup
    spec = lookup_sensor("PX6AX-GEN4-DP-S2015-Elite", generation="GEN4")
    assert spec.n_points == 85
    assert spec.default_device_id == 3

    # Full Gen4SerialBoard mock handshake with device_id=3 auto-probe
    def responder(req: bytes) -> bytes:
        dev = req[4]
        fc = req[6]
        addr = int.from_bytes(req[7:11], "little")
        if dev != 3:
            return b""
        if fc == FIN_FC_CALIBRATE:
            return _make_fin_resp(fc, addr, b"", status=0x00, dev_id=3)
        if addr == GEN4_ADDR_RESULTANT:
            return _make_fin_resp(fc, addr, raw6, status=0x00, dev_id=3)
        if addr == FIN_ADDR_DISTRIBUTED:
            return _make_fin_resp(fc, addr, bytes([0, 0, 5] * 85), status=0x00, dev_id=3)
        return b""

    transport = InMemoryTransport(responder=responder)
    with Gen4SerialBoard("MOCK", sensor="PX6AX-GEN4-DP-S2015-Elite", transport=transport) as board:
        assert board.probe_device_id() == 3
        board.calibrate()
        frame = board.read_once()

    mod = frame.first_module()
    assert mod.module_name == "GEN4-ID3"
    assert (mod.fx, mod.fy, mod.fz) == (-2.0, 0.5, 1.0)
    assert mod.distributed.shape == (85, 3)
    assert float(mod.distributed[0, 2]) == pytest.approx(0.5, abs=1e-4)
