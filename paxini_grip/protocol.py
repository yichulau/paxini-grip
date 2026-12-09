"""Byte-exact wire protocol codec for PaXini PX-6AX GEN3 communication boards.

Implements both GEN3 USB-serial framing modes (921600 baud, 8N1):

1. High-Speed Communication Board (e.g. PXSR-STDOTO4B):
   - Request:     55 AA | 00 | FC | RR_lo RR_hi | LN_lo LN_hi | <data> | LRC
   - Response:    AA 55 | RR | FC | RR_lo RR_hi | LN_lo LN_hi | <data> | LRC
   - Auto-push:   AA 56 | RR | FL_lo FL_hi | EC | <valid_data> | LRC

2. Single-Channel Serial Converter Board (fin_master):
   - Request:     55 AA | LL_lo LL_hi | DD | 00 | FC | AA0..AA3 | LN_lo LN_hi | <data> | LRC
   - Response:    AA 55 | LL_lo LL_hi | DD | 00 | FC | AA0..AA3 | LN_lo LN_hi | ST | <data> | LRC

Force decoding (GEN3 standard):
  - Scale: 0.1 N / LSB on all axes
  - Fx, Fy: signed int8 (-128..127 -> -12.8..+12.7 N)
  - Fz:     unsigned uint8 (0..255 -> 0.0..25.5 N)
  - High-speed resultant per module is 6 bytes [Fx_lo Fx_hi Fy_lo Fy_hi Fz_lo Fz_hi] (low bytes used)
  - Distributed force per taxel is 3 bytes [Fx_lo Fy_lo Fz_lo]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .exceptions import ChecksumError, DeviceError, FrameError

# ---- Constants & Headers ---------------------------------------------------

DEFAULT_BAUDRATE = 921600
FORCE_SCALE_N = 0.1

REQ_HEAD = b"\x55\xAA"
RESP_HEAD = b"\xAA\x55"
AUTO_PUSH_HEAD = b"\xAA\x56"

# High-Speed Communication Board function codes & registers
HS_FC_READ = 0x03
HS_FC_WRITE = 0x10
HS_FC_CALIBRATE = 0x17

REG_VERSION = 0x0000
REG_VERSION_LEN = 15
REG_ACTIVE_BITMAP = 0x0010  # 4 bytes covering 28 module slots
REG_DATA_TYPE = 0x0016      # bit 0 = resultant, bit 1 = distributed (default 0x03)
REG_AUTO_PUSH = 0x0017      # 0x01 enable, 0x00 disable
REG_SYSTEM_RESET = 0x0022
REG_TOTAL_ERROR = 0x0023
REG_POINT_COUNTS = 0x0030   # 28 * uint16 LE (56 bytes)
REG_CALIBRATE_TRIGGER = 0x0002

DATA_TYPE_RESULTANT = 0x01
DATA_TYPE_DISTRIBUTED = 0x02

# 28 ordered module slots on the High-Speed Communication Board
MODULE_NAMES: Tuple[str, ...] = (
    "Thumb-Proximal", "Thumb-Middle", "Thumb-Tip", "Thumb-Nail",
    "Index-Proximal", "Index-Middle", "Index-Tip", "Index-Nail",
    "Middle-Proximal", "Middle-Middle", "Middle-Tip", "Middle-Nail",
    "Ring-Proximal", "Ring-Middle", "Ring-Tip", "Ring-Nail",
    "Little-Proximal", "Little-Middle", "Little-Tip", "Little-Nail",
    "Palm-1", "Palm-2", "Palm-3", "Palm-4",
    "Palm-5", "Palm-6", "Palm-7", "Palm-8",
)

# Single-Channel Serial Converter Board (fin_master) function codes & 32-bit addresses
FIN_FC_CALIBRATE = 0x79
FIN_FC_FORCE = 0x7B  # OR with 0x80 -> 0xFB for read
FIN_ADDR_CALIBRATE = 0x00000003
FIN_ADDR_RESULTANT = 0x000003F0
FIN_ADDR_DISTRIBUTED = 0x0000040E  # = 1038, same on GEN4

# ---- GEN4 additions (see docs/gen4_notes.md for evidence) -----------------------
# CONFIRMED by a third party on a real GEN4 DP-S2015-Elite over SPI (m-va/EnchantingHand):
FIN_ADDR_RESULTANT_GEN4 = 20050   # 0x4E52: 6 bytes = Fx, Fy, Fz as int16 LE, 0.05 N/LSB, pressing = negative Fz
GEN4_RESULTANT_SCALE_N = 0.05
GEN4_N_TAXELS_DP_S2015 = 85
# UNCONFIRMED: whether the USB serial boards expose the same addresses through the 55 AA fin_master frame.

FIN_STATUS_NAMES: Dict[int, str] = {
    0x00: "ERR_SUC",
    0x01: "ERR_LEN",
    0x02: "ERR_VERIFY",
    0x03: "ERR_MAIN_CMD",
    0x04: "ERR_SUB_CMD",
    0x05: "ERR_REC_OUTRAGE",
    0x06: "ERR_PARAM",
    0x07: "ERR_DATA_NONE",
    0x0A: "ERR_DATA_ARRANGE",
}


# ---- Checksum (LRC) --------------------------------------------------------


def compute_lrc(data: bytes) -> int:
    """Compute Modbus-style 8-bit two's-complement LRC checksum."""
    return ((~(sum(data) & 0xFF)) + 1) & 0xFF


def verify_lrc(frame: bytes) -> None:
    """Verify trailing LRC byte; raises ChecksumError on mismatch."""
    if len(frame) < 2:
        raise ChecksumError(f"Frame too short for LRC ({len(frame)} bytes)")
    expected = compute_lrc(frame[:-1])
    actual = frame[-1]
    if expected != actual:
        raise ChecksumError(f"LRC mismatch: expected 0x{expected:02X}, got 0x{actual:02X}")


# ---- Force Decoding Helpers ------------------------------------------------


def _signed_i8(b: int) -> int:
    return b - 256 if b >= 128 else b


def decode_resultant_6bytes(buf: bytes) -> Tuple[int, int, int]:
    """Decode High-Speed 6-byte module resultant force into raw (Fx, Fy, Fz) LSB counts."""
    if len(buf) < 6:
        raise FrameError(f"Expected 6 bytes for resultant force, got {len(buf)}")
    return _signed_i8(buf[0]), _signed_i8(buf[2]), int(buf[4])


def decode_resultant_gen4(buf: bytes, *, flip_fz: bool = True) -> Tuple[int, int, int]:
    """Decode the GEN4 6-byte resultant (Fx, Fy, Fz int16 little-endian) into raw counts.

    GEN4 reports pressing as a *negative* Fz. With ``flip_fz`` (default) Fz is negated so that
    the rest of this package keeps its "pressing = positive Fz" convention.
    """
    if len(buf) < 6:
        raise FrameError(f"Expected 6 bytes for GEN4 resultant force, got {len(buf)}")
    fx = int.from_bytes(buf[0:2], "little", signed=True)
    fy = int.from_bytes(buf[2:4], "little", signed=True)
    fz = int.from_bytes(buf[4:6], "little", signed=True)
    return fx, fy, (-fz if flip_fz else fz)


def decode_force_3bytes(buf: bytes) -> Tuple[int, int, int]:
    """Decode 3-byte force vector (fin_master resultant or 1 distributed taxel) into raw LSB counts."""
    if len(buf) < 3:
        raise FrameError(f"Expected 3 bytes for force triple, got {len(buf)}")
    return _signed_i8(buf[0]), _signed_i8(buf[1]), int(buf[2])


def decode_distributed_array(buf: bytes, n_points: int, scale: float = FORCE_SCALE_N) -> np.ndarray:
    """Decode ``n_points * 3`` bytes into an ``(n_points, 3)`` float32 array in Newtons."""
    expected = n_points * 3
    if len(buf) < expected:
        raise FrameError(f"Distributed payload truncated: need {expected} bytes, got {len(buf)}")
    if n_points == 0:
        return np.zeros((0, 3), dtype=np.float32)
    raw = np.frombuffer(buf[:expected], dtype=np.uint8).reshape((n_points, 3))
    out = np.empty((n_points, 3), dtype=np.float32)
    # Fx, Fy signed int8; Fz unsigned uint8
    out[:, 0] = raw[:, 0].view(np.int8).astype(np.float32) * scale
    out[:, 1] = raw[:, 1].view(np.int8).astype(np.float32) * scale
    out[:, 2] = raw[:, 2].astype(np.float32) * scale
    return out


def counts_to_newtons(counts: Tuple[int, int, int], scale: float = FORCE_SCALE_N) -> Tuple[float, float, float]:
    """Convert raw LSB count triple to rounded Newtons."""
    return (
        round(counts[0] * scale, 3),
        round(counts[1] * scale, 3),
        round(counts[2] * scale, 3),
    )


# ---- CRC8 used on the sensor-side SPI link (and possibly elsewhere) -------------


def _crc8_table() -> bytes:
    """High byte of the Modbus CRC-16 table (poly 0xA001): this is the 256-entry table printed in the Paxini manual."""
    out = bytearray()
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
        out.append((c >> 8) & 0xFF)
    return bytes(out)


_CRC8_TABLE = _crc8_table()


def paxini_crc8(data: bytes, init: int = 0xFF) -> int:
    """CRC8 of the Paxini sensor SPI frames: ``crc = TABLE[crc ^ byte]``, init 0xFF.

    A frame (command + payload + received CRC byte) that is intact gives 0.
    """
    crc = init
    for b in data:
        crc = _CRC8_TABLE[crc ^ b]
    return crc


def build_spi_read(addr: int, length: int, func: int = FIN_FC_FORCE) -> bytes:
    """5-byte SPI read command: ``0xFB, addr16 LE, len16 LE`` (CRC8 is computed over command+status+data)."""
    return bytes([(func | 0x80) & 0xFF]) + int(addr).to_bytes(2, "little") + int(length).to_bytes(2, "little")


def build_spi_write(addr: int, data: bytes, func: int = FIN_FC_CALIBRATE) -> bytes:
    """SPI write: ``0x79, addr16 LE, len16 LE, data, CRC8``. Zeroing = ``build_spi_write(3, b"\x01")``."""
    body = bytes([func & 0x7F]) + int(addr).to_bytes(2, "little") + len(data).to_bytes(2, "little") + bytes(data)
    return body + bytes([paxini_crc8(body)])


# ---- High-Speed Communication Board Codec ----------------------------------


def build_hs_request(
    func_code: int,
    reg_addr: int,
    *,
    data: bytes = b"",
    data_len: Optional[int] = None,
) -> bytes:
    """Build a High-Speed Communication Board request frame."""
    payload = bytes(data)
    if data_len is None:
        if func_code == HS_FC_READ:
            raise ValueError("data_len is required for High-Speed read requests")
        data_len = len(payload)
    buf = bytearray(REQ_HEAD)
    buf.append(0x00)
    buf.append(func_code & 0xFF)
    buf += int(reg_addr).to_bytes(2, "little")
    buf += int(data_len).to_bytes(2, "little")
    buf += payload
    buf.append(compute_lrc(bytes(buf)))
    return bytes(buf)


def build_hs_calibrate_frame() -> bytes:
    """Return exact GEN3 High-Speed zero-calibration frame: 55 AA 00 17 02 00 01 00 01 E6."""
    return build_hs_request(HS_FC_CALIBRATE, REG_CALIBRATE_TRIGGER, data=b"\x01")


@dataclass
class HighSpeedResponse:
    func_code: int
    reg_addr: int
    data: bytes
    raw: bytes


def parse_hs_response(frame: bytes) -> HighSpeedResponse:
    """Parse an AA 55 normal response from the High-Speed Communication Board."""
    if len(frame) < 9:
        raise FrameError(f"HS response too short ({len(frame)} bytes)")
    if frame[:2] != RESP_HEAD:
        raise FrameError(f"Unexpected HS response head: {frame[:2].hex()}")
    func_code = frame[3]
    reg_addr = int.from_bytes(frame[4:6], "little")
    data_len = int.from_bytes(frame[6:8], "little")
    total_len = 8 + data_len + 1
    if len(frame) < total_len:
        raise FrameError(f"HS response truncated: need {total_len}, got {len(frame)}")
    verify_lrc(frame[:total_len])
    if func_code & 0x80:
        err = func_code & 0x7F
        raise DeviceError(f"HS board error 0x{err:02X} at reg 0x{reg_addr:04X}", code=err)
    return HighSpeedResponse(
        func_code=func_code,
        reg_addr=reg_addr,
        data=bytes(frame[8 : 8 + data_len]),
        raw=bytes(frame[:total_len]),
    )


@dataclass
class AutoPushPacket:
    error_code: int
    payload: bytes
    raw: bytes


def parse_auto_push(frame: bytes) -> AutoPushPacket:
    """Parse an AA 56 auto-push stream packet from the High-Speed board."""
    if len(frame) < 7:
        raise FrameError(f"Auto-push frame too short ({len(frame)} bytes)")
    if frame[:2] != AUTO_PUSH_HEAD:
        raise FrameError(f"Unexpected auto-push head: {frame[:2].hex()}")
    valid_frame_len = int.from_bytes(frame[3:5], "little")
    error_code = frame[5]
    payload_len = max(0, valid_frame_len - 1)
    total_len = 6 + payload_len + 1
    if len(frame) < total_len:
        raise FrameError(f"Auto-push truncated: need {total_len}, got {len(frame)}")
    verify_lrc(frame[:total_len])
    return AutoPushPacket(
        error_code=error_code,
        payload=bytes(frame[6 : 6 + payload_len]),
        raw=bytes(frame[:total_len]),
    )


def parse_active_modules(bitmap_4bytes: bytes) -> List[int]:
    """Decode active module slot indices (0..27) from registers 0x0010-0x0013."""
    if len(bitmap_4bytes) < 4:
        raise FrameError(f"Active module bitmap must be 4 bytes, got {len(bitmap_4bytes)}")
    active: List[int] = []
    for byte_idx in range(4):
        b = bitmap_4bytes[byte_idx]
        for bit in range(8):
            idx = byte_idx * 8 + bit
            if idx < len(MODULE_NAMES) and (b & (1 << bit)):
                active.append(idx)
    return active


@dataclass
class AutoPushLayout:
    """Exact byte layout of High-Speed auto-push payloads derived from board registers."""

    active_modules: List[int]
    has_resultant: bool
    has_distributed: bool
    point_counts: Dict[int, int]

    def expected_payload_bytes(self) -> int:
        total = 0
        for m in self.active_modules:
            if self.has_resultant:
                total += 6
            if self.has_distributed:
                total += self.point_counts.get(m, 0) * 3
        return total

    def decode_payload(self, payload: bytes) -> Dict[str, Tuple[Tuple[float, float, float], np.ndarray]]:
        """Decode auto-push payload into {module_name: ((fx, fy, fz), distributed_Nx3_newtons)}."""
        expected = self.expected_payload_bytes()
        if len(payload) < expected:
            raise FrameError(f"Auto-push payload too short: need {expected} bytes, got {len(payload)}")
        out: Dict[str, Tuple[Tuple[float, float, float], np.ndarray]] = {}
        offset = 0
        for m in self.active_modules:
            name = MODULE_NAMES[m] if m < len(MODULE_NAMES) else f"Module-{m}"
            if self.has_resultant:
                res_n = counts_to_newtons(decode_resultant_6bytes(payload[offset : offset + 6]))
                offset += 6
            else:
                res_n = (0.0, 0.0, 0.0)
            if self.has_distributed:
                n_pts = self.point_counts.get(m, 0)
                dist = decode_distributed_array(payload[offset : offset + n_pts * 3], n_pts)
                offset += n_pts * 3
            else:
                dist = np.zeros((0, 3), dtype=np.float32)
            out[name] = (res_n, dist)
        return out


# ---- Single-Channel Serial Converter Board (fin_master) Codec --------------


def build_fin_request(
    base_func_code: int,
    addr: int,
    *,
    read: bool = True,
    data: bytes = b"",
    data_len: Optional[int] = None,
    device_id: int = 0x01,
) -> bytes:
    """Build a 32-bit fin_master request frame for the Serial Converter Board."""
    payload = bytes(data)
    fc = (base_func_code | 0x80) if read else (base_func_code & 0x7F)
    if data_len is None:
        if read:
            raise ValueError("data_len is required for fin_master read requests")
        data_len = len(payload)

    body = bytearray()
    body.append(device_id & 0xFF)
    body.append(0x00)
    body.append(fc & 0xFF)
    body += int(addr).to_bytes(4, "little")
    body += int(data_len).to_bytes(2, "little")
    if not read:
        body += payload

    # LL = total frame length minus 5 (i.e. len(body) excluding head(2)+len(2)+lrc(1))
    frame = bytearray(REQ_HEAD)
    frame += len(body).to_bytes(2, "little")
    frame += body
    frame.append(compute_lrc(bytes(frame)))
    return bytes(frame)


def build_fin_response(
    func_code: int,
    addr: int,
    data: bytes = b"",
    *,
    status: int = 0x00,
    device_id: int = 0x01,
    data_len: Optional[int] = None,
) -> bytes:
    """Build an ``AA 55`` fin_master response frame (inverse of :func:`parse_fin_response`; used by the mocks)."""
    payload = bytes(data)
    body = bytearray([device_id & 0xFF, 0x00, func_code & 0xFF])
    body += int(addr).to_bytes(4, "little")
    body += int(len(payload) if data_len is None else data_len).to_bytes(2, "little")
    body.append(status & 0xFF)
    body += payload
    frame = bytearray(RESP_HEAD) + len(body).to_bytes(2, "little") + body
    frame.append(compute_lrc(bytes(frame)))
    return bytes(frame)


@dataclass
class FinResponse:
    device_id: int
    func_code: int
    addr: int
    data_len: int
    status: int
    data: bytes
    raw: bytes


def parse_fin_response(frame: bytes) -> FinResponse:
    """Parse an AA 55 fin_master response frame."""
    if len(frame) < 15:
        raise FrameError(f"fin_master response too short ({len(frame)} bytes)")
    if frame[:2] != RESP_HEAD:
        raise FrameError(f"Unexpected fin_master head: {frame[:2].hex()}")
    body_len = int.from_bytes(frame[2:4], "little")
    total_len = body_len + 5
    if len(frame) < total_len:
        raise FrameError(f"fin_master response truncated: need {total_len}, got {len(frame)}")
    verify_lrc(frame[:total_len])
    device_id = frame[4]
    func_code = frame[6]
    addr = int.from_bytes(frame[7:11], "little")
    data_len = int.from_bytes(frame[11:13], "little")
    status = frame[13]
    data = bytes(frame[14 : total_len - 1])
    return FinResponse(
        device_id=device_id,
        func_code=func_code,
        addr=addr,
        data_len=data_len,
        status=status,
        data=data,
        raw=bytes(frame[:total_len]),
    )
