"""Software stand-in for a PaXini GEN4 sensor behind a single-channel serial board.

Used by the tests, ``paxini-grip sniff --fake`` and ``SerialBoard(generation=4)`` dry runs.
The register map follows what is *confirmed* for a real GEN4 DP-S2015-Elite
(resultant at 20050 = Fx, Fy, Fz int16 LE at 0.05 N/LSB with pressing = negative Fz; 85 taxels at 1038,
Fx/Fy int8 + Fz uint8) wrapped in the **assumed** GEN3 ``55 AA`` / ``AA 55`` UART framing
(see docs/gen4_notes.md). It is a model of our assumptions, not of verified hardware behaviour.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .protocol import (
    FIN_ADDR_CALIBRATE,
    FIN_ADDR_DISTRIBUTED,
    FIN_ADDR_RESULTANT_GEN4,
    FIN_FC_CALIBRATE,
    FIN_FC_FORCE,
    GEN4_RESULTANT_SCALE_N,
    REQ_HEAD,
    build_fin_response,
    verify_lrc,
)

ERR_PARAM = 0x06


class Gen4FakeDevice:
    """Request -> response model of a GEN4 sensor. ``handle(request_bytes)`` returns the reply bytes (or b"")."""

    def __init__(self, n_taxels: int = 85, seed: int = 0):
        self.n_taxels = n_taxels
        self.fz_n = 0.0
        self.fx_n = 0.0
        self.fy_n = 0.0
        self.zero = np.zeros(3)
        self.rng = np.random.default_rng(seed)
        self.requests = 0

    def set_load(self, fz_n: float, fx_n: float = 0.0, fy_n: float = 0.0) -> None:
        self.fz_n, self.fx_n, self.fy_n = fz_n, fx_n, fy_n

    # -- data blocks ------------------------------------------------------------
    def _resultant(self) -> bytes:
        f = np.array([self.fx_n, self.fy_n, self.fz_n]) - self.zero
        c = np.round(f / GEN4_RESULTANT_SCALE_N).astype(int)
        c[2] = -c[2]  # GEN4: pressing = negative Fz
        return b"".join(int(np.clip(v, -32768, 32767)).to_bytes(2, "little", signed=True) for v in c)

    def _taxels(self) -> bytes:
        n = self.n_taxels
        idx = np.arange(n)
        w = np.exp(-0.5 * ((idx - n / 2) / (n / 6)) ** 2)
        w /= w.sum()
        fz = np.clip(np.round((self.fz_n * w) / 0.1), 0, 255).astype(np.uint8)
        fx = np.clip(np.round(self.fx_n * w / 0.1), -128, 127).astype(np.int8)
        fy = np.clip(np.round(self.fy_n * w / 0.1), -128, 127).astype(np.int8)
        out = np.empty((n, 3), dtype=np.uint8)
        out[:, 0], out[:, 1], out[:, 2] = fx.view(np.uint8), fy.view(np.uint8), fz
        return out.tobytes()

    # -- protocol ----------------------------------------------------------------
    def handle(self, req: bytes) -> bytes:
        if len(req) < 14 or req[:2] != REQ_HEAD:
            return b""
        try:
            verify_lrc(req)
        except Exception:
            return b""
        self.requests += 1
        dev, fc = req[4], req[6]
        addr = int.from_bytes(req[7:11], "little")
        length = int.from_bytes(req[11:13], "little")
        if fc == (FIN_FC_FORCE | 0x80):
            if addr == FIN_ADDR_RESULTANT_GEN4:
                blob = self._resultant()
            elif addr == FIN_ADDR_DISTRIBUTED:
                blob = self._taxels()
            else:
                return build_fin_response(fc, addr, b"", status=ERR_PARAM, device_id=dev, data_len=length)
            return build_fin_response(fc, addr, blob[:length], device_id=dev, data_len=length)
        if fc == FIN_FC_CALIBRATE and addr == FIN_ADDR_CALIBRATE:
            self.zero = np.array([self.fx_n, self.fy_n, self.fz_n])
            return build_fin_response(fc, addr, b"", device_id=dev, data_len=0)
        return build_fin_response(fc, addr, b"", status=ERR_PARAM, device_id=dev, data_len=length)


class FakeGen4Serial:
    """pyserial-like object: answers only when opened at ``ok_baud`` (otherwise it stays silent / sends garbage)."""

    def __init__(self, device: Optional[Gen4FakeDevice] = None, baud: int = 921600, ok_baud: int = 921600,
                 garbage_when_wrong: bool = False):
        self.device = device or Gen4FakeDevice()
        self.baudrate, self.ok_baud = baud, ok_baud
        self.garbage_when_wrong = garbage_when_wrong
        self._rx = bytearray()
        self.is_open = True
        self.tx_log = []

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def write(self, data: bytes) -> int:
        self.tx_log.append(bytes(data))
        if self.baudrate == self.ok_baud:
            self._rx.extend(self.device.handle(bytes(data)))
        elif self.garbage_when_wrong:
            self._rx.extend(b"\xfe\x00\xe0\x80\x00\xfc")  # what a wrong-baud UART typically looks like
        return len(data)

    def read(self, n: int = 1) -> bytes:
        if not self._rx:
            time.sleep(0.002)
            return b""
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False
