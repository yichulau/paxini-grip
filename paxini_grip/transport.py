"""Serial and in-memory transport abstractions for PaXini GEN3 boards."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .exceptions import TransportTimeoutError
from .protocol import AUTO_PUSH_HEAD, DEFAULT_BAUDRATE, RESP_HEAD


@dataclass(frozen=True)
class PortInfo:
    device: str
    description: str
    hwid: str

    def __str__(self) -> str:
        return f"{self.device} — {self.description} [{self.hwid}]"


def list_ports() -> List[PortInfo]:
    """List available OS serial ports (Windows COM*, macOS /dev/cu.*, Linux /dev/ttyUSB*|ttyACM*)."""
    try:
        import serial.tools.list_ports  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pyserial is required for port discovery: pip install pyserial") from exc

    return [
        PortInfo(device=p.device, description=p.description or "", hwid=p.hwid or "")
        for p in serial.tools.list_ports.comports()
    ]


class BaseTransport:
    """Minimal byte-stream transport interface supporting length-aware GEN3 frame reads."""

    def open(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def reset_input(self) -> None:
        pass

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read_exact(self, n: int, timeout: float = 1.0) -> bytes:
        raise NotImplementedError

    def seek_header(self, header: bytes, timeout: float = 1.0) -> bytes:
        """Scan stream until exact 2-byte header is matched."""
        deadline = time.monotonic() + timeout
        window = bytearray()
        while time.monotonic() < deadline:
            remaining = max(0.005, deadline - time.monotonic())
            chunk = self.read_exact(1, timeout=remaining)
            window.append(chunk[0])
            if len(window) > len(header):
                del window[0]
            if bytes(window) == header:
                return header
        raise TransportTimeoutError(f"Timed out waiting for header {header.hex()}")

    def read_hs_response(self, timeout: float = 1.0) -> bytes:
        """Read one length-delimited AA 55 High-Speed response frame."""
        head = self.seek_header(RESP_HEAD, timeout=timeout)
        meta = self.read_exact(6, timeout=timeout)  # reserved(1) + fc(1) + reg(2) + dlen(2)
        dlen = int.from_bytes(meta[4:6], "little")
        tail = self.read_exact(dlen + 1, timeout=timeout)  # payload + LRC
        return head + meta + tail

    def read_auto_push(self, timeout: float = 1.0) -> bytes:
        """Read one length-delimited AA 56 High-Speed auto-push frame."""
        head = self.seek_header(AUTO_PUSH_HEAD, timeout=timeout)
        meta = self.read_exact(3, timeout=timeout)  # reserved(1) + valid_frame_len(2)
        vlen = int.from_bytes(meta[1:3], "little")
        tail = self.read_exact(vlen + 1, timeout=timeout)  # error_code + valid_data + LRC
        return head + meta + tail

    def read_fin_response(self, timeout: float = 1.0) -> bytes:
        """Read one length-delimited AA 55 fin_master response frame."""
        head = self.seek_header(RESP_HEAD, timeout=timeout)
        len_bytes = self.read_exact(2, timeout=timeout)
        body_len = int.from_bytes(len_bytes, "little")
        tail = self.read_exact(body_len + 1, timeout=timeout)  # body + LRC
        return head + len_bytes + tail


class SerialTransport(BaseTransport):
    """Cross-platform pyserial transport tuned for PaXini 921600 8N1 USB-serial boards."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE, timeout: float = 0.25) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = None

    def open(self) -> None:
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("pyserial is required for hardware access: pip install pyserial") from exc
        if self._ser is None or not self._ser.is_open:
            self._ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=self.timeout,
                write_timeout=0.5,
                rtscts=False,
                xonxoff=False,
            )

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()

    def reset_input(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.reset_input_buffer()

    def write(self, data: bytes) -> None:
        if self._ser is None or not self._ser.is_open:
            raise RuntimeError("SerialTransport is not open")
        self._ser.write(data)
        self._ser.flush()

    def read_exact(self, n: int, timeout: float = 1.0) -> bytes:
        if self._ser is None or not self._ser.is_open:
            raise RuntimeError("SerialTransport is not open")
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while len(buf) < n:
            if time.monotonic() >= deadline:
                raise TransportTimeoutError(f"Serial read timeout: wanted {n} bytes, got {len(buf)}")
            chunk = self._ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf)


class InMemoryTransport(BaseTransport):
    """Deterministic in-memory transport for offline SDK testing and hardware emulation."""

    def __init__(self, responder: Optional[Callable[[bytes], bytes]] = None) -> None:
        self._responder = responder
        self._rx = bytearray()
        self.tx_log: List[bytes] = []
        self.is_open = False

    def feed_rx(self, data: bytes) -> None:
        self._rx.extend(data)

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def reset_input(self) -> None:
        self._rx.clear()

    def write(self, data: bytes) -> None:
        self.tx_log.append(bytes(data))
        if self._responder is not None:
            reply = self._responder(bytes(data))
            if reply:
                self._rx.extend(reply)

    def read_exact(self, n: int, timeout: float = 1.0) -> bytes:
        if len(self._rx) < n:
            raise TransportTimeoutError(f"InMemoryTransport buffer underrun: wanted {n}, have {len(self._rx)}")
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out
