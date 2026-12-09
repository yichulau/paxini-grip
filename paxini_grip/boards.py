"""High-level board drivers for PaXini PX-6AX GEN3 hardware and built-in simulator.

All board drivers yield unified :class:`HandFrame` objects containing one or
more :class:`ModuleReading` entries (e.g., ``Thumb-Tip`` + ``Index-Tip`` on a
High-Speed Board, or ``Sensor-0`` on a Serial Converter Board).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .exceptions import DeviceError, FrameError
from .protocol import (
    DATA_TYPE_DISTRIBUTED,
    DATA_TYPE_RESULTANT,
    DEFAULT_BAUDRATE,
    FIN_ADDR_CALIBRATE,
    FIN_ADDR_DISTRIBUTED,
    FIN_ADDR_RESULTANT,
    FIN_FC_CALIBRATE,
    FIN_FC_FORCE,
    FIN_STATUS_NAMES,
    GEN4_ADDR_RESULTANT,
    GEN4_DEFAULT_DEVICE_IDS,
    HS_FC_READ,
    HS_FC_WRITE,
    MODULE_NAMES,
    REG_ACTIVE_BITMAP,
    REG_AUTO_PUSH,
    REG_DATA_TYPE,
    REG_POINT_COUNTS,
    REG_VERSION,
    REG_VERSION_LEN,
    AutoPushLayout,
    build_fin_request,
    build_hs_calibrate_frame,
    build_hs_request,
    counts_to_newtons,
    decode_distributed_array,
    decode_force_3bytes,
    decode_gen4_resultant_6bytes,
    parse_active_modules,
    parse_auto_push,
    parse_fin_response,
    parse_hs_response,
)
from .registry import SensorSpec, lookup_by_point_count, lookup_sensor
from .tare import SoftwareTare
from .transport import BaseTransport, SerialTransport

logger = logging.getLogger(__name__)


# ---- Unified Reading Models ------------------------------------------------


@dataclass
class ModuleReading:
    """Single tactile sensor reading in Newtons."""

    module_name: str
    fx: float
    fy: float
    fz: float
    distributed: np.ndarray  # shape (M, 3) float32 [fx, fy, fz] in N
    sensor_spec: Optional[SensorSpec] = None

    @property
    def n_points(self) -> int:
        return int(self.distributed.shape[0]) if self.distributed.ndim == 2 else 0

    @property
    def shear_magnitude_n(self) -> float:
        return round(math.hypot(self.fx, self.fy), 3)


@dataclass
class HandFrame:
    """Synchronized frame across all active sensors attached to a board."""

    timestamp_s: float
    seq: int
    modules: Dict[str, ModuleReading] = field(default_factory=dict)
    error_code: int = 0

    def first_module(self) -> ModuleReading:
        if not self.modules:
            raise ValueError("HandFrame contains no active modules")
        return next(iter(self.modules.values()))


# ---- High-Speed Communication Board Driver (PXSR-STDOTO4B) -----------------


class HighSpeedBoard:
    """Driver for PaXini High-Speed Communication Board (multi-finger auto-push)."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        *,
        response_timeout: float = 1.0,
        transport: Optional[BaseTransport] = None,
        auto_track_tare: bool = False,
    ) -> None:
        self.transport: BaseTransport = transport or SerialTransport(port, baudrate)
        self.response_timeout = response_timeout
        self.tare = SoftwareTare()
        self.auto_track_tare = auto_track_tare
        self._layout: Optional[AutoPushLayout] = None
        self._specs: Dict[str, Optional[SensorSpec]] = {}

    def open(self) -> "HighSpeedBoard":
        self.transport.open()
        self.transport.reset_input()
        return self

    def close(self) -> None:
        try:
            self.disable_auto_push()
        except Exception:
            pass
        self.transport.close()

    def __enter__(self) -> "HighSpeedBoard":
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_register(self, reg_addr: int, length: int) -> bytes:
        req = build_hs_request(HS_FC_READ, reg_addr, data_len=length)
        self.transport.write(req)
        raw = self.transport.read_hs_response(timeout=self.response_timeout)
        return parse_hs_response(raw).data

    def write_register(self, reg_addr: int, data: bytes, *, expect_auto_push_ack: bool = False) -> None:
        req = build_hs_request(HS_FC_WRITE, reg_addr, data=data)
        self.transport.write(req)
        if expect_auto_push_ack:
            pkt = parse_auto_push(self.transport.read_auto_push(timeout=self.response_timeout))
            if pkt.error_code != 0:
                raise DeviceError(f"Auto-push write failed: code 0x{pkt.error_code:02X}", code=pkt.error_code)
        else:
            parse_hs_response(self.transport.read_hs_response(timeout=self.response_timeout))

    def read_version(self) -> str:
        raw = self.read_register(REG_VERSION, REG_VERSION_LEN)
        return raw.decode("ascii", errors="replace").strip("\x00 ")

    def read_layout(self) -> AutoPushLayout:
        """Query active modules, data type mask, and point counts to build payload layout."""
        bitmap = self.read_register(REG_ACTIVE_BITMAP, 4)
        active = parse_active_modules(bitmap)
        dtype = self.read_register(REG_DATA_TYPE, 1)[0]
        pts_raw = self.read_register(REG_POINT_COUNTS, 56)
        point_counts: Dict[int, int] = {}
        self._specs.clear()
        for m in active:
            count = int.from_bytes(pts_raw[m * 2 : m * 2 + 2], "little")
            point_counts[m] = count
            name = MODULE_NAMES[m] if m < len(MODULE_NAMES) else f"Module-{m}"
            self._specs[name] = lookup_by_point_count(count)
        self._layout = AutoPushLayout(
            active_modules=active,
            has_resultant=bool(dtype & DATA_TYPE_RESULTANT),
            has_distributed=bool(dtype & DATA_TYPE_DISTRIBUTED),
            point_counts=point_counts,
        )
        return self._layout

    def calibrate(self) -> None:
        """Send hardware zero-calibration command (55 AA 00 17 02 00 01 00 01 E6)."""
        self.transport.write(build_hs_calibrate_frame())
        # Board replies with a standard ack on most firmwares; drain gracefully if silent
        try:
            self.transport.read_hs_response(timeout=0.3)
        except Exception:
            pass

    def enable_auto_push(self) -> None:
        self.write_register(REG_AUTO_PUSH, b"\x01", expect_auto_push_ack=True)

    def disable_auto_push(self) -> None:
        self.transport.write(build_hs_request(HS_FC_WRITE, REG_AUTO_PUSH, data=b"\x00"))

    def capture_software_tare(self, n_samples: int = 15) -> None:
        """Average N unloaded frames and set host-side software zero offsets."""
        accum_res: Dict[str, List[Tuple[float, float, float]]] = {}
        accum_dist: Dict[str, List[np.ndarray]] = {}
        for frame in self.stream(max_frames=n_samples, apply_tare=False):
            for name, mod in frame.modules.items():
                accum_res.setdefault(name, []).append((mod.fx, mod.fy, mod.fz))
                accum_dist.setdefault(name, []).append(mod.distributed)
        for name in accum_res:
            mean_res = tuple(float(v) for v in np.mean(accum_res[name], axis=0))
            mean_dist = np.mean(accum_dist[name], axis=0).astype(np.float32)
            self.tare.set_zero(name, mean_res, mean_dist)  # type: ignore[arg-type]

    def stream(
        self,
        *,
        duration_s: Optional[float] = None,
        max_frames: Optional[int] = None,
        apply_tare: bool = True,
    ) -> Iterator[HandFrame]:
        """Enable auto-push and yield synchronized :class:`HandFrame` objects."""
        layout = self._layout or self.read_layout()
        self.enable_auto_push()
        t0 = time.monotonic()
        seq = 0
        try:
            while True:
                elapsed = time.monotonic() - t0
                if duration_s is not None and elapsed >= duration_s:
                    break
                if max_frames is not None and seq >= max_frames:
                    break
                raw = self.transport.read_auto_push(timeout=self.response_timeout)
                pkt = parse_auto_push(raw)
                decoded = layout.decode_payload(pkt.payload)
                modules: Dict[str, ModuleReading] = {}
                for name, (res_n, dist_n) in decoded.items():
                    if apply_tare:
                        res_n, dist_n = self.tare.apply(
                            name, res_n, dist_n, auto_track=self.auto_track_tare
                        )
                    modules[name] = ModuleReading(
                        module_name=name,
                        fx=res_n[0],
                        fy=res_n[1],
                        fz=res_n[2],
                        distributed=dist_n,
                        sensor_spec=self._specs.get(name),
                    )
                seq += 1
                yield HandFrame(
                    timestamp_s=round(elapsed, 4),
                    seq=seq,
                    modules=modules,
                    error_code=pkt.error_code,
                )
        finally:
            self.disable_auto_push()


# ---- Single-Channel Serial Converter Board Driver (fin_master) -------------


class SerialBoard:
    """Driver for PaXini Single-Channel Serial Converter Board (request/response)."""

    def __init__(
        self,
        port: str,
        *,
        sensor: str = "PXSR-STDDP03G",
        n_points: Optional[int] = None,
        device_id: int = 0x01,
        baudrate: int = DEFAULT_BAUDRATE,
        response_timeout: float = 1.0,
        transport: Optional[BaseTransport] = None,
        auto_track_tare: bool = False,
    ) -> None:
        self.transport: BaseTransport = transport or SerialTransport(port, baudrate)
        self.device_id = device_id
        self.response_timeout = response_timeout
        self.spec: Optional[SensorSpec] = lookup_sensor(sensor) if sensor else None
        self.n_points: int = int(n_points) if n_points is not None else (self.spec.n_points if self.spec else 52)
        self.tare = SoftwareTare()
        self.auto_track_tare = auto_track_tare
        self._warned_err_len = False

    def open(self) -> "SerialBoard":
        self.transport.open()
        self.transport.reset_input()
        return self

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "SerialBoard":
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()

    def _read_region(self, addr: int, length: int) -> bytes:
        req = build_fin_request(FIN_FC_FORCE, addr, read=True, data_len=length, device_id=self.device_id)
        self.transport.write(req)
        resp = parse_fin_response(self.transport.read_fin_response(timeout=self.response_timeout))
        # Hardware quirk: Serial Converter Board stamps status=0x01 (ERR_LEN) on valid reads
        if resp.status not in (0x00, 0x01):
            name = FIN_STATUS_NAMES.get(resp.status, f"0x{resp.status:02X}")
            raise DeviceError(f"fin_master read 0x{addr:08X} failed: {name}", code=resp.status)
        if resp.status == 0x01 and not self._warned_err_len:
            logger.debug("SerialBoard returned status ERR_LEN (0x01) on valid read; continuing per GEN3 firmware.")
            self._warned_err_len = True
        if len(resp.data) < length:
            raise FrameError(f"Expected {length} bytes from 0x{addr:08X}, got {len(resp.data)}")
        return resp.data[:length]

    def calibrate(self) -> None:
        """Send hardware zero-calibration frame to Serial Converter Board."""
        req = build_fin_request(
            FIN_FC_CALIBRATE, FIN_ADDR_CALIBRATE, read=False, data=b"\x01", device_id=self.device_id
        )
        self.transport.write(req)
        resp = parse_fin_response(self.transport.read_fin_response(timeout=self.response_timeout))
        if resp.status != 0x00:
            name = FIN_STATUS_NAMES.get(resp.status, f"0x{resp.status:02X}")
            raise DeviceError(f"SerialBoard calibrate failed: {name}", code=resp.status)

    def read_once(self, *, timestamp_s: float = 0.0, seq: int = 1, apply_tare: bool = True) -> HandFrame:
        res_bytes = self._read_region(FIN_ADDR_RESULTANT, 3)
        dist_bytes = self._read_region(FIN_ADDR_DISTRIBUTED, self.n_points * 3)
        res_n = counts_to_newtons(decode_force_3bytes(res_bytes))
        dist_n = decode_distributed_array(dist_bytes, self.n_points)
        mod_name = "Sensor-0"
        if apply_tare:
            res_n, dist_n = self.tare.apply(mod_name, res_n, dist_n, auto_track=self.auto_track_tare)
        return HandFrame(
            timestamp_s=round(timestamp_s, 4),
            seq=seq,
            modules={
                mod_name: ModuleReading(
                    module_name=mod_name,
                    fx=res_n[0],
                    fy=res_n[1],
                    fz=res_n[2],
                    distributed=dist_n,
                    sensor_spec=self.spec,
                )
            },
        )

    def stream(
        self,
        *,
        duration_s: Optional[float] = None,
        max_frames: Optional[int] = None,
        apply_tare: bool = True,
    ) -> Iterator[HandFrame]:
        t0 = time.monotonic()
        seq = 0
        while True:
            elapsed = time.monotonic() - t0
            if duration_s is not None and elapsed >= duration_s:
                break
            if max_frames is not None and seq >= max_frames:
                break
            seq += 1
            yield self.read_once(timestamp_s=elapsed, seq=seq, apply_tare=apply_tare)


# ---- PX6AX GEN4 UART Driver (Official Manual §4.3 & §4.5) ------------------


class Gen4SerialBoard(SerialBoard):
    """Driver for PaXini PX6AX GEN4 sensors over UART (921600 8N1).

    Follows official ``PX6AX_GEN4_Tactile_Sensor_User_Manual.pdf`` §4.3 & §4.5:
      - Resultant force: 6 bytes at addr 20050 (0x00004E52), 16-bit LE, **0.05 N / LSB**
      - Distributed grid: ``n_points * 3`` bytes at addr 1038 (0x0000040E), 8-bit, 0.1 N / LSB
      - Zero calibration: write ``0x01`` to addr 3 via FC ``0x79``
      - Default UART device address: ``0x03`` (DP fingertip), ``0x02`` (IP pad), ``0x01`` (CP/MC)
    """

    def __init__(
        self,
        port: str,
        *,
        sensor: str = "PX6AX-GEN4-DP-S2015-Elite",
        n_points: Optional[int] = None,
        device_id: Optional[int] = None,
        baudrate: int = DEFAULT_BAUDRATE,
        response_timeout: float = 0.5,
        transport: Optional[BaseTransport] = None,
        auto_track_tare: bool = False,
    ) -> None:
        spec = lookup_sensor(sensor, generation="GEN4") if sensor else None
        resolved_id = device_id if device_id is not None else (spec.default_device_id if spec else 0x03)
        resolved_pts = int(n_points) if n_points is not None else (spec.n_points if spec else 85)
        super().__init__(
            port,
            sensor="",
            n_points=resolved_pts,
            device_id=resolved_id,
            baudrate=baudrate,
            response_timeout=response_timeout,
            transport=transport,
            auto_track_tare=auto_track_tare,
        )
        self.spec = spec

    def probe_device_id(self, candidates: Tuple[int, ...] = (0x03, 0x01, 0x02, 0x04, 0x05, 0x06)) -> int:
        """Scan UART device addresses until a GEN4 sensor answers addr 20050 cleanly."""
        orig_id = self.device_id
        for cid in candidates:
            self.device_id = cid
            try:
                self.transport.reset_input()
                raw = self._read_region(GEN4_ADDR_RESULTANT, 6)
                if len(raw) == 6:
                    return cid
            except Exception:
                continue
        self.device_id = orig_id
        raise DeviceError(f"No GEN4 sensor responded on device IDs {candidates}")

    def read_once(self, *, timestamp_s: float = 0.0, seq: int = 1, apply_tare: bool = True) -> HandFrame:
        res_bytes = self._read_region(GEN4_ADDR_RESULTANT, 6)
        dist_bytes = self._read_region(FIN_ADDR_DISTRIBUTED, self.n_points * 3)
        res_n = decode_gen4_resultant_6bytes(res_bytes)
        dist_n = decode_distributed_array(dist_bytes, self.n_points)
        mod_name = f"GEN4-ID{self.device_id}"
        if apply_tare:
            res_n, dist_n = self.tare.apply(mod_name, res_n, dist_n, auto_track=self.auto_track_tare)
        return HandFrame(
            timestamp_s=round(timestamp_s, 4),
            seq=seq,
            modules={
                mod_name: ModuleReading(
                    module_name=mod_name,
                    fx=res_n[0],
                    fy=res_n[1],
                    fz=res_n[2],
                    distributed=dist_n,
                    sensor_spec=self.spec,
                )
            },
        )


# ---- Built-in Mock Bread Board (Zero-Hardware Dev & Demo) ------------------


class MockBreadBoard:
    """Drop-in simulated 2-finger PaXini board generating realistic bread presses."""

    def __init__(
        self,
        *,
        sensor: str = "PXSR-STDDP03G",
        condition: str = "fresh_optimal",
        fingers: Tuple[str, ...] = ("Thumb-Tip", "Index-Tip"),
        sample_rate_hz: float = 90.0,
        realtime: bool = False,
        seed: int = 42,
    ) -> None:
        self.spec = lookup_sensor(sensor)
        self.condition = condition
        self.fingers = fingers
        self.sample_rate_hz = sample_rate_hz
        self.realtime = realtime
        self.seed = seed

    def __enter__(self) -> "MockBreadBoard":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def calibrate(self) -> None:
        pass

    def stream(self, *, duration_s: Optional[float] = None, max_frames: Optional[int] = None) -> Iterator[HandFrame]:
        rng = np.random.default_rng(self.seed)
        coords = self.spec.default_coords_mm()
        radii = np.linalg.norm(coords, axis=1)
        dt = 1.0 / self.sample_rate_hz
        total_frames = int(round((duration_s or 2.85) * self.sample_rate_hz))
        if max_frames is not None:
            total_frames = min(total_frames, max_frames)

        peak_map = {
            "fresh_optimal": (1.85, 0.14, 0.76, 5.8),
            "stale_hard": (3.95, 0.05, 0.44, 4.0),
            "underbaked_soggy": (0.95, 0.44, 0.22, 6.4),
            "overbaked_brittle": (4.40, 0.04, 0.34, 3.8),
            "hollow_uneven": (1.95, 0.22, 0.64, 5.0),
        }
        peak_fz, relax_drop, unload_scale, sigma = peak_map.get(self.condition, (1.85, 0.14, 0.76, 5.8))

        for k in range(total_frames):
            t = k * dt
            if self.realtime:
                time.sleep(dt)
            if 0.30 <= t < 0.95:
                u = (t - 0.30) / 0.65
                fz = peak_fz * (u**1.15)
            elif 0.95 <= t < 1.90:
                u = (t - 0.95) / 0.95
                fz = peak_fz * (1.0 - relax_drop * (1.0 - math.exp(-3.2 * u)))
            elif 1.90 <= t < 2.55:
                u = (t - 1.90) / 0.65
                hold_end = peak_fz * (1.0 - relax_drop * (1.0 - math.exp(-3.2)))
                fz = hold_end * max(0.0, (1.0 - u) ** max(0.35, 1.8 - 1.3 * unload_scale)) * (0.45 + 0.55 * unload_scale)
            else:
                fz = 0.0

            modules: Dict[str, ModuleReading] = {}
            for idx, fname in enumerate(self.fingers):
                f_fz = max(0.0, round((fz * (1.0 - 0.04 * idx) + float(rng.normal(0, 0.01))) * 10.0) / 10.0)
                f_fx = round(f_fz * 0.12, 3) if f_fz > 0.1 else 0.0
                f_fy = round(f_fz * 0.08, 3) if f_fz > 0.1 else 0.0
                grid = np.zeros((self.spec.n_points, 3), dtype=np.float32)
                if f_fz > 0.05:
                    w = np.exp(-0.5 * (radii / sigma) ** 2)
                    w /= max(float(np.sum(w)), 1e-6)
                    grid[:, 2] = (f_fz * 2.2 * w).astype(np.float32)
                modules[fname] = ModuleReading(
                    module_name=fname, fx=f_fx, fy=f_fy, fz=f_fz, distributed=grid, sensor_spec=self.spec
                )
            yield HandFrame(timestamp_s=round(t, 4), seq=k + 1, modules=modules)
