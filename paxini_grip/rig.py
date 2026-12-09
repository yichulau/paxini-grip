"""Press-rig control: real serial rig, mock rig, and a fake firmware.

The command language is defined by ``firmware/src/main.cpp`` and documented
in ``firmware/PROTOCOL.md``. ``plan_command`` mirrors the firmware's segment
planner in Python so the mock rig behaves the same way (same phases, same
segment indices) as the real one.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .config import RIG_BAUD, RIG_STREAM_HZ

POKE_DEFAULTS = (10.0, 5.0, 2.0)  # depth mm, speed mm/s, hold s (firmware config.h)
POKE_RETRACT_MM_S = 0.5  # slow retract so the fingertip can follow the dough spring-back
STICK_DEFAULTS = (2.0, 0.5, 0.1)  # Chen-Hoseney-style approx (depth, mm/s, hold s)
STICK_RETRACT_MM = 4.0
STICK_RETRACT_MM_S = 0.5
AACC_DEFAULTS = (6.25, 2.0)  # depth (25 % of 25 mm), pre-travel; firmware config.h
AACC_MARGIN_MM = 1.0
AACC_SPEED_MM_S = 1.7


class RigError(RuntimeError):
    pass


@dataclass
class RigSample:
    t: float        # seconds on the host clock (or sim clock in mock)
    pos_mm: float   # +mm = probe moved DOWN from home
    phase: str      # I idle, H homing, M move, D down, U up, W wait/hold, E estop
    seg: int        # segment index within the current command, -1 if none


@dataclass
class Segment:
    kind: str       # "move" | "dwell"
    target_mm: float = 0.0
    speed: float = 0.0
    dwell_s: float = 0.0
    phase: str = "M"


@dataclass
class RigSettings:
    accel_mm_s2: float = 200.0
    max_speed_mm_s: float = 20.0
    max_travel_mm: float = 80.0
    stream_hz: int = RIG_STREAM_HZ
    require_home: bool = True


def plan_command(line: str, start_mm: float, cfg: RigSettings, homed: bool) -> Tuple[str, List[Segment]]:
    """Parse a motion command and return (name, segments). Mirrors firmware."""
    parts = line.replace(",", " ").split()
    if not parts:
        raise RigError("empty command")
    cmd = parts[0].upper()
    args = [float(a) for a in parts[1:]]

    def check(target: float):
        if cfg.require_home and not homed:
            raise RigError("not homed (send HOME or SET require_home 0)")
        if homed and not (-0.001 <= target <= cfg.max_travel_mm + 0.001):
            raise RigError("target outside 0..max_travel")

    if cmd == "MOVE":
        if not args:
            raise RigError("MOVE <mm> <mm_s>")
        target, v = args[0], (args[1] if len(args) > 1 else 5.0)
        check(target)
        return cmd, [Segment("move", target, v, phase="M")]
    if cmd == "AACC":
        depth, pre = (args + list(AACC_DEFAULTS)[len(args):])[:2]
        d = pre + depth + AACC_MARGIN_MM
        check(start_mm + d)
        return cmd, [Segment("move", start_mm + d, AACC_SPEED_MM_S, phase="D"),
                     Segment("move", start_mm, AACC_SPEED_MM_S, phase="U")]
    if cmd in ("PRESS", "POKE", "STICK"):
        poke = cmd == "POKE"
        stick = cmd == "STICK"
        defaults = list(STICK_DEFAULTS if stick else POKE_DEFAULTS if poke else [-1.0, 1.0, 0.0])
        d, v, hold = (args + defaults[len(args):])[:3]
        if d <= 0 or v <= 0 or hold < 0:
            raise RigError("bad PRESS/POKE/STICK args")
        check(start_mm + d)
        segs = [Segment("move", start_mm + d, v, phase="D")]
        if hold > 0:
            segs.append(Segment("dwell", dwell_s=hold, phase="W"))
        up_v = STICK_RETRACT_MM_S if stick else POKE_RETRACT_MM_S if poke else v
        if stick:
            mid = max(0.0, start_mm + d - STICK_RETRACT_MM)
            if mid < start_mm + d - 0.05:
                segs.append(Segment("move", mid, up_v, phase="U"))
        segs.append(Segment("move", start_mm, up_v, phase="U"))
        return cmd, segs
    if cmd == "TPA":
        if len(args) < 2:
            raise RigError("TPA <depth_mm> <mm_s> <pause_s>")
        d, v = args[0], args[1]
        pause = args[2] if len(args) > 2 else 5.0
        check(start_mm + d)
        return cmd, [
            Segment("move", start_mm + d, v, phase="D"),
            Segment("move", start_mm, v, phase="U"),
            Segment("dwell", dwell_s=pause, phase="W"),
            Segment("move", start_mm + d, v, phase="D"),
            Segment("move", start_mm, v, phase="U"),
        ]
    raise RigError(f"unknown motion command {cmd}")


def _move_profile(p0: float, p1: float, v: float, a: float, dt: float) -> np.ndarray:
    """Trapezoidal position profile sampled every dt (excludes t=0, includes end)."""
    dist = abs(p1 - p0)
    if dist < 1e-9:
        return np.array([p1])
    sgn = 1.0 if p1 > p0 else -1.0
    t_acc = v / a
    d_acc = 0.5 * a * t_acc ** 2
    if 2 * d_acc > dist:  # triangular
        t_acc = (dist / a) ** 0.5
        v = a * t_acc
        d_acc = dist / 2
    t_flat = (dist - 2 * d_acc) / v
    total = 2 * t_acc + t_flat
    ts = np.arange(dt, total + dt, dt)
    ts[-1] = min(ts[-1], total)
    s = np.where(
        ts < t_acc, 0.5 * a * ts ** 2,
        np.where(ts < t_acc + t_flat, d_acc + v * (ts - t_acc),
                 dist - 0.5 * a * np.clip(total - ts, 0, None) ** 2))
    return p0 + sgn * s


def simulate_segments(segs: Sequence[Segment], start_mm: float, t0: float, cfg: RigSettings,
                      dt: float = 0.002) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Fine-grained (t, pos, phase, seg) trajectory for a planned command."""
    ts, ps, ph, sg = [t0], [start_mm], [segs[0].phase if segs else "I"], [0 if segs else -1]
    pos, t = start_mm, t0
    for i, s in enumerate(segs):
        if s.kind == "move":
            prof = _move_profile(pos, s.target_mm, min(s.speed, cfg.max_speed_mm_s), cfg.accel_mm_s2, dt)
        else:
            prof = np.full(max(int(round(s.dwell_s / dt)), 1), pos)
        tt = t + dt * np.arange(1, len(prof) + 1)
        ts.extend(tt.tolist()); ps.extend(prof.tolist())
        ph.extend([s.phase] * len(prof)); sg.extend([i] * len(prof))
        t, pos = float(tt[-1]), float(prof[-1])
    return np.asarray(ts), np.asarray(ps), ph, np.asarray(sg)


class RigBase:
    """Common helpers. Subclasses implement execute/home/position/stop."""

    def execute(self, line: str, on_sample: Optional[Callable[[RigSample], None]] = None) -> List[RigSample]:
        raise NotImplementedError

    def home(self) -> None:
        raise NotImplementedError

    def position(self) -> float:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # convenience wrappers
    def move_to(self, mm: float, speed: float = 5.0, **kw) -> List[RigSample]:
        return self.execute(f"MOVE {mm:.3f} {speed:.3f}", **kw)

    def press(self, depth: float, speed: float, hold: float = 0.0, **kw) -> List[RigSample]:
        return self.execute(f"PRESS {depth:.3f} {speed:.3f} {hold:.3f}", **kw)

    def tpa(self, depth: float, speed: float, pause: float, **kw) -> List[RigSample]:
        return self.execute(f"TPA {depth:.3f} {speed:.3f} {pause:.3f}", **kw)

    def poke(self, depth: float = 10.0, speed: float = 5.0, hold: float = 2.0, **kw) -> List[RigSample]:
        return self.execute(f"POKE {depth:.3f} {speed:.3f} {hold:.3f}", **kw)


class MockRig(RigBase):
    """Simulated rig on a simulated clock (instant, deterministic)."""

    def __init__(self, settings: Optional[RigSettings] = None):
        self.cfg = settings or RigSettings()
        self.pos = 0.0
        self.homed = False
        self.t = 0.0
        # fine trajectory log, consumed by MockSensorReader
        self.traj_t: List[np.ndarray] = []
        self.traj_p: List[np.ndarray] = []

    def _log(self, t: np.ndarray, p: np.ndarray):
        self.traj_t.append(t); self.traj_p.append(p)

    def trajectory(self, t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
        if not self.traj_t:
            return np.array([t0, t1]), np.array([self.pos, self.pos])
        t = np.concatenate(self.traj_t); p = np.concatenate(self.traj_p)
        m = (t >= t0 - 0.01) & (t <= t1 + 0.01)
        return t[m], p[m]

    def idle(self, seconds: float):
        """Advance the sim clock with the probe stationary."""
        t = self.t + np.array([0.0, seconds])
        self._log(t, np.array([self.pos, self.pos]))
        self.t += seconds

    def home(self) -> None:
        dur = max(self.pos, 0.0) / 8.0 + 1.0
        t = self.t + np.linspace(0, dur, 10)
        p = np.linspace(self.pos, 0.5, 10)
        self._log(t, p)
        self.t += dur
        self.pos, self.homed = 0.5, True

    def position(self) -> float:
        return self.pos

    def stop(self) -> None:
        pass

    def execute(self, line, on_sample=None):
        name, segs = plan_command(line, self.pos, self.cfg, self.homed)
        t, p, ph, sg = simulate_segments(segs, self.pos, self.t, self.cfg)
        self._log(t, p)
        step = max(int(round((1.0 / self.cfg.stream_hz) / 0.002)), 1)
        idx = list(range(0, len(t), step))
        if idx[-1] != len(t) - 1:
            idx.append(len(t) - 1)
        out = [RigSample(float(t[i]), float(p[i]), ph[i], int(sg[i])) for i in idx]
        if on_sample:
            for s in out:
                on_sample(s)
        self.t, self.pos = float(t[-1]), float(p[-1])
        return out


class SerialRig(RigBase):
    """Talks to the real firmware over USB serial (115200 baud).

    Firmware timestamps (``millis()``) are mapped onto the host's
    ``time.monotonic()`` clock with a running minimum-latency offset, so rig
    samples and Paxini frames share one timebase.
    """

    def __init__(self, port: Optional[str] = None, baud: int = RIG_BAUD, *, ser=None, timeout: float = 0.2):
        if ser is None:
            import serial  # pyserial

            ser = serial.Serial(port, baud, timeout=timeout)
            time.sleep(2.0)  # ESP32/Uno auto-reset on open
        self.ser = ser
        self._offset: Optional[float] = None
        self.lines: deque = deque(maxlen=200)  # recent non-stream lines (debug)
        self._drain(0.3)

    # -- low level -----------------------------------------------------------
    def _readline(self) -> Optional[str]:
        raw = self.ser.readline()
        if not raw:
            return None
        return raw.decode("ascii", errors="replace").strip()

    def _drain(self, seconds: float):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ln = self._readline()
            if ln is None:
                break
            self.lines.append(ln)

    def _host_time(self, fw_ms: int, rx: float) -> float:
        cand = rx - fw_ms / 1000.0
        if self._offset is None or cand < self._offset:
            self._offset = cand
        return fw_ms / 1000.0 + self._offset

    def _parse_stream(self, ln: str, rx: float) -> Optional[RigSample]:
        try:
            _, t_ms, pos, phase, seg = ln.split(",")
            return RigSample(self._host_time(int(t_ms), rx), float(pos), phase, int(seg))
        except ValueError:
            return None

    def send(self, line: str):
        self.ser.write((line.strip() + "\n").encode("ascii"))

    def command(self, line: str, timeout: float = 2.0) -> str:
        """Send a non-motion command and return its reply line."""
        self.send(line)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            ln = self._readline()
            if ln is None:
                continue
            self.lines.append(ln)
            if ln.startswith(("OK", "ERR", "POS", "CFG", "VER", "CMDS", "GRIP ")):
                if ln.startswith("ERR"):
                    raise RigError(ln)
                return ln
        raise RigError(f"timeout waiting for reply to {line!r}")

    # -- RigBase -----------------------------------------------------------------
    def execute(self, line, on_sample=None, timeout: float = 120.0):
        self.send(line)
        name = line.split()[0].upper()
        samples: List[RigSample] = []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            ln = self._readline()
            if ln is None:
                continue
            rx = time.monotonic()
            if ln.startswith("P,"):
                s = self._parse_stream(ln, rx)
                if s:
                    samples.append(s)
                    if on_sample:
                        on_sample(s)
                continue
            self.lines.append(ln)
            if ln.startswith("ERR"):
                raise RigError(ln)
            if ln.startswith("DONE"):
                return samples
        self.stop()
        raise RigError(f"timeout during {name}")

    def home(self) -> None:
        self.execute("HOME", timeout=60.0)

    def position(self) -> float:
        ln = self.command("POS?")
        return float(ln.split()[2])

    def stop(self) -> None:
        self.send("STOP")

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass


class FakeFirmwareSerial:
    """A pyserial-like object that speaks the firmware protocol.

    Used by tests (and ``--fake-serial``) to exercise ``SerialRig`` parsing
    without hardware. Motion is computed with ``plan_command``.
    """

    def __init__(self):
        self.rig = MockRig()
        self.out: deque = deque([b"READY paxini-grip-rig 0.1.0 (fake)\n"])
        self.t_ms0 = 1000
        self.grip_deg, self.grip_limit = 20.0, 0.0

    def _emit(self, s: str):
        self.out.append((s + "\n").encode())

    def write(self, data: bytes):
        for line in data.decode().splitlines():
            self._handle(line.strip())
        return len(data)

    def _handle(self, line: str):
        cmd = line.split()[0].upper() if line else ""
        r = self.rig
        if cmd == "POS?":
            self._emit(f"POS {int(r.t*1000)+self.t_ms0} {r.pos:.4f} I homed={int(r.homed)}")
        elif cmd == "STOP":
            self._emit("OK STOP")
        elif cmd == "HOME":
            self._emit("OK HOME")
            r.home()
            self._emit(f"P,{int(r.t*1000)+self.t_ms0},{r.pos:.4f},M,0")
            self._emit("DONE HOME")
        elif cmd in ("MOVE", "PRESS", "TPA", "POKE", "STICK", "AACC"):
            try:
                samples = r.execute(line)
            except RigError as e:
                self._emit(f"ERR {e}")
                return
            self._emit(f"OK {cmd}")
            for s in samples:
                self._emit(f"P,{int(round(s.t*1000))+self.t_ms0},{s.pos_mm:.4f},{s.phase},{s.seg}")
            self._emit(f"DONE {cmd}")
        elif cmd == "SET":
            self._emit("OK SET")
        elif cmd == "GRIP?":
            self._emit(f"GRIP angle={self.grip_deg:.1f} width_mm=0.0 limit_n={self.grip_limit:.2f}")
        elif cmd == "GRIP":
            parts = line.split()
            if len(parts) < 2:
                self._emit("ERR usage: GRIP <width_mm|Aangle> [force_limit_N]")
                return
            a = parts[1].upper()
            self.grip_deg = float(a[1:]) if a.startswith("A") else 160 - 140 * min(float(a), 60) / 60
            self.grip_limit = float(parts[2]) if len(parts) > 2 else 0.0
            self._emit(f"OK GRIP angle={self.grip_deg:.1f} limit_n={self.grip_limit:.2f}")
        elif cmd in ("GHOLD", "RELEASE"):
            if cmd == "RELEASE":
                self.grip_deg = 20.0
            self._emit(f"OK {cmd}")
        else:
            self._emit("ERR unknown command (HELP)")

    def readline(self) -> bytes:
        return self.out.popleft() if self.out else b""

    def close(self):
        pass
