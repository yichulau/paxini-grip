"""Command-line interface for the paxini-grip SDK."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

from .boards import HandFrame, HighSpeedBoard, MockBreadBoard, SerialBoard
from .recorder import save_hand_frames_csv
from .registry import list_sensors
from .transport import list_ports


def _cmd_list() -> int:
    ports = list_ports()
    if not ports:
        print("No serial ports found.")
        return 0
    for p in ports:
        print(p)
    return 0


def _cmd_sensors() -> int:
    print(f"{'Part Code':16s} {'Model':28s} {'Geometry':18s} {'Pts':>4s}")
    print("-" * 70)
    for s in list_sensors():
        print(f"{s.vendor_part_code:16s} {s.sensor_model:28s} {s.geometry:18s} {s.n_points:4d}")
    return 0


def _cmd_stream(args: argparse.Namespace, *, record_out: Optional[Path] = None) -> int:
    captured: List[HandFrame] = []
    if args.board == "mock":
        ctx = MockBreadBoard(sensor=args.sensor, condition=args.condition, realtime=args.realtime)
    elif args.board == "high-speed":
        ctx = HighSpeedBoard(args.port, auto_track_tare=args.auto_tare)
    else:
        ctx = SerialBoard(args.port, sensor=args.sensor, auto_track_tare=args.auto_tare)

    with ctx as board:
        if args.board == "high-speed":
            print("Firmware:", board.read_version())
            layout = board.read_layout()
            print("Active modules:", layout.active_modules, "Point counts:", layout.point_counts)
        if args.calibrate:
            board.calibrate()
            print("Hardware zero-calibration sent.")
        try:
            for frame in board.stream(duration_s=args.duration, max_frames=args.max_frames):
                captured.append(frame)
                if frame.seq == 1 or frame.seq % args.print_every == 0:
                    parts = [
                        f"{name}=(Fx:{m.fx:+.2f}, Fy:{m.fy:+.2f}, Fz:{m.fz:.2f}N, {m.n_points}pts)"
                        for name, m in frame.modules.items()
                    ]
                    print(f"[{frame.timestamp_s:6.2f}s #{frame.seq:04d}] " + " | ".join(parts))
        except KeyboardInterrupt:
            print("\nStopped by user.")

    if record_out is not None and captured:
        save_hand_frames_csv(captured, record_out, module_name=args.module)
        print(f"Saved {len(captured)} frames to {record_out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="paxini-grip", description="In-house PaXini PX-6AX GEN3 SDK CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Discover attached USB-serial ports")
    sub.add_parser("sensors", help="Print all 12 supported PaXini PX-6AX GEN3 sensor SKUs")

    for name, help_text in [("smoke", "Stream live tactile readings"), ("record", "Record tactile stream to CSV")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--board", choices=["high-speed", "serial", "mock"], default="high-speed")
        p.add_argument("--port", default="/dev/ttyUSB0", help="Serial port (COM7, /dev/ttyUSB0, /dev/cu.usbserial-*)")
        p.add_argument("--sensor", default="PXSR-STDDP03G", help="Vendor part code (required for serial/mock)")
        p.add_argument("--condition", default="fresh_optimal", help="Bread condition when --board mock")
        p.add_argument("--calibrate", action="store_true", help="Send hardware zero-calibration before streaming")
        p.add_argument("--auto-tare", action="store_true", help="Enable rolling thermal-drift software auto-tare")
        p.add_argument("--duration", type=float, default=5.0, help="Capture duration in seconds")
        p.add_argument("--max-frames", type=int, default=None, help="Optional maximum frame count")
        p.add_argument("--print-every", type=int, default=10, help="Print status every N frames")
        p.add_argument("--realtime", action="store_true", help="Pace mock stream in real time")
        p.add_argument("--module", default=None, help="Module name to export when recording multi-finger CSV")
        if name == "record":
            p.add_argument("--out", type=Path, required=True, help="Output CSV file path")

    args = parser.parse_args(argv)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "sensors":
        return _cmd_sensors()
    if args.cmd == "smoke":
        return _cmd_stream(args)
    if args.cmd == "record":
        return _cmd_stream(args, record_out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
