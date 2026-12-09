"""Command-line interface for the paxini-grip SDK (GEN3 + GEN4)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

from .boards import Gen4SerialBoard, HandFrame, HighSpeedBoard, MockBreadBoard, SerialBoard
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


def _cmd_sensors(gen: Optional[str] = None) -> int:
    print(f"{'Gen':5s} {'Part Code':20s} {'Model':30s} {'Geometry':18s} {'Pts':>4s} {'DefID':>5s}")
    print("-" * 88)
    for s in list_sensors(generation=gen):
        print(
            f"{s.generation:5s} {s.vendor_part_code:20s} {s.sensor_model:30s} "
            f"{s.geometry:18s} {s.n_points:4d} {s.default_device_id:5d}"
        )
    return 0


def _cmd_probe(port: str) -> int:
    """Auto-detect whether an attached USB board speaks GEN4 UART, GEN3 High-Speed, or GEN3 Serial."""
    print(f"Probing {port} at 921600 8N1...")

    # 1. Try PX6AX GEN4 UART (addr 20050, device IDs 3, 1, 2, 4, 5, 6)
    try:
        with Gen4SerialBoard(port, response_timeout=0.35) as b4:
            found_id = b4.probe_device_id()
            frame = b4.read_once(apply_tare=False)
            m = frame.first_module()
            print(
                f"  [MATCH] PX6AX GEN4 UART detected! device_id={found_id} "
                f"resultant=(Fx:{m.fx:+.2f}, Fy:{m.fy:+.2f}, Fz:{m.fz:.2f}N)"
            )
            return 0
    except Exception as exc:
        print(f"  [skip ] GEN4 UART: {exc}")

    # 2. Try GEN3 High-Speed Communication Board
    try:
        with HighSpeedBoard(port, response_timeout=0.4) as hs:
            ver = hs.read_version()
            layout = hs.read_layout()
            print(
                f"  [MATCH] PX6AX GEN3 High-Speed Board detected! "
                f"version={ver!r} active_modules={layout.active_modules} points={layout.point_counts}"
            )
            return 0
    except Exception as exc:
        print(f"  [skip ] GEN3 High-Speed Board: {exc}")

    # 3. Try GEN3 Single-Channel Serial Converter Board
    try:
        with SerialBoard(port, sensor="PXSR-STDDP03G", response_timeout=0.4) as sb:
            frame = sb.read_once(apply_tare=False)
            m = frame.first_module()
            print(
                f"  [MATCH] PX6AX GEN3 Serial Converter Board detected! "
                f"resultant=(Fx:{m.fx:+.2f}, Fy:{m.fy:+.2f}, Fz:{m.fz:.2f}N)"
            )
            return 0
    except Exception as exc:
        print(f"  [skip ] GEN3 Serial Converter Board: {exc}")

    print("No GEN4/GEN3 response detected. Check USB data cable, baudrate, or board power LED.")
    return 1


def _cmd_stream(args: argparse.Namespace, *, record_out: Optional[Path] = None) -> int:
    captured: List[HandFrame] = []
    if args.board == "mock":
        ctx = MockBreadBoard(sensor=args.sensor, condition=args.condition, realtime=args.realtime)
    elif args.board == "gen4":
        ctx = Gen4SerialBoard(
            args.port,
            sensor=args.sensor,
            device_id=args.device_id,
            auto_track_tare=args.auto_tare,
        )
    elif args.board == "high-speed":
        ctx = HighSpeedBoard(args.port, auto_track_tare=args.auto_tare)
    else:
        ctx = SerialBoard(args.port, sensor=args.sensor, auto_track_tare=args.auto_tare)

    with ctx as board:
        if args.board == "high-speed":
            print("Firmware:", board.read_version())
            layout = board.read_layout()
            print("Active modules:", layout.active_modules, "Point counts:", layout.point_counts)
        elif args.board == "gen4" and args.device_id is None:
            found_id = board.probe_device_id()
            print(f"Auto-detected GEN4 device_id={found_id} ({board.n_points} taxels)")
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
    parser = argparse.ArgumentParser(prog="paxini-grip", description="In-house PaXini PX-6AX GEN3/GEN4 SDK CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Discover attached USB-serial ports")
    p_sens = sub.add_parser("sensors", help="Print all supported PaXini GEN3 & GEN4 sensor SKUs")
    p_sens.add_argument("--gen", choices=["GEN3", "GEN4"], default=None, help="Filter by generation")

    p_probe = sub.add_parser("probe", help="Auto-detect GEN4 UART vs GEN3 High-Speed vs GEN3 Serial on a port")
    p_probe.add_argument("--port", required=True, help="Serial port (COM7, /dev/ttyUSB0, /dev/cu.usbserial-*)")

    for name, help_text in [("smoke", "Stream live tactile readings"), ("record", "Record tactile stream to CSV")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--board", choices=["gen4", "high-speed", "serial", "mock"], default="gen4")
        p.add_argument("--port", default="/dev/ttyUSB0", help="Serial port (COM7, /dev/ttyUSB0, /dev/cu.usbserial-*)")
        p.add_argument("--sensor", default="PX6AX-GEN4-DP-S2015-Elite", help="Sensor model or vendor part code")
        p.add_argument("--device-id", type=int, default=None, help="Optional GEN4 UART device ID (auto-probed if omitted)")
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
        return _cmd_sensors(args.gen)
    if args.cmd == "probe":
        return _cmd_probe(args.port)
    if args.cmd == "smoke":
        return _cmd_stream(args)
    if args.cmd == "record":
        return _cmd_stream(args, record_out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
