"""Raw serial capture + protocol identification for an unknown PaXini board (GEN4 day one).

``paxini-grip sniff --port /dev/ttyUSB0`` does, for every candidate baud rate:

1. opens the port (8N1) and **listens passively** (auto-push boards talk on their own);
2. optionally sends harmless **GEN3-style read probes** (version read, resultant / taxel reads at the GEN3 *and*
   GEN4 register addresses, ``55 AA`` request frames) and records the answers;
3. **logs every byte** (hex log + raw ``.bin`` per baud);
4. runs the **candidate frame parsers** over what came back and ranks the baud rates.

Parsers tried: GEN3 fin_master (``AA 55`` + LRC), GEN3 High-Speed response (``AA 55`` + LRC), GEN3 auto-push
(``AA 56`` + LRC), then a *generic* analyser (repeating header + fixed period + which checksum validates:
LRC / sum8 / xor8 / Paxini CRC8 / Modbus CRC16). Nothing here is GEN4-confirmed: GEN4's USB-board framing is not
public. The output tells the team which assumption survives contact with the hardware.

The probes only READ (no writes / no zeroing), so they are safe to run on a live sensor.
Analysis also works offline on a saved capture: ``paxini-grip sniff --analyze capture.bin``.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .exceptions import PaxiniError
from .protocol import (
    FIN_ADDR_DISTRIBUTED,
    FIN_ADDR_RESULTANT,
    FIN_ADDR_RESULTANT_GEN4,
    FIN_FC_FORCE,
    GEN4_RESULTANT_SCALE_N,
    HS_FC_READ,
    REG_VERSION,
    REG_VERSION_LEN,
    build_fin_request,
    build_hs_request,
    compute_lrc,
    decode_force_3bytes,
    decode_resultant_gen4,
    paxini_crc8,
    parse_auto_push,
    parse_fin_response,
    parse_hs_response,
)

# Most likely first. 921600 is the documented GEN3 rate; the rest cover common MCU / USB-UART rates.
DEFAULT_BAUDS: Tuple[int, ...] = (921600, 115200, 460800, 1000000, 2000000, 230400, 3000000, 1500000, 576000,
                                  500000, 57600, 38400, 19200, 9600)

Opener = Callable[[str, int], object]  # (port, baud) -> pyserial-like object


# ---- probes -------------------------------------------------------------------------------


def default_probes(device_ids: Sequence[int] = (0x01,)) -> List[Tuple[str, bytes]]:
    """Read-only request frames. Names say what a valid answer would prove."""
    probes: List[Tuple[str, bytes]] = [
        ("hs-version(GEN3 high-speed board)", build_hs_request(HS_FC_READ, REG_VERSION, data_len=REG_VERSION_LEN)),
    ]
    for d in device_ids:
        probes += [
            (f"fin[{d}] resultant@1008 x3 (GEN3)",
             build_fin_request(FIN_FC_FORCE, FIN_ADDR_RESULTANT, read=True, data_len=3, device_id=d)),
            (f"fin[{d}] resultant@20050 x6 (GEN4, spi-confirmed addr)",
             build_fin_request(FIN_FC_FORCE, FIN_ADDR_RESULTANT_GEN4, read=True, data_len=6, device_id=d)),
            (f"fin[{d}] taxels@1038 x3 (first taxel, both gens)",
             build_fin_request(FIN_FC_FORCE, FIN_ADDR_DISTRIBUTED, read=True, data_len=3, device_id=d)),
            (f"fin[{d}] taxels@1038 x255 (85 taxels = GEN4 DP-S2015)",
             build_fin_request(FIN_FC_FORCE, FIN_ADDR_DISTRIBUTED, read=True, data_len=255, device_id=d)),
        ]
    return probes


# ---- analysis -----------------------------------------------------------------------------


@dataclass
class FrameHit:
    kind: str       # gen3-fin | gen3-hs | gen3-autopush | head-bad-lrc
    offset: int
    length: int
    detail: str = ""
    raw_hex: str = ""


def _checksums(frame: bytes) -> Dict[str, bool]:
    """Which checksum conventions validate a frame whose last byte(s) are the checksum."""
    body, last = frame[:-1], frame[-1]
    res = {
        "lrc(2s-compl sum8)": compute_lrc(body) == last,
        "sum8": (sum(body) & 0xFF) == last,
        "xor8": _xor(body) == last,
        "paxini-crc8(init FF, receive-side == 0)": paxini_crc8(frame) == 0,
        "crc8-over-body": paxini_crc8(body) == last,
    }
    if len(frame) > 3:
        b2 = frame[:-2]
        c = _crc16_modbus(b2)
        res["crc16-modbus LE"] = c.to_bytes(2, "little") == frame[-2:]
        res["crc16-modbus BE"] = c.to_bytes(2, "big") == frame[-2:]
    return res


def _xor(b: bytes) -> int:
    x = 0
    for v in b:
        x ^= v
    return x


def _crc16_modbus(b: bytes) -> int:
    c = 0xFFFF
    for v in b:
        c ^= v
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return c


def _describe_fin(resp) -> str:
    d = f"dev={resp.device_id} fc=0x{resp.func_code:02X} addr={resp.addr} len={resp.data_len} status=0x{resp.status:02X}"
    if resp.addr == FIN_ADDR_RESULTANT_GEN4 and len(resp.data) >= 6:
        fx, fy, fz = decode_resultant_gen4(resp.data, flip_fz=True)
        k = GEN4_RESULTANT_SCALE_N
        d += f" -> GEN4 resultant F=({fx * k:+.2f}, {fy * k:+.2f}, {fz * k:+.2f}) N [press=+Fz]"
    elif resp.addr == FIN_ADDR_RESULTANT and len(resp.data) >= 3:
        fx, fy, fz = decode_force_3bytes(resp.data)
        d += f" -> GEN3 resultant F=({fx * .1:+.1f}, {fy * .1:+.1f}, {fz * .1:+.1f}) N"
    elif resp.addr == FIN_ADDR_DISTRIBUTED:
        d += f" -> taxel block {len(resp.data)} B ({len(resp.data) // 3} taxels if 3 B each)"
    return d


def find_frames(buf: bytes) -> List[FrameHit]:
    """Scan ``buf`` for GEN3-style frames (LRC-validated)."""
    hits: List[FrameHit] = []
    i, n = 0, len(buf)
    while i < n - 1:
        head = buf[i : i + 2]
        if head == b"\xAA\x55":
            seg = buf[i : i + 4096]
            try:
                r = parse_fin_response(seg)
                hits.append(FrameHit("gen3-fin", i, len(r.raw), _describe_fin(r), r.raw.hex(" ")))
                i += len(r.raw)
                continue
            except PaxiniError:
                pass
            try:
                r2 = parse_hs_response(seg)
                hits.append(FrameHit("gen3-hs", i, len(r2.raw),
                                     f"fc=0x{r2.func_code:02X} reg=0x{r2.reg_addr:04X} {len(r2.data)} B data",
                                     r2.raw.hex(" ")))
                i += len(r2.raw)
                continue
            except PaxiniError:
                hits.append(FrameHit("head-bad-lrc", i, 0, "AA 55 seen but no valid fin/hs frame", seg[:16].hex(" ")))
        elif head == b"\xAA\x56":
            try:
                p = parse_auto_push(buf[i : i + 8192])
                hits.append(FrameHit("gen3-autopush", i, len(p.raw), f"payload {len(p.payload)} B err={p.error_code}",
                                     p.raw[:32].hex(" ")))
                i += len(p.raw)
                continue
            except PaxiniError:
                hits.append(FrameHit("head-bad-lrc", i, 0, "AA 56 seen but invalid", buf[i : i + 16].hex(" ")))
        i += 1
    return hits


def generic_candidates(buf: bytes, max_period: int = 4096) -> List[dict]:
    """Find a repeating 2-byte header with a dominant spacing, then test checksum conventions on those frames."""
    if len(buf) < 32:
        return []
    pos: Dict[bytes, List[int]] = {}
    for i in range(len(buf) - 1):
        pos.setdefault(buf[i : i + 2], []).append(i)
    out = []
    for head, idx in pos.items():
        if len(idx) < 4:
            continue
        gaps = Counter(b - a for a, b in zip(idx, idx[1:]) if 4 <= b - a <= max_period)
        if not gaps:
            continue
        period, cnt = gaps.most_common(1)[0]
        share = cnt / max(1, len(idx) - 1)
        if share < 0.6 or cnt < 3:
            continue
        frames = [buf[a : a + period] for a in idx if a + period <= len(buf)]
        tallies: Counter = Counter()
        for f in frames:
            for name, ok in _checksums(f).items():
                tallies[name] += bool(ok)
        best = tallies.most_common(1)[0] if tallies else ("none", 0)
        out.append({
            "header": head.hex(" "), "period": period, "frames": len(frames), "period_share": round(share, 2),
            "best_checksum": best[0] if best[1] >= max(2, 0.8 * len(frames)) else None,
            "checksum_pass": {k: f"{v}/{len(frames)}" for k, v in tallies.items() if v},
            "sample": frames[0][:24].hex(" "),
        })
    out.sort(key=lambda c: (c["best_checksum"] is not None, c["frames"], c["period_share"]), reverse=True)
    return out[:5]


def analyze(buf: bytes) -> dict:
    """Run every candidate parser on one capture. ``score`` ranks baud rates (valid frames dominate)."""
    n = len(buf)
    hits = find_frames(buf)
    valid = [h for h in hits if h.kind != "head-bad-lrc"]
    c = Counter(buf)
    printable = sum(v for k, v in c.items() if 32 <= k < 127 or k in (9, 10, 13))
    junk = sum(c.get(k, 0) for k in (0x00, 0xFF, 0xFE, 0xFC, 0xE0, 0x80, 0xF8))
    gen = generic_candidates(buf)
    score = 100 * len(valid) + (10 if any(g["best_checksum"] for g in gen) else 0) + (1 if n else 0)
    verdict = "no data"
    if valid:
        verdict = "GEN3-style frames valid (LRC ok): " + ", ".join(sorted({h.kind for h in valid}))
    elif any(g["best_checksum"] for g in gen):
        g0 = next(g for g in gen if g["best_checksum"])
        verdict = f"unknown protocol, repeating frames: header {g0['header']} period {g0['period']} B, checksum {g0['best_checksum']}"
    elif n and printable / n > 0.9:
        verdict = "mostly ASCII text (boot banner / ASCII protocol?) -> read raw log"
    elif n and junk / n > 0.6:
        verdict = "mostly 00/FF/FE/80-type bytes: typical wrong-baud framing errors"
    elif n:
        verdict = "bytes received but no known framing validated (see generic candidates / raw log)"
    return {
        "n_bytes": n, "score": score, "verdict": verdict,
        "printable_ratio": round(printable / n, 3) if n else 0.0,
        "junk_ratio": round(junk / n, 3) if n else 0.0,
        "frames": [asdict(h) for h in hits[:20]], "n_valid_frames": len(valid),
        "n_bad_head": len(hits) - len(valid), "generic": gen,
        "head_hex": buf[:48].hex(" "),
    }


# ---- capture ------------------------------------------------------------------------------


def _open_pyserial(port: str, baud: int):
    try:
        import serial  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pyserial is required: pip install pyserial") from exc
    return serial.Serial(port=port, baudrate=baud, bytesize=8, parity="N", stopbits=1, timeout=0.02,
                         write_timeout=0.5, rtscts=False, xonxoff=False)


def _drain(ser, seconds: float, sink: bytearray, stop_after_quiet: Optional[float] = None) -> None:
    end = time.monotonic() + seconds
    last_rx = time.monotonic()
    while time.monotonic() < end:
        waiting = getattr(ser, "in_waiting", 0)
        chunk = ser.read(waiting or 1)
        if chunk:
            sink.extend(chunk)
            last_rx = time.monotonic()
        elif stop_after_quiet is not None and time.monotonic() - last_rx > stop_after_quiet and sink:
            break


@dataclass
class BaudResult:
    baud: int
    rx_bytes: int
    passive_bytes: int
    probes_answered: int
    analysis: dict
    error: str = ""
    probe_log: List[dict] = field(default_factory=list)


def sniff(
    port: str,
    bauds: Sequence[int] = DEFAULT_BAUDS,
    *,
    listen_s: float = 1.0,
    probe: bool = True,
    probe_wait_s: float = 0.3,
    device_ids: Sequence[int] = (0x01,),
    out_dir: Optional[Path] = None,
    opener: Opener = _open_pyserial,
    log: Callable[[str], None] = print,
) -> dict:
    """Try each baud rate, capture, analyse. Returns the summary dict (also written to ``out_dir/summary.json``)."""
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    hexlog = open(out / "sniff.log", "w", encoding="utf-8") if out else None
    t0 = time.monotonic()

    def note(baud, direction, data: bytes):
        if hexlog and data:
            hexlog.write(f"{time.monotonic() - t0:9.3f} {baud:>8} {direction} {data.hex(' ')}\n")
            hexlog.flush()

    results: List[BaudResult] = []
    try:
        for baud in bauds:
            try:
                ser = opener(port, baud)
            except Exception as e:  # port busy / baud unsupported by the adapter
                results.append(BaudResult(baud, 0, 0, 0, analyze(b""), error=f"{type(e).__name__}: {e}"))
                log(f"[{baud:>8}] cannot open: {e}")
                continue
            rx = bytearray()
            try:
                if hasattr(ser, "reset_input_buffer"):
                    ser.reset_input_buffer()
                passive = bytearray()
                _drain(ser, listen_s, passive)
                note(baud, "RX(passive)", bytes(passive))
                rx.extend(passive)
                answered, plog = 0, []
                if probe:
                    for name, frame in default_probes(device_ids):
                        before = len(rx)
                        ser.write(frame)
                        note(baud, "TX", frame)
                        buf = bytearray()
                        _drain(ser, probe_wait_s, buf, stop_after_quiet=0.05)
                        note(baud, "RX", bytes(buf))
                        rx.extend(buf)
                        if len(rx) > before:
                            answered += 1
                        plog.append({"probe": name, "tx": frame.hex(" "), "rx": bytes(buf).hex(" ")[:200],
                                     "rx_bytes": len(buf)})
            finally:
                if hasattr(ser, "close"):
                    ser.close()
            an = analyze(bytes(rx))
            results.append(BaudResult(baud, len(rx), len(passive), answered, an, probe_log=plog))
            if out:
                (out / f"rx_{baud}.bin").write_bytes(bytes(rx))
            log(f"[{baud:>8}] rx={len(rx):6d} B (passive {len(passive)}) probes answered {answered}/{len(plog)}  "
                f"valid frames {an['n_valid_frames']}  -> {an['verdict']}")
    finally:
        if hexlog:
            hexlog.close()
    results.sort(key=lambda r: r.analysis["score"], reverse=True)
    best = results[0] if results else None
    summary = {
        "port": port, "probe": probe, "bauds_tried": [r.baud for r in results],
        "best_baud": best.baud if best and best.analysis["score"] > 1 else None,
        "best_verdict": best.analysis["verdict"] if best else "no results",
        "results": [asdict(r) for r in results],
        "advice": advice(results),
    }
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def advice(results: Sequence[BaudResult]) -> List[str]:
    """Plain-language next steps from the outcome."""
    tips: List[str] = []
    if not results or all(r.rx_bytes == 0 for r in results):
        tips += [
            "Nothing received at any baud rate. Check, in this order:",
            "  1. Power: sensor VDD must be 3-5 V (GEN4 spec); is the board's power LED on?",
            "  2. Is this really a USB board? A bare board with a JST/UART header needs a USB-UART adapter (3.3 V logic) "
            "wired TX<->RX crossed with GND shared.",
            "  3. Swap TX/RX; try another port (ls /dev/ttyUSB* /dev/ttyACM*; Windows: Device Manager -> Ports).",
            "  4. UART mode of the bare sensor needs CS3/CS2/CS1 low or unconnected at power-up (GEN3 manual 5.2); "
            "SPI mode needs them high. Power-cycle the sensor after changing them.",
            "  5. Try --listen 5 (some boards stream only after a trigger) and a different cable / USB port.",
        ]
        return tips
    best = results[0]
    if best.analysis["n_valid_frames"]:
        tips.append(f"GEN3-style LRC frames are valid at {best.baud} baud: the GEN3 framing carries over. "
                    f"Try: paxini-grip smoke --board serial --sensor-gen 4 --port <port> --baud {best.baud}")
        kinds = {f["kind"] for f in best.analysis["frames"]}
        if "gen3-autopush" in kinds:
            tips.append("Auto-push frames seen: it behaves like the High-Speed board (use --board high-speed).")
        details = " ".join(f["detail"] for f in best.analysis["frames"])
        if "GEN4 resultant" in details:
            tips.append("The 20050 resultant answered: GEN4 register map is confirmed over UART.")
        if "GEN3 resultant" in details:
            tips.append("The GEN3 resultant @1008 answered: this sensor/board speaks the GEN3 register map.")
    elif best.analysis["generic"]:
        tips.append("Repeating frames found but not GEN3-framed: send the raw logs (rx_*.bin, sniff.log) to be reverse-engineered; "
                    "see 'generic' candidates (header/period/checksum) in summary.json.")
    elif best.rx_bytes:
        tips.append("Bytes arrive but nothing validates: likely a wrong baud/parity or an ASCII/other protocol. "
                    "Inspect sniff.log; try the neighbouring bauds with --baud.")
    else:
        tips.append("Silent at all rates tried.")
    return tips


def parse_bauds(text: str) -> List[int]:
    """'921600,115200' | 'all' | '' -> list."""
    if not text or text.lower() == "all":
        return list(DEFAULT_BAUDS)
    return [int(x) for x in text.split(",") if x.strip()]


def format_report(summary: dict) -> str:
    lines = [f"Port {summary['port']}  bauds tried: {len(summary['bauds_tried'])}  probes: {summary['probe']}"]
    lines.append(f"BEST: baud={summary['best_baud']}  {summary['best_verdict']}")
    for r in summary["results"][:3]:
        lines.append(f"  {r['baud']:>8}: {r['rx_bytes']} B, score {r['analysis']['score']}, {r['analysis']['verdict']}")
        for f in r["analysis"]["frames"][:4]:
            lines.append(f"      {f['kind']} @+{f['offset']}: {f['detail']}")
        for g in r["analysis"]["generic"][:2]:
            lines.append(f"      generic: head {g['header']} period {g['period']} B x{g['frames']} checksum={g['best_checksum']}")
        if r["analysis"]["n_bytes"]:
            lines.append(f"      first bytes: {r['analysis']['head_hex']}")
    lines += summary["advice"]
    return "\n".join(lines)
