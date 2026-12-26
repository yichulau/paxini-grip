#!/usr/bin/env python3
"""Live bench check for Paxini GEN4 High-Speed board (ADAPTER_FW02.40).

Modes:
  1) Baseline & noise check (default, 3 s zero-load):
       python scripts/bench_check.py --calibrate
  2) Known-weight scale check (e.g. rest a 200 g phone/weight on one tip):
       python scripts/bench_check.py --weight-g 200 --duration 6
  3) Crusty bread pilot press (press your crusty roll/crumb during the capture):
       python scripts/bench_check.py --bread --calibrate --duration 8
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from paxini_grip.features import count_drops, factory_qa_verdict
from paxini_grip.gen import generation
from paxini_grip.sensor import detect_paxini_port, open_sensor_reader


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=None, help="Serial port (auto-detected if omitted).")
    p.add_argument("--duration", type=float, default=4.0, help="Capture seconds (default: 4.0).")
    p.add_argument("--calibrate", action="store_true", help="Tare/zero baseline before capture (keep tips unloaded).")
    p.add_argument("--weight-g", type=float, default=None, help="Known mass in grams placed on one tip for N/LSB check.")
    p.add_argument("--bread", action="store_true", help="Analyze capture as a crusty-bread pilot press (crackle, shear, L/R CV).")
    args = p.parse_args()

    port = args.port or detect_paxini_port("")
    if not port:
        sys.exit("No Paxini USB port found (COM*, /dev/cu.usbmodem*, or /dev/cu.usbserial*). Plug board in first.")

    with generation(4):
        reader = open_sensor_reader(port, backend="paxini-sdk", gen=4, calibrate=args.calibrate)
        try:
            print(f"Connected: {port} | FW: {reader.version!r} | Modules: {reader.modules}")
            if args.weight_g is not None:
                print(f"Place {args.weight_g:.1f} g ({args.weight_g * 0.00980665:.2f} N) on one fingertip now ...")
            elif args.bread:
                print(f"Press your crusty bread against the fingertips during the next {args.duration:.1f} s ...")
            else:
                print(f"Sampling zero-load baseline for {args.duration:.1f} s (keep tips untouched) ...")

            reader.start_capture()
            t0 = time.monotonic()
            while time.monotonic() - t0 < args.duration:
                time.sleep(0.25)
                b_live = reader.latest(0.3)
                if len(b_live):
                    fz_now = np.nanmean(b_live.fz, axis=0)
                    parts = "  |  ".join(f"{m}: Fz={f:+.2f} N" for m, f in zip(reader.modules, fz_now))
                    print(f"  t={time.monotonic() - t0:4.1f}s  {parts}", flush=True)

            batch = reader.stop_capture()
        finally:
            reader.close()

    if len(batch) < 5:
        sys.exit(f"Too few frames captured ({len(batch)}). Check if another script holds {port}.")

    dt = float(batch.t[-1] - batch.t[0])
    hz = (len(batch) - 1) / dt if dt > 0 else 0.0
    print(f"\n=== Capture Summary ({len(batch)} frames in {dt:.2f} s = {hz:.1f} Hz) ===")

    peaks = []
    drops_all = []
    shears = []
    for i, name in enumerate(batch.modules):
        fx, fy, fz = batch.fx[:, i], batch.fy[:, i], batch.fz[:, i]
        tax = batch.taxels_fz[:, i, :]
        tax_max = np.nanmax(tax, axis=1)
        tax_sum = np.nansum(np.clip(tax, 0, None), axis=1)
        shear = np.hypot(fx, fy)

        # 5-frame median before drop counting (matches paxini_grip.features.crust_features)
        pad = np.pad(fz, 2, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
        drops = count_drops(med, thr=0.2)

        peaks.append(float(np.nanmax(fz)))
        drops_all.append(float(len(drops)))
        shears.append(float(np.nanmax(shear)))

        print(
            f"  {name:11s} | Fz mean={np.nanmean(fz):+.3f} N  std={np.nanstd(fz):.3f} N  peak={np.nanmax(fz):.2f} N"
            f" | peak shear={np.nanmax(shear):.2f} N | active taxels(max)={(np.nanmax(tax, axis=0) > 0.05).sum():2d}/85"
            f" | taxel sum(peak)={np.nanmax(tax_sum):.2f} N | crackle drops={len(drops)}"
        )

    if args.weight_g is not None:
        expected_n = args.weight_g * 0.00980665
        loaded_idx = int(np.argmax(peaks))
        measured_n = float(np.percentile(batch.fz[:, loaded_idx], 80))
        ratio = measured_n / expected_n if expected_n > 0 else float("nan")
        print(
            f"\n[Weight Check] {batch.modules[loaded_idx]}: expected={expected_n:.2f} N, "
            f"reported(p80)={measured_n:.2f} N -> ratio={ratio:.2f}x "
            f"(~1.0x = 0.1 N/LSB confirmed; ~2.0x = board is actually 0.05 N/LSB)"
        )

    if args.bread:
        peaks_arr = np.asarray(peaks, dtype=float)
        cv = float(peaks_arr.std() / peaks_arr.mean()) if len(peaks_arr) > 1 and peaks_arr.mean() > 0 else float("nan")
        verdict = factory_qa_verdict(
            {
                "crust_peak_n": float(peaks_arr.mean()),
                "crust_drops": float(np.mean(drops_all)),
                "crust_sensor_cv": cv,
                "crust_shear_peak_n": float(np.mean(shears)),
            }
        )
        print(f"\n[Pilot Bread QA] {verdict['label']}")
        print(f"  Action : {verdict['action']}")
        print(f"  Reason : {verdict['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
