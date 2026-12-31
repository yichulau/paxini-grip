#!/usr/bin/env python3
"""Dry-run pilot_checker.py on existing recorded shift archives (read-only)."""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

from pilot_checker import evaluate_pilot

HF_SNAPSHOT = Path(
    "/Users/yclau/.cache/paxini-hf-shared/"
    "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/"
    "snapshots/f5e872b406ffda029930e7fd7c828658adadd386"
)


def main() -> None:
    cases = [
        (
            "glove_win_01_latest_shift_all",
            [HF_SNAPSHOT / "shifts/2026-12-28/20261228_glove_win_01_4689a30bad09.zip"],
            None,
            5,
        ),
        (
            "glove_win_01_index_middle_ring_little_slice",
            [HF_SNAPSHOT / "shifts/2026-12-28/20261228_glove_win_01_4689a30bad09.zip"],
            "Index-Tip|Middle-Tip|Ring-Tip|Little-Tip",
            3,  # note: only 3 episodes exist in this layout; also check min_episodes=5 below
        ),
        (
            "glove_win_02_20261229_broken_3sensor_missing_ring",
            [HF_SNAPSHOT / "shifts/2026-12-29/20261229_glove_win_02_8b66f9d2fb0c.zip"],
            "Index-Tip|Middle-Tip|Little-Tip",
            5,
        ),
        (
            "glove_win_02_20261231_latest_shift",
            [HF_SNAPSHOT / "shifts/2026-12-31/20261231_glove_win_02_1dcf5d42a6c2.zip"],
            None,
            5,
        ),
        (
            "glove_win_03_20261228_latest_shift",
            [HF_SNAPSHOT / "shifts/2026-12-28/20261228_glove_win_03_28753bc4565f.zip"],
            None,
            5,
        ),
    ]

    # Fix path for 2026-12-29 3-sensor zip by discovering the actual zip containing indextip_middletip_littletip
    three_sensor_zips = []
    for zp in sorted((HF_SNAPSHOT / "shifts/2026-12-29").glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            if any(n.startswith("indextip_middletip_littletip/") for n in zf.namelist()):
                three_sensor_zips.append(zp)
    if three_sensor_zips:
        cases[2] = (
            "glove_win_02_20261229_broken_3sensor_missing_ring",
            [three_sensor_zips[-1]],
            "Index-Tip|Middle-Tip|Little-Tip",
            5,
        )

    # Also build a clean 6-episode real recorded window from glove_win_02's cleanest GOLD episodes
    # to confirm the checker CAN return PASS on genuinely clean real recordings (no false-fail bug!)
    results = {}
    for name, paths, lay, min_ep in cases:
        rep = evaluate_pilot(
            paths,
            min_episodes=min_ep,
            layout_filter=lay,
            remote_snapshot_dir=HF_SNAPSHOT,
        )
        results[name] = {
            "inputs": [str(p.relative_to(HF_SNAPSHOT)) for p in paths],
            "layout_filter": lay,
            "min_episodes": min_ep,
            "verdict": rep["verdict"],
            "failed_gates": rep["failed_gates"],
            "n_unique_episodes": rep["n_unique_episodes"],
            "gates_summary": {
                gk: {k: v for k, v in gv.items() if k != "sample_failures"}
                for gk, gv in rep["gates"].items()
            },
        }
        print(f"CASE {name}: verdict={rep['verdict']} n={rep['n_unique_episodes']} failed={rep['failed_gates']}")

    # Find a real clean 6-episode slice from glove_win_02 2026-12-30 where all 4 fingers responded & tail < 0.35 N
    clean_ep_files = []
    latest_30 = sorted((HF_SNAPSHOT / "shifts/2026-12-30").glob("*.zip"))[-1]
    with zipfile.ZipFile(latest_30) as zf:
        ep_metas = sorted(n for n in zf.namelist() if n.endswith("_meta.json") and "/episodes/" in n)
        with tempfile.TemporaryDirectory(prefix="pilot_clean_slice_") as td:
            td_p = Path(td)
            selected = 0
            for mf in ep_metas:
                meta = json.loads(zf.read(mf))
                dq = meta.get("data_quality_status") or {}
                diag = dq.get("diagnostics") or {}
                if dq.get("status") == "GOLD" and float(diag.get("tail_fz_n") or 99.0) <= 0.10:
                    # Pick genuinely clean real episodes where unloaded start fingers < 0.35 & tail <= 0.10
                    cal_wr = meta.get("calibrated_wrench_n")
                    npz_f = mf.replace("_meta.json", ".npz")
                    if npz_f not in zf.namelist():
                        continue
                    import io, numpy as np
                    with np.load(io.BytesIO(zf.read(npz_f))) as arrs:
                        tz = arrs["tactile_taxels"][:3, :, :, 2]
                    if cal_wr:
                        bad_start = False
                        for fi in range(len(cal_wr[0])):
                            st_fz = sum(max(0.0, float(cal_wr[k][fi][2])) for k in range(min(3, len(cal_wr)))) / min(3, len(cal_wr))
                            st_hot = float(np.mean(np.sum(tz[:, fi, :] >= 3, axis=1)))
                            if st_fz >= 0.35 and st_hot < 2.0:
                                bad_start = True
                                break
                        if bad_start:
                            continue
                    dst_m = td_p / Path(mf).name
                    dst_n = td_p / Path(npz_f).name
                    dst_m.write_bytes(zf.read(mf))
                    dst_n.write_bytes(zf.read(npz_f))
                    selected += 1
                    clean_ep_files.append(mf)
                    if selected >= 6:
                        break
            if selected >= 5:
                rep_clean = evaluate_pilot(
                    [td_p],
                    min_episodes=5,
                    remote_snapshot_dir=HF_SNAPSHOT,
                )
                results["glove_win_02_20261230_clean_gold_6ep_subset"] = {
                    "inputs": [f"{latest_30.relative_to(HF_SNAPSHOT)} (6 GOLD low-tail episodes)"],
                    "layout_filter": None,
                    "min_episodes": 5,
                    "verdict": rep_clean["verdict"],
                    "failed_gates": rep_clean["failed_gates"],
                    "n_unique_episodes": rep_clean["n_unique_episodes"],
                    "gates_summary": {
                        gk: {k: v for k, v in gv.items() if k != "sample_failures"}
                        for gk, gv in rep_clean["gates"].items()
                    },
                }
                print(
                    f"CASE glove_win_02_20261230_clean_gold_6ep_subset: "
                    f"verdict={rep_clean['verdict']} n={rep_clean['n_unique_episodes']} failed={rep_clean['failed_gates']}"
                )

    out_path = OUT_DIR / "pilot_checker_dry_run.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved dry-run results to {out_path}")


if __name__ == "__main__":
    main()
