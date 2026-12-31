#!/usr/bin/env python3
"""Generate exact non-overlapping quarantine proposal CSV and JSON (read-only; deletes nothing)."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    with (OUT_DIR / "episode_metrics.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with (OUT_DIR / "calibration_epochs.csv").open(encoding="utf-8") as fh:
        cals = list(csv.DictReader(fh))

    severe_drift_cals = {
        (c["device_id"], c["calibration_id"])
        for c in cals
        if int(c["n_eps"]) >= 10 and float(c["ir_pct"]) >= 60.0
    }
    dead_index_cals = {
        ("glove_win_02", "cal_20261228T111907Z_43240286"),
        ("glove_win_02", "cal_20261228T111731Z_096dcf6a"),
        ("glove_win_02", "cal_20261228T104722Z_e0baf66e"),
        ("glove_win_02", "cal_20261230T105739Z_7cb562f7"),
    }

    # Assign mutually exclusive quarantine tier to every unique episode
    tier_counts = Counter()
    group_rows: Dict[tuple, Dict[str, Any]] = {}
    ep_quarantine_list: List[Dict[str, Any]] = []

    for r in rows:
        dev = r["device_id"]
        lay = r["finger_names"]
        st = r["qc_status"]
        cal_key = (dev, r["calibration_id"])
        cal_tail3 = float(r["cal_tail3_fz"])
        all_zero_hot = r["all_tail3_zero_hot"] == "True"
        elev_flat = r["any_elevated_flat_cal"] == "True"

        if lay in ("Index-Tip|Middle-Tip|Little-Tip", "Thumb-Tip|Middle-Tip|Ring-Tip|Little-Tip"):
            tier = "Q1_BROKEN_SENSOR_LAYOUT"
            reason = f"Unverified/broken layout ({lay}); missing mandatory named sensor"
        elif st in ("REVIEW", "REJECTED"):
            tier = "Q2_EXISTING_QC_QUARANTINE"
            reason = f"Existing QC {st} ({r['qc_reasons']})"
        elif dev == "glove_win_02" and lay == "Thumb-Tip|Index-Tip|Middle-Tip|Ring-Tip":
            tier = "Q3_LAYOUT_SEGREGATION_REQUIRED"
            reason = "Thumb-first 4-sensor layout on glove_win_02; keep segregated by sensor NAME (never mix by index)"
        elif cal_key in dead_index_cals and r["f_index_zero_stuck"] == "True":
            tier = "Q4_SILENT_DEAD_CHANNEL_GOLD"
            reason = f"GOLD episode with zero-stuck Index-Tip inside dead-channel calibration epoch ({r['calibration_id']})"
        elif (cal_tail3 >= 0.45 and all_zero_hot) or elev_flat:
            tier = "Q5_DRIFTED_BASELINE_GOLD"
            reason = f"GOLD episode slipped past 30%*peak gate despite drifted unloaded tail_fz={cal_tail3:.2f}N (zero hot taxels)"
        elif cal_key in severe_drift_cals:
            tier = "Q6_SEVERE_DRIFT_EPOCH_REVIEW"
            reason = f"GOLD episode inside severe-drift calibration epoch ({r['calibration_id']}, >=60% IR)"
        else:
            tier = "CLEAN_KEEP"
            reason = "Verified 4-sensor GOLD with clean baseline (<0.45N unloaded tail) and clean calibration epoch"

        tier_counts[(dev, tier)] += 1
        gkey = (dev, r["date"], r["shift_id"], r["session_id"], lay, tier)
        if gkey not in group_rows:
            group_rows[gkey] = {
                "device_id": dev,
                "date": r["date"],
                "shift_id": r["shift_id"],
                "session_id": r["session_id"],
                "finger_names": lay,
                "quarantine_tier": tier,
                "episode_count": 0,
                "gold_count": 0,
                "review_count": 0,
                "rejected_count": 0,
                "ir_count": 0,
                "shift_zips_count": set(),
                "sample_reason": reason,
            }
        g = group_rows[gkey]
        g["episode_count"] += 1
        if st == "GOLD":
            g["gold_count"] += 1
        elif st == "REVIEW":
            g["review_count"] += 1
        elif st == "REJECTED":
            g["rejected_count"] += 1
        if r["has_incomplete_release"] == "True":
            g["ir_count"] += 1
        g["shift_zips_count"].add(r["shift_zip"])

        if tier != "CLEAN_KEEP":
            ep_quarantine_list.append({
                "raw_tactile_sha256": r["raw_tactile_sha256"],
                "device_id": dev,
                "date": r["date"],
                "shift_id": r["shift_id"],
                "session_id": r["session_id"],
                "episode_id": r["episode_id"],
                "finger_names": lay,
                "calibration_id": r["calibration_id"],
                "qc_status": st,
                "qc_reasons": r["qc_reasons"],
                "cal_tail3_fz": r["cal_tail3_fz"],
                "quarantine_tier": tier,
                "reason": reason,
            })

    # Write grouped quarantine proposal table
    out_table = []
    for g in sorted(group_rows.values(), key=lambda x: (x["device_id"], x["quarantine_tier"], x["date"], x["shift_id"], x["finger_names"])):
        row = dict(g)
        row["shift_zips_count"] = len(row["shift_zips_count"])
        out_table.append(row)

    q_csv = OUT_DIR / "quarantine_proposal.csv"
    with q_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_table[0].keys()))
        w.writeheader()
        w.writerows(out_table)

    ep_q_csv = OUT_DIR / "quarantine_episodes_manifest.csv"
    with ep_q_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ep_quarantine_list[0].keys()))
        w.writeheader()
        w.writerows(ep_quarantine_list)

    summary = defaultdict(dict)
    for (dev, tier), cnt in sorted(tier_counts.items()):
        summary[dev][tier] = cnt
    (OUT_DIR / "quarantine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {len(out_table)} grouped rows to {q_csv} and {len(ep_quarantine_list)} episode manifest rows to {ep_q_csv}")


if __name__ == "__main__":
    main()
