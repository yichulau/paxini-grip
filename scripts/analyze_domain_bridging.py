#!/usr/bin/env python3
"""Analyze 4-finger -> 2-finger cross-finger biomechanics on WS-D train/independent_val data.

Safety & Holdout Guards:
  * Verifies WS-D split manifest SHA-256 (``EXPECTED_SPLIT_SHA256``).
  * Loads ONLY episodes in ``splits["train"]`` (890) and ``splits["independent_val"]`` (475).
  * Hard-blocks every episode in ``untouched_final_holdout`` (440) and measures actual
    archive/member counts opened (never hardcodes access metrics).
  * Preserves all 4 original channels and resolves ``Index-Tip`` / ``Middle-Tip`` strictly
    by sensor name.
  * Writes JSON + Markdown report under ``reports/domain_bridging/``.

Usage:
    .venv/bin/python scripts/analyze_domain_bridging.py \
        --hf-snapshot ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.domain_bridging import (
    compute_episode_finger_biomechanics,
    derive_index_middle_by_name,
    summarize_four_finger_coupling,
)
from paxini_grip.episode_qc import compute_raw_tactile_sha256
from paxini_grip.four_model_compare import (
    DEFAULT_SPLIT_MANIFEST_PATH,
    EXPECTED_SPLIT_SHA256,
    HoldoutGuardError,
    load_holdout_sha_guard_set,
)
from paxini_grip.native_2f_collection import resolve_split_manifest_path

DEFAULT_HF_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "paxini-hf-shared"
    / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
    / "snapshots"
    / "f5e872b406ffda029930e7fd7c828658adadd386"
)
DEFAULT_OUT_DIR = Path("reports/domain_bridging")


def load_ws_d_train_val_biomechanics(
    hf_snapshot_dir: Path,
    *,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    allowed_splits: Sequence[str] = ("train", "independent_val"),
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Scan HF snapshot shifts and analyze ONLY allowed WS-D splits (NEVER untouched_final_holdout)."""
    for sp in allowed_splits:
        if sp == "untouched_final_holdout":
            raise HoldoutGuardError("Refusing to include untouched_final_holdout in domain bridging analysis!")

    resolved_manifest = resolve_split_manifest_path(split_manifest_path)
    holdout_shas, actual_split_sha = load_holdout_sha_guard_set(
        resolved_manifest, expected_split_sha256=expected_split_sha256
    )
    part = json.loads(resolved_manifest.read_text(encoding="utf-8"))

    wanted_by_sha: Dict[str, Dict[str, Any]] = {}
    wanted_dates: Set[str] = set()
    for sp in allowed_splits:
        for ep in part["splits"][sp]:
            sha = str(ep["raw_tactile_sha256"])
            if sha in holdout_shas:
                raise HoldoutGuardError(f"Split manifest corruption: {sha} in both {sp} and holdout!")
            entry = dict(ep)
            entry["_split_bucket"] = sp
            wanted_by_sha[sha] = entry
            if ep.get("first_date_dir"):
                wanted_dates.add(str(ep["first_date_dir"]))

    shifts_root = Path(hf_snapshot_dir) / "shifts"
    if not shifts_root.exists():
        raise FileNotFoundError(f"HF snapshot shifts directory not found: {shifts_root}")

    date_dirs = sorted(d for d in shifts_root.iterdir() if d.is_dir())
    prioritized_dirs = [d for d in date_dirs if d.name in wanted_dates] + [
        d for d in date_dirs if d.name not in wanted_dates
    ]

    found_records: Dict[str, Dict[str, Any]] = {}
    paired_views_verified = 0
    skipped_missing_im = 0

    # Measured I/O audit counters (never hardcoded!)
    zip_archives_opened = 0
    npz_members_hashed = 0
    holdout_sha_matches_skipped = 0
    hard_surface_path_matches_opened = 0
    opened_date_dirs: Set[str] = set()

    target_n = min(len(wanted_by_sha), int(limit)) if (limit is not None and limit > 0) else len(wanted_by_sha)

    for date_dir in prioritized_dirs:
        if len(found_records) >= target_n:
            break
        for zpath in sorted(date_dir.glob("*.zip")):
            if len(found_records) >= target_n:
                break
            zip_archives_opened += 1
            opened_date_dirs.add(date_dir.name)
            if "hard_surface" in zpath.as_posix().lower():
                hard_surface_path_matches_opened += 1
            with zipfile.ZipFile(zpath, "r") as zf:
                names = zf.namelist()
                zip_finger_names: Optional[List[str]] = None
                manifest_members = [n for n in names if n.endswith("manifest.json")]
                if manifest_members:
                    try:
                        mdata = json.loads(zf.read(manifest_members[0]).decode("utf-8"))
                        if isinstance(mdata.get("finger_names"), list):
                            zip_finger_names = [str(x) for x in mdata["finger_names"]]
                    except Exception:
                        zip_finger_names = None

                for member in names:
                    if not member.endswith(".npz"):
                        continue
                    if len(found_records) >= target_n:
                        break
                    if "hard_surface" in member.lower():
                        hard_surface_path_matches_opened += 1
                    raw_bytes = zf.read(member)
                    npz_members_hashed += 1
                    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
                        if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                            continue
                        tax = np.array(d["tactile_taxels"])
                        wr = np.array(d["resultant_wrench"])
                        sha = compute_raw_tactile_sha256(tax, wr)
                        if sha in holdout_shas:
                            holdout_sha_matches_skipped += 1
                            continue
                        if sha not in wanted_by_sha or sha in found_records:
                            continue
                        ts = np.array(d["timestamps_s"], dtype=np.float64)
                        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None

                    ep_info = wanted_by_sha[sha]
                    fnames = list(ep_info.get("finger_names") or zip_finger_names or [])
                    if "Index-Tip" not in fnames or "Middle-Tip" not in fnames:
                        skipped_missing_im += 1
                        continue

                    paired = derive_index_middle_by_name(
                        ts,
                        tax,
                        wr,
                        fnames,
                        met,
                        episode_id=str(ep_info.get("episode_id", sha[:12])),
                        physical_specimen_id=str(ep_info.get("physical_specimen_id", "")),
                        batch_id=str(ep_info.get("batch_id", "")),
                        joint_class=str(ep_info.get("joint_class", "")),
                        split_role="collection",
                        ctx=f"{zpath.name}:{member}",
                    )
                    assert paired.derived_2f.is_derived is True
                    assert paired.full_4f.is_derived is False
                    assert paired.derived_2f.physical_specimen_id == paired.full_4f.physical_specimen_id
                    paired_views_verified += 1

                    rec = compute_episode_finger_biomechanics(
                        ts,
                        tax,
                        wr,
                        fnames,
                        joint_class=str(ep_info.get("joint_class", "")),
                        episode_id=str(ep_info.get("episode_id", "")),
                        physical_specimen_id=str(ep_info.get("physical_specimen_id", "")),
                        batch_id=str(ep_info.get("batch_id", "")),
                        device_id=str(ep_info.get("device_id", "")),
                        split_bucket=str(ep_info["_split_bucket"]),
                    )
                    found_records[sha] = rec

    holdout_episodes_analyzed = sum(1 for sha in found_records if sha in holdout_shas)
    assert holdout_episodes_analyzed == 0, "Holdout episode leaked into analysis!"

    records_list = list(found_records.values())
    summary = summarize_four_finger_coupling(records_list)
    try:
        manifest_display = resolved_manifest.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        manifest_display = str(split_manifest_path)
    scanned_root_display = f"<HF_SNAPSHOT:{Path(hf_snapshot_dir).name}>/shifts"
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_revision": part.get("hf_revision", "f5e872b406ffda029930e7fd7c828658adadd386"),
        "split_manifest": manifest_display,
        "split_manifest_sha256": actual_split_sha,
        "allowed_splits": list(allowed_splits),
        "io_audit": {
            "scanned_root": scanned_root_display,
            "opened_date_dirs": sorted(opened_date_dirs),
            "zip_archives_opened": zip_archives_opened,
            "npz_members_hashed_for_guard": npz_members_hashed,
            "holdout_guard_set_size": len(holdout_shas),
            "holdout_sha_matches_skipped": holdout_sha_matches_skipped,
            "holdout_episodes_analyzed": holdout_episodes_analyzed,
            "hard_surface_path_matches_opened": hard_surface_path_matches_opened,
            "note": (
                "HF zip archives co-locate train/val/holdout shifts; NPZ raw_tactile_sha256 is "
                "checked on read and any holdout SHA match is skipped before feature extraction "
                "(holdout_episodes_analyzed == 0). No local YC hard-surface directory was opened."
            ),
        },
        "paired_views_verified": paired_views_verified,
        "skipped_missing_index_middle": skipped_missing_im,
        "summary": summary,
    }


def render_markdown_report(result: Dict[str, Any]) -> str:
    s = result["summary"]
    io_a = result["io_audit"]
    other_sensors = s.get("other_sensors_present_in_analyzed_splits") or []
    n_thumb = int(s.get("n_thumb_episodes_in_analyzed_splits", 0))
    other_label = (
        f"{'/'.join(other_sensors)} ({n_thumb} Thumb-Tip episodes in analyzed splits)"
        if other_sensors
        else f"None ({n_thumb} Thumb-Tip episodes)"
    )

    lines = [
        "# Four-Finger to Two-Finger Domain Bridging Analysis (WS-D Train + Independent Val)",
        "",
        f"- **Generated UTC:** `{result['generated_at_utc']}`",
        f"- **Dataset Revision:** `{result['dataset_revision']}`",
        f"- **Split Manifest SHA-256:** `{result['split_manifest_sha256']}`",
        f"- **Splits Analyzed:** `{', '.join(result['allowed_splits'])}` (`n = {s['n_episodes_analyzed']}` episodes; `{s['by_split_bucket']}`)",
        f"- **Paired 4F + Derived 2F Views Verified:** `{result['paired_views_verified']}` (all 4 original channels preserved; Index+Middle derived strictly by sensor name; derived views flagged `is_derived=True` and never counted as independent specimens)",
        f"- **Measured I/O Audit:** `{io_a['zip_archives_opened']}` zip archives opened across `{io_a['opened_date_dirs']}`; `{io_a['npz_members_hashed_for_guard']}` NPZ members hashed for SHA guard; `{io_a['holdout_sha_matches_skipped']}` holdout SHA matches skipped prior to analysis; **`holdout_episodes_analyzed = {io_a['holdout_episodes_analyzed']}`** (out of `{io_a['holdout_guard_set_size']}` locked holdout SHAs); `hard_surface_path_matches_opened = {io_a['hard_surface_path_matches_opened']}`.",
        f"- **Real Native 2F Episodes Currently Available:** **`n = {s['n_native_2f_episodes_available']}`**",
        "",
        "## 1. Per-Sensor Normal Force Share & Signed vs Absolute Shear (Baseline-Subtracted Active Contact)",
        "",
        "> **Coordinate-frame note:** Each fingertip's signed `Fx`/`Fy` shear vector is reported in **that sensor's own local dome frame** (after `apply_shortcut_defences` resting-baseline subtraction). Cross-finger signed shear cancellation therefore reflects **both opposing grip biomechanics and per-finger dome mounting geometry**.",
        "",
        "| Sensor | N | Fz Share (mean +/- std) | Peak Fz N (mean) | Signed Fx N (mean +/- std) | Abs \\|Fx\\| N (mean) | Signed Fy N (mean) | Mean \\|\\|Fxy\\|\\| N | Shear/Normal (\\|Fxy\\|/Fz) |",
        "| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for sn, st in s["per_sensor"].items():
        lines.append(
            f"| `{sn}` | {st['n_episodes']} | "
            f"{st['fz_share']['mean']:.3f} +/- {st['fz_share']['std']:.3f} | "
            f"{st['peak_fz_n']['mean']:.2f} | "
            f"{st['mean_fx_signed_n']['mean']:+.3f} +/- {st['mean_fx_signed_n']['std']:.3f} | "
            f"{st['mean_abs_fx_n']['mean']:.3f} | "
            f"{st['mean_fy_signed_n']['mean']:+.3f} | "
            f"{st['mean_fxy_mag_n']['mean']:.3f} | "
            f"{st['shear_to_normal_ratio']['mean']:.3f} |"
        )

    sc4 = s["shear_cancellation"]["four_finger"]
    sc2 = s["shear_cancellation"]["index_middle_subset"]
    tim = s["index_middle_timing_and_dominance"]

    lines += [
        "",
        "## 2. Signed vs Absolute Shear Cancellation (4F Aggregate vs Index+Middle Subset)",
        "",
        "Because signed `Fx`/`Fy` are summed across sensors in each sensor's local dome frame, the cancellation percentages below capture **combined mounting-geometry opposition and multi-finger grip opposition**.",
        "",
        "| View | Mean \\|\\|Sum Fxy\\|\\| (N) | Mean Sum \\|\\|Fxy\\|\\| (N) | Total Fxy Cancellation % | Fx Cancellation % | Fy Cancellation % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **4F Full Aggregate** | {sc4['mean_vec_sum_fxy_n']['mean']:.3f} | {sc4['mean_abs_sum_fxy_n']['mean']:.3f} | **{sc4['fxy_cancellation_frac']['mean'] * 100:.1f}%** | **{sc4['fx_cancellation_frac']['mean'] * 100:.1f}%** | {sc4['fy_cancellation_frac']['mean'] * 100:.1f}% |",
        f"| **Derived 2F (Index+Middle)** | {sc2['mean_vec_sum_fxy_n']['mean']:.3f} | {sc2['mean_abs_sum_fxy_n']['mean']:.3f} | **{sc2['fxy_cancellation_frac']['mean'] * 100:.1f}%** | **{sc2['fx_cancellation_frac']['mean'] * 100:.1f}%** | {sc2['fy_cancellation_frac']['mean'] * 100:.1f}% |",
        "",
        "## 3. Index-Tip vs Middle-Tip Contact Timing & Middle Dominance",
        "",
        f"- **Index+Middle share of total 4F normal force:** `{tim['im_fz_share_of_total']['mean'] * 100:.1f}% +/- {tim['im_fz_share_of_total']['std'] * 100:.1f}%` (other fingers carry `{tim['other_fz_share_of_total']['mean'] * 100:.1f}%`)",
        f"- **Middle-Tip share within Index+Middle:** `{tim['middle_share_within_im']['mean'] * 100:.1f}% +/- {tim['middle_share_within_im']['std'] * 100:.1f}%` (vs Index `{tim['index_share_within_im']['mean'] * 100:.1f}%`)",
        f"- **Onset lag (`t_onset_index - t_onset_middle`):** mean `{tim['onset_lag_idx_minus_mid_s']['mean']:+.3f} s` (median `{tim['onset_lag_idx_minus_mid_s']['median']:+.3f} s`); Middle leads onset in **`{tim['middle_leads_onset_frac'] * 100:.1f}%`** of episodes",
        f"- **Peak-force lag (`t_peak_index - t_peak_middle`):** mean `{tim['peak_lag_idx_minus_mid_s']['mean']:+.3f} s`",
        f"- **Index & Middle simultaneous contact overlap:** `{tim['im_simultaneous_overlap_frac']['mean'] * 100:.1f}%`",
        "",
        f"## 4. Index & Middle Behavior When Other Fingers ({other_label}) Are Unloaded vs Loaded",
        "",
        "### 4a. Within-Episode Frame Conditioning (Index/Middle Active Frames)",
    ]
    we = s["within_episode_other_finger_conditioning"]
    u = we["other_unloaded"]
    l = we["other_loaded"]
    lines += [
        f"Episodes with >=3 frames in BOTH states: **`n = {we['n_episodes_with_both_states_ge_3_frames']}`**",
        "",
        "| Metric (on I/M active frames) | Other Fingers Unloaded (<0.35 N) | Other Fingers Loaded (>=0.35 N) | Delta (Loaded - Unloaded) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("Index-Tip Mean Fz (N)", "index_mean_fz_n"),
        ("Middle-Tip Mean Fz (N)", "middle_mean_fz_n"),
        ("Index-Tip Mean ||Fxy|| (N)", "index_mean_fxy_n"),
        ("Middle-Tip Mean ||Fxy|| (N)", "middle_mean_fxy_n"),
        ("Index-Tip Signed Fx (N)", "index_mean_fx_signed_n"),
        ("Middle-Tip Signed Fx (N)", "middle_mean_fx_signed_n"),
        ("Index-Tip Shear/Normal (||Fxy||/Fz)", "index_shear_ratio"),
        ("Middle-Tip Shear/Normal (||Fxy||/Fz)", "middle_shear_ratio"),
        ("Middle Share within I+M", "middle_fz_share_within_im"),
    ]:
        uv = u[key]["mean"]
        lv = l[key]["mean"]
        if uv is not None and lv is not None:
            lines.append(f"| {label} | {uv:+.3f} | {lv:+.3f} | {lv - uv:+.3f} |")

    aq = s["across_episode_other_load_quartiles"]
    q1 = aq["low_other_load_q1"]
    q4 = aq["high_other_load_q4"]
    lines += [
        "",
        "### 4b. Across-Episode Conditioning (Bottom Quartile Q1 vs Top Quartile Q4 of Other-Finger Fz Share)",
        f"- Low other-finger load Q1 (`other_fz_share <= {aq['q25_other_fz_share_threshold']:.3f}`, `n = {q1['n_episodes']}`) vs High other-finger load Q4 (`other_fz_share >= {aq['q75_other_fz_share_threshold']:.3f}`, `n = {q4['n_episodes']}`)",
        "",
        "| Metric | Low Other-Finger Load (Q1) | High Other-Finger Load (Q4) | Delta (Q4 - Q1) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("Other Fingers Fz Share", "other_fz_share"),
        ("Index-Tip Peak Fz (N)", "index_peak_fz_n"),
        ("Middle-Tip Peak Fz (N)", "middle_peak_fz_n"),
        ("Index-Tip Signed Fx (N)", "index_mean_fx_signed_n"),
        ("Middle-Tip Signed Fx (N)", "middle_mean_fx_signed_n"),
        ("Index-Tip Mean ||Fxy|| (N)", "index_mean_fxy_n"),
        ("Middle-Tip Mean ||Fxy|| (N)", "middle_mean_fxy_n"),
        ("Index-Tip Shear/Normal", "index_shear_ratio"),
        ("Middle-Tip Shear/Normal", "middle_shear_ratio"),
        ("Middle Share within I+M", "middle_share_within_im"),
        ("I+M Fx Cancellation Frac", "im_fx_cancellation_frac"),
        ("4F Fx Cancellation Frac", "f4_fx_cancellation_frac"),
    ]:
        v1 = q1[key]["mean"]
        v4 = q4[key]["mean"]
        if v1 is not None and v4 is not None:
            lines.append(f"| {label} | {v1:+.3f} | {v4:+.3f} | {v4 - v1:+.3f} |")

    lines += [
        "",
        "## 5. Honest Epistemic Limits (0 Real Native 2F Episodes Today)",
        "",
        "### What CAN be concluded from existing 4F WS-D data",
    ]
    for item in s["epistemic_limits"]["what_can_be_concluded_now"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "### What CANNOT be concluded until YC's `native_2f` data arrives",
    ]
    for item in s["epistemic_limits"]["what_cannot_be_concluded_until_native_2f_arrives"]:
        lines.append(f"- {item}")

    lines += [
        "",
        "## 6. Concrete Native-vs-Derived Comparison Plan & Confounding Control",
        "",
        "Once YC collects live `native_2f` recordings under `data/native_2f_collection/`, run:",
        "```bash",
        ".venv/bin/python scripts/compare_native_vs_derived_2f.py \\",
        "    --native-manifest data/native_2f_collection/collection/manifest.json \\",
        "    --hf-snapshot ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \\",
        "    --out-dir reports/domain_bridging/native_vs_derived",
        "```",
        "This script refuses `split_role=eval` manifests, excludes any non-live/replay/voided episodes "
        "(reporting exact exclusion counts), computes matched per-sensor features strictly by name "
        "(`Index-Tip`, `Middle-Tip`), per-feature KS / Wasserstein-1 / Cohen's d distances (overall and "
        "per bread class), and specimen-grouped CV domain classifier ROC-AUC (`LogisticRegression` + "
        "`HistGradientBoostingClassifier`, gated by a minimum-n guard of >=5 unique specimens per domain).",
        "",
        "### Confounding Note & Proposed '2F Grip on the 4F Glove' Control",
        "- **Confounding:** YC's `native_2f` dataset differs from WS-D `derived_2f_from_4f` simultaneously by "
        "**hardware device**, **calibration/collection date**, and **operator** — not only by 2F vs 4F grip mechanics.",
        "- **Disentangling control:** Collect a paired **'2F grip on the 4F glove' control** (same 4F glove, "
        "same session/calibration, same operator, pinching matched bread specimens using ONLY Index+Middle "
        "with Ring/Little held off the bread vs normal 4F grip). Comparing `4F-glove 2F-grip` vs "
        "`4F-glove derived-2F` isolates pure grip-biomechanics shift, while comparing `4F-glove 2F-grip` vs "
        "`YC native_2f` isolates device/operator/date shift.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-snapshot", type=Path, default=DEFAULT_HF_SNAPSHOT)
    ap.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--limit", type=int, default=None, help="optional episode cap for fast smoke tests")
    args = ap.parse_args(argv)

    result = load_ws_d_train_val_biomechanics(
        args.hf_snapshot,
        split_manifest_path=args.split_manifest,
        limit=args.limit,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "four_to_two_finger_analysis_f5e872b4.json"
    md_path = args.out_dir / "four_to_two_finger_analysis_f5e872b4.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(result), encoding="utf-8")

    s = result["summary"]
    io_a = result["io_audit"]
    print(
        f"Analyzed {s['n_episodes_analyzed']} WS-D train+independent_val episodes "
        f"(holdout_episodes_analyzed={io_a['holdout_episodes_analyzed']}, "
        f"holdout_sha_matches_skipped={io_a['holdout_sha_matches_skipped']})."
    )
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
