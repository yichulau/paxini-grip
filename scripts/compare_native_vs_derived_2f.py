#!/usr/bin/env python3
"""Compare YC's real native_2f recordings against derived-from-4F Index+Middle views.

Designed to run immediately when YC's native two-finger data arrives:
  1. Loads native_2f episodes from ``--native-manifest`` (strictly by sensor name).
  2. Loads derived Index-Tip + Middle-Tip views from WS-D train/independent_val 4F
     recordings (HF snapshot or local `.npz` directory; fail-closed holdout guard active).
  3. Extracts identical matched per-sensor features (``extract_matched_2f_features``)
     after ``apply_shortcut_defences``.
  4. Reports per-feature distribution distances (KS, Wasserstein-1, Cohen's d) and
     specimen-grouped CV domain classifier ROC-AUC (native vs derived), overall and
     per bread class.

Usage:
    .venv/bin/python scripts/compare_native_vs_derived_2f.py \
        --native-manifest data/native_2f_collection/collection/manifest.json \
        --hf-snapshot ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \
        --out-dir reports/domain_bridging/native_vs_derived
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from paxini_grip.domain_bridging import (
    compare_native_vs_derived_2f,
    extract_matched_2f_features,
)
from paxini_grip.episode_qc import compute_raw_tactile_sha256
from paxini_grip.four_model_compare import (
    DEFAULT_SPLIT_MANIFEST_PATH,
    EXPECTED_SPLIT_SHA256,
    HoldoutGuardError,
    load_holdout_sha_guard_set,
)
from paxini_grip.native_2f_collection import BREAD_CLASSES


def load_native_2f_feature_rows(manifest_path: Path, *, include_negatives: bool = False) -> List[Dict[str, Any]]:
    """Load matched 2F feature rows from a native_2f split ``manifest.json``."""
    mpath = Path(manifest_path)
    split_dir = mpath.parent
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []

    for ep in manifest.get("episodes", []):
        gt_label = str(ep.get("ground_truth_label", ""))
        if not include_negatives and gt_label not in BREAD_CLASSES:
            continue
        npz_path = split_dir / str(ep["npz_file"])
        with np.load(npz_path, allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"])
            wr = np.array(d["resultant_wrench"])
            if "active_sensor_names" in d.files:
                fnames = [str(x) for x in d["active_sensor_names"].tolist()]
            elif "finger_names" in d.files:
                fnames = [str(x) for x in d["finger_names"].tolist()]
            else:
                fnames = [str(x) for x in ep.get("active_sensor_names", [])]

        feats = extract_matched_2f_features(ts, tax, wr, fnames, apply_defences=True, ctx=str(npz_path))
        rows.append(
            {
                "episode_id": str(ep["episode_id"]),
                "physical_specimen_id": str(ep["physical_specimen_id"]),
                "batch_id": str(ep.get("batch_id", "")),
                "joint_class": gt_label,
                "domain": "native_2f",
                "features": feats,
            }
        )
    return rows


def load_derived_2f_feature_rows_from_hf(
    hf_snapshot_dir: Path,
    *,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    allowed_splits: Sequence[str] = ("train", "independent_val"),
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load derived Index+Middle feature rows from WS-D train/val 4F recordings (NEVER holdout)."""
    holdout_shas, _ = load_holdout_sha_guard_set(
        split_manifest_path, expected_split_sha256=expected_split_sha256
    )
    part = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    wanted: Dict[str, Dict[str, Any]] = {}
    wanted_dates: Set[str] = set()
    for sp in allowed_splits:
        if sp == "untouched_final_holdout":
            raise HoldoutGuardError("Holdout split forbidden in derived 2F comparison!")
        for ep in part["splits"][sp]:
            sha = str(ep["raw_tactile_sha256"])
            if sha in holdout_shas:
                raise HoldoutGuardError(f"{sha} found in holdout guard set!")
            wanted[sha] = dict(ep)
            if ep.get("first_date_dir"):
                wanted_dates.add(str(ep["first_date_dir"]))

    shifts_root = Path(hf_snapshot_dir) / "shifts"
    if not shifts_root.exists():
        raise FileNotFoundError(f"HF snapshot shifts directory not found: {shifts_root}")

    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    target_n = min(len(wanted), int(limit)) if (limit is not None and limit > 0) else len(wanted)

    date_dirs = sorted(d for d in shifts_root.iterdir() if d.is_dir())
    prioritized = [d for d in date_dirs if d.name in wanted_dates] + [d for d in date_dirs if d.name not in wanted_dates]

    for date_dir in prioritized:
        if len(rows) >= target_n:
            break
        for zpath in sorted(date_dir.glob("*.zip")):
            if len(rows) >= target_n:
                break
            with zipfile.ZipFile(zpath, "r") as zf:
                names = zf.namelist()
                zip_fnames: Optional[List[str]] = None
                mems = [n for n in names if n.endswith("manifest.json")]
                if mems:
                    try:
                        md = json.loads(zf.read(mems[0]).decode("utf-8"))
                        if isinstance(md.get("finger_names"), list):
                            zip_fnames = [str(x) for x in md["finger_names"]]
                    except Exception:
                        zip_fnames = None
                for member in names:
                    if not member.endswith(".npz"):
                        continue
                    if len(rows) >= target_n:
                        break
                    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as d:
                        if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                            continue
                        tax = np.array(d["tactile_taxels"])
                        wr = np.array(d["resultant_wrench"])
                        sha = compute_raw_tactile_sha256(tax, wr)
                        if sha in holdout_shas or sha not in wanted or sha in seen:
                            continue
                        ts = np.array(d["timestamps_s"], dtype=np.float64)
                    ep_info = wanted[sha]
                    fnames = list(ep_info.get("finger_names") or zip_fnames or [])
                    if "Index-Tip" not in fnames or "Middle-Tip" not in fnames:
                        continue
                    feats = extract_matched_2f_features(ts, tax, wr, fnames, apply_defences=True, ctx=f"{zpath.name}:{member}")
                    seen.add(sha)
                    rows.append(
                        {
                            "episode_id": str(ep_info.get("episode_id", sha[:12])),
                            "physical_specimen_id": str(ep_info.get("physical_specimen_id", "")),
                            "batch_id": str(ep_info.get("batch_id", "")),
                            "joint_class": str(ep_info.get("joint_class", "")),
                            "domain": "derived_2f_from_4f",
                            "features": feats,
                        }
                    )
    return rows


def render_comparison_markdown(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    clf = ov.get("domain_classifier", {})
    lines = [
        "# Native 2F vs Derived-from-4F 2F Domain Shift Report",
        "",
        f"- **Generated UTC:** `{report.get('generated_at_utc', '')}`",
        f"- **Native 2F Episodes (Unique Specimens):** `{ov['n_native']}` (`{ov['n_native_specimens']}`)",
        f"- **Derived 2F Episodes (Unique Specimens):** `{ov['n_derived']}` (`{ov['n_derived_specimens']}`)",
        f"- **Overall Mean / Max KS Stat:** `{ov.get('mean_ks_stat')}` / `{ov.get('max_ks_stat')}`",
        f"- **Overall Domain Classifier ROC-AUC (Specimen-Grouped CV):** LogReg=`{clf.get('logreg_roc_auc')}`, HGBDT=`{clf.get('hgbdt_roc_auc')}`",
        "",
        "## Per-Class Domain Shift Summary",
        "",
        "| Class | Native n (specs) | Derived n (specs) | Mean KS | Max KS | Domain LogReg AUC | Domain HGBDT AUC |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for cls, row in report.get("per_class", {}).items():
        c_clf = row.get("domain_classifier", {})
        lines.append(
            f"| `{cls}` | {row['n_native']} ({row['n_native_specimens']}) | "
            f"{row['n_derived']} ({row['n_derived_specimens']}) | "
            f"{row.get('mean_ks_stat', '—')} | {row.get('max_ks_stat', '—')} | "
            f"{c_clf.get('logreg_roc_auc', '—')} | {c_clf.get('hgbdt_roc_auc', '—')} |"
        )
    lines += [
        "",
        "## Top Shifted Matched Features (Overall)",
        "",
        "| Feature | Native Mean +/- Std | Derived Mean +/- Std | KS Stat | Wasserstein-1 | Cohen's d |",
        "| :--- | :---: | :---: | ---: | ---: | ---: |",
    ]
    for item in ov.get("top_shifted_features", []):
        lines.append(
            f"| `{item['feature']}` | {item['native_mean']:.3f} +/- {item['native_std']:.3f} | "
            f"{item['derived_mean']:.3f} +/- {item['derived_std']:.3f} | "
            f"{item['ks_stat']:.3f} | {item['wasserstein_1']:.3f} | {item['cohens_d']:+.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native-manifest", type=Path, required=True, help="path to native_2f split manifest.json")
    ap.add_argument("--hf-snapshot", type=Path, required=True, help="path to WS-D HF snapshot dir containing shifts/")
    ap.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/domain_bridging/native_vs_derived"))
    ap.add_argument("--derived-limit", type=int, default=None, help="optional cap on derived 4F episodes")
    args = ap.parse_args(argv)

    native_rows = load_native_2f_feature_rows(args.native_manifest)
    derived_rows = load_derived_2f_feature_rows_from_hf(
        args.hf_snapshot,
        split_manifest_path=args.split_manifest,
        limit=args.derived_limit,
    )
    report = compare_native_vs_derived_2f(native_rows, derived_rows)
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["native_manifest"] = str(args.native_manifest)
    report["holdout_episodes_accessed"] = 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jpath = args.out_dir / "native_vs_derived_2f_report.json"
    mpath = args.out_dir / "native_vs_derived_2f_report.md"
    jpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mpath.write_text(render_comparison_markdown(report), encoding="utf-8")
    print(f"Wrote: {jpath}")
    print(f"Wrote: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
