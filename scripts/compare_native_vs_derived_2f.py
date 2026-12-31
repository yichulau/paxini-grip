#!/usr/bin/env python3
"""Compare YC's real LIVE native_2f recordings against derived-from-4F Index+Middle views.

Safety & Scientific Guards:
  1. Refuses ``split_role == "eval"`` (``evaluation_only``) manifests so held-out eval
     specimens are never consumed during domain-shift analysis.
  2. Excludes ALL non-live / replay / derived / voided episodes and reports exact
     exclusion counts (replay outputs can NEVER pass as real native_2f data).
  3. Fail-closed ``untouched_final_holdout`` SHA guard on WS-D HF 4F archives with
     measured I/O counters.
  4. Enforces a minimum-n guard (>=5 unique specimens and >=5 episodes per domain by
     default) before reporting domain classifier ROC-AUC.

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
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.domain_bridging import (
    DEFAULT_MIN_EPISODES_FOR_DOMAIN_AUC,
    DEFAULT_MIN_SPECIMENS_FOR_DOMAIN_AUC,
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
from paxini_grip.native_2f_collection import (
    BREAD_CLASSES,
    SOURCE_MODE_LIVE,
    SPLIT_ROLE_EVAL,
    VIEW_TYPE_NATIVE_2F,
    resolve_split_manifest_path,
)


def load_native_2f_feature_rows(
    manifest_path: Path,
    *,
    include_negatives: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load ONLY live, non-voided, non-derived native_2f feature rows from a collection manifest.

    Refuses ``split_role == "eval"`` / ``dataset_role == "evaluation_only"`` manifests.
    Returns ``(rows, filter_audit)`` with exact exclusion counts.
    """
    mpath = Path(manifest_path)
    split_dir = mpath.parent
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    split_role = str(manifest.get("split_role", "")).strip().lower()
    dataset_role = str(manifest.get("dataset_role", "")).strip().lower()
    if split_role == SPLIT_ROLE_EVAL or dataset_role == "evaluation_only":
        raise ValueError(
            f"Refusing to run domain-shift comparison on held-out eval manifest ({mpath}): "
            f"split_role={split_role!r}, dataset_role={dataset_role!r}. "
            "Use the collection split manifest (collection/manifest.json) instead."
        )

    manifest_store_mode = str(manifest.get("store_mode", "")).strip().lower()
    rows: List[Dict[str, Any]] = []
    excluded_non_live = 0
    excluded_voided = 0
    excluded_negatives = 0
    excluded_details: List[Dict[str, str]] = []

    for ep in manifest.get("episodes", []):
        ep_id = str(ep.get("episode_id", ""))
        if bool(ep.get("voided", False)):
            excluded_voided += 1
            excluded_details.append({"episode_id": ep_id, "reason": "voided"})
            continue

        ep_source_mode = str(ep.get("source_mode") or manifest_store_mode or "").strip().lower()
        ep_view_type = str(ep.get("view_type", "")).strip().lower()
        ep_is_derived = bool(ep.get("is_derived_view", False))
        ep_is_real = ep.get("is_real_native_2f", None)
        if (
            ep_source_mode != SOURCE_MODE_LIVE
            or ep_is_derived
            or ep_view_type != VIEW_TYPE_NATIVE_2F
            or ep_is_real is False
        ):
            excluded_non_live += 1
            excluded_details.append(
                {
                    "episode_id": ep_id,
                    "reason": (
                        f"non_live_or_derived(source_mode={ep_source_mode!r}, "
                        f"view_type={ep_view_type!r}, is_derived_view={ep_is_derived})"
                    ),
                }
            )
            continue

        gt_label = str(ep.get("ground_truth_label", ""))
        if not include_negatives and gt_label not in BREAD_CLASSES:
            excluded_negatives += 1
            excluded_details.append({"episode_id": ep_id, "reason": f"negative_or_non_bread({gt_label})"})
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
                "episode_id": ep_id,
                "physical_specimen_id": str(ep["physical_specimen_id"]),
                "batch_id": str(ep.get("batch_id", "")),
                "joint_class": gt_label,
                "domain": "native_2f",
                "features": feats,
            }
        )

    filter_audit = {
        "manifest_path": str(mpath),
        "manifest_store_mode": manifest_store_mode or "unspecified",
        "total_manifest_episodes": len(manifest.get("episodes", [])),
        "included_live_native_2f": len(rows),
        "excluded_non_live_or_derived": excluded_non_live,
        "excluded_voided": excluded_voided,
        "excluded_negatives": excluded_negatives,
        "excluded_details_sample": excluded_details[:20],
    }
    return rows, filter_audit


def load_derived_2f_feature_rows_from_hf(
    hf_snapshot_dir: Path,
    *,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    allowed_splits: Sequence[str] = ("train", "independent_val"),
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load derived Index+Middle feature rows from WS-D train/val 4F recordings (NEVER holdout)."""
    resolved_manifest = resolve_split_manifest_path(split_manifest_path)
    holdout_shas, _ = load_holdout_sha_guard_set(
        resolved_manifest, expected_split_sha256=expected_split_sha256
    )
    part = json.loads(resolved_manifest.read_text(encoding="utf-8"))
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

    zip_archives_opened = 0
    npz_members_hashed = 0
    holdout_sha_matches_skipped = 0

    date_dirs = sorted(d for d in shifts_root.iterdir() if d.is_dir())
    prioritized = [d for d in date_dirs if d.name in wanted_dates] + [d for d in date_dirs if d.name not in wanted_dates]

    for date_dir in prioritized:
        if len(rows) >= target_n:
            break
        for zpath in sorted(date_dir.glob("*.zip")):
            if len(rows) >= target_n:
                break
            zip_archives_opened += 1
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
                    npz_members_hashed += 1
                    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as d:
                        if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                            continue
                        tax = np.array(d["tactile_taxels"])
                        wr = np.array(d["resultant_wrench"])
                        sha = compute_raw_tactile_sha256(tax, wr)
                        if sha in holdout_shas:
                            holdout_sha_matches_skipped += 1
                            continue
                        if sha not in wanted or sha in seen:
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

    io_audit = {
        "zip_archives_opened": zip_archives_opened,
        "npz_members_hashed_for_guard": npz_members_hashed,
        "holdout_sha_matches_skipped": holdout_sha_matches_skipped,
        "holdout_episodes_analyzed": sum(1 for sha in seen if sha in holdout_shas),
    }
    return rows, io_audit


def render_comparison_markdown(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    clf = ov.get("domain_classifier", {})
    fa = report.get("native_filter_audit", {})
    io_a = report.get("derived_io_audit", {})
    lines = [
        "# Native 2F vs Derived-from-4F 2F Domain Shift Report",
        "",
        f"- **Generated UTC:** `{report.get('generated_at_utc', '')}`",
        f"- **Live Native 2F Episodes Included (Unique Specimens):** `{ov['n_native']}` (`{ov['n_native_specimens']}`)",
        f"- **Manifest Filter Audit:** total=`{fa.get('total_manifest_episodes', 0)}`, "
        f"included_live=`{fa.get('included_live_native_2f', 0)}`, "
        f"excluded_non_live_or_derived=`{fa.get('excluded_non_live_or_derived', 0)}`, "
        f"excluded_voided=`{fa.get('excluded_voided', 0)}`, "
        f"excluded_negatives=`{fa.get('excluded_negatives', 0)}`",
        f"- **Derived 2F Episodes (Unique Specimens):** `{ov['n_derived']}` (`{ov['n_derived_specimens']}`)",
        f"- **Derived I/O Audit:** `{io_a.get('zip_archives_opened', 0)}` zips opened, "
        f"`{io_a.get('holdout_sha_matches_skipped', 0)}` holdout SHAs skipped, "
        f"`holdout_episodes_analyzed = {io_a.get('holdout_episodes_analyzed', 0)}`",
        f"- **Overall Mean / Max KS Stat:** `{ov.get('mean_ks_stat')}` / `{ov.get('max_ks_stat')}`",
        f"- **Overall Domain Classifier ROC-AUC (Specimen-Grouped CV):** status=`{clf.get('status')}`, "
        f"LogReg=`{clf.get('logreg_roc_auc')}`, HGBDT=`{clf.get('hgbdt_roc_auc')}`",
        "",
        "> **Confounding Note:** Native 2F (YC's MacBook 2-sensor board) and WS-D derived 2F (`glove_win_02`) "
        "differ simultaneously by device, calibration/date, and operator in addition to 2F vs 4F grip mechanics. "
        "Use the proposed **'2F grip on the 4F glove' control** to separate grip shift from device/operator/date shift.",
        "",
        "## Per-Class Domain Shift Summary",
        "",
        "| Class | Native n (specs) | Derived n (specs) | Mean KS | Max KS | Domain Status | Domain LogReg AUC | Domain HGBDT AUC |",
        "| :--- | :---: | :---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    for cls, row in report.get("per_class", {}).items():
        c_clf = row.get("domain_classifier", {})
        lines.append(
            f"| `{cls}` | {row['n_native']} ({row['n_native_specimens']}) | "
            f"{row['n_derived']} ({row['n_derived_specimens']}) | "
            f"{row.get('mean_ks_stat', '—')} | {row.get('max_ks_stat', '—')} | "
            f"`{c_clf.get('status', '—')}` | "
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
    ap.add_argument("--native-manifest", type=Path, required=True, help="path to live native_2f collection manifest.json")
    ap.add_argument("--hf-snapshot", type=Path, required=True, help="path to WS-D HF snapshot dir containing shifts/")
    ap.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/domain_bridging/native_vs_derived"))
    ap.add_argument("--derived-limit", type=int, default=None, help="optional cap on derived 4F episodes")
    ap.add_argument(
        "--min-specimens-per-domain",
        type=int,
        default=DEFAULT_MIN_SPECIMENS_FOR_DOMAIN_AUC,
        help="minimum unique physical specimens per domain required before reporting domain classifier AUC",
    )
    ap.add_argument(
        "--min-episodes-per-domain",
        type=int,
        default=DEFAULT_MIN_EPISODES_FOR_DOMAIN_AUC,
        help="minimum episodes per domain required before reporting domain classifier AUC",
    )
    args = ap.parse_args(argv)

    try:
        native_rows, filter_audit = load_native_2f_feature_rows(args.native_manifest)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[compare_native_vs_derived_2f ERROR] {exc}", file=sys.stderr)
        return 2

    print(
        f"[Native Filter] total={filter_audit['total_manifest_episodes']} | "
        f"included_live={filter_audit['included_live_native_2f']} | "
        f"excluded_non_live_or_derived={filter_audit['excluded_non_live_or_derived']} | "
        f"excluded_voided={filter_audit['excluded_voided']} | "
        f"excluded_negatives={filter_audit['excluded_negatives']}"
    )

    derived_rows, derived_io_audit = load_derived_2f_feature_rows_from_hf(
        args.hf_snapshot,
        split_manifest_path=args.split_manifest,
        limit=args.derived_limit,
    )
    report = compare_native_vs_derived_2f(
        native_rows,
        derived_rows,
        min_specimens_per_domain=int(args.min_specimens_per_domain),
        min_episodes_per_domain=int(args.min_episodes_per_domain),
    )
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["native_manifest"] = str(args.native_manifest)
    report["native_filter_audit"] = filter_audit
    report["derived_io_audit"] = derived_io_audit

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
