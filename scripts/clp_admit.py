#!/usr/bin/env python3
"""Prospective Training Admission CLI (Workstream B1).

Admits prospective factory shift uploads into an append-only prospective dataset registry
(``prospective_registry.jsonl``), runs full per-recording QC and historical-lock exclusion,
assigns deterministic immutable partitions (``TRAIN`` / ``DEVELOPMENT_VALIDATION`` /
``LOCKED_FINAL_EVALUATION`` / ``QUARANTINE``), and writes a frozen prospective training
manifest (``prospective_manifest_<rev>_<fp12>.json``).

Idempotent: re-running on identical or duplicate-only uploads produces the exact same
``dataset_fingerprint`` and reports ``new_eligible_specimens: 0``.

Usage:
    # Real prospective cohort admission (requires exact 40-char HF commit SHA)
    .venv/bin/python scripts/clp_admit.py \
        --shifts-dir /path/to/shifts \
        --hf-revision <40-char-commit-sha> \
        --registry-dir /path/to/prospective_registry \
        --historical-splits /path/to/f5e872b4_splits.json \
        --out-manifest /path/to/manifests/

    # Isolated staging fixture verification
    .venv/bin/python scripts/clp_admit.py \
        --shifts-dir /tmp/paxini_stg/shifts \
        --hf-revision staging-smoke-001 \
        --registry-dir /tmp/paxini_stg/registry \
        --out-manifest /tmp/paxini_stg/manifests/ \
        --staging
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.prospective_admission import (
    VALID_GROUPING_LEVELS,
    PartitionLeakageError,
    ProspectiveAdmissionError,
    admit_prospective_cohort,
)
from paxini_grip.worker_compatibility import load_worker_compatibility_confirmation


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Prospective cohort admission, deterministic pre-assigned partitioning, "
            "per-recording QC, and frozen training manifest emitter."
        )
    )
    ap.add_argument(
        "--shifts-dir",
        type=Path,
        required=True,
        help="Path to shift zip archive or directory containing shift zip/episode files.",
    )
    ap.add_argument(
        "--hf-revision",
        type=str,
        required=True,
        help=(
            "Exact resolved 40-char lowercase HF commit SHA (or 'staging-...' when --staging is set). "
            "Floating refs like 'main' are strictly rejected."
        ),
    )
    ap.add_argument(
        "--registry-dir",
        type=Path,
        required=True,
        help="Directory holding the append-only prospective_registry.jsonl.",
    )
    ap.add_argument(
        "--out-manifest",
        type=Path,
        default=None,
        help=(
            "Output path for the frozen prospective manifest JSON (file path ending in .json, "
            "or directory in which prospective_manifest_<rev>_<fp12>.json is written). "
            "Defaults to --registry-dir."
        ),
    )
    ap.add_argument(
        "--historical-splits",
        type=Path,
        default=None,
        help=(
            "Path to canonical historical f5e872b4 split JSON for fail-closed exclusion. "
            "REQUIRED for production runs (when --staging is not set); optional in --staging mode."
        ),
    )
    ap.add_argument(
        "--grouping-level",
        type=str,
        choices=list(VALID_GROUPING_LEVELS),
        default=None,
        help=(
            "Optional bread anti-leakage grouping level locked in prospective_registry.jsonl header "
            "('bakery', 'production_batch', or 'loaf_package'). Once locked, all subsequent runs enforce it."
        ),
    )
    ap.add_argument(
        "--staging",
        action="store_true",
        help="Explicitly operate on an isolated synthetic staging fixture and staging registry.",
    )
    ap.add_argument(
        "--worker-compatibility-confirmation",
        type=Path,
        default=None,
        help=(
            "Optional path to an external paxini_worker_compatibility_confirmation_v1 JSON file "
            "explicitly confirming compatibility for scoped prospective worker recordings "
            "(fail-closed quarantine by default when omitted)."
        ),
    )
    ap.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit compact summary JSON to stdout.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    try:
        compat_conf = (
            load_worker_compatibility_confirmation(args.worker_compatibility_confirmation)
            if args.worker_compatibility_confirmation is not None
            else None
        )
        res = admit_prospective_cohort(
            shifts_dir=args.shifts_dir,
            hf_revision=args.hf_revision,
            registry_dir=args.registry_dir,
            out_manifest=args.out_manifest,
            historical_splits=args.historical_splits,
            is_staging=bool(args.staging),
            grouping_level=args.grouping_level,
            worker_compatibility=compat_conf,
        )
    except (ProspectiveAdmissionError, PartitionLeakageError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    m = res.manifest
    summary = {
        "hf_revision": m["hf_revision"],
        "is_staging": m["is_staging"],
        "dataset_fingerprint": m["dataset_fingerprint"],
        "manifest_path": str(res.manifest_path),
        "registry_path": str(res.registry_path),
        "new_eligible_specimens": m["new_eligible_specimens"],
        "new_eligible_bread_specimens": m["new_eligible_bread_specimens"],
        "new_eligible_negative_specimens": m["new_eligible_negative_specimens"],
        "total_eligible_specimens": m["total_eligible_specimens"],
        "total_eligible_bread_specimens": m["total_eligible_bread_specimens"],
        "total_eligible_negative_specimens": m["total_eligible_negative_specimens"],
        "new_admitted_episodes": m["new_admitted_episodes"],
        "duplicate_skipped_episodes": m["duplicate_skipped_episodes"],
        "quarantined_episodes_this_run": m["quarantined_episodes_this_run"],
        "partitions": {
            p: {
                "bread_specimens": m["partitions"][p]["bread_physical_specimens"],
                "negative_specimens": m["partitions"][p]["negative_physical_specimens"],
                "episodes": m["partitions"][p]["total_episodes"],
                "bakeries": m["partitions"][p]["bakeries"],
            }
            for p in ("TRAIN", "DEVELOPMENT_VALIDATION", "LOCKED_FINAL_EVALUATION")
        },
        "quarantine_reason_breakdown": m["quarantine_reason_breakdown"]["this_run"],
    }

    if args.json_output:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Prospective Admission Complete ({'STAGING' if m['is_staging'] else 'PRODUCTION'})")
        print(f"  Revision              : {m['hf_revision']}")
        print(f"  Dataset Fingerprint   : {m['dataset_fingerprint']}")
        print(f"  Manifest Path         : {res.manifest_path}")
        print(f"  Registry Path         : {res.registry_path}")
        print(
            f"  New Eligible Specimens: {m['new_eligible_specimens']} "
            f"(bread={m['new_eligible_bread_specimens']}, negative={m['new_eligible_negative_specimens']})"
        )
        print(
            f"  Total Specimens       : {m['total_eligible_specimens']} "
            f"(bread={m['total_eligible_bread_specimens']}, negative={m['total_eligible_negative_specimens']})"
        )
        print(
            f"  Episodes This Run     : admitted={m['new_admitted_episodes']}, "
            f"duplicate_skipped={m['duplicate_skipped_episodes']}, "
            f"quarantined={m['quarantined_episodes_this_run']}"
        )
        for p in ("TRAIN", "DEVELOPMENT_VALIDATION", "LOCKED_FINAL_EVALUATION"):
            ps = m["partitions"][p]
            print(
                f"  Partition {p:23s}: bread_spec={ps['bread_physical_specimens']:3d}, "
                f"neg_spec={ps['negative_physical_specimens']:2d}, eps={ps['total_episodes']:3d}, "
                f"bakeries={ps['bakeries']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
