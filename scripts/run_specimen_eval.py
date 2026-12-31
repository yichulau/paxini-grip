#!/usr/bin/env python3
"""Single-command CLI for WS-D Sections 10 & 11 Specimen- & Batch-Grouped Evaluation.

Usage:
  # Full evaluation on verified WS-B splits (never touches untouched_final_holdout)
  .venv/bin/python scripts/run_specimen_eval.py \\
      --data-dir ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \\
      --output-dir reports/ws_d/specimen_eval

  # Automatic QC monitor hook when new worker data lands (reserves Jan 1-3 batches untouched)
  .venv/bin/python scripts/run_specimen_eval.py \\
      --qc-hook --new-data-dir /path/to/new_worker_shift \\
      --output-dir reports/ws_d/specimen_eval

  # Fast deterministic synthetic smoke test (zero external data required)
  .venv/bin/python scripts/run_specimen_eval.py --synthetic-smoke --output-dir /tmp/specimen_smoke
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.specimen_eval import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_MODEL_PATHS,
    DEFAULT_P4_SPLIT_PATH,
    DEFAULT_P6_SPLIT_PATH,
    DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    EXPECTED_P6_SHA256,
    HF_REVISION,
    build_synthetic_smoke_dataset,
    discover_real_non_bread_recordings,
    extract_dataset_views_for_rows,
    load_episodes_from_new_data_dir,
    load_ws_b_splits,
    render_markdown_report,
    reserve_prospective_batches,
    run_evaluation_suite,
    save_persisted_non_bread_registry,
    write_prospective_reservation_rule,
)
from paxini_grip.tacnet_v2 import TacNetV2


def _default_candidate_data_dirs() -> List[Path]:
    candidates = [
        Path.home()
        / ".cache"
        / "paxini-hf-shared"
        / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
        / "snapshots"
        / HF_REVISION,
        Path("/content/unpacked_shifts"),
    ]
    env_dir = os.environ.get("PAXINI_UNPACKED_SHIFTS")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    return [p for p in candidates if p.exists()]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "WS-D Sections 10 & 11 Specimen- & Batch-Grouped Evaluation Framework "
            "(strictly locks out all 440 untouched_final_holdout episodes; promotes NO model)."
        )
    )
    ap.add_argument(
        "--p6-split",
        type=Path,
        default=REPO_ROOT / DEFAULT_P6_SPLIT_PATH,
        help="Path to WS-B conservative 6-class split JSON (f5e872b4).",
    )
    ap.add_argument(
        "--p4-split",
        type=Path,
        default=REPO_ROOT / DEFAULT_P4_SPLIT_PATH,
        help="Path to WS-B strict batch-disjoint 4-class split JSON (f5e872b4).",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing unpacked shift manifests or HF snapshot zip archives (repeatable).",
    )
    ap.add_argument(
        "--feature-cache",
        type=Path,
        default=None,
        help="Optional .npz cache path for extracted 1,365 non-holdout episode tensors.",
    )
    ap.add_argument(
        "--new-data-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Directory containing newly landed worker shift or negative-control data (repeatable). "
            "All post-2027-01-01, unknown-SHA, or unseen-batch episodes are automatically reserved "
            "to prospective_eval_jan1_3; real raw .npz non-bread recordings are discovered and persisted."
        ),
    )
    ap.add_argument(
        "--non-bread-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional additional directory to scan for genuine raw .npz non-bread recordings "
            "(repeatable; persisted across incremental QC runs in output_dir/non_bread_registry.json)."
        ),
    )
    ap.add_argument(
        "--qc-hook",
        action="store_true",
        help=(
            "QC monitor hook mode: enforces holdout lockout on --new-data-dir, updates "
            "prospective_reservation_rule.json, and runs full evaluation if historical tensors "
            "or --synthetic-smoke are available (otherwise exits 0 after emitting reservation rule)."
        ),
    )
    ap.add_argument(
        "--hard-surface-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional path to Frozen Gen 5 live hard-surface telemetry JSONL "
            "(READ-ONLY inspection; NEVER tuned on)."
        ),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "ws_d" / "specimen_eval",
        help="Directory for specimen_eval_report.json, specimen_eval_report.md, and prospective_reservation_rule.json.",
    )
    ap.add_argument(
        "--n-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="Number of cluster bootstrap resamples (default: 1000).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Deterministic random seed for cluster bootstrap and classical models (default: 42).",
    )
    ap.add_argument(
        "--skip-tacnet-models",
        action="store_true",
        help="Skip loading TacNetV2 .npz checkpoints (useful for lightweight synthetic smoke).",
    )
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a fast end-to-end smoke evaluation on deterministic synthetic data (zero external files).",
    )
    return ap


def _load_tacnet_checkpoints(repo_root: Path) -> Dict[str, TacNetV2]:
    models: Dict[str, TacNetV2] = {}
    for mname, rel_path in DEFAULT_MODEL_PATHS.items():
        full_p = repo_root / rel_path
        if full_p.exists():
            models[mname] = TacNetV2.load(full_p)
    return models


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rule_out_path = out_dir / "prospective_reservation_rule.json"
    nb_registry_path = out_dir / "non_bread_registry.json"
    nb_cache_path = out_dir / "non_bread_tensor_cache.npz"
    new_data_dirs: List[Path] = [Path(d) for d in (args.new_data_dir or [])]
    nb_search_dirs: List[Path] = list(new_data_dirs) + [Path(d) for d in (args.non_bread_dir or [])]

    # 1. Synthetic smoke mode
    if args.synthetic_smoke:
        synth = build_synthetic_smoke_dataset(seed=args.seed)
        prospective_eps = list(synth["prospective_episodes"])
        for nd in new_data_dirs:
            prospective_eps.extend(
                load_episodes_from_new_data_dir(
                    nd,
                    forbidden_holdout_shas=synth["forbidden_holdout_shas"],
                )
            )
        nb_bundle = discover_real_non_bread_recordings(
            nb_search_dirs,
            forbidden_holdout_shas=synth["forbidden_holdout_shas"],
            existing_registry_path=nb_registry_path if nb_registry_path.exists() else None,
            existing_tensor_cache_path=nb_cache_path if nb_cache_path.exists() else None,
        )
        if nb_bundle["n_valid_episodes"] > 0 or nb_bundle.get("purged_persisted_count", 0) > 0:
            save_persisted_non_bread_registry(nb_bundle, nb_registry_path, nb_cache_path)

        tacnets = {} if args.skip_tacnet_models else _load_tacnet_checkpoints(REPO_ROOT)
        report = run_evaluation_suite(
            train_rows=synth["train_rows"],
            val_rows=synth["val_rows"],
            p4_val_shas=synth["p4_val_shas"],
            tensors_train=synth["tensors_train"],
            tensors_val=synth["tensors_val"],
            forbidden_holdout_shas=synth["forbidden_holdout_shas"],
            historical_manifest_shas=synth["historical_manifest_shas"],
            historical_batch_ids=synth["historical_batch_ids"],
            tacnet_models=tacnets,
            prospective_episodes=prospective_eps,
            existing_rule_path=rule_out_path if rule_out_path.exists() else None,
            non_bread_bundle=nb_bundle,
            hard_surface_jsonl=args.hard_surface_jsonl,
            n_resamples=args.n_resamples,
            seed=args.seed,
            p6_sha256="SYNTHETIC_SMOKE",
            p4_sha256="SYNTHETIC_SMOKE",
        )
        rule_path = write_prospective_reservation_rule(
            report["prospective_reservation_rule"],
            rule_out_path,
        )
        json_path = out_dir / "specimen_eval_report.json"
        md_path = out_dir / "specimen_eval_report.md"
        _atomic_write_text(json_path, json.dumps(report, indent=2) + "\n")
        _atomic_write_text(md_path, render_markdown_report(report) + "\n")
        rec = report["section_11_scorecard_4f"]["recommendation"]["recommended_demo_scope"]
        print(
            f"[SYNTHETIC SMOKE OK] models={len(report['models'])} | "
            f"prospective_reserved={report['prospective_reservation_summary']['prospective_eval_jan1_3_count']} | "
            f"p1_3={report['p1_3_non_bread_real']['status']}({report['p1_3_non_bread_real']['n_valid_episodes']}) | "
            f"recommended_scope={rec}"
        )
        print(f"  Report JSON : {json_path}")
        print(f"  Report MD   : {md_path}")
        print(f"  Rule JSON   : {rule_path}")
        return 0

    # 2. Verified WS-B splits + Hard Holdout Lockout
    splits = load_ws_b_splits(
        args.p6_split,
        args.p4_split,
        expected_p6_sha256=EXPECTED_P6_SHA256,
    )
    print(
        f"[WS-B SPLITS VERIFIED] P6 SHA-256={splits.p6_sha256[:16]}... | "
        f"train={len(splits.p6_train)}, independent_val={len(splits.p6_val)}, "
        f"LOCKED_OUT_HOLDOUT={len(splits.forbidden_holdout_shas)}"
    )

    # Load any newly landed worker episodes (always enforcing holdout lockout)
    prospective_eps: List[Dict[str, Any]] = []
    for nd in new_data_dirs:
        found_eps = load_episodes_from_new_data_dir(
            nd,
            forbidden_holdout_shas=splits.forbidden_holdout_shas,
        )
        prospective_eps.extend(found_eps)
        print(
            f"[NEW DATA SCANNED] {len(found_eps)} episodes from {nd} "
            f"(0 holdout SHAs verified)."
        )

    # Discover and persist genuine raw .npz non-bread recordings (P1-3)
    nb_bundle = discover_real_non_bread_recordings(
        nb_search_dirs,
        forbidden_holdout_shas=splits.forbidden_holdout_shas,
        existing_registry_path=nb_registry_path if nb_registry_path.exists() else None,
        existing_tensor_cache_path=nb_cache_path if nb_cache_path.exists() else None,
    )
    if nb_bundle["n_valid_episodes"] > 0 or nb_bundle.get("purged_persisted_count", 0) > 0:
        save_persisted_non_bread_registry(nb_bundle, nb_registry_path, nb_cache_path)
    if nb_bundle["n_valid_episodes"] > 0:
        print(
            f"[P1-3 NON-BREAD DISCOVERED] valid={nb_bundle['n_valid_episodes']} "
            f"(new={nb_bundle['newly_discovered_count']}, prior={nb_bundle['persisted_prior_count']}, "
            f"clusters={nb_bundle['n_clusters']}, rejected={nb_bundle['rejected_file_count']})"
        )
    else:
        print(
            f"[P1-3 NON-BREAD BLOCKED] 0 genuine raw .npz non-bread recordings "
            f"(rejected non-evidence files={nb_bundle['rejected_file_count']})."
        )

    # Resolve data dirs for historical 1,365 non-holdout episodes
    data_dirs: List[Path] = [Path(d) for d in args.data_dir] if args.data_dir else _default_candidate_data_dirs()

    # In --qc-hook mode without historical raw data dirs/cache, still emit sticky reservation rule + persist negatives
    has_historical_source = bool(data_dirs) or (
        args.feature_cache is not None and Path(args.feature_cache).exists()
    )
    if args.qc_hook and not has_historical_source:
        reservation_inputs = list(splits.p6_train) + list(splits.p6_val) + prospective_eps
        existing_in_shas = {
            str(r.get("raw_tactile_sha256") or "").strip().lower()
            for r in reservation_inputs
            if str(r.get("raw_tactile_sha256") or "").strip()
        }
        for nb_rec in nb_bundle.get("recordings", []):
            nb_sha = str(nb_rec.get("raw_tactile_sha256") or "").strip().lower()
            if nb_sha and nb_sha not in existing_in_shas:
                reservation_inputs.append(nb_rec)
                existing_in_shas.add(nb_sha)
        rule = reserve_prospective_batches(
            reservation_inputs,
            historical_manifest_shas=splits.historical_manifest_shas,
            cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
            historical_batch_ids=splits.historical_batch_ids,
            forbidden_holdout_shas=splits.forbidden_holdout_shas,
            existing_rule_path=rule_out_path if rule_out_path.exists() else None,
            historical_manifest_p6_sha256=splits.p6_sha256,
        )
        rule_path = write_prospective_reservation_rule(rule, rule_out_path)
        print(
            f"[QC-HOOK RESERVATION OK] reserved={rule['prospective_eval_jan1_3_count']} "
            f"across {rule['prospective_group_count']} groups | "
            f"p1_3={nb_bundle['status']}({nb_bundle['n_valid_episodes']}) -> {rule_path}"
        )
        return 0

    if not has_historical_source:
        print(
            "ERROR: No historical raw data directory (--data-dir) or --feature-cache found. "
            "Pass --data-dir /path/to/hf_snapshot_or_shifts, or run --synthetic-smoke.",
            file=sys.stderr,
        )
        return 2

    # Extract 1,365 non-holdout episodes ONLY (holdout lockout enforced inside extractor)
    active_rows = list(splits.p6_train) + list(splits.p6_val)
    n_tr = len(splits.p6_train)
    all_tensors = extract_dataset_views_for_rows(
        active_rows,
        data_dirs=data_dirs,
        forbidden_holdout_shas=splits.forbidden_holdout_shas,
        feature_cache_path=args.feature_cache,
    )
    tensors_train = {k: v[:n_tr] for k, v in all_tensors.items()}
    tensors_val = {k: v[n_tr:] for k, v in all_tensors.items()}

    tacnets = {} if args.skip_tacnet_models else _load_tacnet_checkpoints(REPO_ROOT)
    p4_val_shas = {str(r["raw_tactile_sha256"]).strip().lower() for r in splits.p4_val}

    report = run_evaluation_suite(
        train_rows=splits.p6_train,
        val_rows=splits.p6_val,
        p4_val_shas=p4_val_shas,
        tensors_train=tensors_train,
        tensors_val=tensors_val,
        forbidden_holdout_shas=splits.forbidden_holdout_shas,
        historical_manifest_shas=splits.historical_manifest_shas,
        historical_batch_ids=splits.historical_batch_ids,
        tacnet_models=tacnets,
        prospective_episodes=prospective_eps,
        existing_rule_path=rule_out_path if rule_out_path.exists() else None,
        non_bread_bundle=nb_bundle,
        hard_surface_jsonl=args.hard_surface_jsonl,
        n_resamples=args.n_resamples,
        seed=args.seed,
        p6_sha256=splits.p6_sha256,
        p4_sha256=splits.p4_sha256,
    )

    rule_path = write_prospective_reservation_rule(
        report["prospective_reservation_rule"],
        rule_out_path,
    )
    json_path = out_dir / "specimen_eval_report.json"
    md_path = out_dir / "specimen_eval_report.md"
    _atomic_write_text(json_path, json.dumps(report, indent=2) + "\n")
    _atomic_write_text(md_path, render_markdown_report(report) + "\n")

    rec = report["section_11_scorecard_4f"]["recommendation"]["recommended_demo_scope"]
    print(
        f"[SPECIMEN EVAL COMPLETE] models={len(report['models'])} | "
        f"val_eps={len(splits.p6_val)} | val_clusters={report['cluster_grouping_audit']['independent_val']['n_clusters']} | "
        f"prospective_reserved={report['prospective_reservation_summary']['prospective_eval_jan1_3_count']} | "
        f"p1_3={report['p1_3_non_bread_real']['status']}({report['p1_3_non_bread_real']['n_valid_episodes']}) | "
        f"recommended_scope={rec}"
    )
    print(f"  Report JSON : {json_path}")
    print(f"  Report MD   : {md_path}")
    print(f"  Rule JSON   : {rule_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
