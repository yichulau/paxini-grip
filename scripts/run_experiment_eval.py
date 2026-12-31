#!/usr/bin/env python3
"""Gen 6 Reproducible Experiment Evaluation, Registry Query, Wave Tracker & Weakness CLI.

Examples:
  # 1. Run standardised PROVISIONAL evaluation on frozen Gen 5 baseline (local HF cache)
  /Users/yclau/Desktop/paxini-grip/.venv/bin/python scripts/run_experiment_eval.py evaluate \
      --checkpoint models/bakery_tacnet_v2.npz \
      --hypothesis "Establish PROVISIONAL Gen 5 baseline across 4F/2F views" \
      --reason "WS-D2 Gen 6 evaluation harness baseline" \
      --also-group-splits session_id device_id \
      --out-dir reports/ws_d

  # 2. Query logged runs (including failed runs)
  /Users/yclau/Desktop/paxini-grip/.venv/bin/python scripts/run_experiment_eval.py query \
      --registry reports/ws_d/experiment_registry.jsonl

  # 3. Export weaknesses Markdown from a saved evaluation report
  /Users/yclau/Desktop/paxini-grip/.venv/bin/python scripts/run_experiment_eval.py weaknesses \
      --report reports/ws_d/gen5_provisional_eval.json \
      --out reports/ws_d/weaknesses_latest.md
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paxini_grip.experiments.fingerprint import (
    DEFAULT_HF_DATASET_REPO,
    DatasetFingerprint,
    EpisodeRecord,
    discover_ood_episodes_from_snapshot,
    discover_shift_episodes_from_snapshot,
    load_dataset_manifest,
    resolve_hf_dataset_cache,
    save_dataset_manifest,
)
from paxini_grip.experiments.metrics import (
    ALL_FINGER_VIEWS,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    evaluate_model_on_episodes,
)
from paxini_grip.experiments.registry import (
    ExperimentRegistry,
    format_registry_table,
    generate_run_id,
)
from paxini_grip.experiments.splits import (
    FINAL_HOLDOUT_SPLIT_NAME,
    SPLIT_STATUS_PROVISIONAL,
    SplitManifest,
    assert_holdout_access_allowed,
    build_provisional_group_split,
    build_provisional_specimen_split,
    load_external_split_manifest,
    select_split_episodes,
)
from paxini_grip.experiments.wave_tracker import (
    CollectionWaveTracker,
    summarize_dataset_waves,
)
from paxini_grip.experiments.weakness_exporter import export_weaknesses_markdown
from paxini_grip.tacnet_v2 import load_tactile_model

DEFAULT_CHECKPOINT = Path("models/bakery_tacnet_v2.npz")
DEFAULT_PREPROCESSING_VERSION = "tacnet_v2_spatial_91hz_v1"
DEFAULT_OUT_DIR = Path("reports/ws_d")


def _load_episodes_and_fingerprint(
    *,
    dataset_manifest: Optional[Path],
    snapshot_dir: Optional[Path],
    hf_dataset: str,
    allow_download: bool,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    save_manifest_path: Optional[Path] = None,
    include_ood_probes: bool = True,
) -> tuple[List[EpisodeRecord], DatasetFingerprint, List[EpisodeRecord], Optional[Path]]:
    ood_eps: List[EpisodeRecord] = []
    resolved_snap: Optional[Path] = None

    if dataset_manifest is not None and dataset_manifest.exists():
        episodes, fp = load_dataset_manifest(dataset_manifest)
        manifest_path = dataset_manifest
        if include_ood_probes:
            try:
                resolved_snap = snapshot_dir or resolve_hf_dataset_cache(
                    hf_dataset, cache_dir=cache_dir, revision=revision, allow_download=False
                )
                ood_eps = discover_ood_episodes_from_snapshot(resolved_snap)
            except FileNotFoundError:
                ood_eps = []
        return episodes, fp, ood_eps, manifest_path

    resolved_snap = (
        Path(snapshot_dir)
        if snapshot_dir is not None
        else resolve_hf_dataset_cache(
            hf_dataset, cache_dir=cache_dir, revision=revision, allow_download=allow_download
        )
    )
    episodes, fp = discover_shift_episodes_from_snapshot(resolved_snap)
    if include_ood_probes:
        ood_eps = discover_ood_episodes_from_snapshot(resolved_snap)

    manifest_path = save_manifest_path
    if manifest_path is not None:
        save_dataset_manifest(episodes, fp, manifest_path)
        fp = DatasetFingerprint(
            sha256=fp.sha256,
            episode_count=fp.episode_count,
            unique_specimens=fp.unique_specimens,
            manifest_path=str(manifest_path),
            source_files_sha256=fp.source_files_sha256,
            class_counts=fp.class_counts,
            finger_count_distribution=fp.finger_count_distribution,
            finger_name_configs=fp.finger_name_configs,
            created_at_utc=fp.created_at_utc,
        )
    return episodes, fp, ood_eps, manifest_path


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if isinstance(val, (int, float)) else "—"


def _fmt_num(val: Optional[float], digits: int = 4) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "—"


def render_evaluation_markdown(
    *,
    summary_payload: Mapping[str, Any],
) -> str:
    """Render concise structured Markdown report covering all views, tasks, and splits."""
    status = str(summary_payload.get("split_status") or SPLIT_STATUS_PROVISIONAL)
    primary = summary_payload.get("primary_evaluation") or {}
    fp = summary_payload.get("dataset_fingerprint") or {}
    extra_splits = summary_payload.get("secondary_group_evaluations") or {}
    waves = summary_payload.get("dataset_waves") or []

    lines: List[str] = [
        f"# WS-D2 Experiment Evaluation Report ({status})",
        "",
        f"- **Generated UTC:** `{summary_payload.get('generated_at_utc', '')}`",
        f"- **Run ID:** `{summary_payload.get('run_id', '')}`",
        f"- **Model Checkpoint:** `{summary_payload.get('checkpoint_path', '')}` (`{summary_payload.get('model_family', '')}`, export `{summary_payload.get('export_version', '')}`)",
        f"- **Dataset SHA-256 Fingerprint:** `{fp.get('sha256', '')}` ({fp.get('episode_count', 0)} eligible 6-class episodes, {fp.get('unique_specimens', 0)} unique specimens)",
        f"- **Primary Split Manifest:** `{primary.get('split_manifest_id', '')}` | **Split Status:** **{status}** | **Evaluated Split:** `{primary.get('split_name', '')}`",
        f"- **Hypothesis:** {summary_payload.get('hypothesis', '')}",
        "",
    ]

    if status == SPLIT_STATUS_PROVISIONAL:
        lines.extend(
            [
                "> **PROVISIONAL METRICS NOTICE:** Every split-based metric below is **PROVISIONAL** (grouped by `physical_specimen_id`, plus secondary `session_id`/`device_id` splits where metadata permits) pending WS-B's final corrected grouped splits and frozen final holdout. No frozen `final_holdout` episodes were touched.",
                "",
            ]
        )

    for note in summary_payload.get("disclosures") or []:
        lines.append(f"> **Disclosure:** {note}")
    if summary_payload.get("disclosures"):
        lines.append("")

    def _append_view_table(title: str, eval_dict: Mapping[str, Any]) -> None:
        ev_status = str(eval_dict.get("split_status") or status)
        lines.extend(
            [
                f"## {title} ({ev_status})",
                "",
                "| Finger View | N (Specimens) | Blind 3-SKU Acc / F1 | Blind Fresh Acc / F1 | Known-SKU Fresh Acc (Crois / Bun / White) | Joint 6-Class Acc / Macro-F1 | NLL / Brier / ECE | Hi-Conf Err (>=80%) | OOD FAR / AUROC | Latency p50 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        views = eval_dict.get("finger_views") or {}
        for vname in ALL_FINGER_VIEWS:
            v = views.get(vname) or {}
            if not v.get("available"):
                lines.append(
                    f"| `{vname}` | 0 | — | — | — | — | — | — | — | — |"
                )
                continue
            b3 = v.get("blind_3sku") or {}
            bf = v.get("blind_freshness") or {}
            kf = v.get("known_sku_freshness") or {}
            psku = kf.get("per_sku") or {}
            j6 = v.get("joint_6class") or {}
            hc80 = ((j6.get("high_confidence_error") or {}).get("conf_ge_80")) or {}
            ood = v.get("ood") or {}
            lat = v.get("cpu_latency_ms") or {}

            sku_str = (
                f"{_fmt_pct(kf.get('accuracy'))} ("
                f"{_fmt_pct((psku.get('croissant') or {}).get('accuracy'))} / "
                f"{_fmt_pct((psku.get('soft_bun') or {}).get('accuracy'))} / "
                f"{_fmt_pct((psku.get('white_sandwich_bread') or {}).get('accuracy'))})"
            )
            cal_str = f"{_fmt_num(j6.get('nll'), 3)} / {_fmt_num(j6.get('brier_score'), 3)} / {_fmt_num(j6.get('ece'), 4)}"
            hc_str = (
                f"{_fmt_pct(hc80.get('error_rate_given_high_conf'))} "
                f"({hc80.get('n_high_conf_errors', 0)}/{hc80.get('n_high_conf', 0)})"
            )
            ood_str = f"{_fmt_pct(ood.get('false_ood_alarm_rate'))} / {_fmt_num(ood.get('auroc'), 3)}"
            lines.append(
                f"| `{vname}` | {v.get('n', 0)} ({v.get('unique_specimens', 0)}) | "
                f"{_fmt_pct(b3.get('accuracy'))} / {_fmt_pct(b3.get('macro_f1'))} | "
                f"{_fmt_pct(bf.get('accuracy'))} / {_fmt_pct(bf.get('macro_f1'))} | "
                f"{sku_str} | "
                f"{_fmt_pct(j6.get('accuracy'))} / {_fmt_pct(j6.get('macro_f1'))} | "
                f"{cal_str} | {hc_str} | {ood_str} | {_fmt_num(lat.get('p50_ms'), 2)} |"
            )
        lines.append("")

    _append_view_table(
        f"Primary Specimen-Grouped Split (`{primary.get('split_manifest_id', '')}` / `{primary.get('split_name', '')}`)",
        primary,
    )

    for gfield, sec in extra_splits.items():
        if sec.get("feasible") and sec.get("evaluation"):
            _append_view_table(
                f"Secondary `{gfield}`-Grouped Split (`{sec['evaluation'].get('split_manifest_id', '')}`)",
                sec["evaluation"],
            )
        else:
            diag = sec.get("diagnostics") or {}
            lines.extend(
                [
                    f"## Secondary `{gfield}`-Grouped Split ({status})",
                    "",
                    f"- **Feasible:** `False` — {diag.get('reason', 'Insufficient group diversity.')}",
                    "",
                ]
            )

    if waves:
        lines.extend(
            [
                f"## Collection Waves Detected in Cached Dataset ({status})",
                "",
                "| Wave ID | Dates | +Episodes | Cumulative Episodes | Unique Specimens (Cum) |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for w in waves:
            dates_s = ", ".join(w.get("collection_dates") or ())
            lines.append(
                f"| `{w['wave_id']}` | {dates_s} | +{w['marginal_episodes']} | "
                f"{w['cumulative_episodes']} | {w['cumulative_unique_specimens']} |"
            )
        lines.append("")

    if summary_payload.get("wave_tracker_markdown"):
        lines.append(str(summary_payload["wave_tracker_markdown"]))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _cmd_evaluate(args: argparse.Namespace) -> int:
    # Fail-closed guard before touching data if user requested final_holdout improperly
    assert_holdout_access_allowed(
        requested_split=args.split_name,
        contains_final_holdout=(args.split_name == FINAL_HOLDOUT_SPLIT_NAME),
        purpose=args.purpose,
        evaluate_frozen_holdout=bool(args.evaluate_frozen_holdout),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = Path(args.registry) if args.registry else (out_dir / "experiment_registry.jsonl")
    registry = ExperimentRegistry(registry_path)

    manifest_save_path = (
        Path(args.dataset_manifest)
        if args.dataset_manifest is not None
        else (out_dir / "dataset_manifest.json")
    )
    episodes, fp, ood_eps, manifest_path = _load_episodes_and_fingerprint(
        dataset_manifest=args.dataset_manifest,
        snapshot_dir=args.snapshot_dir,
        hf_dataset=args.hf_dataset,
        allow_download=bool(args.allow_download),
        cache_dir=args.cache_dir,
        revision=args.revision,
        save_manifest_path=manifest_save_path,
        include_ood_probes=not bool(args.no_ood_probes),
    )

    if args.split_manifest is not None:
        split_manifest = load_external_split_manifest(Path(args.split_manifest))
    else:
        split_manifest = build_provisional_specimen_split(
            episodes,
            dataset_sha256=fp.sha256,
            val_fraction=float(args.val_fraction),
            test_fraction=float(args.test_fraction),
            seed=int(args.seed),
        )
        split_manifest.save(out_dir / f"{split_manifest.split_manifest_id}.json")

    eval_episodes = select_split_episodes(
        episodes,
        split_manifest,
        args.split_name,
        purpose=args.purpose,
        evaluate_frozen_holdout=bool(args.evaluate_frozen_holdout),
    )

    ckpt_path = Path(args.checkpoint)
    model = load_tactile_model(ckpt_path)
    model_family = str(getattr(model, "architecture", getattr(model, "schema", type(model).__name__)))
    export_version = f"{getattr(model, 'schema', 'unknown')}_gen{getattr(model, 'model_generation', 0)}"
    run_id = args.run_id or generate_run_id(prefix="eval")

    with registry.track_run(
        run_id=run_id,
        hypothesis=args.hypothesis,
        reason=args.reason,
        model_family=model_family,
        dataset_manifest_path=str(manifest_path or fp.manifest_path),
        dataset_sha256_fingerprint=fp.sha256,
        preprocessing_version=args.preprocessing_version,
        split_manifest_id=split_manifest.split_manifest_id,
        split_status=split_manifest.split_status,
        seeds=[int(args.seed)],
        hyperparameters={
            "split_name": args.split_name,
            "val_fraction": float(args.val_fraction),
            "test_fraction": float(args.test_fraction),
            "include_ood_probes": not bool(args.no_ood_probes),
            "also_group_splits": list(args.also_group_splits or ()),
        },
        checkpoint_path=str(ckpt_path),
        export_version=export_version,
        wave_id=str(args.wave_id or ""),
        notes=str(args.notes or ""),
    ) as run_ctx:
        primary_eval = evaluate_model_on_episodes(
            model,
            eval_episodes,
            ood_episodes=ood_eps if ood_eps else None,
            split_manifest_id=split_manifest.split_manifest_id,
            split_status=split_manifest.split_status,
            split_name=args.split_name,
        )

        # Secondary session/device grouped splits where metadata permits
        secondary_results: Dict[str, Any] = {}
        for gfield in (args.also_group_splits or ()):
            sec_manifest, diag = build_provisional_group_split(
                episodes,
                group_field=gfield,
                dataset_sha256=fp.sha256,
                test_fraction=float(args.test_fraction),
                seed=int(args.seed),
            )
            if sec_manifest is None:
                secondary_results[gfield] = {"feasible": False, "diagnostics": diag, "evaluation": None}
                continue
            sec_manifest.save(out_dir / f"{sec_manifest.split_manifest_id}.json")
            sec_test_eps = select_split_episodes(
                episodes,
                sec_manifest,
                "test",
                purpose="evaluation",
                evaluate_frozen_holdout=False,
            )
            sec_eval = evaluate_model_on_episodes(
                model,
                sec_test_eps,
                ood_episodes=ood_eps if ood_eps else None,
                split_manifest_id=sec_manifest.split_manifest_id,
                split_status=sec_manifest.split_status,
                split_name="test",
            )
            secondary_results[gfield] = {
                "feasible": True,
                "diagnostics": diag,
                "evaluation": sec_eval,
            }

        run_ctx["cpu_latency_ms"] = primary_eval["cpu_latency_ms"]
        run_ctx["metrics"] = {
            **primary_eval,
            "secondary_group_evaluations": {
                k: {
                    "feasible": v["feasible"],
                    "diagnostics": v["diagnostics"],
                    "split_manifest_id": v["evaluation"]["split_manifest_id"] if v["evaluation"] else None,
                    "finger_views": v["evaluation"]["finger_views"] if v["evaluation"] else None,
                }
                for k, v in secondary_results.items()
            },
        }

    # Optional collection-wave tracker baseline initialization
    wave_tracker_md = ""
    dataset_waves = summarize_dataset_waves(episodes)
    if args.init_wave_tracker:
        tracker_path = Path(args.wave_tracker) if args.wave_tracker else (out_dir / "wave_tracker.json")
        tracker = CollectionWaveTracker(tracker_path)
        val_eps = select_split_episodes(
            episodes,
            split_manifest,
            "val",
            purpose="evaluation",
            evaluate_frozen_holdout=False,
        )
        val_eval = evaluate_model_on_episodes(
            model,
            val_eps,
            ood_episodes=ood_eps if ood_eps else None,
            split_manifest_id=split_manifest.split_manifest_id,
            split_status=split_manifest.split_status,
            split_name="val",
        )
        tracker.set_frozen_gen5_baseline(
            eval_report=val_eval,
            checkpoint_path=str(ckpt_path),
            dataset_sha256=fp.sha256,
            split_manifest_id=split_manifest.split_manifest_id,
            split_status=split_manifest.split_status,
            validation_split_name="val",
            notes=(
                "PROVISIONAL independent validation baseline using frozen Gen 5 "
                "models/bakery_tacnet_v2.npz; replace split manifest when WS-B publishes final splits."
            ),
        )
        wave_tracker_md = tracker.render_markdown()

    disclosures: List[str] = []
    if getattr(model, "model_generation", 0) == 5 and getattr(model, "total_episodes", 0) >= 2000:
        disclosures.append(
            f"Frozen Gen 5 checkpoint ({ckpt_path.name}) was previously trained on {model.total_episodes} "
            f"episodes from earlier snapshots of {args.hf_dataset}; scores on overlapping historical "
            "episodes reflect partially in-sample performance until WS-B isolates strictly prospective "
            "held-out specimens."
        )
    if not (primary_eval["finger_views"].get(FINGER_VIEW_REAL_2F) or {}).get("available"):
        disclosures.append(
            "Zero real 2-finger (n_fingers == 2) episodes exist in the eligible 6-class bakery dataset; "
            "`real_2f` is reported explicitly as unavailable (n=0)."
        )

    summary_payload: Dict[str, Any] = {
        "schema": "paxini_ws_d_eval_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "hypothesis": args.hypothesis,
        "reason": args.reason,
        "checkpoint_path": str(ckpt_path),
        "model_family": model_family,
        "export_version": export_version,
        "preprocessing_version": args.preprocessing_version,
        "split_status": split_manifest.split_status,
        "dataset_fingerprint": fp.to_dict(),
        "primary_evaluation": primary_eval,
        "secondary_group_evaluations": secondary_results,
        "dataset_waves": dataset_waves,
        "disclosures": disclosures,
        "registry_path": str(registry_path),
        "wave_tracker_markdown": wave_tracker_md,
    }

    report_json = Path(args.json_out) if args.json_out else (out_dir / "gen5_provisional_eval.json")
    report_md = Path(args.md_out) if args.md_out else (out_dir / "gen5_provisional_eval.md")
    weaknesses_md = Path(args.weaknesses_out) if args.weaknesses_out else (out_dir / "weaknesses_latest.md")

    report_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    report_md.write_text(render_evaluation_markdown(summary_payload=summary_payload), encoding="utf-8")
    export_weaknesses_markdown(
        primary_eval,
        weaknesses_md,
        model_label=f"{ckpt_path.name} ({export_version})",
        extra_notes=disclosures,
    )

    print(f"[{split_manifest.split_status}] Completed run {run_id}")
    print(f"  Dataset SHA-256 : {fp.sha256} ({fp.episode_count} eps, {fp.unique_specimens} specimens)")
    print(f"  Registry JSONL  : {registry_path}")
    print(f"  JSON Report     : {report_json}")
    print(f"  Markdown Report : {report_md}")
    print(f"  Weaknesses MD   : {weaknesses_md}")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    registry = ExperimentRegistry(Path(args.registry))
    runs = registry.query(
        status=args.status,
        model_family=args.model_family,
        split_status=args.split_status,
        split_manifest_id=args.split_manifest_id,
        wave_id=args.wave_id,
        sort_by=args.sort_by,
        descending=not bool(args.ascending),
        limit=args.limit,
    )
    if args.format == "json":
        print(json.dumps(runs, indent=2))
    else:
        print(format_registry_table(runs))
    return 0


def _cmd_weaknesses(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.report).read_text(encoding="utf-8"))
    eval_report = payload.get("primary_evaluation") if "primary_evaluation" in payload else payload
    out_path = export_weaknesses_markdown(
        eval_report,
        Path(args.out),
        model_label=args.model_label or str(payload.get("checkpoint_path") or "Evaluated Model"),
        primary_view=args.primary_view,
        extra_notes=list(payload.get("disclosures") or ()),
    )
    print(f"Exported weaknesses summary -> {out_path}")
    return 0


def _cmd_waves(args: argparse.Namespace) -> int:
    tracker = CollectionWaveTracker(Path(args.wave_tracker))
    if args.format == "json":
        print(json.dumps(tracker.load(), indent=2))
    else:
        print(tracker.render_markdown())
    return 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    _, fp, ood_eps, manifest_path = _load_episodes_and_fingerprint(
        dataset_manifest=None,
        snapshot_dir=args.snapshot_dir,
        hf_dataset=args.hf_dataset,
        allow_download=bool(args.allow_download),
        cache_dir=args.cache_dir,
        revision=args.revision,
        save_manifest_path=args.out_manifest,
        include_ood_probes=True,
    )
    out = {
        "fingerprint": fp.to_dict(),
        "manifest_saved": str(manifest_path) if manifest_path else None,
        "ood_probe_episodes": len(ood_eps),
    }
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Gen 6 Experiment Evaluation, Registry Query, Wave Tracker & Weakness Exporter."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # evaluate
    ev = sub.add_parser("evaluate", help="Run standardised multi-view evaluation and log to JSONL registry.")
    ev.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Model .npz checkpoint path.")
    ev.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET_REPO, help="Hugging Face dataset repo ID.")
    ev.add_argument("--cache-dir", type=Path, default=None, help="Shared Hugging Face cache root.")
    ev.add_argument("--revision", default=None, help="Pinned HF dataset revision SHA or prefix.")
    ev.add_argument("--snapshot-dir", type=Path, default=None, help="Explicit local HF snapshot directory.")
    ev.add_argument("--dataset-manifest", type=Path, default=None, help="Existing dataset manifest JSON.")
    ev.add_argument("--allow-download", action="store_true", help="Allow HF download if local cache missing.")
    ev.add_argument("--split-manifest", type=Path, default=None, help="External split manifest (e.g. WS-B FINAL).")
    ev.add_argument("--split-name", default="test", help="Split name to evaluate (default: test).")
    ev.add_argument(
        "--purpose",
        default="evaluation",
        choices=("evaluation", "final_evaluation", "tuning", "calibration", "selection", "training"),
        help="Execution purpose; final_holdout is strictly forbidden for tuning/calibration/selection/training.",
    )
    ev.add_argument(
        "--evaluate-frozen-holdout",
        action="store_true",
        help="Explicit one-shot unlock required to evaluate episodes marked final_holdout.",
    )
    ev.add_argument("--val-fraction", type=float, default=0.15, help="Provisional val fraction (0-1).")
    ev.add_argument("--test-fraction", type=float, default=0.20, help="Provisional test fraction (0-1).")
    ev.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    ev.add_argument(
        "--also-group-splits",
        nargs="*",
        default=[],
        choices=("session_id", "device_id", "operator_id", "collection_date", "batch_id"),
        help="Additional provisional group splits to evaluate where metadata permits.",
    )
    ev.add_argument("--no-ood-probes", action="store_true", help="Skip OOD probe evaluation from legacy bundle.")
    ev.add_argument("--hypothesis", default="Standardised Gen 6 evaluation run", help="Experiment hypothesis.")
    ev.add_argument("--reason", default="Scheduled benchmark evaluation", help="Reason for running experiment.")
    ev.add_argument("--preprocessing-version", default=DEFAULT_PREPROCESSING_VERSION, help="Preprocessing version tag.")
    ev.add_argument("--run-id", default=None, help="Optional explicit run_id.")
    ev.add_argument("--wave-id", default="", help="Optional collection wave ID.")
    ev.add_argument("--notes", default="", help="Optional notes.")
    ev.add_argument("--registry", type=Path, default=None, help="JSONL experiment registry path.")
    ev.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for reports.")
    ev.add_argument("--json-out", type=Path, default=None, help="Explicit JSON report output path.")
    ev.add_argument("--md-out", type=Path, default=None, help="Explicit Markdown report output path.")
    ev.add_argument("--weaknesses-out", type=Path, default=None, help="Explicit weaknesses Markdown output path.")
    ev.add_argument("--init-wave-tracker", action="store_true", help="Initialize wave tracker Gen 5 baseline on val split.")
    ev.add_argument("--wave-tracker", type=Path, default=None, help="Wave tracker JSON path.")
    ev.set_defaults(func=_cmd_evaluate)

    # query
    q = sub.add_parser("query", help="Query experiment runs from the JSONL registry.")
    q.add_argument("--registry", type=Path, default=DEFAULT_OUT_DIR / "experiment_registry.jsonl")
    q.add_argument("--status", choices=("completed", "failed"), default=None)
    q.add_argument("--model-family", default=None)
    q.add_argument("--split-status", choices=("PROVISIONAL", "WS-B FINAL"), default=None)
    q.add_argument("--split-manifest-id", default=None)
    q.add_argument("--wave-id", default=None)
    q.add_argument("--sort-by", default=None, help="Dot-path metric key, timestamp, or cpu_latency_ms.")
    q.add_argument("--ascending", action="store_true")
    q.add_argument("--limit", type=int, default=None)
    q.add_argument("--format", choices=("table", "json"), default="table")
    q.set_defaults(func=_cmd_query)

    # weaknesses
    wk = sub.add_parser("weaknesses", help="Export WS-C weaknesses_latest.md summary from an eval JSON.")
    wk.add_argument("--report", type=Path, required=True, help="Saved evaluation JSON report.")
    wk.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "weaknesses_latest.md")
    wk.add_argument("--model-label", default=None)
    wk.add_argument("--primary-view", default=FINGER_VIEW_4F, choices=ALL_FINGER_VIEWS)
    wk.set_defaults(func=_cmd_weaknesses)

    # waves
    wv = sub.add_parser("waves", help="Inspect incremental collection-wave progression.")
    wv.add_argument("--wave-tracker", type=Path, default=DEFAULT_OUT_DIR / "wave_tracker.json")
    wv.add_argument("--format", choices=("markdown", "json"), default="markdown")
    wv.set_defaults(func=_cmd_waves)

    # fingerprint
    fp_cmd = sub.add_parser("fingerprint", help="Compute deterministic SHA-256 dataset fingerprint from cache.")
    fp_cmd.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET_REPO)
    fp_cmd.add_argument("--cache-dir", type=Path, default=None)
    fp_cmd.add_argument("--revision", default=None)
    fp_cmd.add_argument("--snapshot-dir", type=Path, default=None)
    fp_cmd.add_argument("--allow-download", action="store_true")
    fp_cmd.add_argument("--out-manifest", type=Path, default=None)
    fp_cmd.set_defaults(func=_cmd_fingerprint)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
