#!/usr/bin/env python3
"""WS-D Consolidated CPU Suite: Gen 5 Parity & Baseline (D1), Classical Baselines & 4F->2F Ablation (D3),
Mechanical Feature Study & Cross-Device/Operator Generalisation (D4), and PROVISIONAL Leaderboard.

All split-based metrics are explicitly stamped `PROVISIONAL` until WS-B's corrected grouped
splits and frozen final holdout are merged. Never touches any `final_holdout` episodes.

Usage:
  PYTHONPATH=. /Users/yclau/Desktop/paxini-grip/.venv/bin/python scripts/run_ws_d_suite.py \
      --cache-dir /Users/yclau/.cache/paxini-hf-shared \
      --revision f5e872b4 \
      --out-dir reports/ws_d
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paxini_grip.experiments import (
    DEFAULT_CLASSICAL_MODELS,
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_DATASET_REVISION,
    DEFAULT_SHARED_HF_CACHE,
    FEATURE_SET_PHYS_28,
    FEATURE_SET_PHYS_40,
    FEATURE_SET_PHYS_40_PLUS_SEQ,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    MODEL_FAMILY_HGBDT,
    MODEL_FAMILY_LOGREG,
    MODEL_FAMILY_RF,
    REGIME_TRAIN_4F_ONLY,
    REGIME_TRAIN_MULTIVIEW,
    REGIME_TRAIN_SIM2F_IDX_MID,
    SPLIT_STATUS_PROVISIONAL,
    CollectionWaveTracker,
    ExperimentRegistry,
    audit_group_metadata,
    build_episode_tensor_cache,
    build_provisional_group_split,
    build_provisional_specimen_split,
    compute_cross_device_feature_shift,
    compute_mechanical_feature_rankings,
    discover_ood_episodes_from_snapshot,
    discover_shift_episodes_from_snapshot,
    evaluate_model_from_cache,
    export_weaknesses_markdown,
    load_external_split_manifest,
    render_feature_study_markdown,
    render_parity_markdown,
    resolve_hf_dataset_cache,
    run_gen5_parity_audit,
    run_leave_one_group_out_study,
    save_dataset_manifest,
    select_split_episodes,
    summarize_dataset_waves,
    train_and_evaluate_classical_model,
)
from paxini_grip.tacnet_v2 import load_tactile_model
from scripts.run_experiment_eval import render_evaluation_markdown

LEADERBOARD_SCHEMA = "paxini_ws_d_leaderboard_v1"
CLASSICAL_REPORT_SCHEMA = "paxini_ws_d3_classical_baselines_v1"


def _fmt_pct(v: Optional[float]) -> str:
    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"


def _fmt_num(v: Optional[float], d: int = 3) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"


def _fmt_pp(v: Optional[float]) -> str:
    return f"{v * 100:+.1f} pp" if isinstance(v, (int, float)) else "—"


def _extract_leaderboard_row(
    *,
    entry_id: str,
    run_id: str,
    model_family: str,
    training_regime: str,
    feature_set: str,
    eval_report: Mapping[str, Any],
    in_sample_caveat: bool = False,
    notes: str = "",
) -> Dict[str, Any]:
    views = eval_report.get("finger_views") or {}

    def _v_summary(vname: str) -> Dict[str, Any]:
        v = views.get(vname) or {}
        if not v.get("available"):
            return {"available": False, "n": 0}
        j6 = v.get("joint_6class") or {}
        b3 = v.get("blind_3sku") or {}
        bf = v.get("blind_freshness") or {}
        kf = v.get("known_sku_freshness") or {}
        psku = kf.get("per_sku") or {}
        hc80 = ((j6.get("high_confidence_error") or {}).get("conf_ge_80")) or {}
        ood = v.get("ood") or {}
        lat = v.get("cpu_latency_ms") or {}
        return {
            "available": True,
            "n": v.get("n", 0),
            "joint_6class_acc": j6.get("accuracy"),
            "joint_6class_macro_f1": j6.get("macro_f1"),
            "blind_3sku_acc": b3.get("accuracy"),
            "blind_freshness_acc": bf.get("accuracy"),
            "known_sku_freshness_acc": kf.get("accuracy"),
            "known_sku_croissant_acc": (psku.get("croissant") or {}).get("accuracy"),
            "known_sku_soft_bun_acc": (psku.get("soft_bun") or {}).get("accuracy"),
            "known_sku_white_bread_acc": (psku.get("white_sandwich_bread") or {}).get("accuracy"),
            "nll": j6.get("nll"),
            "brier_score": j6.get("brier_score"),
            "ece": j6.get("ece"),
            "high_conf_80_err_rate": hc80.get("error_rate_given_high_conf"),
            "high_conf_80_errors": hc80.get("n_high_conf_errors"),
            "high_conf_80_total": hc80.get("n_high_conf"),
            "ood_far": ood.get("false_ood_alarm_rate"),
            "ood_auroc": ood.get("auroc"),
            "latency_p50_ms": lat.get("p50_ms"),
        }

    s4 = _v_summary(FINGER_VIEW_4F)
    s2s = _v_summary(FINGER_VIEW_SIM_2F_STRONGEST)
    s2im = _v_summary(FINGER_VIEW_SIM_2F_INDEX_MIDDLE)
    sr2 = _v_summary(FINGER_VIEW_REAL_2F)

    delta_2s = (
        round(s2s["joint_6class_acc"] - s4["joint_6class_acc"], 4)
        if (s4.get("available") and s2s.get("available"))
        else None
    )
    delta_2im = (
        round(s2im["joint_6class_acc"] - s4["joint_6class_acc"], 4)
        if (s4.get("available") and s2im.get("available"))
        else None
    )

    return {
        "entry_id": entry_id,
        "run_id": run_id,
        "split_status": eval_report.get("split_status", SPLIT_STATUS_PROVISIONAL),
        "split_manifest_id": eval_report.get("split_manifest_id", ""),
        "model_family": model_family,
        "training_regime": training_regime,
        "feature_set": feature_set,
        "in_sample_caveat": bool(in_sample_caveat),
        "views": {
            FINGER_VIEW_4F: s4,
            FINGER_VIEW_SIM_2F_STRONGEST: s2s,
            FINGER_VIEW_SIM_2F_INDEX_MIDDLE: s2im,
            FINGER_VIEW_REAL_2F: sr2,
        },
        "transfer_gap_4f_to_sim2f_strongest_acc": delta_2s,
        "transfer_gap_4f_to_sim2f_index_middle_acc": delta_2im,
        "cpu_latency_ms": eval_report.get("cpu_latency_ms"),
        "notes": notes,
    }


def render_classical_baselines_markdown(payload: Mapping[str, Any]) -> str:
    status = str(payload.get("split_status") or SPLIT_STATUS_PROVISIONAL)
    rows: List[Dict[str, Any]] = list(payload.get("entries") or ())
    cv = payload.get("five_fold_cv") or {}

    lines = [
        f"# WS-D3 Classical Mechanical Baselines & 4F→2F Transfer Ablation ({status})",
        "",
        f"- **Generated UTC:** `{payload.get('generated_at_utc', '')}`",
        f"- **Dataset SHA-256:** `{payload.get('dataset_sha256', '')}` ({payload.get('dataset_episode_count', 0)} episodes, {payload.get('dataset_unique_specimens', 0)} specimens)",
        f"- **Split Manifest:** `{payload.get('split_manifest_id', '')}` (**{status}**)",
        "",
        "> **PROVISIONAL NOTICE:** All classical baseline and transfer ablation metrics below are **PROVISIONAL** (computed on `physical_specimen_id`-grouped splits with zero specimen leakage) until WS-B's corrected grouped splits and frozen final holdout are merged.",
        "",
        "## 1. Main Model & 4F→2F Transfer Ablation Matrix (Held-Out Test Split)",
        "",
        "| Entry | Regime | Feats | 4F 6-Cls Acc / F1 | Sim-2F(Strong) Acc / F1 | Sim-2F(Idx+Mid) Acc / F1 | Δ(4F→Idx+Mid) | 4F Known-SKU Fresh | Sim-2F(Idx+Mid) Known-SKU Fresh | 4F ECE / NLL | 4F OOD AUROC | p50 ms |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for r in rows:
        v4 = r["views"][FINGER_VIEW_4F]
        v2s = r["views"][FINGER_VIEW_SIM_2F_STRONGEST]
        v2im = r["views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]
        lines.append(
            f"| `{r['entry_id']}` | `{r['training_regime']}` | `{r['feature_set']}` | "
            f"{_fmt_pct(v4.get('joint_6class_acc'))} / {_fmt_pct(v4.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pct(v2s.get('joint_6class_acc'))} / {_fmt_pct(v2s.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pct(v2im.get('joint_6class_acc'))} / {_fmt_pct(v2im.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pp(r.get('transfer_gap_4f_to_sim2f_index_middle_acc'))} | "
            f"{_fmt_pct(v4.get('known_sku_freshness_acc'))} | "
            f"{_fmt_pct(v2im.get('known_sku_freshness_acc'))} | "
            f"{_fmt_num(v4.get('ece'), 3)} / {_fmt_num(v4.get('nll'), 3)} | "
            f"{_fmt_num(v4.get('ood_auroc'), 3)} | {_fmt_num(v4.get('latency_p50_ms'), 2)} |"
        )

    if cv:
        lines.extend(
            [
                "",
                f"## 2. 5-Fold Specimen-Grouped Cross-Validation Stability ({status})",
                "",
                "| Model | Feature Set | 4F 6-Cls Acc (Mean ± Std) | 4F Macro-F1 (Mean ± Std) | Sim-2F(Idx+Mid) 6-Cls Acc (Mean ± Std) | Sim-2F(Idx+Mid) Macro-F1 (Mean ± Std) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for key, st in cv.items():
            c4 = st.get(FINGER_VIEW_4F) or {}
            c2 = st.get(FINGER_VIEW_SIM_2F_INDEX_MIDDLE) or {}
            lines.append(
                f"| `{st['model_family']}` | `{st['feature_set']}` | "
                f"{_fmt_pct(c4.get('acc_mean'))} ± {_fmt_pct(c4.get('acc_std'))} | "
                f"{_fmt_pct(c4.get('f1_mean'))} ± {_fmt_pct(c4.get('f1_std'))} | "
                f"{_fmt_pct(c2.get('acc_mean'))} ± {_fmt_pct(c2.get('acc_std'))} | "
                f"{_fmt_pct(c2.get('f1_mean'))} ± {_fmt_pct(c2.get('f1_std'))} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_leaderboard_markdown(lb: Mapping[str, Any]) -> str:
    status = str(lb.get("split_status") or SPLIT_STATUS_PROVISIONAL)
    rows: List[Dict[str, Any]] = list(lb.get("entries") or ())
    parity = lb.get("gen5_parity_summary") or {}

    lines = [
        f"# PAXINI-CES-ML-001 WS-D Leaderboard ({status})",
        "",
        f"- **Generated UTC:** `{lb.get('generated_at_utc', '')}`",
        f"- **Dataset Repo / Revision:** `{lb.get('hf_dataset', '')}` @ `{lb.get('hf_revision', '')}`",
        f"- **Dataset SHA-256:** `{lb.get('dataset_sha256', '')}` ({lb.get('episode_count', 0)} episodes, {lb.get('unique_specimens', 0)} unique specimens)",
        f"- **Primary Split Manifest:** `{lb.get('split_manifest_id', '')}` (**{status}**)",
        f"- **Gen 5 Export Parity (`models/bakery_tacnet_v2.npz`):** `{'PASS' if parity.get('overall_passed') else 'FAIL'}` (max float64 logit diff `{parity.get('max_abs_logit_diff', 0.0):.2e}`, BN-fold diff `{parity.get('bn_fold_max_diff', 0.0):.2e}`, torch_installed=`{parity.get('torch_available')}`)",
        "",
        "> **PROVISIONAL LEADERBOARD NOTICE:** Every metric below is **PROVISIONAL** pending WS-B's final corrected grouped splits and frozen final holdout. Entries marked `*` (frozen Gen 5 checkpoint) have historical training overlap with earlier shifts and are shown as reference benchmarks only, not apples-to-apples held-out test winners.",
        "",
        "## Ranked Leaderboard — 4F vs Simulated 2F (Index+Middle & Strongest-2F)",
        "",
        "| Rank | Entry | Model Family | Regime / Feats | 4F 6-Cls Acc / F1 | Sim-2F(Idx+Mid) Acc / F1 | Sim-2F(Strong) Acc / F1 | 4F 3-SKU Acc | 4F Known-SKU Fresh | 4F Hi-Conf Err (>=80%) | 4F ECE | 4F OOD AUROC | p50 ms |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]

    for idx, r in enumerate(rows, start=1):
        v4 = r["views"][FINGER_VIEW_4F]
        v2im = r["views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]
        v2s = r["views"][FINGER_VIEW_SIM_2F_STRONGEST]
        star = " \\*" if r.get("in_sample_caveat") else ""
        hc = (
            f"{_fmt_pct(v4.get('high_conf_80_err_rate'))} ({v4.get('high_conf_80_errors', 0)}/{v4.get('high_conf_80_total', 0)})"
            if v4.get("available")
            else "—"
        )
        lines.append(
            f"| {idx} | `{r['entry_id']}`{star} | `{r['model_family']}` | `{r['training_regime']}` / `{r['feature_set']}` | "
            f"{_fmt_pct(v4.get('joint_6class_acc'))} / {_fmt_pct(v4.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pct(v2im.get('joint_6class_acc'))} / {_fmt_pct(v2im.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pct(v2s.get('joint_6class_acc'))} / {_fmt_pct(v2s.get('joint_6class_macro_f1'))} | "
            f"{_fmt_pct(v4.get('blind_3sku_acc'))} | "
            f"{_fmt_pct(v4.get('known_sku_freshness_acc'))} | "
            f"{hc} | {_fmt_num(v4.get('ece'), 4)} | {_fmt_num(v4.get('ood_auroc'), 3)} | {_fmt_num(v4.get('latency_p50_ms'), 2)} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts Generated by WS-D Suite",
            "",
            "- `reports/ws_d/gen5_parity_report.json` & `reports/ws_d/gen5_parity_report.md` (WS-D1 parity)",
            "- `reports/ws_d/gen5_provisional_eval.json`, `reports/ws_d/gen5_provisional_eval.md`, `reports/ws_d/weaknesses_latest.md`, `reports/ws_d/wave_tracker.json` (WS-D1/D2 baseline)",
            "- `reports/ws_d/classical_baselines_provisional.json` & `reports/ws_d/classical_baselines_provisional.md` (WS-D3 classical baselines & 4F→2F ablation)",
            "- `reports/ws_d/feature_study_cross_device_provisional.json` & `reports/ws_d/feature_study_cross_device_provisional.md` (WS-D4 feature & cross-device/operator study)",
            "- `reports/ws_d/experiment_registry.jsonl` (append-only run log covering every completed run)",
            "",
        ]
    )
    return "\n".join(lines)


def _run_five_fold_cv(
    episodes,
    split_manifest,
    cache,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 5-fold specimen-grouped CV (using manifest.folds) for core classical baselines."""
    from sklearn.metrics import f1_score
    from paxini_grip.experiments.classical import build_sklearn_estimator

    folds = sorted({split_manifest.fold_for(ep) for ep in episodes if split_manifest.fold_for(ep) is not None})
    if len(folds) < 2:
        return {}

    configs = [
        (MODEL_FAMILY_HGBDT, FEATURE_SET_PHYS_40),
        (MODEL_FAMILY_HGBDT, FEATURE_SET_PHYS_40_PLUS_SEQ),
        (MODEL_FAMILY_RF, FEATURE_SET_PHYS_40),
        (MODEL_FAMILY_LOGREG, FEATURE_SET_PHYS_40),
    ]
    out: Dict[str, Any] = {}
    for mfam, fset in configs:
        key = f"{mfam}__{fset}"
        res_by_view: Dict[str, Any] = {"model_family": mfam, "feature_set": fset, "n_folds": len(folds)}
        for view in (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE):
            accs, f1s = [], []
            for f_idx in folds:
                tr_eps = [ep for ep in episodes if split_manifest.fold_for(ep) != f_idx]
                te_eps = [ep for ep in episodes if split_manifest.fold_for(ep) == f_idx]
                X_tr, y_tr, _, _ = cache.build_matrix(tr_eps, (view,), feature_set=fset)
                X_te, y_te, _, _ = cache.build_matrix(te_eps, (view,), feature_set=fset)
                if len(y_tr) < 10 or len(y_te) < 5:
                    continue
                est, _ = build_sklearn_estimator(mfam, seed=seed + int(f_idx))
                est.fit(X_tr, y_tr)
                preds = est.predict(X_te)
                accs.append(float(np.mean(preds == np.asarray(y_te))))
                f1s.append(float(f1_score(y_te, preds, average="macro", zero_division=0)))
            res_by_view[view] = {
                "acc_mean": round(float(np.mean(accs)), 4) if accs else None,
                "acc_std": round(float(np.std(accs)), 4) if accs else None,
                "f1_mean": round(float(np.mean(f1s)), 4) if f1s else None,
                "f1_std": round(float(np.std(f1s)), 4) if f1s else None,
            }
        out[key] = res_by_view
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run consolidated WS-D1/D3/D4 suite on Mac Studio CPU.")
    ap.add_argument("--checkpoint", type=Path, default=Path("models/bakery_tacnet_v2.npz"))
    ap.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET_REPO)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_SHARED_HF_CACHE)
    ap.add_argument("--revision", default=DEFAULT_HF_DATASET_REVISION[:8])
    ap.add_argument("--out-dir", type=Path, default=Path("reports/ws_d"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reset-registry", action="store_true", help="Write fresh registry if re-running full suite cleanly.")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = out_dir / "experiment_registry.jsonl"
    if args.reset_registry and registry_path.exists():
        registry_path.unlink()
    registry = ExperimentRegistry(registry_path)

    # 1. Resolve shared HF snapshot & rebuild dataset manifest with Mac Studio shared paths
    snap_dir = resolve_hf_dataset_cache(
        args.hf_dataset,
        cache_dir=args.cache_dir,
        revision=args.revision,
        allow_download=False,
    )
    print(f"[WS-D] Resolved shared HF snapshot: {snap_dir}", flush=True)
    episodes, fp = discover_shift_episodes_from_snapshot(snap_dir)
    ood_eps = discover_ood_episodes_from_snapshot(snap_dir)
    manifest_path = out_dir / "dataset_manifest.json"
    save_dataset_manifest(episodes, fp, manifest_path)
    print(
        f"[WS-D] Dataset SHA-256: {fp.sha256} ({fp.episode_count} eps, {fp.unique_specimens} specimens, {len(ood_eps)} OOD probes)",
        flush=True,
    )

    # Reuse existing provisional specimen split if matching dataset SHA-256, else build fresh
    existing_spec_splits = sorted(out_dir.glob(f"provisional_specimen_seed{args.seed}_*.json"))
    split_manifest = None
    for cand in existing_spec_splits:
        m = load_external_split_manifest(cand)
        if m.dataset_sha256 == fp.sha256:
            split_manifest = m
            print(f"[WS-D] Reusing matching PROVISIONAL split manifest: {cand.name}", flush=True)
            break
    if split_manifest is None:
        split_manifest = build_provisional_specimen_split(
            episodes, dataset_sha256=fp.sha256, val_fraction=0.15, test_fraction=0.20, seed=args.seed
        )
        split_manifest.save(out_dir / f"{split_manifest.split_manifest_id}.json")

    train_eps = select_split_episodes(episodes, split_manifest, "train", purpose="training")
    val_eps = select_split_episodes(episodes, split_manifest, "val", purpose="evaluation")
    test_eps = select_split_episodes(episodes, split_manifest, "test", purpose="evaluation")
    print(f"[WS-D] Split counts -> train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)}", flush=True)

    # 2. Pre-extract EpisodeTensors once for all episodes + OOD probes across all views
    t_cache0 = time.perf_counter()
    cache = build_episode_tensor_cache(episodes, ood_episodes=ood_eps)
    print(
        f"[WS-D] Built EpisodeTensorCache ({len(cache.tensors_by_key)} view-tensors) in {time.perf_counter() - t_cache0:.1f}s",
        flush=True,
    )

    # 3. WS-D1: Frozen Gen 5 Numerical Parity Check & Weakness Baseline
    print("[WS-D1] Running Gen 5 numerical parity & checkpoint integrity audit ...", flush=True)
    parity_report = run_gen5_parity_audit(args.checkpoint, test_eps, max_episodes=36, seed=args.seed)
    (out_dir / "gen5_parity_report.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")
    (out_dir / "gen5_parity_report.md").write_text(render_parity_markdown(parity_report), encoding="utf-8")
    print(
        f"[WS-D1] Parity overall_passed={parity_report['overall_passed']} | "
        f"max_logit_diff={parity_report['float64_reference_parity']['max_abs_logit_diff']:.3e} | "
        f"bn_fold_passed={parity_report['bn_folding_math_parity']['passed']}",
        flush=True,
    )

    gen5_model = load_tactile_model(args.checkpoint)
    gen5_run_id = "ws_d1_gen5_frozen_baseline"
    with registry.track_run(
        run_id=gen5_run_id,
        hypothesis="Reproduce frozen Gen 5 TacNetV2 across 4F, sim-2F strongest, sim-2F Index+Middle, and OOD probes",
        reason="WS-D1 frozen baseline reproduction and weakness extraction",
        model_family="tacnet_v2_spatial",
        dataset_manifest_path=str(manifest_path),
        dataset_sha256_fingerprint=fp.sha256,
        preprocessing_version="tacnet_v2_spatial_91hz_v1",
        split_manifest_id=split_manifest.split_manifest_id,
        split_status=split_manifest.split_status,
        seeds=[args.seed],
        hyperparameters={"checkpoint": str(args.checkpoint), "model_generation": 5},
        checkpoint_path=str(args.checkpoint),
        export_version="paxini_tacnet_v2_gen5",
        wave_id="wave_all_f5e872b4",
        notes="Frozen Gen 5 checkpoint trained on 2039 historical episodes; partially in-sample on overlapping shifts.",
    ) as ctx:
        gen5_test_eval = evaluate_model_from_cache(
            gen5_model,
            test_eps,
            cache,
            ood_episodes=ood_eps,
            split_manifest_id=split_manifest.split_manifest_id,
            split_status=split_manifest.split_status,
            split_name="test",
        )
        # Secondary group splits (session_id, device_id)
        secondary_results: Dict[str, Any] = {}
        for gfield in ("session_id", "device_id"):
            sec_m, diag = build_provisional_group_split(
                episodes, group_field=gfield, dataset_sha256=fp.sha256, test_fraction=0.25, seed=args.seed
            )
            if sec_m is None:
                secondary_results[gfield] = {"feasible": False, "diagnostics": diag, "evaluation": None}
                continue
            sec_m.save(out_dir / f"{sec_m.split_manifest_id}.json")
            sec_test = select_split_episodes(episodes, sec_m, "test", purpose="evaluation")
            sec_eval = evaluate_model_from_cache(
                gen5_model,
                sec_test,
                cache,
                ood_episodes=ood_eps,
                split_manifest_id=sec_m.split_manifest_id,
                split_status=sec_m.split_status,
                split_name="test",
            )
            secondary_results[gfield] = {"feasible": True, "diagnostics": diag, "evaluation": sec_eval}
        ctx["cpu_latency_ms"] = gen5_test_eval["cpu_latency_ms"]
        ctx["metrics"] = {
            **gen5_test_eval,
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

    # Initialize wave tracker baseline on val split
    gen5_val_eval = evaluate_model_from_cache(
        gen5_model,
        val_eps,
        cache,
        ood_episodes=ood_eps,
        split_manifest_id=split_manifest.split_manifest_id,
        split_status=split_manifest.split_status,
        split_name="val",
    )
    tracker = CollectionWaveTracker(out_dir / "wave_tracker.json")
    tracker.set_frozen_gen5_baseline(
        eval_report=gen5_val_eval,
        checkpoint_path=str(args.checkpoint),
        dataset_sha256=fp.sha256,
        split_manifest_id=split_manifest.split_manifest_id,
        split_status=split_manifest.split_status,
        validation_split_name="val",
        notes="PROVISIONAL val baseline for frozen Gen 5 models/bakery_tacnet_v2.npz.",
    )
    dataset_waves = summarize_dataset_waves(episodes)

    disclosures = [
        f"Frozen Gen 5 checkpoint ({args.checkpoint.name}) was previously trained on {gen5_model.total_episodes} "
        f"episodes from earlier snapshots of {args.hf_dataset}; scores on overlapping historical episodes reflect "
        "partially in-sample performance until WS-B isolates strictly prospective held-out specimens.",
        "Zero real 2-finger (n_fingers == 2) episodes exist in the eligible 6-class bakery dataset; "
        "`real_2f` is reported explicitly as unavailable (n=0).",
    ]
    gen5_summary_payload = {
        "schema": "paxini_ws_d_eval_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": gen5_run_id,
        "hypothesis": "Reproduce frozen Gen 5 TacNetV2 across 4F/2F views and record weakness baseline",
        "reason": "WS-D1 frozen baseline reproduction",
        "checkpoint_path": str(args.checkpoint),
        "model_family": "tacnet_v2_spatial",
        "export_version": "paxini_tacnet_v2_gen5",
        "preprocessing_version": "tacnet_v2_spatial_91hz_v1",
        "split_status": split_manifest.split_status,
        "dataset_fingerprint": fp.to_dict(),
        "primary_evaluation": gen5_test_eval,
        "secondary_group_evaluations": secondary_results,
        "dataset_waves": dataset_waves,
        "disclosures": disclosures,
        "registry_path": str(registry_path),
        "wave_tracker_markdown": tracker.render_markdown(),
    }
    (out_dir / "gen5_provisional_eval.json").write_text(
        json.dumps(gen5_summary_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "gen5_provisional_eval.md").write_text(
        render_evaluation_markdown(summary_payload=gen5_summary_payload), encoding="utf-8"
    )
    export_weaknesses_markdown(
        gen5_test_eval,
        out_dir / "weaknesses_latest.md",
        model_label=f"{args.checkpoint.name} (paxini_tacnet_v2_gen5)",
        extra_notes=disclosures,
    )

    leaderboard_entries: List[Dict[str, Any]] = [
        _extract_leaderboard_row(
            entry_id="gen5_tacnet_v2_frozen",
            run_id=gen5_run_id,
            model_family="tacnet_v2_spatial",
            training_regime="gen5_multiview_swa_gpu",
            feature_set="spatial_10x85+seq_6x64+phys_40",
            eval_report=gen5_test_eval,
            in_sample_caveat=True,
            notes="Frozen Gen 5 neural baseline (partially in-sample on overlapping historical shifts).",
        )
    ]

    # 4. WS-D3: Classical Mechanical Baselines & 4F-to-2F Transfer Ablation
    print("[WS-D3] Running CPU classical mechanical baselines & 4F->2F transfer ablation ...", flush=True)
    experiment_specs = [
        # Core 4F-only baselines (phys_40) — tests zero-shot 4F->2F transfer
        ("hgbdt_4f_phys40", MODEL_FAMILY_HGBDT, REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_40,
         "Evaluate HistGradientBoosting trained on 4F phys_40 across 4F and zero-shot simulated 2F views"),
        ("rf_4f_phys40", MODEL_FAMILY_RF, REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_40,
         "Evaluate RandomForest trained on 4F phys_40 across 4F and zero-shot simulated 2F views"),
        ("extratrees_4f_phys40", DEFAULT_CLASSICAL_MODELS[2], REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_40,
         "Evaluate ExtraTrees trained on 4F phys_40 across 4F and zero-shot simulated 2F views"),
        ("logreg_4f_phys40", MODEL_FAMILY_LOGREG, REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_40,
         "Evaluate L2 LogisticRegression trained on 4F phys_40 across 4F and zero-shot simulated 2F views"),
        # Feature-set ablation on HGBDT: phys_28 vs phys_40 vs phys_40_plus_seq
        ("hgbdt_4f_phys28", MODEL_FAMILY_HGBDT, REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_28,
         "Ablate 12 spatial dome features by training HGBDT on 28 base physics features only"),
        ("hgbdt_4f_phys40_seq", MODEL_FAMILY_HGBDT, REGIME_TRAIN_4F_ONLY, FEATURE_SET_PHYS_40_PLUS_SEQ,
         "Test whether adding temporal curve statistics + contact magnitude improves HGBDT over phys_40"),
        # Multi-view (4F + sim-2F) training ablation — tests closing the 4F->2F transfer gap
        ("hgbdt_multiview_phys40", MODEL_FAMILY_HGBDT, REGIME_TRAIN_MULTIVIEW, FEATURE_SET_PHYS_40,
         "Multi-view 4F+2F training on phys_40 closes the 4F->sim-2F(Index+Middle) transfer gap"),
        ("hgbdt_multiview_phys40_seq", MODEL_FAMILY_HGBDT, REGIME_TRAIN_MULTIVIEW, FEATURE_SET_PHYS_40_PLUS_SEQ,
         "Multi-view 4F+2F training on phys_40+seq_stats improves both 4F and sim-2F(Index+Middle)"),
        ("rf_multiview_phys40", MODEL_FAMILY_RF, REGIME_TRAIN_MULTIVIEW, FEATURE_SET_PHYS_40,
         "Multi-view 4F+2F training on RandomForest improves sim-2F transfer"),
        ("logreg_multiview_phys40", MODEL_FAMILY_LOGREG, REGIME_TRAIN_MULTIVIEW, FEATURE_SET_PHYS_40,
         "Multi-view 4F+2F training on LogisticRegression improves sim-2F transfer"),
        # Dedicated 2F specialist (Index+Middle only) — tests ceiling on sim-2F and reverse 2F->4F transfer
        ("hgbdt_sim2f_idxmid_only_phys40", MODEL_FAMILY_HGBDT, REGIME_TRAIN_SIM2F_IDX_MID, FEATURE_SET_PHYS_40,
         "Dedicated sim-2F(Index+Middle) specialist HGBDT sets 2F-only ceiling and tests reverse 2F->4F transfer"),
        ("rf_sim2f_idxmid_only_phys40", MODEL_FAMILY_RF, REGIME_TRAIN_SIM2F_IDX_MID, FEATURE_SET_PHYS_40,
         "Dedicated sim-2F(Index+Middle) specialist RandomForest sets 2F-only ceiling"),
    ]

    classical_entries: List[Dict[str, Any]] = []
    classical_full_evals: Dict[str, Any] = {}
    for entry_id, mfam, regime, fset, hyp in experiment_specs:
        run_id = f"ws_d3_{entry_id}"
        with registry.track_run(
            run_id=run_id,
            hypothesis=hyp,
            reason="WS-D3 CPU classical mechanical baseline & 4F-to-2F transfer ablation",
            model_family=mfam,
            dataset_manifest_path=str(manifest_path),
            dataset_sha256_fingerprint=fp.sha256,
            preprocessing_version=f"mechanical_{fset}_91hz_v1",
            split_manifest_id=split_manifest.split_manifest_id,
            split_status=split_manifest.split_status,
            seeds=[args.seed],
            hyperparameters={"training_regime": regime, "feature_set": fset},
            checkpoint_path="",
            export_version="sklearn_cpu_inmemory",
            wave_id="wave_all_f5e872b4",
            notes="PROVISIONAL specimen-grouped split evaluation.",
        ) as ctx:
            mdl, ev_rep = train_and_evaluate_classical_model(
                model_family=mfam,
                train_episodes=train_eps,
                val_episodes=val_eps,
                test_episodes=test_eps,
                cache=cache,
                ood_episodes=ood_eps,
                training_regime=regime,
                feature_set=fset,
                split_manifest_id=split_manifest.split_manifest_id,
                split_status=split_manifest.split_status,
                seed=args.seed,
            )
            ctx["hyperparameters"] = mdl.hyperparameters
            ctx["cpu_latency_ms"] = ev_rep["cpu_latency_ms"]
            ctx["metrics"] = ev_rep

        row = _extract_leaderboard_row(
            entry_id=entry_id,
            run_id=run_id,
            model_family=mfam,
            training_regime=regime,
            feature_set=fset,
            eval_report=ev_rep,
            in_sample_caveat=False,
            notes=hyp,
        )
        classical_entries.append(row)
        leaderboard_entries.append(row)
        classical_full_evals[entry_id] = ev_rep
        v4a = row["views"][FINGER_VIEW_4F].get("joint_6class_acc")
        v2a = row["views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE].get("joint_6class_acc")
        print(
            f"  [WS-D3] {entry_id:32s} | 4F={_fmt_pct(v4a)} | Sim-2F(Idx+Mid)={_fmt_pct(v2a)}",
            flush=True,
        )

    print("[WS-D3] Running 5-fold specimen-grouped CV stability check ...", flush=True)
    five_fold_cv = _run_five_fold_cv(episodes, split_manifest, cache, seed=args.seed)

    classical_payload = {
        "schema": CLASSICAL_REPORT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_status": split_manifest.split_status,
        "split_manifest_id": split_manifest.split_manifest_id,
        "dataset_sha256": fp.sha256,
        "dataset_episode_count": fp.episode_count,
        "dataset_unique_specimens": fp.unique_specimens,
        "entries": classical_entries,
        "five_fold_cv": five_fold_cv,
        "detailed_evaluations": classical_full_evals,
    }
    (out_dir / "classical_baselines_provisional.json").write_text(
        json.dumps(classical_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "classical_baselines_provisional.md").write_text(
        render_classical_baselines_markdown(classical_payload), encoding="utf-8"
    )

    # 5. WS-D4: Mechanical Feature Study & Cross-Operator/Device Generalisation
    print("[WS-D4] Running mechanical feature importance, family ablation & 4F->2F stability ...", flush=True)
    feat_rankings = compute_mechanical_feature_rankings(
        train_episodes=train_eps,
        test_episodes=test_eps,
        cache=cache,
        view=FINGER_VIEW_4F,
        seed=args.seed,
        n_repeats=10,
    )
    meta_audit = audit_group_metadata(episodes)
    print("[WS-D4] Running Leave-One-Device-Out (LODO) & Leave-One-Session-Out (LOSO) ...", flush=True)
    lodo = run_leave_one_group_out_study(
        episodes,
        cache,
        group_field="device_id",
        gen5_model=gen5_model,
        views=(FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE),
        seed=args.seed,
    )
    loso = run_leave_one_group_out_study(
        episodes,
        cache,
        group_field="session_id",
        gen5_model=gen5_model,
        views=(FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE),
        seed=args.seed,
    )
    dev_shift = compute_cross_device_feature_shift(
        episodes, cache, group_field="device_id", view=FINGER_VIEW_4F
    )
    sess_shift = compute_cross_device_feature_shift(
        episodes, cache, group_field="session_id", view=FINGER_VIEW_4F
    )

    feature_study_payload = {
        "schema": "paxini_ws_d4_feature_study_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_status": split_manifest.split_status,
        "split_manifest_id": split_manifest.split_manifest_id,
        "dataset_sha256": fp.sha256,
        "feature_rankings_4f": feat_rankings,
        "group_metadata_audit": meta_audit,
        "leave_one_device_out": lodo,
        "leave_one_session_out": loso,
        "cross_device_feature_shift": dev_shift,
        "cross_session_feature_shift": sess_shift,
    }
    (out_dir / "feature_study_cross_device_provisional.json").write_text(
        json.dumps(feature_study_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "feature_study_cross_device_provisional.md").write_text(
        render_feature_study_markdown(feature_study_payload), encoding="utf-8"
    )

    # 6. Consolidated PROVISIONAL Leaderboard (sorted by 4F joint 6-class accuracy desc)
    leaderboard_entries.sort(
        key=lambda r: (
            r["views"][FINGER_VIEW_4F].get("joint_6class_acc") or -1.0,
            r["views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE].get("joint_6class_acc") or -1.0,
        ),
        reverse=True,
    )
    leaderboard_payload = {
        "schema": LEADERBOARD_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_status": split_manifest.split_status,
        "split_manifest_id": split_manifest.split_manifest_id,
        "hf_dataset": args.hf_dataset,
        "hf_revision": args.revision,
        "dataset_sha256": fp.sha256,
        "episode_count": fp.episode_count,
        "unique_specimens": fp.unique_specimens,
        "gen5_parity_summary": {
            "overall_passed": parity_report["overall_passed"],
            "max_abs_logit_diff": parity_report["float64_reference_parity"]["max_abs_logit_diff"],
            "max_abs_prob_diff": parity_report["float64_reference_parity"]["max_abs_prob_diff"],
            "bn_fold_max_diff": max(
                parity_report["bn_folding_math_parity"]["conv1d_bn_max_abs_diff"],
                parity_report["bn_folding_math_parity"]["linear_bn_max_abs_diff"],
            ),
            "torch_available": parity_report["pytorch_runtime_parity"]["torch_available"],
        },
        "entries": leaderboard_entries,
    }
    (out_dir / "leaderboard_provisional.json").write_text(
        json.dumps(leaderboard_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "leaderboard_provisional.md").write_text(
        render_leaderboard_markdown(leaderboard_payload), encoding="utf-8"
    )

    print(f"[WS-D] Suite complete in {time.perf_counter() - t_start:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
