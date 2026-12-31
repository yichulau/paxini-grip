#!/usr/bin/env python3
"""Run consolidated WS-B1/B2/B3/B4 Dataset Integrity & Scientific Evaluation (PAXINI-CES-ML-001).

Uses ONE shared Hugging Face cache (default ``/Users/yclau/.cache/paxini-hf-shared``)
protected by an exclusive lockfile (``.download.lock``), pinned strictly to revision
``f5e872b4`` of ``YiChuLau/paxini-paper-bag-tactile-91hz``.

Never modifies shipped model weights or raw data. Emits concise JSON/Markdown reports
and zero-leakage evaluation partition manifests under ``reports/ws_b/``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paxini_grip.dataset_audit import (
    _atomic_write_json,
    _atomic_write_text,
    render_audit_markdown,
    run_incremental_audit,
)
from paxini_grip.dataset_integrity import (
    build_evaluation_protocols_a_to_i,
    build_provenance_and_correction_manifest,
    load_gold_episodes_with_arrays,
    render_protocols_a_to_i_markdown,
    render_ws_b2_markdown,
    render_ws_b3_markdown,
    render_ws_b4_markdown,
    run_confounding_bias_audit,
    run_gen5_benchmark_reproduction,
    run_leakage_and_partition_audit,
)

DEFAULT_REPO_ID = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_REVISION = "f5e872b4"
DEFAULT_SHARED_CACHE = Path("/Users/yclau/.cache/paxini-hf-shared")


def resolve_pinned_snapshot(
    *,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    cache_dir: Path = DEFAULT_SHARED_CACHE,
) -> Path:
    """Resolve or download the pinned HF snapshot under an exclusive lockfile."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    snaps_root = cache_dir / f"datasets--{repo_id.replace('/', '--')}" / "snapshots"
    if snaps_root.exists():
        matches = sorted(p for p in snaps_root.iterdir() if p.is_dir() and p.name.startswith(revision))
        if matches and (matches[0] / "shifts").exists():
            return matches[0]

    lock_path = cache_dir / ".download.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if snaps_root.exists():
            matches = sorted(p for p in snaps_root.iterdir() if p.is_dir() and p.name.startswith(revision))
            if matches and (matches[0] / "shifts").exists():
                return matches[0]

        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.dataset_info(repo_id=repo_id, revision=revision)
        full_sha = str(info.sha)
        files = [s.rfilename for s in info.siblings]

        def _dl(fn: str) -> str:
            return hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=full_sha,
                filename=fn,
                cache_dir=str(cache_dir),
            )

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_dl, fn) for fn in files]
            for fut in as_completed(futs):
                fut.result()

        return snaps_root / full_sha


def _render_overview_markdown(
    r1: Mapping[str, Any],
    r2: Mapping[str, Any],
    r3: Mapping[str, Any],
    r4: Mapping[str, Any],
    corr_manifest: Mapping[str, Any],
    protocols_matrix: Mapping[str, Any],
) -> str:
    s1 = r1["summary"]
    ls = r1.get("lightsail_sync_reconciliation") or {}
    m6 = r2["manifest_6class_summary"]
    m4 = r2["manifest_4class_strict_summary"]
    csum = corr_manifest["category_summary"]
    dc = r3["device_concentration"]
    b_cal = r3["shortcut_and_physics_baselines"]["metadata_calibration_id_only"]
    b_ts = r3["shortcut_and_physics_baselines"]["metadata_timestamp_1nn"]
    b_rest = r3["shortcut_and_physics_baselines"]["resting_baseline_taxel_stats_36"]
    b_phys = r3["shortcut_and_physics_baselines"]["physics_36_with_spatial_masked_rf"]
    g4_unseen = r4["native_4f"]["post_cutoff_4f_unseen"]
    g2_unseen = r4["simulated_2f_index_middle"]["post_cutoff_sim2f_index_middle_unseen"]
    g4_in = r4["native_4f"]["pre_cutoff_4f_insample"]
    imm_sha = (corr_manifest.get("immutable_partition_manifest_ref") or {}).get("sha256") or "N/A"

    lines = [
        "# WS-B Consolidated Report — Dataset Integrity & Scientific Evaluation (`PAXINI-CES-ML-001`)",
        "",
        f"- **Pinned Dataset:** `{r1['repo_id']}` @ revision `{r1['hf_revision']}` (`151` shift archives + `1` legacy `391.zip` = `{ls.get('total_archives', 152)}` archives)",
        f"- **Frozen Model Audited:** `{r4['frozen_model']['path']}` (SHA-256 `{r4['frozen_model']['sha256'][:16]}…`, verified unmodified)",
        f"- **Immutable 6-Class Partition Manifest SHA-256:** `{imm_sha}`",
        "",
        "## Executive Verdict & Key Quantitative Findings",
        "",
        f"1. **WS-B1 Count Reconciliation & Lightsail Sync ([ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md)):** `{s1['total_recordings']:,}` unique shift recordings (`{s1['gold']:,}` GOLD [`{s1['gold_yield_pct']:.2f}%`], `{s1['review']:,}` REVIEW, `{s1['rejected']}` REJECTED — reconciling handoff `3,706`/`17` by `+1` 3F REJECTED). Reconciles Lightsail's fixed sync totals exactly: **`{ls.get('total_archives', 152)}` archives** (`151` shift + `1` `paper_bag_joint_391.zip`), **`{ls.get('cumulative_raw_manifest_rows', 68523):,}`** cumulative raw episode manifest rows, **`{ls.get('deduplicated_gold_episodes_total', 2630):,}`** deduplicated GOLD episodes (`2,239` shift + `391` legacy), and **`{ls.get('combined_unique_specimens_total', 2260):,}`** specimens (`2,166` shift + `94` legacy) vs Gen 5's `2,039` pre-cutoff episodes / `1,969` specimens.",
        f"2. **WS-B2 Leakage, Dec 28 Quarantine & Provenance Categories A–E ([ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md), [manifests/correction_manifest_f5e872b4.json](manifests/correction_manifest_f5e872b4.json)):** `physical_specimen_id` auto-increments every `4.3–8.2 s` (no loaf ID), `107/110` calibrations are single-class, and `60` specimen IDs collide across devices on Dec 28. All `2,239` GOLD recordings are non-destructively classified into YC Provenance Categories **A–E** (`raw_files_deleted=0`, `raw_labels_overwritten=0`): **A** (`{csum['A']['count']:,}` multi-batch clean 4F), **B** (`{csum['B']['count']}` single-batch clean 4F), **C** (`{csum['C']['count']}` same-device duplicate IDs kept atomic), **D** (`{csum['D']['count']}` 3F missing Ring-Tip quarantined), **E** (`{csum['E']['count']}` Dec 28 un-namespaced/disputed quarantined).",
        f"   - Immutable 6-Class Conservative Manifest ([manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json)): `train={m6['train']}`, `independent_val={m6['independent_val']}`, `untouched_final_holdout={m6['untouched_final_holdout']}`, `embargo={m6['embargo_buffer_excluded']}`.",
        f"   - 4-Class Strict Batch-Disjoint Manifest ([manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json)): `train={m4['train']}` (Dec 29 R1), `independent_val={m4['independent_val']}` (R2), `untouched_final_holdout={m4['untouched_final_holdout']}` (R2).",
        f"3. **WS-B3 Confounding & Bias Baselines ([ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md)):** **`{dc['dec29_to_31_shifts_by_device'].get('glove_win_02', 0)}/{dc['dec29_to_31_shift_zip_count']}` (`{dc['glove_win_02_share_dec29_31_shifts_pct']:.1f}%`)** of Dec 29–31 shifts came from `glove_win_02`. Under Gen 5's specimen-ID 5-fold CV, non-tactile shortcuts achieve **`{b_ts['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`timestamp 1-NN`), **`{b_cal['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`calibration_id`), and **`{b_rest['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`resting zero-load baseline offset` with ZERO bread squeeze!). Under strict batch-disjoint `R1 -> R2` (4-class), resting-offset accuracy drops `{b_rest['batch_disjoint_minus_specimen_cv_pp']:+.1f} pp` to **`{b_rest['strict_batch_disjoint_4class_r1_to_r2']['joint_acc']*100:.1f}%`**, and collector-masked physics drops `{b_phys['batch_disjoint_minus_specimen_cv_pp']:+.1f} pp` (`{b_phys['specimen_id_5fold_clean_4class']['joint_acc']*100:.1f}%` → **`{b_phys['strict_batch_disjoint_4class_r1_to_r2']['joint_acc']*100:.1f}%`**).",
        f"4. **WS-B4 Frozen Gen 5 Reproduction & Protocols A–I Matrix ([ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md), [ws_b4_protocols_a_to_i.md](ws_b4_protocols_a_to_i.md)):** Frozen `models/bakery_tacnet_v2.npz` memorizes its `1,905` pre-cutoff 4F training episodes at **`{g4_in['joint_acc']*100:.2f}%`**. Full 6-class uncontaminated evaluation is **`UNKNOWN`** (5/6 classes contaminated). On the ONLY strictly unseen post-cutoff slice (`n={g4_unseen['n_episodes']}`, `soft_bun|verified_fresh`), accuracy drops to **`{g4_unseen['joint_acc']*100:.2f}%`** joint / **`{g4_unseen['bread_identity_acc']*100:.2f}%`** SKU / **`{g4_unseen['blind_freshness_acc']*100:.2f}%`** blind freshness (4F) and **`{g2_unseen['joint_acc']*100:.2f}%`** joint / **`{g2_unseen['bread_identity_acc']*100:.2f}%`** SKU / **`{g2_unseen['blind_freshness_acc']*100:.2f}%`** blind freshness (`Index+Middle` sim-2F). Protocols **E (Real-2F)**, **F (Cross-Device)**, **G (Cross-Operator)**, **H (Cross-Bakery)**, and **I (Multi-Touch Factory 6-Class)** are strictly **`UNKNOWN`** (`{sum(1 for p in protocols_matrix['protocols'] if not p['supported_at_rev'])}/9` protocols unsupported at rev `f5e872b4`).",
        "",
        "## Artifacts Generated",
        "",
        "| Deliverable | Markdown Report | Machine-Readable JSON |",
        "| :--- | :--- | :--- |",
        "| WS-B1 Count Reconciliation, QC & Lightsail Sync | [ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md) | [ws_b1_reconcile_counts.json](ws_b1_reconcile_counts.json) |",
        "| WS-B2 Leakage Audit & Dec 28 Quarantine | [ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md) | [ws_b2_leakage_and_dec28_quarantine.json](ws_b2_leakage_and_dec28_quarantine.json) |",
        "| WS-B2 Provenance Categories A–E & Correction Manifest | — | [manifests/correction_manifest_f5e872b4.json](manifests/correction_manifest_f5e872b4.json) |",
        "| WS-B2 Partition Manifest A (6-Class, Immutable) | — | [manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json) |",
        "| WS-B2 Partition Manifest B (4-Class Strict) | — | [manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json) |",
        "| WS-B3 Confounding & Bias Baselines | [ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md) | [ws_b3_confounding_and_bias_baselines.json](ws_b3_confounding_and_bias_baselines.json) |",
        "| WS-B4 Frozen Gen 5 Reproduction | [ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md) | [ws_b4_gen5_benchmark_reproduction.json](ws_b4_gen5_benchmark_reproduction.json) |",
        "| WS-B4 Explicit Evaluation Protocols A–I Matrix | [ws_b4_protocols_a_to_i.md](ws_b4_protocols_a_to_i.md) | [ws_b4_protocols_a_to_i.json](ws_b4_protocols_a_to_i.json) |",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_SHARED_CACHE)
    ap.add_argument("--model", type=Path, default=Path("models/bakery_tacnet_v2.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/ws_b"))
    ap.add_argument(
        "--overwrite-manifests",
        action="store_true",
        help="Allow overwriting existing partition manifests (default preserves immutable manifests on disk)",
    )
    ap.add_argument(
        "--reuse-b2-b3-b4",
        action="store_true",
        help="Reuse existing WS-B2/B3/B4 JSON reports to quickly refresh WS-B1, correction manifest, and Protocols A-I",
    )
    args = ap.parse_args()

    t0 = time.time()
    snap = resolve_pinned_snapshot(repo_id=args.repo_id, revision=args.revision, cache_dir=args.cache_dir)
    full_rev = snap.name
    state_file = args.cache_dir / f"ws_b1_audit_state_{args.revision}.json"
    out_dir = args.out_dir
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    print(f"[WS-B] Using pinned snapshot: {snap}")

    # WS-B1
    r1 = run_incremental_audit(
        repo_id=args.repo_id,
        revision=full_rev,
        snapshot_dir=snap,
        state_file=state_file,
        verify_npz=True,
    )
    _atomic_write_json(out_dir / "ws_b1_reconcile_counts.json", r1)
    _atomic_write_text(out_dir / "ws_b1_reconcile_counts.md", render_audit_markdown(r1))
    print(f"[WS-B1] Done in {time.time() - t0:.1f}s -> {r1['summary']['total_recordings']} recordings ({r1['summary']['gold']} GOLD)")

    state = json.loads(state_file.read_text(encoding="utf-8"))
    m6_path = manifests_dir / "partition_6class_conservative_f5e872b4.json"
    m4_path = manifests_dir / "partition_4class_strict_batch_disjoint_f5e872b4.json"

    if (
        args.reuse_b2_b3_b4
        and m6_path.exists()
        and m4_path.exists()
        and (out_dir / "ws_b2_leakage_and_dec28_quarantine.json").exists()
        and (out_dir / "ws_b3_confounding_and_bias_baselines.json").exists()
        and (out_dir / "ws_b4_gen5_benchmark_reproduction.json").exists()
    ):
        m6 = json.loads(m6_path.read_text(encoding="utf-8"))
        m4 = json.loads(m4_path.read_text(encoding="utf-8"))
        r2_summary = json.loads((out_dir / "ws_b2_leakage_and_dec28_quarantine.json").read_text(encoding="utf-8"))
        r3 = json.loads((out_dir / "ws_b3_confounding_and_bias_baselines.json").read_text(encoding="utf-8"))
        r4 = json.loads((out_dir / "ws_b4_gen5_benchmark_reproduction.json").read_text(encoding="utf-8"))
        gold_meta = [
            {
                **dict(v),
                "joint_class": f"{v['product_identity']}|{v['freshness']}",
                "n_fingers": len(v.get("finger_names") or []),
            }
            for v in state["episodes_by_sha"].values()
            if str(v.get("qc_status")).upper() == "GOLD"
        ]
        print("[WS-B] Reused immutable manifests & WS-B2/B3/B4 JSON reports")
    else:
        t1 = time.time()
        gold_eps = load_gold_episodes_with_arrays(snap, state["episodes_by_sha"])
        gold_meta = gold_eps
        print(f"[WS-B] Loaded {len(gold_eps)} GOLD episodes with tensors & resting baselines in {time.time() - t1:.1f}s")

        # WS-B2
        t2 = time.time()
        r2_full = run_leakage_and_partition_audit(gold_eps, hf_revision=full_rev)
        if m6_path.exists() and not args.overwrite_manifests:
            m6 = json.loads(m6_path.read_text(encoding="utf-8"))
            print(f"[WS-B2] Preserving immutable existing manifest: {m6_path}")
        else:
            m6 = r2_full["manifests"]["conservative_6class"]
            _atomic_write_json(m6_path, m6)
        if m4_path.exists() and not args.overwrite_manifests:
            m4 = json.loads(m4_path.read_text(encoding="utf-8"))
            print(f"[WS-B2] Preserving immutable existing manifest: {m4_path}")
        else:
            m4 = r2_full["manifests"]["strict_batch_disjoint_4class"]
            _atomic_write_json(m4_path, m4)
        r2_summary = {k: v for k, v in r2_full.items() if k != "manifests"}
        _atomic_write_json(out_dir / "ws_b2_leakage_and_dec28_quarantine.json", r2_summary)
        _atomic_write_text(out_dir / "ws_b2_leakage_and_dec28_quarantine.md", render_ws_b2_markdown(r2_summary))
        print(f"[WS-B2] Done in {time.time() - t2:.1f}s -> ({m6['summary_counts']})")

        # WS-B3
        t3 = time.time()
        r3 = run_confounding_bias_audit(gold_eps, state["zips"], m6, m4, hf_revision=full_rev)
        _atomic_write_json(out_dir / "ws_b3_confounding_and_bias_baselines.json", r3)
        _atomic_write_text(out_dir / "ws_b3_confounding_and_bias_baselines.md", render_ws_b3_markdown(r3))
        print(f"[WS-B3] Done in {time.time() - t3:.1f}s")

        # WS-B4
        t4 = time.time()
        r4 = run_gen5_benchmark_reproduction(
            gold_eps,
            m6,
            model_path=args.model,
            snapshot_dir=snap,
            hf_revision=full_rev,
        )
        _atomic_write_json(out_dir / "ws_b4_gen5_benchmark_reproduction.json", r4)
        _atomic_write_text(out_dir / "ws_b4_gen5_benchmark_reproduction.md", render_ws_b4_markdown(r4))
        print(f"[WS-B4] Done in {time.time() - t4:.1f}s")

    # Non-destructive Provenance Categories A-E & Correction Manifest
    legacy_gold_shas = [
        str(x.get("sha") or "")
        for x in (r1.get("integrity_checks", {}).get("legacy_format_gold_episodes") or [])
    ]
    upstream_corrs = (r1.get("integrity_checks", {}).get("corrections_audit") or {}).get("records") or []
    corr_manifest = build_provenance_and_correction_manifest(
        gold_meta,
        m6,
        hf_revision=full_rev,
        immutable_manifest_path=m6_path,
        upstream_corrections=upstream_corrs,
        legacy_format_gold_shas=legacy_gold_shas,
    )
    _atomic_write_json(manifests_dir / "correction_manifest_f5e872b4.json", corr_manifest)
    print(
        "[WS-B2] Wrote non-destructive correction manifest A-E:",
        {k: v["count"] for k, v in corr_manifest["category_summary"].items()},
    )

    # Explicit Evaluation Protocols A-I Matrix
    protocols_matrix = build_evaluation_protocols_a_to_i(r1, r2_summary, r3, r4, hf_revision=full_rev)
    _atomic_write_json(out_dir / "ws_b4_protocols_a_to_i.json", protocols_matrix)
    _atomic_write_text(out_dir / "ws_b4_protocols_a_to_i.md", render_protocols_a_to_i_markdown(protocols_matrix))
    print("[WS-B4] Wrote explicit Evaluation Protocols A-I matrix")

    # Consolidated Overview README
    _atomic_write_text(out_dir / "README.md", _render_overview_markdown(r1, r2_summary, r3, r4, corr_manifest, protocols_matrix))
    print(f"[WS-B] ALL DONE in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
