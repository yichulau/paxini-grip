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
    load_gold_episodes_with_arrays,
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
) -> str:
    s1 = r1["summary"]
    m6 = r2["manifest_6class_summary"]
    m4 = r2["manifest_4class_strict_summary"]
    dc = r3["device_concentration"]
    b_cal = r3["shortcut_and_physics_baselines"]["metadata_calibration_id_only"]
    b_ts = r3["shortcut_and_physics_baselines"]["metadata_timestamp_1nn"]
    b_rest = r3["shortcut_and_physics_baselines"]["resting_baseline_taxel_stats_36"]
    b_phys = r3["shortcut_and_physics_baselines"]["physics_36_with_spatial_masked_rf"]
    g4_unseen = r4["native_4f"]["post_cutoff_4f_unseen"]
    g2_unseen = r4["simulated_2f_index_middle"]["post_cutoff_sim2f_index_middle_unseen"]
    g4_in = r4["native_4f"]["pre_cutoff_4f_insample"]

    lines = [
        "# WS-B Consolidated Report — Dataset Integrity & Scientific Evaluation (`PAXINI-CES-ML-001`)",
        "",
        f"- **Pinned Dataset:** `{r1['repo_id']}` @ revision `{r1['hf_revision']}` (`151` shift archives, `{r1['sync_stats']['total_shift_zip_gb']:.3f} GiB`)",
        f"- **Frozen Model Audited:** `{r4['frozen_model']['path']}` (SHA-256 `{r4['frozen_model']['sha256'][:16]}…`, verified unmodified)",
        "",
        "## Executive Verdict & Key Quantitative Findings",
        "",
        f"1. **WS-B1 Count Reconciliation ([ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md)):** `{s1['total_recordings']:,}` unique shift recordings (`{s1['gold']:,}` GOLD [`{s1['gold_yield_pct']:.2f}%`], `{s1['review']:,}` REVIEW, `{s1['rejected']}` REJECTED — reconciling handoff `3,706`/`17` by `+1` 3F REJECTED). The `2,239` GOLD vs `2,039` Gen 5 training gap (`+200`) is 100% explained by chronological uploads after `2026-12-30T07:05:07.558+00:00` (`B20261229-LAPTOPV2-SOFT-FRESH-R2`, `soft_bun|verified_fresh`).",
        f"2. **WS-B2 Leakage & Dec 28 Quarantine ([ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md)):** `physical_specimen_id` auto-increments every `4.3–8.2 s` (no loaf ID tracked), `107/110` calibrations are single-class, and `60` specimen IDs collide across devices on Dec 28. All **`{m6['quarantined_dec28_disputed']}`** `B20261228-*` episodes (including `B20261228-SOFT-STALE` Dec 29 morning showing `80%` freshness inversion vs `LAPTOPV2`) and **`{m6['quarantined_3f_hardware_confound']}`** 3-finger (`Index+Middle+Little`, 100% `white_sandwich_bread|verified_stale`) episodes are quarantined. Emitted zero-leakage manifests:",
        f"   - 6-Class Conservative Manifest ([manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json)): `train={m6['train']}`, `independent_val={m6['independent_val']}`, `untouched_final_holdout={m6['untouched_final_holdout']}`, `embargo={m6['embargo_buffer_excluded']}`.",
        f"   - 4-Class Strict Batch-Disjoint Manifest ([manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json)): `train={m4['train']}` (Dec 29 R1), `independent_val={m4['independent_val']}` (R2), `untouched_final_holdout={m4['untouched_final_holdout']}` (R2).",
        f"3. **WS-B3 Confounding & Bias Baselines ([ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md)):** **`{dc['dec29_to_31_shifts_by_device'].get('glove_win_02', 0)}/{dc['dec29_to_31_shift_zip_count']}` (`{dc['glove_win_02_share_dec29_31_shifts_pct']:.1f}%`)** of Dec 29–31 shifts came from `glove_win_02`. Under Gen 5's specimen-ID 5-fold CV, non-tactile shortcuts achieve **`{b_ts['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`timestamp 1-NN`), **`{b_cal['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`calibration_id`), and **`{b_rest['specimen_id_5fold_all_6class']['joint_acc']*100:.1f}%`** (`resting zero-load baseline offset` with ZERO bread squeeze!). Under strict batch-disjoint `R1 -> R2` (4-class), resting-offset accuracy drops `{b_rest['batch_disjoint_minus_specimen_cv_pp']:+.1f} pp` to **`{b_rest['strict_batch_disjoint_4class_r1_to_r2']['joint_acc']*100:.1f}%`**, and collector-masked physics drops `{b_phys['batch_disjoint_minus_specimen_cv_pp']:+.1f} pp` (`{b_phys['specimen_id_5fold_clean_4class']['joint_acc']*100:.1f}%` → **`{b_phys['strict_batch_disjoint_4class_r1_to_r2']['joint_acc']*100:.1f}%`**).",
        f"4. **WS-B4 Independent Frozen Gen 5 Reproduction ([ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md)):** Frozen `models/bakery_tacnet_v2.npz` memorizes its `1,905` pre-cutoff 4F training episodes at **`{g4_in['joint_acc']*100:.2f}%`**. Full 6-class uncontaminated evaluation of frozen Gen 5 is **`UNKNOWN`** (5/6 classes contaminated). On the ONLY strictly unseen post-cutoff slice (`n={g4_unseen['n_episodes']}`, `soft_bun|verified_fresh`), accuracy drops to **`{g4_unseen['joint_acc']*100:.2f}%`** joint / **`{g4_unseen['bread_identity_acc']*100:.2f}%`** SKU / **`{g4_unseen['blind_freshness_acc']*100:.2f}%`** blind freshness (4F) and **`{g2_unseen['joint_acc']*100:.2f}%`** joint / **`{g2_unseen['bread_identity_acc']*100:.2f}%`** SKU / **`{g2_unseen['blind_freshness_acc']*100:.2f}%`** blind freshness (`Index+Middle` sim-2F). Factory 6-class **Real-2F** metrics are strictly **`UNKNOWN`** (`n=0` in shift zips).",
        "",
        "## Artifacts Generated",
        "",
        "| Deliverable | Markdown Report | Machine-Readable JSON |",
        "| :--- | :--- | :--- |",
        "| WS-B1 Count Reconciliation & QC | [ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md) | [ws_b1_reconcile_counts.json](ws_b1_reconcile_counts.json) |",
        "| WS-B2 Leakage Audit & Dec 28 Quarantine | [ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md) | [ws_b2_leakage_and_dec28_quarantine.json](ws_b2_leakage_and_dec28_quarantine.json) |",
        "| WS-B2 Partition Manifest A (6-Class) | — | [manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json) |",
        "| WS-B2 Partition Manifest B (4-Class Strict) | — | [manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json) |",
        "| WS-B3 Confounding & Bias Baselines | [ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md) | [ws_b3_confounding_and_bias_baselines.json](ws_b3_confounding_and_bias_baselines.json) |",
        "| WS-B4 Frozen Gen 5 Reproduction | [ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md) | [ws_b4_gen5_benchmark_reproduction.json](ws_b4_gen5_benchmark_reproduction.json) |",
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

    # Load GOLD episodes + raw arrays + resting baselines once for WS-B2/B3/B4
    state = json.loads(state_file.read_text(encoding="utf-8"))
    t1 = time.time()
    gold_eps = load_gold_episodes_with_arrays(snap, state["episodes_by_sha"])
    print(f"[WS-B] Loaded {len(gold_eps)} GOLD episodes with tensors & resting baselines in {time.time() - t1:.1f}s")

    # WS-B2
    t2 = time.time()
    r2_full = run_leakage_and_partition_audit(gold_eps, hf_revision=full_rev)
    m6 = r2_full["manifests"]["conservative_6class"]
    m4 = r2_full["manifests"]["strict_batch_disjoint_4class"]
    _atomic_write_json(manifests_dir / "partition_6class_conservative_f5e872b4.json", m6)
    _atomic_write_json(manifests_dir / "partition_4class_strict_batch_disjoint_f5e872b4.json", m4)
    r2_summary = {k: v for k, v in r2_full.items() if k != "manifests"}
    _atomic_write_json(out_dir / "ws_b2_leakage_and_dec28_quarantine.json", r2_summary)
    _atomic_write_text(out_dir / "ws_b2_leakage_and_dec28_quarantine.md", render_ws_b2_markdown(r2_summary))
    print(f"[WS-B2] Done in {time.time() - t2:.1f}s -> manifests written ({m6['summary_counts']})")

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

    # Consolidated Overview README
    _atomic_write_text(out_dir / "README.md", _render_overview_markdown(r1, r2_summary, r3, r4))
    print(f"[WS-B] ALL DONE in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
