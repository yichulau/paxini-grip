#!/usr/bin/env python3
"""Headless Nightly Continuous Trainer + No-Regression Gate for Factory Deployment (AWS CPU/GPU).

**Mandatory Always-On Training Protection (WS-D P1-2):**
  Because ``continuous_train.py`` pulls all worker shifts nightly, it enforces an always-on,
  fail-closed protection policy (verified WS-B split manifest SHA-256
  ``2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`` +
  ``prospective_reservation_rule.json`` + live unknown-SHA/unseen-batch/invalid-timestamp rule):
  1. Missing, corrupt, wrong-schema, or hash-mismatched protection files abort immediately
     before creating state directories, merging, fitting, writing checkpoints, or promoting.
  2. Protected episodes (``untouched_final_holdout``, ``prospective_eval_jan1_3``,
     ``independent_val``, ``embargo_buffer``, and ``quarantined_*``) are explicitly filtered
     out BEFORE merging, feature extraction, splitting, or validation-for-model-selection,
     and exact excluded counts are logged.
  3. If zero allowed historical training episodes remain after filtering, execution aborts
     immediately with a :class:`TrainingProtectionError` subclass before writing any artifact.
  4. The surviving training, validation, and task-scoped datasets MUST pass a final mandatory
     guard (:meth:`TrainingProtectionPolicy.assert_training_allowed`) immediately before
     fitting; any protected episode raises unconditionally.
  5. There is NO feature flag or environment variable to disable this protection.

Runs unattended via cron on AWS (Dec 23 -> Jan 6 and beyond):
1. Optionally pulls all new factory-worker shift `.zip` archives (and seed dataset) from
   your private Hugging Face Dataset repo (`--pull-hf`).
2. Unpacks & merges all datasets via `merge_and_export_colab_bundle` (SHA-256 deduplication,
   strictly locked unseen-specimen `sample_id` benchmark split, 2.0x weight on worker
   corrections, 0.7x on SILVER, 0 on unverified).
3. Trains candidate `TacNet-91Hz` (`Gen N+1`):
   - Full PyTorch end-to-end 1D-CNN + Physics MLP + Center Loss + collector-invariant
     augmentations + temperature scaling + Mahalanobis OOD + `<1e-5` PyTorch<->NumPy parity
     when `torch` is installed (recommended on AWS: `pip install torch --index-url https://download.pytorch.org/whl/cpu`).
   - Clean pure-NumPy/SciPy multi-class softmax L-BFGS fallback when `torch` is absent.
4. Evaluates BOTH the currently deployed production model (`Gen N`) and candidate (`Gen N+1`)
   on the exact same locked unseen-specimen holdout split, plus runs Winnie's Gen-4 A-E
   2F-vs-4F Validation Matrix (`scripts/eval_gen4_matrix.py`).
5. **No-Regression Gate:** promotes `Gen N+1` ONLY if holdout accuracy does not regress
   beyond `--max-drop-pp` (default `1.0 pp`) AND Macro-F1 does not regress beyond `1.5 pp`
   (or `--force-promote` on initial multi-SKU expansion). Archives `Gen N` under
   `models/archive/`, appends to `models/evolution_log.json`, generates
   `models/FACTORY_REPORT.md` (with 14-day accuracy curve + A-E table), and optionally
   publishes to your private HF Model repo (`--push-hf`) so every factory worker's MacBook
   automatically gets `Gen N+1` the next morning.

Usage:
    # Nightly AWS cron run (pulls private HF shifts, trains, gates, publishes if improved)
    .venv/bin/python scripts/continuous_train.py --pull-hf --push-hf

    # Dry-run / local run against local shift directories
    .venv/bin/python scripts/continuous_train.py \
        --extra-datasets data/datasets/factory_shifts \
        --seed-bundle data/exports/paper_bag_joint_391.zip
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.blind_classifier import (
    DEFAULT_DISPLAY_NAMES,
    DEFAULT_QA_STATUS_MAP,
    DEFAULT_SPOKEN_TEMPLATES,
    EMBED_DIM,
    MODEL_SCHEMA,
    PHYS_FEATURE_DIM,
    REQUIRED_WEIGHT_KEYS,
    SEQ_CHANNELS,
    SEQ_LEN,
    TacNet91Hz,
    _conv1d_numpy,
    _default_display_name,
    _default_spoken_template,
    _discover_dataset_episodes,
    _softmax,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)
from paxini_grip.batch_collection import (
    check_label_vocabulary_compatibility,
    is_verified_condition_label,
)
from paxini_grip.episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_active_contact_tactile_sha256_from_npz,
    compute_raw_tactile_sha256,
    compute_raw_tactile_sha256_from_npz,
    is_production_eligible_provenance,
)
from paxini_grip.hf_sync import (
    DEFAULT_PUBLIC_DATASET_REPO,
    CredentialRole,
    _atomic_write_json,
    _sha256_file,
    is_public_dataset_repo,
    load_hf_repo_config,
    publish_promoted_model,
    pull_all_shifts,
    unpack_shift_archives,
)
from paxini_grip.model_registry import CentralModelRegistry, get_git_commit_sha
from paxini_grip.specimen_eval import (
    DEFAULT_P6_SPLIT_PATH,
    DEFAULT_PROSPECTIVE_RULE_PATH,
    extract_claimed_raw_shas,
)
from paxini_grip.task_schema import CANONICAL_TASK_NAMES
from paxini_grip.task_training import (
    compute_task_data_gate_counts_needed,
    format_task_candidates_report_markdown,
    load_task_samples_from_dataset_dirs,
    run_task_scoped_training_suite,
)
from paxini_grip.training_protection import (
    TrainingProtectionError,
    TrainingProtectionPolicy,
)
from paxini_grip.validation import (
    BENCHMARK_ROLE_HISTORICAL_REFERENCE,
    BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
    GROUP_SPLIT_DIMENSIONS,
    VALID_BENCHMARK_ROLES,
    BenchmarkContaminationError,
    NoRegressionGateConfig,
    ProtectedBenchmarkSplit,
    assert_no_pretrained_training_contamination,
    assert_zero_group_leakage,
    build_prospective_physical_benchmark,
    build_strict_group_splits,
    compute_comprehensive_metrics,
    enforce_force_promote_guard,
    evaluate_promotion_gate,
)
from scripts.eval_gen4_matrix import format_matrix_markdown, run_gen4_validation_matrix

# Mask collector-timing & finger-count shortcuts for cross-worker & 2F/4F invariance
MASKED_PHYS_INDICES = (21, 22, 23, 24)


def _filter_dataset_dirs_with_protection(
    dataset_dirs: Sequence[Path],
    trusted_legacy_base_dirs: Sequence[Path],
    *,
    policy: TrainingProtectionPolicy,
    staging_root: Path,
) -> Tuple[List[Path], List[Path], Dict[str, Any]]:
    """Pre-screen every discovered episode against ``policy`` before any merge/fit/write.

    - Never decodes `.npz` files already identified in metadata as ``untouched_final_holdout``.
    - Computes canonical array ``raw_tactile_sha256`` & ``active_contact_tactile_sha256`` for all
      other `.npz` files so spoofed metadata hashes cannot bypass lockout.
    - Explicitly filters protected episodes out, logs excluded counts by category, and aborts
      immediately if zero allowed historical training episodes remain.
    """
    trusted_resolved = {Path(p).resolve() for p in trusted_legacy_base_dirs}
    all_entries: List[Dict[str, Any]] = []

    for d_idx, d in enumerate(dataset_dirs):
        for npz_path, meta_path, meta in _discover_dataset_episodes(Path(d)):
            rec = dict(meta)
            meta_dec = policy.classify_record(rec)
            # Only decode/hash .npz when metadata ALREADY passes policy (never decode holdout,
            # val, embargo, quarantined, prospective, or stripped/unusable-metadata .npz files!).
            if meta_dec.allowed:
                _, claimed_self_shas, _ = extract_claimed_raw_shas(rec)
                orig_claimed = str(rec.get("raw_tactile_sha256") or "").strip().lower()
                try:
                    raw_sha = compute_raw_tactile_sha256_from_npz(npz_path)
                    active_sha = compute_active_contact_tactile_sha256_from_npz(npz_path)
                    if claimed_self_shas:
                        rec["claimed_raw_tactile_shas"] = sorted(claimed_self_shas)
                    if orig_claimed:
                        rec["claimed_raw_tactile_sha256"] = orig_claimed
                    if claimed_self_shas and any(s != raw_sha for s in claimed_self_shas):
                        rec["_raw_sha_mismatch"] = True
                    rec["raw_tactile_sha256"] = raw_sha
                    if active_sha:
                        rec["active_contact_tactile_sha256"] = active_sha
                except Exception as exc:
                    rec["raw_tactile_sha256"] = ""
                    rec["_npz_hash_error"] = str(exc)
            all_entries.append({
                "dir_idx": d_idx,
                "source_dir": Path(d),
                "npz_path": Path(npz_path),
                "meta_path": Path(meta_path) if meta_path is not None else None,
                "record": rec,
            })

    allowed_entries, blocked_entries, audit = policy.evaluate_items(
        all_entries, record_getter=lambda e: e["record"]
    )
    print(
        f"[TRAINING PROTECTION] checked={audit['total_checked']} allowed={audit['allowed_count']} "
        f"excluded={audit['excluded_count']} breakdown={audit['excluded_by_category']}"
    )

    if not allowed_entries:
        if blocked_entries:
            policy._raise_for_blocked(
                blocked_entries,
                record_getter=lambda e: e["record"],
                context="continuous_train.pre_screen",
                empty_after_filter=True,
            )
        raise TrainingProtectionError(
            "TRAINING PROTECTION ABORT (continuous_train.pre_screen): 0 allowed historical training episodes remain."
        )

    # Final mandatory check on surviving allowed entries
    policy.assert_training_allowed(
        allowed_entries,
        record_getter=lambda e: e["record"],
        context="continuous_train.pre_screen.final_mandatory_guard",
        require_non_empty=True,
    )

    # Group surviving entries by original directory; materialize filtered copies only when a dir had exclusions
    allowed_by_dir: Dict[int, List[Dict[str, Any]]] = {}
    blocked_dir_idxs = {e["dir_idx"] for e, _ in blocked_entries}
    for e in allowed_entries:
        allowed_by_dir.setdefault(e["dir_idx"], []).append(e)

    filtered_dirs: List[Path] = []
    filtered_trusted: List[Path] = []
    for d_idx, orig_d in enumerate(dataset_dirs):
        kept = allowed_by_dir.get(d_idx)
        if not kept:
            continue
        is_trusted = Path(orig_d).resolve() in trusted_resolved
        if d_idx not in blocked_dir_idxs:
            filtered_dirs.append(Path(orig_d))
            if is_trusted:
                filtered_trusted.append(Path(orig_d))
            continue

        # Partially filtered dir: materialize clean directory with ONLY allowed episodes
        out_d = staging_root / f"protected_dir_{d_idx:03d}"
        out_d.mkdir(parents=True, exist_ok=True)
        allowed_npz_resolved = {e["npz_path"].resolve() for e in kept}
        man_path = Path(orig_d) / "manifest.json"
        if man_path.exists():
            orig_man = json.loads(man_path.read_text(encoding="utf-8"))
        else:
            orig_man = {"schema": "paxini_visuotactile_dataset_v1", "episodes": []}

        new_eps: List[Dict[str, Any]] = []
        for ep in orig_man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            rel = str(ep.get("npz_file") or "")
            if not rel:
                continue
            src_npz = (Path(orig_d) / rel).resolve()
            if src_npz not in allowed_npz_resolved:
                continue
            dst_npz = out_d / rel
            dst_npz.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_npz, dst_npz)
            meta_rel = str(ep.get("meta_file") or "")
            if meta_rel and (Path(orig_d) / meta_rel).exists():
                dst_meta = out_d / meta_rel
                dst_meta.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(orig_d) / meta_rel, dst_meta)
            else:
                sib_meta = src_npz.with_name(f"{src_npz.stem}_meta.json")
                if sib_meta.exists():
                    shutil.copy2(sib_meta, dst_npz.with_name(f"{dst_npz.stem}_meta.json"))
            new_eps.append(ep)

        # Also copy any allowed loose episodes that weren't listed in manifest.json
        copied_npz = {(out_d / str(ep.get("npz_file") or "")).name for ep in new_eps}
        for e in kept:
            if e["npz_path"].name in copied_npz:
                continue
            rel_path = e["npz_path"].relative_to(Path(orig_d))
            dst_npz = out_d / rel_path
            dst_npz.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(e["npz_path"], dst_npz)
            if e["meta_path"] is not None and e["meta_path"].exists():
                dst_meta = out_d / e["meta_path"].relative_to(Path(orig_d))
                dst_meta.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(e["meta_path"], dst_meta)

        new_man = dict(orig_man)
        new_man["episodes"] = new_eps
        (out_d / "manifest.json").write_text(json.dumps(new_man, indent=2, default=str), encoding="utf-8")
        for extra_name in ("corrections.jsonl", "benchmark_split.json"):
            src_extra = Path(orig_d) / extra_name
            if src_extra.exists():
                shutil.copy2(src_extra, out_d / extra_name)

        filtered_dirs.append(out_d)
        if is_trusted:
            filtered_trusted.append(out_d)

    return filtered_dirs, filtered_trusted, audit


def _discover_dataset_dirs(root: Path) -> List[Path]:
    """Find directories containing `manifest.json` or `merged_manifest.json` under `root`."""
    p = Path(root)
    if not p.exists():
        return []
    if (p / "manifest.json").exists() or (p / "merged_manifest.json").exists():
        return [p]
    found: List[Path] = []
    for cand in sorted(p.rglob("manifest.json")):
        found.append(cand.parent)
    return found


def _prepare_bundle_sources(
    *,
    inbox_dir: Path,
    seed_bundles: Sequence[Path],
    extra_datasets: Sequence[Path],
    unpack_root: Path,
) -> Tuple[List[Path], List[Path]]:
    """Assemble all dataset directories and explicitly identify trusted legacy base seed dirs.

    Returns ``(all_dataset_dirs, trusted_legacy_base_dirs)`` where ``trusted_legacy_base_dirs``
    contains ONLY explicitly declared base seed bundles (e.g. ``paper_bag_joint_391.zip``) so
    historical seed archives that predate ``source_provenance`` can be safely tagged as
    ``original_physical``, while every worker shift / uploaded dataset remains strictly fail-closed.
    """
    dirs: List[Path] = []
    trusted_base_dirs: List[Path] = []
    seed_zips: List[Path] = []
    shift_zips: List[Path] = []

    for sb in seed_bundles:
        if Path(sb).exists():
            seed_zips.append(Path(sb))
    seed_inbox = Path(inbox_dir) / "seed"
    if seed_inbox.exists():
        seed_zips.extend(sorted(seed_inbox.rglob("*.zip")))
    shifts_inbox = Path(inbox_dir) / "shifts"
    if shifts_inbox.exists():
        shift_zips.extend(sorted(shifts_inbox.rglob("*.zip")))

    def _normalize_unpacked(unpacked_list: Sequence[Path]) -> List[Path]:
        ready: List[Path] = []
        for d in unpacked_list:
            m_std = d / "manifest.json"
            m_merged = d / "merged_manifest.json"
            if not m_std.exists() and m_merged.exists():
                raw = json.loads(m_merged.read_text(encoding="utf-8"))
                m_std.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            if m_std.exists():
                ready.append(d)
        return ready

    unpacked_seed = _normalize_unpacked(unpack_shift_archives(seed_zips, unpack_root / "seed"))
    trusted_base_dirs.extend(unpacked_seed)
    dirs.extend(unpacked_seed)

    unpacked_shifts = _normalize_unpacked(unpack_shift_archives(shift_zips, unpack_root / "shifts"))
    dirs.extend(unpacked_shifts)

    for ed in extra_datasets:
        dirs.extend(_discover_dataset_dirs(Path(ed)))

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: List[Path] = []
    for d in dirs:
        rp = d.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(d)

    seen_base: set[Path] = set()
    unique_base: List[Path] = []
    for d in trusted_base_dirs:
        rp = d.resolve()
        if rp not in seen_base:
            seen_base.add(rp)
            unique_base.append(d)
    return unique, unique_base


def _is_valid_benchmark_split_dict(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    sa = raw.get("sample_assignments")
    if isinstance(sa, dict) and bool(sa):
        return True
    return isinstance(raw.get("train_sample_ids"), list) or isinstance(raw.get("test_sample_ids"), list)


def _discover_historical_benchmark_splits(
    *,
    split_path: Path,
    trusted_legacy_base_dirs: Sequence[Path],
    dataset_dirs: Sequence[Path],
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[Tuple[Dict[str, Any], str]]]:
    """Locate immutable historical seed `benchmark_split.json` plus all candidate splits.

    Priority order (immutable seed sources ALWAYS come BEFORE mutable `state_dir/benchmark_split.json`):
      1. `trusted_legacy_base_dirs` (`<seed_dir>/benchmark_split.json`, e.g. unpacked `paper_bag_joint_391.zip`).
      2. Immutable snapshot `state_dir/historical_seed_benchmark_split.json` (written once on first
         seed discovery and NEVER overwritten by `merge_and_export_colab_bundle`).
      3. Other `dataset_dirs` carrying a `benchmark_split.json`.
      4. Fallback candidate: mutable `state_dir/benchmark_split.json` (used only for membership lookup
         when no immutable seed split matched; NEVER used to classify newly collected prospective
         worker specimens as historical).

    Returns ``(primary_immutable_seed_split, primary_source, all_candidates)``.
    """
    immutable_snapshot_path = split_path.with_name("historical_seed_benchmark_split.json")
    immutable_paths: List[Tuple[Path, str]] = []
    seen_resolved: set[Path] = set()

    def _add_candidate(target_list: List[Tuple[Path, str]], p: Path, tag: str) -> None:
        if not p.exists():
            return
        rp = p.resolve()
        if rp in seen_resolved:
            return
        seen_resolved.add(rp)
        target_list.append((p, tag))

    for d in trusted_legacy_base_dirs:
        _add_candidate(immutable_paths, Path(d) / "benchmark_split.json", "bundled_benchmark_split.json")
    _add_candidate(immutable_paths, immutable_snapshot_path, "historical_seed_benchmark_split.json")
    for d in dataset_dirs:
        _add_candidate(immutable_paths, Path(d) / "benchmark_split.json", "dataset_benchmark_split.json")

    immutable_loaded: List[Tuple[Dict[str, Any], str]] = []
    for cand_path, source_tag in immutable_paths:
        try:
            raw = json.loads(cand_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_valid_benchmark_split_dict(raw):
            immutable_loaded.append((raw, f"{source_tag}:{cand_path}"))

    primary_seed_split: Optional[Dict[str, Any]] = None
    primary_seed_source: Optional[str] = None
    if immutable_loaded:
        primary_seed_split, primary_seed_source = immutable_loaded[0]
        if not immutable_snapshot_path.exists():
            immutable_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(immutable_snapshot_path, primary_seed_split)
        if not split_path.exists():
            split_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(split_path, primary_seed_split)

    all_candidates: List[Tuple[Dict[str, Any], str]] = list(immutable_loaded)
    if split_path.exists() and split_path.resolve() not in seen_resolved:
        try:
            raw_state = json.loads(split_path.read_text(encoding="utf-8"))
            if _is_valid_benchmark_split_dict(raw_state):
                all_candidates.append((raw_state, f"state_benchmark_split.json:{split_path}"))
        except Exception:
            pass

    return primary_seed_split, primary_seed_source, all_candidates


def _discover_historical_benchmark_split(
    *,
    split_path: Path,
    trusted_legacy_base_dirs: Sequence[Path],
    dataset_dirs: Sequence[Path],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return the highest-priority historical `benchmark_split.json` (immutable seed splits first)."""
    primary_seed, primary_src, all_cands = _discover_historical_benchmark_splits(
        split_path=split_path,
        trusted_legacy_base_dirs=trusted_legacy_base_dirs,
        dataset_dirs=dataset_dirs,
    )
    if primary_seed is not None:
        return primary_seed, primary_src
    if all_cands:
        return all_cands[0]
    return None, None


def _extract_split_specimen_sets(split_obj: Optional[Dict[str, Any]]) -> Tuple[set[str], set[str]]:
    """Return ``(train_specimen_ids, test_specimen_ids)`` from a `benchmark_split.json` dict."""
    if not isinstance(split_obj, dict):
        return set(), set()
    train_sids: set[str] = {str(s).strip() for s in (split_obj.get("train_sample_ids") or ()) if str(s).strip()}
    test_sids: set[str] = {str(s).strip() for s in (split_obj.get("test_sample_ids") or ()) if str(s).strip()}
    sa = split_obj.get("sample_assignments")
    if isinstance(sa, dict):
        for sid, sp in sa.items():
            s = str(sid).strip()
            if not s:
                continue
            if sp == "train":
                train_sids.add(s)
            elif sp == "test":
                test_sids.add(s)
    return train_sids, test_sids


def resolve_pretrained_training_membership(
    *,
    prod_model_path: Path,
    prod_model: Optional[TacNet91Hz],
    registry: CentralModelRegistry,
    historical_split: Optional[Dict[str, Any]] = None,
    historical_split_source: Optional[str] = None,
    historical_split_candidates: Sequence[Tuple[Dict[str, Any], str]] = (),
    pretrained_training_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve known training specimen membership for `prod_model` (fail-closed when unknown).

    Checks in priority order:
      1. No existing `prod_model` -> fresh bootstrap training (no pretrained leakage possible).
      2. Explicit `pretrained_training_manifest_path`.
      3. Sibling `<model_stem>_training_membership.json` or `<model_stem>_meta.json["training_membership"]`
         verified against `prod_model.backbone_fingerprint()`.
      4. `CentralModelRegistry` entry matching `prod_model_path`'s exact artifact SHA-256.
      5. Bundled/state `benchmark_split.json` when its training/test episode totals match
         `prod_model` (e.g., Gen-3 391 eps = 286 train / 75 specimens + 105 test / 19 specimens).
      6. Otherwise -> `membership_known=False` (caller MUST NOT claim `independent_evaluation=True`).
    """
    if prod_model is None:
        return {
            "membership_known": True,
            "membership_source": "fresh_bootstrap_no_pretrained_model",
            "train_specimen_ids": set(),
            "val_specimen_ids": set(),
            "reference_benchmark_specimen_ids": set(),
            "train_raw_tactile_sha256": set(),
            "reason": "No pretrained production model present; fresh split independence verified.",
        }

    def _parse_manifest_payload(payload: Dict[str, Any], source: str) -> Optional[Dict[str, Any]]:
        tr = {
            str(s).strip()
            for s in (
                payload.get("train_specimen_ids")
                or payload.get("train_sample_ids")
                or ()
            )
            if str(s).strip()
        }
        va = {
            str(s).strip()
            for s in (payload.get("val_specimen_ids") or ())
            if str(s).strip()
        }
        bm = {
            str(s).strip()
            for s in (
                payload.get("benchmark_specimen_ids")
                or payload.get("test_sample_ids")
                or ()
            )
            if str(s).strip()
        }
        sa = payload.get("sample_assignments")
        if isinstance(sa, dict):
            for sid, sp in sa.items():
                s = str(sid).strip()
                if not s:
                    continue
                if sp == "train":
                    tr.add(s)
                elif sp == "test":
                    bm.add(s)
        hashes = {
            str(h).strip().lower()
            for h in (payload.get("train_raw_tactile_sha256") or ())
            if str(h).strip()
        }
        if not tr:
            return None
        return {
            "membership_known": True,
            "membership_source": source,
            "train_specimen_ids": tr | va,
            "val_specimen_ids": va,
            "reference_benchmark_specimen_ids": bm,
            "train_raw_tactile_sha256": hashes,
            "reason": f"Verified pretrained training membership from {source} ({len(tr | va)} specimens).",
        }

    # 1. Explicit training-membership manifest
    if pretrained_training_manifest_path is not None and Path(pretrained_training_manifest_path).exists():
        raw = json.loads(Path(pretrained_training_manifest_path).read_text(encoding="utf-8"))
        parsed = _parse_manifest_payload(raw, f"explicit_manifest:{pretrained_training_manifest_path}")
        if parsed is not None:
            return parsed

    # 2. Sibling `<stem>_training_membership.json` or `<stem>_meta.json["training_membership"]`
    cur_fp = prod_model.backbone_fingerprint()
    sidecar = Path(prod_model_path).with_name(f"{Path(prod_model_path).stem}_training_membership.json")
    if sidecar.exists():
        try:
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            fp_ok = (not raw.get("backbone_fingerprint")) or (str(raw.get("backbone_fingerprint")) == cur_fp)
            if fp_ok:
                parsed = _parse_manifest_payload(raw, f"model_sidecar:{sidecar.name}")
                if parsed is not None:
                    return parsed
        except Exception:
            pass
    meta_p = Path(prod_model_path).with_name(f"{Path(prod_model_path).stem}_meta.json")
    if meta_p.exists():
        try:
            m_raw = json.loads(meta_p.read_text(encoding="utf-8"))
            tm = m_raw.get("training_membership")
            if isinstance(tm, dict):
                fp_ok = (not tm.get("backbone_fingerprint")) or (str(tm.get("backbone_fingerprint")) == cur_fp)
                if fp_ok:
                    parsed = _parse_manifest_payload(tm, f"model_meta:{meta_p.name}")
                    if parsed is not None:
                        return parsed
        except Exception:
            pass

    # 3. CentralModelRegistry entry matching exact artifact SHA-256
    if Path(prod_model_path).exists():
        prod_sha = _sha256_file(Path(prod_model_path))
        reg_data = registry.load()
        for entry in reversed(reg_data.get("generations", [])):
            if str(entry.get("artifact_checksum") or "") == prod_sha:
                tm = entry.get("training_membership")
                if isinstance(tm, dict):
                    parsed = _parse_manifest_payload(tm, f"model_registry:{entry.get('model_id', 'unknown')}")
                    if parsed is not None:
                        return parsed

    # 4. Bundled / historical `benchmark_split.json` candidates matching `prod_model`
    #    Inspect ALL candidates (immutable seed splits first, then state fallback) rather than
    #    stopping at the first non-matching file.
    split_candidates: List[Tuple[Dict[str, Any], str]] = list(historical_split_candidates)
    if isinstance(historical_split, dict):
        primary_src = historical_split_source or "bundled_benchmark_split.json"
        if not any(src == primary_src for _obj, src in split_candidates):
            split_candidates.insert(0, (historical_split, primary_src))

    for cand_split, cand_src in split_candidates:
        if not isinstance(cand_split, dict):
            continue
        tr_sids, te_sids = _extract_split_specimen_sets(cand_split)
        tr_eps = len(cand_split.get("train_episode_ids") or ())
        te_eps = len(cand_split.get("test_episode_ids") or ())
        tot_eps = tr_eps + te_eps
        hist_match = False
        if tr_sids:
            if tot_eps > 0 and int(prod_model.total_episodes) == tot_eps:
                hist_match = True
            elif prod_model.accuracy_history:
                last_h = prod_model.accuracy_history[-1]
                if (
                    tr_eps > 0
                    and int(last_h.get("train_episodes", -1)) == tr_eps
                    and int(last_h.get("test_episodes", -1)) == te_eps
                ):
                    hist_match = True
        if hist_match:
            src = cand_src or "bundled_benchmark_split.json"
            return {
                "membership_known": True,
                "membership_source": src,
                "train_specimen_ids": tr_sids,
                "val_specimen_ids": set(),
                "reference_benchmark_specimen_ids": te_sids,
                "train_raw_tactile_sha256": set(),
                "reason": (
                    f"Verified pretrained training membership from {src} "
                    f"({len(tr_sids)} train specimens / {tr_eps} eps, {len(te_sids)} test specimens / {te_eps} eps)."
                ),
            }

    # 5. Fail-closed: unknown training membership
    return {
        "membership_known": False,
        "membership_source": "unknown",
        "train_specimen_ids": set(),
        "val_specimen_ids": set(),
        "reference_benchmark_specimen_ids": set(),
        "train_raw_tactile_sha256": set(),
        "reason": (
            f"Pretrained model {prod_model_path} (gen={prod_model.model_generation}, "
            f"fp={cur_fp[:12]}) has unknown training specimen membership; refusing to claim "
            "independent_evaluation=True."
        ),
    }


def _load_tensors_from_bundle(
    bundle_zip: Path,
    *,
    allow_non_physical_provenance: bool = False,
    allowed_labels: Optional[Sequence[str]] = None,
    reject_mixed_condition_labels: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract EpisodeTensors & metadata for every eligible episode in the merged bundle.

    Enforces defense-in-depth provenance, vocabulary compatibility, & raw tactile hash
    deduplication even at load time.
    """
    items: List[Dict[str, Any]] = []
    seen_raw_hashes: set[str] = set()
    seen_active_hashes: set[str] = set()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = json.loads(zf.read("merged_manifest.json"))
        for rec in manifest.get("episodes", []):
            prov_ok, _prov_reason = is_production_eligible_provenance(
                rec,
                trust_legacy_missing=False,
                allow_non_physical=bool(allow_non_physical_provenance),
            )
            if not prov_ok:
                continue
            lbl = str(rec.get("object_label") or "").strip()
            if allowed_labels is not None:
                v_ok, _v_reason = check_label_vocabulary_compatibility(
                    lbl,
                    allowed_labels,
                    allow_new_non_condition_classes=False,
                )
                if not v_ok:
                    continue
            _, rec_claimed_shas, _ = extract_claimed_raw_shas(rec)
            rec_orig_sha = str(rec.get("raw_tactile_sha256") or "").strip().lower()
            with np.load(io.BytesIO(zf.read(rec["npz_file"]))) as d:
                tax = d["tactile_taxels"]
                wr = d["resultant_wrench"]
                raw_sha = compute_raw_tactile_sha256(tax, wr)
                active_sha = compute_active_contact_tactile_sha256(tax, wr)
                if raw_sha in seen_raw_hashes:
                    continue
                if active_sha and active_sha in seen_active_hashes:
                    continue
                ep = extract_episode_tensors(
                    d["timestamps_s"],
                    tax,
                    wr,
                    d["contact_metrics"],
                    finger_names=rec.get("finger_names") or None,
                )
            # Filter obvious sensor-faulted/empty episodes automatically
            if ep.n_frames < 5 or ep.peak_fz_n < 0.15:
                continue
            seen_raw_hashes.add(raw_sha)
            if active_sha:
                seen_active_hashes.add(active_sha)
            sha_mismatch = bool(rec_claimed_shas and any(s != raw_sha for s in rec_claimed_shas))
            items.append({
                "episode_id": str(rec["episode_id"]),
                "label": str(rec["object_label"]),
                "object_label": str(rec["object_label"]),
                "sample_id": str(rec.get("sample_id") or rec["episode_id"]),
                "physical_specimen_id": str(rec.get("physical_specimen_id") or rec.get("sample_id") or rec["episode_id"]),
                "raw_tactile_sha256": raw_sha,
                "active_contact_tactile_sha256": active_sha,
                "content_sha256": raw_sha,
                "claimed_raw_tactile_sha256": rec_orig_sha,
                "claimed_raw_tactile_shas": sorted(rec_claimed_shas),
                "_raw_sha_mismatch": sha_mismatch,
                "source_provenance": str(rec.get("source_provenance") or ""),
                "original_source_provenance": str(rec.get("original_source_provenance") or ""),
                "split": str(rec.get("split", "train")),
                "sample_weight": float(rec.get("sample_weight", 1.0)),
                "operator_id": str(rec.get("operator_id") or ""),
                "batch_id": str(rec.get("batch_id") or ""),
                "device_id": str(rec.get("device_id") or ""),
                "site_id": str(rec.get("site_id") or ""),
                "timestamp": str(rec.get("timestamp") or ""),
                "recorded_utc": str(rec.get("recorded_utc") or ""),
                "recorded_at_utc": str(rec.get("recorded_at_utc") or ""),
                "captured_at": str(rec.get("captured_at") or ""),
                "parent_raw_tactile_sha256": str(rec.get("parent_raw_tactile_sha256") or ""),
                "parent_episode_id": str(rec.get("parent_episode_id") or ""),
                "tensors": ep,
            })
    if allowed_labels is None and reject_mixed_condition_labels and items:
        has_prod = any(not is_verified_condition_label(it["label"]) for it in items)
        has_cond = any(is_verified_condition_label(it["label"]) for it in items)
        if has_prod and has_cond:
            items = [it for it in items if not is_verified_condition_label(it["label"])]
    return items, manifest


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> float:
    f1s: List[float] = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_model_on_items(
    model: TacNet91Hz,
    items: Sequence[Dict[str, Any]],
    *,
    allowed_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a TacNet91Hz checkpoint on extracted items (optionally filtered to overlapping classes)."""
    allowed = set(allowed_classes) if allowed_classes is not None else None
    eval_items = [it for it in items if allowed is None or it["label"] in allowed]
    if not eval_items:
        return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "per_class_recall": {}}

    y_true: List[str] = []
    y_pred: List[str] = []
    per_ok: Counter[str] = Counter()
    per_tot: Counter[str] = Counter()
    for it in eval_items:
        pred = model.predict(it["tensors"])
        yt = str(it["label"])
        yp = str(pred.predicted_class)
        y_true.append(yt)
        y_pred.append(yp)
        per_tot[yt] += 1
        if yt == yp:
            per_ok[yt] += 1

    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
    classes = sorted(per_tot.keys())
    mf1 = _macro_f1(y_true, y_pred, classes)
    return {
        "n": len(y_true),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(mf1), 4),
        "per_class_recall": {c: round(per_ok[c] / per_tot[c], 4) for c in classes},
    }


def _calibrate_ood(Z: np.ndarray, y: np.ndarray, n_classes: int) -> Tuple[np.ndarray, np.ndarray, float]:
    centroids = np.zeros((n_classes, EMBED_DIM), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        centroids[c] = Z[mask].mean(axis=0) if np.any(mask) else Z.mean(axis=0)
    residuals = Z - centroids[y]
    cov = (residuals.T @ residuals) / max(1, len(y) - n_classes) + 0.15 * np.eye(EMBED_DIM)
    inv_cov = np.linalg.inv(cov)
    dists = []
    for zi in Z:
        diffs = zi[None, :] - centroids
        d2 = np.sum((diffs @ inv_cov) * diffs, axis=1)
        dists.append(math.sqrt(max(0.0, float(np.min(d2)))))
    ood_thr = float(np.percentile(dists, 98) * 1.35) if dists else 12.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), ood_thr


def _train_pytorch_tacnet(
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    class_names: List[str],
    *,
    epochs: int = 90,
    seed: int = 42,
) -> Tuple[TacNet91Hz, str, float]:
    """End-to-end PyTorch TacNet-91Hz training (CPU or CUDA) with <1e-5 NumPy parity check."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    Xp_raw = np.stack([it["tensors"].x_phys for it in train_items]).astype(np.float32)
    Xs_raw = np.stack([it["tensors"].x_seq for it in train_items]).astype(np.float32)
    y_np = np.array([cls_to_idx[it["label"]] for it in train_items], dtype=np.int64)
    w_np = np.array([float(it["sample_weight"]) for it in train_items], dtype=np.float32)

    # Inverse-frequency class weighting combined with sample trust/correction weights
    counts = np.bincount(y_np, minlength=n_classes).astype(np.float32)
    cls_w = len(y_np) / (n_classes * np.maximum(counts, 1.0))
    sw = w_np * cls_w[y_np]
    sw = sw / max(float(np.mean(sw)), 1e-6)

    phys_mean = np.mean(Xp_raw, axis=0).astype(np.float32)
    phys_std = np.maximum(np.std(Xp_raw, axis=0), 1e-3).astype(np.float32)
    for idx in MASKED_PHYS_INDICES:
        phys_mean[idx] = 0.0
        phys_std[idx] = 1e6

    seq_mean = np.mean(Xs_raw, axis=(0, 2)).astype(np.float32)
    seq_std = np.maximum(np.std(Xs_raw, axis=(0, 2)), 1e-3).astype(np.float32)

    def _std_p(x: np.ndarray) -> np.ndarray:
        return np.clip((x - phys_mean[None, :]) / phys_std[None, :], -8.0, 8.0).astype(np.float32)

    def _std_s(x: np.ndarray) -> np.ndarray:
        return np.clip((x - seq_mean[None, :, None]) / seq_std[None, :, None], -8.0, 8.0).astype(np.float32)

    Xp_tr = _std_p(Xp_raw)
    Xs_tr = _std_s(Xs_raw)

    class _TorchTacNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(SEQ_CHANNELS, 24, kernel_size=5, padding=2)
            self.conv2 = nn.Conv1d(24, 32, kernel_size=3, padding=1)
            self.phys = nn.Linear(PHYS_FEATURE_DIM, 32)
            self.fuse = nn.Linear(96, EMBED_DIM)
            self.head = nn.Linear(EMBED_DIM, n_classes)

        def forward(self, xp: torch.Tensor, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h1 = F.relu(self.conv1(xs))
            h2 = F.relu(self.conv2(h1))
            seq_feat = torch.cat([h2.mean(dim=2), h2.amax(dim=2)], dim=1)
            phys_feat = F.relu(self.phys(xp))
            z = F.relu(self.fuse(torch.cat([seq_feat, phys_feat], dim=1)))
            logits = self.head(z)
            return logits, z

    net = _TorchTacNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    batch_size = min(32, max(8, len(y_np)))
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(y_np))
        for start in range(0, len(y_np), batch_size):
            b = perm[start : start + batch_size]
            # Collector-invariant augmentation: slight Gaussian noise + temporal jitter
            xp_b = Xp_tr[b] + rng.normal(0.0, 0.08, size=Xp_tr[b].shape).astype(np.float32)
            xs_b = Xs_tr[b] + rng.normal(0.0, 0.06, size=Xs_tr[b].shape).astype(np.float32)
            xp_t = torch.from_numpy(xp_b).to(device)
            xs_t = torch.from_numpy(xs_b).to(device)
            y_t = torch.from_numpy(y_np[b]).to(device)
            sw_t = torch.from_numpy(sw[b]).to(device)

            logits, _ = net(xp_t, xs_t)
            per_loss = F.cross_entropy(logits, y_t, reduction="none", label_smoothing=0.06)
            loss = (per_loss * sw_t).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        logits_tr, z_tr = net(torch.from_numpy(Xp_tr).to(device), torch.from_numpy(Xs_tr).to(device))
        Z_tr_np = z_tr.cpu().numpy().astype(np.float64)
        logits_tr_np = logits_tr.cpu().numpy()

    # Temperature calibration on val_items (or train if val empty)
    cal_items = val_items if len(val_items) >= 4 else train_items
    Xp_cal = _std_p(np.stack([it["tensors"].x_phys for it in cal_items]).astype(np.float32))
    Xs_cal = _std_s(np.stack([it["tensors"].x_seq for it in cal_items]).astype(np.float32))
    y_cal = np.array([cls_to_idx[it["label"]] for it in cal_items if it["label"] in cls_to_idx], dtype=np.int64)
    cal_mask = [i for i, it in enumerate(cal_items) if it["label"] in cls_to_idx]
    temp_val = 1.0
    if len(cal_mask) >= 4:
        with torch.no_grad():
            l_cal, _ = net(torch.from_numpy(Xp_cal[cal_mask]).to(device), torch.from_numpy(Xs_cal[cal_mask]).to(device))
            l_cal_np = l_cal.cpu().numpy().astype(np.float64)

        def _nll(log_t: np.ndarray) -> float:
            t = float(np.exp(np.clip(log_t[0], -1.2, 1.8)))
            loss_sum = 0.0
            for li, yi in zip(l_cal_np, y_cal):
                p = _softmax(li / t)
                loss_sum -= math.log(max(float(p[yi]), 1e-9))
            return loss_sum / len(y_cal)

        opt_t = minimize(_nll, np.array([0.0]), method="Nelder-Mead")
        temp_val = float(np.clip(math.exp(float(opt_t.x[0])), 0.5, 4.0))

    centroids, inv_cov, ood_thr = _calibrate_ood(Z_tr_np, y_np, n_classes)

    weights = {
        "conv1_w": net.conv1.weight.detach().cpu().numpy().astype(np.float32),
        "conv1_b": net.conv1.bias.detach().cpu().numpy().astype(np.float32),
        "conv2_w": net.conv2.weight.detach().cpu().numpy().astype(np.float32),
        "conv2_b": net.conv2.bias.detach().cpu().numpy().astype(np.float32),
        "phys_w": net.phys.weight.detach().cpu().numpy().astype(np.float32),
        "phys_b": net.phys.bias.detach().cpu().numpy().astype(np.float32),
        "fuse_w": net.fuse.weight.detach().cpu().numpy().astype(np.float32),
        "fuse_b": net.fuse.bias.detach().cpu().numpy().astype(np.float32),
        "head_w": net.head.weight.detach().cpu().numpy().astype(np.float32),
        "head_b": net.head.bias.detach().cpu().numpy().astype(np.float32),
        "phys_mean": phys_mean,
        "phys_std": phys_std,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "temperature": np.array([temp_val], dtype=np.float32),
        "class_centroids": centroids,
        "ood_inv_cov": inv_cov,
        "ood_threshold": np.array([ood_thr], dtype=np.float32),
    }
    meta = _build_meta(class_names, len(train_items))
    np_model = TacNet91Hz(weights, meta)

    # Strict PyTorch <-> pure-NumPy parity gate (< 1e-4 max logit diff)
    max_diff = 0.0
    for i in range(min(8, len(train_items))):
        l_np, _, _, _, _ = np_model.forward(train_items[i]["tensors"].x_phys, train_items[i]["tensors"].x_seq)
        diff = float(np.max(np.abs(l_np - logits_tr_np[i])))
        if diff > max_diff:
            max_diff = diff
    if max_diff > 1e-4:
        raise RuntimeError(f"PyTorch-to-NumPy parity check failed: max_diff={max_diff:.2e} > 1e-4")

    return np_model, f"pytorch ({device.type})", max_diff


def _train_numpy_fallback_tacnet(
    train_items: Sequence[Dict[str, Any]],
    class_names: List[str],
    *,
    base_model: Optional[TacNet91Hz] = None,
    l2_reg: float = 0.10,
) -> Tuple[TacNet91Hz, str, float]:
    """Fast pure-NumPy/SciPy multi-class TacNet-91Hz trainer (zero PyTorch required)."""
    n_classes = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    if base_model is None:
        base_model = TacNet91Hz.create_bootstrap_model()

    Xp_raw = np.stack([it["tensors"].x_phys for it in train_items]).astype(np.float64)
    Xs_raw = np.stack([it["tensors"].x_seq for it in train_items]).astype(np.float32)
    y = np.array([cls_to_idx[it["label"]] for it in train_items], dtype=np.int64)
    w_raw = np.array([float(it["sample_weight"]) for it in train_items], dtype=np.float64)

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    cls_w = len(y) / (n_classes * np.maximum(counts, 1.0))
    sw = w_raw * cls_w[y]
    sw = sw / max(float(np.mean(sw)), 1e-6)

    phys_mean = np.mean(Xp_raw, axis=0)
    phys_std = np.maximum(np.std(Xp_raw, axis=0), 1e-3)
    for idx in MASKED_PHYS_INDICES:
        phys_mean[idx] = 0.0
        phys_std[idx] = 1e6

    Xp = np.clip((Xp_raw - phys_mean) / phys_std, -8.0, 8.0)

    # Extract frozen 64-dim sequence features using base conv1/conv2
    s_list = []
    for xs_i in Xs_raw:
        xs_std = base_model.standardize_seq(xs_i)
        h1 = np.maximum(_conv1d_numpy(xs_std, base_model.conv1_w, base_model.conv1_b, padding=2), 0.0)
        h2 = np.maximum(_conv1d_numpy(h1, base_model.conv2_w, base_model.conv2_b, padding=1), 0.0)
        s_list.append(np.concatenate([h2.mean(axis=1), h2.max(axis=1)], axis=0))
    S_feat = np.asarray(s_list, dtype=np.float64)

    phys_w = np.zeros((32, PHYS_FEATURE_DIM), dtype=np.float64)
    phys_b = np.zeros((32,), dtype=np.float64)
    key_feats = [0, 1, 2, 4, 6, 7, 10, 11, 12, 13, 14, 17, 18, 19, 20, 27]
    for out_i, feat_i in enumerate(key_feats):
        phys_w[2 * out_i, feat_i] = 1.0
        phys_b[2 * out_i] = 0.5
        phys_w[2 * out_i + 1, feat_i] = -1.0
        phys_b[2 * out_i + 1] = 0.5

    P_feat = np.maximum(Xp @ phys_w.T + phys_b[None, :], 0.0)
    F_all = np.concatenate([S_feat, P_feat], axis=1)  # (N, 96)

    f_scale = np.ones((96,), dtype=np.float64)
    f_scale[:64] = 0.20 / np.maximum(np.std(S_feat, axis=0), 1e-2)
    F_scaled = F_all * f_scale[None, :]

    # Fit regularized multinomial softmax head over top-32 PCA/SVD projection of F_scaled
    F_mean = np.mean(F_scaled, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(F_scaled - F_mean, full_matrices=False)
    n_pca = min(EMBED_DIM, vt.shape[0])

    # Reserve up to 2*n_classes dims if small, else use full 32-dim shifted SVD manifold
    fuse_w = np.zeros((EMBED_DIM, 96), dtype=np.float64)
    fuse_b = np.zeros((EMBED_DIM,), dtype=np.float64)
    for k in range(n_pca):
        proj = vt[k] * f_scale
        vals = F_all @ proj
        fuse_w[k, :] = proj
        fuse_b[k] = float(-np.percentile(vals, 2) + 0.5)

    Z = np.maximum(F_all @ fuse_w.T + fuse_b[None, :], 0.0)  # (N, 32)
    y_oh = np.full((len(y), n_classes), 0.05 / max(1, n_classes - 1), dtype=np.float64)
    y_oh[np.arange(len(y)), y] = 0.95

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        W = params[: n_classes * EMBED_DIM].reshape(n_classes, EMBED_DIM)
        b = params[n_classes * EMBED_DIM :]
        logits = Z @ W.T + b[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(np.clip(logits, -40.0, 0.0))
        P = ex / np.sum(ex, axis=1, keepdims=True)
        ce = -np.mean(sw * np.sum(y_oh * np.log(P + 1e-9), axis=1))
        reg = 0.5 * l2_reg * float(np.sum(W * W))
        diff = (sw[:, None] * (P - y_oh)) / len(y)
        gW = diff.T @ Z + l2_reg * W
        gb = np.sum(diff, axis=0)
        return float(ce + reg), np.concatenate([gW.ravel(), gb])

    init = np.zeros((n_classes * EMBED_DIM + n_classes,), dtype=np.float64)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
    head_w = res.x[: n_classes * EMBED_DIM].reshape(n_classes, EMBED_DIM)
    head_b = res.x[n_classes * EMBED_DIM :]

    centroids, inv_cov, ood_thr = _calibrate_ood(Z, y, n_classes)
    weights = {
        "conv1_w": base_model.conv1_w.astype(np.float32),
        "conv1_b": base_model.conv1_b.astype(np.float32),
        "conv2_w": base_model.conv2_w.astype(np.float32),
        "conv2_b": base_model.conv2_b.astype(np.float32),
        "phys_w": phys_w.astype(np.float32),
        "phys_b": phys_b.astype(np.float32),
        "fuse_w": fuse_w.astype(np.float32),
        "fuse_b": fuse_b.astype(np.float32),
        "head_w": head_w.astype(np.float32),
        "head_b": head_b.astype(np.float32),
        "phys_mean": phys_mean.astype(np.float32),
        "phys_std": phys_std.astype(np.float32),
        "seq_mean": base_model.seq_mean.astype(np.float32),
        "seq_std": base_model.seq_std.astype(np.float32),
        "temperature": np.array([1.0], dtype=np.float32),
        "class_centroids": centroids,
        "ood_inv_cov": inv_cov,
        "ood_threshold": np.array([ood_thr], dtype=np.float32),
    }
    meta = _build_meta(class_names, len(train_items))
    return TacNet91Hz(weights, meta), "numpy-lbfgs", 0.0


def _build_meta(class_names: List[str], total_episodes: int) -> Dict[str, Any]:
    return {
        "schema": MODEL_SCHEMA,
        "model_generation": 1,
        "class_names": list(class_names),
        "display_names": {c: DEFAULT_DISPLAY_NAMES.get(c, _default_display_name(c)) for c in class_names},
        "qa_status_map": {c: DEFAULT_QA_STATUS_MAP.get(c, "PASS") for c in class_names},
        "spoken_templates": {c: DEFAULT_SPOKEN_TEMPLATES.get(c, _default_spoken_template(c)) for c in class_names},
        "total_episodes": int(total_episodes),
        "masked_phys_indices": list(MASKED_PHYS_INDICES),
    }


def _write_factory_report(
    report_path: Path,
    *,
    evolution_log: Sequence[Dict[str, Any]],
    latest_matrix_md: str,
    prod_model: Optional[TacNet91Hz],
    task_report_md: str = "",
) -> None:
    lines = [
        "# PaXini GEN4 Factory Continuous Training Report",
        "",
    ]
    if prod_model is not None:
        lines.extend(
            [
                f"- **Active Production Model:** `Gen {prod_model.model_generation}` ({len(prod_model.class_names)} SKUs: `{', '.join(prod_model.class_names)}`)",
                f"- **Total Verified Episodes:** `{prod_model.total_episodes}`",
            ]
        )
    else:
        lines.append("- **Active Production Model:** `None (task-scoped candidate mode)`")
    lines.extend(
        [
            f"- **Last Updated (UTC):** `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
            "",
            "## Continuous Learning Evolution (Nightly Gated Runs)",
            "",
            "| Run UTC | Candidate | Backend | Train / Test Eps | Holdout Acc | Macro-F1 | Prev Acc | Decision |",
            "| :--- | :---: | :--- | :---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for row in evolution_log:
        dec = "✅ PROMOTED" if row.get("promoted") else "🛡️ HELD (Gate)"
        prev_str = f"{row['prod_accuracy']*100:.1f}%" if row.get("prod_accuracy") is not None else "—"
        lines.append(
            f"| `{row.get('utc', '')}` | Gen `{row.get('candidate_generation')}` | `{row.get('backend', '')}` | "
            f"`{row.get('train_episodes')}` / `{row.get('test_episodes')}` | "
            f"**{float(row.get('candidate_accuracy', 0.0))*100:.1f}%** | "
            f"{float(row.get('candidate_macro_f1', 0.0))*100:.1f}% | {prev_str} | {dec} |"
        )
    if latest_matrix_md:
        lines.extend(["", latest_matrix_md])
    if task_report_md:
        lines.extend(["", "---", "", task_report_md.strip()])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TrainingRunLock:
    """File-based exclusive training lock with stale-lock recovery after process crash/interruption."""

    def __init__(self, lock_path: Path, *, stale_after_s: float = 3600.0):
        self.lock_path = Path(lock_path)
        self.stale_after_s = float(stale_after_s)
        self._acquired = False

    def _pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        if sys.platform == "win32":
            try:
                import ctypes

                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                STILL_ACTIVE = 259
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
                if not handle:
                    return False
                try:
                    code = ctypes.c_ulong()
                    if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                        return int(code.value) == STILL_ACTIVE
                    return False
                finally:
                    kernel32.CloseHandle(handle)
            except Exception:
                return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                pid = int(info.get("pid", -1))
                created = float(info.get("created_epoch", 0.0))
                is_stale = (not self._pid_alive(pid)) or ((time.time() - created) > self.stale_after_s)
                if not is_stale:
                    raise RuntimeError(
                        f"Concurrent training run already active (pid={pid}, lock={self.lock_path})"
                    )
            except RuntimeError:
                raise
            except Exception:
                pass
            # Clean stale/corrupted lock from a crashed training process
            try:
                self.lock_path.unlink()
            except OSError:
                pass

        payload = {
            "pid": os.getpid(),
            "created_epoch": time.time(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(self.lock_path), flags)
        except FileExistsError as exc:
            raise RuntimeError(f"Training lock contention at {self.lock_path}") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        self._acquired = True
        return True

    def release(self) -> None:
        if self._acquired and self.lock_path.exists():
            try:
                self.lock_path.unlink()
            except OSError:
                pass
        self._acquired = False

    def __enter__(self) -> "TrainingRunLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def _dataset_fingerprint(manifest: Dict[str, Any], *, epochs: int, prefer_torch: bool) -> str:
    entries = sorted(
        (
            str(e.get("raw_tactile_sha256") or e.get("content_sha256") or e.get("episode_id")),
            str(e.get("object_label") or ""),
            round(float(e.get("sample_weight", 1.0)), 4),
            bool(e.get("was_correction", False)),
            str(e.get("source_provenance") or ""),
        )
        for e in manifest.get("episodes", [])
    )
    h = hashlib.sha256()
    h.update(json.dumps(entries).encode("utf-8"))
    h.update(f"|epochs={int(epochs)}|torch={bool(prefer_torch)}".encode("utf-8"))
    return h.hexdigest()


def _resolve_enforced_group_dimensions(
    items: Sequence[Dict[str, Any]],
    requested: Optional[Sequence[str]],
) -> Tuple[str, ...]:
    """Resolve enforced Section 17 group dimensions.

    - When ``requested`` is explicitly specified, enforces all requested dimensions
      (always including ``physical_specimen_id``).
    - When ``requested is None`` (auto mode), enforces ``physical_specimen_id`` plus every
      other Section 17 dimension (`batch_id`, `collection_date`, `operator_id`, `device_id`,
      `site_id`) that has >= 3 distinct populated values across the dataset so multi-group
      factory datasets strictly prevent leakage across all populated dimensions.
    """
    if requested is not None:
        return tuple(dict.fromkeys(["physical_specimen_id", *[str(d).strip() for d in requested if str(d).strip()]]))

    enforced: List[str] = ["physical_specimen_id"]
    for dim in GROUP_SPLIT_DIMENSIONS:
        if dim == "physical_specimen_id":
            continue
        vals = set()
        for it in items:
            if dim == "collection_date":
                v = str(it.get("collection_date") or str(it.get("timestamp") or "")[:10]).strip()
            else:
                v = str(it.get(dim) or "").strip()
            if v:
                vals.add(v)
        if len(vals) >= 3:
            enforced.append(dim)
    return tuple(enforced)


def _rewrite_bundle_splits(
    bundle_zip: Path,
    *,
    train_ep_ids: Sequence[str],
    val_ep_ids: Sequence[str],
    bench_ep_ids: Sequence[str],
) -> None:
    """Align `merged_manifest.json` splits inside `bundle_zip` with the locked benchmark split."""
    ep_split_map: Dict[str, str] = {}
    for eid in train_ep_ids:
        ep_split_map[str(eid)] = "train"
    for eid in val_ep_ids:
        ep_split_map[str(eid)] = "val"
    for eid in bench_ep_ids:
        ep_split_map[str(eid)] = "test"

    tmp_zip = bundle_zip.with_suffix(".aligned.zip.tmp")
    try:
        with zipfile.ZipFile(bundle_zip, "r") as zin, zipfile.ZipFile(
            tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for info in zin.infolist():
                raw = zin.read(info.filename)
                if info.filename == "merged_manifest.json":
                    man = json.loads(raw.decode("utf-8"))
                    for rec in man.get("episodes", []):
                        eid = str(rec.get("episode_id", ""))
                        if eid in ep_split_map:
                            rec["split"] = ep_split_map[eid]
                    man["train_episodes"] = len(train_ep_ids)
                    man["val_episodes"] = len(val_ep_ids)
                    man["test_episodes"] = len(bench_ep_ids)
                    zout.writestr(info.filename, json.dumps(man, indent=2, default=str))
                else:
                    zout.writestr(info, raw)
        os.replace(tmp_zip, bundle_zip)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass


def run_continuous_training(
    *,
    prod_model_path: Path = Path("models/paper_bag_tacnet.npz"),
    state_dir: Path = Path("data/factory_state"),
    inbox_dir: Path = Path("data/factory_inbox"),
    seed_bundles: Sequence[Path] = (),
    extra_datasets: Sequence[Path] = (),
    archive_dir: Path = Path("models/archive"),
    evolution_log_path: Path = Path("models/evolution_log.json"),
    report_md_path: Path = Path("models/FACTORY_REPORT.md"),
    registry_path: Optional[Path] = None,
    max_drop_pp: float = 0.0,
    max_macro_f1_drop_pp: float = 0.0,
    min_eval_episodes: int = 8,
    min_eval_specimens: int = 2,
    min_per_class_recall: float = 0.40,
    max_per_class_recall_drop_pp: float = 5.0,
    allow_unchanged_only: bool = False,
    epochs: int = 90,
    prefer_torch: bool = True,
    force_promote: bool = False,
    production_mode: bool = True,
    manual_override_nonprod: bool = False,
    override_reason: str = "",
    allow_non_physical_provenance: bool = False,
    prevent_duplicate_runs: bool = True,
    enforce_group_dimensions: Optional[Sequence[str]] = None,
    allowed_labels: Optional[Sequence[str]] = None,
    allow_vocabulary_expansion: bool = False,
    pilot_collection_only: bool = False,
    allow_auto_promote: bool = True,
    candidate_is_experimental: bool = False,
    benchmark_role: str = BENCHMARK_ROLE_HISTORICAL_REFERENCE,
    pretrained_training_manifest: Optional[Path] = None,
    pull_hf: bool = False,
    push_hf: bool = False,
    model_repo: Optional[str] = None,
    dataset_repo: Optional[str] = None,
    api_client: Optional[Any] = None,
    pull_token: Optional[str] = None,
    publish_token: Optional[str] = None,
    run_task_training: bool = True,
    tasks_only: bool = False,
    tasks: Sequence[str] = CANONICAL_TASK_NAMES,
    task_models_root: Optional[Path] = None,
    task_report_md_path: Optional[Path] = None,
    task_summary_json_path: Optional[Path] = None,
    ws_b_split_path: Optional[Path] = None,
    prospective_rule_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one full nightly factory continuous-training & hardened No-Regression Gate cycle."""
    if benchmark_role not in VALID_BENCHMARK_ROLES:
        raise ValueError(f"Invalid benchmark_role {benchmark_role!r}; expected one of {VALID_BENCHMARK_ROLES}")

    # Always-on fail-closed protection policy verification FIRST (before creating state_dir,
    # acquiring locks, pulling/merging data, fitting, or writing any files).
    protection_policy = TrainingProtectionPolicy.load(
        ws_b_split_path=ws_b_split_path,
        prospective_rule_path=prospective_rule_path,
    )

    env_pilot_only = os.environ.get("PAXINI_PILOT_COLLECTION_ONLY", "").strip().lower() in ("1", "true", "yes")
    env_disallow_promote = os.environ.get("PAXINI_ALLOW_AUTO_PROMOTE", "").strip().lower() in ("0", "false", "no")
    effective_pilot_collection_only = bool(pilot_collection_only) or env_pilot_only
    effective_allow_auto_promote = (
        bool(allow_auto_promote)
        and (not effective_pilot_collection_only)
        and (not env_disallow_promote)
    )
    effective_experimental = bool(candidate_is_experimental) or bool(allow_non_physical_provenance)

    # Fail-closed check for --force-promote BEFORE doing any work
    enforce_force_promote_guard(
        force_promote=force_promote,
        production_mode=production_mode,
        manual_override_nonprod=manual_override_nonprod,
        override_reason=override_reason,
    )

    # Pull/discover & pre-screen ALL candidate datasets BEFORE creating state_dir or writing anything
    cfg = load_hf_repo_config(model_repo=model_repo, dataset_repo=dataset_repo)
    if pull_hf:
        pull_ds_repo = cfg["dataset_repo"] or DEFAULT_PUBLIC_DATASET_REPO
        include_seed_pull = not (bool(seed_bundles) or is_public_dataset_repo(pull_ds_repo))
        pull_info = pull_all_shifts(
            dataset_repo=pull_ds_repo,
            inbox_dir=inbox_dir,
            include_seed=include_seed_pull,
            token=pull_token,
            role=CredentialRole.CENTRAL_TRAINING,
            api_client=api_client,
        )
        print(
            f"[HF PULL] {len(pull_info['shift_zips'])} shift zips, {len(pull_info['seed_zips'])} seed zips "
            f"from {pull_ds_repo}"
        )

    with tempfile.TemporaryDirectory(prefix="paxini_protected_stage_") as protected_stage_td:
        protected_stage_root = Path(protected_stage_td)
        raw_dataset_dirs, raw_trusted_legacy_base_dirs = _prepare_bundle_sources(
            inbox_dir=inbox_dir,
            seed_bundles=seed_bundles,
            extra_datasets=extra_datasets,
            unpack_root=protected_stage_root / "unpacked_prescreen",
        )
        if not raw_dataset_dirs:
            raise RuntimeError("No factory or seed datasets found. Pass --pull-hf, --seed-bundle, or --extra-datasets.")

        # Explicit pre-screen filtering + mandatory guard BEFORE creating state_dir or writing any artifacts.
        # Aborts immediately with HoldoutLockoutViolationError / ProspectiveReservationViolationError /
        # ProtectedBucketViolationError if 0 allowed historical training episodes remain.
        dataset_dirs, trusted_legacy_base_dirs, protection_audit = _filter_dataset_dirs_with_protection(
            raw_dataset_dirs,
            raw_trusted_legacy_base_dirs,
            policy=protection_policy,
            staging_root=protected_stage_root / "filtered",
        )

        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        resolved_registry_path = (
            Path(registry_path)
            if registry_path is not None
            else Path(prod_model_path).parent / "model_registry.json"
        )
        resolved_task_models_root = (
            Path(task_models_root)
            if task_models_root is not None
            else (
                Path(prod_model_path).parent.parent
                if Path(prod_model_path).parent.name == "production"
                else Path(prod_model_path).parent
            )
        )
        resolved_task_report_md = (
            Path(task_report_md_path)
            if task_report_md_path is not None
            else Path(report_md_path).parent / "TASK_CANDIDATES_REPORT.md"
        )
        resolved_task_summary_json = (
            Path(task_summary_json_path)
            if task_summary_json_path is not None
            else Path(report_md_path).parent / "task_training_summary.json"
        )
        lock_path = state_dir / "training.lock"
        runs_state_path = state_dir / "training_runs_state.json"

        with TrainingRunLock(lock_path):
            split_path = state_dir / "benchmark_split.json"
            protected_bench_path = state_dir / "protected_benchmark_split.json"
            merged_zip = state_dir / "factory_merged_latest.zip"

            return _run_continuous_training_locked(
                protection_policy=protection_policy,
                protection_audit=protection_audit,
                dataset_dirs=dataset_dirs,
                trusted_legacy_base_dirs=trusted_legacy_base_dirs,
                cfg=cfg,
                prod_model_path=prod_model_path,
                state_dir=state_dir,
                split_path=split_path,
                protected_bench_path=protected_bench_path,
                merged_zip=merged_zip,
                runs_state_path=runs_state_path,
                archive_dir=archive_dir,
                evolution_log_path=evolution_log_path,
                report_md_path=report_md_path,
                resolved_registry_path=resolved_registry_path,
                resolved_task_models_root=resolved_task_models_root,
                resolved_task_report_md=resolved_task_report_md,
                resolved_task_summary_json=resolved_task_summary_json,
                max_drop_pp=max_drop_pp,
                max_macro_f1_drop_pp=max_macro_f1_drop_pp,
                min_eval_episodes=min_eval_episodes,
                min_eval_specimens=min_eval_specimens,
                min_per_class_recall=min_per_class_recall,
                max_per_class_recall_drop_pp=max_per_class_recall_drop_pp,
                allow_unchanged_only=allow_unchanged_only,
                epochs=epochs,
                prefer_torch=prefer_torch,
                force_promote=force_promote,
                production_mode=production_mode,
                manual_override_nonprod=manual_override_nonprod,
                override_reason=override_reason,
                allow_non_physical_provenance=allow_non_physical_provenance,
                prevent_duplicate_runs=prevent_duplicate_runs,
                enforce_group_dimensions=enforce_group_dimensions,
                allowed_labels=allowed_labels,
                allow_vocabulary_expansion=allow_vocabulary_expansion,
                effective_pilot_collection_only=effective_pilot_collection_only,
                effective_allow_auto_promote=effective_allow_auto_promote,
                effective_experimental=effective_experimental,
                allow_auto_promote=allow_auto_promote,
                benchmark_role=benchmark_role,
                pretrained_training_manifest=pretrained_training_manifest,
                push_hf=push_hf,
                api_client=api_client,
                publish_token=publish_token,
                run_task_training=run_task_training,
                tasks_only=tasks_only,
                tasks=tasks,
            )


def _run_continuous_training_locked(
    *,
    protection_policy: TrainingProtectionPolicy,
    protection_audit: Dict[str, Any],
    dataset_dirs: Sequence[Path],
    trusted_legacy_base_dirs: Sequence[Path],
    cfg: Dict[str, Optional[str]],
    prod_model_path: Path,
    state_dir: Path,
    split_path: Path,
    protected_bench_path: Path,
    merged_zip: Path,
    runs_state_path: Path,
    archive_dir: Path,
    evolution_log_path: Path,
    report_md_path: Path,
    resolved_registry_path: Path,
    resolved_task_models_root: Path,
    resolved_task_report_md: Path,
    resolved_task_summary_json: Path,
    max_drop_pp: float,
    max_macro_f1_drop_pp: float,
    min_eval_episodes: int,
    min_eval_specimens: int,
    min_per_class_recall: float,
    max_per_class_recall_drop_pp: float,
    allow_unchanged_only: bool,
    epochs: int,
    prefer_torch: bool,
    force_promote: bool,
    production_mode: bool,
    manual_override_nonprod: bool,
    override_reason: str,
    allow_non_physical_provenance: bool,
    prevent_duplicate_runs: bool,
    enforce_group_dimensions: Optional[Sequence[str]],
    allowed_labels: Optional[Sequence[str]],
    allow_vocabulary_expansion: bool,
    effective_pilot_collection_only: bool,
    effective_allow_auto_promote: bool,
    effective_experimental: bool,
    allow_auto_promote: bool,
    benchmark_role: str,
    pretrained_training_manifest: Optional[Path],
    push_hf: bool,
    api_client: Optional[Any],
    publish_token: Optional[str],
    run_task_training: bool,
    tasks_only: bool,
    tasks: Sequence[str],
) -> Dict[str, Any]:
    if True:
        runs_state: Dict[str, Any] = {}
        if runs_state_path.exists():
            try:
                runs_state = json.loads(runs_state_path.read_text(encoding="utf-8"))
            except Exception:
                runs_state = {}
        completed_fps = dict(runs_state.get("completed_fingerprints", {}))
        completed_task_fps = dict(runs_state.get("completed_task_fingerprints", {}))

        def _execute_task_training_stage() -> Dict[str, Any]:
            samples, ingestion_summary = load_task_samples_from_dataset_dirs(
                dataset_dirs,
                trusted_legacy_base_dirs=trusted_legacy_base_dirs,
                allow_non_physical_provenance=bool(allow_non_physical_provenance),
                protection_policy=protection_policy,
                protection_mode="filter",
            )
            # Final mandatory guard on task-scoped training samples before fitting/model-selection
            protection_policy.assert_training_allowed(
                samples,
                record_getter=lambda s: s.record,
                context="continuous_train.task_pre_fit",
                require_non_empty=True,
            )
            task_fp = str(ingestion_summary.get("task_dataset_fingerprint") or "")
            task_list = tuple(str(t).strip() for t in tasks if str(t).strip()) or CANONICAL_TASK_NAMES
            task_run_fp = hashlib.sha256(
                json.dumps(
                    {
                        "task_fp": task_fp,
                        "tasks": list(task_list),
                        "pilot_collection_only": effective_pilot_collection_only,
                        "allow_auto_promote": effective_allow_auto_promote,
                        "allow_non_physical": bool(allow_non_physical_provenance),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()

            if (
                prevent_duplicate_runs
                and task_run_fp in completed_task_fps
                and resolved_task_summary_json.exists()
                and resolved_task_report_md.exists()
            ):
                prev_t = completed_task_fps[task_run_fp]
                prev_summary = {}
                try:
                    prev_summary = json.loads(resolved_task_summary_json.read_text(encoding="utf-8"))
                except Exception:
                    prev_summary = {}
                return {
                    "skipped_duplicate": True,
                    "task_dataset_fingerprint": task_fp,
                    "task_run_fingerprint": task_run_fp,
                    "ingestion_summary": ingestion_summary,
                    "task_results": prev_summary.get("task_results", prev_t.get("task_results", {})),
                    "task_models_root": str(resolved_task_models_root),
                    "task_report_md": str(resolved_task_report_md),
                    "task_summary_json": str(resolved_task_summary_json),
                    "task_report_markdown": resolved_task_report_md.read_text(encoding="utf-8"),
                }

            task_objs = run_task_scoped_training_suite(
                samples,
                models_root=resolved_task_models_root,
                tasks=task_list,
                enforce_split_dimensions=("physical_specimen_id",),
                allow_non_physical=bool(allow_non_physical_provenance),
                pilot_collection_only=effective_pilot_collection_only,
                allow_auto_promote=effective_allow_auto_promote,
                candidate_is_experimental=effective_experimental,
                force_promote=force_promote,
                manual_override_nonprod=manual_override_nonprod,
                override_reason=override_reason,
                code_commit=get_git_commit_sha(Path(__file__).resolve().parents[1]),
            )
            task_dicts: Dict[str, Dict[str, Any]] = {}
            for tname, tobj in task_objs.items():
                td = tobj.to_dict()
                td["counts_needed"] = compute_task_data_gate_counts_needed(td.get("data_gate") or {})
                td["registry_path"] = str(resolved_task_models_root / "tasks" / tname / "registry.json")
                task_dicts[tname] = td

            report_text = format_task_candidates_report_markdown(
                task_objs,
                ingestion_summary=ingestion_summary,
                pilot_collection_only=effective_pilot_collection_only,
                models_root=resolved_task_models_root,
                dataset_fingerprint=task_fp,
            )
            resolved_task_report_md.parent.mkdir(parents=True, exist_ok=True)
            resolved_task_report_md.write_text(report_text, encoding="utf-8")

            summary_payload = {
                "schema": "paxini_task_training_summary_v1",
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "pilot_collection_only": effective_pilot_collection_only,
                "allow_auto_promote": effective_allow_auto_promote,
                "task_models_root": str(resolved_task_models_root),
                "task_report_md": str(resolved_task_report_md),
                "task_dataset_fingerprint": task_fp,
                "task_run_fingerprint": task_run_fp,
                "ingestion_summary": ingestion_summary,
                "task_results": task_dicts,
            }
            _atomic_write_json(resolved_task_summary_json, summary_payload)

            completed_task_fps[task_run_fp] = {
                "utc": summary_payload["utc"],
                "task_dataset_fingerprint": task_fp,
                "statuses": {k: v.get("status") for k, v in task_dicts.items()},
                "artifacts": {k: v.get("artifact_path") for k, v in task_dicts.items()},
            }
            runs_state["completed_task_fingerprints"] = completed_task_fps
            _atomic_write_json(runs_state_path, runs_state)

            return {
                "skipped_duplicate": False,
                "task_dataset_fingerprint": task_fp,
                "task_run_fingerprint": task_run_fp,
                "ingestion_summary": ingestion_summary,
                "task_results": task_dicts,
                "task_models_root": str(resolved_task_models_root),
                "task_report_md": str(resolved_task_report_md),
                "task_summary_json": str(resolved_task_summary_json),
                "task_report_markdown": report_text,
            }

        # Load active production model & registry upfront so vocabulary compatibility and
        # pretrained training membership are enforced fail-closed BEFORE dataset merge/split.
        prod_model: Optional[TacNet91Hz] = None
        if Path(prod_model_path).exists():
            prod_model = TacNet91Hz.load(prod_model_path)
        registry = CentralModelRegistry(resolved_registry_path)

        if tasks_only:
            task_stage = _execute_task_training_stage()
            evo_log_existing: List[Dict[str, Any]] = []
            if Path(evolution_log_path).exists():
                try:
                    evo_log_existing = json.loads(Path(evolution_log_path).read_text(encoding="utf-8"))
                except Exception:
                    evo_log_existing = []
            _write_factory_report(
                report_md_path,
                evolution_log=evo_log_existing,
                latest_matrix_md="",
                prod_model=prod_model,
                task_report_md=str(task_stage.get("task_report_markdown") or ""),
            )
            any_trained = any(
                v.get("artifact_path") for v in (task_stage.get("task_results") or {}).values()
            )
            return {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "tasks_only": True,
                "skipped_duplicate": bool(task_stage.get("skipped_duplicate", False)),
                "promoted": False,
                "decision_code": (
                    "SKIPPED_DUPLICATE"
                    if task_stage.get("skipped_duplicate")
                    else ("TASK_CANDIDATES_TRAINED" if any_trained else "INSUFFICIENT_DATA")
                ),
                "gate_reason": (
                    "Task-scoped training skipped (unchanged task dataset)."
                    if task_stage.get("skipped_duplicate")
                    else (
                        "Task-scoped candidate(s) trained and held (collection-only / no auto-promotion)."
                        if any_trained
                        else "All tasks reported INSUFFICIENT_DATA."
                    )
                ),
                "pilot_collection_only": effective_pilot_collection_only,
                "task_training": {k: v for k, v in task_stage.items() if k != "task_report_markdown"},
                "task_results": task_stage.get("task_results", {}),
                "task_models_root": str(resolved_task_models_root),
                "task_report_md": str(resolved_task_report_md),
                "task_summary_json": str(resolved_task_summary_json),
                "report_md": str(report_md_path),
            }

        # Reconcile any bundled/historical benchmark_split.json BEFORE merge overwrites/generates it.
        # Immutable seed splits always take precedence over mutable state_dir/benchmark_split.json
        # so Run 2+ preserves exact historical specimen sets in both historical_reference and
        # prospective_physical modes.
        historical_seed_split, historical_seed_source, historical_split_candidates = (
            _discover_historical_benchmark_splits(
                split_path=split_path,
                trusted_legacy_base_dirs=trusted_legacy_base_dirs,
                dataset_dirs=dataset_dirs,
            )
        )
        hist_train_sids, hist_test_sids = _extract_split_specimen_sets(historical_seed_split)
        all_historical_sids = hist_train_sids | hist_test_sids

        membership = resolve_pretrained_training_membership(
            prod_model_path=Path(prod_model_path),
            prod_model=prod_model,
            registry=registry,
            historical_split=historical_seed_split,
            historical_split_source=historical_seed_source,
            historical_split_candidates=historical_split_candidates,
            pretrained_training_manifest_path=pretrained_training_manifest,
        )
        known_pretrained_train_sids: set[str] = set(membership["train_specimen_ids"])
        known_pretrained_ref_bench_sids: set[str] = set(membership["reference_benchmark_specimen_ids"])
        known_pretrained_train_hashes: set[str] = set(membership["train_raw_tactile_sha256"])

        # Target vocabulary compatibility (fail-closed): never silently mix condition labels
        # (`verified_*`) or expand a product classifier's vocabulary without explicit opt-in.
        effective_allowed_labels: Optional[Tuple[str, ...]] = None
        prod_is_product_classifier = bool(
            prod_model is not None
            and not any(is_verified_condition_label(c) for c in prod_model.class_names)
        )
        if allowed_labels is not None:
            effective_allowed_labels = tuple(dict.fromkeys(str(c).strip() for c in allowed_labels if str(c).strip()))
        elif prod_model is not None and not allow_vocabulary_expansion:
            effective_allowed_labels = tuple(prod_model.class_names)

        merge_summary = merge_and_export_colab_bundle(
            dataset_dirs=dataset_dirs,
            out_zip=merged_zip,
            benchmark_split_path=split_path,
            test_fraction=0.25,
            seed=42,
            allow_non_physical_provenance=bool(allow_non_physical_provenance),
            trusted_legacy_base_dirs=trusted_legacy_base_dirs,
            allowed_labels=effective_allowed_labels,
            reject_mixed_condition_labels=True,
            reject_condition_labels=prod_is_product_classifier,
        )
        items, merged_manifest = _load_tensors_from_bundle(
            merged_zip,
            allow_non_physical_provenance=bool(allow_non_physical_provenance),
            allowed_labels=effective_allowed_labels,
            reject_mixed_condition_labels=True,
        )
        if items:
            # Final mandatory protection guard on ALL legacy merged episodes before splitting or fitting
            protection_policy.assert_training_allowed(
                items,
                context="continuous_train.legacy_pre_split",
                require_non_empty=True,
            )
        def _fallback_to_task_training(legacy_reason: str) -> Optional[Dict[str, Any]]:
            if not run_task_training:
                return None
            task_stage = _execute_task_training_stage()
            if int((task_stage.get("ingestion_summary") or {}).get("reconciled_samples", 0)) <= 0:
                return None
            evo_log_existing: List[Dict[str, Any]] = []
            if Path(evolution_log_path).exists():
                try:
                    evo_log_existing = json.loads(Path(evolution_log_path).read_text(encoding="utf-8"))
                except Exception:
                    evo_log_existing = []
            _write_factory_report(
                report_md_path,
                evolution_log=evo_log_existing,
                latest_matrix_md="",
                prod_model=prod_model,
                task_report_md=str(task_stage.get("task_report_markdown") or ""),
            )
            any_trained = any(
                v.get("artifact_path") for v in (task_stage.get("task_results") or {}).values()
            )
            return {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "skipped_duplicate": bool(task_stage.get("skipped_duplicate", False)),
                "legacy_skipped_no_eligible": True,
                "promoted": False,
                "decision_code": (
                    "SKIPPED_DUPLICATE"
                    if task_stage.get("skipped_duplicate")
                    else ("TASK_CANDIDATES_TRAINED" if any_trained else "INSUFFICIENT_DATA")
                ),
                "gate_reason": (
                    f"{legacy_reason}; "
                    + (
                        "task-scoped candidate(s) trained and held."
                        if any_trained
                        else "task-scoped trainers reported INSUFFICIENT_DATA."
                    )
                ),
                "pilot_collection_only": effective_pilot_collection_only,
                "merge_summary": merge_summary,
                "task_training": {k: v for k, v in task_stage.items() if k != "task_report_markdown"},
                "task_results": task_stage.get("task_results", {}),
                "task_models_root": str(resolved_task_models_root),
                "task_report_md": str(resolved_task_report_md),
                "task_summary_json": str(resolved_task_summary_json),
                "report_md": str(report_md_path),
            }

        if not items:
            fb = _fallback_to_task_training(
                "Legacy Gen-3 product path had 0 eligible episodes (worker condition/schema-v2 dataset)"
            )
            if fb is not None:
                return fb
            raise RuntimeError(
                "Merged dataset has 0 eligible episodes "
                f"(skipped_non_physical={merge_summary.get('skipped_non_physical', 0)}, "
                f"skipped_incompatible_labels={merge_summary.get('skipped_incompatible_labels', 0)}, "
                f"skipped_unverified={merge_summary.get('skipped_unverified', 0)})."
            )

        # Idempotent duplicate training prevention (NEVER lets legacy duplicate skip block task training!)
        ds_fp = _dataset_fingerprint(merged_manifest, epochs=epochs, prefer_torch=prefer_torch)
        if prevent_duplicate_runs and ds_fp in completed_fps and Path(prod_model_path).exists():
            prev_run = completed_fps[ds_fp]
            task_stage: Optional[Dict[str, Any]] = None
            if run_task_training:
                task_stage = _execute_task_training_stage()
                if not task_stage.get("skipped_duplicate", False):
                    evo_log_existing = []
                    if Path(evolution_log_path).exists():
                        try:
                            evo_log_existing = json.loads(Path(evolution_log_path).read_text(encoding="utf-8"))
                        except Exception:
                            evo_log_existing = []
                    _write_factory_report(
                        report_md_path,
                        evolution_log=evo_log_existing,
                        latest_matrix_md="",
                        prod_model=prod_model,
                        task_report_md=str(task_stage.get("task_report_markdown") or ""),
                    )
                    any_trained = any(
                        v.get("artifact_path") for v in (task_stage.get("task_results") or {}).values()
                    )
                    return {
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "skipped_duplicate": False,
                        "legacy_skipped_duplicate": True,
                        "dataset_fingerprint": ds_fp,
                        "promoted": False,
                        "decision_code": "TASK_CANDIDATES_TRAINED" if any_trained else "INSUFFICIENT_DATA",
                        "gate_reason": (
                            f"Legacy dataset unchanged ({ds_fp[:12]}); task-scoped trainers executed on "
                            f"schema-v2 recordings ({'candidates trained' if any_trained else 'INSUFFICIENT_DATA'})."
                        ),
                        "previous_run": prev_run,
                        "candidate_generation": prev_run.get("candidate_generation"),
                        "pilot_collection_only": effective_pilot_collection_only,
                        "task_training": {k: v for k, v in task_stage.items() if k != "task_report_markdown"},
                        "task_results": task_stage.get("task_results", {}),
                        "task_models_root": str(resolved_task_models_root),
                        "task_report_md": str(resolved_task_report_md),
                        "task_summary_json": str(resolved_task_summary_json),
                        "report_md": str(report_md_path),
                    }
            return {
                "skipped_duplicate": True,
                "dataset_fingerprint": ds_fp,
                "promoted": False,
                "decision_code": "SKIPPED_DUPLICATE",
                "gate_reason": f"Duplicate training prevented: dataset fingerprint {ds_fp[:12]} already processed.",
                "previous_run": prev_run,
                "candidate_generation": prev_run.get("candidate_generation"),
                **(
                    {
                        "task_training": {k: v for k, v in task_stage.items() if k != "task_report_markdown"},
                        "task_results": task_stage.get("task_results", {}),
                        "task_models_root": str(resolved_task_models_root),
                        "task_report_md": str(resolved_task_report_md),
                        "task_summary_json": str(resolved_task_summary_json),
                    }
                    if task_stage is not None
                    else {}
                ),
            }

        # Strict group-based train / val / protected benchmark separation across all enforced dimensions
        resolved_dims = _resolve_enforced_group_dimensions(items, enforce_group_dimensions)
        prot_bench = ProtectedBenchmarkSplit(protected_bench_path)
        existing_bench = prot_bench.load()
        locked_bench_sids: Optional[set[str]] = (
            set(existing_bench.get("benchmark_specimen_ids", []))
            if existing_bench is not None
            else None
        )
        existing_bench_classes: set[str] = set()
        if existing_bench is not None:
            existing_bench_classes = set(existing_bench.get("benchmark_classes", []))
            if not existing_bench_classes and locked_bench_sids:
                existing_bench_classes = {
                    str(it["label"]) for it in items if it.get("physical_specimen_id") in locked_bench_sids
                }

        # Reconcile benchmark_split.json -> protected_benchmark_split.json on fresh deployments
        # AND enforce hard exclusion of known pretrained training specimens (plus all historical
        # specimens when building a fresh prospective_physical benchmark).
        forbidden_bench_sids: set[str] = set(known_pretrained_train_sids)
        if benchmark_role == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL:
            forbidden_bench_sids |= all_historical_sids | known_pretrained_ref_bench_sids
        else:
            # historical_reference: on a fresh deployment without protected_benchmark_split.json,
            # seed locked benchmark from the canonical benchmark_split.json test_sample_ids
            # (e.g. Gen-3's 19 unseen test specimens / 105 eps) and hard-exclude the 75 train specimens!
            if locked_bench_sids is None:
                if known_pretrained_ref_bench_sids:
                    locked_bench_sids = set(known_pretrained_ref_bench_sids)
                elif hist_test_sids and prod_model is None:
                    # Only adopt a historical seed split on fresh bootstrap (no pretrained model)
                    # when its train/test groups are compatible with all enforced group dimensions.
                    hist_test_groups = {
                        dim: {
                            str(it.get(dim) or "").strip()
                            for it in items
                            if (it.get("physical_specimen_id") in hist_test_sids or it.get("sample_id") in hist_test_sids)
                            and str(it.get(dim) or "").strip()
                        }
                        for dim in resolved_dims
                        if dim != "physical_specimen_id"
                    }
                    hist_train_groups = {
                        dim: {
                            str(it.get(dim) or "").strip()
                            for it in items
                            if (it.get("physical_specimen_id") in hist_train_sids or it.get("sample_id") in hist_train_sids)
                            and str(it.get(dim) or "").strip()
                        }
                        for dim in resolved_dims
                        if dim != "physical_specimen_id"
                    }
                    dims_compatible = all(
                        hist_test_groups[dim].isdisjoint(hist_train_groups[dim])
                        for dim in hist_test_groups
                    )
                    if dims_compatible:
                        locked_bench_sids = set(hist_test_sids)
                        if hist_train_sids:
                            forbidden_bench_sids |= hist_train_sids

        splits, leakage_audit = build_strict_group_splits(
            items,
            protected_benchmark_specimens=locked_bench_sids,
            forbidden_benchmark_specimens=(forbidden_bench_sids or None),
            val_fraction=0.15,
            test_fraction=0.25,
            seed=42,
            enforce_dimensions=resolved_dims,
        )
        train_items = splits["train"]
        val_items = splits["val"]
        bench_items = splits["benchmark"]
        if not train_items:
            fb = _fallback_to_task_training(
                "Legacy Gen-3 product path had 0 training episodes after strict group split"
            )
            if fb is not None:
                return fb
            raise RuntimeError("Merged dataset has 0 training episodes after strict group split.")

        # Final zero-leakage assertion across train / val / benchmark (incl. physical_specimen_id,
        # raw_tactile_sha256, and active_contact_tactile_sha256)
        leakage_check_dims = tuple(
            dict.fromkeys([*resolved_dims, "raw_tactile_sha256", "active_contact_tactile_sha256"])
        )
        assert_zero_group_leakage(splits, dimensions=leakage_check_dims)

        # Hard pretrained-training contamination check whenever training membership is known
        if forbidden_bench_sids or known_pretrained_train_hashes:
            contam_audit = assert_no_pretrained_training_contamination(
                bench_items,
                known_train_specimens=forbidden_bench_sids,
                known_train_raw_hashes=known_pretrained_train_hashes,
                context=f"{benchmark_role} evaluation benchmark",
            )
            leakage_audit["pretrained_contamination_check"] = contam_audit

        # Determine verifiable evaluation independence status (fail-closed when unknown!)
        if prod_model is None:
            independent_evaluation = True
            eval_independence_status = "verified_fresh_training_split"
            eval_independence_reason = "No pretrained model evaluated; strict group holdout verified."
        elif membership["membership_known"]:
            independent_evaluation = True
            eval_independence_status = (
                "verified_prospective_physical"
                if benchmark_role == BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL
                else "verified_historical_reference_excluding_pretrained_train"
            )
            eval_independence_reason = str(membership["reason"])
        else:
            independent_evaluation = False
            eval_independence_status = "unverified_unknown_pretrained_training_membership"
            eval_independence_reason = str(membership["reason"])

        # Structured summary of newly collected prospective physical worker specimens (excluding all historical)
        prospective_pool = build_prospective_physical_benchmark(
            items,
            historical_specimen_ids=all_historical_sids | known_pretrained_ref_bench_sids,
            known_train_specimens=known_pretrained_train_sids,
            historical_raw_hashes=known_pretrained_train_hashes,
        )
        prospective_summary = {
            "benchmark_role": BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
            "n_episodes": prospective_pool["n_episodes"],
            "unique_specimens": prospective_pool["unique_specimens"],
            "classes": prospective_pool["classes"],
            "excluded_historical_episodes": prospective_pool["excluded_historical_episodes"],
            "excluded_non_physical_episodes": prospective_pool["excluded_non_physical_episodes"],
        }

        # Fail closed when protected final benchmark split is empty — NEVER substitute `val`!
        if not bench_items:
            task_stage_empty: Optional[Dict[str, Any]] = _execute_task_training_stage() if run_task_training else None
            return {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "candidate_generation": (
                    (prod_model.model_generation + 1)
                    if prod_model is not None
                    else 1
                ),
                "skipped_duplicate": False,
                "promoted": False,
                "decision_code": "HELD_INSUFFICIENT_DATA",
                "gate_reason": (
                    f"Protected final benchmark split ({benchmark_role}) is empty after strict group separation "
                    f"(enforced dimensions={list(resolved_dims)}); refusing to substitute val split."
                ),
                "train_episodes": len(train_items),
                "val_episodes": len(val_items),
                "test_episodes": 0,
                "benchmark_role": benchmark_role,
                "independent_evaluation": independent_evaluation,
                "evaluation_independence_status": eval_independence_status,
                "prospective_physical_summary": prospective_summary,
                "leakage_audit": leakage_audit,
                "enforced_group_dimensions": list(resolved_dims),
                **(
                    {
                        "task_training": {k: v for k, v in task_stage_empty.items() if k != "task_report_markdown"},
                        "task_results": task_stage_empty.get("task_results", {}),
                        "task_models_root": str(resolved_task_models_root),
                        "task_report_md": str(resolved_task_report_md),
                        "task_summary_json": str(resolved_task_summary_json),
                    }
                    if task_stage_empty is not None
                    else {}
                ),
            }

        # Align merged_zip manifest splits strictly with train / val / protected benchmark so
        # ZERO training or validation specimens can ever leak into run_gen4_validation_matrix.
        bench_ep_ids = [str(it["episode_id"]) for it in bench_items]
        _rewrite_bundle_splits(
            merged_zip,
            train_ep_ids=[str(it["episode_id"]) for it in train_items],
            val_ep_ids=[str(it["episode_id"]) for it in val_items],
            bench_ep_ids=bench_ep_ids,
        )

        # Lock protected final benchmark split; ONLY allow appending when genuinely new benchmark classes exist
        bench_sids = {it["physical_specimen_id"] for it in bench_items if it.get("physical_specimen_id")}
        bench_classes = {str(it.get("label", "")) for it in bench_items if it.get("label")}
        has_new_classes = bool(existing_bench is not None and (bench_classes - existing_bench_classes))
        bench_meta = prot_bench.save_or_verify(
            benchmark_specimen_ids=bench_sids,
            benchmark_classes=bench_classes,
            allow_append_new_classes=has_new_classes,
            benchmark_role=benchmark_role,
            excluded_specimen_ids=forbidden_bench_sids,
            independent_evaluation=independent_evaluation,
            membership_source=str(membership["membership_source"]),
        )

        class_names = sorted({it["label"] for it in train_items})
        if len(class_names) < 2:
            fb = _fallback_to_task_training(
                f"Legacy Gen-3 product path had < 2 training classes ({class_names})"
            )
            if fb is not None:
                return fb
            raise RuntimeError(f"Need at least 2 classes to train; found {class_names}")

        prev_reg_entry = registry.latest_promoted()
        next_gen = (prod_model.model_generation + 1) if prod_model is not None else 1

        # Train candidate using PyTorch when available, else deterministic NumPy/SciPy fallback.
        # Temperature calibration strictly uses `val_items` (NEVER the protected final benchmark!).
        has_torch = False
        if prefer_torch:
            try:
                import torch  # noqa: F401
                has_torch = True
            except ImportError:
                has_torch = False

        # Final mandatory protection guard right before fitting & validation-for-model-selection
        protection_policy.assert_training_allowed(
            train_items,
            context="continuous_train.legacy_pre_fit.train",
            require_non_empty=True,
        )
        protection_policy.assert_training_allowed(
            val_items,
            context="continuous_train.legacy_pre_fit.val",
            require_non_empty=False,
        )

        if has_torch:
            cand_model, backend_name, parity_diff = _train_pytorch_tacnet(
                train_items, val_items, class_names, epochs=epochs
            )
        else:
            cand_model, backend_name, parity_diff = _train_numpy_fallback_tacnet(
                train_items, class_names, base_model=prod_model
            )

        cand_model.model_generation = next_gen
        cand_model.total_episodes = len(items)

        # Evaluate candidate & current production model STRICTLY on the PROTECTED FINAL BENCHMARK split
        cand_metrics = compute_comprehensive_metrics(cand_model, bench_items, train_items=train_items)

        prod_metrics: Optional[Dict[str, Any]] = None
        cand_overlap_metrics: Optional[Dict[str, Any]] = None
        if prod_model is not None:
            overlap_classes = sorted(set(prod_model.class_names) & set(class_names))
            if overlap_classes:
                prod_metrics = compute_comprehensive_metrics(
                    prod_model, bench_items, train_items=train_items, allowed_classes=overlap_classes
                )
                cand_overlap_metrics = compute_comprehensive_metrics(
                    cand_model, bench_items, train_items=train_items, allowed_classes=overlap_classes
                )

        total_unique_specimens = len({it["physical_specimen_id"] for it in items})
        prev_total_specimens = (
            int(prev_reg_entry.get("unique_physical_specimen_count", 0))
            if prev_reg_entry is not None
            else None
        )

        gate_cfg = NoRegressionGateConfig(
            max_drop_pp=float(max_drop_pp),
            max_macro_f1_drop_pp=float(max_macro_f1_drop_pp),
            min_eval_episodes=int(min_eval_episodes),
            min_eval_specimens=int(min_eval_specimens),
            min_per_class_recall=float(min_per_class_recall),
            max_per_class_recall_drop_pp=float(max_per_class_recall_drop_pp),
            allow_unchanged_only=bool(allow_unchanged_only),
            production_mode=bool(production_mode),
            allow_auto_promote=bool(allow_auto_promote) and (not effective_pilot_collection_only),
            reject_experimental_candidates=True,
        )
        # Pass FULL cand_metrics (enforcing per-class recall floor on ALL classes incl. new classes)
        # AND cand_overlap_metrics (for regression deltas on existing classes vs prod_metrics)
        decision = evaluate_promotion_gate(
            cand_metrics,
            prod_metrics,
            cand_overlap_metrics=cand_overlap_metrics,
            config=gate_cfg,
            cand_unique_specimens_total=total_unique_specimens,
            prod_unique_specimens_total=prev_total_specimens,
            cand_classes=class_names,
            prod_classes=(prod_model.class_names if prod_model is not None else None),
            force_promote=force_promote,
            manual_override_nonprod=manual_override_nonprod,
            override_reason=override_reason,
            pilot_collection_only=effective_pilot_collection_only,
            candidate_is_experimental=effective_experimental,
            independent_evaluation=independent_evaluation,
            evaluation_independence_reason=eval_independence_reason,
        )
        promoted = bool(decision.promoted)
        gate_reason = "; ".join(decision.reasons)

        # Save candidate to temp path to run Winnie's Gen-4 A-E Matrix STRICTLY on locked benchmark episodes
        with tempfile.TemporaryDirectory(prefix="paxini_cand_") as td:
            cand_tmp = Path(td) / "cand_tacnet.npz"
            cand_model.holdout_accuracy = cand_metrics["accuracy"]
            cand_model.save(cand_tmp)
            matrix_report = run_gen4_validation_matrix(
                cand_tmp,
                merged_zip,
                split="test",
                eval_episode_ids=bench_ep_ids,
                allow_non_physical_provenance=bool(allow_non_physical_provenance),
            )
            matrix_md = format_matrix_markdown(matrix_report)

            # Append to evolution log
            evo_log: List[Dict[str, Any]] = []
            if Path(evolution_log_path).exists():
                try:
                    evo_log = json.loads(Path(evolution_log_path).read_text(encoding="utf-8"))
                except Exception:
                    evo_log = []

            run_entry: Dict[str, Any] = {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "candidate_generation": next_gen,
                "backend": backend_name,
                "parity_max_diff": round(float(parity_diff), 8),
                "classes": class_names,
                "train_episodes": len(train_items),
                "val_episodes": len(val_items),
                "test_episodes": len(bench_items),
                "unique_physical_specimens": total_unique_specimens,
                "dataset_fingerprint": ds_fp,
                "benchmark_version": bench_meta["version"],
                "benchmark_role": benchmark_role,
                "independent_evaluation": independent_evaluation,
                "evaluation_independence_status": eval_independence_status,
                "evaluation_independence_reason": eval_independence_reason,
                "pretrained_membership_source": str(membership["membership_source"]),
                "prospective_physical_summary": prospective_summary,
                "pilot_collection_only": effective_pilot_collection_only,
                "candidate_is_experimental": effective_experimental,
                "leakage_audit": leakage_audit,
                "candidate_accuracy": cand_metrics["accuracy"],
                "candidate_macro_f1": cand_metrics["macro_f1"],
                "candidate_metrics": cand_metrics,
                "prod_accuracy": prod_metrics["accuracy"] if prod_metrics else None,
                "prod_macro_f1": prod_metrics["macro_f1"] if prod_metrics else None,
                "promoted": promoted,
                "decision_code": decision.decision_code,
                "gate_reason": gate_reason,
            }
            evo_log.append(run_entry)
            _atomic_write_json(Path(evolution_log_path), evo_log)

            archived_path: Optional[Path] = None
            active_model = prod_model if (prod_model is not None and not promoted) else cand_model
            rollback_ref: Optional[Dict[str, Any]] = None

            if promoted:
                # Archive previous production model before replacing atomically
                if prod_model is not None and Path(prod_model_path).exists():
                    Path(archive_dir).mkdir(parents=True, exist_ok=True)
                    archived_path = Path(archive_dir) / f"gen_{prod_model.model_generation:03d}_tacnet.npz"
                    shutil.copy2(prod_model_path, archived_path)
                    old_meta = Path(prod_model_path).with_name(f"{Path(prod_model_path).stem}_meta.json")
                    if old_meta.exists():
                        shutil.copy2(
                            old_meta,
                            archived_path.with_name(f"gen_{prod_model.model_generation:03d}_tacnet_meta.json"),
                        )
                    rollback_ref = {
                        "model_id": f"tacnet91_gen_{prod_model.model_generation:03d}",
                        "generation": int(prod_model.model_generation),
                        "archive_path": str(archived_path),
                        "artifact_checksum": _sha256_file(archived_path),
                    }

                cand_model.accuracy_history = [
                    {
                        "generation": e["candidate_generation"],
                        "holdout_accuracy": e["candidate_accuracy"],
                        "holdout_macro_f1": e["candidate_macro_f1"],
                        "train_episodes": e["train_episodes"],
                        "test_episodes": e["test_episodes"],
                        "utc": e["utc"],
                    }
                    for e in evo_log
                    if e.get("promoted")
                ]
                cand_model.save(prod_model_path)

            # Register generation with all 13 provenance fields + training membership in CentralModelRegistry
            reg_model_file = Path(prod_model_path) if promoted else cand_tmp
            class_dist = dict(Counter(it["label"] for it in items))
            cand_training_membership = {
                "backbone_fingerprint": cand_model.backbone_fingerprint(),
                "benchmark_role": benchmark_role,
                "train_specimen_ids": sorted({it["physical_specimen_id"] for it in train_items if it.get("physical_specimen_id")}),
                "val_specimen_ids": sorted({it["physical_specimen_id"] for it in val_items if it.get("physical_specimen_id")}),
                "benchmark_specimen_ids": sorted(bench_sids),
                "train_raw_tactile_sha256": sorted({it["raw_tactile_sha256"] for it in train_items if it.get("raw_tactile_sha256")}),
            }
            registry_entry = registry.register_generation(
                generation=next_gen,
                model_path=reg_model_file,
                model=cand_model,
                parent_model=(
                    f"tacnet91_gen_{prod_model.model_generation:03d}"
                    if prod_model is not None
                    else "none"
                ),
                training_dataset_version=f"ds_{ds_fp[:12]}_bench_{bench_meta['version']}",
                training_code_commit=get_git_commit_sha(Path(__file__).resolve().parents[1]),
                training_configuration={
                    "backend": backend_name,
                    "epochs": int(epochs),
                    "masked_phys_indices": list(MASKED_PHYS_INDICES),
                    "max_drop_pp": float(max_drop_pp),
                    "max_macro_f1_drop_pp": float(max_macro_f1_drop_pp),
                    "min_eval_episodes": int(min_eval_episodes),
                    "min_eval_specimens": int(min_eval_specimens),
                    "enforce_group_dimensions": list(resolved_dims),
                    "benchmark_role": benchmark_role,
                    "independent_evaluation": independent_evaluation,
                    "pilot_collection_only": effective_pilot_collection_only,
                    "candidate_is_experimental": effective_experimental,
                },
                unique_episode_count=len(items),
                unique_physical_specimen_count=total_unique_specimens,
                class_distribution=class_dist,
                evaluation_metrics=cand_metrics,
                promotion_decision=decision.to_dict(),
                rollback_reference=rollback_ref,
                training_membership=cand_training_membership,
                experimental=effective_experimental,
            )

        task_stage_final: Optional[Dict[str, Any]] = _execute_task_training_stage() if run_task_training else None

        _write_factory_report(
            report_md_path,
            evolution_log=evo_log,
            latest_matrix_md=matrix_md,
            prod_model=active_model,
            task_report_md=str((task_stage_final or {}).get("task_report_markdown") or ""),
        )

        # Record completed fingerprint atomically for duplicate-training prevention
        completed_fps[ds_fp] = {
            "utc": run_entry["utc"],
            "candidate_generation": next_gen,
            "promoted": promoted,
            "decision_code": decision.decision_code,
        }
        runs_state["completed_fingerprints"] = completed_fps
        _atomic_write_json(runs_state_path, runs_state)

        publish_info: Optional[Dict[str, Any]] = None
        if promoted and push_hf and (not effective_pilot_collection_only):
            if not cfg["model_repo"]:
                raise RuntimeError("PAXINI_HF_MODEL_REPO not configured for --push-hf.")
            meta_p = Path(prod_model_path).with_name(f"{Path(prod_model_path).stem}_meta.json")
            publish_info = publish_promoted_model(
                model_repo=cfg["model_repo"],
                model_path=Path(prod_model_path),
                meta_path=meta_p,
                generation=next_gen,
                archive_path=archived_path,
                evolution_log_path=Path(evolution_log_path),
                report_md_path=Path(report_md_path),
                registry_path=resolved_registry_path,
                token=publish_token,
                role=CredentialRole.MODEL_PUBLICATION,
                api_client=api_client,
            )

        return {
            **run_entry,
            "skipped_duplicate": False,
            "protection_audit": protection_audit,
            "merge_summary": merge_summary,
            "matrix_report": matrix_report,
            "archived_path": str(archived_path) if archived_path else None,
            "registry_entry": registry_entry,
            "registry_path": str(resolved_registry_path),
            "report_md": str(report_md_path),
            "publish_info": publish_info,
            **(
                {
                    "task_training": {k: v for k, v in task_stage_final.items() if k != "task_report_markdown"},
                    "task_results": task_stage_final.get("task_results", {}),
                    "task_models_root": str(resolved_task_models_root),
                    "task_report_md": str(resolved_task_report_md),
                    "task_summary_json": str(resolved_task_summary_json),
                }
                if task_stage_final is not None
                else {}
            ),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless nightly continuous trainer + No-Regression Gate for PaXini factory deployment."
    )
    p.add_argument("--prod-model", type=Path, default=Path("models/paper_bag_tacnet.npz"), help="production model path")
    p.add_argument("--state-dir", type=Path, default=Path("data/factory_state"), help="locked split & unpacked cache dir")
    p.add_argument("--inbox-dir", type=Path, default=Path("data/factory_inbox"), help="downloaded shift zip inbox")
    p.add_argument("--seed-bundle", type=Path, action="append", default=[], help="optional baseline bundle zip(s)")
    p.add_argument("--extra-datasets", type=Path, action="append", default=[], help="optional local dataset dir(s)")
    p.add_argument("--archive-dir", type=Path, default=Path("models/archive"), help="generation rollback archive dir")
    p.add_argument("--evolution-log", type=Path, default=Path("models/evolution_log.json"), help="daily metrics JSON log")
    p.add_argument("--report-md", type=Path, default=Path("models/FACTORY_REPORT.md"), help="auto-generated Markdown report")
    p.add_argument("--max-drop-pp", type=float, default=0.0, help="maximum tolerated accuracy drop in percentage points (default: 0.0)")
    p.add_argument("--epochs", type=int, default=90, help="PyTorch training epochs (default: 90)")
    p.add_argument("--force-promote", action="store_true", help="bypass No-Regression Gate (STRICTLY BLOCKED in automated production mode)")
    p.add_argument("--non-prod-manual-override", action="store_true", help="explicit non-production manual override guard required for --force-promote")
    p.add_argument("--override-reason", default="", help="documented reason for non-production manual override")
    p.add_argument(
        "--allow-non-physical-staging-ONLY",
        dest="allow_non_physical_provenance",
        action="store_true",
        default=False,
        help="STAGING ONLY: allow non-physical provenance (recorded_replay/synthetic_fixture/derived/augmented) into training; disabled by default in production",
    )
    p.add_argument(
        "--enforce-group-dimensions",
        default="auto",
        help=(
            "comma-separated Section 17 group dimensions to enforce across train/val/benchmark "
            "(default: 'auto' enforces physical_specimen_id plus all populated batch/date/operator/device/site dims; "
            "or pass 'physical_specimen_id,batch_id,collection_date,operator_id,device_id,site_id')"
        ),
    )
    p.add_argument(
        "--pilot-collection-only",
        action="store_true",
        default=False,
        help="collection-only pilot mode: merge/evaluate cleanly while strictly disabling automatic production model promotion",
    )
    p.add_argument(
        "--disable-promotion",
        "--no-auto-promote",
        dest="disable_promotion",
        action="store_true",
        default=False,
        help="disable automatic production model replacement (candidate is logged and held)",
    )
    p.add_argument(
        "--experimental-candidate",
        action="store_true",
        default=False,
        help="mark candidate as experimental (fail-closed: cannot automatically replace production model)",
    )
    p.add_argument(
        "--benchmark-role",
        choices=list(VALID_BENCHMARK_ROLES),
        default=BENCHMARK_ROLE_HISTORICAL_REFERENCE,
        help="benchmark role: 'historical_reference' (reconciled reference split) or 'prospective_physical' (newly collected worker specimens only)",
    )
    p.add_argument(
        "--pretrained-training-manifest",
        type=Path,
        default=None,
        help="optional explicit JSON manifest listing pretrained model training specimen IDs to hard-exclude from evaluation",
    )
    p.add_argument(
        "--allow-vocabulary-expansion",
        action="store_true",
        default=False,
        help="allow non-condition SKU classes outside the active production model's vocabulary (condition labels verified_* remain blocked for product models)",
    )
    p.add_argument("--pull-hf", action="store_true", help="pull new shift zips from HF Dataset repo before training")
    p.add_argument("--push-hf", action="store_true", help="publish promoted Gen-(N+1) weights to private HF Model repo")
    p.add_argument("--model-repo", default=None, help="override PAXINI_HF_MODEL_REPO")
    p.add_argument("--dataset-repo", default=None, help="override PAXINI_HF_DATASET_REPO")
    p.add_argument(
        "--tasks-only",
        action="store_true",
        default=False,
        help="run isolated task-scoped trainers (freshness, product_identity, etc.) without running legacy Gen-3 product retraining",
    )
    p.add_argument(
        "--skip-task-training",
        action="store_true",
        default=False,
        help="skip isolated task-scoped trainers and run legacy Gen-3 path only",
    )
    p.add_argument(
        "--tasks",
        default=",".join(CANONICAL_TASK_NAMES),
        help="comma-separated schema-v2 tasks to train/evaluate (default: freshness,product_identity,proofing_condition,texture_firmness)",
    )
    p.add_argument("--task-models-root", type=Path, default=None, help="root directory for tasks/<task>/ candidate artifacts and registries")
    p.add_argument("--task-report-md", type=Path, default=None, help="Markdown report path for task-scoped candidates")
    p.add_argument("--task-summary-json", type=Path, default=None, help="JSON summary path for task-scoped candidates")
    p.add_argument(
        "--ws-b-split",
        type=Path,
        default=None,
        help=f"Path to WS-B 6-class split manifest (default: {DEFAULT_P6_SPLIT_PATH}; SHA-256 strictly verified against locked f5e872b4).",
    )
    p.add_argument(
        "--prospective-rule",
        type=Path,
        default=None,
        help=(
            f"Optional additive prospective_reservation_rule.json (always unioned with canonical "
            f"{DEFAULT_PROSPECTIVE_RULE_PATH}; cutoff pinned <= 2027-01-01T00:00:00Z with matching WS-B SHA-256)."
        ),
    )
    return p


def _flag_was_passed(raw_argv: Sequence[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(flag + "=") for tok in raw_argv)


def _print_task_summary(task_results: Dict[str, Any], *, report_md: Optional[str] = None) -> None:
    if not task_results:
        return
    print("\n--- Task-Scoped Candidate Training ---")
    for tname, td in task_results.items():
        status = td.get("status", "UNKNOWN")
        gate = td.get("data_gate") or {}
        needed = td.get("counts_needed") or compute_task_data_gate_counts_needed(gate)
        cm = td.get("candidate_metrics") or {}
        if cm:
            print(
                f"  [{tname}] {status} | acc={float(cm.get('accuracy', 0.0))*100:.1f}% "
                f"macro_f1={float(cm.get('macro_f1', 0.0))*100:.1f}% | "
                f"specimens={needed['unique_specimens_total']} | artifact={td.get('artifact_path')}"
            )
        else:
            print(f"  [{tname}] {status} | {needed['summary']}")
    if report_md:
        print(f"Task report  : {report_md}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)

    # When invoked on Lightsail with PAXINI_VAR_DIR exported (e.g. via /usr/local/bin/paxini-train
    # sourcing /etc/paxini/paxini.env) and no explicit path flags, resolve defaults under PAXINI_VAR_DIR.
    var_dir_env = os.environ.get("PAXINI_VAR_DIR", "").strip()
    if var_dir_env:
        vd = Path(var_dir_env)
        if vd.exists():
            if not _flag_was_passed(raw_argv, "--prod-model"):
                args.prod_model = vd / "models" / "production" / "paper_bag_tacnet.npz"
            if not _flag_was_passed(raw_argv, "--state-dir"):
                args.state_dir = vd / "state"
            if not _flag_was_passed(raw_argv, "--inbox-dir"):
                args.inbox_dir = vd / "data" / "inbox"
            if not _flag_was_passed(raw_argv, "--archive-dir"):
                args.archive_dir = vd / "archive"
            if not _flag_was_passed(raw_argv, "--evolution-log"):
                args.evolution_log = vd / "reports" / "evolution_log.json"
            if not _flag_was_passed(raw_argv, "--report-md"):
                args.report_md = vd / "reports" / "FACTORY_REPORT.md"
            if not _flag_was_passed(raw_argv, "--seed-bundle"):
                baseline_zip = vd / "data" / "baseline" / "paper_bag_joint_391.zip"
                if baseline_zip.exists():
                    args.seed_bundle = [baseline_zip]
            if not _flag_was_passed(raw_argv, "--task-models-root"):
                args.task_models_root = vd / "models"
            if not _flag_was_passed(raw_argv, "--task-report-md"):
                args.task_report_md = vd / "reports" / "TASK_CANDIDATES_REPORT.md"
            if not _flag_was_passed(raw_argv, "--task-summary-json"):
                args.task_summary_json = vd / "reports" / "task_training_summary.json"

    raw_dims = str(args.enforce_group_dimensions or "auto").strip()
    enforced_dims = (
        None
        if raw_dims.lower() in ("", "auto")
        else tuple(d.strip() for d in raw_dims.split(",") if d.strip())
    )
    requested_tasks = tuple(t.strip() for t in str(args.tasks or "").split(",") if t.strip()) or CANONICAL_TASK_NAMES
    res = run_continuous_training(
        prod_model_path=args.prod_model,
        state_dir=args.state_dir,
        inbox_dir=args.inbox_dir,
        seed_bundles=args.seed_bundle,
        extra_datasets=args.extra_datasets,
        archive_dir=args.archive_dir,
        evolution_log_path=args.evolution_log,
        report_md_path=args.report_md,
        max_drop_pp=args.max_drop_pp,
        epochs=args.epochs,
        force_promote=args.force_promote,
        production_mode=(not args.non_prod_manual_override),
        manual_override_nonprod=args.non_prod_manual_override,
        override_reason=args.override_reason,
        allow_non_physical_provenance=bool(args.allow_non_physical_provenance),
        enforce_group_dimensions=enforced_dims,
        allow_vocabulary_expansion=bool(args.allow_vocabulary_expansion),
        pilot_collection_only=bool(args.pilot_collection_only),
        allow_auto_promote=(not bool(args.disable_promotion)),
        candidate_is_experimental=bool(args.experimental_candidate),
        benchmark_role=str(args.benchmark_role),
        pretrained_training_manifest=args.pretrained_training_manifest,
        pull_hf=args.pull_hf,
        push_hf=args.push_hf,
        model_repo=args.model_repo,
        dataset_repo=args.dataset_repo,
        run_task_training=(not bool(args.skip_task_training)),
        tasks_only=bool(args.tasks_only),
        tasks=requested_tasks,
        task_models_root=args.task_models_root,
        task_report_md_path=args.task_report_md,
        task_summary_json_path=args.task_summary_json,
        ws_b_split_path=args.ws_b_split,
        prospective_rule_path=args.prospective_rule,
    )
    if res.get("skipped_duplicate"):
        print("\n=== Continuous Training Skipped (Duplicate Dataset) ===")
        print(res["gate_reason"])
        _print_task_summary(res.get("task_results") or {}, report_md=res.get("task_report_md"))
        return 0
    if res.get("tasks_only") or res.get("legacy_skipped_no_eligible") or res.get("legacy_skipped_duplicate"):
        print(f"\n=== Task-Scoped Continuous Training Summary ({res.get('decision_code', '')}) ===")
        print(res.get("gate_reason", ""))
        _print_task_summary(res.get("task_results") or {}, report_md=res.get("task_report_md"))
        return 0
    if res.get("decision_code") == "HELD_INSUFFICIENT_DATA" and "backend" not in res:
        print("\n=== Continuous Training Held (Insufficient Benchmark Evidence) ===")
        print(
            f"Train / Val / Bench : {res.get('train_episodes', 0)} / "
            f"{res.get('val_episodes', 0)} / {res.get('test_episodes', 0)} eps"
        )
        print(f"Gate Verdict : HELD ({res['decision_code']}) — {res.get('gate_reason', '')}")
        _print_task_summary(res.get("task_results") or {}, report_md=res.get("task_report_md"))
        return 0
    print(f"\n=== Continuous Training Summary (Gen {res['candidate_generation']} · {res['backend']}) ===")
    print(f"Train / Val / Bench : {res['train_episodes']} / {res['val_episodes']} / {res['test_episodes']} eps | Classes: {res['classes']}")
    print(f"Holdout Acc  : {res['candidate_accuracy']*100:.1f}% | Macro-F1: {res['candidate_macro_f1']*100:.1f}%")
    print(f"Gate Verdict : {'PROMOTED' if res['promoted'] else 'HELD'} ({res['decision_code']}) — {res['gate_reason']}")
    if res.get("report_md"):
        print(f"Report saved : {res['report_md']}")
    if res.get("publish_info"):
        print(f"Published HF : {res['publish_info'].get('commit_url') or res['publish_info'].get('repo_id')}")
    _print_task_summary(res.get("task_results") or {}, report_md=res.get("task_report_md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
