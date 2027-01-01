#!/usr/bin/env python3
"""Offline-vs-Live 4-Model Replay Parity Verification Script (True HF 4F Round 2 Reference).

Feeds real ``independent_val`` episodes from HF dataset
``YiChuLau/paxini-paper-bag-tactile-91hz`` @ ``f5e872b406ffda029930e7fd7c828658adadd386``
(NEVER ``untouched_final_holdout``) through ``paxini-grip compare-models --replay`` and proves:
  a) All 4 models' logits, probabilities, and OOD distances match independent offline Round 2
     evaluation (``_view_raw`` for Gen 5; ``_view_def`` with full-4F ``apply_shortcut_defences``
     BEFORE I+M slicing for B'/C'/E') directly on the ORIGINAL HF 4F zip arrays within ``<= 1e-5``.
     (NEVER reloads the runner's own saved episodes to compare against themselves!)
  b) Online adaptation is disabled and all model + online state file checksums are byte-identical before vs after.
  c) Raw 91 Hz recordings + explicit ground truth are saved with ``dataset_role == "evaluation_only"``
     and ``exclude_from_training == True``.
  d) A valid Rerun ``.rrd`` recording is produced in headless mode.
  e) Optional ``--full-val-audit`` evaluates all 475 ``independent_val`` episodes on both ``full`` (4F)
     and ``sim2f-im`` views and compares against sidecar ``_meta.json`` reported accuracies.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.episode_qc import compute_raw_tactile_sha256
from paxini_grip.four_model_compare import (
    DATASET_ROLE_EVALUATION_ONLY,
    DEFAULT_FOUR_MODEL_SPECS,
    DEFAULT_SPLIT_MANIFEST_PATH,
    EVAL_PURPOSE,
    PREPROCESSING_GEN5_RAW,
    compute_file_sha256,
    load_holdout_sha_guard_set,
    load_independent_val_episodes_from_hf_snapshot,
    load_manifest_specs,
    evaluate_single_model_on_pinch,
    run_four_model_compare,
    verify_and_load_model_manifest,
)
from paxini_grip.shortcut_defences import apply_shortcut_defences, resolve_index_middle_strict

DEFAULT_HF_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "paxini-hf-shared"
    / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
    / "snapshots"
    / "f5e872b406ffda029930e7fd7c828658adadd386"
)


def _load_original_hf_episodes_by_sha(
    hf_snapshot_dir: Path,
    target_shas: Sequence[str],
    split_manifest_path: Path,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], List[str], str]]:
    """Independently read ORIGINAL raw 4F arrays directly from HF shift zips (NEVER from runner outputs)."""
    holdout_shas, _ = load_holdout_sha_guard_set(split_manifest_path)
    part = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    by_sha_meta = {str(ep["raw_tactile_sha256"]): ep for ep in part["splits"]["independent_val"]}
    wanted = set(target_shas)
    for sha in wanted:
        assert sha not in holdout_shas, f"HARD GUARD: {sha} is in untouched_final_holdout!"
        assert sha in by_sha_meta, f"{sha} not in independent_val!"

    wanted_dates = {str(by_sha_meta[s].get("first_date_dir", "")) for s in wanted if by_sha_meta[s].get("first_date_dir")}
    shifts_root = hf_snapshot_dir / "shifts"
    date_dirs = sorted([d for d in shifts_root.iterdir() if d.is_dir()])
    prioritized = [d for d in date_dirs if d.name in wanted_dates] + [d for d in date_dirs if d.name not in wanted_dates]

    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], List[str], str]] = {}
    for ddir in prioritized:
        if len(out) == len(wanted):
            break
        for zpath in sorted(ddir.glob("*.zip")):
            if len(out) == len(wanted):
                break
            with zipfile.ZipFile(zpath, "r") as zf:
                for member in zf.namelist():
                    if not member.endswith(".npz"):
                        continue
                    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as d:
                        if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                            continue
                        tax = np.array(d["tactile_taxels"])
                        wr = np.array(d["resultant_wrench"])
                        sha = compute_raw_tactile_sha256(tax, wr)
                        if sha not in wanted or sha in out:
                            continue
                        ts = np.array(d["timestamps_s"])
                        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
                        ep_info = by_sha_meta[sha]
                        fnames = list(ep_info["finger_names"])
                        out[sha] = (ts, tax, wr, met, fnames, str(ep_info["joint_class"]))
                        if len(out) == len(wanted):
                            break
    assert len(out) == len(wanted), f"Missing {len(wanted) - len(out)} original HF episodes"
    return out


def _round2_offline_reference(
    *,
    preprocessing_path: str,
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    met: Optional[np.ndarray],
    fnames: Sequence[str],
    replay_view: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Round 2 ``_view_raw`` / ``_view_def`` reference from ``75d1214d:scripts/run_colab_round2_verified.py``."""
    n_f = int(tax.shape[1])
    if replay_view == "sim2f-im":
        idxs = resolve_index_middle_strict(fnames, n_f, ctx="round2_ref")
        names = [str(fnames[i]) for i in idxs]
    else:
        idxs = list(range(n_f))
        names = list(fnames)

    if preprocessing_path == PREPROCESSING_GEN5_RAW:
        ep = extract_episode_tensors(
            ts,
            tax[:, idxs],
            wr[:, idxs],
            met[:, idxs] if (met is not None and met.ndim == 3) else None,
            finger_names=names,
        )
    else:
        # Exact Round 2 `_view_def`: shortcut defences on FULL 4F FIRST, slice AFTER!
        ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
        ep = extract_episode_tensors(ts_c, tax_c[:, idxs], wr_c[:, idxs], None, finger_names=names)

    xp = np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0)
    return xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)


def run_full_val_accuracy_audit(hf_snapshot: Path, split_manifest: Path) -> Dict[str, Any]:
    """Evaluate all 475 independent_val episodes on full 4F and sim2f-im and compare to sidecar meta accuracies."""
    t0 = time.perf_counter()
    loaded_models = verify_and_load_model_manifest(load_manifest_specs())
    eps_full = load_independent_val_episodes_from_hf_snapshot(
        hf_snapshot, split_manifest_path=split_manifest, limit=None, replay_view="full"
    )
    eps_im = load_independent_val_episodes_from_hf_snapshot(
        hf_snapshot, split_manifest_path=split_manifest, limit=None, replay_view="sim2f-im"
    )
    n_total = len(eps_full)
    assert n_total == 475 and len(eps_im) == 475, f"Expected 475 independent_val episodes, got {n_total}/{len(eps_im)}"

    audit: Dict[str, Any] = {"n_independent_val": n_total, "models": {}}
    for lm in loaded_models:
        mid = lm.record.model_id
        corr_4f = 0
        corr_im = 0
        for p_full, p_im in zip(eps_full, eps_im):
            ev_4f = evaluate_single_model_on_pinch(p_full, lm)
            ev_im = evaluate_single_model_on_pinch(p_im, lm)
            if ev_4f.raw_argmax_class == p_full.ground_truth_label:
                corr_4f += 1
            if ev_im.raw_argmax_class == p_im.ground_truth_label:
                corr_im += 1
        acc_4f = round(corr_4f / n_total, 4)
        acc_im = round(corr_im / n_total, 4)
        sidecar_metrics = lm.model.metrics or {}
        ref_4f = sidecar_metrics.get("primary_6class_4f", {}).get("joint_acc")
        ref_im = sidecar_metrics.get("primary_6class_sim2f_im", {}).get("joint_acc")
        audit["models"][mid] = {
            "live_numpy_4f_joint_acc": acc_4f,
            "sidecar_4f_joint_acc": ref_4f,
            "diff_4f_acc": (round(abs(acc_4f - float(ref_4f)), 4) if ref_4f is not None else None),
            "live_numpy_sim2f_im_joint_acc": acc_im,
            "sidecar_sim2f_im_joint_acc": ref_im,
            "diff_sim2f_im_acc": (round(abs(acc_im - float(ref_im)), 4) if ref_im is not None else None),
        }
    audit["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return audit


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-snapshot", type=Path, default=DEFAULT_HF_SNAPSHOT)
    ap.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    ap.add_argument("--limit", type=int, default=6, help="Number of independent_val episodes (default: 6 = 1 per class)")
    ap.add_argument("--replay-view", choices=["full", "sim2f-im"], default="sim2f-im")
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval_recordings/four_model_compare"))
    ap.add_argument("--session-id", default=None, help="Explicit unique session ID (defaults to unique UTC timestamp)")
    ap.add_argument("--save-rrd", type=Path, default=None)
    ap.add_argument(
        "--full-val-audit",
        action="store_true",
        help="Also run 475-episode independent_val accuracy sanity check against sidecar _meta.json",
    )
    args = ap.parse_args(argv)

    session_id = args.session_id or (
        f"replay_parity_{args.replay_view}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}"
    )
    rrd_out = args.save_rrd or (args.eval_dir / session_id / "four_model_replay_parity.rrd")

    # Files that MUST remain byte-identical before vs after
    watched_files: Dict[str, Path] = {}
    for spec in DEFAULT_FOUR_MODEL_SPECS:
        watched_files[f"{spec.model_id}:npz"] = spec.npz_path
        if spec.meta_path is not None:
            watched_files[f"{spec.model_id}:meta"] = spec.meta_path
    online_state_p = Path("models/bakery_tacnet_v2_online_state.npz")
    if online_state_p.exists():
        watched_files["gen5_online_state"] = online_state_p
    cal_env_p = Path("scripts/gen5_bread_envelopes.json")
    if cal_env_p.exists():
        watched_files["gen5_bread_envelopes"] = cal_env_p

    pre_hashes = {k: compute_file_sha256(p) for k, p in watched_files.items()}
    online_state_existed_before = online_state_p.exists()

    result = run_four_model_compare(
        replay_paths=[args.hf_snapshot],
        replay_limit=int(args.limit),
        replay_view=str(args.replay_view),
        split_manifest_path=args.split_manifest,
        eval_dir=args.eval_dir,
        session_id=session_id,
        save_rrd=rrd_out,
        headless=True,
    )

    post_hashes = {k: compute_file_sha256(p) for k, p in watched_files.items()}
    assert post_hashes == pre_hashes, f"Checksum mutation detected! pre={pre_hashes}, post={post_hashes}"
    assert online_state_p.exists() == online_state_existed_before, "Online state file was created/deleted unexpectedly!"
    assert rrd_out.exists() and rrd_out.stat().st_size > 2000, f"Invalid or empty .rrd file: {rrd_out}"

    # Load ORIGINAL raw 4F episodes directly from HF shift zips (NOT from saved ep_XXXX.npz!)
    holdout_shas, _ = load_holdout_sha_guard_set(args.split_manifest)
    ep_shas = [str(ep["raw_tactile_sha256"]) for ep in result["episodes"]]
    orig_by_sha = _load_original_hf_episodes_by_sha(args.hf_snapshot, ep_shas, args.split_manifest)

    loaded_models = verify_and_load_model_manifest(load_manifest_specs())
    max_diffs: Dict[str, Dict[str, float]] = {
        lm.record.model_id: {"logits": 0.0, "probs": 0.0, "ood_distance": 0.0}
        for lm in loaded_models
    }

    manifest = json.loads(Path(result["session_manifest"]).read_text(encoding="utf-8"))
    assert manifest["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
    assert manifest["exclude_from_training"] is True
    assert manifest["purpose"] == EVAL_PURPOSE
    assert manifest["online_adaptation_enabled"] is False

    for ep_rec in result["episodes"]:
        meta = json.loads(Path(ep_rec["meta_path"]).read_text(encoding="utf-8"))
        assert meta["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
        assert meta["exclude_from_training"] is True
        assert meta["purpose"] == EVAL_PURPOSE
        assert meta["ground_truth_label"] is not None
        assert meta["source_metadata"]["split_bucket"] == "independent_val"
        orig_sha = str(meta["source_metadata"]["full_episode_raw_tactile_sha256"])
        assert orig_sha not in holdout_shas
        assert orig_sha == str(ep_rec["raw_tactile_sha256"])

        with np.load(ep_rec["npz_path"], allow_pickle=False) as d_saved:
            assert str(d_saved["dataset_role"].item()) == DATASET_ROLE_EVALUATION_ONLY
            assert bool(d_saved["exclude_from_training"].item()) is True
            assert str(d_saved["purpose"].item()) == EVAL_PURPOSE

        # Reference strictly from ORIGINAL HF 4F arrays via Round 2 _view_raw / _view_def!
        ts_orig, tax_orig, wr_orig, met_orig, fnames_orig, gt_orig = orig_by_sha[orig_sha]
        assert gt_orig == meta["ground_truth_label"]

        for lm in loaded_models:
            mid = lm.record.model_id
            xp, xs, xsp = _round2_offline_reference(
                preprocessing_path=lm.record.preprocessing_path,
                ts=ts_orig,
                tax=tax_orig,
                wr=wr_orig,
                met=met_orig,
                fnames=fnames_orig,
                replay_view=str(args.replay_view),
            )
            ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward(xp, xs, xsp)

            got = ep_rec["model_outputs"][mid]
            d_logits = float(np.max(np.abs(np.array(got["raw_logits"]) - ref_logits)))
            got_probs = np.array([got["raw_probabilities"][c] for c in lm.model.class_names])
            d_probs = float(np.max(np.abs(got_probs - ref_probs)))
            d_ood = abs(float(got["ood_distance"]) - float(ref_ood))

            max_diffs[mid]["logits"] = max(max_diffs[mid]["logits"], d_logits)
            max_diffs[mid]["probs"] = max(max_diffs[mid]["probs"], d_probs)
            max_diffs[mid]["ood_distance"] = max(max_diffs[mid]["ood_distance"], d_ood)

            assert d_logits <= 1e-5, f"{mid} logits parity failed: {d_logits}"
            assert d_probs <= 1e-5, f"{mid} probs parity failed: {d_probs}"
            assert d_ood <= 1e-5, f"{mid} ood_distance parity failed: {d_ood}"

    report: Dict[str, Any] = {
        "status": "PASS",
        "reference_source": "ORIGINAL_HF_4F_ZIPS_ROUND2_VIEW_RAW_AND_VIEW_DEF",
        "episodes_verified": len(result["episodes"]),
        "replay_view": str(args.replay_view),
        "session_dir": result["session_dir"],
        "session_manifest": result["session_manifest"],
        "rrd_path": str(rrd_out),
        "rrd_size_bytes": int(rrd_out.stat().st_size),
        "checksum_invariance_verified": True,
        "watched_file_checksums": post_hashes,
        "max_abs_diff_per_model": max_diffs,
    }
    if args.full_val_audit:
        report["full_475_independent_val_audit"] = run_full_val_accuracy_audit(
            args.hf_snapshot, args.split_manifest
        )

    print("\n=== REPLAY PARITY VERIFICATION REPORT ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
