#!/usr/bin/env python3
"""Offline-vs-Live 4-Model Replay Parity Verification Script.

Feeds real ``independent_val`` episodes from HF dataset
``YiChuLau/paxini-paper-bag-tactile-91hz`` @ ``f5e872b406ffda029930e7fd7c828658adadd386``
(NEVER ``untouched_final_holdout``) through ``paxini-grip compare-models --replay`` and proves:
  a) All 4 models' logits, probabilities, and OOD distances match offline evaluation within <= 1e-5.
  b) Online adaptation is disabled and all model + online state file checksums are byte-identical before vs after.
  c) Raw 91 Hz recordings + explicit ground truth are saved with ``dataset_role == "evaluation_only"``
     and ``exclude_from_training == True``.
  d) A valid Rerun ``.rrd`` recording is produced in headless mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.four_model_compare import (
    DATASET_ROLE_EVALUATION_ONLY,
    DEFAULT_FOUR_MODEL_SPECS,
    DEFAULT_SPLIT_MANIFEST_PATH,
    EVAL_PURPOSE,
    PREPROCESSING_GEN5_RAW,
    compute_file_sha256,
    load_holdout_sha_guard_set,
    load_manifest_specs,
    run_four_model_compare,
    verify_and_load_model_manifest,
)
from paxini_grip.shortcut_defences import apply_shortcut_defences

DEFAULT_HF_SNAPSHOT = Path(
    "/Users/yclau/.cache/paxini-hf-shared/"
    "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/"
    "f5e872b406ffda029930e7fd7c828658adadd386"
)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-snapshot", type=Path, default=DEFAULT_HF_SNAPSHOT)
    ap.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    ap.add_argument("--limit", type=int, default=6, help="Number of independent_val episodes (default: 6 = 1 per class)")
    ap.add_argument("--replay-view", choices=["full", "sim2f-im"], default="sim2f-im")
    ap.add_argument("--eval-dir", type=Path, default=Path("data/eval_recordings/four_model_compare"))
    ap.add_argument("--session-id", default="replay_parity_verification")
    ap.add_argument("--save-rrd", type=Path, default=None)
    args = ap.parse_args(argv)

    rrd_out = args.save_rrd or (args.eval_dir / args.session_id / "four_model_replay_parity.rrd")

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
        session_id=str(args.session_id),
        save_rrd=rrd_out,
        headless=True,
    )

    post_hashes = {k: compute_file_sha256(p) for k, p in watched_files.items()}
    assert post_hashes == pre_hashes, f"Checksum mutation detected! pre={pre_hashes}, post={post_hashes}"
    assert online_state_p.exists() == online_state_existed_before, "Online state file was created/deleted unexpectedly!"

    # Verify .rrd artifact
    assert rrd_out.exists() and rrd_out.stat().st_size > 2000, f"Invalid or empty .rrd file: {rrd_out}"

    # Verify holdout exclusion + storage tags + offline-vs-live parity <= 1e-5 across all 4 models
    holdout_shas = load_holdout_sha_guard_set(args.split_manifest)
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
        assert meta["source_metadata"]["full_episode_raw_tactile_sha256"] not in holdout_shas

        with np.load(ep_rec["npz_path"], allow_pickle=False) as d:
            assert str(d["dataset_role"].item()) == DATASET_ROLE_EVALUATION_ONLY
            assert bool(d["exclude_from_training"].item()) is True
            assert str(d["purpose"].item()) == EVAL_PURPOSE
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"], dtype=np.float32)
            wr = np.array(d["resultant_wrench"], dtype=np.float32)
            met = np.array(d["contact_metrics"], dtype=np.float32) if "contact_metrics" in d.files else None
            fnames = [str(x) for x in d["finger_names"].tolist()]

        for lm in loaded_models:
            mid = lm.record.model_id
            if lm.record.preprocessing_path == PREPROCESSING_GEN5_RAW:
                ep_ref = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
            else:
                ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
                ep_ref = extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=fnames)
            ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward_episode(ep_ref)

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

    report = {
        "status": "PASS",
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
    print("\n=== REPLAY PARITY VERIFICATION REPORT ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
