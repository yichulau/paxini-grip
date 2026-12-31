#!/usr/bin/env python3
"""PAXINI-CES-ML-001 (WS-D): Strictly By-Name Fixed Index-Tip + Middle-Tip Ablation (A–E) on Colab GPU.

Compares 5 candidates on identical grouped splits (EXPLORATORY StratifiedGroupKFold by
physical_specimen_id, or official WS-B splits_latest.json if present; never touching final holdout):
  A: Frozen shipped Gen 5 (models/bakery_tacnet_v2.npz)
  B: Existing strongest-2-finger selection (4F + top-2)
  C: Fixed Index-Tip + Middle-Tip ONLY (strictly by name)
  D: Random missing-finger augmentation (full + random 2F/3F subsets + sensor dropout)
  E: Combined full-sensor + fixed-pair (Index-Tip + Middle-Tip strictly by name)

ALL 2-finger evaluations are explicitly labelled "simulated 2F" and Index-Tip + Middle-Tip
selection is resolved STRICTLY BY NAME from manifest top-level `finger_names` (verified against
real 2-finger runtime canonical ordering ["Index-Tip", "Middle-Tip"]). Fails loudly if any
eligible episode lacks unique named Index-Tip and Middle-Tip.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU-only test environments without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

# ---- Config ----
REPO_DIR = Path(os.environ.get("PAXINI_REPO_DIR", "/content/paxini-grip"))
DRIVE_ROOT = Path(os.environ.get("PAXINI_DRIVE_ROOT", "/content/paxini_ces_ws_d"))
OUT_ROOT = Path(os.environ.get("PAXINI_ABLATION_OUT", str(DRIVE_ROOT / "ablation_ae")))
UNPACKED_SHIFTS_DIR = Path(os.environ.get("PAXINI_UNPACKED_SHIFTS", "/content/unpacked_shifts"))
HF_DATASET_ID = "YiChuLau/paxini-paper-bag-tactile-91hz"
HF_REVISION = os.environ.get("PAXINI_HF_REVISION", "f5e872b406ffda029930e7fd7c828658adadd386")
REV_SHORT = HF_REVISION[:8]

EPOCHS = int(os.environ.get("PAXINI_EPOCHS", "140"))
EARLY_STOP_PATIENCE = int(os.environ.get("PAXINI_EARLY_STOP_PATIENCE", "25"))
SEED = int(os.environ.get("PAXINI_SEED", "42"))
FORCE_RERUN = os.environ.get("PAXINI_FORCE_RERUN", "0") == "1"
WORKERS = int(os.environ.get("PAXINI_EXTRACT_WORKERS", "8"))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from paxini_grip.specimen_eval import extract_episode_utc_raw
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    DEFAULT_BAKERY_SPOKEN_TEMPLATES,
    TACNET_V2_ARCH,
    TACNET_V2_SCHEMA,
    TacNetV2,
    build_torch_tacnet_v2,
    export_torch_tacnet_v2_weights,
    extract_spatial_from_taxels,
)
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from paxini_grip.training_protection import TrainingProtectionError, TrainingProtectionPolicy

CLASSES = list(DEFAULT_BAKERY_JOINT_CLASSES)
if torch is not None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = None

_BYNAME_CACHE_REQUIRED_KEYS: Tuple[str, ...] = (
    "Xp_4f", "Xs_4f", "Xsp_4f",
    "Xp_top", "Xs_top", "Xsp_top",
    "Xp_im", "Xs_im", "Xsp_im",
    "Xp_n01", "Xs_n01", "Xsp_n01",
    "Xp_rand", "Xs_rand", "Xsp_rand",
    "y", "n_fingers_raw", "im_is_01", "top2_eq_im",
    "layouts", "specimen_ids", "device_ids", "session_ids",
)


def resolve_index_middle_by_name(
    finger_names: Sequence[str],
    n_f: int,
    context: str = "",
) -> Tuple[int, int]:
    """Strictly resolve (index_slot, middle_slot) by sensor name. NEVER falls back to [0, 1]."""
    if not finger_names or len(finger_names) != n_f:
        raise ValueError(
            f"STRICT BY-NAME FAIL: missing/mismatched finger_names={list(finger_names)!r} "
            f"for n_f={n_f} ({context})"
        )
    low = [str(x).strip().lower() for x in finger_names]
    idx_matches = [i for i, fn in enumerate(low) if fn == "index-tip" or "index" in fn]
    mid_matches = [i for i, fn in enumerate(low) if fn == "middle-tip" or "middle" in fn]
    if len(idx_matches) != 1 or len(mid_matches) != 1:
        raise ValueError(
            f"STRICT BY-NAME FAIL: episode lacks unique named Index-Tip + Middle-Tip: "
            f"finger_names={list(finger_names)!r} ({context})"
        )
    return (idx_matches[0], mid_matches[0])


def _extract_single_episode_views(
    args: Tuple[str, str, Tuple[str, ...], int, Dict[str, Any], TrainingProtectionPolicy],
) -> Dict[str, Any]:
    """Worker: re-hash decoded arrays against policy, then extract 4F, top-2F, strict by-name I+M, naive [0,1], and random 2F/3F views."""
    sha, npz_path_s, fnames_tuple, ep_seed, rec_template, policy = args
    if not isinstance(policy, TrainingProtectionPolicy):
        raise TrainingProtectionError(
            "run_colab_ablation_ae ABORT: missing TrainingProtectionPolicy in feature extractor."
        )
    with np.load(npz_path_s) as d:
        ts = np.array(d["timestamps_s"])
        tax = np.array(d["tactile_taxels"])
        wr = np.array(d["resultant_wrench"])
        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
    if tax.ndim != 4 or tax.shape[1] < 2:
        raise ValueError(f"Invalid tactile_taxels shape {tax.shape} for {sha} ({npz_path_s})")

    # Re-verify true array SHA-256 hashes directly against policy BEFORE building any features
    computed_raw_sha = compute_raw_tactile_sha256(tax, wr)
    rec_verify = dict(rec_template)
    if sha and computed_raw_sha != sha:
        rec_verify["claimed_raw_tactile_sha256"] = sha
        rec_verify["_raw_sha_mismatch"] = True
    rec_verify["raw_tactile_sha256"] = computed_raw_sha
    act_sha = compute_active_contact_tactile_sha256(tax, wr)
    if act_sha:
        rec_verify["active_contact_tactile_sha256"] = act_sha
    policy.assert_training_allowed(
        [rec_verify],
        context=f"run_colab_ablation_ae.npz:{Path(npz_path_s).name}",
    )

    n_f = int(tax.shape[1])
    fnames = list(fnames_tuple)
    im_pair = resolve_index_middle_by_name(fnames, n_f, context=f"sha={computed_raw_sha[:12]} path={npz_path_s}")

    def _view(idxs: Sequence[int], names: Sequence[str]):
        idx_l = list(idxs)
        ep = extract_episode_tensors(
            ts,
            tax[:, idx_l],
            wr[:, idx_l],
            met[:, idx_l] if met is not None and met.ndim == 3 else None,
            finger_names=list(names),
        )
        xp = np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0)
        return xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)

    # 1. Full native (4F or 3F)
    full_xp, full_xs, full_xsp = _view(list(range(n_f)), fnames)

    # 2. Existing strongest-2F selection (top-2 by peak Fz)
    f_peaks = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
    top2 = sorted(np.argsort(f_peaks)[-2:].tolist())
    top_xp, top_xs, top_xsp = _view(top2, [fnames[i] for i in top2])

    # 3. STRICTLY BY-NAME Index-Tip + Middle-Tip in canonical runtime order ["Index-Tip", "Middle-Tip"]
    im_xp, im_xs, im_xsp = _view([im_pair[0], im_pair[1]], ["Index-Tip", "Middle-Tip"])

    # 4. Naive [0, 1] ONLY for forensic comparison audit (NEVER used in training)
    if list(im_pair) == [0, 1]:
        n01_xp, n01_xs, n01_xsp = im_xp, im_xs, im_xsp
    else:
        n01_xp, n01_xs, n01_xsp = _view([0, 1], [fnames[0], fnames[1]])

    # 5. Deterministic pool of 4 missing-finger subsets (2F & 3F) for Candidate D augmentation
    #    Covers 2F pairs and 3F triples (when n_f >= 4) so GPU training samples real missing-finger views.
    rng = np.random.default_rng(ep_seed)
    cands_2f = [list(c) for c in itertools.combinations(range(n_f), 2)]
    cands_3f = [list(c) for c in itertools.combinations(range(n_f), 3)] if n_f >= 4 else []
    rng.shuffle(cands_2f)
    rng.shuffle(cands_3f)
    chosen_subsets: List[List[int]] = []
    # Pick up to 2 distinct 3F subsets + 2 distinct 2F subsets (or 4 from 2F if n_f == 3)
    for sub in cands_3f[:2]:
        chosen_subsets.append(sub)
    for sub in cands_2f:
        if len(chosen_subsets) >= 4:
            break
        chosen_subsets.append(sub)
    while len(chosen_subsets) < 4:
        chosen_subsets.append(cands_2f[len(chosen_subsets) % len(cands_2f)])

    rand_xp, rand_xs, rand_xsp = [], [], []
    for sub in chosen_subsets:
        rxp, rxs, rxsp = _view(sub, [fnames[i] for i in sub])
        rand_xp.append(rxp)
        rand_xs.append(rxs)
        rand_xsp.append(rxsp)

    return {
        "sha": computed_raw_sha,
        "verified_record": rec_verify,
        "n_f": n_f,
        "layout": "|".join(fnames),
        "im_pair": im_pair,
        "top2_matches_im": set(top2) == set(im_pair),
        "full": (full_xp, full_xs, full_xsp),
        "top2": (top_xp, top_xs, top_xsp),
        "im": (im_xp, im_xs, im_xsp),
        "n01": (n01_xp, n01_xs, n01_xsp),
        "rand": (np.stack(rand_xp), np.stack(rand_xs), np.stack(rand_xsp)),
    }


def _resolve_finger_names_for_verified_npz(
    npz_path: Path,
    sample: Any,
    record: Dict[str, Any],
    manifest_finger_cache: Dict[Path, Tuple[str, ...]],
) -> Tuple[str, ...]:
    """Resolve finger_names strictly from the verified sample or its OWN shift manifest."""
    cand = getattr(getattr(sample, "tensors", None), "finger_names", None) or record.get("finger_names") or ()
    if cand:
        return tuple(str(x) for x in cand)
    for parent in (npz_path.parent, npz_path.parent.parent):
        mp = parent / "manifest.json"
        if mp.exists():
            if mp not in manifest_finger_cache:
                try:
                    man = json.loads(mp.read_text(encoding="utf-8"))
                    manifest_finger_cache[mp] = tuple(str(x) for x in (man.get("finger_names") or ()))
                except Exception:
                    manifest_finger_cache[mp] = ()
            if manifest_finger_cache[mp]:
                return manifest_finger_cache[mp]
    return ()


def build_or_load_byname_cache(
    *,
    out_root: Optional[Path] = None,
    drive_root: Optional[Path] = None,
    unpacked_shifts_dir: Optional[Path] = None,
    force_rerun: Optional[bool] = None,
    workers: Optional[int] = None,
    ws_b_split_path: Optional[Path | str] = None,
    prospective_rule_path: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # ALWAYS load and verify protection policy FIRST (even before checking Drive caches!)
    policy = TrainingProtectionPolicy.load(
        ws_b_split_path=ws_b_split_path,
        prospective_rule_path=prospective_rule_path,
    )

    eff_out_root = Path(out_root) if out_root is not None else OUT_ROOT
    eff_drive_root = Path(drive_root) if drive_root is not None else DRIVE_ROOT
    eff_unpacked_dir = Path(unpacked_shifts_dir) if unpacked_shifts_dir is not None else UNPACKED_SHIFTS_DIR
    eff_force_rerun = FORCE_RERUN if force_rerun is None else bool(force_rerun)
    eff_workers = WORKERS if workers is None else int(workers)

    cache_npz = eff_out_root / f"features_byname_{REV_SHORT}_v1.npz"
    manifest_json = eff_out_root / f"manifest_byname_{REV_SHORT}_v1.json"
    if (cache_npz.exists() or manifest_json.exists()) and not eff_force_rerun:
        if not (cache_npz.exists() and manifest_json.exists()):
            raise TrainingProtectionError(
                f"run_colab_ablation_ae ABORT: incomplete feature cache ({cache_npz} / {manifest_json}) "
                f"cannot prove its contents are safe. Delete the stale cache or rerun with PAXINI_FORCE_RERUN=1."
            )
        print(f"Loading and verifying strictly-by-name feature cache from {cache_npz} ...")
        try:
            with np.load(cache_npz, allow_pickle=True) as d:
                data = {k: d[k] for k in d.files}
            man = json.loads(manifest_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TrainingProtectionError(
                f"run_colab_ablation_ae ABORT: corrupt feature cache or manifest at {cache_npz}: {exc}"
            ) from exc
        policy.verify_feature_cache(
            data,
            man,
            context="run_colab_ablation_ae.cache",
            required_array_keys=_BYNAME_CACHE_REQUIRED_KEYS,
            allow_eval_episodes=False,
        )
        return data, man

    t0 = time.time()
    # Discover all unpacked shift manifest dirs (reuse /content/unpacked_shifts or unpack from HF cache)
    tmp_ctx = None
    if eff_unpacked_dir.exists() and any(eff_unpacked_dir.rglob("manifest.json")):
        ds_dirs = sorted(mp.parent for mp in eff_unpacked_dir.rglob("manifest.json"))
        print(f"Reusing {len(ds_dirs)} already-unpacked manifests in {eff_unpacked_dir} (0 re-download).")
    else:
        hf_dir = eff_drive_root / "hf_cache" / REV_SHORT
        shift_zips = sorted(hf_dir.glob("shifts/**/*.zip"))
        if not shift_zips:
            raise FileNotFoundError(f"No cached HF shift zips in {hf_dir} and no {eff_unpacked_dir}")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="paxini_ae_unpack_")
        unpacked = Path(tmp_ctx.name)
        ds_dirs = []
        for zp in shift_zips:
            out_d = unpacked / zp.parent.name / zp.stem
            out_d.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(out_d)
            for mp in sorted(out_d.rglob("manifest.json")):
                ds_dirs.append(mp.parent)
        print(f"Unpacked {len(ds_dirs)} manifests from cached HF zips in {time.time() - t0:.1f}s.")

    try:
        print("Running load_task_samples_from_dataset_dirs (strict physical provenance + protection filter) ...")
        samples, _ = load_task_samples_from_dataset_dirs(
            ds_dirs,
            allow_non_physical_provenance=False,
            protection_policy=policy,
            protection_mode="filter",
        )
        policy.assert_training_allowed(
            samples,
            record_getter=lambda s: s.record,
            context="run_colab_ablation_ae.loaded_samples",
            require_non_empty=True,
        )

        ep_shas: List[str] = []
        y_l: List[int] = []
        specimen_ids: List[str] = []
        device_ids: List[str] = []
        session_ids: List[str] = []
        work_items: List[Tuple[str, str, Tuple[str, ...], int, Dict[str, Any], TrainingProtectionPolicy]] = []
        manifest_finger_cache: Dict[Path, Tuple[str, ...]] = {}

        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            if not (em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible")):
                continue
            key = f"{r.get('product_identity')}|{r.get('freshness')}"
            sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
            if key not in CLASSES or not sha:
                continue
            vp = r.get("_verified_npz_path")
            if not vp or not Path(str(vp)).exists():
                raise TrainingProtectionError(
                    f"run_colab_ablation_ae ABORT: sample sha={sha[:12]} missing _verified_npz_path "
                    f"(refusing unverified manifest.json SHA lookup)."
                )
            verified_npz = Path(str(vp))
            ep_fn = _resolve_finger_names_for_verified_npz(verified_npz, s, r, manifest_finger_cache)
            ep_idx = len(ep_shas)
            ep_shas.append(sha)
            y_l.append(CLASSES.index(key))
            specimen_ids.append(str(r.get("physical_specimen_id") or sha))
            device_ids.append(str(r.get("device_id") or r.get("station_id") or r.get("device_pseudonym") or "unknown"))
            session_ids.append(str(r.get("session_id") or r.get("shift_id") or "unknown"))
            work_items.append((sha, str(verified_npz), ep_fn, SEED + ep_idx, dict(r), policy))

        if not work_items:
            raise TrainingProtectionError(
                "run_colab_ablation_ae ABORT: 0 eligible allowed historical training episodes remain."
            )
        y = np.array(y_l, dtype=np.int64)

        print(f"Extracting strictly-by-name views for {len(work_items)} episodes using {eff_workers} workers ...")
        t_ext = time.time()
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            rows = list(ex.map(_extract_single_episode_views, work_items, chunksize=32))
        print(f"Extracted all views in {time.time() - t_ext:.1f}s (0 missing Index-Tip + Middle-Tip).")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    verified_records = [r["verified_record"] for r in rows]
    policy.assert_training_allowed(
        verified_records,
        context="run_colab_ablation_ae.pre_cache_save",
        require_non_empty=True,
    )

    Xp_4f = np.stack([r["full"][0] for r in rows])
    Xs_4f = np.stack([r["full"][1] for r in rows])
    Xsp_4f = np.stack([r["full"][2] for r in rows])

    Xp_top = np.stack([r["top2"][0] for r in rows])
    Xs_top = np.stack([r["top2"][1] for r in rows])
    Xsp_top = np.stack([r["top2"][2] for r in rows])

    Xp_im = np.stack([r["im"][0] for r in rows])
    Xs_im = np.stack([r["im"][1] for r in rows])
    Xsp_im = np.stack([r["im"][2] for r in rows])

    Xp_n01 = np.stack([r["n01"][0] for r in rows])
    Xs_n01 = np.stack([r["n01"][1] for r in rows])
    Xsp_n01 = np.stack([r["n01"][2] for r in rows])

    Xp_rand = np.stack([r["rand"][0] for r in rows])    # (N, 4, 40)
    Xs_rand = np.stack([r["rand"][1] for r in rows])    # (N, 4, 6, 64)
    Xsp_rand = np.stack([r["rand"][2] for r in rows])   # (N, 4, 10, 85)

    n_fingers_raw = np.array([r["n_f"] for r in rows], dtype=np.int64)
    layouts = [r["layout"] for r in rows]
    im_is_01 = np.array([list(r["im_pair"]) == [0, 1] for r in rows], dtype=bool)
    top2_eq_im = np.array([bool(r["top2_matches_im"]) for r in rows], dtype=bool)
    verified_ep_shas = [str(vr.get("raw_tactile_sha256") or "").strip().lower() for vr in verified_records]
    active_contact_shas = [str(vr.get("active_contact_tactile_sha256") or "").strip().lower() for vr in verified_records]
    batch_ids = [str(vr.get("batch_id") or "").strip() for vr in verified_records]
    recorded_utcs = [str(extract_episode_utc_raw(vr) or "").strip() for vr in verified_records]
    episode_ids = [str(vr.get("episode_id") or f"ep_{i:04d}").strip() for i, vr in enumerate(verified_records)]
    episode_roles = ["train"] * len(verified_records)

    cache_arrays: Dict[str, Any] = {
        "Xp_4f": Xp_4f, "Xs_4f": Xs_4f, "Xsp_4f": Xsp_4f,
        "Xp_top": Xp_top, "Xs_top": Xs_top, "Xsp_top": Xsp_top,
        "Xp_im": Xp_im, "Xs_im": Xs_im, "Xsp_im": Xsp_im,
        "Xp_n01": Xp_n01, "Xs_n01": Xs_n01, "Xsp_n01": Xsp_n01,
        "Xp_rand": Xp_rand, "Xs_rand": Xs_rand, "Xsp_rand": Xsp_rand,
        "y": y, "n_fingers_raw": n_fingers_raw,
        "im_is_01": im_is_01, "top2_eq_im": top2_eq_im,
        "layouts": np.array(layouts, dtype=object),
        "specimen_ids": np.array(specimen_ids, dtype=object),
        "device_ids": np.array(device_ids, dtype=object),
        "session_ids": np.array(session_ids, dtype=object),
        "ep_shas": np.array(verified_ep_shas, dtype=object),
        "active_contact_shas": np.array(active_contact_shas, dtype=object),
        "batch_ids": np.array(batch_ids, dtype=object),
        "recorded_utcs": np.array(recorded_utcs, dtype=object),
        "episode_ids": np.array(episode_ids, dtype=object),
        "episode_roles": np.array(episode_roles, dtype=object),
    }

    tp_attest = policy.build_feature_cache_attestation(
        cache_arrays,
        records=verified_records,
        episode_roles=episode_roles,
        context="run_colab_ablation_ae.build_cache",
    )

    eff_out_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **cache_arrays)

    ds_fp = hashlib.sha256(",".join(sorted(verified_ep_shas)).encode("utf-8")).hexdigest()
    manifest = {
        "hf_dataset": HF_DATASET_ID,
        "hf_revision": HF_REVISION,
        "dataset_sha256_fingerprint": ds_fp,
        "preprocessing_version": "tacnet_v2_byname_ablation_ae_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_episodes": int(len(y)),
        "unique_specimen_ids": int(len(set(specimen_ids))),
        "class_counts": {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))},
        "finger_counts": {str(k): int(v) for k, v in Counter(n_fingers_raw.tolist()).items()},
        "device_counts": dict(Counter(device_ids)),
        "sensor_layout_counts": dict(Counter(layouts)),
        "episodes_where_index_middle_is_not_01": int((~im_is_01).sum()),
        "episodes_where_top2_equals_index_middle": int(top2_eq_im.sum()),
        "strict_byname_verified_all_episodes": True,
        "training_protection": tp_attest,
    }
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved audited by-name cache -> {cache_npz} | fingerprint={ds_fp}")
    return cache_arrays, manifest


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(targets, dtype=np.int64)
    if len(yt) < 10:
        return 1.0
    def _nll(t):
        s = z / max(float(t), 1e-3)
        s = s - s.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.sum(np.exp(s), axis=1) + 1e-12) - s[np.arange(len(yt)), yt]))
    res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    s = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-3)
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_full_metrics(logits: np.ndarray, targets: np.ndarray, temp: float = 1.0) -> Dict[str, Any]:
    if len(targets) == 0:
        return {"status": "UNKNOWN (0 samples)"}
    probs = softmax_np(logits, temp)
    preds = probs.argmax(axis=1)
    j_acc = float(accuracy_score(targets, preds))
    j_f1 = float(f1_score(targets, preds, average="macro"))
    p_sku = np.stack([probs[:, 0] + probs[:, 1], probs[:, 2] + probs[:, 3], probs[:, 4] + probs[:, 5]], axis=1)
    p_fr = np.stack([probs[:, 0] + probs[:, 2] + probs[:, 4], probs[:, 1] + probs[:, 3] + probs[:, 5]], axis=1)
    sku_acc = float(accuracy_score(targets // 2, p_sku.argmax(axis=1)))
    blind_fr_acc = float(accuracy_score(targets % 2, p_fr.argmax(axis=1)))
    known_fr = np.array([
        0 if probs[i, 2 * (targets[i] // 2)] >= probs[i, 2 * (targets[i] // 2) + 1] else 1
        for i in range(len(targets))
    ])
    known_fr_acc = float(accuracy_score(targets % 2, known_fr))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0))))
    onehot = np.eye(probs.shape[1])[targets]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = probs.max(axis=1)
    correct = (preds == targets).astype(np.float64)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    cov_curve = {}
    for thr in (0.50, 0.60, 0.70, 0.80, 0.90):
        m_thr = conf >= thr
        cov_curve[f"{thr:.2f}"] = {
            "coverage": round(float(m_thr.mean()), 4),
            "acc": round(float(correct[m_thr].mean()), 4) if np.any(m_thr) else "UNKNOWN",
            "n_accepted": int(m_thr.sum()),
        }
    cov80 = conf >= 0.80
    acc_cov80 = float(correct[cov80].mean()) if np.any(cov80) else None
    return {
        "n": int(len(targets)),
        "joint_6class_acc": round(j_acc, 4),
        "joint_6class_macro_f1": round(j_f1, 4),
        "blind_3sku_acc": round(sku_acc, 4),
        "blind_freshness_acc": round(blind_fr_acc, 4),
        "known_sku_freshness_acc": round(known_fr_acc, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "coverage_at_conf80": round(float(cov80.mean()), 4),
        "acc_at_conf80": round(acc_cov80, 4) if acc_cov80 is not None else "UNKNOWN",
        "accuracy_vs_coverage": cov_curve,
    }


def _fit_norm_stats(Xp_tr, Xs_tr, Xsp_tr):
    pm = Xp_tr.mean(axis=0).astype(np.float32)
    ps = np.maximum(Xp_tr.std(axis=0), 1e-4).astype(np.float32)
    sm = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
    ss = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-4).astype(np.float32)
    spm = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
    sps = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-4).astype(np.float32)
    return (pm, ps, sm, ss, spm, sps)


def _norm_apply(Xp, Xs, Xsp, st):
    pm, ps, sm, ss, spm, sps = st
    return (
        np.clip((Xp - pm) / ps, -8.0, 8.0).astype(np.float32),
        np.clip((Xs - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32),
        np.clip((Xsp - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32),
    )


def measure_numpy_latency_ms(model: TacNetV2, Xp, Xs, Xsp, max_n: int = 256) -> float:
    n = min(len(Xp), max_n)
    t0 = time.perf_counter()
    for i in range(n):
        model.forward(Xp[i], Xs[i], Xsp[i])
    return round((time.perf_counter() - t0) * 1000.0 / max(n, 1), 4)


def main() -> None:
    if torch is None or F is None:
        raise ImportError("PyTorch is required to run Colab A-E GPU ablation training.")
    policy = TrainingProtectionPolicy.load()
    for sub in ["artifacts", "checkpoints", "results"]:
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)
    run_start_utc = datetime.now(timezone.utc).isoformat()
    print("=== A–E FIXED INDEX-TIP + MIDDLE-TIP (BY NAME) GPU ABLATION ===")
    print(f"Start UTC: {run_start_utc}")
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {props.total_memory / 1e9:.2f} GB")
    print(f"Output dir: {OUT_ROOT} | Epochs: {EPOCHS} | EarlyStop patience: {EARLY_STOP_PATIENCE}")

    data, manifest = build_or_load_byname_cache()
    policy.verify_feature_cache(
        data,
        manifest,
        context="run_colab_ablation_ae.main",
        required_array_keys=_BYNAME_CACHE_REQUIRED_KEYS,
        allow_eval_episodes=False,
    )
    Xp_4f, Xs_4f, Xsp_4f = data["Xp_4f"], data["Xs_4f"], data["Xsp_4f"]
    Xp_top, Xs_top, Xsp_top = data["Xp_top"], data["Xs_top"], data["Xsp_top"]
    Xp_im, Xs_im, Xsp_im = data["Xp_im"], data["Xs_im"], data["Xsp_im"]
    Xp_n01, Xs_n01, Xsp_n01 = data["Xp_n01"], data["Xs_n01"], data["Xsp_n01"]
    Xp_rand, Xs_rand, Xsp_rand = data["Xp_rand"], data["Xs_rand"], data["Xsp_rand"]
    y = data["y"]
    n_fingers_raw = data["n_fingers_raw"]
    im_is_01 = data["im_is_01"]
    specimen_ids = [str(x) for x in data["specimen_ids"].tolist()]
    ep_shas = [str(x) for x in data["ep_shas"].tolist()]

    print("Manifest summary:", json.dumps({
        "total_episodes": manifest["total_episodes"],
        "unique_specimen_ids": manifest["unique_specimen_ids"],
        "dataset_sha256_fingerprint": manifest["dataset_sha256_fingerprint"],
        "sensor_layout_counts": manifest["sensor_layout_counts"],
        "episodes_where_index_middle_is_not_01": manifest["episodes_where_index_middle_is_not_01"],
        "episodes_where_top2_equals_index_middle": manifest["episodes_where_top2_equals_index_middle"],
    }, indent=2))

    # Grouped splits (WS-B official if present, else EXPLORATORY StratifiedGroupKFold by physical_specimen_id)
    wsb_splits_path = DRIVE_ROOT / "splits_latest.json"
    final_holdout_mask = np.zeros(len(y), dtype=bool)
    if wsb_splits_path.exists():
        sp_data = json.loads(wsb_splits_path.read_text(encoding="utf-8"))
        SPLIT_PROTOCOL = f"WS-B_OFFICIAL ({sp_data.get('version', 'unknown')})"
        holdout_shas = set(s.lower() for s in sp_data.get("final_holdout_shas", []))
        for i, sha in enumerate(ep_shas):
            if sha.lower() in holdout_shas:
                final_holdout_mask[i] = True
        fold_map = sp_data.get("fold_by_sha", {})
        eval_idx = np.where(~final_holdout_mask)[0]
        fold_ids = np.array([int(fold_map.get(ep_shas[i].lower(), -1)) for i in eval_idx])
        unique_folds = sorted([f for f in set(fold_ids.tolist()) if f >= 0])
        FOLDS = [(eval_idx[fold_ids != f], eval_idx[fold_ids == f]) for f in unique_folds]
    else:
        SPLIT_PROTOCOL = "EXPLORATORY (pre-WS-B provisional 5-fold StratifiedGroupKFold by physical_specimen_id)"
        sgkf = StratifiedGroupKFold(n_splits=5)
        FOLDS = list(sgkf.split(np.zeros(len(y)), y, specimen_ids))
    EVAL_MASK = ~final_holdout_mask
    ev = np.where(EVAL_MASK)[0]
    print(f"Split protocol: {SPLIT_PROTOCOL} | eval episodes={len(ev)} | folds={len(FOLDS)}")

    RESULTS: Dict[str, Any] = {}

    # =========================================================================
    # CANDIDATE A: Frozen Shipped Gen 5 (models/bakery_tacnet_v2.npz)
    # =========================================================================
    a_res_path = OUT_ROOT / "results" / f"A_{REV_SHORT}.json"
    if a_res_path.exists() and not FORCE_RERUN and "accuracy_vs_coverage" in json.loads(a_res_path.read_text(encoding="utf-8")).get("metrics_4f", {}):
        RESULTS["A"] = json.loads(a_res_path.read_text(encoding="utf-8"))
        print("Loaded cached A (A_frozen_gen5)")
    else:
        print("\n--- Running Candidate A: Frozen Shipped Gen 5 ---")
        g5 = TacNetV2.load(REPO_DIR / "models/bakery_tacnet_v2.npz")
        t_g5 = float(g5.temperature[0]) if hasattr(g5, "temperature") else 1.0

        def _eval_np(model: TacNetV2, Xp, Xs, Xsp):
            t_s = time.perf_counter()
            outs = [model.forward(Xp[i], Xs[i], Xsp[i]) for i in range(len(Xp))]
            ms = round((time.perf_counter() - t_s) * 1000.0 / max(len(Xp), 1), 4)
            lgs = np.stack([o[0] for o in outs], axis=0)
            ood_dists = np.array([float(o[3]) for o in outs], dtype=np.float64)
            ood_flags = np.array([bool(o[4]) for o in outs], dtype=bool)
            return lgs, ms, ood_dists, ood_flags

        lg_a_4f, lat_a_4f, ood_d_4f, ood_f_4f = _eval_np(g5, Xp_4f[ev], Xs_4f[ev], Xsp_4f[ev])
        lg_a_top, lat_a_top, ood_d_top, ood_f_top = _eval_np(g5, Xp_top[ev], Xs_top[ev], Xsp_top[ev])
        lg_a_im, lat_a_im, ood_d_im, ood_f_im = _eval_np(g5, Xp_im[ev], Xs_im[ev], Xsp_im[ev])
        lg_a_n01, _, _, _ = _eval_np(g5, Xp_n01[ev], Xs_n01[ev], Xsp_n01[ev])

        m_a_4f = compute_full_metrics(lg_a_4f, y[ev], temp=t_g5)
        m_a_top = compute_full_metrics(lg_a_top, y[ev], temp=t_g5)
        m_a_im = compute_full_metrics(lg_a_im, y[ev], temp=t_g5)
        m_a_n01 = compute_full_metrics(lg_a_n01, y[ev], temp=t_g5)

        non01_mask = ~im_is_01[ev]
        forensic_non01 = {}
        if np.any(non01_mask):
            forensic_non01 = {
                "n": int(non01_mask.sum()),
                "g5_4f_acc": compute_full_metrics(lg_a_4f[non01_mask], y[ev][non01_mask], temp=t_g5)["joint_6class_acc"],
                "g5_sim2f_top2_acc": compute_full_metrics(lg_a_top[non01_mask], y[ev][non01_mask], temp=t_g5)["joint_6class_acc"],
                "g5_naive01_thumb_index_acc": compute_full_metrics(lg_a_n01[non01_mask], y[ev][non01_mask], temp=t_g5)["joint_6class_acc"],
                "g5_true_index_middle_acc": compute_full_metrics(lg_a_im[non01_mask], y[ev][non01_mask], temp=t_g5)["joint_6class_acc"],
            }

        RESULTS["A"] = {
            "candidate": "A",
            "name": "A_frozen_gen5",
            "description": "Frozen shipped Gen 5 (models/bakery_tacnet_v2.npz)",
            "split_protocol": SPLIT_PROTOCOL,
            "dataset_revision": HF_REVISION,
            "dataset_sha256_fingerprint": manifest["dataset_sha256_fingerprint"],
            "independent_specimens": int(len(set(specimen_ids[i] for i in ev))),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "metrics_4f": m_a_4f,
            "metrics_simulated_2f_index_middle_byname": m_a_im,
            "metrics_simulated_2f_strongest_top2": m_a_top,
            "ood_metrics": {
                "ood_threshold": round(float(g5.ood_threshold[0]), 4),
                "id_false_alarm_rate_4f": round(float(ood_f_4f.mean()), 4),
                "id_false_alarm_rate_sim2f_im": round(float(ood_f_im.mean()), 4),
                "id_false_alarm_rate_sim2f_top2": round(float(ood_f_top.mean()), 4),
                "id_mahalanobis_p50_sim2f_im": round(float(np.percentile(ood_d_im, 50)), 4),
                "id_mahalanobis_p95_sim2f_im": round(float(np.percentile(ood_d_im, 95)), 4),
            },
            "forensic_simulated_2f_naive01_all": m_a_n01,
            "forensic_thumb_index_middle_ring_subset": forensic_non01,
            "cpu_latency_ms_4f": lat_a_4f,
            "cpu_latency_ms_sim2f": lat_a_im,
            "pytorch_numpy_max_abs_diff": 0.0,
            "artifact_npz": str(REPO_DIR / "models/bakery_tacnet_v2.npz"),
        }
        a_res_path.write_text(json.dumps(RESULTS["A"], indent=2), encoding="utf-8")
        print(
            f"A DONE | 4F={m_a_4f['joint_6class_acc']} (F1={m_a_4f['joint_6class_macro_f1']}) | "
            f"sim2F(I+M by-name)={m_a_im['joint_6class_acc']} (F1={m_a_im['joint_6class_macro_f1']}) | "
            f"sim2F(top2)={m_a_top['joint_6class_acc']} | naive01={m_a_n01['joint_6class_acc']} | "
            f"OOD_FAR(I+M)={RESULTS['A']['ood_metrics']['id_false_alarm_rate_sim2f_im']} | lat={lat_a_im}ms"
        )
        if forensic_non01:
            print("  Forensic Thumb+Index+Middle+Ring subset:", forensic_non01)

    # =========================================================================
    # SHARED GPU TRAINER FOR CANDIDATES B, C, D, E
    # =========================================================================
    counts = np.bincount(y[ev], minlength=len(CLASSES)).astype(np.float32)
    n_present = max(int((counts > 0).sum()), 1)
    cw = np.where(counts > 0, counts.sum() / np.maximum(counts * n_present, 1.0), 0.0).astype(np.float32)
    cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)

    def train_ablation_candidate(
        cid: str,
        name: str,
        description: str,
        mode: str,
    ) -> Dict[str, Any]:
        res_path = OUT_ROOT / "results" / f"{cid}_{REV_SHORT}.json"
        if res_path.exists() and not FORCE_RERUN:
            r = json.loads(res_path.read_text(encoding="utf-8"))
            print(f"Loaded cached {cid} ({name})")
            return r

        t_start = time.time()
        start_utc = datetime.now(timezone.utc).isoformat()
        print(f"\n--- Running Candidate {cid}: {name} (mode={mode}) | start={start_utc} ---")

        oof_4f = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        oof_top = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        oof_im = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        fold_telemetry: List[Dict[str, Any]] = []

        def _assemble_views(tr_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if mode == "B_strongest_top2":
                # Existing strongest-2F selection strategy: 4F + strongest-2F
                xp = np.concatenate([Xp_4f[tr_idx], Xp_top[tr_idx]], axis=0)
                xs = np.concatenate([Xs_4f[tr_idx], Xs_top[tr_idx]], axis=0)
                xsp = np.concatenate([Xsp_4f[tr_idx], Xsp_top[tr_idx]], axis=0)
                yt = np.concatenate([y[tr_idx], y[tr_idx]], axis=0)
            elif mode == "C_fixed_im_only":
                # Fixed Index-Tip + Middle-Tip (strictly by name) ONLY
                xp, xs, xsp, yt = Xp_im[tr_idx], Xs_im[tr_idx], Xsp_im[tr_idx], y[tr_idx]
            elif mode == "D_random_missing":
                # Full native + 4 pre-extracted random 2F/3F missing-finger subsets per episode
                n_r = Xp_rand.shape[1]
                xp_parts = [Xp_4f[tr_idx]] + [Xp_rand[tr_idx, k] for k in range(n_r)]
                xs_parts = [Xs_4f[tr_idx]] + [Xs_rand[tr_idx, k] for k in range(n_r)]
                xsp_parts = [Xsp_4f[tr_idx]] + [Xsp_rand[tr_idx, k] for k in range(n_r)]
                y_parts = [y[tr_idx]] * (1 + n_r)
                xp = np.concatenate(xp_parts, axis=0)
                xs = np.concatenate(xs_parts, axis=0)
                xsp = np.concatenate(xsp_parts, axis=0)
                yt = np.concatenate(y_parts, axis=0)
            elif mode == "E_combined_full_plus_im":
                # Combined full-sensor (4F/3F) + fixed-pair (Index-Tip + Middle-Tip strictly by name)
                xp = np.concatenate([Xp_4f[tr_idx], Xp_im[tr_idx]], axis=0)
                xs = np.concatenate([Xs_4f[tr_idx], Xs_im[tr_idx]], axis=0)
                xsp = np.concatenate([Xsp_4f[tr_idx], Xsp_im[tr_idx]], axis=0)
                yt = np.concatenate([y[tr_idx], y[tr_idx]], axis=0)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            return xp, xs, xsp, yt

        def _fit_one(tr_idx: np.ndarray, va_idx: Optional[np.ndarray], fold_label: str, seed_offset: int):
            torch.manual_seed(SEED + seed_offset)
            np.random.seed(SEED + seed_offset)

            Xp_tr, Xs_tr, Xsp_tr, y_tr = _assemble_views(tr_idx)
            st = _fit_norm_stats(Xp_tr, Xs_tr, Xsp_tr)
            xp_n, xs_n, xsp_n = _norm_apply(Xp_tr, Xs_tr, Xsp_tr, st)

            xp_t = torch.from_numpy(xp_n).to(DEVICE)
            xs_t = torch.from_numpy(xs_n).to(DEVICE)
            xsp_t = torch.from_numpy(xsp_n).to(DEVICE)
            y_t = torch.from_numpy(y_tr).to(DEVICE)

            model = build_torch_tacnet_v2(len(CLASSES)).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

            if va_idx is not None:
                vx4 = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_4f[va_idx], Xs_4f[va_idx], Xsp_4f[va_idx], st)]
                vx_im = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_im[va_idx], Xs_im[va_idx], Xsp_im[va_idx], st)]
                vx_top = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_top[va_idx], Xs_top[va_idx], Xsp_top[va_idx], st)]
                vy_t = torch.from_numpy(y[va_idx]).to(DEVICE)

            best_val_loss = float("inf")
            best_ep = 0
            best_sd = None
            no_imp = 0
            n_tot = len(y_tr)
            bs = 128
            use_dropout_aug = (mode == "D_random_missing")
            use_jitter = mode in ("C_fixed_im_only", "D_random_missing", "E_combined_full_plus_im")

            f_t0 = time.time()
            last_tr_loss = float("nan")
            last_val_loss = float("nan")

            for ep in range(EPOCHS):
                model.train()
                perm = torch.randperm(n_tot, device=DEVICE)
                ep_loss_sum = 0.0
                ep_batches = 0
                for i in range(0, n_tot, bs):
                    idx = perm[i : i + bs]
                    if len(idx) < 4:
                        continue
                    bxp, bxs, bxsp, by = xp_t[idx], xs_t[idx], xsp_t[idx], y_t[idx]
                    if use_jitter:
                        scale = 1.0 + 0.08 * torch.randn((len(idx), 1), device=DEVICE)
                        bxp = bxp * scale + 0.04 * torch.randn_like(bxp)
                        bxs = bxs * scale.unsqueeze(-1) + 0.03 * torch.randn_like(bxs)
                        bxsp = bxsp * scale.unsqueeze(-1) + 0.03 * torch.randn_like(bxsp)
                    if use_dropout_aug:
                        # Sensor/taxel dropout simulating missing/weak finger channels
                        sp_mask = (torch.rand((len(idx), 1, bxsp.shape[2]), device=DEVICE) > 0.15).float()
                        bxsp = bxsp * sp_mask
                        phys_mask = (torch.rand_like(bxp) > 0.08).float()
                        bxp = bxp * phys_mask
                    lg, _ = model(bxp, bxs, bxsp)
                    loss = F.cross_entropy(lg, by, weight=cw_t, label_smoothing=0.05)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    ep_loss_sum += float(loss.item())
                    ep_batches += 1
                sched.step()
                last_tr_loss = ep_loss_sum / max(ep_batches, 1)

                if va_idx is not None and (ep >= 20 or ep == EPOCHS - 1):
                    model.eval()
                    with torch.no_grad():
                        if mode == "C_fixed_im_only":
                            vlg, _ = model(*vx_im)
                            vloss = float(F.cross_entropy(vlg, vy_t).item())
                        elif mode == "B_strongest_top2":
                            vlg4, _ = model(*vx4)
                            vlgt, _ = model(*vx_top)
                            vloss = 0.5 * float(F.cross_entropy(vlg4, vy_t).item()) + 0.5 * float(F.cross_entropy(vlgt, vy_t).item())
                        else:
                            vlg4, _ = model(*vx4)
                            vlg2, _ = model(*vx_im)
                            vloss = 0.5 * float(F.cross_entropy(vlg4, vy_t).item()) + 0.5 * float(F.cross_entropy(vlg2, vy_t).item())
                    last_val_loss = vloss
                    if vloss < best_val_loss - 1e-4:
                        best_val_loss = vloss
                        best_ep = ep + 1
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= EARLY_STOP_PATIENCE:
                            break

                if (ep + 1) % 35 == 0 or ep == EPOCHS - 1:
                    elapsed = time.time() - f_t0
                    eta = elapsed * (EPOCHS - (ep + 1)) / max(ep + 1, 1)
                    print(
                        f"  [{cid} {fold_label}] ep {ep+1:3d}/{EPOCHS} | "
                        f"train_loss={last_tr_loss:.4f} | val_loss={last_val_loss:.4f} | "
                        f"best={best_val_loss:.4f}@ep{best_ep} | elapsed={elapsed:.1f}s | eta={eta:.1f}s"
                    )

            if best_sd is not None:
                model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})
            model.eval()
            return model, st, {
                "fold": fold_label,
                "final_epoch": ep + 1,
                "best_epoch": best_ep,
                "final_train_loss": round(last_tr_loss, 4),
                "best_val_loss": round(best_val_loss, 4) if np.isfinite(best_val_loss) else None,
                "seconds": round(time.time() - f_t0, 2),
            }

        # OOF Mahalanobis OOD false-alarm rate (strictly out-of-fold per split!)
        ood_d_oof_4f = np.zeros(len(y), dtype=np.float64)
        ood_d_oof_im = np.zeros(len(y), dtype=np.float64)
        ood_thr_oof_list = []

        for fi, (tr, va) in enumerate(FOLDS):
            m, st, tel = _fit_one(tr, va, fold_label=f"fold{fi+1}/{len(FOLDS)}", seed_offset=fi)
            fold_telemetry.append(tel)
            with torch.no_grad():
                # Fit fold OOD statistics strictly on training embeddings
                nx_tr_4 = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_4f[tr], Xs_4f[tr], Xsp_4f[tr], st)]
                nx_tr_im = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_im[tr], Xs_im[tr], Xsp_im[tr], st)]
                z_tr = np.concatenate([m(*nx_tr_4)[1].cpu().numpy(), m(*nx_tr_im)[1].cpu().numpy()], axis=0)
                y_tr_ood = np.concatenate([y[tr], y[tr]], axis=0)
                dim_f = z_tr.shape[1]
                mus_f = np.zeros((len(CLASSES), dim_f), dtype=np.float64)
                cent_f = []
                for c in range(len(CLASSES)):
                    mc = y_tr_ood == c
                    if np.any(mc):
                        mus_f[c] = z_tr[mc].mean(axis=0)
                        cent_f.append(z_tr[mc] - mus_f[c])
                diffs_f = np.concatenate(cent_f, axis=0)
                cov_f = (diffs_f.T @ diffs_f) / max(len(diffs_f) - 1, 1)
                sh_f = 0.15 * float(np.trace(cov_f) / max(dim_f, 1) + 1e-6)
                inv_cov_f = np.linalg.inv(cov_f + sh_f * np.eye(dim_f))

                def _maha(z_arr):
                    z64 = z_arr.astype(np.float64)
                    # (N, C, D)
                    df = z64[:, None, :] - mus_f[None, :, :]
                    d2 = np.einsum("ncd,de,nce->nc", df, inv_cov_f, df)
                    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))

                # Evaluate OOF logits & OOF Mahalanobis distances
                for arrs, buf, d_buf in [
                    ((Xp_4f[va], Xs_4f[va], Xsp_4f[va]), oof_4f, ood_d_oof_4f),
                    ((Xp_top[va], Xs_top[va], Xsp_top[va]), oof_top, None),
                    ((Xp_im[va], Xs_im[va], Xsp_im[va]), oof_im, ood_d_oof_im),
                ]:
                    nx = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(*arrs, st)]
                    lg_v, z_v = m(*nx)
                    buf[va] = lg_v.cpu().numpy()
                    if d_buf is not None:
                        d_buf[va] = _maha(z_v.cpu().numpy())
                ood_thr_oof_list.append(float(np.percentile(_maha(z_tr), 98) * 1.35))

        # Temperature calibration on OOF logits (never touching final holdout)
        if mode == "C_fixed_im_only":
            temp = fit_temperature(oof_im[ev], y[ev])
        elif mode == "B_strongest_top2":
            temp = fit_temperature(np.concatenate([oof_4f[ev], oof_top[ev]], axis=0), np.concatenate([y[ev], y[ev]], axis=0))
        else:
            temp = fit_temperature(np.concatenate([oof_4f[ev], oof_im[ev]], axis=0), np.concatenate([y[ev], y[ev]], axis=0))

        m_4f = compute_full_metrics(oof_4f[ev], y[ev], temp=temp)
        m_im = compute_full_metrics(oof_im[ev], y[ev], temp=temp)
        m_top = compute_full_metrics(oof_top[ev], y[ev], temp=temp)

        # Fit final deployable pure-NumPy model on all EVAL_MASK (strictly excluding final holdout)
        final_m, final_st, final_tel = _fit_one(ev, None, fold_label="final_all_eval", seed_offset=999)
        pm, ps, sm, ss, spm, sps = final_st
        with torch.no_grad():
            nx_im = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_im[ev], Xs_im[ev], Xsp_im[ev], final_st)]
            lg_im_pt, z_im_pt = final_m(*nx_im)
            lg_im_pt_np = lg_im_pt.cpu().numpy()

            nx_4f = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_4f[ev], Xs_4f[ev], Xsp_4f[ev], final_st)]
            lg_4f_pt, z_4f_pt = final_m(*nx_4f)
            lg_4f_pt_np = lg_4f_pt.cpu().numpy()
            z_all = np.concatenate([z_4f_pt.cpu().numpy(), z_im_pt.cpu().numpy()], axis=0)
            y_all = np.concatenate([y[ev], y[ev]], axis=0)

        dim = z_all.shape[1]
        centroids = np.zeros((len(CLASSES), dim), dtype=np.float32)
        centered = []
        for c in range(len(CLASSES)):
            mc = y_all == c
            if np.any(mc):
                centroids[c] = z_all[mc].mean(axis=0)
                centered.append(z_all[mc] - centroids[c])
        diffs = np.concatenate(centered, axis=0)
        cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
        shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
        inv_cov = np.linalg.inv(cov + shrink * np.eye(dim)).astype(np.float32)
        # Calibrate OOD threshold using unseen OOF 98th percentile (matches Gen 5 unseen-calibrated policy)
        ood_thr_unseen_p98 = float(np.percentile(np.concatenate([ood_d_oof_4f[ev], ood_d_oof_im[ev]]), 98))
        ood_thr = ood_thr_unseen_p98

        weights = export_torch_tacnet_v2_weights(
            final_m,
            phys_mean=pm, phys_std=ps, seq_mean=sm, seq_std=ss, sp_mean=spm, sp_std=sps,
            temperature=temp, class_centroids=centroids, ood_inv_cov=inv_cov, ood_threshold=ood_thr,
        )
        meta = {
            "schema": TACNET_V2_SCHEMA,
            "architecture": TACNET_V2_ARCH,
            "model_generation": 6,
            "candidate_id": cid,
            "candidate_name": name,
            "split_protocol": SPLIT_PROTOCOL,
            "dataset_revision": HF_REVISION,
            "dataset_sha256_fingerprint": manifest["dataset_sha256_fingerprint"],
            "total_episodes": int(len(ev)),
            "holdout_accuracy": m_im["joint_6class_acc"],
            "class_names": CLASSES,
            "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
            "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
            "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
            "metrics": {
                "4f": m_4f,
                "simulated_2f_index_middle_byname": m_im,
                "simulated_2f_strongest_top2": m_top,
                "temperature": round(temp, 4),
                "ood_threshold_unseen_p98": round(ood_thr, 4),
            },
        }
        np_model = TacNetV2(weights=weights, meta=meta)

        # PyTorch <-> NumPy parity check on BOTH 4F and simulated 2F (Index+Middle by name) in strict FP32
        n_chk = min(64, len(ev))
        final_m_cpu = final_m.to("cpu").eval()
        with torch.no_grad():
            nx4_cpu = [torch.from_numpy(a) for a in _norm_apply(Xp_4f[ev[:n_chk]], Xs_4f[ev[:n_chk]], Xsp_4f[ev[:n_chk]], final_st)]
            nxim_cpu = [torch.from_numpy(a) for a in _norm_apply(Xp_im[ev[:n_chk]], Xs_im[ev[:n_chk]], Xsp_im[ev[:n_chk]], final_st)]
            lg_4f_fp32 = final_m_cpu(*nx4_cpu)[0].numpy()
            lg_im_fp32 = final_m_cpu(*nxim_cpu)[0].numpy()
        diff_4f = max(float(np.max(np.abs(np_model.forward(Xp_4f[ev[i]], Xs_4f[ev[i]], Xsp_4f[ev[i]])[0] - lg_4f_fp32[i]))) for i in range(n_chk))
        diff_im = max(float(np.max(np.abs(np_model.forward(Xp_im[ev[i]], Xs_im[ev[i]], Xsp_im[ev[i]])[0] - lg_im_fp32[i]))) for i in range(n_chk))
        max_diff = max(diff_4f, diff_im)
        assert max_diff < 1e-3, f"PyTorch<->NumPy export parity failed for {cid}: 4F={diff_4f}, IM={diff_im}"

        lat_4f = measure_numpy_latency_ms(np_model, Xp_4f[ev], Xs_4f[ev], Xsp_4f[ev])
        lat_im = measure_numpy_latency_ms(np_model, Xp_im[ev], Xs_im[ev], Xsp_im[ev])

        out_npz = OUT_ROOT / "artifacts" / f"bakery_tacnet_{name}_{REV_SHORT}.npz"
        np_model.save(out_npz)
        np.savez_compressed(
            OUT_ROOT / "checkpoints" / f"oof_{cid}_{REV_SHORT}.npz",
            oof_4f=oof_4f, oof_top=oof_top, oof_im=oof_im,
            ood_d_oof_4f=ood_d_oof_4f, ood_d_oof_im=ood_d_oof_im,
            temp=np.array([temp]),
        )

        ood_metrics = {
            "ood_threshold_unseen_p98": round(ood_thr, 4),
            "ood_far_4f_at_21_33": round(float((ood_d_oof_4f[ev] > 21.3335).mean()), 4),
            "ood_far_sim2f_im_at_21_33": round(float((ood_d_oof_im[ev] > 21.3335).mean()), 4),
            "ood_far_4f_at_unseen_p98": round(float((ood_d_oof_4f[ev] > ood_thr).mean()), 4),
            "ood_far_sim2f_im_at_unseen_p98": round(float((ood_d_oof_im[ev] > ood_thr).mean()), 4),
            "ood_oof_p50_sim2f_im": round(float(np.percentile(ood_d_oof_im[ev], 50)), 4),
            "ood_oof_p95_sim2f_im": round(float(np.percentile(ood_d_oof_im[ev], 95)), 4),
            "ood_oof_p98_sim2f_im": round(float(np.percentile(ood_d_oof_im[ev], 98)), 4),
        }

        res = {
            "candidate": cid,
            "name": name,
            "description": description,
            "split_protocol": SPLIT_PROTOCOL,
            "dataset_revision": HF_REVISION,
            "dataset_sha256_fingerprint": manifest["dataset_sha256_fingerprint"],
            "independent_specimens": int(len(set(specimen_ids[i] for i in ev))),
            "train_start_utc": start_utc,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "train_seconds": round(time.time() - t_start, 2),
            "temperature": round(temp, 4),
            "pytorch_numpy_max_abs_diff": float(max_diff),
            "pytorch_numpy_diff_4f": float(diff_4f),
            "pytorch_numpy_diff_sim2f_im": float(diff_im),
            "cpu_latency_ms_4f": lat_4f,
            "cpu_latency_ms_sim2f": lat_im,
            "artifact_npz": str(out_npz),
            "fold_telemetry": fold_telemetry,
            "final_fit_telemetry": final_tel,
            "ood_metrics": ood_metrics,
            "metrics_4f": m_4f,
            "metrics_simulated_2f_index_middle_byname": m_im,
            "metrics_simulated_2f_strongest_top2": m_top,
        }
        res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"{cid} DONE ({res['train_seconds']}s) | "
            f"4F={m_4f['joint_6class_acc']} (F1={m_4f['joint_6class_macro_f1']}) | "
            f"sim2F(I+M by-name)={m_im['joint_6class_acc']} (F1={m_im['joint_6class_macro_f1']}) | "
            f"sim2F(top2)={m_top['joint_6class_acc']} | parity={max_diff:.2e} | lat={lat_im}ms"
        )
        return res

    RESULTS["B"] = train_ablation_candidate(
        "B", "B_strongest_top2",
        "TacNetV2 trained on existing strongest-2-finger selection (4F + top-2)",
        mode="B_strongest_top2",
    )
    RESULTS["C"] = train_ablation_candidate(
        "C", "C_fixed_index_middle",
        "TacNetV2 trained exclusively on fixed Index-Tip + Middle-Tip (strictly by name)",
        mode="C_fixed_im_only",
    )
    RESULTS["D"] = train_ablation_candidate(
        "D", "D_random_missing_finger",
        "TacNetV2 trained with random missing-finger augmentation (full + random 2F/3F subsets + sensor dropout)",
        mode="D_random_missing",
    )
    RESULTS["E"] = train_ablation_candidate(
        "E", "E_combined_full_plus_im",
        "TacNetV2 trained on combined full-sensor (native) + fixed Index-Tip + Middle-Tip (strictly by name)",
        mode="E_combined_full_plus_im",
    )

    # Pick best trained fixed-pair candidate (by simulated 2F Index+Middle joint 6-class acc, tie-break Macro-F1 then 4F)
    trained_ids = ["B", "C", "D", "E"]
    best_cid = max(
        trained_ids,
        key=lambda c: (
            RESULTS[c]["metrics_simulated_2f_index_middle_byname"]["joint_6class_acc"],
            RESULTS[c]["metrics_simulated_2f_index_middle_byname"]["joint_6class_macro_f1"],
            RESULTS[c]["metrics_4f"]["joint_6class_acc"],
        ),
    )
    best_src_npz = Path(RESULTS[best_cid]["artifact_npz"])
    best_src_meta = best_src_npz.with_name(f"{best_src_npz.stem}_meta.json")
    best_dst_npz = OUT_ROOT / "best_fixed_pair_tacnet_v2.npz"
    best_dst_meta = OUT_ROOT / "best_fixed_pair_tacnet_v2_meta.json"
    best_dst_npz.write_bytes(best_src_npz.read_bytes())
    best_dst_meta.write_bytes(best_src_meta.read_bytes())

    # Write machine-readable & markdown leaderboard
    summary_payload = {
        "experiment": "PAXINI-CES-ML-001_WS-D_Ablation_A_to_E_Fixed_Index_Middle_ByName",
        "run_start_utc": run_start_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "split_protocol": SPLIT_PROTOCOL,
        "manifest": manifest,
        "best_fixed_pair_candidate": best_cid,
        "best_fixed_pair_artifact": str(best_dst_npz),
        "results": RESULTS,
    }
    lb_json = OUT_ROOT / f"leaderboard_ablation_ae_{REV_SHORT}.json"
    lb_md = OUT_ROOT / f"leaderboard_ablation_ae_{REV_SHORT}.md"
    lb_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    lines = [
        f"# PAXINI-CES-ML-001 — A–E Fixed `Index-Tip + Middle-Tip` (Strictly By Name) GPU Ablation ({REV_SHORT})",
        f"- **Protocol:** {SPLIT_PROTOCOL}",
        f"- **HF Revision:** `{HF_REVISION}` | **SHA-256 Fingerprint:** `{manifest['dataset_sha256_fingerprint']}`",
        f"- **Episodes:** `{manifest['total_episodes']}` (`{manifest['unique_specimen_ids']}` unique specimen IDs) | **0 genuine 2F episodes — ALL 2F metrics below are `simulated 2F`**",
        f"- **Best Fixed-Pair Candidate:** **`{best_cid}` (`{RESULTS[best_cid]['name']}`)** -> exported to `{best_dst_npz.name}`",
        "",
        "| Cand | Strategy | 4F Joint / F1 | 4F 3-SKU / BlindFr / KnownFr | Simulated 2F (I+M by-name) Joint / F1 | Sim-2F (I+M) 3-SKU / BlindFr / KnownFr | Simulated 2F (Top-2) Joint / F1 | Sim-2F (I+M) ECE / Brier / NLL | CPU ms | Parity |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ["A", "B", "C", "D", "E"]:
        r = RESULTS[cid]
        m4 = r["metrics_4f"]
        mim = r["metrics_simulated_2f_index_middle_byname"]
        mtop = r["metrics_simulated_2f_strongest_top2"]
        par = f"{r['pytorch_numpy_max_abs_diff']:.2e}" if cid != "A" else "N/A (frozen)"
        lines.append(
            f"| **{cid}** | {r['name']} | "
            f"{m4['joint_6class_acc']} / {m4['joint_6class_macro_f1']} | "
            f"{m4['blind_3sku_acc']} / {m4['blind_freshness_acc']} / {m4['known_sku_freshness_acc']} | "
            f"**{mim['joint_6class_acc']} / {mim['joint_6class_macro_f1']}** | "
            f"{mim['blind_3sku_acc']} / {mim['blind_freshness_acc']} / {mim['known_sku_freshness_acc']} | "
            f"{mtop['joint_6class_acc']} / {mtop['joint_6class_macro_f1']} | "
            f"{mim['ece']} / {mim['brier']} / {mim['nll']} | "
            f"{r['cpu_latency_ms_sim2f']} | {par} |"
        )
    lb_text = "\n".join(lines) + "\n"
    lb_md.write_text(lb_text, encoding="utf-8")
    print("\n" + lb_text)
    print(f"A–E ABLATION COMPLETE! All results & artifacts saved under {OUT_ROOT}")


if __name__ == "__main__":
    main()
