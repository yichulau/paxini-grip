#!/usr/bin/env python3
"""PAXINI-CES-ML-001 (WS-D) Round 2 on VERIFIED WS-B Batch/Calibration-Disjoint Splits (Colab L4 GPU).

Protocol & Safety Guarantees:
  1. Verifies SHA-256 of `partition_6class_conservative_f5e872b4.json` ==
     `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282` (commit bcf34fa6).
  2. HARD GUARD: NEVER extracts, trains, calibrates, or scores on `untouched_final_holdout` (440 eps).
  3. Mandatory Shortcut Defences:
     (a) Per-episode calibration-baseline subtraction (lowest-Fz resting baseline median per taxel & wrench).
     (b) Removal of contact-free / resting frames before feature extraction + recomputed contact metrics.
     (c) Zero-contact ablation test BEFORE vs AFTER defences on Specimen-CV and Batch-Disjoint splits.
  4. Strict by-name `Index-Tip` + `Middle-Tip` sensor selection from top-level `manifest["finger_names"]`
     (matches 73f33f8; NEVER falls back to positional [0, 1]).
  5. Evaluates:
     - Primary: Conservative 6-Class (`train` 890 -> `independent_val` 475)
     - Co-Primary: Strict Batch/Date/Calibration-Disjoint 4-Class (`train` 674 -> `independent_val` 403)
     - Secondary (historical comparison only): Specimen-ID 5-Fold CV on non-holdout clean episodes (1,365)
     - Frozen Gen 5 audit on `independent_val` (475) with exact pre-cutoff overlap vs post-cutoff breakdown
     - Fair retrained baseline `A_prime` (exact Gen 5 recipe from scripts/train_tacnet_v2.py)
     - Candidates `B'`–`E'` BOTH `from_scratch` (exact Gen 5 recipe) AND `finetune_gen5` (warm-started)
     - Open-set rejection on 20 synthetic empty-pinch probes + held-out Sim-2F I+M bread retention
     - Deployable `.npz` exports with embedded `model_banner`, canonical `model_sha256`, sidecar `_meta.json`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

# ---- Paths & Constants ----
REPO_DIR = Path(os.environ.get("PAXINI_REPO_DIR", "/content/paxini-grip"))
DRIVE_ROOT = Path(os.environ.get("PAXINI_DRIVE_ROOT", "/content/paxini_ces_ws_d"))
OUT_ROOT = Path(os.environ.get("PAXINI_ROUND2_VERIFIED_OUT", str(DRIVE_ROOT / "round2_verified")))
SPLITS_DIR = Path(os.environ.get("PAXINI_SPLITS_DIR", str(OUT_ROOT / "splits")))
UNPACKED_SHIFTS_DIR = Path(os.environ.get("PAXINI_UNPACKED_SHIFTS", "/content/unpacked_shifts"))

P6_PATH = SPLITS_DIR / "partition_6class_conservative_f5e872b4.json"
P4_PATH = SPLITS_DIR / "partition_4class_strict_batch_disjoint_f5e872b4.json"
EXPECTED_P6_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"

HF_DATASET_ID = "YiChuLau/paxini-paper-bag-tactile-91hz"
HF_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"
REV_SHORT = HF_REVISION[:8]

SEED = int(os.environ.get("PAXINI_SEED", "42"))
EPOCHS = int(os.environ.get("PAXINI_EPOCHS", "140"))
SWA_START = int(os.environ.get("PAXINI_SWA_START", "110"))
WORKERS = int(os.environ.get("PAXINI_EXTRACT_WORKERS", "8"))
FORCE_RERUN = os.environ.get("PAXINI_FORCE_RERUN", "0") == "1"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    DEFAULT_BAKERY_SPOKEN_TEMPLATES,
    REQUIRED_V2_WEIGHT_KEYS,
    TACNET_V2_ARCH,
    TACNET_V2_SCHEMA,
    TacNetV2,
    build_torch_tacnet_v2,
    export_torch_tacnet_v2_weights,
    load_tactile_model,
)

# Exact FP32 parity on Ada Lovelace L4 (disable TF32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES_6 = list(DEFAULT_BAKERY_JOINT_CLASSES)
CLASSES_4 = [
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "white_sandwich_bread|verified_stale",
]
CLASSES_4_INDICES_IN_6 = [CLASSES_6.index(c) for c in CLASSES_4]  # [0, 1, 2, 5]

for sub in ["artifacts", "exports", "results", "curves"]:
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Hashing, Banner, and Export Verification
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_model_sha256(weights_map: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(REQUIRED_V2_WEIGHT_KEYS):
        arr = np.ascontiguousarray(np.asarray(weights_map[k], dtype=np.float32))
        h.update(k.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


def compute_ws_a_backbone_fingerprint(np_model: TacNetV2) -> str:
    """Matches WS-A's TacNetV2.backbone_fingerprint() contract for cross-branch verification."""
    h = hashlib.sha256()
    h.update(b"paxini_backbone:TacNetV2\x00")
    header = json.dumps(
        {
            "model_type": "TacNetV2",
            "schema": str(np_model.schema),
            "architecture": str(np_model.architecture),
            "model_generation": int(np_model.model_generation),
            "class_names": list(np_model.class_names),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    h.update(f"header:{len(header)}:".encode("ascii"))
    h.update(header)
    for k in REQUIRED_V2_WEIGHT_KEYS:
        arr = np.ascontiguousarray(np.asarray(getattr(np_model, k), dtype=np.float32))
        h.update(k.encode("utf-8"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_deployable_tacnet(
    np_model: TacNetV2,
    out_npz: Path,
    *,
    candidate_id: str,
    protocol_label: str,
    split_sha256: str,
    val_4f_acc: float,
    val_sim2f_im_acc: float,
    shortcut_defences: bool = True,
) -> Dict[str, str]:
    w_dict = np_model.weight_dict()
    m_hash = compute_canonical_model_sha256(w_dict)
    banner = (
        f"PAXINI TacNetV2 | candidate={candidate_id} | protocol={protocol_label} | "
        f"rev={REV_SHORT} | split_sha256={split_sha256[:12]} | "
        f"shortcut_defences={shortcut_defences} | "
        f"indep_val_4F={val_4f_acc:.4f} | indep_val_sim2F_IM={val_sim2f_im_acc:.4f} | "
        f"model_sha256={m_hash[:16]}"
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(w_dict)
    payload["model_banner"] = np.array(banner)
    payload["model_sha256"] = np.array(m_hash)
    tmp_w = out_npz.with_name(f".{out_npz.stem}_tmp.npz")
    np.savez(tmp_w, **payload)
    tmp_w.replace(out_npz)

    f_hash = file_sha256(out_npz)
    bp_fp = compute_ws_a_backbone_fingerprint(np_model)
    meta_dict = np_model.metadata_dict()
    meta_dict.update({
        "candidate_id": candidate_id,
        "protocol": protocol_label,
        "dataset_revision": HF_REVISION,
        "split_sha256": split_sha256,
        "shortcut_defences": shortcut_defences,
        "model_banner": banner,
        "model_sha256": m_hash,
        "file_sha256": f_hash,
        "backbone_fingerprint": bp_fp,
    })
    meta_path = out_npz.with_name(f"{out_npz.stem}_meta.json")
    meta_path.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")

    # Verify compatibility with TacNetV2.load & load_tactile_model + recomputable hash
    reloaded = load_tactile_model(out_npz)
    assert isinstance(reloaded, TacNetV2), f"load_tactile_model failed for {out_npz}"
    recomputed = compute_canonical_model_sha256(reloaded.weight_dict())
    assert recomputed == m_hash, f"Recomputed model_sha256 mismatch: {recomputed} != {m_hash}"
    with np.load(out_npz, allow_pickle=False) as raw:
        assert str(raw["model_banner"].item()) == banner
        assert str(raw["model_sha256"].item()) == m_hash

    return {
        "npz_path": str(out_npz),
        "meta_path": str(meta_path),
        "model_banner": banner,
        "model_sha256": m_hash,
        "file_sha256": f_hash,
        "backbone_fingerprint": bp_fp,
    }


# ---------------------------------------------------------------------------
# Strict By-Name Sensor Selection (matching 73f33f8) + Mandatory Shortcut Defences
# ---------------------------------------------------------------------------

def resolve_index_middle_strict(finger_names: Sequence[str], n_f: int, ctx: str = "") -> List[int]:
    if not finger_names or len(finger_names) != n_f:
        raise ValueError(f"STRICT BY-NAME FAIL: finger_names={finger_names!r} vs n_f={n_f} ({ctx})")
    name_to_idx = {str(n).strip(): i for i, n in enumerate(finger_names)}
    if "Index-Tip" not in name_to_idx or "Middle-Tip" not in name_to_idx:
        raise ValueError(f"STRICT BY-NAME FAIL: missing Index-Tip/Middle-Tip in {list(finger_names)!r} ({ctx})")
    return [name_to_idx["Index-Tip"], name_to_idx["Middle-Tip"]]


def select_top2_force_indices(f_peaks: np.ndarray) -> List[int]:
    peaks = np.asarray(f_peaks, dtype=np.float64).reshape(-1)
    return sorted(int(i) for i in np.argsort(peaks)[-2:])


def select_alt2_indices(f_peaks: np.ndarray, finger_names: Sequence[str]) -> List[int]:
    peaks = np.asarray(f_peaks, dtype=np.float64).reshape(-1)
    if peaks.size >= 3:
        order = np.argsort(peaks)
        if float(peaks[order[-3]]) > 0.1 * float(peaks[order[-1]]):
            return sorted([int(order[-1]), int(order[-3])])
    return resolve_index_middle_strict(finger_names, int(peaks.size), ctx="alt2")


def apply_shortcut_defences(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mandatory Shortcut Defences:
      1. Per-episode calibration-baseline subtraction: subtract median resting (lowest-Fz) taxel & wrench baseline.
      2. Contact-free / resting frame removal: trim to active contact frames only (recomputing contact metrics from scratch).
    Returns:
      (ts_contact, tax_contact_def, wr_contact_def, resting_feat_raw, resting_feat_def)
    where resting_feat_raw / resting_feat_def are the 352-dim (340 taxel Fz + 12 wrench) zero-contact
    ablation feature vectors BEFORE and AFTER defences (matching WS-B3).
    """
    ts_a = np.nan_to_num(np.asarray(ts, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tax_a = np.nan_to_num(np.asarray(tax, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wr_a = np.nan_to_num(np.asarray(wr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    t_len, n_f = int(tax_a.shape[0]), int(tax_a.shape[1])
    fz_per_frame = np.maximum(wr_a[:, :, 2], 0.0).sum(axis=1)
    k_rest = max(3, min(8, t_len // 10))
    rest_idx = np.argsort(fz_per_frame)[:k_rest]
    first3_idx = np.arange(min(3, t_len))

    # Extract BEFORE-defence zero-contact resting feature vector (340 taxel Fz + 12 wrench on lowest-Fz resting frames)
    def _rest_vec(t_arr: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
        tax_med = np.median(t_arr[rest_idx, :, :, 2], axis=0)  # (F, 85)
        wr_med = np.median(w_arr[rest_idx], axis=0)            # (F, 3)
        pad_t = np.zeros((4, 85), dtype=np.float32)
        pad_w = np.zeros((4, 3), dtype=np.float32)
        nf_use = min(4, n_f)
        pad_t[:nf_use] = tax_med[:nf_use]
        pad_w[:nf_use] = wr_med[:nf_use]
        return np.concatenate([pad_t.reshape(-1), pad_w.reshape(-1)], axis=0).astype(np.float32)

    rest_raw = _rest_vec(tax_a, wr_a)

    # 1. Per-episode resting baseline subtraction STRICTLY from lowest-Fz resting frames
    tax_base = np.median(tax_a[rest_idx], axis=0)  # (F, 85, 3)
    wr_base = np.median(wr_a[rest_idx], axis=0)    # (F, 3)

    tax_def = tax_a - tax_base[None, :, :, :]
    wr_def = wr_a - wr_base[None, :, :]
    # Clamp negative normal force noise & deadband sub-LSB resting jitter
    tax_def[:, :, :, 2] = np.maximum(tax_def[:, :, :, 2], 0.0)
    wr_def[:, :, 2] = np.maximum(wr_def[:, :, 2], 0.0)
    tax_def[np.abs(tax_def) < 1e-3] = 0.0
    wr_def[np.abs(wr_def) < 1e-3] = 0.0

    # Zero out ALL contact-free / resting frames completely
    fz_def_tot = wr_def[:, :, 2].sum(axis=1)
    peak_def = float(np.max(fz_def_tot)) if fz_def_tot.size else 0.0
    contact_thr = max(0.08 * peak_def, 0.05) if peak_def > 0.05 else 0.05
    in_contact = fz_def_tot >= contact_thr
    in_contact[rest_idx] = False

    tax_def_zeroed = tax_def.copy()
    wr_def_zeroed = wr_def.copy()
    tax_def_zeroed[~in_contact] = 0.0
    wr_def_zeroed[~in_contact] = 0.0

    # AFTER-defence zero-contact resting vector (strictly on resting frames -> zeroed!)
    rest_def = _rest_vec(tax_def_zeroed, wr_def_zeroed)

    # 2. Trim strictly to active contact window [c_start : c_end + 1]
    hit = np.flatnonzero(in_contact)
    if hit.size >= 4:
        c0, c1 = int(hit[0]), int(hit[-1]) + 1
    else:
        c0, c1 = 0, t_len

    ts_c = ts_a[c0:c1] - ts_a[c0]
    tax_c = tax_def_zeroed[c0:c1].astype(np.float32)
    wr_c = wr_def_zeroed[c0:c1].astype(np.float32)
    return ts_c, tax_c, wr_c, rest_raw, rest_def


def _extract_episode_worker(args: Tuple[str, str, Tuple[str, ...], int]) -> Dict[str, Any]:
    sha, npz_path_s, fnames_tuple, ep_seed = args
    with np.load(npz_path_s) as d:
        ts = np.array(d["timestamps_s"])
        tax = np.array(d["tactile_taxels"])
        wr = np.array(d["resultant_wrench"])
        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
    n_f = int(tax.shape[1])
    fnames = list(fnames_tuple)
    im_idx = resolve_index_middle_strict(fnames, n_f, ctx=f"sha={sha[:12]}")

    # --- A. Shortcut-defended active-contact tensors ---
    ts_c, tax_c, wr_c, rest_raw, rest_def = apply_shortcut_defences(ts, tax, wr)

    def _view_def(idxs: Sequence[int], names: Sequence[str]):
        idx_l = list(idxs)
        # met=None forces contact metrics recomputation from baseline-subtracted active-contact arrays
        ep = extract_episode_tensors(ts_c, tax_c[:, idx_l], wr_c[:, idx_l], None, finger_names=list(names))
        xp = np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0)
        return xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)

    full_def = _view_def(list(range(n_f)), fnames)
    f_peaks_def = np.maximum(tax_c[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
    top2_idx = select_top2_force_indices(f_peaks_def)
    alt2_idx = select_alt2_indices(f_peaks_def, fnames)

    top_def = _view_def(top2_idx, [fnames[i] for i in top2_idx])
    alt_def = _view_def(alt2_idx, [fnames[i] for i in alt2_idx])
    im_def = _view_def(im_idx, ["Index-Tip", "Middle-Tip"])

    # Random missing-finger 2F/3F subsets (4 per episode)
    rng = np.random.default_rng(ep_seed)
    cands_2f = [list(c) for c in itertools.combinations(range(n_f), 2)]
    cands_3f = [list(c) for c in itertools.combinations(range(n_f), 3)] if n_f >= 4 else []
    rng.shuffle(cands_2f)
    rng.shuffle(cands_3f)
    chosen = cands_3f[:2] + cands_2f
    chosen = chosen[:4]
    while len(chosen) < 4:
        chosen.append(cands_2f[len(chosen) % len(cands_2f)])
    rand_views = [_view_def(sub, [fnames[i] for i in sub]) for sub in chosen]

    # --- B. Raw (undefended) 4F + by-name I+M strictly for Frozen Gen 5 comparison ---
    def _view_raw(idxs: Sequence[int], names: Sequence[str]):
        idx_l = list(idxs)
        ep = extract_episode_tensors(
            ts, tax[:, idx_l], wr[:, idx_l],
            met[:, idx_l] if met is not None and met.ndim == 3 else None,
            finger_names=list(names),
        )
        xp = np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0)
        return xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)

    full_raw = _view_raw(list(range(n_f)), fnames)
    im_raw = _view_raw(im_idx, ["Index-Tip", "Middle-Tip"])

    return {
        "sha": sha,
        "full_def": full_def,
        "top_def": top_def,
        "alt_def": alt_def,
        "im_def": im_def,
        "rand_def": (
            np.stack([v[0] for v in rand_views]),
            np.stack([v[1] for v in rand_views]),
            np.stack([v[2] for v in rand_views]),
        ),
        "full_raw": full_raw,
        "im_raw": im_raw,
        "rest_raw": rest_raw,
        "rest_def": rest_def,
    }


# ---------------------------------------------------------------------------
# Metrics, Calibration & OOD
# ---------------------------------------------------------------------------

def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(targets, dtype=np.int64)
    if len(yt) < 10:
        return 1.0

    def _nll(t: float) -> float:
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


def compute_metrics(logits: np.ndarray, targets: np.ndarray, n_classes: int, temp: float = 1.0) -> Dict[str, Any]:
    if len(targets) == 0:
        return {"n": 0, "status": "EMPTY"}
    probs = softmax_np(logits, temp)
    preds = probs.argmax(axis=1)
    j_acc = float(accuracy_score(targets, preds))
    j_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0))))
    onehot = np.eye(n_classes)[targets]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = probs.max(axis=1)
    correct = (preds == targets).astype(np.float64)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    out: Dict[str, Any] = {
        "n": int(len(targets)),
        "joint_acc": round(j_acc, 4),
        "macro_f1": round(j_f1, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
    }
    if n_classes == 6:
        p_sku = np.stack([probs[:, 0] + probs[:, 1], probs[:, 2] + probs[:, 3], probs[:, 4] + probs[:, 5]], axis=1)
        p_fr = np.stack([probs[:, 0] + probs[:, 2] + probs[:, 4], probs[:, 1] + probs[:, 3] + probs[:, 5]], axis=1)
        known_fr = np.array([
            0 if probs[i, 2 * (targets[i] // 2)] >= probs[i, 2 * (targets[i] // 2) + 1] else 1
            for i in range(len(targets))
        ])
        out["blind_3sku_acc"] = round(float(accuracy_score(targets // 2, p_sku.argmax(axis=1))), 4)
        out["blind_freshness_acc"] = round(float(accuracy_score(targets % 2, p_fr.argmax(axis=1))), 4)
        out["known_sku_freshness_acc"] = round(float(accuracy_score(targets % 2, known_fr)), 4)
    return out


def maha_distances(z_arr: np.ndarray, centroids: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z_arr, dtype=np.float64)
    c64 = np.asarray(centroids, dtype=np.float64)
    ic64 = np.asarray(inv_cov, dtype=np.float64)
    df = z64[:, None, :] - c64[None, :, :]
    d2 = np.einsum("ncd,de,nce->nc", df, ic64, df)
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))


def fit_mahalanobis_ood(z_all: np.ndarray, y_all: np.ndarray, n_classes: int, percentile: float = 98.0):
    z = np.asarray(z_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.int64)
    dim = z.shape[1]
    centroids = np.zeros((n_classes, dim), dtype=np.float64)
    centered = []
    for c in range(n_classes):
        m = y == c
        if np.any(m):
            mu = z[m].mean(axis=0)
            centroids[c] = mu
            centered.append(z[m] - mu)
    diffs = np.concatenate(centered, axis=0) if centered else np.zeros((1, dim), dtype=np.float64)
    cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
    shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
    inv_cov = np.linalg.inv(cov + shrink * np.eye(dim, dtype=np.float64))
    dists = maha_distances(z, centroids, inv_cov)
    thr = float(np.percentile(dists, percentile)) if dists.size else 8.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), max(thr, 3.0)


def _eval_torch(model: nn.Module, stats, Xp_v, Xs_v, Xsp_v, device):
    pm, ps, sm, ss, spm, sps = stats
    xp = torch.from_numpy(np.clip((Xp_v - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_v - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_v - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    model.eval()
    with torch.no_grad():
        lg, z = model(xp, xs, xsp)
    return lg.cpu().numpy(), z.cpu().numpy()


# ---------------------------------------------------------------------------
# Exact Gen 5 Trainer (from scripts/train_tacnet_v2.py) & Gen 5 Folded Fine-Tuner
# ---------------------------------------------------------------------------

def train_gen5_from_scratch(
    view_arrays: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    y_base: np.ndarray,
    *,
    n_classes: int,
    val_for_logging: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    epochs: int = 140,
    swa_start: int = 110,
    seed: int = 42,
    sensor_dropout: bool = False,
    log_every_epoch: bool = False,
    label: str = "",
) -> Tuple[nn.Module, Tuple[np.ndarray, ...], Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_base = len(y_base)
    Xp_tr = np.concatenate([v[0] for v in view_arrays], axis=0)
    Xs_tr = np.concatenate([v[1] for v in view_arrays], axis=0)
    Xsp_tr = np.concatenate([v[2] for v in view_arrays], axis=0)
    y_tr = np.concatenate([y_base for _ in view_arrays], axis=0)
    view_w = np.concatenate([np.full(n_base, float(v[3]), dtype=np.float32) for v in view_arrays], axis=0)

    pm = Xp_tr.mean(axis=0).astype(np.float32)
    ps = np.maximum(Xp_tr.std(axis=0), 1e-6).astype(np.float32)
    sm = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
    ss = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    spm = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
    sps = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    stats = (pm, ps, sm, ss, spm, sps)

    xp = torch.from_numpy(np.clip((Xp_tr - pm) / ps, -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xs = torch.from_numpy(np.clip((Xs_tr - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xsp = torch.from_numpy(np.clip((Xsp_tr - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(DEVICE)
    vw = torch.from_numpy(view_w).to(DEVICE)

    cnts = np.bincount(y_base, minlength=n_classes).astype(np.float32)
    cw = torch.from_numpy(cnts.sum() / np.maximum(cnts * n_classes, 1.0)).to(DEVICE)

    model = build_torch_tacnet_v2(n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

    if val_for_logging is not None:
        vxp_t = torch.from_numpy(np.clip((val_for_logging[0] - pm) / ps, -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vxs_t = torch.from_numpy(np.clip((val_for_logging[1] - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vxsp_t = torch.from_numpy(np.clip((val_for_logging[2] - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vy_t = torch.from_numpy(val_for_logging[3].astype(np.int64)).to(DEVICE)

    swa_state = None
    swa_n = 0
    n_tot = len(y_tr)
    bs = 96
    t0 = time.time()
    curve: List[Dict[str, Any]] = []
    last_tr_loss = float("nan")

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tot, device=DEVICE)
        loss_sum, steps = 0.0, 0
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by, bvw = xp[idx], xs[idx], xsp[idx], yt[idx], vw[idx]
            if ep < swa_start:
                bxp = bxp + 0.04 * torch.randn_like(bxp)
                bxs = bxs + 0.04 * torch.randn_like(bxs)
                bxsp = bxsp + 0.04 * torch.randn_like(bxsp)
                if sensor_dropout:
                    bxsp = bxsp * (torch.rand((len(idx), 1, bxsp.shape[2]), device=DEVICE) > 0.10).float()
                    bxp = bxp * (torch.rand_like(bxp) > 0.05).float()
                sh = int(np.random.randint(-3, 4))
                if sh != 0:
                    bxs = torch.roll(bxs, shifts=sh, dims=2)
                if np.random.rand() < 0.35:
                    lam = float(np.random.beta(0.3, 0.3))
                    p2 = torch.randperm(len(idx), device=DEVICE)
                    bxp = lam * bxp + (1.0 - lam) * bxp[p2]
                    bxs = lam * bxs + (1.0 - lam) * bxs[p2]
                    bxsp = lam * bxsp + (1.0 - lam) * bxsp[p2]
                    opt.zero_grad()
                    lg, _ = model(bxp, bxs, bxsp)
                    l1 = F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none")
                    l2 = F.cross_entropy(lg, by[p2], weight=cw, label_smoothing=0.04, reduction="none")
                    loss = ((lam * l1 + (1.0 - lam) * l2) * (lam * bvw + (1.0 - lam) * bvw[p2])).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    loss_sum += float(loss.item())
                    steps += 1
                    continue
            opt.zero_grad()
            lg, _ = model(bxp, bxs, bxsp)
            loss = (F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none") * bvw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        last_tr_loss = loss_sum / max(steps, 1)

        if ep >= swa_start and (ep - swa_start) % 2 == 0:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
                swa_n = 1
            else:
                swa_n += 1
                for k, v in sd.items():
                    if v.is_floating_point():
                        swa_state[k] += (v.float() - swa_state[k]) / swa_n

        if log_every_epoch or (ep + 1) in (1, 35, 70, 110, epochs):
            vl = None
            if val_for_logging is not None:
                model.eval()
                with torch.no_grad():
                    vlg, _ = model(vxp_t, vxs_t, vxsp_t)
                    vl = round(float(F.cross_entropy(vlg, vy_t).item()), 4)
            curve.append({"epoch": ep + 1, "train_loss": round(last_tr_loss, 4), "val_loss": vl})

    if swa_state is not None:
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in swa_state.items()})
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.reset_running_stats()
                mod.momentum = None
        model.train()
        with torch.no_grad():
            for i in range(0, n_tot, 256):
                if n_tot - i < 4:
                    continue
                model(xp[i : i + 256], xs[i : i + 256], xsp[i : i + 256])

    model.eval()
    post_swa_vl = None
    if val_for_logging is not None:
        with torch.no_grad():
            vlg, _ = model(vxp_t, vxs_t, vxsp_t)
            post_swa_vl = round(float(F.cross_entropy(vlg, vy_t).item()), 4)

    tel = {
        "label": label,
        "epochs": epochs,
        "swa_start": swa_start,
        "swa_snapshots": swa_n,
        "final_train_loss": round(last_tr_loss, 4),
        "post_swa_val_loss": post_swa_vl,
        "seconds": round(time.time() - t0, 2),
        "curve": curve,
    }
    return model, stats, tel


def load_folded_gen5_into_torch(g5_np: TacNetV2, class_indices: Optional[Sequence[int]] = None):
    """Exact folded NumPy -> _TorchTacNetV2 loader with identity BN (eps-compensated)."""
    n_out = len(class_indices) if class_indices is not None else len(g5_np.class_names)
    m = build_torch_tacnet_v2(n_out)

    def _set_wb(mod, w_arr, b_arr):
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(np.asarray(w_arr, dtype=np.float32)))
            mod.bias.copy_(torch.from_numpy(np.asarray(b_arr, dtype=np.float32)))

    _set_wb(m.seq_stem_c, g5_np.seq_stem_w, g5_np.seq_stem_b)
    for bname in ("seq_b1", "seq_b2", "seq_b3", "sp_b1", "sp_b2"):
        blk = getattr(m, bname)
        _set_wb(blk.c1, getattr(g5_np, f"{bname}_c1_w"), getattr(g5_np, f"{bname}_c1_b"))
        _set_wb(blk.c2, getattr(g5_np, f"{bname}_c2_w"), getattr(g5_np, f"{bname}_c2_b"))
    _set_wb(m.sp_stem_c, g5_np.sp_stem_w, g5_np.sp_stem_b)
    for aname in ("seq_attn1", "seq_attn2", "sp_attn1", "sp_attn2"):
        _set_wb(getattr(m, aname), getattr(g5_np, f"{aname}_w"), getattr(g5_np, f"{aname}_b"))
    _set_wb(m.phys_l1, g5_np.phys_l1_w, g5_np.phys_l1_b)
    _set_wb(m.phys_l2, g5_np.phys_l2_w, g5_np.phys_l2_b)
    _set_wb(m.fuse_l1, g5_np.fuse_l1_w, g5_np.fuse_l1_b)
    _set_wb(m.fuse_l2, g5_np.fuse_l2_w, g5_np.fuse_l2_b)
    if class_indices is not None:
        idx_a = list(class_indices)
        _set_wb(m.head, g5_np.head_w[idx_a], g5_np.head_b[idx_a])
    else:
        _set_wb(m.head, g5_np.head_w, g5_np.head_b)

    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            with torch.no_grad():
                mod.weight.fill_(1.0)
                mod.bias.zero_()
                mod.running_mean.zero_()
                mod.running_var.fill_(1.0 - float(mod.eps))
                mod.num_batches_tracked.zero_()
            mod.weight.requires_grad_(False)
            mod.bias.requires_grad_(False)
            mod.eval()

    stats = (
        np.asarray(g5_np.phys_mean, dtype=np.float32).copy(),
        np.asarray(g5_np.phys_std, dtype=np.float32).copy(),
        np.asarray(g5_np.seq_mean, dtype=np.float32).copy(),
        np.asarray(g5_np.seq_std, dtype=np.float32).copy(),
        np.asarray(g5_np.sp_mean, dtype=np.float32).copy(),
        np.asarray(g5_np.sp_std, dtype=np.float32).copy(),
    )
    m.eval()
    return m, stats


def train_finetune_from_gen5(
    g5_np: TacNetV2,
    view_arrays: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    y_base: np.ndarray,
    *,
    n_classes: int,
    class_indices: Optional[Sequence[int]] = None,
    val_for_logging: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    lr: float = 1.5e-4,
    epochs: int = 45,
    swa_start: int = 33,
    freeze_early: bool = False,
    sensor_dropout: bool = False,
    seed: int = 42,
    log_every_epoch: bool = False,
    label: str = "",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model, stats = load_folded_gen5_into_torch(g5_np, class_indices=class_indices)
    model = model.to(DEVICE)
    pm, ps, sm, ss, spm, sps = stats

    if freeze_early:
        frozen_prefixes = ("seq_stem_c", "seq_b1", "seq_b2", "sp_stem_c", "sp_b1", "phys_l1")
        for pname, p in model.named_parameters():
            if any(pname.startswith(pref) for pref in frozen_prefixes):
                p.requires_grad_(False)

    n_base = len(y_base)
    Xp_tr = np.concatenate([v[0] for v in view_arrays], axis=0)
    Xs_tr = np.concatenate([v[1] for v in view_arrays], axis=0)
    Xsp_tr = np.concatenate([v[2] for v in view_arrays], axis=0)
    y_tr = np.concatenate([y_base for _ in view_arrays], axis=0)
    view_w = np.concatenate([np.full(n_base, float(v[3]), dtype=np.float32) for v in view_arrays], axis=0)

    xp = torch.from_numpy(np.clip((Xp_tr - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xs = torch.from_numpy(np.clip((Xs_tr - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xsp = torch.from_numpy(np.clip((Xsp_tr - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(DEVICE)
    vw = torch.from_numpy(view_w).to(DEVICE)

    cnts = np.bincount(y_base, minlength=n_classes).astype(np.float32)
    cw = torch.from_numpy(cnts.sum() / np.maximum(cnts * n_classes, 1.0)).to(DEVICE)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    if val_for_logging is not None:
        vxp_t = torch.from_numpy(np.clip((val_for_logging[0] - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vxs_t = torch.from_numpy(np.clip((val_for_logging[1] - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vxsp_t = torch.from_numpy(np.clip((val_for_logging[2] - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
        vy_t = torch.from_numpy(val_for_logging[3].astype(np.int64)).to(DEVICE)

    swa_state = None
    swa_n = 0
    n_tot = len(y_tr)
    bs = 96
    t0 = time.time()
    curve: List[Dict[str, Any]] = []
    last_tr_loss = float("nan")

    for ep in range(epochs):
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.eval()
        perm = torch.randperm(n_tot, device=DEVICE)
        loss_sum, steps = 0.0, 0
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by, bvw = xp[idx], xs[idx], xsp[idx], yt[idx], vw[idx]
            if ep < swa_start:
                bxp = bxp + 0.03 * torch.randn_like(bxp)
                bxs = bxs + 0.03 * torch.randn_like(bxs)
                bxsp = bxsp + 0.03 * torch.randn_like(bxsp)
                if sensor_dropout:
                    bxsp = bxsp * (torch.rand((len(idx), 1, bxsp.shape[2]), device=DEVICE) > 0.10).float()
                    bxp = bxp * (torch.rand_like(bxp) > 0.05).float()
                sh = int(np.random.randint(-2, 3))
                if sh != 0:
                    bxs = torch.roll(bxs, shifts=sh, dims=2)
                if np.random.rand() < 0.25:
                    lam = float(np.random.beta(0.3, 0.3))
                    p2 = torch.randperm(len(idx), device=DEVICE)
                    bxp = lam * bxp + (1.0 - lam) * bxp[p2]
                    bxs = lam * bxs + (1.0 - lam) * bxs[p2]
                    bxsp = lam * bxsp + (1.0 - lam) * bxsp[p2]
                    opt.zero_grad()
                    lg, _ = model(bxp, bxs, bxsp)
                    l1 = F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none")
                    l2 = F.cross_entropy(lg, by[p2], weight=cw, label_smoothing=0.04, reduction="none")
                    loss = ((lam * l1 + (1.0 - lam) * l2) * (lam * bvw + (1.0 - lam) * bvw[p2])).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                    opt.step()
                    loss_sum += float(loss.item())
                    steps += 1
                    continue
            opt.zero_grad()
            lg, _ = model(bxp, bxs, bxsp)
            loss = (F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none") * bvw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        last_tr_loss = loss_sum / max(steps, 1)

        if ep >= swa_start and (ep - swa_start) % 2 == 0:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
                swa_n = 1
            else:
                swa_n += 1
                for k, v in sd.items():
                    if v.is_floating_point():
                        swa_state[k] += (v.float() - swa_state[k]) / swa_n

        if log_every_epoch or (ep + 1) in (1, 15, 30, epochs):
            vl = None
            if val_for_logging is not None:
                model.eval()
                with torch.no_grad():
                    vlg, _ = model(vxp_t, vxs_t, vxsp_t)
                    vl = round(float(F.cross_entropy(vlg, vy_t).item()), 4)
            curve.append({"epoch": ep + 1, "train_loss": round(last_tr_loss, 4), "val_loss": vl})

    if swa_state is not None:
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in swa_state.items()})
    model.eval()
    post_swa_vl = None
    if val_for_logging is not None:
        with torch.no_grad():
            vlg, _ = model(vxp_t, vxs_t, vxsp_t)
            post_swa_vl = round(float(F.cross_entropy(vlg, vy_t).item()), 4)

    tel = {
        "label": label,
        "epochs": epochs,
        "lr": lr,
        "freeze_early": freeze_early,
        "swa_start": swa_start,
        "swa_snapshots": swa_n,
        "final_train_loss": round(last_tr_loss, 4),
        "post_swa_val_loss": post_swa_vl,
        "seconds": round(time.time() - t0, 2),
        "curve": curve,
    }
    return model, stats, tel


# ---------------------------------------------------------------------------
# Open-Set Synthetic Empty-Pinch Probes (20 probes, shortcut-defended!)
# ---------------------------------------------------------------------------

def build_empty_pinch_probes(defended: bool = True) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(1234)
    probes = []
    for k in range(20):
        T = 60
        ts = np.linspace(0.0, T / 91.0, T)
        tax = rng.normal(0.0, 0.002, size=(T, 2, 85, 3)).astype(np.float32)
        tax[:, :, :, 2] = np.clip(tax[:, :, :, 2], 0.0, 0.01)
        wr = tax.sum(axis=2)
        if defended:
            ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
            ep = extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=["Index-Tip", "Middle-Tip"])
        else:
            ep = extract_episode_tensors(ts, tax, wr, None, finger_names=["Index-Tip", "Middle-Tip"])
        probes.append((f"empty_{k}", np.concatenate([ep.x_phys, ep.x_extra_phys]), ep.x_seq, ep.x_spatial))
    return probes


def evaluate_open_set(
    np_model: TacNetV2,
    empty_probes: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    val_im_Xp: np.ndarray,
    val_im_Xs: np.ndarray,
    val_im_Xsp: np.ndarray,
    val_y: np.ndarray,
) -> Dict[str, Any]:
    emp_ood, emp_rej80, emp_confs, emp_margins, emp_dists = [], [], [], [], []
    for _, xp, xs, xsp in empty_probes:
        _, probs, _, dist, is_ood = np_model.forward(xp, xs, xsp)
        sp = np.sort(probs)
        cmax = float(sp[-1])
        margin = float(sp[-1] - sp[-2]) if len(sp) >= 2 else cmax
        emp_ood.append(bool(is_ood))
        emp_rej80.append(bool(is_ood or cmax < 0.80))
        emp_confs.append(cmax)
        emp_margins.append(margin)
        emp_dists.append(float(dist))

    bread_ood, bread_confs, bread_preds = [], [], []
    for i in range(len(val_y)):
        _, probs, _, _, is_ood = np_model.forward(val_im_Xp[i], val_im_Xs[i], val_im_Xsp[i])
        bread_ood.append(bool(is_ood))
        bread_confs.append(float(np.max(probs)))
        bread_preds.append(int(np.argmax(probs)))
    bread_not_ood = ~np.array(bread_ood, dtype=bool)
    bread_conf_a = np.array(bread_confs, dtype=np.float64)
    bread_correct = (np.array(bread_preds) == val_y).astype(np.float64)
    acc80 = bread_not_ood & (bread_conf_a >= 0.80)

    return {
        "ood_threshold": round(float(np_model.ood_threshold[0]), 4),
        "empty_pinch_n": len(empty_probes),
        "empty_pinch_ood_flag_rate": round(float(np.mean(emp_ood)), 4),
        "empty_pinch_reject_rate_ood_or_conf80": round(float(np.mean(emp_rej80)), 4),
        "empty_pinch_mean_conf": round(float(np.mean(emp_confs)), 4),
        "empty_pinch_mean_margin": round(float(np.mean(emp_margins)), 4),
        "empty_pinch_mean_maha_dist": round(float(np.mean(emp_dists)), 4),
        "indep_val_sim2f_im_bread_retention_not_ood": round(float(bread_not_ood.mean()), 4),
        "indep_val_sim2f_im_bread_retention_not_ood_and_conf80": round(float(acc80.mean()), 4),
        "indep_val_sim2f_im_acc_on_retained_conf80": round(float(bread_correct[acc80].mean()), 4) if np.any(acc80) else "UNKNOWN",
    }


def main() -> None:
    run_start_utc = datetime.now(timezone.utc).isoformat()
    print("=== PAXINI-CES-ML-001 (WS-D) VERIFIED ROUND 2 (WS-B PR #24 SPLITS + SHORTCUT DEFENCES) ===")
    print(f"Start UTC: {run_start_utc} | Device: {DEVICE} | PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {props.total_memory / 1e9:.2f} GB")

    # 1. Verify SHA-256 of WS-B partition manifests & lock out untouched_final_holdout
    p6_sha = file_sha256(P6_PATH)
    p4_sha = file_sha256(P4_PATH)
    print(f"P6 manifest SHA-256: {p6_sha} (expected {EXPECTED_P6_SHA256})")
    assert p6_sha == EXPECTED_P6_SHA256, f"P6 SHA-256 MISMATCH! {p6_sha} != {EXPECTED_P6_SHA256}"
    print(f"P4 manifest SHA-256: {p4_sha}")

    p6 = json.loads(P6_PATH.read_text(encoding="utf-8"))
    p4 = json.loads(P4_PATH.read_text(encoding="utf-8"))

    forbidden_holdout_shas = set(
        str(r["raw_tactile_sha256"]).strip().lower()
        for r in (p6["splits"]["untouched_final_holdout"] + p4["splits"]["untouched_final_holdout"])
    )
    print(f"HARD GUARD: Locked out {len(forbidden_holdout_shas)} FROZEN untouched_final_holdout SHAs (NEVER touched).")

    p6_train_rows = p6["splits"]["train"]
    p6_val_rows = p6["splits"]["independent_val"]
    p4_train_shas = set(str(r["raw_tactile_sha256"]).strip().lower() for r in p4["splits"]["train"])
    p4_val_shas = set(str(r["raw_tactile_sha256"]).strip().lower() for r in p4["splits"]["independent_val"])

    active_rows = p6_train_rows + p6_val_rows  # 890 + 475 = 1,365 non-holdout clean episodes
    active_shas = [str(r["raw_tactile_sha256"]).strip().lower() for r in active_rows]
    assert len(set(active_shas)) == len(active_shas), "Duplicate SHA in active_rows!"
    assert len(set(active_shas) & forbidden_holdout_shas) == 0, "LEAKAGE GUARD TRIGGERED: holdout SHA in active set!"
    assert p4_train_shas.issubset(set(active_shas)) and p4_val_shas.issubset(set(active_shas)), "P4 not subset of active_rows!"

    # 2. Extract / load shortcut-defended + raw features for ONLY the 1,365 non-holdout episodes
    cache_npz = OUT_ROOT / f"features_defended_1365_{REV_SHORT}.npz"
    if cache_npz.exists() and not FORCE_RERUN:
        print(f"Loading cached shortcut-defended 1,365-episode tensors from {cache_npz} ...")
        cd = np.load(cache_npz, allow_pickle=True)
        assert cd["shas"].tolist() == active_shas
        Xp_4f, Xs_4f, Xsp_4f = cd["Xp_4f"], cd["Xs_4f"], cd["Xsp_4f"]
        Xp_top, Xs_top, Xsp_top = cd["Xp_top"], cd["Xs_top"], cd["Xsp_top"]
        Xp_alt, Xs_alt, Xsp_alt = cd["Xp_alt"], cd["Xs_alt"], cd["Xsp_alt"]
        Xp_im, Xs_im, Xsp_im = cd["Xp_im"], cd["Xs_im"], cd["Xsp_im"]
        Xp_rand, Xs_rand, Xsp_rand = cd["Xp_rand"], cd["Xs_rand"], cd["Xsp_rand"]
        Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw = cd["Xp_4f_raw"], cd["Xs_4f_raw"], cd["Xsp_4f_raw"]
        Xp_im_raw, Xs_im_raw, Xsp_im_raw = cd["Xp_im_raw"], cd["Xs_im_raw"], cd["Xsp_im_raw"]
        rest_raw, rest_def = cd["rest_raw"], cd["rest_def"]
    else:
        t_ext = time.time()
        ds_dirs = sorted(
            (mp.parent for mp in UNPACKED_SHIFTS_DIR.rglob("manifest.json")),
            key=lambda d: (d / "manifest.json").stat().st_size,
            reverse=True,
        )
        needed = set(active_shas)
        sha_to_info: Dict[str, Tuple[Path, Tuple[str, ...]]] = {}
        for d in ds_dirs:
            if len(sha_to_info) >= len(needed):
                break
            try:
                man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            top_fn = tuple(str(x) for x in (man.get("finger_names") or []))
            for ep in man.get("episodes", []):
                if not isinstance(ep, dict):
                    continue
                sha = str(ep.get("raw_tactile_sha256") or "").strip().lower()
                if sha in needed and sha not in sha_to_info:
                    rel = str(ep.get("npz_file") or "")
                    if rel and (d / rel).exists():
                        sha_to_info[sha] = (d / rel, top_fn)
        assert len(sha_to_info) == len(needed), f"Found {len(sha_to_info)}/{len(needed)} SHAs!"
        work_items = [(sha, str(sha_to_info[sha][0]), sha_to_info[sha][1], SEED + i) for i, sha in enumerate(active_shas)]
        print(f"Extracting shortcut-defended tensors for {len(work_items)} non-holdout episodes ({WORKERS} workers) ...")
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            rows = list(ex.map(_extract_episode_worker, work_items, chunksize=32))
        print(f"Extracted {len(rows)} episodes in {time.time() - t_ext:.1f}s (0 holdout episodes touched).")

        Xp_4f = np.stack([r["full_def"][0] for r in rows])
        Xs_4f = np.stack([r["full_def"][1] for r in rows])
        Xsp_4f = np.stack([r["full_def"][2] for r in rows])
        Xp_top = np.stack([r["top_def"][0] for r in rows])
        Xs_top = np.stack([r["top_def"][1] for r in rows])
        Xsp_top = np.stack([r["top_def"][2] for r in rows])
        Xp_alt = np.stack([r["alt_def"][0] for r in rows])
        Xs_alt = np.stack([r["alt_def"][1] for r in rows])
        Xsp_alt = np.stack([r["alt_def"][2] for r in rows])
        Xp_im = np.stack([r["im_def"][0] for r in rows])
        Xs_im = np.stack([r["im_def"][1] for r in rows])
        Xsp_im = np.stack([r["im_def"][2] for r in rows])
        Xp_rand = np.stack([r["rand_def"][0] for r in rows])
        Xs_rand = np.stack([r["rand_def"][1] for r in rows])
        Xsp_rand = np.stack([r["rand_def"][2] for r in rows])
        Xp_4f_raw = np.stack([r["full_raw"][0] for r in rows])
        Xs_4f_raw = np.stack([r["full_raw"][1] for r in rows])
        Xsp_4f_raw = np.stack([r["full_raw"][2] for r in rows])
        Xp_im_raw = np.stack([r["im_raw"][0] for r in rows])
        Xs_im_raw = np.stack([r["im_raw"][1] for r in rows])
        Xsp_im_raw = np.stack([r["im_raw"][2] for r in rows])
        rest_raw = np.stack([r["rest_raw"] for r in rows])
        rest_def = np.stack([r["rest_def"] for r in rows])

        np.savez_compressed(
            cache_npz,
            shas=np.array(active_shas, dtype=object),
            Xp_4f=Xp_4f, Xs_4f=Xs_4f, Xsp_4f=Xsp_4f,
            Xp_top=Xp_top, Xs_top=Xs_top, Xsp_top=Xsp_top,
            Xp_alt=Xp_alt, Xs_alt=Xs_alt, Xsp_alt=Xsp_alt,
            Xp_im=Xp_im, Xs_im=Xs_im, Xsp_im=Xsp_im,
            Xp_rand=Xp_rand, Xs_rand=Xs_rand, Xsp_rand=Xsp_rand,
            Xp_4f_raw=Xp_4f_raw, Xs_4f_raw=Xs_4f_raw, Xsp_4f_raw=Xsp_4f_raw,
            Xp_im_raw=Xp_im_raw, Xs_im_raw=Xs_im_raw, Xsp_im_raw=Xsp_im_raw,
            rest_raw=rest_raw, rest_def=rest_def,
        )

    y6 = np.array([CLASSES_6.index(str(r["joint_class"])) for r in active_rows], dtype=np.int64)
    spec_ids = [str(r["physical_specimen_id"]) for r in active_rows]
    is_post_cutoff = np.array([bool(r.get("is_post_gen5_cutoff", False)) for r in active_rows], dtype=bool)
    dataset_fp = hashlib.sha256(",".join(sorted(active_shas)).encode("utf-8")).hexdigest()

    idx_p6_tr = np.arange(len(p6_train_rows))
    idx_p6_va = np.arange(len(p6_train_rows), len(active_rows))
    assert len(idx_p6_tr) == 890 and len(idx_p6_va) == 475

    sha_to_pos = {sha: i for i, sha in enumerate(active_shas)}
    idx_p4_tr = np.array([sha_to_pos[str(r["raw_tactile_sha256"]).strip().lower()] for r in p4["splits"]["train"]], dtype=np.int64)
    idx_p4_va = np.array([sha_to_pos[str(r["raw_tactile_sha256"]).strip().lower()] for r in p4["splits"]["independent_val"]], dtype=np.int64)
    y4_tr = np.array([CLASSES_4.index(str(r["joint_class"])) for r in p4["splits"]["train"]], dtype=np.int64)
    y4_va = np.array([CLASSES_4.index(str(r["joint_class"])) for r in p4["splits"]["independent_val"]], dtype=np.int64)
    assert len(idx_p4_tr) == 674 and len(idx_p4_va) == 403

    # =========================================================================
    # SECTION 2: ZERO-CONTACT ABLATION TEST (BEFORE vs AFTER SHORTCUT DEFENCES)
    # =========================================================================
    print("\n=== SECTION 2: ZERO-CONTACT RESTING-FRAME ABLATION (BEFORE vs AFTER DEFENCES) ===")

    def _run_zero_contact_eval(X_feat: np.ndarray) -> Dict[str, Any]:
        # 1) Specimen-ID 5F CV on 6-class (1,365 non-holdout eps)
        sgkf6 = StratifiedGroupKFold(n_splits=5)
        p_spec6 = np.zeros(len(y6), dtype=np.int64)
        for tr, va in sgkf6.split(X_feat, y6, spec_ids):
            clf = ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
            clf.fit(X_feat[tr], y6[tr])
            p_spec6[va] = clf.predict(X_feat[va])

        # 2) Specimen-ID 5F CV on 4-class clean subset (1,077 eps)
        idx_4_all = np.concatenate([idx_p4_tr, idx_p4_va])
        y4_all = np.concatenate([y4_tr, y4_va])
        spec4_all = [spec_ids[i] for i in idx_4_all]
        sgkf4 = StratifiedGroupKFold(n_splits=5)
        p_spec4 = np.zeros(len(y4_all), dtype=np.int64)
        for tr, va in sgkf4.split(X_feat[idx_4_all], y4_all, spec4_all):
            clf = ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
            clf.fit(X_feat[idx_4_all[tr]], y4_all[tr])
            p_spec4[va] = clf.predict(X_feat[idx_4_all[va]])

        # 3) Primary Conservative 6-Class (train 890 -> indep_val 475)
        clf6 = ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        clf6.fit(X_feat[idx_p6_tr], y6[idx_p6_tr])
        p_p6 = clf6.predict(X_feat[idx_p6_va])

        # 4) Strict Batch-Disjoint 4-Class (train 674 -> indep_val 403)
        clf4 = ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        clf4.fit(X_feat[idx_p4_tr], y4_tr)
        p_p4 = clf4.predict(X_feat[idx_p4_va])

        from sklearn.metrics import balanced_accuracy_score
        return {
            "feature_max_abs": round(float(np.max(np.abs(X_feat))), 6),
            "feature_nonzero_frac": round(float((np.abs(X_feat) > 0).mean()), 6),
            "specimen_cv_6class_acc": round(float(accuracy_score(y6, p_spec6)), 4),
            "specimen_cv_6class_bal_acc": round(float(balanced_accuracy_score(y6, p_spec6)), 4),
            "specimen_cv_4class_acc": round(float(accuracy_score(y4_all, p_spec4)), 4),
            "specimen_cv_4class_bal_acc": round(float(balanced_accuracy_score(y4_all, p_spec4)), 4),
            "conservative_6class_val_acc": round(float(accuracy_score(y6[idx_p6_va], p_p6)), 4),
            "conservative_6class_val_bal_acc": round(float(balanced_accuracy_score(y6[idx_p6_va], p_p6)), 4),
            "strict_4class_batch_disjoint_val_acc": round(float(accuracy_score(y4_va, p_p4)), 4),
            "strict_4class_batch_disjoint_val_bal_acc": round(float(balanced_accuracy_score(y4_va, p_p4)), 4),
        }

    zc_before = _run_zero_contact_eval(rest_raw)
    zc_after = _run_zero_contact_eval(rest_def)
    zero_contact_report = {
        "chance_6class": round(1.0 / 6.0, 4),
        "chance_4class": round(1.0 / 4.0, 4),
        "before_shortcut_defences": zc_before,
        "after_shortcut_defences": zc_after,
    }
    print("Zero-contact BEFORE defences:", json.dumps(zc_before))
    print("Zero-contact AFTER  defences:", json.dumps(zc_after))

    # =========================================================================
    # SECTION 3A: FROZEN GEN 5 AUDIT ON INDEPENDENT_VAL (OVERLAP vs UNSEEN)
    # =========================================================================
    print("\n=== SECTION 3A: FROZEN GEN 5 AUDIT ON INDEPENDENT_VAL (475) ===")
    g5 = TacNetV2.load(REPO_DIR / "models/bakery_tacnet_v2.npz")
    g5_temp = float(g5.temperature[0])

    # Pre-FT folded->PyTorch parity assertion
    g5_t_chk, g5_st_chk = load_folded_gen5_into_torch(g5)
    lg_chk_pt, _ = _eval_torch(g5_t_chk.to("cpu"), g5_st_chk, Xp_4f[:32], Xs_4f[:32], Xsp_4f[:32], torch.device("cpu"))
    pre_ft_parity = max(float(np.max(np.abs(g5.forward(Xp_4f[i], Xs_4f[i], Xsp_4f[i])[0] - lg_chk_pt[i]))) for i in range(32))
    print(f"Pre-finetune Gen 5 folded->PyTorch parity: {pre_ft_parity:.2e}")
    assert pre_ft_parity < 1e-4

    def _eval_g5_subset(Xp_arr, Xs_arr, Xsp_arr, idxs, targets, n_cls=6):
        lgs = np.stack([g5.forward(Xp_arr[i], Xs_arr[i], Xsp_arr[i])[0] for i in idxs], axis=0)
        if n_cls == 4:
            lgs = lgs[:, CLASSES_4_INDICES_IN_6]
        return compute_metrics(lgs, targets, n_classes=n_cls, temp=g5_temp)

    val_post_mask = is_post_cutoff[idx_p6_va]
    val_pre_mask = ~val_post_mask
    idx_va_pre = idx_p6_va[val_pre_mask]
    idx_va_post = idx_p6_va[val_post_mask]
    print(f"independent_val (475): pre-Gen5-cutoff overlap = {len(idx_va_pre)}, strictly unseen post-cutoff = {len(idx_va_post)}")

    empty_probes_def = build_empty_pinch_probes(defended=True)
    empty_probes_raw = build_empty_pinch_probes(defended=False)

    frozen_g5_report = {
        "independent_val_total": int(len(idx_p6_va)),
        "pre_gen5_cutoff_overlap_n": int(len(idx_va_pre)),
        "strictly_unseen_post_cutoff_n": int(len(idx_va_post)),
        "post_cutoff_class_breakdown": dict(Counter(str(r["joint_class"]) for r in p6_val_rows if r.get("is_post_gen5_cutoff"))),
        "raw_tensors_as_shipped": {
            "overall_6class_4f": _eval_g5_subset(Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw, idx_p6_va, y6[idx_p6_va], 6),
            "overall_6class_sim2f_im": _eval_g5_subset(Xp_im_raw, Xs_im_raw, Xsp_im_raw, idx_p6_va, y6[idx_p6_va], 6),
            "overlap_pre_cutoff_4f": _eval_g5_subset(Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw, idx_va_pre, y6[idx_va_pre], 6),
            "overlap_pre_cutoff_sim2f_im": _eval_g5_subset(Xp_im_raw, Xs_im_raw, Xsp_im_raw, idx_va_pre, y6[idx_va_pre], 6),
            "unseen_post_cutoff_4f": _eval_g5_subset(Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw, idx_va_post, y6[idx_va_post], 6),
            "unseen_post_cutoff_sim2f_im": _eval_g5_subset(Xp_im_raw, Xs_im_raw, Xsp_im_raw, idx_va_post, y6[idx_va_post], 6),
            "strict_4class_4f": _eval_g5_subset(Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw, idx_p4_va, y4_va, 4),
            "strict_4class_sim2f_im": _eval_g5_subset(Xp_im_raw, Xs_im_raw, Xsp_im_raw, idx_p4_va, y4_va, 4),
        },
        "shortcut_defended_tensors": {
            "overall_6class_4f": _eval_g5_subset(Xp_4f, Xs_4f, Xsp_4f, idx_p6_va, y6[idx_p6_va], 6),
            "overall_6class_sim2f_im": _eval_g5_subset(Xp_im, Xs_im, Xsp_im, idx_p6_va, y6[idx_p6_va], 6),
            "overlap_pre_cutoff_4f": _eval_g5_subset(Xp_4f, Xs_4f, Xsp_4f, idx_va_pre, y6[idx_va_pre], 6),
            "overlap_pre_cutoff_sim2f_im": _eval_g5_subset(Xp_im, Xs_im, Xsp_im, idx_va_pre, y6[idx_va_pre], 6),
            "unseen_post_cutoff_4f": _eval_g5_subset(Xp_4f, Xs_4f, Xsp_4f, idx_va_post, y6[idx_va_post], 6),
            "unseen_post_cutoff_sim2f_im": _eval_g5_subset(Xp_im, Xs_im, Xsp_im, idx_va_post, y6[idx_va_post], 6),
            "strict_4class_4f": _eval_g5_subset(Xp_4f, Xs_4f, Xsp_4f, idx_p4_va, y4_va, 4),
            "strict_4class_sim2f_im": _eval_g5_subset(Xp_im, Xs_im, Xsp_im, idx_p4_va, y4_va, 4),
        },
        "open_set_raw_probes": evaluate_open_set(g5, empty_probes_raw, Xp_im_raw[idx_p6_va], Xs_im_raw[idx_p6_va], Xsp_im_raw[idx_p6_va], y6[idx_p6_va]),
        "open_set_defended_probes": evaluate_open_set(g5, empty_probes_def, Xp_im[idx_p6_va], Xs_im[idx_p6_va], Xsp_im[idx_p6_va], y6[idx_p6_va]),
    }
    print(
        f"Frozen Gen 5 (RAW): 6cls 4F={frozen_g5_report['raw_tensors_as_shipped']['overall_6class_4f']['joint_acc']} "
        f"(pre={frozen_g5_report['raw_tensors_as_shipped']['overlap_pre_cutoff_4f']['joint_acc']}, "
        f"post_unseen={frozen_g5_report['raw_tensors_as_shipped']['unseen_post_cutoff_4f']['joint_acc']}) | "
        f"sim2F(I+M)={frozen_g5_report['raw_tensors_as_shipped']['overall_6class_sim2f_im']['joint_acc']}"
    )
    print(
        f"Frozen Gen 5 (DEFENDED): 6cls 4F={frozen_g5_report['shortcut_defended_tensors']['overall_6class_4f']['joint_acc']} "
        f"(pre={frozen_g5_report['shortcut_defended_tensors']['overlap_pre_cutoff_4f']['joint_acc']}, "
        f"post_unseen={frozen_g5_report['shortcut_defended_tensors']['unseen_post_cutoff_4f']['joint_acc']}) | "
        f"sim2F(I+M)={frozen_g5_report['shortcut_defended_tensors']['overall_6class_sim2f_im']['joint_acc']}"
    )

    # =========================================================================
    # VIEW BUILDERS FOR A_prime AND B'–E'
    # =========================================================================
    def make_views(strategy: str, idxs: np.ndarray):
        if strategy == "A_gen5":
            return [
                (Xp_4f[idxs], Xs_4f[idxs], Xsp_4f[idxs], 1.0),
                (Xp_top[idxs], Xs_top[idxs], Xsp_top[idxs], 0.85),
                (Xp_alt[idxs], Xs_alt[idxs], Xsp_alt[idxs], 0.50),
            ]
        if strategy == "B_strongest_top2":
            return [
                (Xp_4f[idxs], Xs_4f[idxs], Xsp_4f[idxs], 1.0),
                (Xp_top[idxs], Xs_top[idxs], Xsp_top[idxs], 0.85),
            ]
        if strategy == "C_fixed_index_middle":
            return [
                (Xp_im[idxs], Xs_im[idxs], Xsp_im[idxs], 1.0),
            ]
        if strategy == "D_random_missing_finger":
            return (
                [(Xp_4f[idxs], Xs_4f[idxs], Xsp_4f[idxs], 1.0)]
                + [(Xp_rand[idxs, k], Xs_rand[idxs, k], Xsp_rand[idxs, k], 0.50) for k in range(Xp_rand.shape[1])]
            )
        if strategy == "E_combined_full_plus_im":
            return [
                (Xp_4f[idxs], Xs_4f[idxs], Xsp_4f[idxs], 1.0),
                (Xp_im[idxs], Xs_im[idxs], Xsp_im[idxs], 0.85),
            ]
        raise ValueError(strategy)

    # Leak-free internal calibration split STRICTLY inside train (890) for temperature & OOD ratio
    sgkf_cal = StratifiedGroupKFold(n_splits=5)
    cal_tr_rel, cal_va_rel = next(sgkf_cal.split(np.zeros(len(idx_p6_tr)), y6[idx_p6_tr], [spec_ids[i] for i in idx_p6_tr]))
    idx_cal_tr = idx_p6_tr[cal_tr_rel]
    idx_cal_va = idx_p6_tr[cal_va_rel]

    # Secondary Specimen-ID 5-fold splits on the 1,365 non-holdout clean episodes
    sgkf_sec = StratifiedGroupKFold(n_splits=5)
    SEC_FOLDS = list(sgkf_sec.split(np.zeros(len(y6)), y6, spec_ids))

    CANDIDATE_SPECS = [
        ("A_prime", "A_gen5", "scratch", False),
        ("B_prime_scratch", "B_strongest_top2", "scratch", False),
        ("C_prime_scratch", "C_fixed_index_middle", "scratch", False),
        ("D_prime_scratch", "D_random_missing_finger", "scratch", True),
        ("E_prime_scratch", "E_combined_full_plus_im", "scratch", False),
        ("B_prime_finetune", "B_strongest_top2", "finetune_gen5", False),
        ("C_prime_finetune", "C_fixed_index_middle", "finetune_gen5", False),
        ("D_prime_finetune", "D_random_missing_finger", "finetune_gen5", True),
        ("E_prime_finetune", "E_combined_full_plus_im", "finetune_gen5", False),
    ]

    RESULTS: Dict[str, Any] = {}
    a_prime_p6_4f = None

    for cid, strategy, init_mode, use_drop in CANDIDATE_SPECS:
        res_path = OUT_ROOT / "results" / f"{cid}_{REV_SHORT}.json"
        if res_path.exists() and not FORCE_RERUN:
            cached = json.loads(res_path.read_text(encoding="utf-8"))
            RESULTS[cid] = cached
            if cid == "A_prime":
                a_prime_p6_4f = cached["primary_6class"]["metrics_4f"]["joint_acc"]
            print(f"Loaded cached {cid}")
            continue

        t_c0 = time.time()
        c_start_utc = datetime.now(timezone.utc).isoformat()
        print(f"\n================ {cid} ({strategy} | {init_mode}) | start={c_start_utc} ================")

        # --- Helper to train one model (scratch or finetune_gen5) ---
        def _fit_model(tr_idxs, y_tr_arr, n_cls, val_log, seed_val, ft_lr=1.5e-4, ft_ep=45, ft_swa=33, ft_freeze=False, log_ep=False, lbl=""):
            views = make_views(strategy, tr_idxs)
            if init_mode == "scratch":
                return train_gen5_from_scratch(
                    views, y_tr_arr, n_classes=n_cls, val_for_logging=val_log,
                    epochs=EPOCHS, swa_start=SWA_START, seed=seed_val,
                    sensor_dropout=use_drop, log_every_epoch=log_ep, label=lbl,
                )
            cls_idx = CLASSES_4_INDICES_IN_6 if n_cls == 4 else None
            return train_finetune_from_gen5(
                g5, views, y_tr_arr, n_classes=n_cls, class_indices=cls_idx,
                val_for_logging=val_log, lr=ft_lr, epochs=ft_ep, swa_start=ft_swa,
                freeze_early=ft_freeze, sensor_dropout=use_drop, seed=seed_val,
                log_every_epoch=log_ep, label=lbl,
            )

        # --- 1) Leak-free internal calibration on train (890) -> temperature & OOD ratio ---
        cal_m, cal_st, _ = _fit_model(idx_cal_tr, y6[idx_cal_tr], 6, None, SEED + 77, lbl=f"{cid}_cal")
        lg_cal4, z_cal4 = _eval_torch(cal_m, cal_st, Xp_4f[idx_cal_va], Xs_4f[idx_cal_va], Xsp_4f[idx_cal_va], DEVICE)
        lg_cali, z_cali = _eval_torch(cal_m, cal_st, Xp_im[idx_cal_va], Xs_im[idx_cal_va], Xsp_im[idx_cal_va], DEVICE)
        _, z_ctr4 = _eval_torch(cal_m, cal_st, Xp_4f[idx_cal_tr], Xs_4f[idx_cal_tr], Xsp_4f[idx_cal_tr], DEVICE)
        _, z_ctri = _eval_torch(cal_m, cal_st, Xp_im[idx_cal_tr], Xs_im[idx_cal_tr], Xsp_im[idx_cal_tr], DEVICE)

        if strategy == "C_fixed_index_middle":
            temp6 = fit_temperature(lg_cali, y6[idx_cal_va])
            c_c, ic_c, tr_p98 = fit_mahalanobis_ood(z_ctri, y6[idx_cal_tr], 6, 98.0)
            va_d = maha_distances(z_cali, c_c, ic_c)
        else:
            temp6 = fit_temperature(np.concatenate([lg_cal4, lg_cali], axis=0), np.concatenate([y6[idx_cal_va], y6[idx_cal_va]], axis=0))
            c_c, ic_c, tr_p98 = fit_mahalanobis_ood(
                np.concatenate([z_ctr4, z_ctri], axis=0), np.concatenate([y6[idx_cal_tr], y6[idx_cal_tr]], axis=0), 6, 98.0
            )
            va_d = maha_distances(np.concatenate([z_cal4, z_cali], axis=0), c_c, ic_c)
        ood_ratio = max(float(np.percentile(va_d, 98.0)) / max(tr_p98, 1e-6), 1.0)

        # --- 2) PRIMARY CONSERVATIVE 6-CLASS (train 890 -> independent_val 475) ---
        val_log_6 = (Xp_im[idx_p6_va], Xs_im[idx_p6_va], Xsp_im[idx_p6_va], y6[idx_p6_va]) if strategy == "C_fixed_index_middle" else (Xp_4f[idx_p6_va], Xs_4f[idx_p6_va], Xsp_4f[idx_p6_va], y6[idx_p6_va])
        p6_m, p6_st, p6_tel = _fit_model(idx_p6_tr, y6[idx_p6_tr], 6, val_log_6, SEED, log_ep=True, lbl=f"{cid}_p6")

        lg6_4f, _ = _eval_torch(p6_m, p6_st, Xp_4f[idx_p6_va], Xs_4f[idx_p6_va], Xsp_4f[idx_p6_va], DEVICE)
        lg6_im, _ = _eval_torch(p6_m, p6_st, Xp_im[idx_p6_va], Xs_im[idx_p6_va], Xsp_im[idx_p6_va], DEVICE)
        lg6_top, _ = _eval_torch(p6_m, p6_st, Xp_top[idx_p6_va], Xs_top[idx_p6_va], Xsp_top[idx_p6_va], DEVICE)
        m6_4f = compute_metrics(lg6_4f, y6[idx_p6_va], 6, temp=temp6)
        m6_im = compute_metrics(lg6_im, y6[idx_p6_va], 6, temp=temp6)
        m6_top = compute_metrics(lg6_top, y6[idx_p6_va], 6, temp=temp6)

        retry_info = None
        if init_mode == "finetune_gen5" and a_prime_p6_4f is not None and (m6_4f["joint_acc"] < a_prime_p6_4f - 0.01):
            print(f"  [RETRY] {cid} Attempt 1 4F={m6_4f['joint_acc']} < A_prime-1pp ({a_prime_p6_4f - 0.01:.4f}); retrying frozen early + lr=4e-5 ...")
            attempt1_summary = {"metrics_4f": m6_4f, "metrics_sim2f_im": m6_im, "telemetry": p6_tel}
            p6_m2, p6_st2, p6_tel2 = _fit_model(
                idx_p6_tr, y6[idx_p6_tr], 6, val_log_6, SEED,
                ft_lr=4.0e-5, ft_ep=25, ft_swa=18, ft_freeze=True, log_ep=True, lbl=f"{cid}_p6_retry",
            )
            lg6_4f2, _ = _eval_torch(p6_m2, p6_st2, Xp_4f[idx_p6_va], Xs_4f[idx_p6_va], Xsp_4f[idx_p6_va], DEVICE)
            lg6_im2, _ = _eval_torch(p6_m2, p6_st2, Xp_im[idx_p6_va], Xs_im[idx_p6_va], Xsp_im[idx_p6_va], DEVICE)
            lg6_top2, _ = _eval_torch(p6_m2, p6_st2, Xp_top[idx_p6_va], Xs_top[idx_p6_va], Xsp_top[idx_p6_va], DEVICE)
            m6_4f2 = compute_metrics(lg6_4f2, y6[idx_p6_va], 6, temp=temp6)
            m6_im2 = compute_metrics(lg6_im2, y6[idx_p6_va], 6, temp=temp6)
            m6_top2 = compute_metrics(lg6_top2, y6[idx_p6_va], 6, temp=temp6)
            retry_info = {
                "triggered": True,
                "attempt1": attempt1_summary,
                "attempt2": {"metrics_4f": m6_4f2, "metrics_sim2f_im": m6_im2, "telemetry": p6_tel2},
            }
            # Keep Attempt 2 if it improves 4F compliance
            if m6_4f2["joint_acc"] > m6_4f["joint_acc"]:
                p6_m, p6_st, p6_tel = p6_m2, p6_st2, p6_tel2
                m6_4f, m6_im, m6_top = m6_4f2, m6_im2, m6_top2
                retry_info["selected"] = "attempt2"
            else:
                retry_info["selected"] = "attempt1"

        if cid == "A_prime":
            a_prime_p6_4f = m6_4f["joint_acc"]

        # Fit OOD strictly on train (890) embeddings & export Primary 6-class deployable TacNetV2
        _, z_tr4 = _eval_torch(p6_m, p6_st, Xp_4f[idx_p6_tr], Xs_4f[idx_p6_tr], Xsp_4f[idx_p6_tr], DEVICE)
        _, z_tri = _eval_torch(p6_m, p6_st, Xp_im[idx_p6_tr], Xs_im[idx_p6_tr], Xsp_im[idx_p6_tr], DEVICE)
        if strategy == "C_fixed_index_middle":
            centroids, inv_cov, tr_p98_f = fit_mahalanobis_ood(z_tri, y6[idx_p6_tr], 6, 98.0)
        else:
            centroids, inv_cov, tr_p98_f = fit_mahalanobis_ood(
                np.concatenate([z_tr4, z_tri], axis=0), np.concatenate([y6[idx_p6_tr], y6[idx_p6_tr]], axis=0), 6, 98.0
            )
        ood_thr_f = float(tr_p98_f * ood_ratio)
        pm, ps, sm, ss, spm, sps = p6_st
        weights = export_torch_tacnet_v2_weights(
            p6_m,
            phys_mean=pm, phys_std=ps, seq_mean=sm, seq_std=ss, sp_mean=spm, sp_std=sps,
            temperature=temp6, class_centroids=centroids, ood_inv_cov=inv_cov, ood_threshold=ood_thr_f,
        )
        meta = {
            "schema": TACNET_V2_SCHEMA,
            "architecture": TACNET_V2_ARCH,
            "model_generation": 6,
            "class_names": CLASSES_6,
            "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
            "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
            "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
            "total_episodes": int(len(idx_p6_tr)),
            "holdout_accuracy": m6_im["joint_acc"],
            "metrics": {
                "primary_6class_4f": m6_4f,
                "primary_6class_sim2f_im": m6_im,
                "primary_6class_sim2f_top2": m6_top,
                "temperature": round(temp6, 4),
                "ood_threshold": round(ood_thr_f, 4),
            },
        }
        np_model = TacNetV2(weights=weights, meta=meta)

        # Strict FP32 parity check
        n_chk = min(64, len(idx_p6_va))
        p6_m_cpu = p6_m.to("cpu").eval()
        lg4_c, _ = _eval_torch(p6_m_cpu, p6_st, Xp_4f[idx_p6_va[:n_chk]], Xs_4f[idx_p6_va[:n_chk]], Xsp_4f[idx_p6_va[:n_chk]], torch.device("cpu"))
        lgi_c, _ = _eval_torch(p6_m_cpu, p6_st, Xp_im[idx_p6_va[:n_chk]], Xs_im[idx_p6_va[:n_chk]], Xsp_im[idx_p6_va[:n_chk]], torch.device("cpu"))
        max_diff = max(
            max(float(np.max(np.abs(np_model.forward(Xp_4f[idx_p6_va[i]], Xs_4f[idx_p6_va[i]], Xsp_4f[idx_p6_va[i]])[0] - lg4_c[i]))) for i in range(n_chk)),
            max(float(np.max(np.abs(np_model.forward(Xp_im[idx_p6_va[i]], Xs_im[idx_p6_va[i]], Xsp_im[idx_p6_va[i]])[0] - lgi_c[i]))) for i in range(n_chk)),
        )
        assert max_diff < 1e-3, f"Parity failed for {cid}: {max_diff}"

        art_npz = OUT_ROOT / "artifacts" / f"bakery_tacnet_{cid}_{REV_SHORT}.npz"
        exp_info = save_deployable_tacnet(
            np_model, art_npz,
            candidate_id=cid,
            protocol_label="WS-B_VERIFIED_6CLASS_CONSERVATIVE",
            split_sha256=p6_sha,
            val_4f_acc=m6_4f["joint_acc"],
            val_sim2f_im_acc=m6_im["joint_acc"],
            shortcut_defences=True,
        )
        open_set = evaluate_open_set(np_model, empty_probes_def, Xp_im[idx_p6_va], Xs_im[idx_p6_va], Xsp_im[idx_p6_va], y6[idx_p6_va])

        # Save full per-epoch loss curve to curves/
        (OUT_ROOT / "curves" / f"{cid}_p6_curve.json").write_text(json.dumps(p6_tel["curve"], indent=2), encoding="utf-8")

        # --- 3) STRICT BATCH/DATE/CALIBRATION-DISJOINT 4-CLASS (train 674 -> indep_val 403) ---
        val_log_4 = (Xp_im[idx_p4_va], Xs_im[idx_p4_va], Xsp_im[idx_p4_va], y4_va) if strategy == "C_fixed_index_middle" else (Xp_4f[idx_p4_va], Xs_4f[idx_p4_va], Xsp_4f[idx_p4_va], y4_va)
        use_ft_retry_cfg = (retry_info is not None and retry_info.get("selected") == "attempt2")
        p4_m, p4_st, p4_tel = _fit_model(
            idx_p4_tr, y4_tr, 4, val_log_4, SEED,
            ft_lr=(4.0e-5 if use_ft_retry_cfg else 1.5e-4),
            ft_ep=(25 if use_ft_retry_cfg else 45),
            ft_swa=(18 if use_ft_retry_cfg else 33),
            ft_freeze=use_ft_retry_cfg,
            log_ep=False, lbl=f"{cid}_p4",
        )
        lg4_4f, _ = _eval_torch(p4_m, p4_st, Xp_4f[idx_p4_va], Xs_4f[idx_p4_va], Xsp_4f[idx_p4_va], DEVICE)
        lg4_im, _ = _eval_torch(p4_m, p4_st, Xp_im[idx_p4_va], Xs_im[idx_p4_va], Xsp_im[idx_p4_va], DEVICE)
        lg4_top, _ = _eval_torch(p4_m, p4_st, Xp_top[idx_p4_va], Xs_top[idx_p4_va], Xsp_top[idx_p4_va], DEVICE)
        m4_4f = compute_metrics(lg4_4f, y4_va, 4, temp=1.0)
        m4_im = compute_metrics(lg4_im, y4_va, 4, temp=1.0)
        m4_top = compute_metrics(lg4_top, y4_va, 4, temp=1.0)

        # --- 4) SECONDARY SPECIMEN-ID 5-FOLD CV (non-holdout 1,365 eps; historical comparison only) ---
        oof_sec_4f = np.zeros((len(y6), 6), dtype=np.float32)
        oof_sec_im = np.zeros((len(y6), 6), dtype=np.float32)
        for fi, (tr_f, va_f) in enumerate(SEC_FOLDS):
            fm, fst, _ = _fit_model(
                tr_f, y6[tr_f], 6, None, SEED + fi,
                ft_lr=(4.0e-5 if use_ft_retry_cfg else 1.5e-4),
                ft_ep=(25 if use_ft_retry_cfg else 45),
                ft_swa=(18 if use_ft_retry_cfg else 33),
                ft_freeze=use_ft_retry_cfg,
                log_ep=False, lbl=f"{cid}_sec_f{fi+1}",
            )
            oof_sec_4f[va_f], _ = _eval_torch(fm, fst, Xp_4f[va_f], Xs_4f[va_f], Xsp_4f[va_f], DEVICE)
            oof_sec_im[va_f], _ = _eval_torch(fm, fst, Xp_im[va_f], Xs_im[va_f], Xsp_im[va_f], DEVICE)
        m_sec_4f = compute_metrics(oof_sec_4f, y6, 6, temp=1.0)
        m_sec_im = compute_metrics(oof_sec_im, y6, 6, temp=1.0)

        res = {
            "candidate": cid,
            "strategy": strategy,
            "init_mode": init_mode,
            "shortcut_defences": True,
            "train_start_utc": c_start_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "total_seconds": round(time.time() - t_c0, 2),
            "epochs": p6_tel["epochs"],
            "final_train_loss": p6_tel["final_train_loss"],
            "final_val_loss": p6_tel["post_swa_val_loss"],
            "temperature": round(temp6, 4),
            "ood_ratio": round(ood_ratio, 4),
            "pytorch_numpy_max_abs_diff": float(max_diff),
            "retry_info": retry_info,
            "primary_6class": {
                "split": "train(890)->independent_val(475)",
                "metrics_4f": m6_4f,
                "metrics_sim2f_index_middle": m6_im,
                "metrics_sim2f_top2": m6_top,
                "metrics_real2f": {"n": 0, "status": "UNKNOWN"},
            },
            "strict_4class_batch_disjoint": {
                "split": "train(674)->independent_val(403)",
                "metrics_4f": m4_4f,
                "metrics_sim2f_index_middle": m4_im,
                "metrics_sim2f_top2": m4_top,
            },
            "secondary_specimen_cv_nonholdout_1365": {
                "note": "SECONDARY HISTORICAL COMPARISON ONLY (non-holdout 1,365 eps; 440 untouched_final_holdout excluded)",
                "metrics_4f": m_sec_4f,
                "metrics_sim2f_index_middle": m_sec_im,
            },
            "open_set": open_set,
            "export": exp_info,
        }
        res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        RESULTS[cid] = res
        print(
            f">>> {cid} DONE ({res['total_seconds']}s) | "
            f"P6 4F={m6_4f['joint_acc']} / I+M={m6_im['joint_acc']} | "
            f"Strict4 4F={m4_4f['joint_acc']} / I+M={m4_im['joint_acc']} | "
            f"SecCV 4F={m_sec_4f['joint_acc']} / I+M={m_sec_im['joint_acc']} | "
            f"EmptyRej={open_set['empty_pinch_ood_flag_rate']}/{open_set['empty_pinch_reject_rate_ood_or_conf80']} | "
            f"parity={max_diff:.2e}"
        )

    # =========================================================================
    # SECTION 6: SELECT & COPY DEPLOYABLE EXPORTS (A_prime, Best Scratch, Best Finetune, Overall Best)
    # =========================================================================
    a_4f = RESULTS["A_prime"]["primary_6class"]["metrics_4f"]["joint_acc"]
    a_im = RESULTS["A_prime"]["primary_6class"]["metrics_sim2f_index_middle"]["joint_acc"]

    def _pick_best(cids: List[str]) -> Tuple[str, bool]:
        # Prefer candidates meeting acceptance criterion (4F >= A_prime - 1pp); else highest Sim-2F I+M
        eligible = [
            c for c in cids
            if RESULTS[c]["primary_6class"]["metrics_4f"]["joint_acc"] >= a_4f - 0.01
        ]
        pool = eligible if eligible else cids
        best = max(
            pool,
            key=lambda c: (
                RESULTS[c]["primary_6class"]["metrics_sim2f_index_middle"]["joint_acc"],
                RESULTS[c]["primary_6class"]["metrics_4f"]["joint_acc"],
            ),
        )
        meets = (
            RESULTS[best]["primary_6class"]["metrics_4f"]["joint_acc"] >= a_4f - 0.01
            and RESULTS[best]["primary_6class"]["metrics_sim2f_index_middle"]["joint_acc"] > a_im
        )
        return best, meets

    scratch_cids = ["B_prime_scratch", "C_prime_scratch", "D_prime_scratch", "E_prime_scratch"]
    ft_cids = ["B_prime_finetune", "C_prime_finetune", "D_prime_finetune", "E_prime_finetune"]
    best_scratch, scratch_meets = _pick_best(scratch_cids)
    best_ft, ft_meets = _pick_best(ft_cids)
    best_overall, overall_meets = _pick_best(["A_prime"] + scratch_cids + ft_cids)

    export_manifest: Dict[str, Any] = {}
    selected_map = [
        ("A_prime", "A_prime"),
        (f"best_scratch_{best_scratch}", best_scratch),
        (f"best_finetune_{best_ft}", best_ft),
    ]
    if best_overall not in ("A_prime", best_scratch, best_ft):
        selected_map.append((f"best_overall_{best_overall}", best_overall))

    for export_key, cid in selected_map:
        src_npz = Path(RESULTS[cid]["export"]["npz_path"])
        src_meta = Path(RESULTS[cid]["export"]["meta_path"])
        dst_npz = OUT_ROOT / "exports" / f"tacnet_v2_{export_key}_{REV_SHORT}.npz"
        dst_meta = OUT_ROOT / "exports" / f"tacnet_v2_{export_key}_{REV_SHORT}_meta.json"
        dst_npz.write_bytes(src_npz.read_bytes())
        dst_meta.write_bytes(src_meta.read_bytes())
        # Verify reloaded export
        reloaded = load_tactile_model(dst_npz)
        assert isinstance(reloaded, TacNetV2)
        export_manifest[export_key] = {
            "source_candidate": cid,
            "npz_file": dst_npz.name,
            "meta_file": dst_meta.name,
            "model_banner": RESULTS[cid]["export"]["model_banner"],
            "model_sha256": RESULTS[cid]["export"]["model_sha256"],
            "file_sha256": file_sha256(dst_npz),
            "backbone_fingerprint": RESULTS[cid]["export"]["backbone_fingerprint"],
        }

    # Write final leaderboard JSON & Markdown
    final_payload = {
        "experiment": "PAXINI-CES-ML-001_WS-D_Round2_Verified_WSB_Splits",
        "run_start_utc": run_start_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "hf_dataset": HF_DATASET_ID,
        "hf_revision": HF_REVISION,
        "active_nonholdout_dataset_sha256": dataset_fp,
        "p6_manifest_sha256": p6_sha,
        "p4_manifest_sha256": p4_sha,
        "untouched_final_holdout_locked_out_n": len(forbidden_holdout_shas),
        "pre_finetune_gen5_load_parity": float(pre_ft_parity),
        "zero_contact_ablation": zero_contact_report,
        "frozen_gen5_audit": frozen_g5_report,
        "selection_summary": {
            "A_prime_indep_val_4f": a_4f,
            "A_prime_indep_val_sim2f_im": a_im,
            "best_scratch": best_scratch,
            "best_scratch_meets_criteria": scratch_meets,
            "best_finetune": best_ft,
            "best_finetune_meets_criteria": ft_meets,
            "best_overall": best_overall,
            "best_overall_meets_criteria": overall_meets,
        },
        "exports": export_manifest,
        "results": RESULTS,
    }
    (OUT_ROOT / f"leaderboard_round2_verified_{REV_SHORT}.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")

    lines = [
        f"# PAXINI-CES-ML-001 (WS-D) Verified Round 2 Leaderboard ({REV_SHORT})",
        f"- **WS-B Primary Split SHA-256:** `{p6_sha}` (`train=890`, `independent_val=475`, `untouched_final_holdout=440` FROZEN)",
        f"- **WS-B Strict 4-Class SHA-256:** `{p4_sha}` (`train=674`, `independent_val=403`)",
        f"- **Shortcut Defences:** Per-episode resting calibration-baseline subtraction + contact-free frame removal + recomputed contact metrics (`ZERO-CONTACT ABLATION` verified)",
        f"- **Real-2F:** `n=0 (UNKNOWN)` — ALL 2F metrics below are strictly `simulated 2F (Index-Tip + Middle-Tip by name)`",
        "",
        "## 1. Zero-Contact Resting-Frame Ablation (BEFORE vs AFTER Shortcut Defences)",
        "| Condition | Specimen-CV 6-Cls | Specimen-CV 4-Cls | Conservative 6-Cls Val | Strict 4-Cls Batch-Disjoint | Max Abs Feature |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **BEFORE defences (raw resting)** | {zc_before['specimen_cv_6class_acc']} | {zc_before['specimen_cv_4class_acc']} | {zc_before['conservative_6class_val_acc']} | {zc_before['strict_4class_batch_disjoint_val_acc']} | {zc_before['feature_max_abs']} |",
        f"| **AFTER defences (baseline-sub + trimmed)** | {zc_after['specimen_cv_6class_acc']} | {zc_after['specimen_cv_4class_acc']} | {zc_after['conservative_6class_val_acc']} | {zc_after['strict_4class_batch_disjoint_val_acc']} | {zc_after['feature_max_abs']} |",
        "",
        "## 2. Primary Conservative 6-Class, Strict 4-Class Batch-Disjoint & Secondary Specimen-CV",
        "| Candidate | Init | Ep | Final Tr / Va Loss | **Primary 6-Cls 4F (Acc/F1)** | **Primary 6-Cls Sim-2F I+M (Acc/F1)** | **Strict 4-Cls 4F / I+M** | Secondary Spec-CV 4F / I+M | Parity |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for cid, _, init_mode, _ in CANDIDATE_SPECS:
        r = RESULTS[cid]
        p6m4 = r["primary_6class"]["metrics_4f"]
        p6mi = r["primary_6class"]["metrics_sim2f_index_middle"]
        p4m4 = r["strict_4class_batch_disjoint"]["metrics_4f"]
        p4mi = r["strict_4class_batch_disjoint"]["metrics_sim2f_index_middle"]
        sm4 = r["secondary_specimen_cv_nonholdout_1365"]["metrics_4f"]
        smi = r["secondary_specimen_cv_nonholdout_1365"]["metrics_sim2f_index_middle"]
        lines.append(
            f"| **{cid}** | {init_mode} | {r['epochs']} | {r['final_train_loss']} / {r['final_val_loss']} | "
            f"**{p6m4['joint_acc']} / {p6m4['macro_f1']}** | **{p6mi['joint_acc']} / {p6mi['macro_f1']}** | "
            f"{p4m4['joint_acc']} / {p4mi['joint_acc']} | {sm4['joint_acc']} / {smi['joint_acc']} | "
            f"{r['pytorch_numpy_max_abs_diff']:.2e} |"
        )
    lines += [
        "",
        "## 3. Open-Set Synthetic Empty-Pinch Rejection (n=20) & Held-Out Sim-2F I+M Bread Retention",
        "| Candidate | OOD Thr | Empty OOD Flag | Empty Reject (`OOD or c<0.80`) | Empty Mean Conf / Margin | Bread Retention (`not OOD`) | Bread Retention (`not OOD & c>=0.80`) | Acc on Retained |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    os_g5 = frozen_g5_report["open_set_defended_probes"]
    lines.append(
        f"| **Frozen_Gen5 (defended)** | {os_g5['ood_threshold']} | {os_g5['empty_pinch_ood_flag_rate']} | "
        f"{os_g5['empty_pinch_reject_rate_ood_or_conf80']} | {os_g5['empty_pinch_mean_conf']} / {os_g5['empty_pinch_mean_margin']} | "
        f"{os_g5['indep_val_sim2f_im_bread_retention_not_ood']} | {os_g5['indep_val_sim2f_im_bread_retention_not_ood_and_conf80']} | "
        f"{os_g5['indep_val_sim2f_im_acc_on_retained_conf80']} |"
    )
    for cid, _, _, _ in CANDIDATE_SPECS:
        oset = RESULTS[cid]["open_set"]
        lines.append(
            f"| **{cid}** | {oset['ood_threshold']} | {oset['empty_pinch_ood_flag_rate']} | "
            f"{oset['empty_pinch_reject_rate_ood_or_conf80']} | {oset['empty_pinch_mean_conf']} / {oset['empty_pinch_mean_margin']} | "
            f"{oset['indep_val_sim2f_im_bread_retention_not_ood']} | {oset['indep_val_sim2f_im_bread_retention_not_ood_and_conf80']} | "
            f"{oset['indep_val_sim2f_im_acc_on_retained_conf80']} |"
        )
    lb_md = "\n".join(lines) + "\n"
    (OUT_ROOT / f"leaderboard_round2_verified_{REV_SHORT}.md").write_text(lb_md, encoding="utf-8")
    print("\n" + lb_md)
    print(f"VERIFIED ROUND 2 COMPLETE! Saved under {OUT_ROOT}")


if __name__ == "__main__":
    main()
