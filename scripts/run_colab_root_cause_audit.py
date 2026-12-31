#!/usr/bin/env python3
"""PAXINI-CES-ML-001 (WS-D) Part 2: Quantitative Root-Cause Audit on Colab L4 GPU.

Diagnoses why from-scratch models score 13-19% on verified batch-disjoint splits
and why Gen 5 fine-tuned models struggle across batches / on strictly unseen post-cutoff data.

HARD SAFETY GUARANTEES:
  - Verifies WS-B partition_6class_conservative_f5e872b4.json SHA-256 ==
    2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282.
  - NEVER loads tensors, trains, calibrates, or scores on `untouched_final_holdout` (440 eps).
  - NEVER touches YC's hard-surface session (b82b8bfc...).
  - Promotes NO model candidate (diagnostic audit only).
  - Keeps 4F, Simulated 2F (Index-Tip + Middle-Tip strictly by name), and Real 2F (n=0, UNKNOWN)
    strictly separated.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- Paths & Constants ----
REPO_DIR = Path(os.environ.get("PAXINI_REPO_DIR", "/content/paxini-grip"))
DRIVE_ROOT = Path(os.environ.get("PAXINI_DRIVE_ROOT", "/content/paxini_ces_ws_d"))
ROUND2_ROOT = Path(os.environ.get("PAXINI_ROUND2_VERIFIED_OUT", str(DRIVE_ROOT / "round2_verified")))
OUT_DIR = Path(os.environ.get("PAXINI_AUDIT_OUT", str(DRIVE_ROOT / "root_cause_audit")))
SPLITS_DIR = ROUND2_ROOT / "splits"
UNPACKED_SHIFTS_DIR = Path(os.environ.get("PAXINI_UNPACKED_SHIFTS", "/content/unpacked_shifts"))

P6_PATH = SPLITS_DIR / "partition_6class_conservative_f5e872b4.json"
P4_PATH = SPLITS_DIR / "partition_4class_strict_batch_disjoint_f5e872b4.json"
EXPECTED_P6_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
HF_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"
REV_SHORT = HF_REVISION[:8]

SEED = int(os.environ.get("PAXINI_SEED", "42"))
WORKERS = int(os.environ.get("PAXINI_EXTRACT_WORKERS", "8"))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from paxini_grip.blind_classifier import (
    PHYS_FEATURE_NAMES,
    SEQ_CHANNEL_NAMES,
    extract_episode_tensors,
)
from paxini_grip.config import FINGERTIP_AREA_M2
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_JOINT_CLASSES,
    TacNetV2,
    build_torch_tacnet_v2,
)

# Also reuse apply_shortcut_defences & helpers from Round 2 script
ROUND2_SCRIPT_DIR = Path("/content")
if str(ROUND2_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_SCRIPT_DIR))
from run_colab_round2_verified import (  # type: ignore
    apply_shortcut_defences,
    compute_metrics,
    file_sha256,
    fit_temperature,
    resolve_index_middle_strict,
    select_alt2_indices,
    select_top2_force_indices,
    softmax_np,
    train_gen5_from_scratch,
)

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
CLASSES_4_INDICES_IN_6 = [CLASSES_6.index(c) for c in CLASSES_4]

EXTRA_PHYS_NAMES = (
    "spatial_entropy",
    "top5_taxel_share",
    "top15_taxel_share",
    "spatial_active_frac",
    "load_active_frac",
    "release_active_frac",
    "hyst_spatial_l1",
    "crackle_map_mean",
    "crackle_map_max",
    "shear_map_mean",
    "cross_finger_disagree",
    "finger_dominance",
)
ALL_PHYS_NAMES = list(PHYS_FEATURE_NAMES) + list(EXTRA_PHYS_NAMES)
assert len(ALL_PHYS_NAMES) == 40

SPATIAL_CHANNEL_NAMES = (
    "peak_fz_norm",
    "peak_fxy_norm",
    "load_mean_fz",
    "rel_mean_fz",
    "hyst_fz_diff",
    "load_dload_std",
    "peak_fx_norm",
    "peak_fy_norm",
    "cross_finger_std",
    "peak_shear_ratio",
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature Summary Builders
# ---------------------------------------------------------------------------

def build_seq_summary(Xs: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Summarize (N, 6, 64) contact sequence into 36 named active-contact features."""
    feats = []
    names = []
    for ci, cname in enumerate(SEQ_CHANNEL_NAMES):
        arr = Xs[:, ci, :]  # (N, 64)
        feats.append(arr.mean(axis=1))
        names.append(f"seq:{cname}:mean")
        feats.append(arr.std(axis=1))
        names.append(f"seq:{cname}:std")
        feats.append(arr.max(axis=1))
        names.append(f"seq:{cname}:max")
        feats.append(np.percentile(arr, 25, axis=1))
        names.append(f"seq:{cname}:q25")
        feats.append(np.percentile(arr, 75, axis=1))
        names.append(f"seq:{cname}:q75")
        feats.append(np.argmax(arr, axis=1) / max(arr.shape[1] - 1, 1))
        names.append(f"seq:{cname}:peak_pos")
    return np.stack(feats, axis=1).astype(np.float32), names


def build_spatial_summary(Xsp: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Summarize (N, 10, 85) spatial taxel map into 50 named active-contact features."""
    feats = []
    names = []
    for ci, cname in enumerate(SPATIAL_CHANNEL_NAMES):
        arr = Xsp[:, ci, :]  # (N, 85)
        feats.append(arr.mean(axis=1))
        names.append(f"sp:{cname}:mean")
        feats.append(arr.std(axis=1))
        names.append(f"sp:{cname}:std")
        feats.append(arr.max(axis=1))
        names.append(f"sp:{cname}:max")
        feats.append(np.percentile(arr, 90, axis=1))
        names.append(f"sp:{cname}:q90")
        feats.append((np.abs(arr) > 0.10).mean(axis=1))
        names.append(f"sp:{cname}:frac_gt_0p1")
    return np.stack(feats, axis=1).astype(np.float32), names


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(b) - np.mean(a)) / pooled)


def single_feature_auc(vals: np.ndarray, y_bin: np.ndarray) -> float:
    v = np.asarray(vals, dtype=np.float64)
    if np.std(v) < 1e-12 or len(np.unique(y_bin)) < 2:
        return 0.5
    auc = float(roc_auc_score(y_bin, v))
    return max(auc, 1.0 - auc)


# ---------------------------------------------------------------------------
# Supplementary Extraction ONLY for 1,365 Active Non-Holdout Episodes
# ---------------------------------------------------------------------------

def _extract_supp_worker(args: Tuple[str, str, Tuple[str, ...], bool]) -> Dict[str, Any]:
    sha, npz_path_s, fnames_tuple, is_val = args
    with np.load(npz_path_s) as d:
        ts = np.array(d["timestamps_s"])
        tax = np.array(d["tactile_taxels"])
        wr = np.array(d["resultant_wrench"])
        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
    n_f = int(tax.shape[1])
    fnames = list(fnames_tuple)
    ts_c, tax_c, wr_c, rest_raw, _ = apply_shortcut_defences(ts, tax, wr)

    # Raw & defended peak Fz, peak contact area (mm^2), resting offset
    fz_raw_tot = np.maximum(wr[:, :, 2], 0.0).sum(axis=1)
    fz_def_tot = np.maximum(wr_c[:, :, 2], 0.0).sum(axis=1)
    peak_fz_raw = float(np.max(fz_raw_tot)) if fz_raw_tot.size else 0.0
    peak_fz_def = float(np.max(fz_def_tot)) if fz_def_tot.size else 0.0

    # Active taxel contact area (each taxel = FINGERTIP_AREA_M2 / 85 * 1e6 mm^2)
    taxel_area_mm2 = (FINGERTIP_AREA_M2 * 1e6) / 85.0
    act_raw = (tax[:, :, :, 2] > 0.02).sum(axis=(1, 2))
    act_def = (tax_c[:, :, :, 2] > 0.02).sum(axis=(1, 2))
    peak_area_raw_mm2 = float(np.max(act_raw) * taxel_area_mm2) if act_raw.size else 0.0
    peak_area_def_mm2 = float(np.max(act_def) * taxel_area_mm2) if act_def.size else 0.0

    # Resting offset (sum of lowest-Fz resting wrench Fz across fingers, plus L2 of 340 resting taxels)
    k_rest = max(3, min(8, len(ts) // 10))
    rest_idx = np.argsort(fz_raw_tot)[:k_rest]
    resting_fz_offset_n = float(np.median(wr[rest_idx, :, 2], axis=0).sum())
    resting_taxel_l2 = float(np.linalg.norm(rest_raw[:340]))

    # Per-finger orientation & peak force statistics (by sensor name)
    finger_stats: Dict[str, Dict[str, float]] = {}
    for fi, fn in enumerate(fnames):
        w_f = wr_c[:, fi, :]  # (Tc, 3)
        w_raw_f = wr[:, fi, :]
        finger_stats[fn] = {
            "peak_fz_def_n": float(np.max(w_f[:, 2])) if len(w_f) else 0.0,
            "mean_fx_def_n": float(np.mean(w_f[:, 0])) if len(w_f) else 0.0,
            "mean_fy_def_n": float(np.mean(w_f[:, 1])) if len(w_f) else 0.0,
            "raw_neg_fz_frac": float((w_raw_f[:, 2] < -0.01).mean()) if len(w_raw_f) else 0.0,
            "raw_rest_fz_n": float(np.median(w_raw_f[rest_idx, 2])) if len(w_raw_f) else 0.0,
        }

    # Raw top2 and alt2 views (needed for A_prime WITHOUT shortcut defences ablation)
    f_peaks_raw = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
    top2_idx = select_top2_force_indices(f_peaks_raw)
    alt2_idx = select_alt2_indices(f_peaks_raw, fnames)

    def _view_raw(idxs: Sequence[int], names: Sequence[str]):
        idx_l = list(idxs)
        ep = extract_episode_tensors(
            ts, tax[:, idx_l], wr[:, idx_l],
            met[:, idx_l] if met is not None and met.ndim == 3 else None,
            finger_names=list(names),
        )
        return (
            np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0),
            np.asarray(ep.x_seq, dtype=np.float32),
            np.asarray(ep.x_spatial, dtype=np.float32),
        )

    top_raw = _view_raw(top2_idx, [fnames[i] for i in top2_idx])
    alt_raw = _view_raw(alt2_idx, [fnames[i] for i in alt2_idx])

    # Single-finger defended views ONLY on independent_val (for per-finger accuracy breakdown)
    single_f_views: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if is_val:
        for fi, fn in enumerate(fnames):
            ep = extract_episode_tensors(ts_c, tax_c[:, [fi]], wr_c[:, [fi]], None, finger_names=[fn])
            single_f_views[fn] = (
                np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)], axis=0),
                np.asarray(ep.x_seq, dtype=np.float32),
                np.asarray(ep.x_spatial, dtype=np.float32),
            )

    return {
        "sha": sha,
        "peak_fz_raw_n": peak_fz_raw,
        "peak_fz_def_n": peak_fz_def,
        "peak_area_raw_mm2": peak_area_raw_mm2,
        "peak_area_def_mm2": peak_area_def_mm2,
        "resting_fz_offset_n": resting_fz_offset_n,
        "resting_taxel_l2": resting_taxel_l2,
        "finger_stats": finger_stats,
        "top_raw": top_raw,
        "alt_raw": alt_raw,
        "single_f_views": single_f_views,
    }


# ---------------------------------------------------------------------------
# Branch-Masked TacNetV2 Trainer for Modality Ablations (GPU)
# ---------------------------------------------------------------------------

class MaskedTacNetV2(nn.Module):
    def __init__(self, base: nn.Module, *, use_phys: bool, use_seq: bool, use_sp: bool):
        super().__init__()
        self.base = base
        self.use_phys = use_phys
        self.use_seq = use_seq
        self.use_sp = use_sp

    def forward(self, xp: torch.Tensor, xs: torch.Tensor, xsp: torch.Tensor):
        xp_in = xp if self.use_phys else torch.zeros_like(xp)
        xs_in = xs if self.use_seq else torch.zeros_like(xs)
        xsp_in = xsp if self.use_sp else torch.zeros_like(xsp)
        return self.base(xp_in, xs_in, xsp_in)


def train_masked_tacnet(
    view_arrays: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    y_base: np.ndarray,
    *,
    n_classes: int,
    use_phys: bool,
    use_seq: bool,
    use_sp: bool,
    epochs: int = 140,
    swa_start: int = 110,
    seed: int = 42,
):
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

    model = MaskedTacNetV2(build_torch_tacnet_v2(n_classes), use_phys=use_phys, use_seq=use_seq, use_sp=use_sp).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

    swa_state = None
    swa_n = 0
    n_tot = len(y_tr)
    bs = 96
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tot, device=DEVICE)
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by, bvw = xp[idx], xs[idx], xsp[idx], yt[idx], vw[idx]
            if ep < swa_start:
                bxp = bxp + 0.04 * torch.randn_like(bxp)
                bxs = bxs + 0.04 * torch.randn_like(bxs)
                bxsp = bxsp + 0.04 * torch.randn_like(bxsp)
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
                    continue
            opt.zero_grad()
            lg, _ = model(bxp, bxs, bxsp)
            loss = (F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none") * bvw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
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
    return model, stats


def eval_torch_model(model: nn.Module, stats, Xp_v, Xs_v, Xsp_v) -> np.ndarray:
    pm, ps, sm, ss, spm, sps = stats
    xp = torch.from_numpy(np.clip((Xp_v - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xs = torch.from_numpy(np.clip((Xs_v - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    xsp = torch.from_numpy(np.clip((Xsp_v - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(DEVICE)
    model.eval()
    with torch.no_grad():
        lg, _ = model(xp, xs, xsp)
    return lg.cpu().numpy()


def eval_np_model(np_model: TacNetV2, Xp: np.ndarray, Xs: np.ndarray, Xsp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lgs, embs = [], []
    for i in range(len(Xp)):
        lg, _, emb, _, _ = np_model.forward(Xp[i], Xs[i], Xsp[i])
        lgs.append(lg)
        embs.append(emb)
    return np.stack(lgs, axis=0), np.stack(embs, axis=0)


# ---------------------------------------------------------------------------
# Normalization Helpers for Section 2C
# ---------------------------------------------------------------------------

def znorm_by_group(arr: np.ndarray, groups: Sequence[str], axis_channel: bool = False) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    g_arr = np.array(groups, dtype=object)
    for g in sorted(set(groups)):
        m = g_arr == g
        sub = arr[m]
        if axis_channel:
            mu = sub.mean(axis=(0, 2), keepdims=True)
            sd = np.maximum(sub.std(axis=(0, 2), keepdims=True), 1e-4)
        else:
            mu = sub.mean(axis=0, keepdims=True)
            sd = np.maximum(sub.std(axis=0, keepdims=True), 1e-4)
        out[m] = ((sub - mu) / sd).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Main Audit
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    print("=== PAXINI-CES-ML-001 (WS-D) QUANTITATIVE ROOT-CAUSE AUDIT ===")
    print(f"Start UTC: {start_utc} | Device: {DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {props.total_memory / 1e9:.2f} GB")

    # 0. Verify WS-B Split Manifests & Lock Out Untouched Holdout
    p6_sha = file_sha256(P6_PATH)
    assert p6_sha == EXPECTED_P6_SHA256, f"P6 SHA-256 mismatch: {p6_sha} != {EXPECTED_P6_SHA256}"
    p4_sha = file_sha256(P4_PATH)
    p6 = json.loads(P6_PATH.read_text(encoding="utf-8"))
    p4 = json.loads(P4_PATH.read_text(encoding="utf-8"))

    forbidden_holdout_shas = set(
        str(r["raw_tactile_sha256"]).strip().lower()
        for r in (p6["splits"]["untouched_final_holdout"] + p4["splits"]["untouched_final_holdout"])
    )
    print(f"HARD GUARD: Locked out {len(forbidden_holdout_shas)} FROZEN untouched_final_holdout SHAs.")

    p6_train_rows = p6["splits"]["train"]
    p6_val_rows = p6["splits"]["independent_val"]
    active_rows = p6_train_rows + p6_val_rows
    active_shas = [str(r["raw_tactile_sha256"]).strip().lower() for r in active_rows]
    assert len(active_rows) == 1365
    assert len(set(active_shas) & forbidden_holdout_shas) == 0, "LEAKAGE GUARD TRIGGERED!"
    assert not any("b82b8bfc" in s for s in active_shas)

    idx_tr = np.arange(len(p6_train_rows))
    idx_va = np.arange(len(p6_train_rows), len(active_rows))
    sha_to_pos = {s: i for i, s in enumerate(active_shas)}
    idx_p4_tr = np.array([sha_to_pos[str(r["raw_tactile_sha256"]).strip().lower()] for r in p4["splits"]["train"]], dtype=np.int64)
    idx_p4_va = np.array([sha_to_pos[str(r["raw_tactile_sha256"]).strip().lower()] for r in p4["splits"]["independent_val"]], dtype=np.int64)
    y4_tr = np.array([CLASSES_4.index(str(r["joint_class"])) for r in p4["splits"]["train"]], dtype=np.int64)
    y4_va = np.array([CLASSES_4.index(str(r["joint_class"])) for r in p4["splits"]["independent_val"]], dtype=np.int64)

    y6 = np.array([CLASSES_6.index(str(r["joint_class"])) for r in active_rows], dtype=np.int64)
    batch_ids = [str(r["batch_id"]) for r in active_rows]
    cal_ids = [str(r["calibration_id"]) for r in active_rows]
    device_ids = [str(r["device_id"]) for r in active_rows]
    spec_ids = [str(r["physical_specimen_id"]) for r in active_rows]
    finger_names_list = [tuple(str(x) for x in r["finger_names"]) for r in active_rows]
    is_post_cutoff = np.array([bool(r.get("is_post_gen5_cutoff", False)) for r in active_rows], dtype=bool)
    is_val_arr = np.zeros(len(active_rows), dtype=bool)
    is_val_arr[idx_va] = True

    # Load cached Round 2 tensors (both defended & raw for the 1,365 active eps)
    cache_npz = ROUND2_ROOT / f"features_defended_1365_{REV_SHORT}.npz"
    cd = np.load(cache_npz, allow_pickle=True)
    assert cd["shas"].tolist() == active_shas
    Xp_4f, Xs_4f, Xsp_4f = cd["Xp_4f"], cd["Xs_4f"], cd["Xsp_4f"]
    Xp_top, Xs_top, Xsp_top = cd["Xp_top"], cd["Xs_top"], cd["Xsp_top"]
    Xp_alt, Xs_alt, Xsp_alt = cd["Xp_alt"], cd["Xs_alt"], cd["Xsp_alt"]
    Xp_im, Xs_im, Xsp_im = cd["Xp_im"], cd["Xs_im"], cd["Xsp_im"]
    Xp_4f_raw, Xs_4f_raw, Xsp_4f_raw = cd["Xp_4f_raw"], cd["Xs_4f_raw"], cd["Xsp_4f_raw"]
    Xp_im_raw, Xs_im_raw, Xsp_im_raw = cd["Xp_im_raw"], cd["Xs_im_raw"], cd["Xsp_im_raw"]

    # Extract supplementary raw physical stats + raw top2/alt2 + val single-finger views (ONLY 1,365 active eps)
    supp_cache = OUT_DIR / f"supp_active_1365_{REV_SHORT}.npz"
    supp_meta_json = OUT_DIR / f"supp_active_1365_meta_{REV_SHORT}.json"
    print("Locating .npz paths for 1,365 active non-holdout episodes ...")
    ds_dirs = sorted(
        (mp.parent for mp in UNPACKED_SHIFTS_DIR.rglob("manifest.json")),
        key=lambda d: (d / "manifest.json").stat().st_size,
        reverse=True,
    )
    needed = set(active_shas)
    sha_to_npz: Dict[str, Tuple[Path, Tuple[str, ...]]] = {}
    manifest_audit_rows: List[Dict[str, Any]] = []
    for d in ds_dirs:
        try:
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        top_fn = tuple(str(x) for x in (man.get("finger_names") or []))
        eps = man.get("episodes") or []
        devs_in_man = Counter(str(ep.get("device_id") or ep.get("station_id") or "unknown") for ep in eps if isinstance(ep, dict))
        dates_in_man = Counter(str(ep.get("recorded_at_utc") or "")[:10] for ep in eps if isinstance(ep, dict))
        manifest_audit_rows.append({
            "dir": str(d.relative_to(UNPACKED_SHIFTS_DIR)),
            "finger_names": list(top_fn),
            "n_episodes": len(eps),
            "device_counts": dict(devs_in_man),
            "date_counts": dict(dates_in_man),
        })
        for ep in eps:
            if not isinstance(ep, dict):
                continue
            sha = str(ep.get("raw_tactile_sha256") or "").strip().lower()
            if sha in needed and sha not in sha_to_npz:
                rel = str(ep.get("npz_file") or "")
                if rel and (d / rel).exists():
                    sha_to_npz[sha] = (d / rel, top_fn)
    assert len(sha_to_npz) == len(needed), f"Found {len(sha_to_npz)}/{len(needed)}"

    t_sup = time.time()
    work_items = [(sha, str(sha_to_npz[sha][0]), sha_to_npz[sha][1], bool(is_val_arr[i])) for i, sha in enumerate(active_shas)]
    print(f"Extracting supplementary physical stats & raw/single-finger views ({WORKERS} workers) ...")
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        supp_rows = list(ex.map(_extract_supp_worker, work_items, chunksize=32))
    print(f"Supplementary extraction complete in {time.time() - t_sup:.1f}s (0 holdout eps touched).")

    peak_fz_raw_n = np.array([r["peak_fz_raw_n"] for r in supp_rows], dtype=np.float32)
    peak_fz_def_n = np.array([r["peak_fz_def_n"] for r in supp_rows], dtype=np.float32)
    peak_area_raw_mm2 = np.array([r["peak_area_raw_mm2"] for r in supp_rows], dtype=np.float32)
    peak_area_def_mm2 = np.array([r["peak_area_def_mm2"] for r in supp_rows], dtype=np.float32)
    resting_fz_offset_n = np.array([r["resting_fz_offset_n"] for r in supp_rows], dtype=np.float32)
    resting_taxel_l2 = np.array([r["resting_taxel_l2"] for r in supp_rows], dtype=np.float32)
    Xp_top_raw = np.stack([r["top_raw"][0] for r in supp_rows])
    Xs_top_raw = np.stack([r["top_raw"][1] for r in supp_rows])
    Xsp_top_raw = np.stack([r["top_raw"][2] for r in supp_rows])
    Xp_alt_raw = np.stack([r["alt_raw"][0] for r in supp_rows])
    Xs_alt_raw = np.stack([r["alt_raw"][1] for r in supp_rows])
    Xsp_alt_raw = np.stack([r["alt_raw"][2] for r in supp_rows])

    # =========================================================================
    # SECTION 1: COLLECTION BATCH SHORTCUTS (ACTIVE-CONTACT BATCH-ID PROBE)
    # =========================================================================
    print("\n=== SECTION 1: COLLECTION BATCH SHORTCUTS (ACTIVE-CONTACT BATCH-ID PROBE) ===")
    seq_sum_raw, seq_names = build_seq_summary(Xs_4f_raw)
    sp_sum_raw, sp_names = build_spatial_summary(Xsp_4f_raw)
    seq_sum_def, _ = build_seq_summary(Xs_4f)
    sp_sum_def, _ = build_spatial_summary(Xsp_4f)

    comb_raw = np.concatenate([Xp_4f_raw, seq_sum_raw, sp_sum_raw], axis=1)
    comb_def = np.concatenate([Xp_4f, seq_sum_def, sp_sum_def], axis=1)
    comb_names = [f"phys:{n}" for n in ALL_PHYS_NAMES] + seq_names + sp_names
    assert len(comb_names) == comb_raw.shape[1] == 126

    section1: Dict[str, Any] = {
        "description": "Within-class 5-fold CV predicting batch_id (R1 vs R2) from active-contact features ONLY (raw vs shortcut-defended).",
        "per_class": {},
        "top10_batch_separating_features": {},
    }

    per_feat_auc_raw = defaultdict(list)
    per_feat_d_raw = defaultdict(list)
    per_feat_auc_def = defaultdict(list)
    per_feat_d_def = defaultdict(list)

    for cname in CLASSES_4:
        ci = CLASSES_6.index(cname)
        mask = y6 == ci
        idxs = np.where(mask)[0]
        # Binary batch label: 0 = train batch (R1), 1 = independent_val batch (R2)
        yb = is_val_arr[idxs].astype(np.int64)
        b_tr = sorted(set(batch_ids[i] for i in idxs if not is_val_arr[i]))
        b_va = sorted(set(batch_ids[i] for i in idxs if is_val_arr[i]))
        specs_c = [spec_ids[i] for i in idxs]
        n_spec_0 = len(set(spec_ids[i] for i in idxs if not is_val_arr[i]))
        n_spec_1 = len(set(spec_ids[i] for i in idxs if is_val_arr[i]))
        if min(n_spec_0, n_spec_1) >= 5:
            cv_name = "StratifiedGroupKFold(5, by=physical_specimen_id)"
            folds_c = list(StratifiedGroupKFold(n_splits=5).split(idxs, yb, specs_c))
        else:
            cv_name = "StratifiedKFold(5, shuffle=True, seed=42)"
            folds_c = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(idxs, yb))

        def _probe_matrix(X_mat: np.ndarray) -> Dict[str, Dict[str, float]]:
            out = {}
            for mname, fn in [
                ("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED))),
                ("HGBDT", lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=4, random_state=SEED)),
                ("RF", lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)),
            ]:
                oof_p = np.zeros(len(yb), dtype=np.float64)
                oof_pred = np.zeros(len(yb), dtype=np.int64)
                for f_tr, f_va in folds_c:
                    clf = fn()
                    clf.fit(X_mat[f_tr], yb[f_tr])
                    probs = clf.predict_proba(X_mat[f_va])[:, 1]
                    oof_p[f_va] = probs
                    oof_pred[f_va] = (probs >= 0.5).astype(np.int64)
                out[mname] = {
                    "acc": round(float(accuracy_score(yb, oof_pred)), 4),
                    "roc_auc": round(float(roc_auc_score(yb, oof_p)), 4),
                }
            return out

        res_c = {
            "n_total": int(len(idxs)),
            "n_r1_train": int((yb == 0).sum()),
            "n_r2_val": int((yb == 1).sum()),
            "r1_batches": b_tr,
            "r2_batches": b_va,
            "r1_specimens": n_spec_0,
            "r2_specimens": n_spec_1,
            "cv_strategy": cv_name,
            "raw": {
                "physics_40": _probe_matrix(Xp_4f_raw[idxs]),
                "seq_6ch_summary": _probe_matrix(seq_sum_raw[idxs]),
                "spatial_10ch_summary": _probe_matrix(sp_sum_raw[idxs]),
                "combined_126": _probe_matrix(comb_raw[idxs]),
            },
            "defended": {
                "physics_40": _probe_matrix(Xp_4f[idxs]),
                "seq_6ch_summary": _probe_matrix(seq_sum_def[idxs]),
                "spatial_10ch_summary": _probe_matrix(sp_sum_def[idxs]),
                "combined_126": _probe_matrix(comb_def[idxs]),
            },
        }

        # Single-feature separability
        raw_feats_c = []
        def_feats_c = []
        for fi, fname in enumerate(comb_names):
            vr = comb_raw[idxs, fi]
            vd = comb_def[idxs, fi]
            dr = cohens_d(vr[yb == 0], vr[yb == 1])
            ar = single_feature_auc(vr, yb)
            dd = cohens_d(vd[yb == 0], vd[yb == 1])
            ad = single_feature_auc(vd, yb)
            per_feat_auc_raw[fname].append(ar)
            per_feat_d_raw[fname].append(dr)
            per_feat_auc_def[fname].append(ad)
            per_feat_d_def[fname].append(dd)
            raw_feats_c.append({"feature": fname, "cohens_d": round(dr, 4), "abs_d": round(abs(dr), 4), "roc_auc": round(ar, 4)})
            def_feats_c.append({"feature": fname, "cohens_d": round(dd, 4), "abs_d": round(abs(dd), 4), "roc_auc": round(ad, 4)})
        raw_feats_c.sort(key=lambda x: (-x["roc_auc"], -x["abs_d"]))
        def_feats_c.sort(key=lambda x: (-x["roc_auc"], -x["abs_d"]))
        res_c["top10_raw_features"] = raw_feats_c[:10]
        res_c["top10_defended_features"] = def_feats_c[:10]
        section1["per_class"][cname] = res_c

        print(
            f"  [{cname}] ({cv_name}): "
            f"RAW comb LogReg={res_c['raw']['combined_126']['LogReg']['acc']:.4f} (AUC {res_c['raw']['combined_126']['LogReg']['roc_auc']:.4f}), "
            f"HGBDT={res_c['raw']['combined_126']['HGBDT']['acc']:.4f} | "
            f"DEF comb LogReg={res_c['defended']['combined_126']['LogReg']['acc']:.4f} (AUC {res_c['defended']['combined_126']['LogReg']['roc_auc']:.4f}), "
            f"HGBDT={res_c['defended']['combined_126']['HGBDT']['acc']:.4f}"
        )

    def _agg_top(auc_map, d_map, filter_prefix: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = []
        for fn in comb_names:
            if filter_prefix and not fn.startswith(filter_prefix):
                continue
            aucs = auc_map[fn]
            ds = d_map[fn]
            rows.append({
                "feature": fn,
                "mean_roc_auc_4cls": round(float(np.mean(aucs)), 4),
                "max_roc_auc_4cls": round(float(np.max(aucs)), 4),
                "mean_abs_cohens_d_4cls": round(float(np.mean(np.abs(ds))), 4),
                "signed_cohens_d_by_class": {CLASSES_4[i]: round(float(ds[i]), 4) for i in range(len(CLASSES_4))},
                "roc_auc_by_class": {CLASSES_4[i]: round(float(aucs[i]), 4) for i in range(len(CLASSES_4))},
            })
        rows.sort(key=lambda x: (-x["mean_roc_auc_4cls"], -x["mean_abs_cohens_d_4cls"]))
        return rows[:10]

    section1["top10_batch_separating_features"] = {
        "raw_all_126": _agg_top(per_feat_auc_raw, per_feat_d_raw),
        "defended_all_126": _agg_top(per_feat_auc_def, per_feat_d_def),
        "raw_physics_40_only": _agg_top(per_feat_auc_raw, per_feat_d_raw, filter_prefix="phys:"),
        "defended_physics_40_only": _agg_top(per_feat_auc_def, per_feat_d_def, filter_prefix="phys:"),
    }

    # =========================================================================
    # SECTION 2: SENSOR CALIBRATION DRIFT & DIAGNOSTIC ABLATIONS
    # =========================================================================
    print("\n=== SECTION 2: SENSOR CALIBRATION DRIFT & DIAGNOSTIC ABLATIONS ===")
    key_phys_series: Dict[str, np.ndarray] = {
        "peak_fz_raw_n": peak_fz_raw_n,
        "peak_fz_def_n": peak_fz_def_n,
        "peak_contact_area_def_mm2": peak_area_def_mm2,
        "early_compliance_mm2_per_n": Xp_4f[:, ALL_PHYS_NAMES.index("early_compliance_mm2_per_n")],
        "peak_compliance_mm2_per_n": Xp_4f[:, ALL_PHYS_NAMES.index("peak_compliance_mm2_per_n")],
        "hysteresis_pct": Xp_4f[:, ALL_PHYS_NAMES.index("hysteresis_pct")],
        "springback_pct": Xp_4f[:, ALL_PHYS_NAMES.index("springback_pct")],
        "shear_ratio_mu_mean": Xp_4f[:, ALL_PHYS_NAMES.index("shear_ratio_mu_mean")],
        "relax_pct": Xp_4f[:, ALL_PHYS_NAMES.index("relax_pct")],
        "taxel_cv_mean": Xp_4f[:, ALL_PHYS_NAMES.index("taxel_cv_mean")],
        "duration_s": Xp_4f[:, ALL_PHYS_NAMES.index("duration_s")],
        "crackle_drops_mean": Xp_4f[:, ALL_PHYS_NAMES.index("crackle_drops_mean")],
        "peak_kpa_per_n": Xp_4f[:, ALL_PHYS_NAMES.index("peak_kpa_per_n")],
        "resting_fz_offset_n": resting_fz_offset_n,
        "resting_taxel_l2": resting_taxel_l2,
    }

    drift_r1_vs_r2: Dict[str, Any] = {"pooled_4_multibatch_classes": {}, "per_class": {}}
    m4_tr_mask = np.zeros(len(active_rows), dtype=bool)
    m4_va_mask = np.zeros(len(active_rows), dtype=bool)
    m4_tr_mask[idx_p4_tr] = True
    m4_va_mask[idx_p4_va] = True

    def _shift_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        ks = ks_2samp(a, b)
        return {
            "r1_mean": round(float(np.mean(a)), 4),
            "r1_std": round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else 0.0,
            "r2_mean": round(float(np.mean(b)), 4),
            "r2_std": round(float(np.std(b, ddof=1)), 4) if len(b) > 1 else 0.0,
            "delta_mean": round(float(np.mean(b) - np.mean(a)), 4),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": float(f"{ks.pvalue:.3e}"),
            "cohens_d": round(cohens_d(a, b), 4),
        }

    for kname, arr in key_phys_series.items():
        drift_r1_vs_r2["pooled_4_multibatch_classes"][kname] = _shift_stats(arr[m4_tr_mask], arr[m4_va_mask])

    for cname in CLASSES_4:
        ci = CLASSES_6.index(cname)
        m1 = (y6 == ci) & (~is_val_arr)
        m2 = (y6 == ci) & is_val_arr
        drift_r1_vs_r2["per_class"][cname] = {
            kname: _shift_stats(arr[m1], arr[m2]) for kname, arr in key_phys_series.items()
        }

    # Calibration-to-calibration breakdown
    cal_summary = []
    for cid in sorted(set(cal_ids)):
        idxs = [i for i, c in enumerate(cal_ids) if c == cid]
        cal_summary.append({
            "calibration_id": cid,
            "n": len(idxs),
            "split": "independent_val" if is_val_arr[idxs[0]] else "train",
            "devices": dict(Counter(device_ids[i] for i in idxs)),
            "batches": dict(Counter(batch_ids[i] for i in idxs)),
            "classes": dict(Counter(CLASSES_6[y6[i]] for i in idxs)),
            "peak_fz_def_mean": round(float(np.mean(peak_fz_def_n[idxs])), 4),
            "peak_fz_def_std": round(float(np.std(peak_fz_def_n[idxs])), 4),
            "resting_fz_offset_mean": round(float(np.mean(resting_fz_offset_n[idxs])), 4),
            "early_compliance_mean": round(float(np.mean(key_phys_series["early_compliance_mm2_per_n"][idxs])), 4),
            "hysteresis_mean": round(float(np.mean(key_phys_series["hysteresis_pct"][idxs])), 4),
        })

    # --- Section 2(a): A_prime WITHOUT shortcut defences (RAW) vs WITH shortcut defences ---
    print("  [2a] Training A_prime WITHOUT shortcut defences (raw 4F+top2+alt2, exact Gen 5 recipe) ...")
    a_raw_model, a_raw_stats, a_raw_tel = train_gen5_from_scratch(
        [
            (Xp_4f_raw[idx_tr], Xs_4f_raw[idx_tr], Xsp_4f_raw[idx_tr], 1.0),
            (Xp_top_raw[idx_tr], Xs_top_raw[idx_tr], Xsp_top_raw[idx_tr], 0.85),
            (Xp_alt_raw[idx_tr], Xs_alt_raw[idx_tr], Xsp_alt_raw[idx_tr], 0.50),
        ],
        y6[idx_tr],
        n_classes=6,
        epochs=140,
        swa_start=110,
        seed=SEED,
        label="A_prime_RAW_no_shortcut_defences",
    )
    lg_a_raw_4f = eval_torch_model(a_raw_model, a_raw_stats, Xp_4f_raw[idx_va], Xs_4f_raw[idx_va], Xsp_4f_raw[idx_va])
    lg_a_raw_im = eval_torch_model(a_raw_model, a_raw_stats, Xp_im_raw[idx_va], Xs_im_raw[idx_va], Xsp_im_raw[idx_va])
    lg_a_raw_4f_p4 = eval_torch_model(a_raw_model, a_raw_stats, Xp_4f_raw[idx_p4_va], Xs_4f_raw[idx_p4_va], Xsp_4f_raw[idx_p4_va])[:, CLASSES_4_INDICES_IN_6]

    a_def_np = TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_A_prime_{REV_SHORT}.npz")
    lg_a_def_4f, _ = eval_np_model(a_def_np, Xp_4f[idx_va], Xs_4f[idx_va], Xsp_4f[idx_va])
    lg_a_def_im, _ = eval_np_model(a_def_np, Xp_im[idx_va], Xs_im[idx_va], Xsp_im[idx_va])
    lg_a_def_4f_p4, _ = eval_np_model(a_def_np, Xp_4f[idx_p4_va], Xs_4f[idx_p4_va], Xsp_4f[idx_p4_va])
    lg_a_def_4f_p4 = lg_a_def_4f_p4[:, CLASSES_4_INDICES_IN_6]

    m_a_raw_4f = compute_metrics(lg_a_raw_4f, y6[idx_va], 6)
    m_a_raw_im = compute_metrics(lg_a_raw_im, y6[idx_va], 6)
    m_a_raw_p4 = compute_metrics(lg_a_raw_4f_p4, y4_va, 4)
    m_a_def_4f = compute_metrics(lg_a_def_4f, y6[idx_va], 6, temp=float(a_def_np.temperature[0]))
    m_a_def_im = compute_metrics(lg_a_def_im, y6[idx_va], 6, temp=float(a_def_np.temperature[0]))
    m_a_def_p4 = compute_metrics(lg_a_def_4f_p4, y4_va, 4, temp=float(a_def_np.temperature[0]))

    ablation_2a = {
        "A_prime_RAW_no_shortcut_defences": {
            "train_seconds": a_raw_tel["seconds"],
            "final_train_loss": a_raw_tel["final_train_loss"],
            "primary_6class_4f": m_a_raw_4f,
            "primary_6class_sim2f_im": m_a_raw_im,
            "strict_4class_4f_projected": m_a_raw_p4,
        },
        "A_prime_DEFENDED_with_shortcut_defences": {
            "primary_6class_4f": m_a_def_4f,
            "primary_6class_sim2f_im": m_a_def_im,
            "strict_4class_4f_projected": m_a_def_p4,
        },
        "delta_defended_minus_raw_pp": {
            "primary_6class_4f_acc_pp": round((m_a_def_4f["joint_acc"] - m_a_raw_4f["joint_acc"]) * 100.0, 2),
            "primary_6class_sim2f_im_acc_pp": round((m_a_def_im["joint_acc"] - m_a_raw_im["joint_acc"]) * 100.0, 2),
            "strict_4class_4f_acc_pp": round((m_a_def_p4["joint_acc"] - m_a_raw_p4["joint_acc"]) * 100.0, 2),
        },
    }
    print(
        f"  [2a] A_prime RAW 4F={m_a_raw_4f['joint_acc']:.4f} / I+M={m_a_raw_im['joint_acc']:.4f} vs "
        f"DEFENDED 4F={m_a_def_4f['joint_acc']:.4f} / I+M={m_a_def_im['joint_acc']:.4f} "
        f"(delta 4F={ablation_2a['delta_defended_minus_raw_pp']['primary_6class_4f_acc_pp']:+.2f} pp)"
    )

    # --- Section 2(b): Modality Ablation (physics-only vs seq-only vs spatial-only vs full) ---
    print("  [2b] Running modality ablation (classical + TacNetV2 GPU) ...")
    seq_sum_im_def, _ = build_seq_summary(Xs_im)
    sp_sum_im_def, _ = build_spatial_summary(Xsp_im)
    comb_im_def = np.concatenate([Xp_im, seq_sum_im_def, sp_sum_im_def], axis=1)

    modality_classical: Dict[str, Any] = {}
    for mod_name, X_4f_m, X_im_m in [
        ("physics_only", Xp_4f, Xp_im),
        ("seq_only", seq_sum_def, seq_sum_im_def),
        ("spatial_only", sp_sum_def, sp_sum_im_def),
        ("full_combined", comb_def, comb_im_def),
    ]:
        modality_classical[mod_name] = {}
        for cname, fn in [
            ("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=SEED))),
            ("HGBDT", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)),
        ]:
            clf = fn()
            clf.fit(X_4f_m[idx_tr], y6[idx_tr])
            lg4 = np.log(np.clip(clf.predict_proba(X_4f_m[idx_va]), 1e-9, 1.0))
            lg2 = np.log(np.clip(clf.predict_proba(X_im_m[idx_va]), 1e-9, 1.0))
            modality_classical[mod_name][cname] = {
                "4f": compute_metrics(lg4, y6[idx_va], 6),
                "sim2f_im": compute_metrics(lg2, y6[idx_va], 6),
            }

    modality_tacnet: Dict[str, Any] = {
        "full": {"4f": m_a_def_4f, "sim2f_im": m_a_def_im},
    }
    views_a_def = [
        (Xp_4f[idx_tr], Xs_4f[idx_tr], Xsp_4f[idx_tr], 1.0),
        (Xp_top[idx_tr], Xs_top[idx_tr], Xsp_top[idx_tr], 0.85),
        (Xp_alt[idx_tr], Xs_alt[idx_tr], Xsp_alt[idx_tr], 0.50),
    ]
    for mod_name, up, us, usp in [
        ("physics_only", True, False, False),
        ("seq_only", False, True, False),
        ("spatial_only", False, False, True),
    ]:
        t_m = time.time()
        mm, mst = train_masked_tacnet(views_a_def, y6[idx_tr], n_classes=6, use_phys=up, use_seq=us, use_sp=usp, epochs=140, swa_start=110, seed=SEED)
        lg4 = eval_torch_model(mm, mst, Xp_4f[idx_va], Xs_4f[idx_va], Xsp_4f[idx_va])
        lg2 = eval_torch_model(mm, mst, Xp_im[idx_va], Xs_im[idx_va], Xsp_im[idx_va])
        modality_tacnet[mod_name] = {
            "train_seconds": round(time.time() - t_m, 1),
            "4f": compute_metrics(lg4, y6[idx_va], 6),
            "sim2f_im": compute_metrics(lg2, y6[idx_va], 6),
        }
        print(
            f"  [2b] TacNetV2 [{mod_name}]: 4F={modality_tacnet[mod_name]['4f']['joint_acc']:.4f} "
            f"(3-SKU={modality_tacnet[mod_name]['4f']['blind_3sku_acc']:.4f}, Fr={modality_tacnet[mod_name]['4f']['blind_freshness_acc']:.4f}) | "
            f"I+M={modality_tacnet[mod_name]['sim2f_im']['joint_acc']:.4f}"
        )

    # --- Section 2(c): Calibration / Normalization Ablations (Oracle Upper Bounds) ---
    print("  [2c] Running per-batch / per-calibration / split-level / oracle drift-removal diagnostics ...")

    # Build normalized versions of Xp_4f, Xs_4f, Xsp_4f (defended)
    # 1) Unsupervised split-level z-norm (z-score train globally, z-score independent_val globally — NO val labels used!)
    split_groups = ["val" if v else "train" for v in is_val_arr]
    Xp_split_z = znorm_by_group(Xp_4f, split_groups, axis_channel=False)
    Xs_split_z = znorm_by_group(Xs_4f, split_groups, axis_channel=True)
    Xsp_split_z = znorm_by_group(Xsp_4f, split_groups, axis_channel=True)
    Xp_top_split_z = znorm_by_group(Xp_top, split_groups, axis_channel=False)
    Xs_top_split_z = znorm_by_group(Xs_top, split_groups, axis_channel=True)
    Xsp_top_split_z = znorm_by_group(Xsp_top, split_groups, axis_channel=True)
    Xp_alt_split_z = znorm_by_group(Xp_alt, split_groups, axis_channel=False)
    Xs_alt_split_z = znorm_by_group(Xs_alt, split_groups, axis_channel=True)
    Xsp_alt_split_z = znorm_by_group(Xsp_alt, split_groups, axis_channel=True)
    Xp_im_split_z = znorm_by_group(Xp_im, split_groups, axis_channel=False)
    Xs_im_split_z = znorm_by_group(Xs_im, split_groups, axis_channel=True)
    Xsp_im_split_z = znorm_by_group(Xsp_im, split_groups, axis_channel=True)

    # 2) Per-calibration z-norm
    Xp_cal_z = znorm_by_group(Xp_4f, cal_ids, axis_channel=False)
    Xs_cal_z = znorm_by_group(Xs_4f, cal_ids, axis_channel=True)
    Xsp_cal_z = znorm_by_group(Xsp_4f, cal_ids, axis_channel=True)
    Xp_top_cal_z = znorm_by_group(Xp_top, cal_ids, axis_channel=False)
    Xs_top_cal_z = znorm_by_group(Xs_top, cal_ids, axis_channel=True)
    Xsp_top_cal_z = znorm_by_group(Xsp_top, cal_ids, axis_channel=True)
    Xp_alt_cal_z = znorm_by_group(Xp_alt, cal_ids, axis_channel=False)
    Xs_alt_cal_z = znorm_by_group(Xs_alt, cal_ids, axis_channel=True)
    Xsp_alt_cal_z = znorm_by_group(Xsp_alt, cal_ids, axis_channel=True)
    Xp_im_cal_z = znorm_by_group(Xp_im, cal_ids, axis_channel=False)
    Xs_im_cal_z = znorm_by_group(Xs_im, cal_ids, axis_channel=True)
    Xsp_im_cal_z = znorm_by_group(Xsp_im, cal_ids, axis_channel=True)

    # 3) Per-batch z-norm (note: single-class batches -> removes class mean too!)
    Xp_batch_z = znorm_by_group(Xp_4f, batch_ids, axis_channel=False)
    Xp_im_batch_z = znorm_by_group(Xp_im, batch_ids, axis_channel=False)

    # 4) Oracle class-agnostic global R2-vs-R1 drift removal (ONE single mean delta vector averaged across the 4 multi-batch classes!)
    def _global_r2_drift_align(arr: np.ndarray, axis_channel: bool = False) -> np.ndarray:
        deltas = []
        for cname in CLASSES_4:
            ci = CLASSES_6.index(cname)
            m1 = (y6 == ci) & (~is_val_arr)
            m2 = (y6 == ci) & is_val_arr
            if axis_channel:
                deltas.append(arr[m2].mean(axis=(0, 2), keepdims=True) - arr[m1].mean(axis=(0, 2), keepdims=True))
            else:
                deltas.append(arr[m2].mean(axis=0, keepdims=True) - arr[m1].mean(axis=0, keepdims=True))
        global_delta = np.mean(deltas, axis=0)
        out = arr.copy()
        out[idx_va] = (out[idx_va] - global_delta).astype(np.float32)
        return out

    Xp_glob_align = _global_r2_drift_align(Xp_4f, axis_channel=False)
    Xs_glob_align = _global_r2_drift_align(Xs_4f, axis_channel=True)
    Xsp_glob_align = _global_r2_drift_align(Xsp_4f, axis_channel=True)
    Xp_im_glob_align = _global_r2_drift_align(Xp_im, axis_channel=False)
    Xs_im_glob_align = _global_r2_drift_align(Xs_im, axis_channel=True)
    Xsp_im_glob_align = _global_r2_drift_align(Xsp_im, axis_channel=True)

    # 5) Oracle per-device+date / leave-one-class-out global drift removal (strictly non-leaking for each val class!)
    Xp_loco_align = Xp_4f.copy()
    for cname in CLASSES_4:
        ci = CLASSES_6.index(cname)
        other_deltas = []
        for other_c in CLASSES_4:
            if other_c == cname:
                continue
            oci = CLASSES_6.index(other_c)
            m1 = (y6 == oci) & (~is_val_arr)
            m2 = (y6 == oci) & is_val_arr
            other_deltas.append(Xp_4f[m2].mean(axis=0) - Xp_4f[m1].mean(axis=0))
        d_other = np.mean(other_deltas, axis=0)
        m_val_c = (y6 == ci) & is_val_arr
        Xp_loco_align[m_val_c] = Xp_4f[m_val_c] - d_other

    norm_ablation: Dict[str, Any] = {"classical_physics_40": {}, "tacnet_v2_gpu": {}}

    for nname, X_4f_n, X_im_n, note in [
        ("baseline_train_znorm", Xp_4f, Xp_im, "Standard train-fitted z-score"),
        ("unsupervised_split_znorm", Xp_split_z, Xp_im_split_z, "Label-free global z-score separately on train and independent_val"),
        ("per_calibration_znorm", Xp_cal_z, Xp_im_cal_z, "Z-score each calibration_id independently (warning: many calibrations are single-class)"),
        ("per_batch_znorm", Xp_batch_z, Xp_im_batch_z, "Z-score each batch_id independently (warning: every batch is 100% single-class -> removes inter-class means)"),
        ("oracle_global_r2_drift_removal", Xp_glob_align, Xp_im_glob_align, "Subtract ONE class-agnostic R2-vs-R1 mean shift vector averaged across 4 multi-batch classes"),
        ("oracle_loco_r2_drift_removal", Xp_loco_align, Xp_im_glob_align, "Leave-one-class-out R2-vs-R1 mean shift subtraction (zero target-class label leakage)"),
    ]:
        res_n = {"note": note}
        for cname, fn in [
            ("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=SEED))),
            ("HGBDT", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)),
        ]:
            clf = fn()
            clf.fit(X_4f_n[idx_tr], y6[idx_tr])
            lg4 = np.log(np.clip(clf.predict_proba(X_4f_n[idx_va]), 1e-9, 1.0))
            lg2 = np.log(np.clip(clf.predict_proba(X_im_n[idx_va]), 1e-9, 1.0))
            # Also strict 4-class (fit on idx_p4_tr -> eval on idx_p4_va)
            clf4 = fn()
            clf4.fit(X_4f_n[idx_p4_tr], y4_tr)
            lg4_strict = np.log(np.clip(clf4.predict_proba(X_4f_n[idx_p4_va]), 1e-9, 1.0))
            res_n[cname] = {
                "primary_6class_4f": compute_metrics(lg4, y6[idx_va], 6),
                "primary_6class_sim2f_im": compute_metrics(lg2, y6[idx_va], 6),
                "strict_4class_4f": compute_metrics(lg4_strict, y4_va, 4),
            }
        norm_ablation["classical_physics_40"][nname] = res_n
        print(
            f"  [2c-classical] {nname}: LogReg 6cls_4F={res_n['LogReg']['primary_6class_4f']['joint_acc']:.4f} "
            f"(Strict4={res_n['LogReg']['strict_4class_4f']['joint_acc']:.4f}) | "
            f"HGBDT 6cls_4F={res_n['HGBDT']['primary_6class_4f']['joint_acc']:.4f} "
            f"(Strict4={res_n['HGBDT']['strict_4class_4f']['joint_acc']:.4f})"
        )

    # TacNetV2 GPU normalization ablations (3 fast GPU runs)
    norm_ablation["tacnet_v2_gpu"]["baseline_train_znorm"] = {
        "primary_6class_4f": m_a_def_4f,
        "primary_6class_sim2f_im": m_a_def_im,
        "strict_4class_4f_projected": m_a_def_p4,
    }
    for nname, v_tr, va_4f, va_im, va_p4 in [
        (
            "unsupervised_split_znorm",
            [(Xp_split_z[idx_tr], Xs_split_z[idx_tr], Xsp_split_z[idx_tr], 1.0),
             (Xp_top_split_z[idx_tr], Xs_top_split_z[idx_tr], Xsp_top_split_z[idx_tr], 0.85),
             (Xp_alt_split_z[idx_tr], Xs_alt_split_z[idx_tr], Xsp_alt_split_z[idx_tr], 0.50)],
            (Xp_split_z[idx_va], Xs_split_z[idx_va], Xsp_split_z[idx_va]),
            (Xp_im_split_z[idx_va], Xs_im_split_z[idx_va], Xsp_im_split_z[idx_va]),
            (Xp_split_z[idx_p4_va], Xs_split_z[idx_p4_va], Xsp_split_z[idx_p4_va]),
        ),
        (
            "per_calibration_znorm",
            [(Xp_cal_z[idx_tr], Xs_cal_z[idx_tr], Xsp_cal_z[idx_tr], 1.0),
             (Xp_top_cal_z[idx_tr], Xs_top_cal_z[idx_tr], Xsp_top_cal_z[idx_tr], 0.85),
             (Xp_alt_cal_z[idx_tr], Xs_alt_cal_z[idx_tr], Xsp_alt_cal_z[idx_tr], 0.50)],
            (Xp_cal_z[idx_va], Xs_cal_z[idx_va], Xsp_cal_z[idx_va]),
            (Xp_im_cal_z[idx_va], Xs_im_cal_z[idx_va], Xsp_im_cal_z[idx_va]),
            (Xp_cal_z[idx_p4_va], Xs_cal_z[idx_p4_va], Xsp_cal_z[idx_p4_va]),
        ),
        (
            "oracle_global_r2_drift_removal",
            views_a_def,
            (Xp_glob_align[idx_va], Xs_glob_align[idx_va], Xsp_glob_align[idx_va]),
            (Xp_im_glob_align[idx_va], Xs_im_glob_align[idx_va], Xsp_im_glob_align[idx_va]),
            (Xp_glob_align[idx_p4_va], Xs_glob_align[idx_p4_va], Xsp_glob_align[idx_p4_va]),
        ),
    ]:
        if nname == "oracle_global_r2_drift_removal":
            # Evaluate already-trained A_prime_def on globally drift-aligned val tensors!
            lg4, _ = eval_np_model(a_def_np, *va_4f)
            lg2, _ = eval_np_model(a_def_np, *va_im)
            lgp4, _ = eval_np_model(a_def_np, *va_p4)
            t_used = float(a_def_np.temperature[0])
            norm_ablation["tacnet_v2_gpu"][nname] = {
                "primary_6class_4f": compute_metrics(lg4, y6[idx_va], 6, temp=t_used),
                "primary_6class_sim2f_im": compute_metrics(lg2, y6[idx_va], 6, temp=t_used),
                "strict_4class_4f_projected": compute_metrics(lgp4[:, CLASSES_4_INDICES_IN_6], y4_va, 4, temp=t_used),
            }
        else:
            tm, tst, ttel = train_gen5_from_scratch(v_tr, y6[idx_tr], n_classes=6, epochs=140, swa_start=110, seed=SEED, label=f"norm_{nname}")
            lg4 = eval_torch_model(tm, tst, *va_4f)
            lg2 = eval_torch_model(tm, tst, *va_im)
            lgp4 = eval_torch_model(tm, tst, *va_p4)
            norm_ablation["tacnet_v2_gpu"][nname] = {
                "train_seconds": ttel["seconds"],
                "primary_6class_4f": compute_metrics(lg4, y6[idx_va], 6),
                "primary_6class_sim2f_im": compute_metrics(lg2, y6[idx_va], 6),
                "strict_4class_4f_projected": compute_metrics(lgp4[:, CLASSES_4_INDICES_IN_6], y4_va, 4),
            }
        r_tn = norm_ablation["tacnet_v2_gpu"][nname]
        print(
            f"  [2c-TacNetV2] {nname}: 6cls_4F={r_tn['primary_6class_4f']['joint_acc']:.4f} | "
            f"I+M={r_tn['primary_6class_sim2f_im']['joint_acc']:.4f} | "
            f"Strict4={r_tn['strict_4class_4f_projected']['joint_acc']:.4f}"
        )

    section2 = {
        "r1_vs_r2_distribution_shift": drift_r1_vs_r2,
        "calibration_summary": cal_summary,
        "ablation_2a_raw_vs_defended": ablation_2a,
        "ablation_2b_modality": {"classical": modality_classical, "tacnet_v2_gpu": modality_tacnet},
        "ablation_2c_normalization": norm_ablation,
    }

    # =========================================================================
    # SECTION 3: SENSOR MAPPING, GLOVE & PER-FINGER AUDIT
    # =========================================================================
    print("\n=== SECTION 3: SENSOR MAPPING, GLOVE & PER-FINGER AUDIT ===")

    # 3A: Metadata-only audit across all 2,239 GOLD episodes in WS-B partition manifest (ZERO holdout tensor access!)
    gold_2239_by_bucket: Dict[str, Any] = {}
    gold_2239_dev_layout = Counter()
    gold_2239_total = 0
    for bname, rows in p6["splits"].items():
        gold_2239_total += len(rows)
        c_dl = Counter((str(r["device_id"]), tuple(r["finger_names"])) for r in rows)
        gold_2239_by_bucket[bname] = {
            "n": len(rows),
            "device_x_layout": {f"{d} | {'/'.join(fn)}": cnt for (d, fn), cnt in sorted(c_dl.items())},
        }
        gold_2239_dev_layout.update(c_dl)

    # 3B: Shift-manifest audit across all 253 unpacked manifests (checking glove_win_01 Dec 28 missing Index-Tip & glove_win_02 missing Ring-Tip)
    man_dev_layout = Counter()
    man_missing_index = []
    man_missing_ring = []
    for mr in manifest_audit_rows:
        fn = mr["finger_names"]
        fn_str = "/".join(fn) if fn else "EMPTY"
        for dev, cnt in mr["device_counts"].items():
            man_dev_layout[(dev, fn_str)] += cnt
        if "Index-Tip" not in fn:
            man_missing_index.append(mr)
        if "Ring-Tip" not in fn:
            man_missing_ring.append(mr)

    # 3C: Active 1,365 sensor orientation & per-finger force audit (by glove)
    active_1365_dev_layout = Counter((device_ids[i], "/".join(finger_names_list[i])) for i in range(len(active_rows)))
    finger_orient_by_glove: Dict[str, Dict[str, Any]] = {}
    for dev in sorted(set(device_ids)):
        dev_idxs = [i for i, d in enumerate(device_ids) if d == dev]
        f_agg: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for i in dev_idxs:
            for fn, st in supp_rows[i]["finger_stats"].items():
                for k, v in st.items():
                    f_agg[fn][k].append(v)
        finger_orient_by_glove[dev] = {
            "n_active_episodes": len(dev_idxs),
            "n_train": int(sum(1 for i in dev_idxs if not is_val_arr[i])),
            "n_val": int(sum(1 for i in dev_idxs if is_val_arr[i])),
            "per_finger": {
                fn: {
                    "n_episodes": len(vals["peak_fz_def_n"]),
                    "peak_fz_def_mean_n": round(float(np.mean(vals["peak_fz_def_n"])), 4),
                    "mean_fx_def_n": round(float(np.mean(vals["mean_fx_def_n"])), 4),
                    "mean_fy_def_n": round(float(np.mean(vals["mean_fy_def_n"])), 4),
                    "raw_neg_fz_frac_mean": round(float(np.mean(vals["raw_neg_fz_frac"])), 4),
                    "raw_rest_fz_mean_n": round(float(np.mean(vals["raw_rest_fz_n"])), 4),
                }
                for fn, vals in sorted(f_agg.items())
            },
        }

    # =========================================================================
    # SECTION 4 & 5: LOAD ALL 7 SAVED MODELS -> CONFUSION, DECOMPOSITION, PER-GLOVE, PER-FINGER, UNSEEN 117
    # =========================================================================
    print("\n=== SECTIONS 3D, 4 & 5: EVALUATING ALL 7 MODELS ON INDEPENDENT_VAL (475) ===")
    g5 = TacNetV2.load(REPO_DIR / "models/bakery_tacnet_v2.npz")
    saved_models: Dict[str, Tuple[TacNetV2, bool]] = {
        "Frozen_Gen5_RAW": (g5, False),
        "Frozen_Gen5_DEFENDED": (g5, True),
        "A_prime": (a_def_np, True),
        "B_prime_scratch": (TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_B_prime_scratch_{REV_SHORT}.npz"), True),
        "C_prime_scratch": (TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_C_prime_scratch_{REV_SHORT}.npz"), True),
        "B_prime_finetune": (TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_B_prime_finetune_{REV_SHORT}.npz"), True),
        "C_prime_finetune": (TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_C_prime_finetune_{REV_SHORT}.npz"), True),
        "E_prime_finetune": (TacNetV2.load(ROUND2_ROOT / f"artifacts/bakery_tacnet_E_prime_finetune_{REV_SHORT}.npz"), True),
    }

    val_y = y6[idx_va]
    val_post_mask = is_post_cutoff[idx_va]
    val_pre_mask = ~val_post_mask
    val_devs = [device_ids[i] for i in idx_va]
    val_batches = [batch_ids[i] for i in idx_va]

    # Single-finger arrays on independent_val (defended)
    val_single_finger_names = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    val_sf_indices: Dict[str, List[int]] = {fn: [] for fn in val_single_finger_names}
    val_sf_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fn in val_single_finger_names:
        xs_p, xs_s, xs_sp = [], [], []
        for pos_in_val, global_i in enumerate(idx_va):
            sf_map = supp_rows[global_i]["single_f_views"]
            if fn in sf_map:
                val_sf_indices[fn].append(pos_in_val)
                xs_p.append(sf_map[fn][0])
                xs_s.append(sf_map[fn][1])
                xs_sp.append(sf_map[fn][2])
        if xs_p:
            val_sf_arrays[fn] = (np.stack(xs_p), np.stack(xs_s), np.stack(xs_sp))

    per_glove_and_finger: Dict[str, Any] = {}
    section4_models: Dict[str, Any] = {}
    section5_models: Dict[str, Any] = {}

    for mname, (mdl, use_def) in saved_models.items():
        temp = float(mdl.temperature[0])
        xp4, xs4, xsp4 = (Xp_4f[idx_va], Xs_4f[idx_va], Xsp_4f[idx_va]) if use_def else (Xp_4f_raw[idx_va], Xs_4f_raw[idx_va], Xsp_4f_raw[idx_va])
        xp2, xs2, xsp2 = (Xp_im[idx_va], Xs_im[idx_va], Xsp_im[idx_va]) if use_def else (Xp_im_raw[idx_va], Xs_im_raw[idx_va], Xsp_im_raw[idx_va])
        xpt, xst, xspt = (Xp_top[idx_va], Xs_top[idx_va], Xsp_top[idx_va]) if use_def else (Xp_top_raw[idx_va], Xs_top_raw[idx_va], Xsp_top_raw[idx_va])

        lg4, _ = eval_np_model(mdl, xp4, xs4, xsp4)
        lg2, _ = eval_np_model(mdl, xp2, xs2, xsp2)
        lgt, _ = eval_np_model(mdl, xpt, xst, xspt)

        pr4 = softmax_np(lg4, temp).argmax(axis=1)
        pr2 = softmax_np(lg2, temp).argmax(axis=1)

        m4 = compute_metrics(lg4, val_y, 6, temp=temp)
        m2 = compute_metrics(lg2, val_y, 6, temp=temp)
        mt = compute_metrics(lgt, val_y, 6, temp=temp)

        cm4 = confusion_matrix(val_y, pr4, labels=list(range(6))).tolist()
        cm2 = confusion_matrix(val_y, pr2, labels=list(range(6))).tolist()

        # Per-class recall & precision
        per_cls_4f, per_cls_im = {}, {}
        for ci, cn in enumerate(CLASSES_6):
            mc = val_y == ci
            pc4 = pr4 == ci
            pc2 = pr2 == ci
            per_cls_4f[cn] = {
                "n": int(mc.sum()),
                "recall": round(float((pr4[mc] == ci).mean()), 4) if np.any(mc) else None,
                "precision": round(float((val_y[pc4] == ci).mean()), 4) if np.any(pc4) else 0.0,
                "predicted_count": int(pc4.sum()),
            }
            per_cls_im[cn] = {
                "n": int(mc.sum()),
                "recall": round(float((pr2[mc] == ci).mean()), 4) if np.any(mc) else None,
                "precision": round(float((val_y[pc2] == ci).mean()), 4) if np.any(pc2) else 0.0,
                "predicted_count": int(pc2.sum()),
            }

        # Per-batch recall on independent_val
        per_batch = {}
        for bid in sorted(set(val_batches)):
            mb = np.array([b == bid for b in val_batches], dtype=bool)
            cls_in_b = sorted(set(CLASSES_6[val_y[j]] for j in np.where(mb)[0]))
            per_batch[bid] = {
                "n": int(mb.sum()),
                "true_class": cls_in_b[0] if len(cls_in_b) == 1 else cls_in_b,
                "is_post_gen5_cutoff": bool(np.all(val_post_mask[mb])),
                "acc_4f": round(float((pr4[mb] == val_y[mb]).mean()), 4),
                "acc_sim2f_im": round(float((pr2[mb] == val_y[mb]).mean()), 4),
            }

        section4_models[mname] = {
            "metrics_4f": m4,
            "metrics_sim2f_index_middle": m2,
            "metrics_sim2f_top2": mt,
            "metrics_real2f": {"n": 0, "status": "UNKNOWN"},
            "confusion_matrix_6x6_4f": cm4,
            "confusion_matrix_6x6_sim2f_im": cm2,
            "per_class_4f": per_cls_4f,
            "per_class_sim2f_im": per_cls_im,
            "per_batch_recall": per_batch,
        }

        # Section 3D: Per-glove & per-finger breakdown
        glove_bd = {}
        for dev in sorted(set(val_devs)):
            md = np.array([d == dev for d in val_devs], dtype=bool)
            glove_bd[dev] = {
                "n": int(md.sum()),
                "acc_4f": round(float((pr4[md] == val_y[md]).mean()), 4),
                "acc_sim2f_im": round(float((pr2[md] == val_y[md]).mean()), 4),
                "classes": dict(Counter(CLASSES_6[val_y[j]] for j in np.where(md)[0])),
            }
        sf_bd = {}
        if use_def:
            for fn in val_single_finger_names:
                if fn in val_sf_arrays:
                    lgs_f, _ = eval_np_model(mdl, *val_sf_arrays[fn])
                    prs_f = softmax_np(lgs_f, temp).argmax(axis=1)
                    y_f = val_y[val_sf_indices[fn]]
                    sf_bd[fn] = {
                        "n": int(len(y_f)),
                        "acc": round(float((prs_f == y_f).mean()), 4),
                        "blind_3sku_acc": round(float(accuracy_score(y_f // 2, prs_f // 2)), 4),
                        "blind_freshness_acc": round(float(accuracy_score(y_f % 2, prs_f % 2)), 4),
                    }
        per_glove_and_finger[mname] = {
            "per_glove": glove_bd,
            "per_view": {
                "4F": m4["joint_acc"],
                "sim2f_index_middle_by_name": m2["joint_acc"],
                "sim2f_top2": mt["joint_acc"],
                "real_2f": "UNKNOWN (n=0)",
            },
            "single_finger_defended": sf_bd,
        }

        # Section 5: Pre-cutoff 358 vs Unseen Post-cutoff 117 breakdown + exact predicted class distribution on 117
        unseen_pred4 = Counter(CLASSES_6[int(p)] for p in pr4[val_post_mask])
        unseen_pred2 = Counter(CLASSES_6[int(p)] for p in pr2[val_post_mask])
        section5_models[mname] = {
            "pre_cutoff_358": {
                "n": int(val_pre_mask.sum()),
                "acc_4f": round(float((pr4[val_pre_mask] == val_y[val_pre_mask]).mean()), 4),
                "acc_sim2f_im": round(float((pr2[val_pre_mask] == val_y[val_pre_mask]).mean()), 4),
            },
            "unseen_post_cutoff_117": {
                "n": int(val_post_mask.sum()),
                "true_class": "soft_bun|verified_fresh (SOFT-FRESH-R2)",
                "acc_4f": round(float((pr4[val_post_mask] == val_y[val_post_mask]).mean()), 4),
                "acc_sim2f_im": round(float((pr2[val_post_mask] == val_y[val_post_mask]).mean()), 4),
                "predicted_dist_4f": {c: int(unseen_pred4.get(c, 0)) for c in CLASSES_6},
                "predicted_pct_4f": {c: round(100.0 * unseen_pred4.get(c, 0) / max(int(val_post_mask.sum()), 1), 1) for c in CLASSES_6},
                "predicted_dist_sim2f_im": {c: int(unseen_pred2.get(c, 0)) for c in CLASSES_6},
                "predicted_pct_sim2f_im": {c: round(100.0 * unseen_pred2.get(c, 0) / max(int(val_post_mask.sum()), 1), 1) for c in CLASSES_6},
            },
        }
        print(
            f"  [{mname}] 4F={m4['joint_acc']:.4f} (3SKU={m4['blind_3sku_acc']:.4f}, Fr={m4['blind_freshness_acc']:.4f}, KnFr={m4['known_sku_freshness_acc']:.4f}) | "
            f"I+M={m2['joint_acc']:.4f} | pre358_4F={section5_models[mname]['pre_cutoff_358']['acc_4f']:.4f} | "
            f"unseen117_4F={section5_models[mname]['unseen_post_cutoff_117']['acc_4f']:.4f} "
            f"top_pred={unseen_pred4.most_common(2)}"
        )

    # =========================================================================
    # SECTION 4B: FRESHNESS-INDICATOR INVERSION CHECK (R1 vs R2)
    # =========================================================================
    print("\n=== SECTION 4B: FRESHNESS-INDICATOR INVERSION CHECK (R1 vs R2) ===")
    inversion_features = [
        "early_compliance_mm2_per_n",
        "peak_compliance_mm2_per_n",
        "hysteresis_pct",
        "springback_pct",
        "peak_fz_def_n",
        "peak_contact_area_def_mm2",
        "relax_pct",
        "shear_ratio_mu_mean",
        "crackle_drops_mean",
        "taxel_cv_mean",
        "peak_kpa_per_n",
    ]
    inversions: Dict[str, Any] = {"croissant_r1_vs_r2": {}, "all_3sku_r1_fresh_vs_stale_and_r2_shift": {}}
    # Croissant has BOTH fresh (0) and stale (1) in R1 (train) AND R2 (val)
    for fn in inversion_features:
        arr = key_phys_series[fn]
        cf_r1 = arr[(y6 == 0) & (~is_val_arr)]
        cs_r1 = arr[(y6 == 1) & (~is_val_arr)]
        cf_r2 = arr[(y6 == 0) & is_val_arr]
        cs_r2 = arr[(y6 == 1) & is_val_arr]
        diff_r1 = float(np.mean(cf_r1) - np.mean(cs_r1))
        diff_r2 = float(np.mean(cf_r2) - np.mean(cs_r2))
        sign_flipped = (diff_r1 * diff_r2) < 0.0
        # Also check whether R2 fresh shifts toward R1 stale (or R2 stale shifts toward R1 fresh)
        r2_fresh_closer_to_r1_stale = abs(np.mean(cf_r2) - np.mean(cs_r1)) < abs(np.mean(cf_r2) - np.mean(cf_r1))
        r2_stale_closer_to_r1_fresh = abs(np.mean(cs_r2) - np.mean(cf_r1)) < abs(np.mean(cs_r2) - np.mean(cs_r1))
        inversions["croissant_r1_vs_r2"][fn] = {
            "r1_fresh_mean": round(float(np.mean(cf_r1)), 4),
            "r1_stale_mean": round(float(np.mean(cs_r1)), 4),
            "r1_fresh_minus_stale": round(diff_r1, 4),
            "r2_fresh_mean": round(float(np.mean(cf_r2)), 4),
            "r2_stale_mean": round(float(np.mean(cs_r2)), 4),
            "r2_fresh_minus_stale": round(diff_r2, 4),
            "fresh_vs_stale_sign_inverted_in_r2": bool(sign_flipped),
            "r2_fresh_closer_to_r1_stale_than_r1_fresh": bool(r2_fresh_closer_to_r1_stale),
            "r2_stale_closer_to_r1_fresh_than_r1_stale": bool(r2_stale_closer_to_r1_fresh),
        }

    # Soft bun (fresh R1 vs stale R1 vs fresh R2) and White sandwich bread (fresh R1 vs stale R1 vs stale R2)
    for sku_name, c_fresh, c_stale, r2_cls, r2_label in [
        ("soft_bun", 2, 3, 2, "R2_fresh_unseen_117"),
        ("white_sandwich_bread", 4, 5, 5, "R2_stale"),
    ]:
        inversions["all_3sku_r1_fresh_vs_stale_and_r2_shift"][sku_name] = {}
        for fn in inversion_features:
            arr = key_phys_series[fn]
            f_r1 = float(np.mean(arr[(y6 == c_fresh) & (~is_val_arr)]))
            s_r1 = float(np.mean(arr[(y6 == c_stale) & (~is_val_arr)]))
            val_r2 = float(np.mean(arr[(y6 == r2_cls) & is_val_arr]))
            same_r1 = f_r1 if r2_cls == c_fresh else s_r1
            opp_r1 = s_r1 if r2_cls == c_fresh else f_r1
            inverted_toward_opposite = abs(val_r2 - opp_r1) < abs(val_r2 - same_r1)
            inversions["all_3sku_r1_fresh_vs_stale_and_r2_shift"][sku_name][fn] = {
                "r1_fresh_mean": round(f_r1, 4),
                "r1_stale_mean": round(s_r1, 4),
                f"{r2_label}_mean": round(val_r2, 4),
                "r2_closer_to_opposite_freshness_in_r1": bool(inverted_toward_opposite),
            }

    # =========================================================================
    # SECTION 5B: WHY SOFT-FRESH-R2 (117 UNSEEN EPS) IS MISCLASSIFIED (CENTROID & FEATURE ANALYSIS)
    # =========================================================================
    print("\n=== SECTION 5B: WHY SOFT-FRESH-R2 (117 UNSEEN) IS MISCLASSIFIED ===")
    pm_tr = Xp_4f[idx_tr].mean(axis=0)
    ps_tr = np.maximum(Xp_4f[idx_tr].std(axis=0), 1e-6)
    Z_tr = (Xp_4f[idx_tr] - pm_tr) / ps_tr
    Z_unseen = (Xp_4f[idx_va[val_post_mask]] - pm_tr) / ps_tr
    mu_unseen = Z_unseen.mean(axis=0)

    centroid_dists = {}
    train_centroids = {}
    for ci, cn in enumerate(CLASSES_6):
        c_mu = Z_tr[y6[idx_tr] == ci].mean(axis=0)
        train_centroids[cn] = c_mu
        centroid_dists[cn] = round(float(np.linalg.norm(mu_unseen - c_mu)), 4)

    # Same in raw Gen 5 feature space (using Gen 5's own phys_mean / phys_std!)
    Z_tr_g5 = (Xp_4f_raw[idx_tr] - g5.phys_mean) / np.maximum(g5.phys_std, 1e-6)
    Z_unseen_g5 = (Xp_4f_raw[idx_va[val_post_mask]] - g5.phys_mean) / np.maximum(g5.phys_std, 1e-6)
    mu_unseen_g5 = Z_unseen_g5.mean(axis=0)
    centroid_dists_g5_raw = {
        cn: round(float(np.linalg.norm(mu_unseen_g5 - Z_tr_g5[y6[idx_tr] == ci].mean(axis=0))), 4)
        for ci, cn in enumerate(CLASSES_6)
    }

    # Top-10 features pulling SOFT-FRESH-R2 away from SOFT-FRESH-R1 and toward its nearest wrong class
    nearest_wrong = min((c for c in CLASSES_6 if c != "soft_bun|verified_fresh"), key=lambda c: centroid_dists[c])
    c_true_mu = train_centroids["soft_bun|verified_fresh"]
    c_wrong_mu = train_centroids[nearest_wrong]
    pull_rows = []
    for fi, fname in enumerate(ALL_PHYS_NAMES):
        d_true = abs(float(mu_unseen[fi] - c_true_mu[fi]))
        d_wrong = abs(float(mu_unseen[fi] - c_wrong_mu[fi]))
        pull_rows.append({
            "feature": fname,
            "soft_fresh_r1_z": round(float(c_true_mu[fi]), 3),
            "soft_fresh_r2_unseen_z": round(float(mu_unseen[fi]), 3),
            f"{nearest_wrong}_r1_z": round(float(c_wrong_mu[fi]), 3),
            "delta_r2_minus_r1_z": round(float(mu_unseen[fi] - c_true_mu[fi]), 3),
            "closer_to_wrong_by_z": round(float(d_true - d_wrong), 3),
        })
    pull_rows.sort(key=lambda x: -x["closer_to_wrong_by_z"])

    section3 = {
        "gold_2239_metadata_audit_zero_holdout_tensors": {
            "total_gold_episodes": gold_2239_total,
            "overall_device_x_layout": {f"{d} | {'/'.join(fn)}": cnt for (d, fn), cnt in sorted(gold_2239_dev_layout.items())},
            "by_ws_b_bucket": gold_2239_by_bucket,
        },
        "unpacked_253_manifests_audit": {
            "total_manifests": len(manifest_audit_rows),
            "device_x_layout_episode_counts": {f"{d} | {fn}": cnt for (d, fn), cnt in sorted(man_dev_layout.items())},
            "manifests_missing_index_tip_count": len(man_missing_index),
            "manifests_missing_index_tip_summary": [
                {"dir": m["dir"], "finger_names": m["finger_names"], "n_episodes": m["n_episodes"], "devices": m["device_counts"], "dates": m["date_counts"]}
                for m in man_missing_index
            ],
            "manifests_missing_ring_tip_count": len(man_missing_ring),
            "manifests_missing_ring_tip_devices": dict(Counter(d for m in man_missing_ring for d in m["device_counts"])),
            "manifests_missing_ring_tip_layouts": dict(Counter("/".join(m["finger_names"]) for m in man_missing_ring)),
        },
        "active_1365_audit": {
            "device_x_layout": {f"{d} | {fn}": cnt for (d, fn), cnt in sorted(active_1365_dev_layout.items())},
            "orientation_and_force_by_glove": finger_orient_by_glove,
        },
        "independent_val_per_glove_and_per_finger": per_glove_and_finger,
    }

    section4 = {
        "class_order_6x6": CLASSES_6,
        "models": section4_models,
        "freshness_indicator_inversions": inversions,
    }

    section5 = {
        "independent_val_total": int(len(val_y)),
        "pre_gen5_cutoff_overlap_n": int(val_pre_mask.sum()),
        "strictly_unseen_post_cutoff_n": int(val_post_mask.sum()),
        "unseen_post_cutoff_batches": dict(Counter(val_batches[j] for j in np.where(val_post_mask)[0])),
        "unseen_post_cutoff_devices": dict(Counter(val_devs[j] for j in np.where(val_post_mask)[0])),
        "models": section5_models,
        "unseen_117_feature_space_diagnosis": {
            "nearest_wrong_train_class_defended": nearest_wrong,
            "l2_dist_to_train_r1_centroids_defended": centroid_dists,
            "l2_dist_to_train_r1_centroids_g5_raw": centroid_dists_g5_raw,
            "top12_features_pulling_soft_fresh_r2_away_from_r1": pull_rows[:12],
        },
    }

    end_utc = datetime.now(timezone.utc).isoformat()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 3) if torch.cuda.is_available() else 0.0

    report = {
        "schema": "paxini_ws_d_root_cause_audit_v1",
        "start_utc": start_utc,
        "end_utc": end_utc,
        "total_seconds": round(time.time() - t_start, 1),
        "runtime_id": "runtimes/ws-b4-gen5-repro-l4",
        "gpu": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "hf_revision": HF_REVISION,
        "p6_split_sha256": p6_sha,
        "p4_split_sha256": p4_sha,
        "untouched_final_holdout_locked_out_n": len(forbidden_holdout_shas),
        "hard_surface_session_touched": False,
        "model_promoted": False,
        "section1_batch_shortcuts": section1,
        "section2_calibration_drift_and_ablations": section2,
        "section3_sensor_mapping_glove_finger": section3,
        "section4_label_quality_and_confusion": section4,
        "section5_gen5_overlap_and_unseen_117": section5,
    }

    json_path = OUT_DIR / f"root_cause_audit_{REV_SHORT}.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # GENERATE STRUCTURED MARKDOWN REPORT
    # =========================================================================
    md = build_markdown_report(report)
    md_path = OUT_DIR / f"root_cause_audit_{REV_SHORT}.md"
    md_path.write_text(md, encoding="utf-8")

    print(f"\n=== AUDIT COMPLETE in {report['total_seconds']}s ===")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")


def build_markdown_report(r: Dict[str, Any]) -> str:
    s1 = r["section1_batch_shortcuts"]
    s2 = r["section2_calibration_drift_and_ablations"]
    s3 = r["section3_sensor_mapping_glove_finger"]
    s4 = r["section4_label_quality_and_confusion"]
    s5 = r["section5_gen5_overlap_and_unseen_117"]

    lines: List[str] = []
    lines.append("# WS-D Quantitative Root-Cause Audit (f5e872b4)")
    lines.append("")
    lines.append(f"- **Runtime:** `{r['runtime_id']}` ({r['gpu']}, peak PyTorch VRAM `{r['peak_vram_gb']} GB`)")
    lines.append(f"- **Dataset Revision:** `{r['hf_revision']}` | **P6 Split SHA-256:** `{r['p6_split_sha256']}`")
    lines.append(f"- **Safety Guards:** `untouched_final_holdout` (`{r['untouched_final_holdout_locked_out_n']}` eps) LOCKED OUT; hard-surface session untouched; **NO model promoted**.")
    lines.append(f"- **Run Window:** `{r['start_utc']}` -> `{r['end_utc']}` (`{r['total_seconds']}s`)")
    lines.append("")

    # Section 1
    lines.append("## 1. Collection Batch Shortcuts (Active-Contact Batch-ID Probe Within a Single Class)")
    lines.append("")
    lines.append("5-fold CV predicting `batch_id` (R1 vs R2) strictly within a single bread/freshness class from **active-contact features only**:")
    lines.append("")
    lines.append("| Class | R1/R2 (n) | CV | Modality | RAW LogReg Acc (AUC) | RAW HGBDT Acc (AUC) | DEF LogReg Acc (AUC) | DEF HGBDT Acc (AUC) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cn in CLASSES_4:
        c = s1["per_class"][cn]
        for mod in ["physics_40", "seq_6ch_summary", "spatial_10ch_summary", "combined_126"]:
            rr = c["raw"][mod]
            dd = c["defended"][mod]
            lines.append(
                f"| `{cn}` | {c['n_r1_train']}/{c['n_r2_val']} | {c['cv_strategy'].split('(')[0]} | `{mod}` "
                f"| {rr['LogReg']['acc']:.4f} ({rr['LogReg']['roc_auc']:.4f}) "
                f"| {rr['HGBDT']['acc']:.4f} ({rr['HGBDT']['roc_auc']:.4f}) "
                f"| {dd['LogReg']['acc']:.4f} ({dd['LogReg']['roc_auc']:.4f}) "
                f"| {dd['HGBDT']['acc']:.4f} ({dd['HGBDT']['roc_auc']:.4f}) |"
            )
    lines.append("")
    lines.append("### Top-10 Most Batch-Separating Active-Contact Features (Mean Across 4 Multi-Batch Classes)")
    lines.append("")
    lines.append("#### RAW Active-Contact Features")
    lines.append("| Rank | Feature | Mean ROC-AUC | Mean |Cohen's d| | Max ROC-AUC |")
    lines.append("|---:|---|---:|---:|---:|")
    for i, row in enumerate(s1["top10_batch_separating_features"]["raw_all_126"], 1):
        lines.append(f"| {i} | `{row['feature']}` | {row['mean_roc_auc_4cls']:.4f} | {row['mean_abs_cohens_d_4cls']:.4f} | {row['max_roc_auc_4cls']:.4f} |")
    lines.append("")
    lines.append("#### DEFENDED Active-Contact Features (After `apply_shortcut_defences`)")
    lines.append("| Rank | Feature | Mean ROC-AUC | Mean |Cohen's d| | Max ROC-AUC |")
    lines.append("|---:|---|---:|---:|---:|")
    for i, row in enumerate(s1["top10_batch_separating_features"]["defended_all_126"], 1):
        lines.append(f"| {i} | `{row['feature']}` | {row['mean_roc_auc_4cls']:.4f} | {row['mean_abs_cohens_d_4cls']:.4f} | {row['max_roc_auc_4cls']:.4f} |")
    lines.append("")

    # Section 2
    lines.append("## 2. Sensor Calibration Drift Across Batches & Diagnostic Ablations")
    lines.append("")
    lines.append("### 2.1 Pooled R1 vs R2 Distribution Shift (4 Multi-Batch Classes)")
    lines.append("| Feature | R1 Mean +/- Std | R2 Mean +/- Std | Delta | KS Stat | Cohen's d |")
    lines.append("|---|---|---|---|---:|---:|")
    for kname, st in s2["r1_vs_r2_distribution_shift"]["pooled_4_multibatch_classes"].items():
        lines.append(f"| `{kname}` | {st['r1_mean']} +/- {st['r1_std']} | {st['r2_mean']} +/- {st['r2_std']} | {st['delta_mean']:+.4f} | {st['ks_stat']:.4f} | {st['cohens_d']:+.4f} |")
    lines.append("")

    lines.append("### 2.2 Ablation 2a: `A_prime` WITHOUT vs WITH `apply_shortcut_defences` (`train 890 -> indep_val 475`)")
    a2a = s2["ablation_2a_raw_vs_defended"]
    lines.append("| Variant | 6-Class 4F Acc | 6-Class Sim-2F (I+M) Acc | Strict 4-Class 4F Acc | 3-SKU Acc (4F) | Blind Freshness Acc (4F) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for vkey, vlabel in [("A_prime_RAW_no_shortcut_defences", "A_prime (RAW, no defences)"), ("A_prime_DEFENDED_with_shortcut_defences", "A_prime (DEFENDED)")]:
        v = a2a[vkey]
        lines.append(
            f"| {vlabel} | {v['primary_6class_4f']['joint_acc']:.4f} | {v['primary_6class_sim2f_im']['joint_acc']:.4f} "
            f"| {v['strict_4class_4f_projected']['joint_acc']:.4f} | {v['primary_6class_4f']['blind_3sku_acc']:.4f} | {v['primary_6class_4f']['blind_freshness_acc']:.4f} |"
        )
    d2a = a2a["delta_defended_minus_raw_pp"]
    lines.append(f"\nExact shortcut-defence delta (DEFENDED - RAW): **4F = `{d2a['primary_6class_4f_acc_pp']:+.2f} pp`**, **Sim-2F (I+M) = `{d2a['primary_6class_sim2f_im_acc_pp']:+.2f} pp`**, **Strict 4-Class = `{d2a['strict_4class_4f_acc_pp']:+.2f} pp`**.")
    lines.append("")

    lines.append("### 2.3 Ablation 2b: Modality Ablation (`train 890 -> indep_val 475`, Defended)")
    lines.append("| Modality | LogReg 4F | HGBDT 4F | TacNetV2 4F | TacNetV2 Sim-2F (I+M) | TacNetV2 3-SKU (4F) | TacNetV2 Freshness (4F) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m_cl, m_tn in [("physics_only", "physics_only"), ("seq_only", "seq_only"), ("spatial_only", "spatial_only"), ("full_combined", "full")]:
        cl = s2["ablation_2b_modality"]["classical"][m_cl]
        tn = s2["ablation_2b_modality"]["tacnet_v2_gpu"][m_tn]
        lines.append(
            f"| `{m_tn}` | {cl['LogReg']['4f']['joint_acc']:.4f} | {cl['HGBDT']['4f']['joint_acc']:.4f} "
            f"| {tn['4f']['joint_acc']:.4f} | {tn['sim2f_im']['joint_acc']:.4f} "
            f"| {tn['4f']['blind_3sku_acc']:.4f} | {tn['4f']['blind_freshness_acc']:.4f} |"
        )
    lines.append("")

    lines.append("### 2.4 Ablation 2c: Normalization / Calibration Alignment Diagnostic (`train 890 -> indep_val 475`)")
    lines.append("| Normalization Variant | LogReg 6-Cls 4F | HGBDT 6-Cls 4F | LogReg Strict-4 4F | HGBDT Strict-4 4F | TacNetV2 6-Cls 4F | TacNetV2 Sim-2F (I+M) | TacNetV2 Strict-4 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for nname, cl in s2["ablation_2c_normalization"]["classical_physics_40"].items():
        tn = s2["ablation_2c_normalization"]["tacnet_v2_gpu"].get(nname)
        tn_4f = f"{tn['primary_6class_4f']['joint_acc']:.4f}" if tn else "—"
        tn_2f = f"{tn['primary_6class_sim2f_im']['joint_acc']:.4f}" if tn else "—"
        tn_s4 = f"{tn['strict_4class_4f_projected']['joint_acc']:.4f}" if tn else "—"
        lines.append(
            f"| `{nname}` | {cl['LogReg']['primary_6class_4f']['joint_acc']:.4f} | {cl['HGBDT']['primary_6class_4f']['joint_acc']:.4f} "
            f"| {cl['LogReg']['strict_4class_4f']['joint_acc']:.4f} | {cl['HGBDT']['strict_4class_4f']['joint_acc']:.4f} "
            f"| {tn_4f} | {tn_2f} | {tn_s4} |"
        )
    lines.append("")

    # Section 3
    lines.append("## 3. Sensor Mapping, Glove & Per-Finger Audit")
    lines.append("")
    lines.append(f"- **2,239 GOLD Episodes (metadata only; 0 holdout tensors accessed):**")
    for k, v in s3["gold_2239_metadata_audit_zero_holdout_tensors"]["overall_device_x_layout"].items():
        lines.append(f"  - `{k}`: **{v}**")
    lines.append(f"- **Unpacked 253 Shift Manifests:** `{s3['unpacked_253_manifests_audit']['manifests_missing_index_tip_count']}` manifests missing `Index-Tip` (all `glove_win_01`, Dec 28); `{s3['unpacked_253_manifests_audit']['manifests_missing_ring_tip_count']}` manifests missing `Ring-Tip` (`{s3['unpacked_253_manifests_audit']['manifests_missing_ring_tip_devices']}`).")
    lines.append("- **Real 2F episodes:** `n = 0 (UNKNOWN)`. All 2F numbers below are strictly **Simulated 2F (`Index-Tip + Middle-Tip` by name)**.")
    lines.append("")
    lines.append("### Per-Glove & Per-Finger Accuracy on `independent_val` (475)")
    lines.append("| Model | 4F Overall | Sim-2F (I+M) | glove_win_01 (4F / I+M) | glove_win_02 (4F / I+M) | Index-Only | Middle-Only | Ring-Only | Little-Only |")
    lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for mname, pg in s3["independent_val_per_glove_and_per_finger"].items():
        g1 = pg["per_glove"].get("glove_win_01")
        g2 = pg["per_glove"].get("glove_win_02")
        g1_s = f"{g1['acc_4f']:.4f} / {g1['acc_sim2f_im']:.4f} (n={g1['n']})" if g1 else "—"
        g2_s = f"{g2['acc_4f']:.4f} / {g2['acc_sim2f_im']:.4f} (n={g2['n']})" if g2 else "—"
        sf = pg["single_finger_defended"]
        sf_cols = [f"{sf[f]['acc']:.4f}" if f in sf else "—" for f in ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]]
        lines.append(f"| `{mname}` | {pg['per_view']['4F']:.4f} | {pg['per_view']['sim2f_index_middle_by_name']:.4f} | {g1_s} | {g2_s} | {' | '.join(sf_cols)} |")
    lines.append("")

    # Section 4
    lines.append("## 4. Label Quality & Confusion Decomposition (`independent_val`, n=475)")
    lines.append("")
    lines.append("| Model | 4F Joint Acc | 4F Macro-F1 | 4F 3-SKU Acc | 4F Blind Fresh | 4F Known-SKU Fresh | Sim-2F (I+M) Joint | Sim-2F 3-SKU | Sim-2F Blind Fresh | Sim-2F Known-SKU Fresh |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mname, md in s4["models"].items():
        m4 = md["metrics_4f"]
        m2 = md["metrics_sim2f_index_middle"]
        lines.append(
            f"| `{mname}` | {m4['joint_acc']:.4f} | {m4['macro_f1']:.4f} | {m4['blind_3sku_acc']:.4f} | {m4['blind_freshness_acc']:.4f} | {m4['known_sku_freshness_acc']:.4f} "
            f"| {m2['joint_acc']:.4f} | {m2['blind_3sku_acc']:.4f} | {m2['blind_freshness_acc']:.4f} | {m2['known_sku_freshness_acc']:.4f} |"
        )
    lines.append("")
    lines.append("### Freshness-Indicator Inversion Check (Croissant R1 vs R2)")
    lines.append("| Feature | R1 Fresh - Stale | R2 Fresh - Stale | Sign Inverted? | R2 Fresh Closer to R1 Stale? | R2 Stale Closer to R1 Fresh? |")
    lines.append("|---|---:|---:|:---:|:---:|:---:|")
    for fn, inv in s4["freshness_indicator_inversions"]["croissant_r1_vs_r2"].items():
        lines.append(
            f"| `{fn}` | {inv['r1_fresh_minus_stale']:+.4f} | {inv['r2_fresh_minus_stale']:+.4f} "
            f"| {'YES' if inv['fresh_vs_stale_sign_inverted_in_r2'] else 'no'} "
            f"| {'YES' if inv['r2_fresh_closer_to_r1_stale_than_r1_fresh'] else 'no'} "
            f"| {'YES' if inv['r2_stale_closer_to_r1_fresh_than_r1_stale'] else 'no'} |"
        )
    lines.append("")

    # Section 5
    lines.append("## 5. Gen 5 Pretraining Overlap (358) vs Strictly Unseen Post-Cutoff (117 `SOFT-FRESH-R2`)")
    lines.append("")
    lines.append("| Model | Pre-Cutoff 358 (4F / I+M) | Unseen 117 (4F / I+M) | Unseen 117 Predicted Class Distribution (4F) |")
    lines.append("|---|---|---|---|")
    for mname, d5 in s5["models"].items():
        pre = d5["pre_cutoff_358"]
        un = d5["unseen_post_cutoff_117"]
        top_preds = ", ".join(f"{k}: {v} ({un['predicted_pct_4f'][k]}%)" for k, v in sorted(un["predicted_dist_4f"].items(), key=lambda kv: -kv[1]) if v > 0)
        lines.append(f"| `{mname}` | {pre['acc_4f']:.4f} / {pre['acc_sim2f_im']:.4f} | {un['acc_4f']:.4f} / {un['acc_sim2f_im']:.4f} | {top_preds} |")
    lines.append("")
    diag5 = s5["unseen_117_feature_space_diagnosis"]
    lines.append(f"### Feature-Space Diagnosis of `SOFT-FRESH-R2` (117 Unseen Episodes)")
    lines.append(f"- Nearest wrong `train` (R1) class centroid (defended): **`{diag5['nearest_wrong_train_class_defended']}`**")
    lines.append(f"- L2 distances to `train` (R1) centroids (defended): `{diag5['l2_dist_to_train_r1_centroids_defended']}`")
    lines.append(f"- L2 distances to `train` (R1) centroids (Gen 5 RAW): `{diag5['l2_dist_to_train_r1_centroids_g5_raw']}`")
    lines.append("")
    lines.append("| Feature | SOFT-FRESH-R1 z | SOFT-FRESH-R2 (Unseen) z | Nearest Wrong Class z | Delta (R2-R1) z | Closer to Wrong by z |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in diag5["top12_features_pulling_soft_fresh_r2_away_from_r1"][:10]:
        wkey = f"{diag5['nearest_wrong_train_class_defended']}_r1_z"
        lines.append(
            f"| `{row['feature']}` | {row['soft_fresh_r1_z']:+.3f} | {row['soft_fresh_r2_unseen_z']:+.3f} "
            f"| {row[wkey]:+.3f} | {row['delta_r2_minus_r1_z']:+.3f} | {row['closer_to_wrong_by_z']:+.3f} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
