#!/usr/bin/env python3
"""Train and export `TacNetV2` (3-branch 85-taxel spatial + temporal + physics) to pure-NumPy `.npz`.

Gen 8+ Showcase-Grade Multi-Task Ensemble Recipe (runs on CUDA GPU or CPU):
  - Multi-view physical training: combines native 4-finger recordings with physically
    cropped 2-finger views (top-2 opposing force tips + Index+Middle + secondary 2-finger
    pair) strictly grouped by specimen so ONE checkpoint works on 4F, 2F, and Index+Middle.
  - Multi-task supervision directly on the 6-class logits via `logsumexp`:
    joint 6-class + 3-SKU + blind freshness + SKU-conditioned freshness.
  - Physical domain randomization: per-sample channel gain jitter, baseline noise,
    12% taxel spatial dropout, +-5 bin time shifts, spatial/temporal branch dropout,
    Mixup, CosineAnnealing + SWA with exact post-SWA BatchNorm recalibration.
  - Backwards-compatible multi-seed ensemble + temporal TTA (`m1__*`, `m2__*` optional keys;
    member 0 stays in `REQUIRED_V2_WEIGHT_KEYS` for full backwards compatibility).
  - Robust CV grouping: preserves normal 1-8 touch `physical_specimen_id` groups, and
    chronologically chunks stuck batch-wide IDs (e.g. `...-L01-P0001` repeating >8x)
    into contiguous 3-touch chunks so new-glove days split across train/val cleanly.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    DEFAULT_BAKERY_SPOKEN_TEMPLATES,
    ENSEMBLE_MEMBER_WEIGHT_KEYS,
    TACNET_V2_ARCH,
    TACNET_V2_SCHEMA,
    TacNetV2,
    build_torch_tacnet_v2,
    export_torch_tacnet_v2_weights,
    extract_spatial_from_taxels,
)
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from paxini_grip.worker_compatibility import load_worker_compatibility_confirmation


SAFE_REVIEW_QC_CODES = frozenset(
    {
        "degraded_finger_layout:degraded_3_finger",
        "drift_minor",
        "incomplete_release",
    }
)


def _is_clean_review_recoverable(record: Dict[str, object]) -> bool:
    """Return True iff a REVIEW episode is clean physical labeled bread blocked only by safe soft flags.

    Supports both raw manifest records (flat `data_quality_status` string + `qc_reason_codes`) and
    canonical upgraded records (nested `data_quality_status={'status': 'REVIEW', 'reason_codes': [...]}`
    + `label_source`). Never recovers REJECTED, non-physical, unlabelled, or hard-fault episodes.
    """
    dq = record.get("data_quality_status")
    if isinstance(dq, dict):
        status = str(dq.get("status") or "").upper()
        codes = dq.get("reason_codes")
    else:
        status = str(dq or "").upper()
        codes = record.get("qc_reason_codes")
    if status != "REVIEW":
        return False
    if str(record.get("source_provenance") or "") != "original_physical":
        return False
    lbl_src = str(
        record.get("label_source")
        or record.get("label_provenance")
        or record.get("ground_truth_source")
        or ""
    )
    if lbl_src != "preassigned_task_schedule":
        return False
    if not isinstance(codes, list) or not codes:
        return False
    return all(str(c) in SAFE_REVIEW_QC_CODES for c in codes)


def _select_minimal_covering_zips(shift_zips: Sequence[Path]) -> List[Path]:
    """Losslessly skip cumulative backup zips whose episodes are 100% subsets of larger zips.

    Reads only manifest JSON headers in memory (fast), sorts zips by episode count descending,
    and keeps every zip that introduces at least one unseen `raw_tactile_sha256` (or has no
    readable manifest, kept defensively). Reduces 300+ incremental sync zips to ~10-20 with
    zero unique episodes lost.
    """
    scored: List[Tuple[int, Path, set[str]]] = []
    fallback: List[Path] = []
    for zp in shift_zips:
        try:
            shas: set[str] = set()
            with zipfile.ZipFile(zp, "r") as zf:
                mnames = [n for n in zf.namelist() if n.endswith("manifest.json")]
                if not mnames:
                    fallback.append(zp)
                    continue
                for mn in mnames:
                    man = json.loads(zf.read(mn).decode("utf-8"))
                    for ep in man.get("episodes", []):
                        if isinstance(ep, dict):
                            sha = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or "").strip().lower()
                            if sha:
                                shas.add(sha)
            scored.append((len(shas), zp, shas))
        except Exception:
            fallback.append(zp)

    scored.sort(key=lambda t: (t[0], t[1].name), reverse=True)
    seen: set[str] = set()
    selected: List[Path] = []
    for _, zp, shas in scored:
        if not shas or not shas.issubset(seen):
            selected.append(zp)
            seen.update(shas)
    selected.extend(fallback)
    return sorted(selected)


def _build_cv_groups(
    raw_groups: Sequence[str],
    timestamps: Sequence[str],
    *,
    max_per_specimen: int = 8,
    chunk_size: int = 3,
) -> np.ndarray:
    """Build leakage-safe CV group IDs, guarding against stuck batch-wide specimen IDs (e.g. repeated P0001).

    Normal loaves (<= max_per_specimen touches) keep their exact `physical_specimen_id` so every
    touch of the same loaf stays in one fold. If a broken counter stamps the same ID > max_per_specimen
    times across an entire batch, episodes are sorted chronologically and grouped into contiguous
    `chunk_size`-touch chunks so adjacent touches remain together while spreading loaves across folds.
    """
    counts = Counter(raw_groups)
    out = list(raw_groups)
    by_gid: Dict[str, List[int]] = defaultdict(list)
    for idx, gid in enumerate(raw_groups):
        if counts[gid] > max_per_specimen:
            by_gid[gid].append(idx)
    for gid, idxs in by_gid.items():
        idxs_sorted = sorted(idxs, key=lambda i: (timestamps[i], i))
        for pos, idx in enumerate(idxs_sorted):
            out[idx] = f"{gid}__chunk{pos // max(1, chunk_size):04d}"
    return np.asarray(out)


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    if z.shape[0] < 10:
        return 1.0

    def _nll(t: float) -> float:
        s = z / max(float(t), 1e-3)
        s = s - s.max(axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(s), axis=1) + 1e-12)
        return float(np.mean(lse - s[np.arange(len(y_i)), y_i]))

    res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _maha_distances(z_arr: np.ndarray, centroids: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    c64 = np.asarray(centroids, dtype=np.float64)
    ic64 = np.asarray(inv_cov, dtype=np.float64)
    out = np.empty((len(z_arr),), dtype=np.float64)
    for i, row in enumerate(z_arr):
        dv = np.asarray(row, dtype=np.float64)[None, :] - c64
        d2 = np.sum((dv @ ic64) * dv, axis=1)
        out[i] = float(np.sqrt(max(float(np.min(d2)), 0.0)))
    return out


def _fit_mahalanobis_ood(
    z_all: np.ndarray,
    y_all: np.ndarray,
    n_classes: int,
    *,
    percentile: float = 98.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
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
    if centered:
        diffs = np.concatenate(centered, axis=0)
        cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
    else:
        cov = np.eye(dim, dtype=np.float64)
    shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
    inv_cov = np.linalg.inv(cov + shrink * np.eye(dim, dtype=np.float64))
    dists = _maha_distances(z, centroids, inv_cov)
    thr = float(np.percentile(dists, percentile)) if dists.size else 8.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), max(thr, 3.0)


def _multitask_loss(logits, y, cw, *, n_classes: int, label_smoothing: float = 0.06):
    import torch
    import torch.nn.functional as F

    l_joint = F.cross_entropy(logits, y, weight=cw, label_smoothing=label_smoothing, reduction="none")
    if n_classes != 6:
        return l_joint

    lg_sku = torch.stack(
        [
            torch.logsumexp(logits[:, 0:2], dim=1),
            torch.logsumexp(logits[:, 2:4], dim=1),
            torch.logsumexp(logits[:, 4:6], dim=1),
        ],
        dim=1,
    )
    lg_fr = torch.stack(
        [
            torch.logsumexp(logits[:, [0, 2, 4]], dim=1),
            torch.logsumexp(logits[:, [1, 3, 5]], dim=1),
        ],
        dim=1,
    )
    sku_y = y // 2
    fr_y = y % 2
    b_idx = torch.arange(logits.shape[0], device=logits.device)
    lg_cond_fr = torch.stack([logits[b_idx, 2 * sku_y], logits[b_idx, 2 * sku_y + 1]], dim=1)

    l_sku = F.cross_entropy(lg_sku, sku_y, label_smoothing=0.04, reduction="none")
    l_fr = F.cross_entropy(lg_fr, fr_y, label_smoothing=0.03, reduction="none")
    l_cfr = F.cross_entropy(lg_cond_fr, fr_y, label_smoothing=0.03, reduction="none")
    return l_joint + 0.35 * l_sku + 0.45 * l_fr + 0.40 * l_cfr


def train_multiview_swa_tacnet_v2(
    Xp_4f: np.ndarray,
    Xs_4f: np.ndarray,
    Xsp_4f: np.ndarray,
    Xp_2f: np.ndarray,
    Xs_2f: np.ndarray,
    Xsp_2f: np.ndarray,
    Xp_2fb: np.ndarray,
    Xs_2fb: np.ndarray,
    Xsp_2fb: np.ndarray,
    y_base: np.ndarray,
    *,
    Xp_im: Optional[np.ndarray] = None,
    Xs_im: Optional[np.ndarray] = None,
    Xsp_im: Optional[np.ndarray] = None,
    Xp_3f: Optional[np.ndarray] = None,
    Xs_3f: Optional[np.ndarray] = None,
    Xsp_3f: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    n_classes: int,
    epochs: int = 100,
    swa_start: int = 76,
    seed: int = 42,
    device_str: Optional[str] = None,
):
    import torch

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_base = len(y_base)
    base_sw = (
        np.ones(n_base, dtype=np.float32)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float32).reshape(n_base)
    )
    xp_list = [Xp_4f, Xp_2f, Xp_2fb]
    xs_list = [Xs_4f, Xs_2f, Xs_2fb]
    xsp_list = [Xsp_4f, Xsp_2f, Xsp_2fb]
    w_list = [1.0, 0.85, 0.45]
    if Xp_im is not None and Xs_im is not None and Xsp_im is not None:
        xp_list.append(Xp_im)
        xs_list.append(Xs_im)
        xsp_list.append(Xsp_im)
        w_list.append(0.85)
    if Xp_3f is not None and Xs_3f is not None and Xsp_3f is not None:
        xp_list.append(Xp_3f)
        xs_list.append(Xs_3f)
        xsp_list.append(Xsp_3f)
        w_list.append(0.90)

    Xp_tr = np.concatenate(xp_list, axis=0)
    Xs_tr = np.concatenate(xs_list, axis=0)
    Xsp_tr = np.concatenate(xsp_list, axis=0)
    y_tr = np.concatenate([y_base for _ in xp_list], axis=0)
    view_w = np.concatenate([base_sw * float(w) for w in w_list], axis=0)

    pm = Xp_tr.mean(axis=0).astype(np.float32)
    ps = np.maximum(Xp_tr.std(axis=0), 1e-6).astype(np.float32)
    sm = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
    ss = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    spm = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
    sps = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)

    xp = torch.from_numpy(np.clip((Xp_tr - pm) / ps, -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_tr - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_tr - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    vw = torch.from_numpy(view_w).to(device)

    cnts = np.bincount(y_base, minlength=n_classes).astype(np.float32)
    cw = torch.from_numpy(cnts.sum() / np.maximum(cnts * n_classes, 1.0)).to(device)

    model = build_torch_tacnet_v2(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=5.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=8e-5)

    swa_state = None
    swa_n = 0
    n_tot = len(y_tr)
    bs = 256

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tot, device=device)
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by, bvw = xp[idx], xs[idx], xsp[idx], yt[idx], vw[idx]
            if ep < swa_start:
                # Physical domain randomization: channel gain + baseline jitter + taxel dropout + branch dropout
                gain_p = 1.0 + 0.14 * torch.randn(bxp.shape[0], bxp.shape[1], device=device)
                bxp = bxp * gain_p + 0.08 * torch.randn_like(bxp)
                gain_s = 1.0 + 0.16 * torch.randn(bxs.shape[0], bxs.shape[1], 1, device=device)
                bxs = bxs * gain_s + 0.07 * torch.randn_like(bxs)
                gain_sp = 1.0 + 0.16 * torch.randn(bxsp.shape[0], bxsp.shape[1], 1, device=device)
                bxsp = bxsp * gain_sp + 0.07 * torch.randn_like(bxsp)
                tax_mask = (torch.rand(bxsp.shape[0], 1, bxsp.shape[2], device=device) > 0.12).float()
                bxsp = bxsp * tax_mask
                sh = int(np.random.randint(-5, 6))
                if sh != 0:
                    bxs = torch.roll(bxs, shifts=sh, dims=2)
                r_br = np.random.rand()
                if r_br < 0.12:
                    bxsp = torch.zeros_like(bxsp)
                elif r_br < 0.22:
                    bxs = torch.zeros_like(bxs)

                if np.random.rand() < 0.45:
                    lam = float(np.random.beta(0.4, 0.4))
                    p2 = torch.randperm(len(idx), device=device)
                    bxp = lam * bxp + (1.0 - lam) * bxp[p2]
                    bxs = lam * bxs + (1.0 - lam) * bxs[p2]
                    bxsp = lam * bxsp + (1.0 - lam) * bxsp[p2]
                    opt.zero_grad()
                    lg, _ = model(bxp, bxs, bxsp)
                    l1 = _multitask_loss(lg, by, cw, n_classes=n_classes, label_smoothing=0.06)
                    l2 = _multitask_loss(lg, by[p2], cw, n_classes=n_classes, label_smoothing=0.06)
                    loss = ((lam * l1 + (1.0 - lam) * l2) * (lam * bvw + (1.0 - lam) * bvw[p2])).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    continue
            opt.zero_grad()
            lg, _ = model(bxp, bxs, bxsp)
            loss_vec = _multitask_loss(lg, by, cw, n_classes=n_classes, label_smoothing=0.06)
            loss = (loss_vec * bvw).mean()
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
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.reset_running_stats()
                mod.momentum = None
        model.train()
        with torch.no_grad():
            for i in range(0, n_tot, 256):
                if n_tot - i < 4:
                    continue
                model(xp[i : i + 256], xs[i : i + 256], xsp[i : i + 256])

    model.eval()
    return model, (pm, ps, sm, ss, spm, sps)


def _eval_arrays(
    model,
    stats,
    Xp_v: np.ndarray,
    Xs_v: np.ndarray,
    Xsp_v: np.ndarray,
    device,
    *,
    tta_shifts: Sequence[int] = (0,),
):
    import torch

    pm, ps, sm, ss, spm, sps = stats
    xp = torch.from_numpy(np.clip((Xp_v - pm) / ps, -8.0, 8.0).astype(np.float32)).to(device)
    xs_base = torch.from_numpy(np.clip((Xs_v - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_v - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    shifts = tuple(int(s) for s in tta_shifts) if tta_shifts else (0,)
    with torch.no_grad():
        lg_acc = None
        z_acc = None
        for sh in shifts:
            xs = torch.roll(xs_base, shifts=sh, dims=2) if sh != 0 else xs_base
            lg_i, z_i = model(xp, xs, xsp)
            lg_acc = lg_i.double() if lg_acc is None else (lg_acc + lg_i.double())
            z_acc = z_i.double() if z_acc is None else (z_acc + z_i.double())
        inv_s = 1.0 / float(len(shifts))
        return (lg_acc * inv_s).float().cpu().numpy(), (z_acc * inv_s).float().cpu().numpy()


def _eval_ensemble(
    members: Sequence[Tuple[object, tuple]],
    Xp_v: np.ndarray,
    Xs_v: np.ndarray,
    Xsp_v: np.ndarray,
    device,
    *,
    tta_shifts: Sequence[int] = (0,),
) -> Tuple[np.ndarray, np.ndarray]:
    lg_sum = None
    z_sum = None
    for m, st in members:
        lg_m, z_m = _eval_arrays(m, st, Xp_v, Xs_v, Xsp_v, device, tta_shifts=tta_shifts)
        lg_sum = lg_m.astype(np.float64) if lg_sum is None else (lg_sum + lg_m.astype(np.float64))
        z_sum = z_m.astype(np.float64) if z_sum is None else (z_sum + z_m.astype(np.float64))
    inv_m = 1.0 / float(max(1, len(members)))
    return (lg_sum * inv_m).astype(np.float32), (z_sum * inv_m).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & export Multi-Task Multi-View Ensemble TacNetV2 to pure-NumPy .npz")
    parser.add_argument("--hf-dataset", default="YiChuLau/paxini-paper-bag-tactile-91hz")
    parser.add_argument(
        "--hf-revision",
        default=None,
        help="Optional frozen 40-char HF dataset commit SHA for reproducible training.",
    )
    parser.add_argument(
        "--exclude-dates",
        default="",
        help="Optional comma-separated YYYY-MM-DD shift dates to exclude (e.g. noisy pilot or faulty-wiring days).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON path to write per-day CV metrics, parity diff, and gate summary.",
    )
    parser.add_argument("--out", type=Path, default=Path("models/bakery_tacnet_v2.npz"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--swa-start", type=int, default=76)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--tta-shifts", default="-2,0,2")
    parser.add_argument(
        "--include-clean-review",
        action="store_true",
        default=True,
        help="Include clean physical REVIEW episodes flagged only by safe soft codes (degraded_3_finger, drift_minor, incomplete_release).",
    )
    parser.add_argument(
        "--gold-only",
        action="store_true",
        default=False,
        help="Disable clean REVIEW recovery and train strictly on GOLD-eligible episodes.",
    )
    parser.add_argument("--generation", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--worker-compatibility-confirmation",
        type=Path,
        default=None,
        help="Optional external paxini_worker_compatibility_confirmation_v1 JSON file for prospective worker recordings.",
    )
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    tta_shifts = tuple(int(x.strip()) for x in str(args.tta_shifts).split(",") if x.strip()) or (0,)
    ens_size = max(1, int(args.ensemble_size))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    snap_kwargs: Dict[str, object] = {
        "repo_id": args.hf_dataset,
        "repo_type": "dataset",
        "allow_patterns": ["shifts/*.zip", "shifts/*/*.zip"],
    }
    if args.hf_revision:
        snap_kwargs["revision"] = str(args.hf_revision).strip()
    snap = Path(snapshot_download(**snap_kwargs))
    excluded_dates = {d.strip() for d in str(args.exclude_dates or "").split(",") if d.strip()}
    all_shift_zips = sorted(snap.glob("shifts/**/*.zip"))
    shift_zips = []
    for zp in all_shift_zips:
        rel_str = zp.relative_to(snap).as_posix()
        compact_excl = {d.replace("-", "") for d in excluded_dates}
        if any((d in rel_str) for d in excluded_dates) or any((cd in zp.name) for cd in compact_excl):
            continue
        shift_zips.append(zp)
    raw_used_count = len(shift_zips)
    shift_zips = _select_minimal_covering_zips(shift_zips)
    print(
        f"Downloaded {len(all_shift_zips)} shift zips (filtered={raw_used_count}, "
        f"covering={len(shift_zips)}, excluded_dates={sorted(excluded_dates)}) in {time.time() - t0:.1f}s"
    )

    classes = list(DEFAULT_BAKERY_JOINT_CLASSES)
    with tempfile.TemporaryDirectory(prefix="paxini_tacnet_v2_") as td:
        unpacked = Path(td)
        ds_dirs: List[Path] = []
        for zp in shift_zips:
            out_d = unpacked / zp.stem
            out_d.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(out_d)
            for mp in sorted(out_d.rglob("manifest.json")):
                ds_dirs.append(mp.parent)

        compat_conf = (
            load_worker_compatibility_confirmation(args.worker_compatibility_confirmation)
            if args.worker_compatibility_confirmation is not None
            else None
        )
        samples, _ = load_task_samples_from_dataset_dirs(
            ds_dirs,
            allow_non_physical_provenance=False,
            worker_compatibility=compat_conf,
        )
        ds_dirs_sorted = sorted(
            ds_dirs,
            key=lambda d: (d / "manifest.json").stat().st_size if (d / "manifest.json").exists() else 0,
            reverse=True,
        )
        use_clean_review = bool(args.include_clean_review) and not bool(args.gold_only)
        needed = set()
        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            is_gold = bool(em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible"))
            is_clean_rev = (not is_gold) and use_clean_review and _is_clean_review_recoverable(r)
            if is_gold or is_clean_rev:
                fr_lbl = r.get("freshness") or r.get("verified_condition")
                key = f"{r.get('product_identity')}|{fr_lbl}"
                if key in classes:
                    sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
                    if sha:
                        needed.add(sha)

        sha_to_npz: Dict[str, Path] = {}
        for d in ds_dirs_sorted:
            if len(sha_to_npz) >= len(needed):
                break
            try:
                man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            for ep in man.get("episodes", []):
                if not isinstance(ep, dict):
                    continue
                sha = str(ep.get("raw_tactile_sha256") or "").strip().lower()
                if sha in needed and sha not in sha_to_npz:
                    rel = str(ep.get("npz_file") or "")
                    if rel and (d / rel).exists():
                        sha_to_npz[sha] = d / rel

        Xp_4f, Xs_4f, Xsp_4f = [], [], []
        Xp_3f, Xs_3f, Xsp_3f = [], [], []
        Xp_2f, Xs_2f, Xsp_2f = [], [], []
        Xp_2fb, Xs_2fb, Xsp_2fb = [], [], []
        Xp_im, Xs_im, Xsp_im = [], [], []
        y_list, g_list, ts_list, date_list = [], [], [], []
        is_gold_list, sw_list = [], []
        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            is_gold = bool(em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible"))
            is_clean_rev = (not is_gold) and use_clean_review and _is_clean_review_recoverable(r)
            if not (is_gold or is_clean_rev):
                continue
            fr_lbl = r.get("freshness") or r.get("verified_condition")
            key = f"{r.get('product_identity')}|{fr_lbl}"
            sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
            npz_p = sha_to_npz.get(sha)
            if key not in classes or npz_p is None:
                continue
            with np.load(npz_p) as d:
                ts = np.array(d["timestamps_s"])
                tax = np.array(d["tactile_taxels"])
                wr = np.array(d["resultant_wrench"])
                met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
            if tax.ndim != 4 or tax.shape[1] < 2:
                continue

            sp4, ex4 = extract_spatial_from_taxels(tax, wr)
            xp4_vec = np.concatenate([np.asarray(s.tensors.x_phys, dtype=np.float32), ex4], axis=0)
            xs4_arr = np.asarray(s.tensors.x_seq, dtype=np.float32)
            Xp_4f.append(xp4_vec)
            Xs_4f.append(xs4_arr)
            Xsp_4f.append(sp4)

            f_peaks = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
            if tax.shape[1] >= 4:
                top3 = sorted(np.argsort(f_peaks)[-3:].tolist())
                ep3 = extract_episode_tensors(ts, tax[:, top3], wr[:, top3], met[:, top3] if met is not None and met.ndim == 3 else None)
                Xp_3f.append(np.concatenate([ep3.x_phys, ep3.x_extra_phys], axis=0))
                Xs_3f.append(ep3.x_seq)
                Xsp_3f.append(ep3.x_spatial)
            else:
                Xp_3f.append(xp4_vec)
                Xs_3f.append(xs4_arr)
                Xsp_3f.append(sp4)

            top2 = sorted(np.argsort(f_peaks)[-2:].tolist())
            ep2 = extract_episode_tensors(ts, tax[:, top2], wr[:, top2], met[:, top2] if met is not None and met.ndim == 3 else None)
            Xp_2f.append(np.concatenate([ep2.x_phys, ep2.x_extra_phys], axis=0))
            Xs_2f.append(ep2.x_seq)
            Xsp_2f.append(ep2.x_spatial)

            if tax.shape[1] >= 3:
                order = np.argsort(f_peaks)
                alt2 = sorted([int(order[-1]), int(order[-3])]) if f_peaks[order[-3]] > 0.1 * f_peaks[order[-1]] else [0, 1]
                im_idx = [1, 2]
            else:
                alt2 = [0, 1]
                im_idx = [0, 1]

            ep2b = extract_episode_tensors(ts, tax[:, alt2], wr[:, alt2], met[:, alt2] if met is not None and met.ndim == 3 else None)
            Xp_2fb.append(np.concatenate([ep2b.x_phys, ep2b.x_extra_phys], axis=0))
            Xs_2fb.append(ep2b.x_seq)
            Xsp_2fb.append(ep2b.x_spatial)

            ep_im = extract_episode_tensors(ts, tax[:, im_idx], wr[:, im_idx], met[:, im_idx] if met is not None and met.ndim == 3 else None)
            Xp_im.append(np.concatenate([ep_im.x_phys, ep_im.x_extra_phys], axis=0))
            Xs_im.append(ep_im.x_seq)
            Xsp_im.append(ep_im.x_spatial)

            y_list.append(classes.index(key))
            g_list.append(str(r.get("physical_specimen_id") or sha))
            rec_ts = str(r.get("recorded_at_utc") or r.get("timestamp_utc") or "")
            ts_list.append(rec_ts)
            date_list.append(rec_ts[:10] if len(rec_ts) >= 10 else "unknown")
            is_gold_list.append(bool(is_gold))
            sw_list.append(1.0 if is_gold else 0.85)

    def _clean(arr_list):
        return np.nan_to_num(np.stack(arr_list), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    Xp_4f_a, Xs_4f_a, Xsp_4f_a = _clean(Xp_4f), _clean(Xs_4f), _clean(Xsp_4f)
    Xp_3f_a, Xs_3f_a, Xsp_3f_a = _clean(Xp_3f), _clean(Xs_3f), _clean(Xsp_3f)
    Xp_2f_a, Xs_2f_a, Xsp_2f_a = _clean(Xp_2f), _clean(Xs_2f), _clean(Xsp_2f)
    Xp_2fb_a, Xs_2fb_a, Xsp_2fb_a = _clean(Xp_2fb), _clean(Xs_2fb), _clean(Xsp_2fb)
    Xp_im_a, Xs_im_a, Xsp_im_a = _clean(Xp_im), _clean(Xs_im), _clean(Xsp_im)
    y = np.asarray(y_list, dtype=np.int64)
    is_gold_arr = np.asarray(is_gold_list, dtype=bool)
    sw_arr = np.asarray(sw_list, dtype=np.float32)
    groups = _build_cv_groups(g_list, ts_list)
    print(
        f"Dataset ready: {len(y)} eps (gold={int(is_gold_arr.sum())}, clean_review={int((~is_gold_arr).sum())}, "
        f"{len(set(g_list))} raw specimens -> {len(set(groups.tolist()))} CV groups) | "
        f"ensemble={ens_size} tta={tta_shifts} | counts={dict(Counter(y_list))}"
    )

    cv = StratifiedGroupKFold(n_splits=5)
    oof_lg_4f = np.zeros((len(y), len(classes)), dtype=np.float32)
    oof_lg_2f = np.zeros((len(y), len(classes)), dtype=np.float32)
    oof_lg_im = np.zeros((len(y), len(classes)), dtype=np.float32)
    ood_ratios: List[float] = []
    for fold, (tr, va) in enumerate(cv.split(Xp_4f_a, y, groups)):
        tf = time.time()
        fold_members = []
        for si in range(ens_size):
            mf, st = train_multiview_swa_tacnet_v2(
                Xp_4f_a[tr], Xs_4f_a[tr], Xsp_4f_a[tr],
                Xp_2f_a[tr], Xs_2f_a[tr], Xsp_2f_a[tr],
                Xp_2fb_a[tr], Xs_2fb_a[tr], Xsp_2fb_a[tr],
                y[tr],
                Xp_im=Xp_im_a[tr], Xs_im=Xs_im_a[tr], Xsp_im=Xsp_im_a[tr],
                Xp_3f=Xp_3f_a[tr], Xs_3f=Xs_3f_a[tr], Xsp_3f=Xsp_3f_a[tr],
                sample_weights=sw_arr[tr],
                n_classes=len(classes),
                epochs=args.epochs,
                swa_start=args.swa_start,
                seed=args.seed + fold * 10 + si,
            )
            fold_members.append((mf, st))

        lg4, z4 = _eval_ensemble(fold_members, Xp_4f_a[va], Xs_4f_a[va], Xsp_4f_a[va], device, tta_shifts=tta_shifts)
        lg2, z2 = _eval_ensemble(fold_members, Xp_2f_a[va], Xs_2f_a[va], Xsp_2f_a[va], device, tta_shifts=tta_shifts)
        lgim, _ = _eval_ensemble(fold_members, Xp_im_a[va], Xs_im_a[va], Xsp_im_a[va], device, tta_shifts=tta_shifts)
        oof_lg_4f[va] = lg4
        oof_lg_2f[va] = lg2
        oof_lg_im[va] = lgim
        if fold == 0:
            _, ztr4 = _eval_ensemble(fold_members, Xp_4f_a[tr], Xs_4f_a[tr], Xsp_4f_a[tr], device, tta_shifts=tta_shifts)
            _, ztr2 = _eval_ensemble(fold_members, Xp_2f_a[tr], Xs_2f_a[tr], Xsp_2f_a[tr], device, tta_shifts=tta_shifts)
            c0, ic0, tr_p98 = _fit_mahalanobis_ood(
                np.concatenate([ztr4, ztr2], axis=0), np.concatenate([y[tr], y[tr]], axis=0), len(classes), percentile=98.0
            )
            va_d = _maha_distances(np.concatenate([z4, z2], axis=0), c0, ic0)
            ood_ratios.append(float(np.percentile(va_d, 98.0)) / max(tr_p98, 1e-6))
        print(f"Fold {fold + 1}/5 complete in {time.time() - tf:.1f}s")

    temp = _fit_temperature(
        np.concatenate([oof_lg_4f, oof_lg_2f, oof_lg_im], axis=0),
        np.concatenate([y, y, y], axis=0),
    )
    ood_ratio = max(ood_ratios[0], 1.0) if ood_ratios else 2.5

    def _metrics(logits: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, object]:
        lg_use = logits if mask is None else logits[mask]
        y_use = y if mask is None else y[mask]
        s = lg_use / max(temp, 1e-3)
        s -= s.max(axis=1, keepdims=True)
        probs = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
        j_acc = float(accuracy_score(y_use, probs.argmax(1)))
        j_f1 = float(f1_score(y_use, probs.argmax(1), average="macro"))
        p_sku = np.stack([probs[:, 0] + probs[:, 1], probs[:, 2] + probs[:, 3], probs[:, 4] + probs[:, 5]], axis=1)
        p_fr = np.stack([probs[:, 0] + probs[:, 2] + probs[:, 4], probs[:, 1] + probs[:, 3] + probs[:, 5]], axis=1)
        known_fr = np.array([0 if probs[i, 2 * (y_use[i] // 2)] >= probs[i, 2 * (y_use[i] // 2) + 1] else 1 for i in range(len(y_use))])
        per_sku = {
            sn: round(float(accuracy_score((y_use % 2)[(y_use // 2) == si], known_fr[(y_use // 2) == si])), 4)
            for si, sn in enumerate(("croissant", "soft_bun", "white_sandwich_bread"))
            if np.any((y_use // 2) == si)
        }
        return {
            "joint_6class_acc": round(j_acc, 4),
            "joint_6class_macro_f1": round(j_f1, 4),
            "marginal_3sku_acc": round(float(accuracy_score(y_use // 2, p_sku.argmax(1))), 4),
            "marginal_blind_freshness_acc": round(float(accuracy_score(y_use % 2, p_fr.argmax(1))), 4),
            "sku_conditioned_freshness_acc": round(float(accuracy_score(y_use % 2, known_fr)), 4),
            "per_sku_freshness_acc": per_sku,
        }

    m4 = _metrics(oof_lg_4f)
    m2 = _metrics(oof_lg_2f)
    mim = _metrics(oof_lg_im)
    m4_gold = _metrics(oof_lg_4f, is_gold_arr) if np.any(is_gold_arr) else m4
    m2_gold = _metrics(oof_lg_2f, is_gold_arr) if np.any(is_gold_arr) else m2
    print(f"5-Fold CV ALL 4F: {m4}")
    print(f"5-Fold CV ALL 2F: {m2}")
    print(f"5-Fold CV ALL IM: {mim}")
    if not np.all(is_gold_arr):
        print(f"5-Fold CV GOLD-ONLY 4F: {m4_gold}")
        print(f"5-Fold CV GOLD-ONLY 2F: {m2_gold}")

    final_members = []
    for si in range(ens_size):
        fm, fst = train_multiview_swa_tacnet_v2(
            Xp_4f_a, Xs_4f_a, Xsp_4f_a,
            Xp_2f_a, Xs_2f_a, Xsp_2f_a,
            Xp_2fb_a, Xs_2fb_a, Xsp_2fb_a,
            y,
            Xp_im=Xp_im_a, Xs_im=Xs_im_a, Xsp_im=Xsp_im_a,
            Xp_3f=Xp_3f_a, Xs_3f=Xs_3f_a, Xsp_3f=Xsp_3f_a,
            sample_weights=sw_arr,
            n_classes=len(classes),
            epochs=args.epochs,
            swa_start=args.swa_start,
            seed=args.seed + 100 + si,
        )
        final_members.append((fm, fst))

    lg_a4, z_a4 = _eval_ensemble(final_members, Xp_4f_a, Xs_4f_a, Xsp_4f_a, device, tta_shifts=tta_shifts)
    lg_a2, z_a2 = _eval_ensemble(final_members, Xp_2f_a, Xs_2f_a, Xsp_2f_a, device, tta_shifts=tta_shifts)
    centroids, inv_cov, tr_p98 = _fit_mahalanobis_ood(
        np.concatenate([z_a4, z_a2], axis=0), np.concatenate([y, y], axis=0), len(classes), percentile=98.0
    )
    ood_thr = float(tr_p98 * ood_ratio)

    fm0, (pm0, ps0, sm0, ss0, spm0, sps0) = final_members[0]
    weights = export_torch_tacnet_v2_weights(
        fm0,
        phys_mean=pm0, phys_std=ps0,
        seq_mean=sm0, seq_std=ss0,
        sp_mean=spm0, sp_std=sps0,
        temperature=temp,
        class_centroids=centroids,
        ood_inv_cov=inv_cov,
        ood_threshold=ood_thr,
    )
    for midx, (fm_k, (pmk, psk, smk, ssk, spmk, spsk)) in enumerate(final_members[1:], start=1):
        wk = export_torch_tacnet_v2_weights(
            fm_k,
            phys_mean=pmk, phys_std=psk,
            seq_mean=smk, seq_std=ssk,
            sp_mean=spmk, sp_std=spsk,
            temperature=temp,
            class_centroids=centroids,
            ood_inv_cov=inv_cov,
            ood_threshold=ood_thr,
        )
        for k in ENSEMBLE_MEMBER_WEIGHT_KEYS:
            weights[f"m{midx}__{k}"] = wk[k]

    meta = {
        "schema": TACNET_V2_SCHEMA,
        "architecture": TACNET_V2_ARCH,
        "model_generation": int(args.generation),
        "ensemble_size": ens_size,
        "tta_shifts": list(tta_shifts),
        "class_names": classes,
        "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
        "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
        "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
        "total_episodes": int(len(y)),
        "gold_episodes": int(is_gold_arr.sum()),
        "clean_review_episodes": int((~is_gold_arr).sum()),
        "unique_specimens": int(len(set(g_list))),
        "cv_groups": int(len(set(groups.tolist()))),
        "holdout_accuracy": m4["joint_6class_acc"],
        "training_recipe": "multiview_4f_3f_2f_im_multitask_domrand_cleanreview_ens_swa_tta",
        "metrics": {
            **m4,
            "unseen_2f_metrics": m2,
            "unseen_im_metrics": mim,
            "gold_only_4f_metrics": m4_gold,
            "gold_only_2f_metrics": m2_gold,
            "temperature": round(temp, 4),
            "ood_threshold": round(ood_thr, 4),
            "ood_unseen_to_train_ratio": round(ood_ratio, 4),
        },
    }
    np_model = TacNetV2(weights=weights, meta=meta)
    diff4 = max(float(np.max(np.abs(np_model.forward(Xp_4f_a[i], Xs_4f_a[i], Xsp_4f_a[i])[0] - lg_a4[i]))) for i in range(min(32, len(y))))
    diff2 = max(float(np.max(np.abs(np_model.forward(Xp_2f_a[i], Xs_2f_a[i], Xsp_2f_a[i])[0] - lg_a2[i]))) for i in range(min(32, len(y))))
    print(f"PyTorch vs Pure-NumPy max diff: 4F={diff4:.2e} | 2F={diff2:.2e}")
    assert max(diff4, diff2) < 1e-3

    w_path, m_path = np_model.save(args.out)
    print(f"Saved {w_path} ({w_path.stat().st_size / 1024:.1f} KB) + {m_path}")

    if args.report_out is not None:
        s4 = oof_lg_4f / max(temp, 1e-3)
        s4 -= s4.max(axis=1, keepdims=True)
        p4 = np.exp(s4) / np.exp(s4).sum(axis=1, keepdims=True)
        pred4 = p4.argmax(1)
        p_fr4 = np.stack([p4[:, 0] + p4[:, 2] + p4[:, 4], p4[:, 1] + p4[:, 3] + p4[:, 5]], axis=1)
        pred_fr4 = p_fr4.argmax(1)
        dates_arr = np.asarray(date_list)
        per_day: Dict[str, Dict[str, object]] = {}
        for day in sorted(set(date_list)):
            mask = dates_arr == day
            per_day[day] = {
                "episodes": int(mask.sum()),
                "joint_6class_acc": round(float(accuracy_score(y[mask], pred4[mask])), 4),
                "blind_freshness_acc": round(float(accuracy_score((y % 2)[mask], pred_fr4[mask])), 4),
            }
        report_payload = {
            "hf_dataset": args.hf_dataset,
            "hf_revision": args.hf_revision,
            "excluded_dates": sorted(excluded_dates),
            "total_episodes": int(len(y)),
            "gold_episodes": int(is_gold_arr.sum()),
            "clean_review_episodes": int((~is_gold_arr).sum()),
            "unique_specimens": int(len(set(g_list))),
            "cv_groups": int(len(set(groups.tolist()))),
            "ensemble_size": ens_size,
            "tta_shifts": list(tta_shifts),
            "metrics_4f": m4,
            "metrics_2f": m2,
            "metrics_im": mim,
            "metrics_gold_only_4f": m4_gold,
            "metrics_gold_only_2f": m2_gold,
            "per_day_cv": per_day,
            "parity_max_diff_4f": round(float(diff4), 8),
            "parity_max_diff_2f": round(float(diff2), 8),
            "weights_path": str(w_path),
            "meta_path": str(m_path),
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
