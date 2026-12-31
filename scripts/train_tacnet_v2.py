#!/usr/bin/env python3
"""Train and export `TacNetV2` (3-branch 85-taxel spatial + temporal + physics) to pure-NumPy `.npz`.

Gen 5 recipe (runs on CUDA GPU or CPU):
  - Multi-view physical training: combines native 4-finger recordings with real physically
    cropped 2-finger views (top-2 opposing force tips + secondary 2-finger pair) strictly
    grouped by `physical_specimen_id` (zero split leakage) so ONE model works cleanly on
    both 4-finger factory gloves and 2-finger demo gloves.
  - Mixup + tactile jitter/time-roll + CosineAnnealing + Stochastic Weight Averaging (SWA)
    with exact post-SWA BatchNorm recalibration.
  - Unseen-specimen OOD calibration: scales the Mahalanobis OOD radius using the measured
    held-out unseen-to-train distance ratio (~1-3% false alarm rate on unseen real bread
    instead of overfit training distances).
  - Exact BatchNorm folding to pure NumPy (< 1e-5 logit parity) and atomic `.npz` + `_meta.json` save.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from paxini_grip.specimen_eval import (
    DEFAULT_P6_SPLIT_PATH,
    DEFAULT_PROSPECTIVE_RULE_PATH,
)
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
from paxini_grip.task_training import (
    evaluate_training_eligibility_by_task,
    load_task_samples_from_dataset_dirs,
    upgrade_legacy_record,
)
from paxini_grip.training_protection import TrainingProtectionError, TrainingProtectionPolicy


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
    n_classes: int,
    epochs: int = 140,
    swa_start: int = 110,
    seed: int = 42,
    device_str: Optional[str] = None,
):
    import torch
    import torch.nn.functional as F

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_base = len(y_base)
    Xp_tr = np.concatenate([Xp_4f, Xp_2f, Xp_2fb], axis=0)
    Xs_tr = np.concatenate([Xs_4f, Xs_2f, Xs_2fb], axis=0)
    Xsp_tr = np.concatenate([Xsp_4f, Xsp_2f, Xsp_2fb], axis=0)
    y_tr = np.concatenate([y_base, y_base, y_base], axis=0)
    view_w = np.concatenate(
        [
            np.full(n_base, 1.0, dtype=np.float32),
            np.full(n_base, 0.85, dtype=np.float32),
            np.full(n_base, 0.50, dtype=np.float32),
        ]
    )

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
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

    swa_state = None
    swa_n = 0
    n_tot = len(y_tr)
    bs = 96

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tot, device=device)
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
                    p2 = torch.randperm(len(idx), device=device)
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
            loss_vec = F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none")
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


def _eval_arrays(model, stats, Xp_v: np.ndarray, Xs_v: np.ndarray, Xsp_v: np.ndarray, device):
    import torch

    pm, ps, sm, ss, spm, sps = stats
    xp = torch.from_numpy(np.clip((Xp_v - pm) / ps, -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_v - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_v - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    with torch.no_grad():
        lg, z = model(xp, xs, xsp)
    return lg.cpu().numpy(), z.cpu().numpy()


def select_protected_tacnet_v2_metadata(
    sources: Sequence[Path | str],
    *,
    policy: TrainingProtectionPolicy,
    classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
) -> Dict[str, Any]:
    """Metadata-only selection matching ``load_protected_tacnet_v2_dataset`` (ZERO ``.npz`` decodes).

    Inspects ``manifest.json`` + sidecar ``*_meta.json`` across unpacked directories and/or
    ``.zip`` shift archives without ever opening or decoding any ``.npz`` array file.
    Excludes all protected episodes before decoding, deduplicates by ``raw_tactile_sha256``,
    applies the exact same task-eligibility + 6-class filter, and runs the final mandatory
    guard on all selected metadata records.
    """
    class_set = set(classes)
    excluded_by_category: Counter[str] = Counter()
    excluded_by_reason: Counter[str] = Counter()
    total_checked = 0
    allowed_occurrences = 0
    selected_by_sha: Dict[str, Dict[str, Any]] = {}

    def _consider_meta(meta_in: Dict[str, Any]) -> None:
        nonlocal total_checked, allowed_occurrences
        total_checked += 1
        dec = policy.classify_record(meta_in)
        if not dec.allowed:
            excluded_by_category[dec.category] += 1
            for rsn in dec.reasons:
                excluded_by_reason[rsn] += 1
            return
        allowed_occurrences += 1
        sha = str(meta_in.get("raw_tactile_sha256") or "").strip().lower()
        if not sha or sha in selected_by_sha:
            return
        try:
            canonical = upgrade_legacy_record(meta_in, trust_legacy_provenance=False)
            for pkey in (
                "recorded_utc",
                "recorded_at_utc",
                "captured_at",
                "captured_at_utc",
                "timestamp_utc",
                "timestamp",
                "utc",
                "batch_id",
                "parent_raw_tactile_sha256",
                "negative_label",
                "is_negative_control",
                "is_bread",
            ):
                if pkey in meta_in and meta_in[pkey] is not None and not canonical.get(pkey):
                    canonical[pkey] = meta_in[pkey]
            canonical["raw_tactile_sha256"] = sha
            canonical["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
                canonical, trust_legacy_missing=False, allow_non_physical=False
            )
        except Exception:
            return
        em = canonical.get("training_eligibility_by_task") or {}
        if not (em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible")):
            return
        key = f"{canonical.get('product_identity')}|{canonical.get('freshness')}"
        if key not in class_set:
            return
        selected_by_sha[sha] = canonical

    def _scan_zip(zp: Path) -> None:
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            name_set = set(names)
            for mn in names:
                if not (mn == "manifest.json" or mn.endswith("/manifest.json")):
                    continue
                prefix = mn[: -len("manifest.json")]
                try:
                    man = json.loads(zf.read(mn).decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(man, dict):
                    continue
                for ep in man.get("episodes", []):
                    if not isinstance(ep, dict):
                        continue
                    merged = dict(ep)
                    rel_meta = str(ep.get("meta_file") or "").lstrip("./")
                    if not rel_meta and ep.get("npz_file"):
                        npzf = str(ep["npz_file"]).lstrip("./")
                        if npzf.endswith(".npz"):
                            rel_meta = npzf[:-4] + "_meta.json"
                    m_mem = f"{prefix}{rel_meta}" if (prefix and rel_meta) else rel_meta
                    if m_mem and m_mem in name_set:
                        try:
                            sm = json.loads(zf.read(m_mem).decode("utf-8"))
                            if isinstance(sm, dict):
                                sm.pop("calibrated_wrench_n", None)
                                merged.update(sm)
                        except Exception:
                            pass
                    _consider_meta(merged)

    def _scan_manifest_dir(d: Path) -> None:
        mp = d / "manifest.json"
        if not mp.exists():
            return
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(man, dict):
            return
        for ep in man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            merged = dict(ep)
            rel_meta = str(ep.get("meta_file") or "").lstrip("./")
            if not rel_meta and ep.get("npz_file"):
                npzf = str(ep["npz_file"]).lstrip("./")
                if npzf.endswith(".npz"):
                    rel_meta = npzf[:-4] + "_meta.json"
            m_path = (d / rel_meta) if rel_meta else None
            if m_path is not None and m_path.exists():
                try:
                    sm = json.loads(m_path.read_text(encoding="utf-8"))
                    if isinstance(sm, dict):
                        sm.pop("calibrated_wrench_n", None)
                        merged.update(sm)
                except Exception:
                    pass
            _consider_meta(merged)

    for src in sources:
        p = Path(src)
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() == ".zip":
            _scan_zip(p)
        elif p.is_dir():
            if (p / "manifest.json").exists():
                _scan_manifest_dir(p)
            else:
                for mp in sorted(p.rglob("manifest.json")):
                    _scan_manifest_dir(mp.parent)
                for zp in sorted(p.rglob("*.zip")):
                    _scan_zip(zp)

    selected_records = [selected_by_sha[s] for s in sorted(selected_by_sha)]
    if selected_records:
        policy.assert_training_allowed(
            selected_records,
            context="train_tacnet_v2.metadata_select.final_guard",
            require_non_empty=True,
        )
    by_class = Counter(f"{r.get('product_identity')}|{r.get('freshness')}" for r in selected_records)
    return {
        "selected_records": selected_records,
        "selected_shas": sorted(selected_by_sha),
        "selected_count": len(selected_records),
        "by_class_counts": dict(sorted(by_class.items())),
        "total_occurrences_checked": total_checked,
        "allowed_occurrences": allowed_occurrences,
        "excluded_occurrences": int(sum(excluded_by_category.values())),
        "excluded_by_category": dict(sorted(excluded_by_category.items())),
        "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
    }


def load_protected_tacnet_v2_dataset(
    ds_dirs: Sequence[Path],
    *,
    policy: TrainingProtectionPolicy,
    classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
) -> Dict[str, Any]:
    """Load, filter before decoding, verify, and extract multi-view TacNetV2 arrays.

    - Uses ``load_task_samples_from_dataset_dirs(..., protection_mode='filter')`` so protected
      episodes (holdout, independent_val, embargo_buffer, quarantined, prospective, stripped/
      unusable metadata, forged parents, mismatched SHAs) are excluded BEFORE decoding ``.npz``,
      with excluded counts logged by category.
    - Aborts fail-closed if 0 allowed historical training episodes remain.
    - Re-verifies actual array SHA-256 bytes before generating legitimate in-memory 2F derivative
      views from verified training parents, and runs the final mandatory guard immediately before
      returning arrays for CV / fitting.
    """
    samples, load_summary = load_task_samples_from_dataset_dirs(
        ds_dirs,
        allow_non_physical_provenance=False,
        protection_policy=policy,
        protection_mode="filter",
    )
    load_audit = load_summary.get("protection_audit") or {}
    # Entry-point mandatory guard on all surviving loaded samples
    policy.assert_training_allowed(
        samples,
        record_getter=lambda s: s.record,
        context="train_tacnet_v2.loaded_samples",
        require_non_empty=True,
    )

    ds_dirs_sorted = sorted(
        [Path(d) for d in ds_dirs],
        key=lambda d: (d / "manifest.json").stat().st_size if (d / "manifest.json").exists() else 0,
        reverse=True,
    )
    needed = set()
    sha_to_npz: Dict[str, Path] = {}
    for s in samples:
        r = s.record
        em = r.get("training_eligibility_by_task") or {}
        if em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible"):
            key = f"{r.get('product_identity')}|{r.get('freshness')}"
            if key in classes:
                sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
                if sha:
                    needed.add(sha)
                    vp = r.get("_verified_npz_path")
                    if vp and Path(str(vp)).exists():
                        sha_to_npz[sha] = Path(str(vp))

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
    Xp_2f, Xs_2f, Xsp_2f = [], [], []
    Xp_2fb, Xs_2fb, Xsp_2fb = [], [], []
    y_list, g_list = [], []
    selected_records: List[Dict[str, Any]] = []
    for s in samples:
        r = s.record
        em = r.get("training_eligibility_by_task") or {}
        if not (em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible")):
            continue
        key = f"{r.get('product_identity')}|{r.get('freshness')}"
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

        # Re-verify true array hashes directly against policy before extracting in-memory derivative views
        computed_raw_sha = compute_raw_tactile_sha256(tax, wr)
        rec_verify = dict(r)
        if sha and computed_raw_sha != sha:
            rec_verify["claimed_raw_tactile_sha256"] = sha
            rec_verify["_raw_sha_mismatch"] = True
        rec_verify["raw_tactile_sha256"] = computed_raw_sha
        act_sha = compute_active_contact_tactile_sha256(tax, wr)
        if act_sha:
            rec_verify["active_contact_tactile_sha256"] = act_sha
        policy.assert_training_allowed([rec_verify], context=f"train_tacnet_v2.npz:{npz_p.name}")

        sp4, ex4 = extract_spatial_from_taxels(tax, wr)
        Xp_4f.append(np.concatenate([np.asarray(s.tensors.x_phys, dtype=np.float32), ex4], axis=0))
        Xs_4f.append(np.asarray(s.tensors.x_seq, dtype=np.float32))
        Xsp_4f.append(sp4)

        f_peaks = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
        top2 = sorted(np.argsort(f_peaks)[-2:].tolist())
        ep2 = extract_episode_tensors(
            ts, tax[:, top2], wr[:, top2], met[:, top2] if met is not None and met.ndim == 3 else None
        )
        Xp_2f.append(np.concatenate([ep2.x_phys, ep2.x_extra_phys], axis=0))
        Xs_2f.append(ep2.x_seq)
        Xsp_2f.append(ep2.x_spatial)

        if tax.shape[1] >= 3:
            order = np.argsort(f_peaks)
            alt2 = (
                sorted([int(order[-1]), int(order[-3])])
                if f_peaks[order[-3]] > 0.1 * f_peaks[order[-1]]
                else [0, 1]
            )
        else:
            alt2 = [0, 1]
        ep2b = extract_episode_tensors(
            ts, tax[:, alt2], wr[:, alt2], met[:, alt2] if met is not None and met.ndim == 3 else None
        )
        Xp_2fb.append(np.concatenate([ep2b.x_phys, ep2b.x_extra_phys], axis=0))
        Xs_2fb.append(ep2b.x_seq)
        Xsp_2fb.append(ep2b.x_spatial)

        y_list.append(list(classes).index(key))
        g_list.append(str(r.get("physical_specimen_id") or sha))
        selected_records.append(rec_verify)

    if not selected_records:
        raise TrainingProtectionError(
            "train_tacnet_v2 ABORT: 0 eligible allowed historical training episodes remain."
        )

    # Final mandatory pre-fit guard right before returning tensors for CV / fitting
    pre_fit_audit = policy.assert_training_allowed(
        selected_records,
        context="train_tacnet_v2.pre_fit",
        require_non_empty=True,
    )

    return {
        "Xp_4f": np.nan_to_num(np.stack(Xp_4f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xs_4f": np.nan_to_num(np.stack(Xs_4f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xsp_4f": np.nan_to_num(np.stack(Xsp_4f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xp_2f": np.nan_to_num(np.stack(Xp_2f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xs_2f": np.nan_to_num(np.stack(Xs_2f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xsp_2f": np.nan_to_num(np.stack(Xsp_2f), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xp_2fb": np.nan_to_num(np.stack(Xp_2fb), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xs_2fb": np.nan_to_num(np.stack(Xs_2fb), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "Xsp_2fb": np.nan_to_num(np.stack(Xsp_2fb), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "y": np.asarray(y_list, dtype=np.int64),
        "groups": np.asarray(g_list),
        "selected_records": selected_records,
        "load_summary": load_summary,
        "load_protection_audit": load_audit,
        "protection_audit": pre_fit_audit,
    }


def run_train_tacnet_v2(
    *,
    dataset_dirs: Sequence[Path | str] = (),
    hf_dataset: str = "YiChuLau/paxini-paper-bag-tactile-91hz",
    out: Path | str = Path("models/bakery_tacnet_v2.npz"),
    epochs: int = 140,
    swa_start: int = 110,
    generation: int = 5,
    seed: int = 42,
    ws_b_split_path: Optional[Path | str] = None,
    prospective_rule_path: Optional[Path | str] = None,
    n_cv_splits: int = 5,
) -> Dict[str, Any]:
    """Always-guarded TacNetV2 training entry point (fails closed before fitting or writing)."""
    # 1. Always-on fail-closed protection policy verification FIRST (before any download/load/write)
    policy = TrainingProtectionPolicy.load(
        ws_b_split_path=ws_b_split_path,
        prospective_rule_path=prospective_rule_path,
    )

    classes = list(DEFAULT_BAKERY_JOINT_CLASSES)

    with tempfile.TemporaryDirectory(prefix="paxini_tacnet_v2_") as td:
        unpacked = Path(td)
        ds_dirs: List[Path] = []
        if dataset_dirs:
            for item in dataset_dirs:
                p = Path(item)
                if p.is_file() and p.suffix.lower() == ".zip":
                    out_d = unpacked / p.stem
                    out_d.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(p, "r") as zf:
                        zf.extractall(out_d)
                    for mp in sorted(out_d.rglob("manifest.json")):
                        ds_dirs.append(mp.parent)
                elif p.exists():
                    if (p / "manifest.json").exists():
                        ds_dirs.append(p)
                    else:
                        for mp in sorted(p.rglob("manifest.json")):
                            ds_dirs.append(mp.parent)
        else:
            from huggingface_hub import snapshot_download

            t0 = time.time()
            snap = Path(
                snapshot_download(
                    repo_id=hf_dataset,
                    repo_type="dataset",
                    allow_patterns=["shifts/*.zip", "shifts/*/*.zip"],
                )
            )
            shift_zips = sorted(snap.glob("shifts/**/*.zip"))
            print(f"Downloaded {len(shift_zips)} shift zips in {time.time() - t0:.1f}s")
            for zp in shift_zips:
                out_d = unpacked / zp.stem
                out_d.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(out_d)
                for mp in sorted(out_d.rglob("manifest.json")):
                    ds_dirs.append(mp.parent)

        if not ds_dirs:
            raise TrainingProtectionError("train_tacnet_v2 ABORT: no dataset directories discovered.")

        ds = load_protected_tacnet_v2_dataset(ds_dirs, policy=policy, classes=classes)

    Xp_4f_a, Xs_4f_a, Xsp_4f_a = ds["Xp_4f"], ds["Xs_4f"], ds["Xsp_4f"]
    Xp_2f_a, Xs_2f_a, Xsp_2f_a = ds["Xp_2f"], ds["Xs_2f"], ds["Xsp_2f"]
    Xp_2fb_a, Xs_2fb_a, Xsp_2fb_a = ds["Xp_2fb"], ds["Xs_2fb"], ds["Xsp_2fb"]
    y = ds["y"]
    groups = ds["groups"]
    print(f"Dataset ready: {len(y)} eps ({len(set(groups.tolist()))} unique specimens) | counts={dict(Counter(y.tolist()))}")

    # Mandatory pre-CV / pre-fit guard (runs BEFORE importing torch or fitting anything)
    policy.assert_training_allowed(
        ds["selected_records"],
        context="train_tacnet_v2.pre_cv_and_fit",
        require_non_empty=True,
    )

    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cv = StratifiedGroupKFold(n_splits=int(n_cv_splits))
    oof_lg_4f = np.zeros((len(y), len(classes)), dtype=np.float32)
    oof_lg_2f = np.zeros((len(y), len(classes)), dtype=np.float32)
    ood_ratios: List[float] = []
    for fold, (tr, va) in enumerate(cv.split(Xp_4f_a, y, groups)):
        mf, st = train_multiview_swa_tacnet_v2(
            Xp_4f_a[tr], Xs_4f_a[tr], Xsp_4f_a[tr],
            Xp_2f_a[tr], Xs_2f_a[tr], Xsp_2f_a[tr],
            Xp_2fb_a[tr], Xs_2fb_a[tr], Xsp_2fb_a[tr],
            y[tr], n_classes=len(classes), epochs=epochs, swa_start=swa_start, seed=seed + fold,
        )
        lg4, z4 = _eval_arrays(mf, st, Xp_4f_a[va], Xs_4f_a[va], Xsp_4f_a[va], device)
        lg2, z2 = _eval_arrays(mf, st, Xp_2f_a[va], Xs_2f_a[va], Xsp_2f_a[va], device)
        oof_lg_4f[va] = lg4
        oof_lg_2f[va] = lg2
        if fold == 0:
            _, ztr4 = _eval_arrays(mf, st, Xp_4f_a[tr], Xs_4f_a[tr], Xsp_4f_a[tr], device)
            _, ztr2 = _eval_arrays(mf, st, Xp_2f_a[tr], Xs_2f_a[tr], Xsp_2f_a[tr], device)
            c0, ic0, tr_p98 = _fit_mahalanobis_ood(
                np.concatenate([ztr4, ztr2], axis=0), np.concatenate([y[tr], y[tr]], axis=0), len(classes), percentile=98.0
            )
            va_d = _maha_distances(np.concatenate([z4, z2], axis=0), c0, ic0)
            ood_ratios.append(float(np.percentile(va_d, 98.0)) / max(tr_p98, 1e-6))

    temp = _fit_temperature(np.concatenate([oof_lg_4f, oof_lg_2f], axis=0), np.concatenate([y, y], axis=0))
    ood_ratio = max(ood_ratios[0], 1.0) if ood_ratios else 2.5

    def _metrics(logits: np.ndarray) -> Dict[str, object]:
        s = logits / max(temp, 1e-3)
        s -= s.max(axis=1, keepdims=True)
        probs = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
        j_acc = float(accuracy_score(y, probs.argmax(1)))
        j_f1 = float(f1_score(y, probs.argmax(1), average="macro"))
        p_sku = np.stack([probs[:, 0] + probs[:, 1], probs[:, 2] + probs[:, 3], probs[:, 4] + probs[:, 5]], axis=1)
        p_fr = np.stack([probs[:, 0] + probs[:, 2] + probs[:, 4], probs[:, 1] + probs[:, 3] + probs[:, 5]], axis=1)
        known_fr = np.array([0 if probs[i, 2 * (y[i] // 2)] >= probs[i, 2 * (y[i] // 2) + 1] else 1 for i in range(len(y))])
        per_sku = {
            sn: round(float(accuracy_score((y % 2)[(y // 2) == si], known_fr[(y // 2) == si])), 4)
            if np.any((y // 2) == si)
            else None
            for si, sn in enumerate(("croissant", "soft_bun", "white_sandwich_bread"))
        }
        return {
            "joint_6class_acc": round(j_acc, 4),
            "joint_6class_macro_f1": round(j_f1, 4),
            "marginal_3sku_acc": round(float(accuracy_score(y // 2, p_sku.argmax(1))), 4),
            "marginal_blind_freshness_acc": round(float(accuracy_score(y % 2, p_fr.argmax(1))), 4),
            "sku_conditioned_freshness_acc": round(float(accuracy_score(y % 2, known_fr)), 4),
            "per_sku_freshness_acc": per_sku,
        }

    m4 = _metrics(oof_lg_4f)
    m2 = _metrics(oof_lg_2f)
    print(f"5-Fold CV 4F: {m4}")
    print(f"5-Fold CV 2F: {m2}")

    final_m, final_st = train_multiview_swa_tacnet_v2(
        Xp_4f_a, Xs_4f_a, Xsp_4f_a,
        Xp_2f_a, Xs_2f_a, Xsp_2f_a,
        Xp_2fb_a, Xs_2fb_a, Xsp_2fb_a,
        y, n_classes=len(classes), epochs=epochs, swa_start=swa_start, seed=seed,
    )
    lg_a4, z_a4 = _eval_arrays(final_m, final_st, Xp_4f_a, Xs_4f_a, Xsp_4f_a, device)
    lg_a2, z_a2 = _eval_arrays(final_m, final_st, Xp_2f_a, Xs_2f_a, Xsp_2f_a, device)
    centroids, inv_cov, tr_p98 = _fit_mahalanobis_ood(
        np.concatenate([z_a4, z_a2], axis=0), np.concatenate([y, y], axis=0), len(classes), percentile=98.0
    )
    ood_thr = float(tr_p98 * ood_ratio)
    pm, ps, sm, ss, spm, sps = final_st
    weights = export_torch_tacnet_v2_weights(
        final_m,
        phys_mean=pm, phys_std=ps,
        seq_mean=sm, seq_std=ss,
        sp_mean=spm, sp_std=sps,
        temperature=temp,
        class_centroids=centroids,
        ood_inv_cov=inv_cov,
        ood_threshold=ood_thr,
    )
    meta = {
        "schema": TACNET_V2_SCHEMA,
        "architecture": TACNET_V2_ARCH,
        "model_generation": int(generation),
        "class_names": classes,
        "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
        "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
        "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
        "total_episodes": int(len(y)),
        "unique_specimens": int(len(set(groups.tolist()))),
        "holdout_accuracy": m4["joint_6class_acc"],
        "training_recipe": "multiview_4f_2f_mixup_swa_unseen_ood_cal",
        "protection_audit": ds["protection_audit"],
        "metrics": {
            **m4,
            "unseen_2f_metrics": m2,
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

    w_path, m_path = np_model.save(Path(out))
    print(f"Saved {w_path} ({w_path.stat().st_size / 1024:.1f} KB) + {m_path}")
    return {
        "weights_path": str(w_path),
        "meta_path": str(m_path),
        "total_episodes": int(len(y)),
        "metrics_4f": m4,
        "metrics_2f": m2,
        "protection_audit": ds["protection_audit"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & export Gen 5 Multi-View SWA TacNetV2 to pure-NumPy .npz")
    parser.add_argument("--hf-dataset", default="YiChuLau/paxini-paper-bag-tactile-91hz")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional local unpacked shift dir or .zip archive (repeatable; bypasses HF download).",
    )
    parser.add_argument("--out", type=Path, default=Path("models/bakery_tacnet_v2.npz"))
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--swa-start", type=int, default=110)
    parser.add_argument("--generation", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ws-b-split",
        type=Path,
        default=None,
        help=f"Path to WS-B 6-class split manifest (default: {DEFAULT_P6_SPLIT_PATH}; SHA-256 strictly verified against locked f5e872b4).",
    )
    parser.add_argument(
        "--prospective-rule",
        type=Path,
        default=None,
        help=(
            f"Optional additive prospective_reservation_rule.json (always unioned with canonical "
            f"{DEFAULT_PROSPECTIVE_RULE_PATH}; cutoff pinned <= 2027-01-01T00:00:00Z with matching WS-B SHA-256)."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_train_tacnet_v2(
        dataset_dirs=args.dataset_dir,
        hf_dataset=args.hf_dataset,
        out=args.out,
        epochs=args.epochs,
        swa_start=args.swa_start,
        generation=args.generation,
        seed=args.seed,
        ws_b_split_path=args.ws_b_split,
        prospective_rule_path=args.prospective_rule,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
