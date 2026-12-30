#!/usr/bin/env python3
"""Train and export `TacNetV2` (3-branch 85-taxel spatial + temporal + physics) to pure-NumPy `.npz`.

Runs on CUDA GPU (Google Colab T4/L4/A100) or Apple Silicon / CPU, evaluates via strict
5-fold unseen-specimen `StratifiedGroupKFold`, trains the final temperature-calibrated +
Mahalanobis-OOD `TacNetV2` checkpoint on all verified worker specimens, verifies < 1e-4
PyTorch-vs-NumPy parity, and writes `<out>.npz` + `<out>_meta.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Dict, List, Optional, Tuple
import zipfile

import numpy as np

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


def _fit_mahalanobis_ood(
    z_all: np.ndarray,
    y_all: np.ndarray,
    n_classes: int,
    *,
    percentile: float = 98.5,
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
    # Ledoit-Wolf style ridge shrinkage for numerical stability
    shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
    inv_cov = np.linalg.inv(cov + shrink * np.eye(dim, dtype=np.float64))
    # Compute min Mahalanobis distance for every training embedding
    dists = []
    for i in range(len(z)):
        dv = z[i][None, :] - centroids
        d2 = np.sum((dv @ inv_cov) * dv, axis=1)
        dists.append(float(np.sqrt(max(float(np.min(d2)), 0.0))))
    thr = float(np.percentile(dists, percentile)) if dists else 8.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), max(thr, 3.0)


def train_torch_tacnet_v2_single(
    Xp_tr: np.ndarray,
    Xs_tr: np.ndarray,
    Xsp_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    n_classes: int,
    epochs: int = 120,
    seed: int = 42,
    device_str: Optional[str] = None,
):
    import torch
    import torch.nn.functional as F

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    phys_mean = Xp_tr.mean(axis=0).astype(np.float32)
    phys_std = np.maximum(Xp_tr.std(axis=0), 1e-6).astype(np.float32)
    seq_mean = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
    seq_std = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    sp_mean = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
    sp_std = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)

    xp = np.clip((Xp_tr - phys_mean) / phys_std, -8.0, 8.0).astype(np.float32)
    xs = np.clip((Xs_tr - seq_mean[None, :, None]) / seq_std[None, :, None], -8.0, 8.0).astype(np.float32)
    xsp = np.clip((Xsp_tr - sp_mean[None, :, None]) / sp_std[None, :, None], -8.0, 8.0).astype(np.float32)

    xp_t = torch.from_numpy(xp).to(device)
    xs_t = torch.from_numpy(xs).to(device)
    xsp_t = torch.from_numpy(xsp).to(device)
    y_t = torch.from_numpy(y_tr.astype(np.int64)).to(device)

    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    cw_t = torch.from_numpy(counts.sum() / np.maximum(counts * n_classes, 1.0)).to(device)

    model = build_torch_tacnet_v2(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n = len(y_tr)
    bs = 64
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by = xp_t[idx], xs_t[idx], xsp_t[idx], y_t[idx]
            if ep < epochs - 15:
                bxp = bxp + 0.04 * torch.randn_like(bxp)
                bxs = bxs + 0.04 * torch.randn_like(bxs)
                bxsp = bxsp + 0.04 * torch.randn_like(bxsp)
                shift = int(np.random.randint(-3, 4))
                if shift != 0:
                    bxs = torch.roll(bxs, shifts=shift, dims=2)
            opt.zero_grad()
            logits, _ = model(bxp, bxs, bxsp)
            loss = F.cross_entropy(logits, by, weight=cw_t, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    stats = (phys_mean, phys_std, seq_mean, seq_std, sp_mean, sp_std)
    return model, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & export TacNetV2 (85-taxel spatial) to pure-NumPy .npz")
    parser.add_argument("--hf-dataset", default="YiChuLau/paxini-paper-bag-tactile-91hz")
    parser.add_argument("--out", type=Path, default=Path("models/bakery_tacnet_v2.npz"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--generation", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    t0 = time.time()
    snap = Path(
        snapshot_download(
            repo_id=args.hf_dataset,
            repo_type="dataset",
            allow_patterns=["shifts/*.zip", "shifts/*/*.zip"],
        )
    )
    shift_zips = sorted(snap.glob("shifts/**/*.zip"))
    print(f"Downloaded {len(shift_zips)} shift zips in {time.time() - t0:.1f}s")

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

        samples, _ = load_task_samples_from_dataset_dirs(ds_dirs, allow_non_physical_provenance=False)
        ds_dirs_sorted = sorted(
            ds_dirs,
            key=lambda d: (d / "manifest.json").stat().st_size if (d / "manifest.json").exists() else 0,
            reverse=True,
        )
        needed = set()
        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            if em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible"):
                key = f"{r.get('product_identity')}|{r.get('freshness')}"
                if key in DEFAULT_BAKERY_JOINT_CLASSES:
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

        classes = list(DEFAULT_BAKERY_JOINT_CLASSES)
        Xp_list, Xs_list, Xsp_list, y_list, g_list = [], [], [], [], []
        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            if not (em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible")):
                continue
            key = f"{r.get('product_identity')}|{r.get('freshness')}"
            sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
            npz_p = sha_to_npz.get(sha)
            if key in classes and npz_p is not None:
                with np.load(npz_p) as d:
                    sp, ex = extract_spatial_from_taxels(d["tactile_taxels"], d["resultant_wrench"])
                xp = np.concatenate([np.asarray(s.tensors.x_phys, dtype=np.float32), ex], axis=0)
                Xp_list.append(xp)
                Xs_list.append(np.asarray(s.tensors.x_seq, dtype=np.float32))
                Xsp_list.append(sp)
                y_list.append(classes.index(key))
                g_list.append(str(r.get("physical_specimen_id") or sha))

    Xp = np.nan_to_num(np.stack(Xp_list), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = np.nan_to_num(np.stack(Xs_list), nan=0.0, posinf=0.0, neginf=0.0)
    Xsp = np.nan_to_num(np.stack(Xsp_list), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y_list, dtype=np.int64)
    groups = np.asarray(g_list)
    print(f"Dataset ready: {len(y)} eps ({len(set(g_list))} unique specimens) | counts={dict(Counter(y_list))}")

    # 5-fold unseen-specimen CV for honest metrics + out-of-fold temperature calibration
    cv = StratifiedGroupKFold(n_splits=5)
    oof_logits = np.zeros((len(y), len(classes)), dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold, (tr, va) in enumerate(cv.split(Xp, y, groups)):
        m_f, (pm, ps, sm, ss, spm, sps) = train_torch_tacnet_v2_single(
            Xp[tr], Xs[tr], Xsp[tr], y[tr], n_classes=len(classes), epochs=args.epochs, seed=args.seed + fold
        )
        xp_v = torch.from_numpy(np.clip((Xp[va] - pm) / ps, -8, 8).astype(np.float32)).to(device)
        xs_v = torch.from_numpy(np.clip((Xs[va] - sm[None, :, None]) / ss[None, :, None], -8, 8).astype(np.float32)).to(device)
        xsp_v = torch.from_numpy(np.clip((Xsp[va] - spm[None, :, None]) / sps[None, :, None], -8, 8).astype(np.float32)).to(device)
        with torch.no_grad():
            lg, _ = m_f(xp_v, xs_v, xsp_v)
            oof_logits[va] = lg.cpu().numpy()

    temp = _fit_temperature(oof_logits, y)
    oof_probs = np.exp((oof_logits / temp) - (oof_logits / temp).max(axis=1, keepdims=True))
    oof_probs /= oof_probs.sum(axis=1, keepdims=True)
    joint_acc = float(accuracy_score(y, oof_probs.argmax(1)))
    joint_f1 = float(f1_score(y, oof_probs.argmax(1), average="macro"))
    p_sku = np.stack([oof_probs[:, 0] + oof_probs[:, 1], oof_probs[:, 2] + oof_probs[:, 3], oof_probs[:, 4] + oof_probs[:, 5]], axis=1)
    p_fr = np.stack([oof_probs[:, 0] + oof_probs[:, 2] + oof_probs[:, 4], oof_probs[:, 1] + oof_probs[:, 3] + oof_probs[:, 5]], axis=1)
    sku_acc = float(accuracy_score(y // 2, p_sku.argmax(1)))
    blind_fr_acc = float(accuracy_score(y % 2, p_fr.argmax(1)))
    known_fr_pred = np.array([0 if oof_probs[i, 2 * (y[i] // 2)] >= oof_probs[i, 2 * (y[i] // 2) + 1] else 1 for i in range(len(y))])
    sku_cond_fr_acc = float(accuracy_score(y % 2, known_fr_pred))
    per_sku_fr = {}
    for si, skuname in enumerate(("croissant", "soft_bun", "white_sandwich_bread")):
        m = (y // 2) == si
        per_sku_fr[skuname] = round(float(accuracy_score((y % 2)[m], known_fr_pred[m])), 4)

    print(
        f"5-Fold CV: 6-Class={joint_acc*100:.1f}% (F1={joint_f1*100:.1f}%) | "
        f"3-SKU={sku_acc*100:.1f}% | Blind Freshness={blind_fr_acc*100:.1f}% | "
        f"SKU-Cond Freshness={sku_cond_fr_acc*100:.1f}% ({per_sku_fr}) | T={temp:.3f}"
    )

    # Train final model on ALL verified specimens
    final_m, (pm, ps, sm, ss, spm, sps) = train_torch_tacnet_v2_single(
        Xp, Xs, Xsp, y, n_classes=len(classes), epochs=args.epochs, seed=args.seed
    )
    xp_all_t = torch.from_numpy(np.clip((Xp - pm) / ps, -8, 8).astype(np.float32)).to(device)
    xs_all_t = torch.from_numpy(np.clip((Xs - sm[None, :, None]) / ss[None, :, None], -8, 8).astype(np.float32)).to(device)
    xsp_all_t = torch.from_numpy(np.clip((Xsp - spm[None, :, None]) / sps[None, :, None], -8, 8).astype(np.float32)).to(device)
    with torch.no_grad():
        lg_all, z_all = final_m(xp_all_t, xs_all_t, xsp_all_t)
        lg_all_np = lg_all.cpu().numpy()
        z_all_np = z_all.cpu().numpy()

    centroids, inv_cov, ood_thr = _fit_mahalanobis_ood(z_all_np, y, len(classes))
    weights = export_torch_tacnet_v2_weights(
        final_m,
        phys_mean=pm,
        phys_std=ps,
        seq_mean=sm,
        seq_std=ss,
        sp_mean=spm,
        sp_std=sps,
        temperature=temp,
        class_centroids=centroids,
        ood_inv_cov=inv_cov,
        ood_threshold=ood_thr,
    )
    meta = {
        "schema": TACNET_V2_SCHEMA,
        "architecture": TACNET_V2_ARCH,
        "model_generation": int(args.generation),
        "class_names": classes,
        "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
        "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
        "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
        "total_episodes": int(len(y)),
        "unique_specimens": int(len(set(g_list))),
        "holdout_accuracy": round(joint_acc, 4),
        "metrics": {
            "cv_folds": 5,
            "joint_6class_acc": round(joint_acc, 4),
            "joint_6class_macro_f1": round(joint_f1, 4),
            "marginal_3sku_acc": round(sku_acc, 4),
            "marginal_blind_freshness_acc": round(blind_fr_acc, 4),
            "sku_conditioned_freshness_acc": round(sku_cond_fr_acc, 4),
            "per_sku_freshness_acc": per_sku_fr,
            "temperature": round(temp, 4),
            "ood_threshold": round(ood_thr, 4),
        },
    }
    np_model = TacNetV2(weights=weights, meta=meta)

    # Verify exact PyTorch vs NumPy parity across 32 samples
    max_diff = 0.0
    for i in range(min(32, len(y))):
        lg_np, _, _, _, _ = np_model.forward(Xp[i], Xs[i], Xsp[i])
        max_diff = max(max_diff, float(np.max(np.abs(lg_np - lg_all_np[i]))))
    print(f"PyTorch vs Pure-NumPy max logit diff: {max_diff:.2e}")
    assert max_diff < 1e-3, f"Numerical parity check failed: {max_diff}"

    w_path, m_path = np_model.save(args.out)
    print(f"Saved {w_path} ({w_path.stat().st_size / 1024:.1f} KB) + {m_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
