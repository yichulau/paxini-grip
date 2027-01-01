"""TacNetV2 — 3-Branch Spatio-Temporal Tactile Classifier (Pure-NumPy Inference + PyTorch Export).

Upgrades the legacy 38 KB `TacNet91Hz` with:
  1. Dilated multi-scale residual 1D CNN + attention pooling over the 6x64 temporal curve.
  2. Dedicated 85-taxel spatial CNN + attention pooling over a 10-channel contact-weighted
     fingertip dome representation (`peak Fz`, `peak |Fxy|`, `loading Fz`, `release Fz`,
     `load-release hysteresis`, `91 Hz loading micro-crackle energy`, `signed Fx/Fy`,
     `cross-finger spatial disagreement`, and `local shear/normal friction ratio`).
     Force-weighted pooling handles variable fingertip counts (2, 3, or 4 active tips) cleanly.
  3. 40-dim physics branch (original 28-dim `x_phys` + 12 spatial/multi-finger scalars).
  4. 32-dim fused embedding `z` (drop-in compatible with `OnlineRecursiveAdapter` + Mahalanobis OOD)
     and temperature-scaled softmax over 6-class `(SKU x Freshness)` or arbitrary class sets.

BatchNorm1d layers used during PyTorch GPU training fold *exactly* into the preceding Conv1d/Linear
weights at export time, giving < 1e-4 parity with PyTorch and ~1 ms pure-NumPy CPU inference with
zero PyTorch dependency at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erf

from .blind_classifier import (
    DEFAULT_QA_STATUS_MAP,
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    PHYS_FEATURE_NAMES,
    SEQ_CHANNELS,
    SEQ_LEN,
    BlindPrediction,
    EpisodeTensors,
    TacNet91Hz,
    _default_display_name,
    _default_spoken_template,
    _resolve_meta_path,
    _softmax,
    extract_episode_tensors,
    format_spoken_reveal,
)

TACNET_V2_SCHEMA = "paxini_tacnet_v2"
TACNET_V2_ARCH = "tacnet_v2_spatial"
SPATIAL_CHANNELS = 10
SPATIAL_TAXELS = 85
EXTRA_PHYS_DIM = 12
V2_PHYS_DIM = PHYS_FEATURE_DIM + EXTRA_PHYS_DIM  # 40
V2_EMBED_DIM = EMBED_DIM  # 32 (matches OnlineRecursiveAdapter)

EXTRA_PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    "spatial_entropy",                  # 28
    "spatial_top5_share",               # 29
    "spatial_top15_share",              # 30
    "spatial_active_frac",              # 31
    "spatial_load_active",              # 32
    "spatial_rel_active",               # 33
    "spatial_hyst_l1",                  # 34
    "spatial_crackle_map_mean",         # 35
    "spatial_crackle_map_max",          # 36
    "spatial_shear_map_mean",           # 37
    "spatial_cross_finger_disagree",    # 38
    "spatial_finger_dom",               # 39
)

V2_PHYS_FEATURE_NAMES: Tuple[str, ...] = PHYS_FEATURE_NAMES + EXTRA_PHYS_FEATURE_NAMES

SPATIAL_CHANNEL_NAMES: Tuple[str, ...] = (
    "peak_fz_norm",
    "peak_fxy_norm",
    "load_mean_fz_norm",
    "release_mean_fz_norm",
    "hysteresis_map",
    "load_crackle_std_map",
    "peak_fx_norm",
    "peak_fy_norm",
    "cross_finger_std_map",
    "local_friction_ratio",
)

DEFAULT_BAKERY_JOINT_CLASSES: Tuple[str, ...] = (
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
)

DEFAULT_BAKERY_DISPLAY_NAMES: Dict[str, str] = {
    "croissant|verified_fresh": "Fresh Croissant",
    "croissant|verified_stale": "Stale Croissant",
    "soft_bun|verified_fresh": "Fresh Soft Bun",
    "soft_bun|verified_stale": "Stale Soft Bun",
    "white_sandwich_bread|verified_fresh": "Fresh White Sandwich Bread",
    "white_sandwich_bread|verified_stale": "Stale White Sandwich Bread",
}

DEFAULT_BAKERY_QA_STATUS: Dict[str, str] = {
    "croissant|verified_fresh": "PASS",
    "croissant|verified_stale": "REJECT",
    "soft_bun|verified_fresh": "PASS",
    "soft_bun|verified_stale": "REJECT",
    "white_sandwich_bread|verified_fresh": "PASS",
    "white_sandwich_bread|verified_stale": "REJECT",
}

DEFAULT_BAKERY_SPOKEN_TEMPLATES: Dict[str, str] = {
    "croissant|verified_fresh": "Fresh Croissant! {confidence_pct:.0f} percent sure — crisp flaky crust, pass.",
    "croissant|verified_stale": "Stale Croissant! {confidence_pct:.0f} percent sure — reject.",
    "soft_bun|verified_fresh": "Fresh Soft Bun! {confidence_pct:.0f} percent sure — springy crumb, pass.",
    "soft_bun|verified_stale": "Stale Soft Bun! {confidence_pct:.0f} percent sure — hardened crumb, reject.",
    "white_sandwich_bread|verified_fresh": "Fresh White Sandwich Bread! {confidence_pct:.0f} percent sure — soft rebound, pass.",
    "white_sandwich_bread|verified_stale": "Stale White Sandwich Bread! {confidence_pct:.0f} percent sure — firm stale crumb, reject.",
}

REQUIRED_V2_WEIGHT_KEYS: Tuple[str, ...] = (
    # Temporal branch (6 -> 64 stem, 3 dilated ResBlocks, attention pool)
    "seq_stem_w", "seq_stem_b",
    "seq_b1_c1_w", "seq_b1_c1_b", "seq_b1_c2_w", "seq_b1_c2_b",
    "seq_b2_c1_w", "seq_b2_c1_b", "seq_b2_c2_w", "seq_b2_c2_b",
    "seq_b3_c1_w", "seq_b3_c1_b", "seq_b3_c2_w", "seq_b3_c2_b",
    "seq_attn1_w", "seq_attn1_b", "seq_attn2_w", "seq_attn2_b",
    # Spatial 85-taxel branch (10 -> 48 stem, 2 ResBlocks, attention pool)
    "sp_stem_w", "sp_stem_b",
    "sp_b1_c1_w", "sp_b1_c1_b", "sp_b1_c2_w", "sp_b1_c2_b",
    "sp_b2_c1_w", "sp_b2_c1_b", "sp_b2_c2_w", "sp_b2_c2_b",
    "sp_attn1_w", "sp_attn1_b", "sp_attn2_w", "sp_attn2_b",
    # Physics MLP (40 -> 96 -> 64)
    "phys_l1_w", "phys_l1_b", "phys_l2_w", "phys_l2_b",
    # Fusion MLP (400 -> 128 -> 32) + classification head (32 -> C)
    "fuse_l1_w", "fuse_l1_b", "fuse_l2_w", "fuse_l2_b",
    "head_w", "head_b",
    # Standardization + calibration + Mahalanobis OOD
    "phys_mean", "phys_std",
    "seq_mean", "seq_std",
    "sp_mean", "sp_std",
    "temperature",
    "class_centroids",
    "ood_inv_cov",
    "ood_threshold",
)


def extract_spatial_from_taxels(
    taxels: np.ndarray,
    wrench: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract contact-weighted `(10, 85)` spatial dome fingerprint + `(12,)` spatial scalars.

    Works identically on 2-finger, 3-finger, or 4-finger gloves by weighting each active
    fingertip's 85-taxel dome map by its peak normal force. Loading-phase micro-crackle
    energy (`channel 5`) is computed strictly on `0..argmax(fz)`.
    """
    _ = wrench
    tax = np.nan_to_num(np.asarray(taxels, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if tax.ndim != 4 or tax.shape[2] != SPATIAL_TAXELS or tax.shape[3] != 3 or tax.shape[0] < 4:
        return (
            np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32),
            np.zeros((EXTRA_PHYS_DIM,), dtype=np.float32),
        )

    t_len = int(tax.shape[0])
    fx = tax[:, :, :, 0]
    fy = tax[:, :, :, 1]
    fz = np.maximum(tax[:, :, :, 2], 0.0)
    fxy = np.hypot(fx, fy)

    finger_fz_t = fz.sum(axis=2)  # (T, F)
    finger_peaks = finger_fz_t.max(axis=0)  # (F,)
    total_peak_sum = float(finger_peaks.sum())
    if total_peak_sum <= 1e-6:
        return (
            np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32),
            np.zeros((EXTRA_PHYS_DIM,), dtype=np.float32),
        )

    w_f = (finger_peaks / total_peak_sum).astype(np.float32)
    active_mask = finger_peaks >= (0.08 * float(finger_peaks.max()))
    n_act_f = int(active_mask.sum())

    agg_fz_t = finger_fz_t.sum(axis=1)  # (T,)
    t_peak = int(np.argmax(agg_fz_t))
    thresh = 0.10 * float(agg_fz_t[t_peak])
    in_c = np.flatnonzero(agg_fz_t >= thresh)
    t0_c = int(in_c[0]) if in_c.size else 0
    t1_c = int(in_c[-1]) + 1 if in_c.size else t_len
    t_peak_c = max(t0_c + 1, min(t_peak, t1_c - 1)) if (t1_c - t0_c) >= 3 else t_peak

    fz_w = np.tensordot(fz, w_f, axes=([1], [0]))    # (T, 85)
    fxy_w = np.tensordot(fxy, w_f, axes=([1], [0]))  # (T, 85)
    fx_w = np.tensordot(fx, w_f, axes=([1], [0]))    # (T, 85)
    fy_w = np.tensordot(fy, w_f, axes=([1], [0]))    # (T, 85)

    pk_scale = max(float(fz_w[t_peak].max()), 1e-3)
    ch0 = fz_w[t_peak] / pk_scale
    ch1 = np.clip(fxy_w[t_peak] / pk_scale, 0.0, 4.0)
    load_sl = fz_w[t0_c : max(t0_c + 1, t_peak_c + 1)]
    ch2 = load_sl.mean(axis=0) / pk_scale
    rel_sl = fz_w[t_peak_c : max(t_peak_c + 1, t1_c)]
    ch3 = rel_sl.mean(axis=0) / pk_scale
    ch4 = ch2 - ch3
    if load_sl.shape[0] >= 3:
        dload = np.diff(load_sl, axis=0)
        ch5 = np.clip(dload.std(axis=0) / pk_scale * 10.0, 0.0, 5.0)
    else:
        ch5 = np.zeros((SPATIAL_TAXELS,), dtype=np.float32)
    ch6 = np.clip(fx_w[t_peak] / pk_scale, -4.0, 4.0)
    ch7 = np.clip(fy_w[t_peak] / pk_scale, -4.0, 4.0)
    if n_act_f >= 2:
        act_maps = fz[t_peak, active_mask, :]  # (F_act, 85)
        act_maps = act_maps / np.maximum(act_maps.max(axis=1, keepdims=True), 1e-3)
        ch8 = act_maps.std(axis=0)
    else:
        ch8 = np.zeros((SPATIAL_TAXELS,), dtype=np.float32)
    ch9 = np.clip(fxy_w[t_peak] / (fz_w[t_peak] + 0.15 * pk_scale), 0.0, 4.0)

    spat = np.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9], axis=0).astype(np.float32)
    spat = np.nan_to_num(spat, nan=0.0, posinf=0.0, neginf=0.0)

    p_dist = np.maximum(ch0, 0.0)
    p_prob = p_dist / (float(p_dist.sum()) + 1e-8)
    entropy = float(-np.sum(p_prob * np.log(p_prob + 1e-12)) / math.log(float(SPATIAL_TAXELS)))
    sorted_p = np.sort(p_prob)
    top5_share = float(sorted_p[-5:].sum())
    top15_share = float(sorted_p[-15:].sum())
    active_frac = float((ch0 > 0.10).mean())
    load_active = float((ch2 > 0.10).mean())
    rel_active = float((ch3 > 0.10).mean())
    hyst_spatial_l1 = float(np.abs(ch4).mean())
    crackle_map_mean = float(ch5.mean())
    crackle_map_max = float(ch5.max())
    shear_map_mean = float(ch1.mean())
    cross_finger_disagree = float(ch8.mean())
    finger_dom = float(finger_peaks.max() / total_peak_sum)

    extra = np.array(
        [
            entropy,
            top5_share,
            top15_share,
            active_frac,
            load_active,
            rel_active,
            hyst_spatial_l1,
            crackle_map_mean,
            crackle_map_max,
            shear_map_mean,
            cross_finger_disagree,
            finger_dom,
        ],
        dtype=np.float32,
    )
    extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)
    return spat, extra


@dataclass(frozen=True)
class V2EpisodeInputs:
    """Canonical unstandardized 3-branch inputs for TacNetV2 (train, eval & live parity)."""

    x_phys: np.ndarray        # (40,) float32 = concat([x_phys_28, x_extra_phys_12])
    x_seq: np.ndarray         # (6, 64) float32
    x_spatial: np.ndarray     # (10, 85) float32
    episode: Optional[EpisodeTensors] = None


@dataclass(frozen=True)
class V2NormStats:
    """Canonical normalization statistics for TacNetV2."""

    phys_mean: np.ndarray     # (40,) float32
    phys_std: np.ndarray      # (40,) float32
    seq_mean: np.ndarray      # (6,) float32
    seq_std: np.ndarray       # (6,) float32
    sp_mean: np.ndarray       # (10,) float32
    sp_std: np.ndarray        # (10,) float32

    def as_tuple(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.phys_mean,
            self.phys_std,
            self.seq_mean,
            self.seq_std,
            self.sp_mean,
            self.sp_std,
        )


def compose_tacnet_v2_phys(
    x_phys: np.ndarray,
    x_extra_phys: Optional[np.ndarray] = None,
    *,
    allow_zero_extra: bool = False,
) -> np.ndarray:
    """Compose the canonical `(40,)` float32 TacNetV2 physics feature vector.

    Accepts either an already-composed `(40,)` vector or `(28,)` + `(12,)` spatial scalars.
    Raises `ValueError` if a `(28,)` vector is passed without `x_extra_phys` unless
    `allow_zero_extra=True` (legacy direct-array inference fallback).
    """
    xp = np.nan_to_num(
        np.asarray(x_phys, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if xp.size == V2_PHYS_DIM:
        return xp
    if xp.size != PHYS_FEATURE_DIM:
        raise ValueError(
            f"Expected x_phys size {PHYS_FEATURE_DIM} or {V2_PHYS_DIM}, got {xp.size}"
        )
    if x_extra_phys is None:
        if not allow_zero_extra:
            raise ValueError(
                f"TacNetV2 requires {V2_PHYS_DIM}-dim physics features "
                f"({PHYS_FEATURE_DIM}-dim x_phys + {EXTRA_PHYS_DIM}-dim x_extra_phys), "
                "but x_extra_phys was None."
            )
        xex = np.zeros((EXTRA_PHYS_DIM,), dtype=np.float32)
    else:
        raw_ex = np.nan_to_num(
            np.asarray(x_extra_phys, dtype=np.float32).reshape(-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if raw_ex.size != EXTRA_PHYS_DIM:
            raise ValueError(
                f"Expected x_extra_phys size {EXTRA_PHYS_DIM}, got {raw_ex.size}"
            )
        xex = raw_ex
    return np.concatenate([xp, xex], axis=0).astype(np.float32)


def preprocess_tacnet_v2_episode(
    episode_or_timestamps: Union[EpisodeTensors, Sequence[float], np.ndarray],
    taxels_seq: Optional[Union[Sequence[Any], np.ndarray]] = None,
    wrench_seq: Optional[Union[Sequence[Any], np.ndarray]] = None,
    metrics_seq: Optional[Union[Sequence[Any], np.ndarray]] = None,
    finger_names: Optional[Sequence[str]] = None,
    *,
    contact_threshold_n: float = 0.20,
    allow_missing_spatial: bool = False,
) -> V2EpisodeInputs:
    """Single canonical TacNetV2 preprocessing function for training, evaluation & live inference.

    Accepts either:
      1. A pre-extracted `EpisodeTensors` object (e.g. from `extract_episode_tensors`,
         `load_prospective_manifest`, `challenge_runner`, or `worker_mode`), OR
      2. Raw recording arrays `(timestamps_s, taxels_seq, wrench_seq, metrics_seq=None, finger_names=None)`.

    Always returns finite `float32` tensors with exact canonical shapes:
      - `x_phys`: `(40,)` = `[x_phys_28, x_extra_phys_12]`
      - `x_seq`: `(6, 64)`
      - `x_spatial`: `(10, 85)`
    """
    if isinstance(episode_or_timestamps, EpisodeTensors):
        ep = episode_or_timestamps
    else:
        if taxels_seq is None or wrench_seq is None:
            raise ValueError(
                "preprocess_tacnet_v2_episode requires either an EpisodeTensors instance "
                "or (timestamps_s, taxels_seq, wrench_seq)."
            )
        ep = extract_episode_tensors(
            episode_or_timestamps,
            taxels_seq,
            wrench_seq,
            metrics_seq,
            finger_names=finger_names,
            contact_threshold_n=contact_threshold_n,
        )

    x_phys = compose_tacnet_v2_phys(
        ep.x_phys,
        ep.x_extra_phys,
        allow_zero_extra=allow_missing_spatial,
    )
    x_seq = np.nan_to_num(
        np.asarray(ep.x_seq, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if x_seq.shape != (SEQ_CHANNELS, SEQ_LEN):
        raise ValueError(
            f"Expected x_seq shape {(SEQ_CHANNELS, SEQ_LEN)}, got {x_seq.shape}"
        )

    if ep.x_spatial is None:
        if not allow_missing_spatial:
            raise ValueError(
                f"TacNetV2 requires x_spatial shape {(SPATIAL_CHANNELS, SPATIAL_TAXELS)}, got None."
            )
        x_spatial = np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32)
    else:
        x_spatial = np.nan_to_num(
            np.asarray(ep.x_spatial, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if x_spatial.shape != (SPATIAL_CHANNELS, SPATIAL_TAXELS):
            raise ValueError(
                f"Expected x_spatial shape {(SPATIAL_CHANNELS, SPATIAL_TAXELS)}, got {x_spatial.shape}"
            )

    return V2EpisodeInputs(
        x_phys=x_phys,
        x_seq=x_seq,
        x_spatial=x_spatial,
        episode=ep,
    )


def compute_tacnet_v2_norm_stats(
    x_phys_batch: np.ndarray,
    x_seq_batch: np.ndarray,
    x_spatial_batch: np.ndarray,
) -> V2NormStats:
    """Compute canonical TRAIN-only normalization statistics for TacNetV2."""
    xp = np.nan_to_num(np.asarray(x_phys_batch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xs = np.nan_to_num(np.asarray(x_seq_batch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xsp = np.nan_to_num(np.asarray(x_spatial_batch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if xp.ndim != 2 or xp.shape[1] != V2_PHYS_DIM:
        raise ValueError(f"Expected x_phys_batch shape (N, {V2_PHYS_DIM}), got {xp.shape}")
    if xs.ndim != 3 or xs.shape[1:] != (SEQ_CHANNELS, SEQ_LEN):
        raise ValueError(f"Expected x_seq_batch shape (N, {SEQ_CHANNELS}, {SEQ_LEN}), got {xs.shape}")
    if xsp.ndim != 3 or xsp.shape[1:] != (SPATIAL_CHANNELS, SPATIAL_TAXELS):
        raise ValueError(
            f"Expected x_spatial_batch shape (N, {SPATIAL_CHANNELS}, {SPATIAL_TAXELS}), got {xsp.shape}"
        )
    return V2NormStats(
        phys_mean=xp.mean(axis=0).astype(np.float32),
        phys_std=np.maximum(xp.std(axis=0), 1e-6).astype(np.float32),
        seq_mean=xs.mean(axis=(0, 2)).astype(np.float32),
        seq_std=np.maximum(xs.std(axis=(0, 2)), 1e-6).astype(np.float32),
        sp_mean=xsp.mean(axis=(0, 2)).astype(np.float32),
        sp_std=np.maximum(xsp.std(axis=(0, 2)), 1e-6).astype(np.float32),
    )


def standardize_tacnet_v2_inputs(
    x_phys: np.ndarray,
    x_seq: np.ndarray,
    x_spatial: Optional[np.ndarray],
    stats: Union[
        V2NormStats,
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical standardization & [-8, 8] clamping shared identically across train, eval & live.

    Supports both single-episode inputs `(40,), (6, 64), (10, 85)` and batched
    inputs `(N, 40), (N, 6, 64), (N, 10, 85)`.
    """
    if isinstance(stats, V2NormStats):
        pm, ps, sm, ss, spm, sps = stats.as_tuple()
    else:
        pm, ps, sm, ss, spm, sps = stats

    pm = np.asarray(pm, dtype=np.float32).reshape(V2_PHYS_DIM)
    ps = np.maximum(np.asarray(ps, dtype=np.float32).reshape(V2_PHYS_DIM), 1e-6)
    sm = np.asarray(sm, dtype=np.float32).reshape(SEQ_CHANNELS)
    ss = np.maximum(np.asarray(ss, dtype=np.float32).reshape(SEQ_CHANNELS), 1e-6)
    spm = np.asarray(spm, dtype=np.float32).reshape(SPATIAL_CHANNELS)
    sps = np.maximum(np.asarray(sps, dtype=np.float32).reshape(SPATIAL_CHANNELS), 1e-6)

    xp = np.nan_to_num(np.asarray(x_phys, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xs = np.nan_to_num(np.asarray(x_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if xp.ndim == 1:
        if xp.shape != (V2_PHYS_DIM,):
            raise ValueError(f"Expected single x_phys shape ({V2_PHYS_DIM},), got {xp.shape}")
        if xs.shape != (SEQ_CHANNELS, SEQ_LEN):
            raise ValueError(f"Expected single x_seq shape {(SEQ_CHANNELS, SEQ_LEN)}, got {xs.shape}")
        xp_s = np.clip((xp - pm) / ps, -8.0, 8.0).astype(np.float32)
        xs_s = np.clip((xs - sm[:, None]) / ss[:, None], -8.0, 8.0).astype(np.float32)
        if x_spatial is None:
            xsp_s = np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32)
        else:
            xsp = np.nan_to_num(np.asarray(x_spatial, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            if xsp.shape != (SPATIAL_CHANNELS, SPATIAL_TAXELS):
                raise ValueError(
                    f"Expected single x_spatial shape {(SPATIAL_CHANNELS, SPATIAL_TAXELS)}, got {xsp.shape}"
                )
            xsp_s = np.clip((xsp - spm[:, None]) / sps[:, None], -8.0, 8.0).astype(np.float32)
        return xp_s, xs_s, xsp_s

    if xp.ndim == 2:
        n = xp.shape[0]
        if xp.shape[1] != V2_PHYS_DIM:
            raise ValueError(f"Expected batched x_phys shape (N, {V2_PHYS_DIM}), got {xp.shape}")
        if xs.shape != (n, SEQ_CHANNELS, SEQ_LEN):
            raise ValueError(f"Expected batched x_seq shape {(n, SEQ_CHANNELS, SEQ_LEN)}, got {xs.shape}")
        xp_s = np.clip((xp - pm[None, :]) / ps[None, :], -8.0, 8.0).astype(np.float32)
        xs_s = np.clip((xs - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)
        if x_spatial is None:
            xsp_s = np.zeros((n, SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32)
        else:
            xsp = np.nan_to_num(np.asarray(x_spatial, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            if xsp.shape != (n, SPATIAL_CHANNELS, SPATIAL_TAXELS):
                raise ValueError(
                    f"Expected batched x_spatial shape {(n, SPATIAL_CHANNELS, SPATIAL_TAXELS)}, got {xsp.shape}"
                )
            xsp_s = np.clip((xsp - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)
        return xp_s, xs_s, xsp_s

    raise ValueError(f"Expected x_phys ndim 1 or 2, got shape {xp.shape}")


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching `torch.nn.functional.gelu(x, approximate='none')`."""
    xf = np.asarray(x, dtype=np.float32)
    return (0.5 * xf * (1.0 + erf(xf / math.sqrt(2.0)))).astype(np.float32)


def _conv1d_dilated_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    """Exact vectorized 1D convolution matching `torch.nn.functional.conv1d` with dilation."""
    c_in, length = x.shape
    c_out, w_cin, k = weight.shape
    if w_cin != c_in:
        raise ValueError(f"Conv1d channel mismatch: input has {c_in}, weight expects {w_cin}")
    if k == 1 and padding == 0 and dilation == 1:
        w2 = weight[:, :, 0]  # (c_out, c_in)
        return (w2 @ x + bias[:, None]).astype(np.float32)

    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (padding, padding)), mode="constant", constant_values=0.0)
    else:
        x_pad = x
    eff_k = (k - 1) * dilation + 1
    windows = sliding_window_view(x_pad, window_shape=eff_k, axis=1)  # (c_in, L_out, eff_k)
    if dilation > 1:
        windows = windows[:, :, ::dilation]  # (c_in, L_out, k)
    out = np.einsum("oik,ilk->ol", weight, windows, optimize=True) + bias[:, None]
    return out.astype(np.float32)


def _resblock_1d_numpy(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    *,
    dilation: int = 1,
) -> np.ndarray:
    k = int(w1.shape[2])
    pad = (k - 1) * dilation // 2
    h = _gelu(_conv1d_dilated_numpy(x, w1, b1, padding=pad, dilation=dilation))
    h = _conv1d_dilated_numpy(h, w2, b2, padding=pad, dilation=dilation)
    return _gelu(x + h)


def _attn_pool_1d_numpy(
    h: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    a = np.tanh(_conv1d_dilated_numpy(h, w1, b1, padding=0, dilation=1))
    scores = _conv1d_dilated_numpy(a, w2, b2, padding=0, dilation=1)[0]  # (L,)
    weights = _softmax(scores.astype(np.float64)).astype(np.float32)  # (L,)
    att = (h * weights[None, :]).sum(axis=1)
    return np.concatenate([h.mean(axis=1), h.max(axis=1), att], axis=0).astype(np.float32)


class TacNetV2:
    """Pure-NumPy 3-branch Spatio-Temporal Tactile Classifier (~1 ms CPU, exact PyTorch parity)."""

    def __init__(self, weights: Dict[str, np.ndarray], meta: Dict[str, Any]):
        missing = [k for k in REQUIRED_V2_WEIGHT_KEYS if k not in weights]
        if missing:
            raise ValueError(f"TacNetV2 missing required weight keys: {missing}")

        for k in REQUIRED_V2_WEIGHT_KEYS:
            arr = np.asarray(weights[k], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"TacNetV2 weight '{k}' contains non-finite values (NaN/Inf)")
            setattr(self, k, arr)

        self.phys_mean = self.phys_mean.reshape(V2_PHYS_DIM)
        self.phys_std = self.phys_std.reshape(V2_PHYS_DIM)
        self.seq_mean = self.seq_mean.reshape(SEQ_CHANNELS)
        self.seq_std = self.seq_std.reshape(SEQ_CHANNELS)
        self.sp_mean = self.sp_mean.reshape(SPATIAL_CHANNELS)
        self.sp_std = self.sp_std.reshape(SPATIAL_CHANNELS)
        self.temperature = self.temperature.reshape(1)
        self.ood_threshold = self.ood_threshold.reshape(1)

        n_classes = int(self.head_w.shape[0])
        self._validate_shapes(n_classes)

        self.schema = str(meta.get("schema", TACNET_V2_SCHEMA))
        self.architecture = str(meta.get("architecture", TACNET_V2_ARCH))
        self.model_generation = int(meta.get("model_generation", 4))
        raw_classes = meta.get("class_names")
        if isinstance(raw_classes, list) and len(raw_classes) == n_classes:
            self.class_names: List[str] = [str(c) for c in raw_classes]
        elif n_classes == len(DEFAULT_BAKERY_JOINT_CLASSES):
            self.class_names = list(DEFAULT_BAKERY_JOINT_CLASSES)
        else:
            self.class_names = [f"class_{i}" for i in range(n_classes)]

        self.display_names: Dict[str, str] = {
            c: str(
                meta.get("display_names", {}).get(
                    c, DEFAULT_BAKERY_DISPLAY_NAMES.get(c, _default_display_name(c))
                )
            )
            for c in self.class_names
        }
        self.qa_status_map: Dict[str, str] = {
            c: str(
                meta.get("qa_status_map", {}).get(
                    c,
                    DEFAULT_BAKERY_QA_STATUS.get(
                        c,
                        "REJECT" if "stale" in c.lower() else DEFAULT_QA_STATUS_MAP.get(c, "PASS"),
                    ),
                )
            )
            for c in self.class_names
        }
        self.spoken_templates: Dict[str, str] = {
            c: str(
                meta.get("spoken_templates", {}).get(
                    c, DEFAULT_BAKERY_SPOKEN_TEMPLATES.get(c, _default_spoken_template(c))
                )
            )
            for c in self.class_names
        }
        self.total_episodes = int(meta.get("total_episodes", 0))
        ho = meta.get("holdout_accuracy")
        self.holdout_accuracy: Optional[float] = float(ho) if ho is not None else None
        self.accuracy_history: List[Dict[str, Any]] = list(meta.get("accuracy_history", []))
        self.ablation: Dict[str, Any] = dict(meta.get("ablation", {}))
        self.metrics: Dict[str, Any] = dict(meta.get("metrics", {}))

    def _validate_shapes(self, n_classes: int) -> None:
        expected = {
            "seq_stem_w": (64, SEQ_CHANNELS, 5),
            "seq_b1_c1_w": (64, 64, 5),
            "seq_b2_c1_w": (64, 64, 5),
            "seq_b3_c1_w": (64, 64, 3),
            "sp_stem_w": (48, SPATIAL_CHANNELS, 5),
            "sp_b1_c1_w": (48, 48, 5),
            "sp_b2_c1_w": (48, 48, 3),
            "phys_l1_w": (96, V2_PHYS_DIM),
            "phys_l2_w": (64, 96),
            "fuse_l1_w": (128, 64 * 3 + 48 * 3 + 64),
            "fuse_l2_w": (V2_EMBED_DIM, 128),
            "head_w": (n_classes, V2_EMBED_DIM),
            "class_centroids": (n_classes, V2_EMBED_DIM),
            "ood_inv_cov": (V2_EMBED_DIM, V2_EMBED_DIM),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"TacNetV2 weight '{name}' has shape {actual}, expected {shape}")

    def standardize_phys(self, x_phys: np.ndarray) -> np.ndarray:
        """Standardize either 28-dim base `x_phys` (for OnlineRecursiveAdapter) or 40-dim full vector."""
        x = np.nan_to_num(np.asarray(x_phys, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if x.size == PHYS_FEATURE_DIM:
            return np.clip(
                (x - self.phys_mean[:PHYS_FEATURE_DIM]) / np.maximum(self.phys_std[:PHYS_FEATURE_DIM], 1e-6),
                -8.0,
                8.0,
            ).astype(np.float32)
        if x.size == V2_PHYS_DIM:
            return np.clip((x - self.phys_mean) / np.maximum(self.phys_std, 1e-6), -8.0, 8.0).astype(np.float32)
        raise ValueError(f"Expected x_phys size {PHYS_FEATURE_DIM} or {V2_PHYS_DIM}, got {x.size}")

    def standardize_seq(self, x_seq: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(x_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape != (SEQ_CHANNELS, SEQ_LEN):
            raise ValueError(f"Expected x_seq shape {(SEQ_CHANNELS, SEQ_LEN)}, got {x.shape}")
        return np.clip((x - self.seq_mean[:, None]) / np.maximum(self.seq_std[:, None], 1e-6), -8.0, 8.0).astype(
            np.float32
        )

    def standardize_spatial(self, x_spatial: Optional[np.ndarray]) -> np.ndarray:
        if x_spatial is None:
            return np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32)
        x = np.nan_to_num(np.asarray(x_spatial, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape != (SPATIAL_CHANNELS, SPATIAL_TAXELS):
            raise ValueError(f"Expected x_spatial shape {(SPATIAL_CHANNELS, SPATIAL_TAXELS)}, got {x.shape}")
        return np.clip((x - self.sp_mean[:, None]) / np.maximum(self.sp_std[:, None], 1e-6), -8.0, 8.0).astype(
            np.float32
        )

    def norm_stats(self) -> V2NormStats:
        return V2NormStats(
            phys_mean=self.phys_mean,
            phys_std=self.phys_std,
            seq_mean=self.seq_mean,
            seq_std=self.seq_std,
            sp_mean=self.sp_mean,
            sp_std=self.sp_std,
        )

    def _compose_full_phys(self, x_phys: np.ndarray, x_extra_phys: Optional[np.ndarray]) -> np.ndarray:
        return compose_tacnet_v2_phys(x_phys, x_extra_phys, allow_zero_extra=True)

    def forward(
        self,
        x_phys: np.ndarray,
        x_seq: np.ndarray,
        x_spatial: Optional[np.ndarray] = None,
        x_extra_phys: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        """Run exact pure-NumPy 3-branch forward pass."""
        xp_full = self._compose_full_phys(x_phys, x_extra_phys)
        xp, xs, xsp = standardize_tacnet_v2_inputs(xp_full, x_seq, x_spatial, self.norm_stats())

        # Temporal dilated residual branch
        h = _gelu(_conv1d_dilated_numpy(xs, self.seq_stem_w, self.seq_stem_b, padding=2, dilation=1))
        h = _resblock_1d_numpy(h, self.seq_b1_c1_w, self.seq_b1_c1_b, self.seq_b1_c2_w, self.seq_b1_c2_b, dilation=1)
        h = _resblock_1d_numpy(h, self.seq_b2_c1_w, self.seq_b2_c1_b, self.seq_b2_c2_w, self.seq_b2_c2_b, dilation=2)
        h = _resblock_1d_numpy(h, self.seq_b3_c1_w, self.seq_b3_c1_b, self.seq_b3_c2_w, self.seq_b3_c2_b, dilation=4)
        seq_feat = _attn_pool_1d_numpy(h, self.seq_attn1_w, self.seq_attn1_b, self.seq_attn2_w, self.seq_attn2_b)

        # Physics branch
        p = _gelu(self.phys_l1_w @ xp + self.phys_l1_b)
        p = _gelu(self.phys_l2_w @ p + self.phys_l2_b)

        # Spatial 85-taxel branch
        hs = _gelu(_conv1d_dilated_numpy(xsp, self.sp_stem_w, self.sp_stem_b, padding=2, dilation=1))
        hs = _resblock_1d_numpy(hs, self.sp_b1_c1_w, self.sp_b1_c1_b, self.sp_b1_c2_w, self.sp_b1_c2_b, dilation=1)
        hs = _resblock_1d_numpy(hs, self.sp_b2_c1_w, self.sp_b2_c1_b, self.sp_b2_c2_w, self.sp_b2_c2_b, dilation=2)
        sp_feat = _attn_pool_1d_numpy(hs, self.sp_attn1_w, self.sp_attn1_b, self.sp_attn2_w, self.sp_attn2_b)

        # Fusion -> 32-dim embedding z -> classification logits
        fused = np.concatenate([seq_feat, p, sp_feat], axis=0)
        f1 = _gelu(self.fuse_l1_w @ fused + self.fuse_l1_b)
        z = _gelu(self.fuse_l2_w @ f1 + self.fuse_l2_b).astype(np.float32)

        logits = (self.head_w @ z + self.head_b).astype(np.float32)
        temp = float(max(self.temperature[0], 1e-3))
        probs = _softmax(logits.astype(np.float64) / temp).astype(np.float32)

        ood_dist = self.mahalanobis_distance(z)
        is_ood = ood_dist > float(self.ood_threshold[0])
        return logits, probs, z, ood_dist, is_ood

    def forward_episode(
        self,
        ep: EpisodeTensors,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        inp = preprocess_tacnet_v2_episode(ep, allow_missing_spatial=True)
        return self.forward(inp.x_phys, inp.x_seq, inp.x_spatial)

    def mahalanobis_distance(self, z: np.ndarray, centroids: Optional[np.ndarray] = None) -> float:
        z64 = np.asarray(z, dtype=np.float64).reshape(V2_EMBED_DIM)
        mus = self.class_centroids if centroids is None else np.asarray(centroids, dtype=np.float64)
        inv_cov = np.asarray(self.ood_inv_cov, dtype=np.float64)
        diffs = z64[None, :] - mus.astype(np.float64)
        proj = diffs @ inv_cov
        d2 = np.sum(proj * diffs, axis=1)
        min_d2 = float(np.min(np.maximum(d2, 0.0))) if d2.size else 0.0
        return math.sqrt(min_d2)

    def marginal_sku_probs(self, prob_map: Dict[str, float]) -> Dict[str, float]:
        """Marginalize `sku|freshness` joint probabilities into per-SKU probabilities."""
        out: Dict[str, float] = {}
        for cls_name, p in prob_map.items():
            sku = cls_name.split("|", 1)[0] if "|" in cls_name else cls_name
            out[sku] = out.get(sku, 0.0) + float(p)
        return out

    def marginal_freshness_probs(self, prob_map: Dict[str, float]) -> Dict[str, float]:
        """Marginalize `sku|freshness` joint probabilities into `verified_fresh` vs `verified_stale`."""
        out: Dict[str, float] = {}
        for cls_name, p in prob_map.items():
            if "|" in cls_name:
                fr = cls_name.split("|", 1)[1]
                out[fr] = out.get(fr, 0.0) + float(p)
        return out

    def sku_conditioned_freshness(self, prob_map: Dict[str, float], sku: str) -> Tuple[str, float]:
        """Return `(best_freshness_label, conditional_prob)` conditioned on a known bread SKU."""
        prefix = f"{sku}|"
        sub = {c.split("|", 1)[1]: float(p) for c, p in prob_map.items() if c.startswith(prefix)}
        total = sum(sub.values())
        if not sub or total <= 1e-12:
            return "unknown", 0.0
        best_fr = max(sub, key=sub.get)
        return best_fr, float(sub[best_fr] / total)

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        _, probs, z, ood_dist, is_ood = self.forward_episode(ep)
        best_idx = int(np.argmax(probs))
        best_cls = self.class_names[best_idx]
        conf = float(probs[best_idx])
        display = self.display_names.get(best_cls, _default_display_name(best_cls))
        qa = "UNKNOWN" if is_ood else self.qa_status_map.get(best_cls, "PASS")
        tmpl = self.spoken_templates.get(best_cls, _default_spoken_template(best_cls))
        spoken = format_spoken_reveal(
            tmpl,
            display_name=display,
            confidence=conf,
            summary=ep.summary,
            is_ood=is_ood,
        )
        prob_map = {c: float(probs[i]) for i, c in enumerate(self.class_names)}
        summary = dict(ep.summary)
        pred_ood_dist = self.mahalanobis_distance(
            z,
            centroids=self.class_centroids[best_idx : best_idx + 1],
        )
        summary["predicted_class_ood_distance"] = round(float(pred_ood_dist), 4)
        marg_fr = self.marginal_freshness_probs(prob_map)
        if marg_fr:
            summary["fresh_prob_pct"] = round(float(marg_fr.get("verified_fresh", 0.0)) * 100.0, 1)
            summary["stale_prob_pct"] = round(float(marg_fr.get("verified_stale", 0.0)) * 100.0, 1)
        return BlindPrediction(
            predicted_class=best_cls,
            display_name=display,
            confidence=conf,
            probabilities=prob_map,
            is_ood=is_ood,
            ood_distance=ood_dist,
            ood_threshold=float(self.ood_threshold[0]),
            qa_status=qa,
            spoken_text=spoken,
            embedding=z,
            summary=summary,
            source="tacnet_v2_spatial",
        )

    def weight_dict(self) -> Dict[str, np.ndarray]:
        out = {k: getattr(self, k) for k in REQUIRED_V2_WEIGHT_KEYS}
        out["architecture"] = np.array(TACNET_V2_ARCH)
        return out

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "architecture": self.architecture,
            "model_generation": self.model_generation,
            "class_names": list(self.class_names),
            "display_names": dict(self.display_names),
            "qa_status_map": dict(self.qa_status_map),
            "spoken_templates": dict(self.spoken_templates),
            "total_episodes": self.total_episodes,
            "holdout_accuracy": self.holdout_accuracy,
            "accuracy_history": list(self.accuracy_history),
            "ablation": dict(self.ablation),
            "metrics": dict(self.metrics),
        }

    def backbone_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint covering model type, schema/version, all weights/norm/OOD params, and ordered class names."""
        h = hashlib.sha256()
        h.update(b"paxini_backbone:TacNetV2\x00")
        header = json.dumps(
            {
                "model_type": "TacNetV2",
                "schema": str(self.schema),
                "architecture": str(self.architecture),
                "model_generation": int(self.model_generation),
                "class_names": list(self.class_names),
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        h.update(f"header:{len(header)}:".encode("ascii"))
        h.update(header)
        for k in REQUIRED_V2_WEIGHT_KEYS:
            arr = np.ascontiguousarray(getattr(self, k), dtype="<f4")
            raw = arr.tobytes()
            meta_tag = f"\x00{k}:{','.join(str(d) for d in arr.shape)}:{len(raw)}:".encode("utf-8")
            h.update(meta_tag)
            h.update(raw)
        return h.hexdigest()

    def save(self, npz_path: Path | str, meta_path: Optional[Path | str] = None) -> Tuple[Path, Path]:
        w_path = Path(npz_path)
        m_path = _resolve_meta_path(w_path, meta_path)
        w_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_w = w_path.with_name(f".{w_path.stem}.tmp.{os.getpid()}.npz")
        tmp_m = m_path.with_name(f".{m_path.name}.tmp.{os.getpid()}")
        try:
            with tmp_w.open("wb") as fh:
                np.savez(fh, **self.weight_dict())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_w, w_path)
            with tmp_m.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.metadata_dict(), indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_m, m_path)
        finally:
            for p_tmp in (tmp_w, tmp_m):
                if p_tmp.exists():
                    try:
                        p_tmp.unlink()
                    except OSError:
                        pass
        return w_path, m_path

    @classmethod
    def load(cls, npz_path: Path | str, meta_path: Optional[Path | str] = None) -> "TacNetV2":
        w_path = Path(npz_path)
        if not w_path.exists():
            raise FileNotFoundError(f"TacNetV2 weights not found: {w_path}")
        m_path = _resolve_meta_path(w_path, meta_path)
        meta: Dict[str, Any] = {}
        if m_path.exists():
            try:
                loaded = json.loads(m_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid TacNetV2 metadata JSON at {m_path}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"TacNetV2 metadata at {m_path} must be a JSON object")
            meta = loaded
        try:
            with np.load(w_path, allow_pickle=False) as data:
                weights = {k: np.array(data[k]) for k in data.files if k in REQUIRED_V2_WEIGHT_KEYS}
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted TacNetV2 checkpoint {w_path}: {exc}") from exc
        return cls(weights=weights, meta=meta)


def is_tacnet_v2_checkpoint(npz_path: Path | str, meta_path: Optional[Path | str] = None) -> bool:
    """Detect whether a `.npz` checkpoint is `TacNetV2` vs legacy `TacNet91Hz`."""
    w_path = Path(npz_path)
    if not w_path.exists():
        return False
    m_path = _resolve_meta_path(w_path, meta_path)
    if m_path.exists():
        try:
            meta = json.loads(m_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and (
                meta.get("schema") == TACNET_V2_SCHEMA
                or str(meta.get("architecture", "")).startswith("tacnet_v2")
            ):
                return True
        except Exception:
            pass
    try:
        with np.load(w_path, allow_pickle=False) as data:
            return "seq_stem_w" in data.files and "sp_stem_w" in data.files
    except Exception:
        return False


def load_tactile_model(
    npz_path: Path | str,
    meta_path: Optional[Path | str] = None,
) -> TacNetV2 | TacNet91Hz:
    """Auto-detect and load either `TacNetV2` (spatial 85-taxel) or legacy `TacNet91Hz`."""
    w_path = Path(npz_path)
    if not w_path.exists():
        raise FileNotFoundError(f"Tactile model checkpoint not found: {w_path}")
    if is_tacnet_v2_checkpoint(w_path, meta_path):
        return TacNetV2.load(w_path, meta_path)
    return TacNet91Hz.load(w_path, meta_path)


ALL_TACTILE_BACKBONE_CLASSES: Tuple[type, ...] = (TacNet91Hz, TacNetV2)


# ---------------------------------------------------------------------------
# PyTorch GPU Training & Exact BatchNorm-Folding Export Helpers (lazy torch)
# ---------------------------------------------------------------------------


def fold_conv1d_bn(conv: Any, bn: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Fold PyTorch `Conv1d + BatchNorm1d` exactly into `(weight, bias)` NumPy arrays."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float64)
        if conv.bias is not None
        else np.zeros((w.shape[0],), dtype=np.float64)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    eps = float(bn.eps)
    scale = gamma / np.sqrt(var + eps)
    w_f = w * scale[:, None, None]
    b_f = (b - mean) * scale + beta
    return w_f.astype(np.float32), b_f.astype(np.float32)


def fold_linear_bn(linear: Any, bn: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Fold PyTorch `Linear + BatchNorm1d` exactly into `(weight, bias)` NumPy arrays."""
    w = linear.weight.detach().cpu().numpy().astype(np.float64)
    b = (
        linear.bias.detach().cpu().numpy().astype(np.float64)
        if linear.bias is not None
        else np.zeros((w.shape[0],), dtype=np.float64)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    eps = float(bn.eps)
    scale = gamma / np.sqrt(var + eps)
    w_f = w * scale[:, None]
    b_f = (b - mean) * scale + beta
    return w_f.astype(np.float32), b_f.astype(np.float32)


def build_torch_tacnet_v2(n_classes: int):
    """Build the PyTorch `TacNetV2` module matching pure-NumPy inference after BN folding."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _ResBlock1D(nn.Module):
        def __init__(self, c: int, k: int = 5, dilation: int = 1, drop: float = 0.15):
            super().__init__()
            pad = (k - 1) * dilation // 2
            self.c1 = nn.Conv1d(c, c, k, padding=pad, dilation=dilation)
            self.bn1 = nn.BatchNorm1d(c)
            self.drop = nn.Dropout(drop)
            self.c2 = nn.Conv1d(c, c, k, padding=pad, dilation=dilation)
            self.bn2 = nn.BatchNorm1d(c)

        def forward(self, x):
            h = self.drop(F.gelu(self.bn1(self.c1(x))))
            h = self.bn2(self.c2(h))
            return F.gelu(x + h)

    class _TorchTacNetV2(nn.Module):
        def __init__(self, n_cls: int):
            super().__init__()
            self.seq_stem_c = nn.Conv1d(SEQ_CHANNELS, 64, 5, padding=2)
            self.seq_stem_bn = nn.BatchNorm1d(64)
            self.seq_b1 = _ResBlock1D(64, k=5, dilation=1, drop=0.15)
            self.seq_b2 = _ResBlock1D(64, k=5, dilation=2, drop=0.15)
            self.seq_b3 = _ResBlock1D(64, k=3, dilation=4, drop=0.15)
            self.seq_attn1 = nn.Conv1d(64, 32, 1)
            self.seq_attn2 = nn.Conv1d(32, 1, 1)

            self.sp_stem_c = nn.Conv1d(SPATIAL_CHANNELS, 48, 5, padding=2)
            self.sp_stem_bn = nn.BatchNorm1d(48)
            self.sp_b1 = _ResBlock1D(48, k=5, dilation=1, drop=0.15)
            self.sp_b2 = _ResBlock1D(48, k=3, dilation=2, drop=0.15)
            self.sp_attn1 = nn.Conv1d(48, 24, 1)
            self.sp_attn2 = nn.Conv1d(24, 1, 1)

            self.phys_l1 = nn.Linear(V2_PHYS_DIM, 96)
            self.phys_bn1 = nn.BatchNorm1d(96)
            self.phys_drop = nn.Dropout(0.20)
            self.phys_l2 = nn.Linear(96, 64)
            self.phys_bn2 = nn.BatchNorm1d(64)

            self.fuse_l1 = nn.Linear(64 * 3 + 48 * 3 + 64, 128)
            self.fuse_bn1 = nn.BatchNorm1d(128)
            self.fuse_drop = nn.Dropout(0.25)
            self.fuse_l2 = nn.Linear(128, V2_EMBED_DIM)
            self.fuse_bn2 = nn.BatchNorm1d(V2_EMBED_DIM)
            self.head = nn.Linear(V2_EMBED_DIM, n_cls)

        def forward(self, xp, xs, xsp):
            h = F.gelu(self.seq_stem_bn(self.seq_stem_c(xs)))
            h = self.seq_b3(self.seq_b2(self.seq_b1(h)))
            w = torch.softmax(self.seq_attn2(torch.tanh(self.seq_attn1(h))), dim=2)
            seq_feat = torch.cat([h.mean(dim=2), h.amax(dim=2), (h * w).sum(dim=2)], dim=1)

            p = self.phys_drop(F.gelu(self.phys_bn1(self.phys_l1(xp))))
            p = F.gelu(self.phys_bn2(self.phys_l2(p)))

            hs = F.gelu(self.sp_stem_bn(self.sp_stem_c(xsp)))
            hs = self.sp_b2(self.sp_b1(hs))
            ws = torch.softmax(self.sp_attn2(torch.tanh(self.sp_attn1(hs))), dim=2)
            sp_feat = torch.cat([hs.mean(dim=2), hs.amax(dim=2), (hs * ws).sum(dim=2)], dim=1)

            f = self.fuse_drop(F.gelu(self.fuse_bn1(self.fuse_l1(torch.cat([seq_feat, p, sp_feat], dim=1)))))
            z = F.gelu(self.fuse_bn2(self.fuse_l2(f)))
            return self.head(z), z

    return _TorchTacNetV2(int(n_classes))


def export_torch_tacnet_v2_weights(
    model: Any,
    *,
    phys_mean: np.ndarray,
    phys_std: np.ndarray,
    seq_mean: np.ndarray,
    seq_std: np.ndarray,
    sp_mean: np.ndarray,
    sp_std: np.ndarray,
    temperature: float,
    class_centroids: np.ndarray,
    ood_inv_cov: np.ndarray,
    ood_threshold: float,
) -> Dict[str, np.ndarray]:
    """Fold all BatchNorm layers in an eval-mode `_TorchTacNetV2` into pure-NumPy weights."""
    model.eval()
    w: Dict[str, np.ndarray] = {}
    w["seq_stem_w"], w["seq_stem_b"] = fold_conv1d_bn(model.seq_stem_c, model.seq_stem_bn)
    for bname in ("seq_b1", "seq_b2", "seq_b3", "sp_b1", "sp_b2"):
        blk = getattr(model, bname)
        w[f"{bname}_c1_w"], w[f"{bname}_c1_b"] = fold_conv1d_bn(blk.c1, blk.bn1)
        w[f"{bname}_c2_w"], w[f"{bname}_c2_b"] = fold_conv1d_bn(blk.c2, blk.bn2)
    w["sp_stem_w"], w["sp_stem_b"] = fold_conv1d_bn(model.sp_stem_c, model.sp_stem_bn)

    for aname in ("seq_attn1", "seq_attn2", "sp_attn1", "sp_attn2"):
        layer = getattr(model, aname)
        w[f"{aname}_w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        w[f"{aname}_b"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    w["phys_l1_w"], w["phys_l1_b"] = fold_linear_bn(model.phys_l1, model.phys_bn1)
    w["phys_l2_w"], w["phys_l2_b"] = fold_linear_bn(model.phys_l2, model.phys_bn2)
    w["fuse_l1_w"], w["fuse_l1_b"] = fold_linear_bn(model.fuse_l1, model.fuse_bn1)
    w["fuse_l2_w"], w["fuse_l2_b"] = fold_linear_bn(model.fuse_l2, model.fuse_bn2)
    w["head_w"] = model.head.weight.detach().cpu().numpy().astype(np.float32)
    w["head_b"] = model.head.bias.detach().cpu().numpy().astype(np.float32)

    w["phys_mean"] = np.asarray(phys_mean, dtype=np.float32).reshape(V2_PHYS_DIM)
    w["phys_std"] = np.asarray(phys_std, dtype=np.float32).reshape(V2_PHYS_DIM)
    w["seq_mean"] = np.asarray(seq_mean, dtype=np.float32).reshape(SEQ_CHANNELS)
    w["seq_std"] = np.asarray(seq_std, dtype=np.float32).reshape(SEQ_CHANNELS)
    w["sp_mean"] = np.asarray(sp_mean, dtype=np.float32).reshape(SPATIAL_CHANNELS)
    w["sp_std"] = np.asarray(sp_std, dtype=np.float32).reshape(SPATIAL_CHANNELS)
    w["temperature"] = np.array([float(temperature)], dtype=np.float32)
    w["class_centroids"] = np.asarray(class_centroids, dtype=np.float32)
    w["ood_inv_cov"] = np.asarray(ood_inv_cov, dtype=np.float32)
    w["ood_threshold"] = np.array([float(ood_threshold)], dtype=np.float32)
    return w


def load_folded_tacnet_v2_into_torch(np_model: TacNetV2):
    """Load a folded pure-NumPy `TacNetV2` into `_TorchTacNetV2` with exact FP32 parity.

    Sets every `BatchNorm1d` layer to frozen identity (`weight=1, bias=0, running_mean=0,
    running_var=1-eps, eval()`) so fine-tuning starts at exact `< 1e-5` logit parity with
    the pure-NumPy checkpoint and exports cleanly back via `export_torch_tacnet_v2_weights`.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    m = build_torch_tacnet_v2(len(np_model.class_names))

    def _set_wb(mod: Any, w_arr: np.ndarray, b_arr: np.ndarray) -> None:
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(np.asarray(w_arr, dtype=np.float32)))
            mod.bias.copy_(torch.from_numpy(np.asarray(b_arr, dtype=np.float32)))

    _set_wb(m.seq_stem_c, np_model.seq_stem_w, np_model.seq_stem_b)
    for bname in ("seq_b1", "seq_b2", "seq_b3", "sp_b1", "sp_b2"):
        blk = getattr(m, bname)
        _set_wb(blk.c1, getattr(np_model, f"{bname}_c1_w"), getattr(np_model, f"{bname}_c1_b"))
        _set_wb(blk.c2, getattr(np_model, f"{bname}_c2_w"), getattr(np_model, f"{bname}_c2_b"))
    _set_wb(m.sp_stem_c, np_model.sp_stem_w, np_model.sp_stem_b)
    for aname in ("seq_attn1", "seq_attn2", "sp_attn1", "sp_attn2"):
        _set_wb(getattr(m, aname), getattr(np_model, f"{aname}_w"), getattr(np_model, f"{aname}_b"))
    _set_wb(m.phys_l1, np_model.phys_l1_w, np_model.phys_l1_b)
    _set_wb(m.phys_l2, np_model.phys_l2_w, np_model.phys_l2_b)
    _set_wb(m.fuse_l1, np_model.fuse_l1_w, np_model.fuse_l1_b)
    _set_wb(m.fuse_l2, np_model.fuse_l2_w, np_model.fuse_l2_b)
    _set_wb(m.head, np_model.head_w, np_model.head_b)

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

    stats = V2NormStats(
        phys_mean=np.asarray(np_model.phys_mean, dtype=np.float32).copy(),
        phys_std=np.asarray(np_model.phys_std, dtype=np.float32).copy(),
        seq_mean=np.asarray(np_model.seq_mean, dtype=np.float32).copy(),
        seq_std=np.asarray(np_model.seq_std, dtype=np.float32).copy(),
        sp_mean=np.asarray(np_model.sp_mean, dtype=np.float32).copy(),
        sp_std=np.asarray(np_model.sp_std, dtype=np.float32).copy(),
    )
    m.eval()
    return m, stats
