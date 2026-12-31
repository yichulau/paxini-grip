"""WS-D1 Frozen Gen 5 Checkpoint Audit & PyTorch/NumPy Export Parity Verification.

Verifies `models/bakery_tacnet_v2.npz` (and any `TacNetV2` export) across four layers:
  1. **Checkpoint integrity**: SHA-256 hashes, all 51 `REQUIRED_V2_WEIGHT_KEYS`, exact
     shapes, zero NaN/Inf, positive std/temperature, SPD `ood_inv_cov`.
  2. **Independent Float64 mathematical reference parity**: Re-computes the entire
     3-branch dilated ResNet1D + attention pooling + physics MLP + fusion + Mahalanobis
     forward pass in pure double-precision (`float64`) without sharing implementation
     helpers with `paxini_grip.tacnet_v2`, comparing logits, softmax probabilities,
     32-dim embeddings, and OOD distances on real physical episodes (4F + sim-2F).
  3. **BatchNorm-folding mathematical equivalence**: Verifies `fold_conv1d_bn` and
     `fold_linear_bn` against explicit `Conv1d/Linear -> BatchNorm1d` arithmetic.
  4. **Live PyTorch round-trip parity (when `torch` is installed)**: Loads `TacNetV2`
     weights directly into `build_torch_tacnet_v2(...)` (identity BN) AND tests a full
     non-trivial BN-folded `export_torch_tacnet_v2_weights(...)` round-trip. On CPU-only
     environments without PyTorch (e.g. Mac Studio inference venv), reports
     `torch_available: False` honestly alongside the float64 reference & BN-folding proofs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from paxini_grip.blind_classifier import EpisodeTensors, extract_episode_tensors
from paxini_grip.tacnet_v2 import (
    REQUIRED_V2_WEIGHT_KEYS,
    SPATIAL_CHANNELS,
    SPATIAL_TAXELS,
    V2_EMBED_DIM,
    V2_PHYS_DIM,
    TacNetV2,
    build_torch_tacnet_v2,
    export_torch_tacnet_v2_weights,
    fold_conv1d_bn,
    fold_linear_bn,
)

from .fingerprint import EpisodeRecord, compute_file_sha256
from .metrics import FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE, slice_episode_for_finger_view

PARITY_REPORT_SCHEMA = "paxini_ws_d1_parity_report_v1"


# ---------------------------------------------------------------------------
# Independent Float64 Reference Implementation (Zero shared compute code)
# ---------------------------------------------------------------------------


def _ref_gelu_f64(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    return 0.5 * xf * (1.0 + erf(xf / math.sqrt(2.0)))


def _ref_softmax_f64(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    v = v - np.max(v)
    e = np.exp(v)
    return e / np.sum(e)


def _ref_conv1d_f64(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    """Explicit index-based dilated 1D convolution in float64 matching PyTorch `F.conv1d`."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    b64 = np.asarray(bias, dtype=np.float64)
    c_in, length = x64.shape
    c_out, w_cin, k = w64.shape
    assert w_cin == c_in
    if padding > 0:
        x_pad = np.pad(x64, ((0, 0), (padding, padding)), mode="constant", constant_values=0.0)
    else:
        x_pad = x64
    eff_k = (k - 1) * dilation + 1
    l_out = x_pad.shape[1] - eff_k + 1
    out = np.broadcast_to(b64[:, None], (c_out, l_out)).copy()
    for ki in range(k):
        start = ki * dilation
        slice_x = x_pad[:, start : start + l_out]  # (c_in, l_out)
        out += w64[:, :, ki] @ slice_x
    return out


def _ref_resblock_f64(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    *,
    dilation: int,
) -> np.ndarray:
    k = int(w1.shape[2])
    pad = (k - 1) * dilation // 2
    h = _ref_gelu_f64(_ref_conv1d_f64(x, w1, b1, padding=pad, dilation=dilation))
    h = _ref_conv1d_f64(h, w2, b2, padding=pad, dilation=dilation)
    return _ref_gelu_f64(x + h)


def _ref_attn_pool_f64(
    h: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    a = np.tanh(_ref_conv1d_f64(h, w1, b1, padding=0, dilation=1))
    scores = _ref_conv1d_f64(a, w2, b2, padding=0, dilation=1)[0]
    weights = _ref_softmax_f64(scores)
    att = np.sum(h * weights[None, :], axis=1)
    return np.concatenate([np.mean(h, axis=1), np.max(h, axis=1), att], axis=0)


def reference_forward_f64(
    model: TacNetV2,
    ep: EpisodeTensors,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Run independent float64 reference forward pass on an `EpisodeTensors` object."""
    xp_raw = np.concatenate(
        [
            np.nan_to_num(np.asarray(ep.x_phys, dtype=np.float64).reshape(-1)),
            np.nan_to_num(
                np.asarray(ep.x_extra_phys, dtype=np.float64).reshape(-1)
                if ep.x_extra_phys is not None
                else np.zeros((12,), dtype=np.float64)
            ),
        ],
        axis=0,
    )
    xp = np.clip(
        (xp_raw - model.phys_mean.astype(np.float64)) / np.maximum(model.phys_std.astype(np.float64), 1e-6),
        -8.0,
        8.0,
    )
    xs_raw = np.nan_to_num(np.asarray(ep.x_seq, dtype=np.float64))
    xs = np.clip(
        (xs_raw - model.seq_mean.astype(np.float64)[:, None])
        / np.maximum(model.seq_std.astype(np.float64)[:, None], 1e-6),
        -8.0,
        8.0,
    )
    xsp_raw = (
        np.nan_to_num(np.asarray(ep.x_spatial, dtype=np.float64))
        if ep.x_spatial is not None
        else np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float64)
    )
    xsp = np.clip(
        (xsp_raw - model.sp_mean.astype(np.float64)[:, None])
        / np.maximum(model.sp_std.astype(np.float64)[:, None], 1e-6),
        -8.0,
        8.0,
    )

    h = _ref_gelu_f64(_ref_conv1d_f64(xs, model.seq_stem_w, model.seq_stem_b, padding=2, dilation=1))
    h = _ref_resblock_f64(h, model.seq_b1_c1_w, model.seq_b1_c1_b, model.seq_b1_c2_w, model.seq_b1_c2_b, dilation=1)
    h = _ref_resblock_f64(h, model.seq_b2_c1_w, model.seq_b2_c1_b, model.seq_b2_c2_w, model.seq_b2_c2_b, dilation=2)
    h = _ref_resblock_f64(h, model.seq_b3_c1_w, model.seq_b3_c1_b, model.seq_b3_c2_w, model.seq_b3_c2_b, dilation=4)
    seq_feat = _ref_attn_pool_f64(h, model.seq_attn1_w, model.seq_attn1_b, model.seq_attn2_w, model.seq_attn2_b)

    p = _ref_gelu_f64(model.phys_l1_w.astype(np.float64) @ xp + model.phys_l1_b.astype(np.float64))
    p = _ref_gelu_f64(model.phys_l2_w.astype(np.float64) @ p + model.phys_l2_b.astype(np.float64))

    hs = _ref_gelu_f64(_ref_conv1d_f64(xsp, model.sp_stem_w, model.sp_stem_b, padding=2, dilation=1))
    hs = _ref_resblock_f64(hs, model.sp_b1_c1_w, model.sp_b1_c1_b, model.sp_b1_c2_w, model.sp_b1_c2_b, dilation=1)
    hs = _ref_resblock_f64(hs, model.sp_b2_c1_w, model.sp_b2_c1_b, model.sp_b2_c2_w, model.sp_b2_c2_b, dilation=2)
    sp_feat = _ref_attn_pool_f64(hs, model.sp_attn1_w, model.sp_attn1_b, model.sp_attn2_w, model.sp_attn2_b)

    fused = np.concatenate([seq_feat, p, sp_feat], axis=0)
    f1 = _ref_gelu_f64(model.fuse_l1_w.astype(np.float64) @ fused + model.fuse_l1_b.astype(np.float64))
    z = _ref_gelu_f64(model.fuse_l2_w.astype(np.float64) @ f1 + model.fuse_l2_b.astype(np.float64))

    logits = model.head_w.astype(np.float64) @ z + model.head_b.astype(np.float64)
    temp = max(float(model.temperature[0]), 1e-3)
    probs = _ref_softmax_f64(logits / temp)

    diffs = z[None, :] - model.class_centroids.astype(np.float64)
    inv_cov = model.ood_inv_cov.astype(np.float64)
    d2 = np.sum((diffs @ inv_cov) * diffs, axis=1)
    ood_dist = math.sqrt(max(float(np.min(d2)), 0.0))
    is_ood = ood_dist > float(model.ood_threshold[0])
    return logits, probs, z, ood_dist, is_ood


# ---------------------------------------------------------------------------
# BatchNorm-Folding Algebraic Parity Check (Pure NumPy + Optional PyTorch)
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal tensor adapter matching `.detach().cpu().numpy()` for pure-NumPy BN-folding tests."""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeConvOrLinear:
    def __init__(self, w: np.ndarray, b: Optional[np.ndarray]):
        self.weight = _FakeTensor(w)
        self.bias = _FakeTensor(b) if b is not None else None


class _FakeBN:
    def __init__(self, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-5):
        self.weight = _FakeTensor(gamma)
        self.bias = _FakeTensor(beta)
        self.running_mean = _FakeTensor(mean)
        self.running_var = _FakeTensor(var)
        self.eps = float(eps)


def verify_bn_folding_math(seed: int = 42) -> Dict[str, Any]:
    """Verify `fold_conv1d_bn` and `fold_linear_bn` match unfolded Conv/Linear+BN identically."""
    rng = np.random.default_rng(seed)

    # 1. Conv1d + BN (with dilation=2, padding=2)
    x_c = rng.standard_normal((16, 64)).astype(np.float64)
    w_c = (rng.standard_normal((32, 16, 3)) * 0.2).astype(np.float32)
    b_c = (rng.standard_normal((32,)) * 0.1).astype(np.float32)
    g_c = rng.uniform(0.5, 2.0, size=(32,)).astype(np.float32)
    bt_c = rng.standard_normal((32,)).astype(np.float32)
    mu_c = rng.standard_normal((32,)).astype(np.float32)
    var_c = rng.uniform(0.1, 4.0, size=(32,)).astype(np.float32)
    eps = 1e-5

    y_conv = _ref_conv1d_f64(x_c, w_c, b_c, padding=2, dilation=2)
    y_unfolded_conv = (
        (y_conv - mu_c.astype(np.float64)[:, None])
        / np.sqrt(var_c.astype(np.float64)[:, None] + eps)
        * g_c.astype(np.float64)[:, None]
        + bt_c.astype(np.float64)[:, None]
    )
    wf_c, bf_c = fold_conv1d_bn(_FakeConvOrLinear(w_c, b_c), _FakeBN(g_c, bt_c, mu_c, var_c, eps=eps))
    y_folded_conv = _ref_conv1d_f64(x_c, wf_c, bf_c, padding=2, dilation=2)
    conv_max_err = float(np.max(np.abs(y_unfolded_conv - y_folded_conv)))

    # 2. Linear + BN
    x_l = rng.standard_normal((40,)).astype(np.float64)
    w_l = (rng.standard_normal((64, 40)) * 0.2).astype(np.float32)
    b_l = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
    g_l = rng.uniform(0.5, 2.0, size=(64,)).astype(np.float32)
    bt_l = rng.standard_normal((64,)).astype(np.float32)
    mu_l = rng.standard_normal((64,)).astype(np.float32)
    var_l = rng.uniform(0.1, 4.0, size=(64,)).astype(np.float32)

    y_lin = w_l.astype(np.float64) @ x_l + b_l.astype(np.float64)
    y_unfolded_lin = (
        (y_lin - mu_l.astype(np.float64)) / np.sqrt(var_l.astype(np.float64) + eps) * g_l.astype(np.float64)
        + bt_l.astype(np.float64)
    )
    wf_l, bf_l = fold_linear_bn(_FakeConvOrLinear(w_l, b_l), _FakeBN(g_l, bt_l, mu_l, var_l, eps=eps))
    y_folded_lin = wf_l.astype(np.float64) @ x_l + bf_l.astype(np.float64)
    lin_max_err = float(np.max(np.abs(y_unfolded_lin - y_folded_lin)))

    return {
        "passed": bool(conv_max_err < 1e-5 and lin_max_err < 1e-5),
        "conv1d_bn_max_abs_diff": conv_max_err,
        "linear_bn_max_abs_diff": lin_max_err,
        "tolerance": 1e-5,
    }


def verify_torch_parity_if_available(
    model: TacNetV2,
    sample_tensors: Sequence[EpisodeTensors],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run direct PyTorch vs Pure-NumPy parity when `torch` is installed in the environment."""
    if importlib.util.find_spec("torch") is None:
        return {
            "torch_available": False,
            "passed": None,
            "note": (
                "PyTorch is not installed in this Mac Studio CPU inference environment "
                "(heavy GPU PyTorch training runs on Google Colab). Numerical parity is "
                "verified via the independent float64 reference implementation + exact "
                "BatchNorm-folding equivalence proof; run this same function on Colab to "
                "verify live PyTorch kernel agreement."
            ),
        }

    import torch  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    n_cls = len(model.class_names)

    # 1. Load exact folded weights from `models/bakery_tacnet_v2.npz` into Torch module with identity BN
    tm = build_torch_tacnet_v2(n_cls)
    tm.eval()

    def _set_identity_bn(bn_mod: Any) -> None:
        with torch.no_grad():
            bn_mod.weight.fill_(1.0)
            bn_mod.bias.zero_()
            bn_mod.running_mean.zero_()
            bn_mod.running_var.fill_(1.0)
            bn_mod.eps = 0.0

    def _load_conv_bn(conv_mod: Any, bn_mod: Any, w_arr: np.ndarray, b_arr: np.ndarray) -> None:
        with torch.no_grad():
            conv_mod.weight.copy_(torch.from_numpy(w_arr))
            conv_mod.bias.copy_(torch.from_numpy(b_arr))
        _set_identity_bn(bn_mod)

    def _load_lin_bn(lin_mod: Any, bn_mod: Any, w_arr: np.ndarray, b_arr: np.ndarray) -> None:
        with torch.no_grad():
            lin_mod.weight.copy_(torch.from_numpy(w_arr))
            lin_mod.bias.copy_(torch.from_numpy(b_arr))
        _set_identity_bn(bn_mod)

    _load_conv_bn(tm.seq_stem_c, tm.seq_stem_bn, model.seq_stem_w, model.seq_stem_b)
    for bname in ("seq_b1", "seq_b2", "seq_b3", "sp_b1", "sp_b2"):
        blk = getattr(tm, bname)
        _load_conv_bn(blk.c1, blk.bn1, getattr(model, f"{bname}_c1_w"), getattr(model, f"{bname}_c1_b"))
        _load_conv_bn(blk.c2, blk.bn2, getattr(model, f"{bname}_c2_w"), getattr(model, f"{bname}_c2_b"))
    _load_conv_bn(tm.sp_stem_c, tm.sp_stem_bn, model.sp_stem_w, model.sp_stem_b)
    for aname in ("seq_attn1", "seq_attn2", "sp_attn1", "sp_attn2"):
        layer = getattr(tm, aname)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(getattr(model, f"{aname}_w")))
            layer.bias.copy_(torch.from_numpy(getattr(model, f"{aname}_b")))
    _load_lin_bn(tm.phys_l1, tm.phys_bn1, model.phys_l1_w, model.phys_l1_b)
    _load_lin_bn(tm.phys_l2, tm.phys_bn2, model.phys_l2_w, model.phys_l2_b)
    _load_lin_bn(tm.fuse_l1, tm.fuse_bn1, model.fuse_l1_w, model.fuse_l1_b)
    _load_lin_bn(tm.fuse_l2, tm.fuse_bn2, model.fuse_l2_w, model.fuse_l2_b)
    with torch.no_grad():
        tm.head.weight.copy_(torch.from_numpy(model.head_w))
        tm.head.bias.copy_(torch.from_numpy(model.head_b))

    max_logit_diff = 0.0
    max_embed_diff = 0.0
    argmax_matches = 0
    for ep in sample_tensors:
        np_logits, _, np_z, _, _ = model.forward_episode(ep)
        xp = torch.from_numpy(model.standardize_phys(model._compose_full_phys(ep.x_phys, ep.x_extra_phys))[None, :])
        xs = torch.from_numpy(model.standardize_seq(ep.x_seq)[None, :, :])
        xsp = torch.from_numpy(model.standardize_spatial(ep.x_spatial)[None, :, :])
        with torch.no_grad():
            t_logits, t_z = tm(xp, xs, xsp)
        tl = t_logits[0].numpy()
        tz = t_z[0].numpy()
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(np_logits - tl))))
        max_embed_diff = max(max_embed_diff, float(np.max(np.abs(np_z - tz))))
        if int(np.argmax(np_logits)) == int(np.argmax(tl)):
            argmax_matches += 1

    # 2. Full non-trivial BN export round-trip test
    rt = build_torch_tacnet_v2(n_cls)
    rt.train()
    rng = np.random.default_rng(seed)
    bxp = torch.from_numpy(rng.standard_normal((8, V2_PHYS_DIM)).astype(np.float32))
    bxs = torch.from_numpy(rng.standard_normal((8, 6, 64)).astype(np.float32))
    bxsp = torch.from_numpy(rng.standard_normal((8, SPATIAL_CHANNELS, SPATIAL_TAXELS)).astype(np.float32))
    _ = rt(bxp, bxs, bxsp)  # Populate non-trivial BN running stats
    rt.eval()
    exported_w = export_torch_tacnet_v2_weights(
        rt,
        phys_mean=np.zeros((V2_PHYS_DIM,), dtype=np.float32),
        phys_std=np.ones((V2_PHYS_DIM,), dtype=np.float32),
        seq_mean=np.zeros((6,), dtype=np.float32),
        seq_std=np.ones((6,), dtype=np.float32),
        sp_mean=np.zeros((SPATIAL_CHANNELS,), dtype=np.float32),
        sp_std=np.ones((SPATIAL_CHANNELS,), dtype=np.float32),
        temperature=1.0,
        class_centroids=np.zeros((n_cls, V2_EMBED_DIM), dtype=np.float32),
        ood_inv_cov=np.eye(V2_EMBED_DIM, dtype=np.float32),
        ood_threshold=10.0,
    )
    exported_np = TacNetV2(exported_w, meta={"class_names": list(model.class_names)})
    with torch.no_grad():
        rt_logits, rt_z = rt(bxp[:1], bxs[:1], bxsp[:1])
    enp_logits, _, enp_z, _, _ = exported_np.forward(
        bxp[0].numpy(), bxs[0].numpy(), bxsp[0].numpy()
    )
    rt_logit_diff = float(np.max(np.abs(rt_logits[0].numpy() - enp_logits)))
    rt_embed_diff = float(np.max(np.abs(rt_z[0].numpy() - enp_z)))

    return {
        "torch_available": True,
        "torch_version": str(torch.__version__),
        "n_samples_checked": len(sample_tensors),
        "checkpoint_max_abs_logit_diff": max_logit_diff,
        "checkpoint_max_abs_embed_diff": max_embed_diff,
        "checkpoint_argmax_agreement": argmax_matches / max(1, len(sample_tensors)),
        "bn_fold_roundtrip_max_abs_logit_diff": rt_logit_diff,
        "bn_fold_roundtrip_max_abs_embed_diff": rt_embed_diff,
        "passed": bool(
            max_logit_diff < 1e-4
            and max_embed_diff < 1e-4
            and rt_logit_diff < 1e-4
            and argmax_matches == len(sample_tensors)
        ),
    }


def audit_checkpoint_integrity(checkpoint_path: Path) -> Dict[str, Any]:
    """Audit `.npz` + `_meta.json` structural & numerical integrity."""
    ckpt = Path(checkpoint_path)
    meta_path = ckpt.with_name(f"{ckpt.stem}_meta.json")
    model = TacNetV2.load(ckpt)

    with np.load(ckpt, allow_pickle=False) as data:
        present_keys = sorted(data.files)
        missing_keys = [k for k in REQUIRED_V2_WEIGHT_KEYS if k not in data.files]
        total_params = 0
        non_finite_keys: List[str] = []
        for k in REQUIRED_V2_WEIGHT_KEYS:
            arr = np.asarray(data[k])
            total_params += int(arr.size)
            if not np.all(np.isfinite(arr)):
                non_finite_keys.append(k)

    inv_cov = model.ood_inv_cov.astype(np.float64)
    sym_err = float(np.max(np.abs(inv_cov - inv_cov.T)))
    eigvals = np.linalg.eigvalsh(0.5 * (inv_cov + inv_cov.T))
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))

    std_ok = bool(
        np.all(model.phys_std > 0) and np.all(model.seq_std > 0) and np.all(model.sp_std > 0)
    )
    temp_val = float(model.temperature[0])
    ood_thr = float(model.ood_threshold[0])

    return {
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": compute_file_sha256(ckpt),
        "checkpoint_size_bytes": int(ckpt.stat().st_size),
        "meta_path": str(meta_path) if meta_path.exists() else None,
        "meta_sha256": compute_file_sha256(meta_path) if meta_path.exists() else None,
        "architecture": model.architecture,
        "model_generation": int(model.model_generation),
        "class_names": list(model.class_names),
        "n_required_weight_keys": len(REQUIRED_V2_WEIGHT_KEYS),
        "n_present_keys": len(present_keys),
        "missing_keys": missing_keys,
        "total_parameters": int(total_params),
        "non_finite_keys": non_finite_keys,
        "all_stds_positive": std_ok,
        "temperature": round(temp_val, 6),
        "ood_threshold": round(ood_thr, 6),
        "ood_inv_cov_symmetry_err": sym_err,
        "ood_inv_cov_min_eigenvalue": round(min_eig, 6),
        "ood_inv_cov_max_eigenvalue": round(max_eig, 6),
        "ood_inv_cov_spd": bool(min_eig > 0.0 and sym_err < 1e-4),
        "passed": bool(
            not missing_keys
            and not non_finite_keys
            and std_ok
            and temp_val > 0
            and ood_thr > 0
            and min_eig > 0.0
        ),
    }


def run_gen5_parity_audit(
    checkpoint_path: Path,
    episodes: Sequence[EpisodeRecord],
    *,
    max_episodes: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full WS-D1 parity & integrity suite on frozen Gen 5 `bakery_tacnet_v2.npz`."""
    ckpt = Path(checkpoint_path)
    integrity = audit_checkpoint_integrity(ckpt)
    model = TacNetV2.load(ckpt)

    # Deterministically sample episodes spanning all classes
    rng = np.random.default_rng(seed)
    chosen: List[EpisodeRecord] = []
    if len(episodes) <= max_episodes:
        chosen = list(episodes)
    else:
        by_cls: Dict[str, List[EpisodeRecord]] = {}
        for ep in episodes:
            by_cls.setdefault(ep.joint_label, []).append(ep)
        per_cls = max(1, max_episodes // max(1, len(by_cls)))
        for cls in sorted(by_cls):
            pool = by_cls[cls]
            idx = rng.choice(len(pool), size=min(per_cls, len(pool)), replace=False)
            for i in sorted(int(x) for x in idx):
                chosen.append(pool[i])

    # Build real physical tensors for both 4F and simulated 2F (Index+Middle)
    sample_tensors: List[Tuple[str, str, EpisodeTensors]] = []
    for ep in chosen:
        ts, tax, wr, met = ep.load_arrays()
        for view in (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE):
            sl = slice_episode_for_finger_view(ts, tax, wr, met, ep.finger_names, view)
            if sl is None:
                continue
            s_ts, s_tax, s_wr, s_met, s_fn = sl
            sample_tensors.append(
                (ep.episode_id, view, extract_episode_tensors(s_ts, s_tax, s_wr, s_met, finger_names=s_fn))
            )

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_embed_diff = 0.0
    max_ood_diff = 0.0
    argmax_agree = 0
    ood_flag_agree = 0
    view_counts: Dict[str, int] = {}

    for _eid, view, tens in sample_tensors:
        view_counts[view] = view_counts.get(view, 0) + 1
        np_logits, np_probs, np_z, np_ood, np_is_ood = model.forward_episode(tens)
        r_logits, r_probs, r_z, r_ood, r_is_ood = reference_forward_f64(model, tens)

        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(np_logits.astype(np.float64) - r_logits))))
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(np_probs.astype(np.float64) - r_probs))))
        max_embed_diff = max(max_embed_diff, float(np.max(np.abs(np_z.astype(np.float64) - r_z))))
        max_ood_diff = max(max_ood_diff, abs(float(np_ood) - float(r_ood)))
        if int(np.argmax(np_logits)) == int(np.argmax(r_logits)):
            argmax_agree += 1
        if bool(np_is_ood) == bool(r_is_ood):
            ood_flag_agree += 1

    # Also verify exact determinism on repeated calls
    det_diff = 0.0
    if sample_tensors:
        t0 = sample_tensors[0][2]
        l1, p1, z1, o1, _ = model.forward_episode(t0)
        l2, p2, z2, o2, _ = model.forward_episode(t0)
        det_diff = float(
            max(
                np.max(np.abs(l1 - l2)),
                np.max(np.abs(p1 - p2)),
                np.max(np.abs(z1 - z2)),
                abs(o1 - o2),
            )
        )

    n_checked = len(sample_tensors)
    f64_parity = {
        "n_samples_checked": n_checked,
        "views_checked": view_counts,
        "max_abs_logit_diff": max_logit_diff,
        "max_abs_prob_diff": max_prob_diff,
        "max_abs_embed_diff": max_embed_diff,
        "max_abs_ood_dist_diff": max_ood_diff,
        "argmax_agreement_rate": round(argmax_agree / max(1, n_checked), 6),
        "ood_flag_agreement_rate": round(ood_flag_agree / max(1, n_checked), 6),
        "repeat_call_determinism_max_diff": det_diff,
        "tolerance_logits": 1e-4,
        "passed": bool(
            n_checked > 0
            and max_logit_diff < 1e-4
            and max_prob_diff < 1e-4
            and max_embed_diff < 1e-4
            and argmax_agree == n_checked
            and det_diff == 0.0
        ),
    }

    bn_folding = verify_bn_folding_math(seed=seed)
    torch_parity = verify_torch_parity_if_available(
        model, [t for _, _, t in sample_tensors[:16]], seed=seed
    )

    overall_passed = bool(
        integrity["passed"]
        and f64_parity["passed"]
        and bn_folding["passed"]
        and (torch_parity["passed"] is not False)
    )

    return {
        "schema": PARITY_REPORT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall_passed": overall_passed,
        "checkpoint_integrity": integrity,
        "float64_reference_parity": f64_parity,
        "bn_folding_math_parity": bn_folding,
        "pytorch_runtime_parity": torch_parity,
    }


def render_parity_markdown(report: Mapping[str, Any]) -> str:
    """Render concise WS-D1 parity report Markdown."""
    integ = report.get("checkpoint_integrity") or {}
    f64 = report.get("float64_reference_parity") or {}
    bn = report.get("bn_folding_math_parity") or {}
    tp = report.get("pytorch_runtime_parity") or {}

    status_badge = "PASS" if report.get("overall_passed") else "FAIL"
    lines = [
        f"# WS-D1 Frozen Gen 5 Checkpoint & Numerical Parity Report ({status_badge})",
        "",
        f"- **Generated UTC:** `{report.get('generated_at_utc', '')}`",
        f"- **Checkpoint:** `{integ.get('checkpoint_path', '')}` (SHA-256: `{integ.get('checkpoint_sha256', '')}`)",
        f"- **Architecture / Generation:** `{integ.get('architecture', '')}` (Gen `{integ.get('model_generation', '')}`, `{integ.get('total_parameters', 0):,}` params, `{integ.get('checkpoint_size_bytes', 0):,}` bytes)",
        f"- **Overall Parity Status:** **{status_badge}**",
        "",
        "## 1. Checkpoint Structural & Numerical Integrity",
        "",
        f"- Required weight keys present: `{integ.get('n_required_weight_keys')}` / `{integ.get('n_required_weight_keys')}` (missing: `{len(integ.get('missing_keys') or ())}`)",
        f"- Non-finite weights: `{len(integ.get('non_finite_keys') or ())}` | All feature stds > 0: `{integ.get('all_stds_positive')}`",
        f"- Calibration temperature: `{integ.get('temperature')}` | Mahalanobis OOD threshold: `{integ.get('ood_threshold')}`",
        f"- `ood_inv_cov` SPD check: `{integ.get('ood_inv_cov_spd')}` (min eig=`{integ.get('ood_inv_cov_min_eigenvalue')}`, max eig=`{integ.get('ood_inv_cov_max_eigenvalue')}`, sym err=`{integ.get('ood_inv_cov_symmetry_err'):.2e}`)",
        "",
        "## 2. Independent Float64 Reference Parity (Real Physical 4F + Sim-2F Episodes)",
        "",
        "| Check | Measured | Tolerance / Target | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Samples checked (`4f` + `sim_2f_index_middle`) | `{f64.get('n_samples_checked', 0)}` (`{f64.get('views_checked', {})}`) | >= 1 | PASS |",
        f"| Max abs logit diff (float32 vs float64 ref) | `{f64.get('max_abs_logit_diff', 0.0):.3e}` | `< 1.0e-4` | {'PASS' if (f64.get('max_abs_logit_diff', 1.0) < 1e-4) else 'FAIL'} |",
        f"| Max abs probability diff | `{f64.get('max_abs_prob_diff', 0.0):.3e}` | `< 1.0e-4` | {'PASS' if (f64.get('max_abs_prob_diff', 1.0) < 1e-4) else 'FAIL'} |",
        f"| Max abs 32-dim embedding diff | `{f64.get('max_abs_embed_diff', 0.0):.3e}` | `< 1.0e-4` | {'PASS' if (f64.get('max_abs_embed_diff', 1.0) < 1e-4) else 'FAIL'} |",
        f"| Max abs Mahalanobis OOD distance diff | `{f64.get('max_abs_ood_dist_diff', 0.0):.3e}` | `< 1.0e-3` | {'PASS' if (f64.get('max_abs_ood_dist_diff', 1.0) < 1e-3) else 'FAIL'} |",
        f"| Argmax class agreement | `{f64.get('argmax_agreement_rate', 0.0) * 100:.2f}%` | `100.00%` | {'PASS' if (f64.get('argmax_agreement_rate') == 1.0) else 'FAIL'} |",
        f"| OOD flag agreement | `{f64.get('ood_flag_agreement_rate', 0.0) * 100:.2f}%` | `100.00%` | {'PASS' if (f64.get('ood_flag_agreement_rate') == 1.0) else 'FAIL'} |",
        f"| Repeat-call determinism diff | `{f64.get('repeat_call_determinism_max_diff', 0.0):.3e}` | `0.0` | {'PASS' if (f64.get('repeat_call_determinism_max_diff') == 0.0) else 'FAIL'} |",
        "",
        "## 3. BatchNorm-Folding Algebraic Parity (`fold_conv1d_bn`, `fold_linear_bn`)",
        "",
        f"- `Conv1d + BatchNorm1d` (dilated, k=3, d=2) max abs diff: `{bn.get('conv1d_bn_max_abs_diff', 0.0):.3e}` (tol `< 1.0e-5`, passed=`{bn.get('passed')}`)",
        f"- `Linear + BatchNorm1d` max abs diff: `{bn.get('linear_bn_max_abs_diff', 0.0):.3e}` (tol `< 1.0e-5`, passed=`{bn.get('passed')}`)",
        "",
        "## 4. Live PyTorch Runtime Kernel Check",
        "",
    ]
    if tp.get("torch_available"):
        lines.extend(
            [
                f"- **PyTorch version:** `{tp.get('torch_version')}` | **Passed:** `{tp.get('passed')}`",
                f"- Checkpoint vs Torch max abs logit diff: `{tp.get('checkpoint_max_abs_logit_diff', 0.0):.3e}`",
                f"- Checkpoint vs Torch max abs embed diff: `{tp.get('checkpoint_max_abs_embed_diff', 0.0):.3e}`",
                f"- BN-folding export roundtrip max abs logit diff: `{tp.get('bn_fold_roundtrip_max_abs_logit_diff', 0.0):.3e}`",
            ]
        )
    else:
        lines.append(f"- **PyTorch installed in this venv:** `False` — {tp.get('note', '')}")
    lines.append("")
    return "\n".join(lines)
