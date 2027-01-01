"""Exact Round 2 shortcut defences and strict by-name sensor selection.

Copied verbatim from ``origin/ws-d/colab-gpu-runner`` (commit ``75d1214d``),
``scripts/run_colab_round2_verified.py``, so live inference and offline Round 2
training/evaluation share bit-identical preprocessing (parity <= 1e-5).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def resolve_index_middle_strict(finger_names: Sequence[str], n_f: int, ctx: str = "") -> List[int]:
    """Strictly resolve ``['Index-Tip', 'Middle-Tip']`` indices by name (never positional fallback)."""
    if not finger_names or len(finger_names) != n_f:
        raise ValueError(f"STRICT BY-NAME FAIL: finger_names={finger_names!r} vs n_f={n_f} ({ctx})")
    name_to_idx = {str(n).strip(): i for i, n in enumerate(finger_names)}
    if "Index-Tip" not in name_to_idx or "Middle-Tip" not in name_to_idx:
        raise ValueError(f"STRICT BY-NAME FAIL: missing Index-Tip/Middle-Tip in {list(finger_names)!r} ({ctx})")
    return [name_to_idx["Index-Tip"], name_to_idx["Middle-Tip"]]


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
    _ = first3_idx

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
