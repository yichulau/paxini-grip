"""Re-Runnable Specimen- & Batch-Grouped Evaluation Framework (WS-D Sections 10 & 11).

Provides rigorous, leak-free, cluster-grouped evaluation for Paxini GEN4 tactile bread QA models:

1. **WS-B Split Loading & Hard Holdout Lockout**:
   - Verifies SHA-256 of ``partition_6class_conservative_f5e872b4.json``
     (``2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282``) and loads
     ``partition_4class_strict_batch_disjoint_f5e872b4.json``.
   - Hard lockout assertion (`HoldoutLeakageError`) guaranteeing ALL 440
     ``untouched_final_holdout`` raw tactile SHA-256s can NEVER enter training,
     calibration, or evaluation.
2. **Cluster / Specimen Grouping & 95% Cluster Bootstrap CIs**:
   - Groups repeated pinches and derivative views (4F, Sim-2F Index-Tip + Middle-Tip strictly
     by name) under a single cluster key:
       * ``(batch_id, calibration_id)`` for historical data where ``physical_specimen_id``
         auto-increments per pinch (explicitly flagging historical per-pinch IDs as
         non-independent).
       * ``(batch_id, physical_specimen_id)`` for prospective/post-PR#25 data with real
         multi-pinch specimen IDs.
   - Reports BOTH episode-level AND cluster-level (majority vote & mean-probability
     aggregation) metrics with deterministic 95% cluster bootstrap CIs
     (``n_resamples=1000``, ``seed=42`` — NEVER naive episode-level IID bootstrap).
3. **Automatic Prospective Evaluation Group Reservation (Jan 1-3, 2027)**:
   - ``reserve_prospective_batches`` automatically assigns any episode with
     ``recorded_utc >= 2027-01-01T00:00:00Z`` OR an unseen ``batch_id`` absent from the
     locked historical ``f5e872b4`` split manifest to ``prospective_eval_jan1_3``
     (never to ``train``), grouped by
     ``(batch_id, bakery, operator, device_mode[4F|native_2F])``, and emits
     ``prospective_reservation_rule.json``.
4. **Models Evaluated (4F + Simulated-2F Index+Middle by name + Strict 4-Class Batch-Disjoint)**:
   - Existing TacNetV2 checkpoints (overlap-flagged): ``Frozen_Gen5``, ``B_prime_finetune``,
     ``C_prime_finetune``, ``E_prime_finetune`` (with explicit 358/475 pre-cutoff overlap
     vs. 117 strictly unseen post-cutoff breakdown).
   - Zero-overlap Classical Flat-6 baselines on masked physics features
     (``x_phys[21..24]`` excluded: ``rise_time_s``, ``duration_s``, ``rise_to_dur_ratio``,
     ``active_finger_count``): ``Classical_LogReg_Flat6``, ``Classical_HGBDT_Flat6``.
   - Zero-overlap Hierarchical Two-Stage classifiers on masked physics features:
     ``Hierarchical_LogReg``, ``Hierarchical_HGBDT`` (Stage 1: 3-SKU product; Stage 2:
     3 within-product Fresh-vs-Stale classifiers; ``P(sku, fresh) = P(sku) * P(fresh|sku)``).
   - Classical & hierarchical models trained strictly on ``train`` using BOTH raw and
     shortcut-defended masked physics features.
5. **YC Section 11 Target Scorecard & Honest Demo-Scope Recommendation**:
   - Compares every model against Product >= 90%, Freshness >= 80%, Six-Class >= 80%,
     Non-Bread Rejection >= 90%, Bread Retention >= 85% (both unconditional and
     accepted-only with coverage), strictly separating ``native_2F`` (``UNMEASURED (n=0)``
     historically) from ``simulated_2F_index_middle``, and explicitly marking single-group
     ``unseen_bakery`` / ``unseen_operator`` as ``UNMEASURED (single_group)``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)
import zipfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .blind_classifier import (
    PHYS_FEATURE_DIM,
    PHYS_FEATURE_NAMES,
    extract_episode_tensors,
)
from .tacnet_v2 import (
    DEFAULT_BAKERY_JOINT_CLASSES,
    EXTRA_PHYS_DIM,
    V2_PHYS_DIM,
    TacNetV2,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------

EXPECTED_P6_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
HF_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"
REV_SHORT = HF_REVISION[:8]

DEFAULT_P6_SPLIT_PATH = Path(
    "reports/ws_d/round2_verified/splits/partition_6class_conservative_f5e872b4.json"
)
DEFAULT_P4_SPLIT_PATH = Path(
    "reports/ws_d/round2_verified/splits/partition_4class_strict_batch_disjoint_f5e872b4.json"
)

DEFAULT_MODEL_PATHS: Dict[str, Path] = {
    "Frozen_Gen5": Path("models/bakery_tacnet_v2.npz"),
    "B_prime_finetune": Path(
        "models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz"
    ),
    "C_prime_finetune": Path(
        "models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4.npz"
    ),
    "E_prime_finetune": Path(
        "models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz"
    ),
}

CLASSES_6: Tuple[str, ...] = tuple(DEFAULT_BAKERY_JOINT_CLASSES)
SKU_NAMES: Tuple[str, ...] = ("croissant", "soft_bun", "white_sandwich_bread")
FRESHNESS_LABELS: Tuple[str, ...] = ("verified_fresh", "verified_stale")

CLASSES_4: Tuple[str, ...] = (
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "white_sandwich_bread|verified_stale",
)
CLASSES_4_INDICES_IN_6: Tuple[int, ...] = tuple(CLASSES_6.index(c) for c in CLASSES_4)

# Collector / timing / layout shortcut features masked out for classical & hierarchical baselines
MASKED_PHYS_INDICES: Tuple[int, ...] = (21, 22, 23, 24)
MASKED_PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    "rise_time_s",
    "duration_s",
    "rise_to_dur_ratio",
    "active_finger_count",
)
assert tuple(PHYS_FEATURE_NAMES[i] for i in MASKED_PHYS_INDICES) == MASKED_PHYS_FEATURE_NAMES

DEFAULT_PROSPECTIVE_CUTOFF_UTC = "2027-01-01T00:00:00Z"
PROSPECTIVE_SPLIT_NAME = "prospective_eval_jan1_3"
PROSPECTIVE_RULE_SCHEMA = "paxini_prospective_reservation_rule_v1"

CONFIDENCE_THRESHOLDS: Tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90)
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 42

# YC Section 11 Performance Targets
SECTION_11_TARGETS: Dict[str, float] = {
    "product_acc": 0.90,
    "freshness_acc": 0.80,
    "six_class_acc": 0.80,
    "non_bread_rejection": 0.90,
    "bread_retention": 0.85,
}

# Known historical auto-incrementing specimen suffix pattern (e.g. ...-R1-S0001)
_HISTORICAL_PER_PINCH_SPEC_RE = re.compile(r"-S\d{4,}$")


class HoldoutLeakageError(RuntimeError):
    """Raised whenever any untouched_final_holdout SHA-256 attempts to enter train or eval."""


# ---------------------------------------------------------------------------
# Basic Helpers (Hashing, Timestamps, Strict Finger Selection, Shortcut Defences)
# ---------------------------------------------------------------------------


def file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_sha(sha: Any) -> str:
    return str(sha or "").strip().lower()


def parse_utc_timestamp(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware UTC datetime."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_episode_utc_str(record: Mapping[str, Any]) -> str:
    """Return the canonical UTC timestamp string from an episode record."""
    for key in ("recorded_utc", "recorded_at_utc", "timestamp", "utc"):
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def resolve_index_middle_strict(
    finger_names: Sequence[str],
    n_f: int,
    ctx: str = "",
) -> List[int]:
    """Resolve ``[Index-Tip, Middle-Tip]`` indices strictly by name (never positional [0, 1])."""
    if not finger_names or len(finger_names) != n_f:
        raise ValueError(
            f"STRICT BY-NAME FAIL: finger_names={list(finger_names)!r} vs n_f={n_f} ({ctx})"
        )
    name_to_idx = {str(n).strip(): i for i, n in enumerate(finger_names)}
    if "Index-Tip" not in name_to_idx or "Middle-Tip" not in name_to_idx:
        raise ValueError(
            f"STRICT BY-NAME FAIL: missing Index-Tip/Middle-Tip in {list(finger_names)!r} ({ctx})"
        )
    return [name_to_idx["Index-Tip"], name_to_idx["Middle-Tip"]]


def apply_shortcut_defences(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mandatory Round 2 shortcut defences:
      1. Per-episode resting calibration-baseline subtraction (lowest-Fz resting frames).
      2. Contact-free / resting frame zeroing & trimming strictly to the active contact window.
    """
    ts_a = np.nan_to_num(np.asarray(ts, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tax_a = np.nan_to_num(np.asarray(tax, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wr_a = np.nan_to_num(np.asarray(wr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    t_len = int(tax_a.shape[0])
    fz_per_frame = np.maximum(wr_a[:, :, 2], 0.0).sum(axis=1)
    k_rest = max(3, min(8, t_len // 10))
    rest_idx = np.argsort(fz_per_frame)[:k_rest]

    tax_base = np.median(tax_a[rest_idx], axis=0)
    wr_base = np.median(wr_a[rest_idx], axis=0)

    tax_def = tax_a - tax_base[None, :, :, :]
    wr_def = wr_a - wr_base[None, :, :]
    tax_def[:, :, :, 2] = np.maximum(tax_def[:, :, :, 2], 0.0)
    wr_def[:, :, 2] = np.maximum(wr_def[:, :, 2], 0.0)
    tax_def[np.abs(tax_def) < 1e-3] = 0.0
    wr_def[np.abs(wr_def) < 1e-3] = 0.0

    fz_def_tot = wr_def[:, :, 2].sum(axis=1)
    peak_def = float(np.max(fz_def_tot)) if fz_def_tot.size else 0.0
    contact_thr = max(0.08 * peak_def, 0.05) if peak_def > 0.05 else 0.05
    in_contact = fz_def_tot >= contact_thr
    in_contact[rest_idx] = False

    tax_def_zeroed = tax_def.copy()
    wr_def_zeroed = wr_def.copy()
    tax_def_zeroed[~in_contact] = 0.0
    wr_def_zeroed[~in_contact] = 0.0

    hit = np.flatnonzero(in_contact)
    if hit.size >= 4:
        c0, c1 = int(hit[0]), int(hit[-1]) + 1
    else:
        c0, c1 = 0, t_len

    ts_c = ts_a[c0:c1] - ts_a[c0]
    tax_c = tax_def_zeroed[c0:c1].astype(np.float32)
    wr_c = wr_def_zeroed[c0:c1].astype(np.float32)
    return ts_c, tax_c, wr_c


def extract_v2_feature_tuple(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    *,
    finger_names: Sequence[str],
    defended: bool = True,
    met: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(x_phys_40, x_seq_6x64, x_spatial_10x85)`` for one episode view."""
    if defended:
        ts_u, tax_u, wr_u = apply_shortcut_defences(ts, tax, wr)
        met_u = None
    else:
        ts_u = np.asarray(ts, dtype=np.float64)
        tax_u = np.asarray(tax, dtype=np.float32)
        wr_u = np.asarray(wr, dtype=np.float32)
        met_u = met
    ep = extract_episode_tensors(
        ts_u,
        tax_u,
        wr_u,
        met_u,
        finger_names=list(finger_names),
    )
    xp40 = np.concatenate(
        [
            np.asarray(ep.x_phys, dtype=np.float32).reshape(PHYS_FEATURE_DIM),
            np.asarray(ep.x_extra_phys, dtype=np.float32).reshape(EXTRA_PHYS_DIM),
        ],
        axis=0,
    ).astype(np.float32)
    return xp40, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)


def get_unmasked_phys_indices(dim: int = V2_PHYS_DIM) -> List[int]:
    """Return physics feature column indices with ``x_phys[21..24]`` strictly excluded."""
    if dim < PHYS_FEATURE_DIM:
        raise ValueError(f"Expected physics dim >= {PHYS_FEATURE_DIM}, got {dim}")
    masked = set(MASKED_PHYS_INDICES)
    return [i for i in range(dim) if i not in masked]


def mask_physics_features(X_phys: np.ndarray) -> np.ndarray:
    """Drop collector/timing/layout shortcut columns ``x_phys[21..24]`` from ``(N, D)`` or ``(D,)``."""
    arr = np.nan_to_num(np.asarray(X_phys, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        keep = get_unmasked_phys_indices(arr.shape[0])
        return arr[keep]
    if arr.ndim == 2:
        keep = get_unmasked_phys_indices(arr.shape[1])
        return arr[:, keep]
    raise ValueError(f"Expected 1D or 2D array for X_phys, got shape {arr.shape}")


# ---------------------------------------------------------------------------
# 1. WS-B Split Loading & Hard Holdout Lockout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WsbSplitBundle:
    """Verified WS-B partition bundle with immutable holdout lockout set."""

    p6_path: Path
    p4_path: Path
    p6_sha256: str
    p4_sha256: str
    p6_train: List[Dict[str, Any]]
    p6_val: List[Dict[str, Any]]
    p4_train: List[Dict[str, Any]]
    p4_val: List[Dict[str, Any]]
    forbidden_holdout_shas: frozenset[str]
    historical_manifest_shas: frozenset[str]
    historical_batch_ids: frozenset[str]
    p6_raw_meta: Dict[str, Any] = field(default_factory=dict)


def assert_no_holdout_leakage(
    candidate_shas: Iterable[Any],
    forbidden_holdout_shas: AbstractSet[str],
    context: str = "",
) -> None:
    """Hard assertion: raise ``HoldoutLeakageError`` if ANY holdout SHA enters train or eval."""
    if not forbidden_holdout_shas:
        return
    norm_forbidden = {normalize_sha(s) for s in forbidden_holdout_shas if normalize_sha(s)}
    norm_cand = {normalize_sha(s) for s in candidate_shas if normalize_sha(s)}
    overlap = sorted(norm_cand & norm_forbidden)
    if overlap:
        sample = overlap[:5]
        ctx_msg = f" in {context}" if context else ""
        raise HoldoutLeakageError(
            f"HOLDOUT LOCKOUT VIOLATION{ctx_msg}: {len(overlap)} untouched_final_holdout "
            f"SHA-256(s) detected (NEVER train or score on holdout!). Sample: {sample}"
        )


def load_ws_b_splits(
    p6_path: Path | str = DEFAULT_P6_SPLIT_PATH,
    p4_path: Path | str = DEFAULT_P4_SPLIT_PATH,
    *,
    expected_p6_sha256: Optional[str] = EXPECTED_P6_SHA256,
) -> WsbSplitBundle:
    """Load and SHA-256-verify the locked WS-B split manifests and holdout lockout set."""
    p6_p = Path(p6_path)
    p4_p = Path(p4_path)
    if not p6_p.exists():
        raise FileNotFoundError(f"WS-B 6-class split manifest not found: {p6_p}")
    if not p4_p.exists():
        raise FileNotFoundError(f"WS-B 4-class split manifest not found: {p4_p}")

    p6_sha = file_sha256(p6_p)
    p4_sha = file_sha256(p4_p)
    if expected_p6_sha256 is not None and p6_sha != expected_p6_sha256:
        raise ValueError(
            f"WS-B P6 split SHA-256 mismatch: got {p6_sha}, expected {expected_p6_sha256}"
        )

    p6 = json.loads(p6_p.read_text(encoding="utf-8"))
    p4 = json.loads(p4_p.read_text(encoding="utf-8"))

    p6_splits = p6.get("splits", {})
    p4_splits = p4.get("splits", {})

    holdout_rows = list(p6_splits.get("untouched_final_holdout", [])) + list(
        p4_splits.get("untouched_final_holdout", [])
    )
    forbidden_holdout = frozenset(
        normalize_sha(r.get("raw_tactile_sha256"))
        for r in holdout_rows
        if normalize_sha(r.get("raw_tactile_sha256"))
    )

    p6_train = list(p6_splits.get("train", []))
    p6_val = list(p6_splits.get("independent_val", []))
    p4_train = list(p4_splits.get("train", []))
    p4_val = list(p4_splits.get("independent_val", []))

    # Hard lockout checks on all active partitions immediately upon load
    assert_no_holdout_leakage(
        (r.get("raw_tactile_sha256") for r in p6_train), forbidden_holdout, context="p6.train"
    )
    assert_no_holdout_leakage(
        (r.get("raw_tactile_sha256") for r in p6_val),
        forbidden_holdout,
        context="p6.independent_val",
    )
    assert_no_holdout_leakage(
        (r.get("raw_tactile_sha256") for r in p4_train), forbidden_holdout, context="p4.train"
    )
    assert_no_holdout_leakage(
        (r.get("raw_tactile_sha256") for r in p4_val),
        forbidden_holdout,
        context="p4.independent_val",
    )

    # All historical SHAs and batch_ids across every bucket of the locked manifest
    all_hist_shas: Set[str] = set()
    all_hist_batches: Set[str] = set()
    for bucket_rows in p6_splits.values():
        if not isinstance(bucket_rows, list):
            continue
        for r in bucket_rows:
            if not isinstance(r, dict):
                continue
            sha = normalize_sha(r.get("raw_tactile_sha256"))
            if sha:
                all_hist_shas.add(sha)
            bid = str(r.get("batch_id") or "").strip()
            if bid:
                all_hist_batches.add(bid)

    return WsbSplitBundle(
        p6_path=p6_p,
        p4_path=p4_p,
        p6_sha256=p6_sha,
        p4_sha256=p4_sha,
        p6_train=p6_train,
        p6_val=p6_val,
        p4_train=p4_train,
        p4_val=p4_val,
        forbidden_holdout_shas=forbidden_holdout,
        historical_manifest_shas=frozenset(all_hist_shas),
        historical_batch_ids=frozenset(all_hist_batches),
        p6_raw_meta={
            "schema": p6.get("schema"),
            "manifest_name": p6.get("manifest_name"),
            "hf_revision": p6.get("hf_revision"),
            "summary_counts": p6.get("summary_counts", {}),
        },
    )


# ---------------------------------------------------------------------------
# 2. Cluster / Specimen Grouping (Historical vs Prospective)
# ---------------------------------------------------------------------------


def assign_cluster_keys(
    records: Sequence[Mapping[str, Any]],
    *,
    prospective_cutoff_utc: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC,
) -> Dict[str, Any]:
    """Assign cluster keys to episodes, keeping repeated pinches and derivative views atomic.

    Grouping rule:
      - Historical data where ``physical_specimen_id`` auto-increments per pinch
        (e.g. ``...-S0001``, ``...-S0002`` with <=1 pinch per specimen ID, or recorded
        before ``prospective_cutoff_utc`` without multi-pinch specimen tracking):
        cluster key = ``(batch_id, calibration_id)``, and explicitly flagged as
        ``historical_per_pinch_specimen_id_non_independent = True``.
      - Prospective / post-PR#25 data where real multi-pinch specimen IDs exist:
        cluster key = ``(batch_id, physical_specimen_id)``.
    """
    cutoff_dt = parse_utc_timestamp(prospective_cutoff_utc)

    # First pass: inspect per-batch specimen cardinality & timestamp profile
    batch_spec_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    batch_has_post_cutoff: Dict[str, bool] = defaultdict(bool)
    batch_explicit_multi_pinch: Dict[str, bool] = defaultdict(bool)

    for rec in records:
        bid = str(rec.get("batch_id") or "UNKNOWN_BATCH").strip()
        sid = str(rec.get("physical_specimen_id") or "").strip()
        if sid:
            batch_spec_counts[bid][sid] += 1
        dt = parse_utc_timestamp(extract_episode_utc_str(rec))
        if dt is not None and cutoff_dt is not None and dt >= cutoff_dt:
            batch_has_post_cutoff[bid] = True
        if str(rec.get("specimen_tracking_mode") or "").strip().lower() in (
            "multi_pinch",
            "physical_specimen",
            "post_pr25",
        ):
            batch_explicit_multi_pinch[bid] = True

    batch_uses_specimen_key: Dict[str, bool] = {}
    batch_flags: Dict[str, Dict[str, Any]] = {}
    for bid, spec_ctr in batch_spec_counts.items():
        n_eps = sum(spec_ctr.values())
        n_unique_specs = len(spec_ctr)
        singleton_frac = (
            sum(1 for c in spec_ctr.values() if c == 1) / max(n_unique_specs, 1)
        )
        all_auto_suffix = bool(spec_ctr) and all(
            bool(_HISTORICAL_PER_PINCH_SPEC_RE.search(s)) for s in spec_ctr
        )
        has_real_multi_pinch = any(c >= 2 for c in spec_ctr.values()) and singleton_frac < 0.85

        if batch_explicit_multi_pinch[bid]:
            use_spec = True
            reason = "explicit_multi_pinch_specimen_id"
        elif batch_has_post_cutoff[bid] and not all_auto_suffix:
            use_spec = True
            reason = "prospective_post_cutoff_specimen_id"
        elif has_real_multi_pinch and not all_auto_suffix:
            use_spec = True
            reason = "observed_multi_pinch_specimen_id"
        else:
            use_spec = False
            reason = "historical_auto_increment_per_pinch_id_non_independent"

        batch_uses_specimen_key[bid] = use_spec
        batch_flags[bid] = {
            "n_episodes": int(n_eps),
            "n_unique_physical_specimen_ids": int(n_unique_specs),
            "singleton_specimen_frac": round(float(singleton_frac), 4),
            "grouping_basis": "batch_specimen" if use_spec else "batch_calibration",
            "historical_per_pinch_id_flagged_non_independent": not use_spec,
            "reason": reason,
        }

    cluster_keys: List[str] = []
    cluster_tuples: List[Tuple[str, str]] = []
    grouping_basis_counts: Counter[str] = Counter()
    flagged_non_independent_n = 0

    for rec in records:
        bid = str(rec.get("batch_id") or "UNKNOWN_BATCH").strip()
        sid = str(rec.get("physical_specimen_id") or "").strip()
        cal = str(rec.get("calibration_id") or rec.get("calibration_version") or "UNKNOWN_CAL").strip()
        use_spec = bool(batch_uses_specimen_key.get(bid, False)) and bool(sid)
        if use_spec:
            tup = (bid, sid)
            key = f"spec::{bid}::{sid}"
            grouping_basis_counts["batch_specimen"] += 1
        else:
            tup = (bid, cal)
            key = f"cal::{bid}::{cal}"
            grouping_basis_counts["batch_calibration"] += 1
            flagged_non_independent_n += 1
        cluster_tuples.append(tup)
        cluster_keys.append(key)

    n_unique_clusters = len(set(cluster_keys))
    historical_flagged = flagged_non_independent_n > 0
    warning = (
        f"HISTORICAL PER-PINCH SPECIMEN IDs FLAGGED AS NON-INDEPENDENT: "
        f"{flagged_non_independent_n}/{len(records)} episodes use auto-incrementing per-pinch "
        f"physical_specimen_id values and are grouped by (batch_id, calibration_id) "
        f"({n_unique_clusters} clusters) rather than treating each pinch as an independent specimen."
        if historical_flagged
        else None
    )
    return {
        "cluster_keys": cluster_keys,
        "cluster_tuples": cluster_tuples,
        "n_episodes": len(records),
        "n_clusters": n_unique_clusters,
        "grouping_basis_counts": dict(grouping_basis_counts),
        "historical_non_independent_specimen_ids_flagged": historical_flagged,
        "historical_non_independent_episode_count": int(flagged_non_independent_n),
        "warning": warning,
        "per_batch_grouping": batch_flags,
    }


# ---------------------------------------------------------------------------
# 3. Automatic Prospective Evaluation Group Reservation (Jan 1-3, 2027)
# ---------------------------------------------------------------------------


def infer_device_mode(record: Mapping[str, Any]) -> str:
    """Infer ``4F`` vs ``native_2F`` (or ``{k}F``) strictly from episode metadata."""
    explicit = str(record.get("device_mode") or "").strip()
    if explicit in ("4F", "native_2F"):
        return explicit

    glove_cfg = str(record.get("glove_configuration") or "").strip().lower()
    if "native_2f" in glove_cfg or glove_cfg in ("2f", "2_finger", "two_finger"):
        return "native_2F"
    if "4f" in glove_cfg or glove_cfg in ("4_finger", "four_finger"):
        return "4F"

    n_f = record.get("n_fingers")
    if isinstance(n_f, (int, np.integer)) and not isinstance(n_f, bool):
        if int(n_f) == 2:
            return "native_2F"
        if int(n_f) == 4:
            return "4F"
        return f"{int(n_f)}F"

    fnames = record.get("finger_names")
    if isinstance(fnames, (list, tuple)) and len(fnames) > 0:
        if len(fnames) == 2:
            return "native_2F"
        if len(fnames) == 4:
            return "4F"
        return f"{len(fnames)}F"

    return "UNKNOWN_MODE"


def _extract_bakery(record: Mapping[str, Any]) -> str:
    for key in ("bakery", "bakery_id", "bakery_name", "site_id", "location_id"):
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "UNKNOWN_BAKERY"


def _extract_operator(record: Mapping[str, Any]) -> str:
    for key in ("operator", "operator_id", "collector_id", "worker_id"):
        val = record.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "UNKNOWN_OPERATOR"


def _load_default_historical_batch_ids() -> frozenset[str]:
    if not DEFAULT_P6_SPLIT_PATH.exists():
        return frozenset()
    try:
        p6 = json.loads(DEFAULT_P6_SPLIT_PATH.read_text(encoding="utf-8"))
        batches: Set[str] = set()
        for rows in p6.get("splits", {}).values():
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict):
                        bid = str(r.get("batch_id") or "").strip()
                        if bid:
                            batches.add(bid)
        return frozenset(batches)
    except Exception:
        return frozenset()


def reserve_prospective_batches(
    episodes: Sequence[Mapping[str, Any]],
    historical_manifest_shas: AbstractSet[str],
    cutoff_utc: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    *,
    historical_batch_ids: Optional[AbstractSet[str]] = None,
    forbidden_holdout_shas: Optional[AbstractSet[str]] = None,
) -> Dict[str, Any]:
    """Automatically reserve Jan 1-3, 2027 and unseen-batch episodes as untouched prospective eval.

    Rule:
      Any episode whose ``recorded_utc >= cutoff_utc`` (default ``2027-01-01T00:00:00Z``)
      OR whose ``batch_id`` is absent from the locked historical ``f5e872b4`` split manifest
      is AUTOMATICALLY assigned to ``prospective_eval_jan1_3`` (NEVER to ``train``),
      grouped by ``(batch_id, bakery, operator, device_mode[4F|native_2F])``.
    """
    cutoff_dt = parse_utc_timestamp(cutoff_utc)
    if cutoff_dt is None:
        raise ValueError(f"Invalid cutoff_utc ISO-8601 timestamp: {cutoff_utc!r}")

    hist_shas = frozenset(normalize_sha(s) for s in historical_manifest_shas if normalize_sha(s))

    if forbidden_holdout_shas:
        assert_no_holdout_leakage(
            (ep.get("raw_tactile_sha256") for ep in episodes),
            forbidden_holdout_shas,
            context="reserve_prospective_batches",
        )

    if historical_batch_ids is not None:
        known_hist_batches = frozenset(str(b).strip() for b in historical_batch_ids if str(b).strip())
    else:
        inferred_from_eps = {
            str(ep.get("batch_id") or "").strip()
            for ep in episodes
            if normalize_sha(ep.get("raw_tactile_sha256")) in hist_shas
            and str(ep.get("batch_id") or "").strip()
        }
        known_hist_batches = frozenset(inferred_from_eps | set(_load_default_historical_batch_ids()))

    assignments: List[Dict[str, Any]] = []
    prospective_groups: Dict[str, Dict[str, Any]] = {}
    prospective_shas: List[str] = []
    historical_shas: List[str] = []

    for idx, ep in enumerate(episodes):
        sha = normalize_sha(ep.get("raw_tactile_sha256"))
        ep_id = str(ep.get("episode_id") or f"ep_{idx:04d}")
        batch_id = str(ep.get("batch_id") or "UNKNOWN_BATCH").strip()
        bakery = _extract_bakery(ep)
        operator = _extract_operator(ep)
        device_mode = infer_device_mode(ep)
        utc_str = extract_episode_utc_str(ep)
        ep_dt = parse_utc_timestamp(utc_str)

        reasons: List[str] = []
        if ep_dt is not None and ep_dt >= cutoff_dt:
            reasons.append("recorded_utc_gte_cutoff")
        if not batch_id or batch_id == "UNKNOWN_BATCH" or batch_id not in known_hist_batches:
            reasons.append("batch_id_absent_from_historical_manifest")

        if reasons:
            assigned_split = PROSPECTIVE_SPLIT_NAME
            prospective_shas.append(sha)
        else:
            assigned_split = "historical_locked"
            historical_shas.append(sha)

        group_tuple = (batch_id, bakery, operator, device_mode)
        group_key = f"{batch_id}|{bakery}|{operator}|{device_mode}"

        rec_out = {
            "episode_id": ep_id,
            "raw_tactile_sha256": sha,
            "batch_id": batch_id,
            "bakery": bakery,
            "operator": operator,
            "device_mode": device_mode,
            "physical_specimen_id": str(ep.get("physical_specimen_id") or ""),
            "recorded_utc": utc_str,
            "assigned_split": assigned_split,
            "reasons": reasons,
            "group_key": group_key,
            "group_tuple": list(group_tuple),
        }
        assignments.append(rec_out)

        if assigned_split == PROSPECTIVE_SPLIT_NAME:
            grp = prospective_groups.get(group_key)
            if grp is None:
                grp = {
                    "group_key": group_key,
                    "batch_id": batch_id,
                    "bakery": bakery,
                    "operator": operator,
                    "device_mode": device_mode,
                    "assigned_split": PROSPECTIVE_SPLIT_NAME,
                    "train_eligible": False,
                    "n_episodes": 0,
                    "episode_shas": [],
                    "specimen_ids": [],
                    "reasons": set(),
                }
                prospective_groups[group_key] = grp
            grp["n_episodes"] += 1
            if sha:
                grp["episode_shas"].append(sha)
            sid = str(ep.get("physical_specimen_id") or "").strip()
            if sid:
                grp["specimen_ids"].append(sid)
            grp["reasons"].update(reasons)

    serialized_groups: Dict[str, Dict[str, Any]] = {}
    for gk in sorted(prospective_groups):
        g = prospective_groups[gk]
        serialized_groups[gk] = {
            "group_key": g["group_key"],
            "batch_id": g["batch_id"],
            "bakery": g["bakery"],
            "operator": g["operator"],
            "device_mode": g["device_mode"],
            "assigned_split": g["assigned_split"],
            "train_eligible": False,
            "n_episodes": int(g["n_episodes"]),
            "n_unique_specimens": len(set(g["specimen_ids"])),
            "reasons": sorted(g["reasons"]),
            "episode_shas": g["episode_shas"],
        }

    return {
        "schema": PROSPECTIVE_RULE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff_utc": cutoff_utc,
        "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
        "historical_manifest_revision": HF_REVISION,
        "historical_manifest_sha_count": len(hist_shas),
        "historical_known_batch_count": len(known_hist_batches),
        "rule_policy": (
            f"Any episode with recorded_utc >= {cutoff_utc} OR whose batch_id is absent from "
            f"the locked historical f5e872b4 split manifest is AUTOMATICALLY assigned to "
            f"{PROSPECTIVE_SPLIT_NAME} (never to train), grouped by "
            f"(batch_id, bakery, operator, device_mode[4F|native_2F])."
        ),
        "train_eligible_prospective_count": 0,
        "total_episodes_checked": len(episodes),
        "prospective_eval_jan1_3_count": len(prospective_shas),
        "historical_locked_count": len(historical_shas),
        "prospective_group_count": len(serialized_groups),
        "prospective_groups": serialized_groups,
        "assignments": assignments,
    }


def write_prospective_reservation_rule(
    rule: Mapping[str, Any],
    out_path: Path | str,
) -> Path:
    """Atomically write ``prospective_reservation_rule.json``."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(rule, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------------------
# 4. Classical & Hierarchical Two-Stage Models (Zero Gen 5 Overlap)
# ---------------------------------------------------------------------------


def _fit_mahalanobis_ood_params(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    *,
    percentile: float = 95.0,
    shrinkage: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit class centroids, shrunk inverse covariance, and train-percentile OOD threshold."""
    Z = np.asarray(Z_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    d = Z.shape[1]
    centroids = np.zeros((n_classes, d), dtype=np.float64)
    global_mean = Z.mean(axis=0) if len(Z) else np.zeros((d,), dtype=np.float64)
    residuals = []
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            mu = Z[mask].mean(axis=0)
            centroids[c] = mu
            residuals.append(Z[mask] - mu[None, :])
        else:
            centroids[c] = global_mean
    res_mat = np.concatenate(residuals, axis=0) if residuals else np.zeros((1, d), dtype=np.float64)
    cov = np.cov(res_mat, rowvar=False) if res_mat.shape[0] > 1 else np.eye(d, dtype=np.float64)
    cov = np.atleast_2d(cov).astype(np.float64)
    diag_cov = np.diag(np.diag(cov))
    cov_shrunk = (1.0 - shrinkage) * cov + shrinkage * diag_cov + 1e-3 * np.eye(d, dtype=np.float64)
    inv_cov = np.linalg.pinv(cov_shrunk)
    tr_dists = _mahalanobis_min_distances(Z, centroids, inv_cov)
    thr = float(np.percentile(tr_dists, percentile)) if tr_dists.size else 10.0
    return centroids, inv_cov, thr


def _mahalanobis_min_distances(
    Z: np.ndarray,
    centroids: np.ndarray,
    inv_cov: np.ndarray,
) -> np.ndarray:
    Z64 = np.asarray(Z, dtype=np.float64)
    if Z64.ndim == 1:
        Z64 = Z64[None, :]
    # (N, C, D)
    diffs = Z64[:, None, :] - centroids[None, :, :]
    proj = np.einsum("ncd,de->nce", diffs, inv_cov)
    d2 = np.maximum(np.sum(proj * diffs, axis=2), 0.0)
    return np.sqrt(np.min(d2, axis=1))


def _balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    y_a = np.asarray(y, dtype=np.int64)
    counts = Counter(y_a.tolist())
    n = len(y_a)
    k = max(len(counts), 1)
    return np.array([n / (k * counts[int(c)]) for c in y_a], dtype=np.float64)


def _expand_proba_to_classes(
    probs: np.ndarray,
    clf_classes: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Ensure probability columns align to ``0..n_classes-1`` even if a class was absent."""
    out = np.zeros((probs.shape[0], n_classes), dtype=np.float64)
    for j, c in enumerate(clf_classes):
        ci = int(c)
        if 0 <= ci < n_classes:
            out[:, ci] = probs[:, j]
    row_sums = out.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-12
    out[~zero_rows] /= row_sums[~zero_rows]
    if np.any(zero_rows):
        out[zero_rows] = 1.0 / n_classes
    return out


class MaskedPhysicsFlatClassifier:
    """Flat 6-class classical tactile classifier on masked physics features (x_phys[21..24] dropped)."""

    def __init__(
        self,
        model_kind: str = "logreg",
        *,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
        n_classes: int = 6,
    ):
        if model_kind not in ("logreg", "hgbdt"):
            raise ValueError(f"Unsupported model_kind={model_kind!r}; expected 'logreg' or 'hgbdt'")
        self.model_kind = model_kind
        self.seed = int(seed)
        self.n_classes = int(n_classes)
        self.ood_scaler = StandardScaler()
        self.ood_centroids_: Optional[np.ndarray] = None
        self.ood_inv_cov_: Optional[np.ndarray] = None
        self.ood_threshold_: float = 10.0
        self.clf_: Any = None

    def fit(self, X_phys: np.ndarray, y: np.ndarray) -> "MaskedPhysicsFlatClassifier":
        Xm = mask_physics_features(X_phys)
        y_a = np.asarray(y, dtype=np.int64)
        Z_ood = self.ood_scaler.fit_transform(Xm)
        self.ood_centroids_, self.ood_inv_cov_, self.ood_threshold_ = _fit_mahalanobis_ood_params(
            Z_ood, y_a, self.n_classes
        )
        if self.model_kind == "logreg":
            self.clf_ = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=self.seed,
                        ),
                    ),
                ]
            )
            self.clf_.fit(Xm, y_a)
        else:
            sw = _balanced_sample_weights(y_a)
            self.clf_ = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=4,
                learning_rate=0.05,
                min_samples_leaf=min(15, max(2, len(y_a) // 20)),
                l2_regularization=1.0,
                random_state=self.seed,
            )
            self.clf_.fit(Xm, y_a, sample_weight=sw)
        return self

    def predict_proba_and_ood(
        self, X_phys: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self.clf_ is None or self.ood_centroids_ is None or self.ood_inv_cov_ is None:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_and_ood")
        Xm = mask_physics_features(X_phys)
        raw_p = self.clf_.predict_proba(Xm)
        clf_classes = (
            self.clf_.named_steps["clf"].classes_
            if isinstance(self.clf_, Pipeline)
            else self.clf_.classes_
        )
        probs = _expand_proba_to_classes(raw_p, clf_classes, self.n_classes)
        Z_ood = self.ood_scaler.transform(Xm)
        dists = _mahalanobis_min_distances(Z_ood, self.ood_centroids_, self.ood_inv_cov_)
        is_ood = dists > self.ood_threshold_
        return probs, dists, is_ood, float(self.ood_threshold_)


class HierarchicalTwoStageClassifier:
    """Two-stage hierarchical tactile classifier on masked physics features (`x_phys[21..24]` dropped).

    Stage 1: 3-SKU product classifier -> ``P(sku)``
    Stage 2: 3 separate within-product Fresh-vs-Stale classifiers -> ``P(fresh | sku)``
    Combined joint probability:
        ``P(sku, fresh) = P(sku) * P(fresh | sku)``
        ``P(sku, stale) = P(sku) * (1 - P(fresh | sku))``
    Normalized so ``sum_c P(c) == 1.0`` for every sample.
    """

    def __init__(
        self,
        model_kind: str = "logreg",
        *,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
        class_names: Sequence[str] = CLASSES_6,
        sku_names: Sequence[str] = SKU_NAMES,
    ):
        if model_kind not in ("logreg", "hgbdt"):
            raise ValueError(f"Unsupported model_kind={model_kind!r}; expected 'logreg' or 'hgbdt'")
        self.model_kind = model_kind
        self.seed = int(seed)
        self.class_names = tuple(class_names)
        self.sku_names = tuple(sku_names)
        self.ood_scaler = StandardScaler()
        self.ood_centroids_: Optional[np.ndarray] = None
        self.ood_inv_cov_: Optional[np.ndarray] = None
        self.ood_threshold_: float = 10.0
        self.stage1_clf_: Any = None
        self.stage2_clfs_: Dict[str, Any] = {}
        self.stage2_constant_fresh_prob_: Dict[str, float] = {}

    def _make_estimator(self, n_samples: int, seed_offset: int = 0) -> Any:
        if self.model_kind == "logreg":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=self.seed + seed_offset,
                        ),
                    ),
                ]
            )
        return HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=min(15, max(2, n_samples // 20)),
            l2_regularization=1.0,
            random_state=self.seed + seed_offset,
        )

    def fit(self, X_phys: np.ndarray, y6: np.ndarray) -> "HierarchicalTwoStageClassifier":
        Xm = mask_physics_features(X_phys)
        y = np.asarray(y6, dtype=np.int64)
        n_classes = len(self.class_names)

        Z_ood = self.ood_scaler.fit_transform(Xm)
        self.ood_centroids_, self.ood_inv_cov_, self.ood_threshold_ = _fit_mahalanobis_ood_params(
            Z_ood, y, n_classes
        )

        # Stage 1: 3-SKU labels
        y_sku = np.array(
            [self.sku_names.index(self.class_names[int(c)].split("|", 1)[0]) for c in y],
            dtype=np.int64,
        )
        self.stage1_clf_ = self._make_estimator(len(y_sku), seed_offset=0)
        if self.model_kind == "hgbdt":
            self.stage1_clf_.fit(Xm, y_sku, sample_weight=_balanced_sample_weights(y_sku))
        else:
            self.stage1_clf_.fit(Xm, y_sku)

        # Stage 2: 3 separate within-SKU Fresh(1) vs Stale(0) binary classifiers
        self.stage2_clfs_ = {}
        self.stage2_constant_fresh_prob_ = {}
        for s_idx, sku in enumerate(self.sku_names):
            sku_mask = y_sku == s_idx
            Xm_s = Xm[sku_mask]
            y_fresh = np.array(
                [1 if self.class_names[int(c)].endswith("|verified_fresh") else 0 for c in y[sku_mask]],
                dtype=np.int64,
            )
            unique_vals = np.unique(y_fresh)
            if len(unique_vals) < 2:
                self.stage2_clfs_[sku] = None
                self.stage2_constant_fresh_prob_[sku] = float(unique_vals[0]) if unique_vals.size else 0.5
            else:
                clf2 = self._make_estimator(len(y_fresh), seed_offset=10 + s_idx)
                if self.model_kind == "hgbdt":
                    clf2.fit(Xm_s, y_fresh, sample_weight=_balanced_sample_weights(y_fresh))
                else:
                    clf2.fit(Xm_s, y_fresh)
                self.stage2_clfs_[sku] = clf2

        return self

    def predict_stage_probs(
        self, X_phys: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """Return ``(p_sku (N, 3), p_fresh_given_sku {sku: (N,)}, p_joint (N, 6))``."""
        if self.stage1_clf_ is None:
            raise RuntimeError("HierarchicalTwoStageClassifier must be fitted before prediction")
        Xm = mask_physics_features(X_phys)
        n = Xm.shape[0]
        n_skus = len(self.sku_names)

        raw_s1 = self.stage1_clf_.predict_proba(Xm)
        s1_classes = (
            self.stage1_clf_.named_steps["clf"].classes_
            if isinstance(self.stage1_clf_, Pipeline)
            else self.stage1_clf_.classes_
        )
        p_sku = _expand_proba_to_classes(raw_s1, s1_classes, n_skus)

        p_fresh_given_sku: Dict[str, np.ndarray] = {}
        for sku in self.sku_names:
            clf2 = self.stage2_clfs_.get(sku)
            if clf2 is None:
                p_fresh = np.full((n,), self.stage2_constant_fresh_prob_.get(sku, 0.5), dtype=np.float64)
            else:
                raw_s2 = clf2.predict_proba(Xm)
                s2_classes = (
                    clf2.named_steps["clf"].classes_
                    if isinstance(clf2, Pipeline)
                    else clf2.classes_
                )
                p2 = _expand_proba_to_classes(raw_s2, s2_classes, 2)
                p_fresh = np.clip(p2[:, 1], 0.0, 1.0)
            p_fresh_given_sku[sku] = p_fresh

        p_joint = np.zeros((n, len(self.class_names)), dtype=np.float64)
        for ci, cname in enumerate(self.class_names):
            sku, fr = cname.split("|", 1)
            si = self.sku_names.index(sku)
            if fr == "verified_fresh":
                p_joint[:, ci] = p_sku[:, si] * p_fresh_given_sku[sku]
            else:
                p_joint[:, ci] = p_sku[:, si] * (1.0 - p_fresh_given_sku[sku])

        # Exact probability normalization
        row_sums = p_joint.sum(axis=1, keepdims=True)
        valid = row_sums[:, 0] > 1e-12
        p_joint[valid] /= row_sums[valid]
        if np.any(~valid):
            p_joint[~valid] = 1.0 / len(self.class_names)

        return p_sku, p_fresh_given_sku, p_joint

    def predict_proba_and_ood(
        self, X_phys: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self.ood_centroids_ is None or self.ood_inv_cov_ is None:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_and_ood")
        Xm = mask_physics_features(X_phys)
        _, _, p_joint = self.predict_stage_probs(X_phys)
        Z_ood = self.ood_scaler.transform(Xm)
        dists = _mahalanobis_min_distances(Z_ood, self.ood_centroids_, self.ood_inv_cov_)
        is_ood = dists > self.ood_threshold_
        return p_joint, dists, is_ood, float(self.ood_threshold_)


def predict_tacnet_v2_batch(
    model: TacNetV2,
    Xp: np.ndarray,
    Xs: np.ndarray,
    Xsp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run pure-NumPy ``TacNetV2.forward`` over a batch of episodes."""
    n = len(Xp)
    n_cls = len(model.class_names)
    probs = np.zeros((n, n_cls), dtype=np.float64)
    dists = np.zeros((n,), dtype=np.float64)
    is_ood = np.zeros((n,), dtype=bool)
    thr = float(model.ood_threshold[0])
    for i in range(n):
        _, p, _, d, ood = model.forward(Xp[i], Xs[i], Xsp[i])
        probs[i] = np.asarray(p, dtype=np.float64)
        dists[i] = float(d)
        is_ood[i] = bool(ood)
    return probs, dists, is_ood, thr


# ---------------------------------------------------------------------------
# 5. Cluster-Level Aggregation & 95% Cluster Bootstrap CIs
# ---------------------------------------------------------------------------


def aggregate_cluster_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    cluster_ids: Sequence[str],
    *,
    is_ood: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Aggregate episode predictions to cluster/specimen level via majority vote AND mean probability."""
    y_a = np.asarray(y_true, dtype=np.int64)
    p_a = np.asarray(probs, dtype=np.float64)
    n_cls = p_a.shape[1]
    ood_a = np.asarray(is_ood, dtype=bool) if is_ood is not None else np.zeros((len(y_a),), dtype=bool)

    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        groups[str(cid)].append(idx)

    ordered_cids = sorted(groups.keys())
    c_true = np.zeros((len(ordered_cids),), dtype=np.int64)
    c_mean_probs = np.zeros((len(ordered_cids), n_cls), dtype=np.float64)
    c_maj_preds = np.zeros((len(ordered_cids),), dtype=np.int64)
    c_ood_flags = np.zeros((len(ordered_cids),), dtype=bool)
    c_sizes = np.zeros((len(ordered_cids),), dtype=np.int64)
    mixed_label_clusters = 0

    for gi, cid in enumerate(ordered_cids):
        idxs = groups[cid]
        c_sizes[gi] = len(idxs)
        yt = y_a[idxs]
        if len(set(yt.tolist())) > 1:
            mixed_label_clusters += 1
        # Deterministic true-label mode (lowest index tie-break)
        cnt_true = Counter(yt.tolist())
        c_true[gi] = min(cnt_true.keys(), key=lambda k: (-cnt_true[k], k))

        mean_p = p_a[idxs].mean(axis=0)
        s = float(mean_p.sum())
        if s > 1e-12:
            mean_p = mean_p / s
        c_mean_probs[gi] = mean_p

        # Majority vote with deterministic tie-break by mean probability
        ep_preds = np.argmax(p_a[idxs], axis=1)
        cnt_pred = Counter(ep_preds.tolist())
        max_votes = max(cnt_pred.values())
        tied = [cls for cls, v in cnt_pred.items() if v == max_votes]
        c_maj_preds[gi] = max(tied, key=lambda cls: (float(mean_p[cls]), -cls))

        c_ood_flags[gi] = bool(np.mean(ood_a[idxs]) > 0.5)

    return {
        "cluster_ids": ordered_cids,
        "y_true": c_true,
        "mean_probs": c_mean_probs,
        "mean_prob_preds": np.argmax(c_mean_probs, axis=1).astype(np.int64),
        "majority_vote_preds": c_maj_preds,
        "is_ood": c_ood_flags,
        "cluster_sizes": c_sizes,
        "n_clusters": len(ordered_cids),
        "mixed_label_clusters": int(mixed_label_clusters),
    }


def cluster_bootstrap_ci(
    cluster_ids: Sequence[str],
    metric_fn: Callable[[np.ndarray], Optional[float]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute a 95% cluster bootstrap CI by resampling unique clusters WITH replacement.

    NEVER uses naive episode-level IID resampling: every resample draws ``K`` clusters
    with replacement and evaluates ``metric_fn(selected_indices)`` on the concatenated
    episodes belonging to those sampled clusters.
    """
    n_obs = len(cluster_ids)
    if n_obs == 0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": 0,
            "n_clusters": 0,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }

    all_idx = np.arange(n_obs, dtype=np.int64)
    point = metric_fn(all_idx)

    groups: Dict[str, np.ndarray] = {}
    tmp_groups: Dict[str, List[int]] = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        tmp_groups[str(cid)].append(i)
    ordered_cids = sorted(tmp_groups.keys())
    for cid in ordered_cids:
        groups[cid] = np.array(tmp_groups[cid], dtype=np.int64)

    k_clusters = len(ordered_cids)
    if point is None:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": int(n_obs),
            "n_clusters": int(k_clusters),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }

    if k_clusters < 2:
        p_val = round(float(point), 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": int(n_obs),
            "n_clusters": int(k_clusters),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
            "single_cluster_ci_degenerate": True,
        }

    cluster_arrays = [groups[cid] for cid in ordered_cids]
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, k_clusters, size=(int(n_resamples), k_clusters))
    samples: List[float] = []
    for r in range(int(n_resamples)):
        sel = np.concatenate([cluster_arrays[c] for c in draws[r]])
        val = metric_fn(sel)
        if val is not None and math.isfinite(val):
            samples.append(float(val))

    if not samples:
        p_val = round(float(point), 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": int(n_obs),
            "n_clusters": int(k_clusters),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }

    lo = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": round(float(point), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_obs": int(n_obs),
        "n_clusters": int(k_clusters),
        "n_resamples": int(n_resamples),
        "n_valid_resamples": len(samples),
        "seed": int(seed),
        "bootstrap_unit": "cluster",
    }


def _build_cluster_bootstrap_weights(
    cluster_ids: Sequence[str],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Build deterministic cluster multiplicity matrix ``W (n_resamples, K)`` matching ``cluster_bootstrap_ci``."""
    tmp_groups: Dict[str, List[int]] = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        tmp_groups[str(cid)].append(i)
    ordered_cids = sorted(tmp_groups.keys())
    cluster_arrays = [np.array(tmp_groups[cid], dtype=np.int64) for cid in ordered_cids]
    k_clusters = len(cluster_arrays)
    if k_clusters < 2:
        return cluster_arrays, None
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, k_clusters, size=(int(n_resamples), k_clusters))
    W = np.zeros((int(n_resamples), k_clusters), dtype=np.float64)
    rows_idx = np.repeat(np.arange(int(n_resamples), dtype=np.int64), k_clusters)
    np.add.at(W, (rows_idx, draws.ravel()), 1.0)
    return cluster_arrays, W


def _cluster_bootstrap_ratio_fast(
    num_obs: np.ndarray,
    den_obs: np.ndarray,
    cluster_arrays: Sequence[np.ndarray],
    W: Optional[np.ndarray],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Exact vectorized cluster bootstrap CI for ratio/accuracy metrics (matches ``cluster_bootstrap_ci``)."""
    n_obs = int(len(num_obs))
    k_clusters = len(cluster_arrays)
    if n_obs == 0 or k_clusters == 0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": 0,
            "n_clusters": 0,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    total_den = float(np.sum(den_obs))
    if total_den <= 0.0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    point = float(np.sum(num_obs) / total_den)
    if k_clusters < 2 or W is None:
        p_val = round(point, 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
            "single_cluster_ci_degenerate": True,
        }
    c_num = np.array([float(np.sum(num_obs[idx])) for idx in cluster_arrays], dtype=np.float64)
    c_den = np.array([float(np.sum(den_obs[idx])) for idx in cluster_arrays], dtype=np.float64)
    b_num = W @ c_num
    b_den = W @ c_den
    valid = b_den > 0.0
    if not np.any(valid):
        p_val = round(point, 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    vals = b_num[valid] / b_den[valid]
    lo = float(np.percentile(vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_obs": n_obs,
        "n_clusters": k_clusters,
        "n_resamples": int(n_resamples),
        "n_valid_resamples": int(vals.size),
        "seed": int(seed),
        "bootstrap_unit": "cluster",
    }


def _cluster_bootstrap_macro_f1_fast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    cluster_arrays: Sequence[np.ndarray],
    W: Optional[np.ndarray],
    *,
    mask: Optional[np.ndarray] = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Exact vectorized cluster bootstrap CI for Macro-F1 (matches ``cluster_bootstrap_ci``)."""
    n_obs = int(len(y_true))
    k_clusters = len(cluster_arrays)
    if n_obs == 0 or k_clusters == 0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": 0,
            "n_clusters": 0,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    m = np.ones((n_obs,), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(m):
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }

    def _cm_to_macro_f1(cm_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # cm_batch: (B, C, C)
        tp = np.diagonal(cm_batch, axis1=1, axis2=2)  # (B, C)
        support = cm_batch.sum(axis=2)                # (B, C)
        pred_sum = cm_batch.sum(axis=1)               # (B, C)
        present = support > 0.0                       # (B, C)
        n_pres = present.sum(axis=1)                  # (B,)
        denom = support + pred_sum
        f1_per_cls = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
        f1_masked = np.where(present, f1_per_cls, 0.0)
        valid = n_pres > 0
        out = np.where(valid, f1_masked.sum(axis=1) / np.maximum(n_pres, 1), 0.0)
        return out, valid

    c_cms = np.zeros((k_clusters, n_classes * n_classes), dtype=np.float64)
    for ki, idx in enumerate(cluster_arrays):
        sub = idx[m[idx]]
        if sub.size:
            codes = y_true[sub] * n_classes + y_pred[sub]
            c_cms[ki] = np.bincount(codes, minlength=n_classes * n_classes)

    total_cm = c_cms.sum(axis=0).reshape(1, n_classes, n_classes)
    pt_arr, pt_valid = _cm_to_macro_f1(total_cm)
    if not pt_valid[0]:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    point = float(pt_arr[0])
    if k_clusters < 2 or W is None:
        p_val = round(point, 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
            "single_cluster_ci_degenerate": True,
        }
    b_cms = (W @ c_cms).reshape(int(n_resamples), n_classes, n_classes)
    b_f1, b_valid = _cm_to_macro_f1(b_cms)
    vals = b_f1[b_valid]
    if vals.size == 0:
        p_val = round(point, 4)
        return {
            "point": p_val,
            "ci_low": p_val,
            "ci_high": p_val,
            "n_obs": n_obs,
            "n_clusters": k_clusters,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "bootstrap_unit": "cluster",
        }
    lo = float(np.percentile(vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_obs": n_obs,
        "n_clusters": k_clusters,
        "n_resamples": int(n_resamples),
        "n_valid_resamples": int(vals.size),
        "seed": int(seed),
        "bootstrap_unit": "cluster",
    }


# ---------------------------------------------------------------------------
# 6. Comprehensive Metrics Suite (All with 95% Cluster Bootstrap CIs)
# ---------------------------------------------------------------------------


def _probs_to_sku_and_fresh(
    probs: np.ndarray,
    class_names: Sequence[str] = CLASSES_6,
    sku_names: Sequence[str] = SKU_NAMES,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Marginalize 6-class joint probabilities to 3-SKU, blind freshness, and known-SKU freshness."""
    n = probs.shape[0]
    p_sku = np.zeros((n, len(sku_names)), dtype=np.float64)
    p_fresh_blind = np.zeros((n,), dtype=np.float64)
    p_fresh_given_sku: Dict[str, np.ndarray] = {}

    sku_fresh_idx: Dict[str, List[int]] = defaultdict(list)
    sku_stale_idx: Dict[str, List[int]] = defaultdict(list)
    for ci, cname in enumerate(class_names):
        sku, fr = cname.split("|", 1)
        si = sku_names.index(sku)
        p_sku[:, si] += probs[:, ci]
        if fr == "verified_fresh":
            p_fresh_blind += probs[:, ci]
            sku_fresh_idx[sku].append(ci)
        else:
            sku_stale_idx[sku].append(ci)

    for sku in sku_names:
        pf = probs[:, sku_fresh_idx[sku]].sum(axis=1) if sku_fresh_idx[sku] else np.zeros((n,))
        ps = probs[:, sku_stale_idx[sku]].sum(axis=1) if sku_stale_idx[sku] else np.zeros((n,))
        denom = pf + ps
        cond = np.where(denom > 1e-12, pf / np.maximum(denom, 1e-12), 0.5)
        p_fresh_given_sku[sku] = cond

    return p_sku, p_fresh_blind, p_fresh_given_sku


def compute_grouped_metrics_report(
    y_true: np.ndarray,
    probs: np.ndarray,
    cluster_ids: Sequence[str],
    *,
    is_ood: Optional[np.ndarray] = None,
    class_names: Sequence[str] = CLASSES_6,
    sku_names: Sequence[str] = SKU_NAMES,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    empty_probs: Optional[np.ndarray] = None,
    empty_is_ood: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute episode-level + cluster-level metrics, per-SKU freshness, per-class recall,
    and coverage-vs-accuracy curve — ALL with deterministic 95% cluster bootstrap CIs.
    """
    y_a = np.asarray(y_true, dtype=np.int64)
    p_a = np.asarray(probs, dtype=np.float64)
    n_ep = len(y_a)
    n_cls = len(class_names)
    ood_a = np.asarray(is_ood, dtype=bool) if is_ood is not None else np.zeros((n_ep,), dtype=bool)
    preds = np.argmax(p_a, axis=1).astype(np.int64)
    max_conf = np.max(p_a, axis=1)

    # Derived SKU & freshness targets and predictions
    y_sku = np.array(
        [sku_names.index(class_names[int(c)].split("|", 1)[0]) for c in y_a], dtype=np.int64
    )
    y_fresh = np.array(
        [1 if class_names[int(c)].endswith("|verified_fresh") else 0 for c in y_a], dtype=np.int64
    )
    p_sku, p_fresh_blind, p_fresh_given_sku = _probs_to_sku_and_fresh(p_a, class_names, sku_names)
    pred_sku = np.argmax(p_sku, axis=1).astype(np.int64)
    pred_fresh_blind = (p_fresh_blind >= 0.5).astype(np.int64)
    pred_fresh_known = np.array(
        [1 if p_fresh_given_sku[sku_names[int(y_sku[i])]][i] >= 0.5 else 0 for i in range(n_ep)],
        dtype=np.int64,
    )

    ones_ep = np.ones((n_ep,), dtype=np.float64)
    ep_c_arrays, ep_W = _build_cluster_bootstrap_weights(
        cluster_ids, n_resamples=n_resamples, seed=seed
    )

    def _ep_acc(t: np.ndarray, pr: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if mask is None:
            num = (t == pr).astype(np.float64)
            den = ones_ep
        else:
            m = mask.astype(np.float64)
            num = ((t == pr) & mask).astype(np.float64)
            den = m
        return _cluster_bootstrap_ratio_fast(
            num, den, ep_c_arrays, ep_W, n_resamples=n_resamples, seed=seed
        )

    def _ep_f1(t: np.ndarray, pr: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        return _cluster_bootstrap_macro_f1_fast(
            t, pr, n_cls, ep_c_arrays, ep_W, mask=mask, n_resamples=n_resamples, seed=seed
        )

    # --- Episode-level metrics with 95% cluster bootstrap CIs ---
    ep_acc = _ep_acc(y_a, preds)
    ep_f1 = _ep_f1(y_a, preds)
    ep_prod = _ep_acc(y_sku, pred_sku)
    ep_fresh_blind = _ep_acc(y_fresh, pred_fresh_blind)
    ep_fresh_known = _ep_acc(y_fresh, pred_fresh_known)

    # Freshness accuracy WITHIN EACH product (Croissant, Soft Bun, White Sandwich Bread)
    within_sku_freshness: Dict[str, Any] = {}
    for s_idx, sku in enumerate(sku_names):
        mask = y_sku == s_idx
        sub_n = int(mask.sum())
        if sub_n == 0:
            within_sku_freshness[sku] = {
                "n_episodes": 0,
                "n_clusters": 0,
                "known_sku_freshness_acc": None,
                "known_sku_balanced_freshness_acc": None,
                "blind_freshness_acc": None,
                "note": "No episodes for this SKU in split",
            }
            continue
        sub_cids = [cluster_ids[i] for i in np.flatnonzero(mask)]
        sub_ca, sub_W = _build_cluster_bootstrap_weights(
            sub_cids, n_resamples=n_resamples, seed=seed
        )
        sub_ones = np.ones((sub_n,), dtype=np.float64)
        sub_yf = y_fresh[mask]
        sub_pf_known = (p_fresh_given_sku[sku][mask] >= 0.5).astype(np.int64)
        sub_pf_blind = pred_fresh_blind[mask]
        n_fresh = int((sub_yf == 1).sum())
        n_stale = int((sub_yf == 0).sum())
        fresh_rec = float(np.mean(sub_pf_known[sub_yf == 1] == 1)) if n_fresh > 0 else None
        stale_rec = float(np.mean(sub_pf_known[sub_yf == 0] == 0)) if n_stale > 0 else None
        bal_known = (
            round(0.5 * (fresh_rec + stale_rec), 4)
            if (fresh_rec is not None and stale_rec is not None)
            else None
        )
        within_sku_freshness[sku] = {
            "n_episodes": sub_n,
            "n_fresh": n_fresh,
            "n_stale": n_stale,
            "n_clusters": len(sub_ca),
            "known_sku_freshness_acc": _cluster_bootstrap_ratio_fast(
                (sub_yf == sub_pf_known).astype(np.float64),
                sub_ones,
                sub_ca,
                sub_W,
                n_resamples=n_resamples,
                seed=seed,
            ),
            "known_sku_balanced_freshness_acc": bal_known,
            "known_sku_fresh_recall": round(fresh_rec, 4) if fresh_rec is not None else None,
            "known_sku_stale_recall": round(stale_rec, 4) if stale_rec is not None else None,
            "blind_freshness_acc": _cluster_bootstrap_ratio_fast(
                (sub_yf == sub_pf_blind).astype(np.float64),
                sub_ones,
                sub_ca,
                sub_W,
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    # Per-class recall (all 6 classes) with 95% cluster bootstrap CIs
    per_class_recall: Dict[str, Any] = {}
    for ci, cname in enumerate(class_names):
        mask = y_a == ci
        sub_n = int(mask.sum())
        if sub_n == 0:
            per_class_recall[cname] = {"n_episodes": 0, "recall": None}
            continue
        sub_cids = [cluster_ids[i] for i in np.flatnonzero(mask)]
        sub_ca, sub_W = _build_cluster_bootstrap_weights(
            sub_cids, n_resamples=n_resamples, seed=seed
        )
        sub_hit = (preds[mask] == ci).astype(np.float64)
        sub_ones = np.ones((sub_n,), dtype=np.float64)
        per_class_recall[cname] = {
            "n_episodes": sub_n,
            "n_clusters": len(sub_ca),
            "recall": _cluster_bootstrap_ratio_fast(
                sub_hit, sub_ones, sub_ca, sub_W, n_resamples=n_resamples, seed=seed
            ),
        }

    # --- Cluster / Specimen-Level Aggregation (Majority Vote & Mean-Prob) ---
    agg = aggregate_cluster_predictions(y_a, p_a, cluster_ids, is_ood=ood_a)
    c_ids = agg["cluster_ids"]
    c_y = agg["y_true"]
    c_mp = agg["mean_probs"]
    c_mp_pred = agg["mean_prob_preds"]
    c_mv_pred = agg["majority_vote_preds"]
    cl_c_arrays, cl_W = _build_cluster_bootstrap_weights(
        c_ids, n_resamples=n_resamples, seed=seed
    )
    ones_cl = np.ones((len(c_ids),), dtype=np.float64)

    def _cl_acc(t: np.ndarray, pr: np.ndarray) -> Dict[str, Any]:
        return _cluster_bootstrap_ratio_fast(
            (t == pr).astype(np.float64),
            ones_cl,
            cl_c_arrays,
            cl_W,
            n_resamples=n_resamples,
            seed=seed,
        )

    def _cl_f1(t: np.ndarray, pr: np.ndarray) -> Dict[str, Any]:
        return _cluster_bootstrap_macro_f1_fast(
            t, pr, n_cls, cl_c_arrays, cl_W, n_resamples=n_resamples, seed=seed
        )

    c_y_sku = np.array(
        [sku_names.index(class_names[int(c)].split("|", 1)[0]) for c in c_y], dtype=np.int64
    )
    c_y_fresh = np.array(
        [1 if class_names[int(c)].endswith("|verified_fresh") else 0 for c in c_y], dtype=np.int64
    )
    c_p_sku, c_p_fb, c_p_fk = _probs_to_sku_and_fresh(c_mp, class_names, sku_names)
    c_mp_sku = np.argmax(c_p_sku, axis=1).astype(np.int64)
    c_mp_fb = (c_p_fb >= 0.5).astype(np.int64)
    c_mp_fk = np.array(
        [1 if c_p_fk[sku_names[int(c_y_sku[i])]][i] >= 0.5 else 0 for i in range(len(c_y))],
        dtype=np.int64,
    )
    c_mv_sku = np.array(
        [sku_names.index(class_names[int(c)].split("|", 1)[0]) for c in c_mv_pred], dtype=np.int64
    )
    c_mv_fresh = np.array(
        [1 if class_names[int(c)].endswith("|verified_fresh") else 0 for c in c_mv_pred],
        dtype=np.int64,
    )

    cluster_level = {
        "n_clusters": int(agg["n_clusters"]),
        "mixed_label_clusters": int(agg["mixed_label_clusters"]),
        "majority_vote": {
            "six_class_acc": _cl_acc(c_y, c_mv_pred),
            "macro_f1": _cl_f1(c_y, c_mv_pred),
            "product_acc": _cl_acc(c_y_sku, c_mv_sku),
            "blind_freshness_acc": _cl_acc(c_y_fresh, c_mv_fresh),
        },
        "mean_probability": {
            "six_class_acc": _cl_acc(c_y, c_mp_pred),
            "macro_f1": _cl_f1(c_y, c_mp_pred),
            "product_acc": _cl_acc(c_y_sku, c_mp_sku),
            "blind_freshness_acc": _cl_acc(c_y_fresh, c_mp_fb),
            "known_sku_freshness_acc": _cl_acc(c_y_fresh, c_mp_fk),
        },
    }

    # --- OOD Gate & Coverage vs Accuracy Curve ---
    not_ood = ~ood_a
    bread_ret_ood = _cluster_bootstrap_ratio_fast(
        not_ood.astype(np.float64), ones_ep, ep_c_arrays, ep_W, n_resamples=n_resamples, seed=seed
    )
    bread_false_rej_ood = _cluster_bootstrap_ratio_fast(
        ood_a.astype(np.float64), ones_ep, ep_c_arrays, ep_W, n_resamples=n_resamples, seed=seed
    )

    emp_max_conf = np.max(empty_probs, axis=1) if empty_probs is not None and len(empty_probs) else None
    emp_ood = np.asarray(empty_is_ood, dtype=bool) if empty_is_ood is not None else None

    coverage_curve: List[Dict[str, Any]] = []
    for tau in CONFIDENCE_THRESHOLDS:
        accepted = not_ood & (max_conf >= tau)
        n_acc = int(accepted.sum())
        cov_ci = _cluster_bootstrap_ratio_fast(
            accepted.astype(np.float64),
            ones_ep,
            ep_c_arrays,
            ep_W,
            n_resamples=n_resamples,
            seed=seed,
        )
        false_rej_ci = _cluster_bootstrap_ratio_fast(
            (~accepted).astype(np.float64),
            ones_ep,
            ep_c_arrays,
            ep_W,
            n_resamples=n_resamples,
            seed=seed,
        )
        row: Dict[str, Any] = {
            "confidence_threshold": float(tau),
            "gate": f"not_ood_and_conf>={tau:.2f}",
            "n_accepted": n_acc,
            "n_total": int(n_ep),
            "coverage": cov_ci,
            "bread_retention": cov_ci,
            "bread_false_rejection": false_rej_ci,
            "accepted_six_class_acc": _ep_acc(y_a, preds, mask=accepted),
            "accepted_macro_f1": _ep_f1(y_a, preds, mask=accepted),
            "accepted_product_acc": _ep_acc(y_sku, pred_sku, mask=accepted),
            "accepted_blind_freshness_acc": _ep_acc(y_fresh, pred_fresh_blind, mask=accepted),
            "accepted_known_sku_freshness_acc": _ep_acc(y_fresh, pred_fresh_known, mask=accepted),
        }
        if emp_max_conf is not None and emp_ood is not None and len(emp_max_conf) > 0:
            emp_rejected = emp_ood | (emp_max_conf < tau)
            rej_rate = float(np.mean(emp_rejected))
            row["synthetic_non_bread_rejection_rate"] = round(rej_rate, 4)
            row["synthetic_non_bread_false_acceptance_rate"] = round(1.0 - rej_rate, 4)
        coverage_curve.append(row)

    # Also summarize OOD-only accepted metrics (coverage = not_ood)
    ood_only_accepted_acc = _ep_acc(y_a, preds, mask=not_ood)
    ood_only_accepted_prod = _ep_acc(y_sku, pred_sku, mask=not_ood)
    ood_only_accepted_fresh = _ep_acc(y_fresh, pred_fresh_blind, mask=not_ood)

    return {
        "n_episodes": int(n_ep),
        "n_clusters": int(agg["n_clusters"]),
        "episode_level": {
            "six_class_acc": ep_acc,
            "macro_f1": ep_f1,
            "product_acc": ep_prod,
            "blind_freshness_acc": ep_fresh_blind,
            "known_sku_freshness_acc": ep_fresh_known,
            "ood_only_bread_retention": bread_ret_ood,
            "ood_only_bread_false_rejection": bread_false_rej_ood,
            "ood_only_accepted_six_class_acc": ood_only_accepted_acc,
            "ood_only_accepted_product_acc": ood_only_accepted_prod,
            "ood_only_accepted_blind_freshness_acc": ood_only_accepted_fresh,
        },
        "cluster_level": cluster_level,
        "within_product_freshness": within_sku_freshness,
        "per_class_recall": per_class_recall,
        "coverage_vs_accuracy_curve": coverage_curve,
    }


def evaluate_unseen_group_slices(
    train_records: Sequence[Mapping[str, Any]],
    eval_records: Sequence[Mapping[str, Any]],
    y_eval: np.ndarray,
    probs_eval: np.ndarray,
    cluster_ids_eval: Sequence[str],
    *,
    is_ood_eval: Optional[np.ndarray] = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Report unseen-bakery, unseen-batch, and unseen-operator performance.

    Explicitly marks ``UNMEASURED (single_group)`` when metadata only contains 1 bakery or 1 operator.
    """
    extractors: Dict[str, Callable[[Mapping[str, Any]], str]] = {
        "unseen_batch": lambda r: str(r.get("batch_id") or "UNKNOWN_BATCH").strip(),
        "unseen_bakery": _extract_bakery,
        "unseen_operator": _extract_operator,
    }
    out: Dict[str, Any] = {}
    for slice_name, fn in extractors.items():
        tr_groups = {fn(r) for r in train_records}
        ev_vals = [fn(r) for r in eval_records]
        ev_groups = set(ev_vals)
        all_groups = tr_groups | ev_groups
        unseen_groups = sorted(ev_groups - tr_groups)
        unseen_idx = [i for i, g in enumerate(ev_vals) if g in unseen_groups]

        if len(all_groups) <= 1:
            out[slice_name] = {
                "status": "UNMEASURED (single_group)",
                "n_train_groups": len(tr_groups),
                "n_eval_groups": len(ev_groups),
                "n_unseen_groups": 0,
                "train_groups": sorted(tr_groups),
                "eval_groups": sorted(ev_groups),
                "unseen_groups": [],
                "n_episodes": 0,
                "n_clusters": 0,
            }
            continue

        if not unseen_idx:
            out[slice_name] = {
                "status": "UNMEASURED (zero_unseen_groups)",
                "n_train_groups": len(tr_groups),
                "n_eval_groups": len(ev_groups),
                "n_unseen_groups": 0,
                "train_groups": sorted(tr_groups),
                "eval_groups": sorted(ev_groups),
                "unseen_groups": [],
                "n_episodes": 0,
                "n_clusters": 0,
            }
            continue

        idx_a = np.array(unseen_idx, dtype=np.int64)
        sub_cids = [cluster_ids_eval[i] for i in unseen_idx]
        sub_ood = is_ood_eval[idx_a] if is_ood_eval is not None else None
        metrics = compute_grouped_metrics_report(
            y_eval[idx_a],
            probs_eval[idx_a],
            sub_cids,
            is_ood=sub_ood,
            n_resamples=n_resamples,
            seed=seed,
        )
        out[slice_name] = {
            "status": "MEASURED",
            "n_train_groups": len(tr_groups),
            "n_eval_groups": len(ev_groups),
            "n_unseen_groups": len(unseen_groups),
            "train_groups": sorted(tr_groups),
            "eval_groups": sorted(ev_groups),
            "unseen_groups": unseen_groups,
            "n_episodes": int(len(unseen_idx)),
            "n_clusters": int(len(set(sub_cids))),
            "episode_level": metrics["episode_level"],
            "cluster_level": metrics["cluster_level"],
        }
    return out


# ---------------------------------------------------------------------------
# 7. Open-Set Probes & Read-Only Hard-Surface Telemetry Audit
# ---------------------------------------------------------------------------


def build_synthetic_empty_pinch_probes(
    *,
    defended: bool = True,
    n_probes: int = 20,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic synthetic empty-pinch (non-bread) probes matching Round 2."""
    rng = np.random.default_rng(int(seed))
    xps, xss, xsps = [], [], []
    for _ in range(int(n_probes)):
        T = 60
        ts = np.linspace(0.0, T / 91.0, T)
        tax = rng.normal(0.0, 0.002, size=(T, 2, 85, 3)).astype(np.float32)
        tax[:, :, :, 2] = np.clip(tax[:, :, :, 2], 0.0, 0.01)
        wr = tax.sum(axis=2)
        xp, xs, xsp = extract_v2_feature_tuple(
            ts, tax, wr, finger_names=["Index-Tip", "Middle-Tip"], defended=defended
        )
        xps.append(xp)
        xss.append(xs)
        xsps.append(xsp)
    return (
        np.stack(xps, axis=0),
        np.stack(xss, axis=0),
        np.stack(xsps, axis=0),
    )


def summarize_synthetic_non_bread_probes(
    probs: np.ndarray,
    dists: np.ndarray,
    is_ood: np.ndarray,
    ood_threshold: float,
) -> Dict[str, Any]:
    """Summarize non-bread rejection and false-acceptance rates on synthetic empty pinches."""
    n = len(probs)
    if n == 0:
        return {"n_probes": 0}
    sorted_p = np.sort(probs, axis=1)
    cmax = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2] if probs.shape[1] >= 2 else cmax
    ood_b = np.asarray(is_ood, dtype=bool)
    rej_ood = float(np.mean(ood_b))
    rej_80 = float(np.mean(ood_b | (cmax < 0.80)))
    rej_challenge = float(np.mean(ood_b | (cmax < 0.50) | (margin < 0.10)))

    per_threshold: Dict[str, Dict[str, float]] = {}
    for tau in CONFIDENCE_THRESHOLDS:
        r = float(np.mean(ood_b | (cmax < tau)))
        per_threshold[f"{tau:.2f}"] = {
            "non_bread_rejection_rate": round(r, 4),
            "non_bread_false_acceptance_rate": round(1.0 - r, 4),
        }

    return {
        "n_probes": int(n),
        "ood_threshold": round(float(ood_threshold), 4),
        "ood_only_rejection_rate": round(rej_ood, 4),
        "ood_only_false_acceptance_rate": round(1.0 - rej_ood, 4),
        "ood_or_conf80_rejection_rate": round(rej_80, 4),
        "ood_or_conf80_false_acceptance_rate": round(1.0 - rej_80, 4),
        "challenge_gate_rejection_rate": round(rej_challenge, 4),
        "challenge_gate_false_acceptance_rate": round(1.0 - rej_challenge, 4),
        "mean_conf": round(float(np.mean(cmax)), 4),
        "max_conf": round(float(np.max(cmax)), 4),
        "mean_ood_distance": round(float(np.mean(dists)), 4),
        "per_threshold": per_threshold,
    }


def read_hard_surface_telemetry_readonly(
    jsonl_path: Path | str,
    model_names: Sequence[str],
) -> Dict[str, Any]:
    """Read-only inspection of Frozen Gen 5 live hard-surface JSONL telemetry.

    NEVER tunes, fits, or calibrates any model on this session. Explicitly flags all
    other models as BLOCKED due to missing raw 91 Hz waveforms in the telemetry log.
    """
    p = Path(jsonl_path)
    if not p.exists():
        return {"status": "NOT_PROVIDED", "path": str(p)}

    sha = file_sha256(p)
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    has_raw_waveforms = any(
        ("tactile_taxels" in r and "resultant_wrench" in r) for r in rows
    )
    n = len(rows)
    ood_flags = [bool(r.get("is_ood", False)) for r in rows]
    confs = [float(r.get("confidence_pct", 0.0)) / 100.0 for r in rows]
    margins = [float(r.get("gap_pp", 0.0)) / 100.0 for r in rows]
    rej_ood = float(np.mean(ood_flags)) if n else 0.0
    rej_80 = float(np.mean([o or c < 0.80 for o, c in zip(ood_flags, confs)])) if n else 0.0
    rej_chal = (
        float(np.mean([o or c < 0.50 or m < 0.10 for o, c, m in zip(ood_flags, confs, margins)]))
        if n
        else 0.0
    )

    per_model: Dict[str, Any] = {}
    for mname in model_names:
        if mname.startswith("Frozen_Gen5"):
            per_model[mname] = {
                "status": "READ_ONLY_LOGGED_LIVE_TELEMETRY",
                "n_touches": n,
                "ood_only_rejection_rate": round(rej_ood, 4),
                "ood_only_false_acceptance_rate": round(1.0 - rej_ood, 4),
                "ood_or_conf80_rejection_rate": round(rej_80, 4),
                "ood_or_conf80_false_acceptance_rate": round(1.0 - rej_80, 4),
                "challenge_gate_rejection_rate": round(rej_chal, 4),
                "challenge_gate_false_acceptance_rate": round(1.0 - rej_chal, 4),
                "mean_conf": round(float(np.mean(confs)), 4) if n else None,
                "max_conf": round(float(np.max(confs)), 4) if n else None,
            }
        else:
            per_model[mname] = {
                "status": "BLOCKED_MISSING_RAW_WAVEFORMS",
                "n_touches": 0,
                "reason": (
                    "Telemetry JSONL logs Frozen Gen 5 post-inference summaries only "
                    "(no raw 91 Hz tactile_taxels/resultant_wrench arrays). "
                    "Never tuned on; capture raw .npz negative episodes to score new models."
                ),
            }

    return {
        "status": "READ_ONLY_INSPECTED",
        "path": str(p),
        "file_sha256": sha,
        "sha256_prefix": sha[:8],
        "n_touches": n,
        "has_raw_waveforms": has_raw_waveforms,
        "tuning_policy": "READ_ONLY_NEVER_TUNED",
        "per_model": per_model,
    }


# ---------------------------------------------------------------------------
# 8. YC Section 11 Target Scorecard & Honest Demo-Scope Recommendation
# ---------------------------------------------------------------------------


def _pt(ci_obj: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(ci_obj, Mapping):
        return None
    v = ci_obj.get("point")
    return float(v) if v is not None else None


def evaluate_section11_scorecard(
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    targets: Mapping[str, float] = SECTION_11_TARGETS,
    primary_view: str = "4F",
    native_2f_n: int = 0,
    batch_disjoint_skus: Optional[AbstractSet[str]] = None,
) -> Dict[str, Any]:
    """Compare every model against YC Section 11 targets (unconditional & accepted-only)
    and generate an honest, evidence-backed demo-scope recommendation.
    """
    t_prod = float(targets["product_acc"])
    t_fresh = float(targets["freshness_acc"])
    t_six = float(targets["six_class_acc"])
    t_nbrej = float(targets["non_bread_rejection"])
    t_bret = float(targets["bread_retention"])

    scorecard: Dict[str, Any] = {}

    for mname, mres in model_results.items():
        view_block = mres.get("views", {}).get(primary_view)
        if not view_block:
            continue
        ep = view_block["episode_level"]
        curve = view_block.get("coverage_vs_accuracy_curve", [])
        nb = mres.get("non_bread_synthetic", {})
        overlap_flagged = bool(mres.get("gen5_overlap_flagged", False))

        # Unconditional comparison (uses OOD-only gate for retention & non-bread rejection)
        u_prod = _pt(ep.get("product_acc"))
        u_fresh = _pt(ep.get("blind_freshness_acc"))
        u_fresh_known = _pt(ep.get("known_sku_freshness_acc"))
        u_six = _pt(ep.get("six_class_acc"))
        u_bret = _pt(ep.get("ood_only_bread_retention"))
        u_nbrej = nb.get("ood_only_rejection_rate")

        u_checks = {
            "product_acc": bool(u_prod is not None and u_prod >= t_prod),
            "freshness_acc": bool(u_fresh is not None and u_fresh >= t_fresh),
            "six_class_acc": bool(u_six is not None and u_six >= t_six),
            "non_bread_rejection": bool(u_nbrej is not None and u_nbrej >= t_nbrej),
            "bread_retention": bool(u_bret is not None and u_bret >= t_bret),
        }
        u_all_pass = all(u_checks.values())

        # Accepted-only comparison across all confidence thresholds [0.50..0.90] + OOD gate
        accepted_by_threshold: List[Dict[str, Any]] = []
        best_accepted: Optional[Dict[str, Any]] = None
        for row in curve:
            a_prod = _pt(row.get("accepted_product_acc"))
            a_fresh = _pt(row.get("accepted_blind_freshness_acc"))
            a_six = _pt(row.get("accepted_six_class_acc"))
            a_cov = _pt(row.get("coverage"))
            a_nbrej = row.get("synthetic_non_bread_rejection_rate")
            checks = {
                "product_acc": bool(a_prod is not None and a_prod >= t_prod),
                "freshness_acc": bool(a_fresh is not None and a_fresh >= t_fresh),
                "six_class_acc": bool(a_six is not None and a_six >= t_six),
                "non_bread_rejection": bool(a_nbrej is not None and a_nbrej >= t_nbrej),
                "bread_retention": bool(a_cov is not None and a_cov >= t_bret),
            }
            entry = {
                "confidence_threshold": row["confidence_threshold"],
                "coverage": a_cov,
                "product_acc": a_prod,
                "freshness_acc": a_fresh,
                "six_class_acc": a_six,
                "non_bread_rejection": a_nbrej,
                "bread_retention": a_cov,
                "checks": checks,
                "n_targets_passed": sum(checks.values()),
                "all_targets_passed": all(checks.values()),
            }
            accepted_by_threshold.append(entry)
            if best_accepted is None or (
                entry["n_targets_passed"],
                entry["six_class_acc"] or -1.0,
                entry["coverage"] or -1.0,
            ) > (
                best_accepted["n_targets_passed"],
                best_accepted["six_class_acc"] or -1.0,
                best_accepted["coverage"] or -1.0,
            ):
                best_accepted = entry

        unseen_post = view_block.get("post_cutoff_breakdown", {}).get("strictly_unseen_post_cutoff")
        unseen_post_acc = (
            _pt(unseen_post["episode_level"].get("six_class_acc"))
            if isinstance(unseen_post, Mapping) and "episode_level" in unseen_post
            else None
        )

        # Certification eligibility requires zero overlap contamination AND native_2F > 0
        cert_blockers: List[str] = []
        if overlap_flagged:
            cert_blockers.append(
                "Gen 5 pre-cutoff overlap on 358/475 independent_val episodes (not overlap-clean)"
            )
        if native_2f_n == 0:
            cert_blockers.append("Native 2F performance UNMEASURED (n=0)")
        unseen_slices = mres.get("unseen_group_slices", {}).get(primary_view, {})
        for sk in ("unseen_bakery", "unseen_operator"):
            if str(unseen_slices.get(sk, {}).get("status", "")).startswith("UNMEASURED"):
                cert_blockers.append(f"{sk} is {unseen_slices[sk]['status']}")

        scorecard[mname] = {
            "view": primary_view,
            "gen5_overlap_flagged": overlap_flagged,
            "preprocessing": mres.get("preprocessing", "defended"),
            "unconditional": {
                "metrics": {
                    "product_acc": u_prod,
                    "freshness_acc": u_fresh,
                    "known_sku_freshness_acc": u_fresh_known,
                    "six_class_acc": u_six,
                    "non_bread_rejection": u_nbrej,
                    "bread_retention": u_bret,
                },
                "checks": u_checks,
                "n_targets_passed": sum(u_checks.values()),
                "verdict": "PASS" if (u_all_pass and not overlap_flagged) else (
                    "FAIL_OVERLAP_CONTAMINATED" if u_all_pass else "FAIL"
                ),
            },
            "accepted_only_best": best_accepted,
            "accepted_only_by_threshold": accepted_by_threshold,
            "strictly_unseen_post_cutoff_acc": unseen_post_acc,
            "certification_eligible": (len(cert_blockers) == 0 and u_all_pass),
            "certification_blockers": cert_blockers,
        }

    # --- Honest, Evidence-Backed Demo-Scope Recommendation ---
    clean_models = {
        k: v for k, v in scorecard.items() if not v.get("gen5_overlap_flagged", False)
    }
    clean_full_pass = [
        k for k, v in clean_models.items() if v["unconditional"]["verdict"] == "PASS"
    ]
    clean_accepted_pass = [
        k
        for k, v in clean_models.items()
        if v.get("accepted_only_best") and v["accepted_only_best"].get("all_targets_passed")
    ]

    best_clean_6cls = max(
        clean_models.items(),
        key=lambda kv: kv[1]["unconditional"]["metrics"]["six_class_acc"] or -1.0,
        default=(None, None),
    )
    best_clean_prod = max(
        clean_models.items(),
        key=lambda kv: kv[1]["unconditional"]["metrics"]["product_acc"] or -1.0,
        default=(None, None),
    )
    best_clean_known_fresh = max(
        clean_models.items(),
        key=lambda kv: kv[1]["unconditional"]["metrics"]["known_sku_freshness_acc"] or -1.0,
        default=(None, None),
    )

    best_prod_val = (
        best_clean_prod[1]["unconditional"]["metrics"]["product_acc"]
        if best_clean_prod[1]
        else None
    )
    best_known_fresh_val = (
        best_clean_known_fresh[1]["unconditional"]["metrics"]["known_sku_freshness_acc"]
        if best_clean_known_fresh[1]
        else None
    )
    best_6cls_val = (
        best_clean_6cls[1]["unconditional"]["metrics"]["six_class_acc"]
        if best_clean_6cls[1]
        else None
    )

    # Also inspect best batch-disjoint within-SKU freshness across overlap-clean models
    # (prevents imbalanced or single-batch shared-R1 SKUs from triggering a false single-SKU recommendation)
    best_single_sku_fresh: Tuple[Optional[str], Optional[str], float, Optional[float]] = (
        None,
        None,
        -1.0,
        None,
    )
    for mname in clean_models:
        wsf = (
            model_results.get(mname, {})
            .get("views", {})
            .get(primary_view, {})
            .get("within_product_freshness", {})
        )
        for sku, sblock in wsf.items():
            if batch_disjoint_skus is not None and sku not in batch_disjoint_skus:
                continue
            val = _pt(sblock.get("known_sku_freshness_acc"))
            bal = sblock.get("known_sku_balanced_freshness_acc")
            eff = min(val, float(bal)) if (val is not None and bal is not None) else val
            if eff is not None and eff > best_single_sku_fresh[2]:
                best_single_sku_fresh = (
                    mname,
                    sku,
                    float(val) if val is not None else -1.0,
                    float(bal) if bal is not None else None,
                )

    if clean_full_pass and native_2f_n > 0:
        rec_scope = "FULL_6CLASS_LIVE_DEMO"
        rec_summary = (
            f"Overlap-clean model(s) {clean_full_pass} pass all 5 YC Section 11 targets "
            f"unconditionally on {primary_view}."
        )
    elif clean_accepted_pass:
        rec_scope = "ABSTENTION_GATED_6CLASS_DEMO"
        rec_summary = (
            f"No overlap-clean model passes unconditionally, but {clean_accepted_pass} pass all 5 "
            f"Section 11 targets under OOD + confidence abstention gating. Restrict demo to "
            f"abstention-gated UI that explicitly displays 'UNCERTAIN / RE-PINCH' on abstentions."
        )
    elif best_prod_val is not None and best_prod_val >= t_prod:
        rec_scope = "PRODUCT_ONLY_3SKU_DEMO"
        rec_summary = (
            f"No overlap-clean model meets full 6-class (>=80%) or freshness (>=80%) targets, "
            f"but {best_clean_prod[0]} reaches {best_prod_val:.1%} 3-SKU product accuracy (>=90%). "
            f"Scope demo to Product-Only (3-SKU) identification and disable Fresh/Stale claims "
            f"until prospective Jan 1-3 multi-bakery data resolves cross-batch freshness shift."
        )
    elif (
        best_single_sku_fresh[0] is not None
        and best_single_sku_fresh[2] >= t_fresh
        and (best_single_sku_fresh[3] is None or best_single_sku_fresh[3] >= t_fresh)
    ):
        rec_scope = "SINGLE_SKU_FRESHNESS_DEMO"
        rec_summary = (
            f"Full 6-class & 3-SKU targets are unmet on overlap-clean models "
            f"(best 6-class={best_6cls_val:.1%}, best 3-SKU={best_prod_val:.1%}), "
            f"while batch-disjoint within-{best_single_sku_fresh[1]} freshness reaches "
            f"{best_single_sku_fresh[2]:.1%} (balanced={best_single_sku_fresh[3]:.1%}, "
            f"{best_single_sku_fresh[0]}). "
            f"If a constrained demo is required immediately, restrict strictly to known-SKU "
            f"freshness on {best_single_sku_fresh[1]} with explicit abstention gating — and DO NOT "
            f"claim blind 6-class or native 2F accuracy until Jan 1-3 prospective eval completes."
        )
    else:
        rec_scope = "HOLD_DEMO_AND_COLLECT_PROSPECTIVE_DATA"
        rec_summary = (
            f"NO overlap-clean model meets YC Section 11 targets on batch-disjoint evaluation "
            f"(best overlap-clean 6-class={best_6cls_val if best_6cls_val is not None else 'N/A'}, "
            f"3-SKU={best_prod_val if best_prod_val is not None else 'N/A'}, "
            f"known-SKU freshness={best_known_fresh_val if best_known_fresh_val is not None else 'N/A'}). "
            f"Overlap-flagged fine-tuned checkpoints (Frozen_Gen5 / B'/C'/E') owe their headline "
            f"scores to 358/475 pre-cutoff overlap and degrade sharply on the 117 strictly unseen "
            f"post-cutoff episodes. Native 2F is UNMEASURED (n={native_2f_n}), and unseen bakery / "
            f"unseen operator generalization is UNMEASURED (single_group). "
            f"RECOMMENDATION: Promote NO candidate; hold autonomous 6-class claims; collect "
            f"Jan 1-3 prospective multi-bakery, multi-operator, native-2F, and real non-bread "
            f"raw .npz batches (auto-reserved to prospective_eval_jan1_3) and re-run this "
            f"exact single-command evaluation before locking demo scope."
        )

    return {
        "targets": dict(targets),
        "primary_view": primary_view,
        "native_2f_n": int(native_2f_n),
        "per_model": scorecard,
        "recommendation": {
            "recommended_demo_scope": rec_scope,
            "promote_candidate": False,
            "overlap_clean_full_pass_models": clean_full_pass,
            "overlap_clean_accepted_pass_models": clean_accepted_pass,
            "best_overlap_clean_six_class": {
                "model": best_clean_6cls[0],
                "six_class_acc": best_6cls_val,
            },
            "best_overlap_clean_product": {
                "model": best_clean_prod[0],
                "product_acc": best_prod_val,
            },
            "best_overlap_clean_single_sku_freshness": {
                "model": best_single_sku_fresh[0],
                "sku": best_single_sku_fresh[1],
                "known_sku_freshness_acc": (
                    round(best_single_sku_fresh[2], 4) if best_single_sku_fresh[2] >= 0 else None
                ),
            },
            "summary": rec_summary,
        },
    }


# ---------------------------------------------------------------------------
# 9. Episode Tensor Loading (From Local Dirs, Zip Archives, or Feature Cache)
# ---------------------------------------------------------------------------


def _scan_manifest_entries_in_dir(
    data_dir: Path,
    needed_shas: Optional[AbstractSet[str]],
    forbidden_holdout_shas: AbstractSet[str],
) -> Dict[str, Dict[str, Any]]:
    """Index episode metadata & raw `.npz` sources from unpacked dirs and `.zip` shift archives."""
    found: Dict[str, Dict[str, Any]] = {}
    if not data_dir.exists():
        return found

    # 1. Unpacked manifest.json files (largest first)
    manifests = sorted(
        data_dir.rglob("manifest.json"),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    for mp in manifests:
        if needed_shas is not None and len(found) >= len(needed_shas):
            break
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        top_fn = tuple(str(x) for x in (man.get("finger_names") or []))
        for ep in man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            sha = normalize_sha(ep.get("raw_tactile_sha256"))
            if not sha or sha in forbidden_holdout_shas:
                continue
            if needed_shas is not None and sha not in needed_shas:
                continue
            if sha in found:
                continue
            rel = str(ep.get("npz_file") or "")
            npz_path = mp.parent / rel if rel else None
            if npz_path is not None and npz_path.exists():
                found[sha] = {
                    "kind": "file",
                    "path": npz_path,
                    "finger_names": top_fn,
                    "meta": ep,
                }

    # 2. Zip archives (e.g. HF snapshot shifts/*.zip) if any needed SHAs remain
    if needed_shas is None or len(found) < len(needed_shas):
        zips = sorted(data_dir.rglob("*.zip"))
        for zp in zips:
            if needed_shas is not None and len(found) >= len(needed_shas):
                break
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    names = zf.namelist()
                    man_names = [n for n in names if n.endswith("manifest.json")]
                    for mn in man_names:
                        try:
                            man = json.loads(zf.read(mn).decode("utf-8"))
                        except Exception:
                            continue
                        prefix = mn[: -len("manifest.json")]
                        top_fn = tuple(str(x) for x in (man.get("finger_names") or []))
                        name_set = set(names)
                        for ep in man.get("episodes", []):
                            if not isinstance(ep, dict):
                                continue
                            sha = normalize_sha(ep.get("raw_tactile_sha256"))
                            if not sha or sha in forbidden_holdout_shas:
                                continue
                            if needed_shas is not None and sha not in needed_shas:
                                continue
                            if sha in found:
                                continue
                            rel = str(ep.get("npz_file") or "").lstrip("./")
                            member = f"{prefix}{rel}" if prefix else rel
                            if member in name_set:
                                found[sha] = {
                                    "kind": "zip",
                                    "zip_path": zp,
                                    "member": member,
                                    "finger_names": top_fn,
                                    "meta": ep,
                                }
            except Exception:
                continue

    return found


def load_episodes_from_new_data_dir(
    new_data_dir: Path | str,
    *,
    forbidden_holdout_shas: AbstractSet[str],
) -> List[Dict[str, Any]]:
    """Scan a worker ``--new-data-dir`` for newly landed episodes (enforcing holdout lockout)."""
    root = Path(new_data_dir)
    if not root.exists():
        raise FileNotFoundError(f"New data directory not found: {root}")
    episodes: List[Dict[str, Any]] = []
    seen_shas: Set[str] = set()
    for mp in sorted(root.rglob("manifest.json")):
        man = json.loads(mp.read_text(encoding="utf-8"))
        top_fn = list(man.get("finger_names") or [])
        for ep in man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            rec = dict(ep)
            if not rec.get("finger_names") and top_fn:
                rec["finger_names"] = list(top_fn)
            if "n_fingers" not in rec and rec.get("finger_names"):
                rec["n_fingers"] = len(rec["finger_names"])
            sha = normalize_sha(rec.get("raw_tactile_sha256"))
            if sha:
                assert_no_holdout_leakage([sha], forbidden_holdout_shas, context=f"new_data_dir:{mp}")
                if sha in seen_shas:
                    continue
                seen_shas.add(sha)
            rel = str(rec.get("npz_file") or "")
            if rel and (mp.parent / rel).exists():
                rec["_npz_path"] = str(mp.parent / rel)
            episodes.append(rec)
    return episodes


def extract_dataset_views_for_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    data_dirs: Sequence[Path | str],
    forbidden_holdout_shas: AbstractSet[str],
    feature_cache_path: Optional[Path | str] = None,
) -> Dict[str, np.ndarray]:
    """Extract 4F and Simulated-2F (Index-Tip + Middle-Tip by name) defended & raw tensors.

    Enforces hard holdout lockout before touching any episode file.
    """
    ordered_shas = [normalize_sha(r.get("raw_tactile_sha256")) for r in rows]
    assert_no_holdout_leakage(ordered_shas, forbidden_holdout_shas, context="extract_dataset_views")

    if feature_cache_path is not None and Path(feature_cache_path).exists():
        with np.load(feature_cache_path, allow_pickle=True) as cd:
            cached_shas = [normalize_sha(s) for s in cd["shas"].tolist()]
            assert_no_holdout_leakage(
                cached_shas, forbidden_holdout_shas, context="feature_cache"
            )
            if cached_shas == ordered_shas and all(
                k in cd.files
                for k in (
                    "Xp_4f", "Xs_4f", "Xsp_4f",
                    "Xp_im", "Xs_im", "Xsp_im",
                    "Xp_4f_raw", "Xs_4f_raw", "Xsp_4f_raw",
                    "Xp_im_raw", "Xs_im_raw", "Xsp_im_raw",
                )
            ):
                return {
                    k: np.array(cd[k], dtype=np.float32)
                    for k in (
                        "Xp_4f", "Xs_4f", "Xsp_4f",
                        "Xp_im", "Xs_im", "Xsp_im",
                        "Xp_4f_raw", "Xs_4f_raw", "Xsp_4f_raw",
                        "Xp_im_raw", "Xs_im_raw", "Xsp_im_raw",
                    )
                }

    needed = set(ordered_shas)
    indexed: Dict[str, Dict[str, Any]] = {}
    for d in data_dirs:
        if len(indexed) >= len(needed):
            break
        remaining = needed - set(indexed.keys())
        indexed.update(_scan_manifest_entries_in_dir(Path(d), remaining, forbidden_holdout_shas))

    missing = sorted(needed - set(indexed.keys()))
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(needed)} non-holdout episode .npz files across "
            f"{[str(d) for d in data_dirs]}. Sample missing SHAs: {missing[:3]}"
        )

    # Group zip reads by zip path to avoid reopening zip archives repeatedly
    zip_handles: Dict[Path, zipfile.ZipFile] = {}
    arrays: Dict[str, List[np.ndarray]] = {
        k: []
        for k in (
            "Xp_4f", "Xs_4f", "Xsp_4f",
            "Xp_im", "Xs_im", "Xsp_im",
            "Xp_4f_raw", "Xs_4f_raw", "Xsp_4f_raw",
            "Xp_im_raw", "Xs_im_raw", "Xsp_im_raw",
        )
    }

    try:
        for row, sha in zip(rows, ordered_shas):
            info = indexed[sha]
            if info["kind"] == "file":
                with np.load(info["path"]) as d:
                    ts = np.array(d["timestamps_s"])
                    tax = np.array(d["tactile_taxels"])
                    wr = np.array(d["resultant_wrench"])
                    met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
            else:
                zp: Path = info["zip_path"]
                if zp not in zip_handles:
                    zip_handles[zp] = zipfile.ZipFile(zp, "r")
                raw_bytes = zip_handles[zp].read(info["member"])
                with np.load(io.BytesIO(raw_bytes)) as d:
                    ts = np.array(d["timestamps_s"])
                    tax = np.array(d["tactile_taxels"])
                    wr = np.array(d["resultant_wrench"])
                    met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None

            fnames = list(info["finger_names"] or row.get("finger_names") or [])
            n_f = int(tax.shape[1])
            im_idx = resolve_index_middle_strict(fnames, n_f, ctx=sha[:12])
            im_names = [fnames[i] for i in im_idx]

            xp4, xs4, xsp4 = extract_v2_feature_tuple(
                ts, tax, wr, finger_names=fnames, defended=True
            )
            xpi, xsi, xspi = extract_v2_feature_tuple(
                ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=True
            )
            xp4r, xs4r, xsp4r = extract_v2_feature_tuple(
                ts, tax, wr, finger_names=fnames, defended=False,
                met=met if met is not None and met.ndim == 3 else None,
            )
            xpir, xsir, xspir = extract_v2_feature_tuple(
                ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=False,
                met=met[:, im_idx] if met is not None and met.ndim == 3 else None,
            )

            arrays["Xp_4f"].append(xp4)
            arrays["Xs_4f"].append(xs4)
            arrays["Xsp_4f"].append(xsp4)
            arrays["Xp_im"].append(xpi)
            arrays["Xs_im"].append(xsi)
            arrays["Xsp_im"].append(xspi)
            arrays["Xp_4f_raw"].append(xp4r)
            arrays["Xs_4f_raw"].append(xs4r)
            arrays["Xsp_4f_raw"].append(xsp4r)
            arrays["Xp_im_raw"].append(xpir)
            arrays["Xs_im_raw"].append(xsir)
            arrays["Xsp_im_raw"].append(xspir)
    finally:
        for zf in zip_handles.values():
            zf.close()

    stacked = {k: np.stack(v, axis=0).astype(np.float32) for k, v in arrays.items()}
    if feature_cache_path is not None:
        cp = Path(feature_cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, shas=np.array(ordered_shas, dtype=object), **stacked)
    return stacked


# ---------------------------------------------------------------------------
# 10. Full Evaluation Orchestrator & Markdown Report Renderer
# ---------------------------------------------------------------------------


def _subset_4class_probs(probs6: np.ndarray) -> np.ndarray:
    sub = np.asarray(probs6, dtype=np.float64)[:, list(CLASSES_4_INDICES_IN_6)]
    s = sub.sum(axis=1, keepdims=True)
    valid = s[:, 0] > 1e-12
    sub[valid] /= s[valid]
    if np.any(~valid):
        sub[~valid] = 1.0 / len(CLASSES_4)
    return sub


def run_evaluation_suite(
    *,
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    p4_val_shas: AbstractSet[str],
    tensors_train: Mapping[str, np.ndarray],
    tensors_val: Mapping[str, np.ndarray],
    forbidden_holdout_shas: AbstractSet[str],
    historical_manifest_shas: AbstractSet[str],
    historical_batch_ids: AbstractSet[str],
    tacnet_models: Optional[Mapping[str, TacNetV2]] = None,
    prospective_episodes: Optional[Sequence[Mapping[str, Any]]] = None,
    hard_surface_jsonl: Optional[Path | str] = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    p6_sha256: str = EXPECTED_P6_SHA256,
    p4_sha256: str = "",
) -> Dict[str, Any]:
    """Run the complete Sections 10 & 11 specimen- & batch-grouped evaluation suite."""
    # Hard holdout lockout checks before ANY model fitting or scoring
    tr_shas = [normalize_sha(r.get("raw_tactile_sha256")) for r in train_rows]
    va_shas = [normalize_sha(r.get("raw_tactile_sha256")) for r in val_rows]
    assert_no_holdout_leakage(tr_shas, forbidden_holdout_shas, context="run_evaluation_suite.train")
    assert_no_holdout_leakage(va_shas, forbidden_holdout_shas, context="run_evaluation_suite.val")
    if prospective_episodes:
        assert_no_holdout_leakage(
            (r.get("raw_tactile_sha256") for r in prospective_episodes),
            forbidden_holdout_shas,
            context="run_evaluation_suite.prospective",
        )

    y_tr = np.array([CLASSES_6.index(str(r["joint_class"])) for r in train_rows], dtype=np.int64)
    y_va = np.array([CLASSES_6.index(str(r["joint_class"])) for r in val_rows], dtype=np.int64)

    # Cluster grouping audit for train & val
    tr_cluster_info = assign_cluster_keys(train_rows)
    va_cluster_info = assign_cluster_keys(val_rows)
    va_cids = va_cluster_info["cluster_keys"]

    # Post-cutoff (strictly unseen by Gen 5) mask on val
    val_post_mask = np.array([bool(r.get("is_post_gen5_cutoff", False)) for r in val_rows], dtype=bool)
    val_pre_mask = ~val_post_mask

    # Strict 4-class batch-disjoint subset indices on val
    p4_val_set = {normalize_sha(s) for s in p4_val_shas}
    p4_val_rel_idx = np.array(
        [i for i, sha in enumerate(va_shas) if sha in p4_val_set], dtype=np.int64
    )
    y4_va = np.array(
        [CLASSES_4.index(str(val_rows[i]["joint_class"])) for i in p4_val_rel_idx], dtype=np.int64
    )
    cids_p4_va = [va_cids[i] for i in p4_val_rel_idx]

    # Prospective reservation rule (checks all known val + any newly landed prospective episodes)
    reservation_inputs: List[Mapping[str, Any]] = list(train_rows) + list(val_rows)
    if prospective_episodes:
        reservation_inputs.extend(prospective_episodes)
    prospective_rule = reserve_prospective_batches(
        reservation_inputs,
        historical_manifest_shas=historical_manifest_shas,
        cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
        historical_batch_ids=historical_batch_ids,
        forbidden_holdout_shas=forbidden_holdout_shas,
    )

    # Count native 2F episodes strictly separately from Simulated 2F
    native_2f_val_count = sum(1 for r in val_rows if infer_device_mode(r) == "native_2F")
    native_2f_prospective_count = sum(
        1
        for a in prospective_rule["assignments"]
        if a["assigned_split"] == PROSPECTIVE_SPLIT_NAME and a["device_mode"] == "native_2F"
    )

    # Synthetic empty-pinch probes (defended & raw)
    emp_def_xp, emp_def_xs, emp_def_xsp = build_synthetic_empty_pinch_probes(defended=True)
    emp_raw_xp, emp_raw_xs, emp_raw_xsp = build_synthetic_empty_pinch_probes(defended=False)

    # Fit NEW zero-overlap classical & hierarchical models strictly on train (BOTH defended & raw)
    classical_specs: List[Tuple[str, Any, str]] = [
        ("Classical_LogReg_Flat6", MaskedPhysicsFlatClassifier("logreg", seed=seed), "defended"),
        ("Classical_LogReg_Flat6_raw", MaskedPhysicsFlatClassifier("logreg", seed=seed), "raw"),
        ("Classical_HGBDT_Flat6", MaskedPhysicsFlatClassifier("hgbdt", seed=seed), "defended"),
        ("Classical_HGBDT_Flat6_raw", MaskedPhysicsFlatClassifier("hgbdt", seed=seed), "raw"),
        ("Hierarchical_LogReg", HierarchicalTwoStageClassifier("logreg", seed=seed), "defended"),
        ("Hierarchical_LogReg_raw", HierarchicalTwoStageClassifier("logreg", seed=seed), "raw"),
        ("Hierarchical_HGBDT", HierarchicalTwoStageClassifier("hgbdt", seed=seed), "defended"),
        ("Hierarchical_HGBDT_raw", HierarchicalTwoStageClassifier("hgbdt", seed=seed), "raw"),
    ]
    fitted_classical: List[Tuple[str, Any, str]] = []
    for cname, clf, prep in classical_specs:
        tr_xp = tensors_train["Xp_4f"] if prep == "defended" else tensors_train["Xp_4f_raw"]
        clf.fit(tr_xp, y_tr)
        fitted_classical.append((cname, clf, prep))

    model_results: Dict[str, Any] = {}

    def _assemble_model_entry(
        *,
        name: str,
        family: str,
        preprocessing: str,
        gen5_overlap_flagged: bool,
        p_4f: np.ndarray,
        ood_4f: np.ndarray,
        p_im: np.ndarray,
        ood_im: np.ndarray,
        p_emp: np.ndarray,
        d_emp: np.ndarray,
        ood_emp: np.ndarray,
        ood_thr: float,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        views_out: Dict[str, Any] = {}
        unseen_slices_out: Dict[str, Any] = {}
        for vname, vp, vood in (("4F", p_4f, ood_4f), ("simulated_2F_index_middle", p_im, ood_im)):
            rep = compute_grouped_metrics_report(
                y_va,
                vp,
                va_cids,
                is_ood=vood,
                n_resamples=n_resamples,
                seed=seed,
                empty_probs=p_emp,
                empty_is_ood=ood_emp,
            )
            # Pre-cutoff overlap (358) vs strictly unseen post-cutoff (117) breakdown
            pre_block: Optional[Dict[str, Any]] = None
            post_block: Optional[Dict[str, Any]] = None
            if np.any(val_pre_mask):
                pre_idx = np.flatnonzero(val_pre_mask)
                pre_block = compute_grouped_metrics_report(
                    y_va[pre_idx],
                    vp[pre_idx],
                    [va_cids[i] for i in pre_idx],
                    is_ood=vood[pre_idx],
                    n_resamples=n_resamples,
                    seed=seed,
                )
            if np.any(val_post_mask):
                post_idx = np.flatnonzero(val_post_mask)
                post_block = compute_grouped_metrics_report(
                    y_va[post_idx],
                    vp[post_idx],
                    [va_cids[i] for i in post_idx],
                    is_ood=vood[post_idx],
                    n_resamples=n_resamples,
                    seed=seed,
                )
            rep["post_cutoff_breakdown"] = {
                "pre_cutoff_overlap_n": int(val_pre_mask.sum()),
                "strictly_unseen_post_cutoff_n": int(val_post_mask.sum()),
                "pre_cutoff_overlap": pre_block,
                "strictly_unseen_post_cutoff": post_block,
            }

            # Strict 4-class batch-disjoint evaluation
            if len(p4_val_rel_idx) > 0:
                p4_probs = _subset_4class_probs(vp[p4_val_rel_idx])
                p4_rep = compute_grouped_metrics_report(
                    y4_va,
                    p4_probs,
                    cids_p4_va,
                    is_ood=vood[p4_val_rel_idx],
                    class_names=CLASSES_4,
                    sku_names=SKU_NAMES,
                    n_resamples=n_resamples,
                    seed=seed,
                )
            else:
                p4_rep = {"status": "UNMEASURED (n=0)", "n_episodes": 0}
            rep["strict_4class_batch_disjoint"] = p4_rep

            views_out[vname] = rep
            unseen_slices_out[vname] = evaluate_unseen_group_slices(
                train_rows,
                val_rows,
                y_va,
                vp,
                va_cids,
                is_ood_eval=vood,
                n_resamples=n_resamples,
                seed=seed,
            )

        # Native 2F strictly separated from Simulated 2F
        views_out["native_2F"] = {
            "status": "UNMEASURED (n=0)" if native_2f_val_count == 0 else "MEASURED",
            "n_episodes": int(native_2f_val_count),
            "n_prospective_reserved": int(native_2f_prospective_count),
            "note": (
                "Native 2F hardware data is strictly separated from Simulated 2F "
                "(Index-Tip + Middle-Tip by name)."
            ),
        }

        out = {
            "model_name": name,
            "family": family,
            "preprocessing": preprocessing,
            "gen5_overlap_flagged": bool(gen5_overlap_flagged),
            "overlap_warning": (
                f"OVERLAP FLAGGED: Warm-started from or identical to Frozen Gen 5; "
                f"{int(val_pre_mask.sum())}/{len(val_rows)} independent_val episodes precede "
                f"Gen 5 cutoff. Inspect strictly_unseen_post_cutoff ({int(val_post_mask.sum())} eps)."
                if gen5_overlap_flagged
                else "Zero Gen 5 pretraining overlap (trained strictly on WS-B train split)."
            ),
            "views": views_out,
            "unseen_group_slices": unseen_slices_out,
            "non_bread_synthetic": summarize_synthetic_non_bread_probes(
                p_emp, d_emp, ood_emp, ood_thr
            ),
        }
        if extra_meta:
            out["meta"] = extra_meta
        return out

    # 1. Evaluate TacNetV2 checkpoints (overlap-flagged)
    if tacnet_models:
        for mname, model in tacnet_models.items():
            # Frozen_Gen5 evaluated on defended (matching B'/C'/E') AND raw (as shipped)
            eval_modes = (
                [("defended", mname), ("raw", f"{mname}_raw")]
                if mname == "Frozen_Gen5"
                else [("defended", mname)]
            )
            for prep, entry_name in eval_modes:
                if prep == "defended":
                    p4f, _, ood4f, thr = predict_tacnet_v2_batch(
                        model, tensors_val["Xp_4f"], tensors_val["Xs_4f"], tensors_val["Xsp_4f"]
                    )
                    pim, _, oodim, _ = predict_tacnet_v2_batch(
                        model, tensors_val["Xp_im"], tensors_val["Xs_im"], tensors_val["Xsp_im"]
                    )
                    pemp, demp, oodemp, _ = predict_tacnet_v2_batch(
                        model, emp_def_xp, emp_def_xs, emp_def_xsp
                    )
                else:
                    p4f, _, ood4f, thr = predict_tacnet_v2_batch(
                        model,
                        tensors_val["Xp_4f_raw"],
                        tensors_val["Xs_4f_raw"],
                        tensors_val["Xsp_4f_raw"],
                    )
                    pim, _, oodim, _ = predict_tacnet_v2_batch(
                        model,
                        tensors_val["Xp_im_raw"],
                        tensors_val["Xs_im_raw"],
                        tensors_val["Xsp_im_raw"],
                    )
                    pemp, demp, oodemp, _ = predict_tacnet_v2_batch(
                        model, emp_raw_xp, emp_raw_xs, emp_raw_xsp
                    )
                model_results[entry_name] = _assemble_model_entry(
                    name=entry_name,
                    family="tacnet_v2",
                    preprocessing=prep,
                    gen5_overlap_flagged=True,
                    p_4f=p4f,
                    ood_4f=ood4f,
                    p_im=pim,
                    ood_im=oodim,
                    p_emp=pemp,
                    d_emp=demp,
                    ood_emp=oodemp,
                    ood_thr=thr,
                    extra_meta={
                        "model_banner": model.model_banner,
                        "model_sha256": model.model_sha256 or model.canonical_model_sha256(),
                        "backbone_fingerprint": model.backbone_fingerprint(),
                    },
                )

    # 2. Evaluate Classical Flat-6 & Hierarchical Two-Stage Baselines (zero Gen 5 overlap)
    for cname, clf, prep in fitted_classical:
        va_xp_4f = tensors_val["Xp_4f"] if prep == "defended" else tensors_val["Xp_4f_raw"]
        va_xp_im = tensors_val["Xp_im"] if prep == "defended" else tensors_val["Xp_im_raw"]
        emp_xp = emp_def_xp if prep == "defended" else emp_raw_xp
        p4f, _, ood4f, thr = clf.predict_proba_and_ood(va_xp_4f)
        pim, _, oodim, _ = clf.predict_proba_and_ood(va_xp_im)
        pemp, demp, oodemp, _ = clf.predict_proba_and_ood(emp_xp)
        fam = "hierarchical_two_stage" if cname.startswith("Hierarchical_") else "classical_flat6"
        model_results[cname] = _assemble_model_entry(
            name=cname,
            family=fam,
            preprocessing=prep,
            gen5_overlap_flagged=False,
            p_4f=p4f,
            ood_4f=ood4f,
            p_im=pim,
            ood_im=oodim,
            p_emp=pemp,
            d_emp=demp,
            ood_emp=oodemp,
            ood_thr=thr,
            extra_meta={
                "masked_phys_indices": list(MASKED_PHYS_INDICES),
                "masked_phys_feature_names": list(MASKED_PHYS_FEATURE_NAMES),
                "n_active_phys_features": int(mask_physics_features(va_xp_4f[:1]).shape[1]),
            },
        )

    # 3. Read-only hard-surface telemetry inspection (only if explicitly provided)
    hard_surface_audit = (
        read_hard_surface_telemetry_readonly(hard_surface_jsonl, list(model_results.keys()))
        if hard_surface_jsonl is not None
        else {"status": "NOT_PROVIDED", "tuning_policy": "READ_ONLY_NEVER_TUNED"}
    )

    # Identify which SKUs have BOTH fresh and stale batch-disjoint between train and val
    tr_cls_batches: Dict[str, Set[str]] = defaultdict(set)
    va_cls_batches: Dict[str, Set[str]] = defaultdict(set)
    for r in train_rows:
        tr_cls_batches[str(r["joint_class"])].add(str(r.get("batch_id") or ""))
    for r in val_rows:
        va_cls_batches[str(r["joint_class"])].add(str(r.get("batch_id") or ""))
    batch_disjoint_skus: Set[str] = set()
    for sku in SKU_NAMES:
        cf, cs = f"{sku}|verified_fresh", f"{sku}|verified_stale"
        if (
            tr_cls_batches[cf]
            and va_cls_batches[cf]
            and tr_cls_batches[cs]
            and va_cls_batches[cs]
            and not (tr_cls_batches[cf] & va_cls_batches[cf])
            and not (tr_cls_batches[cs] & va_cls_batches[cs])
        ):
            batch_disjoint_skus.add(sku)

    # 4. YC Section 11 Target Scorecard & Honest Demo-Scope Recommendation (4F & Sim-2F)
    scorecard_4f = evaluate_section11_scorecard(
        model_results,
        primary_view="4F",
        native_2f_n=native_2f_val_count,
        batch_disjoint_skus=batch_disjoint_skus,
    )
    scorecard_sim2f = evaluate_section11_scorecard(
        model_results,
        primary_view="simulated_2F_index_middle",
        native_2f_n=native_2f_val_count,
        batch_disjoint_skus=batch_disjoint_skus,
    )

    return {
        "schema": "paxini_ws_d_specimen_eval_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "hf_revision": HF_REVISION,
            "p6_split_sha256": p6_sha256,
            "p4_split_sha256": p4_sha256,
            "untouched_final_holdout_locked_out_count": len(forbidden_holdout_shas),
            "holdout_leakage_verified_zero": True,
            "bootstrap_unit": "cluster",
            "bootstrap_resamples": int(n_resamples),
            "bootstrap_seed": int(seed),
            "masked_phys_indices": list(MASKED_PHYS_INDICES),
            "masked_phys_feature_names": list(MASKED_PHYS_FEATURE_NAMES),
            "native_2f_status": (
                "UNMEASURED (n=0)" if native_2f_val_count == 0 else f"MEASURED (n={native_2f_val_count})"
            ),
            "promote_candidate": False,
        },
        "cluster_grouping_audit": {
            "train": {k: v for k, v in tr_cluster_info.items() if k not in ("cluster_keys", "cluster_tuples")},
            "independent_val": {k: v for k, v in va_cluster_info.items() if k not in ("cluster_keys", "cluster_tuples")},
        },
        "prospective_reservation_summary": {
            "cutoff_utc": prospective_rule["cutoff_utc"],
            "prospective_split_name": prospective_rule["prospective_split_name"],
            "train_eligible_prospective_count": 0,
            "prospective_eval_jan1_3_count": prospective_rule["prospective_eval_jan1_3_count"],
            "prospective_group_count": prospective_rule["prospective_group_count"],
            "prospective_groups": prospective_rule["prospective_groups"],
        },
        "prospective_reservation_rule": prospective_rule,
        "models": model_results,
        "hard_surface_telemetry_readonly": hard_surface_audit,
        "section_11_scorecard_4f": scorecard_4f,
        "section_11_scorecard_sim2f": scorecard_sim2f,
    }


def _fmt_ci(ci_obj: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(ci_obj, Mapping) or ci_obj.get("point") is None:
        return "N/A"
    return f"{ci_obj['point']:.3f} [{ci_obj['ci_low']:.3f}, {ci_obj['ci_high']:.3f}]"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a clean, human-readable Markdown summary of the evaluation report."""
    proto = report["protocol"]
    c_val = report["cluster_grouping_audit"]["independent_val"]
    sc4 = report["section_11_scorecard_4f"]
    rec = sc4["recommendation"]

    lines: List[str] = [
        "# WS-D Sections 10 & 11: Specimen- & Batch-Grouped Evaluation Report",
        "",
        f"- **Generated UTC:** `{report['generated_at_utc']}`",
        f"- **WS-B P6 Split SHA-256:** `{proto['p6_split_sha256']}`",
        f"- **Holdout Protection:** `{proto['untouched_final_holdout_locked_out_count']}` `untouched_final_holdout` SHAs LOCKED OUT (`holdout_leakage_verified_zero={proto['holdout_leakage_verified_zero']}`)",
        f"- **Bootstrap Unit:** `{proto['bootstrap_unit']}` (`n_resamples={proto['bootstrap_resamples']}`, `seed={proto['bootstrap_seed']}`)",
        f"- **Eval Cluster Grouping:** `{c_val['n_episodes']}` episodes -> `{c_val['n_clusters']}` clusters (`{c_val['grouping_basis_counts']}`)",
        f"- **Native 2F Status:** `{proto['native_2f_status']}` (strictly separate from Simulated 2F `Index-Tip + Middle-Tip` by name)",
        f"- **Promote Candidate:** `{proto['promote_candidate']}`",
        "",
    ]
    if c_val.get("warning"):
        lines.append(f"> **Grouping Audit Warning:** {c_val['warning']}")
        lines.append("")

    # Table 1: 4F & Sim-2F Episode-Level & Cluster-Level Summary
    lines.extend([
        "## 1. Model Comparison (4F & Simulated-2F Index+Middle, 95% Cluster Bootstrap CIs)",
        "",
        "| Model | Prep | Gen5 Overlap | 4F Ep 6-Cls Acc (95% CI) | 4F Cluster Mean-Prob Acc (95% CI) | 4F 3-SKU Acc | 4F Blind / Known-SKU Fresh | Sim-2F (I+M) 6-Cls Acc | Strict 4-Cls (4F) | Unseen Post-117 (4F) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mname, mres in report["models"].items():
        v4 = mres["views"]["4F"]
        v2 = mres["views"]["simulated_2F_index_middle"]
        ep4 = v4["episode_level"]
        cl4 = v4["cluster_level"]["mean_probability"]
        ep2 = v2["episode_level"]
        s4 = v4["strict_4class_batch_disjoint"]
        s4_str = _fmt_ci(s4["episode_level"]["six_class_acc"]) if isinstance(s4, Mapping) and "episode_level" in s4 else "N/A"
        post = v4["post_cutoff_breakdown"].get("strictly_unseen_post_cutoff")
        post_str = _fmt_ci(post["episode_level"]["six_class_acc"]) if isinstance(post, Mapping) and "episode_level" in post else "N/A"
        pre_n = v4["post_cutoff_breakdown"]["pre_cutoff_overlap_n"]
        tot_n = v4["n_episodes"]
        ov = f"YES ({pre_n}/{tot_n})" if mres["gen5_overlap_flagged"] else "NO (clean)"
        lines.append(
            f"| `{mname}` | {mres['preprocessing']} | {ov} | {_fmt_ci(ep4['six_class_acc'])} | "
            f"{_fmt_ci(cl4['six_class_acc'])} | {_fmt_ci(ep4['product_acc'])} | "
            f"{_pt(ep4['blind_freshness_acc'])} / {_pt(ep4['known_sku_freshness_acc'])} | "
            f"{_fmt_ci(ep2['six_class_acc'])} | {s4_str} | {post_str} |"
        )
    lines.append("")

    # Table 2: Within-Product Freshness (4F)
    lines.extend([
        "## 2. Within-Product Known-SKU Freshness Accuracy (4F, 95% Cluster Bootstrap CIs)",
        "",
        "| Model | Croissant Freshness | Soft Bun Freshness | White Sandwich Bread Freshness |",
        "|---|---:|---:|---:|",
    ])
    for mname, mres in report["models"].items():
        wsf = mres["views"]["4F"]["within_product_freshness"]
        lines.append(
            f"| `{mname}` | "
            f"{_fmt_ci(wsf.get('croissant', {}).get('known_sku_freshness_acc'))} | "
            f"{_fmt_ci(wsf.get('soft_bun', {}).get('known_sku_freshness_acc'))} | "
            f"{_fmt_ci(wsf.get('white_sandwich_bread', {}).get('known_sku_freshness_acc'))} |"
        )
    lines.append("")

    # Table 3: Unseen Bakery / Batch / Operator Audit
    first_model = next(iter(report["models"].values()), None)
    if first_model:
        slices = first_model["unseen_group_slices"]["4F"]
        lines.extend([
            "## 3. Unseen Bakery, Batch & Operator Generalization Coverage",
            "",
            f"- **Unseen Batch:** `{slices['unseen_batch']['status']}` (`n_episodes={slices['unseen_batch']['n_episodes']}`, `n_unseen_groups={slices['unseen_batch']['n_unseen_groups']}`)",
            f"- **Unseen Bakery:** `{slices['unseen_bakery']['status']}` (`train_groups={slices['unseen_bakery']['train_groups']}`, `eval_groups={slices['unseen_bakery']['eval_groups']}`)",
            f"- **Unseen Operator:** `{slices['unseen_operator']['status']}` (`train_groups={slices['unseen_operator']['train_groups']}`, `eval_groups={slices['unseen_operator']['eval_groups']}`)",
            "",
        ])

    # Table 4: YC Section 11 Target Scorecard (4F)
    lines.extend([
        "## 4. YC Section 11 Target Scorecard (4F Primary)",
        "",
        "Targets: Product >= 90%, Freshness >= 80%, Six-Class >= 80%, Non-Bread Rejection >= 90%, Bread Retention >= 85%.",
        "",
        "| Model | Overlap | Uncond Verdict | Uncond Pass (x/5) | Best Accepted Gate (tau) | Accepted Cov | Accepted 6-Cls | Accepted Pass (x/5) | Cert Eligible |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ])
    for mname, entry in sc4["per_model"].items():
        u = entry["unconditional"]
        ab = entry.get("accepted_only_best") or {}
        lines.append(
            f"| `{mname}` | {'YES' if entry['gen5_overlap_flagged'] else 'NO'} | "
            f"**{u['verdict']}** | {u['n_targets_passed']}/5 | "
            f"tau={ab.get('confidence_threshold', 'N/A')} | {ab.get('coverage', 'N/A')} | "
            f"{ab.get('six_class_acc', 'N/A')} | {ab.get('n_targets_passed', 0)}/5 | "
            f"{'YES' if entry['certification_eligible'] else 'NO'} |"
        )
    lines.append("")

    # Section 5: Honest Demo-Scope Recommendation
    lines.extend([
        "## 5. Honest Demo-Scope Recommendation",
        "",
        f"- **Recommended Scope:** `{rec['recommended_demo_scope']}`",
        f"- **Promote Any Candidate?** `NO`",
        f"- **Evidence:** {rec['summary']}",
        "",
    ])

    # Section 6: Prospective Jan 1-3 Reservation Rule Summary
    pr = report["prospective_reservation_summary"]
    lines.extend([
        "## 6. Prospective Jan 1-3, 2027 Reservation Rule",
        "",
        f"- **Cutoff UTC:** `{pr['cutoff_utc']}`",
        f"- **Reserved Split:** `{pr['prospective_split_name']}` (`train_eligible_prospective_count={pr['train_eligible_prospective_count']}`)",
        f"- **Reserved Episodes / Groups:** `{pr['prospective_eval_jan1_3_count']}` episodes across `{pr['prospective_group_count']}` `(batch_id, bakery, operator, device_mode)` groups.",
        "",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 11. Synthetic Smoke Dataset Generator (for --synthetic-smoke & Unit Tests)
# ---------------------------------------------------------------------------


def build_synthetic_smoke_dataset(
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_train_per_class: int = 12,
    n_val_per_class: int = 8,
) -> Dict[str, Any]:
    """Generate a deterministic, holdout-free synthetic dataset for fast CLI smoke runs."""
    rng = np.random.default_rng(int(seed))
    fnames_4f = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]

    class_profiles = {
        "croissant|verified_fresh": (1.8, 0.35, 0.65, 3.0),
        "croissant|verified_stale": (3.2, 0.12, 0.30, 0.5),
        "soft_bun|verified_fresh": (1.2, 0.55, 0.80, 0.2),
        "soft_bun|verified_stale": (2.8, 0.22, 0.45, 0.2),
        "white_sandwich_bread|verified_fresh": (1.0, 0.60, 0.85, 0.1),
        "white_sandwich_bread|verified_stale": (2.6, 0.20, 0.40, 0.1),
    }

    def _make_episode_arrays(cls_name: str, batch_shift: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        peak_f, spread, spring, crackle = class_profiles[cls_name]
        T = 64
        ts = np.linspace(0.0, T / 91.0, T, dtype=np.float64)
        phase = np.sin(np.linspace(0.0, math.pi, T)) ** 1.3
        # Add deterministic loading-phase micro-crackle dips for flaky classes
        if crackle > 1.0:
            for pos in (12, 18, 24):
                phase[pos] = max(0.05, phase[pos] - 0.12)
        tax = np.zeros((T, 4, 85, 3), dtype=np.float32)
        for fi in range(4):
            f_scale = float(peak_f + batch_shift + rng.normal(0.0, 0.15))
            active_n = max(10, min(75, int(round(35 + spread * 40 + rng.normal(0.0, 3.0)))))
            dome = np.zeros((85,), dtype=np.float32)
            dome[:active_n] = np.linspace(1.0, 0.2, active_n, dtype=np.float32)
            dome /= max(float(dome.sum()), 1e-6)
            fz_t = np.maximum(0.0, f_scale * phase)
            # Release asymmetry encodes spring-back
            rel_start = T // 2
            fz_t[rel_start:] *= float(np.clip(spring + rng.normal(0.0, 0.04), 0.2, 1.0))
            tax[:, fi, :, 2] = (fz_t[:, None] * dome[None, :]) + np.clip(
                rng.normal(0.0, 0.002, size=(T, 85)), 0.0, 0.02
            )
            tax[:, fi, :, 0] = 0.25 * tax[:, fi, :, 2] + rng.normal(0.0, 0.001, size=(T, 85))
            tax[:, fi, :, 1] = -0.15 * tax[:, fi, :, 2] + rng.normal(0.0, 0.001, size=(T, 85))
        wr = tax.sum(axis=2).astype(np.float32)
        return ts, tax, wr

    def _build_split(split_tag: str, n_per_cls: int, batch_shift: float, date_str: str):
        rows: List[Dict[str, Any]] = []
        arrs: Dict[str, List[np.ndarray]] = {
            k: []
            for k in (
                "Xp_4f", "Xs_4f", "Xsp_4f",
                "Xp_im", "Xs_im", "Xsp_im",
                "Xp_4f_raw", "Xs_4f_raw", "Xsp_4f_raw",
                "Xp_im_raw", "Xs_im_raw", "Xsp_im_raw",
            )
        }
        for ci, cls_name in enumerate(CLASSES_6):
            sku, fr = cls_name.split("|", 1)
            bid = f"B{date_str.replace('-', '')}-SYNTH-{sku[:5].upper()}-{fr.split('_')[1].upper()}-{split_tag}"
            for j in range(n_per_cls):
                cal_id = f"cal_{split_tag}_{ci}_{j // 4}"
                ts, tax, wr = _make_episode_arrays(cls_name, batch_shift)
                sha = hashlib.sha256(f"synth:{split_tag}:{cls_name}:{j}".encode("utf-8")).hexdigest()
                im_idx = resolve_index_middle_strict(fnames_4f, 4, ctx=sha[:8])
                im_names = [fnames_4f[k] for k in im_idx]

                xp4, xs4, xsp4 = extract_v2_feature_tuple(ts, tax, wr, finger_names=fnames_4f, defended=True)
                xpi, xsi, xspi = extract_v2_feature_tuple(
                    ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=True
                )
                xp4r, xs4r, xsp4r = extract_v2_feature_tuple(ts, tax, wr, finger_names=fnames_4f, defended=False)
                xpir, xsir, xspir = extract_v2_feature_tuple(
                    ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=False
                )
                arrs["Xp_4f"].append(xp4)
                arrs["Xs_4f"].append(xs4)
                arrs["Xsp_4f"].append(xsp4)
                arrs["Xp_im"].append(xpi)
                arrs["Xs_im"].append(xsi)
                arrs["Xsp_im"].append(xspi)
                arrs["Xp_4f_raw"].append(xp4r)
                arrs["Xs_4f_raw"].append(xs4r)
                arrs["Xsp_4f_raw"].append(xsp4r)
                arrs["Xp_im_raw"].append(xpir)
                arrs["Xs_im_raw"].append(xsir)
                arrs["Xsp_im_raw"].append(xspir)

                rows.append({
                    "raw_tactile_sha256": sha,
                    "episode_id": f"synth_{split_tag}_{ci}_{j:03d}",
                    "physical_specimen_id": f"{bid}-S{j + 1:04d}",
                    "joint_class": cls_name,
                    "product_identity": sku,
                    "freshness": fr,
                    "batch_id": bid,
                    "calibration_id": cal_id,
                    "device_id": "synth_glove_01",
                    "recorded_at_utc": f"{date_str}T08:{j:02d}:00+00:00",
                    "n_fingers": 4,
                    "finger_names": list(fnames_4f),
                    "is_post_gen5_cutoff": bool(split_tag == "R2" and cls_name == "soft_bun|verified_fresh"),
                })
        return rows, {k: np.stack(v, axis=0).astype(np.float32) for k, v in arrs.items()}

    tr_rows, tr_tensors = _build_split("R1", n_train_per_class, 0.0, "2026-12-29")
    va_rows, va_tensors = _build_split("R2", n_val_per_class, 0.25, "2026-12-30")
    p4_val_shas = {
        r["raw_tactile_sha256"] for r in va_rows if r["joint_class"] in set(CLASSES_4)
    }
    # Add 2 synthetic prospective Jan 2, 2027 native-2F episodes to exercise reservation rule
    prospective = [
        {
            "raw_tactile_sha256": hashlib.sha256(f"prospective_jan2_{k}".encode("utf-8")).hexdigest(),
            "episode_id": f"prosp_ep_{k:02d}",
            "batch_id": "B20270102-BAKERYB-CROIS-FRESH-R1",
            "bakery": "bakery_b",
            "operator": "op_jan2",
            "physical_specimen_id": "SPEC-CROIS-01",
            "recorded_utc": f"2027-01-02T09:0{k}:00Z",
            "n_fingers": 2,
            "finger_names": ["Index-Tip", "Middle-Tip"],
        }
        for k in range(2)
    ]
    hist_shas = frozenset(r["raw_tactile_sha256"] for r in (tr_rows + va_rows))
    hist_batches = frozenset(r["batch_id"] for r in (tr_rows + va_rows))
    holdout_shas = frozenset(
        hashlib.sha256(f"synth_holdout_{k}".encode("utf-8")).hexdigest() for k in range(10)
    )
    return {
        "train_rows": tr_rows,
        "val_rows": va_rows,
        "p4_val_shas": p4_val_shas,
        "tensors_train": tr_tensors,
        "tensors_val": va_tensors,
        "prospective_episodes": prospective,
        "historical_manifest_shas": hist_shas,
        "historical_batch_ids": hist_batches,
        "forbidden_holdout_shas": holdout_shas,
    }

