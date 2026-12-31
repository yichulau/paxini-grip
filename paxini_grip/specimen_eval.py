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
from .episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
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
NON_BREAD_REGISTRY_SCHEMA = "paxini_non_bread_registry_v1"
DEFAULT_PROSPECTIVE_RULE_PATH = Path(
    "reports/ws_d/specimen_eval/prospective_reservation_rule.json"
)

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


_NUMERIC_EPOCH_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_PARENT_SHA_KEYS: Tuple[str, ...] = (
    "parent_raw_tactile_sha256",
    "source_raw_tactile_sha256",
    "original_raw_tactile_sha256",
    "parent_sha256",
    "derived_from_sha256",
    "source_episode_sha256",
)
_PARENT_EPISODE_ID_KEYS: Tuple[str, ...] = (
    "parent_episode_id",
    "source_episode_id",
    "derived_from_episode_id",
)
_ACTIVE_CONTACT_SHA_KEYS: Tuple[str, ...] = (
    "active_contact_tactile_sha256",
    "active_contact_sha256",
)
_TIMESTAMP_KEYS: Tuple[str, ...] = (
    "recorded_utc",
    "recorded_at_utc",
    "captured_at",
    "captured_at_utc",
    "timestamp_utc",
    "timestamp",
    "utc",
)


def parse_utc_timestamp(value: Any) -> Optional[datetime]:
    """Parse ISO-8601 strings or Unix epoch seconds/milliseconds into a UTC datetime.

    Fails closed (returns ``None``) on ``None``, booleans, empty strings, ``NaN``/``Inf``,
    non-positive or out-of-range epochs, or unparseable strings.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _epoch_to_utc(num: float) -> Optional[datetime]:
        if not math.isfinite(num) or num <= 0.0:
            return None
        # Accept Unix epoch seconds [1e8, 1e11) (~1973..5138) or milliseconds [1e11, 1e14).
        if 1e8 <= num < 1e11:
            sec = num
        elif 1e11 <= num < 1e14:
            sec = num / 1000.0
        else:
            return None
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None

    if isinstance(value, (int, float, np.integer, np.floating)):
        return _epoch_to_utc(float(value))

    s = str(value).strip()
    if not s:
        return None
    if s.lower() in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "null", "none"):
        return None
    if _NUMERIC_EPOCH_RE.match(s):
        try:
            return _epoch_to_utc(float(s))
        except ValueError:
            return None
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_episode_utc_raw(record: Mapping[str, Any]) -> Any:
    """Return the first present raw timestamp value from an episode record (preserving ints/floats/NaN)."""
    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else None
    for container in (record, prov):
        if container is None:
            continue
        for key in _TIMESTAMP_KEYS:
            if key not in container:
                continue
            val = container.get(key)
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            return val
    return None


def extract_episode_utc_str(record: Mapping[str, Any]) -> str:
    """Return the canonical UTC timestamp string (or raw stringified token if unparseable)."""
    raw = extract_episode_utc_raw(record)
    if raw is None:
        return ""
    dt = parse_utc_timestamp(raw)
    if dt is not None:
        return dt.isoformat().replace("+00:00", "Z")
    return str(raw).strip()


def extract_active_contact_sha(record: Mapping[str, Any]) -> str:
    """Return normalized ``active_contact_tactile_sha256`` from top-level or ``provenance``."""
    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else None
    for container in (record, prov):
        if container is None:
            continue
        for key in _ACTIVE_CONTACT_SHA_KEYS:
            val = normalize_sha(container.get(key))
            if val:
                return val
    return ""


def extract_claimed_raw_shas(record: Mapping[str, Any]) -> Tuple[str, Set[str], bool]:
    """Return ``(primary_raw_sha, all_self_raw_shas, has_sha_mismatch)``.

    Collects every self-identity raw SHA field across top-level, ``provenance``, and
    ``worker_collection_record`` containers. Any disagreement between two non-empty
    self-identity SHAs (or an explicit ``_raw_sha_mismatch`` flag) sets
    ``has_sha_mismatch=True`` so callers reject mismatches fail-closed.
    """
    containers: List[Mapping[str, Any]] = [record]
    prov = record.get("provenance")
    if isinstance(prov, Mapping):
        containers.append(prov)
    wcr = record.get("worker_collection_record")
    if isinstance(wcr, Mapping):
        containers.append(wcr)
        wcr_prov = wcr.get("provenance")
        if isinstance(wcr_prov, Mapping):
            containers.append(wcr_prov)

    all_self: Set[str] = set()
    for container in containers:
        for key in (
            "raw_tactile_sha256",
            "content_sha256",
            "claimed_raw_tactile_sha256",
            "metadata_raw_tactile_sha256",
            "manifest_raw_tactile_sha256",
        ):
            s = normalize_sha(container.get(key))
            if s:
                all_self.add(s)
        multi = container.get("claimed_raw_tactile_shas")
        if isinstance(multi, (list, tuple, set, frozenset)):
            for item in multi:
                s = normalize_sha(item)
                if s:
                    all_self.add(s)

    primary_sha = normalize_sha(record.get("raw_tactile_sha256"))
    if not primary_sha and len(all_self) == 1:
        primary_sha = next(iter(all_self))
    has_mismatch = bool(record.get("_raw_sha_mismatch")) or (len(all_self) > 1) or (
        bool(primary_sha) and any(s != primary_sha for s in all_self)
    )
    return primary_sha, all_self, has_mismatch


def extract_parent_shas(record: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return all normalized parent/source SHA-256 hashes declared for a derivative record."""
    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else None
    out: List[str] = []
    seen: Set[str] = set()
    for container in (record, prov):
        if container is None:
            continue
        for key in _PARENT_SHA_KEYS:
            val = container.get(key)
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    s = normalize_sha(item)
                    if s and s not in seen:
                        seen.add(s)
                        out.append(s)
            else:
                s = normalize_sha(val)
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
    return tuple(out)


def extract_parent_episode_id(record: Mapping[str, Any]) -> str:
    """Return parent/source episode ID if this record is a derivative view."""
    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else None
    for container in (record, prov):
        if container is None:
            continue
        for key in _PARENT_EPISODE_ID_KEYS:
            val = str(container.get(key) or "").strip()
            if val:
                return val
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


def _short_batch_label(batch_id: str) -> str:
    """Extract a readable short suffix (e.g. ``SOFT-FRESH-R2``) from a canonical batch ID."""
    parts = [p for p in str(batch_id or "").strip().split("-") if p]
    if len(parts) >= 3:
        return "-".join(parts[-3:])
    return str(batch_id or "UNKNOWN_BATCH")


def analyze_cluster_structure(
    records: Sequence[Mapping[str, Any]],
    cluster_info: Mapping[str, Any],
    *,
    class_names: Sequence[str] = CLASSES_6,
) -> Dict[str, Any]:
    """Dynamically compute cluster concentration and single-cluster CI degeneracy caveats (P1-4).

    Computes exact cluster counts per ``batch_id`` and per ``joint_class``, identifies the
    dominant recalibration batch (e.g. 14/23 clusters inside ``SOFT-FRESH-R2``) and classes
    with only 1 cluster (e.g. 3/6 classes whose per-class recall CIs collapse to a point),
    and generates required statistical validity caveats for both JSON and Markdown reports.
    """
    c_keys = list(cluster_info.get("cluster_keys") or [])
    n_eps = len(records)
    n_clusters = len(set(c_keys))

    batch_clusters: Dict[str, Set[str]] = defaultdict(set)
    batch_eps: Counter[str] = Counter()
    class_clusters: Dict[str, Set[str]] = defaultdict(set)
    class_batches: Dict[str, Set[str]] = defaultdict(set)
    class_eps: Counter[str] = Counter()

    for rec, ck in zip(records, c_keys):
        bid = str(rec.get("batch_id") or "UNKNOWN_BATCH").strip()
        cls = str(rec.get("joint_class") or "").strip()
        batch_clusters[bid].add(ck)
        batch_eps[bid] += 1
        if cls:
            class_clusters[cls].add(ck)
            class_batches[cls].add(bid)
            class_eps[cls] += 1

    ordered_batches = sorted(
        batch_clusters.keys(),
        key=lambda b: (-len(batch_clusters[b]), -batch_eps[b], b),
    )
    clusters_per_batch: Dict[str, Dict[str, Any]] = {}
    for bid in ordered_batches:
        nc = len(batch_clusters[bid])
        clusters_per_batch[bid] = {
            "short_label": _short_batch_label(bid),
            "n_clusters": int(nc),
            "n_episodes": int(batch_eps[bid]),
            "share_of_clusters": round(nc / max(n_clusters, 1), 4),
        }

    dominant_batch: Optional[Dict[str, Any]] = None
    if ordered_batches:
        top_bid = ordered_batches[0]
        top_nc = len(batch_clusters[top_bid])
        dominant_batch = {
            "batch_id": top_bid,
            "short_label": _short_batch_label(top_bid),
            "n_clusters": int(top_nc),
            "total_clusters": int(n_clusters),
            "fraction_str": f"{top_nc}/{n_clusters}",
            "n_episodes": int(batch_eps[top_bid]),
        }

    ordered_classes = [c for c in class_names if c in class_eps] + sorted(
        c for c in class_eps if c not in class_names
    )
    clusters_per_class: Dict[str, Dict[str, Any]] = {}
    single_cluster_classes: List[str] = []
    for cls in ordered_classes:
        nc = len(class_clusters[cls])
        nb = len(class_batches[cls])
        is_single = nc == 1
        if is_single:
            single_cluster_classes.append(cls)
        clusters_per_class[cls] = {
            "n_clusters": int(nc),
            "n_batches": int(nb),
            "n_episodes": int(class_eps[cls]),
            "single_cluster_ci_degenerate": bool(is_single),
        }

    total_classes = len(ordered_classes)
    n_single_classes = len(single_cluster_classes)
    n_batches = len(batch_clusters)
    grouping_basis = dict(cluster_info.get("grouping_basis_counts") or {})
    hist_non_ind = bool(cluster_info.get("historical_non_independent_specimen_ids_flagged", False))

    caveat_statements: List[str] = [
        (
            f"{n_eps} validation episodes form {n_clusters} (batch_id, calibration_id) clusters "
            f"across {n_batches} unique batches."
        ),
    ]
    if dominant_batch is not None:
        caveat_statements.append(
            f"{dominant_batch['n_clusters']} of the {n_clusters} clusters "
            f"({dominant_batch['fraction_str']}) are recalibrations inside "
            f"{dominant_batch['short_label']} ({dominant_batch['batch_id']}, "
            f"{dominant_batch['n_episodes']} episodes)."
        )
    caveat_statements.append(
        f"{n_single_classes} of the {total_classes} classes "
        f"({n_single_classes}/{total_classes}: {', '.join(single_cluster_classes) if single_cluster_classes else 'none'}) "
        f"have only one cluster, so their per-class recall CIs collapse to a point."
    )
    caveat_statements.append(
        "The 95% cluster bootstrap CIs reflect variation within sessions (across calibration "
        "resets), NOT across independent batches."
    )
    caveat_statements.append(
        "Historical clusters are (batch_id, calibration_id) groups, NOT verified physical specimens."
    )

    return {
        "n_episodes": int(n_eps),
        "n_clusters": int(n_clusters),
        "n_batches": int(n_batches),
        "grouping_basis_counts": grouping_basis,
        "historical_clusters_are_batch_calibration_groups_not_verified_specimens": bool(
            hist_non_ind or grouping_basis.get("batch_calibration", 0) > 0
        ),
        "cis_reflect_within_session_not_cross_batch_variation": True,
        "dominant_batch": dominant_batch,
        "clusters_per_batch": clusters_per_batch,
        "clusters_per_class": clusters_per_class,
        "single_cluster_classes": single_cluster_classes,
        "single_cluster_class_count": int(n_single_classes),
        "total_classes": int(total_classes),
        "single_cluster_class_fraction_str": f"{n_single_classes}/{total_classes}",
        "caveat_statements": caveat_statements,
        "summary": " ".join(caveat_statements),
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


def _extract_sticky_reserved_from_rule(
    existing_rule: Optional[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Set[str], Set[str], Set[str]]:
    """Validate and extract previously reserved prospective records from an existing rule JSON."""
    if existing_rule is None:
        return [], set(), set(), set()
    if not isinstance(existing_rule, Mapping):
        raise ValueError("Existing prospective_reservation_rule must be a JSON object.")
    schema = existing_rule.get("schema")
    if schema != PROSPECTIVE_RULE_SCHEMA:
        raise ValueError(
            f"Corrupt or wrong-schema prospective_reservation_rule: got schema={schema!r}, "
            f"expected {PROSPECTIVE_RULE_SCHEMA!r}"
        )
    prev_assignments = existing_rule.get("assignments")
    if prev_assignments is not None and not isinstance(prev_assignments, list):
        raise ValueError("Corrupt prospective_reservation_rule: 'assignments' must be a list.")

    sticky_records: List[Dict[str, Any]] = []
    sticky_raw_shas: Set[str] = set()
    sticky_active_shas: Set[str] = set()
    sticky_ep_ids: Set[str] = set()

    for sha in existing_rule.get("reserved_raw_tactile_shas") or ():
        s = normalize_sha(sha)
        if s:
            sticky_raw_shas.add(s)
    for sha in existing_rule.get("reserved_active_contact_shas") or ():
        s = normalize_sha(sha)
        if s:
            sticky_active_shas.add(s)
    for eid in existing_rule.get("reserved_episode_ids") or ():
        e = str(eid or "").strip()
        if e:
            sticky_ep_ids.add(e)

    seen_keys: Set[Tuple[str, str, str]] = set()
    for rec in prev_assignments or ():
        if not isinstance(rec, Mapping):
            continue
        if rec.get("assigned_split") != PROSPECTIVE_SPLIT_NAME:
            continue
        r_copy = dict(rec)
        r_sha = normalize_sha(r_copy.get("raw_tactile_sha256"))
        a_sha = extract_active_contact_sha(r_copy)
        ep_id = str(r_copy.get("episode_id") or "").strip()
        bid_s = str(r_copy.get("batch_id") or "").strip()
        if r_sha:
            sticky_raw_shas.add(r_sha)
        if a_sha:
            sticky_active_shas.add(a_sha)
        if ep_id and bid_s:
            sticky_ep_ids.add(f"{bid_s}::{ep_id}")
        key = (r_sha, "", "") if r_sha else ("", bid_s, ep_id)
        if key not in seen_keys:
            seen_keys.add(key)
            sticky_records.append(r_copy)

    # Also recover any SHAs listed only inside prospective_groups
    groups = existing_rule.get("prospective_groups")
    if isinstance(groups, Mapping):
        for gkey, grp in groups.items():
            if not isinstance(grp, Mapping):
                continue
            for sha in grp.get("episode_shas") or ():
                s = normalize_sha(sha)
                if not s:
                    continue
                sticky_raw_shas.add(s)
                if not any(normalize_sha(r.get("raw_tactile_sha256")) == s for r in sticky_records):
                    bid = str(grp.get("batch_id") or "UNKNOWN_BATCH").strip()
                    bak = str(grp.get("bakery") or "UNKNOWN_BAKERY").strip()
                    op = str(grp.get("operator") or "UNKNOWN_OPERATOR").strip()
                    dm = str(grp.get("device_mode") or "UNKNOWN_MODE").strip()
                    sticky_records.append({
                        "episode_id": f"sticky_{s[:12]}",
                        "raw_tactile_sha256": s,
                        "active_contact_tactile_sha256": "",
                        "parent_raw_tactile_sha256": "",
                        "batch_id": bid,
                        "bakery": bak,
                        "operator": op,
                        "device_mode": dm,
                        "physical_specimen_id": "",
                        "recorded_utc": "",
                        "assigned_split": PROSPECTIVE_SPLIT_NAME,
                        "reasons": sorted(set(grp.get("reasons") or ()) | {"sticky_previously_reserved"}),
                        "group_key": str(grp.get("group_key") or gkey),
                        "group_tuple": [bid, bak, op, dm],
                    })

    return sticky_records, sticky_raw_shas, sticky_active_shas, sticky_ep_ids


def _build_prospective_groups_and_indices(
    assignments: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str], List[str], List[str], List[str]]:
    prospective_groups: Dict[str, Dict[str, Any]] = {}
    reserved_raw_shas: Set[str] = set()
    reserved_active_shas: Set[str] = set()
    reserved_batch_ids: Set[str] = set()
    reserved_ep_ids: Set[str] = set()

    for rec in assignments:
        if rec.get("assigned_split") != PROSPECTIVE_SPLIT_NAME:
            continue
        batch_id = str(rec.get("batch_id") or "UNKNOWN_BATCH").strip()
        bakery = str(rec.get("bakery") or "UNKNOWN_BAKERY").strip()
        operator = str(rec.get("operator") or "UNKNOWN_OPERATOR").strip()
        device_mode = str(rec.get("device_mode") or "UNKNOWN_MODE").strip()
        group_key = str(rec.get("group_key") or f"{batch_id}|{bakery}|{operator}|{device_mode}")
        sha = normalize_sha(rec.get("raw_tactile_sha256"))
        active_sha = extract_active_contact_sha(rec)
        ep_id = str(rec.get("episode_id") or "").strip()

        if sha:
            reserved_raw_shas.add(sha)
        if active_sha:
            reserved_active_shas.add(active_sha)
        if batch_id and batch_id != "UNKNOWN_BATCH":
            reserved_batch_ids.add(batch_id)
        if ep_id and batch_id:
            reserved_ep_ids.add(f"{batch_id}::{ep_id}")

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
        if sha and sha not in grp["episode_shas"]:
            grp["episode_shas"].append(sha)
        sid = str(rec.get("physical_specimen_id") or "").strip()
        if sid:
            grp["specimen_ids"].append(sid)
        grp["reasons"].update(str(r) for r in (rec.get("reasons") or ()))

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

    return (
        serialized_groups,
        sorted(reserved_raw_shas),
        sorted(reserved_active_shas),
        sorted(reserved_batch_ids),
        sorted(reserved_ep_ids),
    )


def reserve_prospective_batches(
    episodes: Sequence[Mapping[str, Any]],
    historical_manifest_shas: AbstractSet[str],
    cutoff_utc: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    *,
    historical_batch_ids: Optional[AbstractSet[str]] = None,
    forbidden_holdout_shas: Optional[AbstractSet[str]] = None,
    existing_rule: Optional[Mapping[str, Any]] = None,
    existing_rule_path: Optional[Path | str] = None,
    historical_manifest_p6_sha256: str = EXPECTED_P6_SHA256,
) -> Dict[str, Any]:
    """Fail-closed reservation of Jan 1-3, 2027, unknown-SHA, invalid-timestamp, and derivative episodes.

    Fail-closed rule:
      An episode may be ``historical_locked`` ONLY IF:
        1. Its own computed ``raw_tactile_sha256`` is present in ``historical_manifest_shas``
           (the locked ``f5e872b4`` WS-B manifest) with NO mismatch against any claimed SHA
           (parent/lineage fields may ONLY add restrictions, NEVER grant historical eligibility), AND
        2. Its timestamp is present, valid, parseable (ISO-8601 or Unix epoch s/ms),
           and strictly ``< cutoff_utc`` (default ``2027-01-01T00:00:00Z``), AND
        3. Its ``batch_id`` is present in ``historical_batch_ids``, AND
        4. Neither it nor any parent/ancestor was previously reserved (sticky) or reserved
           in the current run.

      Every other episode (missing/unknown SHA, claimed-vs-computed SHA mismatch,
      missing/empty/unparseable/NaN/invalid timestamp, timestamp >= cutoff, unseen batch_id,
      derivative of a reserved parent, or previously reserved episode) is AUTOMATICALLY assigned
      to ``prospective_eval_jan1_3`` (NEVER to ``train``), grouped by
      ``(batch_id, bakery, operator, device_mode[4F|native_2F])``.

      Reservations are sticky across reruns: passing ``existing_rule`` or
      ``existing_rule_path`` retains all previously reserved episodes so a later run into
      the same output directory never drops prior reservations.
    """
    cutoff_dt = parse_utc_timestamp(cutoff_utc)
    if cutoff_dt is None:
        raise ValueError(f"Invalid cutoff_utc ISO-8601 timestamp: {cutoff_utc!r}")

    loaded_existing: Optional[Mapping[str, Any]] = existing_rule
    if loaded_existing is None and existing_rule_path is not None:
        erp = Path(existing_rule_path)
        if erp.exists():
            try:
                loaded_existing = json.loads(erp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Corrupt existing prospective_reservation_rule at {erp}: {exc}") from exc

    (
        sticky_records,
        sticky_raw_shas,
        sticky_active_shas,
        sticky_ep_ids,
    ) = _extract_sticky_reserved_from_rule(loaded_existing)
    sticky_all_shas = sticky_raw_shas | sticky_active_shas

    hist_shas = frozenset(normalize_sha(s) for s in historical_manifest_shas if normalize_sha(s))

    if forbidden_holdout_shas:
        all_check_shas: List[str] = []
        for ep in episodes:
            _, all_self_shas, _ = extract_claimed_raw_shas(ep)
            a_sha = extract_active_contact_sha(ep)
            all_check_shas.extend(sorted(all_self_shas))
            if a_sha:
                all_check_shas.append(a_sha)
            all_check_shas.extend(extract_parent_shas(ep))
        assert_no_holdout_leakage(
            all_check_shas,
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
    ep_parent_shas_list: List[Tuple[str, ...]] = []
    ep_parent_id_list: List[str] = []

    # Pass 1: evaluate every episode fail-closed
    for idx, ep in enumerate(episodes):
        sha, all_self_shas, has_sha_mismatch = extract_claimed_raw_shas(ep)
        active_sha = extract_active_contact_sha(ep)
        parent_shas = extract_parent_shas(ep)
        parent_ep_id = extract_parent_episode_id(ep)
        ep_id = str(ep.get("episode_id") or f"ep_{idx:04d}").strip()
        batch_id = str(ep.get("batch_id") or "UNKNOWN_BATCH").strip()
        bakery = _extract_bakery(ep)
        operator = _extract_operator(ep)
        device_mode = infer_device_mode(ep)
        utc_raw = extract_episode_utc_raw(ep)
        ep_dt = parse_utc_timestamp(utc_raw)
        utc_str = (
            ep_dt.isoformat().replace("+00:00", "Z")
            if ep_dt is not None
            else ("" if utc_raw is None else str(utc_raw).strip())
        )

        reasons: List[str] = []

        # 1. Historical manifest SHA check: ONLY the episode's own verified content SHA
        #    may grant historical eligibility. Parent/lineage claims may ONLY add restrictions.
        self_in_hist = bool(sha) and (not has_sha_mismatch) and (sha in hist_shas)
        if has_sha_mismatch:
            reasons.append("claimed_raw_tactile_sha256_mismatch")
        if not sha:
            reasons.append("missing_raw_tactile_sha256")
        elif not self_in_hist:
            reasons.append("sha_absent_from_historical_manifest")

        # 2. Timestamp check (fail closed on missing, empty, unparseable, NaN/invalid, or >= cutoff)
        if utc_raw is None or (isinstance(utc_raw, str) and not utc_raw.strip()):
            reasons.append("missing_or_empty_recorded_utc")
        elif ep_dt is None:
            reasons.append("unparseable_or_invalid_recorded_utc")
        elif ep_dt >= cutoff_dt:
            reasons.append("recorded_utc_gte_cutoff")

        # 3. Historical batch_id check
        if not batch_id or batch_id == "UNKNOWN_BATCH" or batch_id not in known_hist_batches:
            reasons.append("batch_id_absent_from_historical_manifest")

        # 4. Sticky previous reservation & reserved-parent check (keyed by SHA, or (batch_id, ep_id) if SHA missing)
        scoped_ep_key = f"{batch_id}::{ep_id}" if (batch_id and ep_id) else ""
        scoped_parent_key = f"{batch_id}::{parent_ep_id}" if (batch_id and parent_ep_id) else ""
        if (
            bool(all_self_shas & sticky_all_shas)
            or (active_sha and active_sha in sticky_all_shas)
            or (not sha and scoped_ep_key and scoped_ep_key in sticky_ep_ids)
        ):
            reasons.append("sticky_previously_reserved")
        if (
            (parent_shas and any(p in sticky_all_shas for p in parent_shas))
            or (not parent_shas and scoped_parent_key and scoped_parent_key in sticky_ep_ids)
        ):
            reasons.append("derivative_of_reserved_parent")

        assigned_split = PROSPECTIVE_SPLIT_NAME if reasons else "historical_locked"
        group_tuple = (batch_id, bakery, operator, device_mode)
        group_key = f"{batch_id}|{bakery}|{operator}|{device_mode}"

        rec_out: Dict[str, Any] = {
            "episode_id": ep_id,
            "raw_tactile_sha256": sha,
            "active_contact_tactile_sha256": active_sha,
            "parent_raw_tactile_sha256": parent_shas[0] if parent_shas else "",
            "batch_id": batch_id,
            "bakery": bakery,
            "operator": operator,
            "device_mode": device_mode,
            "physical_specimen_id": str(ep.get("physical_specimen_id") or ""),
            "recorded_utc": utc_str,
            "assigned_split": assigned_split,
            "reasons": list(dict.fromkeys(reasons)),
            "group_key": group_key,
            "group_tuple": list(group_tuple),
        }
        if ep.get("is_negative_control") or ep.get("is_bread") is False or ep.get("negative_label"):
            rec_out["is_non_bread"] = True
            if ep.get("negative_label"):
                rec_out["negative_label"] = str(ep.get("negative_label"))
        assignments.append(rec_out)
        ep_parent_shas_list.append(parent_shas)
        ep_parent_id_list.append(parent_ep_id)

    # Pass 2: fixed-point propagation — any derivative of a reserved parent is reserved too
    reserved_shas_live: Set[str] = set(sticky_all_shas)
    reserved_ids_live: Set[str] = set(sticky_ep_ids)
    for rec in assignments:
        if rec["assigned_split"] == PROSPECTIVE_SPLIT_NAME:
            if rec["raw_tactile_sha256"]:
                reserved_shas_live.add(rec["raw_tactile_sha256"])
            if rec["active_contact_tactile_sha256"]:
                reserved_shas_live.add(rec["active_contact_tactile_sha256"])
            if rec["batch_id"] and rec["episode_id"]:
                reserved_ids_live.add(f"{rec['batch_id']}::{rec['episode_id']}")

    changed = True
    while changed:
        changed = False
        for rec, p_shas, p_eid in zip(assignments, ep_parent_shas_list, ep_parent_id_list):
            scoped_p_eid = f"{rec['batch_id']}::{p_eid}" if (rec["batch_id"] and p_eid) else ""
            parent_reserved = (
                any(p in reserved_shas_live for p in p_shas)
                or (not p_shas and bool(scoped_p_eid) and scoped_p_eid in reserved_ids_live)
            )
            if parent_reserved:
                if "derivative_of_reserved_parent" not in rec["reasons"]:
                    rec["reasons"].append("derivative_of_reserved_parent")
                if rec["assigned_split"] != PROSPECTIVE_SPLIT_NAME:
                    rec["assigned_split"] = PROSPECTIVE_SPLIT_NAME
                    changed = True
                if rec["raw_tactile_sha256"] and rec["raw_tactile_sha256"] not in reserved_shas_live:
                    reserved_shas_live.add(rec["raw_tactile_sha256"])
                    changed = True
                if (
                    rec["active_contact_tactile_sha256"]
                    and rec["active_contact_tactile_sha256"] not in reserved_shas_live
                ):
                    reserved_shas_live.add(rec["active_contact_tactile_sha256"])
                    changed = True
                scoped_self = f"{rec['batch_id']}::{rec['episode_id']}" if (rec["batch_id"] and rec["episode_id"]) else ""
                if scoped_self and scoped_self not in reserved_ids_live:
                    reserved_ids_live.add(scoped_self)
                    changed = True

    # Pass 3: sticky retention — preserve previously reserved episodes absent from this rerun
    current_raw_shas = {r["raw_tactile_sha256"] for r in assignments if r["raw_tactile_sha256"]}
    current_scoped_ep_ids = {
        (str(r.get("batch_id") or "").strip(), str(r.get("episode_id") or "").strip())
        for r in assignments
        if str(r.get("episode_id") or "").strip()
    }
    sticky_retained_count = 0
    for srec in sticky_records:
        s_sha = normalize_sha(srec.get("raw_tactile_sha256"))
        s_bid = str(srec.get("batch_id") or "").strip()
        s_eid = str(srec.get("episode_id") or "").strip()
        if (s_sha and s_sha in current_raw_shas) or (
            not s_sha and s_eid and (s_bid, s_eid) in current_scoped_ep_ids
        ):
            continue
        merged = dict(srec)
        merged["assigned_split"] = PROSPECTIVE_SPLIT_NAME
        rs = list(dict.fromkeys([str(x) for x in (merged.get("reasons") or ())] + ["sticky_previously_reserved"]))
        merged["reasons"] = rs
        assignments.append(merged)
        sticky_retained_count += 1

    (
        serialized_groups,
        reserved_raw_shas,
        reserved_active_shas,
        reserved_batch_ids,
        reserved_ep_ids,
    ) = _build_prospective_groups_and_indices(assignments)

    prospective_count = sum(1 for a in assignments if a["assigned_split"] == PROSPECTIVE_SPLIT_NAME)
    historical_count = sum(1 for a in assignments if a["assigned_split"] == "historical_locked")

    return {
        "schema": PROSPECTIVE_RULE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff_utc": cutoff_utc,
        "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
        "historical_manifest_revision": HF_REVISION,
        "historical_manifest_p6_sha256": str(historical_manifest_p6_sha256 or ""),
        "historical_manifest_sha_count": len(hist_shas),
        "historical_known_batch_count": len(known_hist_batches),
        "rule_policy": (
            f"Fail-closed: an episode is historical_locked ONLY IF its own computed "
            f"raw_tactile_sha256 is in the locked f5e872b4 manifest (with no mismatch against "
            f"claimed SHAs), its timestamp is valid/parseable and < {cutoff_utc}, its batch_id "
            f"is in the locked manifest, and neither it nor any parent/ancestor was reserved. "
            f"Parent/lineage fields may ONLY add restrictions, never grant eligibility. All other "
            f"episodes are AUTOMATICALLY assigned to {PROSPECTIVE_SPLIT_NAME} (never to train), "
            f"sticky across reruns."
        ),
        "train_eligible_prospective_count": 0,
        "total_episodes_checked": len(assignments),
        "prospective_eval_jan1_3_count": int(prospective_count),
        "historical_locked_count": int(historical_count),
        "sticky_retained_count": int(sticky_retained_count),
        "prospective_group_count": len(serialized_groups),
        "reserved_raw_tactile_shas": reserved_raw_shas,
        "reserved_active_contact_shas": reserved_active_shas,
        "reserved_batch_ids": reserved_batch_ids,
        "reserved_episode_ids": reserved_ep_ids,
        "prospective_groups": serialized_groups,
        "assignments": assignments,
    }


def write_prospective_reservation_rule(
    rule: Mapping[str, Any],
    out_path: Path | str,
) -> Path:
    """Atomically write ``prospective_reservation_rule.json``, preserving prior sticky reservations."""
    target = Path(out_path)
    merged_rule: Dict[str, Any] = dict(rule)

    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"Existing prospective_reservation_rule at {target} is corrupt; refusing to overwrite: {exc}"
            ) from exc
        sticky_records, _, _, _ = _extract_sticky_reserved_from_rule(existing)
        if sticky_records:
            cur_assignments = [dict(a) for a in (merged_rule.get("assignments") or ())]
            cur_by_sha = {
                normalize_sha(a.get("raw_tactile_sha256")): a
                for a in cur_assignments
                if normalize_sha(a.get("raw_tactile_sha256"))
            }
            cur_by_scoped_eid = {
                (str(a.get("batch_id") or "").strip(), str(a.get("episode_id") or "").strip()): a
                for a in cur_assignments
                if str(a.get("episode_id") or "").strip()
            }
            added = 0
            for srec in sticky_records:
                s_sha = normalize_sha(srec.get("raw_tactile_sha256"))
                s_bid = str(srec.get("batch_id") or "").strip()
                s_eid = str(srec.get("episode_id") or "").strip()
                existing_cur = cur_by_sha.get(s_sha) if s_sha else cur_by_scoped_eid.get((s_bid, s_eid))
                if existing_cur is not None:
                    if existing_cur.get("assigned_split") != PROSPECTIVE_SPLIT_NAME:
                        existing_cur["assigned_split"] = PROSPECTIVE_SPLIT_NAME
                    rs = list(
                        dict.fromkeys(
                            [str(x) for x in (existing_cur.get("reasons") or ())]
                            + ["sticky_previously_reserved"]
                        )
                    )
                    existing_cur["reasons"] = rs
                else:
                    m = dict(srec)
                    m["assigned_split"] = PROSPECTIVE_SPLIT_NAME
                    m["reasons"] = list(
                        dict.fromkeys(
                            [str(x) for x in (m.get("reasons") or ())]
                            + ["sticky_previously_reserved"]
                        )
                    )
                    cur_assignments.append(m)
                    added += 1

            (
                serialized_groups,
                reserved_raw_shas,
                reserved_active_shas,
                reserved_batch_ids,
                reserved_ep_ids,
            ) = _build_prospective_groups_and_indices(cur_assignments)
            prospective_count = sum(
                1 for a in cur_assignments if a.get("assigned_split") == PROSPECTIVE_SPLIT_NAME
            )
            historical_count = sum(
                1 for a in cur_assignments if a.get("assigned_split") == "historical_locked"
            )
            merged_rule["assignments"] = cur_assignments
            merged_rule["prospective_groups"] = serialized_groups
            merged_rule["prospective_group_count"] = len(serialized_groups)
            merged_rule["prospective_eval_jan1_3_count"] = int(prospective_count)
            merged_rule["historical_locked_count"] = int(historical_count)
            merged_rule["total_episodes_checked"] = len(cur_assignments)
            merged_rule["sticky_retained_count"] = int(
                merged_rule.get("sticky_retained_count", 0)
            ) + int(added)
            merged_rule["reserved_raw_tactile_shas"] = reserved_raw_shas
            merged_rule["reserved_active_contact_shas"] = reserved_active_shas
            merged_rule["reserved_batch_ids"] = reserved_batch_ids
            merged_rule["reserved_episode_ids"] = reserved_ep_ids

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(merged_rule, indent=2, sort_keys=False) + "\n", encoding="utf-8")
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
    """Summarize non-bread rejection and false-acceptance rates on synthetic Gaussian-noise probes.

    Explicitly marked synthetic and NON-QUALIFYING: must NEVER count toward the YC Section 11
    ``>=90%`` non-bread rejection target or unlock a demo recommendation.
    """
    n = len(probs)
    if n == 0:
        return {
            "evidence_kind": "synthetic_gaussian_noise_probe_non_qualifying",
            "is_synthetic": True,
            "counts_toward_section11_target": False,
            "n_probes": 0,
        }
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
            "synthetic_non_bread_rejection_rate": round(r, 4),
            "synthetic_non_bread_false_acceptance_rate": round(1.0 - r, 4),
            "non_bread_rejection_rate": round(r, 4),
            "non_bread_false_acceptance_rate": round(1.0 - r, 4),
        }

    return {
        "evidence_kind": "synthetic_gaussian_noise_probe_non_qualifying",
        "is_synthetic": True,
        "counts_toward_section11_target": False,
        "note": (
            "SYNTHETIC Gaussian-noise empty-pinch probes ONLY. Does NOT count toward YC "
            "Section 11 >=90% non-bread rejection target and NEVER unlocks a demo recommendation."
        ),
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


# ---------------------------------------------------------------------------
# 7b. Real Raw .npz Non-Bread Discovery, Persistence & Cluster-CI Evaluation (P1-3)
# ---------------------------------------------------------------------------

NEGATIVE_LABEL_PREFIX = "negative|"
NEGATIVE_RECORDING_PREFIX = "NEG-"

# Aligned with origin/ws-c/parity-health-incomplete-release (negative_collection.py)
# and origin/qc/data-quality-monitor (scripts/qc_monitor.py)
NEGATIVE_CATEGORY_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("empty_paper_bag", ("empty_paper_bag", "paper_bag_empty", "empty_bag", "paper_bag")),
    ("empty_pinch", ("empty_pinch", "air_pinch", "no_object", "blank_pinch", "empty_hand")),
    ("finger_on_finger", ("finger_on_finger", "skin_pinch", "self_pinch")),
    ("wooden_table", ("wooden_table", "wood_table", "wood_block", "table_top", "table", "wood")),
    ("laptop", ("laptop", "macbook", "keyboard", "desk")),
    ("mouse_pad", ("mouse_pad", "mousepad")),
    ("plastic_bottle", ("plastic_bottle", "water_bottle", "pet_bottle", "bottle")),
    ("metal_spoon", ("metal_spoon", "steel_spoon", "spoon", "metal")),
    ("folded_towel", ("folded_towel", "towel", "cloth", "rag", "fabric")),
    ("kitchen_sponge", ("kitchen_sponge", "sponge", "dish_sponge")),
    ("tissue_paper", ("tissue_paper", "tissue", "napkin", "paper_towel")),
    ("rubber_silicone", ("rubber_silicone", "silicone", "rubber", "eraser")),
    ("foam", ("fake_foam", "foam", "packaging_foam", "eva_foam", "styrofoam")),
)

_NON_BREAD_FORBIDDEN_BREAD_TOKENS: frozenset[str] = frozenset({
    "bread",
    "baguette",
    "banh_mi",
    "brioche",
    "croissant",
    "sourdough",
    "ciabatta",
    "bun",
    "soft_bun",
    "white_sandwich_bread",
    "loaf",
    "roti",
    "verified_fresh",
    "verified_stale",
    "verified_underproofed",
    "verified_overproofed",
})

_NON_PHYSICAL_PROVENANCE_VALUES: frozenset[str] = frozenset({
    "synthetic",
    "synthetic_fixture",
    "synthetic_gaussian",
    "mock",
    "simulated",
    "recorded_replay",
    "replay",
    "augmented",
    "derived",
    "demo",
})

_PROTECTED_HARD_SURFACE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"hard[_\-\s]?surface", re.IGNORECASE),
    re.compile(r"yc[_\-\s]?hard", re.IGNORECASE),
    re.compile(r"b82b8bfc", re.IGNORECASE),
)

_NON_BREAD_TENSOR_VIEWS: Tuple[str, ...] = ("4F", "simulated_2F_index_middle", "native_2F")


def _slugify_label(raw: Any) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(raw or "").strip().lower()).strip("_")
    return s


def _is_protected_hard_surface_path(path_str: str) -> bool:
    return any(p.search(path_str) for p in _PROTECTED_HARD_SURFACE_PATTERNS)


def _is_synthetic_or_non_physical_record(meta: Mapping[str, Any]) -> Optional[str]:
    """Return a rejection reason if metadata indicates synthetic/non-physical provenance, else None."""
    if bool(meta.get("is_synthetic")) or bool(meta.get("synthetic")):
        return "synthetic_flag_true"
    prov_block = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}
    for key in ("source_provenance", "original_source_provenance", "provenance_type", "evidence_kind"):
        for container in (meta, prov_block):
            val = container.get(key)
            if val is None:
                continue
            s = str(val).strip().lower()
            if not s:
                continue
            if s in _NON_PHYSICAL_PROVENANCE_VALUES or any(
                tok in s for tok in ("synthetic", "mock", "replay", "simulated", "augmented", "derived", "gaussian")
            ):
                return f"non_physical_provenance:{s}"
    return None


def classify_real_non_bread_label(meta: Mapping[str, Any]) -> Optional[str]:
    """Classify a metadata record as a canonical ``negative|<category>`` label, or ``None`` if not non-bread.

    Matches both WS-C (PR #25 ``negative|<surface>``, ``is_negative_control=True``, ``is_bread=False``,
    ``NEG-*`` IDs) and QC monitor (``scripts/qc_monitor.py`` ``NEGATIVE_CATEGORY_PATTERNS``).
    Never classifies bread labels as non-bread.
    """
    neg_lbl = str(meta.get("negative_label") or "").strip().lower()
    if neg_lbl.startswith(NEGATIVE_LABEL_PREFIX):
        surf = _slugify_label(neg_lbl[len(NEGATIVE_LABEL_PREFIX):])
        tokens = set(surf.split("_")) | {surf}
        if surf and not (tokens & _NON_BREAD_FORBIDDEN_BREAD_TOKENS):
            return f"{NEGATIVE_LABEL_PREFIX}{surf}"

    explicit_neg_flag = (
        bool(meta.get("is_negative_control"))
        or (meta.get("is_bread") is False)
        or str(meta.get("episode_id") or "").strip().startswith(NEGATIVE_RECORDING_PREFIX)
        or str(meta.get("negative_recording_id") or "").strip().startswith(NEGATIVE_RECORDING_PREFIX)
    )

    label_candidates = [
        str(meta.get("negative_label") or ""),
        str(meta.get("object_label") or ""),
        str(meta.get("ground_truth_label") or ""),
        str(meta.get("product_identity") or ""),
        str(meta.get("product_id") or ""),
        str(meta.get("surface_label") or ""),
        str(meta.get("label") or ""),
    ]
    # First check explicit negative| prefix on any label field
    for raw in label_candidates:
        s = raw.strip().lower()
        if s.startswith(NEGATIVE_LABEL_PREFIX):
            surf = _slugify_label(s[len(NEGATIVE_LABEL_PREFIX):])
            tokens = set(surf.split("_")) | {surf}
            if surf and not (tokens & _NON_BREAD_FORBIDDEN_BREAD_TOKENS):
                return f"{NEGATIVE_LABEL_PREFIX}{surf}"

    # Reject if any primary label field explicitly names a bread SKU/condition
    primary_slugs = [_slugify_label(x) for x in label_candidates if x and x.strip()]
    for slug in primary_slugs:
        toks = set(slug.split("_")) | {slug}
        if toks & _NON_BREAD_FORBIDDEN_BREAD_TOKENS:
            return None

    # Match QC monitor negative category patterns on label fields (and batch/notes when explicit)
    search_pool = list(primary_slugs)
    if explicit_neg_flag:
        for extra_k in ("batch_id", "notes"):
            val = _slugify_label(meta.get(extra_k) or "")
            if val:
                search_pool.append(val)
    joined = " ".join(search_pool)
    if joined:
        for cat, pats in NEGATIVE_CATEGORY_PATTERNS:
            for pat in pats:
                if pat in joined:
                    return f"{NEGATIVE_LABEL_PREFIX}{cat}"

    if explicit_neg_flag and primary_slugs:
        surf = primary_slugs[0]
        if surf and surf not in ("unknown", "none", "null", "unlabelled"):
            return f"{NEGATIVE_LABEL_PREFIX}{surf}"
    return None


def assign_non_bread_cluster_key(record: Mapping[str, Any]) -> str:
    """Assign a specimen/batch cluster key for a real non-bread recording.

    NEVER counts repeated pinches as independent specimens:
      - If an explicit multi-pinch object/specimen group ID is present
        (``negative_specimen_id``, ``object_instance_id``, ``specimen_group_id``, or a
        non-auto-incrementing ``physical_specimen_id``), groups by ``(batch_or_session, spec_id)``.
      - Otherwise (e.g. WS-C ``NegativeCollectionSession`` where ``physical_specimen_id=None``),
        groups repeated pinches by ``(batch_or_session, negative_label, calibration_id)``.
    """
    batch_or_sess = str(
        record.get("batch_id")
        or record.get("session_id")
        or "UNKNOWN_NB_BATCH"
    ).strip()
    neg_lbl = str(record.get("negative_label") or "negative|unknown").strip().lower()
    cal_id = str(
        record.get("calibration_id")
        or record.get("calibration_version")
        or "UNKNOWN_CAL"
    ).strip()

    for spec_key in ("negative_specimen_id", "object_instance_id", "specimen_group_id"):
        sv = str(record.get(spec_key) or "").strip()
        if sv:
            return f"nb_spec::{batch_or_sess}::{sv}"

    phys_sid = str(record.get("physical_specimen_id") or "").strip()
    if phys_sid and not _HISTORICAL_PER_PINCH_SPEC_RE.search(phys_sid):
        return f"nb_spec::{batch_or_sess}::{phys_sid}"

    return f"nb_grp::{batch_or_sess}::{neg_lbl}::{cal_id}"


def _extract_non_bread_npz_views(
    npz_obj: Any,
    meta: Mapping[str, Any],
    *,
    source_desc: str,
    forbidden_holdout_shas: AbstractSet[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a raw non-bread `.npz` and extract defended/raw tensors separated by device mode."""
    required_keys = ("timestamps_s", "tactile_taxels", "resultant_wrench")
    for rk in required_keys:
        if rk not in npz_obj.files:
            return None, f"corrupt_or_invalid_npz:missing_key:{rk}"
    try:
        ts = np.asarray(npz_obj["timestamps_s"], dtype=np.float64)
        tax = np.asarray(npz_obj["tactile_taxels"])
        wr = np.asarray(npz_obj["resultant_wrench"], dtype=np.float32)
        met = (
            np.asarray(npz_obj["contact_metrics"], dtype=np.float32)
            if "contact_metrics" in npz_obj.files
            else None
        )
    except Exception as exc:
        return None, f"corrupt_or_invalid_npz:read_error:{exc}"

    if ts.ndim != 1 or tax.ndim != 4 or wr.ndim != 3:
        return None, f"corrupt_or_invalid_npz:bad_ndim:ts={ts.ndim},tax={tax.ndim},wr={wr.ndim}"
    t_len, n_f, n_tax, n_ch = tax.shape
    if t_len < 4 or ts.shape[0] != t_len or wr.shape[0] != t_len or wr.shape[1] != n_f or wr.shape[2] != 3:
        return None, f"corrupt_or_invalid_npz:shape_mismatch:tax={tax.shape},wr={wr.shape},ts={ts.shape}"
    if n_f not in (2, 4) or n_tax != 85 or n_ch != 3:
        return None, f"corrupt_or_invalid_npz:unsupported_geometry:n_f={n_f},n_tax={n_tax},n_ch={n_ch}"
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(tax)) and np.all(np.isfinite(wr))):
        return None, "corrupt_or_invalid_npz:non_finite_values"

    # Compute canonical tactile hashes directly from raw arrays and enforce holdout lockout
    raw_sha = compute_raw_tactile_sha256(tax, wr)
    active_sha = compute_active_contact_tactile_sha256(tax, wr)
    check_shas = [raw_sha]
    if active_sha:
        check_shas.append(active_sha)
    meta_sha = normalize_sha(meta.get("raw_tactile_sha256"))
    if meta_sha:
        check_shas.append(meta_sha)
    check_shas.extend(extract_parent_shas(meta))
    assert_no_holdout_leakage(check_shas, forbidden_holdout_shas, context=f"non_bread:{source_desc}")

    fnames = [str(x).strip() for x in (meta.get("finger_names") or []) if str(x).strip()]
    if len(fnames) != n_f:
        return None, f"corrupt_or_invalid_npz:finger_names_mismatch:{len(fnames)}_vs_{n_f}"

    device_mode = "native_2F" if n_f == 2 else "4F"
    views_tensors: Dict[str, Dict[str, np.ndarray]] = {}

    if device_mode == "4F":
        xp4, xs4, xsp4 = extract_v2_feature_tuple(ts, tax, wr, finger_names=fnames, defended=True)
        xp4r, xs4r, xsp4r = extract_v2_feature_tuple(
            ts, tax, wr, finger_names=fnames, defended=False,
            met=met if met is not None and met.ndim == 3 else None,
        )
        views_tensors["4F"] = {
            "Xp_def": xp4, "Xs_def": xs4, "Xsp_def": xsp4,
            "Xp_raw": xp4r, "Xs_raw": xs4r, "Xsp_raw": xsp4r,
        }
        try:
            im_idx = resolve_index_middle_strict(fnames, n_f, ctx=f"non_bread:{raw_sha[:12]}")
            im_names = [fnames[i] for i in im_idx]
            xpi, xsi, xspi = extract_v2_feature_tuple(
                ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=True
            )
            xpir, xsir, xspir = extract_v2_feature_tuple(
                ts, tax[:, im_idx], wr[:, im_idx], finger_names=im_names, defended=False,
                met=met[:, im_idx] if met is not None and met.ndim == 3 else None,
            )
            views_tensors["simulated_2F_index_middle"] = {
                "Xp_def": xpi, "Xs_def": xsi, "Xsp_def": xspi,
                "Xp_raw": xpir, "Xs_raw": xsir, "Xsp_raw": xspir,
            }
        except ValueError:
            pass
    else:
        xp2, xs2, xsp2 = extract_v2_feature_tuple(ts, tax, wr, finger_names=fnames, defended=True)
        xp2r, xs2r, xsp2r = extract_v2_feature_tuple(
            ts, tax, wr, finger_names=fnames, defended=False,
            met=met if met is not None and met.ndim == 3 else None,
        )
        views_tensors["native_2F"] = {
            "Xp_def": xp2, "Xs_def": xs2, "Xsp_def": xsp2,
            "Xp_raw": xp2r, "Xs_raw": xs2r, "Xsp_raw": xsp2r,
        }

    return {
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "n_frames": int(t_len),
        "n_fingers": int(n_f),
        "finger_names": fnames,
        "device_mode": device_mode,
        "views_tensors": views_tensors,
    }, None


_QUARANTINE_PATH_SEGMENTS: frozenset[str] = frozenset({
    "quarantine",
    "quarantined",
    "quarantine_rejected",
    "quarantine_review",
})
_EXCLUDED_NON_BREAD_QC_STATUSES: frozenset[str] = frozenset({
    "REJECTED",
    "REVIEW",
    "QUARANTINE",
    "QUARANTINED",
    "FAILED",
    "INVALID",
    "EXCLUDED",
    "UNDONE",
    "INVALIDATED",
})


def _is_quarantine_or_qc_excluded_non_bread(
    source_desc: str,
    meta: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Return exclusion reason if a non-bread candidate is in a quarantine path or QC rejected/review."""
    path_tokens: List[str] = []
    if source_desc:
        path_tokens.append(str(source_desc))
    if isinstance(meta, Mapping):
        for k in ("npz_file", "meta_file", "source_desc", "source_npz_path", "source_zip_member"):
            v = meta.get(k)
            if v:
                path_tokens.append(str(v))
    for tok in path_tokens:
        for seg in re.split(r"::|/|\\", tok):
            if seg.strip().lower() in _QUARANTINE_PATH_SEGMENTS:
                return "quarantine_path_excluded"

    if not isinstance(meta, Mapping):
        return None

    for k in ("qc_status", "ground_truth_status"):
        st = str(meta.get(k) or "").strip().upper()
        if st in _EXCLUDED_NON_BREAD_QC_STATUSES:
            return f"qc_status_excluded:{st.lower()}"

    dqs = meta.get("data_quality_status")
    if isinstance(dqs, Mapping):
        dqs_st = str(dqs.get("status") or "").strip().upper()
        if dqs_st in _EXCLUDED_NON_BREAD_QC_STATUSES:
            return f"qc_status_excluded:{dqs_st.lower()}"
        if dqs.get("training_eligible") is False:
            return "qc_not_training_eligible"
    elif dqs is not None:
        dqs_st = str(dqs).strip().upper()
        if dqs_st in _EXCLUDED_NON_BREAD_QC_STATUSES:
            return f"qc_status_excluded:{dqs_st.lower()}"

    if meta.get("training_eligible") is False or meta.get("excluded_from_training") is True:
        return "qc_not_training_eligible"

    return None


def _matches_zip_manifest_name(member_name: str, manifest_basename: str) -> bool:
    """Exact basename match inside a zip archive (prevents ``negative_manifest.json`` matching ``manifest.json``)."""
    return member_name == manifest_basename or member_name.endswith("/" + manifest_basename)


def load_persisted_non_bread_registry(
    registry_path: Path | str,
    tensor_cache_path: Optional[Path | str] = None,
    *,
    forbidden_holdout_shas: AbstractSet[str] = frozenset(),
    return_purged_count: bool = False,
) -> Any:
    """Load persisted real non-bread records + cached tensors across incremental QC runs.

    Purges any persisted records located in quarantine paths or marked QC rejected/review/ineligible,
    and rebuilds missing cached tensors from either loose ``source_npz_path`` or stored zip member
    locations (``source_zip_path`` + ``source_zip_member``).
    """
    rp = Path(registry_path)
    if not rp.exists():
        return ([], {}, 0) if return_purged_count else ([], {})
    raw = json.loads(rp.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema") != NON_BREAD_REGISTRY_SCHEMA:
        raise ValueError(f"Invalid non_bread_registry schema at {rp}: {raw.get('schema') if isinstance(raw, Mapping) else type(raw)}")

    records = [dict(r) for r in (raw.get("recordings") or ()) if isinstance(r, Mapping)]
    assert_no_holdout_leakage(
        (r.get("raw_tactile_sha256") for r in records),
        forbidden_holdout_shas,
        context=f"persisted_non_bread_registry:{rp}",
    )

    cached_by_sha: Dict[str, Dict[str, Dict[str, np.ndarray]]] = defaultdict(dict)
    cp = Path(tensor_cache_path) if tensor_cache_path is not None else rp.with_name("non_bread_tensor_cache.npz")
    if cp.exists():
        with np.load(cp, allow_pickle=True) as cd:
            for vname in _NON_BREAD_TENSOR_VIEWS:
                sha_k = f"{vname}__shas"
                if sha_k not in cd.files:
                    continue
                shas = [normalize_sha(s) for s in cd[sha_k].tolist()]
                assert_no_holdout_leakage(shas, forbidden_holdout_shas, context=f"non_bread_cache:{vname}")
                for i, sha in enumerate(shas):
                    cached_by_sha[sha][vname] = {
                        tk: np.array(cd[f"{vname}__{tk}"][i], dtype=np.float32)
                        for tk in ("Xp_def", "Xs_def", "Xsp_def", "Xp_raw", "Xs_raw", "Xsp_raw")
                    }

    # Filter out quarantined / QC-rejected persisted entries and re-hydrate missing cache entries
    hydrated_records: List[Dict[str, Any]] = []
    purged_count = 0
    kept_shas: Set[str] = set()
    for rec in records:
        sha = normalize_sha(rec.get("raw_tactile_sha256"))
        if not sha:
            purged_count += 1
            continue
        q_reason = _is_quarantine_or_qc_excluded_non_bread(
            str(rec.get("source_desc") or rec.get("source_npz_path") or ""), rec
        )
        if q_reason is not None:
            cached_by_sha.pop(sha, None)
            purged_count += 1
            continue
        if sha not in cached_by_sha:
            src_p = str(rec.get("source_npz_path") or "").strip()
            zip_p = str(rec.get("source_zip_path") or "").strip()
            zip_mem = str(rec.get("source_zip_member") or "").strip()
            if (not zip_p or not zip_mem) and "::" in str(rec.get("source_desc") or ""):
                cand_zp, cand_mem = str(rec["source_desc"]).split("::", 1)
                if cand_zp.lower().endswith(".zip"):
                    zip_p = zip_p or cand_zp
                    zip_mem = zip_mem or cand_mem
            if src_p and Path(src_p).exists():
                try:
                    with np.load(src_p) as npz_d:
                        parsed, err = _extract_non_bread_npz_views(
                            npz_d, rec, source_desc=str(src_p), forbidden_holdout_shas=forbidden_holdout_shas
                        )
                    if parsed is not None and err is None:
                        cached_by_sha[sha] = parsed["views_tensors"]
                except HoldoutLeakageError:
                    raise
                except Exception:
                    continue
            elif zip_p and zip_mem and Path(zip_p).is_file():
                try:
                    with zipfile.ZipFile(zip_p, "r") as zf:
                        if zip_mem in set(zf.namelist()):
                            raw_bytes = zf.read(zip_mem)
                            with np.load(io.BytesIO(raw_bytes)) as npz_d:
                                parsed, err = _extract_non_bread_npz_views(
                                    npz_d,
                                    rec,
                                    source_desc=f"{zip_p}::{zip_mem}",
                                    forbidden_holdout_shas=forbidden_holdout_shas,
                                )
                            if parsed is not None and err is None:
                                cached_by_sha[sha] = parsed["views_tensors"]
                except HoldoutLeakageError:
                    raise
                except Exception:
                    continue
        if sha in cached_by_sha:
            hydrated_records.append(rec)
            kept_shas.add(sha)

    cleaned_cache = {s: v for s, v in cached_by_sha.items() if s in kept_shas}
    if return_purged_count:
        return hydrated_records, cleaned_cache, purged_count
    return hydrated_records, cleaned_cache


def save_persisted_non_bread_registry(
    bundle: Mapping[str, Any],
    registry_path: Path | str,
    tensor_cache_path: Optional[Path | str] = None,
) -> Tuple[Path, Path]:
    """Atomically persist discovered real non-bread recordings & extracted tensors."""
    rp = Path(registry_path)
    cp = Path(tensor_cache_path) if tensor_cache_path is not None else rp.with_name("non_bread_tensor_cache.npz")
    rp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)

    recordings = list(bundle.get("recordings") or ())
    tensors_by_sha: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]] = bundle.get("tensors_by_sha") or {}

    reg_payload = {
        "schema": NON_BREAD_REGISTRY_SCHEMA,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_valid_episodes": len(recordings),
        "n_clusters": len({r.get("cluster_key") for r in recordings if r.get("cluster_key")}),
        "recordings": recordings,
    }
    tmp_r = rp.with_name(f".{rp.name}.tmp.{os.getpid()}")
    tmp_r.write_text(json.dumps(reg_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_r, rp)

    arrays_to_save: Dict[str, Any] = {}
    for vname in _NON_BREAD_TENSOR_VIEWS:
        v_shas: List[str] = []
        v_buckets: Dict[str, List[np.ndarray]] = {
            tk: [] for tk in ("Xp_def", "Xs_def", "Xsp_def", "Xp_raw", "Xs_raw", "Xsp_raw")
        }
        for rec in recordings:
            sha = normalize_sha(rec.get("raw_tactile_sha256"))
            vt = tensors_by_sha.get(sha, {}).get(vname)
            if vt is None:
                continue
            v_shas.append(sha)
            for tk in v_buckets:
                v_buckets[tk].append(np.asarray(vt[tk], dtype=np.float32))
        if v_shas:
            arrays_to_save[f"{vname}__shas"] = np.array(v_shas, dtype=object)
            for tk, lst in v_buckets.items():
                arrays_to_save[f"{vname}__{tk}"] = np.stack(lst, axis=0).astype(np.float32)

    tmp_c = cp.with_name(f".{cp.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp_c, **arrays_to_save)
    os.replace(tmp_c, cp)
    return rp, cp


def discover_real_non_bread_recordings(
    search_dirs: Sequence[Path | str],
    *,
    forbidden_holdout_shas: AbstractSet[str],
    existing_registry_path: Optional[Path | str] = None,
    existing_tensor_cache_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Discover and validate genuine raw `.npz` non-bread recordings (loose files, nested dirs, shift zips).

    Matches WS-C (`negative_manifest.json`, `<NEG-*>.npz` + `<NEG-*>_meta.json`, `negative|<surface>`)
    and QC monitor (`manifest.json`, `NEGATIVE_CATEGORY_PATTERNS`).
    Strictly rejects synthetic/non-physical provenance, summary-only telemetry, corrupt `.npz`,
    unlabelled files, and protected hard-surface sessions. Persists/merges with any existing
    `non_bread_registry.json` so incremental QC runs never silently drop prior negatives.
    """
    persisted_recs: List[Dict[str, Any]] = []
    tensors_by_sha: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    purged_persisted_count = 0
    if existing_registry_path is not None and Path(existing_registry_path).exists():
        persisted_recs, tensors_by_sha, purged_persisted_count = load_persisted_non_bread_registry(
            existing_registry_path,
            existing_tensor_cache_path,
            forbidden_holdout_shas=forbidden_holdout_shas,
            return_purged_count=True,
        )

    by_sha: Dict[str, Dict[str, Any]] = {}
    for rec in persisted_recs:
        sha = normalize_sha(rec.get("raw_tactile_sha256"))
        if sha:
            by_sha[sha] = dict(rec)

    rejected_files: List[Dict[str, str]] = []
    newly_discovered = 0

    def _process_candidate(
        *,
        source_desc: str,
        meta: Optional[Mapping[str, Any]],
        open_npz: Callable[[], Any],
        source_npz_path: Optional[str] = None,
        source_zip_path: Optional[str] = None,
        source_zip_member: Optional[str] = None,
    ) -> None:
        nonlocal newly_discovered
        if _is_protected_hard_surface_path(source_desc):
            rejected_files.append({"path": source_desc, "reason": "protected_hard_surface_session_excluded"})
            return
        if meta is None or not isinstance(meta, Mapping):
            rejected_files.append({"path": source_desc, "reason": "unlabelled_file"})
            return

        # Enforce metadata-level holdout lockout BEFORE any quarantine/label skip
        if forbidden_holdout_shas:
            meta_check_shas: List[str] = []
            _, self_shas_m, _ = extract_claimed_raw_shas(meta)
            meta_check_shas.extend(sorted(self_shas_m))
            act_m = extract_active_contact_sha(meta)
            if act_m:
                meta_check_shas.append(act_m)
            meta_check_shas.extend(extract_parent_shas(meta))
            if meta_check_shas:
                assert_no_holdout_leakage(
                    meta_check_shas,
                    forbidden_holdout_shas,
                    context=f"non_bread_meta:{source_desc}",
                )

        # Exclude WS-C quarantine paths (quarantine/rejected, quarantine/review) and QC rejected/review
        q_reason = _is_quarantine_or_qc_excluded_non_bread(source_desc, meta)
        if q_reason is not None:
            rejected_files.append({"path": source_desc, "reason": q_reason})
            return

        synth_reason = _is_synthetic_or_non_physical_record(meta)
        neg_lbl = classify_real_non_bread_label(meta)
        if neg_lbl is None:
            # Check if file had NO label at all vs is a bread episode
            has_any_label = any(
                str(meta.get(k) or "").strip()
                for k in (
                    "object_label", "ground_truth_label", "product_identity",
                    "product_id", "joint_class", "negative_label", "label",
                )
            )
            if not has_any_label:
                rejected_files.append({"path": source_desc, "reason": "unlabelled_file"})
            return
        if synth_reason is not None:
            rejected_files.append({"path": source_desc, "reason": f"synthetic_or_non_physical:{synth_reason}"})
            return

        # Reject summary-only or missing raw arrays
        try:
            with open_npz() as npz_d:
                parsed, err = _extract_non_bread_npz_views(
                    npz_d,
                    meta,
                    source_desc=source_desc,
                    forbidden_holdout_shas=forbidden_holdout_shas,
                )
        except HoldoutLeakageError:
            raise
        except Exception as exc:
            rejected_files.append({"path": source_desc, "reason": f"corrupt_or_invalid_npz:{exc}"})
            return

        if err is not None or parsed is None:
            rejected_files.append({"path": source_desc, "reason": err or "corrupt_or_invalid_npz"})
            return

        sha = parsed["raw_tactile_sha256"]
        if sha in by_sha and sha in tensors_by_sha:
            return  # Deduplicated across reruns / archives

        dqs_raw = meta.get("data_quality_status")
        qc_st = str(
            meta.get("qc_status")
            or (dqs_raw.get("status") if isinstance(dqs_raw, Mapping) else dqs_raw)
            or ""
        ).strip()
        rec_out: Dict[str, Any] = {
            "episode_id": str(
                meta.get("episode_id")
                or meta.get("negative_recording_id")
                or Path(source_desc).stem
            ).strip(),
            "raw_tactile_sha256": sha,
            "active_contact_tactile_sha256": parsed["active_contact_tactile_sha256"],
            "negative_label": neg_lbl,
            "is_bread": False,
            "is_negative_control": True,
            "source_provenance": str(meta.get("source_provenance") or "original_physical"),
            "qc_status": qc_st,
            "training_eligible": meta.get("training_eligible", True),
            "batch_id": str(meta.get("batch_id") or meta.get("session_id") or "UNKNOWN_NB_BATCH").strip(),
            "session_id": str(meta.get("session_id") or "").strip(),
            "calibration_id": str(meta.get("calibration_id") or meta.get("calibration_version") or "UNKNOWN_CAL").strip(),
            "bakery": _extract_bakery(meta),
            "operator": _extract_operator(meta),
            "physical_specimen_id": str(meta.get("physical_specimen_id") or "").strip(),
            "negative_specimen_id": str(
                meta.get("negative_specimen_id")
                or meta.get("object_instance_id")
                or meta.get("specimen_group_id")
                or ""
            ).strip(),
            "recorded_utc": extract_episode_utc_str(meta),
            "n_fingers": parsed["n_fingers"],
            "finger_names": parsed["finger_names"],
            "device_mode": parsed["device_mode"],
            "n_frames": parsed["n_frames"],
            "source_desc": source_desc,
            "source_npz_path": source_npz_path or "",
            "source_zip_path": source_zip_path or "",
            "source_zip_member": source_zip_member or "",
        }
        rec_out["cluster_key"] = assign_non_bread_cluster_key(rec_out)
        by_sha[sha] = rec_out
        tensors_by_sha[sha] = parsed["views_tensors"]
        newly_discovered += 1

    for raw_dir in search_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        if _is_protected_hard_surface_path(str(root)):
            rejected_files.append({"path": str(root), "reason": "protected_hard_surface_session_excluded"})
            continue

        covered_npz_paths: Set[Path] = set()

        # 1. Manifest files (negative_manifest.json and manifest.json)
        for man_name in ("negative_manifest.json", "manifest.json"):
            for mp in sorted(root.rglob(man_name)):
                if _is_protected_hard_surface_path(str(mp)):
                    rejected_files.append({"path": str(mp), "reason": "protected_hard_surface_session_excluded"})
                    continue
                try:
                    man = json.loads(mp.read_text(encoding="utf-8"))
                except Exception as exc:
                    rejected_files.append({"path": str(mp), "reason": f"corrupt_manifest:{exc}"})
                    continue
                if not isinstance(man, Mapping):
                    continue
                top_fn = list(man.get("finger_names") or [])
                entries = list(man.get("episodes") or []) + list(man.get("recordings") or [])
                for ep in entries:
                    if not isinstance(ep, Mapping):
                        continue
                    rel_npz = str(ep.get("npz_file") or "").strip()
                    rel_meta = str(ep.get("meta_file") or "").strip()
                    merged_meta = dict(ep)
                    if rel_meta and (mp.parent / rel_meta).exists():
                        try:
                            side_m = json.loads((mp.parent / rel_meta).read_text(encoding="utf-8"))
                            if isinstance(side_m, Mapping):
                                merged_meta = {**side_m, **merged_meta}
                        except Exception:
                            pass
                    if not merged_meta.get("finger_names") and top_fn:
                        merged_meta["finger_names"] = list(top_fn)
                    if not rel_npz:
                        # Manifest entry without an .npz file (summary-only)
                        if classify_real_non_bread_label(merged_meta) is not None:
                            rejected_files.append({
                                "path": f"{mp}::{merged_meta.get('episode_id', 'unknown')}",
                                "reason": "summary_only_telemetry_no_raw_npz",
                            })
                        continue
                    npz_p = (mp.parent / rel_npz).resolve()
                    covered_npz_paths.add(npz_p)
                    if not npz_p.exists():
                        if classify_real_non_bread_label(merged_meta) is not None:
                            rejected_files.append({"path": str(npz_p), "reason": "corrupt_or_invalid_npz:missing_file"})
                        continue
                    # Also check sibling <stem>_meta.json if not already merged
                    sib_meta = npz_p.with_name(f"{npz_p.stem}_meta.json")
                    if sib_meta.exists() and not rel_meta:
                        try:
                            sm = json.loads(sib_meta.read_text(encoding="utf-8"))
                            if isinstance(sm, Mapping):
                                merged_meta = {**sm, **merged_meta}
                        except Exception:
                            pass
                    _process_candidate(
                        source_desc=str(npz_p),
                        meta=merged_meta,
                        open_npz=lambda p=npz_p: np.load(p),
                        source_npz_path=str(npz_p),
                    )

        # 2. Loose / nested .npz files not already covered by a manifest
        for npz_p in sorted(root.rglob("*.npz")):
            rp = npz_p.resolve()
            if rp in covered_npz_paths:
                continue
            if _is_protected_hard_surface_path(str(npz_p)):
                rejected_files.append({"path": str(npz_p), "reason": "protected_hard_surface_session_excluded"})
                continue
            meta_obj: Optional[Dict[str, Any]] = None
            for cand_m in (
                npz_p.with_name(f"{npz_p.stem}_meta.json"),
                npz_p.with_suffix(".json"),
            ):
                if cand_m.exists():
                    try:
                        loaded = json.loads(cand_m.read_text(encoding="utf-8"))
                        if isinstance(loaded, Mapping):
                            meta_obj = dict(loaded)
                            break
                    except Exception:
                        meta_obj = None
            _process_candidate(
                source_desc=str(npz_p),
                meta=meta_obj,
                open_npz=lambda p=npz_p: np.load(p),
                source_npz_path=str(npz_p),
            )

        # 3. Summary-only telemetry files (.jsonl) — explicitly rejected as non-bread evidence
        for jl in sorted(root.rglob("*.jsonl")):
            if _is_protected_hard_surface_path(str(jl)):
                rejected_files.append({"path": str(jl), "reason": "protected_hard_surface_session_excluded"})
            elif jl.name not in ("corrections.jsonl", "negative_collection_events.jsonl"):
                rejected_files.append({"path": str(jl), "reason": "summary_only_telemetry_no_raw_npz"})

        # 4. Shift .zip archives (manifests + loose .npz inside zips)
        for zp in sorted(root.rglob("*.zip")):
            if _is_protected_hard_surface_path(str(zp)):
                rejected_files.append({"path": str(zp), "reason": "protected_hard_surface_session_excluded"})
                continue
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    names = zf.namelist()
                    name_set = set(names)
                    covered_members: Set[str] = set()

                    for man_base in ("negative_manifest.json", "manifest.json"):
                        man_members = [n for n in names if _matches_zip_manifest_name(n, man_base)]
                        for mn in man_members:
                            prefix = mn[: -len(man_base)]
                            try:
                                man = json.loads(zf.read(mn).decode("utf-8"))
                            except Exception:
                                continue
                            if not isinstance(man, Mapping):
                                continue
                            top_fn = list(man.get("finger_names") or [])
                            entries = list(man.get("episodes") or []) + list(man.get("recordings") or [])
                            for ep in entries:
                                if not isinstance(ep, Mapping):
                                    continue
                                merged_meta = dict(ep)
                                rel_meta = str(ep.get("meta_file") or "").lstrip("./")
                                meta_member = f"{prefix}{rel_meta}" if (prefix and rel_meta) else rel_meta
                                if meta_member and meta_member in name_set:
                                    try:
                                        sm = json.loads(zf.read(meta_member).decode("utf-8"))
                                        if isinstance(sm, Mapping):
                                            merged_meta = {**sm, **merged_meta}
                                    except Exception:
                                        pass
                                if not merged_meta.get("finger_names") and top_fn:
                                    merged_meta["finger_names"] = list(top_fn)
                                rel_npz = str(ep.get("npz_file") or "").lstrip("./")
                                if not rel_npz:
                                    continue
                                npz_member = f"{prefix}{rel_npz}" if prefix else rel_npz
                                covered_members.add(npz_member)
                                if npz_member not in name_set:
                                    if classify_real_non_bread_label(merged_meta) is not None:
                                        rejected_files.append({
                                            "path": f"{zp}::{npz_member}",
                                            "reason": "corrupt_or_invalid_npz:missing_zip_member",
                                        })
                                    continue
                                raw_bytes = zf.read(npz_member)
                                _process_candidate(
                                    source_desc=f"{zp}::{npz_member}",
                                    meta=merged_meta,
                                    open_npz=lambda b=raw_bytes: np.load(io.BytesIO(b)),
                                    source_zip_path=str(zp.resolve()),
                                    source_zip_member=npz_member,
                                )

                    for mem in sorted(n for n in names if n.endswith(".npz")):
                        if mem in covered_members:
                            continue
                        stem_no_ext = mem[:-4]
                        meta_obj = None
                        for m_cand in (f"{stem_no_ext}_meta.json", f"{stem_no_ext}.json"):
                            if m_cand in name_set:
                                try:
                                    loaded = json.loads(zf.read(m_cand).decode("utf-8"))
                                    if isinstance(loaded, Mapping):
                                        meta_obj = dict(loaded)
                                        break
                                except Exception:
                                    pass
                        raw_bytes = zf.read(mem)
                        _process_candidate(
                            source_desc=f"{zp}::{mem}",
                            meta=meta_obj,
                            open_npz=lambda b=raw_bytes: np.load(io.BytesIO(b)),
                            source_zip_path=str(zp.resolve()),
                            source_zip_member=mem,
                        )
            except HoldoutLeakageError:
                raise
            except Exception as exc:
                rejected_files.append({"path": str(zp), "reason": f"corrupt_zip:{exc}"})

    ordered_recs = sorted(
        by_sha.values(),
        key=lambda r: (str(r.get("device_mode")), str(r.get("negative_label")), str(r.get("raw_tactile_sha256"))),
    )
    by_mode_counts: Dict[str, Dict[str, Any]] = {}
    for vname in _NON_BREAD_TENSOR_VIEWS:
        v_recs = [r for r in ordered_recs if vname in tensors_by_sha.get(r["raw_tactile_sha256"], {})]
        cids = [r["cluster_key"] for r in v_recs]
        by_mode_counts[vname] = {
            "status": "MEASURED" if v_recs else "BLOCKED",
            "n_episodes": len(v_recs),
            "n_clusters": len(set(cids)),
            "n_batches": len({r.get("batch_id") for r in v_recs}),
            "label_counts": dict(sorted(Counter(r.get("negative_label") for r in v_recs).items())),
        }

    return {
        "status": "MEASURED" if ordered_recs else "BLOCKED",
        "reason": (
            f"Discovered {len(ordered_recs)} genuine raw .npz non-bread episodes across "
            f"{len({r['cluster_key'] for r in ordered_recs})} independent specimen/batch clusters."
            if ordered_recs
            else (
                "P1-3 BLOCKED: No genuine raw .npz non-bread recordings discovered yet. "
                "Synthetic Gaussian-noise probes are non-qualifying and do NOT count toward "
                "YC Section 11 >=90% non-bread rejection or unlock a demo recommendation."
            )
        ),
        "n_valid_episodes": len(ordered_recs),
        "n_clusters": len({r["cluster_key"] for r in ordered_recs}),
        "n_batches": len({r.get("batch_id") for r in ordered_recs}),
        "newly_discovered_count": int(newly_discovered),
        "persisted_prior_count": int(len(persisted_recs)),
        "purged_persisted_count": int(purged_persisted_count),
        "by_device_mode": by_mode_counts,
        "rejected_file_count": len(rejected_files),
        "rejected_files": rejected_files,
        "recordings": ordered_recs,
        "tensors_by_sha": tensors_by_sha,
    }


def evaluate_real_non_bread_for_model(
    predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    preprocessing: str,
    non_bread_bundle: Optional[Mapping[str, Any]],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Evaluate real raw `.npz` non-bread false acceptance & rejection with 95% cluster bootstrap CIs.

    Strictly separates ``4F``, ``simulated_2F_index_middle``, and ``native_2F``, uses the model's
    matching preprocessing (``defended`` vs ``raw``), and clusters by original specimen/batch.
    """
    if not non_bread_bundle or not non_bread_bundle.get("recordings"):
        return {
            "status": "BLOCKED",
            "reason": "No genuine raw .npz non-bread recordings available.",
            "by_device_mode": {
                vname: {"status": "BLOCKED", "n_episodes": 0, "n_clusters": 0}
                for vname in _NON_BREAD_TENSOR_VIEWS
            },
        }

    recordings = list(non_bread_bundle["recordings"])
    tensors_by_sha = non_bread_bundle.get("tensors_by_sha") or {}
    suf = "def" if preprocessing == "defended" else "raw"

    by_mode: Dict[str, Any] = {}
    any_measured = False

    for vname in _NON_BREAD_TENSOR_VIEWS:
        v_recs = [
            r for r in recordings
            if vname in tensors_by_sha.get(r["raw_tactile_sha256"], {})
        ]
        if not v_recs:
            by_mode[vname] = {"status": "BLOCKED", "n_episodes": 0, "n_clusters": 0}
            continue
        any_measured = True
        Xp = np.stack([tensors_by_sha[r["raw_tactile_sha256"]][vname][f"Xp_{suf}"] for r in v_recs], axis=0)
        Xs = np.stack([tensors_by_sha[r["raw_tactile_sha256"]][vname][f"Xs_{suf}"] for r in v_recs], axis=0)
        Xsp = np.stack([tensors_by_sha[r["raw_tactile_sha256"]][vname][f"Xsp_{suf}"] for r in v_recs], axis=0)

        probs, dists, is_ood, thr = predict_fn(Xp, Xs, Xsp)
        sorted_p = np.sort(probs, axis=1)
        cmax = sorted_p[:, -1]
        margin = sorted_p[:, -1] - sorted_p[:, -2] if probs.shape[1] >= 2 else cmax
        ood_b = np.asarray(is_ood, dtype=bool)
        cids = [str(r["cluster_key"]) for r in v_recs]
        ones = np.ones((len(v_recs),), dtype=np.float64)
        ca, W = _build_cluster_bootstrap_weights(cids, n_resamples=n_resamples, seed=seed)

        def _rate_ci(flags: np.ndarray) -> Dict[str, Any]:
            return _cluster_bootstrap_ratio_fast(
                flags.astype(np.float64), ones, ca, W, n_resamples=n_resamples, seed=seed
            )

        chal_rej = ood_b | (cmax < 0.50) | (margin < 0.10)
        per_threshold: Dict[str, Dict[str, Any]] = {}
        for tau in CONFIDENCE_THRESHOLDS:
            rej_t = ood_b | (cmax < tau)
            per_threshold[f"{tau:.2f}"] = {
                "non_bread_rejection_rate": _rate_ci(rej_t),
                "non_bread_false_acceptance_rate": _rate_ci(~rej_t),
            }

        by_label: Dict[str, Any] = {}
        for lbl in sorted({str(r["negative_label"]) for r in v_recs}):
            l_idx = [i for i, r in enumerate(v_recs) if str(r["negative_label"]) == lbl]
            l_cids = [cids[i] for i in l_idx]
            l_ca, l_W = _build_cluster_bootstrap_weights(l_cids, n_resamples=n_resamples, seed=seed)
            l_ones = np.ones((len(l_idx),), dtype=np.float64)
            l_ood = ood_b[l_idx]
            by_label[lbl] = {
                "n_episodes": len(l_idx),
                "n_clusters": len(set(l_cids)),
                "ood_only_rejection_rate": _cluster_bootstrap_ratio_fast(
                    l_ood.astype(np.float64), l_ones, l_ca, l_W, n_resamples=n_resamples, seed=seed
                ),
                "ood_only_false_acceptance_rate": _cluster_bootstrap_ratio_fast(
                    (~l_ood).astype(np.float64), l_ones, l_ca, l_W, n_resamples=n_resamples, seed=seed
                ),
            }

        by_mode[vname] = {
            "status": "MEASURED",
            "preprocessing": preprocessing,
            "n_episodes": len(v_recs),
            "n_clusters": len(set(cids)),
            "n_batches": len({r.get("batch_id") for r in v_recs}),
            "ood_threshold": round(float(thr), 4),
            "ood_only_rejection_rate": _rate_ci(ood_b),
            "ood_only_false_acceptance_rate": _rate_ci(~ood_b),
            "challenge_gate_rejection_rate": _rate_ci(chal_rej),
            "challenge_gate_false_acceptance_rate": _rate_ci(~chal_rej),
            "per_threshold": per_threshold,
            "mean_conf": round(float(np.mean(cmax)), 4),
            "max_conf": round(float(np.max(cmax)), 4),
            "mean_ood_distance": round(float(np.mean(dists)), 4),
            "by_label": by_label,
        }

    return {
        "status": "MEASURED" if any_measured else "BLOCKED",
        "preprocessing": preprocessing,
        "by_device_mode": by_mode,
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
        nb_real_mode = (
            mres.get("non_bread_real", {})
            .get("by_device_mode", {})
            .get(primary_view, {})
        )
        nb_real_measured = nb_real_mode.get("status") == "MEASURED"
        overlap_flagged = bool(mres.get("gen5_overlap_flagged", False))

        # Unconditional comparison: real raw .npz non-bread ONLY (synthetic probes NEVER qualify!)
        u_prod = _pt(ep.get("product_acc"))
        u_fresh = _pt(ep.get("blind_freshness_acc"))
        u_fresh_known = _pt(ep.get("known_sku_freshness_acc"))
        u_six = _pt(ep.get("six_class_acc"))
        u_bret = _pt(ep.get("ood_only_bread_retention"))
        u_nbrej = _pt(nb_real_mode.get("ood_only_rejection_rate")) if nb_real_measured else None

        u_checks = {
            "product_acc": bool(u_prod is not None and u_prod >= t_prod),
            "freshness_acc": bool(u_fresh is not None and u_fresh >= t_fresh),
            "six_class_acc": bool(u_six is not None and u_six >= t_six),
            "non_bread_rejection": bool(nb_real_measured and u_nbrej is not None and u_nbrej >= t_nbrej),
            "bread_retention": bool(u_bret is not None and u_bret >= t_bret),
        }
        u_all_pass = all(u_checks.values())

        # Accepted-only comparison across all confidence thresholds [0.50..0.90] + OOD gate
        accepted_by_threshold: List[Dict[str, Any]] = []
        best_accepted: Optional[Dict[str, Any]] = None
        real_per_thr = nb_real_mode.get("per_threshold", {}) if nb_real_measured else {}
        for row in curve:
            a_prod = _pt(row.get("accepted_product_acc"))
            a_fresh = _pt(row.get("accepted_blind_freshness_acc"))
            a_six = _pt(row.get("accepted_six_class_acc"))
            a_cov = _pt(row.get("coverage"))
            tau_key = f"{float(row['confidence_threshold']):.2f}"
            a_nbrej = (
                _pt(real_per_thr.get(tau_key, {}).get("non_bread_rejection_rate"))
                if nb_real_measured
                else None
            )
            checks = {
                "product_acc": bool(a_prod is not None and a_prod >= t_prod),
                "freshness_acc": bool(a_fresh is not None and a_fresh >= t_fresh),
                "six_class_acc": bool(a_six is not None and a_six >= t_six),
                "non_bread_rejection": bool(nb_real_measured and a_nbrej is not None and a_nbrej >= t_nbrej),
                "bread_retention": bool(a_cov is not None and a_cov >= t_bret),
            }
            entry = {
                "confidence_threshold": row["confidence_threshold"],
                "coverage": a_cov,
                "product_acc": a_prod,
                "freshness_acc": a_fresh,
                "six_class_acc": a_six,
                "non_bread_rejection": a_nbrej,
                "non_bread_evidence_status": "MEASURED_REAL_NPZ" if nb_real_measured else "BLOCKED_NO_REAL_NON_BREAD_NPZ",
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

        # Certification eligibility requires zero overlap contamination, real non-bread, AND native_2F > 0
        cert_blockers: List[str] = []
        if overlap_flagged:
            cert_blockers.append(
                "Gen 5 pre-cutoff overlap on 358/475 independent_val episodes (not overlap-clean)"
            )
        if not nb_real_measured:
            cert_blockers.append(
                "P1-3 BLOCKED: real raw .npz non-bread recordings unavailable "
                "(synthetic Gaussian-noise probes do not count toward >=90% target)"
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
            "non_bread_evidence_status": "MEASURED_REAL_NPZ" if nb_real_measured else "BLOCKED_NO_REAL_NON_BREAD_NPZ",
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
                    man_names = [n for n in names if _matches_zip_manifest_name(n, "manifest.json")]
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
    """Scan a worker ``--new-data-dir`` for newly landed episodes (loose files, nested dirs, zips).

    Discovers standard ``manifest.json``, WS-C ``negative_manifest.json``, loose ``.npz`` +
    ``_meta.json`` files, and shift ``.zip`` archives while enforcing holdout lockout and
    excluding protected hard-surface sessions.
    """
    root = Path(new_data_dir)
    if not root.exists():
        raise FileNotFoundError(f"New data directory not found: {root}")
    episodes: List[Dict[str, Any]] = []
    seen_shas: Set[str] = set()
    covered_npz: Set[Path] = set()

    def _register_ep(rec_in: Mapping[str, Any], *, ctx: str, npz_path: Optional[Path] = None) -> None:
        rec = dict(rec_in)
        if "n_fingers" not in rec and rec.get("finger_names"):
            rec["n_fingers"] = len(rec["finger_names"])
        check_shas: List[str] = []
        sha = normalize_sha(rec.get("raw_tactile_sha256"))
        if sha:
            check_shas.append(sha)
        act_sha = extract_active_contact_sha(rec)
        if act_sha:
            check_shas.append(act_sha)
        check_shas.extend(extract_parent_shas(rec))
        if check_shas:
            assert_no_holdout_leakage(check_shas, forbidden_holdout_shas, context=ctx)
        if sha:
            if sha in seen_shas:
                return
            seen_shas.add(sha)
        if npz_path is not None and npz_path.exists():
            rec["_npz_path"] = str(npz_path)
            covered_npz.add(npz_path.resolve())
        episodes.append(rec)

    # 1. Manifest files (manifest.json & negative_manifest.json)
    for man_name in ("manifest.json", "negative_manifest.json"):
        for mp in sorted(root.rglob(man_name)):
            if _is_protected_hard_surface_path(str(mp)):
                continue
            man = json.loads(mp.read_text(encoding="utf-8"))
            if not isinstance(man, Mapping):
                continue
            top_fn = list(man.get("finger_names") or [])
            for ep in list(man.get("episodes") or []) + list(man.get("recordings") or []):
                if not isinstance(ep, Mapping):
                    continue
                rec = dict(ep)
                rel_meta = str(rec.get("meta_file") or "")
                if rel_meta and (mp.parent / rel_meta).exists():
                    try:
                        sm = json.loads((mp.parent / rel_meta).read_text(encoding="utf-8"))
                        if isinstance(sm, Mapping):
                            rec = {**sm, **rec}
                    except Exception:
                        pass
                if not rec.get("finger_names") and top_fn:
                    rec["finger_names"] = list(top_fn)
                rel = str(rec.get("npz_file") or "")
                npz_p = (mp.parent / rel) if rel else None
                _register_ep(rec, ctx=f"new_data_dir:{mp}", npz_path=npz_p)

    # 2. Loose .npz + sibling _meta.json / .json not already indexed
    for npz_p in sorted(root.rglob("*.npz")):
        if npz_p.resolve() in covered_npz or _is_protected_hard_surface_path(str(npz_p)):
            continue
        meta_obj: Optional[Dict[str, Any]] = None
        for cand_m in (npz_p.with_name(f"{npz_p.stem}_meta.json"), npz_p.with_suffix(".json")):
            if cand_m.exists():
                try:
                    loaded = json.loads(cand_m.read_text(encoding="utf-8"))
                    if isinstance(loaded, Mapping):
                        meta_obj = dict(loaded)
                        break
                except Exception:
                    pass
        if meta_obj is None:
            continue
        if not normalize_sha(meta_obj.get("raw_tactile_sha256")):
            try:
                with np.load(npz_p) as d:
                    if "tactile_taxels" in d.files and "resultant_wrench" in d.files:
                        meta_obj["raw_tactile_sha256"] = compute_raw_tactile_sha256(
                            d["tactile_taxels"], d["resultant_wrench"]
                        )
                        meta_obj["active_contact_tactile_sha256"] = compute_active_contact_tactile_sha256(
                            d["tactile_taxels"], d["resultant_wrench"]
                        )
            except Exception:
                pass
        _register_ep(meta_obj, ctx=f"new_data_dir:{npz_p}", npz_path=npz_p)

    # 3. Shift .zip archives
    for zp in sorted(root.rglob("*.zip")):
        if _is_protected_hard_surface_path(str(zp)):
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                name_set = set(names)
                for man_base in ("manifest.json", "negative_manifest.json"):
                    for mn in [n for n in names if _matches_zip_manifest_name(n, man_base)]:
                        prefix = mn[: -len(man_base)]
                        try:
                            man = json.loads(zf.read(mn).decode("utf-8"))
                        except Exception:
                            continue
                        if not isinstance(man, Mapping):
                            continue
                        top_fn = list(man.get("finger_names") or [])
                        for ep in list(man.get("episodes") or []) + list(man.get("recordings") or []):
                            if not isinstance(ep, Mapping):
                                continue
                            rec = dict(ep)
                            rel_meta = str(rec.get("meta_file") or "").lstrip("./")
                            mm = f"{prefix}{rel_meta}" if (prefix and rel_meta) else rel_meta
                            if mm and mm in name_set:
                                try:
                                    sm = json.loads(zf.read(mm).decode("utf-8"))
                                    if isinstance(sm, Mapping):
                                        rec = {**sm, **rec}
                                except Exception:
                                    pass
                            if not rec.get("finger_names") and top_fn:
                                rec["finger_names"] = list(top_fn)
                            _register_ep(rec, ctx=f"new_data_dir:{zp}::{mn}")
        except HoldoutLeakageError:
            raise
        except Exception:
            continue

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
    existing_rule_path: Optional[Path | str] = None,
    non_bread_bundle: Optional[Mapping[str, Any]] = None,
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

    # Cluster grouping audit & P1-4 dynamic cluster structure analysis for train & val
    tr_cluster_info = assign_cluster_keys(train_rows)
    va_cluster_info = assign_cluster_keys(val_rows)
    va_cids = va_cluster_info["cluster_keys"]
    va_batch_ids = [str(r.get("batch_id") or "UNKNOWN_BATCH").strip() for r in val_rows]
    tr_cluster_structure = analyze_cluster_structure(train_rows, tr_cluster_info)
    va_cluster_structure = analyze_cluster_structure(val_rows, va_cluster_info)

    # Precompute batch-level bootstrap weights (optional cross-batch resampling diagnostic)
    batch_c_arrays, batch_W = _build_cluster_bootstrap_weights(
        va_batch_ids, n_resamples=n_resamples, seed=seed
    )
    ones_va = np.ones((len(y_va),), dtype=np.float64)
    y_va_sku = np.array(
        [SKU_NAMES.index(CLASSES_6[int(c)].split("|", 1)[0]) for c in y_va], dtype=np.int64
    )
    y_va_fresh = np.array(
        [1 if CLASSES_6[int(c)].endswith("|verified_fresh") else 0 for c in y_va], dtype=np.int64
    )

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

    # Prospective reservation rule (checks all historical + newly landed + real non-bread episodes, sticky across reruns)
    reservation_inputs: List[Mapping[str, Any]] = list(train_rows) + list(val_rows)
    if prospective_episodes:
        reservation_inputs.extend(prospective_episodes)
    if non_bread_bundle and non_bread_bundle.get("recordings"):
        existing_in_shas = {
            normalize_sha(r.get("raw_tactile_sha256"))
            for r in reservation_inputs
            if normalize_sha(r.get("raw_tactile_sha256"))
        }
        for nb_rec in non_bread_bundle["recordings"]:
            nb_sha = normalize_sha(nb_rec.get("raw_tactile_sha256"))
            if nb_sha and nb_sha not in existing_in_shas:
                reservation_inputs.append(nb_rec)
                existing_in_shas.add(nb_sha)

    prospective_rule = reserve_prospective_batches(
        reservation_inputs,
        historical_manifest_shas=historical_manifest_shas,
        cutoff_utc=DEFAULT_PROSPECTIVE_CUTOFF_UTC,
        historical_batch_ids=historical_batch_ids,
        forbidden_holdout_shas=forbidden_holdout_shas,
        existing_rule_path=existing_rule_path,
        historical_manifest_p6_sha256=p6_sha256,
    )

    # Count native 2F episodes strictly separately from Simulated 2F
    native_2f_val_count = sum(1 for r in val_rows if infer_device_mode(r) == "native_2F")
    native_2f_prospective_count = sum(
        1
        for a in prospective_rule["assignments"]
        if a["assigned_split"] == PROSPECTIVE_SPLIT_NAME and a["device_mode"] == "native_2F"
    )

    # Synthetic empty-pinch probes (defended & raw — explicitly non-qualifying!)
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

    def _batch_bootstrap_4f(p_4f: np.ndarray) -> Dict[str, Any]:
        preds = np.argmax(p_4f, axis=1).astype(np.int64)
        p_sku, p_fb, p_fk = _probs_to_sku_and_fresh(p_4f, CLASSES_6, SKU_NAMES)
        pred_sku = np.argmax(p_sku, axis=1).astype(np.int64)
        pred_fb = (p_fb >= 0.5).astype(np.int64)
        pred_fk = np.array(
            [1 if p_fk[SKU_NAMES[int(y_va_sku[i])]][i] >= 0.5 else 0 for i in range(len(y_va))],
            dtype=np.int64,
        )
        return {
            "bootstrap_unit": "batch_id",
            "n_batches": len(batch_c_arrays),
            "six_class_acc": _cluster_bootstrap_ratio_fast(
                (y_va == preds).astype(np.float64), ones_va, batch_c_arrays, batch_W,
                n_resamples=n_resamples, seed=seed,
            ),
            "product_acc": _cluster_bootstrap_ratio_fast(
                (y_va_sku == pred_sku).astype(np.float64), ones_va, batch_c_arrays, batch_W,
                n_resamples=n_resamples, seed=seed,
            ),
            "blind_freshness_acc": _cluster_bootstrap_ratio_fast(
                (y_va_fresh == pred_fb).astype(np.float64), ones_va, batch_c_arrays, batch_W,
                n_resamples=n_resamples, seed=seed,
            ),
            "known_sku_freshness_acc": _cluster_bootstrap_ratio_fast(
                (y_va_fresh == pred_fk).astype(np.float64), ones_va, batch_c_arrays, batch_W,
                n_resamples=n_resamples, seed=seed,
            ),
        }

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
        non_bread_real_eval: Dict[str, Any],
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
            if vname == "4F":
                rep["batch_level_bootstrap"] = _batch_bootstrap_4f(vp)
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
            "non_bread_real": non_bread_real_eval,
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
                nb_real_eval = evaluate_real_non_bread_for_model(
                    lambda xp, xs, xsp, m=model: predict_tacnet_v2_batch(m, xp, xs, xsp),
                    preprocessing=prep,
                    non_bread_bundle=non_bread_bundle,
                    n_resamples=n_resamples,
                    seed=seed,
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
                    non_bread_real_eval=nb_real_eval,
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
        nb_real_eval = evaluate_real_non_bread_for_model(
            lambda xp, _xs, _xsp, c=clf: c.predict_proba_and_ood(xp),
            preprocessing=prep,
            non_bread_bundle=non_bread_bundle,
            n_resamples=n_resamples,
            seed=seed,
        )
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
            non_bread_real_eval=nb_real_eval,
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

    # P1-3 real non-bread summary (strictly BLOCKED until genuine raw .npz recordings exist)
    if non_bread_bundle is not None:
        p1_3_summary = {
            "status": str(non_bread_bundle.get("status") or "BLOCKED"),
            "reason": str(non_bread_bundle.get("reason") or ""),
            "n_valid_episodes": int(non_bread_bundle.get("n_valid_episodes", 0)),
            "n_clusters": int(non_bread_bundle.get("n_clusters", 0)),
            "n_batches": int(non_bread_bundle.get("n_batches", 0)),
            "newly_discovered_count": int(non_bread_bundle.get("newly_discovered_count", 0)),
            "persisted_prior_count": int(non_bread_bundle.get("persisted_prior_count", 0)),
            "by_device_mode": dict(non_bread_bundle.get("by_device_mode") or {}),
            "rejected_file_count": int(non_bread_bundle.get("rejected_file_count", 0)),
            "rejected_files": list(non_bread_bundle.get("rejected_files") or []),
            "synthetic_probes_qualify": False,
        }
    else:
        p1_3_summary = {
            "status": "BLOCKED",
            "reason": (
                "P1-3 BLOCKED: No genuine raw .npz non-bread recordings discovered yet. "
                "Synthetic Gaussian-noise probes are labelled synthetic and do NOT count "
                "toward the >=90% non-bread rejection target or unlock a demo recommendation."
            ),
            "n_valid_episodes": 0,
            "n_clusters": 0,
            "n_batches": 0,
            "newly_discovered_count": 0,
            "persisted_prior_count": 0,
            "by_device_mode": {
                vname: {"status": "BLOCKED", "n_episodes": 0, "n_clusters": 0, "n_batches": 0, "label_counts": {}}
                for vname in _NON_BREAD_TENSOR_VIEWS
            },
            "rejected_file_count": 0,
            "rejected_files": [],
            "synthetic_probes_qualify": False,
        }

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

    tr_audit_out = {k: v for k, v in tr_cluster_info.items() if k not in ("cluster_keys", "cluster_tuples")}
    tr_audit_out["cluster_structure"] = tr_cluster_structure
    va_audit_out = {k: v for k, v in va_cluster_info.items() if k not in ("cluster_keys", "cluster_tuples")}
    va_audit_out["cluster_structure"] = va_cluster_structure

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
            "p1_3_non_bread_status": p1_3_summary["status"],
            "promote_candidate": False,
        },
        "cluster_grouping_audit": {
            "train": tr_audit_out,
            "independent_val": va_audit_out,
        },
        "cluster_structure_audit": va_cluster_structure,
        "p1_3_non_bread_real": p1_3_summary,
        "prospective_reservation_summary": {
            "cutoff_utc": prospective_rule["cutoff_utc"],
            "prospective_split_name": prospective_rule["prospective_split_name"],
            "train_eligible_prospective_count": 0,
            "prospective_eval_jan1_3_count": prospective_rule["prospective_eval_jan1_3_count"],
            "sticky_retained_count": int(prospective_rule.get("sticky_retained_count", 0)),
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
    c_struct = report.get("cluster_structure_audit") or c_val.get("cluster_structure") or {}
    p13 = report.get("p1_3_non_bread_real") or {"status": "BLOCKED", "n_valid_episodes": 0, "n_clusters": 0}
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
        f"- **P1-3 Real Non-Bread Status:** `{p13['status']}` (`n_valid_episodes={p13.get('n_valid_episodes', 0)}`, `n_clusters={p13.get('n_clusters', 0)}`; synthetic probes non-qualifying)",
        f"- **Promote Candidate:** `{proto['promote_candidate']}`",
        "",
    ]
    if c_val.get("warning"):
        lines.append(f"> **Grouping Audit Warning:** {c_val['warning']}")
        lines.append("")

    # Cluster Structure & CI Validity Caveats (P1-4)
    if c_struct:
        lines.extend([
            "## Cluster Structure & CI Validity Caveats (P1-4)",
            "",
        ])
        for stmt in c_struct.get("caveat_statements", []):
            lines.append(f"- {stmt}")
        lines.extend([
            "",
            "| Validation Batch | Short Label | Clusters (`batch_id, calibration_id`) | Share of Clusters | Episodes |",
            "|---|---|---:|---:|---:|",
        ])
        for bid, binfo in (c_struct.get("clusters_per_batch") or {}).items():
            lines.append(
                f"| `{bid}` | `{binfo['short_label']}` | {binfo['n_clusters']} | "
                f"{binfo['n_clusters']}/{c_struct['n_clusters']} ({binfo['share_of_clusters']*100:.1f}%) | "
                f"{binfo['n_episodes']} |"
            )
        lines.extend([
            "",
            "| Class | Clusters | Batches | Episodes | Per-Class Recall CI Status |",
            "|---|---:|---:|---:|---|",
        ])
        for cls_name, cinfo in (c_struct.get("clusters_per_class") or {}).items():
            ci_st = "COLLAPSES TO POINT (1 cluster)" if cinfo["single_cluster_ci_degenerate"] else f"Within-session ({cinfo['n_clusters']} clusters, {cinfo['n_batches']} batch)"
            lines.append(
                f"| `{cls_name}` | {cinfo['n_clusters']} | {cinfo['n_batches']} | {cinfo['n_episodes']} | {ci_st} |"
            )
        lines.append("")

    # Table 1: 4F & Sim-2F Episode-Level & Cluster-Level Summary
    lines.extend([
        "## 1. Model Comparison (4F & Simulated-2F Index+Middle, 95% Cluster Bootstrap CIs)",
        "",
        "| Model | Prep | Gen5 Overlap | 4F Ep 6-Cls Acc (95% CI) | 4F Batch-Boot 6-Cls (95% CI) | 4F Cluster Mean-Prob Acc (95% CI) | 4F 3-SKU Acc | 4F Blind / Known-SKU Fresh | Sim-2F (I+M) 6-Cls Acc | Strict 4-Cls (4F) | Unseen Post-117 (4F) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mname, mres in report["models"].items():
        v4 = mres["views"]["4F"]
        v2 = mres["views"]["simulated_2F_index_middle"]
        ep4 = v4["episode_level"]
        bb4 = v4.get("batch_level_bootstrap", {}).get("six_class_acc")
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
            f"{_fmt_ci(bb4)} | {_fmt_ci(cl4['six_class_acc'])} | {_fmt_ci(ep4['product_acc'])} | "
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
        "Targets: Product >= 90%, Freshness >= 80%, Six-Class >= 80%, Non-Bread Rejection >= 90% (real raw `.npz` ONLY; synthetic probes excluded), Bread Retention >= 85%.",
        "",
        "| Model | Overlap | Real Non-Bread | Uncond Verdict | Uncond Pass (x/5) | Best Accepted Gate (tau) | Accepted Cov | Accepted 6-Cls | Accepted Pass (x/5) | Cert Eligible |",
        "|---|---|---|---|---:|---|---:|---:|---:|---|",
    ])
    for mname, entry in sc4["per_model"].items():
        u = entry["unconditional"]
        ab = entry.get("accepted_only_best") or {}
        nb_st = "MEASURED" if entry.get("non_bread_evidence_status") == "MEASURED_REAL_NPZ" else "BLOCKED"
        lines.append(
            f"| `{mname}` | {'YES' if entry['gen5_overlap_flagged'] else 'NO'} | {nb_st} | "
            f"**{u['verdict']}** | {u['n_targets_passed']}/5 | "
            f"tau={ab.get('confidence_threshold', 'N/A')} | {ab.get('coverage', 'N/A')} | "
            f"{ab.get('six_class_acc', 'N/A')} | {ab.get('n_targets_passed', 0)}/5 | "
            f"{'YES' if entry['certification_eligible'] else 'NO'} |"
        )
    lines.append("")

    # Section 5: Non-Bread Open-Set Evaluation (P1-3)
    lines.extend([
        "## 5. Non-Bread Open-Set Evaluation (P1-3)",
        "",
        f"- **P1-3 Status:** `{p13['status']}` — {p13.get('reason', '')}",
        f"- **Valid Real Raw `.npz` Negatives:** `{p13.get('n_valid_episodes', 0)}` episodes across `{p13.get('n_clusters', 0)}` specimen/batch clusters (rejected non-evidence files: `{p13.get('rejected_file_count', 0)}`)",
        "- **Synthetic Gaussian-Noise Probes:** Labelled `synthetic_gaussian_noise_probe_non_qualifying`; NEVER counted toward `>=90%` non-bread target or demo recommendation.",
        "",
    ])
    if p13.get("status") == "MEASURED":
        lines.extend([
            "| Model | Prep | 4F Real Rej / FA (95% CI) | Sim-2F Real Rej / FA (95% CI) | Native-2F Real Rej / FA (95% CI) |",
            "|---|---|---:|---:|---:|",
        ])
        for mname, mres in report["models"].items():
            nbm = (mres.get("non_bread_real") or {}).get("by_device_mode") or {}
            cols = []
            for vn in ("4F", "simulated_2F_index_middle", "native_2F"):
                vb = nbm.get(vn) or {}
                if vb.get("status") == "MEASURED":
                    cols.append(
                        f"{_fmt_ci(vb.get('ood_only_rejection_rate'))} / {_fmt_ci(vb.get('ood_only_false_acceptance_rate'))}"
                    )
                else:
                    cols.append("BLOCKED (n=0)")
            lines.append(f"| `{mname}` | {mres['preprocessing']} | {cols[0]} | {cols[1]} | {cols[2]} |")
        lines.append("")

    # Section 6: Honest Demo-Scope Recommendation
    lines.extend([
        "## 6. Honest Demo-Scope Recommendation",
        "",
        f"- **Recommended Scope:** `{rec['recommended_demo_scope']}`",
        f"- **Promote Any Candidate?** `NO`",
        f"- **Evidence:** {rec['summary']}",
        "",
    ])

    # Section 7: Prospective Jan 1-3 Reservation Rule Summary
    pr = report["prospective_reservation_summary"]
    lines.extend([
        "## 7. Prospective Jan 1-3, 2027 Reservation Rule",
        "",
        f"- **Cutoff UTC:** `{pr['cutoff_utc']}`",
        f"- **Reserved Split:** `{pr['prospective_split_name']}` (`train_eligible_prospective_count={pr['train_eligible_prospective_count']}`, `sticky_retained_count={pr.get('sticky_retained_count', 0)}`)",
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

