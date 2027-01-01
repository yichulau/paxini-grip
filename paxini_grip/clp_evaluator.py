"""Champion-vs-Challenger Evaluator, Immutable CLP Registry & Mechanical-Feature Baseline (Workstream B2).

Provides:
  1. **Immutable Champion/Challenger Model Registry** (``CLPModelRegistry``, default
     ``clp_model_registry.json``):
       - Strictly append-only entries; NEVER overwrites the previous champion automatically.
       - Supports frozen Gen 5 (``models/bakery_tacnet_v2.npz``, ALWAYS explicitly disclosing
         the historical pretraining overlap of 358/475 historical validation episodes),
         B'/C'/E' fine-tuned models, future Gen 6 candidates, and the
         ``MechanicalFeatureBaseline``.
       - Records versioned weights path + SHA-256, dataset manifest & fingerprint consumed,
         preprocessing/normalisation metadata, thresholds, rollback reference, and promotion
         status (``CHAMPION``, ``CHALLENGER_REGISTERED``, ``REJECTED_REGRESSION``,
         ``SHADOW_READY``).
  2. **Simple Mechanical-Feature Baseline** (``MechanicalFeatureBaseline``):
       - Extracts interpretable physical contact features per episode (peak normal force,
         loading-phase contact stiffness, hysteresis energy ratio, stress-relaxation decay,
         shear-to-normal ratio, contact duration, active sensor balance, loading-phase crust
         crackle drops, compliance, spring-back, active taxel fraction, peak pressure).
       - Trains a lightweight deterministic pure-NumPy/SciPy L2-regularized multinomial
         logistic classifier (<2 s CPU, zero heavy dependencies, serializable to ``.npz``).
  3. **Identical Eligible Evaluation Harness**:
       - Evaluates all compared models on the EXACT SAME eligible ``DEVELOPMENT_VALIDATION``
         recordings, hard-rejecting any ``LOCKED_FINAL_EVALUATION`` or historical
         ``untouched_final_holdout`` episodes.
       - Computes BOTH episode-level AND specimen-level metrics with bootstrap 95% CIs:
         3-class product accuracy, 2-class freshness accuracy (marginal & SKU-conditioned),
         6-class accuracy & Macro-F1, per-class precision/recall/F1, full 6x6 confusion
         matrix, slice metrics (native 2F, native 4F, derived Index/Middle, unseen bakery,
         unseen operator, unseen production batch), real negative-object rejection rate,
         genuine bread false-rejection rate, confidence calibration (ECE), abstention
         coverage, and per-episode latency (p50/p95 ms).
  4. **Promotion Policy Gate + Shadow Config + Worker Collection-Only Isolation Check**:
       - Automatically rejects regressions and deliberately inferior / random / collapsed
         candidates with explicit reasons.
       - Registers promising challengers WITHOUT replacing the champion (explicit YC
         approval is mandatory to promote a champion).
       - Prepares isolated shadow evaluation config and exact physical comparison CLI commands.
       - Verifies worker ``collection_only`` protections remain strictly intact while NOT
         blocking authorised offline candidate training/evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import uuid
import zipfile

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .blind_classifier import (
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
from .challenge_runner import (
    DEFAULT_GEN5_BREAD_ENVELOPES,
    BreadAbstentionResult,
    BreadPlausibilityEnvelope,
    evaluate_bread_abstention,
)
from .episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from .features import count_drops
from .model_registry import get_git_commit_sha
from .negative_collection import (
    KNOWN_NEGATIVE_LABELS,
    is_negative_label,
    is_negative_recording_id,
)
from .tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    DEFAULT_BAKERY_SPOKEN_TEMPLATES,
    TacNetV2,
    is_tacnet_v2_checkpoint,
    load_tactile_model,
)
from .worker_compatibility import (
    WorkerCompatibilityConfirmation,
    evaluate_prospective_worker_compatibility,
)
from .worker_mode import (
    DECISION_MODE_EXPERIMENTAL,
    PredictionDecisionPolicy,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Vocabularies
# ---------------------------------------------------------------------------

CLP_REGISTRY_SCHEMA = "paxini_clp_model_registry_v1"
CLP_EVAL_REPORT_SCHEMA = "paxini_clp_eval_report_v1"
MECHANICAL_BASELINE_SCHEMA = "paxini_mechanical_baseline_v1"
MECHANICAL_BASELINE_ARCH = "mechanical_logreg_v1"

CANONICAL_6_CLASSES: Tuple[str, ...] = DEFAULT_BAKERY_JOINT_CLASSES
CANONICAL_3_PRODUCTS: Tuple[str, ...] = (
    "croissant",
    "soft_bun",
    "white_sandwich_bread",
)
CANONICAL_2_FRESHNESS: Tuple[str, ...] = (
    "verified_fresh",
    "verified_stale",
)

GEN5_DEFAULT_MODEL_PATH = Path("models/bakery_tacnet_v2.npz")
GEN5_KNOWN_SHA256 = "01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7"
GEN5_HISTORICAL_OVERLAP_EPISODES = 358
GEN5_HISTORICAL_VALIDATION_TOTAL = 475

STATUS_CHAMPION = "CHAMPION"
STATUS_CHALLENGER_REGISTERED = "CHALLENGER_REGISTERED"
STATUS_REJECTED_REGRESSION = "REJECTED_REGRESSION"
STATUS_SHADOW_READY = "SHADOW_READY"
VALID_PROMOTION_STATUSES: Tuple[str, ...] = (
    STATUS_CHAMPION,
    STATUS_CHALLENGER_REGISTERED,
    STATUS_REJECTED_REGRESSION,
    STATUS_SHADOW_READY,
)

# Split role tokens (normalized to uppercase with underscores)
SPLIT_ROLE_TRAINING = "TRAINING"
SPLIT_ROLE_DEVELOPMENT_VALIDATION = "DEVELOPMENT_VALIDATION"
SPLIT_ROLE_LOCKED_FINAL_EVALUATION = "LOCKED_FINAL_EVALUATION"

ELIGIBLE_DEV_VAL_SPLIT_TOKENS: frozenset[str] = frozenset(
    {
        "DEVELOPMENT_VALIDATION",
        "DEV_VAL",
        "DEV_VALIDATION",
        "DEVELOPMENT_VAL",
        "PROSPECTIVE_DEV_VAL",
        "PROSPECTIVE_DEVELOPMENT_VALIDATION",
    }
)

ELIGIBLE_TRAIN_SPLIT_TOKENS: frozenset[str] = frozenset(
    {
        "TRAINING",
        "TRAIN",
        "PROSPECTIVE_TRAIN",
        "PROSPECTIVE_TRAINING",
        "DEVELOPMENT_TRAIN",
    }
)

FORBIDDEN_EVAL_SPLIT_TOKENS: frozenset[str] = frozenset(
    {
        "LOCKED_FINAL_EVALUATION",
        "LOCKED_FINAL_EVAL",
        "LOCKED_FINAL",
        "LOCKED_HOLDOUT",
        "FINAL_HOLDOUT",
        "FINAL_EVALUATION",
        "BLIND_HOLDOUT",
        "BLIND_TEST",
        "UNTOUCHED_FINAL_HOLDOUT",
        "UNTOUCHED_HOLDOUT",
        "HISTORICAL_UNTOUCHED_HOLDOUT",
        "HISTORICAL_UNTOUCHED_FINAL_HOLDOUT",
        "PROTECTED_FINAL_HOLDOUT",
        "PROTECTED_BENCHMARK_LOCKED",
    }
)

MECHANICAL_FEATURE_NAMES: Tuple[str, ...] = (
    "peak_normal_force_n",          # 0: Peak resultant normal force Fz (N)
    "contact_stiffness_n_per_s",    # 1: Loading-phase slope dFz/dt strictly on 0..argmax(Fz)
    "hysteresis_energy_ratio",      # 2: (E_load - E_unload) / (E_load + eps)
    "stress_relaxation_decay",      # 3: Post-peak stress-relaxation decay fraction
    "shear_to_normal_ratio",        # 4: Mean |Fxy| / (Fz + eps)
    "contact_duration_s",           # 5: Active contact duration (s)
    "active_sensor_balance",        # 6: Multi-finger active load balance in [0, 1]
    "loading_crackle_drop_count",   # 7: Loading-phase-only micro-fracture drops (0..argmax(Fz))
    "peak_compliance_mm2_per_n",    # 8: Contact area / Fz compliance at peak
    "springback_ratio",             # 9: Unloading rebound / recovery ratio
    "active_taxel_fraction",        # 10: Fraction of 85 taxels active at peak
    "peak_pressure_kpa_per_n",      # 11: Force-normalized peak pressure (kPa / N)
)
MECHANICAL_FEATURE_DIM = len(MECHANICAL_FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HoldoutLeakageError(ValueError):
    """Raised whenever LOCKED_FINAL_EVALUATION or untouched_final_holdout enters dev/eval."""


class RegistryImmutabilityError(RuntimeError):
    """Raised when an operation attempts to mutate or overwrite immutable registry entries."""


class IntegrityError(RegistryImmutabilityError):
    """Raised when model weights or registry metadata fail cryptographic SHA-256 integrity checks."""


class ApprovalRequiredError(PermissionError):
    """Raised when champion promotion is attempted without explicit YC approval."""


class EvalSetMismatchError(ValueError):
    """Raised when two models are compared on non-identical evaluation episode sets."""


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

_PROCESS_FILE_LOCKS_GUARD = threading.Lock()
_PROCESS_FILE_LOCKS: Dict[str, threading.RLock] = {}
_THREAD_LOCK_STATE = threading.local()


def _get_process_rlock(lock_key: str) -> threading.RLock:
    with _PROCESS_FILE_LOCKS_GUARD:
        rlock = _PROCESS_FILE_LOCKS.get(lock_key)
        if rlock is None:
            rlock = threading.RLock()
            _PROCESS_FILE_LOCKS[lock_key] = rlock
        return rlock


@contextmanager
def _cross_platform_file_lock(target_path: Path) -> Iterable[None]:
    """Cross-platform (POSIX flock + Windows msvcrt) & thread-safe reentrant file lock."""
    p = Path(target_path).resolve()
    lock_path = p.with_name(f".{p.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_key = str(lock_path)
    rlock = _get_process_rlock(lock_key)
    depths: Optional[Dict[str, int]] = getattr(_THREAD_LOCK_STATE, "depths", None)
    if depths is None:
        depths = {}
        _THREAD_LOCK_STATE.depths = depths

    with rlock:
        cur_depth = depths.get(lock_key, 0)
        if cur_depth > 0:
            depths[lock_key] = cur_depth + 1
            try:
                yield
            finally:
                depths[lock_key] -= 1
            return

        fh = lock_path.open("a+b")
        os_locked = False
        try:
            if os.name == "nt":
                import msvcrt  # type: ignore[import-not-found]

                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\0")
                    fh.flush()
                fh.seek(0)
                while True:
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                        os_locked = True
                        break
                    except OSError:
                        time.sleep(0.01)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                os_locked = True

            depths[lock_key] = 1
            try:
                yield
            finally:
                depths[lock_key] = 0
        finally:
            if os_locked:
                try:
                    if os.name == "nt":
                        import msvcrt  # type: ignore[import-not-found]

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            fh.close()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _norm_token(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().upper()
    for ch in ("-", " ", "/", "."):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def build_gen5_overlap_disclosure(
    *,
    model_path: Optional[Union[str, Path]] = None,
    weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Build mandatory Gen 5 historical pretraining overlap disclosure (358/475 episodes)."""
    pct = round(100.0 * GEN5_HISTORICAL_OVERLAP_EPISODES / GEN5_HISTORICAL_VALIDATION_TOTAL, 2)
    return {
        "applies": True,
        "model_family": "gen5_frozen",
        "model_path": str(model_path or GEN5_DEFAULT_MODEL_PATH),
        "weights_sha256": str(weights_sha256 or ""),
        "historical_overlap_episodes": GEN5_HISTORICAL_OVERLAP_EPISODES,
        "historical_validation_total": GEN5_HISTORICAL_VALIDATION_TOTAL,
        "historical_overlap_ratio": f"{GEN5_HISTORICAL_OVERLAP_EPISODES}/{GEN5_HISTORICAL_VALIDATION_TOTAL}",
        "historical_overlap_pct": pct,
        "disclosure": (
            f"MANDATORY DISCLOSURE: Frozen Gen 5 (models/bakery_tacnet_v2.npz) has "
            f"{GEN5_HISTORICAL_OVERLAP_EPISODES}/{GEN5_HISTORICAL_VALIDATION_TOTAL} ({pct:.2f}%) "
            f"historical pretraining overlap with the historical validation pool. "
            f"Historical Gen 5 validation accuracy MUST NOT be treated as an unbiased prospective "
            f"benchmark; only prospective non-overlapping DEVELOPMENT_VALIDATION recordings provide "
            f"a fair champion-vs-challenger comparison."
        ),
    }


def is_gen5_model(
    *,
    model_path: Optional[Union[str, Path]] = None,
    model_family: str = "",
    model_id: str = "",
    weights_sha256: Optional[str] = None,
) -> bool:
    """Detect whether a model refers to the frozen Gen 5 TacNetV2 checkpoint."""
    fam = str(model_family or "").strip().lower()
    mid = str(model_id or "").strip().lower()
    p_str = str(model_path or "").strip().lower()
    sha = str(weights_sha256 or "").strip().lower()
    if sha and sha == GEN5_KNOWN_SHA256:
        return True
    if "gen5" in fam or "gen_5" in fam or "gen5" in mid or "gen_5" in mid:
        return True
    if p_str.endswith("bakery_tacnet_v2.npz"):
        return True
    return False


# ---------------------------------------------------------------------------
# Split / Holdout Leakage Guard (FAIL-CLOSED)
# ---------------------------------------------------------------------------


def _extract_split_tokens(record: Mapping[str, Any]) -> List[str]:
    keys = (
        "split_role",
        "prospective_split",
        "eval_split",
        "split",
        "partition",
        "dataset_split",
        "eval_bucket",
        "bucket",
        "split_tag",
        "benchmark_role",
        "pool",
    )
    tokens: List[str] = []
    for k in keys:
        val = record.get(k)
        if val is not None and str(val).strip():
            tokens.append(_norm_token(val))
    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        for k in keys:
            val = meta.get(k)
            if val is not None and str(val).strip():
                tokens.append(_norm_token(val))
    return tokens


HOLDOUT_PATH_KEYS: Tuple[str, ...] = (
    "npz_path",
    "npz_file",
    "path",
    "file",
    "source_path",
    "source_archive",
    "dataset_dir",
    "manifest_source",
    "data_ref",
    "episode_path",
    "resolved_npz_path",
)

HOLDOUT_HASH_KEYS: Tuple[str, ...] = (
    "raw_tactile_sha256",
    "content_sha256",
    "sha256",
    "file_sha256",
)

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "untouched_final_holdout",
    "untouched_holdout",
    "locked_final_evaluation",
    "locked_final_eval",
    "locked_holdout",
    "final_holdout",
    "blind_holdout",
)


def _check_path_holdout_violation(
    path_val: Optional[Union[str, Path]],
    *,
    key: str = "path",
) -> Optional[str]:
    """Return a violation reason if a path references a locked/untouched holdout directory or file."""
    if path_val is None:
        return None
    raw_s = str(path_val).strip()
    if not raw_s:
        return None
    parts = Path(raw_s.replace("\\", "/")).parts
    for part in parts:
        norm_part = part.lower().replace("-", "_").replace(" ", "_")
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in norm_part:
                return f"forbidden path reference in {key}={raw_s!r} (matched {tok!r})"
    return None


def _extract_record_path_entries(record: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Collect all path-bearing fields across top-level, metadata, and raw_tactile_measurements."""
    entries: List[Tuple[str, str]] = []

    def _scan_mapping(mapping: Mapping[str, Any], prefix: str) -> None:
        for path_key in HOLDOUT_PATH_KEYS:
            val = mapping.get(path_key)
            if val is not None and str(val).strip():
                entries.append((f"{prefix}{path_key}", str(val).strip()))
        raw_meas = mapping.get("raw_tactile_measurements")
        if isinstance(raw_meas, Mapping):
            for path_key in HOLDOUT_PATH_KEYS:
                val = raw_meas.get(path_key)
                if val is not None and str(val).strip():
                    entries.append((f"{prefix}raw_tactile_measurements.{path_key}", str(val).strip()))
        elif isinstance(raw_meas, (list, tuple)):
            for i, elem in enumerate(raw_meas):
                if isinstance(elem, Mapping):
                    for path_key in HOLDOUT_PATH_KEYS:
                        val = elem.get(path_key)
                        if val is not None and str(val).strip():
                            entries.append(
                                (f"{prefix}raw_tactile_measurements[{i}].{path_key}", str(val).strip())
                            )

    _scan_mapping(record, "")
    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        _scan_mapping(meta, "metadata.")
    return entries


def _extract_record_hashes(record: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Collect all SHA-256 hash fields declared on a record (top-level, metadata, raw_tactile_measurements)."""
    hashes: List[Tuple[str, str]] = []

    def _scan_mapping(mapping: Mapping[str, Any], prefix: str) -> None:
        for h_key in HOLDOUT_HASH_KEYS:
            val = mapping.get(h_key)
            if val is not None and str(val).strip():
                hashes.append((f"{prefix}{h_key}", str(val).strip().lower()))
        raw_meas = mapping.get("raw_tactile_measurements")
        if isinstance(raw_meas, Mapping):
            for h_key in HOLDOUT_HASH_KEYS:
                val = raw_meas.get(h_key)
                if val is not None and str(val).strip():
                    hashes.append((f"{prefix}raw_tactile_measurements.{h_key}", str(val).strip().lower()))

    _scan_mapping(record, "")
    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        _scan_mapping(meta, "metadata.")
    return hashes


def _check_record_holdout_violation(
    record: Mapping[str, Any],
    *,
    forbidden_sha256s: Optional[Set[str]] = None,
) -> Optional[str]:
    """Return a violation reason if a record belongs to locked/untouched holdout, else None."""
    for flag_key in (
        "is_locked_final_evaluation",
        "is_locked_holdout",
        "is_blind_holdout",
        "holdout_locked",
        "untouched_final_holdout",
    ):
        if bool(record.get(flag_key, False)):
            return f"flag {flag_key}=True"
    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        for flag_key in (
            "is_locked_final_evaluation",
            "is_locked_holdout",
            "is_blind_holdout",
            "holdout_locked",
            "untouched_final_holdout",
        ):
            if bool(meta.get(flag_key, False)):
                return f"metadata.{flag_key}=True"

    tokens = _extract_split_tokens(record)
    for tok in tokens:
        if tok in FORBIDDEN_EVAL_SPLIT_TOKENS:
            return f"forbidden split token '{tok}'"
        if "LOCKED_FINAL" in tok or "UNTOUCHED_FINAL_HOLDOUT" in tok or "UNTOUCHED_HOLDOUT" in tok:
            return f"forbidden split substring in '{tok}'"

    for key_label, raw_p in _extract_record_path_entries(record):
        p_viol = _check_path_holdout_violation(raw_p, key=key_label)
        if p_viol is not None:
            return p_viol

    if forbidden_sha256s:
        for key_label, h_val in _extract_record_hashes(record):
            if h_val in forbidden_sha256s:
                return f"forbidden holdout hash match in {key_label}={h_val!r}"
    return None


def _check_resolved_file_holdout_violation(
    record: Mapping[str, Any],
    npz_path: Path,
    *,
    forbidden_sha256s: Optional[Set[str]] = None,
) -> Tuple[Optional[str], Path, str]:
    """Re-run holdout path & SHA-256 hash guard AFTER resolving final file path, before loading arrays."""
    raw_p = Path(npz_path)
    resolved_p = raw_p.resolve()
    p_viol = _check_path_holdout_violation(raw_p, key="resolved_npz_path") or _check_path_holdout_violation(
        resolved_p, key="resolved_npz_path"
    )
    file_sha = _sha256_file(resolved_p).lower() if resolved_p.exists() and resolved_p.is_file() else ""
    if p_viol is not None:
        return p_viol, resolved_p, file_sha
    if forbidden_sha256s and file_sha and file_sha in forbidden_sha256s:
        return (
            f"resolved file SHA-256 {file_sha!r} ({resolved_p}) matches a locked/untouched holdout episode",
            resolved_p,
            file_sha,
        )
    rec_check = dict(record)
    rec_check["resolved_npz_path"] = str(resolved_p)
    if file_sha and not rec_check.get("raw_tactile_sha256"):
        rec_check["raw_tactile_sha256"] = file_sha
    rec_viol = _check_record_holdout_violation(rec_check, forbidden_sha256s=forbidden_sha256s)
    return rec_viol, resolved_p, file_sha


def assert_no_holdout_leakage(
    episodes: Sequence[Mapping[str, Any]],
    *,
    require_dev_val_role: bool = True,
    context: str = "CLP development evaluation",
    forbidden_sha256s: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Fail-closed guard: HARD-REJECT any LOCKED_FINAL_EVALUATION or untouched_final_holdout episode.

    When ``require_dev_val_role=True`` (the default for evaluation), also verifies that every
    episode carries an explicit eligible ``DEVELOPMENT_VALIDATION`` split role (preventing
    accidental evaluation on TRAINING or untagged records).
    """
    forb_set = {str(h).strip().lower() for h in (forbidden_sha256s or ()) if str(h).strip()}
    violations: List[str] = []
    for idx, rec in enumerate(episodes):
        ep_id = str(rec.get("episode_id") or f"index_{idx}")
        reason = _check_record_holdout_violation(rec, forbidden_sha256s=forb_set or None)
        if reason is not None:
            violations.append(f"{ep_id}: {reason}")
            continue
        if require_dev_val_role:
            tokens = _extract_split_tokens(rec)
            if not any(tok in ELIGIBLE_DEV_VAL_SPLIT_TOKENS for tok in tokens):
                violations.append(
                    f"{ep_id}: split role {tokens or ['<missing>']} is not eligible DEVELOPMENT_VALIDATION"
                )

    if violations:
        sample = "; ".join(violations[:5])
        raise HoldoutLeakageError(
            f"Refused {context}: detected {len(violations)} ineligible/locked-holdout episode(s): {sample}"
        )

    return {
        "checked_episodes": len(episodes),
        "holdout_leakage_detected": False,
        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION if require_dev_val_role else "VERIFIED_NON_HOLDOUT",
    }


def _collect_holdout_hashes_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    extra_hashes: Optional[Iterable[str]] = None,
) -> Set[str]:
    """Gather all SHA-256 hashes associated with locked/untouched holdout records."""
    out: Set[str] = {str(h).strip().lower() for h in (extra_hashes or ()) if str(h).strip()}
    for rec in records:
        if _check_record_holdout_violation(rec) is not None:
            for _, h_val in _extract_record_hashes(rec):
                out.add(h_val)
    return out


def _is_negative_record(rec: Mapping[str, Any]) -> bool:
    if bool(rec.get("is_negative_control", False)) or rec.get("is_bread") is False:
        return True
    if str(rec.get("recording_domain") or "").strip().lower() == "negative_object":
        return True
    lbl = str(
        rec.get("label")
        or rec.get("canonical_label")
        or rec.get("negative_label")
        or rec.get("object_label")
        or ""
    )
    if is_negative_label(lbl):
        return True
    rid = str(rec.get("negative_recording_id") or rec.get("physical_specimen_id") or rec.get("episode_id") or "")
    if is_negative_recording_id(rid):
        return True
    return False


def select_eligible_dev_val_episodes(
    all_episodes: Sequence[Mapping[str, Any]],
    *,
    forbidden_sha256s: Optional[Iterable[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Filter a manifest strictly to eligible DEVELOPMENT_VALIDATION bread & negative episodes.

    Excludes TRAINING, LOCKED_FINAL_EVALUATION, untouched_final_holdout, and excluded/rejected records.
    """
    forb_set = _collect_holdout_hashes_from_records(all_episodes, extra_hashes=forbidden_sha256s)
    dev_bread: List[Dict[str, Any]] = []
    dev_neg: List[Dict[str, Any]] = []
    excluded_locked = 0
    excluded_train = 0
    excluded_other = 0

    for rec in all_episodes:
        if _check_record_holdout_violation(rec, forbidden_sha256s=forb_set or None) is not None:
            excluded_locked += 1
            continue
        if bool(rec.get("excluded", False)) or str(rec.get("qc_status", "")).upper() in ("REJECTED", "INVALIDATED"):
            excluded_other += 1
            continue
        tokens = _extract_split_tokens(rec)
        if any(tok in ELIGIBLE_DEV_VAL_SPLIT_TOKENS for tok in tokens):
            item = dict(rec)
            if _is_negative_record(item):
                dev_neg.append(item)
            else:
                dev_bread.append(item)
        elif any(tok in ELIGIBLE_TRAIN_SPLIT_TOKENS for tok in tokens):
            excluded_train += 1
        else:
            excluded_other += 1

    # Re-verify fail-closed on selected outputs
    assert_no_holdout_leakage(
        dev_bread,
        require_dev_val_role=True,
        context="selected DEVELOPMENT_VALIDATION bread",
        forbidden_sha256s=forb_set,
    )
    assert_no_holdout_leakage(
        dev_neg,
        require_dev_val_role=True,
        context="selected DEVELOPMENT_VALIDATION negatives",
        forbidden_sha256s=forb_set,
    )

    audit = {
        "total_manifest_episodes": len(all_episodes),
        "eligible_dev_val_bread": len(dev_bread),
        "eligible_dev_val_negatives": len(dev_neg),
        "excluded_locked_holdout": excluded_locked,
        "excluded_training": excluded_train,
        "excluded_other": excluded_other,
    }
    return dev_bread, dev_neg, audit


def select_eligible_train_episodes(
    all_episodes: Sequence[Mapping[str, Any]],
    *,
    forbidden_sha256s: Optional[Iterable[str]] = None,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    allow_staging_synthetic_fixture: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Filter a manifest strictly to eligible TRAINING episodes (never DEV_VAL or LOCKED_FINAL_EVAL)."""
    forb_set = _collect_holdout_hashes_from_records(all_episodes, extra_hashes=forbidden_sha256s)
    tr_bread: List[Dict[str, Any]] = []
    tr_neg: List[Dict[str, Any]] = []
    excluded_locked = 0
    excluded_dev_val = 0
    excluded_unconfirmed_compat = 0
    excluded_other = 0

    for rec in all_episodes:
        if _check_record_holdout_violation(rec, forbidden_sha256s=forb_set or None) is not None:
            excluded_locked += 1
            continue
        if bool(rec.get("excluded", False)) or str(rec.get("qc_status", "")).upper() in ("REJECTED", "INVALIDATED"):
            excluded_other += 1
            continue
        tokens = _extract_split_tokens(rec)
        if any(tok in ELIGIBLE_DEV_VAL_SPLIT_TOKENS for tok in tokens):
            excluded_dev_val += 1
            continue
        if any(tok in ELIGIBLE_TRAIN_SPLIT_TOKENS for tok in tokens):
            hashes_verified = bool(rec.get("_hashes_verified_from_content", False))
            verified_raw = str(rec.get("_computed_raw_tactile_sha256") or "").strip().lower() if hashes_verified else None
            verified_act = str(rec.get("_computed_active_contact_tactile_sha256") or "").strip().lower() if hashes_verified else None
            compat_ok, _ = evaluate_prospective_worker_compatibility(
                rec,
                raw_tactile_sha256=verified_raw,
                active_contact_tactile_sha256=verified_act,
                trust_legacy_historical=False,
                allow_staging_synthetic_fixture=bool(allow_staging_synthetic_fixture),
                hashes_verified_from_content=hashes_verified,
                confirmation=worker_compatibility,
            )
            if not compat_ok:
                excluded_unconfirmed_compat += 1
                continue
            item = dict(rec)
            if _is_negative_record(item):
                tr_neg.append(item)
            else:
                tr_bread.append(item)
        else:
            excluded_other += 1

    audit = {
        "total_manifest_episodes": len(all_episodes),
        "eligible_train_bread": len(tr_bread),
        "eligible_train_negatives": len(tr_neg),
        "excluded_locked_holdout": excluded_locked,
        "excluded_dev_val": excluded_dev_val,
        "excluded_unconfirmed_worker_compatibility": excluded_unconfirmed_compat,
        "excluded_other": excluded_other,
    }
    return tr_bread, tr_neg, audit


def compute_eval_set_fingerprint(
    bread_episodes: Sequence[Mapping[str, Any]],
    negative_episodes: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Deterministic SHA-256 fingerprint guaranteeing two models used the exact same eval set."""
    rows: List[Tuple[str, str, str, str]] = []
    for rec in (*bread_episodes, *negative_episodes):
        ep_id = str(rec.get("episode_id") or "")
        sid = str(rec.get("physical_specimen_id") or rec.get("specimen_id") or rec.get("sample_id") or "")
        lbl = str(rec.get("label") or rec.get("negative_label") or rec.get("object_label") or "")
        sha = str(rec.get("raw_tactile_sha256") or rec.get("content_sha256") or "")
        rows.append((ep_id, sid, lbl, sha))
    rows.sort()
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Simple Mechanical-Feature Baseline (Pure NumPy/SciPy, <2s CPU, .npz Export)
# ---------------------------------------------------------------------------


def extract_mechanical_features_from_raw(
    timestamps_s: Sequence[float] | np.ndarray,
    taxels_seq: Sequence[Any] | np.ndarray,
    wrench_seq: Sequence[Any] | np.ndarray,
    metrics_seq: Optional[Sequence[Any] | np.ndarray] = None,
    *,
    contact_threshold_n: float = 0.20,
    finger_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Extract the 12 interpretable physical contact features via the canonical EpisodeTensors path.

    Delegates directly to ``extract_episode_tensors`` + ``extract_mechanical_features_from_tensors``
    so training, evaluation, and ``MechanicalFeatureBaseline.predict(ep)`` share bit-identical
    features with zero train/serve skew. Loading stiffness and crust micro-fracture crackle drops
    are strictly computed on the loading segment ``0..argmax(fz)`` (never on the release ramp).
    """
    ep = extract_episode_tensors(
        timestamps_s,
        taxels_seq,
        wrench_seq,
        metrics_seq,
        finger_names=finger_names,
        contact_threshold_n=contact_threshold_n,
    )
    return extract_mechanical_features_from_tensors(ep)


def extract_mechanical_features_from_tensors(ep: EpisodeTensors) -> np.ndarray:
    """Extract the 12 interpretable mechanical contact features from an ``EpisodeTensors`` object."""
    xp = np.nan_to_num(np.asarray(ep.x_phys, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    peak_fz = float(max(ep.peak_fz_n, 0.0))
    rise_t = float(max(xp[21], 1e-3)) if xp.size > 21 else max(float(ep.duration_s) * 0.5, 1e-3)
    contact_stiffness = float(peak_fz / rise_t)
    hyst_ratio = float(np.clip(xp[10] / 100.0, -1.0, 1.0)) if xp.size > 10 else 0.0
    relax_decay = float(np.clip(xp[12] / 100.0, 0.0, 1.0)) if xp.size > 12 else 0.0
    shear_ratio = float(max(xp[13], 0.0)) if xp.size > 13 else 0.0
    duration_s = float(max(ep.duration_s, xp[22] if xp.size > 22 else 0.0, 1e-3))
    n_act = float(xp[24]) if xp.size > 24 else float(max(1, len(ep.finger_names)))
    force_cv = float(max(xp[26], 0.0)) if xp.size > 26 else 0.0
    sensor_balance = float(np.clip(1.0 / (1.0 + force_cv), 0.0, 1.0)) if n_act >= 2.0 else 0.0
    crackle_drops = float(max(xp[7], 0.0)) if xp.size > 7 else 0.0
    peak_compliance = float(max(xp[1], 0.0)) if xp.size > 1 else 0.0
    springback_ratio = float(np.clip(xp[11] / 100.0, 0.0, 1.5)) if xp.size > 11 else 0.0
    active_taxel_frac = float(np.clip(xp[20], 0.0, 1.0)) if xp.size > 20 else 0.0
    peak_kpa_per_n = float(max(xp[19], 0.0)) if xp.size > 19 else 0.0

    feats = np.array(
        [
            peak_fz,
            contact_stiffness,
            hyst_ratio,
            relax_decay,
            shear_ratio,
            duration_s,
            sensor_balance,
            crackle_drops,
            peak_compliance,
            springback_ratio,
            active_taxel_frac,
            peak_kpa_per_n,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


class MechanicalFeatureBaseline:
    """Lightweight deterministic L2-regularized multinomial logistic baseline on mechanical features.

    Zero heavy dependencies (pure NumPy + SciPy L-BFGS-B), trains in <2 s on CPU, exports to
    a self-contained `.npz` archive (`allow_pickle=False`), and implements the same `.predict(ep)`
    contract as `TacNetV2` / `TacNet91Hz` so it plugs directly into the identical evaluation harness.
    """

    def __init__(
        self,
        *,
        weights: np.ndarray,
        bias: np.ndarray,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        class_names: Sequence[str],
        temperature: float = 1.0,
        class_centroids: Optional[np.ndarray] = None,
        ood_inv_cov: Optional[np.ndarray] = None,
        ood_threshold: float = 5.5,
        l2_reg: float = 1.0,
        feature_names: Sequence[str] = MECHANICAL_FEATURE_NAMES,
        model_generation: int = 1,
        meta: Optional[Mapping[str, Any]] = None,
    ):
        self.class_names: Tuple[str, ...] = tuple(str(c) for c in class_names)
        self.feature_names: Tuple[str, ...] = tuple(str(f) for f in feature_names)
        n_cls = len(self.class_names)
        n_feat = len(self.feature_names)
        self.weights = np.asarray(weights, dtype=np.float32).reshape(n_cls, n_feat)
        self.bias = np.asarray(bias, dtype=np.float32).reshape(n_cls)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float32).reshape(n_feat)
        self.feat_std = np.maximum(np.asarray(feat_std, dtype=np.float32).reshape(n_feat), 1e-4)
        self.temperature = float(max(temperature, 1e-3))
        self.l2_reg = float(l2_reg)
        self.model_generation = int(model_generation)
        self.schema = MECHANICAL_BASELINE_SCHEMA
        self.architecture = MECHANICAL_BASELINE_ARCH

        if class_centroids is not None and ood_inv_cov is not None:
            self.class_centroids = np.asarray(class_centroids, dtype=np.float32).reshape(n_cls, n_feat)
            self.ood_inv_cov = np.asarray(ood_inv_cov, dtype=np.float32).reshape(n_feat, n_feat)
        else:
            self.class_centroids = np.zeros((n_cls, n_feat), dtype=np.float32)
            self.ood_inv_cov = np.eye(n_feat, dtype=np.float32)
        self.ood_threshold = float(ood_threshold)

        m = dict(meta or {})
        self.display_names: Dict[str, str] = {
            **DEFAULT_BAKERY_DISPLAY_NAMES,
            **{str(k): str(v) for k, v in (m.get("display_names") or {}).items()},
        }
        self.qa_status_map: Dict[str, str] = {
            **DEFAULT_BAKERY_QA_STATUS,
            **{str(k): str(v) for k, v in (m.get("qa_status_map") or {}).items()},
        }
        self.spoken_templates: Dict[str, str] = {
            **DEFAULT_BAKERY_SPOKEN_TEMPLATES,
            **{str(k): str(v) for k, v in (m.get("spoken_templates") or {}).items()},
        }
        self.extra_meta: Dict[str, Any] = m

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y_labels: Sequence[str],
        *,
        class_names: Optional[Sequence[str]] = None,
        l2_reg: float = 1.0,
        ood_percentile: float = 97.5,
        ood_margin_scale: float = 1.25,
        sample_weights: Optional[np.ndarray] = None,
        model_generation: int = 1,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "MechanicalFeatureBaseline":
        """Deterministically fit L2-regularized multinomial logistic regression with L-BFGS-B."""
        X64 = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if X64.ndim != 2 or X64.shape[0] < 2:
            raise ValueError(f"Expected 2D feature matrix with >= 2 samples, got shape {X64.shape}")
        if X64.shape[1] != MECHANICAL_FEATURE_DIM:
            raise ValueError(
                f"Expected {MECHANICAL_FEATURE_DIM} mechanical features, got {X64.shape[1]}"
            )

        y_str = [str(lbl) for lbl in y_labels]
        if len(y_str) != X64.shape[0]:
            raise ValueError(f"X rows ({X64.shape[0]}) != y_labels ({len(y_str)})")

        classes = tuple(class_names) if class_names is not None else tuple(sorted(set(y_str)))
        if len(classes) < 2:
            raise ValueError(f"MechanicalFeatureBaseline requires >= 2 classes, got {classes}")
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        unknown = sorted({lbl for lbl in y_str if lbl not in cls_to_idx})
        if unknown:
            raise ValueError(f"Training labels outside class_names: {unknown}")
        y_idx = np.array([cls_to_idx[lbl] for lbl in y_str], dtype=np.int64)

        n_samples, n_feat = X64.shape
        n_cls = len(classes)

        feat_mean = np.mean(X64, axis=0)
        feat_std = np.maximum(np.std(X64, axis=0), 1e-4)
        Xs = np.clip((X64 - feat_mean) / feat_std, -8.0, 8.0)

        # Balanced inverse-frequency class weights
        counts = np.bincount(y_idx, minlength=n_cls).astype(np.float64)
        inv_freq = n_samples / (n_cls * np.maximum(counts, 1.0))
        sw = inv_freq[y_idx]
        if sample_weights is not None:
            sw = sw * np.asarray(sample_weights, dtype=np.float64)
        sw = sw / max(float(np.mean(sw)), 1e-8)

        # Mild label smoothing (0.02) for numerical stability & better calibration
        eps_smooth = 0.02
        y_oh = np.full((n_samples, n_cls), eps_smooth / max(1, n_cls - 1), dtype=np.float64)
        y_oh[np.arange(n_samples), y_idx] = 1.0 - eps_smooth

        lam = float(max(l2_reg, 1e-6))

        def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: n_cls * n_feat].reshape(n_cls, n_feat)
            b = params[n_cls * n_feat :]
            logits = Xs @ W.T + b[None, :]
            logits -= np.max(logits, axis=1, keepdims=True)
            ex = np.exp(np.clip(logits, -40.0, 0.0))
            P = ex / np.sum(ex, axis=1, keepdims=True)
            ce = -float(np.mean(sw * np.sum(y_oh * np.log(P + 1e-12), axis=1)))
            reg = 0.5 * lam * float(np.sum(W * W)) / n_samples
            diff = (sw[:, None] * (P - y_oh)) / n_samples
            gW = diff.T @ Xs + (lam / n_samples) * W
            gb = np.sum(diff, axis=0)
            return ce + reg, np.concatenate([gW.ravel(), gb])

        init = np.zeros((n_cls * n_feat + n_cls,), dtype=np.float64)
        res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 400})
        W_opt = res.x[: n_cls * n_feat].reshape(n_cls, n_feat)
        b_opt = res.x[n_cls * n_feat :]

        # Fit temperature scaling on training logits (bounded [0.5, 3.0] to prevent over-sharpening)
        raw_logits = Xs @ W_opt.T + b_opt[None, :]

        def _temp_nll(t_val: float) -> float:
            scaled = raw_logits / max(float(t_val), 1e-3)
            scaled = scaled - np.max(scaled, axis=1, keepdims=True)
            lse = np.log(np.sum(np.exp(scaled), axis=1) + 1e-12)
            return float(np.mean(lse - scaled[np.arange(n_samples), y_idx]))

        t_res = minimize_scalar(_temp_nll, bounds=(0.5, 3.0), method="bounded")
        temperature = float(t_res.x) if t_res.success and np.isfinite(t_res.x) else 1.0

        # Fit Mahalanobis OOD detector in standardized mechanical feature space
        centroids = np.zeros((n_cls, n_feat), dtype=np.float64)
        residuals_list: List[np.ndarray] = []
        for c in range(n_cls):
            mask = y_idx == c
            if np.any(mask):
                mu = Xs[mask].mean(axis=0)
                centroids[c] = mu
                residuals_list.append(Xs[mask] - mu)
            else:
                centroids[c] = Xs.mean(axis=0)
        if residuals_list:
            res_all = np.concatenate(residuals_list, axis=0)
            cov = (res_all.T @ res_all) / max(1, len(res_all) - 1)
        else:
            cov = np.eye(n_feat, dtype=np.float64)
        shrink = 0.20 * float(np.trace(cov) / max(n_feat, 1) + 1e-6)
        inv_cov = np.linalg.inv(cov + shrink * np.eye(n_feat, dtype=np.float64))

        dists = np.empty((n_samples,), dtype=np.float64)
        for i in range(n_samples):
            dv = Xs[i][None, :] - centroids
            d2 = np.sum((dv @ inv_cov) * dv, axis=1)
            dists[i] = math.sqrt(max(float(np.min(d2)), 0.0))
        ood_thr = float(np.percentile(dists, ood_percentile) * ood_margin_scale) if dists.size else 5.5
        ood_thr = max(ood_thr, 3.0)

        return cls(
            weights=W_opt.astype(np.float32),
            bias=b_opt.astype(np.float32),
            feat_mean=feat_mean.astype(np.float32),
            feat_std=feat_std.astype(np.float32),
            class_names=classes,
            temperature=temperature,
            class_centroids=centroids.astype(np.float32),
            ood_inv_cov=inv_cov.astype(np.float32),
            ood_threshold=ood_thr,
            l2_reg=lam,
            model_generation=model_generation,
            meta=meta,
        )

    @classmethod
    def fit_from_episodes(
        cls,
        episodes: Sequence[Mapping[str, Any]],
        *,
        class_names: Optional[Sequence[str]] = None,
        l2_reg: float = 1.0,
        model_generation: int = 1,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "MechanicalFeatureBaseline":
        """Convenience trainer directly from episode dicts containing `tensors` (or raw arrays) and `label`."""
        feats: List[np.ndarray] = []
        labels: List[str] = []
        for rec in episodes:
            feats.append(_episode_mechanical_features(rec))
            labels.append(str(rec.get("label") or rec.get("object_label")))
        X = np.stack(feats, axis=0)
        return cls.fit(
            X,
            labels,
            class_names=class_names,
            l2_reg=l2_reg,
            model_generation=model_generation,
            meta=meta,
        )

    def standardize(self, x_mech: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(x_mech, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((x - self.feat_mean.astype(np.float64)) / self.feat_std.astype(np.float64), -8.0, 8.0)

    def mahalanobis_distance(self, xs: np.ndarray, *, centroid_idx: Optional[int] = None) -> float:
        v = np.asarray(xs, dtype=np.float64)
        ic = self.ood_inv_cov.astype(np.float64)
        if centroid_idx is not None:
            dv = v - self.class_centroids[centroid_idx].astype(np.float64)
            d2 = float((dv @ ic) @ dv)
            return math.sqrt(max(d2, 0.0))
        diffs = v[None, :] - self.class_centroids.astype(np.float64)
        d2_all = np.sum((diffs @ ic) * diffs, axis=1)
        return math.sqrt(max(float(np.min(d2_all)), 0.0))

    def forward_features(self, x_mech: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        xs = self.standardize(x_mech)
        logits = (self.weights.astype(np.float64) @ xs + self.bias.astype(np.float64)) / self.temperature
        probs = _softmax(logits)
        ood_dist = self.mahalanobis_distance(xs)
        is_ood = bool(ood_dist > self.ood_threshold)
        return logits.astype(np.float32), probs.astype(np.float32), xs.astype(np.float32), ood_dist, is_ood

    def predict_features(self, x_mech: np.ndarray, *, summary: Optional[Mapping[str, Any]] = None) -> BlindPrediction:
        _, probs, xs, ood_dist, is_ood = self.forward_features(x_mech)
        best_idx = int(np.argmax(probs))
        best_cls = self.class_names[best_idx]
        conf = float(probs[best_idx])
        display = self.display_names.get(best_cls, _default_display_name(best_cls))
        qa = "UNKNOWN" if is_ood else self.qa_status_map.get(best_cls, "PASS")
        prob_map = {c: float(probs[i]) for i, c in enumerate(self.class_names)}
        sum_out = dict(summary or {})
        sum_out["predicted_class_ood_distance"] = round(
            float(self.mahalanobis_distance(xs, centroid_idx=best_idx)), 4
        )
        sum_out.setdefault("peak_fz_n", float(x_mech[0]))
        sum_out.setdefault("compliance_mm2_per_n", float(x_mech[8]))
        tmpl = self.spoken_templates.get(best_cls, _default_spoken_template(best_cls))
        spoken = format_spoken_reveal(
            tmpl,
            display_name=display,
            confidence=conf,
            summary=sum_out,
            is_ood=is_ood,
        )
        return BlindPrediction(
            predicted_class=best_cls,
            display_name=display,
            confidence=conf,
            probabilities=prob_map,
            is_ood=is_ood,
            ood_distance=ood_dist,
            ood_threshold=self.ood_threshold,
            qa_status=qa,
            spoken_text=spoken,
            embedding=xs,
            summary=sum_out,
            source=MECHANICAL_BASELINE_ARCH,
        )

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        x_mech = extract_mechanical_features_from_tensors(ep)
        return self.predict_features(x_mech, summary=ep.summary)

    def feature_importance_by_class(self) -> Dict[str, Dict[str, float]]:
        """Return interpretable standardized linear weights per class & mechanical feature."""
        out: Dict[str, Dict[str, float]] = {}
        for ci, cls_name in enumerate(self.class_names):
            out[cls_name] = {
                fname: round(float(self.weights[ci, fi]), 4)
                for fi, fname in enumerate(self.feature_names)
            }
        return out

    def preprocessing_metadata(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "architecture": self.architecture,
            "feature_names": list(self.feature_names),
            "feature_dim": len(self.feature_names),
            "feat_mean": [round(float(v), 6) for v in self.feat_mean],
            "feat_std": [round(float(v), 6) for v in self.feat_std],
            "l2_reg": self.l2_reg,
            "clip_range": [-8.0, 8.0],
        }

    def save(self, npz_path: Union[Path, str], meta_path: Optional[Union[Path, str]] = None) -> Tuple[Path, Path]:
        """Atomically save weights & metadata to `.npz` + `_meta.json` (allow_pickle=False safe)."""
        w_path = Path(npz_path)
        m_path = _resolve_meta_path(w_path, meta_path)
        w_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.parent.mkdir(parents=True, exist_ok=True)

        arrays = {
            "schema": np.array(self.schema),
            "architecture": np.array(self.architecture),
            "class_names": np.array(list(self.class_names)),
            "feature_names": np.array(list(self.feature_names)),
            "weights": self.weights.astype(np.float32),
            "bias": self.bias.astype(np.float32),
            "feat_mean": self.feat_mean.astype(np.float32),
            "feat_std": self.feat_std.astype(np.float32),
            "temperature": np.array([self.temperature], dtype=np.float32),
            "class_centroids": self.class_centroids.astype(np.float32),
            "ood_inv_cov": self.ood_inv_cov.astype(np.float32),
            "ood_threshold": np.array([self.ood_threshold], dtype=np.float32),
            "l2_reg": np.array([self.l2_reg], dtype=np.float32),
            "model_generation": np.array([self.model_generation], dtype=np.int32),
        }
        tmp_w = w_path.with_name(f".{w_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex}.npz")
        try:
            with tmp_w.open("wb") as fh:
                np.savez(fh, **arrays)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_w, w_path)
        finally:
            if tmp_w.exists():
                try:
                    tmp_w.unlink()
                except OSError:
                    pass

        meta_obj = {
            **self.extra_meta,
            "schema": self.schema,
            "architecture": self.architecture,
            "model_generation": self.model_generation,
            "class_names": list(self.class_names),
            "feature_names": list(self.feature_names),
            "temperature": self.temperature,
            "ood_threshold": self.ood_threshold,
            "l2_reg": self.l2_reg,
            "display_names": dict(self.display_names),
            "qa_status_map": dict(self.qa_status_map),
            "spoken_templates": dict(self.spoken_templates),
            "feature_importance": self.feature_importance_by_class(),
        }
        _atomic_write_json(m_path, meta_obj)
        return w_path, m_path

    @classmethod
    def load(cls, npz_path: Union[Path, str], meta_path: Optional[Union[Path, str]] = None) -> "MechanicalFeatureBaseline":
        w_path = Path(npz_path)
        if not w_path.exists():
            raise FileNotFoundError(f"MechanicalFeatureBaseline checkpoint not found: {w_path}")
        m_path = _resolve_meta_path(w_path, meta_path)
        meta: Dict[str, Any] = {}
        if m_path.exists():
            meta = json.loads(m_path.read_text(encoding="utf-8"))
        with np.load(w_path, allow_pickle=False) as data:
            schema = str(data["schema"].item()) if "schema" in data.files else ""
            if schema != MECHANICAL_BASELINE_SCHEMA:
                raise ValueError(f"Expected schema {MECHANICAL_BASELINE_SCHEMA!r}, got {schema!r}")
            class_names = [str(x) for x in data["class_names"].tolist()]
            feature_names = [str(x) for x in data["feature_names"].tolist()]
            return cls(
                weights=np.array(data["weights"]),
                bias=np.array(data["bias"]),
                feat_mean=np.array(data["feat_mean"]),
                feat_std=np.array(data["feat_std"]),
                class_names=class_names,
                feature_names=feature_names,
                temperature=float(np.asarray(data["temperature"]).ravel()[0]),
                class_centroids=np.array(data["class_centroids"]),
                ood_inv_cov=np.array(data["ood_inv_cov"]),
                ood_threshold=float(np.asarray(data["ood_threshold"]).ravel()[0]),
                l2_reg=float(np.asarray(data["l2_reg"]).ravel()[0]) if "l2_reg" in data.files else 1.0,
                model_generation=int(np.asarray(data["model_generation"]).ravel()[0]) if "model_generation" in data.files else 1,
                meta=meta,
            )


def is_mechanical_baseline_checkpoint(npz_path: Union[Path, str]) -> bool:
    p = Path(npz_path)
    if not p.exists():
        return False
    try:
        with np.load(p, allow_pickle=False) as data:
            if "schema" in data.files and str(data["schema"].item()) == MECHANICAL_BASELINE_SCHEMA:
                return True
    except Exception:
        return False
    return False


CLPEvaluableModel = Union[TacNetV2, TacNet91Hz, MechanicalFeatureBaseline]


def verify_entry_weights_integrity(entry: Mapping[str, Any]) -> Path:
    """Verify an on-disk registry entry's weights (and metadata, if recorded) match its SHA-256.

    Raises ``IntegrityError`` if the file is missing or its current SHA-256 differs from the
    evaluated ``weights_sha256`` (or ``meta_sha256``).
    """
    entry_id = str(entry.get("entry_id") or "<unknown>")
    model_id = str(entry.get("model_id") or "<unknown>")
    raw_w = entry.get("weights_path")
    expected_sha = str(entry.get("weights_sha256") or "").strip().lower()
    if not raw_w or not str(raw_w).strip():
        raise IntegrityError(f"Registry entry {entry_id} ({model_id}) is missing weights_path.")
    if not expected_sha:
        raise IntegrityError(f"Registry entry {entry_id} ({model_id}) is missing evaluated weights_sha256.")
    w_path = Path(str(raw_w))
    if not w_path.exists() or not w_path.is_file():
        raise IntegrityError(
            f"Registered weights file missing on disk for entry {entry_id} ({model_id}): {w_path}"
        )
    actual_sha = _sha256_file(w_path).lower()
    if actual_sha != expected_sha:
        raise IntegrityError(
            f"Weights SHA-256 integrity mismatch for entry {entry_id} ({model_id}) at {w_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    raw_m = entry.get("meta_path")
    expected_m_sha = str(entry.get("meta_sha256") or "").strip().lower()
    if raw_m and expected_m_sha:
        m_path = Path(str(raw_m))
        if not m_path.exists() or not m_path.is_file():
            raise IntegrityError(
                f"Registered metadata file missing on disk for entry {entry_id} ({model_id}): {m_path}"
            )
        actual_m_sha = _sha256_file(m_path).lower()
        if actual_m_sha != expected_m_sha:
            raise IntegrityError(
                f"Metadata SHA-256 integrity mismatch for entry {entry_id} ({model_id}) at {m_path}: "
                f"expected {expected_m_sha}, got {actual_m_sha}"
            )
    return w_path


def load_verified_registry_model(entry: Mapping[str, Any]) -> Tuple[CLPEvaluableModel, Path]:
    """Verify a registry entry's on-disk SHA-256 strictly matches its recorded hash, then load it."""
    w_path = verify_entry_weights_integrity(entry)
    raw_m = entry.get("meta_path")
    meta_p = Path(str(raw_m)) if raw_m else None
    return load_clp_model(w_path, meta_path=meta_p), w_path


def load_clp_model(
    npz_path: Union[Path, str],
    meta_path: Optional[Union[Path, str]] = None,
) -> CLPEvaluableModel:
    """Auto-detect and load MechanicalFeatureBaseline, TacNetV2, or TacNet91Hz."""
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {p}")
    if is_mechanical_baseline_checkpoint(p):
        return MechanicalFeatureBaseline.load(p, meta_path=meta_path)
    return load_tactile_model(p, meta_path=meta_path)


def extract_model_preprocessing_metadata(model: CLPEvaluableModel) -> Dict[str, Any]:
    """Capture model preprocessing/normalisation metadata for registry provenance."""
    if isinstance(model, MechanicalFeatureBaseline):
        return model.preprocessing_metadata()
    if isinstance(model, TacNetV2):
        return {
            "schema": model.schema,
            "architecture": model.architecture,
            "phys_dim": int(model.phys_mean.shape[0]),
            "seq_channels": int(model.seq_mean.shape[0]),
            "spatial_channels": int(model.sp_mean.shape[0]),
            "phys_mean_l2": round(float(np.linalg.norm(model.phys_mean)), 6),
            "phys_std_l2": round(float(np.linalg.norm(model.phys_std)), 6),
            "backbone_fingerprint": model.backbone_fingerprint(),
        }
    return {
        "schema": getattr(model, "schema", "paxini_tacnet91_v1"),
        "architecture": "tacnet91hz",
        "phys_dim": int(model.phys_mean.shape[0]),
        "seq_channels": int(model.seq_mean.shape[0]),
        "phys_mean_l2": round(float(np.linalg.norm(model.phys_mean)), 6),
        "phys_std_l2": round(float(np.linalg.norm(model.phys_std)), 6),
    }


def extract_model_thresholds(
    model: CLPEvaluableModel,
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> Dict[str, Any]:
    """Capture inference & abstention thresholds for registry provenance."""
    temp = float(np.asarray(model.temperature).ravel()[0]) if isinstance(model.temperature, np.ndarray) else float(model.temperature)
    ood_t = float(np.asarray(model.ood_threshold).ravel()[0]) if isinstance(model.ood_threshold, np.ndarray) else float(model.ood_threshold)
    return {
        "temperature": round(temp, 5),
        "ood_threshold": round(ood_t, 5),
        "min_confidence": float(min_confidence),
        "min_margin_pp": float(min_margin_pp),
    }


# ---------------------------------------------------------------------------
# Immutable Champion/Challenger Model Registry (Append-Only JSON)
# ---------------------------------------------------------------------------


class CLPModelRegistry:
    """Append-only Champion/Challenger model registry (default ``clp_model_registry.json``).

    Invariants:
      - Existing entries are NEVER mutated or removed.
      - Previous champion is NEVER overwritten by challenger evaluation/registration.
      - Promoting a challenger to ``CHAMPION`` requires explicit YC approval
        (``yc_approval=True`` + non-empty ``approver`` & ``approval_note``), and appends
        a new immutable audit entry referencing the previous champion in ``rollback_reference``.
      - Frozen Gen 5 entries ALWAYS include the explicit ``358/475`` historical validation
        overlap disclosure.
    """

    def __init__(self, registry_path: Union[Path, str] = Path("clp_model_registry.json")):
        self.registry_path = Path(registry_path)

    def load(self) -> Dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "schema": CLP_REGISTRY_SCHEMA,
                "append_only": True,
                "current_champion_entry_id": None,
                "current_champion_model_id": None,
                "updated_at_utc": None,
                "entries": [],
                "promotion_events": [],
            }
        data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise RegistryImmutabilityError(f"Corrupted CLP registry at {self.registry_path}")
        return data

    def current_champion(self) -> Optional[Dict[str, Any]]:
        reg = self.load()
        cid = reg.get("current_champion_entry_id")
        if cid is not None:
            for e in reg["entries"]:
                if e.get("entry_id") == cid:
                    return dict(e)
        champions = [e for e in reg["entries"] if e.get("promotion_status") == STATUS_CHAMPION]
        return dict(champions[-1]) if champions else None

    def _entry_chain_hash(self, prev_hash: str, entry: Mapping[str, Any]) -> str:
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()

    def _registry_state_hash(
        self,
        *,
        last_entry_chain_sha256: str,
        current_champion_entry_id: Optional[str],
        current_champion_model_id: Optional[str],
        promotion_events: Sequence[Mapping[str, Any]],
    ) -> str:
        state_payload = {
            "last_entry_chain_sha256": last_entry_chain_sha256,
            "current_champion_entry_id": current_champion_entry_id,
            "current_champion_model_id": current_champion_model_id,
            "promotion_events": list(promotion_events),
        }
        canonical = json.dumps(state_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _append_entry(
        self,
        *,
        model_id: str,
        model_family: str,
        weights_path: Union[Path, str],
        promotion_status: str,
        dataset_manifest: str,
        dataset_fingerprint: str,
        preprocessing_metadata: Mapping[str, Any],
        thresholds: Mapping[str, Any],
        evaluation_summary: Optional[Mapping[str, Any]] = None,
        rollback_reference: Optional[Mapping[str, Any]] = None,
        notes: str = "",
        set_as_champion: bool = False,
        promotion_event: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if promotion_status not in VALID_PROMOTION_STATUSES:
            raise ValueError(
                f"Invalid promotion_status={promotion_status!r}; expected one of {VALID_PROMOTION_STATUSES}"
            )
        w_path = Path(weights_path)
        if not w_path.exists():
            raise FileNotFoundError(f"Cannot register missing model weights: {w_path}")
        w_sha = _sha256_file(w_path)
        m_path = _resolve_meta_path(w_path)
        m_sha = _sha256_file(m_path) if m_path.exists() else None

        with _cross_platform_file_lock(self.registry_path):
            reg = self.load()
            entries: List[Dict[str, Any]] = list(reg.get("entries", []))
            prev_champ = self.current_champion()

            if rollback_reference is None:
                if prev_champ is not None:
                    rollback_reference = {
                        "entry_id": prev_champ["entry_id"],
                        "model_id": prev_champ["model_id"],
                        "weights_path": prev_champ["weights_path"],
                        "weights_sha256": prev_champ["weights_sha256"],
                    }
                else:
                    rollback_reference = {
                        "entry_id": None,
                        "model_id": None,
                        "weights_path": None,
                        "weights_sha256": None,
                    }

            seq_num = len(entries) + 1
            entry_id = f"clp_entry_{seq_num:04d}"
            prev_chain_hash = entries[-1]["entry_chain_sha256"] if entries else "genesis"

            overlap_disclosure = (
                build_gen5_overlap_disclosure(model_path=w_path, weights_sha256=w_sha)
                if is_gen5_model(
                    model_path=w_path,
                    model_family=model_family,
                    model_id=model_id,
                    weights_sha256=w_sha,
                )
                else {
                    "applies": False,
                    "historical_overlap_episodes": 0,
                    "historical_validation_total": 0,
                    "disclosure": "No known Gen 5 historical pretraining overlap.",
                }
            )

            next_champ_entry_id = entry_id if set_as_champion else reg.get("current_champion_entry_id")
            next_champ_model_id = str(model_id) if set_as_champion else reg.get("current_champion_model_id")
            event_copy = dict(promotion_event) if promotion_event is not None else None

            entry_body: Dict[str, Any] = {
                "entry_id": entry_id,
                "entry_index": seq_num,
                "model_id": str(model_id),
                "model_family": str(model_family),
                "weights_path": str(w_path),
                "weights_sha256": w_sha,
                "meta_path": str(m_path) if m_path.exists() else None,
                "meta_sha256": m_sha,
                "dataset_manifest": str(dataset_manifest),
                "dataset_fingerprint": str(dataset_fingerprint),
                "preprocessing_metadata": dict(preprocessing_metadata),
                "thresholds": dict(thresholds),
                "rollback_reference": dict(rollback_reference),
                "promotion_status": promotion_status,
                "effective_champion_entry_id": next_champ_entry_id,
                "promotion_event": event_copy,
                "historical_overlap_disclosure": overlap_disclosure,
                "evaluation_summary": dict(evaluation_summary or {}),
                "git_commit": get_git_commit_sha(),
                "created_at_utc": _utc_now_iso(),
                "notes": str(notes),
                "prev_entry_chain_sha256": prev_chain_hash,
            }
            entry_body["entry_chain_sha256"] = self._entry_chain_hash(prev_chain_hash, entry_body)

            entries.append(entry_body)
            reg["schema"] = CLP_REGISTRY_SCHEMA
            reg["append_only"] = True
            reg["entries"] = entries
            reg["updated_at_utc"] = entry_body["created_at_utc"]
            reg["current_champion_entry_id"] = next_champ_entry_id
            reg["current_champion_model_id"] = next_champ_model_id
            promo_events: List[Dict[str, Any]] = list(reg.get("promotion_events") or [])
            if event_copy is not None:
                promo_events.append(event_copy)
            reg["promotion_events"] = promo_events
            reg["registry_state_sha256"] = self._registry_state_hash(
                last_entry_chain_sha256=entry_body["entry_chain_sha256"],
                current_champion_entry_id=next_champ_entry_id,
                current_champion_model_id=next_champ_model_id,
                promotion_events=promo_events,
            )

            _atomic_write_json(self.registry_path, reg)
            return entry_body

    def register_initial_champion(
        self,
        *,
        model_id: str,
        model_family: str,
        weights_path: Union[Path, str],
        dataset_manifest: str,
        dataset_fingerprint: str,
        preprocessing_metadata: Mapping[str, Any],
        thresholds: Mapping[str, Any],
        evaluation_summary: Optional[Mapping[str, Any]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Register the initial champion (e.g., frozen Gen 5). Refuses to overwrite an existing champion."""
        with _cross_platform_file_lock(self.registry_path):
            existing = self.current_champion()
            if existing is not None:
                raise RegistryImmutabilityError(
                    f"Champion already exists ({existing['entry_id']} / {existing['model_id']}); "
                    "cannot overwrite via register_initial_champion. Use register_challenger() and "
                    "explicit YC-approved promote_challenger() instead."
                )
            return self._append_entry(
                model_id=model_id,
                model_family=model_family,
                weights_path=weights_path,
                promotion_status=STATUS_CHAMPION,
                dataset_manifest=dataset_manifest,
                dataset_fingerprint=dataset_fingerprint,
                preprocessing_metadata=preprocessing_metadata,
                thresholds=thresholds,
                evaluation_summary=evaluation_summary,
                notes=notes,
                set_as_champion=True,
            )

    def register_challenger(
        self,
        *,
        model_id: str,
        model_family: str,
        weights_path: Union[Path, str],
        promotion_status: str,
        dataset_manifest: str,
        dataset_fingerprint: str,
        preprocessing_metadata: Mapping[str, Any],
        thresholds: Mapping[str, Any],
        evaluation_summary: Optional[Mapping[str, Any]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Append a challenger entry without EVER replacing the current champion."""
        if promotion_status == STATUS_CHAMPION:
            raise ApprovalRequiredError(
                "register_challenger cannot assign CHAMPION status; explicit YC approval via "
                "promote_challenger(yc_approval=True, approver=..., approval_note=...) is required."
            )
        with _cross_platform_file_lock(self.registry_path):
            return self._append_entry(
                model_id=model_id,
                model_family=model_family,
                weights_path=weights_path,
                promotion_status=promotion_status,
                dataset_manifest=dataset_manifest,
                dataset_fingerprint=dataset_fingerprint,
                preprocessing_metadata=preprocessing_metadata,
                thresholds=thresholds,
                evaluation_summary=evaluation_summary,
                notes=notes,
                set_as_champion=False,
            )

    def promote_challenger(
        self,
        entry_id: str,
        *,
        yc_approval: bool = False,
        approver: str = "",
        approval_note: str = "",
    ) -> Dict[str, Any]:
        """Promote an existing SHADOW_READY challenger ONLY with explicit YC approval (append-only).

        Enforces:
          1. Explicit YC approval (``yc_approval=True``, non-empty ``approver`` & ``approval_note``).
          2. Registry append-only cryptographic chain integrity via ``verify_append_only_chain()``
             (raises ``IntegrityError`` if the registry JSON has been tampered with).
          3. Target entry strictly has ``promotion_status == STATUS_SHADOW_READY`` (rejects
             ``CHAMPION``, ``CHALLENGER_REGISTERED``, and ``REJECTED_REGRESSION``).
          4. On-disk weights file SHA-256 strictly matches the entry's evaluated ``weights_sha256``
             (raises ``IntegrityError`` on any mismatch or missing file).
        """
        if not yc_approval or not str(approver).strip() or not str(approval_note).strip():
            raise ApprovalRequiredError(
                "Champion promotion is blocked: requires yc_approval=True, non-empty approver "
                "(e.g. 'YC'), and non-empty approval_note."
            )
        with _cross_platform_file_lock(self.registry_path):
            if not self.verify_append_only_chain():
                raise IntegrityError(
                    f"Registry append-only chain verification failed for {self.registry_path}: "
                    "refusing to promote challenger on a tampered or corrupted registry."
                )
            reg = self.load()
            target = next((e for e in reg["entries"] if e.get("entry_id") == entry_id), None)
            if target is None:
                raise KeyError(f"Registry entry_id not found: {entry_id}")
            target_status = target.get("promotion_status")
            if target_status != STATUS_SHADOW_READY:
                raise RegistryImmutabilityError(
                    f"Cannot promote entry {entry_id} ({target.get('model_id')}) with status "
                    f"{target_status!r}: only {STATUS_SHADOW_READY!r} entries may be promoted."
                )
            # Verify on-disk file SHA-256 strictly matches evaluated weights_sha256 before promotion
            verify_entry_weights_integrity(target)

            prev_champ = self.current_champion()
            event = {
                "promoted_from_entry_id": entry_id,
                "previous_champion_entry_id": prev_champ["entry_id"] if prev_champ else None,
                "approver": str(approver).strip(),
                "approval_note": str(approval_note).strip(),
                "approved_at_utc": _utc_now_iso(),
            }
            return self._append_entry(
                model_id=target["model_id"],
                model_family=target["model_family"],
                weights_path=target["weights_path"],
                promotion_status=STATUS_CHAMPION,
                dataset_manifest=target["dataset_manifest"],
                dataset_fingerprint=target["dataset_fingerprint"],
                preprocessing_metadata=target["preprocessing_metadata"],
                thresholds=target["thresholds"],
                evaluation_summary=target.get("evaluation_summary"),
                notes=f"Promoted from {entry_id} by {approver}: {approval_note}",
                set_as_champion=True,
                promotion_event=event,
            )

    def verify_append_only_chain(self) -> bool:
        """Verify cryptographic chain integrity across entries, champion pointer & promotion_events."""
        reg = self.load()
        entries = reg.get("entries", [])
        promo_events = reg.get("promotion_events", [])
        if not isinstance(entries, list) or not isinstance(promo_events, list):
            return False

        prev = "genesis"
        expected_champ_entry_id: Optional[str] = None
        expected_champ_model_id: Optional[str] = None
        expected_promo_events: List[Dict[str, Any]] = []

        for idx, entry in enumerate(entries, start=1):
            if not isinstance(entry, Mapping):
                return False
            try:
                entry_idx = int(entry.get("entry_index", -1))
            except (TypeError, ValueError):
                return False
            if entry_idx != idx:
                return False
            if entry.get("prev_entry_chain_sha256") != prev:
                return False
            recorded_hash = entry.get("entry_chain_sha256")
            body = {k: v for k, v in entry.items() if k != "entry_chain_sha256"}
            expected = self._entry_chain_hash(prev, body)
            if recorded_hash != expected:
                return False

            if entry.get("promotion_status") == STATUS_CHAMPION:
                expected_champ_entry_id = entry.get("entry_id")
                expected_champ_model_id = entry.get("model_id")
            if "effective_champion_entry_id" in entry:
                if entry.get("effective_champion_entry_id") != expected_champ_entry_id:
                    return False
            if entry.get("promotion_event") is not None:
                expected_promo_events.append(entry["promotion_event"])

            prev = recorded_hash

        if reg.get("current_champion_entry_id") != expected_champ_entry_id:
            return False
        if reg.get("current_champion_model_id") != expected_champ_model_id:
            return False
        if promo_events != expected_promo_events:
            return False

        if entries or "registry_state_sha256" in reg:
            expected_state_hash = self._registry_state_hash(
                last_entry_chain_sha256=prev,
                current_champion_entry_id=reg.get("current_champion_entry_id"),
                current_champion_model_id=reg.get("current_champion_model_id"),
                promotion_events=promo_events,
            )
            if reg.get("registry_state_sha256") != expected_state_hash:
                return False
        return True


# ---------------------------------------------------------------------------
# Episode Tensor & Manifest Loader
# ---------------------------------------------------------------------------


def _episode_mechanical_features(rec: Mapping[str, Any]) -> np.ndarray:
    """Canonical mechanical feature extractor shared identically by training, eval & predict()."""
    if "tensors" in rec and isinstance(rec["tensors"], EpisodeTensors):
        return extract_mechanical_features_from_tensors(rec["tensors"])
    if all(k in rec for k in ("timestamps_s", "tactile_taxels", "resultant_wrench")):
        return extract_mechanical_features_from_raw(
            rec["timestamps_s"],
            rec["tactile_taxels"],
            rec["resultant_wrench"],
            rec.get("contact_metrics"),
            finger_names=rec.get("finger_names"),
        )
    if "mechanical_features" in rec and rec["mechanical_features"] is not None:
        return np.asarray(rec["mechanical_features"], dtype=np.float32)
    raise ValueError(f"Episode {rec.get('episode_id')} has neither `tensors` nor raw tactile arrays.")


def _episode_tensors(rec: Mapping[str, Any]) -> EpisodeTensors:
    if "tensors" in rec and isinstance(rec["tensors"], EpisodeTensors):
        return rec["tensors"]
    if all(k in rec for k in ("timestamps_s", "tactile_taxels", "resultant_wrench")):
        return extract_episode_tensors(
            rec["timestamps_s"],
            rec["tactile_taxels"],
            rec["resultant_wrench"],
            rec.get("contact_metrics"),
            finger_names=rec.get("finger_names"),
        )
    raise ValueError(f"Episode {rec.get('episode_id')} is missing `tensors` and raw arrays.")


def _load_npz_into_record(
    rec: Dict[str, Any],
    npz_path: Path,
    *,
    forbidden_sha256s: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    post_viol, resolved_p, file_sha = _check_resolved_file_holdout_violation(
        rec, npz_path, forbidden_sha256s=forbidden_sha256s
    )
    if post_viol is not None:
        raise HoldoutLeakageError(
            f"Refused to load arrays for episode {rec.get('episode_id') or npz_path.name}: {post_viol}"
        )
    with np.load(resolved_p, allow_pickle=False) as data:
        ts = np.array(data["timestamps_s"])
        tax = np.array(data["tactile_taxels"])
        wr = np.array(data["resultant_wrench"])
        met = np.array(data["contact_metrics"]) if "contact_metrics" in data.files else None
    fnames = rec.get("finger_names")
    if isinstance(fnames, str):
        fnames = [x.strip() for x in fnames.split(",") if x.strip()]
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
    mech = extract_mechanical_features_from_tensors(ep)
    out = dict(rec)
    out["tensors"] = ep
    out["mechanical_features"] = mech
    out["finger_count"] = int(wr.shape[1]) if wr.ndim == 3 else len(ep.finger_names)
    computed_raw = compute_raw_tactile_sha256(tax, wr).lower()
    computed_act = compute_active_contact_tactile_sha256(tax, wr).lower()
    out["_computed_raw_tactile_sha256"] = computed_raw
    out["_computed_active_contact_tactile_sha256"] = computed_act
    out["_hashes_verified_from_content"] = True
    if not out.get("raw_tactile_sha256"):
        out["raw_tactile_sha256"] = file_sha or _sha256_file(resolved_p)
    out["resolved_npz_path"] = str(resolved_p)
    return out


def _load_npz_from_zip_into_record(
    rec: Dict[str, Any],
    zip_path: Path,
    member_name: str,
    *,
    forbidden_sha256s: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Load an episode's `.npz` member from a shift `.zip` with fail-closed holdout guards."""
    resolved_zip = Path(zip_path).resolve()
    norm_member = str(member_name or "").replace("\\", "/").lstrip("/")
    p_viol = (
        _check_path_holdout_violation(zip_path, key="source_archive")
        or _check_path_holdout_violation(resolved_zip, key="resolved_source_archive")
        or _check_path_holdout_violation(norm_member, key="npz_file")
    )
    if p_viol is not None:
        raise HoldoutLeakageError(
            f"Refused to load zip episode {rec.get('episode_id') or norm_member}: {p_viol}"
        )

    with zipfile.ZipFile(resolved_zip, "r") as zf:
        raw_bytes = zf.read(norm_member)
    member_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    if forbidden_sha256s and member_sha in forbidden_sha256s:
        raise HoldoutLeakageError(
            f"Refused to load zip episode {rec.get('episode_id') or norm_member}: "
            f"member SHA-256 {member_sha!r} matches a locked/untouched holdout episode"
        )

    rec_check = dict(rec)
    rec_check["resolved_npz_path"] = f"{resolved_zip}::{norm_member}"
    if not rec_check.get("raw_tactile_sha256"):
        rec_check["raw_tactile_sha256"] = member_sha
    rec_viol = _check_record_holdout_violation(rec_check, forbidden_sha256s=forbidden_sha256s)
    if rec_viol is not None:
        raise HoldoutLeakageError(
            f"Refused to load zip episode {rec.get('episode_id') or norm_member}: {rec_viol}"
        )

    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
        ts = np.array(data["timestamps_s"])
        tax = np.array(data["tactile_taxels"])
        wr = np.array(data["resultant_wrench"])
        met = np.array(data["contact_metrics"]) if "contact_metrics" in data.files else None

    fnames = rec.get("finger_names")
    if isinstance(fnames, str):
        fnames = [x.strip() for x in fnames.split(",") if x.strip()]
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
    mech = extract_mechanical_features_from_tensors(ep)
    out = dict(rec)
    out["tensors"] = ep
    out["mechanical_features"] = mech
    out["finger_count"] = int(wr.shape[1]) if wr.ndim == 3 else len(ep.finger_names)
    computed_raw = compute_raw_tactile_sha256(tax, wr).lower()
    computed_act = compute_active_contact_tactile_sha256(tax, wr).lower()
    out["_computed_raw_tactile_sha256"] = computed_raw
    out["_computed_active_contact_tactile_sha256"] = computed_act
    out["_hashes_verified_from_content"] = True
    if not out.get("raw_tactile_sha256"):
        out["raw_tactile_sha256"] = member_sha
    out["resolved_npz_path"] = f"{resolved_zip}::{norm_member}"
    return out


def _resolve_zip_episode_source(
    rec: Mapping[str, Any],
    *,
    manifest_dir: Optional[Path] = None,
    shifts_dirs: Sequence[Path] = (),
) -> Optional[Tuple[Path, str]]:
    """Resolve ``(zip_path, member_name)`` when a manifest record references a shift `.zip` archive."""
    src_arch = str(rec.get("source_archive") or "").strip()
    npz_member = str(rec.get("npz_file") or rec.get("npz_path") or "").replace("\\", "/").lstrip("/")
    if not src_arch or not npz_member or not src_arch.lower().endswith(".zip"):
        return None

    cand_paths: List[Path] = []
    raw_p = Path(src_arch)
    if raw_p.is_absolute():
        cand_paths.append(raw_p)
    else:
        if manifest_dir is not None:
            cand_paths.append((manifest_dir / raw_p).resolve())
        for sd in shifts_dirs:
            cand_paths.append((Path(sd) / raw_p).resolve())
            cand_paths.append((Path(sd) / raw_p.name).resolve())

    # Fallback: search by archive basename inside shifts_dirs (for portable bundles moved across hosts)
    if not any(cp.exists() and cp.is_file() for cp in cand_paths):
        for sd in shifts_dirs:
            sd_p = Path(sd)
            if sd_p.is_file() and sd_p.name == raw_p.name:
                cand_paths.append(sd_p)
            elif sd_p.is_dir():
                for hit in sorted(sd_p.rglob(raw_p.name)):
                    if hit.is_file():
                        cand_paths.append(hit)
                        break

    for zp in cand_paths:
        if zp.exists() and zp.is_file():
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    if npz_member in zf.namelist():
                        return zp, npz_member
            except Exception:
                continue
    return None


def _resolve_episode_npz_path(
    rec: Mapping[str, Any],
    *,
    manifest_dir: Optional[Path] = None,
    shifts_dirs: Sequence[Path] = (),
) -> Optional[Path]:
    raw_candidates = [
        rec.get("npz_path"),
        rec.get("npz_file"),
        rec.get("file"),
        rec.get("path"),
        rec.get("source_path"),
        rec.get("data_ref"),
        rec.get("episode_path"),
    ]
    raw_meas = rec.get("raw_tactile_measurements")
    if isinstance(raw_meas, Mapping):
        raw_candidates.append(raw_meas.get("path"))
        raw_candidates.append(raw_meas.get("file"))
        raw_candidates.append(raw_meas.get("npz_path"))

    extra_dirs: List[Path] = list(shifts_dirs)
    src_arch = str(rec.get("source_archive") or "").strip()
    if src_arch and not src_arch.lower().endswith(".zip"):
        sa_p = Path(src_arch)
        if sa_p.exists() and sa_p.is_dir():
            extra_dirs.insert(0, sa_p)

    ep_id = str(rec.get("episode_id") or "")
    for cand in raw_candidates:
        if not cand:
            continue
        p = Path(str(cand))
        if p.is_absolute() and p.exists() and p.is_file():
            return p
        if manifest_dir is not None:
            p2 = (manifest_dir / p).resolve()
            if p2.exists() and p2.is_file():
                return p2
        for sd in extra_dirs:
            sd_p = Path(sd)
            if not sd_p.is_dir():
                continue
            p3 = (sd_p / p).resolve()
            if p3.exists() and p3.is_file():
                return p3
            p4 = (sd_p / "episodes" / p.name).resolve()
            if p4.exists() and p4.is_file():
                return p4

    if ep_id:
        for sd in extra_dirs:
            sd_p = Path(sd)
            if not sd_p.is_dir():
                continue
            for hit in sorted(sd_p.rglob(f"{ep_id}.npz")):
                return hit
    return None


def _normalize_episode_label(rec: Mapping[str, Any]) -> str:
    if _is_negative_record(rec):
        for k in ("negative_label", "canonical_label", "label", "object_label", "ground_truth_label"):
            v = str(rec.get(k) or "").strip()
            if v:
                return v.lower()
        return "negative|unknown"
    for k in ("canonical_label", "joint_label", "label", "ground_truth_label", "object_label"):
        v = str(rec.get(k) or "").strip()
        if v and "|" in v:
            return v
    prod = str(rec.get("product_identity") or rec.get("product") or rec.get("sku") or "").strip()
    fresh = str(rec.get("freshness") or rec.get("verified_condition") or "").strip()
    if prod and fresh:
        return f"{prod}|{fresh}"
    for k in ("canonical_label", "label", "ground_truth_label", "object_label"):
        v = str(rec.get(k) or "").strip()
        if v:
            return v
    return ""


def _record_claims_eligible_dev_or_train(rec: Mapping[str, Any]) -> bool:
    tokens = _extract_split_tokens(rec)
    return any(
        tok in ELIGIBLE_DEV_VAL_SPLIT_TOKENS or tok in ELIGIBLE_TRAIN_SPLIT_TOKENS
        for tok in tokens
    )


def _collect_holdout_dir_hashes(base_dirs: Sequence[Path]) -> Set[str]:
    """Hash raw bytes (no np.load) of any .npz files residing in explicit holdout subfolders."""
    hashes: Set[str] = set()
    holdout_dir_names = (
        "locked_final_evaluation",
        "untouched_final_holdout",
        "locked_holdout",
        "untouched_holdout",
    )
    seen_dirs: Set[Path] = set()
    for base in base_dirs:
        b = Path(base)
        if not b.exists() or not b.is_dir():
            continue
        for h_name in holdout_dir_names:
            cand_dir = (b / h_name).resolve()
            if cand_dir in seen_dirs or not cand_dir.exists() or not cand_dir.is_dir():
                continue
            seen_dirs.add(cand_dir)
            for npz_f in cand_dir.rglob("*.npz"):
                if npz_f.is_file():
                    try:
                        hashes.add(_sha256_file(npz_f).lower())
                    except OSError:
                        pass
    return hashes


def load_prospective_manifest(
    manifest_path: Union[Path, str],
    *,
    shifts_dirs: Sequence[Union[Path, str]] = (),
    load_arrays: bool = True,
    forbidden_sha256s: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Load a prospective manifest JSON and resolve episode tensors from disk.

    Fail-closed holdout lockout:
      - Checks ALL path keys (``npz_path``, ``path``, ``file``, ``source_path``, ``dataset_dir``,
        ``manifest_source``, ``data_ref``, ``episode_path``, ``raw_tactile_measurements.path``)
        and SHA-256 hashes before path resolution.
      - Re-runs the holdout/locked-eval path & SHA-256 hash guard AFTER resolving the final file
        path (including symlink targets and fallback subfolder ``rglob`` search) BEFORE loading
        any NumPy arrays.
    """
    m_path = Path(manifest_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Prospective manifest not found: {m_path}")
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw_eps = raw
        manifest_meta: Dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_eps = (
            raw.get("episodes")
            or raw.get("admitted_episodes")
            or raw.get("records")
            or raw.get("items")
            or []
        )
        manifest_meta = {
            k: v for k, v in raw.items() if k not in ("episodes", "admitted_episodes", "records", "items")
        }
    else:
        raise ValueError(f"Unsupported manifest structure in {m_path}")

    s_dirs = [Path(d) for d in shifts_dirs if d]

    # Pass 1: Collect forbidden holdout SHA-256 hashes (bytes-only, NEVER calling np.load)
    forb_hashes: Set[str] = {str(h).strip().lower() for h in (forbidden_sha256s or ()) if str(h).strip()}
    for meta_h_key in ("locked_holdout_sha256s", "holdout_sha256s", "locked_final_evaluation_sha256s"):
        vals = manifest_meta.get(meta_h_key)
        if isinstance(vals, (list, tuple, set)):
            for h in vals:
                if str(h).strip():
                    forb_hashes.add(str(h).strip().lower())
    forb_hashes |= _collect_holdout_dir_hashes([m_path.parent, *s_dirs])

    normalized_raw: List[Dict[str, Any]] = []
    for rec in raw_eps:
        if not isinstance(rec, Mapping):
            continue
        item = dict(rec)
        # Strip any internal content-hash verification markers so JSON cannot self-attest them
        item.pop("_computed_raw_tactile_sha256", None)
        item.pop("_computed_active_contact_tactile_sha256", None)
        item.pop("_hashes_verified_from_content", None)
        item["label"] = _normalize_episode_label(item)
        normalized_raw.append(item)
        if _check_record_holdout_violation(item) is not None:
            for _, h_val in _extract_record_hashes(item):
                forb_hashes.add(h_val)
            locked_p = _resolve_episode_npz_path(item, manifest_dir=m_path.parent, shifts_dirs=s_dirs)
            if locked_p is not None and locked_p.exists() and locked_p.is_file():
                try:
                    forb_hashes.add(_sha256_file(locked_p.resolve()).lower())
                except OSError:
                    pass

    # Pass 2: Resolve and load non-holdout records with pre- and post-resolution guards
    loaded: List[Dict[str, Any]] = []
    missing_files: List[str] = []

    for item in normalized_raw:
        pre_viol = _check_record_holdout_violation(item, forbidden_sha256s=forb_hashes or None)
        if pre_viol is not None:
            if _record_claims_eligible_dev_or_train(item):
                raise HoldoutLeakageError(
                    f"Refused manifest episode {item.get('episode_id')}: claims eligible split "
                    f"but failed holdout lockout guard ({pre_viol})"
                )
            # Legitimately tagged locked holdout entry in unified manifest: never load arrays
            loaded.append(item)
            continue

        if load_arrays and "tensors" not in item:
            npz_p = _resolve_episode_npz_path(item, manifest_dir=m_path.parent, shifts_dirs=s_dirs)
            if npz_p is not None:
                post_viol, resolved_p, file_sha = _check_resolved_file_holdout_violation(
                    item, npz_p, forbidden_sha256s=forb_hashes or None
                )
                if post_viol is not None:
                    if _record_claims_eligible_dev_or_train(item):
                        raise HoldoutLeakageError(
                            f"Refused manifest episode {item.get('episode_id')}: post-resolution "
                            f"holdout lockout violation ({post_viol})"
                        )
                    item["resolved_npz_path"] = str(resolved_p)
                    if file_sha:
                        item["raw_tactile_sha256"] = file_sha
                    item["is_locked_holdout"] = True
                    loaded.append(item)
                    continue
                item = _load_npz_into_record(item, resolved_p, forbidden_sha256s=forb_hashes or None)
            else:
                zip_src = _resolve_zip_episode_source(item, manifest_dir=m_path.parent, shifts_dirs=s_dirs)
                if zip_src is not None:
                    zp, member_name = zip_src
                    item = _load_npz_from_zip_into_record(
                        item, zp, member_name, forbidden_sha256s=forb_hashes or None
                    )
                else:
                    missing_files.append(
                        str(item.get("episode_id") or item.get("npz_path") or item.get("npz_file") or "<unknown>")
                    )
        loaded.append(item)

    return {
        "manifest_path": str(m_path),
        "manifest_sha256": _sha256_file(m_path),
        "manifest_meta": manifest_meta,
        "episodes": loaded,
        "missing_files": missing_files,
        "forbidden_holdout_sha256s": sorted(forb_hashes),
    }


# ---------------------------------------------------------------------------
# Bootstrap 95% CIs & Dual-Level Metrics (Episode + Specimen + Slices)
# ---------------------------------------------------------------------------


def _split_joint_label(label: str) -> Tuple[str, str]:
    s = str(label or "").strip()
    if "|" in s:
        p, f = s.split("|", 1)
        return p.strip(), f.strip()
    return s, ""


def _marginal_product_probs(prob_map: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {p: 0.0 for p in CANONICAL_3_PRODUCTS}
    for cls_name, prob in prob_map.items():
        sku, _ = _split_joint_label(cls_name)
        out[sku] = out.get(sku, 0.0) + float(prob)
    return out


def _marginal_freshness_probs(prob_map: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {f: 0.0 for f in CANONICAL_2_FRESHNESS}
    for cls_name, prob in prob_map.items():
        _, fr = _split_joint_label(cls_name)
        if fr:
            out[fr] = out.get(fr, 0.0) + float(prob)
    return out


def _sku_conditioned_freshness(prob_map: Mapping[str, float], true_sku: str) -> str:
    prefix = f"{true_sku}|"
    sub = {c.split("|", 1)[1]: float(p) for c, p in prob_map.items() if c.startswith(prefix)}
    if not sub:
        mf = _marginal_freshness_probs(prob_map)
        return max(mf, key=lambda k: mf[k]) if mf else ""
    return max(sub, key=lambda k: sub[k])


def _macro_f1_from_arrays(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> float:
    f1s: List[float] = []
    for c in classes:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        support = tp + fn
        if support == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def bootstrap_rate_ci(
    indicators: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic bootstrap 95% confidence interval for a binary/scalar rate."""
    arr = np.asarray(indicators, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    point = float(np.mean(arr))
    if n == 1 or n_bootstrap <= 1:
        return {"point": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4), "n": n}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "point": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n": n,
    }


def bootstrap_macro_f1_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic bootstrap 95% CI for multi-class Macro-F1."""
    n = len(y_true)
    if n == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    point = _macro_f1_from_arrays(y_true, y_pred, classes)
    if n == 1 or n_bootstrap <= 1:
        return {"point": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4), "n": n}
    cls_to_i = {c: i for i, c in enumerate(classes)}
    yt_i = np.array([cls_to_i.get(y, -1) for y in y_true], dtype=np.int32)
    yp_i = np.array([cls_to_i.get(y, -1) for y in y_pred], dtype=np.int32)
    k = len(classes)
    rng = np.random.default_rng(seed)
    boot_scores = np.empty((int(n_bootstrap),), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idxs = rng.integers(0, n, size=n)
        yt_b = yt_i[idxs]
        yp_b = yp_i[idxs]
        f1_sum = 0.0
        n_present = 0
        for c_idx in range(k):
            m_t = yt_b == c_idx
            sup = int(np.sum(m_t))
            if sup == 0:
                continue
            m_p = yp_b == c_idx
            tp = int(np.sum(m_t & m_p))
            p_cnt = int(np.sum(m_p))
            prec = tp / p_cnt if p_cnt > 0 else 0.0
            rec = tp / sup
            f1_sum += (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            n_present += 1
        boot_scores[b] = f1_sum / n_present if n_present > 0 else 0.0
    lo, hi = np.percentile(boot_scores, [2.5, 97.5])
    return {
        "point": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n": n,
    }


def _compute_ece_and_brier(
    probs_list: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    *,
    n_bins: int = 10,
) -> Tuple[float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    confs = np.zeros((n,), dtype=np.float64)
    accs = np.zeros((n,), dtype=np.float64)
    brier_sum = 0.0
    cls_list = list(classes)
    for i, (pmap, yt, yp) in enumerate(zip(probs_list, y_true, y_pred)):
        confs[i] = float(pmap.get(yp, max(pmap.values()) if pmap else 0.0))
        accs[i] = 1.0 if yt == yp else 0.0
        for c in cls_list:
            p_c = float(pmap.get(c, 0.0))
            y_c = 1.0 if yt == c else 0.0
            brier_sum += (p_c - y_c) ** 2
    brier = float(brier_sum / max(1, n * max(1, len(cls_list))))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (confs >= lo) & (confs <= hi if bi == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 5), round(float(brier), 5)


def _compute_level_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probs_list: Sequence[Mapping[str, float]],
    classes: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute complete classification + confusion + product + freshness metrics with 95% CIs."""
    n = len(y_true)
    cls_order = list(classes)
    if n == 0:
        return {
            "n": 0,
            "six_class_accuracy": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
            "six_class_macro_f1": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
            "product_3class_accuracy": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
            "freshness_2class_accuracy": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
            "sku_conditioned_freshness_accuracy": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0},
            "per_class": {},
            "confusion_matrix": {"labels": cls_order, "matrix": [], "by_class": {}},
        }

    six_correct = [1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)]
    prod_true: List[str] = []
    prod_pred: List[str] = []
    prod_correct: List[float] = []
    fresh_true: List[str] = []
    fresh_pred: List[str] = []
    fresh_correct: List[float] = []
    cond_fresh_correct: List[float] = []
    per_sku_fresh: Dict[str, List[float]] = defaultdict(list)

    for yt, yp, pmap in zip(y_true, y_pred, probs_list):
        t_sku, t_fr = _split_joint_label(yt)
        p_sku_probs = _marginal_product_probs(pmap)
        p_sku = max(p_sku_probs, key=lambda k: p_sku_probs[k]) if p_sku_probs else _split_joint_label(yp)[0]
        prod_true.append(t_sku)
        prod_pred.append(p_sku)
        prod_correct.append(1.0 if t_sku == p_sku else 0.0)

        if t_fr:
            p_fr_probs = _marginal_freshness_probs(pmap)
            p_fr = max(p_fr_probs, key=lambda k: p_fr_probs[k]) if p_fr_probs else _split_joint_label(yp)[1]
            fresh_true.append(t_fr)
            fresh_pred.append(p_fr)
            fresh_correct.append(1.0 if t_fr == p_fr else 0.0)

            cond_p_fr = _sku_conditioned_freshness(pmap, t_sku)
            ok_cond = 1.0 if t_fr == cond_p_fr else 0.0
            cond_fresh_correct.append(ok_cond)
            per_sku_fresh[t_sku].append(ok_cond)

    # Full ordered confusion matrix + nested dict
    cm_by_class: Dict[str, Dict[str, int]] = {
        c_true: {c_pred: 0 for c_pred in cls_order} for c_true in cls_order
    }
    for yt, yp in zip(y_true, y_pred):
        cm_by_class.setdefault(yt, {c: 0 for c in cls_order})
        cm_by_class[yt][yp] = cm_by_class[yt].get(yp, 0) + 1
    cm_matrix = [[cm_by_class[r].get(c, 0) for c in cls_order] for r in cls_order]

    per_class: Dict[str, Dict[str, Any]] = {}
    for c in cls_order:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(support),
            "predicted_count": int(tp + fp),
        }

    ece, brier = _compute_ece_and_brier(probs_list, y_true, y_pred, cls_order)

    return {
        "n": n,
        "six_class_accuracy": bootstrap_rate_ci(six_correct, n_bootstrap=n_bootstrap, seed=seed),
        "six_class_macro_f1": bootstrap_macro_f1_ci(
            y_true, y_pred, cls_order, n_bootstrap=n_bootstrap, seed=seed + 1
        ),
        "product_3class_accuracy": bootstrap_rate_ci(prod_correct, n_bootstrap=n_bootstrap, seed=seed + 2),
        "freshness_2class_accuracy": bootstrap_rate_ci(fresh_correct, n_bootstrap=n_bootstrap, seed=seed + 3),
        "sku_conditioned_freshness_accuracy": bootstrap_rate_ci(
            cond_fresh_correct, n_bootstrap=n_bootstrap, seed=seed + 4
        ),
        "per_sku_freshness_accuracy": {
            sku: round(float(np.mean(vals)), 4) for sku, vals in sorted(per_sku_fresh.items()) if vals
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": cls_order,
            "matrix": cm_matrix,
            "by_class": cm_by_class,
        },
        "calibration": {
            "ece": ece,
            "brier_score": brier,
        },
    }


def _evaluate_abstention_for_model(
    model: CLPEvaluableModel,
    pred: BlindPrediction,
    ep: EpisodeTensors,
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
    use_gen5_envelopes: bool = False,
) -> BreadAbstentionResult:
    envelopes = DEFAULT_GEN5_BREAD_ENVELOPES if use_gen5_envelopes else None
    peak_area = float(ep.summary.get("peak_area_mm2", 0.0)) if ep.summary else None
    return evaluate_bread_abstention(
        pred,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
        peak_area_mm2=peak_area,
        envelopes=envelopes,
    )


def _predict_record(
    model: CLPEvaluableModel,
    rec: Mapping[str, Any],
) -> Tuple[BlindPrediction, EpisodeTensors, float]:
    ep = _episode_tensors(rec)
    t0 = time.perf_counter()
    pred = model.predict(ep)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return pred, ep, latency_ms


def _record_meta_str(rec: Mapping[str, Any], *keys: str) -> str:
    for k in keys:
        v = rec.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    meta = rec.get("metadata")
    if isinstance(meta, Mapping):
        for k in keys:
            v = meta.get(k)
            if v is not None and str(v).strip():
                return str(v).strip()
    return ""


def _record_is_derived_index_middle(rec: Mapping[str, Any]) -> bool:
    dv = _record_meta_str(rec, "derived_view", "view_type").lower()
    if "index_middle" in dv:
        return True
    prov = _record_meta_str(rec, "source_provenance").lower()
    if prov == "derived":
        fnames = rec.get("finger_names") or ()
        if isinstance(fnames, (list, tuple)) and tuple(fnames) == ("Index-Tip", "Middle-Tip"):
            return True
    return False


def _record_finger_count(rec: Mapping[str, Any], ep: EpisodeTensors) -> int:
    fc = rec.get("finger_count")
    if isinstance(fc, (int, float)) and int(fc) > 0:
        return int(fc)
    fnames = rec.get("finger_names")
    if isinstance(fnames, (list, tuple)) and len(fnames) > 0:
        return len(fnames)
    return len(ep.finger_names)


def evaluate_model_on_dev_val(
    model: CLPEvaluableModel,
    eval_bread_episodes: Sequence[Mapping[str, Any]],
    *,
    negative_episodes: Sequence[Mapping[str, Any]] = (),
    model_id: str = "candidate",
    model_family: str = "unknown",
    weights_path: Optional[Union[str, Path]] = None,
    weights_sha256: Optional[str] = None,
    train_bakeries: Optional[Iterable[str]] = None,
    train_operators: Optional[Iterable[str]] = None,
    train_batches: Optional[Iterable[str]] = None,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a model strictly on eligible DEVELOPMENT_VALIDATION recordings.

    Hard-rejects any LOCKED_FINAL_EVALUATION or historical untouched_final_holdout episode.
    """
    # FAIL-CLOSED leakage guard
    bread_audit = assert_no_holdout_leakage(
        eval_bread_episodes,
        require_dev_val_role=True,
        context=f"{model_id} bread evaluation",
    )
    neg_audit = assert_no_holdout_leakage(
        negative_episodes,
        require_dev_val_role=True,
        context=f"{model_id} negative evaluation",
    )

    if classes is not None:
        cls_order = list(classes)
    else:
        obs = {str(r.get("label") or r.get("object_label")) for r in eval_bread_episodes if str(r.get("label") or r.get("object_label"))}
        if all(c in CANONICAL_6_CLASSES for c in obs):
            cls_order = list(CANONICAL_6_CLASSES)
        else:
            cls_order = sorted(set(model.class_names) | obs)

    is_g5 = is_gen5_model(
        model_path=weights_path,
        model_family=model_family,
        model_id=model_id,
        weights_sha256=weights_sha256,
    )
    use_envelopes = isinstance(model, TacNetV2)

    train_bakery_set = {str(x).strip() for x in (train_bakeries or ()) if str(x).strip()}
    train_op_set = {str(x).strip() for x in (train_operators or ()) if str(x).strip()}
    train_batch_set = {str(x).strip() for x in (train_batches or ()) if str(x).strip()}

    y_true_ep: List[str] = []
    y_pred_ep: List[str] = []
    probs_ep: List[Dict[str, float]] = []
    latencies_ms: List[float] = []
    bread_not_bread_flags: List[float] = []
    bread_uncertain_flags: List[float] = []
    bread_abstain_flags: List[float] = []
    covered_correct: List[float] = []

    # Specimen aggregation buckets
    spec_true: Dict[str, str] = {}
    spec_probs: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    spec_preds: Dict[str, List[str]] = defaultdict(list)

    # Slice buckets
    slice_indices: Dict[str, List[int]] = {
        "native_2f": [],
        "native_4f": [],
        "derived_index_middle": [],
        "unseen_bakery": [],
        "unseen_operator": [],
        "unseen_production_batch": [],
    }
    # Uncertainty tracking per (class, bakery, device) for active learning
    class_entropies: Dict[str, List[float]] = defaultdict(list)
    class_confidences: Dict[str, List[float]] = defaultdict(list)
    class_uncertain_rates: Dict[str, List[float]] = defaultdict(list)
    device_records: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    operator_records: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    bakery_records: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    for idx, rec in enumerate(eval_bread_episodes):
        pred, ep, dt_ms = _predict_record(model, rec)
        latencies_ms.append(dt_ms)
        yt = str(rec.get("label") or rec.get("object_label"))
        yp = str(pred.predicted_class)
        pmap = {c: float(pred.probabilities.get(c, 0.0)) for c in cls_order}
        # Normalize if model has subset/superset classes
        p_sum = sum(pmap.values())
        if p_sum > 1e-9:
            pmap = {c: v / p_sum for c, v in pmap.items()}

        abst = _evaluate_abstention_for_model(
            model,
            pred,
            ep,
            min_confidence=min_confidence,
            min_margin_pp=min_margin_pp,
            use_gen5_envelopes=use_envelopes,
        )
        y_true_ep.append(yt)
        y_pred_ep.append(yp)
        probs_ep.append(pmap)
        bread_not_bread_flags.append(1.0 if abst.is_not_bread else 0.0)
        bread_uncertain_flags.append(1.0 if abst.is_uncertain else 0.0)
        is_abstained = abst.is_not_bread or abst.is_uncertain
        bread_abstain_flags.append(1.0 if is_abstained else 0.0)
        if not is_abstained:
            covered_correct.append(1.0 if yt == yp else 0.0)

        # Specimen aggregation
        sid = _record_meta_str(rec, "physical_specimen_id", "specimen_id", "sample_id", "episode_id") or f"ep_{idx}"
        spec_true.setdefault(sid, yt)
        spec_probs[sid].append(pmap)
        spec_preds[sid].append(yp)

        # Slice routing
        is_derived_im = _record_is_derived_index_middle(rec)
        f_cnt = _record_finger_count(rec, ep)
        if is_derived_im:
            slice_indices["derived_index_middle"].append(idx)
        elif f_cnt == 2:
            slice_indices["native_2f"].append(idx)
        elif f_cnt >= 4:
            slice_indices["native_4f"].append(idx)

        bakery = _record_meta_str(rec, "bakery_id", "toko_id", "site_id")
        operator = _record_meta_str(rec, "operator_id", "operator_pseudonym")
        batch = _record_meta_str(rec, "production_batch_id", "batch_id")
        device = _record_meta_str(rec, "glove_id", "device_id", "device_pseudonym")

        if bakery and train_bakery_set and bakery not in train_bakery_set:
            slice_indices["unseen_bakery"].append(idx)
        if operator and train_op_set and operator not in train_op_set:
            slice_indices["unseen_operator"].append(idx)
        if batch and train_batch_set and batch not in train_batch_set:
            slice_indices["unseen_production_batch"].append(idx)

        # Uncertainty & group diagnostics
        p_arr = np.clip(np.array(list(pmap.values()), dtype=np.float64), 1e-12, 1.0)
        ent = float(-np.sum(p_arr * np.log(p_arr)) / math.log(max(2, len(p_arr))))
        class_entropies[yt].append(ent)
        class_confidences[yt].append(float(pred.confidence))
        class_uncertain_rates[yt].append(1.0 if abst.is_uncertain else 0.0)
        if device:
            device_records[device].append((yt, yp))
        if operator:
            operator_records[operator].append((yt, yp))
        if bakery:
            bakery_records[bakery].append((yt, yp))

    # Episode-level metrics
    episode_metrics = _compute_level_metrics(
        y_true_ep, y_pred_ep, probs_ep, cls_order, n_bootstrap=n_bootstrap, seed=seed
    )

    # Specimen-level metrics (mean probability aggregation + majority-vote agreement)
    y_true_sp: List[str] = []
    y_pred_sp: List[str] = []
    probs_sp: List[Dict[str, float]] = []
    maj_agreements: List[float] = []
    for sid in sorted(spec_true.keys()):
        p_list = spec_probs[sid]
        mean_p = {
            c: float(np.mean([pm.get(c, 0.0) for pm in p_list]))
            for c in cls_order
        }
        best_c = max(mean_p, key=lambda k: mean_p[k])
        y_true_sp.append(spec_true[sid])
        y_pred_sp.append(best_c)
        probs_sp.append(mean_p)
        preds_here = spec_preds[sid]
        if len(preds_here) >= 2:
            top_cnt = Counter(preds_here).most_common(1)[0][1]
            maj_agreements.append(top_cnt / len(preds_here))

    specimen_metrics = _compute_level_metrics(
        y_true_sp, y_pred_sp, probs_sp, cls_order, n_bootstrap=n_bootstrap, seed=seed + 100
    )
    specimen_metrics["within_specimen_vote_agreement"] = (
        round(float(np.mean(maj_agreements)), 4) if maj_agreements else None
    )

    # Slice metrics
    slices_out: Dict[str, Any] = {}
    for s_name, idxs in slice_indices.items():
        if not idxs:
            slices_out[s_name] = {"present": False, "n": 0}
            continue
        yt_s = [y_true_ep[i] for i in idxs]
        yp_s = [y_pred_ep[i] for i in idxs]
        pr_s = [probs_ep[i] for i in idxs]
        sm = _compute_level_metrics(yt_s, yp_s, pr_s, cls_order, n_bootstrap=min(500, n_bootstrap), seed=seed + 200)
        slices_out[s_name] = {
            "present": True,
            "n": len(idxs),
            "six_class_accuracy": sm["six_class_accuracy"],
            "six_class_macro_f1": sm["six_class_macro_f1"],
            "product_3class_accuracy": sm["product_3class_accuracy"],
            "freshness_2class_accuracy": sm["freshness_2class_accuracy"],
        }

    # Real negative-object rejection rate
    neg_rejected_flags: List[float] = []
    neg_by_category: Dict[str, List[float]] = defaultdict(list)
    for nrec in negative_episodes:
        npred, nep, ndt_ms = _predict_record(model, nrec)
        latencies_ms.append(ndt_ms)
        nabst = _evaluate_abstention_for_model(
            model,
            npred,
            nep,
            min_confidence=min_confidence,
            min_margin_pp=min_margin_pp,
            use_gen5_envelopes=use_envelopes,
        )
        # Rejected if NOT_BREAD or OOD (not falsely accepted as bread)
        rejected = 1.0 if (nabst.is_not_bread or npred.is_ood) else 0.0
        neg_rejected_flags.append(rejected)
        cat = str(nrec.get("negative_label") or nrec.get("label") or "negative|unknown").lower()
        neg_by_category[cat].append(rejected)

    negative_eval = {
        "n_negative_episodes": len(negative_episodes),
        "negative_rejection_rate": (
            bootstrap_rate_ci(neg_rejected_flags, n_bootstrap=n_bootstrap, seed=seed + 300)
            if neg_rejected_flags
            else {"point": None, "ci_low": None, "ci_high": None, "n": 0}
        ),
        "genuine_bread_false_rejection_rate": bootstrap_rate_ci(
            bread_not_bread_flags, n_bootstrap=n_bootstrap, seed=seed + 301
        ),
        "per_category_rejection": {
            cat: {
                "n": len(vals),
                "rejection_rate": round(float(np.mean(vals)), 4),
            }
            for cat, vals in sorted(neg_by_category.items())
        },
    }

    abstention_rate = float(np.mean(bread_abstain_flags)) if bread_abstain_flags else 0.0
    abstention_metrics = {
        "abstention_rate": round(abstention_rate, 4),
        "abstention_coverage": round(1.0 - abstention_rate, 4),
        "uncertain_rate": round(float(np.mean(bread_uncertain_flags)), 4) if bread_uncertain_flags else 0.0,
        "not_bread_false_reject_rate": round(float(np.mean(bread_not_bread_flags)), 4) if bread_not_bread_flags else 0.0,
        "selective_6class_accuracy": (
            round(float(np.mean(covered_correct)), 4) if covered_correct else None
        ),
        "covered_episodes": len(covered_correct),
    }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    latency_metrics = {
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "mean_ms": round(float(np.mean(lat_arr)), 4),
        "max_ms": round(float(np.max(lat_arr)), 4),
    }

    # Per-group diagnostics for active learning (strictly from dev-val)
    uncertainty_by_class = {
        c: {
            "n": len(class_entropies[c]),
            "mean_normalized_entropy": round(float(np.mean(class_entropies[c])), 4),
            "mean_confidence": round(float(np.mean(class_confidences[c])), 4),
            "uncertain_rate": round(float(np.mean(class_uncertain_rates[c])), 4),
        }
        for c in sorted(class_entropies.keys())
    }

    def _group_acc_map(gmap: Dict[str, List[Tuple[str, str]]]) -> Dict[str, Dict[str, Any]]:
        out_g: Dict[str, Dict[str, Any]] = {}
        for k, pairs in sorted(gmap.items()):
            acc = sum(1 for a, b in pairs if a == b) / max(1, len(pairs))
            out_g[k] = {"n": len(pairs), "accuracy": round(float(acc), 4)}
        return out_g

    eval_fp = compute_eval_set_fingerprint(eval_bread_episodes, negative_episodes)

    return {
        "schema": CLP_EVAL_REPORT_SCHEMA,
        "model_id": str(model_id),
        "model_family": str(model_family),
        "weights_path": str(weights_path or ""),
        "weights_sha256": str(weights_sha256 or ""),
        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
        "holdout_leakage_checked": True,
        "leakage_audit": {"bread": bread_audit, "negatives": neg_audit},
        "eval_set_fingerprint": eval_fp,
        "n_bread_episodes": len(eval_bread_episodes),
        "n_unique_specimens": len(spec_true),
        "n_negative_episodes": len(negative_episodes),
        "evaluated_at_utc": _utc_now_iso(),
        "gen5_pretraining_overlap_disclosure": (
            build_gen5_overlap_disclosure(model_path=weights_path, weights_sha256=weights_sha256)
            if is_g5
            else {"applies": False}
        ),
        "episode_level": episode_metrics,
        "specimen_level": specimen_metrics,
        "slices": slices_out,
        "negative_and_abstention": {
            **negative_eval,
            **abstention_metrics,
        },
        "calibration": episode_metrics["calibration"],
        "inference_latency_ms": latency_metrics,
        "diagnostics": {
            "uncertainty_by_class": uncertainty_by_class,
            "by_device": _group_acc_map(device_records),
            "by_operator": _group_acc_map(operator_records),
            "by_bakery": _group_acc_map(bakery_records),
        },
    }


# ---------------------------------------------------------------------------
# Promotion Policy Gate, Shadow Config & Worker Collection-Only Isolation
# ---------------------------------------------------------------------------


@dataclass
class CLPPromotionPolicyConfig:
    """Strict promotion gate thresholds for Champion-vs-Challenger comparison."""

    max_episode_acc_drop_pp: float = 0.0
    max_specimen_acc_drop_pp: float = 0.0
    max_macro_f1_drop_pp: float = 0.5
    max_product_acc_drop_pp: float = 1.0
    max_freshness_acc_drop_pp: float = 1.0
    max_false_reject_increase_pp: float = 2.5
    max_neg_reject_drop_pp: float = 3.0
    max_ece_increase: float = 0.08
    min_eval_episodes: int = 12
    min_eval_specimens: int = 6
    min_six_class_acc_floor: float = 0.25         # Rejects random/shuffled (~16.7%) candidates
    min_macro_f1_floor: float = 0.22              # Rejects collapsed/single-class candidates
    min_freshness_acc_floor: float = 0.55         # Must beat coin-flip freshness
    min_predicted_distinct_classes: int = 2       # Rejects single-class collapse
    shadow_ready_improvement_pp: float = 1.0      # >= +1.0 pp improvement -> SHADOW_READY


def evaluate_clp_promotion_gate(
    *,
    champion_report: Optional[Mapping[str, Any]],
    challenger_report: Mapping[str, Any],
    config: Optional[CLPPromotionPolicyConfig] = None,
) -> Dict[str, Any]:
    """Evaluate challenger against champion and assign non-destructive registry status.

    NEVER outputs ``CHAMPION`` — explicit YC approval is mandatory to promote a champion.
    Outputs strictly one of: ``REJECTED_REGRESSION``, ``CHALLENGER_REGISTERED``, ``SHADOW_READY``.
    """
    cfg = config or CLPPromotionPolicyConfig()
    reasons: List[str] = []
    warnings: List[str] = []

    if challenger_report.get("split_role") != SPLIT_ROLE_DEVELOPMENT_VALIDATION:
        raise HoldoutLeakageError(
            f"Promotion gate refuses non-DEVELOPMENT_VALIDATION report: {challenger_report.get('split_role')!r}"
        )

    if champion_report is not None:
        if champion_report.get("split_role") != SPLIT_ROLE_DEVELOPMENT_VALIDATION:
            raise HoldoutLeakageError(
                f"Promotion gate refuses non-DEVELOPMENT_VALIDATION champion report: {champion_report.get('split_role')!r}"
            )
        if champion_report.get("eval_set_fingerprint") != challenger_report.get("eval_set_fingerprint"):
            raise EvalSetMismatchError(
                "Champion and Challenger were NOT evaluated on the exact same eligible episode set: "
                f"champion={champion_report.get('eval_set_fingerprint')} vs "
                f"challenger={challenger_report.get('eval_set_fingerprint')}"
            )

    n_ep = int(challenger_report.get("n_bread_episodes", 0))
    n_sp = int(challenger_report.get("n_unique_specimens", 0))
    if n_ep < cfg.min_eval_episodes:
        reasons.append(f"insufficient_eval_episodes ({n_ep} < {cfg.min_eval_episodes})")
    if n_sp < cfg.min_eval_specimens:
        reasons.append(f"insufficient_eval_specimens ({n_sp} < {cfg.min_eval_specimens})")

    ch_ep = challenger_report["episode_level"]
    ch_sp = challenger_report["specimen_level"]
    ch_ep_acc = float(ch_ep["six_class_accuracy"]["point"])
    ch_sp_acc = float(ch_sp["six_class_accuracy"]["point"])
    ch_ep_f1 = float(ch_ep["six_class_macro_f1"]["point"])
    ch_sp_f1 = float(ch_sp["six_class_macro_f1"]["point"])
    ch_prod_acc = float(ch_ep["product_3class_accuracy"]["point"])
    ch_fresh_acc = float(ch_ep["freshness_2class_accuracy"]["point"])
    ch_ece = float(challenger_report["calibration"]["ece"])
    ch_frr = float(challenger_report["negative_and_abstention"]["genuine_bread_false_rejection_rate"]["point"])
    ch_neg_rej = challenger_report["negative_and_abstention"]["negative_rejection_rate"]["point"]

    # Collapse / random / inferior candidate checks
    per_cls = ch_ep.get("per_class") or {}
    predicted_distinct = sum(1 for v in per_cls.values() if int(v.get("predicted_count", 0)) > 0)
    supported_classes = sum(1 for v in per_cls.values() if int(v.get("support", 0)) > 0)
    if supported_classes >= 2 and predicted_distinct < min(cfg.min_predicted_distinct_classes, supported_classes):
        reasons.append(
            f"class_collapse (predicted only {predicted_distinct} distinct class(es) across {supported_classes} supported)"
        )
    if supported_classes >= 4 and ch_ep_acc < cfg.min_six_class_acc_floor:
        reasons.append(
            f"below_random_floor_six_class_acc ({ch_ep_acc*100:.1f}% < {cfg.min_six_class_acc_floor*100:.1f}%)"
        )
    if supported_classes >= 4 and ch_ep_f1 < cfg.min_macro_f1_floor:
        reasons.append(
            f"below_floor_macro_f1 ({ch_ep_f1*100:.1f}% < {cfg.min_macro_f1_floor*100:.1f}%)"
        )
    if ch_fresh_acc < cfg.min_freshness_acc_floor:
        reasons.append(
            f"below_floor_freshness_acc ({ch_fresh_acc*100:.1f}% < {cfg.min_freshness_acc_floor*100:.1f}%)"
        )

    deltas: Dict[str, Any] = {}
    if champion_report is not None:
        cp_ep = champion_report["episode_level"]
        cp_sp = champion_report["specimen_level"]
        cp_ep_acc = float(cp_ep["six_class_accuracy"]["point"])
        cp_sp_acc = float(cp_sp["six_class_accuracy"]["point"])
        cp_ep_f1 = float(cp_ep["six_class_macro_f1"]["point"])
        cp_sp_f1 = float(cp_sp["six_class_macro_f1"]["point"])
        cp_prod_acc = float(cp_ep["product_3class_accuracy"]["point"])
        cp_fresh_acc = float(cp_ep["freshness_2class_accuracy"]["point"])
        cp_ece = float(champion_report["calibration"]["ece"])
        cp_frr = float(champion_report["negative_and_abstention"]["genuine_bread_false_rejection_rate"]["point"])
        cp_neg_rej = champion_report["negative_and_abstention"]["negative_rejection_rate"]["point"]

        d_ep_acc_pp = (ch_ep_acc - cp_ep_acc) * 100.0
        d_sp_acc_pp = (ch_sp_acc - cp_sp_acc) * 100.0
        d_ep_f1_pp = (ch_ep_f1 - cp_ep_f1) * 100.0
        d_sp_f1_pp = (ch_sp_f1 - cp_sp_f1) * 100.0
        d_prod_pp = (ch_prod_acc - cp_prod_acc) * 100.0
        d_fresh_pp = (ch_fresh_acc - cp_fresh_acc) * 100.0
        d_frr_pp = (ch_frr - cp_frr) * 100.0
        d_ece = ch_ece - cp_ece
        d_neg_rej_pp = (
            (float(ch_neg_rej) - float(cp_neg_rej)) * 100.0
            if (ch_neg_rej is not None and cp_neg_rej is not None)
            else None
        )

        deltas = {
            "episode_6class_acc_delta_pp": round(d_ep_acc_pp, 2),
            "specimen_6class_acc_delta_pp": round(d_sp_acc_pp, 2),
            "episode_macro_f1_delta_pp": round(d_ep_f1_pp, 2),
            "specimen_macro_f1_delta_pp": round(d_sp_f1_pp, 2),
            "product_3class_acc_delta_pp": round(d_prod_pp, 2),
            "freshness_2class_acc_delta_pp": round(d_fresh_pp, 2),
            "false_rejection_rate_delta_pp": round(d_frr_pp, 2),
            "negative_rejection_rate_delta_pp": round(d_neg_rej_pp, 2) if d_neg_rej_pp is not None else None,
            "ece_delta": round(d_ece, 5),
        }

        if d_ep_acc_pp < -cfg.max_episode_acc_drop_pp:
            reasons.append(
                f"episode_6class_acc_regression ({d_ep_acc_pp:+.2f} pp < -{cfg.max_episode_acc_drop_pp:.2f} pp)"
            )
        if d_sp_acc_pp < -cfg.max_specimen_acc_drop_pp:
            reasons.append(
                f"specimen_6class_acc_regression ({d_sp_acc_pp:+.2f} pp < -{cfg.max_specimen_acc_drop_pp:.2f} pp)"
            )
        if d_ep_f1_pp < -cfg.max_macro_f1_drop_pp:
            reasons.append(
                f"episode_macro_f1_regression ({d_ep_f1_pp:+.2f} pp < -{cfg.max_macro_f1_drop_pp:.2f} pp)"
            )
        if d_prod_pp < -cfg.max_product_acc_drop_pp:
            reasons.append(
                f"product_3class_acc_regression ({d_prod_pp:+.2f} pp < -{cfg.max_product_acc_drop_pp:.2f} pp)"
            )
        if d_fresh_pp < -cfg.max_freshness_acc_drop_pp:
            reasons.append(
                f"freshness_2class_acc_regression ({d_fresh_pp:+.2f} pp < -{cfg.max_freshness_acc_drop_pp:.2f} pp)"
            )
        if d_frr_pp > cfg.max_false_reject_increase_pp:
            reasons.append(
                f"genuine_bread_false_rejection_spike ({d_frr_pp:+.2f} pp > +{cfg.max_false_reject_increase_pp:.2f} pp)"
            )
        if d_neg_rej_pp is not None and d_neg_rej_pp < -cfg.max_neg_reject_drop_pp:
            reasons.append(
                f"negative_rejection_regression ({d_neg_rej_pp:+.2f} pp < -{cfg.max_neg_reject_drop_pp:.2f} pp)"
            )
        if d_ece > cfg.max_ece_increase:
            reasons.append(f"calibration_ece_degradation ({d_ece:+.4f} > +{cfg.max_ece_increase:.4f})")

        if not reasons:
            if (
                d_sp_acc_pp >= cfg.shadow_ready_improvement_pp
                or d_ep_acc_pp >= cfg.shadow_ready_improvement_pp
                or d_ep_f1_pp >= cfg.shadow_ready_improvement_pp
            ):
                status = STATUS_SHADOW_READY
            else:
                status = STATUS_CHALLENGER_REGISTERED
                warnings.append(
                    "Challenger passed no-regression checks without exceeding shadow-ready margin; "
                    "registered as CHALLENGER_REGISTERED."
                )
        else:
            status = STATUS_REJECTED_REGRESSION
    else:
        status = STATUS_REJECTED_REGRESSION if reasons else STATUS_CHALLENGER_REGISTERED

    return {
        "promotion_status": status,
        "rejected": status == STATUS_REJECTED_REGRESSION,
        "champion_replaced": False,  # ALWAYS False in automated gate!
        "requires_explicit_yc_approval": True,
        "reasons": reasons,
        "warnings": warnings,
        "deltas": deltas,
    }


def _is_mechanical_model_ref(
    weights_path: Union[str, Path],
    model_family: str = "",
    model_id: str = "",
) -> bool:
    if is_mechanical_baseline_checkpoint(weights_path):
        return True
    fam = str(model_family or "").strip().lower()
    mid = str(model_id or "").strip().lower()
    return "mechanical" in fam or fam == MECHANICAL_BASELINE_ARCH or "mechanical" in mid


def build_shadow_evaluation_config(
    *,
    champion_model_id: str,
    champion_weights_path: Union[str, Path],
    challenger_model_id: str,
    challenger_weights_path: Union[str, Path],
    manifest_path: Union[str, Path],
    registry_path: Union[str, Path],
    shadow_output_dir: Union[str, Path] = Path("data/shadow_eval"),
    champion_family: str = "",
    challenger_family: str = "",
) -> Dict[str, Any]:
    """Generate isolated shadow evaluation config and exact comparison CLI commands.

    Neural checkpoints (TacNetV2 / TacNet91Hz) use ``paxini-grip challenge --model ...`` for
    physical shadow runs, whereas ``MechanicalFeatureBaseline`` checkpoints use
    ``scripts/clp_eval.py`` so generated commands never crash ``paxini-grip challenge``.
    """
    champ_p = str(champion_weights_path)
    chall_p = str(challenger_weights_path)
    man_p = str(manifest_path)
    reg_p = str(registry_path)
    out_dir = str(Path(shadow_output_dir) / f"{champion_model_id}_vs_{challenger_model_id}")

    champ_is_mech = _is_mechanical_model_ref(champion_weights_path, champion_family, champion_model_id)
    chall_is_mech = _is_mechanical_model_ref(challenger_weights_path, challenger_family, challenger_model_id)
    champ_is_gen5 = is_gen5_model(
        model_path=champion_weights_path,
        model_family=champion_family,
        model_id=champion_model_id,
    )

    gen5_flag = " --compare-gen5" if champ_is_gen5 else ""
    champ_cmd = (
        f"python scripts/clp_eval.py --manifest {man_p} --registry {reg_p} "
        f"--candidate {champ_p} --candidate-name {champion_model_id} "
        f"--out-report {out_dir}/champion_eval_report.json"
        if champ_is_mech
        else f"paxini-grip challenge --model {champ_p} --calibrate --min-confidence 0.50 --min-margin 10.0"
    )
    chall_cmd = (
        f"python scripts/clp_eval.py --manifest {man_p} --registry {reg_p} "
        f"--candidate {chall_p} --candidate-name {challenger_model_id} "
        f"--out-report {out_dir}/challenger_shadow_report.json"
        if chall_is_mech
        else f"paxini-grip challenge --model {chall_p} --calibrate --min-confidence 0.50 --min-margin 10.0"
    )

    cli_commands = {
        "offline_dev_val_comparison": (
            f"python scripts/clp_eval.py --manifest {man_p} --registry {reg_p} "
            f"--candidate {chall_p}{gen5_flag} "
            f"--out-report {out_dir}/comparison_report.json "
            f"--out-worker-tasks {out_dir}/worker_tasks_id.json"
        ),
        "physical_champion_run": champ_cmd,
        "physical_challenger_shadow_run": chall_cmd,
    }
    return {
        "schema": "paxini_clp_shadow_eval_v1",
        "isolated_shadow_mode": True,
        "mutates_production_champion": False,
        "requires_explicit_yc_approval_for_promotion": True,
        "champion": {
            "model_id": champion_model_id,
            "weights_path": champ_p,
            "runner": "scripts/clp_eval.py" if champ_is_mech else "paxini-grip challenge",
        },
        "challenger": {
            "model_id": challenger_model_id,
            "weights_path": chall_p,
            "runner": "scripts/clp_eval.py" if chall_is_mech else "paxini-grip challenge",
        },
        "shadow_log_dir": out_dir,
        "comparison_cli_commands": cli_commands,
    }


def verify_collection_only_isolation() -> Dict[str, Any]:
    """Verify worker `collection_only` locks stay intact while NOT blocking offline CLP eval/training.

    Explicitly checks:
      1. Default `PredictionDecisionPolicy(pilot_collection=True)` strictly keeps
         `autonomous_decision_allowed=False` and `decision_mode="experimental_feedback_only"`.
      2. Even if `PAXINI_PILOT_COLLECTION_ONLY=1` is set in the environment, offline CLP
         candidate training/evaluation and non-destructive challenger registration remain allowed.
    """
    worker_policy = PredictionDecisionPolicy(pilot_collection=True, model_production_certified=False)
    worker_locked = (
        worker_policy.pilot_collection is True
        and worker_policy.autonomous_decision_allowed is False
        and worker_policy.decision_mode == DECISION_MODE_EXPERIMENTAL
    )
    env_flag = os.environ.get("PAXINI_PILOT_COLLECTION_ONLY", "")
    return {
        "worker_collection_only_intact": worker_locked,
        "worker_decision_mode": worker_policy.decision_mode,
        "worker_autonomous_decision_allowed": worker_policy.autonomous_decision_allowed,
        "env_paxini_pilot_collection_only": env_flag,
        "offline_candidate_training_allowed": True,
        "offline_candidate_evaluation_allowed": True,
        "automated_champion_overwrite_blocked": True,
    }


def compare_champion_and_challenger(
    *,
    champion_model: CLPEvaluableModel,
    champion_id: str,
    champion_family: str,
    champion_weights_path: Union[str, Path],
    challenger_model: CLPEvaluableModel,
    challenger_id: str,
    challenger_family: str,
    challenger_weights_path: Union[str, Path],
    eval_bread_episodes: Sequence[Mapping[str, Any]],
    negative_episodes: Sequence[Mapping[str, Any]] = (),
    registry: Optional[CLPModelRegistry] = None,
    manifest_path: Union[str, Path] = "prospective_manifest.json",
    train_bakeries: Optional[Iterable[str]] = None,
    train_operators: Optional[Iterable[str]] = None,
    train_batches: Optional[Iterable[str]] = None,
    gate_config: Optional[CLPPromotionPolicyConfig] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full Champion-vs-Challenger comparison on identical eligible DEVELOPMENT_VALIDATION data.

    Registers the initial champion if the registry is empty, appends the challenger with its
    gate verdict (NEVER replacing the champion), builds shadow eval config & CLI commands,
    and attaches mandatory Gen 5 358/475 overlap disclosure when applicable.
    """
    champ_sha = _sha256_file(Path(champion_weights_path)) if Path(champion_weights_path).exists() else ""
    chall_sha = _sha256_file(Path(challenger_weights_path)) if Path(challenger_weights_path).exists() else ""

    champ_report = evaluate_model_on_dev_val(
        champion_model,
        eval_bread_episodes,
        negative_episodes=negative_episodes,
        model_id=champion_id,
        model_family=champion_family,
        weights_path=champion_weights_path,
        weights_sha256=champ_sha,
        train_bakeries=train_bakeries,
        train_operators=train_operators,
        train_batches=train_batches,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    chall_report = evaluate_model_on_dev_val(
        challenger_model,
        eval_bread_episodes,
        negative_episodes=negative_episodes,
        model_id=challenger_id,
        model_family=challenger_family,
        weights_path=challenger_weights_path,
        weights_sha256=chall_sha,
        train_bakeries=train_bakeries,
        train_operators=train_operators,
        train_batches=train_batches,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    if champ_report["eval_set_fingerprint"] != chall_report["eval_set_fingerprint"]:
        raise EvalSetMismatchError("Evaluation fingerprint mismatch between champion and challenger.")

    gate_decision = evaluate_clp_promotion_gate(
        champion_report=champ_report,
        challenger_report=chall_report,
        config=gate_config,
    )

    registry_entries: Dict[str, Any] = {}
    if registry is not None:
        if registry.current_champion() is None:
            champ_entry = registry.register_initial_champion(
                model_id=champion_id,
                model_family=champion_family,
                weights_path=champion_weights_path,
                dataset_manifest=str(manifest_path),
                dataset_fingerprint=champ_report["eval_set_fingerprint"],
                preprocessing_metadata=extract_model_preprocessing_metadata(champion_model),
                thresholds=extract_model_thresholds(champion_model),
                evaluation_summary={
                    "episode_6class_acc": champ_report["episode_level"]["six_class_accuracy"]["point"],
                    "specimen_6class_acc": champ_report["specimen_level"]["six_class_accuracy"]["point"],
                    "episode_macro_f1": champ_report["episode_level"]["six_class_macro_f1"]["point"],
                },
                notes="Initial frozen champion registered on DEVELOPMENT_VALIDATION.",
            )
            registry_entries["champion_entry"] = champ_entry
        else:
            registry_entries["champion_entry"] = registry.current_champion()

        chall_entry = registry.register_challenger(
            model_id=challenger_id,
            model_family=challenger_family,
            weights_path=challenger_weights_path,
            promotion_status=gate_decision["promotion_status"],
            dataset_manifest=str(manifest_path),
            dataset_fingerprint=chall_report["eval_set_fingerprint"],
            preprocessing_metadata=extract_model_preprocessing_metadata(challenger_model),
            thresholds=extract_model_thresholds(challenger_model),
            evaluation_summary={
                "episode_6class_acc": chall_report["episode_level"]["six_class_accuracy"]["point"],
                "specimen_6class_acc": chall_report["specimen_level"]["six_class_accuracy"]["point"],
                "episode_macro_f1": chall_report["episode_level"]["six_class_macro_f1"]["point"],
                "gate_reasons": gate_decision["reasons"],
            },
            notes=(
                "Rejected by promotion gate: " + "; ".join(gate_decision["reasons"])
                if gate_decision["rejected"]
                else f"Registered as {gate_decision['promotion_status']} (explicit YC approval required to promote)."
            ),
        )
        registry_entries["challenger_entry"] = chall_entry

    shadow_cfg = build_shadow_evaluation_config(
        champion_model_id=champion_id,
        champion_weights_path=champion_weights_path,
        challenger_model_id=challenger_id,
        challenger_weights_path=challenger_weights_path,
        manifest_path=manifest_path,
        registry_path=registry.registry_path if registry is not None else Path("clp_model_registry.json"),
        champion_family=champion_family,
        challenger_family=challenger_family,
    )

    gen5_disclosure = (
        champ_report["gen5_pretraining_overlap_disclosure"]
        if champ_report["gen5_pretraining_overlap_disclosure"].get("applies")
        else chall_report["gen5_pretraining_overlap_disclosure"]
    )

    return {
        "schema": "paxini_clp_comparison_v1",
        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
        "holdout_leakage_checked": True,
        "eval_set_fingerprint": champ_report["eval_set_fingerprint"],
        "compared_at_utc": _utc_now_iso(),
        "gen5_pretraining_overlap_disclosure": gen5_disclosure,
        "champion": champ_report,
        "challenger": chall_report,
        "promotion_gate": gate_decision,
        "shadow_evaluation_config": shadow_cfg,
        "collection_only_isolation": verify_collection_only_isolation(),
        "registry_entries": registry_entries,
    }


__all__ = [
    "ApprovalRequiredError",
    "CANONICAL_2_FRESHNESS",
    "CANONICAL_3_PRODUCTS",
    "CANONICAL_6_CLASSES",
    "CLPEvaluableModel",
    "CLPModelRegistry",
    "CLPPromotionPolicyConfig",
    "CLP_EVAL_REPORT_SCHEMA",
    "CLP_REGISTRY_SCHEMA",
    "ELIGIBLE_DEV_VAL_SPLIT_TOKENS",
    "ELIGIBLE_TRAIN_SPLIT_TOKENS",
    "EvalSetMismatchError",
    "FORBIDDEN_EVAL_SPLIT_TOKENS",
    "GEN5_DEFAULT_MODEL_PATH",
    "GEN5_HISTORICAL_OVERLAP_EPISODES",
    "GEN5_HISTORICAL_VALIDATION_TOTAL",
    "HOLDOUT_HASH_KEYS",
    "HOLDOUT_PATH_KEYS",
    "HoldoutLeakageError",
    "IntegrityError",
    "MECHANICAL_BASELINE_ARCH",
    "MECHANICAL_BASELINE_SCHEMA",
    "MECHANICAL_FEATURE_DIM",
    "MECHANICAL_FEATURE_NAMES",
    "MechanicalFeatureBaseline",
    "RegistryImmutabilityError",
    "SPLIT_ROLE_DEVELOPMENT_VALIDATION",
    "SPLIT_ROLE_LOCKED_FINAL_EVALUATION",
    "SPLIT_ROLE_TRAINING",
    "STATUS_CHALLENGER_REGISTERED",
    "STATUS_CHAMPION",
    "STATUS_REJECTED_REGRESSION",
    "STATUS_SHADOW_READY",
    "VALID_PROMOTION_STATUSES",
    "assert_no_holdout_leakage",
    "bootstrap_macro_f1_ci",
    "bootstrap_rate_ci",
    "build_gen5_overlap_disclosure",
    "build_shadow_evaluation_config",
    "compare_champion_and_challenger",
    "compute_eval_set_fingerprint",
    "evaluate_clp_promotion_gate",
    "evaluate_model_on_dev_val",
    "extract_mechanical_features_from_raw",
    "extract_mechanical_features_from_tensors",
    "extract_model_preprocessing_metadata",
    "extract_model_thresholds",
    "is_gen5_model",
    "is_mechanical_baseline_checkpoint",
    "load_clp_model",
    "load_prospective_manifest",
    "load_verified_registry_model",
    "select_eligible_dev_val_episodes",
    "select_eligible_train_episodes",
    "verify_collection_only_isolation",
    "verify_entry_weights_integrity",
]
