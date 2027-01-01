"""Automatic 6-Phase Tactile Episode Schema, Pseudonymisation & Automated QC (Sections 11 & 12).

Provides:
  - Canonical 22-field durable episode metadata schema with backwards-compatible
    defaults for legacy episodes (`REQUIRED_EPISODE_FIELDS`, `build_episode_record`,
    `normalize_legacy_episode_meta`).
  - Strict prevention of using model predictions as ground truth.
  - 6-phase tactile capture helper (`SixPhaseEpisodeCapture`, `segment_six_phases`)
    reusing `paxini_grip.voxel_map.is_fingertip_contact` and existing hysteresis/release
    logic while preserving native 91 Hz raw tactile streams (e.g. 4 fingers x 85 taxels =
    340 3-axis taxels) across:
      1. pre_contact_baseline
      2. initial_contact
      3. compression
      4. hold
      5. release
      6. post_contact_recovery
  - Automated QC (`evaluate_episode_qc`) classifying every episode into
    `GOLD`, `SILVER`, `UNLABELLED`, `REJECTED`, or `REVIEW` with explicit reason codes
    for all 11 required fault/quality conditions and deterministic retention routing so
    invalid or ambiguous recordings are separated — NEVER silently discarded.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import io
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import uuid4

import numpy as np

from .voxel_map import is_fingertip_contact

EPISODE_SCHEMA_VERSION = "paxini_tactile_episode_v2"

# All 22 required durable episode fields (Section 11)
REQUIRED_EPISODE_FIELDS: Tuple[str, ...] = (
    "episode_id",               # 1. unique episode ID
    "timestamp",                # 2. timestamp (UTC ISO-8601)
    "device_id",                # 3. pseudonymous device ID
    "operator_id",              # 4. pseudonymous operator ID (where required)
    "session_id",               # 5. session ID
    "product_id",               # 6. product ID
    "batch_id",                 # 7. batch ID
    "physical_specimen_id",     # 8. physical specimen ID
    "ground_truth_label",       # 9. ground-truth label (NEVER model prediction)
    "ground_truth_source",      # 10. ground-truth source
    "glove_configuration",      # 11. glove configuration
    "finger_configuration",     # 12. finger configuration
    "calibration_version",      # 13. calibration version
    "software_version",         # 14. software version
    "model_version",            # 15. model version
    "raw_tactile_measurements", # 16. raw tactile measurements descriptor / integrity ref
    "sampling_timestamps",      # 17. sampling timestamps descriptor / cadence stats
    "derived_features",         # 18. derived features
    "prediction",               # 19. prediction (strictly separate from ground_truth_label)
    "confidence",               # 20. confidence
    "data_quality_status",      # 21. data quality status (GOLD/SILVER/UNLABELLED/REJECTED/REVIEW)
    "synchronisation_status",   # 22. synchronisation status
)

# Provenance & anti-contamination metadata fields (stored alongside the 22 required fields)
PROVENANCE_EPISODE_FIELDS: Tuple[str, ...] = (
    "source_provenance",
    "original_source_provenance",
    "raw_tactile_sha256",
    "source_specimen_id",
)


class SourceProvenance(str, Enum):
    """Immutable source provenance for every tactile recording.

    In production training & evaluation, ONLY ``original_physical`` and ``corrected_label``
    (whose ``original_source_provenance == "original_physical"``) are eligible by default.
    """

    ORIGINAL_PHYSICAL = "original_physical"
    RECORDED_REPLAY = "recorded_replay"
    DERIVED = "derived"
    AUGMENTED = "augmented"
    CORRECTED_LABEL = "corrected_label"
    SYNTHETIC_FIXTURE = "synthetic_fixture"


VALID_SOURCE_PROVENANCES: Tuple[str, ...] = tuple(m.value for m in SourceProvenance)
PRODUCTION_ELIGIBLE_PROVENANCES: frozenset[str] = frozenset({
    SourceProvenance.ORIGINAL_PHYSICAL.value,
    SourceProvenance.CORRECTED_LABEL.value,
})
NON_PHYSICAL_PROVENANCES: frozenset[str] = frozenset({
    SourceProvenance.RECORDED_REPLAY.value,
    SourceProvenance.DERIVED.value,
    SourceProvenance.AUGMENTED.value,
    SourceProvenance.SYNTHETIC_FIXTURE.value,
})


def normalize_source_provenance(value: Optional[str | SourceProvenance]) -> Optional[str]:
    """Return canonical lowercase provenance value, or ``None`` if absent/empty."""
    if value is None:
        return None
    if isinstance(value, SourceProvenance):
        return value.value
    s = str(value).strip().lower()
    return s if s else None


def validate_source_provenance(value: str | SourceProvenance) -> str:
    """Validate and return a canonical ``SourceProvenance`` string; raises ``ValueError`` otherwise."""
    norm = normalize_source_provenance(value)
    if norm is None or norm not in VALID_SOURCE_PROVENANCES:
        raise ValueError(
            f"Invalid source_provenance={value!r}; expected one of {VALID_SOURCE_PROVENANCES}"
        )
    return norm


def resolve_provenance_fields(
    *,
    source_provenance: Optional[str | SourceProvenance] = None,
    original_source_provenance: Optional[str | SourceProvenance] = None,
    source_specimen_id: Optional[str] = None,
    default_source_provenance: str | SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
) -> Tuple[str, str, Optional[str]]:
    """Resolve immutable provenance fields while preventing provenance laundering.

    - Validates ``source_provenance`` and ``original_source_provenance`` against ``SourceProvenance``.
    - Forbids promoting a non-physical ``original_source_provenance`` (e.g. ``recorded_replay`` or
      ``synthetic_fixture``) into ``source_provenance == "original_physical"``.
    - Returns ``(source_provenance, original_source_provenance, source_specimen_id_or_None)``.
    """
    src_norm = normalize_source_provenance(source_provenance)
    if src_norm is None:
        src_norm = validate_source_provenance(default_source_provenance)
    else:
        src_norm = validate_source_provenance(src_norm)

    orig_norm = normalize_source_provenance(original_source_provenance)
    if orig_norm is not None:
        orig_norm = validate_source_provenance(orig_norm)
    elif src_norm == SourceProvenance.CORRECTED_LABEL.value:
        raise ValueError(
            "source_provenance='corrected_label' requires explicit original_source_provenance "
            "(fail-closed; never defaults to 'original_physical')."
        )
    else:
        orig_norm = src_norm

    if (
        src_norm == SourceProvenance.ORIGINAL_PHYSICAL.value
        and orig_norm != SourceProvenance.ORIGINAL_PHYSICAL.value
    ):
        raise ValueError(
            f"Cannot mark recording as source_provenance='original_physical' when "
            f"original_source_provenance={orig_norm!r}."
        )
    if orig_norm == SourceProvenance.CORRECTED_LABEL.value:
        raise ValueError(
            "original_source_provenance must identify the underlying capture provenance "
            "(e.g. 'original_physical'), not 'corrected_label'."
        )

    src_spec = str(source_specimen_id).strip() if source_specimen_id not in (None, "") else None
    return src_norm, orig_norm, src_spec


def resolve_origin_for_label_correction(
    source_provenance: Optional[str | SourceProvenance],
    original_source_provenance: Optional[str | SourceProvenance],
) -> Optional[str]:
    """Monotonic fail-closed origin resolver for label corrections/audits.

    Returns ``"original_physical"`` ONLY when the episode's own provenance is already
    production-eligible physical:
      - ``source_provenance == "original_physical"`` with ``original_source_provenance in (None, "original_physical")``, OR
      - ``source_provenance == "corrected_label"`` with ``original_source_provenance == "original_physical"``.

    In every other case (non-physical ``source_provenance`` such as ``augmented`` / ``derived`` /
    ``recorded_replay`` / ``synthetic_fixture``, unknown ``source_provenance``, or missing
    ``source_provenance``), NEVER returns ``"original_physical"`` — preserving the non-physical
    or unknown marker (or returning ``None`` when ``source_provenance`` is missing and no
    explicit non-physical/unknown origin is recorded).
    """
    src = normalize_source_provenance(source_provenance)
    orig = normalize_source_provenance(original_source_provenance)

    if src == SourceProvenance.ORIGINAL_PHYSICAL.value:
        if orig in (None, SourceProvenance.ORIGINAL_PHYSICAL.value):
            return SourceProvenance.ORIGINAL_PHYSICAL.value
        return orig

    if src == SourceProvenance.CORRECTED_LABEL.value:
        if orig == SourceProvenance.ORIGINAL_PHYSICAL.value:
            return SourceProvenance.ORIGINAL_PHYSICAL.value
        if orig is None or orig == SourceProvenance.CORRECTED_LABEL.value:
            return None
        return orig

    if src is None:
        if orig in NON_PHYSICAL_PROVENANCES or (orig is not None and orig not in VALID_SOURCE_PROVENANCES):
            return orig
        return None

    # Non-physical (augmented, derived, recorded_replay, synthetic_fixture) or unknown src:
    # strictly preserve src and NEVER allow laundering via original_source_provenance="original_physical".
    return src


def is_production_eligible_provenance(
    meta: Mapping[str, Any],
    *,
    trust_legacy_missing: bool = False,
    allow_non_physical: bool = False,
) -> Tuple[bool, str]:
    """Fail-closed provenance eligibility check for production training & evaluation.

    - By default (``allow_non_physical=False``), ONLY ``original_physical`` and ``corrected_label``
      with ``original_source_provenance == "original_physical"`` are eligible.
    - ``recorded_replay``, ``derived``, ``augmented``, ``synthetic_fixture``, unknown values,
      and missing provenance (unless ``trust_legacy_missing=True`` for an explicitly declared
      historical base archive) are hard-blocked.
    """
    src = normalize_source_provenance(meta.get("source_provenance"))
    orig = normalize_source_provenance(meta.get("original_source_provenance"))

    if src is None:
        if orig in NON_PHYSICAL_PROVENANCES:
            if allow_non_physical:
                return True, f"staging_override_allowed:{orig}"
            return False, f"non_physical_original_provenance:{orig}"
        if orig is not None and orig not in VALID_SOURCE_PROVENANCES:
            return False, f"unknown_original_provenance:{orig}"
        if trust_legacy_missing:
            return True, "legacy_base_original_physical"
        if allow_non_physical:
            return True, "staging_override_allowed:missing_source_provenance"
        return False, "missing_source_provenance"

    if src not in VALID_SOURCE_PROVENANCES:
        return False, f"unknown_source_provenance:{src}"

    if orig is not None and orig not in VALID_SOURCE_PROVENANCES:
        return False, f"unknown_original_provenance:{orig}"

    if src in NON_PHYSICAL_PROVENANCES:
        if allow_non_physical:
            return True, f"staging_override_allowed:{src}"
        return False, f"non_physical_provenance:{src}"

    if src == SourceProvenance.ORIGINAL_PHYSICAL.value:
        if orig is not None and orig != SourceProvenance.ORIGINAL_PHYSICAL.value:
            if allow_non_physical and orig in NON_PHYSICAL_PROVENANCES:
                return True, f"staging_override_allowed:{orig}"
            return False, f"non_physical_original_provenance:{orig}"
        return True, SourceProvenance.ORIGINAL_PHYSICAL.value

    if src == SourceProvenance.CORRECTED_LABEL.value:
        if orig == SourceProvenance.ORIGINAL_PHYSICAL.value:
            return True, SourceProvenance.CORRECTED_LABEL.value
        if orig is None and trust_legacy_missing:
            return True, SourceProvenance.CORRECTED_LABEL.value
        if allow_non_physical and orig in NON_PHYSICAL_PROVENANCES:
            return True, f"staging_override_allowed:corrected_{orig}"
        return False, f"corrected_non_physical_origin:{orig or 'missing'}"

    return False, f"unknown_source_provenance:{src}"


# 6 required tactile interaction phases (Section 11)
SIX_PHASES: Tuple[str, ...] = (
    "pre_contact_baseline",
    "initial_contact",
    "compression",
    "hold",
    "release",
    "post_contact_recovery",
)

PHASE_TO_INT: Dict[str, int] = {name: idx for idx, name in enumerate(SIX_PHASES)}

# 5 automated QC statuses (Section 12)
QC_STATUS_GOLD = "GOLD"
QC_STATUS_SILVER = "SILVER"
QC_STATUS_UNLABELLED = "UNLABELLED"
QC_STATUS_REJECTED = "REJECTED"
QC_STATUS_REVIEW = "REVIEW"

VALID_QC_STATUSES: Tuple[str, ...] = (
    QC_STATUS_GOLD,
    QC_STATUS_SILVER,
    QC_STATUS_UNLABELLED,
    QC_STATUS_REJECTED,
    QC_STATUS_REVIEW,
)

# All 11 automated QC reason codes (Section 12)
QC_REASON_INSUFFICIENT_CONTACT = "insufficient_contact"
QC_REASON_INCOMPLETE_RELEASE = "incomplete_release"
QC_REASON_EXCESSIVE_SENSOR_SATURATION = "excessive_sensor_saturation"
QC_REASON_MISSING_SENSOR_FRAMES = "missing_sensor_frames"
QC_REASON_ABNORMAL_SAMPLING_GAPS = "abnormal_sampling_gaps"
QC_REASON_INVALID_CALIBRATION = "invalid_calibration"
QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS = "excessive_movement_artefacts"
QC_REASON_DUPLICATE_RECORDINGS = "duplicate_recordings"
QC_REASON_ACCIDENTAL_TOUCHES = "accidental_touches"
QC_REASON_UNUSABLE_CONTACT_DURATION = "unusable_contact_duration"
QC_REASON_FAILED_SENSOR_COMMUNICATION = "failed_sensor_communication"

ALL_QC_REASON_CODES: Tuple[str, ...] = (
    QC_REASON_INSUFFICIENT_CONTACT,
    QC_REASON_INCOMPLETE_RELEASE,
    QC_REASON_EXCESSIVE_SENSOR_SATURATION,
    QC_REASON_MISSING_SENSOR_FRAMES,
    QC_REASON_ABNORMAL_SAMPLING_GAPS,
    QC_REASON_INVALID_CALIBRATION,
    QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS,
    QC_REASON_DUPLICATE_RECORDINGS,
    QC_REASON_ACCIDENTAL_TOUCHES,
    QC_REASON_UNUSABLE_CONTACT_DURATION,
    QC_REASON_FAILED_SENSOR_COMMUNICATION,
)

# Hard rejection conditions vs ambiguous/reviewable conditions
HARD_REJECT_REASONS: frozenset[str] = frozenset({
    QC_REASON_INSUFFICIENT_CONTACT,
    QC_REASON_EXCESSIVE_SENSOR_SATURATION,
    QC_REASON_MISSING_SENSOR_FRAMES,
    QC_REASON_INVALID_CALIBRATION,
    QC_REASON_DUPLICATE_RECORDINGS,
    QC_REASON_ACCIDENTAL_TOUCHES,
    QC_REASON_UNUSABLE_CONTACT_DURATION,
    QC_REASON_FAILED_SENSOR_COMMUNICATION,
})

REVIEW_REASONS: frozenset[str] = frozenset({
    QC_REASON_INCOMPLETE_RELEASE,
    QC_REASON_ABNORMAL_SAMPLING_GAPS,
    QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS,
})

# Ground-truth source governance (model predictions are strictly forbidden as GT)
GOLD_GT_SOURCES: frozenset[str] = frozenset({
    "human_confirmed",
    "human_corrected",
    "labeled_collection",
    "expert_audit",
    "qa_ground_truth",
    "independent_batch_verification",
    "supervisor_verification",
    "lab_reference_test",
    "preassigned_task_schedule",
})
SILVER_GT_SOURCES: frozenset[str] = frozenset({
    "cross_modal_vlm_agreed",
    "cross_modal_teacher",
    "silver_verified",
})
FORBIDDEN_GT_SOURCES: frozenset[str] = frozenset({
    "model_prediction",
    "predicted",
    "self_label",
    "pseudo_label",
    "auto_model",
})

# Retention bucket mapping: invalid/ambiguous recordings are separated, NEVER silently dropped
RETENTION_BUCKETS: Dict[str, str] = {
    QC_STATUS_GOLD: "episodes",
    QC_STATUS_SILVER: "episodes",
    QC_STATUS_UNLABELLED: "unlabelled",
    QC_STATUS_REVIEW: "quarantine/review",
    QC_STATUS_REJECTED: "quarantine/rejected",
}

RETENTION_POLICY_DAYS: Dict[str, int] = {
    QC_STATUS_GOLD: 3650,
    QC_STATUS_SILVER: 1825,
    QC_STATUS_UNLABELLED: 365,
    QC_STATUS_REVIEW: 180,
    QC_STATUS_REJECTED: 90,
}


def pseudonymize_identifier(raw_id: Optional[str], *, namespace: str = "paxini", salt: str = "") -> str:
    """Return a stable, non-reversible pseudonymous identifier (empty string if omitted)."""
    val = str(raw_id or "").strip()
    if not val:
        return ""
    if val.startswith(f"{namespace}_") and len(val) == len(namespace) + 17:
        # Already pseudonymized
        return val
    digest = hashlib.sha256(f"{namespace}:{salt}:{val}".encode("utf-8")).hexdigest()[:16]
    return f"{namespace}_{digest}"


def _canonical_tactile_arrays(
    taxels_arr: np.ndarray,
    wrench_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize raw tactile arrays to deterministic C-contiguous float32 with +0.0 canonicalization.

    IEEE-754 float32 represents every int16 taxel value (-32768..32767) losslessly, so
    identical raw tactile readings hash identically regardless of int16/int32/float32/float64
    storage dtype, memory strides, or signed zeros.
    """
    tax_c = np.ascontiguousarray(
        np.nan_to_num(np.asarray(taxels_arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    )
    if np.any(tax_c == 0.0):
        tax_c = tax_c.copy()
        tax_c[tax_c == 0.0] = 0.0

    wr_c = np.ascontiguousarray(
        np.nan_to_num(np.asarray(wrench_arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    )
    if np.any(wr_c == 0.0):
        wr_c = wr_c.copy()
        wr_c[wr_c == 0.0] = 0.0
    return tax_c, wr_c


def compute_raw_tactile_sha256(
    taxels_arr: np.ndarray,
    wrench_arr: np.ndarray,
) -> str:
    """Deterministic canonical SHA-256 hash of raw tactile sensor arrays (taxels + wrench).

    Independent of filename, episode_id, physical_specimen_id, recording wall-clock timestamps,
    zip compression headers, array memory order, dtype widening (int16/float32/float64), or
    metadata wrapper fields.
    """
    tax_c, wr_c = _canonical_tactile_arrays(taxels_arr, wrench_arr)
    h = hashlib.sha256()
    h.update(b"paxini_raw_tactile_v1\0")
    h.update(f"taxels:{tax_c.shape}:f32\0".encode("ascii"))
    h.update(tax_c.tobytes())
    h.update(f"wrench:{wr_c.shape}:f32\0".encode("ascii"))
    h.update(wr_c.tobytes())
    return h.hexdigest()


def compute_active_contact_tactile_sha256(
    taxels_arr: np.ndarray,
    wrench_arr: np.ndarray,
    *,
    contact_fz_threshold_n: float = 0.35,
    contact_threshold_lsb: int = 3,
    min_active_frames: int = 5,
) -> str:
    """Canonical SHA-256 of the trimmed active-contact core slice `[first_active..last_active]`.

    Uses canonical ``paxini_grip.voxel_map.is_fingertip_contact`` (strict mode with per-finger
    hysteresis, matching ``WorkerModeController`` onset/hold thresholds) so initial-touch ramp
    frames where ``fz >= 0.35`` precedes ``max(z) >= 4`` produce the exact same active-contact
    digest before and after replay through ``WorkerModeController``. Returns ``""`` if fewer
    than ``min_active_frames`` frames are in active contact.
    """
    tax_c, wr_c = _canonical_tactile_arrays(taxels_arr, wrench_arr)
    if wr_c.ndim != 3 or tax_c.ndim != 4 or wr_c.shape[0] != tax_c.shape[0] or wr_c.shape[0] < min_active_frames:
        return ""
    t_len = int(wr_c.shape[0])
    n_fingers = int(wr_c.shape[1])
    if n_fingers <= 0 or tax_c.shape[1] != n_fingers:
        return ""

    holding = [False] * n_fingers
    active_indices: List[int] = []
    for ti in range(t_len):
        any_contact = False
        for fi in range(n_fingers):
            fz = float(wr_c[ti, fi, 2])
            touching = is_fingertip_contact(
                fz,
                tax_c[ti, fi],
                threshold_n=contact_fz_threshold_n,
                threshold_lsb=contact_threshold_lsb,
                holding=holding[fi],
                relaxed=False,
            )
            holding[fi] = touching
            if touching:
                any_contact = True
        if any_contact:
            active_indices.append(ti)

    if len(active_indices) < min_active_frames:
        return ""
    s_idx = active_indices[0]
    e_idx = active_indices[-1] + 1
    if (e_idx - s_idx) < min_active_frames:
        return ""
    sub_tax = np.ascontiguousarray(tax_c[s_idx:e_idx])
    sub_wr = np.ascontiguousarray(wr_c[s_idx:e_idx])
    h = hashlib.sha256()
    h.update(b"paxini_active_contact_tactile_v1\0")
    h.update(f"taxels:{sub_tax.shape}:f32\0".encode("ascii"))
    h.update(sub_tax.tobytes())
    h.update(f"wrench:{sub_wr.shape}:f32\0".encode("ascii"))
    h.update(sub_wr.tobytes())
    return h.hexdigest()


_NPZ_TACTILE_HASH_CACHE_MAX = 16384
_NPZ_TACTILE_HASH_CACHE: Dict[str, Tuple[str, str]] = {}


def _compute_both_tactile_sha256_from_npz(npz_source: Path | str | io.BytesIO) -> Tuple[str, str]:
    """Compute `(raw_tactile_sha256, active_contact_tactile_sha256)` in one `.npz` open.

    Memoizes results by full cryptographic SHA-256 of the raw `.npz` bytes so scanning
    cumulative shift archives with thousands of byte-identical duplicate `.npz` files
    decompresses each unique recording once instead of hundreds of times.
    """
    cache_key: Optional[str] = None
    load_target: Path | str | io.BytesIO = npz_source
    if isinstance(npz_source, (str, Path)):
        raw_bytes = Path(npz_source).read_bytes()
        cache_key = hashlib.sha256(raw_bytes).hexdigest()
        cached = _NPZ_TACTILE_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached
        load_target = io.BytesIO(raw_bytes)
    with np.load(load_target) as data:
        has_tax = "tactile_taxels" in data.files
        has_wr = "resultant_wrench" in data.files
        tax = data["tactile_taxels"] if has_tax else np.zeros((0,), dtype=np.float32)
        wr = data["resultant_wrench"] if has_wr else np.zeros((0,), dtype=np.float32)
        raw_sha = compute_raw_tactile_sha256(tax, wr)
        active_sha = compute_active_contact_tactile_sha256(tax, wr) if (has_tax and has_wr) else ""
    pair = (raw_sha, active_sha)
    if cache_key is not None:
        if len(_NPZ_TACTILE_HASH_CACHE) >= _NPZ_TACTILE_HASH_CACHE_MAX:
            _NPZ_TACTILE_HASH_CACHE.clear()
        _NPZ_TACTILE_HASH_CACHE[cache_key] = pair
    return pair


def compute_raw_tactile_sha256_from_npz(npz_source: Path | str | io.BytesIO) -> str:
    """Compute canonical ``raw_tactile_sha256`` directly from an `.npz` file path or BytesIO."""
    return _compute_both_tactile_sha256_from_npz(npz_source)[0]


def compute_active_contact_tactile_sha256_from_npz(npz_source: Path | str | io.BytesIO) -> str:
    """Compute canonical active-contact core SHA-256 directly from an `.npz` path or BytesIO."""
    return _compute_both_tactile_sha256_from_npz(npz_source)[1]


def generate_episode_id(prefix: str = "ep", seq_num: Optional[int] = None) -> str:
    """Generate a globally unique episode ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid4().hex[:10]
    if seq_num is not None:
        return f"{prefix}_{seq_num:04d}_{ts}_{short}"
    return f"{prefix}_{ts}_{short}"


def sanitize_ground_truth(
    ground_truth_label: Optional[str],
    ground_truth_source: Optional[str],
    *,
    prediction_label: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """Enforce the non-negotiable rule: NEVER use model predictions as ground truth.

    Raises ``ValueError`` if ``ground_truth_source`` explicitly claims to be a model
    prediction. Normalizes unlabelled / empty labels to ``(None, "unlabelled")``.
    """
    src = str(ground_truth_source or "").strip().lower()
    if src in FORBIDDEN_GT_SOURCES:
        raise ValueError(
            f"Forbidden ground_truth_source={src!r}: model predictions must NEVER be stored as ground truth."
        )
    lbl = str(ground_truth_label).strip() if ground_truth_label is not None else ""
    if not lbl or lbl.lower() in ("none", "unlabelled", "unlabeled", "unknown_unlabelled"):
        return None, "unlabelled"
    if not src or src == "unlabelled":
        # If a label was supplied without a verified source, treat as unlabelled until audited
        if prediction_label is not None and lbl == str(prediction_label).strip():
            return None, "unlabelled"
        return None, "unlabelled"
    return lbl, src


# ---------------------------------------------------------------------------
# 6-Phase Tactile Segmentation & Capture Buffer
# ---------------------------------------------------------------------------


@dataclass
class SixPhaseSegmentation:
    """Frame-index boundaries and per-frame labels for all 6 tactile interaction phases."""

    phase_labels: np.ndarray  # (T,) int8 mapped by PHASE_TO_INT
    segments: Dict[str, Tuple[int, int]]  # phase_name -> (start_idx, end_idx_exclusive)
    contact_start_idx: int
    peak_idx: int
    release_end_idx: int

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "phases": list(SIX_PHASES),
            "segments": {k: [int(v[0]), int(v[1])] for k, v in self.segments.items()},
            "contact_start_idx": int(self.contact_start_idx),
            "peak_idx": int(self.peak_idx),
            "release_end_idx": int(self.release_end_idx),
            "phase_frame_counts": {
                name: int(max(0, seg[1] - seg[0])) for name, seg in self.segments.items()
            },
        }


def segment_six_phases(
    timestamps_s: Sequence[float] | np.ndarray,
    wrench_seq: Sequence[Any] | np.ndarray,
    *,
    contact_threshold_n: float = 0.20,
    hold_plateau_frac: float = 0.85,
) -> SixPhaseSegmentation:
    """Segment a native tactile recording into all 6 canonical interaction phases.

    Phases (in chronological order):
      0. ``pre_contact_baseline``  : quiet baseline frames before initial contact
      1. ``initial_contact``       : onset ramp from first contact up to 25% of peak Fz
      2. ``compression``           : main loading ramp from 25% of peak Fz up to peak/hold start
      3. ``hold``                  : near-peak plateau (>= ``hold_plateau_frac`` * peak Fz)
      4. ``release``               : unloading ramp from end of hold down to contact release
      5. ``post_contact_recovery`` : quiet recovery frames after release
    """
    ts = np.asarray(timestamps_s, dtype=np.float64)
    wr = np.nan_to_num(np.asarray(wrench_seq, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    t_len = int(min(len(ts), wr.shape[0])) if wr.ndim >= 2 else 0
    labels = np.zeros((t_len,), dtype=np.int8)
    if t_len == 0:
        empty_segs = {p: (0, 0) for p in SIX_PHASES}
        return SixPhaseSegmentation(labels, empty_segs, 0, 0, 0)

    fz_max_per_frame = np.max(np.clip(wr[:t_len, :, 2], 0.0, None), axis=1)
    peak_idx = int(np.argmax(fz_max_per_frame))
    peak_fz = float(fz_max_per_frame[peak_idx])
    eff_thr = max(0.05, min(float(contact_threshold_n), 0.15 * max(peak_fz, 0.05)))

    active = np.flatnonzero(fz_max_per_frame >= eff_thr)
    if active.size == 0:
        segs = {p: (0, 0) for p in SIX_PHASES}
        segs["pre_contact_baseline"] = (0, t_len)
        return SixPhaseSegmentation(labels, segs, 0, peak_idx, 0)

    c_start = int(active[0])
    c_end = int(active[-1]) + 1  # exclusive end of active contact

    # Initial contact: c_start -> first index reaching 25% peak (at least 1 frame if room)
    init_end = c_start
    if peak_fz > 1e-6:
        above_25 = np.flatnonzero(fz_max_per_frame[c_start : peak_idx + 1] >= 0.25 * peak_fz)
        if above_25.size > 0:
            init_end = c_start + int(above_25[0])
        if init_end <= c_start and peak_idx > c_start:
            init_end = min(peak_idx, c_start + max(1, (peak_idx - c_start) // 5))

    # Hold plateau around peak_idx where Fz >= hold_plateau_frac * peak_fz
    hold_thr = float(hold_plateau_frac) * peak_fz
    hold_start = peak_idx
    while hold_start > init_end and fz_max_per_frame[hold_start - 1] >= hold_thr:
        hold_start -= 1
    hold_end = peak_idx + 1
    while hold_end < c_end and fz_max_per_frame[hold_end] >= hold_thr:
        hold_end += 1

    # Ensure strictly non-overlapping monotonic boundaries
    init_end = max(c_start, min(init_end, hold_start))
    hold_start = max(init_end, min(hold_start, peak_idx))
    hold_end = max(hold_start + 1, min(hold_end, c_end))

    segs = {
        "pre_contact_baseline": (0, c_start),
        "initial_contact": (c_start, init_end),
        "compression": (init_end, hold_start),
        "hold": (hold_start, hold_end),
        "release": (hold_end, c_end),
        "post_contact_recovery": (c_end, t_len),
    }
    for name, (s, e) in segs.items():
        if e > s:
            labels[s:e] = PHASE_TO_INT[name]

    return SixPhaseSegmentation(
        phase_labels=labels,
        segments=segs,
        contact_start_idx=c_start,
        peak_idx=peak_idx,
        release_end_idx=c_end,
    )


@dataclass
class CapturedSixPhaseEpisode:
    """Raw native-rate 6-phase tactile capture ready for QC and durable storage."""

    timestamps_s: List[float]
    taxels_seq: List[List[List[Tuple[int, int, int]]]]
    wrench_seq: List[List[Tuple[float, float, float]]]
    metrics_seq: List[List[Tuple[float, float, float]]]
    segmentation: SixPhaseSegmentation
    sensor_faults: Tuple[str, ...] = ()
    calibration_valid: bool = True
    forced_timeout: bool = False


class SixPhaseEpisodeCapture:
    """Stateful 6-phase capture machine reusing `is_fingertip_contact`, hysteresis & release logic.

    Maintains a pre-contact baseline ring buffer and captures a post-contact recovery tail
    after release while keeping the full native 91 Hz 3-axis taxel stream intact.
    """

    def __init__(
        self,
        finger_names: Sequence[str],
        *,
        threshold_n: float = 0.35,
        threshold_lsb: int = 3,
        relaxed: bool = False,
        pre_contact_frames: int = 23,       # ~0.25s @ 91 Hz
        post_recovery_s: float = 0.25,      # ~0.25s post-contact recovery tail
        release_hysteresis_s: float = 0.12, # preserves existing _RELEASE_S = 0.12
        max_contact_s: float = 4.5,         # preserves existing _COLLECT_LIMIT_S = 4.5
    ):
        self.finger_names = list(finger_names)
        self.threshold_n = float(threshold_n)
        self.threshold_lsb = int(threshold_lsb)
        self.relaxed = bool(relaxed)
        self.pre_contact_frames = max(1, int(pre_contact_frames))
        self.post_recovery_s = max(0.0, float(post_recovery_s))
        self.release_hysteresis_s = max(0.0, float(release_hysteresis_s))
        self.max_contact_s = float(max_contact_s)

        self._pre_ring: Deque[Tuple[float, List[List[Tuple[int, int, int]]], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]] = deque(
            maxlen=self.pre_contact_frames
        )
        self._was_active: Dict[str, bool] = {n: False for n in self.finger_names}
        self._state: str = "idle"  # idle | contact | releasing | post_recovery
        self._contact_start_t: float = 0.0
        self._release_start_t: Optional[float] = None
        self._recovery_start_t: Optional[float] = None
        self._forced_timeout: bool = False
        self._faults: Set[str] = set()
        self._calibration_valid: bool = True

        self._ep_ts: List[float] = []
        self._ep_tax: List[List[List[Tuple[int, int, int]]]] = []
        self._ep_wr: List[List[Tuple[float, float, float]]] = []
        self._ep_met: List[List[Tuple[float, float, float]]] = []

    @property
    def in_contact(self) -> bool:
        return self._state in ("contact", "releasing")

    @property
    def is_capturing(self) -> bool:
        return self._state != "idle"

    def reset(self) -> None:
        self._pre_ring.clear()
        self._was_active = {n: False for n in self.finger_names}
        self._state = "idle"
        self._contact_start_t = 0.0
        self._release_start_t = None
        self._recovery_start_t = None
        self._forced_timeout = False
        self._faults.clear()
        self._ep_ts, self._ep_tax, self._ep_wr, self._ep_met = [], [], [], []

    def _finalize(self) -> CapturedSixPhaseEpisode:
        ts = list(self._ep_ts)
        tax = list(self._ep_tax)
        wr = list(self._ep_wr)
        met = list(self._ep_met)
        seg = segment_six_phases(ts, wr, contact_threshold_n=self.threshold_n)
        out = CapturedSixPhaseEpisode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            segmentation=seg,
            sensor_faults=tuple(sorted(self._faults)),
            calibration_valid=self._calibration_valid,
            forced_timeout=self._forced_timeout,
        )
        self._state = "idle"
        self._release_start_t = None
        self._recovery_start_t = None
        self._forced_timeout = False
        self._faults.clear()
        self._ep_ts, self._ep_tax, self._ep_wr, self._ep_met = [], [], [], []
        return out

    def step(
        self,
        timestamp_s: float,
        frame_forces: Dict[str, Tuple[float, float, float]],
        frame_pts: Dict[str, Sequence[Tuple[int, int, int]]],
        frame_metrics: Dict[str, Tuple[float, float, float]],
        *,
        sensor_faults: Sequence[str] = (),
        calibration_valid: bool = True,
    ) -> Optional[CapturedSixPhaseEpisode]:
        """Ingest one 91 Hz multi-finger frame; return completed 6-phase episode once recovery finishes."""
        self._calibration_valid = bool(calibration_valid)
        if sensor_faults:
            self._faults.update(str(f) for f in sensor_faults)

        currently_active: List[str] = []
        row_tax: List[List[Tuple[int, int, int]]] = []
        row_wr: List[Tuple[float, float, float]] = []
        row_met: List[Tuple[float, float, float]] = []

        for name in self.finger_names:
            fx, fy, fz = frame_forces.get(name, (0.0, 0.0, 0.0))
            pts = frame_pts.get(name, ())
            met = frame_metrics.get(name, (0.0, 0.0, 0.0))
            active_now = is_fingertip_contact(
                fz,
                pts,
                threshold_n=self.threshold_n,
                threshold_lsb=self.threshold_lsb,
                holding=self._was_active[name],
                relaxed=self.relaxed,
            )
            if active_now:
                currently_active.append(name)
            self._was_active[name] = active_now
            row_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
            row_wr.append((float(fx), float(fy), float(fz)))
            row_met.append((float(met[0]), float(met[1]), float(met[2])))

        if self._state == "idle":
            if currently_active:
                # Flush pre-contact baseline ring buffer into the new episode
                self._ep_ts = [r[0] for r in self._pre_ring]
                self._ep_tax = [r[1] for r in self._pre_ring]
                self._ep_wr = [r[2] for r in self._pre_ring]
                self._ep_met = [r[3] for r in self._pre_ring]
                self._ep_ts.append(float(timestamp_s))
                self._ep_tax.append(row_tax)
                self._ep_wr.append(row_wr)
                self._ep_met.append(row_met)
                self._contact_start_t = float(timestamp_s)
                self._release_start_t = None
                self._recovery_start_t = None
                self._forced_timeout = False
                self._state = "contact"
            else:
                self._pre_ring.append((float(timestamp_s), row_tax, row_wr, row_met))
            return None

        if self._state in ("contact", "releasing"):
            self._ep_ts.append(float(timestamp_s))
            self._ep_tax.append(row_tax)
            self._ep_wr.append(row_wr)
            self._ep_met.append(row_met)

            if currently_active:
                self._release_start_t = None
                self._state = "contact"
                if (timestamp_s - self._contact_start_t) > self.max_contact_s:
                    self._forced_timeout = True
                    return self._finalize()
            else:
                if self._release_start_t is None:
                    self._release_start_t = float(timestamp_s)
                    self._state = "releasing"
                elif (timestamp_s - self._release_start_t) >= self.release_hysteresis_s:
                    if self.post_recovery_s <= 0.0:
                        return self._finalize()
                    self._recovery_start_t = float(timestamp_s)
                    self._state = "post_recovery"
            return None

        # self._state == "post_recovery"
        if currently_active:
            # New grasp started immediately; finalize previous episode and seed next from pre_ring
            finished = self._finalize()
            self._pre_ring.clear()
            self._ep_ts = [float(timestamp_s)]
            self._ep_tax = [row_tax]
            self._ep_wr = [row_wr]
            self._ep_met = [row_met]
            self._contact_start_t = float(timestamp_s)
            self._state = "contact"
            return finished

        self._ep_ts.append(float(timestamp_s))
        self._ep_tax.append(row_tax)
        self._ep_wr.append(row_wr)
        self._ep_met.append(row_met)
        self._pre_ring.append((float(timestamp_s), row_tax, row_wr, row_met))
        if self._recovery_start_t is not None and (timestamp_s - self._recovery_start_t) >= self.post_recovery_s:
            return self._finalize()
        return None


# ---------------------------------------------------------------------------
# Automated Quality Control (5 Status Classes + All 11 Explicit Reason Codes)
# ---------------------------------------------------------------------------


@dataclass
class QCConfig:
    """Thresholds governing all 11 automated tactile episode QC checks."""

    min_frames: int = 8
    min_contact_duration_s: float = 0.25
    max_contact_duration_s: float = 4.5
    min_peak_fz_n: float = 0.60
    min_active_taxels: int = 2
    accidental_max_duration_s: float = 0.22
    accidental_max_peak_fz_n: float = 0.55
    incomplete_release_frac: float = 0.30
    incomplete_release_min_n: float = 0.35
    saturation_fz_n: float = 24.5             # GEN4 25.5 N saturation rail
    saturation_taxel_lsb: int = 240
    max_saturated_frame_frac: float = 0.05
    max_missing_frame_frac: float = 0.05
    expected_hz: float = 91.0
    max_sampling_gap_s: float = 0.08          # > 7x nominal 11 ms period
    max_baseline_offset_n: float = 0.45       # severe invalid calibration / zero drift
    max_movement_jerk_n_per_s: float = 120.0  # extreme artefactual jump
    max_movement_spike_ratio: float = 0.35    # fraction of contact frames with extreme spikes


@dataclass
class QCResult:
    """Structured automated QC classification and retention routing."""

    status: str  # GOLD | SILVER | UNLABELLED | REJECTED | REVIEW
    reason_codes: Tuple[str, ...]
    retention_bucket: str
    retention_days: int
    training_eligible: bool
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "retention_bucket": self.retention_bucket,
            "retention_days": int(self.retention_days),
            "training_eligible": bool(self.training_eligible),
            "diagnostics": dict(self.diagnostics),
        }


def evaluate_episode_qc(
    *,
    timestamps_s: Sequence[float] | np.ndarray,
    taxels_seq: Sequence[Any] | np.ndarray,
    wrench_seq: Sequence[Any] | np.ndarray,
    metrics_seq: Optional[Sequence[Any] | np.ndarray] = None,
    qc_wrench_seq: Optional[Sequence[Any] | np.ndarray] = None,
    ground_truth_label: Optional[str] = None,
    ground_truth_source: Optional[str] = None,
    calibration_valid: bool = True,
    sensor_comm_ok: bool = True,
    sensor_faults: Sequence[str] = (),
    episode_id: Optional[str] = None,
    seen_episode_ids: Optional[Set[str]] = None,
    seen_content_hashes: Optional[Set[str]] = None,
    content_sha256: Optional[str] = None,
    action_type: str = "squeeze",
    config: Optional[QCConfig] = None,
) -> QCResult:
    """Evaluate all 11 QC conditions and classify into GOLD / SILVER / UNLABELLED / REJECTED / REVIEW."""
    cfg = config or QCConfig()
    reasons: List[str] = []

    ts = np.asarray(timestamps_s, dtype=np.float64)
    tax = np.asarray(taxels_seq, dtype=np.float64)
    wr = np.asarray(wrench_seq, dtype=np.float64)
    t_len = int(len(ts))

    # 1. Failed sensor communication
    if (not sensor_comm_ok) or len(sensor_faults) > 0:
        reasons.append(QC_REASON_FAILED_SENSOR_COMMUNICATION)

    # 2. Invalid calibration (explicit flag or severe baseline drift before contact)
    if not calibration_valid:
        reasons.append(QC_REASON_INVALID_CALIBRATION)

    # 3. Missing sensor frames (NaN/Inf frames, empty/zero-size arrays, or all-zero dropouts inside contact)
    missing_frac = 0.0
    if t_len < cfg.min_frames or tax.ndim != 4 or wr.ndim != 3 or tax.shape[0] != t_len or wr.shape[0] != t_len:
        missing_frac = 1.0
        reasons.append(QC_REASON_MISSING_SENSOR_FRAMES)
    else:
        nonfinite_frames = (~np.all(np.isfinite(wr), axis=(1, 2))) | (~np.all(np.isfinite(tax), axis=(1, 2, 3)))
        nonfinite_ts = ~np.isfinite(ts)
        # Also detect mid-contact all-zero sensor dropouts
        fz_frame_max = np.max(np.nan_to_num(wr[:, :, 2], nan=0.0), axis=1)
        tax_abs_max = np.max(np.abs(np.nan_to_num(tax, nan=0.0)), axis=(1, 2, 3))
        in_nz = np.flatnonzero(fz_frame_max >= 0.25)
        mid_dropouts = np.zeros((t_len,), dtype=bool)
        if in_nz.size >= 3:
            s_i, e_i = int(in_nz[0]), int(in_nz[-1])
            mid_dropouts[s_i + 1 : e_i] = (fz_frame_max[s_i + 1 : e_i] <= 1e-6) & (
                tax_abs_max[s_i + 1 : e_i] <= 1e-6
            )
        bad_frames = nonfinite_frames | nonfinite_ts | mid_dropouts
        missing_frac = float(np.mean(bad_frames)) if t_len > 0 else 1.0
        if missing_frac > cfg.max_missing_frame_frac:
            reasons.append(QC_REASON_MISSING_SENSOR_FRAMES)

    # Sanitized copies for downstream physics/QC checks
    ts_clean = np.nan_to_num(ts, nan=0.0, posinf=0.0, neginf=0.0)
    tax_clean = np.nan_to_num(tax, nan=0.0, posinf=0.0, neginf=0.0) if tax.ndim == 4 else np.zeros((max(1, t_len), 1, 85, 3))
    wr_clean = np.nan_to_num(wr, nan=0.0, posinf=0.0, neginf=0.0) if wr.ndim == 3 else np.zeros((max(1, t_len), 1, 3))

    # 4. Duplicate recordings (episode ID or raw content SHA-256)
    digest = content_sha256 or compute_raw_tactile_sha256(
        tax_clean.astype(np.int16, copy=False),
        wr_clean.astype(np.float32, copy=False),
    )
    if (episode_id and seen_episode_ids is not None and episode_id in seen_episode_ids) or (
        seen_content_hashes is not None and digest in seen_content_hashes
    ):
        reasons.append(QC_REASON_DUPLICATE_RECORDINGS)

    # 5. Abnormal sampling gaps (check dt jumps or negative timestamps)
    max_gap_s = 0.0
    if t_len >= 2:
        dts = np.diff(ts_clean)
        max_gap_s = float(np.max(dts))
        min_dt = float(np.min(dts))
        if max_gap_s > cfg.max_sampling_gap_s or min_dt < -1e-4:
            reasons.append(QC_REASON_ABNORMAL_SAMPLING_GAPS)

    # Extract deterministic tensors & 6-phase boundaries.
    # Raw `wr_clean` is preserved for content_sha256 and hardware saturation rail checks;
    # when `qc_wrench_seq` (calibrated/tared wrench) is supplied, release/contact/jerk QC
    # evaluates on calibrated forces so valid tared baselines do not trigger false incomplete_release.
    wr_eval = wr_clean
    if qc_wrench_seq is not None:
        qc_wr_arr = np.nan_to_num(np.asarray(qc_wrench_seq, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if qc_wr_arr.ndim == 3 and qc_wr_arr.shape == wr_clean.shape:
            wr_eval = qc_wr_arr

    from .blind_classifier import extract_episode_tensors

    ep = extract_episode_tensors(ts_clean, tax_clean, wr_eval, metrics_seq)
    seg = segment_six_phases(ts_clean, wr_eval)
    fz_per_frame = np.max(np.clip(wr_eval[:, :, 2], 0.0, None), axis=1) if wr_eval.shape[0] > 0 else np.zeros((1,))
    raw_fz_per_frame = np.max(np.clip(wr_clean[:, :, 2], 0.0, None), axis=1) if wr_clean.shape[0] > 0 else np.zeros((1,))
    peak_fz = float(np.max(fz_per_frame)) if fz_per_frame.size else 0.0

    # Check pre-contact baseline offset for uncalibrated sensor drift
    pre_s, pre_e = seg.segments["pre_contact_baseline"]
    baseline_offset_n = float(np.median(fz_per_frame[pre_s:pre_e])) if (pre_e - pre_s) >= 3 else 0.0
    if baseline_offset_n > cfg.max_baseline_offset_n and QC_REASON_INVALID_CALIBRATION not in reasons:
        reasons.append(QC_REASON_INVALID_CALIBRATION)

    # 6. Excessive sensor saturation (GEN4 25.5N rail or taxel ceiling)
    sat_wr = np.any(np.abs(wr_clean[:, :, 2]) >= cfg.saturation_fz_n, axis=1)
    sat_tax = np.any(np.abs(tax_clean[:, :, :, 2]) >= cfg.saturation_taxel_lsb, axis=(1, 2))
    sat_frac = float(np.mean(sat_wr | sat_tax)) if len(sat_wr) > 0 else 0.0
    if sat_frac > cfg.max_saturated_frame_frac:
        reasons.append(QC_REASON_EXCESSIVE_SENSOR_SATURATION)

    # Contact duration on active contact span
    c_start = seg.contact_start_idx
    c_end = seg.release_end_idx
    if c_end > c_start and c_end <= len(ts_clean):
        contact_dur_s = float(max(0.0, ts_clean[c_end - 1] - ts_clean[c_start]))
    else:
        contact_dur_s = float(ep.duration_s)

    # 7. Accidental touches (brief + light brush / stray tap)
    is_slide = str(action_type or "squeeze").strip().lower() == "slide"
    eff_min_fz = min(cfg.min_peak_fz_n, 0.40) if is_slide else cfg.min_peak_fz_n
    if (contact_dur_s < cfg.accidental_max_duration_s) and (peak_fz < cfg.accidental_max_peak_fz_n):
        reasons.append(QC_REASON_ACCIDENTAL_TOUCHES)

    # 8. Insufficient contact
    if peak_fz < eff_min_fz or ep.active_taxels_peak < cfg.min_active_taxels:
        reasons.append(QC_REASON_INSUFFICIENT_CONTACT)

    # 9. Unusable contact duration (too brief or stuck/hung beyond limit)
    if contact_dur_s < cfg.min_contact_duration_s or contact_dur_s > cfg.max_contact_duration_s:
        reasons.append(QC_REASON_UNUSABLE_CONTACT_DURATION)

    # 10. Incomplete release (tail frames remain heavily loaded instead of releasing cleanly)
    tail_k = max(1, min(3, len(fz_per_frame)))
    tail_fz = float(np.mean(fz_per_frame[-tail_k:]))
    raw_tail_fz = float(np.mean(raw_fz_per_frame[-tail_k:]))
    if peak_fz >= eff_min_fz and tail_fz >= max(cfg.incomplete_release_min_n, cfg.incomplete_release_frac * peak_fz):
        reasons.append(QC_REASON_INCOMPLETE_RELEASE)

    # 11. Excessive movement artefacts (extreme high-frequency force/shear jitter spikes)
    max_jerk = 0.0
    spike_ratio = 0.0
    if c_end - c_start >= 5:
        t_c = ts_clean[c_start:c_end]
        # Floor dt to the nominal hardware sampling period (~11 ms at 91 Hz) so Windows/macOS
        # USB CDC-ACM burst-delivered packets (1-3 ms apart on host monotonic clock) do not
        # artificially inflate a normal 0.2 N (2-LSB) bread pinch step into a >180 N/s spike.
        nominal_dt = 1.0 / max(1.0, float(cfg.expected_hz))
        dt_c = np.maximum(np.diff(t_c), nominal_dt)
        dfz_dt = np.abs(np.diff(fz_per_frame[c_start:c_end])) / dt_c
        max_jerk = float(np.max(dfz_dt)) if dfz_dt.size else 0.0
        spike_ratio = float(np.mean(dfz_dt > cfg.max_movement_jerk_n_per_s)) if dfz_dt.size else 0.0
        if max_jerk > cfg.max_movement_jerk_n_per_s * 1.5 or spike_ratio > cfg.max_movement_spike_ratio:
            reasons.append(QC_REASON_EXCESSIVE_MOVEMENT_ARTEFACTS)

    # Deduplicate reasons preserving order
    unique_reasons = tuple(dict.fromkeys(reasons))

    # Enforce ground-truth source rule (never model prediction as GT)
    gt_lbl, gt_src = sanitize_ground_truth(ground_truth_label, ground_truth_source)

    # Classify into GOLD | SILVER | UNLABELLED | REJECTED | REVIEW
    has_hard_reject = any(r in HARD_REJECT_REASONS for r in unique_reasons)
    has_review = any(r in REVIEW_REASONS for r in unique_reasons)

    if has_hard_reject:
        status = QC_STATUS_REJECTED
    elif has_review:
        status = QC_STATUS_REVIEW
    elif gt_lbl is None or gt_src == "unlabelled":
        status = QC_STATUS_UNLABELLED
    elif gt_src in GOLD_GT_SOURCES:
        status = QC_STATUS_GOLD
    elif gt_src in SILVER_GT_SOURCES:
        status = QC_STATUS_SILVER
    else:
        # Unknown/ambiguous label provenance -> quarantine for human REVIEW
        status = QC_STATUS_REVIEW

    bucket = RETENTION_BUCKETS[status]
    ret_days = RETENTION_POLICY_DAYS[status]
    training_eligible = status in (QC_STATUS_GOLD, QC_STATUS_SILVER)

    return QCResult(
        status=status,
        reason_codes=unique_reasons,
        retention_bucket=bucket,
        retention_days=ret_days,
        training_eligible=training_eligible,
        diagnostics={
            "n_frames": t_len,
            "contact_duration_s": round(contact_dur_s, 4),
            "peak_fz_n": round(peak_fz, 4),
            "active_taxels_peak": int(ep.active_taxels_peak),
            "tail_fz_n": round(tail_fz, 4),
            "raw_tail_fz_n": round(raw_tail_fz, 4),
            "used_calibrated_qc_wrench": bool(wr_eval is not wr_clean),
            "saturated_frame_frac": round(sat_frac, 4),
            "missing_frame_frac": round(missing_frac, 4),
            "max_sampling_gap_s": round(max_gap_s, 4),
            "baseline_offset_n": round(baseline_offset_n, 4),
            "max_jerk_n_per_s": round(max_jerk, 2),
            "content_sha256": digest,
        },
    )


# ---------------------------------------------------------------------------
# 22-Field Durable Episode Record Builder & Backwards-Compatible Normalizer
# ---------------------------------------------------------------------------


def build_episode_record(
    *,
    episode_id: str,
    timestamps_s: np.ndarray,
    taxels_arr: np.ndarray,
    wrench_arr: np.ndarray,
    finger_names: Sequence[str],
    npz_rel_path: str,
    timestamp_utc: Optional[str] = None,
    device_id: Optional[str] = None,
    operator_id: Optional[str] = None,
    session_id: Optional[str] = None,
    product_id: Optional[str] = None,
    batch_id: Optional[str] = None,
    physical_specimen_id: Optional[str] = None,
    ground_truth_label: Optional[str] = None,
    ground_truth_source: Optional[str] = None,
    glove_configuration: Optional[Dict[str, Any]] = None,
    finger_configuration: Optional[Dict[str, Any]] = None,
    calibration_version: str = "cal_v1",
    software_version: str = "0.1.0",
    model_version: Optional[str] = None,
    derived_features: Optional[Dict[str, Any]] = None,
    prediction: Optional[Dict[str, Any]] = None,
    confidence: Optional[float] = None,
    qc_result: Optional[QCResult] = None,
    synchronisation_status: Optional[Dict[str, Any]] = None,
    phase_segmentation: Optional[SixPhaseSegmentation] = None,
    camera_enabled: bool = False,
    pseudonymize: bool = True,
    source_provenance: str | SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
    original_source_provenance: Optional[str | SourceProvenance] = None,
    source_specimen_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a complete, durable 22-field + immutable provenance tactile episode metadata dictionary."""
    pred_lbl = None
    if isinstance(prediction, dict):
        pred_lbl = prediction.get("predicted_class") or prediction.get("label")
    gt_lbl, gt_src = sanitize_ground_truth(
        ground_truth_label,
        ground_truth_source,
        prediction_label=str(pred_lbl) if pred_lbl is not None else None,
    )
    resolved_prov, resolved_orig_prov, resolved_src_spec = resolve_provenance_fields(
        source_provenance=source_provenance,
        original_source_provenance=original_source_provenance,
        source_specimen_id=source_specimen_id,
    )

    ts_iso = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    dev_id = pseudonymize_identifier(device_id, namespace="dev") if (pseudonymize and device_id) else str(device_id or "dev_unknown")
    op_id = pseudonymize_identifier(operator_id, namespace="op") if (pseudonymize and operator_id) else str(operator_id or "")

    t_len = int(len(timestamps_s))
    ts_rel = timestamps_s - timestamps_s[0] if t_len > 0 else np.zeros((0,), dtype=np.float64)
    dur_s = float(ts_rel[-1]) if t_len >= 2 else 0.0
    hz = float((t_len - 1) / dur_s) if dur_s > 1e-4 else 0.0
    content_sha = compute_raw_tactile_sha256(taxels_arr, wrench_arr)
    active_contact_sha = compute_active_contact_tactile_sha256(taxels_arr, wrench_arr)

    n_fingers = len(finger_names)
    n_taxels_per_finger = int(taxels_arr.shape[2]) if taxels_arr.ndim >= 3 else 85
    total_taxels = n_fingers * n_taxels_per_finger

    glove_cfg = dict(glove_configuration) if glove_configuration else {
        "hardware": "paxini_gen4",
        "n_fingers": n_fingers,
        "n_taxels_per_finger": n_taxels_per_finger,
        "total_taxels": total_taxels,
        "axes_per_taxel": 3,
        "nominal_rate_hz": 91.0,
    }
    finger_cfg = dict(finger_configuration) if finger_configuration else {
        "finger_names": list(finger_names),
        "n_fingers": n_fingers,
        "taxels_per_finger": {name: n_taxels_per_finger for name in finger_names},
    }

    seg = phase_segmentation or segment_six_phases(timestamps_s, wrench_arr)
    qc_dict = qc_result.to_dict() if qc_result is not None else {
        "status": QC_STATUS_GOLD if gt_src in GOLD_GT_SOURCES else (QC_STATUS_SILVER if gt_src in SILVER_GT_SOURCES else QC_STATUS_UNLABELLED),
        "reason_codes": [],
        "retention_bucket": "episodes" if gt_lbl else "unlabelled",
        "retention_days": RETENTION_POLICY_DAYS[QC_STATUS_GOLD if gt_lbl else QC_STATUS_UNLABELLED],
        "training_eligible": bool(gt_lbl and gt_src in (GOLD_GT_SOURCES | SILVER_GT_SOURCES)),
        "diagnostics": {},
    }

    sync_dict = dict(synchronisation_status) if synchronisation_status else {
        "state": "pending",
        "content_sha256": content_sha,
        "synced_at_utc": None,
        "remote_path": None,
        "attempts": 0,
    }

    spec_id = str(physical_specimen_id or f"spec_{episode_id}").strip()
    conf_val = float(confidence) if confidence is not None and math.isfinite(float(confidence)) else None

    record: Dict[str, Any] = {
        "schema": EPISODE_SCHEMA_VERSION,
        # 1-8: identity & provenance
        "episode_id": str(episode_id),
        "timestamp": ts_iso,
        "device_id": dev_id,
        "operator_id": op_id,
        "session_id": str(session_id or "session_default"),
        "product_id": str(product_id or (gt_lbl or "unspecified")),
        "batch_id": str(batch_id or f"batch_{ts_iso[:10]}"),
        "physical_specimen_id": spec_id,
        # 9-10: verified ground truth (strictly never model prediction)
        "ground_truth_label": gt_lbl,
        "ground_truth_source": gt_src,
        # 11-15: hardware, calibration & version provenance
        "glove_configuration": glove_cfg,
        "finger_configuration": finger_cfg,
        "calibration_version": str(calibration_version),
        "software_version": str(software_version),
        "model_version": str(model_version or "none"),
        # 16-18: native raw stream references & derived features
        "raw_tactile_measurements": {
            "npz_file": str(npz_rel_path),
            "taxels_shape": list(taxels_arr.shape),
            "taxels_dtype": str(taxels_arr.dtype),
            "wrench_shape": list(wrench_arr.shape),
            "wrench_dtype": str(wrench_arr.dtype),
            "content_sha256": content_sha,
            "raw_tactile_sha256": content_sha,
            "active_contact_tactile_sha256": active_contact_sha,
            "native_full_stream_preserved": True,
            "six_phase_segmentation": seg.to_metadata(),
        },
        "sampling_timestamps": {
            "npz_key": "timestamps_s",
            "n_frames": t_len,
            "duration_s": round(dur_s, 4),
            "sample_rate_hz": round(hz, 2),
        },
        "derived_features": dict(derived_features or {}),
        # 19-20: model prediction (kept strictly separate from ground_truth_label)
        "prediction": dict(prediction) if prediction is not None else None,
        "confidence": conf_val,
        # 21-22: automated QC & sync tracking
        "data_quality_status": qc_dict,
        "synchronisation_status": sync_dict,
        # Backwards-compatible legacy aliases
        "recorded_at_utc": ts_iso,
        "sample_id": spec_id,
        "object_label": gt_lbl if gt_lbl is not None else "unlabelled",
        "trust_tier": qc_dict["status"] if qc_dict["status"] in (QC_STATUS_GOLD, QC_STATUS_SILVER) else "UNVERIFIED",
        "finger_names": list(finger_names),
        "n_taxels_per_finger": n_taxels_per_finger,
        "n_frames": t_len,
        "duration_s": round(dur_s, 4),
        "sample_rate_hz": round(hz, 1),
        "npz_file": str(npz_rel_path),
        "content_sha256": content_sha,
        "raw_tactile_sha256": content_sha,
        "active_contact_tactile_sha256": active_contact_sha,
        "source_provenance": resolved_prov,
        "original_source_provenance": resolved_orig_prov,
        "source_specimen_id": resolved_src_spec,
        "camera_enabled": bool(camera_enabled),
    }
    if extra:
        for k, v in extra.items():
            # Never allow extra metadata to overwrite ground-truth or provenance integrity silently
            if k in (
                "ground_truth_label",
                "ground_truth_source",
                "source_provenance",
                "original_source_provenance",
                "raw_tactile_sha256",
                "active_contact_tactile_sha256",
                "source_specimen_id",
            ):
                continue
            record.setdefault(k, v)
    return record


def validate_episode_record(record: Dict[str, Any]) -> List[str]:
    """Validate that a record contains all 22 required fields and respects GT invariants."""
    errors: List[str] = []
    for key in REQUIRED_EPISODE_FIELDS:
        if key not in record:
            errors.append(f"Missing required episode field: {key}")

    gt_src = str(record.get("ground_truth_source") or "").strip().lower()
    if gt_src in FORBIDDEN_GT_SOURCES:
        errors.append(f"Forbidden ground_truth_source={gt_src!r}: model prediction used as ground truth")

    qc = record.get("data_quality_status")
    qc_status = qc.get("status") if isinstance(qc, dict) else str(qc or "")
    if qc_status and qc_status not in VALID_QC_STATUSES:
        errors.append(f"Invalid data_quality_status={qc_status!r}")
    if qc_status in (QC_STATUS_GOLD, QC_STATUS_SILVER) and not record.get("ground_truth_label"):
        errors.append(f"Episode marked {qc_status} without a verified ground_truth_label")
    return errors


def normalize_legacy_episode_meta(legacy_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Backfill all 22 required fields on legacy v1 episode metadata dicts cleanly."""
    m = dict(legacy_meta)
    ep_id = str(m.get("episode_id") or "ep_legacy")
    ts = str(m.get("timestamp") or m.get("recorded_at_utc") or datetime.now(timezone.utc).isoformat(timespec="seconds"))
    spec_id = str(m.get("physical_specimen_id") or m.get("sample_id") or ep_id)
    raw_tier = str(m.get("trust_tier") or "GOLD").strip().upper()
    raw_lbl = m.get("ground_truth_label")
    if raw_lbl is None:
        legacy_obj = m.get("object_label")
        if raw_tier in ("GOLD", "SILVER") and legacy_obj and str(legacy_obj).lower() != "unlabelled":
            raw_lbl = str(legacy_obj)
    raw_src = m.get("ground_truth_source")
    if not raw_src:
        if raw_lbl is None:
            raw_src = "unlabelled"
        elif m.get("was_correction"):
            raw_src = "human_corrected"
        elif raw_tier == "SILVER":
            raw_src = "cross_modal_vlm_agreed"
        else:
            raw_src = "labeled_collection"

    f_names = list(m.get("finger_names") or [])
    n_tax = int(m.get("n_taxels_per_finger") or 85)
    qc_val = m.get("data_quality_status")
    if not isinstance(qc_val, dict):
        status = raw_tier if raw_tier in VALID_QC_STATUSES else (QC_STATUS_UNLABELLED if raw_lbl is None else QC_STATUS_REVIEW)
        qc_val = {
            "status": status,
            "reason_codes": [],
            "retention_bucket": RETENTION_BUCKETS.get(status, "episodes"),
            "retention_days": RETENTION_POLICY_DAYS.get(status, 365),
            "training_eligible": status in (QC_STATUS_GOLD, QC_STATUS_SILVER),
            "diagnostics": {},
        }

    defaults: Dict[str, Any] = {
        "episode_id": ep_id,
        "timestamp": ts,
        "device_id": str(m.get("device_id") or "dev_legacy"),
        "operator_id": str(m.get("operator_id") or ""),
        "session_id": str(m.get("session_id") or m.get("shift_id") or "session_legacy"),
        "product_id": str(m.get("product_id") or raw_lbl or "unspecified"),
        "batch_id": str(m.get("batch_id") or f"batch_{ts[:10]}"),
        "physical_specimen_id": spec_id,
        "ground_truth_label": raw_lbl,
        "ground_truth_source": str(raw_src),
        "glove_configuration": m.get("glove_configuration") or {
            "hardware": "paxini_gen4",
            "n_fingers": len(f_names),
            "n_taxels_per_finger": n_tax,
            "total_taxels": len(f_names) * n_tax,
            "axes_per_taxel": 3,
            "nominal_rate_hz": 91.0,
        },
        "finger_configuration": m.get("finger_configuration") or {
            "finger_names": f_names,
            "n_fingers": len(f_names),
        },
        "calibration_version": str(m.get("calibration_version") or "cal_legacy"),
        "software_version": str(m.get("software_version") or "0.1.0"),
        "model_version": str(m.get("model_version") or "unknown"),
        "raw_tactile_measurements": m.get("raw_tactile_measurements") or {
            "npz_file": str(m.get("npz_file") or ""),
            "tensors": m.get("tensors") or {},
            "content_sha256": str(m.get("raw_tactile_sha256") or m.get("content_sha256") or ""),
            "raw_tactile_sha256": str(m.get("raw_tactile_sha256") or m.get("content_sha256") or ""),
            "native_full_stream_preserved": True,
        },
        "sampling_timestamps": m.get("sampling_timestamps") or {
            "npz_key": "timestamps_s",
            "n_frames": int(m.get("n_frames") or 0),
            "duration_s": float(m.get("duration_s") or 0.0),
            "sample_rate_hz": float(m.get("sample_rate_hz") or 0.0),
        },
        "derived_features": dict(m.get("derived_features") or m.get("summary") or {}),
        "prediction": m.get("prediction"),
        "confidence": m.get("confidence"),
        "data_quality_status": qc_val,
        "synchronisation_status": m.get("synchronisation_status") or {
            "state": "local_only",
            "content_sha256": str(m.get("content_sha256") or ""),
            "synced_at_utc": None,
            "remote_path": None,
            "attempts": 0,
        },
    }
    for k, v in defaults.items():
        m.setdefault(k, v)
    return m
