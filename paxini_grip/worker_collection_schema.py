"""Canonical Versioned Worker Data Collection Schema v2.0.0 (Section 5).

Every physical recording preserves all **13 required fields**:
  1.  ``physical_specimen_id`` (immutable physical specimen identifier)
  2.  ``original_recording_id`` (immutable original episode/recording identifier)
  3.  ``product_identity`` (nullable; ``None`` when not independently verified)
  4.  Independently verified condition & physical property fields:
        - ``freshness`` (``verified_fresh`` | ``verified_stale`` | ``None``)
        - ``proofing_condition`` (``verified_underproofed`` | ``verified_overproofed`` | ``verified_normal_proof`` | ``None``)
        - ``texture_firmness`` (``verified_soft`` | ``verified_firm`` | ``None``)
        - ``physical_properties`` (extensible dict of independently measured properties)
  5.  ``batch_id``
  6.  ``operator_pseudonym`` & ``device_pseudonym`` (privacy-preserving; rejects raw PII)
  7.  ``provenance`` (immutable ``source_provenance``, ``original_source_provenance``,
      ``raw_tactile_sha256``, ``active_contact_tactile_sha256``, ``source_specimen_id`` —
      integrated directly with PR #11's ``paxini_grip.episode_qc`` guards)
  8.  ``raw_tactile_measurements`` (lossless pointer + integrity hash + shape/dtype metadata)
  9.  ``calibration_and_sensor_health`` (``tare_offset``, ``dead_finger_flags``,
      ``active_taxel_count``, ``firmware_version``, ``driver_version``,
      ``calibration_timestamp``, ``calibration_valid``, ``sensor_faults``)
  10. ``label_source`` (verified source; strictly forbids ``model_prediction`` / ``inferred``)
  11. ``label_corrections`` (append-only audit trail; never overwrites history or launders provenance)
  12. ``missing_label_indicators`` (explicit per-field missing/unknown boolean map)
  13. ``training_eligibility_by_task`` (per-task structured ``{"eligible": bool, "reasons": [...]}``)

Also provides ``upgrade_legacy_record`` for deterministic, backward-compatible loading
of legacy v1 recordings (e.g. ``paper_bag_joint_391`` and existing worker ``_meta.json``)
without ever guessing or fabricating unverified orthogonal fields.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from uuid import uuid4

from .episode_qc import (
    QC_STATUS_GOLD,
    QC_STATUS_REJECTED,
    QC_STATUS_REVIEW,
    QC_STATUS_SILVER,
    QC_STATUS_UNLABELLED,
    SourceProvenance,
    VALID_SOURCE_PROVENANCES,
    is_production_eligible_provenance,
    normalize_source_provenance,
    pseudonymize_identifier,
    resolve_origin_for_label_correction,
    resolve_provenance_fields,
)
from .task_schema import (
    DEFAULT_TASK_REGISTRY,
    GROUND_TRUTH_FIELD_NAMES,
    GroundTruthViolationError,
    SpecimenGroundTruth,
    TaskName,
    TaskRegistry,
    TaskVocabularyError,
    is_missing_label,
    normalize_optional_label,
    normalize_slug,
    validate_label_source,
    validate_physical_properties,
)
from .worker_compatibility import (
    PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED,
    WorkerCompatibilityConfirmation,
    evaluate_prospective_worker_compatibility,
)

WORKER_COLLECTION_SCHEMA_ID = "paxini_worker_collection_v2"
WORKER_COLLECTION_SCHEMA_VERSION = "2.0.0"
COLLECTION_QUALITY_SCHEMA_VERSION = "2.1.0"

ADDITIVE_COLLECTION_QUALITY_FIELDS: Tuple[str, ...] = (
    "collection_quality_schema_version",
    "recording_saved",
    "training_eligible",
    "training_eligibility_reasons",
    "quality_grade",
    "qc_flags",
    "finger_count",
    "active_fingers",
    "finger_layout_grade",
    "drift_severity",
)

# All 13 canonical required field groups in v2.0.0 records
REQUIRED_WORKER_COLLECTION_FIELDS: Tuple[str, ...] = (
    "physical_specimen_id",          # 1
    "original_recording_id",         # 2
    "product_identity",              # 3
    "freshness",                     # 4a
    "proofing_condition",            # 4b
    "texture_firmness",              # 4c
    "physical_properties",           # 4d
    "batch_id",                      # 5
    "operator_pseudonym",            # 6a
    "device_pseudonym",              # 6b
    "provenance",                    # 7
    "raw_tactile_measurements",      # 8
    "calibration_and_sensor_health", # 9
    "label_source",                  # 10
    "label_corrections",             # 11
    "missing_label_indicators",      # 12
    "training_eligibility_by_task",  # 13
)

CALIBRATION_HEALTH_KEYS: Tuple[str, ...] = (
    "calibration_id",
    "calibration_timestamp",
    "tare_offset",
    "dead_finger_flags",
    "active_taxel_count",
    "firmware_version",
    "driver_version",
    "calibration_valid",
    "sensor_faults",
)

# ---------------------------------------------------------------------------
# Pseudonym & PII Guard
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_EMAIL_ANYWHERE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PATH_PII_RE = re.compile(r"(/Users/|/home/|C:\\Users\\|/var/folders/|\\\\)", re.IGNORECASE)
_PHONE_PII_RE = re.compile(r"^\+?[0-9][0-9\-\s().]{6,}[0-9]$")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_PSEUDONYM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]{1,63}$")


class PseudonymValidationError(ValueError):
    """Raised when an operator or device pseudonym contains obvious raw PII or invalid format."""


def is_raw_pii(value: str) -> Optional[str]:
    """Return a reason string if ``value`` looks like raw PII, else ``None``."""
    s = str(value or "").strip()
    if not s:
        return None
    if _EMAIL_RE.match(s) or _EMAIL_ANYWHERE_RE.search(s):
        return "contains email address"
    if _PATH_PII_RE.search(s) or "/" in s or "\\" in s:
        return "contains filesystem path"
    if any(ch.isspace() for ch in s):
        return "contains whitespace (possible raw full name)"
    if _PHONE_PII_RE.match(s):
        return "resembles phone number"
    if _IPV4_RE.match(s):
        return "resembles raw IP address"
    return None


def validate_pseudonym(
    value: Optional[str],
    *,
    field_name: str = "operator_pseudonym",
    allow_empty: bool = False,
) -> str:
    """Validate that a pseudonym is privacy-preserving and contains zero obvious raw PII."""
    s = str(value or "").strip()
    if not s:
        if allow_empty:
            return ""
        raise PseudonymValidationError(f"{field_name} is required and cannot be empty.")
    pii_reason = is_raw_pii(s)
    if pii_reason is not None:
        raise PseudonymValidationError(
            f"Refusing raw PII in {field_name}={value!r} ({pii_reason}); "
            "use pseudonymize_operator() / pseudonymize_device() to generate a pseudonym."
        )
    if not _PSEUDONYM_RE.match(s):
        raise PseudonymValidationError(
            f"Invalid {field_name}={value!r}; expected ASCII pseudonym token matching "
            f"{_PSEUDONYM_RE.pattern!r} (e.g. 'op_a1b2c3d4e5f60718' or 'dev_a1b2c3d4e5f60718')."
        )
    return s


def pseudonymize_operator(raw_id: Optional[str], *, salt: str = "") -> str:
    """Generate a stable, non-reversible operator pseudonym (``op_<16hex>``)."""
    val = str(raw_id or "").strip()
    if not val:
        return "op_unknown"
    return pseudonymize_identifier(val, namespace="op", salt=salt)


def pseudonymize_device(raw_id: Optional[str], *, salt: str = "") -> str:
    """Generate a stable, non-reversible device pseudonym (``dev_<16hex>``)."""
    val = str(raw_id or "").strip()
    if not val:
        return "dev_unknown"
    return pseudonymize_identifier(val, namespace="dev", salt=salt)


def _coerce_legacy_pseudonym(raw_id: Optional[str], *, namespace: str, default: str) -> str:
    val = str(raw_id or "").strip()
    if not val:
        return default
    if is_raw_pii(val) is not None or not _PSEUDONYM_RE.match(val):
        return pseudonymize_identifier(val, namespace=namespace)
    return val


# ---------------------------------------------------------------------------
# Calibration & Sensor Health Snapshot
# ---------------------------------------------------------------------------


def build_calibration_health_snapshot(
    *,
    calibration_id: str = "cal_unknown",
    calibration_timestamp: Optional[str] = None,
    tare_offset: Optional[Mapping[str, Any]] = None,
    dead_finger_flags: Optional[Mapping[str, bool]] = None,
    active_taxel_count: Optional[Union[int, Mapping[str, int]]] = None,
    firmware_version: str = "unknown",
    driver_version: str = "paxini_grip_0.1.0",
    calibration_valid: bool = True,
    sensor_faults: Sequence[str] = (),
) -> Dict[str, Any]:
    """Construct the canonical field #9 calibration & sensor health snapshot."""
    dead_flags = {str(k): bool(v) for k, v in (dead_finger_flags or {}).items()}
    tare_clean: Dict[str, Any] = {}
    for k, v in (tare_offset or {}).items():
        if isinstance(v, (list, tuple)):
            tare_clean[str(k)] = [float(x) for x in v]
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            tare_clean[str(k)] = float(v)
        else:
            tare_clean[str(k)] = v

    if isinstance(active_taxel_count, Mapping):
        taxel_cnt: Union[int, Dict[str, int]] = {str(k): int(v) for k, v in active_taxel_count.items()}
    elif active_taxel_count is not None:
        taxel_cnt = int(active_taxel_count)
    else:
        taxel_cnt = 0

    return {
        "calibration_id": str(calibration_id or "cal_unknown"),
        "calibration_timestamp": str(calibration_timestamp) if calibration_timestamp else None,
        "tare_offset": tare_clean,
        "dead_finger_flags": dead_flags,
        "active_taxel_count": taxel_cnt,
        "firmware_version": str(firmware_version or "unknown"),
        "driver_version": str(driver_version or "unknown"),
        "calibration_valid": bool(calibration_valid),
        "sensor_faults": [str(f) for f in sensor_faults],
    }


# ---------------------------------------------------------------------------
# Per-Task Training Eligibility Evaluation (Field #13)
# ---------------------------------------------------------------------------


def evaluate_training_eligibility_by_task(
    record: Mapping[str, Any],
    *,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    trust_legacy_missing: bool = False,
    allow_non_physical: bool = False,
    hashes_verified_from_content: bool = False,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute structured per-task training eligibility for every registered task.

    A recording is eligible for task ``T`` ONLY when ALL hold:
      1. Provenance passes ``is_production_eligible_provenance`` (physical-original only
         by default; replays, derived, augmented, synthetic fixtures, unknown/missing blocked).
      2. Not excluded/undone/invalidated and QC status is not ``REJECTED`` or ``REVIEW``.
      3. Calibration snapshot is valid (if present).
      4. ``label_source`` is verified and NOT a forbidden/model-inferred source.
      5. ``raw_tactile_sha256`` integrity hash is present.
      6. Task ``T``'s orthogonal ground-truth label is non-missing (non-``None``) and valid
         within task ``T``'s isolated vocabulary.
    """
    common_blockers: List[str] = []

    # 1. Provenance check (integrated with PR #11's fail-closed guard).
    # Verify BOTH nested `provenance` and top-level fields fail-closed and reject mismatches.
    prov_block = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
    has_nested_src = "source_provenance" in prov_block
    has_top_src = "source_provenance" in record
    has_nested_orig = "original_source_provenance" in prov_block
    has_top_orig = "original_source_provenance" in record

    nested_src = normalize_source_provenance(prov_block.get("source_provenance")) if has_nested_src else None
    top_src = normalize_source_provenance(record.get("source_provenance")) if has_top_src else None
    nested_orig = normalize_source_provenance(prov_block.get("original_source_provenance")) if has_nested_orig else None
    top_orig = normalize_source_provenance(record.get("original_source_provenance")) if has_top_orig else None

    if has_nested_src and has_top_src and nested_src != top_src:
        common_blockers.append(
            f"provenance_mismatch:source_provenance(nested={nested_src},top={top_src})"
        )
    if has_nested_orig and has_top_orig and nested_orig != top_orig:
        common_blockers.append(
            f"provenance_mismatch:original_source_provenance(nested={nested_orig},top={top_orig})"
        )

    probes: List[Dict[str, Any]] = []
    if has_nested_src or has_nested_orig:
        probes.append(
            {
                "source_provenance": nested_src if has_nested_src else top_src,
                "original_source_provenance": nested_orig if has_nested_orig else top_orig,
            }
        )
    if has_top_src or has_top_orig or not probes:
        probes.append(
            {
                "source_provenance": top_src if has_top_src else nested_src,
                "original_source_provenance": top_orig if has_top_orig else nested_orig,
            }
        )
    for probe in probes:
        prov_ok, prov_reason = is_production_eligible_provenance(
            probe,
            trust_legacy_missing=trust_legacy_missing,
            allow_non_physical=allow_non_physical,
        )
        if not prov_ok:
            blocker = f"ineligible_provenance:{prov_reason}"
            if blocker not in common_blockers:
                common_blockers.append(blocker)

    # 2. Exclusion / undo / invalidation / trust_tier / QC checks (fail-closed)
    if bool(record.get("excluded_from_training", False)):
        common_blockers.append("excluded_from_training")
    raw_trust_tier = str(record.get("trust_tier") or "").strip().upper()
    if raw_trust_tier in ("UNVERIFIED", "BRONZE", "REJECTED", "INVALID", "REVIEW"):
        common_blockers.append(f"trust_tier:{raw_trust_tier}")
    gt_status = str(record.get("ground_truth_status") or "").strip().lower()
    if gt_status in ("undone", "invalidated"):
        common_blockers.append(f"ground_truth_status:{gt_status}")

    qc = record.get("data_quality_status")
    if isinstance(qc, Mapping):
        qc_status = str(qc.get("status") or "").strip().upper()
        if qc.get("training_eligible") is False:
            common_blockers.append("qc_training_eligible_false")
    else:
        qc_status = str(qc or "").strip().upper()
    if qc_status and qc_status not in (QC_STATUS_GOLD, QC_STATUS_SILVER):
        common_blockers.append(f"qc_status:{qc_status}")
    if record.get("training_eligible") is False:
        if "collection_training_eligible_false" not in common_blockers:
            common_blockers.append("collection_training_eligible_false")
        for r in (record.get("training_eligibility_reasons") or ()):
            rs = str(r).strip()
            if rs and rs not in common_blockers:
                common_blockers.append(rs)
    if bool(record.get("blocking_fault", False)) or str(record.get("drift_severity") or "").strip().lower() == "severe":
        if "blocking_fault" not in common_blockers:
            common_blockers.append("blocking_fault")

    # 3. Calibration validity check
    cal_health = record.get("calibration_and_sensor_health")
    if isinstance(cal_health, Mapping) and cal_health.get("calibration_valid") is False:
        common_blockers.append("invalid_calibration")

    # 4. Label source check (anti-inference guard)
    raw_src = record.get("label_source")
    try:
        validated_src = validate_label_source(
            str(raw_src) if raw_src is not None else None,
            allow_unlabelled=True,
        )
        if validated_src == "unlabelled":
            common_blockers.append("unlabelled_source")
    except GroundTruthViolationError:
        common_blockers.append(f"forbidden_label_source:{raw_src}")

    # 5. Raw tactile integrity hash check
    raw_meas = record.get("raw_tactile_measurements") if isinstance(record.get("raw_tactile_measurements"), Mapping) else {}
    raw_sha = str(
        prov_block.get("raw_tactile_sha256")
        or raw_meas.get("raw_tactile_sha256")
        or raw_meas.get("content_sha256")
        or record.get("raw_tactile_sha256")
        or ""
    ).strip()
    if not raw_sha:
        common_blockers.append("missing_raw_tactile_sha256")

    # 6. Physical specimen ID presence check
    if not str(record.get("physical_specimen_id") or "").strip():
        common_blockers.append("missing_physical_specimen_id")

    # 7. Prospective worker compatibility quarantine guard (fail-closed by default;
    #    previously authorised historical TRAIN (when content hashes verified) and
    #    caller-declared legacy v1 archives pass automatically; new prospective worker
    #    recordings require explicit out-of-band confirmation).
    compat_ok, compat_reason = evaluate_prospective_worker_compatibility(
        record,
        trust_legacy_historical=bool(trust_legacy_missing),
        allow_staging_synthetic_fixture=bool(allow_non_physical),
        hashes_verified_from_content=bool(hashes_verified_from_content),
        confirmation=worker_compatibility,
    )
    if not compat_ok:
        common_blockers.append(compat_reason or PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED)

    # Per-task label validation
    out: Dict[str, Dict[str, Any]] = {}
    extra_labels = record.get("extra_task_labels") if isinstance(record.get("extra_task_labels"), Mapping) else {}
    for task_name in registry.list_tasks():
        tdef = registry.get(task_name)
        reasons = list(common_blockers)
        raw_lbl = record.get(tdef.field_name)
        if raw_lbl is None and tdef.field_name in extra_labels:
            raw_lbl = extra_labels.get(tdef.field_name)

        if is_missing_label(raw_lbl):
            reasons.append(f"missing_label:{tdef.field_name}")
        else:
            try:
                registry.validate_label(task_name, raw_lbl, allow_none=False)
            except TaskVocabularyError:
                reasons.append(f"invalid_label_for_task:{task_name}:{raw_lbl}")

        out[task_name] = {
            "eligible": len(reasons) == 0,
            "reasons": reasons,
        }
    return out


# ---------------------------------------------------------------------------
# Canonical 13-Field Record Builder, Validator & Append-Only Corrections
# ---------------------------------------------------------------------------


@dataclass
class LabelCorrectionEntry:
    """One append-only audit entry in field #11 ``label_corrections``."""

    correction_id: str
    timestamp_utc: str
    field: str
    old_value: Any
    new_value: Any
    reason: str
    actor_pseudonym: str
    label_source: str = "qa_supervisor"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "timestamp_utc": self.timestamp_utc,
            "field": self.field,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "reason": self.reason,
            "actor_pseudonym": self.actor_pseudonym,
            "label_source": self.label_source,
        }


def build_worker_collection_record(
    *,
    physical_specimen_id: str,
    original_recording_id: str,
    batch_id: str,
    operator_pseudonym: str,
    device_pseudonym: str,
    raw_tactile_measurements: Mapping[str, Any],
    product_identity: Optional[str] = None,
    freshness: Optional[str] = None,
    proofing_condition: Optional[str] = None,
    texture_firmness: Optional[str] = None,
    physical_properties: Optional[Mapping[str, Any]] = None,
    label_source: str = "unlabelled",
    source_provenance: Union[str, SourceProvenance] = SourceProvenance.ORIGINAL_PHYSICAL,
    original_source_provenance: Optional[Union[str, SourceProvenance]] = None,
    source_specimen_id: Optional[str] = None,
    raw_tactile_sha256: Optional[str] = None,
    active_contact_tactile_sha256: Optional[str] = None,
    calibration_and_sensor_health: Optional[Mapping[str, Any]] = None,
    label_corrections: Sequence[Mapping[str, Any]] = (),
    recorded_at_utc: Optional[str] = None,
    data_quality_status: Optional[Mapping[str, Any]] = None,
    excluded_from_training: bool = False,
    ground_truth_status: Optional[str] = None,
    extra_task_labels: Optional[Mapping[str, Optional[str]]] = None,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    allow_non_physical: bool = False,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    """Build and validate a canonical v2.0.0 13-field worker collection record."""
    spec_id = str(physical_specimen_id or "").strip()
    if not spec_id:
        raise ValueError("physical_specimen_id is required and immutable.")
    orig_rec_id = str(original_recording_id or "").strip()
    if not orig_rec_id:
        raise ValueError("original_recording_id is required and immutable.")
    bid = str(batch_id or "").strip()

    # Validate privacy-preserving pseudonyms (rejects obvious raw PII)
    op_pseudo = validate_pseudonym(operator_pseudonym, field_name="operator_pseudonym")
    dev_pseudo = validate_pseudonym(device_pseudonym, field_name="device_pseudonym")

    # Validate orthogonal ground-truth fields + anti-inference guard
    gt = SpecimenGroundTruth(
        product_identity=product_identity,
        freshness=freshness,
        proofing_condition=proofing_condition,
        texture_firmness=texture_firmness,
        physical_properties=dict(physical_properties or {}),
        label_source=label_source,
        extra_task_labels=dict(extra_task_labels or {}),
    )

    # Validate & resolve immutable source provenance via PR #11's episode_qc module
    resolved_src_prov, resolved_orig_prov, resolved_src_spec = resolve_provenance_fields(
        source_provenance=source_provenance,
        original_source_provenance=original_source_provenance,
        source_specimen_id=source_specimen_id or spec_id,
    )

    # Raw tactile measurements & integrity hash
    raw_meas = dict(raw_tactile_measurements or {})
    eff_raw_sha = str(
        raw_tactile_sha256
        or raw_meas.get("raw_tactile_sha256")
        or raw_meas.get("content_sha256")
        or ""
    ).strip().lower()
    eff_active_sha = str(
        active_contact_tactile_sha256
        or raw_meas.get("active_contact_tactile_sha256")
        or ""
    ).strip().lower()
    if eff_raw_sha:
        raw_meas["raw_tactile_sha256"] = eff_raw_sha
        raw_meas.setdefault("content_sha256", eff_raw_sha)
    if eff_active_sha:
        raw_meas["active_contact_tactile_sha256"] = eff_active_sha
    raw_meas.setdefault("native_full_stream_preserved", True)

    provenance = {
        "source_provenance": resolved_src_prov,
        "original_source_provenance": resolved_orig_prov,
        "raw_tactile_sha256": eff_raw_sha,
        "active_contact_tactile_sha256": eff_active_sha,
        "source_specimen_id": resolved_src_spec,
    }

    # Calibration & sensor health snapshot (field #9)
    if calibration_and_sensor_health is not None:
        cal_snap = build_calibration_health_snapshot(
            calibration_id=str(calibration_and_sensor_health.get("calibration_id") or calibration_and_sensor_health.get("calibration_version") or "cal_unknown"),
            calibration_timestamp=calibration_and_sensor_health.get("calibration_timestamp"),
            tare_offset=calibration_and_sensor_health.get("tare_offset"),
            dead_finger_flags=calibration_and_sensor_health.get("dead_finger_flags"),
            active_taxel_count=calibration_and_sensor_health.get("active_taxel_count"),
            firmware_version=str(calibration_and_sensor_health.get("firmware_version") or "unknown"),
            driver_version=str(calibration_and_sensor_health.get("driver_version") or "paxini_grip_0.1.0"),
            calibration_valid=bool(calibration_and_sensor_health.get("calibration_valid", True)),
            sensor_faults=calibration_and_sensor_health.get("sensor_faults") or (),
        )
    else:
        cal_snap = build_calibration_health_snapshot()

    # Validate any pre-existing append-only corrections
    validated_corrections: List[Dict[str, Any]] = []
    for corr in label_corrections:
        c = dict(corr)
        if "label_source" in c:
            validate_label_source(str(c["label_source"]), allow_unlabelled=False)
        if "actor_pseudonym" in c:
            validate_pseudonym(str(c["actor_pseudonym"]), field_name="actor_pseudonym")
        validated_corrections.append(c)

    ts_iso = recorded_at_utc or datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    record: Dict[str, Any] = {
        "schema": WORKER_COLLECTION_SCHEMA_ID,
        "schema_version": WORKER_COLLECTION_SCHEMA_VERSION,
        "recorded_at_utc": ts_iso,
        # 1-2: immutable identity
        "physical_specimen_id": spec_id,
        "original_recording_id": orig_rec_id,
        # 3-4: orthogonal verified ground truth
        "product_identity": gt.product_identity,
        "freshness": gt.freshness,
        "proofing_condition": gt.proofing_condition,
        "texture_firmness": gt.texture_firmness,
        "physical_properties": dict(gt.physical_properties),
        # 5-6: batch & privacy-preserving pseudonyms
        "batch_id": bid,
        "operator_pseudonym": op_pseudo,
        "device_pseudonym": dev_pseudo,
        # 7-9: provenance, raw tactile payload pointer & calibration/health snapshot
        "provenance": provenance,
        "raw_tactile_measurements": raw_meas,
        "calibration_and_sensor_health": cal_snap,
        # 10-12: label source, append-only corrections, missing indicators
        "label_source": gt.label_source,
        "label_corrections": validated_corrections,
        "missing_label_indicators": gt.missing_label_indicators(),
        # Top-level provenance mirrors for seamless interop with PR #11 & validation.py
        "source_provenance": resolved_src_prov,
        "original_source_provenance": resolved_orig_prov,
        "raw_tactile_sha256": eff_raw_sha,
        "active_contact_tactile_sha256": eff_active_sha,
        "excluded_from_training": bool(excluded_from_training),
    }
    if gt.extra_task_labels:
        record["extra_task_labels"] = dict(gt.extra_task_labels)
    if data_quality_status is not None:
        record["data_quality_status"] = dict(data_quality_status)
    if ground_truth_status is not None:
        record["ground_truth_status"] = str(ground_truth_status)

    # 13: per-task structured training eligibility
    record["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
        record,
        registry=registry,
        allow_non_physical=allow_non_physical,
        worker_compatibility=worker_compatibility,
    )
    return record


def apply_label_correction(
    record: Mapping[str, Any],
    *,
    field: str,
    new_value: Any,
    reason: str,
    actor_pseudonym: str,
    label_source: str = "qa_supervisor",
    timestamp_utc: Optional[str] = None,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    """Return a new record with an append-only label correction applied safely.

    Guarantees:
      - NEVER silently overwrites or truncates ``label_corrections`` history.
      - Validates ``field`` and ``new_value`` against the field's isolated orthogonal vocabulary
        (or ``None`` to revoke/mark unknown).
      - Rejects forbidden ``label_source`` (``model_prediction``, ``inferred``, ``predicted``).
      - Rejects raw PII in ``actor_pseudonym``.
      - Preserves immutable ``physical_specimen_id``, ``original_recording_id``, and
        ``raw_tactile_sha256``.
      - Uses PR #11's ``resolve_origin_for_label_correction`` so non-physical provenance
        can NEVER be laundered into ``original_physical``.
      - Recomputes ``missing_label_indicators`` and ``training_eligibility_by_task``.
    """
    fld = normalize_slug(field)
    if fld not in GROUND_TRUTH_FIELD_NAMES and not registry.has(fld):
        raise ValueError(
            f"Unsupported correction field {field!r}; expected one of {GROUND_TRUTH_FIELD_NAMES} "
            f"or a registered task."
        )
    if not str(reason or "").strip():
        raise ValueError("A non-empty reason is required for every label correction.")

    # Anti-inference guard & pseudonym PII guard
    validated_source = validate_label_source(label_source, allow_unlabelled=False)
    validated_actor = validate_pseudonym(actor_pseudonym, field_name="actor_pseudonym")

    updated = copy.deepcopy(dict(record))
    if fld == "physical_properties":
        old_val = copy.deepcopy(updated.get("physical_properties") or {})
        validated_new: Any = validate_physical_properties(new_value)
        updated["physical_properties"] = validated_new
    elif fld in GROUND_TRUTH_FIELD_NAMES:
        old_val = updated.get(fld)
        validated_new = registry.validate_label(fld, new_value, allow_none=True)
        updated[fld] = validated_new
    else:
        extras = dict(updated.get("extra_task_labels") or {})
        old_val = extras.get(fld)
        validated_new = registry.validate_label(fld, new_value, allow_none=True)
        extras[fld] = validated_new
        updated["extra_task_labels"] = extras

    # Monotonic fail-closed provenance update (NEVER launders non-physical provenance!)
    prov = dict(updated.get("provenance") or {})
    cur_src_prov = normalize_source_provenance(prov.get("source_provenance", updated.get("source_provenance")))
    cur_orig_prov = normalize_source_provenance(
        prov.get("original_source_provenance", updated.get("original_source_provenance"))
    )
    resolved_orig = resolve_origin_for_label_correction(cur_src_prov, cur_orig_prov)
    prov["source_provenance"] = SourceProvenance.CORRECTED_LABEL.value
    prov["original_source_provenance"] = resolved_orig
    updated["provenance"] = prov
    updated["source_provenance"] = SourceProvenance.CORRECTED_LABEL.value
    updated["original_source_provenance"] = resolved_orig

    # Append-only audit trail
    now_dt = datetime.now(timezone.utc)
    ts_iso = timestamp_utc or now_dt.isoformat(timespec="milliseconds")
    entry = LabelCorrectionEntry(
        correction_id=f"corr_{now_dt.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}",
        timestamp_utc=ts_iso,
        field=fld,
        old_value=old_val,
        new_value=validated_new,
        reason=str(reason).strip(),
        actor_pseudonym=validated_actor,
        label_source=validated_source,
    )
    corrections = list(updated.get("label_corrections") or [])
    corrections.append(entry.to_dict())
    updated["label_corrections"] = corrections

    # Update label_source if previously unlabelled or keep latest verified source
    extra_vals = dict(updated.get("extra_task_labels") or {}).values()
    has_any_label = (
        any(
            updated.get(k) is not None
            for k in ("product_identity", "freshness", "proofing_condition", "texture_firmness")
        )
        or any(v is not None for v in extra_vals)
        or bool(updated.get("physical_properties"))
    )
    updated["label_source"] = validated_source if has_any_label else "unlabelled"

    # Recompute missing_label_indicators & training_eligibility_by_task
    gt = SpecimenGroundTruth(
        product_identity=updated.get("product_identity"),
        freshness=updated.get("freshness"),
        proofing_condition=updated.get("proofing_condition"),
        texture_firmness=updated.get("texture_firmness"),
        physical_properties=dict(updated.get("physical_properties") or {}),
        label_source=updated["label_source"],
        extra_task_labels=dict(updated.get("extra_task_labels") or {}),
    )
    updated["missing_label_indicators"] = gt.missing_label_indicators()
    updated["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
        updated,
        registry=registry,
        worker_compatibility=worker_compatibility,
    )
    return updated


def validate_worker_collection_record(
    record: Mapping[str, Any],
    *,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    allow_non_physical: bool = False,
    trust_legacy_missing: bool = False,
    hashes_verified_from_content: bool = False,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> List[str]:
    """Validate a canonical v2.0.0 worker collection record; return list of errors (empty == valid)."""
    errors: List[str] = []

    if record.get("schema") != WORKER_COLLECTION_SCHEMA_ID:
        errors.append(
            f"Invalid schema={record.get('schema')!r}; expected {WORKER_COLLECTION_SCHEMA_ID!r}."
        )
    if str(record.get("schema_version") or "") != WORKER_COLLECTION_SCHEMA_VERSION:
        errors.append(
            f"Invalid schema_version={record.get('schema_version')!r}; "
            f"expected {WORKER_COLLECTION_SCHEMA_VERSION!r}."
        )

    for key in REQUIRED_WORKER_COLLECTION_FIELDS:
        if key not in record:
            errors.append(f"Missing required field: {key}")

    if not str(record.get("physical_specimen_id") or "").strip():
        errors.append("physical_specimen_id must be a non-empty string.")
    if not str(record.get("original_recording_id") or "").strip():
        errors.append("original_recording_id must be a non-empty string.")

    # Pseudonym PII checks
    for pfield in ("operator_pseudonym", "device_pseudonym"):
        if pfield in record:
            try:
                validate_pseudonym(record.get(pfield), field_name=pfield)
            except PseudonymValidationError as exc:
                errors.append(str(exc))

    # Orthogonal ground-truth & anti-inference checks
    try:
        gt = SpecimenGroundTruth(
            product_identity=record.get("product_identity"),
            freshness=record.get("freshness"),
            proofing_condition=record.get("proofing_condition"),
            texture_firmness=record.get("texture_firmness"),
            physical_properties=record.get("physical_properties") or {},
            label_source=str(record.get("label_source") or "unlabelled"),
            extra_task_labels=record.get("extra_task_labels") or {},
        )
        # Also validate product_identity & extra_task_labels against custom tasks in `registry`
        if gt.product_identity is not None:
            registry.validate_label(TaskName.PRODUCT_IDENTITY, gt.product_identity, allow_none=False)
        for ek, ev in gt.extra_task_labels.items():
            if ev is not None and registry.has(ek):
                registry.validate_label(ek, ev, allow_none=False)

        expected_missing = gt.missing_label_indicators()
        actual_missing = record.get("missing_label_indicators")
        if not isinstance(actual_missing, Mapping):
            errors.append("missing_label_indicators must be a mapping.")
        else:
            for mf, exp_val in expected_missing.items():
                if actual_missing.get(mf) is not exp_val:
                    errors.append(
                        f"missing_label_indicators[{mf!r}]={actual_missing.get(mf)!r} "
                        f"does not match field value (expected {exp_val!r})."
                    )
    except (GroundTruthViolationError, TaskVocabularyError, ValueError) as exc:
        errors.append(str(exc))

    # Provenance block: validate legality, prevent laundering, and verify top-level agreement
    prov = record.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("provenance must be a mapping.")
    else:
        for pk in ("source_provenance", "original_source_provenance", "raw_tactile_sha256"):
            if pk not in prov:
                errors.append(f"provenance missing required key: {pk}")

        p_src = normalize_source_provenance(prov.get("source_provenance"))
        p_orig = normalize_source_provenance(prov.get("original_source_provenance"))
        if p_src is not None and p_src not in VALID_SOURCE_PROVENANCES:
            errors.append(f"Invalid provenance.source_provenance={p_src!r}.")
        if p_orig is not None and p_orig not in VALID_SOURCE_PROVENANCES:
            errors.append(f"Invalid provenance.original_source_provenance={p_orig!r}.")
        if p_src == SourceProvenance.ORIGINAL_PHYSICAL.value and p_orig not in (
            None,
            SourceProvenance.ORIGINAL_PHYSICAL.value,
        ):
            errors.append(
                f"Laundered provenance: source_provenance='original_physical' cannot have "
                f"original_source_provenance={p_orig!r}."
            )
        if p_orig == SourceProvenance.CORRECTED_LABEL.value:
            errors.append("provenance.original_source_provenance cannot be 'corrected_label'.")

        if "source_provenance" in record:
            top_src = normalize_source_provenance(record.get("source_provenance"))
            if top_src != p_src:
                errors.append(
                    f"Top-level source_provenance={top_src!r} disagrees with "
                    f"provenance.source_provenance={p_src!r}."
                )
        if "original_source_provenance" in record:
            top_orig = normalize_source_provenance(record.get("original_source_provenance"))
            if top_orig != p_orig:
                errors.append(
                    f"Top-level original_source_provenance={top_orig!r} disagrees with "
                    f"provenance.original_source_provenance={p_orig!r}."
                )

    # Raw tactile measurements
    if not isinstance(record.get("raw_tactile_measurements"), Mapping):
        errors.append("raw_tactile_measurements must be a mapping.")

    # Calibration & sensor health snapshot
    cal = record.get("calibration_and_sensor_health")
    if not isinstance(cal, Mapping):
        errors.append("calibration_and_sensor_health must be a mapping.")
    else:
        for ck in ("tare_offset", "dead_finger_flags", "active_taxel_count", "firmware_version", "driver_version"):
            if ck not in cal:
                errors.append(f"calibration_and_sensor_health missing key: {ck}")

    # Append-only label_corrections audit validation
    corrs = record.get("label_corrections")
    if not isinstance(corrs, list):
        errors.append("label_corrections must be a list.")
    else:
        for idx, c in enumerate(corrs):
            if not isinstance(c, Mapping):
                errors.append(f"label_corrections[{idx}] must be a mapping.")
                continue
            for ck in ("timestamp_utc", "field", "old_value", "new_value", "reason", "actor_pseudonym"):
                if ck not in c:
                    errors.append(f"label_corrections[{idx}] missing key: {ck}")
            if "label_source" in c:
                try:
                    validate_label_source(str(c["label_source"]), allow_unlabelled=False)
                except GroundTruthViolationError as exc:
                    errors.append(f"label_corrections[{idx}]: {exc}")
            if "actor_pseudonym" in c:
                try:
                    validate_pseudonym(str(c["actor_pseudonym"]), field_name=f"label_corrections[{idx}].actor_pseudonym")
                except PseudonymValidationError as exc:
                    errors.append(str(exc))

    # Training eligibility by task (presence + strict fail-closed consistency check)
    elig = record.get("training_eligibility_by_task")
    if not isinstance(elig, Mapping):
        errors.append("training_eligibility_by_task must be a mapping.")
    else:
        expected_elig = evaluate_training_eligibility_by_task(
            record,
            registry=registry,
            trust_legacy_missing=trust_legacy_missing,
            allow_non_physical=allow_non_physical,
            hashes_verified_from_content=hashes_verified_from_content,
            worker_compatibility=worker_compatibility,
        )
        for tname in registry.list_tasks():
            if tname not in elig or not isinstance(elig[tname], Mapping):
                errors.append(f"training_eligibility_by_task missing task entry: {tname}")
            elif "eligible" not in elig[tname] or "reasons" not in elig[tname]:
                errors.append(f"training_eligibility_by_task[{tname!r}] must contain 'eligible' and 'reasons'.")
            else:
                exp_ok = bool(expected_elig[tname]["eligible"])
                got_ok = bool(elig[tname]["eligible"])
                if got_ok != exp_ok:
                    errors.append(
                        f"training_eligibility_by_task[{tname!r}].eligible={got_ok!r} contradicts "
                        f"computed eligibility={exp_ok!r} (reasons={expected_elig[tname]['reasons']})."
                    )

    return errors


# ---------------------------------------------------------------------------
# Backward-Compatible Legacy v1 Loader / Upgrader
# ---------------------------------------------------------------------------


def upgrade_legacy_record(
    raw_meta: Mapping[str, Any],
    *,
    trust_legacy_provenance: bool = False,
    default_operator_pseudonym: str = "op_legacy_unknown",
    default_device_pseudonym: str = "dev_legacy_unknown",
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    hashes_verified_from_content: bool = False,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    """Deterministically upgrade a legacy v1 recording (or pass through v2.0.0) into v2.0.0.

    Strict guarantees:
      - Flat legacy ``object_label`` (e.g. ``flaky_croissant``, ``stale_baguette``, or
        ``verified_fresh``) is routed to its EXACT orthogonal field ONLY.
      - All other unverified orthogonal fields remain explicitly ``None`` (NEVER guessed!).
        For example, legacy ``object_label="stale_baguette"`` sets
        ``product_identity="stale_baguette"`` while keeping ``freshness=None``,
        ``proofing_condition=None``, and ``texture_firmness=None``.
      - Legacy worker ``_meta.json`` with BOTH ``product_identity="white_sandwich_bread"``
        and ``ground_truth_label="verified_fresh"`` populates BOTH orthogonal fields cleanly.
      - Raw PII in legacy ``operator_id`` / ``device_id`` is safely pseudonymized.
      - Provenance fails closed if missing unless ``trust_legacy_provenance=True`` is
        explicitly passed for a declared trusted legacy archive (e.g. ``paper_bag_joint_391``).
    """
    m = dict(raw_meta)

    # Already canonical v2.0.0: validate & return clean deep copy with recomputed eligibility
    if m.get("schema") == WORKER_COLLECTION_SCHEMA_ID and str(m.get("schema_version") or "") == WORKER_COLLECTION_SCHEMA_VERSION:
        out = copy.deepcopy(m)
        out["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
            out,
            registry=registry,
            trust_legacy_missing=trust_legacy_provenance,
            hashes_verified_from_content=hashes_verified_from_content,
            worker_compatibility=worker_compatibility,
        )
        return out

    # WorkerDatasetSink embeds canonical v2.0.0 under "worker_collection_record" alongside legacy v2 fields
    embedded = m.get("worker_collection_record")
    if (
        isinstance(embedded, Mapping)
        and embedded.get("schema") == WORKER_COLLECTION_SCHEMA_ID
        and str(embedded.get("schema_version") or "") == WORKER_COLLECTION_SCHEMA_VERSION
    ):
        out = copy.deepcopy(dict(embedded))
        if "excluded_from_training" in m:
            out["excluded_from_training"] = bool(m["excluded_from_training"])
        if m.get("trust_tier") is not None and str(m.get("trust_tier")).strip():
            out["trust_tier"] = str(m["trust_tier"]).strip().upper()
        if m.get("ground_truth_status") is not None:
            out["ground_truth_status"] = str(m["ground_truth_status"])
        if isinstance(m.get("data_quality_status"), Mapping):
            out["data_quality_status"] = dict(m["data_quality_status"])
        # Reflect outer provenance updates (e.g., after supervisor label correction) without laundering
        outer_src = normalize_source_provenance(m.get("source_provenance"))
        outer_orig = normalize_source_provenance(m.get("original_source_provenance"))
        if outer_src is not None:
            out["source_provenance"] = outer_src
            out.setdefault("provenance", {})["source_provenance"] = outer_src
        if "original_source_provenance" in m:
            out["original_source_provenance"] = outer_orig
            out.setdefault("provenance", {})["original_source_provenance"] = outer_orig
        # Sync any outer supervisor corrections appended via VisuoTactileDatasetRecorder.correct_episode_label
        # Match by (timestamp_utc, field, new_value) so prior apply_label_correction entries never hide new ones,
        # and always record the true prior value of THAT orthogonal field (never a different field's label).
        outer_hist = list(m.get("correction_history") or ())
        existing_corrs = list(out.get("label_corrections") or ())
        synced_sigs = {
            (
                str(c.get("timestamp_utc") or ""),
                str(c.get("field") or ""),
                str(c.get("new_value") or ""),
            )
            for c in existing_corrs
            if isinstance(c, Mapping)
        }
        added_any = False
        for idx, ch in enumerate(outer_hist):
            if not isinstance(ch, Mapping):
                continue
            new_l = ch.get("new_label")
            routed_new = registry.infer_task_for_legacy_label(new_l)
            corr_field = routed_new[0] if routed_new is not None else "product_identity"
            canon_new = routed_new[1] if routed_new is not None else new_l
            ch_ts = str(ch.get("timestamp_utc") or out.get("recorded_at_utc") or "")
            sig = (ch_ts, corr_field, str(canon_new or ""))
            if sig in synced_sigs:
                continue
            synced_sigs.add(sig)
            true_old_val = out.get(corr_field)
            actor_raw = ch.get("actor_pseudonym") or ch.get("supervisor_id") or ch.get("actor") or "supervisor"
            existing_corrs.append(
                LabelCorrectionEntry(
                    correction_id=str(ch.get("correction_id") or f"corr_sync_{idx + 1}"),
                    timestamp_utc=ch_ts,
                    field=corr_field,
                    old_value=true_old_val,
                    new_value=canon_new,
                    reason=str(ch.get("reason") or "supervisor_correction"),
                    actor_pseudonym=_coerce_legacy_pseudonym(actor_raw, namespace="op", default="op_supervisor"),
                    label_source="human_corrected",
                ).to_dict()
            )
            if routed_new is not None:
                out[routed_new[0]] = routed_new[1]
            added_any = True
        if added_any:
            out["label_corrections"] = existing_corrs
            out["label_source"] = "human_corrected"
            gt_sync = SpecimenGroundTruth(
                product_identity=out.get("product_identity"),
                freshness=out.get("freshness"),
                proofing_condition=out.get("proofing_condition"),
                texture_firmness=out.get("texture_firmness"),
                physical_properties=dict(out.get("physical_properties") or {}),
                label_source=out["label_source"],
                extra_task_labels=dict(out.get("extra_task_labels") or {}),
            )
            out["missing_label_indicators"] = gt_sync.missing_label_indicators()
        # Embedded worker_collection_record proves this is a modern v2 worker capture, NEVER legacy v1.
        out["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
            out,
            registry=registry,
            trust_legacy_missing=False,
            hashes_verified_from_content=hashes_verified_from_content,
            worker_compatibility=worker_compatibility,
        )
        return out

    # 1-2. Immutable IDs
    orig_rec_id = str(
        m.get("original_recording_id") or m.get("episode_id") or f"ep_legacy_{uuid4().hex[:8]}"
    ).strip()
    phys_spec_id = str(
        m.get("physical_specimen_id") or m.get("specimen_id") or m.get("sample_id") or orig_rec_id
    ).strip()

    # 5. Batch ID
    ts_iso = str(
        m.get("recorded_at_utc") or m.get("timestamp") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    batch_id = str(m.get("batch_id") or f"legacy_batch_{ts_iso[:10]}").strip()

    # 6. Privacy-preserving pseudonyms
    raw_op = m.get("operator_pseudonym") or m.get("pseudonymous_operator_id") or m.get("operator_id") or m.get("worker_id")
    raw_dev = m.get("device_pseudonym") or m.get("pseudonymous_device_id") or m.get("device_id") or m.get("glove_id")
    op_pseudo = _coerce_legacy_pseudonym(raw_op, namespace="op", default=default_operator_pseudonym)
    dev_pseudo = _coerce_legacy_pseudonym(raw_dev, namespace="dev", default=default_device_pseudonym)

    # 10. Label source (enforce anti-inference guard even on legacy imports!)
    raw_tier = str(m.get("trust_tier") or "").strip().upper()
    raw_src = m.get("label_source") or m.get("ground_truth_source") or m.get("label_provenance")
    is_explicit_excluded = bool(m.get("excluded_from_training", False))
    is_unverified = raw_tier == "UNVERIFIED" or is_explicit_excluded

    if raw_src is not None and str(raw_src).strip():
        # Strictly reject model_prediction / inferred even in legacy payloads
        label_source = validate_label_source(str(raw_src), allow_unlabelled=True)
    else:
        label_source = "unlabelled" if is_unverified else "legacy_import"

    # 3-4. Strict validation of explicit orthogonal fields + deterministic routing of flat legacy fields
    # Preserve verified product_identity & freshness metadata on explicitly excluded QC-degraded
    # recordings (where excluded_from_training=True guarantees training_eligibility_by_task[*].eligible=False).
    # For UNVERIFIED-only records (trust_tier="UNVERIFIED" without excluded_from_training=True),
    # strip labels matching master AND carry trust_tier onto the canonical record so all tasks
    # remain strictly training-ineligible.
    product_identity: Optional[str] = None
    freshness: Optional[str] = None
    proofing_condition: Optional[str] = None
    texture_firmness: Optional[str] = None
    physical_properties = validate_physical_properties(m.get("physical_properties"))

    has_verified_source = label_source != "unlabelled" and (
        not is_unverified
        or (is_explicit_excluded and raw_src is not None and str(raw_src).strip() != "")
    )
    if has_verified_source:
        # (a) Explicit orthogonal fields MUST validate strictly against their own task vocabulary
        #     (NEVER silently copy a cross-task label into another field!).
        if not is_missing_label(m.get("product_identity")):
            product_identity = registry.validate_label(
                TaskName.PRODUCT_IDENTITY, m.get("product_identity"), allow_none=False
            )
        if not is_missing_label(m.get("freshness")):
            freshness = registry.validate_label(
                TaskName.FRESHNESS, m.get("freshness"), allow_none=False
            )
        if not is_missing_label(m.get("proofing_condition")):
            proofing_condition = registry.validate_label(
                TaskName.PROOFING_CONDITION, m.get("proofing_condition"), allow_none=False
            )
        if not is_missing_label(m.get("texture_firmness")):
            texture_firmness = registry.validate_label(
                TaskName.TEXTURE_FIRMNESS, m.get("texture_firmness"), allow_none=False
            )

        # (b) Flat legacy fields (never reading `prediction`!) routed deterministically ONLY to empty slots
        legacy_flat_fields: List[Tuple[str, Any]] = [
            ("verified_condition", m.get("verified_condition")),
            ("ground_truth_label", m.get("ground_truth_label")),
            ("object_label", m.get("object_label")),
            ("product_id", m.get("product_id")),
        ]

        for fname, raw_val in legacy_flat_fields:
            if is_missing_label(raw_val):
                continue
            routed = registry.infer_task_for_legacy_label(raw_val)
            if routed is None:
                continue
            tname, canon_lbl = routed
            if tname == TaskName.PRODUCT_IDENTITY.value and product_identity is None:
                if fname == "product_id" and canon_lbl == "unspecified":
                    continue
                product_identity = canon_lbl
            elif tname == TaskName.FRESHNESS.value and freshness is None:
                freshness = canon_lbl
            elif tname == TaskName.PROOFING_CONDITION.value and proofing_condition is None:
                proofing_condition = canon_lbl
            elif tname == TaskName.TEXTURE_FIRMNESS.value and texture_firmness is None:
                texture_firmness = canon_lbl

    has_any_gt = any(
        v is not None for v in (product_identity, freshness, proofing_condition, texture_firmness)
    ) or bool(physical_properties)
    if not has_any_gt:
        label_source = "unlabelled"

    # 7. Provenance (fail-closed unless explicitly trusted legacy archive)
    raw_meas_in = m.get("raw_tactile_measurements") if isinstance(m.get("raw_tactile_measurements"), Mapping) else {}
    raw_sha = str(
        m.get("raw_tactile_sha256")
        or raw_meas_in.get("raw_tactile_sha256")
        or raw_meas_in.get("content_sha256")
        or m.get("content_sha256")
        or ""
    ).strip().lower()
    active_sha = str(
        m.get("active_contact_tactile_sha256")
        or raw_meas_in.get("active_contact_tactile_sha256")
        or ""
    ).strip().lower()

    raw_src_prov = normalize_source_provenance(m.get("source_provenance"))
    raw_orig_prov = normalize_source_provenance(m.get("original_source_provenance"))
    if raw_src_prov is None:
        if trust_legacy_provenance:
            eff_src_prov: Optional[str] = SourceProvenance.ORIGINAL_PHYSICAL.value
            eff_orig_prov: Optional[str] = SourceProvenance.ORIGINAL_PHYSICAL.value
        else:
            # Preserve missing provenance fail-closed so training_eligibility_by_task blocks it!
            eff_src_prov = None
            eff_orig_prov = raw_orig_prov
    else:
        eff_src_prov, eff_orig_prov, _ = resolve_provenance_fields(
            source_provenance=raw_src_prov,
            original_source_provenance=raw_orig_prov,
        )

    # 8. Raw tactile measurements
    raw_meas: Dict[str, Any] = dict(raw_meas_in)
    raw_meas.setdefault("npz_file", str(m.get("npz_file") or ""))
    if raw_sha:
        raw_meas["raw_tactile_sha256"] = raw_sha
        raw_meas.setdefault("content_sha256", raw_sha)
    if active_sha:
        raw_meas["active_contact_tactile_sha256"] = active_sha
    if "n_frames" in m:
        raw_meas.setdefault("n_frames", int(m["n_frames"]))
    if "sample_rate_hz" in m:
        raw_meas.setdefault("sample_rate_hz", float(m["sample_rate_hz"]))
    raw_meas.setdefault("native_full_stream_preserved", True)

    # 9. Calibration & sensor health snapshot
    glove_cfg = m.get("glove_configuration") if isinstance(m.get("glove_configuration"), Mapping) else {}
    finger_names = list(m.get("finger_names") or (m.get("finger_configuration") or {}).get("finger_names") or ())
    n_tax = int(m.get("n_taxels_per_finger") or glove_cfg.get("n_taxels_per_finger") or 85)
    total_taxels = int(glove_cfg.get("total_taxels") or (len(finger_names) * n_tax))
    cal_in = m.get("calibration_and_sensor_health") if isinstance(m.get("calibration_and_sensor_health"), Mapping) else {}
    cal_snap = build_calibration_health_snapshot(
        calibration_id=str(cal_in.get("calibration_id") or m.get("calibration_version") or m.get("calibration_id") or "cal_legacy"),
        calibration_timestamp=cal_in.get("calibration_timestamp"),
        tare_offset=cal_in.get("tare_offset") or {},
        dead_finger_flags=cal_in.get("dead_finger_flags") or {fn: False for fn in finger_names},
        active_taxel_count=cal_in.get("active_taxel_count") if "active_taxel_count" in cal_in else total_taxels,
        firmware_version=str(cal_in.get("firmware_version") or m.get("firmware_version") or "unknown"),
        driver_version=str(cal_in.get("driver_version") or m.get("software_version") or "paxini_grip_0.1.0"),
        calibration_valid=bool(cal_in.get("calibration_valid", True)),
        sensor_faults=cal_in.get("sensor_faults") or (),
    )

    # 11. Migrate legacy correction_history -> append-only label_corrections
    migrated_corrections: List[Dict[str, Any]] = []
    for idx, ch in enumerate(m.get("correction_history") or ()):
        if not isinstance(ch, Mapping):
            continue
        old_l = ch.get("old_label")
        new_l = ch.get("new_label")
        routed_new = registry.infer_task_for_legacy_label(new_l)
        corr_field = routed_new[0] if routed_new is not None else "product_identity"
        actor_raw = ch.get("actor_pseudonym") or ch.get("supervisor_id") or ch.get("actor") or "legacy_supervisor"
        migrated_corrections.append(
            LabelCorrectionEntry(
                correction_id=str(ch.get("correction_id") or f"legacy_corr_{idx + 1}"),
                timestamp_utc=str(ch.get("timestamp_utc") or ts_iso),
                field=corr_field,
                old_value=old_l,
                new_value=new_l,
                reason=str(ch.get("reason") or "legacy_correction"),
                actor_pseudonym=_coerce_legacy_pseudonym(actor_raw, namespace="op", default="op_legacy_supervisor"),
                label_source="human_corrected",
            ).to_dict()
        )

    gt = SpecimenGroundTruth(
        product_identity=product_identity,
        freshness=freshness,
        proofing_condition=proofing_condition,
        texture_firmness=texture_firmness,
        physical_properties=physical_properties,
        label_source=label_source,
    )

    provenance = {
        "source_provenance": eff_src_prov,
        "original_source_provenance": eff_orig_prov,
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "source_specimen_id": str(m.get("source_specimen_id") or phys_spec_id),
    }

    record: Dict[str, Any] = {
        "schema": WORKER_COLLECTION_SCHEMA_ID,
        "schema_version": WORKER_COLLECTION_SCHEMA_VERSION,
        "recorded_at_utc": ts_iso,
        "physical_specimen_id": phys_spec_id,
        "original_recording_id": orig_rec_id,
        "product_identity": gt.product_identity,
        "freshness": gt.freshness,
        "proofing_condition": gt.proofing_condition,
        "texture_firmness": gt.texture_firmness,
        "physical_properties": dict(gt.physical_properties),
        "batch_id": batch_id,
        "operator_pseudonym": op_pseudo,
        "device_pseudonym": dev_pseudo,
        "provenance": provenance,
        "raw_tactile_measurements": raw_meas,
        "calibration_and_sensor_health": cal_snap,
        "label_source": gt.label_source,
        "label_corrections": migrated_corrections,
        "missing_label_indicators": gt.missing_label_indicators(),
        "source_provenance": eff_src_prov,
        "original_source_provenance": eff_orig_prov,
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "excluded_from_training": bool(m.get("excluded_from_training", False)),
    }
    if isinstance(m.get("data_quality_status"), Mapping):
        record["data_quality_status"] = dict(m["data_quality_status"])
    if m.get("ground_truth_status") is not None:
        record["ground_truth_status"] = str(m["ground_truth_status"])
    if raw_tier:
        record["trust_tier"] = raw_tier
    # Preserve additive v2.1 collection quality / training-eligibility metadata when present
    for opt_key in ADDITIVE_COLLECTION_QUALITY_FIELDS:
        if opt_key in m and m[opt_key] is not None:
            val = m[opt_key]
            record[opt_key] = list(val) if isinstance(val, (list, tuple)) else val

    record["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
        record,
        registry=registry,
        trust_legacy_missing=trust_legacy_provenance,
        hashes_verified_from_content=hashes_verified_from_content,
        worker_compatibility=worker_compatibility,
    )
    return record


def load_worker_collection_record(
    meta_path: Union[Path, str],
    *,
    trust_legacy_provenance: bool = False,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    hashes_verified_from_content: bool = False,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    """Load an episode ``_meta.json`` (legacy v1 or canonical v2.0.0) as a canonical v2.0.0 record."""
    p = Path(meta_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Episode metadata at {p} is not a JSON object.")
    return upgrade_legacy_record(
        raw,
        trust_legacy_provenance=trust_legacy_provenance,
        registry=registry,
        hashes_verified_from_content=hashes_verified_from_content,
        worker_compatibility=worker_compatibility,
    )
