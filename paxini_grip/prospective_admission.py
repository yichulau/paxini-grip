"""Prospective Training Admission, Deterministic Partition Policy & Append-Only Registry (Workstream B1).

Provides fail-closed prospective cohort admission for continuous learning while preserving
all historical training/evaluation locks:

  - Historical HF revision ``f5e872b406ffda029930e7fd7c828658adadd386`` (890 train,
    475 independent_val, 440 untouched_final_holdout, 70 embargo, 228 dec28 quarantine,
    136 3F quarantine; split SHA-256
    ``2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282``) is NEVER modified
    or bypassed; any hash/ID belonging to historical holdout, val, quarantine, embargo,
    reserved, or historical train is hard-blocked from entering prospective TRAIN (and
    any prospective split).
  - Never accepts ``"main"`` (or any branch/tag name) as a manifest revision: requires an
    exact 40-char lowercase hex HF commit SHA for real runs, or an explicit ``staging-*``
    revision ID for isolated staging runs.
  - Strict staging isolation: staging registries and manifests carry ``is_staging=True``
    and can NEVER mix with non-staging registries or datasets.
  - Zero feature-flag env switches: all guards are unconditional and fail-closed.
  - Append-only JSONL registry (``prospective_registry.jsonl``) with immutable group
    partition assignments and deterministic pre-assigned partitions (``TRAIN``,
    ``DEVELOPMENT_VALIDATION``, ``LOCKED_FINAL_EVALUATION``, ``QUARANTINE``) computed
    strictly BEFORE looking at any model performance.
  - Per-recording ingestion QC reusing ``paxini_grip.episode_qc``,
    ``paxini_grip.specimen_identity``, ``paxini_grip.negative_collection``,
    ``paxini_grip.sensor_health``, ``paxini_grip.task_schema``, and
    ``paxini_grip.worker_collection_schema``.
  - Frozen prospective manifest (``prospective_manifest_<rev>_<fp12>.json``) with true
    unique physical specimen counts and an immutable SHA-256 dataset fingerprint over
    sorted admitted ``(episode_id, raw_tactile_sha256, partition, label)`` tuples.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import zipfile

import numpy as np

from .dataset_recorder import _append_jsonl_durable, _atomic_write_text
from .episode_qc import (
    FORBIDDEN_GT_SOURCES,
    QC_STATUS_GOLD,
    QC_STATUS_SILVER,
    QCConfig,
    SourceProvenance,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
    evaluate_episode_qc,
    is_production_eligible_provenance,
    normalize_source_provenance,
)
from .negative_collection import (
    evaluate_negative_episode_qc,
    is_negative_label,
    is_negative_recording_id,
    validate_negative_label,
)
from .sensor_health import (
    VERIFIED_FOUR_SENSOR_LAYOUTS,
    SensorHealthConfig,
    analyze_episode_sensor_health,
)
from .specimen_identity import (
    SpecimenIdentityError,
    format_physical_bag_id,
    normalize_age_hours,
    normalize_bakery_id,
    normalize_batch_id,
    normalize_loaf_id,
    normalize_pack_id,
    normalize_slice_id,
    pack_loaf_group_key,
    parse_physical_bag_id,
)
from .tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES
from .task_schema import (
    FORBIDDEN_LABEL_SOURCES,
    FRESHNESS_LABELS,
    GroundTruthViolationError,
    is_missing_label,
    normalize_slug,
    validate_label_source,
)
from .worker_compatibility import (
    PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED,
    WorkerCompatibilityConfirmation,
    evaluate_prospective_worker_compatibility,
)
from .worker_hardware import DEFAULT_UNLOADED_FORCE_THRESHOLD_N

# ---------------------------------------------------------------------------
# Frozen Historical Lock Constants (NEVER modify or weaken)
# ---------------------------------------------------------------------------

HISTORICAL_HF_REVISION: str = "f5e872b406ffda029930e7fd7c828658adadd386"
HISTORICAL_SPLIT_SHA256: str = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
HISTORICAL_EXPECTED_COUNTS: Dict[str, int] = {
    "train": 890,
    "independent_val": 475,
    "untouched_final_holdout": 440,
    "embargo": 70,
    "dec28_quarantine": 228,
    "three_finger_quarantine": 136,
}

PROSPECTIVE_REGISTRY_SCHEMA: str = "paxini_prospective_registry_v1"
PROSPECTIVE_MANIFEST_SCHEMA: str = "paxini_prospective_manifest_v1"
REGISTRY_FILENAME: str = "prospective_registry.jsonl"
STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK: str = "hf_historical_train_repack"
HISTORICAL_GUARD_MODE_PRODUCTION: str = "production_full_historical_lock"
HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY: str = "staging_train_only_lock"

GROUPING_LEVEL_BAKERY: str = "bakery"
GROUPING_LEVEL_PRODUCTION_BATCH: str = "production_batch"
GROUPING_LEVEL_LOAF_PACKAGE: str = "loaf_package"
VALID_GROUPING_LEVELS: Tuple[str, ...] = (
    GROUPING_LEVEL_BAKERY,
    GROUPING_LEVEL_PRODUCTION_BATCH,
    GROUPING_LEVEL_LOAF_PACKAGE,
)

# Canonical 6 genuine bread classes (3 SKUs x 2 freshness states)
BREAD_CLASSES_6: Tuple[str, ...] = tuple(DEFAULT_BAKERY_JOINT_CLASSES)
BREAD_SKUS_3: Tuple[str, ...] = ("croissant", "soft_bun", "white_sandwich_bread")
BREAD_CLASS_SET: frozenset[str] = frozenset(BREAD_CLASSES_6)

# Target pre-assigned split ratios (~70 / 15 / 15)
TARGET_PARTITION_RATIOS: Dict[str, float] = {
    "TRAIN": 0.70,
    "DEVELOPMENT_VALIDATION": 0.15,
    "LOCKED_FINAL_EVALUATION": 0.15,
}

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_STAGING_REV_RE = re.compile(r"^staging-[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_BRANCH_REVISIONS: frozenset[str] = frozenset({
    "main",
    "master",
    "head",
    "latest",
    "default",
    "origin/main",
    "origin/master",
})

_RECORDER_DEFAULT_2F: Tuple[str, str] = ("Ring-Tip", "Little-Tip")
_VALID_NAMED_FINGERS: frozenset[str] = frozenset({
    "Thumb-Tip",
    "Index-Tip",
    "Middle-Tip",
    "Ring-Tip",
    "Little-Tip",
})

_HISTORICAL_PROTECTED_BUCKETS: frozenset[str] = frozenset({
    "independent_val",
    "untouched_final_holdout",
    "final_holdout",
    "holdout",
    "val",
    "validation",
    "embargo",
    "dec28_quarantine",
    "3f_quarantine",
    "three_finger_quarantine",
    "quarantine",
    "reserved",
    "protected",
})


class ProspectiveAdmissionError(ValueError):
    """Base error for fail-closed prospective admission violations."""


class RevisionValidationError(ProspectiveAdmissionError):
    """Raised when an invalid or unpinned revision (such as 'main') is supplied."""


class StagingIsolationError(ProspectiveAdmissionError):
    """Raised when staging fixtures/revisions attempt to mix with a non-staging registry or vice versa."""


class HistoricalLockError(ProspectiveAdmissionError):
    """Raised when the mandatory production historical split lock is missing, invalid, or tampered."""


class GroupingInvariantError(ProspectiveAdmissionError):
    """Raised when the locked registry grouping level is missing, invalid, or mismatched."""


class PartitionLeakageError(AssertionError):
    """Raised if an internal sanity check ever detects cross-partition group leakage."""


class ProspectivePartition(str, Enum):
    """Pre-assigned deterministic dataset partitions (immutable once recorded)."""

    TRAIN = "TRAIN"
    DEVELOPMENT_VALIDATION = "DEVELOPMENT_VALIDATION"
    LOCKED_FINAL_EVALUATION = "LOCKED_FINAL_EVALUATION"
    QUARANTINE = "QUARANTINE"


class EligibilityDecision(str, Enum):
    """Exact per-recording admission decision recorded in the append-only registry."""

    ADMITTED_TRAIN = "ADMITTED_TRAIN"
    ADMITTED_DEV_VAL = "ADMITTED_DEV_VAL"
    ADMITTED_LOCKED_FINAL_EVAL = "ADMITTED_LOCKED_FINAL_EVAL"
    QUARANTINED = "QUARANTINED"
    DUPLICATE_SKIPPED = "DUPLICATE_SKIPPED"


PARTITION_TO_DECISION: Dict[str, str] = {
    ProspectivePartition.TRAIN.value: EligibilityDecision.ADMITTED_TRAIN.value,
    ProspectivePartition.DEVELOPMENT_VALIDATION.value: EligibilityDecision.ADMITTED_DEV_VAL.value,
    ProspectivePartition.LOCKED_FINAL_EVALUATION.value: EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
    ProspectivePartition.QUARANTINE.value: EligibilityDecision.QUARANTINED.value,
}

ADMITTED_PARTITIONS: Tuple[str, ...] = (
    ProspectivePartition.TRAIN.value,
    ProspectivePartition.DEVELOPMENT_VALIDATION.value,
    ProspectivePartition.LOCKED_FINAL_EVALUATION.value,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Revision Validation & Historical Split Index
# ---------------------------------------------------------------------------


def validate_manifest_revision(hf_revision: str, *, is_staging: bool) -> str:
    """Strictly validate and normalize the frozen manifest revision identifier.

    - NEVER accepts ``"main"``, ``"master"``, ``"HEAD"``, or branch/tag names.
    - Non-staging runs MUST supply an exact resolved 40-char lowercase hex HF commit SHA.
    - Staging runs MUST supply an explicit staging revision ID prefixed with ``"staging-"``.
    """
    raw = str(hf_revision or "").strip()
    if not raw:
        raise RevisionValidationError(
            "Manifest revision is required; 'main' and empty revisions are forbidden."
        )
    low = raw.lower()
    if low in _FORBIDDEN_BRANCH_REVISIONS:
        raise RevisionValidationError(
            f"Forbidden floating revision {raw!r}: never accept branch/tag refs such as 'main'. "
            "Supply an exact resolved 40-char HF commit SHA (or 'staging-...' with --staging)."
        )

    if is_staging:
        if not _STAGING_REV_RE.match(raw):
            raise StagingIsolationError(
                f"Staging mode requires an explicit revision prefixed with 'staging-' "
                f"(matching {_STAGING_REV_RE.pattern!r}), got {raw!r}."
            )
        return raw

    if raw.lower().startswith("staging-"):
        raise StagingIsolationError(
            f"Refusing staging revision {raw!r} in a non-staging registry/manifest."
        )
    if not _HEX40_RE.match(raw):
        raise RevisionValidationError(
            f"Invalid HF commit SHA {raw!r}: non-staging manifests require an exact resolved "
            "40-character lowercase hexadecimal commit SHA."
        )
    return raw


def _parse_kv_bag_string(raw: str) -> Dict[str, str]:
    """Parse QR/KV strings such as ``BAG=BK1-BKG02-L01-P01F|AGE_H=0`` into normalized fields."""
    text = str(raw or "").strip()
    if "=" not in text:
        return {}
    kv: Dict[str, str] = {}
    for part in re.split(r"[|;&\n\r]+", text):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        kv[k.strip().lower()] = v.strip()
    return kv


def _canonical_slice_ageing_stem(slice_id: str) -> str:
    """Strip optional trailing freshness/condition marker (e.g. ``P01F``/``P01S`` -> ``P01``)."""
    m = re.match(r"^([A-Za-z]+\d+)[FSfs]$", str(slice_id or "").strip())
    return m.group(1) if m else str(slice_id or "").strip()


def _normalize_specimen_and_group_keys(
    raw_specimen: str = "",
    *,
    meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Canonical case-insensitive specimen, loaf, and ageing-group normalizer.

    Shared identically by both historical split indexing and incoming episode lookups so
    uppercase/mixed-case bakeries (``BK1`` vs ``bk1``), QR strings (``BAG=...|AGE_H=...``),
    5-part slash UIDs, aged re-pinches (``P01F`` vs ``P01S``), and sibling slices
    (``P01F`` vs ``P02F``) always normalize to matching canonical keys.
    """
    spec_keys: Set[str] = set()
    loaf_keys: Set[str] = set()
    ageing_keys: Set[str] = set()

    m = meta if isinstance(meta, Mapping) else {}
    hierarchy = m.get("specimen_hierarchy") if isinstance(m.get("specimen_hierarchy"), Mapping) else {}

    raw_candidates: List[str] = []
    if raw_specimen and str(raw_specimen).strip():
        raw_candidates.append(str(raw_specimen).strip())
    for k in ("physical_specimen_id", "specimen_id", "sample_id", "qr_code"):
        v = str(m.get(k) or "").strip()
        if v:
            raw_candidates.append(v)
    h_spec = str(hierarchy.get("physical_specimen_id") or "").strip()
    if h_spec:
        raw_candidates.append(h_spec)

    kv: Dict[str, str] = {}
    bag_str = ""
    for cand in raw_candidates:
        if "=" in cand:
            kv.update(_parse_kv_bag_string(cand))
            b_val = kv.get("bag") or kv.get("physical_specimen_id") or ""
            if b_val and not bag_str:
                bag_str = b_val
        elif cand.count("/") == 4 and not bag_str:
            parts = cand.split("/")
            bag_str = parts[2]
            kv.setdefault("bakery", parts[0])
            kv.setdefault("batch", parts[1])
        elif cand.count("-") == 3 and not is_negative_recording_id(cand) and not bag_str:
            bag_str = cand

    bakery_raw = (
        kv.get("bakery")
        or kv.get("bakery_id")
        or kv.get("toko")
        or str(m.get("bakery_id") or hierarchy.get("bakery_id") or "").strip()
    )
    pack_raw = (
        kv.get("pack")
        or kv.get("pack_id")
        or kv.get("bungkus")
        or str(m.get("pack_id") or hierarchy.get("pack_id") or "").strip()
    )
    loaf_raw = (
        kv.get("loaf")
        or kv.get("loaf_id")
        or str(m.get("loaf_id") or hierarchy.get("loaf_id") or "").strip()
    )
    slice_raw = (
        kv.get("slice")
        or kv.get("slice_id")
        or kv.get("potong")
        or str(m.get("slice_id") or hierarchy.get("slice_id") or "").strip()
    )

    if bag_str and bag_str.count("-") == 3 and not is_negative_recording_id(bag_str):
        try:
            p_bk, p_pk, p_lf, p_sl = parse_physical_bag_id(bag_str)
            bk = normalize_bakery_id(bakery_raw) if bakery_raw else p_bk
            pk = normalize_pack_id(pack_raw) if pack_raw else p_pk
            lf = normalize_loaf_id(loaf_raw) if loaf_raw else p_lf
            sl = normalize_slice_id(slice_raw) if slice_raw else p_sl
            phys = format_physical_bag_id(bk, pk, lf, sl)
            spec_keys.add(phys.lower())
            lkey = pack_loaf_group_key(pk, lf, bakery_id=bk)
            loaf_keys.add(lkey.lower())
            stem = _canonical_slice_ageing_stem(sl)
            ageing_keys.add(f"ageing:{lkey}/{stem}".lower())
        except SpecimenIdentityError:
            pass
    elif pack_raw and loaf_raw:
        try:
            bk = normalize_bakery_id(bakery_raw) if bakery_raw else None
            pk = normalize_pack_id(pack_raw)
            lf = normalize_loaf_id(loaf_raw)
            lkey = pack_loaf_group_key(pk, lf, bakery_id=bk)
            loaf_keys.add(lkey.lower())
            if slice_raw:
                sl = normalize_slice_id(slice_raw)
                if bk:
                    spec_keys.add(format_physical_bag_id(bk, pk, lf, sl).lower())
                stem = _canonical_slice_ageing_stem(sl)
                ageing_keys.add(f"ageing:{lkey}/{stem}".lower())
        except SpecimenIdentityError:
            pass

    # Always index non-KV raw specimen strings case-insensitively (covers legacy IDs like B20261229-...)
    for cand in raw_candidates:
        if cand and "=" not in cand:
            spec_keys.add(cand.lower())
    if bag_str:
        spec_keys.add(bag_str.strip().lower())

    # Explicit loaf_group_key field (or composite slash loaf_id)
    for lk_field in ("loaf_group_key",):
        lk_val = str(m.get(lk_field) or hierarchy.get(lk_field) or "").strip().lower()
        if lk_val.startswith("loaf:"):
            lk_val = lk_val[len("loaf:"):]
        if lk_val:
            loaf_keys.add(lk_val)
    if loaf_raw and "/" in loaf_raw:
        lk_slash = loaf_raw.strip().lower()
        if lk_slash.startswith("loaf:"):
            lk_slash = lk_slash[len("loaf:"):]
        if lk_slash:
            loaf_keys.add(lk_slash)

    # Explicit ageing-group identifiers
    for ak_val in (
        kv.get("ageing_group"),
        kv.get("ageing_group_id"),
        m.get("ageing_group_key"),
        m.get("ageing_group_id"),
        m.get("matched_ageing_group"),
        m.get("ageing_experiment_id"),
        hierarchy.get("ageing_group_key"),
        hierarchy.get("ageing_group_id"),
    ):
        s_ak = str(ak_val or "").strip().lower()
        if not s_ak:
            continue
        if not s_ak.startswith("ageing:"):
            s_ak = f"ageing:{s_ak}"
        ageing_keys.add(s_ak)

    return spec_keys, loaf_keys, ageing_keys


def _canonical_specimen_id_lower(raw_specimen: str) -> str:
    """Return a single canonical lowercase specimen ID using the shared bag/specimen normalizer."""
    s = str(raw_specimen or "").strip()
    if not s:
        return ""
    spec_keys, _, _ = _normalize_specimen_and_group_keys(s)
    if not spec_keys:
        return s.lower()
    # Prefer canonical 4-part bag ID when present (shortest normalized form without KV/slash wrapper)
    bag_like = [k for k in spec_keys if k.count("-") == 3 and "/" not in k and "=" not in k]
    if bag_like:
        return sorted(bag_like)[0]
    return sorted(spec_keys)[0]


def _extract_archive_scope(source_archive: str, npz_rel_path: str = "") -> str:
    """Normalize archive/shift container scope so distinct shift archives or subdirs never collide."""
    arch = str(source_archive or "").strip().replace("\\", "/").rstrip("/")
    rel = str(npz_rel_path or "").strip().replace("\\", "/").lstrip("/")
    if not arch:
        return ""
    if rel:
        parent_dir = posixpath.dirname(rel)
        if parent_dir in ("", ".", "episodes"):
            subdir = ""
        elif parent_dir.endswith("/episodes"):
            subdir = parent_dir[:-len("/episodes")]
        else:
            subdir = parent_dir
        if subdir:
            return f"{arch}::{subdir}".lower()
    return arch.lower()


def _extract_session_or_shift_id(
    meta: Optional[Mapping[str, Any]] = None,
    shift_meta: Optional[Mapping[str, Any]] = None,
    manifest_meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Extract normalized session_id or shift_id for episode scoping."""
    m = meta if isinstance(meta, Mapping) else {}
    sm = shift_meta if isinstance(shift_meta, Mapping) else {}
    mm = manifest_meta if isinstance(manifest_meta, Mapping) else {}
    for candidate in (
        m.get("session_id"),
        m.get("shift_id"),
        sm.get("shift_id"),
        sm.get("session_id"),
        mm.get("shift_id"),
        mm.get("session_id"),
    ):
        s = str(candidate or "").strip()
        if s:
            return s.lower()
    return ""


def _episode_scope_keys(
    *,
    source_archive: str = "",
    npz_rel_path: str = "",
    session_id: str = "",
    shift_id: str = "",
) -> Tuple[str, ...]:
    """Return all normalized scope keys (archive, shift, session) for an episode."""
    scopes: List[str] = []
    arch_scope = _extract_archive_scope(source_archive, npz_rel_path)
    shid = str(shift_id or "").strip().lower()
    sess = str(session_id or "").strip().lower()
    if arch_scope:
        scopes.append(f"archive:{arch_scope}")
    if shid:
        scopes.append(f"shift:{shid}")
    if sess:
        scopes.append(f"session:{sess}")
    return tuple(dict.fromkeys(scopes))


def _canonical_scoped_episode_id(
    *,
    episode_id: str,
    source_archive: str = "",
    npz_rel_path: str = "",
    session_id: str = "",
    shift_id: str = "",
) -> Optional[Tuple[str, str]]:
    """Return the scoped ``(source_archive_or_session_id, episode_id)`` identity tuple.

    Combines archive scope and shift/session scope when both are present so:
      - Within-archive re-ingestion of the exact same shift matches identically.
      - Distinct shifts (different archive, subdir, or session) reusing sequential
        ``ep_0001`` / ``ep_9001`` NEVER collide.
    Returns ``None`` when neither archive nor session/shift scope is present (bare ID).
    """
    eid = str(episode_id or "").strip().lower()
    if not eid:
        return None
    arch_scope = _extract_archive_scope(source_archive, npz_rel_path)
    sess_scope = str(shift_id or session_id or "").strip().lower()
    if arch_scope and sess_scope:
        scope = f"{arch_scope}|session:{sess_scope}"
    elif arch_scope:
        scope = arch_scope
    elif sess_scope:
        scope = f"session:{sess_scope}"
    else:
        return None
    return (scope, eid)


@dataclass(frozen=True)
class HistoricalSplitIndex:
    """Immutable lookup index of historical f5e872b4 hashes, scoped episode IDs, specimen IDs,
    loaf IDs, and ageing-group IDs."""

    source_path: Optional[str]
    file_sha256: Optional[str]
    matches_canonical_sha256: Optional[bool]
    matches_expected_counts: Optional[bool] = None
    hash_to_bucket: Dict[str, str] = field(default_factory=dict)
    episode_id_to_bucket: Dict[str, str] = field(default_factory=dict)
    scoped_episode_id_to_bucket: Dict[Tuple[str, str], str] = field(default_factory=dict)
    specimen_id_to_bucket: Dict[str, str] = field(default_factory=dict)
    loaf_id_to_bucket: Dict[str, str] = field(default_factory=dict)
    ageing_group_to_bucket: Dict[str, str] = field(default_factory=dict)
    bucket_counts: Dict[str, int] = field(default_factory=dict)

    def lookup(
        self,
        *,
        raw_tactile_sha256: str = "",
        active_contact_tactile_sha256: str = "",
        episode_id: str = "",
        source_archive: str = "",
        npz_rel_path: str = "",
        session_id: str = "",
        shift_id: str = "",
        episode_scope: str = "",
        scope_keys: Sequence[str] = (),
        physical_specimen_id: str = "",
        loaf_group_key: str = "",
        ageing_group_key: str = "",
    ) -> Optional[Tuple[str, str]]:
        """Return ``(bucket_name, match_kind)`` if any identifier collides with historical data.

        NEVER treats a bare ``episode_id`` match alone as a historical collision — recorders
        generate sequential ``ep_0001``..``ep_N`` per shift. Matches on:
          - ``raw_tactile_sha256`` / ``active_contact_tactile_sha256``
          - Exact scoped ``(source_archive_or_session_id, episode_id)`` tuple
          - Normalized ``physical_specimen_id`` / ``loaf_group_key`` / ``ageing_group_key``
        """
        rsha = str(raw_tactile_sha256 or "").strip().lower()
        if rsha and rsha in self.hash_to_bucket:
            return self.hash_to_bucket[rsha], "raw_tactile_sha256"
        asha = str(active_contact_tactile_sha256 or "").strip().lower()
        if asha and asha in self.hash_to_bucket:
            return self.hash_to_bucket[asha], "active_contact_tactile_sha256"

        eid = str(episode_id or "").strip().lower()
        if eid and self.scoped_episode_id_to_bucket:
            cand_scopes: List[str] = []
            if episode_scope:
                cand_scopes.append(str(episode_scope).strip().lower())
            canon_tuple = _canonical_scoped_episode_id(
                episode_id=eid,
                source_archive=source_archive,
                npz_rel_path=npz_rel_path,
                session_id=session_id,
                shift_id=shift_id,
            )
            if canon_tuple is not None:
                cand_scopes.append(canon_tuple[0])
            cand_scopes.extend(
                _episode_scope_keys(
                    source_archive=source_archive,
                    npz_rel_path=npz_rel_path,
                    session_id=session_id,
                    shift_id=shift_id,
                )
            )
            for sk in scope_keys:
                s_sk = str(sk or "").strip().lower()
                if s_sk:
                    cand_scopes.append(s_sk)
            for sc in dict.fromkeys(s for s in cand_scopes if s):
                hit = self.scoped_episode_id_to_bucket.get((sc, eid))
                if hit is not None:
                    return hit, "scoped_episode_id"

        if physical_specimen_id:
            spec_keys, loaf_keys, age_keys = _normalize_specimen_and_group_keys(physical_specimen_id)
            for sk in sorted(spec_keys):
                if sk in self.specimen_id_to_bucket:
                    return self.specimen_id_to_bucket[sk], "physical_specimen_id"
            for lk in sorted(loaf_keys):
                if lk in self.loaf_id_to_bucket:
                    return self.loaf_id_to_bucket[lk], "loaf_group_key"
            for ak in sorted(age_keys):
                if ak in self.ageing_group_to_bucket:
                    return self.ageing_group_to_bucket[ak], "ageing_group_key"

        lkey = str(loaf_group_key or "").strip().lower()
        if lkey.startswith("loaf:"):
            lkey = lkey[len("loaf:"):]
        if lkey and lkey in self.loaf_id_to_bucket:
            return self.loaf_id_to_bucket[lkey], "loaf_group_key"

        akey = str(ageing_group_key or "").strip().lower()
        if akey and not akey.startswith("ageing:"):
            akey = f"ageing:{akey}"
        if akey and akey in self.ageing_group_to_bucket:
            return self.ageing_group_to_bucket[akey], "ageing_group_key"
        return None


def _normalize_hist_bucket_name(raw_name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(raw_name or "").strip().lower()).strip("_")
    if s in (
        "3f_quarantine",
        "three_finger_quarantine",
        "quarantine_3f",
        "quarantined_3f_hardware_confound",
    ):
        return "three_finger_quarantine"
    if s in (
        "dec28_quarantine",
        "quarantine_dec28",
        "dec28",
        "quarantined_dec28_disputed",
    ):
        return "dec28_quarantine"
    if s in (
        "embargo",
        "embargo_buffer",
        "embargo_buffer_excluded",
    ):
        return "embargo"
    if s in ("untouched_final_holdout", "final_holdout", "locked_final_holdout", "holdout"):
        return "untouched_final_holdout"
    if s in ("independent_val", "val", "validation", "dev_val"):
        return "independent_val"
    if s == "train":
        return "train"
    return s or "reserved"


def _ingest_historical_entries(
    bucket: str,
    obj: Any,
    hash_map: Dict[str, str],
    ep_map: Dict[str, str],
    scoped_ep_map: Dict[Tuple[str, str], str],
    spec_map: Dict[str, str],
    loaf_map: Dict[str, str],
    ageing_map: Dict[str, str],
) -> int:
    """Recursively index hashes, scoped episode_ids, normalized specimen/loaf/ageing IDs from historical split JSON."""
    count = 0
    bname = _normalize_hist_bucket_name(bucket)

    def _put(target: Dict[str, str], key: str) -> None:
        if not key:
            return
        # Protected buckets always take precedence over 'train' if ever duplicated
        prev = target.get(key)
        if prev is None or prev == "train":
            target[key] = bname

    def _put_scoped(key: Tuple[str, str]) -> None:
        if not key[0] or not key[1]:
            return
        prev = scoped_ep_map.get(key)
        if prev is None or prev == "train":
            scoped_ep_map[key] = bname

    def _record_hash(val: Any) -> None:
        s = str(val or "").strip().lower()
        if _SHA256_RE.match(s):
            _put(hash_map, s)

    def _record_ep(val: Any) -> None:
        s = str(val or "").strip().lower()
        if s:
            _put(ep_map, s)

    def _record_scoped_ep(val: Any, item: Mapping[str, Any]) -> None:
        ep_low = str(val or "").strip().lower()
        if not ep_low:
            return
        item_arch = str(
            item.get("source_archive")
            or item.get("archive")
            or item.get("shift_zip")
            or ""
        ).strip()
        item_npz = str(item.get("npz_file") or item.get("npz_rel_path") or "").strip()
        item_sess = str(item.get("session_id") or "").strip()
        item_shift = str(item.get("shift_id") or "").strip()
        item_scope_raw = str(item.get("episode_scope") or "").strip().lower()
        if item_scope_raw:
            _put_scoped((item_scope_raw, ep_low))
        canon_sc = _canonical_scoped_episode_id(
            episode_id=ep_low,
            source_archive=item_arch,
            npz_rel_path=item_npz,
            session_id=item_sess,
            shift_id=item_shift,
        )
        if canon_sc is not None:
            _put_scoped(canon_sc)
        for sk in _episode_scope_keys(
            source_archive=item_arch,
            npz_rel_path=item_npz,
            session_id=item_sess,
            shift_id=item_shift,
        ):
            _put_scoped((sk, ep_low))

    def _record_spec_and_groups(raw_val: Any = "", *, meta: Optional[Mapping[str, Any]] = None) -> None:
        spec_keys, loaf_keys, age_keys = _normalize_specimen_and_group_keys(
            str(raw_val or "").strip(),
            meta=meta,
        )
        for sk in spec_keys:
            _put(spec_map, sk)
        for lk in loaf_keys:
            _put(loaf_map, lk)
        for ak in age_keys:
            _put(ageing_map, ak)

    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                s = item.strip()
                if _SHA256_RE.match(s.lower()):
                    _record_hash(s)
                elif s:
                    _record_ep(s)
                    # Also index as specimen/loaf/ageing if string looks like a specimen/bag ID
                    if "=" in s or s.count("-") == 3 or s.count("/") == 4:
                        _record_spec_and_groups(s)
                count += 1
            elif isinstance(item, Mapping):
                for hk in (
                    "raw_tactile_sha256",
                    "content_sha256",
                    "active_contact_tactile_sha256",
                    "tactile_sha256",
                    "sha256",
                    "hash",
                ):
                    if item.get(hk):
                        _record_hash(item.get(hk))
                for ek in ("episode_id", "original_recording_id"):
                    if item.get(ek):
                        _record_ep(item.get(ek))
                        _record_scoped_ep(item.get(ek), item)
                _record_spec_and_groups("", meta=item)
                count += 1
    elif isinstance(obj, Mapping):
        for key in ("hashes", "raw_tactile_sha256s", "sha256s", "content_hashes"):
            if isinstance(obj.get(key), list):
                for h in obj[key]:
                    _record_hash(h)
                    count += 1
        for key in ("episode_ids",):
            if isinstance(obj.get(key), list):
                for e in obj[key]:
                    _record_ep(e)
                    count += 1
        for key in ("specimen_ids", "physical_specimen_ids"):
            if isinstance(obj.get(key), list):
                for sp in obj[key]:
                    _record_spec_and_groups(sp)
                    count += 1
        for key in ("loaf_ids", "loaf_group_keys"):
            if isinstance(obj.get(key), list):
                for lf in obj[key]:
                    s_lf = str(lf or "").strip().lower()
                    if s_lf.startswith("loaf:"):
                        s_lf = s_lf[len("loaf:"):]
                    if s_lf:
                        _put(loaf_map, s_lf)
        for key in ("ageing_group_ids", "ageing_group_keys"):
            if isinstance(obj.get(key), list):
                for ag in obj[key]:
                    s_ag = str(ag or "").strip().lower()
                    if s_ag and not s_ag.startswith("ageing:"):
                        s_ag = f"ageing:{s_ag}"
                    if s_ag:
                        _put(ageing_map, s_ag)
        for key in ("episodes", "items", "records"):
            if isinstance(obj.get(key), list):
                count += _ingest_historical_entries(
                    bname, obj[key], hash_map, ep_map, scoped_ep_map, spec_map, loaf_map, ageing_map
                )
        # Map of episode_id -> sha256 or dict
        if count == 0:
            for k, v in obj.items():
                if isinstance(v, str) and _SHA256_RE.match(v.strip().lower()):
                    _record_ep(k)
                    _record_hash(v)
                    count += 1
                elif isinstance(v, Mapping):
                    _record_ep(k)
                    v_item = v if "episode_id" in v else {**v, "episode_id": k}
                    count += _ingest_historical_entries(
                        bname, [v_item], hash_map, ep_map, scoped_ep_map, spec_map, loaf_map, ageing_map
                    )
    return count


def load_historical_split_index(
    historical_splits_path: Optional[Union[Path, str]],
    *,
    require_canonical: bool = False,
) -> HistoricalSplitIndex:
    """Load an immutable index of historical f5e872b4 split partitions for fail-closed exclusion.

    NEVER trusts any self-declared ``split_sha256`` field inside the JSON; always computes
    the real SHA-256 of the file bytes on disk. When ``require_canonical=True`` (always true
    for production runs), fails closed unless the actual file SHA-256 matches
    ``HISTORICAL_SPLIT_SHA256`` AND the loaded bucket counts match
    ``HISTORICAL_EXPECTED_COUNTS`` (890/475/440/70/228/136).
    """
    if historical_splits_path is None or not str(historical_splits_path).strip():
        if require_canonical:
            raise HistoricalLockError(
                "Production admission (is_staging=False) requires historical_splits pointing to the "
                f"canonical f5e872b4 historical splits JSON (expected SHA-256 {HISTORICAL_SPLIT_SHA256})."
            )
        return HistoricalSplitIndex(
            source_path=None,
            file_sha256=None,
            matches_canonical_sha256=None,
            matches_expected_counts=None,
        )

    path = Path(historical_splits_path)
    if not path.exists() or not path.is_file():
        raise HistoricalLockError(f"Historical splits file not found: {path}")

    try:
        file_sha = _sha256_file(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HistoricalLockError(f"Failed to load historical splits JSON {path}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise HistoricalLockError(f"Historical splits JSON must be an object: {path}")

    hash_map: Dict[str, str] = {}
    ep_map: Dict[str, str] = {}
    scoped_ep_map: Dict[Tuple[str, str], str] = {}
    spec_map: Dict[str, str] = {}
    loaf_map: Dict[str, str] = {}
    ageing_map: Dict[str, str] = {}
    bucket_counts: Dict[str, int] = {}

    nested_containers: List[Mapping[str, Any]] = []
    for nested_key in ("splits", "partitions", "buckets"):
        if isinstance(raw.get(nested_key), Mapping):
            nested_containers.append(raw[nested_key])

    containers: List[Mapping[str, Any]] = nested_containers if nested_containers else [raw]

    metadata_keys = {
        "schema",
        "version",
        "manifest_name",
        "hf_revision",
        "revision",
        "dataset_revision",
        "split_sha256",
        "created_at_utc",
        "generated_at_utc",
        "counts",
        "summary",
        "summary_counts",
        "policy",
        "disjointness_verification",
        "per_class_isolation",
        "included_classes",
        "excluded_single_batch_classes",
        "splits",
        "partitions",
        "buckets",
        "notes",
    }
    for container in containers:
        for k, v in container.items():
            if str(k) in metadata_keys:
                continue
            if isinstance(v, (list, Mapping)):
                n = _ingest_historical_entries(
                    str(k), v, hash_map, ep_map, scoped_ep_map, spec_map, loaf_map, ageing_map
                )
                if n > 0:
                    bname = _normalize_hist_bucket_name(str(k))
                    bucket_counts[bname] = bucket_counts.get(bname, 0) + n

    # Also support flat list of episode objects with a `split` / `partition` field
    if not nested_containers and isinstance(raw.get("episodes"), list):
        for item in raw["episodes"]:
            if isinstance(item, Mapping):
                b = str(item.get("split") or item.get("partition") or item.get("bucket") or "reserved")
                n = _ingest_historical_entries(
                    b, [item], hash_map, ep_map, scoped_ep_map, spec_map, loaf_map, ageing_map
                )
                if n > 0:
                    bname = _normalize_hist_bucket_name(b)
                    bucket_counts[bname] = bucket_counts.get(bname, 0) + n

    # NEVER trust any self-declared `split_sha256` field inside the JSON!
    matches_canonical = file_sha == HISTORICAL_SPLIT_SHA256
    matches_counts = bucket_counts == HISTORICAL_EXPECTED_COUNTS

    if require_canonical:
        if not matches_canonical:
            raise HistoricalLockError(
                f"Historical splits file SHA-256 mismatch for {path}: "
                f"actual file SHA-256={file_sha!r}, expected={HISTORICAL_SPLIT_SHA256!r} "
                "(self-declared split_sha256 inside JSON is never trusted)."
            )
        if not matches_counts:
            raise HistoricalLockError(
                f"Historical splits bucket counts mismatch for {path}: "
                f"loaded={dict(sorted(bucket_counts.items()))}, "
                f"expected={dict(sorted(HISTORICAL_EXPECTED_COUNTS.items()))}."
            )

    return HistoricalSplitIndex(
        source_path=str(path),
        file_sha256=file_sha,
        matches_canonical_sha256=matches_canonical,
        matches_expected_counts=matches_counts,
        hash_to_bucket=hash_map,
        episode_id_to_bucket=ep_map,
        scoped_episode_id_to_bucket=scoped_ep_map,
        specimen_id_to_bucket=spec_map,
        loaf_id_to_bucket=loaf_map,
        ageing_group_to_bucket=ageing_map,
        bucket_counts=bucket_counts,
    )


def _historical_reason_code(bucket: str, match_kind: str) -> str:
    b = _normalize_hist_bucket_name(bucket)
    if b in ("untouched_final_holdout",):
        return f"historical_holdout_excluded:{b}:{match_kind}"
    if b in ("independent_val",):
        return f"historical_val_excluded:{b}:{match_kind}"
    if b == "train":
        return f"historical_train_excluded:{b}:{match_kind}"
    if b in _HISTORICAL_PROTECTED_BUCKETS or "quarantine" in b or "embargo" in b or "reserved" in b:
        return f"historical_quarantine_excluded:{b}:{match_kind}"
    return f"historical_reserved_excluded:{b}:{match_kind}"


# ---------------------------------------------------------------------------
# 2. Specimen Identity & Anti-Leakage Group Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedSpecimenIdentity:
    """Normalized physical identity and anti-leakage hierarchy keys for one episode."""

    recording_domain: str  # "bread" | "negative_object"
    physical_specimen_id: str
    bakery_id: str
    production_batch_id: str
    pack_id: str
    loaf_id: str
    slice_id: str
    age_hours: Optional[float]
    pinch_index: int
    loaf_group_key: str
    batch_group_key: str
    bakery_group_key: str
    ageing_group_key: str
    lineage_keys: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recording_domain": self.recording_domain,
            "physical_specimen_id": self.physical_specimen_id,
            "bakery_id": self.bakery_id,
            "production_batch_id": self.production_batch_id,
            "pack_id": self.pack_id,
            "loaf_id": self.loaf_id,
            "slice_id": self.slice_id,
            "age_hours": self.age_hours,
            "pinch_index": self.pinch_index,
            "loaf_group_key": self.loaf_group_key,
            "batch_group_key": self.batch_group_key,
            "bakery_group_key": self.bakery_group_key,
            "ageing_group_key": self.ageing_group_key,
            "lineage_keys": list(self.lineage_keys),
        }


@dataclass(frozen=True)
class LineageRefs:
    """Normalized derivative & parent lineage pointers extracted from episode metadata."""

    parent_episode_ids: Tuple[str, ...] = ()
    explicit_derived_from_ids: Tuple[str, ...] = ()
    parent_scope_keys: Tuple[str, ...] = ()
    source_raw_hashes: Tuple[str, ...] = ()
    source_active_hashes: Tuple[str, ...] = ()
    source_specimen_ids: Tuple[str, ...] = ()

    @property
    def has_any(self) -> bool:
        return bool(
            self.parent_episode_ids
            or self.explicit_derived_from_ids
            or self.source_raw_hashes
            or self.source_active_hashes
            or self.source_specimen_ids
        )


def _extract_lineage_refs(
    meta: Mapping[str, Any],
    *,
    own_episode_id: str,
    own_raw_sha: str = "",
    own_active_sha: str = "",
    own_specimen_id: str = "",
) -> LineageRefs:
    """Extract all parent/derivative lineage references from top-level metadata and provenance block."""
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}
    sources: Tuple[Mapping[str, Any], ...] = (meta, prov)

    own_ep_l = str(own_episode_id or "").strip().lower()
    own_raw_l = str(own_raw_sha or "").strip().lower()
    own_act_l = str(own_active_sha or "").strip().lower()
    own_spec_l = _canonical_specimen_id_lower(own_specimen_id) if own_specimen_id else ""

    parent_eps: List[str] = []
    explicit_derived: List[str] = []
    parent_scopes: List[str] = []
    src_raws: List[str] = []
    src_acts: List[str] = []
    src_specs: List[str] = []

    for src in sources:
        for k in ("parent_episode_id", "derived_from_episode_id", "source_episode_id"):
            v = str(src.get(k) or "").strip()
            if v and v.lower() != own_ep_l:
                parent_eps.append(v)
                if k == "derived_from_episode_id":
                    explicit_derived.append(v)
        for k in ("parent_source_archive", "source_archive_id", "derived_from_source_archive"):
            v = str(src.get(k) or "").strip()
            if v:
                arch_sc = _extract_archive_scope(v)
                if arch_sc:
                    parent_scopes.append(f"archive:{arch_sc}")
        for k in ("parent_shift_id", "source_shift_id", "derived_from_shift_id"):
            v = str(src.get(k) or "").strip().lower()
            if v:
                parent_scopes.append(f"shift:{v}")
        for k in ("parent_session_id", "source_session_id", "derived_from_session_id"):
            v = str(src.get(k) or "").strip().lower()
            if v:
                parent_scopes.append(f"session:{v}")
        for k in ("source_raw_tactile_sha256", "parent_raw_tactile_sha256", "derived_from_raw_tactile_sha256"):
            v = str(src.get(k) or "").strip().lower()
            if v and v != own_raw_l:
                src_raws.append(v)
        for k in (
            "source_active_contact_tactile_sha256",
            "parent_active_contact_tactile_sha256",
            "derived_from_active_contact_tactile_sha256",
        ):
            v = str(src.get(k) or "").strip().lower()
            if v and v != own_act_l:
                src_acts.append(v)
        for k in ("source_specimen_id", "parent_specimen_id", "derived_from_specimen_id"):
            v = str(src.get(k) or "").strip()
            if not v:
                continue
            norm_v = _canonical_specimen_id_lower(v)
            if norm_v and norm_v != own_spec_l:
                src_specs.append(norm_v)

    return LineageRefs(
        parent_episode_ids=tuple(dict.fromkeys(parent_eps)),
        explicit_derived_from_ids=tuple(dict.fromkeys(explicit_derived)),
        parent_scope_keys=tuple(dict.fromkeys(parent_scopes)),
        source_raw_hashes=tuple(dict.fromkeys(src_raws)),
        source_active_hashes=tuple(dict.fromkeys(src_acts)),
        source_specimen_ids=tuple(dict.fromkeys(src_specs)),
    )


def extract_specimen_identity(
    meta: Mapping[str, Any],
    *,
    recording_domain: str,
    episode_id: str,
) -> ParsedSpecimenIdentity:
    """Extract canonical physical specimen ID and every anti-leakage grouping dimension.

    Supports:
      - QR key-value specimen strings: ``BAG=BK1-BKG02-L01-P01F|AGE_H=0`` (with or without ``BATCH=``)
      - 4-part canonical bag IDs: ``BK1-BKG02-L01-P01F`` / ``toko01-BKG01-L01-P01``
      - 5-part canonical slash UIDs: ``bk1/B01/bk1-BKG02-L01-P01/H000/T01``
      - Explicit structured metadata fields (``bakery_id``, ``production_batch_id``,
        ``batch_id``, ``pack_id``, ``loaf_id``, ``slice_id``, ``ageing_group_id``,
        ``matched_ageing_group``, ``storage_duration_hours`` / ``age_hours``,
        ``pinch_index`` / ``touch_index``)
      - Negative-object controls (``NEG-...``) in a strictly isolated namespace.
    """
    hierarchy = meta.get("specimen_hierarchy") if isinstance(meta.get("specimen_hierarchy"), Mapping) else {}
    lineage: List[str] = []
    for lk in (
        "source_specimen_id",
        "parent_episode_id",
        "source_episode_id",
        "source_raw_tactile_sha256",
        "derived_from_episode_id",
    ):
        lv = str(meta.get(lk) or "").strip()
        if lv and lv != episode_id:
            lineage.append(f"{lk}:{lv}")
    prov_block = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}
    pspec = str(prov_block.get("source_specimen_id") or "").strip()
    if pspec:
        lineage.append(f"source_specimen_id:{pspec}")

    if recording_domain == "negative_object":
        raw_neg_id = str(
            meta.get("negative_specimen_id")
            or meta.get("negative_recording_id")
            or meta.get("physical_specimen_id")
            or meta.get("specimen_id")
            or meta.get("sample_id")
            or ""
        ).strip()
        surface = str(meta.get("surface") or "").strip().lower()
        if not surface:
            lbl = str(meta.get("negative_label") or meta.get("ground_truth_label") or meta.get("object_label") or "")
            if is_negative_label(lbl):
                surface = lbl.split("|", 1)[1].strip().lower()
        surface = surface or "unknown"
        # Group repeated pinches of the same negative object specimen together
        base_neg = re.sub(r"[-_](?:p|pinch|t|touch)\d+$", "", raw_neg_id, flags=re.IGNORECASE).strip()
        if not base_neg:
            sess = str(meta.get("session_id") or "sess").strip()
            base_neg = f"NEG-{surface}-{sess}"
        try:
            pinch_idx = max(1, int(meta.get("pinch_index") or meta.get("touch_index") or 1))
        except (TypeError, ValueError):
            pinch_idx = 1
        sess_id = str(meta.get("session_id") or "neg_session").strip()
        neg_group = f"neg_specimen:{base_neg}"
        return ParsedSpecimenIdentity(
            recording_domain="negative_object",
            physical_specimen_id=base_neg,
            bakery_id="negative_control",
            production_batch_id=str(meta.get("batch_id") or sess_id),
            pack_id=surface,
            loaf_id=base_neg,
            slice_id=base_neg,
            age_hours=0.0,
            pinch_index=pinch_idx,
            loaf_group_key=neg_group,
            batch_group_key=neg_group,
            bakery_group_key=neg_group,
            ageing_group_key="",
            lineage_keys=tuple(dict.fromkeys(lineage)),
        )

    # Bread specimen parsing
    raw_candidates = [
        str(meta.get("physical_specimen_id") or "").strip(),
        str(meta.get("specimen_id") or "").strip(),
        str(meta.get("sample_id") or "").strip(),
        str(hierarchy.get("physical_specimen_id") or "").strip(),
        str(meta.get("qr_code") or "").strip(),
    ]
    kv: Dict[str, str] = {}
    bag_str = ""
    for cand in raw_candidates:
        if not cand:
            continue
        if "=" in cand:
            kv.update(_parse_kv_bag_string(cand))
            if kv.get("bag") or kv.get("physical_specimen_id"):
                bag_str = kv.get("bag") or kv.get("physical_specimen_id") or ""
                break
        elif cand.count("/") == 4:
            parts = cand.split("/")
            bag_str = parts[2]
            kv.setdefault("bakery", parts[0])
            kv.setdefault("batch", parts[1])
            break
        elif cand.count("-") == 3 and not is_negative_recording_id(cand):
            bag_str = cand
            break

    bakery_raw = (
        kv.get("bakery")
        or kv.get("bakery_id")
        or kv.get("toko")
        or str(meta.get("bakery_id") or hierarchy.get("bakery_id") or "").strip()
    )
    pack_raw = (
        kv.get("pack")
        or kv.get("pack_id")
        or kv.get("bungkus")
        or str(meta.get("pack_id") or hierarchy.get("pack_id") or "").strip()
    )
    loaf_raw = (
        kv.get("loaf")
        or kv.get("loaf_id")
        or str(meta.get("loaf_id") or hierarchy.get("loaf_id") or "").strip()
    )
    slice_raw = (
        kv.get("slice")
        or kv.get("slice_id")
        or kv.get("potong")
        or str(meta.get("slice_id") or hierarchy.get("slice_id") or "").strip()
    )
    batch_raw = (
        kv.get("production_batch_id")
        or kv.get("batch")
        or kv.get("batch_id")
        or str(meta.get("production_batch_id") or meta.get("batch_id") or hierarchy.get("production_batch_id") or "").strip()
    )
    age_unknown_flag = (
        str(meta.get("storage_age_status") or "").strip().lower() == "unknown"
        or meta.get("storage_age_known") is False
        or str(hierarchy.get("storage_age_status") or "").strip().lower() == "unknown"
        or hierarchy.get("storage_age_known") is False
    )
    age_raw: Any = None
    if not age_unknown_flag:
        age_raw = kv.get("storage_duration_hours")
        if age_raw is None:
            age_raw = kv.get("age_h")
        if age_raw is None:
            age_raw = kv.get("age_hours")
        if age_raw is None:
            age_raw = meta.get("storage_duration_hours")
        if age_raw is None:
            age_raw = meta.get("age_hours")
        if age_raw is None:
            age_raw = hierarchy.get("storage_duration_hours", hierarchy.get("age_hours"))
    pinch_raw = (
        kv.get("pinch_index")
        or kv.get("pinch")
        or kv.get("touch")
        or kv.get("touch_index")
        or meta.get("pinch_index")
        or meta.get("touch_index")
        or hierarchy.get("pinch_index")
        or 1
    )

    if bag_str and bag_str.count("-") == 3:
        p_bk, p_pk, p_lf, p_sl = parse_physical_bag_id(bag_str)
        bakery_id = normalize_bakery_id(bakery_raw) if bakery_raw else p_bk
        pack_id = normalize_pack_id(pack_raw) if pack_raw else p_pk
        loaf_id = normalize_loaf_id(loaf_raw) if loaf_raw else p_lf
        slice_id = normalize_slice_id(slice_raw) if slice_raw else p_sl
        phys_id = format_physical_bag_id(bakery_id, pack_id, loaf_id, slice_id)
    else:
        raw_fallback = next((c for c in raw_candidates if c and "=" not in c), "")
        if not raw_fallback:
            raise SpecimenIdentityError(f"Episode {episode_id!r} missing physical_specimen_id.")
        bakery_id = normalize_bakery_id(bakery_raw) if bakery_raw else "bakery_unknown"
        pack_id = normalize_pack_id(pack_raw) if pack_raw else "PKG00"
        slice_id = re.sub(r"[^A-Za-z0-9._]+", "_", raw_fallback).strip("_")[:64] or "P00"
        if loaf_raw:
            loaf_id = normalize_loaf_id(loaf_raw)
        else:
            # Keep distinct legacy specimens (e.g. BATCH-S0001 vs BATCH-S0002) in separate
            # atomic loaf groups while keeping aged re-pinches of the same specimen stem bound.
            loaf_id = _canonical_slice_ageing_stem(slice_id) or "L00"
        phys_id = raw_fallback

    production_batch_id = (
        normalize_batch_id(batch_raw)
        if batch_raw
        else normalize_batch_id(f"{bakery_id}_default_batch")
    )
    age_hours: Optional[float] = None if age_raw is None else normalize_age_hours(age_raw)
    try:
        pinch_index = max(1, int(pinch_raw))
    except (TypeError, ValueError):
        pinch_index = 1

    loaf_key = pack_loaf_group_key(pack_id, loaf_id, bakery_id=bakery_id)
    batch_key = f"{bakery_id}/{production_batch_id}"
    bakery_key = f"bakery:{bakery_id}"

    # Matched ageing experiment group: explicit field OR normalized bakery/pack/loaf/piece-stem
    explicit_ageing = str(
        kv.get("ageing_group")
        or kv.get("ageing_group_id")
        or meta.get("ageing_group_id")
        or meta.get("matched_ageing_group")
        or meta.get("ageing_experiment_id")
        or ""
    ).strip()
    if explicit_ageing:
        ageing_key = f"ageing:{explicit_ageing}"
    else:
        stem = _canonical_slice_ageing_stem(slice_id)
        ageing_key = f"ageing:{loaf_key}/{stem}"

    # Remove self-referential lineage entries
    clean_lineage = tuple(
        dict.fromkeys(
            lk for lk in lineage
            if lk != f"source_specimen_id:{phys_id}"
        )
    )

    return ParsedSpecimenIdentity(
        recording_domain="bread",
        physical_specimen_id=phys_id,
        bakery_id=bakery_id,
        production_batch_id=production_batch_id,
        pack_id=pack_id,
        loaf_id=loaf_id,
        slice_id=slice_id,
        age_hours=age_hours,
        pinch_index=pinch_index,
        loaf_group_key=loaf_key,
        batch_group_key=batch_key,
        bakery_group_key=bakery_key,
        ageing_group_key=ageing_key,
        lineage_keys=clean_lineage,
    )


# ---------------------------------------------------------------------------
# 3. Label Resolution & Per-Recording Ingestion QC
# ---------------------------------------------------------------------------


def _resolve_domain_and_label(meta: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Resolve ``(recording_domain, canonical_label, errors)`` fail-closed.

    Separates genuine 6-class bread (``croissant|verified_fresh``, etc.) from
    ``negative|<surface>`` negative-object controls and rejects predictions-as-ground-truth.
    """
    errors: List[str] = []

    # 1. Ground-truth source check (reject predictions-as-ground-truth!)
    raw_gt_sources = [
        meta.get("ground_truth_source"),
        meta.get("label_source"),
        meta.get("label_provenance"),
    ]
    non_empty_sources = [str(s).strip() for s in raw_gt_sources if s is not None and str(s).strip()]
    if not non_empty_sources:
        errors.append("missing_ground_truth_source")
    else:
        for src in non_empty_sources:
            low = src.lower()
            if low in FORBIDDEN_GT_SOURCES or low in FORBIDDEN_LABEL_SOURCES:
                errors.append(f"prediction_as_ground_truth_rejected:{low}")
                continue
            try:
                validated = validate_label_source(src, allow_unlabelled=True)
                if validated == "unlabelled":
                    errors.append("unlabelled_ground_truth_source")
            except GroundTruthViolationError:
                errors.append(f"prediction_as_ground_truth_rejected:{low}")

    # Also detect explicit model-prediction markers
    if bool(meta.get("label_from_model_prediction", False)) or bool(meta.get("is_pseudo_label", False)):
        errors.append("prediction_as_ground_truth_rejected:flag")

    # 2. Check negative-object domain first
    neg_flag = bool(meta.get("is_negative_control", False)) or (meta.get("is_bread") is False)
    neg_label_cand = str(
        meta.get("negative_label")
        or meta.get("ground_truth_label")
        or meta.get("object_label")
        or ""
    ).strip()
    if neg_flag or is_negative_label(neg_label_cand) or is_negative_recording_id(str(meta.get("negative_recording_id") or meta.get("physical_specimen_id") or "")):
        if not is_negative_label(neg_label_cand):
            errors.append(f"invalid_negative_label:{neg_label_cand or 'missing'}")
            return "negative_object", None, errors
        try:
            canon_neg = validate_negative_label(neg_label_cand)
        except Exception as exc:
            errors.append(f"invalid_negative_label:{exc}")
            return "negative_object", None, errors
        return "negative_object", canon_neg, errors

    # 3. Genuine 6-class bread domain
    prod_raw = meta.get("product_identity")
    fresh_raw = meta.get("freshness") or meta.get("verified_condition")
    gt_lbl_raw = str(meta.get("ground_truth_label") or meta.get("object_label") or "").strip()

    joint_label: Optional[str] = None
    if prod_raw and fresh_raw and not is_missing_label(prod_raw) and not is_missing_label(fresh_raw):
        p_slug = normalize_slug(str(prod_raw))
        f_slug = normalize_slug(str(fresh_raw))
        if f_slug == "fresh":
            f_slug = "verified_fresh"
        elif f_slug == "stale":
            f_slug = "verified_stale"
        cand = f"{p_slug}|{f_slug}"
        if cand in BREAD_CLASS_SET:
            joint_label = cand
        else:
            errors.append(f"invalid_bread_class:{cand}")
    elif "|" in gt_lbl_raw:
        left, right = gt_lbl_raw.split("|", 1)
        p_slug = normalize_slug(left)
        f_slug = normalize_slug(right)
        if f_slug == "fresh":
            f_slug = "verified_fresh"
        elif f_slug == "stale":
            f_slug = "verified_stale"
        cand = f"{p_slug}|{f_slug}"
        if cand in BREAD_CLASS_SET:
            joint_label = cand
        else:
            errors.append(f"invalid_bread_class:{cand}")
    elif gt_lbl_raw and not is_missing_label(gt_lbl_raw):
        errors.append(f"incomplete_or_invalid_bread_label:{gt_lbl_raw}")
    else:
        errors.append("missing_ground_truth_label")

    # Cross-check consistency if both joint ground_truth_label and orthogonal fields exist
    if joint_label is not None and "|" in gt_lbl_raw:
        left, right = gt_lbl_raw.split("|", 1)
        gt_norm = f"{normalize_slug(left)}|{normalize_slug(right)}"
        if gt_norm in BREAD_CLASS_SET and gt_norm != joint_label:
            errors.append(f"inconsistent_ground_truth_label:{gt_norm}!={joint_label}")

    if fresh_raw and not is_missing_label(fresh_raw):
        f_check = normalize_slug(str(fresh_raw))
        if f_check in ("fresh", "stale"):
            f_check = f"verified_{f_check}"
        if f_check not in FRESHNESS_LABELS:
            errors.append(f"invalid_freshness_label:{fresh_raw}")

    return "bread", joint_label, errors


def _validate_sensor_layout(
    meta: Mapping[str, Any],
    n_channels: int,
) -> Tuple[List[str], List[str]]:
    """Verify 4 named sensors (or explicit native 2F metadata). Returns ``(finger_names, errors)``."""
    errors: List[str] = []
    fnames_raw = meta.get("finger_names")
    if not isinstance(fnames_raw, list) or not fnames_raw:
        fcfg = meta.get("finger_configuration")
        if isinstance(fcfg, Mapping) and isinstance(fcfg.get("finger_names"), list):
            fnames_raw = fcfg.get("finger_names")
    if not isinstance(fnames_raw, list) or not fnames_raw:
        return [], ["missing_finger_names"]

    names = [str(n).strip() for n in fnames_raw]
    if any(not n for n in names):
        return names, ["empty_finger_name"]
    if len(set(names)) != len(names):
        return names, ["duplicate_finger_names"]
    if len(names) != int(n_channels):
        return names, [f"finger_channel_count_mismatch:{len(names)}!={n_channels}"]

    name_set = set(names)
    if len(names) == 4:
        if not any(name_set == set(layout) for layout in VERIFIED_FOUR_SENSOR_LAYOUTS):
            errors.append(f"unverified_four_sensor_layout:{','.join(names)}")
        return names, errors

    if len(names) == 2:
        gcfg = meta.get("glove_configuration") if isinstance(meta.get("glove_configuration"), Mapping) else {}
        explicit_native_2f = bool(
            meta.get("genuine_two_finger") is True
            or meta.get("native_two_finger") is True
            or gcfg.get("native_two_finger") is True
            or gcfg.get("genuine_two_finger") is True
        )
        if tuple(names) == _RECORDER_DEFAULT_2F and not explicit_native_2f:
            errors.append("recorder_default_2f_without_native_metadata")
        elif not explicit_native_2f:
            errors.append("two_sensor_missing_explicit_native_2f_metadata")
        elif not name_set.issubset(_VALID_NAMED_FINGERS):
            errors.append(f"invalid_2f_finger_names:{','.join(names)}")
        return names, errors

    errors.append(f"unsupported_sensor_count:{len(names)}")
    return names, errors


MAX_CALIBRATED_TARE_OFFSET_N: float = float(DEFAULT_UNLOADED_FORCE_THRESHOLD_N) + 0.01
MAX_CALIBRATED_SHEAR_TARE_OFFSET_N: float = 0.60
CALIBRATED_TARE_CONSISTENCY_TOL_N: float = 0.025
CALIBRATED_PRE_CONTACT_TARE_TOL_N: float = 0.25


def _extract_declared_tare_offsets(meta: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return non-empty declared per-finger tare_offset mapping if present in metadata."""
    cal_health = meta.get("calibration_and_sensor_health")
    if isinstance(cal_health, Mapping):
        tare_ch = cal_health.get("tare_offset")
        if isinstance(tare_ch, Mapping) and len(tare_ch) > 0:
            return tare_ch
    tare_top = meta.get("tare_offset")
    if isinstance(tare_top, Mapping) and len(tare_top) > 0:
        return tare_top
    return {}


def _parse_declared_finger_tare(entry: Any) -> Optional[Tuple[Optional[float], Optional[float], float]]:
    """Parse a declared per-finger tare offset as ``(ox, oy, oz)`` or ``(None, None, oz)``."""
    if isinstance(entry, bool):
        return None
    if isinstance(entry, (int, float)):
        vz = float(entry)
        return (None, None, vz) if math.isfinite(vz) else None
    if isinstance(entry, (list, tuple)) and len(entry) == 3:
        vals: List[float] = []
        for item in entry:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            fv = float(item)
            if not math.isfinite(fv):
                return None
            vals.append(fv)
        return (vals[0], vals[1], vals[2])
    return None


def _resolve_eval_wrench(
    raw_wrench: np.ndarray,
    meta: Mapping[str, Any],
    *,
    finger_names: Sequence[str] = (),
    pre_contact_frames: Optional[int] = None,
) -> Tuple[np.ndarray, bool, List[str]]:
    """Return ``(eval_wrench, used_calibrated, reason_codes)`` with physical tare verification.

    Prefers ``calibrated_wrench_n`` ONLY when it is physically consistent per finger with a
    constant ``SoftwareTare.apply(..., auto_track=False)`` transformation:
      - ``cal_fx[t] ≈ raw_fx[t] - ox``
      - ``cal_fy[t] ≈ raw_fy[t] - oy``
      - ``cal_fz[t] ≈ max(0.0, raw_fz[t] - oz)``
    where ``|oz| <= DEFAULT_UNLOADED_FORCE_THRESHOLD_N + 0.01`` (0.36 N; worker refuses Fz > 0.35 N),
    ``|ox|, |oy| <= MAX_CALIBRATED_SHEAR_TARE_OFFSET_N`` (0.60 N), residual constancy error is
    ``<= CALIBRATED_TARE_CONSISTENCY_TOL_N`` (0.025 N) across all frames (including clamped-at-zero
    frames), offsets match ``calibration_and_sensor_health.tare_offset`` (or top-level
    ``tare_offset``) whenever non-empty, and when ``pre_contact_frames > 0`` each axis offset
    agrees with ``median(raw[:n_pre, f, axis])`` within ``CALIBRATED_PRE_CONTACT_TARE_TOL_N``
    (0.25 N, matching ``SafeCalibrationManager.drift_threshold_n``).

    If ``calibrated_wrench_n`` is present but malformed or physically inconsistent with raw wrench,
    falls back to ``raw_wrench`` AND returns ``["calibrated_wrench_inconsistent"]`` so spoofed or
    corrupted calibration metadata is quarantined rather than silently masking raw faults.
    """
    raw_arr = np.asarray(raw_wrench, dtype=np.float64)
    cal_raw = meta.get("calibrated_wrench_n")
    if cal_raw is None:
        return raw_arr, False, []

    try:
        cal_arr = np.asarray(cal_raw, dtype=np.float64)
    except Exception:
        return raw_arr, False, ["calibrated_wrench_inconsistent"]

    if (
        cal_arr.ndim != 3
        or cal_arr.shape != raw_arr.shape
        or cal_arr.size == 0
        or not bool(np.all(np.isfinite(cal_arr)))
    ):
        return raw_arr, False, ["calibrated_wrench_inconsistent"]

    if not bool(np.all(np.isfinite(raw_arr))):
        return raw_arr, False, []

    eff_names: List[str] = [str(n).strip() for n in finger_names] if finger_names else []
    if not eff_names:
        fnames_raw = meta.get("finger_names")
        if not isinstance(fnames_raw, list) or not fnames_raw:
            fcfg = meta.get("finger_configuration")
            if isinstance(fcfg, Mapping) and isinstance(fcfg.get("finger_names"), list):
                fnames_raw = fcfg.get("finger_names")
        if isinstance(fnames_raw, list):
            eff_names = [str(n).strip() for n in fnames_raw]

    declared_tare = _extract_declared_tare_offsets(meta)
    max_fz_off = MAX_CALIBRATED_TARE_OFFSET_N
    max_shear_off = MAX_CALIBRATED_SHEAR_TARE_OFFSET_N
    tol = CALIBRATED_TARE_CONSISTENCY_TOL_N
    pre_tol = CALIBRATED_PRE_CONTACT_TARE_TOL_N
    n_f = int(raw_arr.shape[1])
    t_len = int(raw_arr.shape[0])
    eff_pre = (
        _extract_pre_contact_frames(meta)
        if pre_contact_frames is None
        else max(0, int(pre_contact_frames))
    )
    n_pre = min(eff_pre, max(1, t_len // 2)) if (eff_pre > 0 and t_len > 0) else 0

    for fi in range(n_f):
        r_f = raw_arr[:, fi, :]
        c_f = cal_arr[:, fi, :]
        fname = eff_names[fi] if fi < len(eff_names) else ""

        decl_vec: Optional[Tuple[Optional[float], Optional[float], float]] = None
        if declared_tare and fname:
            if fname in declared_tare:
                decl_vec = _parse_declared_finger_tare(declared_tare[fname])
                if decl_vec is None:
                    return raw_arr, False, ["calibrated_wrench_inconsistent"]
            else:
                # Non-empty tare_offset dict omits this finger -> SafeCalibrationManager leaves it untared
                decl_vec = (0.0, 0.0, 0.0)

        # Exact identity shortcut (uncalibrated reading or zero-tare pass-through)
        if bool(np.allclose(c_f, r_f, atol=tol)):
            if decl_vec is None:
                continue
            dx_ok = decl_vec[0] is None or abs(decl_vec[0]) <= tol
            dy_ok = decl_vec[1] is None or abs(decl_vec[1]) <= tol
            dz_ok = abs(decl_vec[2]) <= tol
            if dx_ok and dy_ok and dz_ok:
                continue

        # Estimate or take declared constant offset (ox, oy, oz)
        ox = decl_vec[0] if (decl_vec is not None and decl_vec[0] is not None) else float(np.median(r_f[:, 0] - c_f[:, 0]))
        oy = decl_vec[1] if (decl_vec is not None and decl_vec[1] is not None) else float(np.median(r_f[:, 1] - c_f[:, 1]))

        if decl_vec is not None:
            oz = decl_vec[2]
        else:
            unclamped = c_f[:, 2] > 1e-3
            if bool(np.any(unclamped)):
                oz = float(np.median(r_f[unclamped, 2] - c_f[unclamped, 2]))
            else:
                # All calibrated Fz <= 0 (clamped at 0): require existence of a valid oz <= max_fz_off
                if bool(np.any(c_f[:, 2] < -tol)):
                    return raw_arr, False, ["calibrated_wrench_inconsistent"]
                oz = max(0.0, float(np.max(r_f[:, 2])))

        if abs(ox) > max_shear_off or abs(oy) > max_shear_off or abs(oz) > max_fz_off:
            return raw_arr, False, ["calibrated_wrench_inconsistent"]

        # When unloaded pre-contact frames are present, each axis's tare offset must match the
        # raw pre-contact median within drift_threshold_n (0.25 N), blocking clamp-spoofing where
        # a forged positive oz > raw_pre_fz zeroes pre-contact frames while shrinking a drifted tail.
        if n_pre > 0:
            raw_pre_med = np.median(r_f[:n_pre, :], axis=0)
            if (
                abs(ox - float(raw_pre_med[0])) > pre_tol
                or abs(oy - float(raw_pre_med[1])) > pre_tol
                or abs(oz - float(raw_pre_med[2])) > pre_tol
            ):
                return raw_arr, False, ["calibrated_wrench_inconsistent"]

        # Verify exact SoftwareTare.apply(..., auto_track=False) forward model on all frames
        pred_x = r_f[:, 0] - ox
        pred_y = r_f[:, 1] - oy
        pred_z = np.maximum(0.0, r_f[:, 2] - oz)
        if (
            float(np.max(np.abs(c_f[:, 0] - pred_x))) > tol
            or float(np.max(np.abs(c_f[:, 1] - pred_y))) > tol
            or float(np.max(np.abs(c_f[:, 2] - pred_z))) > tol
        ):
            return raw_arr, False, ["calibrated_wrench_inconsistent"]

    return cal_arr, True, []


def _extract_pre_contact_frames(meta: Mapping[str, Any]) -> int:
    """Return persisted unloaded pre-contact frame count (0 for unbuffered legacy/43191c8f recordings)."""
    raw_val = meta.get("pre_contact_frames")
    if raw_val is None or isinstance(raw_val, bool):
        return 0
    try:
        n = int(raw_val)
        return n if n > 0 else 0
    except (TypeError, ValueError):
        return 0


def _check_channel_health(
    taxels: np.ndarray,
    wrench: np.ndarray,
    finger_names: Sequence[str],
    meta: Mapping[str, Any],
    *,
    recording_domain: str,
    canonical_label: Optional[str],
    raw_wrench: Optional[np.ndarray] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Detect dead channels, flatline sensors, sensor drift, and metadata dead-finger flags.

    Uses calibrated wrench (``wrench``) when available to match live worker QC while still
    enforcing hardware saturation rails on ``raw_wrench``.
    Never treats contact-onset frames (``fz[:3]`` when ``pre_contact_frames == 0``) as an
    unloaded baseline:
      - When ``pre_contact_frames > 0``: evaluates unloaded baseline on ``fz[:pre_contact_frames]``
        (preserving ``> 0.45 N`` drift detection and ``abs(tail - pre) > 0.40`` post-contact shift,
        also verified on unclipped ``raw_wrench`` so ``max(0, raw_fz - oz)`` clamping cannot hide
        a post-contact baseline shift).
      - When ``pre_contact_frames == 0`` (unbuffered existing recordings like ``43191c8f`` and
        ``f5e872b4`` where frame 0 is already in contact): evaluates unloaded baseline from
        explicit ``pre_contact_baseline_fz_n`` metadata (if present) and/or post-release recovery
        frames (``tail_fz > 0.45``), and flags upward post-contact shift ``(tail_fz - head_fz) > 0.40``.
    """
    reasons: List[str] = []
    sh_cfg = SensorHealthConfig()

    # 1. Explicit calibration/sensor health metadata faults
    cal_health = meta.get("calibration_and_sensor_health")
    if isinstance(cal_health, Mapping):
        if cal_health.get("calibration_valid") is False:
            reasons.append("invalid_calibration_metadata")
        dead_flags = cal_health.get("dead_finger_flags")
        if isinstance(dead_flags, Mapping):
            for fname, is_dead in sorted(dead_flags.items()):
                if bool(is_dead):
                    reasons.append(f"dead_channel_flag:{fname}")
        for sf in cal_health.get("sensor_faults") or ():
            if str(sf).strip():
                reasons.append(f"sensor_fault:{sf}")

    health_report = analyze_episode_sensor_health(
        taxels,
        wrench,
        finger_names,
        config=sh_cfg,
    )
    is_air_pinch = recording_domain == "negative_object" and canonical_label == "negative|air_pinch"
    pre_contact_frames = _extract_pre_contact_frames(meta)
    pre_baseline_meta = (
        meta.get("pre_contact_baseline_fz_n")
        if isinstance(meta.get("pre_contact_baseline_fz_n"), Mapping)
        else {}
    )

    t_len = int(wrench.shape[0]) if wrench.ndim == 3 else 0
    n_f = int(wrench.shape[1]) if wrench.ndim == 3 else 0
    raw_wr_arr = (
        np.nan_to_num(np.asarray(raw_wrench, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if raw_wrench is not None and np.asarray(raw_wrench).ndim == 3
        else None
    )

    # For unbuffered recordings (pre_contact_frames == 0), detect any contiguous leading
    # episode-level pre-contact frames where NO finger has genuine contact onset (>= 2 hot
    # taxels >= 3 LSB). Leading zero-contact frames are safely treated as unloaded baseline
    # without regressing genuine contact-onset episodes where one finger has broad 1-2 LSB
    # distributed bread contact while peers have >= 2 hot taxels.
    ep_leading_unloaded = 0
    if pre_contact_frames == 0 and t_len >= 10 and taxels.ndim == 4 and taxels.shape[0] == t_len:
        tax_z_all = np.nan_to_num(np.asarray(taxels[:, :, :, 2], dtype=np.float64), nan=0.0)
        any_finger_onset = np.any(np.sum(tax_z_all >= 3.0, axis=2) >= 2, axis=1)
        for is_onset in any_finger_onset:
            if not bool(is_onset):
                ep_leading_unloaded += 1
            else:
                break

    for fi in range(n_f):
        fname = finger_names[fi] if fi < len(finger_names) else f"Finger-{fi}"
        f_rep = (health_report.get("per_finger") or {}).get(fname, {})
        if f_rep.get("zero_stuck"):
            reasons.append(f"dead_channel_zero_stuck:{fname}")
        raw_sat = bool(
            raw_wr_arr is not None
            and fi < raw_wr_arr.shape[1]
            and raw_wr_arr.shape[0] > 0
            and float(np.max(np.abs(raw_wr_arr[:, fi, 2]))) >= sh_cfg.saturation_fz_n
        )
        if f_rep.get("saturated") or raw_sat:
            reasons.append(f"saturated_channel:{fname}")
        if f_rep.get("stuck_baseline"):
            reasons.append(f"sensor_drift_stuck_baseline:{fname}")

        if t_len >= 10:
            wr_f = np.nan_to_num(wrench[:, fi, :], nan=0.0)
            tax_f = np.nan_to_num(taxels[:, fi, :, :], nan=0.0)
            fz_f = np.clip(wr_f[:, 2], 0.0, None)
            # Flatline check: exact constant non-zero signal over time (axis=0) across entire episode
            if float(np.max(np.ptp(wr_f, axis=0))) <= 1e-6 and float(np.max(np.ptp(tax_f, axis=0))) <= 1e-6:
                if float(np.max(np.abs(wr_f))) > 1e-6 or float(np.max(np.abs(tax_f))) > 1e-6:
                    reasons.append(f"flatline_channel:{fname}")
                elif is_air_pinch:
                    # Air pinch still shouldn't have a totally disconnected all-zero channel if peers show noise
                    pass

            k = max(1, min(3, t_len // 6))
            head_fz = float(np.mean(fz_f[:k]))
            tail_fz = float(np.mean(fz_f[-k:]))

            if pre_contact_frames > 0:
                # Genuine unloaded pre-contact frames persisted before contact onset
                n_pre = max(1, min(pre_contact_frames, t_len // 2))
                pre_fz = float(np.mean(fz_f[:n_pre]))
                if pre_fz > 0.45:
                    reasons.append(f"sensor_drift_elevated_baseline:{fname}")
                elif not is_air_pinch:
                    cal_shift = abs(tail_fz - pre_fz) > 0.40 and tail_fz > 0.35
                    raw_shift = False
                    if (
                        raw_wr_arr is not None
                        and fi < raw_wr_arr.shape[1]
                        and raw_wr_arr.shape[0] == t_len
                    ):
                        # Constant tare cannot change raw_tail_fz - raw_pre_fz; evaluating
                        # unclipped raw wrench blocks max(0, raw_fz - oz) clamp bypasses and
                        # catches both upward and downward post-contact drift after tare.
                        raw_pre_fz = float(np.median(raw_wr_arr[:n_pre, fi, 2]))
                        raw_tail_fz = float(np.mean(raw_wr_arr[-k:, fi, 2]))
                        raw_shift = abs(raw_tail_fz - raw_pre_fz) > 0.40
                    if cal_shift or raw_shift:
                        reasons.append(f"sensor_drift_post_contact_shift:{fname}")
            else:
                # Unbuffered recording (pre_contact_frames == 0): frame 0 is normally already in
                # contact (>= 0.35 N), so NEVER treat genuine contact-onset head_fz as an unloaded
                # baseline. Evaluate unloaded baseline from:
                #   1. Explicit pre_contact_baseline_fz_n metadata (if present),
                #   2. Any leading pre-contact frames where NO finger has contact onset (>= 2 hot
                #      taxels >= 3 LSB) OR where this finger has zero taxel activity (max_z <= 0),
                #   3. Post-release recovery frames (tail_fz > 0.45 N).
                meta_pre_elevated = False
                if fname in pre_baseline_meta:
                    try:
                        if float(pre_baseline_meta[fname]) > 0.45:
                            meta_pre_elevated = True
                    except (TypeError, ValueError):
                        pass

                lead_unloaded_elevated = False
                if ep_leading_unloaded > 0:
                    if float(np.mean(fz_f[:ep_leading_unloaded])) > 0.45:
                        lead_unloaded_elevated = True
                if not lead_unloaded_elevated:
                    # Per-finger leading frames with literally zero taxel signal (max_z <= 0)
                    f_max_z = np.max(tax_f[:, :, 2], axis=1)
                    n_zero_tax = 0
                    for mz in f_max_z:
                        if float(mz) <= 0.0:
                            n_zero_tax += 1
                        else:
                            break
                    if n_zero_tax > 0 and float(np.mean(fz_f[:n_zero_tax])) > 0.45:
                        lead_unloaded_elevated = True

                if meta_pre_elevated or lead_unloaded_elevated or tail_fz > 0.45:
                    reasons.append(f"sensor_drift_elevated_baseline:{fname}")
                elif not is_air_pinch and (tail_fz - head_fz) > 0.40 and tail_fz > 0.35:
                    # Upward drift only: never misclassify unloading from contact-onset head_fz as drift
                    reasons.append(f"sensor_drift_post_contact_shift:{fname}")

    return list(dict.fromkeys(reasons)), health_report


# ---------------------------------------------------------------------------
# 4. Shift Archive / Directory Scanner
# ---------------------------------------------------------------------------


@dataclass
class DiscoveredEpisode:
    """Raw episode payload read from a shift zip archive or unpacked directory."""

    episode_id: str
    source_archive: str
    npz_rel_path: str
    meta: Dict[str, Any]
    shift_meta: Dict[str, Any]
    manifest_meta: Dict[str, Any]
    timestamps_s: np.ndarray
    tactile_taxels: np.ndarray
    resultant_wrench: np.ndarray
    contact_metrics: Optional[np.ndarray]
    raw_tactile_sha256: str
    active_contact_tactile_sha256: str
    _arrays_loaded: bool = True

    def _load_arrays_from_source(
        self,
        zip_cache: Optional[Dict[str, zipfile.ZipFile]] = None,
    ) -> None:
        """Lazily load tactile `.npz` arrays from the episode's archive or directory."""
        if self._arrays_loaded:
            return
        src = Path(self.source_archive)
        if src.is_file() and src.suffix.lower() == ".zip":
            if zip_cache is not None:
                zf = zip_cache.get(self.source_archive)
                if zf is None:
                    zf = zipfile.ZipFile(src, "r")
                    zip_cache[self.source_archive] = zf
                raw_bytes = zf.read(self.npz_rel_path)
            else:
                with zipfile.ZipFile(src, "r") as zf:
                    raw_bytes = zf.read(self.npz_rel_path)
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
                self.timestamps_s = (
                    np.array(d["timestamps_s"], copy=True) if "timestamps_s" in d.files else np.zeros((0,), dtype=np.float64)
                )
                self.tactile_taxels = (
                    np.array(d["tactile_taxels"], copy=True) if "tactile_taxels" in d.files else np.zeros((0,), dtype=np.int16)
                )
                self.resultant_wrench = (
                    np.array(d["resultant_wrench"], copy=True) if "resultant_wrench" in d.files else np.zeros((0,), dtype=np.float32)
                )
                self.contact_metrics = (
                    np.array(d["contact_metrics"], copy=True) if "contact_metrics" in d.files else None
                )
        else:
            npz_path = src / self.npz_rel_path
            with np.load(npz_path, allow_pickle=False) as d:
                self.timestamps_s = (
                    np.array(d["timestamps_s"], copy=True) if "timestamps_s" in d.files else np.zeros((0,), dtype=np.float64)
                )
                self.tactile_taxels = (
                    np.array(d["tactile_taxels"], copy=True) if "tactile_taxels" in d.files else np.zeros((0,), dtype=np.int16)
                )
                self.resultant_wrench = (
                    np.array(d["resultant_wrench"], copy=True) if "resultant_wrench" in d.files else np.zeros((0,), dtype=np.float32)
                )
                self.contact_metrics = (
                    np.array(d["contact_metrics"], copy=True) if "contact_metrics" in d.files else None
                )
        self._arrays_loaded = True

    def release_arrays(self) -> None:
        """Release resident numpy arrays to keep peak memory O(1) across large cohorts."""
        self.timestamps_s = np.zeros((0,), dtype=np.float64)
        self.tactile_taxels = np.zeros((0,), dtype=np.int16)
        self.resultant_wrench = np.zeros((0,), dtype=np.float32)
        self.contact_metrics = None
        self._arrays_loaded = False


def _slim_manifest_meta(man: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy manifest header metadata without duplicating the per-shift episodes list."""
    return {k: v for k, v in man.items() if k != "episodes"}


def _discover_episodes_from_zip(
    zip_path: Path,
    *,
    load_arrays: bool = True,
) -> List[DiscoveredEpisode]:
    discovered: List[DiscoveredEpisode] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        shift_meta: Dict[str, Any] = {}
        if "shift_meta.json" in names:
            try:
                loaded = json.loads(zf.read("shift_meta.json").decode("utf-8"))
                if isinstance(loaded, dict):
                    shift_meta = loaded
            except Exception:
                shift_meta = {}

        manifest_paths = sorted(n for n in names if n.endswith("manifest.json"))
        seen_meta_entries: Set[str] = set()

        def _load_one(npz_name: str, meta_name: str, manifest_meta: Dict[str, Any]) -> None:
            if meta_name in seen_meta_entries:
                return
            seen_meta_entries.add(meta_name)
            try:
                meta = json.loads(zf.read(meta_name).decode("utf-8"))
                if not isinstance(meta, dict):
                    return
            except Exception:
                return
            # Inherit manifest finger_names if absent from episode meta
            if not meta.get("finger_names") and manifest_meta.get("finger_names"):
                meta["finger_names"] = list(manifest_meta["finger_names"])
            if "is_staging" not in meta and "is_staging" in manifest_meta:
                meta["is_staging"] = manifest_meta["is_staging"]
            if "is_staging" not in meta and "is_staging" in shift_meta:
                meta["is_staging"] = shift_meta["is_staging"]
            if not meta.get("staging_source_mode"):
                ssm = manifest_meta.get("staging_source_mode") or shift_meta.get("staging_source_mode")
                if ssm:
                    meta["staging_source_mode"] = str(ssm).strip()

            with np.load(io.BytesIO(zf.read(npz_name)), allow_pickle=False) as d:
                ts = np.array(d["timestamps_s"], copy=True) if (load_arrays and "timestamps_s" in d.files) else np.zeros((0,), dtype=np.float64)
                tax = np.array(d["tactile_taxels"], copy=True) if "tactile_taxels" in d.files else np.zeros((0,), dtype=np.int16)
                wr = np.array(d["resultant_wrench"], copy=True) if "resultant_wrench" in d.files else np.zeros((0,), dtype=np.float32)
                met = np.array(d["contact_metrics"], copy=True) if (load_arrays and "contact_metrics" in d.files) else None

            raw_sha = compute_raw_tactile_sha256(tax, wr)
            active_sha = compute_active_contact_tactile_sha256(tax, wr) if (tax.ndim == 4 and wr.ndim == 3) else ""
            if not load_arrays:
                ts = np.zeros((0,), dtype=np.float64)
                tax = np.zeros((0,), dtype=np.int16)
                wr = np.zeros((0,), dtype=np.float32)
                met = None
            ep_id = str(meta.get("episode_id") or PurePosixPath(npz_name).stem).strip()
            discovered.append(
                DiscoveredEpisode(
                    episode_id=ep_id,
                    source_archive=str(zip_path),
                    npz_rel_path=npz_name,
                    meta=meta,
                    shift_meta=dict(shift_meta),
                    manifest_meta=_slim_manifest_meta(manifest_meta),
                    timestamps_s=ts,
                    tactile_taxels=tax,
                    resultant_wrench=wr,
                    contact_metrics=met,
                    raw_tactile_sha256=raw_sha,
                    active_contact_tactile_sha256=active_sha,
                    _arrays_loaded=bool(load_arrays),
                )
            )

        for mn in manifest_paths:
            try:
                man = json.loads(zf.read(mn).decode("utf-8"))
                if not isinstance(man, dict):
                    continue
            except Exception:
                continue
            parent = posixpath.dirname(mn)
            prefix = f"{parent}/" if parent else ""
            for ep_entry in man.get("episodes", []):
                if not isinstance(ep_entry, Mapping):
                    continue
                raw_npz = str(ep_entry.get("npz_file") or "").replace("\\", "/").lstrip("/")
                raw_meta = str(ep_entry.get("meta_file") or "").replace("\\", "/").lstrip("/")
                npz_rel = posixpath.normpath(prefix + raw_npz) if raw_npz else ""
                meta_rel = posixpath.normpath(prefix + raw_meta) if raw_meta else ""
                if not meta_rel:
                    meta_rel = npz_rel[:-4] + "_meta.json" if npz_rel.endswith(".npz") else ""
                if npz_rel in names and meta_rel in names:
                    _load_one(npz_rel, meta_rel, man)

        # Also catch any standalone *_meta.json + .npz pairs inside the zip (e.g. quarantine/negatives)
        for mname in sorted(n for n in names if n.endswith("_meta.json") and not n.endswith("shift_meta.json")):
            if mname in seen_meta_entries:
                continue
            npz_name = mname[:-len("_meta.json")] + ".npz"
            if npz_name in names:
                _load_one(npz_name, mname, {})
    return discovered


def _discover_episodes_from_dir(
    root_dir: Path,
    *,
    load_arrays: bool = True,
) -> List[DiscoveredEpisode]:
    discovered: List[DiscoveredEpisode] = []
    # 1. All .zip shift archives under root_dir
    for zp in sorted(root_dir.rglob("*.zip")):
        if zp.is_file() and ".tmp." not in zp.name:
            discovered.extend(_discover_episodes_from_zip(zp, load_arrays=load_arrays))

    # 2. Any unpacked *_meta.json + .npz directories under root_dir
    shift_meta: Dict[str, Any] = {}
    sm_path = root_dir / "shift_meta.json"
    if sm_path.is_file():
        try:
            loaded = json.loads(sm_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                shift_meta = loaded
        except Exception:
            shift_meta = {}

    manifest_by_dir: Dict[Path, Dict[str, Any]] = {}
    for mp in sorted(root_dir.rglob("manifest.json")):
        if mp.is_file():
            try:
                loaded = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest_by_dir[mp.parent] = loaded
            except Exception:
                pass

    for meta_path in sorted(root_dir.rglob("*_meta.json")):
        if not meta_path.is_file() or meta_path.name == "shift_meta.json":
            continue
        npz_path = meta_path.with_name(meta_path.name[:-len("_meta.json")] + ".npz")
        if not npz_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                continue
        except Exception:
            continue

        man_meta: Dict[str, Any] = {}
        for anc in (meta_path.parent, meta_path.parent.parent):
            if anc in manifest_by_dir:
                man_meta = manifest_by_dir[anc]
                break
        if not meta.get("finger_names") and man_meta.get("finger_names"):
            meta["finger_names"] = list(man_meta["finger_names"])
        if "is_staging" not in meta and "is_staging" in man_meta:
            meta["is_staging"] = man_meta["is_staging"]
        if "is_staging" not in meta and "is_staging" in shift_meta:
            meta["is_staging"] = shift_meta["is_staging"]
        if not meta.get("staging_source_mode"):
            ssm = man_meta.get("staging_source_mode") or shift_meta.get("staging_source_mode")
            if ssm:
                meta["staging_source_mode"] = str(ssm).strip()

        with np.load(npz_path, allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], copy=True) if (load_arrays and "timestamps_s" in d.files) else np.zeros((0,), dtype=np.float64)
            tax = np.array(d["tactile_taxels"], copy=True) if "tactile_taxels" in d.files else np.zeros((0,), dtype=np.int16)
            wr = np.array(d["resultant_wrench"], copy=True) if "resultant_wrench" in d.files else np.zeros((0,), dtype=np.float32)
            met = np.array(d["contact_metrics"], copy=True) if (load_arrays and "contact_metrics" in d.files) else None

        raw_sha = compute_raw_tactile_sha256(tax, wr)
        active_sha = compute_active_contact_tactile_sha256(tax, wr) if (tax.ndim == 4 and wr.ndim == 3) else ""
        if not load_arrays:
            ts = np.zeros((0,), dtype=np.float64)
            tax = np.zeros((0,), dtype=np.int16)
            wr = np.zeros((0,), dtype=np.float32)
            met = None
        ep_id = str(meta.get("episode_id") or npz_path.stem).strip()
        discovered.append(
            DiscoveredEpisode(
                episode_id=ep_id,
                source_archive=str(root_dir),
                npz_rel_path=npz_path.relative_to(root_dir).as_posix(),
                meta=meta,
                shift_meta=dict(shift_meta),
                manifest_meta=_slim_manifest_meta(man_meta),
                timestamps_s=ts,
                tactile_taxels=tax,
                resultant_wrench=wr,
                contact_metrics=met,
                raw_tactile_sha256=raw_sha,
                active_contact_tactile_sha256=active_sha,
                _arrays_loaded=bool(load_arrays),
            )
        )
    return discovered


def discover_shift_episodes(
    shifts_path: Union[Path, str, Sequence[Union[Path, str]]],
    *,
    load_arrays: bool = True,
) -> List[DiscoveredEpisode]:
    """Discover all tactile episodes from a shift directory, single shift `.zip`, or sequence of paths."""
    if isinstance(shifts_path, (list, tuple)):
        discovered: List[DiscoveredEpisode] = []
        for item in shifts_path:
            discovered.extend(discover_shift_episodes(item, load_arrays=load_arrays))
        return discovered
    p = Path(shifts_path)
    if not p.exists():
        raise FileNotFoundError(f"Shifts path does not exist: {p}")
    if p.is_file() and p.suffix.lower() == ".zip":
        return _discover_episodes_from_zip(p, load_arrays=load_arrays)
    if p.is_dir():
        return _discover_episodes_from_dir(p, load_arrays=load_arrays)
    raise ProspectiveAdmissionError(f"Unsupported shifts input path: {p}")


# ---------------------------------------------------------------------------
# 5. Append-Only Prospective Registry State
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _KnownEpisodeInfo:
    """Scoped identity & lineage metadata for a known episode (registry or current batch)."""

    episode_id_lower: str
    episode_scope: str
    scope_keys: Tuple[str, ...]
    raw_tactile_sha256: str
    active_contact_tactile_sha256: str
    specimen_keys: frozenset[str]
    loaf_keys: frozenset[str]
    ageing_keys: frozenset[str]


def _known_parent_matches(
    parent: _KnownEpisodeInfo,
    *,
    ep_scope_keys: Sequence[str],
    ep_canonical_scope: str,
    parent_scope_hints: Sequence[str],
    ep_raw_sha: str,
    ep_active_sha: str,
    ep_spec_keys: Set[str],
    ep_loaf_keys: Set[str],
    ep_age_keys: Set[str],
    lrefs: LineageRefs,
) -> bool:
    """Return True iff ``parent`` aligns with the candidate's scope OR specimen/hash lineage.

    Prevents bare sequential episode IDs (e.g. ``ep_0012``) in a new shift from falsely
    cross-linking to an unrelated shift's ``ep_0012``.
    """
    if ep_canonical_scope and parent.episode_scope and ep_canonical_scope == parent.episode_scope:
        return True
    parent_scopes = set(parent.scope_keys)
    if parent.episode_scope:
        parent_scopes.add(parent.episode_scope)
    if parent_scopes and (set(ep_scope_keys) & parent_scopes):
        return True
    if parent_scopes and (set(parent_scope_hints) & parent_scopes):
        return True

    cand_raws = set(lrefs.source_raw_hashes)
    if ep_raw_sha:
        cand_raws.add(ep_raw_sha.lower())
    if parent.raw_tactile_sha256 and parent.raw_tactile_sha256 in cand_raws:
        return True

    cand_acts = set(lrefs.source_active_hashes)
    if ep_active_sha:
        cand_acts.add(ep_active_sha.lower())
    if parent.active_contact_tactile_sha256 and parent.active_contact_tactile_sha256 in cand_acts:
        return True

    cand_specs = set(ep_spec_keys) | set(lrefs.source_specimen_ids)
    cand_loaves = set(ep_loaf_keys)
    cand_ages = set(ep_age_keys)
    for ssp in lrefs.source_specimen_ids:
        s_k, l_k, a_k = _normalize_specimen_and_group_keys(ssp)
        cand_specs.update(s_k)
        cand_loaves.update(l_k)
        cand_ages.update(a_k)
    if (
        (cand_specs and (cand_specs & parent.specimen_keys))
        or (cand_loaves and (cand_loaves & parent.loaf_keys))
        or (cand_ages and (cand_ages & parent.ageing_keys))
    ):
        return True

    return False


@dataclass
class ProspectiveRegistryState:
    """Materialized state replayed from the append-only ``prospective_registry.jsonl``."""

    registry_path: Path
    initialized: bool = False
    is_staging: Optional[bool] = None
    grouping_level: Optional[str] = None
    seen_episode_ids: Set[str] = field(default_factory=set)
    seen_episode_ids_lower: Set[str] = field(default_factory=set)
    seen_scoped_episode_ids: Set[Tuple[str, str]] = field(default_factory=set)
    seen_scoped_episode_raw_hashes: Dict[Tuple[str, str], Set[str]] = field(default_factory=dict)
    seen_scoped_episode_active_hashes: Dict[Tuple[str, str], Set[str]] = field(default_factory=dict)
    seen_raw_hashes: Set[str] = field(default_factory=set)
    seen_active_hashes: Set[str] = field(default_factory=set)
    seen_specimen_ids: Set[str] = field(default_factory=set)
    known_episodes: List[_KnownEpisodeInfo] = field(default_factory=list)
    episode_to_partition: Dict[str, str] = field(default_factory=dict)
    scoped_episode_to_partition: Dict[Tuple[str, str], str] = field(default_factory=dict)
    raw_sha_to_partition: Dict[str, str] = field(default_factory=dict)
    active_sha_to_partition: Dict[str, str] = field(default_factory=dict)
    specimen_to_partition: Dict[str, str] = field(default_factory=dict)
    admitted_records: List[Dict[str, Any]] = field(default_factory=list)
    quarantined_records: List[Dict[str, Any]] = field(default_factory=list)
    # Immutable dimension -> partition lock maps
    key_to_partition: Dict[str, str] = field(default_factory=dict)
    group_to_partition: Dict[str, str] = field(default_factory=dict)
    bread_specimens_by_partition: Dict[str, Set[str]] = field(
        default_factory=lambda: {p: set() for p in ADMITTED_PARTITIONS}
    )
    negative_specimens_by_partition: Dict[str, Set[str]] = field(
        default_factory=lambda: {p: set() for p in ADMITTED_PARTITIONS}
    )
    bread_bakeries_by_partition: Dict[str, Set[str]] = field(
        default_factory=lambda: {p: set() for p in ADMITTED_PARTITIONS}
    )
    bread_batches_by_partition: Dict[str, Set[str]] = field(
        default_factory=lambda: {p: set() for p in ADMITTED_PARTITIONS}
    )


def _identity_lock_keys(
    ident: ParsedSpecimenIdentity,
    *,
    include_bakery: bool,
    include_batch: bool,
    episode_id: str = "",
    episode_scope: str = "",
    raw_tactile_sha256: str = "",
    active_contact_tactile_sha256: str = "",
    lineage_refs: Optional[LineageRefs] = None,
) -> List[str]:
    """Return all symmetric anti-leakage keys bound to an admitted recording's immutable partition.

    Episode IDs are ALWAYS scoped by ``episode_scope`` (never bare ``episode:<id>``) so
    sequential per-shift IDs (``ep_0001``..``ep_N``) from distinct shifts never collide.
    """
    keys: List[str] = []
    sc_low = str(episode_scope or "").strip().lower()
    if episode_id and sc_low:
        keys.append(f"scoped_episode:{sc_low}|{episode_id.strip().lower()}")
    if raw_tactile_sha256:
        keys.append(f"raw_sha:{raw_tactile_sha256.strip().lower()}")
    if active_contact_tactile_sha256:
        keys.append(f"active_sha:{active_contact_tactile_sha256.strip().lower()}")

    if ident.recording_domain == "negative_object":
        keys.extend([
            f"neg_specimen:{ident.physical_specimen_id.lower()}",
            f"specimen:{ident.physical_specimen_id.lower()}",
            ident.loaf_group_key.lower(),
        ])
    else:
        keys.extend([
            f"specimen:{ident.physical_specimen_id.lower()}",
            f"loaf:{ident.loaf_group_key.lower()}",
        ])
        if ident.ageing_group_key:
            keys.append(ident.ageing_group_key.lower())
        if include_batch and ident.batch_group_key:
            keys.append(f"batch:{ident.batch_group_key.lower()}")
        if include_bakery and ident.bakery_group_key:
            keys.append(ident.bakery_group_key.lower())

    if lineage_refs is not None:
        if sc_low:
            for pid in lineage_refs.parent_episode_ids:
                keys.append(f"scoped_episode:{sc_low}|{pid.strip().lower()}")
        for sh in lineage_refs.source_raw_hashes:
            keys.append(f"raw_sha:{sh.strip().lower()}")
        for sah in lineage_refs.source_active_hashes:
            keys.append(f"active_sha:{sah.strip().lower()}")
        for ssp in lineage_refs.source_specimen_ids:
            keys.append(f"specimen:{ssp.strip().lower()}")

    for lk in ident.lineage_keys:
        lk_low = lk.lower()
        if lk_low.startswith(("parent_episode_id:", "source_episode_id:", "derived_from_episode_id:")):
            if sc_low:
                keys.append(f"lineage:{sc_low}|{lk_low}")
        else:
            keys.append(f"lineage:{lk_low}")
    return list(dict.fromkeys(k for k in keys if k))


def load_registry_state(registry_dir: Union[Path, str]) -> ProspectiveRegistryState:
    """Replay the append-only ``prospective_registry.jsonl`` into an in-memory state."""
    reg_dir = Path(registry_dir)
    reg_path = reg_dir / REGISTRY_FILENAME
    state = ProspectiveRegistryState(registry_path=reg_path)
    if not reg_path.exists():
        return state

    with reg_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ProspectiveAdmissionError(
                    f"Corrupt JSON in {reg_path}:{lineno}: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                continue

            rtype = str(rec.get("record_type") or "")
            if rtype == "registry_header":
                state.initialized = True
                state.is_staging = bool(rec.get("is_staging", False))
                gl = rec.get("grouping_level") or rec.get("bread_grouping_granularity")
                state.grouping_level = str(gl).strip() if gl is not None and str(gl).strip() else None
            elif rtype == "group_assignment":
                part = str(rec.get("partition") or "")
                gkey = str(rec.get("group_key") or "")
                if gkey and part in ADMITTED_PARTITIONS:
                    prev = state.group_to_partition.get(gkey)
                    if prev is not None and prev != part:
                        raise PartitionLeakageError(
                            f"Immutable group {gkey!r} reassigned from {prev!r} to {part!r} in registry!"
                        )
                    state.group_to_partition[gkey] = part
                for lk in rec.get("bound_keys") or ():
                    lks = str(lk).strip().lower()
                    # Never allow bare unscoped episode:<id> keys to cross-link distinct shifts
                    if lks and not lks.startswith("episode:") and part in ADMITTED_PARTITIONS:
                        state.key_to_partition[lks] = part
            elif rtype == "episode_decision":
                decision = str(rec.get("decision") or "")
                ep_id = str(rec.get("episode_id") or "").strip()
                rsha = str(rec.get("raw_tactile_sha256") or "").strip().lower()
                asha = str(rec.get("active_contact_tactile_sha256") or "").strip().lower()
                part = str(rec.get("partition") or "")
                sid = str(rec.get("physical_specimen_id") or "").strip()
                norm_sid = _canonical_specimen_id_lower(sid) if sid else ""
                src_arch = str(rec.get("source_archive") or "").strip()
                npz_rel = str(rec.get("npz_file") or "").strip()
                sess_id = str(rec.get("session_id") or "").strip()
                sh_id = str(rec.get("shift_id") or "").strip()
                ep_scope = str(rec.get("episode_scope") or "").strip().lower()
                if not ep_scope and ep_id:
                    canon_sc = _canonical_scoped_episode_id(
                        episode_id=ep_id,
                        source_archive=src_arch,
                        npz_rel_path=npz_rel,
                        session_id=sess_id,
                        shift_id=sh_id,
                    )
                    if canon_sc is not None:
                        ep_scope = canon_sc[0]
                scoped_ep_tuple = (ep_scope, ep_id.lower()) if (ep_scope and ep_id) else None
                scope_keys = _episode_scope_keys(
                    source_archive=src_arch,
                    npz_rel_path=npz_rel,
                    session_id=sess_id,
                    shift_id=sh_id,
                )
                if decision != EligibilityDecision.DUPLICATE_SKIPPED.value:
                    if ep_id:
                        state.seen_episode_ids.add(ep_id)
                        state.seen_episode_ids_lower.add(ep_id.lower())
                        if part:
                            state.episode_to_partition[ep_id.lower()] = part
                    if scoped_ep_tuple is not None:
                        state.seen_scoped_episode_ids.add(scoped_ep_tuple)
                        if rsha:
                            state.seen_scoped_episode_raw_hashes.setdefault(scoped_ep_tuple, set()).add(rsha)
                        if asha:
                            state.seen_scoped_episode_active_hashes.setdefault(scoped_ep_tuple, set()).add(asha)
                        if part:
                            state.scoped_episode_to_partition[scoped_ep_tuple] = part
                    if rsha:
                        state.seen_raw_hashes.add(rsha)
                        if part:
                            state.raw_sha_to_partition[rsha] = part
                    if asha:
                        state.seen_active_hashes.add(asha)
                        if part:
                            state.active_sha_to_partition[asha] = part
                    if norm_sid:
                        state.seen_specimen_ids.add(norm_sid)
                        if part:
                            state.specimen_to_partition[norm_sid] = part
                    rec_spec_keys, rec_loaf_keys, rec_age_keys = _normalize_specimen_and_group_keys(
                        sid, meta=rec
                    )
                    if ep_id:
                        state.known_episodes.append(
                            _KnownEpisodeInfo(
                                episode_id_lower=ep_id.lower(),
                                episode_scope=ep_scope,
                                scope_keys=scope_keys,
                                raw_tactile_sha256=rsha,
                                active_contact_tactile_sha256=asha,
                                specimen_keys=frozenset(rec_spec_keys),
                                loaf_keys=frozenset(rec_loaf_keys),
                                ageing_keys=frozenset(rec_age_keys),
                            )
                        )
                if decision in (
                    EligibilityDecision.ADMITTED_TRAIN.value,
                    EligibilityDecision.ADMITTED_DEV_VAL.value,
                    EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
                ):
                    state.admitted_records.append(rec)
                    dom = str(rec.get("recording_domain") or "bread")
                    if dom == "negative_object":
                        if sid:
                            state.negative_specimens_by_partition[part].add(sid)
                    else:
                        if sid:
                            state.bread_specimens_by_partition[part].add(sid)
                        bk = str(rec.get("bakery_id") or "").strip()
                        if bk:
                            state.bread_bakeries_by_partition[part].add(bk)
                        bt = str(rec.get("batch_group_key") or "").strip()
                        if bt:
                            state.bread_batches_by_partition[part].add(bt)
                    if scoped_ep_tuple is not None:
                        state.key_to_partition[f"scoped_episode:{scoped_ep_tuple[0]}|{scoped_ep_tuple[1]}"] = part
                    if rsha:
                        state.key_to_partition[f"raw_sha:{rsha}"] = part
                    if asha:
                        state.key_to_partition[f"active_sha:{asha}"] = part
                    if norm_sid:
                        state.key_to_partition[f"specimen:{norm_sid}"] = part
                    for lk in rec.get("bound_keys") or ():
                        lks = str(lk).strip().lower()
                        if lks and not lks.startswith("episode:"):
                            state.key_to_partition[lks] = part
                    gkey = str(rec.get("group_key") or "").strip()
                    if gkey:
                        state.group_to_partition[gkey] = part
                elif decision == EligibilityDecision.QUARANTINED.value:
                    state.quarantined_records.append(rec)
    return state


# ---------------------------------------------------------------------------
# 6. Deterministic Pre-Assigned Partition Policy
# ---------------------------------------------------------------------------


def _assign_groups_deterministically(
    *,
    unassigned_group_weights: Mapping[str, int],
    existing_counts: Mapping[str, int],
    reserve_unseen_for_final: bool,
    reserve_unseen_for_dev: bool,
) -> Dict[str, str]:
    """Deterministically assign new atomic groups to TRAIN / DEV_VAL / LOCKED_FINAL_EVAL (~70/15/15).

    Pure function of group keys and specimen counts — NEVER inspects labels, model outputs,
    or evaluation metrics.
    """
    if not unassigned_group_weights:
        return {}

    counts = {p: int(existing_counts.get(p, 0)) for p in ADMITTED_PARTITIONS}
    remaining: Dict[str, int] = dict(unassigned_group_weights)
    assigned: Dict[str, str] = {}

    total_after = sum(counts.values()) + sum(remaining.values())

    def _pick_closest_to_target(target_frac: float) -> str:
        target_w = target_frac * float(max(total_after, 1))
        return min(
            remaining.keys(),
            key=lambda g: (
                abs(float(remaining[g]) - target_w),
                _stable_hash(f"paxini_prospective_partition_v1:{g}"),
            ),
        )

    # 1. Reserve unseen external-generalisation group for LOCKED_FINAL_EVALUATION when eligible
    if reserve_unseen_for_final and len(remaining) >= 2:
        g_final = _pick_closest_to_target(TARGET_PARTITION_RATIOS["LOCKED_FINAL_EVALUATION"])
        assigned[g_final] = ProspectivePartition.LOCKED_FINAL_EVALUATION.value
        counts[ProspectivePartition.LOCKED_FINAL_EVALUATION.value] += remaining.pop(g_final)

    # 2. Reserve unseen group for DEVELOPMENT_VALIDATION if currently empty and TRAIN still gets >= 1
    if reserve_unseen_for_dev and len(remaining) >= 2:
        g_dev = _pick_closest_to_target(TARGET_PARTITION_RATIOS["DEVELOPMENT_VALIDATION"])
        assigned[g_dev] = ProspectivePartition.DEVELOPMENT_VALIDATION.value
        counts[ProspectivePartition.DEVELOPMENT_VALIDATION.value] += remaining.pop(g_dev)

    # 3. Assign remaining groups in deterministic cryptographic hash order to track 70/15/15
    ordered = sorted(
        remaining.keys(),
        key=lambda g: _stable_hash(f"paxini_prospective_partition_v1:{g}"),
    )
    for g in ordered:
        w = remaining[g]
        if counts[ProspectivePartition.TRAIN.value] == 0:
            chosen = ProspectivePartition.TRAIN.value
        else:
            denom = float(sum(counts.values()) + w)
            best_p = ProspectivePartition.TRAIN.value
            best_err = float("inf")
            for p in ADMITTED_PARTITIONS:
                err = 0.0
                for q in ADMITTED_PARTITIONS:
                    q_cnt = counts[q] + (w if q == p else 0)
                    err += ((q_cnt / denom) - TARGET_PARTITION_RATIOS[q]) ** 2
                if err < best_err - 1e-12:
                    best_err = err
                    best_p = p
            chosen = best_p
        assigned[g] = chosen
        counts[chosen] += w

    return assigned


def _build_union_components(
    items: Sequence[Tuple[int, List[str]]],
) -> List[List[int]]:
    """Connected components via union-find over shared anti-leakage keys."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_key: Dict[str, int] = {}
    for pos, (_idx, keys) in enumerate(items):
        for k in keys:
            if not k:
                continue
            prev = by_key.get(k)
            if prev is None:
                by_key[k] = pos
            else:
                union(prev, pos)

    comps: Dict[int, List[int]] = defaultdict(list)
    for pos, (orig_idx, _keys) in enumerate(items):
        comps[find(pos)].append(orig_idx)
    return [comps[k] for k in sorted(comps.keys())]


# ---------------------------------------------------------------------------
# 7. Dataset Fingerprint & Leakage Audit
# ---------------------------------------------------------------------------


def compute_dataset_fingerprint(admitted_records: Sequence[Mapping[str, Any]]) -> str:
    """Compute immutable SHA-256 fingerprint over sorted ``(episode_id, raw_tactile_sha256, partition, label)``."""
    rows = sorted(
        (
            str(r.get("episode_id") or ""),
            str(r.get("raw_tactile_sha256") or "").lower(),
            str(r.get("partition") or ""),
            str(r.get("canonical_label") or ""),
        )
        for r in admitted_records
    )
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_zero_prospective_leakage(
    admitted_records: Sequence[Mapping[str, Any]],
    *,
    enforce_bakery: bool,
    enforce_batch: bool,
) -> Dict[str, Any]:
    """Fail-closed audit verifying ZERO overlap across TRAIN / DEV_VAL / LOCKED_FINAL_EVAL."""
    bread_recs = [r for r in admitted_records if r.get("recording_domain") == "bread"]
    neg_recs = [r for r in admitted_records if r.get("recording_domain") == "negative_object"]

    bread_dims = [
        "physical_specimen_id",
        "loaf_group_key",
        "ageing_group_key",
        "raw_tactile_sha256",
        "active_contact_tactile_sha256",
    ]
    if enforce_batch:
        bread_dims.append("batch_group_key")
    if enforce_bakery:
        bread_dims.append("bakery_id")

    violations: List[str] = []
    checked: Dict[str, Dict[str, int]] = {}

    for dim in bread_dims:
        by_part: Dict[str, Set[str]] = {p: set() for p in ADMITTED_PARTITIONS}
        for r in bread_recs:
            p = str(r.get("partition") or "")
            v = str(r.get(dim) or "").strip()
            if p in by_part and v:
                by_part[p].add(v)
        checked[f"bread:{dim}"] = {p: len(s) for p, s in by_part.items()}
        for i in range(len(ADMITTED_PARTITIONS)):
            for j in range(i + 1, len(ADMITTED_PARTITIONS)):
                p1, p2 = ADMITTED_PARTITIONS[i], ADMITTED_PARTITIONS[j]
                ov = sorted(by_part[p1] & by_part[p2])
                if ov:
                    violations.append(f"bread:{dim} leaked between {p1} and {p2}: {ov[:5]}")

    for dim in ("physical_specimen_id", "raw_tactile_sha256", "active_contact_tactile_sha256"):
        by_part = {p: set() for p in ADMITTED_PARTITIONS}
        for r in neg_recs:
            p = str(r.get("partition") or "")
            v = str(r.get(dim) or "").strip()
            if p in by_part and v:
                by_part[p].add(v)
        checked[f"negative:{dim}"] = {p: len(s) for p, s in by_part.items()}
        for i in range(len(ADMITTED_PARTITIONS)):
            for j in range(i + 1, len(ADMITTED_PARTITIONS)):
                p1, p2 = ADMITTED_PARTITIONS[i], ADMITTED_PARTITIONS[j]
                ov = sorted(by_part[p1] & by_part[p2])
                if ov:
                    violations.append(f"negative:{dim} leaked between {p1} and {p2}: {ov[:5]}")

    if violations:
        raise PartitionLeakageError("; ".join(violations))
    return {"ok": True, "leakage_count": 0, "checked_dimensions": checked}


# ---------------------------------------------------------------------------
# 8. End-to-End Prospective Cohort Admission Engine
# ---------------------------------------------------------------------------


@dataclass
class AdmissionRunResult:
    """Structured result returned by :func:`admit_prospective_cohort`."""

    manifest: Dict[str, Any]
    manifest_path: Optional[Path]
    registry_path: Path
    decisions_this_run: List[Dict[str, Any]]


def _extract_staging_source_mode(ep: DiscoveredEpisode) -> str:
    """Return explicit staging_source_mode marker if present on episode/manifest/shift metadata."""
    for src in (ep.meta, ep.manifest_meta, ep.shift_meta):
        val = str(src.get("staging_source_mode") or "").strip()
        if val:
            return val
    return ""


def _is_staging_payload(ep: DiscoveredEpisode) -> bool:
    if bool(ep.shift_meta.get("is_staging", False)) or bool(ep.manifest_meta.get("is_staging", False)):
        return True
    if bool(ep.meta.get("is_staging", False)):
        return True
    if _extract_staging_source_mode(ep):
        return True
    sid = str(ep.shift_meta.get("shift_id") or "").strip().lower()
    if sid.startswith("staging-") or sid.startswith("stg_"):
        return True
    return False


def _evaluate_single_episode_qc(
    ep: DiscoveredEpisode,
    *,
    is_staging: bool,
    historical_index: HistoricalSplitIndex,
    qc_config: QCConfig,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    verified_historical_train_shas: Optional[Iterable[str]] = None,
) -> Tuple[Optional[str], Optional[str], Optional[ParsedSpecimenIdentity], List[str], List[str], Dict[str, Any]]:
    """Run all non-duplicate per-recording ingestion QC checks.

    Returns ``(recording_domain, canonical_label, parsed_identity, reason_codes, finger_names, diagnostics)``.
    """
    reasons: List[str] = []
    meta = ep.meta

    # 1. Explicit exclusion / undo / invalidation / replay / derived / non-GOLD quality tier flags
    if bool(meta.get("excluded_from_training", False)):
        reasons.append("excluded_from_training")
    if meta.get("training_eligible") is False:
        reasons.append("training_eligible_false")
    gt_status = str(meta.get("ground_truth_status") or "").strip().lower()
    if gt_status in ("undone", "invalidated"):
        reasons.append(f"ground_truth_status:{gt_status}")
    if bool(meta.get("is_replay", False)):
        reasons.append("replay_recording_blocked")
    if meta.get("derived_view") or meta.get("is_new_specimen") is False:
        reasons.append("derivative_view_blocked")

    # Never allow SILVER, BRONZE, DEGRADED_*, REVIEW, REJECTED, or INVALID recordings to silently become GOLD
    raw_qgrade = str(meta.get("quality_grade") or "").strip().upper()
    if raw_qgrade in ("SILVER", "BRONZE", "DEGRADED_MINOR", "DEGRADED_MODERATE", "BLOCKED", "INVALID"):
        reasons.append(f"non_gold_quality_grade:{raw_qgrade}")
    raw_trust_tier = str(meta.get("trust_tier") or "").strip().upper()
    if raw_trust_tier in ("SILVER", "BRONZE", "UNVERIFIED", "INVALID", "REJECTED", "REVIEW"):
        reasons.append(f"non_gold_trust_tier:{raw_trust_tier}")
    raw_dq = meta.get("data_quality_status")
    raw_dq_status = (
        str(raw_dq.get("status") or "").strip().upper()
        if isinstance(raw_dq, Mapping)
        else str(raw_dq or "").strip().upper()
    )
    if raw_dq_status in ("SILVER", "BRONZE", "REVIEW", "REJECTED", "UNLABELLED", "INVALID"):
        reasons.append(f"non_gold_qc_status:{raw_dq_status}")

    # 2. Provenance validation (physical-original only in production; synthetic_fixture ONLY in staging)
    prov_probe = dict(meta)
    if isinstance(meta.get("provenance"), Mapping):
        prov_probe.setdefault("source_provenance", meta["provenance"].get("source_provenance"))
        prov_probe.setdefault("original_source_provenance", meta["provenance"].get("original_source_provenance"))
    src_prov = normalize_source_provenance(prov_probe.get("source_provenance"))
    orig_prov = normalize_source_provenance(prov_probe.get("original_source_provenance"))

    if is_staging and src_prov == SourceProvenance.SYNTHETIC_FIXTURE.value and orig_prov in (
        None,
        SourceProvenance.SYNTHETIC_FIXTURE.value,
    ):
        prov_ok = True
        prov_reason = "staging_synthetic_fixture"
    else:
        prov_ok, prov_reason = is_production_eligible_provenance(
            prov_probe,
            trust_legacy_missing=False,
            allow_non_physical=False,
        )
    if not prov_ok:
        reasons.append(f"ineligible_provenance:{prov_reason}")

    # 2b. Fail-closed prospective worker compatibility quarantine guard:
    #     New prospective worker recordings stay quarantined unless compatibility is
    #     explicitly confirmed out-of-band (never self-attested via QC/GOLD/schedule).
    ep_shift_for_compat = str(
        ep.shift_meta.get("shift_id")
        or ep.manifest_meta.get("shift_id")
        or meta.get("shift_id")
        or ""
    ).strip()
    staging_repack_train_shas: Optional[Iterable[str]] = verified_historical_train_shas
    if (
        staging_repack_train_shas is None
        and is_staging
        and _is_staging_payload(ep)
        and _extract_staging_source_mode(ep) == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
    ):
        staging_repack_train_shas = [
            sha for sha, bkt in historical_index.hash_to_bucket.items() if bkt == "train"
        ]
    compat_ok, compat_reason = evaluate_prospective_worker_compatibility(
        meta,
        raw_tactile_sha256=ep.raw_tactile_sha256,
        active_contact_tactile_sha256=ep.active_contact_tactile_sha256,
        source_archive=ep.source_archive,
        shift_id=ep_shift_for_compat or None,
        trust_legacy_historical=False,
        allow_staging_synthetic_fixture=bool(is_staging),
        hashes_verified_from_content=True,
        extra_authorised_historical_train_raw_shas=staging_repack_train_shas,
        confirmation=worker_compatibility,
    )
    if not compat_ok:
        reasons.append(compat_reason or PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED)

    # 3. Domain & ground-truth label validation (rejects predictions-as-ground-truth)
    domain, canon_label, lbl_errors = _resolve_domain_and_label(meta)
    reasons.extend(lbl_errors)

    # 4. Specimen identity extraction
    parsed_ident: Optional[ParsedSpecimenIdentity] = None
    try:
        parsed_ident = extract_specimen_identity(
            meta,
            recording_domain=domain or "bread",
            episode_id=ep.episode_id,
        )
    except SpecimenIdentityError as exc:
        reasons.append(f"invalid_specimen_identity:{exc}")

    # 5. Historical split exclusion check (NEVER allow historical holdout/val/quarantine/reserved/train
    #    nor any aged re-pinch / sibling slice of a historical loaf or ageing group; NEVER exclude on
    #    bare sequential episode_id alone without matching hash/specimen/loaf/ageing or archive/session scope)
    ep_session_id = _extract_session_or_shift_id(meta, ep.shift_meta, ep.manifest_meta)
    ep_shift_id = str(
        ep.shift_meta.get("shift_id")
        or ep.manifest_meta.get("shift_id")
        or meta.get("shift_id")
        or ""
    ).strip().lower()
    ep_scoped = _canonical_scoped_episode_id(
        episode_id=ep.episode_id,
        source_archive=ep.source_archive,
        npz_rel_path=ep.npz_rel_path,
        session_id=ep_session_id,
        shift_id=ep_shift_id,
    )
    hist_hit = historical_index.lookup(
        raw_tactile_sha256=ep.raw_tactile_sha256,
        active_contact_tactile_sha256=ep.active_contact_tactile_sha256,
        episode_id=ep.episode_id,
        source_archive=ep.source_archive,
        npz_rel_path=ep.npz_rel_path,
        session_id=ep_session_id,
        shift_id=ep_shift_id,
        episode_scope=ep_scoped[0] if ep_scoped is not None else "",
        physical_specimen_id=parsed_ident.physical_specimen_id if parsed_ident else "",
        loaf_group_key=parsed_ident.loaf_group_key if parsed_ident else "",
        ageing_group_key=parsed_ident.ageing_group_key if parsed_ident else "",
    )
    if hist_hit is not None:
        bucket, match_kind = hist_hit
        # In staging mode with explicit hf_historical_train_repack, ONLY canonical historical
        # TRAIN copies are permitted; independent_val, untouched_final_holdout, embargo_buffer,
        # and quarantined_* are ALWAYS hard-blocked in both staging and production.
        staging_repack_train_ok = bool(
            is_staging
            and bucket == "train"
            and _is_staging_payload(ep)
            and _extract_staging_source_mode(ep) == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
        )
        if not staging_repack_train_ok:
            reasons.append(_historical_reason_code(bucket, match_kind))

    # 6. Sensor tensor shape & named-sensor layout check (4 named sensors or explicit native 2F)
    finger_names: List[str] = []
    diag: Dict[str, Any] = {}
    if ep.tactile_taxels.ndim != 4 or ep.resultant_wrench.ndim != 3:
        reasons.append("invalid_tactile_tensor_shape")
    elif ep.tactile_taxels.shape[0] != ep.resultant_wrench.shape[0] or ep.tactile_taxels.shape[1] != ep.resultant_wrench.shape[1]:
        reasons.append("tactile_wrench_shape_mismatch")
    elif ep.tactile_taxels.shape[2] != 85 or ep.tactile_taxels.shape[3] != 3:
        reasons.append(f"invalid_taxel_geometry:{list(ep.tactile_taxels.shape[2:])}")
    else:
        n_ch = int(ep.tactile_taxels.shape[1])
        finger_names, layout_errs = _validate_sensor_layout(meta, n_ch)
        reasons.extend(layout_errs)

        # 7. Standard 11-check episode QC (peak pressure, complete release, saturation, gaps, calibration, etc.)
        # Use calibrated_wrench_n ONLY when physically consistent with constant SoftwareTare offset
        # (matching live worker QC) while keeping raw resultant_wrench for content hashing and
        # hardware saturation rail checks. Spoofed/inconsistent calibrated_wrench_n falls back to raw
        # and appends "calibrated_wrench_inconsistent".
        pre_contact_frames = _extract_pre_contact_frames(meta)
        eval_wrench, used_calibrated_wrench, cal_wrench_reasons = _resolve_eval_wrench(
            ep.resultant_wrench,
            meta,
            finger_names=finger_names,
            pre_contact_frames=pre_contact_frames,
        )
        reasons.extend(cal_wrench_reasons)
        qc_wrench_arg = eval_wrench if used_calibrated_wrench else None
        cal_health = meta.get("calibration_and_sensor_health")
        cal_valid = bool(cal_health.get("calibration_valid", True)) if isinstance(cal_health, Mapping) else True
        if domain == "negative_object" and canon_label is not None:
            qc_res = evaluate_negative_episode_qc(
                negative_label=canon_label,
                timestamps_s=ep.timestamps_s,
                taxels_seq=ep.tactile_taxels,
                wrench_seq=ep.resultant_wrench,
                metrics_seq=ep.contact_metrics,
                qc_wrench_seq=qc_wrench_arg,
                calibration_valid=cal_valid,
                action_type=str(meta.get("exploration_action") or "squeeze"),
                config=qc_config,
            )
        else:
            actual_gt_src = str(
                meta.get("ground_truth_source")
                or meta.get("label_source")
                or meta.get("label_provenance")
                or ""
            ).strip()
            if actual_gt_src.lower() in FORBIDDEN_GT_SOURCES or actual_gt_src.lower() in FORBIDDEN_LABEL_SOURCES:
                qc_gt_src = "unlabelled"
            elif actual_gt_src:
                qc_gt_src = actual_gt_src
            else:
                qc_gt_src = "independent_batch_verification" if canon_label else "unlabelled"
            qc_res = evaluate_episode_qc(
                timestamps_s=ep.timestamps_s,
                taxels_seq=ep.tactile_taxels,
                wrench_seq=ep.resultant_wrench,
                metrics_seq=ep.contact_metrics,
                qc_wrench_seq=qc_wrench_arg,
                ground_truth_label=canon_label,
                ground_truth_source=qc_gt_src,
                calibration_valid=cal_valid,
                action_type=str(meta.get("exploration_action") or "squeeze"),
                config=qc_config,
            )
        diag["episode_qc"] = qc_res.to_dict()
        diag["used_calibrated_wrench"] = bool(used_calibrated_wrench)
        diag["calibrated_wrench_consistent"] = not bool(cal_wrench_reasons)
        diag["pre_contact_frames"] = pre_contact_frames
        for rc in qc_res.reason_codes:
            reasons.append(f"qc:{rc}")
        if qc_res.status != QC_STATUS_GOLD:
            if qc_res.status == QC_STATUS_SILVER:
                reasons.append("non_gold_quality_tier:SILVER")
            elif not qc_res.reason_codes:
                reasons.append(f"qc_status:{qc_res.status}")

        # 8. Per-channel dead-channel / flatline / sensor drift health check
        health_reasons, health_report = _check_channel_health(
            ep.tactile_taxels,
            eval_wrench,
            finger_names,
            meta,
            recording_domain=domain or "bread",
            canonical_label=canon_label,
            raw_wrench=ep.resultant_wrench,
        )
        diag["sensor_health"] = health_report
        reasons.extend(health_reasons)

    unique_reasons = list(dict.fromkeys(reasons))
    return domain, canon_label, parsed_ident, unique_reasons, finger_names, diag


def admit_prospective_cohort(
    *,
    shifts_dir: Union[Path, str, Sequence[Union[Path, str]]],
    hf_revision: str,
    registry_dir: Union[Path, str],
    out_manifest: Optional[Union[Path, str]] = None,
    historical_splits: Optional[Union[Path, str]] = None,
    is_staging: bool = False,
    grouping_level: Optional[str] = None,
    qc_config: Optional[QCConfig] = None,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> AdmissionRunResult:
    """Run idempotent, fail-closed prospective cohort admission and emit a frozen manifest.

    Guarantees:
      - Never accepts ``"main"`` or floating branch names as revision.
      - Never mixes staging and non-staging registries/payloads.
      - In production (``is_staging=False``), unconditionally requires ``historical_splits``
        with verified actual file SHA-256 == ``HISTORICAL_SPLIT_SHA256`` and exact expected
        bucket counts (890/475/440/70/228/136).
      - Never admits historical holdout/val/quarantine/embargo/reserved/train hashes, IDs,
        loaves, or ageing groups into prospective splits.
      - Builds an order-independent two-pass lineage index over the entire batch + registry
        so derivatives ALWAYS link to their parent regardless of scan order.
      - Persists and locks ``grouping_level`` in ``prospective_registry.jsonl`` header on
        creation and unconditionally enforces bakery/batch separation across all runs.
      - Deduplicates exact and active-contact duplicates idempotently (0 new specimens, same fingerprint).
    """
    frozen_rev = validate_manifest_revision(hf_revision, is_staging=bool(is_staging))
    if grouping_level is not None and grouping_level not in VALID_GROUPING_LEVELS:
        raise GroupingInvariantError(
            f"Invalid grouping_level={grouping_level!r}; expected one of {VALID_GROUPING_LEVELS}."
        )

    reg_dir = Path(registry_dir)
    state = load_registry_state(reg_dir)

    # Enforce strict staging isolation at the registry boundary
    if state.initialized and state.is_staging != bool(is_staging):
        raise StagingIsolationError(
            f"Registry {state.registry_path} is locked to is_staging={state.is_staging}, "
            f"refusing run with is_staging={bool(is_staging)}."
        )

    # Enforce locked grouping level on existing registries fail-closed
    if state.initialized:
        if state.grouping_level not in VALID_GROUPING_LEVELS:
            raise GroupingInvariantError(
                f"Registry {state.registry_path} header is missing or has invalid 'grouping_level' "
                f"({state.grouping_level!r}); refusing to proceed without locked grouping invariants."
            )
        if grouping_level is not None and grouping_level != state.grouping_level:
            raise GroupingInvariantError(
                f"Registry {state.registry_path} is locked to grouping_level={state.grouping_level!r}, "
                f"refusing run with grouping_level={grouping_level!r}."
            )
        if state.admitted_records:
            audit_zero_prospective_leakage(
                state.admitted_records,
                enforce_bakery=(state.grouping_level == GROUPING_LEVEL_BAKERY),
                enforce_batch=(
                    state.grouping_level in (GROUPING_LEVEL_BAKERY, GROUPING_LEVEL_PRODUCTION_BATCH)
                ),
            )

    # Discover episode metadata + content-verified hashes without retaining all `.npz`
    # tactile arrays in RAM simultaneously (keeps peak memory O(1) on constrained hosts).
    episodes = discover_shift_episodes(shifts_dir, load_arrays=False)
    cfg = qc_config or QCConfig()

    # Fail-closed staging payload guard BEFORE requiring historical splits or mutating the registry
    if not is_staging:
        for ep in episodes:
            if _is_staging_payload(ep):
                raise StagingIsolationError(
                    f"Staging fixture payload detected ({ep.episode_id} in {ep.source_archive}): "
                    "refusing to mix staging data into a non-staging production registry."
                )

    has_staging_repack = bool(
        is_staging
        and any(_extract_staging_source_mode(ep) == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK for ep in episodes)
    )
    eff_historical_splits = historical_splits
    if eff_historical_splits is None and has_staging_repack:
        default_hist = Path(__file__).resolve().parents[1] / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
        if default_hist.exists():
            eff_historical_splits = default_hist

    # Mandatory canonical historical lock in production AND in staging hf_historical_train_repack mode
    require_canon_hist = (not bool(is_staging)) or has_staging_repack
    if is_staging and not has_staging_repack and eff_historical_splits is not None:
        # Honor canonical SHA check automatically when pointing at the canonical splits file
        hist_p = Path(eff_historical_splits)
        if hist_p.exists() and _sha256_file(hist_p).lower() == HISTORICAL_SPLIT_SHA256:
            require_canon_hist = True
    historical_index = load_historical_split_index(
        eff_historical_splits,
        require_canonical=require_canon_hist,
    )

    now_iso = _utc_now_iso()
    need_write_header = not state.initialized

    # Track baseline specimens BEFORE this run to report exact `new_eligible_specimens`
    prior_bread_specimens: Set[str] = set().union(*state.bread_specimens_by_partition.values())
    prior_neg_specimens: Set[str] = set().union(*state.negative_specimens_by_partition.values())

    # ------------------------------------------------------------------
    # Pass 0: Order-Independent Batch + Registry Lineage & Derivative Index
    # ------------------------------------------------------------------
    # Index EVERY episode in the incoming batch alongside ALL registry records BEFORE
    # evaluating any single episode so derivatives ALWAYS link to their parent regardless
    # of scan/alphabetical order and can never shadow their parent or leak into TRAIN.
    # All episode identities are scoped by (source_archive_or_session_id, episode_id) so
    # sequential per-shift IDs (ep_0001..ep_N) never cross-link unrelated shifts.
    known_by_ep_id: Dict[str, List[_KnownEpisodeInfo]] = defaultdict(list)
    for kinfo in state.known_episodes:
        known_by_ep_id[kinfo.episode_id_lower].append(kinfo)
    all_known_raw_hashes: Set[str] = set(state.seen_raw_hashes)
    all_known_active_hashes: Set[str] = set(state.seen_active_hashes)
    all_known_specimen_ids: Set[str] = set(state.seen_specimen_ids)

    ep_lineage_by_key: Dict[Tuple[str, str, str], LineageRefs] = {}
    ep_is_derivative_candidate: Dict[Tuple[str, str, str], bool] = {}
    ep_meta_scope_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for ep in episodes:
        ep_key = (ep.source_archive, ep.npz_rel_path, ep.episode_id)
        ep_session_id = _extract_session_or_shift_id(ep.meta, ep.shift_meta, ep.manifest_meta)
        ep_shift_id = str(
            ep.shift_meta.get("shift_id")
            or ep.manifest_meta.get("shift_id")
            or ep.meta.get("shift_id")
            or ""
        ).strip().lower()
        ep_scoped_tuple = _canonical_scoped_episode_id(
            episode_id=ep.episode_id,
            source_archive=ep.source_archive,
            npz_rel_path=ep.npz_rel_path,
            session_id=ep_session_id,
            shift_id=ep_shift_id,
        )
        ep_scope_str = ep_scoped_tuple[0] if ep_scoped_tuple is not None else ""
        ep_scope_keys = _episode_scope_keys(
            source_archive=ep.source_archive,
            npz_rel_path=ep.npz_rel_path,
            session_id=ep_session_id,
            shift_id=ep_shift_id,
        )

        if ep.raw_tactile_sha256:
            all_known_raw_hashes.add(ep.raw_tactile_sha256.lower())
        if ep.active_contact_tactile_sha256:
            all_known_active_hashes.add(ep.active_contact_tactile_sha256.lower())

        ep_spec_keys, ep_loaf_keys, ep_age_keys = _normalize_specimen_and_group_keys("", meta=ep.meta)
        own_spec_canon = ""
        if ep_spec_keys:
            all_known_specimen_ids.update(ep_spec_keys)
            bag_like = [k for k in ep_spec_keys if k.count("-") == 3 and "/" not in k and "=" not in k]
            own_spec_canon = sorted(bag_like)[0] if bag_like else sorted(ep_spec_keys)[0]

        if ep.episode_id:
            known_by_ep_id[ep.episode_id.lower()].append(
                _KnownEpisodeInfo(
                    episode_id_lower=ep.episode_id.lower(),
                    episode_scope=ep_scope_str,
                    scope_keys=ep_scope_keys,
                    raw_tactile_sha256=ep.raw_tactile_sha256.lower() if ep.raw_tactile_sha256 else "",
                    active_contact_tactile_sha256=(
                        ep.active_contact_tactile_sha256.lower() if ep.active_contact_tactile_sha256 else ""
                    ),
                    specimen_keys=frozenset(ep_spec_keys),
                    loaf_keys=frozenset(ep_loaf_keys),
                    ageing_keys=frozenset(ep_age_keys),
                )
            )

        lrefs = _extract_lineage_refs(
            ep.meta,
            own_episode_id=ep.episode_id,
            own_raw_sha=ep.raw_tactile_sha256,
            own_active_sha=ep.active_contact_tactile_sha256,
            own_specimen_id=own_spec_canon,
        )
        ep_lineage_by_key[ep_key] = lrefs
        ep_meta_scope_by_key[ep_key] = {
            "session_id": ep_session_id,
            "shift_id": ep_shift_id,
            "scoped_tuple": ep_scoped_tuple,
            "episode_scope": ep_scope_str,
            "scope_keys": ep_scope_keys,
            "spec_keys": ep_spec_keys,
            "loaf_keys": ep_loaf_keys,
            "age_keys": ep_age_keys,
            "own_spec_canon": own_spec_canon,
        }

        src_prov_norm = normalize_source_provenance(ep.meta.get("source_provenance"))
        is_deriv = bool(
            lrefs.has_any
            or ep.meta.get("derived_view")
            or ep.meta.get("is_new_specimen") is False
            or src_prov_norm == SourceProvenance.DERIVED.value
        )
        ep_is_derivative_candidate[ep_key] = is_deriv

    # Sort deterministically, evaluating non-derivative parent episodes BEFORE derivative
    # candidates so a derivative scanned earlier alphabetically can never shadow its parent.
    episodes.sort(
        key=lambda e: (
            1 if ep_is_derivative_candidate[(e.source_archive, e.npz_rel_path, e.episode_id)] else 0,
            e.source_archive,
            e.npz_rel_path,
            e.episode_id,
        )
    )

    # Pass 1: Duplicate detection, order-independent derivative lineage check, and per-recording QC
    decisions_this_run: List[Dict[str, Any]] = []
    passing_candidates: List[Dict[str, Any]] = []

    batch_seen_scoped_ep_ids: Set[Tuple[str, str]] = set(state.seen_scoped_episode_ids)
    batch_seen_scoped_raw_hashes: Dict[Tuple[str, str], Set[str]] = {
        k: set(v) for k, v in state.seen_scoped_episode_raw_hashes.items()
    }
    batch_seen_scoped_active_hashes: Dict[Tuple[str, str], Set[str]] = {
        k: set(v) for k, v in state.seen_scoped_episode_active_hashes.items()
    }
    batch_seen_raw_hashes: Set[str] = set(state.seen_raw_hashes)
    batch_seen_active_hashes: Set[str] = set(state.seen_active_hashes)

    for ep in episodes:
        ep_key = (ep.source_archive, ep.npz_rel_path, ep.episode_id)
        lrefs = ep_lineage_by_key[ep_key]
        sc_info = ep_meta_scope_by_key[ep_key]
        ep_scoped_tuple: Optional[Tuple[str, str]] = sc_info["scoped_tuple"]
        ep_scope_str: str = sc_info["episode_scope"]
        ep_session_id: str = sc_info["session_id"]
        ep_shift_id: str = sc_info["shift_id"]
        ep_scope_keys: Tuple[str, ...] = sc_info["scope_keys"]
        ep_raw_low: str = ep.raw_tactile_sha256.strip().lower() if ep.raw_tactile_sha256 else ""
        ep_active_low: str = (
            ep.active_contact_tactile_sha256.strip().lower() if ep.active_contact_tactile_sha256 else ""
        )

        # 1a. Within-archive/session scoped (source_archive_or_session_id, episode_id) re-upload check.
        #     NEVER treat a bare episode_id from a different shift/archive as a duplicate!
        #     Treat a scoped match as DUPLICATE_SKIPPED ONLY when raw_tactile_sha256 or
        #     active_contact_tactile_sha256 also matches; if the scoped ID collides with
        #     DIFFERENT tactile content (e.g., local shift folder reset restarting at ep_0001),
        #     fail-closed as QUARANTINED (scoped_episode_id_content_conflict) instead of
        #     silently dropping it as DUPLICATE_SKIPPED.
        if ep_scoped_tuple is not None and ep_scoped_tuple in batch_seen_scoped_ep_ids:
            scoped_raws = batch_seen_scoped_raw_hashes.get(ep_scoped_tuple, set())
            scoped_actives = batch_seen_scoped_active_hashes.get(ep_scoped_tuple, set())
            raw_matched = bool(ep_raw_low and ep_raw_low in scoped_raws)
            active_matched = bool(ep_active_low and ep_active_low in scoped_actives)

            if raw_matched or active_matched:
                dup_reasons = ["duplicate_scoped_episode_id"]
                if raw_matched:
                    dup_reasons.append("duplicate_raw_tactile_sha256")
                if active_matched:
                    dup_reasons.append("duplicate_active_contact_tactile_sha256")
                rec = {
                    "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                    "record_type": "episode_decision",
                    "timestamp_utc": now_iso,
                    "hf_revision": frozen_rev,
                    "is_staging": bool(is_staging),
                    "episode_id": ep.episode_id,
                    "episode_scope": ep_scope_str,
                    "session_id": ep_session_id,
                    "shift_id": ep_shift_id,
                    "decision": EligibilityDecision.DUPLICATE_SKIPPED.value,
                    "partition": None,
                    "reason_codes": dup_reasons,
                    "raw_tactile_sha256": ep.raw_tactile_sha256,
                    "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                    "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                    "source_archive": ep.source_archive,
                    "npz_file": ep.npz_rel_path,
                }
                decisions_this_run.append(rec)
                continue

            if ep_raw_low:
                batch_seen_raw_hashes.add(ep_raw_low)
                batch_seen_scoped_raw_hashes.setdefault(ep_scoped_tuple, set()).add(ep_raw_low)
            if ep_active_low:
                batch_seen_active_hashes.add(ep_active_low)
                batch_seen_scoped_active_hashes.setdefault(ep_scoped_tuple, set()).add(ep_active_low)
            rec = {
                "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                "record_type": "episode_decision",
                "timestamp_utc": now_iso,
                "hf_revision": frozen_rev,
                "is_staging": bool(is_staging),
                "episode_id": ep.episode_id,
                "episode_scope": ep_scope_str,
                "session_id": ep_session_id,
                "shift_id": ep_shift_id,
                "decision": EligibilityDecision.QUARANTINED.value,
                "partition": ProspectivePartition.QUARANTINE.value,
                "reason_codes": ["scoped_episode_id_content_conflict"],
                "raw_tactile_sha256": ep.raw_tactile_sha256,
                "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                "source_archive": ep.source_archive,
                "npz_file": ep.npz_rel_path,
            }
            decisions_this_run.append(rec)
            state.quarantined_records.append(rec)
            continue

        # 1b. Order-independent derivative lineage check against the FULL Pass-0 index
        #     (scoped by archive/session OR specimen/hash alignment so bare ep_0012 in a new
        #     shift never cross-links to an unrelated shift's ep_0012)
        deriv_reasons: List[str] = []
        ep_is_staging_repack = bool(
            is_staging
            and _is_staging_payload(ep)
            and _extract_staging_source_mode(ep) == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
        )

        def _is_blocked_hist_hit(hit: Optional[Tuple[str, str]]) -> bool:
            if hit is None:
                return False
            if ep_is_staging_repack and hit[0] == "train":
                return False
            return True

        ep_hist_lineage_aligned = bool(
            _is_blocked_hist_hit(
                historical_index.lookup(
                    raw_tactile_sha256=ep.raw_tactile_sha256,
                    active_contact_tactile_sha256=ep.active_contact_tactile_sha256,
                    physical_specimen_id=sc_info["own_spec_canon"],
                )
            )
            or any(_is_blocked_hist_hit(historical_index.lookup(loaf_group_key=lk)) for lk in sc_info["loaf_keys"])
            or any(_is_blocked_hist_hit(historical_index.lookup(ageing_group_key=ak)) for ak in sc_info["age_keys"])
            or any(_is_blocked_hist_hit(historical_index.lookup(raw_tactile_sha256=sh)) for sh in lrefs.source_raw_hashes)
            or any(_is_blocked_hist_hit(historical_index.lookup(active_contact_tactile_sha256=sah)) for sah in lrefs.source_active_hashes)
            or any(_is_blocked_hist_hit(historical_index.lookup(physical_specimen_id=ssp)) for ssp in lrefs.source_specimen_ids)
        )
        for pid in lrefs.parent_episode_ids:
            pid_l = pid.lower()
            hist_parent_scoped_hit = _is_blocked_hist_hit(
                historical_index.lookup(
                    episode_id=pid,
                    source_archive=ep.source_archive,
                    npz_rel_path=ep.npz_rel_path,
                    session_id=ep_session_id,
                    shift_id=ep_shift_id,
                    episode_scope=ep_scope_str,
                    scope_keys=(*ep_scope_keys, *lrefs.parent_scope_keys),
                )
            )
            hist_parent_aligned_hit = bool(
                ep_hist_lineage_aligned and pid_l in historical_index.episode_id_to_bucket
            )
            known_parent_matched = any(
                _known_parent_matches(
                    parent,
                    ep_scope_keys=ep_scope_keys,
                    ep_canonical_scope=ep_scope_str,
                    parent_scope_hints=lrefs.parent_scope_keys,
                    ep_raw_sha=ep.raw_tactile_sha256,
                    ep_active_sha=ep.active_contact_tactile_sha256,
                    ep_spec_keys=sc_info["spec_keys"],
                    ep_loaf_keys=sc_info["loaf_keys"],
                    ep_age_keys=sc_info["age_keys"],
                    lrefs=lrefs,
                )
                for parent in known_by_ep_id.get(pid_l, ())
                if not (parent.episode_scope == ep_scope_str and parent.episode_id_lower == ep.episode_id.lower())
            )
            if hist_parent_scoped_hit or hist_parent_aligned_hit:
                deriv_reasons.append("historical_derivative_parent_leakage")
            elif known_parent_matched:
                deriv_reasons.append("derivative_parent_episode_leakage")
            elif pid in lrefs.explicit_derived_from_ids:
                deriv_reasons.append("derivative_episode_blocked")
            else:
                deriv_reasons.append("derivative_parent_episode_unlinked_blocked")

        for sh in lrefs.source_raw_hashes:
            if _is_blocked_hist_hit(historical_index.lookup(raw_tactile_sha256=sh)):
                deriv_reasons.append("historical_derivative_source_hash_leakage")
            elif sh in all_known_raw_hashes:
                deriv_reasons.append("derivative_source_hash_leakage")
            else:
                deriv_reasons.append("derivative_source_hash_blocked")

        for sah in lrefs.source_active_hashes:
            if _is_blocked_hist_hit(historical_index.lookup(active_contact_tactile_sha256=sah)):
                deriv_reasons.append("historical_derivative_active_hash_leakage")
            elif sah in all_known_active_hashes:
                deriv_reasons.append("derivative_source_active_hash_leakage")
            else:
                deriv_reasons.append("derivative_source_active_hash_blocked")

        for ssp in lrefs.source_specimen_ids:
            if _is_blocked_hist_hit(historical_index.lookup(physical_specimen_id=ssp)):
                deriv_reasons.append("historical_derivative_specimen_leakage")
            elif ssp in all_known_specimen_ids:
                deriv_reasons.append("derivative_source_specimen_leakage")
            else:
                deriv_reasons.append("derivative_source_specimen_blocked")

        # 1c. Content-hash duplicate check for non-derivative re-uploads
        if not deriv_reasons and not ep_is_derivative_candidate[ep_key]:
            dup_reasons = []
            if ep.raw_tactile_sha256 and ep.raw_tactile_sha256 in batch_seen_raw_hashes:
                dup_reasons.append("duplicate_raw_tactile_sha256")
            if ep.active_contact_tactile_sha256 and ep.active_contact_tactile_sha256 in batch_seen_active_hashes:
                dup_reasons.append("duplicate_active_contact_tactile_sha256")
            if dup_reasons:
                rec = {
                    "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                    "record_type": "episode_decision",
                    "timestamp_utc": now_iso,
                    "hf_revision": frozen_rev,
                    "is_staging": bool(is_staging),
                    "episode_id": ep.episode_id,
                    "episode_scope": ep_scope_str,
                    "session_id": ep_session_id,
                    "shift_id": ep_shift_id,
                    "decision": EligibilityDecision.DUPLICATE_SKIPPED.value,
                    "partition": None,
                    "reason_codes": dup_reasons,
                    "raw_tactile_sha256": ep.raw_tactile_sha256,
                    "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                    "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                    "source_archive": ep.source_archive,
                    "npz_file": ep.npz_rel_path,
                }
                decisions_this_run.append(rec)
                continue

        # 1d. Per-recording QC (lazy-load arrays for this single episode and release immediately)
        ep._load_arrays_from_source()
        try:
            domain, canon_label, parsed_ident, qc_reasons, finger_names, diag = _evaluate_single_episode_qc(
                ep,
                is_staging=bool(is_staging),
                historical_index=historical_index,
                qc_config=cfg,
                worker_compatibility=worker_compatibility,
            )
        finally:
            ep.release_arrays()
        all_reasons = list(dict.fromkeys([*deriv_reasons, *qc_reasons]))

        # Mark seen in batch by scoped (source_archive/session, episode_id) and content hashes
        if ep_scoped_tuple is not None:
            batch_seen_scoped_ep_ids.add(ep_scoped_tuple)
            if ep_raw_low:
                batch_seen_scoped_raw_hashes.setdefault(ep_scoped_tuple, set()).add(ep_raw_low)
            if ep_active_low:
                batch_seen_scoped_active_hashes.setdefault(ep_scoped_tuple, set()).add(ep_active_low)
        if ep_raw_low:
            batch_seen_raw_hashes.add(ep_raw_low)
        if ep_active_low:
            batch_seen_active_hashes.add(ep_active_low)

        if all_reasons or parsed_ident is None or canon_label is None or domain is None:
            rec = {
                "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                "record_type": "episode_decision",
                "timestamp_utc": now_iso,
                "hf_revision": frozen_rev,
                "is_staging": bool(is_staging),
                "episode_id": ep.episode_id,
                "episode_scope": ep_scope_str,
                "session_id": ep_session_id,
                "shift_id": ep_shift_id,
                "decision": EligibilityDecision.QUARANTINED.value,
                "partition": ProspectivePartition.QUARANTINE.value,
                "reason_codes": all_reasons or ["unknown_qc_failure"],
                "recording_domain": domain or "unknown",
                "canonical_label": canon_label,
                "physical_specimen_id": parsed_ident.physical_specimen_id if parsed_ident else None,
                "bakery_id": parsed_ident.bakery_id if parsed_ident else None,
                "production_batch_id": parsed_ident.production_batch_id if parsed_ident else None,
                "raw_tactile_sha256": ep.raw_tactile_sha256,
                "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                "original_source_provenance": normalize_source_provenance(ep.meta.get("original_source_provenance")),
                "finger_names": finger_names,
                "source_archive": ep.source_archive,
                "npz_file": ep.npz_rel_path,
            }
            decisions_this_run.append(rec)
            state.quarantined_records.append(rec)
            continue

        passing_candidates.append(
            {
                "ep": ep,
                "episode_scope": ep_scope_str,
                "session_id": ep_session_id,
                "shift_id": ep_shift_id,
                "domain": domain,
                "canonical_label": canon_label,
                "ident": parsed_ident,
                "lineage_refs": lrefs,
                "finger_names": finger_names,
                "diag": diag,
            }
        )

    # Pass 2: Deterministic Pre-Assigned Partitioning (bread & negative objects separately)
    bread_cands = [c for c in passing_candidates if c["domain"] == "bread"]
    neg_cands = [c for c in passing_candidates if c["domain"] == "negative_object"]

    existing_bakeries: Set[str] = set().union(*state.bread_bakeries_by_partition.values())
    incoming_bakeries: Set[str] = {c["ident"].bakery_id for c in bread_cands}
    all_bakeries = existing_bakeries | incoming_bakeries

    existing_batches: Set[str] = set().union(*state.bread_batches_by_partition.values())
    incoming_batches: Set[str] = {c["ident"].batch_group_key for c in bread_cands}
    all_batches = existing_batches | incoming_batches

    # Lock grouping level on registry creation and enforce it across ALL subsequent runs:
    # - In staging hf_historical_train_repack mode (where each historical TRAIN batch is 1 single
    #   bread class), default to loaf_package (specimen-atomic) grouping so all 6 classes are
    #   present in both TRAIN and DEVELOPMENT_VALIDATION with zero specimen/loaf leakage.
    # - Otherwise: >= 3 bakeries -> "bakery", else >= 3 batches -> "production_batch", else "loaf_package".
    if state.initialized:
        assert state.grouping_level in VALID_GROUPING_LEVELS
        locked_grouping_level = state.grouping_level
    elif grouping_level is not None:
        locked_grouping_level = grouping_level
    elif has_staging_repack:
        locked_grouping_level = GROUPING_LEVEL_LOAF_PACKAGE
    elif len(all_bakeries) >= 3:
        locked_grouping_level = GROUPING_LEVEL_BAKERY
    elif len(all_batches) >= 3:
        locked_grouping_level = GROUPING_LEVEL_PRODUCTION_BATCH
    else:
        locked_grouping_level = GROUPING_LEVEL_LOAF_PACKAGE

    use_bakery_groups = locked_grouping_level == GROUPING_LEVEL_BAKERY
    use_batch_groups = locked_grouping_level == GROUPING_LEVEL_PRODUCTION_BATCH

    new_group_lock_events: List[Dict[str, Any]] = []

    def _partition_domain_candidates(
        cands: List[Dict[str, Any]],
        *,
        domain: str,
        inc_bakery: bool,
        inc_batch: bool,
    ) -> None:
        if not cands:
            return

        # Build connected components across all symmetric anti-leakage & lineage keys
        keyed_items: List[Tuple[int, List[str]]] = []
        for idx, c in enumerate(cands):
            ep_c: DiscoveredEpisode = c["ep"]
            keys = _identity_lock_keys(
                c["ident"],
                include_bakery=inc_bakery,
                include_batch=inc_batch,
                episode_id=ep_c.episode_id,
                episode_scope=c["episode_scope"],
                raw_tactile_sha256=ep_c.raw_tactile_sha256,
                active_contact_tactile_sha256=ep_c.active_contact_tactile_sha256,
                lineage_refs=c["lineage_refs"],
            )
            c["bound_keys"] = keys
            keyed_items.append((idx, keys))

        components = _build_union_components(keyed_items)

        # Resolve already-locked components vs new unassigned components
        unassigned_comp_map: Dict[str, List[int]] = {}
        unassigned_weights: Dict[str, int] = {}
        resolved_comp_partition: Dict[int, Tuple[Optional[str], str, List[str]]] = {}

        for comp_idx, member_indices in enumerate(components):
            comp_keys: Set[str] = set()
            for mi in member_indices:
                comp_keys.update(cands[mi]["bound_keys"])

            # Check if ANY bound key is already locked in the append-only registry
            locked_parts: Set[str] = set()
            for k in comp_keys:
                p = state.key_to_partition.get(k)
                if p is not None:
                    locked_parts.add(p)

            # Canonical deterministic group key for this component
            if domain == "bread":
                if inc_bakery:
                    primary_keys = sorted({cands[mi]["ident"].bakery_group_key for mi in member_indices})
                elif inc_batch:
                    primary_keys = sorted({f"batch:{cands[mi]['ident'].batch_group_key}" for mi in member_indices})
                else:
                    primary_keys = sorted({f"loaf:{cands[mi]['ident'].loaf_group_key}" for mi in member_indices})
                gkey = primary_keys[0] if len(primary_keys) == 1 else f"merged:{'+'.join(primary_keys)}"
            else:
                primary_keys = sorted({f"neg_specimen:{cands[mi]['ident'].physical_specimen_id}" for mi in member_indices})
                gkey = primary_keys[0]

            if len(locked_parts) > 1:
                # Fail-closed: component bridges two conflicting already-locked partitions -> quarantine
                resolved_comp_partition[comp_idx] = (
                    None,
                    gkey,
                    [f"cross_partition_group_conflict:{','.join(sorted(locked_parts))}"],
                )
            elif len(locked_parts) == 1:
                locked_p = next(iter(locked_parts))
                resolved_comp_partition[comp_idx] = (locked_p, gkey, [])
                # Record newly linked keys under the same immutable partition
                new_keys = sorted(k for k in comp_keys if k not in state.key_to_partition)
                if new_keys or gkey not in state.group_to_partition:
                    for k in new_keys:
                        state.key_to_partition[k] = locked_p
                    state.group_to_partition[gkey] = locked_p
                    new_group_lock_events.append(
                        {
                            "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                            "record_type": "group_assignment",
                            "timestamp_utc": now_iso,
                            "hf_revision": frozen_rev,
                            "is_staging": bool(is_staging),
                            "recording_domain": domain,
                            "group_key": gkey,
                            "partition": locked_p,
                            "bound_keys": sorted(comp_keys),
                            "assignment_source": "inherited_immutable_lock",
                        }
                    )
            else:
                unassigned_comp_map[gkey] = member_indices
                unique_specs = {cands[mi]["ident"].physical_specimen_id for mi in member_indices}
                unassigned_weights[gkey] = max(1, len(unique_specs))
                resolved_comp_partition[comp_idx] = ("__PENDING__", gkey, [])

        # Assign all unassigned components deterministically
        if unassigned_weights:
            if domain == "bread":
                existing_counts = {
                    p: len(state.bread_specimens_by_partition[p]) for p in ADMITTED_PARTITIONS
                }
                # Check whether an unseen bakery / batch is already reserved in LOCKED_FINAL_EVALUATION
                train_dev_bakeries = (
                    state.bread_bakeries_by_partition[ProspectivePartition.TRAIN.value]
                    | state.bread_bakeries_by_partition[ProspectivePartition.DEVELOPMENT_VALIDATION.value]
                )
                unseen_final_bakeries = (
                    state.bread_bakeries_by_partition[ProspectivePartition.LOCKED_FINAL_EVALUATION.value]
                    - train_dev_bakeries
                )
                train_dev_batches = (
                    state.bread_batches_by_partition[ProspectivePartition.TRAIN.value]
                    | state.bread_batches_by_partition[ProspectivePartition.DEVELOPMENT_VALIDATION.value]
                )
                unseen_final_batches = (
                    state.bread_batches_by_partition[ProspectivePartition.LOCKED_FINAL_EVALUATION.value]
                    - train_dev_batches
                )
                need_final = (
                    (inc_bakery and len(unseen_final_bakeries) == 0)
                    or (inc_batch and len(unseen_final_batches) == 0)
                    or (existing_counts[ProspectivePartition.LOCKED_FINAL_EVALUATION.value] == 0)
                )
                need_dev = existing_counts[ProspectivePartition.DEVELOPMENT_VALIDATION.value] == 0
            else:
                existing_counts = {
                    p: len(state.negative_specimens_by_partition[p]) for p in ADMITTED_PARTITIONS
                }
                need_final = existing_counts[ProspectivePartition.LOCKED_FINAL_EVALUATION.value] == 0
                need_dev = existing_counts[ProspectivePartition.DEVELOPMENT_VALIDATION.value] == 0

            new_assignments = _assign_groups_deterministically(
                unassigned_group_weights=unassigned_weights,
                existing_counts=existing_counts,
                reserve_unseen_for_final=need_final,
                reserve_unseen_for_dev=need_dev,
            )

            for gkey, part in sorted(new_assignments.items()):
                member_indices = unassigned_comp_map[gkey]
                comp_keys_set: Set[str] = set()
                for mi in member_indices:
                    comp_keys_set.update(cands[mi]["bound_keys"])
                state.group_to_partition[gkey] = part
                for k in comp_keys_set:
                    state.key_to_partition[k] = part
                new_group_lock_events.append(
                    {
                        "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                        "record_type": "group_assignment",
                        "timestamp_utc": now_iso,
                        "hf_revision": frozen_rev,
                        "is_staging": bool(is_staging),
                        "recording_domain": domain,
                        "group_key": gkey,
                        "partition": part,
                        "bound_keys": sorted(comp_keys_set),
                        "assignment_source": "deterministic_preassigned_policy",
                    }
                )
        else:
            new_assignments = {}

        # Emit episode decisions for every member
        for comp_idx, member_indices in enumerate(components):
            part_or_flag, gkey, conflict_reasons = resolved_comp_partition[comp_idx]
            part = new_assignments.get(gkey) if part_or_flag == "__PENDING__" else part_or_flag
            for mi in member_indices:
                c = cands[mi]
                ep: DiscoveredEpisode = c["ep"]
                ident: ParsedSpecimenIdentity = c["ident"]
                if part is None or conflict_reasons:
                    rec = {
                        "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                        "record_type": "episode_decision",
                        "timestamp_utc": now_iso,
                        "hf_revision": frozen_rev,
                        "is_staging": bool(is_staging),
                        "episode_id": ep.episode_id,
                        "episode_scope": c["episode_scope"],
                        "session_id": c["session_id"],
                        "shift_id": c["shift_id"],
                        "decision": EligibilityDecision.QUARANTINED.value,
                        "partition": ProspectivePartition.QUARANTINE.value,
                        "reason_codes": conflict_reasons or ["partition_assignment_failed"],
                        "recording_domain": domain,
                        "canonical_label": c["canonical_label"],
                        "physical_specimen_id": ident.physical_specimen_id,
                        "bakery_id": ident.bakery_id,
                        "production_batch_id": ident.production_batch_id,
                        "raw_tactile_sha256": ep.raw_tactile_sha256,
                        "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                        "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                        "source_archive": ep.source_archive,
                        "npz_file": ep.npz_rel_path,
                    }
                    decisions_this_run.append(rec)
                    state.quarantined_records.append(rec)
                    continue

                decision_val = PARTITION_TO_DECISION[part]
                rec = {
                    "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                    "record_type": "episode_decision",
                    "timestamp_utc": now_iso,
                    "hf_revision": frozen_rev,
                    "is_staging": bool(is_staging),
                    "episode_id": ep.episode_id,
                    "episode_scope": c["episode_scope"],
                    "session_id": c["session_id"],
                    "shift_id": c["shift_id"],
                    "decision": decision_val,
                    "partition": part,
                    "reason_codes": [],
                    "recording_domain": domain,
                    "canonical_label": c["canonical_label"],
                    "group_key": gkey,
                    "bound_keys": c["bound_keys"],
                    "physical_specimen_id": ident.physical_specimen_id,
                    "bakery_id": ident.bakery_id,
                    "production_batch_id": ident.production_batch_id,
                    "pack_id": ident.pack_id,
                    "loaf_id": ident.loaf_id,
                    "slice_id": ident.slice_id,
                    "age_hours": ident.age_hours,
                    "pinch_index": ident.pinch_index,
                    "loaf_group_key": ident.loaf_group_key,
                    "batch_group_key": ident.batch_group_key,
                    "bakery_group_key": ident.bakery_group_key,
                    "ageing_group_key": ident.ageing_group_key,
                    "raw_tactile_sha256": ep.raw_tactile_sha256,
                    "active_contact_tactile_sha256": ep.active_contact_tactile_sha256,
                    "source_provenance": normalize_source_provenance(ep.meta.get("source_provenance")),
                    "original_source_provenance": normalize_source_provenance(ep.meta.get("original_source_provenance")),
                    "ground_truth_source": str(
                        ep.meta.get("ground_truth_source") or ep.meta.get("label_source") or ""
                    ),
                    "finger_names": c["finger_names"],
                    "source_archive": ep.source_archive,
                    "npz_file": ep.npz_rel_path,
                    "staging_source_mode": _extract_staging_source_mode(ep) or None,
                    "staging_source_provenance": (
                        dict(ep.meta["staging_source_provenance"])
                        if isinstance(ep.meta.get("staging_source_provenance"), Mapping)
                        else None
                    ),
                }
                decisions_this_run.append(rec)
                state.admitted_records.append(rec)
                if domain == "negative_object":
                    state.negative_specimens_by_partition[part].add(ident.physical_specimen_id)
                else:
                    state.bread_specimens_by_partition[part].add(ident.physical_specimen_id)
                    state.bread_bakeries_by_partition[part].add(ident.bakery_id)
                    state.bread_batches_by_partition[part].add(ident.batch_group_key)

    _partition_domain_candidates(
        bread_cands,
        domain="bread",
        inc_bakery=use_bakery_groups,
        inc_batch=use_batch_groups,
    )
    _partition_domain_candidates(
        neg_cands,
        domain="negative_object",
        inc_bakery=False,
        inc_batch=False,
    )

    # Pass 3: Fail-closed zero-leakage assertion BEFORE writing to append-only registry
    # Unconditionally audit bakery separation when locked grouping_level == 'bakery',
    # and batch separation when locked grouping_level in ('bakery', 'production_batch').
    leakage_audit = audit_zero_prospective_leakage(
        state.admitted_records,
        enforce_bakery=(locked_grouping_level == GROUPING_LEVEL_BAKERY),
        enforce_batch=(
            locked_grouping_level in (GROUPING_LEVEL_BAKERY, GROUPING_LEVEL_PRODUCTION_BATCH)
        ),
    )

    # Pass 4: Compute immutable dataset fingerprint & manifest statistics
    dataset_fp = compute_dataset_fingerprint(state.admitted_records)
    fp12 = dataset_fp[:12]
    rev_tag = frozen_rev[:12] if _HEX40_RE.match(frozen_rev) else re.sub(r"[^A-Za-z0-9._-]+", "_", frozen_rev)
    canonical_manifest_name = f"prospective_manifest_{rev_tag}_{fp12}.json"

    new_admitted_this_run = [
        r for r in decisions_this_run
        if r["decision"] in (
            EligibilityDecision.ADMITTED_TRAIN.value,
            EligibilityDecision.ADMITTED_DEV_VAL.value,
            EligibilityDecision.ADMITTED_LOCKED_FINAL_EVAL.value,
        )
    ]
    dup_skipped_this_run = [
        r for r in decisions_this_run if r["decision"] == EligibilityDecision.DUPLICATE_SKIPPED.value
    ]
    quarantined_this_run = [
        r for r in decisions_this_run if r["decision"] == EligibilityDecision.QUARANTINED.value
    ]

    all_bread_specs: Set[str] = set().union(*state.bread_specimens_by_partition.values())
    all_neg_specs: Set[str] = set().union(*state.negative_specimens_by_partition.values())
    new_bread_specs = all_bread_specs - prior_bread_specimens
    new_neg_specs = all_neg_specs - prior_neg_specimens

    # Build per-partition summaries
    partitions_summary: Dict[str, Any] = {}
    for p in ADMITTED_PARTITIONS:
        p_all = [r for r in state.admitted_records if r["partition"] == p]
        p_new = [r for r in new_admitted_this_run if r["partition"] == p]

        p_bread_all = [r for r in p_all if r["recording_domain"] == "bread"]
        p_neg_all = [r for r in p_all if r["recording_domain"] == "negative_object"]

        bread_specs_by_cls: Dict[str, Set[str]] = defaultdict(set)
        bread_eps_by_cls: Counter[str] = Counter()
        for r in p_bread_all:
            cls = str(r["canonical_label"])
            bread_specs_by_cls[cls].add(str(r["physical_specimen_id"]))
            bread_eps_by_cls[cls] += 1

        new_bread_specs_by_cls: Dict[str, Set[str]] = defaultdict(set)
        for r in p_new:
            if r["recording_domain"] == "bread" and str(r["physical_specimen_id"]) in new_bread_specs:
                new_bread_specs_by_cls[str(r["canonical_label"])].add(str(r["physical_specimen_id"]))

        neg_specs_by_cls: Dict[str, Set[str]] = defaultdict(set)
        neg_eps_by_cls: Counter[str] = Counter()
        for r in p_neg_all:
            cls = str(r["canonical_label"])
            neg_specs_by_cls[cls].add(str(r["physical_specimen_id"]))
            neg_eps_by_cls[cls] += 1

        p_bread_specs_total = state.bread_specimens_by_partition[p]
        p_neg_specs_total = state.negative_specimens_by_partition[p]
        p_bread_specs_new = p_bread_specs_total & new_bread_specs
        p_neg_specs_new = p_neg_specs_total & new_neg_specs

        partitions_summary[p] = {
            "total_episodes": len(p_all),
            "new_episodes": len(p_new),
            "bread_episodes": len(p_bread_all),
            "negative_episodes": len(p_neg_all),
            "total_physical_specimens": len(p_bread_specs_total) + len(p_neg_specs_total),
            "new_physical_specimens": len(p_bread_specs_new) + len(p_neg_specs_new),
            "bread_physical_specimens": len(p_bread_specs_total),
            "new_bread_physical_specimens": len(p_bread_specs_new),
            "negative_physical_specimens": len(p_neg_specs_total),
            "new_negative_physical_specimens": len(p_neg_specs_new),
            "bread_specimens_by_class": {
                cls: len(bread_specs_by_cls.get(cls, set())) for cls in BREAD_CLASSES_6
            },
            "new_bread_specimens_by_class": {
                cls: len(new_bread_specs_by_cls.get(cls, set())) for cls in BREAD_CLASSES_6
            },
            "bread_episodes_by_class": {
                cls: int(bread_eps_by_cls.get(cls, 0)) for cls in BREAD_CLASSES_6
            },
            "negative_specimens_by_class": {
                cls: len(s) for cls, s in sorted(neg_specs_by_cls.items())
            },
            "negative_episodes_by_class": dict(sorted(neg_eps_by_cls.items())),
            "bakeries": sorted(state.bread_bakeries_by_partition[p]),
            "batches": sorted(state.bread_batches_by_partition[p]),
            "group_keys": sorted({str(r["group_key"]) for r in p_all if r.get("group_key")}),
        }

    # External generalisation reservation summary
    tr_dev_bks = (
        state.bread_bakeries_by_partition[ProspectivePartition.TRAIN.value]
        | state.bread_bakeries_by_partition[ProspectivePartition.DEVELOPMENT_VALIDATION.value]
    )
    unseen_eval_bakeries = sorted(
        state.bread_bakeries_by_partition[ProspectivePartition.LOCKED_FINAL_EVALUATION.value] - tr_dev_bks
    )
    tr_dev_bts = (
        state.bread_batches_by_partition[ProspectivePartition.TRAIN.value]
        | state.bread_batches_by_partition[ProspectivePartition.DEVELOPMENT_VALIDATION.value]
    )
    unseen_eval_batches = sorted(
        state.bread_batches_by_partition[ProspectivePartition.LOCKED_FINAL_EVALUATION.value] - tr_dev_bts
    )

    # Quarantine reason breakdown (this run & cumulative)
    q_this_run: Counter[str] = Counter()
    for r in quarantined_this_run:
        for rc in r.get("reason_codes") or ():
            q_this_run[str(rc)] += 1
    q_cumulative: Counter[str] = Counter()
    for r in state.quarantined_records:
        for rc in r.get("reason_codes") or ():
            q_cumulative[str(rc)] += 1

    historical_excluded_this_run = sum(
        1
        for r in quarantined_this_run
        if any(str(rc).startswith("historical_") for rc in (r.get("reason_codes") or ()))
    )
    historical_excluded_cumulative = sum(
        1
        for r in state.quarantined_records
        if any(str(rc).startswith("historical_") for rc in (r.get("reason_codes") or ()))
    )

    # Append durable registry records (header on creation + group locks + episode decisions + cohort summary)
    reg_dir.mkdir(parents=True, exist_ok=True)
    if need_write_header:
        _append_jsonl_durable(
            state.registry_path,
            {
                "schema": PROSPECTIVE_REGISTRY_SCHEMA,
                "record_type": "registry_header",
                "created_at_utc": now_iso,
                "is_staging": bool(is_staging),
                "grouping_level": locked_grouping_level,
                "bread_grouping_granularity": locked_grouping_level,
                "historical_hf_revision": HISTORICAL_HF_REVISION,
                "historical_split_sha256": HISTORICAL_SPLIT_SHA256,
            },
        )
        state.initialized = True
        state.is_staging = bool(is_staging)
        state.grouping_level = locked_grouping_level

    for ev in new_group_lock_events:
        _append_jsonl_durable(state.registry_path, ev)
    for dec in decisions_this_run:
        _append_jsonl_durable(state.registry_path, dec)
    _append_jsonl_durable(
        state.registry_path,
        {
            "schema": PROSPECTIVE_REGISTRY_SCHEMA,
            "record_type": "cohort",
            "timestamp_utc": now_iso,
            "hf_revision": frozen_rev,
            "is_staging": bool(is_staging),
            "grouping_level": locked_grouping_level,
            "shifts_dir": (
                [str(p) for p in shifts_dir]
                if isinstance(shifts_dir, (list, tuple))
                else str(shifts_dir)
            ),
            "dataset_fingerprint": dataset_fp,
            "canonical_manifest_filename": canonical_manifest_name,
            "discovered_episodes": len(episodes),
            "new_admitted_episodes": len(new_admitted_this_run),
            "duplicate_skipped_episodes": len(dup_skipped_this_run),
            "quarantined_episodes": len(quarantined_this_run),
            "new_eligible_specimens": len(new_bread_specs) + len(new_neg_specs),
            "new_eligible_bread_specimens": len(new_bread_specs),
            "new_eligible_negative_specimens": len(new_neg_specs),
            "total_eligible_specimens": len(all_bread_specs) + len(all_neg_specs),
            "total_eligible_bread_specimens": len(all_bread_specs),
            "total_eligible_negative_specimens": len(all_neg_specs),
        },
    )

    # Build frozen prospective training manifest
    admitted_episode_entries = sorted(
        (
            {
                "episode_id": str(r["episode_id"]),
                "physical_specimen_id": str(r["physical_specimen_id"]),
                "group_key": str(r.get("group_key") or ""),
                "partition": str(r["partition"]),
                "recording_domain": str(r["recording_domain"]),
                "canonical_label": str(r["canonical_label"]),
                "raw_tactile_sha256": str(r["raw_tactile_sha256"]),
                "active_contact_tactile_sha256": str(r.get("active_contact_tactile_sha256") or ""),
                "bakery_id": str(r.get("bakery_id") or ""),
                "production_batch_id": str(r.get("production_batch_id") or ""),
                "pack_id": str(r.get("pack_id") or ""),
                "loaf_id": str(r.get("loaf_id") or ""),
                "age_hours": (None if r.get("age_hours") is None else float(r["age_hours"])),
                "storage_duration_hours": (None if r.get("age_hours") is None else float(r["age_hours"])),
                "pinch_index": int(r.get("pinch_index", 1)),
                "finger_names": list(r.get("finger_names") or []),
                "source_provenance": r.get("source_provenance"),
                "source_archive": str(r.get("source_archive") or ""),
                "npz_file": str(r.get("npz_file") or ""),
                "hf_revision": str(r.get("hf_revision") or frozen_rev),
                **(
                    {"staging_source_mode": str(r["staging_source_mode"])}
                    if r.get("staging_source_mode")
                    else {}
                ),
                **(
                    {"staging_source_provenance": dict(r["staging_source_provenance"])}
                    if isinstance(r.get("staging_source_provenance"), Mapping)
                    else {}
                ),
            }
            for r in state.admitted_records
        ),
        key=lambda x: (x["episode_id"], x["raw_tactile_sha256"]),
    )

    admitted_staging_modes = sorted(
        {str(r.get("staging_source_mode") or "").strip() for r in state.admitted_records if r.get("staging_source_mode")}
    )
    eff_manifest_staging_mode = (
        admitted_staging_modes[0]
        if is_staging and len(admitted_staging_modes) == 1
        else (STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK if has_staging_repack else None)
    )
    hist_guard_active = bool(historical_index.source_path is not None)
    hist_guard_mode = (
        HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY if is_staging else HISTORICAL_GUARD_MODE_PRODUCTION
    )

    manifest: Dict[str, Any] = {
        "schema": PROSPECTIVE_MANIFEST_SCHEMA,
        "created_at_utc": now_iso,
        "hf_revision": frozen_rev,
        "is_staging": bool(is_staging),
        **(
            {"staging_source_mode": eff_manifest_staging_mode}
            if eff_manifest_staging_mode
            else {}
        ),
        "dataset_fingerprint": dataset_fp,
        "dataset_fingerprint_12": fp12,
        "canonical_manifest_filename": canonical_manifest_name,
        "worker_compatibility_confirmation": (
            worker_compatibility.to_audit_dict() if worker_compatibility is not None else None
        ),
        "registry_path": str(state.registry_path),
        "historical_guard": {
            "historical_guard_active": hist_guard_active,
            "historical_guard_mode": hist_guard_mode,
            "historical_hf_revision": HISTORICAL_HF_REVISION,
            "canonical_historical_split_sha256": HISTORICAL_SPLIT_SHA256,
            "historical_expected_counts": dict(HISTORICAL_EXPECTED_COUNTS),
            "historical_splits_path": historical_index.source_path,
            "historical_splits_sha256": historical_index.file_sha256,
            "matches_canonical_historical_split_sha256": historical_index.matches_canonical_sha256,
            "matches_expected_historical_counts": historical_index.matches_expected_counts,
            "historical_loaded_bucket_counts": dict(sorted(historical_index.bucket_counts.items())),
            "historical_excluded_this_run": historical_excluded_this_run,
            "historical_excluded_cumulative": historical_excluded_cumulative,
        },
        "new_eligible_specimens": len(new_bread_specs) + len(new_neg_specs),
        "new_eligible_bread_specimens": len(new_bread_specs),
        "new_eligible_negative_specimens": len(new_neg_specs),
        "total_eligible_specimens": len(all_bread_specs) + len(all_neg_specs),
        "total_eligible_bread_specimens": len(all_bread_specs),
        "total_eligible_negative_specimens": len(all_neg_specs),
        "discovered_episodes_this_run": len(episodes),
        "new_admitted_episodes": len(new_admitted_this_run),
        "duplicate_skipped_episodes": len(dup_skipped_this_run),
        "quarantined_episodes_this_run": len(quarantined_this_run),
        "total_admitted_episodes": len(state.admitted_records),
        "total_quarantined_episodes": len(state.quarantined_records),
        "partition_policy": {
            "target_ratios": dict(TARGET_PARTITION_RATIOS),
            "grouping_level": locked_grouping_level,
            "bread_grouping_granularity": locked_grouping_level,
            "locked_in_registry_header": True,
            "immutable_once_assigned": True,
            "preassigned_before_model_evaluation": True,
        },
        "external_generalisation_check": {
            "total_bakeries": len(all_bakeries),
            "total_batches": len(all_batches),
            "unseen_eval_bakeries": unseen_eval_bakeries,
            "unseen_eval_batches": unseen_eval_batches,
            "reserved_unseen_bakery_or_batch": bool(unseen_eval_bakeries or unseen_eval_batches),
        },
        "partitions": partitions_summary,
        "quarantine_reason_breakdown": {
            "this_run": dict(sorted(q_this_run.items())),
            "cumulative": dict(sorted(q_cumulative.items())),
        },
        "leakage_audit": leakage_audit,
        "admitted_episodes": admitted_episode_entries,
    }

    # Resolve output manifest path and write atomically
    manifest_path: Path
    if out_manifest is None:
        manifest_path = reg_dir / canonical_manifest_name
    else:
        om = Path(out_manifest)
        if om.suffix.lower() == ".json":
            manifest_path = om
        else:
            om.mkdir(parents=True, exist_ok=True)
            manifest_path = om / canonical_manifest_name

    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=False) + "\n")

    return AdmissionRunResult(
        manifest=manifest,
        manifest_path=manifest_path,
        registry_path=state.registry_path,
        decisions_this_run=decisions_this_run,
    )
