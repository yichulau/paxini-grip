"""Durable Continuous Learning Pipeline (CLP) training queue, auto-fallback compute router,
deterministic trigger evaluator, crash/disconnect recovery, and YC §11-12 dashboard writer.

Design guarantees:
- Atomic persistence (`temp + flush + fsync + os.replace`) protected by cross-platform file locking
  (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows).
- Exact 40-char hexadecimal HF dataset commit SHA pinning (rejects literal `'main'` or branches).
- Deterministic dataset fingerprinting invariant to duplicate uploads, archive order, and timestamps.
- Strict trigger gating: minimum new independent physical specimens, class/domain coverage,
  dev-val holdout capacity, zero integrity failures, and zero duplicate fingerprints.
- Auto-fallback compute routing: `colab_gpu` -> `mac_studio_mps` -> `mac_studio_cpu` -> `WAITING_FOR_GPU`
  (with explicit escalation flag when all targets are unavailable or overloaded).
- Deterministic crash/disconnect recovery preserving `run_id` and `checkpoint_path`.
- Candidate-only execution metadata (never disables worker collection-only protections and never
  auto-promotes champion production models).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from paxini_grip.episode_qc import (
    SourceProvenance,
    is_production_eligible_provenance,
    normalize_source_provenance,
)

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:
    msvcrt = None  # type: ignore[assignment]

CLP_QUEUE_SCHEMA = "paxini_clp_queue_v1"
CLP_DASHBOARD_SCHEMA = "paxini_clp_dashboard_v1"

HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
FORBIDDEN_REVISION_REFS = frozenset({"main", "master", "head", "latest", "origin/main", "origin/master"})


class JobState(str, Enum):
    """Lifecycle states for a durable CLP training job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_FOR_GPU = "WAITING_FOR_GPU"
    COMPLETED = "COMPLETED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    REJECTED = "REJECTED"
    SUPERSEDED = "SUPERSEDED"


VALID_JOB_STATES: Tuple[str, ...] = tuple(s.value for s in JobState)
ACTIVE_OR_QUEUED_STATES: frozenset[str] = frozenset(
    {JobState.PENDING.value, JobState.RUNNING.value, JobState.WAITING_FOR_GPU.value}
)
TERMINAL_STATES: frozenset[str] = frozenset(
    {JobState.COMPLETED.value, JobState.REJECTED.value, JobState.SUPERSEDED.value}
)

EXCLUDED_EVAL_SPLITS: frozenset[str] = frozenset(
    {
        "holdout",
        "test",
        "locked_final_evaluation",
        "untouched_final_holdout",
    }
)
DEV_VAL_SPLITS: frozenset[str] = frozenset({"dev_val", "val", "validation", "dev"})
PLACEHOLDER_DOMAINS: frozenset[str] = frozenset(
    {"", "default", "unknown", "none", "null", "n/a", "na", "unassigned"}
)


def is_real_domain(domain: Optional[str]) -> bool:
    """Return True only when ``domain`` identifies a real domain/bakery/collector."""
    norm = str(domain or "").strip().lower()
    return norm not in PLACEHOLDER_DOMAINS


class ComputeTarget(str, Enum):
    """Supported compute backends in fallback priority order."""

    COLAB_GPU = "colab_gpu"
    MAC_STUDIO_MPS = "mac_studio_mps"
    MAC_STUDIO_CPU = "mac_studio_cpu"
    NONE = "none"


VALID_COMPUTE_TARGETS: Tuple[str, ...] = (
    ComputeTarget.COLAB_GPU.value,
    ComputeTarget.MAC_STUDIO_MPS.value,
    ComputeTarget.MAC_STUDIO_CPU.value,
    ComputeTarget.NONE.value,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_utc_iso(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def validate_hf_revision(revision: str) -> str:
    """Validate and normalize an exact 40-char hexadecimal HF commit SHA.

    Explicitly rejects literal ``'main'`` and any branch/tag/short-SHA reference so
    training runs are strictly reproducible against an immutable dataset commit.
    """
    if not isinstance(revision, str):
        raise ValueError("hf_revision must be a 40-character hexadecimal commit SHA string")
    cleaned = revision.strip()
    if not cleaned:
        raise ValueError("hf_revision cannot be empty; expected an exact 40-char HF commit SHA")
    if cleaned.lower() in FORBIDDEN_REVISION_REFS:
        raise ValueError(
            f"Refusing mutable hf_revision {cleaned!r}; resolve and pin an exact 40-char HF commit SHA"
        )
    if not HEX40_RE.match(cleaned):
        raise ValueError(
            f"Invalid hf_revision {cleaned!r}; expected an exact 40-character hexadecimal HF commit SHA"
        )
    return cleaned.lower()


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Atomically write JSON to ``path`` via sibling temp file + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{nonce}")
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        # Best-effort directory fsync for crash durability on POSIX filesystems.
        try:
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


_MSVCRT_LOCK_CONTENTION_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EDEADLK", None),
        getattr(errno, "EDEADLOCK", None),
    )
    if e is not None
)
_WIN_LOCK_CONTENTION_WINERRORS = frozenset({32, 33})


def _is_msvcrt_lock_contention(exc: OSError) -> bool:
    if isinstance(exc, (PermissionError, BlockingIOError)):
        return True
    if exc.errno in _MSVCRT_LOCK_CONTENTION_ERRNOS:
        return True
    winerr = getattr(exc, "winerror", None)
    if winerr in _WIN_LOCK_CONTENTION_WINERRORS:
        return True
    return False


def _acquire_msvcrt_lock(
    fd: int,
    lock_path: Path,
    *,
    blocking: bool,
    timeout_s: float,
) -> None:
    assert msvcrt is not None
    deadline = time.monotonic() + max(float(timeout_s), 0.0)
    sleep_s = 0.005
    while True:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if not _is_msvcrt_lock_contention(exc):
                raise
            if not blocking:
                raise BlockingIOError(errno.EAGAIN, f"Lock already held: {lock_path}") from exc
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out after {timeout_s}s waiting for file lock: {lock_path}"
                ) from exc
            time.sleep(min(sleep_s, remaining))
            sleep_s = min(sleep_s * 1.5, 0.05)


@contextmanager
def file_lock(
    lock_path: Path | str,
    *,
    blocking: bool = True,
    timeout_s: float = 30.0,
) -> Iterator[int]:
    """Acquire an exclusive cross-platform file lock on ``lock_path``.

    Uses POSIX ``fcntl.flock`` when available and falls back to Windows
    ``msvcrt.locking`` (with a bounded retry/timeout loop for ``blocking=True``,
    ``BlockingIOError`` on contention when ``blocking=False``, and ``LK_UNLCK``
    release in ``finally``).
    """
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o640)
    try:
        if fcntl is not None:
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            fcntl.flock(fd, flags)
            try:
                yield fd
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        elif msvcrt is not None:
            _acquire_msvcrt_lock(fd, lp, blocking=blocking, timeout_s=timeout_s)
            try:
                yield fd
            finally:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            raise RuntimeError(
                "No supported file locking backend available (neither fcntl nor msvcrt)"
            )
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Deterministic Dataset Fingerprinting & Trigger Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EligibleSpecimenRecord:
    """Canonical representation of an eligible physical specimen for trigger & fingerprint math.

    Timestamps, archive filenames, and upload paths are intentionally excluded so
    duplicate uploads and timestamp-only metadata changes never alter the fingerprint.
    """

    specimen_id: str
    class_label: str
    domain: str
    content_hashes: Tuple[str, ...] = ()
    split: str = "train"
    provenance: str = SourceProvenance.ORIGINAL_PHYSICAL.value
    original_source_provenance: Optional[str] = None

    def canonical_tuple(self) -> Tuple[str, str, str, Tuple[str, ...], str, str]:
        norm_dom = self.domain.strip().lower()
        return (
            self.specimen_id.strip(),
            self.class_label.strip().lower(),
            norm_dom if is_real_domain(norm_dom) else "",
            tuple(sorted({str(h).strip().lower() for h in self.content_hashes if str(h).strip()})),
            self.split.strip().lower() or "train",
            normalize_source_provenance(self.provenance) or "",
        )


def _coerce_specimen_record(
    item: EligibleSpecimenRecord | Mapping[str, Any],
) -> EligibleSpecimenRecord:
    if isinstance(item, EligibleSpecimenRecord):
        return item
    if isinstance(item, Mapping):
        sid = str(item.get("specimen_id") or item.get("physical_specimen_id") or "").strip()
        cls = str(item.get("class_label") or item.get("label") or "").strip().lower()
        dom = ""
        for cand in (item.get("domain"), item.get("bakery_id"), item.get("collector_id")):
            norm = str(cand or "").strip().lower()
            if is_real_domain(norm):
                dom = norm
                break
        raw_hashes = item.get("content_hashes")
        if raw_hashes is None:
            single = item.get("raw_tactile_sha256") or item.get("content_sha256") or ""
            hashes = (str(single),) if str(single).strip() else ()
        elif isinstance(raw_hashes, (list, tuple, set, frozenset)):
            hashes = tuple(str(h) for h in raw_hashes if str(h).strip())
        else:
            hashes = (str(raw_hashes),) if str(raw_hashes).strip() else ()
        split = str(item.get("split") or item.get("split_tag") or "train").strip().lower() or "train"
        raw_prov = item.get("source_provenance")
        if raw_prov is None:
            raw_prov = item.get("provenance")
        prov = normalize_source_provenance(raw_prov) or ""
        orig_prov = normalize_source_provenance(item.get("original_source_provenance"))
        return EligibleSpecimenRecord(
            specimen_id=sid,
            class_label=cls,
            domain=dom,
            content_hashes=hashes,
            split=split,
            provenance=prov,
            original_source_provenance=orig_prov,
        )
    raise TypeError(f"Unsupported specimen record type: {type(item)!r}")


def _record_is_production_eligible_provenance(
    rec: EligibleSpecimenRecord,
    *,
    allow_staging_synthetic: bool = False,
) -> bool:
    if allow_staging_synthetic:
        norm = normalize_source_provenance(rec.provenance)
        orig = normalize_source_provenance(rec.original_source_provenance)
        if norm == SourceProvenance.SYNTHETIC_FIXTURE.value and orig in (
            None,
            SourceProvenance.SYNTHETIC_FIXTURE.value,
        ):
            return True
    meta: Dict[str, Any] = {"source_provenance": rec.provenance or None}
    if rec.original_source_provenance is not None:
        meta["original_source_provenance"] = rec.original_source_provenance
    eligible, _reason = is_production_eligible_provenance(meta)
    return eligible


def compute_dataset_fingerprint(
    specimens: Sequence[EligibleSpecimenRecord | Mapping[str, Any]],
) -> str:
    """Compute a deterministic, scan-order-invariant SHA-256 fingerprint over eligible specimens.

    Invariant to:
    - duplicate specimen/episode uploads
    - archive/file/record ordering (even when duplicate records carry differing fields)
    - upload timestamps, sync timestamps, file mtimes, and archive paths
    - excluded holdout/test evaluation splits (never hashed into training fingerprints)
    """
    by_specimen: Dict[str, Dict[str, Set[str]]] = {}
    excluded_sids: Set[str] = set()
    for item in specimens:
        rec = _coerce_specimen_record(item)
        sid, cls, dom, hashes, split, prov = rec.canonical_tuple()
        if not sid:
            continue
        if split in EXCLUDED_EVAL_SPLITS:
            excluded_sids.add(sid)
            continue
        entry = by_specimen.setdefault(
            sid,
            {
                "class_labels": set(),
                "domains": set(),
                "content_hashes": set(),
                "splits": set(),
                "provenances": set(),
            },
        )
        if cls:
            entry["class_labels"].add(cls)
        if is_real_domain(dom):
            entry["domains"].add(dom)
        entry["content_hashes"].update(hashes)
        if split:
            entry["splits"].add(split)
        if prov:
            entry["provenances"].add(prov)

    h = hashlib.sha256()
    h.update(b"paxini_clp_dataset_fp_v1\n")
    for sid in sorted(by_specimen.keys()):
        if sid in excluded_sids:
            continue
        row = by_specimen[sid]
        labels_sorted = sorted(row["class_labels"])
        domains_sorted = sorted(row["domains"])
        splits_sorted = sorted(row["splits"])
        provs_sorted = sorted(row["provenances"])
        normalized = {
            "specimen_id": sid,
            "class_label": labels_sorted[0] if len(labels_sorted) == 1 else labels_sorted,
            "domain": domains_sorted[0] if len(domains_sorted) == 1 else domains_sorted,
            "content_hashes": sorted(row["content_hashes"]),
            "split": splits_sorted[0] if len(splits_sorted) == 1 else splits_sorted,
            "provenance": provs_sorted[0] if len(provs_sorted) == 1 else provs_sorted,
        }
        h.update(json.dumps(normalized, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


DOMAIN_COVERAGE_PASS: str = "PASS"
DOMAIN_COVERAGE_FAIL: str = "FAIL"
DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK: str = "NOT_APPLICABLE_STAGING_HISTORICAL_REPACK"
STAGING_SOURCE_MODE_HISTORICAL_REPACK: str = "hf_historical_train_repack"


@dataclass(frozen=True)
class TriggerConfig:
    """Deterministic gating thresholds for CLP candidate training.

    Production unconditionally enforces ``min_domains >= 2``. In isolated staging with
    ``staging_source_mode == "hf_historical_train_repack"``, domain coverage is marked
    ``NOT_APPLICABLE_STAGING_HISTORICAL_REPACK`` rather than faking ``bakery_id`` or
    weakening production thresholds.
    """

    min_new_specimens: int = 30
    min_classes: int = 2
    min_specimens_per_class: int = 2
    min_domains: int = 2
    min_dev_val_specimens: int = 6
    dev_val_fraction: float = 0.2
    required_classes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TriggerEvaluation:
    """Outcome of deterministic CLP training trigger evaluation."""

    should_trigger: bool
    reasons: Tuple[str, ...]
    dataset_fingerprint: str
    new_eligible_specimens: int
    total_eligible_specimens: int
    new_specimen_ids: Tuple[str, ...]
    all_specimen_ids: Tuple[str, ...]
    class_counts: Dict[str, int]
    domain_counts: Dict[str, int]
    dev_val_specimens: int
    integrity_failures: int
    duplicate_fingerprint: bool
    thresholds: Dict[str, Any]
    train_specimen_ids: Tuple[str, ...] = ()
    dev_val_specimen_ids: Tuple[str, ...] = ()
    domain_coverage_status: str = DOMAIN_COVERAGE_PASS
    applicability_notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_trigger": self.should_trigger,
            "reasons": list(self.reasons),
            "dataset_fingerprint": self.dataset_fingerprint,
            "new_eligible_specimens": self.new_eligible_specimens,
            "total_eligible_specimens": self.total_eligible_specimens,
            "new_specimen_ids": list(self.new_specimen_ids),
            "all_specimen_ids": list(self.all_specimen_ids),
            "train_specimen_ids": list(self.train_specimen_ids),
            "dev_val_specimen_ids": list(self.dev_val_specimen_ids),
            "class_counts": dict(self.class_counts),
            "domain_counts": dict(self.domain_counts),
            "domain_coverage_status": self.domain_coverage_status,
            "applicability_notes": list(self.applicability_notes),
            "dev_val_specimens": self.dev_val_specimens,
            "integrity_failures": self.integrity_failures,
            "duplicate_fingerprint": self.duplicate_fingerprint,
            "thresholds": dict(self.thresholds),
        }


def evaluate_training_trigger(
    specimens: Sequence[EligibleSpecimenRecord | Mapping[str, Any]],
    *,
    trained_specimen_ids: Iterable[str] = (),
    known_fingerprints: Iterable[str] = (),
    integrity_failures: int = 0,
    dev_val_specimens: Optional[int] = None,
    config: Optional[TriggerConfig] = None,
    dataset_fingerprint: Optional[str] = None,
    allow_staging_synthetic: bool = False,
    staging: bool = False,
    staging_source_mode: Optional[str] = None,
) -> TriggerEvaluation:
    """Deterministically decide whether a new CLP training job should be enqueued.

    Enforces ALL of:
    1. Zero integrity failures (`integrity_failures == 0`).
    2. Non-duplicate `dataset_fingerprint` (suppresses duplicate uploads & timestamp-only diffs).
    3. At least `config.min_new_specimens` (default 30) new independent eligible physical train specimens.
    4. Sufficient class coverage (`min_classes`, `min_specimens_per_class`, `required_classes`).
    5. Sufficient domain coverage (`min_domains`).
    6. Sufficient dev-val specimen count (`min_dev_val_specimens`).
    """
    cfg = config or TriggerConfig()
    trained_set = {str(s).strip() for s in trained_specimen_ids if str(s).strip()}
    known_fp_set = {str(fp).strip().lower() for fp in known_fingerprints if str(fp).strip()}

    # Pre-scan ALL raw records (including ineligible, replayed, and tombstoned records)
    # BEFORE provenance filtering so holdout/locked/test tags and cross-split conflicts
    # can never be stripped away before exclusion.
    raw_splits_by_sid: Dict[str, Set[str]] = {}
    holdout_sids: Set[str] = set()
    grouped: Dict[str, List[EligibleSpecimenRecord]] = {}
    for item in specimens:
        is_tombstoned = isinstance(item, Mapping) and bool(
            item.get("deleted") or item.get("tombstoned") or item.get("excluded")
        )
        rec = _coerce_specimen_record(item)
        if not rec.specimen_id:
            continue
        if isinstance(item, Mapping):
            raw_split_explicit = str(
                item.get("split") or item.get("split_tag") or ""
            ).strip().lower()
            if raw_split_explicit:
                raw_splits_by_sid.setdefault(rec.specimen_id, set()).add(raw_split_explicit)
                if raw_split_explicit in EXCLUDED_EVAL_SPLITS:
                    holdout_sids.add(rec.specimen_id)
            elif not is_tombstoned:
                raw_splits_by_sid.setdefault(rec.specimen_id, set()).add("train")
        else:
            raw_sp = rec.split.strip().lower() or "train"
            raw_splits_by_sid.setdefault(rec.specimen_id, set()).add(raw_sp)
            if raw_sp in EXCLUDED_EVAL_SPLITS:
                holdout_sids.add(rec.specimen_id)

        if is_tombstoned:
            continue
        if not _record_is_production_eligible_provenance(
            rec, allow_staging_synthetic=bool(allow_staging_synthetic)
        ):
            continue
        grouped.setdefault(rec.specimen_id, []).append(rec)

    conflict_integrity_failures = 0
    unique_specimens: Dict[str, EligibleSpecimenRecord] = {}
    for sid in sorted(set(grouped.keys()) | holdout_sids):
        recs = grouped.get(sid, [])
        labels = sorted({r.class_label.strip().lower() for r in recs if r.class_label.strip()})
        eligible_splits = {(r.split.strip().lower() or "train") for r in recs}
        all_splits = sorted(set(raw_splits_by_sid.get(sid, set())) | eligible_splits)
        is_holdout = (sid in holdout_sids) or any(sp in EXCLUDED_EVAL_SPLITS for sp in all_splits)

        if is_holdout:
            # Specimen was ever tagged holdout/test/locked_final_evaluation/untouched_final_holdout:
            # always exclude it, and record a split conflict if it also appeared in a non-holdout split.
            if any(sp not in EXCLUDED_EVAL_SPLITS for sp in all_splits):
                conflict_integrity_failures += 1
            continue

        if not recs:
            continue

        real_domains = sorted({r.domain.strip().lower() for r in recs if is_real_domain(r.domain)})
        merged_hashes = tuple(
            sorted({h.strip().lower() for r in recs for h in r.content_hashes if h.strip()})
        )
        provs = sorted({(normalize_source_provenance(r.provenance) or "") for r in recs if r.provenance})

        has_label_conflict = len(labels) > 1
        has_split_conflict = len(all_splits) > 1
        if has_label_conflict or has_split_conflict:
            conflict_integrity_failures += 1
            continue

        eff_split = all_splits[0] if all_splits else "train"
        eff_label = labels[0] if labels else ""
        eff_domain = real_domains[0] if real_domains else ""
        eff_prov = provs[0] if provs else SourceProvenance.ORIGINAL_PHYSICAL.value
        unique_specimens[sid] = EligibleSpecimenRecord(
            specimen_id=sid,
            class_label=eff_label,
            domain=eff_domain,
            content_hashes=merged_hashes,
            split=eff_split,
            provenance=eff_prov,
        )

    eff_integrity_failures = int(integrity_failures) + conflict_integrity_failures

    fp = (
        str(dataset_fingerprint).strip().lower()
        if dataset_fingerprint
        else compute_dataset_fingerprint(list(unique_specimens.values()))
    )

    all_ids = tuple(sorted(unique_specimens.keys()))
    train_ids = tuple(
        sorted(sid for sid, rec in unique_specimens.items() if rec.split not in DEV_VAL_SPLITS)
    )
    dev_val_ids = tuple(
        sorted(sid for sid, rec in unique_specimens.items() if rec.split in DEV_VAL_SPLITS)
    )
    # Count ONLY train specimens toward min_new_specimens / trained_specimen_ids.
    new_ids = tuple(sid for sid in train_ids if sid not in trained_set)

    class_counts: Dict[str, int] = {}
    domain_counts: Dict[str, int] = {}
    for rec in unique_specimens.values():
        if rec.class_label:
            class_counts[rec.class_label] = class_counts.get(rec.class_label, 0) + 1
        if is_real_domain(rec.domain):
            domain_counts[rec.domain] = domain_counts.get(rec.domain, 0) + 1

    # Never fabricate dev-val specimens when none are explicitly tagged.
    if dev_val_specimens is not None:
        eff_dev_val = int(dev_val_specimens)
    else:
        eff_dev_val = len(dev_val_ids)

    reasons: List[str] = []
    if eff_integrity_failures > 0:
        reasons.append(f"integrity_failures:{eff_integrity_failures}")

    is_duplicate = bool(fp and fp in known_fp_set)
    if is_duplicate:
        reasons.append(f"duplicate_dataset_fingerprint:{fp[:12]}")

    if len(new_ids) < int(cfg.min_new_specimens):
        reasons.append(f"insufficient_new_specimens:{len(new_ids)}<{int(cfg.min_new_specimens)}")

    covered_classes = [c for c, n in class_counts.items() if n >= int(cfg.min_specimens_per_class)]
    if len(covered_classes) < int(cfg.min_classes):
        reasons.append(
            f"insufficient_class_coverage:{len(covered_classes)}<{int(cfg.min_classes)}"
            f"(min_per_class={int(cfg.min_specimens_per_class)})"
        )

    for req_cls in cfg.required_classes:
        rc = str(req_cls).strip().lower()
        if rc and class_counts.get(rc, 0) < int(cfg.min_specimens_per_class):
            reasons.append(
                f"missing_required_class:{rc}({class_counts.get(rc, 0)}<{int(cfg.min_specimens_per_class)})"
            )

    applicability_notes: List[str] = []
    norm_staging_mode = str(staging_source_mode or "").strip()
    is_staging_repack_domain_na = bool(
        staging and norm_staging_mode == STAGING_SOURCE_MODE_HISTORICAL_REPACK
    )
    if is_staging_repack_domain_na:
        # Explicit reviewed staging applicability rule: historical TRAIN episodes lack bakery_id
        # (domain="bakery_unknown", 1 domain). Mark NOT_APPLICABLE transparently instead of faking
        # bakery_id or weakening production min_domains=2.
        domain_coverage_status = DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK
        applicability_notes.append(
            f"domain_coverage:{DOMAIN_COVERAGE_NOT_APPLICABLE_STAGING_REPACK}"
        )
    elif len(domain_counts) < int(cfg.min_domains):
        domain_coverage_status = DOMAIN_COVERAGE_FAIL
        reasons.append(f"insufficient_domain_coverage:{len(domain_counts)}<{int(cfg.min_domains)}")
    else:
        domain_coverage_status = DOMAIN_COVERAGE_PASS

    if eff_dev_val < int(cfg.min_dev_val_specimens):
        reasons.append(f"insufficient_dev_val_specimens:{eff_dev_val}<{int(cfg.min_dev_val_specimens)}")

    return TriggerEvaluation(
        should_trigger=(len(reasons) == 0),
        reasons=tuple(reasons),
        dataset_fingerprint=fp,
        new_eligible_specimens=len(new_ids),
        total_eligible_specimens=len(all_ids),
        new_specimen_ids=new_ids,
        all_specimen_ids=all_ids,
        train_specimen_ids=train_ids,
        dev_val_specimen_ids=dev_val_ids,
        class_counts=dict(sorted(class_counts.items())),
        domain_counts=dict(sorted(domain_counts.items())),
        dev_val_specimens=eff_dev_val,
        integrity_failures=eff_integrity_failures,
        duplicate_fingerprint=is_duplicate,
        domain_coverage_status=domain_coverage_status,
        applicability_notes=tuple(applicability_notes),
        thresholds={
            "min_new_specimens": int(cfg.min_new_specimens),
            "min_classes": int(cfg.min_classes),
            "min_specimens_per_class": int(cfg.min_specimens_per_class),
            "min_domains": int(cfg.min_domains),
            "min_dev_val_specimens": int(cfg.min_dev_val_specimens),
            "required_classes": list(cfg.required_classes),
            "domain_coverage_status": domain_coverage_status,
        },
    )


# ---------------------------------------------------------------------------
# Auto-Routing Compute Selector (colab_gpu -> mac_studio_mps -> mac_studio_cpu -> WAITING_FOR_GPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeProbeResult:
    """Measured or injected runtime compute availability snapshot."""

    colab_available: bool
    torch_available: bool
    mps_available: bool
    cpu_available: bool
    load_avg_1m: float
    cpu_count: int
    available_ram_gb: float
    probed_at_utc: str = field(default_factory=utc_now_iso)
    colab_detail: str = ""

    @property
    def load_per_core(self) -> float:
        return float(self.load_avg_1m) / float(max(int(self.cpu_count), 1))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "colab_available": bool(self.colab_available),
            "colab_detail": self.colab_detail,
            "torch_available": bool(self.torch_available),
            "mps_available": bool(self.mps_available),
            "cpu_available": bool(self.cpu_available),
            "load_avg_1m": round(float(self.load_avg_1m), 3),
            "cpu_count": int(self.cpu_count),
            "load_per_core": round(self.load_per_core, 3),
            "available_ram_gb": round(float(self.available_ram_gb), 2),
            "probed_at_utc": self.probed_at_utc,
        }


@dataclass(frozen=True)
class ComputeRoutingDecision:
    """Selected compute target or WAITING_FOR_GPU escalation decision."""

    compute_target: str
    job_state_hint: str
    escalation_required: bool
    reason: str
    probe: ComputeProbeResult

    def to_runtime_status(self) -> Dict[str, Any]:
        return {
            "selected_target": self.compute_target,
            "job_state_hint": self.job_state_hint,
            "escalation_required": bool(self.escalation_required),
            "reason": self.reason,
            **self.probe.to_dict(),
        }


def _detect_available_ram_gb() -> float:
    """Best-effort available RAM detection in GiB without hard external deps."""
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.virtual_memory().available) / float(1024 ** 3)
    except Exception:
        pass
    # Linux /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return float(kb) / float(1024 * 1024)
        except Exception:
            pass
    # macOS vm_stat fallback
    if shutil.which("vm_stat"):
        try:
            out = subprocess.check_output(["vm_stat"], text=True, timeout=2.0)
            page_size = 16384
            m = re.search(r"page size of (\d+) bytes", out)
            if m:
                page_size = int(m.group(1))
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative"):
                km = re.search(rf"{re.escape(key)}:\s+(\d+)\.", out)
                if km:
                    pages += int(km.group(1))
            return float(pages * page_size) / float(1024 ** 3)
        except Exception:
            pass
    return 8.0


def probe_compute_environment(
    *,
    colab_probe: Optional[Callable[[], Tuple[bool, str]]] = None,
    colab_available: Optional[bool] = None,
    torch_available: Optional[bool] = None,
    mps_available: Optional[bool] = None,
    cpu_available: bool = True,
    load_avg_1m: Optional[float] = None,
    cpu_count: Optional[int] = None,
    available_ram_gb: Optional[float] = None,
) -> ComputeProbeResult:
    """Probe live compute capabilities with full dependency injection for testing."""
    colab_detail = ""
    if colab_available is not None:
        eff_colab = bool(colab_available)
        colab_detail = "override"
    elif colab_probe is not None:
        try:
            eff_colab, colab_detail = colab_probe()
            eff_colab = bool(eff_colab)
        except Exception as exc:
            eff_colab = False
            colab_detail = f"probe_error:{exc}"
    else:
        env_flag = os.environ.get("PAXINI_COLAB_GPU_AVAILABLE", "").strip().lower()
        eff_colab = env_flag in ("1", "true", "yes")
        colab_detail = "env:PAXINI_COLAB_GPU_AVAILABLE" if eff_colab else "colab_not_configured"

    if torch_available is None or mps_available is None:
        detected_torch = False
        detected_mps = False
        try:
            import torch  # type: ignore[import-not-found]

            detected_torch = True
            detected_mps = bool(
                hasattr(torch, "backends")
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
        except Exception:
            detected_torch = False
            detected_mps = False
        eff_torch = detected_torch if torch_available is None else bool(torch_available)
        eff_mps = detected_mps if mps_available is None else bool(mps_available)
    else:
        eff_torch = bool(torch_available)
        eff_mps = bool(mps_available)

    if load_avg_1m is None:
        getloadavg = getattr(os, "getloadavg", None)
        if getloadavg is not None:
            try:
                eff_load = float(getloadavg()[0])
            except OSError:
                eff_load = 0.0
        else:
            eff_load = 0.0
    else:
        eff_load = float(load_avg_1m)

    eff_cpus = int(cpu_count) if cpu_count is not None else max(int(os.cpu_count() or 1), 1)
    eff_ram = float(available_ram_gb) if available_ram_gb is not None else _detect_available_ram_gb()

    return ComputeProbeResult(
        colab_available=eff_colab,
        torch_available=eff_torch,
        mps_available=eff_mps,
        cpu_available=bool(cpu_available),
        load_avg_1m=eff_load,
        cpu_count=eff_cpus,
        available_ram_gb=eff_ram,
        colab_detail=colab_detail,
    )


def select_compute_target(
    probe: ComputeProbeResult,
    *,
    max_mps_load_per_core: float = 0.80,
    max_cpu_load_per_core: float = 0.70,
    min_available_ram_gb: float = 2.0,
    allow_local_fallback: bool = True,
) -> ComputeRoutingDecision:
    """Auto-route training compute:
    1. `colab_gpu` if available.
    2. `mac_studio_mps` if PyTorch+MPS available and host load/RAM within safe bounds.
    3. `mac_studio_cpu` if host CPU + PyTorch available and load/RAM within safe bounds.
    4. Otherwise `WAITING_FOR_GPU` with `escalation_required=True`.
    """
    if probe.colab_available:
        return ComputeRoutingDecision(
            compute_target=ComputeTarget.COLAB_GPU.value,
            job_state_hint=JobState.RUNNING.value,
            escalation_required=False,
            reason="colab_gpu_available",
            probe=probe,
        )

    if not allow_local_fallback:
        return ComputeRoutingDecision(
            compute_target=ComputeTarget.NONE.value,
            job_state_hint=JobState.WAITING_FOR_GPU.value,
            escalation_required=True,
            reason="colab_unavailable_and_local_fallback_disabled",
            probe=probe,
        )

    ram_ok = probe.available_ram_gb >= float(min_available_ram_gb)
    if probe.torch_available and probe.mps_available and ram_ok and probe.load_per_core <= float(max_mps_load_per_core):
        return ComputeRoutingDecision(
            compute_target=ComputeTarget.MAC_STUDIO_MPS.value,
            job_state_hint=JobState.RUNNING.value,
            escalation_required=False,
            reason="fallback_to_mac_studio_mps",
            probe=probe,
        )

    if probe.cpu_available and probe.torch_available and ram_ok and probe.load_per_core <= float(max_cpu_load_per_core):
        return ComputeRoutingDecision(
            compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
            job_state_hint=JobState.RUNNING.value,
            escalation_required=False,
            reason="fallback_to_mac_studio_cpu",
            probe=probe,
        )

    reasons: List[str] = ["colab_gpu_unavailable"]
    if not probe.torch_available:
        reasons.append("torch_unavailable")
    if not ram_ok:
        reasons.append(f"low_ram:{probe.available_ram_gb:.2f}GB<{min_available_ram_gb:.2f}GB")
    if probe.mps_available and probe.load_per_core > float(max_mps_load_per_core):
        reasons.append(f"mps_load_high:{probe.load_per_core:.2f}>{max_mps_load_per_core:.2f}")
    elif not probe.mps_available:
        reasons.append("mps_unavailable")
    if not probe.cpu_available:
        reasons.append("cpu_disabled")
    elif probe.load_per_core > float(max_cpu_load_per_core):
        reasons.append(f"cpu_load_high:{probe.load_per_core:.2f}>{max_cpu_load_per_core:.2f}")

    return ComputeRoutingDecision(
        compute_target=ComputeTarget.NONE.value,
        job_state_hint=JobState.WAITING_FOR_GPU.value,
        escalation_required=True,
        reason=";".join(reasons),
        probe=probe,
    )


# ---------------------------------------------------------------------------
# Persistent CLP Job & Queue
# ---------------------------------------------------------------------------


@dataclass
class CLPJob:
    """Persistent CLP candidate training job record."""

    run_id: str
    state: str
    hf_revision: str
    dataset_fingerprint: str
    new_eligible_specimens: int
    compute_target: str = ComputeTarget.NONE.value
    checkpoint_path: Optional[str] = None
    gpu_runtime_status: Dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    last_error: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)
    # Auxiliary durable metadata
    max_retries: int = 3
    escalation_required: bool = False
    staging: bool = False
    specimen_ids: List[str] = field(default_factory=list)
    train_specimen_ids: List[str] = field(default_factory=list)
    dev_val_specimen_ids: List[str] = field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    heartbeat_at: Optional[str] = None
    worker_pid: Optional[int] = None
    trigger_summary: Dict[str, Any] = field(default_factory=dict)
    # Frozen job-to-manifest binding (set at enqueue, never rebound to a later manifest)
    manifest_path: Optional[str] = None
    manifest_sha256: Optional[str] = None
    train_dev_val_fingerprint: Optional[str] = None
    prospective_archives: List[str] = field(default_factory=list)
    archive_sha256s: Dict[str, str] = field(default_factory=dict)
    archive_hf_paths: Dict[str, str] = field(default_factory=dict)
    staging_source_mode: Optional[str] = None
    whitelisted_raw_tactile_sha256s: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.state not in VALID_JOB_STATES:
            raise ValueError(f"Invalid job state {self.state!r}; expected one of {VALID_JOB_STATES}")
        self.hf_revision = validate_hf_revision(self.hf_revision)
        if self.compute_target not in VALID_COMPUTE_TARGETS:
            raise ValueError(
                f"Invalid compute_target {self.compute_target!r}; expected one of {VALID_COMPUTE_TARGETS}"
            )
        self.new_eligible_specimens = int(self.new_eligible_specimens)
        self.retry_count = int(self.retry_count)
        self.max_retries = max(int(self.max_retries), 0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CLPJob":
        return cls(
            run_id=str(data["run_id"]),
            state=str(data["state"]),
            hf_revision=str(data["hf_revision"]),
            dataset_fingerprint=str(data["dataset_fingerprint"]),
            new_eligible_specimens=int(data.get("new_eligible_specimens", 0)),
            compute_target=str(data.get("compute_target") or ComputeTarget.NONE.value),
            checkpoint_path=str(data["checkpoint_path"]) if data.get("checkpoint_path") else None,
            gpu_runtime_status=dict(data.get("gpu_runtime_status") or {}),
            retry_count=int(data.get("retry_count", 0)),
            last_error=str(data["last_error"]) if data.get("last_error") is not None else None,
            created_at=str(data.get("created_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
            metrics_summary=dict(data.get("metrics_summary") or {}),
            max_retries=int(data.get("max_retries", 3)),
            escalation_required=bool(data.get("escalation_required", False)),
            staging=bool(data.get("staging", False)),
            specimen_ids=[str(s) for s in (data.get("specimen_ids") or [])],
            train_specimen_ids=[str(s) for s in (data.get("train_specimen_ids") or [])],
            dev_val_specimen_ids=[str(s) for s in (data.get("dev_val_specimen_ids") or [])],
            started_at=str(data["started_at"]) if data.get("started_at") else None,
            completed_at=str(data["completed_at"]) if data.get("completed_at") else None,
            heartbeat_at=str(data["heartbeat_at"]) if data.get("heartbeat_at") else None,
            worker_pid=int(data["worker_pid"]) if data.get("worker_pid") is not None else None,
            trigger_summary=dict(data.get("trigger_summary") or {}),
            manifest_path=str(data["manifest_path"]) if data.get("manifest_path") else None,
            manifest_sha256=str(data["manifest_sha256"]) if data.get("manifest_sha256") else None,
            train_dev_val_fingerprint=(
                str(data["train_dev_val_fingerprint"]) if data.get("train_dev_val_fingerprint") else None
            ),
            prospective_archives=[str(a) for a in (data.get("prospective_archives") or [])],
            archive_sha256s={str(k): str(v) for k, v in (data.get("archive_sha256s") or {}).items()},
            archive_hf_paths={str(k): str(v) for k, v in (data.get("archive_hf_paths") or {}).items()},
            staging_source_mode=(
                str(data["staging_source_mode"]).strip() if data.get("staging_source_mode") else None
            ),
            whitelisted_raw_tactile_sha256s=[
                str(s).strip().lower()
                for s in (data.get("whitelisted_raw_tactile_sha256s") or [])
                if str(s).strip()
            ],
        )


def make_run_id(dataset_fingerprint: str, *, staging: bool = False, now: Optional[datetime] = None) -> str:
    """Create a deterministic-prefix unique run_id."""
    dt = now or datetime.now(timezone.utc)
    prefix = "clp_stg" if staging else "clp"
    ts = dt.strftime("%Y%m%dT%H%M%SZ")
    fp_short = (dataset_fingerprint or "00000000")[:8]
    return f"{prefix}_{ts}_{fp_short}_{secrets.token_hex(3)}"


def _pid_is_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return False
    pid_int = int(pid)
    if os.name == "nt":
        if pid_int == os.getpid():
            return True
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int

            process_query_limited_info = 0x1000
            still_active = 259
            error_access_denied = 5

            handle = kernel32.OpenProcess(process_query_limited_info, False, pid_int)
            if not handle:
                return ctypes.get_last_error() == error_access_denied
            try:
                exit_code = ctypes.c_uint32()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class CLPQueue:
    """Persistent, flock-guarded, atomically persisted CLP training queue (`clp_queue.json`)."""

    def __init__(self, state_dir: Path | str, *, staging: bool = False) -> None:
        self.state_dir = Path(state_dir)
        self.staging = bool(staging)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.state_dir / "clp_queue.json"
        # Single canonical lock file tied 1:1 to self.queue_path regardless of staging flag.
        self.lock_path = self.queue_path.with_suffix(".lock")

    def _default_doc(self) -> Dict[str, Any]:
        return {
            "schema": CLP_QUEUE_SCHEMA,
            "staging": self.staging,
            "updated_at": utc_now_iso(),
            "trained_specimen_ids": [],
            "stale_recoveries_total": 0,
            "consecutive_failures": 0,
            "jobs": [],
        }

    def _read_unlocked(self) -> Dict[str, Any]:
        if not self.queue_path.exists():
            return self._default_doc()
        raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt clp_queue.json at {self.queue_path}: expected JSON object")
        raw.setdefault("schema", CLP_QUEUE_SCHEMA)
        raw.setdefault("staging", self.staging)
        raw.setdefault("trained_specimen_ids", [])
        raw.setdefault("stale_recoveries_total", 0)
        raw.setdefault("consecutive_failures", 0)
        raw.setdefault("jobs", [])
        return raw

    def _write_unlocked(self, doc: Dict[str, Any]) -> None:
        doc["schema"] = CLP_QUEUE_SCHEMA
        doc["staging"] = self.staging
        doc["updated_at"] = utc_now_iso()
        atomic_write_json(self.queue_path, doc)

    def load_document(self) -> Dict[str, Any]:
        with file_lock(self.lock_path):
            return self._read_unlocked()

    def list_jobs(self, *, state: Optional[str] = None) -> List[CLPJob]:
        doc = self.load_document()
        jobs = [CLPJob.from_dict(j) for j in doc.get("jobs", [])]
        if state is not None:
            jobs = [j for j in jobs if j.state == state]
        return jobs

    def get_job(self, run_id: str) -> Optional[CLPJob]:
        for job in self.list_jobs():
            if job.run_id == run_id:
                return job
        return None

    def known_fingerprints(self, *, include_failed: bool = True) -> Set[str]:
        """Return dataset fingerprints already active, completed, failed, rejected, or superseded."""
        doc = self.load_document()
        out: Set[str] = set()
        allowed = {
            JobState.COMPLETED.value,
            JobState.PENDING.value,
            JobState.RUNNING.value,
            JobState.WAITING_FOR_GPU.value,
            JobState.SUPERSEDED.value,
        }
        if include_failed:
            allowed.add(JobState.FAILED_RETRYABLE.value)
            allowed.add(JobState.REJECTED.value)
        for j in doc.get("jobs", []):
            if str(j.get("state")) in allowed:
                fp = str(j.get("dataset_fingerprint") or "").strip().lower()
                if fp:
                    out.add(fp)
        return out

    def trained_specimen_ids(self) -> Set[str]:
        doc = self.load_document()
        return {str(s).strip() for s in doc.get("trained_specimen_ids", []) if str(s).strip()}

    def enqueue(
        self,
        *,
        hf_revision: str,
        dataset_fingerprint: str,
        new_eligible_specimens: int,
        compute_target: str = ComputeTarget.NONE.value,
        initial_state: str = JobState.PENDING.value,
        checkpoint_path: Optional[str] = None,
        gpu_runtime_status: Optional[Dict[str, Any]] = None,
        specimen_ids: Sequence[str] = (),
        train_specimen_ids: Sequence[str] = (),
        dev_val_specimen_ids: Sequence[str] = (),
        trigger_summary: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
        escalation_required: bool = False,
        run_id: Optional[str] = None,
        manifest_path: Optional[str] = None,
        manifest_sha256: Optional[str] = None,
        train_dev_val_fingerprint: Optional[str] = None,
        prospective_archives: Sequence[str] = (),
        archive_sha256s: Optional[Mapping[str, str]] = None,
        archive_hf_paths: Optional[Mapping[str, str]] = None,
        staging_source_mode: Optional[str] = None,
        whitelisted_raw_tactile_sha256s: Sequence[str] = (),
    ) -> Tuple[CLPJob, bool]:
        """Atomically enqueue a new job unless an active/completed job already owns `dataset_fingerprint`.

        Returns ``(job, created)`` where ``created=False`` means duplicate fingerprint suppression
        returned the existing job instead of creating a duplicate entry.
        """
        norm_rev = validate_hf_revision(hf_revision)
        norm_fp = str(dataset_fingerprint).strip().lower()
        if not norm_fp:
            raise ValueError("dataset_fingerprint cannot be empty")

        with file_lock(self.lock_path):
            doc = self._read_unlocked()
            dedup_states = {
                JobState.PENDING.value,
                JobState.RUNNING.value,
                JobState.WAITING_FOR_GPU.value,
                JobState.COMPLETED.value,
                JobState.FAILED_RETRYABLE.value,
                JobState.REJECTED.value,
                JobState.SUPERSEDED.value,
            }
            for raw in doc["jobs"]:
                if (
                    str(raw.get("dataset_fingerprint", "")).strip().lower() == norm_fp
                    and str(raw.get("state")) in dedup_states
                ):
                    return CLPJob.from_dict(raw), False

            now = utc_now_iso()
            norm_train_sids = sorted({str(s).strip() for s in train_specimen_ids if str(s).strip()})
            norm_dev_val_sids = sorted(
                {str(s).strip() for s in dev_val_specimen_ids if str(s).strip()}
            )
            norm_sids = sorted(
                {str(s).strip() for s in specimen_ids if str(s).strip()}
                | set(norm_train_sids)
                | set(norm_dev_val_sids)
            )
            new_sid_set = set(norm_sids)
            job = CLPJob(
                run_id=run_id or make_run_id(norm_fp, staging=self.staging),
                state=initial_state,
                hf_revision=norm_rev,
                dataset_fingerprint=norm_fp,
                new_eligible_specimens=int(new_eligible_specimens),
                compute_target=compute_target,
                checkpoint_path=checkpoint_path,
                gpu_runtime_status=dict(gpu_runtime_status or {}),
                retry_count=0,
                last_error=None,
                created_at=now,
                updated_at=now,
                metrics_summary={},
                max_retries=max_retries,
                escalation_required=bool(escalation_required),
                staging=self.staging,
                specimen_ids=norm_sids,
                train_specimen_ids=norm_train_sids,
                dev_val_specimen_ids=norm_dev_val_sids,
                trigger_summary=dict(trigger_summary or {}),
                manifest_path=str(manifest_path) if manifest_path else None,
                manifest_sha256=str(manifest_sha256).strip().lower() if manifest_sha256 else None,
                train_dev_val_fingerprint=(
                    str(train_dev_val_fingerprint).strip().lower() if train_dev_val_fingerprint else None
                ),
                prospective_archives=sorted({str(a) for a in prospective_archives if str(a).strip()}),
                archive_sha256s={
                    str(k): str(v).strip().lower()
                    for k, v in (archive_sha256s or {}).items()
                    if str(k).strip() and str(v).strip()
                },
                archive_hf_paths={
                    str(k): str(v).strip().replace("\\", "/")
                    for k, v in (archive_hf_paths or {}).items()
                    if str(k).strip() and str(v).strip()
                },
                staging_source_mode=(
                    str(staging_source_mode).strip()
                    if self.staging and staging_source_mode and str(staging_source_mode).strip()
                    else None
                ),
                whitelisted_raw_tactile_sha256s=sorted(
                    {str(s).strip().lower() for s in whitelisted_raw_tactile_sha256s if str(s).strip()}
                ),
            )

            # Prevent unbounded queue growth: if a newer superset fingerprint arrives while
            # older PENDING / WAITING_FOR_GPU / FAILED_RETRYABLE jobs are still queued,
            # supersede them cleanly.
            if new_sid_set:
                for raw in doc["jobs"]:
                    if str(raw.get("state")) not in (
                        JobState.PENDING.value,
                        JobState.WAITING_FOR_GPU.value,
                        JobState.FAILED_RETRYABLE.value,
                    ):
                        continue
                    old_sids = {
                        str(s).strip()
                        for s in (
                            list(raw.get("specimen_ids") or [])
                            + list(raw.get("train_specimen_ids") or [])
                            + list(raw.get("dev_val_specimen_ids") or [])
                        )
                        if str(s).strip()
                    }
                    if old_sids and old_sids.issubset(new_sid_set):
                        raw["state"] = JobState.SUPERSEDED.value
                        raw["completed_at"] = now
                        raw["updated_at"] = now
                        raw["escalation_required"] = False
                        raw["worker_pid"] = None
                        raw["last_error"] = f"superseded_by:{job.run_id}"

            doc["jobs"].append(job.to_dict())
            self._write_unlocked(doc)
            return job, True

    def update_job(
        self,
        run_id: str,
        *,
        state: Optional[str] = None,
        compute_target: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        preserve_checkpoint_if_none: bool = True,
        gpu_runtime_status: Optional[Dict[str, Any]] = None,
        retry_count: Optional[int] = None,
        increment_retry: bool = False,
        last_error: Optional[str] = None,
        clear_error: bool = False,
        metrics_summary: Optional[Dict[str, Any]] = None,
        escalation_required: Optional[bool] = None,
        worker_pid: Optional[int] = None,
        clear_worker_pid: bool = False,
        heartbeat: bool = False,
        heartbeat_at_override: Optional[str] = None,
        mark_trained_specimens: bool = False,
    ) -> CLPJob:
        """Atomically update an existing job by `run_id`."""
        with file_lock(self.lock_path):
            doc = self._read_unlocked()
            now = utc_now_iso()
            for idx, raw in enumerate(doc["jobs"]):
                if str(raw.get("run_id")) != run_id:
                    continue
                job = CLPJob.from_dict(raw)
                if state is not None:
                    if state not in VALID_JOB_STATES:
                        raise ValueError(f"Invalid job state {state!r}")
                    job.state = state
                    if state == JobState.RUNNING.value and not job.started_at:
                        job.started_at = now
                    if state in TERMINAL_STATES:
                        job.completed_at = now
                if compute_target is not None:
                    if compute_target not in VALID_COMPUTE_TARGETS:
                        raise ValueError(f"Invalid compute_target {compute_target!r}")
                    job.compute_target = compute_target
                if checkpoint_path is not None:
                    job.checkpoint_path = str(checkpoint_path)
                elif not preserve_checkpoint_if_none:
                    job.checkpoint_path = None
                if gpu_runtime_status is not None:
                    job.gpu_runtime_status = dict(gpu_runtime_status)
                if retry_count is not None:
                    job.retry_count = int(retry_count)
                elif increment_retry:
                    job.retry_count += 1
                if clear_error:
                    job.last_error = None
                elif last_error is not None:
                    job.last_error = str(last_error)
                if metrics_summary is not None:
                    job.metrics_summary = dict(metrics_summary)
                if escalation_required is not None:
                    job.escalation_required = bool(escalation_required)
                if clear_worker_pid:
                    job.worker_pid = None
                elif worker_pid is not None:
                    job.worker_pid = int(worker_pid)
                if heartbeat_at_override is not None:
                    job.heartbeat_at = str(heartbeat_at_override)
                elif heartbeat or job.state == JobState.RUNNING.value:
                    job.heartbeat_at = now
                job.updated_at = now

                if job.state == JobState.COMPLETED.value:
                    doc["consecutive_failures"] = 0
                    if mark_trained_specimens:
                        # Count only train specimens toward trained_specimen_ids when split lists are present.
                        to_mark = (
                            job.train_specimen_ids
                            if (job.train_specimen_ids or job.dev_val_specimen_ids)
                            else job.specimen_ids
                        )
                        if to_mark:
                            existing = set(str(s) for s in doc.get("trained_specimen_ids", []))
                            existing.update(to_mark)
                            doc["trained_specimen_ids"] = sorted(existing)
                elif job.state in (JobState.FAILED_RETRYABLE.value, JobState.REJECTED.value):
                    doc["consecutive_failures"] = int(doc.get("consecutive_failures", 0)) + 1

                doc["jobs"][idx] = job.to_dict()
                self._write_unlocked(doc)
                return job
            raise KeyError(f"CLP job not found: {run_id}")

    def recover_stale_jobs(
        self,
        *,
        stale_timeout_s: float = 1800.0,
        now: Optional[datetime] = None,
        check_pid: bool = True,
        compute_decision: Optional[ComputeRoutingDecision] = None,
    ) -> List[CLPJob]:
        """Deterministically recover stale/disconnected ``RUNNING`` jobs.

        A ``RUNNING`` job is considered stale if:
        - its ``heartbeat_at`` (or ``updated_at``) is older than ``stale_timeout_s``, OR
        - ``check_pid=True`` and its recorded local ``worker_pid`` is no longer alive (when
          running on local compute targets ``mac_studio_mps`` / ``mac_studio_cpu``).

        Recovery policy (preserving ``run_id`` and ``checkpoint_path``):
        - Remote ``colab_gpu`` disconnects or unavailable compute -> ``WAITING_FOR_GPU``.
        - Local crashes when compute is available (or no decision passed) -> ``PENDING``.
        """
        ref_now = now or datetime.now(timezone.utc)
        now_iso = ref_now.isoformat(timespec="seconds")
        recovered: List[CLPJob] = []

        with file_lock(self.lock_path):
            doc = self._read_unlocked()
            changed = False
            for idx, raw in enumerate(doc["jobs"]):
                if str(raw.get("state")) != JobState.RUNNING.value:
                    continue
                job = CLPJob.from_dict(raw)
                hb_dt = parse_utc_iso(job.heartbeat_at) or parse_utc_iso(job.updated_at) or parse_utc_iso(job.created_at)
                age_s = (ref_now - hb_dt).total_seconds() if hb_dt is not None else float("inf")
                timed_out = age_s >= float(stale_timeout_s)

                local_dead = False
                if (
                    check_pid
                    and job.compute_target in (ComputeTarget.MAC_STUDIO_MPS.value, ComputeTarget.MAC_STUDIO_CPU.value)
                    and job.worker_pid is not None
                    and not _pid_is_alive(job.worker_pid)
                ):
                    local_dead = True

                if not timed_out and not local_dead:
                    continue

                reason_parts: List[str] = []
                if timed_out:
                    reason_parts.append(f"stale_heartbeat_{int(age_s)}s>={int(stale_timeout_s)}s")
                if local_dead:
                    reason_parts.append(f"dead_worker_pid_{job.worker_pid}")
                recovery_reason = "recovered_from_running:" + ",".join(reason_parts)

                job.retry_count += 1
                exhausted = job.retry_count >= job.max_retries
                if exhausted:
                    job.state = JobState.REJECTED.value
                    job.completed_at = now_iso
                    job.last_error = (
                        f"{recovery_reason};max_retries_exhausted({job.retry_count}/{job.max_retries})"
                    )
                    job.escalation_required = False
                    doc["consecutive_failures"] = int(doc.get("consecutive_failures", 0)) + 1
                else:
                    # Deterministic target recovery state preserving run_id and checkpoint_path
                    if job.compute_target == ComputeTarget.COLAB_GPU.value:
                        target_state = JobState.WAITING_FOR_GPU.value
                        esc = True if (compute_decision and compute_decision.escalation_required) else False
                    elif (
                        compute_decision is not None
                        and compute_decision.job_state_hint == JobState.WAITING_FOR_GPU.value
                    ):
                        target_state = JobState.WAITING_FOR_GPU.value
                        esc = bool(compute_decision.escalation_required)
                    else:
                        target_state = JobState.PENDING.value
                        esc = False
                    job.state = target_state
                    job.last_error = recovery_reason
                    job.escalation_required = esc

                job.worker_pid = None
                job.updated_at = now_iso
                status = dict(job.gpu_runtime_status or {})
                status["last_recovery_reason"] = recovery_reason
                status["last_recovered_at"] = now_iso
                status["preserved_checkpoint_path"] = job.checkpoint_path
                if compute_decision is not None:
                    status.update(compute_decision.to_runtime_status())
                job.gpu_runtime_status = status

                doc["jobs"][idx] = job.to_dict()
                doc["stale_recoveries_total"] = int(doc.get("stale_recoveries_total", 0)) + 1
                recovered.append(job)
                changed = True

            if changed:
                self._write_unlocked(doc)

        return recovered

    def claim_next_runnable_job(
        self,
        routing: ComputeRoutingDecision,
        *,
        worker_pid: Optional[int] = None,
    ) -> Optional[CLPJob]:
        """Atomically claim the next runnable job (FIFO) for execution or park it in WAITING_FOR_GPU.

        Resumable states considered:
        - ``PENDING``
        - ``WAITING_FOR_GPU`` (resumes cross-session when compute becomes available!)
        - ``FAILED_RETRYABLE`` (when ``retry_count < max_retries``)

        If another job is already ``RUNNING``, returns ``None`` (single-active-run guarantee).
        If ``routing`` selects ``WAITING_FOR_GPU``, transitions the front runnable job to
        ``WAITING_FOR_GPU`` with ``escalation_required`` set and returns ``None``.
        """
        with file_lock(self.lock_path):
            doc = self._read_unlocked()
            jobs = [CLPJob.from_dict(j) for j in doc["jobs"]]

            if any(j.state == JobState.RUNNING.value for j in jobs):
                return None

            now = utc_now_iso()
            exhausted_changed = False
            candidate_idx: Optional[int] = None
            for idx, job in enumerate(jobs):
                if job.state in (
                    JobState.PENDING.value,
                    JobState.WAITING_FOR_GPU.value,
                    JobState.FAILED_RETRYABLE.value,
                ):
                    if job.retry_count >= job.max_retries:
                        job.state = JobState.REJECTED.value
                        job.completed_at = job.completed_at or now
                        job.worker_pid = None
                        job.escalation_required = False
                        job.updated_at = now
                        if not job.last_error:
                            job.last_error = f"max_retries_exhausted({job.retry_count}/{job.max_retries})"
                        doc["jobs"][idx] = job.to_dict()
                        doc["consecutive_failures"] = int(doc.get("consecutive_failures", 0)) + 1
                        exhausted_changed = True
                        continue
                    candidate_idx = idx
                    break

            if candidate_idx is None:
                if exhausted_changed:
                    self._write_unlocked(doc)
                return None

            job = jobs[candidate_idx]

            if routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                job.state = JobState.WAITING_FOR_GPU.value
                job.compute_target = ComputeTarget.NONE.value
                job.escalation_required = bool(routing.escalation_required)
                job.gpu_runtime_status = routing.to_runtime_status()
                job.updated_at = now
                doc["jobs"][candidate_idx] = job.to_dict()
                self._write_unlocked(doc)
                return None

            job.state = JobState.RUNNING.value
            job.compute_target = routing.compute_target
            job.escalation_required = False
            job.gpu_runtime_status = routing.to_runtime_status()
            job.worker_pid = int(worker_pid if worker_pid is not None else os.getpid())
            if not job.started_at:
                job.started_at = now
            job.heartbeat_at = now
            job.updated_at = now
            doc["jobs"][candidate_idx] = job.to_dict()
            self._write_unlocked(doc)
            return job


# ---------------------------------------------------------------------------
# Atomic YC §11-12 Dashboard Writer (data, training, performance, health)
# ---------------------------------------------------------------------------


def build_dashboard_payload(
    queue: CLPQueue,
    *,
    hf_revision: str = "",
    trigger_eval: Optional[TriggerEvaluation] = None,
    routing: Optional[ComputeRoutingDecision] = None,
    worker_protection_active: bool = True,
    last_error: Optional[str] = None,
    now_iso: Optional[str] = None,
    extra_data: Optional[Mapping[str, Any]] = None,
    extra_training: Optional[Mapping[str, Any]] = None,
    extra_performance: Optional[Mapping[str, Any]] = None,
    extra_health: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the YC §11-12 dashboard document with `data`, `training`, `performance`, and `health`."""
    ts = now_iso or utc_now_iso()
    doc = queue.load_document()
    jobs = [CLPJob.from_dict(j) for j in doc.get("jobs", [])]

    state_counts: Dict[str, int] = {s: 0 for s in VALID_JOB_STATES}
    for job in jobs:
        state_counts[job.state] = state_counts.get(job.state, 0) + 1

    active_job = next((j for j in jobs if j.state == JobState.RUNNING.value), None)
    if active_job is None:
        active_job = next(
            (j for j in jobs if j.state in (JobState.WAITING_FOR_GPU.value, JobState.PENDING.value)),
            None,
        )

    completed_jobs = [j for j in jobs if j.state == JobState.COMPLETED.value]
    last_completed = completed_jobs[-1] if completed_jobs else None
    failed_or_rejected = [
        j for j in jobs if j.state in (JobState.FAILED_RETRYABLE.value, JobState.REJECTED.value)
    ]

    effective_rev = hf_revision
    if not effective_rev and active_job is not None:
        effective_rev = active_job.hf_revision
    if not effective_rev and last_completed is not None:
        effective_rev = last_completed.hf_revision

    # Section 1: data
    if trigger_eval is not None:
        min_req = int(trigger_eval.thresholds.get("min_new_specimens", 30))
        data_section: Dict[str, Any] = {
            "hf_revision": effective_rev,
            "dataset_fingerprint": trigger_eval.dataset_fingerprint,
            "total_eligible_specimens": trigger_eval.total_eligible_specimens,
            "new_eligible_specimens": trigger_eval.new_eligible_specimens,
            "trigger_min_specimens": min_req,
            "specimens_remaining_to_trigger": max(0, min_req - trigger_eval.new_eligible_specimens),
            "class_counts": dict(trigger_eval.class_counts),
            "domain_counts": dict(trigger_eval.domain_counts),
            "domain_coverage_status": trigger_eval.domain_coverage_status,
            "staging_applicability_notes": list(trigger_eval.applicability_notes),
            "dev_val_specimens": trigger_eval.dev_val_specimens,
            "integrity_failures": trigger_eval.integrity_failures,
            "duplicate_fingerprint": trigger_eval.duplicate_fingerprint,
            "trigger_ready": trigger_eval.should_trigger,
            "trigger_reasons": list(trigger_eval.reasons) + list(trigger_eval.applicability_notes),
        }
    else:
        data_section = {
            "hf_revision": effective_rev,
            "dataset_fingerprint": active_job.dataset_fingerprint if active_job else "",
            "total_eligible_specimens": len(doc.get("trained_specimen_ids", [])),
            "new_eligible_specimens": active_job.new_eligible_specimens if active_job else 0,
            "trigger_min_specimens": 30,
            "specimens_remaining_to_trigger": 30,
            "class_counts": {},
            "domain_counts": {},
            "dev_val_specimens": 0,
            "integrity_failures": 0,
            "duplicate_fingerprint": False,
            "trigger_ready": False,
            "trigger_reasons": ["not_evaluated"],
        }

    # Section 2: training
    recent_jobs = [
        {
            "run_id": j.run_id,
            "state": j.state,
            "hf_revision": j.hf_revision,
            "dataset_fingerprint": j.dataset_fingerprint,
            "new_eligible_specimens": j.new_eligible_specimens,
            "compute_target": j.compute_target,
            "checkpoint_path": j.checkpoint_path,
            "retry_count": j.retry_count,
            "escalation_required": j.escalation_required,
            "created_at": j.created_at,
            "updated_at": j.updated_at,
            "last_error": j.last_error,
        }
        for j in jobs[-10:]
    ]
    queue_depth = sum(state_counts[s] for s in ACTIVE_OR_QUEUED_STATES) + state_counts[JobState.FAILED_RETRYABLE.value]
    training_section: Dict[str, Any] = {
        "queue_depth": queue_depth,
        "state_counts": state_counts,
        "active_run_id": active_job.run_id if active_job else None,
        "active_state": active_job.state if active_job else None,
        "active_compute_target": active_job.compute_target if active_job else None,
        "active_checkpoint_path": active_job.checkpoint_path if active_job else None,
        "last_completed_run_id": last_completed.run_id if last_completed else None,
        "last_completed_at": last_completed.completed_at if last_completed else None,
        "last_completed_hf_revision": last_completed.hf_revision if last_completed else None,
        "last_completed_dataset_fingerprint": last_completed.dataset_fingerprint if last_completed else None,
        "total_completed_runs": len(completed_jobs),
        "total_failed_or_rejected_runs": len(failed_or_rejected),
        "candidate_only_mode": True,
        "recent_jobs": recent_jobs,
    }

    # Section 3: performance
    perf_history = [
        {
            "run_id": j.run_id,
            "completed_at": j.completed_at or j.updated_at,
            "hf_revision": j.hf_revision,
            "dataset_fingerprint": j.dataset_fingerprint,
            "compute_target": j.compute_target,
            "new_eligible_specimens": j.new_eligible_specimens,
            "metrics_summary": dict(j.metrics_summary),
        }
        for j in completed_jobs[-20:]
    ]
    performance_section: Dict[str, Any] = {
        "latest_candidate_metrics": dict(last_completed.metrics_summary) if last_completed else {},
        "champion_promoted": False,
        "history": perf_history,
    }

    # Section 4: health
    any_waiting_escalation = any(
        j.state == JobState.WAITING_FOR_GPU.value and j.escalation_required for j in jobs
    )
    routing_escalation = bool(routing.escalation_required) if routing is not None else False
    escalation_required = any_waiting_escalation or routing_escalation

    escalation_reason: Optional[str] = None
    if routing is not None and routing.escalation_required:
        escalation_reason = routing.reason
    elif any_waiting_escalation:
        wj = next(j for j in jobs if j.state == JobState.WAITING_FOR_GPU.value and j.escalation_required)
        escalation_reason = str(
            (wj.gpu_runtime_status or {}).get("reason") or wj.last_error or "waiting_for_gpu_escalation"
        )

    consecutive_failures = int(doc.get("consecutive_failures", 0))
    integrity_fails = int(trigger_eval.integrity_failures) if trigger_eval is not None else 0
    if last_error or consecutive_failures >= 3 or integrity_fails > 0:
        health_status = "error" if (last_error or consecutive_failures >= 3) else "degraded"
    elif escalation_required or state_counts[JobState.WAITING_FOR_GPU.value] > 0:
        health_status = "waiting_for_gpu"
    elif consecutive_failures > 0:
        health_status = "degraded"
    else:
        health_status = "healthy"

    health_section: Dict[str, Any] = {
        "status": health_status,
        "escalation_required": escalation_required,
        "escalation_reason": escalation_reason,
        "compute_routing": routing.to_runtime_status() if routing is not None else {},
        "worker_protection_active": bool(worker_protection_active),
        "consecutive_failures": consecutive_failures,
        "stale_recoveries_total": int(doc.get("stale_recoveries_total", 0)),
        "last_loop_tick_at": ts,
        "last_error": last_error or (active_job.last_error if active_job else None),
    }

    if extra_data:
        data_section.update(dict(extra_data))
    if extra_training:
        training_section.update(dict(extra_training))
    if extra_performance:
        # Never allow extra_performance to claim automatic champion promotion
        perf_update = dict(extra_performance)
        perf_update["champion_promoted"] = False
        performance_section.update(perf_update)
    if extra_health:
        health_section.update(dict(extra_health))

    return {
        "schema": CLP_DASHBOARD_SCHEMA,
        "updated_at": ts,
        "staging": queue.staging,
        "hf_revision": effective_rev,
        "data": data_section,
        "training": training_section,
        "performance": performance_section,
        "health": health_section,
    }


def write_dashboard_atomic(
    dashboard_path: Path | str,
    queue: CLPQueue,
    *,
    hf_revision: str = "",
    trigger_eval: Optional[TriggerEvaluation] = None,
    routing: Optional[ComputeRoutingDecision] = None,
    worker_protection_active: bool = True,
    last_error: Optional[str] = None,
    now_iso: Optional[str] = None,
    extra_data: Optional[Mapping[str, Any]] = None,
    extra_training: Optional[Mapping[str, Any]] = None,
    extra_performance: Optional[Mapping[str, Any]] = None,
    extra_health: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and atomically write ``dashboard.json`` (temp + fsync + os.replace)."""
    payload = build_dashboard_payload(
        queue,
        hf_revision=hf_revision,
        trigger_eval=trigger_eval,
        routing=routing,
        worker_protection_active=worker_protection_active,
        last_error=last_error,
        now_iso=now_iso,
        extra_data=extra_data,
        extra_training=extra_training,
        extra_performance=extra_performance,
        extra_health=extra_health,
    )
    atomic_write_json(dashboard_path, payload)
    return payload
