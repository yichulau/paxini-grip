"""Frictionless batch-based ground-truth collection for factory Worker Mode (Section 13).

Select or scan a batch **once**; every subsequent eligible tactile episode automatically
inherits the verified ``product_identity``, ``batch_id``, ``verified_condition``,
``label_provenance`` and an auto-incrementing ``specimen_id`` until the batch changes.

Two strictly separate concepts
------------------------------
- **Product identity** (:class:`ProductIdentity`) — *what* the item is, e.g.
  ``White sandwich bread`` or ``Brioche bun``. Knowing a product is white bread
  NEVER establishes whether it is fresh, stale, soft or firm.
- **Verified condition** (:class:`VerifiedCondition`) — the *independently verified*
  quality state, e.g. ``verified_fresh`` / ``verified_stale`` / ``verified_underproofed``.
  This (and only this) becomes ``ground_truth_label``.

HARD INVARIANT — never learn from ourselves
-------------------------------------------
``ground_truth_label`` ONLY comes from independently verified batch, lab or supervisor
metadata. Model predictions may be stored as ``model_prediction_before_update`` for
evaluation, but any attempt to establish ground truth with provenance
``model_prediction`` (or any other model-derived provenance) raises ``ValueError``.

Durability
----------
Every mutation is an event appended (``fsync``) to an append-only JSONL journal and
then reflected in an atomic JSON snapshot. On restart the snapshot is loaded and any
journal events newer than the snapshot are replayed, so a crash or power cut never
loses today's progress, accepted / rejected counts or verified batch metadata.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
from uuid import uuid4

SCHEMA_STATE = "paxini_batch_collection_state_v1"
SCHEMA_EVENT = "paxini_batch_collection_event_v1"
SCHEMA_TASK_SCHEDULE = "paxini_batch_task_schedule_v1"

MAX_TARGET_SPECIMENS = 10000
_BATCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _slug(text: str) -> str:
    s = re.sub(r"[^0-9a-z]+", "_", str(text).strip().lower())
    return s.strip("_")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class BatchCodeError(ValueError):
    """Raised when a QR / barcode / task code cannot be parsed into a verified batch task."""


class BatchConflictError(ValueError):
    """Raised when a re-scanned batch ID disagrees with its already verified metadata."""


class BatchNotReadyError(RuntimeError):
    """Raised when recording is attempted without an active, incomplete batch."""


# ---------------------------------------------------------------------------
# Verified condition (bread quality) vs Product identity
# ---------------------------------------------------------------------------


class VerifiedCondition(str, Enum):
    """Independently verified bread quality / condition (the ONLY ground-truth label source)."""

    FRESH = "verified_fresh"
    STALE = "verified_stale"
    UNDERPROOFED = "verified_underproofed"
    OVERPROOFED = "verified_overproofed"
    SOFT = "verified_soft"
    FIRM = "verified_firm"

    @property
    def display_name(self) -> str:
        return "Independently verified " + self.value.split("_", 1)[1]

    @classmethod
    def parse(cls, raw: Union[str, "VerifiedCondition"]) -> "VerifiedCondition":
        if isinstance(raw, VerifiedCondition):
            return raw
        s = _slug(str(raw))
        for prefix in ("independently_verified_", "independent_verified_", "verified_", "independently_"):
            if s.startswith(prefix):
                s = s[len(prefix):]
                break
        s = {"under_proofed": "underproofed", "over_proofed": "overproofed"}.get(s, s)
        candidate = f"verified_{s}"
        for member in cls:
            if member.value == candidate:
                return member
        raise ValueError(
            f"Unknown verified condition {raw!r}; expected one of "
            + ", ".join(m.value for m in cls)
        )


VERIFIED_CONDITION_LABELS: frozenset[str] = frozenset(m.value for m in VerifiedCondition)


def is_verified_condition_label(label: Union[str, VerifiedCondition]) -> bool:
    """Return True if ``label`` belongs to the bread-condition vocabulary (``verified_*``)."""
    if isinstance(label, VerifiedCondition):
        return True
    slug = _slug(str(label or ""))
    return bool(slug) and (slug in VERIFIED_CONDITION_LABELS or slug.startswith("verified_"))


def check_label_vocabulary_compatibility(
    label: Union[str, VerifiedCondition],
    active_model_classes: Sequence[str],
    *,
    allow_new_non_condition_classes: bool = False,
) -> Tuple[bool, str]:
    """Fail-closed check that ``label`` is compatible with ``active_model_classes``.

    Prevents bread condition labels (``verified_fresh``, ``verified_stale``, ...) or
    other out-of-vocabulary labels from silently mutating or expanding a legacy product
    classifier (such as Gen-3's 7-class product model).
    """
    slug = _slug(label.value if isinstance(label, VerifiedCondition) else str(label or ""))
    if not slug:
        return False, "empty_label"
    vocab = {_slug(str(c)) for c in active_model_classes if str(c).strip()}
    if slug in vocab:
        return True, "compatible"
    if is_verified_condition_label(slug):
        return False, f"condition_label_incompatible_with_model_vocabulary:{slug}"
    if allow_new_non_condition_classes:
        return True, "allowed_new_non_condition_class"
    return False, f"label_outside_model_vocabulary:{slug}"


class LabelProvenance(str, Enum):
    """Allowed independent sources for ``ground_truth_label``."""

    INDEPENDENT_BATCH_VERIFICATION = "independent_batch_verification"
    SUPERVISOR_VERIFICATION = "supervisor_verification"
    LAB_REFERENCE_TEST = "lab_reference_test"
    PREASSIGNED_TASK_SCHEDULE = "preassigned_task_schedule"


FORBIDDEN_GROUND_TRUTH_PROVENANCE = frozenset(
    {
        "model_prediction",
        "model",
        "model_output",
        "prediction",
        "self_training",
        "self_label",
        "pseudo_label",
        "pseudolabel",
        "auto_label",
        "online_learning",
    }
)


def validate_ground_truth_provenance(provenance: Union[str, LabelProvenance]) -> LabelProvenance:
    """Return the validated provenance or raise ``ValueError`` (model predictions are NEVER ground truth)."""
    if isinstance(provenance, LabelProvenance):
        return provenance
    key = _slug(str(provenance))
    if key in FORBIDDEN_GROUND_TRUTH_PROVENANCE or key.startswith("model"):
        raise ValueError(
            f"Refusing ground truth with provenance {provenance!r}: model predictions must never be "
            "used as ground truth (store them as model_prediction_before_update instead)."
        )
    for member in LabelProvenance:
        if member.value == key:
            return member
    raise ValueError(
        f"Unknown ground-truth provenance {provenance!r}; expected one of "
        + ", ".join(m.value for m in LabelProvenance)
    )


# Condition words that describe *quality*, never *product identity*.
QUALITY_TERMS_FORBIDDEN_IN_PRODUCT = frozenset(
    {"fresh", "stale", "underproofed", "overproofed", "under", "over", "verified", "day_old"}
)

KNOWN_PRODUCTS: Dict[str, str] = {
    "white_sandwich_bread": "White sandwich bread",
    "wholemeal_sandwich_bread": "Wholemeal sandwich bread",
    "brioche_bun": "Brioche bun",
    "burger_bun": "Burger bun",
    "baguette": "Baguette",
    "banh_mi": "Bánh mì",
    "croissant": "Croissant",
    "sourdough_loaf": "Sourdough loaf",
    "ciabatta": "Ciabatta",
    "pretzel": "Pretzel",
    "dinner_roll": "Dinner roll",
}


@dataclass(frozen=True)
class ProductIdentity:
    """What the item IS. Never encodes freshness / softness / quality."""

    product_id: str
    display_name: str = ""

    def __post_init__(self) -> None:
        raw_str = str(self.product_id or "").strip().lower()
        pid = _slug(self.product_id)
        if raw_str.startswith("negative|") or pid == "negative" or pid.startswith("negative_"):
            raise ValueError(
                f"product_identity {self.product_id!r} belongs to the non-bread 'negative|' namespace; "
                "negative controls must never enter bread BatchCollectionSession."
            )
        if not pid:
            raise ValueError("product_identity must be non-empty")
        tokens = set(pid.split("_"))
        if "day_old" in pid:
            tokens.add("day_old")
        leaked = sorted(tokens & QUALITY_TERMS_FORBIDDEN_IN_PRODUCT)
        if leaked:
            raise ValueError(
                f"product_identity {self.product_id!r} encodes quality term(s) {leaked}; product identity "
                "(e.g. 'white_sandwich_bread') must be kept separate from verified_condition "
                "(e.g. 'verified_fresh')."
            )
        object.__setattr__(self, "product_id", pid)
        if not self.display_name:
            object.__setattr__(
                self, "display_name", KNOWN_PRODUCTS.get(pid, pid.replace("_", " ").capitalize())
            )

    @classmethod
    def parse(cls, raw: Union[str, "ProductIdentity", Mapping[str, Any]], display_name: str = "") -> "ProductIdentity":
        if isinstance(raw, ProductIdentity):
            return raw
        if isinstance(raw, Mapping):
            return cls(
                product_id=str(raw.get("product_id") or raw.get("id") or raw.get("name") or ""),
                display_name=str(raw.get("display_name") or raw.get("product_name") or display_name or ""),
            )
        text = str(raw).strip()
        if text.lower().startswith("negative|"):
            raise ValueError(
                f"product_identity {raw!r} belongs to the non-bread 'negative|' namespace; "
                "negative controls must never enter bread BatchCollectionSession."
            )
        slug = _slug(text)
        name = display_name or (KNOWN_PRODUCTS.get(slug) or (text if (" " in text or text[:1].isupper()) else ""))
        return cls(product_id=slug, display_name=name)

    def to_dict(self) -> Dict[str, str]:
        return {"product_id": self.product_id, "display_name": self.display_name}


# ---------------------------------------------------------------------------
# Batch Task
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchTask:
    """One verified collection task, e.g. 50 independently verified fresh white sandwich breads."""

    batch_id: str
    product: ProductIdentity
    verified_condition: VerifiedCondition
    target_specimens: int = 50
    task_id: str = ""
    label_provenance: LabelProvenance = LabelProvenance.INDEPENDENT_BATCH_VERIFICATION
    verified_by: str = ""
    verified_at_utc: str = ""
    site_id: str = ""
    notes: str = ""
    source: str = "manual"
    storage_duration_hours: Optional[float] = None

    def __post_init__(self) -> None:
        bid = str(self.batch_id).strip()
        if not _BATCH_ID_RE.match(bid):
            raise ValueError(
                f"Invalid batch_id {self.batch_id!r} (letters, digits, '.', '_', '-'; max 64 chars)"
            )
        object.__setattr__(self, "batch_id", bid)
        object.__setattr__(self, "product", ProductIdentity.parse(self.product))
        object.__setattr__(self, "verified_condition", VerifiedCondition.parse(self.verified_condition))
        object.__setattr__(self, "label_provenance", validate_ground_truth_provenance(self.label_provenance))
        try:
            target = int(self.target_specimens)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"target_specimens must be an integer, got {self.target_specimens!r}") from exc
        if not (1 <= target <= MAX_TARGET_SPECIMENS):
            raise ValueError(f"target_specimens must be within 1..{MAX_TARGET_SPECIMENS}, got {target}")
        object.__setattr__(self, "target_specimens", target)
        object.__setattr__(self, "task_id", str(self.task_id or "").strip())
        if self.storage_duration_hours is not None:
            age_f = float(self.storage_duration_hours)
            if age_f < 0.0:
                raise ValueError(f"storage_duration_hours must be >= 0, got {self.storage_duration_hours!r}")
            object.__setattr__(self, "storage_duration_hours", round(age_f, 2))

    @property
    def product_identity(self) -> str:
        return self.product.product_id

    @property
    def ground_truth_label(self) -> str:
        return self.verified_condition.value

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "batch_id": self.batch_id,
            "task_id": self.task_id,
            "product_identity": self.product.product_id,
            "product_name": self.product.display_name,
            "verified_condition": self.verified_condition.value,
            "target_specimens": int(self.target_specimens),
            "label_provenance": self.label_provenance.value,
            "verified_by": self.verified_by,
            "verified_at_utc": self.verified_at_utc,
            "site_id": self.site_id,
            "notes": self.notes,
            "source": self.source,
        }
        if self.storage_duration_hours is not None:
            out["storage_duration_hours"] = float(self.storage_duration_hours)
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, source: str = "manual") -> "BatchTask":
        lower = {_slug(str(k)): v for k, v in raw.items()}

        def pick(*names: str, default: Any = None) -> Any:
            for n in names:
                if n in lower and lower[n] not in (None, ""):
                    return lower[n]
            return default

        product_raw = pick("product_identity", "product_id", "product", "prod", "sku")
        batch_raw = pick("batch_id", "batch", "lot", "lot_id")
        cond_raw = pick("verified_condition", "condition", "cond", "quality")
        if product_raw is None:
            raise BatchCodeError("Batch code is missing the product identity (PROD=...)")
        if batch_raw is None:
            raise BatchCodeError("Batch code is missing the batch ID (BATCH=...)")
        if cond_raw is None:
            raise BatchCodeError("Batch code is missing the independently verified condition (COND=...)")
        product = ProductIdentity.parse(product_raw, display_name=str(pick("product_name", "name", default="") or ""))
        raw_age = pick("storage_duration_hours", "age_hours", "age_h", default=None)
        parsed_age: Optional[float] = None
        if raw_age is not None and str(raw_age).strip() != "":
            try:
                parsed_age = float(raw_age)
            except (TypeError, ValueError) as exc:
                raise BatchCodeError(f"Invalid storage_duration_hours {raw_age!r}") from exc
        try:
            return cls(
                batch_id=str(batch_raw),
                product=product,
                verified_condition=VerifiedCondition.parse(str(cond_raw)),
                target_specimens=int(pick("target_specimens", "target", "n", "count", "specimens", default=50)),
                task_id=str(pick("task_id", "task", default="") or ""),
                label_provenance=validate_ground_truth_provenance(
                    str(pick("label_provenance", "provenance", "prov", default=LabelProvenance.INDEPENDENT_BATCH_VERIFICATION.value))
                ),
                verified_by=str(pick("verified_by", "verifier", "by", "qa", default="") or ""),
                verified_at_utc=str(pick("verified_at_utc", "verified_at", default="") or ""),
                site_id=str(pick("site_id", "site", default="") or ""),
                notes=str(pick("notes", "note", default="") or ""),
                source=str(pick("source", default=source) or source),
                storage_duration_hours=parsed_age,
            )
        except BatchCodeError:
            raise
        except ValueError as exc:
            # Preserve the hard model-prediction refusal as a plain ValueError message.
            raise BatchCodeError(str(exc)) from exc

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BatchTask":
        return cls.from_mapping(raw, source=str(raw.get("source", "manual")))


# ---------------------------------------------------------------------------
# QR / Barcode parsing & preassigned task schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSchedule:
    """Preassigned daily task list authored by an administrator / QA lab."""

    tasks: Tuple[BatchTask, ...]
    site_id: str = ""
    date: str = ""

    def lookup(self, task_id: str) -> Optional[BatchTask]:
        key = str(task_id).strip().lower()
        for task in self.tasks:
            if task.task_id.lower() == key or task.batch_id.lower() == key:
                return task
        return None

    def next_after(self, current_task_id: Optional[str], *, skip: Iterable[str] = ()) -> Optional[BatchTask]:
        """Next preassigned task after ``current_task_id`` that is not in ``skip`` (batch IDs)."""
        skipped = {s.lower() for s in skip}
        ordered = list(self.tasks)
        start = 0
        if current_task_id:
            for i, task in enumerate(ordered):
                if task.task_id.lower() == str(current_task_id).lower():
                    start = i + 1
                    break
        for task in ordered[start:] + ordered[:start]:
            if task.batch_id.lower() not in skipped:
                return task
        return None


def load_task_schedule(path: Union[str, Path]) -> TaskSchedule:
    """Load a JSON schedule (``{"tasks": [...]}`` or a bare list)."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    entries = raw.get("tasks", []) if isinstance(raw, Mapping) else raw
    if not isinstance(entries, list):
        raise BatchCodeError(f"Task schedule {p} must contain a 'tasks' list")
    site = str(raw.get("site_id", "")) if isinstance(raw, Mapping) else ""
    date = str(raw.get("date", "")) if isinstance(raw, Mapping) else ""
    tasks: List[BatchTask] = []
    seen: set = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise BatchCodeError(f"Task schedule entry #{i} must be an object")
        merged = dict(entry)
        merged.setdefault("source", "preassigned")
        if site:
            merged.setdefault("site_id", site)
        merged.setdefault("label_provenance", LabelProvenance.PREASSIGNED_TASK_SCHEDULE.value)
        task = BatchTask.from_mapping(merged, source="preassigned")
        if not task.task_id:
            task = BatchTask.from_mapping({**merged, "task_id": f"T{i + 1:03d}"}, source="preassigned")
        if task.task_id.lower() in seen:
            raise BatchCodeError(f"Duplicate task_id {task.task_id!r} in schedule {p}")
        seen.add(task.task_id.lower())
        tasks.append(task)
    return TaskSchedule(tasks=tuple(tasks), site_id=site, date=date)


def _split_kv_payload(code: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in re.split(r"[|;&\n\r]+", code):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
        elif ":" in part:
            k, v = part.split(":", 1)
        else:
            raise BatchCodeError(f"Malformed batch code segment {part!r} (expected KEY=VALUE)")
        out[k.strip()] = v.strip()
    return out


def parse_batch_code(
    code: str,
    *,
    schedule: Optional[TaskSchedule] = None,
    source: str = "qr",
) -> BatchTask:
    """Parse a scanned QR / barcode into a :class:`BatchTask`.

    Supported formats:
      - JSON: ``{"product": "white_sandwich_bread", "batch_id": "B20261225-01", "condition": "verified_fresh", "target": 50}``
      - Key/value: ``PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=50`` (``|`` or ``;``)
      - Preassigned task ID: ``T-0001`` / ``TASK=T-0001`` / ``{"task_id": "T-0001"}`` looked up in ``schedule``.
    """
    text = str(code or "").strip().strip("\x00")
    if not text:
        raise BatchCodeError("Empty batch code")
    for prefix in ("PAXINI:", "paxini:", "PXG:", "pxg:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    payload: Optional[Dict[str, Any]] = None
    if text.startswith("{"):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise BatchCodeError(f"Invalid JSON batch code: {exc.msg}") from exc
        if not isinstance(loaded, Mapping):
            raise BatchCodeError("JSON batch code must be an object")
        payload = dict(loaded)
    elif "=" in text or (":" in text and ("|" in text or ";" in text)):
        payload = _split_kv_payload(text)

    if payload is not None:
        lower_keys = {_slug(k) for k in payload}
        has_full = bool(lower_keys & {"product", "prod", "product_id", "product_identity", "sku"})
        task_ref = None
        for k, v in payload.items():
            if _slug(k) in ("task", "task_id"):
                task_ref = str(v)
        if not has_full and task_ref:
            return _lookup_task(task_ref, schedule)
        return BatchTask.from_mapping(payload, source=source)

    # Bare token -> preassigned task ID (or batch ID) lookup.
    return _lookup_task(text, schedule)


def _lookup_task(task_ref: str, schedule: Optional[TaskSchedule]) -> BatchTask:
    ref = str(task_ref).strip()
    if schedule is None:
        raise BatchCodeError(f"Task {ref!r} cannot be resolved: no preassigned task schedule loaded")
    task = schedule.lookup(ref)
    if task is None:
        raise BatchCodeError(f"Task {ref!r} not found in preassigned task schedule")
    return task


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeRecord:
    """One tactile pinch episode (accepted, rejected or undone)."""

    episode_id: str
    seq: int
    recorded_at_utc: str
    status: str
    batch_id: str
    task_id: str
    product_identity: str
    product_name: str
    verified_condition: str
    ground_truth_label: str
    label_provenance: str
    specimen_id: Optional[str]
    specimen_index: Optional[int]
    reject_reason: str = ""
    quality: Dict[str, Any] = field(default_factory=dict)
    model_prediction_before_update: Optional[Dict[str, Any]] = None
    data_ref: Optional[str] = None
    worker_id: str = ""
    # Additive v2.1 hotfix fields separating raw recording save from training eligibility
    recording_saved: bool = False
    training_eligible: bool = False
    training_eligibility_reasons: Tuple[str, ...] = ()
    quality_grade: str = ""
    qc_flags: Tuple[str, ...] = ()
    finger_count: int = 0
    active_fingers: Tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EpisodeRecord":
        status = str(raw.get("status", "accepted"))
        default_saved = bool(raw.get("data_ref")) or status == "accepted"
        default_elig = status == "accepted"
        return cls(
            episode_id=str(raw["episode_id"]),
            seq=int(raw.get("seq", 0)),
            recorded_at_utc=str(raw.get("recorded_at_utc", "")),
            status=status,
            batch_id=str(raw.get("batch_id", "")),
            task_id=str(raw.get("task_id", "")),
            product_identity=str(raw.get("product_identity", "")),
            product_name=str(raw.get("product_name", "")),
            verified_condition=str(raw.get("verified_condition", "")),
            ground_truth_label=str(raw.get("ground_truth_label", "")),
            label_provenance=str(raw.get("label_provenance", "")),
            specimen_id=raw.get("specimen_id"),
            specimen_index=(int(raw["specimen_index"]) if raw.get("specimen_index") is not None else None),
            reject_reason=str(raw.get("reject_reason", "")),
            quality=dict(raw.get("quality") or {}),
            model_prediction_before_update=(
                dict(raw["model_prediction_before_update"])
                if isinstance(raw.get("model_prediction_before_update"), Mapping)
                else None
            ),
            data_ref=raw.get("data_ref"),
            worker_id=str(raw.get("worker_id", "")),
            recording_saved=bool(raw.get("recording_saved", default_saved)),
            training_eligible=bool(raw.get("training_eligible", default_elig)),
            training_eligibility_reasons=tuple(str(r) for r in (raw.get("training_eligibility_reasons") or ())),
            quality_grade=str(raw.get("quality_grade", "")),
            qc_flags=tuple(str(f) for f in (raw.get("qc_flags") or ())),
            finger_count=int(raw.get("finger_count", 0)),
            active_fingers=tuple(str(f) for f in (raw.get("active_fingers") or ())),
        )


@dataclass(frozen=True)
class SpecimenRecord:
    """One physical specimen with its independently verified ground truth and full audit trail."""

    specimen_id: str
    specimen_index: int
    batch_id: str
    task_id: str
    product_identity: str
    product_name: str
    verified_condition: str
    ground_truth_label: str
    label_provenance: str
    status: str
    episode_ids: Tuple[str, ...]
    recorded_at_utc: str
    confirmed: bool = False
    confirmed_by: str = ""
    corrections: Tuple[Dict[str, Any], ...] = ()
    supervisor_verification: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SpecimenRecord":
        return cls(
            specimen_id=str(raw["specimen_id"]),
            specimen_index=int(raw["specimen_index"]),
            batch_id=str(raw["batch_id"]),
            task_id=str(raw.get("task_id", "")),
            product_identity=str(raw["product_identity"]),
            product_name=str(raw.get("product_name", "")),
            verified_condition=str(raw["verified_condition"]),
            ground_truth_label=str(raw["ground_truth_label"]),
            label_provenance=str(raw["label_provenance"]),
            status=str(raw.get("status", "recorded")),
            episode_ids=tuple(str(e) for e in raw.get("episode_ids", ())),
            recorded_at_utc=str(raw.get("recorded_at_utc", "")),
            confirmed=bool(raw.get("confirmed", False)),
            confirmed_by=str(raw.get("confirmed_by", "")),
            corrections=tuple(dict(c) for c in raw.get("corrections", ())),
            supervisor_verification=(
                dict(raw["supervisor_verification"])
                if isinstance(raw.get("supervisor_verification"), Mapping)
                else None
            ),
        )


@dataclass(frozen=True)
class BatchProgress:
    """HUD-ready progress snapshot for the active batch and today's totals."""

    batch_id: Optional[str]
    task_id: str
    product_identity: str
    product_name: str
    verified_condition: str
    condition_display: str
    accepted: int
    rejected: int
    target: int
    next_specimen_index: Optional[int]
    next_specimen_id: Optional[str]
    complete: bool
    today: str
    today_accepted: int
    today_rejected: int
    today_undone: int
    saved: int = 0
    training_eligible: int = 0
    today_saved: int = 0
    today_training_eligible: int = 0

    @property
    def has_batch(self) -> bool:
        return self.batch_id is not None


@dataclass(frozen=True)
class BatchSelection:
    task: BatchTask
    resumed: bool
    next_specimen_id: str
    next_specimen_index: int
    complete: bool


@dataclass(frozen=True)
class UndoResult:
    undone: Optional[EpisodeRecord]
    reason: str = ""
    hook_errors: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.undone is not None


def specimen_id_for(batch_id: str, index: int) -> str:
    return f"{batch_id}-S{int(index):04d}"


# ---------------------------------------------------------------------------
# Durable session
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _fresh_state() -> Dict[str, Any]:
    return {
        "schema": SCHEMA_STATE,
        "seq": 0,
        "active_batch_id": None,
        "batches": {},
        "specimens": {},
        "episodes": [],
        "daily": {},
        "updated_at_utc": "",
    }


UndoHook = Callable[[EpisodeRecord], None]


class BatchCollectionSession:
    """Durable, hands-free batch ground-truth collection session.

    Args:
        root_dir: Directory holding ``batch_events.jsonl`` (append-only journal) and
            ``batch_session_state.json`` (atomic snapshot).
        worker_id: Worker / device identifier stamped on every episode.
        clock: Injectable UTC clock (tests).
        local_day_fn: Maps a UTC datetime to the local ``YYYY-MM-DD`` day key for "today".
    """

    STATE_FILENAME = "batch_session_state.json"
    JOURNAL_FILENAME = "batch_events.jsonl"

    def __init__(
        self,
        root_dir: Union[str, Path],
        *,
        worker_id: str = "",
        clock: Optional[Callable[[], datetime]] = None,
        local_day_fn: Optional[Callable[[datetime], str]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root_dir / self.STATE_FILENAME
        self.journal_path = self.root_dir / self.JOURNAL_FILENAME
        self.worker_id = str(worker_id or "")
        self._clock = clock or _utc_now
        self._local_day = local_day_fn or (lambda dt: dt.astimezone().strftime("%Y-%m-%d"))
        self._undo_hooks: List[UndoHook] = []
        self.recovered_events = 0
        self.skipped_corrupt_lines = 0
        self._state: Dict[str, Any] = _fresh_state()
        self._load()

    # ---- Persistence ------------------------------------------------------

    def _load(self) -> None:
        state = _fresh_state()
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and raw.get("schema") == SCHEMA_STATE:
                    state = dict(raw)
            except (OSError, json.JSONDecodeError):
                state = _fresh_state()
        self._state = state
        replayed = 0
        for event in self._iter_journal():
            if int(event.get("seq", 0)) > int(self._state.get("seq", 0)):
                self._apply(event)
                replayed += 1
        self.recovered_events = replayed
        if replayed:
            self._write_snapshot()

    def _iter_journal(self) -> Iterable[Dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        events: List[Dict[str, Any]] = []
        with self.journal_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    # Torn tail write after a power cut: skip, never crash the worker.
                    self.skipped_corrupt_lines += 1
                    continue
                if isinstance(ev, Mapping) and ev.get("schema") == SCHEMA_EVENT:
                    events.append(dict(ev))
        events.sort(key=lambda e: int(e.get("seq", 0)))
        return events

    def _append_journal(self, event: Mapping[str, Any]) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _write_snapshot(self) -> None:
        self._state["updated_at_utc"] = _iso(self._clock())
        _atomic_write_json(self.state_path, self._state)

    def _commit(self, etype: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        now = self._clock()
        event = {
            "schema": SCHEMA_EVENT,
            "seq": int(self._state.get("seq", 0)) + 1,
            "type": etype,
            "at_utc": _iso(now),
            "day": self._local_day(now),
            "worker_id": self.worker_id,
            "payload": dict(payload),
        }
        # Validate deterministically on a scratch copy BEFORE touching disk.
        scratch = copy.deepcopy(self._state)
        self._apply(event, state=scratch)
        self._append_journal(event)
        self._state = scratch
        self._write_snapshot()
        return event

    # ---- Deterministic event application (live + replay) -------------------

    def _apply(self, event: Mapping[str, Any], *, state: Optional[Dict[str, Any]] = None) -> None:
        st = self._state if state is None else state
        etype = event["type"]
        p = event.get("payload", {})
        day = str(event.get("day", ""))
        at = str(event.get("at_utc", ""))
        daily = st.setdefault("daily", {}).setdefault(day, {"accepted": 0, "rejected": 0, "undone": 0})
        daily.setdefault("saved", int(daily.get("accepted", 0)))
        daily.setdefault("training_eligible", int(daily.get("accepted", 0)))

        if etype == "batch_selected":
            task = BatchTask.from_dict(p["task"])  # re-validates provenance on replay
            batches = st.setdefault("batches", {})
            if task.batch_id in batches:
                b = batches[task.batch_id]
                b.setdefault("saved", int(b.get("accepted", 0)))
                b.setdefault("training_eligible", int(b.get("accepted", 0)))
                b["task"]["target_specimens"] = task.target_specimens
                b["complete"] = b["accepted"] >= task.target_specimens
                b["resumed_count"] = int(b.get("resumed_count", 0)) + 1
            else:
                batches[task.batch_id] = {
                    "task": task.to_dict(),
                    "accepted": 0,
                    "rejected": 0,
                    "saved": 0,
                    "training_eligible": 0,
                    "next_index": 1,
                    "complete": False,
                    "started_at_utc": at,
                    "completed_at_utc": None,
                    "supervisor_signoffs": [],
                    "resumed_count": 0,
                }
            st["active_batch_id"] = task.batch_id

        elif etype == "episode_recorded":
            ep = dict(p["episode"])
            validate_ground_truth_provenance(ep["label_provenance"])
            batch = st["batches"][ep["batch_id"]]
            batch.setdefault("saved", int(batch.get("accepted", 0)))
            batch.setdefault("training_eligible", int(batch.get("accepted", 0)))
            is_saved = bool(ep.get("recording_saved", bool(ep.get("data_ref")) or ep["status"] == "accepted"))
            is_elig = bool(ep.get("training_eligible", ep["status"] == "accepted"))
            if is_saved:
                batch["saved"] += 1
                daily["saved"] += 1
            if is_elig:
                batch["training_eligible"] += 1
                daily["training_eligible"] += 1
            if ep["status"] == "accepted":
                idx = int(ep["specimen_index"])
                batch["accepted"] += 1
                batch["next_index"] = idx + 1
                daily["accepted"] += 1
                st.setdefault("specimens", {})[ep["specimen_id"]] = {
                    "specimen_id": ep["specimen_id"],
                    "specimen_index": idx,
                    "batch_id": ep["batch_id"],
                    "task_id": ep["task_id"],
                    "product_identity": ep["product_identity"],
                    "product_name": ep["product_name"],
                    "verified_condition": ep["verified_condition"],
                    "ground_truth_label": ep["ground_truth_label"],
                    "label_provenance": ep["label_provenance"],
                    "status": "recorded",
                    "episode_ids": [ep["episode_id"]],
                    "recorded_at_utc": at,
                    "confirmed": False,
                    "confirmed_by": "",
                    "corrections": [],
                    "supervisor_verification": None,
                }
                target = int(batch["task"]["target_specimens"])
                if batch["accepted"] >= target and not batch["complete"]:
                    batch["complete"] = True
                    batch["completed_at_utc"] = at
            else:
                batch["rejected"] += 1
                daily["rejected"] += 1
            st.setdefault("episodes", []).append(ep)

        elif etype == "episode_undone":
            eid = p["episode_id"]
            ep = next((e for e in st["episodes"] if e["episode_id"] == eid), None)
            if ep is None or ep["status"] == "undone":
                raise ValueError(f"Episode {eid} cannot be undone")
            prior = ep["status"]
            ep["status"] = "undone"
            ep["undone_from_status"] = prior
            ep["undone_at_utc"] = at
            ep["undo_reason"] = str(p.get("reason", ""))
            batch = st["batches"][ep["batch_id"]]
            batch.setdefault("saved", int(batch.get("accepted", 0)))
            batch.setdefault("training_eligible", int(batch.get("accepted", 0)))
            orig_day = str(ep.get("day") or day)
            odaily = st["daily"].setdefault(orig_day, {"accepted": 0, "rejected": 0, "undone": 0})
            odaily.setdefault("saved", int(odaily.get("accepted", 0)))
            odaily.setdefault("training_eligible", int(odaily.get("accepted", 0)))
            was_saved = bool(ep.get("recording_saved", bool(ep.get("data_ref")) or prior == "accepted"))
            was_elig = bool(ep.get("training_eligible", prior == "accepted"))
            if was_saved:
                batch["saved"] = max(0, int(batch["saved"]) - 1)
                odaily["saved"] = max(0, int(odaily["saved"]) - 1)
            if was_elig:
                batch["training_eligible"] = max(0, int(batch["training_eligible"]) - 1)
                odaily["training_eligible"] = max(0, int(odaily["training_eligible"]) - 1)
            if prior == "accepted":
                batch["accepted"] = max(0, batch["accepted"] - 1)
                idx = int(ep["specimen_index"])
                if batch["next_index"] == idx + 1:
                    batch["next_index"] = idx
                odaily["accepted"] = max(0, odaily["accepted"] - 1)
                spec = st["specimens"].get(ep["specimen_id"])
                if spec is not None:
                    spec["status"] = "undone"
                    st.setdefault("undone_specimens", []).append(spec)
                    del st["specimens"][ep["specimen_id"]]
                target = int(batch["task"]["target_specimens"])
                if batch["complete"] and batch["accepted"] < target:
                    batch["complete"] = False
                    batch["completed_at_utc"] = None
            else:
                batch["rejected"] = max(0, batch["rejected"] - 1)
                odaily["rejected"] = max(0, odaily["rejected"] - 1)
            daily["undone"] += 1

        elif etype == "specimen_confirmed":
            spec = st["specimens"][p["specimen_id"]]
            spec["confirmed"] = True
            spec["confirmed_by"] = str(p.get("confirmed_by", ""))
            spec["confirmed_at_utc"] = at

        elif etype == "specimen_corrected":
            spec = st["specimens"][p["specimen_id"]]
            prov = validate_ground_truth_provenance(p["provenance"])
            before = {
                "product_identity": spec["product_identity"],
                "product_name": spec["product_name"],
                "verified_condition": spec["verified_condition"],
                "ground_truth_label": spec["ground_truth_label"],
                "label_provenance": spec["label_provenance"],
            }
            after = dict(before)
            if p.get("verified_condition"):
                cond = VerifiedCondition.parse(p["verified_condition"]).value
                after["verified_condition"] = cond
                after["ground_truth_label"] = cond
            if p.get("product"):
                prod = ProductIdentity.parse(p["product"])
                after["product_identity"] = prod.product_id
                after["product_name"] = prod.display_name
            after["label_provenance"] = prov.value
            spec.update(after)
            spec.setdefault("corrections", []).append(
                {
                    "at_utc": at,
                    "corrected_by": str(p["corrected_by"]),
                    "reason": str(p.get("reason", "")),
                    "provenance": prov.value,
                    "before": before,
                    "after": after,
                }
            )
            for ep in st["episodes"]:
                if ep["episode_id"] in spec["episode_ids"]:
                    ep.update(after)
                    ep["corrected"] = True

        elif etype == "supervisor_verified":
            bid = p["batch_id"]
            signoff = {
                "supervisor_id": str(p["supervisor_id"]),
                "at_utc": at,
                "note": str(p.get("note", "")),
                "specimen_ids": list(p.get("specimen_ids") or []),
            }
            st["batches"][bid].setdefault("supervisor_signoffs", []).append(signoff)
            for sid in signoff["specimen_ids"]:
                if sid in st["specimens"]:
                    st["specimens"][sid]["supervisor_verification"] = {
                        "supervisor_id": signoff["supervisor_id"],
                        "at_utc": at,
                        "note": signoff["note"],
                    }

        elif etype == "batch_cleared":
            st["active_batch_id"] = None

        else:
            raise ValueError(f"Unknown batch collection event type {etype!r}")

        st["seq"] = int(event["seq"])

    # ---- Queries ------------------------------------------------------------

    @property
    def active_task(self) -> Optional[BatchTask]:
        bid = self._state.get("active_batch_id")
        if not bid:
            return None
        return BatchTask.from_dict(self._state["batches"][bid]["task"])

    def _active_batch(self) -> Optional[Dict[str, Any]]:
        bid = self._state.get("active_batch_id")
        return self._state["batches"].get(bid) if bid else None

    @property
    def can_record(self) -> bool:
        b = self._active_batch()
        return b is not None and not b["complete"]

    def today_key(self) -> str:
        return self._local_day(self._clock())

    def progress(self) -> BatchProgress:
        today = self.today_key()
        d = self._state.get("daily", {}).get(today, {"accepted": 0, "rejected": 0, "undone": 0})
        today_saved = int(d.get("saved", d["accepted"]))
        today_elig = int(d.get("training_eligible", d["accepted"]))
        b = self._active_batch()
        if b is None:
            return BatchProgress(
                batch_id=None, task_id="", product_identity="", product_name="",
                verified_condition="", condition_display="", accepted=0, rejected=0,
                target=0, next_specimen_index=None, next_specimen_id=None, complete=False,
                today=today, today_accepted=int(d["accepted"]), today_rejected=int(d["rejected"]),
                today_undone=int(d["undone"]),
                saved=0, training_eligible=0,
                today_saved=today_saved, today_training_eligible=today_elig,
            )
        task = b["task"]
        cond = VerifiedCondition.parse(task["verified_condition"])
        nxt = None if b["complete"] else int(b["next_index"])
        return BatchProgress(
            batch_id=task["batch_id"],
            task_id=task.get("task_id", ""),
            product_identity=task["product_identity"],
            product_name=task["product_name"],
            verified_condition=cond.value,
            condition_display=cond.display_name,
            accepted=int(b["accepted"]),
            rejected=int(b["rejected"]),
            target=int(task["target_specimens"]),
            next_specimen_index=nxt,
            next_specimen_id=specimen_id_for(task["batch_id"], nxt) if nxt is not None else None,
            complete=bool(b["complete"]),
            today=today,
            today_accepted=int(d["accepted"]),
            today_rejected=int(d["rejected"]),
            today_undone=int(d["undone"]),
            saved=int(b.get("saved", b["accepted"])),
            training_eligible=int(b.get("training_eligible", b["accepted"])),
            today_saved=today_saved,
            today_training_eligible=today_elig,
        )

    def episodes(self, *, include_undone: bool = True) -> List[EpisodeRecord]:
        out = [EpisodeRecord.from_dict(e) for e in self._state.get("episodes", [])]
        return out if include_undone else [e for e in out if e.status != "undone"]

    def specimens(self, batch_id: Optional[str] = None) -> List[SpecimenRecord]:
        specs = [SpecimenRecord.from_dict(s) for s in self._state.get("specimens", {}).values()]
        if batch_id is not None:
            specs = [s for s in specs if s.batch_id == batch_id]
        return sorted(specs, key=lambda s: (s.batch_id, s.specimen_index))

    def specimen(self, specimen_id: str) -> SpecimenRecord:
        raw = self._state.get("specimens", {}).get(specimen_id)
        if raw is None:
            raise KeyError(f"Unknown specimen {specimen_id!r}")
        return SpecimenRecord.from_dict(raw)

    def batch_summary(self, batch_id: str) -> Dict[str, Any]:
        return copy.deepcopy(self._state["batches"][batch_id])

    def last_specimen_id(self) -> Optional[str]:
        for ep in reversed(self._state.get("episodes", [])):
            if ep["status"] == "accepted" and ep.get("specimen_id") in self._state.get("specimens", {}):
                return ep["specimen_id"]
        return None

    # ---- Mutations ----------------------------------------------------------

    def select_batch(self, task: BatchTask) -> BatchSelection:
        """Select (or resume) a batch; subsequent episodes inherit its verified metadata."""
        if not isinstance(task, BatchTask):
            raise TypeError("select_batch expects a BatchTask")
        existing = self._state["batches"].get(task.batch_id)
        if existing is not None:
            prev = existing["task"]
            if (
                prev["product_identity"] != task.product.product_id
                or prev["verified_condition"] != task.verified_condition.value
            ):
                raise BatchConflictError(
                    f"Batch {task.batch_id} is already recorded as {prev['product_identity']} / "
                    f"{prev['verified_condition']}; scanned code says {task.product.product_id} / "
                    f"{task.verified_condition.value}. Use a supervisor correction instead."
                )
        self._commit("batch_selected", {"task": task.to_dict()})
        b = self._state["batches"][task.batch_id]
        nxt = int(b["next_index"])
        return BatchSelection(
            task=task,
            resumed=existing is not None,
            next_specimen_id=specimen_id_for(task.batch_id, nxt),
            next_specimen_index=nxt,
            complete=bool(b["complete"]),
        )

    def select_from_code(self, code: str, *, schedule: Optional[TaskSchedule] = None, source: str = "qr") -> BatchSelection:
        return self.select_batch(parse_batch_code(code, schedule=schedule, source=source))

    def clear_active_batch(self) -> None:
        if self._state.get("active_batch_id"):
            self._commit("batch_cleared", {})

    def record_episode(
        self,
        *,
        accepted: bool,
        reject_reason: str = "",
        quality: Optional[Mapping[str, Any]] = None,
        model_prediction: Optional[Mapping[str, Any]] = None,
        data_ref: Optional[str] = None,
        episode_id: Optional[str] = None,
        recording_saved: Optional[bool] = None,
        training_eligible: Optional[bool] = None,
        training_eligibility_reasons: Sequence[str] = (),
        quality_grade: str = "",
        qc_flags: Sequence[str] = (),
        finger_count: Optional[int] = None,
        active_fingers: Sequence[str] = (),
    ) -> EpisodeRecord:
        """Record one tactile episode under the active batch with inherited verified metadata.

        ``model_prediction`` is stored ONLY as ``model_prediction_before_update``;
        ``ground_truth_label`` always comes from the batch's independently verified condition.
        Recording acceptance (``accepted`` / ``recording_saved``) is stored separately from
        ``training_eligible`` + ``training_eligibility_reasons``.
        """
        b = self._active_batch()
        if b is None:
            raise BatchNotReadyError("No active batch: scan or select a batch before recording")
        if b["complete"]:
            raise BatchNotReadyError(f"Batch {b['task']['batch_id']} is already complete")
        task = b["task"]
        prov = validate_ground_truth_provenance(task["label_provenance"])
        idx = int(b["next_index"]) if accepted else None
        now = self._clock()
        eff_saved = bool(recording_saved) if recording_saved is not None else bool(data_ref or accepted)
        eff_elig = bool(training_eligible) if training_eligible is not None else bool(accepted)
        eff_reasons = [str(r) for r in training_eligibility_reasons if str(r).strip()]
        if not eff_elig and not eff_reasons and reject_reason:
            eff_reasons = [str(reject_reason)]
        q_dict = dict(quality or {})
        eff_grade = str(quality_grade or q_dict.get("quality_grade") or ("GOLD" if eff_elig else ""))
        eff_flags = [str(f) for f in (qc_flags or q_dict.get("qc_flags") or ()) if str(f).strip()]
        eff_active = [str(f) for f in (active_fingers or q_dict.get("active_fingers") or ()) if str(f).strip()]
        eff_fcount = int(finger_count) if finger_count is not None else int(q_dict.get("finger_count", 0) or len(eff_active))
        ep = {
            "episode_id": episode_id or f"wep_{now.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}",
            "seq": int(self._state.get("seq", 0)) + 1,
            "recorded_at_utc": _iso(now),
            "day": self._local_day(now),
            "status": "accepted" if accepted else "rejected",
            "batch_id": task["batch_id"],
            "task_id": task.get("task_id", ""),
            "product_identity": task["product_identity"],
            "product_name": task["product_name"],
            "verified_condition": task["verified_condition"],
            "ground_truth_label": task["verified_condition"],
            "label_provenance": prov.value,
            "specimen_id": specimen_id_for(task["batch_id"], idx) if idx is not None else None,
            "specimen_index": idx,
            "reject_reason": "" if accepted else str(reject_reason or "rejected"),
            "quality": q_dict,
            "model_prediction_before_update": dict(model_prediction) if model_prediction else None,
            "data_ref": data_ref,
            "worker_id": self.worker_id,
            "recording_saved": eff_saved,
            "training_eligible": eff_elig,
            "training_eligibility_reasons": eff_reasons,
            "quality_grade": eff_grade,
            "qc_flags": eff_flags,
            "finger_count": eff_fcount,
            "active_fingers": eff_active,
        }
        self._commit("episode_recorded", {"episode": ep})
        return EpisodeRecord.from_dict(ep)

    def register_undo_hook(self, hook: UndoHook) -> None:
        """Register a reversible rollback callback (e.g. local online learning or daily counters)."""
        self._undo_hooks.append(hook)

    def undo_last(self, *, reason: str = "worker_undo") -> UndoResult:
        """Undo the most recent not-yet-undone episode and fire rollback hooks."""
        target = None
        for ep in reversed(self._state.get("episodes", [])):
            if ep["status"] != "undone":
                target = ep
                break
        if target is None:
            return UndoResult(undone=None, reason="nothing_to_undo")
        self._commit("episode_undone", {"episode_id": target["episode_id"], "reason": reason})
        undone = EpisodeRecord.from_dict(
            next(e for e in self._state["episodes"] if e["episode_id"] == target["episode_id"])
        )
        errors: List[str] = []
        for hook in list(self._undo_hooks):
            try:
                hook(undone)
            except Exception as exc:  # never let a hook break the worker flow
                errors.append(f"{getattr(hook, '__name__', 'hook')}: {exc}")
        return UndoResult(undone=undone, reason=reason, hook_errors=tuple(errors))

    def confirm_last(self, *, confirmed_by: str = "worker") -> Optional[SpecimenRecord]:
        sid = self.last_specimen_id()
        if sid is None:
            return None
        self._commit("specimen_confirmed", {"specimen_id": sid, "confirmed_by": confirmed_by})
        return self.specimen(sid)

    def correct_specimen(
        self,
        specimen_id: Optional[str] = None,
        *,
        corrected_by: str,
        reason: str,
        verified_condition: Optional[Union[str, VerifiedCondition]] = None,
        product: Optional[Union[str, ProductIdentity]] = None,
        provenance: Union[str, LabelProvenance] = LabelProvenance.SUPERVISOR_VERIFICATION,
    ) -> SpecimenRecord:
        """Correct a specimen's verified condition and/or product identity with a full audit trail."""
        prov = validate_ground_truth_provenance(provenance)
        sid = specimen_id or self.last_specimen_id()
        if sid is None or sid not in self._state.get("specimens", {}):
            raise KeyError(f"Unknown specimen {specimen_id!r}")
        if not str(corrected_by or "").strip():
            raise ValueError("corrected_by is required for an auditable correction")
        if verified_condition is None and product is None:
            raise ValueError("A correction must change verified_condition and/or product")
        payload: Dict[str, Any] = {
            "specimen_id": sid,
            "corrected_by": str(corrected_by).strip(),
            "reason": str(reason or ""),
            "provenance": prov.value,
        }
        if verified_condition is not None:
            payload["verified_condition"] = VerifiedCondition.parse(verified_condition).value
        if product is not None:
            payload["product"] = ProductIdentity.parse(product).to_dict()
        self._commit("specimen_corrected", payload)
        return self.specimen(sid)

    def set_ground_truth(
        self,
        specimen_id: str,
        label: Union[str, VerifiedCondition],
        *,
        provenance: Union[str, LabelProvenance],
        set_by: str,
        reason: str = "",
    ) -> SpecimenRecord:
        """Explicitly (re)establish a specimen's ground truth. ``model_prediction`` provenance -> ``ValueError``."""
        validate_ground_truth_provenance(provenance)
        return self.correct_specimen(
            specimen_id,
            corrected_by=set_by,
            reason=reason or "ground_truth_set",
            verified_condition=label,
            provenance=provenance,
        )

    def supervisor_verify(
        self,
        supervisor_id: str,
        *,
        batch_id: Optional[str] = None,
        specimen_ids: Optional[Sequence[str]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """Record an optional supervisor sign-off (ID + timestamp) on a batch or specific specimens."""
        sup = str(supervisor_id or "").strip()
        if not sup:
            raise ValueError("supervisor_id is required")
        bid = batch_id or self._state.get("active_batch_id")
        if not bid or bid not in self._state["batches"]:
            raise KeyError(f"Unknown batch {batch_id!r}")
        ids = list(specimen_ids or [])
        for sid in ids:
            spec = self._state["specimens"].get(sid)
            if spec is None or spec["batch_id"] != bid:
                raise KeyError(f"Specimen {sid!r} is not a recorded specimen of batch {bid}")
        self._commit("supervisor_verified", {"batch_id": bid, "supervisor_id": sup, "specimen_ids": ids, "note": note})
        return self._state["batches"][bid]["supervisor_signoffs"][-1]


__all__ = [
    "BatchCodeError",
    "BatchCollectionSession",
    "BatchConflictError",
    "BatchNotReadyError",
    "BatchProgress",
    "BatchSelection",
    "BatchTask",
    "EpisodeRecord",
    "FORBIDDEN_GROUND_TRUTH_PROVENANCE",
    "KNOWN_PRODUCTS",
    "LabelProvenance",
    "ProductIdentity",
    "SpecimenRecord",
    "TaskSchedule",
    "UndoResult",
    "VERIFIED_CONDITION_LABELS",
    "VerifiedCondition",
    "check_label_vocabulary_compatibility",
    "is_verified_condition_label",
    "load_task_schedule",
    "parse_batch_code",
    "specimen_id_for",
    "validate_ground_truth_provenance",
]
