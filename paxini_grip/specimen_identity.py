"""Hierarchical Specimen Identity (`toko-bungkus-loaf-potong`) & Durable Collection State Machine (WS-C2).

Supports the Indonesian bakery physical bag & slice hierarchy:

    toko (bakery_id) -> bungkus (pack_id) -> loaf (loaf_id) -> potong (slice_id)

with all 17 required specimen recording schema fields:
  1.  ``bakery_id``               (toko)
  2.  ``pack_id``                 (bungkus)
  3.  ``production_batch_id``     (also exposed as ``batch_id``)
  4.  ``loaf_id``                 (loaf within pack)
  5.  ``physical_specimen_id``    (immutable physical piece ID: ``toko-bungkus-loaf-potong``)
  6.  ``session_id``
  7.  ``operator_id``
  8.  ``glove_id``
  9.  ``pinch_index``             (1-indexed repeat pinch on this piece; alias ``touch_index``)
  10. ``captured_at``             (UTC ISO-8601 timestamp)
  11. ``product_identity``
  12. ``verified_condition``
  13. ``storage_duration_hours``  (paired ageing 0h / 24h / 48h / 72h; alias ``age_hours``)
  14. ``label_source``
  15. ``calibration_id``
  16. ``exploration_action``      (e.g. ``squeeze`` | ``slide`` | ``pinch``)
  17. ``split_tag``               (``train`` | ``eval_only``)

HARD SPECIMEN-INTEGRITY INVARIANTS:
  - Repeated pinches, paired ageing (0h / 24h / 48h / 72h), and DIFFERENT OPERATORS touching
    the same piece ALWAYS keep the EXACT SAME ``physical_specimen_id``.
  - ``physical_specimen_id`` is NEVER auto-incremented just because a recording was accepted.
    Operators explicitly select or advance to a new physical specimen.
  - Slices (``potong``) from the same loaf are NOT independent specimens: ML splits and
    anti-leakage grouping MUST group by ``(bakery_id, pack_id, loaf_id)`` / ``pack_id + loaf_id``.
  - Ground-truth ``label_source`` strictly rejects ``model_prediction`` / model-derived labels.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .batch_collection import (
    BatchConflictError,
    LabelProvenance,
    ProductIdentity,
    VerifiedCondition,
    _atomic_write_json,
    validate_ground_truth_provenance,
)

HIERARCHICAL_STATE_SCHEMA = "paxini_hierarchical_collection_state_v2"
HIERARCHICAL_EVENT_SCHEMA = "paxini_hierarchical_collection_event_v2"

VALID_SPLIT_TAGS: Tuple[str, ...] = ("train", "eval_only")
VALID_EXPLORATION_ACTIONS: Tuple[str, ...] = ("squeeze", "pinch", "slide", "press", "tap", "P1", "P2", "P3")
_CANONICAL_EXPLORATION_ACTIONS: Dict[str, str] = {a.lower(): a for a in VALID_EXPLORATION_ACTIONS}

REQUIRED_SPECIMEN_RECORDING_FIELDS: Tuple[str, ...] = (
    "bakery_id",
    "pack_id",
    "production_batch_id",
    "loaf_id",
    "physical_specimen_id",
    "session_id",
    "operator_id",
    "glove_id",
    "pinch_index",
    "captured_at",
    "product_identity",
    "verified_condition",
    "storage_duration_hours",
    "label_source",
    "calibration_id",
    "exploration_action",
    "split_tag",
)

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._]{0,63}$")
_BATCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_SLUG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._\-]{0,63}$")
_AGE_TAG_RE = re.compile(r"^H(\d+)(?:p(\d+))?$")
_TOUCH_TAG_RE = re.compile(r"^T(\d+)$")


class SpecimenIdentityError(ValueError):
    """Raised when a hierarchical specimen identifier or recording schema is invalid."""


class MissingSpecimenAgeError(SpecimenIdentityError):
    """Raised when a new specimen is scanned without AGE_H inside a stale or aged batch/checkpoint."""


class CollectionStateError(RuntimeError):
    """Raised on an invalid collection state-machine transition."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def normalize_bakery_id(raw: str) -> str:
    """Normalize and validate a bakery (toko) identifier slug (hyphens normalized to `_`)."""
    raw_s = str(raw or "").strip()
    if raw_s.upper().startswith("NEG-") or raw_s.lower() in ("neg", "negative") or raw_s.lower().startswith("negative|"):
        raise SpecimenIdentityError(
            f"Refusing negative-namespace identifier {raw!r} as bread bakery_id."
        )
    s = re.sub(r"[^0-9a-z._]+", "_", raw_s.lower()).strip("_")
    if not s or not _SLUG_ID_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid bakery_id {raw!r}; expected non-empty ASCII slug (max 64 chars)."
        )
    return s


def normalize_pack_id(raw: str) -> str:
    """Validate a physical pack / bag (`bungkus`) identifier (no `-` so `toko-bungkus-loaf-potong` stays unambiguous)."""
    s = str(raw or "").strip()
    if not s or not _SEGMENT_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid pack_id {raw!r}; expected ASCII letters/digits/._ without hyphens (e.g. 'BKG01')."
        )
    return s


def normalize_loaf_id(raw: str) -> str:
    """Validate a physical loaf identifier within a pack (no `-`)."""
    s = str(raw or "").strip()
    if not s or not _SEGMENT_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid loaf_id {raw!r}; expected ASCII letters/digits/._ without hyphens (e.g. 'L01')."
        )
    return s


def normalize_slice_id(raw: str) -> str:
    """Validate a slice (`potong`) identifier within a loaf (no `-`, e.g. 'P01' or 'whole')."""
    s = str(raw or "").strip()
    if not s or not _SEGMENT_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid slice_id/potong {raw!r}; expected ASCII letters/digits/._ without hyphens (e.g. 'P01')."
        )
    return s


def normalize_batch_id(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or not _BATCH_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid production_batch_id/batch_id {raw!r}; expected ASCII letters/digits/._- (max 64 chars)."
        )
    return s


def normalize_piece_id(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or not _BATCH_RE.match(s):
        raise SpecimenIdentityError(
            f"Invalid physical_piece_id {raw!r}; expected ASCII letters/digits/._- (max 64 chars)."
        )
    return s


def normalize_age_hours(raw: Union[int, float, str]) -> float:
    """Validate and round non-negative storage duration in hours (e.g. 0, 24, 48, 72)."""
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise SpecimenIdentityError(
            f"Invalid storage_duration_hours/age_hours {raw!r}; expected non-negative number."
        ) from exc
    if not math.isfinite(val) or val < 0.0 or val > 10000.0:
        raise SpecimenIdentityError(
            f"Invalid storage_duration_hours={val!r}; expected finite value within [0.0, 10000.0]."
        )
    return round(val, 2)


def validate_split_tag(raw: str) -> str:
    tag = str(raw or "").strip().lower()
    if tag not in VALID_SPLIT_TAGS:
        raise SpecimenIdentityError(
            f"Invalid split_tag={raw!r}; expected one of {VALID_SPLIT_TAGS}."
        )
    return tag


def validate_exploration_action(raw: Optional[str]) -> str:
    if raw is None or not str(raw).strip():
        return "squeeze"
    key = str(raw).strip().lower()
    canon = _CANONICAL_EXPLORATION_ACTIONS.get(key)
    if canon is None:
        raise SpecimenIdentityError(
            f"Invalid exploration_action={raw!r}; expected one of {VALID_EXPLORATION_ACTIONS}."
        )
    return canon


def format_age_tag(age_hours: Optional[float]) -> str:
    """Deterministic filesystem-safe age tag, e.g. ``0.0 -> 'H000'``, ``24.0 -> 'H024'``, ``None -> 'HUNK'``."""
    if age_hours is None:
        return "HUNK"
    h = normalize_age_hours(age_hours)
    whole = int(math.floor(h + 1e-9))
    frac = round(h - whole, 2)
    if frac <= 1e-6:
        return f"H{whole:03d}"
    frac_str = f"{frac:.2f}".split(".", 1)[1].rstrip("0")
    return f"H{whole:03d}p{frac_str}"


def parse_age_tag(tag: str) -> Optional[float]:
    """Inverse of :func:`format_age_tag`."""
    raw = str(tag or "").strip()
    if raw == "HUNK":
        return None
    m = _AGE_TAG_RE.match(raw)
    if not m:
        raise SpecimenIdentityError(f"Invalid age tag {tag!r}; expected e.g. 'H000', 'H024', or 'HUNK'.")
    whole = int(m.group(1))
    frac = m.group(2)
    return normalize_age_hours(float(f"{whole}.{frac}") if frac else float(whole))


def format_physical_bag_id(bakery_id: str, pack_id: str, loaf_id: str, slice_id: str) -> str:
    """Format canonical Indonesian physical bag/piece ID: ``toko-bungkus-loaf-potong``."""
    bk = normalize_bakery_id(bakery_id)
    pk = normalize_pack_id(pack_id)
    lf = normalize_loaf_id(loaf_id)
    sl = normalize_slice_id(slice_id)
    return f"{bk}-{pk}-{lf}-{sl}"


def parse_physical_bag_id(bag_id: str) -> Tuple[str, str, str, str]:
    """Parse ``toko-bungkus-loaf-potong`` into ``(bakery_id, pack_id, loaf_id, slice_id)``."""
    text = str(bag_id or "").strip()
    if text.upper().startswith("NEG-") or text.lower().startswith("negative|"):
        raise SpecimenIdentityError(
            f"Refusing negative-namespace ID {bag_id!r} as bread physical_specimen_id."
        )
    parts = text.split("-")
    if len(parts) != 4 or any(not p.strip() for p in parts):
        raise SpecimenIdentityError(
            f"Invalid physical bag ID {bag_id!r}; expected 4-part 'toko-bungkus-loaf-potong' "
            "(e.g. 'toko01-BKG01-L01-P01')."
        )
    return (
        normalize_bakery_id(parts[0]),
        normalize_pack_id(parts[1]),
        normalize_loaf_id(parts[2]),
        normalize_slice_id(parts[3]),
    )


def pack_loaf_group_key(pack_id: str, loaf_id: str, *, bakery_id: Optional[str] = None) -> str:
    """Canonical anti-leakage grouping key: slices from one loaf ALWAYS share the same group key.

    Includes ``bakery_id`` when provided so identical pack/loaf numbers from different bakeries
    do not collide, while always binding ``pack_id + loaf_id`` together across all slices (`potong`),
    ageing checkpoints (`0h/24h/48h/72h`), repeated pinches, and operators.
    """
    pk = normalize_pack_id(pack_id)
    lf = normalize_loaf_id(loaf_id)
    if bakery_id:
        return f"{normalize_bakery_id(bakery_id)}/{pk}/{lf}"
    return f"{pk}/{lf}"


def piece_id_for(index: int) -> str:
    idx = int(index)
    if idx < 1:
        raise SpecimenIdentityError(f"Piece index must be >= 1, got {index!r}")
    return f"P{idx:04d}"


@dataclass(frozen=True)
class SpecimenIdentity:
    """Immutable physical specimen identity supporting ``toko-bungkus-loaf-potong`` + ageing + repeat pinches.

    Repeated pinches (``pinch_index``), paired ageing (``storage_duration_hours``), and
    different operators touching the same physical piece ALL preserve the exact same
    ``physical_specimen_id``.
    """

    bakery_id: str
    batch_id: str
    physical_piece_id: str
    age_hours: Optional[float] = 0.0
    touch_index: int = 1
    pack_id: str = "BKG01"
    loaf_id: str = "L01"
    slice_id: Optional[str] = None

    def __post_init__(self) -> None:
        bk = normalize_bakery_id(self.bakery_id)
        bid = normalize_batch_id(self.batch_id)
        age_h = None if self.age_hours is None else normalize_age_hours(self.age_hours)
        try:
            t_idx = int(self.touch_index)
        except (TypeError, ValueError) as exc:
            raise SpecimenIdentityError(
                f"pinch_index/touch_index must be an integer >= 1, got {self.touch_index!r}"
            ) from exc
        if t_idx < 1 or t_idx > 9999:
            raise SpecimenIdentityError(f"pinch_index/touch_index must be in 1..9999, got {t_idx}")

        raw_piece = str(self.physical_piece_id or "").strip()
        if raw_piece.count("-") == 3:
            # Explicit toko-bungkus-loaf-potong physical bag ID supplied
            p_bk, p_pk, p_lf, p_sl = parse_physical_bag_id(raw_piece)
            if p_bk != bk:
                raise SpecimenIdentityError(
                    f"bakery_id={bk!r} disagrees with toko prefix in physical_specimen_id={raw_piece!r}"
                )
            pk, lf, sl = p_pk, p_lf, p_sl
            phys_id = format_physical_bag_id(bk, pk, lf, sl)
        else:
            pk = normalize_pack_id(self.pack_id)
            lf = normalize_loaf_id(self.loaf_id)
            sl = normalize_slice_id(self.slice_id if self.slice_id is not None else raw_piece)
            phys_id = format_physical_bag_id(bk, pk, lf, sl)

        object.__setattr__(self, "bakery_id", bk)
        object.__setattr__(self, "batch_id", bid)
        object.__setattr__(self, "pack_id", pk)
        object.__setattr__(self, "loaf_id", lf)
        object.__setattr__(self, "slice_id", sl)
        object.__setattr__(self, "physical_piece_id", phys_id)
        object.__setattr__(self, "age_hours", age_h)
        object.__setattr__(self, "touch_index", t_idx)

    @property
    def production_batch_id(self) -> str:
        return self.batch_id

    @property
    def physical_specimen_id(self) -> str:
        """Canonical ``toko-bungkus-loaf-potong`` physical specimen ID (never changes across pinches/ages/operators)."""
        return self.physical_piece_id

    @property
    def storage_duration_hours(self) -> Optional[float]:
        return self.age_hours

    @property
    def pinch_index(self) -> int:
        return self.touch_index

    @property
    def age_tag(self) -> str:
        return format_age_tag(self.age_hours)

    @property
    def pack_loaf_key(self) -> str:
        """Pack + loaf grouping key (``pack_id/loaf_id``): slices from one loaf are NEVER split."""
        return pack_loaf_group_key(self.pack_id, self.loaf_id)

    @property
    def loaf_group_key(self) -> str:
        """Bakery-scoped pack + loaf grouping key (``bakery_id/pack_id/loaf_id``)."""
        return pack_loaf_group_key(self.pack_id, self.loaf_id, bakery_id=self.bakery_id)

    @property
    def specimen_group_key(self) -> str:
        """Canonical GroupKFold split key — groups all slices (`potong`), ages, pinches, and operators per loaf."""
        return self.loaf_group_key

    @property
    def piece_uid(self) -> str:
        return f"{self.bakery_id}/{self.batch_id}/{self.physical_specimen_id}"

    @property
    def checkpoint_uid(self) -> str:
        return f"{self.piece_uid}/{self.age_tag}"

    @property
    def touch_uid(self) -> str:
        return f"{self.checkpoint_uid}/T{self.touch_index:02d}"

    def with_pinch_index(self, pinch_index: int) -> "SpecimenIdentity":
        return SpecimenIdentity(
            bakery_id=self.bakery_id,
            batch_id=self.batch_id,
            physical_piece_id=self.physical_specimen_id,
            age_hours=self.age_hours,
            touch_index=pinch_index,
            pack_id=self.pack_id,
            loaf_id=self.loaf_id,
            slice_id=self.slice_id,
        )

    def with_touch_index(self, touch_index: int) -> "SpecimenIdentity":
        return self.with_pinch_index(touch_index)

    def with_storage_duration_hours(self, hours: float, *, pinch_index: int = 1) -> "SpecimenIdentity":
        return SpecimenIdentity(
            bakery_id=self.bakery_id,
            batch_id=self.batch_id,
            physical_piece_id=self.physical_specimen_id,
            age_hours=hours,
            touch_index=pinch_index,
            pack_id=self.pack_id,
            loaf_id=self.loaf_id,
            slice_id=self.slice_id,
        )

    def with_age_hours(self, age_hours: float, *, touch_index: int = 1) -> "SpecimenIdentity":
        return self.with_storage_duration_hours(age_hours, pinch_index=touch_index)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bakery_id": self.bakery_id,
            "pack_id": self.pack_id,
            "production_batch_id": self.production_batch_id,
            "batch_id": self.batch_id,
            "loaf_id": self.loaf_id,
            "slice_id": self.slice_id,
            "physical_specimen_id": self.physical_specimen_id,
            "physical_piece_id": self.physical_piece_id,
            "storage_duration_hours": self.storage_duration_hours,
            "age_hours": self.age_hours,
            "age_tag": self.age_tag,
            "pinch_index": self.pinch_index,
            "touch_index": self.touch_index,
            "pack_loaf_key": self.pack_loaf_key,
            "loaf_group_key": self.loaf_group_key,
            "specimen_group_key": self.specimen_group_key,
            "piece_uid": self.piece_uid,
            "checkpoint_uid": self.checkpoint_uid,
            "touch_uid": self.touch_uid,
        }

    def to_episode_metadata(
        self,
        *,
        session_id: str = "",
        operator_id: str = "",
        glove_id: str = "",
        captured_at: Optional[str] = None,
        product_identity: Optional[str] = None,
        verified_condition: Optional[str] = None,
        label_source: Optional[str] = None,
        calibration_id: str = "",
        exploration_action: str = "squeeze",
        split_tag: str = "train",
    ) -> Dict[str, Any]:
        """Emit complete 17-field specimen metadata compatible with WorkerDatasetSink & v2 schema."""
        ts = captured_at or _iso(_utc_now())
        act = validate_exploration_action(exploration_action)
        stag = validate_split_tag(split_tag)
        out: Dict[str, Any] = {
            "bakery_id": self.bakery_id,
            "pack_id": self.pack_id,
            "production_batch_id": self.production_batch_id,
            "batch_id": self.batch_id,
            "loaf_id": self.loaf_id,
            "slice_id": self.slice_id,
            "physical_specimen_id": self.physical_specimen_id,
            "physical_piece_id": self.physical_piece_id,
            "session_id": str(session_id or ""),
            "operator_id": str(operator_id or ""),
            "glove_id": str(glove_id or ""),
            "pinch_index": self.pinch_index,
            "touch_index": self.touch_index,
            "captured_at": ts,
            "storage_duration_hours": self.storage_duration_hours,
            "age_hours": self.age_hours,
            "calibration_id": str(calibration_id or ""),
            "exploration_action": act,
            "split_tag": stag,
            "pack_loaf_key": self.pack_loaf_key,
            "loaf_group_key": self.loaf_group_key,
            "specimen_group_key": self.specimen_group_key,
            "piece_uid": self.piece_uid,
            "checkpoint_uid": self.checkpoint_uid,
            "touch_uid": self.touch_uid,
            "specimen_id": self.physical_specimen_id,
            "specimen_hierarchy": self.to_dict(),
        }
        if product_identity is not None:
            out["product_identity"] = product_identity
        if verified_condition is not None:
            out["verified_condition"] = verified_condition
        if label_source is not None:
            out["label_source"] = label_source
        return out

    @classmethod
    def from_bag_id(
        cls,
        physical_bag_id: str,
        *,
        production_batch_id: str,
        storage_duration_hours: float = 0.0,
        pinch_index: int = 1,
    ) -> "SpecimenIdentity":
        """Construct directly from an Indonesian physical bag ID ``toko-bungkus-loaf-potong``."""
        bk, pk, lf, sl = parse_physical_bag_id(physical_bag_id)
        return cls(
            bakery_id=bk,
            batch_id=production_batch_id,
            physical_piece_id=format_physical_bag_id(bk, pk, lf, sl),
            age_hours=storage_duration_hours,
            touch_index=pinch_index,
            pack_id=pk,
            loaf_id=lf,
            slice_id=sl,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SpecimenIdentity":
        phys = str(raw.get("physical_specimen_id") or raw.get("physical_piece_id") or "").strip()
        batch = str(raw.get("production_batch_id") or raw.get("batch_id") or "").strip()
        if "storage_duration_hours" in raw:
            age_raw = raw["storage_duration_hours"]
        elif "age_hours" in raw:
            age_raw = raw["age_hours"]
        else:
            age_raw = 0.0
        age_val: Optional[float] = None if age_raw is None else float(age_raw)
        pinch = raw.get("pinch_index", raw.get("touch_index", 1))
        if phys.count("-") == 3:
            bk, pk, lf, sl = parse_physical_bag_id(phys)
            if raw.get("bakery_id"):
                bk = normalize_bakery_id(str(raw["bakery_id"]))
            return cls(
                bakery_id=bk,
                batch_id=batch,
                physical_piece_id=phys,
                age_hours=age_val,
                touch_index=int(pinch),
                pack_id=str(raw.get("pack_id") or pk),
                loaf_id=str(raw.get("loaf_id") or lf),
                slice_id=str(raw.get("slice_id") or sl),
            )
        return cls(
            bakery_id=str(raw["bakery_id"]),
            batch_id=batch,
            physical_piece_id=phys,
            age_hours=age_val,
            touch_index=int(pinch),
            pack_id=str(raw.get("pack_id") or "BKG01"),
            loaf_id=str(raw.get("loaf_id") or "L01"),
            slice_id=raw.get("slice_id"),
        )


def parse_specimen_identity(raw: Union[str, Mapping[str, Any], SpecimenIdentity]) -> SpecimenIdentity:
    """Parse canonical slash UID, `toko-bungkus-loaf-potong` QR/KV string, or dict into :class:`SpecimenIdentity`."""
    if isinstance(raw, SpecimenIdentity):
        return raw
    if isinstance(raw, Mapping):
        if "touch_uid" in raw and not all(
            k in raw for k in ("bakery_id", "physical_specimen_id")
        ) and not all(k in raw for k in ("bakery_id", "physical_piece_id")):
            return parse_specimen_identity(str(raw["touch_uid"]))
        return SpecimenIdentity.from_dict(raw)

    text = str(raw or "").strip()
    if not text:
        raise SpecimenIdentityError("Empty specimen identity string")

    # Key=value QR format:
    #   BAG=toko01-BKG01-L01-P01|BATCH=B20261231-01|AGE_H=24|PINCH=2
    # or BAKERY=toko01|PACK=BKG01|LOAF=L01|SLICE=P01|BATCH=B20261231-01|AGE_H=24|TOUCH=2
    if "=" in text:
        kv: Dict[str, str] = {}
        for part in re.split(r"[|;&\n\r]+", text):
            part = part.strip()
            if not part or "=" not in part:
                continue
            k, v = part.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        batch = kv.get("production_batch_id") or kv.get("batch") or kv.get("batch_id")
        age = kv.get("storage_duration_hours") or kv.get("age_h") or kv.get("age_hours") or "0"
        touch = kv.get("pinch_index") or kv.get("pinch") or kv.get("touch") or kv.get("touch_index") or "1"
        bag = kv.get("bag") or kv.get("physical_specimen_id")
        if bag and bag.count("-") == 3:
            if not batch:
                raise SpecimenIdentityError(f"Key-value specimen identity {raw!r} missing BATCH.")
            return SpecimenIdentity.from_bag_id(
                bag,
                production_batch_id=batch,
                storage_duration_hours=normalize_age_hours(age),
                pinch_index=int(touch),
            )
        bakery = kv.get("bakery") or kv.get("bakery_id") or kv.get("toko")
        pack = kv.get("pack") or kv.get("pack_id") or kv.get("bungkus") or "BKG01"
        loaf = kv.get("loaf") or kv.get("loaf_id") or "L01"
        piece = kv.get("slice") or kv.get("slice_id") or kv.get("potong") or kv.get("piece") or kv.get("physical_piece_id")
        if not (bakery and batch and piece):
            raise SpecimenIdentityError(
                f"Key-value specimen identity {raw!r} must include BAKERY, BATCH, and PIECE/SLICE (or BAG)."
            )
        return SpecimenIdentity(
            bakery_id=bakery,
            batch_id=batch,
            physical_piece_id=piece,
            age_hours=normalize_age_hours(age),
            touch_index=int(touch),
            pack_id=pack,
            loaf_id=loaf,
        )

    # Canonical slash format: {bakery_id}/{batch_id}/{physical_specimen_id}/{age_tag}/T{pinch_index}
    parts = [p for p in text.split("/") if p]
    if len(parts) != 5:
        raise SpecimenIdentityError(
            f"Invalid canonical touch_uid {raw!r}; expected "
            "'bakery_id/batch_id/toko-bungkus-loaf-potong/H<age>/T<pinch>'."
        )
    bakery_id, batch_id, piece_id, age_tag, touch_tag = parts
    age_h = parse_age_tag(age_tag)
    tm = _TOUCH_TAG_RE.match(touch_tag)
    if not tm:
        raise SpecimenIdentityError(f"Invalid touch tag {touch_tag!r}; expected 'T01', 'T02', ...")
    return SpecimenIdentity(
        bakery_id=bakery_id,
        batch_id=batch_id,
        physical_piece_id=piece_id,
        age_hours=age_h,
        touch_index=int(tm.group(1)),
    )


# ---------------------------------------------------------------------------
# 17-Field Specimen Recording Record Builder, Validator & Anti-Leakage Grouping
# ---------------------------------------------------------------------------


def build_specimen_recording_record(
    *,
    identity: SpecimenIdentity,
    session_id: str,
    operator_id: str,
    glove_id: str,
    product_identity: Union[str, ProductIdentity],
    verified_condition: Union[str, VerifiedCondition],
    label_source: Union[str, LabelProvenance],
    calibration_id: str,
    exploration_action: str = "squeeze",
    split_tag: str = "train",
    captured_at: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct and validate a complete 17-field specimen recording record."""
    prod = ProductIdentity.parse(product_identity)
    cond = VerifiedCondition.parse(verified_condition)
    prov = validate_ground_truth_provenance(label_source)
    act = validate_exploration_action(exploration_action)
    stag = validate_split_tag(split_tag)
    sess = str(session_id or "").strip()
    op = str(operator_id or "").strip()
    glv = str(glove_id or "").strip()
    cal = str(calibration_id or "").strip()
    if not sess:
        raise SpecimenIdentityError("session_id is required.")
    if not op:
        raise SpecimenIdentityError("operator_id is required.")
    if not glv:
        raise SpecimenIdentityError("glove_id is required.")
    if not cal:
        raise SpecimenIdentityError("calibration_id is required.")

    rec = identity.to_episode_metadata(
        session_id=sess,
        operator_id=op,
        glove_id=glv,
        captured_at=captured_at or _iso(_utc_now()),
        product_identity=prod.product_id,
        verified_condition=cond.value,
        label_source=prov.value,
        calibration_id=cal,
        exploration_action=act,
        split_tag=stag,
    )
    if extra:
        for k, v in extra.items():
            if k not in REQUIRED_SPECIMEN_RECORDING_FIELDS:
                rec[k] = v
    errs = validate_specimen_recording_record(rec)
    if errs:
        raise SpecimenIdentityError("; ".join(errs))
    return rec


def validate_specimen_recording_record(record: Mapping[str, Any]) -> List[str]:
    """Validate all 17 required specimen recording fields and anti-leakage invariants."""
    errors: List[str] = []
    for key in REQUIRED_SPECIMEN_RECORDING_FIELDS:
        if key not in record or record[key] in (None, ""):
            errors.append(f"Missing required field: {key}")

    if "physical_specimen_id" in record and record["physical_specimen_id"]:
        try:
            bk, pk, lf, _sl = parse_physical_bag_id(str(record["physical_specimen_id"]))
            if record.get("bakery_id") and normalize_bakery_id(str(record["bakery_id"])) != bk:
                errors.append("bakery_id disagrees with toko component of physical_specimen_id")
            if record.get("pack_id") and normalize_pack_id(str(record["pack_id"])) != pk:
                errors.append("pack_id disagrees with bungkus component of physical_specimen_id")
            if record.get("loaf_id") and normalize_loaf_id(str(record["loaf_id"])) != lf:
                errors.append("loaf_id disagrees with loaf component of physical_specimen_id")
        except SpecimenIdentityError as exc:
            errors.append(str(exc))

    if "split_tag" in record and record["split_tag"]:
        try:
            validate_split_tag(str(record["split_tag"]))
        except SpecimenIdentityError as exc:
            errors.append(str(exc))

    if "exploration_action" in record and record["exploration_action"]:
        try:
            validate_exploration_action(str(record["exploration_action"]))
        except SpecimenIdentityError as exc:
            errors.append(str(exc))

    if "label_source" in record and record["label_source"]:
        try:
            validate_ground_truth_provenance(str(record["label_source"]))
        except ValueError as exc:
            errors.append(str(exc))

    if "storage_duration_hours" in record and record["storage_duration_hours"] is not None:
        try:
            normalize_age_hours(record["storage_duration_hours"])
        except SpecimenIdentityError as exc:
            errors.append(str(exc))

    if "pinch_index" in record and record["pinch_index"] is not None:
        try:
            if int(record["pinch_index"]) < 1:
                errors.append("pinch_index must be >= 1")
        except (TypeError, ValueError):
            errors.append("pinch_index must be an integer")

    return errors


def group_recordings_by_pack_loaf(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    """Group recordings by ``bakery_id/pack_id/loaf_id`` so slices from one loaf are NEVER split."""
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in records:
        bk = str(rec.get("bakery_id") or "").strip()
        pk = str(rec.get("pack_id") or "").strip()
        lf = str(rec.get("loaf_id") or "").strip()
        if not (pk and lf) and rec.get("physical_specimen_id"):
            p_bk, p_pk, p_lf, _ = parse_physical_bag_id(str(rec["physical_specimen_id"]))
            bk = bk or p_bk
            pk = pk or p_pk
            lf = lf or p_lf
        key = pack_loaf_group_key(pk, lf, bakery_id=bk or None)
        groups.setdefault(key, []).append(rec)
    return groups


def verify_split_disjoint_by_pack_loaf(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Audit that no ``pack_id + loaf_id`` group spans both ``train`` and ``eval_only`` splits."""
    groups = group_recordings_by_pack_loaf(records)
    leaking_groups: Dict[str, List[str]] = {}
    for gkey, recs in groups.items():
        tags = sorted({validate_split_tag(str(r.get("split_tag") or "train")) for r in recs})
        if len(tags) > 1:
            leaking_groups[gkey] = tags
    return {
        "ok": len(leaking_groups) == 0,
        "total_recordings": len(records),
        "total_loaf_groups": len(groups),
        "leaking_loaf_groups": leaking_groups,
    }


# ---------------------------------------------------------------------------
# Durable Hierarchical Collection State Machine
# ---------------------------------------------------------------------------


class CollectionState(str, Enum):
    """Explicit collection workflow states for multi-pinch, paired-ageing specimen sampling."""

    IDLE = "idle"
    BATCH_READY = "batch_ready"
    PIECE_ACTIVE = "piece_active"
    CAPTURING_TOUCH = "capturing_touch"
    CHECKPOINT_COMPLETE = "checkpoint_complete"
    BATCH_COMPLETE = "batch_complete"


@dataclass(frozen=True)
class HierarchicalTouchRecord:
    """One recorded (accepted, rejected, or undone) tactile pinch within the hierarchy."""

    seq: int
    episode_id: str
    captured_at: str
    status: str  # accepted | rejected | undone
    identity: SpecimenIdentity
    session_id: str
    operator_id: str
    glove_id: str
    product_identity: str
    verified_condition: str
    label_source: str
    calibration_id: str
    exploration_action: str = "squeeze"
    split_tag: str = "train"
    reject_reason: str = ""
    raw_tactile_sha256: str = ""
    qc_status: str = ""
    metadata: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})

    @property
    def recorded_at_utc(self) -> str:
        return self.captured_at

    @property
    def label_provenance(self) -> str:
        return self.label_source

    @property
    def worker_id(self) -> str:
        return self.operator_id

    def to_schema_record(self) -> Dict[str, Any]:
        return build_specimen_recording_record(
            identity=self.identity,
            session_id=self.session_id or "session_default",
            operator_id=self.operator_id or "op_unknown",
            glove_id=self.glove_id or "glove_unknown",
            product_identity=self.product_identity,
            verified_condition=self.verified_condition,
            label_source=self.label_source,
            calibration_id=self.calibration_id or "cal_unknown",
            exploration_action=self.exploration_action,
            split_tag=self.split_tag,
            captured_at=self.captured_at,
            extra={
                "episode_id": self.episode_id,
                "status": self.status,
                "raw_tactile_sha256": self.raw_tactile_sha256,
                "qc_status": self.qc_status,
            },
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HierarchicalTouchRecord":
        return cls(
            seq=int(raw.get("seq", 0)),
            episode_id=str(raw["episode_id"]),
            captured_at=str(raw.get("captured_at") or raw.get("recorded_at_utc") or ""),
            status=str(raw.get("status", "accepted")),
            identity=SpecimenIdentity.from_dict(raw["identity"]),
            session_id=str(raw.get("session_id", "")),
            operator_id=str(raw.get("operator_id") or raw.get("worker_id") or ""),
            glove_id=str(raw.get("glove_id", "")),
            product_identity=str(raw.get("product_identity", "")),
            verified_condition=str(raw.get("verified_condition", "")),
            label_source=str(raw.get("label_source") or raw.get("label_provenance") or ""),
            calibration_id=str(raw.get("calibration_id", "")),
            exploration_action=str(raw.get("exploration_action", "squeeze")),
            split_tag=str(raw.get("split_tag", "train")),
            reject_reason=str(raw.get("reject_reason", "")),
            raw_tactile_sha256=str(raw.get("raw_tactile_sha256", "")),
            qc_status=str(raw.get("qc_status", "")),
            metadata=dict(raw.get("metadata") or {}),
        )


def _fresh_hierarchy_state() -> Dict[str, Any]:
    return {
        "schema": HIERARCHICAL_STATE_SCHEMA,
        "seq": 0,
        "state": CollectionState.IDLE.value,
        "active_bakery_id": None,
        "active_batch_id": None,
        "active_pack_id": "BKG01",
        "active_loaf_id": "L01",
        "active_slice_id": None,
        "active_piece_id": None,  # canonical toko-bungkus-loaf-potong physical_specimen_id
        "active_age_hours": 0.0,
        "active_split_tag": "train",
        "pending_age_required_bag_id": None,  # durable Finding-5 block until a valid bag is scanned
        "unresolved_age_required_bags": [],   # all bags ever refused for missing AGE_H until resolved with explicit AGE_H
        "batches": {},      # f"{bakery_id}/{batch_id}" -> batch dict
        "pieces": {},       # physical_specimen_id -> piece dict (with checkpoints map)
        "touches": [],      # chronological list of touch dicts
        "updated_at_utc": "",
    }


class HierarchicalCollectionStateMachine:
    """Durable state machine enforcing physical specimen integrity across pinches, ageing, and operators.

    CRITICAL INVARIANT:
      NEVER auto-increments ``physical_specimen_id`` because a recording was accepted.
      Repeated pinches increment ``pinch_index`` on the SAME ``physical_specimen_id``.
      Paired ageing (0h/24h/48h/72h) and operator handoffs preserve the EXACT SAME
      ``physical_specimen_id``. Moving to a different physical slice/loaf/pack ALWAYS
      requires an explicit ``select_piece()`` / ``select_physical_bag()`` call.
    """

    STATE_FILENAME = "specimen_collection_state.json"
    JOURNAL_FILENAME = "specimen_collection_events.jsonl"

    def __init__(
        self,
        root_dir: Union[str, Path],
        *,
        worker_id: str = "",
        session_id: str = "",
        glove_id: str = "",
        calibration_id: str = "",
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root_dir / self.STATE_FILENAME
        self.journal_path = self.root_dir / self.JOURNAL_FILENAME
        self.worker_id = str(worker_id or "")
        self.session_id = str(session_id or f"sess_{self.root_dir.name}")
        self.glove_id = str(glove_id or "glove_unknown")
        self.calibration_id = str(calibration_id or "cal_v1")
        self.active_exploration_action: Optional[str] = None
        self._clock = clock or _utc_now
        self.recovered_events = 0
        self.skipped_corrupt_lines = 0
        self._state: Dict[str, Any] = _fresh_hierarchy_state()
        self._load()

    # ---- Persistence & Crash Recovery --------------------------------------

    def _load(self) -> None:
        st = _fresh_hierarchy_state()
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and raw.get("schema") == HIERARCHICAL_STATE_SCHEMA:
                    st = dict(raw)
            except (OSError, json.JSONDecodeError):
                st = _fresh_hierarchy_state()
        self._state = st
        replayed = 0
        for ev in self._iter_journal():
            if int(ev.get("seq", 0)) > int(self._state.get("seq", 0)):
                self._apply(ev)
                replayed += 1
        if self._state.get("state") == CollectionState.CAPTURING_TOUCH.value:
            self._state["state"] = (
                CollectionState.PIECE_ACTIVE.value
                if self._state.get("active_piece_id")
                else CollectionState.BATCH_READY.value
            )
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
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    self.skipped_corrupt_lines += 1
                    continue
                if isinstance(ev, Mapping) and ev.get("schema") == HIERARCHICAL_EVENT_SCHEMA:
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
            "schema": HIERARCHICAL_EVENT_SCHEMA,
            "seq": int(self._state.get("seq", 0)) + 1,
            "type": etype,
            "at_utc": _iso(now),
            "worker_id": self.worker_id,
            "payload": dict(payload),
        }
        scratch = copy.deepcopy(self._state)
        self._apply(event, state=scratch)
        self._append_journal(event)
        self._state = scratch
        self._write_snapshot()
        return event

    # ---- Deterministic Event Application -----------------------------------

    @staticmethod
    def _batch_key(bakery_id: str, batch_id: str) -> str:
        return f"{bakery_id}/{batch_id}"

    @staticmethod
    def _ensure_piece_checkpoint(
        st: Dict[str, Any],
        *,
        bakery_id: str,
        batch_id: str,
        pack_id: str,
        loaf_id: str,
        slice_id: str,
        age_hours: Optional[float],
        at: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        phys_id = format_physical_bag_id(bakery_id, pack_id, loaf_id, slice_id)
        pieces = st.setdefault("pieces", {})
        if phys_id not in pieces:
            pieces[phys_id] = {
                "physical_specimen_id": phys_id,
                "bakery_id": bakery_id,
                "batch_id": batch_id,
                "pack_id": pack_id,
                "loaf_id": loaf_id,
                "slice_id": slice_id,
                "pack_loaf_key": pack_loaf_group_key(pack_id, loaf_id),
                "loaf_group_key": pack_loaf_group_key(pack_id, loaf_id, bakery_id=bakery_id),
                "created_at_utc": at,
                "checkpoints": {},
            }
        piece = pieces[phys_id]
        age_val: Optional[float] = None if age_hours is None else normalize_age_hours(age_hours)
        age_tag = format_age_tag(age_val)
        ckpts = piece.setdefault("checkpoints", {})
        if age_tag not in ckpts:
            ckpts[age_tag] = {
                "storage_duration_hours": age_val,
                "age_hours": age_val,
                "age_tag": age_tag,
                "accepted_touches": 0,
                "rejected_touches": 0,
                "next_pinch_index": 1,
                "complete": False,
                "episode_ids": [],
                "operators": [],
            }
        piece["last_age_hours"] = age_val
        return piece, ckpts[age_tag]

    def _recompute_batch_completion(self, st: Dict[str, Any], bkey: str, age_tag: str) -> bool:
        b = st["batches"][bkey]
        bakery_id = b["bakery_id"]
        batch_id = b["batch_id"]
        target_pieces = int(b["target_pieces"])
        done_pieces = 0
        for p in st.get("pieces", {}).values():
            if p["bakery_id"] == bakery_id and p["batch_id"] == batch_id:
                ck = p.get("checkpoints", {}).get(age_tag)
                if ck and ck.get("complete"):
                    done_pieces += 1
        b["completed_pieces_by_age"][age_tag] = done_pieces
        return done_pieces >= target_pieces

    def _apply(self, event: Mapping[str, Any], *, state: Optional[Dict[str, Any]] = None) -> None:
        st = self._state if state is None else state
        etype = event["type"]
        p = event.get("payload", {})
        at = str(event.get("at_utc", ""))

        if etype == "batch_selected":
            bakery_id = normalize_bakery_id(p["bakery_id"])
            batch_id = normalize_batch_id(p["batch_id"])
            prod = ProductIdentity.parse(p["product_identity"], display_name=str(p.get("product_name", "")))
            cond = VerifiedCondition.parse(p["verified_condition"])
            prov = validate_ground_truth_provenance(p["label_provenance"])
            age_h = normalize_age_hours(p.get("age_hours", 0.0))
            raw_batch_age = p.get("batch_age_hours")
            batch_age_h = normalize_age_hours(raw_batch_age) if raw_batch_age is not None else None
            split_tag = validate_split_tag(str(p.get("split_tag", "train")))
            pack_id = normalize_pack_id(str(p.get("pack_id", "BKG01")))
            loaf_id = normalize_loaf_id(str(p.get("loaf_id", "L01")))
            target_pieces = int(p.get("target_pieces", 10))
            touches_per_piece = int(p.get("touches_per_piece", 3))
            bkey = self._batch_key(bakery_id, batch_id)
            batches = st.setdefault("batches", {})
            if bkey in batches:
                b = batches[bkey]
                b["target_pieces"] = target_pieces
                b["touches_per_piece"] = touches_per_piece
                b["split_tag"] = split_tag
                if batch_age_h is not None:
                    b["batch_age_hours"] = batch_age_h
            else:
                batches[bkey] = {
                    "bakery_id": bakery_id,
                    "batch_id": batch_id,
                    "production_batch_id": batch_id,
                    "product_identity": prod.product_id,
                    "product_name": prod.display_name,
                    "verified_condition": cond.value,
                    "label_provenance": prov.value,
                    "target_pieces": target_pieces,
                    "touches_per_piece": touches_per_piece,
                    "split_tag": split_tag,
                    "batch_age_hours": batch_age_h,
                    "next_piece_index": 1,
                    "completed_pieces_by_age": {},
                    "created_at_utc": at,
                }
            st["active_bakery_id"] = bakery_id
            st["active_batch_id"] = batch_id
            st["active_pack_id"] = pack_id
            st["active_loaf_id"] = loaf_id
            st["active_age_hours"] = age_h
            st["active_split_tag"] = split_tag
            st["active_piece_id"] = None
            st["active_slice_id"] = None
            st["state"] = CollectionState.BATCH_READY.value

        elif etype == "piece_selected":
            bakery_id = st["active_bakery_id"]
            batch_id = st["active_batch_id"]
            if not (bakery_id and batch_id):
                raise CollectionStateError("Cannot select piece without an active batch")
            bkey = self._batch_key(bakery_id, batch_id)
            b = st["batches"][bkey]
            pack_id = normalize_pack_id(str(p.get("pack_id") or st.get("active_pack_id") or "BKG01"))
            loaf_id = normalize_loaf_id(str(p.get("loaf_id") or st.get("active_loaf_id") or "L01"))
            slice_id = normalize_slice_id(str(p["slice_id"]))
            raw_age_p = p.get("age_hours", st.get("active_age_hours", 0.0)) if "age_hours" in p else st.get("active_age_hours", 0.0)
            age_known = bool(p.get("age_known", raw_age_p is not None))
            age_h: Optional[float] = (
                None if (not age_known or raw_age_p is None) else normalize_age_hours(raw_age_p)
            )
            piece, ck = self._ensure_piece_checkpoint(
                st,
                bakery_id=bakery_id,
                batch_id=batch_id,
                pack_id=pack_id,
                loaf_id=loaf_id,
                slice_id=slice_id,
                age_hours=age_h,
                at=at,
            )
            if p.get("piece_index") is not None:
                b["next_piece_index"] = max(int(b["next_piece_index"]), int(p["piece_index"]) + 1)
            st["active_pack_id"] = pack_id
            st["active_loaf_id"] = loaf_id
            st["active_slice_id"] = slice_id
            st["active_piece_id"] = piece["physical_specimen_id"]
            st["active_age_hours"] = age_h
            piece["storage_age_known"] = age_known
            st["active_age_known"] = age_known
            st["pending_age_required_bag_id"] = None
            if p.get("explicit_age"):
                unresolved = st.setdefault("unresolved_age_required_bags", [])
                if piece["physical_specimen_id"] in unresolved:
                    unresolved.remove(piece["physical_specimen_id"])
            st["state"] = (
                CollectionState.CHECKPOINT_COMPLETE.value
                if ck["complete"]
                else CollectionState.PIECE_ACTIVE.value
            )

        elif etype == "piece_selection_blocked_age_required":
            # Durable Finding-5 guard: deactivate the previous active piece and persist BOTH
            # the active block AND the unresolved refused bag set across batch switches,
            # app restarts, undo, calibration, negative-mode, and other valid piece selections
            # until that refused bag is explicitly scanned with AGE_H.
            st["active_piece_id"] = None
            st["active_slice_id"] = None
            blocked_bag = str(p.get("bag_id") or "") or None
            st["pending_age_required_bag_id"] = blocked_bag
            if blocked_bag:
                unresolved = st.setdefault("unresolved_age_required_bags", [])
                if blocked_bag not in unresolved:
                    unresolved.append(blocked_bag)
            if st.get("active_batch_id"):
                st["state"] = CollectionState.BATCH_READY.value
            else:
                st["state"] = CollectionState.IDLE.value

        elif etype == "touch_started":
            if st.get("state") not in (
                CollectionState.PIECE_ACTIVE.value,
                CollectionState.CHECKPOINT_COMPLETE.value,
                CollectionState.BATCH_COMPLETE.value,
            ):
                raise CollectionStateError(
                    f"Cannot begin touch in state {st.get('state')!r} (expected 'piece_active' or 'checkpoint_complete')."
                )
            st["state"] = CollectionState.CAPTURING_TOUCH.value

        elif etype == "touch_aborted":
            if st.get("state") != CollectionState.CAPTURING_TOUCH.value:
                raise CollectionStateError(
                    f"Cannot abort touch in state {st.get('state')!r} (expected 'capturing_touch')."
                )
            st["state"] = CollectionState.PIECE_ACTIVE.value

        elif etype == "touch_completed":
            trec = dict(p["touch"])
            ident = SpecimenIdentity.from_dict(trec["identity"])
            validate_ground_truth_provenance(trec["label_source"])
            bkey = self._batch_key(ident.bakery_id, ident.batch_id)
            b = st["batches"][bkey]
            _, ck = self._ensure_piece_checkpoint(
                st,
                bakery_id=ident.bakery_id,
                batch_id=ident.batch_id,
                pack_id=ident.pack_id,
                loaf_id=ident.loaf_id,
                slice_id=ident.slice_id or "P01",
                age_hours=ident.age_hours,
                at=at,
            )
            if trec["status"] == "accepted":
                for prev in st.get("touches", []):
                    if prev.get("status") == "accepted" and prev["identity"]["touch_uid"] == ident.touch_uid:
                        raise CollectionStateError(f"Duplicate accepted touch_uid {ident.touch_uid!r}")
                ck["accepted_touches"] = int(ck["accepted_touches"]) + 1
                ck["next_pinch_index"] = max(int(ck["next_pinch_index"]), ident.pinch_index + 1)
                ck.setdefault("episode_ids", []).append(trec["episode_id"])
                op_id = str(trec.get("operator_id") or "")
                if op_id and op_id not in ck.setdefault("operators", []):
                    ck["operators"].append(op_id)
                if ck["accepted_touches"] >= int(b["touches_per_piece"]):
                    ck["complete"] = True
                    batch_done = self._recompute_batch_completion(st, bkey, ident.age_tag)
                    st["state"] = (
                        CollectionState.BATCH_COMPLETE.value
                        if batch_done
                        else CollectionState.CHECKPOINT_COMPLETE.value
                    )
                else:
                    st["state"] = CollectionState.PIECE_ACTIVE.value
            else:
                ck["rejected_touches"] = int(ck["rejected_touches"]) + 1
                st["state"] = CollectionState.PIECE_ACTIVE.value
            # CRITICAL INVARIANT: active_piece_id / physical_specimen_id NEVER auto-increments!
            st.setdefault("touches", []).append(trec)

        elif etype == "touch_undone":
            eid = str(p["episode_id"])
            trec = next((t for t in st.get("touches", []) if t["episode_id"] == eid), None)
            if trec is None or trec["status"] == "undone":
                raise CollectionStateError(f"Touch {eid!r} cannot be undone")
            prior = trec["status"]
            trec["status"] = "undone"
            trec["undone_from_status"] = prior
            trec["undone_at_utc"] = at
            trec["undo_reason"] = str(p.get("reason", ""))
            ident = SpecimenIdentity.from_dict(trec["identity"])
            bkey = self._batch_key(ident.bakery_id, ident.batch_id)
            b = st["batches"][bkey]
            _, ck = self._ensure_piece_checkpoint(
                st,
                bakery_id=ident.bakery_id,
                batch_id=ident.batch_id,
                pack_id=ident.pack_id,
                loaf_id=ident.loaf_id,
                slice_id=ident.slice_id or "P01",
                age_hours=ident.age_hours,
                at=at,
            )
            if prior == "accepted":
                ck["accepted_touches"] = max(0, int(ck["accepted_touches"]) - 1)
                if int(ck["next_pinch_index"]) == ident.pinch_index + 1:
                    ck["next_pinch_index"] = ident.pinch_index
                if eid in ck.get("episode_ids", []):
                    ck["episode_ids"].remove(eid)
                if ck["accepted_touches"] < int(b["touches_per_piece"]):
                    ck["complete"] = False
                self._recompute_batch_completion(st, bkey, ident.age_tag)
                if st.get("pending_age_required_bag_id"):
                    # Never clear a persisted missing-age block or restore the previous piece on undo.
                    st["active_piece_id"] = None
                    st["active_slice_id"] = None
                    st["state"] = CollectionState.BATCH_READY.value
                else:
                    st["active_bakery_id"] = ident.bakery_id
                    st["active_batch_id"] = ident.batch_id
                    st["active_pack_id"] = ident.pack_id
                    st["active_loaf_id"] = ident.loaf_id
                    st["active_slice_id"] = ident.slice_id
                    st["active_piece_id"] = ident.physical_specimen_id
                    st["active_age_hours"] = ident.age_hours
                    st["state"] = CollectionState.PIECE_ACTIVE.value
            else:
                ck["rejected_touches"] = max(0, int(ck["rejected_touches"]) - 1)

        else:
            raise ValueError(f"Unknown hierarchical collection event type {etype!r}")

        st["seq"] = int(event["seq"])

    # ---- Queries ------------------------------------------------------------

    @property
    def state(self) -> CollectionState:
        return CollectionState(self._state["state"])

    @property
    def pending_age_required_bag_id(self) -> Optional[str]:
        val = self._state.get("pending_age_required_bag_id")
        return str(val) if val else None

    @property
    def unresolved_age_required_bags(self) -> Tuple[str, ...]:
        return tuple(str(x) for x in (self._state.get("unresolved_age_required_bags") or ()) if str(x))

    def active_batch(self) -> Optional[Dict[str, Any]]:
        bk = self._state.get("active_bakery_id")
        bid = self._state.get("active_batch_id")
        if not (bk and bid):
            return None
        return copy.deepcopy(self._state["batches"].get(self._batch_key(bk, bid)))

    def active_identity(self) -> Optional[SpecimenIdentity]:
        """Return the current immutable `physical_specimen_id` + `storage_duration_hours` + `next_pinch_index`."""
        bk = self._state.get("active_bakery_id")
        bid = self._state.get("active_batch_id")
        phys_id = self._state.get("active_piece_id")
        if not (bk and bid and phys_id):
            return None
        pk = str(self._state.get("active_pack_id") or "BKG01")
        lf = str(self._state.get("active_loaf_id") or "L01")
        sl = str(self._state.get("active_slice_id") or "P01")
        raw_age = self._state.get("active_age_hours", 0.0)
        age_known = bool(self._state.get("active_age_known", raw_age is not None))
        age_h: Optional[float] = (
            None if (not age_known or raw_age is None) else normalize_age_hours(raw_age)
        )
        piece = self._state.get("pieces", {}).get(phys_id)
        nxt = 1
        if piece:
            ck = piece.get("checkpoints", {}).get(format_age_tag(age_h))
            if ck:
                nxt = int(ck["next_pinch_index"])
        return SpecimenIdentity(
            bakery_id=bk,
            batch_id=bid,
            physical_piece_id=phys_id,
            age_hours=age_h,
            touch_index=nxt,
            pack_id=pk,
            loaf_id=lf,
            slice_id=sl,
        )

    def touches(self, *, include_undone: bool = True) -> List[HierarchicalTouchRecord]:
        out = [HierarchicalTouchRecord.from_dict(t) for t in self._state.get("touches", [])]
        return out if include_undone else [t for t in out if t.status != "undone"]

    def piece_history(self, physical_specimen_id: str) -> Dict[str, Any]:
        raw = self._state.get("pieces", {}).get(physical_specimen_id)
        if raw is None:
            raise KeyError(f"Unknown physical_specimen_id {physical_specimen_id!r}")
        return copy.deepcopy(raw)

    def accepted_touches_for_piece_in_session(
        self,
        physical_specimen_id: str,
        age_hours: Optional[float],
        *,
        session_id: Optional[str] = None,
    ) -> int:
        """Count accepted (non-undone) touches for one piece at one age tag inside ONE session."""
        target_sess = str(session_id if session_id is not None else self.session_id)
        target_age = format_age_tag(age_hours)
        return sum(
            1
            for t in self._state.get("touches", [])
            if t.get("status") == "accepted"
            and str(t.get("session_id", "")) == target_sess
            and str((t.get("identity") or {}).get("physical_specimen_id", "")) == str(physical_specimen_id)
            and str((t.get("identity") or {}).get("age_tag", "")) == target_age
        )

    def summary(self) -> Dict[str, Any]:
        b = self.active_batch()
        ident = self.active_identity()
        raw_age = self._state.get("active_age_hours", 0.0)
        piece_obj = self._state.get("pieces", {}).get(ident.physical_specimen_id) if ident else None
        age_known = bool(
            piece_obj.get("storage_age_known", self._state.get("active_age_known", raw_age is not None))
            if isinstance(piece_obj, Mapping)
            else self._state.get("active_age_known", raw_age is not None)
        )
        age_h: Optional[float] = None if (not age_known or raw_age is None) else float(raw_age)
        age_tag = format_age_tag(age_h)
        accepted_on_ckpt = 0
        accepted_in_session = 0
        touches_target = int(b["touches_per_piece"]) if b else 0
        completed_pieces = int(b.get("completed_pieces_by_age", {}).get(age_tag, 0)) if b else 0
        target_pieces = int(b["target_pieces"]) if b else 0
        if ident is not None:
            piece = self._state.get("pieces", {}).get(ident.physical_specimen_id)
            if piece:
                ck = piece.get("checkpoints", {}).get(ident.age_tag)
                if ck:
                    accepted_on_ckpt = int(ck["accepted_touches"])
            accepted_in_session = self.accepted_touches_for_piece_in_session(
                ident.physical_specimen_id, ident.age_hours
            )
        return {
            "state": self.state.value,
            "session_id": self.session_id,
            "pending_age_required_bag_id": self.pending_age_required_bag_id,
            "unresolved_age_required_bags": list(self.unresolved_age_required_bags),
            "bakery_id": self._state.get("active_bakery_id"),
            "batch_id": self._state.get("active_batch_id"),
            "production_batch_id": self._state.get("active_batch_id"),
            "pack_id": self._state.get("active_pack_id"),
            "loaf_id": self._state.get("active_loaf_id"),
            "slice_id": self._state.get("active_slice_id"),
            "physical_specimen_id": self._state.get("active_piece_id"),
            "physical_piece_id": self._state.get("active_piece_id"),
            "storage_duration_hours": age_h,
            "age_hours": age_h,
            "storage_age_known": age_known,
            "storage_age_status": ("known" if age_known else "unknown"),
            "age_tag": age_tag,
            "next_pinch_index": ident.pinch_index if ident else None,
            "next_touch_index": ident.touch_index if ident else None,
            "accepted_touches_on_checkpoint": accepted_on_ckpt,
            "accepted_touches_in_session": accepted_in_session,
            "touches_per_piece": touches_target,
            "completed_pieces_at_age": completed_pieces,
            "target_pieces": target_pieces,
            "split_tag": self._state.get("active_split_tag", "train"),
            "active_identity": ident.to_dict() if ident else None,
            "total_accepted_touches": sum(1 for t in self._state.get("touches", []) if t["status"] == "accepted"),
            "total_rejected_touches": sum(1 for t in self._state.get("touches", []) if t["status"] == "rejected"),
            "total_unique_pieces": len(self._state.get("pieces", {})),
            "total_unique_loaf_groups": len({p["loaf_group_key"] for p in self._state.get("pieces", {}).values()}),
        }

    def leakage_audit(self) -> Dict[str, Any]:
        """Verify zero duplicate accepted `touch_uid`s and leak-free `(pack_id, loaf_id)` grouping."""
        accepted = [t for t in self.touches(include_undone=False) if t.status == "accepted"]
        seen_touch_uids: set[str] = set()
        duplicate_touch_uids: List[str] = []
        ages_by_piece: Dict[str, set[float]] = {}
        operators_by_piece: Dict[str, set[str]] = {}
        pieces_by_loaf: Dict[str, set[str]] = {}
        splits_by_loaf: Dict[str, set[str]] = {}
        for t in accepted:
            uid = t.identity.touch_uid
            if uid in seen_touch_uids:
                duplicate_touch_uids.append(uid)
            seen_touch_uids.add(uid)
            phys = t.identity.physical_specimen_id
            lkey = t.identity.loaf_group_key
            ages_by_piece.setdefault(phys, set()).add(t.identity.storage_duration_hours)
            if t.operator_id:
                operators_by_piece.setdefault(phys, set()).add(t.operator_id)
            pieces_by_loaf.setdefault(lkey, set()).add(phys)
            splits_by_loaf.setdefault(lkey, set()).add(t.split_tag)

        leaking_loaves = {k: sorted(v) for k, v in splits_by_loaf.items() if len(v) > 1}
        return {
            "ok": len(duplicate_touch_uids) == 0 and len(leaking_loaves) == 0,
            "accepted_touches": len(accepted),
            "unique_pieces": len(ages_by_piece),
            "unique_loaf_groups": len(pieces_by_loaf),
            "longitudinal_pieces": sum(1 for ages in ages_by_piece.values() if len(ages) > 1),
            "multi_operator_pieces": sum(1 for ops in operators_by_piece.values() if len(ops) > 1),
            "duplicate_touch_uids": duplicate_touch_uids,
            "leaking_loaf_groups": leaking_loaves,
            "pieces_per_loaf_group": {k: sorted(v) for k, v in pieces_by_loaf.items()},
        }

    # ---- Transitions --------------------------------------------------------

    def select_batch(
        self,
        *,
        bakery_id: str,
        batch_id: str,
        product_identity: Union[str, ProductIdentity],
        verified_condition: Union[str, VerifiedCondition],
        pack_id: str = "BKG01",
        loaf_id: str = "L01",
        target_pieces: int = 10,
        touches_per_piece: int = 3,
        age_hours: float = 0.0,
        storage_duration_hours: Optional[float] = None,
        label_provenance: Union[str, LabelProvenance] = LabelProvenance.INDEPENDENT_BATCH_VERIFICATION,
        split_tag: str = "train",
        start_first_piece: bool = True,
    ) -> Optional[SpecimenIdentity]:
        """Select or resume a bakery batch and optionally activate the initial slice/piece."""
        bk = normalize_bakery_id(bakery_id)
        bid = normalize_batch_id(batch_id)
        pk = normalize_pack_id(pack_id)
        lf = normalize_loaf_id(loaf_id)
        prod = ProductIdentity.parse(product_identity)
        cond = VerifiedCondition.parse(verified_condition)
        prov = validate_ground_truth_provenance(label_provenance)
        age_h = normalize_age_hours(age_hours if storage_duration_hours is None else storage_duration_hours)
        explicit_batch_age = (
            age_h if (storage_duration_hours is not None or float(age_hours) > 0.0) else None
        )
        stag = validate_split_tag(split_tag)
        if int(target_pieces) < 1 or int(touches_per_piece) < 1:
            raise ValueError("target_pieces and touches_per_piece must be >= 1")

        bkey = self._batch_key(bk, bid)
        existing = self._state.get("batches", {}).get(bkey)
        if existing is not None:
            if (
                existing["product_identity"] != prod.product_id
                or existing["verified_condition"] != cond.value
            ):
                raise BatchConflictError(
                    f"Batch {bkey} already registered as {existing['product_identity']} / "
                    f"{existing['verified_condition']}; cannot overwrite with "
                    f"{prod.product_id} / {cond.value}."
                )

        self._commit(
            "batch_selected",
            {
                "bakery_id": bk,
                "batch_id": bid,
                "pack_id": pk,
                "loaf_id": lf,
                "product_identity": prod.product_id,
                "product_name": prod.display_name,
                "verified_condition": cond.value,
                "label_provenance": prov.value,
                "target_pieces": int(target_pieces),
                "touches_per_piece": int(touches_per_piece),
                "age_hours": age_h,
                "batch_age_hours": explicit_batch_age,
                "split_tag": stag,
            },
        )
        if start_first_piece:
            return self.select_piece(pack_id=pk, loaf_id=lf, slice_id="P01", age_hours=age_h)
        return None

    def select_physical_bag(
        self,
        physical_bag_id: str,
        *,
        storage_duration_hours: Optional[float] = None,
    ) -> SpecimenIdentity:
        """Explicitly select a physical specimen by its ``toko-bungkus-loaf-potong`` bag ID."""
        bk, pk, lf, sl = parse_physical_bag_id(physical_bag_id)
        if self._state.get("active_bakery_id") and bk != self._state["active_bakery_id"]:
            raise SpecimenIdentityError(
                f"Bag ID {physical_bag_id!r} belongs to bakery {bk!r}, active batch is {self._state['active_bakery_id']!r}"
            )
        return self.select_piece(
            pack_id=pk,
            loaf_id=lf,
            slice_id=sl,
            age_hours=storage_duration_hours,
        )

    def select_piece(
        self,
        physical_piece_id: Optional[str] = None,
        *,
        pack_id: Optional[str] = None,
        loaf_id: Optional[str] = None,
        slice_id: Optional[str] = None,
        age_hours: Optional[float] = None,
        storage_duration_hours: Optional[float] = None,
        allow_unknown_age: bool = False,
    ) -> SpecimenIdentity:
        """Explicitly select a physical specimen (new, different slice/loaf/pack, or paired-ageing revisit).

        Age-label isolation (Finding 4):
          - If an explicit age (``storage_duration_hours`` / ``age_hours``) is passed, use it.
          - If no age is given and the specimen ALREADY exists in this store (re-selecting the
            same physical specimen), preserve THAT specimen's own recorded age.
          - If no age is given and the specimen is NEW, default to ``0.0`` (``0h``) — NEVER
            inherit the previous specimen's or previous session's stale age tag (e.g. ``24h``).
        """
        b = self.active_batch()
        if b is None:
            raise CollectionStateError("No active batch; call select_batch() first.")
        if self.state == CollectionState.CAPTURING_TOUCH:
            raise CollectionStateError("Cannot switch piece while a touch is actively being captured.")

        raw_age = storage_duration_hours if storage_duration_hours is not None else age_hours
        eff_pk = normalize_pack_id(pack_id or self._state.get("active_pack_id") or "BKG01")
        eff_lf = normalize_loaf_id(loaf_id or self._state.get("active_loaf_id") or "L01")
        piece_index: Optional[int] = None

        if physical_piece_id is not None and str(physical_piece_id).count("-") == 3:
            p_bk, p_pk, p_lf, p_sl = parse_physical_bag_id(physical_piece_id)
            if p_bk != b["bakery_id"]:
                raise SpecimenIdentityError(
                    f"physical_specimen_id {physical_piece_id!r} bakery {p_bk!r} != active bakery {b['bakery_id']!r}"
                )
            eff_pk, eff_lf, eff_sl = p_pk, p_lf, p_sl
        elif slice_id is not None:
            eff_sl = normalize_slice_id(slice_id)
        elif physical_piece_id is not None:
            eff_sl = normalize_slice_id(physical_piece_id)
        else:
            piece_index = int(b["next_piece_index"])
            eff_sl = piece_id_for(piece_index)

        target_phys_id = format_physical_bag_id(b["bakery_id"], eff_pk, eff_lf, eff_sl)
        explicit_age_given = raw_age is not None
        age_known = True
        if explicit_age_given:
            eff_age = normalize_age_hours(raw_age)
        else:
            unresolved_bags = set(self.unresolved_age_required_bags)
            if target_phys_id in unresolved_bags:
                # A bag previously refused for missing AGE_H MUST STILL require an explicit AGE_H
                # on any bare rescan, regardless of batch switches, restarts, or other piece scans.
                self._commit(
                    "piece_selection_blocked_age_required",
                    {
                        "bag_id": target_phys_id,
                        "batch_id": b["batch_id"],
                        "verified_condition": str(b.get("verified_condition") or ""),
                        "active_age_hours": float(self._state.get("active_age_hours", 0.0) or 0.0),
                    },
                )
                raise MissingSpecimenAgeError(
                    f"AGE_H is still required for previously refused specimen {target_phys_id!r}. "
                    "Scan with explicit AGE_H (e.g. AGE_H=0/24/48/72)."
                )
            existing_piece = self._state.get("pieces", {}).get(target_phys_id)
            if isinstance(existing_piece, Mapping):
                # Re-selecting the SAME physical specimen keeps THAT specimen's own recorded age (or None if unknown).
                age_known = bool(existing_piece.get("storage_age_known", True))
                if not age_known and existing_piece.get("last_age_hours") is None:
                    eff_age: Optional[float] = None
                elif existing_piece.get("last_age_hours") is not None:
                    eff_age = normalize_age_hours(existing_piece["last_age_hours"])
                else:
                    ckpts = existing_piece.get("checkpoints") or {}
                    ckpt_ages = [
                        float(ck["age_hours"])
                        for ck in ckpts.values()
                        if isinstance(ck, Mapping) and ck.get("age_hours") is not None
                    ]
                    eff_age = normalize_age_hours(max(ckpt_ages)) if ckpt_ages else (None if not age_known else 0.0)
            else:
                # New specimen with no explicit AGE_H:
                # 1. If the active batch itself carries an explicit paired-ageing age (> 0h), use it.
                # 2. If allow_unknown_age is True (preassigned task without an assigned age), NEVER
                #    fabricate 0h or 24h — record age_hours=None and checkpoint HUNK!
                # 3. Otherwise, if verified_stale or active checkpoint > 0h, REFUSE and require AGE_H.
                # 4. Otherwise (fresh batch), default cleanly to 0.0 (0h).
                batch_explicit_age = b.get("batch_age_hours")
                batch_cond = str(b.get("verified_condition") or "").strip().lower()
                raw_active_age = self._state.get("active_age_hours")
                active_age_h = float(raw_active_age) if raw_active_age is not None else 0.0
                if batch_explicit_age is not None and float(batch_explicit_age) > 0.0:
                    eff_age = normalize_age_hours(batch_explicit_age)
                elif allow_unknown_age:
                    eff_age = None
                    age_known = False
                elif batch_cond == "verified_stale" or active_age_h > 0.0:
                    # Durably deactivate the previous active piece and persist the missing-age block
                    # BEFORE raising so restarts, batch rescans, undo, etc. cannot fall back to the old piece.
                    self._commit(
                        "piece_selection_blocked_age_required",
                        {
                            "bag_id": target_phys_id,
                            "batch_id": b["batch_id"],
                            "verified_condition": batch_cond,
                            "active_age_hours": active_age_h,
                        },
                    )
                    raise MissingSpecimenAgeError(
                        f"AGE_H is required for new specimen {target_phys_id!r} in "
                        f"batch {b['batch_id']!r} (condition={batch_cond!r}, active_age_hours={active_age_h:g}h). "
                        "Scan with explicit AGE_H (e.g. AGE_H=24/48/72)."
                    )
                else:
                    eff_age = 0.0

        self._commit(
            "piece_selected",
            {
                "pack_id": eff_pk,
                "loaf_id": eff_lf,
                "slice_id": eff_sl,
                "piece_index": piece_index,
                "age_hours": eff_age,
                "explicit_age": explicit_age_given,
                "age_known": age_known,
            },
        )
        ident = self.active_identity()
        assert ident is not None
        return ident

    def advance_age_checkpoint(self, storage_duration_hours: float) -> SpecimenIdentity:
        """Re-measure the EXACT SAME ``physical_specimen_id`` at a new paired ageing checkpoint (0h/24h/48h/72h)."""
        phys_id = self._state.get("active_piece_id")
        if not phys_id:
            raise CollectionStateError("No active physical specimen to advance storage duration.")
        return self.select_physical_bag(
            phys_id, storage_duration_hours=normalize_age_hours(storage_duration_hours)
        )

    def next_piece(
        self,
        *,
        pack_id: Optional[str] = None,
        loaf_id: Optional[str] = None,
        slice_id: Optional[str] = None,
        age_hours: Optional[float] = None,
        allow_unknown_age: bool = False,
    ) -> SpecimenIdentity:
        """Explicitly advance to a new physical slice/loaf/pack (NEVER called automatically on accept)."""
        return self.select_piece(
            None,
            pack_id=pack_id,
            loaf_id=loaf_id,
            slice_id=slice_id,
            age_hours=age_hours,
            allow_unknown_age=allow_unknown_age,
        )

    def begin_touch(self) -> SpecimenIdentity:
        """Begin a pinch on the active physical specimen (repeat pinches allowed across sessions)."""
        if self.state not in (
            CollectionState.PIECE_ACTIVE,
            CollectionState.CHECKPOINT_COMPLETE,
            CollectionState.BATCH_COMPLETE,
        ):
            raise CollectionStateError(
                f"Cannot begin touch in state {self.state.value!r}; select a physical specimen first."
            )
        ident = self.active_identity()
        assert ident is not None
        self._commit("touch_started", {"touch_uid": ident.touch_uid})
        return ident

    def abort_touch(self, *, reason: str = "aborted") -> None:
        """Cancel an active touch without advancing ``pinch_index``."""
        self._commit("touch_aborted", {"reason": str(reason or "aborted")})

    def set_exploration_action(self, action: Optional[str]) -> Optional[str]:
        """Select the active exploration action (e.g. ``P1``, ``P2``, ``P3``, ``squeeze``, ``slide``)."""
        if action is None or not str(action).strip():
            self.active_exploration_action = None
            return None
        self.active_exploration_action = validate_exploration_action(action)
        return self.active_exploration_action

    def complete_touch(
        self,
        *,
        accepted: bool,
        episode_id: str,
        reject_reason: str = "",
        raw_tactile_sha256: str = "",
        qc_status: str = "",
        operator_id: Optional[str] = None,
        session_id: Optional[str] = None,
        glove_id: Optional[str] = None,
        calibration_id: Optional[str] = None,
        exploration_action: Optional[str] = None,
        split_tag: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> HierarchicalTouchRecord:
        """Record one touch on the active ``physical_specimen_id``.

        NEVER auto-increments ``physical_specimen_id`` on acceptance! Repeated pinches and
        different operators touching the same piece keep the exact same ``physical_specimen_id``
        and increment ``pinch_index`` only when accepted.
        """
        if self.state in (
            CollectionState.PIECE_ACTIVE,
            CollectionState.CHECKPOINT_COMPLETE,
            CollectionState.BATCH_COMPLETE,
        ):
            self.begin_touch()
        if self.state != CollectionState.CAPTURING_TOUCH:
            raise CollectionStateError(
                f"Cannot complete touch in state {self.state.value!r}; call begin_touch() first."
            )
        b = self.active_batch()
        ident = self.active_identity()
        assert b is not None and ident is not None
        eff_op = str(operator_id or self.worker_id or "op_unknown")
        eff_sess = str(session_id or self.session_id or "session_default")
        eff_glove = str(glove_id or self.glove_id or "glove_unknown")
        eff_cal = str(calibration_id or self.calibration_id or "cal_v1")
        eff_act = validate_exploration_action(
            exploration_action if exploration_action is not None else self.active_exploration_action
        )
        eff_split = validate_split_tag(split_tag or str(self._state.get("active_split_tag") or b.get("split_tag") or "train"))
        now = self._clock()
        trec = {
            "seq": int(self._state.get("seq", 0)) + 1,
            "episode_id": str(episode_id),
            "captured_at": _iso(now),
            "recorded_at_utc": _iso(now),
            "status": "accepted" if accepted else "rejected",
            "identity": ident.to_dict(),
            "session_id": eff_sess,
            "operator_id": eff_op,
            "glove_id": eff_glove,
            "product_identity": b["product_identity"],
            "verified_condition": b["verified_condition"],
            "label_source": b["label_provenance"],
            "calibration_id": eff_cal,
            "exploration_action": eff_act,
            "split_tag": eff_split,
            "reject_reason": "" if accepted else str(reject_reason or "rejected"),
            "raw_tactile_sha256": str(raw_tactile_sha256 or ""),
            "qc_status": str(qc_status or ""),
            "metadata": dict(metadata or {}),
        }
        self._commit("touch_completed", {"touch": trec})
        return HierarchicalTouchRecord.from_dict(trec)

    def undo_last_touch(self, *, reason: str = "worker_undo") -> Optional[HierarchicalTouchRecord]:
        """Undo the most recent non-undone touch and restore ``pinch_index`` cleanly."""
        target = next(
            (t for t in reversed(self._state.get("touches", [])) if t["status"] != "undone"),
            None,
        )
        if target is None:
            return None
        self._commit(
            "touch_undone",
            {"episode_id": target["episode_id"], "reason": str(reason or "worker_undo")},
        )
        updated = next(t for t in self._state["touches"] if t["episode_id"] == target["episode_id"])
        return HierarchicalTouchRecord.from_dict(updated)


__all__ = [
    "CollectionState",
    "CollectionStateError",
    "HIERARCHICAL_EVENT_SCHEMA",
    "HIERARCHICAL_STATE_SCHEMA",
    "HierarchicalCollectionStateMachine",
    "HierarchicalTouchRecord",
    "MissingSpecimenAgeError",
    "REQUIRED_SPECIMEN_RECORDING_FIELDS",
    "SpecimenIdentity",
    "SpecimenIdentityError",
    "VALID_EXPLORATION_ACTIONS",
    "VALID_SPLIT_TAGS",
    "build_specimen_recording_record",
    "format_age_tag",
    "format_physical_bag_id",
    "group_recordings_by_pack_loaf",
    "normalize_age_hours",
    "normalize_bakery_id",
    "normalize_batch_id",
    "normalize_loaf_id",
    "normalize_pack_id",
    "normalize_piece_id",
    "normalize_slice_id",
    "pack_loaf_group_key",
    "parse_age_tag",
    "parse_physical_bag_id",
    "parse_specimen_identity",
    "piece_id_for",
    "validate_exploration_action",
    "validate_specimen_recording_record",
    "validate_split_tag",
    "verify_split_disjoint_by_pack_loaf",
]
