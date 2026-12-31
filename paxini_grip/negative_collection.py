"""Isolated Non-Bread Negative-Class Collection Support (WS-C).

Provides a strictly separate label and recording namespace for non-bread negative controls
(hard surfaces, foams, fabrics, air pinches, finger-on-finger) so negative recordings:

  - Use the dedicated ``negative|<surface>`` label namespace (e.g. ``negative|table``,
    ``negative|laptop``, ``negative|mouse_pad``, ``negative|sponge``, ``negative|fabric``,
    ``negative|air_pinch``, ``negative|finger_on_finger``).
  - Use the dedicated ``NEG-...`` recording identifier namespace (never a bread
    ``toko-bungkus-loaf-potong`` ``physical_specimen_id``).
  - NEVER mix with bread specimen IDs, NEVER mutate bread ``physical_specimen_id``
    integrity, NEVER relabel existing bread recordings, and NEVER increment bread
    specimen counts in :class:`paxini_grip.batch_collection.BatchCollectionSession` or
    :class:`paxini_grip.specimen_identity.HierarchicalCollectionStateMachine`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from .batch_collection import _atomic_write_json
from .dataset_recorder import _atomic_savez_compressed, _atomic_write_text
from .episode_qc import SourceProvenance, compute_raw_tactile_sha256
from .specimen_identity import (
    SpecimenIdentityError,
    parse_physical_bag_id,
    validate_exploration_action,
    validate_split_tag,
)

NEGATIVE_COLLECTION_SCHEMA = "paxini_negative_collection_v1"
NEGATIVE_EVENT_SCHEMA = "paxini_negative_collection_event_v1"

NEGATIVE_LABEL_PREFIX = "negative|"
NEGATIVE_RECORDING_PREFIX = "NEG-"

KNOWN_NEGATIVE_LABELS: Tuple[str, ...] = (
    "negative|table",
    "negative|laptop",
    "negative|mouse_pad",
    "negative|sponge",
    "negative|fabric",
    "negative|air_pinch",
    "negative|finger_on_finger",
)

_SURFACE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
_FORBIDDEN_BREAD_TERMS = frozenset({
    "bread",
    "baguette",
    "banh_mi",
    "brioche",
    "croissant",
    "sourdough",
    "ciabatta",
    "bun",
    "loaf",
    "roti",
    "verified_fresh",
    "verified_stale",
    "verified_underproofed",
    "verified_overproofed",
    "verified_soft",
    "verified_firm",
})


class NegativeCollectionError(ValueError):
    """Raised when a negative recording violates namespace or bread-isolation invariants."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def is_negative_label(label: Optional[str]) -> bool:
    """Return True iff ``label`` belongs to the dedicated ``negative|...`` namespace."""
    s = str(label or "").strip().lower()
    return s.startswith(NEGATIVE_LABEL_PREFIX) and len(s) > len(NEGATIVE_LABEL_PREFIX)


def is_negative_recording_id(recording_id: Optional[str]) -> bool:
    """Return True iff ``recording_id`` uses the dedicated ``NEG-`` negative namespace."""
    s = str(recording_id or "").strip()
    return s.startswith(NEGATIVE_RECORDING_PREFIX) and len(s) > len(NEGATIVE_RECORDING_PREFIX)


def validate_negative_label(
    label: str,
    *,
    allow_custom_surface: bool = True,
) -> str:
    """Validate and canonicalize a ``negative|<surface>`` label; strictly rejects bread terms."""
    raw = str(label or "").strip().lower()
    if not raw.startswith(NEGATIVE_LABEL_PREFIX):
        raise NegativeCollectionError(
            f"Negative label {label!r} must start with {NEGATIVE_LABEL_PREFIX!r} "
            f"(e.g. {', '.join(KNOWN_NEGATIVE_LABELS[:4])})."
        )
    surface = raw[len(NEGATIVE_LABEL_PREFIX) :].strip()
    if not surface or not _SURFACE_SLUG_RE.match(surface):
        raise NegativeCollectionError(
            f"Invalid negative surface slug in {label!r}; expected lowercase ASCII letters/digits/underscore."
        )
    tokens = set(surface.split("_")) | {surface}
    if tokens & _FORBIDDEN_BREAD_TERMS:
        raise NegativeCollectionError(
            f"Refusing bread term inside negative label {label!r}; negative namespace is for non-bread controls only."
        )
    canon = f"{NEGATIVE_LABEL_PREFIX}{surface}"
    if not allow_custom_surface and canon not in KNOWN_NEGATIVE_LABELS:
        raise NegativeCollectionError(
            f"Unknown negative label {label!r}; expected one of {KNOWN_NEGATIVE_LABELS}."
        )
    return canon


def looks_like_bread_specimen_id(candidate: Optional[str]) -> bool:
    """Return True if ``candidate`` matches bread ``toko-bungkus-loaf-potong`` or ``BATCH-S0001`` patterns."""
    s = str(candidate or "").strip()
    if not s or is_negative_recording_id(s):
        return False
    if re.search(r"-S\d{4}$", s):
        return True
    try:
        parse_physical_bag_id(s)
        return True
    except SpecimenIdentityError:
        return False


def assert_not_bread_specimen_id(value: Optional[str], *, field_name: str = "physical_specimen_id") -> None:
    """Fail-closed guard: a negative recording MUST NEVER be assigned a bread ``physical_specimen_id``."""
    if value is None or not str(value).strip():
        return
    s = str(value).strip()
    if looks_like_bread_specimen_id(s) or not is_negative_recording_id(s):
        raise NegativeCollectionError(
            f"Refusing {field_name}={value!r} on a non-bread negative recording: "
            "negative controls must never carry a bread physical_specimen_id."
        )


def format_negative_recording_id(negative_label: str, session_id: str, seq: int) -> str:
    """Deterministic negative recording ID (`NEG-<surface>-<session>-<seq:04d>`), disjoint from bread IDs."""
    canon = validate_negative_label(negative_label)
    surface = canon[len(NEGATIVE_LABEL_PREFIX) :]
    sess_slug = re.sub(r"[^A-Za-z0-9_]+", "_", str(session_id or "sess").strip()).strip("_")[:24] or "sess"
    idx = int(seq)
    if idx < 1:
        raise NegativeCollectionError(f"Negative recording sequence must be >= 1, got {seq!r}")
    return f"{NEGATIVE_RECORDING_PREFIX}{surface}-{sess_slug}-{idx:04d}"


@dataclass(frozen=True)
class NegativeRecording:
    """One non-bread negative control recording (strictly isolated from bread specimen identity)."""

    negative_recording_id: str
    episode_id: str
    negative_label: str
    surface: str
    seq: int
    captured_at: str
    session_id: str
    operator_id: str
    glove_id: str
    calibration_id: str
    exploration_action: str = "squeeze"
    split_tag: str = "train"
    raw_tactile_sha256: str = ""
    qc_status: str = ""
    data_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": NEGATIVE_COLLECTION_SCHEMA,
            "is_bread": False,
            "is_negative_control": True,
            "negative_recording_id": self.negative_recording_id,
            "episode_id": self.episode_id,
            "negative_label": self.negative_label,
            "surface": self.surface,
            "seq": int(self.seq),
            "captured_at": self.captured_at,
            "session_id": self.session_id,
            "operator_id": self.operator_id,
            "glove_id": self.glove_id,
            "calibration_id": self.calibration_id,
            "exploration_action": self.exploration_action,
            "split_tag": self.split_tag,
            "raw_tactile_sha256": self.raw_tactile_sha256,
            "qc_status": self.qc_status,
            "data_ref": self.data_ref,
            # Explicitly None: negative controls NEVER carry bread identity fields
            "physical_specimen_id": None,
            "product_identity": None,
            "verified_condition": None,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NegativeRecording":
        return cls(
            negative_recording_id=str(raw["negative_recording_id"]),
            episode_id=str(raw["episode_id"]),
            negative_label=validate_negative_label(str(raw["negative_label"])),
            surface=str(raw["surface"]),
            seq=int(raw["seq"]),
            captured_at=str(raw.get("captured_at", "")),
            session_id=str(raw.get("session_id", "")),
            operator_id=str(raw.get("operator_id", "")),
            glove_id=str(raw.get("glove_id", "")),
            calibration_id=str(raw.get("calibration_id", "")),
            exploration_action=str(raw.get("exploration_action", "squeeze")),
            split_tag=validate_split_tag(str(raw.get("split_tag", "train"))),
            raw_tactile_sha256=str(raw.get("raw_tactile_sha256", "")),
            qc_status=str(raw.get("qc_status", "")),
            data_ref=raw.get("data_ref"),
        )


def _fresh_negative_state() -> Dict[str, Any]:
    return {
        "schema": NEGATIVE_COLLECTION_SCHEMA,
        "seq": 0,
        "counts_by_label": {},
        "recordings": [],
        "updated_at_utc": "",
    }


class NegativeCollectionSession:
    """Durable, isolated negative-class collection store (never touches bread sessions/counts)."""

    STATE_FILENAME = "negative_collection_state.json"
    JOURNAL_FILENAME = "negative_collection_events.jsonl"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        session_id: str = "",
        operator_id: str = "",
        glove_id: str = "",
        calibration_id: str = "",
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root_dir / self.STATE_FILENAME
        self.journal_path = self.root_dir / self.JOURNAL_FILENAME
        self.session_id = str(session_id or f"neg_sess_{self.root_dir.name}")
        self.operator_id = str(operator_id or "op_unknown")
        self.glove_id = str(glove_id or "glove_unknown")
        self.calibration_id = str(calibration_id or "cal_v1")
        self._clock = clock or _utc_now
        self._state: Dict[str, Any] = _fresh_negative_state()
        self._load()

    def _load(self) -> None:
        st = _fresh_negative_state()
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and raw.get("schema") == NEGATIVE_COLLECTION_SCHEMA:
                    st = dict(raw)
            except (OSError, json.JSONDecodeError):
                st = _fresh_negative_state()
        self._state = st
        replayed = 0
        for ev in self._iter_journal():
            if int(ev.get("seq", 0)) > int(self._state.get("seq", 0)):
                self._apply(ev)
                replayed += 1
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
                    continue
                if isinstance(ev, Mapping) and ev.get("schema") == NEGATIVE_EVENT_SCHEMA:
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

    def _apply(self, event: Mapping[str, Any]) -> None:
        rec = dict(event["payload"]["recording"])
        lbl = validate_negative_label(rec["negative_label"])
        counts = self._state.setdefault("counts_by_label", {})
        counts[lbl] = int(counts.get(lbl, 0)) + 1
        self._state.setdefault("recordings", []).append(rec)
        self._state["seq"] = int(event["seq"])

    def record_negative(
        self,
        negative_label: str,
        *,
        episode_id: Optional[str] = None,
        physical_specimen_id: Optional[str] = None,
        operator_id: Optional[str] = None,
        session_id: Optional[str] = None,
        glove_id: Optional[str] = None,
        calibration_id: Optional[str] = None,
        exploration_action: Optional[str] = None,
        split_tag: str = "train",
        raw_tactile_sha256: str = "",
        qc_status: str = "",
        data_ref: Optional[str] = None,
    ) -> NegativeRecording:
        """Record one isolated negative-class episode; refuses any bread ``physical_specimen_id``."""
        if physical_specimen_id is not None and str(physical_specimen_id).strip():
            # Hard invariant: negative recordings NEVER carry a bread physical_specimen_id
            raise NegativeCollectionError(
                f"Cannot assign physical_specimen_id={physical_specimen_id!r} to negative recording "
                f"{negative_label!r}; negative controls use their own NEG-* namespace."
            )
        canon_lbl = validate_negative_label(negative_label)
        surface = canon_lbl[len(NEGATIVE_LABEL_PREFIX) :]
        eff_sess = str(session_id or self.session_id)
        eff_op = str(operator_id or self.operator_id)
        eff_glove = str(glove_id or self.glove_id)
        eff_cal = str(calibration_id or self.calibration_id)
        eff_act = validate_exploration_action(exploration_action)
        eff_split = validate_split_tag(split_tag)

        now = self._clock()
        seq = int(self._state.get("seq", 0)) + 1
        neg_id = format_negative_recording_id(canon_lbl, eff_sess, seq)
        ep_id = str(episode_id or f"neg_{now.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}")

        rec = NegativeRecording(
            negative_recording_id=neg_id,
            episode_id=ep_id,
            negative_label=canon_lbl,
            surface=surface,
            seq=seq,
            captured_at=_iso(now),
            session_id=eff_sess,
            operator_id=eff_op,
            glove_id=eff_glove,
            calibration_id=eff_cal,
            exploration_action=eff_act,
            split_tag=eff_split,
            raw_tactile_sha256=str(raw_tactile_sha256 or ""),
            qc_status=str(qc_status or ""),
            data_ref=data_ref,
        )
        event = {
            "schema": NEGATIVE_EVENT_SCHEMA,
            "seq": seq,
            "type": "negative_recorded",
            "at_utc": rec.captured_at,
            "payload": {"recording": rec.to_dict()},
        }
        self._append_journal(event)
        self._apply(event)
        self._write_snapshot()
        return rec

    def record_negative_episode(
        self,
        negative_label: str,
        *,
        timestamps_s: Sequence[float],
        finger_names: Sequence[str],
        raw_taxels_seq: Sequence[Sequence[Sequence[Tuple[int, int, int]]]],
        raw_wrench_seq: Sequence[Sequence[Tuple[float, float, float]]],
        metrics_seq: Optional[Sequence[Sequence[Tuple[float, float, float]]]] = None,
        physical_specimen_id: Optional[str] = None,
        operator_id: Optional[str] = None,
        session_id: Optional[str] = None,
        glove_id: Optional[str] = None,
        calibration_id: Optional[str] = None,
        exploration_action: Optional[str] = None,
        split_tag: str = "train",
        qc_status: str = "GOLD",
    ) -> NegativeRecording:
        """Persist raw 91 Hz tactile arrays under the ``NEG-`` ID (separate from bread files) and journal it."""
        if physical_specimen_id is not None and str(physical_specimen_id).strip():
            raise NegativeCollectionError(
                f"Cannot assign physical_specimen_id={physical_specimen_id!r} to negative recording "
                f"{negative_label!r}; negative controls use their own NEG-* namespace."
            )
        t_len = len(timestamps_s)
        names = [str(n) for n in finger_names]
        n_f = len(names)
        if t_len == 0 or n_f == 0:
            raise NegativeCollectionError("Cannot save an empty negative tactile episode.")

        canon_lbl = validate_negative_label(negative_label)
        eff_sess = str(session_id or self.session_id)
        seq = int(self._state.get("seq", 0)) + 1
        neg_id = format_negative_recording_id(canon_lbl, eff_sess, seq)

        ts_arr = np.asarray(timestamps_s, dtype=np.float64)
        ts_rel = ts_arr - ts_arr[0]
        n_tax = max(
            (len(row[fi]) for row in raw_taxels_seq for fi in range(min(n_f, len(row)))),
            default=85,
        ) or 85
        tax_arr = np.zeros((t_len, n_f, n_tax, 3), dtype=np.int16)
        for ti in range(t_len):
            row = raw_taxels_seq[ti]
            for fi in range(min(n_f, len(row))):
                pts = row[fi]
                m = min(n_tax, len(pts))
                if m > 0:
                    tax_arr[ti, fi, :m, :] = np.asarray(pts[:m], dtype=np.int16)
        wr_arr = np.asarray(raw_wrench_seq, dtype=np.float32)
        if metrics_seq is not None and len(metrics_seq) == t_len:
            met_arr = np.asarray(metrics_seq, dtype=np.float32)
        else:
            met_arr = np.zeros((t_len, n_f, 3), dtype=np.float32)

        raw_sha = compute_raw_tactile_sha256(tax_arr, wr_arr)
        episodes_dir = self.root_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)
        npz_path = episodes_dir / f"{neg_id}.npz"
        meta_path = episodes_dir / f"{neg_id}_meta.json"
        _atomic_savez_compressed(
            npz_path,
            timestamps_s=ts_rel,
            tactile_taxels=tax_arr,
            resultant_wrench=wr_arr,
            contact_metrics=met_arr,
        )

        rec = self.record_negative(
            canon_lbl,
            episode_id=neg_id,
            operator_id=operator_id,
            session_id=eff_sess,
            glove_id=glove_id,
            calibration_id=calibration_id,
            exploration_action=exploration_action,
            split_tag=split_tag,
            raw_tactile_sha256=raw_sha,
            qc_status=qc_status,
            data_ref=str(npz_path),
        )
        dur_s = float(ts_rel[-1]) if t_len >= 2 else 0.0
        hz = float((t_len - 1) / dur_s) if dur_s > 1e-4 else 0.0
        meta_payload = {
            **rec.to_dict(),
            "finger_names": names,
            "n_taxels_per_finger": int(n_tax),
            "n_frames": int(t_len),
            "duration_s": round(dur_s, 4),
            "sample_rate_hz": round(hz, 2),
            "npz_file": f"episodes/{neg_id}.npz",
            "meta_file": f"episodes/{neg_id}_meta.json",
            "source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
            "original_source_provenance": SourceProvenance.ORIGINAL_PHYSICAL.value,
            "raw_tactile_sha256": raw_sha,
            "content_sha256": raw_sha,
        }
        _atomic_write_text(meta_path, json.dumps(meta_payload, indent=2, default=str))
        return rec

    @property
    def total_recordings(self) -> int:
        return len(self._state.get("recordings", []))

    def counts_by_label(self) -> Dict[str, int]:
        return dict(self._state.get("counts_by_label", {}))

    def recordings(self) -> List[NegativeRecording]:
        return [NegativeRecording.from_dict(r) for r in self._state.get("recordings", [])]


__all__ = [
    "KNOWN_NEGATIVE_LABELS",
    "NEGATIVE_COLLECTION_SCHEMA",
    "NEGATIVE_EVENT_SCHEMA",
    "NEGATIVE_LABEL_PREFIX",
    "NEGATIVE_RECORDING_PREFIX",
    "NegativeCollectionError",
    "NegativeCollectionSession",
    "NegativeRecording",
    "assert_not_bread_specimen_id",
    "format_negative_recording_id",
    "is_negative_label",
    "is_negative_recording_id",
    "looks_like_bread_specimen_id",
    "validate_negative_label",
]
