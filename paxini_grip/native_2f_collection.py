"""Native Two-Finger (Index-Tip + Middle-Tip) Collection Runner for YC (Section 7).

Builds directly on the existing four-model comparison & Worker Mode code paths:
  * Hardware owner lock: ``check_hardware_contention`` + ``HardwareOwnerLock``
    (``~/.paxini-hw/owner.lock``, atomic ``O_CREAT | O_EXCL``, never kills processes).
  * GEN4 live stream: ``_open_boards`` -> ``stream_auto_push_resilient``.
  * Contact detection: ``paxini_grip.voxel_map.is_fingertip_contact`` + ``AutoTareTracker``.
  * Worker-parity capture window: ``LivePinchCaptureBuffer`` (contact + 0.15 s release tail,
    RAW untared int16 taxels + RAW untared float32 wrench + tared contact metrics).

Key Safety & Scientific Invariants:
  1. **Collection Only — Zero Model Inference**: Never loads or runs any ML model,
     never displays model predictions, and NEVER uses predictions as labels.
  2. **Active Explicit Operator Ground Truth & Specimen Consistency**:
     - Requires YC to actively type a bread digit (1-6), exact class, or validated
       ``n:<category>`` from ``NEGATIVE_CATEGORIES`` for every pinch (never accepts
       ``'ok'`` as the class label; records ``label_entry_mode``).
     - Refuses to save if ``label``, ``ground_truth_kind``, ``negative_category``,
       ``batch_id``, or ``bakery`` conflicts with the specimen's planned target or
       earlier non-voided pinches.
     - Displays a summary and requires explicit final confirmation before writing.
     - Supports append-only ``void`` / ``relabel`` audit actions without ever deleting
       raw ``.npz`` files.
  3. **Strict Replay vs Live Provenance Separation**:
     - Replay saves are tagged ``source_mode="replay"``, ``view_type="replay_derived_2f"``,
       ``is_derived_view=True``, ``is_real_native_2f=False`` in ``.npz``, ``_meta.json``,
       and manifest index entries.
     - ``--replay`` requires an explicit ``--out-dir`` (refuses the default live root
       ``data/native_2f_collection``), refuses to write into a live directory, and live
       runs refuse to write into a replay directory.
     - Fail-closed ``untouched_final_holdout`` guard resolved against repo root.
  4. **Strict By-Name Sensor Keying**: Always keys raw taxels, wrench, and metrics by
     explicit sensor name (``Index-Tip``, ``Middle-Tip``) — never assumes array index.
  5. **Deterministic, Interleaved, Resumable Plan** with SHA-256 checksums per file and
     strict ``collection/`` vs ``eval/`` separation.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .blind_classifier import extract_episode_tensors
from .challenge_runner import evaluate_bag_entry_guard
from .episode_qc import compute_raw_tactile_sha256
from .four_model_compare import (
    DEFAULT_HW_OWNER_LOCK_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    EXPECTED_SPLIT_SHA256,
    HardwareContentionError,
    HardwareOwnerLock,
    HoldoutGuardError,
    LivePinchCaptureBuffer,
    NOT_BREAD_LABEL,
    _atomic_write_json,
    _compute_sensor_health_from_arrays,
    check_hardware_contention,
    load_holdout_sha_guard_set,
)
from .rerun_ui import (
    compute_contact_metrics,
    compute_dome_normals,
    resolve_surface_coords,
)
from .shortcut_defences import resolve_index_middle_strict
from .tactile_mapper import _open_boards
from .voxel_map import AutoTareTracker, is_fingertip_contact

# ---------------------------------------------------------------------------
# Constants & Canonical Vocabularies
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

NATIVE_2F_TAG = "native_2f"
REPLAY_DERIVED_2F_TAG = "replay_native_2f_sim"
SOURCE_MODE_LIVE = "live_hardware"
SOURCE_MODE_REPLAY = "replay"
VALID_SOURCE_MODES: Tuple[str, str] = (SOURCE_MODE_LIVE, SOURCE_MODE_REPLAY)

VIEW_TYPE_NATIVE_2F = "native_2f"
VIEW_TYPE_REPLAY_DERIVED_2F = "replay_derived_2f"

NATIVE_2F_LOCK_OWNER_TAG = "paxini-grip-collect-native-2f"
NATIVE_2F_PLAN_SCHEMA = "paxini_native_2f_collection_plan_v1"
NATIVE_2F_MANIFEST_SCHEMA = "paxini_native_2f_split_manifest_v1"
NATIVE_2F_EPISODE_SCHEMA = "paxini_native_2f_episode_v1"

DEFAULT_NATIVE_2F_OUT_DIR = Path("data/native_2f_collection")
DEFAULT_MACBOOK_GLOVE_PORT = "/dev/cu.usbmodem8BC869775C301"
DEFAULT_OPERATOR = "YC"
DEFAULT_DEVICE_ID = "macbook_native_2f_im"

CANONICAL_2F_SENSOR_NAMES: Tuple[str, str] = ("Index-Tip", "Middle-Tip")

BREAD_CLASSES: Tuple[str, ...] = (
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
)

BREAD_CLASS_SHORT_CODES: Dict[str, str] = {
    "soft_bun|verified_fresh": "BUN-FR",
    "soft_bun|verified_stale": "BUN-ST",
    "croissant|verified_fresh": "CROIS-FR",
    "croissant|verified_stale": "CROIS-ST",
    "white_sandwich_bread|verified_fresh": "WSB-FR",
    "white_sandwich_bread|verified_stale": "WSB-ST",
}

BREAD_CLASS_KEY_MAP: Dict[str, str] = {
    "1": "soft_bun|verified_fresh",
    "2": "soft_bun|verified_stale",
    "3": "croissant|verified_fresh",
    "4": "croissant|verified_stale",
    "5": "white_sandwich_bread|verified_fresh",
    "6": "white_sandwich_bread|verified_stale",
}

NEGATIVE_CATEGORIES: Tuple[str, ...] = (
    "empty_pinch",
    "table",
    "sponge",
    "towel",
    "tissue",
    "plastic_bottle",
    "metal_spoon",
    "rubber_silicone",
    "foam",
    "empty_paper_bag",
    "mouse_pad",
)
NEGATIVE_CATEGORY_SET: Set[str] = set(NEGATIVE_CATEGORIES)

GRIP_CHOICES: Dict[str, str] = {
    "1": "index_middle_pinch",
    "2": "thumb_opposed_index_middle_pinch",
    "3": "flat_press_2f",
    "4": "other",
}

SPLIT_ROLE_COLLECTION = "collection"
SPLIT_ROLE_EVAL = "eval"
VALID_SPLIT_ROLES: Tuple[str, str] = (SPLIT_ROLE_COLLECTION, SPLIT_ROLE_EVAL)

DEFAULT_COLLECTION_SPECIMENS_PER_CLASS = 8
DEFAULT_EVAL_SPECIMENS_PER_CLASS = 2
MAX_PINCHES_PER_SPECIMEN = 3
DEFAULT_NEGATIVE_PINCHES_PER_OBJECT = 2
DEFAULT_NEGATIVE_COLLECTION_OBJECTS_PER_CAT: Dict[str, int] = {
    # 3 objects for first 3 categories + 2 objects for remaining 8 = 25 physical objects x 2 pinches = 50 negative controls
    "empty_pinch": 3,
    "table": 3,
    "sponge": 3,
    "towel": 2,
    "tissue": 2,
    "plastic_bottle": 2,
    "metal_spoon": 2,
    "rubber_silicone": 2,
    "foam": 2,
    "empty_paper_bag": 2,
    "mouse_pad": 2,
}
DEFAULT_NEGATIVE_EVAL_OBJECTS_PER_CAT: Dict[str, int] = {cat: 1 for cat in NEGATIVE_CATEGORIES}

FORBIDDEN_LABEL_SOURCES: Set[str] = {
    "model_prediction",
    "inferred",
    "auto_predicted",
    "classifier",
    "tacnet",
    "pseudo_label",
}

LABEL_SOURCE_EXPLICIT_OPERATOR = "operator_explicit_ground_truth"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GroundTruthRequiredError(ValueError):
    """Raised when attempting to save a recording without complete explicit operator ground truth."""


class SpecimenConsistencyError(ValueError):
    """Raised when label/kind/category/batch/bakery conflicts with a specimen's planned target or earlier pinches."""


class MaxPinchesExceededError(ValueError):
    """Raised when attempting to save more than ``max_pinches_per_specimen`` accepted pinches for one specimen."""


class SplitSeparationError(ValueError):
    """Raised when a physical specimen or recording violates collection vs eval directory separation."""


class ReplayDirectoryError(ValueError):
    """Raised when replay writes target the default/live directory or live writes target a replay directory."""


class SensorKeyingError(ValueError):
    """Raised when sensor names are missing, duplicated, or incompatible with strict by-name keying."""


# ---------------------------------------------------------------------------
# Helpers: Hashing, Path Resolution, Strict By-Name Sensor Keying
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-|]+", "_", str(value or "").strip())
    return cleaned.strip("_")


def resolve_split_manifest_path(split_manifest_path: Optional[Path]) -> Path:
    """Resolve ``split_manifest_path`` against CWD or ``REPO_ROOT``, failing closed if absent."""
    if split_manifest_path is None:
        raise HoldoutGuardError(
            "Fail-closed holdout guard: split_manifest_path is required for replay and cannot be None."
        )
    p = Path(split_manifest_path)
    if p.exists():
        return p.resolve()
    if not p.is_absolute():
        repo_candidate = (REPO_ROOT / p).resolve()
        if repo_candidate.exists():
            return repo_candidate
    raise HoldoutGuardError(
        f"Fail-closed holdout guard: split manifest not found at {p} "
        f"(also checked {REPO_ROOT / p}). Refusing to replay without holdout SHA verification."
    )


def _is_default_live_out_dir(out_dir: Path) -> bool:
    """Return True if ``out_dir`` points to the default live collection directory."""
    cand = Path(out_dir).expanduser().resolve()
    cwd_default = DEFAULT_NATIVE_2F_OUT_DIR.resolve()
    repo_default = (REPO_ROOT / DEFAULT_NATIVE_2F_OUT_DIR).resolve()
    return cand == cwd_default or cand == repo_default


def canonical_sensor_order(
    sensor_names: Sequence[str],
    *,
    require_index_middle: bool = True,
    ctx: str = "",
) -> Tuple[List[int], List[str]]:
    """Resolve deterministic canonical sensor order strictly by sensor NAME (never array position)."""
    raw_names = [str(n).strip() for n in sensor_names]
    if not raw_names:
        raise SensorKeyingError(f"Empty sensor_names ({ctx})")
    if any(not n for n in raw_names):
        raise SensorKeyingError(f"Blank sensor name in {raw_names!r} ({ctx})")
    if len(set(raw_names)) != len(raw_names):
        raise SensorKeyingError(f"Duplicate sensor names in {raw_names!r} ({ctx})")

    name_to_idx = {name: i for i, name in enumerate(raw_names)}
    ordered_names: List[str] = []

    if require_index_middle:
        try:
            resolve_index_middle_strict(raw_names, len(raw_names), ctx=ctx)
        except ValueError as exc:
            raise SensorKeyingError(str(exc)) from exc
        ordered_names.extend(["Index-Tip", "Middle-Tip"])
        remaining = sorted(n for n in raw_names if n not in ("Index-Tip", "Middle-Tip"))
        ordered_names.extend(remaining)
    else:
        for preferred in CANONICAL_2F_SENSOR_NAMES:
            if preferred in name_to_idx:
                ordered_names.append(preferred)
        ordered_names.extend(sorted(n for n in raw_names if n not in ordered_names))

    indices = [name_to_idx[n] for n in ordered_names]
    return indices, ordered_names


def key_recording_arrays_by_sensor_name(
    timestamps_s: np.ndarray,
    tactile_taxels: np.ndarray,
    resultant_wrench: np.ndarray,
    finger_names: Sequence[str],
    contact_metrics: Optional[np.ndarray] = None,
    *,
    select_names: Optional[Sequence[str]] = None,
    require_index_middle: bool = True,
    ctx: str = "",
) -> Dict[str, Any]:
    """Re-index raw tactile arrays strictly by sensor name and build per-sensor keyed mapping."""
    ts = np.asarray(timestamps_s, dtype=np.float64)
    tax = np.asarray(tactile_taxels)
    wr = np.asarray(resultant_wrench)
    met = np.asarray(contact_metrics) if contact_metrics is not None else None

    if tax.ndim != 4:
        raise SensorKeyingError(f"Expected tactile_taxels 4D (T, F, 85, 3), got {tax.shape} ({ctx})")
    if wr.ndim != 3:
        raise SensorKeyingError(f"Expected resultant_wrench 3D (T, F, 3), got {wr.shape} ({ctx})")
    n_f = int(tax.shape[1])
    if int(wr.shape[1]) != n_f:
        raise SensorKeyingError(f"Finger count mismatch taxels={n_f} vs wrench={wr.shape[1]} ({ctx})")
    if len(finger_names) != n_f:
        raise SensorKeyingError(
            f"finger_names length ({len(finger_names)}) != array finger axis ({n_f}) ({ctx})"
        )
    if met is not None and (met.ndim != 3 or int(met.shape[1]) != n_f):
        raise SensorKeyingError(f"contact_metrics shape {met.shape} incompatible with n_f={n_f} ({ctx})")

    raw_order = [str(n).strip() for n in finger_names]
    if select_names is not None:
        wanted = [str(n).strip() for n in select_names]
        if len(set(raw_order)) != len(raw_order):
            raise SensorKeyingError(f"Duplicate sensor names in {raw_order!r} ({ctx})")
        name_to_idx = {name: i for i, name in enumerate(raw_order)}
        missing = [w for w in wanted if w not in name_to_idx]
        if missing:
            raise SensorKeyingError(f"Missing required sensor(s) {missing!r} in {raw_order!r} ({ctx})")
        sub_idxs = [name_to_idx[w] for w in wanted]
        sub_names = list(wanted)
        ord_sub_idxs, ordered_names = canonical_sensor_order(
            sub_names, require_index_middle=require_index_middle, ctx=ctx
        )
        indices = [sub_idxs[i] for i in ord_sub_idxs]
    else:
        indices, ordered_names = canonical_sensor_order(
            raw_order, require_index_middle=require_index_middle, ctx=ctx
        )

    canon_tax = np.array(tax[:, indices], copy=True)
    canon_wr = np.array(wr[:, indices], copy=True)
    canon_met = np.array(met[:, indices], copy=True) if met is not None else None

    by_sensor: Dict[str, Dict[str, Any]] = {}
    for pos, name in enumerate(ordered_names):
        entry: Dict[str, Any] = {
            "taxels": np.array(canon_tax[:, pos], copy=True),
            "wrench": np.array(canon_wr[:, pos], copy=True),
        }
        if canon_met is not None:
            entry["metrics"] = np.array(canon_met[:, pos], copy=True)
        by_sensor[name] = entry

    return {
        "timestamps_s": np.array(ts, dtype=np.float64, copy=True),
        "sensor_names": list(ordered_names),
        "raw_hardware_sensor_order": raw_order,
        "tactile_taxels": canon_tax,
        "resultant_wrench": canon_wr,
        "contact_metrics": canon_met,
        "by_sensor_name": by_sensor,
    }


# ---------------------------------------------------------------------------
# Deterministic Interleaved Collection Plan (Collection + Separate Eval)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedSpecimen:
    """One physical specimen in the native 2F collection or eval plan."""

    specimen_id: str
    split_role: str  # "collection" | "eval"
    ground_truth_kind: str  # "bread_6class" | "negative_control"
    target_label: str  # bread class OR "NOT_BREAD"
    negative_category: Optional[str]  # None for bread, category slug for negative control
    target_pinches: int
    max_pinches: int = MAX_PINCHES_PER_SPECIMEN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "specimen_id": self.specimen_id,
            "split_role": self.split_role,
            "ground_truth_kind": self.ground_truth_kind,
            "target_label": self.target_label,
            "negative_category": self.negative_category,
            "target_pinches": int(self.target_pinches),
            "max_pinches": int(self.max_pinches),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlannedSpecimen":
        return cls(
            specimen_id=str(data["specimen_id"]),
            split_role=str(data["split_role"]),
            ground_truth_kind=str(data["ground_truth_kind"]),
            target_label=str(data["target_label"]),
            negative_category=(str(data["negative_category"]) if data.get("negative_category") else None),
            target_pinches=int(data["target_pinches"]),
            max_pinches=int(data.get("max_pinches", MAX_PINCHES_PER_SPECIMEN)),
        )


@dataclass(frozen=True)
class PlannedPinchSlot:
    """One scheduled pinch in the deterministic interleaved presentation order."""

    slot_index: int
    specimen_id: str
    split_role: str
    ground_truth_kind: str
    target_label: str
    negative_category: Optional[str]
    pinch_index: int
    target_pinches: int
    max_pinches: int = MAX_PINCHES_PER_SPECIMEN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_index": int(self.slot_index),
            "specimen_id": self.specimen_id,
            "split_role": self.split_role,
            "ground_truth_kind": self.ground_truth_kind,
            "target_label": self.target_label,
            "negative_category": self.negative_category,
            "pinch_index": int(self.pinch_index),
            "target_pinches": int(self.target_pinches),
            "max_pinches": int(self.max_pinches),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlannedPinchSlot":
        return cls(
            slot_index=int(data["slot_index"]),
            specimen_id=str(data["specimen_id"]),
            split_role=str(data["split_role"]),
            ground_truth_kind=str(data["ground_truth_kind"]),
            target_label=str(data["target_label"]),
            negative_category=(str(data["negative_category"]) if data.get("negative_category") else None),
            pinch_index=int(data["pinch_index"]),
            target_pinches=int(data["target_pinches"]),
            max_pinches=int(data.get("max_pinches", MAX_PINCHES_PER_SPECIMEN)),
        )


def _interleave_specimens_and_expand_slots(
    bread_by_class: Dict[str, List[PlannedSpecimen]],
    negatives: List[PlannedSpecimen],
    *,
    seed: int,
) -> List[PlannedPinchSlot]:
    """Deterministically rotate class presentation order and interleave negative controls."""
    rng = random.Random(int(seed))
    class_keys = list(bread_by_class.keys())
    max_rounds = max((len(v) for v in bread_by_class.values()), default=0)

    bread_sequence: List[PlannedSpecimen] = []
    prev_class: Optional[str] = None
    for rnd in range(max_rounds):
        round_classes = [c for c in class_keys if rnd < len(bread_by_class[c])]
        rng.shuffle(round_classes)
        if prev_class is not None and len(round_classes) > 1 and round_classes[0] == prev_class:
            round_classes[0], round_classes[1] = round_classes[1], round_classes[0]
        for c in round_classes:
            bread_sequence.append(bread_by_class[c][rnd])
            prev_class = c

    neg_pool = list(negatives)
    rng.shuffle(neg_pool)
    neg_ordered: List[PlannedSpecimen] = []
    while neg_pool:
        last_cat = neg_ordered[-1].negative_category if neg_ordered else None
        picked_idx = 0
        for i, item in enumerate(neg_pool):
            if item.negative_category != last_cat:
                picked_idx = i
                break
        neg_ordered.append(neg_pool.pop(picked_idx))

    combined_specimens: List[PlannedSpecimen] = []
    n_bread = len(bread_sequence)
    n_neg = len(neg_ordered)
    if n_neg == 0:
        combined_specimens = bread_sequence
    elif n_bread == 0:
        combined_specimens = neg_ordered
    else:
        neg_idx = 0
        for b_idx, b_spec in enumerate(bread_sequence):
            combined_specimens.append(b_spec)
            desired_neg_so_far = int(round((b_idx + 1) * n_neg / float(n_bread)))
            while neg_idx < desired_neg_so_far and neg_idx < n_neg:
                combined_specimens.append(neg_ordered[neg_idx])
                neg_idx += 1
        while neg_idx < n_neg:
            combined_specimens.append(neg_ordered[neg_idx])
            neg_idx += 1

    slots: List[PlannedPinchSlot] = []
    slot_i = 0
    for spec in combined_specimens:
        for pinch_i in range(1, spec.target_pinches + 1):
            slot_i += 1
            slots.append(
                PlannedPinchSlot(
                    slot_index=slot_i,
                    specimen_id=spec.specimen_id,
                    split_role=spec.split_role,
                    ground_truth_kind=spec.ground_truth_kind,
                    target_label=spec.target_label,
                    negative_category=spec.negative_category,
                    pinch_index=pinch_i,
                    target_pinches=spec.target_pinches,
                    max_pinches=spec.max_pinches,
                )
            )
    return slots


def build_native_2f_collection_plan(
    *,
    seed: int = 42,
    collection_specimens_per_class: int = DEFAULT_COLLECTION_SPECIMENS_PER_CLASS,
    eval_specimens_per_class: int = DEFAULT_EVAL_SPECIMENS_PER_CLASS,
    max_pinches_per_specimen: int = MAX_PINCHES_PER_SPECIMEN,
    negative_pinches_per_object: int = DEFAULT_NEGATIVE_PINCHES_PER_OBJECT,
    negative_collection_objects_per_cat: Optional[Mapping[str, int]] = None,
    negative_eval_objects_per_cat: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Build a deterministic, interleaved collection + separate eval plan for YC's native 2F device."""
    if max_pinches_per_specimen < 1 or max_pinches_per_specimen > MAX_PINCHES_PER_SPECIMEN:
        raise ValueError(
            f"max_pinches_per_specimen must be in 1..{MAX_PINCHES_PER_SPECIMEN}, got {max_pinches_per_specimen}"
        )
    if negative_pinches_per_object < 1 or negative_pinches_per_object > max_pinches_per_specimen:
        raise ValueError(
            f"negative_pinches_per_object ({negative_pinches_per_object}) must be in 1..{max_pinches_per_specimen}"
        )

    neg_col_counts = dict(
        negative_collection_objects_per_cat
        if negative_collection_objects_per_cat is not None
        else DEFAULT_NEGATIVE_COLLECTION_OBJECTS_PER_CAT
    )
    neg_eval_counts = dict(
        negative_eval_objects_per_cat
        if negative_eval_objects_per_cat is not None
        else DEFAULT_NEGATIVE_EVAL_OBJECTS_PER_CAT
    )

    col_bread_by_cls: Dict[str, List[PlannedSpecimen]] = {}
    eval_bread_by_cls: Dict[str, List[PlannedSpecimen]] = {}

    for cls in BREAD_CLASSES:
        short = BREAD_CLASS_SHORT_CODES[cls]
        col_bread_by_cls[cls] = [
            PlannedSpecimen(
                specimen_id=f"N2F-COL-{short}-S{idx:02d}",
                split_role=SPLIT_ROLE_COLLECTION,
                ground_truth_kind="bread_6class",
                target_label=cls,
                negative_category=None,
                target_pinches=max_pinches_per_specimen,
                max_pinches=max_pinches_per_specimen,
            )
            for idx in range(1, int(collection_specimens_per_class) + 1)
        ]
        eval_bread_by_cls[cls] = [
            PlannedSpecimen(
                specimen_id=f"N2F-EVAL-{short}-S{idx:02d}",
                split_role=SPLIT_ROLE_EVAL,
                ground_truth_kind="bread_6class",
                target_label=cls,
                negative_category=None,
                target_pinches=max_pinches_per_specimen,
                max_pinches=max_pinches_per_specimen,
            )
            for idx in range(1, int(eval_specimens_per_class) + 1)
        ]

    col_negatives: List[PlannedSpecimen] = []
    for cat, count in neg_col_counts.items():
        if cat not in NEGATIVE_CATEGORY_SET:
            raise ValueError(f"Unknown negative category {cat!r}; expected one of {list(NEGATIVE_CATEGORIES)}")
        cat_slug = _slugify(cat).upper()
        for idx in range(1, int(count) + 1):
            col_negatives.append(
                PlannedSpecimen(
                    specimen_id=f"N2F-COL-NEG-{cat_slug}-OBJ{idx:02d}",
                    split_role=SPLIT_ROLE_COLLECTION,
                    ground_truth_kind="negative_control",
                    target_label=NOT_BREAD_LABEL,
                    negative_category=str(cat),
                    target_pinches=int(negative_pinches_per_object),
                    max_pinches=max_pinches_per_specimen,
                )
            )

    eval_negatives: List[PlannedSpecimen] = []
    for cat, count in neg_eval_counts.items():
        if cat not in NEGATIVE_CATEGORY_SET:
            raise ValueError(f"Unknown negative category {cat!r}; expected one of {list(NEGATIVE_CATEGORIES)}")
        cat_slug = _slugify(cat).upper()
        for idx in range(1, int(count) + 1):
            eval_negatives.append(
                PlannedSpecimen(
                    specimen_id=f"N2F-EVAL-NEG-{cat_slug}-OBJ{idx:02d}",
                    split_role=SPLIT_ROLE_EVAL,
                    ground_truth_kind="negative_control",
                    target_label=NOT_BREAD_LABEL,
                    negative_category=str(cat),
                    target_pinches=int(negative_pinches_per_object),
                    max_pinches=max_pinches_per_specimen,
                )
            )

    col_slots = _interleave_specimens_and_expand_slots(col_bread_by_cls, col_negatives, seed=seed)
    eval_slots = _interleave_specimens_and_expand_slots(eval_bread_by_cls, eval_negatives, seed=seed + 1009)

    col_specimens = [s for v in col_bread_by_cls.values() for s in v] + col_negatives
    eval_specimens = [s for v in eval_bread_by_cls.values() for s in v] + eval_negatives

    col_ids = {s.specimen_id for s in col_specimens}
    eval_ids = {s.specimen_id for s in eval_specimens}
    overlap = col_ids & eval_ids
    if overlap:
        raise SplitSeparationError(f"Plan overlap between collection and eval specimens: {sorted(overlap)}")

    return {
        "schema": NATIVE_2F_PLAN_SCHEMA,
        "seed": int(seed),
        "collection_tag": NATIVE_2F_TAG,
        "collection_specimens_per_class": int(collection_specimens_per_class),
        "eval_specimens_per_class": int(eval_specimens_per_class),
        "max_pinches_per_specimen": int(max_pinches_per_specimen),
        "negative_pinches_per_object": int(negative_pinches_per_object),
        "bread_classes": list(BREAD_CLASSES),
        "negative_categories": list(NEGATIVE_CATEGORIES),
        "summary": {
            "collection_bread_specimens": sum(len(v) for v in col_bread_by_cls.values()),
            "collection_bread_target_pinches": sum(s.target_pinches for v in col_bread_by_cls.values() for s in v),
            "collection_negative_objects": len(col_negatives),
            "collection_negative_target_pinches": sum(s.target_pinches for s in col_negatives),
            "collection_total_target_pinches": len(col_slots),
            "eval_bread_specimens": sum(len(v) for v in eval_bread_by_cls.values()),
            "eval_bread_target_pinches": sum(s.target_pinches for v in eval_bread_by_cls.values() for s in v),
            "eval_negative_objects": len(eval_negatives),
            "eval_negative_target_pinches": sum(s.target_pinches for s in eval_negatives),
            "eval_total_target_pinches": len(eval_slots),
        },
        "specimens": {
            SPLIT_ROLE_COLLECTION: [s.to_dict() for s in col_specimens],
            SPLIT_ROLE_EVAL: [s.to_dict() for s in eval_specimens],
        },
        "schedule": {
            SPLIT_ROLE_COLLECTION: [sl.to_dict() for sl in col_slots],
            SPLIT_ROLE_EVAL: [sl.to_dict() for sl in eval_slots],
        },
    }


# ---------------------------------------------------------------------------
# Explicit Operator Ground Truth Contract (No Model Predictions Allowed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExplicitGroundTruth:
    """Explicit operator-entered ground truth required before any native 2F recording can be saved."""

    ground_truth_kind: str  # "bread_6class" | "negative_control"
    label: str  # one of BREAD_CLASSES or "NOT_BREAD"
    negative_category: Optional[str]  # validated against NEGATIVE_CATEGORIES when negative_control
    physical_specimen_id: str
    batch_id: str
    bakery: str
    grip: str
    split_role: str  # "collection" | "eval"
    operator: str = DEFAULT_OPERATOR
    label_source: str = LABEL_SOURCE_EXPLICIT_OPERATOR
    label_entry_mode: str = "explicit_programmatic"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ground_truth_kind": self.ground_truth_kind,
            "label": self.label,
            "negative_category": self.negative_category,
            "physical_specimen_id": self.physical_specimen_id,
            "batch_id": self.batch_id,
            "bakery": self.bakery,
            "grip": self.grip,
            "split_role": self.split_role,
            "operator": self.operator,
            "label_source": self.label_source,
            "label_entry_mode": self.label_entry_mode,
            "notes": self.notes,
        }


def validate_explicit_ground_truth(gt: Optional[ExplicitGroundTruth]) -> ExplicitGroundTruth:
    """Strictly validate explicit operator ground truth; raise ``GroundTruthRequiredError`` if incomplete."""
    if gt is None:
        raise GroundTruthRequiredError(
            "Explicit operator ground truth is required before saving any native_2f recording."
        )
    src = str(gt.label_source or "").strip().lower()
    if (
        not src
        or src in FORBIDDEN_LABEL_SOURCES
        or any(tok in src for tok in ("predict", "pred", "model", "tacnet", "infer", "classifier", "pseudo"))
    ):
        raise GroundTruthRequiredError(
            f"Forbidden label_source={gt.label_source!r}: model predictions can NEVER be used as ground truth."
        )
    entry_mode = str(gt.label_entry_mode or "").strip().lower()
    if not entry_mode or entry_mode in ("ok", "ok_confirm", "auto", "default"):
        raise GroundTruthRequiredError(
            f"Invalid label_entry_mode={gt.label_entry_mode!r}: class/category must be actively entered."
        )
    if gt.split_role not in VALID_SPLIT_ROLES:
        raise GroundTruthRequiredError(
            f"Invalid split_role={gt.split_role!r}; expected one of {VALID_SPLIT_ROLES}."
        )
    if not str(gt.physical_specimen_id or "").strip():
        raise GroundTruthRequiredError("physical_specimen_id is required and cannot be blank.")
    if not str(gt.batch_id or "").strip():
        raise GroundTruthRequiredError("batch_id is required and cannot be blank.")
    if not str(gt.bakery or "").strip():
        raise GroundTruthRequiredError("bakery / provenance source is required and cannot be blank.")
    if not str(gt.grip or "").strip():
        raise GroundTruthRequiredError("grip descriptor is required and cannot be blank.")
    if not str(gt.operator or "").strip():
        raise GroundTruthRequiredError("operator identifier is required and cannot be blank.")

    lbl = str(gt.label or "").strip()
    if not lbl:
        raise GroundTruthRequiredError("Explicit ground-truth label is required and cannot be blank.")

    if gt.ground_truth_kind == "bread_6class":
        if lbl not in BREAD_CLASSES:
            raise GroundTruthRequiredError(
                f"Invalid bread class label {lbl!r}; expected one of {list(BREAD_CLASSES)}."
            )
        if gt.negative_category:
            raise GroundTruthRequiredError(
                f"Bread recording must not set negative_category ({gt.negative_category!r})."
            )
    elif gt.ground_truth_kind == "negative_control":
        if lbl != NOT_BREAD_LABEL:
            raise GroundTruthRequiredError(
                f"Negative control must use label={NOT_BREAD_LABEL!r}, got {lbl!r}."
            )
        neg_cat = str(gt.negative_category or "").strip().lower()
        if not neg_cat:
            raise GroundTruthRequiredError(
                "Negative control requires an explicit negative_category from NEGATIVE_CATEGORIES."
            )
        if neg_cat not in NEGATIVE_CATEGORY_SET:
            raise GroundTruthRequiredError(
                f"Invalid negative_category={gt.negative_category!r}; "
                f"expected one of {list(NEGATIVE_CATEGORIES)}."
            )
    else:
        raise GroundTruthRequiredError(
            f"Invalid ground_truth_kind={gt.ground_truth_kind!r}; expected 'bread_6class' or 'negative_control'."
        )
    return gt


# ---------------------------------------------------------------------------
# Resumable Atomic Store (Strict Collection vs Eval, Live vs Replay, Audit Log)
# ---------------------------------------------------------------------------


class Native2FCollectionStore:
    """Resumable, non-destructive storage for YC's native 2F collection & separate eval splits."""

    def __init__(
        self,
        out_dir: Path,
        *,
        operator: str = DEFAULT_OPERATOR,
        device_id: str = DEFAULT_DEVICE_ID,
        store_mode: str = SOURCE_MODE_LIVE,
        seed: int = 42,
        collection_specimens_per_class: int = DEFAULT_COLLECTION_SPECIMENS_PER_CLASS,
        eval_specimens_per_class: int = DEFAULT_EVAL_SPECIMENS_PER_CLASS,
        max_pinches_per_specimen: int = MAX_PINCHES_PER_SPECIMEN,
        negative_pinches_per_object: int = DEFAULT_NEGATIVE_PINCHES_PER_OBJECT,
    ):
        if store_mode not in VALID_SOURCE_MODES:
            raise ValueError(f"Invalid store_mode={store_mode!r}; expected {VALID_SOURCE_MODES}")

        self.out_dir = Path(out_dir)
        self.requested_store_mode = str(store_mode)
        self.plan_manifest_path = self.out_dir / "plan_manifest.json"
        self.split_dirs: Dict[str, Path] = {
            SPLIT_ROLE_COLLECTION: self.out_dir / SPLIT_ROLE_COLLECTION,
            SPLIT_ROLE_EVAL: self.out_dir / SPLIT_ROLE_EVAL,
        }
        self.episodes_dirs: Dict[str, Path] = {
            role: d / "episodes" for role, d in self.split_dirs.items()
        }
        self.split_manifest_paths: Dict[str, Path] = {
            role: d / "manifest.json" for role, d in self.split_dirs.items()
        }

        self.resume_warnings: List[str] = []
        self.resumed = False

        if self.plan_manifest_path.exists():
            self._load_existing()
            self._enforce_store_mode_compatible(self.requested_store_mode)
            self._check_resume_plan_args(
                seed=seed,
                collection_specimens_per_class=collection_specimens_per_class,
                eval_specimens_per_class=eval_specimens_per_class,
                max_pinches_per_specimen=max_pinches_per_specimen,
                negative_pinches_per_object=negative_pinches_per_object,
            )
            self.resumed = True
        else:
            for ep_dir in self.episodes_dirs.values():
                ep_dir.mkdir(parents=True, exist_ok=True)
            self.store_mode = str(store_mode)
            self.plan = build_native_2f_collection_plan(
                seed=seed,
                collection_specimens_per_class=collection_specimens_per_class,
                eval_specimens_per_class=eval_specimens_per_class,
                max_pinches_per_specimen=max_pinches_per_specimen,
                negative_pinches_per_object=negative_pinches_per_object,
            )
            self.operator = str(operator)
            self.device_id = str(device_id)
            self.max_pinches_per_specimen = int(max_pinches_per_specimen)
            self.created_utc = datetime.now(timezone.utc).isoformat()
            self.episodes_by_role: Dict[str, List[Dict[str, Any]]] = {
                SPLIT_ROLE_COLLECTION: [],
                SPLIT_ROLE_EVAL: [],
            }
            self.discarded_pinches: List[Dict[str, Any]] = []
            self.audit_log: List[Dict[str, Any]] = []
            self.files_sha256_by_role: Dict[str, Dict[str, str]] = {
                SPLIT_ROLE_COLLECTION: {},
                SPLIT_ROLE_EVAL: {},
            }
            self._rebuild_indices()
            self._persist_all_manifests()

    def _load_existing(self) -> None:
        raw_plan = json.loads(self.plan_manifest_path.read_text(encoding="utf-8"))
        self.plan = dict(raw_plan["plan"])
        self.store_mode = str(raw_plan.get("store_mode", SOURCE_MODE_LIVE))
        self.operator = str(raw_plan.get("operator", DEFAULT_OPERATOR))
        self.device_id = str(raw_plan.get("device_id", DEFAULT_DEVICE_ID))
        self.max_pinches_per_specimen = int(
            self.plan.get("max_pinches_per_specimen", MAX_PINCHES_PER_SPECIMEN)
        )
        self.created_utc = str(raw_plan.get("created_utc", datetime.now(timezone.utc).isoformat()))
        self.discarded_pinches = list(raw_plan.get("discarded_pinches", []))
        self.audit_log = list(raw_plan.get("audit_log", []))
        self.episodes_by_role = {SPLIT_ROLE_COLLECTION: [], SPLIT_ROLE_EVAL: []}
        self.files_sha256_by_role = {SPLIT_ROLE_COLLECTION: {}, SPLIT_ROLE_EVAL: {}}

        for role in VALID_SPLIT_ROLES:
            self.episodes_dirs[role].mkdir(parents=True, exist_ok=True)
            mpath = self.split_manifest_paths[role]
            if mpath.exists():
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                self.episodes_by_role[role] = list(mdata.get("episodes", []))
                self.files_sha256_by_role[role] = dict(mdata.get("files_sha256", {}))

        self._rebuild_indices()

    def _enforce_store_mode_compatible(self, requested_mode: str) -> None:
        observed_modes: Set[str] = {self.store_mode}
        for role in VALID_SPLIT_ROLES:
            for ep in self.episodes_by_role[role]:
                ep_mode = str(ep.get("source_mode") or self.store_mode)
                observed_modes.add(ep_mode)

        if requested_mode == SOURCE_MODE_REPLAY and SOURCE_MODE_LIVE in observed_modes:
            raise ReplayDirectoryError(
                f"Refusing to write replay recordings into live hardware directory: {self.out_dir}\n"
                "Choose a dedicated replay directory (e.g. --out-dir /tmp/n2f_replay_check)."
            )
        if requested_mode == SOURCE_MODE_LIVE and SOURCE_MODE_REPLAY in observed_modes:
            raise ReplayDirectoryError(
                f"Refusing to write live hardware recordings into a replay directory: {self.out_dir}\n"
                "Use a fresh live directory (e.g. --out-dir data/native_2f_collection)."
            )

    def _check_resume_plan_args(
        self,
        *,
        seed: int,
        collection_specimens_per_class: int,
        eval_specimens_per_class: int,
        max_pinches_per_specimen: int,
        negative_pinches_per_object: int,
    ) -> None:
        checks = [
            ("seed", self.plan.get("seed"), int(seed)),
            (
                "collection_specimens_per_class",
                self.plan.get("collection_specimens_per_class", DEFAULT_COLLECTION_SPECIMENS_PER_CLASS),
                int(collection_specimens_per_class),
            ),
            (
                "eval_specimens_per_class",
                self.plan.get("eval_specimens_per_class", DEFAULT_EVAL_SPECIMENS_PER_CLASS),
                int(eval_specimens_per_class),
            ),
            (
                "max_pinches_per_specimen",
                self.plan.get("max_pinches_per_specimen", MAX_PINCHES_PER_SPECIMEN),
                int(max_pinches_per_specimen),
            ),
            (
                "negative_pinches_per_object",
                self.plan.get("negative_pinches_per_object", DEFAULT_NEGATIVE_PINCHES_PER_OBJECT),
                int(negative_pinches_per_object),
            ),
        ]
        for key, saved_val, req_val in checks:
            if saved_val is not None and int(saved_val) != int(req_val):
                self.resume_warnings.append(
                    f"Resumed plan keeps saved {key}={saved_val!r} (ignoring requested {key}={req_val!r})."
                )

    def _rebuild_indices(self) -> None:
        self._specimen_role_map: Dict[str, str] = {}
        self._specimen_planned_target: Dict[str, Dict[str, Any]] = {}
        self._specimen_locked_meta: Dict[str, Dict[str, Any]] = {}
        self._specimen_accepted_count: Dict[str, int] = {}
        self._specimen_max_pinch_index: Dict[str, int] = {}
        self._episode_counter_by_role: Dict[str, int] = {
            SPLIT_ROLE_COLLECTION: 0,
            SPLIT_ROLE_EVAL: 0,
        }

        for role in VALID_SPLIT_ROLES:
            for spec in self.plan.get("specimens", {}).get(role, []):
                sid = str(spec["specimen_id"])
                if sid in self._specimen_role_map and self._specimen_role_map[sid] != role:
                    raise SplitSeparationError(f"Specimen {sid!r} appears in both collection and eval plans")
                self._specimen_role_map[sid] = role
                self._specimen_planned_target[sid] = {
                    "ground_truth_kind": str(spec["ground_truth_kind"]),
                    "target_label": str(spec["target_label"]),
                    "negative_category": (
                        str(spec["negative_category"]) if spec.get("negative_category") else None
                    ),
                }

        for role in VALID_SPLIT_ROLES:
            for ep in self.episodes_by_role[role]:
                sid = str(ep["physical_specimen_id"])
                prev_role = self._specimen_role_map.get(sid)
                if prev_role is not None and prev_role != role:
                    raise SplitSeparationError(
                        f"Specimen {sid!r} belongs to {prev_role!r} but found episode in {role!r}"
                    )
                self._specimen_role_map[sid] = role
                ep_id = str(ep.get("episode_id", ""))
                m = re.search(r"(\d+)$", ep_id)
                if m:
                    self._episode_counter_by_role[role] = max(
                        self._episode_counter_by_role[role], int(m.group(1))
                    )
                else:
                    self._episode_counter_by_role[role] += 1

                # Track max pinch_index across ALL episodes (voided + active) so pinch_index never repeats
                ep_pidx = int(ep.get("pinch_index", 0) or 0)
                if ep_pidx > self._specimen_max_pinch_index.get(sid, 0):
                    self._specimen_max_pinch_index[sid] = ep_pidx

                if bool(ep.get("voided", False)):
                    continue

                self._specimen_accepted_count[sid] = self._specimen_accepted_count.get(sid, 0) + 1
                meta_sig = {
                    "ground_truth_kind": str(ep["ground_truth_kind"]),
                    "label": str(ep["ground_truth_label"]),
                    "negative_category": (
                        str(ep["negative_category"]) if ep.get("negative_category") else None
                    ),
                    "batch_id": str(ep["batch_id"]),
                    "bakery": str(ep["bakery"]),
                }
                if sid in self._specimen_locked_meta:
                    prev_sig = self._specimen_locked_meta[sid]
                    if prev_sig != meta_sig:
                        raise SpecimenConsistencyError(
                            f"Existing manifest has conflicting metadata for specimen {sid!r}: "
                            f"{prev_sig} vs {meta_sig}"
                        )
                else:
                    self._specimen_locked_meta[sid] = meta_sig

    def accepted_count_for_specimen(self, specimen_id: str) -> int:
        return int(self._specimen_accepted_count.get(str(specimen_id), 0))

    def next_pinch_index_for_specimen(self, specimen_id: str) -> int:
        """Return next strictly monotonic, unique ``pinch_index`` for ``specimen_id`` (never repeats after void)."""
        return int(self._specimen_max_pinch_index.get(str(specimen_id), 0)) + 1

    def specimen_locked_provenance(self, specimen_id: str) -> Optional[Dict[str, Any]]:
        """Return saved label/batch/bakery metadata for an in-progress specimen, or ``None``."""
        meta = self._specimen_locked_meta.get(str(specimen_id))
        return dict(meta) if meta is not None else None

    def total_accepted(self, split_role: Optional[str] = None) -> int:
        if split_role is not None:
            return sum(1 for ep in self.episodes_by_role[split_role] if not bool(ep.get("voided", False)))
        return sum(
            1
            for role in VALID_SPLIT_ROLES
            for ep in self.episodes_by_role[role]
            if not bool(ep.get("voided", False))
        )

    def next_planned_slot(self, split_role: str = SPLIT_ROLE_COLLECTION) -> Optional[PlannedPinchSlot]:
        if split_role not in VALID_SPLIT_ROLES:
            raise ValueError(f"Invalid split_role={split_role!r}")
        for raw_slot in self.plan.get("schedule", {}).get(split_role, []):
            slot = PlannedPinchSlot.from_dict(raw_slot)
            done = self.accepted_count_for_specimen(slot.specimen_id)
            if done < slot.pinch_index:
                return slot
        return None

    def remaining_slots_count(self, split_role: str = SPLIT_ROLE_COLLECTION) -> int:
        count = 0
        for raw_slot in self.plan.get("schedule", {}).get(split_role, []):
            slot = PlannedPinchSlot.from_dict(raw_slot)
            if self.accepted_count_for_specimen(slot.specimen_id) < slot.pinch_index:
                count += 1
        return count

    def _check_specimen_consistency(
        self,
        gt: ExplicitGroundTruth,
        *,
        exclude_episode_id: Optional[str] = None,
    ) -> None:
        sid = gt.physical_specimen_id.strip()

        # 1. Check against planned target if specimen is in the deterministic plan
        planned_target = self._specimen_planned_target.get(sid)
        if planned_target is not None:
            mismatches: List[str] = []
            if gt.ground_truth_kind != planned_target["ground_truth_kind"]:
                mismatches.append(
                    f"kind={gt.ground_truth_kind!r} != planned {planned_target['ground_truth_kind']!r}"
                )
            if gt.label != planned_target["target_label"]:
                mismatches.append(
                    f"label={gt.label!r} != planned {planned_target['target_label']!r}"
                )
            if (gt.negative_category or None) != planned_target["negative_category"]:
                mismatches.append(
                    f"negative_category={gt.negative_category!r} != planned {planned_target['negative_category']!r}"
                )
            if mismatches:
                raise SpecimenConsistencyError(
                    f"Specimen {sid!r} conflicts with its planned target ({'; '.join(mismatches)}). "
                    "Redo with the matching specimen ID/label or discard this pinch."
                )

        # 2. Check against earlier non-voided pinches of the exact same physical specimen
        earlier_sig: Optional[Dict[str, Any]] = None
        if exclude_episode_id is None:
            earlier_sig = self._specimen_locked_meta.get(sid)
        else:
            for ep in self.episodes_by_role[gt.split_role]:
                if ep["episode_id"] == exclude_episode_id or bool(ep.get("voided", False)):
                    continue
                if str(ep["physical_specimen_id"]) == sid:
                    earlier_sig = {
                        "ground_truth_kind": str(ep["ground_truth_kind"]),
                        "label": str(ep["ground_truth_label"]),
                        "negative_category": (
                            str(ep["negative_category"]) if ep.get("negative_category") else None
                        ),
                        "batch_id": str(ep["batch_id"]),
                        "bakery": str(ep["bakery"]),
                    }
                    break

        if earlier_sig is not None:
            diffs: List[str] = []
            cur = {
                "ground_truth_kind": gt.ground_truth_kind,
                "label": gt.label,
                "negative_category": gt.negative_category or None,
                "batch_id": gt.batch_id,
                "bakery": gt.bakery,
            }
            for field_name, prev_val in earlier_sig.items():
                if cur[field_name] != prev_val:
                    diffs.append(f"{field_name}={cur[field_name]!r} != earlier {prev_val!r}")
            if diffs:
                raise SpecimenConsistencyError(
                    f"Specimen {sid!r} conflicts with earlier pinch(es) ({'; '.join(diffs)}). "
                    "All pinches of one physical specimen must share identical label, kind, category, batch, and bakery."
                )

    def record_discarded_pinch(
        self,
        *,
        split_role: str,
        planned_specimen_id: Optional[str],
        planned_pinch_index: Optional[int],
        reason: str,
        sensor_names: Sequence[str],
        sensor_health: Mapping[str, Any],
        operator: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a bad/redone pinch with explicit reason without incrementing accepted specimen count."""
        clean_reason = str(reason or "").strip()
        if not clean_reason:
            raise ValueError("Discard/redo reason is required and cannot be blank.")
        entry = {
            "discard_seq": len(self.discarded_pinches) + 1,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "split_role": str(split_role),
            "planned_specimen_id": planned_specimen_id,
            "planned_pinch_index": planned_pinch_index,
            "reason": clean_reason,
            "operator": str(operator or self.operator),
            "device_id": self.device_id,
            "source_mode": self.store_mode,
            "active_sensor_names": list(sensor_names),
            "sensor_health": dict(sensor_health),
            "collection_tag": (NATIVE_2F_TAG if self.store_mode == SOURCE_MODE_LIVE else REPLAY_DERIVED_2F_TAG),
        }
        self.discarded_pinches.append(entry)
        self._persist_all_manifests()
        return entry

    def void_or_relabel_episode(
        self,
        episode_id: str,
        *,
        action: str,
        reason: str,
        operator: Optional[str] = None,
        new_ground_truth: Optional[ExplicitGroundTruth] = None,
    ) -> Dict[str, Any]:
        """Append-only ``void`` or ``relabel`` audit action on a saved episode (NEVER deletes raw ``.npz``)."""
        act = str(action or "").strip().lower()
        if act not in ("void", "relabel"):
            raise ValueError(f"Unsupported audit action={action!r}; expected 'void' or 'relabel'.")
        clean_reason = str(reason or "").strip()
        if not clean_reason:
            raise ValueError("Audit reason is required for void/relabel and cannot be blank.")

        target_role: Optional[str] = None
        target_idx: Optional[int] = None
        for role in VALID_SPLIT_ROLES:
            for idx, ep in enumerate(self.episodes_by_role[role]):
                if str(ep.get("episode_id")) == str(episode_id):
                    target_role = role
                    target_idx = idx
                    break
            if target_role is not None:
                break

        if target_role is None or target_idx is None:
            raise KeyError(f"Episode {episode_id!r} not found in collection or eval manifests.")

        ep_entry = self.episodes_by_role[target_role][target_idx]
        npz_path = self.split_dirs[target_role] / str(ep_entry["npz_file"])
        meta_path = self.split_dirs[target_role] / str(ep_entry["meta_file"])
        if not npz_path.exists():
            raise FileNotFoundError(f"Raw .npz missing for episode {episode_id!r}: {npz_path}")

        before_snapshot = {
            "voided": bool(ep_entry.get("voided", False)),
            "physical_specimen_id": str(ep_entry["physical_specimen_id"]),
            "ground_truth_kind": str(ep_entry["ground_truth_kind"]),
            "ground_truth_label": str(ep_entry["ground_truth_label"]),
            "negative_category": ep_entry.get("negative_category"),
            "batch_id": str(ep_entry["batch_id"]),
            "bakery": str(ep_entry["bakery"]),
            "grip": str(ep_entry["grip"]),
        }

        ep_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        utc_now = datetime.now(timezone.utc).isoformat()

        if act == "void":
            after_snapshot = {**before_snapshot, "voided": True}
        else:
            # Validate EVERYTHING (GT, split role, target specimen split ownership, consistency, max-3) BEFORE any write!
            gt = validate_explicit_ground_truth(new_ground_truth)
            if gt.split_role != target_role:
                raise SplitSeparationError(
                    f"Cannot relabel episode {episode_id!r} from split_role={target_role!r} to {gt.split_role!r}."
                )
            target_sid = gt.physical_specimen_id.strip()
            existing_target_role = self._specimen_role_map.get(target_sid)
            if existing_target_role is not None and existing_target_role != target_role:
                raise SplitSeparationError(
                    f"Refusing to relabel episode {episode_id!r} onto specimen {target_sid!r}: "
                    f"specimen belongs to split_role={existing_target_role!r}, not {target_role!r}."
                )
            self._check_specimen_consistency(gt, exclude_episode_id=str(episode_id))
            old_sid = str(ep_entry["physical_specimen_id"])
            is_active_ep = not bool(ep_entry.get("voided", False))
            if is_active_ep and target_sid != old_sid:
                target_active_count = sum(
                    1
                    for ep in self.episodes_by_role[target_role]
                    if ep["episode_id"] != str(episode_id)
                    and not bool(ep.get("voided", False))
                    and str(ep["physical_specimen_id"]) == target_sid
                )
                if target_active_count >= self.max_pinches_per_specimen:
                    raise MaxPinchesExceededError(
                        f"Cannot relabel episode {episode_id!r} onto specimen {target_sid!r}: "
                        f"target specimen already has {target_active_count}/{self.max_pinches_per_specimen} accepted pinches."
                    )
            new_pinch_index = (
                self.next_pinch_index_for_specimen(target_sid)
                if target_sid != old_sid
                else int(ep_entry.get("pinch_index", 1))
            )
            after_snapshot = {
                "voided": bool(ep_entry.get("voided", False)),
                "physical_specimen_id": target_sid,
                "ground_truth_kind": gt.ground_truth_kind,
                "ground_truth_label": gt.label,
                "negative_category": gt.negative_category,
                "batch_id": gt.batch_id,
                "bakery": gt.bakery,
                "grip": gt.grip,
                "pinch_index": new_pinch_index,
            }

        # All validations passed — now apply mutations and write atomically
        if act == "void":
            ep_entry["voided"] = True
            ep_entry["void_reason"] = clean_reason
            ep_entry["voided_at_utc"] = utc_now
            ep_meta["voided"] = True
            ep_meta["void_reason"] = clean_reason
            ep_meta["voided_at_utc"] = utc_now
        else:
            ep_entry["physical_specimen_id"] = after_snapshot["physical_specimen_id"]
            ep_entry["pinch_index"] = after_snapshot["pinch_index"]
            ep_entry["ground_truth_kind"] = gt.ground_truth_kind
            ep_entry["ground_truth_label"] = gt.label
            ep_entry["negative_category"] = gt.negative_category
            ep_entry["batch_id"] = gt.batch_id
            ep_entry["bakery"] = gt.bakery
            ep_entry["grip"] = gt.grip
            ep_entry["label_entry_mode"] = gt.label_entry_mode
            ep_meta["physical_specimen_id"] = after_snapshot["physical_specimen_id"]
            ep_meta["pinch_index"] = after_snapshot["pinch_index"]
            ep_meta["ground_truth"] = gt.to_dict()
            ep_meta["ground_truth_kind"] = gt.ground_truth_kind
            ep_meta["ground_truth_label"] = gt.label
            ep_meta["negative_category"] = gt.negative_category
            ep_meta["batch_id"] = gt.batch_id
            ep_meta["bakery"] = gt.bakery
            ep_meta["grip"] = gt.grip
            ep_meta["label_entry_mode"] = gt.label_entry_mode

        audit_rec = {
            "audit_seq": len(self.audit_log) + 1,
            "utc_timestamp": utc_now,
            "action": act,
            "episode_id": str(episode_id),
            "split_role": target_role,
            "operator": str(operator or self.operator),
            "reason": clean_reason,
            "raw_npz_preserved": True,
            "raw_npz_file": str(ep_entry["npz_file"]),
            "raw_npz_sha256": str(ep_entry["npz_sha256"]),
            "before": before_snapshot,
            "after": after_snapshot,
        }
        ep_meta.setdefault("audit_trail", []).append(audit_rec)
        _atomic_write_json(meta_path, ep_meta)
        new_meta_sha = sha256_file(meta_path)
        ep_entry["meta_sha256"] = new_meta_sha
        self.files_sha256_by_role[target_role][str(ep_entry["meta_file"])] = new_meta_sha

        self.audit_log.append(audit_rec)
        self._rebuild_indices()
        self._persist_all_manifests()
        assert npz_path.exists(), "Raw .npz file must NEVER be deleted by void/relabel!"
        return audit_rec

    def save_accepted_pinch(
        self,
        *,
        timestamps_s: np.ndarray,
        tactile_taxels: np.ndarray,
        resultant_wrench: np.ndarray,
        finger_names: Sequence[str],
        contact_metrics: Optional[np.ndarray],
        ground_truth: ExplicitGroundTruth,
        calibration_and_tare_state: Mapping[str, Any],
        sensor_health: Optional[Mapping[str, Any]] = None,
        source_metadata: Optional[Mapping[str, Any]] = None,
        device_id: Optional[str] = None,
        require_index_middle: bool = True,
        source_mode: Optional[str] = None,
        raw_hardware_sensor_order_override: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Validate GT, specimen consistency, max-3-pinches, split & live/replay separation, and write atomically."""
        gt = validate_explicit_ground_truth(ground_truth)
        role = gt.split_role
        sid = gt.physical_specimen_id.strip()

        resolved_source_mode = str(
            source_mode
            or (source_metadata or {}).get("mode")
            or self.store_mode
        )
        if resolved_source_mode not in VALID_SOURCE_MODES:
            raise ValueError(f"Invalid source_mode={resolved_source_mode!r}")
        self._enforce_store_mode_compatible(resolved_source_mode)

        # 1. Enforce strict collection vs eval physical specimen separation
        existing_role = self._specimen_role_map.get(sid)
        if existing_role is not None and existing_role != role:
            raise SplitSeparationError(
                f"Refusing to mix splits: specimen {sid!r} belongs to {existing_role!r} "
                f"and cannot be saved into {role!r}."
            )

        # 2. Enforce strict specimen consistency against planned target & earlier non-voided pinches
        self._check_specimen_consistency(gt)

        # 3. Enforce hard max-3-pinches per physical specimen (non-voided) & monotonic unique pinch_index
        prev_count = self.accepted_count_for_specimen(sid)
        if prev_count >= self.max_pinches_per_specimen:
            raise MaxPinchesExceededError(
                f"Specimen {sid!r} already has {prev_count}/{self.max_pinches_per_specimen} accepted pinches. "
                f"Max {self.max_pinches_per_specimen} accepted pinches per physical specimen is strictly enforced."
            )
        accepted_pinch_number = prev_count + 1
        pinch_index = self.next_pinch_index_for_specimen(sid)

        # 4. Strict by-name sensor keying (invariant to hardware sensor ordering)
        keyed = key_recording_arrays_by_sensor_name(
            timestamps_s=timestamps_s,
            tactile_taxels=tactile_taxels,
            resultant_wrench=resultant_wrench,
            finger_names=finger_names,
            contact_metrics=contact_metrics,
            require_index_middle=require_index_middle,
            ctx=f"save_accepted_pinch({sid}, pinch={pinch_index})",
        )
        canon_ts = keyed["timestamps_s"]
        canon_tax = keyed["tactile_taxels"]
        canon_wr = keyed["resultant_wrench"]
        canon_met = keyed["contact_metrics"]
        sensor_names = keyed["sensor_names"]
        raw_hw_order = (
            [str(n) for n in raw_hardware_sensor_order_override]
            if raw_hardware_sensor_order_override
            else keyed["raw_hardware_sensor_order"]
        )
        by_sensor = keyed["by_sensor_name"]

        # 5. Live vs replay provenance tagging (replay can NEVER pass as real native_2f!)
        is_replay = resolved_source_mode == SOURCE_MODE_REPLAY
        view_type = VIEW_TYPE_REPLAY_DERIVED_2F if is_replay else VIEW_TYPE_NATIVE_2F
        is_derived_view = bool(is_replay)
        is_real_native_2f = not is_replay
        collection_tag = REPLAY_DERIVED_2F_TAG if is_replay else NATIVE_2F_TAG
        tags = ["replay", "derived_view", "not_real_native_2f"] if is_replay else [NATIVE_2F_TAG]

        # 6. Allocate non-overwriting episode ID inside the split's own directory
        next_num = self._episode_counter_by_role[role] + 1
        prefix = "n2f_col" if role == SPLIT_ROLE_COLLECTION else "n2f_eval"
        ep_id = f"{prefix}_{next_num:04d}"
        ep_dir = self.episodes_dirs[role]
        npz_path = ep_dir / f"{ep_id}.npz"
        meta_path = ep_dir / f"{ep_id}_meta.json"
        if npz_path.exists() or meta_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing recording: {npz_path}")

        raw_sha = compute_raw_tactile_sha256(canon_tax, canon_wr)
        utc_now = datetime.now(timezone.utc).isoformat()
        resolved_device = str(device_id or self.device_id)
        dataset_role = "collection_only" if role == SPLIT_ROLE_COLLECTION else "evaluation_only"
        computed_sh = (
            dict(sensor_health)
            if sensor_health is not None
            else _compute_sensor_health_from_arrays(canon_ts, canon_tax, canon_wr, sensor_names, canon_met)
        )

        npz_payload: Dict[str, Any] = {
            "timestamps_s": canon_ts,
            "tactile_taxels": canon_tax,
            "resultant_wrench": canon_wr,
            "finger_names": np.asarray(sensor_names),
            "active_sensor_names": np.asarray(sensor_names),
            "raw_hardware_sensor_order": np.asarray(raw_hw_order),
            "physical_specimen_id": np.array(sid),
            "batch_id": np.array(gt.batch_id),
            "bakery": np.array(gt.bakery),
            "operator": np.array(gt.operator),
            "device_id": np.array(resolved_device),
            "grip": np.array(gt.grip),
            "pinch_index": np.array(pinch_index, dtype=np.int64),
            "accepted_pinch_number": np.array(accepted_pinch_number, dtype=np.int64),
            "split_role": np.array(role),
            "dataset_role": np.array(dataset_role),
            "exclude_from_training": np.array(True),
            "source_mode": np.array(resolved_source_mode),
            "view_type": np.array(view_type),
            "is_derived_view": np.array(is_derived_view),
            "is_real_native_2f": np.array(is_real_native_2f),
            "collection_tag": np.array(collection_tag),
            "ground_truth_kind": np.array(gt.ground_truth_kind),
            "ground_truth_label": np.array(gt.label),
            "negative_category": np.array(gt.negative_category or ""),
            "label_source": np.array(gt.label_source),
            "label_entry_mode": np.array(gt.label_entry_mode),
            "raw_tactile_sha256": np.array(raw_sha),
        }
        if canon_met is not None:
            npz_payload["contact_metrics"] = canon_met
        for s_name, s_arrays in by_sensor.items():
            npz_payload[f"taxels__{s_name}"] = s_arrays["taxels"]
            npz_payload[f"wrench__{s_name}"] = s_arrays["wrench"]
            if "metrics" in s_arrays:
                npz_payload[f"metrics__{s_name}"] = s_arrays["metrics"]

        tmp_npz = npz_path.with_name(f".{npz_path.stem}.tmp.{os.getpid()}.npz")
        with tmp_npz.open("wb") as fh:
            np.savez_compressed(fh, **npz_payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, npz_path)
        npz_file_sha = sha256_file(npz_path)

        ep_meta: Dict[str, Any] = {
            "schema": NATIVE_2F_EPISODE_SCHEMA,
            "episode_id": ep_id,
            "recorded_at_utc": utc_now,
            "source_mode": resolved_source_mode,
            "collection_tag": collection_tag,
            "tags": tags,
            "split_role": role,
            "dataset_role": dataset_role,
            "exclude_from_training": True,
            "assigned_split": None,
            "is_derived_view": is_derived_view,
            "is_real_native_2f": is_real_native_2f,
            "view_type": view_type,
            "voided": False,
            "audit_trail": [],
            "training_eligibility": {
                "eligible": False,
                "reason": (
                    "replay_derived_verification_only_never_real_native_2f"
                    if is_replay
                    else "collection_or_eval_only_until_specimen_grouped_split_assignment"
                ),
            },
            "physical_specimen_id": sid,
            "pinch_index": int(pinch_index),
            "accepted_pinch_number": int(accepted_pinch_number),
            "max_pinches_per_specimen": int(self.max_pinches_per_specimen),
            "batch_id": gt.batch_id,
            "bakery": gt.bakery,
            "operator": gt.operator,
            "device_id": resolved_device,
            "grip": gt.grip,
            "ground_truth": gt.to_dict(),
            "ground_truth_kind": gt.ground_truth_kind,
            "ground_truth_label": gt.label,
            "negative_category": gt.negative_category,
            "label_source": gt.label_source,
            "label_entry_mode": gt.label_entry_mode,
            "model_prediction_used": False,
            "active_sensor_names": list(sensor_names),
            "raw_hardware_sensor_order": list(raw_hw_order),
            "sensor_npz_keys": {
                s_name: {
                    "taxels": f"taxels__{s_name}",
                    "wrench": f"wrench__{s_name}",
                    **(
                        {"metrics": f"metrics__{s_name}"}
                        if "metrics" in by_sensor[s_name]
                        else {}
                    ),
                }
                for s_name in sensor_names
            },
            "n_frames": int(canon_ts.shape[0]),
            "n_sensors": len(sensor_names),
            "timestamps": {
                "recorded_at_utc": utc_now,
                "t_start_s": float(canon_ts[0]) if canon_ts.size else 0.0,
                "t_end_s": float(canon_ts[-1]) if canon_ts.size else 0.0,
                "duration_s": round(float(canon_ts[-1] - canon_ts[0]), 4) if canon_ts.size >= 2 else 0.0,
                "sample_rate_hz": computed_sh.get("sample_rate_hz", 0.0),
            },
            "calibration_and_tare_state": dict(calibration_and_tare_state),
            "sensor_health": computed_sh,
            "source_metadata": dict(source_metadata or {}),
            "raw_tactile_sha256": raw_sha,
            "npz_file": f"episodes/{npz_path.name}",
            "npz_sha256": npz_file_sha,
            "meta_file": f"episodes/{meta_path.name}",
        }
        _atomic_write_json(meta_path, ep_meta)
        meta_file_sha = sha256_file(meta_path)

        self._episode_counter_by_role[role] = next_num
        self._specimen_role_map[sid] = role
        self._specimen_accepted_count[sid] = accepted_pinch_number
        self._specimen_max_pinch_index[sid] = max(self._specimen_max_pinch_index.get(sid, 0), pinch_index)
        self._specimen_locked_meta[sid] = {
            "ground_truth_kind": gt.ground_truth_kind,
            "label": gt.label,
            "negative_category": gt.negative_category or None,
            "batch_id": gt.batch_id,
            "bakery": gt.bakery,
        }

        index_entry = {
            "episode_id": ep_id,
            "recorded_at_utc": utc_now,
            "source_mode": resolved_source_mode,
            "collection_tag": collection_tag,
            "view_type": view_type,
            "is_derived_view": is_derived_view,
            "is_real_native_2f": is_real_native_2f,
            "voided": False,
            "split_role": role,
            "dataset_role": dataset_role,
            "exclude_from_training": True,
            "assigned_split": None,
            "physical_specimen_id": sid,
            "pinch_index": int(pinch_index),
            "accepted_pinch_number": int(accepted_pinch_number),
            "batch_id": gt.batch_id,
            "bakery": gt.bakery,
            "operator": gt.operator,
            "device_id": resolved_device,
            "grip": gt.grip,
            "ground_truth_kind": gt.ground_truth_kind,
            "ground_truth_label": gt.label,
            "negative_category": gt.negative_category,
            "label_source": gt.label_source,
            "label_entry_mode": gt.label_entry_mode,
            "active_sensor_names": list(sensor_names),
            "raw_hardware_sensor_order": list(raw_hw_order),
            "n_frames": int(canon_ts.shape[0]),
            "raw_tactile_sha256": raw_sha,
            "npz_file": f"episodes/{npz_path.name}",
            "npz_sha256": npz_file_sha,
            "meta_file": f"episodes/{meta_path.name}",
            "meta_sha256": meta_file_sha,
        }
        self.episodes_by_role[role].append(index_entry)
        self.files_sha256_by_role[role][f"episodes/{npz_path.name}"] = npz_file_sha
        self.files_sha256_by_role[role][f"episodes/{meta_path.name}"] = meta_file_sha
        self._persist_all_manifests()

        return {
            **index_entry,
            "npz_path": str(npz_path),
            "meta_path": str(meta_path),
        }

    def _persist_all_manifests(self) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        for role in VALID_SPLIT_ROLES:
            eps = self.episodes_by_role[role]
            active_eps = [ep for ep in eps if not bool(ep.get("voided", False))]
            spec_counts: Dict[str, int] = {}
            for ep in active_eps:
                sid = str(ep["physical_specimen_id"])
                spec_counts[sid] = spec_counts.get(sid, 0) + 1
            dataset_role = "collection_only" if role == SPLIT_ROLE_COLLECTION else "evaluation_only"
            role_audits = [a for a in self.audit_log if a.get("split_role") == role]
            split_payload = {
                "schema": NATIVE_2F_MANIFEST_SCHEMA,
                "created_utc": self.created_utc,
                "updated_utc": now_utc,
                "store_mode": self.store_mode,
                "collection_tag": (NATIVE_2F_TAG if self.store_mode == SOURCE_MODE_LIVE else REPLAY_DERIVED_2F_TAG),
                "split_role": role,
                "dataset_role": dataset_role,
                "exclude_from_training": True,
                "operator": self.operator,
                "device_id": self.device_id,
                "max_pinches_per_specimen": int(self.max_pinches_per_specimen),
                "episode_count": len(eps),
                "active_episode_count": len(active_eps),
                "voided_episode_count": len(eps) - len(active_eps),
                "unique_physical_specimens": len(spec_counts),
                "specimen_accepted_counts": spec_counts,
                "files_sha256": dict(sorted(self.files_sha256_by_role[role].items())),
                "audit_log": role_audits,
                "episodes": eps,
            }
            _atomic_write_json(self.split_manifest_paths[role], split_payload)

        all_files_sha: Dict[str, str] = {}
        for role in VALID_SPLIT_ROLES:
            for rel, digest in self.files_sha256_by_role[role].items():
                all_files_sha[f"{role}/{rel}"] = digest
            all_files_sha[f"{role}/manifest.json"] = sha256_file(self.split_manifest_paths[role])

        plan_payload = {
            "schema": NATIVE_2F_PLAN_SCHEMA,
            "created_utc": self.created_utc,
            "updated_utc": now_utc,
            "store_mode": self.store_mode,
            "collection_tag": (NATIVE_2F_TAG if self.store_mode == SOURCE_MODE_LIVE else REPLAY_DERIVED_2F_TAG),
            "exclude_from_training": True,
            "operator": self.operator,
            "device_id": self.device_id,
            "progress": {
                SPLIT_ROLE_COLLECTION: {
                    "accepted_episodes": self.total_accepted(SPLIT_ROLE_COLLECTION),
                    "target_episodes": len(self.plan["schedule"][SPLIT_ROLE_COLLECTION]),
                    "remaining_slots": self.remaining_slots_count(SPLIT_ROLE_COLLECTION),
                },
                SPLIT_ROLE_EVAL: {
                    "accepted_episodes": self.total_accepted(SPLIT_ROLE_EVAL),
                    "target_episodes": len(self.plan["schedule"][SPLIT_ROLE_EVAL]),
                    "remaining_slots": self.remaining_slots_count(SPLIT_ROLE_EVAL),
                },
                "discarded_pinches": len(self.discarded_pinches),
                "audit_actions": len(self.audit_log),
            },
            "specimen_accepted_counts": dict(sorted(self._specimen_accepted_count.items())),
            "discarded_pinches": self.discarded_pinches,
            "audit_log": self.audit_log,
            "files_sha256": dict(sorted(all_files_sha.items())),
            "plan": self.plan,
        }
        _atomic_write_json(self.plan_manifest_path, plan_payload)


# ---------------------------------------------------------------------------
# Interactive Explicit Ground-Truth Prompting (Zero Model Predictions)
# ---------------------------------------------------------------------------


def _format_planned_slot_banner(
    slot: Optional[PlannedPinchSlot],
    *,
    split_role: str,
    store: Native2FCollectionStore,
) -> str:
    done = store.total_accepted(split_role)
    target = len(store.plan["schedule"][split_role])
    if slot is None:
        return (
            f"\n[PLAN COMPLETE — {split_role.upper()}] {done}/{target} target pinches recorded. "
            "You may still record additional specimens (<=3 pinches each) or press q to finish."
        )
    target_desc = (
        f"NEGATIVE ({slot.negative_category})"
        if slot.ground_truth_kind == "negative_control"
        else slot.target_label
    )
    return (
        "\n" + "-" * 88 + "\n"
        f"[NEXT PLANNED PINCH | {split_role.upper()} | Progress {done}/{target}]\n"
        f"  Class / Category : {target_desc}\n"
        f"  Specimen ID      : {slot.specimen_id}\n"
        f"  Pinch Number     : {slot.pinch_index} of {slot.target_pinches} (hard max {slot.max_pinches})\n"
        "  Protocol         : Pinch 1-2 s on a fresh undamaged spot -> full release -> ~2 s open hand\n"
        + "-" * 88
    )


def _parse_active_class_or_negative_choice(
    raw: str,
) -> Optional[Tuple[str, str, Optional[str], str]]:
    """Parse ACTIVELY entered operator label. Returns ``(kind, label, neg_cat, entry_mode)`` or ``None``.

    NEVER accepts ``'ok'`` as a label — YC must type digit 1-6, exact bread class, or a
    validated ``n:<category>`` / category from ``NEGATIVE_CATEGORIES``.
    """
    txt = str(raw or "").strip()
    if not txt:
        return None
    low = txt.lower()
    if low == "ok":
        return None
    if low in BREAD_CLASS_KEY_MAP:
        return ("bread_6class", BREAD_CLASS_KEY_MAP[low], None, "digit_1_6")
    if txt in BREAD_CLASSES:
        return ("bread_6class", txt, None, "exact_class_name")
    if low.startswith("n:") or low.startswith("neg:"):
        cat = _slugify(txt.split(":", 1)[1]).lower()
        if cat in NEGATIVE_CATEGORY_SET:
            return ("negative_control", NOT_BREAD_LABEL, cat, "negative_category_code")
        return None
    if low in NEGATIVE_CATEGORY_SET:
        return ("negative_control", NOT_BREAD_LABEL, low, "negative_category_slug")
    return None


def prompt_native_2f_pinch_review(
    *,
    planned_slot: Optional[PlannedPinchSlot],
    split_role: str,
    sensor_names: Sequence[str],
    sensor_health: Mapping[str, Any],
    peak_fz_by_sensor: Mapping[str, float],
    operator: str,
    last_bread_batch_id: str = "",
    last_bread_bakery: str = "",
    last_negative_batch_id: str = "",
    last_negative_source: str = "",
    last_grip: str = "index_middle_pinch",
    specimen_provenance_lookup: Optional[Callable[[str], Optional[Mapping[str, Any]]]] = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> Tuple[str, Optional[ExplicitGroundTruth], Optional[str]]:
    """Prompt YC to accept+label (with active entry + final confirmation), discard with reason, or quit."""
    fz_summary = ", ".join(f"{name}={peak_fz_by_sensor.get(name, 0.0):.2f}N" for name in sensor_names)
    print_fn(
        f"\n[CAPTURED — NO MODEL INFERENCE] Sensors={list(sensor_names)} | "
        f"Duration={float(sensor_health.get('duration_s', 0.0)):.2f}s | "
        f"Peak Fz: {fz_summary}",
        flush=True,
    )

    def _ask_discard_reason() -> Tuple[str, Optional[ExplicitGroundTruth], Optional[str]]:
        while True:
            try:
                reason = input_fn(
                    "Discard reason (required, e.g. slipped / partial_contact / too_light / accidental_touch): "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if reason:
                return "discard", None, reason
            print_fn("  Discard reason cannot be blank.", flush=True)

    while True:
        try:
            action_raw = input_fn("Action [a:accept & label | r:redo/discard bad pinch | q:quit]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "quit", None, None
        if action_raw in ("q", "quit"):
            return "quit", None, None
        if action_raw in ("r", "redo", "d", "discard"):
            return _ask_discard_reason()
        if action_raw in ("a", "accept"):
            break
        print_fn("  Please enter 'a' (accept & label), 'r' (redo/discard), or 'q' (quit).", flush=True)

    while True:
        # 1. Active class / negative category entry (NEVER accepts 'ok'!)
        print_fn(
            "  Classes: 1:soft_bun|fresh 2:soft_bun|stale 3:croissant|fresh "
            "4:croissant|stale 5:wsb|fresh 6:wsb|stale",
            flush=True,
        )
        print_fn(
            f"  Negatives (n:<category>): {', '.join(NEGATIVE_CATEGORIES)}",
            flush=True,
        )
        gt_kind: str
        gt_label: str
        neg_cat: Optional[str]
        entry_mode: str
        while True:
            try:
                lbl_raw = input_fn(
                    "Explicit GT label (MUST type 1-6, exact class, or n:<category>; 'ok' not allowed): "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            parsed = _parse_active_class_or_negative_choice(lbl_raw)
            if parsed is not None:
                gt_kind, gt_label, neg_cat, entry_mode = parsed
                break
            print_fn(
                "  Invalid or blank label — actively enter 1-6, exact class name, or valid n:<category> "
                f"from {list(NEGATIVE_CATEGORIES)}.",
                flush=True,
            )

        # 2. Physical specimen ID: ONLY offer 'ok' for planned_slot when label matches planned target!
        matches_planned = (
            planned_slot is not None
            and gt_kind == planned_slot.ground_truth_kind
            and gt_label == planned_slot.target_label
            and (neg_cat or None) == planned_slot.negative_category
        )
        if planned_slot is not None and not matches_planned:
            print_fn(
                f"  [NOTE] Entered label ({gt_label}{':' + neg_cat if neg_cat else ''}) differs from planned "
                f"specimen {planned_slot.specimen_id} ({planned_slot.target_label}"
                f"{':' + planned_slot.negative_category if planned_slot.negative_category else ''}). "
                "Enter the exact physical specimen ID for this item (cannot use 'ok' for planned specimen).",
                flush=True,
            )
        default_sid = planned_slot.specimen_id if matches_planned else ""
        while True:
            hint = f" [type 'ok' for {default_sid} or enter ID]" if default_sid else " [required]"
            try:
                sid_raw = input_fn(f"Physical specimen ID{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if sid_raw.lower() == "ok" and default_sid:
                specimen_id = default_sid
                break
            if sid_raw and sid_raw.lower() != "ok":
                specimen_id = sid_raw
                break
            print_fn("  Physical specimen ID is required.", flush=True)

        # 3. Batch ID & Bakery/Source — pre-fill from in-progress specimen on resume; strictly separated bread vs negative!
        specimen_prev = specimen_provenance_lookup(specimen_id) if specimen_provenance_lookup is not None else None
        if specimen_prev is not None and str(specimen_prev.get("ground_truth_kind", "")) == gt_kind:
            prev_batch = str(specimen_prev.get("batch_id") or "")
            prev_source = str(specimen_prev.get("bakery") or "")
            source_prompt_label = "Bakery provenance" if gt_kind == "bread_6class" else "Negative object source / location"
            source_example = "e.g. TiongBahruBakery" if gt_kind == "bread_6class" else "e.g. LabBenchNegatives"
        elif gt_kind == "bread_6class":
            prev_batch = last_bread_batch_id
            prev_source = last_bread_bakery
            source_prompt_label = "Bakery provenance"
            source_example = "e.g. TiongBahruBakery"
        else:
            prev_batch = last_negative_batch_id
            prev_source = last_negative_source
            source_prompt_label = "Negative object source / location"
            source_example = "e.g. LabBenchNegatives"

        while True:
            hint = f" [type 'ok' for {prev_batch} or enter batch ID]" if prev_batch else " [required, e.g. B20261231-YC-01]"
            try:
                batch_raw = input_fn(f"Batch ID{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if batch_raw.lower() == "ok" and prev_batch:
                batch_id = prev_batch
                break
            if batch_raw and batch_raw.lower() != "ok":
                batch_id = batch_raw
                break
            print_fn("  Batch ID is required.", flush=True)

        while True:
            hint = f" [type 'ok' for {prev_source} or enter source]" if prev_source else f" [required, {source_example}]"
            try:
                bak_raw = input_fn(f"{source_prompt_label}{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if bak_raw.lower() == "ok" and prev_source:
                bakery = prev_source
                break
            if bak_raw and bak_raw.lower() != "ok":
                bakery = bak_raw
                break
            print_fn(f"  {source_prompt_label} is required.", flush=True)

        # 4. Grip descriptor
        while True:
            hint = f" [1:index_middle_pinch 2:thumb_opposed_index_middle_pinch 3:flat_press_2f | 'ok'={last_grip}]"
            try:
                grip_raw = input_fn(f"Grip{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if grip_raw.lower() == "ok" and last_grip:
                grip = last_grip
                break
            if grip_raw in GRIP_CHOICES:
                grip = GRIP_CHOICES[grip_raw]
                break
            if grip_raw:
                grip = grip_raw
                break
            print_fn("  Grip descriptor is required.", flush=True)

        gt = ExplicitGroundTruth(
            ground_truth_kind=gt_kind,
            label=gt_label,
            negative_category=neg_cat,
            physical_specimen_id=specimen_id,
            batch_id=batch_id,
            bakery=bakery,
            grip=grip,
            split_role=split_role,
            operator=operator,
            label_source=LABEL_SOURCE_EXPLICIT_OPERATOR,
            label_entry_mode=entry_mode,
        )
        validate_explicit_ground_truth(gt)

        # 5. Summary & explicit final confirmation before writing
        lbl_disp = f"{gt.label}:{gt.negative_category}" if gt.negative_category else gt.label
        print_fn(
            "\n  [CONFIRM BEFORE SAVE]\n"
            f"    Split Role : {gt.split_role}\n"
            f"    GT Label   : {lbl_disp} (kind={gt.ground_truth_kind}, entry={gt.label_entry_mode})\n"
            f"    Specimen   : {gt.physical_specimen_id}\n"
            f"    Batch      : {gt.batch_id}\n"
            f"    Source     : {gt.bakery}\n"
            f"    Grip       : {gt.grip}",
            flush=True,
        )
        while True:
            try:
                conf = input_fn("Confirm save? [y:save | r:redo labels | d:discard bad pinch | q:quit]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return "quit", None, None
            if conf in ("y", "yes"):
                return "accept", gt, None
            if conf in ("r", "redo"):
                print_fn("  Re-entering labels for this pinch...", flush=True)
                break
            if conf in ("d", "discard"):
                return _ask_discard_reason()
            if conf in ("q", "quit"):
                return "quit", None, None
            print_fn("  Please enter 'y' (save), 'r' (redo labels), 'd' (discard), or 'q' (quit).", flush=True)


# ---------------------------------------------------------------------------
# Replay Loader (Hardware-Free Verification with Fail-Closed Holdout Guard)
# ---------------------------------------------------------------------------


def load_native_2f_replay_episodes(
    replay_paths: Sequence[Path],
    *,
    split_manifest_path: Optional[Path] = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    require_index_middle: bool = True,
) -> List[Dict[str, Any]]:
    """Load recorded ``.npz`` episode(s) or fixture dir for hardware-free collection replay.

    FAIL-CLOSED holdout guard: resolves ``split_manifest_path`` against CWD or ``REPO_ROOT``
    and raises ``HoldoutGuardError`` if missing or unreadable. Preserves the fixture's real
    raw sensor order in ``raw_hardware_sensor_order`` while slicing strictly by sensor name.
    """
    resolved_manifest = resolve_split_manifest_path(split_manifest_path)
    holdout_shas, _ = load_holdout_sha_guard_set(
        resolved_manifest, expected_split_sha256=expected_split_sha256
    )

    npz_files: List[Tuple[Path, Optional[List[str]]]] = []
    for rp in replay_paths:
        p = Path(rp)
        if not p.exists():
            raise FileNotFoundError(f"Replay path does not exist: {p}")
        if p.is_dir():
            fixture_names_by_file: Dict[str, List[str]] = {}
            dir_fnames: Optional[List[str]] = None
            mpath = p / "manifest.json"
            if mpath.exists():
                try:
                    md = json.loads(mpath.read_text(encoding="utf-8"))
                    if isinstance(md.get("finger_names"), list):
                        dir_fnames = [str(x) for x in md["finger_names"]]
                    if isinstance(md.get("fixtures"), list):
                        for item in md["fixtures"]:
                            if isinstance(item, dict) and item.get("file") and isinstance(item.get("finger_names"), list):
                                fixture_names_by_file[str(item["file"])] = [str(x) for x in item["finger_names"]]
                except Exception:
                    pass
            found = sorted(p.glob("*.npz"))
            if not found and (p / "episodes").is_dir():
                found = sorted((p / "episodes").glob("*.npz"))
            for nf in found:
                npz_files.append((nf, fixture_names_by_file.get(nf.name, dir_fnames)))
        elif p.suffix == ".npz":
            sibling_hint: Optional[List[str]] = None
            sib_manifest = p.parent / "manifest.json"
            if sib_manifest.exists():
                try:
                    md = json.loads(sib_manifest.read_text(encoding="utf-8"))
                    if isinstance(md.get("finger_names"), list):
                        sibling_hint = [str(x) for x in md["finger_names"]]
                    if isinstance(md.get("fixtures"), list):
                        for item in md["fixtures"]:
                            if (
                                isinstance(item, dict)
                                and str(item.get("file", "")) == p.name
                                and isinstance(item.get("finger_names"), list)
                            ):
                                sibling_hint = [str(x) for x in item["finger_names"]]
                                break
                except Exception:
                    pass
            npz_files.append((p, sibling_hint))
        else:
            raise ValueError(f"Unsupported replay path {p}: expected .npz file or directory")

    if not npz_files:
        raise ValueError(f"No .npz replay files found in {[str(p) for p in replay_paths]}")

    episodes: List[Dict[str, Any]] = []
    for nf, hint_names in npz_files:
        sidecar: Dict[str, Any] = {}
        sidecar_p = nf.with_name(f"{nf.stem}_meta.json")
        if sidecar_p.exists():
            try:
                loaded = json.loads(sidecar_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    sidecar = loaded
            except Exception:
                sidecar = {}

        with np.load(nf, allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"])
            wr = np.array(d["resultant_wrench"])
            met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
            if "active_sensor_names" in d.files:
                fnames = [str(x) for x in d["active_sensor_names"].tolist()]
            elif "finger_names" in d.files:
                fnames = [str(x) for x in d["finger_names"].tolist()]
            elif isinstance(sidecar.get("active_sensor_names"), list):
                fnames = [str(x) for x in sidecar["active_sensor_names"]]
            elif isinstance(sidecar.get("finger_names"), list):
                fnames = [str(x) for x in sidecar["finger_names"]]
            elif hint_names:
                fnames = list(hint_names)
            else:
                raise SensorKeyingError(
                    f"Replay file {nf} lacks sensor/finger names; refusing positional assumption."
                )

        # Fail-closed holdout guard on FULL pre-sliced raw arrays
        full_sha = compute_raw_tactile_sha256(tax, wr)
        if full_sha in holdout_shas:
            raise HoldoutGuardError(
                f"HARD GUARD VIOLATION: {nf} (raw_tactile_sha256={full_sha}) is in untouched_final_holdout!"
            )

        select = list(CANONICAL_2F_SENSOR_NAMES) if (require_index_middle and len(fnames) > 2) else None
        keyed = key_recording_arrays_by_sensor_name(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=fnames,
            contact_metrics=met,
            select_names=select,
            require_index_middle=require_index_middle,
            ctx=str(nf),
        )
        sh = _compute_sensor_health_from_arrays(
            keyed["timestamps_s"],
            keyed["tactile_taxels"],
            keyed["resultant_wrench"],
            keyed["sensor_names"],
            keyed["contact_metrics"],
        )
        episodes.append(
            {
                "timestamps_s": keyed["timestamps_s"],
                "tactile_taxels": keyed["tactile_taxels"],
                "resultant_wrench": keyed["resultant_wrench"],
                "contact_metrics": keyed["contact_metrics"],
                "finger_names": keyed["sensor_names"],
                "raw_hardware_sensor_order": list(fnames),  # preserve real original fixture order!
                "sensor_health": sh,
                "source_metadata": {
                    "mode": SOURCE_MODE_REPLAY,
                    "replay_source": str(nf),
                    "replay_sliced_to_index_middle": bool(select is not None),
                    "fixture_raw_sensor_order": list(fnames),
                    "full_source_raw_tactile_sha256": full_sha,
                },
                "calibration_and_tare_state": {
                    "status": "replay_fixture",
                    "calibrated_at_start": False,
                    "auto_tare_enabled": False,
                    "raw_arrays_untared": True,
                },
            }
        )
    return episodes


# ---------------------------------------------------------------------------
# Main Collection Runner (`python -m paxini_grip.cli collect-native-2f`)
# ---------------------------------------------------------------------------


def _peak_fz_by_sensor_name(wr: np.ndarray, sensor_names: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for idx, name in enumerate(sensor_names):
        if wr.ndim == 3 and idx < wr.shape[1] and wr.shape[0] > 0:
            out[str(name)] = round(float(np.max(np.maximum(wr[:, idx, 2], 0.0))), 3)
        else:
            out[str(name)] = 0.0
    return out


def run_native_2f_collection(
    *,
    out_dir: Optional[Path] = None,
    split_role: str = SPLIT_ROLE_COLLECTION,
    operator: str = DEFAULT_OPERATOR,
    device_id: str = DEFAULT_DEVICE_ID,
    batch_id: str = "",
    bakery: str = "",
    grip: str = "index_middle_pinch",
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = True,
    auto_tare: bool = True,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    seed: int = 42,
    collection_specimens_per_class: int = DEFAULT_COLLECTION_SPECIMENS_PER_CLASS,
    eval_specimens_per_class: int = DEFAULT_EVAL_SPECIMENS_PER_CLASS,
    max_pinches_per_specimen: int = MAX_PINCHES_PER_SPECIMEN,
    require_index_middle: bool = True,
    replay_paths: Optional[Sequence[Path]] = None,
    replay_limit: Optional[int] = None,
    split_manifest_path: Optional[Path] = DEFAULT_SPLIT_MANIFEST_PATH,
    hw_lock_path: Path = DEFAULT_HW_OWNER_LOCK_PATH,
    lsof_runner: Optional[Callable[[str], Tuple[int, str]]] = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> Dict[str, Any]:
    """Run YC's native 2-finger collection workflow in live hardware mode or ``--replay`` mode."""
    if split_role not in VALID_SPLIT_ROLES:
        raise ValueError(f"Invalid split_role={split_role!r}; expected {VALID_SPLIT_ROLES}")

    is_replay = bool(replay_paths)
    run_source_mode = SOURCE_MODE_REPLAY if is_replay else SOURCE_MODE_LIVE

    # B2: Replay MUST pass an explicit --out-dir and NEVER write into the default live directory!
    if is_replay:
        if out_dir is None:
            raise ReplayDirectoryError(
                "Replay mode requires an explicit --out-dir (e.g. --out-dir /tmp/n2f_replay_check). "
                f"Refusing to write replay recordings into default live directory {DEFAULT_NATIVE_2F_OUT_DIR}."
            )
        if _is_default_live_out_dir(Path(out_dir)):
            raise ReplayDirectoryError(
                f"Refusing to write replay recordings into default live directory {out_dir}. "
                "Specify a separate replay directory (e.g. --out-dir /tmp/n2f_replay_check)."
            )
        resolved_out_dir = Path(out_dir)
    else:
        resolved_out_dir = Path(out_dir) if out_dir is not None else DEFAULT_NATIVE_2F_OUT_DIR

    # 1. Hardware contention check & atomic lock BEFORE opening any serial port (live mode only)
    resolved_ports: List[str] = []
    hw_lock: Optional[HardwareOwnerLock] = None
    if not is_replay:
        resolved_ports = check_hardware_contention(
            ports,
            lock_path=hw_lock_path,
            lsof_runner=lsof_runner,
            owner_tag=NATIVE_2F_LOCK_OWNER_TAG,
        )
        hw_lock = HardwareOwnerLock(
            lock_path=hw_lock_path,
            ports=resolved_ports,
            owner_tag=NATIVE_2F_LOCK_OWNER_TAG,
        ).acquire()

    saved_records: List[Dict[str, Any]] = []
    discarded_records: List[Dict[str, Any]] = []

    try:
        store = Native2FCollectionStore(
            out_dir=resolved_out_dir,
            operator=operator,
            device_id=device_id,
            store_mode=run_source_mode,
            seed=seed,
            collection_specimens_per_class=collection_specimens_per_class,
            eval_specimens_per_class=eval_specimens_per_class,
            max_pinches_per_specimen=max_pinches_per_specimen,
        )

        print_fn("\n" + "=" * 96, flush=True)
        print_fn(
            f"PAXINI GRIP — NATIVE TWO-FINGER COLLECTION ({'REPLAY SIMULATION' if is_replay else 'LIVE HARDWARE'} — ZERO MODEL INFERENCE)",
            flush=True,
        )
        print_fn(f"  Output Root  : {store.out_dir} ({'RESUMED' if store.resumed else 'NEW PLAN'})", flush=True)
        print_fn(f"  Split Role   : {split_role} (saved under {store.split_dirs[split_role]})", flush=True)
        print_fn(
            f"  Operator     : {operator} | Device: {device_id} | Source Mode: {run_source_mode}",
            flush=True,
        )
        print_fn(f"  Max Pinches  : {store.max_pinches_per_specimen} accepted pinches per physical specimen", flush=True)
        print_fn("  Training Tag : exclude_from_training=True (no HF upload, no model mutation)", flush=True)
        for warn in store.resume_warnings:
            print_fn(f"  [RESUME WARNING] {warn}", flush=True)
        print_fn("=" * 96, flush=True)

        last_bread_batch = str(batch_id or "")
        last_bread_bakery = str(bakery or "")
        last_neg_batch = ""
        last_neg_source = ""
        last_grip = str(grip or "index_middle_pinch")

        # On resume, pre-fill batch & bakery/source from the in-progress specimen (or most recent matching episode)
        if store.resumed:
            next_slot = store.next_planned_slot(split_role)
            if next_slot is not None:
                in_prog = store.specimen_locked_provenance(next_slot.specimen_id)
                if in_prog is not None:
                    if in_prog.get("ground_truth_kind") == "bread_6class":
                        if not last_bread_batch:
                            last_bread_batch = str(in_prog.get("batch_id") or "")
                        if not last_bread_bakery:
                            last_bread_bakery = str(in_prog.get("bakery") or "")
                    else:
                        if not last_neg_batch:
                            last_neg_batch = str(in_prog.get("batch_id") or "")
                        if not last_neg_source:
                            last_neg_source = str(in_prog.get("bakery") or "")

        def _handle_captured_episode(ep_data: Dict[str, Any]) -> bool:
            nonlocal last_bread_batch, last_bread_bakery, last_neg_batch, last_neg_source, last_grip
            planned = store.next_planned_slot(split_role)
            peak_fz_map = _peak_fz_by_sensor_name(ep_data["resultant_wrench"], ep_data["finger_names"])

            while True:
                action, gt, reason = prompt_native_2f_pinch_review(
                    planned_slot=planned,
                    split_role=split_role,
                    sensor_names=ep_data["finger_names"],
                    sensor_health=ep_data["sensor_health"],
                    peak_fz_by_sensor=peak_fz_map,
                    operator=operator,
                    last_bread_batch_id=last_bread_batch,
                    last_bread_bakery=last_bread_bakery,
                    last_negative_batch_id=last_neg_batch,
                    last_negative_source=last_neg_source,
                    last_grip=last_grip,
                    specimen_provenance_lookup=store.specimen_locked_provenance,
                    input_fn=input_fn,
                    print_fn=print_fn,
                )
                if action == "quit":
                    return True
                if action == "discard":
                    rec = store.record_discarded_pinch(
                        split_role=split_role,
                        planned_specimen_id=(planned.specimen_id if planned else None),
                        planned_pinch_index=(planned.pinch_index if planned else None),
                        reason=str(reason),
                        sensor_names=ep_data["finger_names"],
                        sensor_health=ep_data["sensor_health"],
                        operator=operator,
                    )
                    discarded_records.append(rec)
                    print_fn(
                        f"  [DISCARDED] Recorded redo/discard #{rec['discard_seq']} (reason={rec['reason']!r}). "
                        "Accepted count unchanged.",
                        flush=True,
                    )
                    return False

                assert gt is not None
                try:
                    saved = store.save_accepted_pinch(
                        timestamps_s=ep_data["timestamps_s"],
                        tactile_taxels=ep_data["tactile_taxels"],
                        resultant_wrench=ep_data["resultant_wrench"],
                        finger_names=ep_data["finger_names"],
                        contact_metrics=ep_data.get("contact_metrics"),
                        ground_truth=gt,
                        calibration_and_tare_state=ep_data["calibration_and_tare_state"],
                        sensor_health=ep_data["sensor_health"],
                        source_metadata=ep_data["source_metadata"],
                        device_id=device_id,
                        require_index_middle=require_index_middle,
                        source_mode=run_source_mode,
                        raw_hardware_sensor_order_override=ep_data.get("raw_hardware_sensor_order"),
                    )
                except (
                    SpecimenConsistencyError,
                    MaxPinchesExceededError,
                    SplitSeparationError,
                    GroundTruthRequiredError,
                ) as exc:
                    print_fn(f"  [REFUSED] {exc}", flush=True)
                    print_fn("  Please redo label entry ('a') or discard this pinch ('r').", flush=True)
                    continue

                if gt.ground_truth_kind == "bread_6class":
                    last_bread_batch = gt.batch_id
                    last_bread_bakery = gt.bakery
                else:
                    last_neg_batch = gt.batch_id
                    last_neg_source = gt.bakery
                last_grip = gt.grip
                saved_records.append(saved)
                pinch_desc = (
                    f"accepted {saved['accepted_pinch_number']}/{store.max_pinches_per_specimen}, pinch #{saved['pinch_index']}"
                    if saved["pinch_index"] != saved["accepted_pinch_number"]
                    else f"pinch {saved['pinch_index']}/{store.max_pinches_per_specimen}"
                )
                print_fn(
                    f"  [SAVED {saved['episode_id']}] specimen={saved['physical_specimen_id']} "
                    f"({pinch_desc}) | "
                    f"gt={saved['ground_truth_label']}"
                    + (f":{saved['negative_category']}" if saved["negative_category"] else "")
                    + f" | view={saved['view_type']} | file={saved['npz_path']}",
                    flush=True,
                )
                return False

        if is_replay:
            replay_eps = load_native_2f_replay_episodes(
                [Path(p) for p in (replay_paths or ())],
                split_manifest_path=split_manifest_path,
                require_index_middle=require_index_middle,
            )
            if replay_limit is not None and replay_limit > 0:
                replay_eps = replay_eps[: int(replay_limit)]
            print_fn(f"[REPLAY] Loaded {len(replay_eps)} verified recording(s) for hardware-free flow.", flush=True)
            for ep_data in replay_eps:
                planned = store.next_planned_slot(split_role)
                print_fn(_format_planned_slot_banner(planned, split_role=split_role, store=store), flush=True)
                should_quit = _handle_captured_episode(ep_data)
                if should_quit:
                    break
        else:
            workers = []
            try:
                workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(
                    resolved_ports, baud, calibrate
                )
                all_names = [n for n, _ in finger_specs]
                canonical_sensor_order(
                    all_names,
                    require_index_middle=require_index_middle,
                    ctx="live_hardware_startup",
                )
                coords_by_name: Dict[str, np.ndarray] = {}
                for name, _ in finger_specs:
                    coords, part_lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
                    coords_by_name[name] = coords
                    _ = compute_dome_normals(coords)
                    print_fn(f"  - {name}: {n_pts_by_name[name]} pts -> {part_lbl}", flush=True)

                tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
                capture_buf = LivePinchCaptureBuffer(
                    all_names,
                    pre_contact_frames=16,
                    release_debounce_s=0.15,
                    max_contact_s=4.5,
                    hold_abort_s=5.5,
                )
                awaiting_full_release = False
                full_release_since: Optional[float] = None
                was_active: Dict[str, bool] = {n: False for n in all_names}
                last_seqs = [-1] * len(workers)
                t0 = time.monotonic()

                print_fn(
                    f"\n[LIVE] Hardware lock acquired: {hw_lock_path}\n"
                    f"       Active sensors        : {', '.join(all_names)} (keyed strictly by name)\n"
                    "       Pinch 1-2 s, full release, ~2 s open hand between pinches.",
                    flush=True,
                )
                planned = store.next_planned_slot(split_role)
                print_fn(_format_planned_slot_banner(planned, split_role=split_role, store=store), flush=True)

                while True:
                    snaps = [w.snapshot() for w in workers]
                    if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                        time.sleep(0.004)
                        continue
                    last_seqs = [s[0] for s in snaps]
                    t_now = time.monotonic() - t0

                    currently_active: List[str] = []
                    row_raw_tax: List[List[Tuple[int, int, int]]] = []
                    row_raw_wr: List[Tuple[float, float, float]] = []
                    row_tared_met: List[Tuple[float, float, float]] = []

                    for name, _ in finger_specs:
                        w, raw_mod = finger_binding[name]
                        _, forces, dist = snaps[w.board_idx]
                        rfx, rfy, rfz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                        pts = dist.get(raw_mod, [])
                        fx, fy, fz = tare_tracker.apply(
                            name,
                            rfx,
                            rfy,
                            rfz,
                            t_now,
                            in_contact=(
                                capture_buf.in_contact
                                or capture_buf.hold_aborted
                                or awaiting_full_release
                                or was_active[name]
                            ),
                        )
                        is_active = is_fingertip_contact(
                            fz,
                            pts,
                            threshold_n=threshold_n,
                            threshold_lsb=threshold_lsb,
                            holding=was_active[name],
                            relaxed=False,
                        )
                        if is_active:
                            currently_active.append(name)
                        m = compute_contact_metrics(
                            coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name]
                        )
                        was_active[name] = is_active

                        row_raw_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
                        row_raw_wr.append((float(rfx), float(rfy), float(rfz)))
                        row_tared_met.append((float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"])))

                    if awaiting_full_release:
                        if currently_active:
                            full_release_since = None
                        else:
                            if full_release_since is None:
                                full_release_since = t_now
                            elif (t_now - full_release_since) >= 0.12:
                                awaiting_full_release = False
                                full_release_since = None
                                capture_buf.reset_for_next_pinch()
                                planned = store.next_planned_slot(split_role)
                                print_fn(
                                    _format_planned_slot_banner(planned, split_role=split_role, store=store),
                                    flush=True,
                                )
                        continue

                    buf_status, completed = capture_buf.push_frame(
                        t_now=t_now,
                        raw_taxels=row_raw_tax,
                        raw_wrench=row_raw_wr,
                        tared_metrics=row_tared_met,
                        any_contact=bool(currently_active),
                    )
                    if buf_status == "aborted_hold":
                        print_fn(
                            "\n  [ABORT] Contact held >= 5.5 s — release all fingers before retrying.",
                            flush=True,
                        )
                        continue
                    if buf_status == "released_after_abort":
                        print_fn("  [READY] Hand released — ready for next pinch.", flush=True)
                        continue
                    if buf_status != "completed" or completed is None:
                        continue

                    ts_arr = completed["timestamps_s"]
                    tax_arr = completed["tactile_taxels"]
                    wr_arr = completed["resultant_wrench"]
                    met_arr = completed["contact_metrics"]

                    ep_check = extract_episode_tensors(
                        ts_arr, tax_arr, wr_arr, met_arr, finger_names=all_names
                    )
                    guard = evaluate_bag_entry_guard(
                        ep_check,
                        min_duration_s=0.28,
                        min_peak_fz_n=max(0.60, threshold_n),
                        min_active_taxels=2,
                        min_active_fingers=1,
                        action_type="squeeze",
                    )
                    if not guard.accepted:
                        print_fn(f"  [CONTACT GUARD] Ignored accidental brush: {guard.reason}", flush=True)
                        continue

                    faults = tuple(sorted({f for w in workers for f in w.snapshot_faults()}))
                    sh = _compute_sensor_health_from_arrays(
                        ts_arr, tax_arr, wr_arr, all_names, met_arr, sensor_faults=faults
                    )
                    ep_data = {
                        "timestamps_s": ts_arr,
                        "tactile_taxels": tax_arr,
                        "resultant_wrench": wr_arr,
                        "contact_metrics": met_arr,
                        "finger_names": all_names,
                        "raw_hardware_sensor_order": list(all_names),
                        "sensor_health": sh,
                        "source_metadata": {
                            "mode": SOURCE_MODE_LIVE,
                            "live_ports": list(resolved_ports),
                            "baud": int(baud),
                        },
                        "calibration_and_tare_state": {
                            "status": (
                                "worker_parity_contact_plus_release_tail_raw_arrays_plus_tared_metrics"
                                if auto_tare
                                else "worker_parity_contact_plus_release_tail_raw_arrays_no_auto_tare"
                            ),
                            "calibrated_at_start": bool(calibrate),
                            "auto_tare_enabled": bool(auto_tare),
                            "raw_arrays_untared": True,
                            "contact_metrics_tared": bool(auto_tare),
                            "window_contract": "contact_plus_0.15s_release_tail",
                            "post_release_frames": int(completed["post_release_frames"]),
                            "truncated_at_max_duration": bool(completed["truncated_at_max_duration"]),
                            "pre_contact_qc": dict(completed["pre_contact_qc"]),
                        },
                    }
                    should_quit = _handle_captured_episode(ep_data)
                    if should_quit:
                        break
                    last_seqs = [w.snapshot()[0] for w in workers]
                    awaiting_full_release = True
                    full_release_since = None
            except KeyboardInterrupt:
                print_fn("\n[LIVE] Stopped cleanly by operator.", flush=True)
            finally:
                for w in workers:
                    try:
                        w.close()
                    except Exception:
                        pass

        return {
            "out_dir": str(store.out_dir),
            "plan_manifest": str(store.plan_manifest_path),
            "split_role": split_role,
            "split_manifest": str(store.split_manifest_paths[split_role]),
            "store_mode": store.store_mode,
            "resumed": store.resumed,
            "resume_warnings": list(store.resume_warnings),
            "saved_count": len(saved_records),
            "discarded_count": len(discarded_records),
            "total_accepted_in_split": store.total_accepted(split_role),
            "saved_episodes": saved_records,
            "discarded_pinches": discarded_records,
        }
    finally:
        if hw_lock is not None:
            hw_lock.release()
