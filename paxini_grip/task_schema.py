"""Orthogonal Task-Scoped Classification & Ground-Truth Schema (Section 4).

Defines the canonical, strictly orthogonal multi-property ground-truth data model and
per-task registry for PAXINI tactile perception:

  1. **Orthogonal Ground-Truth Fields** (a single physical specimen may possess multiple
     independently verified properties simultaneously):
       - ``product_identity``: SKU / object identity (legacy Gen-3 classes such as
         ``flaky_croissant``, ``stale_baguette``, ``fresh_soft_bun``, ``pretzel``,
         ``raw_dough``, ``fake_foam``, ``water_bottle`` plus factory SKUs such as
         ``white_sandwich_bread``, ``brioche_bun``, or new SKUs).
       - ``freshness``: ``verified_fresh`` | ``verified_stale``.
       - ``proofing_condition``: ``verified_underproofed`` | ``verified_overproofed``
         | ``verified_normal_proof``.
       - ``texture_firmness``: ``verified_soft`` | ``verified_firm``.
       - ``physical_properties``: extensible mapping of independently measured physical
         quantities (e.g. ``mass_g``, ``moisture_pct``, ``durometer``, ``bake_temp_c``).

  2. **Fail-Closed Missing / Unknown Discipline & Anti-Inference Guard**:
       - Missing or unknown labels remain explicitly ``None`` (NEVER coerced into a
         fake categorical class).
       - Model predictions and inferred labels are strictly forbidden as ground truth
         (``model_prediction``, ``inferred``, ``predicted``, ``pseudo_label``, etc.
         raise ``GroundTruthViolationError``).
       - Having ``product_identity`` NEVER auto-populates ``freshness``,
         ``proofing_condition``, or ``texture_firmness``.

  3. **Phase-1 Active & Gated Task Registry**:
       - Active Phase-1 tasks: ``product_identity`` (preserving untouched legacy Gen-3
         ``models/paper_bag_tacnet.npz`` baseline) and independent ``freshness``.
       - Gated tasks: ``proofing_condition`` and ``texture_firmness`` (plus extensible
         future tasks), gated behind explicit minimum independently labelled unique
         physical specimen count thresholds, returning fail-closed ``INSUFFICIENT_DATA``
         until met.
       - Strictly disjoint vocabularies: NEVER combine product identity and condition
         labels into a single mutually exclusive softmax.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

TASK_SCHEMA_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class GroundTruthViolationError(ValueError):
    """Raised when ground-truth integrity or the anti-inference invariant is violated."""


class TaskVocabularyError(ValueError):
    """Raised when a label or model class list violates a task's isolated vocabulary."""


class UnknownTaskError(KeyError):
    """Raised when referencing an unregistered classification task."""


# ---------------------------------------------------------------------------
# Task Names & Mutually Disjoint Canonical Vocabularies
# ---------------------------------------------------------------------------


class TaskName(str, Enum):
    """Canonical Phase-1 + gated tactile classification tasks."""

    PRODUCT_IDENTITY = "product_identity"
    FRESHNESS = "freshness"
    PROOFING_CONDITION = "proofing_condition"
    TEXTURE_FIRMNESS = "texture_firmness"


CANONICAL_TASK_NAMES: Tuple[str, ...] = tuple(m.value for m in TaskName)

GROUND_TRUTH_FIELD_NAMES: Tuple[str, ...] = (
    "product_identity",
    "freshness",
    "proofing_condition",
    "texture_firmness",
    "physical_properties",
)

# Closed, mutually disjoint condition vocabularies
FRESHNESS_LABELS: Tuple[str, ...] = (
    "verified_fresh",
    "verified_stale",
)

PROOFING_CONDITION_LABELS: Tuple[str, ...] = (
    "verified_underproofed",
    "verified_overproofed",
    "verified_normal_proof",
)

TEXTURE_FIRMNESS_LABELS: Tuple[str, ...] = (
    "verified_soft",
    "verified_firm",
)

CONDITION_TASK_VOCABULARIES: Dict[str, Tuple[str, ...]] = {
    TaskName.FRESHNESS.value: FRESHNESS_LABELS,
    TaskName.PROOFING_CONDITION.value: PROOFING_CONDITION_LABELS,
    TaskName.TEXTURE_FIRMNESS.value: TEXTURE_FIRMNESS_LABELS,
}

ALL_CONDITION_LABELS: frozenset[str] = frozenset(
    FRESHNESS_LABELS + PROOFING_CONDITION_LABELS + TEXTURE_FIRMNESS_LABELS
)

# Legacy Gen-3 product_identity baseline classes (models/paper_bag_tacnet.npz)
LEGACY_GEN3_PRODUCT_IDENTITIES: Tuple[str, ...] = (
    "flaky_croissant",
    "raw_dough",
    "stale_baguette",
    "fresh_soft_bun",
    "fake_foam",
    "pretzel",
    "water_bottle",
)

# Known product identities (legacy Gen-3 + factory SKUs); extensible to new non-condition SKUs
KNOWN_PRODUCT_IDENTITIES: frozenset[str] = frozenset(
    LEGACY_GEN3_PRODUCT_IDENTITIES
    + (
        "baguette",
        "toast",
        "croissant",
        "human_hand",
        "white_sandwich_bread",
        "wholemeal_sandwich_bread",
        "brioche_bun",
        "burger_bun",
        "banh_mi",
        "sourdough_loaf",
        "ciabatta",
        "dinner_roll",
    )
)

# Tokens representing missing / unknown ground truth (NEVER coerced into a training class)
MISSING_LABEL_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "null",
        "unknown",
        "unlabelled",
        "unlabeled",
        "unknown_unlabelled",
        "unspecified",
        "missing",
        "na",
        "n/a",
    }
)

# ---------------------------------------------------------------------------
# Anti-Inference Guard & Label Sources
# ---------------------------------------------------------------------------

VALID_LABEL_SOURCES: frozenset[str] = frozenset(
    {
        "human_worker_verified",
        "qa_supervisor",
        "independent_batch_verification",
        "supervisor_verification",
        "lab_reference_test",
        "preassigned_task_schedule",
        "human_confirmed",
        "human_corrected",
        "labeled_collection",
        "expert_audit",
        "qa_ground_truth",
        "legacy_import",
        "cross_modal_vlm_agreed",
        "cross_modal_teacher",
        "silver_verified",
        "unlabelled",
    }
)

FORBIDDEN_LABEL_SOURCES: frozenset[str] = frozenset(
    {
        "model_prediction",
        "model_predictions",
        "model",
        "model_output",
        "model_inferred",
        "prediction",
        "predicted",
        "inferred",
        "inferred_label",
        "inferred_from_model",
        "inferred_from_product",
        "self_training",
        "self_label",
        "pseudo_label",
        "pseudolabel",
        "auto_label",
        "auto_model",
        "online_learning",
        "classifier_output",
    }
)

_FORBIDDEN_SOURCE_PREFIXES: Tuple[str, ...] = (
    "model_",
    "model",
    "inferred",
    "predicted",
    "pseudo_",
    "pseudolabel",
    "auto_label",
    "self_label",
    "self_train",
)

_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PROP_KEY_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")


def normalize_slug(text: str) -> str:
    """Normalize an identifier into lowercase snake_case."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(text).strip().lower())
    return s.strip("_")


def is_missing_label(value: Any) -> bool:
    """Return True if ``value`` represents a missing/unknown label."""
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in MISSING_LABEL_TOKENS


def normalize_optional_label(value: Any) -> Optional[str]:
    """Return normalized lowercase slug or ``None`` if missing/unknown.

    NEVER coerces missing/unknown values into a fake class string.
    """
    if is_missing_label(value):
        return None
    slug = normalize_slug(str(value))
    if slug in MISSING_LABEL_TOKENS:
        return None
    return slug


def validate_label_source(
    source: Optional[str],
    *,
    allow_unlabelled: bool = True,
) -> str:
    """Validate ground-truth ``label_source`` fail-closed against the anti-inference guard.

    Explicitly rejects any source claiming ``model_prediction``, ``inferred``,
    ``predicted``, ``pseudo_label``, or unknown provenance.
    """
    if source is None or not str(source).strip():
        if allow_unlabelled:
            return "unlabelled"
        raise GroundTruthViolationError(
            "label_source is required for verified ground truth (cannot be empty or missing)."
        )
    norm = normalize_slug(str(source))
    if norm in FORBIDDEN_LABEL_SOURCES or any(norm.startswith(p) for p in _FORBIDDEN_SOURCE_PREFIXES):
        raise GroundTruthViolationError(
            f"Forbidden label_source={source!r}: model predictions or inferred values MUST NEVER "
            "be used to populate ground truth."
        )
    if norm in ("unlabelled", "unlabeled", "unknown", "none"):
        if not allow_unlabelled:
            raise GroundTruthViolationError(
                f"label_source={source!r} is not permitted when verified ground-truth labels are supplied."
            )
        return "unlabelled"
    if norm not in VALID_LABEL_SOURCES:
        raise GroundTruthViolationError(
            f"Unknown label_source={source!r}; expected one of {sorted(VALID_LABEL_SOURCES)}."
        )
    return norm


def validate_physical_properties(
    props: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Validate independently measured physical properties without conflating categorical labels.

    Supports finite numeric values (``mass_g: 64.5``), booleans, short measurement strings
    (e.g. instrument notes), or structured ``{"value": <finite float>, "unit": "<unit>"}``
    mappings. Rejects NaN/Inf and rejects attempts to smuggle model predictions.
    """
    if props is None:
        return {}
    if not isinstance(props, Mapping):
        raise GroundTruthViolationError(
            f"physical_properties must be a mapping, got {type(props).__name__}."
        )
    cleaned: Dict[str, Any] = {}
    for raw_k, val in props.items():
        key = str(raw_k).strip()
        if not _PROP_KEY_RE.match(key):
            raise GroundTruthViolationError(f"Invalid physical property key: {raw_k!r}")
        low_k = key.lower()
        if low_k in ("model_prediction", "predicted_class", "prediction", "inferred_label"):
            raise GroundTruthViolationError(
                f"physical_properties cannot contain model prediction key {key!r}."
            )
        if val is None:
            continue
        if isinstance(val, bool):
            cleaned[key] = val
        elif isinstance(val, (int, float)):
            fval = float(val)
            if not math.isfinite(fval):
                raise GroundTruthViolationError(
                    f"physical_properties[{key!r}] must be finite, got {val!r}."
                )
            cleaned[key] = int(val) if isinstance(val, int) else fval
        elif isinstance(val, Mapping):
            sub = dict(val)
            if "value" in sub and isinstance(sub["value"], (int, float)) and not isinstance(sub["value"], bool):
                if not math.isfinite(float(sub["value"])):
                    raise GroundTruthViolationError(
                        f"physical_properties[{key!r}]['value'] must be finite, got {sub['value']!r}."
                    )
            if "source" in sub:
                validate_label_source(str(sub["source"]), allow_unlabelled=False)
            cleaned[key] = sub
        elif isinstance(val, str):
            s = val.strip()
            if s:
                cleaned[key] = s
        else:
            raise GroundTruthViolationError(
                f"Unsupported value type for physical_properties[{key!r}]: {type(val).__name__}."
            )
    return cleaned


# ---------------------------------------------------------------------------
# Task Definition, Data Gate & Extensible Task Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskDataGateConfig:
    """Minimum independently labelled unique physical specimen thresholds for a task."""

    min_unique_specimens_total: int = 8
    min_unique_specimens_per_class: int = 4
    min_classes_meeting_threshold: int = 2

    def __post_init__(self) -> None:
        if self.min_unique_specimens_total < 2:
            raise ValueError("min_unique_specimens_total must be >= 2")
        if self.min_unique_specimens_per_class < 1:
            raise ValueError("min_unique_specimens_per_class must be >= 1")
        if self.min_classes_meeting_threshold < 2:
            raise ValueError("min_classes_meeting_threshold must be >= 2")

    def to_dict(self) -> Dict[str, int]:
        return {
            "min_unique_specimens_total": int(self.min_unique_specimens_total),
            "min_unique_specimens_per_class": int(self.min_unique_specimens_per_class),
            "min_classes_meeting_threshold": int(self.min_classes_meeting_threshold),
        }


@dataclass(frozen=True)
class TaskDefinition:
    """Immutable specification of one orthogonal classification task."""

    name: str
    field_name: str
    phase_enabled: bool
    gated: bool
    closed_vocabulary: Optional[Tuple[str, ...]] = None
    data_gate: TaskDataGateConfig = field(default_factory=TaskDataGateConfig)
    legacy_baseline_model_path: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        norm = normalize_slug(self.name)
        if not norm or not _SLUG_RE.match(norm):
            raise ValueError(f"Invalid task name: {self.name!r}")
        object.__setattr__(self, "name", norm)
        object.__setattr__(self, "field_name", normalize_slug(self.field_name or norm))
        if self.closed_vocabulary is not None:
            vocab = tuple(normalize_slug(c) for c in self.closed_vocabulary)
            if len(set(vocab)) < 2:
                raise ValueError(f"Task {norm!r} closed_vocabulary must contain at least 2 distinct labels")
            object.__setattr__(self, "closed_vocabulary", vocab)

    def validate_label(
        self,
        label: Any,
        *,
        allow_none: bool = False,
        forbidden_labels: Optional[Iterable[str]] = None,
    ) -> Optional[str]:
        """Validate a single label against this task's isolated vocabulary."""
        norm = normalize_optional_label(label)
        if norm is None:
            if allow_none:
                return None
            raise TaskVocabularyError(
                f"Task {self.name!r} received missing/unknown label {label!r}; "
                "missing labels MUST remain None and cannot be coerced into a class."
            )
        if self.closed_vocabulary is not None:
            if norm not in self.closed_vocabulary:
                raise TaskVocabularyError(
                    f"Label {label!r} (normalized {norm!r}) is NOT valid for task {self.name!r}; "
                    f"allowed vocabulary: {list(self.closed_vocabulary)}."
                )
            return norm

        # Open/extensible SKU vocabulary (e.g. product_identity):
        # Strictly forbid ANY condition label, `verified_*` token, or other closed task vocabulary.
        extra_forbidden = set(forbidden_labels or ())
        if norm in ALL_CONDITION_LABELS or norm in extra_forbidden or norm.startswith("verified_"):
            raise TaskVocabularyError(
                f"Condition/cross-task label {label!r} is strictly forbidden in task {self.name!r}; "
                "product identity and condition tasks must remain strictly isolated."
            )
        if not _SLUG_RE.match(norm):
            raise TaskVocabularyError(
                f"Invalid label slug {label!r} for task {self.name!r}."
            )
        return norm

    def validate_vocabulary(
        self,
        class_names: Sequence[str],
        *,
        forbidden_labels: Optional[Iterable[str]] = None,
    ) -> Tuple[str, ...]:
        """Validate an entire classifier class list against this task's vocabulary."""
        if not class_names or len(class_names) < 2:
            raise TaskVocabularyError(
                f"Task {self.name!r} classifier must declare at least 2 classes, got {list(class_names or ())}."
            )
        validated: List[str] = []
        seen: Set[str] = set()
        for raw in class_names:
            lbl = self.validate_label(raw, allow_none=False, forbidden_labels=forbidden_labels)
            assert lbl is not None
            if lbl in seen:
                raise TaskVocabularyError(
                    f"Duplicate class {lbl!r} in vocabulary for task {self.name!r}."
                )
            seen.add(lbl)
            validated.append(lbl)
        return tuple(validated)


@dataclass(frozen=True)
class TaskDataGateResult:
    """Fail-closed result of evaluating a task's minimum unique specimen gate."""

    task_name: str
    status: str  # "READY" | "INSUFFICIENT_DATA"
    passed: bool
    unique_specimens_total: int
    unique_specimens_by_class: Dict[str, int]
    eligible_classes: Tuple[str, ...]
    reasons: Tuple[str, ...]
    gate_config: TaskDataGateConfig

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "status": self.status,
            "passed": bool(self.passed),
            "unique_specimens_total": int(self.unique_specimens_total),
            "unique_specimens_by_class": dict(self.unique_specimens_by_class),
            "eligible_classes": list(self.eligible_classes),
            "reasons": list(self.reasons),
            "gate_config": self.gate_config.to_dict(),
        }


class TaskRegistry:
    """Registry of orthogonal, isolated tactile classification tasks (extensible)."""

    def __init__(self, tasks: Sequence[TaskDefinition] = ()):
        self._tasks: Dict[str, TaskDefinition] = {}
        for t in tasks:
            self.register(t)

    def register(self, task_def: TaskDefinition) -> None:
        """Register a task while verifying vocabulary disjointness against all existing tasks."""
        if task_def.name in self._tasks:
            raise ValueError(f"Task {task_def.name!r} is already registered.")
        if task_def.closed_vocabulary is not None:
            new_vocab = set(task_def.closed_vocabulary)
            for existing in self._tasks.values():
                if existing.closed_vocabulary is not None:
                    overlap = sorted(new_vocab & set(existing.closed_vocabulary))
                    if overlap:
                        raise TaskVocabularyError(
                            f"Cannot register task {task_def.name!r}: vocabulary {overlap} "
                            f"overlaps with existing task {existing.name!r}."
                        )
        self._tasks[task_def.name] = task_def

    def get(self, task_name: Union[str, TaskName]) -> TaskDefinition:
        key = task_name.value if isinstance(task_name, TaskName) else normalize_slug(str(task_name))
        if key not in self._tasks:
            raise UnknownTaskError(
                f"Unknown task {task_name!r}; registered tasks: {sorted(self._tasks.keys())}."
            )
        return self._tasks[key]

    def has(self, task_name: Union[str, TaskName]) -> bool:
        key = task_name.value if isinstance(task_name, TaskName) else normalize_slug(str(task_name))
        return key in self._tasks

    def list_tasks(self) -> Tuple[str, ...]:
        return tuple(self._tasks.keys())

    def active_phase1_tasks(self) -> Tuple[str, ...]:
        return tuple(name for name, td in self._tasks.items() if td.phase_enabled)

    def gated_tasks(self) -> Tuple[str, ...]:
        return tuple(name for name, td in self._tasks.items() if td.gated and not td.phase_enabled)

    def _other_closed_labels(self, exclude_task: str) -> Set[str]:
        out: Set[str] = set()
        for name, td in self._tasks.items():
            if name != exclude_task and td.closed_vocabulary is not None:
                out.update(td.closed_vocabulary)
        return out

    def validate_label(
        self,
        task_name: Union[str, TaskName],
        label: Any,
        *,
        allow_none: bool = False,
    ) -> Optional[str]:
        td = self.get(task_name)
        return td.validate_label(
            label,
            allow_none=allow_none,
            forbidden_labels=self._other_closed_labels(td.name),
        )

    def validate_vocabulary(
        self,
        task_name: Union[str, TaskName],
        class_names: Sequence[str],
    ) -> Tuple[str, ...]:
        td = self.get(task_name)
        return td.validate_vocabulary(
            class_names,
            forbidden_labels=self._other_closed_labels(td.name),
        )

    def infer_task_for_legacy_label(self, raw_label: Any) -> Optional[Tuple[str, str]]:
        """Deterministically route a single flat legacy label to its exact orthogonal task.

        Returns ``(task_name, canonical_label)`` or ``None`` if the label is missing/unknown.
        NEVER populates any second orthogonal field by guessing!
        """
        norm = normalize_optional_label(raw_label)
        if norm is None:
            return None
        for task_name, vocab in CONDITION_TASK_VOCABULARIES.items():
            if norm in vocab:
                return task_name, norm
        # Check any custom registered closed-vocabulary tasks
        for name, td in self._tasks.items():
            if td.closed_vocabulary is not None and norm in td.closed_vocabulary:
                return name, norm
        # Otherwise, if not a verified_* condition token, route to product_identity
        if not norm.startswith("verified_") and _SLUG_RE.match(norm):
            return TaskName.PRODUCT_IDENTITY.value, norm
        return None


def build_default_task_registry() -> TaskRegistry:
    """Construct the canonical Phase-1 + gated task registry."""
    return TaskRegistry(
        (
            TaskDefinition(
                name=TaskName.PRODUCT_IDENTITY.value,
                field_name="product_identity",
                phase_enabled=True,
                gated=False,
                closed_vocabulary=None,
                data_gate=TaskDataGateConfig(
                    min_unique_specimens_total=6,
                    min_unique_specimens_per_class=2,
                    min_classes_meeting_threshold=2,
                ),
                legacy_baseline_model_path="models/paper_bag_tacnet.npz",
                description="Product/SKU identity classifier preserving legacy Gen-3 paper_bag_tacnet.npz baseline.",
            ),
            TaskDefinition(
                name=TaskName.FRESHNESS.value,
                field_name="freshness",
                phase_enabled=True,
                gated=True,
                closed_vocabulary=FRESHNESS_LABELS,
                data_gate=TaskDataGateConfig(
                    min_unique_specimens_total=8,
                    min_unique_specimens_per_class=4,
                    min_classes_meeting_threshold=2,
                ),
                legacy_baseline_model_path=None,
                description="Independent freshness classifier trained solely on verified freshness physical specimens.",
            ),
            TaskDefinition(
                name=TaskName.PROOFING_CONDITION.value,
                field_name="proofing_condition",
                phase_enabled=False,
                gated=True,
                closed_vocabulary=PROOFING_CONDITION_LABELS,
                data_gate=TaskDataGateConfig(
                    min_unique_specimens_total=20,
                    min_unique_specimens_per_class=10,
                    min_classes_meeting_threshold=2,
                ),
                legacy_baseline_model_path=None,
                description="Gated proofing condition classifier (unlocked only once unique specimen thresholds are met).",
            ),
            TaskDefinition(
                name=TaskName.TEXTURE_FIRMNESS.value,
                field_name="texture_firmness",
                phase_enabled=False,
                gated=True,
                closed_vocabulary=TEXTURE_FIRMNESS_LABELS,
                data_gate=TaskDataGateConfig(
                    min_unique_specimens_total=20,
                    min_unique_specimens_per_class=10,
                    min_classes_meeting_threshold=2,
                ),
                legacy_baseline_model_path=None,
                description="Gated texture/firmness classifier (unlocked only once unique specimen thresholds are met).",
            ),
        )
    )


DEFAULT_TASK_REGISTRY: TaskRegistry = build_default_task_registry()


# ---------------------------------------------------------------------------
# Orthogonal Multi-Property Ground-Truth Container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecimenGroundTruth:
    """Orthogonal multi-property ground truth for a single physical recording.

    Any combination of ``product_identity``, ``freshness``, ``proofing_condition``,
    ``texture_firmness``, and ``physical_properties`` may be populated simultaneously,
    while unverified fields MUST remain explicitly ``None`` (or ``{}`` for measurements).
    """

    product_identity: Optional[str] = None
    freshness: Optional[str] = None
    proofing_condition: Optional[str] = None
    texture_firmness: Optional[str] = None
    physical_properties: Dict[str, Any] = field(default_factory=dict)
    label_source: str = "unlabelled"
    extra_task_labels: Dict[str, Optional[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prod = DEFAULT_TASK_REGISTRY.validate_label(
            TaskName.PRODUCT_IDENTITY, self.product_identity, allow_none=True
        )
        fresh = DEFAULT_TASK_REGISTRY.validate_label(
            TaskName.FRESHNESS, self.freshness, allow_none=True
        )
        proof = DEFAULT_TASK_REGISTRY.validate_label(
            TaskName.PROOFING_CONDITION, self.proofing_condition, allow_none=True
        )
        tex = DEFAULT_TASK_REGISTRY.validate_label(
            TaskName.TEXTURE_FIRMNESS, self.texture_firmness, allow_none=True
        )
        props = validate_physical_properties(self.physical_properties)
        extras: Dict[str, Optional[str]] = {}
        for k, v in dict(self.extra_task_labels or {}).items():
            extras[normalize_slug(k)] = normalize_optional_label(v)

        has_any_label = any(
            x is not None for x in (prod, fresh, proof, tex, *extras.values())
        ) or bool(props)

        # Fail-closed anti-inference guard on label_source
        validated_source = validate_label_source(
            self.label_source,
            allow_unlabelled=not has_any_label,
        )

        object.__setattr__(self, "product_identity", prod)
        object.__setattr__(self, "freshness", fresh)
        object.__setattr__(self, "proofing_condition", proof)
        object.__setattr__(self, "texture_firmness", tex)
        object.__setattr__(self, "physical_properties", props)
        object.__setattr__(self, "label_source", validated_source)
        object.__setattr__(self, "extra_task_labels", extras)

    def missing_label_indicators(self) -> Dict[str, bool]:
        """Explicit per-field missing/unknown indicator map (True == missing/unknown)."""
        indicators = {
            "product_identity": self.product_identity is None,
            "freshness": self.freshness is None,
            "proofing_condition": self.proofing_condition is None,
            "texture_firmness": self.texture_firmness is None,
            "physical_properties": len(self.physical_properties) == 0,
        }
        for k, v in self.extra_task_labels.items():
            indicators[k] = v is None
        return indicators

    def label_for_task(self, task_name: Union[str, TaskName]) -> Optional[str]:
        """Return the independently verified label for ``task_name``, or ``None`` if missing."""
        key = task_name.value if isinstance(task_name, TaskName) else normalize_slug(str(task_name))
        if key == TaskName.PRODUCT_IDENTITY.value:
            return self.product_identity
        if key == TaskName.FRESHNESS.value:
            return self.freshness
        if key == TaskName.PROOFING_CONDITION.value:
            return self.proofing_condition
        if key == TaskName.TEXTURE_FIRMNESS.value:
            return self.texture_firmness
        return self.extra_task_labels.get(key)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "product_identity": self.product_identity,
            "freshness": self.freshness,
            "proofing_condition": self.proofing_condition,
            "texture_firmness": self.texture_firmness,
            "physical_properties": dict(self.physical_properties),
            "label_source": self.label_source,
            "missing_label_indicators": self.missing_label_indicators(),
        }
        if self.extra_task_labels:
            out["extra_task_labels"] = dict(self.extra_task_labels)
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SpecimenGroundTruth":
        return cls(
            product_identity=raw.get("product_identity"),
            freshness=raw.get("freshness"),
            proofing_condition=raw.get("proofing_condition"),
            texture_firmness=raw.get("texture_firmness"),
            physical_properties=dict(raw.get("physical_properties") or {}),
            label_source=str(raw.get("label_source") or "unlabelled"),
            extra_task_labels=dict(raw.get("extra_task_labels") or {}),
        )


# ---------------------------------------------------------------------------
# Per-Task Data Gating (Unique Independently Labelled Physical Specimens)
# ---------------------------------------------------------------------------


def evaluate_task_data_gate(
    task_name: Union[str, TaskName],
    eligible_records: Sequence[Mapping[str, Any]],
    *,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    gate_config: Optional[TaskDataGateConfig] = None,
) -> TaskDataGateResult:
    """Evaluate whether a task meets its minimum unique physical specimen thresholds.

    Counts unique ``physical_specimen_id``s per class strictly from task-eligible
    records. Fails closed with ``status="INSUFFICIENT_DATA"`` until BOTH:
      1. Total unique independently labelled physical specimens >= ``min_unique_specimens_total``
      2. At least ``min_classes_meeting_threshold`` classes each have >= ``min_unique_specimens_per_class``
         unique physical specimens.
    """
    task_def = registry.get(task_name)
    cfg = gate_config or task_def.data_gate

    specimens_by_class: Dict[str, Set[str]] = defaultdict(set)
    all_specimens: Set[str] = set()

    for rec in eligible_records:
        # Honor precomputed per-task eligibility if attached
        elig_map = rec.get("training_eligibility_by_task")
        if isinstance(elig_map, Mapping) and task_def.name in elig_map:
            entry = elig_map[task_def.name]
            if isinstance(entry, Mapping) and not bool(entry.get("eligible", False)):
                continue
        else:
            # Defensive fail-closed checks for direct callers passing raw dicts without precomputed eligibility
            if bool(rec.get("excluded_from_training", False)):
                continue
            gt_st = str(rec.get("ground_truth_status") or "").strip().lower()
            if gt_st in ("undone", "invalidated"):
                continue
            if "label_source" in rec:
                try:
                    lsrc = validate_label_source(
                        str(rec.get("label_source")) if rec.get("label_source") is not None else None,
                        allow_unlabelled=True,
                    )
                    if lsrc == "unlabelled":
                        continue
                except GroundTruthViolationError:
                    continue
            prov_block = rec.get("provenance") if isinstance(rec.get("provenance"), Mapping) else None
            if (
                prov_block is not None
                or "source_provenance" in rec
                or "original_source_provenance" in rec
            ):
                from .episode_qc import is_production_eligible_provenance

                probe = {
                    "source_provenance": (
                        prov_block.get("source_provenance")
                        if prov_block is not None and "source_provenance" in prov_block
                        else rec.get("source_provenance")
                    ),
                    "original_source_provenance": (
                        prov_block.get("original_source_provenance")
                        if prov_block is not None and "original_source_provenance" in prov_block
                        else rec.get("original_source_provenance")
                    ),
                }
                prov_ok, _ = is_production_eligible_provenance(probe, trust_legacy_missing=False)
                if not prov_ok:
                    continue

        raw_lbl = rec.get(task_def.field_name)
        if raw_lbl is None and isinstance(rec.get("extra_task_labels"), Mapping):
            raw_lbl = rec["extra_task_labels"].get(task_def.field_name)
        if is_missing_label(raw_lbl):
            continue
        try:
            lbl = registry.validate_label(task_def.name, raw_lbl, allow_none=False)
        except TaskVocabularyError:
            continue
        assert lbl is not None

        sid = str(rec.get("physical_specimen_id") or "").strip()
        if not sid:
            continue
        specimens_by_class[lbl].add(sid)
        all_specimens.add(sid)

    counts_by_class = {c: len(sids) for c, sids in sorted(specimens_by_class.items())}
    eligible_classes = tuple(
        c for c, cnt in counts_by_class.items() if cnt >= cfg.min_unique_specimens_per_class
    )
    total_unique = len(all_specimens)

    reasons: List[str] = []
    if total_unique < cfg.min_unique_specimens_total:
        reasons.append(
            f"INSUFFICIENT_DATA: task '{task_def.name}' has {total_unique} unique physical specimen(s), "
            f"minimum required is {cfg.min_unique_specimens_total}."
        )
    if len(eligible_classes) < cfg.min_classes_meeting_threshold:
        reasons.append(
            f"INSUFFICIENT_DATA: task '{task_def.name}' has {len(eligible_classes)} class(es) meeting "
            f">= {cfg.min_unique_specimens_per_class} unique specimens ({counts_by_class}), "
            f"minimum required is {cfg.min_classes_meeting_threshold} classes."
        )

    passed = len(reasons) == 0
    return TaskDataGateResult(
        task_name=task_def.name,
        status="READY" if passed else "INSUFFICIENT_DATA",
        passed=passed,
        unique_specimens_total=total_unique,
        unique_specimens_by_class=counts_by_class,
        eligible_classes=eligible_classes,
        reasons=tuple(reasons),
        gate_config=cfg,
    )
