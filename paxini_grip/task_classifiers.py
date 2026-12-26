"""Task-Scoped Isolated Classifiers, Online Adapters, Registries & Rollback (Section 4).

Enforces strict per-task isolation across:
  - Class vocabularies (NEVER combine product identity and condition into one softmax)
  - Model artifacts & storage paths (`<models_root>/tasks/<task_name>/...`)
  - Legacy Gen-3 baseline preservation (`models/paper_bag_tacnet.npz` is read-only and
    protected against overwrite by any task-scoped write or rollback)
  - Online adaptation state (`TaskScopedOnlineAdapter` per task with independent weights,
    memory, undo stack, vocabulary validation, anti-inference guard, and `.npz` state file)
  - Independent per-task registry & rollback state (`TaskModelStore`, so rolling back
    `freshness` NEVER affects `product_identity` and vice versa)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .blind_classifier import (
    EpisodeTensors,
    OnlineRecursiveAdapter,
    TacNet91Hz,
)
from .episode_qc import (
    SourceProvenance,
    is_production_eligible_provenance,
    resolve_provenance_fields,
)
from .hf_sync import _atomic_write_json, _sha256_file
from .model_registry import (
    CentralModelRegistry,
    ModelSelfTestError,
    run_candidate_self_test,
)
from .task_schema import (
    DEFAULT_TASK_REGISTRY,
    TASK_SCHEMA_VERSION,
    GroundTruthViolationError,
    TaskName,
    TaskRegistry,
    TaskVocabularyError,
    normalize_slug,
    validate_label_source,
)

LEGACY_GEN3_MODEL_PATH = Path("models/paper_bag_tacnet.npz")
LEGACY_GEN3_META_PATH = Path("models/paper_bag_tacnet_meta.json")
TASK_ROLLBACK_SCHEMA = "paxini_task_rollback_state_v1"

_PROTECTED_LEGACY_FILENAMES: frozenset[str] = frozenset(
    {
        "paper_bag_tacnet.npz",
        "paper_bag_tacnet_meta.json",
    }
)


def _assert_not_legacy_gen3_path(path: Path) -> None:
    """Hard guard preventing any task-scoped write from altering legacy Gen-3 artifacts."""
    p = Path(path)
    if p.name in _PROTECTED_LEGACY_FILENAMES:
        raise PermissionError(
            f"Refusing to overwrite protected legacy Gen-3 production artifact {p!s}. "
            "Task-scoped models must write strictly inside their isolated task directory."
        )


def _atomic_copy_file(src: Path, dst: Path) -> None:
    _assert_not_legacy_gen3_path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with Path(src).open("rb") as src_fh, tmp.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1 << 20)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Per-Task Isolated Storage Layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskStorageLayout:
    """Isolated on-disk layout for one classification task under `<models_root>/tasks/<task>/`."""

    models_root: Path
    task_name: str

    def __post_init__(self) -> None:
        norm = normalize_slug(self.task_name)
        if not norm:
            raise ValueError(f"Invalid task_name: {self.task_name!r}")
        object.__setattr__(self, "models_root", Path(self.models_root))
        object.__setattr__(self, "task_name", norm)

    @property
    def task_dir(self) -> Path:
        return self.models_root / "tasks" / self.task_name

    @property
    def active_dir(self) -> Path:
        return self.task_dir / "active"

    @property
    def backups_dir(self) -> Path:
        return self.task_dir / "backups"

    @property
    def candidates_dir(self) -> Path:
        return self.task_dir / "candidates"

    @property
    def active_model_path(self) -> Path:
        return self.active_dir / f"{self.task_name}_tacnet.npz"

    @property
    def active_meta_path(self) -> Path:
        return self.active_dir / f"{self.task_name}_tacnet_meta.json"

    @property
    def backup_model_path(self) -> Path:
        return self.backups_dir / f"previous_known_good_{self.task_name}_tacnet.npz"

    @property
    def backup_meta_path(self) -> Path:
        return self.backups_dir / f"previous_known_good_{self.task_name}_tacnet_meta.json"

    @property
    def registry_path(self) -> Path:
        return self.task_dir / "registry.json"

    @property
    def benchmark_split_path(self) -> Path:
        return self.task_dir / "benchmark_split.json"

    @property
    def online_state_path(self) -> Path:
        return self.task_dir / "online_state.npz"

    @property
    def rollback_state_path(self) -> Path:
        return self.task_dir / "rollback_state.json"

    def candidate_model_path(self, generation: int) -> Path:
        return self.candidates_dir / f"gen_{int(generation):03d}_{self.task_name}_tacnet.npz"

    def candidate_meta_path(self, generation: int) -> Path:
        return self.candidates_dir / f"gen_{int(generation):03d}_{self.task_name}_tacnet_meta.json"

    def ensure_dirs(self) -> None:
        self.active_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Task-Scoped Prediction & Classifier Wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskPrediction:
    """Prediction emitted by ONE isolated task-scoped classifier."""

    task_name: str
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    is_ood: bool
    ood_distance: float
    model_generation: int
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "predicted_class": self.predicted_class,
            "confidence": round(float(self.confidence), 6),
            "probabilities": {k: round(float(v), 6) for k, v in self.probabilities.items()},
            "is_ood": bool(self.is_ood),
            "ood_distance": round(float(self.ood_distance), 4),
            "model_generation": int(self.model_generation),
            "source": self.source,
        }


class TaskScopedClassifier:
    """Single-task TacNet91Hz classifier enforcing strict per-task vocabulary isolation."""

    def __init__(
        self,
        task_name: Union[str, TaskName],
        model: TacNet91Hz,
        *,
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
        source_tag: str = "frozen_task_model",
    ):
        self.registry = registry
        self.task_def = registry.get(task_name)
        self.task_name = self.task_def.name
        # Strictly reject any cross-task vocabulary or merged product+condition softmax
        self.class_names = self.registry.validate_vocabulary(self.task_name, model.class_names)
        self.model = model
        self.source_tag = str(source_tag)

    def predict(self, ep: EpisodeTensors) -> TaskPrediction:
        pred = self.model.predict(ep)
        # Double-check emitted probability keys stay strictly inside this task's vocabulary
        self.registry.validate_label(self.task_name, pred.predicted_class, allow_none=False)
        return TaskPrediction(
            task_name=self.task_name,
            predicted_class=str(pred.predicted_class),
            confidence=float(pred.confidence),
            probabilities={str(k): float(v) for k, v in pred.probabilities.items()},
            is_ood=bool(pred.is_ood),
            ood_distance=float(pred.ood_distance),
            model_generation=int(self.model.model_generation),
            source=self.source_tag,
        )

    def save(self, model_path: Union[Path, str], meta_path: Optional[Union[Path, str]] = None) -> Tuple[Path, Path]:
        """Atomically save this task's model artifact & task-stamped metadata JSON."""
        mp = Path(model_path)
        _assert_not_legacy_gen3_path(mp)
        mep = Path(meta_path) if meta_path is not None else mp.with_name(f"{mp.stem}_meta.json")
        _assert_not_legacy_gen3_path(mep)

        self.registry.validate_vocabulary(self.task_name, self.model.class_names)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mep.parent.mkdir(parents=True, exist_ok=True)

        # Save weights atomically via TacNet91Hz.save then enrich meta with task binding
        saved_npz, saved_meta = self.model.save(mp, meta_path=mep)
        meta_obj = json.loads(Path(saved_meta).read_text(encoding="utf-8"))
        meta_obj["task_name"] = self.task_name
        meta_obj["task_schema_version"] = TASK_SCHEMA_VERSION
        meta_obj["task_vocabulary"] = list(self.class_names)
        _atomic_write_json(Path(saved_meta), meta_obj)
        return Path(saved_npz), Path(saved_meta)

    @classmethod
    def load(
        cls,
        task_name: Union[str, TaskName],
        model_path: Union[Path, str],
        *,
        meta_path: Optional[Union[Path, str]] = None,
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
        source_tag: str = "frozen_task_model",
    ) -> "TaskScopedClassifier":
        tdef = registry.get(task_name)
        mp = Path(model_path)
        mep = Path(meta_path) if meta_path is not None else mp.with_name(f"{mp.stem}_meta.json")
        if mep.exists():
            meta_obj = json.loads(mep.read_text(encoding="utf-8"))
            stamped_task = meta_obj.get("task_name")
            if stamped_task is not None and normalize_slug(str(stamped_task)) != tdef.name:
                raise TaskVocabularyError(
                    f"Model artifact {mp} is bound to task {stamped_task!r}, cannot load as task {tdef.name!r}."
                )
        model = TacNet91Hz.load(mp, meta_path=mep if mep.exists() else None)
        return cls(tdef.name, model, registry=registry, source_tag=source_tag)

    @classmethod
    def load_legacy_gen3_product_identity(
        cls,
        model_path: Union[Path, str] = LEGACY_GEN3_MODEL_PATH,
        *,
        meta_path: Optional[Union[Path, str]] = None,
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    ) -> "TaskScopedClassifier":
        """Read-only loader binding the untouched legacy Gen-3 `paper_bag_tacnet.npz` to `product_identity`."""
        mp = Path(model_path)
        mep = Path(meta_path) if meta_path is not None else mp.with_name(f"{mp.stem}_meta.json")
        model = TacNet91Hz.load(mp, meta_path=mep if mep.exists() else None)
        return cls(
            TaskName.PRODUCT_IDENTITY,
            model,
            registry=registry,
            source_tag="legacy_gen3_baseline",
        )


# ---------------------------------------------------------------------------
# Isolated Per-Task Online Adaptation State
# ---------------------------------------------------------------------------


class TaskScopedOnlineAdapter:
    """Strictly isolated Tier-1 online adapter bound to ONE task and ONE state file.

    Guarantees:
      - Cross-task labels (e.g. ``verified_fresh`` passed to ``product_identity`` or
        ``flaky_croissant`` passed to ``freshness``) raise ``TaskVocabularyError``.
      - Missing/None labels raise ``TaskVocabularyError``.
      - Model-predicted or inferred ``label_source`` raises ``GroundTruthViolationError``.
      - Non-physical provenance (e.g. ``recorded_replay``, ``synthetic_fixture``) is
        blocked by default (fail-closed).
      - Updating this adapter NEVER touches any other task's online weights, memory,
        undo stack, or persisted `.npz` state file.
    """

    def __init__(
        self,
        task_name: Union[str, TaskName],
        classifier: TaskScopedClassifier,
        *,
        state_path: Optional[Union[Path, str]] = None,
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
        shadow_mode: bool = False,
    ):
        self.registry = registry
        self.task_def = registry.get(task_name)
        self.task_name = self.task_def.name
        if classifier.task_name != self.task_name:
            raise TaskVocabularyError(
                f"Cannot bind classifier for task {classifier.task_name!r} to adapter for task {self.task_name!r}."
            )
        self.classifier = classifier
        self.adapter = OnlineRecursiveAdapter(classifier.model, shadow_mode=shadow_mode)
        self.state_path = Path(state_path) if state_path is not None else None
        if self.state_path is not None:
            _assert_not_legacy_gen3_path(self.state_path)

    @property
    def online_updates(self) -> int:
        return int(self.adapter.online_updates)

    @property
    def class_names(self) -> Tuple[str, ...]:
        return tuple(self.adapter.base_classes) + tuple(self.adapter.enrolled_classes)

    def predict(self, ep: EpisodeTensors) -> TaskPrediction:
        pred = self.adapter.predict(ep)
        self.registry.validate_label(self.task_name, pred.predicted_class, allow_none=False)
        return TaskPrediction(
            task_name=self.task_name,
            predicted_class=str(pred.predicted_class),
            confidence=float(pred.confidence),
            probabilities={str(k): float(v) for k, v in pred.probabilities.items()},
            is_ood=bool(pred.is_ood),
            ood_distance=float(pred.ood_distance),
            model_generation=int(self.adapter.backbone.model_generation),
            source="online_task_adapter" if self.adapter.online_updates > 0 else self.classifier.source_tag,
        )

    def update(
        self,
        ep: EpisodeTensors,
        true_label: Any,
        *,
        label_source: str = "human_worker_verified",
        source_provenance: Union[str, SourceProvenance] = SourceProvenance.ORIGINAL_PHYSICAL,
        original_source_provenance: Optional[Union[str, SourceProvenance]] = None,
        trust_tier: str = "GOLD",
        was_correction: bool = False,
        episode_id: str = "",
        allow_non_physical: bool = False,
        persist: bool = True,
    ) -> bool:
        """Apply a single isolated online update after strict vocabulary, source & provenance checks."""
        # 1. Strict task vocabulary & missing-label check
        canon_label = self.registry.validate_label(self.task_name, true_label, allow_none=False)
        assert canon_label is not None

        # 2. Strict anti-inference guard on label_source
        validate_label_source(label_source, allow_unlabelled=False)

        # 3. Strict physical-original provenance check
        resolved_src, resolved_orig, _ = resolve_provenance_fields(
            source_provenance=source_provenance,
            original_source_provenance=original_source_provenance,
        )
        prov_ok, prov_reason = is_production_eligible_provenance(
            {
                "source_provenance": resolved_src,
                "original_source_provenance": resolved_orig,
            },
            trust_legacy_missing=False,
            allow_non_physical=allow_non_physical,
        )
        if not prov_ok:
            raise GroundTruthViolationError(
                f"Task {self.task_name!r} online update blocked by provenance guard: {prov_reason}."
            )

        changed = self.adapter.update(
            ep,
            canon_label,
            trust_tier=trust_tier,
            was_correction=was_correction,
            episode_id=episode_id,
        )
        if changed and persist and self.state_path is not None:
            self.save_state()
        return changed

    def enroll_new_class(
        self,
        label: Any,
        episodes: Sequence[EpisodeTensors],
        *,
        label_source: str = "human_worker_verified",
        source_provenance: Union[str, SourceProvenance] = SourceProvenance.ORIGINAL_PHYSICAL,
        original_source_provenance: Optional[Union[str, SourceProvenance]] = None,
        allow_non_physical: bool = False,
        display_name: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Enroll a new class ONLY if permitted by this task's vocabulary, label_source & provenance rules."""
        canon_label = self.registry.validate_label(self.task_name, label, allow_none=False)
        assert canon_label is not None
        validate_label_source(label_source, allow_unlabelled=False)

        resolved_src, resolved_orig, _ = resolve_provenance_fields(
            source_provenance=source_provenance,
            original_source_provenance=original_source_provenance,
        )
        prov_ok, prov_reason = is_production_eligible_provenance(
            {
                "source_provenance": resolved_src,
                "original_source_provenance": resolved_orig,
            },
            trust_legacy_missing=False,
            allow_non_physical=allow_non_physical,
        )
        if not prov_ok:
            raise GroundTruthViolationError(
                f"Task {self.task_name!r} online enrollment blocked by provenance guard: {prov_reason}."
            )

        res = self.adapter.enroll_new_class(
            canon_label,
            episodes,
            display_name=display_name,
        )
        if persist and self.state_path is not None:
            self.save_state()
        return dict(res)

    def undo(self, *, persist: bool = True) -> bool:
        ok = self.adapter.undo()
        if ok and persist and self.state_path is not None:
            self.save_state()
        return ok

    def reset_online(self, *, persist: bool = True) -> None:
        self.adapter.reset_online()
        if persist and self.state_path is not None:
            self.save_state()

    def save_state(self, path: Optional[Union[Path, str]] = None) -> Path:
        target = Path(path) if path is not None else self.state_path
        if target is None:
            raise ValueError(f"No state_path configured for task {self.task_name!r} adapter.")
        _assert_not_legacy_gen3_path(target)
        return self.adapter.save_state(target)

    def load_state(self, path: Optional[Union[Path, str]] = None) -> bool:
        target = Path(path) if path is not None else self.state_path
        if target is None or not target.exists():
            return False
        # Eagerly validate persisted enrolled_classes and sample labels against this task's vocabulary
        # BEFORE adapter.check_state_compatibility() so cross-task tampering raises TaskVocabularyError
        # instead of being masked as a silent False compatibility return.
        try:
            with np.load(target, allow_pickle=False) as data:
                meta = json.loads(str(data["state_json"].item()))
        except Exception:
            return False
        for cls_lbl in meta.get("enrolled_classes") or []:
            self.registry.validate_label(self.task_name, cls_lbl, allow_none=False)
        for sm in meta.get("sample_meta") or []:
            if isinstance(sm, Mapping) and "label" in sm:
                self.registry.validate_label(self.task_name, sm["label"], allow_none=False)
        compat = self.adapter.check_state_compatibility(target)
        if not compat["compatible"]:
            return False
        return self.adapter.load_state(target)

    def telemetry(self) -> Dict[str, Any]:
        t = dict(self.adapter.telemetry())
        t["task_name"] = self.task_name
        t["state_path"] = str(self.state_path) if self.state_path is not None else None
        return t


# ---------------------------------------------------------------------------
# Per-Task Model Store, Registry & Independent Rollback State
# ---------------------------------------------------------------------------


class TaskModelStore:
    """Isolated per-task model store managing registry, active model & independent rollback."""

    def __init__(
        self,
        models_root: Union[Path, str],
        task_name: Union[str, TaskName],
        *,
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    ):
        self.task_registry = registry
        self.task_def = registry.get(task_name)
        self.task_name = self.task_def.name
        self.layout = TaskStorageLayout(Path(models_root), self.task_name)
        self.model_registry = CentralModelRegistry(self.layout.registry_path)

    def load_rollback_state(self) -> Dict[str, Any]:
        if not self.layout.rollback_state_path.exists():
            return {
                "schema": TASK_ROLLBACK_SCHEMA,
                "task_name": self.task_name,
                "active": None,
                "previous": None,
                "history": [],
                "updated_at_utc": None,
            }
        return json.loads(self.layout.rollback_state_path.read_text(encoding="utf-8"))

    def next_generation(self) -> int:
        reg = self.model_registry.load()
        gens = [int(g.get("generation", 0)) for g in reg.get("generations", [])]
        return (max(gens) + 1) if gens else 1

    def active_registry_entry(self) -> Optional[Dict[str, Any]]:
        """Return the registry entry for the CURRENTLY ACTIVE generation (rollback-aware).

        Unlike ``model_registry.latest_promoted()``, this reflects the actual active model
        after an operator rollback so subsequent training uses the active model's lineage
        and specimen baseline rather than a rolled-back generation.
        """
        reg = self.model_registry.load()
        gens = list(reg.get("generations", []))
        if not gens:
            return None

        rb_state = self.load_rollback_state()
        rb_active = rb_state.get("active") if isinstance(rb_state.get("active"), Mapping) else None
        active_model_id = (
            str(rb_active.get("model_id") or "")
            if rb_active is not None
            else str(reg.get("active_model_id") or "")
        )
        active_gen = (
            rb_active.get("generation")
            if rb_active is not None and rb_active.get("generation") is not None
            else reg.get("active_generation")
        )

        if active_model_id:
            for g in reversed(gens):
                if str(g.get("model_id") or "") == active_model_id:
                    return dict(g)
        if active_gen is not None:
            for g in reversed(gens):
                if int(g.get("generation", -1)) == int(active_gen):
                    return dict(g)
        return self.model_registry.latest_promoted()

    def load_active_classifier(
        self,
        *,
        fallback_legacy_gen3_path: Optional[Union[Path, str]] = None,
    ) -> Optional[TaskScopedClassifier]:
        """Load this task's active model (or read-only legacy Gen-3 fallback for `product_identity`)."""
        if self.layout.active_model_path.exists():
            return TaskScopedClassifier.load(
                self.task_name,
                self.layout.active_model_path,
                meta_path=self.layout.active_meta_path,
                registry=self.task_registry,
                source_tag="frozen_task_model",
            )
        if self.task_name == TaskName.PRODUCT_IDENTITY.value and fallback_legacy_gen3_path is not None:
            p = Path(fallback_legacy_gen3_path)
            if p.exists():
                return TaskScopedClassifier.load_legacy_gen3_product_identity(
                    p,
                    registry=self.task_registry,
                )
        return None

    def register_and_maybe_activate(
        self,
        *,
        classifier: TaskScopedClassifier,
        generation: int,
        parent_model: Optional[str],
        training_dataset_version: str,
        training_code_commit: str,
        training_configuration: Dict[str, Any],
        unique_episode_count: int,
        unique_physical_specimen_count: int,
        class_distribution: Dict[str, int],
        evaluation_metrics: Dict[str, Any],
        promotion_decision: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Path]:
        """Save candidate under `tasks/<task>/candidates/`, register, and activate if promoted."""
        if classifier.task_name != self.task_name:
            raise TaskVocabularyError(
                f"Cannot register classifier for {classifier.task_name!r} inside store for {self.task_name!r}."
            )
        self.layout.ensure_dirs()
        classifier.model.model_generation = int(generation)
        cand_npz = self.layout.candidate_model_path(generation)
        cand_meta = self.layout.candidate_meta_path(generation)
        classifier.save(cand_npz, meta_path=cand_meta)

        # Self-test candidate before registering/activating
        run_candidate_self_test(cand_npz, meta_path=cand_meta)

        cfg_with_task = dict(training_configuration)
        cfg_with_task["task_name"] = self.task_name
        cfg_with_task["task_vocabulary"] = list(classifier.class_names)

        active_entry = self.active_registry_entry()
        rb_ref = (
            {
                "model_id": active_entry["model_id"],
                "generation": active_entry["generation"],
                "artifact_checksum": active_entry["artifact_checksum"],
            }
            if active_entry is not None
            else {"model_id": None, "generation": None, "artifact_checksum": None}
        )

        entry = self.model_registry.register_generation(
            generation=generation,
            model_path=cand_npz,
            model=classifier.model,
            parent_model=parent_model,
            training_dataset_version=training_dataset_version,
            training_code_commit=training_code_commit,
            training_configuration=cfg_with_task,
            unique_episode_count=unique_episode_count,
            unique_physical_specimen_count=unique_physical_specimen_count,
            class_distribution=class_distribution,
            evaluation_metrics=evaluation_metrics,
            promotion_decision=promotion_decision,
            rollback_reference=rb_ref,
        )

        # Stamp task_name on the registry root for unambiguous auditing
        reg_obj = self.model_registry.load()
        reg_obj["task_name"] = self.task_name
        _atomic_write_json(self.layout.registry_path, reg_obj)

        if bool(promotion_decision.get("promoted", False)):
            self.activate_candidate(
                candidate_model_path=cand_npz,
                candidate_meta_path=cand_meta,
                generation=generation,
                model_id=str(entry["model_id"]),
            )
        return entry, cand_npz

    def activate_candidate(
        self,
        *,
        candidate_model_path: Path,
        candidate_meta_path: Path,
        generation: int,
        model_id: str,
    ) -> Dict[str, Any]:
        """Atomically activate a verified candidate for THIS task only, saving previous for rollback."""
        self.layout.ensure_dirs()
        # Validate candidate strictly matches this task's vocabulary and passes self-test
        TaskScopedClassifier.load(
            self.task_name,
            candidate_model_path,
            meta_path=candidate_meta_path,
            registry=self.task_registry,
        )
        run_candidate_self_test(candidate_model_path, meta_path=candidate_meta_path)

        rb_state = self.load_rollback_state()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        # Backup existing active model into this task's isolated backup directory
        prev_pointer = rb_state.get("active")
        if self.layout.active_model_path.exists():
            _atomic_copy_file(self.layout.active_model_path, self.layout.backup_model_path)
            if self.layout.active_meta_path.exists():
                _atomic_copy_file(self.layout.active_meta_path, self.layout.backup_meta_path)
            if prev_pointer is None:
                prev_model = TacNet91Hz.load(self.layout.backup_model_path)
                prev_pointer = {
                    "model_id": f"{self.task_name}_gen_{int(prev_model.model_generation):03d}",
                    "generation": int(prev_model.model_generation),
                    "artifact_checksum": _sha256_file(self.layout.backup_model_path),
                    "model_path": str(self.layout.backup_model_path),
                    "meta_path": str(self.layout.backup_meta_path),
                }
            else:
                prev_pointer = dict(prev_pointer)
                prev_pointer["backup_model_path"] = str(self.layout.backup_model_path)
                prev_pointer["backup_meta_path"] = str(self.layout.backup_meta_path)

        _atomic_copy_file(candidate_model_path, self.layout.active_model_path)
        if candidate_meta_path.exists():
            _atomic_copy_file(candidate_meta_path, self.layout.active_meta_path)

        new_sha = _sha256_file(self.layout.active_model_path)
        active_pointer = {
            "model_id": str(model_id),
            "generation": int(generation),
            "artifact_checksum": new_sha,
            "model_path": str(self.layout.active_model_path),
            "meta_path": str(self.layout.active_meta_path),
            "activated_at_utc": now_iso,
        }

        rb_state["schema"] = TASK_ROLLBACK_SCHEMA
        rb_state["task_name"] = self.task_name
        rb_state["previous"] = prev_pointer
        rb_state["active"] = active_pointer
        rb_state["updated_at_utc"] = now_iso
        rb_state.setdefault("history", []).append(
            {
                "event": "activate",
                "model_id": str(model_id),
                "generation": int(generation),
                "artifact_checksum": new_sha,
                "timestamp_utc": now_iso,
            }
        )
        _atomic_write_json(self.layout.rollback_state_path, rb_state)
        return rb_state

    def rollback(self, *, reason: str = "operator_rollback") -> Dict[str, Any]:
        """Atomically roll back THIS task to its previous known-good model without affecting other tasks.

        Atomically swaps active <-> backup artifacts on disk so a subsequent rollback cleanly
        toggles back with exact matching generation, model_id, and SHA-256 checksum.
        """
        rb_state = self.load_rollback_state()
        if not self.layout.backup_model_path.exists() or rb_state.get("previous") is None:
            return {
                "task_name": self.task_name,
                "rolled_back": False,
                "reason": f"No previous known-good model exists for task {self.task_name!r}.",
            }

        # Verify backup passes self-test & vocabulary check before restoring
        TaskScopedClassifier.load(
            self.task_name,
            self.layout.backup_model_path,
            meta_path=self.layout.backup_meta_path,
            registry=self.task_registry,
        )
        run_candidate_self_test(self.layout.backup_model_path, meta_path=self.layout.backup_meta_path)

        old_active = dict(rb_state["active"]) if isinstance(rb_state.get("active"), Mapping) else None
        prev_pointer = dict(rb_state["previous"])
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        # Preserve the outgoing active model into temp files before overwriting active,
        # then swap outgoing active -> backup_model_path so backup stays in sync with `previous`.
        outgoing_tmp_npz = self.layout.backups_dir / f".swap_active_{os.getpid()}.npz"
        outgoing_tmp_meta = self.layout.backups_dir / f".swap_active_{os.getpid()}_meta.json"
        had_outgoing_active = self.layout.active_model_path.exists()
        had_outgoing_meta = self.layout.active_meta_path.exists()
        try:
            if had_outgoing_active:
                _atomic_copy_file(self.layout.active_model_path, outgoing_tmp_npz)
            if had_outgoing_meta:
                _atomic_copy_file(self.layout.active_meta_path, outgoing_tmp_meta)

            _atomic_copy_file(self.layout.backup_model_path, self.layout.active_model_path)
            if self.layout.backup_meta_path.exists():
                _atomic_copy_file(self.layout.backup_meta_path, self.layout.active_meta_path)

            if had_outgoing_active:
                _atomic_copy_file(outgoing_tmp_npz, self.layout.backup_model_path)
                if had_outgoing_meta:
                    _atomic_copy_file(outgoing_tmp_meta, self.layout.backup_meta_path)
        finally:
            for tmp_p in (outgoing_tmp_npz, outgoing_tmp_meta):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass

        restored_sha = _sha256_file(self.layout.active_model_path)
        restored_model = TacNet91Hz.load(self.layout.active_model_path, meta_path=self.layout.active_meta_path)
        restored_gen = int(restored_model.model_generation)

        expected_prev_gen = prev_pointer.get("generation")
        expected_prev_sha = prev_pointer.get("artifact_checksum")
        if expected_prev_gen is not None and int(expected_prev_gen) != restored_gen:
            raise RuntimeError(
                f"Rollback integrity mismatch for task {self.task_name!r}: "
                f"restored generation {restored_gen} != expected {expected_prev_gen}."
            )
        if expected_prev_sha and str(expected_prev_sha) != restored_sha:
            raise RuntimeError(
                f"Rollback checksum mismatch for task {self.task_name!r}: "
                f"restored {restored_sha} != expected {expected_prev_sha}."
            )

        new_active = {
            "model_id": str(prev_pointer.get("model_id") or f"{self.task_name}_gen_{restored_gen:03d}"),
            "generation": restored_gen,
            "artifact_checksum": restored_sha,
            "model_path": str(self.layout.active_model_path),
            "meta_path": str(self.layout.active_meta_path),
            "activated_at_utc": now_iso,
        }
        if old_active is not None and self.layout.backup_model_path.exists():
            old_active["backup_model_path"] = str(self.layout.backup_model_path)
            if self.layout.backup_meta_path.exists():
                old_active["backup_meta_path"] = str(self.layout.backup_meta_path)

        rb_state["active"] = new_active
        rb_state["previous"] = old_active
        rb_state["updated_at_utc"] = now_iso
        rb_state.setdefault("history", []).append(
            {
                "event": "rollback",
                "restored_model_id": new_active["model_id"],
                "restored_generation": restored_gen,
                "restored_checksum": restored_sha,
                "reason": str(reason),
                "timestamp_utc": now_iso,
            }
        )
        _atomic_write_json(self.layout.rollback_state_path, rb_state)

        # Update this task's registry active pointers
        if self.layout.registry_path.exists():
            reg_obj = self.model_registry.load()
            reg_obj["active_generation"] = restored_gen
            reg_obj["active_model_id"] = new_active["model_id"]
            reg_obj["updated_at_utc"] = now_iso
            _atomic_write_json(self.layout.registry_path, reg_obj)

        return {
            "task_name": self.task_name,
            "rolled_back": True,
            "restored_generation": restored_gen,
            "restored_model_id": new_active["model_id"],
            "restored_checksum": restored_sha,
            "reason": str(reason),
        }


# ---------------------------------------------------------------------------
# Multi-Task Suite (Independent Heads — NEVER a Merged Softmax)
# ---------------------------------------------------------------------------


class TaskClassifierSuite:
    """Coordinates multiple strictly independent task-scoped classifiers & online adapters."""

    def __init__(
        self,
        *,
        models_root: Union[Path, str] = Path("models"),
        registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    ):
        self.models_root = Path(models_root)
        self.registry = registry
        self._classifiers: Dict[str, TaskScopedClassifier] = {}
        self._adapters: Dict[str, TaskScopedOnlineAdapter] = {}

    def register_classifier(
        self,
        classifier: TaskScopedClassifier,
        *,
        with_online_adapter: bool = True,
        load_existing_online_state: bool = False,
    ) -> None:
        tname = classifier.task_name
        self._classifiers[tname] = classifier
        if with_online_adapter:
            layout = TaskStorageLayout(self.models_root, tname)
            adapter = TaskScopedOnlineAdapter(
                tname,
                classifier,
                state_path=layout.online_state_path,
                registry=self.registry,
            )
            if load_existing_online_state:
                adapter.load_state()
            self._adapters[tname] = adapter

    def load_phase1_defaults(
        self,
        *,
        legacy_gen3_model_path: Union[Path, str] = LEGACY_GEN3_MODEL_PATH,
        with_online_adapters: bool = True,
    ) -> Tuple[str, ...]:
        """Load Phase-1 active tasks (`product_identity` with untouched legacy Gen-3 fallback + `freshness` if active)."""
        loaded: List[str] = []
        for tname in self.registry.active_phase1_tasks():
            store = TaskModelStore(self.models_root, tname, registry=self.registry)
            clf = store.load_active_classifier(
                fallback_legacy_gen3_path=legacy_gen3_model_path
                if tname == TaskName.PRODUCT_IDENTITY.value
                else None
            )
            if clf is not None:
                self.register_classifier(clf, with_online_adapter=with_online_adapters)
                loaded.append(tname)
        return tuple(loaded)

    def active_tasks(self) -> Tuple[str, ...]:
        return tuple(self._classifiers.keys())

    def get_classifier(self, task_name: Union[str, TaskName]) -> TaskScopedClassifier:
        key = self.registry.get(task_name).name
        if key not in self._classifiers:
            raise KeyError(f"No active classifier loaded for task {key!r}.")
        return self._classifiers[key]

    def get_adapter(self, task_name: Union[str, TaskName]) -> TaskScopedOnlineAdapter:
        key = self.registry.get(task_name).name
        if key not in self._adapters:
            raise KeyError(f"No online adapter loaded for task {key!r}.")
        return self._adapters[key]

    def predict_task(self, task_name: Union[str, TaskName], ep: EpisodeTensors) -> TaskPrediction:
        key = self.registry.get(task_name).name
        if key in self._adapters:
            return self._adapters[key].predict(ep)
        return self.get_classifier(key).predict(ep)

    def predict_all(self, ep: EpisodeTensors) -> Dict[str, TaskPrediction]:
        """Run every loaded task classifier independently (strictly separate probability distributions)."""
        return {tname: self.predict_task(tname, ep) for tname in self._classifiers}

    def update_task(
        self,
        task_name: Union[str, TaskName],
        ep: EpisodeTensors,
        true_label: Any,
        *,
        label_source: str = "human_worker_verified",
        source_provenance: Union[str, SourceProvenance] = SourceProvenance.ORIGINAL_PHYSICAL,
        original_source_provenance: Optional[Union[str, SourceProvenance]] = None,
        trust_tier: str = "GOLD",
        was_correction: bool = False,
        episode_id: str = "",
        allow_non_physical: bool = False,
        persist: bool = True,
    ) -> bool:
        """Route a verified online update strictly to ONE task's isolated adapter."""
        adapter = self.get_adapter(task_name)
        return adapter.update(
            ep,
            true_label,
            label_source=label_source,
            source_provenance=source_provenance,
            original_source_provenance=original_source_provenance,
            trust_tier=trust_tier,
            was_correction=was_correction,
            episode_id=episode_id,
            allow_non_physical=allow_non_physical,
            persist=persist,
        )
