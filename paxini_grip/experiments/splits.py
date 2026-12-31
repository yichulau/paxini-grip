"""Pluggable Split Manifest interface & strict `final_holdout` lockout guard.

Supports:
  1. Provisional specimen-grouped splits (`physical_specimen_id` + tactile content hashes)
     until WS-B publishes final corrected grouped splits and frozen holdout.
  2. Provisional session-grouped and device-grouped splits where metadata permits.
  3. External WS-B final split manifests (`split_status = "WS-B FINAL"`).
  4. Hard lockout guard on any episode marked `final_holdout`:
       - NEVER accessible during `training`, `tuning`, `calibration`, or `selection`
         (raises `HoldoutAccessError` unconditionally, even if a flag is passed).
       - Blocked during regular `evaluation` unless `evaluate_frozen_holdout=True` AND
         `purpose == "final_evaluation"`.
       - Guaranteed zero leakage across all splits via `paxini_grip.validation.assert_zero_group_leakage`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from paxini_grip.validation import GroupLeakageError, assert_zero_group_leakage

from .fingerprint import EpisodeRecord

SPLIT_MANIFEST_SCHEMA = "paxini_split_manifest_v1"

SPLIT_STATUS_PROVISIONAL = "PROVISIONAL"
SPLIT_STATUS_WS_B_FINAL = "WS-B FINAL"
VALID_SPLIT_STATUSES: Tuple[str, ...] = (
    SPLIT_STATUS_PROVISIONAL,
    SPLIT_STATUS_WS_B_FINAL,
)

FINAL_HOLDOUT_SPLIT_NAME = "final_holdout"

# Purposes where touching `final_holdout` is strictly forbidden even with any override flag
FORBIDDEN_HOLDOUT_PURPOSES: Tuple[str, ...] = (
    "training",
    "tuning",
    "calibration",
    "selection",
    "model_selection",
    "hyperparameter_search",
)

VALID_EVAL_PURPOSES: Tuple[str, ...] = (
    "training",
    "tuning",
    "calibration",
    "selection",
    "model_selection",
    "hyperparameter_search",
    "evaluation",
    "final_evaluation",
)


class HoldoutAccessError(PermissionError):
    """Raised whenever locked `final_holdout` episodes are accessed without explicit authorization."""


def _episode_lookup_keys(ep: EpisodeRecord | Mapping[str, Any]) -> Tuple[str, ...]:
    if isinstance(ep, EpisodeRecord):
        keys = [ep.canonical_key, ep.episode_id, ep.raw_tactile_sha256]
    else:
        keys = [
            str(ep.get("raw_tactile_sha256") or "").strip().lower(),
            str(ep.get("episode_id") or "").strip(),
        ]
    return tuple(dict.fromkeys(k for k in keys if k))


def _episode_to_dict(ep: EpisodeRecord | Mapping[str, Any]) -> Dict[str, Any]:
    return ep.to_dict() if isinstance(ep, EpisodeRecord) else dict(ep)


@dataclass
class SplitManifest:
    """Versioned split manifest supporting both PROVISIONAL and WS-B FINAL splits."""

    split_manifest_id: str
    split_status: str  # "PROVISIONAL" or "WS-B FINAL"
    grouping_strategy: str  # e.g. "physical_specimen_id", "session_id", "device_id", "ws_b_external"
    grouping_dimensions: Tuple[str, ...]
    dataset_sha256: str
    episode_assignments: Dict[str, str]  # canonical_key or episode_id -> split name
    final_holdout_ids: Tuple[str, ...] = ()
    folds: Dict[str, int] = field(default_factory=dict)
    leakage_audit: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def __post_init__(self) -> None:
        if self.split_status not in VALID_SPLIT_STATUSES:
            raise ValueError(
                f"Invalid split_status {self.split_status!r}; must be one of {VALID_SPLIT_STATUSES}"
            )
        # Ensure every episode assigned to final_holdout is also registered in final_holdout_ids
        locked = set(self.final_holdout_ids)
        for k, sp in self.episode_assignments.items():
            if sp == FINAL_HOLDOUT_SPLIT_NAME:
                locked.add(k)
        self.final_holdout_ids = tuple(sorted(locked))

    @property
    def is_provisional(self) -> bool:
        return self.split_status == SPLIT_STATUS_PROVISIONAL

    @property
    def metric_prefix(self) -> str:
        return "PROVISIONAL" if self.is_provisional else "WS-B FINAL"

    def split_counts(self) -> Dict[str, int]:
        return dict(sorted(Counter(self.episode_assignments.values()).items()))

    def is_episode_final_holdout(self, ep: EpisodeRecord | Mapping[str, Any]) -> bool:
        if isinstance(ep, EpisodeRecord):
            if ep.is_final_holdout:
                return True
        else:
            if bool(ep.get("is_final_holdout", False)):
                return True
            if str(ep.get("split") or "").strip() == FINAL_HOLDOUT_SPLIT_NAME:
                return True
        locked_set = set(self.final_holdout_ids)
        for key in _episode_lookup_keys(ep):
            if key in locked_set:
                return True
            if self.episode_assignments.get(key) == FINAL_HOLDOUT_SPLIT_NAME:
                return True
        return False

    def assignment_for(self, ep: EpisodeRecord | Mapping[str, Any]) -> Optional[str]:
        for key in _episode_lookup_keys(ep):
            if key in self.episode_assignments:
                return self.episode_assignments[key]
        return None

    def fold_for(self, ep: EpisodeRecord | Mapping[str, Any]) -> Optional[int]:
        for key in _episode_lookup_keys(ep):
            if key in self.folds:
                return int(self.folds[key])
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SPLIT_MANIFEST_SCHEMA,
            "split_manifest_id": self.split_manifest_id,
            "split_status": self.split_status,
            "grouping_strategy": self.grouping_strategy,
            "grouping_dimensions": list(self.grouping_dimensions),
            "dataset_sha256": self.dataset_sha256,
            "created_at_utc": self.created_at_utc,
            "split_counts": self.split_counts(),
            "final_holdout_count": len(self.final_holdout_ids),
            "final_holdout_ids": list(self.final_holdout_ids),
            "episode_assignments": dict(self.episode_assignments),
            "folds": dict(self.folds),
            "leakage_audit": dict(self.leakage_audit),
            "metadata": dict(self.metadata),
        }

    def save(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(p)
        return p

    @classmethod
    def load(cls, path: Path) -> "SplitManifest":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        # Support both native paxini_split_manifest_v1 and simple external WS-B JSON formats
        assignments = dict(data.get("episode_assignments") or data.get("splits") or {})
        raw_status = str(data.get("split_status") or "").strip()
        if not raw_status:
            raw_status = (
                SPLIT_STATUS_WS_B_FINAL
                if bool(data.get("ws_b_final", False))
                else SPLIT_STATUS_PROVISIONAL
            )
        return cls(
            split_manifest_id=str(data.get("split_manifest_id") or p.stem),
            split_status=raw_status,
            grouping_strategy=str(data.get("grouping_strategy") or "external"),
            grouping_dimensions=tuple(
                str(d) for d in (data.get("grouping_dimensions") or ("physical_specimen_id",))
            ),
            dataset_sha256=str(data.get("dataset_sha256") or ""),
            episode_assignments={str(k): str(v) for k, v in assignments.items()},
            final_holdout_ids=tuple(str(x) for x in (data.get("final_holdout_ids") or ())),
            folds={str(k): int(v) for k, v in (data.get("folds") or {}).items()},
            leakage_audit=dict(data.get("leakage_audit") or {}),
            metadata=dict(data.get("metadata") or {}),
            created_at_utc=str(
                data.get("created_at_utc")
                or datetime.now(timezone.utc).isoformat(timespec="seconds")
            ),
        )


def assert_holdout_access_allowed(
    *,
    requested_split: Optional[str] = None,
    contains_final_holdout: bool = False,
    purpose: str = "evaluation",
    evaluate_frozen_holdout: bool = False,
) -> None:
    """Enforce the frozen final_holdout lockout guard fail-closed."""
    if purpose not in VALID_EVAL_PURPOSES:
        raise ValueError(f"Unknown purpose {purpose!r}; expected one of {VALID_EVAL_PURPOSES}")

    touches_holdout = (requested_split == FINAL_HOLDOUT_SPLIT_NAME) or bool(contains_final_holdout)
    if not touches_holdout:
        return

    if purpose in FORBIDDEN_HOLDOUT_PURPOSES:
        raise HoldoutAccessError(
            f"LOCKED FINAL HOLDOUT VIOLATION: `final_holdout` episodes are strictly forbidden "
            f"for purpose={purpose!r} (tuning, calibration, selection, and training may NEVER touch "
            "frozen final holdout)."
        )

    if not evaluate_frozen_holdout or purpose != "final_evaluation":
        raise HoldoutAccessError(
            "LOCKED FINAL HOLDOUT GUARD: Access to `final_holdout` episodes is blocked by default. "
            "Pass `--evaluate-frozen-holdout` (evaluate_frozen_holdout=True with "
            "purpose='final_evaluation') ONLY for a final, one-shot model evaluation."
        )


def select_split_episodes(
    episodes: Sequence[EpisodeRecord],
    manifest: SplitManifest,
    split_name: str,
    *,
    purpose: str = "evaluation",
    evaluate_frozen_holdout: bool = False,
) -> List[EpisodeRecord]:
    """Return episodes assigned to `split_name`, strictly enforcing the `final_holdout` lockout."""
    assert_holdout_access_allowed(
        requested_split=split_name,
        contains_final_holdout=(split_name == FINAL_HOLDOUT_SPLIT_NAME),
        purpose=purpose,
        evaluate_frozen_holdout=evaluate_frozen_holdout,
    )

    selected: List[EpisodeRecord] = []
    for ep in episodes:
        is_fh = manifest.is_episode_final_holdout(ep)
        assigned = manifest.assignment_for(ep)
        if split_name == FINAL_HOLDOUT_SPLIT_NAME:
            if is_fh or assigned == FINAL_HOLDOUT_SPLIT_NAME:
                selected.append(ep)
        else:
            if assigned == split_name:
                if is_fh:
                    raise HoldoutAccessError(
                        f"Episode {ep.episode_id!r} is tagged `final_holdout` but also appeared in "
                        f"non-holdout split {split_name!r} — refusing to proceed."
                    )
                selected.append(ep)
    return selected


def filter_out_final_holdout(
    episodes: Sequence[EpisodeRecord],
    manifest: Optional[SplitManifest] = None,
) -> List[EpisodeRecord]:
    """Strip any episode marked `final_holdout` from a sequence prior to training/tuning/val."""
    out: List[EpisodeRecord] = []
    for ep in episodes:
        if ep.is_final_holdout:
            continue
        if manifest is not None and manifest.is_episode_final_holdout(ep):
            continue
        out.append(ep)
    return out


def _group_connected_components(
    episodes: Sequence[EpisodeRecord],
    dimensions: Sequence[str],
) -> List[List[int]]:
    n = len(episodes)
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

    for dim in dimensions:
        buckets: Dict[str, List[int]] = defaultdict(list)
        for idx, ep in enumerate(episodes):
            val = str(getattr(ep, dim, "") or "").strip()
            if val:
                buckets[val].append(idx)
        for idxs in buckets.values():
            root = idxs[0]
            for other in idxs[1:]:
                union(root, other)

    comps: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)
    return [comps[k] for k in sorted(comps.keys())]


def build_provisional_specimen_split(
    episodes: Sequence[EpisodeRecord],
    *,
    dataset_sha256: str = "",
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    n_cv_folds: int = 5,
    seed: int = 42,
    split_manifest_id: Optional[str] = None,
    preserve_final_holdout_ids: Optional[Iterable[str]] = None,
) -> SplitManifest:
    """Build a PROVISIONAL grouped split strictly grouped by `physical_specimen_id` & tactile hashes.

    Also computes stratified group k-fold assignments (`folds`) on the non-holdout pool.
    Always stamps `split_status = "PROVISIONAL"` and verifies zero leakage via
    `assert_zero_group_leakage`.
    """
    dims = ("physical_specimen_id", "raw_tactile_sha256", "active_contact_tactile_sha256")
    locked_ids: Set[str] = {str(x).strip() for x in (preserve_final_holdout_ids or ()) if str(x).strip()}
    for ep in episodes:
        if ep.is_final_holdout:
            locked_ids.add(ep.canonical_key)

    comps = _group_connected_components(episodes, dims)

    locked_comps: List[List[int]] = []
    free_comps: List[List[int]] = []
    for comp in comps:
        if any(
            any(k in locked_ids for k in _episode_lookup_keys(episodes[i]))
            for i in comp
        ):
            locked_comps.append(comp)
        else:
            free_comps.append(comp)

    assignments: Dict[str, str] = {}
    final_holdout_keys: List[str] = []
    for comp in locked_comps:
        for i in comp:
            key = episodes[i].canonical_key
            assignments[key] = FINAL_HOLDOUT_SPLIT_NAME
            final_holdout_keys.append(key)

    by_label: Dict[str, List[List[int]]] = defaultdict(list)
    for comp in free_comps:
        dom = Counter(episodes[i].joint_label for i in comp).most_common(1)[0][0]
        by_label[dom].append(comp)

    rng = random.Random(int(seed))
    folds: Dict[str, int] = {}

    for lbl in sorted(by_label.keys()):
        c_list = list(by_label[lbl])
        rng.shuffle(c_list)
        n_c = len(c_list)

        # Assign k-fold indices across all non-holdout components for CV analysis
        effective_k = max(1, min(int(n_cv_folds), n_c))
        for idx, comp in enumerate(c_list):
            f_idx = idx % effective_k
            for i in comp:
                folds[episodes[i].canonical_key] = f_idx

        n_test = max(1, int(round(n_c * test_fraction))) if (test_fraction > 0 and n_c >= 3) else 0
        rem = n_c - n_test
        n_val = max(1, int(round(rem * val_fraction))) if (val_fraction > 0 and rem >= 2) else 0
        n_val = min(n_val, max(0, rem - 1))

        for idx, comp in enumerate(c_list):
            if idx < n_test:
                sp = "test"
            elif idx < n_test + n_val:
                sp = "val"
            else:
                sp = "train"
            for i in comp:
                assignments[episodes[i].canonical_key] = sp

    # Verify strict zero-leakage across every assigned split
    split_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        sp = assignments[ep.canonical_key]
        split_buckets[sp].append(_episode_to_dict(ep))
    leakage_audit = assert_zero_group_leakage(split_buckets, dimensions=("physical_specimen_id",))

    digest = hashlib.sha256(
        json.dumps(sorted(assignments.items())).encode("utf-8")
    ).hexdigest()[:10]
    manifest_id = split_manifest_id or f"provisional_specimen_seed{seed}_{digest}"

    return SplitManifest(
        split_manifest_id=manifest_id,
        split_status=SPLIT_STATUS_PROVISIONAL,
        grouping_strategy="physical_specimen_id",
        grouping_dimensions=dims,
        dataset_sha256=dataset_sha256,
        episode_assignments=assignments,
        final_holdout_ids=tuple(sorted(set(final_holdout_keys))),
        folds=folds,
        leakage_audit=leakage_audit,
        metadata={
            "seed": int(seed),
            "val_fraction": float(val_fraction),
            "test_fraction": float(test_fraction),
            "n_cv_folds": int(n_cv_folds),
            "provisional_notice": (
                "PROVISIONAL specimen-grouped split created by WS-D2 pending WS-B final "
                "corrected splits and frozen final holdout."
            ),
        },
    )


def build_provisional_group_split(
    episodes: Sequence[EpisodeRecord],
    *,
    group_field: str = "session_id",
    dataset_sha256: str = "",
    test_fraction: float = 0.25,
    seed: int = 42,
    split_manifest_id: Optional[str] = None,
    preserve_final_holdout_ids: Optional[Iterable[str]] = None,
) -> Tuple[Optional[SplitManifest], Dict[str, Any]]:
    """Build a PROVISIONAL split grouped by `session_id` or `device_id` (plus specimen/hash).

    Returns `(manifest, diagnostics)`. If metadata has fewer than 2 distinct non-empty
    groups for `group_field`, returns `(None, diagnostics)` explaining why the split is
    infeasible on the current metadata instead of silently faking a grouped split.
    """
    if group_field not in ("session_id", "device_id", "operator_id", "collection_date", "batch_id"):
        raise ValueError(f"Unsupported group_field: {group_field!r}")

    locked_ids: Set[str] = {str(x).strip() for x in (preserve_final_holdout_ids or ()) if str(x).strip()}
    for ep in episodes:
        if ep.is_final_holdout:
            locked_ids.add(ep.canonical_key)

    group_counts: Counter[str] = Counter()
    group_classes: Dict[str, Set[str]] = defaultdict(set)
    missing_count = 0
    for ep in episodes:
        if any(k in locked_ids for k in _episode_lookup_keys(ep)):
            continue
        gv = str(getattr(ep, group_field, "") or "").strip()
        if not gv:
            missing_count += 1
        else:
            group_counts[gv] += 1
            group_classes[gv].add(ep.joint_label)

    diagnostics: Dict[str, Any] = {
        "group_field": group_field,
        "distinct_groups": len(group_counts),
        "group_episode_counts": dict(sorted(group_counts.items())),
        "group_class_coverage": {k: len(v) for k, v in sorted(group_classes.items())},
        "missing_metadata_episodes": missing_count,
    }

    if len(group_counts) < 2:
        diagnostics["feasible"] = False
        diagnostics["reason"] = (
            f"Fewer than 2 distinct non-empty {group_field!r} values ({len(group_counts)}); "
            "cannot form a group-disjoint split."
        )
        return None, diagnostics

    dims = (group_field, "physical_specimen_id", "raw_tactile_sha256", "active_contact_tactile_sha256")
    comps = _group_connected_components(episodes, dims)

    locked_comps: List[List[int]] = []
    free_comps: List[List[int]] = []
    for comp in comps:
        if any(any(k in locked_ids for k in _episode_lookup_keys(episodes[i])) for i in comp):
            locked_comps.append(comp)
        else:
            free_comps.append(comp)

    if len(free_comps) < 2:
        diagnostics["feasible"] = False
        diagnostics["reason"] = (
            f"Connected components under {dims} collapsed to {len(free_comps)} component(s); "
            "cannot form disjoint train/test splits."
        )
        return None, diagnostics

    # Sort components deterministically by (class_coverage desc, size desc) and select test
    # component(s) that maximize held-out class diversity while staying near `test_fraction`.
    total_free = sum(len(c) for c in free_comps)
    target_test = max(1, int(round(total_free * test_fraction)))

    rng = random.Random(int(seed))
    indexed_comps = list(enumerate(free_comps))
    rng.shuffle(indexed_comps)
    # Prefer holding out groups with richer class coverage (so test metrics are informative)
    indexed_comps.sort(
        key=lambda pair: (
            len({episodes[i].joint_label for i in pair[1]}),
            -abs(len(pair[1]) - target_test),
        ),
        reverse=True,
    )

    test_indices: Set[int] = set()
    test_ep_count = 0
    for comp_idx, comp in indexed_comps:
        if len(test_indices) == len(free_comps) - 1:
            break  # Always keep at least 1 component in train
        if not test_indices or (test_ep_count < target_test and (test_ep_count + len(comp)) <= int(total_free * 0.55)):
            test_indices.add(comp_idx)
            test_ep_count += len(comp)

    assignments: Dict[str, str] = {}
    final_holdout_keys: List[str] = []
    for comp in locked_comps:
        for i in comp:
            k = episodes[i].canonical_key
            assignments[k] = FINAL_HOLDOUT_SPLIT_NAME
            final_holdout_keys.append(k)

    for comp_idx, comp in enumerate(free_comps):
        sp = "test" if comp_idx in test_indices else "train"
        for i in comp:
            assignments[episodes[i].canonical_key] = sp

    split_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        split_buckets[assignments[ep.canonical_key]].append(_episode_to_dict(ep))

    leakage_audit = assert_zero_group_leakage(
        split_buckets, dimensions=("physical_specimen_id", group_field)
    )
    digest = hashlib.sha256(
        json.dumps(sorted(assignments.items())).encode("utf-8")
    ).hexdigest()[:10]
    manifest_id = split_manifest_id or f"provisional_{group_field}_seed{seed}_{digest}"

    test_groups = sorted(
        {str(getattr(ep, group_field, "") or "") for ep in episodes if assignments[ep.canonical_key] == "test"} - {""}
    )
    train_groups = sorted(
        {str(getattr(ep, group_field, "") or "") for ep in episodes if assignments[ep.canonical_key] == "train"} - {""}
    )
    test_classes = sorted(
        {ep.joint_label for ep in episodes if assignments[ep.canonical_key] == "test"}
    )

    diagnostics["feasible"] = True
    diagnostics["test_groups"] = test_groups
    diagnostics["train_groups"] = train_groups
    diagnostics["test_episode_count"] = test_ep_count
    diagnostics["test_classes_covered"] = test_classes

    manifest = SplitManifest(
        split_manifest_id=manifest_id,
        split_status=SPLIT_STATUS_PROVISIONAL,
        grouping_strategy=group_field,
        grouping_dimensions=dims,
        dataset_sha256=dataset_sha256,
        episode_assignments=assignments,
        final_holdout_ids=tuple(sorted(set(final_holdout_keys))),
        leakage_audit=leakage_audit,
        metadata={
            "seed": int(seed),
            "test_fraction": float(test_fraction),
            "diagnostics": diagnostics,
            "provisional_notice": (
                f"PROVISIONAL {group_field}-grouped split created by WS-D2 pending WS-B final splits."
            ),
        },
    )
    return manifest, diagnostics


def load_external_split_manifest(path: Path) -> SplitManifest:
    """Pluggable loader for WS-B final or custom external split manifest JSON files."""
    return SplitManifest.load(path)
