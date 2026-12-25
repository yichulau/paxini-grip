"""Tier-2 Validation Integrity, Group-Split Anti-Leakage & Hardened No-Regression Gate (Section 17).

Enforces:
  1. Strict group-based train / val / protected-benchmark separation across:
       - physical_specimen_id (mandatory: repeated pinches NEVER split across train/val/test)
       - batch_id
       - collection_date
       - operator_id
       - device_id (glove device)
       - site_id
     with explicit zero-leakage assertions (`assert_zero_group_leakage`).
  2. Versioned, locked protected final benchmark split strictly separate from `val` selection
     and temperature calibration (`ProtectedBenchmarkSplit`).
  3. Comprehensive evaluation metrics suite (`compute_comprehensive_metrics`):
       - overall accuracy, Macro F1
       - per-class precision, recall, F1, support
       - confusion matrix
       - false acceptance rate (FAR), false rejection rate (FRR)
       - unknown-object (OOD) detection metrics
       - confidence calibration (ECE, Brier score)
       - unseen operator metrics & unseen glove metrics
       - inference latency (p50, p95, mean ms)
       - prediction stability (within-specimen & perturbation consistency)
  4. Hardened No-Regression Gate (`evaluate_promotion_gate`):
       - default tolerated accuracy drop = 0.0 pp
       - minimum episode & unique physical specimen evidence requirements
       - per-class recall/F1 floor & max-drop enforcement
       - forbids promotion solely on unchanged aggregate accuracy
       - blocks `--force-promote` in automated/production mode (fail-closed)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .blind_classifier import DEFAULT_QA_STATUS_MAP, EpisodeTensors, TacNet91Hz

GROUP_SPLIT_DIMENSIONS: Tuple[str, ...] = (
    "physical_specimen_id",
    "batch_id",
    "collection_date",
    "operator_id",
    "device_id",
    "site_id",
)

BENCHMARK_LOCK_SCHEMA = "paxini_protected_benchmark_v2"

BENCHMARK_ROLE_HISTORICAL_REFERENCE = "historical_reference"
BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL = "prospective_physical"
VALID_BENCHMARK_ROLES: Tuple[str, ...] = (
    BENCHMARK_ROLE_HISTORICAL_REFERENCE,
    BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
)


class GroupLeakageError(AssertionError):
    """Raised when any protected group overlaps across train / val / benchmark splits."""


class BenchmarkContaminationError(GroupLeakageError):
    """Raised when known pretrained training specimens contaminate an evaluation benchmark."""


class ForcePromoteForbiddenError(PermissionError):
    """Raised when `--force-promote` is attempted in automated or production mode."""


def _item_group_value(item: Dict[str, Any], dim: str) -> str:
    if dim == "physical_specimen_id":
        return str(item.get("physical_specimen_id") or item.get("sample_id") or "").strip()
    if dim == "raw_tactile_sha256":
        return str(item.get("raw_tactile_sha256") or item.get("content_sha256") or "").strip().lower()
    if dim == "active_contact_tactile_sha256":
        return str(item.get("active_contact_tactile_sha256") or "").strip().lower()
    if dim == "collection_date":
        raw = str(item.get("collection_date") or "").strip()
        if raw:
            return raw
        ts = str(item.get("timestamp") or item.get("recorded_at_utc") or "").strip()
        return ts[:10] if len(ts) >= 10 else ""
    if dim == "device_id":
        return str(item.get("device_id") or item.get("glove_id") or "").strip()
    return str(item.get(dim) or "").strip()


def _disjoint_group_components(
    items: Sequence[Dict[str, Any]],
    *,
    enforce_dimensions: Sequence[str] = GROUP_SPLIT_DIMENSIONS,
) -> List[List[int]]:
    """Cluster episodes into connected components that share ANY enforced group attribute.

    Uses union-find so episodes sharing the same physical specimen, batch, date, operator,
    glove, or site (for dimensions present & configured) stay atomically in one split.
    """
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

    for dim in enforce_dimensions:
        by_val: Dict[str, List[int]] = defaultdict(list)
        for idx, it in enumerate(items):
            v = _item_group_value(it, dim)
            if v:
                by_val[v].append(idx)
        for idxs in by_val.values():
            first = idxs[0]
            for other in idxs[1:]:
                union(first, other)

    comps: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)
    return [comps[k] for k in sorted(comps.keys())]


def assert_zero_group_leakage(
    splits: Dict[str, Sequence[Dict[str, Any]]],
    *,
    dimensions: Sequence[str] = GROUP_SPLIT_DIMENSIONS,
) -> Dict[str, Any]:
    """Assert zero overlap across train / val / benchmark splits on every specified dimension.

    Always verifies ``physical_specimen_id`` (repeated pinches of the same specimen MUST
    never cross splits) AND ``raw_tactile_sha256`` (identical raw tactile arrays MUST never
    cross splits even under different specimen IDs) plus every other specified dimension.
    """
    split_names = sorted(splits.keys())
    checked: Dict[str, Dict[str, int]] = {}
    violations: List[str] = []

    check_dims = list(dict.fromkeys(["physical_specimen_id", *dimensions]))
    for hash_dim in ("raw_tactile_sha256", "active_contact_tactile_sha256"):
        has_vals = any(
            bool(_item_group_value(it, hash_dim))
            for sp in split_names
            for it in splits[sp]
        )
        if has_vals and hash_dim not in check_dims:
            check_dims.append(hash_dim)

    for dim in check_dims:
        sets_by_split: Dict[str, Set[str]] = {}
        for sp in split_names:
            vals = {_item_group_value(it, dim) for it in splits[sp]}
            vals.discard("")
            sets_by_split[sp] = vals
        checked[dim] = {sp: len(v) for sp, v in sets_by_split.items()}

        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                overlap = sorted(sets_by_split[s1] & sets_by_split[s2])
                if overlap:
                    violations.append(
                        f"Group leakage on '{dim}' between '{s1}' and '{s2}': {overlap[:5]} "
                        f"(total {len(overlap)} overlapping groups)"
                    )

    if violations:
        raise GroupLeakageError("; ".join(violations))
    return {"leakage_count": 0, "checked_dimensions": checked}


def assert_no_pretrained_training_contamination(
    benchmark_items: Sequence[Dict[str, Any]],
    *,
    known_train_specimens: Optional[Iterable[str]] = None,
    known_train_raw_hashes: Optional[Iterable[str]] = None,
    context: str = "evaluation benchmark",
) -> Dict[str, Any]:
    """Fail-closed check guaranteeing 0 overlap between an evaluation benchmark and known training specimens."""
    train_specs = {str(s).strip() for s in (known_train_specimens or ()) if str(s).strip()}
    train_hashes = {str(h).strip().lower() for h in (known_train_raw_hashes or ()) if str(h).strip()}

    contaminated_eps: List[str] = []
    contaminated_specs: Set[str] = set()
    contaminated_hashes: Set[str] = set()

    for it in benchmark_items:
        ep_id = str(it.get("episode_id") or "")
        sid = _item_group_value(it, "physical_specimen_id")
        alt_sid = str(it.get("sample_id") or "").strip()
        raw_h = _item_group_value(it, "raw_tactile_sha256")
        hit_spec = (sid in train_specs) or (bool(alt_sid) and alt_sid in train_specs)
        hit_hash = bool(raw_h) and (raw_h in train_hashes)
        if hit_spec or hit_hash:
            contaminated_eps.append(ep_id)
            if sid in train_specs:
                contaminated_specs.add(sid)
            if alt_sid in train_specs:
                contaminated_specs.add(alt_sid)
            if hit_hash:
                contaminated_hashes.add(raw_h)

    if contaminated_eps:
        raise BenchmarkContaminationError(
            f"Pretrained training contamination detected in {context}: "
            f"{len(contaminated_eps)}/{len(benchmark_items)} benchmark episodes "
            f"({len(contaminated_specs)} specimens, {len(contaminated_hashes)} raw hashes) "
            f"overlap known training pool (sample specimens: {sorted(contaminated_specs)[:5]})"
        )
    return {
        "contaminated_episodes": 0,
        "contaminated_specimens": 0,
        "checked_benchmark_episodes": len(benchmark_items),
        "known_train_specimens_checked": len(train_specs),
    }


def build_prospective_physical_benchmark(
    items: Sequence[Dict[str, Any]],
    *,
    historical_specimen_ids: Optional[Iterable[str]] = None,
    known_train_specimens: Optional[Iterable[str]] = None,
    historical_raw_hashes: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Build a fresh prospective evaluation dataset exclusively from newly collected physical worker specimens.

    Excludes every historical specimen (both historical training and historical reference benchmark
    specimens), every known pretrained training specimen, every historical raw tactile hash, and
    every non-physical provenance episode.
    """
    from .episode_qc import is_production_eligible_provenance

    excluded_specs = {
        str(s).strip()
        for s in (*(historical_specimen_ids or ()), *(known_train_specimens or ()))
        if str(s).strip()
    }
    excluded_hashes = {str(h).strip().lower() for h in (historical_raw_hashes or ()) if str(h).strip()}

    prospective_items: List[Dict[str, Any]] = []
    excluded_historical_episodes = 0
    excluded_non_physical_episodes = 0

    for it in items:
        prov_ok, _prov_reason = is_production_eligible_provenance(
            it,
            trust_legacy_missing=False,
            allow_non_physical=False,
        )
        if not prov_ok:
            excluded_non_physical_episodes += 1
            continue
        sid = _item_group_value(it, "physical_specimen_id")
        alt_sid = str(it.get("sample_id") or "").strip()
        raw_h = _item_group_value(it, "raw_tactile_sha256")
        if (
            (sid and sid in excluded_specs)
            or (alt_sid and alt_sid in excluded_specs)
            or (raw_h and raw_h in excluded_hashes)
        ):
            excluded_historical_episodes += 1
            continue
        prospective_items.append(it)

    assert_no_pretrained_training_contamination(
        prospective_items,
        known_train_specimens=excluded_specs,
        known_train_raw_hashes=excluded_hashes,
        context="prospective_physical benchmark",
    )
    prospective_sids = sorted(
        {_item_group_value(it, "physical_specimen_id") for it in prospective_items if _item_group_value(it, "physical_specimen_id")}
    )
    prospective_classes = sorted(
        {str(it.get("label") or it.get("object_label") or "") for it in prospective_items if str(it.get("label") or it.get("object_label") or "")}
    )
    return {
        "benchmark_role": BENCHMARK_ROLE_PROSPECTIVE_PHYSICAL,
        "independent_evaluation": True,
        "n_episodes": len(prospective_items),
        "unique_specimens": len(prospective_sids),
        "specimen_ids": prospective_sids,
        "classes": prospective_classes,
        "excluded_historical_episodes": excluded_historical_episodes,
        "excluded_non_physical_episodes": excluded_non_physical_episodes,
        "items": prospective_items,
    }


def build_strict_group_splits(
    items: Sequence[Dict[str, Any]],
    *,
    protected_benchmark_specimens: Optional[Set[str]] = None,
    forbidden_benchmark_specimens: Optional[Set[str]] = None,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 42,
    enforce_dimensions: Sequence[str] = ("physical_specimen_id",),
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Assign items to strictly disjoint `train`, `val`, and `benchmark` (test) splits.

    - Preserves any locked `protected_benchmark_specimens` strictly inside `benchmark`.
    - Hard-excludes any `forbidden_benchmark_specimens` (e.g., known pretrained training
      specimens or historical specimens in prospective mode) from EVER entering `benchmark`.
    - Clusters episodes by all `enforce_dimensions` (at minimum `physical_specimen_id` and
      `raw_tactile_sha256` when present) so no enforced group or identical raw tactile
      recording can ever straddle two splits.
    - Runs `assert_zero_group_leakage` and `assert_no_pretrained_training_contamination` before returning.
    """
    dims = list(dict.fromkeys(["physical_specimen_id", *enforce_dimensions]))
    for hash_dim in ("raw_tactile_sha256", "active_contact_tactile_sha256"):
        if any(_item_group_value(it, hash_dim) for it in items) and hash_dim not in dims:
            dims.append(hash_dim)
    comps = _disjoint_group_components(items, enforce_dimensions=dims)

    locked_bench = {str(s).strip() for s in (protected_benchmark_specimens or set()) if str(s).strip()}
    forbidden_bench = {str(s).strip() for s in (forbidden_benchmark_specimens or set()) if str(s).strip()}

    overlap_locked_forbidden = sorted(locked_bench & forbidden_bench)
    if overlap_locked_forbidden:
        raise BenchmarkContaminationError(
            "Locked protected_benchmark_specimens overlaps forbidden_benchmark_specimens "
            f"(known training/excluded specimens): {overlap_locked_forbidden[:5]} "
            f"(total {len(overlap_locked_forbidden)})"
        )

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []
    bench_items: List[Dict[str, Any]] = []

    locked_comps: List[List[int]] = []
    free_comps: List[List[int]] = []
    for comp in comps:
        comp_sids = {_item_group_value(items[i], "physical_specimen_id") for i in comp}
        comp_alt_sids = {str(items[i].get("sample_id") or "").strip() for i in comp} - {""}
        all_comp_sids = comp_sids | comp_alt_sids
        if all_comp_sids & locked_bench:
            if all_comp_sids & forbidden_bench:
                raise BenchmarkContaminationError(
                    "Enforced group component links locked benchmark specimen(s) "
                    f"{sorted(all_comp_sids & locked_bench)[:3]} with forbidden training specimen(s) "
                    f"{sorted(all_comp_sids & forbidden_bench)[:3]}"
                )
            locked_comps.append(comp)
        else:
            free_comps.append(comp)

    for comp in locked_comps:
        for i in comp:
            bench_items.append(items[i])

    # Group free components by dominant label for stratified class coverage
    by_label: Dict[str, List[List[int]]] = defaultdict(list)
    for comp in free_comps:
        lbl_counts = Counter(str(items[i].get("label") or items[i].get("object_label") or "") for i in comp)
        dom = lbl_counts.most_common(1)[0][0] if lbl_counts else ""
        by_label[dom].append(comp)

    rng = random.Random(int(seed))
    for lbl in sorted(by_label.keys()):
        c_list = list(by_label[lbl])
        rng.shuffle(c_list)

        # Separate components eligible for benchmark from components forbidden from benchmark
        bench_eligible: List[List[int]] = []
        bench_forbidden: List[List[int]] = []
        for comp in c_list:
            comp_sids = {_item_group_value(items[i], "physical_specimen_id") for i in comp}
            comp_alt_sids = {str(items[i].get("sample_id") or "").strip() for i in comp} - {""}
            if (comp_sids | comp_alt_sids) & forbidden_bench:
                bench_forbidden.append(comp)
            else:
                bench_eligible.append(comp)

        n_c = len(c_list)
        n_elig = len(bench_eligible)

        # Count how many benchmark components already cover this class
        bench_has_lbl = any(
            str(it.get("label") or it.get("object_label") or "") == lbl for it in bench_items
        )
        n_bench = 0
        if n_elig > 0:
            if not bench_has_lbl and test_fraction > 0.0 and n_c >= 2:
                n_bench = max(1, int(round(n_elig * test_fraction)))
                # Always leave at least 1 component outside benchmark when n_c >= 2
                max_bench = n_elig if bench_forbidden else max(1, n_elig - 1)
                n_bench = min(n_bench, max_bench)
            elif test_fraction > 0.0 and n_c >= 3 and not locked_bench:
                n_bench = max(1, int(round(n_elig * test_fraction)))
                max_bench = n_elig if len(bench_forbidden) >= 2 else max(0, n_elig - (2 - len(bench_forbidden)))
                n_bench = min(n_bench, max(1, max_bench)) if max_bench > 0 else 0

        for comp in bench_eligible[:n_bench]:
            bench_items.extend(items[i] for i in comp)

        selected_bench_ids = {id(comp) for comp in bench_eligible[:n_bench]}
        rem_comps = [comp for comp in c_list if id(comp) not in selected_bench_ids]
        rem_after_bench = len(rem_comps)
        n_val = 0
        if val_fraction > 0.0 and rem_after_bench >= 2:
            n_val = max(1, int(round(rem_after_bench * val_fraction)))
            n_val = min(n_val, rem_after_bench - 1)

        for idx, comp in enumerate(rem_comps):
            if idx < n_val:
                val_items.extend(items[i] for i in comp)
            else:
                train_items.extend(items[i] for i in comp)

    splits = {"train": train_items, "val": val_items, "benchmark": bench_items}
    audit = assert_zero_group_leakage(splits, dimensions=dims)
    if forbidden_bench:
        contam_audit = assert_no_pretrained_training_contamination(
            bench_items,
            known_train_specimens=forbidden_bench,
            context="build_strict_group_splits benchmark",
        )
        audit["pretrained_contamination_check"] = contam_audit
    return splits, audit


class ProtectedBenchmarkSplit:
    """Versioned, locked final benchmark split persisted on disk strictly separate from `val`."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> Optional[Dict[str, Any]]:
        if not self.path.exists():
            return None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        # Verify checksum integrity if present
        expected = data.get("benchmark_sha256")
        if expected:
            sids = sorted(str(s) for s in data.get("benchmark_specimen_ids", []))
            actual = hashlib.sha256(json.dumps(sids).encode("utf-8")).hexdigest()
            if actual != expected:
                raise ValueError(
                    f"Protected benchmark split integrity check failed ({self.path}): "
                    f"expected {expected}, got {actual}"
                )
        return data

    def save_or_verify(
        self,
        *,
        benchmark_specimen_ids: Iterable[str],
        benchmark_classes: Optional[Iterable[str]] = None,
        version: Optional[str] = None,
        allow_append_new_classes: bool = False,
        benchmark_role: str = BENCHMARK_ROLE_HISTORICAL_REFERENCE,
        excluded_specimen_ids: Optional[Iterable[str]] = None,
        independent_evaluation: Optional[bool] = None,
        membership_source: str = "",
    ) -> Dict[str, Any]:
        """Lock benchmark specimen IDs; refuses to drop or mutate already-locked specimens."""
        if benchmark_role not in VALID_BENCHMARK_ROLES:
            raise ValueError(
                f"Invalid benchmark_role {benchmark_role!r}; expected one of {VALID_BENCHMARK_ROLES}"
            )
        new_sids = sorted({str(s).strip() for s in benchmark_specimen_ids if str(s).strip()})
        new_classes = sorted({str(c).strip() for c in (benchmark_classes or ()) if str(c).strip()})
        excl_sids = sorted({str(s).strip() for s in (excluded_specimen_ids or ()) if str(s).strip()})
        overlap = sorted(set(new_sids) & set(excl_sids))
        if overlap:
            raise BenchmarkContaminationError(
                f"Refusing to save protected benchmark ({benchmark_role}): "
                f"{len(overlap)} benchmark specimen(s) overlap excluded/training pool ({overlap[:5]})"
            )
        existing = self.load()
        if existing is not None:
            old_role = str(existing.get("benchmark_role") or BENCHMARK_ROLE_HISTORICAL_REFERENCE)
            if old_role != benchmark_role:
                raise ValueError(
                    f"Protected benchmark role mismatch at {self.path}: locked as {old_role!r}, "
                    f"cannot silently switch to {benchmark_role!r}"
                )
            old_sids = sorted(str(s) for s in existing.get("benchmark_specimen_ids", []))
            old_classes = sorted(str(c) for c in existing.get("benchmark_classes", []))
            old_overlap = sorted(set(old_sids) & set(excl_sids))
            if old_overlap:
                raise BenchmarkContaminationError(
                    f"Existing locked protected benchmark at {self.path} contains {len(old_overlap)} "
                    f"excluded/pretrained-training specimen(s): {old_overlap[:5]}"
                )
            missing = set(old_sids) - set(new_sids)
            if missing:
                raise ValueError(
                    f"Protected benchmark split is LOCKED; cannot remove locked specimens: {sorted(missing)}"
                )
            if set(new_sids) == set(old_sids):
                return existing
            if not allow_append_new_classes:
                raise ValueError(
                    "Protected benchmark split is LOCKED; refusing to alter benchmark specimens "
                    "(pass allow_append_new_classes=True only when genuinely new classes are added)."
                )
            ver = version or f"v{int(str(existing.get('version', 'v1')).lstrip('v')) + 1}"
            merged = sorted(set(old_sids) | set(new_sids))
            merged_classes = sorted(set(old_classes) | set(new_classes))
        else:
            ver = version or "v1"
            merged = new_sids
            merged_classes = new_classes

        sha = hashlib.sha256(json.dumps(merged).encode("utf-8")).hexdigest()
        excl_sha = (
            hashlib.sha256(json.dumps(excl_sids).encode("utf-8")).hexdigest()
            if excl_sids
            else None
        )
        payload = {
            "schema": BENCHMARK_LOCK_SCHEMA,
            "version": ver,
            "benchmark_role": benchmark_role,
            "locked": True,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "benchmark_specimen_ids": merged,
            "benchmark_classes": merged_classes,
            "specimen_count": len(merged),
            "benchmark_sha256": sha,
            "excluded_specimen_ids_count": len(excl_sids),
            "excluded_specimen_ids_sha256": excl_sha,
            "independent_evaluation": independent_evaluation,
            "membership_source": str(membership_source or ""),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return payload


# ---------------------------------------------------------------------------
# Comprehensive Validation Metrics Suite (Section 17)
# ---------------------------------------------------------------------------


def _compute_ece_and_brier(
    probs_list: Sequence[Dict[str, float]],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    *,
    n_bins: int = 10,
) -> Tuple[float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0

    confs = np.zeros((n,), dtype=np.float64)
    accs = np.zeros((n,), dtype=np.float64)
    brier_sum = 0.0
    cls_list = list(classes)

    for i, (pmap, yt, yp) in enumerate(zip(probs_list, y_true, y_pred)):
        confs[i] = float(pmap.get(yp, max(pmap.values()) if pmap else 0.0))
        accs[i] = 1.0 if yt == yp else 0.0
        for c in cls_list:
            p_c = float(pmap.get(c, 0.0))
            y_c = 1.0 if yt == c else 0.0
            brier_sum += (p_c - y_c) ** 2

    brier = float(brier_sum / max(1, n * max(1, len(cls_list))))

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 5), round(float(brier), 5)


def _compute_basic_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
            "confusion_matrix": {},
        }
    cls_sorted = sorted(set(classes) | set(y_true))
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    per_class: Dict[str, Dict[str, Any]] = {}
    cm: Dict[str, Dict[str, int]] = {c: {c2: 0 for c2 in sorted(set(cls_sorted) | set(y_pred))} for c in cls_sorted}
    for yt, yp in zip(y_true, y_pred):
        cm.setdefault(yt, {})[yp] = cm.get(yt, {}).get(yp, 0) + 1

    f1s: List[float] = []
    for c in cls_sorted:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_class[c] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(support),
        }

    return {
        "n": n,
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "per_class_recall": {c: per_class[c]["recall"] for c in cls_sorted},
        "confusion_matrix": cm,
    }


def compute_comprehensive_metrics(
    model: TacNet91Hz,
    eval_items: Sequence[Dict[str, Any]],
    *,
    train_items: Optional[Sequence[Dict[str, Any]]] = None,
    unknown_items: Optional[Sequence[Dict[str, Any]]] = None,
    allowed_classes: Optional[Sequence[str]] = None,
    pass_qa_statuses: Set[str] = frozenset({"PASS"}),
    stability_noise_std: float = 0.015,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute every required Section 17 evaluation metric deterministically."""
    allowed = set(allowed_classes) if allowed_classes is not None else None
    items = [
        it for it in eval_items
        if allowed is None or str(it.get("label") or it.get("object_label")) in allowed
    ]
    if not items:
        return {
            "n": 0,
            "unique_specimens": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
            "per_class_recall": {},
            "confusion_matrix": {},
            "false_acceptance_rate": 0.0,
            "false_rejection_rate": 0.0,
            "unknown_object_detection": {
                "n_known": 0,
                "n_unknown": 0,
                "false_ood_alarm_rate": 0.0,
                "unknown_detection_rate": None,
                "mean_known_ood_distance": 0.0,
                "mean_unknown_ood_distance": None,
            },
            "calibration": {"ece": 0.0, "brier_score": 0.0},
            "unseen_operator_metrics": {"n": 0, "operators": [], "accuracy": None, "macro_f1": None},
            "unseen_glove_metrics": {"n": 0, "devices": [], "accuracy": None, "macro_f1": None},
            "inference_latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
            "prediction_stability": {"within_specimen_agreement": None, "perturbation_agreement": 0.0},
        }

    qa_map = dict(DEFAULT_QA_STATUS_MAP)
    qa_map.update(model.qa_status_map)

    y_true: List[str] = []
    y_pred: List[str] = []
    probs_list: List[Dict[str, float]] = []
    latencies_ms: List[float] = []
    known_ood_flags: List[bool] = []
    known_ood_dists: List[float] = []
    by_specimen_preds: Dict[str, List[str]] = defaultdict(list)

    # Stability perturbation RNG
    rng = np.random.default_rng(seed)
    pert_agreements: List[float] = []

    # FAR / FRR counters (industrial QA pass/reject perspective)
    n_true_reject = 0
    n_false_accept = 0
    n_true_pass = 0
    n_false_reject = 0

    train_ops = {_item_group_value(it, "operator_id") for it in (train_items or ())} - {""}
    train_devs = {_item_group_value(it, "device_id") for it in (train_items or ())} - {""}
    unseen_op_true: List[str] = []
    unseen_op_pred: List[str] = []
    unseen_op_ids: Set[str] = set()
    unseen_dev_true: List[str] = []
    unseen_dev_pred: List[str] = []
    unseen_dev_ids: Set[str] = set()

    specimens: Set[str] = set()

    for it in items:
        ep: EpisodeTensors = it["tensors"]
        yt = str(it.get("label") or it.get("object_label"))
        sid = _item_group_value(it, "physical_specimen_id") or str(it.get("episode_id") or "")
        if sid:
            specimens.add(sid)

        t0 = time.perf_counter()
        pred = model.predict(ep)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        yp = str(pred.predicted_class)
        y_true.append(yt)
        y_pred.append(yp)
        probs_list.append(dict(pred.probabilities))
        known_ood_flags.append(bool(pred.is_ood))
        known_ood_dists.append(float(pred.ood_distance))
        if sid:
            by_specimen_preds[sid].append(yp)

        # QA Pass vs Reject/Non-Bread FAR & FRR
        true_is_pass = qa_map.get(yt, "PASS") in pass_qa_statuses
        pred_is_pass = (not pred.is_ood) and (qa_map.get(yp, "PASS") in pass_qa_statuses)
        if true_is_pass:
            n_true_pass += 1
            if not pred_is_pass:
                n_false_reject += 1
        else:
            n_true_reject += 1
            if pred_is_pass:
                n_false_accept += 1

        # Unseen operator / unseen glove tracking
        op = _item_group_value(it, "operator_id")
        if op and train_ops and op not in train_ops:
            unseen_op_true.append(yt)
            unseen_op_pred.append(yp)
            unseen_op_ids.add(op)
        dev = _item_group_value(it, "device_id")
        if dev and train_devs and dev not in train_devs:
            unseen_dev_true.append(yt)
            unseen_dev_pred.append(yp)
            unseen_dev_ids.add(dev)

        # Tiny input perturbation stability check
        noisy_phys = ep.x_phys + rng.normal(0.0, stability_noise_std, size=ep.x_phys.shape).astype(np.float32) * np.maximum(np.abs(ep.x_phys), 1e-2)
        noisy_seq = ep.x_seq + rng.normal(0.0, stability_noise_std, size=ep.x_seq.shape).astype(np.float32)
        _, p_noisy, _, _, _ = model.forward(noisy_phys, noisy_seq)
        yp_noisy = model.class_names[int(np.argmax(p_noisy))]
        pert_agreements.append(1.0 if yp_noisy == yp else 0.0)

    classes = sorted(set(model.class_names) | set(y_true))
    basic = _compute_basic_classification_metrics(y_true, y_pred, classes)
    ece, brier = _compute_ece_and_brier(probs_list, y_true, y_pred, classes)

    far = round(n_false_accept / n_true_reject, 4) if n_true_reject > 0 else 0.0
    frr = round(n_false_reject / n_true_pass, 4) if n_true_pass > 0 else 0.0

    # Unknown-object (OOD) detection metrics
    unk_flags: List[bool] = []
    unk_dists: List[float] = []
    if unknown_items:
        for uit in unknown_items:
            upred = model.predict(uit["tensors"])
            unk_flags.append(bool(upred.is_ood))
            unk_dists.append(float(upred.ood_distance))

    ood_metrics = {
        "n_known": len(known_ood_flags),
        "n_unknown": len(unk_flags),
        "false_ood_alarm_rate": round(float(np.mean(known_ood_flags)), 4) if known_ood_flags else 0.0,
        "unknown_detection_rate": round(float(np.mean(unk_flags)), 4) if unk_flags else None,
        "mean_known_ood_distance": round(float(np.mean(known_ood_dists)), 4) if known_ood_dists else 0.0,
        "mean_unknown_ood_distance": round(float(np.mean(unk_dists)), 4) if unk_dists else None,
    }

    # Unseen operator & unseen glove slices
    if unseen_op_true:
        op_m = _compute_basic_classification_metrics(unseen_op_true, unseen_op_pred, classes)
        unseen_op_summary = {
            "n": op_m["n"],
            "operators": sorted(unseen_op_ids),
            "accuracy": op_m["accuracy"],
            "macro_f1": op_m["macro_f1"],
        }
    else:
        unseen_op_summary = {"n": 0, "operators": [], "accuracy": None, "macro_f1": None}

    if unseen_dev_true:
        dev_m = _compute_basic_classification_metrics(unseen_dev_true, unseen_dev_pred, classes)
        unseen_dev_summary = {
            "n": dev_m["n"],
            "devices": sorted(unseen_dev_ids),
            "accuracy": dev_m["accuracy"],
            "macro_f1": dev_m["macro_f1"],
        }
    else:
        unseen_dev_summary = {"n": 0, "devices": [], "accuracy": None, "macro_f1": None}

    # Within-specimen prediction stability (for specimens with >= 2 pinches)
    spec_consistencies: List[float] = []
    for preds_s in by_specimen_preds.values():
        if len(preds_s) >= 2:
            top_cnt = Counter(preds_s).most_common(1)[0][1]
            spec_consistencies.append(top_cnt / len(preds_s))

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        **basic,
        "unique_specimens": len(specimens),
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
        "unknown_object_detection": ood_metrics,
        "calibration": {
            "ece": ece,
            "brier_score": brier,
        },
        "unseen_operator_metrics": unseen_op_summary,
        "unseen_glove_metrics": unseen_dev_summary,
        "inference_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "mean": round(float(np.mean(lat_arr)), 4),
        },
        "prediction_stability": {
            "within_specimen_agreement": (
                round(float(np.mean(spec_consistencies)), 4) if spec_consistencies else None
            ),
            "perturbation_agreement": round(float(np.mean(pert_agreements)), 4) if pert_agreements else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Hardened No-Regression Gate (Section 17)
# ---------------------------------------------------------------------------


@dataclass
class NoRegressionGateConfig:
    """Hardened promotion gate thresholds (zero tolerated accuracy drop by default)."""

    max_drop_pp: float = 0.0                    # Hardened from 1.0 pp -> 0.0 pp!
    max_macro_f1_drop_pp: float = 0.0           # Zero tolerated Macro-F1 drop!
    min_eval_episodes: int = 8                  # Minimum holdout episode evidence
    min_eval_specimens: int = 2                 # Minimum unique physical specimens
    min_per_class_recall: float = 0.40          # Per-class recall floor
    max_per_class_recall_drop_pp: float = 5.0   # Max tolerated per-class recall drop
    max_per_class_f1_drop_pp: float = 5.0       # Max tolerated per-class F1 drop
    max_far_increase_pp: float = 2.0            # Max tolerated FAR increase
    allow_unchanged_only: bool = False          # Forbid promoting solely on unchanged aggregate accuracy
    production_mode: bool = True                # Block --force-promote in production/automated runs
    allow_auto_promote: bool = True             # Set False to disable automatic promotion (e.g. collection-only pilot)
    reject_experimental_candidates: bool = True # Fail-closed: experimental candidates cannot replace production


@dataclass
class PromotionDecision:
    """Structured promotion gate outcome with explicit audit reasons."""

    promoted: bool
    decision_code: str  # PROMOTED | HELD_REGRESSION | HELD_INSUFFICIENT_DATA | HELD_NO_IMPROVEMENT | HELD_COLLECTION_ONLY_MODE | HELD_EXPERIMENTAL_CANDIDATE | HELD_UNVERIFIED_EVALUATION | FORCED_NONPROD
    reasons: List[str] = field(default_factory=list)
    metrics_delta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "promoted": bool(self.promoted),
            "decision_code": self.decision_code,
            "reasons": list(self.reasons),
            "metrics_delta": dict(self.metrics_delta),
        }


def enforce_force_promote_guard(
    *,
    force_promote: bool,
    production_mode: bool,
    manual_override_nonprod: bool = False,
    override_reason: str = "",
) -> bool:
    """Fail-closed guard blocking `--force-promote` in automated production training."""
    if not force_promote:
        return False
    automated_env = os.environ.get("PAXINI_AUTOMATED_TRAINING", "").strip().lower() in ("1", "true", "yes")
    if production_mode or automated_env:
        raise ForcePromoteForbiddenError(
            "--force-promote is strictly forbidden in automated/production continuous training. "
            "Use non-production manual override (`production_mode=False`, `manual_override_nonprod=True`, "
            "with an explicit documented `override_reason`) only outside automated production runs."
        )
    if not manual_override_nonprod or not str(override_reason or "").strip():
        raise ForcePromoteForbiddenError(
            "--force-promote requires explicit `manual_override_nonprod=True` and non-empty `override_reason`."
        )
    return True


def evaluate_promotion_gate(
    cand_metrics: Dict[str, Any],
    prod_metrics: Optional[Dict[str, Any]],
    *,
    cand_overlap_metrics: Optional[Dict[str, Any]] = None,
    config: Optional[NoRegressionGateConfig] = None,
    cand_unique_specimens_total: Optional[int] = None,
    prod_unique_specimens_total: Optional[int] = None,
    cand_classes: Optional[Sequence[str]] = None,
    prod_classes: Optional[Sequence[str]] = None,
    force_promote: bool = False,
    manual_override_nonprod: bool = False,
    override_reason: str = "",
    pilot_collection_only: bool = False,
    candidate_is_experimental: bool = False,
    independent_evaluation: Optional[bool] = None,
    evaluation_independence_reason: str = "",
) -> PromotionDecision:
    """Apply the hardened Section 17 No-Regression Gate.

    - Fail-closed guards:
      * Blocks ``--force-promote`` in production/automated mode.
      * Blocks automatic replacement of production in collection-only / pilot mode
        (``pilot_collection_only=True`` or ``config.allow_auto_promote=False``).
      * Blocks experimental candidates (``candidate_is_experimental=True``) from
        automatically replacing production.
      * Blocks automatic promotion over an existing production model when
        ``independent_evaluation is False`` (unknown/unverified pretrained training membership).
    - Enforces minimum evidence (`min_eval_episodes`, `min_eval_specimens`) and
      per-class recall floor (`min_per_class_recall`) across ALL candidate classes
      in `cand_metrics` (including newly added classes!).
    - Compares `cand_overlap_metrics` (falling back to `cand_metrics` when omitted)
      against `prod_metrics` for aggregate and per-class regression deltas on existing classes.
    """
    cfg = config or NoRegressionGateConfig()

    # Check force-promote guard first (fail-closed in production/automated mode)
    force_allowed = enforce_force_promote_guard(
        force_promote=force_promote,
        production_mode=cfg.production_mode,
        manual_override_nonprod=manual_override_nonprod,
        override_reason=override_reason,
    )

    # Hard guard: collection-only / pilot mode & disabled auto-promotion NEVER replace production
    if pilot_collection_only or not cfg.allow_auto_promote:
        return PromotionDecision(
            promoted=False,
            decision_code="HELD_COLLECTION_ONLY_MODE",
            reasons=[
                "Automatic model promotion is disabled in collection-only / pilot mode "
                "(production model preserved unchanged)."
            ],
        )

    # Hard guard: experimental candidates NEVER automatically replace production
    if candidate_is_experimental and cfg.reject_experimental_candidates:
        return PromotionDecision(
            promoted=False,
            decision_code="HELD_EXPERIMENTAL_CANDIDATE",
            reasons=[
                "Experimental candidate cannot automatically replace the production model "
                "(fail-closed promotion gate)."
            ],
        )

    if force_allowed:
        return PromotionDecision(
            promoted=True,
            decision_code="FORCED_NONPROD",
            reasons=[f"Non-production manual override applied: {override_reason}"],
        )

    # Hard guard: refuse automatic promotion over an existing production model when evaluation independence is unverified
    if independent_evaluation is False and prod_metrics is not None:
        detail = evaluation_independence_reason or (
            "Pretrained production model training membership is unknown; refusing to claim "
            "independent evaluation or auto-promote."
        )
        return PromotionDecision(
            promoted=False,
            decision_code="HELD_UNVERIFIED_EVALUATION",
            reasons=[detail],
        )

    # 1. Minimum sample & unique specimen evidence check against FULL candidate benchmark metrics
    n_eval = int(cand_metrics.get("n", 0))
    n_spec = int(cand_metrics.get("unique_specimens", 0))
    if n_eval < cfg.min_eval_episodes or n_spec < cfg.min_eval_specimens:
        return PromotionDecision(
            promoted=False,
            decision_code="HELD_INSUFFICIENT_DATA",
            reasons=[
                f"Insufficient evaluation evidence: n={n_eval} (min {cfg.min_eval_episodes}), "
                f"unique_specimens={n_spec} (min {cfg.min_eval_specimens})."
            ],
        )

    # 2. Per-class recall floor across ALL candidate classes (including newly added classes!)
    cand_full_pc = dict(cand_metrics.get("per_class", {}))
    floor_failures: List[str] = []
    for cls_name, stats in sorted(cand_full_pc.items()):
        if int(stats.get("support", 0)) > 0 and float(stats.get("recall", 0.0)) < cfg.min_per_class_recall:
            floor_failures.append(
                f"class '{cls_name}' recall {float(stats['recall'])*100:.1f}% < floor {cfg.min_per_class_recall*100:.1f}%"
            )

    if prod_metrics is None or int(prod_metrics.get("n", 0)) == 0:
        if floor_failures:
            return PromotionDecision(
                promoted=False,
                decision_code="HELD_REGRESSION",
                reasons=["Initial candidate failed per-class recall floor: " + "; ".join(floor_failures)],
            )
        return PromotionDecision(
            promoted=True,
            decision_code="PROMOTED",
            reasons=[
                f"Initial production candidate passed evidence (n={n_eval}, specimens={n_spec}) "
                f"and per-class recall floor (acc={float(cand_metrics['accuracy'])*100:.1f}%, "
                f"macro_f1={float(cand_metrics['macro_f1'])*100:.1f}%)."
            ],
        )

    # 3. Compare candidate overlap metrics against active production model on shared classes
    cmp_metrics = cand_overlap_metrics if cand_overlap_metrics is not None else cand_metrics
    acc_delta = float(cmp_metrics["accuracy"]) - float(prod_metrics["accuracy"])
    f1_delta = float(cmp_metrics["macro_f1"]) - float(prod_metrics["macro_f1"])
    far_delta = float(cmp_metrics.get("false_acceptance_rate", 0.0)) - float(
        prod_metrics.get("false_acceptance_rate", 0.0)
    )
    ece_cand = float(cmp_metrics.get("calibration", {}).get("ece", 0.0))
    ece_prod = float(prod_metrics.get("calibration", {}).get("ece", 0.0))
    ece_delta = ece_cand - ece_prod  # negative is better

    deltas = {
        "accuracy_delta": round(acc_delta, 4),
        "macro_f1_delta": round(f1_delta, 4),
        "far_delta": round(far_delta, 4),
        "ece_delta": round(ece_delta, 5),
    }

    regressions: List[str] = list(floor_failures)
    acc_tol = float(cfg.max_drop_pp) / 100.0
    f1_tol = float(cfg.max_macro_f1_drop_pp) / 100.0
    if acc_delta < -(acc_tol + 1e-9):
        regressions.append(
            f"aggregate accuracy regressed by {acc_delta*100:.2f} pp (limit -{cfg.max_drop_pp:.2f} pp)"
        )
    if f1_delta < -(f1_tol + 1e-9):
        regressions.append(
            f"Macro-F1 regressed by {f1_delta*100:.2f} pp (limit -{cfg.max_macro_f1_drop_pp:.2f} pp)"
        )
    if far_delta > (float(cfg.max_far_increase_pp) / 100.0 + 1e-9):
        regressions.append(
            f"False Acceptance Rate increased by +{far_delta*100:.2f} pp (limit +{cfg.max_far_increase_pp:.2f} pp)"
        )

    # Per-class regression check across overlapping classes
    prod_pc = dict(prod_metrics.get("per_class", {}))
    cand_cmp_pc = dict(cmp_metrics.get("per_class", {}))
    rec_drop_lim = float(cfg.max_per_class_recall_drop_pp) / 100.0
    f1_drop_lim = float(cfg.max_per_class_f1_drop_pp) / 100.0
    for cls_name in sorted(set(prod_pc.keys()) & set(cand_cmp_pc.keys())):
        if int(prod_pc[cls_name].get("support", 0)) == 0 or int(cand_cmp_pc[cls_name].get("support", 0)) == 0:
            continue
        r_drop = float(prod_pc[cls_name]["recall"]) - float(cand_cmp_pc[cls_name]["recall"])
        f_drop = float(prod_pc[cls_name]["f1"]) - float(cand_cmp_pc[cls_name]["f1"])
        if r_drop > rec_drop_lim + 1e-9:
            regressions.append(
                f"class '{cls_name}' recall dropped by -{r_drop*100:.1f} pp (limit -{cfg.max_per_class_recall_drop_pp:.1f} pp)"
            )
        if f_drop > f1_drop_lim + 1e-9:
            regressions.append(
                f"class '{cls_name}' F1 dropped by -{f_drop*100:.1f} pp (limit -{cfg.max_per_class_f1_drop_pp:.1f} pp)"
            )

    if regressions:
        return PromotionDecision(
            promoted=False,
            decision_code="HELD_REGRESSION",
            reasons=regressions,
            metrics_delta=deltas,
        )

    # 4. Forbid promoting solely on unchanged aggregate accuracy with zero evidence of real gain
    if not cfg.allow_unchanged_only:
        improved_acc = acc_delta > 1e-6
        improved_f1 = f1_delta > 1e-6
        improved_cal = ece_delta < -1e-4
        improved_far = far_delta < -1e-4
        expanded_classes = bool(
            cand_classes is not None and prod_classes is not None and (set(cand_classes) - set(prod_classes))
        )
        expanded_specimens = bool(
            cand_unique_specimens_total is not None
            and prod_unique_specimens_total is not None
            and cand_unique_specimens_total > prod_unique_specimens_total
        )
        if not any((improved_acc, improved_f1, improved_cal, improved_far, expanded_classes, expanded_specimens)):
            return PromotionDecision(
                promoted=False,
                decision_code="HELD_NO_IMPROVEMENT",
                reasons=[
                    "Candidate matched aggregate accuracy with zero improvement in Macro-F1, "
                    "calibration (ECE), FAR, class coverage, or unique verified physical specimens."
                ],
                metrics_delta=deltas,
            )

    return PromotionDecision(
        promoted=True,
        decision_code="PROMOTED",
        reasons=[
            f"PASS: acc {float(prod_metrics['accuracy'])*100:.1f}% -> {float(cmp_metrics['accuracy'])*100:.1f}%, "
            f"macro_f1 {float(prod_metrics['macro_f1'])*100:.1f}% -> {float(cmp_metrics['macro_f1'])*100:.1f}%, "
            f"FAR {float(prod_metrics.get('false_acceptance_rate', 0.0))*100:.1f}% -> "
            f"{float(cmp_metrics.get('false_acceptance_rate', 0.0))*100:.1f}%, "
            f"ECE {ece_prod:.4f} -> {ece_cand:.4f}"
        ],
        metrics_delta=deltas,
    )
