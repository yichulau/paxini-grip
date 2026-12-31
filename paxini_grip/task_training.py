"""Independent Task-Scoped Training, Specimen-Grouped Evaluation & Promotion Gates (Section 4).

Provides a pure-NumPy/SciPy CPU-only training, evaluation, and promotion pipeline scoped
strictly to ONE classification task at a time:

  1. Filters recordings exclusively by ``training_eligibility_by_task[task_name]``
     (physical-original provenance, valid verified ``label_source``, non-missing valid
     task label) and deduplicates by ``raw_tactile_sha256`` / ``active_contact_tactile_sha256``.
  2. Enforces ``evaluate_task_data_gate`` fail-closed: gated tasks (``proofing_condition``,
     ``texture_firmness``, or any task below its unique physical specimen thresholds)
     immediately return ``status="INSUFFICIENT_DATA"`` with zero side effects.
  3. Builds specimen-grouped ``train`` / ``val`` / ``benchmark`` splits via
     ``paxini_grip.validation.build_strict_group_splits`` and verifies zero leakage
     on ``physical_specimen_id`` and tactile content hashes.
  4. Trains a dedicated ``TacNet91Hz`` checkpoint whose vocabulary belongs strictly to
     ``task_name`` (NEVER a merged product+condition softmax; NEVER touches legacy Gen-3
     ``models/paper_bag_tacnet.npz``).
  5. Evaluates candidate vs. that task's active production model on that task's locked
     ``ProtectedBenchmarkSplit`` and applies an independent fail-closed
     ``evaluate_promotion_gate``.
  6. Registers the generation in ``tasks/<task>/registry.json`` and activates atomically
     via ``TaskModelStore`` (preserving independent per-task rollback state).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from .blind_classifier import (
    DEFAULT_DISPLAY_NAMES,
    DEFAULT_QA_STATUS_MAP,
    DEFAULT_SPOKEN_TEMPLATES,
    EMBED_DIM,
    MODEL_SCHEMA,
    PHYS_FEATURE_DIM,
    EpisodeTensors,
    TacNet91Hz,
    _apply_authoritative_correction,
    _collect_correction_audit_records,
    _conv1d_numpy,
    _default_display_name,
    _default_spoken_template,
    _discover_dataset_episodes,
    _is_shift_dataset_dir,
    _LEGACY_V1_ARCHIVE_SCHEMAS,
    _read_dir_manifest_schema,
    _read_dir_timestamps,
    extract_episode_tensors,
)
from .episode_qc import (
    compute_active_contact_tactile_sha256_from_npz,
    compute_raw_tactile_sha256_from_npz,
    is_production_eligible_provenance,
    normalize_source_provenance,
)
from .model_registry import get_git_commit_sha
from .task_classifiers import (
    TaskModelStore,
    TaskScopedClassifier,
)
from .task_schema import (
    CANONICAL_TASK_NAMES,
    DEFAULT_TASK_REGISTRY,
    TASK_SCHEMA_VERSION,
    TaskDataGateConfig,
    TaskName,
    TaskRegistry,
    evaluate_task_data_gate,
)
from .validation import (
    NoRegressionGateConfig,
    ProtectedBenchmarkSplit,
    assert_zero_group_leakage,
    build_strict_group_splits,
    compute_comprehensive_metrics,
    evaluate_promotion_gate,
)
from .specimen_eval import extract_claimed_raw_shas
from .training_protection import TrainingProtectionPolicy
from .worker_collection_schema import (
    evaluate_training_eligibility_by_task,
    upgrade_legacy_record,
)

# Collector-invariant masked physics indices (same invariant as continuous_train.py)
TASK_MASKED_PHYS_INDICES: Tuple[int, ...] = (21, 22, 23, 24)

TASK_QA_STATUS_MAPS: Dict[str, Dict[str, str]] = {
    TaskName.PRODUCT_IDENTITY.value: dict(DEFAULT_QA_STATUS_MAP),
    TaskName.FRESHNESS.value: {
        "verified_fresh": "PASS",
        "verified_stale": "REJECT",
    },
    TaskName.PROOFING_CONDITION.value: {
        "verified_normal_proof": "PASS",
        "verified_underproofed": "REJECT",
        "verified_overproofed": "REJECT",
    },
    TaskName.TEXTURE_FIRMNESS.value: {
        "verified_soft": "PASS",
        "verified_firm": "WARN",
    },
}


@dataclass(frozen=True)
class TaskLabeledSample:
    """One recording record paired with its extracted deterministic ``EpisodeTensors``."""

    record: Mapping[str, Any]
    tensors: EpisodeTensors
    sample_weight: float = 1.0


@dataclass
class TaskTrainingResult:
    """Structured outcome of an isolated per-task train/eval/promotion run."""

    task_name: str
    status: str  # PROMOTED | HELD_REGRESSION | HELD_NO_IMPROVEMENT | HELD_INSUFFICIENT_DATA | INSUFFICIENT_DATA | FORCED_NONPROD
    promoted: bool
    data_gate: Dict[str, Any]
    eligibility_summary: Dict[str, Any]
    split_audit: Optional[Dict[str, Any]] = None
    split_counts: Dict[str, int] = field(default_factory=dict)
    candidate_metrics: Optional[Dict[str, Any]] = None
    prod_metrics: Optional[Dict[str, Any]] = None
    promotion_decision: Optional[Dict[str, Any]] = None
    generation: Optional[int] = None
    artifact_path: Optional[str] = None
    registry_entry: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "status": self.status,
            "promoted": bool(self.promoted),
            "data_gate": dict(self.data_gate),
            "eligibility_summary": dict(self.eligibility_summary),
            "split_audit": dict(self.split_audit) if self.split_audit is not None else None,
            "split_counts": dict(self.split_counts),
            "candidate_metrics": dict(self.candidate_metrics) if self.candidate_metrics is not None else None,
            "prod_metrics": dict(self.prod_metrics) if self.prod_metrics is not None else None,
            "promotion_decision": dict(self.promotion_decision) if self.promotion_decision is not None else None,
            "generation": self.generation,
            "artifact_path": self.artifact_path,
            "registry_entry": dict(self.registry_entry) if self.registry_entry is not None else None,
        }


def _calibrate_ood(Z: np.ndarray, y: np.ndarray, n_classes: int) -> Tuple[np.ndarray, np.ndarray, float]:
    centroids = np.zeros((n_classes, EMBED_DIM), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        centroids[c] = Z[mask].mean(axis=0) if np.any(mask) else Z.mean(axis=0)
    residuals = Z - centroids[y]
    cov = (residuals.T @ residuals) / max(1, len(y) - n_classes) + 0.15 * np.eye(EMBED_DIM)
    inv_cov = np.linalg.inv(cov)
    dists: List[float] = []
    for zi in Z:
        diffs = zi[None, :] - centroids
        d2 = np.sum((diffs @ inv_cov) * diffs, axis=1)
        dists.append(math.sqrt(max(0.0, float(np.min(d2)))))
    ood_thr = float(np.percentile(dists, 98) * 1.35) if dists else 12.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), ood_thr


def train_task_tacnet_numpy(
    task_name: Union[str, TaskName],
    train_items: Sequence[Dict[str, Any]],
    class_names: Sequence[str],
    *,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    base_model: Optional[TacNet91Hz] = None,
    l2_reg: float = 0.10,
) -> TaskScopedClassifier:
    """Train a CPU-only pure-NumPy/SciPy ``TacNet91Hz`` strictly scoped to ONE task's vocabulary."""
    tdef = registry.get(task_name)
    validated_classes = list(registry.validate_vocabulary(tdef.name, class_names))
    n_classes = len(validated_classes)
    cls_to_idx = {c: i for i, c in enumerate(validated_classes)}

    if base_model is None:
        base_model = TacNet91Hz.create_bootstrap_model()

    Xp_raw = np.stack([it["tensors"].x_phys for it in train_items]).astype(np.float64)
    Xs_raw = np.stack([it["tensors"].x_seq for it in train_items]).astype(np.float32)
    y = np.array([cls_to_idx[str(it["label"])] for it in train_items], dtype=np.int64)
    w_raw = np.array([float(it.get("sample_weight", 1.0)) for it in train_items], dtype=np.float64)

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    cls_w = len(y) / (n_classes * np.maximum(counts, 1.0))
    sw = w_raw * cls_w[y]
    sw = sw / max(float(np.mean(sw)), 1e-6)

    phys_mean = np.mean(Xp_raw, axis=0)
    phys_std = np.maximum(np.std(Xp_raw, axis=0), 1e-3)
    for idx in TASK_MASKED_PHYS_INDICES:
        phys_mean[idx] = 0.0
        phys_std[idx] = 1e6

    Xp = np.clip((Xp_raw - phys_mean) / phys_std, -8.0, 8.0)

    s_list = []
    for xs_i in Xs_raw:
        xs_std = base_model.standardize_seq(xs_i)
        h1 = np.maximum(_conv1d_numpy(xs_std, base_model.conv1_w, base_model.conv1_b, padding=2), 0.0)
        h2 = np.maximum(_conv1d_numpy(h1, base_model.conv2_w, base_model.conv2_b, padding=1), 0.0)
        s_list.append(np.concatenate([h2.mean(axis=1), h2.max(axis=1)], axis=0))
    S_feat = np.asarray(s_list, dtype=np.float64)

    phys_w = np.zeros((32, PHYS_FEATURE_DIM), dtype=np.float64)
    phys_b = np.zeros((32,), dtype=np.float64)
    key_feats = [0, 1, 2, 4, 6, 7, 10, 11, 12, 13, 14, 17, 18, 19, 20, 27]
    for out_i, feat_i in enumerate(key_feats):
        phys_w[2 * out_i, feat_i] = 1.0
        phys_b[2 * out_i] = 0.5
        phys_w[2 * out_i + 1, feat_i] = -1.0
        phys_b[2 * out_i + 1] = 0.5

    P_feat = np.maximum(Xp @ phys_w.T + phys_b[None, :], 0.0)
    F_all = np.concatenate([S_feat, P_feat], axis=1)

    f_scale = np.ones((96,), dtype=np.float64)
    f_scale[:64] = 0.20 / np.maximum(np.std(S_feat, axis=0), 1e-2)
    F_scaled = F_all * f_scale[None, :]

    F_mean = np.mean(F_scaled, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(F_scaled - F_mean, full_matrices=False)
    n_pca = min(EMBED_DIM, vt.shape[0])

    fuse_w = np.zeros((EMBED_DIM, 96), dtype=np.float64)
    fuse_b = np.zeros((EMBED_DIM,), dtype=np.float64)
    for k in range(n_pca):
        proj = vt[k] * f_scale
        vals = F_all @ proj
        fuse_w[k, :] = proj
        fuse_b[k] = float(-np.percentile(vals, 2) + 0.5)

    Z = np.maximum(F_all @ fuse_w.T + fuse_b[None, :], 0.0)
    y_oh = np.full((len(y), n_classes), 0.05 / max(1, n_classes - 1), dtype=np.float64)
    y_oh[np.arange(len(y)), y] = 0.95

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        W = params[: n_classes * EMBED_DIM].reshape(n_classes, EMBED_DIM)
        b = params[n_classes * EMBED_DIM :]
        logits = Z @ W.T + b[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(np.clip(logits, -40.0, 0.0))
        P = ex / np.sum(ex, axis=1, keepdims=True)
        ce = -np.mean(sw * np.sum(y_oh * np.log(P + 1e-9), axis=1))
        reg = 0.5 * l2_reg * float(np.sum(W * W))
        diff = (sw[:, None] * (P - y_oh)) / len(y)
        gW = diff.T @ Z + l2_reg * W
        gb = np.sum(diff, axis=0)
        return float(ce + reg), np.concatenate([gW.ravel(), gb])

    init = np.zeros((n_classes * EMBED_DIM + n_classes,), dtype=np.float64)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
    head_w = res.x[: n_classes * EMBED_DIM].reshape(n_classes, EMBED_DIM)
    head_b = res.x[n_classes * EMBED_DIM :]

    centroids, inv_cov, ood_thr = _calibrate_ood(Z, y, n_classes)
    weights = {
        "conv1_w": base_model.conv1_w.astype(np.float32),
        "conv1_b": base_model.conv1_b.astype(np.float32),
        "conv2_w": base_model.conv2_w.astype(np.float32),
        "conv2_b": base_model.conv2_b.astype(np.float32),
        "phys_w": phys_w.astype(np.float32),
        "phys_b": phys_b.astype(np.float32),
        "fuse_w": fuse_w.astype(np.float32),
        "fuse_b": fuse_b.astype(np.float32),
        "head_w": head_w.astype(np.float32),
        "head_b": head_b.astype(np.float32),
        "phys_mean": phys_mean.astype(np.float32),
        "phys_std": phys_std.astype(np.float32),
        "seq_mean": base_model.seq_mean.astype(np.float32),
        "seq_std": base_model.seq_std.astype(np.float32),
        "temperature": np.array([1.0], dtype=np.float32),
        "class_centroids": centroids,
        "ood_inv_cov": inv_cov,
        "ood_threshold": np.array([ood_thr], dtype=np.float32),
    }

    qa_defaults = TASK_QA_STATUS_MAPS.get(tdef.name, {})
    meta: Dict[str, Any] = {
        "schema": MODEL_SCHEMA,
        "task_name": tdef.name,
        "task_schema_version": TASK_SCHEMA_VERSION,
        "task_vocabulary": list(validated_classes),
        "model_generation": 1,
        "class_names": list(validated_classes),
        "display_names": {c: DEFAULT_DISPLAY_NAMES.get(c, _default_display_name(c)) for c in validated_classes},
        "qa_status_map": {c: qa_defaults.get(c, "PASS") for c in validated_classes},
        "spoken_templates": {
            c: DEFAULT_SPOKEN_TEMPLATES.get(c, _default_spoken_template(c)) for c in validated_classes
        },
        "total_episodes": int(len(train_items)),
        "masked_phys_indices": list(TASK_MASKED_PHYS_INDICES),
    }
    model = TacNet91Hz(weights, meta)
    return TaskScopedClassifier(tdef.name, model, registry=registry, source_tag="frozen_task_model")


def train_and_evaluate_task(
    task_name: Union[str, TaskName],
    samples: Sequence[TaskLabeledSample],
    *,
    models_root: Union[Path, str],
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    data_gate_config: Optional[TaskDataGateConfig] = None,
    promotion_gate_config: Optional[NoRegressionGateConfig] = None,
    enforce_split_dimensions: Sequence[str] = ("physical_specimen_id",),
    val_fraction: float = 0.15,
    test_fraction: float = 0.25,
    seed: int = 42,
    l2_reg: float = 0.10,
    allow_non_physical: bool = False,
    trust_legacy_provenance: bool = False,
    allow_append_new_classes: bool = True,
    dataset_version: Optional[str] = None,
    code_commit: Optional[str] = None,
    force_promote: bool = False,
    manual_override_nonprod: bool = False,
    override_reason: str = "",
    pilot_collection_only: bool = False,
    allow_auto_promote: bool = True,
    candidate_is_experimental: bool = False,
) -> TaskTrainingResult:
    """Run the complete isolated per-task eligibility -> data gate -> split -> train -> eval -> promote flow."""
    tdef = registry.get(task_name)
    store = TaskModelStore(models_root, tdef.name, registry=registry)

    env_pilot_only = os.environ.get("PAXINI_PILOT_COLLECTION_ONLY", "").strip().lower() in ("1", "true", "yes")
    env_disallow_promote = os.environ.get("PAXINI_ALLOW_AUTO_PROMOTE", "").strip().lower() in ("0", "false", "no")
    effective_pilot_collection_only = bool(pilot_collection_only) or env_pilot_only
    effective_allow_auto_promote = bool(allow_auto_promote) and (not effective_pilot_collection_only) and (not env_disallow_promote)
    effective_experimental = bool(candidate_is_experimental) or bool(allow_non_physical)

    # 1. Per-task eligibility filtering + raw/active tactile SHA-256 deduplication
    eligible_pairs: List[Tuple[Dict[str, Any], EpisodeTensors, float]] = []
    ineligible_reasons: Counter[str] = Counter()
    seen_raw_hashes: Set[str] = set()
    seen_active_hashes: Set[str] = set()
    n_dedup_skipped = 0

    for s in samples:
        rec = upgrade_legacy_record(
            s.record,
            trust_legacy_provenance=trust_legacy_provenance,
            registry=registry,
        )
        elig_map = evaluate_training_eligibility_by_task(
            rec,
            registry=registry,
            trust_legacy_missing=trust_legacy_provenance,
            allow_non_physical=allow_non_physical,
        )
        rec["training_eligibility_by_task"] = elig_map
        task_elig = elig_map[tdef.name]
        if not bool(task_elig["eligible"]):
            for r in task_elig["reasons"]:
                ineligible_reasons[str(r)] += 1
            continue

        prov = rec.get("provenance") or {}
        raw_sha = str(prov.get("raw_tactile_sha256") or rec.get("raw_tactile_sha256") or "").strip().lower()
        active_sha = str(
            prov.get("active_contact_tactile_sha256") or rec.get("active_contact_tactile_sha256") or ""
        ).strip().lower()
        if raw_sha and raw_sha in seen_raw_hashes:
            n_dedup_skipped += 1
            continue
        if active_sha and active_sha in seen_active_hashes:
            n_dedup_skipped += 1
            continue
        if raw_sha:
            seen_raw_hashes.add(raw_sha)
        if active_sha:
            seen_active_hashes.add(active_sha)

        eligible_pairs.append((rec, s.tensors, float(s.sample_weight)))

    elig_summary = {
        "total_input_samples": len(samples),
        "eligible_samples": len(eligible_pairs),
        "dedup_skipped": n_dedup_skipped,
        "ineligible_reason_counts": dict(sorted(ineligible_reasons.items())),
    }

    # 2. Enforce per-task minimum unique physical specimen gate (fail-closed INSUFFICIENT_DATA)
    gate_res = evaluate_task_data_gate(
        tdef.name,
        [rec for rec, _, _ in eligible_pairs],
        registry=registry,
        gate_config=data_gate_config,
    )
    if not gate_res.passed:
        return TaskTrainingResult(
            task_name=tdef.name,
            status="INSUFFICIENT_DATA",
            promoted=False,
            data_gate=gate_res.to_dict(),
            eligibility_summary=elig_summary,
        )

    # Filter to classes that passed per-class specimen threshold
    allowed_classes = set(gate_res.eligible_classes)
    items: List[Dict[str, Any]] = []
    for rec, tensors, sw in eligible_pairs:
        lbl = rec.get(tdef.field_name)
        if lbl is None and isinstance(rec.get("extra_task_labels"), Mapping):
            lbl = rec["extra_task_labels"].get(tdef.field_name)
        if lbl not in allowed_classes:
            continue
        prov = rec.get("provenance") or {}
        items.append(
            {
                "episode_id": str(rec["original_recording_id"]),
                "label": str(lbl),
                "object_label": str(lbl),
                "physical_specimen_id": str(rec["physical_specimen_id"]),
                "sample_id": str(rec["physical_specimen_id"]),
                "batch_id": str(rec.get("batch_id") or ""),
                "operator_id": str(rec.get("operator_pseudonym") or ""),
                "device_id": str(rec.get("device_pseudonym") or ""),
                "timestamp": str(rec.get("recorded_at_utc") or ""),
                "raw_tactile_sha256": str(prov.get("raw_tactile_sha256") or ""),
                "active_contact_tactile_sha256": str(prov.get("active_contact_tactile_sha256") or ""),
                "sample_weight": float(sw),
                "tensors": tensors,
            }
        )

    # 3. Per-task specimen-grouped splits + locked ProtectedBenchmarkSplit
    bench_lock = ProtectedBenchmarkSplit(store.layout.benchmark_split_path)
    existing_lock = bench_lock.load()
    locked_sids = (
        {str(s) for s in existing_lock.get("benchmark_specimen_ids", [])}
        if existing_lock is not None
        else None
    )

    splits, split_audit = build_strict_group_splits(
        items,
        protected_benchmark_specimens=locked_sids,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
        enforce_dimensions=enforce_split_dimensions,
    )
    leakage_dims = tuple(
        dict.fromkeys([*enforce_split_dimensions, "raw_tactile_sha256", "active_contact_tactile_sha256"])
    )
    assert_zero_group_leakage(splits, dimensions=leakage_dims)

    train_items = splits["train"]
    val_items = splits["val"]
    bench_items = splits["benchmark"]
    split_counts = {
        "train": len(train_items),
        "val": len(val_items),
        "benchmark": len(bench_items),
    }

    train_classes = sorted({str(it["label"]) for it in train_items})
    if len(train_classes) < 2 or not bench_items:
        return TaskTrainingResult(
            task_name=tdef.name,
            status="INSUFFICIENT_DATA",
            promoted=False,
            data_gate=gate_res.to_dict(),
            eligibility_summary=elig_summary,
            split_audit=split_audit,
            split_counts=split_counts,
        )

    # 4. Train isolated task-scoped TacNet91Hz candidate (never touches legacy paper_bag_tacnet.npz)
    cand_clf = train_task_tacnet_numpy(
        tdef.name,
        train_items,
        train_classes,
        registry=registry,
        l2_reg=l2_reg,
    )

    # 5. Evaluate candidate & existing active model for THIS task on THIS task's benchmark split
    cand_metrics = compute_comprehensive_metrics(
        cand_clf.model,
        bench_items,
        train_items=train_items,
        allowed_classes=train_classes,
        seed=seed,
    )

    prod_clf = store.load_active_classifier(fallback_legacy_gen3_path=None)
    prod_metrics: Optional[Dict[str, Any]] = None
    cand_overlap_metrics: Optional[Dict[str, Any]] = None
    prod_classes: Optional[Tuple[str, ...]] = None
    prod_specimens_total: Optional[int] = None
    parent_model_id: Optional[str] = None

    if prod_clf is not None:
        prod_classes = tuple(prod_clf.class_names)
        overlap = sorted(set(prod_classes) & set(train_classes))
        prod_metrics = compute_comprehensive_metrics(
            prod_clf.model,
            bench_items,
            train_items=train_items,
            allowed_classes=overlap if overlap else list(prod_classes),
            seed=seed,
        )
        cand_overlap_metrics = compute_comprehensive_metrics(
            cand_clf.model,
            bench_items,
            train_items=train_items,
            allowed_classes=overlap if overlap else train_classes,
            seed=seed,
        )
        active_prod_entry = store.active_registry_entry()
        if active_prod_entry is not None:
            parent_model_id = str(active_prod_entry.get("model_id") or "")
            prod_specimens_total = int(active_prod_entry.get("unique_physical_specimen_count", 0))

    # 6. Independent per-task fail-closed promotion gate (preserves full Section 17 defaults
    #    and strictly disables auto-promotion / activation in collection-only pilot mode).
    base_gate_cfg = promotion_gate_config or NoRegressionGateConfig(production_mode=True)
    gate_cfg = replace(
        base_gate_cfg,
        allow_auto_promote=bool(base_gate_cfg.allow_auto_promote) and effective_allow_auto_promote,
    )
    decision = evaluate_promotion_gate(
        cand_metrics,
        prod_metrics,
        cand_overlap_metrics=cand_overlap_metrics,
        config=gate_cfg,
        cand_unique_specimens_total=gate_res.unique_specimens_total,
        prod_unique_specimens_total=prod_specimens_total,
        cand_classes=train_classes,
        prod_classes=prod_classes,
        force_promote=force_promote,
        manual_override_nonprod=manual_override_nonprod,
        override_reason=override_reason,
        pilot_collection_only=effective_pilot_collection_only,
        candidate_is_experimental=effective_experimental,
    )

    # Lock/verify this task's protected benchmark split
    bench_sids = {str(it["physical_specimen_id"]) for it in bench_items}
    bench_classes = {str(it["label"]) for it in bench_items}
    bench_lock.save_or_verify(
        benchmark_specimen_ids=bench_sids,
        benchmark_classes=bench_classes,
        allow_append_new_classes=allow_append_new_classes,
    )

    # 7. Register candidate in tasks/<task>/registry.json and activate ONLY if promoted
    gen = store.next_generation()
    ds_ver = dataset_version or (
        f"{tdef.name}_ds_"
        + hashlib.sha256(
            json.dumps(sorted(it["raw_tactile_sha256"] or it["episode_id"] for it in items)).encode("utf-8")
        ).hexdigest()[:12]
    )
    commit_sha = code_commit or get_git_commit_sha()
    class_dist = dict(sorted(Counter(str(it["label"]) for it in items).items()))

    entry, cand_npz = store.register_and_maybe_activate(
        classifier=cand_clf,
        generation=gen,
        parent_model=parent_model_id,
        training_dataset_version=ds_ver,
        training_code_commit=commit_sha,
        training_configuration={
            "backend": "numpy-lbfgs",
            "l2_reg": float(l2_reg),
            "seed": int(seed),
            "enforce_split_dimensions": list(enforce_split_dimensions),
            "data_gate": gate_res.gate_config.to_dict(),
            "pilot_collection_only": effective_pilot_collection_only,
            "allow_auto_promote": effective_allow_auto_promote,
            "candidate_is_experimental": effective_experimental,
        },
        unique_episode_count=len(items),
        unique_physical_specimen_count=gate_res.unique_specimens_total,
        class_distribution=class_dist,
        evaluation_metrics=cand_metrics,
        promotion_decision=decision.to_dict(),
    )

    return TaskTrainingResult(
        task_name=tdef.name,
        status=decision.decision_code,
        promoted=bool(decision.promoted),
        data_gate=gate_res.to_dict(),
        eligibility_summary=elig_summary,
        split_audit=split_audit,
        split_counts=split_counts,
        candidate_metrics=cand_metrics,
        prod_metrics=prod_metrics,
        promotion_decision=decision.to_dict(),
        generation=gen,
        artifact_path=str(store.layout.active_model_path if decision.promoted else cand_npz),
        registry_entry=entry,
    )


# ---------------------------------------------------------------------------
# Reconciled Multi-Shift Dataset Loader & Task Candidate Reporting
# ---------------------------------------------------------------------------


def compute_task_data_gate_counts_needed(data_gate: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute human-readable counts needed to satisfy a task's unique physical specimen gate."""
    cfg = dict(data_gate.get("gate_config") or {})
    min_total = int(cfg.get("min_unique_specimens_total", 8))
    min_per_class = int(cfg.get("min_unique_specimens_per_class", 4))
    min_classes = int(cfg.get("min_classes_meeting_threshold", 2))
    total_have = int(data_gate.get("unique_specimens_total", 0))
    by_class = {str(k): int(v) for k, v in dict(data_gate.get("unique_specimens_by_class") or {}).items()}
    elig_classes = list(data_gate.get("eligible_classes") or [])

    total_needed = max(0, min_total - total_have)
    classes_needed = max(0, min_classes - len(elig_classes))
    per_class_needed: Dict[str, int] = {
        cls_name: max(0, min_per_class - cnt)
        for cls_name, cnt in sorted(by_class.items())
    }

    if bool(data_gate.get("passed", False)):
        summary = (
            f"READY ({total_have}/{min_total} specimens; "
            f"{len(elig_classes)}/{min_classes} classes >= {min_per_class}: {by_class})"
        )
    else:
        parts = [f"have {total_have}/{min_total} total specimens"]
        if total_needed > 0:
            parts.append(f"need +{total_needed} total")
        if classes_needed > 0:
            parts.append(
                f"have {len(elig_classes)}/{min_classes} classes with >= {min_per_class} specimens "
                f"(by_class={by_class or {}})"
            )
        summary = "INSUFFICIENT_DATA: " + "; ".join(parts)

    return {
        "passed": bool(data_gate.get("passed", False)),
        "unique_specimens_total": total_have,
        "min_unique_specimens_total": min_total,
        "additional_specimens_needed_total": total_needed,
        "eligible_classes_count": len(elig_classes),
        "min_classes_meeting_threshold": min_classes,
        "additional_classes_needed": classes_needed,
        "min_unique_specimens_per_class": min_per_class,
        "unique_specimens_by_class": by_class,
        "additional_specimens_needed_by_class": per_class_needed,
        "summary": summary,
    }


def load_task_samples_from_dataset_dirs(
    dataset_dirs: Sequence[Union[Path, str]],
    *,
    trusted_legacy_base_dirs: Optional[Sequence[Union[Path, str]]] = None,
    allow_non_physical_provenance: bool = False,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    protection_policy: Optional[TrainingProtectionPolicy] = None,
    protection_mode: str = "abort",
) -> Tuple[List[TaskLabeledSample], Dict[str, Any]]:
    """Load, deduplicate, reconcile corrections/undos, and upgrade all episodes into schema v2 samples.

    Preserves every PR #11 / Section 4 / Section 5 invariant AND always enforces WS-D P1-2
    training protection (WS-B 440-episode holdout lockout, non-train WS-B bucket exclusion,
    and prospective_reservation_rule.json fail-closed enforcement):
      - Physical-original provenance enforcement (replays, synthetic, augmented, derived blocked).
      - Canonical ``raw_tactile_sha256`` and ``active_contact_tactile_sha256`` deduplication.
      - Chronological ``corrections.jsonl`` reconciliation partitioned strictly by physical
        provenance so latest worker undos and supervisor label corrections ALWAYS win and
        replays can NEVER undo or alter physical recordings.
      - Schema v2 orthogonal field preservation (``freshness``, ``product_identity``,
        ``proofing_condition``, ``texture_firmness``) without ever guessing missing fields.
      - Always-on :class:`TrainingProtectionPolicy` enforcement (``protection_mode`` is
        ``"abort"`` or ``"filter"``; never disabled).
    """
    if protection_mode not in ("abort", "filter"):
        raise ValueError(f"Invalid protection_mode={protection_mode!r}; expected 'abort' or 'filter'")
    policy = protection_policy if protection_policy is not None else TrainingProtectionPolicy.load()

    dirs = [Path(d) for d in dataset_dirs if Path(d).exists()]
    trusted_resolved: Optional[Set[Path]] = (
        {Path(p).resolve() for p in trusted_legacy_base_dirs}
        if trusted_legacy_base_dirs is not None
        else None
    )

    def _dir_trusts_legacy_missing(d: Path) -> bool:
        if trusted_resolved is not None:
            return d.resolve() in trusted_resolved
        if _is_shift_dataset_dir(d):
            return False
        return _read_dir_manifest_schema(d) in _LEGACY_V1_ARCHIVE_SCHEMAS

    # Pass 1: discover all occurrences, enforce metadata-level holdout lockout BEFORE decoding .npz,
    # and group by canonical raw/active tactile SHA-256
    by_digest: Dict[str, List[Dict[str, Any]]] = {}
    active_to_primary: Dict[str, str] = {}
    digest_order: List[str] = []
    occ_by_dir_ep: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dir_trust_legacy_map: Dict[str, bool] = {}
    order_idx = 0
    raw_discovered = 0
    pre_decode_blocked: List[Tuple[Dict[str, Any], Any]] = []

    for d in dirs:
        man_ts, pack_ts = _read_dir_timestamps(d)
        trust_legacy = _dir_trusts_legacy_missing(d)
        dir_trust_legacy_map[str(d)] = trust_legacy
        for npz_path, _meta_path, meta in _discover_dataset_episodes(d):
            raw_discovered += 1
            meta_copy = dict(meta)
            # Exclude/abort ANY metadata-ineligible episode (holdout, val, embargo, quarantine,
            # prospective, stripped/missing metadata, forged parent, etc.) BEFORE decoding .npz!
            meta_dec = policy.classify_record(meta_copy)
            if not meta_dec.allowed:
                if protection_mode == "abort":
                    policy.assert_training_allowed(
                        [meta_copy],
                        context=f"load_task_samples_from_dataset_dirs.metadata:{npz_path.name}",
                    )
                pre_decode_blocked.append((meta_copy, meta_dec))
                continue

            # Metadata passed -> now verify actual .npz array bytes against claimed SHA & policy.
            _, claimed_self_shas, _ = extract_claimed_raw_shas(meta_copy)
            orig_meta_sha = str(meta_copy.get("raw_tactile_sha256") or "").strip().lower()
            try:
                raw_sha = compute_raw_tactile_sha256_from_npz(npz_path)
                active_sha = compute_active_contact_tactile_sha256_from_npz(npz_path)
            except Exception as exc:
                err_probe = dict(meta_copy)
                err_probe["raw_tactile_sha256"] = ""
                err_probe["_npz_hash_error"] = str(exc)
                err_dec = policy.classify_record(err_probe)
                if protection_mode == "abort":
                    policy.assert_training_allowed(
                        [err_probe],
                        context=f"load_task_samples_from_dataset_dirs.hash_error:{npz_path.name}",
                    )
                pre_decode_blocked.append((err_probe, err_dec))
                continue

            # Never convert a claimed-vs-computed SHA mismatch into parent_raw_tactile_sha256:
            # record the mismatch explicitly so the guard rejects it fail-closed.
            hash_probe = dict(meta_copy)
            if claimed_self_shas:
                hash_probe["claimed_raw_tactile_shas"] = sorted(claimed_self_shas)
            if orig_meta_sha:
                hash_probe["claimed_raw_tactile_sha256"] = orig_meta_sha
            sha_mismatch = bool(claimed_self_shas and any(s != raw_sha for s in claimed_self_shas))
            if sha_mismatch:
                hash_probe["_raw_sha_mismatch"] = True
            hash_probe["raw_tactile_sha256"] = raw_sha
            if active_sha:
                hash_probe["active_contact_tactile_sha256"] = active_sha
            arr_dec = policy.classify_record(hash_probe)
            if not arr_dec.allowed:
                if protection_mode == "abort":
                    policy.assert_training_allowed(
                        [hash_probe],
                        context=f"load_task_samples_from_dataset_dirs.array_hash:{npz_path.name}",
                    )
                pre_decode_blocked.append((hash_probe, arr_dec))
                continue

            if raw_sha in by_digest:
                group_key = raw_sha
            elif active_sha and active_sha in active_to_primary:
                group_key = active_to_primary[active_sha]
            else:
                group_key = raw_sha
                by_digest[group_key] = []
                digest_order.append(group_key)
                if active_sha:
                    active_to_primary[active_sha] = group_key

            occ_obj = {
                "npz_path": npz_path,
                "source_dir": d,
                "meta": meta_copy,
                "digest": raw_sha,
                "active_contact_sha": active_sha,
                "claimed_self_shas": sorted(claimed_self_shas),
                "sha_mismatch": sha_mismatch,
                "trust_legacy_missing": trust_legacy,
                "manifest_updated_at": man_ts,
                "archive_packed_at": pack_ts,
                "order_idx": order_idx,
            }
            by_digest[group_key].append(occ_obj)
            ep_key_id = str(meta_copy.get("episode_id") or npz_path.stem).strip()
            if ep_key_id:
                occ_by_dir_ep[(str(d), ep_key_id)] = occ_obj
            order_idx += 1

    # Pass 2: collect chronological corrections.jsonl partitioned strictly by physical provenance
    all_corrections = _collect_correction_audit_records(dirs)
    latest_physical_corr_by_sha: Dict[str, Dict[str, Any]] = {}
    latest_physical_corr_by_dir_ep: Dict[Tuple[str, str], Dict[str, Any]] = {}
    latest_non_physical_corr_by_dir_ep: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _correction_is_physical(corr_rec: Dict[str, Any]) -> bool:
        c_dir = str(corr_rec.get("_source_dir") or "")
        c_eid = str(corr_rec.get("episode_id") or "").strip()
        src_occ = occ_by_dir_ep.get((c_dir, c_eid))
        trust_leg = dir_trust_legacy_map.get(c_dir, False)
        if src_occ is not None:
            src_ok, _ = is_production_eligible_provenance(
                src_occ["meta"],
                trust_legacy_missing=bool(src_occ["trust_legacy_missing"]),
                allow_non_physical=False,
            )
            if not src_ok:
                return False
        c_src = normalize_source_provenance(corr_rec.get("source_provenance"))
        c_orig = normalize_source_provenance(corr_rec.get("original_source_provenance"))
        if c_src is not None or c_orig is not None:
            corr_ok, _ = is_production_eligible_provenance(
                corr_rec,
                trust_legacy_missing=trust_leg,
                allow_non_physical=False,
            )
            return corr_ok
        return src_occ is not None or trust_leg

    for corr in all_corrections:
        c_eid = str(corr.get("episode_id") or "").strip()
        c_dir = str(corr.get("_source_dir") or "")
        if _correction_is_physical(corr):
            for sha_key in ("raw_tactile_sha256", "content_sha256"):
                c_sha = str(corr.get(sha_key) or "").strip().lower()
                if c_sha:
                    latest_physical_corr_by_sha[c_sha] = corr
            if c_dir and c_eid:
                latest_physical_corr_by_dir_ep[(c_dir, c_eid)] = corr
        else:
            if c_dir and c_eid:
                latest_non_physical_corr_by_dir_ep[(c_dir, c_eid)] = corr

    def _occurrence_rank(occ: Dict[str, Any]) -> Tuple[int, int, str, int, int, int, int]:
        m = occ["meta"]
        prod_prov_ok, _ = is_production_eligible_provenance(
            m,
            trust_legacy_missing=bool(occ["trust_legacy_missing"]),
            allow_non_physical=False,
        )
        mut_ts = max(
            str(m.get("corrected_at_utc") or ""),
            str(m.get("undone_at_utc") or ""),
            str(m.get("invalidated_at_utc") or ""),
        )
        gt_st = str(m.get("ground_truth_status", "")).strip().lower()
        is_explicit_excl = bool(m.get("excluded_from_training", False)) or gt_st in ("undone", "invalidated")
        is_corrected = bool(m.get("was_correction", False)) or gt_st == "corrected"
        is_mutated = bool(mut_ts or is_explicit_excl or is_corrected)
        is_gold_silver = str(m.get("trust_tier", "GOLD")).strip().upper() in ("GOLD", "SILVER")
        tie_order = int(occ["order_idx"]) if is_mutated else -int(occ["order_idx"])
        return (
            1 if prod_prov_ok else 0,
            1 if is_mutated else 0,
            mut_ts,
            1 if is_explicit_excl else 0,
            1 if is_corrected else 0,
            1 if is_gold_silver else 0,
            tie_order,
        )

    samples: List[TaskLabeledSample] = []
    skipped_duplicates = 0
    skipped_empty_signal = 0
    skipped_invalid_record = 0
    fp_rows: List[Tuple[Any, ...]] = []

    for group_key in digest_order:
        occs = by_digest[group_key]
        if len(occs) > 1:
            skipped_duplicates += len(occs) - 1
        winner = max(occs, key=_occurrence_rank)
        npz_path = Path(winner["npz_path"])
        d = Path(winner["source_dir"])
        meta = dict(winner["meta"])
        digest = str(winner["digest"])
        active_sha = str(winner.get("active_contact_sha") or "")
        src_ep_id = str(meta.get("episode_id") or npz_path.stem)

        winner_is_physical, _ = is_production_eligible_provenance(
            meta,
            trust_legacy_missing=bool(winner["trust_legacy_missing"]),
            allow_non_physical=False,
        )
        if winner_is_physical:
            auth_corr = (
                latest_physical_corr_by_sha.get(digest.lower())
                or latest_physical_corr_by_sha.get(str(meta.get("content_sha256") or "").strip().lower())
                or latest_physical_corr_by_dir_ep.get((str(d), src_ep_id))
            )
        else:
            auth_corr = latest_non_physical_corr_by_dir_ep.get((str(d), src_ep_id))
        if auth_corr is not None:
            corr_ts = str(auth_corr.get("timestamp_utc") or "")
            meta_mut_ts = max(
                str(meta.get("corrected_at_utc") or ""),
                str(meta.get("undone_at_utc") or ""),
                str(meta.get("invalidated_at_utc") or ""),
            )
            if not meta_mut_ts or not corr_ts or corr_ts >= meta_mut_ts:
                meta = _apply_authoritative_correction(meta, auth_corr)

        # Ensure canonical hashes computed from the actual .npz are always stamped onto meta
        # WITHOUT converting claimed-vs-computed SHA mismatches into parent_raw_tactile_sha256.
        _, claimed_after_corr, _ = extract_claimed_raw_shas(meta)
        claimed_all = set(winner.get("claimed_self_shas") or ()) | claimed_after_corr
        orig_claimed_sha = str(meta.get("raw_tactile_sha256") or "").strip().lower()
        mismatch_flag = bool(winner.get("sha_mismatch")) or any(s != digest for s in claimed_all)
        if claimed_all:
            meta["claimed_raw_tactile_shas"] = sorted(claimed_all)
        if orig_claimed_sha:
            meta["claimed_raw_tactile_sha256"] = orig_claimed_sha
        if mismatch_flag:
            meta["_raw_sha_mismatch"] = True
        meta["raw_tactile_sha256"] = digest
        meta["content_sha256"] = digest
        if active_sha:
            meta["active_contact_tactile_sha256"] = active_sha
        if isinstance(meta.get("worker_collection_record"), dict):
            wcr = dict(meta["worker_collection_record"])
            wcr["raw_tactile_sha256"] = digest
            if active_sha:
                wcr["active_contact_tactile_sha256"] = active_sha
            if isinstance(wcr.get("provenance"), dict):
                wcr_p = dict(wcr["provenance"])
                wcr_p["raw_tactile_sha256"] = digest
                if active_sha:
                    wcr_p["active_contact_tactile_sha256"] = active_sha
                wcr["provenance"] = wcr_p
            meta["worker_collection_record"] = wcr

        try:
            canonical = upgrade_legacy_record(
                meta,
                trust_legacy_provenance=bool(winner["trust_legacy_missing"]),
                registry=registry,
            )
            # Preserve protection-relevant fields verbatim onto canonical record
            for pkey in (
                "recorded_utc",
                "recorded_at_utc",
                "captured_at",
                "captured_at_utc",
                "timestamp_utc",
                "timestamp",
                "utc",
                "batch_id",
                "claimed_raw_tactile_sha256",
                "claimed_raw_tactile_shas",
                "_raw_sha_mismatch",
                "parent_raw_tactile_sha256",
                "source_raw_tactile_sha256",
                "original_raw_tactile_sha256",
                "parent_sha256",
                "derived_from_sha256",
                "parent_episode_id",
                "source_episode_id",
                "negative_label",
                "is_negative_control",
                "is_bread",
            ):
                if pkey in meta and meta[pkey] is not None and not canonical.get(pkey):
                    canonical[pkey] = meta[pkey]
            canonical["_verified_npz_path"] = str(npz_path)
            canonical["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
                canonical,
                registry=registry,
                trust_legacy_missing=bool(winner["trust_legacy_missing"]),
                allow_non_physical=bool(allow_non_physical_provenance),
            )
        except Exception:
            skipped_invalid_record += 1
            continue

        # Enforce protection BEFORE extracting tensors if abort mode (prevents feature fitting on protected data)
        pre_dec = policy.classify_record(canonical)
        if not pre_dec.allowed:
            if protection_mode == "abort":
                policy.assert_training_allowed(
                    [canonical],
                    context=f"load_task_samples_from_dataset_dirs:{npz_path.name}",
                )
            pre_decode_blocked.append((canonical, pre_dec))
            continue

        try:
            with np.load(npz_path, allow_pickle=False) as arrs:
                ep = extract_episode_tensors(
                    arrs["timestamps_s"],
                    arrs["tactile_taxels"],
                    arrs["resultant_wrench"],
                    arrs["contact_metrics"],
                    finger_names=meta.get("finger_names") or None,
                )
        except Exception:
            skipped_empty_signal += 1
            continue

        if ep.n_frames < 5 or ep.peak_fz_n < 0.15:
            skipped_empty_signal += 1
            continue

        was_correction = bool(meta.get("was_correction", False)) or bool(canonical.get("label_corrections"))
        trust_tier = str(meta.get("trust_tier", "GOLD")).strip().upper()
        sample_weight = 2.0 if was_correction else (1.0 if trust_tier == "GOLD" else 0.7)

        samples.append(TaskLabeledSample(record=canonical, tensors=ep, sample_weight=sample_weight))
        fp_rows.append(
            (
                digest,
                str(canonical.get("physical_specimen_id") or ""),
                canonical.get("product_identity"),
                canonical.get("freshness"),
                canonical.get("proofing_condition"),
                canonical.get("texture_firmness"),
                bool(canonical.get("excluded_from_training", False)),
                str(canonical.get("ground_truth_status") or ""),
                str(canonical.get("source_provenance") or ""),
                str(canonical.get("label_source") or ""),
                round(float(sample_weight), 4),
            )
        )

    # Batch-level protection check (catches cross-record derivative chains & abort-on-empty)
    if protection_mode == "abort":
        protection_audit = policy.assert_training_allowed(
            samples,
            record_getter=lambda s: s.record,
            context="load_task_samples_from_dataset_dirs.final",
            require_non_empty=bool(raw_discovered > 0),
        )
    else:
        if not samples and pre_decode_blocked:
            policy._raise_for_blocked(
                pre_decode_blocked,
                record_getter=lambda r: r,
                context="load_task_samples_from_dataset_dirs.filter",
                empty_after_filter=True,
            )
        samples, protection_audit = policy.filter_for_training(
            samples,
            record_getter=lambda s: s.record,
            context="load_task_samples_from_dataset_dirs.filter",
            require_non_empty=bool(raw_discovered > 0),
        )
        # Merge pre-decode blocked counts into protection_audit
        if pre_decode_blocked:
            cat_c = Counter(protection_audit.get("excluded_by_category") or {})
            rsn_c = Counter(protection_audit.get("excluded_by_reason") or {})
            for _rec, dec in pre_decode_blocked:
                cat_c[dec.category] += 1
                for rsn in dec.reasons:
                    rsn_c[rsn] += 1
            protection_audit["excluded_count"] = int(protection_audit.get("excluded_count", 0)) + len(pre_decode_blocked)
            protection_audit["total_checked"] = int(protection_audit.get("total_checked", 0)) + len(pre_decode_blocked)
            protection_audit["excluded_by_category"] = dict(sorted(cat_c.items()))
            protection_audit["excluded_by_reason"] = dict(sorted(rsn_c.items()))
        print(
            f"[TRAINING PROTECTION] task_loader checked={protection_audit['total_checked']} "
            f"allowed={protection_audit['allowed_count']} excluded={protection_audit['excluded_count']} "
            f"breakdown={protection_audit['excluded_by_category']}"
        )
        # Rebuild fp_rows strictly from surviving allowed samples
        allowed_digests = {
            str(s.record.get("raw_tactile_sha256") or "").strip().lower() for s in samples
        }
        fp_rows = [row for row in fp_rows if str(row[0]).strip().lower() in allowed_digests]

    fp_rows.sort()
    task_fp = hashlib.sha256(json.dumps(fp_rows, default=str).encode("utf-8")).hexdigest()

    per_task_gates: Dict[str, Dict[str, Any]] = {}
    for tname in registry.list_tasks():
        g = evaluate_task_data_gate(
            tname,
            [s.record for s in samples],
            registry=registry,
        )
        g_dict = g.to_dict()
        g_dict["counts_needed"] = compute_task_data_gate_counts_needed(g_dict)
        per_task_gates[tname] = g_dict

    summary = {
        "source_dirs": [str(d) for d in dirs],
        "raw_episodes_discovered": raw_discovered,
        "reconciled_samples": len(samples),
        "skipped_duplicates": skipped_duplicates,
        "skipped_empty_signal": skipped_empty_signal,
        "skipped_invalid_record": skipped_invalid_record,
        "correction_audit_count": len(all_corrections),
        "task_dataset_fingerprint": task_fp,
        "task_data_gates": per_task_gates,
        "protection_audit": protection_audit,
    }
    return samples, summary


def run_task_scoped_training_suite(
    samples: Sequence[TaskLabeledSample],
    *,
    models_root: Union[Path, str],
    tasks: Sequence[Union[str, TaskName]] = CANONICAL_TASK_NAMES,
    registry: TaskRegistry = DEFAULT_TASK_REGISTRY,
    enforce_split_dimensions: Sequence[str] = ("physical_specimen_id",),
    val_fraction: float = 0.15,
    test_fraction: float = 0.25,
    seed: int = 42,
    l2_reg: float = 0.10,
    allow_non_physical: bool = False,
    pilot_collection_only: bool = False,
    allow_auto_promote: bool = True,
    candidate_is_experimental: bool = False,
    force_promote: bool = False,
    manual_override_nonprod: bool = False,
    override_reason: str = "",
    code_commit: Optional[str] = None,
) -> Dict[str, TaskTrainingResult]:
    """Run isolated task-scoped training across all requested tasks without touching Gen-3."""
    results: Dict[str, TaskTrainingResult] = {}
    for task in tasks:
        tdef = registry.get(task)
        res = train_and_evaluate_task(
            tdef.name,
            samples,
            models_root=models_root,
            registry=registry,
            enforce_split_dimensions=enforce_split_dimensions,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
            l2_reg=l2_reg,
            allow_non_physical=allow_non_physical,
            trust_legacy_provenance=False,
            pilot_collection_only=pilot_collection_only,
            allow_auto_promote=allow_auto_promote,
            candidate_is_experimental=candidate_is_experimental,
            force_promote=force_promote,
            manual_override_nonprod=manual_override_nonprod,
            override_reason=override_reason,
            code_commit=code_commit,
        )
        results[tdef.name] = res
    return results


def format_task_candidates_report_markdown(
    task_results: Mapping[str, Union[TaskTrainingResult, Mapping[str, Any]]],
    *,
    ingestion_summary: Optional[Mapping[str, Any]] = None,
    pilot_collection_only: bool = True,
    models_root: Optional[Union[Path, str]] = None,
    dataset_fingerprint: str = "",
) -> str:
    """Render a readable Markdown inspection report for all task-scoped candidate models."""
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines: List[str] = [
        "# PaXini Task-Scoped Candidate Training Report",
        "",
        f"- **Updated (UTC):** `{now_utc}`",
        f"- **Collection-Only Pilot Mode:** `{'ENABLED (no automatic promotion; Gen-3 unchanged)' if pilot_collection_only else 'DISABLED'}`",
    ]
    if models_root is not None:
        lines.append(f"- **Task Models Root:** `{Path(models_root) / 'tasks'}`")
    if dataset_fingerprint:
        lines.append(f"- **Task Dataset Fingerprint:** `{dataset_fingerprint[:16]}`")
    if ingestion_summary:
        lines.append(
            f"- **Ingested Reconciled Samples:** `{ingestion_summary.get('reconciled_samples', 0)}` "
            f"(raw discovered: `{ingestion_summary.get('raw_episodes_discovered', 0)}`, "
            f"dedup skipped: `{ingestion_summary.get('skipped_duplicates', 0)}`, "
            f"corrections reconciled: `{ingestion_summary.get('correction_audit_count', 0)}`)"
        )

    lines.extend(
        [
            "",
            "## Task Overview",
            "",
            "| Task | Status | Eligible Eps | Unique Specimens | Data Gate | Split (tr/val/bench) | Holdout Acc | Macro-F1 | Candidate Artifact |",
            "| :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: | :--- |",
        ]
    )

    normalized_results: List[Tuple[str, Dict[str, Any]]] = []
    for tname, raw in task_results.items():
        d = raw.to_dict() if isinstance(raw, TaskTrainingResult) else dict(raw)
        normalized_results.append((str(tname), d))

    for tname, d in normalized_results:
        elig = dict(d.get("eligibility_summary") or {})
        gate = dict(d.get("data_gate") or {})
        needed = compute_task_data_gate_counts_needed(gate)
        splits = dict(d.get("split_counts") or {})
        cm = d.get("candidate_metrics") or {}
        split_str = (
            f"`{splits.get('train', 0)}` / `{splits.get('val', 0)}` / `{splits.get('benchmark', 0)}`"
            if splits
            else "—"
        )
        acc_str = f"**{float(cm['accuracy']) * 100:.1f}%**" if cm else "—"
        f1_str = f"{float(cm['macro_f1']) * 100:.1f}%" if cm else "—"
        art = f"`{d['artifact_path']}`" if d.get("artifact_path") else "—"
        gate_cell = "READY" if needed["passed"] else needed["summary"]
        lines.append(
            f"| `{tname}` | `{d.get('status', 'UNKNOWN')}` | `{elig.get('eligible_samples', 0)}` | "
            f"`{needed['unique_specimens_total']}` | {gate_cell} | {split_str} | "
            f"{acc_str} | {f1_str} | {art} |"
        )

    for tname, d in normalized_results:
        gate = dict(d.get("data_gate") or {})
        needed = compute_task_data_gate_counts_needed(gate)
        elig = dict(d.get("eligibility_summary") or {})
        lines.extend(["", f"### Task: `{tname}`", ""])
        lines.append(f"- **Status:** `{d.get('status', 'UNKNOWN')}` (`promoted={bool(d.get('promoted', False))}`)")
        lines.append(
            f"- **Eligibility:** `{elig.get('eligible_samples', 0)}` / `{elig.get('total_input_samples', 0)}` "
            f"reconciled samples eligible (dedup skipped: `{elig.get('dedup_skipped', 0)}`)"
        )
        if elig.get("ineligible_reason_counts"):
            lines.append(f"- **Ineligible Reason Counts:** `{json.dumps(elig['ineligible_reason_counts'], sort_keys=True)}`")

        if not needed["passed"] or d.get("status") == "INSUFFICIENT_DATA":
            lines.append(
                f"- **Data Gate (`INSUFFICIENT_DATA`):** Have `{needed['unique_specimens_total']}` unique physical specimen(s) "
                f"(minimum total required: `{needed['min_unique_specimens_total']}`, "
                f"additional total needed: `{needed['additional_specimens_needed_total']}`)."
            )
            lines.append(
                f"- **Per-Class Specimens:** `{needed['unique_specimens_by_class']}` "
                f"(need >= `{needed['min_classes_meeting_threshold']}` classes with >= `{needed['min_unique_specimens_per_class']}` "
                f"unique physical specimens each; additional per-class needed: `{needed['additional_specimens_needed_by_class']}`)."
            )
            for reason in gate.get("reasons") or ():
                lines.append(f"  - {reason}")
            continue

        cm = dict(d.get("candidate_metrics") or {})
        pd_dec = dict(d.get("promotion_decision") or {})
        reg_entry = dict(d.get("registry_entry") or {})
        lines.append(f"- **Candidate Generation:** `Gen {d.get('generation')}` (`{reg_entry.get('model_id', '')}`)")
        lines.append(f"- **Candidate Artifact:** `{d.get('artifact_path')}`")
        if models_root is not None:
            lines.append(f"- **Task Registry:** `{Path(models_root) / 'tasks' / tname / 'registry.json'}`")
        lines.append(f"- **Unique Physical Specimens by Class:** `{needed['unique_specimens_by_class']}`")
        if cm:
            cal = dict(cm.get("calibration") or {})
            lat = dict(cm.get("inference_latency_ms") or {})
            ood = dict(cm.get("unknown_object_detection") or {})
            lines.append(
                f"- **Holdout Metrics (locked unseen-specimen benchmark, n={cm.get('n', 0)}, specimens={cm.get('unique_specimens', 0)}):** "
                f"Accuracy = **{float(cm.get('accuracy', 0.0)) * 100:.1f}%**, "
                f"Macro-F1 = **{float(cm.get('macro_f1', 0.0)) * 100:.1f}%**, "
                f"FAR = `{float(cm.get('false_acceptance_rate', 0.0)) * 100:.1f}%`, "
                f"FRR = `{float(cm.get('false_rejection_rate', 0.0)) * 100:.1f}%`, "
                f"ECE = `{cal.get('ece', 0.0)}`, Brier = `{cal.get('brier_score', 0.0)}`, "
                f"OOD False Alarm = `{float(ood.get('false_ood_alarm_rate', 0.0)) * 100:.1f}%`, "
                f"Latency p50/p95 = `{lat.get('p50', 0.0):.2f}` / `{lat.get('p95', 0.0):.2f}` ms"
            )
            per_cls = dict(cm.get("per_class") or {})
            if per_cls:
                lines.extend(
                    [
                        "",
                        "| Class | Precision | Recall | F1 | Support |",
                        "| :--- | ---: | ---: | ---: | ---: |",
                    ]
                )
                for cls_name, stats in sorted(per_cls.items()):
                    lines.append(
                        f"| `{cls_name}` | {float(stats.get('precision', 0.0)) * 100:.1f}% | "
                        f"{float(stats.get('recall', 0.0)) * 100:.1f}% | "
                        f"{float(stats.get('f1', 0.0)) * 100:.1f}% | {int(stats.get('support', 0))} |"
                    )
        if pd_dec.get("reasons"):
            lines.append(f"- **Promotion Gate Verdict:** `{pd_dec.get('decision_code', '')}` — {'; '.join(pd_dec['reasons'])}")

    return "\n".join(lines) + "\n"
