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
from dataclasses import dataclass, field
import hashlib
import json
import math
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
    _conv1d_numpy,
    _default_display_name,
    _default_spoken_template,
)
from .model_registry import get_git_commit_sha
from .task_classifiers import (
    TaskModelStore,
    TaskScopedClassifier,
)
from .task_schema import (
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
    validated_classes = list(tdef.validate_vocabulary(class_names))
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
) -> TaskTrainingResult:
    """Run the complete isolated per-task eligibility -> data gate -> split -> train -> eval -> promote flow."""
    tdef = registry.get(task_name)
    store = TaskModelStore(models_root, tdef.name, registry=registry)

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
    assert_zero_group_leakage(splits, dimensions=enforce_split_dimensions)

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
        latest_prod_entry = store.model_registry.latest_promoted()
        if latest_prod_entry is not None:
            parent_model_id = str(latest_prod_entry.get("model_id") or "")
            prod_specimens_total = int(latest_prod_entry.get("unique_physical_specimen_count", 0))

    # 6. Independent per-task fail-closed promotion gate
    gate_cfg = promotion_gate_config or NoRegressionGateConfig(
        min_eval_episodes=max(2, min(8, len(bench_items))),
        min_eval_specimens=max(2, min(4, len({it["physical_specimen_id"] for it in bench_items}))),
        production_mode=True,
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
