"""Standardised Gen 6 Metric Evaluator stratified across finger views and task projections.

Always computes and reports separately:
  Task projections:
    (a) blind 3-SKU bread identity (`croissant`, `soft_bun`, `white_sandwich_bread`)
    (b) blind freshness (`verified_fresh`, `verified_stale`)
    (c) known-SKU freshness (SKU-conditioned freshness overall + per-SKU breakdown)
    (d) joint 6-class accuracy & Macro-F1

  Finger views:
    (i)   `4f`                   — native >=4-finger episodes evaluated on all native fingers
    (ii)  `sim_2f_strongest`     — simulated 2-finger using top-2 highest-peak-Fz fingers
    (ii') `sim_2f_index_middle`  — simulated 2-finger using fixed (`Index-Tip`, `Middle-Tip`) pair
    (iii) `real_2f`              — native 2-finger observations (`n_fingers == 2`), if any exist

  Detailed statistical & calibration metrics:
    - per-class precision, recall, F1, support
    - full confusion matrix
    - negative log-likelihood (NLL)
    - multiclass Brier score
    - Expected Calibration Error (ECE, 10 bins)
    - high-confidence error rate (at confidence >= 0.80 and >= 0.90)
    - OOD metrics (known false alarm rate, distance quantiles, plus AUROC/TPR/FPR@95 when OOD probes provided)
    - CPU inference latency (mean, p50, p95 ms)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from paxini_grip.blind_classifier import BlindPrediction, EpisodeTensors, extract_episode_tensors
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES

from .fingerprint import EpisodeRecord
from .splits import SPLIT_STATUS_PROVISIONAL

FINGER_VIEW_4F = "4f"
FINGER_VIEW_SIM_2F_STRONGEST = "sim_2f_strongest"
FINGER_VIEW_SIM_2F_INDEX_MIDDLE = "sim_2f_index_middle"
FINGER_VIEW_REAL_2F = "real_2f"

ALL_FINGER_VIEWS: Tuple[str, ...] = (
    FINGER_VIEW_4F,
    FINGER_VIEW_SIM_2F_STRONGEST,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_REAL_2F,
)

FIXED_2F_PAIR: Tuple[str, str] = ("Index-Tip", "Middle-Tip")

DEFAULT_SKUS: Tuple[str, ...] = (
    "croissant",
    "soft_bun",
    "white_sandwich_bread",
)
DEFAULT_FRESHNESS_LABELS: Tuple[str, ...] = (
    "verified_fresh",
    "verified_stale",
)


@dataclass
class EpisodePredictionSample:
    """Single evaluated episode prediction record for metric computation."""

    episode_id: str
    true_joint: str
    pred_joint: str
    probabilities: Dict[str, float]
    is_ood: bool
    ood_distance: float
    ood_threshold: float
    latency_ms: float
    finger_view: str
    session_id: str = ""
    device_id: str = ""
    physical_specimen_id: str = ""


def slice_episode_for_finger_view(
    ts: np.ndarray,
    taxels: np.ndarray,
    wrench: np.ndarray,
    metrics: Optional[np.ndarray],
    finger_names: Sequence[str],
    view: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Tuple[str, ...]]]:
    """Slice raw `(T, F, ...)` episode arrays to the requested finger view.

    Returns `None` when the episode is not eligible for `view` (e.g., native 4F episode
    requested under `real_2f`, or an episode missing `Index-Tip` or `Middle-Tip` under
    `sim_2f_index_middle`).
    """
    if taxels.ndim != 4 or wrench.ndim != 3:
        return None
    n_f = int(taxels.shape[1])
    fnames = tuple(str(x) for x in finger_names) if len(finger_names) == n_f else tuple(
        f"finger_{i}" for i in range(n_f)
    )

    if view == FINGER_VIEW_4F:
        if n_f < 4:
            return None
        return ts, taxels, wrench, metrics, fnames

    if view == FINGER_VIEW_REAL_2F:
        if n_f != 2:
            return None
        return ts, taxels, wrench, metrics, fnames

    if view == FINGER_VIEW_SIM_2F_STRONGEST:
        if n_f < 3:
            # Native 2F belongs to real_2f; simulated 2F crops from >2F recordings
            return None
        f_peaks = np.maximum(taxels[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
        if float(np.max(f_peaks)) <= 1e-6:
            f_peaks = np.maximum(wrench[:, :, 2], 0.0).max(axis=0)
        top2 = sorted(int(i) for i in np.argsort(f_peaks)[-2:])
        sub_met = metrics[:, top2] if (metrics is not None and metrics.ndim == 3) else None
        return ts, taxels[:, top2], wrench[:, top2], sub_met, tuple(fnames[i] for i in top2)

    if view == FINGER_VIEW_SIM_2F_INDEX_MIDDLE:
        if n_f < 3:
            return None
        name_to_idx = {name: i for i, name in enumerate(fnames)}
        if FIXED_2F_PAIR[0] not in name_to_idx or FIXED_2F_PAIR[1] not in name_to_idx:
            return None
        pair_idx = [name_to_idx[FIXED_2F_PAIR[0]], name_to_idx[FIXED_2F_PAIR[1]]]
        sub_met = metrics[:, pair_idx] if (metrics is not None and metrics.ndim == 3) else None
        return ts, taxels[:, pair_idx], wrench[:, pair_idx], sub_met, FIXED_2F_PAIR

    raise ValueError(f"Unknown finger view {view!r}; expected one of {ALL_FINGER_VIEWS}")


def _normalize_prob_vector(prob_map: Mapping[str, float], classes: Sequence[str]) -> np.ndarray:
    vec = np.array([max(0.0, float(prob_map.get(c, 0.0))) for c in classes], dtype=np.float64)
    total = float(vec.sum())
    if total <= 1e-12:
        return np.full((len(classes),), 1.0 / max(1, len(classes)), dtype=np.float64)
    return vec / total


def compute_classification_metrics(
    y_true: Sequence[str],
    probs_list: Sequence[Mapping[str, float]],
    classes: Sequence[str],
    *,
    y_pred: Optional[Sequence[str]] = None,
    n_ece_bins: int = 10,
    high_conf_thresholds: Sequence[float] = (0.80, 0.90),
) -> Dict[str, Any]:
    """Compute accuracy, Macro-F1, per-class P/R/F1, confusion matrix, NLL, Brier, ECE, and high-conf error."""
    cls_list = list(classes)
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy": None,
            "macro_f1": None,
            "per_class": {},
            "confusion_matrix": {},
            "nll": None,
            "brier_score": None,
            "brier_per_class": None,
            "ece": None,
            "high_confidence_error": {},
        }

    cls_to_idx = {c: i for i, c in enumerate(cls_list)}
    P = np.stack([_normalize_prob_vector(pm, cls_list) for pm in probs_list], axis=0)  # (N, C)

    if y_pred is None:
        pred_indices = np.argmax(P, axis=1)
        preds = [cls_list[int(i)] for i in pred_indices]
    else:
        preds = [str(p) for p in y_pred]

    correct = np.array([1.0 if yt == yp else 0.0 for yt, yp in zip(y_true, preds)], dtype=np.float64)
    confs = np.array(
        [float(P[i, cls_to_idx[yp]]) if yp in cls_to_idx else float(np.max(P[i])) for i, yp in enumerate(preds)],
        dtype=np.float64,
    )

    # Confusion matrix & per-class precision / recall / F1
    all_labels = sorted(set(cls_list) | set(y_true) | set(preds))
    cm: Dict[str, Dict[str, int]] = {c: {c2: 0 for c2 in all_labels} for c in all_labels}
    for yt, yp in zip(y_true, preds):
        cm[yt][yp] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    f1_present: List[float] = []
    for c in cls_list:
        tp = cm.get(c, {}).get(c, 0)
        fp = sum(cm[other].get(c, 0) for other in all_labels if other != c)
        fn = sum(cm.get(c, {}).get(other, 0) for other in all_labels if other != c)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_present.append(f1)
        per_class[c] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(support),
        }

    # NLL & Brier score
    eps = 1e-12
    nll_vals: List[float] = []
    brier_vals: List[float] = []
    for i, yt in enumerate(y_true):
        if yt in cls_to_idx:
            t_idx = cls_to_idx[yt]
            p_true = float(np.clip(P[i, t_idx], eps, 1.0))
            nll_vals.append(-math.log(p_true))
            one_hot = np.zeros((len(cls_list),), dtype=np.float64)
            one_hot[t_idx] = 1.0
            brier_vals.append(float(np.sum((P[i] - one_hot) ** 2)))

    nll = float(np.mean(nll_vals)) if nll_vals else None
    brier = float(np.mean(brier_vals)) if brier_vals else None
    brier_per_class = (brier / max(1, len(cls_list))) if brier is not None else None

    # Expected Calibration Error (ECE)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    for bi in range(n_ece_bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == n_ece_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))

    # High-confidence error rates
    hc_errors: Dict[str, Dict[str, Any]] = {}
    for thr in high_conf_thresholds:
        key = f"conf_ge_{int(round(thr * 100))}"
        mask = confs >= float(thr)
        n_hc = int(np.sum(mask))
        n_hc_err = int(np.sum(mask & (correct < 0.5)))
        hc_errors[key] = {
            "threshold": float(thr),
            "n_high_conf": n_hc,
            "n_high_conf_errors": n_hc_err,
            "error_rate_given_high_conf": round(float(n_hc_err / n_hc), 4) if n_hc > 0 else 0.0,
            "fraction_of_all_episodes": round(float(n_hc_err / n), 4),
        }

    return {
        "n": int(n),
        "accuracy": round(float(np.mean(correct)), 4),
        "macro_f1": round(float(np.mean(f1_present)) if f1_present else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "nll": round(float(nll), 5) if nll is not None else None,
        "brier_score": round(float(brier), 5) if brier is not None else None,
        "brier_per_class": round(float(brier_per_class), 5) if brier_per_class is not None else None,
        "ece": round(float(ece), 5),
        "high_confidence_error": hc_errors,
    }


def compute_ood_metrics(
    known_distances: Sequence[float],
    known_is_ood: Sequence[bool],
    *,
    ood_threshold: Optional[float] = None,
    unknown_distances: Optional[Sequence[float]] = None,
    unknown_is_ood: Optional[Sequence[bool]] = None,
    known_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute OOD false alarm rate, distance quantiles, per-class false alarm rate, and AUROC/FPR@95."""
    kd = np.asarray(known_distances, dtype=np.float64)
    kf = np.asarray(known_is_ood, dtype=bool)

    per_class_far: Dict[str, float] = {}
    if known_labels is not None and len(known_labels) == len(kf):
        by_cls: Dict[str, List[bool]] = defaultdict(list)
        for lbl, flg in zip(known_labels, known_is_ood):
            by_cls[str(lbl)].append(bool(flg))
        for c in sorted(by_cls):
            per_class_far[c] = round(float(np.mean(by_cls[c])), 4)

    out: Dict[str, Any] = {
        "n_known": int(kd.size),
        "n_unknown": int(len(unknown_distances)) if unknown_distances is not None else 0,
        "ood_threshold": round(float(ood_threshold), 4) if ood_threshold is not None else None,
        "false_ood_alarm_rate": round(float(np.mean(kf)), 4) if kf.size else None,
        "per_class_false_ood_alarm_rate": per_class_far,
        "mean_known_ood_distance": round(float(np.mean(kd)), 4) if kd.size else None,
        "p95_known_ood_distance": round(float(np.percentile(kd, 95)), 4) if kd.size else None,
        "p98_known_ood_distance": round(float(np.percentile(kd, 98)), 4) if kd.size else None,
        "unknown_detection_rate": None,
        "mean_unknown_ood_distance": None,
        "auroc": None,
        "fpr_at_95_tpr": None,
    }

    if unknown_distances is not None and len(unknown_distances) > 0 and kd.size > 0:
        ud = np.asarray(unknown_distances, dtype=np.float64)
        uf = (
            np.asarray(unknown_is_ood, dtype=bool)
            if unknown_is_ood is not None
            else (ud > float(ood_threshold) if ood_threshold is not None else np.zeros(len(ud), dtype=bool))
        )
        out["unknown_detection_rate"] = round(float(np.mean(uf)), 4)
        out["mean_unknown_ood_distance"] = round(float(np.mean(ud)), 4)

        # Exact Mann-Whitney U / ROC-AUC for OOD distance (higher = more OOD)
        y_bin = np.concatenate([np.zeros(kd.size, dtype=np.int32), np.ones(ud.size, dtype=np.int32)])
        scores = np.concatenate([kd, ud])
        order = np.argsort(-scores, kind="mergesort")
        y_sorted = y_bin[order]
        tps = np.cumsum(y_sorted == 1)
        fps = np.cumsum(y_sorted == 0)
        tpr = np.concatenate([[0.0], tps / max(1, ud.size)])
        fpr = np.concatenate([[0.0], fps / max(1, kd.size)])
        auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        out["auroc"] = round(auroc, 4)

        # FPR at >= 95% TPR
        idx_95 = np.flatnonzero(tpr >= 0.95)
        out["fpr_at_95_tpr"] = round(float(fpr[idx_95[0]]), 4) if idx_95.size else 1.0

    return out


def _split_joint_label(joint: str) -> Tuple[str, str]:
    if "|" in joint:
        sku, fr = joint.split("|", 1)
        return sku, fr
    return joint, "unknown"


def _marginalize_sku_probs(prob_map: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, p in prob_map.items():
        sku, _ = _split_joint_label(k)
        out[sku] = out.get(sku, 0.0) + float(p)
    return out


def _marginalize_freshness_probs(prob_map: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, p in prob_map.items():
        _, fr = _split_joint_label(k)
        if fr != "unknown":
            out[fr] = out.get(fr, 0.0) + float(p)
    return out


def _condition_freshness_on_sku(
    prob_map: Mapping[str, float],
    true_sku: str,
    freshness_labels: Sequence[str] = DEFAULT_FRESHNESS_LABELS,
) -> Dict[str, float]:
    raw = {fr: max(0.0, float(prob_map.get(f"{true_sku}|{fr}", 0.0))) for fr in freshness_labels}
    total = sum(raw.values())
    if total <= 1e-12:
        return {fr: 1.0 / max(1, len(freshness_labels)) for fr in freshness_labels}
    return {fr: val / total for fr, val in raw.items()}


def compute_view_metrics(
    samples: Sequence[EpisodePredictionSample],
    *,
    joint_classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
    skus: Sequence[str] = DEFAULT_SKUS,
    freshness_labels: Sequence[str] = DEFAULT_FRESHNESS_LABELS,
    ood_samples: Optional[Sequence[EpisodePredictionSample]] = None,
    excluded_count: int = 0,
    note: str = "",
) -> Dict[str, Any]:
    """Compute all 4 standardised task metrics + OOD + latency for one finger view."""
    n = len(samples)
    if n == 0:
        return {
            "available": False,
            "n": 0,
            "unique_specimens": 0,
            "excluded_count": int(excluded_count),
            "note": note or "No eligible episodes for this finger view.",
            "blind_3sku": None,
            "blind_freshness": None,
            "known_sku_freshness": None,
            "joint_6class": None,
            "ood": None,
            "cpu_latency_ms": None,
        }

    joint_true = [s.true_joint for s in samples]
    joint_probs = [s.probabilities for s in samples]
    joint_metrics = compute_classification_metrics(joint_true, joint_probs, joint_classes)

    sku_true = [_split_joint_label(s.true_joint)[0] for s in samples]
    sku_probs = [_marginalize_sku_probs(s.probabilities) for s in samples]
    blind_3sku = compute_classification_metrics(sku_true, sku_probs, skus)

    fr_true = [_split_joint_label(s.true_joint)[1] for s in samples]
    fr_probs = [_marginalize_freshness_probs(s.probabilities) for s in samples]
    blind_freshness = compute_classification_metrics(fr_true, fr_probs, freshness_labels)

    cond_fr_probs = [
        _condition_freshness_on_sku(s.probabilities, sku, freshness_labels)
        for s, sku in zip(samples, sku_true)
    ]
    known_sku_freshness = compute_classification_metrics(fr_true, cond_fr_probs, freshness_labels)

    per_sku_freshness: Dict[str, Any] = {}
    for sku in skus:
        idx = [i for i, s_true in enumerate(sku_true) if s_true == sku]
        if idx:
            per_sku_freshness[sku] = compute_classification_metrics(
                [fr_true[i] for i in idx],
                [cond_fr_probs[i] for i in idx],
                freshness_labels,
            )
        else:
            per_sku_freshness[sku] = {"n": 0, "accuracy": None, "macro_f1": None}
    known_sku_freshness["per_sku"] = per_sku_freshness

    ood_thr = float(samples[0].ood_threshold) if samples else None
    ood_metrics = compute_ood_metrics(
        [s.ood_distance for s in samples],
        [s.is_ood for s in samples],
        ood_threshold=ood_thr,
        unknown_distances=[u.ood_distance for u in ood_samples] if ood_samples else None,
        unknown_is_ood=[u.is_ood for u in ood_samples] if ood_samples else None,
        known_labels=joint_true,
    )

    lat = np.asarray([s.latency_ms for s in samples], dtype=np.float64)
    latency_stats = {
        "mean_ms": round(float(np.mean(lat)), 4),
        "p50_ms": round(float(np.percentile(lat, 50)), 4),
        "p95_ms": round(float(np.percentile(lat, 95)), 4),
        "n_timed": int(lat.size),
    }

    # Optional per-session and per-device breakdown for weakness analysis
    by_session: Dict[str, List[EpisodePredictionSample]] = defaultdict(list)
    by_device: Dict[str, List[EpisodePredictionSample]] = defaultdict(list)
    for s in samples:
        if s.session_id:
            by_session[s.session_id].append(s)
        if s.device_id:
            by_device[s.device_id].append(s)

    def _slice_summary(groups: Mapping[str, List[EpisodePredictionSample]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for gname in sorted(groups):
            g_samps = groups[gname]
            g_acc = sum(1 for x in g_samps if x.true_joint == x.pred_joint) / len(g_samps)
            out[gname] = {
                "n": len(g_samps),
                "joint_6class_acc": round(float(g_acc), 4),
            }
        return out

    return {
        "available": True,
        "n": int(n),
        "unique_specimens": len({s.physical_specimen_id for s in samples if s.physical_specimen_id}),
        "excluded_count": int(excluded_count),
        "note": note,
        "blind_3sku": blind_3sku,
        "blind_freshness": blind_freshness,
        "known_sku_freshness": known_sku_freshness,
        "joint_6class": joint_metrics,
        "ood": ood_metrics,
        "cpu_latency_ms": latency_stats,
        "by_session": _slice_summary(by_session),
        "by_device": _slice_summary(by_device),
    }


def evaluate_model_on_episodes(
    model: Any,
    episodes: Sequence[EpisodeRecord],
    *,
    ood_episodes: Optional[Sequence[EpisodeRecord]] = None,
    finger_views: Sequence[str] = ALL_FINGER_VIEWS,
    split_manifest_id: str = "unspecified",
    split_status: str = SPLIT_STATUS_PROVISIONAL,
    split_name: str = "test",
    joint_classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
    array_loader: Optional[
        Callable[[EpisodeRecord], Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]
    ] = None,
) -> Dict[str, Any]:
    """Run standardised evaluation of `model` across every requested finger view.

    Loads each episode's raw arrays once, slices into each requested finger view (`4f`,
    `sim_2f_strongest`, `sim_2f_index_middle`, `real_2f`), extracts deterministic
    `EpisodeTensors`, times CPU inference, and aggregates all standardised metrics.
    """
    loader = array_loader if array_loader is not None else (lambda ep: ep.load_arrays())

    preds_by_view: Dict[str, List[EpisodePredictionSample]] = {v: [] for v in finger_views}
    excluded_by_view: Dict[str, int] = {v: 0 for v in finger_views}
    ood_by_view: Dict[str, List[EpisodePredictionSample]] = {v: [] for v in finger_views}

    def _run_batch(batch: Sequence[EpisodeRecord], target_map: Dict[str, List[EpisodePredictionSample]], count_excl: bool) -> None:
        for ep in batch:
            ts, tax, wr, met = loader(ep)
            for view in finger_views:
                sliced = slice_episode_for_finger_view(ts, tax, wr, met, ep.finger_names, view)
                if sliced is None:
                    if count_excl:
                        excluded_by_view[view] += 1
                    continue
                s_ts, s_tax, s_wr, s_met, s_fnames = sliced
                tensors: EpisodeTensors = extract_episode_tensors(
                    s_ts, s_tax, s_wr, s_met, finger_names=s_fnames
                )
                t0 = time.perf_counter()
                pred: BlindPrediction = model.predict(tensors)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                target_map[view].append(
                    EpisodePredictionSample(
                        episode_id=ep.episode_id,
                        true_joint=ep.joint_label,
                        pred_joint=str(pred.predicted_class),
                        probabilities=dict(pred.probabilities),
                        is_ood=bool(pred.is_ood),
                        ood_distance=float(pred.ood_distance),
                        ood_threshold=float(pred.ood_threshold),
                        latency_ms=dt_ms,
                        finger_view=view,
                        session_id=ep.session_id,
                        device_id=ep.device_id,
                        physical_specimen_id=ep.physical_specimen_id,
                    )
                )

    _run_batch(episodes, preds_by_view, count_excl=True)
    if ood_episodes:
        _run_batch(ood_episodes, ood_by_view, count_excl=False)

    view_results: Dict[str, Any] = {}
    all_latencies: List[float] = []
    for view in finger_views:
        samps = preds_by_view[view]
        all_latencies.extend(s.latency_ms for s in samps)
        note = ""
        if view == FINGER_VIEW_REAL_2F and not samps:
            note = "No real 2-finger (n_fingers == 2) observations present in this split."
        elif view == FINGER_VIEW_SIM_2F_INDEX_MIDDLE:
            note = (
                f"Fixed pair {FIXED_2F_PAIR[0]}+{FIXED_2F_PAIR[1]}; "
                f"excluded {excluded_by_view[view]} episodes missing required fingers or <3F."
            )
        elif view == FINGER_VIEW_SIM_2F_STRONGEST:
            note = (
                f"Strongest-2F by peak normal force Fz; "
                f"excluded {excluded_by_view[view]} episodes with <3F."
            )
        view_results[view] = compute_view_metrics(
            samps,
            joint_classes=joint_classes,
            ood_samples=ood_by_view[view] if ood_episodes else None,
            excluded_count=excluded_by_view[view],
            note=note,
        )

    lat_summary = (
        {
            "mean_ms": round(float(np.mean(all_latencies)), 4),
            "p50_ms": round(float(np.percentile(all_latencies, 50)), 4),
            "p95_ms": round(float(np.percentile(all_latencies, 95)), 4),
            "n_timed": len(all_latencies),
        }
        if all_latencies
        else {"mean_ms": None, "p50_ms": None, "p95_ms": None, "n_timed": 0}
    )

    is_provisional = split_status == SPLIT_STATUS_PROVISIONAL
    return {
        "metric_label": "PROVISIONAL" if is_provisional else "WS-B FINAL",
        "split_status": split_status,
        "split_manifest_id": split_manifest_id,
        "split_name": split_name,
        "n_input_episodes": len(episodes),
        "n_ood_episodes": len(ood_episodes or ()),
        "finger_views": view_results,
        "cpu_latency_ms": lat_summary,
    }
