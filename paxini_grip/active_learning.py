"""Autonomous Bahasa Indonesia Active Learning & Balanced Worker Collection Planner (Workstream B2).

Consumes ONLY eligible ``DEVELOPMENT_VALIDATION`` evaluation reports (strictly refusing any
``LOCKED_FINAL_EVALUATION`` or historical ``untouched_final_holdout`` evidence) together with
current dataset class / bakery / negative distributions to identify:
  1. Highest confusion pairs (from the 6x6 confusion matrix)
  2. Weakest bread classes (lowest F1 / recall)
  3. Weakest freshness distinctions (per-SKU fresh vs stale error)
  4. Missing or underrepresented bakery diversity
  5. Missing or underrepresented non-bread negative categories
  6. Device / operator discrepancies
  7. Most uncertain sample groups (highest entropy / UNCERTAIN abstention rate)

Outputs:
  - Concrete, simple, natural **Bahasa Indonesia** worker collection instructions (strictly free
    of Bahasa Malaysia false friends and technical ML jargon).
  - Structured **English executive summary for YC** with diagnostic evidence and priority scores.
  - A **balanced minimum collection programme** (per-class floors + single-class share cap) so
    hard-sample targeting never distorts the overall training distribution.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .clp_evaluator import (
    CANONICAL_3_PRODUCTS,
    CANONICAL_6_CLASSES,
    FORBIDDEN_EVAL_SPLIT_TOKENS,
    HoldoutLeakageError,
    SPLIT_ROLE_DEVELOPMENT_VALIDATION,
    _check_record_holdout_violation,
    _norm_token,
)
from .negative_collection import KNOWN_NEGATIVE_LABELS, is_negative_label

ACTIVE_LEARNING_PLAN_SCHEMA = "paxini_active_learning_plan_v1"


class ActiveLearningLeakageError(HoldoutLeakageError):
    """Raised when active learning receives LOCKED_FINAL_EVALUATION or untouched holdout data."""


# Natural everyday Bahasa Indonesia class names (zero Malay false friends)
INDONESIAN_CLASS_PHRASES: Dict[str, str] = {
    "soft_bun|verified_fresh": "roti bun segar",
    "soft_bun|verified_stale": "roti bun berumur 24 jam",
    "croissant|verified_fresh": "croissant segar",
    "croissant|verified_stale": "croissant berumur 24 jam",
    "white_sandwich_bread|verified_fresh": "roti tawar segar",
    "white_sandwich_bread|verified_stale": "roti tawar berumur 24 jam",
}

INDONESIAN_PRODUCT_PHRASES: Dict[str, str] = {
    "soft_bun": "roti bun",
    "croissant": "croissant",
    "white_sandwich_bread": "roti tawar",
}

ENGLISH_CLASS_NAMES: Dict[str, str] = {
    "soft_bun|verified_fresh": "Fresh Soft Bun",
    "soft_bun|verified_stale": "Stale Soft Bun (24h+)",
    "croissant|verified_fresh": "Fresh Croissant",
    "croissant|verified_stale": "Stale Croissant (24h+)",
    "white_sandwich_bread|verified_fresh": "Fresh White Sandwich Bread",
    "white_sandwich_bread|verified_stale": "Stale White Sandwich Bread (24h+)",
}

INDONESIAN_NEGATIVE_PHRASES: Dict[str, str] = {
    "negative|table": "permukaan meja keras",
    "negative|laptop": "permukaan laptop",
    "negative|mouse_pad": "alas mouse",
    "negative|sponge": "spons",
    "negative|fabric": "kain",
    "negative|air_pinch": "cubitan udara kosong",
    "negative|finger_on_finger": "jari bertemu jari",
}


@dataclass
class ActiveLearningConfig:
    """Knobs controlling balanced active-learning batch allocation."""

    total_bread_target_samples: int = 90
    min_per_bread_class: int = 10            # Balanced minimum floor across all 6 classes
    max_single_class_share: float = 0.30     # Prevents hard samples from distorting distribution
    min_bakeries_per_class: int = 2
    min_negative_per_category: int = 8
    total_negative_target_samples: int = 20
    device_gap_alert_pp: float = 8.0
    operator_gap_alert_pp: float = 8.0
    max_worker_instructions: int = 10


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _extract_single_eval_report(eval_output: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept either a single model eval report or a champion-vs-challenger comparison report."""
    if not isinstance(eval_output, Mapping):
        raise ValueError("eval_output must be a mapping.")
    # Top-level split leakage check BEFORE unwrapping
    _assert_eval_report_dev_val_only(eval_output, context="active_learning top-level report")
    if "challenger" in eval_output and isinstance(eval_output["challenger"], Mapping):
        chall = eval_output["challenger"]
        _assert_eval_report_dev_val_only(chall, context="active_learning challenger report")
        return chall
    if "champion" in eval_output and isinstance(eval_output["champion"], Mapping):
        champ = eval_output["champion"]
        _assert_eval_report_dev_val_only(champ, context="active_learning champion report")
        return champ
    return eval_output


def _assert_eval_report_dev_val_only(report: Mapping[str, Any], *, context: str) -> None:
    """Fail-closed: active learning may ONLY read DEVELOPMENT_VALIDATION reports."""
    split_tok = _norm_token(report.get("split_role") or report.get("eval_split") or report.get("split"))
    if split_tok in FORBIDDEN_EVAL_SPLIT_TOKENS or "LOCKED_FINAL" in split_tok or "UNTOUCHED" in split_tok:
        raise ActiveLearningLeakageError(
            f"Refused {context}: active learning MUST NEVER consume locked/blind holdout "
            f"(received split_role={report.get('split_role')!r})."
        )
    if split_tok != SPLIT_ROLE_DEVELOPMENT_VALIDATION:
        raise ActiveLearningLeakageError(
            f"Refused {context}: active learning requires split_role='DEVELOPMENT_VALIDATION', "
            f"got {report.get('split_role')!r}."
        )
    if not bool(report.get("holdout_leakage_checked", False)):
        raise ActiveLearningLeakageError(
            f"Refused {context}: report does not confirm holdout_leakage_checked=True."
        )
    # Also scan nested leakage_audit or manifest paths for untouched_final_holdout
    raw_str = str(report.get("dataset_manifest") or report.get("manifest_path") or "").lower()
    if "untouched_final_holdout" in raw_str or "locked_final_evaluation" in raw_str:
        raise ActiveLearningLeakageError(
            f"Refused {context}: report references forbidden holdout path {raw_str!r}."
        )


def summarize_dataset_distribution(
    dataset_records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize class, bakery, negative-category, device, and operator distributions.

    Hard-rejects any LOCKED_FINAL_EVALUATION or untouched_final_holdout records if passed in!
    """
    class_counts: Counter[str] = Counter({c: 0 for c in CANONICAL_6_CLASSES})
    bakeries_by_class: Dict[str, Set[str]] = {c: set() for c in CANONICAL_6_CLASSES}
    bakery_counts: Counter[str] = Counter()
    negative_counts: Counter[str] = Counter({n: 0 for n in KNOWN_NEGATIVE_LABELS})
    operator_counts: Counter[str] = Counter()
    device_counts: Counter[str] = Counter()
    specimens_by_class: Dict[str, Set[str]] = {c: set() for c in CANONICAL_6_CLASSES}

    for idx, rec in enumerate(dataset_records):
        viol = _check_record_holdout_violation(rec)
        if viol is not None:
            raise ActiveLearningLeakageError(
                f"Active learning dataset distribution refused holdout record #{idx} "
                f"({rec.get('episode_id')}): {viol}"
            )
        lbl = str(rec.get("label") or rec.get("negative_label") or rec.get("object_label") or "").strip()
        bakery = str(rec.get("bakery_id") or rec.get("toko_id") or rec.get("site_id") or "").strip()
        op = str(rec.get("operator_id") or rec.get("operator_pseudonym") or "").strip()
        dev = str(rec.get("glove_id") or rec.get("device_id") or rec.get("device_pseudonym") or "").strip()
        sid = str(rec.get("physical_specimen_id") or rec.get("specimen_id") or rec.get("sample_id") or "").strip()

        if op:
            operator_counts[op] += 1
        if dev:
            device_counts[dev] += 1

        if bool(rec.get("is_negative_control", False)) or is_negative_label(lbl):
            nlbl = lbl.lower() if is_negative_label(lbl) else "negative|unknown"
            negative_counts[nlbl] += 1
            continue

        if lbl:
            class_counts[lbl] += 1
            if bakery:
                bakeries_by_class.setdefault(lbl, set()).add(bakery)
                bakery_counts[bakery] += 1
            if sid:
                specimens_by_class.setdefault(lbl, set()).add(sid)

    return {
        "class_counts": dict(class_counts),
        "specimens_per_class": {c: len(s) for c, s in sorted(specimens_by_class.items())},
        "bakeries_per_class": {c: sorted(b) for c, b in sorted(bakeries_by_class.items())},
        "bakery_counts": dict(bakery_counts),
        "negative_counts": dict(negative_counts),
        "operator_counts": dict(operator_counts),
        "device_counts": dict(device_counts),
    }


def _extract_diagnostics_from_eval(
    eval_report: Mapping[str, Any],
    dataset_dist: Mapping[str, Any],
    cfg: ActiveLearningConfig,
) -> Dict[str, Any]:
    """Mine all 7 diagnostic signals from the DEVELOPMENT_VALIDATION report + dataset distribution."""
    ep_level = eval_report.get("episode_level") or {}
    cm_by_class: Mapping[str, Mapping[str, int]] = (ep_level.get("confusion_matrix") or {}).get("by_class") or {}
    per_class: Mapping[str, Mapping[str, Any]] = ep_level.get("per_class") or {}
    per_sku_fresh: Mapping[str, float] = ep_level.get("per_sku_freshness_accuracy") or {}
    slices = eval_report.get("slices") or {}
    neg_abst = eval_report.get("negative_and_abstention") or {}
    diag = eval_report.get("diagnostics") or {}

    # 1. Highest confusion pairs (off-diagonal in 6x6 confusion matrix)
    confusion_pairs: List[Dict[str, Any]] = []
    for true_cls, row in cm_by_class.items():
        row_total = sum(int(v) for v in row.values())
        if row_total <= 0:
            continue
        for pred_cls, cnt in row.items():
            c_int = int(cnt)
            if pred_cls != true_cls and c_int > 0:
                confusion_pairs.append(
                    {
                        "true_class": true_cls,
                        "predicted_class": pred_cls,
                        "count": c_int,
                        "rate": round(c_int / row_total, 4),
                    }
                )
    confusion_pairs.sort(key=lambda x: (x["count"], x["rate"]), reverse=True)

    # 2. Weakest bread classes (sorted ascending by F1, then recall)
    weakest_classes: List[Dict[str, Any]] = []
    for cls_name in CANONICAL_6_CLASSES:
        stats = per_class.get(cls_name) or {}
        f1 = float(stats.get("f1", 0.0))
        rec = float(stats.get("recall", 0.0))
        prec = float(stats.get("precision", 0.0))
        sup = int(stats.get("support", 0))
        weakest_classes.append(
            {
                "class_name": cls_name,
                "f1": round(f1, 4),
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "support": sup,
            }
        )
    weakest_classes.sort(key=lambda x: (x["f1"], x["recall"], x["support"]))

    # 3. Weakest freshness distinctions per SKU
    weakest_freshness: List[Dict[str, Any]] = []
    for sku in CANONICAL_3_PRODUCTS:
        fr_acc = per_sku_fresh.get(sku)
        fresh_cls = f"{sku}|verified_fresh"
        stale_cls = f"{sku}|verified_stale"
        f_as_s = int((cm_by_class.get(fresh_cls) or {}).get(stale_cls, 0))
        s_as_f = int((cm_by_class.get(stale_cls) or {}).get(fresh_cls, 0))
        weakest_freshness.append(
            {
                "product": sku,
                "freshness_accuracy": round(float(fr_acc), 4) if fr_acc is not None else None,
                "fresh_misclassified_as_stale": f_as_s,
                "stale_misclassified_as_fresh": s_as_f,
                "total_freshness_errors": f_as_s + s_as_f,
            }
        )
    weakest_freshness.sort(
        key=lambda x: (
            x["freshness_accuracy"] if x["freshness_accuracy"] is not None else -1.0,
            -x["total_freshness_errors"],
        )
    )

    # 4. Missing / underrepresented bakery diversity
    bakeries_per_class = dataset_dist.get("bakeries_per_class") or {}
    bakery_gaps: List[Dict[str, Any]] = []
    for cls_name in CANONICAL_6_CLASSES:
        bks = list(bakeries_per_class.get(cls_name) or [])
        if len(bks) < cfg.min_bakeries_per_class:
            bakery_gaps.append(
                {
                    "class_name": cls_name,
                    "current_bakery_count": len(bks),
                    "current_bakeries": bks,
                    "target_min_bakeries": cfg.min_bakeries_per_class,
                }
            )
    bakery_gaps.sort(key=lambda x: (x["current_bakery_count"], x["class_name"]))

    # 5. Missing / underrepresented negative categories + weak negative rejection
    neg_counts = dataset_dist.get("negative_counts") or {}
    neg_per_cat = neg_abst.get("per_category_rejection") or {}
    negative_gaps: List[Dict[str, Any]] = []
    for neg_lbl in KNOWN_NEGATIVE_LABELS:
        cnt = int(neg_counts.get(neg_lbl, 0))
        rej_info = neg_per_cat.get(neg_lbl) or {}
        rej_rate = rej_info.get("rejection_rate")
        needs_more = cnt < cfg.min_negative_per_category or (rej_rate is not None and float(rej_rate) < 0.85)
        if needs_more:
            negative_gaps.append(
                {
                    "negative_label": neg_lbl,
                    "current_count": cnt,
                    "eval_rejection_rate": float(rej_rate) if rej_rate is not None else None,
                    "deficit": max(0, cfg.min_negative_per_category - cnt),
                }
            )
    negative_gaps.sort(
        key=lambda x: (
            x["eval_rejection_rate"] if x["eval_rejection_rate"] is not None else 0.5,
            x["current_count"],
        )
    )

    # 6. Device / operator discrepancies
    discrepancies: List[Dict[str, Any]] = []
    n2f = slices.get("native_2f") or {}
    n4f = slices.get("native_4f") or {}
    if n2f.get("present") and n4f.get("present"):
        acc_2f = float(n2f["six_class_accuracy"]["point"])
        acc_4f = float(n4f["six_class_accuracy"]["point"])
        gap_pp = abs(acc_4f - acc_2f) * 100.0
        if gap_pp >= cfg.device_gap_alert_pp:
            weaker = "native_2f" if acc_2f < acc_4f else "native_4f"
            discrepancies.append(
                {
                    "type": "finger_mode_gap",
                    "weaker_slice": weaker,
                    "gap_pp": round(gap_pp, 2),
                    "native_2f_acc": acc_2f,
                    "native_4f_acc": acc_4f,
                }
            )

    by_device = diag.get("by_device") or {}
    if len(by_device) >= 2:
        accs = [(d, float(v["accuracy"]), int(v["n"])) for d, v in by_device.items() if int(v.get("n", 0)) >= 3]
        if len(accs) >= 2:
            accs.sort(key=lambda x: x[1])
            gap_pp = (accs[-1][1] - accs[0][1]) * 100.0
            if gap_pp >= cfg.device_gap_alert_pp:
                discrepancies.append(
                    {
                        "type": "device_accuracy_gap",
                        "weakest_device": accs[0][0],
                        "weakest_acc": accs[0][1],
                        "strongest_device": accs[-1][0],
                        "strongest_acc": accs[-1][1],
                        "gap_pp": round(gap_pp, 2),
                    }
                )

    by_op = diag.get("by_operator") or {}
    if len(by_op) >= 2:
        op_accs = [(o, float(v["accuracy"]), int(v["n"])) for o, v in by_op.items() if int(v.get("n", 0)) >= 3]
        if len(op_accs) >= 2:
            op_accs.sort(key=lambda x: x[1])
            gap_pp = (op_accs[-1][1] - op_accs[0][1]) * 100.0
            if gap_pp >= cfg.operator_gap_alert_pp:
                discrepancies.append(
                    {
                        "type": "operator_accuracy_gap",
                        "weakest_operator": op_accs[0][0],
                        "weakest_acc": op_accs[0][1],
                        "strongest_operator": op_accs[-1][0],
                        "strongest_acc": op_accs[-1][1],
                        "gap_pp": round(gap_pp, 2),
                    }
                )

    # 7. Most uncertain sample groups
    unc_by_cls = diag.get("uncertainty_by_class") or {}
    uncertain_groups: List[Dict[str, Any]] = []
    for cls_name, u in unc_by_cls.items():
        uncertain_groups.append(
            {
                "class_name": cls_name,
                "mean_normalized_entropy": float(u.get("mean_normalized_entropy", 0.0)),
                "mean_confidence": float(u.get("mean_confidence", 1.0)),
                "uncertain_rate": float(u.get("uncertain_rate", 0.0)),
                "n": int(u.get("n", 0)),
            }
        )
    uncertain_groups.sort(
        key=lambda x: (x["uncertain_rate"], x["mean_normalized_entropy"], -x["mean_confidence"]),
        reverse=True,
    )

    return {
        "highest_confusion_pairs": confusion_pairs[:6],
        "weakest_bread_classes": weakest_classes,
        "weakest_freshness_distinctions": weakest_freshness,
        "missing_bakery_diversity": bakery_gaps,
        "missing_negative_categories": negative_gaps,
        "device_operator_discrepancies": discrepancies,
        "most_uncertain_groups": uncertain_groups[:6],
    }


def _allocate_balanced_bread_targets(
    diagnostics: Mapping[str, Any],
    dataset_dist: Mapping[str, Any],
    cfg: ActiveLearningConfig,
) -> Dict[str, int]:
    """Allocate per-class sample counts with a balanced floor AND single-class share cap.

    Guarantees that targeted hard-sample collection NEVER starves any class or lets one
    class exceed `cfg.max_single_class_share` of total bread collection targets.
    """
    n_classes = len(CANONICAL_6_CLASSES)
    total_budget = max(cfg.total_bread_target_samples, cfg.min_per_bread_class * n_classes)
    max_per_class = max(cfg.min_per_bread_class, int(round(total_budget * cfg.max_single_class_share)))

    # Start with balanced baseline minimum for every canonical bread class
    alloc: Dict[str, int] = {c: int(cfg.min_per_bread_class) for c in CANONICAL_6_CLASSES}
    remaining = total_budget - sum(alloc.values())
    if remaining <= 0:
        return alloc

    # Compute priority need score per class from all diagnostic signals
    scores: Dict[str, float] = {c: 0.1 for c in CANONICAL_6_CLASSES}
    class_counts = dataset_dist.get("class_counts") or {}
    max_cnt = max([int(class_counts.get(c, 0)) for c in CANONICAL_6_CLASSES] + [1])

    for w in diagnostics.get("weakest_bread_classes") or []:
        c = w["class_name"]
        if c in scores:
            scores[c] += (1.0 - float(w["f1"])) * 2.5 + (1.0 - float(w["recall"])) * 1.5

    for pair in (diagnostics.get("highest_confusion_pairs") or [])[:4]:
        tc = pair["true_class"]
        pc = pair["predicted_class"]
        if tc in scores:
            scores[tc] += float(pair["rate"]) * 2.0
        if pc in scores:
            scores[pc] += float(pair["rate"]) * 0.8

    for bg in diagnostics.get("missing_bakery_diversity") or []:
        c = bg["class_name"]
        if c in scores:
            deficit = max(0, int(bg["target_min_bakeries"]) - int(bg["current_bakery_count"]))
            scores[c] += 0.9 * deficit

    for ug in (diagnostics.get("most_uncertain_groups") or [])[:3]:
        c = ug["class_name"]
        if c in scores:
            scores[c] += float(ug["mean_normalized_entropy"]) * 1.2 + float(ug["uncertain_rate"]) * 1.0

    # Underrepresented classes in current dataset get a balancing boost
    for c in CANONICAL_6_CLASSES:
        cnt = int(class_counts.get(c, 0))
        scarcity = 1.0 - (cnt / max(1, max_cnt))
        scores[c] += 0.8 * scarcity

    # Distribute remaining budget in steps of 5 (clean round worker counts) respecting cap
    step = 5
    while remaining >= step:
        eligible = [c for c in CANONICAL_6_CLASSES if alloc[c] + step <= max_per_class]
        if not eligible:
            break
        # Pick highest score / current allocation ratio to stay balanced
        best_c = max(eligible, key=lambda c: scores[c] / (1.0 + 0.08 * (alloc[c] - cfg.min_per_bread_class)))
        alloc[best_c] += step
        remaining -= step
        scores[best_c] *= 0.82  # Diminishing returns per extra block

    return alloc


def _build_indonesian_instruction_for_class(
    cls_name: str,
    target_count: int,
    *,
    needs_bakery_diversity: bool,
    confused_with: Optional[str],
    is_stale: bool,
) -> str:
    """Compose a natural, simple Bahasa Indonesia instruction sentence for factory workers."""
    phrase = INDONESIAN_CLASS_PHRASES.get(cls_name, cls_name)
    if needs_bakery_diversity and not is_stale:
        base = f"Tambahkan {target_count} {phrase} dari dua toko berbeda."
    elif is_stale and needs_bakery_diversity:
        base = f"Tambahkan {target_count} {phrase} dari batch baru dan dua toko berbeda."
    elif is_stale:
        base = f"Tambahkan {target_count} {phrase} dari batch baru."
    else:
        base = f"Tambahkan {target_count} {phrase} dari batch baru."

    if confused_with and confused_with in INDONESIAN_CLASS_PHRASES and confused_with != cls_name:
        other_phrase = INDONESIAN_CLASS_PHRASES[confused_with]
        base = base.rstrip(".") + f" (beda jelas dengan {other_phrase})."
    return base


def generate_active_learning_plan(
    eval_output: Mapping[str, Any],
    *,
    dataset_records: Optional[Sequence[Mapping[str, Any]]] = None,
    dataset_distribution: Optional[Mapping[str, Any]] = None,
    config: Optional[ActiveLearningConfig] = None,
) -> Dict[str, Any]:
    """Generate a balanced Bahasa Indonesia + English active learning plan from DEV_VAL metrics ONLY.

    Hard-rejects any LOCKED_FINAL_EVALUATION or untouched_final_holdout inputs.
    """
    cfg = config or ActiveLearningConfig()
    eval_report = _extract_single_eval_report(eval_output)

    if dataset_records is not None:
        dist = summarize_dataset_distribution(dataset_records)
    elif dataset_distribution is not None:
        dist = dict(dataset_distribution)
    else:
        dist = {
            "class_counts": {c: 0 for c in CANONICAL_6_CLASSES},
            "specimens_per_class": {c: 0 for c in CANONICAL_6_CLASSES},
            "bakeries_per_class": {c: [] for c in CANONICAL_6_CLASSES},
            "bakery_counts": {},
            "negative_counts": {n: 0 for n in KNOWN_NEGATIVE_LABELS},
            "operator_counts": {},
            "device_counts": {},
        }

    diagnostics = _extract_diagnostics_from_eval(eval_report, dist, cfg)
    bread_alloc = _allocate_balanced_bread_targets(diagnostics, dist, cfg)

    # Map top confusion partner per true class
    top_confusion_by_class: Dict[str, str] = {}
    for pair in diagnostics["highest_confusion_pairs"]:
        tc = pair["true_class"]
        if tc not in top_confusion_by_class:
            top_confusion_by_class[tc] = pair["predicted_class"]

    bakery_gap_classes = {g["class_name"] for g in diagnostics["missing_bakery_diversity"]}
    f1_by_class = {w["class_name"]: w["f1"] for w in diagnostics["weakest_bread_classes"]}

    # Sort bread classes by target count descending, then weakest F1 first
    ordered_bread = sorted(
        CANONICAL_6_CLASSES,
        key=lambda c: (-bread_alloc[c], f1_by_class.get(c, 1.0), c),
    )

    worker_tasks: List[Dict[str, Any]] = []
    for priority_idx, cls_name in enumerate(ordered_bread, start=1):
        cnt = int(bread_alloc[cls_name])
        is_stale = cls_name.endswith("|verified_stale")
        needs_bks = cls_name in bakery_gap_classes
        conf_partner = top_confusion_by_class.get(cls_name)
        id_instr = _build_indonesian_instruction_for_class(
            cls_name,
            cnt,
            needs_bakery_diversity=needs_bks,
            confused_with=conf_partner,
            is_stale=is_stale,
        )
        en_reason_parts = [f"F1={f1_by_class.get(cls_name, 0.0)*100:.1f}%"]
        if needs_bks:
            en_reason_parts.append("low bakery diversity (<2 bakeries)")
        if conf_partner:
            en_reason_parts.append(f"top confusion with {ENGLISH_CLASS_NAMES.get(conf_partner, conf_partner)}")
        worker_tasks.append(
            {
                "priority": priority_idx,
                "category": "bread",
                "target_class": cls_name,
                "target_samples": cnt,
                "instruction_id": id_instr,
                "instruction_en": (
                    f"Collect {cnt} samples of {ENGLISH_CLASS_NAMES.get(cls_name, cls_name)} "
                    f"({'from >=2 distinct bakeries' if needs_bks else 'from a fresh production batch'})."
                ),
                "rationale_en": "; ".join(en_reason_parts),
            }
        )

    # Non-bread negative control instructions (keep balanced negative coverage)
    neg_gaps = diagnostics["missing_negative_categories"]
    if neg_gaps:
        top_neg = neg_gaps[:3]
        neg_names_id = [INDONESIAN_NEGATIVE_PHRASES.get(g["negative_label"], g["negative_label"]) for g in top_neg]
        neg_names_en = [g["negative_label"] for g in top_neg]
        neg_total = max(cfg.total_negative_target_samples, sum(max(5, g["deficit"]) for g in top_neg))
        neg_total = min(neg_total, 30)
        joined_id = ", ".join(neg_names_id[:-1]) + f" dan {neg_names_id[-1]}" if len(neg_names_id) > 1 else neg_names_id[0]
        worker_tasks.append(
            {
                "priority": len(worker_tasks) + 1,
                "category": "negative_control",
                "target_class": ",".join(neg_names_en),
                "target_samples": neg_total,
                "instruction_id": (
                    f"Tambahkan {neg_total} sampel benda bukan roti ({joined_id}) "
                    f"agar sistem tidak salah mengira benda biasa sebagai roti."
                ),
                "instruction_en": (
                    f"Collect {neg_total} non-bread negative controls across {', '.join(neg_names_en)}."
                ),
                "rationale_en": "Missing or low-rejection negative categories on DEVELOPMENT_VALIDATION.",
            }
        )
    else:
        # Balanced maintenance quota for negatives
        worker_tasks.append(
            {
                "priority": len(worker_tasks) + 1,
                "category": "negative_control",
                "target_class": "negative|mixed",
                "target_samples": max(10, cfg.total_negative_target_samples // 2),
                "instruction_id": (
                    f"Tambahkan {max(10, cfg.total_negative_target_samples // 2)} sampel benda bukan roti "
                    f"(meja keras, spons, dan kain) untuk menjaga keseimbangan data."
                ),
                "instruction_en": "Maintain balanced non-bread negative control coverage (table, sponge, fabric).",
                "rationale_en": "Balanced minimum collection programme maintenance quota.",
            }
        )

    # Device / operator rotation guidance in Bahasa Indonesia if discrepancies found
    if diagnostics["device_operator_discrepancies"]:
        disc = diagnostics["device_operator_discrepancies"][0]
        worker_tasks.append(
            {
                "priority": len(worker_tasks) + 1,
                "category": "protocol_rotation",
                "target_class": "all_classes",
                "target_samples": 0,
                "instruction_id": (
                    "Gunakan sarung tangan dan operator secara bergantian di setiap sesi "
                    "serta campur jenis roti segar dan basi dalam satu sesi."
                ),
                "instruction_en": (
                    f"Rotate gloves and operators across classes ({disc['type']}, gap={disc['gap_pp']:.1f} pp)."
                ),
                "rationale_en": f"Observed {disc['type']} of {disc['gap_pp']:.1f} pp on DEVELOPMENT_VALIDATION.",
            }
        )

    # Trim to max instructions while guaranteeing all bread classes + negative task stay included
    worker_tasks = worker_tasks[: max(cfg.max_worker_instructions, len(CANONICAL_6_CLASSES) + 1)]

    # Balance audit
    total_bread = sum(bread_alloc.values())
    max_share = max(bread_alloc.values()) / max(1, total_bread)
    min_count = min(bread_alloc.values())
    balance_audit = {
        "total_bread_target_samples": total_bread,
        "per_class_targets": dict(bread_alloc),
        "min_class_target": min_count,
        "max_class_share": round(max_share, 4),
        "max_allowed_class_share": cfg.max_single_class_share,
        "balanced_programme_satisfied": (
            min_count >= cfg.min_per_bread_class and max_share <= cfg.max_single_class_share + 0.02
        ),
    }

    # Build English executive summary for YC
    top_conf_str = (
        f"{diagnostics['highest_confusion_pairs'][0]['true_class']} -> "
        f"{diagnostics['highest_confusion_pairs'][0]['predicted_class']} "
        f"({diagnostics['highest_confusion_pairs'][0]['count']} errors)"
        if diagnostics["highest_confusion_pairs"]
        else "None observed"
    )
    weakest_cls = diagnostics["weakest_bread_classes"][0] if diagnostics["weakest_bread_classes"] else None
    weakest_fr = diagnostics["weakest_freshness_distinctions"][0] if diagnostics["weakest_freshness_distinctions"] else None

    ep_acc = float((eval_report.get("episode_level") or {}).get("six_class_accuracy", {}).get("point", 0.0))
    sp_acc = float((eval_report.get("specimen_level") or {}).get("six_class_accuracy", {}).get("point", 0.0))

    english_summary_lines = [
        f"Source: DEVELOPMENT_VALIDATION ONLY (zero locked/blind holdout leakage). Model: {eval_report.get('model_id')}.",
        f"Current Dev-Val 6-class accuracy: episode={ep_acc*100:.1f}%, specimen={sp_acc*100:.1f}%.",
        f"Top confusion pair: {top_conf_str}.",
    ]
    if weakest_cls:
        english_summary_lines.append(
            f"Weakest bread class: {weakest_cls['class_name']} (F1={weakest_cls['f1']*100:.1f}%, recall={weakest_cls['recall']*100:.1f}%)."
        )
    if weakest_fr and weakest_fr["freshness_accuracy"] is not None:
        english_summary_lines.append(
            f"Weakest freshness distinction: {weakest_fr['product']} ({weakest_fr['freshness_accuracy']*100:.1f}% freshness accuracy)."
        )
    if diagnostics["missing_bakery_diversity"]:
        english_summary_lines.append(
            f"Bakery diversity gaps: {len(diagnostics['missing_bakery_diversity'])} classes have <{cfg.min_bakeries_per_class} bakeries."
        )
    if diagnostics["missing_negative_categories"]:
        english_summary_lines.append(
            f"Negative control gaps: {', '.join(g['negative_label'] for g in diagnostics['missing_negative_categories'][:4])}."
        )
    english_summary_lines.append(
        f"Balanced collection programme: {total_bread} bread samples (min {min_count}/class, max share {max_share*100:.1f}%) + negative controls."
    )

    bahasa_indonesia_instructions = [t["instruction_id"] for t in worker_tasks]

    return {
        "schema": ACTIVE_LEARNING_PLAN_SCHEMA,
        "generated_at_utc": _utc_now_iso(),
        "source_split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
        "holdout_leakage_checked": True,
        "source_model_id": str(eval_report.get("model_id") or ""),
        "source_eval_set_fingerprint": str(eval_report.get("eval_set_fingerprint") or ""),
        "language": "id-ID",
        "bahasa_indonesia_instructions": bahasa_indonesia_instructions,
        "worker_tasks": worker_tasks,
        "english_summary_for_yc": "\n".join(english_summary_lines),
        "diagnostics": diagnostics,
        "balance_audit": balance_audit,
    }


def format_active_learning_markdown(plan: Mapping[str, Any]) -> str:
    """Render the active learning plan as clean Markdown (Bahasa Indonesia worker sheet + YC English brief)."""
    lines: List[str] = [
        "# Rencana Pengumpulan Data Berikutnya (Bahasa Indonesia)",
        "",
        f"- **Tanggal (UTC):** `{plan.get('generated_at_utc', '')}`",
        f"- **Sumber Evaluasi:** `{plan.get('source_split_role', '')}` *(bebas dari data uji terkunci)*",
        "",
        "## Instruksi untuk Tim Pengumpulan Data",
        "",
    ]
    for idx, instr in enumerate(plan.get("bahasa_indonesia_instructions") or [], start=1):
        lines.append(f"{idx}. {instr}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Executive Summary for YC (English)",
            "",
        ]
    )
    for line in str(plan.get("english_summary_for_yc") or "").splitlines():
        lines.append(f"- {line}")

    ba = plan.get("balance_audit") or {}
    lines.extend(
        [
            "",
            "### Balanced Collection Targets",
            "",
            "| Class | Target Samples |",
            "| :--- | :---: |",
        ]
    )
    for cls_name, cnt in (ba.get("per_class_targets") or {}).items():
        lines.append(f"| `{cls_name}` | {cnt} |")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ACTIVE_LEARNING_PLAN_SCHEMA",
    "ActiveLearningConfig",
    "ActiveLearningLeakageError",
    "ENGLISH_CLASS_NAMES",
    "INDONESIAN_CLASS_PHRASES",
    "INDONESIAN_NEGATIVE_PHRASES",
    "INDONESIAN_PRODUCT_PHRASES",
    "format_active_learning_markdown",
    "generate_active_learning_plan",
    "summarize_dataset_distribution",
]
