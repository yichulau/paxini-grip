"""Weakness Exporter generating `weaknesses_latest.md`-ready Markdown for WS-C.

Analyzes standardised evaluation reports across all finger views (`4f`, `sim_2f_strongest`,
`sim_2f_index_middle`, `real_2f`) and surfaces:
  - Weakest joint 6-class categories (lowest recall & F1)
  - Weakest SKUs under known-SKU freshness & blind 3-SKU identity
  - Highest-frequency confusion pairs (`true -> predicted`)
  - Largest 4F -> 2F degradation gaps (strongest-2F AND fixed Index-Tip+Middle-Tip)
  - Calibration & high-confidence error hotspots (ECE, NLL, conf >= 0.80/0.90 errors)
  - OOD false-alarm hotspots by class
  - Weakest sessions / devices when metadata breakdown is available
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .metrics import (
    ALL_FINGER_VIEWS,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
)
from .splits import SPLIT_STATUS_PROVISIONAL


def _extract_top_confusions(
    cm: Mapping[str, Mapping[str, int]],
    *,
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for true_cls, row in cm.items():
        row_total = sum(int(v) for v in row.values())
        if row_total <= 0:
            continue
        for pred_cls, count in row.items():
            cnt = int(count)
            if pred_cls == true_cls or cnt <= 0:
                continue
            pairs.append(
                {
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "count": cnt,
                    "true_class_support": row_total,
                    "error_share_of_true_class": round(cnt / row_total, 4),
                }
            )
    pairs.sort(key=lambda x: (x["count"], x["error_share_of_true_class"]), reverse=True)
    return pairs[:top_k]


def _extract_weakest_classes(
    per_class: Mapping[str, Mapping[str, Any]],
    *,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cls_name, stats in per_class.items():
        sup = int(stats.get("support", 0))
        if sup <= 0:
            continue
        rows.append(
            {
                "class_name": cls_name,
                "recall": float(stats.get("recall", 0.0)),
                "precision": float(stats.get("precision", 0.0)),
                "f1": float(stats.get("f1", 0.0)),
                "support": sup,
            }
        )
    rows.sort(key=lambda x: (x["f1"], x["recall"], -x["support"]))
    return rows[:top_k]


def extract_weaknesses(eval_report: Mapping[str, Any], *, primary_view: str = FINGER_VIEW_4F) -> Dict[str, Any]:
    """Extract structured weakness summary from a standardised evaluation report."""
    views = eval_report.get("finger_views") or {}
    split_status = str(eval_report.get("split_status") or SPLIT_STATUS_PROVISIONAL)

    # Choose primary view (fallback to first available view if 4f absent)
    active_primary = primary_view
    if not (views.get(active_primary) or {}).get("available"):
        for v in ALL_FINGER_VIEWS:
            if (views.get(v) or {}).get("available"):
                active_primary = v
                break

    pv = views.get(active_primary) or {}
    joint = pv.get("joint_6class") or {}
    blind_sku = pv.get("blind_3sku") or {}
    known_fr = pv.get("known_sku_freshness") or {}
    ood = pv.get("ood") or {}

    weakest_joint = _extract_weakest_classes(joint.get("per_class") or {})
    top_confusions_joint = _extract_top_confusions(joint.get("confusion_matrix") or {})
    top_confusions_sku = _extract_top_confusions(blind_sku.get("confusion_matrix") or {}, top_k=5)

    # Per-SKU freshness ranking (weakest first)
    per_sku_fresh: List[Dict[str, Any]] = []
    for sku, st in (known_fr.get("per_sku") or {}).items():
        if int(st.get("n", 0)) > 0 and st.get("accuracy") is not None:
            per_sku_fresh.append(
                {
                    "sku": sku,
                    "n": int(st["n"]),
                    "accuracy": float(st["accuracy"]),
                    "macro_f1": float(st.get("macro_f1", 0.0)),
                    "ece": float(st.get("ece", 0.0)) if st.get("ece") is not None else None,
                }
            )
    per_sku_fresh.sort(key=lambda x: x["accuracy"])

    # 4F -> 2F degradation gaps
    v4 = views.get(FINGER_VIEW_4F) or {}
    finger_gaps: Dict[str, Any] = {}
    if v4.get("available"):
        acc4 = (v4.get("joint_6class") or {}).get("accuracy")
        f14 = (v4.get("joint_6class") or {}).get("macro_f1")
        for target_v in (FINGER_VIEW_SIM_2F_STRONGEST, FINGER_VIEW_SIM_2F_INDEX_MIDDLE, FINGER_VIEW_REAL_2F):
            tv = views.get(target_v) or {}
            if tv.get("available") and acc4 is not None:
                t_acc = (tv.get("joint_6class") or {}).get("accuracy")
                t_f1 = (tv.get("joint_6class") or {}).get("macro_f1")
                per_cls_drop: List[Dict[str, Any]] = []
                pc4 = (v4.get("joint_6class") or {}).get("per_class") or {}
                pct = (tv.get("joint_6class") or {}).get("per_class") or {}
                for c, s4 in pc4.items():
                    if c in pct and int(s4.get("support", 0)) > 0 and int(pct[c].get("support", 0)) > 0:
                        drop_f1 = float(pct[c]["f1"]) - float(s4["f1"])
                        per_cls_drop.append(
                            {"class_name": c, "f1_4f": float(s4["f1"]), "f1_2f": float(pct[c]["f1"]), "delta_f1": round(drop_f1, 4)}
                        )
                per_cls_drop.sort(key=lambda x: x["delta_f1"])
                finger_gaps[target_v] = {
                    "available": True,
                    "n": int(tv.get("n", 0)),
                    "delta_joint_acc": round(float(t_acc - acc4), 4) if t_acc is not None else None,
                    "delta_joint_macro_f1": round(float(t_f1 - f14), 4) if (t_f1 is not None and f14 is not None) else None,
                    "worst_class_drops": per_cls_drop[:3],
                }
            else:
                finger_gaps[target_v] = {
                    "available": False,
                    "n": 0,
                    "note": tv.get("note", "Unavailable"),
                }

    # OOD false alarm hotspots
    ood_hotspots = sorted(
        (
            {"class_name": c, "false_ood_alarm_rate": float(rate)}
            for c, rate in (ood.get("per_class_false_ood_alarm_rate") or {}).items()
            if float(rate) > 0.0
        ),
        key=lambda x: x["false_ood_alarm_rate"],
        reverse=True,
    )

    # Weakest sessions & devices
    weak_sessions = sorted(
        (
            {"session_id": sid, "n": int(d["n"]), "joint_6class_acc": float(d["joint_6class_acc"])}
            for sid, d in (pv.get("by_session") or {}).items()
            if int(d.get("n", 0)) >= 5
        ),
        key=lambda x: x["joint_6class_acc"],
    )[:5]

    weak_devices = sorted(
        (
            {"device_id": did, "n": int(d["n"]), "joint_6class_acc": float(d["joint_6class_acc"])}
            for did, d in (pv.get("by_device") or {}).items()
            if int(d.get("n", 0)) >= 5
        ),
        key=lambda x: x["joint_6class_acc"],
    )[:5]

    return {
        "split_status": split_status,
        "split_manifest_id": str(eval_report.get("split_manifest_id") or ""),
        "split_name": str(eval_report.get("split_name") or ""),
        "primary_view": active_primary,
        "weakest_joint_classes": weakest_joint,
        "weakest_known_sku_freshness": per_sku_fresh,
        "top_joint_confusions": top_confusions_joint,
        "top_sku_confusions": top_confusions_sku,
        "finger_degradation_gaps": finger_gaps,
        "calibration_hotspots": {
            "ece": joint.get("ece"),
            "nll": joint.get("nll"),
            "brier_score": joint.get("brier_score"),
            "high_confidence_error": joint.get("high_confidence_error") or {},
        },
        "ood_false_alarm_hotspots": ood_hotspots,
        "weakest_sessions": weak_sessions,
        "weakest_devices": weak_devices,
    }


def render_weaknesses_markdown(
    eval_report: Mapping[str, Any],
    *,
    model_label: str = "Gen 5 Baseline (bakery_tacnet_v2.npz)",
    primary_view: str = FINGER_VIEW_4F,
    extra_notes: Optional[List[str]] = None,
) -> str:
    """Render a WS-C `weaknesses_latest.md`-ready Markdown summary."""
    w = extract_weaknesses(eval_report, primary_view=primary_view)
    status = w["split_status"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _pct(v: Optional[float]) -> str:
        return f"{v * 100:.1f}%" if v is not None else "—"

    def _pp(v: Optional[float]) -> str:
        return f"{v * 100:+.1f} pp" if v is not None else "—"

    lines: List[str] = [
        f"# Weaknesses Summary — {model_label} ({status})",
        "",
        f"> **Split Status:** `{status}` | **Split Manifest:** `{w['split_manifest_id']}` (`{w['split_name']}`) | **Primary View:** `{w['primary_view']}` | **Generated:** `{now}`",
        "",
    ]
    if status == SPLIT_STATUS_PROVISIONAL:
        lines.extend(
            [
                "> **PROVISIONAL NOTICE:** All metrics below are computed on PROVISIONAL grouped splits pending WS-B's final corrected splits and frozen final holdout.",
                "",
            ]
        )
    if extra_notes:
        for note in extra_notes:
            lines.append(f"> **Note:** {note}")
        lines.append("")

    # 1. Weakest joint classes
    lines.extend(
        [
            "## 1. Weakest Joint 6-Class Categories (Ranked by F1 / Recall)",
            "",
            "| Rank | Class (`sku|freshness`) | F1 | Recall | Precision | Support |",
            "| :---: | :--- | :---: | :---: | :---: | ---: |",
        ]
    )
    for idx, row in enumerate(w["weakest_joint_classes"], start=1):
        lines.append(
            f"| {idx} | `{row['class_name']}` | {_pct(row['f1'])} | {_pct(row['recall'])} | "
            f"{_pct(row['precision'])} | {row['support']} |"
        )
    if not w["weakest_joint_classes"]:
        lines.append("| — | _No class metrics available_ | — | — | — | 0 |")

    # 2. Weakest known-SKU freshness
    lines.extend(
        [
            "",
            "## 2. Weakest Known-SKU Freshness Conditions",
            "",
            "| SKU | Freshness Acc | Macro-F1 | ECE | Support |",
            "| :--- | :---: | :---: | :---: | ---: |",
        ]
    )
    for row in w["weakest_known_sku_freshness"]:
        ece_s = f"{row['ece']:.4f}" if row.get("ece") is not None else "—"
        lines.append(
            f"| `{row['sku']}` | {_pct(row['accuracy'])} | {_pct(row['macro_f1'])} | {ece_s} | {row['n']} |"
        )

    # 3. Top confusion pairs
    lines.extend(
        [
            "",
            "## 3. Top Confusion Pairs (Joint 6-Class)",
            "",
            "| True Class | Predicted As | Errors | Share of True Class |",
            "| :--- | :--- | ---: | :---: |",
        ]
    )
    for row in w["top_joint_confusions"]:
        lines.append(
            f"| `{row['true_class']}` | `{row['predicted_class']}` | {row['count']} / {row['true_class_support']} | {_pct(row['error_share_of_true_class'])} |"
        )
    if not w["top_joint_confusions"]:
        lines.append("| _Zero confusions recorded_ | — | 0 | 0.0% |")

    # 4. 4F -> 2F degradation gaps
    lines.extend(
        [
            "",
            "## 4. 4-Finger → 2-Finger Degradation Gaps",
            "",
            "| 2-Finger Condition | N | Δ Joint Acc vs 4F | Δ Macro-F1 vs 4F | Worst Per-Class F1 Drop |",
            "| :--- | ---: | :---: | :---: | :--- |",
        ]
    )
    for vname, info in w["finger_degradation_gaps"].items():
        if not info.get("available"):
            lines.append(f"| `{vname}` | 0 | — | — | _{info.get('note', 'Unavailable')}_ |")
            continue
        worst_list = info.get("worst_class_drops") or []
        worst_txt = (
            f"`{worst_list[0]['class_name']}` ({_pp(worst_list[0]['delta_f1'])})"
            if worst_list
            else "—"
        )
        lines.append(
            f"| `{vname}` | {info['n']} | {_pp(info.get('delta_joint_acc'))} | "
            f"{_pp(info.get('delta_joint_macro_f1'))} | {worst_txt} |"
        )

    # 5. Calibration & High-Confidence Errors
    cal = w["calibration_hotspots"]
    hc80 = (cal.get("high_confidence_error") or {}).get("conf_ge_80") or {}
    hc90 = (cal.get("high_confidence_error") or {}).get("conf_ge_90") or {}
    lines.extend(
        [
            "",
            "## 5. Calibration, High-Confidence Errors & OOD False Alarms",
            "",
            f"- **Joint 6-Class ECE:** `{cal.get('ece')}` | **NLL:** `{cal.get('nll')}` | **Brier:** `{cal.get('brier_score')}`",
            f"- **High-Confidence Errors (conf ≥ 80%):** `{hc80.get('n_high_conf_errors', 0)}/{hc80.get('n_high_conf', 0)}` "
            f"({_pct(hc80.get('error_rate_given_high_conf'))} conditional; {_pct(hc80.get('fraction_of_all_episodes'))} of all episodes)",
            f"- **High-Confidence Errors (conf ≥ 90%):** `{hc90.get('n_high_conf_errors', 0)}/{hc90.get('n_high_conf', 0)}` "
            f"({_pct(hc90.get('error_rate_given_high_conf'))} conditional; {_pct(hc90.get('fraction_of_all_episodes'))} of all episodes)",
        ]
    )
    if w["ood_false_alarm_hotspots"]:
        top_ood = ", ".join(
            f"`{x['class_name']}` ({_pct(x['false_ood_alarm_rate'])})"
            for x in w["ood_false_alarm_hotspots"][:4]
        )
        lines.append(f"- **OOD False Alarm Hotspots (In-Distribution):** {top_ood}")
    else:
        lines.append("- **OOD False Alarm Hotspots (In-Distribution):** None (0.0% across classes).")

    # 6. Weakest sessions/devices
    if w["weakest_sessions"] or w["weakest_devices"]:
        lines.extend(["", "## 6. Weakest Sessions / Devices (n ≥ 5)", ""])
        for s in w["weakest_sessions"]:
            lines.append(f"- Session `{s['session_id']}`: {_pct(s['joint_6class_acc'])} joint acc (n={s['n']})")
        for d in w["weakest_devices"]:
            lines.append(f"- Device `{d['device_id']}`: {_pct(d['joint_6class_acc'])} joint acc (n={d['n']})")

    # 7. Actionable WS-C Collection Priorities
    lines.extend(["", "## 7. Recommended Next-Wave Collection Priorities (For WS-C)", ""])
    if w["weakest_joint_classes"]:
        top2_weak = ", ".join(f"`{r['class_name']}`" for r in w["weakest_joint_classes"][:2])
        lines.append(f"1. **Targeted class reinforcement:** Prioritize fresh physical specimens for {top2_weak}.")
    if w["top_joint_confusions"]:
        c0 = w["top_joint_confusions"][0]
        lines.append(
            f"2. **Disambiguate top confusion pair:** Collect paired pinches separating `{c0['true_class']}` vs `{c0['predicted_class']}` across multiple operators and grip forces."
        )
    if not (w["finger_degradation_gaps"].get(FINGER_VIEW_REAL_2F) or {}).get("available"):
        lines.append(
            "3. **Collect real 2-finger observations:** Zero native 2-finger episodes currently exist in the 6-class bakery dataset; real 2F validation data is required to validate simulated 2F performance."
        )
    else:
        lines.append(
            "3. **Monitor 2-finger transfer:** Compare real 2-finger glove recall against simulated Index-Tip+Middle-Tip and strongest-2F."
        )

    return "\n".join(lines) + "\n"


def export_weaknesses_markdown(
    eval_report: Mapping[str, Any],
    output_path: Path,
    *,
    model_label: str = "Gen 5 Baseline (bakery_tacnet_v2.npz)",
    primary_view: str = FINGER_VIEW_4F,
    extra_notes: Optional[List[str]] = None,
) -> Path:
    """Write `weaknesses_latest.md`-ready Markdown to `output_path` atomically."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    md = render_weaknesses_markdown(
        eval_report,
        model_label=model_label,
        primary_view=primary_view,
        extra_notes=extra_notes,
    )
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(p)
    return p
