"""WS-D4 Mechanical Feature Discriminability Study & Cross-Operator/Device Generalisation.

Analyses:
  1. **Physical Feature Family Taxonomy** across all 40 deterministic tactile physics +
     spatial dome features (plus contact magnitude proxies):
       - Stiffness & Loading Compliance (`early_compliance`, `peak_compliance`, Yuan 5-stage, `peak_kpa_per_n`, `fz_slope_norm`)
       - Crust Micro-Fracture / Crackle (`crackle_drops_mean/max`, `crackle_fft_bandpower_15_45hz`, `spatial_crackle_map_*`)
       - Viscoelastic Hysteresis & Stress Relaxation (`hysteresis_pct`, `springback_pct`, `relax_pct`, `spatial_hysteresis_l1`)
       - Contact Area & Spatial Dome Topology (`active_taxel_frac_peak`, `taxel_cv_mean`, `spatial_roughness_mean`, `spatial_entropy`, `top5/15`, `active_frac_*`, `contact_area_peak_mm2`)
       - Tangential Shear & Friction (`shear_ratio_mu_*`, `shear_sign_reversal_rate`, `spatial_shear_map_mean`)
       - Multi-Finger & Temporal Dynamics (`active_finger_count`, `finger_*_cv`, `cross_finger_disagree`, `finger_force_dominance`, `rise_time_s`, `duration_s`, `rise_to_dur_ratio`)
  2. **Discriminative Power Ranking**:
       - Held-out Permutation Importance (macro-F1 drop on test split) for Joint 6-class,
         Blind 3-SKU, Blind Freshness, and per-SKU Freshness (`croissant`, `soft_bun`, `white_sandwich_bread`).
       - Univariate statistical separation (ANOVA F-score for multiclass; Cohen's d & AUROC
         for Fresh vs Stale overall and per-SKU).
       - 4F -> sim-2F (Index+Middle) Feature Stability (paired Pearson r & median relative drift).
  3. **Feature-Family Ablation**:
       - Single-family-only accuracy & Leave-one-family-out accuracy on 4F and sim-2F Index+Middle.
  4. **Cross-Operator / Cross-Device / Cross-Session Generalisation**:
       - Full metadata audit across `device_id`, `operator_id`, `session_id`, `collection_date`,
         and `finger_names` configurations.
       - Leave-One-Device-Out (LODO) and Leave-One-Session-Out (LOSO) cross-group evaluation
         for classical baselines + per-device/per-session breakdown of frozen Gen 5.
       - Standardized cross-device physical feature shift audit (explaining glove/operator gaps).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance

from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES

from .classical import (
    FEATURE_SET_PHYS_40,
    MODEL_FAMILY_HGBDT,
    MODEL_FAMILY_LOGREG,
    MODEL_FAMILY_RF,
    PHYS_40_FEATURE_NAMES,
    ClassicalTactileModel,
    EpisodeTensorCache,
    build_sklearn_estimator,
    extract_mechanical_feature_vector,
    feature_names_for_set,
)
from .fingerprint import EpisodeRecord
from .metrics import (
    DEFAULT_SKUS,
    FINGER_VIEW_4F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    compute_classification_metrics,
)
from .splits import SPLIT_STATUS_PROVISIONAL

FEATURE_STUDY_SCHEMA = "paxini_ws_d4_feature_study_v1"

# Map every one of the 40 canonical physics+spatial features to an interpretable physical family
PHYSICAL_FEATURE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "stiffness_compliance": (
        "early_compliance_mm2_per_n",
        "peak_compliance_mm2_per_n",
        "yuan_comp_ratio_20",
        "yuan_comp_ratio_40",
        "yuan_comp_ratio_60",
        "yuan_comp_ratio_80",
        "yuan_comp_ratio_100",
        "peak_kpa_per_n",
        "fz_slope_norm",
    ),
    "crust_crackle": (
        "crackle_drops_mean",
        "crackle_drops_max",
        "crackle_fft_bandpower_15_45hz",
        "spatial_crackle_map_mean",
        "spatial_crackle_map_max",
    ),
    "hysteresis_relaxation": (
        "hysteresis_pct",
        "springback_pct",
        "relax_pct",
        "spatial_hysteresis_l1",
    ),
    "contact_area_spatial_dome": (
        "active_taxel_frac_peak",
        "taxel_cv_mean",
        "spatial_roughness_mean",
        "spatial_pressure_entropy",
        "spatial_top5_taxel_share",
        "spatial_top15_taxel_share",
        "spatial_active_frac_peak",
        "spatial_active_frac_load",
        "spatial_active_frac_release",
    ),
    "tangential_shear_friction": (
        "shear_ratio_mu_mean",
        "shear_ratio_mu_max",
        "shear_ratio_mu_std",
        "shear_sign_reversal_rate",
        "spatial_shear_map_mean",
    ),
    "multifinger_temporal_dynamics": (
        "rise_time_s",
        "duration_s",
        "rise_to_dur_ratio",
        "active_finger_count",
        "finger_compliance_cv",
        "finger_force_cv",
        "spatial_cross_finger_disagree",
        "spatial_finger_force_dominance",
    ),
}

FEATURE_TO_FAMILY: Dict[str, str] = {
    fname: fam for fam, cols in PHYSICAL_FEATURE_FAMILIES.items() for fname in cols
}


def _anova_f_stat(x: np.ndarray, y: Sequence[str]) -> float:
    vals = np.asarray(x, dtype=np.float64)
    labels = np.asarray(y)
    uniq = np.unique(labels)
    if len(uniq) < 2 or vals.size < len(uniq) + 2:
        return 0.0
    grand_mean = float(np.mean(vals))
    ss_between = 0.0
    ss_within = 0.0
    for u in uniq:
        g = vals[labels == u]
        if g.size == 0:
            continue
        gm = float(np.mean(g))
        ss_between += g.size * (gm - grand_mean) ** 2
        ss_within += float(np.sum((g - gm) ** 2))
    df_b = len(uniq) - 1
    df_w = vals.size - len(uniq)
    if df_w <= 0 or ss_within <= 1e-12:
        return 0.0
    return float((ss_between / df_b) / (ss_within / df_w))


def _binary_cohens_d_and_auroc(x: np.ndarray, is_pos: np.ndarray) -> Tuple[float, float]:
    vals = np.asarray(x, dtype=np.float64)
    pos = vals[is_pos]
    neg = vals[~is_pos]
    if pos.size < 2 or neg.size < 2:
        return 0.0, 0.5
    m1, m0 = float(np.mean(pos)), float(np.mean(neg))
    v1, v0 = float(np.var(pos, ddof=1)), float(np.var(neg, ddof=1))
    pooled = math.sqrt(max(((pos.size - 1) * v1 + (neg.size - 1) * v0) / max(pos.size + neg.size - 2, 1), 1e-12))
    d = (m1 - m0) / pooled

    # Rank-based AUROC (direction-agnostic >= 0.5)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, vals.size + 1, dtype=np.float64)
    sum_pos = float(np.sum(ranks[is_pos]))
    u = sum_pos - pos.size * (pos.size + 1) / 2.0
    auc = u / max(pos.size * neg.size, 1)
    return float(d), float(max(auc, 1.0 - auc))


def compute_4f_to_2f_feature_stability(
    episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    *,
    feature_set: str = FEATURE_SET_PHYS_40,
) -> Dict[str, Dict[str, Any]]:
    """Measure paired correlation & relative shift of every physical feature under 4F -> sim-2F (Idx+Mid)."""
    fnames = feature_names_for_set(feature_set)
    rows_4f: List[np.ndarray] = []
    rows_2f: List[np.ndarray] = []
    for ep in episodes:
        t4 = cache.get(ep, FINGER_VIEW_4F)
        t2 = cache.get(ep, FINGER_VIEW_SIM_2F_INDEX_MIDDLE)
        if t4 is None or t2 is None:
            continue
        rows_4f.append(extract_mechanical_feature_vector(t4, feature_set=feature_set))
        rows_2f.append(extract_mechanical_feature_vector(t2, feature_set=feature_set))

    if len(rows_4f) < 5:
        return {}

    M4 = np.stack(rows_4f, axis=0).astype(np.float64)
    M2 = np.stack(rows_2f, axis=0).astype(np.float64)
    out: Dict[str, Dict[str, Any]] = {}
    for j, fname in enumerate(fnames):
        a, b = M4[:, j], M2[:, j]
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa > 1e-10 and sb > 1e-10:
            r = float(np.corrcoef(a, b)[0, 1])
        else:
            r = 1.0 if float(np.max(np.abs(a - b))) < 1e-8 else 0.0
        mad = float(np.mean(np.abs(b - a)))
        std_shift = float((np.mean(b) - np.mean(a)) / max(sa, 1e-6))
        out[fname] = {
            "family": FEATURE_TO_FAMILY.get(fname, "other"),
            "n_paired": int(len(rows_4f)),
            "pearson_r_4f_vs_2f": round(r, 4),
            "standardized_mean_shift_2f_minus_4f": round(std_shift, 4),
            "mean_abs_diff": round(mad, 5),
        }
    return out


def compute_mechanical_feature_rankings(
    *,
    train_episodes: Sequence[EpisodeRecord],
    test_episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    view: str = FINGER_VIEW_4F,
    seed: int = 42,
    n_repeats: int = 10,
) -> Dict[str, Any]:
    """Rank all 40 mechanical features by permutation importance & univariate physical effect sizes."""
    fnames = list(PHYS_40_FEATURE_NAMES)
    X_tr, y_tr, ep_tr, _ = cache.build_matrix(train_episodes, (view,), feature_set=FEATURE_SET_PHYS_40)
    X_te, y_te, ep_te, _ = cache.build_matrix(test_episodes, (view,), feature_set=FEATURE_SET_PHYS_40)
    if len(y_tr) < 10 or len(y_te) < 5:
        return {"available": False, "reason": "Insufficient episodes for feature study."}

    def _fit_and_perm(X_train_sub: np.ndarray, y_train_sub: List[str], X_test_sub: np.ndarray, y_test_sub: List[str]) -> Dict[str, Any]:
        est, _ = build_sklearn_estimator(MODEL_FAMILY_HGBDT, seed=seed)
        est.fit(X_train_sub, y_train_sub)
        preds = est.predict(X_test_sub)
        base_f1 = float(f1_score(y_test_sub, preds, average="macro", zero_division=0))
        pi = permutation_importance(
            est,
            X_test_sub,
            y_test_sub,
            scoring="f1_macro",
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=1,
        )
        rows = []
        for idx, fn in enumerate(fnames):
            rows.append(
                {
                    "feature": fn,
                    "family": FEATURE_TO_FAMILY.get(fn, "other"),
                    "perm_f1_drop_mean": round(float(pi.importances_mean[idx]), 5),
                    "perm_f1_drop_std": round(float(pi.importances_std[idx]), 5),
                }
            )
        rows.sort(key=lambda r: r["perm_f1_drop_mean"], reverse=True)
        return {"base_macro_f1": round(base_f1, 4), "n_test": len(y_test_sub), "ranked_features": rows}

    # 1. Joint 6-class
    joint_perm = _fit_and_perm(X_tr, y_tr, X_te, y_te)

    # 2. Blind 3-SKU
    sku_tr = [ep.product_identity for ep in ep_tr]
    sku_te = [ep.product_identity for ep in ep_te]
    sku_perm = _fit_and_perm(X_tr, sku_tr, X_te, sku_te)

    # 3. Blind Freshness
    fr_tr = [ep.freshness for ep in ep_tr]
    fr_te = [ep.freshness for ep in ep_te]
    fr_perm = _fit_and_perm(X_tr, fr_tr, X_te, fr_te)

    # 4. Per-SKU Freshness
    per_sku_perm: Dict[str, Any] = {}
    for sku in DEFAULT_SKUS:
        tr_idx = [i for i, e in enumerate(ep_tr) if e.product_identity == sku]
        te_idx = [i for i, e in enumerate(ep_te) if e.product_identity == sku]
        if len(tr_idx) >= 20 and len(te_idx) >= 10:
            per_sku_perm[sku] = _fit_and_perm(
                X_tr[tr_idx],
                [ep_tr[i].freshness for i in tr_idx],
                X_te[te_idx],
                [ep_te[i].freshness for i in te_idx],
            )

    # 5. Univariate statistics on all available (train + test) episodes for clear physical interpretability
    all_X = np.concatenate([X_tr, X_te], axis=0)
    all_eps = list(ep_tr) + list(ep_te)
    all_joint = [e.joint_label for e in all_eps]
    all_sku = [e.product_identity for e in all_eps]
    all_is_stale = np.array([e.freshness == "verified_stale" for e in all_eps], dtype=bool)

    univariate: List[Dict[str, Any]] = []
    for idx, fn in enumerate(fnames):
        col = all_X[:, idx]
        f_joint = _anova_f_stat(col, all_joint)
        f_sku = _anova_f_stat(col, all_sku)
        d_fresh, auc_fresh = _binary_cohens_d_and_auroc(col, all_is_stale)

        per_sku_d: Dict[str, Dict[str, float]] = {}
        for sku in DEFAULT_SKUS:
            mask = np.array([e.product_identity == sku for e in all_eps], dtype=bool)
            if int(mask.sum()) >= 10:
                ds, aucs = _binary_cohens_d_and_auroc(col[mask], all_is_stale[mask])
                per_sku_d[sku] = {"cohens_d_stale_vs_fresh": round(ds, 4), "auroc": round(aucs, 4)}

        univariate.append(
            {
                "feature": fn,
                "family": FEATURE_TO_FAMILY.get(fn, "other"),
                "anova_f_joint_6class": round(f_joint, 2),
                "anova_f_blind_3sku": round(f_sku, 2),
                "cohens_d_stale_vs_fresh": round(d_fresh, 4),
                "auroc_blind_freshness": round(auc_fresh, 4),
                "per_sku_freshness": per_sku_d,
            }
        )

    # 6. Feature-family ablation on 4F and sim-2F (Index+Middle)
    name_to_idx = {fn: i for i, fn in enumerate(fnames)}
    family_ablation: Dict[str, Any] = {}
    for eval_view in (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE):
        Xtr_v, ytr_v, _, _ = cache.build_matrix(train_episodes, (eval_view,), feature_set=FEATURE_SET_PHYS_40)
        Xte_v, yte_v, _, _ = cache.build_matrix(test_episodes, (eval_view,), feature_set=FEATURE_SET_PHYS_40)
        if len(ytr_v) < 20 or len(yte_v) < 10:
            continue
        est_full, _ = build_sklearn_estimator(MODEL_FAMILY_HGBDT, seed=seed)
        est_full.fit(Xtr_v, ytr_v)
        p_full = est_full.predict(Xte_v)
        full_acc = float(np.mean(p_full == np.asarray(yte_v)))
        full_f1 = float(f1_score(yte_v, p_full, average="macro", zero_division=0))

        fam_rows: Dict[str, Any] = {}
        for fam, cols in PHYSICAL_FEATURE_FAMILIES.items():
            keep_idx = [name_to_idx[c] for c in cols if c in name_to_idx]
            drop_idx = [i for i in range(len(fnames)) if i not in set(keep_idx)]

            est_only, _ = build_sklearn_estimator(MODEL_FAMILY_HGBDT, seed=seed)
            est_only.fit(Xtr_v[:, keep_idx], ytr_v)
            p_only = est_only.predict(Xte_v[:, keep_idx])
            only_acc = float(np.mean(p_only == np.asarray(yte_v)))
            only_f1 = float(f1_score(yte_v, p_only, average="macro", zero_division=0))

            est_drop, _ = build_sklearn_estimator(MODEL_FAMILY_HGBDT, seed=seed)
            est_drop.fit(Xtr_v[:, drop_idx], ytr_v)
            p_drop = est_drop.predict(Xte_v[:, drop_idx])
            drop_acc = float(np.mean(p_drop == np.asarray(yte_v)))
            drop_f1 = float(f1_score(yte_v, p_drop, average="macro", zero_division=0))

            fam_rows[fam] = {
                "n_features": len(keep_idx),
                "only_family_acc": round(only_acc, 4),
                "only_family_macro_f1": round(only_f1, 4),
                "drop_family_acc": round(drop_acc, 4),
                "drop_family_macro_f1": round(drop_f1, 4),
                "delta_acc_when_dropped": round(drop_acc - full_acc, 4),
                "delta_f1_when_dropped": round(drop_f1 - full_f1, 4),
            }
        family_ablation[eval_view] = {
            "full_40_acc": round(full_acc, 4),
            "full_40_macro_f1": round(full_f1, 4),
            "families": fam_rows,
        }

    # Aggregate permutation importance by family
    fam_perm_sums: Dict[str, float] = defaultdict(float)
    for r in joint_perm["ranked_features"]:
        fam_perm_sums[r["family"]] += max(0.0, float(r["perm_f1_drop_mean"]))

    return {
        "available": True,
        "view": view,
        "joint_6class_permutation": joint_perm,
        "blind_3sku_permutation": sku_perm,
        "blind_freshness_permutation": fr_perm,
        "per_sku_freshness_permutation": per_sku_perm,
        "family_permutation_importance_sum": {
            k: round(v, 5) for k, v in sorted(fam_perm_sums.items(), key=lambda kv: kv[1], reverse=True)
        },
        "univariate_stats": univariate,
        "family_ablation": family_ablation,
        "stability_4f_to_2f_index_middle": compute_4f_to_2f_feature_stability(
            list(train_episodes) + list(test_episodes), cache, feature_set=FEATURE_SET_PHYS_40
        ),
    }


# ---------------------------------------------------------------------------
# Cross-Device / Cross-Operator / Cross-Session Generalisation
# ---------------------------------------------------------------------------


def audit_group_metadata(episodes: Sequence[EpisodeRecord]) -> Dict[str, Any]:
    """Summarize episode counts, class coverage, and finger configs per device/operator/session/date."""
    out: Dict[str, Any] = {}
    for field in ("device_id", "operator_id", "session_id", "collection_date"):
        by_g: Dict[str, List[EpisodeRecord]] = defaultdict(list)
        for ep in episodes:
            val = str(getattr(ep, field, "") or "").strip() or "<missing>"
            by_g[val].append(ep)
        summary: Dict[str, Any] = {}
        for g in sorted(by_g):
            eps = by_g[g]
            summary[g] = {
                "n_episodes": len(eps),
                "unique_specimens": len({e.physical_specimen_id for e in eps if e.physical_specimen_id}),
                "n_classes": len({e.joint_label for e in eps}),
                "class_counts": dict(sorted(Counter(e.joint_label for e in eps).items())),
                "finger_configs": dict(sorted(Counter("+".join(e.finger_names) for e in eps).items())),
                "dates": sorted({e.collection_date for e in eps if e.collection_date}),
            }
        out[field] = summary
    return out


def compute_cross_device_feature_shift(
    episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    *,
    group_field: str = "device_id",
    view: str = FINGER_VIEW_4F,
) -> Dict[str, Any]:
    """Compute standardized per-group feature means to expose sensor/operator distribution shifts."""
    X, _, eps_m, _ = cache.build_matrix(episodes, (view,), feature_set=FEATURE_SET_PHYS_40)
    if len(eps_m) < 10:
        return {}
    global_mean = X.mean(axis=0)
    global_std = np.maximum(X.std(axis=0), 1e-6)
    Z = (X - global_mean) / global_std

    groups: Dict[str, List[int]] = defaultdict(list)
    for i, ep in enumerate(eps_m):
        gv = str(getattr(ep, group_field, "") or "").strip()
        if gv:
            groups[gv].append(i)

    if len(groups) < 2:
        return {"feasible": False, "group_field": group_field}

    # Compute max pairwise z-mean gap across groups for each feature
    group_z_means = {g: Z[idxs].mean(axis=0) for g, idxs in sorted(groups.items()) if len(idxs) >= 5}
    g_names = sorted(group_z_means.keys())
    if len(g_names) < 2:
        return {"feasible": False, "group_field": group_field}

    shifts: List[Dict[str, Any]] = []
    for fi, fn in enumerate(PHYS_40_FEATURE_NAMES):
        vals = [float(group_z_means[g][fi]) for g in g_names]
        max_gap = float(max(vals) - min(vals))
        shifts.append(
            {
                "feature": fn,
                "family": FEATURE_TO_FAMILY.get(fn, "other"),
                "max_cross_group_z_gap": round(max_gap, 4),
                "group_z_means": {g: round(float(group_z_means[g][fi]), 4) for g in g_names},
            }
        )
    shifts.sort(key=lambda r: r["max_cross_group_z_gap"], reverse=True)
    return {
        "feasible": True,
        "group_field": group_field,
        "view": view,
        "groups_analyzed": {g: len(groups[g]) for g in g_names},
        "top_shifted_features": shifts[:15],
        "all_feature_shifts": shifts,
    }


def run_leave_one_group_out_study(
    episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    *,
    group_field: str = "device_id",
    model_families: Sequence[str] = (MODEL_FAMILY_HGBDT, MODEL_FAMILY_RF, MODEL_FAMILY_LOGREG),
    gen5_model: Optional[Any] = None,
    views: Sequence[str] = (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Leave-One-Group-Out (LODO / LOSO) evaluation across devices or sessions."""
    by_group: Dict[str, List[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        gv = str(getattr(ep, group_field, "") or "").strip()
        if gv:
            by_group[gv].append(ep)

    if len(by_group) < 2:
        return {
            "feasible": False,
            "group_field": group_field,
            "reason": f"Fewer than 2 distinct {group_field} values.",
        }

    results_by_view: Dict[str, Any] = {}
    for view in views:
        per_model_group_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        pooled_true: Dict[str, List[str]] = defaultdict(list)
        pooled_probs: Dict[str, List[Dict[str, float]]] = defaultdict(list)

        for held_group in sorted(by_group.keys()):
            test_eps = by_group[held_group]
            # Strictly exclude any specimen appearing in held_group from training
            held_specs = {e.physical_specimen_id for e in test_eps if e.physical_specimen_id}
            train_eps = [
                e for g, gl in by_group.items() if g != held_group for e in gl
                if e.physical_specimen_id not in held_specs
            ]

            X_tr, y_tr, _, _ = cache.build_matrix(train_eps, (view,), feature_set=FEATURE_SET_PHYS_40)
            X_te, y_te, ep_te, _ = cache.build_matrix(test_eps, (view,), feature_set=FEATURE_SET_PHYS_40)
            if len(y_te) == 0 or len(set(y_tr)) < 2:
                continue

            te_classes = sorted(set(y_te))
            tr_classes = sorted(set(y_tr))
            # Check if every held-out class exists in training (important when some devices only collected a subset of classes!)
            unseen_classes = sorted(set(te_classes) - set(tr_classes))

            for mfam in model_families:
                est, hp = build_sklearn_estimator(mfam, seed=seed)
                mdl = ClassicalTactileModel(
                    estimator=est,
                    model_family=mfam,
                    feature_set=FEATURE_SET_PHYS_40,
                    hyperparameters=hp,
                )
                mdl.fit(X_tr, y_tr)
                P_te = mdl.predict_proba_matrix(X_te)
                prob_dicts = [
                    {c: float(P_te[i, ci]) for ci, c in enumerate(mdl.class_names)}
                    for i in range(len(y_te))
                ]
                cm_res = compute_classification_metrics(y_te, prob_dicts, DEFAULT_BAKERY_JOINT_CLASSES)
                # Also compute blind freshness on held group
                fr_true = [e.freshness for e in ep_te]
                fr_probs = [
                    {
                        "verified_fresh": sum(p for k, p in pm.items() if k.endswith("|verified_fresh")),
                        "verified_stale": sum(p for k, p in pm.items() if k.endswith("|verified_stale")),
                    }
                    for pm in prob_dicts
                ]
                fr_res = compute_classification_metrics(
                    fr_true, fr_probs, ("verified_fresh", "verified_stale")
                )
                # Known-SKU freshness
                cond_fr = []
                for e, pm in zip(ep_te, prob_dicts):
                    pf = pm.get(f"{e.product_identity}|verified_fresh", 0.0)
                    ps = pm.get(f"{e.product_identity}|verified_stale", 0.0)
                    tot = pf + ps
                    cond_fr.append(
                        {"verified_fresh": pf / tot, "verified_stale": ps / tot}
                        if tot > 1e-12
                        else {"verified_fresh": 0.5, "verified_stale": 0.5}
                    )
                kfr_res = compute_classification_metrics(
                    fr_true, cond_fr, ("verified_fresh", "verified_stale")
                )

                per_model_group_rows[mfam].append(
                    {
                        "held_out_group": held_group,
                        "n_test": len(y_te),
                        "n_train": len(y_tr),
                        "n_classes_in_group": len(te_classes),
                        "unseen_classes_in_train": unseen_classes,
                        "joint_6class_acc": cm_res["accuracy"],
                        "joint_6class_macro_f1": cm_res["macro_f1"],
                        "blind_freshness_acc": fr_res["accuracy"],
                        "known_sku_freshness_acc": kfr_res["accuracy"],
                    }
                )
                pooled_true[mfam].extend(y_te)
                pooled_probs[mfam].extend(prob_dicts)

            # Optional frozen Gen 5 evaluation on the exact same held_group episodes
            if gen5_model is not None:
                g5_probs: List[Dict[str, float]] = []
                for ep in ep_te:
                    t = cache.get(ep, view)
                    assert t is not None
                    pred = gen5_model.predict(t)
                    g5_probs.append(dict(pred.probabilities))
                cm_g5 = compute_classification_metrics(y_te, g5_probs, DEFAULT_BAKERY_JOINT_CLASSES)
                fr_true = [e.freshness for e in ep_te]
                cond_fr = []
                for e, pm in zip(ep_te, g5_probs):
                    pf = pm.get(f"{e.product_identity}|verified_fresh", 0.0)
                    ps = pm.get(f"{e.product_identity}|verified_stale", 0.0)
                    tot = pf + ps
                    cond_fr.append(
                        {"verified_fresh": pf / tot, "verified_stale": ps / tot}
                        if tot > 1e-12
                        else {"verified_fresh": 0.5, "verified_stale": 0.5}
                    )
                kfr_g5 = compute_classification_metrics(
                    fr_true, cond_fr, ("verified_fresh", "verified_stale")
                )
                per_model_group_rows["frozen_gen5_tacnet_v2"].append(
                    {
                        "held_out_group": held_group,
                        "n_test": len(y_te),
                        "n_train": 0,
                        "n_classes_in_group": len(te_classes),
                        "unseen_classes_in_train": [],
                        "joint_6class_acc": cm_g5["accuracy"],
                        "joint_6class_macro_f1": cm_g5["macro_f1"],
                        "known_sku_freshness_acc": kfr_g5["accuracy"],
                        "note": "Frozen Gen 5 checkpoint (partially in-sample on historical shifts).",
                    }
                )
                pooled_true["frozen_gen5_tacnet_v2"].extend(y_te)
                pooled_probs["frozen_gen5_tacnet_v2"].extend(g5_probs)

        view_summary: Dict[str, Any] = {}
        for mname, rows in per_model_group_rows.items():
            pooled_cm = compute_classification_metrics(
                pooled_true[mname], pooled_probs[mname], DEFAULT_BAKERY_JOINT_CLASSES
            )
            accs = [r["joint_6class_acc"] for r in rows if r["joint_6class_acc"] is not None]
            view_summary[mname] = {
                "pooled_n": pooled_cm["n"],
                "pooled_joint_6class_acc": pooled_cm["accuracy"],
                "pooled_joint_6class_macro_f1": pooled_cm["macro_f1"],
                "unweighted_group_mean_acc": round(float(np.mean(accs)), 4) if accs else None,
                "min_group_acc": round(float(np.min(accs)), 4) if accs else None,
                "max_group_acc": round(float(np.max(accs)), 4) if accs else None,
                "per_group": rows,
            }
        results_by_view[view] = view_summary

    return {
        "feasible": True,
        "split_status": SPLIT_STATUS_PROVISIONAL,
        "group_field": group_field,
        "n_groups": len(by_group),
        "by_view": results_by_view,
    }


def render_feature_study_markdown(study: Mapping[str, Any]) -> str:
    """Render concise WS-D4 Mechanical Feature & Cross-Device Generalisation Markdown report."""
    status = str(study.get("split_status") or SPLIT_STATUS_PROVISIONAL)
    feat = study.get("feature_rankings_4f") or {}
    meta = study.get("group_metadata_audit") or {}
    lodo = study.get("leave_one_device_out") or {}
    loso = study.get("leave_one_session_out") or {}
    shift = study.get("cross_device_feature_shift") or {}
    stab = feat.get("stability_4f_to_2f_index_middle") or {}

    def _pct(v: Optional[float]) -> str:
        return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"

    lines: List[str] = [
        f"# WS-D4 Mechanical Feature Study & Cross-Device/Operator Generalisation ({status})",
        "",
        f"- **Generated UTC:** `{study.get('generated_at_utc', '')}`",
        f"- **Dataset SHA-256:** `{study.get('dataset_sha256', '')}`",
        f"- **Split Status:** **{status}** (pending WS-B final corrected grouped splits)",
        "",
        "> **PROVISIONAL NOTICE:** All numbers below are **PROVISIONAL** until WS-B's corrected grouped splits are merged. Frozen Gen 5 checkpoint scores on historical sessions reflect partially in-sample training overlap.",
        "",
        "## 1. Top Discriminative Mechanical Features (4F Held-Out Permutation Importance)",
        "",
        "| Rank | Feature | Physical Family | Joint 6-Cls ΔF1 | Blind 3-SKU ΔF1 | Blind Fresh ΔF1 | Stale vs Fresh Cohen's d | 4F↔2F(Idx+Mid) r |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    sku_map = {
        r["feature"]: r["perm_f1_drop_mean"]
        for r in ((feat.get("blind_3sku_permutation") or {}).get("ranked_features") or ())
    }
    fr_map = {
        r["feature"]: r["perm_f1_drop_mean"]
        for r in ((feat.get("blind_freshness_permutation") or {}).get("ranked_features") or ())
    }
    uni_map = {r["feature"]: r for r in (feat.get("univariate_stats") or ())}

    for rank, row in enumerate(
        ((feat.get("joint_6class_permutation") or {}).get("ranked_features") or ())[:15], start=1
    ):
        fn = row["feature"]
        u = uni_map.get(fn) or {}
        st = stab.get(fn) or {}
        r_str = f"{st['pearson_r_4f_vs_2f']:.3f}" if "pearson_r_4f_vs_2f" in st else "—"
        d_str = f"{u.get('cohens_d_stale_vs_fresh', 0.0):+.2f}" if u else "—"
        lines.append(
            f"| {rank} | `{fn}` | `{row['family']}` | {row['perm_f1_drop_mean']:+.4f} | "
            f"{sku_map.get(fn, 0.0):+.4f} | {fr_map.get(fn, 0.0):+.4f} | {d_str} | {r_str} |"
        )

    # Top freshness features per SKU
    lines.extend(["", "## 2. Top Physical Drivers of Freshness Per Bread SKU", ""])
    for sku in DEFAULT_SKUS:
        sp = (feat.get("per_sku_freshness_permutation") or {}).get(sku) or {}
        top5 = (sp.get("ranked_features") or ())[:5]
        if top5:
            items = ", ".join(
                f"`{r['feature']}` (ΔF1={r['perm_f1_drop_mean']:+.3f}, d={((uni_map.get(r['feature']) or {}).get('per_sku_freshness') or {}).get(sku, {}).get('cohens_d_stale_vs_fresh', 0.0):+.2f})"
                for r in top5
            )
            lines.append(f"- **`{sku}`** (HGBDT test macro-F1={_pct(sp.get('base_macro_f1'))}): {items}")

    # Physical Feature-Family Ablation
    lines.extend(
        [
            "",
            "## 3. Physical Feature-Family Ablation (4F vs Sim-2F Index+Middle)",
            "",
            "| Physical Family (#feats) | 4F Only Acc / F1 | 4F Drop ΔAcc / ΔF1 | Sim-2F(Idx+Mid) Only Acc / F1 | Sim-2F Drop ΔAcc / ΔF1 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    fa4 = ((feat.get("family_ablation") or {}).get(FINGER_VIEW_4F) or {}).get("families") or {}
    fa2 = ((feat.get("family_ablation") or {}).get(FINGER_VIEW_SIM_2F_INDEX_MIDDLE) or {}).get("families") or {}
    for fam in PHYSICAL_FEATURE_FAMILIES:
        r4 = fa4.get(fam) or {}
        r2 = fa2.get(fam) or {}
        lines.append(
            f"| `{fam}` ({r4.get('n_features', 0)}) | "
            f"{_pct(r4.get('only_family_acc'))} / {_pct(r4.get('only_family_macro_f1'))} | "
            f"{(r4.get('delta_acc_when_dropped', 0.0)*100):+.1f} / {(r4.get('delta_f1_when_dropped', 0.0)*100):+.1f} pp | "
            f"{_pct(r2.get('only_family_acc'))} / {_pct(r2.get('only_family_macro_f1'))} | "
            f"{(r2.get('delta_acc_when_dropped', 0.0)*100):+.1f} / {(r2.get('delta_f1_when_dropped', 0.0)*100):+.1f} pp |"
        )

    # Device / Operator Inventory
    lines.extend(
        [
            "",
            "## 4. Device / Operator & Session Metadata Audit",
            "",
            "| Device ID | Episodes | Unique Specimens | Classes Covered | Dates | Finger Configurations |",
            "| :--- | ---: | ---: | :---: | :--- | :--- |",
        ]
    )
    for dev, info in (meta.get("device_id") or {}).items():
        cfgs = ", ".join(f"{k} ({v})" for k, v in (info.get("finger_configs") or {}).items())
        lines.append(
            f"| `{dev}` | {info['n_episodes']} | {info['unique_specimens']} | {info['n_classes']}/6 | "
            f"{', '.join(info.get('dates') or ())} | {cfgs} |"
        )

    # LODO Table
    if lodo.get("feasible"):
        lines.extend(
            [
                "",
                f"## 5. Leave-One-Device-Out (LODO) Generalisation ({status})",
                "",
                "| View | Model | Pooled 6-Cls Acc | Pooled Macro-F1 | Unweighted Device Mean Acc | Min / Max Device Acc |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for vname, mdict in (lodo.get("by_view") or {}).items():
            for mname, st in mdict.items():
                lines.append(
                    f"| `{vname}` | `{mname}` | {_pct(st.get('pooled_joint_6class_acc'))} | "
                    f"{_pct(st.get('pooled_joint_6class_macro_f1'))} | "
                    f"{_pct(st.get('unweighted_group_mean_acc'))} | "
                    f"{_pct(st.get('min_group_acc'))} / {_pct(st.get('max_group_acc'))} |"
                )

        # Per-device detail for HGBDT (4F)
        hgb_rows = (((lodo.get("by_view") or {}).get(FINGER_VIEW_4F) or {}).get(MODEL_FAMILY_HGBDT) or {}).get("per_group") or []
        if hgb_rows:
            lines.extend(
                [
                    "",
                    "### Per-Device LODO Detail (`classical_hist_gbdt`, 4F)",
                    "",
                    "| Held-Out Device | N Test | Classes in Device | Joint 6-Cls Acc | Blind Fresh Acc | Known-SKU Fresh Acc |",
                    "| :--- | ---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for r in hgb_rows:
                lines.append(
                    f"| `{r['held_out_group']}` | {r['n_test']} | {r['n_classes_in_group']}/6 | "
                    f"{_pct(r.get('joint_6class_acc'))} | {_pct(r.get('blind_freshness_acc'))} | "
                    f"{_pct(r.get('known_sku_freshness_acc'))} |"
                )

    # LOSO Summary
    if loso.get("feasible"):
        lines.extend(
            [
                "",
                f"## 6. Leave-One-Session-Out (LOSO) Generalisation ({status}, {loso.get('n_groups', 0)} Sessions)",
                "",
                "| View | Model | Pooled 6-Cls Acc | Pooled Macro-F1 | Unweighted Session Mean Acc | Min / Max Session Acc |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for vname, mdict in (loso.get("by_view") or {}).items():
            for mname, st in mdict.items():
                lines.append(
                    f"| `{vname}` | `{mname}` | {_pct(st.get('pooled_joint_6class_acc'))} | "
                    f"{_pct(st.get('pooled_joint_6class_macro_f1'))} | "
                    f"{_pct(st.get('unweighted_group_mean_acc'))} | "
                    f"{_pct(st.get('min_group_acc'))} / {_pct(st.get('max_group_acc'))} |"
                )

        # Per-session detail comparing HGBDT, RF, and frozen Gen 5 on 4F
        loso_4f = (loso.get("by_view") or {}).get(FINGER_VIEW_4F) or {}
        hgb_s = {r["held_out_group"]: r for r in ((loso_4f.get(MODEL_FAMILY_HGBDT) or {}).get("per_group") or ())}
        rf_s = {r["held_out_group"]: r for r in ((loso_4f.get(MODEL_FAMILY_RF) or {}).get("per_group") or ())}
        g5_s = {r["held_out_group"]: r for r in ((loso_4f.get("frozen_gen5_tacnet_v2") or {}).get("per_group") or ())}
        if hgb_s:
            lines.extend(
                [
                    "",
                    "### Per-Session LOSO Detail (4F: Held-Out Classical vs Frozen Gen 5)",
                    "",
                    "| Held-Out Session | N Test | Classes | HGBDT 6-Cls / Known-SKU Fresh | RF 6-Cls / Known-SKU Fresh | Frozen Gen 5 6-Cls / Known-SKU Fresh |",
                    "| :--- | ---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for sid in sorted(hgb_s.keys()):
                rh = hgb_s[sid]
                rr = rf_s.get(sid) or {}
                rg = g5_s.get(sid) or {}
                lines.append(
                    f"| `{sid}` | {rh['n_test']} | {rh['n_classes_in_group']}/6 | "
                    f"{_pct(rh.get('joint_6class_acc'))} / {_pct(rh.get('known_sku_freshness_acc'))} | "
                    f"{_pct(rr.get('joint_6class_acc'))} / {_pct(rr.get('known_sku_freshness_acc'))} | "
                    f"{_pct(rg.get('joint_6class_acc'))} / {_pct(rg.get('known_sku_freshness_acc'))} |"
                )

    # Cross-device feature shift
    if shift.get("feasible"):
        lines.extend(
            [
                "",
                "## 7. Largest Cross-Device Physical Feature Distribution Shifts (4F)",
                "",
                "| Rank | Feature | Family | Max Cross-Device z-Gap | Per-Device Mean z-Score |",
                "| :---: | :--- | :--- | :---: | :--- |",
            ]
        )
        for rank, row in enumerate((shift.get("top_shifted_features") or ())[:10], start=1):
            g_str = ", ".join(f"`{g}`={z:+.2f}" for g, z in (row.get("group_z_means") or {}).items())
            lines.append(
                f"| {rank} | `{row['feature']}` | `{row['family']}` | {row['max_cross_group_z_gap']:.2f}σ | {g_str} |"
            )

    lines.append("")
    return "\n".join(lines)
