"""Four-Finger to Two-Finger Domain Bridging, Paired Views & Specimen-Grouped Splits (Section 7).

Provides:
  1. **Paired 4F + Derived 2F View Representation** (``derive_index_middle_by_name``):
     Preserves all four original channels untouched while deriving the ``Index-Tip`` +
     ``Middle-Tip`` view strictly by sensor name (via ``resolve_index_middle_strict``).
     Both views stay linked to the same ``physical_specimen_id`` and ``episode_id``, with
     derived views explicitly flagged (``is_derived=True``, ``view_type="derived_2f_from_4f"``)
     so they are NEVER counted as independent physical specimens.
  2. **Specimen-Grouped Split Assignment** (``assign_specimen_grouped_splits``):
     Assigns ``train`` / ``val`` / ``eval`` splits grouped by physical specimen (and
     optionally batch), guaranteeing:
       - All pinches and all derived views of one physical specimen stay in ONE split.
       - Records with ``split_role == "eval"`` are locked to ``eval`` and NEVER leak
         into ``train`` or ``val``.
       - Derived views are NEVER counted as independent physical specimens.
  3. **Quantitative 4F Cross-Finger Biomechanics Analysis**
     (``compute_episode_finger_biomechanics``, ``summarize_four_finger_coupling``):
     Quantifies per-sensor normal force share, signed vs absolute shear, shear
     cancellation across opposing/adjacent fingers, Index vs Middle contact timing,
     Middle dominance, and Index/Middle behavior when other fingers (Thumb/Ring/Little)
     are loaded vs unloaded.
  4. **Native-vs-Derived 2F Comparison Engine**
     (``extract_matched_2f_features``, ``compare_native_vs_derived_2f``):
     Computes matched per-sensor features strictly by name (``Index-Tip``, ``Middle-Tip``),
     per-feature and per-class distribution distances (KS, Wasserstein-1, Cohen's d),
     and specimen-grouped CV domain classifier ROC-AUC (native 2F vs derived 2F).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .blind_classifier import extract_episode_tensors
from .episode_qc import compute_raw_tactile_sha256
from .native_2f_collection import (
    CANONICAL_2F_SENSOR_NAMES,
    SPLIT_ROLE_COLLECTION,
    SPLIT_ROLE_EVAL,
    SplitSeparationError,
    key_recording_arrays_by_sensor_name,
)
from .shortcut_defences import apply_shortcut_defences, resolve_index_middle_strict

VIEW_TYPE_NATIVE_4F = "native_4f"
VIEW_TYPE_DERIVED_2F_FROM_4F = "derived_2f_from_4f"
VIEW_TYPE_NATIVE_2F = "native_2f"

DEFAULT_MIN_SPECIMENS_FOR_DOMAIN_AUC = 5
DEFAULT_MIN_EPISODES_FOR_DOMAIN_AUC = 5


class SpecimenLabelConflictError(ValueError):
    """Raised when records for the same physical specimen carry conflicting labels or categories."""


# ---------------------------------------------------------------------------
# 1. Paired 4F + Derived Index-Tip/Middle-Tip Representation (Strictly By Name)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeView:
    """Single view (native 4F, derived 2F, or native 2F) linked to a physical specimen."""

    view_id: str
    episode_id: str
    source_episode_id: str
    physical_specimen_id: str
    batch_id: str
    joint_class: str
    split_role: str
    view_type: str  # "native_4f" | "derived_2f_from_4f" | "native_2f"
    is_derived: bool
    finger_names: Tuple[str, ...]
    timestamps_s: np.ndarray
    tactile_taxels: np.ndarray
    resultant_wrench: np.ndarray
    contact_metrics: Optional[np.ndarray]
    raw_tactile_sha256: str
    source_raw_tactile_sha256: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_split_record(self) -> Dict[str, Any]:
        """Lightweight metadata dict consumed by ``assign_specimen_grouped_splits``."""
        return {
            "view_id": self.view_id,
            "episode_id": self.episode_id,
            "source_episode_id": self.source_episode_id,
            "physical_specimen_id": self.physical_specimen_id,
            "batch_id": self.batch_id,
            "joint_class": self.joint_class,
            "split_role": self.split_role,
            "view_type": self.view_type,
            "is_derived": bool(self.is_derived),
            "finger_names": list(self.finger_names),
            "raw_tactile_sha256": self.raw_tactile_sha256,
            "source_raw_tactile_sha256": self.source_raw_tactile_sha256,
        }


@dataclass(frozen=True)
class PairedFourToTwoView:
    """Paired representation preserving the full 4F recording alongside its by-name derived I+M view."""

    episode_id: str
    physical_specimen_id: str
    batch_id: str
    joint_class: str
    split_role: str
    full_4f: EpisodeView
    derived_2f: EpisodeView

    def as_views(self) -> Tuple[EpisodeView, EpisodeView]:
        return (self.full_4f, self.derived_2f)

    def to_split_records(self) -> List[Dict[str, Any]]:
        return [self.full_4f.to_split_record(), self.derived_2f.to_split_record()]


def derive_index_middle_by_name(
    timestamps_s: np.ndarray,
    tactile_taxels: np.ndarray,
    resultant_wrench: np.ndarray,
    finger_names: Sequence[str],
    contact_metrics: Optional[np.ndarray] = None,
    *,
    episode_id: str,
    physical_specimen_id: str,
    batch_id: str = "unknown_batch",
    joint_class: str = "unknown_class",
    split_role: str = SPLIT_ROLE_COLLECTION,
    metadata: Optional[Mapping[str, Any]] = None,
    ctx: str = "",
) -> PairedFourToTwoView:
    """Preserve all original channels and derive ``Index-Tip`` + ``Middle-Tip`` strictly by name.

    * Never modifies the input arrays.
    * Uses ``resolve_index_middle_strict`` so missing/ambiguous names fail closed and
      shuffled input sensor order produces bit-identical derived 2F arrays.
    * Links both views to the exact same ``physical_specimen_id`` and ``episode_id``,
      flagging the derived view ``is_derived=True`` (never an independent specimen).
    """
    ts = np.array(timestamps_s, dtype=np.float64, copy=True)
    tax = np.array(tactile_taxels, copy=True)
    wr = np.array(resultant_wrench, copy=True)
    met = np.array(contact_metrics, copy=True) if contact_metrics is not None else None
    names = tuple(str(n).strip() for n in finger_names)

    n_f = int(tax.shape[1])
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate finger names in {list(names)!r} ({ctx})")

    im_indices = resolve_index_middle_strict(names, n_f, ctx=ctx or episode_id)
    im_names = tuple(names[i] for i in im_indices)
    assert im_names == CANONICAL_2F_SENSOR_NAMES

    tax_2f = np.array(tax[:, im_indices], copy=True)
    wr_2f = np.array(wr[:, im_indices], copy=True)
    met_2f = np.array(met[:, im_indices], copy=True) if met is not None else None

    for arr in (ts, tax, wr, tax_2f, wr_2f):
        arr.setflags(write=False)
    if met is not None:
        met.setflags(write=False)
    if met_2f is not None:
        met_2f.setflags(write=False)

    full_sha = compute_raw_tactile_sha256(tax, wr)
    derived_sha = compute_raw_tactile_sha256(tax_2f, wr_2f)
    base_meta = dict(metadata or {})

    full_view = EpisodeView(
        view_id=f"{episode_id}::native_4f",
        episode_id=str(episode_id),
        source_episode_id=str(episode_id),
        physical_specimen_id=str(physical_specimen_id),
        batch_id=str(batch_id),
        joint_class=str(joint_class),
        split_role=str(split_role),
        view_type=VIEW_TYPE_NATIVE_4F,
        is_derived=False,
        finger_names=names,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        raw_tactile_sha256=full_sha,
        source_raw_tactile_sha256=full_sha,
        metadata={**base_meta, "preserved_all_channels": True},
    )
    derived_view = EpisodeView(
        view_id=f"{episode_id}::derived_2f_from_4f",
        episode_id=str(episode_id),
        source_episode_id=str(episode_id),
        physical_specimen_id=str(physical_specimen_id),
        batch_id=str(batch_id),
        joint_class=str(joint_class),
        split_role=str(split_role),
        view_type=VIEW_TYPE_DERIVED_2F_FROM_4F,
        is_derived=True,
        finger_names=im_names,
        timestamps_s=ts,
        tactile_taxels=tax_2f,
        resultant_wrench=wr_2f,
        contact_metrics=met_2f,
        raw_tactile_sha256=derived_sha,
        source_raw_tactile_sha256=full_sha,
        metadata={
            **base_meta,
            "derived_from_view_type": VIEW_TYPE_NATIVE_4F,
            "derived_from_finger_names": list(names),
            "derived_selected_indices": list(im_indices),
            "counts_as_independent_specimen": False,
        },
    )
    return PairedFourToTwoView(
        episode_id=str(episode_id),
        physical_specimen_id=str(physical_specimen_id),
        batch_id=str(batch_id),
        joint_class=str(joint_class),
        split_role=str(split_role),
        full_4f=full_view,
        derived_2f=derived_view,
    )


# ---------------------------------------------------------------------------
# 2. Specimen-Grouped Split Assignment Helper (Derived Views Never Double-Counted)
# ---------------------------------------------------------------------------


def _record_is_derived(rec: Mapping[str, Any]) -> bool:
    if bool(rec.get("is_derived", False)) or bool(rec.get("is_derived_view", False)):
        return True
    vtype = str(rec.get("view_type", "")).strip().lower()
    return vtype.startswith("derived_")


def assign_specimen_grouped_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    val_fraction: float = 0.20,
    seed: int = 42,
    group_by: str = "specimen",
    on_label_conflict: str = "raise",
) -> Dict[str, Any]:
    """Assign records to ``train``, ``val``, and ``eval`` strictly grouped by physical specimen (or batch).

    Hard invariants:
      1. Records with ``split_role == "eval"`` are ALWAYS assigned to ``"eval"`` and NEVER
         enter ``"train"`` or ``"val"``.
      2. Any ``physical_specimen_id`` appearing in both ``collection`` and ``eval`` raises
         ``SplitSeparationError``.
      3. Conflicting labels/kinds/negative categories within the same ``physical_specimen_id``
         raise ``SpecimenLabelConflictError`` (``on_label_conflict="raise"``) or route all
         records of that specimen to ``splits["quarantined_label_conflict"]``
         (``on_label_conflict="quarantine"``). Voided records (``voided=True``) are excluded
         from active splits and placed in ``splits["voided"]`` when present.
      4. All pinches AND all derived views of one physical specimen (and one batch when
         ``group_by="batch"``) land in the EXACT SAME split.
      5. Derived views (``is_derived=True`` or ``view_type="derived_*"``) are NEVER counted
         as independent physical specimens.
    """
    if not (0.0 <= float(val_fraction) < 1.0):
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if group_by not in ("specimen", "batch"):
        raise ValueError(f"group_by must be 'specimen' or 'batch', got {group_by!r}")
    if on_label_conflict not in ("raise", "quarantine"):
        raise ValueError(f"on_label_conflict must be 'raise' or 'quarantine', got {on_label_conflict!r}")

    # Validate specimen split_role consistency & detect conflicting labels within any physical specimen
    specimen_roles: Dict[str, str] = {}
    specimen_label_sigs: Dict[str, Set[Tuple[str, str, Optional[str]]]] = {}
    active_records: List[Dict[str, Any]] = []
    voided_records: List[Dict[str, Any]] = []

    for rec in records:
        rec_copy = dict(rec)
        sid = str(rec_copy.get("physical_specimen_id", "")).strip()
        if not sid:
            raise ValueError(f"Record missing physical_specimen_id: {rec!r}")
        if bool(rec_copy.get("voided", False)):
            rec_copy["assigned_split"] = "voided"
            voided_records.append(rec_copy)
            continue

        role = str(rec_copy.get("split_role", SPLIT_ROLE_COLLECTION)).strip().lower()
        if role not in (SPLIT_ROLE_COLLECTION, SPLIT_ROLE_EVAL):
            raise ValueError(f"Invalid split_role={role!r} for specimen {sid!r}")
        if sid in specimen_roles and specimen_roles[sid] != role:
            raise SplitSeparationError(
                f"Specimen {sid!r} appears in both {specimen_roles[sid]!r} and {role!r}!"
            )
        specimen_roles[sid] = role

        cls = str(
            rec_copy.get("joint_class")
            or rec_copy.get("ground_truth_label")
            or "unknown"
        ).strip()
        kind = str(rec_copy.get("ground_truth_kind") or "").strip()
        neg_cat = str(rec_copy.get("negative_category") or "").strip() or None
        specimen_label_sigs.setdefault(sid, set()).add((cls, kind, neg_cat))
        active_records.append(rec_copy)

    conflicting_specimens: Dict[str, List[Dict[str, Any]]] = {}
    for sid, sigs in sorted(specimen_label_sigs.items()):
        if len(sigs) > 1:
            conflicting_specimens[sid] = [
                {"label": s[0], "ground_truth_kind": s[1], "negative_category": s[2]}
                for s in sorted(sigs)
            ]

    if conflicting_specimens and on_label_conflict == "raise":
        raise SpecimenLabelConflictError(
            f"Conflicting labels detected within physical specimen(s): {conflicting_specimens}"
        )

    quarantined_records: List[Dict[str, Any]] = []
    eval_records: List[Dict[str, Any]] = []
    col_groups: Dict[str, List[Dict[str, Any]]] = {}
    group_class_map: Dict[str, str] = {}

    for rec_copy in active_records:
        sid = str(rec_copy["physical_specimen_id"]).strip()
        if sid in conflicting_specimens:
            rec_copy["assigned_split"] = "quarantined_label_conflict"
            quarantined_records.append(rec_copy)
            continue

        bid = str(rec_copy.get("batch_id") or "default_batch").strip()
        role = str(rec_copy.get("split_role", SPLIT_ROLE_COLLECTION)).strip().lower()
        cls = str(
            rec_copy.get("joint_class")
            or rec_copy.get("ground_truth_label")
            or "unknown"
        ).strip()

        if role == SPLIT_ROLE_EVAL:
            rec_copy["assigned_split"] = "eval"
            eval_records.append(rec_copy)
            continue

        gkey = sid if group_by == "specimen" else f"{bid}"
        col_groups.setdefault(gkey, []).append(rec_copy)
        if gkey not in group_class_map:
            group_class_map[gkey] = cls

    # If grouping by batch, also ensure no physical_specimen_id spans two batches across splits
    if group_by == "batch":
        spec_to_batches: Dict[str, Set[str]] = {}
        for gkey, grp in col_groups.items():
            for r in grp:
                spec_to_batches.setdefault(str(r["physical_specimen_id"]), set()).add(gkey)
        multi = {s: sorted(bs) for s, bs in spec_to_batches.items() if len(bs) > 1}
        if multi:
            raise SplitSeparationError(
                f"Physical specimen(s) span multiple batches under group_by='batch': {multi}"
            )

    # Stratified group assignment by class
    groups_by_class: Dict[str, List[str]] = {}
    for gkey, cls in group_class_map.items():
        groups_by_class.setdefault(cls, []).append(gkey)

    rng = random.Random(int(seed))
    train_groups: Set[str] = set()
    val_groups: Set[str] = set()

    for cls in sorted(groups_by_class.keys()):
        gkeys = sorted(groups_by_class[cls])
        rng.shuffle(gkeys)
        n_grp = len(gkeys)
        if val_fraction <= 0.0 or n_grp <= 1:
            n_val = 0
        else:
            n_val = max(1, int(round(n_grp * float(val_fraction))))
            if n_val >= n_grp:
                n_val = n_grp - 1
        for gk in gkeys[:n_val]:
            val_groups.add(gk)
        for gk in gkeys[n_val:]:
            train_groups.add(gk)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "eval": eval_records}
    if quarantined_records:
        splits["quarantined_label_conflict"] = quarantined_records
    if voided_records:
        splits["voided"] = voided_records

    for gk, grp in col_groups.items():
        target = "val" if gk in val_groups else "train"
        for rec in grp:
            rec["assigned_split"] = target
            splits[target].append(rec)

    active_splits_for_check = {k: v for k, v in splits.items() if k in ("train", "val", "eval")}
    summary = verify_split_disjointness(active_splits_for_check)
    summary["quarantined_label_conflicts"] = conflicting_specimens
    summary["voided_records_excluded"] = len(voided_records)
    return {
        "group_by": group_by,
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "on_label_conflict": on_label_conflict,
        "splits": splits,
        "summary": summary,
    }


def verify_split_disjointness(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Verify zero physical specimen leakage across splits and count physical specimens without derived inflation."""
    specimens_by_split: Dict[str, Set[str]] = {}
    native_specimens_by_split: Dict[str, Set[str]] = {}
    counts_by_split: Dict[str, Dict[str, int]] = {}

    for sname, recs in splits.items():
        all_specs: Set[str] = set()
        native_specs: Set[str] = set()
        n_native = 0
        n_derived = 0
        for r in recs:
            sid = str(r.get("physical_specimen_id", "")).strip()
            role = str(r.get("split_role", SPLIT_ROLE_COLLECTION)).strip().lower()
            if sname in ("train", "val") and role == SPLIT_ROLE_EVAL:
                raise SplitSeparationError(
                    f"Eval-only specimen {sid!r} leaked into {sname!r} split!"
                )
            all_specs.add(sid)
            if _record_is_derived(r):
                n_derived += 1
            else:
                n_native += 1
                native_specs.add(sid)

        specimens_by_split[sname] = all_specs
        native_specimens_by_split[sname] = native_specs
        counts_by_split[sname] = {
            "unique_physical_specimens": len(all_specs),
            "unique_native_physical_specimens": len(native_specs),
            "native_records": n_native,
            "derived_view_records": n_derived,
            "total_records": n_native + n_derived,
        }

    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = specimens_by_split[a] & specimens_by_split[b]
            if overlap:
                raise SplitSeparationError(
                    f"Physical specimen leakage between {a!r} and {b!r}: {sorted(overlap)[:5]}"
                )

    return {
        "disjoint_verified": True,
        "derived_views_counted_as_independent_specimens": False,
        "by_split": counts_by_split,
        "total_unique_physical_specimens": len(set().union(*specimens_by_split.values()))
        if specimens_by_split
        else 0,
    }


# ---------------------------------------------------------------------------
# 3. Quantitative 4F -> 2F Cross-Finger Biomechanics & Shear Cancellation Analysis
# ---------------------------------------------------------------------------


def compute_episode_finger_biomechanics(
    timestamps_s: np.ndarray,
    tactile_taxels: np.ndarray,
    resultant_wrench: np.ndarray,
    finger_names: Sequence[str],
    *,
    contact_threshold_n: float = 0.35,
    joint_class: str = "",
    episode_id: str = "",
    physical_specimen_id: str = "",
    batch_id: str = "",
    device_id: str = "",
    split_bucket: str = "",
) -> Dict[str, Any]:
    """Compute per-sensor normal force share, signed vs abs shear, timing, and cross-finger conditioning.

    Runs on resting-baseline-subtracted, active-contact-trimmed (``apply_shortcut_defences``)
    wrenches strictly keyed by sensor name (never positional). Note that each sensor's ``Fx``/``Fy``
    shear vector is expressed in that sensor's own local dome coordinate frame, so cross-finger
    signed shear summation reflects both opposing grip biomechanics and dome mounting geometry.
    """
    ts_raw = np.asarray(timestamps_s, dtype=np.float64)
    tax_raw = np.asarray(tactile_taxels, dtype=np.float64)
    wr_raw = np.asarray(resultant_wrench, dtype=np.float64)
    names = [str(n).strip() for n in finger_names]
    n_f = int(wr_raw.shape[1])
    if len(names) != n_f:
        raise ValueError(f"finger_names length {len(names)} != wrench axis {n_f}")

    # Apply Round 2 baseline subtraction & active-contact window on FULL 4F episode
    ts_def, tax_def, wr_def, _, _ = apply_shortcut_defences(ts_raw, tax_raw, wr_raw)
    t_len = int(wr_def.shape[0])
    if t_len < 2:
        raise ValueError(f"Episode {episode_id} too short after defence trimming ({t_len} frames)")

    name_to_idx = {n: i for i, n in enumerate(names)}
    if "Index-Tip" not in name_to_idx or "Middle-Tip" not in name_to_idx:
        raise ValueError(f"Episode {episode_id} missing Index-Tip or Middle-Tip: {names}")

    idx_i = name_to_idx["Index-Tip"]
    mid_i = name_to_idx["Middle-Tip"]
    other_indices = [i for i in range(n_f) if i not in (idx_i, mid_i)]
    other_names = [names[i] for i in other_indices]

    fz_all = np.maximum(wr_def[:, :, 2], 0.0)  # (T, F)
    fx_all = wr_def[:, :, 0]
    fy_all = wr_def[:, :, 1]
    fxy_mag_all = np.sqrt(fx_all ** 2 + fy_all ** 2)

    total_fz_series = fz_all.sum(axis=1)  # (T,)
    total_fz_integral = float(np.sum(total_fz_series)) + 1e-9

    per_sensor: Dict[str, Dict[str, float]] = {}
    for fi, fname in enumerate(names):
        fz_s = fz_all[:, fi]
        fx_s = fx_all[:, fi]
        fy_s = fy_all[:, fi]
        fxy_s = fxy_mag_all[:, fi]
        active_mask = fz_s >= float(contact_threshold_n)
        active_frac = float(np.mean(active_mask))
        t_onset = float(ts_def[np.flatnonzero(active_mask)[0]]) if np.any(active_mask) else float("nan")
        t_peak = float(ts_def[int(np.argmax(fz_s))])
        per_sensor[fname] = {
            "peak_fz_n": float(np.max(fz_s)),
            "mean_fz_n": float(np.mean(fz_s)),
            "fz_share": float(np.sum(fz_s) / total_fz_integral),
            "mean_fx_signed_n": float(np.mean(fx_s)),
            "mean_fy_signed_n": float(np.mean(fy_s)),
            "mean_abs_fx_n": float(np.mean(np.abs(fx_s))),
            "mean_abs_fy_n": float(np.mean(np.abs(fy_s))),
            "mean_fxy_mag_n": float(np.mean(fxy_s)),
            "peak_fxy_mag_n": float(np.max(fxy_s)),
            "shear_to_normal_ratio": (
                float(np.sum(fxy_s[active_mask]) / np.sum(fz_s[active_mask]))
                if (np.any(active_mask) and float(np.sum(fz_s[active_mask])) >= 0.5)
                else float("nan")
            ),
            "active_frame_frac": active_frac,
            "t_onset_s": t_onset,
            "t_peak_s": t_peak,
        }

    # Signed vs Absolute Shear Cancellation: 4F aggregate vs I+M aggregate
    def _shear_cancellation(indices: Sequence[int]) -> Dict[str, float]:
        fx_sub = fx_all[:, indices]
        fy_sub = fy_all[:, indices]
        fxy_sub = fxy_mag_all[:, indices]
        vec_sum_fx = np.sum(fx_sub, axis=1)
        vec_sum_fy = np.sum(fy_sub, axis=1)
        vec_sum_mag = np.sqrt(vec_sum_fx ** 2 + vec_sum_fy ** 2)
        abs_sum_mag = np.sum(fxy_sub, axis=1)
        abs_sum_fx = np.sum(np.abs(fx_sub), axis=1)
        abs_sum_fy = np.sum(np.abs(fy_sub), axis=1)

        denom_mag = float(np.sum(abs_sum_mag)) + 1e-9
        denom_fx = float(np.sum(abs_sum_fx)) + 1e-9
        denom_fy = float(np.sum(abs_sum_fy)) + 1e-9
        return {
            "mean_vec_sum_fxy_n": float(np.mean(vec_sum_mag)),
            "mean_abs_sum_fxy_n": float(np.mean(abs_sum_mag)),
            "fxy_cancellation_frac": float(1.0 - np.sum(vec_sum_mag) / denom_mag),
            "fx_cancellation_frac": float(1.0 - np.sum(np.abs(vec_sum_fx)) / denom_fx),
            "fy_cancellation_frac": float(1.0 - np.sum(np.abs(vec_sum_fy)) / denom_fy),
            "mean_signed_sum_fx_n": float(np.mean(vec_sum_fx)),
            "mean_signed_sum_fy_n": float(np.mean(vec_sum_fy)),
        }

    shear_4f = _shear_cancellation(list(range(n_f)))
    shear_im = _shear_cancellation([idx_i, mid_i])

    # Index vs Middle timing and dominance
    im_fz_sum = float(np.sum(fz_all[:, idx_i]) + np.sum(fz_all[:, mid_i])) + 1e-9
    idx_active = fz_all[:, idx_i] >= float(contact_threshold_n)
    mid_active = fz_all[:, mid_i] >= float(contact_threshold_n)
    im_either_active = idx_active | mid_active
    im_both_active = idx_active & mid_active

    t_on_idx = per_sensor["Index-Tip"]["t_onset_s"]
    t_on_mid = per_sensor["Middle-Tip"]["t_onset_s"]
    onset_lag_idx_minus_mid = (
        float(t_on_idx - t_on_mid)
        if (not math.isnan(t_on_idx) and not math.isnan(t_on_mid))
        else float("nan")
    )

    # Conditioning on OTHER fingers (Thumb / Ring / Little) loaded vs unloaded
    other_fz_series = (
        np.sum(fz_all[:, other_indices], axis=1) if other_indices else np.zeros((t_len,), dtype=np.float64)
    )
    other_fz_share = float(np.sum(other_fz_series) / total_fz_integral)
    other_peak_fz = float(np.max(other_fz_series)) if other_indices else 0.0
    other_loaded_mask = other_fz_series >= float(contact_threshold_n)
    other_unloaded_mask = ~other_loaded_mask

    def _cond_stats(mask: np.ndarray) -> Dict[str, Any]:
        n_frames = int(np.sum(mask))
        if n_frames == 0:
            return {"n_frames": 0}
        idx_fz = fz_all[mask, idx_i]
        mid_fz = fz_all[mask, mid_i]
        idx_fxy = fxy_mag_all[mask, idx_i]
        mid_fxy = fxy_mag_all[mask, mid_i]
        idx_fx = fx_all[mask, idx_i]
        mid_fx = fx_all[mask, mid_i]
        return {
            "n_frames": n_frames,
            "index_mean_fz_n": float(np.mean(idx_fz)),
            "middle_mean_fz_n": float(np.mean(mid_fz)),
            "im_total_mean_fz_n": float(np.mean(idx_fz + mid_fz)),
            "index_mean_fxy_n": float(np.mean(idx_fxy)),
            "middle_mean_fxy_n": float(np.mean(mid_fxy)),
            "index_mean_fx_signed_n": float(np.mean(idx_fx)),
            "middle_mean_fx_signed_n": float(np.mean(mid_fx)),
            "index_shear_ratio": (
                float(np.sum(idx_fxy) / np.sum(idx_fz))
                if float(np.sum(idx_fz)) >= 0.5
                else float("nan")
            ),
            "middle_shear_ratio": (
                float(np.sum(mid_fxy) / np.sum(mid_fz))
                if float(np.sum(mid_fz)) >= 0.5
                else float("nan")
            ),
            "middle_fz_share_within_im": float(np.sum(mid_fz) / (np.sum(idx_fz + mid_fz) + 1e-6)),
        }

    # Restrict frame-level conditioning strictly to frames where Index or Middle is in contact
    cond_unloaded = _cond_stats(im_either_active & other_unloaded_mask)
    cond_loaded = _cond_stats(im_either_active & other_loaded_mask)

    return {
        "episode_id": episode_id,
        "physical_specimen_id": physical_specimen_id,
        "batch_id": batch_id,
        "device_id": device_id,
        "joint_class": joint_class,
        "split_bucket": split_bucket,
        "finger_names": names,
        "other_finger_names": other_names,
        "has_thumb": "Thumb-Tip" in name_to_idx,
        "n_frames_defended": t_len,
        "duration_s_defended": float(ts_def[-1] - ts_def[0]),
        "peak_total_fz_n": float(np.max(total_fz_series)),
        "peak_im_fz_n": float(np.max(fz_all[:, idx_i] + fz_all[:, mid_i])),
        "im_fz_share_of_total": float(im_fz_sum / total_fz_integral),
        "other_fz_share_of_total": other_fz_share,
        "other_peak_fz_n": other_peak_fz,
        "middle_share_within_im": float(np.sum(fz_all[:, mid_i]) / im_fz_sum),
        "index_share_within_im": float(np.sum(fz_all[:, idx_i]) / im_fz_sum),
        "onset_lag_idx_minus_mid_s": onset_lag_idx_minus_mid,
        "peak_lag_idx_minus_mid_s": float(
            per_sensor["Index-Tip"]["t_peak_s"] - per_sensor["Middle-Tip"]["t_peak_s"]
        ),
        "im_simultaneous_overlap_frac": float(
            np.sum(im_both_active) / max(1, int(np.sum(im_either_active)))
        ),
        "per_sensor": per_sensor,
        "shear_cancellation_4f": shear_4f,
        "shear_cancellation_im": shear_im,
        "other_fingers_unloaded_frames": cond_unloaded,
        "other_fingers_loaded_frames": cond_loaded,
    }


def _safe_stats(values: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v)) and not math.isinf(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "q25": round(float(np.percentile(arr, 25)), 4),
        "q75": round(float(np.percentile(arr, 75)), 4),
    }


def summarize_four_finger_coupling(episode_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-episode biomechanics across WS-D train/val 4F recordings."""
    if not episode_records:
        raise ValueError("No episode records provided for four-finger coupling summary.")

    # Per-sensor summary across all episodes where that sensor exists
    sensor_names_seen: List[str] = []
    for rec in episode_records:
        for sn in rec["per_sensor"].keys():
            if sn not in sensor_names_seen:
                sensor_names_seen.append(sn)

    per_sensor_summary: Dict[str, Dict[str, Any]] = {}
    for sn in sensor_names_seen:
        sub = [r["per_sensor"][sn] for r in episode_records if sn in r["per_sensor"]]
        per_sensor_summary[sn] = {
            "n_episodes": len(sub),
            "fz_share": _safe_stats([s["fz_share"] for s in sub]),
            "peak_fz_n": _safe_stats([s["peak_fz_n"] for s in sub]),
            "mean_fz_n": _safe_stats([s["mean_fz_n"] for s in sub]),
            "mean_fx_signed_n": _safe_stats([s["mean_fx_signed_n"] for s in sub]),
            "mean_fy_signed_n": _safe_stats([s["mean_fy_signed_n"] for s in sub]),
            "mean_abs_fx_n": _safe_stats([s["mean_abs_fx_n"] for s in sub]),
            "mean_abs_fy_n": _safe_stats([s["mean_abs_fy_n"] for s in sub]),
            "mean_fxy_mag_n": _safe_stats([s["mean_fxy_mag_n"] for s in sub]),
            "shear_to_normal_ratio": _safe_stats([s["shear_to_normal_ratio"] for s in sub]),
            "active_frame_frac": _safe_stats([s["active_frame_frac"] for s in sub]),
        }

    # Signed vs absolute shear cancellation (4F vs I+M)
    shear_summary = {
        "four_finger": {
            "fxy_cancellation_frac": _safe_stats([r["shear_cancellation_4f"]["fxy_cancellation_frac"] for r in episode_records]),
            "fx_cancellation_frac": _safe_stats([r["shear_cancellation_4f"]["fx_cancellation_frac"] for r in episode_records]),
            "fy_cancellation_frac": _safe_stats([r["shear_cancellation_4f"]["fy_cancellation_frac"] for r in episode_records]),
            "mean_vec_sum_fxy_n": _safe_stats([r["shear_cancellation_4f"]["mean_vec_sum_fxy_n"] for r in episode_records]),
            "mean_abs_sum_fxy_n": _safe_stats([r["shear_cancellation_4f"]["mean_abs_sum_fxy_n"] for r in episode_records]),
        },
        "index_middle_subset": {
            "fxy_cancellation_frac": _safe_stats([r["shear_cancellation_im"]["fxy_cancellation_frac"] for r in episode_records]),
            "fx_cancellation_frac": _safe_stats([r["shear_cancellation_im"]["fx_cancellation_frac"] for r in episode_records]),
            "fy_cancellation_frac": _safe_stats([r["shear_cancellation_im"]["fy_cancellation_frac"] for r in episode_records]),
            "mean_vec_sum_fxy_n": _safe_stats([r["shear_cancellation_im"]["mean_vec_sum_fxy_n"] for r in episode_records]),
            "mean_abs_sum_fxy_n": _safe_stats([r["shear_cancellation_im"]["mean_abs_sum_fxy_n"] for r in episode_records]),
        },
    }

    # Index vs Middle contact timing & Middle dominance
    im_timing = {
        "im_fz_share_of_total": _safe_stats([r["im_fz_share_of_total"] for r in episode_records]),
        "other_fz_share_of_total": _safe_stats([r["other_fz_share_of_total"] for r in episode_records]),
        "middle_share_within_im": _safe_stats([r["middle_share_within_im"] for r in episode_records]),
        "index_share_within_im": _safe_stats([r["index_share_within_im"] for r in episode_records]),
        "onset_lag_idx_minus_mid_s": _safe_stats([r["onset_lag_idx_minus_mid_s"] for r in episode_records]),
        "peak_lag_idx_minus_mid_s": _safe_stats([r["peak_lag_idx_minus_mid_s"] for r in episode_records]),
        "im_simultaneous_overlap_frac": _safe_stats([r["im_simultaneous_overlap_frac"] for r in episode_records]),
        "middle_leads_onset_frac": round(
            float(
                np.mean(
                    [
                        1.0 if r["onset_lag_idx_minus_mid_s"] > 0.0 else 0.0
                        for r in episode_records
                        if not math.isnan(r["onset_lag_idx_minus_mid_s"])
                    ]
                )
            ),
            4,
        )
        if any(not math.isnan(r["onset_lag_idx_minus_mid_s"]) for r in episode_records)
        else None,
    }

    # Conditioning 1: Within-episode frame-level comparison (other fingers unloaded vs loaded)
    both_cond_eps = [
        r
        for r in episode_records
        if r["other_fingers_unloaded_frames"].get("n_frames", 0) >= 3
        and r["other_fingers_loaded_frames"].get("n_frames", 0) >= 3
    ]
    within_episode_conditioning = {
        "n_episodes_with_both_states_ge_3_frames": len(both_cond_eps),
        "other_unloaded": {
            "index_mean_fz_n": _safe_stats([r["other_fingers_unloaded_frames"]["index_mean_fz_n"] for r in both_cond_eps]),
            "middle_mean_fz_n": _safe_stats([r["other_fingers_unloaded_frames"]["middle_mean_fz_n"] for r in both_cond_eps]),
            "index_mean_fxy_n": _safe_stats([r["other_fingers_unloaded_frames"]["index_mean_fxy_n"] for r in both_cond_eps]),
            "middle_mean_fxy_n": _safe_stats([r["other_fingers_unloaded_frames"]["middle_mean_fxy_n"] for r in both_cond_eps]),
            "index_mean_fx_signed_n": _safe_stats([r["other_fingers_unloaded_frames"]["index_mean_fx_signed_n"] for r in both_cond_eps]),
            "middle_mean_fx_signed_n": _safe_stats([r["other_fingers_unloaded_frames"]["middle_mean_fx_signed_n"] for r in both_cond_eps]),
            "index_shear_ratio": _safe_stats([r["other_fingers_unloaded_frames"]["index_shear_ratio"] for r in both_cond_eps]),
            "middle_shear_ratio": _safe_stats([r["other_fingers_unloaded_frames"]["middle_shear_ratio"] for r in both_cond_eps]),
            "middle_fz_share_within_im": _safe_stats([r["other_fingers_unloaded_frames"]["middle_fz_share_within_im"] for r in both_cond_eps]),
        },
        "other_loaded": {
            "index_mean_fz_n": _safe_stats([r["other_fingers_loaded_frames"]["index_mean_fz_n"] for r in both_cond_eps]),
            "middle_mean_fz_n": _safe_stats([r["other_fingers_loaded_frames"]["middle_mean_fz_n"] for r in both_cond_eps]),
            "index_mean_fxy_n": _safe_stats([r["other_fingers_loaded_frames"]["index_mean_fxy_n"] for r in both_cond_eps]),
            "middle_mean_fxy_n": _safe_stats([r["other_fingers_loaded_frames"]["middle_mean_fxy_n"] for r in both_cond_eps]),
            "index_mean_fx_signed_n": _safe_stats([r["other_fingers_loaded_frames"]["index_mean_fx_signed_n"] for r in both_cond_eps]),
            "middle_mean_fx_signed_n": _safe_stats([r["other_fingers_loaded_frames"]["middle_mean_fx_signed_n"] for r in both_cond_eps]),
            "index_shear_ratio": _safe_stats([r["other_fingers_loaded_frames"]["index_shear_ratio"] for r in both_cond_eps]),
            "middle_shear_ratio": _safe_stats([r["other_fingers_loaded_frames"]["middle_shear_ratio"] for r in both_cond_eps]),
            "middle_fz_share_within_im": _safe_stats([r["other_fingers_loaded_frames"]["middle_fz_share_within_im"] for r in both_cond_eps]),
        },
    }

    # Conditioning 2: Episode-level stratification by other-finger normal-force share
    other_shares = np.asarray([r["other_fz_share_of_total"] for r in episode_records], dtype=np.float64)
    q25_other = float(np.percentile(other_shares, 25))
    q75_other = float(np.percentile(other_shares, 75))
    low_other = [r for r in episode_records if r["other_fz_share_of_total"] <= q25_other]
    high_other = [r for r in episode_records if r["other_fz_share_of_total"] >= q75_other]

    def _group_im_metrics(grp: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        return {
            "n_episodes": len(grp),
            "other_fz_share": _safe_stats([r["other_fz_share_of_total"] for r in grp]),
            "index_peak_fz_n": _safe_stats([r["per_sensor"]["Index-Tip"]["peak_fz_n"] for r in grp]),
            "middle_peak_fz_n": _safe_stats([r["per_sensor"]["Middle-Tip"]["peak_fz_n"] for r in grp]),
            "im_peak_fz_n": _safe_stats([r["peak_im_fz_n"] for r in grp]),
            "index_mean_fx_signed_n": _safe_stats([r["per_sensor"]["Index-Tip"]["mean_fx_signed_n"] for r in grp]),
            "middle_mean_fx_signed_n": _safe_stats([r["per_sensor"]["Middle-Tip"]["mean_fx_signed_n"] for r in grp]),
            "index_mean_fxy_n": _safe_stats([r["per_sensor"]["Index-Tip"]["mean_fxy_mag_n"] for r in grp]),
            "middle_mean_fxy_n": _safe_stats([r["per_sensor"]["Middle-Tip"]["mean_fxy_mag_n"] for r in grp]),
            "index_shear_ratio": _safe_stats([r["per_sensor"]["Index-Tip"]["shear_to_normal_ratio"] for r in grp]),
            "middle_shear_ratio": _safe_stats([r["per_sensor"]["Middle-Tip"]["shear_to_normal_ratio"] for r in grp]),
            "middle_share_within_im": _safe_stats([r["middle_share_within_im"] for r in grp]),
            "im_fx_cancellation_frac": _safe_stats([r["shear_cancellation_im"]["fx_cancellation_frac"] for r in grp]),
            "f4_fx_cancellation_frac": _safe_stats([r["shear_cancellation_4f"]["fx_cancellation_frac"] for r in grp]),
            "onset_lag_idx_minus_mid_s": _safe_stats([r["onset_lag_idx_minus_mid_s"] for r in grp]),
        }

    # Conditioning 3: Episodes with Thumb-Tip present vs Thumb-Tip absent (if any exist)
    with_thumb = [r for r in episode_records if r["has_thumb"]]
    without_thumb = [r for r in episode_records if not r["has_thumb"]]

    # Per-class breakdown
    per_class: Dict[str, Any] = {}
    for cls in sorted({str(r["joint_class"]) for r in episode_records}):
        c_recs = [r for r in episode_records if str(r["joint_class"]) == cls]
        per_class[cls] = _group_im_metrics(c_recs)

    other_sensors_present = sorted(
        {sn for r in episode_records for sn in r.get("other_finger_names", [])}
    )

    return {
        "n_episodes_analyzed": len(episode_records),
        "n_native_2f_episodes_available": 0,
        "other_sensors_present_in_analyzed_splits": other_sensors_present,
        "n_thumb_episodes_in_analyzed_splits": len(with_thumb),
        "by_split_bucket": {
            b: sum(1 for r in episode_records if r.get("split_bucket") == b)
            for b in sorted({str(r.get("split_bucket", "")) for r in episode_records})
        },
        "finger_configs": {
            "/".join(cfg): sum(1 for r in episode_records if tuple(r["finger_names"]) == cfg)
            for cfg in sorted({tuple(r["finger_names"]) for r in episode_records})
        },
        "per_sensor": per_sensor_summary,
        "shear_cancellation": shear_summary,
        "index_middle_timing_and_dominance": im_timing,
        "within_episode_other_finger_conditioning": within_episode_conditioning,
        "across_episode_other_load_quartiles": {
            "q25_other_fz_share_threshold": round(q25_other, 4),
            "q75_other_fz_share_threshold": round(q75_other, 4),
            "low_other_load_q1": _group_im_metrics(low_other),
            "high_other_load_q4": _group_im_metrics(high_other),
        },
        "thumb_presence_comparison": {
            "with_thumb": _group_im_metrics(with_thumb) if with_thumb else {"n_episodes": 0},
            "without_thumb": _group_im_metrics(without_thumb) if without_thumb else {"n_episodes": 0},
        },
        "per_class": per_class,
        "epistemic_limits": {
            "real_native_2f_episodes": 0,
            "what_can_be_concluded_now": [
                "Exact within-4F per-sensor force share, Middle dominance, and Index/Middle onset lead/lag.",
                "Combined mounting-geometry and biomechanical signed vs absolute tangential shear cancellation across 4F vs I+M local sensor frames.",
                (
                    f"How Index-Tip and Middle-Tip force, signed shear, and shear-to-normal ratio shift "
                    f"inside 4F pinches when {'/'.join(other_sensors_present) or 'other fingers'} "
                    f"are loaded vs unloaded ({len(with_thumb)} Thumb-Tip episodes present in analyzed splits)."
                ),
            ],
            "what_cannot_be_concluded_until_native_2f_arrives": [
                "True native-2F vs derived-2F distribution shift (KS, Wasserstein-1, domain classifier AUC).",
                "Biomechanical posture change when YC holds bread using only Index+Middle without Ring/Little support or with an uninstrumented opposing Thumb.",
                "Device-level calibration, dome mounting, and baseline offset differences on YC's separate MacBook 2-sensor board.",
                "Whether models trained on 4F+derived-2F generalize without domain adaptation to real native_2f bread & negative pinches.",
            ],
        },
    }


# ---------------------------------------------------------------------------
# 4. Native-vs-Derived 2F Matched Feature Extraction & Domain Shift Comparison
# ---------------------------------------------------------------------------


def extract_matched_2f_features(
    timestamps_s: np.ndarray,
    tactile_taxels: np.ndarray,
    resultant_wrench: np.ndarray,
    finger_names: Sequence[str],
    *,
    apply_defences: bool = True,
    ctx: str = "",
) -> Dict[str, float]:
    """Extract matched ``Index-Tip`` + ``Middle-Tip`` features strictly by sensor name.

    Works identically on native 2F recordings and derived-from-4F 2F recordings (even if
    sensor order is shuffled).
    """
    keyed = key_recording_arrays_by_sensor_name(
        timestamps_s=timestamps_s,
        tactile_taxels=tactile_taxels,
        resultant_wrench=resultant_wrench,
        finger_names=finger_names,
        select_names=CANONICAL_2F_SENSOR_NAMES,
        require_index_middle=True,
        ctx=ctx,
    )
    ts = keyed["timestamps_s"]
    tax = keyed["tactile_taxels"]
    wr = keyed["resultant_wrench"]
    names = keyed["sensor_names"]  # guaranteed ["Index-Tip", "Middle-Tip"]

    if apply_defences:
        ts, tax, wr, _, _ = apply_shortcut_defences(ts, tax, wr)

    ep = extract_episode_tensors(ts, tax, wr, None, finger_names=names)
    summary = ep.summary

    fz_i = np.maximum(wr[:, 0, 2], 0.0)
    fz_m = np.maximum(wr[:, 1, 2], 0.0)
    fx_i, fy_i = wr[:, 0, 0], wr[:, 0, 1]
    fx_m, fy_m = wr[:, 1, 0], wr[:, 1, 1]
    fxy_i = np.sqrt(fx_i ** 2 + fy_i ** 2)
    fxy_m = np.sqrt(fx_m ** 2 + fy_m ** 2)

    im_sum = float(np.sum(fz_i) + np.sum(fz_m)) + 1e-9
    vec_fxy = np.sqrt((fx_i + fx_m) ** 2 + (fy_i + fy_m) ** 2)
    abs_fxy = fxy_i + fxy_m

    idx_act = fz_i >= 0.35
    mid_act = fz_m >= 0.35
    t_on_i = float(ts[np.flatnonzero(idx_act)[0]]) if np.any(idx_act) else 0.0
    t_on_m = float(ts[np.flatnonzero(mid_act)[0]]) if np.any(mid_act) else 0.0

    feats: Dict[str, float] = {
        "index_peak_fz_n": float(np.max(fz_i)),
        "middle_peak_fz_n": float(np.max(fz_m)),
        "index_mean_fz_n": float(np.mean(fz_i)),
        "middle_mean_fz_n": float(np.mean(fz_m)),
        "im_peak_fz_n": float(np.max(fz_i + fz_m)),
        "middle_fz_share_within_im": float(np.sum(fz_m) / im_sum),
        "index_mean_fx_signed_n": float(np.mean(fx_i)),
        "middle_mean_fx_signed_n": float(np.mean(fx_m)),
        "index_mean_fy_signed_n": float(np.mean(fy_i)),
        "middle_mean_fy_signed_n": float(np.mean(fy_m)),
        "index_mean_fxy_n": float(np.mean(fxy_i)),
        "middle_mean_fxy_n": float(np.mean(fxy_m)),
        "index_shear_ratio": (
            float(np.sum(fxy_i[idx_act]) / np.sum(fz_i[idx_act]))
            if (np.any(idx_act) and float(np.sum(fz_i[idx_act])) >= 0.5)
            else 0.0
        ),
        "middle_shear_ratio": (
            float(np.sum(fxy_m[mid_act]) / np.sum(fz_m[mid_act]))
            if (np.any(mid_act) and float(np.sum(fz_m[mid_act])) >= 0.5)
            else 0.0
        ),
        "im_fxy_cancellation_frac": float(1.0 - np.sum(vec_fxy) / (np.sum(abs_fxy) + 1e-9)),
        "im_fx_cancellation_frac": float(
            1.0 - np.sum(np.abs(fx_i + fx_m)) / (np.sum(np.abs(fx_i) + np.abs(fx_m)) + 1e-9)
        ),
        "onset_lag_idx_minus_mid_s": float(t_on_i - t_on_m),
        "index_active_taxel_peak_frac": float(np.max((tax[:, 0, :, 2] >= 3).mean(axis=1))),
        "middle_active_taxel_peak_frac": float(np.max((tax[:, 1, :, 2] >= 3).mean(axis=1))),
        "duration_s": float(ts[-1] - ts[0]) if ts.size >= 2 else 0.0,
    }

    # Include canonical TacNetV2 physics summary scalars (strictly numeric)
    for k in (
        "peak_kpa_per_n",
        "peak_compliance_mm2_per_n",
        "early_compliance_mm2_per_n",
        "hysteresis_pct",
        "relax_pct",
        "shear_ratio_mu_mean",
        "shear_ratio_mu_max",
        "crackle_drops_mean",
        "taxel_cv_mean",
        "spatial_roughness_mean",
    ):
        if k in summary and isinstance(summary[k], (int, float)) and math.isfinite(float(summary[k])):
            feats[f"phys_{k}"] = float(summary[k])
        else:
            feats[f"phys_{k}"] = 0.0

    return feats


def _ks_stat_1d(a: np.ndarray, b: np.ndarray) -> float:
    a_s = np.sort(np.asarray(a, dtype=np.float64))
    b_s = np.sort(np.asarray(b, dtype=np.float64))
    if a_s.size == 0 or b_s.size == 0:
        return float("nan")
    grid = np.concatenate([a_s, b_s])
    cdf_a = np.searchsorted(a_s, grid, side="right") / float(a_s.size)
    cdf_b = np.searchsorted(b_s, grid, side="right") / float(b_s.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    a_s = np.sort(np.asarray(a, dtype=np.float64))
    b_s = np.sort(np.asarray(b, dtype=np.float64))
    if a_s.size == 0 or b_s.size == 0:
        return float("nan")
    all_vals = np.sort(np.concatenate([a_s, b_s]))
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    mids = all_vals[:-1]
    cdf_a = np.searchsorted(a_s, mids, side="right") / float(a_s.size)
    cdf_b = np.searchsorted(b_s, mids, side="right") / float(b_s.size)
    return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 0.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = math.sqrt(((a.size - 1) * va + (b.size - 1) * vb) / max(1, a.size + b.size - 2))
    if pooled < 1e-12:
        return 0.0
    return float((float(np.mean(a)) - float(np.mean(b))) / pooled)


def _evaluate_domain_subset(
    native_rows: Sequence[Mapping[str, Any]],
    derived_rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    *,
    max_folds: int = 5,
    min_specimens_per_domain: int = DEFAULT_MIN_SPECIMENS_FOR_DOMAIN_AUC,
    min_episodes_per_domain: int = DEFAULT_MIN_EPISODES_FOR_DOMAIN_AUC,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute feature distribution distances & specimen-grouped domain classifier AUC."""
    n_nat = len(native_rows)
    n_der = len(derived_rows)
    nat_specs = sorted({str(r["physical_specimen_id"]) for r in native_rows})
    der_specs = sorted({str(r["physical_specimen_id"]) for r in derived_rows})

    if n_nat == 0 or n_der == 0:
        return {
            "n_native": n_nat,
            "n_derived": n_der,
            "n_native_specimens": len(nat_specs),
            "n_derived_specimens": len(der_specs),
            "status": "insufficient_data",
            "per_feature_distances": {},
            "domain_classifier": {"status": "insufficient_data"},
        }

    x_nat = np.asarray([[float(r["features"][f]) for f in feature_names] for r in native_rows], dtype=np.float64)
    x_der = np.asarray([[float(r["features"][f]) for f in feature_names] for r in derived_rows], dtype=np.float64)
    x_nat = np.nan_to_num(x_nat, nan=0.0, posinf=0.0, neginf=0.0)
    x_der = np.nan_to_num(x_der, nan=0.0, posinf=0.0, neginf=0.0)

    per_feat: Dict[str, Dict[str, float]] = {}
    for j, fname in enumerate(feature_names):
        a = x_nat[:, j]
        b = x_der[:, j]
        per_feat[fname] = {
            "native_mean": round(float(np.mean(a)), 4),
            "native_std": round(float(np.std(a)), 4),
            "derived_mean": round(float(np.mean(b)), 4),
            "derived_std": round(float(np.std(b)), 4),
            "ks_stat": round(_ks_stat_1d(a, b), 4),
            "wasserstein_1": round(_wasserstein_1d(a, b), 4),
            "cohens_d": round(_cohens_d(a, b), 4),
        }

    top_shifted = sorted(
        per_feat.items(),
        key=lambda kv: (kv[1]["ks_stat"], abs(kv[1]["cohens_d"])),
        reverse=True,
    )[:10]

    # Specimen-grouped CV domain classifier (y=1 native_2f, y=0 derived_2f_from_4f)
    X = np.vstack([x_nat, x_der])
    y = np.concatenate([np.ones(n_nat, dtype=np.int64), np.zeros(n_der, dtype=np.int64)])
    groups = [f"native::{r['physical_specimen_id']}" for r in native_rows] + [
        f"derived::{r['physical_specimen_id']}" for r in derived_rows
    ]
    n_folds = min(int(max_folds), len(nat_specs), len(der_specs))
    domain_clf: Dict[str, Any]
    if (
        len(nat_specs) < int(min_specimens_per_domain)
        or len(der_specs) < int(min_specimens_per_domain)
        or n_nat < int(min_episodes_per_domain)
        or n_der < int(min_episodes_per_domain)
        or n_folds < 2
    ):
        domain_clf = {
            "status": "below_minimum_n_guard",
            "min_specimens_per_domain": int(min_specimens_per_domain),
            "min_episodes_per_domain": int(min_episodes_per_domain),
            "n_native_specimens": len(nat_specs),
            "n_derived_specimens": len(der_specs),
            "n_native_episodes": n_nat,
            "n_derived_episodes": n_der,
            "logreg_roc_auc": None,
            "hgbdt_roc_auc": None,
        }
    else:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
        oof_lr = np.zeros(len(y), dtype=np.float64)
        oof_gb = np.zeros(len(y), dtype=np.float64)
        for tr_idx, te_idx in cv.split(X, y, groups):
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
            lr.fit(X[tr_idx], y[tr_idx])
            oof_lr[te_idx] = lr.predict_proba(X[te_idx])[:, 1]

            gb = HistGradientBoostingClassifier(
                max_depth=4, max_iter=100, min_samples_leaf=max(2, min(10, len(tr_idx) // 10)), random_state=seed
            )
            gb.fit(X[tr_idx], y[tr_idx])
            oof_gb[te_idx] = gb.predict_proba(X[te_idx])[:, 1]

        domain_clf = {
            "status": "ok",
            "cv_strategy": f"StratifiedGroupKFold(n_splits={n_folds}, group=physical_specimen_id)",
            "min_specimens_per_domain": int(min_specimens_per_domain),
            "min_episodes_per_domain": int(min_episodes_per_domain),
            "logreg_roc_auc": round(float(roc_auc_score(y, oof_lr)), 4),
            "hgbdt_roc_auc": round(float(roc_auc_score(y, oof_gb)), 4),
        }

    return {
        "n_native": n_nat,
        "n_derived": n_der,
        "n_native_specimens": len(nat_specs),
        "n_derived_specimens": len(der_specs),
        "status": "ok",
        "mean_ks_stat": round(float(np.mean([v["ks_stat"] for v in per_feat.values()])), 4),
        "max_ks_stat": round(float(np.max([v["ks_stat"] for v in per_feat.values()])), 4),
        "top_shifted_features": [{"feature": k, **v} for k, v in top_shifted],
        "per_feature_distances": per_feat,
        "domain_classifier": domain_clf,
    }


def compare_native_vs_derived_2f(
    native_records: Sequence[Mapping[str, Any]],
    derived_records: Sequence[Mapping[str, Any]],
    *,
    max_folds: int = 5,
    min_specimens_per_domain: int = DEFAULT_MIN_SPECIMENS_FOR_DOMAIN_AUC,
    min_episodes_per_domain: int = DEFAULT_MIN_EPISODES_FOR_DOMAIN_AUC,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare matched native 2F vs derived 2F feature distributions overall and per bread class."""
    all_feat_names: List[str] = []
    for r in list(native_records) + list(derived_records):
        for k in r.get("features", {}).keys():
            if k not in all_feat_names:
                all_feat_names.append(k)
    all_feat_names.sort()

    overall = _evaluate_domain_subset(
        native_records,
        derived_records,
        all_feat_names,
        max_folds=max_folds,
        min_specimens_per_domain=min_specimens_per_domain,
        min_episodes_per_domain=min_episodes_per_domain,
        seed=seed,
    )
    classes = sorted(
        {
            str(r.get("joint_class") or r.get("ground_truth_label") or "unknown")
            for r in list(native_records) + list(derived_records)
        }
    )
    per_class: Dict[str, Any] = {}
    for cls in classes:
        nat_c = [
            r
            for r in native_records
            if str(r.get("joint_class") or r.get("ground_truth_label") or "unknown") == cls
        ]
        der_c = [
            r
            for r in derived_records
            if str(r.get("joint_class") or r.get("ground_truth_label") or "unknown") == cls
        ]
        per_class[cls] = _evaluate_domain_subset(
            nat_c,
            der_c,
            all_feat_names,
            max_folds=max_folds,
            min_specimens_per_domain=min_specimens_per_domain,
            min_episodes_per_domain=min_episodes_per_domain,
            seed=seed,
        )

    return {
        "schema": "paxini_native_vs_derived_2f_comparison_v1",
        "feature_names": all_feat_names,
        "overall": overall,
        "per_class": per_class,
        "confounding_and_control_plan": {
            "confounders": [
                "YC's native_2f device vs WS-D glove_win_02 differ simultaneously in hardware device, calibration/mounting, collection date, and operator — not just 2F vs 4F grip mechanics.",
            ],
            "disentangling_control": (
                "Collect a paired '2F grip on the 4F glove' control (same 4F glove, same calibration/date, "
                "same operator: pinch bread using ONLY Index-Tip + Middle-Tip with Ring/Little held clear "
                "vs normal 4F grip on matched specimens) to separate pure 2F-vs-4F grip biomechanics shift "
                "from device/operator/date shift."
            ),
        },
        "decision_thresholds": {
            "domain_auc_low_shift_lt": 0.65,
            "domain_auc_moderate_shift_065_080": [0.65, 0.80],
            "domain_auc_high_shift_ge": 0.80,
            "min_specimens_per_domain": int(min_specimens_per_domain),
            "min_episodes_per_domain": int(min_episodes_per_domain),
            "interpretation": (
                "AUC < 0.65: derived 2F is close to native 2F; "
                "0.65-0.80: moderate domain shift (co-train paired 4F+derived-2F+native-2F with specimen grouping); "
                ">= 0.80: strong domain shift (requires native-2F fine-tuning / domain-invariant feature normalization; "
                "run the '2F grip on the 4F glove' control to attribute shift between grip vs device/operator/date)."
            ),
        },
    }
