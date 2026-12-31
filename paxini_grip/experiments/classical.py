"""WS-D3 Fast Classical Mechanical Baselines & 4F-to-2F Transfer Ablation.

Provides CPU-native scikit-learn baselines operating on deterministic mechanical & spatial
features extracted by `paxini_grip.blind_classifier.extract_episode_tensors`:
  - `logreg_l2`: Standardized L2 multinomial Logistic Regression
  - `random_forest`: Balanced Random Forest (300 trees)
  - `extra_trees`: Balanced Extra-Trees ensemble (300 trees)
  - `hist_gbdt`: Balanced Histogram Gradient Boosted Trees (`HistGradientBoostingClassifier`)

Every model implements the same `.predict(ep: EpisodeTensors) -> BlindPrediction` interface
as `TacNetV2`, including a standardized-space Mahalanobis OOD score, so all models are
evaluated apples-to-apples through `paxini_grip.experiments.metrics.evaluate_model_on_episodes`
across `4f`, `sim_2f_strongest`, `sim_2f_index_middle`, and `real_2f`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from paxini_grip.blind_classifier import (
    PHYS_FEATURE_DIM,
    PHYS_FEATURE_NAMES,
    SEQ_CHANNEL_NAMES,
    BlindPrediction,
    EpisodeTensors,
    extract_episode_tensors,
)
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    EXTRA_PHYS_DIM,
)

from .fingerprint import EpisodeRecord
from .metrics import (
    ALL_FINGER_VIEWS,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    slice_episode_for_finger_view,
)

EXTRA_PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    "spatial_pressure_entropy",         # 28
    "spatial_top5_taxel_share",         # 29
    "spatial_top15_taxel_share",        # 30
    "spatial_active_frac_peak",         # 31
    "spatial_active_frac_load",         # 32
    "spatial_active_frac_release",      # 33
    "spatial_hysteresis_l1",            # 34
    "spatial_crackle_map_mean",         # 35
    "spatial_crackle_map_max",          # 36
    "spatial_shear_map_mean",           # 37
    "spatial_cross_finger_disagree",    # 38
    "spatial_finger_force_dominance",   # 39
)

PHYS_40_FEATURE_NAMES: Tuple[str, ...] = PHYS_FEATURE_NAMES + EXTRA_PHYS_FEATURE_NAMES

SUMMARY_MAGNITUDE_FEATURE_NAMES: Tuple[str, ...] = (
    "peak_fz_n",
    "active_taxels_peak",
    "contact_area_peak_mm2",
    "peak_kpa_abs",
)

SEQ_STAT_SUFFIXES: Tuple[str, ...] = ("mean", "std", "q25", "q75", "max", "load_rel_diff")
SEQ_STAT_FEATURE_NAMES: Tuple[str, ...] = tuple(
    f"seq_{ch}_{stat}" for ch in SEQ_CHANNEL_NAMES for stat in SEQ_STAT_SUFFIXES
)

FEATURE_SET_PHYS_28 = "phys_28"
FEATURE_SET_PHYS_40 = "phys_40"
FEATURE_SET_PHYS_40_PLUS_SEQ = "phys_40_plus_seq"

VALID_FEATURE_SETS: Tuple[str, ...] = (
    FEATURE_SET_PHYS_28,
    FEATURE_SET_PHYS_40,
    FEATURE_SET_PHYS_40_PLUS_SEQ,
)

MODEL_FAMILY_LOGREG = "classical_logreg_l2"
MODEL_FAMILY_RF = "classical_random_forest"
MODEL_FAMILY_ET = "classical_extra_trees"
MODEL_FAMILY_HGBDT = "classical_hist_gbdt"

DEFAULT_CLASSICAL_MODELS: Tuple[str, ...] = (
    MODEL_FAMILY_HGBDT,
    MODEL_FAMILY_RF,
    MODEL_FAMILY_ET,
    MODEL_FAMILY_LOGREG,
)

REGIME_TRAIN_4F_ONLY = "train_4f_only"
REGIME_TRAIN_MULTIVIEW = "train_multiview_4f_2f"
REGIME_TRAIN_SIM2F_IDX_MID = "train_sim2f_index_middle_only"


def feature_names_for_set(feature_set: str = FEATURE_SET_PHYS_40) -> Tuple[str, ...]:
    if feature_set == FEATURE_SET_PHYS_28:
        return PHYS_FEATURE_NAMES
    if feature_set == FEATURE_SET_PHYS_40:
        return PHYS_40_FEATURE_NAMES
    if feature_set == FEATURE_SET_PHYS_40_PLUS_SEQ:
        return PHYS_40_FEATURE_NAMES + SUMMARY_MAGNITUDE_FEATURE_NAMES + SEQ_STAT_FEATURE_NAMES
    raise ValueError(f"Unknown feature_set {feature_set!r}; expected one of {VALID_FEATURE_SETS}")


def extract_mechanical_feature_vector(
    ep: EpisodeTensors,
    *,
    feature_set: str = FEATURE_SET_PHYS_40,
) -> np.ndarray:
    """Convert `EpisodeTensors` into a fixed-length finite float32 mechanical feature vector."""
    xp = np.nan_to_num(
        np.asarray(ep.x_phys, dtype=np.float32).reshape(PHYS_FEATURE_DIM),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if feature_set == FEATURE_SET_PHYS_28:
        return xp

    if ep.x_extra_phys is not None:
        xex = np.nan_to_num(
            np.asarray(ep.x_extra_phys, dtype=np.float32).reshape(EXTRA_PHYS_DIM),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    else:
        xex = np.zeros((EXTRA_PHYS_DIM,), dtype=np.float32)

    p40 = np.concatenate([xp, xex], axis=0)
    if feature_set == FEATURE_SET_PHYS_40:
        return p40

    if feature_set != FEATURE_SET_PHYS_40_PLUS_SEQ:
        raise ValueError(f"Unknown feature_set {feature_set!r}")

    # 4 absolute contact-magnitude scalars derived from peak Fz & compliance/kPa-per-N
    peak_fz = float(ep.peak_fz_n)
    act_tax = float(ep.active_taxels_peak)
    area_peak_mm2 = float(xp[1] * max(peak_fz, 0.0))  # peak_compliance_mm2_per_n * peak_fz_n
    peak_kpa_abs = float(xp[19] * max(peak_fz, 0.0))  # peak_kpa_per_n * peak_fz_n
    mag = np.array([peak_fz, act_tax, area_peak_mm2, peak_kpa_abs], dtype=np.float32)

    xs = np.nan_to_num(np.asarray(ep.x_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    half = xs.shape[1] // 2
    seq_stats: List[float] = []
    for ci in range(xs.shape[0]):
        row = xs[ci]
        seq_stats.extend(
            [
                float(np.mean(row)),
                float(np.std(row)),
                float(np.percentile(row, 25)),
                float(np.percentile(row, 75)),
                float(np.max(row)),
                float(np.mean(row[:half]) - np.mean(row[half:])),
            ]
        )
    out = np.concatenate([p40, mag, np.asarray(seq_stats, dtype=np.float32)], axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class EpisodeTensorCache:
    """In-memory cache of extracted `EpisodeTensors` per `(episode_id, finger_view)`."""

    tensors_by_key: Dict[Tuple[str, str], EpisodeTensors]
    episodes_by_id: Dict[str, EpisodeRecord]

    def get(self, ep: EpisodeRecord, view: str) -> Optional[EpisodeTensors]:
        return self.tensors_by_key.get((ep.episode_id, view))

    def build_matrix(
        self,
        episodes: Sequence[EpisodeRecord],
        views: Sequence[str],
        *,
        feature_set: str = FEATURE_SET_PHYS_40,
        feature_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, List[str], List[EpisodeRecord], List[str]]:
        """Assemble `(X, y_labels, matched_episodes, matched_views)` across requested views."""
        xs: List[np.ndarray] = []
        ys: List[str] = []
        eps_out: List[EpisodeRecord] = []
        views_out: List[str] = []
        for ep in episodes:
            for v in views:
                t = self.tensors_by_key.get((ep.episode_id, v))
                if t is None:
                    continue
                vec = extract_mechanical_feature_vector(t, feature_set=feature_set)
                if feature_indices is not None:
                    vec = vec[list(feature_indices)]
                xs.append(vec)
                ys.append(ep.joint_label)
                eps_out.append(ep)
                views_out.append(v)
        if not xs:
            dim = (
                len(feature_indices)
                if feature_indices is not None
                else len(feature_names_for_set(feature_set))
            )
            return np.zeros((0, dim), dtype=np.float32), [], [], []
        return np.stack(xs, axis=0), ys, eps_out, views_out


def build_episode_tensor_cache(
    episodes: Sequence[EpisodeRecord],
    *,
    ood_episodes: Optional[Sequence[EpisodeRecord]] = None,
    finger_views: Sequence[str] = (
        FINGER_VIEW_4F,
        FINGER_VIEW_SIM_2F_STRONGEST,
        FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
        FINGER_VIEW_REAL_2F,
    ),
) -> EpisodeTensorCache:
    """Load each episode once (reusing open ZipFile handles) and precompute `EpisodeTensors` per view."""
    import io
    import zipfile

    cache: Dict[Tuple[str, str], EpisodeTensors] = {}
    ep_map: Dict[str, EpisodeRecord] = {}
    all_eps = list(episodes) + list(ood_episodes or ())

    open_zips: Dict[str, zipfile.ZipFile] = {}
    try:
        for ep in all_eps:
            ep_map[ep.episode_id] = ep
            if not ep.npz_path and ep.source_zip and ep.npz_member:
                zf = open_zips.get(ep.source_zip)
                if zf is None:
                    zf = zipfile.ZipFile(ep.source_zip, "r")
                    open_zips[ep.source_zip] = zf
                raw = zf.read(ep.npz_member)
                with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                    ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                    tax = np.asarray(d["tactile_taxels"], dtype=np.float32)
                    wr = np.asarray(d["resultant_wrench"], dtype=np.float32)
                    met = (
                        np.asarray(d["contact_metrics"], dtype=np.float32)
                        if "contact_metrics" in d.files
                        else None
                    )
            else:
                ts, tax, wr, met = ep.load_arrays()

            for v in finger_views:
                sliced = slice_episode_for_finger_view(ts, tax, wr, met, ep.finger_names, v)
                if sliced is None:
                    continue
                s_ts, s_tax, s_wr, s_met, s_fn = sliced
                cache[(ep.episode_id, v)] = extract_episode_tensors(
                    s_ts, s_tax, s_wr, s_met, finger_names=s_fn
                )
    finally:
        for zf in open_zips.values():
            try:
                zf.close()
            except Exception:
                pass
    return EpisodeTensorCache(tensors_by_key=cache, episodes_by_id=ep_map)


def build_sklearn_estimator(
    model_family: str,
    *,
    seed: int = 42,
    hyperparameters: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Construct a deterministic CPU scikit-learn estimator + its hyperparameter dict."""
    hp = dict(hyperparameters or {})
    if model_family == MODEL_FAMILY_LOGREG:
        c_val = float(hp.get("C", 1.0))
        max_iter = int(hp.get("max_iter", 2000))
        lr_kwargs: Dict[str, Any] = {
            "max_iter": max_iter,
            "class_weight": "balanced",
            "random_state": seed,
        }
        # Avoid sklearn >=1.10 FutureWarning when using default regularization strength (C=1.0 / alpha=1.0)
        if abs(c_val - 1.0) > 1e-12:
            import inspect
            sig_params = inspect.signature(LogisticRegression).parameters
            if "alpha" in sig_params:
                lr_kwargs["alpha"] = 1.0 / max(c_val, 1e-9)
            else:
                lr_kwargs["C"] = c_val
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**lr_kwargs)),
            ]
        )
        return est, {"C": c_val, "max_iter": max_iter, "class_weight": "balanced"}

    if model_family == MODEL_FAMILY_RF:
        n_est = int(hp.get("n_estimators", 300))
        min_leaf = int(hp.get("min_samples_leaf", 2))
        est = RandomForestClassifier(
            n_estimators=n_est,
            min_samples_leaf=min_leaf,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        return est, {
            "n_estimators": n_est,
            "min_samples_leaf": min_leaf,
            "class_weight": "balanced_subsample",
        }

    if model_family == MODEL_FAMILY_ET:
        n_est = int(hp.get("n_estimators", 300))
        min_leaf = int(hp.get("min_samples_leaf", 2))
        est = ExtraTreesClassifier(
            n_estimators=n_est,
            min_samples_leaf=min_leaf,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        return est, {
            "n_estimators": n_est,
            "min_samples_leaf": min_leaf,
            "class_weight": "balanced_subsample",
        }

    if model_family == MODEL_FAMILY_HGBDT:
        max_iter = int(hp.get("max_iter", 250))
        max_depth = int(hp.get("max_depth", 6))
        lr = float(hp.get("learning_rate", 0.06))
        l2 = float(hp.get("l2_regularization", 1.0))
        est = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=lr,
            l2_regularization=l2,
            class_weight="balanced",
            random_state=seed,
        )
        return est, {
            "max_iter": max_iter,
            "max_depth": max_depth,
            "learning_rate": lr,
            "l2_regularization": l2,
            "class_weight": "balanced",
        }

    raise ValueError(
        f"Unknown classical model_family {model_family!r}; expected one of {DEFAULT_CLASSICAL_MODELS}"
    )


class ClassicalTactileModel:
    """Drop-in `.predict(EpisodeTensors) -> BlindPrediction` wrapper around sklearn models."""

    def __init__(
        self,
        *,
        estimator: Any,
        model_family: str,
        class_names: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
        feature_set: str = FEATURE_SET_PHYS_40,
        feature_indices: Optional[Sequence[int]] = None,
        hyperparameters: Optional[Mapping[str, Any]] = None,
    ):
        self.estimator = estimator
        self.model_family = str(model_family)
        self.architecture = self.model_family
        self.schema = "paxini_classical_baseline_v1"
        self.model_generation = 6
        self.class_names: List[str] = list(class_names)
        self.feature_set = str(feature_set)
        self.feature_indices: Optional[Tuple[int, ...]] = (
            tuple(int(i) for i in feature_indices) if feature_indices is not None else None
        )
        self.hyperparameters: Dict[str, Any] = dict(hyperparameters or {})

        # Standardized feature-space Mahalanobis OOD parameters
        self._ood_mean: Optional[np.ndarray] = None
        self._ood_std: Optional[np.ndarray] = None
        self._ood_centroids: Optional[np.ndarray] = None
        self._ood_inv_cov: Optional[np.ndarray] = None
        self._ood_threshold: float = 12.0

    def _fit_ood(
        self,
        X_train: np.ndarray,
        y_train: Sequence[str],
        X_val: Optional[np.ndarray] = None,
        percentile: float = 98.0,
    ) -> None:
        X = np.asarray(X_train, dtype=np.float64)
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-6)
        Z = np.clip((X - mu) / sd, -8.0, 8.0)

        dim = Z.shape[1]
        y_arr = np.asarray(y_train)
        centroids = np.zeros((len(self.class_names), dim), dtype=np.float64)
        centered: List[np.ndarray] = []
        for ci, cname in enumerate(self.class_names):
            m = y_arr == cname
            if np.any(m):
                c_mu = Z[m].mean(axis=0)
                centroids[ci] = c_mu
                centered.append(Z[m] - c_mu)
        if centered:
            diffs = np.concatenate(centered, axis=0)
            cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
        else:
            cov = np.eye(dim, dtype=np.float64)
        shrink = 0.20 * float(np.trace(cov) / max(dim, 1) + 1e-6)
        inv_cov = np.linalg.inv(cov + shrink * np.eye(dim, dtype=np.float64))

        self._ood_mean = mu
        self._ood_std = sd
        self._ood_centroids = centroids
        self._ood_inv_cov = inv_cov

        cal_X = np.asarray(X_val, dtype=np.float64) if (X_val is not None and len(X_val) >= 10) else X
        cal_dists = np.array([self._maha_from_vec(row) for row in cal_X], dtype=np.float64)
        self._ood_threshold = float(max(np.percentile(cal_dists, percentile), 3.0)) if cal_dists.size else 12.0

    def _maha_from_vec(self, x_raw: np.ndarray) -> float:
        if self._ood_mean is None or self._ood_std is None or self._ood_centroids is None or self._ood_inv_cov is None:
            return 0.0
        z = np.clip((np.asarray(x_raw, dtype=np.float64) - self._ood_mean) / self._ood_std, -8.0, 8.0)
        diffs = z[None, :] - self._ood_centroids
        d2 = np.sum((diffs @ self._ood_inv_cov) * diffs, axis=1)
        return math.sqrt(max(float(np.min(d2)), 0.0))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Sequence[str],
        *,
        X_val: Optional[np.ndarray] = None,
    ) -> "ClassicalTactileModel":
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(list(y_train))
        self.estimator.fit(X, y)
        # Disable multi-process/threadpool dispatch for single-sample inference latency
        if hasattr(self.estimator, "n_jobs"):
            self.estimator.n_jobs = 1
        self._fit_ood(X, y_train, X_val=X_val)
        return self

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        raw_p = self.estimator.predict_proba(np.asarray(X, dtype=np.float32))
        est_classes = list(self.estimator.classes_)
        out = np.zeros((raw_p.shape[0], len(self.class_names)), dtype=np.float64)
        cls_to_col = {c: i for i, c in enumerate(self.class_names)}
        for src_col, cname in enumerate(est_classes):
            if cname in cls_to_col:
                out[:, cls_to_col[cname]] = raw_p[:, src_col]
        row_sums = out.sum(axis=1, keepdims=True)
        out = np.where(row_sums > 1e-12, out / np.maximum(row_sums, 1e-12), 1.0 / len(self.class_names))
        return out

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        vec = extract_mechanical_feature_vector(ep, feature_set=self.feature_set)
        if self.feature_indices is not None:
            vec = vec[list(self.feature_indices)]
        probs = self.predict_proba_matrix(vec[None, :])[0]
        best_idx = int(np.argmax(probs))
        best_cls = self.class_names[best_idx]
        conf = float(probs[best_idx])
        ood_d = self._maha_from_vec(vec)
        is_ood = ood_d > self._ood_threshold
        prob_map = {c: float(probs[i]) for i, c in enumerate(self.class_names)}
        return BlindPrediction(
            predicted_class=best_cls,
            display_name=DEFAULT_BAKERY_DISPLAY_NAMES.get(best_cls, best_cls),
            confidence=conf,
            probabilities=prob_map,
            is_ood=is_ood,
            ood_distance=ood_d,
            ood_threshold=self._ood_threshold,
            qa_status="UNKNOWN" if is_ood else DEFAULT_BAKERY_QA_STATUS.get(best_cls, "PASS"),
            spoken_text="",
            embedding=vec.astype(np.float32),
            summary=dict(ep.summary),
            source=self.model_family,
        )


def evaluate_model_from_cache(
    model: Any,
    episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    *,
    ood_episodes: Optional[Sequence[EpisodeRecord]] = None,
    finger_views: Sequence[str] = ALL_FINGER_VIEWS,
    split_manifest_id: str = "unspecified",
    split_status: str = "PROVISIONAL",
    split_name: str = "test",
    joint_classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
) -> Dict[str, Any]:
    """Fast equivalent of `evaluate_model_on_episodes` reusing pre-extracted `EpisodeTensors`."""
    import time
    from .metrics import EpisodePredictionSample, FIXED_2F_PAIR, compute_view_metrics
    from .splits import SPLIT_STATUS_PROVISIONAL

    preds_by_view: Dict[str, List[EpisodePredictionSample]] = {v: [] for v in finger_views}
    excluded_by_view: Dict[str, int] = {v: 0 for v in finger_views}
    ood_by_view: Dict[str, List[EpisodePredictionSample]] = {v: [] for v in finger_views}

    def _run(batch: Sequence[EpisodeRecord], target: Dict[str, List[EpisodePredictionSample]], count_excl: bool) -> None:
        if isinstance(model, ClassicalTactileModel):
            for v in finger_views:
                matched_eps: List[EpisodeRecord] = []
                matched_vecs: List[np.ndarray] = []
                matched_tens: List[EpisodeTensors] = []
                for ep in batch:
                    t = cache.get(ep, v)
                    if t is None:
                        if count_excl:
                            excluded_by_view[v] += 1
                        continue
                    vec = extract_mechanical_feature_vector(t, feature_set=model.feature_set)
                    if model.feature_indices is not None:
                        vec = vec[list(model.feature_indices)]
                    matched_eps.append(ep)
                    matched_vecs.append(vec)
                    matched_tens.append(t)
                if not matched_eps:
                    continue
                X_mat = np.stack(matched_vecs, axis=0)
                P_mat = model.predict_proba_matrix(X_mat)
                # Measure true single-sample CPU latency on up to 32 samples (n_jobs=1)
                n_probe = min(32, len(matched_tens))
                probe_lats: List[float] = []
                for pi in range(n_probe):
                    t0 = time.perf_counter()
                    _ = model.predict(matched_tens[pi])
                    probe_lats.append((time.perf_counter() - t0) * 1000.0)
                med_lat = float(np.median(probe_lats)) if probe_lats else 0.0
                for i, ep in enumerate(matched_eps):
                    probs = P_mat[i]
                    best_idx = int(np.argmax(probs))
                    best_cls = model.class_names[best_idx]
                    ood_d = model._maha_from_vec(matched_vecs[i])
                    is_ood = ood_d > model._ood_threshold
                    lat_i = probe_lats[i] if i < n_probe else med_lat
                    target[v].append(
                        EpisodePredictionSample(
                            episode_id=ep.episode_id,
                            true_joint=ep.joint_label,
                            pred_joint=best_cls,
                            probabilities={c: float(probs[ci]) for ci, c in enumerate(model.class_names)},
                            is_ood=bool(is_ood),
                            ood_distance=float(ood_d),
                            ood_threshold=float(model._ood_threshold),
                            latency_ms=lat_i,
                            finger_view=v,
                            session_id=ep.session_id,
                            device_id=ep.device_id,
                            physical_specimen_id=ep.physical_specimen_id,
                        )
                    )
            return

        for ep in batch:
            for v in finger_views:
                t = cache.get(ep, v)
                if t is None:
                    if count_excl:
                        excluded_by_view[v] += 1
                    continue
                t0 = time.perf_counter()
                pred: BlindPrediction = model.predict(t)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                target[v].append(
                    EpisodePredictionSample(
                        episode_id=ep.episode_id,
                        true_joint=ep.joint_label,
                        pred_joint=str(pred.predicted_class),
                        probabilities=dict(pred.probabilities),
                        is_ood=bool(pred.is_ood),
                        ood_distance=float(pred.ood_distance),
                        ood_threshold=float(pred.ood_threshold),
                        latency_ms=dt_ms,
                        finger_view=v,
                        session_id=ep.session_id,
                        device_id=ep.device_id,
                        physical_specimen_id=ep.physical_specimen_id,
                    )
                )

    _run(episodes, preds_by_view, count_excl=True)
    if ood_episodes:
        _run(ood_episodes, ood_by_view, count_excl=False)

    view_results: Dict[str, Any] = {}
    all_lat: List[float] = []
    for v in finger_views:
        samps = preds_by_view[v]
        all_lat.extend(s.latency_ms for s in samps)
        note = ""
        if v == FINGER_VIEW_REAL_2F and not samps:
            note = "No real 2-finger (n_fingers == 2) observations present in this split."
        elif v == FINGER_VIEW_SIM_2F_INDEX_MIDDLE:
            note = (
                f"Fixed pair {FIXED_2F_PAIR[0]}+{FIXED_2F_PAIR[1]}; "
                f"excluded {excluded_by_view[v]} episodes missing required fingers or <3F."
            )
        elif v == FINGER_VIEW_SIM_2F_STRONGEST:
            note = (
                f"Strongest-2F by peak normal force Fz; "
                f"excluded {excluded_by_view[v]} episodes with <3F."
            )
        view_results[v] = compute_view_metrics(
            samps,
            joint_classes=joint_classes,
            ood_samples=ood_by_view[v] if ood_episodes else None,
            excluded_count=excluded_by_view[v],
            note=note,
        )

    lat_summary = (
        {
            "mean_ms": round(float(np.mean(all_lat)), 4),
            "p50_ms": round(float(np.percentile(all_lat, 50)), 4),
            "p95_ms": round(float(np.percentile(all_lat, 95)), 4),
            "n_timed": len(all_lat),
        }
        if all_lat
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


def train_and_evaluate_classical_model(
    *,
    model_family: str,
    train_episodes: Sequence[EpisodeRecord],
    val_episodes: Sequence[EpisodeRecord],
    test_episodes: Sequence[EpisodeRecord],
    cache: EpisodeTensorCache,
    ood_episodes: Optional[Sequence[EpisodeRecord]] = None,
    training_regime: str = REGIME_TRAIN_4F_ONLY,
    feature_set: str = FEATURE_SET_PHYS_40,
    split_manifest_id: str = "provisional",
    split_status: str = "PROVISIONAL",
    seed: int = 42,
    hyperparameters: Optional[Mapping[str, Any]] = None,
) -> Tuple[ClassicalTactileModel, Dict[str, Any]]:
    """Train one classical baseline under `training_regime` and evaluate across all finger views."""
    if training_regime == REGIME_TRAIN_4F_ONLY:
        train_views = (FINGER_VIEW_4F,)
        val_views = (FINGER_VIEW_4F,)
    elif training_regime == REGIME_TRAIN_MULTIVIEW:
        train_views = (
            FINGER_VIEW_4F,
            FINGER_VIEW_SIM_2F_STRONGEST,
            FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
        )
        val_views = (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_INDEX_MIDDLE)
    elif training_regime == REGIME_TRAIN_SIM2F_IDX_MID:
        train_views = (FINGER_VIEW_SIM_2F_INDEX_MIDDLE,)
        val_views = (FINGER_VIEW_SIM_2F_INDEX_MIDDLE,)
    else:
        raise ValueError(f"Unknown training_regime {training_regime!r}")

    X_tr, y_tr, _, _ = cache.build_matrix(train_episodes, train_views, feature_set=feature_set)
    X_va, _, _, _ = cache.build_matrix(val_episodes, val_views, feature_set=feature_set)
    if len(y_tr) == 0:
        raise ValueError(f"Zero training samples available for regime={training_regime!r}")

    est, resolved_hp = build_sklearn_estimator(model_family, seed=seed, hyperparameters=hyperparameters)
    resolved_hp = {
        **resolved_hp,
        "training_regime": training_regime,
        "train_views": list(train_views),
        "feature_set": feature_set,
        "n_train_rows": int(X_tr.shape[0]),
        "n_features": int(X_tr.shape[1]),
    }
    model = ClassicalTactileModel(
        estimator=est,
        model_family=model_family,
        feature_set=feature_set,
        hyperparameters=resolved_hp,
    )
    model.fit(X_tr, y_tr, X_val=X_va if len(X_va) >= 10 else None)

    eval_report = evaluate_model_from_cache(
        model,
        test_episodes,
        cache,
        ood_episodes=ood_episodes,
        split_manifest_id=split_manifest_id,
        split_status=split_status,
        split_name="test",
    )
    return model, eval_report
