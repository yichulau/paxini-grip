"""scikit-learn baseline: freshness class (fresh / day_old / stale) and a
1-5 firmness grade, from the standard panel (TPA + stress relaxation).

Trained on mock data until real baker data arrives — retrain with
``paxini-grip train --data data/sessions/features_panel.csv`` once you have it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .bread_model import BREAD_TYPE_FACTOR, SampleSpec, make_spot_params
from .config import FRESHNESS_CLASSES, freshness_from_age

FEATURES: List[str] = [
    "tpa_f25", "tpa_modulus_n_mm", "tpa_hardness", "tpa_hardness2", "tpa_springiness",
    "tpa_cohesiveness", "tpa_chewiness", "tpa_resilience",
    "relax_f0", "relax_pct", "relax_tau_s",
]
# Camera features fused into the same classifier when present (vision.py).
VISION_FEATURES: List[str] = [
    "vis_L", "vis_a", "vis_b", "vis_browning_index", "vis_cell_area_mm2", "vis_cell_area_cv",
    "vis_porosity", "vis_aspect",
]
# Squeeze test on the gripper (board 2)
GRIP_FEATURES: List[str] = ["squeeze_stiffness_n_mm", "squeeze_deform_mm", "squeeze_relax_pct"]

# Mock baker firmness grade from the true mean F25 per fingertip (N).
GRADE_EDGES = [1.0, 1.6, 2.3, 3.0]  # -> 1 very soft, 2 soft, 3 medium, 4 firm, 5 very firm


def grade_from_f25(f25: float) -> int:
    return int(np.searchsorted(GRADE_EDGES, f25) + 1)


def _mock_rating(spec: SampleSpec, rng: np.random.Generator) -> int:
    p = make_spot_params(spec, np.random.default_rng(spec.seed))
    g = grade_from_f25(float(np.mean([q.f25 for q in p])))
    if rng.random() < 0.12:  # bakers disagree sometimes
        g = int(np.clip(g + rng.choice([-1, 1]), 1, 5))
    return g


def generate_mock_dataset(n: int = 240, seed: int = 0, out_dir: Optional[str] = None,
                          progress: bool = False, vision: bool = True, squeeze: bool = True) -> pd.DataFrame:
    """Simulate ``n`` samples through the full panel and return one row each."""
    from .session import Session, meta_from_spec, panel_features

    rng = np.random.default_rng(seed)
    types = list(BREAD_TYPE_FACTOR)
    rows = []
    for k in range(n):
        spec = SampleSpec(
            sample_id=f"mock-{k:04d}",
            bread_type=str(rng.choice(types)),
            age_h=float(rng.uniform(*[(0, 24), (24, 48), (48, 120)][k % 3])),  # balanced classes
            uniformity=float(rng.uniform(0.4, 1.0)),
            surface_mm=float(rng.uniform(30, 45)),
            seed=int(rng.integers(1 << 30)),
        )
        rating = _mock_rating(spec, rng)
        meta = meta_from_spec(spec, baker_rating=rating)
        sess = Session.mock(spec, out_dir=out_dir or "data/sessions", save=out_dir is not None)
        feats = panel_features(sess.run_panel(meta))
        if vision:
            from .vision import MockCamera, analyse
            cam = MockCamera(spec)
            fr = cam.grab()
            feats.update(analyse(fr.top, fr.slice, cam.mm_per_px))
        if squeeze:
            from .gripper import MockGripper, squeeze_features
            feats.update(squeeze_features(MockGripper(spec).squeeze()))
        extra = [f for f in VISION_FEATURES * vision + GRIP_FEATURES * squeeze]
        rows.append({"sample_id": spec.sample_id, "bread_type": spec.bread_type, "age_h": spec.age_h,
                     "uniformity_true": spec.uniformity, "baker_rating": rating,
                     "freshness": freshness_from_age(spec.age_h), **{f: feats.get(f, np.nan) for f in FEATURES + extra}})
        if progress and (k + 1) % 20 == 0:
            print(f"  simulated {k + 1}/{n}")
    return pd.DataFrame(rows)


def _pipe(seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, class_weight="balanced"))


def train(df: pd.DataFrame, seed: int = 0, cv: int = 5) -> Dict:
    """Fit both models; returns a bundle with CV metrics."""
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    if "freshness" not in df.columns:
        df = df[df["age_h"].notna()]  # real data: rows without a known age can't be labelled
        df = df.assign(freshness=[freshness_from_age(a) for a in df["age_h"]])
    cols = FEATURES + [f for f in VISION_FEATURES + GRIP_FEATURES if f in df.columns and df[f].notna().any()]
    X = df[cols].to_numpy(dtype=float)
    bundle: Dict = {"features": cols, "metrics": {}}
    targets = {"freshness": df["freshness"].astype(str).to_numpy()}
    if "baker_rating" in df.columns and df["baker_rating"].notna().all():
        targets["grade"] = df["baker_rating"].astype(int).to_numpy()
    for name, y in targets.items():
        n_splits = int(min(cv, pd.Series(y).value_counts().min()))
        model = _pipe(seed)
        if n_splits >= 2:
            pred = cross_val_predict(model, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed))
            labels = FRESHNESS_CLASSES if name == "freshness" else sorted(set(y))
            bundle["metrics"][name] = {
                "cv_accuracy": float((pred == y).mean()),
                "within_one": float((np.abs(pred.astype(int) - y) <= 1).mean()) if name == "grade" else None,
                "labels": [str(l) for l in labels],
                "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
                "n": int(len(y)),
            }
        model.fit(X, y)
        rf = model.steps[-1][1]
        bundle["metrics"].setdefault(name, {})["importances"] = dict(
            sorted(zip(cols, map(float, rf.feature_importances_)), key=lambda kv: -kv[1]))
        bundle[name] = model
    return bundle


def save(bundle: Dict, path: str | Path):
    import joblib

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p)
    p.with_suffix(".metrics.json").write_text(json.dumps(bundle["metrics"], indent=2))


def load(path: str | Path) -> Dict:
    import joblib

    return joblib.load(path)


def predict(bundle: Dict, feats: Dict[str, float]) -> Dict:
    x = np.array([[feats.get(f, np.nan) for f in bundle["features"]]], dtype=float)
    out: Dict = {}
    m = bundle["freshness"]
    out["freshness"] = str(m.predict(x)[0])
    out["freshness_proba"] = {str(c): float(p) for c, p in zip(m.classes_, m.predict_proba(x)[0])}
    if "grade" in bundle:
        out["grade"] = int(bundle["grade"].predict(x)[0])
    return out
