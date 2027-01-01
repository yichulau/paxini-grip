"""Demo model loading: Gen 5 default, drop-in challenger adapter, and Gen 5 fallback.

Gen 5 (``models/bakery_tacnet_v2.npz``) is always the default and the fallback. It is only
ever read, never written.

A challenger may be any of:

* a ``TacNetV2`` / ``TacNet91Hz`` ``.npz`` checkpoint (with its ``*_meta.json``);
* a challenger manifest ``.json`` (``schema: paxini_demo_challenger_v1``) pointing at a Python
  adapter file, e.g.::

      {"schema": "paxini_demo_challenger_v1", "name": "E-tcnn-2f",
       "adapter": "adapter.py", "factory": "load_challenger", "checkpoint": "model.pt"}

* a Python adapter file directly: ``adapter.py`` or ``adapter.py:factory``.

The adapter factory is called as ``factory(checkpoint_path_or_None, manifest_dict)`` and must
return an object with ``class_names`` (sequence of ``sku|freshness`` labels) and
``predict_proba(ep: EpisodeTensors) -> sequence of floats`` (one per class). It may also
provide ``ood_score(ep) -> (distance, threshold)``. The adapter receives the same
``EpisodeTensors`` the live runner builds for Gen 5, so it sees exactly what Gen 5 sees.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .blind_classifier import (
    DEFAULT_QA_STATUS_MAP,
    BlindPrediction,
    EpisodeTensors,
    _default_display_name,
    _default_spoken_template,
    format_spoken_reveal,
)

GEN5_SHA256 = "01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7"
GEN5_RELATIVE_PATH = Path("models/bakery_tacnet_v2.npz")
GEN5_ALIASES = frozenset({"gen5", "gen-5", "gen_5", "default", "production"})
CHALLENGER_SCHEMA = "paxini_demo_challenger_v1"
_REPO_ROOT = Path(__file__).resolve().parents[1]


class DemoModelError(RuntimeError):
    """A model spec could not be resolved, loaded or validated."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gen5_model_path() -> Path:
    """Gen 5 path: relative to the working directory if present, else the repo checkout."""
    if GEN5_RELATIVE_PATH.exists():
        return GEN5_RELATIVE_PATH
    return _REPO_ROOT / GEN5_RELATIVE_PATH


@dataclass
class LoadedModel:
    backbone: Any
    spec: str
    path: Optional[Path]
    sha256: str
    kind: str  # "tacnet_v2" | "tacnet91hz" | "adapter"
    label: str
    is_gen5: bool
    meta: Dict[str, Any]


class GenericChallengerBackbone:
    """Wraps a ``predict_proba`` adapter object in the frozen-backbone interface the runner uses."""

    def __init__(self, impl: Any, *, name: str, fingerprint: str, manifest: Mapping[str, Any]):
        raw_classes = manifest.get("class_names") or getattr(impl, "class_names", None)
        if not raw_classes:
            raise DemoModelError(f"challenger {name!r} declares no class_names")
        if not callable(getattr(impl, "predict_proba", None)):
            raise DemoModelError(f"challenger {name!r} has no predict_proba(ep) method")
        self.impl = impl
        self.name = str(name)
        self.class_names: List[str] = [str(c) for c in raw_classes]
        self.display_names = {c: _default_display_name(c) for c in self.class_names}
        self.display_names.update({str(k): str(v) for k, v in dict(manifest.get("display_names") or {}).items()})
        self.qa_status_map = {
            c: "REJECT" if "stale" in c.lower() else DEFAULT_QA_STATUS_MAP.get(c, "PASS") for c in self.class_names
        }
        self.qa_status_map.update({str(k): str(v) for k, v in dict(manifest.get("qa_status_map") or {}).items()})
        self.spoken_templates = {c: _default_spoken_template(c) for c in self.class_names}
        self.schema = CHALLENGER_SCHEMA
        self.architecture = str(manifest.get("architecture") or type(impl).__name__)
        self.model_generation = int(manifest.get("model_generation", 0))
        ho = manifest.get("holdout_accuracy")
        self.holdout_accuracy: Optional[float] = float(ho) if ho is not None else None
        self.accuracy_history: List[Dict[str, Any]] = []
        self.total_episodes = int(manifest.get("total_episodes", 0))
        self._fingerprint = fingerprint

    def backbone_fingerprint(self) -> str:
        return self._fingerprint

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        probs = np.asarray(self.impl.predict_proba(ep), dtype=np.float64).reshape(-1)
        if probs.shape[0] != len(self.class_names):
            raise DemoModelError(
                f"challenger {self.name!r} returned {probs.shape[0]} probabilities for {len(self.class_names)} classes"
            )
        if not np.all(np.isfinite(probs)) or np.any(probs < 0) or probs.sum() <= 0:
            raise DemoModelError(f"challenger {self.name!r} returned invalid probabilities {probs.tolist()}")
        probs = probs / probs.sum()
        ood_dist, ood_thr = 0.0, math.inf
        if callable(getattr(self.impl, "ood_score", None)):
            ood_dist, ood_thr = (float(v) for v in self.impl.ood_score(ep))
        is_ood = ood_dist > ood_thr
        best = int(np.argmax(probs))
        cls = self.class_names[best]
        conf = float(probs[best])
        display = self.display_names[cls]
        summary = dict(ep.summary)
        summary["predicted_class_ood_distance"] = round(ood_dist, 4)
        prob_map = {c: float(probs[i]) for i, c in enumerate(self.class_names)}
        return BlindPrediction(
            predicted_class=cls,
            display_name=display,
            confidence=conf,
            probabilities=prob_map,
            is_ood=is_ood,
            ood_distance=ood_dist,
            ood_threshold=ood_thr,
            qa_status="UNKNOWN" if is_ood else self.qa_status_map.get(cls, "PASS"),
            spoken_text=format_spoken_reveal(
                self.spoken_templates[cls], display_name=display, confidence=conf, summary=ep.summary, is_ood=is_ood
            ),
            embedding=np.zeros(0, dtype=np.float32),
            summary=summary,
            source=f"challenger:{self.name}",
        )


def _import_adapter(py_path: Path, factory: str, checkpoint: Optional[Path], manifest: Mapping[str, Any]):
    if not py_path.exists():
        raise DemoModelError(f"challenger adapter not found: {py_path}")
    mod_name = f"paxini_demo_challenger_{hashlib.sha1(str(py_path.resolve()).encode()).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        raise DemoModelError(f"cannot import challenger adapter {py_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, factory, None)
    if not callable(fn):
        raise DemoModelError(f"challenger adapter {py_path} has no callable {factory!r}")
    return fn(checkpoint, dict(manifest))


def _fingerprint_files(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(file_sha256(p).encode())
    return h.hexdigest()


def _load_adapter(py_path: Path, factory: str, checkpoint: Optional[Path], manifest: Mapping[str, Any], spec: str):
    files = [py_path] + ([checkpoint] if checkpoint is not None and checkpoint.is_file() else [])
    fingerprint = _fingerprint_files(files)
    name = str(manifest.get("name") or py_path.stem)
    impl = _import_adapter(py_path, factory, checkpoint, manifest)
    backbone = GenericChallengerBackbone(impl, name=name, fingerprint=fingerprint, manifest=manifest)
    return LoadedModel(
        backbone=backbone,
        spec=spec,
        path=checkpoint or py_path,
        sha256=file_sha256(checkpoint) if checkpoint is not None and checkpoint.is_file() else fingerprint,
        kind="adapter",
        label=name,
        is_gen5=False,
        meta=dict(manifest),
    )


def load_model_spec(spec: str | Path) -> LoadedModel:
    """Resolve and load ``gen5`` / a TacNet ``.npz`` / a challenger manifest ``.json`` / an adapter ``.py``."""
    raw = str(spec).strip()
    if raw.lower() in GEN5_ALIASES:
        raw = str(gen5_model_path())
    py_part, _, factory = raw.partition(".py:")
    if factory:
        return _load_adapter(Path(py_part + ".py"), factory, None, {}, raw)
    path = Path(raw).expanduser()
    if not path.exists():
        raise DemoModelError(f"model not found: {path}")
    if path.suffix == ".py":
        return _load_adapter(path, "load_challenger", None, {}, raw)
    if path.suffix == ".json":
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DemoModelError(f"invalid challenger manifest {path}: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != CHALLENGER_SCHEMA:
            raise DemoModelError(f"{path} is not a {CHALLENGER_SCHEMA} manifest")
        if not manifest.get("adapter"):
            raise DemoModelError(f"challenger manifest {path} has no 'adapter' entry")
        ckpt = path.parent / str(manifest["checkpoint"]) if manifest.get("checkpoint") else None
        if ckpt is not None and not ckpt.exists():
            raise DemoModelError(f"challenger checkpoint not found: {ckpt}")
        return _load_adapter(
            path.parent / str(manifest["adapter"]), str(manifest.get("factory") or "load_challenger"), ckpt, manifest, raw
        )
    if path.suffix != ".npz":
        raise DemoModelError(f"unsupported model file {path} (expected .npz, .json or .py)")

    from .tacnet_v2 import TacNetV2, load_tactile_model

    try:
        backbone = load_tactile_model(path)
    except Exception as exc:
        raise DemoModelError(f"invalid tactile checkpoint {path}: {exc}") from exc
    sha = file_sha256(path)
    meta_path = path.with_name(f"{path.stem}_meta.json")
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            meta = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            meta = {}
    is_gen5 = sha == GEN5_SHA256
    label = "Gen 5" if is_gen5 else str(meta.get("candidate_id") or path.stem)
    return LoadedModel(
        backbone=backbone,
        spec=raw,
        path=path,
        sha256=sha,
        kind="tacnet_v2" if isinstance(backbone, TacNetV2) else "tacnet91hz",
        label=label,
        is_gen5=is_gen5,
        meta=meta,
    )


def load_with_gen5_fallback(spec: Optional[str | Path]) -> Tuple[LoadedModel, Optional[str]]:
    """Load ``spec`` (default Gen 5); on any failure fall back to Gen 5 and return a warning."""
    if spec is None or str(spec).strip() == "":
        spec = "gen5"
    try:
        return load_model_spec(spec), None
    except Exception as exc:
        warning = f"model {spec!s} failed to load ({type(exc).__name__}: {exc}); FALLING BACK TO GEN 5"
    gen5 = load_model_spec("gen5")
    if not gen5.is_gen5:
        raise DemoModelError(f"Gen 5 fallback sha256 mismatch: {gen5.path} is {gen5.sha256}, expected {GEN5_SHA256}")
    return gen5, warning


def bread_envelopes_for(model: LoadedModel, *, class_ood_caps: bool = True):
    """Per-class NOT_BREAD envelopes valid for ``model``.

    The per-class Mahalanobis caps in ``DEFAULT_GEN5_BREAD_ENVELOPES`` are measured in Gen 5's
    embedding space, so they only apply to Gen 5. Any other model keeps the model-independent
    physics limits (compliance, peak force, contact area) and its own global OOD threshold,
    unless its metadata ships its own ``bread_envelopes``. ``class_ood_caps=False`` drops the
    per-class caps for every model (global OOD threshold + physics limits only).
    """
    from .challenge_runner import DEFAULT_GEN5_BREAD_ENVELOPES, BreadPlausibilityEnvelope

    if not class_ood_caps:
        return {k: replace(v, max_ood_distance=math.inf) for k, v in DEFAULT_GEN5_BREAD_ENVELOPES.items()}
    if model.is_gen5:
        return DEFAULT_GEN5_BREAD_ENVELOPES
    own = model.meta.get("bread_envelopes")
    if isinstance(own, dict) and own:
        return {str(k): BreadPlausibilityEnvelope(**v) for k, v in own.items()}
    return {k: replace(v, max_ood_distance=math.inf) for k, v in DEFAULT_GEN5_BREAD_ENVELOPES.items()}


def fuse_trial_predictions(preds: Sequence[BlindPrediction], backbone: Any) -> BlindPrediction:
    """Soft-vote the per-touch predictions of one trial (mean probabilities)."""
    if len(preds) == 1:
        return preds[0]
    classes = list(preds[0].probabilities)
    mean = {c: float(np.mean([p.probabilities.get(c, 0.0) for p in preds])) for c in classes}
    best = max(mean, key=mean.get)
    last = preds[-1]
    is_ood = sum(p.is_ood for p in preds) * 2 > len(preds)
    display = backbone.display_names.get(best, best)
    return replace(
        last,
        predicted_class=best,
        display_name=display,
        confidence=mean[best],
        probabilities=mean,
        is_ood=is_ood,
        ood_distance=float(np.mean([p.ood_distance for p in preds])),
        qa_status="UNKNOWN" if is_ood else backbone.qa_status_map.get(best, "PASS"),
        spoken_text=format_spoken_reveal(
            backbone.spoken_templates.get(best, _default_spoken_template(best)),
            display_name=display,
            confidence=mean[best],
            summary=last.summary,
            is_ood=is_ood,
        ),
    )


def verdict_of(pred: BlindPrediction, abstention: Any) -> str:
    if abstention.is_not_bread or pred.is_ood:
        return "NOT_BREAD"
    if abstention.is_uncertain:
        return "UNCERTAIN"
    return pred.predicted_class


class ComparisonTracker:
    """Running side-by-side agreement and (when labelled) accuracy for primary vs challenger."""

    def __init__(self, primary_label: str, challenger_label: str):
        self.primary_label = primary_label
        self.challenger_label = challenger_label
        self.rows: List[Dict[str, Any]] = []

    def record(self, primary: str, challenger: str) -> Dict[str, Any]:
        row = {"trial": len(self.rows) + 1, "primary": primary, "challenger": challenger, "truth": None}
        self.rows.append(row)
        return row

    def label_last(self, truth: str) -> None:
        if self.rows:
            self.rows[-1]["truth"] = truth

    def summary(self) -> Dict[str, Any]:
        n = len(self.rows)
        labelled = [r for r in self.rows if r["truth"] is not None]
        return {
            "trials": n,
            "agree": sum(r["primary"] == r["challenger"] for r in self.rows),
            "labelled": len(labelled),
            "primary_correct": sum(r["primary"] == r["truth"] for r in labelled),
            "challenger_correct": sum(r["challenger"] == r["truth"] for r in labelled),
        }
