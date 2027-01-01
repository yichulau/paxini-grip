"""CES Showcase Runtime, Verified Model Loader, Live/Replay Drivers & Failure Recovery (WS-E).

Offline-first, 100% Rerun runtime orchestration for the PaXini GEN4 CES showcase:
  1. Explicit verified model selection defaulting to ``models/bakery_tacnet_v2.npz``,
     SHA-256 verification, self-test, fail-closed refusal of missing/corrupt/legacy/Gen-0
     models and incompatible Tier-1 online states.
  2. Dynamic, injectable/mockable PaXini glove serial port discovery (never opens physical
     serial ports during detection or unit tests).
  3. Offline-first readiness verification (zero network, zero webcam).
  4. Recorded tactile fixture replay loader (IMRL, TIMR, 2F IM, and explicitly labelled
     ``DERIVED`` 2F views) delegating provenance and finger selection to ``showcase_flow``.
  5. Live and replay 8-stage drivers delegating ALL state transitions, abstention/honesty
     rules, and Rerun rendering to the single state machine (``showcase_flow.ShowcaseSession``)
     and the single Rerun layout (``showcase_rerun.ShowcaseRerunView`` + ``ShowcaseDirector``).
  6. Section 37 failure-recovery state machine.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import glob as _glob_mod
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .blind_classifier import (
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    REQUIRED_WEIGHT_KEYS,
    BlindPrediction,
    EpisodeTensors,
    TacNet91Hz,
    extract_episode_tensors,
)
from .episode_qc import SourceProvenance
from .rerun_ui import ensure_rerun_on_path, resolve_surface_coords
from .showcase_flow import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN_PP,
    DataSource,
    FingerConfiguration,
    GateDecision,
    HardwareHealth,
    ModelIdentity,
    ModelOutput,
    PredictionOutcome,
    Provenance,
    ReplaySession,
    ReplaySource,
    RevealCard,
    SensorFrame,
    ShowcaseConfigError,
    ShowcaseMode,
    ShowcaseSession,
    ShowcaseStage,
    TouchRecording,
    TouchSegmenter,
    build_reveal,
    evaluate_ws_a_gate,
    evaluate_ws_a_gate_detail,
    load_recorded_fixture,
    mode_profile,
    model_identity_from_runtime_bundle,
    model_output_from_prediction,
    parse_class_label,
    sanitize_gate_reasons,
    touch_from_runtime_episode,
    touch_peak_area_mm2,
)
from .showcase_rerun import (
    APP_ID,
    DirectorTiming,
    ReplayScenario,
    ShowcaseDirector,
    ShowcaseRerunView,
    frame_from_board_snapshots,
    load_scenario_touches,
    run_replay,
)
from .tacnet_v2 import (
    REQUIRED_V2_WEIGHT_KEYS,
    SPATIAL_TAXELS,
    TacNetV2,
    is_tacnet_v2_checkpoint,
    load_tactile_model,
)
from .transport import PortInfo
from .voxel_map import is_fingertip_contact
from .worker_hardware import discover_candidate_ports

# ---------------------------------------------------------------------------
# Constants & Canonical Identifiers
# ---------------------------------------------------------------------------

DEFAULT_SHOWCASE_MODEL = Path("models/bakery_tacnet_v2.npz")
LEGACY_MODEL_FILENAMES = frozenset({"paper_bag_tacnet.npz"})
SHOWCASE_MODES: Tuple[str, ...] = ("blind", "inspect", "explore")

_CLI_TO_SHOWCASE_MODE: Dict[str, ShowcaseMode] = {
    "blind": ShowcaseMode.BLIND_IDENTIFICATION,
    "a": ShowcaseMode.BLIND_IDENTIFICATION,
    "inspect": ShowcaseMode.KNOWN_PRODUCT_QA,
    "b": ShowcaseMode.KNOWN_PRODUCT_QA,
    "explore": ShowcaseMode.ACTIVE_EXPLORATION,
    "c": ShowcaseMode.ACTIVE_EXPLORATION,
}

_SHOWCASE_TO_CLI_MODE: Dict[ShowcaseMode, str] = {
    ShowcaseMode.BLIND_IDENTIFICATION: "blind",
    ShowcaseMode.KNOWN_PRODUCT_QA: "inspect",
    ShowcaseMode.ACTIVE_EXPLORATION: "explore",
}

REPLAY_PROVENANCE = SourceProvenance.RECORDED_REPLAY.value  # "recorded_replay"
REPLAY_LABEL = "REPLAY"
REPLAY_BANNER = "REPLAY — RECORDED TACTILE FIXTURE (NOT LIVE GLOVE)"

DEFAULT_DRIFT_THRESHOLD_N = 0.25
DEFAULT_DRIFT_STREAK_FRAMES = 15
DEFAULT_INCOMPLETE_RELEASE_TIMEOUT_S = 12.0
DEFAULT_LIVE_HOLD_ABORT_S = 5.5

RESTART_CHECKPOINT_SCHEMA = "paxini_ces_showcase_checkpoint_v1"
DEFAULT_RESTART_CHECKPOINT_PATH = Path("data/sessions/ces_showcase_checkpoint.json")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def resolve_showcase_mode(mode: ShowcaseMode | str) -> ShowcaseMode:
    """Resolve CLI mode name (blind|inspect|explore) or UX code (A|B|C) to ``ShowcaseMode``."""
    if isinstance(mode, ShowcaseMode):
        return mode
    key = str(mode or "").strip().lower()
    if key in _CLI_TO_SHOWCASE_MODE:
        return _CLI_TO_SHOWCASE_MODE[key]
    raise ShowcaseConfigError(f"Unknown showcase mode {mode!r}; expected blind/A, inspect/B, or explore/C")


def cli_mode_name(mode: ShowcaseMode | str) -> str:
    return _SHOWCASE_TO_CLI_MODE[resolve_showcase_mode(mode)]


# ---------------------------------------------------------------------------
# Actionable Runtime Exceptions (No Silent Fallbacks)
# ---------------------------------------------------------------------------


class ShowcaseRuntimeError(RuntimeError):
    """Base actionable error for CES showcase startup, model loading, or recovery."""

    def __init__(self, code: str, message: str, *, recovery_hint: str = "") -> None:
        self.code = str(code)
        self.message = str(message)
        self.recovery_hint = str(recovery_hint)
        full = f"[{self.code}] {self.message}"
        if self.recovery_hint:
            full += f"\nRecovery: {self.recovery_hint}"
        super().__init__(full)


class ModelMissingError(ShowcaseRuntimeError):
    """Raised when the explicitly requested showcase model checkpoint does not exist."""


class ModelInvalidError(ShowcaseRuntimeError):
    """Raised when a model checkpoint is corrupt, malformed, legacy-disallowed, or fails self-test."""


class IncompatibleOnlineStateError(ShowcaseRuntimeError):
    """Raised when a persisted Tier-1 online state file does not match the active verified model."""


class GloveUnavailableError(ShowcaseRuntimeError):
    """Raised when live showcase launch cannot detect any PaXini glove serial adapter."""


class OfflineReadinessError(ShowcaseRuntimeError):
    """Raised when required offline local runtime dependencies are missing."""


class ReplayFixtureError(ShowcaseRuntimeError):
    """Raised when a recorded tactile replay fixture is missing, malformed, or empty."""


# ---------------------------------------------------------------------------
# 1. Active Finger Configuration Descriptor (Delegates to FingerConfiguration)
# ---------------------------------------------------------------------------

SUPPORTED_FINGER_COUNTS: Tuple[int, ...] = (2, 4)


@dataclass(frozen=True)
class ActiveFingerConfig:
    """Runtime descriptor for detected hardware or replay fingertip layout (IMRL, TIMR, IM, DERIVED 2F)."""

    n_fingers: int
    finger_names: Tuple[str, ...]
    taxel_counts: Dict[str, int]
    taxels_per_finger: int
    total_taxels: int
    config_label: str  # "2-finger" | "2-finger-derived" | "4-finger" | "unexpected_finger_count_*" | "disconnected"
    is_supported: bool
    dome_panel_count: int
    display_banner: str
    source: str
    layout_code: Optional[str] = None
    is_derived: bool = False
    derived_from_layout: Optional[str] = None

    def to_finger_configuration(self) -> FingerConfiguration:
        return FingerConfiguration(
            names=self.finger_names,
            taxels_per_finger=tuple(int(self.taxel_counts.get(n, self.taxels_per_finger)) for n in self.finger_names),
            detected_from=self.source,
            derived_from=self.derived_from_layout or "",
        )

    @classmethod
    def from_finger_configuration(cls, cfg: FingerConfiguration, *, source: Optional[str] = None) -> "ActiveFingerConfig":
        return build_active_finger_config(
            cfg.names,
            dict(zip(cfg.names, cfg.taxels_per_finger)),
            source=source or cfg.detected_from,
            default_taxels=cfg.uniform_taxels or SPATIAL_TAXELS,
            derived_from_layout=cfg.derived_from or None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_fingers": int(self.n_fingers),
            "finger_names": list(self.finger_names),
            "taxel_counts": dict(self.taxel_counts),
            "taxels_per_finger": int(self.taxels_per_finger),
            "total_taxels": int(self.total_taxels),
            "config_label": self.config_label,
            "layout_code": self.layout_code,
            "is_supported": bool(self.is_supported),
            "dome_panel_count": int(self.dome_panel_count),
            "display_banner": self.display_banner,
            "source": self.source,
            "is_derived": bool(self.is_derived),
            "derived_from_layout": self.derived_from_layout,
        }


def build_active_finger_config(
    finger_names: Sequence[str],
    taxel_counts: Optional[Mapping[str, int]] = None,
    *,
    source: str = "board_probe",
    default_taxels: int = SPATIAL_TAXELS,
    derived_from_layout: Optional[str] = None,
) -> ActiveFingerConfig:
    """Build a canonical ``ActiveFingerConfig`` backed by ``showcase_flow.FingerConfiguration``."""
    names = tuple(str(n).strip() for n in finger_names if str(n).strip())
    n_f = len(names)
    if n_f == 0:
        return ActiveFingerConfig(
            n_fingers=0,
            finger_names=(),
            taxel_counts={},
            taxels_per_finger=0,
            total_taxels=0,
            config_label="disconnected",
            is_supported=False,
            dome_panel_count=0,
            display_banner="0 fingers · Disconnected",
            source="disconnected",
            layout_code=None,
            is_derived=False,
            derived_from_layout=None,
        )

    counts: Dict[str, int] = {}
    for nm in names:
        raw_c = taxel_counts.get(nm, default_taxels) if taxel_counts is not None else default_taxels
        counts[nm] = int(raw_c)

    fcfg = FingerConfiguration(
        names=names,
        taxels_per_finger=tuple(counts[nm] for nm in names),
        detected_from=source,
        derived_from=derived_from_layout or "",
    )
    unique_counts = sorted(set(counts.values()))
    uniform_taxels = unique_counts[0] if len(unique_counts) == 1 else int(round(float(np.median(list(counts.values())))))
    total_taxels = int(sum(counts.values()))
    is_supported = (n_f in SUPPORTED_FINGER_COUNTS) and all(c == SPATIAL_TAXELS for c in counts.values())
    is_derived = fcfg.is_derived

    if n_f == 2:
        if is_derived:
            cfg_label = "2-finger-derived" if is_supported else "2-finger-derived_unexpected_taxels"
        else:
            cfg_label = "2-finger" if is_supported else "2-finger_unexpected_taxels"
    elif n_f == 4:
        cfg_label = "4-finger" if is_supported else "4-finger_unexpected_taxels"
    else:
        cfg_label = f"unexpected_finger_count_{n_f}f"

    names_str = ", ".join(names)
    unit = "finger" if n_f == 1 else "fingers"
    if len(unique_counts) == 1:
        taxel_str = f"{unique_counts[0]} taxels each"
    else:
        taxel_str = ", ".join(f"{nm}={counts[nm]}" for nm in names) + " taxels"

    if is_derived:
        prefix = f"{n_f} {unit} (DERIVED from {fcfg.derived_from})"
    elif is_supported:
        prefix = f"{n_f} {unit}"
    else:
        prefix = f"{n_f} {unit} (UNEXPECTED)"
    banner = f"{prefix} · {names_str} · {taxel_str}"

    return ActiveFingerConfig(
        n_fingers=n_f,
        finger_names=names,
        taxel_counts=counts,
        taxels_per_finger=uniform_taxels,
        total_taxels=total_taxels,
        config_label=cfg_label,
        is_supported=is_supported,
        dome_panel_count=n_f,
        display_banner=banner,
        source=source,
        layout_code=fcfg.layout_code,
        is_derived=is_derived,
        derived_from_layout=fcfg.derived_from or None,
    )


def infer_model_supported_finger_counts(model: TacNetV2 | TacNet91Hz, meta: Optional[Mapping[str, Any]] = None) -> Tuple[int, ...]:
    """Determine which glove finger configurations (2F, 4F, or both) a model explicitly supports."""
    m = dict(meta or {})
    explicit = m.get("supported_finger_counts")
    if isinstance(explicit, list) and explicit:
        parsed = tuple(sorted({int(x) for x in explicit if int(x) > 0}))
        if parsed:
            return parsed

    metrics = dict(m.get("metrics") or getattr(model, "metrics", {}) or {})
    ablation = dict(m.get("ablation") or getattr(model, "ablation", {}) or {})
    has_2f = (
        "unseen_2f_metrics" in metrics
        or any("2f" in str(k).lower() for k in ablation.keys())
        or any("2f" in str(k).lower() for k in metrics.keys())
    )
    has_4f = (
        any("4f" in str(k).lower() for k in ablation.keys())
        or any("4f" in str(k).lower() for k in metrics.keys())
        or isinstance(model, TacNetV2)
    )
    if has_2f and has_4f:
        return (2, 4)
    if has_4f and not has_2f:
        return (4,)
    if has_2f and not has_4f:
        return (2,)
    return (2, 4)


# ---------------------------------------------------------------------------
# 2. Explicit Verified Model Selection & Online-State Compatibility
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path | str) -> str:
    """Compute full 64-char hex SHA-256 checksum of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def abbreviate_sha256(full_hex: str, length: int = 12) -> str:
    """Return a clean lowercase SHA-256 prefix for UI banners and terminal logs."""
    return str(full_hex or "").strip().lower()[: max(6, int(length))]


def compute_backbone_fingerprint(model: TacNetV2 | TacNet91Hz) -> str:
    """Compute deterministic backbone fingerprint compatible with both TacNet91Hz and TacNetV2."""
    fn = getattr(model, "backbone_fingerprint", None)
    if callable(fn):
        fp = str(fn() or "").strip()
        if fp:
            return fp

    h = hashlib.sha256()
    schema = str(getattr(model, "schema", type(model).__name__))
    h.update(schema.encode("utf-8"))
    keys = REQUIRED_V2_WEIGHT_KEYS if isinstance(model, TacNetV2) else REQUIRED_WEIGHT_KEYS
    for k in keys:
        h.update(k.encode("utf-8"))
        arr = np.ascontiguousarray(getattr(model, k))
        h.update(arr.tobytes())
    h.update(json.dumps(list(getattr(model, "class_names", ()))).encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class VerifiedModelBundle:
    """Immutable verified model handle and cryptographic provenance for CES showcase."""

    model: TacNetV2 | TacNet91Hz
    model_path: Path
    meta_path: Optional[Path]
    sha256: str
    sha256_short: str
    backbone_fingerprint: str
    architecture: str
    schema: str
    model_generation: int
    class_names: Tuple[str, ...]
    supported_finger_counts: Tuple[int, ...]
    self_test_passed: bool
    self_test_latency_ms: float
    model_identity: Optional[ModelIdentity] = None
    verified_at_utc: str = field(default_factory=_utc_now_iso)

    def resolved_identity(self) -> ModelIdentity:
        if self.model_identity is not None:
            return self.model_identity
        return model_identity_from_runtime_bundle(self)

    def to_summary_dict(self) -> Dict[str, Any]:
        ident = self.model_identity
        return {
            "model_path": str(self.model_path),
            "meta_path": str(self.meta_path) if self.meta_path is not None else None,
            "sha256": self.sha256,
            "sha256_short": self.sha256_short,
            "backbone_fingerprint_short": abbreviate_sha256(self.backbone_fingerprint),
            "architecture": self.architecture,
            "schema": self.schema,
            "model_generation": int(self.model_generation),
            "class_names": list(self.class_names),
            "supported_finger_counts": list(self.supported_finger_counts),
            "calibration_evidence": ident.calibration.value if ident is not None else "UNKNOWN",
            "self_test_passed": bool(self.self_test_passed),
            "self_test_latency_ms": round(float(self.self_test_latency_ms), 3),
            "verified_at_utc": self.verified_at_utc,
        }


def _build_self_test_probe(n_fingers: int = 4, n_frames: int = 64) -> EpisodeTensors:
    """Build a deterministic in-memory tactile probe tensor strictly for startup self-test."""
    ts = np.arange(n_frames, dtype=np.float64) / 91.0
    env = np.sin(np.linspace(0.0, np.pi, n_frames)) ** 1.4
    tax = np.zeros((n_frames, n_fingers, SPATIAL_TAXELS, 3), dtype=np.int16)
    for fi in range(n_fingers):
        active_ids = np.arange(12 + fi * 4, 34 + fi * 4) % SPATIAL_TAXELS
        tax[:, fi, active_ids, 2] = np.rint(env[:, None] * 28.0).astype(np.int16)
        tax[:, fi, active_ids, 0] = np.rint(env[:, None] * 4.0).astype(np.int16)
    wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    wr[:, :, 2] = (env[:, None] * 2.4).astype(np.float32)
    wr[:, :, 0] = (env[:, None] * 0.35).astype(np.float32)
    met = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    met[:, :, 0] = (env[:, None] * 62.0).astype(np.float32)
    met[:, :, 1] = (env[:, None] * 115.0).astype(np.float32)
    met[:, :, 2] = (env[:, None] * 0.35).astype(np.float32)
    return extract_episode_tensors(ts, tax, wr, met)


def _run_model_self_test(model: TacNetV2 | TacNet91Hz) -> float:
    """Verify deterministic finite pure-NumPy inference on both 4-finger and 2-finger probes."""
    latencies_ms: List[float] = []
    for n_f in (4, 2):
        ep = _build_self_test_probe(n_fingers=n_f)
        t0 = time.perf_counter()
        p1 = model.predict(ep)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        p2 = model.predict(ep)
        latencies_ms.append(dt_ms)

        probs = np.array(list(p1.probabilities.values()), dtype=np.float64)
        if probs.size < 2 or not np.all(np.isfinite(probs)) or abs(float(probs.sum()) - 1.0) > 1e-3:
            raise ModelInvalidError(
                "MODEL_SELF_TEST_FAILED",
                f"Model produced invalid probability distribution (sum={float(probs.sum()):.6f}).",
                recovery_hint="Restore the frozen models/bakery_tacnet_v2.npz from the offline CES backup bundle.",
            )
        if not np.all(np.isfinite(p1.embedding)) or p1.embedding.shape != (EMBED_DIM,):
            raise ModelInvalidError(
                "MODEL_SELF_TEST_FAILED",
                f"Model produced invalid embedding shape/values: {getattr(p1.embedding, 'shape', None)}.",
                recovery_hint="Restore the frozen models/bakery_tacnet_v2.npz from the offline CES backup bundle.",
            )
        if p1.predicted_class != p2.predicted_class or abs(p1.confidence - p2.confidence) > 1e-6:
            raise ModelInvalidError(
                "MODEL_NON_DETERMINISTIC",
                "Model self-test returned non-deterministic outputs across repeated identical probes.",
                recovery_hint="Re-export the model checkpoint and re-verify SHA-256 checksum.",
            )
    return float(np.mean(latencies_ms))


def load_verified_showcase_model(
    model_path: Path | str = DEFAULT_SHOWCASE_MODEL,
    *,
    meta_path: Optional[Path | str] = None,
    expected_sha256: Optional[str] = None,
    allow_legacy_v1: bool = False,
    run_self_test: bool = True,
) -> VerifiedModelBundle:
    """Explicitly load and verify a showcase model with zero silent fallback."""
    m_path = Path(model_path)
    if not m_path.exists() or not m_path.is_file():
        raise ModelMissingError(
            "MODEL_MISSING",
            f"Requested showcase model does not exist: {m_path} (silent fallback to legacy or bootstrap model is forbidden).",
            recovery_hint=(
                f"Provide --model {DEFAULT_SHOWCASE_MODEL} or restore the frozen model file "
                "from the CES offline backup package."
            ),
        )

    if not allow_legacy_v1 and m_path.name in LEGACY_MODEL_FILENAMES:
        raise ModelInvalidError(
            "LEGACY_MODEL_REFUSED",
            f"Refusing legacy model '{m_path.name}' for CES showcase; silent or accidental substitution "
            f"for '{DEFAULT_SHOWCASE_MODEL.name}' is forbidden.",
            recovery_hint=f"Launch with --model {DEFAULT_SHOWCASE_MODEL} (Gen 5 TacNetV2).",
        )

    full_sha = compute_file_sha256(m_path)
    short_sha = abbreviate_sha256(full_sha, 12)
    if expected_sha256 is not None:
        want = str(expected_sha256).strip().lower()
        if not want or not full_sha.lower().startswith(want):
            raise ModelInvalidError(
                "MODEL_CHECKSUM_MISMATCH",
                f"Model SHA-256 mismatch for {m_path}: actual={full_sha[:16]}... expected={want[:16]}...",
                recovery_hint="Replace the checkpoint with the verified frozen artifact from the CES backup manifest.",
            )

    resolved_meta = Path(meta_path) if meta_path is not None else m_path.with_name(f"{m_path.stem}_meta.json")
    meta_obj: Dict[str, Any] = {}
    if resolved_meta.exists():
        try:
            loaded_meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
            if not isinstance(loaded_meta, dict):
                raise ValueError("Metadata JSON root must be an object")
            meta_obj = loaded_meta
        except Exception as exc:
            raise ModelInvalidError(
                "MODEL_META_CORRUPT",
                f"Corrupt model metadata JSON at {resolved_meta}: {exc}",
                recovery_hint="Restore the matching *_meta.json alongside the .npz model checkpoint.",
            ) from exc
    else:
        resolved_meta = None

    try:
        with np.load(m_path, allow_pickle=False) as archive:
            keys_present = list(archive.files)
            if not keys_present:
                raise ValueError("Empty .npz archive")
            for k in keys_present:
                arr = archive[k]
                if np.issubdtype(arr.dtype, np.number) and not np.all(np.isfinite(arr)):
                    raise ValueError(f"Weight tensor '{k}' contains NaN or Inf")
    except ModelInvalidError:
        raise
    except Exception as exc:
        raise ModelInvalidError(
            "MODEL_CORRUPT_ARCHIVE",
            f"Model archive {m_path} is corrupt or unreadable: {exc}",
            recovery_hint="Restore a valid uncorrupted .npz checkpoint from the CES offline backup package.",
        ) from exc

    is_v2 = is_tacnet_v2_checkpoint(m_path, resolved_meta)
    if not is_v2 and not allow_legacy_v1:
        raise ModelInvalidError(
            "MODEL_UNSUPPORTED_ARCHITECTURE",
            f"Model {m_path} is not a TacNetV2 spatial checkpoint (legacy TacNet91Hz substitution is blocked).",
            recovery_hint=f"Use --model {DEFAULT_SHOWCASE_MODEL} (TacNetV2 Gen 5).",
        )

    try:
        model = load_tactile_model(m_path, resolved_meta)
    except Exception as exc:
        raise ModelInvalidError(
            "MODEL_LOAD_FAILED",
            f"Failed to load tactile model {m_path}: {exc}",
            recovery_hint="Check that all required TacNetV2 weight keys and tensor shapes are intact.",
        ) from exc

    if int(getattr(model, "model_generation", 0)) <= 0:
        raise ModelInvalidError(
            "BOOTSTRAP_MODEL_REFUSED",
            f"Refusing Gen 0 bootstrap model at {m_path} for CES showcase.",
            recovery_hint=f"Select a trained Gen >= 4 checkpoint such as {DEFAULT_SHOWCASE_MODEL}.",
        )

    if len(getattr(model, "class_names", ())) < 2:
        raise ModelInvalidError(
            "MODEL_INVALID_CLASSES",
            f"Model {m_path} has fewer than 2 classes: {getattr(model, 'class_names', ())}",
            recovery_hint="Restore the verified 6-class bakery_tacnet_v2.npz checkpoint.",
        )

    latency_ms = 0.0
    if run_self_test:
        latency_ms = _run_model_self_test(model)

    arch = str(getattr(model, "architecture", "tacnet91_legacy"))
    schema = str(getattr(model, "schema", "unknown"))
    fp = compute_backbone_fingerprint(model)
    supported_f_counts = infer_model_supported_finger_counts(model, meta_obj)

    bundle = VerifiedModelBundle(
        model=model,
        model_path=m_path,
        meta_path=resolved_meta,
        sha256=full_sha,
        sha256_short=short_sha,
        backbone_fingerprint=fp,
        architecture=arch,
        schema=schema,
        model_generation=int(model.model_generation),
        class_names=tuple(str(c) for c in model.class_names),
        supported_finger_counts=supported_f_counts,
        self_test_passed=bool(run_self_test),
        self_test_latency_ms=latency_ms,
        model_identity=None,
    )
    if resolved_meta is not None:
        try:
            ident = model_identity_from_runtime_bundle(bundle)
        except Exception as exc:
            raise ModelInvalidError(
                "MODEL_IDENTITY_INVALID",
                f"Model identity verification failed for {m_path}: {exc}",
                recovery_hint="Restore matching verified .npz and *_meta.json files.",
            ) from exc
        bundle = VerifiedModelBundle(
            model=bundle.model,
            model_path=bundle.model_path,
            meta_path=bundle.meta_path,
            sha256=bundle.sha256,
            sha256_short=bundle.sha256_short,
            backbone_fingerprint=bundle.backbone_fingerprint,
            architecture=bundle.architecture,
            schema=bundle.schema,
            model_generation=bundle.model_generation,
            class_names=bundle.class_names,
            supported_finger_counts=bundle.supported_finger_counts,
            self_test_passed=bundle.self_test_passed,
            self_test_latency_ms=bundle.self_test_latency_ms,
            model_identity=ident,
            verified_at_utc=bundle.verified_at_utc,
        )
    return bundle


@dataclass(frozen=True)
class OnlineStateCheckResult:
    """Result of checking a Tier-1 persisted online-state file against the active model."""

    state_path: Path
    present: bool
    compatible: bool
    reason: str
    online_updates: int = 0
    enrolled_classes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_path": str(self.state_path),
            "present": bool(self.present),
            "compatible": bool(self.compatible),
            "reason": self.reason,
            "online_updates": int(self.online_updates),
            "enrolled_classes": list(self.enrolled_classes),
        }


def validate_online_state_compatibility(
    state_path: Optional[Path | str],
    bundle: VerifiedModelBundle,
    *,
    strict: bool = True,
) -> OnlineStateCheckResult:
    """Fail-closed validation of an optional persisted Tier-1 online state `.npz`."""
    if state_path is None:
        return OnlineStateCheckResult(
            state_path=Path(""),
            present=False,
            compatible=True,
            reason="Frozen showcase mode (no online state file configured).",
        )

    p = Path(state_path)
    if not p.exists():
        return OnlineStateCheckResult(
            state_path=p,
            present=False,
            compatible=True,
            reason=f"No persisted online state at {p} (starting cleanly from verified base model).",
        )

    def _fail(code: str, detail: str) -> OnlineStateCheckResult:
        res = OnlineStateCheckResult(state_path=p, present=True, compatible=False, reason=detail)
        if strict:
            raise IncompatibleOnlineStateError(
                code,
                f"Incompatible online state '{p}': {detail}",
                recovery_hint=(
                    "Launch in frozen CES showcase mode (omit --online-state), or archive/remove "
                    f"the stale state file '{p}' before restarting."
                ),
            )
        return res

    try:
        with np.load(p, allow_pickle=False) as data:
            for req_key in ("state_json", "sample_phis", "sample_zs"):
                if req_key not in data.files:
                    return _fail("ONLINE_STATE_MISSING_KEYS", f"Missing required array '{req_key}'.")
            phis = np.asarray(data["sample_phis"], dtype=np.float32)
            zs = np.asarray(data["sample_zs"], dtype=np.float32)
            meta = json.loads(str(data["state_json"].item()))
    except IncompatibleOnlineStateError:
        raise
    except Exception as exc:
        return _fail("ONLINE_STATE_CORRUPT", f"Unreadable or corrupt .npz/JSON: {exc}")

    if not isinstance(meta, dict):
        return _fail("ONLINE_STATE_INVALID_META", "state_json payload is not a JSON object.")

    expected_d_phi = EMBED_DIM + PHYS_FEATURE_DIM
    if phis.ndim != 2 or phis.shape[1] != expected_d_phi:
        return _fail(
            "ONLINE_STATE_SHAPE_MISMATCH",
            f"sample_phis shape {phis.shape} does not match expected (N, {expected_d_phi}).",
        )
    if zs.ndim != 2 or zs.shape[1] != EMBED_DIM or zs.shape[0] != phis.shape[0]:
        return _fail(
            "ONLINE_STATE_SHAPE_MISMATCH",
            f"sample_zs shape {zs.shape} does not match sample_phis count {phis.shape[0]} and embed_dim {EMBED_DIM}.",
        )
    if not (np.all(np.isfinite(phis)) and np.all(np.isfinite(zs))):
        return _fail("ONLINE_STATE_NONFINITE", "Persisted online embeddings contain NaN/Inf.")

    saved_fp = str(meta.get("backbone_fingerprint") or "").strip()
    if not saved_fp:
        return _fail(
            "ONLINE_STATE_MISSING_FINGERPRINT",
            "Missing backbone_fingerprint in persisted online state (fail-closed rejection).",
        )
    if saved_fp != bundle.backbone_fingerprint:
        return _fail(
            "ONLINE_STATE_FINGERPRINT_MISMATCH",
            f"Backbone fingerprint mismatch (state={abbreviate_sha256(saved_fp)} != model={abbreviate_sha256(bundle.backbone_fingerprint)}).",
        )

    saved_base = [str(c) for c in (meta.get("base_classes") or [])]
    if saved_base != list(bundle.class_names):
        return _fail(
            "ONLINE_STATE_CLASS_MISMATCH",
            f"Base class list mismatch (state={saved_base} != model={list(bundle.class_names)}).",
        )

    enrolled = tuple(str(c) for c in (meta.get("enrolled_classes") or []))
    allowed_vocab = set(bundle.class_names) | set(enrolled)
    for sm in list(meta.get("sample_meta") or []):
        lbl = str((sm or {}).get("label") or "").strip() if isinstance(sm, dict) else ""
        if not lbl or lbl not in allowed_vocab:
            return _fail(
                "ONLINE_STATE_VOCAB_MISMATCH",
                f"Persisted sample label {lbl!r} is outside active model vocabulary.",
            )

    return OnlineStateCheckResult(
        state_path=p,
        present=True,
        compatible=True,
        reason="Compatible with active verified backbone.",
        online_updates=int(meta.get("online_updates", 0)),
        enrolled_classes=enrolled,
    )


# ---------------------------------------------------------------------------
# 3. Dynamic Auto Glove Port Detection (Never Opens Serial Ports)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlovePortDetection:
    """Result of dynamic serial port & fingertip configuration discovery for PaXini GEN4 gloves."""

    connected: bool
    ports: Tuple[str, ...]
    confirmed_paxini_ports: Tuple[str, ...]
    inferred_mode: str
    finger_config: ActiveFingerConfig
    warnings: Tuple[str, ...] = ()
    recovery_hint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "connected": bool(self.connected),
            "ports": list(self.ports),
            "confirmed_paxini_ports": list(self.confirmed_paxini_ports),
            "inferred_mode": self.inferred_mode,
            "finger_config": self.finger_config.to_dict(),
            "warnings": list(self.warnings),
            "recovery_hint": self.recovery_hint,
        }


def _probe_boards_for_finger_config(
    ports: Sequence[str],
    board_prober: Callable[[str], Mapping[str, Any]],
) -> Tuple[ActiveFingerConfig, List[str]]:
    """Query each discovered port via an injectable board prober to determine exact finger names & taxels."""
    finger_names: List[str] = []
    taxel_counts: Dict[str, int] = {}
    warnings: List[str] = []
    for port in ports:
        try:
            info = board_prober(port)
        except Exception as exc:
            warnings.append(f"Board probe failed on {port}: {exc}")
            continue
        raw_mods = info.get("finger_names") or info.get("active_modules") or ()
        raw_pts = info.get("taxel_counts") or info.get("point_counts") or {}
        for mod in raw_mods:
            name = str(mod).strip()
            if not name:
                continue
            unique_name = name
            suffix = 2
            while unique_name in taxel_counts:
                unique_name = f"{name}#{suffix}"
                suffix += 1
            finger_names.append(unique_name)
            taxel_counts[unique_name] = int(raw_pts.get(name, raw_pts.get(unique_name, SPATIAL_TAXELS)))
    cfg = build_active_finger_config(finger_names, taxel_counts, source="board_probe")
    if cfg.n_fingers > 0 and not cfg.is_supported:
        warnings.append(
            f"Unexpected glove configuration detected: {cfg.display_banner} "
            f"(expected 2 or 4 fingers with {SPATIAL_TAXELS} taxels each)."
        )
    return cfg, warnings


def detect_glove_ports(
    *,
    port_lister: Optional[Callable[[], Sequence[PortInfo]]] = None,
    glob_fn: Optional[Callable[[str], Sequence[str]]] = None,
    board_prober: Optional[Callable[[str], Mapping[str, Any]]] = None,
    explicit_ports: Optional[Sequence[str]] = None,
) -> GlovePortDetection:
    """Dynamically discover PaXini GEN4 glove USB-serial ports without opening serial ports."""
    disconnected_cfg = build_active_finger_config((), source="disconnected")

    if explicit_ports is not None:
        cleaned = tuple(dict.fromkeys(str(p).strip() for p in explicit_ports if str(p).strip()))
        if not cleaned:
            return GlovePortDetection(
                connected=False,
                ports=(),
                confirmed_paxini_ports=(),
                inferred_mode="disconnected",
                finger_config=disconnected_cfg,
                warnings=("Explicit --ports argument was empty.",),
                recovery_hint="Omit --ports for automatic discovery or pass a valid /dev/cu.usbmodem* path.",
            )
        probe_warnings: List[str] = []
        if board_prober is not None:
            fcfg, probe_warnings = _probe_boards_for_finger_config(cleaned, board_prober)
            mode = fcfg.config_label
        else:
            mode = (
                "4finger_dual_board"
                if len(cleaned) == 2
                else ("2finger_single_board" if len(cleaned) == 1 else f"multi_board_{len(cleaned)}")
            )
            fcfg = ActiveFingerConfig(
                n_fingers=0,
                finger_names=(),
                taxel_counts={},
                taxels_per_finger=SPATIAL_TAXELS,
                total_taxels=0,
                config_label=mode,
                is_supported=(len(cleaned) in (1, 2)),
                dome_panel_count=2 if len(cleaned) == 1 else (4 if len(cleaned) == 2 else 0),
                display_banner=f"{len(cleaned)} board(s) detected · finger inventory pending board handshake",
                source="port_heuristic",
            )
        return GlovePortDetection(
            connected=True,
            ports=cleaned,
            confirmed_paxini_ports=(),
            inferred_mode=mode,
            finger_config=fcfg,
            warnings=tuple(probe_warnings),
            recovery_hint="",
        )

    candidates: List[Tuple[PortInfo, bool]] = []
    warnings: List[str] = []
    try:
        candidates = discover_candidate_ports(port_lister=port_lister)
    except Exception as exc:
        warnings.append(f"Port enumeration fallback activated ({exc}).")

    ports_out: List[str] = [p.device for p, _ in candidates]
    confirmed_out: List[str] = [p.device for p, is_conf in candidates if is_conf]

    if not ports_out and (glob_fn is not None or (port_lister is None and sys.platform != "win32")):
        gfn = glob_fn if glob_fn is not None else _glob_mod.glob
        found_glob: List[str] = []
        for pattern in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"):
            try:
                found_glob.extend(str(p) for p in gfn(pattern))
            except Exception:
                continue
        ports_out = sorted(set(found_glob))

    if not ports_out:
        return GlovePortDetection(
            connected=False,
            ports=(),
            confirmed_paxini_ports=(),
            inferred_mode="disconnected",
            finger_config=disconnected_cfg,
            warnings=tuple(warnings),
            recovery_hint=(
                "Plug in the PaXini GEN4 glove via a verified USB data cable (never a 5A PD charging-only cable), "
                "wait 2 seconds, and retry — or launch with --replay <fixture> for offline REPLAY playback."
            ),
        )

    if board_prober is not None:
        fcfg, probe_warnings = _probe_boards_for_finger_config(ports_out, board_prober)
        warnings.extend(probe_warnings)
        inferred = fcfg.config_label
    else:
        if len(ports_out) == 1:
            inferred = "2finger_single_board"
            est_domes = 2
        elif len(ports_out) == 2:
            inferred = "4finger_dual_board"
            est_domes = 4
        else:
            inferred = f"multi_board_{len(ports_out)}"
            est_domes = 0
            warnings.append(f"Detected {len(ports_out)} USB serial ports; verify only PaXini boards are attached.")
        fcfg = ActiveFingerConfig(
            n_fingers=0,
            finger_names=(),
            taxel_counts={},
            taxels_per_finger=SPATIAL_TAXELS,
            total_taxels=0,
            config_label=inferred,
            is_supported=(len(ports_out) in (1, 2)),
            dome_panel_count=est_domes,
            display_banner=f"{len(ports_out)} board(s) detected · finger inventory pending board handshake",
            source="port_heuristic",
        )

    return GlovePortDetection(
        connected=True,
        ports=tuple(ports_out),
        confirmed_paxini_ports=tuple(confirmed_out),
        inferred_mode=inferred,
        finger_config=fcfg,
        warnings=tuple(warnings),
        recovery_hint="",
    )


# ---------------------------------------------------------------------------
# 4. Offline Readiness Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OfflineReadinessReport:
    """Self-contained pre-flight readiness check requiring zero internet or webcam."""

    ready: bool
    mode: str
    is_replay: bool
    offline_mode_enforced: bool
    camera_disabled: bool
    cloud_sync_disabled: bool
    model_ok: bool
    model_summary: Optional[Dict[str, Any]]
    online_state_ok: bool
    online_state_detail: str
    rerun_sdk_ok: bool
    rerun_cli_path: Optional[str]
    abstention_gate_ok: bool
    abstention_gate_detail: str
    glove_detection: Optional[GlovePortDetection]
    replay_fixture_path: Optional[str]
    replay_episode_count: int
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ready": bool(self.ready),
            "mode": self.mode,
            "is_replay": bool(self.is_replay),
            "offline_mode_enforced": bool(self.offline_mode_enforced),
            "camera_disabled": bool(self.camera_disabled),
            "cloud_sync_disabled": bool(self.cloud_sync_disabled),
            "model_ok": bool(self.model_ok),
            "model_summary": self.model_summary,
            "online_state_ok": bool(self.online_state_ok),
            "online_state_detail": self.online_state_detail,
            "rerun_sdk_ok": bool(self.rerun_sdk_ok),
            "rerun_cli_path": self.rerun_cli_path,
            "abstention_gate_ok": bool(self.abstention_gate_ok),
            "abstention_gate_detail": self.abstention_gate_detail,
            "glove_detection": self.glove_detection.to_dict() if self.glove_detection else None,
            "replay_fixture_path": self.replay_fixture_path,
            "replay_episode_count": int(self.replay_episode_count),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def resolve_rerun_cli(
    *,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    python_executable: Optional[str] = None,
) -> Optional[str]:
    """Locate the local ``rerun`` viewer binary inside the active venv or PATH (zero network)."""
    py_exe = Path(python_executable or sys.executable)
    venv_bin_rerun = py_exe.parent / ("rerun.exe" if sys.platform == "win32" else "rerun")
    if venv_bin_rerun.exists() and os.access(venv_bin_rerun, os.X_OK):
        return str(venv_bin_rerun)
    ensure_rerun_on_path()
    found = which_fn("rerun")
    return str(found) if found else None


def check_ws_a_abstention_gate_available() -> Tuple[bool, str]:
    """Fail-closed probe confirming WS-A's ``evaluate_bread_abstention`` is importable."""
    try:
        from .challenge_runner import evaluate_bread_abstention

        if not callable(evaluate_bread_abstention):
            return False, "paxini_grip.challenge_runner.evaluate_bread_abstention is not callable"
        return True, "paxini_grip.challenge_runner.evaluate_bread_abstention available"
    except Exception as exc:
        return False, f"Cannot import paxini_grip.challenge_runner.evaluate_bread_abstention: {exc}"


def verify_offline_readiness(
    *,
    mode: str = "blind",
    model_path: Path | str = DEFAULT_SHOWCASE_MODEL,
    expected_sha256: Optional[str] = None,
    online_state_path: Optional[Path | str] = None,
    replay_fixture: Optional[Path | str] = None,
    derive_2f: bool = False,
    require_glove: bool = True,
    require_rerun_cli: bool = True,
    port_lister: Optional[Callable[[], Sequence[PortInfo]]] = None,
    glob_fn: Optional[Callable[[str], Sequence[str]]] = None,
    board_prober: Optional[Callable[[str], Mapping[str, Any]]] = None,
    explicit_ports: Optional[Sequence[str]] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    rerun_import_check: Optional[Callable[[], bool]] = None,
    abstention_gate_check: Optional[Callable[[], Tuple[bool, str]]] = None,
) -> OfflineReadinessReport:
    """Verify full offline showcase readiness with zero network or webcam dependencies."""
    errors: List[str] = []
    warnings: List[str] = []

    try:
        norm_mode = cli_mode_name(mode)
    except ShowcaseConfigError as exc:
        norm_mode = str(mode or "blind").strip().lower()
        errors.append(str(exc))

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PAXINI_OFFLINE", "1")

    model_bundle: Optional[VerifiedModelBundle] = None
    model_ok = False
    try:
        model_bundle = load_verified_showcase_model(
            model_path,
            expected_sha256=expected_sha256,
            allow_legacy_v1=False,
            run_self_test=True,
        )
        model_ok = True
    except ShowcaseRuntimeError as exc:
        errors.append(str(exc))

    online_state_ok = True
    online_state_detail = "Skipped (model verification failed)."
    if model_bundle is not None:
        os_check = validate_online_state_compatibility(online_state_path, model_bundle, strict=False)
        online_state_ok = os_check.compatible
        online_state_detail = os_check.reason
        if not os_check.compatible:
            errors.append(f"[ONLINE_STATE_INCOMPATIBLE] {os_check.reason}")

    if rerun_import_check is not None:
        rerun_sdk_ok = bool(rerun_import_check())
    else:
        try:
            import rerun  # noqa: F401
            import rerun.blueprint  # noqa: F401

            rerun_sdk_ok = True
        except Exception:
            rerun_sdk_ok = False
    if not rerun_sdk_ok:
        errors.append("rerun-sdk is not installed in the active Python environment.")

    rerun_cli = resolve_rerun_cli(which_fn=which_fn)
    if require_rerun_cli and not rerun_cli:
        errors.append("Rerun viewer executable (`rerun`) not found in .venv/bin or PATH.")
    elif not rerun_cli:
        warnings.append("Rerun viewer CLI not found (headless --no-viewer mode only).")

    gate_check = abstention_gate_check or check_ws_a_abstention_gate_available
    abstention_gate_ok, abstention_gate_detail = gate_check()
    if not abstention_gate_ok:
        errors.append(
            f"[ABSTENTION_GATE_UNAVAILABLE] {abstention_gate_detail} "
            "(fail-closed: refusing to run without WS-A abstention gate)."
        )

    is_replay = replay_fixture is not None
    replay_ep_count = 0
    glove_det: Optional[GlovePortDetection] = None
    if is_replay:
        try:
            eps = load_replay_fixture(replay_fixture, derive_2f=derive_2f)  # type: ignore[arg-type]
            replay_ep_count = len(eps)
        except ShowcaseRuntimeError as exc:
            errors.append(str(exc))
    else:
        glove_det = detect_glove_ports(
            port_lister=port_lister,
            glob_fn=glob_fn,
            board_prober=board_prober,
            explicit_ports=explicit_ports,
        )
        warnings.extend(glove_det.warnings)
        if require_glove and not glove_det.connected:
            errors.append(f"[GLOVE_NOT_FOUND] No PaXini glove detected. {glove_det.recovery_hint}")
        elif (
            glove_det.connected
            and model_bundle is not None
            and glove_det.finger_config.n_fingers > 0
            and glove_det.finger_config.n_fingers not in model_bundle.supported_finger_counts
        ):
            errors.append(
                f"[CONFIGURATION_MISMATCH] Active glove ({glove_det.finger_config.display_banner}) "
                f"is incompatible with model supported finger counts {list(model_bundle.supported_finger_counts)}."
            )

    return OfflineReadinessReport(
        ready=(len(errors) == 0),
        mode=norm_mode,
        is_replay=is_replay,
        offline_mode_enforced=True,
        camera_disabled=True,
        cloud_sync_disabled=True,
        model_ok=model_ok,
        model_summary=model_bundle.to_summary_dict() if model_bundle else None,
        online_state_ok=online_state_ok,
        online_state_detail=online_state_detail,
        rerun_sdk_ok=rerun_sdk_ok,
        rerun_cli_path=rerun_cli,
        abstention_gate_ok=abstention_gate_ok,
        abstention_gate_detail=abstention_gate_detail,
        glove_detection=glove_det,
        replay_fixture_path=str(replay_fixture) if replay_fixture is not None else None,
        replay_episode_count=replay_ep_count,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# 5. Recorded Tactile Fixture Replay Loader (Delegates to showcase_flow)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayFrame:
    """Single 91 Hz tactile frame emitted from a recorded fixture (always tagged REPLAY)."""

    frame_index: int
    total_frames: int
    timestamp_s: float
    finger_names: Tuple[str, ...]
    forces_n: Dict[str, Tuple[float, float, float]]
    distributed_lsb: Dict[str, List[Tuple[int, int, int]]]
    contact_metrics: Dict[str, Tuple[float, float, float]]
    episode_id: str
    fixture_path: str
    is_replay: bool = True
    source_provenance: str = REPLAY_PROVENANCE
    replay_label: str = REPLAY_LABEL
    replay_banner: str = REPLAY_BANNER

    def __post_init__(self) -> None:
        if not self.is_replay or self.source_provenance != REPLAY_PROVENANCE:
            raise ValueError("ReplayFrame must always set is_replay=True and source_provenance='recorded_replay'")


@dataclass(frozen=True)
class ReplayEpisode:
    """Loaded recorded tactile `.npz` episode with immutable REPLAY provenance."""

    episode_id: str
    fixture_path: Path
    fixture_sha256_short: str
    finger_names: Tuple[str, ...]
    finger_config: ActiveFingerConfig
    timestamps_s: np.ndarray
    tactile_taxels: np.ndarray
    resultant_wrench: np.ndarray
    contact_metrics: np.ndarray
    metadata: Dict[str, Any]
    is_synthetic: bool = False
    is_derived: bool = False
    derived_from_layout: Optional[str] = None
    replay_source: Optional[ReplaySource] = None
    is_replay: bool = True
    source_provenance: str = REPLAY_PROVENANCE
    replay_label: str = REPLAY_LABEL
    replay_banner: str = REPLAY_BANNER

    @property
    def n_frames(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def n_fingers(self) -> int:
        return len(self.finger_names)

    @property
    def declared_product(self) -> Optional[str]:
        raw = str(self.metadata.get("ground_truth_class") or self.metadata.get("object_label") or "").strip()
        if not raw:
            return None
        prod, _ = parse_class_label(raw)
        return prod or None

    def to_episode_tensors(self) -> EpisodeTensors:
        return extract_episode_tensors(
            self.timestamps_s,
            self.tactile_taxels,
            self.resultant_wrench,
            self.contact_metrics,
            finger_names=list(self.finger_names),
        )

    def to_touch_and_source(self) -> Tuple[TouchRecording, HardwareHealth, ReplaySource]:
        touch = touch_from_runtime_episode(self)
        if self.is_derived and self.derived_from_layout:
            fingers = self.finger_config.to_finger_configuration()
            touch = TouchRecording(
                touch.timestamps_s,
                touch.taxels_lsb,
                touch.wrench_n,
                touch.contact_metrics,
                fingers,
                touch.sample_rate_hz,
                touch.episode_id,
            )
        else:
            fingers = touch.fingers

        health = HardwareHealth(
            source=DataSource.REPLAY,
            fingers=fingers,
            sample_rate_hz=touch.sample_rate_hz,
            firmware=str(self.metadata["firmware"]) if self.metadata.get("firmware") else None,
            calibrated=None,
            faults=tuple(str(f) for f in self.metadata.get("sensor_faults", []) or []),
        )
        if self.replay_source is not None:
            source = self.replay_source
            if fingers.is_derived and not source.derived_view:
                source = source.with_derived_view(fingers.derived_notice)
        else:
            if self.is_synthetic:
                prov = Provenance.SYNTHETIC
            elif self.metadata.get("source_archive") or self.metadata.get("recorded_at_utc") or self.metadata.get("dataset_repo"):
                prov = Provenance.RECORDED
            else:
                prov = Provenance.UNVERIFIED
            source = ReplaySource(
                path=self.fixture_path,
                provenance=prov,
                episode_id=self.episode_id,
                recorded_at_utc=str(self.metadata.get("recorded_at_utc") or ""),
                declared_label=str(self.metadata.get("ground_truth_class") or self.metadata.get("object_label") or ""),
                derived_view=fingers.derived_notice if fingers.is_derived else "",
            )
        return touch, health, source

    def iter_frames(self) -> Iterator[ReplayFrame]:
        """Yield frame-by-frame tactile snapshots, every single one stamped ``is_replay=True``."""
        total = self.n_frames
        for ti in range(total):
            forces: Dict[str, Tuple[float, float, float]] = {}
            dist: Dict[str, List[Tuple[int, int, int]]] = {}
            metrics: Dict[str, Tuple[float, float, float]] = {}
            for fi, fname in enumerate(self.finger_names):
                fx, fy, fz = self.resultant_wrench[ti, fi]
                forces[fname] = (float(fx), float(fy), float(fz))
                pts = self.tactile_taxels[ti, fi]
                dist[fname] = [(int(p[0]), int(p[1]), int(p[2])) for p in pts]
                a, kpa, sh = self.contact_metrics[ti, fi]
                metrics[fname] = (float(a), float(kpa), float(sh))
            yield ReplayFrame(
                frame_index=ti,
                total_frames=total,
                timestamp_s=float(self.timestamps_s[ti]),
                finger_names=self.finger_names,
                forces_n=forces,
                distributed_lsb=dist,
                contact_metrics=metrics,
                episode_id=self.episode_id,
                fixture_path=str(self.fixture_path),
                is_replay=True,
                source_provenance=REPLAY_PROVENANCE,
                replay_label=REPLAY_LABEL,
                replay_banner=self.replay_banner,
            )


def derive_two_finger_episode(
    episode: ReplayEpisode,
    *,
    target_fingers: Tuple[str, str] = ("Index-Tip", "Middle-Tip"),
) -> ReplayEpisode:
    """Slice a multi-finger ``ReplayEpisode`` into a clearly-labelled ``DERIVED`` 2F view via ``FingerConfiguration.select``."""
    base_cfg = episode.finger_config.to_finger_configuration()
    try:
        derived_fcfg, idx = base_cfg.select(target_fingers)
    except Exception as exc:
        raise ReplayFixtureError("REPLAY_CANNOT_DERIVE_2F", str(exc)) from exc

    sel = list(idx)
    derived_cfg = ActiveFingerConfig.from_finger_configuration(derived_fcfg, source="derived_replay_fixture")
    base_banner = (
        "REPLAY [SYNTHETIC TEST FIXTURE — NOT REAL RECORDING]"
        if episode.is_synthetic
        else REPLAY_BANNER
    )
    eff_banner = f"{base_banner} · {derived_fcfg.derived_badge} (NOT REAL 2F HARDWARE) ({derived_cfg.display_banner})"
    tagged_meta = dict(episode.metadata)
    tagged_meta["finger_names"] = list(derived_fcfg.names)
    tagged_meta["is_derived"] = True
    tagged_meta["derived_from_layout"] = derived_fcfg.derived_from
    tagged_meta["replay_banner"] = eff_banner
    tagged_meta["finger_config"] = derived_cfg.to_dict()

    src = episode.replay_source.with_derived_view(derived_fcfg.derived_notice) if episode.replay_source is not None else None
    return ReplayEpisode(
        episode_id=f"{episode.episode_id}_derived_2f",
        fixture_path=episode.fixture_path,
        fixture_sha256_short=episode.fixture_sha256_short,
        finger_names=derived_fcfg.names,
        finger_config=derived_cfg,
        timestamps_s=episode.timestamps_s,
        tactile_taxels=episode.tactile_taxels[:, sel, :, :],
        resultant_wrench=episode.resultant_wrench[:, sel, :],
        contact_metrics=episode.contact_metrics[:, sel, :],
        metadata=tagged_meta,
        is_synthetic=episode.is_synthetic,
        is_derived=True,
        derived_from_layout=derived_fcfg.derived_from,
        replay_source=src,
        is_replay=True,
        source_provenance=REPLAY_PROVENANCE,
        replay_label=REPLAY_LABEL,
        replay_banner=eff_banner,
    )


def _replay_episode_from_recorded_fixture(
    npz_path: Path,
    manifest_path: Path,
    *,
    episode_id: Optional[str] = None,
) -> ReplayEpisode:
    """Delegate real recorded fixture loading & SHA-256 verification directly to ``showcase_flow.load_recorded_fixture``."""
    try:
        touch, _health, source = load_recorded_fixture(npz_path, manifest_path)
    except Exception as exc:
        raise ReplayFixtureError("REPLAY_FIXTURE_INVALID", str(exc)) from exc

    cfg = ActiveFingerConfig.from_finger_configuration(touch.fingers, source="replay_fixture")
    is_synth = source.provenance is Provenance.SYNTHETIC
    eff_banner = f"{source.banner} ({cfg.display_banner})"
    met = (
        np.asarray(touch.contact_metrics, dtype=np.float32)
        if touch.contact_metrics is not None
        else np.zeros((touch.n_frames, touch.fingers.count, 3), dtype=np.float32)
    )
    meta: Dict[str, Any] = {
        "episode_id": episode_id or npz_path.stem,
        "source_episode": source.episode_id,
        "finger_names": list(touch.fingers.names),
        "ground_truth_class": source.declared_label,
        "recorded_at_utc": source.recorded_at_utc,
        "dataset_repo": source.dataset,
        "sha256_verified": source.sha256_verified,
        "is_replay": True,
        "is_synthetic": is_synth,
        "is_derived": False,
        "source_provenance": REPLAY_PROVENANCE,
        "replay_label": REPLAY_LABEL,
        "replay_banner": eff_banner,
        "finger_config": cfg.to_dict(),
    }
    return ReplayEpisode(
        episode_id=str(episode_id or npz_path.stem),
        fixture_path=npz_path,
        fixture_sha256_short=abbreviate_sha256(compute_file_sha256(npz_path), 12),
        finger_names=touch.fingers.names,
        finger_config=cfg,
        timestamps_s=np.asarray(touch.timestamps_s, dtype=np.float64),
        tactile_taxels=np.asarray(touch.taxels_lsb, dtype=np.int16),
        resultant_wrench=np.asarray(touch.wrench_n, dtype=np.float32),
        contact_metrics=met,
        metadata=meta,
        is_synthetic=is_synth,
        is_derived=False,
        derived_from_layout=None,
        replay_source=source,
        is_replay=True,
        source_provenance=REPLAY_PROVENANCE,
        replay_label=REPLAY_LABEL,
        replay_banner=eff_banner,
    )


def _load_single_replay_npz(
    npz_path: Path,
    *,
    episode_id: Optional[str] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> ReplayEpisode:
    if not npz_path.exists() or not npz_path.is_file():
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_MISSING",
            f"Replay fixture file not found: {npz_path}",
            recovery_hint="Pass a valid recorded .npz episode or dataset directory to --replay.",
        )

    # Prefer showcase_flow.load_recorded_fixture when a sibling recorded-fixtures manifest lists this file
    sibling_manifest = npz_path.with_name("manifest.json")
    if sibling_manifest.is_file() and extra_meta is None:
        try:
            m_obj = json.loads(sibling_manifest.read_text(encoding="utf-8"))
            if isinstance(m_obj, dict) and isinstance(m_obj.get("fixtures"), list):
                if any(isinstance(e, dict) and str(e.get("file")) == npz_path.name for e in m_obj["fixtures"]):
                    return _replay_episode_from_recorded_fixture(npz_path, sibling_manifest, episode_id=episode_id)
        except ReplayFixtureError:
            raise
        except Exception:
            pass

    meta: Dict[str, Any] = dict(extra_meta or {})
    sibling_meta = npz_path.with_name(f"{npz_path.stem}_meta.json")
    if sibling_meta.exists():
        try:
            loaded_meta = json.loads(sibling_meta.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                meta.update(loaded_meta)
        except Exception as exc:
            raise ReplayFixtureError(
                "REPLAY_META_CORRUPT",
                f"Corrupt replay metadata JSON at {sibling_meta}: {exc}",
                recovery_hint="Fix or restore the fixture metadata file from the offline backup bundle.",
            ) from exc

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            for req in ("timestamps_s", "tactile_taxels", "resultant_wrench"):
                if req not in data.files:
                    raise ValueError(f"Missing required array '{req}'")
            ts = np.asarray(data["timestamps_s"], dtype=np.float64)
            tax = np.asarray(data["tactile_taxels"], dtype=np.int16)
            wr = np.asarray(data["resultant_wrench"], dtype=np.float32)
            if "contact_metrics" in data.files:
                met = np.asarray(data["contact_metrics"], dtype=np.float32)
            else:
                met = np.zeros((ts.shape[0], wr.shape[1], 3), dtype=np.float32)
    except ReplayFixtureError:
        raise
    except Exception as exc:
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_CORRUPT",
            f"Failed to read tactile replay fixture {npz_path}: {exc}",
            recovery_hint="Verify the fixture is a valid recorded PaXini 91 Hz .npz episode.",
        ) from exc

    if ts.ndim != 1 or ts.shape[0] < 4:
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_TOO_SHORT",
            f"Replay fixture {npz_path} has invalid timestamps shape {ts.shape} (need >= 4 frames).",
        )
    if tax.ndim != 4 or tax.shape[0] != ts.shape[0] or tax.shape[2] != SPATIAL_TAXELS or tax.shape[3] != 3:
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_SHAPE_INVALID",
            f"Replay fixture {npz_path} tactile_taxels shape {tax.shape} expected (T, F, {SPATIAL_TAXELS}, 3).",
        )
    if wr.ndim != 3 or wr.shape[0] != ts.shape[0] or wr.shape[1] != tax.shape[1] or wr.shape[2] != 3:
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_SHAPE_INVALID",
            f"Replay fixture {npz_path} resultant_wrench shape {wr.shape} does not match tactile_taxels {tax.shape}.",
        )
    if met.shape != (ts.shape[0], tax.shape[1], 3):
        met = np.zeros((ts.shape[0], tax.shape[1], 3), dtype=np.float32)

    try:
        fcfg = FingerConfiguration.from_replay(meta, tax.shape)
    except Exception as exc:
        raise ReplayFixtureError(
            "REPLAY_FINGER_NAMES_MISSING",
            f"Replay fixture {npz_path} metadata finger configuration invalid: {exc} "
            "(guessing a hardcoded finger layout is forbidden).",
            recovery_hint="Include finger_names in the fixture's *_meta.json or sibling manifest.json.",
        ) from exc

    derived_from = str(meta.get("derived_from_layout") or "").strip() or None
    finger_config = build_active_finger_config(
        fcfg.names,
        dict(zip(fcfg.names, fcfg.taxels_per_finger)),
        source="derived_replay_fixture" if derived_from else "replay_fixture",
        default_taxels=SPATIAL_TAXELS,
        derived_from_layout=derived_from,
    )

    ep_id = str(episode_id or meta.get("episode_id") or npz_path.stem)
    raw_prov_str = str(meta.get("source_provenance") or meta.get("provenance") or "").strip().lower()
    is_synthetic = bool(
        meta.get("is_synthetic", False)
        or raw_prov_str in (SourceProvenance.SYNTHETIC_FIXTURE.value, "synthetic")
        or "synthetic" in str(meta.get("synthetic_notice") or "").lower()
    )
    derived_tag = " · DERIVED 2-FINGER VIEW (NOT REAL 2F HARDWARE)" if derived_from else ""
    eff_banner = (
        f"REPLAY [SYNTHETIC TEST FIXTURE — NOT REAL RECORDING]{derived_tag} ({finger_config.display_banner})"
        if is_synthetic
        else f"{REPLAY_BANNER}{derived_tag} ({finger_config.display_banner})"
    )

    tagged_meta = dict(meta)
    tagged_meta["is_replay"] = True
    tagged_meta["is_synthetic"] = is_synthetic
    tagged_meta["is_derived"] = bool(derived_from)
    tagged_meta["derived_from_layout"] = derived_from
    tagged_meta["source_provenance"] = REPLAY_PROVENANCE
    tagged_meta["replay_label"] = REPLAY_LABEL
    tagged_meta["replay_banner"] = eff_banner
    tagged_meta["replay_fixture_path"] = str(npz_path)
    tagged_meta["finger_config"] = finger_config.to_dict()

    return ReplayEpisode(
        episode_id=ep_id,
        fixture_path=npz_path,
        fixture_sha256_short=abbreviate_sha256(compute_file_sha256(npz_path), 12),
        finger_names=fcfg.names,
        finger_config=finger_config,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        metadata=tagged_meta,
        is_synthetic=is_synthetic,
        is_derived=bool(derived_from),
        derived_from_layout=derived_from,
        replay_source=None,
        is_replay=True,
        source_provenance=REPLAY_PROVENANCE,
        replay_label=REPLAY_LABEL,
        replay_banner=eff_banner,
    )


def load_replay_fixture(
    fixture_path: Path | str,
    *,
    episode_id: Optional[str] = None,
    derive_2f: bool = False,
) -> List[ReplayEpisode]:
    """Load one recorded `.npz` episode or a recorded fixture/dataset directory (`manifest.json`)."""
    p = Path(fixture_path)
    if not p.exists():
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_MISSING",
            f"Replay fixture path does not exist: {p}",
            recovery_hint="Provide a recorded .npz episode or dataset folder from the offline CES backup bundle.",
        )

    episodes: List[ReplayEpisode] = []
    if p.is_file():
        if p.suffix.lower() != ".npz":
            raise ReplayFixtureError(
                "REPLAY_FIXTURE_UNSUPPORTED_EXT",
                f"Unsupported replay fixture extension '{p.suffix}' for {p} (expected .npz or dataset directory).",
                recovery_hint="Export or select a 91 Hz .npz tactile episode fixture.",
            )
        episodes.append(_load_single_replay_npz(p, episode_id=episode_id))
    else:
        manifest_p = p / "manifest.json"
        if manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ReplayFixtureError(
                    "REPLAY_MANIFEST_CORRUPT",
                    f"Corrupt replay dataset manifest at {manifest_p}: {exc}",
                ) from exc

            if isinstance(manifest.get("fixtures"), list):
                for entry in manifest["fixtures"]:
                    if not isinstance(entry, dict):
                        continue
                    fname = str(entry.get("file") or "")
                    if not fname:
                        continue
                    cand = p / fname
                    eid = str(entry.get("episode_id") or cand.stem)
                    if episode_id and eid != episode_id and cand.stem != episode_id:
                        continue
                    if not cand.exists():
                        continue
                    episodes.append(_replay_episode_from_recorded_fixture(cand, manifest_p, episode_id=eid))
            else:
                entries = list(manifest.get("episodes") or [])
                manifest_fingers = manifest.get("finger_names")
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    eid = str(entry.get("episode_id") or "")
                    if episode_id and eid != episode_id:
                        continue
                    rel = str(entry.get("npz_path") or f"episodes/{eid}.npz")
                    cand = p / rel
                    if not cand.exists():
                        continue
                    extra = dict(entry)
                    if manifest_fingers and "finger_names" not in extra:
                        extra["finger_names"] = manifest_fingers
                    episodes.append(_load_single_replay_npz(cand, episode_id=eid or None, extra_meta=extra))
        else:
            search_root = p / "episodes" if (p / "episodes").is_dir() else p
            for cand in sorted(search_root.glob("*.npz")):
                if episode_id and cand.stem != episode_id:
                    continue
                episodes.append(_load_single_replay_npz(cand))

    if not episodes:
        raise ReplayFixtureError(
            "REPLAY_FIXTURE_EMPTY",
            f"No recorded tactile .npz episodes found in {p}"
            + (f" matching episode_id={episode_id!r}" if episode_id else ""),
            recovery_hint="Verify the offline backup replay directory contains recorded .npz episodes.",
        )

    if derive_2f:
        episodes = [derive_two_finger_episode(ep) if ep.n_fingers > 2 else ep for ep in episodes]
    return episodes


# ---------------------------------------------------------------------------
# 6. Failure-Recovery State Machine & Handlers (All 14 Scenarios + WS-A Gate)
# ---------------------------------------------------------------------------


class ShowcaseHealthState:
    """Canonical showcase health & recovery states."""

    READY = "READY"
    LIVE = "LIVE"
    REPLAY = "REPLAY"
    GLOVE_DISCONNECTED = "GLOVE_DISCONNECTED"
    RECONNECTING = "RECONNECTING"
    VIEWER_CLOSED = "VIEWER_CLOSED"
    SENSOR_DRIFT_WARN = "SENSOR_DRIFT_WARN"
    INCOMPLETE_RELEASE = "INCOMPLETE_RELEASE"
    OOD_UNKNOWN = "OOD_UNKNOWN"
    NOT_BREAD = "NOT_BREAD"
    UNCERTAIN_PREDICTION = "UNCERTAIN_PREDICTION"
    CONFIGURATION_MISMATCH = "CONFIGURATION_MISMATCH"
    FATAL_STARTUP_ERROR = "FATAL_STARTUP_ERROR"


@dataclass(frozen=True)
class RecoveryAction:
    """Structured failure-recovery decision mapped to a Section 37 scenario."""

    scenario_id: int
    scenario_name: str
    state: str
    severity: str  # info | warn | error | fatal
    banner_title: str
    operator_message: str
    recovery_steps: Tuple[str, ...]
    can_continue: bool
    discard_in_flight_episode: bool = False
    requires_recalibration: bool = False
    requires_viewer_respawn: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": int(self.scenario_id),
            "scenario_name": self.scenario_name,
            "state": self.state,
            "severity": self.severity,
            "banner_title": self.banner_title,
            "operator_message": self.operator_message,
            "recovery_steps": list(self.recovery_steps),
            "can_continue": bool(self.can_continue),
            "discard_in_flight_episode": bool(self.discard_in_flight_episode),
            "requires_recalibration": bool(self.requires_recalibration),
            "requires_viewer_respawn": bool(self.requires_viewer_respawn),
            "details": dict(self.details),
        }


def format_showcase_startup_banner(
    bundle: VerifiedModelBundle,
    *,
    mode: ShowcaseMode | str,
    finger_specs: Sequence[Tuple[str, str]] = (),
    n_pts_by_name: Optional[Mapping[str, int]] = None,
    is_replay: bool = False,
    online_state_path: Optional[Path | str] = None,
) -> List[str]:
    """Reuse WS-A's ``challenge_runner._format_startup_summary_lines`` for the Gen 5 startup banner."""
    from .challenge_runner import _format_startup_summary_lines

    sc_mode = resolve_showcase_mode(mode)
    prof = mode_profile(sc_mode)
    adapter_shim = SimpleNamespace(backbone=bundle.model, class_names=list(bundle.class_names))
    pts_map = {str(k): int(v) for k, v in (n_pts_by_name or {}).items()}
    online_status = (
        f"ENABLED ({online_state_path})"
        if online_state_path is not None
        else "DISABLED (frozen CES showcase — no Tier-1 online state)"
    )
    lines = _format_startup_summary_lines(
        adapter_shim,  # type: ignore[arg-type]
        model_path=bundle.model_path,
        finger_specs=list(finger_specs),
        n_pts_by_name=pts_map,
        run_mode="eval",
        is_eval_mode=(online_state_path is None),
        game_mode=False,
        is_blind=prof.is_blind,
        explore=(sc_mode is ShowcaseMode.ACTIVE_EXPLORATION),
        min_touches=prof.min_touches,
        max_touches=prof.max_touches,
        votes=1,
        online_status=online_status,
    )
    # CES showcase never uses a webcam: Mode B is known-product QA (0% vision, never labelled blind).
    if sc_mode is ShowcaseMode.KNOWN_PRODUCT_QA:
        lines = [ln.replace("CAMERA + TOUCH", "KNOWN-PRODUCT QA (0% vision)") for ln in lines]
    else:
        lines = [ln.replace("CAMERA + TOUCH", "PURE TOUCH (0% vision)") for ln in lines]
    lines.append(
        f"  File SHA-256   : {bundle.sha256_short} ({bundle.sha256}) | Name: {bundle.model_path.stem}"
    )
    lines.append(
        f"  Showcase Mode  : {prof.badge} | Source: {'REPLAY' if is_replay else 'LIVE GLOVE'} | Offline: YES"
    )
    return lines


def _model_output_with_ws_a_gate(
    pred: BlindPrediction,
    *,
    peak_area_mm2: Optional[float] = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> ModelOutput:
    ev = evaluate_ws_a_gate_detail(
        pred,
        peak_area_mm2=peak_area_mm2,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
    )
    return model_output_from_prediction(pred, gate=ev.decision, gate_reason=ev.reason)


def _canonical_qa_status(
    outcome: PredictionOutcome,
    pred: Optional[BlindPrediction],
    model_identity: Optional[ModelIdentity],
) -> str:
    """Return a single canonical machine-readable QA status code across all modes (A/B/C)."""
    if outcome is PredictionOutcome.NOT_BREAD:
        return "NOT_BREAD"
    if outcome is PredictionOutcome.OUT_OF_DISTRIBUTION:
        return "OUT_OF_DISTRIBUTION"
    if outcome is PredictionOutcome.UNCERTAIN:
        return "UNCERTAIN"
    if outcome is PredictionOutcome.NO_MODEL_OUTPUT:
        return "NO_MODEL_OUTPUT"
    if pred is not None:
        if model_identity is not None and pred.predicted_class in model_identity.qa_status_map:
            return str(model_identity.qa_status_map[pred.predicted_class])
        return str(pred.qa_status)
    return "UNKNOWN"


def assess_showcase_prediction(
    pred: BlindPrediction,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
    model_identity: Optional[ModelIdentity] = None,
    mode: ShowcaseMode | str = ShowcaseMode.BLIND_IDENTIFICATION,
    product: Optional[str] = None,
    n_fingers: int = 4,
    is_derived: bool = False,
    peak_area_mm2: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify a tactile prediction strictly through ``showcase_flow`` + WS-A's abstention gate.

    P0 Honesty: When abstaining (``NOT_BREAD``, ``OUT_OF_DISTRIBUTION``, ``UNCERTAIN``),
    user-facing class labels, confidence percentages, and numeric margin figures are omitted.
    """
    model_out = _model_output_with_ws_a_gate(
        pred,
        peak_area_mm2=peak_area_mm2,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
    )
    ranked = sorted(pred.probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_prob = float(ranked[0][1]) if ranked else float(pred.confidence)
    second_prob = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    gap_pp = max(0.0, (top_prob - second_prob) * 100.0)

    reveal: Optional[RevealCard] = None
    if model_identity is not None:
        prof = mode_profile(resolve_showcase_mode(mode))
        reveal = build_reveal(
            prof,
            model_identity,
            model_out,
            n_touches=1,
            product=product if prof.requires_product else None,
            n_fingers=n_fingers,
            is_derived=is_derived,
            min_confidence=min_confidence,
            min_margin_pp=min_margin_pp,
        )
        outcome = reveal.outcome
    else:
        if model_out.gate is GateDecision.NOT_BREAD:
            outcome = PredictionOutcome.NOT_BREAD
        elif model_out.gate is GateDecision.OUT_OF_DISTRIBUTION or model_out.is_ood:
            outcome = PredictionOutcome.OUT_OF_DISTRIBUTION
        elif model_out.gate is GateDecision.UNCERTAIN or top_prob < float(min_confidence) or gap_pp < float(min_margin_pp):
            outcome = PredictionOutcome.UNCERTAIN
        else:
            outcome = PredictionOutcome.CONFIDENT

    abstained = not outcome.shows_class
    clean_reason = sanitize_gate_reasons(model_out.gate_reason) if model_out.gate_reason else ""
    qa_status = _canonical_qa_status(outcome, pred, model_identity)
    if outcome is PredictionOutcome.NOT_BREAD:
        verdict = "NOT_BREAD"
        headline = reveal.headline if reveal else "NOT BREAD — the sample was rejected before classification"
    elif outcome is PredictionOutcome.OUT_OF_DISTRIBUTION:
        verdict = "OUT_OF_DISTRIBUTION"
        headline = reveal.headline if reveal else "NOT RECOGNISED — outside the model's training distribution"
    elif outcome is PredictionOutcome.UNCERTAIN:
        verdict = "UNCERTAIN"
        headline = reveal.headline if reveal else "UNCERTAIN — no prediction made"
    else:
        verdict = "CONFIDENT"
        headline = reveal.headline if reveal else pred.display_name

    result: Dict[str, Any] = {
        "outcome": outcome.value,
        "verdict": verdict,
        "abstained": abstained,
        "reveal_headline": headline,
        "predicted_class": None if abstained else pred.predicted_class,
        "display_name": None if abstained else pred.display_name,
        "confidence": None if abstained else round(top_prob, 4),
        "confidence_text": None if abstained else (reveal.confidence_text if reveal else None),
        "is_not_bread": outcome is PredictionOutcome.NOT_BREAD,
        "is_ood": outcome is PredictionOutcome.OUT_OF_DISTRIBUTION,
        "ood_distance": round(float(pred.ood_distance), 3),
        "ood_threshold": round(float(pred.ood_threshold), 3),
        "is_uncertain": outcome is PredictionOutcome.UNCERTAIN,
        "qa_status": qa_status,
        "gate_decision": model_out.gate.value if model_out.gate is not None else None,
        "gate_reason": clean_reason,
        "gate_source": model_out.gate_source,
    }
    # P2-1: never attach margin_pp or other confidence-like metrics to abstaining outcomes.
    if not abstained:
        result["margin_pp"] = round(gap_pp, 1)
    return result


class ShowcaseFailureRecoveryManager:
    """State-machine coordinator for all Section 37 failure & recovery scenarios."""

    def __init__(
        self,
        *,
        drift_threshold_n: float = DEFAULT_DRIFT_THRESHOLD_N,
        drift_streak_frames: int = DEFAULT_DRIFT_STREAK_FRAMES,
        incomplete_release_timeout_s: float = DEFAULT_INCOMPLETE_RELEASE_TIMEOUT_S,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
        max_viewer_respawns: int = 3,
    ) -> None:
        self.state: str = ShowcaseHealthState.READY
        self.drift_threshold_n = float(drift_threshold_n)
        self.drift_streak_frames = max(1, int(drift_streak_frames))
        self.incomplete_release_timeout_s = float(incomplete_release_timeout_s)
        self.min_confidence = float(min_confidence)
        self.min_margin_pp = float(min_margin_pp)
        self.max_viewer_respawns = max(0, int(max_viewer_respawns))

        self.viewer_respawn_count: int = 0
        self.discarded_episodes: int = 0
        self.reconnection_count: int = 0
        self._drift_streaks: Dict[str, int] = {}
        self._active_drift_fingers: set[str] = set()
        self.event_log: List[Dict[str, Any]] = []

    def _record(self, action: RecoveryAction) -> RecoveryAction:
        self.state = action.state
        self.event_log.append(
            {
                "utc": _utc_now_iso(),
                "scenario_id": action.scenario_id,
                "scenario_name": action.scenario_name,
                "state": action.state,
                "severity": action.severity,
                "can_continue": action.can_continue,
            }
        )
        return action

    # Scenario 1: Glove disconnected before launch
    def handle_glove_disconnected_before_launch(self, detection: GlovePortDetection) -> RecoveryAction:
        return self._record(
            RecoveryAction(
                scenario_id=1,
                scenario_name="glove_disconnected_before_launch",
                state=ShowcaseHealthState.GLOVE_DISCONNECTED,
                severity="error",
                banner_title="GLOVE NOT DETECTED",
                operator_message="No PaXini GEN4 glove USB-serial adapter was detected before launch.",
                recovery_steps=(
                    "Verify the PaXini GEN4 USB data cable is firmly plugged in (never use a 5A PD charging-only cable).",
                    "Wait 2 seconds for macOS /dev/cu.usbmodem* enumeration, then re-run launch_ces_showcase.sh.",
                    "If hardware is unavailable, launch offline REPLAY mode with --replay <fixture>.",
                ),
                can_continue=False,
                details=detection.to_dict(),
            )
        )

    # Scenario 2: Glove disconnected during recording
    def handle_glove_disconnected_mid_recording(
        self,
        *,
        port: str,
        error: str,
        in_flight_frames: int = 0,
    ) -> RecoveryAction:
        if in_flight_frames > 0:
            self.discarded_episodes += 1
        return self._record(
            RecoveryAction(
                scenario_id=2,
                scenario_name="glove_disconnected_during_recording",
                state=ShowcaseHealthState.RECONNECTING,
                severity="error",
                banner_title="GLOVE DISCONNECTED — EPISODE DISCARDED",
                operator_message=(
                    f"Lost stream on {port} ({error}). Discarded {in_flight_frames} partial in-flight frame(s) "
                    "so corrupt data is never classified or saved."
                ),
                recovery_steps=(
                    "Unplug and replug the PaXini USB cable for 2 seconds to power-cycle the MCU.",
                    "Open your hand with zero contact once the glove reconnects.",
                    "Wait for automatic reconnection and re-zero confirmation before pinching again.",
                ),
                can_continue=True,
                discard_in_flight_episode=True,
                requires_recalibration=True,
                details={"port": port, "error": error, "discarded_frames": int(in_flight_frames)},
            )
        )

    # Scenario 3: Reconnection
    def handle_glove_reconnected(
        self,
        detection: GlovePortDetection,
        *,
        resting_forces_n: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        prior_baseline_n: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        expected_ports: Optional[Sequence[str]] = None,
    ) -> RecoveryAction:
        if not detection.connected:
            return self._record(
                RecoveryAction(
                    scenario_id=3,
                    scenario_name="glove_reconnection_pending",
                    state=ShowcaseHealthState.RECONNECTING,
                    severity="warn",
                    banner_title="WAITING FOR GLOVE RECONNECTION",
                    operator_message="Reconnection probe did not find a PaXini USB port yet.",
                    recovery_steps=(
                        "Check USB-C cable seating and wait 2 seconds.",
                        "Swap to the verified spare USB data cable if /dev/cu.usbmodem* does not reappear.",
                    ),
                    can_continue=True,
                    requires_recalibration=True,
                    details=detection.to_dict(),
                )
            )

        self.reconnection_count += 1
        self._drift_streaks.clear()
        self._active_drift_fingers.clear()

        needs_recal = False
        reasons: List[str] = []
        if expected_ports is not None and set(detection.ports) != set(expected_ports):
            needs_recal = True
            reasons.append("serial port topology changed after reconnect")

        if resting_forces_n and prior_baseline_n:
            for fname, (_, _, fz) in resting_forces_n.items():
                if fname not in prior_baseline_n:
                    needs_recal = True
                    reasons.append(f"new fingertip {fname}")
                    continue
                _, _, bz = prior_baseline_n[fname]
                if abs(float(fz) - float(bz)) > self.drift_threshold_n:
                    needs_recal = True
                    reasons.append(f"{fname} baseline shifted by {abs(float(fz) - float(bz)):.2f} N")
        else:
            needs_recal = True
            reasons.append("fresh zero-tare recommended after USB power-cycle")

        msg = (
            f"Glove reconnected on {', '.join(detection.ports)} ({detection.inferred_mode}). "
            + ("Open hand and re-zero before next pinch." if needs_recal else "Baseline intact; ready to resume.")
        )
        return self._record(
            RecoveryAction(
                scenario_id=3,
                scenario_name="glove_reconnection",
                state=ShowcaseHealthState.LIVE,
                severity="warn" if needs_recal else "info",
                banner_title="GLOVE RECONNECTED" + (" — RE-ZERO REQUIRED" if needs_recal else " — READY"),
                operator_message=msg,
                recovery_steps=(
                    ("Hold hand open in free air and trigger zero-tare.", "Resume showcase pinches.")
                    if needs_recal
                    else ("Resume showcase pinches.",)
                ),
                can_continue=True,
                requires_recalibration=needs_recal,
                details={"ports": list(detection.ports), "reasons": reasons},
            )
        )

    # Scenario 4: Rerun viewer closed unexpectedly
    def handle_rerun_viewer_closed(
        self,
        *,
        respawn_fn: Optional[Callable[[], bool]] = None,
    ) -> RecoveryAction:
        can_retry = self.viewer_respawn_count < self.max_viewer_respawns
        respawned = False
        respawn_error = ""
        if can_retry and respawn_fn is not None:
            self.viewer_respawn_count += 1
            try:
                respawned = bool(respawn_fn())
            except Exception as exc:
                respawned = False
                respawn_error = str(exc)

        if respawned:
            return self._record(
                RecoveryAction(
                    scenario_id=4,
                    scenario_name="rerun_closed_unexpectedly",
                    state=ShowcaseHealthState.LIVE,
                    severity="warn",
                    banner_title="RERUN VIEWER RECONNECTED",
                    operator_message=(
                        f"Rerun viewer closed unexpectedly and was cleanly re-spawned "
                        f"(attempt {self.viewer_respawn_count}/{self.max_viewer_respawns})."
                    ),
                    recovery_steps=("Confirm live 3D domes are updating, then continue demo.",),
                    can_continue=True,
                    requires_viewer_respawn=False,
                    details={"respawn_count": self.viewer_respawn_count},
                )
            )

        return self._record(
            RecoveryAction(
                scenario_id=4,
                scenario_name="rerun_closed_unexpectedly",
                state=ShowcaseHealthState.VIEWER_CLOSED,
                severity="error",
                banner_title="RERUN VIEWER CLOSED",
                operator_message=(
                    "Rerun viewer window closed or disconnected"
                    + (f" ({respawn_error})" if respawn_error else "")
                    + ". Session checkpoint preserved; no sensor data corrupted."
                ),
                recovery_steps=(
                    "Re-launch via scripts/launch_ces_showcase.sh --spawn (or press relaunch).",
                    "Verify .venv/bin/rerun is present and port 9876 is not blocked.",
                ),
                can_continue=can_retry,
                requires_viewer_respawn=True,
                details={
                    "respawn_count": self.viewer_respawn_count,
                    "max_respawns": self.max_viewer_respawns,
                    "error": respawn_error,
                },
            )
        )

    # Scenario 5: Missing model
    def handle_missing_model(self, exc: ModelMissingError) -> RecoveryAction:
        return self._record(
            RecoveryAction(
                scenario_id=5,
                scenario_name="missing_model",
                state=ShowcaseHealthState.FATAL_STARTUP_ERROR,
                severity="fatal",
                banner_title="MODEL FILE MISSING — LAUNCH BLOCKED",
                operator_message=exc.message,
                recovery_steps=(
                    exc.recovery_hint or f"Restore {DEFAULT_SHOWCASE_MODEL} from the offline CES backup bundle.",
                    "Do NOT substitute legacy paper_bag_tacnet.npz or Gen 0 bootstrap weights.",
                ),
                can_continue=False,
                details={"error_code": exc.code},
            )
        )

    # Scenario 6: Invalid / corrupt model
    def handle_invalid_model(self, exc: ModelInvalidError) -> RecoveryAction:
        return self._record(
            RecoveryAction(
                scenario_id=6,
                scenario_name="invalid_model",
                state=ShowcaseHealthState.FATAL_STARTUP_ERROR,
                severity="fatal",
                banner_title="MODEL INVALID OR CORRUPT — LAUNCH BLOCKED",
                operator_message=exc.message,
                recovery_steps=(
                    exc.recovery_hint or f"Restore verified {DEFAULT_SHOWCASE_MODEL} and verify SHA-256 checksum.",
                    "Run scripts/launch_ces_showcase.sh --check-only to confirm self-test PASS.",
                ),
                can_continue=False,
                details={"error_code": exc.code},
            )
        )

    # Scenario 7: Incompatible online state
    def handle_incompatible_online_state(self, exc: IncompatibleOnlineStateError) -> RecoveryAction:
        return self._record(
            RecoveryAction(
                scenario_id=7,
                scenario_name="incompatible_online_state",
                state=ShowcaseHealthState.FATAL_STARTUP_ERROR,
                severity="fatal",
                banner_title="INCOMPATIBLE ONLINE STATE — LAUNCH BLOCKED",
                operator_message=exc.message,
                recovery_steps=(
                    exc.recovery_hint or "Omit --online-state to run strictly frozen CES showcase mode.",
                    "Archive or remove stale online state files from older model generations.",
                ),
                can_continue=False,
                details={"error_code": exc.code},
            )
        )

    # Scenario 8: No internet connection
    def handle_offline_no_internet(self, report: OfflineReadinessReport) -> RecoveryAction:
        return self._record(
            RecoveryAction(
                scenario_id=8,
                scenario_name="no_internet_connection",
                state=ShowcaseHealthState.REPLAY if report.is_replay else ShowcaseHealthState.READY,
                severity="info" if report.ready else "error",
                banner_title="100% OFFLINE READY" if report.ready else "OFFLINE READINESS CHECK FAILED",
                operator_message=(
                    "Offline mode verified: zero internet, zero cloud sync, zero webcam required."
                    if report.ready
                    else "Offline pre-flight check found missing local artifacts: " + "; ".join(report.errors)
                ),
                recovery_steps=(
                    ("Continue demo offline with Wi-Fi disabled.",)
                    if report.ready
                    else tuple(report.errors)
                ),
                can_continue=report.ready,
                details=report.to_dict(),
            )
        )

    # Scenario 9: Sensor drift
    def evaluate_sensor_drift(
        self,
        resting_forces_n: Mapping[str, Tuple[float, float, float]],
        baseline_forces_n: Mapping[str, Tuple[float, float, float]],
        *,
        distributed_lsb: Optional[Mapping[str, Sequence[Tuple[int, int, int]]]] = None,
        threshold_n: float = 0.35,
        threshold_lsb: int = 3,
    ) -> Optional[RecoveryAction]:
        """Detect persistent resting-baseline drift without ever false-firing during an active pinch."""
        dist_map = distributed_lsb or {}
        for fname, (_, _, fz) in resting_forces_n.items():
            pts = dist_map.get(fname, ())
            if pts and is_fingertip_contact(
                float(fz),
                pts,
                threshold_n=threshold_n,
                threshold_lsb=threshold_lsb,
                holding=False,
                relaxed=False,
            ):
                self._drift_streaks[fname] = 0
                continue

            base_fz = float(baseline_forces_n.get(fname, (0.0, 0.0, 0.0))[2])
            delta = abs(float(fz) - base_fz)
            if delta >= self.drift_threshold_n and abs(float(fz)) < 1.5:
                self._drift_streaks[fname] = self._drift_streaks.get(fname, 0) + 1
                if self._drift_streaks[fname] >= self.drift_streak_frames:
                    self._active_drift_fingers.add(fname)
            elif delta < self.drift_threshold_n * 0.5:
                self._drift_streaks[fname] = 0
                self._active_drift_fingers.discard(fname)

        if not self._active_drift_fingers:
            return None

        drifted = tuple(sorted(self._active_drift_fingers))
        return self._record(
            RecoveryAction(
                scenario_id=9,
                scenario_name="sensor_drift",
                state=ShowcaseHealthState.SENSOR_DRIFT_WARN,
                severity="warn",
                banner_title="SENSOR BASELINE DRIFT DETECTED",
                operator_message=(
                    f"Resting baseline drifted >= {self.drift_threshold_n:.2f} N on {', '.join(drifted)}. "
                    "Hold hand open in free air and re-zero before the next squeeze."
                ),
                recovery_steps=(
                    "Open hand completely away from any bread or table surface.",
                    "Trigger hardware zero-tare (calibrate) and verify resting Fz returns near 0.00 N.",
                ),
                can_continue=True,
                requires_recalibration=True,
                details={"drifted_fingers": list(drifted), "drift_threshold_n": self.drift_threshold_n},
            )
        )

    def clear_drift_after_rezero(self) -> None:
        self._drift_streaks.clear()
        self._active_drift_fingers.clear()
        if self.state == ShowcaseHealthState.SENSOR_DRIFT_WARN:
            self.state = ShowcaseHealthState.LIVE

    # Scenario 10: Incomplete release
    def evaluate_incomplete_release(
        self,
        forces_n: Mapping[str, Tuple[float, float, float]],
        distributed_lsb: Mapping[str, Sequence[Tuple[int, int, int]]],
        *,
        contact_duration_s: float,
        threshold_n: float = 0.35,
        threshold_lsb: int = 3,
        timeout_s: Optional[float] = None,
    ) -> Optional[RecoveryAction]:
        """Detect an unreleased/stuck pinch that exceeds the maximum single-squeeze duration."""
        eff_timeout = self.incomplete_release_timeout_s if timeout_s is None else float(timeout_s)
        still_in_contact = [
            fname
            for fname, (_, _, fz) in forces_n.items()
            if is_fingertip_contact(
                float(fz),
                distributed_lsb.get(fname, ()),
                threshold_n=threshold_n,
                threshold_lsb=threshold_lsb,
                holding=True,
                relaxed=True,
            )
        ]
        if not still_in_contact or float(contact_duration_s) < eff_timeout:
            return None

        self.discarded_episodes += 1
        return self._record(
            RecoveryAction(
                scenario_id=10,
                scenario_name="incomplete_release",
                state=ShowcaseHealthState.INCOMPLETE_RELEASE,
                severity="warn",
                banner_title="INCOMPLETE RELEASE — OPEN HAND COMPLETELY",
                operator_message=(
                    f"Fingertip contact remained active for {contact_duration_s:.1f}s "
                    f"(limit {eff_timeout:.1f}s) on {', '.join(still_in_contact)}. "
                    "Discarding stalled grasp without auto-taring; open hand fully before the next trial."
                ),
                recovery_steps=(
                    "Fully release the sample and open your hand in free air for 1 second.",
                    "If residual force persists with hand open, run hardware zero-tare.",
                ),
                can_continue=True,
                discard_in_flight_episode=True,
                details={
                    "stuck_fingers": still_in_contact,
                    "contact_duration_s": round(float(contact_duration_s), 2),
                    "timeout_s": round(eff_timeout, 2),
                },
            )
        )

    # Scenarios 11 & 12: NOT_BREAD / OOD and UNCERTAIN abstention (never prints class or confidence %)
    def evaluate_prediction_outcome(
        self,
        pred: BlindPrediction,
        *,
        model_identity: Optional[ModelIdentity] = None,
        mode: ShowcaseMode | str = ShowcaseMode.BLIND_IDENTIFICATION,
        product: Optional[str] = None,
        n_fingers: int = 4,
        is_derived: bool = False,
        peak_area_mm2: Optional[float] = None,
    ) -> Optional[RecoveryAction]:
        """Inspect prediction for NOT_BREAD / OOD (Scenario 11) or UNCERTAIN (Scenario 12).

        P0 Honesty: Never prints a class label, confidence percentage, or margin pp when abstaining.
        """
        assessed = assess_showcase_prediction(
            pred,
            min_confidence=self.min_confidence,
            min_margin_pp=self.min_margin_pp,
            model_identity=model_identity,
            mode=mode,
            product=product,
            n_fingers=n_fingers,
            is_derived=is_derived,
            peak_area_mm2=peak_area_mm2,
        )
        if assessed["is_not_bread"]:
            return self._record(
                RecoveryAction(
                    scenario_id=11,
                    scenario_name="not_bread_abstention",
                    state=ShowcaseHealthState.NOT_BREAD,
                    severity="warn",
                    banner_title="NOT BREAD — ABSTAINED",
                    operator_message=(
                        "Abstention gate rejected the sample as outside the recorded bread envelope"
                        + (f" ({assessed['gate_reason']})" if assessed["gate_reason"] else "")
                        + ". No bakery class label emitted."
                    ),
                    recovery_steps=(
                        "Remove the non-bread item and test a bakery sample covered by the loaded model.",
                        "Explain the abstention gate: non-bread objects never receive a bakery label.",
                    ),
                    can_continue=True,
                    details=assessed,
                )
            )

        if assessed["is_ood"]:
            return self._record(
                RecoveryAction(
                    scenario_id=11,
                    scenario_name="unexpected_object_ood",
                    state=ShowcaseHealthState.OOD_UNKNOWN,
                    severity="warn",
                    banner_title="NOT RECOGNISED — OUT OF DISTRIBUTION",
                    operator_message=(
                        "Tactile signature outside trained bakery distribution "
                        f"(distance {assessed['ood_distance']:.2f} > limit {assessed['ood_threshold']:.2f}). "
                        "Abstained — no class label emitted."
                    ),
                    recovery_steps=(
                        "Remove non-bread / unfamiliar item or re-pinch cleanly across the bread center.",
                        "Explain the OOD safety gate: model abstains rather than guessing on unknown materials.",
                    ),
                    can_continue=True,
                    details=assessed,
                )
            )

        if assessed["is_uncertain"]:
            return self._record(
                RecoveryAction(
                    scenario_id=12,
                    scenario_name="low_confidence_prediction",
                    state=ShowcaseHealthState.UNCERTAIN_PREDICTION,
                    severity="warn",
                    banner_title="UNCERTAIN — NO PREDICTION MADE",
                    operator_message=(
                        "Touch was inconclusive (abstained). No single class label emitted."
                    ),
                    recovery_steps=(
                        "Open hand completely, reposition on a fresh central area of the sample, and squeeze cleanly for 1–2 seconds.",
                        "Use --mode explore for multi-touch aggregation on ambiguous samples.",
                    ),
                    can_continue=True,
                    details=assessed,
                )
            )

        return None

    # Scenario 13: Application restart checkpointing & clean recovery
    def save_restart_checkpoint(
        self,
        checkpoint_path: Path | str,
        *,
        mode: str,
        model_sha256: str,
        is_replay: bool,
        completed_trials: int = 0,
        last_ports: Sequence[str] = (),
    ) -> Path:
        """Atomically persist lightweight showcase checkpoint for clean restart recovery."""
        p = Path(checkpoint_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": RESTART_CHECKPOINT_SCHEMA,
            "saved_at_utc": _utc_now_iso(),
            "mode": str(mode),
            "model_sha256": str(model_sha256),
            "is_replay": bool(is_replay),
            "completed_trials": int(completed_trials),
            "last_ports": list(last_ports),
            "discarded_episodes": int(self.discarded_episodes),
            "reconnection_count": int(self.reconnection_count),
        }
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
        return p

    def recover_after_restart(
        self,
        checkpoint_path: Path | str,
        *,
        expected_model_sha256: str,
    ) -> RecoveryAction:
        """Inspect prior session checkpoint after an app restart (never crashes on corrupt/missing file)."""
        p = Path(checkpoint_path)
        if not p.exists():
            return self._record(
                RecoveryAction(
                    scenario_id=13,
                    scenario_name="application_restart",
                    state=ShowcaseHealthState.READY,
                    severity="info",
                    banner_title="FRESH SHOWCASE SESSION",
                    operator_message="No prior restart checkpoint found; starting fresh showcase session.",
                    recovery_steps=("Proceed with normal zero-tare and demonstration.",),
                    can_continue=True,
                    details={"restored": False},
                )
            )

        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("schema") != RESTART_CHECKPOINT_SCHEMA:
                raise ValueError("Unsupported checkpoint schema")
        except Exception as exc:
            return self._record(
                RecoveryAction(
                    scenario_id=13,
                    scenario_name="application_restart",
                    state=ShowcaseHealthState.READY,
                    severity="warn",
                    banner_title="RESTARTED CLEANLY (CORRUPT CHECKPOINT IGNORED)",
                    operator_message=f"Ignored unreadable prior checkpoint ({exc}); starting fresh safely.",
                    recovery_steps=("Hold hand open and re-zero glove before first pinch.",),
                    can_continue=True,
                    requires_recalibration=True,
                    details={"restored": False, "error": str(exc)},
                )
            )

        same_model = str(raw.get("model_sha256") or "").lower() == str(expected_model_sha256).lower()
        return self._record(
            RecoveryAction(
                scenario_id=13,
                scenario_name="application_restart",
                state=ShowcaseHealthState.READY,
                severity="info" if same_model else "warn",
                banner_title="SESSION RECOVERED AFTER RESTART",
                operator_message=(
                    f"Recovered cleanly after restart (prior trials={raw.get('completed_trials', 0)}, "
                    f"model_match={same_model}). Re-zero glove in free air before resuming."
                ),
                recovery_steps=(
                    "Hold hand open in free air to verify clean zero baseline.",
                    "Resume showcase demonstration.",
                ),
                can_continue=True,
                requires_recalibration=True,
                details={
                    "restored": True,
                    "model_match": same_model,
                    "prior_completed_trials": int(raw.get("completed_trials", 0)),
                    "prior_mode": raw.get("mode"),
                },
            )
        )

    # Scenario 14: Configuration mismatch (model expects different finger config or unexpected finger count)
    def handle_configuration_mismatch(
        self,
        bundle: VerifiedModelBundle,
        finger_config: ActiveFingerConfig,
    ) -> Optional[RecoveryAction]:
        """Detect mismatch between connected glove / fixture finger config and active model."""
        if finger_config.n_fingers == 0:
            return self._record(
                RecoveryAction(
                    scenario_id=14,
                    scenario_name="configuration_mismatch",
                    state=ShowcaseHealthState.CONFIGURATION_MISMATCH,
                    severity="error",
                    banner_title="NO ACTIVE FINGERTIPS REPORTED",
                    operator_message="Connected board reported 0 active fingertips.",
                    recovery_steps=(
                        "Check FPC ribbon cables between the PaXini board and fingertips.",
                        "Unplug/replug USB for 2 seconds and re-run --check-only.",
                    ),
                    can_continue=False,
                    details={
                        "active_config": finger_config.to_dict(),
                        "model_supported_finger_counts": list(bundle.supported_finger_counts),
                    },
                )
            )

        unsupported_hw = not finger_config.is_supported
        model_mismatch = finger_config.n_fingers not in bundle.supported_finger_counts
        if not unsupported_hw and not model_mismatch:
            return None

        if unsupported_hw and model_mismatch:
            title = "UNEXPECTED FINGER COUNT & MODEL MISMATCH"
            msg = (
                f"Detected {finger_config.display_banner}, which is neither a standard 2F/4F glove "
                f"nor supported by {bundle.model_path.name} (supports {list(bundle.supported_finger_counts)}F)."
            )
        elif unsupported_hw:
            title = "UNEXPECTED FINGER CONFIGURATION DETECTED"
            msg = (
                f"Detected {finger_config.display_banner}; expected 2 fingers (Index-Tip, Middle-Tip) "
                f"or 4 fingers (IMRL/TIMR) with {SPATIAL_TAXELS} taxels each."
            )
        else:
            title = "MODEL / GLOVE FINGER CONFIGURATION MISMATCH"
            msg = (
                f"Active hardware is {finger_config.display_banner}, but selected model "
                f"{bundle.model_path.name} only supports {list(bundle.supported_finger_counts)}-finger input."
            )

        return self._record(
            RecoveryAction(
                scenario_id=14,
                scenario_name="configuration_mismatch",
                state=ShowcaseHealthState.CONFIGURATION_MISMATCH,
                severity="error",
                banner_title=title,
                operator_message=msg,
                recovery_steps=(
                    "Inspect fingertip FPC ribbon connectors for loose/unseated cables.",
                    f"Use multi-view Gen 5 {DEFAULT_SHOWCASE_MODEL} (supports both 2-finger and 4-finger gloves).",
                    "Re-verify configuration via scripts/launch_ces_showcase.sh --check-only.",
                ),
                can_continue=False,
                requires_recalibration=True,
                details={
                    "active_config": finger_config.to_dict(),
                    "model_path": str(bundle.model_path),
                    "model_supported_finger_counts": list(bundle.supported_finger_counts),
                    "unsupported_hardware_config": unsupported_hw,
                    "model_finger_mismatch": model_mismatch,
                },
            )
        )


# ---------------------------------------------------------------------------
# 7. Replay Showcase Driver (Single State Machine + Single UX Rerun Layout)
# ---------------------------------------------------------------------------


class _NullRec:
    """Zero-overhead sink matching Rerun RecordingStream methods when headless without Rerun logging."""

    def set_time(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def log(self, *_args: Any, **_kwargs: Any) -> None:
        return None


@dataclass(frozen=True)
class ReplayEpisodeOutcome:
    """Honest inference + 8-stage showcase outcome for a single replayed fixture episode."""

    episode_id: str
    fixture_path: str
    fixture_sha256_short: str
    n_frames: int
    n_fingers: int
    finger_config: ActiveFingerConfig
    model_sha256_short: str
    outcome: str  # CONFIDENT | UNCERTAIN | OUT_OF_DISTRIBUTION | NOT_BREAD | NO_MODEL_OUTPUT | INCOMPLETE_TOUCHES
    abstained: bool
    reveal_headline: str
    predicted_class: Optional[str]
    display_name: Optional[str]
    confidence: Optional[float]
    confidence_text: Optional[str]
    qa_status: str
    is_ood: bool
    is_not_bread: bool
    is_uncertain: bool
    gate_source: str
    gate_decision: Optional[str]
    recovery_action: Optional[RecoveryAction]
    stages_visited: Tuple[int, ...] = ()
    declared_product: Optional[str] = None
    n_touches: int = 1
    is_synthetic: bool = False
    is_derived: bool = False
    is_replay: bool = True
    source_provenance: str = REPLAY_PROVENANCE
    replay_label: str = REPLAY_LABEL
    replay_banner: str = REPLAY_BANNER

    def to_dict(self) -> Dict[str, Any]:
        # P0 Honesty: never emit class label, display_name, or confidence when abstaining.
        return {
            "episode_id": self.episode_id,
            "fixture_path": self.fixture_path,
            "fixture_sha256_short": self.fixture_sha256_short,
            "n_frames": int(self.n_frames),
            "n_fingers": int(self.n_fingers),
            "finger_config": self.finger_config.to_dict(),
            "model_sha256_short": self.model_sha256_short,
            "outcome": self.outcome,
            "abstained": bool(self.abstained),
            "reveal_headline": self.reveal_headline,
            "predicted_class": None if self.abstained else self.predicted_class,
            "display_name": None if self.abstained else self.display_name,
            "confidence": (
                round(float(self.confidence), 4)
                if (not self.abstained and self.confidence is not None)
                else None
            ),
            "confidence_text": None if self.abstained else self.confidence_text,
            "qa_status": self.qa_status,
            "is_ood": bool(self.is_ood),
            "is_not_bread": bool(self.is_not_bread),
            "is_uncertain": bool(self.is_uncertain),
            "gate_source": self.gate_source,
            "gate_decision": self.gate_decision,
            "stages_visited": list(self.stages_visited),
            "declared_product": self.declared_product,
            "n_touches": int(self.n_touches),
            "recovery_action": self.recovery_action.to_dict() if self.recovery_action else None,
            "is_synthetic": bool(self.is_synthetic),
            "is_derived": bool(self.is_derived),
            "is_replay": True,
            "source_provenance": self.source_provenance,
            "replay_label": self.replay_label,
            "replay_banner": self.replay_banner,
        }


@dataclass(frozen=True)
class ReplaySessionResult:
    """Summary of an offline REPLAY showcase run, reported separately per glove configuration."""

    mode: str
    model_summary: Dict[str, Any]
    outcomes: Tuple[ReplayEpisodeOutcome, ...]
    by_configuration: Dict[str, Dict[str, Any]]
    total_frames_replayed: int
    logged_to_rerun: bool
    is_replay: bool = True
    source_provenance: str = REPLAY_PROVENANCE
    replay_label: str = REPLAY_LABEL
    replay_banner: str = REPLAY_BANNER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "is_replay": True,
            "source_provenance": self.source_provenance,
            "replay_label": self.replay_label,
            "replay_banner": self.replay_banner,
            "model": self.model_summary,
            "total_frames_replayed": int(self.total_frames_replayed),
            "logged_to_rerun": bool(self.logged_to_rerun),
            "by_configuration": self.by_configuration,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _summarize_outcomes_by_configuration(outcomes: Sequence[ReplayEpisodeOutcome]) -> Dict[str, Dict[str, Any]]:
    """Group replay outcomes separately per active finger configuration (e.g. 2F, 2F-derived, 4F)."""
    grouped: Dict[str, List[ReplayEpisodeOutcome]] = {}
    for o in outcomes:
        grouped.setdefault(o.finger_config.config_label, []).append(o)

    report: Dict[str, Dict[str, Any]] = {}
    for cfg_key, items in grouped.items():
        banners = sorted({i.finger_config.display_banner for i in items})
        confs = [i.confidence for i in items if (not i.abstained and i.confidence is not None)]
        report[cfg_key] = {
            "config_label": cfg_key,
            "n_fingers": int(items[0].n_fingers),
            "dome_panel_count": int(items[0].finger_config.dome_panel_count),
            "is_derived": bool(items[0].is_derived),
            "display_banners": banners,
            "episode_count": len(items),
            "total_frames": sum(int(i.n_frames) for i in items),
            "confident_count": sum(1 for i in items if not i.abstained),
            "abstained_count": sum(1 for i in items if i.abstained),
            "mean_confident_probability": round(float(np.mean(confs)), 4) if confs else None,
            "ood_count": sum(1 for i in items if i.is_ood),
            "not_bread_count": sum(1 for i in items if i.is_not_bread),
            "uncertain_count": sum(1 for i in items if i.is_uncertain),
            "synthetic_count": sum(1 for i in items if i.is_synthetic),
            "episode_ids": [i.episode_id for i in items],
        }
    return report


class ReplayShowcaseDriver:
    """Runs offline recorded tactile fixtures through the single UX ShowcaseSession, ShowcaseRerunView & ShowcaseDirector."""

    def __init__(
        self,
        bundle: VerifiedModelBundle,
        *,
        mode: str = "blind",
        product: Optional[str] = None,
        recovery: Optional[ShowcaseFailureRecoveryManager] = None,
        predictor: Optional[Callable[[EpisodeTensors], BlindPrediction]] = None,
    ) -> None:
        self.showcase_mode = resolve_showcase_mode(mode)
        self.profile = mode_profile(self.showcase_mode)
        self.mode = cli_mode_name(self.showcase_mode)
        self.product = str(product).strip() if product and str(product).strip() else None
        self.bundle = bundle
        self.recovery = recovery or ShowcaseFailureRecoveryManager()
        self.predictor = predictor or bundle.model.predict

    def _resolve_episode_product(self, episode: ReplayEpisode) -> Optional[str]:
        if not self.profile.requires_product:
            if self.product is not None:
                raise ShowcaseConfigError(
                    f"{self.profile.badge} is blind: --product must not be supplied"
                )
            return None
        chosen = self.product or episode.declared_product
        if not chosen:
            raise ShowcaseConfigError(
                f"{self.profile.badge} requires --product (one of {list(self.bundle.resolved_identity().products)})"
            )
        return chosen

    def _make_touch_predictor(
        self,
        last_pred_holder: Optional[List[BlindPrediction]] = None,
    ) -> Callable[[TouchRecording], Optional[ModelOutput]]:
        def _predict_recording(rec_touch: TouchRecording) -> Optional[ModelOutput]:
            ep_tensors = extract_episode_tensors(
                rec_touch.timestamps_s,
                rec_touch.taxels_lsb,
                rec_touch.wrench_n,
                rec_touch.contact_metrics,
                list(rec_touch.fingers.names),
            )
            pred_obj = self.predictor(ep_tensors)
            if last_pred_holder is not None:
                last_pred_holder.append(pred_obj)
            return _model_output_with_ws_a_gate(
                pred_obj,
                peak_area_mm2=touch_peak_area_mm2(rec_touch),
                min_confidence=self.recovery.min_confidence,
                min_margin_pp=self.recovery.min_margin_pp,
            )

        return _predict_recording

    def run_scenario(
        self,
        scenario: ReplayScenario,
        *,
        fixture_dir: Path = Path("tests/fixtures/recorded_tactile"),
        out_path: Optional[Path] = None,
        run_inference: bool = True,
        timing: Optional[DirectorTiming] = None,
        settle_s: float = 30.0,
    ) -> ShowcaseDirector:
        """Run a multi-touch ``ReplayScenario`` through the single replay driver (and optionally save .rrd)."""
        identity = self.bundle.resolved_identity()
        touches, health, replay = load_scenario_touches(scenario, Path(fixture_dir))
        session = ShowcaseSession(
            scenario.mode,
            identity,
            health,
            product=scenario.product,
            replay=replay,
            min_confidence=self.recovery.min_confidence,
            min_margin_pp=self.recovery.min_margin_pp,
        )
        predictor_fn = self._make_touch_predictor() if run_inference else None
        close_stream = False
        if out_path is not None:
            from .rerun_ui import _import_rerun

            rr, _ = _import_rerun()
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            rec: Any = rr.RecordingStream(APP_ID, recording_id=scenario.name)
            view = ShowcaseRerunView(rec, health.fingers, replay=replay)
            rec.save(str(out), default_blueprint=view.blueprint)
            close_stream = True
        else:
            rec = _NullRec()
            view = ShowcaseRerunView(rec, health.fingers, replay=replay)

        director = ShowcaseDirector(session, view, predictor_fn, timing=timing)
        run_replay(
            director,
            touches,
            finish_early=scenario.finish_early,
            allow_below_minimum=False,
            settle_s=settle_s,
        )
        if close_stream:
            rec.flush()
            rec.disconnect()
        return director

    def run_episodes(
        self,
        episodes: Sequence[ReplayEpisode],
        *,
        speed: float = 1.0,
        log_to_rerun: bool = False,
        spawn: bool = False,
        no_viewer: bool = True,
        save_rrd_path: Optional[Path | str] = None,
        on_frame: Optional[Callable[[ReplayFrame], None]] = None,
        finish_early: bool = True,
        allow_below_minimum: Optional[bool] = None,
    ) -> ReplaySessionResult:
        """Replay recorded episodes through ``showcase_flow.ShowcaseSession`` and ``showcase_rerun.ShowcaseDirector``."""
        if not episodes:
            raise ReplayFixtureError("REPLAY_FIXTURE_EMPTY", "No replay episodes provided.")

        model_identity = self.bundle.resolved_identity()
        use_rerun = bool(log_to_rerun or save_rrd_path is not None)
        eff_allow_below = bool(finish_early) if allow_below_minimum is None else bool(allow_below_minimum)
        rr = None
        if use_rerun:
            from .rerun_ui import _connect_or_spawn_rerun, _import_rerun

            rr, _ = _import_rerun()
            if save_rrd_path is None:
                _connect_or_spawn_rerun(rr, f"{APP_ID}_replay", spawn=spawn, no_viewer=no_viewer)

        outcomes: List[ReplayEpisodeOutcome] = []
        total_frames = 0
        self.last_snapshots = []  # Expose snapshots for verification without duplicating card logic

        for ep in episodes:
            touch, health, source = ep.to_touch_and_source()
            ep_product = self._resolve_episode_product(ep)
            replay_sess = ReplaySession((source,))
            session = ShowcaseSession(
                mode=self.showcase_mode,
                model=model_identity,
                health=health,
                product=ep_product,
                replay=replay_sess,
                min_confidence=self.recovery.min_confidence,
                min_margin_pp=self.recovery.min_margin_pp,
            )

            cfg_mismatch = self.recovery.handle_configuration_mismatch(self.bundle, ep.finger_config)

            rec: Any
            close_stream = False
            if use_rerun and rr is not None:
                if save_rrd_path is not None:
                    out_p = Path(save_rrd_path)
                    if len(episodes) > 1:
                        out_p = out_p.with_name(f"{out_p.stem}_{ep.episode_id}{out_p.suffix}")
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    rec = rr.RecordingStream(APP_ID, recording_id=ep.episode_id)
                    view = ShowcaseRerunView(rec, health.fingers, replay=replay_sess)
                    rec.save(str(out_p), default_blueprint=view.blueprint)
                    close_stream = True
                else:
                    rec = rr.get_global_data_recording()
                    view = ShowcaseRerunView(rec, health.fingers, replay=replay_sess)
                    rec.send_blueprint(view.blueprint, make_active=True, make_default=True)
            else:
                rec = _NullRec()
                view = ShowcaseRerunView(rec, health.fingers, replay=replay_sess)

            last_pred_holder: List[BlindPrediction] = []
            director = ShowcaseDirector(
                session,
                view,
                self._make_touch_predictor(last_pred_holder),
                timing=DirectorTiming(
                    analysing_hold_s=0.1,
                    reveal_hold_s=0.1,
                    measured_hold_s=0.2,
                    reset_hold_s=0.1,
                ),
            )

            # Deliver frame callback while running the exact UX replay director (never fabricates extra touches)
            for frame in ep.iter_frames():
                total_frames += 1
                if on_frame is not None:
                    on_frame(frame)
            if speed > 0.0 and use_rerun and not no_viewer:
                time.sleep(min(0.05 / float(speed), 0.1))

            run_replay(
                director,
                [touch],
                gap_s=0.1,
                tick_hz=20.0,
                finish_early=finish_early,
                allow_below_minimum=eff_allow_below,
                settle_s=0.6,
            )

            if close_stream:
                rec.flush()
                rec.disconnect()

            stages_visited = tuple(int(st) for _, st, _ in director.stage_log)
            card: Optional[RevealCard] = director.reveals[-1] if director.reveals else session.reveal
            self.last_snapshots.append(session.snapshot())

            pred = last_pred_holder[-1] if last_pred_holder else self.predictor(ep.to_episode_tensors())
            peak_area = touch_peak_area_mm2(touch)
            assessed = assess_showcase_prediction(
                pred,
                min_confidence=self.recovery.min_confidence,
                min_margin_pp=self.recovery.min_margin_pp,
                model_identity=model_identity,
                mode=self.showcase_mode,
                product=ep_product,
                n_fingers=ep.n_fingers,
                is_derived=ep.is_derived,
                peak_area_mm2=peak_area,
            )
            if card is not None:
                rec_action = (
                    cfg_mismatch
                    if cfg_mismatch is not None
                    else self.recovery.evaluate_prediction_outcome(
                        pred,
                        model_identity=model_identity,
                        mode=self.showcase_mode,
                        product=ep_product,
                        n_fingers=ep.n_fingers,
                        is_derived=ep.is_derived,
                        peak_area_mm2=peak_area,
                    )
                )
            else:
                # Incomplete exploration (e.g. Mode C with finish_early=False below min_touches)
                rec_action = cfg_mismatch

            if card is not None:
                final_outcome = card.outcome.value
                final_abstained = not card.outcome.shows_class
                final_headline = card.headline
                final_conf_text = card.confidence_text
                final_qa = _canonical_qa_status(card.outcome, pred, model_identity)
                n_touches_done = card.n_touches
            else:
                final_outcome = "INCOMPLETE_TOUCHES"
                final_abstained = True
                final_headline = session.notice or "Replay ended below minimum touches — no prediction revealed"
                final_conf_text = None
                final_qa = "INCOMPLETE"
                n_touches_done = len(session.touches)

            outcome = ReplayEpisodeOutcome(
                episode_id=ep.episode_id,
                fixture_path=str(ep.fixture_path),
                fixture_sha256_short=ep.fixture_sha256_short,
                n_frames=ep.n_frames,
                n_fingers=ep.n_fingers,
                finger_config=ep.finger_config,
                model_sha256_short=self.bundle.sha256_short,
                outcome=final_outcome,
                abstained=final_abstained,
                reveal_headline=final_headline,
                predicted_class=None if final_abstained else assessed["predicted_class"],
                display_name=None if final_abstained else assessed["display_name"],
                confidence=None if final_abstained else assessed["confidence"],
                confidence_text=None if final_abstained else final_conf_text,
                qa_status=final_qa,
                is_ood=(final_outcome == PredictionOutcome.OUT_OF_DISTRIBUTION.value),
                is_not_bread=(final_outcome == PredictionOutcome.NOT_BREAD.value),
                is_uncertain=(final_outcome == PredictionOutcome.UNCERTAIN.value),
                gate_source=str(assessed["gate_source"]),
                gate_decision=assessed["gate_decision"],
                recovery_action=rec_action,
                stages_visited=stages_visited,
                declared_product=ep_product,
                n_touches=n_touches_done,
                is_synthetic=ep.is_synthetic,
                is_derived=ep.is_derived,
                is_replay=True,
                source_provenance=REPLAY_PROVENANCE,
                replay_label=REPLAY_LABEL,
                replay_banner=ep.replay_banner,
            )
            outcomes.append(outcome)

        return ReplaySessionResult(
            mode=self.mode,
            model_summary=self.bundle.to_summary_dict(),
            outcomes=tuple(outcomes),
            by_configuration=_summarize_outcomes_by_configuration(outcomes),
            total_frames_replayed=total_frames,
            logged_to_rerun=use_rerun,
            is_replay=True,
            source_provenance=REPLAY_PROVENANCE,
            replay_label=REPLAY_LABEL,
            replay_banner=REPLAY_BANNER,
        )


# ---------------------------------------------------------------------------
# 8. Live 8-Stage Showcase Loop (Wired to UX ShowcaseRerunView + ShowcaseDirector)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveSessionResult:
    """Summary returned when a live 8-stage showcase session terminates cleanly."""

    mode: str
    finger_config: ActiveFingerConfig
    completed_demonstrations: int
    total_frames: int
    discarded_episodes: int
    last_reveal: Optional[RevealCard]
    stages_visited: Tuple[int, ...]
    exit_code: int = 0
    final_stage: Optional[ShowcaseStage] = None
    final_notice: str = ""
    recovery_state: str = ""
    reconnection_count: int = 0


class LiveShowcaseDriver:
    """Runs the live PaXini GEN4 glove through the single UX ShowcaseSession, ShowcaseRerunView & ShowcaseDirector.

    Reuses ``tactile_mapper._open_boards`` (single ``stream_auto_push_resilient`` gateway)
    and canonical ``voxel_map.is_fingertip_contact`` (via ``TouchSegmenter``) without
    modifying any WS-A-owned file. Enforces WS-A's P0 safety rules: zero contact auto-tare,
    abort >= 5.5 s continuous hold without ``force_tare``, fail-fast disconnect discard with
    bounded reconnection (Scenarios 2 & 3), viewer-close detection (Scenario 4), and
    incomplete-release handling (Scenario 10).
    """

    def __init__(
        self,
        bundle: VerifiedModelBundle,
        *,
        mode: str = "blind",
        product: Optional[str] = None,
        recovery: Optional[ShowcaseFailureRecoveryManager] = None,
        board_opener: Optional[Callable[[Optional[List[str]], int, bool], Tuple[Any, Any, Any, Any]]] = None,
        predictor: Optional[Callable[[EpisodeTensors], BlindPrediction]] = None,
        hold_abort_s: float = DEFAULT_LIVE_HOLD_ABORT_S,
        min_contact_s: float = 0.20,
        release_frames: int = 8,
    ) -> None:
        self.showcase_mode = resolve_showcase_mode(mode)
        self.profile = mode_profile(self.showcase_mode)
        self.mode = cli_mode_name(self.showcase_mode)
        self.product = str(product).strip() if product and str(product).strip() else None
        self.bundle = bundle
        self.recovery = recovery or ShowcaseFailureRecoveryManager(incomplete_release_timeout_s=float(hold_abort_s))
        self.board_opener = board_opener
        self.predictor = predictor or bundle.model.predict
        self.hold_abort_s = float(hold_abort_s)
        self.min_contact_s = float(min_contact_s)
        self.release_frames = max(1, int(release_frames))

    def run(
        self,
        *,
        ports: Optional[Sequence[str]] = None,
        baud: int = 921600,
        calibrate: bool = True,
        spawn: bool = False,
        no_viewer: bool = False,
        save_rrd_path: Optional[Path | str] = None,
        checkpoint_path: Optional[Path | str] = None,
        key_poller: Optional[Callable[[], Optional[str]]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_frames: Optional[int] = None,
        auto_reset_after_reveal: bool = False,
        port_detector: Optional[Callable[[], GlovePortDetection]] = None,
        max_reconnect_attempts: int = 18,
        reconnect_interval_s: float = 1.0,
        viewer_liveness_check: Optional[Callable[[], bool]] = None,
        viewer_respawn_fn: Optional[Callable[[], bool]] = None,
        viewer_check_interval_s: float = 1.0,
        viewer_startup_grace_s: float = 8.0,
        viewer_close_retries: int = 2,
        explore_finish_timeout_s: Optional[float] = None,
        print_startup_banner: bool = True,
        online_state_path: Optional[Path | str] = None,
    ) -> LiveSessionResult:
        """Execute the single live 8-stage showcase loop via UX ``ShowcaseDirector`` & ``ShowcaseRerunView``."""
        from contextlib import nullcontext

        model_identity = self.bundle.resolved_identity()
        if self.profile.requires_product and not self.product:
            raise ShowcaseConfigError(
                f"{self.profile.badge} requires --product (one of {list(model_identity.products)})"
            )

        opener = self.board_opener
        if opener is None:
            from .tactile_mapper import _open_boards

            opener = _open_boards

        active_ports: List[str] = list(ports) if ports else []
        workers, finger_specs, finger_binding, n_pts_by_name = opener(
            active_ports or None,
            int(baud),
            bool(calibrate),
        )
        fingers = FingerConfiguration.from_board(finger_specs, n_pts_by_name)
        active_cfg = ActiveFingerConfig.from_finger_configuration(fingers, source="board_probe")

        cfg_mismatch = self.recovery.handle_configuration_mismatch(self.bundle, active_cfg)
        if cfg_mismatch is not None and not cfg_mismatch.can_continue:
            for w in workers:
                try:
                    w.close()
                except Exception:
                    pass
            raise ShowcaseRuntimeError(
                "CONFIGURATION_MISMATCH",
                cfg_mismatch.operator_message,
                recovery_hint=" ".join(cfg_mismatch.recovery_steps),
            )

        if print_startup_banner:
            for line in format_showcase_startup_banner(
                self.bundle,
                mode=self.showcase_mode,
                finger_specs=finger_specs,
                n_pts_by_name=n_pts_by_name,
                is_replay=False,
                online_state_path=online_state_path,
            ):
                print(line)
            print(
                "Keys: c = zero-tare (free air) · f = finish/reveal touches so far · "
                "m = measured · r = reset · a = Mode A (before first touch) · q = quit"
            )

        firmwares = sorted({str(getattr(w, "firmware", "") or "").strip() for w in workers if getattr(w, "firmware", "")})
        firmware_str = ", ".join(firmwares) if firmwares else None
        calibrated_state = bool(calibrate)
        health = HardwareHealth(
            source=DataSource.LIVE,
            fingers=fingers,
            sample_rate_hz=91.0,
            firmware=firmware_str,
            calibrated=calibrated_state,
            faults=(),
        )
        session = ShowcaseSession(
            mode=self.showcase_mode,
            model=model_identity,
            health=health,
            product=self.product,
            replay=None,
            min_confidence=self.recovery.min_confidence,
            min_margin_pp=self.recovery.min_margin_pp,
        )

        use_rerun = bool(not no_viewer or save_rrd_path is not None)
        rec: Any
        close_stream = False
        if use_rerun:
            from .rerun_ui import _connect_or_spawn_rerun, _import_rerun

            rr, _ = _import_rerun()
            if not no_viewer:
                _connect_or_spawn_rerun(rr, APP_ID, spawn=spawn, no_viewer=False)
                rec = rr.get_global_data_recording()
                view = ShowcaseRerunView(rec, fingers, replay=None)
                rec.send_blueprint(view.blueprint, make_active=True, make_default=True)
                if save_rrd_path is not None:
                    Path(save_rrd_path).parent.mkdir(parents=True, exist_ok=True)
                    rec.save(str(save_rrd_path), default_blueprint=view.blueprint)
            else:
                Path(save_rrd_path).parent.mkdir(parents=True, exist_ok=True)  # type: ignore[arg-type]
                rec = rr.RecordingStream(APP_ID, recording_id="live_showcase")
                view = ShowcaseRerunView(rec, fingers, replay=None)
                rec.save(str(save_rrd_path), default_blueprint=view.blueprint)
                close_stream = True
        else:
            rec = _NullRec()
            view = ShowcaseRerunView(rec, fingers, replay=None)

        last_live_pred: List[Tuple[BlindPrediction, Optional[float]]] = []

        def _predict_live(rec_touch: TouchRecording) -> Optional[ModelOutput]:
            ep_tensors = extract_episode_tensors(
                rec_touch.timestamps_s,
                rec_touch.taxels_lsb,
                rec_touch.wrench_n,
                rec_touch.contact_metrics,
                list(rec_touch.fingers.names),
            )
            pred_obj = self.predictor(ep_tensors)
            peak_area = touch_peak_area_mm2(rec_touch)
            last_live_pred.append((pred_obj, peak_area))
            return _model_output_with_ws_a_gate(
                pred_obj,
                peak_area_mm2=peak_area,
                min_confidence=self.recovery.min_confidence,
                min_margin_pp=self.recovery.min_margin_pp,
            )

        segmenter = TouchSegmenter(
            fingers,
            sample_rate_hz=91.0,
            release_frames=self.release_frames,
            min_contact_s=self.min_contact_s,
            max_contact_s=self.hold_abort_s,
        )
        timing = DirectorTiming(
            analysing_hold_s=0.05 if auto_reset_after_reveal else 1.0,
            reveal_hold_s=0.05 if auto_reset_after_reveal else 5.0,
            measured_hold_s=0.05 if auto_reset_after_reveal else None,
            reset_hold_s=0.05 if auto_reset_after_reveal else 1.5,
            auto_start=True,
            explore_finish_timeout_s=explore_finish_timeout_s,
        )
        director = ShowcaseDirector(session, view, _predict_live, segmenter=segmenter, timing=timing)
        director.start(0.0)
        self.recovery.state = ShowcaseHealthState.LIVE

        coords_by_name = {
            name: np.asarray(resolve_surface_coords(int(n))[0], dtype=float)
            for name, n in zip(fingers.names, fingers.taxels_per_finger)
        }
        baseline_forces: Dict[str, Tuple[float, float, float]] = {n: (0.0, 0.0, 0.0) for n in fingers.names}
        last_seqs = [-1] * len(workers)
        probe_ports: Callable[[], GlovePortDetection] = port_detector or (lambda: detect_glove_ports())
        check_viewer: Optional[Callable[[], bool]] = (
            viewer_liveness_check
            if viewer_liveness_check is not None
            else (check_rerun_viewer_listening if not no_viewer else None)
        )

        key_ctx: Any = nullcontext(None)
        if key_poller is None:
            try:
                from .challenge_runner import _TerminalKeyReader

                key_ctx = _TerminalKeyReader()
            except Exception:
                key_ctx = nullcontext(None)

        t0 = clock()
        last_viewer_check_t = 0.0
        viewer_ever_connected = False
        viewer_fail_streak = 0
        total_frames = 0
        exit_code = 0
        hold_aborted = False
        had_saturation_fault = False

        def _close_workers(ws: Sequence[Any]) -> None:
            for w_obj in ws:
                try:
                    w_obj.close()
                except Exception:
                    pass

        try:
            with key_ctx as term_reader:
                def _next_key() -> Optional[str]:
                    if key_poller is not None:
                        raw_k = key_poller()
                        return str(raw_k).strip().lower() if raw_k else None
                    if term_reader is not None and callable(getattr(term_reader, "poll_key", None)):
                        raw_k = term_reader.poll_key()
                        return str(raw_k).strip().lower() if raw_k else None
                    return None

                while True:
                    if max_frames is not None and total_frames >= max_frames:
                        break

                    key = _next_key()
                    if key == "q":
                        break
                    if key == "c":
                        if segmenter.in_contact or hold_aborted or had_saturation_fault:
                            session.notice = "Cannot zero-tare while touching — open hand in free air before zeroing."
                            director.render_now(clock() - t0)
                        else:
                            ok_all = all(bool(w.rezero_hardware()) for w in workers)
                            if ok_all:
                                self.recovery.clear_drift_after_rezero()
                                calibrated_state = True
                                had_saturation_fault = False
                                session.update_health(
                                    HardwareHealth(
                                        source=DataSource.LIVE,
                                        fingers=fingers,
                                        sample_rate_hz=91.0,
                                        firmware=firmware_str,
                                        calibrated=True,
                                        faults=(),
                                    )
                                )
                                session.notice = "Hardware zero-tare complete in free air."
                                director.tick(clock() - t0)
                                director.render_now(clock() - t0)
                            else:
                                session.notice = "Hardware zero-tare failed — check USB connection."
                                director.render_now(clock() - t0)
                    elif key:
                        director.operator_key(key)

                    # Scenario 4: Rerun viewer liveness check with startup grace period and retry threshold
                    elapsed_check = clock() - t0
                    if check_viewer is not None and (elapsed_check - last_viewer_check_t) >= float(viewer_check_interval_s):
                        last_viewer_check_t = elapsed_check
                        if check_viewer():
                            viewer_ever_connected = True
                            viewer_fail_streak = 0
                        elif not viewer_ever_connected and elapsed_check < float(viewer_startup_grace_s):
                            pass  # Allow desktop Rerun window time to bind 127.0.0.1:9876 on launch
                        else:
                            viewer_fail_streak += 1
                            if viewer_fail_streak >= max(1, int(viewer_close_retries)):
                                v_act = self.recovery.handle_rerun_viewer_closed(respawn_fn=viewer_respawn_fn)
                                if v_act.state == ShowcaseHealthState.LIVE:
                                    viewer_ever_connected = True
                                    viewer_fail_streak = 0
                                    view.log_static()
                                    session.notice = f"{v_act.banner_title}: {v_act.operator_message}"
                                    director.render_now(elapsed_check)
                                else:
                                    if segmenter.in_contact:
                                        segmenter.reset()
                                        self.recovery.discarded_episodes += 1
                                    session.update_health(
                                        HardwareHealth(
                                            source=DataSource.LIVE,
                                            fingers=fingers,
                                            sample_rate_hz=91.0,
                                            firmware=firmware_str,
                                            calibrated=calibrated_state,
                                            faults=("Rerun viewer closed",),
                                        )
                                    )
                                    session.notice = f"{v_act.banner_title}: {v_act.operator_message}"
                                    print(
                                        f"[RECOVERY] {v_act.banner_title}: {v_act.operator_message}",
                                        file=sys.stderr,
                                    )
                                    exit_code = 4
                                    break

                    # Poll active boards (fail-fast snapshot invariant -> Scenarios 2 & 3)
                    try:
                        snaps = {int(getattr(w, "board_idx")): w.snapshot(raise_on_error=True) for w in workers}
                    except Exception as exc:
                        port_name = str(getattr(workers[0], "port", "unknown")) if workers else "unknown"
                        in_flight = segmenter.in_flight_frames
                        segmenter.reset()
                        hold_aborted = False
                        disc_act = self.recovery.handle_glove_disconnected_mid_recording(
                            port=port_name,
                            error=str(exc),
                            in_flight_frames=in_flight,
                        )
                        _close_workers(workers)
                        workers = []
                        calibrated_state = False
                        session.update_health(
                            HardwareHealth(
                                source=DataSource.LIVE,
                                fingers=fingers,
                                sample_rate_hz=0.0,
                                firmware=firmware_str,
                                calibrated=False,
                                faults=(f"stream lost: {exc}",),
                            )
                        )
                        session.notice = f"{disc_act.banner_title}: {disc_act.operator_message}"
                        director.render_now(clock() - t0)
                        print(
                            f"[RECOVERY] {disc_act.banner_title}: {disc_act.operator_message}",
                            file=sys.stderr,
                        )

                        # Scenario 3: Bounded automatic reconnection probe (~18 s default window)
                        reconnected = False
                        total_attempts = max(0, int(max_reconnect_attempts))
                        for attempt_idx in range(1, total_attempts + 1):
                            if _next_key() == "q":
                                break
                            det = probe_ports()
                            if not det.connected:
                                pend_act = self.recovery.handle_glove_reconnected(det, expected_ports=active_ports)
                                wait_msg = (
                                    f"{pend_act.banner_title} "
                                    f"(attempt {attempt_idx}/{total_attempts}): {pend_act.operator_message}"
                                )
                                session.notice = wait_msg
                                director.render_now(clock() - t0)
                                if attempt_idx == 1 or attempt_idx == total_attempts or (attempt_idx % 3 == 0):
                                    print(f"[RECOVERY] {wait_msg}", file=sys.stderr)
                                sleep_fn(float(reconnect_interval_s))
                                continue

                            try:
                                new_workers, new_specs, new_binding, new_n_pts = opener(
                                    list(det.ports),
                                    int(baud),
                                    False,
                                )
                            except Exception as reopen_exc:
                                print(
                                    f"[RECOVERY] Port detected ({', '.join(det.ports)}), handshake retry "
                                    f"{attempt_idx}/{total_attempts} ({reopen_exc})...",
                                    file=sys.stderr,
                                )
                                sleep_fn(float(reconnect_interval_s))
                                continue

                            try:
                                new_fingers = FingerConfiguration.from_board(new_specs, new_n_pts)
                                new_active_cfg = ActiveFingerConfig.from_finger_configuration(
                                    new_fingers, source="board_probe"
                                )
                                new_mismatch = self.recovery.handle_configuration_mismatch(self.bundle, new_active_cfg)
                            except Exception:
                                _close_workers(new_workers)
                                sleep_fn(float(reconnect_interval_s))
                                continue

                            if (new_mismatch is not None and not new_mismatch.can_continue) or (
                                new_fingers.names != fingers.names
                            ):
                                _close_workers(new_workers)
                                mismatch_msg = (
                                    "GLOVE RECONNECTED WITH DIFFERENT FINGER LAYOUT — "
                                    "restart showcase to rebuild domes cleanly."
                                )
                                session.notice = mismatch_msg
                                director.render_now(clock() - t0)
                                print(f"[RECOVERY] {mismatch_msg}", file=sys.stderr)
                                break

                            # Sample resting forces on reconnected boards without blocking or auto-taring under load
                            resting_forces: Dict[str, Tuple[float, float, float]] = {}
                            try:
                                r_snaps = {
                                    int(getattr(w, "board_idx")): w.snapshot(raise_on_error=False)
                                    for w in new_workers
                                }
                                for fname in fingers.names:
                                    w_ref, raw_mod = new_binding[fname]
                                    _, f_map, _ = r_snaps[int(getattr(w_ref, "board_idx"))]
                                    if raw_mod in f_map:
                                        resting_forces[fname] = f_map[raw_mod]
                            except Exception:
                                resting_forces = {}

                            reconn_act = self.recovery.handle_glove_reconnected(
                                det,
                                resting_forces_n=resting_forces or None,
                                prior_baseline_n=baseline_forces,
                                expected_ports=active_ports or None,
                            )
                            workers = list(new_workers)
                            finger_binding = dict(new_binding)
                            active_ports = list(det.ports)
                            last_seqs = [-1] * len(workers)
                            calibrated_state = not reconn_act.requires_recalibration
                            had_saturation_fault = False
                            session.update_health(
                                HardwareHealth(
                                    source=DataSource.LIVE,
                                    fingers=fingers,
                                    sample_rate_hz=91.0,
                                    firmware=firmware_str,
                                    calibrated=calibrated_state,
                                    faults=(),
                                )
                            )
                            if calibrated_state:
                                director.tick(clock() - t0)
                            session.notice = f"{reconn_act.banner_title}: {reconn_act.operator_message}"
                            director.render_now(clock() - t0)
                            print(
                                f"[RECOVERY] {reconn_act.banner_title}: {reconn_act.operator_message}",
                                file=sys.stderr,
                            )
                            reconnected = True
                            break

                        if not reconnected:
                            giveup_msg = (
                                f"Glove reconnection failed after {total_attempts} attempt(s) — "
                                "exiting cleanly (checkpoint saved). Plug in the USB data cable and relaunch."
                            )
                            session.notice = giveup_msg
                            director.render_now(clock() - t0)
                            print(f"[RECOVERY] {giveup_msg}", file=sys.stderr)
                            exit_code = 3
                            break
                        continue

                    seqs = [snaps[int(getattr(w, "board_idx"))][0] for w in workers]
                    if seqs == last_seqs:
                        sleep_fn(0.005)
                        director.tick(clock() - t0)
                        continue
                    last_seqs = seqs
                    t_now = clock() - t0
                    total_frames += 1

                    # Collect saturation faults reported by workers; wait for full release before re-arming
                    faults: List[str] = []
                    for w in workers:
                        fn_faults = getattr(w, "snapshot_faults", None)
                        if callable(fn_faults):
                            faults.extend(str(f) for f in fn_faults())
                    if faults:
                        unique_faults = tuple(sorted(set(faults)))
                        if segmenter.in_contact:
                            segmenter.reset()
                            self.recovery.discarded_episodes += 1
                        had_saturation_fault = True
                        session.update_health(
                            HardwareHealth(
                                source=DataSource.LIVE,
                                fingers=fingers,
                                sample_rate_hz=91.0,
                                firmware=firmware_str,
                                calibrated=calibrated_state,
                                faults=unique_faults,
                            )
                        )
                        session.notice = (
                            f"Sensor saturation fault ({', '.join(unique_faults)}) — partial touch discarded. "
                            "Release load; resumes automatically once fault clears and hand is open (or press 'c' in free air to re-zero)."
                        )
                        director.render_now(t_now)
                        continue

                    frame = frame_from_board_snapshots(t_now, fingers, finger_binding, snaps, coords_by_name)
                    frame_forces = {
                        name: (float(frame.wrench_n[fi, 0]), float(frame.wrench_n[fi, 1]), float(frame.wrench_n[fi, 2]))
                        for fi, name in enumerate(fingers.names)
                    }
                    frame_pts = {
                        name: [(int(p[0]), int(p[1]), int(p[2])) for p in frame.taxels_lsb[fi]]
                        for fi, name in enumerate(fingers.names)
                    }

                    if had_saturation_fault:
                        had_saturation_fault = False
                        any_still_on = any(
                            is_fingertip_contact(
                                float(frame.wrench_n[fi, 2]),
                                frame.taxels_lsb[fi].tolist(),
                                holding=True,
                                relaxed=True,
                            )
                            for fi in range(fingers.count)
                        )
                        if any_still_on:
                            # Reuse long-hold wait-for-release guard: stay in Stage 1 until fingers fully open
                            # so the remainder of the cut-off squeeze is never recorded or classified.
                            hold_aborted = True
                            session.notice = (
                                "Sensor saturation cleared — open hand completely before the next clean squeeze."
                            )
                            director.render_now(t_now)
                        else:
                            session.update_health(
                                HardwareHealth(
                                    source=DataSource.LIVE,
                                    fingers=fingers,
                                    sample_rate_hz=91.0,
                                    firmware=firmware_str,
                                    calibrated=calibrated_state,
                                    faults=(),
                                )
                            )
                            director.tick(t_now)
                            session.notice = (
                                "Sensor saturation cleared — ready for the next clean squeeze."
                                if calibrated_state
                                else "Sensor saturation cleared — hold hand open and press 'c' to zero-tare."
                            )
                            director.render_now(t_now)

                    if hold_aborted:
                        view.log_frame(frame)
                        any_still_on = any(
                            is_fingertip_contact(
                                float(frame.wrench_n[fi, 2]),
                                frame.taxels_lsb[fi].tolist(),
                                holding=True,
                                relaxed=True,
                            )
                            for fi in range(fingers.count)
                        )
                        if not any_still_on:
                            hold_aborted = False
                            if session.health.faults:
                                session.update_health(
                                    HardwareHealth(
                                        source=DataSource.LIVE,
                                        fingers=fingers,
                                        sample_rate_hz=91.0,
                                        firmware=firmware_str,
                                        calibrated=calibrated_state,
                                        faults=(),
                                    )
                                )
                            self.recovery.state = ShowcaseHealthState.LIVE
                            director.tick(t_now)
                            session.notice = (
                                "Hand released — ready for the next clean squeeze."
                                if calibrated_state
                                else "Hand released — hold hand open and press 'c' to zero-tare."
                            )
                            director.render_now(t_now)
                        else:
                            director.tick(t_now)
                        continue

                    if not segmenter.in_contact:
                        drift_act = self.recovery.evaluate_sensor_drift(
                            frame_forces,
                            baseline_forces,
                            distributed_lsb=frame_pts,
                        )
                        if drift_act is not None:
                            session.notice = f"{drift_act.banner_title}: {drift_act.operator_message}"
                            director.render_now(t_now)

                    prev_reveals = len(director.reveals)
                    director.frame(frame)
                    if len(director.reveals) > prev_reveals and last_live_pred:
                        p_obj, p_area = last_live_pred[-1]
                        self.recovery.evaluate_prediction_outcome(
                            p_obj,
                            model_identity=model_identity,
                            mode=self.showcase_mode,
                            product=self.product,
                            n_fingers=fingers.count,
                            is_derived=fingers.is_derived,
                            peak_area_mm2=p_area,
                        )

                    # Scenario 10: Structured hold-timeout flag (replaces fragile text matching)
                    if director.last_reject_was_hold_timeout:
                        held_s = (
                            director.last_segment_event.held_s
                            if director.last_segment_event is not None
                            and director.last_segment_event.held_s is not None
                            else self.hold_abort_s
                        )
                        act10 = self.recovery.evaluate_incomplete_release(
                            frame_forces,
                            frame_pts,
                            contact_duration_s=held_s,
                            timeout_s=self.hold_abort_s,
                        )
                        hold_aborted = True
                        if act10 is not None:
                            session.notice = f"{act10.banner_title}: {act10.operator_message}"
                            print(
                                f"[RECOVERY] {act10.banner_title}: {act10.operator_message}",
                                file=sys.stderr,
                            )
                        director.render_now(t_now)
        except KeyboardInterrupt:
            pass
        finally:
            if close_stream:
                rec.flush()
                rec.disconnect()
            _close_workers(workers)
            if checkpoint_path is not None:
                self.recovery.save_restart_checkpoint(
                    checkpoint_path,
                    mode=self.mode,
                    model_sha256=self.bundle.sha256,
                    is_replay=False,
                    completed_trials=len(director.reveals),
                    last_ports=active_ports,
                )

        return LiveSessionResult(
            mode=self.mode,
            finger_config=active_cfg,
            completed_demonstrations=len(director.reveals),
            total_frames=total_frames,
            discarded_episodes=self.recovery.discarded_episodes,
            last_reveal=director.reveals[-1] if director.reveals else None,
            stages_visited=tuple(int(st) for _, st, _ in director.stage_log),
            exit_code=exit_code,
            final_stage=session.stage,
            final_notice=session.notice,
            recovery_state=self.recovery.state,
            reconnection_count=self.recovery.reconnection_count,
        )


def check_rerun_viewer_listening(host: str = "127.0.0.1", port: int = 9876, timeout_s: float = 0.15) -> bool:
    """Non-blocking loopback check for whether a local Rerun viewer gRPC endpoint is listening."""
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout_s)):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# 9. Dedicated CLI Entrypoint (`python -m paxini_grip.showcase_runtime`)
# ---------------------------------------------------------------------------


def build_showcase_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paxini-ces-showcase",
        description="CES offline-first Rerun-only 8-stage tactile showcase runtime & failure-recovery launcher.",
    )
    p.add_argument(
        "--mode",
        choices=list(SHOWCASE_MODES),
        default="blind",
        help="Showcase mode: blind (Mode A), inspect (Mode B known-product QA), or explore (Mode C multi-touch).",
    )
    p.add_argument(
        "--product",
        default=None,
        help="Operator-declared product for --mode inspect (Mode B), e.g. croissant, soft_bun, white_sandwich_bread.",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_SHOWCASE_MODEL,
        help="Verified model checkpoint .npz path (default: models/bakery_tacnet_v2.npz; never falls back silently).",
    )
    p.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional full or prefix SHA-256 checksum to enforce against --model.",
    )
    p.add_argument(
        "--online-state",
        type=Path,
        default=None,
        help="Optional Tier-1 online state .npz (checked fail-closed; omit for frozen CES showcase).",
    )
    p.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Recorded tactile .npz episode or dataset directory for offline REPLAY playback (zero glove needed).",
    )
    p.add_argument(
        "--derive-2f",
        action="store_true",
        help="Derive a clearly-labelled DERIVED 2-finger (Index-Tip, Middle-Tip) view from a 4-finger replay recording.",
    )
    p.add_argument(
        "--save-rrd",
        type=Path,
        default=None,
        help="Optional path to record the 8-stage Rerun session to a local .rrd file.",
    )
    p.add_argument(
        "--episode",
        default=None,
        help="Optional episode ID filter when --replay points to a recorded dataset directory.",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Replay playback speed multiplier (default: 1.0; use 0 for instant headless verification).",
    )
    p.add_argument(
        "--ports",
        default=None,
        help="Optional comma-separated PaXini serial port override (auto-detected if omitted).",
    )
    p.add_argument("--baud", type=int, default=921600, help="PaXini GEN4 serial baud rate (default: 921600).")
    p.add_argument("--no-calibrate", action="store_true", help="Skip startup hardware zero-tare on live glove.")
    p.add_argument("--audio", action="store_true", help="Reserved flag (offline showcase runs silently by default).")
    p.add_argument("--spawn", action="store_true", help="Force spawning a fresh Rerun viewer window.")
    p.add_argument("--no-viewer", action="store_true", help="Run headless without spawning a Rerun window.")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Run offline readiness, model checksum/self-test, and hardware/replay checks, then print JSON & exit.",
    )
    p.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    p.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN_PP)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_RESTART_CHECKPOINT_PATH)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_showcase_parser().parse_args(list(argv) if argv is not None else None)
    explicit_ports = [s.strip() for s in args.ports.split(",") if s.strip()] if args.ports else None

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PAXINI_OFFLINE"] = "1"

    if args.check_only:
        report = verify_offline_readiness(
            mode=args.mode,
            model_path=args.model,
            expected_sha256=args.expected_sha256,
            online_state_path=args.online_state,
            replay_fixture=args.replay,
            derive_2f=bool(args.derive_2f),
            require_glove=(args.replay is None),
            require_rerun_cli=not args.no_viewer,
            explicit_ports=explicit_ports,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ready else 2

    gate_ok, gate_detail = check_ws_a_abstention_gate_available()
    if not gate_ok:
        print(
            f"ERROR [ABSTENTION GATE UNAVAILABLE]: {gate_detail} "
            "(fail-closed: refusing to launch without WS-A abstention gate).",
            file=sys.stderr,
        )
        return 2

    recovery = ShowcaseFailureRecoveryManager(
        min_confidence=args.min_confidence,
        min_margin_pp=args.min_margin,
    )

    try:
        bundle = load_verified_showcase_model(
            args.model,
            expected_sha256=args.expected_sha256,
            allow_legacy_v1=False,
            run_self_test=True,
        )
    except ModelMissingError as exc:
        act = recovery.handle_missing_model(exc)
        print(f"ERROR [{act.banner_title}]: {act.operator_message}", file=sys.stderr)
        for step in act.recovery_steps:
            print(f"  -> {step}", file=sys.stderr)
        return 2
    except ModelInvalidError as exc:
        act = recovery.handle_invalid_model(exc)
        print(f"ERROR [{act.banner_title}]: {act.operator_message}", file=sys.stderr)
        for step in act.recovery_steps:
            print(f"  -> {step}", file=sys.stderr)
        return 2

    try:
        validate_online_state_compatibility(args.online_state, bundle, strict=True)
    except IncompatibleOnlineStateError as exc:
        act = recovery.handle_incompatible_online_state(exc)
        print(f"ERROR [{act.banner_title}]: {act.operator_message}", file=sys.stderr)
        for step in act.recovery_steps:
            print(f"  -> {step}", file=sys.stderr)
        return 2

    restart_action = recovery.recover_after_restart(args.checkpoint, expected_model_sha256=bundle.sha256)
    print(
        f"[CES SHOWCASE] Verified {bundle.architecture} Gen {bundle.model_generation} "
        f"| model={bundle.model_path} | sha256={bundle.sha256_short} "
        f"| self_test={bundle.self_test_latency_ms:.2f}ms | offline=True"
    )
    if restart_action.details.get("restored"):
        print(f"[CES SHOWCASE] {restart_action.operator_message}")

    # Replay path: zero serial ports opened, unified UX 8-stage showcase + unmistakable REPLAY provenance
    if args.replay is not None:
        try:
            episodes = load_replay_fixture(
                args.replay,
                episode_id=args.episode,
                derive_2f=bool(args.derive_2f),
            )
        except ReplayFixtureError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for line in format_showcase_startup_banner(
            bundle,
            mode=args.mode,
            finger_specs=[(n, n.lower()) for n in episodes[0].finger_names],
            n_pts_by_name=episodes[0].finger_config.taxel_counts,
            is_replay=True,
            online_state_path=args.online_state,
        ):
            print(line)
        print(f"[CES SHOWCASE] === {REPLAY_BANNER} ({len(episodes)} episode(s)) ===")
        for ep in episodes:
            print(
                f"  [REPLAY EPISODE] {ep.episode_id} | {ep.finger_config.display_banner} "
                f"| derived={ep.is_derived} | synthetic={ep.is_synthetic}"
            )
        try:
            driver = ReplayShowcaseDriver(
                bundle,
                mode=args.mode,
                product=args.product,
                recovery=recovery,
            )
            res = driver.run_episodes(
                episodes,
                speed=args.speed,
                log_to_rerun=not args.no_viewer,
                spawn=args.spawn,
                no_viewer=args.no_viewer,
                save_rrd_path=args.save_rrd,
            )
        except ShowcaseConfigError as exc:
            print(f"ERROR [SHOWCASE CONFIG]: {exc}", file=sys.stderr)
            return 2

        recovery.save_restart_checkpoint(
            args.checkpoint,
            mode=args.mode,
            model_sha256=bundle.sha256,
            is_replay=True,
            completed_trials=len(res.outcomes),
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    # Live path: dynamic auto glove port discovery (never opens serial ports during detection)
    # Runs the unified UX 8-stage showcase loop (ShowcaseSession + ShowcaseRerunView + ShowcaseDirector).
    det = detect_glove_ports(explicit_ports=explicit_ports)
    if not det.connected:
        act = recovery.handle_glove_disconnected_before_launch(det)
        print(f"ERROR [{act.banner_title}]: {act.operator_message}", file=sys.stderr)
        for step in act.recovery_steps:
            print(f"  -> {step}", file=sys.stderr)
        return 3

    print(
        f"[CES SHOWCASE] Glove detected: {det.finger_config.display_banner} "
        f"| ports={', '.join(det.ports)} | mode={args.mode} "
        f"| model_supports={list(bundle.supported_finger_counts)}F | camera=OFF | network=OFF"
    )
    recovery.save_restart_checkpoint(
        args.checkpoint,
        mode=args.mode,
        model_sha256=bundle.sha256,
        is_replay=False,
        completed_trials=0,
        last_ports=det.ports,
    )

    try:
        live_driver = LiveShowcaseDriver(
            bundle,
            mode=args.mode,
            product=args.product,
            recovery=recovery,
        )
        live_res = live_driver.run(
            ports=det.ports,
            baud=int(args.baud),
            calibrate=not args.no_calibrate,
            spawn=bool(args.spawn),
            no_viewer=bool(args.no_viewer),
            save_rrd_path=args.save_rrd,
            checkpoint_path=args.checkpoint,
            online_state_path=args.online_state,
        )
    except (ShowcaseConfigError, ShowcaseRuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return int(live_res.exit_code)


if __name__ == "__main__":
    sys.exit(main())
