from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .features import count_drops
from .voxel_map import is_fingertip_contact

TAXELS_PER_FINGER = 85
SUPPORTED_FINGER_COUNTS = (2, 3, 4)
DEFAULT_SHOWCASE_MODEL_PATH = Path("models/bakery_tacnet_v2.npz")
KNOWN_MODEL_SCHEMAS = ("paxini_tacnet_v2", "paxini_tacnet91_v1")
DEFAULT_MIN_CONFIDENCE = 0.50
DEFAULT_MIN_MARGIN_PP = 10.0
DEFAULT_MIN_RATE_HZ = 80.0
CONTACT_THRESHOLD_N = 0.35
CONTACT_THRESHOLD_LSB = 3
NON_BREAD_METRIC_KEYS = ("not_bread_rejection_rate", "non_bread_rejection_rate", "non_bread_true_reject_pct")
TRAINING_SHIFT_DATES = frozenset({"2026-12-28", "2026-12-29"})
TRAINING_SHIFT_DATASET_PREFIX = "YiChuLau/paxini-paper-bag-tactile-91hz"

FINGER_INITIALS: Dict[str, str] = {
    "thumb": "T",
    "index": "I",
    "middle": "M",
    "ring": "R",
    "little": "L",
    "pinky": "L",
}
KNOWN_LAYOUTS: Dict[str, str] = {
    "IMRL": "Four-finger glove · Index, Middle, Ring, Little",
    "TIMR": "Four-finger glove · Thumb, Index, Middle, Ring",
    "IM": "Two-finger glove · Index, Middle",
}


class ShowcaseError(Exception):
    pass


class ShowcaseModelError(ShowcaseError):
    pass


class ShowcaseConfigError(ShowcaseError):
    pass


class FingerConfigurationError(ShowcaseError):
    pass


class InvalidTransition(ShowcaseError):
    pass


class ShowcaseStage(enum.IntEnum):
    READY = 1
    AWAITING_CONTACT = 2
    LIVE_CONTACT = 3
    ANALYSING = 4
    REQUEST_TOUCH = 5
    REVEAL = 6
    MEASURED_CHARACTERISTICS = 7
    RESET = 8

    @property
    def title(self) -> str:
        return STAGE_TITLES[self]


STAGE_TITLES: Dict[ShowcaseStage, str] = {
    ShowcaseStage.READY: "Glove connected & calibrated",
    ShowcaseStage.AWAITING_CONTACT: "Waiting for contact",
    ShowcaseStage.LIVE_CONTACT: "Live tactile sensor activity",
    ShowcaseStage.ANALYSING: "Analysing compression & release",
    ShowcaseStage.REQUEST_TOUCH: "Another informative touch",
    ShowcaseStage.REVEAL: "Prediction reveal",
    ShowcaseStage.MEASURED_CHARACTERISTICS: "Measured tactile characteristics",
    ShowcaseStage.RESET: "Reset for next demonstration",
}

_S = ShowcaseStage
ALLOWED_TRANSITIONS: Dict[ShowcaseStage, frozenset] = {
    _S.READY: frozenset({_S.AWAITING_CONTACT}),
    _S.AWAITING_CONTACT: frozenset({_S.LIVE_CONTACT, _S.RESET, _S.READY}),
    _S.LIVE_CONTACT: frozenset({_S.ANALYSING, _S.AWAITING_CONTACT, _S.REQUEST_TOUCH, _S.RESET, _S.READY}),
    _S.ANALYSING: frozenset({_S.REQUEST_TOUCH, _S.REVEAL, _S.RESET, _S.READY}),
    _S.REQUEST_TOUCH: frozenset({_S.LIVE_CONTACT, _S.REVEAL, _S.RESET, _S.READY}),
    _S.REVEAL: frozenset({_S.MEASURED_CHARACTERISTICS, _S.RESET, _S.READY}),
    _S.MEASURED_CHARACTERISTICS: frozenset({_S.RESET, _S.READY}),
    _S.RESET: frozenset({_S.AWAITING_CONTACT, _S.READY}),
}


class ShowcaseMode(str, enum.Enum):
    BLIND_IDENTIFICATION = "A"
    KNOWN_PRODUCT_QA = "B"
    ACTIVE_EXPLORATION = "C"


@dataclass(frozen=True)
class ModeProfile:
    mode: ShowcaseMode
    badge: str
    subtitle: str
    is_blind: bool
    requires_product: bool
    min_touches: int
    max_touches: int
    shows_factory_verdict: bool
    touch_plan: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.mode is ShowcaseMode.KNOWN_PRODUCT_QA and self.is_blind:
            raise ShowcaseConfigError("Mode B (known-product inspection) can never be labelled blind")
        if self.requires_product and self.is_blind:
            raise ShowcaseConfigError("A mode that is given the product identity is not blind")
        if not 1 <= self.min_touches <= self.max_touches:
            raise ShowcaseConfigError("touch limits must satisfy 1 <= min_touches <= max_touches")
        if not self.touch_plan:
            raise ShowcaseConfigError("every mode needs at least one touch prompt")

    @property
    def code(self) -> str:
        return self.mode.value

    def prompt_for_touch(self, index: int, product_display: str = "") -> str:
        text = self.touch_plan[min(index, len(self.touch_plan) - 1)]
        return text.format(product=product_display or "sample")


MODE_PROFILES: Dict[ShowcaseMode, ModeProfile] = {
    ShowcaseMode.BLIND_IDENTIFICATION: ModeProfile(
        mode=ShowcaseMode.BLIND_IDENTIFICATION,
        badge="MODE A · BLIND IDENTIFICATION",
        subtitle="Unidentified sample — no product information is given to the model.",
        is_blind=True,
        requires_product=False,
        min_touches=1,
        max_touches=2,
        shows_factory_verdict=False,
        touch_plan=(
            "Squeeze the sample gently with all fingertips, hold briefly, then release.",
            "Inconclusive so far — squeeze once more at a different spot.",
        ),
    ),
    ShowcaseMode.KNOWN_PRODUCT_QA: ModeProfile(
        mode=ShowcaseMode.KNOWN_PRODUCT_QA,
        badge="MODE B · KNOWN-PRODUCT QUALITY INSPECTION",
        subtitle="Product declared by the operator — freshness estimate only. Not a blind test.",
        is_blind=False,
        requires_product=True,
        min_touches=1,
        max_touches=2,
        shows_factory_verdict=True,
        touch_plan=(
            "Squeeze the {product} gently at its centre, hold briefly, then release.",
            "Inconclusive so far — squeeze the {product} again near one end.",
        ),
    ),
    ShowcaseMode.ACTIVE_EXPLORATION: ModeProfile(
        mode=ShowcaseMode.ACTIVE_EXPLORATION,
        badge="MODE C · ACTIVE TACTILE EXPLORATION",
        subtitle="Guided multi-touch exploration — no product information is given to the model.",
        is_blind=True,
        requires_product=False,
        min_touches=3,
        max_touches=5,
        shows_factory_verdict=False,
        touch_plan=(
            "Touch 1 — squeeze the centre gently, then release.",
            "Touch 2 — squeeze near one end, then release.",
            "Touch 3 — slide the fingertips slowly across the top surface.",
            "Touch 4 — squeeze the opposite end, then release.",
            "Touch 5 — squeeze the centre again, a little firmer.",
        ),
    ),
}


def mode_profile(mode: ShowcaseMode | str) -> ModeProfile:
    try:
        key = mode if isinstance(mode, ShowcaseMode) else ShowcaseMode(str(mode).strip().upper())
    except ValueError as exc:
        raise ShowcaseConfigError(f"Unknown showcase mode {mode!r}; expected A, B or C") from exc
    return MODE_PROFILES[key]


class DataSource(str, enum.Enum):
    LIVE = "LIVE"
    REPLAY = "REPLAY"


class Provenance(str, enum.Enum):
    RECORDED = "RECORDED"
    SYNTHETIC = "SYNTHETIC"
    UNVERIFIED = "UNVERIFIED"


REPLAY_BANNERS: Dict[Provenance, str] = {
    Provenance.RECORDED: "REPLAY · RECORDED SESSION",
    Provenance.SYNTHETIC: "REPLAY · SYNTHETIC FIXTURE — NOT A REAL RECORDING",
    Provenance.UNVERIFIED: "REPLAY · PROVENANCE UNVERIFIED",
}


def finger_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") or "finger"


def finger_initial(name: str) -> Optional[str]:
    base = re.sub(r"^B\d+-", "", str(name)).split("-")[0].strip().lower()
    return FINGER_INITIALS.get(base)


def layout_code(names: Sequence[str]) -> Optional[str]:
    initials = [finger_initial(n) for n in names]
    if any(i is None for i in initials):
        return None
    return "".join(i for i in initials if i is not None)


@dataclass(frozen=True)
class FingerConfiguration:
    names: Tuple[str, ...]
    taxels_per_finger: Tuple[int, ...]
    detected_from: str
    derived_from: str = ""

    def __post_init__(self) -> None:
        if not self.names:
            raise FingerConfigurationError("no fingertips declared")
        if len(self.names) != len(self.taxels_per_finger):
            raise FingerConfigurationError("finger names and taxel counts differ in length")
        if len(set(self.names)) != len(self.names):
            raise FingerConfigurationError(f"duplicate finger names: {list(self.names)}")
        if len(set(self.slugs)) != len(self.slugs):
            raise FingerConfigurationError(f"finger names collide after slugging: {list(self.names)}")

    @classmethod
    def from_board(
        cls,
        finger_specs: Sequence[Tuple[str, str]],
        n_pts_by_name: Mapping[str, int],
    ) -> "FingerConfiguration":
        names = tuple(str(name) for name, _ in finger_specs)
        missing = [n for n in names if n not in n_pts_by_name]
        if missing:
            raise FingerConfigurationError(f"board reported no taxel count for {missing}")
        return cls(names, tuple(int(n_pts_by_name[n]) for n in names), "connected board")

    @classmethod
    def from_replay(cls, meta: Mapping[str, object], taxels_shape: Sequence[int]) -> "FingerConfiguration":
        raw = meta.get("finger_names")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise FingerConfigurationError("replay metadata does not declare finger_names")
        names = tuple(str(n) for n in raw)
        if len(taxels_shape) != 4 or int(taxels_shape[3]) != 3:
            raise FingerConfigurationError(f"tactile_taxels must be (T, F, N, 3), got {tuple(taxels_shape)}")
        if int(taxels_shape[1]) != len(names):
            raise FingerConfigurationError(
                f"metadata declares {len(names)} fingers but the recording holds {int(taxels_shape[1])}"
            )
        declared = meta.get("n_taxels_per_finger")
        n_tax = int(taxels_shape[2])
        if declared is not None and int(declared) != n_tax:
            raise FingerConfigurationError(
                f"metadata declares {int(declared)} taxels per finger but the recording holds {n_tax}"
            )
        return cls(names, tuple([n_tax] * len(names)), "replay metadata")

    def select(self, fingers: Sequence[int | str]) -> Tuple["FingerConfiguration", Tuple[int, ...]]:
        indices: List[int] = []
        for f in fingers:
            if isinstance(f, (int, np.integer)):
                idx = int(f)
            elif str(f) in self.names:
                idx = self.names.index(str(f))
            else:
                raise FingerConfigurationError(f"finger {f!r} is not in the recorded layout {list(self.names)}")
            if not 0 <= idx < self.count:
                raise FingerConfigurationError(f"finger index {idx} outside the recorded layout {list(self.names)}")
            if idx in indices:
                raise FingerConfigurationError(f"finger {self.names[idx]} selected twice")
            indices.append(idx)
        if not indices or len(indices) >= self.count:
            raise FingerConfigurationError("a derived view must select a strict subset of the recorded fingers")
        source = f"{self.count}-finger {self.layout_code or 'custom'} recording"
        derived = FingerConfiguration(
            tuple(self.names[i] for i in indices),
            tuple(self.taxels_per_finger[i] for i in indices),
            self.detected_from,
            derived_from=source,
        )
        return derived, tuple(indices)

    @property
    def count(self) -> int:
        return len(self.names)

    @property
    def slugs(self) -> Tuple[str, ...]:
        return tuple(finger_slug(n) for n in self.names)

    @property
    def specs(self) -> List[Tuple[str, str]]:
        return list(zip(self.names, self.slugs))

    @property
    def layout_code(self) -> Optional[str]:
        return layout_code(self.names)

    @property
    def is_derived(self) -> bool:
        return bool(self.derived_from)

    @property
    def profile_name(self) -> str:
        if self.is_derived:
            return f"DERIVED {self.count}-finger view ({', '.join(self.names)}) — from {self.derived_from}; not real {self.count}-finger hardware"
        return KNOWN_LAYOUTS.get(self.layout_code or "", "Custom fingertip layout")

    @property
    def derived_badge(self) -> str:
        return f"DERIVED {self.count}-FINGER VIEW" if self.is_derived else ""

    @property
    def derived_detail(self) -> str:
        if not self.is_derived:
            return ""
        return f"{', '.join(self.names)} selected from a {self.derived_from}. Not real {self.count}-finger hardware."

    @property
    def derived_notice(self) -> str:
        return f"{self.derived_badge} — {self.derived_detail}" if self.is_derived else ""

    @property
    def uniform_taxels(self) -> Optional[int]:
        uniq = set(self.taxels_per_finger)
        return next(iter(uniq)) if len(uniq) == 1 else None

    @property
    def label(self) -> str:
        noun = "finger" if self.count == 1 else "fingers"
        tax = self.uniform_taxels
        tax_txt = f"{tax} taxels each" if tax is not None else "taxels " + "/".join(str(t) for t in self.taxels_per_finger)
        code = self.layout_code or "custom layout"
        derived = " · DERIVED" if self.is_derived else ""
        return f"{code} · {self.count} {noun} · {', '.join(self.names)} · {tax_txt}{derived}"


class Readiness(str, enum.Enum):
    READY = "READY"
    DEGRADED = "DEGRADED"
    NOT_READY = "NOT READY"


@dataclass(frozen=True)
class HardwareHealth:
    source: DataSource
    fingers: FingerConfiguration
    sample_rate_hz: Optional[float]
    firmware: Optional[str] = None
    calibrated: Optional[bool] = None
    faults: Tuple[str, ...] = ()
    min_rate_hz: float = DEFAULT_MIN_RATE_HZ

    def assess(self) -> Tuple[Readiness, Tuple[str, ...]]:
        blocking: List[str] = []
        degraded: List[str] = []
        if self.faults:
            blocking.append("sensor fault: " + ", ".join(self.faults))
        if self.fingers.count not in SUPPORTED_FINGER_COUNTS:
            blocking.append(f"{self.fingers.count} fingertips detected; the showcase supports 2 to 4")
        bad_tax = [n for n, t in zip(self.fingers.names, self.fingers.taxels_per_finger) if t != TAXELS_PER_FINGER]
        if bad_tax:
            blocking.append(f"expected {TAXELS_PER_FINGER} taxels on {', '.join(bad_tax)}")
        if self.source is DataSource.LIVE:
            if self.fingers.is_derived:
                blocking.append("a derived finger view is only allowed for recorded replays")
            if self.calibrated is not True:
                blocking.append("baseline not zeroed — run calibration with the glove in free air")
            if not self.firmware:
                degraded.append("board firmware not reported")
        if self.sample_rate_hz is None or not math.isfinite(self.sample_rate_hz):
            degraded.append("sample rate unknown")
        elif self.sample_rate_hz < self.min_rate_hz:
            degraded.append(f"sample rate {self.sample_rate_hz:.1f} Hz below {self.min_rate_hz:.0f} Hz")
        if blocking:
            return Readiness.NOT_READY, tuple(blocking + degraded)
        if degraded:
            return Readiness.DEGRADED, tuple(degraded)
        return Readiness.READY, ()

    @property
    def readiness(self) -> Readiness:
        return self.assess()[0]

    @property
    def is_ready(self) -> bool:
        return self.readiness is Readiness.READY


class CalibrationEvidence(str, enum.Enum):
    RELIABILITY_VERIFIED = "RELIABILITY_VERIFIED"
    TEMPERATURE_SCALED = "TEMPERATURE_SCALED"
    UNCALIBRATED = "UNCALIBRATED"


def parse_class_label(name: str) -> Tuple[str, Optional[str]]:
    text = str(name)
    if "|" in text:
        product, condition = text.split("|", 1)
        condition = re.sub(r"^verified_", "", condition.strip())
        return product.strip(), condition or None
    return text, None


def humanize(token: Optional[str]) -> str:
    if not token:
        return ""
    return " ".join(w.capitalize() for w in re.split(r"[_\s]+", str(token)) if w)


@dataclass(frozen=True)
class ModelIdentity:
    path: Path
    schema: str
    architecture: str
    generation: Optional[int]
    sha256: str
    class_names: Tuple[str, ...]
    qa_status_map: Mapping[str, str]
    calibration: CalibrationEvidence
    temperature: Optional[float]
    ece: Optional[float]
    ood_available: bool
    ood_threshold: Optional[float] = None
    metrics: Mapping[str, object] = dataclasses.field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def non_bread_rejection_validated(self) -> bool:
        return any(_finite_or_none(self.metrics.get(k)) is not None for k in NON_BREAD_METRIC_KEYS)

    def heldout_accuracy(
        self,
        mode: "ShowcaseMode",
        n_fingers: int,
        *,
        is_derived: bool = False,
    ) -> Optional[Tuple[float, str]]:
        if is_derived:
            return None
        block: Mapping[str, object] = self.metrics
        if n_fingers == 2:
            sub = self.metrics.get("unseen_2f_metrics")
            if not isinstance(sub, Mapping):
                return None
            block = sub
            layout_desc = (
                "from 4-finger recordings cropped to the 2 strongest fingertips — "
                "no real 2-finger hardware evaluation"
            )
        elif n_fingers == 4:
            layout_desc = "4-finger held-out episodes"
        else:
            return None
        key, what = (
            ("sku_conditioned_freshness_acc", "freshness given the declared product")
            if mode is ShowcaseMode.KNOWN_PRODUCT_QA
            else ("joint_6class_acc", "blind product + freshness, 6 classes")
        )
        acc = _finite_or_none(block.get(key))
        return (acc, f"{what}; {layout_desc}" if n_fingers == 2 else f"{what}, {layout_desc}") if acc is not None else None

    @property
    def short_sha(self) -> str:
        return self.sha256[:12]

    @property
    def label(self) -> str:
        gen = f"Gen {self.generation}" if self.generation is not None else "generation unknown"
        return f"{self.name} · {self.architecture} · {gen} · sha256 {self.short_sha}"

    @property
    def products(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for c in self.class_names:
            p, _ = parse_class_label(c)
            if p not in seen:
                seen.append(p)
        return tuple(seen)

    def classes_for_product(self, product: str) -> Tuple[str, ...]:
        return tuple(c for c in self.class_names if parse_class_label(c)[0] == product)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_or_none(value: object) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def verify_showcase_model(
    path: Path | str = DEFAULT_SHOWCASE_MODEL_PATH,
    *,
    meta_path: Optional[Path | str] = None,
    expected_sha256: Optional[str] = None,
) -> ModelIdentity:
    npz_path = Path(path)
    meta_p = Path(meta_path) if meta_path is not None else npz_path.with_name(f"{npz_path.stem}_meta.json")
    if not npz_path.is_file():
        raise ShowcaseModelError(
            f"Showcase model not found: {npz_path}. Pass an explicit, verified --model path; "
            "the showcase never falls back to an untrained bootstrap model."
        )
    if not meta_p.is_file():
        raise ShowcaseModelError(f"Model metadata not found: {meta_p} (required next to {npz_path.name})")
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            keys = set(z.files)
            npz_temperature = _finite_or_none(np.asarray(z["temperature"]).ravel()[0]) if "temperature" in keys else None
            npz_has_ood = "ood_threshold" in keys
            npz_ood = _finite_or_none(np.asarray(z["ood_threshold"]).ravel()[0]) if npz_has_ood else None
    except Exception as exc:
        raise ShowcaseModelError(f"Model weights unreadable: {npz_path} ({exc})") from exc
    if not keys:
        raise ShowcaseModelError(f"Model weights file holds no arrays: {npz_path}")
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShowcaseModelError(f"Model metadata is not valid JSON: {meta_p} ({exc})") from exc
    if not isinstance(meta, dict):
        raise ShowcaseModelError(f"Model metadata must be a JSON object: {meta_p}")
    schema = str(meta.get("schema", ""))
    if schema not in KNOWN_MODEL_SCHEMAS:
        raise ShowcaseModelError(f"Unrecognised model schema {schema!r} in {meta_p}; expected one of {KNOWN_MODEL_SCHEMAS}")
    classes = meta.get("class_names")
    if not isinstance(classes, list) or not classes:
        raise ShowcaseModelError(f"Model metadata has no class_names: {meta_p}")
    class_names = tuple(str(c) for c in classes)
    if len(set(class_names)) != len(class_names):
        raise ShowcaseModelError(f"Model class_names are not unique: {meta_p}")
    digest = _sha256_file(npz_path)
    if expected_sha256 is not None and digest.lower() != str(expected_sha256).strip().lower():
        raise ShowcaseModelError(
            f"Model checksum mismatch for {npz_path}: expected {expected_sha256}, found {digest}"
        )

    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}
    calib = meta.get("calibration") if isinstance(meta.get("calibration"), dict) else {}
    ece = next(
        (v for v in (_finite_or_none(calib.get("ece")), _finite_or_none(metrics.get("ece")), _finite_or_none(meta.get("ece"))) if v is not None),
        None,
    )
    temperature = next(
        (v for v in (_finite_or_none(metrics.get("temperature")), _finite_or_none(meta.get("temperature")), npz_temperature) if v is not None),
        None,
    )
    if ece is not None:
        evidence = CalibrationEvidence.RELIABILITY_VERIFIED
    elif temperature is not None:
        evidence = CalibrationEvidence.TEMPERATURE_SCALED
    else:
        evidence = CalibrationEvidence.UNCALIBRATED
    qa_map = meta.get("qa_status_map") if isinstance(meta.get("qa_status_map"), dict) else {}
    gen = meta.get("model_generation")
    return ModelIdentity(
        path=npz_path,
        schema=schema,
        architecture=str(meta.get("architecture") or schema),
        generation=int(gen) if isinstance(gen, (int, float)) else None,
        sha256=digest,
        class_names=class_names,
        qa_status_map={str(k): str(v) for k, v in qa_map.items()},
        calibration=evidence,
        temperature=temperature,
        ece=ece,
        ood_available=npz_has_ood or _finite_or_none(metrics.get("ood_threshold")) is not None,
        ood_threshold=_finite_or_none(metrics.get("ood_threshold")) if metrics.get("ood_threshold") is not None else npz_ood,
        metrics=dict(metrics),
    )


def confidence_text(evidence: CalibrationEvidence, probability: float) -> Optional[str]:
    pct = 100.0 * float(probability)
    if evidence is CalibrationEvidence.RELIABILITY_VERIFIED:
        return f"Calibrated confidence {pct:.0f}%"
    if evidence is CalibrationEvidence.TEMPERATURE_SCALED:
        return f"Model probability {pct:.0f}% (temperature-scaled; reliability not verified)"
    return None


@dataclass(frozen=True)
class SensorFrame:
    t_s: float
    taxels_lsb: np.ndarray
    wrench_n: np.ndarray
    contact_metrics: Optional[np.ndarray] = None


@dataclass(frozen=True)
class TouchRecording:
    timestamps_s: np.ndarray
    taxels_lsb: np.ndarray
    wrench_n: np.ndarray
    contact_metrics: Optional[np.ndarray]
    fingers: FingerConfiguration
    sample_rate_hz: Optional[float] = None
    episode_id: str = ""

    def __post_init__(self) -> None:
        t = np.asarray(self.timestamps_s)
        tax = np.asarray(self.taxels_lsb)
        wr = np.asarray(self.wrench_n)
        if t.ndim != 1 or tax.ndim != 4 or wr.ndim != 3:
            raise ShowcaseError("touch arrays must be timestamps (T,), taxels (T,F,N,3), wrench (T,F,3)")
        if not (t.shape[0] == tax.shape[0] == wr.shape[0]):
            raise ShowcaseError("touch arrays disagree on frame count")
        if tax.shape[1] != self.fingers.count or wr.shape[1] != self.fingers.count:
            raise ShowcaseError("touch arrays disagree with the finger configuration")

    @property
    def n_frames(self) -> int:
        return int(np.asarray(self.timestamps_s).shape[0])

    @property
    def duration_s(self) -> float:
        t = np.asarray(self.timestamps_s, dtype=float)
        return float(t[-1] - t[0]) if t.size >= 2 else 0.0

    def select_fingers(self, fingers: Sequence[int | str]) -> "TouchRecording":
        derived, idx = self.fingers.select(fingers)
        sel = list(idx)
        metrics = None if self.contact_metrics is None else np.asarray(self.contact_metrics)[:, sel]
        return TouchRecording(
            np.asarray(self.timestamps_s),
            np.asarray(self.taxels_lsb)[:, sel],
            np.asarray(self.wrench_n)[:, sel],
            metrics,
            derived,
            self.sample_rate_hz,
            self.episode_id,
        )

    def window(self, start: int, stop: int) -> "TouchRecording":
        s = slice(max(0, int(start)), min(self.n_frames, int(stop)))
        metrics = None if self.contact_metrics is None else np.asarray(self.contact_metrics)[s]
        return TouchRecording(
            np.asarray(self.timestamps_s)[s],
            np.asarray(self.taxels_lsb)[s],
            np.asarray(self.wrench_n)[s],
            metrics,
            self.fingers,
            self.sample_rate_hz,
            self.episode_id,
        )

    def frames(self) -> "Iterator[SensorFrame]":
        metrics = None if self.contact_metrics is None else np.asarray(self.contact_metrics)
        ts = np.asarray(self.timestamps_s, dtype=float)
        tax = np.asarray(self.taxels_lsb)
        wr = np.asarray(self.wrench_n, dtype=float)
        for i in range(self.n_frames):
            yield SensorFrame(
                float(ts[i]),
                tax[i],
                wr[i],
                None if metrics is None else metrics[i],
            )

    def area_mm2(self) -> np.ndarray:
        if self.contact_metrics is not None and np.asarray(self.contact_metrics).shape[:2] == np.asarray(self.wrench_n).shape[:2]:
            return np.nan_to_num(np.asarray(self.contact_metrics, dtype=float)[:, :, 0])
        per_taxel_mm2 = FINGERTIP_AREA_M2 * 1e6 / TAXELS_PER_FINGER
        return (np.asarray(self.taxels_lsb)[:, :, :, 2] > 0).sum(axis=2).astype(float) * per_taxel_mm2


@dataclass(frozen=True)
class FingerMeasurement:
    name: str
    peak_fz_n: float
    peak_shear_n: float
    peak_area_mm2: float
    cop_mm: Optional[Tuple[float, float]]


@dataclass(frozen=True)
class MeasuredCharacteristics:
    n_frames: int
    contact_detected: bool
    peak_fz_n: float
    peak_shear_n: float
    shear_to_normal_at_peak: Optional[float]
    peak_area_mm2: float
    active_taxels_at_peak: int
    peak_pressure_kpa: float
    loading_force_drops: int
    loading_time_s: float
    release_time_s: float
    area_retention_on_release: Optional[float]
    finger_imbalance: Optional[float]
    per_finger: Tuple[FingerMeasurement, ...]
    onset_index: int
    peak_index: int
    end_index: int


def contact_mask(touch: TouchRecording) -> np.ndarray:
    tax = np.asarray(touch.taxels_lsb)
    wr = np.asarray(touch.wrench_n, dtype=float)
    out = np.zeros(touch.n_frames, dtype=bool)
    holding = [False] * touch.fingers.count
    for t in range(touch.n_frames):
        any_contact = False
        for f in range(touch.fingers.count):
            on = is_fingertip_contact(
                float(wr[t, f, 2]),
                tax[t, f].tolist(),
                threshold_n=CONTACT_THRESHOLD_N,
                threshold_lsb=CONTACT_THRESHOLD_LSB,
                holding=holding[f],
            )
            holding[f] = on
            any_contact = any_contact or on
        out[t] = any_contact
    return out


def measure_touch(touch: TouchRecording, coords_mm: Optional[np.ndarray] = None) -> MeasuredCharacteristics:
    t = np.asarray(touch.timestamps_s, dtype=float)
    wr = np.nan_to_num(np.asarray(touch.wrench_n, dtype=float))
    tax = np.asarray(touch.taxels_lsb, dtype=float)
    area = touch.area_mm2()
    fz_f = np.clip(wr[:, :, 2], 0.0, None)
    shear_f = np.hypot(wr[:, :, 0], wr[:, :, 1])
    fz_total = fz_f.sum(axis=1)
    shear_total = shear_f.sum(axis=1)
    area_total = area.sum(axis=1)

    mask = contact_mask(touch)
    detected = bool(mask.any())
    if detected:
        idx = np.flatnonzero(mask)
        onset, end = int(idx[0]), int(idx[-1])
    else:
        onset, end = 0, max(0, touch.n_frames - 1)
    window = slice(onset, end + 1)
    peak = onset + int(np.argmax(fz_total[window])) if touch.n_frames else 0
    peak_fz = float(fz_total[peak]) if touch.n_frames else 0.0

    loading = fz_total[: peak + 1]
    thr = max(0.08, 0.06 * peak_fz)
    drops = int(count_drops(loading, thr).size) if loading.size >= 3 and peak_fz > 0.1 else 0

    shear_ratio = float(shear_total[peak] / fz_total[peak]) if peak_fz > 1e-6 else None

    taxel_fz_n = np.clip(tax[:, :, :, 2], 0.0, None) * FORCE_LSB_N
    taxel_area_m2 = FINGERTIP_AREA_M2 / TAXELS_PER_FINGER
    peak_kpa = float(taxel_fz_n[window].max() / taxel_area_m2 / 1000.0) if detected else 0.0
    active_at_peak = int((taxel_fz_n[peak] > 0.0).sum()) if touch.n_frames else 0

    retention = None
    if detected and peak_fz > 1e-6:
        half = 0.5 * peak_fz
        up = np.flatnonzero(fz_total[onset : peak + 1] >= half)
        down = np.flatnonzero(fz_total[peak : end + 1] <= half)
        if up.size and down.size:
            a_up = float(area_total[onset + int(up[0])])
            a_down = float(area_total[peak + int(down[0])])
            retention = a_down / a_up if a_up > 1e-9 else None

    per_finger: List[FingerMeasurement] = []
    for f, name in enumerate(touch.fingers.names):
        cop = None
        if coords_mm is not None:
            w = taxel_fz_n[peak, f]
            n = min(len(w), len(coords_mm))
            tot = float(w[:n].sum())
            if tot > 1e-9:
                c = (np.asarray(coords_mm, dtype=float)[:n, :2] * (w[:n] / tot)[:, None]).sum(axis=0)
                cop = (float(c[0]), float(c[1]))
        per_finger.append(
            FingerMeasurement(
                name=name,
                peak_fz_n=float(fz_f[window, f].max()) if touch.n_frames else 0.0,
                peak_shear_n=float(shear_f[window, f].max()) if touch.n_frames else 0.0,
                peak_area_mm2=float(area[window, f].max()) if touch.n_frames else 0.0,
                cop_mm=cop,
            )
        )
    peaks = [m.peak_fz_n for m in per_finger]
    imbalance = (max(peaks) - min(peaks)) / sum(peaks) if len(peaks) >= 2 and sum(peaks) > 1e-9 else None

    return MeasuredCharacteristics(
        n_frames=touch.n_frames,
        contact_detected=detected,
        peak_fz_n=peak_fz,
        peak_shear_n=float(shear_total[window].max()) if touch.n_frames else 0.0,
        shear_to_normal_at_peak=shear_ratio,
        peak_area_mm2=float(area_total[window].max()) if touch.n_frames else 0.0,
        active_taxels_at_peak=active_at_peak,
        peak_pressure_kpa=peak_kpa,
        loading_force_drops=drops,
        loading_time_s=float(t[peak] - t[onset]) if detected else 0.0,
        release_time_s=float(t[end] - t[peak]) if detected else 0.0,
        area_retention_on_release=retention,
        finger_imbalance=imbalance,
        per_finger=tuple(per_finger),
        onset_index=onset,
        peak_index=peak,
        end_index=end,
    )


@dataclass(frozen=True)
class ReplaySource:
    path: Path
    provenance: Provenance
    episode_id: str
    recorded_at_utc: str = ""
    declared_label: str = ""
    dataset: str = ""
    sha256_verified: Optional[bool] = None
    derived_view: str = ""

    @property
    def banner(self) -> str:
        return REPLAY_BANNERS[self.provenance]

    @property
    def is_training_shift(self) -> bool:
        return (
            self.recorded_at_utc in TRAINING_SHIFT_DATES
            and self.dataset.startswith(TRAINING_SHIFT_DATASET_PREFIX)
        )

    def with_derived_view(self, notice: str) -> "ReplaySource":
        return dataclasses.replace(self, derived_view=notice)


@dataclass(frozen=True)
class ReplaySession:
    sources: Tuple[ReplaySource, ...]

    def __post_init__(self) -> None:
        if not self.sources:
            raise ShowcaseError("a replay session needs at least one recorded source")

    @property
    def provenance(self) -> Provenance:
        provs = {s.provenance for s in self.sources}
        if provs == {Provenance.RECORDED}:
            return Provenance.RECORDED
        if Provenance.SYNTHETIC in provs:
            return Provenance.SYNTHETIC
        return Provenance.UNVERIFIED

    @property
    def banner(self) -> str:
        return REPLAY_BANNERS[self.provenance]

    @property
    def derived_view(self) -> str:
        return next((s.derived_view for s in self.sources if s.derived_view), "")

    @property
    def episode_id(self) -> str:
        return " + ".join(s.episode_id for s in self.sources)

    @property
    def is_training_shift(self) -> bool:
        return any(s.is_training_shift for s in self.sources)


def _manifest_entry(npz_path: Path, manifest_path: Path) -> Tuple[Dict[str, object], Dict[str, object]]:
    if not manifest_path.is_file():
        raise ShowcaseError(f"Recorded fixture manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShowcaseError(f"Recorded fixture manifest is not valid JSON: {manifest_path} ({exc})") from exc
    entries = manifest.get("fixtures") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise ShowcaseError(f"Recorded fixture manifest has no fixtures list: {manifest_path}")
    for entry in entries:
        if isinstance(entry, dict) and str(entry.get("file")) == npz_path.name:
            return manifest, entry
    raise ShowcaseError(f"{npz_path.name} is not listed in {manifest_path}")


def load_recorded_fixture(
    npz_path: Path | str,
    manifest_path: Optional[Path | str] = None,
    *,
    fingers: Optional[Sequence[int | str]] = None,
) -> Tuple[TouchRecording, HardwareHealth, ReplaySource]:
    p = Path(npz_path)
    mp = Path(manifest_path) if manifest_path is not None else p.with_name("manifest.json")
    if not p.is_file():
        raise ShowcaseError(f"Replay fixture not found: {p}")
    manifest, entry = _manifest_entry(p, mp)
    with np.load(p, allow_pickle=False) as z:
        missing = [k for k in ("timestamps_s", "tactile_taxels", "resultant_wrench") if k not in z.files]
        if missing:
            raise ShowcaseError(f"Replay fixture {p} is missing arrays {missing}")
        ts = np.asarray(z["timestamps_s"], dtype=float)
        taxels = np.asarray(z["tactile_taxels"])
        wrench = np.asarray(z["resultant_wrench"], dtype=float)
        metrics = np.asarray(z["contact_metrics"], dtype=float) if "contact_metrics" in z.files else None
    recorded_fingers = FingerConfiguration.from_replay({"finger_names": entry.get("finger_names")}, taxels.shape)
    digest = _sha256_file(p)
    declared_sha = str(entry.get("sha256") or "").strip().lower()
    sha_ok = bool(declared_sha) and digest == declared_sha
    provenance = Provenance.RECORDED if sha_ok and entry.get("source_episode") else Provenance.UNVERIFIED
    if str(entry.get("provenance", "")).strip().lower() == "synthetic":
        provenance = Provenance.SYNTHETIC
    rate = float((ts.size - 1) / (ts[-1] - ts[0])) if ts.size >= 2 and ts[-1] > ts[0] else None
    episode_id = str(entry.get("source_episode") or p.stem)
    touch = TouchRecording(ts, taxels, wrench, metrics, recorded_fingers, rate, episode_id)
    archive = str(entry.get("source_archive") or "")
    date = re.search(r"(\d{4}-\d{2}-\d{2})", archive)
    repo = str(manifest.get("dataset_repo") or "")
    rev = str(manifest.get("dataset_revision") or "")
    source = ReplaySource(
        path=p,
        provenance=provenance,
        episode_id=episode_id,
        recorded_at_utc=date.group(1) if date else "",
        declared_label=str(entry.get("ground_truth_class") or ""),
        dataset=f"{repo}@{rev[:10]}" if repo else "",
        sha256_verified=sha_ok,
    )
    if fingers is not None:
        touch = touch.select_fingers(fingers)
        source = source.with_derived_view(touch.fingers.derived_notice)
    health = HardwareHealth(
        source=DataSource.REPLAY,
        fingers=touch.fingers,
        sample_rate_hz=rate,
        firmware=str(entry["firmware"]) if entry.get("firmware") else None,
        calibrated=None,
    )
    return touch, health, source


class GateDecision(str, enum.Enum):
    ACCEPT = "ACCEPT"
    UNCERTAIN = "UNCERTAIN"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    NOT_BREAD = "NOT_BREAD"


_WS_A_VERDICTS: Dict[str, GateDecision] = {
    "BREAD": GateDecision.ACCEPT,
    "NOT_BREAD": GateDecision.NOT_BREAD,
    "UNCERTAIN": GateDecision.UNCERTAIN,
}


def sanitize_gate_reasons(reasons: Sequence[object] | str) -> str:
    """Strip parenthesized numeric values (confidence %, margins pp, raw numbers) to reason names only.

    Guarantees abstention cards and JSON outcomes never leak numeric confidence or margin figures
    (e.g. ``low_conf(42.0%<50%)`` -> ``low_conf``, ``narrow_margin(4.0pp<10pp)`` -> ``narrow_margin``).
    """
    raw_items: List[str]
    if isinstance(reasons, str):
        raw_items = [part.strip() for part in re.split(r"[;,]+", reasons) if part.strip()]
    else:
        raw_items = [str(r).strip() for r in reasons if str(r).strip()]
    names: List[str] = []
    for item in raw_items:
        # Remove parenthesized parameter details and any stray percentage / pp fragments
        cleaned = re.sub(r"\([^)]*\)", "", item).strip()
        cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:%|pp)\b", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = cleaned.replace("%", "").strip()
        cleaned = re.sub(r"\bpp\b", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" :-;.,")
        if cleaned and cleaned not in names:
            names.append(cleaned)
    return "; ".join(names)


@dataclass(frozen=True)
class GateEvaluation:
    """Structured result from WS-A's ``evaluate_bread_abstention`` gate (reason text sanitized)."""

    decision: GateDecision
    reason: str


def evaluate_ws_a_gate_detail(
    pred: object,
    *,
    peak_area_mm2: Optional[float],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> GateEvaluation:
    """Run WS-A's NOT_BREAD / UNCERTAIN gate and return structured decision and sanitized reason tags.

    Fails closed (raises ``ShowcaseError``) if WS-A's gate cannot be imported rather than silently
    degrading to a weaker rule. A ``global_ood``-only rejection maps to
    ``GateDecision.OUT_OF_DISTRIBUTION`` (NOT RECOGNISED — unseen bread or unfamiliar object),
    while per-class OOD or physical plausibility violations remain ``GateDecision.NOT_BREAD``.
    Per-class thresholds are deliberately omitted so abstaining outputs cannot fingerprint a class.
    """
    try:
        from .challenge_runner import evaluate_bread_abstention
    except Exception as exc:
        raise ShowcaseError(
            "WS-A abstention gate (paxini_grip.challenge_runner.evaluate_bread_abstention) "
            f"could not be imported ({exc}); refusing to fall back to a weaker rule."
        ) from exc
    res = evaluate_bread_abstention(
        pred,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
        peak_area_mm2=peak_area_mm2,
    )
    verdict = str(getattr(res, "verdict", "")).strip().upper()
    clean_reason = sanitize_gate_reasons(getattr(res, "reasons", ()))
    reason_tokens = [tok.strip().lower() for tok in clean_reason.split(";") if tok.strip()]

    if verdict == "NOT_BREAD" and reason_tokens == ["global_ood"]:
        decision = GateDecision.OUT_OF_DISTRIBUTION
    else:
        decision = _WS_A_VERDICTS.get(verdict, GateDecision.UNCERTAIN)

    return GateEvaluation(decision=decision, reason=clean_reason)


def evaluate_ws_a_gate(
    pred: object,
    *,
    peak_area_mm2: Optional[float],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> Tuple[Optional[GateDecision], str]:
    """Run WS-A's NOT_BREAD / UNCERTAIN gate (challenge_runner.evaluate_bread_abstention) on one prediction.

    Fails closed (raises ``ShowcaseError``) if WS-A's gate cannot be imported rather than silently
    degrading to a weaker rule. An unknown verdict fails closed to ``UNCERTAIN``. Returned reason
    text is stripped to reason names only (no numeric confidence % or margin pp).
    """
    ev = evaluate_ws_a_gate_detail(
        pred,
        peak_area_mm2=peak_area_mm2,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
    )
    return ev.decision, ev.reason


@dataclass(frozen=True)
class ModelOutput:
    probabilities: Mapping[str, float]
    is_ood: bool
    ood_distance: Optional[float] = None
    ood_threshold: Optional[float] = None
    source: str = "model"
    gate: Optional[GateDecision] = None
    gate_reason: str = ""

    @property
    def gate_source(self) -> str:
        if self.gate is not None:
            return "WS-A abstention gate (per-class OOD + physical plausibility) + confidence/margin rule"
        return "WS-A gate unavailable — OOD flag + confidence/margin rule"


def model_output_from_prediction(
    pred: object,
    *,
    gate: Optional[GateDecision] = None,
    gate_reason: str = "",
) -> ModelOutput:
    return ModelOutput(
        probabilities={str(k): float(v) for k, v in dict(getattr(pred, "probabilities")).items()},
        is_ood=bool(getattr(pred, "is_ood")),
        ood_distance=_finite_or_none(getattr(pred, "ood_distance", None)),
        ood_threshold=_finite_or_none(getattr(pred, "ood_threshold", None)),
        source=str(getattr(pred, "source", "model")),
        gate=gate,
        gate_reason=gate_reason,
    )


def touch_peak_area_mm2(touch: TouchRecording) -> Optional[float]:
    """Largest single-finger contact area of the touch (the input WS-A's gate uses in the challenge runner)."""
    area = touch.area_mm2()
    return float(np.max(area)) if area.size else None


def predict_touch_with_model(
    model: object,
    touch: TouchRecording,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> ModelOutput:
    from .blind_classifier import extract_episode_tensors

    ep = extract_episode_tensors(
        touch.timestamps_s,
        touch.taxels_lsb,
        touch.wrench_n,
        touch.contact_metrics,
        list(touch.fingers.names),
    )
    pred = getattr(model, "predict")(ep)
    ev = evaluate_ws_a_gate_detail(
        pred,
        peak_area_mm2=touch_peak_area_mm2(touch),
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
    )
    return model_output_from_prediction(pred, gate=ev.decision, gate_reason=ev.reason)


_GATE_RANK = {
    GateDecision.NOT_BREAD: 3,
    GateDecision.OUT_OF_DISTRIBUTION: 2,
    GateDecision.UNCERTAIN: 1,
    GateDecision.ACCEPT: 0,
}


def fuse_model_outputs(outputs: Sequence[ModelOutput]) -> ModelOutput:
    if not outputs:
        raise ShowcaseError("no model outputs to fuse")
    if len(outputs) == 1:
        return outputs[0]
    keys: List[str] = []
    for o in outputs:
        for k in o.probabilities:
            if k not in keys:
                keys.append(k)
    mean = {k: float(np.mean([float(o.probabilities.get(k, 0.0)) for o in outputs])) for k in keys}
    total = sum(mean.values())
    if total > 1e-12:
        mean = {k: v / total for k, v in mean.items()}
    dists = [o.ood_distance for o in outputs if o.ood_distance is not None]
    thrs = [o.ood_threshold for o in outputs if o.ood_threshold is not None]
    mean_dist = float(np.mean(dists)) if dists else None
    thr = float(thrs[-1]) if thrs else None
    is_ood = all(o.is_ood for o in outputs) or (mean_dist is not None and thr is not None and mean_dist > thr)
    # NOT_BREAD / OOD on any touch rejects the sample. A per-touch UNCERTAIN does not veto the fused
    # result: the confidence/margin rule is re-applied to the mean probabilities in build_reveal.
    gates = [o.gate for o in outputs if o.gate is not None]
    hard = [g for g in gates if g in (GateDecision.NOT_BREAD, GateDecision.OUT_OF_DISTRIBUTION)]
    if hard:
        gate: Optional[GateDecision] = max(hard, key=lambda g: _GATE_RANK[g])
    elif len(gates) == len(outputs):
        gate = GateDecision.ACCEPT
    else:
        gate = None
    winning = next((o for o in outputs if o.gate is gate and o.gate_reason), None)
    reason = winning.gate_reason if winning is not None else ""
    return ModelOutput(mean, is_ood, mean_dist, thr, f"mean of {len(outputs)} touches", gate, reason)


def assess_confidence(
    probabilities: Mapping[str, float],
    *,
    min_confidence: float,
    min_margin_pp: float,
) -> Tuple[bool, float, float]:
    """Existing challenge rule (challenge_runner.assess_prediction_confidence) applied to probabilities."""
    from .challenge_runner import assess_prediction_confidence

    ranked = sorted(probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
    top = float(ranked[0][1]) if ranked else 0.0
    shim = type("_Probabilities", (), {})()
    shim.probabilities = dict(probabilities)
    shim.confidence = top
    shim.is_ood = False
    uncertain, _runner_up, gap_pp = assess_prediction_confidence(
        shim, min_confidence=min_confidence, min_margin_pp=min_margin_pp
    )
    return bool(uncertain), top, float(gap_pp)


class PredictionOutcome(str, enum.Enum):
    CONFIDENT = "CONFIDENT"
    UNCERTAIN = "UNCERTAIN"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    NOT_BREAD = "NOT_BREAD"
    NO_MODEL_OUTPUT = "NO_MODEL_OUTPUT"

    @property
    def shows_class(self) -> bool:
        return self is PredictionOutcome.CONFIDENT


ABSTAINING_OUTCOMES = frozenset(
    {
        PredictionOutcome.UNCERTAIN,
        PredictionOutcome.OUT_OF_DISTRIBUTION,
        PredictionOutcome.NOT_BREAD,
        PredictionOutcome.NO_MODEL_OUTPUT,
    }
)


@dataclass(frozen=True)
class RevealCard:
    outcome: PredictionOutcome
    mode: ShowcaseMode
    headline: str
    product: Optional[str]
    product_declared: bool
    condition: Optional[str]
    confidence_text: Optional[str]
    reasons: Tuple[str, ...]
    verdict: Optional[str]
    ood_text: Optional[str]
    n_touches: int
    model_label: str
    probability_source: str = ""
    gate_source: str = ""
    accuracy_text: Optional[str] = None
    planned_min_touches: int = 1

    def __post_init__(self) -> None:
        if not self.outcome.shows_class and (self.condition is not None or self.confidence_text is not None):
            raise ShowcaseError(f"{self.outcome.value} reveal must not carry a class or confidence")
        if not self.outcome.shows_class and self.product is not None and not self.product_declared:
            raise ShowcaseError(f"{self.outcome.value} reveal must not name a predicted product")
        if not self.outcome.shows_class:
            for field_text in (self.headline, self.ood_text or "", *self.reasons):
                if "%" in field_text or re.search(r"\bpp\b", field_text, flags=re.IGNORECASE):
                    raise ShowcaseError(
                        f"{self.outcome.value} reveal must not contain percentage or pp figures: {field_text!r}"
                    )
                if re.search(r"(?:per-class|predicted-class)\s+limit", field_text, flags=re.IGNORECASE):
                    raise ShowcaseError(
                        f"{self.outcome.value} reveal must not expose a per-class limit: {field_text!r}"
                    )


def _ranked(probabilities: Mapping[str, float], allowed: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
    items = [(str(k), float(v)) for k, v in probabilities.items() if allowed is None or k in allowed]
    return sorted(items, key=lambda kv: kv[1], reverse=True)


def _class_display(class_name: str, *, with_product: bool = True) -> str:
    product, condition = parse_class_label(class_name)
    if not with_product:
        return humanize(condition) or humanize(product)
    return f"{humanize(product)} · {humanize(condition)}" if condition else humanize(product)


ABSTAIN_HEADLINES: Dict[PredictionOutcome, str] = {
    PredictionOutcome.UNCERTAIN: "UNCERTAIN — no prediction made",
    PredictionOutcome.OUT_OF_DISTRIBUTION: "NOT RECOGNISED — outside the model's training distribution",
    PredictionOutcome.NOT_BREAD: "NOT BREAD — the sample was rejected before classification",
    PredictionOutcome.NO_MODEL_OUTPUT: "NO PREDICTION — model inference not run",
}


def build_reveal(
    profile: ModeProfile,
    model: ModelIdentity,
    fused: Optional[ModelOutput],
    *,
    n_touches: int,
    product: Optional[str] = None,
    n_fingers: int = 4,
    is_derived: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> RevealCard:
    declared = profile.requires_product
    base = dict(
        mode=profile.mode,
        product=humanize(product) if declared and product else None,
        product_declared=declared,
        n_touches=n_touches,
        model_label=model.label,
        planned_min_touches=profile.min_touches,
    )

    def abstain(outcome: PredictionOutcome, reasons: Sequence[str], verdict: Optional[str], **extra: object) -> RevealCard:
        extra.setdefault("ood_text", None)
        return RevealCard(
            outcome=outcome,
            headline=ABSTAIN_HEADLINES[outcome],
            condition=None,
            confidence_text=None,
            reasons=tuple(r for r in reasons if r),
            verdict=verdict if profile.shows_factory_verdict else None,
            **base,  # type: ignore[arg-type]
            **extra,  # type: ignore[arg-type]
        )

    if fused is None:
        return abstain(PredictionOutcome.NO_MODEL_OUTPUT, ("No model output was supplied for this demonstration.",), None)
    clean_gate_reason = sanitize_gate_reasons(fused.gate_reason) if fused.gate_reason else ""
    # Always report only global distance and global limit (never per-class thresholds, which fingerprint a hidden class).
    ood_text = None
    if fused.ood_distance is not None and fused.ood_threshold is not None:
        ood_text = f"Distance to training data {fused.ood_distance:.2f} (limit {fused.ood_threshold:.2f})"
    extra = dict(ood_text=ood_text, probability_source=fused.source, gate_source=fused.gate_source)
    gate_reason = (f"Gate checks: {clean_gate_reason}",) if clean_gate_reason else ()

    if fused.gate is GateDecision.NOT_BREAD:
        return abstain(
            PredictionOutcome.NOT_BREAD,
            ("The abstention gate found the touch outside the recorded bread envelope (OOD / physical plausibility).",) + gate_reason,
            "ALERT · Not bread",
            **extra,
        )
    if fused.gate is GateDecision.OUT_OF_DISTRIBUTION or fused.is_ood:
        return abstain(
            PredictionOutcome.OUT_OF_DISTRIBUTION,
            ("The touch is further from the training data than the model's out-of-distribution limit.",) + gate_reason,
            "ALERT · Outside model coverage",
            **extra,
        )
    if fused.gate is GateDecision.UNCERTAIN:
        return abstain(
            PredictionOutcome.UNCERTAIN,
            ("The abstention gate withheld a prediction.",) + gate_reason,
            "WARN · Inconclusive — re-test",
            **extra,
        )

    allowed = model.classes_for_product(product) if declared and product else None
    ranked_all = _ranked(fused.probabilities)
    if not ranked_all:
        return abstain(PredictionOutcome.NO_MODEL_OUTPUT, ("The model returned no class probabilities.",), None, **extra)

    if allowed is not None:
        mass = float(sum(p for c, p in ranked_all if c in allowed))
        if mass < min_confidence:
            return abstain(
                PredictionOutcome.UNCERTAIN,
                (
                    f"The touch does not match the declared product ({humanize(product)}); "
                    "declared-product support is below the decision threshold.",
                    "No freshness estimate is made for a product the touch does not resemble.",
                ),
                "WARN · Inconclusive — re-test",
                **extra,
            )
        within = {c: p / mass for c, p in ranked_all if c in allowed}
        uncertain, top_p, gap_pp = assess_confidence(within, min_confidence=min_confidence, min_margin_pp=min_margin_pp)
        top_cls = max(within, key=lambda c: within[c])
    else:
        uncertain, top_p, gap_pp = assess_confidence(
            dict(ranked_all), min_confidence=min_confidence, min_margin_pp=min_margin_pp
        )
        top_cls = ranked_all[0][0]

    if uncertain:
        reasons: List[str] = []
        if top_p < min_confidence:
            reasons.append("Top class support is below the decision threshold.")
        if gap_pp < min_margin_pp:
            reasons.append("Separation between the two leading classes is below the required decision margin.")
        return abstain(PredictionOutcome.UNCERTAIN, reasons, "WARN · Inconclusive — re-test", **extra)

    top_product, top_condition = parse_class_label(top_cls)
    joint_p = float(dict(ranked_all).get(top_cls, top_p))
    conf = confidence_text(model.calibration, joint_p)
    acc = model.heldout_accuracy(profile.mode, n_fingers, is_derived=is_derived)
    accuracy_text = f"Held-out accuracy {100.0 * acc[0]:.1f}% ({acc[1]})" if acc else None
    if declared:
        verdict_code = model.qa_status_map.get(top_cls)
        verdict = f"{verdict_code} · {humanize(top_condition)}" if verdict_code and top_condition else verdict_code
        return RevealCard(
            outcome=PredictionOutcome.CONFIDENT,
            headline=f"Freshness estimate: {humanize(top_condition) or humanize(top_product)}",
            condition=humanize(top_condition) or None,
            confidence_text=conf,
            reasons=(),
            verdict=verdict if profile.shows_factory_verdict else None,
            accuracy_text=accuracy_text,
            **base,  # type: ignore[arg-type]
            **extra,  # type: ignore[arg-type]
        )
    base["product"] = humanize(top_product)
    return RevealCard(
        outcome=PredictionOutcome.CONFIDENT,
        headline=_class_display(top_cls),
        condition=humanize(top_condition) or None,
        confidence_text=conf,
        reasons=(),
        verdict=None,
        accuracy_text=accuracy_text,
        **base,  # type: ignore[arg-type]
        **extra,  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class TouchProgress:
    done: int
    min_touches: int
    max_touches: int

    @property
    def minimum_reached(self) -> bool:
        return self.done >= self.min_touches

    @property
    def exhausted(self) -> bool:
        return self.done >= self.max_touches


@dataclass
class CapturedTouch:
    index: int
    prompt: str
    recording: TouchRecording
    measured: MeasuredCharacteristics
    model_output: Optional[ModelOutput] = None
    analysed: bool = False


@dataclass(frozen=True)
class ShowcaseSnapshot:
    stage: ShowcaseStage
    profile: ModeProfile
    product: Optional[str]
    model: ModelIdentity
    health: HardwareHealth
    readiness: Readiness
    readiness_reasons: Tuple[str, ...]
    replay: Optional[ReplaySource | ReplaySession]
    touches: Tuple[CapturedTouch, ...]
    progress: TouchProgress
    prompt: str
    reveal: Optional[RevealCard]
    demonstration: int
    notice: str

    @property
    def is_replay(self) -> bool:
        return self.replay is not None

    @property
    def fingers(self) -> FingerConfiguration:
        return self.health.fingers


@dataclass
class _Transition:
    source: ShowcaseStage
    target: ShowcaseStage
    reason: str


class ShowcaseSession:
    def __init__(
        self,
        mode: ShowcaseMode | str,
        model: ModelIdentity,
        health: HardwareHealth,
        *,
        product: Optional[str] = None,
        replay: Optional[ReplaySource | ReplaySession] = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
    ) -> None:
        if not isinstance(model, ModelIdentity):
            raise ShowcaseModelError("the showcase requires a verified ModelIdentity (see verify_showcase_model)")
        if (health.source is DataSource.REPLAY) != (replay is not None):
            raise ShowcaseConfigError("a replay source is required exactly when the data source is REPLAY")
        self.model = model
        self.replay = replay
        self.min_confidence = float(min_confidence)
        self.min_margin_pp = float(min_margin_pp)
        self.profile = mode_profile(mode)
        self.product = self._validate_product(self.profile, product)
        self.health = health
        self.stage = ShowcaseStage.READY
        self.touches: List[CapturedTouch] = []
        self.reveal: Optional[RevealCard] = None
        self.demonstration = 1
        self.notice = ""
        self.history: List[_Transition] = []

    def _validate_product(self, profile: ModeProfile, product: Optional[str]) -> Optional[str]:
        given = str(product).strip() if product is not None and str(product).strip() else None
        if not profile.requires_product:
            if given is not None:
                raise ShowcaseConfigError(
                    f"{profile.badge} is blind: the product identity must not be provided to the model"
                )
            return None
        if given is None:
            raise ShowcaseConfigError(f"{profile.badge} requires the operator to declare the product")
        if given not in self.model.products:
            raise ShowcaseConfigError(
                f"product {given!r} is not covered by model {self.model.name} (covers {list(self.model.products)})"
            )
        if len(self.model.classes_for_product(given)) < 2:
            raise ShowcaseConfigError(f"model {self.model.name} has fewer than two condition classes for {given!r}")
        return given

    @property
    def is_replay(self) -> bool:
        return self.replay is not None

    def _go(self, target: ShowcaseStage, reason: str) -> None:
        if target not in ALLOWED_TRANSITIONS[self.stage]:
            raise InvalidTransition(f"cannot move from stage {int(self.stage)} ({self.stage.title}) to {int(target)} ({target.title})")
        self.history.append(_Transition(self.stage, target, reason))
        self.stage = target

    def _require(self, *stages: ShowcaseStage) -> None:
        if self.stage not in stages:
            names = ", ".join(f"{int(s)}" for s in stages)
            raise InvalidTransition(f"action not allowed in stage {int(self.stage)} ({self.stage.title}); needs stage {names}")

    @property
    def progress(self) -> TouchProgress:
        return TouchProgress(len(self.touches), self.profile.min_touches, self.profile.max_touches)

    @property
    def prompt(self) -> str:
        product_disp = humanize(self.product) if self.product else ""
        if self.stage is ShowcaseStage.READY:
            readiness, _ = self.health.assess()
            return "Ready — start the demonstration." if readiness is Readiness.READY else "Resolve the hardware issues listed below."
        if self.stage in (ShowcaseStage.AWAITING_CONTACT, ShowcaseStage.REQUEST_TOUCH, ShowcaseStage.LIVE_CONTACT):
            return self.profile.prompt_for_touch(len(self.touches), product_disp)
        if self.stage is ShowcaseStage.ANALYSING:
            return "Analysing the compression and release of the last touch."
        if self.stage in (ShowcaseStage.REVEAL, ShowcaseStage.MEASURED_CHARACTERISTICS):
            return "Result shown. Reset for the next sample when ready."
        return "Cleared. Ready for the next sample."

    def mode_change(self, mode: ShowcaseMode | str, *, product: Optional[str] = None) -> None:
        if self.stage not in (ShowcaseStage.READY, ShowcaseStage.AWAITING_CONTACT, ShowcaseStage.RESET) or self.touches:
            raise InvalidTransition("the mode can only change before the first touch of a demonstration")
        profile = mode_profile(mode)
        self.product = self._validate_product(profile, product)
        self.profile = profile
        self.reveal = None

    def update_health(self, health: HardwareHealth) -> None:
        if health.source is not self.health.source:
            raise ShowcaseConfigError("the data source cannot change during a session")
        self.health = health
        readiness, reasons = health.assess()
        if readiness is not Readiness.READY and self.stage is not ShowcaseStage.READY:
            self.notice = "Hardware not ready — " + "; ".join(reasons)
            self.touches = []
            self.reveal = None
            self._go(ShowcaseStage.READY, "hardware fault")

    def start(self) -> None:
        self._require(ShowcaseStage.READY)
        readiness, reasons = self.health.assess()
        if readiness is not Readiness.READY:
            raise InvalidTransition("hardware is not ready: " + "; ".join(reasons))
        self.notice = ""
        self._go(ShowcaseStage.AWAITING_CONTACT, "start")

    def contact_onset(self) -> None:
        self._require(ShowcaseStage.AWAITING_CONTACT, ShowcaseStage.REQUEST_TOUCH)
        self.notice = ""
        self._go(ShowcaseStage.LIVE_CONTACT, "contact onset")

    def reject_touch(self, reason: str = "brief brush ignored") -> None:
        self._require(ShowcaseStage.LIVE_CONTACT)
        self.notice = f"Touch not counted — {reason}."
        self._go(ShowcaseStage.REQUEST_TOUCH if self.touches else ShowcaseStage.AWAITING_CONTACT, "touch rejected")

    def contact_release(self, recording: TouchRecording, *, coords_mm: Optional[np.ndarray] = None) -> Optional[CapturedTouch]:
        self._require(ShowcaseStage.LIVE_CONTACT)
        if recording.fingers.names != self.health.fingers.names:
            raise ShowcaseConfigError(
                f"touch fingers {list(recording.fingers.names)} differ from the detected configuration "
                f"{list(self.health.fingers.names)}"
            )
        measured = measure_touch(recording, coords_mm)
        if not measured.contact_detected:
            self.reject_touch("no fingertip contact detected in the recording")
            return None
        touch = CapturedTouch(len(self.touches) + 1, self.prompt, recording, measured)
        self.touches.append(touch)
        self._go(ShowcaseStage.ANALYSING, "contact release")
        return touch

    def analyse(self, model_output: Optional[ModelOutput]) -> ShowcaseStage:
        self._require(ShowcaseStage.ANALYSING)
        last = self.touches[-1]
        last.model_output = model_output
        last.analysed = True
        progress = self.progress
        if not progress.minimum_reached:
            noun = "touch" if progress.done == 1 else "touches"
            self.notice = (
                f"Touch {progress.done} of {progress.min_touches} recorded — "
                f"squeeze again, or press 'f' to finish now with {progress.done} {noun}."
            )
            self._go(ShowcaseStage.REQUEST_TOUCH, "minimum touches not reached")
            return self.stage
        card = self._current_card()
        retryable = card.outcome in (PredictionOutcome.UNCERTAIN, PredictionOutcome.OUT_OF_DISTRIBUTION)
        if retryable and not progress.exhausted:
            self.notice = "Result inconclusive — one more informative touch requested."
            self._go(ShowcaseStage.REQUEST_TOUCH, "inconclusive, touches remain")
            return self.stage
        self._reveal(card)
        return self.stage

    def _current_card(self) -> RevealCard:
        outputs = [t.model_output for t in self.touches]
        fused = None if any(o is None for o in outputs) else fuse_model_outputs([o for o in outputs if o is not None])
        return build_reveal(
            self.profile,
            self.model,
            fused,
            n_touches=len(self.touches),
            product=self.product,
            n_fingers=self.health.fingers.count,
            is_derived=self.health.fingers.is_derived,
            min_confidence=self.min_confidence,
            min_margin_pp=self.min_margin_pp,
        )

    def _reveal(self, card: RevealCard) -> None:
        self.reveal = card
        self.notice = ""
        self._go(ShowcaseStage.REVEAL, card.outcome.value)

    def finish_early(
        self,
        reason: str = "operator ended the touch sequence",
        *,
        allow_below_minimum: bool = False,
    ) -> RevealCard:
        """Reveal with the touches recorded so far (never fabricates the missing ones).

        When ``allow_below_minimum=True`` (explicit operator finish / Mode C timeout), any
        sequence with at least one analysed touch can be evaluated honestly through the WS-A gate.
        """
        self._require(ShowcaseStage.REQUEST_TOUCH)
        if not self.touches or not all(t.analysed for t in self.touches):
            raise InvalidTransition("cannot reveal: no analysed touches recorded yet")
        if not allow_below_minimum and not self.progress.minimum_reached:
            raise InvalidTransition(
                f"cannot reveal: {self.progress.done} of at least {self.progress.min_touches} touches analysed"
            )
        card = self._current_card()
        self._reveal(card)
        self.history[-1].reason = f"{card.outcome.value} · {reason}"
        return card

    def show_measured_characteristics(self) -> None:
        self._require(ShowcaseStage.REVEAL)
        self._go(ShowcaseStage.MEASURED_CHARACTERISTICS, "show measured characteristics")

    def request_reset(self) -> None:
        if self.stage is ShowcaseStage.READY:
            raise InvalidTransition("nothing to reset in stage 1")
        self._go(ShowcaseStage.RESET, "reset requested")
        self.touches = []
        self.reveal = None
        self.notice = "Previous results cleared."

    def complete_reset(self) -> ShowcaseStage:
        self._require(ShowcaseStage.RESET)
        self.demonstration += 1
        if self.health.is_ready:
            self.notice = ""
            self._go(ShowcaseStage.AWAITING_CONTACT, "reset complete")
        else:
            self.notice = "Hardware not ready — " + "; ".join(self.health.assess()[1])
            self._go(ShowcaseStage.READY, "reset complete, hardware not ready")
        return self.stage

    def snapshot(self) -> ShowcaseSnapshot:
        readiness, reasons = self.health.assess()
        return ShowcaseSnapshot(
            stage=self.stage,
            profile=self.profile,
            product=self.product,
            model=self.model,
            health=self.health,
            readiness=readiness,
            readiness_reasons=reasons,
            replay=self.replay,
            touches=tuple(self.touches),
            progress=self.progress,
            prompt=self.prompt,
            reveal=self.reveal,
            demonstration=self.demonstration,
            notice=self.notice,
        )


Predictor = Callable[[TouchRecording], Optional[ModelOutput]]


def make_model_predictor(model: object) -> Predictor:
    """Wrap a loaded tactile model (TacNetV2 / TacNet91Hz / OnlineRecursiveAdapter) as a showcase predictor."""
    if not callable(getattr(model, "predict", None)):
        raise ShowcaseModelError("the predictor needs a loaded model with a predict(episode) method")

    def _predict(touch: TouchRecording) -> Optional[ModelOutput]:
        return predict_touch_with_model(model, touch)

    return _predict


class SegmentKind(str, enum.Enum):
    ONSET = "onset"
    RELEASE = "release"
    REJECT = "reject"


@dataclass(frozen=True)
class SegmentEvent:
    kind: SegmentKind
    t_s: float
    recording: Optional[TouchRecording] = None
    reason: str = ""
    is_hold_timeout: bool = False
    held_s: Optional[float] = None


class TouchSegmenter:
    """Turn a frame stream (live board or recorded replay) into touches with the canonical contact detector."""

    def __init__(
        self,
        fingers: FingerConfiguration,
        *,
        sample_rate_hz: Optional[float] = None,
        release_frames: int = 8,
        preroll_frames: int = 10,
        min_contact_s: float = 0.20,
        max_contact_s: float = 12.0,
        threshold_n: float = CONTACT_THRESHOLD_N,
        threshold_lsb: int = CONTACT_THRESHOLD_LSB,
    ) -> None:
        if release_frames < 1 or preroll_frames < 0:
            raise ShowcaseConfigError("release_frames must be >= 1 and preroll_frames >= 0")
        self.fingers = fingers
        self.sample_rate_hz = sample_rate_hz
        self.release_frames = int(release_frames)
        self.preroll_frames = int(preroll_frames)
        self.min_contact_s = float(min_contact_s)
        self.max_contact_s = float(max_contact_s)
        self.threshold_n = float(threshold_n)
        self.threshold_lsb = int(threshold_lsb)
        self._holding = [False] * fingers.count
        self._ring: List[SensorFrame] = []
        self._touch: Optional[List[SensorFrame]] = None
        self._quiet = 0
        self._onset_t = 0.0
        self._last_contact_t = 0.0
        self.episode_prefix = "touch"
        self._count = 0

    @property
    def in_contact(self) -> bool:
        return self._touch is not None

    @property
    def in_flight_frames(self) -> int:
        return len(self._touch) if self._touch is not None else 0

    @property
    def contact_duration_s(self) -> float:
        if self._touch is None:
            return 0.0
        return max(0.0, float(self._last_contact_t - self._onset_t))

    def reset(self) -> None:
        """Discard any in-flight partial recording and reset contact hysteresis."""
        self._end()
        self._holding = [False] * self.fingers.count

    def _contact(self, frame: SensorFrame) -> bool:
        wr = np.asarray(frame.wrench_n, dtype=float)
        tax = np.asarray(frame.taxels_lsb)
        if wr.shape[0] != self.fingers.count or tax.shape[0] != self.fingers.count:
            raise ShowcaseError("frame finger count differs from the detected configuration")
        any_on = False
        for f in range(self.fingers.count):
            on = is_fingertip_contact(
                float(wr[f, 2]),
                tax[f].tolist(),
                threshold_n=self.threshold_n,
                threshold_lsb=self.threshold_lsb,
                holding=self._holding[f],
            )
            self._holding[f] = on
            any_on = any_on or on
        return any_on

    def _recording(self, frames: Sequence[SensorFrame]) -> TouchRecording:
        self._count += 1
        metrics = None
        if all(f.contact_metrics is not None for f in frames):
            metrics = np.stack([np.asarray(f.contact_metrics, dtype=float) for f in frames])
        return TouchRecording(
            np.asarray([f.t_s for f in frames], dtype=float),
            np.stack([np.asarray(f.taxels_lsb) for f in frames]),
            np.stack([np.asarray(f.wrench_n, dtype=float) for f in frames]),
            metrics,
            self.fingers,
            self.sample_rate_hz,
            f"{self.episode_prefix}_{self._count:03d}",
        )

    def _end(self) -> None:
        self._touch = None
        self._quiet = 0
        self._ring = []

    def push(self, frame: SensorFrame) -> Optional[SegmentEvent]:
        contact = self._contact(frame)
        if self._touch is None:
            self._ring.append(frame)
            if len(self._ring) > self.preroll_frames + 1:
                self._ring = self._ring[-(self.preroll_frames + 1):]
            if contact:
                self._touch = list(self._ring)
                self._ring = []
                self._onset_t = self._last_contact_t = float(frame.t_s)
                self._quiet = 0
                return SegmentEvent(SegmentKind.ONSET, float(frame.t_s))
            return None
        self._touch.append(frame)
        if contact:
            self._quiet = 0
            self._last_contact_t = float(frame.t_s)
        else:
            self._quiet += 1
        held = self._last_contact_t - self._onset_t
        if held > self.max_contact_s:
            self._end()
            return SegmentEvent(
                SegmentKind.REJECT,
                float(frame.t_s),
                reason=f"contact held longer than {self.max_contact_s:g} s",
                is_hold_timeout=True,
                held_s=float(held),
            )
        if self._quiet >= self.release_frames:
            frames = self._touch
            self._end()
            if held < self.min_contact_s:
                return SegmentEvent(SegmentKind.REJECT, float(frame.t_s), reason=f"brief brush under {self.min_contact_s:.2f} s")
            return SegmentEvent(SegmentKind.RELEASE, float(frame.t_s), self._recording(frames))
        return None

    def flush(self) -> Optional[SegmentEvent]:
        """End of stream while in contact: the touch ends where the recording ends."""
        if self._touch is None:
            return None
        frames = self._touch
        held = self._last_contact_t - self._onset_t
        self._end()
        t_end = float(frames[-1].t_s)
        if held < self.min_contact_s:
            return SegmentEvent(SegmentKind.REJECT, t_end, reason=f"brief brush under {self.min_contact_s:.2f} s")
        return SegmentEvent(SegmentKind.RELEASE, t_end, self._recording(frames), reason="stream ended during contact")


def model_identity_from_runtime_bundle(bundle: object) -> ModelIdentity:
    """Integration hook: re-verify a showcase_runtime.VerifiedModelBundle into the UX ModelIdentity."""
    return verify_showcase_model(
        Path(getattr(bundle, "model_path")),
        meta_path=getattr(bundle, "meta_path", None),
        expected_sha256=getattr(bundle, "sha256", None),
    )


def touch_from_runtime_episode(episode: object) -> TouchRecording:
    """Integration hook: wrap a showcase_runtime.ReplayEpisode as a TouchRecording (layout from its finger_names)."""
    taxels = np.asarray(getattr(episode, "tactile_taxels"))
    fingers = FingerConfiguration.from_replay({"finger_names": list(getattr(episode, "finger_names"))}, taxels.shape)
    ts = np.asarray(getattr(episode, "timestamps_s"), dtype=float)
    rate = float((ts.size - 1) / (ts[-1] - ts[0])) if ts.size >= 2 and ts[-1] > ts[0] else None
    metrics = getattr(episode, "contact_metrics", None)
    return TouchRecording(
        ts,
        taxels,
        np.asarray(getattr(episode, "resultant_wrench"), dtype=float),
        None if metrics is None else np.asarray(metrics, dtype=float),
        fingers,
        rate,
        str(getattr(episode, "episode_id", "")),
    )
