from __future__ import annotations

from dataclasses import dataclass
import enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .features import count_drops
from .voxel_map import is_fingertip_contact

TAXELS_PER_FINGER = 85
SUPPORTED_FINGER_COUNTS = (2, 3, 4)
DEFAULT_SHOWCASE_MODEL_PATH = Path("models/bakery_tacnet_v2.npz")
KNOWN_MODEL_SCHEMAS = ("paxini_tacnet_v2", "paxini_tacnet91_v1")
RECORDING_SCHEMAS = ("paxini_visuo_tactile_v1", "paxini_visuo_tactile_v2")
DEFAULT_MIN_CONFIDENCE = 0.50
DEFAULT_MIN_MARGIN_PP = 10.0
DEFAULT_MIN_RATE_HZ = 80.0
CONTACT_THRESHOLD_N = 0.35
CONTACT_THRESHOLD_LSB = 3

KNOWN_GLOVE_PROFILES: Dict[Tuple[str, ...], str] = {
    ("Index-Tip", "Middle-Tip"): "Two-finger glove",
    ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip"): "Four-sensor glove",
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
    _S.REQUEST_TOUCH: frozenset({_S.LIVE_CONTACT, _S.RESET, _S.READY}),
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


@dataclass(frozen=True)
class FingerConfiguration:
    names: Tuple[str, ...]
    taxels_per_finger: Tuple[int, ...]
    detected_from: str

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
    def profile_name(self) -> str:
        base = tuple(re.sub(r"^B\d+-", "", n) for n in self.names)
        return KNOWN_GLOVE_PROFILES.get(base, "Custom fingertip layout")

    @property
    def uniform_taxels(self) -> Optional[int]:
        uniq = set(self.taxels_per_finger)
        return next(iter(uniq)) if len(uniq) == 1 else None

    @property
    def label(self) -> str:
        noun = "finger" if self.count == 1 else "fingers"
        tax = self.uniform_taxels
        tax_txt = f"{tax} taxels each" if tax is not None else "taxels " + "/".join(str(t) for t in self.taxels_per_finger)
        return f"{self.count} {noun} · {', '.join(self.names)} · {tax_txt}"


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

    @property
    def name(self) -> str:
        return self.path.stem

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
    )


def confidence_text(evidence: CalibrationEvidence, probability: float) -> Optional[str]:
    pct = 100.0 * float(probability)
    if evidence is CalibrationEvidence.RELIABILITY_VERIFIED:
        return f"Calibrated confidence {pct:.0f}%"
    if evidence is CalibrationEvidence.TEMPERATURE_SCALED:
        return f"Model probability {pct:.0f}% (temperature-scaled; reliability not verified)"
    return None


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

    @property
    def banner(self) -> str:
        return REPLAY_BANNERS[self.provenance]


def _provenance_from_meta(meta: Mapping[str, object]) -> Provenance:
    raw = str(meta.get("provenance", "")).strip().lower()
    if raw == "synthetic":
        return Provenance.SYNTHETIC
    if raw in ("recorded", "real", "real_recording"):
        return Provenance.RECORDED
    if not raw and str(meta.get("schema", "")) in RECORDING_SCHEMAS and meta.get("recorded_at_utc"):
        return Provenance.RECORDED
    return Provenance.UNVERIFIED


def load_replay_touch(
    npz_path: Path | str,
    meta_path: Optional[Path | str] = None,
) -> Tuple[TouchRecording, HardwareHealth, ReplaySource]:
    p = Path(npz_path)
    mp = Path(meta_path) if meta_path is not None else p.with_name(f"{p.stem}_meta.json")
    if not p.is_file():
        raise ShowcaseError(f"Replay fixture not found: {p}")
    if not mp.is_file():
        raise ShowcaseError(f"Replay fixture metadata not found: {mp}")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    with np.load(p, allow_pickle=False) as z:
        missing = [k for k in ("timestamps_s", "tactile_taxels", "resultant_wrench") if k not in z.files]
        if missing:
            raise ShowcaseError(f"Replay fixture {p} is missing arrays {missing}")
        ts = np.asarray(z["timestamps_s"], dtype=float)
        taxels = np.asarray(z["tactile_taxels"])
        wrench = np.asarray(z["resultant_wrench"], dtype=float)
        metrics = np.asarray(z["contact_metrics"], dtype=float) if "contact_metrics" in z.files else None
    fingers = FingerConfiguration.from_replay(meta, taxels.shape)
    rate = _finite_or_none(meta.get("sample_rate_hz"))
    if rate is None and ts.size >= 2 and ts[-1] > ts[0]:
        rate = float((ts.size - 1) / (ts[-1] - ts[0]))
    episode_id = str(meta.get("episode_id") or p.stem)
    touch = TouchRecording(ts, taxels, wrench, metrics, fingers, rate, episode_id)
    faults = tuple(str(f) for f in meta.get("sensor_faults", []) or [])
    health = HardwareHealth(
        source=DataSource.REPLAY,
        fingers=fingers,
        sample_rate_hz=rate,
        firmware=str(meta["firmware"]) if meta.get("firmware") else None,
        calibrated=None,
        faults=faults,
    )
    source = ReplaySource(
        path=p,
        provenance=_provenance_from_meta(meta),
        episode_id=episode_id,
        recorded_at_utc=str(meta.get("recorded_at_utc") or ""),
        declared_label=str(meta.get("object_label") or ""),
    )
    return touch, health, source


@dataclass(frozen=True)
class ModelOutput:
    probabilities: Mapping[str, float]
    is_ood: bool
    ood_distance: Optional[float] = None
    ood_threshold: Optional[float] = None
    source: str = "model"


def model_output_from_prediction(pred: object) -> ModelOutput:
    return ModelOutput(
        probabilities={str(k): float(v) for k, v in dict(getattr(pred, "probabilities")).items()},
        is_ood=bool(getattr(pred, "is_ood")),
        ood_distance=_finite_or_none(getattr(pred, "ood_distance", None)),
        ood_threshold=_finite_or_none(getattr(pred, "ood_threshold", None)),
        source=str(getattr(pred, "source", "model")),
    )


def predict_touch_with_model(model: object, touch: TouchRecording) -> ModelOutput:
    from .blind_classifier import extract_episode_tensors

    ep = extract_episode_tensors(
        touch.timestamps_s,
        touch.taxels_lsb,
        touch.wrench_n,
        touch.contact_metrics,
        list(touch.fingers.names),
    )
    return model_output_from_prediction(getattr(model, "predict")(ep))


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
    return ModelOutput(mean, is_ood, mean_dist, thr, f"mean of {len(outputs)} touches")


class PredictionOutcome(str, enum.Enum):
    CONFIDENT = "CONFIDENT"
    UNCERTAIN = "UNCERTAIN"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    NO_MODEL_OUTPUT = "NO_MODEL_OUTPUT"


@dataclass(frozen=True)
class RevealCard:
    outcome: PredictionOutcome
    mode: ShowcaseMode
    headline: str
    product: Optional[str]
    product_declared: bool
    condition: Optional[str]
    confidence_text: Optional[str]
    candidates: Tuple[Tuple[str, float], ...]
    verdict: Optional[str]
    ood_text: Optional[str]
    n_touches: int
    model_label: str
    probability_source: str = ""


def _ranked(probabilities: Mapping[str, float], allowed: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
    items = [(str(k), float(v)) for k, v in probabilities.items() if allowed is None or k in allowed]
    total = sum(v for _, v in items)
    if allowed is not None and total > 1e-12:
        items = [(k, v / total) for k, v in items]
    return sorted(items, key=lambda kv: kv[1], reverse=True)


def _class_display(class_name: str, *, with_product: bool = True) -> str:
    product, condition = parse_class_label(class_name)
    if not with_product:
        return humanize(condition) or humanize(product)
    return f"{humanize(product)} · {humanize(condition)}" if condition else humanize(product)


def build_reveal(
    profile: ModeProfile,
    model: ModelIdentity,
    fused: Optional[ModelOutput],
    *,
    n_touches: int,
    product: Optional[str] = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin_pp: float = DEFAULT_MIN_MARGIN_PP,
) -> RevealCard:
    declared = profile.requires_product
    product_disp = humanize(product) if declared else None
    base = dict(
        mode=profile.mode,
        product=product_disp,
        product_declared=declared,
        n_touches=n_touches,
        model_label=model.label,
    )
    if fused is None:
        return RevealCard(
            outcome=PredictionOutcome.NO_MODEL_OUTPUT,
            headline="NO PREDICTION — model inference not run",
            condition=None,
            confidence_text=None,
            candidates=(),
            verdict=None,
            ood_text=None,
            **base,
        )
    ood_text = None
    if fused.ood_distance is not None and fused.ood_threshold is not None:
        ood_text = f"Distance to training data {fused.ood_distance:.2f} (limit {fused.ood_threshold:.2f})"
    if fused.is_ood:
        return RevealCard(
            outcome=PredictionOutcome.OUT_OF_DISTRIBUTION,
            headline="NOT RECOGNISED — outside the model's training distribution",
            condition=None,
            confidence_text=None,
            candidates=(),
            verdict="ALERT · Outside model coverage" if profile.shows_factory_verdict else None,
            ood_text=ood_text,
            probability_source=fused.source,
            **base,
        )
    allowed = model.classes_for_product(product) if declared and product else None
    ranked = _ranked(fused.probabilities, allowed)
    if not ranked:
        return RevealCard(
            outcome=PredictionOutcome.NO_MODEL_OUTPUT,
            headline="NO PREDICTION — model returned no class probabilities",
            condition=None,
            confidence_text=None,
            candidates=(),
            verdict=None,
            ood_text=ood_text,
            probability_source=fused.source,
            **base,
        )
    top_cls, top_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    gap_pp = 100.0 * (top_p - second_p)
    with_product = not declared
    if top_p < min_confidence or gap_pp < min_margin_pp:
        cands = tuple((_class_display(c, with_product=with_product), p) for c, p in ranked[:2])
        return RevealCard(
            outcome=PredictionOutcome.UNCERTAIN,
            headline="UNCERTAIN — no prediction made",
            condition=None,
            confidence_text=None,
            candidates=cands,
            verdict="WARN · Inconclusive — re-test" if profile.shows_factory_verdict else None,
            ood_text=ood_text,
            probability_source=fused.source,
            **base,
        )
    top_product, top_condition = parse_class_label(top_cls)
    conf = confidence_text(model.calibration, top_p)
    if declared:
        headline = f"Freshness estimate: {humanize(top_condition) or humanize(top_product)}"
        verdict_code = model.qa_status_map.get(top_cls)
        verdict = f"{verdict_code} · {humanize(top_condition)}" if verdict_code and top_condition else verdict_code
        return RevealCard(
            outcome=PredictionOutcome.CONFIDENT,
            headline=headline,
            condition=humanize(top_condition) or None,
            confidence_text=conf,
            candidates=(),
            verdict=verdict if profile.shows_factory_verdict else None,
            ood_text=ood_text,
            probability_source=fused.source,
            **base,
        )
    base["product"] = humanize(top_product)
    return RevealCard(
        outcome=PredictionOutcome.CONFIDENT,
        headline=_class_display(top_cls),
        condition=humanize(top_condition) or None,
        confidence_text=conf,
        candidates=(),
        verdict=None,
        ood_text=ood_text,
        probability_source=fused.source,
        **base,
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
    replay: Optional[ReplaySource]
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
        replay: Optional[ReplaySource] = None,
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
            self.notice = f"Touch {progress.done} of at least {progress.min_touches} recorded."
            self._go(ShowcaseStage.REQUEST_TOUCH, "minimum touches not reached")
            return self.stage
        outputs = [t.model_output for t in self.touches]
        fused = None if any(o is None for o in outputs) else fuse_model_outputs([o for o in outputs if o is not None])
        card = build_reveal(
            self.profile,
            self.model,
            fused,
            n_touches=progress.done,
            product=self.product,
            min_confidence=self.min_confidence,
            min_margin_pp=self.min_margin_pp,
        )
        retryable = card.outcome in (PredictionOutcome.UNCERTAIN, PredictionOutcome.OUT_OF_DISTRIBUTION)
        if retryable and not progress.exhausted:
            self.notice = "Result inconclusive — one more informative touch requested."
            self._go(ShowcaseStage.REQUEST_TOUCH, "inconclusive, touches remain")
            return self.stage
        self.reveal = card
        self.notice = ""
        self._go(ShowcaseStage.REVEAL, card.outcome.value)
        return self.stage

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
