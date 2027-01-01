"""100% Rerun Paper-Bag Blindfolded Tactile Challenge & Dataset Collection Runner.

Drives real Paxini GEN4 High-Speed fingertips (2 or 4 fingers x 85 distributed 3-axis
taxels @ ~91 Hz) with zero vision required, featuring:
  - ``run_collect_bag``: guided 91 Hz GOLD dataset collector with Bag-Entry Guard
  - ``run_paper_bag_challenge``: 6-panel Rerun Blindfold Challenge UI, macOS SpeechAnnouncer,
    camera occlusion detector (`CAMERA BLIND — 0% VISION INPUT (PURE TOUCH)`), 1-key live
    feedback (`Enter`/`y` confirm GOLD, `1`-`9` correct weight=2.0, `n` 3-touch live
    enrollment, `u` undo, `q` quit), and optional cross-modal SILVER vision-teacher updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .blind_classifier import (
    DEFAULT_QA_STATUS_MAP,
    ActiveExplorationSession,
    BlindPrediction,
    EpisodeTensors,
    EvaluationSessionTracker,
    ExplorationStatus,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    evaluate_bag_entry_guard,
    extract_episode_tensors,
    fuse_vision_tactile_prediction,
    get_exploration_plan,
)
from .dataset_recorder import VisuoTactileDatasetRecorder
from .demo_models import (
    ComparisonTracker,
    bread_envelopes_for,
    fuse_trial_predictions,
    load_model_spec,
    verdict_of,
)
from .rerun_ui import (
    _connect_or_spawn_rerun,
    _import_rerun,
    compute_contact_metrics,
    compute_dome_normals,
    format_model_comparison_markdown,
    log_finger_frame,
    log_model_comparison,
    model_comparison_views,
    resolve_surface_coords,
)
from .tactile_mapper import _BoardWorker, _open_boards
from .vision_vlm import (
    DEFAULT_GEMINI_MODEL,
    BreadVisionDetection,
    WebcamVisionWorker,
    build_aruco_finger_map,
    load_gemini_api_key,
    load_gemini_model,
)
from .voxel_map import AutoTareTracker, is_fingertip_contact

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

DEFAULT_MODEL_PATH = Path("models/bakery_tacnet_v2.npz")
DEFAULT_ONLINE_STATE_PATH = Path("models/bakery_tacnet_v2_online_state.npz")
DEFAULT_COLLECT_OUT_DIR = Path("data/datasets/paper_bag_v1")
DEFAULT_LIVE_DATASET_DIR = Path("data/datasets/paper_bag_live")
DEFAULT_CHALLENGE_LOG_DIR = Path("data/sessions")


@dataclass(frozen=True)
class BreadPlausibilityEnvelope:
    """Per-class tactile plausibility envelope calibrated from recorded Gen-5 bread training shifts.

    Regenerated deterministically by ``scripts/calibrate_bread_envelopes.py`` strictly from
    deduplicated ``2026-12-28`` and ``2026-12-29`` GOLD bread shifts (2F+4F pooled, zero held-out
    or negative data) against frozen ``models/bakery_tacnet_v2.npz``:
      - ``max_ood_distance``          : ``round(min(global_ood_threshold, p95(predicted_class_ood_distance) * 1.35), 2)``
      - ``min_force_norm_compliance`` : ``round(p02(compliance_mm2_per_n * sqrt(max(peak_fz_n, 0.1))), 2)``
      - ``max_peak_fz_n``             : ``round(p99(peak_fz_n), 2)``
      - ``min_peak_area_mm2``         : ``20.0`` (physical ~10-taxel floor against tiny-area pokes)
    """

    max_ood_distance: float
    min_force_norm_compliance: float
    max_peak_fz_n: float
    min_peak_area_mm2: float = 20.0


# Exact output of `scripts/calibrate_bread_envelopes.py` on HF dataset
# YiChuLau/paxini-paper-bag-tactile-91hz rev f5e872b4 (dates: 2026-12-28, 2026-12-29;
# 1,039 unique GOLD episodes / 1,944 pooled 2F+4F views; frozen models/bakery_tacnet_v2.npz).
DEFAULT_GEN5_BREAD_ENVELOPES: Dict[str, BreadPlausibilityEnvelope] = {
    "croissant|verified_fresh": BreadPlausibilityEnvelope(
        max_ood_distance=9.25,
        min_force_norm_compliance=16.38,
        max_peak_fz_n=12.20,
        min_peak_area_mm2=20.0,
    ),
    "croissant|verified_stale": BreadPlausibilityEnvelope(
        max_ood_distance=9.35,
        min_force_norm_compliance=18.63,
        max_peak_fz_n=8.76,
        min_peak_area_mm2=20.0,
    ),
    "soft_bun|verified_fresh": BreadPlausibilityEnvelope(
        max_ood_distance=18.88,
        min_force_norm_compliance=18.51,
        max_peak_fz_n=7.08,
        min_peak_area_mm2=20.0,
    ),
    "soft_bun|verified_stale": BreadPlausibilityEnvelope(
        max_ood_distance=11.95,
        min_force_norm_compliance=16.34,
        max_peak_fz_n=9.72,
        min_peak_area_mm2=20.0,
    ),
    "white_sandwich_bread|verified_fresh": BreadPlausibilityEnvelope(
        max_ood_distance=10.63,
        min_force_norm_compliance=20.39,
        max_peak_fz_n=5.71,
        min_peak_area_mm2=20.0,
    ),
    "white_sandwich_bread|verified_stale": BreadPlausibilityEnvelope(
        max_ood_distance=9.42,
        min_force_norm_compliance=15.22,
        max_peak_fz_n=11.08,
        min_peak_area_mm2=20.0,
    ),
}


@dataclass(frozen=True)
class BreadAbstentionResult:
    """Result of open-set NOT_BREAD / UNCERTAIN abstention gating for a live touch."""

    verdict: str  # "BREAD" | "NOT_BREAD" | "UNCERTAIN"
    is_not_bread: bool
    is_uncertain: bool
    runner_up: str
    gap_pp: float
    effective_ood_threshold: float
    reasons: Tuple[str, ...]


def assess_prediction_confidence(
    pred: BlindPrediction,
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> Tuple[bool, str, float]:
    """Evaluate whether a live prediction is ambiguous (low confidence or narrow top-2 margin).

    Returns ``(is_uncertain, runner_up_class, gap_pp)``. OOD detections are handled by
    ``pred.is_ood`` directly and return ``is_uncertain=False``.
    """
    ranked = sorted(pred.probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_prob = float(ranked[0][1]) if ranked else float(pred.confidence)
    runner_up = str(ranked[1][0]) if len(ranked) >= 2 else ""
    second_prob = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    gap_pp = max(0.0, (top_prob - second_prob) * 100.0)
    if pred.is_ood:
        return False, runner_up, gap_pp
    is_uncertain = (pred.confidence < float(min_confidence)) or (gap_pp < float(min_margin_pp))
    return is_uncertain, runner_up, gap_pp


def format_public_abstention_reasons(reasons: Sequence[str]) -> Tuple[str, ...]:
    """Strip parenthesized per-class thresholds/values so user-visible abstention outputs
    cannot fingerprint the hidden predicted class via class-specific envelope limits.
    """
    out: List[str] = []
    for item in reasons:
        tag = str(item or "").split("(", 1)[0].strip()
        if tag and tag not in out:
            out.append(tag)
    return tuple(out)


def evaluate_bread_abstention(
    pred: BlindPrediction,
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
    peak_area_mm2: Optional[float] = None,
    envelopes: Optional[Dict[str, BreadPlausibilityEnvelope]] = DEFAULT_GEN5_BREAD_ENVELOPES,
) -> BreadAbstentionResult:
    """Apply per-class Mahalanobis OOD + physical plausibility gating (NOT_BREAD / UNCERTAIN).

    Closes the closed-set softmax gap where hard/rigid non-bread surfaces (table, laptop, mouse pad,
    water bottle) otherwise map into stale bread classes under the wide global 21.33 OOD threshold.
    """
    ranked = sorted(pred.probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_prob = float(ranked[0][1]) if ranked else float(pred.confidence)
    runner_up = str(ranked[1][0]) if len(ranked) >= 2 else ""
    second_prob = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    gap_pp = max(0.0, (top_prob - second_prob) * 100.0)

    env = envelopes.get(pred.predicted_class) if envelopes else None
    eff_ood_thr = (
        min(float(pred.ood_threshold), float(env.max_ood_distance))
        if env is not None
        else float(pred.ood_threshold)
    )

    s = pred.summary or {}
    # Use predicted-class centroid Mahalanobis distance consistently with the predicted-class threshold
    # (falls back to nearest-centroid pred.ood_distance when called on synthetic/legacy predictions).
    class_ood_dist = float(s.get("predicted_class_ood_distance", pred.ood_distance))

    reasons: List[str] = []
    if pred.is_ood:
        reasons.append(f"global_ood({pred.ood_distance:.2f}>{pred.ood_threshold:.2f})")
    elif env is not None and class_ood_dist > eff_ood_thr:
        reasons.append(f"class_ood({class_ood_dist:.2f}>{eff_ood_thr:.2f})")

    if env is not None:
        if "compliance_mm2_per_n" in s and "peak_fz_n" in s:
            comp = float(s["compliance_mm2_per_n"])
            pk_fz_for_comp = float(s["peak_fz_n"])
            fn_comp = comp * math.sqrt(max(pk_fz_for_comp, 0.1))
            if fn_comp < env.min_force_norm_compliance:
                reasons.append(
                    f"rigid_compliance(fn={fn_comp:.2f}<{env.min_force_norm_compliance:.2f}, "
                    f"comp={comp:.2f}mm2/N@{pk_fz_for_comp:.1f}N)"
                )
        if "peak_fz_n" in s:
            pk_fz = float(s["peak_fz_n"])
            if pk_fz > env.max_peak_fz_n:
                reasons.append(f"excessive_force({pk_fz:.2f}>{env.max_peak_fz_n:.2f}N)")
        if peak_area_mm2 is not None and float(peak_area_mm2) > 0.0 and float(peak_area_mm2) < env.min_peak_area_mm2:
            reasons.append(f"small_contact_area({float(peak_area_mm2):.1f}<{env.min_peak_area_mm2:.1f}mm2)")

    if reasons:
        return BreadAbstentionResult(
            verdict="NOT_BREAD",
            is_not_bread=True,
            is_uncertain=False,
            runner_up=runner_up,
            gap_pp=gap_pp,
            effective_ood_threshold=eff_ood_thr,
            reasons=tuple(reasons),
        )

    is_uncertain = (pred.confidence < float(min_confidence)) or (gap_pp < float(min_margin_pp))
    if is_uncertain:
        unc_reasons: List[str] = []
        if pred.confidence < float(min_confidence):
            unc_reasons.append("low_confidence")
        if gap_pp < float(min_margin_pp):
            unc_reasons.append("narrow_margin")
        return BreadAbstentionResult(
            verdict="UNCERTAIN",
            is_not_bread=False,
            is_uncertain=True,
            runner_up=runner_up,
            gap_pp=gap_pp,
            effective_ood_threshold=eff_ood_thr,
            reasons=tuple(unc_reasons),
        )

    return BreadAbstentionResult(
        verdict="BREAD",
        is_not_bread=False,
        is_uncertain=False,
        runner_up=runner_up,
        gap_pp=gap_pp,
        effective_ood_threshold=eff_ood_thr,
        reasons=(),
    )


class MultiTouchVoter:
    """Optional N-squeeze soft-probability consensus voter (`--votes 3`)."""

    def __init__(self, required_votes: int = 1):
        self.required_votes = max(1, int(required_votes))
        self._buffer: List[BlindPrediction] = []

    def reset(self) -> None:
        self._buffer.clear()

    @property
    def count(self) -> int:
        return len(self._buffer)

    def push(
        self,
        pred: BlindPrediction,
        *,
        display_names: Dict[str, str],
        qa_status_map: Dict[str, str],
    ) -> Tuple[Optional[BlindPrediction], int, int]:
        """Add one squeeze prediction; returns ``(consensus_pred_or_None, done, required)``."""
        if self.required_votes <= 1:
            return pred, 1, 1

        self._buffer.append(pred)
        if len(self._buffer) < self.required_votes:
            return None, len(self._buffer), self.required_votes

        buf = list(self._buffer)
        self._buffer.clear()

        cls_keys = list(buf[-1].probabilities.keys())
        avg_probs = {
            c: float(np.mean([float(p.probabilities.get(c, 0.0)) for p in buf]))
            for c in cls_keys
        }
        p_sum = sum(avg_probs.values())
        if p_sum > 1e-9:
            avg_probs = {c: v / p_sum for c, v in avg_probs.items()}

        best_cls = max(avg_probs, key=lambda c: avg_probs[c])
        best_conf = float(avg_probs[best_cls])
        mean_ood = float(np.mean([float(p.ood_distance) for p in buf]))
        ood_thr = float(buf[-1].ood_threshold)
        is_ood = all(p.is_ood for p in buf) or (mean_ood > ood_thr)
        qa = "UNKNOWN" if is_ood else qa_status_map.get(best_cls, buf[-1].qa_status)
        disp = display_names.get(best_cls, best_cls)

        merged_summary: Dict[str, float] = {}
        for k in buf[-1].summary:
            vals = [float(p.summary.get(k, 0.0)) for p in buf]
            merged_summary[k] = float(np.mean(vals))

        spoken = (
            f"Not bread after {self.required_votes} touches. Contact outside the bread tactile envelope."
            if is_ood
            else f"{disp}! {best_conf * 100:.0f} percent sure across {self.required_votes} squeezes."
        )
        merged = BlindPrediction(
            predicted_class=best_cls,
            display_name=disp,
            confidence=best_conf,
            probabilities=avg_probs,
            qa_status=qa,
            ood_distance=mean_ood,
            ood_threshold=ood_thr,
            is_ood=is_ood,
            embedding=np.mean([p.embedding for p in buf], axis=0).astype(np.float32),
            summary=merged_summary,
            spoken_text=spoken,
            source=f"{buf[-1].source}+vote{self.required_votes}",
        )
        return merged, self.required_votes, self.required_votes


def _append_challenge_telemetry_jsonl(
    log_path: Path,
    *,
    session_s: float,
    pred: BlindPrediction,
    is_uncertain: bool,
    runner_up: str,
    gap_pp: float,
    finger_names: Sequence[str],
    ep_wrench: Sequence[Sequence[Tuple[float, float, float]]],
    ep_metrics: Sequence[Sequence[Tuple[float, float, float]]],
    sensor_faults: Sequence[str],
    vote_count: int = 1,
    is_not_bread: bool = False,
    abstention_reasons: Sequence[str] = (),
    class_ood_threshold: Optional[float] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Append one structured JSONL telemetry record per squeeze for offline/field audit."""
    per_finger_peak_fz: Dict[str, float] = {}
    per_finger_max_area: Dict[str, float] = {}
    if ep_wrench and ep_metrics:
        wr = np.asarray(ep_wrench, dtype=np.float64)
        met = np.asarray(ep_metrics, dtype=np.float64)
        for fi, fname in enumerate(finger_names):
            if fi < wr.shape[1]:
                per_finger_peak_fz[fname] = round(float(np.max(np.clip(wr[:, fi, 2], 0.0, None))), 3)
            if fi < met.shape[1]:
                per_finger_max_area[fname] = round(float(np.max(np.clip(met[:, fi, 0], 0.0, None))), 2)

    decision = (
        "not_bread"
        if is_not_bread
        else ("unknown" if pred.is_ood else ("uncertain" if is_uncertain else pred.predicted_class))
    )
    qa_status = "NOT_BREAD" if is_not_bread else ("UNCERTAIN" if is_uncertain else pred.qa_status)
    eff_thr = float(class_ood_threshold) if class_ood_threshold is not None else float(pred.ood_threshold)
    row: Dict[str, object] = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "session_s": round(float(session_s), 3),
        "decision": decision,
        "top_candidate": pred.predicted_class,
        "confidence_pct": round(float(pred.confidence) * 100.0, 2),
        "runner_up": runner_up,
        "gap_pp": round(float(gap_pp), 2),
        "is_not_bread": bool(is_not_bread),
        "is_uncertain": bool(is_uncertain),
        "is_ood": bool(pred.is_ood),
        "ood_distance": round(float(pred.ood_distance), 3),
        "class_ood_distance": round(
            float(pred.summary.get("predicted_class_ood_distance", pred.ood_distance)), 3
        ),
        "ood_threshold": round(float(pred.ood_threshold), 3),
        "class_ood_threshold": round(eff_thr, 3),
        "abstention_reasons": list(abstention_reasons),
        "qa_status": qa_status,
        "source": pred.source,
        "votes": int(vote_count),
        "sensor_faults": list(sensor_faults),
        "per_finger_peak_fz_n": per_finger_peak_fz,
        "per_finger_max_area_mm2": per_finger_max_area,
        "probabilities_pct": {k: round(float(v) * 100.0, 2) for k, v in pred.probabilities.items()},
        "physics_summary": {k: round(float(v), 4) for k, v in pred.summary.items()},
    }
    if extra:
        row.update(extra)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row
DEFAULT_FINGER_SPECS: List[Tuple[str, str]] = [
    ("Ring-Tip", "ring_tip"),
    ("Little-Tip", "little_tip"),
]

BLIND_BANNER_TEXT = "CAMERA BLIND — 0% VISION INPUT (PURE TOUCH)"


# ---------------------------------------------------------------------------
# 1. Non-Blocking macOS Speech & Chime Announcer
# ---------------------------------------------------------------------------


class SpeechAnnouncer:
    """Non-blocking macOS ``afplay`` chimes + ``say`` TTS announcer (graceful no-op when disabled)."""

    _SOUNDS: Dict[str, str] = {
        "press": "/System/Library/Sounds/Tink.aiff",
        "accept": "/System/Library/Sounds/Glass.aiff",
        "pass": "/System/Library/Sounds/Glass.aiff",
        "confirm": "/System/Library/Sounds/Pop.aiff",
        "correct": "/System/Library/Sounds/Purr.aiff",
        "enroll": "/System/Library/Sounds/Hero.aiff",
        "undo": "/System/Library/Sounds/Funk.aiff",
        "reject": "/System/Library/Sounds/Basso.aiff",
        "warn": "/System/Library/Sounds/Sosumi.aiff",
    }

    def __init__(
        self,
        enabled: bool = False,
        *,
        voice: str = "Samantha",
        rate_wpm: int = 190,
        min_chime_gap_s: float = 0.25,
    ):
        self.voice = str(voice)
        self.rate_wpm = int(rate_wpm)
        self.min_chime_gap_s = float(min_chime_gap_s)
        self._has_afplay = shutil.which("afplay") is not None
        self._has_say = shutil.which("say") is not None
        self.enabled = bool(enabled)
        self.chimes_available = self.enabled and self._has_afplay
        self.speech_available = self.enabled and self._has_say
        self._last_chime_t = 0.0
        self._speech_proc: Optional[subprocess.Popen] = None

    def chime(self, cue: str) -> bool:
        """Play a short macOS system chime without blocking the 91 Hz sensor loop."""
        if not self.chimes_available:
            return False
        now = time.monotonic()
        if (now - self._last_chime_t) < self.min_chime_gap_s:
            return False
        snd = self._SOUNDS.get(cue, self._SOUNDS["accept"])
        if not Path(snd).exists():
            return False
        self._last_chime_t = now
        try:
            subprocess.Popen(
                ["afplay", snd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception:
            return False

    def stop_speech(self) -> None:
        """Terminate any overlapping in-flight macOS ``say`` process cleanly."""
        proc = self._speech_proc
        self._speech_proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

    def speak(self, text: str) -> bool:
        """Speak ``text`` via macOS ``say`` non-blockingly, cancelling any prior speech."""
        if not self.speech_available:
            return False
        clean = str(text or "").strip()
        if not clean:
            return False
        self.stop_speech()
        try:
            self._speech_proc = subprocess.Popen(
                ["say", "-v", self.voice, "-r", str(self.rate_wpm), clean],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception:
            self._speech_proc = None
            return False

    def close(self) -> None:
        self.stop_speech()


# ---------------------------------------------------------------------------
# 2. Camera Occlusion / Blindfold Detector & Banner Annotator
# ---------------------------------------------------------------------------


def detect_camera_occluded(frame_bgr: Optional[np.ndarray]) -> Tuple[bool, float, float]:
    """Detect whether tape / a blindfold covers the webcam lens.

    Returns:
        ``(is_blind, mean_luma, std_luma)`` — ``is_blind`` is True when
        ``mean_luma < 18.0`` or ``std_luma < 12.0``.
    """
    if frame_bgr is None:
        return True, 0.0, 0.0
    arr = np.asarray(frame_bgr)
    if arr.size == 0:
        return True, 0.0, 0.0

    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Rec.601 luma on BGR frame
        luma = (
            0.114 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.299 * arr[:, :, 2].astype(np.float32)
        )
    else:
        luma = arr.astype(np.float32)

    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))
    if not (math.isfinite(mean_luma) and math.isfinite(std_luma)):
        return True, 0.0, 0.0
    is_blind = (mean_luma < 18.0) or (std_luma < 12.0)
    return is_blind, mean_luma, std_luma


def _make_blind_canvas(width: int = 640, height: int = 360, subtitle: str = "NO CAMERA — PURE TOUCH") -> np.ndarray:
    """Create a dark BGR canvas for Rerun when no webcam is attached."""
    canvas = np.full((height, width, 3), (20, 18, 24), dtype=np.uint8)
    return annotate_camera_frame(canvas, is_blind=True, force_blind=True, subtitle=subtitle)


def annotate_camera_frame(
    frame_bgr: np.ndarray,
    *,
    is_blind: bool,
    force_blind: bool = False,
    mean_luma: Optional[float] = None,
    std_luma: Optional[float] = None,
    vision_det: Optional[BreadVisionDetection] = None,
    subtitle: Optional[str] = None,
) -> np.ndarray:
    """Overlay a bold red blindfold banner (or green vision-teacher status strip) onto a BGR frame."""
    out = np.asarray(frame_bgr, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    h, w = out.shape[:2]
    blind_active = bool(is_blind or force_blind)
    bar_h = max(36, min(72, int(round(h * 0.14))))

    if blind_active:
        # Bold crimson red banner across top (BGR: 36, 36, 215)
        out[:bar_h, :, :] = (36, 36, 215)
        if h > bar_h + 4:
            out[bar_h : bar_h + 3, :, :] = (80, 90, 255)
        if cv2 is not None:
            scale = max(0.45, min(1.05, w / 920.0))
            thickness = max(1, int(round(scale * 2.2)))
            banner_ascii = "CAMERA BLIND - 0% VISION INPUT (PURE TOUCH)"
            cv2.putText(
                out,
                banner_ascii,
                (14, int(bar_h * 0.68)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
            detail = subtitle
            if detail is None and mean_luma is not None and std_luma is not None:
                tag = "--blind" if force_blind else "LENS COVERED"
                detail = f"{tag} | luma={mean_luma:.1f} std={std_luma:.1f} | 91 Hz GEN4 Tactile Only"
            if detail and h > bar_h + 36:
                cv2.putText(
                    out,
                    detail,
                    (14, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.42, scale * 0.72),
                    (180, 200, 255),
                    1,
                    cv2.LINE_AA,
                )
    else:
        # Vision teacher active banner (dark emerald bar)
        out[:bar_h, :, :] = (42, 92, 36)
        if cv2 is not None:
            scale = max(0.45, min(0.90, w / 1000.0))
            if vision_det is not None and vision_det.has_bread:
                txt = f"VISION TEACHER ({vision_det.source}): {vision_det.bread_type} ({vision_det.confidence * 100:.0f}%)"
            else:
                txt = "CAMERA LIVE - SILVER CROSS-MODAL TEACHER READY"
            cv2.putText(
                out,
                txt,
                (14, int(bar_h * 0.68)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (240, 255, 240),
                max(1, int(round(scale * 2.0))),
                cv2.LINE_AA,
            )
    return out


# ---------------------------------------------------------------------------
# 3. Cross-Modal VLM-to-Class Matching for SILVER Auto-Verification
# ---------------------------------------------------------------------------


def _slug_tokens(s: str) -> set[str]:
    clean = "".join(ch.lower() if ch.isalnum() else " " for ch in str(s or ""))
    return {tok for tok in clean.split() if len(tok) >= 2}


def match_vision_to_class(
    vision_det: Optional[BreadVisionDetection],
    class_names: Sequence[str],
    display_names: Dict[str, str],
) -> Optional[str]:
    """Map a live Gemini VLM detection onto one of the active tactile class slugs."""
    if vision_det is None or not vision_det.has_bread:
        return None
    bt_raw = f"{vision_det.bread_type} {vision_det.visual_quality}".lower()
    bt_tokens = _slug_tokens(vision_det.bread_type)
    if not bt_tokens:
        return None

    # Direct synonym rules for default bread & binary soft-bread classes
    synonym_map: Dict[str, Tuple[str, ...]] = {
        "flaky_croissant": ("croissant", "pastry", "flaky", "danish"),
        "raw_dough": ("dough", "unbaked", "raw"),
        "fresh_soft_bun": ("bun", "roll", "brioche", "soft", "milk", "white"),
        "fresh_soft_bread": ("bun", "roll", "brioche", "soft", "bread", "milk", "white", "loaf", "flatbread", "toast"),
        "fake_foam": ("foam", "sponge", "decoy", "plastic", "synthetic"),
        "non_bread": ("foam", "sponge", "decoy", "plastic", "bottle", "mouse", "bowl", "hand", "none"),
    }
    for cls in class_names:
        syns = synonym_map.get(cls, ())
        if any(tok in bt_tokens for tok in syns):
            return cls

    # Stale baguette requires explicit stale/hard/dry cue or visual_ok=False (camera cannot see staleness alone)
    if "stale_baguette" in class_names:
        if "baguette" in bt_tokens and (
            any(k in bt_raw for k in ("stale", "hard", "dry", "old")) or not vision_det.visual_ok
        ):
            return "stale_baguette"

    # Generic token overlap for custom / newly enrolled classes
    best_cls: Optional[str] = None
    best_overlap = 0
    for cls in class_names:
        cand_tokens = _slug_tokens(cls) | _slug_tokens(display_names.get(cls, ""))
        overlap = len(bt_tokens & cand_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_cls = cls
    return best_cls if best_overlap >= 1 else None


# ---------------------------------------------------------------------------
# 4. Non-Blocking Terminal Key Reader (TTY-Safe)
# ---------------------------------------------------------------------------


class _TerminalKeyReader:
    """Non-blocking single-key terminal listener (POSIX ``termios`` or Windows ``msvcrt``)."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs = None
        self._win_console = False
        self.active = False

    def __enter__(self) -> "_TerminalKeyReader":
        if sys.platform == "win32":
            try:
                if sys.stdin is not None and sys.stdin.isatty():
                    import msvcrt  # noqa: F401

                    self._win_console = True
                    self.active = True
            except Exception:
                self._win_console = False
                self.active = False
            return self
        if termios is None or tty is None:
            return self
        try:
            if sys.stdin is not None and sys.stdin.isatty():
                fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                self._fd = fd
                self.active = True
        except Exception:
            self._fd = None
            self._old_attrs = None
            self.active = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore()

    def restore(self) -> None:
        if self._fd is not None and self._old_attrs is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None
        self._win_console = False
        self.active = False

    def poll_key(self) -> Optional[str]:
        if not self.active:
            return None
        if self._win_console:
            try:
                import msvcrt

                if not msvcrt.kbhit():
                    return None
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    # Consume extended key scan code cleanly.
                    if msvcrt.kbhit():
                        msvcrt.getwch()
                    return None
                return ch if ch else None
            except Exception:
                return None
        if self._fd is None:
            return None
        try:
            rlist, _, _ = select.select([self._fd], [], [], 0.0)
            if not rlist:
                return None
            ch = os.read(self._fd, 1).decode("utf-8", errors="ignore")
            return ch if ch else None
        except Exception:
            return None

    def read_line_blocking(self, prompt: str) -> str:
        """Temporarily restore canonical line mode so the operator can type a new class name cleanly."""
        if not self.active:
            return ""
        if self._win_console:
            try:
                return input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                return ""
        if self._fd is None or self._old_attrs is None or termios is None:
            return ""
        try:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            try:
                return input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                return ""
        finally:
            if tty is not None and self._fd is not None:
                try:
                    tty.setcbreak(self._fd)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 5. 100% Rerun Blueprints (Challenge 6-Panel + Collector)
# ---------------------------------------------------------------------------


def build_challenge_blueprint(
    finger_specs: Optional[Sequence[Tuple[str, str]]] = None,
    comparison_labels: Optional[Tuple[str, str]] = None,
):
    """Build the dedicated 6-panel 100% Rerun Blueprint for the Paper-Bag Blindfold Challenge.

    Panels:
      1. Camera Feed (with bold red ``CAMERA BLIND — 0% VISION INPUT (PURE TOUCH)`` overlay)
      2. 2- or 4-Finger 3D Tactile Domes + 3D Shear Vectors
      3. Big Reveal Card (prediction, confidence %, physics evidence, QA verdict, 1-key controls)
      4. Live Class Probabilities (`BarChartView`) + OOD Mahalanobis Distance
      5. 91 Hz Micro-Fracture & Shear Strip (`Fz`, `Fxy`, crackle spikes)
      6. Recursive Learning Telemetry Card + Model Evolution Curve (`accuracy_history`)
    """
    _, rrb = _import_rerun()
    specs = list(finger_specs) if finger_specs else list(DEFAULT_FINGER_SPECS)

    # Left column: Panel 1 (Camera Feed) + Panel 3 (Big Reveal Card)
    left_col = rrb.Vertical(
        rrb.Spatial2DView(
            origin="challenge/camera",
            name="1 · Camera Feed (Blindfold Status)",
        ),
        rrb.TextDocumentView(
            origin="challenge/reveal",
            name="3 · Blindfold Reveal & Physics Evidence",
        ),
        row_shares=[0.44, 0.56],
    )

    # Center column: Panel 2 (3D Tactile Domes + Shear Vectors) + Panel 4 (Class Probs + OOD)
    dome_views = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"sensor/{slug}/surface",
                name=f"F{idx + 1} · {name} (85 Taxels)",
                background=(18, 20, 24),
                line_grid=rrb.LineGrid3D(visible=False),
            )
            for idx, (name, slug) in enumerate(specs)
        ]
    )
    probs_and_ood = rrb.Vertical(
        rrb.BarChartView(
            origin="challenge/probabilities",
            name="4 · Live Class Probabilities (%)",
        ),
        rrb.TimeSeriesView(
            origin="challenge/ood",
            name="OOD Mahalanobis Distance vs Threshold",
        ),
        row_shares=[0.65, 0.35],
    )
    center_col = rrb.Vertical(
        dome_views,
        probs_and_ood,
        row_shares=[0.54, 0.46],
    )

    # Right column: Panel 5 (91 Hz Crackle & Shear Strip) + Panel 6 (Telemetry + Evolution Curve)
    right_col = rrb.Vertical(
        rrb.TimeSeriesView(
            origin="challenge/signals",
            name="5 · 91 Hz Force, Shear & Crackle Strip",
        ),
        rrb.TextDocumentView(
            origin="challenge/telemetry",
            name="6 · Recursive Learning Telemetry",
        ),
        rrb.TimeSeriesView(
            origin="challenge/evolution",
            name="Model Evolution Curve (Gen Accuracy %)",
        ),
        row_shares=[0.38, 0.34, 0.28],
    )
    if comparison_labels is not None:
        right_col = rrb.Vertical(
            rrb.TimeSeriesView(
                origin="challenge/signals",
                name="5 · 91 Hz Force, Shear & Crackle Strip",
            ),
            model_comparison_views(rrb, *comparison_labels),
            row_shares=[0.35, 0.65],
        )

    return rrb.Blueprint(
        rrb.Horizontal(left_col, center_col, right_col, column_shares=[0.28, 0.44, 0.28]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def build_collect_blueprint(
    finger_specs: Optional[Sequence[Tuple[str, str]]] = None,
    *,
    has_camera: bool = False,
):
    """Build a 100% Rerun Blueprint for ``paxini-grip collect-bag``."""
    _, rrb = _import_rerun()
    specs = list(finger_specs) if finger_specs else list(DEFAULT_FINGER_SPECS)

    if has_camera:
        left_panel = rrb.Vertical(
            rrb.Spatial2DView(origin="collect/camera", name="Camera Feed (RGB Keyframes)"),
            rrb.TextDocumentView(origin="collect/progress", name="Bag Collection Progress (GOLD)"),
            row_shares=[0.48, 0.52],
        )
    else:
        left_panel = rrb.TextDocumentView(origin="collect/progress", name="Bag Collection Progress (GOLD)")

    domes = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"sensor/{slug}/surface",
                name=f"F{idx + 1} · {name} (85 Taxels)",
                background=(18, 20, 24),
                line_grid=rrb.LineGrid3D(visible=False),
            )
            for idx, (name, slug) in enumerate(specs)
        ]
    )
    signals = rrb.Vertical(
        rrb.TimeSeriesView(origin="signals/fz", name="Fz · Normal Force (N)"),
        rrb.TimeSeriesView(origin="signals/shear", name="Fxy · Tangential Shear (N)"),
        row_shares=[0.52, 0.48],
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            left_panel,
            domes,
            signals,
            column_shares=[0.28, 0.44, 0.28],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


# ---------------------------------------------------------------------------
# 6. Markdown Formatters for Rerun Panels
# ---------------------------------------------------------------------------


def _format_collect_progress_md(
    *,
    label: str,
    sample_id: str,
    collected: int,
    target: int,
    rejected: int,
    out_dir: Path,
    allow_bag_wall: bool,
    last_event: str,
    recent_rows: Sequence[Dict[str, object]],
) -> str:
    pct = 100.0 * collected / max(1, target)
    filled = int(round(min(10.0, pct / 10.0)))
    bar = "█" * filled + "░" * (10 - filled)
    guard_mode = "RELAXED (`--allow-bag-wall`)" if allow_bag_wall else "STRICT (`dur ≥ 0.45s, Fz ≥ 1.0N, taxels ≥ 4`)"
    lines = [
        f"## Paper-Bag Dataset Collector (`GOLD`)",
        f"**Label:** `{label}` · **Sample ID:** `{sample_id}`",
        f"**Progress:** `{collected} / {target}` (`{pct:.0f}%`) `{bar}`",
        f"**Bag-Entry Guard:** {guard_mode} · Rejected brushes: `{rejected}`",
        f"**Dataset Dir:** `{out_dir}`",
        "",
        f"**Status:** {last_event}",
    ]
    if recent_rows:
        lines.extend([
            "",
            "| # | Episode | Peak Fz | Compliance | Crackle | Spring-Back | Dur |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in reversed(list(recent_rows[-8:])):
            lines.append(
                f"| {row['idx']} | `{row['ep_id']}` | `{row['peak_fz']:.2f} N` | "
                f"`{row['comp']:.0f}` | `{row['crackle']:.0f}` | `{row['springback']:.0f}%` | `{row['dur']:.2f}s` |"
            )
    return "\n".join(lines)


def _format_reveal_markdown(
    pred: Optional[BlindPrediction],
    class_names: Sequence[str],
    display_names: Dict[str, str],
    *,
    is_blind: bool,
    status_banner: str = "",
    enroll_state: Optional[Tuple[str, int, int]] = None,
    pending_feedback: bool = False,
    is_uncertain: bool = False,
    is_not_bread: bool = False,
    abstention_reasons: Sequence[str] = (),
    effective_ood_threshold: Optional[float] = None,
    runner_up: str = "",
    gap_pp: float = 0.0,
    sensor_faults: Sequence[str] = (),
    mode: str = "learn",
    exploration_status: Optional[ExplorationStatus] = None,
    eval_summary: Optional[Dict[str, object]] = None,
) -> str:
    lines: List[str] = []
    if is_blind:
        lines.append(f"🔴 **{BLIND_BANNER_TEXT}**")
    else:
        lines.append("🟢 **CAMERA LIVE — SILVER CROSS-MODAL TEACHER ARMED**")
    if str(mode).lower() == "eval":
        lines.append("🧪 **MODE: EVALUATION (FROZEN MODEL — ZERO ONLINE ADAPTATION)**")
    else:
        lines.append("🎓 **MODE: LEARNING (LIVE TIER-1 ADAPTATION ENABLED)**")
    if sensor_faults:
        lines.append(f"⚠️ **SENSOR FAULT MASKED:** `{', '.join(sensor_faults)}` (25.5 N FPC saturation — check ribbon cable)")

    if exploration_status is not None and not exploration_status.is_complete:
        prog_filled = int(round(10.0 * min(1.0, exploration_status.n_touches / max(1, exploration_status.min_touches))))
        prog_bar = "█" * prog_filled + "░" * (10 - prog_filled)
        lines.extend([
            "",
            f"### 🧭 Active Exploration `{exploration_status.exploration_id}` — `{exploration_status.n_touches}/{exploration_status.min_touches}` (max `{exploration_status.max_touches}`) `{prog_bar}`",
            f"**Next Step (`{exploration_status.next_region}` · `{exploration_status.next_action.upper()}`):** {exploration_status.next_prompt}",
        ])

    if enroll_state is not None:
        e_name, e_done, e_total = enroll_state
        lines.extend([
            "",
            f"## ✨ LIVE 3-TOUCH ENROLLMENT: `{e_name}`",
            f"**Captured:** `{e_done} / {e_total}` deliberate squeezes — squeeze & release `{e_name}` now!",
        ])
    elif pred is not None:
        qa_icon = {
            "PASS": "🟢",
            "WARN": "🟡",
            "ALERT": "🟠",
            "REJECT": "🔴",
            "DECOY": "🟣",
            "UNKNOWN": "❓",
        }.get(pred.qa_status, "⚪")
        conf_pct = pred.confidence * 100.0
        eff_ood_thr = float(effective_ood_threshold) if effective_ood_threshold is not None else float(pred.ood_threshold)
        s = pred.summary
        class_ood_d = float(s.get("predicted_class_ood_distance", pred.ood_distance))
        abstained = bool(is_not_bread or pred.is_ood or is_uncertain)
        if is_not_bread or pred.is_ood:
            title = "🚫 NOT BREAD — Non-Bread Object Detected"
            status_line = (
                "**Abstention Status:** `NOT BREAD (No Bread Detected)` "
                "*(not a bakery loaf QA verdict; no bread class or confidence revealed)* · "
                f"**Source:** `{pred.source}`"
            )
        elif is_uncertain:
            title = "⚠️ UNCERTAIN — Squeeze Once More"
            status_line = (
                "**Abstention Status:** `UNCERTAIN (Ambiguous Touch)` "
                "*(no bread class or confidence revealed — squeeze once more)* · "
                f"**Source:** `{pred.source}`"
            )
        elif pred.qa_status == "REJECT":
            title = f"{qa_icon} {pred.display_name} — STALE BREAD (QA REJECT)"
            status_line = (
                f"**Confidence:** `{conf_pct:.1f}%` (margin `{gap_pp:.1f} pp`) · "
                f"**Bread QA Verdict:** `STALE_REJECT (Reject Stale Loaf)` · **Source:** `{pred.source}`"
            )
        elif pred.qa_status == "PASS":
            title = f"{qa_icon} {pred.display_name} — FRESH BREAD (QA PASS)"
            status_line = (
                f"**Confidence:** `{conf_pct:.1f}%` (margin `{gap_pp:.1f} pp`) · "
                f"**Bread QA Verdict:** `FRESH_PASS (Accept Fresh Loaf)` · **Source:** `{pred.source}`"
            )
        else:
            title = f"{qa_icon} {pred.display_name}"
            status_line = (
                f"**Confidence:** `{conf_pct:.1f}%` (margin `{gap_pp:.1f} pp`) · "
                f"**Bread QA Verdict:** `{pred.qa_status}` · **Source:** `{pred.source}`"
            )
        if abstained:
            ood_line = f"**OOD Distance:** `{pred.ood_distance:.2f}` (global limit `{pred.ood_threshold:.2f}`)"
        elif abs(eff_ood_thr - float(pred.ood_threshold)) > 1e-3:
            ood_line = f"**OOD Distance:** `{class_ood_d:.2f}` (predicted-class limit `{eff_ood_thr:.2f}`, global `{pred.ood_threshold:.2f}`)"
        else:
            ood_line = f"**OOD Distance:** `{pred.ood_distance:.2f}` (limit `{pred.ood_threshold:.2f}`)"
        lines.extend([
            "",
            f"## {title}",
            status_line,
            ood_line,
        ])
        public_reasons = format_public_abstention_reasons(abstention_reasons)
        if public_reasons and abstained:
            gate_tag = "NOT_BREAD" if (is_not_bread or pred.is_ood) else "UNCERTAIN"
            lines.append(f"**Abstention Gate (`{gate_tag}`):** `{'; '.join(public_reasons)}`")
        rebound_row = (
            f"| Rebound / Loss Ratio | `{s.get('springback_pct', 0.0) / 100.0:.2f}` / `{s.get('hysteresis_pct', 0.0) / 100.0:.2f}` |"
            if abstained
            else f"| Spring-Back / Hysteresis | `{s.get('springback_pct', 0.0):.0f}%` / `{s.get('hysteresis_pct', 0.0):.0f}%` |"
        )
        lines.extend([
            "",
            "### 91 Hz Physics Evidence (Impossible with Camera / Load Cell)",
            "| Metric | Live Touch |",
            "| :--- | :---: |",
            f"| Loading Crackle Drops (`0..peak`) | `{s.get('crackle_drops', 0.0):.1f}` (FFT `{s.get('crackle_fft_power', 0.0):.3f}`) |",
            f"| Compliance (`Area / Fz`) | `{s.get('compliance_mm2_per_n', 0.0):.1f} mm²/N` |",
            f"| Tangential Shear (`μ = Fxy/Fz`) | `{s.get('shear_ratio_mu', 0.0):.2f}` |",
            rebound_row,
            f"| 85-Taxel Spatial CV | `{s.get('taxel_cv', 0.0):.2f}` · Peak `{s.get('peak_fz_n', 0.0):.2f} N` |",
        ])
        if pending_feedback:
            lines.append("")
            if is_not_bread or pred.is_ood:
                lines.append("🚫 **Non-Bread Abstention:** Press `1`-`9` to assign a real bread class, or `n` in learn mode to enroll a new material.")
            elif is_uncertain:
                lines.append("⚠️ **Ambiguous Touch:** Squeeze once more for a clear reading, or press `1`-`9` to assign the true class.")
            elif str(mode).lower() == "eval":
                lines.append("🧪 **Log Ground Truth (Frozen Eval):** Press `Enter`/`y` if correct, or `1`-`9` for true class.")
            else:
                lines.append("⏳ **Awaiting 1-Key Feedback:** Press `Enter`/`y` to confirm `GOLD`, or `1`-`9` to correct (`weight=2.0`).")
    else:
        lines.extend([
            "",
            "## 🖐️ Reach Into the Paper Bag & Explore",
            "Deliberately squeeze or slide across any mystery object (~0.8–1.5 s) and release.",
            "Brief paper-bag wall brushes are automatically ignored by the Bag-Entry Guard.",
        ])

    if eval_summary and int(eval_summary.get("n_trials", 0)) > 0:
        lines.extend([
            "",
            "### 🧪 Frozen Evaluation Scoreboard",
            f"**Trials:** `{eval_summary['n_trials']}` · "
            f"**Accuracy:** `{float(eval_summary['accuracy']) * 100:.1f}%` · "
            f"**Macro-F1:** `{float(eval_summary['macro_f1']) * 100:.1f}%` · "
            f"**Mean Time:** `{float(eval_summary['mean_recognition_time_s']):.2f}s` · "
            f"**Retry Rate:** `{float(eval_summary['retry_rate']) * 100:.1f}%`",
        ])

    if status_banner:
        lines.extend(["", f"> {status_banner}"])

    # 1-Key Controls Legend with class indices
    lines.extend(["", "### 1-Key Stage Controls"])
    if str(mode).lower() == "eval":
        lines.append("- `Enter` / `y` — Mark prediction **CORRECT** (scores frozen eval, no weight update)")
        lines.append("- `1`-`9` — Record **TRUE CLASS** (scores frozen eval, no weight update)")
        lines.append("- `r` — Reset current exploration · `q` — Print summary & quit")
    else:
        lines.append("- `Enter` / `y` — Confirm exploration (`GOLD`, weight `1.0`)")
        lines.append("- `1`-`9` — Correct entire exploration to class below (`GOLD`, weight `2.0`)")
        lines.append("- `n` — Teach brand-new object in **3 touches** live · `r` — Reset exploration")
        lines.append("- `u` — Undo last online update · `q` — Save & quit")
    lines.append("")
    class_legend = " · ".join(
        f"`[{i + 1}]` {display_names.get(c, c)}"
        for i, c in enumerate(class_names[:9])
    )
    lines.append(f"**Class Keys:** {class_legend}")
    return "\n".join(lines)


def _format_startup_summary_lines(
    adapter: OnlineRecursiveAdapter,
    *,
    model_path: Path,
    finger_specs: Sequence[Tuple[str, str]],
    n_pts_by_name: Dict[str, int],
    run_mode: str,
    is_eval_mode: bool,
    game_mode: bool,
    is_blind: bool,
    explore: bool,
    min_touches: int,
    max_touches: int,
    votes: int,
    online_status: str,
) -> List[str]:
    """Build deterministic startup diagnostic lines for console & audit logs."""
    bb = adapter.backbone
    fp = bb.backbone_fingerprint()
    short_fp = fp[:12]
    arch = str(getattr(bb, "architecture", type(bb).__name__))
    gen_str = f"Gen {int(bb.model_generation)}"
    cls_str = ", ".join(adapter.class_names)
    finger_parts = [f"{name} ({int(n_pts_by_name.get(name, 85))} taxels)" for name, _ in finger_specs]
    finger_cfg = f"{len(finger_specs)}F [{', '.join(finger_parts)}]" if finger_specs else "0F []"
    if game_mode:
        mode_tag = "GAME (frozen blind exploration)"
    elif is_eval_mode:
        mode_tag = "FROZEN EVAL (isolated)"
    else:
        mode_tag = f"LIVE {run_mode.upper()}"
    vision_tag = "BLIND (0% vision)" if is_blind else "CAMERA + TOUCH"
    touch_tag = (
        f"Active Exploration ({min_touches}-{max_touches} touches)"
        if explore
        else (f"{votes}-Touch Voting" if votes > 1 else "Single-Touch")
    )
    return [
        "=== PaXini Tactile Challenge Startup ===",
        f"  Model          : {model_path}",
        f"  Architecture   : {type(bb).__name__} ({arch})",
        f"  Generation     : {gen_str}",
        f"  Checksum       : {short_fp} (sha256)",
        f"  Classes ({len(adapter.class_names)})    : {cls_str}",
        f"  Fingers        : {finger_cfg}",
        f"  Inference Mode : {mode_tag} | {vision_tag} | {touch_tag}",
        f"  Online Adapt   : {online_status}",
    ]


def _format_telemetry_markdown(
    adapter: OnlineRecursiveAdapter,
    *,
    model_path: Path,
    online_state_path: Path,
    live_dataset_dir: Path,
    live_saved: int,
    is_eval_mode: bool = False,
    online_status: str = "",
) -> str:
    tel = adapter.telemetry()
    gen = int(tel["model_generation"])
    gen_label = f"Gen {gen}" if gen > 0 else "Gen 0 (Physics Bootstrap)"
    arch = str(tel.get("architecture") or type(adapter.backbone).__name__)
    short_fp = str(tel.get("backbone_fingerprint") or "")[:12]
    ho = adapter.backbone.holdout_accuracy
    ho_str = f"{ho * 100:.1f}%" if ho is not None else "—"
    enrolled = list(tel["enrolled_classes"])
    enr_str = ", ".join(f"`{c}`" for c in enrolled) if enrolled else "*none yet (press `n`)*"
    adapt_label = online_status or ("DISABLED (frozen eval)" if is_eval_mode else "ENABLED (Tier-1 live)")
    lines = [
        f"### Recursive Learning — **{gen_label}** (`{arch}` · `{short_fp}`)",
        "| Metric | Count / Value |",
        "| :--- | :---: |",
        f"| Online Adaptation | `{adapt_label}` |",
        f"| Locked Holdout Accuracy | `{ho_str}` |",
        f"| Total Learned Episodes | `{tel['total_learned_episodes']}` |",
        f"| Tier-1 Online Updates | `{tel['online_updates']}` (`GOLD`: `{tel['gold_updates']}`, `SILVER`: `{tel['silver_updates']}`) |",
        f"| Human Corrections (`2×` wt) | `{tel['corrections']}` |",
        f"| Live Dataset Saved | `{live_saved}` → `{live_dataset_dir}` |",
        "",
        f"**Base Classes ({len(tel['base_classes'])}):** " + ", ".join(f"`{c}`" for c in tel["base_classes"]),
        f"**Enrolled Live ({len(enrolled)}):** {enr_str}",
        f"*Weights:* `{model_path}` · *State:* `{online_state_path if not is_eval_mode else 'isolated (frozen)'}`",
    ]
    return "\n".join(lines)


def _log_probability_bars(
    rr,
    pred: BlindPrediction,
    class_names: Sequence[str],
    *,
    effective_ood_threshold: Optional[float] = None,
    abstained: bool = False,
) -> None:
    hide = bool(abstained or pred.is_ood)
    if hide:
        vals = np.zeros(len(class_names), dtype=np.float32)
    else:
        vals = np.array([float(pred.probabilities.get(c, 0.0)) * 100.0 for c in class_names], dtype=np.float32)
    rr.log("challenge/probabilities/bars", rr.BarChart(vals))
    if hide:
        dist_val = float(pred.ood_distance)
        thr = float(pred.ood_threshold)
    else:
        dist_val = (
            float(pred.summary.get("predicted_class_ood_distance", pred.ood_distance))
            if effective_ood_threshold is not None
            else float(pred.ood_distance)
        )
        thr = float(effective_ood_threshold) if effective_ood_threshold is not None else float(pred.ood_threshold)
    rr.log("challenge/ood/distance", rr.Scalars(dist_val))
    rr.log("challenge/ood/threshold", rr.Scalars(thr))


def _log_evolution_curve(rr, adapter: OnlineRecursiveAdapter) -> None:
    """Log model generation holdout accuracy history (plus live update progress)."""
    history = list(adapter.backbone.accuracy_history or [])
    if history:
        for idx, item in enumerate(history):
            gen_step = int(item.get("generation", idx + 1))
            acc_val = float(item.get("holdout_accuracy", item.get("accuracy", 0.0)))
            if acc_val <= 1.0:
                acc_val *= 100.0
            rr.set_time("generation", sequence=gen_step)
            rr.log("challenge/evolution/holdout_accuracy_pct", rr.Scalars(acc_val))
    elif adapter.backbone.holdout_accuracy is not None:
        acc_val = float(adapter.backbone.holdout_accuracy)
        if acc_val <= 1.0:
            acc_val *= 100.0
        rr.set_time("generation", sequence=max(1, adapter.backbone.model_generation))
        rr.log("challenge/evolution/holdout_accuracy_pct", rr.Scalars(acc_val))
    rr.set_time("generation", sequence=max(0, adapter.backbone.model_generation) + adapter.online_updates)
    rr.log("challenge/evolution/online_updates", rr.Scalars(float(adapter.online_updates)))


# ---------------------------------------------------------------------------
# 7. Raw Episode Buffer Helper
# ---------------------------------------------------------------------------


@dataclass
class _CapturedEpisode:
    timestamps_s: List[float]
    taxels_seq: List[List[List[Tuple[int, int, int]]]]
    wrench_seq: List[List[Tuple[float, float, float]]]
    metrics_seq: List[List[Tuple[float, float, float]]]
    keyframes_bgr: Dict[str, Optional[np.ndarray]]
    tensors: EpisodeTensors
    challenger_pred: Optional[BlindPrediction] = None


def _save_captured_episode(
    recorder: VisuoTactileDatasetRecorder,
    cap: _CapturedEpisode,
    *,
    object_label: Optional[str],
    sample_id: str,
    trust_tier: str,
    was_correction: bool,
    qa_code: str,
    extra_meta: Optional[Dict[str, object]] = None,
    ground_truth_source: Optional[str] = None,
    prediction: Optional[BlindPrediction] = None,
    run_qc: bool = True,
    sensor_faults: Sequence[str] = (),
    calibration_valid: bool = True,
) -> Dict[str, object]:
    tier_u = str(trust_tier or "").strip().upper()
    if ground_truth_source is None:
        if tier_u == "GOLD":
            gt_src = "human_corrected" if was_correction else "human_confirmed"
        elif tier_u == "SILVER":
            gt_src = "cross_modal_vlm_agreed"
        else:
            gt_src = "unlabelled"
    else:
        gt_src = str(ground_truth_source)

    gt_lbl = object_label if gt_src != "unlabelled" else None
    pred_dict = None
    conf_val = None
    if prediction is not None:
        pred_dict = {
            "predicted_class": prediction.predicted_class,
            "display_name": prediction.display_name,
            "probabilities": dict(prediction.probabilities),
            "qa_status": prediction.qa_status,
            "is_ood": bool(prediction.is_ood),
            "ood_distance": float(prediction.ood_distance),
            "source": prediction.source,
        }
        conf_val = float(prediction.confidence)

    meta: Dict[str, object] = {
        "object_label": object_label if object_label is not None else "unlabelled",
        "sample_id": sample_id,
        "physical_specimen_id": sample_id,
        "trust_tier": tier_u or "UNVERIFIED",
        "ground_truth_label": gt_lbl,
        "ground_truth_source": gt_src,
        "was_correction": bool(was_correction),
        "qa_code": qa_code,
        "local_state": object_label if object_label is not None else "unlabelled",
        "summary": dict(cap.tensors.summary),
        "derived_features": {
            "summary": dict(cap.tensors.summary),
            "x_phys": [float(v) for v in cap.tensors.x_phys.tolist()],
        },
        "prediction": pred_dict,
        "confidence": conf_val,
    }
    if extra_meta:
        meta.update(extra_meta)
    return recorder.save_episode(
        timestamps_s=cap.timestamps_s,
        taxels_seq=cap.taxels_seq,
        wrench_seq=cap.wrench_seq,
        metrics_seq=cap.metrics_seq,
        keyframes_bgr=cap.keyframes_bgr,
        metadata=meta,
        run_qc=run_qc,
        calibration_valid=calibration_valid,
        sensor_comm_ok=(len(sensor_faults) == 0),
        sensor_faults=sensor_faults,
        camera_enabled=bool(any(v is not None for v in (cap.keyframes_bgr or {}).values())),
    )


# ---------------------------------------------------------------------------
# 8. `paxini-grip collect-bag` — Real Hardware 91 Hz GOLD Dataset Collector
# ---------------------------------------------------------------------------


def _collect_contact(fz, points, threshold_n, threshold_lsb, holding, allow_bag_wall):
    """Require local pressure for GEN4 collection, even when the strap loads Fz."""
    return is_fingertip_contact(
        fz,
        points,
        threshold_n=threshold_n,
        threshold_lsb=threshold_lsb,
        holding=holding,
        relaxed=allow_bag_wall,
    )


_COLLECT_LIMIT_S = 4.5
_RELEASE_S = 0.12


def run_collect_bag(
    *,
    label: str,
    sample_id: Optional[str] = None,
    target: int = 25,
    out_dir: Path = DEFAULT_COLLECT_OUT_DIR,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = False,
    camera_index: Optional[int] = None,
    vlm_model: Optional[str] = None,
    vlm_interval: float = 2.0,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    audio: bool = False,
    no_viewer: bool = False,
    spawn: bool = False,
    auto_tare: bool = True,
    allow_bag_wall: bool = False,
    require_both_fingers: bool = False,
) -> int:
    """Stream real GEN4 hardware (and optional webcam) and collect ``target`` 91 Hz GOLD episodes."""
    label_slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(label).strip()).strip("_")
    while "__" in label_slug:
        label_slug = label_slug.replace("__", "_")
    if not label_slug:
        sys.exit("--label must be a non-empty class name.")
    auto_label_mode = label_slug == "auto"
    if auto_label_mode and camera_index is None:
        sys.exit("--label auto requires --camera 0 (live webcam + Gemini VLM).")
    resolved_sample_id = (
        str(sample_id).strip()
        if sample_id and str(sample_id).strip()
        else f"{label_slug}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    target_n = max(1, int(target))

    rr = None
    if not no_viewer:
        rr, _ = _import_rerun()

    workers: List[_BoardWorker] = []
    cam_worker: Optional[WebcamVisionWorker] = None
    announcer = SpeechAnnouncer(enabled=audio)
    try:
        workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(ports, baud, calibrate)
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        for name, _ in finger_specs:
            coords, part_lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            print(f"  - {name}: {n_pts_by_name[name]} pts -> {part_lbl}")

        all_names = [n for n, _ in finger_specs]
        tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
        recorder = VisuoTactileDatasetRecorder(
            Path(out_dir),
            task="paper_bag_collection",
            finger_names=all_names,
            n_taxels=max(n_pts_by_name.values(), default=85),
        )
        qa_code = DEFAULT_QA_STATUS_MAP.get(label_slug, "PASS")

        if camera_index is not None:
            resolved_vlm = load_gemini_model(vlm_model or DEFAULT_GEMINI_MODEL)
            api_key = load_gemini_api_key()
            cam_worker = WebcamVisionWorker(
                camera_index=camera_index,
                api_key=api_key,
                model=resolved_vlm,
                vlm_interval_s=float(vlm_interval),
                aruco_finger_map=build_aruco_finger_map(all_names),
            ).open()
            print(
                f"Webcam #{camera_index} active — capturing synchronized RGB keyframes (start/peak/release) "
                f"+ VLM vision metadata ({'AUTO-LABEL' if auto_label_mode else f'label={label_slug}'})"
            )

        metrics_by_name: Dict[str, Dict[str, float]] = {}
        if rr is not None:
            _connect_or_spawn_rerun(rr, "paxini_collect_bag", spawn=spawn, no_viewer=False)
            rr.send_blueprint(
                build_collect_blueprint(finger_specs, has_camera=(cam_worker is not None)),
                make_active=True,
                make_default=True,
            )
            rr.set_time("session_s", duration=0.0)
            palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
            for idx, (name, slug) in enumerate(finger_specs):
                col = palette[idx % len(palette)]
                rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=f"F{idx + 1} · {name}", widths=2.0), static=True)
                rr.log(f"signals/shear/{slug}", rr.SeriesLines(colors=col, names=f"F{idx + 1} · {name}", widths=1.8), static=True)
                rr.log(
                    f"sensor/{slug}/surface/shell",
                    rr.Points3D(positions=coords_by_name[name], colors=[(34, 72, 78)] * len(coords_by_name[name]), radii=0.22),
                    static=True,
                )

        for name, slug in finger_specs:
            zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
            m = compute_contact_metrics(coords_by_name[name], 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name])
            metrics_by_name[name] = m
            if rr is not None:
                log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m, zero_pts, show_arrows=True)

        recent_rows: List[Dict[str, object]] = []
        collected = 0
        rejected = 0
        last_event = f"Waiting for squeeze 1/{target_n} on `{label_slug}`..."

        if rr is not None:
            rr.log(
                "collect/progress",
                rr.TextDocument(
                    _format_collect_progress_md(
                        label=label_slug,
                        sample_id=resolved_sample_id,
                        collected=collected,
                        target=target_n,
                        rejected=rejected,
                        out_dir=Path(out_dir),
                        allow_bag_wall=allow_bag_wall,
                        last_event=last_event,
                        recent_rows=recent_rows,
                    ),
                    media_type="text/markdown",
                ),
            )

        print(
            f"\n[collect-bag] Label={label_slug!r} | sample_id={resolved_sample_id!r} | "
            f"target={target_n} | out={out_dir} | bag_wall_allowed={allow_bag_wall}"
        )
        print("Squeeze deliberately (~0.8–1.5 s, >= 1.0 N) and release cleanly between touches. Ctrl+C to stop.")

        was_active: Dict[str, bool] = {n: False for n in all_names}
        ep_ts: List[float] = []
        ep_taxels: List[List[List[Tuple[int, int, int]]]] = []
        ep_wrench: List[List[Tuple[float, float, float]]] = []
        ep_metrics: List[List[Tuple[float, float, float]]] = []
        ep_kf_start: Optional[np.ndarray] = None
        ep_kf_peak: Optional[np.ndarray] = None
        ep_kf_peak_fz = 0.0
        latest_cam_bgr: Optional[np.ndarray] = None
        latest_det: Optional[BreadVisionDetection] = None
        last_cam_t = 0.0
        last_cam_seq = -1
        in_contact = False
        contact_start_t = 0.0
        release_start_t: Optional[float] = None
        last_seqs = [-1] * len(workers)
        t0 = time.monotonic()
        last_status_t = 0.0
        last_frame_t = t0

        while collected < target_n:
            now_wall = time.monotonic()
            if cam_worker is not None and (now_wall - last_cam_t) >= 0.05:
                c_seq, c_bgr, _, c_det = cam_worker.snapshot()
                if c_det is not None:
                    latest_det = c_det
                if c_bgr is not None and c_seq != last_cam_seq:
                    latest_cam_bgr = c_bgr
                    if rr is not None:
                        occ, mean_l, std_l = detect_camera_occluded(c_bgr)
                        annotated = annotate_camera_frame(
                            c_bgr,
                            is_blind=occ,
                            force_blind=False,
                            mean_luma=mean_l,
                            std_luma=std_l,
                            vision_det=latest_det,
                        )
                        rr.set_time("session_s", duration=now_wall - t0)
                        rr.log("collect/camera/frame", rr.Image(annotated[:, :, ::-1]))
                    last_cam_seq = c_seq
                    last_cam_t = now_wall

            for w in workers:
                if w.error is not None:
                    raise RuntimeError(
                        f"Paxini board {w.port} stopped streaming: {w.error}\n"
                        "Unplug & replug the Paxini USB cable for 2 seconds and retry."
                    )
            snaps = [w.snapshot() for w in workers]
            if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                if (time.monotonic() - last_frame_t) >= 3.0 and (time.monotonic() - last_status_t) >= 2.0:
                    print("\n  [WARN] No frames arriving from Paxini board — unplug & replug USB for 2s if stuck.", flush=True)
                    last_status_t = time.monotonic()
                time.sleep(0.005)
                continue
            last_seqs = [s[0] for s in snaps]
            last_frame_t = time.monotonic()
            t_now = last_frame_t - t0
            if rr is not None:
                rr.set_time("session_s", duration=t_now)

            currently_active: List[str] = []
            frame_forces: Dict[str, Tuple[float, float, float]] = {}
            frame_pts: Dict[str, List[Tuple[int, int, int]]] = {}

            for name, slug in finger_specs:
                w, raw_mod = finger_binding[name]
                _, forces, dist = snaps[w.board_idx]
                rfx, rfy, rfz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                fx, fy, fz = tare_tracker.apply(name, rfx, rfy, rfz, t_now, in_contact=in_contact)
                pts = dist.get(raw_mod, [])
                frame_forces[name] = (fx, fy, fz)
                frame_pts[name] = pts
                is_active = _collect_contact(
                    fz, pts, threshold_n, threshold_lsb, in_contact, allow_bag_wall
                )
                if is_active:
                    currently_active.append(name)

                if rr is not None:
                    rr.log(f"signals/fz/{slug}", rr.Scalars(float(fz)))
                    rr.log(f"signals/shear/{slug}", rr.Scalars(float(math.hypot(fx, fy))))

                if is_active or was_active[name]:
                    m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name])
                    metrics_by_name[name] = m
                    if rr is not None:
                        log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m, pts, show_arrows=True)
                was_active[name] = is_active

            if (last_frame_t - last_status_t) >= 0.25:
                f_str = " ".join(
                    f"{n.split('-')[0]}={frame_forces[n][2]:.2f}N"
                    for n in all_names
                )
                state_str = f"SQUEEZING ({t_now - contact_start_t:.1f}s)" if in_contact else "IDLE"
                print(f"\r  [LIVE {collected:02d}/{target_n}] {f_str} | {state_str:<20}", end="", flush=True)
                last_status_t = last_frame_t

            if cam_worker is not None:
                cam_worker.set_touch_active(bool(currently_active))
                if latest_cam_bgr is None and not in_contact:
                    continue

            # A timeout is not a release. Never zero a loaded finger or save
            # a truncated grasp. Wait for a real release before rearming.
            if currently_active:
                release_start_t = None
                if not in_contact:
                    ep_ts = []
                    ep_taxels = []
                    ep_wrench = []
                    ep_metrics = []
                    ep_kf_start = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                    ep_kf_peak = ep_kf_start
                    ep_kf_peak_fz = 0.0
                    in_contact = True
                    contact_start_t = t_now

                if (t_now - contact_start_t) <= _COLLECT_LIMIT_S:
                    row_tax: List[List[Tuple[int, int, int]]] = []
                    row_wr: List[Tuple[float, float, float]] = []
                    row_met: List[Tuple[float, float, float]] = []
                    tick_max_fz = 0.0
                    for name in all_names:
                        fx, fy, fz = frame_forces[name]
                        pts = frame_pts[name]
                        m = metrics_by_name[name]
                        row_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
                        row_wr.append((float(fx), float(fy), float(fz)))
                        row_met.append((float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"])))
                        if fz > tick_max_fz:
                            tick_max_fz = float(fz)
                    ep_ts.append(t_now)
                    ep_taxels.append(row_tax)
                    ep_wrench.append(row_wr)
                    ep_metrics.append(row_met)
                    if tick_max_fz > ep_kf_peak_fz and latest_cam_bgr is not None:
                        ep_kf_peak_fz = tick_max_fz
                        ep_kf_peak = latest_cam_bgr.copy()

            elif in_contact:
                if release_start_t is None:
                    release_start_t = t_now
                    continue
                if t_now - release_start_t < _RELEASE_S:
                    continue
                in_contact = False
                if release_start_t - contact_start_t > _COLLECT_LIMIT_S:
                    rejected += 1
                    last_event = "Contact too long. Fully release before retrying."
                    print(f"\n  [IGNORED] {last_event}", flush=True)
                    announcer.chime("reject")
                    continue
                print(f"\n  [RELEASE] quiet={t_now - release_start_t:.3f}s", flush=True)

                if len(ep_ts) < 5:
                    continue

                ep = extract_episode_tensors(
                    ep_ts,
                    ep_taxels,
                    ep_wrench,
                    ep_metrics,
                    finger_names=all_names,
                )
                if allow_bag_wall:
                    guard = evaluate_bag_entry_guard(
                        ep,
                        min_duration_s=0.08,
                        min_peak_fz_n=max(0.20, threshold_n),
                        min_active_taxels=1,
                    )
                else:
                    guard = evaluate_bag_entry_guard(
                        ep,
                        min_duration_s=0.45,
                        min_peak_fz_n=max(0.50, threshold_n),
                        min_active_taxels=2,
                        min_active_fingers=(2 if (require_both_fingers and len(all_names) >= 2) else 1),
                    )

                if not guard.accepted:
                    rejected += 1
                    last_event = f"⛔ Ignored brush: {guard.reason}"
                    print(f"\n  [IGNORED] {guard.reason}", flush=True)
                    announcer.chime("reject")
                else:
                    save_label = label_slug
                    if auto_label_mode:
                        if latest_det is not None and latest_det.has_bread and latest_det.bread_type:
                            raw_auto = "".join(
                                ch.lower() if ch.isalnum() else "_"
                                for ch in str(latest_det.bread_type).strip()
                            ).strip("_")
                            while "__" in raw_auto:
                                raw_auto = raw_auto.replace("__", "_")
                            save_label = raw_auto or "unknown_bread"
                        else:
                            rejected += 1
                            last_event = "⛔ --label auto: camera has not detected an object yet"
                            print("\n  [IGNORED] --label auto waiting for webcam object detection", flush=True)
                            announcer.chime("reject")
                            continue

                    kf_rel = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                    kfs: Dict[str, Optional[np.ndarray]] = {}
                    if ep_kf_start is not None:
                        kfs["start"] = ep_kf_start
                    if ep_kf_peak is not None:
                        kfs["peak"] = ep_kf_peak
                    if kf_rel is not None:
                        kfs["release"] = kf_rel

                    extra_m: Dict[str, object] = {
                        "allow_bag_wall": bool(allow_bag_wall),
                        "camera_enabled": bool(cam_worker is not None),
                    }
                    if latest_det is not None:
                        extra_m["vision_label"] = str(latest_det.bread_type or "")
                        extra_m["vision_confidence"] = float(latest_det.confidence)
                        extra_m["vision_visual_ok"] = bool(latest_det.visual_ok)
                        extra_m["vision_quality"] = str(latest_det.visual_quality or "")

                    cap = _CapturedEpisode(
                        timestamps_s=ep_ts,
                        taxels_seq=ep_taxels,
                        wrench_seq=ep_wrench,
                        metrics_seq=ep_metrics,
                        keyframes_bgr=kfs,
                        tensors=ep,
                    )
                    saved_meta = _save_captured_episode(
                        recorder,
                        cap,
                        object_label=save_label,
                        sample_id=resolved_sample_id,
                        trust_tier="GOLD",
                        was_correction=False,
                        qa_code=DEFAULT_QA_STATUS_MAP.get(save_label, qa_code),
                        extra_meta=extra_m,
                    )
                    collected += 1
                    ep_id = str(saved_meta["episode_id"])
                    s = ep.summary
                    recent_rows.append(
                        {
                            "idx": collected,
                            "ep_id": ep_id,
                            "peak_fz": s.get("peak_fz_n", 0.0),
                            "comp": s.get("compliance_mm2_per_n", 0.0),
                            "crackle": s.get("crackle_drops", 0.0),
                            "springback": s.get("springback_pct", 0.0),
                            "dur": s.get("duration_s", 0.0),
                        }
                    )
                    cam_tag = f" | cam={len(kfs)}kf" if kfs else ""
                    last_event = (
                        f"✅ Saved `{ep_id}` ({collected}/{target_n}, `{save_label}`): "
                        f"Fz={s.get('peak_fz_n', 0.0):.2f}N, comp={s.get('compliance_mm2_per_n', 0.0):.0f}, "
                        f"crackle={s.get('crackle_drops', 0.0):.0f}{cam_tag}"
                    )
                    print(
                        f"\n  [{collected:02d}/{target_n}] Saved {ep_id} ({save_label} / {resolved_sample_id}) | "
                        f"Fz={s.get('peak_fz_n', 0.0):.2f}N | comp={s.get('compliance_mm2_per_n', 0.0):.0f} mm²/N | "
                        f"crackle={s.get('crackle_drops', 0.0):.0f} | bounce={s.get('springback_pct', 0.0):.0f}% | "
                        f"dur={s.get('duration_s', 0.0):.2f}s{cam_tag}",
                        flush=True,
                    )
                    announcer.chime("accept")

                if rr is not None:
                    rr.log(
                        "collect/progress",
                        rr.TextDocument(
                            _format_collect_progress_md(
                                label=label_slug,
                                sample_id=resolved_sample_id,
                                collected=collected,
                                target=target_n,
                                rejected=rejected,
                                out_dir=Path(out_dir),
                                allow_bag_wall=allow_bag_wall,
                                last_event=last_event,
                                recent_rows=recent_rows,
                            ),
                            media_type="text/markdown",
                        ),
                    )

        print(f"\n[collect-bag] Completed {collected}/{target_n} episodes for {label_slug!r} -> {out_dir}")
        if collected >= target_n:
            announcer.speak(f"Collection complete! {collected} touches recorded for {label}.")
    except KeyboardInterrupt:
        print(f"\n[collect-bag] Stopped early ({collected}/{target_n} saved in {out_dir}).")
    finally:
        announcer.close()
        if cam_worker is not None:
            cam_worker.close()
        for w in workers:
            w.close()
    return 0


# ---------------------------------------------------------------------------
# 8b. `paxini-grip collect-explore` — Gen-4 Object-Level Active Exploration Collector
# ---------------------------------------------------------------------------


def run_collect_explore(
    *,
    label: str,
    sample_id: Optional[str] = None,
    explorations: int = 5,
    out_dir: Path = Path("data/datasets/paper_bag_gen4"),
    operator_id: str = "",
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = False,
    camera_index: Optional[int] = None,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    audio: bool = False,
    no_viewer: bool = False,
    spawn: bool = False,
    auto_tare: bool = True,
) -> int:
    """Guided Gen-4 object-level collector capturing multi-region squeezes + surface slides.

    Groups all touchpoints of one exploration under the same ``sample_id`` and
    ``exploration_id`` while preserving every individual ``.npz`` recording with its
    ``region``, ``action_type`` (``squeeze`` | ``slide``), and ``step_index``.
    Works seamlessly on 2-finger (170 taxels / 510 ch) or 4-finger (340 taxels / 1,020 ch) gloves.
    """
    from uuid import uuid4
    from .game_session import GloveZero
    from .rerun_ui import CollectionGuide

    guide = None
    zero = GloveZero()
    zeroing = zero_failed = False
    zero_count = 0
    plan = get_exploration_plan(label)
    n_explorations = max(1, int(explorations))
    steps_per_exp = len(plan)
    total_target = n_explorations * steps_per_exp
    sid = str(sample_id).strip() if sample_id else f"{label}_{time.strftime('%Y%m%d_%H%M%S')}"
    op_id = str(operator_id or os.environ.get("USER", "operator")).strip()

    rr = None
    if not no_viewer:
        rr, _ = _import_rerun()

    workers: List[_BoardWorker] = []
    cam_worker: Optional[WebcamVisionWorker] = None
    announcer = SpeechAnnouncer(enabled=audio)
    collected = 0
    rejected = 0

    try:
        workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(ports, baud, calibrate)
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        for name, _ in finger_specs:
            coords, part_lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            print(f"  - {name}: {n_pts_by_name[name]} pts -> {part_lbl}")
        all_names = [n for n, _ in finger_specs]
        n_fingers = len(all_names)
        n_taxels_total = sum(n_pts_by_name.values())
        print(
            f"\n[collect-explore] Label={label!r} | sample_id={sid!r} | operator={op_id!r} | "
            f"explorations={n_explorations} x {steps_per_exp} steps = {total_target} touches"
        )
        print(
            f"                  Hardware: {n_fingers} fingers x 85 pts = {n_taxels_total} taxels "
            f"({n_taxels_total * 3} 3-axis channels) | out={out_dir}"
        )

        if camera_index is not None:
            cam_worker = WebcamVisionWorker(
                camera_index=camera_index,
                api_key="",  # Explicit local CV. None reads an ambient Gemini key.
                model=DEFAULT_GEMINI_MODEL,
                vlm_interval_s=1.8,
                aruco_finger_map=build_aruco_finger_map(all_names),
            ).open()
            print(f"Camera {camera_index} active for exploration keyframes.")

        recorder = VisuoTactileDatasetRecorder(
            root_dir=Path(out_dir),
            finger_names=all_names,
            n_taxels=max(n_pts_by_name.values(), default=85),
            task="gen4_active_exploration",
        )
        tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)

        if rr is not None:
            _connect_or_spawn_rerun(rr, "paxini_collect_explore", spawn=spawn, no_viewer=False)
            if hasattr(rr, "Viewer") and hasattr(rr.Viewer, "get_selection"):
                try:
                    import PIL
                except ImportError:
                    print("Install the game extra to enable the interactive collection guide.")
                else:
                    guide = CollectionGuide(rr, finger_specs, label, n_explorations,
                                            steps_per_exp, cam_worker is not None)
            rr.send_blueprint(
                guide.layout if guide else build_collect_blueprint(finger_specs, has_camera=(cam_worker is not None)),
                make_active=True,
                make_default=True,
            )
            if guide:
                guide.listen()
            rr.set_time("session_s", duration=0.0)
            palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
            for idx, (name, slug) in enumerate(finger_specs):
                col = palette[idx % len(palette)]
                rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=f"F{idx+1} {name} Fz", widths=2.0), static=True)
                rr.log(f"signals/shear/{slug}", rr.SeriesLines(colors=col, names=f"F{idx+1} {name} Fxy", widths=1.6), static=True)
                rr.log(
                    f"sensor/{slug}/surface/shell",
                    rr.Points3D(positions=coords_by_name[name], colors=[(34, 72, 78)] * len(coords_by_name[name]), radii=0.22),
                    static=True,
                )

        metrics_by_name: Dict[str, Dict[str, float]] = {}
        for name, slug in finger_specs:
            zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
            m = compute_contact_metrics(coords_by_name[name], 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name])
            metrics_by_name[name] = m
            if rr is not None:
                log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m, zero_pts, show_arrows=True)

        exp_idx = 0
        step_idx = 0
        recent_rows: List[Dict[str, object]] = []
        last_event = f"Start Exploration 1/{n_explorations}: [{plan[0][0]} · {plan[0][1].upper()}] {plan[0][2]}"
        print(f"  >> {last_event}")
        if guide and guide.bread:
            last_event = "Place bread in view, then click Scan bread."
        announcer.speak(last_event)

        def _update_explore_progress(t_sec: float) -> None:
            if rr is None:
                return
            rr.set_time("session_s", duration=t_sec)
            if collected >= total_target:
                if guide:
                    guide.paint(collected, "")
                message = (
                    f"## Collection complete · {collected}/{total_target} saved\n\n"
                    f"**{n_explorations}/{n_explorations} rounds** · {rejected} retries · {zero_count} manual zeros\n\n"
                    f"**Sample** `{sid}`\n\n**Saved locally** `{out_dir}`"
                )
                rr.log("collect/progress", rr.TextDocument(message, media_type="text/markdown"))
                return
            cur_reg, cur_act, cur_instr = plan[step_idx]
            if guide:
                note = last_event if last_event.startswith(("Rejected", "Contact too", "Zero")) else ""
                guide.paint(collected, cur_instr, note)
            exp_id_cur = f"{sid}_exp{exp_idx + 1:02d}"
            shown_label = label
            if guide and guide.bread:
                if guide.mesh is None:
                    rr.log("collect/progress", rr.TextDocument(
                        "## Automatic bread selection\n\nPlace the bread in view and select **Scan bread**. "
                        f"The guide chooses the steps after the scan.\n\n**Sample** `{sid}`", media_type="text/markdown"))
                    return
                shown_label = f"{guide.detected_name} · {label}"
            checklist_lines = [
                f"## Gen-4 Active Exploration Collector (`GOLD`)",
                f"**Object:** `{shown_label}` · **Sample:** `{sid}` · **Operator:** `{op_id}`",
                f"**Exploration:** `{exp_idx + 1}/{n_explorations}` (`{exp_id_cur}`) · **Total:** `{collected}/{total_target}` · Rejected: `{rejected}`",
                f"**Active Glove:** `{n_fingers} fingers` ({n_taxels_total} taxels · {n_taxels_total * 3} 3-axis ch)",
                "",
                "### Current Exploration Checklist",
            ]
            for si, (r_name, a_type, instr) in enumerate(plan):
                mark = "✅" if si < step_idx else ("👉" if si == step_idx else "⬜")
                checklist_lines.append(f"- {mark} Step {si + 1}: **`{r_name}`** (`{a_type.upper()}`) — {instr}")
            checklist_lines.extend(["", f"**Status:** {last_event}"])
            if recent_rows:
                checklist_lines.extend([
                    "",
                    "| Ep | Exp | Region | Action | Peak Fz | Peak Fxy | Comp | Lag |",
                    "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for r in reversed(recent_rows[-6:]):
                    checklist_lines.append(
                        f"| `{r['ep_id']}` | `{r['exp_id'].split('_')[-1]}` | `{r['region']}` | `{r['action']}` | "
                        f"`{r['fz']:.2f}N` | `{r['fxy']:.2f}N` | `{r['comp']:.0f}` | `{r['lag']:.2f}s` |"
                    )
            rr.log("collect/progress", rr.TextDocument("\n".join(checklist_lines), media_type="text/markdown"))

        _update_explore_progress(0.0)

        was_active: Dict[str, bool] = {n: False for n in all_names}
        in_contact = False
        contact_start_t = 0.0
        release_start_t: Optional[float] = None
        ep_ts: List[float] = []
        ep_taxels: List[List[List[Tuple[int, int, int]]]] = []
        ep_wrench: List[List[Tuple[float, float, float]]] = []
        ep_metrics: List[List[Tuple[float, float, float]]] = []
        ep_kf_start: Optional[np.ndarray] = None
        ep_kf_peak: Optional[np.ndarray] = None
        ep_kf_peak_fz = 0.0
        latest_cam_bgr: Optional[np.ndarray] = None
        last_cam_seq = -1
        last_seqs = [-1] * len(workers)
        t0 = time.monotonic()

        while True:
            if guide and guide.viewer_closed.is_set():
                break
            if collected == total_target:
                print(f"\n[collect-explore] Complete! Saved {collected} touches for {sid} -> {out_dir}", flush=True)
                announcer.speak(f"Collection complete. {collected} touches saved.")
                if not guide:
                    break
                # Do not process touches or save any frames while changing specimens.
                while not guide.viewer_closed.wait(.08):
                    if guide.poll() == "next":
                        break
                if guide.viewer_closed.is_set():
                    break
                sid = f"{op_id}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
                collected = rejected = exp_idx = step_idx = zero_count = 0
                recent_rows.clear()
                in_contact = zeroing = zero_failed = False
                release_start_t = None
                was_active = dict.fromkeys(all_names, False)
                latest_cam_bgr = ep_kf_start = ep_kf_peak = None
                last_cam_seq = -1
                rr.set_time("session_s", duration=time.monotonic() - t0)
                guide.reset_sample()
                last_event = guide.scan_message if guide.bread else "Release all fingers."
                print(f"[collect-explore] New sample {sid}. {last_event}", flush=True)
                announcer.speak(last_event)
                _update_explore_progress(time.monotonic() - t0)
            for w in workers:
                if w.error is not None:
                    raise RuntimeError(
                        f"Paxini board {w.port} stopped streaming: {w.error}\n"
                        "Unplug & replug the Paxini USB cable for 2 seconds and retry."
                    )
            snaps = [w.snapshot() for w in workers]
            if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                time.sleep(0.004)
                continue
            last_seqs = [s[0] for s in snaps]
            t_now = time.monotonic() - t0
            cur_reg, cur_act, cur_instr = plan[step_idx]
            is_slide_step = (cur_act == "slide")

            if cam_worker is not None:
                c_seq, c_frame, _, _ = cam_worker.snapshot()
                cam_worker.set_touch_active(in_contact)
                if c_frame is not None and c_seq != last_cam_seq:
                    last_cam_seq = c_seq
                    latest_cam_bgr = c_frame
                    if rr is not None:
                        rr.set_time("session_s", duration=t_now)
                        rr.log("collect/camera/frame", rr.Image(c_frame[:, :, ::-1]))

            if rr is not None:
                rr.set_time("session_s", duration=t_now)

            if guide:
                action = guide.poll()
                if action == "scan":
                    in_contact = False
                    release_start_t = None
                    guide.scan(latest_cam_bgr)
                    last_event = "Checking bread."
                    _update_explore_progress(t_now)
                if guide.finish_scan():
                    if collected and label != guide.label:
                        # A different family must not inherit the previous specimen's touches.
                        sid = f"{guide.label}_{uuid4().hex[:12]}"
                        print(f"[collect] Prior records retained. New sample: {sid}", flush=True)
                        collected = rejected = exp_idx = step_idx = 0
                        recent_rows.clear()
                    label = guide.label
                    plan = get_exploration_plan(label)
                    steps_per_exp = len(plan)
                    total_target = n_explorations * steps_per_exp
                    guide.steps = steps_per_exp
                    cur_reg, cur_act, cur_instr = plan[step_idx]
                    is_slide_step = cur_act == "slide"
                    last_event = guide.scan_message
                    _update_explore_progress(t_now)
                if action == "zero":
                    zero.samples.clear()
                    zeroing = True
                    in_contact = False
                    release_start_t = None
                    guide.button("zero", "Hold still", enabled=False)
                    guide.paint(collected, cur_instr, "Zeroing all fingers. Hold still in free air for one second.")
                if zeroing:
                    raw = {}
                    for name, (worker, mod) in finger_binding.items():
                        _, forces, dist = snaps[worker.board_idx]
                        raw[name] = (forces.get(mod, (0., 0., 0.)), dist.get(mod, []))
                    result = zero.sample(t_now, raw, any(w.snapshot_faults() for w in workers))
                    if result is None:
                        continue
                    zeroing = False
                    zero_failed = result != "OK"
                    if zero_failed:
                        last_event = "Zero failed. " + result + " Click Zero again."
                    else:
                        zero_count += 1
                        tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
                        last_event = "Zero complete. Continue this step." if guide.phase == "active" else "Zero complete."
                    guide.button("zero", "Retry Zero" if zero_failed else "Zero  /  hands off")
                    print("[collect]", last_event, flush=True)
                    announcer.speak(last_event)
                    _update_explore_progress(t_now)
                if zero_failed:
                    continue

            currently_active: List[str] = []
            frame_forces: Dict[str, Tuple[float, float, float]] = {}
            frame_pts: Dict[str, List[Tuple[int, int, int]]] = {}

            for name, slug in finger_specs:
                w, raw_mod = finger_binding[name]
                _, forces, dist = snaps[w.board_idx]
                rfx, rfy, rfz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                pts = dist.get(raw_mod, [])
                if zero.offsets:
                    (rfx, rfy, rfz), pts = zero.apply(name, (rfx, rfy, rfz), pts)
                fx, fy, fz = tare_tracker.apply(name, rfx, rfy, rfz, t_now, in_contact=in_contact)
                frame_forces[name] = (fx, fy, fz)
                frame_pts[name] = pts
                # Allow gentler normal force threshold during surface-slide steps
                step_thr_n = min(threshold_n, 0.25) if is_slide_step else threshold_n
                is_active = is_fingertip_contact(
                    fz,
                    pts,
                    threshold_n=step_thr_n,
                    threshold_lsb=threshold_lsb,
                    holding=was_active[name],
                    relaxed=is_slide_step,
                )
                if is_active:
                    currently_active.append(name)
                if rr is not None:
                    rr.log(f"signals/fz/{slug}", rr.Scalars(float(fz)))
                    rr.log(f"signals/shear/{slug}", rr.Scalars(float(math.hypot(fx, fy))))
                if is_active or was_active[name] or in_contact:
                    m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name])
                    metrics_by_name[name] = m
                    if rr is not None and (is_active or was_active[name]):
                        log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m, pts, show_arrows=True)
                was_active[name] = is_active

            if guide:
                if in_contact and t_now - contact_start_t > _COLLECT_LIMIT_S:
                    fingers = ", ".join(n.split("-")[0] for n in currently_active)
                    note = f"{fingers} active. Lift all fingers. If already clear, click Zero."
                elif currently_active:
                    note = "Contact detected. Release fully to finish this step."
                else:
                    note = last_event if last_event.startswith(("Rejected", "Contact too", "Zero")) else ""
                previous = guide.phase
                allowed = guide.accepts(bool(currently_active))
                if previous == "release" and allowed:
                    announcer.speak("Collection active. " + cur_instr)
                    last_event = cur_instr
                    _update_explore_progress(t_now)
                guide.paint(collected, cur_instr, note)
                if not allowed:
                    continue
            if currently_active:
                release_start_t = None
                if not in_contact:
                    ep_ts, ep_taxels, ep_wrench, ep_metrics = [], [], [], []
                    ep_kf_start = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                    ep_kf_peak = ep_kf_start
                    ep_kf_peak_fz = 0.0
                    in_contact = True
                    contact_start_t = t_now

                if (t_now - contact_start_t) <= _COLLECT_LIMIT_S:
                    row_tax, row_wr, row_met = [], [], []
                    tick_max_fz = 0.0
                    for name in all_names:
                        fx, fy, fz = frame_forces[name]
                        pts = frame_pts[name]
                        m = metrics_by_name[name]
                        row_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
                        row_wr.append((float(fx), float(fy), float(fz)))
                        row_met.append((float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"])))
                        if fz > tick_max_fz:
                            tick_max_fz = float(fz)
                    ep_ts.append(t_now)
                    ep_taxels.append(row_tax)
                    ep_wrench.append(row_wr)
                    ep_metrics.append(row_met)
                    if tick_max_fz > ep_kf_peak_fz and latest_cam_bgr is not None:
                        ep_kf_peak_fz = tick_max_fz
                        ep_kf_peak = latest_cam_bgr.copy()
            elif in_contact:
                if release_start_t is None:
                    release_start_t = t_now
                    continue
                if t_now - release_start_t < _RELEASE_S:
                    continue
                in_contact = False
                if release_start_t - contact_start_t > _COLLECT_LIMIT_S or len(ep_ts) < 5:
                    rejected += 1
                    last_event = "Contact too long or too short — retry this step cleanly."
                    announcer.chime("reject")
                    _update_explore_progress(t_now)
                    continue

                ep = extract_episode_tensors(ep_ts, ep_taxels, ep_wrench, ep_metrics, finger_names=all_names)
                guard = evaluate_bag_entry_guard(ep, action_type=cur_act)
                if not guard.accepted:
                    rejected += 1
                    last_event = f"Rejected [{cur_reg} · {cur_act}]: {guard.reason}"
                    print(f"\n  [REJECT] {last_event}")
                    announcer.chime("reject")
                    _update_explore_progress(t_now)
                    continue

                exp_id_cur = f"{sid}_exp{exp_idx + 1:02d}"
                kf_rel = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                cap = _CapturedEpisode(
                    timestamps_s=ep_ts,
                    taxels_seq=ep_taxels,
                    wrench_seq=ep_wrench,
                    metrics_seq=ep_metrics,
                    keyframes_bgr={"start": ep_kf_start, "peak": ep_kf_peak, "release": kf_rel},
                    tensors=ep,
                )
                saved_meta = _save_captured_episode(
                    recorder,
                    cap,
                    object_label=label,
                    sample_id=sid,
                    trust_tier="GOLD",
                    was_correction=False,
                    qa_code=DEFAULT_QA_STATUS_MAP.get(label, "PASS"),
                    extra_meta={
                        "exploration_id": exp_id_cur,
                        "step_index": step_idx + 1,
                        "region": cur_reg,
                        "action_type": cur_act,
                        "operator_id": op_id,
                        "suggested_zone": exp_idx + 1 if guide and guide.mesh is not None else None,
                        "manual_zero_count": zero_count,
                        "vision_bread_type": guide.detected_name if guide and guide.bread else None,
                    },
                )
                collected += 1
                ep_id_str = str(saved_meta["episode_id"])
                recent_rows.append({
                    "ep_id": ep_id_str,
                    "exp_id": exp_id_cur,
                    "region": cur_reg,
                    "action": cur_act,
                    "fz": ep.peak_fz_n,
                    "fxy": ep.summary.get("peak_fxy_n", 0.0),
                    "comp": ep.summary.get("compliance_mm2_per_n", 0.0),
                    "lag": ep.summary.get("finger_onset_lag_s", 0.0),
                })
                print(
                    f"\n  [SAVED {collected:02d}/{total_target}] {ep_id_str} | {exp_id_cur} step {step_idx + 1}/{steps_per_exp} "
                    f"({cur_reg}/{cur_act}) | Fz={ep.peak_fz_n:.2f}N Fxy={ep.summary.get('peak_fxy_n', 0):.2f}N "
                    f"comp={ep.summary.get('compliance_mm2_per_n', 0):.1f} lag={ep.summary.get('finger_onset_lag_s', 0):.2f}s"
                )
                announcer.chime("accept")

                step_idx += 1
                if step_idx >= steps_per_exp:
                    step_idx = 0
                    exp_idx += 1
                    if collected < total_target:
                        last_event = (
                            f"Exploration {exp_idx} complete! Start Exploration {exp_idx + 1}/{n_explorations}: "
                            f"[{plan[0][0]} · {plan[0][1].upper()}] {plan[0][2]}"
                        )
                        print(f"\n  === {last_event} ===")
                        announcer.speak(f"Exploration {exp_idx} complete. Starting exploration {exp_idx + 1}.")
                else:
                    n_reg, n_act, n_instr = plan[step_idx]
                    last_event = f"Next [{n_reg} · {n_act.upper()}]: {n_instr}"
                    print(f"  >> {last_event}")
                    if n_act == "slide":
                        announcer.speak("Now slide gently across the surface.")
                _update_explore_progress(t_now)

    except KeyboardInterrupt:
        print(f"\n[collect-explore] Stopped early ({collected}/{total_target} saved in {out_dir}).")
    finally:
        announcer.close()
        if cam_worker is not None:
            cam_worker.close()
        for w in workers:
            w.close()
        if guide:
            guide.close()
    return 0


# ---------------------------------------------------------------------------
# 9. `paxini-grip challenge` — Live Paper-Bag Blindfold Challenge Runner
# ---------------------------------------------------------------------------


def run_paper_bag_challenge(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    online_state_path: Path = DEFAULT_ONLINE_STATE_PATH,
    live_dataset_dir: Path = DEFAULT_LIVE_DATASET_DIR,
    reset_online: bool = False,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = False,
    camera_index: Optional[int] = None,
    blind: bool = False,
    audio: bool = False,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    auto_tare: bool = True,
    show_arrows: bool = True,
    spawn: bool = False,
    no_viewer: bool = False,
    votes: int = 1,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
    telemetry_log_path: Optional[Path] = None,
    mode: str = "learn",
    frozen_eval: bool = False,
    explore: bool = False,
    min_touches: int = 3,
    max_touches: int = 5,
    require_both_fingers: bool = False,
    fuse_vlm: bool = True,
    game_mode: bool = False,
    record_verified: bool = False,
    operator_id: str = "",
    shift_id: str = "",
    challenger_path: Optional[Path | str] = None,
    frame_sources: Optional[Tuple] = None,
    clock: Optional[Callable[[], float]] = None,
    announcer: Optional[SpeechAnnouncer] = None,
    rrd_out: Optional[Path] = None,
    class_ood_caps: bool = True,
) -> int:
    """Run the live 100% Rerun Paper-Bag Blindfolded Tactile Challenge on real GEN4 hardware.

    ``challenger_path`` runs a second frozen model in shadow on every touch and shows it side by
    side with the primary model; the primary model alone drives the verdict and audio. A
    challenger that fails to load or predict is dropped with a warning and the run continues.
    ``frame_sources`` replaces ``_open_boards`` with already-open frame sources (recorded replay),
    ``clock`` replaces ``time.monotonic``, ``rrd_out`` saves the Rerun stream to a file instead
    of connecting to a viewer. ``class_ood_caps=False`` keeps only the global OOD threshold and
    the physics NOT_BREAD limits (drops the per-class Mahalanobis caps).
    """
    eval_tracker = None
    game = game_view = None
    if game_mode:
        if no_viewer or camera_index is not None:
            raise ValueError("--game requires Rerun and blind operation without --camera")
        if reset_online:
            raise ValueError("--game never resets saved learning state. Omit --reset-online.")
        from .game_session import GameSession
        from .rerun_ui import GameViewer
        blind, explore, mode = True, True, "eval"
    if frozen_eval:
        mode = "eval"
    run_mode = str(mode or "learn").strip().lower()
    if run_mode not in ("learn", "eval"):
        raise ValueError(f"Unsupported challenge mode {mode!r}; expected 'learn' or 'eval'.")
    is_eval_mode = (run_mode == "eval") or bool(frozen_eval) or bool(game_mode)
    if is_eval_mode and reset_online:
        raise ValueError("Frozen evaluation mode (--mode eval / --frozen-eval) never modifies online state. Omit --reset-online.")

    model_p = Path(model_path)
    state_p = Path(online_state_path)
    live_dir = Path(live_dataset_dir)

    if not model_p.exists():
        raise FileNotFoundError(
            f"Tactile model checkpoint not found: {model_p} "
            "(pass --model <path> to an existing TacNetV2 or TacNet91Hz .npz checkpoint; "
            "silent bootstrap fallback is disabled)"
        )
    try:
        primary = load_model_spec(model_p)
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable tactile model checkpoint '{model_p}': {exc}") from exc
    if primary.kind == "adapter" and not is_eval_mode:
        raise ValueError(f"Adapter model {model_p} runs frozen only; pass --frozen-eval.")
    backbone = primary.backbone
    primary_envelopes = bread_envelopes_for(primary, class_ood_caps=class_ood_caps)
    challenger = None
    challenger_envelopes = None
    compare_tracker: Optional[ComparisonTracker] = None
    if challenger_path is not None:
        try:
            challenger = load_model_spec(challenger_path)
            challenger_envelopes = bread_envelopes_for(challenger, class_ood_caps=class_ood_caps)
            compare_tracker = ComparisonTracker(primary.label, challenger.label)
            print(
                f"[COMPARE] Challenger {challenger.label} ({challenger.kind}, sha256 {challenger.sha256[:12]}) "
                f"runs in shadow; {primary.label} drives verdicts & audio."
            )
        except Exception as exc:
            print(f"[COMPARE] WARNING: challenger {challenger_path} failed to load ({exc}); running {primary.label} only.")
            challenger = None
    _clock = clock or time.monotonic

    adapter = OnlineRecursiveAdapter(backbone, shadow_mode=is_eval_mode)
    if is_eval_mode:
        online_status = "DISABLED (isolated frozen eval — no state load/save, zero adaptation updates)"
    elif reset_online:
        adapter.reset_online()
        if state_p.exists():
            try:
                state_p.unlink()
            except OSError:
                pass
        online_status = f"ENABLED (reset clean via --reset-online; state={state_p})"
        print("Reset Tier-1 online state (--reset-online).")
    elif state_p.exists():
        if adapter.load_state(state_p):
            online_status = (
                f"ENABLED (restored {adapter.online_updates} updates, "
                f"enrolled={adapter.enrolled_classes} from {state_p})"
            )
            print(
                f"Restored Tier-1 online state from {state_p} "
                f"({adapter.online_updates} updates, enrolled={adapter.enrolled_classes})"
            )
        else:
            rej_reason = adapter.last_rejection_reason or "incompatible checkpoint"
            online_status = f"ENABLED (ignored incompatible state {state_p}: {rej_reason}; clean start)"
            print(f"[challenge] Ignored incompatible online state {state_p}: {rej_reason} (starting clean with 0 updates)")
    else:
        online_status = f"ENABLED (clean start, 0 updates; state={state_p})"

    rr = None
    if not no_viewer:
        rr, _ = _import_rerun()

    workers: List[_BoardWorker] = []
    cam_worker: Optional[WebcamVisionWorker] = None
    announcer = announcer or SpeechAnnouncer(enabled=audio)
    state_dirty = False
    live_saved = 0

    try:
        if frame_sources is not None:
            workers, finger_specs, finger_binding, n_pts_by_name = frame_sources
        else:
            workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(ports, baud, calibrate)
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        for name, _ in finger_specs:
            coords, part_lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            print(f"  - {name}: {n_pts_by_name[name]} pts -> {part_lbl}")

        all_names = [n for n, _ in finger_specs]
        tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
        live_recorder = VisuoTactileDatasetRecorder(
            live_dir,
            task="paper_bag_live",
            finger_names=all_names,
            n_taxels=max(n_pts_by_name.values(), default=85),
        )
        live_saved = live_recorder.episode_count

        if camera_index is not None:
            resolved_vlm = load_gemini_model(DEFAULT_GEMINI_MODEL)
            api_key = load_gemini_api_key()
            cam_worker = WebcamVisionWorker(
                camera_index=camera_index,
                api_key=api_key,
                model=resolved_vlm,
                aruco_finger_map=build_aruco_finger_map(all_names),
            ).open()
            print(f"Webcam #{camera_index} active (blindfold auto-detect enabled; --blind={blind})")
        else:
            print("No webcam passed (--camera omitted) — 0% vision input (pure touch mode).")

        metrics_by_name: Dict[str, Dict[str, float]] = {}
        comparison_labels = (primary.label, challenger.label) if challenger is not None else None
        if rr is not None:
            if game_mode:
                game = GameSession(DEFAULT_CHALLENGE_LOG_DIR, adapter.class_names, EvaluationSessionTracker())
                game_view = GameViewer(rr, finger_specs, game, adapter.display_names, build_challenge_blueprint)
            else:
                if rrd_out is not None:
                    rr.init("paxini_paper_bag_challenge", spawn=False)
                    rr.save(str(rrd_out))
                else:
                    _connect_or_spawn_rerun(rr, "paxini_paper_bag_challenge", spawn=spawn, no_viewer=False)
                rr.send_blueprint(
                    build_challenge_blueprint(finger_specs, comparison_labels), make_active=True, make_default=True
                )
            rr.set_time("session_s", duration=0.0)

            # Static signal styles
            rr.log("challenge/signals/fz", rr.SeriesLines(colors=(68, 206, 188), names="Fz Normal (N)", widths=2.2), static=True)
            rr.log("challenge/signals/fxy", rr.SeriesLines(colors=(245, 180, 72), names="Fxy Shear (N)", widths=1.8), static=True)
            rr.log("challenge/signals/crackle", rr.SeriesLines(colors=(242, 78, 72), names="91Hz Crackle Spike", widths=1.6), static=True)
            rr.log("challenge/ood/distance", rr.SeriesLines(colors=(120, 175, 255), names="Mahalanobis OOD", widths=2.0), static=True)
            rr.log("challenge/ood/threshold", rr.SeriesLines(colors=(242, 78, 72), names="OOD Threshold", widths=1.2), static=True)
            rr.log("challenge/evolution/holdout_accuracy_pct", rr.SeriesLines(colors=(46, 204, 113), names="Holdout Accuracy (%)", widths=2.2), static=True)
            rr.log("challenge/evolution/online_updates", rr.SeriesLines(colors=(245, 180, 72), names="Online Updates", widths=1.8), static=True)

            for name, slug in finger_specs:
                coords = coords_by_name[name]
                rr.log(
                    f"sensor/{slug}/surface/shell",
                    rr.Points3D(positions=coords, colors=[(34, 72, 78)] * len(coords), radii=0.22),
                    static=True,
                )

        for name, slug in finger_specs:
            zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
            m = compute_contact_metrics(coords_by_name[name], 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name])
            metrics_by_name[name] = m
            if rr is not None:
                log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m, zero_pts, show_arrows=show_arrows)

        is_blind_now = True if (blind or cam_worker is None) else False
        for line in _format_startup_summary_lines(
            adapter,
            model_path=model_p,
            finger_specs=finger_specs,
            n_pts_by_name=n_pts_by_name,
            run_mode=run_mode,
            is_eval_mode=is_eval_mode,
            game_mode=game_mode,
            is_blind=is_blind_now,
            explore=explore,
            min_touches=min_touches,
            max_touches=max_touches,
            votes=max(1, int(votes)),
            online_status=online_status,
        ):
            print(line)
        latest_pred: Optional[BlindPrediction] = None
        latest_uncertain = False
        latest_not_bread = False
        latest_abstention_reasons: Tuple[str, ...] = ()
        latest_eff_ood_thr: Optional[float] = None
        latest_runner_up = ""
        latest_gap_pp = 0.0
        latest_faults: Tuple[str, ...] = ()
        latest_explore_status: Optional[ExplorationStatus] = None
        pending_pred: Optional[BlindPrediction] = None
        pending_not_bread = False
        pending_uncertain = False
        last_captured: Optional[_CapturedEpisode] = None
        last_exploration_caps: List[Tuple[_CapturedEpisode, str, str]] = []
        active_explore_caps: List[Tuple[_CapturedEpisode, str, str]] = []
        last_exploration_id = ""
        last_trial_elapsed_s = 0.0
        last_trial_touches = 1
        last_trial_retry = False
        last_feedback_applied = True
        voter = MultiTouchVoter(required_votes=votes)
        explorer = (
            ActiveExplorationSession(
                min_touches=min_touches,
                max_touches=max_touches,
                min_confidence=min_confidence,
                min_margin_pp=min_margin_pp,
            )
            if explore
            else None
        )
        eval_tracker = EvaluationSessionTracker() if is_eval_mode else None
        session_tag = time.strftime("%Y%m%d_%H%M%S")
        telem_path = (
            Path(telemetry_log_path)
            if telemetry_log_path is not None
            else DEFAULT_CHALLENGE_LOG_DIR / f"challenge_{run_mode}_{session_tag}.jsonl"
        )
        status_banner = (
            f"Active Exploration ready ({min_touches}–{max_touches} touches): squeeze & slide across the mystery object!"
            if explore
            else "Ready — squeeze any mystery object inside the paper bag!"
        )
        enroll_target_name: Optional[str] = None
        enroll_episodes: List[_CapturedEpisode] = []
        latest_cam_bgr: Optional[np.ndarray] = None
        latest_det: Optional[BreadVisionDetection] = None

        def _refresh_rerun_cards(t_sec: float) -> None:
            if rr is None:
                return
            rr.set_time("session_s", duration=t_sec)
            e_state = (enroll_target_name, len(enroll_episodes), 3) if enroll_target_name is not None else None
            rr.log(
                "challenge/reveal",
                rr.TextDocument(
                    _format_reveal_markdown(
                        latest_pred,
                        adapter.class_names,
                        adapter.display_names,
                        is_blind=(is_blind_now or blind),
                        status_banner=status_banner,
                        enroll_state=e_state,
                        pending_feedback=(last_captured is not None and pending_pred is not None and not last_feedback_applied),
                        is_uncertain=latest_uncertain,
                        is_not_bread=latest_not_bread,
                        abstention_reasons=latest_abstention_reasons,
                        effective_ood_threshold=latest_eff_ood_thr,
                        runner_up=latest_runner_up,
                        gap_pp=latest_gap_pp,
                        sensor_faults=latest_faults,
                        mode=run_mode,
                        exploration_status=latest_explore_status,
                        eval_summary=(eval_tracker.summary() if eval_tracker is not None else None),
                    ),
                    media_type="text/markdown",
                ),
            )
            rr.log(
                "challenge/telemetry",
                rr.TextDocument(
                    _format_telemetry_markdown(
                        adapter,
                        model_path=model_p,
                        online_state_path=state_p,
                        live_dataset_dir=live_dir,
                        live_saved=live_saved,
                        is_eval_mode=is_eval_mode,
                        online_status=online_status,
                    ),
                    media_type="text/markdown",
                ),
            )
            _log_evolution_curve(rr, adapter)
            if game_view:
                game_view.render(explorer, latest_pred, latest_faults)

        if rr is not None:
            if cam_worker is None:
                blind_img = _make_blind_canvas()
                rr.log("challenge/camera/frame", rr.Image(blind_img[:, :, ::-1]))
            _refresh_rerun_cards(0.0)

        print(f"\n=== Paper-Bag Blindfolded Tactile Challenge LIVE ({run_mode.upper()} MODE) ===")
        mode_desc = (
            f"Active Exploration ({min_touches}..{max_touches} touches + surface slide)"
            if explore
            else f"Votes: {voter.required_votes}"
        )
        print(
            f"Telemetry log: {telem_path} | {mode_desc} | "
            f"Certainty gate: conf>={min_confidence * 100:.0f}%, margin>={min_margin_pp:.0f}pp"
        )
        if is_eval_mode:
            print("Keys [FROZEN EVAL]: [Enter/y] Mark Correct | [1-9] Record True Class | [r] Reset Exploration | [q] Summary & Quit")
        else:
            print("Keys [LEARN]: [Enter/y] Confirm GOLD | [1-9] Correct (2x weight) | [n] 3-Touch New Object | [r] Reset | [u] Undo | [q] Quit")
        for i, cls_name in enumerate(adapter.class_names[:9]):
            print(f"  [{i + 1}] {adapter.display_names.get(cls_name, cls_name)} ({cls_name})")

        was_active: Dict[str, bool] = {n: False for n in all_names}
        ep_ts: List[float] = []
        ep_taxels: List[List[List[Tuple[int, int, int]]]] = []
        ep_wrench: List[List[Tuple[float, float, float]]] = []
        ep_metrics: List[List[Tuple[float, float, float]]] = []
        ep_kf_start: Optional[np.ndarray] = None
        ep_kf_peak: Optional[np.ndarray] = None
        ep_kf_peak_fz = 0.0
        in_contact = False
        hold_aborted = False
        contact_start_t = 0.0
        release_start_t: Optional[float] = None
        prev_fz_peak_running = 0.0
        prev_fz_val = 0.0
        last_cam_t = 0.0
        last_cam_seq = -1
        last_seqs = [-1] * len(workers)
        live_sample_seq = 0

        t0 = _clock()
        with _TerminalKeyReader() as key_reader:
            while True:
                now = _clock()
                t_now = now - t0

                # 1. Poll 1-key live feedback controls
                ch = key_reader.poll_key()
                if game_view:
                    action = game_view.poll()
                    if action == "closed":
                        print("[GAME] Viewer closed. Ending session.")
                        break
                    if ch in ("q", "Q"):
                        action = "stop"
                    if not game.dev:
                        if game.phase == "result" and ch in ("y", "Y", "\r", "\n"):
                            action = "yes"
                        elif game.phase in ("result", "choose") and ch and ch in "123456789" and int(ch)<=len(game.classes):
                            game.phase = "choose"
                            action = "pick_" + str(int(ch)-1)
                        ch = None
                    if action:
                        ch = None
                        directive = game.act(action)
                        if directive == "quit":
                            print("[GAME] Saved", game.path, flush=True)
                            break
                        if directive in ("start", "switch"):
                            in_contact = False
                            release_start_t = None
                            last_feedback_applied = True
                            latest_pred = pending_pred = last_captured = latest_explore_status = None
                            latest_uncertain = pending_uncertain = False
                            latest_not_bread = pending_not_bread = False
                            latest_abstention_reasons = ()
                            latest_eff_ood_thr = None
                            latest_runner_up, latest_gap_pp = "", 0.
                            active_explore_caps = []
                            last_exploration_caps = []
                            voter.reset()
                            explorer.start_new()
                            status_banner = "Ready for active exploration."
                        if game.phase == "scored" and directive == "change":
                            last_feedback_applied = True
                            announcer.chime("confirm")
                            # Factory continuous-training hook: persist verified GOLD episodes while keeping
                            # the live Game Mode model strictly frozen (no mid-shift weight drift).
                            if record_verified and action in ("yes", "submit") and game.choice is not None:
                                caps_to_save = last_exploration_caps or (
                                    [(last_captured, "center", "squeeze")] if last_captured is not None else []
                                )
                                if caps_to_save:
                                    live_sample_seq += 1
                                    was_corr = action == "submit"
                                    tag_pfx = shift_id or f"game_{session_tag}"
                                    sid_g = f"{tag_pfx}_r{game.round:03d}_{live_sample_seq:03d}"
                                    exp_tag = last_exploration_id or f"{sid_g}_exp01"
                                    for s_i, (c_item, c_reg, c_act) in enumerate(caps_to_save, start=1):
                                        _save_captured_episode(
                                            live_recorder,
                                            c_item,
                                            object_label=str(game.choice),
                                            sample_id=sid_g,
                                            trust_tier="GOLD",
                                            was_correction=was_corr,
                                            qa_code=adapter.qa_status_map.get(str(game.choice), "PASS"),
                                            extra_meta={
                                                "exploration_id": exp_tag,
                                                "step_index": s_i,
                                                "region": c_reg,
                                                "action_type": c_act,
                                                "operator_id": operator_id or os.environ.get("USER", "worker"),
                                                "shift_id": shift_id,
                                                "game_round": int(game.round),
                                            },
                                        )
                                    live_saved = live_recorder.episode_count
                                    print(
                                        f"  [FACTORY GOLD x{len(caps_to_save)}] Saved verified '{game.choice}' "
                                        f"(corr={was_corr}, total={live_saved}) -> {live_dir}",
                                        flush=True,
                                    )
                        print(f"[GAME] {action} -> {game.phase} | scored={len(game.tracker.records)}", flush=True)
                        _refresh_rerun_cards(t_now)
                if ch is not None:
                    if ch in ("q", "Q"):
                        print("\n[challenge] Exiting cleanly...")
                        break
                    elif ch in ("r", "R"):
                        voter.reset()
                        active_explore_caps = []
                        latest_explore_status = None
                        if explorer is not None:
                            new_eid = explorer.start_new()
                            status_banner = f"🔄 Started fresh exploration `{new_eid}` — touch & explore the new object!"
                        else:
                            status_banner = "🔄 Reset voting buffer — ready for next object!"
                        print(f"  [RESET] {status_banner}")
                        _refresh_rerun_cards(t_now)
                    elif ch in ("\r", "\n", "y", "Y"):
                        if last_captured is not None and pending_pred is not None and not last_feedback_applied:
                            if pending_not_bread or pending_pred.is_ood or pending_uncertain:
                                if pending_not_bread or pending_pred.is_ood:
                                    status_banner = (
                                        "🚫 Cannot confirm NOT BREAD as a bread label — press `1`-`9` to assign a real "
                                        "bread class, or `n` in learn mode to enroll a new material."
                                    )
                                else:
                                    status_banner = (
                                        "⚠️ Cannot auto-confirm UNCERTAIN — squeeze once more or press `1`-`9` to "
                                        "assign the true bread class."
                                    )
                                print(f"  [BLOCKED] {status_banner}")
                                announcer.chime("reject")
                                _refresh_rerun_cards(t_now)
                                continue
                            lbl = pending_pred.predicted_class
                            disp = adapter.display_names.get(lbl, lbl)
                            if is_eval_mode and eval_tracker is not None:
                                eval_tracker.record(
                                    true_label=lbl,
                                    predicted_label=lbl,
                                    confidence=pending_pred.confidence,
                                    recognition_time_s=last_trial_elapsed_s,
                                    n_touches=last_trial_touches,
                                    used_retry=last_trial_retry,
                                    is_uncertain=pending_uncertain,
                                    is_ood=False,
                                    exploration_id=last_exploration_id,
                                )
                                last_feedback_applied = True
                                if compare_tracker is not None:
                                    compare_tracker.label_last(lbl)
                                es = eval_tracker.summary()
                                status_banner = (
                                    f"🧪 Eval scored CORRECT (**{disp}**) · "
                                    f"Acc `{es['accuracy'] * 100:.1f}%` ({es['correct']}/{es['n_trials']})"
                                )
                                print(f"  [EVAL CORRECT] {disp} | Running Acc={es['accuracy'] * 100:.1f}% ({es['correct']}/{es['n_trials']})")
                                announcer.chime("confirm")
                                _refresh_rerun_cards(t_now)
                            else:
                                caps_to_apply = last_exploration_caps or [(last_captured, "center", "squeeze")]
                                n_upd = adapter.update_exploration(
                                    [c.tensors for c, _, _ in caps_to_apply],
                                    lbl,
                                    trust_tier="GOLD",
                                    was_correction=False,
                                )
                                if n_upd > 0:
                                    live_sample_seq += 1
                                    sid_live = f"live_{session_tag}_{live_sample_seq:03d}"
                                    exp_tag = last_exploration_id or f"{sid_live}_exp01"
                                    for s_i, (c_item, c_reg, c_act) in enumerate(caps_to_apply, start=1):
                                        _save_captured_episode(
                                            live_recorder,
                                            c_item,
                                            object_label=lbl,
                                            sample_id=sid_live,
                                            trust_tier="GOLD",
                                            was_correction=False,
                                            qa_code=adapter.qa_status_map.get(lbl, "PASS"),
                                            extra_meta={
                                                "exploration_id": exp_tag,
                                                "step_index": s_i,
                                                "region": c_reg,
                                                "action_type": c_act,
                                            },
                                        )
                                    live_saved = live_recorder.episode_count
                                    adapter.save_state(state_p)
                                    state_dirty = False
                                    last_feedback_applied = True
                                    status_banner = (
                                        f"✅ Confirmed GOLD ({n_upd} touch(es)): **{disp}** "
                                        f"(online updates: `{adapter.online_updates}`)"
                                    )
                                    print(f"  [GOLD CONFIRM x{n_upd}] {disp} -> saved & persisted ({state_p})")
                                    announcer.chime("confirm")
                                    _refresh_rerun_cards(t_now)
                    elif ch in "123456789":
                        idx = int(ch) - 1
                        cls_list = adapter.class_names
                        if idx < len(cls_list) and last_captured is not None and pending_pred is not None:
                            target_cls = cls_list[idx]
                            disp = adapter.display_names.get(target_cls, target_cls)
                            if is_eval_mode and eval_tracker is not None and not last_feedback_applied:
                                eff_ood_eval = bool(pending_pred.is_ood or pending_not_bread)
                                eff_abstained_eval = bool(eff_ood_eval or pending_uncertain)
                                if eff_ood_eval:
                                    eff_pred_lbl = "not_bread"
                                elif pending_uncertain:
                                    eff_pred_lbl = "uncertain"
                                else:
                                    eff_pred_lbl = pending_pred.predicted_class
                                eval_tracker.record(
                                    true_label=target_cls,
                                    predicted_label=eff_pred_lbl,
                                    confidence=pending_pred.confidence,
                                    recognition_time_s=last_trial_elapsed_s,
                                    n_touches=last_trial_touches,
                                    used_retry=last_trial_retry,
                                    is_uncertain=pending_uncertain,
                                    is_ood=eff_ood_eval,
                                    exploration_id=last_exploration_id,
                                )
                                last_feedback_applied = True
                                if compare_tracker is not None:
                                    compare_tracker.label_last(target_cls)
                                es = eval_tracker.summary()
                                tag_ok = "CORRECT" if (target_cls == eff_pred_lbl and not eff_abstained_eval) else "MISS"
                                status_banner = (
                                    f"🧪 Eval logged true=**{disp}** ({tag_ok}) · "
                                    f"Acc `{es['accuracy'] * 100:.1f}%` ({es['correct']}/{es['n_trials']})"
                                )
                                print(
                                    f"  [EVAL {tag_ok}] true={target_cls} pred={eff_pred_lbl} | "
                                    f"Running Acc={es['accuracy'] * 100:.1f}% F1={es['macro_f1'] * 100:.1f}%"
                                )
                                announcer.chime("confirm" if tag_ok == "CORRECT" else "correct")
                                _refresh_rerun_cards(t_now)
                            elif not is_eval_mode:
                                caps_to_apply = last_exploration_caps or [(last_captured, "center", "squeeze")]
                                n_upd = adapter.update_exploration(
                                    [c.tensors for c, _, _ in caps_to_apply],
                                    target_cls,
                                    trust_tier="GOLD",
                                    was_correction=True,
                                )
                                if n_upd > 0:
                                    live_sample_seq += 1
                                    sid_corr = f"corr_{session_tag}_{live_sample_seq:03d}"
                                    exp_tag = last_exploration_id or f"{sid_corr}_exp01"
                                    for s_i, (c_item, c_reg, c_act) in enumerate(caps_to_apply, start=1):
                                        _save_captured_episode(
                                            live_recorder,
                                            c_item,
                                            object_label=target_cls,
                                            sample_id=sid_corr,
                                            trust_tier="GOLD",
                                            was_correction=True,
                                            qa_code=adapter.qa_status_map.get(target_cls, "PASS"),
                                            extra_meta={
                                                "exploration_id": exp_tag,
                                                "step_index": s_i,
                                                "region": c_reg,
                                                "action_type": c_act,
                                            },
                                        )
                                    live_saved = live_recorder.episode_count
                                    adapter.save_state(state_p)
                                    state_dirty = False
                                    last_feedback_applied = True
                                    status_banner = (
                                        f"🔁 Corrected entire exploration (`{n_upd}` touch(es), `2×` weight) -> "
                                        f"**{disp}**! Model adapted in <5 ms."
                                    )
                                    print(f"  [GOLD CORRECTION 2x x{n_upd}] Corrected -> {disp} ({target_cls})")
                                    announcer.chime("correct")
                                    announcer.speak(f"Corrected to {disp}. Got it!")
                                    _refresh_rerun_cards(t_now)
                    elif ch in ("n", "N"):
                        if is_eval_mode:
                            status_banner = "🧪 Frozen Evaluation Mode — switch to `--mode learn` to enroll new objects."
                            print(f"  [EVAL] {status_banner}")
                            _refresh_rerun_cards(t_now)
                            continue
                        new_name = key_reader.read_line_blocking(
                            "\n[ENROLL] Enter new object name (3 touches to learn, blank to cancel): "
                        )
                        if new_name:
                            enroll_target_name = new_name
                            enroll_episodes = []
                            status_banner = f"✨ Enrolling **{new_name}** — squeeze & release 3 times!"
                            print(f"  [ENROLL] Squeeze & release '{new_name}' 3 times...")
                            announcer.chime("press")
                            announcer.speak(f"Ready to learn {new_name}. Squeeze it 3 times.")
                            _refresh_rerun_cards(t_now)
                        else:
                            enroll_target_name = None
                            enroll_episodes = []
                            status_banner = "Enrollment cancelled."
                            _refresh_rerun_cards(t_now)
                    elif ch in ("u", "U"):
                        if is_eval_mode:
                            status_banner = "🧪 Frozen Evaluation Mode — undo disabled."
                            _refresh_rerun_cards(t_now)
                            continue
                        if adapter.undo():
                            adapter.save_state(state_p)
                            state_dirty = False
                            status_banner = f"↩️ Undid last online update (remaining: `{adapter.online_updates}`)."
                            print(f"  [UNDO] Reverted last update (online_updates={adapter.online_updates})")
                            announcer.chime("undo")
                            _refresh_rerun_cards(t_now)
                        else:
                            status_banner = "Nothing to undo."
                            _refresh_rerun_cards(t_now)

                # 2. Stream camera + blindfold occlusion detection
                if cam_worker is not None and (now - last_cam_t) >= 0.04:
                    c_seq, c_bgr, _, c_det = cam_worker.snapshot()
                    if c_det is not None:
                        latest_det = c_det
                    if c_bgr is not None and c_seq != last_cam_seq:
                        latest_cam_bgr = c_bgr
                        occ, mean_l, std_l = detect_camera_occluded(c_bgr)
                        is_blind_now = bool(occ or blind)
                        annotated = annotate_camera_frame(
                            c_bgr,
                            is_blind=occ,
                            force_blind=blind,
                            mean_luma=mean_l,
                            std_luma=std_l,
                            vision_det=latest_det,
                        )
                        if rr is not None:
                            rr.set_time("session_s", duration=t_now)
                            rr.log("challenge/camera/frame", rr.Image(annotated[:, :, ::-1]))
                        last_cam_seq = c_seq
                        last_cam_t = now

                # 3. Poll real GEN4 hardware frames
                for w in workers:
                    if w.error is not None:
                        raise RuntimeError(
                            f"Paxini board {w.port} stopped streaming: {w.error}\n"
                            "Unplug & replug the Paxini USB cable for 2 seconds and retry."
                        )
                if any(getattr(w, "replay_exhausted", False) for w in workers):
                    print("\n[challenge] Recorded replay finished.")
                    break
                snaps = [w.snapshot() for w in workers]
                if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                    time.sleep(0.005)
                    continue
                last_seqs = [s[0] for s in snaps]

                if rr is not None:
                    rr.set_time("session_s", duration=t_now)

                currently_active: List[str] = []
                frame_forces: Dict[str, Tuple[float, float, float]] = {}
                frame_pts: Dict[str, List[Tuple[int, int, int]]] = {}
                tick_fz_sum = 0.0
                tick_fxy_sum = 0.0
                tick_active_count = 0

                if game and game.phase == "zeroing":
                    raw = {}
                    for name, (worker, mod) in finger_binding.items():
                        _, forces, dist = snaps[worker.board_idx]
                        raw[name] = (forces.get(mod, (0., 0., 0.)), dist.get(mod, []))
                    result = game.zero.sample(t_now, raw, any(w.snapshot_faults() for w in workers))
                    if result is not None:
                        game.phase = game.after_zero
                        game.quiet_since = None
                        game.message = result
                        if result == "OK":
                            tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
                            game.message = "Zero complete."
                            game_view.last_readings = None
                        print("[GAME] Zero:", result, flush=True)

                is_slide_step = (
                    explorer is not None
                    and enroll_target_name is None
                    and explorer.planned_step()[1] == "slide"
                )
                step_thr_n = min(threshold_n, 0.25) if is_slide_step else threshold_n

                for name, slug in finger_specs:
                    w, raw_mod = finger_binding[name]
                    _, forces, dist = snaps[w.board_idx]
                    rfx, rfy, rfz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                    pts = dist.get(raw_mod, [])
                    if game:
                        (rfx, rfy, rfz), pts = game.zero.apply(name, (rfx, rfy, rfz), pts)
                    fx, fy, fz = tare_tracker.apply(
                        name,
                        rfx,
                        rfy,
                        rfz,
                        t_now,
                        in_contact=(in_contact or hold_aborted or was_active[name]),
                    )
                    frame_forces[name] = (fx, fy, fz)
                    frame_pts[name] = pts
                    # Match strict collect-bag contact gating (relaxed=False) for squeezes,
                    # and allow gentler normal force during guided surface-slide steps.
                    is_active = is_fingertip_contact(
                        fz,
                        pts,
                        threshold_n=step_thr_n,
                        threshold_lsb=threshold_lsb,
                        holding=was_active[name],
                        relaxed=is_slide_step,
                    )
                    if is_active:
                        currently_active.append(name)
                        tick_fz_sum += fz
                        tick_fxy_sum += math.hypot(fx, fy)
                        tick_active_count += 1

                    # Always keep metrics fresh while in contact (prevents stale cross-squeeze
                    # area/kPa from inactive fingers leaking into ep_metrics).
                    if game and not game.dev and not is_active:
                        # Remove the last pressure footprint when the finger releases.
                        if was_active[name]:
                            idle = [(0, 0, 0)] * n_pts_by_name[name]
                            m = compute_contact_metrics(coords_by_name[name], 0., 0., 0., idle, len(idle))
                            metrics_by_name[name] = m
                            log_finger_frame(rr, slug, coords_by_name[name], normals_by_name[name], m,
                                             idle, show_arrows=show_arrows)
                    elif is_active or was_active[name] or in_contact:
                        m = compute_contact_metrics(coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name])
                        metrics_by_name[name] = m
                        if rr is not None and (is_active or was_active[name]):
                            log_finger_frame(
                                rr,
                                slug,
                                coords_by_name[name],
                                normals_by_name[name],
                                m,
                                pts,
                                show_arrows=show_arrows,
                            )
                    was_active[name] = is_active

                if game_view:
                    faults = tuple(sorted({f for w in workers for f in w.snapshot_faults()}))
                    game_view.meter(t_now, frame_forces, metrics_by_name)
                    if not game.dev:
                        latest_faults = faults
                        touching = bool(currently_active)
                        game.blocked = ", ".join(n.split("-")[0] for n in currently_active)
                        before = game.phase
                        allow = game.accepts(t_now, touching, bool(faults))
                        if before != game.phase:
                            print("[GAME]", game.phase, flush=True)
                        game_view.render(explorer, latest_pred, faults)
                        if not allow:
                            in_contact = False
                            hold_aborted = False
                            release_start_t = None
                            continue
                        if in_contact and t_now-contact_start_t >= 5.5:
                            game.message = "Contact too long (>= 5.5 s). Open hand and release all fingers before retrying."
                            game.arm()
                            in_contact = False
                            hold_aborted = False
                            release_start_t = None
                            ep_ts = []
                            ep_taxels = []
                            ep_wrench = []
                            ep_metrics = []
                            continue

                # Sustained-hold timeout guard (>= 5.5 s continuous contact):
                # Never zero-tare a loaded fingertip (latching bread force as zero).
                # Abort the touch and prompt the operator to open their hand and fully release
                # all fingers before rearming.
                if in_contact and currently_active and (t_now - contact_start_t) >= 5.5:
                    if not hold_aborted:
                        hold_aborted = True
                        ep_ts = []
                        ep_taxels = []
                        ep_wrench = []
                        ep_metrics = []
                        ep_kf_start = None
                        ep_kf_peak = None
                        ep_kf_peak_fz = 0.0
                        status_banner = (
                            "✋ Contact held too long (>= 5.5 s) — touch aborted. "
                            "Open hand and fully release all fingers before retrying."
                        )
                        print(
                            "\n  [ABORT] Contact held >= 5.5 s — touch aborted. "
                            "Open hand and fully release all fingers before retrying.",
                            flush=True,
                        )
                        announcer.chime("reject")
                        _refresh_rerun_cards(t_now)

                if cam_worker is not None:
                    cam_worker.set_touch_active(bool(currently_active))

                if currently_active:
                    release_start_t = None
                    mean_fz = tick_fz_sum / max(1, tick_active_count)
                    mean_fxy = tick_fxy_sum / max(1, tick_active_count)

                    if not in_contact:
                        ep_ts = []
                        ep_taxels = []
                        ep_wrench = []
                        ep_metrics = []
                        ep_kf_start = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                        ep_kf_peak = ep_kf_start
                        ep_kf_peak_fz = 0.0
                        prev_fz_peak_running = 0.0
                        prev_fz_val = mean_fz
                        in_contact = True
                        hold_aborted = False
                        contact_start_t = t_now

                    # Loading-phase micro-fracture visual spike indicator (strictly while rising near running peak)
                    crackle_spike = 0.0
                    if not hold_aborted:
                        if mean_fz >= prev_fz_peak_running:
                            prev_fz_peak_running = mean_fz
                        elif prev_fz_val > mean_fz and (prev_fz_val - mean_fz) >= 0.08 and mean_fz >= 0.65 * prev_fz_peak_running:
                            crackle_spike = float(prev_fz_val - mean_fz) * 4.0
                        prev_fz_val = mean_fz

                    if rr is not None:
                        rr.log("challenge/signals/fz", rr.Scalars(mean_fz))
                        rr.log("challenge/signals/fxy", rr.Scalars(mean_fxy))
                        rr.log("challenge/signals/crackle", rr.Scalars(crackle_spike))

                    if (not hold_aborted) and (t_now - contact_start_t) <= 4.5:
                        row_tax: List[List[Tuple[int, int, int]]] = []
                        row_wr: List[Tuple[float, float, float]] = []
                        row_met: List[Tuple[float, float, float]] = []
                        tick_max_fz = 0.0
                        for name in all_names:
                            fx, fy, fz = frame_forces[name]
                            pts = frame_pts[name]
                            m = metrics_by_name[name]
                            row_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
                            row_wr.append((float(fx), float(fy), float(fz)))
                            row_met.append((float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"])))
                            if fz > tick_max_fz:
                                tick_max_fz = float(fz)
                        ep_ts.append(t_now)
                        ep_taxels.append(row_tax)
                        ep_wrench.append(row_wr)
                        ep_metrics.append(row_met)
                        if tick_max_fz > ep_kf_peak_fz and latest_cam_bgr is not None:
                            ep_kf_peak_fz = tick_max_fz
                            ep_kf_peak = latest_cam_bgr.copy()

                elif in_contact:
                    if release_start_t is None:
                        release_start_t = t_now
                        continue
                    if (t_now - release_start_t) < 0.12:
                        continue
                    in_contact = False
                    release_start_t = None

                    if hold_aborted:
                        hold_aborted = False
                        status_banner = "🖐️ Hand released — ready for next squeeze."
                        print("  [READY] Hand released — ready for next squeeze.", flush=True)
                        _refresh_rerun_cards(t_now)
                        continue

                    if len(ep_ts) < 5:
                        if game and not game.dev:
                            game.message = "Touch too short. Try again."
                        continue

                    ep = extract_episode_tensors(
                        ep_ts,
                        ep_taxels,
                        ep_wrench,
                        ep_metrics,
                        finger_names=all_names,
                    )
                    guard = evaluate_bag_entry_guard(
                        ep,
                        min_duration_s=0.28,
                        min_peak_fz_n=max(0.60, threshold_n),
                        min_active_taxels=2,
                        min_active_fingers=(2 if (require_both_fingers and len(all_names) >= 2) else 1),
                        action_type=("slide" if is_slide_step else "squeeze"),
                    )
                    if not guard.accepted:
                        if game and not game.dev:
                            game.message = "Retry this touch. " + guard.reason
                        status_banner = f"⛔ Bag-Entry Guard ignored brush: {guard.reason}"
                        print(f"  [BAG GUARD] Ignored: {guard.reason}")
                        announcer.chime("reject")
                        _refresh_rerun_cards(t_now)
                        continue

                    kf_rel = latest_cam_bgr.copy() if latest_cam_bgr is not None else None
                    cap = _CapturedEpisode(
                        timestamps_s=ep_ts,
                        taxels_seq=ep_taxels,
                        wrench_seq=ep_wrench,
                        metrics_seq=ep_metrics,
                        keyframes_bgr={"start": ep_kf_start, "peak": ep_kf_peak, "release": kf_rel},
                        tensors=ep,
                    )

                    # Mode A: Live 3-Touch New Object Enrollment
                    if enroll_target_name is not None:
                        enroll_episodes.append(cap)
                        n_done = len(enroll_episodes)
                        if n_done < 3:
                            status_banner = f"✨ Enrolled touch `{n_done}/3` for **{enroll_target_name}** — squeeze {3 - n_done} more time(s)!"
                            print(f"  [ENROLL] {enroll_target_name}: {n_done}/3 touches captured")
                            announcer.chime("accept")
                            announcer.speak(f"Touch {n_done} of 3 recorded.")
                        else:
                            res = adapter.enroll_new_class(
                                enroll_target_name,
                                [c.tensors for c in enroll_episodes],
                                display_name=enroll_target_name,
                            )
                            enr_slug = str(res["label"])
                            enr_disp = str(res["display_name"])
                            enr_sid = f"enroll_{enr_slug}_{time.strftime('%H%M%S')}"
                            for c_item in enroll_episodes:
                                _save_captured_episode(
                                    live_recorder,
                                    c_item,
                                    object_label=enr_slug,
                                    sample_id=enr_sid,
                                    trust_tier="GOLD",
                                    was_correction=False,
                                    qa_code="PASS",
                                    extra_meta={"enrolled_live": True},
                                )
                            live_saved = live_recorder.episode_count
                            adapter.save_state(state_p)
                            state_dirty = False
                            status_banner = f"🎉 Learned **{enr_disp}** in 3 touches! Squeeze it again to test."
                            print(f"  [ENROLLED] Learned '{enr_disp}' ({enr_slug}) in 3 touches!")
                            announcer.chime("enroll")
                            announcer.speak(f"Learned {enr_disp} in 3 touches!")
                            enroll_target_name = None
                            enroll_episodes = []
                        _refresh_rerun_cards(t_now)
                        continue

                    # Mode B: Blindfolded Tactile Classification (Active Exploration or Multi-Touch / Single-Touch)
                    raw_pred = adapter.predict_frozen(ep) if is_eval_mode else adapter.predict(ep)
                    if challenger is not None:
                        try:
                            cap.challenger_pred = challenger.backbone.predict(ep)
                        except Exception as exc:
                            print(f"  [COMPARE] WARNING: challenger predict failed ({exc}); dropping challenger.")
                            challenger = None
                    latest_faults = tuple(sorted({f for w in workers for f in w.snapshot_faults()}))

                    if explorer is not None:
                        p_reg, p_act, _ = explorer.planned_step()
                        exp_status = explorer.add_observation(
                            ep,
                            raw_pred,
                            timestamp_s=t_now,
                            region=p_reg,
                            action_type=p_act,
                            display_names=adapter.display_names,
                            qa_status_map=adapter.qa_status_map,
                        )
                        active_explore_caps.append((cap, p_reg, p_act))
                        latest_explore_status = exp_status
                        if game and not game.dev:
                            game.touch_count = exp_status.n_touches
                            game.message = ""
                        if not exp_status.is_complete:
                            interim_areas = [
                                float(np.max(np.asarray(c_item.metrics_seq, dtype=np.float64)[:, :, 0]))
                                for c_item, _, _ in active_explore_caps
                                if c_item.metrics_seq
                            ]
                            interim_area = float(np.mean(interim_areas)) if interim_areas else None
                            interim_abst = evaluate_bread_abstention(
                                exp_status.fused_prediction,
                                envelopes=primary_envelopes,
                                min_confidence=min_confidence,
                                min_margin_pp=min_margin_pp,
                                peak_area_mm2=interim_area,
                            )
                            interim_abstained = bool(
                                interim_abst.is_not_bread
                                or exp_status.fused_prediction.is_ood
                                or interim_abst.is_uncertain
                            )
                            # Clear any unconfirmed pending feedback from the previous trial as soon as a new
                            # trial's interim touch arrives so Enter/y and 1-9 never cross-wire trials.
                            pending_pred = None
                            pending_not_bread = False
                            pending_uncertain = False
                            last_captured = None
                            last_exploration_caps = []
                            last_feedback_applied = True
                            latest_pred = exp_status.fused_prediction
                            latest_not_bread = interim_abst.is_not_bread
                            latest_uncertain = interim_abst.is_uncertain
                            latest_abstention_reasons = interim_abst.reasons
                            latest_eff_ood_thr = interim_abst.effective_ood_threshold
                            latest_runner_up = interim_abst.runner_up
                            latest_gap_pp = interim_abst.gap_pp
                            status_banner = exp_status.next_prompt
                            if interim_abst.is_not_bread or exp_status.fused_prediction.is_ood:
                                print(
                                    f"\n  [EXPLORE {exp_status.exploration_id} · {exp_status.n_touches}/{exp_status.min_touches}] "
                                    f"step=({p_reg}/{p_act}) -> interim NOT BREAD (outside bread tactile envelope)"
                                )
                            elif interim_abst.is_uncertain:
                                print(
                                    f"\n  [EXPLORE {exp_status.exploration_id} · {exp_status.n_touches}/{exp_status.min_touches}] "
                                    f"step=({p_reg}/{p_act}) -> interim UNCERTAIN (ambiguous touch)"
                                )
                            else:
                                print(
                                    f"\n  [EXPLORE {exp_status.exploration_id} · {exp_status.n_touches}/{exp_status.min_touches}] "
                                    f"step=({p_reg}/{p_act}) -> interim {exp_status.fused_prediction.display_name} "
                                    f"({exp_status.fused_prediction.confidence * 100:.1f}%, gap={exp_status.gap_pp:.1f}pp)"
                                )
                            print(f"           >> {exp_status.next_prompt}")
                            announcer.chime("warn" if (exp_status.needs_more_exploration or interim_abstained) else "accept")
                            if exp_status.needs_more_exploration:
                                announcer.speak(
                                    "Confidence low. Please slide across the surface."
                                    if exp_status.next_action == "slide"
                                    else "Confidence low. Touch one more fresh edge."
                                )
                            if rr is not None:
                                rr.set_time("session_s", duration=t_now)
                                _log_probability_bars(
                                    rr,
                                    exp_status.fused_prediction,
                                    adapter.class_names,
                                    effective_ood_threshold=interim_abst.effective_ood_threshold,
                                    abstained=interim_abstained,
                                )
                            _refresh_rerun_cards(t_now)
                            continue

                        pred = exp_status.fused_prediction
                        v_req = exp_status.n_touches
                        last_exploration_caps = list(active_explore_caps)
                        last_exploration_id = exp_status.exploration_id
                        last_trial_elapsed_s = exp_status.elapsed_s
                        last_trial_touches = exp_status.n_touches
                        last_trial_retry = exp_status.used_retry
                        active_explore_caps = []
                        explorer.start_new()
                    else:
                        voted_pred, v_done, v_req = voter.push(
                            raw_pred,
                            display_names=adapter.display_names,
                            qa_status_map=adapter.qa_status_map,
                        )
                        active_explore_caps.append((cap, f"touch_{v_done}", "squeeze"))
                        if voted_pred is None:
                            vote_area = (
                                float(np.max(np.asarray(cap.metrics_seq, dtype=np.float64)[:, :, 0]))
                                if cap.metrics_seq
                                else None
                            )
                            vote_abst = evaluate_bread_abstention(
                                raw_pred,
                                envelopes=primary_envelopes,
                                min_confidence=min_confidence,
                                min_margin_pp=min_margin_pp,
                                peak_area_mm2=vote_area,
                            )
                            vote_abstained = bool(vote_abst.is_not_bread or raw_pred.is_ood or vote_abst.is_uncertain)
                            # Clear any unconfirmed pending feedback from the previous trial as soon as a new
                            # vote trial's interim touch arrives so Enter/y and 1-9 never cross-wire trials.
                            pending_pred = None
                            pending_not_bread = False
                            pending_uncertain = False
                            last_captured = None
                            last_exploration_caps = []
                            last_feedback_applied = True
                            latest_pred = raw_pred
                            latest_not_bread = vote_abst.is_not_bread
                            latest_uncertain = vote_abst.is_uncertain
                            latest_abstention_reasons = vote_abst.reasons
                            latest_eff_ood_thr = vote_abst.effective_ood_threshold
                            latest_runner_up = vote_abst.runner_up
                            latest_gap_pp = vote_abst.gap_pp
                            if vote_abst.is_not_bread or raw_pred.is_ood:
                                status_banner = f"🗳️ Multi-touch vote `{v_done}/{v_req}` captured (outside bread envelope) — squeeze again!"
                                print(
                                    f"\n  [VOTE {v_done}/{v_req}] NOT BREAD (outside bread envelope) "
                                    f"| peakFz={ep.peak_fz_n:.2f}N | squeeze {v_req - v_done} more time(s)"
                                )
                            elif vote_abst.is_uncertain:
                                status_banner = f"🗳️ Multi-touch vote `{v_done}/{v_req}` captured (ambiguous touch) — squeeze again!"
                                print(
                                    f"\n  [VOTE {v_done}/{v_req}] UNCERTAIN (ambiguous touch) "
                                    f"| peakFz={ep.peak_fz_n:.2f}N | squeeze {v_req - v_done} more time(s)"
                                )
                            else:
                                status_banner = (
                                    f"🗳️ Multi-touch vote `{v_done}/{v_req}` captured "
                                    f"(latest: **{raw_pred.display_name}** `{raw_pred.confidence * 100:.0f}%`) — squeeze again!"
                                )
                                print(
                                    f"\n  [VOTE {v_done}/{v_req}] {raw_pred.display_name} ({raw_pred.confidence * 100:.1f}%) "
                                    f"| peakFz={ep.peak_fz_n:.2f}N | squeeze {v_req - v_done} more time(s)"
                                )
                            announcer.chime("warn" if vote_abstained else "accept")
                            if rr is not None:
                                rr.set_time("session_s", duration=t_now)
                                _log_probability_bars(
                                    rr,
                                    raw_pred,
                                    adapter.class_names,
                                    effective_ood_threshold=vote_abst.effective_ood_threshold,
                                    abstained=vote_abstained,
                                )
                            _refresh_rerun_cards(t_now)
                            continue
                        pred = voted_pred
                        last_exploration_caps = list(active_explore_caps)
                        last_exploration_id = f"vote_{session_tag}_{live_sample_seq + 1:03d}"
                        last_trial_elapsed_s = ep.duration_s
                        last_trial_touches = v_req
                        last_trial_retry = False
                        active_explore_caps = []

                    # Optional open-air Gemini VLM + PaXini GEN4 fusion (0% vision when --blind or occluded)
                    vlm_fusion_banner = ""
                    camera_fooled = False
                    if (
                        fuse_vlm
                        and cam_worker is not None
                        and not blind
                        and not is_blind_now
                        and latest_det is not None
                        and str(latest_det.source).startswith("gemini")
                        and (time.monotonic() - float(latest_det.timestamp_s)) <= 6.0
                    ):
                        matched_v_cls = match_vision_to_class(latest_det, adapter.class_names, adapter.display_names)
                        pred, vlm_fusion_banner, camera_fooled = fuse_vision_tactile_prediction(
                            pred,
                            vision_has_bread=bool(latest_det.has_bread),
                            vision_bread_type=str(latest_det.bread_type or ""),
                            vision_confidence=float(latest_det.confidence),
                            matched_vision_class=matched_v_cls,
                            display_names=adapter.display_names,
                            qa_status_map=adapter.qa_status_map,
                            spoken_templates=adapter.spoken_templates,
                        )

                    cap_areas = [
                        float(np.max(np.asarray(c_item.metrics_seq, dtype=np.float64)[:, :, 0]))
                        for c_item, _, _ in last_exploration_caps
                        if c_item.metrics_seq
                    ]
                    if cap_areas:
                        ep_max_area: Optional[float] = float(np.mean(cap_areas))
                    elif ep_metrics:
                        ep_max_area = float(np.max(np.asarray(ep_metrics, dtype=np.float64)[:, :, 0]))
                    else:
                        ep_max_area = None
                    abstention = evaluate_bread_abstention(
                        pred,
                        envelopes=primary_envelopes,
                        min_confidence=min_confidence,
                        min_margin_pp=min_margin_pp,
                        peak_area_mm2=ep_max_area,
                    )
                    is_not_bread = abstention.is_not_bread
                    is_uncertain = abstention.is_uncertain
                    runner_up = abstention.runner_up
                    gap_pp = abstention.gap_pp
                    latest_pred = pred
                    latest_not_bread = is_not_bread
                    latest_uncertain = is_uncertain
                    latest_abstention_reasons = abstention.reasons
                    latest_eff_ood_thr = abstention.effective_ood_threshold
                    latest_runner_up = runner_up
                    latest_gap_pp = gap_pp
                    pending_pred = pred
                    pending_not_bread = is_not_bread
                    pending_uncertain = is_uncertain
                    last_captured = cap
                    last_feedback_applied = False
                    compare_extra: Optional[Dict[str, object]] = None
                    ch_preds = (
                        [c.challenger_pred for c, _, _ in last_exploration_caps if c.challenger_pred is not None]
                        if challenger is not None and compare_tracker is not None
                        else []
                    )
                    if ch_preds:
                        ch_pred = fuse_trial_predictions(ch_preds, challenger.backbone)
                        ch_abst = evaluate_bread_abstention(
                            ch_pred,
                            min_confidence=min_confidence,
                            min_margin_pp=min_margin_pp,
                            peak_area_mm2=ep_max_area,
                            envelopes=challenger_envelopes,
                        )
                        p_verdict = verdict_of(pred, abstention)
                        c_verdict = verdict_of(ch_pred, ch_abst)
                        compare_tracker.record(p_verdict, c_verdict)
                        cmp_sum = compare_tracker.summary()
                        compare_extra = {
                            "compare": {
                                "primary_label": primary.label,
                                "primary_verdict": p_verdict,
                                "challenger_label": challenger.label,
                                "challenger_verdict": c_verdict,
                                "challenger_top": ch_pred.predicted_class,
                                "challenger_confidence_pct": round(float(ch_pred.confidence) * 100.0, 2),
                                "challenger_probabilities_pct": {
                                    k: round(float(v) * 100.0, 2) for k, v in ch_pred.probabilities.items()
                                },
                                "agree": p_verdict == c_verdict,
                            }
                        }
                        print(
                            f"  [COMPARE] {primary.label}={p_verdict} ({pred.confidence * 100:.0f}%) | "
                            f"{challenger.label}={c_verdict} ({ch_pred.confidence * 100:.0f}%) | "
                            f"{'AGREE' if p_verdict == c_verdict else 'DISAGREE'} "
                            f"({cmp_sum['agree']}/{cmp_sum['trials']})"
                        )
                        if rr is not None:
                            rr.set_time("session_s", duration=t_now)
                            log_model_comparison(
                                rr,
                                format_model_comparison_markdown(
                                    [
                                        (primary.label, p_verdict, pred.display_name, pred.confidence, pred.qa_status),
                                        (challenger.label, c_verdict, ch_pred.display_name, ch_pred.confidence, ch_pred.qa_status),
                                    ],
                                    agree=p_verdict == c_verdict,
                                    summary=cmp_sum,
                                ),
                                [float(ch_pred.probabilities.get(c, 0.0)) * 100.0 for c in adapter.class_names],
                            )
                    if game and not game.dev:
                        game.reveal(
                            pred,
                            last_exploration_id,
                            last_trial_touches,
                            last_trial_elapsed_s,
                            last_trial_retry,
                            is_uncertain,
                            is_not_bread=(is_not_bread or pred.is_ood),
                        )

                    t_row = _append_challenge_telemetry_jsonl(
                        telem_path,
                        session_s=t_now,
                        pred=pred,
                        is_uncertain=is_uncertain,
                        is_not_bread=is_not_bread,
                        abstention_reasons=abstention.reasons,
                        class_ood_threshold=abstention.effective_ood_threshold,
                        runner_up=runner_up,
                        gap_pp=gap_pp,
                        finger_names=all_names,
                        ep_wrench=ep_wrench,
                        ep_metrics=ep_metrics,
                        sensor_faults=latest_faults,
                        vote_count=v_req,
                        extra=compare_extra,
                    )

                    # Cross-modal SILVER auto-verification ONLY in Learning Mode when camera is live & NOT blind
                    silver_applied = False
                    if (
                        not is_eval_mode
                        and cam_worker is not None
                        and not is_blind_now
                        and not blind
                        and latest_det is not None
                    ):
                        vis_cls = match_vision_to_class(latest_det, adapter.class_names, adapter.display_names)
                        if (
                            vis_cls is not None
                            and vis_cls == pred.predicted_class
                            and pred.confidence >= 0.85
                            and not pred.is_ood
                            and not is_not_bread
                            and not is_uncertain
                        ):
                            if adapter.update(ep, vis_cls, trust_tier="SILVER", was_correction=False):
                                live_sample_seq += 1
                                _save_captured_episode(
                                    live_recorder,
                                    cap,
                                    object_label=vis_cls,
                                    sample_id=f"silver_{session_tag}_{live_sample_seq:03d}",
                                    trust_tier="SILVER",
                                    was_correction=False,
                                    qa_code=adapter.qa_status_map.get(vis_cls, "PASS"),
                                    extra_meta={"vision_label": latest_det.bread_type},
                                )
                                live_saved = live_recorder.episode_count
                                adapter.save_state(state_p)
                                state_dirty = False
                                last_feedback_applied = True
                                silver_applied = True

                    public_reasons_str = "; ".join(format_public_abstention_reasons(abstention.reasons))
                    is_abstained_reveal = bool(is_not_bread or pred.is_ood or is_uncertain)
                    if camera_fooled and vlm_fusion_banner:
                        status_banner = vlm_fusion_banner
                    elif silver_applied:
                        status_banner = (
                            f"🥈 Cross-modal **SILVER** auto-verified (`{pred.display_name}` agreed with Vision, "
                            f"weight `0.7`)"
                        )
                    elif is_not_bread or pred.is_ood:
                        status_banner = (
                            f"🚫 **NOT BREAD** — contact outside bread envelope (`{public_reasons_str}`). "
                            "Squeeze bread or press `n` in learn mode to enroll a new material."
                        )
                    elif is_uncertain:
                        status_banner = (
                            f"⚠️ **UNCERTAIN** — touch is ambiguous (`{public_reasons_str}`). "
                            "Squeeze once more or press `1`-`9` to teach."
                        )
                    elif vlm_fusion_banner:
                        status_banner = vlm_fusion_banner
                    else:
                        status_banner = (
                            f"Revealed **{pred.display_name}** (`{pred.confidence * 100:.1f}%`, margin `{gap_pp:.1f} pp`) — "
                            "press `Enter`/`y` to confirm or `1`-`9` to correct."
                        )

                    fault_note = f" | FAULT_MASKED={','.join(latest_faults)}" if latest_faults else ""
                    f_diag = " ".join(
                        f"{k.split('-')[0]}={v:.1f}N/{t_row['per_finger_max_area_mm2'].get(k, 0):.0f}mm2"
                        for k, v in dict(t_row["per_finger_peak_fz_n"]).items()
                    )
                    qa_label = (
                        "NOT_BREAD"
                        if is_not_bread
                        else ("UNCERTAIN" if is_uncertain else ("STALE_REJECT" if pred.qa_status == "REJECT" else ("FRESH_PASS" if pred.qa_status == "PASS" else pred.qa_status)))
                    )
                    class_ood_shown = float(pred.summary.get("predicted_class_ood_distance", pred.ood_distance))
                    if is_not_bread or pred.is_ood:
                        print(
                            f"\n  [ABSTAIN · NOT BREAD t={t_now:6.2f}s] NOT BREAD (no bread detected; "
                            f"ABSTENTION=NOT_BREAD, OOD={pred.ood_distance:.2f}/{pred.ood_threshold:.2f}, "
                            f"reasons={public_reasons_str}, src={pred.source}){fault_note}"
                        )
                    elif is_uncertain:
                        print(
                            f"\n  [ABSTAIN · UNCERTAIN t={t_now:6.2f}s] UNCERTAIN — Squeeze Once More "
                            f"(ABSTENTION=UNCERTAIN, OOD={pred.ood_distance:.2f}/{pred.ood_threshold:.2f}, "
                            f"reasons={public_reasons_str}, src={pred.source}){fault_note}"
                        )
                    else:
                        print(
                            f"\n  [REVEAL t={t_now:6.2f}s] {pred.display_name} ({pred.confidence * 100:.1f}%, "
                            f"gap={gap_pp:.1f}pp vs {runner_up}, BREAD_QA={qa_label}, "
                            f"OOD={class_ood_shown:.2f}/{abstention.effective_ood_threshold:.2f}, "
                            f"src={pred.source}){fault_note}"
                        )
                    hyst_diag = (
                        f"hyst={pred.summary.get('hysteresis_pct', 0) / 100.0:.2f}"
                        if is_abstained_reveal
                        else f"hyst={pred.summary.get('hysteresis_pct', 0):.0f}%"
                    )
                    print(
                        f"           [{f_diag}] comp={pred.summary.get('compliance_mm2_per_n', 0):.1f} "
                        f"mu={pred.summary.get('shear_ratio_mu', 0):.2f} {hyst_diag} "
                        f"crk={pred.summary.get('crackle_drops', 0):.1f}"
                    )
                    if is_not_bread or pred.is_ood:
                        spoken_line = "Not bread. Contact outside bread tactile envelope."
                    elif is_uncertain:
                        spoken_line = "Uncertain touch. Please squeeze once more."
                    else:
                        spoken_line = pred.spoken_text
                    if game and not game.dev and is_abstained_reveal:
                        spoken_line = "Not bread. Please check the object." if (is_not_bread or pred.is_ood) else "Uncertain. Please check the result."
                    print(f'           "{spoken_line}"')
                    if silver_applied:
                        print(f"           [SILVER AUTO-VERIFIED] Agreed with Vision ({latest_det.bread_type if latest_det else ''})")

                    cue = "warn" if is_abstained_reveal else ("reject" if pred.qa_status in ("REJECT", "DECOY") else "pass")
                    announcer.chime(cue)
                    announcer.speak(spoken_line)

                    if rr is not None:
                        rr.set_time("session_s", duration=t_now)
                        _log_probability_bars(
                            rr,
                            pred,
                            adapter.class_names,
                            effective_ood_threshold=abstention.effective_ood_threshold,
                            abstained=is_abstained_reveal,
                        )
                    _refresh_rerun_cards(t_now)

    except KeyboardInterrupt:
        print("\n[challenge] Interrupted by user.")
    finally:
        if compare_tracker is not None and compare_tracker.rows:
            cs = compare_tracker.summary()
            print(
                f"\n=== {compare_tracker.primary_label} vs {compare_tracker.challenger_label} === "
                f"trials={cs['trials']} agree={cs['agree']} labelled={cs['labelled']} "
                f"primary_correct={cs['primary_correct']} challenger_correct={cs['challenger_correct']}"
            )
        if eval_tracker is not None and eval_tracker.records:
            es = eval_tracker.summary()
            print("\n=== Frozen Evaluation Summary ===")
            print(
                f"Trials: {es['n_trials']} | Accuracy: {es['accuracy'] * 100:.1f}% ({es['correct']}/{es['n_trials']}) | "
                f"Macro-F1: {es['macro_f1'] * 100:.1f}% | Mean Time: {es['mean_recognition_time_s']:.2f}s | "
                f"Mean Touches: {es['mean_touches']:.2f} | Retry Rate: {es['retry_rate'] * 100:.1f}%"
            )
            for cls_k, row_c in dict(es["per_class"]).items():
                print(
                    f"  {cls_k:18s}: {row_c['correct']:2d}/{row_c['total']:2d} "
                    f"(recall={row_c['recall'] * 100:5.1f}%, F1={row_c['f1'] * 100:5.1f}%)"
                )
        if not is_eval_mode and (state_dirty or adapter.online_updates > 0):
            try:
                adapter.save_state(state_p)
                print(f"[challenge] Saved online state -> {state_p}")
            except Exception:
                pass
        announcer.close()
        if cam_worker is not None:
            cam_worker.close()
        for w in workers:
            w.close()
        if game_view:
            if game.phase != "stopped" and game.act("stop") == "error":
                print("[GAME] Could not save final status.")
            game_view.close()
        elif rr is not None:
            try:
                if hasattr(rr, "disconnect"):
                    rr.disconnect()
            except Exception:
                pass
    return 0
