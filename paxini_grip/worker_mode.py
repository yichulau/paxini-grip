"""Dedicated hands-free Rerun Worker Mode (Section 10) for real PaXini GEN4 gloves.

Everyday flow (gloved hands, almost no keyboard / mouse):

    Plug in glove -> double-click ``Paxini Grip.app`` -> hold hand open (auto calibration)
    -> scan / select batch once -> pinch & release bread, repeat.

- 100% Rerun UI (``paxini_grip.rerun_ui.WorkerRerunHud``): large localised instructions
  (``en`` / ``zh`` / ``ms`` / ``id``), colour-coded glove / calibration / sync badges, current
  product / batch / task progress, accepted / rejected / today's counts and the live
  per-fingertip taxel panels. Technical telemetry lives only in ``--admin-diagnostics``.
- Hands-free progression: contact / release events from the canonical
  :func:`paxini_grip.voxel_map.is_fingertip_contact` detector drive the
  :class:`paxini_grip.worker_hardware.SafeCalibrationManager` prompts and the
  :class:`paxini_grip.batch_collection.BatchCollectionSession` specimen counter.
- Real hardware only: frames come exclusively from ``tactile_mapper._BoardWorker``
  (single ``stream_auto_push_resilient`` gateway). Unit tests drive
  :class:`WorkerModeController` with synthetic ``HardwareFrameSample`` objects; the live
  runner has no synthetic / demo data path.
- Hands-free offline spoken guidance (:class:`paxini_grip.voice_guidance.SpokenGuidance`,
  macOS ``say`` + auto-detected voice such as ``Damayanti`` for Bahasa Indonesia) speaks one
  current instruction at a time; earcons + the big on-screen text remain the fallback.
- First launch: a large 4-tile language selector (Bahasa Indonesia / English / 中文 / Bahasa
  Melayu) is shown until the worker taps one; the choice persists in the worker home
  (:mod:`paxini_grip.language_prefs`), outside the ``.app`` bundle.
- Throughout Worker Mode the same 4 native-name tiles stay visible as a direct-select language
  bar (keys 1-4 do the same; L still cycles). A live switch re-localises the HUD, buttons,
  feedback and spoken guidance at once and is saved, without touching the batch session.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import uuid4

import numpy as np

from .batch_collection import (
    BatchCodeError,
    BatchCollectionSession,
    BatchConflictError,
    BatchNotReadyError,
    BatchSelection,
    EpisodeRecord,
    TaskSchedule,
    check_label_vocabulary_compatibility,
    load_task_schedule,
)
from .episode_qc import SILVER_GT_SOURCES, SourceProvenance, normalize_source_provenance
from .features import count_drops
from .i18n import DEFAULT_LANGUAGE, next_language, normalize_language, prompt_overrides_for, t
from .negative_collection import (
    NegativeCollectionError,
    NegativeCollectionSession,
    is_negative_label,
    validate_negative_label,
)
from .rerun_ui import WORKER_LANGUAGE_CHOICES, WorkerHudSnapshot
from .sensor_health import (
    DEFAULT_FOUR_SENSOR_GLOVE_FINGERS,
    PreShiftSensorGateResult,
    SensorHealthLevel,
    SensorHealthMonitor,
    classify_finger_layout,
    evaluate_pre_shift_sensor_gate,
)
from .specimen_identity import (
    HierarchicalCollectionStateMachine,
    MissingSpecimenAgeError,
    SpecimenIdentity,
    SpecimenIdentityError,
    parse_physical_bag_id,
    validate_exploration_action,
)
from .voice_guidance import VOICE_CUE_KEYS, SpokenGuidance
from .voxel_map import is_fingertip_contact
from .worker_hardware import (
    DEFAULT_DRIFT_MINOR_THRESHOLD_N,
    DEFAULT_DRIFT_SEVERE_THRESHOLD_N,
    DRIFT_SEVERITY_MINOR,
    DRIFT_SEVERITY_MODERATE,
    DRIFT_SEVERITY_NONE,
    DRIFT_SEVERITY_SEVERE,
    CalibrationMetadata,
    CalibrationState,
    CalibratedReading,
    HardwareFrameSample,
    SafeCalibrationManager,
    classify_drift_severity,
)

# ---------------------------------------------------------------------------
# Audio feedback (macOS afplay system sounds; silent fallback elsewhere)
# ---------------------------------------------------------------------------

AUDIO_CUES: Dict[str, str] = {
    "connected": "Glass",
    "calibrated": "Hero",
    "sample_accepted": "Pop",
    "sample_rejected": "Basso",
    "batch_complete": "Purr",
    "error": "Sosumi",
    "undo": "Tink",
    "scan": "Morse",
}
WINDOWS_AUDIO_TONES: Dict[str, Tuple[int, int]] = {
    "connected": (880, 120),
    "calibrated": (1046, 160),
    "sample_accepted": (784, 90),
    "sample_rejected": (262, 220),
    "batch_complete": (1175, 240),
    "error": (220, 280),
    "undo": (523, 80),
    "scan": (659, 80),
}
MACOS_SYSTEM_SOUNDS_DIR = Path("/System/Library/Sounds")


class AudioFeedback:
    """Distinct non-blocking audio cues for gloved, eyes-on-bread operation.

    Uses ``afplay`` + ``/System/Library/Sounds/*.aiff`` on macOS and stdlib ``winsound``
    tones on Windows (non-blocking background thread, zero console window). On headless /
    CI / Linux machines (or ``PAXINI_AUDIO=0``) it degrades to a silent no-op while still
    recording ``history`` so behaviour stays testable. A custom ``player(cue, path)`` can
    be injected for tests or alternative sound devices.
    """

    def __init__(
        self,
        enabled: bool = True,
        *,
        sounds_dir: Path = MACOS_SYSTEM_SOUNDS_DIR,
        player: Optional[Callable[[str, Path], None]] = None,
        platform: Optional[str] = None,
        which: Callable[[str], Optional[str]] = shutil.which,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        environ = os.environ if env is None else env
        muted = str(environ.get("PAXINI_AUDIO", "1")).strip().lower() in ("0", "false", "off", "no")
        self.enabled = bool(enabled) and not muted
        self.sounds_dir = Path(sounds_dir)
        self._player = player
        self._platform = platform or sys.platform
        self._afplay = which("afplay") if (player is None and self._platform == "darwin") else None
        self._winsound_enabled = bool(player is None and self._platform == "win32")
        self.history: List[str] = []
        self.last_error = ""

    @property
    def backend(self) -> str:
        if not self.enabled:
            return "silent"
        if self._player is not None:
            return "custom"
        if self._afplay:
            return "afplay"
        if self._winsound_enabled:
            return "winsound"
        return "silent"

    def sound_path(self, cue: str) -> Path:
        if cue not in AUDIO_CUES:
            raise ValueError(f"Unknown audio cue {cue!r}; expected one of {sorted(AUDIO_CUES)}")
        return self.sounds_dir / f"{AUDIO_CUES[cue]}.aiff"

    def _play_winsound_async(self, cue: str) -> None:
        freq, dur = WINDOWS_AUDIO_TONES.get(cue, (660, 100))

        def _beep() -> None:
            try:
                import winsound  # type: ignore[import-not-found]

                try:
                    winsound.Beep(int(freq), int(dur))
                except RuntimeError:
                    winsound.MessageBeep(getattr(winsound, "MB_OK", 0))
            except Exception as exc:
                self.last_error = str(exc)

        threading.Thread(target=_beep, name="paxini-audio", daemon=True).start()

    def play(self, cue: str) -> bool:
        """Play ``cue``; returns True when a sound was actually dispatched."""
        path = self.sound_path(cue)
        self.history.append(cue)
        if len(self.history) > 500:
            del self.history[:-250]
        backend = self.backend
        if backend == "silent":
            return False
        try:
            if backend == "custom":
                assert self._player is not None
                self._player(cue, path)
                return True
            if backend == "winsound":
                self._play_winsound_async(cue)
                return True
            if not path.exists():
                return False
            subprocess.Popen(
                [str(self._afplay), str(path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception as exc:  # audio must never break the sensor loop
            self.last_error = str(exc)
            return False


# ---------------------------------------------------------------------------
# Single-key shortcuts + USB HID barcode / QR scanner input
# ---------------------------------------------------------------------------

WORKER_KEY_ACTIONS: Dict[str, str] = {
    "n": "next_task",
    "u": "undo",
    "r": "recalibrate",
    "p": "pause",
    "l": "language",
    "c": "confirm",
    "d": "diagnostics",
    "q": "quit",
    # Direct language selection (no cycling) on the first-launch selector AND anytime during
    # Worker Mode; also clickable as the persistent native-name Rerun language tiles.
    "1": "lang_id",
    "2": "lang_en",
    "3": "lang_zh",
    "4": "lang_ms",
}


class ScannerKeyBuffer:
    """Disambiguate single-key shortcuts from fast USB HID scanner bursts ending in Enter.

    - A burst of >= ``min_scan_len`` characters terminated by Enter (or a pause) -> ``("scan", text)``.
    - A lone mapped key followed by Enter or ``single_key_timeout_s`` of silence -> ``("key", action)``.
    """

    def __init__(self, *, single_key_timeout_s: float = 0.25, min_scan_len: int = 4) -> None:
        self.single_key_timeout_s = float(single_key_timeout_s)
        self.min_scan_len = int(min_scan_len)
        self._buf: List[str] = []
        self._last_t = 0.0

    def _flush(self) -> List[Tuple[str, str]]:
        text = "".join(self._buf).strip()
        self._buf.clear()
        if not text:
            return []
        if len(text) >= self.min_scan_len:
            return [("scan", text)]
        if len(text) == 1 and text.lower() in WORKER_KEY_ACTIONS:
            return [("key", WORKER_KEY_ACTIONS[text.lower()])]
        return []

    def feed(self, ch: str, now: float) -> List[Tuple[str, str]]:
        events: List[Tuple[str, str]] = []
        if self._buf and now - self._last_t >= self.single_key_timeout_s:
            events += self._flush()
        if ch in ("\r", "\n"):
            events += self._flush()
            return events
        if ch and ch.isprintable():
            self._buf.append(ch)
            self._last_t = now
        return events

    def poll(self, now: float) -> List[Tuple[str, str]]:
        if self._buf and now - self._last_t >= self.single_key_timeout_s:
            return self._flush()
        return []


# ---------------------------------------------------------------------------
# Cloud sync status (offline-first)
# ---------------------------------------------------------------------------

_NETWORK_ERROR_TYPES: Tuple[type, ...] = (ConnectionError, TimeoutError)


def _is_network_error(exc: BaseException) -> bool:
    import urllib.error

    if isinstance(exc, _NETWORK_ERROR_TYPES + (urllib.error.URLError,)):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("connection", "timeout", "offline", "network"))


class SyncStatusTracker:
    """Tracks cloud sync state for the HUD: synced / queued_offline / syncing / error / disabled."""

    def __init__(self, *, enabled: bool, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.enabled = bool(enabled)
        self.pending = 0
        self.status = "synced" if self.enabled else "disabled"
        self.last_error = ""
        self.last_ok_utc = ""
        self.log: Deque[str] = deque(maxlen=50)
        self._clock = clock
        self._lock = threading.Lock()

    def _stamp(self) -> str:
        return self._clock().isoformat(timespec="seconds")

    def mark_new_data(self, n: int = 1) -> None:
        with self._lock:
            self.pending += int(n)
            if self.enabled and self.status != "syncing":
                self.status = "queued_offline"

    def mark_removed(self, n: int = 1) -> None:
        with self._lock:
            self.pending = max(0, self.pending - int(n))
            if self.enabled and self.pending == 0 and self.status == "queued_offline":
                self.status = "synced"

    def set_pending(self, count: int) -> None:
        """Reconcile pending count with the authoritative persisted sync queue."""
        with self._lock:
            self.pending = max(0, int(count))
            if self.enabled and self.status != "syncing":
                self.status = "queued_offline" if self.pending > 0 else "synced"

    def _append_log(self, entry: str) -> None:
        self.log.append(entry)
        if len(self.log) > 200:
            del self.log[:-100]

    def begin(self) -> bool:
        with self._lock:
            if not self.enabled or self.status == "syncing":
                return False
            self.status = "syncing"
            self._append_log(f"{self._stamp()} sync started ({self.pending} pending)")
            return True

    def succeed(self, uploaded: int) -> None:
        with self._lock:
            self.pending = max(0, self.pending - int(uploaded))
            self.status = "synced" if self.pending == 0 else "queued_offline"
            self.last_ok_utc = self._stamp()
            self.last_error = ""
            self._append_log(f"{self.last_ok_utc} sync ok (uploaded {uploaded})")

    def record_upload(self, n: int, *, note: str = "") -> None:
        """One unit of a multi-shift sync finished; status is finalised by :meth:`succeed` / :meth:`fail`."""
        with self._lock:
            self.pending = max(0, self.pending - int(n))
            self._append_log(f"{self._stamp()} uploaded {n} {note}".rstrip())

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.status = "queued_offline" if _is_network_error(exc) else "error"
            self._append_log(f"{self._stamp()} sync {self.status}: {self.last_error}")


class PendingSyncQueue:
    """Persisted per-shift upload queue so offline data from earlier launches / days is never forgotten."""

    SCHEMA = "paxini_worker_sync_queue_v1"

    def __init__(self, path: Path) -> None:
        import json

        self.path = Path(path)
        self._lock = threading.Lock()
        self._shifts: Dict[str, Dict[str, Any]] = {}
        self._synced_fingerprints: Dict[str, str] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("schema") == self.SCHEMA:
                    self._shifts = {str(k): dict(v) for k, v in dict(raw.get("shifts", {})).items()}
                    self._synced_fingerprints = {
                        str(k): str(v)
                        for k, v in dict(raw.get("synced_fingerprints", {})).items()
                        if v
                    }
            except (OSError, ValueError):
                self._shifts = {}
                self._synced_fingerprints = {}

    def _save(self) -> None:
        from .batch_collection import _atomic_write_json

        payload: Dict[str, Any] = {"schema": self.SCHEMA, "shifts": self._shifts}
        if self._synced_fingerprints:
            payload["synced_fingerprints"] = self._synced_fingerprints
        _atomic_write_json(self.path, payload)

    @staticmethod
    def shift_dir_fingerprint(shift_dir: Path) -> Tuple[int, str]:
        """Return ``(episode_count, deterministic_digest)`` for a shift directory containing manifests."""
        import hashlib
        import json

        root = Path(shift_dir)
        if not root.exists() or not root.is_dir():
            return 0, ""
        manifests = sorted(p for p in root.rglob("manifest.json") if p.is_file())
        if not manifests:
            return 0, ""
        ep_count = 0
        h = hashlib.sha256()
        for mp in manifests:
            rel = mp.relative_to(root).as_posix()
            try:
                raw_bytes = mp.read_bytes()
                man = json.loads(raw_bytes.decode("utf-8"))
                eps = man.get("episodes", [])
                if isinstance(eps, list):
                    ep_count += len(eps)
                h.update(rel.encode("utf-8"))
                h.update(b":")
                h.update(hashlib.sha256(raw_bytes).hexdigest().encode("utf-8"))
                h.update(b"\n")
            except (OSError, ValueError):
                continue
        for cp in sorted(p for p in root.rglob("corrections.jsonl") if p.is_file()):
            rel = cp.relative_to(root).as_posix()
            try:
                raw_bytes = cp.read_bytes()
                h.update(rel.encode("utf-8"))
                h.update(b":")
                h.update(hashlib.sha256(raw_bytes).hexdigest().encode("utf-8"))
                h.update(b"\n")
            except OSError:
                continue
        return ep_count, (h.hexdigest() if ep_count > 0 else "")

    @staticmethod
    def negative_dir_fingerprint(neg_dir: Path) -> Tuple[int, str]:
        """Return ``(eligible_negative_count, deterministic_digest)`` for training-eligible negatives."""
        import hashlib
        import json

        root = Path(neg_dir)
        if not root.exists() or not root.is_dir():
            return 0, ""
        eligible_files: List[Path] = []
        for mp in sorted(p for p in root.rglob("NEG-*_meta.json") if p.is_file()):
            if any(part.lower() == "quarantine" for part in mp.relative_to(root).parts):
                continue
            try:
                raw = json.loads(mp.read_text(encoding="utf-8"))
                dq = raw.get("data_quality_status") if isinstance(raw.get("data_quality_status"), dict) else {}
                qst = str(raw.get("qc_status") or dq.get("status") or "").upper()
                elig = bool(raw.get("training_eligible", dq.get("training_eligible", qst in ("GOLD", "SILVER"))))
                if elig and qst in ("GOLD", "SILVER"):
                    eligible_files.append(mp)
            except (OSError, ValueError):
                continue
        if not eligible_files:
            return 0, ""
        h = hashlib.sha256()
        for mp in eligible_files:
            rel = mp.relative_to(root).as_posix()
            try:
                raw_bytes = mp.read_bytes()
                h.update(rel.encode("utf-8"))
                h.update(b":")
                h.update(hashlib.sha256(raw_bytes).hexdigest().encode("utf-8"))
                h.update(b"\n")
            except OSError:
                continue
        return len(eligible_files), h.hexdigest()

    def enqueue_untracked_negatives(self, negatives_root: Path) -> int:
        """Discover and enqueue negative-control shift directories separately from bread shifts."""
        root = Path(negatives_root)
        if not root.exists() or not root.is_dir():
            return 0
        added_total = 0
        with self._lock:
            changed = False
            for cand in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                qkey = f"negatives:{cand.name}"
                if qkey in self._shifts and int(self._shifts[qkey].get("pending", 0)) > 0:
                    continue
                ep_count, fp = self.negative_dir_fingerprint(cand)
                if ep_count <= 0 or not fp:
                    continue
                if self._synced_fingerprints.get(qkey) == fp:
                    continue
                self._shifts[qkey] = {
                    "dir": str(cand),
                    "pending": int(ep_count),
                    "kind": "negatives",
                    "shift_id": cand.name,
                }
                added_total += int(ep_count)
                changed = True
            if changed:
                self._save()
        return added_total

    def add_negative(self, shift_id: str, neg_dir: Path, n: int = 1) -> None:
        qkey = f"negatives:{shift_id}"
        with self._lock:
            entry = self._shifts.setdefault(
                qkey,
                {"dir": str(neg_dir), "pending": 0, "kind": "negatives", "shift_id": str(shift_id)},
            )
            entry["dir"] = str(neg_dir)
            entry["kind"] = "negatives"
            entry["shift_id"] = str(shift_id)
            entry["pending"] = int(entry["pending"]) + int(n)
            self._save()

    def enqueue_untracked_shifts(self, shifts_root: Path) -> int:
        """Discover and enqueue shift directories recorded offline / before provisioning."""
        root = Path(shifts_root)
        if not root.exists() or not root.is_dir():
            return 0
        added_total = 0
        with self._lock:
            changed = False
            for cand in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                sid = cand.name
                if sid in self._shifts and int(self._shifts[sid].get("pending", 0)) > 0:
                    continue
                ep_count, fp = self.shift_dir_fingerprint(cand)
                if ep_count <= 0 or not fp:
                    continue
                if self._synced_fingerprints.get(sid) == fp:
                    continue
                self._shifts[sid] = {"dir": str(cand), "pending": int(ep_count)}
                added_total += int(ep_count)
                changed = True
            if changed:
                self._save()
        return added_total

    def add(self, shift_id: str, shift_dir: Path, n: int = 1) -> None:
        with self._lock:
            entry = self._shifts.setdefault(shift_id, {"dir": str(shift_dir), "pending": 0})
            entry["pending"] = int(entry["pending"]) + int(n)
            self._save()

    def remove(self, shift_id: str, n: int = 1) -> None:
        with self._lock:
            if shift_id in self._shifts:
                self._shifts[shift_id]["pending"] = max(0, int(self._shifts[shift_id]["pending"]) - int(n))
                self._save()

    def mark_dirty(self, shift_id: str, shift_dir: Path) -> int:
        """Re-enqueue ``shift_id`` (e.g. after an undo) so manifest/meta changes propagate on next sync.

        Returns the net increase in ``pending`` (1 if newly queued / bumped from 0, 0 if already queued).
        """
        with self._lock:
            self._synced_fingerprints.pop(shift_id, None)
            entry = self._shifts.get(shift_id)
            if entry is None:
                self._shifts[shift_id] = {"dir": str(shift_dir), "pending": 1, "dirty_rev": 1}
                self._save()
                return 1
            entry["dir"] = str(shift_dir)
            entry["dirty_rev"] = int(entry.get("dirty_rev", 0)) + 1
            delta = 0
            if int(entry["pending"]) <= 0:
                entry["pending"] = 1
                delta = 1
            self._save()
            return delta

    def dirty_rev(self, shift_id: str) -> int:
        with self._lock:
            entry = self._shifts.get(shift_id)
            return int(entry.get("dirty_rev", 0)) if entry is not None else 0

    def clear(
        self,
        shift_id: str,
        uploaded: int,
        *,
        expected_dirty_rev: Optional[int] = None,
        synced_fingerprint: Optional[str] = None,
    ) -> None:
        with self._lock:
            if shift_id in self._shifts:
                entry = self._shifts[shift_id]
                left = max(0, int(entry["pending"]) - int(uploaded))
                if (
                    expected_dirty_rev is not None
                    and int(entry.get("dirty_rev", 0)) != int(expected_dirty_rev)
                ):
                    entry["pending"] = max(left, 1)
                elif left == 0:
                    del self._shifts[shift_id]
                    if synced_fingerprint:
                        self._synced_fingerprints[shift_id] = str(synced_fingerprint)
                else:
                    entry["pending"] = left
                self._save()

    def total(self) -> int:
        with self._lock:
            return sum(int(v["pending"]) for v in self._shifts.values())

    def items(self) -> List[Tuple[str, Path, int]]:
        with self._lock:
            return [(k, Path(v["dir"]), int(v["pending"])) for k, v in self._shifts.items()]

    def items_with_kind(self) -> List[Tuple[str, str, str, Path, int]]:
        """Return ``(queue_key, kind, shift_id, dir_path, pending)`` for bread shifts & negative shifts."""
        with self._lock:
            out: List[Tuple[str, str, str, Path, int]] = []
            for k, v in self._shifts.items():
                kind = str(v.get("kind") or ("negatives" if k.startswith("negatives:") else "shift"))
                sid = str(v.get("shift_id") or (k[len("negatives:") :] if k.startswith("negatives:") else k))
                out.append((k, kind, sid, Path(v["dir"]), int(v["pending"])))
            return out


# ---------------------------------------------------------------------------
# Hands-free Worker Mode controller (pure logic; no hardware, no Rerun)
# ---------------------------------------------------------------------------


class WorkerPhase(str, Enum):
    DISCONNECTED = "disconnected"
    CALIBRATING = "calibrating"
    NEEDS_BATCH = "needs_batch"
    READY = "ready"
    PINCHING = "pinching"
    FEEDBACK = "feedback"
    PAUSED = "paused"
    BATCH_COMPLETE = "batch_complete"


@dataclass(frozen=True)
class WorkerQualityConfig:
    contact_threshold_n: float = 0.35
    contact_threshold_lsb: int = 3
    min_pinch_s: float = 0.25
    max_pinch_s: float = 4.5
    min_peak_n: float = 0.60
    max_peak_n: float = 24.0
    min_fingers_in_contact: int = 2
    release_debounce_s: float = 0.15
    feedback_hold_s: float = 1.6
    calibration_retry_s: float = 1.0
    crackle_drop_n: float = 0.2
    # Guided hold (seconds): when > 0 the worker is told "Hold for one and a half seconds."
    # as soon as the pinch starts and "Please release the bread." only after this hold.
    # Purely a prompt-timing aid: QC acceptance still uses min_pinch_s / max_pinch_s.
    # 0 keeps the legacy prompt timing (release prompt after min_pinch_s). The live runner
    # uses LIVE_GUIDED_HOLD_S.
    guided_hold_s: float = 0.0
    # Unloaded pre-contact ring buffer prepended before contact onset (~130 ms @ 91 Hz)
    # so downstream QC has genuine unloaded baseline frames before frame-of-first-contact.
    pre_contact_buffer_frames: int = 12
    # Stationary post-release creep timeout: if no finger is in canonical contact and all
    # fingers sit steady below stationary_release_max_fz_n (up to severe drift threshold 2.5 N)
    # for this long, clear _awaiting_full_release (and record elevated creep as drift) so
    # subsequent real pinches are never deadlocked on drifting gloves.
    stationary_release_timeout_s: float = 0.60
    stationary_release_max_fz_n: float = DEFAULT_DRIFT_SEVERE_THRESHOLD_N
    stationary_release_delta_n: float = 0.05


LIVE_GUIDED_HOLD_S = 1.5
_VOICE_CUES = frozenset(VOICE_CUE_KEYS)

QUALITY_GRADE_GOLD = "GOLD"
QUALITY_GRADE_DEGRADED_MINOR = "DEGRADED_MINOR"
QUALITY_GRADE_DEGRADED_MODERATE = "DEGRADED_MODERATE"
QUALITY_GRADE_BLOCKED = "BLOCKED"
COLLECTION_QUALITY_SCHEMA_VERSION = "2.1.0"

_DRIFT_SEVERITY_RANK: Dict[str, int] = {
    DRIFT_SEVERITY_NONE: 0,
    DRIFT_SEVERITY_MINOR: 1,
    DRIFT_SEVERITY_MODERATE: 2,
    DRIFT_SEVERITY_SEVERE: 3,
}

# QC reason codes from evaluate_episode_qc that represent blocking hardware/saturation faults
_BLOCKING_QC_REASONS: frozenset[str] = frozenset(
    {
        "excessive_sensor_saturation",
        "failed_sensor_communication",
        "missing_sensor_frames",
        "duplicate_recordings",
    }
)


@dataclass
class CapturedPinch:
    """One raw + calibrated tactile pinch (raw readings are never overwritten)."""

    finger_names: Tuple[str, ...]
    calibration_id: Optional[str]
    timestamps_s: List[float] = field(default_factory=list)
    raw_forces: List[Dict[str, Tuple[float, float, float]]] = field(default_factory=list)
    raw_taxels: List[Dict[str, Tuple[Tuple[int, int, int], ...]]] = field(default_factory=list)
    cal_forces: List[Dict[str, Tuple[float, float, float]]] = field(default_factory=list)
    cal_taxels: List[Dict[str, Tuple[Tuple[int, int, int], ...]]] = field(default_factory=list)
    metrics: List[Dict[str, Tuple[float, float, float]]] = field(default_factory=list)
    contact_fingers: Set[str] = field(default_factory=set)
    sensor_faults: Set[str] = field(default_factory=set)
    last_contact_s: Optional[float] = None
    contact_start_s: Optional[float] = None
    pre_contact_frames: int = 0
    pre_contact_baseline_fz_n: Dict[str, float] = field(default_factory=dict)
    post_release_recovery_fz_n: Dict[str, float] = field(default_factory=dict)
    is_replay: bool = False
    source_provenance: Optional[str] = None
    source_specimen_id: Optional[str] = None
    drift_severity: str = DRIFT_SEVERITY_NONE
    drift_max_n: float = 0.0
    drift_fingers: Tuple[str, ...] = ()
    finger_layout_grade: str = ""
    degraded_layout: bool = False
    session_responded_fingers: Optional[Set[str]] = None

    @property
    def duration_s(self) -> float:
        """Contact duration (onset -> last in-contact frame); excludes pre-contact buffer and release-debounce tail."""
        if not self.timestamps_s:
            return 0.0
        if self.contact_start_s is not None:
            start = float(self.contact_start_s)
        else:
            start_idx = min(max(0, int(self.pre_contact_frames)), len(self.timestamps_s) - 1)
            start = float(self.timestamps_s[start_idx])
        end = self.last_contact_s if self.last_contact_s is not None else self.timestamps_s[-1]
        return float(max(0.0, end - start))

    def fz_matrix(self) -> np.ndarray:
        """(T, F) calibrated normal force."""
        return np.asarray(
            [[float(fr.get(n, (0.0, 0.0, 0.0))[2]) for n in self.finger_names] for fr in self.cal_forces],
            dtype=np.float64,
        ).reshape(len(self.cal_forces), len(self.finger_names))


def assess_pinch_quality(pinch: CapturedPinch, cfg: WorkerQualityConfig) -> Tuple[bool, str, Dict[str, Any]]:
    """Return ``(accepted, reason_i18n_key, summary)`` for one pinch.

    - Crust crackle drops are counted strictly on the loading phase ``0..argmax(fz)``.
    - Minor and moderate drift are NON-blocking for raw collection (recorded with QC flags,
      quality grade, and ``training_eligible=False``).
    - Severe drift, saturation, and hardware faults remain BLOCKING protections.
    - 2/3/4-finger layouts are explicitly classified (``finger_count``, ``active_fingers``,
      ``finger_layout_grade``) with degraded layouts excluded from auto-training.
    """
    fz = pinch.fz_matrix()
    n_frames = int(fz.shape[0])
    total = fz.sum(axis=1) if n_frames else np.zeros(0)
    peak_idx = int(np.argmax(total)) if n_frames else 0
    loading = total[: peak_idx + 1] if n_frames else np.zeros(0)
    per_peak = {n: float(fz[:, i].max()) if n_frames else 0.0 for i, n in enumerate(pinch.finger_names)}
    peak_fz = max(per_peak.values(), default=0.0)
    shear = 0.0
    for fr in pinch.cal_forces:
        for n in pinch.finger_names:
            fx, fy, _ = fr.get(n, (0.0, 0.0, 0.0))
            shear = max(shear, math.hypot(fx, fy))
    imbalance = None
    if len(pinch.finger_names) >= 2 and n_frames:
        row = fz[peak_idx]
        top = float(np.max(row))
        if top >= 0.1:
            imbalance = round(100.0 * float(np.max(row) - np.min(row)) / top, 1)

    finger_count, connected_fingers, inferred_layout_grade, inferred_degraded = classify_finger_layout(
        pinch.finger_names
    )
    layout_grade = pinch.finger_layout_grade or inferred_layout_grade
    degraded_layout = bool(pinch.degraded_layout or inferred_degraded)
    active_fingers = sorted(pinch.contact_fingers)
    drift_sev = str(pinch.drift_severity or DRIFT_SEVERITY_NONE).strip().lower()
    if drift_sev not in _DRIFT_SEVERITY_RANK:
        drift_sev = DRIFT_SEVERITY_NONE

    qc_flags: List[str] = []
    eligibility_reasons: List[str] = []
    blocking_fault = False
    blocking_reason = ""
    soft_reason = ""

    # Blocking hardware/saturation/severe-drift protections (Requirement 1)
    # Detect per-pinch zero-stuck dead channel on 3/4-finger gloves when >=2 peer fingers load >=0.80 N.
    # Only treat an exact-zero channel as a zero-stuck fault if it has NEVER responded in the session
    # or probe frames; an idle working finger (e.g. after hardware zero-tare) is flagged, not blocked.
    zero_stuck_fingers: List[str] = []
    idle_working_fingers: List[str] = []
    if len(pinch.finger_names) >= 3 and len(pinch.contact_fingers) >= 2 and len(pinch.raw_forces) >= 10:
        any_peer_loaded = any(v >= 0.80 for v in per_peak.values())
        if any_peer_loaded:
            responded_known = pinch.session_responded_fingers
            for fname in pinch.finger_names:
                all_zero = True
                for ti in range(len(pinch.raw_forces)):
                    fx, fy, fz_r = pinch.raw_forces[ti].get(fname, (0.0, 0.0, 0.0))
                    if abs(float(fx)) > 1e-6 or abs(float(fy)) > 1e-6 or abs(float(fz_r)) > 1e-6:
                        all_zero = False
                        break
                    if ti < len(pinch.raw_taxels):
                        pts_r = pinch.raw_taxels[ti].get(fname, ())
                        if any(int(p[0]) != 0 or int(p[1]) != 0 or int(p[2]) != 0 for p in pts_r):
                            all_zero = False
                            break
                if all_zero:
                    if responded_known is not None and fname in responded_known:
                        idle_working_fingers.append(fname)
                    else:
                        zero_stuck_fingers.append(fname)

    if idle_working_fingers:
        qc_flags.append("idle_finger")

    if pinch.sensor_faults or zero_stuck_fingers:
        blocking_fault = True
        blocking_reason = "quality_sensor_fault"
        qc_flags.append("hardware_fault")
        eligibility_reasons.append("hardware_fault")
        if zero_stuck_fingers:
            qc_flags.append("zero_stuck")
            eligibility_reasons.append("zero_stuck")
    if peak_fz > cfg.max_peak_n:
        blocking_fault = True
        if not blocking_reason:
            blocking_reason = "quality_too_hard"
        qc_flags.append("saturation")
        eligibility_reasons.append("saturation")
    if drift_sev == DRIFT_SEVERITY_SEVERE:
        blocking_fault = True
        if not blocking_reason:
            blocking_reason = "baseline_drift"
        qc_flags.append("drift_severe")
        eligibility_reasons.append("drift_severe")

    # Non-blocking drift flags (minor & moderate drift do NOT block raw collection)
    if drift_sev == DRIFT_SEVERITY_MINOR:
        qc_flags.append("drift_minor")
        eligibility_reasons.append("drift_minor")
    elif drift_sev == DRIFT_SEVERITY_MODERATE:
        qc_flags.append("drift_moderate")
        eligibility_reasons.append("drift_moderate")

    # 2/3/4-finger layout classification (Requirement 3)
    if degraded_layout:
        flag = f"degraded_finger_layout:{layout_grade}"
        qc_flags.append(flag)
        eligibility_reasons.append(flag)

    # Soft pinch technique checks
    need = min(max(1, int(cfg.min_fingers_in_contact)), max(1, len(pinch.finger_names)))
    if len(pinch.contact_fingers) < need:
        soft_reason = soft_reason or "quality_one_finger"
        qc_flags.append("quality_one_finger")
        eligibility_reasons.append("quality_one_finger")
    if pinch.duration_s < cfg.min_pinch_s:
        soft_reason = soft_reason or "quality_too_short"
        qc_flags.append("quality_too_short")
        eligibility_reasons.append("quality_too_short")
    if pinch.duration_s > cfg.max_pinch_s:
        soft_reason = soft_reason or "quality_too_long"
        qc_flags.append("quality_too_long")
        eligibility_reasons.append("quality_too_long")
    if peak_fz < cfg.min_peak_n:
        soft_reason = soft_reason or "quality_too_light"
        qc_flags.append("quality_too_light")
        eligibility_reasons.append("quality_too_light")

    qc_flags = list(dict.fromkeys(qc_flags))
    eligibility_reasons = list(dict.fromkeys(eligibility_reasons))

    if blocking_fault:
        quality_grade = QUALITY_GRADE_BLOCKED
    elif soft_reason or drift_sev == DRIFT_SEVERITY_MODERATE:
        quality_grade = QUALITY_GRADE_DEGRADED_MODERATE
    elif drift_sev == DRIFT_SEVERITY_MINOR or degraded_layout:
        quality_grade = QUALITY_GRADE_DEGRADED_MINOR
    else:
        quality_grade = QUALITY_GRADE_GOLD

    accepted = (not blocking_fault) and (not soft_reason)
    reason = blocking_reason or soft_reason
    training_eligible = bool(accepted and not eligibility_reasons)

    summary: Dict[str, Any] = {
        "duration_s": round(pinch.duration_s, 3),
        "n_frames": n_frames,
        "peak_fz_n": round(peak_fz, 3),
        "per_finger_peak_fz_n": {k: round(v, 3) for k, v in per_peak.items()},
        "fingers_in_contact": active_fingers,
        "idle_fingers": list(idle_working_fingers),
        "finger_count": int(finger_count),
        "connected_fingers": list(connected_fingers),
        "active_fingers": active_fingers,
        "active_finger_count": len(active_fingers),
        "finger_layout_grade": layout_grade,
        "degraded_layout": degraded_layout,
        "drift_severity": drift_sev,
        "drift_max_n": round(float(pinch.drift_max_n), 4),
        "drift_fingers": list(pinch.drift_fingers),
        "qc_flags": qc_flags,
        "quality_grade": quality_grade,
        "blocking_fault": blocking_fault,
        "pre_contact_frames": int(pinch.pre_contact_frames),
        "recording_saved": False,
        "training_eligible": training_eligible,
        "training_eligibility_reasons": eligibility_reasons,
        "collection_quality_schema_version": COLLECTION_QUALITY_SCHEMA_VERSION,
        "peak_shear_n": round(shear, 3),
        "loading_phase_crackle_drops": int(len(count_drops(loading, cfg.crackle_drop_n))) if loading.size else 0,
        "lr_imbalance_pct": imbalance,
        "calibration_id": pinch.calibration_id,
    }
    return accepted, reason, summary


EpisodeSink = Callable[[CapturedPinch, Dict[str, Any]], Optional[str]]
Predictor = Callable[[CapturedPinch], Optional[Dict[str, Any]]]
MetricsFn = Callable[[str, Tuple[float, float, float], Sequence[Tuple[int, int, int]]], Tuple[float, float, float]]


# ---------------------------------------------------------------------------
# Collection-First Pilot Mode (Section 6): hard guard against autonomous decisions
# ---------------------------------------------------------------------------

DECISION_MODE_EXPERIMENTAL = "experimental_feedback_only"
DECISION_MODE_PRODUCTION_CERTIFIED = "production_certified"
SESSION_POLICY_FILENAME = "pilot_session_policy.json"

# Prediction fields that could be read as a production PASS / FAIL gate verdict.
# They are stripped from every prediction unless autonomous decisions are allowed.
PRODUCTION_VERDICT_KEYS: Tuple[str, ...] = (
    "qa_status",
    "verdict",
    "gate_verdict",
    "production_verdict",
    "factory_verdict",
    "quality_verdict",
    "pass_fail",
)


@dataclass(frozen=True)
class PredictionDecisionPolicy:
    """Fail-closed policy deciding whether live model predictions may drive production decisions.

    Autonomous production PASS / FAIL decisions are allowed ONLY when pilot collection
    mode is explicitly disabled AND the active model is production-certified. During the
    pilot (``pilot_collection=True``, the default) or with any unverified model, every
    prediction is framed as ``decision_mode="experimental_feedback_only"`` with
    ``autonomous_decision_allowed=False`` and production verdict fields are suppressed.
    """

    pilot_collection: bool = True
    model_production_certified: bool = False

    @property
    def autonomous_decision_allowed(self) -> bool:
        return (not bool(self.pilot_collection)) and bool(self.model_production_certified)

    @property
    def decision_mode(self) -> str:
        return DECISION_MODE_PRODUCTION_CERTIFIED if self.autonomous_decision_allowed else DECISION_MODE_EXPERIMENTAL

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "pilot_collection_mode": bool(self.pilot_collection),
            "autonomous_decision_allowed": self.autonomous_decision_allowed,
            "decision_mode": self.decision_mode,
            "model_production_certified": bool(self.model_production_certified),
        }

    def merged_with(self, meta: Optional[Mapping[str, Any]]) -> "PredictionDecisionPolicy":
        """Combine with policy fields found in ``meta``; any restrictive signal wins (fail-closed)."""
        if not isinstance(meta, Mapping):
            return self
        pilot = bool(self.pilot_collection) or bool(meta.get("pilot_collection_mode", False))
        certified = bool(self.model_production_certified) and bool(meta.get("model_production_certified", True))
        if meta.get("autonomous_decision_allowed") is False or (
            "decision_mode" in meta and meta.get("decision_mode") != DECISION_MODE_PRODUCTION_CERTIFIED
        ):
            certified = False
        return PredictionDecisionPolicy(pilot_collection=pilot, model_production_certified=certified)

    def frame_prediction(self, prediction: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        """Return a copy of ``prediction`` stamped with this policy (``None`` stays ``None``).

        The raw model output (class, confidence, OOD flag, generation) is preserved for
        offline evaluation; only production verdict fields are removed when autonomous
        decisions are not allowed, and the policy stamp always overrides predictor output.
        """
        if prediction is None:
            return None
        out: Dict[str, Any] = dict(prediction) if isinstance(prediction, Mapping) else {"raw_output": prediction}
        allowed = self.autonomous_decision_allowed
        if not allowed:
            suppressed = sorted(
                set(str(k) for k in out.get("suppressed_production_verdict_fields") or ())
                | {k for k in PRODUCTION_VERDICT_KEYS if k in out}
            )
            for k in PRODUCTION_VERDICT_KEYS:
                out.pop(k, None)
            if suppressed:
                out["suppressed_production_verdict_fields"] = suppressed
        out["pilot_collection_mode"] = bool(self.pilot_collection)
        out["autonomous_decision_allowed"] = allowed
        out["decision_mode"] = self.decision_mode
        return out


def write_session_policy(
    shift_dir: Path,
    policy: PredictionDecisionPolicy,
    *,
    session_id: str = "",
    worker_id: str = "",
    model_version: str = "",
) -> Path:
    """Atomically record the session-level decision policy next to the shift's datasets."""
    import json

    shift_dir = Path(shift_dir)
    shift_dir.mkdir(parents=True, exist_ok=True)
    path = shift_dir / SESSION_POLICY_FILENAME
    payload = {
        **policy.to_metadata(),
        "session_id": str(session_id or shift_dir.name),
        "worker_id": str(worker_id or ""),
        "model_version": str(model_version or ""),
        "written_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _default_metrics(name: str, force: Tuple[float, float, float], pts: Sequence[Tuple[int, int, int]]) -> Tuple[float, float, float]:
    return (0.0, 0.0, float(math.hypot(force[0], force[1])))


def make_contact_metrics_fn(
    coords_by_name: Mapping[str, np.ndarray],
    n_pts_by_name: Mapping[str, int],
) -> MetricsFn:
    """Build a canonical ``metrics_fn`` delegating to ``rerun_ui.compute_contact_metrics``."""
    from .rerun_ui import compute_contact_metrics

    def _compute(
        name: str,
        force: Tuple[float, float, float],
        pts: Sequence[Tuple[int, int, int]],
    ) -> Tuple[float, float, float]:
        coords = coords_by_name.get(name)
        if coords is None:
            return (0.0, 0.0, float(math.hypot(force[0], force[1])))
        n_total = int(n_pts_by_name.get(name, len(pts) or len(coords)))
        m = compute_contact_metrics(coords, force[0], force[1], force[2], pts, n_total)
        return (float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"]))

    return _compute


class WorkerModeController:
    """Hands-free Worker Mode state machine driven by tactile contact & release events."""

    def __init__(
        self,
        session: BatchCollectionSession,
        *,
        lang: str = DEFAULT_LANGUAGE,
        calibration: Optional[SafeCalibrationManager] = None,
        audio: Optional[AudioFeedback] = None,
        sync: Optional[SyncStatusTracker] = None,
        schedule: Optional[TaskSchedule] = None,
        quality: Optional[WorkerQualityConfig] = None,
        episode_sink: Optional[EpisodeSink] = None,
        predictor: Optional[Predictor] = None,
        metrics_fn: Optional[MetricsFn] = None,
        on_calibrated: Optional[Callable[[CalibrationMetadata], None]] = None,
        on_batch_complete: Optional[Callable[[str], None]] = None,
        on_undo: Optional[Callable[[EpisodeRecord], None]] = None,
        validate_undo: Optional[Callable[[EpisodeRecord], None]] = None,
        online_worker: Optional[Any] = None,
        online_learning_enabled: bool = True,
        admin_diagnostics: bool = False,
        replay_mode: bool = False,
        allow_replay_online_learning: bool = False,
        pilot_collection: bool = True,
        model_production_certified: bool = False,
        voice: Optional[SpokenGuidance] = None,
        language_selection: bool = False,
        language_selection_timeout_s: float = 45.0,
        on_language_change: Optional[Callable[[str, str], None]] = None,
        on_hardware_rezero: Optional[Callable[[], bool]] = None,
        sensor_health: Optional[SensorHealthMonitor] = None,
        hierarchy: Optional[HierarchicalCollectionStateMachine] = None,
        exploration_action: Optional[str] = None,
        expected_fingers: Optional[Sequence[str]] = None,
        enforce_pre_shift_gate: bool = False,
        negative_session: Optional[NegativeCollectionSession] = None,
        on_negative_recorded: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self.session = session
        self.lang = normalize_language(lang)
        self.voice = voice or SpokenGuidance(enabled=False)
        self.language_selection_pending = bool(language_selection)
        self.language_selection_timeout_s = float(language_selection_timeout_s)
        self._language_selection_started: Optional[float] = None
        self.on_language_change = on_language_change
        self._last_voice_event: Optional[Tuple[str, Tuple[Tuple[str, Any], ...]]] = None
        self._last_sync_status: Optional[str] = None
        self.calibration = calibration or SafeCalibrationManager()
        self.calibration.set_prompt_overrides(prompt_overrides_for(self.lang))
        self.audio = audio or AudioFeedback(enabled=False)
        self.sync = sync or SyncStatusTracker(enabled=False)
        self.schedule = schedule
        self.cfg = quality or WorkerQualityConfig()
        self.episode_sink = episode_sink
        self.online_worker = online_worker
        self.online_learning_enabled = bool(online_learning_enabled)
        self.predictor = predictor or (
            self._predict_with_online_worker if online_worker is not None else None
        )
        self.metrics_fn = metrics_fn or _default_metrics
        self.on_calibrated = on_calibrated
        self.on_batch_complete = on_batch_complete
        self.on_undo = on_undo
        self.validate_undo = validate_undo
        self.on_hardware_rezero = on_hardware_rezero
        self.sensor_health = sensor_health or SensorHealthMonitor()
        self.hierarchy = hierarchy
        self.negative_session = negative_session
        self.on_negative_recorded = on_negative_recorded
        self.active_negative_label: Optional[str] = None
        self._session_last_class: Optional[Tuple[str, str]] = None
        self._session_class_streak: int = 0
        self.expected_fingers: Optional[Tuple[str, ...]] = (
            tuple(str(f).strip() for f in expected_fingers if str(f).strip())
            if expected_fingers is not None
            else None
        )
        self.enforce_pre_shift_gate: bool = bool(enforce_pre_shift_gate or self.expected_fingers is not None)
        self.pre_shift_gate: Optional[PreShiftSensorGateResult] = None
        self.pre_shift_blocked: bool = False
        self._connect_glove_config_id: str = ""
        self._connect_ports: Tuple[str, ...] = ()
        self.exploration_action: Optional[str] = (
            validate_exploration_action(exploration_action)
            if exploration_action is not None and str(exploration_action).strip()
            else None
        )
        self.sensor_health_status: str = SensorHealthLevel.HEALTHY.value
        self.admin_diagnostics = bool(admin_diagnostics)
        self.replay_mode = bool(replay_mode)
        self.allow_replay_online_learning = bool(allow_replay_online_learning)
        self._tier1_skipped_episode_ids: Set[str] = set()
        self.tier1_rejected_updates: List[Dict[str, Any]] = []
        self.decision_policy = PredictionDecisionPolicy(
            pilot_collection=bool(pilot_collection),
            model_production_certified=bool(model_production_certified),
        )
        self.last_model_feedback: Optional[Dict[str, Any]] = None

        self.phase = WorkerPhase.DISCONNECTED
        self.glove_status = "disconnected"
        self.fingers: Tuple[str, ...] = ()
        self.instruction_key = "connect_glove"
        self.instruction_kwargs: Dict[str, Any] = {}
        self.instruction_kind = "action"
        self.guidance_key: Optional[str] = None
        self.guidance_kwargs: Dict[str, Any] = {}
        self.feedback_kind = ""
        self.feedback_key: Optional[str] = None
        self.feedback_kwargs: Dict[str, Any] = {}
        self.alerts: Set[str] = set()
        self.diagnostics: Dict[str, Any] = {}
        self.events: Deque[str] = deque(maxlen=200)
        self.quit_requested = False

        self._contact: Dict[str, bool] = {}
        self._pinch: Optional[CapturedPinch] = None
        self._pinch_start_t = 0.0
        self._release_t: Optional[float] = None
        self._pinch_flat_since: Optional[float] = None
        self._pinch_flat_last_fz: Dict[str, float] = {}
        self._pre_contact_ring: Deque[
            Tuple[
                float,
                Dict[str, Tuple[float, float, float]],
                Dict[str, Tuple[Tuple[int, int, int], ...]],
                Dict[str, Tuple[float, float, float]],
                Dict[str, Tuple[Tuple[int, int, int], ...]],
                Dict[str, Tuple[float, float, float]],
            ]
        ] = deque(maxlen=max(0, int(self.cfg.pre_contact_buffer_frames)))
        self._feedback_until = 0.0
        self._cal_retry_after = 0.0
        self._last_frame: Optional[HardwareFrameSample] = None
        self._recent_fz_history: Deque[Dict[str, float]] = deque(maxlen=15)
        self._last_t = 0.0
        self._resume_phase = WorkerPhase.READY
        self._drift = False
        self._drift_severity: str = DRIFT_SEVERITY_NONE
        self._drift_max_n: float = 0.0
        self._drift_fingers: Tuple[str, ...] = ()
        self._awaiting_full_release: bool = False
        self._full_release_since: Optional[float] = None
        self._stationary_release_since: Optional[float] = None
        self._stationary_release_last_fz: Dict[str, float] = {}
        self._stationary_creep_drift_n: Dict[str, float] = {}
        self._ever_responded_fingers: Set[str] = set()
        self._explicit_bag_selected: bool = False
        self._last_unloaded_fz_n: Dict[str, float] = {}
        self._last_attempt_fingers: Set[str] = set()
        self._last_attempt_release_ceiling_n: Dict[str, float] = {}
        self._z_hist: Dict[str, Deque[float]] = {}

        self.session.register_undo_hook(self._undo_hook)
        # If resuming an incomplete batch after restart with hierarchy enabled (and no active
        # explicit-bag AGE_H block), ensure an auto-generated piece is ready so squeezes record.
        if (
            self.hierarchy is not None
            and self.session.active_task is not None
            and not self.session.progress().complete
            and self._pending_age_required_bag_id is None
        ):
            self._ensure_auto_piece_for_task(self.session.active_task)

    @staticmethod
    def _frame_responding_fingers(frame: HardwareFrameSample) -> Set[str]:
        """Return finger names showing any finite non-zero force or taxel reading in ``frame``."""
        responded: Set[str] = set()
        for fname, vec in frame.forces_n.items():
            try:
                fx, fy, fz = float(vec[0]), float(vec[1]), float(vec[2])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                continue
            if abs(fx) > 1e-6 or abs(fy) > 1e-6 or abs(fz) > 1e-6:
                responded.add(str(fname))
                continue
            pts = frame.distributed_lsb.get(fname, ())
            for p in pts:
                if int(p[0]) != 0 or int(p[1]) != 0 or int(p[2]) != 0:
                    responded.add(str(fname))
                    break
        return responded

    @staticmethod
    def _pinch_to_episode_tensors(pinch: CapturedPinch) -> Any:
        from .blind_classifier import extract_episode_tensors

        names = list(pinch.finger_names)
        t_len = len(pinch.timestamps_s)
        n_f = len(names)
        # Keep live feature extraction aligned with raw NPZ tensors consumed by offline trainers
        # (calibrated qc_wrench_seq is strictly for episode QC, never for mutating raw features).
        n_tax = max((len(fr.get(n, ())) for fr in pinch.raw_taxels for n in names), default=85) or 85
        ts_arr = np.asarray(pinch.timestamps_s, dtype=np.float64)
        if t_len:
            ts_arr = ts_arr - ts_arr[0]
        tax_arr = np.zeros((t_len, n_f, n_tax, 3), dtype=np.int16)
        for ti, row in enumerate(pinch.raw_taxels):
            for fi, name in enumerate(names):
                pts = row.get(name, ())
                m = min(n_tax, len(pts))
                if m > 0:
                    tax_arr[ti, fi, :m, :] = np.asarray(pts[:m], dtype=np.int16)
        wr_arr = np.asarray(
            [[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.raw_forces],
            dtype=np.float32,
        )
        met_arr = np.asarray(
            [[m.get(n, (0.0, 0.0, 0.0)) for n in names] for m in pinch.metrics],
            dtype=np.float32,
        )
        return extract_episode_tensors(ts_arr, tax_arr, wr_arr, met_arr, finger_names=names)

    def _predict_with_online_worker(self, pinch: CapturedPinch) -> Optional[Dict[str, Any]]:
        if self.online_worker is None or not pinch.timestamps_s:
            return None
        ep = self._pinch_to_episode_tensors(pinch)
        pred = self.online_worker.adapter.predict(ep)
        return {
            "predicted_class": pred.predicted_class,
            "confidence": round(float(pred.confidence), 4),
            "is_ood": bool(pred.is_ood),
            "model_generation": int(getattr(self.online_worker.adapter.backbone, "model_generation", 1)),
        }

    # ---- small helpers -------------------------------------------------------
    def _event(self, text: str) -> None:
        self.events.append(f"{self._last_t:8.2f}s {text}")
        if len(self.events) > 500:
            del self.events[:-250]

    def _set_instruction(self, key: str, kind: str = "action", **kwargs: Any) -> None:
        changed = (key, dict(kwargs)) != (self.instruction_key, self.instruction_kwargs)
        self.instruction_key, self.instruction_kind, self.instruction_kwargs = key, kind, dict(kwargs)
        if changed:
            self._say(key, **kwargs)

    def _set_feedback(self, kind: str, key: Optional[str], **kwargs: Any) -> None:
        changed = (key, dict(kwargs)) != (self.feedback_key, self.feedback_kwargs)
        self.feedback_kind, self.feedback_key, self.feedback_kwargs = kind, key, dict(kwargs)
        if changed and key:
            self._say(key, **kwargs)

    def _set_guidance(self, key: Optional[str], **kwargs: Any) -> None:
        changed = (key, dict(kwargs)) != (self.guidance_key, self.guidance_kwargs)
        self.guidance_key, self.guidance_kwargs = key, dict(kwargs)
        if changed and key:
            self._say(key, **kwargs)

    # ---- hands-free spoken guidance ---------------------------------------------
    _INTERRUPTING_VOICE_KEYS = frozenset({
        "connect_glove", "reconnecting_glove", "release_bread", "pressure_detected_release",
        "choose_language", "language_name",
    })

    def _say(self, key: str, *, force: bool = False, interrupt: Optional[bool] = None, **kwargs: Any) -> None:
        """Speak one localised cue (offline). Never raises; skipped while choosing a language."""
        if key not in _VOICE_CUES or (self.language_selection_pending and not force):
            return
        event = (key, tuple(sorted(kwargs.items())))
        if event == self._last_voice_event and not force:
            return  # e.g. _show_feedback() sets the same key as feedback AND instruction
        last_key = self._last_voice_event[0] if self._last_voice_event else None
        if key == "pinch_bread" and last_key == "next_bread" and not force:
            return  # "Go on to the next bread." already covers the next pinch
        self._last_voice_event = event
        try:
            urgent = key in self._INTERRUPTING_VOICE_KEYS if interrupt is None else bool(interrupt)
            self.voice.say_key(key, self.lang, interrupt=urgent, **kwargs)
        except Exception as exc:  # audio must never break the sensor loop
            self._event(f"voice failed: {exc}")

    def announce(self) -> None:
        """(Re)speak the current screen: the language prompt, or the instruction + guidance."""
        if self.language_selection_pending:
            order = [self.lang] + [c for c in WORKER_LANGUAGE_CHOICES if c != self.lang]
            for i, code in enumerate(order):
                try:
                    self.voice.say_key("choose_language", code, interrupt=(i == 0))
                except Exception as exc:
                    self._event(f"voice failed: {exc}")
            return
        self._last_voice_event = None
        self._say(self.instruction_key, force=True, interrupt=False, **self.instruction_kwargs)
        if self.guidance_key:
            self._say(self.guidance_key, force=True, interrupt=False, **self.guidance_kwargs)

    def _has_valid_schedule(self) -> bool:
        """Return True iff a non-empty preassigned task schedule is loaded."""
        return bool(self.schedule is not None and len(self.schedule.tasks) > 0)

    def _enforce_piece_touch_limit(self) -> bool:
        """Enforce the 3/3 piece touch limit ONLY for explicitly scanned bag IDs (never in zero-scan task mode)."""
        if self.hierarchy is None:
            return False
        if self._explicit_bag_selected:
            return True
        return not self._has_valid_schedule()

    def _is_awaiting_bread_change(self) -> bool:
        """Disabled in continuous zero-scan worker mode (no 3/3 bread-change wall)."""
        return False

    def shift_complete(self) -> bool:
        """True when every task of today's preassigned schedule has its full specimen count."""
        if not self._has_valid_schedule():
            return False
        done = set(self._completed_batch_ids())
        return all(task.batch_id in done for task in self.schedule.tasks)

    def _calibrated(self) -> bool:
        cal = self.calibration.active_calibration
        return cal is not None and cal.is_valid

    def _idle_phase(self) -> WorkerPhase:
        if self.pre_shift_blocked or self.glove_status != "connected":
            return WorkerPhase.DISCONNECTED
        if not self._calibrated():
            return WorkerPhase.CALIBRATING
        if self.active_negative_label is not None:
            return WorkerPhase.READY
        if self.session.active_task is None:
            return WorkerPhase.NEEDS_BATCH
        if self.session.progress().complete:
            return WorkerPhase.BATCH_COMPLETE
        return WorkerPhase.READY

    @property
    def _pending_age_required_bag_id(self) -> Optional[str]:
        """Durable missing-age block backed by `HierarchicalCollectionStateMachine` (survives restarts)."""
        if self.hierarchy is None:
            return None
        return self.hierarchy.pending_age_required_bag_id

    def _enter_idle(self) -> None:
        phase = self._idle_phase()
        self.phase = phase
        if phase == WorkerPhase.READY:
            self.calibration.prompt_pinch_bread()
            if self.active_negative_label is not None:
                self._set_instruction("pinch_bread", "action")
                self._set_feedback("info", None)
            elif self._pending_age_required_bag_id is not None:
                self._set_instruction("specimen_age_required", "warning")
                self._set_guidance("specimen_age_required_detail", piece=self._pending_age_required_bag_id)
                self._set_feedback("info", None)
            else:
                if self._enforce_piece_touch_limit():
                    hier_sum = self.hierarchy.summary()
                    t_lim = int(hier_sum.get("touches_per_piece") or 0)
                    t_done = int(hier_sum.get("accepted_touches_on_checkpoint") or 0)
                    phys_id = hier_sum.get("physical_specimen_id")
                    if t_lim > 0 and t_done >= t_lim and phys_id:
                        self._set_instruction("piece_touch_limit_reached", "warning", limit=t_lim)
                        self._set_guidance("piece_touch_limit_detail", piece=str(phys_id), limit=t_lim)
                        self._set_feedback("info", None)
                        return
                self._set_instruction("pinch_bread", "action")
                prog = self.session.progress()
                self._set_feedback("info", "next_specimen", index=prog.next_specimen_index, target=prog.target)
        elif phase == WorkerPhase.NEEDS_BATCH:
            if self._has_valid_schedule():
                self._set_instruction("batch_select_prompt", "warning")
                self._set_guidance(None)
            else:
                self._set_instruction("batch_scan_prompt", "error")
                if self.guidance_key != "protocol_interleave_prompt":
                    self._set_guidance("schedule_missing_supervisor_detail")
        elif phase == WorkerPhase.BATCH_COMPLETE:
            if self.shift_complete():
                self._set_instruction("shift_complete", "success")
                self._set_feedback("success", "all_tasks_complete")
            else:
                self._set_instruction("batch_complete", "success", target=self.session.progress().target)
        elif phase == WorkerPhase.CALIBRATING:
            self._set_instruction("hold_hand_open", "action")
        elif phase == WorkerPhase.DISCONNECTED:
            if self.pre_shift_blocked and self.pre_shift_gate is not None:
                missing_str = ", ".join(self.pre_shift_gate.unresponsive_fingers)
                self._set_instruction("pre_shift_sensor_blocked", "error", sensors=missing_str)
                self._set_guidance("pre_shift_sensor_blocked_detail", sensors=missing_str)
            else:
                self._set_instruction("connect_glove", "error")

    @property
    def calibration_status(self) -> str:
        if self.phase == WorkerPhase.CALIBRATING and self.calibration.state == CalibrationState.CALIBRATING:
            return "calibrating"
        if not self._calibrated():
            return "required"
        if self._drift:
            return "drift_warning"
        return "ready"

    # ---- glove connection lifecycle -----------------------------------------
    def _activate_connected_glove(self, now: float) -> None:
        self.calibration.on_connected(
            fingers=self.fingers,
            glove_config_id=self._connect_glove_config_id,
            ports=self._connect_ports,
        )
        self.sensor_health.set_fingers(self.fingers)
        if self._ever_responded_fingers:
            self.sensor_health.mark_responded(self._ever_responded_fingers)
        self.sensor_health_status = SensorHealthLevel.HEALTHY.value
        self.glove_status = "connected"
        self._contact = {n: False for n in self.fingers}
        self._pre_contact_ring.clear()
        self.alerts.discard("alert_baseline_drift")
        self.alerts.discard("alert_missing_finger")
        self.alerts.discard("alert_stuck_baseline")
        self.alerts.discard("alert_dead_taxel")
        self.phase = WorkerPhase.CALIBRATING
        self._cal_retry_after = now
        self._set_feedback("success", "glove_connected")
        self._set_guidance(None)
        self._set_instruction("hold_hand_open", "action")
        self.audio.play("connected")
        self._event(f"glove connected fingers={list(self.fingers)} ports={list(self._connect_ports)}")

    def on_glove_connected(
        self,
        fingers: Sequence[str],
        *,
        glove_config_id: str = "",
        ports: Sequence[str] = (),
        now: float = 0.0,
        probe_frames: Sequence[HardwareFrameSample] = (),
        require_probe_frames: bool = False,
    ) -> None:
        """Glove (re)connected: enforce pre-shift named-sensor gate before calibration & recording."""
        self._last_t = now
        self.fingers = tuple(fingers)
        self._connect_glove_config_id = str(glove_config_id or "")
        self._connect_ports = tuple(ports)
        self._pinch = None
        self._drift = False
        self._drift_severity = DRIFT_SEVERITY_NONE
        self._drift_max_n = 0.0
        self._drift_fingers = ()
        self._awaiting_full_release = False
        self._full_release_since = None
        self._stationary_release_since = None
        self._stationary_release_last_fz.clear()
        self._stationary_creep_drift_n.clear()
        self._ever_responded_fingers.clear()
        for pf in probe_frames:
            self._ever_responded_fingers.update(self._frame_responding_fingers(pf))
        self._last_unloaded_fz_n.clear()
        self._last_attempt_fingers.clear()
        self._last_attempt_release_ceiling_n.clear()
        self.pre_shift_gate = None
        self.pre_shift_blocked = False

        if self.enforce_pre_shift_gate:
            gate = evaluate_pre_shift_sensor_gate(
                self.fingers,
                expected_fingers=self.expected_fingers,
                probe_frames=probe_frames,
                require_probe_frames=require_probe_frames,
            )
            self.pre_shift_gate = gate
            self.diagnostics["pre_shift_sensor_gate"] = gate.to_dict()
            if not gate.passed:
                self.pre_shift_blocked = True
                self.glove_status = "connected"
                self.sensor_health_status = SensorHealthLevel.FAULT.value
                self.phase = WorkerPhase.DISCONNECTED
                self.alerts.add("alert_missing_finger")
                missing_str = ", ".join(gate.unresponsive_fingers)
                self._set_instruction("pre_shift_sensor_blocked", "error", sensors=missing_str)
                self._set_guidance("pre_shift_sensor_blocked_detail", sensors=missing_str)
                self._set_feedback("error", "missing_finger")
                self.audio.play("error")
                self._event(f"pre-shift sensor gate REFUSED: {gate.message_en} | {gate.message_id}")
                return

        self._activate_connected_glove(now)

    def reevaluate_pre_shift_gate(
        self,
        probe_frames: Sequence[HardwareFrameSample],
        *,
        now: Optional[float] = None,
        require_probe_frames: bool = True,
    ) -> PreShiftSensorGateResult:
        """Re-evaluate the pre-shift named-sensor gate without requiring a USB replug.

        Clears ``pre_shift_blocked`` ONLY after a fresh passing evaluation on real frames.
        """
        t_now = self._last_t if now is None else float(now)
        self._last_t = t_now
        for pf in probe_frames:
            self._ever_responded_fingers.update(self._frame_responding_fingers(pf))
        if self._ever_responded_fingers:
            self.sensor_health.mark_responded(self._ever_responded_fingers)
        gate = evaluate_pre_shift_sensor_gate(
            self.fingers,
            expected_fingers=self.expected_fingers,
            probe_frames=probe_frames,
            require_probe_frames=require_probe_frames,
        )
        self.pre_shift_gate = gate
        self.diagnostics["pre_shift_sensor_gate"] = gate.to_dict()
        if gate.passed:
            was_blocked = self.pre_shift_blocked
            self.pre_shift_blocked = False
            if was_blocked:
                self._event(f"pre-shift sensor gate PASSED on re-evaluation ({list(gate.expected_fingers)})")
                self._activate_connected_glove(t_now)
        else:
            self.pre_shift_blocked = True
            self.sensor_health_status = SensorHealthLevel.FAULT.value
            self.phase = WorkerPhase.DISCONNECTED
            missing_str = ", ".join(gate.unresponsive_fingers)
            self._set_instruction("pre_shift_sensor_blocked", "error", sensors=missing_str)
            self._set_guidance("pre_shift_sensor_blocked_detail", sensors=missing_str)
        return gate

    def on_glove_disconnected(self, *, reconnecting: bool = True, now: float = 0.0) -> None:
        self._last_t = now
        was_connected = self.glove_status == "connected"
        self.calibration.on_disconnected()
        self._pinch = None
        self._pre_contact_ring.clear()
        self._recent_fz_history.clear()
        self._drift = False
        self._drift_severity = DRIFT_SEVERITY_NONE
        self._drift_max_n = 0.0
        self._drift_fingers = ()
        self._awaiting_full_release = False
        self._full_release_since = None
        self._stationary_release_since = None
        self._stationary_release_last_fz.clear()
        self._stationary_creep_drift_n.clear()
        self._ever_responded_fingers.clear()
        self._last_unloaded_fz_n.clear()
        self._last_attempt_fingers.clear()
        self._last_attempt_release_ceiling_n.clear()
        self.pre_shift_blocked = False
        self.glove_status = "reconnecting" if reconnecting else "disconnected"
        self.phase = WorkerPhase.DISCONNECTED
        self._set_instruction("reconnecting_glove" if reconnecting else "connect_glove", "error")
        self._set_feedback("", None)
        self._set_guidance(None)
        if was_connected:
            self.audio.play("error")
            self._event("glove disconnected")

    def _is_fully_released(self, reading: CalibratedReading) -> bool:
        """Return True iff every participating fingertip is truly unloaded.

        Uses canonical ``is_fingertip_contact`` (``self._contact``) plus a force-above-ceiling
        check anchored to each finger's pre-contact resting baseline (no single-taxel trap on
        drifting/creeping gloves, and no mid-hold ``_drift_fingers`` bypass).
        """
        if any(self._contact.values()):
            return False
        check_fingers = self._last_attempt_fingers or set(self.fingers)
        for name in check_fingers:
            fz = float(reading.calibrated_forces_n.get(name, (0.0, 0.0, 0.0))[2])
            ceiling = float(self._last_attempt_release_ceiling_n.get(name, self.cfg.contact_threshold_n))
            if fz >= (max(ceiling, self.cfg.contact_threshold_n) + 0.15):
                return False
        return True

    def _clear_full_release_lock(self, *, preserve_unloaded_baseline: bool = False) -> None:
        self._awaiting_full_release = False
        self._full_release_since = None
        self._stationary_release_since = None
        self._stationary_release_last_fz.clear()
        if not preserve_unloaded_baseline:
            self._last_unloaded_fz_n.clear()
        self._last_attempt_fingers.clear()
        self._last_attempt_release_ceiling_n.clear()

    # ---- frame processing ---------------------------------------------------
    def process_frame(self, frame: HardwareFrameSample, now: Optional[float] = None) -> Optional[CalibratedReading]:
        t_now = float(frame.timestamp_s if now is None else now)
        self._last_t = t_now
        if self.pre_shift_blocked or self.phase == WorkerPhase.DISCONNECTED or self.language_selection_pending:
            return None  # blocked by pre-shift sensor gate, disconnected, or waiting for language choice
        self._last_frame = frame
        self._recent_fz_history.append({n: float(v[2]) for n, v in frame.forces_n.items()})

        missing = [n for n in self.fingers if n not in frame.forces_n]
        if missing:
            self.alerts.add("alert_missing_finger")
        else:
            self.alerts.discard("alert_missing_finger")

        responded_now = self._frame_responding_fingers(frame)
        if responded_now:
            newly_responded = responded_now - self._ever_responded_fingers
            if newly_responded:
                self._ever_responded_fingers.update(newly_responded)
                self.sensor_health.mark_responded(newly_responded)

        if self.phase == WorkerPhase.CALIBRATING:
            self._step_calibration(frame, t_now)
            return self.calibration.apply(frame)

        # Never classify mid-pinch or unbroken-hold bread force as resting baseline drift (C1 & C2).
        in_active_interaction = (
            (self.phase == WorkerPhase.PINCHING)
            or self._awaiting_full_release
            or any(self._contact.values())
        )
        reading = self.calibration.apply(frame, in_contact=(True if in_active_interaction else None))
        health_report = self.sensor_health.update(
            raw_forces_n=reading.raw_forces_n,
            raw_taxels_lsb=reading.raw_distributed_lsb,
            calibrated_forces_n=reading.calibrated_forces_n,
            calibrated_taxels_lsb=reading.calibrated_distributed_lsb,
            faulted_fingers=frame.faulted_fingers,
            in_contact=(True if in_active_interaction else None),
        )
        self.sensor_health_status = health_report.status.value
        for h_key in ("alert_stuck_baseline", "alert_dead_taxel"):
            if h_key in health_report.alert_keys:
                self.alerts.add(h_key)
            else:
                self.alerts.discard(h_key)
        self._update_diagnostics(frame, reading)
        if not in_active_interaction:
            # Update/clear any post-release stationary creep drift tracked across recovery frames
            for fn in list(self._stationary_creep_drift_n):
                cfz_abs = abs(float(reading.calibrated_forces_n.get(fn, (0.0, 0.0, 0.0))[2]))
                if cfz_abs < DEFAULT_DRIFT_MINOR_THRESHOLD_N * 0.5:
                    self._stationary_creep_drift_n.pop(fn, None)
                elif cfz_abs < float(self.cfg.stationary_release_max_fz_n):
                    self._stationary_creep_drift_n[fn] = cfz_abs

            cur_sev = reading.drift_severity
            cur_max = float(reading.drift_max_n)
            if _DRIFT_SEVERITY_RANK.get(health_report.drift_severity, 0) > _DRIFT_SEVERITY_RANK.get(cur_sev, 0):
                cur_sev = health_report.drift_severity
                cur_max = max(cur_max, float(health_report.max_drift_n))
            elif health_report.has_drift:
                cur_max = max(cur_max, float(health_report.max_drift_n))
            if self._stationary_creep_drift_n:
                creep_max = max(self._stationary_creep_drift_n.values())
                creep_sev = classify_drift_severity(creep_max)
                if _DRIFT_SEVERITY_RANK.get(creep_sev, 0) > _DRIFT_SEVERITY_RANK.get(cur_sev, 0):
                    cur_sev = creep_sev
                cur_max = max(cur_max, creep_max)
            self._drift_severity = cur_sev
            self._drift_max_n = cur_max
            drift_fset = (
                set(reading.drift_fingers)
                | {fn for fn, fr in health_report.per_finger.items() if fr.drift_detected}
                | set(self._stationary_creep_drift_n.keys())
            )
            self._drift_fingers = tuple(sorted(drift_fset))
            has_any_drift = bool(reading.drift_detected or health_report.has_drift or self._stationary_creep_drift_n)
            if has_any_drift and not self._drift:
                self._drift = True
                self.alerts.add("alert_baseline_drift")
                self._set_guidance("baseline_drift")
                self._event(f"baseline drift ({cur_sev}, {cur_max:.2f}N) on {list(self._drift_fingers)}")
            elif (not has_any_drift) and self._drift:
                self._drift = False
                self.alerts.discard("alert_baseline_drift")

        # Merge single-frame health faults with multi-frame SensorHealthMonitor channel faults
        # (zero_stuck on 3/4-finger gloves ONLY if channel never responded, missing, non-finite) (C3).
        # Note: saturation is already enforced by reading.sensor_health (25.4 N) + max_peak_n (24.0 N),
        # and dead_taxels_critical is tracked as a sensor-health alert rather than blocking healthy
        # localized bread-tip pinches.
        faults = {n for n, h in reading.sensor_health.items() if not h.ok}
        for fname, f_rep in health_report.per_finger.items():
            if f_rep.missing or ("non_finite_reading" in f_rep.issues):
                faults.add(fname)
            elif (
                f_rep.zero_stuck
                and len(self.fingers) >= 3
                and (fname not in self._ever_responded_fingers)
            ):
                faults.add(fname)

        any_contact = False
        for name in self.fingers:
            force = reading.calibrated_forces_n.get(name, (0.0, 0.0, 0.0))
            pts = reading.calibrated_distributed_lsb.get(name, [])
            touching = is_fingertip_contact(
                float(force[2]),
                pts,
                threshold_n=self.cfg.contact_threshold_n,
                threshold_lsb=self.cfg.contact_threshold_lsb,
                holding=self._contact.get(name, False),
                relaxed=False,
            )
            self._contact[name] = touching
            any_contact = any_contact or touching

        # Enforce full-release latch before starting another attempt (Requirement 5 & 6; D1 & C2).
        if self._awaiting_full_release:
            if self._is_fully_released(reading):
                self._stationary_release_since = None
                self._stationary_release_last_fz.clear()
                if self._full_release_since is None:
                    self._full_release_since = t_now
                elif t_now - self._full_release_since >= self.cfg.release_debounce_s:
                    self._clear_full_release_lock()
            else:
                self._full_release_since = None
                # Stationary post-release creep timeout (D1): when canonical contact is absent and
                # every participating finger sits steady below stationary_release_max_fz_n (up to
                # severe drift threshold 2.5 N, covering 0.45-2.49 N elastomer/glove creep) for
                # stationary_release_timeout_s, record any elevated creep as resting drift, update
                # unloaded baseline, and clear the lock so later real pinches are never dropped.
                check_f = self._last_attempt_fingers or set(self.fingers)
                cur_fzs = {
                    fn: float(reading.calibrated_forces_n.get(fn, (0.0, 0.0, 0.0))[2])
                    for fn in check_f
                }
                below_creep_cap = (not any_contact) and all(
                    fz < float(self.cfg.stationary_release_max_fz_n) for fz in cur_fzs.values()
                )
                is_stationary = bool(self._stationary_release_last_fz) and all(
                    abs(cur_fzs[fn] - self._stationary_release_last_fz.get(fn, cur_fzs[fn]))
                    <= float(self.cfg.stationary_release_delta_n)
                    for fn in check_f
                )
                self._stationary_release_last_fz = cur_fzs
                if below_creep_cap and is_stationary:
                    if self._stationary_release_since is None:
                        self._stationary_release_since = t_now
                    elif t_now - self._stationary_release_since >= float(self.cfg.stationary_release_timeout_s):
                        for fn in self.fingers:
                            fz_all = max(0.0, float(reading.calibrated_forces_n.get(fn, (0.0, 0.0, 0.0))[2]))
                            if fz_all < float(self.cfg.stationary_release_max_fz_n):
                                self._last_unloaded_fz_n[fn] = fz_all
                            if fz_all >= DEFAULT_DRIFT_MINOR_THRESHOLD_N and fz_all < float(
                                self.cfg.stationary_release_max_fz_n
                            ):
                                self._stationary_creep_drift_n[fn] = fz_all
                        if self._stationary_creep_drift_n:
                            creep_max = max(self._stationary_creep_drift_n.values())
                            creep_sev = classify_drift_severity(creep_max)
                            if _DRIFT_SEVERITY_RANK.get(creep_sev, 0) > _DRIFT_SEVERITY_RANK.get(
                                self._drift_severity, 0
                            ):
                                self._drift_severity = creep_sev
                            self._drift_max_n = max(self._drift_max_n, creep_max)
                            self._drift_fingers = tuple(
                                sorted(set(self._drift_fingers) | set(self._stationary_creep_drift_n.keys()))
                            )
                            self._drift = True
                            self.alerts.add("alert_baseline_drift")
                        self._clear_full_release_lock(preserve_unloaded_baseline=True)
                        self._event("full-release lock cleared after stationary post-release baseline")
                elif below_creep_cap:
                    self._stationary_release_since = t_now
                else:
                    self._stationary_release_since = None
                if self._awaiting_full_release and t_now >= self._feedback_until and self.instruction_key != "release_bread":
                    self._set_instruction("release_bread", "warning")

        if self.phase == WorkerPhase.PAUSED:
            return reading

        if self.phase == WorkerPhase.FEEDBACK:
            if any_contact:
                self._awaiting_full_release = True
                self._full_release_since = None
            self.tick(t_now)
            return reading

        if self.phase in (WorkerPhase.READY, WorkerPhase.NEEDS_BATCH, WorkerPhase.BATCH_COMPLETE):
            if any_contact and not self._awaiting_full_release:
                frame_prov = normalize_source_provenance(getattr(frame, "source_provenance", None))
                frame_is_replay = bool(
                    self.replay_mode
                    or getattr(frame, "is_replay", False)
                    or frame_prov == SourceProvenance.RECORDED_REPLAY.value
                )
                # Keep only contiguous recent unloaded frames so synthetic timestamp jumps
                # never introduce artificial abnormal_sampling_gaps (> 0.08 s).
                contiguous_pre: List[
                    Tuple[
                        float,
                        Dict[str, Tuple[float, float, float]],
                        Dict[str, Tuple[Tuple[int, int, int], ...]],
                        Dict[str, Tuple[float, float, float]],
                        Dict[str, Tuple[Tuple[int, int, int], ...]],
                        Dict[str, Tuple[float, float, float]],
                    ]
                ] = []
                if self._pre_contact_ring and int(self.cfg.pre_contact_buffer_frames) > 0:
                    next_t = t_now
                    for item in reversed(self._pre_contact_ring):
                        dt = next_t - float(item[0])
                        if 0.0 <= dt <= 0.075:
                            contiguous_pre.append(item)
                            next_t = float(item[0])
                        else:
                            break
                    contiguous_pre.reverse()
                self._pre_contact_ring.clear()

                pre_baseline: Dict[str, float] = {}
                if contiguous_pre:
                    for fname in self.fingers:
                        vals = [
                            max(0.0, float(item[3].get(fname, (0.0, 0.0, 0.0))[2]))
                            for item in contiguous_pre
                        ]
                        pre_baseline[fname] = round(float(np.median(vals)), 4)

                _f_cnt, _active_f, layout_grade, degraded_layout = classify_finger_layout(self.fingers)
                if self.pre_shift_gate is not None and self.pre_shift_gate.finger_layout_grade:
                    layout_grade = self.pre_shift_gate.finger_layout_grade
                    degraded_layout = bool(self.pre_shift_gate.degraded_layout)

                self._pinch = CapturedPinch(
                    finger_names=self.fingers,
                    calibration_id=reading.calibration_id,
                    timestamps_s=[item[0] for item in contiguous_pre],
                    raw_forces=[item[1] for item in contiguous_pre],
                    raw_taxels=[item[2] for item in contiguous_pre],
                    cal_forces=[item[3] for item in contiguous_pre],
                    cal_taxels=[item[4] for item in contiguous_pre],
                    metrics=[item[5] for item in contiguous_pre],
                    contact_start_s=t_now,
                    pre_contact_frames=len(contiguous_pre),
                    pre_contact_baseline_fz_n=pre_baseline,
                    is_replay=frame_is_replay,
                    source_provenance=(
                        SourceProvenance.RECORDED_REPLAY.value
                        if frame_is_replay
                        else (frame_prov or SourceProvenance.ORIGINAL_PHYSICAL.value)
                    ),
                    source_specimen_id=getattr(frame, "source_specimen_id", None),
                    drift_severity=self._drift_severity,
                    drift_max_n=self._drift_max_n,
                    drift_fingers=self._drift_fingers,
                    finger_layout_grade=layout_grade,
                    degraded_layout=degraded_layout,
                    session_responded_fingers=set(self._ever_responded_fingers),
                )
                self._pinch_start_t = t_now
                self._release_t = None
                self._pinch_flat_since = None
                self._pinch_flat_last_fz.clear()
                self.phase = WorkerPhase.PINCHING
                self._set_feedback("", None)
                if self.cfg.guided_hold_s > 0:
                    self._set_instruction("hold_pinch", "action")
                self._event("pinch started")
            elif (not any_contact) and (not self._awaiting_full_release) and int(self.cfg.pre_contact_buffer_frames) > 0:
                for fname in self.fingers:
                    fz_u = max(0.0, float(reading.calibrated_forces_n.get(fname, (0.0, 0.0, 0.0))[2]))
                    if fz_u < float(self.cfg.stationary_release_max_fz_n):
                        self._last_unloaded_fz_n[fname] = fz_u
                self._pre_contact_ring.append(
                    (
                        t_now,
                        dict(reading.raw_forces_n),
                        {n: tuple(pts) for n, pts in reading.raw_distributed_lsb.items()},
                        dict(reading.calibrated_forces_n),
                        {n: tuple(pts) for n, pts in reading.calibrated_distributed_lsb.items()},
                        {
                            n: self.metrics_fn(
                                n,
                                reading.calibrated_forces_n.get(n, (0.0, 0.0, 0.0)),
                                reading.calibrated_distributed_lsb.get(n, ()),
                            )
                            for n in self.fingers
                        },
                    )
                )

        if self.phase == WorkerPhase.PINCHING and self._pinch is not None:
            p = self._pinch
            frame_prov = normalize_source_provenance(getattr(frame, "source_provenance", None))
            if self.replay_mode or getattr(frame, "is_replay", False) or frame_prov == SourceProvenance.RECORDED_REPLAY.value:
                p.is_replay = True
                p.source_provenance = SourceProvenance.RECORDED_REPLAY.value
            elif frame_prov and not p.is_replay and p.source_provenance == SourceProvenance.ORIGINAL_PHYSICAL.value:
                p.source_provenance = frame_prov
            if not p.source_specimen_id and getattr(frame, "source_specimen_id", None):
                p.source_specimen_id = getattr(frame, "source_specimen_id", None)
            p.timestamps_s.append(t_now)
            p.raw_forces.append(dict(reading.raw_forces_n))
            p.raw_taxels.append(dict(reading.raw_distributed_lsb))
            p.cal_forces.append(dict(reading.calibrated_forces_n))
            p.cal_taxels.append(
                {n: tuple(pts) for n, pts in reading.calibrated_distributed_lsb.items()}
            )
            p.metrics.append(
                {
                    n: self.metrics_fn(
                        n,
                        reading.calibrated_forces_n.get(n, (0.0, 0.0, 0.0)),
                        reading.calibrated_distributed_lsb.get(n, ()),
                    )
                    for n in self.fingers
                }
            )
            p.contact_fingers.update(n for n, c in self._contact.items() if c)
            p.sensor_faults.update(faults)
            p.session_responded_fingers = set(self._ever_responded_fingers)
            if any_contact:
                p.last_contact_s = t_now
                self._release_t = None
                hold_s = max(self.cfg.min_pinch_s, self.cfg.guided_hold_s)
                if t_now - self._pinch_start_t >= hold_s and self.instruction_key != "release_bread":
                    self.calibration.prompt_release_bread()
                    self._set_instruction("release_bread", "action")
                # Escape hatch for drifted sensors staying flat above contact_threshold_n after release:
                # once past max_pinch_s, if all fingers stay flat (<=0.12 N delta) for >=0.8 s, finalize
                # cleanly instead of deadlocking permanently on "Release the bread.".
                if (t_now - self._pinch_start_t) >= float(self.cfg.max_pinch_s):
                    cur_pinch_fzs = {
                        fn: float(reading.calibrated_forces_n.get(fn, (0.0, 0.0, 0.0))[2])
                        for fn in self.fingers
                    }
                    flat_now = bool(self._pinch_flat_last_fz) and all(
                        abs(cur_pinch_fzs[fn] - self._pinch_flat_last_fz.get(fn, cur_pinch_fzs[fn])) <= 0.12
                        for fn in self.fingers
                    )
                    self._pinch_flat_last_fz = cur_pinch_fzs
                    if flat_now:
                        if self._pinch_flat_since is None:
                            self._pinch_flat_since = t_now
                        elif (t_now - self._pinch_flat_since) >= 0.8:
                            self._pinch_flat_since = None
                            self._pinch_flat_last_fz.clear()
                            self._event("pinch auto-finalized after flat drifted baseline past max_pinch_s")
                            self._finalize_pinch(t_now)
                    else:
                        self._pinch_flat_since = t_now
            else:
                self._pinch_flat_since = None
                self._pinch_flat_last_fz.clear()
                if self._release_t is None:
                    self._release_t = t_now
                elif t_now - self._release_t >= self.cfg.release_debounce_s:
                    self._finalize_pinch(t_now)
        return reading

    def _step_calibration(self, frame: HardwareFrameSample, t_now: float) -> None:
        cal = self.calibration
        if cal.state != CalibrationState.CALIBRATING:
            if t_now < self._cal_retry_after:
                return
            out = cal.start_calibration(frame)
            if not out.accepted:
                self._cal_retry_after = t_now + 0.5
                if out.refused_under_pressure:
                    self._set_instruction("release_bread", "warning")
                    self._set_guidance("pressure_detected_release")
                else:
                    self._set_instruction("try_again", "error")
                    self._set_guidance(out.guidance_key)
                return
            self._set_instruction("hold_hand_open", "action")
            return
        out = cal.feed_calibration_sample(frame)
        if out.completed:
            self._drift = False
            self._drift_severity = DRIFT_SEVERITY_NONE
            self._drift_max_n = 0.0
            self._drift_fingers = ()
            self._stationary_creep_drift_n.clear()
            self._awaiting_full_release = False
            self._full_release_since = None
            self._last_attempt_fingers.clear()
            self._last_attempt_release_ceiling_n.clear()
            self._pre_contact_ring.clear()
            self.alerts.discard("alert_baseline_drift")
            self.alerts.discard("alert_stuck_baseline")
            self.alerts.discard("alert_recalibration_refused_under_load")
            if out.calibration is not None:
                self.sensor_health.on_calibrated(out.calibration.baseline_forces_n)
            self._session_last_class = None
            self._session_class_streak = 0
            self.sensor_health_status = SensorHealthLevel.HEALTHY.value
            if self._pending_age_required_bag_id is not None:
                self._set_guidance("specimen_age_required_detail", piece=self._pending_age_required_bag_id)
            else:
                self._set_guidance("protocol_interleave_prompt")
            self.audio.play("calibrated")
            self._event(f"calibration complete {out.calibration.calibration_id if out.calibration else ''}")
            if self.on_calibrated is not None and out.calibration is not None:
                try:
                    self.on_calibrated(out.calibration)
                except Exception as exc:
                    self._event(f"calibration persist failed: {exc}")
            self._show_feedback("success", "calibration_complete", t_now, takeover=True)
        elif not out.accepted:
            self._cal_retry_after = t_now + self.cfg.calibration_retry_s
            if out.refused_under_pressure:
                self._set_instruction("release_bread", "warning")
                self._set_guidance("pressure_detected_release")
            else:
                self._set_instruction("try_again", "error")
                self._set_guidance(out.guidance_key)
            self._event(f"calibration retry: {out.reason}")

    _FEEDBACK_PHASES = (
        WorkerPhase.READY,
        WorkerPhase.NEEDS_BATCH,
        WorkerPhase.BATCH_COMPLETE,
        WorkerPhase.FEEDBACK,
        WorkerPhase.PINCHING,
    )

    def _show_feedback(self, kind: str, key: str, t_now: float, *, takeover: bool = False, **kwargs: Any) -> None:
        """Show a result. Takes over the big instruction only from idle-like phases (or after calibration)."""
        self._set_feedback(kind, key, **kwargs)
        if takeover or self.phase in self._FEEDBACK_PHASES:
            self.phase = WorkerPhase.FEEDBACK
            self._feedback_until = t_now + self.cfg.feedback_hold_s
            self._set_instruction(key, kind if kind in ("success", "error", "warning") else "info", **kwargs)

    def tick(self, now: float) -> None:
        """Advance timers without a new frame (feedback hold expiry, language selector, sync)."""
        self._last_t = float(now)
        if self.language_selection_pending:
            if self._language_selection_started is None:
                self._language_selection_started = float(now)
            elif now - self._language_selection_started >= self.language_selection_timeout_s:
                # Never block a hands-free worker: keep the admin default and save it.
                self.choose_language(self.lang, source="first_launch_timeout")
        status = self.sync.status
        if status != self._last_sync_status:
            if (
                self._last_sync_status == "syncing"
                and status == "synced"
                and self.sync.pending == 0
            ):
                self._set_feedback("success", "all_data_sent")
                self._event("all queued data uploaded")
            self._last_sync_status = status
        if (
            self.phase == WorkerPhase.FEEDBACK
            and now >= self._feedback_until
            and not any(self._contact.values())
            and not self._awaiting_full_release
        ):
            self._enter_idle()

    @staticmethod
    def _qc_reason_to_guidance(reason_codes: Sequence[str], pinch: CapturedPinch, cfg: WorkerQualityConfig) -> str:
        reasons = set(str(r) for r in reason_codes)
        if "incomplete_release" in reasons:
            return "quality_incomplete_release"
        if "insufficient_contact" in reasons or "accidental_touches" in reasons:
            return "quality_too_light"
        if "unusable_contact_duration" in reasons:
            return "quality_too_long" if pinch.duration_s > cfg.max_pinch_s else "quality_too_short"
        if "excessive_sensor_saturation" in reasons:
            return "quality_too_hard"
        if "excessive_movement_artefacts" in reasons:
            return "hand_moved_retry"
        return "quality_sensor_fault"

    @staticmethod
    def _resolve_sink_qc(sink: Optional[EpisodeSink], data_ref: Optional[str]) -> Optional[Dict[str, Any]]:
        """Read structured QC status from ``sink.last_qc_result`` (or saved ``_meta.json`` fallback)."""
        if sink is not None:
            qc_res = getattr(sink, "last_qc_result", None)
            if isinstance(qc_res, Mapping):
                return dict(qc_res)
        if data_ref:
            try:
                p = Path(data_ref)
                meta_p = p.with_name(f"{p.stem}_meta.json")
                if meta_p.exists():
                    import json

                    raw = json.loads(meta_p.read_text(encoding="utf-8"))
                    dq = raw.get("data_quality_status") if isinstance(raw, Mapping) else None
                    if isinstance(dq, Mapping):
                        st = str(dq.get("status", "")).strip().upper()
                        elig = bool(dq.get("training_eligible", st in ("GOLD", "SILVER")))
                        return {
                            "status": st,
                            "training_eligible": elig,
                            "reason_codes": tuple(str(r) for r in (dq.get("reason_codes") or ())),
                        }
            except Exception:
                return None
        return None

    def _finalize_pinch(self, t_now: float) -> None:
        pinch = self._pinch
        self._pinch = None
        self._release_t = None
        assert pinch is not None
        # Compute post-release unloaded recovery baseline across the release-debounce tail
        if pinch.cal_forces and pinch.finger_names:
            tail_k = max(1, min(3, len(pinch.cal_forces)))
            pinch.post_release_recovery_fz_n = {
                fname: round(
                    float(
                        np.mean(
                            [
                                max(0.0, float(fr.get(fname, (0.0, 0.0, 0.0))[2]))
                                for fr in pinch.cal_forces[-tail_k:]
                            ]
                        )
                    ),
                    4,
                )
                for fname in pinch.finger_names
            }
        # Latch full-release guard if any participating finger has not yet returned to resting baseline
        # so one continuous contact can NEVER trigger repeated rejection counting.
        self._last_attempt_fingers = set(pinch.contact_fingers or self.fingers)
        self._last_attempt_release_ceiling_n = {
            fname: max(
                self.cfg.contact_threshold_n,
                max(
                    float(pinch.pre_contact_baseline_fz_n.get(fname, 0.0)),
                    float(self._last_unloaded_fz_n.get(fname, 0.0)),
                )
                + 0.15,
            )
            for fname in self.fingers
        }
        still_loaded = any(self._contact.values())
        if not still_loaded and pinch.cal_forces:
            last_cal = pinch.cal_forces[-1]
            for fname in self._last_attempt_fingers:
                fz_tail = float(last_cal.get(fname, (0.0, 0.0, 0.0))[2])
                ceiling = self._last_attempt_release_ceiling_n.get(fname, self.cfg.contact_threshold_n)
                if fz_tail >= (max(ceiling, self.cfg.contact_threshold_n) + 0.15):
                    still_loaded = True
                    break
        if still_loaded:
            self._awaiting_full_release = True
            self._full_release_since = None
            self._stationary_release_since = None
            self._stationary_release_last_fz.clear()
        if self.pre_shift_blocked:
            self.audio.play("error")
            self._event("pinch refused (pre-shift named-sensor gate blocked)")
            return

        # Isolated non-bread negative-class path: saves raw 91 Hz tactile NPZ + phase_labels + aruco_uv
        # under NEG-* ID with real episode QC (never hard-coded GOLD), NEVER mixes with bread
        # physical_specimen_id and NEVER increments bread specimen counts.
        if self.active_negative_label is not None:
            is_air_pinch = self.active_negative_label == "negative|air_pinch"
            accepted_neg, reason_neg, _summary_neg = assess_pinch_quality(pinch, self.cfg)
            if is_air_pinch and reason_neg in ("quality_too_light", "quality_one_finger"):
                accepted_neg, reason_neg = True, ""
            if accepted_neg and self.negative_session is not None:
                eff_neg_action = validate_exploration_action(self.exploration_action)
                names = list(pinch.finger_names)
                cal_wr_seq = (
                    [[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.cal_forces]
                    if len(pinch.cal_forces) == len(pinch.timestamps_s)
                    else None
                )
                neg_rec = self.negative_session.record_negative_episode(
                    self.active_negative_label,
                    timestamps_s=pinch.timestamps_s,
                    finger_names=names,
                    raw_taxels_seq=[[list(fr.get(n, ())) for n in names] for fr in pinch.raw_taxels],
                    raw_wrench_seq=[[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.raw_forces],
                    metrics_seq=[[m.get(n, (0.0, 0.0, 0.0)) for n in names] for m in pinch.metrics],
                    qc_wrench_seq=cal_wr_seq,
                    operator_id=self.session.worker_id or self.negative_session.operator_id,
                    calibration_id=str(pinch.calibration_id or self.negative_session.calibration_id),
                    calibration_valid=self._calibrated(),
                    sensor_faults=sorted(pinch.sensor_faults),
                    exploration_action=eff_neg_action,
                )
                if neg_rec.training_eligible:
                    if self.on_negative_recorded is not None:
                        try:
                            self.on_negative_recorded(neg_rec)
                        except Exception as exc:
                            self._event(f"negative sync hook failed: {exc}")
                    self.calibration.mark_sample_recorded()
                    self.audio.play("sample_accepted")
                    self._set_guidance(None)
                    self._show_feedback("success", "sample_recorded", t_now)
                    self._event(
                        f"negative control recorded {neg_rec.negative_recording_id} "
                        f"({neg_rec.negative_label}, qc={neg_rec.qc_status}) -> {neg_rec.data_ref}"
                    )
                else:
                    neg_guidance = self._qc_reason_to_guidance(neg_rec.qc_reason_codes, pinch, self.cfg)
                    self.calibration.mark_try_again(neg_guidance)
                    self.audio.play("sample_rejected")
                    self._set_guidance(neg_guidance)
                    self._show_feedback("error", "try_again", t_now)
                    self._event(
                        f"negative control quarantined {neg_rec.negative_recording_id} "
                        f"(qc={neg_rec.qc_status}: {list(neg_rec.qc_reason_codes)})"
                    )
            else:
                self.calibration.mark_try_again(reason_neg)
                self.audio.play("sample_rejected")
                self._set_guidance(reason_neg or None)
                self._show_feedback("error", "try_again", t_now)
                self._event(f"negative control rejected ({reason_neg})")
            return

        if not self.session.can_record:
            if self.session.active_task is not None:
                key = "batch_complete"
                kwargs: Dict[str, Any] = {"target": self.session.progress().target}
                self._set_guidance(None)
            elif self._has_valid_schedule():
                key = "batch_not_ready_no_record"
                kwargs = {}
                self._set_guidance(None)
            else:
                key = "schedule_missing_supervisor"
                kwargs = {}
                self._set_guidance("schedule_missing_supervisor_detail")
            self.audio.play("error")
            self._show_feedback("warning", key, t_now, **kwargs)
            self._event(f"pinch ignored ({key})")
            return

        # When specimen hierarchy is active (always true on live worker path), NEVER fall back to
        # auto-incrementing progress.next_specimen_id: require an explicit toko-bungkus-loaf-potong
        # physical identity before recording, and enforce the durable max-touches limit (3) per
        # (physical_specimen_id, age_tag) across app restarts.
        active_ident: Optional[SpecimenIdentity] = None
        if self.hierarchy is not None:
            pending_age_bag = self._pending_age_required_bag_id
            if pending_age_bag is not None:
                self.audio.play("error")
                self._set_guidance("specimen_age_required_detail", piece=pending_age_bag)
                self._show_feedback("warning", "specimen_age_required", t_now)
                self._event(
                    f"pinch refused (AGE_H required for new specimen {pending_age_bag}; do not record)"
                )
                return
            active_ident = self.hierarchy.active_identity()
            if active_ident is None:
                if (
                    (not self._explicit_bag_selected)
                    and self.session.active_task is not None
                    and self._has_valid_schedule()
                ):
                    active_ident = self._ensure_auto_piece_for_task(self.session.active_task)
            if active_ident is None:
                self.audio.play("error")
                self._set_guidance(None)
                self._show_feedback("warning", "batch_not_ready_no_record", t_now)
                self._event("pinch ignored (no active physical_specimen_id selected)")
                return
            if self._enforce_piece_touch_limit():
                hier_sum = self.hierarchy.summary()
                touches_limit = int(hier_sum.get("touches_per_piece") or 0)
                touches_done = int(hier_sum.get("accepted_touches_on_checkpoint") or 0)
                if touches_limit > 0 and touches_done >= touches_limit:
                    self.audio.play("error")
                    self._set_guidance(
                        "piece_touch_limit_detail",
                        piece=active_ident.physical_specimen_id,
                        limit=touches_limit,
                    )
                    self._show_feedback("warning", "piece_touch_limit_reached", t_now, limit=touches_limit)
                    self._event(
                        f"pinch refused (piece {active_ident.physical_specimen_id} @ {active_ident.age_tag} "
                        f"reached {touches_done}/{touches_limit} persistent touch limit; awaiting operator piece switch)"
                    )
                    return

        accepted, reason, summary = assess_pinch_quality(pinch, self.cfg)
        blocking_fault = bool(summary.get("blocking_fault", False))
        training_eligible = bool(summary.get("training_eligible", False))
        training_eligibility_reasons: List[str] = list(summary.get("training_eligibility_reasons") or ())
        recording_saved = False
        prediction: Optional[Dict[str, Any]] = None
        if accepted and self.predictor is not None:
            try:
                prediction = self.predictor(pinch)
            except Exception as exc:
                self._event(f"predictor failed: {exc}")
        # Section 6 hard guard: predictions are framed by the decision policy BEFORE they reach
        # the journal, the dataset sink, the HUD or the event log (never a production gate verdict).
        prediction = self.decision_policy.frame_prediction(prediction)
        if prediction is not None:
            self._event(
                f"model feedback {prediction.get('predicted_class', prediction.get('label', '?'))} "
                f"(decision_mode={prediction['decision_mode']}, "
                f"autonomous_decision_allowed={prediction['autonomous_decision_allowed']})"
            )
        data_ref: Optional[str] = None
        qc_info: Optional[Dict[str, Any]] = None
        progress = self.session.progress()
        eff_is_replay = bool(self.replay_mode or pinch.is_replay)
        eff_prov = (
            SourceProvenance.RECORDED_REPLAY.value
            if eff_is_replay
            else (pinch.source_provenance or SourceProvenance.ORIGINAL_PHYSICAL.value)
        )
        eff_action = validate_exploration_action(
            self.exploration_action
            if self.exploration_action is not None
            else (self.hierarchy.active_exploration_action if self.hierarchy is not None else None)
        )
        # Requirement 2: ALWAYS persist every detected pinch attempt with raw sensor data,
        # pre-contact frames, QC flags, quality grade, and explicit training eligibility
        # (never drop a detected attempt silently).
        if self.episode_sink is not None:
            task = self.session.active_task
            assert task is not None
            hier_meta: Dict[str, Any] = {}
            if self.hierarchy is not None and active_ident is not None:
                h_sum_now = self.hierarchy.summary()
                hier_meta = active_ident.to_episode_metadata(
                    session_id=self.hierarchy.session_id,
                    operator_id=self.session.worker_id or self.hierarchy.worker_id,
                    glove_id=self.hierarchy.glove_id,
                    product_identity=task.product.product_id,
                    verified_condition=task.verified_condition.value,
                    label_source=task.label_provenance.value,
                    calibration_id=str(pinch.calibration_id or self.hierarchy.calibration_id),
                    exploration_action=eff_action,
                    split_tag=str(h_sum_now.get("split_tag") or "train"),
                )
                age_known = bool(h_sum_now.get("storage_age_known", True))
                hier_meta["storage_age_known"] = age_known
                hier_meta["storage_age_status"] = "known" if age_known else "unknown"
                if not age_known:
                    hier_meta["storage_duration_hours"] = None
                    hier_meta["age_hours"] = None
                    hier_meta["age_tag"] = "HUNK"
                    if isinstance(hier_meta.get("specimen_hierarchy"), dict):
                        hier_meta["specimen_hierarchy"]["storage_duration_hours"] = None
                        hier_meta["specimen_hierarchy"]["age_hours"] = None
                        hier_meta["specimen_hierarchy"]["age_tag"] = "HUNK"
                        hier_meta["specimen_hierarchy"]["storage_age_known"] = False
                        hier_meta["specimen_hierarchy"]["storage_age_status"] = "unknown"
            base_spec_id = (
                active_ident.physical_specimen_id
                if active_ident is not None
                else progress.next_specimen_id
            )
            cal_obj = self.calibration.active_calibration
            tare_offset_meta: Dict[str, Any] = (
                {
                    fname: [round(float(v), 4) for v in vec]
                    for fname, vec in cal_obj.baseline_forces_n.items()
                }
                if cal_obj is not None and getattr(cal_obj, "baseline_forces_n", None)
                else {}
            )
            meta = {
                **task.to_dict(),
                "specimen_id": base_spec_id,
                "specimen_index": progress.next_specimen_index,
                "ground_truth_label": task.ground_truth_label,
                "quality": summary,
                "quality_grade": summary["quality_grade"],
                "qc_flags": list(summary["qc_flags"]),
                "finger_count": int(summary["finger_count"]),
                "active_fingers": list(summary["active_fingers"]),
                "active_finger_count": int(summary["active_finger_count"]),
                "finger_layout_grade": str(summary["finger_layout_grade"]),
                "degraded_layout": bool(summary["degraded_layout"]),
                "drift_severity": str(summary["drift_severity"]),
                "drift_max_n": float(summary["drift_max_n"]),
                "drift_fingers": list(summary["drift_fingers"]),
                "blocking_fault": blocking_fault,
                "recording_saved": True,
                "training_eligible": training_eligible,
                "training_eligibility_reasons": list(training_eligibility_reasons),
                "collection_quality_schema_version": COLLECTION_QUALITY_SCHEMA_VERSION,
                "model_prediction_before_update": prediction,
                "calibration_id": pinch.calibration_id,
                "tare_offset": tare_offset_meta,
                "pre_contact_frames": int(pinch.pre_contact_frames),
                "pre_contact_baseline_fz_n": dict(pinch.pre_contact_baseline_fz_n),
                "post_release_recovery_fz_n": dict(pinch.post_release_recovery_fz_n),
                "worker_id": self.session.worker_id,
                "exploration_action": eff_action,
                "action_type": eff_action,
                "is_replay": eff_is_replay,
                "source_provenance": eff_prov,
                "original_source_provenance": eff_prov,
                "source_specimen_id": pinch.source_specimen_id,
                **hier_meta,
                **self.decision_policy.to_metadata(),
            }
            try:
                data_ref = self.episode_sink(pinch, meta)
            except Exception as exc:
                accepted, reason = False, "quality_sensor_fault"
                recording_saved = False
                training_eligible = False
                if "data_save_error" not in training_eligibility_reasons:
                    training_eligibility_reasons.append("data_save_error")
                summary["data_save_error"] = str(exc)
                summary["recording_saved"] = False
                summary["training_eligible"] = False
                summary["training_eligibility_reasons"] = list(training_eligibility_reasons)
                self._event(f"episode save failed: {exc}")
            else:
                recording_saved = True
                summary["recording_saved"] = True
                qc_info = self._resolve_sink_qc(self.episode_sink, data_ref)
                if qc_info is not None:
                    qc_status = str(qc_info.get("status", "")).strip().upper()
                    qc_eligible = bool(qc_info.get("training_eligible", False))
                    qc_reasons = tuple(str(r) for r in (qc_info.get("reason_codes") or ()))
                    summary["qc_status"] = qc_status
                    summary["qc_training_eligible"] = qc_eligible
                    summary["qc_reason_codes"] = list(qc_reasons)
                    if qc_reasons:
                        summary["qc_flags"] = list(dict.fromkeys([*summary["qc_flags"], *qc_reasons]))
                    if not qc_eligible or qc_status not in ("GOLD", "SILVER"):
                        training_eligible = False
                        for r in qc_reasons:
                            if r not in training_eligibility_reasons:
                                training_eligibility_reasons.append(r)
                        if not qc_reasons and f"qc_status:{qc_status}" not in training_eligibility_reasons:
                            training_eligibility_reasons.append(f"qc_status:{qc_status}")
                        has_blocking_qc = any(r in _BLOCKING_QC_REASONS for r in qc_reasons)
                        if has_blocking_qc:
                            blocking_fault = True
                            accepted = False
                            summary["blocking_fault"] = True
                            summary["quality_grade"] = QUALITY_GRADE_BLOCKED
                            reason = reason or self._qc_reason_to_guidance(qc_reasons, pinch, self.cfg)
                            self._event(f"qc blocked ({qc_status}: {list(qc_reasons)})")
                        else:
                            # Non-blocking QC flag (e.g. minor/moderate drift baseline offset,
                            # incomplete_release, abnormal_sampling_gaps): keep raw recording SAVED,
                            # mark training_eligible=False so degraded recordings are never auto-admitted.
                            if summary["quality_grade"] == QUALITY_GRADE_GOLD:
                                summary["quality_grade"] = QUALITY_GRADE_DEGRADED_MODERATE
                            self._event(f"saved non-training-eligible ({qc_status}: {list(qc_reasons)})")
                summary["training_eligible"] = training_eligible
                summary["training_eligibility_reasons"] = list(dict.fromkeys(training_eligibility_reasons))
        else:
            recording_saved = bool(accepted)
            summary["recording_saved"] = recording_saved
            summary["training_eligible"] = training_eligible
            summary["training_eligibility_reasons"] = list(dict.fromkeys(training_eligibility_reasons))

        try:
            rec = self.session.record_episode(
                accepted=accepted,
                reject_reason=reason,
                quality=summary,
                model_prediction=prediction,
                data_ref=data_ref,
                recording_saved=recording_saved,
                training_eligible=training_eligible,
                training_eligibility_reasons=summary["training_eligibility_reasons"],
                quality_grade=str(summary.get("quality_grade") or ""),
                qc_flags=summary.get("qc_flags") or (),
                finger_count=int(summary.get("finger_count") or 0),
                active_fingers=summary.get("active_fingers") or (),
            )
        except BatchNotReadyError:
            self._show_feedback("warning", "batch_not_ready_no_record", t_now)
            return
        if self.hierarchy is not None and active_ident is not None:
            try:
                self.hierarchy.complete_touch(
                    accepted=accepted,
                    episode_id=rec.episode_id,
                    reject_reason=reason,
                    qc_status=str(summary.get("qc_status") or ""),
                    calibration_id=str(pinch.calibration_id or self.hierarchy.calibration_id),
                    exploration_action=eff_action,
                    metadata={"specimen_id": active_ident.physical_specimen_id},
                )
            except Exception as exc:
                self._event(f"hierarchy touch sync skipped: {exc}")
        if accepted:
            qc_ok_for_tier1 = bool(training_eligible) and (
                qc_info is None
                or (
                    bool(qc_info.get("training_eligible", False))
                    and str(qc_info.get("status", "")).strip().upper() in ("GOLD", "SILVER")
                )
            )
            prov_ok_for_tier1 = self.allow_replay_online_learning or (
                not eff_is_replay
                and eff_prov in (
                    SourceProvenance.ORIGINAL_PHYSICAL.value,
                    SourceProvenance.CORRECTED_LABEL.value,
                )
            )
            if self.online_worker is not None and self.session.active_task is not None and qc_ok_for_tier1:
                target_label = self.session.active_task.ground_truth_label
                model_classes = list(getattr(getattr(self.online_worker, "adapter", None), "class_names", ()))
                if not self.online_learning_enabled:
                    self._tier1_skipped_episode_ids.add(rec.episode_id)
                    self.tier1_rejected_updates.append(
                        {
                            "episode_id": rec.episode_id,
                            "label": target_label,
                            "reason": "online_learning_disabled",
                            "active_model_classes": model_classes,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        }
                    )
                    self._event("tier1 online update skipped (online_learning_disabled)")
                elif not prov_ok_for_tier1:
                    self._tier1_skipped_episode_ids.add(rec.episode_id)
                    self.tier1_rejected_updates.append(
                        {
                            "episode_id": rec.episode_id,
                            "label": target_label,
                            "reason": f"non_physical_provenance:{eff_prov}",
                            "active_model_classes": model_classes,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        }
                    )
                    self._event(
                        f"tier1 online update skipped (replay={eff_is_replay}, provenance={eff_prov})"
                    )
                else:
                    vocab_ok, vocab_reason = check_label_vocabulary_compatibility(
                        target_label,
                        model_classes,
                        allow_new_non_condition_classes=False,
                    )
                    if not vocab_ok:
                        self._tier1_skipped_episode_ids.add(rec.episode_id)
                        self.tier1_rejected_updates.append(
                            {
                                "episode_id": rec.episode_id,
                                "label": target_label,
                                "reason": vocab_reason,
                                "active_model_classes": model_classes,
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                            }
                        )
                        self._event(
                            f"tier1 online update blocked ({vocab_reason}): label={target_label!r}"
                        )
                    else:
                        try:
                            ep_tensors = self._pinch_to_episode_tensors(pinch)
                            qc_tier = (
                                str(qc_info.get("status", "GOLD")).strip().upper()
                                if qc_info is not None
                                else "GOLD"
                            )
                            self.online_worker.submit_update(
                                ep_tensors,
                                target_label,
                                trust_tier=qc_tier if qc_tier in ("GOLD", "SILVER") else "GOLD",
                                was_correction=False,
                                episode_id=rec.episode_id,
                            )
                        except Exception as exc:
                            self._event(f"tier1 online submit failed: {exc}")
            self.last_model_feedback = dict(prediction) if prediction is not None else None
            self.calibration.mark_sample_recorded()
            self.sync.mark_new_data(1)
            self.audio.play("sample_accepted")
            # Anti-shortcut-leakage tracking: warn if a calibration/session stays single-class
            if self.session.active_task is not None:
                cls_key = (
                    self.session.active_task.product.product_id,
                    self.session.active_task.verified_condition.value,
                )
                if cls_key == self._session_last_class:
                    self._session_class_streak += 1
                else:
                    self._session_last_class = cls_key
                    self._session_class_streak = 1
            hit_piece_limit = False
            if self._enforce_piece_touch_limit() and active_ident is not None:
                post_sum = self.hierarchy.summary()
                t_lim = int(post_sum.get("touches_per_piece") or 0)
                t_done = int(post_sum.get("accepted_touches_on_checkpoint") or 0)
                if t_lim > 0 and t_done >= t_lim:
                    hit_piece_limit = True
                    self._set_guidance(
                        "piece_touch_limit_detail",
                        piece=active_ident.physical_specimen_id,
                        limit=t_lim,
                    )
            if not hit_piece_limit:
                if self._session_class_streak >= 3:
                    self._set_guidance("single_class_interleave_warning", count=self._session_class_streak)
                else:
                    self._set_guidance(None)
            self._event(f"accepted {rec.specimen_id} peak={summary['peak_fz_n']}N")
            prog = self.session.progress()
            if prog.complete:
                self.audio.play("batch_complete")
                self._show_feedback("success", "batch_complete", t_now, target=prog.target)
                if self.shift_complete():
                    self._set_instruction("shift_complete", "success")
                    self._set_feedback("success", "all_tasks_complete")
                    self._event("shift complete: every scheduled batch recorded")
                if self.on_batch_complete is not None:
                    try:
                        self.on_batch_complete(prog.batch_id or "")
                    except Exception as exc:
                        self._event(f"batch-complete hook failed: {exc}")
            else:
                if training_eligible:
                    self._show_feedback("success", "sample_recorded", t_now)
                else:
                    self._show_feedback("warning", "sample_saved_degraded", t_now)
                self._say("next_bread")
        else:
            if recording_saved:
                self.sync.mark_new_data(1)
            self.calibration.mark_try_again(reason)
            self.audio.play("sample_rejected")
            self._set_guidance(reason or None)
            self._show_feedback("error", "try_again", t_now)
            self._event(f"rejected ({reason}, saved={recording_saved})")

    # ---- worker actions -----------------------------------------------------
    def start_negative_collection(self, negative_label: str) -> str:
        """Enter isolated non-bread negative-class mode (never touches bread specimen counts/IDs)."""
        if self.negative_session is None:
            raise RuntimeError("No NegativeCollectionSession configured on WorkerModeController.")
        canon = validate_negative_label(negative_label)
        self.active_negative_label = canon
        if self.phase in (WorkerPhase.NEEDS_BATCH, WorkerPhase.BATCH_COMPLETE, WorkerPhase.READY):
            self._enter_idle()
        self._event(f"negative collection active: {canon}")
        return canon

    def stop_negative_collection(self) -> None:
        """Exit isolated negative-class mode and return to normal bread workflow."""
        self.active_negative_label = None
        if self.phase in (WorkerPhase.READY, WorkerPhase.NEEDS_BATCH, WorkerPhase.BATCH_COMPLETE):
            self._enter_idle()
        self._event("negative collection stopped")

    def set_exploration_action(self, action: Optional[str]) -> Optional[str]:
        """Select exploration action (e.g. ``P1``, ``P2``, ``P3``, ``squeeze``, ``slide``)."""
        if action is None or not str(action).strip():
            self.exploration_action = None
            if self.hierarchy is not None:
                self.hierarchy.set_exploration_action(None)
            return None
        canon = validate_exploration_action(action)
        self.exploration_action = canon
        if self.hierarchy is not None:
            self.hierarchy.set_exploration_action(canon)
        self._event(f"exploration action set to {canon}")
        return canon

    def select_physical_bag(
        self,
        physical_bag_id: str,
        *,
        storage_duration_hours: Optional[float] = None,
        exploration_action: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Optional[SpecimenIdentity]:
        """Explicitly select a physical specimen by ``toko-bungkus-loaf-potong`` bag ID."""
        t_now = self._last_t if now is None else float(now)
        if self.hierarchy is None:
            return None
        if self.phase == WorkerPhase.PINCHING:
            self._pinch = None
            self.phase = self._idle_phase()
        self._pre_contact_ring.clear()
        try:
            toko, bungkus, loaf, _potong = parse_physical_bag_id(physical_bag_id)
        except SpecimenIdentityError as exc:
            self.audio.play("error")
            self._event(f"invalid physical bag ID: {exc}")
            self._show_feedback("error", "batch_invalid_code", t_now)
            return None

        task = self.session.active_task
        if task is None:
            self.audio.play("error")
            self._show_feedback("warning", "batch_not_ready_no_record", t_now)
            return None

        active_b = self.hierarchy.active_batch()
        if (
            active_b is None
            or active_b.get("bakery_id") != toko
            or active_b.get("batch_id") != task.batch_id
        ):
            # Preserve an explicit batch-level age if the same batch_id already carried one;
            # NEVER turn a single piece's storage_duration_hours into a batch-wide age.
            inherited_batch_age = (
                active_b.get("batch_age_hours")
                if active_b is not None and active_b.get("batch_id") == task.batch_id
                else None
            )
            self.hierarchy.select_batch(
                bakery_id=toko,
                batch_id=task.batch_id,
                pack_id=bungkus,
                loaf_id=loaf,
                product_identity=task.product.product_id,
                verified_condition=task.verified_condition.value,
                target_pieces=task.target_specimens,
                label_provenance=task.label_provenance.value,
                storage_duration_hours=inherited_batch_age,
                start_first_piece=False,
            )
        try:
            ident = self.hierarchy.select_physical_bag(
                physical_bag_id, storage_duration_hours=storage_duration_hours
            )
        except MissingSpecimenAgeError as exc:
            blocked_bag = self._pending_age_required_bag_id or str(physical_bag_id).strip()
            self.audio.play("error")
            self._set_guidance("specimen_age_required_detail", piece=blocked_bag)
            self._show_feedback("warning", "specimen_age_required", t_now)
            msg_en = t("specimen_age_required_detail", "en", piece=blocked_bag)
            msg_id = t("specimen_age_required_detail", "id", piece=blocked_bag)
            self._event(f"age required ({exc}) | EN: {msg_en} | ID: {msg_id}")
            return None
        if exploration_action is not None:
            self.set_exploration_action(exploration_action)
        self._explicit_bag_selected = True
        if self.phase == WorkerPhase.READY:
            self._enter_idle()
        if self._session_class_streak >= 3 and self._session_last_class == (
            task.product.product_id,
            task.verified_condition.value,
        ):
            self._set_guidance("single_class_interleave_warning", count=self._session_class_streak)
        elif self.instruction_key != "piece_touch_limit_reached":
            self._set_guidance(None)
        self.audio.play("scan")
        self._event(f"physical specimen selected: {ident.physical_specimen_id} ({ident.age_tag})")
        return ident

    def handle_scan(self, code: str, now: Optional[float] = None) -> Optional[BatchSelection]:
        t_now = self._last_t if now is None else float(now)
        if self.phase == WorkerPhase.PINCHING:
            self._pinch = None  # never mix two batches inside one episode
            self.phase = self._idle_phase()
        raw_text = str(code or "").strip()
        raw_lower = raw_text.lower()
        # Worker-reachable isolated negative-control scan codes:
        # e.g. "negative|table", "NEG=negative|laptop", or "NEG_EXIT" / "negative|stop" to return to bread.
        if raw_lower in ("neg_exit", "exit_negative", "negative|stop", "negative|exit"):
            self.stop_negative_collection()
            self.audio.play("scan")
            if self._pending_age_required_bag_id is not None:
                self._set_guidance("specimen_age_required_detail", piece=self._pending_age_required_bag_id)
                self._show_feedback("warning", "specimen_age_required", t_now)
            else:
                self._show_feedback("info", "resumed", t_now)
            return None
        neg_candidate: Optional[str] = None
        if is_negative_label(raw_text):
            neg_candidate = raw_text
        elif raw_lower.startswith("neg="):
            neg_candidate = raw_text.split("=", 1)[1].strip()
        if neg_candidate is not None:
            if self.negative_session is None:
                self.audio.play("error")
                self._show_feedback("error", "batch_invalid_code", t_now)
                return None
            try:
                canon = self.start_negative_collection(neg_candidate)
            except NegativeCollectionError as exc:
                self.audio.play("error")
                self._event(f"invalid negative scan code: {exc}")
                self._show_feedback("error", "batch_invalid_code", t_now)
                return None
            self.audio.play("scan")
            self._show_feedback("success", "batch_ready", t_now)
            self._event(f"scanned negative control {canon}")
            return None

        # Any bread bag/batch scan automatically exits negative-control mode so IDs never mix.
        if self.active_negative_label is not None:
            self.stop_negative_collection()

        # Support direct physical bag QR scans (toko-bungkus-loaf-potong or BAG=toko-bungkus-loaf-potong|...)
        if self.hierarchy is not None and raw_text:
            bag_candidate: Optional[str] = None
            age_candidate: Optional[float] = None
            action_candidate: Optional[str] = None
            if "=" not in raw_text and raw_text.count("-") == 3:
                try:
                    parse_physical_bag_id(raw_text)
                    bag_candidate = raw_text
                except SpecimenIdentityError:
                    bag_candidate = None
            elif "=" in raw_text:
                kv: Dict[str, str] = {}
                for part in raw_text.replace(";", "|").split("|"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        kv[k.strip().lower()] = v.strip()
                has_batch_def = any(k in kv for k in ("prod", "product", "product_id", "product_identity", "sku"))
                bag_val = kv.get("bag") or kv.get("physical_specimen_id")
                if bag_val and not has_batch_def:
                    bag_candidate = bag_val
                    raw_age_str = (
                        kv.get("storage_duration_hours")
                        if kv.get("storage_duration_hours") not in (None, "")
                        else kv.get("age_h")
                    )
                    if raw_age_str not in (None, ""):
                        try:
                            age_candidate = float(raw_age_str)
                        except ValueError:
                            age_candidate = None
                    action_candidate = kv.get("action") or kv.get("exploration_action")
            if bag_candidate is not None:
                self.select_physical_bag(
                    bag_candidate,
                    storage_duration_hours=age_candidate,
                    exploration_action=action_candidate,
                    now=t_now,
                )
                return None
        try:
            sel = self.session.select_from_code(code, schedule=self.schedule)
        except BatchConflictError as exc:
            self.audio.play("error")
            self._event(f"batch conflict: {exc}")
            self._show_feedback("error", "batch_conflict", t_now)
            return None
        except (BatchCodeError, ValueError) as exc:
            self.audio.play("error")
            self._event(f"invalid batch code: {exc}")
            self._show_feedback("error", "batch_invalid_code", t_now)
            return None
        # If the batch QR also carried an explicit BAG=toko-bungkus-loaf-potong, bind it after batch selection.
        bag_in_batch_qr: Optional[str] = None
        age_in_batch_qr: Optional[float] = None
        action_in_batch_qr: Optional[str] = None
        if self.hierarchy is not None and "=" in raw_text:
            kv2: Dict[str, str] = {}
            for part in raw_text.replace(";", "|").split("|"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    kv2[k.strip().lower()] = v.strip()
            bag_in_batch_qr = kv2.get("bag") or kv2.get("physical_specimen_id")
            raw_age_str2 = (
                kv2.get("storage_duration_hours")
                if kv2.get("storage_duration_hours") not in (None, "")
                else kv2.get("age_h")
            )
            if raw_age_str2 not in (None, ""):
                try:
                    age_in_batch_qr = float(raw_age_str2)
                except ValueError:
                    age_in_batch_qr = None
            action_in_batch_qr = kv2.get("action") or kv2.get("exploration_action")
        out_sel = self._after_selection(
            sel,
            t_now,
            batch_age_hours=(age_in_batch_qr if not bag_in_batch_qr else None),
            auto_start_piece=(not bool(bag_in_batch_qr)) and self._has_valid_schedule(),
        )
        if bag_in_batch_qr:
            self.select_physical_bag(
                bag_in_batch_qr,
                storage_duration_hours=age_in_batch_qr,
                exploration_action=action_in_batch_qr,
                now=t_now,
            )
        elif action_in_batch_qr:
            self.set_exploration_action(action_in_batch_qr)
        return out_sel

    @staticmethod
    def _resolve_auto_piece_age_hours(
        task: Optional[BatchTask],
        *,
        batch_age_hours: Optional[float] = None,
        active_batch: Optional[Mapping[str, Any]] = None,
        current_ident: Optional[SpecimenIdentity] = None,
        current_age_known: bool = True,
    ) -> Optional[float]:
        """Return assigned storage duration (hours), or ``None`` (unknown) — NEVER fabricate age."""
        if batch_age_hours is not None:
            return float(batch_age_hours)
        if active_batch is not None and active_batch.get("batch_age_hours") is not None:
            return float(active_batch["batch_age_hours"])
        if task is not None:
            task_age = getattr(task, "storage_duration_hours", None)
            if task_age is not None:
                return float(task_age)
        if current_ident is not None and current_age_known:
            return float(current_ident.storage_duration_hours)
        return None

    @staticmethod
    def _auto_pack_id_for_batch(batch_id: str) -> str:
        """Derive a hyphen-free per-batch pack_id so different tasks never collide on P0001."""
        cleaned = re.sub(r"[^A-Za-z0-9._]+", "_", str(batch_id or "")).strip("._")
        if cleaned and cleaned[0].isalnum():
            return cleaned[:48]
        return "BKG01"

    def _ensure_auto_piece_for_task(
        self,
        task: BatchTask,
        *,
        batch_age_hours: Optional[float] = None,
    ) -> Optional[SpecimenIdentity]:
        """Ensure ``self.hierarchy`` has an active piece for ``task`` (resuming any active piece
        verbatim without silently advancing a piece that already hit its 3-touch limit)."""
        if self.hierarchy is None or self._pending_age_required_bag_id is not None:
            return None
        try:
            active_b = self.hierarchy.active_batch()
            same_batch = active_b is not None and active_b.get("batch_id") == task.batch_id
            eff_batch_age = (
                batch_age_hours
                if batch_age_hours is not None
                else getattr(task, "storage_duration_hours", None)
            )
            auto_pack = self._auto_pack_id_for_batch(task.batch_id)
            if (
                not same_batch
                or (eff_batch_age is not None and active_b.get("batch_age_hours") != eff_batch_age)
            ):
                self.hierarchy.select_batch(
                    bakery_id=(
                        active_b.get("bakery_id")
                        if same_batch and active_b is not None
                        else (task.site_id or "toko_default")
                    ),
                    batch_id=task.batch_id,
                    pack_id=auto_pack,
                    product_identity=task.product.product_id,
                    verified_condition=task.verified_condition.value,
                    target_pieces=task.target_specimens,
                    label_provenance=task.label_provenance.value,
                    storage_duration_hours=eff_batch_age,
                    start_first_piece=False,
                )
                active_b = self.hierarchy.active_batch()
            cur_ident = self.hierarchy.active_identity()
            if cur_ident is not None and cur_ident.batch_id == task.batch_id:
                # Preserve the exact active piece (including 3/3 awaiting [Sudah ganti roti]!).
                return cur_ident
            eff_age = self._resolve_auto_piece_age_hours(
                task,
                batch_age_hours=eff_batch_age,
                active_batch=active_b,
            )
            return self.hierarchy.select_piece(
                None,
                pack_id=auto_pack,
                age_hours=eff_age,
                allow_unknown_age=(eff_age is None),
            )
        except Exception as exc:
            self._event(f"hierarchy auto-piece sync skipped: {exc}")
            return None

    def _advance_to_next_auto_piece(
        self,
        task: Optional[BatchTask],
        *,
        batch_age_hours: Optional[float] = None,
    ) -> Optional[SpecimenIdentity]:
        """Advance to the next physical piece ONLY after explicit worker bread-change confirmation."""
        if self.hierarchy is None:
            return None
        try:
            active_b = self.hierarchy.active_batch()
            cur_ident = self.hierarchy.active_identity()
            cur_known = bool(self.hierarchy.summary().get("storage_age_known", True))
            eff_age = self._resolve_auto_piece_age_hours(
                task,
                batch_age_hours=batch_age_hours,
                active_batch=active_b,
                current_ident=cur_ident,
                current_age_known=cur_known,
            )
            ident = self.hierarchy.next_piece(
                age_hours=eff_age,
                allow_unknown_age=(eff_age is None),
            )
            age_label = f"{eff_age:g}h" if eff_age is not None else "unknown"
            self._event(f"worker confirmed bread change -> {ident.physical_specimen_id} (age={age_label})")
            return ident
        except Exception as exc:
            self._event(f"hierarchy bread-change advance skipped: {exc}")
            return None

    def confirm_bread_changed(self, now: Optional[float] = None) -> Optional[SpecimenIdentity]:
        """Worker clicked [Sudah ganti roti] after 3 pinches on the current piece."""
        t_now = self._last_t if now is None else float(now)
        if not self._is_awaiting_bread_change():
            return self.hierarchy.active_identity() if self.hierarchy is not None else None
        ident = self._advance_to_next_auto_piece(self.session.active_task)
        if ident is None:
            return None
        self._explicit_bag_selected = False
        self._set_guidance(None)
        self.audio.play("scan")
        self._show_feedback("success", "bread_changed_ready", t_now)
        return ident

    def _after_selection(
        self,
        sel: BatchSelection,
        t_now: float,
        *,
        batch_age_hours: Optional[float] = None,
        auto_start_piece: bool = True,
    ) -> BatchSelection:
        if self.hierarchy is not None:
            task = sel.task
            if auto_start_piece and self._pending_age_required_bag_id is None:
                self._explicit_bag_selected = False
                self._ensure_auto_piece_for_task(task, batch_age_hours=batch_age_hours)
            else:
                active_b = self.hierarchy.active_batch()
                if (
                    active_b is None
                    or active_b.get("batch_id") != task.batch_id
                    or (batch_age_hours is not None and active_b.get("batch_age_hours") != batch_age_hours)
                ):
                    try:
                        self.hierarchy.select_batch(
                            bakery_id=(
                                active_b.get("bakery_id")
                                if active_b is not None and active_b.get("batch_id") == task.batch_id
                                else (task.site_id or "toko_default")
                            ),
                            batch_id=task.batch_id,
                            product_identity=task.product.product_id,
                            verified_condition=task.verified_condition.value,
                            target_pieces=task.target_specimens,
                            label_provenance=task.label_provenance.value,
                            storage_duration_hours=batch_age_hours,
                            start_first_piece=False,
                        )
                    except Exception as exc:
                        self._event(f"hierarchy batch sync skipped: {exc}")
        self.audio.play("scan")
        self._event(f"batch {sel.task.batch_id} selected (resumed={sel.resumed})")
        if self._pending_age_required_bag_id is not None:
            # Never clear an active missing-age block on a bare batch QR rescan!
            self._set_guidance("specimen_age_required_detail", piece=self._pending_age_required_bag_id)
            self._show_feedback("warning", "specimen_age_required", t_now)
            return sel
        self._say("batch_ready")
        if sel.resumed:
            self._show_feedback("success", "batch_resumed", t_now, batch_id=sel.task.batch_id, index=sel.next_specimen_index)
        else:
            self._show_feedback("success", "batch_selected", t_now, batch_id=sel.task.batch_id, product=sel.task.product.display_name)
        return sel

    def select_next_task(self, now: Optional[float] = None) -> Optional[BatchSelection]:
        t_now = self._last_t if now is None else float(now)
        current = self.session.active_task
        # If the active session batch is NOT complete (e.g. after app restart mid-batch),
        # pressing N / "Tugas berikutnya" RESUMES it instead of skipping to the next task.
        if current is not None and not self.session.progress().complete:
            try:
                sel = self.session.select_batch(current)
            except BatchConflictError:
                self.audio.play("error")
                self._show_feedback("error", "batch_conflict", t_now)
                return None
            return self._after_selection(sel, t_now, auto_start_piece=True)
        if not self._has_valid_schedule():
            self.audio.play("error")
            self._set_guidance("schedule_missing_supervisor_detail")
            self._show_feedback("error", "schedule_missing_supervisor", t_now)
            return None
        done = {b for b in self._completed_batch_ids()}
        task = self.schedule.next_after(current.task_id if current else None, skip=done)
        if task is None:
            if self.shift_complete():
                self._set_instruction("shift_complete", "success")
                self._show_feedback("success", "all_tasks_complete", t_now)
            else:
                self._show_feedback("warning", "no_assigned_tasks", t_now)
            return None
        try:
            sel = self.session.select_batch(task)
        except BatchConflictError:
            self.audio.play("error")
            self._show_feedback("error", "batch_conflict", t_now)
            return None
        return self._after_selection(sel, t_now, auto_start_piece=True)

    def _completed_batch_ids(self) -> List[str]:
        out = []
        for task in (self.schedule.tasks if self.schedule else ()):
            try:
                if self.session.batch_summary(task.batch_id)["complete"]:
                    out.append(task.batch_id)
            except KeyError:
                continue
        return out

    def undo(self, now: Optional[float] = None) -> Optional[EpisodeRecord]:
        t_now = self._last_t if now is None else float(now)
        validator = (
            self.validate_undo
            or getattr(self.episode_sink, "validate_undo", None)
            or getattr(getattr(self.on_undo, "__self__", None), "validate_undo", None)
        )
        if validator is not None:
            target = next((e for e in reversed(self.session.episodes()) if e.status != "undone"), None)
            if target is None:
                self.audio.play("undo")
                self._show_feedback("info", "undo_nothing", t_now)
                return None
            try:
                validator(target)
            except Exception as exc:
                self.audio.play("error")
                self._show_feedback("error", "undo_failed", t_now)
                self._event(f"undo refused for {target.episode_id}: {exc}")
                return None
        res = self.session.undo_last(reason="worker_undo")
        if res.undone is None:
            self.audio.play("undo")
            self._show_feedback("info", "undo_nothing", t_now)
            return None
        if res.hook_errors:
            self.audio.play("error")
            self._show_feedback("error", "undo_failed", t_now)
            self._event(f"undo {res.undone.episode_id} errors={list(res.hook_errors)}")
            return res.undone
        self.audio.play("undo")
        self.last_model_feedback = None
        if res.undone.specimen_id:
            self._show_feedback("warning", "undo_done", t_now, specimen_id=res.undone.specimen_id)
        else:
            self._show_feedback("warning", "undo_rejected_done", t_now)
        self._event(f"undo {res.undone.episode_id} errors=[]")
        return res.undone

    def _undo_hook(self, ep: EpisodeRecord) -> None:
        if self.hierarchy is not None:
            try:
                self.hierarchy.undo_last_touch(reason="worker_undo")
            except Exception as exc:
                self._event(f"hierarchy undo skipped: {exc}")
        if ep.status == "undone" and ep.specimen_id:
            self.sync.mark_removed(1)
            if self.online_worker is not None and ep.episode_id not in self._tier1_skipped_episode_ids:
                try:
                    self.online_worker.submit_undo()
                except Exception as exc:
                    self._event(f"tier1 online undo failed: {exc}")
        if self.on_undo is not None:
            self.on_undo(ep)

    def confirm(self, now: Optional[float] = None) -> None:
        t_now = self._last_t if now is None else float(now)
        if self._is_awaiting_bread_change():
            self.confirm_bread_changed(t_now)
            return
        spec = self.session.confirm_last(confirmed_by=self.session.worker_id or "worker")
        if spec is None:
            self._show_feedback("info", "undo_nothing", t_now)
        else:
            self._show_feedback("success", "confirm_saved", t_now)

    def _can_hardware_rezero_drift(
        self,
        frame: HardwareFrameSample,
        *,
        max_drift_n: float = 4.0,
        max_ptp_n: float = 0.25,
    ) -> bool:
        """Return True when resting force looks like stationary elastomer/clip drift (not an active squeeze)."""
        from .worker_hardware import evaluate_frame_sensor_health

        if not frame.forces_n:
            return False
        health = evaluate_frame_sensor_health(
            frame,
            expected_fingers=self.calibration.expected_fingers or None,
            saturation_threshold_n=self.calibration.saturation_threshold_n,
        )
        if any(not h.ok for h in health.values()):
            return False
        peak_raw = max(abs(float(v[2])) for v in frame.forces_n.values())
        if peak_raw > max_drift_n:
            return False
        if len(self._recent_fz_history) >= 5:
            for name in frame.forces_n:
                vals = [h[name] for h in self._recent_fz_history if name in h]
                if len(vals) >= 5 and (max(vals) - min(vals)) > max_ptp_n:
                    return False
        return True

    def request_recalibration(self, now: Optional[float] = None) -> bool:
        """Explicit recalibration (key R). Refused under active load; allows stationary drift hardware re-zero."""
        t_now = self._last_t if now is None else float(now)
        if self.glove_status != "connected":
            return False
        frame = self._last_frame
        guidance_key = "pressure_detected_release"
        reason = "recalibration refused under load"
        if self.phase == WorkerPhase.PINCHING:
            allowed = False
        elif frame is not None:
            allowed, reason, guidance_key = self.calibration.can_recalibrate(frame)
        else:
            allowed = True

        hw_rezeroed = False
        if not allowed:
            can_hw = (
                self.on_hardware_rezero is not None
                and guidance_key == "pressure_detected_release"
                and frame is not None
                and self._can_hardware_rezero_drift(frame)
            )
            if can_hw:
                try:
                    hw_rezeroed = bool(self.on_hardware_rezero())
                except Exception as exc:
                    self._event(f"hardware zero-tare failed: {exc}")
                    hw_rezeroed = False
                if hw_rezeroed:
                    allowed = True
            if not allowed:
                if guidance_key == "pressure_detected_release":
                    self.alerts.add("alert_recalibration_refused_under_load")
                else:
                    self.alerts.discard("alert_recalibration_refused_under_load")
                self._set_guidance(guidance_key)
                self.audio.play("error")
                self._event(f"recalibration refused: {reason}")
                return False
        elif self.on_hardware_rezero is not None:
            try:
                hw_rezeroed = bool(self.on_hardware_rezero())
            except Exception as exc:
                self._event(f"hardware zero-tare skipped: {exc}")

        self.alerts.discard("alert_recalibration_refused_under_load")
        self.alerts.discard("alert_baseline_drift")
        self._drift = False
        self._drift_severity = DRIFT_SEVERITY_NONE
        self._drift_max_n = 0.0
        self._drift_fingers = ()
        self._awaiting_full_release = False
        self._full_release_since = None
        self._stationary_release_since = None
        self._stationary_release_last_fz.clear()
        self._last_unloaded_fz_n.clear()
        self._last_attempt_fingers.clear()
        self._last_attempt_release_ceiling_n.clear()
        self._contact = {n: False for n in self.fingers}
        self._pinch = None
        self._release_t = None
        self.phase = WorkerPhase.CALIBRATING
        self.calibration.state = CalibrationState.CONNECTED
        self._cal_retry_after = t_now
        self._set_feedback("", None)
        self._set_instruction("hold_hand_open", "action")
        if hw_rezeroed:
            self._last_frame = None
            self._recent_fz_history.clear()
            self._event("recalibration started (hardware zero-tare applied)")
        else:
            if frame is not None:
                self._step_calibration(frame, t_now)
            self._event("recalibration started")
        return True

    def toggle_pause(self, now: Optional[float] = None) -> bool:
        t_now = self._last_t if now is None else float(now)
        if self.phase == WorkerPhase.PAUSED:
            self.phase = self._resume_phase
            self._set_feedback("info", "resumed")
            self._enter_idle()
            return False
        self._resume_phase = self._idle_phase()
        self._pinch = None
        self.phase = WorkerPhase.PAUSED
        self._set_instruction("paused", "info")
        self._set_feedback("", None)
        self._event(f"paused at {t_now:.2f}s")
        return True

    def _apply_language(self, lang: str) -> None:
        self.lang = normalize_language(lang)
        self.calibration.set_prompt_overrides(prompt_overrides_for(self.lang))

    def _persist_language(self, source: str) -> None:
        if self.on_language_change is None:
            return
        try:
            self.on_language_change(self.lang, source)
        except Exception as exc:
            self._event(f"language preference not saved: {exc}")

    def switch_language(self, lang: Optional[str] = None) -> str:
        self._apply_language(normalize_language(lang) if lang else next_language(self.lang))
        if self.language_selection_pending:
            # Previewing on the first-launch selector: speak the language name, do not save yet.
            self._say("language_name", force=True)
            return self.lang
        # Live switch: never touches the phase, calibration or batch session (no progress lost).
        self._set_feedback("info", "language_switched", language=t("language_name", self.lang))
        self._say("language_name", force=True)
        self._persist_language("worker_switch")
        self.announce()  # re-speak the current instruction + guidance in the new language
        return self.lang

    def choose_language(self, lang: Optional[str] = None, *, source: str = "first_launch") -> str:
        """Complete the first-launch selector (tile tap / 1-4 key / Confirm / timeout) and persist it."""
        self._apply_language(lang or self.lang)
        was_pending = self.language_selection_pending
        self.language_selection_pending = False
        self._persist_language(source)
        self._event(f"language chosen: {self.lang} ({source})")
        if was_pending:
            self._set_feedback("success", "language_saved", language=t("language_name", self.lang))
            self.announce()
        return self.lang

    def handle_action(self, action: str, now: Optional[float] = None) -> None:
        if action.startswith("lang_"):
            code = action[len("lang_"):]
            if code in WORKER_LANGUAGE_CHOICES:
                if self.language_selection_pending:
                    self.choose_language(code)
                else:
                    self.switch_language(code)
            return
        if self.language_selection_pending:
            if action == "language":
                self.switch_language()
            elif action == "confirm":
                self.choose_language(self.lang)
            elif action == "quit":
                self.quit_requested = True
            return
        if action == "undo":
            self.undo(now)
        elif action == "recalibrate":
            self.request_recalibration(now)
        elif action == "pause":
            self.toggle_pause(now)
        elif action == "language":
            self.switch_language()
        elif action == "confirm":
            self.confirm(now)
        elif action == "changed_bread":
            self.confirm_bread_changed(now)
        elif action == "next_task":
            self.select_next_task(now)
        elif action == "quit":
            self.quit_requested = True

    # ---- HUD -----------------------------------------------------------------
    def _update_diagnostics(self, frame: HardwareFrameSample, reading: CalibratedReading) -> None:
        if not self.admin_diagnostics:
            return
        cal = self.calibration.active_calibration
        per: Dict[str, Dict[str, Any]] = {}
        for name in self.fingers:
            raw = reading.raw_forces_n.get(name, (0.0, 0.0, 0.0))
            zs = [float(p[2]) for p in reading.raw_distributed_lsb.get(name, ())]
            hist = self._z_hist.setdefault(name, deque(maxlen=91))
            hist.append(float(np.mean(zs)) if zs else 0.0)
            per[name] = {
                "raw_fz_n": raw[2],
                "baseline_fz_n": cal.baseline_forces_n.get(name, (0.0, 0.0, 0.0))[2] if cal else 0.0,
                "drift_max_n": cal.drift_max_n.get(name, 0.0) if cal else 0.0,
                "drift": bool(cal.drift_flags.get(name, False)) if cal else False,
                "taxel_var": float(np.var(np.asarray(hist))) if len(hist) > 1 else 0.0,
            }
        self.diagnostics["per_finger"] = per
        self.diagnostics["calibration_id"] = cal.calibration_id if cal else None
        if self.sensor_health.last_report is not None:
            self.diagnostics["sensor_health"] = self.sensor_health.last_report.to_dict()

    def hud_snapshot(self) -> WorkerHudSnapshot:
        prog = self.session.progress()
        diag: Dict[str, Any] = {}
        if self.admin_diagnostics:
            diag = dict(self.diagnostics)
            diag["calibration_phase"] = self.calibration.state.value
            diag["sync_log"] = list(self.sync.log)
            diag["sync_last_error"] = self.sync.last_error
            diag["sync_last_ok_utc"] = self.sync.last_ok_utc
            diag["recent_events"] = list(self.events)
            diag["batch_journal"] = str(self.session.journal_path)
            diag["recovered_events"] = self.session.recovered_events
            diag["fingers"] = list(self.fingers)
            diag.update(self.decision_policy.to_metadata())
        hier_summary = self.hierarchy.summary() if self.hierarchy is not None else {}
        hud_next_spec = (
            hier_summary.get("physical_specimen_id")
            if self.hierarchy is not None
            else prog.next_specimen_id
        )
        hud_touches_limit = int(hier_summary.get("touches_per_piece") or 0) if self._enforce_piece_touch_limit() else 0
        hud_accepted_touches = int(hier_summary.get("accepted_touches_on_checkpoint") or 0)
        hud_touch_count: Optional[int] = None
        if hier_summary.get("physical_piece_id"):
            hud_touch_count = (
                min(hud_accepted_touches, hud_touches_limit)
                if hud_touches_limit > 0
                else hud_accepted_touches
            )
        return WorkerHudSnapshot(
            lang=self.lang,
            instruction_key=self.instruction_key,
            instruction_kwargs=dict(self.instruction_kwargs),
            instruction_kind=self.instruction_kind,
            guidance_key=self.guidance_key,
            guidance_kwargs=dict(self.guidance_kwargs),
            feedback_kind=self.feedback_kind,
            feedback_key=self.feedback_key if self.feedback_key != self.instruction_key else None,
            feedback_kwargs=dict(self.feedback_kwargs),
            glove_status=self.glove_status,
            calibration_status=self.calibration_status,
            sensor_health_status=self.sensor_health_status,
            product_name=prog.product_name,
            batch_id=prog.batch_id,
            verified_condition=prog.verified_condition,
            task_id=prog.task_id,
            task_done=prog.accepted,
            task_target=prog.target,
            task_notes=(self.session.active_task.notes if self.session.active_task is not None else ""),
            next_specimen_id=hud_next_spec,
            piece_id=hier_summary.get("physical_piece_id"),
            age_hours=hier_summary.get("age_hours") if hier_summary.get("physical_piece_id") else None,
            touch_index=hud_touch_count,
            touches_per_piece=hud_touches_limit,
            accepted=prog.accepted,
            rejected=prog.rejected,
            today_accepted=prog.today_accepted,
            today_rejected=prog.today_rejected,
            saved=prog.saved,
            training_eligible=prog.training_eligible,
            today_saved=prog.today_saved,
            today_training_eligible=prog.today_training_eligible,
            sync_status=self.sync.status,
            sync_pending=self.sync.pending,
            sync_last_ok_utc=self.sync.last_ok_utc,
            sync_last_error=self.sync.last_error,
            paused=self.phase == WorkerPhase.PAUSED,
            batch_complete=prog.complete,
            awaiting_bread_change=self._is_awaiting_bread_change(),
            alerts=tuple(sorted(self.alerts)),
            diagnostics=diag,
            pilot_collection=self.decision_policy.pilot_collection,
            autonomous_decision_allowed=self.decision_policy.autonomous_decision_allowed,
            decision_mode=self.decision_policy.decision_mode,
            model_feedback=dict(self.last_model_feedback) if self.last_model_feedback else None,
            language_selection=self.language_selection_pending,
        )


# ---------------------------------------------------------------------------
# Dataset sink (real tactile tensors + verified batch metadata)
# ---------------------------------------------------------------------------


class WorkerDatasetSink:
    """Persists accepted pinches to durable 22-field ``VisuoTactileDatasetRecorder`` datasets."""

    def __init__(
        self,
        shift_dir: Path,
        *,
        device_id: str = "",
        site_id: str = "",
        session_id: str = "",
        model_version: str = "none",
        run_qc: bool = False,
        replay_mode: bool = False,
        source_provenance: Optional[str | SourceProvenance] = None,
        pilot_collection: bool = True,
        model_production_certified: bool = False,
    ) -> None:
        self.shift_dir = Path(shift_dir)
        self.decision_policy = PredictionDecisionPolicy(
            pilot_collection=bool(pilot_collection),
            model_production_certified=bool(model_production_certified),
        )
        self.device_id = str(device_id or "")
        self.site_id = str(site_id or "")
        self.session_id = str(session_id or self.shift_dir.name)
        self.model_version = str(model_version or "none")
        self.run_qc = bool(run_qc)
        self.replay_mode = bool(replay_mode)
        self.source_provenance = (
            SourceProvenance.RECORDED_REPLAY.value
            if self.replay_mode
            else (
                normalize_source_provenance(source_provenance)
                or SourceProvenance.ORIGINAL_PHYSICAL.value
            )
        )
        self._recorders: Dict[Path, Any] = {}
        self.last_qc_status: Optional[str] = None
        self.last_qc_training_eligible: Optional[bool] = None
        self.last_qc_reason_codes: Tuple[str, ...] = ()
        self.last_saved_meta: Optional[Dict[str, Any]] = None
        self.last_canonical_record: Optional[Dict[str, Any]] = None

    @property
    def last_qc_result(self) -> Optional[Dict[str, Any]]:
        if self.last_qc_status is None:
            return None
        return {
            "status": self.last_qc_status,
            "training_eligible": bool(self.last_qc_training_eligible),
            "reason_codes": self.last_qc_reason_codes,
        }

    @staticmethod
    def _dataset_root_for_npz(npz_path: Path) -> Path:
        """Resolve dataset root containing `manifest.json` (supports `episodes/` and `quarantine/.../`)."""
        cur = Path(npz_path).parent
        for _ in range(3):
            if (cur / "manifest.json").exists():
                return cur
            if cur.parent == cur:
                break
            cur = cur.parent
        return Path(npz_path).parent.parent

    @staticmethod
    def _load_valid_manifest(root: Path, episode_id: str) -> Tuple[str, List[str], int]:
        task, finger_names, n_taxels, _entry = WorkerDatasetSink._load_valid_manifest_entry(root, episode_id)
        return task, finger_names, n_taxels

    @staticmethod
    def _load_valid_manifest_entry(root: Path, episode_id: str) -> Tuple[str, List[str], int, Dict[str, Any]]:
        from .dataset_recorder import load_dataset_manifest

        mpath = root / "manifest.json"
        try:
            manifest = load_dataset_manifest(root)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot undo {episode_id}: dataset manifest missing or unreadable ({mpath}): {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise RuntimeError(
                f"Cannot undo {episode_id}: dataset manifest is not a JSON object ({mpath})"
            )
        task = manifest.get("task")
        finger_names = manifest.get("finger_names")
        n_taxels = manifest.get("n_taxels_per_finger")
        episodes = manifest.get("episodes")
        if (
            not isinstance(task, str)
            or not task.strip()
            or not isinstance(finger_names, list)
            or not finger_names
            or not all(isinstance(f, str) and f.strip() for f in finger_names)
            or isinstance(n_taxels, bool)
            or not isinstance(n_taxels, int)
            or n_taxels <= 0
            or not isinstance(episodes, list)
        ):
            raise RuntimeError(
                f"Cannot undo {episode_id}: dataset manifest metadata is incomplete or invalid ({mpath})"
            )
        entry = next((e for e in episodes if isinstance(e, dict) and e.get("episode_id") == episode_id), None)
        if entry is None:
            raise RuntimeError(
                f"Cannot undo {episode_id}: episode not found in dataset manifest ({mpath})"
            )
        return task, list(finger_names), int(n_taxels), dict(entry)

    @staticmethod
    def _validate_episode_meta_file(root: Path, episode_id: str, entry: Mapping[str, Any]) -> Path:
        """Strictly validate that the episode's `_meta.json` exists and parses as a JSON dict."""
        import json

        meta_rel = str(entry.get("meta_file", f"episodes/{episode_id}_meta.json"))
        meta_path = root / meta_rel
        if not meta_path.exists():
            raise RuntimeError(
                f"Cannot undo {episode_id}: episode metadata missing ({meta_path})"
            )
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot undo {episode_id}: episode metadata unreadable or corrupt ({meta_path}): {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise RuntimeError(
                f"Cannot undo {episode_id}: episode metadata is not a JSON object ({meta_path})"
            )
        return meta_path

    def _recorder(self, fingers: Sequence[str], n_taxels: int):
        from .dataset_recorder import VisuoTactileDatasetRecorder, load_dataset_manifest

        want_fingers = list(fingers)
        want_n_taxels = int(n_taxels)
        tag = "_".join(f.lower().replace("-", "") for f in want_fingers) or "glove"
        root = self.shift_dir / tag
        rec = self._recorders.get(root)
        if rec is not None and (
            list(rec.finger_names) != want_fingers
            or int(rec.n_taxels) != want_n_taxels
        ):
            self._recorders.pop(root, None)
            rec = None
        if rec is None:
            task = "worker_batch_ground_truth"
            mpath = root / "manifest.json"
            if mpath.exists():
                try:
                    manifest = load_dataset_manifest(root)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Existing dataset manifest is unreadable ({mpath}): {exc}"
                    ) from exc
                if not isinstance(manifest, dict):
                    raise RuntimeError(f"Existing dataset manifest is invalid ({mpath})")
                m_task = manifest.get("task")
                if isinstance(m_task, str) and m_task.strip():
                    task = m_task
                m_fingers = manifest.get("finger_names")
                m_taxels = manifest.get("n_taxels_per_finger")
                if (
                    isinstance(m_fingers, list)
                    and m_fingers
                    and list(m_fingers) != want_fingers
                ) or (
                    isinstance(m_taxels, int)
                    and not isinstance(m_taxels, bool)
                    and m_taxels > 0
                    and m_taxels != want_n_taxels
                ):
                    raise RuntimeError(
                        f"Existing dataset manifest at {mpath} expects fingers={m_fingers} "
                        f"n_taxels={m_taxels}, got fingers={want_fingers} n_taxels={want_n_taxels}"
                    )
            rec = VisuoTactileDatasetRecorder(
                root_dir=root,
                task=task,
                finger_names=want_fingers,
                n_taxels=want_n_taxels,
                device_id=self.device_id or "dev_worker",
                session_id=self.session_id,
                model_version=self.model_version,
                source_provenance=self.source_provenance,
                replay_mode=self.replay_mode,
            )
            self._recorders[root] = rec
        return rec

    def __call__(self, pinch: CapturedPinch, meta: Dict[str, Any]) -> str:
        names = list(pinch.finger_names)
        n_tax = max((len(fr.get(n, ())) for fr in pinch.raw_taxels for n in names), default=85) or 85
        rec = self._recorder(names, n_tax)
        policy = self.decision_policy.merged_with(meta)
        pred_obj = policy.frame_prediction(meta.get("model_prediction_before_update"))
        conf_val = pred_obj.get("confidence") if isinstance(pred_obj, Mapping) else None
        eff_is_replay = bool(
            self.replay_mode
            or pinch.is_replay
            or meta.get("is_replay", False)
            or normalize_source_provenance(meta.get("source_provenance")) == SourceProvenance.RECORDED_REPLAY.value
            or normalize_source_provenance(pinch.source_provenance) == SourceProvenance.RECORDED_REPLAY.value
        )
        eff_src_prov = (
            SourceProvenance.RECORDED_REPLAY.value
            if eff_is_replay
            else (
                normalize_source_provenance(meta.get("source_provenance"))
                or normalize_source_provenance(pinch.source_provenance)
                or self.source_provenance
                or SourceProvenance.ORIGINAL_PHYSICAL.value
            )
        )
        eff_orig_prov = (
            SourceProvenance.RECORDED_REPLAY.value
            if eff_is_replay
            else (
                normalize_source_provenance(meta.get("original_source_provenance"))
                or eff_src_prov
            )
        )
        eff_src_spec = meta.get("source_specimen_id") or pinch.source_specimen_id
        # Validate all explicitly provided ground-truth source fields fail-closed
        # (never silently overwrite ground_truth_source='model_prediction' with a valid default!)
        from .task_schema import is_missing_label, validate_label_source

        explicit_gt_src = meta.get("ground_truth_source")
        explicit_lbl_src = meta.get("label_source")
        explicit_prov_src = meta.get("label_provenance")
        for cand_src in (explicit_gt_src, explicit_lbl_src, explicit_prov_src):
            if cand_src is not None and str(cand_src).strip():
                validate_label_source(str(cand_src), allow_unlabelled=True)

        eff_gt_source = (
            str(explicit_gt_src).strip()
            if explicit_gt_src not in (None, "")
            else (
                str(explicit_lbl_src).strip()
                if explicit_lbl_src not in (None, "")
                else (
                    str(explicit_prov_src).strip()
                    if explicit_prov_src not in (None, "")
                    else "independent_batch_verification"
                )
            )
        )

        # Never fabricate a synthetic SKU like "bread" when product_identity is omitted!
        raw_prod_id = meta.get("product_identity")
        eff_product_id = (
            str(raw_prod_id).strip()
            if not is_missing_label(raw_prod_id)
            else "unspecified"
        )
        eff_object_label = (
            meta.get("ground_truth_label")
            or (eff_product_id if eff_product_id != "unspecified" else None)
            or "unlabelled"
        )

        cal_wrench_seq = (
            [[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.cal_forces]
            if len(pinch.cal_forces) == len(pinch.timestamps_s)
            else None
        )
        eff_phys_spec = meta.get("physical_specimen_id") or meta.get("specimen_id")
        eff_operator_id = meta.get("operator_id") or meta.get("worker_id", "")
        eff_session_id = meta.get("session_id") or self.session_id

        # Preserve PR #37 evaluate_episode_qc unchanged, while enforcing that any attempt marked
        # training_eligible=False at collection time (e.g. minor/moderate drift, 3-finger degraded
        # layout, blocking fault, or soft technique failure) is NEVER auto-admitted as GOLD/SILVER.
        pre_training_eligible = meta.get("training_eligible")
        pre_reasons = tuple(str(r) for r in (meta.get("training_eligibility_reasons") or ()) if str(r).strip())
        pre_blocking = bool(meta.get("blocking_fault", False))
        override_qc: Optional[Any] = None
        if self.run_qc and pre_training_eligible is False:
            from .episode_qc import (
                QCResult,
                QC_STATUS_REJECTED,
                QC_STATUS_REVIEW,
                RETENTION_BUCKETS,
                RETENTION_POLICY_DAYS,
                compute_raw_tactile_sha256,
                evaluate_episode_qc,
            )

            t_len = len(pinch.timestamps_s)
            ts_rel = np.asarray(pinch.timestamps_s, dtype=np.float64)
            ts_rel = ts_rel - ts_rel[0] if t_len else ts_rel
            tax_arr = np.zeros((t_len, len(names), n_tax, 3), dtype=np.int16)
            for ti, fr in enumerate(pinch.raw_taxels):
                for fi, fname in enumerate(names):
                    pts = fr.get(fname, ())
                    m_len = min(n_tax, len(pts))
                    if m_len > 0:
                        tax_arr[ti, fi, :m_len, :] = np.asarray(pts[:m_len], dtype=np.int16)
            wr_arr = np.asarray([[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.raw_forces], dtype=np.float32)
            met_arr = np.asarray([[m.get(n, (0.0, 0.0, 0.0)) for n in names] for m in pinch.metrics], dtype=np.float32)
            qc_wr_arr = np.asarray(cal_wrench_seq, dtype=np.float32) if cal_wrench_seq is not None else None
            base_qc = evaluate_episode_qc(
                timestamps_s=ts_rel,
                taxels_seq=tax_arr,
                wrench_seq=wr_arr,
                metrics_seq=met_arr,
                qc_wrench_seq=qc_wr_arr,
                ground_truth_label=meta.get("ground_truth_label"),
                ground_truth_source=eff_gt_source,
                calibration_valid=bool(meta.get("calibration_valid", True)),
                sensor_comm_ok=not bool(pinch.sensor_faults),
                sensor_faults=sorted(pinch.sensor_faults),
                seen_episode_ids=rec._seen_episode_ids,
                seen_content_hashes=rec._seen_content_hashes,
                content_sha256=compute_raw_tactile_sha256(tax_arr, wr_arr),
                action_type=str(meta.get("action_type") or "squeeze"),
                config=rec.qc_config,
            )
            merged_reasons = tuple(dict.fromkeys([*base_qc.reason_codes, *pre_reasons]))
            if base_qc.status == QC_STATUS_REJECTED or pre_blocking:
                eff_status = QC_STATUS_REJECTED
            else:
                eff_status = QC_STATUS_REVIEW
            override_qc = QCResult(
                status=eff_status,
                reason_codes=merged_reasons,
                retention_bucket=RETENTION_BUCKETS[eff_status],
                retention_days=RETENTION_POLICY_DAYS[eff_status],
                training_eligible=False,
                diagnostics=dict(base_qc.diagnostics),
            )

        meta_tier_hint = str(meta.get("trust_tier") or meta.get("quality_grade") or "").strip().upper()
        if pre_training_eligible is False:
            init_trust_tier = "UNVERIFIED"
        elif eff_gt_source.lower() in SILVER_GT_SOURCES or meta_tier_hint == "SILVER":
            init_trust_tier = "SILVER"
        elif meta_tier_hint in ("BRONZE", "DEGRADED_MINOR", "DEGRADED_MODERATE", "BLOCKED", "INVALID", "UNVERIFIED"):
            init_trust_tier = "UNVERIFIED"
        else:
            init_trust_tier = "GOLD"

        saved = rec.save_episode(
            timestamps_s=pinch.timestamps_s,
            taxels_seq=[[list(fr.get(n, ())) for n in names] for fr in pinch.raw_taxels],
            wrench_seq=[[fr.get(n, (0.0, 0.0, 0.0)) for n in names] for fr in pinch.raw_forces],
            metrics_seq=[[m.get(n, (0.0, 0.0, 0.0)) for n in names] for m in pinch.metrics],
            qc_wrench_seq=cal_wrench_seq,
            metadata={
                **meta,
                "model_prediction_before_update": pred_obj,
                **policy.to_metadata(),
                "object_label": eff_object_label,
                "product_id": eff_product_id,
                "sample_id": eff_phys_spec,
                "physical_specimen_id": eff_phys_spec,
                "operator_id": eff_operator_id,
                "device_id": self.device_id or meta.get("worker_id", "dev_worker"),
                "site_id": self.site_id or meta.get("site_id", ""),
                "session_id": eff_session_id,
                "calibration_version": str(meta.get("calibration_id") or "cal_v1"),
                "model_version": self.model_version,
                "ground_truth_source": eff_gt_source,
                "prediction": dict(pred_obj) if isinstance(pred_obj, Mapping) else None,
                "confidence": conf_val,
                "derived_features": dict(meta.get("quality") or {}),
                "trust_tier": init_trust_tier,
                "excluded_from_training": bool(meta.get("excluded_from_training", False)) or (pre_training_eligible is False),
                "calibrated_wrench_n": [[list(fr.get(n, (0.0, 0.0, 0.0))) for n in names] for fr in pinch.cal_forces],
                "is_replay": eff_is_replay,
                "recording_saved": True,
                "collection_quality_schema_version": str(
                    meta.get("collection_quality_schema_version") or COLLECTION_QUALITY_SCHEMA_VERSION
                ),
            },
            run_qc=self.run_qc,
            qc_result=override_qc,
            camera_enabled=False,
            source_provenance=eff_src_prov,
            original_source_provenance=eff_orig_prov,
            source_specimen_id=str(eff_src_spec) if eff_src_spec not in (None, "") else None,
        )
        dq = saved.get("data_quality_status")
        if isinstance(dq, Mapping):
            qc_status = str(dq.get("status", "GOLD")).strip().upper()
            qc_eligible = bool(dq.get("training_eligible", qc_status in ("GOLD", "SILVER")))
            qc_reasons = tuple(str(r) for r in (dq.get("reason_codes") or ()))
        else:
            qc_status = str(dq or "GOLD").strip().upper()
            qc_eligible = qc_status in ("GOLD", "SILVER")
            qc_reasons = ()
        if pre_training_eligible is False:
            qc_eligible = False
            qc_reasons = tuple(dict.fromkeys([*qc_reasons, *pre_reasons]))
        self.last_qc_status = qc_status
        self.last_qc_training_eligible = qc_eligible
        self.last_qc_reason_codes = qc_reasons

        # Emit and validate canonical 13-field v2.0.0 worker collection record (Section 5)
        from .worker_collection_schema import (
            build_calibration_health_snapshot,
            upgrade_legacy_record,
            validate_worker_collection_record,
        )

        cal_health_in = meta.get("calibration_and_sensor_health")
        if isinstance(cal_health_in, Mapping):
            cal_health = build_calibration_health_snapshot(
                calibration_id=str(cal_health_in.get("calibration_id") or meta.get("calibration_id") or "cal_v1"),
                calibration_timestamp=cal_health_in.get("calibration_timestamp"),
                tare_offset=cal_health_in.get("tare_offset"),
                dead_finger_flags=cal_health_in.get("dead_finger_flags"),
                active_taxel_count=cal_health_in.get("active_taxel_count", len(names) * n_tax),
                firmware_version=str(cal_health_in.get("firmware_version") or meta.get("firmware_version") or "unknown"),
                driver_version=str(cal_health_in.get("driver_version") or saved.get("software_version") or "paxini_grip_0.1.0"),
                calibration_valid=bool(cal_health_in.get("calibration_valid", True)),
                sensor_faults=tuple(cal_health_in.get("sensor_faults") or sorted(pinch.sensor_faults)),
            )
        else:
            cal_health = build_calibration_health_snapshot(
                calibration_id=str(meta.get("calibration_id") or saved.get("calibration_version") or "cal_v1"),
                calibration_timestamp=meta.get("calibration_timestamp"),
                tare_offset=meta.get("tare_offset") if isinstance(meta.get("tare_offset"), Mapping) else {},
                dead_finger_flags={n: (n in pinch.sensor_faults) for n in names},
                active_taxel_count=len(names) * n_tax,
                firmware_version=str(meta.get("firmware_version") or "unknown"),
                driver_version=str(saved.get("software_version") or "paxini_grip_0.1.0"),
                calibration_valid=bool(meta.get("calibration_valid", True)),
                sensor_faults=sorted(pinch.sensor_faults),
            )
        enriched_for_canonical = dict(saved)
        enriched_for_canonical["calibration_and_sensor_health"] = cal_health
        enriched_for_canonical["recording_saved"] = True
        enriched_for_canonical["training_eligible"] = bool(qc_eligible)
        enriched_for_canonical["training_eligibility_reasons"] = list(qc_reasons)
        enriched_for_canonical["quality_grade"] = str(
            meta.get("quality_grade") or (QUALITY_GRADE_GOLD if qc_eligible else QUALITY_GRADE_DEGRADED_MODERATE)
        )
        enriched_for_canonical["qc_flags"] = list(dict.fromkeys([*(meta.get("qc_flags") or ()), *qc_reasons]))
        enriched_for_canonical["finger_count"] = int(meta.get("finger_count") or len(names))
        enriched_for_canonical["active_fingers"] = list(meta.get("active_fingers") or sorted(pinch.contact_fingers))
        enriched_for_canonical["finger_layout_grade"] = str(meta.get("finger_layout_grade") or "")
        enriched_for_canonical["drift_severity"] = str(meta.get("drift_severity") or pinch.drift_severity)
        enriched_for_canonical["collection_quality_schema_version"] = str(
            meta.get("collection_quality_schema_version") or COLLECTION_QUALITY_SCHEMA_VERSION
        )
        canonical = upgrade_legacy_record(enriched_for_canonical)
        val_errs = validate_worker_collection_record(canonical)
        if val_errs:
            raise ValueError("Invalid canonical worker collection record: " + "; ".join(val_errs))

        # Persist additive Section 5 canonical fields cleanly onto _meta.json without breaking v1/v2 keys
        meta_file_rel = str(saved.get("meta_file") or f"episodes/{saved['episode_id']}_meta.json")
        meta_path = rec.root_dir / meta_file_rel
        if meta_path.exists():
            saved = self._sync_canonical_fields_on_disk(meta_path, canonical)

        self.last_canonical_record = canonical
        self.last_saved_meta = dict(saved)
        return str(rec.root_dir / str(saved["npz_file"]))

    @staticmethod
    def _sync_canonical_fields_on_disk(meta_path: Path, canonical: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically mirror canonical v2.0.0 fields + `worker_collection_record` onto `_meta.json`."""
        import json
        from .dataset_recorder import _atomic_write_text

        disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        disk_meta["schema_version"] = canonical["schema_version"]
        disk_meta["original_recording_id"] = canonical["original_recording_id"]
        disk_meta["product_identity"] = canonical["product_identity"]
        disk_meta["freshness"] = canonical["freshness"]
        disk_meta["proofing_condition"] = canonical["proofing_condition"]
        disk_meta["texture_firmness"] = canonical["texture_firmness"]
        disk_meta["physical_properties"] = canonical["physical_properties"]
        disk_meta["operator_pseudonym"] = canonical["operator_pseudonym"]
        disk_meta["device_pseudonym"] = canonical["device_pseudonym"]
        disk_meta["provenance"] = canonical["provenance"]
        disk_meta["calibration_and_sensor_health"] = canonical["calibration_and_sensor_health"]
        disk_meta["label_source"] = canonical["label_source"]
        disk_meta["label_corrections"] = canonical["label_corrections"]
        disk_meta["missing_label_indicators"] = canonical["missing_label_indicators"]
        disk_meta["training_eligibility_by_task"] = canonical["training_eligibility_by_task"]
        if canonical.get("training_eligible") is False:
            disk_meta["excluded_from_training"] = True
        for opt_key in (
            "collection_quality_schema_version",
            "recording_saved",
            "training_eligible",
            "training_eligibility_reasons",
            "quality_grade",
            "qc_flags",
            "finger_count",
            "active_fingers",
            "finger_layout_grade",
            "drift_severity",
        ):
            if opt_key in canonical:
                disk_meta[opt_key] = canonical[opt_key]
        disk_meta["worker_collection_record"] = canonical
        _atomic_write_text(meta_path, json.dumps(disk_meta, indent=2, default=str))
        return disk_meta

    def validate_undo(self, ep: EpisodeRecord) -> None:
        """Verify that ``ep``'s on-disk manifest AND `_meta.json` are readable and complete before committing an undo."""
        if not ep.data_ref:
            return
        path = Path(ep.data_ref)
        root = self._dataset_root_for_npz(path)
        _task, _fingers, _n_taxels, entry = self._load_valid_manifest_entry(root, path.stem)
        self._validate_episode_meta_file(root, path.stem, entry)

    def mark_undone(self, ep: EpisodeRecord) -> None:
        if not ep.data_ref:
            return
        path = Path(ep.data_ref)
        root = self._dataset_root_for_npz(path)
        task, finger_names, n_taxels, entry = self._load_valid_manifest_entry(root, path.stem)
        meta_path = self._validate_episode_meta_file(root, path.stem, entry)
        actor = ep.worker_id or self.device_id or "worker"
        reason = ep.reject_reason or "worker_undo"
        cached = self._recorders.get(root)
        if cached is not None:
            if (
                cached.task == task
                and list(cached.finger_names) == finger_names
                and int(cached.n_taxels) == n_taxels
            ):
                cached.undo_episode(path.stem, actor=actor, reason=reason)
                self._refresh_canonical_after_disk_mutation(meta_path)
                return
            self._recorders.pop(root, None)
        from .dataset_recorder import VisuoTactileDatasetRecorder

        # Never cache an undo-constructed recorder in self._recorders so it cannot be
        # reused for recording with different fingers/taxels after a restart.
        rec = VisuoTactileDatasetRecorder(
            root_dir=root,
            task=task,
            finger_names=finger_names,
            n_taxels=n_taxels,
        )
        rec.undo_episode(path.stem, actor=actor, reason=reason)
        self._refresh_canonical_after_disk_mutation(meta_path)

    def _refresh_canonical_after_disk_mutation(self, meta_path: Path) -> Optional[Dict[str, Any]]:
        """Re-sync canonical v2.0.0 top-level fields and embedded record on disk after undo/correction."""
        if not meta_path.exists():
            return None
        import json
        from .worker_collection_schema import (
            upgrade_legacy_record,
            validate_worker_collection_record,
        )

        disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        canonical = upgrade_legacy_record(disk_meta)
        val_errs = validate_worker_collection_record(canonical)
        if val_errs:
            raise ValueError("Invalid canonical record after disk mutation: " + "; ".join(val_errs))
        self._sync_canonical_fields_on_disk(meta_path, canonical)
        self.last_canonical_record = canonical
        return canonical

    def correct_episode_label(
        self,
        data_ref: Path | str,
        new_label: str,
        *,
        supervisor_id: str,
        reason: str = "",
        actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply an auditable supervisor label correction on disk (fail-closed + `corrections.jsonl`)."""
        path = Path(data_ref)
        root = self._dataset_root_for_npz(path)
        task, finger_names, n_taxels, entry = self._load_valid_manifest_entry(root, path.stem)
        meta_path = self._validate_episode_meta_file(root, path.stem, entry)
        cached = self._recorders.get(root)
        if cached is not None and (
            cached.task == task
            and list(cached.finger_names) == finger_names
            and int(cached.n_taxels) == n_taxels
        ):
            res = cached.correct_episode_label(
                path.stem,
                new_label,
                supervisor_id=supervisor_id,
                reason=reason,
                actor=actor,
            )
        else:
            from .dataset_recorder import VisuoTactileDatasetRecorder

            rec = VisuoTactileDatasetRecorder(
                root_dir=root,
                task=task,
                finger_names=finger_names,
                n_taxels=n_taxels,
            )
            res = rec.correct_episode_label(
                path.stem,
                new_label,
                supervisor_id=supervisor_id,
                reason=reason,
                actor=actor,
            )
        self._refresh_canonical_after_disk_mutation(meta_path)
        return res


def _handle_shift_undo(
    ep: EpisodeRecord,
    *,
    sink: WorkerDatasetSink,
    sync_queue: PendingSyncQueue,
    sync: SyncStatusTracker,
) -> None:
    """Mark an undone episode on disk and re-enqueue its shift so remote sync propagates the undo."""
    sink.mark_undone(ep)
    if ep.data_ref and ep.specimen_id:
        ds_root = WorkerDatasetSink._dataset_root_for_npz(Path(ep.data_ref))
        q_dir = ds_root.parent
        q_shift = q_dir.name
        sync_queue.remove(q_shift, 1)
        sync_queue.mark_dirty(q_shift, q_dir)
        sync.set_pending(sync_queue.total())


def _handle_shift_correction(
    data_ref: Path | str,
    new_label: str,
    *,
    supervisor_id: str,
    reason: str = "",
    sink: WorkerDatasetSink,
    sync_queue: PendingSyncQueue,
    sync: SyncStatusTracker,
    actor: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply a supervisor label correction on disk and re-enqueue its shift so remote sync propagates it."""
    res = sink.correct_episode_label(
        data_ref,
        new_label,
        supervisor_id=supervisor_id,
        reason=reason,
        actor=actor,
    )
    ds_root = WorkerDatasetSink._dataset_root_for_npz(Path(data_ref))
    q_dir = ds_root.parent
    q_shift = q_dir.name
    sync_queue.mark_dirty(q_shift, q_dir)
    sync.set_pending(sync_queue.total())
    return res


# Trigger background cloud sync automatically after this many accepted samples
# (in addition to startup, batch completion, periodic timer, and clean shutdown).
SYNC_BATCH_FLUSH_EVERY = 5
LEGACY_STALE_DATASET_REPO = "YiChuLau/paxini-factory-shifts"


def _redact_sync_error(exc: BaseException, token: Optional[str] = None) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if token and len(token) >= 6:
        msg = msg.replace(token, "[REDACTED]")
    return msg


def _flush_pending_sync_queue(
    *,
    sync_queue: PendingSyncQueue,
    sync: SyncStatusTracker,
    dataset_repo: str,
    worker_id: str,
    extra_files: Sequence[Path],
    token: Optional[str],
    push_fn: Optional[Callable[..., Any]] = None,
    push_negative_fn: Optional[Callable[..., Any]] = None,
) -> bool:
    """Upload all queued or undo-dirty bread shifts AND isolated negative shifts; returns True when all synced."""
    if sync_queue.total() <= 0:
        return True
    if not sync.begin():
        return False
    if push_fn is None:
        from .hf_sync import push_shift_dataset

        push_fn = push_shift_dataset
    if push_negative_fn is None:
        from .hf_sync import push_negative_dataset

        push_negative_fn = push_negative_dataset
    failed = False
    for q_key, q_kind, q_shift, q_dir, q_pending in sync_queue.items_with_kind():
        if not q_dir.exists() or q_pending <= 0:
            sync_queue.clear(q_key, q_pending)
            sync.mark_removed(q_pending)
            continue
        rev = sync_queue.dirty_rev(q_key)
        if q_kind == "negatives":
            _ep_cnt, dir_fp = PendingSyncQueue.negative_dir_fingerprint(q_dir)
        else:
            _ep_cnt, dir_fp = PendingSyncQueue.shift_dir_fingerprint(q_dir)
        try:
            if q_kind == "negatives":
                push_negative_fn(
                    q_dir,
                    dataset_repo=dataset_repo,
                    worker_id=worker_id,
                    shift_id=q_shift,
                    mode="worker_negatives",
                    token=token,
                )
            else:
                push_fn(
                    q_dir,
                    dataset_repo=dataset_repo,
                    worker_id=worker_id,
                    shift_id=q_shift,
                    mode="worker_batch",
                    extra_files=extra_files,
                    token=token,
                )
            sync_queue.clear(
                q_key,
                q_pending,
                expected_dirty_rev=rev,
                synced_fingerprint=dir_fp or None,
            )
            sync.record_upload(q_pending, note=f"{q_kind} {q_shift}")
            print(
                f"[worker-sync] uploaded {q_kind} {q_shift} ({q_pending} pending cleared) -> {dataset_repo}",
                flush=True,
            )
        except Exception as exc:
            redacted = _redact_sync_error(exc, token)
            sync.fail(exc)
            if token and len(token) >= 6:
                with sync._lock:
                    sync.last_error = redacted
            print(
                f"[worker-sync] upload failed ({sync.status}) for {q_kind} {q_shift} -> "
                f"{dataset_repo}: {redacted}",
                flush=True,
            )
            failed = True
            break
    if not failed:
        sync.set_pending(sync_queue.total())
        sync.succeed(0)
    return not failed


def sync_worker_pending_shifts(
    *,
    worker_home: Optional[Path] = None,
    dataset_repo: Optional[str] = None,
    token: Optional[str] = None,
    push_fn: Optional[Callable[..., Any]] = None,
    push_negative_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Discover offline bread shifts AND isolated negatives under ``worker_home`` and flush ``sync_queue.json``."""
    from .worker_lifecycle import (
        WorkerPaths,
        import_one_time_provisioning_file,
        load_worker_config,
        load_worker_secret_token,
    )

    paths = WorkerPaths.resolve(worker_home)
    paths.ensure_dirs()
    import_one_time_provisioning_file(paths)
    cfg = load_worker_config(paths)
    resolved_repo = (
        str(dataset_repo or "").strip()
        or (cfg.hf_dataset_repo if cfg else "")
        or os.environ.get("PAXINI_HF_DATASET_REPO", "").strip()
    )
    worker_id = (
        (cfg.device_id if cfg and cfg.device_id else "")
        or os.environ.get("USER")
        or os.environ.get("USERNAME")
        or "worker"
    )
    sync_queue = PendingSyncQueue(paths.state_dir / "sync_queue.json")
    discovered_eps = sync_queue.enqueue_untracked_shifts(paths.shifts_dir)
    discovered_negs = sync_queue.enqueue_untracked_negatives(paths.shifts_dir.parent / "negatives")
    pending_before = sync_queue.total()
    if not resolved_repo:
        return {
            "ok": False,
            "reason": "No dataset repo configured (run provision-worker --dataset-repo ...)",
            "discovered_untracked_episodes": discovered_eps,
            "discovered_untracked_negatives": discovered_negs,
            "pending_before": pending_before,
            "pending_after": pending_before,
        }
    resolved_token = token if token is not None else load_worker_secret_token(paths, config=cfg)
    if push_fn is None and push_negative_fn is None and not resolved_token:
        return {
            "ok": False,
            "dataset_repo": resolved_repo,
            "worker_id": worker_id,
            "discovered_untracked_episodes": discovered_eps,
            "discovered_untracked_negatives": discovered_negs,
            "pending_before": pending_before,
            "pending_after": pending_before,
            "status": "missing_token",
            "reason": (
                f"No HF write token configured for upload to {resolved_repo}. "
                "Provision a fine-grained dataset write token with "
                "`provision-worker --hf-token-env HF_TOKEN` (shifts remain safely saved locally)."
            ),
            "last_error": "",
            "log": [],
        }
    sync = SyncStatusTracker(enabled=True)
    if pending_before > 0:
        sync.mark_new_data(pending_before)
    journal_path = paths.state_dir / "batch_collection" / "batch_events.jsonl"
    extra_files = [journal_path] if journal_path.exists() else []
    ok = _flush_pending_sync_queue(
        sync_queue=sync_queue,
        sync=sync,
        dataset_repo=resolved_repo,
        worker_id=worker_id,
        extra_files=extra_files,
        token=resolved_token,
        push_fn=push_fn,
        push_negative_fn=push_negative_fn,
    )
    with sync._lock:
        sync_status = sync.status
        sync_last_error = sync.last_error
        sync_log = list(sync.log)
    return {
        "ok": bool(ok),
        "dataset_repo": resolved_repo,
        "worker_id": worker_id,
        "discovered_untracked_episodes": discovered_eps,
        "discovered_untracked_negatives": discovered_negs,
        "pending_before": pending_before,
        "pending_after": sync_queue.total(),
        "status": sync_status,
        "last_error": sync_last_error,
        "log": sync_log,
    }


# ---------------------------------------------------------------------------
# Live real-hardware Rerun runner
# ---------------------------------------------------------------------------


def _frame_from_workers(
    snaps,
    finger_binding,
    t_now: float,
    faults_by_worker: Optional[Mapping[int, Sequence[str]]] = None,
) -> HardwareFrameSample:
    forces: Dict[str, Tuple[float, float, float]] = {}
    dist: Dict[str, List[Tuple[int, int, int]]] = {}
    faulted: List[str] = []
    by_worker = {id(w): s for w, s in snaps}
    for display, (w, module) in finger_binding.items():
        _, f_map, d_map = by_worker[id(w)]
        if module in f_map:
            fx, fy, fz = f_map[module]
            forces[display] = (float(fx), float(fy), float(fz))
            dist[display] = [(int(p[0]), int(p[1]), int(p[2])) for p in d_map.get(module, [])]
        w_faults = (
            faults_by_worker.get(id(w), ())
            if faults_by_worker is not None
            else (w.snapshot_faults() if hasattr(w, "snapshot_faults") else ())
        )
        if module in w_faults:
            faulted.append(display)
    return HardwareFrameSample(
        timestamp_s=t_now,
        forces_n=forces,
        distributed_lsb=dist,
        faulted_fingers=tuple(sorted(set(faulted))),
    )


def _is_windows_platform() -> bool:
    return sys.platform == "win32"


def run_worker_mode(
    *,
    lang: Optional[str] = None,
    batch_qr: Optional[str] = None,
    physical_bag_id: Optional[str] = None,
    exploration_action: Optional[str] = None,
    expected_fingers: Optional[Sequence[str]] = None,
    session_id: Optional[str] = None,
    task_id: Optional[str] = None,
    task_schedule: Optional[Path] = None,
    admin_diagnostics: bool = False,
    worker_home: Optional[Path] = None,
    fallback_model: Optional[Path] = Path("models/paper_bag_tacnet.npz"),
    no_sync: bool = False,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    audio: bool = False,
    spawn: bool = True,
    controls: bool = True,
    duration: Optional[float] = None,
    sensor_part: Optional[str] = None,
    sync_interval_s: float = 120.0,
    pilot_collection: bool = True,
    disable_online_learning: bool = False,
    voice: bool = False,
    language_selector: bool = True,
) -> int:
    """Launch the dedicated real-hardware Worker Mode in Rerun (blocks until quit / Ctrl+C).

    Language precedence: ``lang`` (CLI ``--lang`` / ``--language``) > saved worker preference >
    ``PAXINI_DEFAULT_LANGUAGE`` (env or ``<worker-home>/pilot_config.env``) > provisioned
    ``default_language`` > English. When neither ``lang`` nor a saved preference exists, the
    first-launch language selector is shown (``language_selector=False`` skips it). Spoken
    guidance (``voice=True``) is 100% offline macOS ``say``; ``audio=False`` mutes everything.

    ``pilot_collection=True`` (default, CLI ``--pilot-collection``) runs the Collection-First
    Pilot: the objective is clean, independently labelled physical recordings and live model
    predictions are EXPERIMENTAL FEEDBACK ONLY. No production-certification path exists for
    worker models yet, so autonomous production PASS / FAIL decisions stay disabled even with
    ``--no-pilot-collection`` (fail-closed).
    """
    from .challenge_runner import _TerminalKeyReader
    from .rerun_ui import (
        WORKER_RERUN_APP_ID,
        WindowsRerunViewerSupervisor,
        WorkerRerunHud,
        _connect_or_spawn_rerun,
        _import_rerun,
        _require_rerun_executable,
        _safe_detach_rerun,
        compute_contact_metrics,
        compute_dome_normals,
        detect_low_ram_windows,
        ensure_rerun_on_path,
        log_finger_frame,
        resolve_surface_coords,
    )
    from .tactile_mapper import _open_boards, detect_paxini_ports
    from .worker_hardware import GloveConnectionSupervisor, HardwareAutoDetector
    from .language_prefs import resolve_worker_language, save_language_preference
    from .worker_lifecycle import (
        WorkerPaths,
        import_one_time_provisioning_file,
        load_worker_config,
        load_worker_secret_token,
        run_worker_startup,
    )

    # Defense-in-depth: honor Collection-Only Pilot environment locks (e.g. from pilot_config.env)
    if os.environ.get("PAXINI_PILOT_COLLECTION_ONLY", "").strip().lower() in ("1", "true", "yes"):
        pilot_collection = True
    if os.environ.get("PAXINI_DISABLE_ONLINE_LEARNING", "").strip().lower() in ("1", "true", "yes"):
        disable_online_learning = True

    paths = WorkerPaths.resolve(worker_home)
    paths.ensure_dirs()
    prov_import = import_one_time_provisioning_file(paths)
    if prov_import.get("imported"):
        print(
            f"[worker] Imported one-time provisioning for {prov_import.get('device_id')} "
            f"-> {prov_import.get('hf_dataset_repo')} (deleted_source={prov_import.get('deleted_source')})",
            flush=True,
        )
    cfg = load_worker_config(paths)
    lang_resolution = resolve_worker_language(
        cli_language=lang,
        worker_home=paths.root,
        provisioned_language=(cfg.default_language if cfg else None),
    )
    lang_code = lang_resolution.language
    for warning in lang_resolution.warnings:
        print(f"[worker] language: {warning}", flush=True)
    # Voice-over and audio cues are completely disabled in Worker Mode.
    spoken = SpokenGuidance(enabled=False)
    worker_id = (
        cfg.device_id
        if cfg and cfg.device_id
        else (os.environ.get("USER") or os.environ.get("USERNAME") or "worker")
    ) or "worker"

    calibration = SafeCalibrationManager(prompt_overrides=prompt_overrides_for(lang_code))
    report = run_worker_startup(
        root_dir=paths.root,
        fallback_model_path=fallback_model,
        pull_from_hf=not no_sync,
        calibration_manager=calibration,
    )
    startup_issues = [f"{c.name}: {c.detail}" for c in report.environment.checks if not c.ok]
    if not report.ok:
        print(f"[worker] Startup checks reported issues (see admin diagnostics): {report.to_summary_dict().get('model')}")
    supervisor = GloveConnectionSupervisor(HardwareAutoDetector(), calibration, state_path=paths.hardware_state_path)
    supervisor.last_discovery = report.hardware.discovery  # never overwrite persisted discovery with None

    schedule: Optional[TaskSchedule] = None
    sched_path = Path(task_schedule) if task_schedule else (paths.config_dir / "batch_tasks.json")
    if sched_path.exists():
        try:
            schedule = load_task_schedule(sched_path)
        except Exception as exc:
            print(f"[worker] Could not load task schedule {sched_path}: {exc}")

    day = datetime.now().strftime("%Y%m%d")
    shift_id = f"{day}_{worker_id}"
    shift_dir = paths.shifts_dir / shift_id
    sink = WorkerDatasetSink(
        shift_dir,
        device_id=worker_id,
        site_id=(cfg.site_id if cfg else ""),
        session_id=shift_id,
        model_version=str(report.model.version_id or "none"),
        run_qc=True,
        pilot_collection=pilot_collection,
        model_production_certified=False,
    )
    try:
        write_session_policy(
            shift_dir,
            sink.decision_policy,
            session_id=shift_id,
            worker_id=worker_id,
            model_version=str(report.model.version_id or "none"),
        )
    except OSError as exc:
        print(f"[worker] Could not write session policy metadata: {exc}")
    session = BatchCollectionSession(paths.state_dir / "batch_collection", worker_id=worker_id)
    hierarchy_session_id = (
        str(session_id).strip()
        if session_id is not None and str(session_id).strip()
        else f"{shift_id}_{datetime.now().strftime('%H%M%S')}_{uuid4().hex[:6]}"
    )
    hierarchy = HierarchicalCollectionStateMachine(
        paths.state_dir / "specimen_hierarchy",
        worker_id=worker_id,
        session_id=hierarchy_session_id,
        glove_id=worker_id,
    )
    negative_session = NegativeCollectionSession(
        paths.shifts_dir.parent / "negatives" / shift_id,
        session_id=hierarchy_session_id,
        operator_id=worker_id,
        glove_id=worker_id,
    )
    # Precedence for pre-shift expected fingertips (B1/B2/B3):
    #   1. Explicit CLI --expected-fingers / expected_fingers arg
    #   2. Saved / provisioned per-glove expected set (worker_config.json) — MUST win over global env var!
    #   3. Global PAXINI_EXPECTED_FINGERS environment variable
    #   4. None -> evaluate live connected glove's named sensors against verified layouts
    #      (Index/Middle/Ring/Little, Thumb/Index/Middle/Ring, or 2-finger Thumb/Index).
    # NEVER read stale machine-level hardware_state.json as expected_fingers because gloves rotate
    # across glove_win_01 / glove_win_02 / glove_win_03.
    # Note: evaluate_pre_shift_sensor_gate strictly validates that any explicit set is itself a verified layout.
    env_expected = os.environ.get("PAXINI_EXPECTED_FINGERS", "").strip()
    provisioned_expected: Optional[Tuple[str, ...]] = None
    if cfg is not None and getattr(cfg, "expected_fingers", None):
        cand_cfg = tuple(str(f).strip() for f in getattr(cfg, "expected_fingers") if str(f).strip())
        if cand_cfg:
            provisioned_expected = cand_cfg

    if expected_fingers is not None:
        resolved_expected_fingers: Optional[Tuple[str, ...]] = tuple(
            str(f).strip() for f in expected_fingers if str(f).strip()
        )
    elif provisioned_expected is not None:
        resolved_expected_fingers = provisioned_expected
    elif env_expected:
        resolved_expected_fingers = tuple(
            f.strip() for f in env_expected.split(",") if f.strip()
        )
    else:
        resolved_expected_fingers = None

    # Local Tier-1 non-blocking online learning worker (strictly reconciled against active backbone).
    # Disabled cleanly when --disable-online-learning is set while keeping collection & read-only
    # experimental prediction feedback fully functional.
    online_worker = None
    readonly_predictor: Optional[Predictor] = None
    online_state_path = paths.state_dir / "worker_online_state.npz"
    if report.model.ok and report.model.model is not None:
        if disable_online_learning:
            _loaded_model = report.model.model

            def _readonly_predict(pinch: CapturedPinch) -> Optional[Dict[str, Any]]:
                if not pinch.timestamps_s:
                    return None
                ep = WorkerModeController._pinch_to_episode_tensors(pinch)
                pred = _loaded_model.predict(ep)
                return {
                    "predicted_class": pred.predicted_class,
                    "confidence": round(float(pred.confidence), 4),
                    "is_ood": bool(pred.is_ood),
                    "model_generation": int(getattr(_loaded_model, "model_generation", 1)),
                }

            readonly_predictor = _readonly_predict
        else:
            try:
                from .blind_classifier import AsyncOnlineLearningWorker, OnlineRecursiveAdapter

                adapter = OnlineRecursiveAdapter(report.model.model)
                if online_state_path.exists():
                    compat = adapter.check_state_compatibility(online_state_path)
                    if compat.get("compatible"):
                        adapter.load_state(online_state_path)
                online_worker = AsyncOnlineLearningWorker(adapter, state_path=online_state_path)
            except Exception as exc:
                print(f"[worker] Tier-1 online worker unavailable (continuing read-only): {exc}")

    token = None
    dataset_repo = cfg.hf_dataset_repo if cfg else ""
    if dataset_repo.strip().lower() == LEGACY_STALE_DATASET_REPO.lower():
        print(
            f"[worker] WARNING: worker_config.json still points to retired repo {dataset_repo!r}. "
            "Re-provision with --dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz or drop paxini_provision.json.",
            flush=True,
        )
    if dataset_repo and not no_sync:
        try:
            token = load_worker_secret_token(paths, config=cfg)
        except Exception:
            token = None
    sync_enabled = bool(dataset_repo) and bool(token) and not no_sync
    if not no_sync and not sync_enabled:
        reason_detail = (
            f"no HF write token provisioned for {dataset_repo}"
            if dataset_repo
            else "no hf_dataset_repo configured in worker_config.json"
        )
        print(
            f"[worker] Cloud upload disabled ({reason_detail}); "
            "shifts stay saved locally in state/sync_queue.json until provisioned.",
            flush=True,
        )
    sync = SyncStatusTracker(enabled=sync_enabled)
    sync_queue = PendingSyncQueue(paths.state_dir / "sync_queue.json")
    sync_request = threading.Event()
    neg_root = paths.shifts_dir.parent / "negatives"
    neg_shift_dir = neg_root / shift_id
    # Always discover unsynced local shifts so the HUD displays the exact pending count
    # even before credentials are provisioned.
    sync_queue.enqueue_untracked_shifts(paths.shifts_dir)
    sync_queue.enqueue_untracked_negatives(neg_root)
    if sync_queue.total() > 0:
        sync.set_pending(sync_queue.total())  # offline / pre-provisioning data from earlier launches
        if sync.enabled:
            sync_request.set()  # flush immediately on startup instead of waiting sync_interval_s

    def _on_negative_recorded(_neg_rec: Any) -> None:
        sync_queue.add_negative(shift_id, neg_shift_dir, 1)
        sync.mark_new_data(1)

    class _QueuedSink:
        def __init__(self) -> None:
            self._since_flush = 0

        def __call__(self, pinch: CapturedPinch, meta: Dict[str, Any]) -> str:
            ref = sink(pinch, meta)
            # Enqueue every saved raw attempt (training-eligible and quarantined/degraded)
            # so raw sensor data is uploaded safely without auto-admitting degraded episodes.
            sync_queue.add(shift_id, shift_dir, 1)
            self._since_flush += 1
            if sync.enabled and self._since_flush >= SYNC_BATCH_FLUSH_EVERY:
                self._since_flush = 0
                sync_request.set()
            return ref

        @property
        def last_qc_result(self) -> Optional[Dict[str, Any]]:
            return sink.last_qc_result

        def validate_undo(self, ep: EpisodeRecord) -> None:
            sink.validate_undo(ep)

    _queued_sink = _QueuedSink()

    def _on_undo(ep: EpisodeRecord) -> None:
        _handle_shift_undo(ep, sink=sink, sync_queue=sync_queue, sync=sync)

    def _persist_calibration(_meta: CalibrationMetadata) -> None:
        hierarchy.calibration_id = str(_meta.calibration_id)
        supervisor.save_active_state()

    coords_by_name: Dict[str, np.ndarray] = {}
    normals_by_name: Dict[str, np.ndarray] = {}
    n_pts_by_name: Dict[str, int] = {}

    controller = WorkerModeController(
        session,
        lang=lang_code,
        calibration=calibration,
        audio=AudioFeedback(enabled=False),
        voice=spoken,
        language_selection=bool(language_selector) and lang_resolution.first_launch,
        on_language_change=lambda code, source: save_language_preference(paths.root, code, source=source),
        quality=WorkerQualityConfig(guided_hold_s=LIVE_GUIDED_HOLD_S),
        sync=sync,
        schedule=schedule,
        episode_sink=_queued_sink,
        predictor=readonly_predictor,
        metrics_fn=make_contact_metrics_fn(coords_by_name, n_pts_by_name),
        on_calibrated=_persist_calibration,
        on_batch_complete=lambda _bid: sync_request.set(),
        on_undo=_on_undo,
        validate_undo=sink.validate_undo,
        online_worker=online_worker,
        online_learning_enabled=(not disable_online_learning),
        admin_diagnostics=admin_diagnostics,
        pilot_collection=pilot_collection,
        model_production_certified=False,
        hierarchy=hierarchy,
        exploration_action=exploration_action,
        expected_fingers=resolved_expected_fingers,
        enforce_pre_shift_gate=True,
        negative_session=negative_session,
        on_negative_recorded=_on_negative_recorded,
    )
    # Zero-scan live flow: auto-load the first incomplete scheduled task on launch (or advance
    # past a completed prior task) so the worker immediately sees the bread product + condition.
    # If no valid assigned schedule exists, stay blocked with a clear supervisor message.
    if controller._has_valid_schedule() and (
        controller.session.active_task is None
        or (controller.session.progress().complete and not controller.shift_complete())
    ):
        controller.select_next_task(now=time.monotonic())
    controller.diagnostics.update(
        {
            "worker_home": str(paths.root),
            "device_id": cfg.device_id if cfg else "",
            "site_id": cfg.site_id if cfg else "",
            "model_version": report.model.version_id,
            "model_sha256": report.model.sha256,
            "model_source": report.model.source,
            "app_version": report.update.current_app_version,
            "dataset_dir": str(shift_dir),
            "startup_issues": startup_issues,
            "language": lang_resolution.to_dict(),
            "voice": spoken.status() if admin_diagnostics else {"enabled": spoken.enabled},
        }
    )
    if batch_qr:
        controller.handle_scan(batch_qr, now=0.0)
    elif task_id:
        controller.handle_scan(str(task_id), now=0.0)
    if physical_bag_id:
        controller.select_physical_bag(
            physical_bag_id,
            exploration_action=exploration_action,
            now=0.0,
        )

    def _sync_loop() -> None:
        last = time.monotonic()
        while True:
            fired = sync_request.wait(timeout=5.0)
            if fired:
                sync_request.clear()
            due = (time.monotonic() - last) >= sync_interval_s
            quitting = bool(controller.quit_requested)
            if (fired or due or quitting) and sync_queue.total() > 0:
                _flush_pending_sync_queue(
                    sync_queue=sync_queue,
                    sync=sync,
                    dataset_repo=dataset_repo,
                    worker_id=worker_id,
                    extra_files=[session.journal_path],
                    token=token,
                )
                last = time.monotonic()
            if quitting:
                return

    sync_thread: Optional[threading.Thread] = None
    if sync.enabled:
        sync_thread = threading.Thread(target=_sync_loop, daemon=True)
        sync_thread.start()

    import gc

    rr, _ = _import_rerun()
    low_ram_win = detect_low_ram_windows()
    # On <= 9 GiB Windows laptops (e.g. 8 GB Intel UHD 620), strip 3D GPU dome viewports
    # automatically and run 100% Rerun-native Force-Only mode (Fz line graph + banner + status
    # + controls) so integrated GPUs never OOM-leak; macOS & >=16 GB hosts keep full 3D domes.
    lite_2d = low_ram_win
    if low_ram_win:
        viz_hz = 6.0
    elif sys.platform == "win32" or lite_2d:
        viz_hz = 12.0
    else:
        viz_hz = 45.0
    min_arrow_lsb = 2.0 if low_ram_win else 0.0

    viewer_supervisor: Optional[WindowsRerunViewerSupervisor] = None
    viewer_listen_url = "rerun+http://127.0.0.1:9876/proxy"
    viewer_restarted_event = threading.Event()
    use_windows_supervisor = (
        _is_windows_platform()
        and bool(spawn)
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("PAXINI_DISABLE_VIEWER_SUPERVISOR", "").strip().lower() not in ("1", "true", "yes")
    )
    if use_windows_supervisor:
        try:
            ensure_rerun_on_path()
            rerun_exe = _require_rerun_executable()
            viewer_supervisor = WindowsRerunViewerSupervisor(
                rerun_exe,
                renderer="dx12",
                soft_rss_limit_mib=950.0 if low_ram_win else 1200.0,
                hard_rss_limit_mib=1350.0 if low_ram_win else 1800.0,
                min_uptime_before_soft_recycle_s=45.0 if low_ram_win else 90.0,
                is_busy=lambda: controller.phase == WorkerPhase.PINCHING,
                on_viewer_restarted=lambda _url: viewer_restarted_event.set(),
                log_path=paths.logs_dir / "rerun_supervisor.log",
            )
            if viewer_supervisor.start(rr, WORKER_RERUN_APP_ID):
                viewer_listen_url = viewer_supervisor.viewer_url
                print(
                    f"[worker] Self-healing Windows Rerun supervisor active "
                    f"(relay=:{viewer_supervisor.relay_port}, viewer=:{viewer_supervisor.viewer_port}, "
                    f"dx12, viz={viz_hz:.0f} Hz, 91 Hz recording unaffected)",
                    flush=True,
                )
            else:
                viewer_supervisor.close()
                viewer_supervisor = None
                _safe_detach_rerun(rr)
        except Exception as exc:
            print(f"[worker] Rerun supervisor fallback to standard spawn ({type(exc).__name__}: {exc})", flush=True)
            if viewer_supervisor is not None:
                viewer_supervisor.close()
                viewer_supervisor = None
            _safe_detach_rerun(rr)
    viz_enabled = True
    if viewer_supervisor is None:
        try:
            _connect_or_spawn_rerun(rr, WORKER_RERUN_APP_ID, spawn=spawn, no_viewer=False)
        except Exception as exc:
            viz_enabled = False
            msg = (
                f"[worker] Rerun viewer connection failed ({type(exc).__name__}: {exc}); "
                "continuing with logging disabled so tactile collection is unaffected."
            )
            print(msg, flush=True)
            try:
                paths.logs_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                with (paths.logs_dir / "rerun_supervisor.log").open("a", encoding="utf-8") as fh:
                    fh.write(f"{ts} {msg}\n")
            except Exception:
                pass
            _safe_detach_rerun(rr)
            try:
                rr.init(WORKER_RERUN_APP_ID, spawn=False, default_enabled=False)
            except Exception:
                pass

    hud = WorkerRerunHud(
        rr,
        lang=controller.lang,
        admin_diagnostics=admin_diagnostics,
        controls=controls,
        lite_2d=lite_2d,
        low_ram=low_ram_win,
        supervised=(viewer_supervisor is not None),
    )
    hud.listen(url=viewer_listen_url)
    hud.set_fingers([])
    keybuf = ScannerKeyBuffer()
    controller.announce()  # first spoken prompt (language selector or "connect your glove")
    if lite_2d:
        print(
            f"[worker] Force-only Rerun UI active (<=9 GiB Windows / PAXINI_LITE_UI=1; "
            f"Fz curve only, zero 3D GPU domes, viz={viz_hz:.0f} Hz, 91 Hz recording unaffected)",
            flush=True,
        )

    workers: List[Any] = []
    finger_specs: List[Tuple[str, str]] = []
    finger_binding: Dict[str, Tuple[Any, str]] = {}
    last_seqs: List[int] = []
    had_connection = False
    next_connect_t = 0.0
    last_hud_t = -1.0
    last_viz_t = -1.0
    last_frame_t = 0.0
    last_gc_t = 0.0
    frames_seen = 0
    rate_t0 = 0.0
    reprobe_frames: List[HardwareFrameSample] = []

    def _collect_distinct_probe_frames(
        target_count: int = 3,
        wait_s: float = 1.5,
    ) -> Tuple[List[HardwareFrameSample], List[int]]:
        """Wait up to ``wait_s`` until each board delivers a real frame (frame_seq > 0)
        and collect up to ``target_count`` distinct frames ONLY when ``frame_seq`` advances.
        """
        deadline = time.monotonic() + float(wait_s)
        prev_seqs: List[int] = [0] * len(workers)
        collected: List[HardwareFrameSample] = []
        last_partial: Optional[HardwareFrameSample] = None
        while len(collected) < target_count and time.monotonic() < deadline:
            if any(w.error is not None for w in workers):
                break
            p_snaps = [(w, w.snapshot()) for w in workers]
            p_seqs = [int(s[0]) for _, s in p_snaps]
            if all(seq > 0 for seq in p_seqs) and p_seqs != prev_seqs:
                prev_seqs = p_seqs
                p_faults = {id(w): w.snapshot_faults() for w in workers}
                t_sample = time.monotonic() - t0
                collected.append(
                    _frame_from_workers(p_snaps, finger_binding, t_sample, faults_by_worker=p_faults)
                )
            else:
                if any(seq > 0 for seq in p_seqs):
                    p_faults = {id(w): w.snapshot_faults() for w in workers}
                    last_partial = _frame_from_workers(
                        p_snaps, finger_binding, time.monotonic() - t0, faults_by_worker=p_faults
                    )
                time.sleep(0.005)
        if not collected and last_partial is not None:
            return [last_partial], prev_seqs
        return collected, prev_seqs

    def _close_workers() -> None:
        for w in workers:
            try:
                w.close()
            except Exception:
                pass
        workers.clear()

    def _rezero_live_boards() -> bool:
        if not workers:
            return False
        ok_all = True
        for w in workers:
            if not hasattr(w, "rezero_hardware") or not w.rezero_hardware():
                ok_all = False
        last_seqs[:] = [0] * len(workers)
        return ok_all

    controller.on_hardware_rezero = _rezero_live_boards

    t0 = time.monotonic()
    print(
        f"[worker] Worker Mode ({controller.lang}, source={lang_resolution.source}, "
        f"first_launch_selector={controller.language_selection_pending}, voice={spoken.backend_for(controller.lang)}) "
        f"| home={paths.root} | Ctrl+C to quit",
        flush=True,
    )
    _pol = controller.decision_policy
    print(
        f"[worker] pilot_collection_mode={_pol.pilot_collection} | decision_mode={_pol.decision_mode} | "
        f"autonomous_decision_allowed={_pol.autonomous_decision_allowed} -- live model predictions are "
        "EXPERIMENTAL FEEDBACK ONLY, never production pass/fail decisions",
        flush=True,
    )
    try:
        with _TerminalKeyReader() as keys:
            while not controller.quit_requested:
                now = time.monotonic() - t0
                if duration is not None and now >= duration:
                    break
                rr.set_time("session_s", duration=now)

                # --- glove connect / auto-reconnect ----------------------------------
                if not workers and now >= next_connect_t:
                    next_connect_t = now + 1.0
                    candidates = list(ports) if ports else detect_paxini_ports()
                    if candidates:
                        try:
                            # Run PaXini GEN4 hardware zero-tare on connect so clip/elastomer resting
                            # bias (~0.4-1.8 N in free air) does not deadlock SafeCalibrationManager.
                            new_workers, finger_specs, finger_binding, new_n_pts = _open_boards(candidates, baud, True)
                            n_pts_by_name.clear()
                            n_pts_by_name.update(new_n_pts)
                            workers.extend(new_workers)
                        except (Exception, SystemExit) as exc:
                            controller._event(f"open boards failed: {exc}")
                            _close_workers()
                    if workers:
                        coords_by_name.clear()
                        normals_by_name.clear()
                        for name, _ in finger_specs:
                            coords, _lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
                            coords_by_name[name] = coords
                            normals_by_name[name] = compute_dome_normals(coords)
                        hud.set_fingers(finger_specs, coords_by_name)
                        # Wait up to ~1.5 s until each board delivers real frames (frame_seq > 0)
                        # and collect distinct snapshots only as frame_seq advances.
                        probe_frames, probe_seqs = _collect_distinct_probe_frames(target_count=3, wait_s=1.5)
                        last_seqs = probe_seqs if probe_frames else [0] * len(workers)
                        reprobe_frames.clear()
                        controller.on_glove_connected(
                            [n for n, _ in finger_specs],
                            ports=[w.port for w in workers],
                            now=time.monotonic() - t0,
                            probe_frames=probe_frames,
                            require_probe_frames=True,
                        )
                        if controller.pre_shift_blocked and controller.pre_shift_gate is not None:
                            print(f"[worker] PRE-SHIFT SENSOR GATE BLOCKED (EN): {controller.pre_shift_gate.message_en}", flush=True)
                            print(f"[worker] PRE-SHIFT SENSOR GATE BLOCKED (ID): {controller.pre_shift_gate.message_id}", flush=True)
                        controller.diagnostics["ports"] = [w.port for w in workers]
                        controller.diagnostics["firmware"] = [w.firmware for w in workers]
                        had_connection = True
                        frames_seen, rate_t0 = 0, now
                        last_frame_t = now
                    elif controller.phase != WorkerPhase.DISCONNECTED:
                        controller.on_glove_disconnected(reconnecting=had_connection, now=now)

                new_data = False
                if workers:
                    failed = [w for w in workers if w.error is not None]
                    if failed:
                        controller._event(f"board stream error: {failed[0].error}")
                        _close_workers()
                        hud.set_fingers([])
                        controller.on_glove_disconnected(reconnecting=True, now=now)
                        next_connect_t = now + 1.0
                    else:
                        snaps = [(w, w.snapshot()) for w in workers]
                        faults_by_worker = {id(w): w.snapshot_faults() for w in workers}
                        seqs = [int(s[0]) for _, s in snaps]
                        if seqs != last_seqs and all(seq > 0 for seq in seqs):
                            last_seqs = seqs
                            new_data = True
                            last_frame_t = now
                            frames_seen += 1
                            frame = _frame_from_workers(snaps, finger_binding, now, faults_by_worker=faults_by_worker)
                            # Allow live pre-shift gate re-evaluation without requiring a USB replug,
                            # clearing pre_shift_blocked ONLY after a fresh passing evaluation.
                            if controller.pre_shift_blocked:
                                reprobe_frames.append(frame)
                                if len(reprobe_frames) >= 3:
                                    gate_re = controller.reevaluate_pre_shift_gate(reprobe_frames, now=now)
                                    reprobe_frames.clear()
                                    if gate_re.passed:
                                        print(f"[worker] PRE-SHIFT SENSOR GATE PASSED: {gate_re.message_en}", flush=True)
                                reading = None
                            else:
                                reading = controller.process_frame(frame, now)
                            if viz_enabled and (now - last_viz_t >= 1.0 / viz_hz):
                                last_viz_t = now
                                viz_forces = reading.calibrated_forces_n if reading is not None else frame.forces_n
                                viz_taxels = (
                                    reading.calibrated_distributed_lsb if reading is not None else frame.distributed_lsb
                                )
                                for name, slug in finger_specs:
                                    force = viz_forces.get(name, (0.0, 0.0, 0.0))
                                    pts = viz_taxels.get(name, [])
                                    if lite_2d:
                                        rr.log(f"signals/fz/{slug}", rr.Scalars(float(force[2])))
                                        if admin_diagnostics:
                                            m = compute_contact_metrics(coords_by_name[name], force[0], force[1], force[2], pts, n_pts_by_name[name])
                                            rr.log(f"signals/shear/{slug}", rr.Scalars(m["shear_n"]))
                                            rr.log(f"signals/area/{slug}", rr.Scalars(m["area_mm2"]))
                                    else:
                                        m = compute_contact_metrics(coords_by_name[name], force[0], force[1], force[2], pts, n_pts_by_name[name])
                                        log_finger_frame(
                                            rr,
                                            slug,
                                            coords_by_name[name],
                                            normals_by_name[name],
                                            m,
                                            pts,
                                            show_arrows=True,
                                            log_extra_signals=admin_diagnostics,
                                            min_arrow_lsb=min_arrow_lsb,
                                            use_static_positions=True,
                                            state_cache=hud._dome_state_cache,
                                        )
                            if now - rate_t0 >= 2.0:
                                controller.diagnostics["frame_rate_hz"] = round(frames_seen / (now - rate_t0), 1)
                                frames_seen, rate_t0 = 0, now
                        elif (not controller.pre_shift_blocked) and last_frame_t > 0.0 and (now - last_frame_t) >= 8.0:
                            # Silent USB CDC-ACM stall watchdog: reconnect cleanly without closing the app.
                            controller._event("board stream stalled >8.0s; reconnecting")
                            print("[worker] Board stream stalled >8.0s; reconnecting glove ...", flush=True)
                            _close_workers()
                            hud.set_fingers([])
                            controller.on_glove_disconnected(reconnecting=True, now=now)
                            next_connect_t = now + 1.0
                            last_frame_t = 0.0

                # --- keyboard / scanner / Rerun control tiles ---------------------
                events: List[Tuple[str, str]] = []
                while True:
                    ch = keys.poll_key()
                    if ch is None:
                        break
                    events += keybuf.feed(ch, now)
                events += keybuf.poll(now)
                action = hud.poll_action()
                if action:
                    events.append(("key", action))
                    if action != "quit":
                        hud.repaint_after_click(action)
                for kind, value in events:
                    if kind == "scan":
                        controller.handle_scan(value, now)
                    elif value == "diagnostics":
                        hud.toggle_diagnostics()
                    else:
                        controller.handle_action(value, now)

                if viewer_supervisor is not None:
                    if viewer_supervisor.user_closed:
                        controller.quit_requested = True
                        break
                    if viewer_restarted_event.is_set():
                        viewer_restarted_event.clear()
                        hud.on_viewer_restarted(viewer_supervisor.viewer_url)
                        hud.render(controller.hud_snapshot())

                controller.tick(now)
                if now - last_hud_t >= 0.1:
                    last_hud_t = now
                    hud.render(controller.hud_snapshot())
                if (now - last_gc_t) >= 60.0 and controller.phase != WorkerPhase.PINCHING:
                    last_gc_t = now
                    gc.collect()
                if not new_data:
                    time.sleep(0.004)
    except KeyboardInterrupt:
        pass
    finally:
        controller.quit_requested = True
        _close_workers()
        try:
            supervisor.save_active_state()
        except Exception:
            pass
        if online_worker is not None:
            try:
                online_worker.close(timeout=2.0)
            except Exception:
                pass
        # Give the background sync thread a bounded window to push pending episodes on clean exit;
        # anything not yet uploaded stays in state/sync_queue.json and is retried next launch.
        if sync_thread is not None and sync_queue.total() > 0:
            sync_request.set()
            sync_thread.join(timeout=8.0)
        hud.close()
        if viewer_supervisor is not None:
            viewer_supervisor.close()
        spoken.close()
    prog = session.progress()
    print(
        f"[worker] Stopped. Today: {prog.today_saved} saved ({prog.today_training_eligible} training-eligible) / "
        f"{prog.today_rejected} rejected | journal={session.journal_path}",
        flush=True,
    )
    return 0


__all__ = [
    "AUDIO_CUES",
    "AudioFeedback",
    "COLLECTION_QUALITY_SCHEMA_VERSION",
    "CapturedPinch",
    "LIVE_GUIDED_HOLD_S",
    "DECISION_MODE_EXPERIMENTAL",
    "DECISION_MODE_PRODUCTION_CERTIFIED",
    "PRODUCTION_VERDICT_KEYS",
    "PendingSyncQueue",
    "PredictionDecisionPolicy",
    "QUALITY_GRADE_BLOCKED",
    "QUALITY_GRADE_DEGRADED_MINOR",
    "QUALITY_GRADE_DEGRADED_MODERATE",
    "QUALITY_GRADE_GOLD",
    "SESSION_POLICY_FILENAME",
    "SYNC_BATCH_FLUSH_EVERY",
    "ScannerKeyBuffer",
    "SyncStatusTracker",
    "WORKER_KEY_ACTIONS",
    "WorkerDatasetSink",
    "WorkerModeController",
    "WorkerPhase",
    "WorkerQualityConfig",
    "assess_pinch_quality",
    "make_contact_metrics_fn",
    "run_worker_mode",
    "sync_worker_pending_shifts",
    "write_session_policy",
]
