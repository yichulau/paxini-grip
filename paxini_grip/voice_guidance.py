"""Hands-free, 100% offline spoken guidance for Worker Mode (``id`` / ``en`` / ``zh`` / ``ms``).

- Speech uses the macOS built-in ``say`` command with a voice auto-detected for the worker's
  language (Bahasa Indonesia -> ``Damayanti`` / any ``id_ID`` voice, Bahasa Malaysia ->
  ``Amira`` / ``ms_MY``, 中文 -> ``Tingting`` / ``zh_CN``, English -> ``Samantha`` / ``en_US``).
  Zero network, zero paid TTS / translation APIs: macOS voices run entirely on-device.
- A phrase is **never** read with a voice of another language (an English voice mangles
  Indonesian). If no matching voice is installed the guide degrades gracefully to distinct
  offline macOS system-sound earcons for prompts that have no event sound of their own (the
  event earcons in :class:`paxini_grip.worker_mode.AudioFeedback` keep playing), and the big
  on-screen instruction is always shown.
- No pre-recorded vendor TTS audio is bundled (Apple's voice licence restricts redistributing
  synthesised output); everything is synthesised live on the worker's own Mac.
- Speech runs on a background thread: it never blocks the 91 Hz sensor loop. Urgent prompts
  interrupt stale queued phrases so the worker hears one current instruction at a time.

Environment overrides: ``PAXINI_VOICE=0`` (mute speech, keep earcons), ``PAXINI_AUDIO=0`` (mute
everything), ``PAXINI_VOICE_ID=Damayanti`` (force a voice per language: ``_ID`` / ``_EN`` /
``_ZH`` / ``_MS``), ``PAXINI_VOICE_RATE=170`` (words per minute).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .i18n import SUPPORTED_LANGUAGES, normalize_language, t

# The 11 mandatory hands-free workflow phrases (verbatim Bahasa Indonesia), in workflow order.
REQUIRED_VOICE_KEYS: Tuple[str, ...] = (
    "connect_glove",
    "hold_hand_open",
    "calibration_complete",
    "pinch_bread",
    "hold_pinch",
    "release_bread",
    "sample_recorded",
    "try_again",
    "next_bread",
    "all_data_sent",
    "shift_complete",
)
REQUIRED_INDONESIAN_PHRASES: Dict[str, str] = {
    "connect_glove": "Silakan hubungkan sarung tangan.",
    "hold_hand_open": "Buka tangan dan jangan bergerak.",
    "calibration_complete": "Kalibrasi berhasil.",
    "pinch_bread": "Cubit roti perlahan.",
    "hold_pinch": "Tahan selama satu setengah detik.",
    "release_bread": "Lepaskan roti.",
    "sample_recorded": "Sampel berhasil direkam.",
    "try_again": "Silakan coba lagi.",
    "next_bread": "Lanjutkan ke roti berikutnya.",
    "all_data_sent": "Semua data berhasil dikirim.",
    "shift_complete": "Pekerjaan hari ini selesai.",
}

# Full spoken workflow (required phrases + every other cue the controller may speak).
VOICE_CUE_KEYS: Tuple[str, ...] = REQUIRED_VOICE_KEYS + (
    "glove_connected",
    "reconnecting_glove",
    "pressure_detected_release",
    "hand_moved_retry",
    "sensor_fault_check",
    "missing_finger",
    "baseline_drift",
    "batch_scan_prompt",
    "batch_select_prompt",
    "batch_ready",
    "batch_complete",
    "batch_invalid_code",
    "batch_conflict",
    "batch_not_ready_no_record",
    "no_assigned_tasks",
    "quality_too_light",
    "quality_too_short",
    "quality_too_long",
    "quality_too_hard",
    "quality_one_finger",
    "quality_sensor_fault",
    "undo_done",
    "undo_rejected_done",
    "undo_nothing",
    "undo_failed",
    "confirm_saved",
    "paused",
    "resumed",
    "alert_recalibration_refused_under_load",
    "choose_language",
    "language_name",
    "language_saved",
)

# Preferred natural voices per language (first installed wins), then any voice whose locale
# matches. Novelty / effect voices are never auto-selected.
VOICE_PREFERENCES: Dict[str, Tuple[str, ...]] = {
    "id": ("Damayanti",),
    "ms": ("Amira",),
    "zh": ("Tingting", "Ting-Ting", "Lili", "Yu-shu"),
    "en": ("Samantha", "Alex", "Allison", "Ava", "Susan", "Tom", "Daniel", "Karen", "Moira"),
}
VOICE_LOCALES: Dict[str, Tuple[str, ...]] = {
    "id": ("id_ID", "in_ID"),
    "ms": ("ms_MY",),
    "zh": ("zh_CN",),
    "en": ("en_US", "en_GB", "en_AU", "en_IE", "en_IN", "en_ZA"),
}
NOVELTY_VOICES = frozenset({
    "Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Deranged", "Good News",
    "Hysterical", "Jester", "Junior", "Organ", "Pipe Organ", "Princess", "Ralph", "Superstar",
    "Trinoids", "Whisper", "Wobble", "Zarvox", "Fred", "Kathy",
})

# Offline earcon fallback (macOS system sounds) for spoken prompts that have no event earcon
# of their own in ``worker_mode.AUDIO_CUES`` (those keep playing regardless of voice support).
FALLBACK_EARCONS: Dict[str, str] = {
    "connect_glove": "Funk",
    "reconnecting_glove": "Funk",
    "hold_hand_open": "Bottle",
    "pinch_bread": "Ping",
    "hold_pinch": "Bottle",
    "release_bread": "Ping",
    "next_bread": "Ping",
    "all_data_sent": "Submarine",
    "shift_complete": "Blow",
    "choose_language": "Frog",
}
MACOS_SYSTEM_SOUNDS_DIR = Path("/System/Library/Sounds")
DEFAULT_RATE_WPM = 170  # a little slower than the macOS default for noisy factory floors

_VOICE_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<locale>[a-z]{2,3}_[A-Za-z0-9]{2,4})\s+#\s?(?P<sample>.*)$")

Runner = Callable[[Sequence[str]], int]


@dataclass(frozen=True)
class InstalledVoice:
    name: str
    locale: str
    sample: str = ""


def parse_say_voices(output: str) -> List[InstalledVoice]:
    """Parse ``say -v '?'`` output (names may contain spaces and parentheses)."""
    voices: List[InstalledVoice] = []
    for line in output.splitlines():
        m = _VOICE_LINE.match(line.rstrip())
        if m:
            voices.append(InstalledVoice(m.group("name").strip(), m.group("locale"), m.group("sample").strip()))
    return voices


def list_installed_voices(say_path: Optional[str] = None, *, timeout: float = 10.0) -> List[InstalledVoice]:
    """Return installed macOS voices (empty list off macOS or when ``say`` is unavailable)."""
    exe = say_path or shutil.which("say")
    if not exe:
        return []
    try:
        res = subprocess.run([exe, "-v", "?"], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0:
        return []
    return parse_say_voices(res.stdout)


def select_voice(lang: str, voices: Sequence[InstalledVoice], *, override: Optional[str] = None) -> Optional[str]:
    """Pick the best installed voice for ``lang`` (never a voice of another language)."""
    code = normalize_language(lang)
    locales = VOICE_LOCALES.get(code, ())
    by_name = {v.name: v for v in voices}
    if override:
        v = by_name.get(override)
        if v is not None and v.locale in locales:
            return v.name
    for pref in VOICE_PREFERENCES.get(code, ()):
        v = by_name.get(pref)
        if v is not None and v.locale in locales:
            return v.name
    for loc in locales:
        for v in voices:
            base = v.name.split(" (")[0]
            if v.locale == loc and v.name not in NOVELTY_VOICES and base not in NOVELTY_VOICES:
                return v.name
    return None


def _default_runner(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, timeout=30, check=False).returncode


class SpokenGuidance:
    """Offline, non-blocking spoken worker guidance with graceful earcon fallback.

    ``history`` records ``(lang, key, text, backend)`` for every request, where backend is
    ``"say"`` (spoken with a matching voice), ``"earcon"`` (offline system sound fallback),
    or ``"silent"`` (muted / no audio device / no fallback sound for that cue).
    """

    def __init__(
        self,
        enabled: bool = True,
        *,
        platform: Optional[str] = None,
        which: Callable[[str], Optional[str]] = shutil.which,
        env: Optional[Mapping[str, str]] = None,
        voices: Optional[Sequence[InstalledVoice]] = None,
        runner: Optional[Runner] = None,
        synchronous: bool = False,
        sounds_dir: Path = MACOS_SYSTEM_SOUNDS_DIR,
        repeat_suppress_s: float = 4.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        environ = os.environ if env is None else env

        def _off(name: str) -> bool:
            return str(environ.get(name, "1")).strip().lower() in ("0", "false", "off", "no")

        self._platform = platform or sys.platform
        self.audio_muted = _off("PAXINI_AUDIO")
        self.voice_muted = _off("PAXINI_VOICE")
        self.enabled = bool(enabled) and not self.audio_muted
        self._say = which("say") if self._platform == "darwin" else None
        self._afplay = which("afplay") if self._platform == "darwin" else None
        self.sounds_dir = Path(sounds_dir)
        try:
            self.rate_wpm = int(str(environ.get("PAXINI_VOICE_RATE", DEFAULT_RATE_WPM)).strip())
        except ValueError:
            self.rate_wpm = DEFAULT_RATE_WPM
        self._overrides = {
            code: str(environ.get(f"PAXINI_VOICE_{code.upper()}", "")).strip() or None
            for code in SUPPORTED_LANGUAGES
        }
        self._voices: Optional[List[InstalledVoice]] = list(voices) if voices is not None else None
        self._runner: Runner = runner or _default_runner
        self._custom_runner = runner is not None
        self._synchronous = bool(synchronous)
        self.repeat_suppress_s = float(repeat_suppress_s)
        self._clock = clock
        self.history: List[Tuple[str, str, str, str]] = []
        self.spoken: List[Tuple[str, str]] = []  # (voice, text) actually dispatched to `say`
        self.last_error = ""
        self._last: Tuple[str, float] = ("", -1e9)
        self._queue: "queue.Queue[Optional[Tuple[str, ...]]]" = queue.Queue()
        self._current: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    # ---- voice discovery ------------------------------------------------------
    @property
    def voices(self) -> List[InstalledVoice]:
        if self._voices is None:
            self._voices = list_installed_voices(self._say) if (self._say and self.enabled) else []
        return self._voices

    def voice_for(self, lang: str) -> Optional[str]:
        if not self.enabled or self.voice_muted:
            return None
        if self._say is None and not self._custom_runner:
            return None
        return select_voice(lang, self.voices, override=self._overrides.get(normalize_language(lang)))

    def backend_for(self, lang: str, key: Optional[str] = None) -> str:
        if not self.enabled:
            return "silent"
        if self.voice_for(lang):
            return "say"
        if key is None or key in FALLBACK_EARCONS:
            if self._afplay or self._custom_runner:
                return "earcon"
        return "silent"

    def status(self) -> Dict[str, object]:
        """Admin-facing report: installed voice per language and the effective backend."""
        return {
            "enabled": self.enabled,
            "voice_muted": self.voice_muted,
            "say_available": bool(self._say),
            "rate_wpm": self.rate_wpm,
            "languages": {
                code: {"voice": self.voice_for(code), "backend": self.backend_for(code)}
                for code in SUPPORTED_LANGUAGES
            },
        }

    # ---- speaking --------------------------------------------------------------
    def say_key(self, key: str, lang: str, *, interrupt: bool = False, **kwargs: object) -> str:
        """Speak localised ``key``; returns the backend used (``say`` / ``earcon`` / ``silent``)."""
        code = normalize_language(lang)
        text = t(key, code, **kwargs)
        backend = self.backend_for(code, key)
        self.history.append((code, key, text, backend))
        if backend == "silent":
            return backend
        now = self._clock()
        sig = f"{code}|{text}"
        if not interrupt and sig == self._last[0] and now - self._last[1] < self.repeat_suppress_s:
            return backend  # do not nag with the same phrase while it is still fresh
        self._last = (sig, now)
        if backend == "say":
            voice = self.voice_for(code)
            assert voice is not None
            argv = (str(self._say or "say"), "-v", voice, "-r", str(self.rate_wpm), text)
            self.spoken.append((voice, text))
        else:
            argv = (str(self._afplay or "afplay"), str(self.sounds_dir / f"{FALLBACK_EARCONS[key]}.aiff"))
        self._dispatch(argv, interrupt=interrupt)
        return backend

    def say_keys(self, keys: Sequence[str], lang: str, *, interrupt: bool = False) -> List[str]:
        out = []
        for i, key in enumerate(keys):
            out.append(self.say_key(key, lang, interrupt=interrupt and i == 0))
        return out

    def _dispatch(self, argv: Tuple[str, ...], *, interrupt: bool) -> None:
        if self._synchronous:
            self._run(argv)
            return
        if interrupt:
            self._flush_queue()
            self._stop_current()
        self._ensure_thread()
        self._queue.put(argv)

    def _run(self, argv: Sequence[str]) -> None:
        try:
            if self._custom_runner:
                self._runner(argv)
                return
            proc = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
            with self._lock:
                self._current = proc
            proc.wait(timeout=30)
        except Exception as exc:  # speech must never break the sensor loop
            self.last_error = str(exc)
        finally:
            with self._lock:
                self._current = None

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="paxini-voice", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._run(item)

    def _flush_queue(self) -> None:
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def _stop_current(self) -> None:
        with self._lock:
            proc = self._current
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until queued speech finished (tests / CLI verification only)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                busy = self._current is not None
            if self._queue.empty() and not busy:
                return True
            time.sleep(0.05)
        return False

    def close(self) -> None:
        self._flush_queue()
        self._stop_current()
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)

    # ---- offline synthesis (verification / admin voice check) -----------------
    def synthesize_to_file(self, key: str, lang: str, out_path: Path, **kwargs: object) -> Optional[Path]:
        """Render ``key`` to an AIFF file with the offline voice; ``None`` if no voice is installed."""
        code = normalize_language(lang)
        voice = self.voice_for(code)
        if voice is None or self._say is None:
            return None
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = t(key, code, **kwargs)
        res = subprocess.run([self._say, "-v", voice, "-r", str(self.rate_wpm), "-o", str(out), text],
                             capture_output=True, text=True, timeout=60, check=False)
        if res.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            self.last_error = res.stderr.strip() or "say produced no audio"
            return None
        return out


__all__ = [
    "FALLBACK_EARCONS",
    "InstalledVoice",
    "REQUIRED_INDONESIAN_PHRASES",
    "REQUIRED_VOICE_KEYS",
    "SpokenGuidance",
    "VOICE_CUE_KEYS",
    "VOICE_LOCALES",
    "VOICE_PREFERENCES",
    "list_installed_voices",
    "parse_say_voices",
    "select_voice",
]
