"""Hands-free, 100% offline spoken guidance for Worker Mode (``id`` / ``en`` / ``zh`` / ``ms``).

- **macOS**: uses the built-in ``say`` command with a voice auto-detected for the worker's
  language (Bahasa Indonesia -> ``Damayanti`` / any ``id_ID`` voice, Bahasa Malaysia ->
  ``Amira`` / ``ms_MY``, 中文 -> ``Tingting`` / ``zh_CN``, English -> ``Samantha`` / ``en_US``).
- **Windows**: uses native offline Windows speech synthesis via Windows PowerShell
  (SAPI5 ``System.Speech.Synthesis.SpeechSynthesizer`` and WinRT/OneCore
  ``Windows.Media.SpeechSynthesis.SpeechSynthesizer``), launched with ``CREATE_NO_WINDOW``
  and a fixed, constant PowerShell script whose payload is passed as pure-ASCII Base64 UTF-8
  JSON (zero shell injection, zero OEM codepage mangling, zero network calls).
- A phrase is **never** read with a voice of another language (an English voice mangles
  Indonesian). If no matching voice is installed the guide degrades gracefully to distinct
  offline system-sound earcons (macOS ``afplay`` or Windows ``winsound``) for prompts that
  have no event sound of their own (the event earcons in
  :class:`paxini_grip.worker_mode.AudioFeedback` keep playing), and the big on-screen
  instruction is always shown.
- Zero network, zero paid TTS / translation APIs, no pre-recorded vendor TTS audio bundled.
- Speech runs on a background thread: it never blocks the 91 Hz sensor loop. Urgent prompts
  interrupt stale queued phrases so the worker hears one current instruction at a time.

Environment overrides: ``PAXINI_VOICE=0`` (mute speech, keep earcons), ``PAXINI_AUDIO=0`` (mute
everything), ``PAXINI_VOICE_ID=Damayanti`` (force a voice per language: ``_ID`` / ``_EN`` /
``_ZH`` / ``_MS``), ``PAXINI_VOICE_RATE=170`` (words per minute).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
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
    "id": (
        "Damayanti",
        "Microsoft Andika",
        "Microsoft Gadis",
        "Microsoft Andika Mobile",
        "Andika",
        "Gadis",
    ),
    "ms": (
        "Amira",
        "Microsoft Rizwan",
        "Microsoft Yasmin",
        "Rizwan",
        "Yasmin",
    ),
    "zh": (
        "Tingting",
        "Ting-Ting",
        "Microsoft Huihui Desktop",
        "Microsoft Yaoyao Desktop",
        "Microsoft Xiaoxiao",
        "Microsoft Kangkang",
        "Lili",
        "Yu-shu",
    ),
    "en": (
        "Samantha",
        "Microsoft Zira Desktop",
        "Microsoft David Desktop",
        "Microsoft Aria",
        "Microsoft Jenny",
        "Microsoft Mark",
        "Microsoft Hazel Desktop",
        "Alex",
        "Allison",
        "Ava",
        "Susan",
        "Tom",
        "Daniel",
        "Karen",
        "Moira",
    ),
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
# Distinct offline tone frequencies (Hz, duration_ms) for Windows winsound earcon fallback.
FALLBACK_WINDOWS_TONES: Dict[str, Tuple[int, int]] = {
    "connect_glove": (440, 140),
    "reconnecting_glove": (440, 140),
    "hold_hand_open": (587, 110),
    "pinch_bread": (659, 100),
    "hold_pinch": (587, 110),
    "release_bread": (784, 100),
    "next_bread": (740, 100),
    "all_data_sent": (880, 160),
    "shift_complete": (1046, 220),
    "choose_language": (523, 120),
}
MACOS_SYSTEM_SOUNDS_DIR = Path("/System/Library/Sounds")
DEFAULT_RATE_WPM = 170  # a little slower than the macOS default for noisy factory floors
WINDOWS_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

_VOICE_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<locale>[a-z]{2,3}_[A-Za-z0-9]{2,4})\s+#\s?(?P<sample>.*)$")

# Fixed, zero-interpolation PowerShell script to enumerate installed offline Windows voices
# (both SAPI5 desktop voices and Windows 10/11 WinRT/OneCore voices such as Indonesian Andika).
WINDOWS_TTS_LIST_PS = (
    "$ErrorActionPreference='SilentlyContinue';"
    "try{"
    "Add-Type -AssemblyName System.Speech;"
    "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "foreach($v in $s.GetInstalledVoices()){"
    "if($v.Enabled){"
    "$i=$v.VoiceInfo;"
    "[Console]::WriteLine(('sapi5'+\"`t\"+$i.Name+\"`t\"+$i.Culture.Name))"
    "}}"
    "}catch{}"
    "try{"
    "$null=[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime];"
    "foreach($v in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices){"
    "[Console]::WriteLine(('winrt'+\"`t\"+$v.DisplayName+\"`t\"+$v.Language+\"`t\"+$v.Id))"
    "}"
    "}catch{}"
)

# Fixed, zero-interpolation PowerShell script that reads pure-ASCII Base64 UTF-8 JSON from
# $env:PAXINI_TTS_PAYLOAD_B64 (or stdin) and speaks/renders strictly offline.
WINDOWS_TTS_SPEAK_PS = (
    "$ErrorActionPreference='Stop';"
    "$b64=$env:PAXINI_TTS_PAYLOAD_B64;"
    "if([string]::IsNullOrWhiteSpace($b64)){$b64=[Console]::In.ReadToEnd().Trim()}"
    "if([string]::IsNullOrWhiteSpace($b64)){exit 2}"
    "$json=[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($b64));"
    "$req=$json|ConvertFrom-Json;"
    "$text=[string]$req.text;$voice=[string]$req.voice;$rate=[int]$req.rate;"
    "$engine=[string]$req.engine;$out=[string]$req.out;"
    "if($engine -eq 'winrt'){"
    "Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
    "$null=[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime];"
    "$synth=New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer;"
    "$match=[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices|"
    "Where-Object{$_.DisplayName -eq $voice -or $_.Id -eq $voice}|Select-Object -First 1;"
    "if($null -eq $match){exit 3}"
    "$synth.Voice=$match;"
    "$asTask=([System.WindowsRuntimeSystemExtensions].GetMethods()|"
    "Where-Object{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
    "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'}|Select-Object -First 1);"
    "$op=$synth.SynthesizeTextToStreamAsync($text);"
    "$task=$asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null,@($op));"
    "$stream=$task.GetAwaiter().GetResult();"
    "$target=$out;$cleanup=$false;"
    "if([string]::IsNullOrWhiteSpace($target)){"
    "$target=[System.IO.Path]::Combine([System.IO.Path]::GetTempPath(),"
    "('paxini_tts_'+[System.Guid]::NewGuid().ToString('N')+'.wav'));$cleanup=$true}"
    "try{"
    "$netStream=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream);"
    "$fs=[System.IO.File]::Create($target);"
    "try{$netStream.CopyTo($fs)}finally{$fs.Dispose();$netStream.Dispose()}"
    "if($cleanup){$p=New-Object System.Media.SoundPlayer($target);try{$p.PlaySync()}finally{$p.Dispose()}}"
    "}finally{"
    "if($cleanup -and (Test-Path -LiteralPath $target)){Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue}"
    "}"
    "}else{"
    "Add-Type -AssemblyName System.Speech;"
    "$synth=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "try{"
    "if(-not [string]::IsNullOrWhiteSpace($voice)){$synth.SelectVoice($voice)}"
    "$synth.Rate=$rate;"
    "if(-not [string]::IsNullOrWhiteSpace($out)){$synth.SetOutputToWaveFile($out)}"
    "$synth.Speak($text)"
    "}finally{$synth.Dispose()}"
    "}"
)

Runner = Callable[[Sequence[str]], int]


class _DispatchItem(tuple):
    """Queue item behaving as an argv tuple while carrying optional Windows payload metadata."""

    payload_b64: Optional[str]
    earcon_key: Optional[str]

    def __new__(
        cls,
        argv: Sequence[str],
        *,
        payload_b64: Optional[str] = None,
        earcon_key: Optional[str] = None,
    ) -> "_DispatchItem":
        obj = super().__new__(cls, argv)
        obj.payload_b64 = payload_b64
        obj.earcon_key = earcon_key
        return obj


@dataclass(frozen=True)
class InstalledVoice:
    name: str
    locale: str
    sample: str = ""
    engine: str = "say"  # "say" (macOS), "sapi5" (Windows SAPI5), or "winrt" (Windows WinRT/OneCore)


def _normalize_voice_locale(raw_locale: str) -> str:
    """Normalize BCP-47 / POSIX locale tags (e.g. ``id-ID`` -> ``id_ID``, ``zh-Hans-CN`` -> ``zh_CN``)."""
    tok = str(raw_locale or "").strip().replace("-", "_")
    if not tok:
        return ""
    parts = [p for p in tok.split("_") if p]
    if len(parts) >= 3:
        # e.g. zh_Hans_CN -> zh_CN
        return f"{parts[0].lower()}_{parts[-1].upper()}"
    if len(parts) == 2:
        return f"{parts[0].lower()}_{parts[1].upper()}"
    return parts[0].lower()


def _wpm_to_sapi_rate(rate_wpm: int) -> int:
    """Convert words-per-minute (default 170) to Windows SAPI5 rate (-10..+10)."""
    delta = int(round((int(rate_wpm) - DEFAULT_RATE_WPM) / 15.0))
    return max(-10, min(10, delta))


def encode_windows_tts_payload(
    *,
    voice: str,
    text: str,
    rate_wpm: int = DEFAULT_RATE_WPM,
    engine: str = "sapi5",
    out_path: Optional[Path] = None,
) -> str:
    """Encode TTS parameters as pure-ASCII Base64 UTF-8 JSON (immune to shell injection & codepages)."""
    payload = {
        "voice": str(voice),
        "text": str(text),
        "rate": _wpm_to_sapi_rate(rate_wpm),
        "engine": str(engine or "sapi5"),
        "out": str(out_path) if out_path is not None else "",
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def build_windows_tts_command(powershell_exe: str) -> Tuple[str, ...]:
    """Return the constant, zero-interpolation PowerShell argv for Windows offline TTS."""
    return (
        str(powershell_exe),
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        WINDOWS_TTS_SPEAK_PS,
    )


def _find_windows_powershell(which: Callable[[str], Optional[str]] = shutil.which) -> Optional[str]:
    """Locate Windows PowerShell 5.1 (required for System.Speech / WinRT offline TTS)."""
    for cand in ("powershell.exe", "powershell"):
        found = which(cand)
        if found:
            return found
    sysroot = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if sysroot:
        default_ps = Path(sysroot) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if default_ps.is_file():
            return str(default_ps)
    return None


def parse_say_voices(output: str) -> List[InstalledVoice]:
    """Parse ``say -v '?'`` output (names may contain spaces and parentheses)."""
    voices: List[InstalledVoice] = []
    for line in output.splitlines():
        m = _VOICE_LINE.match(line.rstrip())
        if m:
            voices.append(
                InstalledVoice(
                    m.group("name").strip(),
                    _normalize_voice_locale(m.group("locale")),
                    m.group("sample").strip(),
                    engine="say",
                )
            )
    return voices


def parse_windows_voices(output: str) -> List[InstalledVoice]:
    """Parse tab-delimited ``engine\\tname\\tlocale[\\tid]`` output from ``WINDOWS_TTS_LIST_PS``."""
    voices: List[InstalledVoice] = []
    seen: set[Tuple[str, str]] = set()
    for raw in output.splitlines():
        line = raw.strip()
        if not line or "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        engine = parts[0].strip().lower()
        if engine not in ("sapi5", "winrt"):
            continue
        name = parts[1].strip()
        locale = _normalize_voice_locale(parts[2].strip())
        voice_id = parts[3].strip() if len(parts) >= 4 else ""
        if not name or not locale:
            continue
        key = (name.lower(), locale)
        if key in seen:
            continue
        seen.add(key)
        voices.append(InstalledVoice(name=name, locale=locale, sample=voice_id, engine=engine))
    return voices


def list_windows_voices(
    powershell_path: Optional[str] = None,
    *,
    timeout: float = 15.0,
) -> List[InstalledVoice]:
    """Return installed offline Windows SAPI5 & WinRT voices (empty off Windows or if unavailable)."""
    exe = powershell_path or _find_windows_powershell()
    if not exe:
        return []
    kwargs: Dict[str, object] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
        "stdin": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = WINDOWS_CREATE_NO_WINDOW
    try:
        res = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", WINDOWS_TTS_LIST_PS],
            **kwargs,  # type: ignore[arg-type]
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0 and not res.stdout.strip():
        return []
    return parse_windows_voices(res.stdout)


def list_installed_voices(
    say_path: Optional[str] = None,
    *,
    timeout: float = 10.0,
    platform: Optional[str] = None,
) -> List[InstalledVoice]:
    """Return installed offline OS voices (macOS ``say`` or Windows SAPI5/WinRT)."""
    plat = platform or sys.platform
    if plat == "win32":
        return list_windows_voices(powershell_path=say_path, timeout=max(timeout, 15.0))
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


def _select_voice_entry(
    lang: str,
    voices: Sequence[InstalledVoice],
    *,
    override: Optional[str] = None,
) -> Optional[InstalledVoice]:
    """Pick the best InstalledVoice for ``lang`` (never a voice of another language)."""
    code = normalize_language(lang)
    locales = VOICE_LOCALES.get(code, ())
    norm_entries = [(v, _normalize_voice_locale(v.locale)) for v in voices]
    by_name = {v.name: (v, loc) for v, loc in norm_entries}
    if override:
        hit = by_name.get(override)
        if hit is not None and hit[1] in locales:
            return hit[0]
    for pref in VOICE_PREFERENCES.get(code, ()):
        hit = by_name.get(pref)
        if hit is not None and hit[1] in locales:
            return hit[0]
        # Allow partial match for Windows voice variants (e.g. "Microsoft Andika" vs "Microsoft Andika - Indonesian")
        pref_l = pref.lower()
        for v, loc in norm_entries:
            if loc in locales and pref_l in v.name.lower():
                return v
    for loc in locales:
        for v, v_loc in norm_entries:
            base = v.name.split(" (")[0]
            if v_loc == loc and v.name not in NOVELTY_VOICES and base not in NOVELTY_VOICES:
                return v
    return None


def select_voice(lang: str, voices: Sequence[InstalledVoice], *, override: Optional[str] = None) -> Optional[str]:
    """Pick the best installed voice name for ``lang`` (never a voice of another language)."""
    entry = _select_voice_entry(lang, voices, override=override)
    return entry.name if entry is not None else None


def voice_install_hint(lang: str, *, platform: Optional[str] = None) -> str:
    """Return actionable offline voice-pack installation instructions for admins."""
    plat = platform or sys.platform
    code = normalize_language(lang)
    labels = {
        "id": ("Indonesian (Bahasa Indonesia)", "Damayanti", "Indonesian (Andika / Gadis)"),
        "ms": ("Malay (Bahasa Melayu)", "Amira", "Malay (Rizwan / Yasmin)"),
        "zh": ("Chinese (Simplified)", "Tingting", "Chinese (Simplified) (Huihui / Xiaoxiao)"),
        "en": ("English (US)", "Samantha", "English (US) (Zira / David)"),
    }
    lang_label, mac_voice, win_voice = labels.get(code, ("English", "Samantha", "English (US)"))
    if plat == "win32":
        return (
            f"Install offline Windows speech pack once (free, works offline afterwards): "
            f"Settings -> Time & language -> Speech -> Manage voices -> Add voices -> {win_voice}."
        )
    if plat == "darwin":
        return (
            f"Install offline macOS voice once (free, works offline afterwards): "
            f"System Settings -> Accessibility -> Spoken Content -> System Voice -> Manage Voices -> "
            f"{lang_label} -> {mac_voice}."
        )
    return f"Offline OS speech synthesis is not available on {plat}; visual prompts and earcons remain active."


def _default_runner(argv: Sequence[str]) -> int:
    kwargs: Dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "timeout": 30,
        "check": False,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = WINDOWS_CREATE_NO_WINDOW
    return subprocess.run(list(argv), **kwargs).returncode  # type: ignore[arg-type]


def _play_windows_earcon_tone(key: str) -> bool:
    """Play an offline Windows earcon via stdlib ``winsound`` (zero console window)."""
    try:
        import winsound  # type: ignore[import-not-found]
    except ImportError:
        return False
    freq, dur = FALLBACK_WINDOWS_TONES.get(key, (660, 100))
    try:
        winsound.Beep(int(freq), int(dur))
        return True
    except RuntimeError:
        try:
            winsound.MessageBeep(getattr(winsound, "MB_OK", 0))
            return True
        except Exception:
            return False


class SpokenGuidance:
    """Offline, non-blocking spoken worker guidance with graceful earcon fallback.

    ``history`` records ``(lang, key, text, backend)`` for every request, where backend is
    ``"say"`` (macOS ``say``), ``"windows_tts"`` (Windows offline SAPI5/WinRT),
    ``"earcon"`` (offline system sound fallback), or ``"silent"`` (muted / no audio device /
    no fallback sound for that cue).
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
        earcon_player: Optional[Callable[[str], bool]] = None,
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
        self._powershell = (
            _find_windows_powershell(which) if self._platform == "win32" else None
        )
        self._earcon_player = earcon_player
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
        self.spoken: List[Tuple[str, str]] = []  # (voice, text) actually dispatched to TTS
        self.last_payloads: List[str] = []  # Base64 payloads dispatched on Windows (test inspection)
        self.last_error = ""
        self._last: Tuple[str, float] = ("", -1e9)
        self._queue: "queue.Queue[Optional[_DispatchItem]]" = queue.Queue()
        self._current: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    @property
    def _tts_backend_name(self) -> str:
        if self._platform == "win32":
            return "windows_tts"
        return "say"

    @property
    def _has_tts_executable(self) -> bool:
        if self._platform == "win32":
            return self._powershell is not None
        if self._platform == "darwin":
            return self._say is not None
        return False

    @property
    def _has_earcon_backend(self) -> bool:
        if self._earcon_player is not None:
            return True
        if self._platform == "darwin":
            return self._afplay is not None or self._custom_runner
        if self._platform == "win32":
            return True  # stdlib winsound (degrades gracefully if unavailable)
        return False

    # ---- voice discovery ------------------------------------------------------
    @property
    def voices(self) -> List[InstalledVoice]:
        if self._voices is None:
            if not self.enabled:
                self._voices = []
            elif self._platform == "win32" and self._powershell:
                self._voices = list_windows_voices(self._powershell)
            elif self._platform == "darwin" and self._say:
                self._voices = list_installed_voices(self._say, platform="darwin")
            else:
                self._voices = []
        return self._voices

    def _voice_entry_for(self, lang: str) -> Optional[InstalledVoice]:
        if not self.enabled or self.voice_muted:
            return None
        if not self._has_tts_executable and not self._custom_runner:
            return None
        return _select_voice_entry(lang, self.voices, override=self._overrides.get(normalize_language(lang)))

    def voice_for(self, lang: str) -> Optional[str]:
        entry = self._voice_entry_for(lang)
        return entry.name if entry is not None else None

    def backend_for(self, lang: str, key: Optional[str] = None) -> str:
        if not self.enabled:
            return "silent"
        if self._voice_entry_for(lang) is not None:
            return self._tts_backend_name
        if key is None or key in FALLBACK_EARCONS:
            if self._has_earcon_backend:
                return "earcon"
        return "silent"

    def status(self) -> Dict[str, object]:
        """Admin-facing report: installed voice per language, effective backend, and install hints."""
        languages: Dict[str, Dict[str, object]] = {}
        hints: Dict[str, str] = {}
        for code in SUPPORTED_LANGUAGES:
            entry = self._voice_entry_for(code)
            voice_name = entry.name if entry is not None else None
            languages[code] = {
                "voice": voice_name,
                "backend": self.backend_for(code),
            }
            if entry is not None and self._platform == "win32":
                languages[code]["engine"] = entry.engine
            if voice_name is None:
                hints[code] = voice_install_hint(code, platform=self._platform)
        return {
            "platform": self._platform,
            "enabled": self.enabled,
            "voice_muted": self.voice_muted,
            "say_available": bool(self._say),
            "windows_tts_available": bool(self._powershell),
            "rate_wpm": self.rate_wpm,
            "languages": languages,
            "install_hints": hints,
        }

    # ---- speaking --------------------------------------------------------------
    def say_key(self, key: str, lang: str, *, interrupt: bool = False, **kwargs: object) -> str:
        """Speak localised ``key``; returns the backend used (``say`` / ``windows_tts`` / ``earcon`` / ``silent``)."""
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

        payload_b64: Optional[str] = None
        earcon_key: Optional[str] = None
        if backend == "say":
            entry = self._voice_entry_for(code)
            assert entry is not None
            argv: Tuple[str, ...] = (str(self._say or "say"), "-v", entry.name, "-r", str(self.rate_wpm), text)
            self.spoken.append((entry.name, text))
        elif backend == "windows_tts":
            entry = self._voice_entry_for(code)
            assert entry is not None
            argv = build_windows_tts_command(self._powershell or "powershell.exe")
            payload_b64 = encode_windows_tts_payload(
                voice=entry.name,
                text=text,
                rate_wpm=self.rate_wpm,
                engine=entry.engine if entry.engine in ("sapi5", "winrt") else "sapi5",
            )
            self.spoken.append((entry.name, text))
            self.last_payloads.append(payload_b64)
        else:
            if self._platform == "win32" or self._earcon_player is not None:
                argv = ()
                earcon_key = key
            else:
                argv = (str(self._afplay or "afplay"), str(self.sounds_dir / f"{FALLBACK_EARCONS[key]}.aiff"))
        self._dispatch(
            _DispatchItem(argv, payload_b64=payload_b64, earcon_key=earcon_key),
            interrupt=interrupt,
        )
        return backend

    def say_keys(self, keys: Sequence[str], lang: str, *, interrupt: bool = False) -> List[str]:
        out = []
        for i, key in enumerate(keys):
            out.append(self.say_key(key, lang, interrupt=interrupt and i == 0))
        return out

    def _dispatch(
        self,
        item: _DispatchItem,
        *,
        interrupt: bool,
    ) -> None:
        if self._synchronous:
            self._run(item)
            return
        if interrupt:
            self._flush_queue()
            self._stop_current()
        self._ensure_thread()
        self._queue.put(item)

    def _run(self, item: _DispatchItem) -> None:
        argv = tuple(item)
        payload_b64 = item.payload_b64
        earcon_key = item.earcon_key
        try:
            if earcon_key is not None:
                if self._earcon_player is not None:
                    self._earcon_player(earcon_key)
                else:
                    _play_windows_earcon_tone(earcon_key)
                return
            if self._custom_runner:
                self._runner(argv)
                return
            popen_kwargs: Dict[str, object] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if self._platform == "win32" or sys.platform == "win32":
                popen_kwargs["creationflags"] = WINDOWS_CREATE_NO_WINDOW
                if payload_b64 is not None:
                    child_env = dict(os.environ)
                    child_env["PAXINI_TTS_PAYLOAD_B64"] = payload_b64
                    popen_kwargs["env"] = child_env
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(list(argv), **popen_kwargs)  # type: ignore[arg-type]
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
        """Render ``key`` to an audio file (AIFF on macOS, WAV on Windows); ``None`` if no voice."""
        code = normalize_language(lang)
        entry = self._voice_entry_for(code)
        if entry is None:
            return None
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = t(key, code, **kwargs)
        if self._platform == "win32":
            if self._powershell is None:
                return None
            payload_b64 = encode_windows_tts_payload(
                voice=entry.name,
                text=text,
                rate_wpm=self.rate_wpm,
                engine=entry.engine if entry.engine in ("sapi5", "winrt") else "sapi5",
                out_path=out,
            )
            child_env = dict(os.environ)
            child_env["PAXINI_TTS_PAYLOAD_B64"] = payload_b64
            run_kwargs: Dict[str, object] = {
                "capture_output": True,
                "text": True,
                "timeout": 60,
                "check": False,
                "env": child_env,
                "stdin": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                run_kwargs["creationflags"] = WINDOWS_CREATE_NO_WINDOW
            res = subprocess.run(
                list(build_windows_tts_command(self._powershell)),
                **run_kwargs,  # type: ignore[arg-type]
            )
            if res.returncode != 0 or not out.exists() or out.stat().st_size == 0:
                self.last_error = res.stderr.strip() or "windows tts produced no audio"
                return None
            return out

        if self._say is None:
            return None
        res = subprocess.run(
            [self._say, "-v", entry.name, "-r", str(self.rate_wpm), "-o", str(out), text],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if res.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            self.last_error = res.stderr.strip() or "say produced no audio"
            return None
        return out


__all__ = [
    "FALLBACK_EARCONS",
    "FALLBACK_WINDOWS_TONES",
    "InstalledVoice",
    "REQUIRED_INDONESIAN_PHRASES",
    "REQUIRED_VOICE_KEYS",
    "SpokenGuidance",
    "VOICE_CUE_KEYS",
    "VOICE_LOCALES",
    "VOICE_PREFERENCES",
    "WINDOWS_CREATE_NO_WINDOW",
    "WINDOWS_TTS_LIST_PS",
    "WINDOWS_TTS_SPEAK_PS",
    "build_windows_tts_command",
    "encode_windows_tts_payload",
    "list_installed_voices",
    "list_windows_voices",
    "parse_say_voices",
    "parse_windows_voices",
    "select_voice",
    "voice_install_hint",
]
