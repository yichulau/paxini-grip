"""Offline Indonesian voice guidance, first-launch language selection, persistence & admin precedence.

Unit tests drive :class:`WorkerModeController` with synthetic ``HardwareFrameSample`` objects (the
live runner itself has no synthetic data path). Real macOS ``say`` synthesis is exercised only when
an Indonesian voice is installed on the machine running the tests.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from paxini_grip.batch_collection import BatchCollectionSession, load_task_schedule
from paxini_grip.cli import build_parser
from paxini_grip.i18n import CATALOG, SUPPORTED_LANGUAGES, t
from paxini_grip.language_prefs import (
    ENV_DEFAULT_LANGUAGE,
    PRECEDENCE,
    language_pref_path,
    load_saved_language,
    parse_env_file,
    resolve_worker_language,
    save_language_preference,
)
from paxini_grip.rerun_ui import (
    WORKER_CONTROL_KEYS,
    WORKER_LANGUAGE_CONTROL_KEYS,
    WorkerRerunHud,
    build_worker_mode_blueprint,
)
from paxini_grip.voice_guidance import (
    FALLBACK_EARCONS,
    MACOS_SYSTEM_SOUNDS_DIR,
    REQUIRED_INDONESIAN_PHRASES,
    REQUIRED_VOICE_KEYS,
    InstalledVoice,
    SpokenGuidance,
    list_installed_voices,
    parse_say_voices,
    select_voice,
)
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_mode import (
    LIVE_GUIDED_HOLD_S,
    AudioFeedback,
    SyncStatusTracker,
    WorkerModeController,
    WorkerPhase,
    WorkerQualityConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERS = ("Thumb-Tip", "Index-Tip")
DT = 1.0 / 91.0
CODE = "PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET={target}"

SAY_OUTPUT = """\
Albert              en_US    # Hello! My name is Albert.
Amira               ms_MY    # Hi my name is Amira
Bad News            en_US    # Hello! My name is Bad News.
Damayanti           id_ID    # Halo! Nama saya Damayanti.
Eddy (Chinese (China mainland)) zh_CN    # 你好！我叫Eddy。
Eddy (English (US)) en_US    # Hello! My name is Eddy.
Samantha            en_US    # Hello! My name is Samantha.
Tingting            zh_CN    # 你好！我叫婷婷。
"""
ALL_VOICES = parse_say_voices(SAY_OUTPUT)
NO_INDONESIAN = [v for v in ALL_VOICES if v.locale != "id_ID"]


def _guide(voices=ALL_VOICES, **kw):
    calls = []
    kw.setdefault("env", {})
    g = SpokenGuidance(voices=voices, runner=lambda argv: calls.append(list(argv)) or 0, synchronous=True,
                       platform="darwin", which=lambda name: f"/usr/bin/{name}", repeat_suppress_s=0.0, **kw)
    return g, calls


def _frame(tm, fz=None, *, z=0, fingers=FINGERS):
    fz = fz or {}
    forces = {n: (0.0, 0.0, float(fz.get(n, 0.0))) for n in fingers}
    dist = {n: [(0, 0, (z if fz.get(n, 0.0) > 0 else 0))] * 85 for n in fingers}
    return HardwareFrameSample(timestamp_s=tm, forces_n=forces, distributed_lsb=dist)


class VoiceRig:
    """Synthetic 91 Hz frames into a controller with an injected offline voice guide."""

    def __init__(self, tmp_path: Path, *, lang="id", voices=ALL_VOICES, guided_hold_s=LIVE_GUIDED_HOLD_S,
                 connect=True, **kw):
        self.session = BatchCollectionSession(tmp_path / "batch", worker_id="glove_01")
        self.voice, self.calls = _guide(voices)
        self.saved_langs = []
        self.c = WorkerModeController(
            self.session, lang=lang, voice=self.voice,
            audio=AudioFeedback(enabled=True, player=lambda cue, path: None),
            quality=WorkerQualityConfig(guided_hold_s=guided_hold_s),
            episode_sink=lambda pinch, meta: "/data/ep.npz",
            on_language_change=lambda code, source: self.saved_langs.append((code, source)),
            **kw,
        )
        self.t = 0.0
        if connect:
            self.c.on_glove_connected(FINGERS, now=0.0)
            self.idle(3.0)

    def step(self, fz=None, z=0, fingers=FINGERS):
        self.t += DT
        return self.c.process_frame(_frame(self.t, fz, z=z, fingers=fingers), self.t)

    def idle(self, seconds):
        for _ in range(int(seconds / DT)):
            self.step()

    def pinch(self, peak=2.0, hold_s=1.7, z=8, settle_s=2.0, fingers=FINGERS):
        for _ in range(int(hold_s / DT)):
            self.step({n: peak for n in fingers}, z=z)
        self.idle(settle_s)

    def keys(self):
        return [key for _, key, _, _ in self.voice.history]

    def texts(self):
        return [text for _, text in self.voice.spoken]


# ---------------------------------------------------------------------------
# Voice discovery & selection
# ---------------------------------------------------------------------------


def test_parse_say_voices_handles_names_with_spaces_and_parentheses():
    names = {v.name: v.locale for v in ALL_VOICES}
    assert names["Damayanti"] == "id_ID" and names["Amira"] == "ms_MY"
    assert names["Eddy (Chinese (China mainland))"] == "zh_CN"
    assert names["Bad News"] == "en_US"
    assert len(ALL_VOICES) == 8


def test_select_voice_prefers_natural_voice_and_never_crosses_languages():
    assert select_voice("id-ID", ALL_VOICES) == "Damayanti"
    assert select_voice("ms", ALL_VOICES) == "Amira"
    assert select_voice("zh", ALL_VOICES) == "Tingting"
    assert select_voice("en", ALL_VOICES) == "Samantha"
    # No Indonesian voice installed -> None (never read Indonesian with an English / Malay voice).
    assert select_voice("id", NO_INDONESIAN) is None
    # Novelty voices are never auto-selected.
    assert select_voice("en", [InstalledVoice("Bad News", "en_US"), InstalledVoice("Albert", "en_US")]) is None
    # Admin override is honoured only for a voice of the right language.
    assert select_voice("id", ALL_VOICES, override="Samantha") == "Damayanti"
    assert select_voice("en", ALL_VOICES, override="Eddy (English (US))") == "Eddy (English (US))"


def test_spoken_guidance_speaks_all_eleven_required_indonesian_phrases_verbatim_with_damayanti():
    g, calls = _guide()
    for key in REQUIRED_VOICE_KEYS:
        assert g.say_key(key, "id-ID") == "say"
    assert [c[-1] for c in calls] == [REQUIRED_INDONESIAN_PHRASES[k] for k in REQUIRED_VOICE_KEYS]
    for argv in calls:
        assert argv[:3] == ["/usr/bin/say", "-v", "Damayanti"] and argv[3] == "-r"
    assert g.status()["languages"]["id"] == {"voice": "Damayanti", "backend": "say"}


def test_existing_languages_speak_with_their_own_voices():
    g, calls = _guide()
    for lang, voice in (("en", "Samantha"), ("zh", "Tingting"), ("ms", "Amira")):
        g.say_key("pinch_bread", lang)
        assert calls[-1][2] == voice and calls[-1][-1] == CATALOG[lang]["pinch_bread"]


def test_graceful_offline_fallback_without_indonesian_voice():
    g, calls = _guide(NO_INDONESIAN)
    assert g.voice_for("id") is None
    assert g.say_key("pinch_bread", "id") == "earcon"
    assert calls[-1] == ["/usr/bin/afplay", str(MACOS_SYSTEM_SOUNDS_DIR / f"{FALLBACK_EARCONS['pinch_bread']}.aiff")]
    # Prompts that already have an event earcon (e.g. "Sample recorded") stay silent here.
    n = len(calls)
    assert g.say_key("sample_recorded", "id") == "silent" and len(calls) == n
    # English still speaks normally on the same machine.
    assert g.say_key("pinch_bread", "en") == "say" and calls[-1][2] == "Samantha"
    for key in FALLBACK_EARCONS.values():
        assert (MACOS_SYSTEM_SOUNDS_DIR / f"{key}.aiff").name.endswith(".aiff")
    if sys.platform == "darwin" and MACOS_SYSTEM_SOUNDS_DIR.exists():
        for name in set(FALLBACK_EARCONS.values()):
            assert (MACOS_SYSTEM_SOUNDS_DIR / f"{name}.aiff").is_file(), name


def test_voice_mute_switches_and_non_macos_degrade_silently():
    g, calls = _guide(env={"PAXINI_VOICE": "0"})
    assert g.say_key("pinch_bread", "id") == "earcon" and calls[-1][0] == "/usr/bin/afplay"
    g, calls = _guide(env={"PAXINI_AUDIO": "0"})
    assert g.say_key("pinch_bread", "id") == "silent" and calls == []
    linux = SpokenGuidance(platform="linux", env={})
    assert linux.say_key("pinch_bread", "id") == "silent"
    assert linux.history[-1] == ("id", "pinch_bread", "Cubit roti perlahan.", "silent")
    g, calls = _guide(env={"PAXINI_VOICE_ID": "Damayanti", "PAXINI_VOICE_RATE": "150"})
    g.say_key("try_again", "id")
    assert calls[-1][1:5] == ["-v", "Damayanti", "-r", "150"]


def test_repeat_suppression_and_interrupt_keep_one_instruction_at_a_time():
    clock = [0.0]
    calls = []
    g = SpokenGuidance(voices=ALL_VOICES, runner=lambda argv: calls.append(argv) or 0, synchronous=True,
                       platform="darwin", which=lambda n: n, env={}, repeat_suppress_s=4.0, clock=lambda: clock[0])
    g.say_key("release_bread", "id")
    g.say_key("release_bread", "id")
    assert len(calls) == 1  # not nagging while the phrase is fresh
    clock[0] = 5.0
    g.say_key("release_bread", "id")
    assert len(calls) == 2
    # Asynchronous mode: an interrupting prompt flushes stale queued phrases.
    played = []
    a = SpokenGuidance(voices=ALL_VOICES, runner=lambda argv: played.append(argv[-1]) or 0, platform="darwin",
                       which=lambda n: n, env={}, repeat_suppress_s=0.0)
    a._ensure_thread = lambda: None  # hold the queue so we can inspect it
    a.say_key("pinch_bread", "id")
    a.say_key("hold_pinch", "id")
    a.say_key("connect_glove", "id", interrupt=True)
    queued = []
    while not a._queue.empty():
        queued.append(a._queue.get_nowait()[-1])
    assert queued == ["Silakan hubungkan sarung tangan."]


def test_voice_guidance_module_is_offline_only():
    src = (REPO_ROOT / "paxini_grip" / "voice_guidance.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    for banned in ("urllib", "requests", "http", "socket", "huggingface_hub", "openai", "google", "boto3",
                   "gtts", "pyttsx3", "elevenlabs", "azure"):
        assert banned not in mods, banned
    assert "https://" not in src and "http://" not in src


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS `say` only")
def test_real_offline_macos_synthesis_with_installed_indonesian_voice(tmp_path: Path):
    voices = list_installed_voices()
    guide = SpokenGuidance(enabled=True, env={}, voices=voices)
    voice = guide.voice_for("id")
    if voice is None:
        # Graceful degradation path verified on machines without an Indonesian voice.
        assert guide.backend_for("id", "pinch_bread") in ("earcon", "silent")
        pytest.skip("no Indonesian (id_ID) macOS voice installed on this machine")
    assert any(v.locale == "id_ID" for v in voices)
    for idx, key in enumerate(REQUIRED_VOICE_KEYS, start=1):
        out = guide.synthesize_to_file(key, "id", tmp_path / f"{idx:02d}_{key}.aiff")
        assert out is not None and out.stat().st_size > 2000, (key, guide.last_error)
        assert out.read_bytes()[:4] == b"FORM"  # AIFF container


# ---------------------------------------------------------------------------
# Controller: full hands-free spoken workflow
# ---------------------------------------------------------------------------


def _ordered_subsequence(seq, wanted):
    it = iter(seq)
    return all(any(x == w for x in it) for w in wanted)


def test_full_indonesian_spoken_workflow_connect_to_shift_complete(tmp_path: Path):
    sched = tmp_path / "tasks.json"
    sched.write_text(json.dumps({"tasks": [
        {"task_id": "T1", "product": "baguette", "batch_id": "BG-1", "verified_condition": "verified_firm", "target": 2},
    ]}), encoding="utf-8")
    sync = SyncStatusTracker(enabled=True)
    rig = VoiceRig(tmp_path, connect=False, schedule=load_task_schedule(sched), sync=sync)
    rig.c.announce()
    rig.c.on_glove_connected(FINGERS, now=0.0)
    rig.idle(3.0)
    rig.c.handle_action("next_task", now=rig.t)
    rig.idle(2.0)
    rig.pinch()                     # accepted
    rig.pinch(peak=0.45)            # rejected: too light -> guidance + try again
    rig.idle(2.0)
    rig.pinch()                     # accepted -> batch + shift complete
    assert rig.c.shift_complete() and rig.c.instruction_key == "shift_complete"
    rig.idle(2.0)
    assert rig.c.phase == WorkerPhase.BATCH_COMPLETE and rig.c.instruction_key == "shift_complete"
    # Background sync finishes -> "All data sent".
    assert sync.begin()
    rig.c.tick(rig.t)
    sync.succeed(sync.pending)
    rig.c.tick(rig.t + 0.1)
    assert rig.c.feedback_key == "all_data_sent"

    texts = rig.texts()
    expected = [
        "Silakan hubungkan sarung tangan.", "Buka tangan dan jangan bergerak.", "Kalibrasi berhasil.",
        "Cubit roti perlahan.", "Tahan selama satu setengah detik.", "Lepaskan roti.", "Sampel berhasil direkam.",
        "Lanjutkan ke roti berikutnya.", "Cubitan terlalu pelan. Cubit sedikit lebih kuat.", "Silakan coba lagi.",
        "Pekerjaan hari ini selesai.", "Semua data berhasil dikirim.",
    ]
    assert _ordered_subsequence(texts, expected), texts
    assert set(REQUIRED_INDONESIAN_PHRASES.values()) <= set(texts)
    # Every spoken phrase is Indonesian (never an English fallback) and voiced by Damayanti.
    en_values = set(CATALOG["en"].values())
    assert all(text not in en_values for text in texts)
    assert {voice for voice, _ in rig.voice.spoken} == {"Damayanti"}
    # "Go on to the next bread" replaces a redundant "Pinch the bread" right after a success.
    i = texts.index("Lanjutkan ke roti berikutnya.")
    assert texts[i + 1] != "Cubit roti perlahan."


def test_guided_hold_prompt_timing_and_legacy_default(tmp_path: Path):
    rig = VoiceRig(tmp_path / "a")
    rig.c.handle_scan(CODE.format(target=3), now=rig.t)
    rig.idle(2.0)
    for _ in range(int(0.6 / DT)):
        rig.step({n: 2.0 for n in FINGERS}, z=8)
    assert rig.c.instruction_key == "hold_pinch"  # still holding: not told to release yet
    for _ in range(int(1.1 / DT)):
        rig.step({n: 2.0 for n in FINGERS}, z=8)
    assert rig.c.instruction_key == "release_bread"
    # A release before 1.5 s is still accepted (QC uses min_pinch_s, not the guided hold).
    rig.idle(2.0)
    rig.pinch(hold_s=0.6)
    assert rig.session.progress().accepted == 2
    # Legacy default (guided_hold_s=0) keeps the previous prompt flow untouched.
    legacy = VoiceRig(tmp_path / "b", guided_hold_s=0.0)
    legacy.c.handle_scan(CODE.format(target=3), now=legacy.t)
    legacy.idle(2.0)
    for _ in range(int(0.6 / DT)):
        legacy.step({n: 2.0 for n in FINGERS}, z=8)
    assert legacy.c.instruction_key == "release_bread"
    assert "hold_pinch" not in legacy.keys()
    assert WorkerQualityConfig().guided_hold_s == 0.0 and LIVE_GUIDED_HOLD_S == 1.5


def test_repeated_calibration_refusal_is_spoken_once_not_every_retry(tmp_path: Path):
    rig = VoiceRig(tmp_path, connect=False)
    rig.c.on_glove_connected(FINGERS, now=0.0)
    for _ in range(int(3.0 / DT)):
        rig.step({n: 1.5 for n in FINGERS}, z=6)
    assert rig.c.instruction_key == "release_bread"
    assert rig.texts().count("Lepaskan roti.") == 1


@pytest.mark.parametrize("lang", ["en", "zh", "ms"])
def test_existing_languages_full_spoken_workflow(tmp_path: Path, lang):
    rig = VoiceRig(tmp_path, lang=lang)
    rig.c.handle_scan(CODE.format(target=3), now=rig.t)
    rig.idle(2.0)
    rig.pinch()
    texts = rig.texts()
    for key in ("hold_hand_open", "calibration_complete", "pinch_bread", "hold_pinch", "release_bread",
                "sample_recorded", "next_bread"):
        assert CATALOG[lang][key] in texts, (lang, key)
    assert rig.session.progress().accepted == 1


def test_no_indonesian_voice_still_completes_workflow_with_earcons(tmp_path: Path):
    rig = VoiceRig(tmp_path, voices=NO_INDONESIAN)
    rig.c.handle_scan(CODE.format(target=3), now=rig.t)
    rig.idle(2.0)
    rig.pinch()
    assert rig.session.progress().accepted == 1
    assert rig.voice.spoken == []  # never an English / Malay voice reading Indonesian
    backends = {b for *_, b in rig.voice.history}
    assert backends <= {"earcon", "silent"} and "earcon" in backends
    assert rig.c.hud_snapshot().instruction_key == "pinch_bread"  # big on-screen text still drives the flow


# ---------------------------------------------------------------------------
# First-launch language selector
# ---------------------------------------------------------------------------


def test_first_launch_selector_blocks_calibration_until_a_language_tile_is_tapped(tmp_path: Path):
    rig = VoiceRig(tmp_path, lang="id", connect=False, language_selection=True)
    rig.c.announce()
    spoken_langs = [lang for lang, key, _, _ in rig.voice.history if key == "choose_language"]
    assert spoken_langs == ["id", "en", "zh", "ms"]  # admin default first, every worker can understand
    rig.c.on_glove_connected(FINGERS, now=0.0)
    rig.idle(2.0)
    snap = rig.c.hud_snapshot()
    assert snap.language_selection is True
    assert rig.c.calibration.active_calibration is None  # waits for the worker's choice
    rig.c.handle_action("language", now=rig.t)  # preview cycles without saving
    assert rig.c.lang == "en" and rig.saved_langs == []
    rig.c.handle_action("lang_id", now=rig.t)  # big Bahasa Indonesia tile
    assert rig.c.lang == "id" and rig.saved_langs == [("id", "first_launch")]
    assert rig.c.language_selection_pending is False
    assert "Bahasa disimpan: Bahasa Indonesia" in rig.texts()
    assert rig.texts()[-1] == "Buka tangan dan jangan bergerak."  # current instruction re-announced
    rig.idle(3.0)
    assert rig.c.calibration_status == "ready"
    # Later on-screen language switches persist too.
    rig.c.handle_action("language", now=rig.t)
    assert rig.saved_langs[-1] == ("en", "worker_switch")


def test_first_launch_selector_keyboard_confirm_and_timeout(tmp_path: Path):
    rig = VoiceRig(tmp_path / "a", lang="zh", connect=False, language_selection=True)
    rig.c.handle_action("confirm", now=0.0)
    assert rig.saved_langs == [("zh", "first_launch")]
    rig2 = VoiceRig(tmp_path / "b", lang="id", connect=False, language_selection=True,
                    language_selection_timeout_s=10.0)
    rig2.c.tick(0.0)
    rig2.c.tick(9.0)
    assert rig2.c.language_selection_pending
    rig2.c.tick(10.5)  # hands-free worker never stays stuck on the selector
    assert not rig2.c.language_selection_pending and rig2.saved_langs == [("id", "first_launch_timeout")]
    from paxini_grip.worker_mode import WORKER_KEY_ACTIONS

    assert [WORKER_KEY_ACTIONS[k] for k in "1234"] == ["lang_id", "lang_en", "lang_zh", "lang_ms"]


class _FakeRR:
    class Clear:
        @staticmethod
        def flat():
            return "clear"

    def __init__(self):
        self.logged = []
        self.blueprints = []

    def Image(self, arr):
        return ("image", getattr(arr, "shape", None))

    def TextDocument(self, text, media_type=None):
        return ("text", text)

    def log(self, path, payload, static=False):
        self.logged.append((path, payload))

    def send_blueprint(self, bp, **kw):
        self.blueprints.append(bp)

    Viewer = object


def test_rerun_hud_swaps_control_row_to_four_language_tiles(tmp_path: Path):
    rig = VoiceRig(tmp_path, connect=False, language_selection=True)
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="id", controls=True)
    assert hud.controls_enabled
    hud.render(rig.c.hud_snapshot())
    assert hud.control_keys() == WORKER_LANGUAGE_CONTROL_KEYS
    assert set(hud._buttons) == set(WORKER_LANGUAGE_CONTROL_KEYS)
    assert rr.blueprints, "blueprint re-sent for the selector layout"
    rig.c.handle_action("lang_ms", now=0.0)
    hud.render(rig.c.hud_snapshot())
    # Normal Worker Mode keeps the worker buttons AND the persistent direct-select language bar.
    normal = WORKER_CONTROL_KEYS + WORKER_LANGUAGE_CONTROL_KEYS
    assert hud.control_keys() == normal and set(hud._buttons) == set(normal)
    assert any(p.startswith("worker/controls/lang_id/") and payload == "clear" for p, payload in rr.logged)
    bp = build_worker_mode_blueprint([], lang="id", control_keys=WORKER_LANGUAGE_CONTROL_KEYS)
    assert bp is not None


# ---------------------------------------------------------------------------
# Language persistence & admin preconfiguration precedence
# ---------------------------------------------------------------------------


def test_precedence_cli_over_saved_over_env_over_pilot_config_over_provisioned_over_default(tmp_path: Path):
    home = tmp_path / "home"
    (home / "config").mkdir(parents=True)
    assert PRECEDENCE == ("cli", "saved_preference", "env", "pilot_config", "worker_config", "builtin_default")

    r = resolve_worker_language(worker_home=home, env={})
    assert (r.language, r.source, r.first_launch) == ("en", "builtin_default", True)

    r = resolve_worker_language(worker_home=home, env={}, provisioned_language="ms")
    assert (r.language, r.source) == ("ms", "worker_config")

    (home / "pilot_config.env").write_text(
        "# admin\nPAXINI_PILOT_COLLECTION_ONLY=1\nexport PAXINI_DEFAULT_LANGUAGE='id_ID'\n", encoding="utf-8")
    r = resolve_worker_language(worker_home=home, env={}, provisioned_language="ms")
    assert (r.language, r.source, r.first_launch) == ("id", "pilot_config", True)

    r = resolve_worker_language(worker_home=home, env={ENV_DEFAULT_LANGUAGE: "zh-CN"}, provisioned_language="ms")
    assert (r.language, r.source, r.admin_default) == ("zh", "env", "zh")

    save_language_preference(home, "ms-MY", source="first_launch")
    r = resolve_worker_language(worker_home=home, env={ENV_DEFAULT_LANGUAGE: "zh-CN"})
    assert (r.language, r.source, r.first_launch, r.admin_default) == ("ms", "saved_preference", False, "zh")

    r = resolve_worker_language(cli_language="id-ID", worker_home=home, env={ENV_DEFAULT_LANGUAGE: "zh"})
    assert (r.language, r.source, r.first_launch) == ("id", "cli", False)
    assert r.to_dict()["language_tag"] == "id-ID"


def test_invalid_values_are_skipped_with_warnings_and_legacy_codes_fall_back(tmp_path: Path):
    home = tmp_path / "home"
    (home / "config").mkdir(parents=True)
    language_pref_path(home).write_text("{not json", encoding="utf-8")
    assert load_saved_language(home) is None
    r = resolve_worker_language(worker_home=home, env={ENV_DEFAULT_LANGUAGE: "klingon"}, provisioned_language="vi")
    assert (r.language, r.source) == ("en", "builtin_default")
    assert any("klingon" in w for w in r.warnings)
    assert not any("vi" in w for w in r.warnings)  # legacy provisioning code: silent English fallback
    with pytest.raises(ValueError):
        save_language_preference(home, "fr")


def test_preference_persists_across_restarts_and_app_bundle_upgrades(tmp_path: Path):
    import importlib.util

    home = tmp_path / "Application Support" / "PaxiniGrip"
    path = save_language_preference(home, "id-ID", source="first_launch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["language"] == "id" and payload["language_tag"] == "id-ID"
    assert path == home / "config" / "language_preference.json"
    spec = importlib.util.spec_from_file_location("build_macos_worker_app", REPO_ROOT / "scripts" / "build_macos_worker_app.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    for _ in range(2):  # install, then "upgrade" (the builder deletes & recreates the .app)
        res = builder.build_macos_app_bundle(out_dir=tmp_path / "Applications", repo_root=REPO_ROOT,
                                             python_path=Path(sys.executable), bundle_model=False, check_signing=False)
        assert not Path(res["app_bundle"]).joinpath("Contents", "config").exists()
        r = resolve_worker_language(worker_home=home, env={})
        assert (r.language, r.source, r.first_launch) == ("id", "saved_preference", False)


def test_parse_env_file_semantics(tmp_path: Path):
    p = tmp_path / "pilot_config.env"
    p.write_text('# c\nA=1\nexport B="two"\nC = \'x y\'\nnoequals\n\n', encoding="utf-8")
    assert parse_env_file(p) == {"A": "1", "B": "two", "C": "x y"}
    assert parse_env_file(tmp_path / "missing.env") == {}


def _headless(monkeypatch):
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", headless)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: [])
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    renders = []
    orig = ui.WorkerRerunHud.render
    monkeypatch.setattr(ui.WorkerRerunHud, "render", lambda self, s: (renders.append(s), orig(self, s)))
    return renders


def test_live_runner_uses_admin_env_default_and_shows_first_launch_selector(tmp_path: Path, monkeypatch):
    from paxini_grip.worker_mode import run_worker_mode

    renders = _headless(monkeypatch)
    monkeypatch.setenv(ENV_DEFAULT_LANGUAGE, "id-ID")
    rc = run_worker_mode(worker_home=tmp_path / "home", no_sync=True, audio=False, controls=False,
                         duration=0.6, admin_diagnostics=True)
    assert rc == 0 and renders
    last = renders[-1]
    assert last.lang == "id" and last.language_selection is True
    assert last.diagnostics["language"]["source"] == "env"
    assert not (tmp_path / "home" / "config" / "language_preference.json").exists()


def test_live_runner_reads_pilot_config_and_saved_preference_skips_selector(tmp_path: Path, monkeypatch):
    from paxini_grip.worker_mode import run_worker_mode

    renders = _headless(monkeypatch)
    monkeypatch.delenv(ENV_DEFAULT_LANGUAGE, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    (home / "pilot_config.env").write_text("PAXINI_DEFAULT_LANGUAGE=id-ID\n", encoding="utf-8")
    run_worker_mode(worker_home=home, no_sync=True, audio=False, controls=False, duration=0.4)
    assert renders[-1].lang == "id" and renders[-1].language_selection is True
    save_language_preference(home, "zh", source="first_launch")
    renders.clear()
    run_worker_mode(worker_home=home, no_sync=True, audio=False, controls=False, duration=0.4)
    assert renders[-1].lang == "zh" and renders[-1].language_selection is False
    assert renders[-1].instruction_key == "connect_glove"
    renders.clear()
    run_worker_mode(worker_home=home, no_sync=True, audio=False, controls=False, duration=0.4, lang="ms")
    assert renders[-1].lang == "ms"  # CLI beats the saved preference
    assert load_saved_language(home) == "zh"  # ...without overwriting it


# ---------------------------------------------------------------------------
# CLI & provisioning
# ---------------------------------------------------------------------------


def test_cli_accepts_indonesian_locale_aliases_and_new_flags(tmp_path: Path):
    p = build_parser()
    for flag in ("--lang", "--language"):
        for alias in ("id", "id-ID", "id_ID", "indonesian"):
            assert p.parse_args(["worker", flag, alias]).lang == "id"
    a = p.parse_args(["worker", "--language", "zh-CN", "--no-voice", "--no-language-selector"])
    assert a.lang == "zh" and a.no_voice and a.no_language_selector
    assert p.parse_args(["worker"]).lang is None
    with pytest.raises(SystemExit):
        p.parse_args(["worker", "--lang", "fr"])
    assert p.parse_args(["provision-worker", "--device-id", "g", "--site-id", "s", "--language", "id-ID"]).language == "id"
    assert p.parse_args(["provision-worker", "--device-id", "g", "--site-id", "s", "--language", "vi"]).language == "vi"
    assert p.parse_args(["voice-check", "--language", "id-ID"]).language == "id"


def test_provisioning_stores_canonical_indonesian_default(tmp_path: Path):
    from paxini_grip.worker_lifecycle import WorkerPaths, load_worker_config, provision_worker

    paths = WorkerPaths.resolve(tmp_path / "home")
    res = provision_worker(paths, device_id="glove_id_01", site_id="pabrik_roti_a", default_language="id-ID")
    assert res["default_language"] == "id"
    cfg = load_worker_config(paths)
    r = resolve_worker_language(worker_home=paths.root, env={}, provisioned_language=cfg.default_language)
    assert (r.language, r.source, r.first_launch) == ("id", "worker_config", True)


def test_voice_check_cli_reports_offline_voice_status(tmp_path: Path):
    env = dict(os.environ, PAXINI_AUDIO="1")
    proc = subprocess.run([sys.executable, "-m", "paxini_grip.cli", "voice-check", "--language", "id"],
                          capture_output=True, text=True, timeout=120, env=env, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    entry = report["languages"]["id"]
    assert entry["language_tag"] == "id-ID"
    assert entry["phrases"]["hold_pinch"] == "Tahan selama satu setengah detik."
    assert entry["backend"] in ("say", "earcon", "silent")
    if sys.platform == "darwin" and any(v.locale == "id_ID" for v in list_installed_voices()):
        assert entry["voice"] and entry["backend"] == "say"


def test_all_languages_have_voice_cue_coverage():
    for lang in SUPPORTED_LANGUAGES:
        for key in REQUIRED_VOICE_KEYS:
            assert t(key, lang).strip()
