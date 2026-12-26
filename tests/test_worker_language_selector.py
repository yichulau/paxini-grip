"""Persistent, direct-select native-name language selector throughout Worker Mode.

Covers the six worker-language requirements: English default, an always-visible direct-select
(no cycling) native-name selector, immediate live switching of instructions / buttons /
feedback / audio without interrupting collection, persistence across restarts, and the
preserved ``L`` cycle key + first-launch selector. Frames are synthetic ``HardwareFrameSample``
objects fed to the controller (the live runner has no synthetic data path).
"""
from __future__ import annotations

from pathlib import Path

from paxini_grip.i18n import CATALOG, DEFAULT_LANGUAGE, t
from paxini_grip.language_prefs import load_saved_language, resolve_worker_language, save_language_preference
from paxini_grip.rerun_ui import (
    WORKER_CONTROL_KEYS,
    WORKER_LANGUAGE_CHOICES,
    WORKER_LANGUAGE_CONTROL_KEYS,
    WorkerRerunHud,
    build_worker_mode_blueprint,
    format_worker_language_bar_markdown,
    format_worker_status_markdown,
    worker_mode_layout_spec,
)
from paxini_grip.worker_mode import WORKER_KEY_ACTIONS, ScannerKeyBuffer, WorkerPhase

from tests.test_voice_and_language_prefs import CODE, DT, FINGERS, VoiceRig, _FakeRR

NATIVE = {"en": "English", "id": "Bahasa Indonesia", "zh": "中文", "ms": "Bahasa Melayu"}


def test_english_is_the_default_without_saved_or_admin_language(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    r = resolve_worker_language(worker_home=home, env={})
    assert DEFAULT_LANGUAGE == "en" and (r.language, r.source) == ("en", "builtin_default")


def test_native_names_for_every_language():
    assert {code: t("language_name", code) for code in WORKER_LANGUAGE_CHOICES} == NATIVE


def test_language_bar_is_visible_throughout_worker_mode_with_native_names(tmp_path: Path):
    rig = VoiceRig(tmp_path, lang="en")  # no first-launch selector: normal Worker Mode
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="en", controls=True)
    hud.render(rig.c.hud_snapshot())
    # Every language has its own clickable tile next to the worker buttons (no cycling needed).
    assert set(WORKER_LANGUAGE_CONTROL_KEYS) <= set(hud._buttons)
    assert set(WORKER_CONTROL_KEYS) <= set(hud._buttons)
    spec = worker_mode_layout_spec([], control_keys=hud.control_keys())
    assert spec["primary"]["language_bar"] == [f"worker/controls/{k}" for k in WORKER_LANGUAGE_CONTROL_KEYS]
    assert "worker/controls/lang_id" not in spec["primary"]["controls"]
    bp = build_worker_mode_blueprint([], lang="en", control_keys=hud.control_keys())
    assert type(bp.root_container).__name__ == "Vertical"
    # The status card always lists the 4 native names with their direct keys, current one highlighted.
    status = format_worker_status_markdown(rig.c.hud_snapshot())
    bar = format_worker_language_bar_markdown("en")
    assert bar in status
    assert bar == "🌐 `1` Bahasa Indonesia · `2` 🟢 **English** · `3` 中文 · `4` Bahasa Melayu"
    # Still visible while paused and in every language.
    rig.c.handle_action("pause", now=rig.t)
    for code in WORKER_LANGUAGE_CHOICES:
        rig.c.handle_action(f"lang_{code}", now=rig.t)
        hud.render(rig.c.hud_snapshot())
        assert set(WORKER_LANGUAGE_CONTROL_KEYS) <= set(hud._buttons)
        assert all(NATIVE[c] in format_worker_status_markdown(rig.c.hud_snapshot()) for c in NATIVE)


def test_direct_select_indonesian_without_cycling_by_tile_and_key(tmp_path: Path):
    rig = VoiceRig(tmp_path / "a", lang="en")
    rig.c.handle_action("lang_id", now=rig.t)  # one tap on the "Bahasa Indonesia" tile
    assert rig.c.lang == "id" and rig.saved_langs == [("id", "worker_switch")]
    # Keys 1-4 are direct selectors anytime in Worker Mode (not only the first-launch screen).
    assert [WORKER_KEY_ACTIONS[k] for k in "1234"] == ["lang_id", "lang_en", "lang_zh", "lang_ms"]
    rig2 = VoiceRig(tmp_path / "b", lang="en")
    buf = ScannerKeyBuffer()
    events = buf.feed("1", 0.0) + buf.poll(1.0)
    assert events == [("key", "lang_id")]
    rig2.c.handle_action(events[0][1], now=rig2.t)
    assert rig2.c.lang == "id" and [lang for lang, _ in rig2.saved_langs] == ["id"]


def test_rerun_tile_click_selects_language_directly(tmp_path: Path):
    rig = VoiceRig(tmp_path, lang="en")
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="en", controls=True)
    hud.render(rig.c.hud_snapshot())
    path = hud._buttons["lang_zh"]
    assert path.split("/")[2] == "lang_zh"  # the entity the viewer-selection listener maps to an action
    hud._events.put(path.split("/")[2])  # what _listen() enqueues when the worker clicks the tile
    rig.c.handle_action(hud.poll_action(), now=rig.t)
    hud.repaint_after_click("lang_zh")
    hud.render(rig.c.hud_snapshot())
    assert rig.c.lang == "zh" and hud._buttons["lang_zh"] != path  # fresh entity: re-clickable


def test_live_switch_updates_everything_without_interrupting_collection(tmp_path: Path):
    rig = VoiceRig(tmp_path, lang="en")
    rig.c.handle_scan(CODE.format(target=5), now=rig.t)
    rig.idle(2.0)
    rig.pinch()
    assert rig.session.progress().accepted == 1
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="en", controls=True)
    hud.render(rig.c.hud_snapshot())
    # Mid-pinch switch: the active pinch, batch and counts survive untouched.
    for _ in range(int(0.4 / DT)):
        rig.step({n: 2.0 for n in FINGERS}, z=8)
    assert rig.c.phase == WorkerPhase.PINCHING
    batch_before = rig.session.progress().batch_id
    n_spoken = len(rig.texts())
    blueprints = len(rr.blueprints)
    rig.c.handle_action("lang_id", now=rig.t)
    assert rig.c.phase == WorkerPhase.PINCHING
    snap = rig.c.hud_snapshot()
    assert snap.lang == "id" and snap.accepted == 1 and snap.batch_id == batch_before
    hud.render(snap)
    # Instructions, feedback and buttons re-localised at once.
    texts = [payload[1] for _, payload in rr.logged if isinstance(payload, tuple) and payload[0] == "text"]
    assert any(CATALOG["id"][snap.instruction_key] in txt for txt in texts)
    assert any("Bahasa: Bahasa Indonesia" in txt for txt in texts)  # language_switched feedback
    assert len(rr.blueprints) > blueprints  # view titles re-localised
    assert hud._last_controls_key[0] == "id"  # button tiles repainted in Indonesian
    # Audio: the language name, then the current instruction, both in Indonesian voice.
    new_texts = rig.texts()[n_spoken:]
    assert new_texts[0] == CATALOG["id"]["language_name"]
    assert CATALOG["id"][snap.instruction_key] in new_texts
    assert {voice for voice, _ in rig.voice.spoken[n_spoken:]} == {"Damayanti"}
    # Finish the pinch: it is still recorded, and later cues stay Indonesian.
    for _ in range(int(1.3 / DT)):
        rig.step({n: 2.0 for n in FINGERS}, z=8)
    rig.idle(2.0)
    assert rig.session.progress().accepted == 2
    assert CATALOG["id"]["sample_recorded"] in rig.texts()[n_spoken:]


def test_live_switch_persists_across_restart(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    rig = VoiceRig(tmp_path / "run1", lang="en")
    rig.c.on_language_change = lambda code, source: save_language_preference(home, code, source=source)
    rig.c.handle_action("lang_id", now=rig.t)
    assert load_saved_language(home) == "id"
    r = resolve_worker_language(worker_home=home, env={})  # next app launch
    assert (r.language, r.source, r.first_launch) == ("id", "saved_preference", False)


def test_l_cycle_key_and_first_launch_selector_still_work(tmp_path: Path):
    assert WORKER_KEY_ACTIONS["l"] == "language"
    rig = VoiceRig(tmp_path / "a", lang="en")
    rig.c.handle_action("language", now=rig.t)
    assert rig.c.lang == "zh" and rig.saved_langs == [("zh", "worker_switch")]
    first = VoiceRig(tmp_path / "b", lang="en", connect=False, language_selection=True)
    rr = _FakeRR()
    hud = WorkerRerunHud(rr, lang="en", controls=True)
    hud.render(first.c.hud_snapshot())
    assert hud.control_keys() == WORKER_LANGUAGE_CONTROL_KEYS  # big 4-tile first-launch screen
    first.c.handle_action("lang_id", now=0.0)
    assert first.saved_langs == [("id", "first_launch")] and not first.c.language_selection_pending
    hud.render(first.c.hud_snapshot())
    assert hud.control_keys() == WORKER_CONTROL_KEYS + WORKER_LANGUAGE_CONTROL_KEYS
