"""Bahasa Indonesia (id-ID) worker localisation: parity, no English fallback, no Malay leaks, layout.

These tests treat Indonesian as a first-class worker language: every worker-facing string must be
natural Indonesian (never English, never copied Bahasa Malaysia) and must fit the large Rerun
banner without truncation.
"""
from __future__ import annotations

from pathlib import Path
import re
import string

import pytest

from paxini_grip.i18n import (
    CATALOG,
    LANGUAGE_TAGS,
    SUPPORTED_LANGUAGES,
    all_keys,
    language_tag,
    missing_translations,
    normalize_language,
    prompt_overrides_for,
    t,
    validate_language,
)
from paxini_grip.rerun_ui import (
    WORKER_BANNER_HEADLINE_PT,
    WORKER_BANNER_MAX_HEADLINE_LINES,
    WORKER_BANNER_SUB_PT,
    WORKER_LANGUAGE_CHOICES,
    WorkerHudSnapshot,
    _worker_font,
    _wrap_text,
    fit_worker_headline,
    format_worker_instruction_markdown,
    format_worker_status_markdown,
    render_worker_banner,
    render_worker_control_tile,
    worker_banner_text,
)
from paxini_grip.voice_guidance import REQUIRED_INDONESIAN_PHRASES, REQUIRED_VOICE_KEYS, VOICE_CUE_KEYS
from paxini_grip.worker_hardware import PROMPT_KEYS

REPO_ROOT = Path(__file__).resolve().parents[1]
ID = CATALOG["id"]

# Placeholder values used when rendering templated strings in layout checks (worst-case lengths).
KW = {
    "target": 50, "done": 49, "batch_id": "B20261225-01", "product": "Baguette", "index": 49,
    "specimen_id": "B20261225-01-S0049", "language": "Bahasa Indonesia", "task_id": "T-2026-12-26-01",
    "count": 128, "accepted": 120, "rejected": 8, "supervisor_id": "SPV-01", "label": "Terverifikasi: segar",
    "confidence": 91, "piece": "P0007", "age_h": "24", "touch": 2, "touches_target": 3,
    "sensors": "Index-Tip", "gloves": "glove_win_01, glove_win_02, glove_win_03", "limit": 3,
}

# Bahasa Malaysia false friends that must NEVER appear in Indonesian worker strings.
# ("saat" is deliberately absent: Indonesian "saat kalibrasi" = "during calibration".)
MALAY_FALSE_FRIENDS = (
    "sila", "sambungkan", "disambungkan", "menyambung", "butang", "ralat", "muat naik", "kemas kini",
    "cuba", "berjaya", "tetapan", "paparan", "peranti", "imbas", "diimbas", "kelompok", "tugasan",
    "seterusnya", "penyelia", "rekod", "direkodkan", "kerosakan", "dikesan", "semula", "sahkan",
    "disahkan", "luar talian", "penyegerakan", "disegerakkan", "pentadbir", "kod", "sahaja", "boleh",
    "kerana", "baharu", "percubaan", "maklum balas", "picit", "picitan", "pejal", "awak",
    "dahulu", "spesimen", "dihantar", "anjakan", "julat",
)
# Common English worker-UI words that would indicate an untranslated / fallback string.
ENGLISH_LEAKS = (
    "the", "please", "your", "and", "with", "glove", "bread", "pinch", "release", "sample", "samples",
    "try", "again", "scan", "press", "next", "task", "error", "calibration", "connected", "recorded",
    "complete", "hold", "open", "keep", "still", "synced", "offline", "queued", "undo", "pause",
    "resume", "confirm", "language", "today", "accepted", "rejected", "saved", "data rate", "specimen",
)
# Proper nouns / shared technical words allowed verbatim in Indonesian.
ALLOWED_VERBATIM = {"Paxini", "Grip", "USB", "QR", "Enter", "N", "P", "S", "U", "R", "L", "Admin"}
# Keys whose Indonesian text legitimately equals English (product name / dash / loanword).
ID_EQUALS_EN_ALLOWED = {"value_none", "hud_batch"}
# Keys whose Indonesian text legitimately equals Malay (identical everyday vocabulary in both).
ID_EQUALS_MS_ALLOWED = {
    "audio_sample_accepted", "audio_sample_rejected", "audio_undo", "button_language", "button_pause",
    "button_undo", "hud_accepted", "hud_calibration_status", "hud_glove_status", "hud_language",
    "hud_product", "hud_rejected", "language_saved", "language_switched", "sample_rejected",
    "status_paused", "value_none", "view_diagnostics", "view_tactile", "view_worker",
}


def _words(text: str) -> list[str]:
    clean = string.Formatter()
    plain = "".join(lit for lit, *_ in clean.parse(text))  # drop {placeholders}
    return re.findall(r"[A-Za-zÀ-ÿ']+", plain)


# ---------------------------------------------------------------------------
# Catalogue parity / completeness
# ---------------------------------------------------------------------------


def test_indonesian_is_supported_with_exact_key_parity_across_all_four_languages():
    assert "id" in SUPPORTED_LANGUAGES and set(CATALOG) == {"en", "zh", "ms", "id"}
    assert missing_translations() == {}
    reference = set(CATALOG["en"])
    for lang in SUPPORTED_LANGUAGES:
        assert set(CATALOG[lang]) == reference, lang
        for key, val in CATALOG[lang].items():
            assert isinstance(val, str) and val.strip(), (lang, key)
            assert val == val.strip() or key == "scan_manual_prompt", (lang, key)
    assert LANGUAGE_TAGS["id"] == "id-ID" and language_tag("indonesian") == "id-ID"


@pytest.mark.parametrize(
    "alias, code",
    [
        ("id", "id"), ("id-ID", "id"), ("id_ID", "id"), ("ID-id", "id"), ("indonesian", "id"),
        ("Indonesia", "id"), ("Bahasa Indonesia", "id"), ("in-ID", "id"),
        ("en", "en"), ("en-US", "en"), ("en_GB", "en"),
        ("zh", "zh"), ("zh-CN", "zh"), ("zh_Hans", "zh"),
        ("ms", "ms"), ("ms-MY", "ms"), ("bm", "ms"), ("BM", "ms"), ("Bahasa Melayu", "ms"),
    ],
)
def test_locale_aliases_normalise_cleanly(alias, code):
    assert normalize_language(alias) == code
    assert validate_language(alias) == code


def test_required_eleven_indonesian_voice_phrases_are_catalogued_verbatim():
    assert len(REQUIRED_VOICE_KEYS) == 11 and set(REQUIRED_VOICE_KEYS) == set(REQUIRED_INDONESIAN_PHRASES)
    expected = [
        "Silakan hubungkan sarung tangan.",
        "Buka tangan dan jangan bergerak.",
        "Kalibrasi berhasil.",
        "Cubit roti perlahan.",
        "Tahan selama satu setengah detik.",
        "Lepaskan roti.",
        "Sampel berhasil direkam.",
        "Silakan coba lagi.",
        "Lanjutkan ke roti berikutnya.",
        "Semua data berhasil dikirim.",
        "Pekerjaan hari ini selesai.",
    ]
    assert [ID[k] for k in REQUIRED_VOICE_KEYS] == expected
    assert [REQUIRED_INDONESIAN_PHRASES[k] for k in REQUIRED_VOICE_KEYS] == expected
    for key in VOICE_CUE_KEYS:
        assert key in CATALOG["en"], key
    # The SafeCalibrationManager prompt overrides pick up the Indonesian canonical prompts.
    overrides = prompt_overrides_for("id-ID")
    assert set(overrides) == set(PROMPT_KEYS)
    assert overrides["connect_glove"] == "Silakan hubungkan sarung tangan."
    assert overrides["pinch_bread"] == "Cubit roti perlahan."


# ---------------------------------------------------------------------------
# Zero English fallback when id / id-ID is selected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", ["id", "id-ID", "id_ID", "indonesian"])
def test_no_english_fallback_for_any_key_when_indonesian_selected(code):
    for key in all_keys():
        assert t(key, code, **KW) == ID[key].format(**{k: v for k, v in KW.items()}) or "{" in ID[key], key
        assert t(key, code) == ID[key], key
        if key not in ID_EQUALS_EN_ALLOWED:
            assert ID[key] != CATALOG["en"][key], f"{key} is still English"


def test_indonesian_strings_contain_no_english_ui_words():
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in ENGLISH_LEAKS) + r")\b", re.IGNORECASE)
    offenders = {}
    for key, text in ID.items():
        hits = [m.group(0) for m in pat.finditer(" ".join(_words(text)))]
        if hits:
            offenders[key] = hits
    assert offenders == {}, offenders


def test_rendered_indonesian_hud_has_no_english_labels():
    snap = WorkerHudSnapshot(
        lang="id", instruction_key="pinch_bread", feedback_key="next_specimen",
        feedback_kwargs={"index": 3, "target": 50}, glove_status="connected", calibration_status="ready",
        product_name="Baguette", batch_id="B20261225-01", verified_condition="verified_fresh", task_target=50,
        task_done=2, next_specimen_id="B20261225-01-S0003", accepted=2, rejected=1, sync_status="queued_offline",
        sync_pending=3,
    )
    text = format_worker_instruction_markdown(snap) + "\n" + format_worker_status_markdown(snap)
    for word in ("Glove", "Calibration", "Product", "Accepted", "Rejected", "Today", "Cloud sync",
                 "Shortcuts", "Language", "Connected", "Ready", "Queued", "specimens", "Please"):
        assert word not in text, word
    for phrase in ("Cubit roti perlahan.", "Sarung tangan", "Terhubung", "Siap", "Tersimpan, menunggu internet (3)",
                   "Bahasa Indonesia", "2 / 50 sampel"):
        assert phrase in text, phrase


# ---------------------------------------------------------------------------
# Zero Bahasa Malaysia substitution / false-friend leaks
# ---------------------------------------------------------------------------


def test_no_bahasa_malaysia_false_friends_in_indonesian_strings():
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in MALAY_FALSE_FRIENDS) + r")\b", re.IGNORECASE)
    offenders = {k: pat.findall(v) for k, v in ID.items() if pat.search(v)}
    assert offenders == {}, offenders


def test_indonesian_is_not_a_copy_of_bahasa_malaysia():
    same = {k for k in ID if ID[k] == CATALOG["ms"][k]}
    assert same <= ID_EQUALS_MS_ALLOWED, sorted(same - ID_EQUALS_MS_ALLOWED)
    # Every worker instruction / guidance sentence (not just labels) must differ from Malay.
    for key in REQUIRED_VOICE_KEYS + tuple(k for k in ID if k.startswith(("quality_", "batch_", "undo_"))):
        assert ID[key] != CATALOG["ms"][key], key
    assert ID["language_name"] == "Bahasa Indonesia" and CATALOG["ms"]["language_name"] == "Bahasa Melayu"


def test_indonesian_uses_natural_everyday_worker_vocabulary():
    joined = " ".join(ID.values()).lower()
    for word in ("hubungkan", "sarung tangan", "roti", "cubit", "tahan", "lepaskan", "berhasil",
                 "coba lagi", "periksa", "kabel", "kirim", "selesai", "simpan", "batal", "ulang", "pindai"):
        assert word in joined, word


# ---------------------------------------------------------------------------
# Text wrapping / line length / layout bounds for worker-facing prompts
# ---------------------------------------------------------------------------


def _instruction_keys() -> set[str]:
    src = (REPO_ROOT / "paxini_grip" / "worker_mode.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'_set_instruction\(\s*"([a-z0-9_]+)"', src))
    keys |= set(re.findall(r'_show_feedback\(\s*"[a-z]+",\s*"([a-z0-9_]+)"', src))
    assert {"connect_glove", "pinch_bread", "hold_pinch", "release_bread", "shift_complete"} <= keys
    return keys


GUIDANCE_KEYS = (
    "pressure_detected_release", "hand_moved_retry", "sensor_fault_check", "missing_finger", "baseline_drift",
    "quality_too_light", "quality_too_short", "quality_too_long", "quality_too_hard", "quality_one_finger",
    "quality_sensor_fault", "alert_recalibration_refused_under_load", "next_specimen",
)


@pytest.fixture(scope="module")
def draw():
    from PIL import Image, ImageDraw

    return ImageDraw.Draw(Image.new("RGB", (16, 16)))


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_every_instruction_headline_fits_banner_without_truncation(draw, lang):
    for key in sorted(_instruction_keys()):
        text = t(key, lang, **KW)
        size, lines = fit_worker_headline(draw, text, 1600 - 80)
        full = _wrap_text(draw, text, _worker_font(size, True), 1600 - 80)
        assert len(full) <= WORKER_BANNER_MAX_HEADLINE_LINES, (lang, key, size, full)
        assert size >= 52, (lang, key, size)  # large readable text from arm's length
        if lang == "id":
            # Indonesian prompts are kept short enough for the full 68 pt headline.
            assert size == WORKER_BANNER_HEADLINE_PT, (key, size, full)


def test_indonesian_guidance_fits_one_banner_line_and_core_prompts_are_short(draw):
    small = _worker_font(WORKER_BANNER_SUB_PT, False)
    for key in GUIDANCE_KEYS:
        lines = _wrap_text(draw, t(key, "id", **KW), small, 1600 - 80)
        assert len(lines) == 1, (key, lines)
    for key in REQUIRED_VOICE_KEYS:
        # One instruction at a time: each spoken / headline cue is one short sentence.
        assert len(ID[key]) <= 40 and ID[key].count(".") == 1, key


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_control_tiles_and_language_selector_labels_fit(draw, lang):
    for key in ("button_next_task", "button_undo", "button_recalibrate", "button_pause", "button_resume",
                "button_confirm", "language_name"):
        label = t(key, lang)
        # No tiny auto-shrunk text: Indonesian labels fit at 28 pt, every language at >= 24 pt.
        font = _worker_font(28 if lang == "id" else 24, True)
        assert draw.textlength(label, font=font) <= 300 - 32, (lang, key)
        tile = render_worker_control_tile(label)
        assert tile.shape == (96, 300, 3)
    snap = WorkerHudSnapshot(lang=lang, language_selection=True)
    headline, subs = worker_banner_text(snap)
    assert headline == t("choose_language", lang)
    size, lines = fit_worker_headline(draw, headline, 1520)
    assert size == WORKER_BANNER_HEADLINE_PT and len(lines) == 1
    for sub in subs:
        assert len(_wrap_text(draw, sub, _worker_font(WORKER_BANNER_SUB_PT, False), 1520)) == 1
    md = format_worker_instruction_markdown(snap)
    for code in WORKER_LANGUAGE_CHOICES:
        assert t("language_name", code) in md and t("choose_language", code) in md
    assert render_worker_banner(snap).shape == (230, 1600, 3)


def test_indonesian_banner_renders_large_text_for_every_core_prompt():
    for key in REQUIRED_VOICE_KEYS:
        img = render_worker_banner(WorkerHudSnapshot(lang="id", instruction_key=key, instruction_kind="success"))
        assert img.shape == (230, 1600, 3)
        assert (img > 250).any()  # white headline text drawn


# ---------------------------------------------------------------------------
# Existing languages stay fully functional
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang, phrase", [
    ("en", "Please gently pinch the bread."),
    ("zh", "请轻轻捏住面包。"),
    ("ms", "Sila picit roti dengan perlahan."),
    ("id", "Cubit roti perlahan."),
])
def test_existing_languages_unchanged_and_new_keys_translated(lang, phrase):
    assert t("pinch_bread", lang) == phrase
    for key in ("hold_pinch", "next_bread", "all_data_sent", "shift_complete", "choose_language", "batch_ready"):
        assert t(key, lang).strip()
        if lang != "en":
            assert t(key, lang) != t(key, "en"), (lang, key)
    assert re.search(r"[\u4e00-\u9fff]", t("shift_complete", "zh"))
