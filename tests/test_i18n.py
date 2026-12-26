"""Localisation parity tests for Worker Mode (en / zh / ms / id)."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from paxini_grip import i18n
from paxini_grip.batch_collection import VerifiedCondition
from paxini_grip.i18n import (
    CATALOG,
    SUPPORTED_LANGUAGES,
    all_keys,
    assert_catalog_complete,
    missing_translations,
    next_language,
    normalize_language,
    prompt_overrides_for,
    t,
    validate_language,
)
from paxini_grip.worker_hardware import PROMPT_KEYS, SafeCalibrationManager

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_supported_languages_are_en_zh_ms_id():
    assert SUPPORTED_LANGUAGES == ("en", "zh", "ms", "id")
    assert set(CATALOG) == {"en", "zh", "ms", "id"}


def test_full_key_parity_and_non_empty_translations():
    assert missing_translations() == {}
    assert_catalog_complete()
    en_keys = set(CATALOG["en"])
    for lang in SUPPORTED_LANGUAGES:
        assert set(CATALOG[lang]) == en_keys, lang
        for key, val in CATALOG[lang].items():
            assert isinstance(val, str) and val.strip(), (lang, key)


def test_translations_are_actually_translated():
    # Guard against copy-pasted English: core instructions must differ per language.
    for key in ("pinch_bread", "release_bread", "connect_glove", "sample_recorded", "batch_scan_prompt"):
        assert CATALOG["zh"][key] != CATALOG["en"][key]
        assert CATALOG["ms"][key] != CATALOG["en"][key]
        assert CATALOG["id"][key] != CATALOG["en"][key]
        assert CATALOG["id"][key] != CATALOG["ms"][key]
    assert re.search(r"[\u4e00-\u9fff]", CATALOG["zh"]["pinch_bread"])


def test_every_phase1_prompt_key_is_covered_and_english_matches_canonical_text():
    for key, text in PROMPT_KEYS.items():
        assert key in CATALOG["en"], key
        assert CATALOG["en"][key] == text, key
    required = [
        "Please connect your glove.",
        "Glove connected.",
        "Hold your hand open and keep still.",
        "Calibration complete.",
        "Please gently pinch the bread.",
        "Please release the bread.",
        "Sample recorded successfully.",
        "Please try again.",
    ]
    assert all(phrase in CATALOG["en"].values() for phrase in required)


def test_worker_mode_label_categories_present():
    keys = set(all_keys())
    for k in (
        "hud_glove_status", "hud_calibration_status", "hud_product", "hud_batch", "hud_task",
        "hud_accepted", "hud_rejected", "hud_today", "hud_sync", "status_sync_queued_offline",
        "alert_recalibration_refused_under_load", "alert_missing_finger", "alert_baseline_drift",
        "undo_done", "correction_saved", "batch_complete", "audio_sample_accepted",
    ):
        assert k in keys, k


def test_t_formats_and_falls_back_cleanly():
    assert t("task_progress", "en", done=12, target=50) == "12 / 50 specimens"
    assert t("task_progress", "ms", done=12, target=50) == "12 / 50 spesimen"
    assert "12" in t("task_progress", "zh", done=12, target=50)
    # Unsupported language -> English, never a crash in the live loop.
    assert t("pinch_bread", "fr") == "Please gently pinch the bread."
    assert t("pinch_bread", None) == "Please gently pinch the bread."
    # Missing placeholder kwargs stay visible instead of raising.
    assert "{done}" in t("task_progress", "en")
    with pytest.raises(KeyError):
        t("definitely_not_a_key", "en")


def test_language_normalisation_and_strict_validation():
    assert normalize_language("BM") == "ms"
    assert normalize_language("ms-MY") == "ms"
    assert normalize_language("zh-CN") == "zh"
    assert normalize_language("Mandarin") == "zh"
    assert normalize_language("vi") == "en"
    assert validate_language("zh") == "zh"
    with pytest.raises(ValueError):
        validate_language("vi")
    with pytest.raises(ValueError):
        validate_language("")
    assert [next_language(c) for c in ("en", "zh", "ms", "id")] == ["zh", "ms", "id", "en"]


def test_placeholder_mismatch_is_detected():
    bad = {lang: dict(table) for lang, table in CATALOG.items()}
    bad["zh"]["task_progress"] = "{done} 个样品"  # dropped {target}
    del bad["ms"]["pinch_bread"]
    bad["ms"]["bogus_extra"] = "x"
    problems = missing_translations(bad)
    assert "placeholders:task_progress" in problems["zh"]
    assert "missing:pinch_bread" in problems["ms"]
    assert "extra:bogus_extra" in problems["ms"]


def test_prompt_overrides_localise_safe_calibration_manager():
    cal = SafeCalibrationManager(prompt_overrides=prompt_overrides_for("ms"))
    assert cal.prompt("pinch_bread") == CATALOG["ms"]["pinch_bread"]
    cal.set_prompt_overrides(prompt_overrides_for("zh"))
    assert cal.prompt("release_bread") == CATALOG["zh"]["release_bread"]
    assert set(prompt_overrides_for("en")) == set(PROMPT_KEYS)


def test_every_key_referenced_by_worker_mode_exists():
    """Static scan: every literal i18n key used by the Worker Mode controller / HUD must exist."""
    keys = set(all_keys())
    src = (REPO_ROOT / "paxini_grip" / "worker_mode.py").read_text(encoding="utf-8")
    src += (REPO_ROOT / "paxini_grip" / "rerun_ui.py").read_text(encoding="utf-8")
    patterns = [
        r'\bt\("([a-z0-9_]+)"\s*[,)]',
        r'_set_instruction\(\s*"([a-z0-9_]+)"',
        r'_show_feedback\(\s*"[a-z]+",\s*"([a-z0-9_]+)"',
        r'_set_feedback\(\s*"[a-z]+",\s*"([a-z0-9_]+)"',
        r'_set_guidance\(\s*"([a-z0-9_]+)"',
        r'alerts\.(?:add|discard)\(\s*"([a-z0-9_]+)"',
        r'return False, "([a-z0-9_]+)"',
    ]
    found = set()
    for pat in patterns:
        found.update(re.findall(pat, src))
    assert len(found) > 30
    missing = sorted(k for k in found if k not in keys)
    assert missing == [], missing
    # Dynamically composed badge keys
    for state in ("connected", "reconnecting", "disconnected"):
        assert f"status_glove_{state}" in keys
    for state in ("ready", "calibrating", "drift_warning", "required"):
        assert f"status_cal_{state}" in keys
    for state in ("synced", "queued_offline", "syncing", "error", "disabled"):
        assert f"status_sync_{state}" in keys
    for cond in VerifiedCondition:
        assert f"condition_{cond.value}" in keys
    from paxini_grip.worker_mode import AUDIO_CUES

    for cue in AUDIO_CUES:
        assert f"audio_{cue}" in keys


def test_module_exports():
    assert callable(i18n.t) and "t" in i18n.__all__
