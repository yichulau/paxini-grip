"""Indonesian 1-page A4 quick-start sheet, packaging wiring, and admin language provisioning."""
from __future__ import annotations

import html
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from paxini_grip.language_prefs import (
    ENV_DEFAULT_LANGUAGE,
    clear_language_preference,
    load_saved_language,
    parse_env_file,
    resolve_worker_language,
    save_language_preference,
    set_admin_default_language,
)
from paxini_grip.voice_guidance import REQUIRED_INDONESIAN_PHRASES

REPO_ROOT = Path(__file__).resolve().parents[1]
QS_SRC = REPO_ROOT / "packaging" / "macos" / "quick_start"
ID_TEMPLATE = QS_SRC / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
ID_PDF = REPO_ROOT / "docs" / "quick_start" / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"
ID_HTML = REPO_ROOT / "docs" / "quick_start" / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
CHROME = Path(os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))

MALAY_IN_GUIDE = re.compile(
    r"\b(sila|sambung|sambungkan|butang|ralat|muat naik|kemas kini|cuba|berjaya|tetapan|paparan|peranti|"
    r"imbas|kelompok|penyelia|semula|tetingkap|cas sahaja|sahaja|picit|skrin)\b",
    re.IGNORECASE,
)


def _visible_text(markup: str) -> str:
    body = re.sub(r"(?s)<(style|script)[^>]*>.*?</\1>", " ", markup)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body)))


def test_indonesian_quick_start_template_is_complete_natural_indonesian():
    src = ID_TEMPLATE.read_text(encoding="utf-8")
    assert '<html lang="id">' in src and "@page { size: A4 portrait" in src
    assert "__VERSION__" in src and "__SHA__" in src
    text = _visible_text(src)
    for phrase in REQUIRED_INDONESIAN_PHRASES.values():
        assert phrase in text, phrase
    # Covers connection, language choice, calibration, batch, pinch / hold / release, retry, finish,
    # colours, offline, troubleshooting — each with an inline SVG illustration.
    for word in ("Hubungkan sarung tangan", "pilih bahasa", "Buka tangan", "Tugas berikutnya", "tahan 1,5 detik",
                 "Peringatan", "Selesai", "Warna di layar", "Tanpa internet", "Ada masalah", "Panggil supervisor"):
        assert word in text, word
    assert src.count('<section class="step"') == 6 and src.count("<svg") >= 8
    assert not MALAY_IN_GUIDE.search(text), MALAY_IN_GUIDE.findall(text)
    for english in ("Plug in", "Open Paxini", "Pinch", "Close window", "Problem?", "Colours"):
        assert english not in text, english
    # Static print document only: no scripts, no remote assets, no live web UI.
    assert "<script" not in src and "http://" not in src and "https://" not in src


def test_trilingual_en_zh_bm_quick_start_template_kept_intact():
    src = (QS_SRC / "Paxini-Grip-Worker-Quick-Start.html").read_text(encoding="utf-8")
    text = _visible_text(src)
    for phrase in ("Plug in glove", "插上手套", "Pasang sarung tangan", "Problem?", "Masalah?"):
        assert phrase in text, phrase
    assert "__VERSION__" in src and "<script" not in src


def test_committed_indonesian_pdf_is_exactly_one_a4_page_with_all_phrases():
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(str(ID_PDF))
    assert len(reader.pages) == 1
    box = reader.pages[0].mediabox
    assert abs(float(box.width) - 595) <= 1 and abs(float(box.height) - 842) <= 1  # A4 portrait
    text = re.sub(r"\s+", " ", reader.pages[0].extract_text() or "")
    for phrase in REQUIRED_INDONESIAN_PHRASES.values():
        assert phrase in text, phrase
    assert "Paxini Grip – Panduan Cepat" in text and "Bahasa Indonesia" in text
    # The committed HTML is the rendered template (placeholders substituted).
    rendered = ID_HTML.read_text(encoding="utf-8")
    assert "__VERSION__" not in rendered
    assert _visible_text(rendered).replace("0.1.0", "__VERSION__").count("Tahan selama satu setengah detik.") == 1


@pytest.mark.skipif(not CHROME.exists(), reason="headless Google Chrome not installed")
def test_render_script_produces_verified_one_page_sheets(tmp_path: Path):
    env = dict(os.environ, PYTHON=sys.executable, CHROME=str(CHROME))
    proc = subprocess.run(
        ["/bin/bash", str(QS_SRC / "render_quick_start.sh"), str(tmp_path), "9.9.9", "abc1234"],
        capture_output=True, text=True, timeout=300, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert len(results) == 2 and all(r["ok"] and r["pages"] == 1 for r in results), results
    by_name = {Path(r["pdf"]).name: r for r in results}
    ident = by_name["Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"]
    assert (ident["width_pt"], ident["height_pt"]) == (595, 842)
    assert ident["boxes_checked"] >= 9 and ident["problems"] == []
    assert "9.9.9" in (tmp_path / "Paxini-Grip-Panduan-Cepat-Pekerja-ID.html").read_text(encoding="utf-8")


@pytest.mark.skipif(not CHROME.exists(), reason="headless Google Chrome not installed")
def test_layout_checker_detects_overflow(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("check_quick_start", QS_SRC / "check_quick_start.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = ID_TEMPLATE.read_text(encoding="utf-8")
    bloated = src.replace("Tugas Anda: cubit roti", "Tugas Anda: " + "cubit roti dengan benar. " * 60 + " cubit roti")
    probe = tmp_path / "Bloated-ID.html"
    probe.write_text(bloated, encoding="utf-8")
    layout = mod.measure_layout(probe)
    assert layout["problems"], "an overflowing sheet must be rejected"


def test_app_builder_bundles_indonesian_quick_start(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("build_macos_worker_app", REPO_ROOT / "scripts" / "build_macos_worker_app.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    res = builder.build_macos_app_bundle(out_dir=tmp_path / "dist", repo_root=REPO_ROOT,
                                         python_path=Path(sys.executable), bundle_model=False, check_signing=False)
    app = Path(res["app_bundle"])
    bundled = app / "Contents" / "Resources" / "quick_start" / ID_PDF.name
    assert bundled.is_file() and bundled.read_bytes() == ID_PDF.read_bytes()
    manifest = json.loads(Path(res["manifest"]).read_text(encoding="utf-8"))
    assert f"Contents/Resources/quick_start/{ID_PDF.name}" in manifest["quick_start"]


def test_installer_and_render_script_wiring():
    installer = (REPO_ROOT / "scripts" / "install_worker_macos.sh").read_text(encoding="utf-8")
    assert "PAXINI_DEFAULT_LANGUAGE" in installer and "set-default-language" in installer
    render = (QS_SRC / "render_quick_start.sh").read_text(encoding="utf-8")
    assert "Paxini-Grip-Panduan-Cepat-Pekerja-ID" in render and "Paxini-Grip-Worker-Quick-Start" in render
    assert "check_quick_start.py" in render
    for name in ("pilot_config.env", "pilot_config.id-ID.env"):
        values = parse_env_file(REPO_ROOT / "packaging" / "macos" / name)
        assert values["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
        assert values["PAXINI_DISABLE_ONLINE_LEARNING"] == "1"
        assert values["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert parse_env_file(REPO_ROOT / "packaging" / "macos" / "pilot_config.id-ID.env")[ENV_DEFAULT_LANGUAGE] == "id-ID"
    assert ENV_DEFAULT_LANGUAGE not in parse_env_file(REPO_ROOT / "packaging" / "macos" / "pilot_config.env")
    admin = (REPO_ROOT / "packaging" / "macos" / "ADMIN_PROVISIONING.md").read_text(encoding="utf-8")
    for needle in ("PAXINI_DEFAULT_LANGUAGE=id-ID", "Damayanti", "set-default-language", "--language",
                   "Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf", "PAXINI_PILOT_COLLECTION_ONLY=1"):
        assert needle in admin, needle


# ---------------------------------------------------------------------------
# Admin preconfiguration
# ---------------------------------------------------------------------------


def test_set_admin_default_language_preserves_pilot_locks(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    shutil.copy2(REPO_ROOT / "packaging" / "macos" / "pilot_config.env", home / "pilot_config.env")
    set_admin_default_language(home, "id_ID")
    set_admin_default_language(home, "id-ID")  # idempotent, no duplicate lines
    txt = (home / "pilot_config.env").read_text(encoding="utf-8")
    assert txt.count("PAXINI_DEFAULT_LANGUAGE=") == 1
    vals = parse_env_file(home / "pilot_config.env")
    assert vals[ENV_DEFAULT_LANGUAGE] == "id-ID" and vals["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
    assert vals["PAXINI_DISABLE_ONLINE_LEARNING"] == "1" and vals["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    fresh = tmp_path / "fresh"
    set_admin_default_language(fresh, "ms")
    vals = parse_env_file(fresh / "pilot_config.env")
    assert vals[ENV_DEFAULT_LANGUAGE] == "ms-MY" and vals["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
    with pytest.raises(ValueError):
        set_admin_default_language(fresh, "fr")


def test_set_default_language_cli_and_reset_worker_choice(tmp_path: Path):
    home = tmp_path / "home"
    save_language_preference(home, "zh")
    env = dict(os.environ)
    env.pop(ENV_DEFAULT_LANGUAGE, None)
    proc = subprocess.run(
        [sys.executable, "-m", "paxini_grip.cli", "set-default-language", "id-ID", "--worker-home", str(home)],
        capture_output=True, text=True, timeout=60, env=env, cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["effective"]["language"] == "zh" and out["effective"]["source"] == "saved_preference"
    assert out["effective"]["admin_default"] == "id"
    proc = subprocess.run(
        [sys.executable, "-m", "paxini_grip.cli", "set-default-language", "id", "--worker-home", str(home),
         "--reset-worker-choice"],
        capture_output=True, text=True, timeout=60, env=env, cwd=str(REPO_ROOT),
    )
    out = json.loads(proc.stdout)
    assert out["worker_choice_cleared"] is True and load_saved_language(home) is None
    assert out["effective"]["language"] == "id" and out["effective"]["first_launch"] is True
    assert clear_language_preference(home) is False
    r = resolve_worker_language(worker_home=home, env={})
    assert (r.language, r.source) == ("id", "pilot_config")
