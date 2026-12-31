"""Unit tests for the frontend design contract and parser-based worker-sheet linter."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts import lint_worker_sheets, verify_paxini_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "design-contract.json"
BASELINE_PATH = REPO_ROOT / ".aevo" / "worker-sheets-lint-baseline.json"
ID_SHEET_REL = "docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"


def _stage_repo_fixture(tmp_path: Path) -> Path:
    """Copy design-contract, baseline, schemas, and worker sheets into an isolated tmp repo."""
    shutil.copy2(CONTRACT_PATH, tmp_path / "design-contract.json")
    (tmp_path / ".aevo").mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASELINE_PATH, tmp_path / ".aevo" / "worker-sheets-lint-baseline.json")
    shutil.copytree(REPO_ROOT / "schemas", tmp_path / "schemas")
    for rel in (
        "docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Worker-Quick-Start.html",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    return tmp_path


def test_design_contract_validates_against_schema_via_cli():
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "validate_artifacts.py"),
            "frontend-design-contract",
            str(CONTRACT_PATH),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert payload["valid"] is True
    assert payload["errors"] == []

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract["repo"] == "yichulau/paxini-grip"
    assert contract["lint_policy"]["baseline_backed"] is True
    assert contract["lint_policy"]["block_new_violations"] is True
    assert contract["lint_policy"]["enforcement_strategy"] == "ast_or_semantic"
    for comp_name, comp in contract["components"].items():
        assert comp["owns_internal_spacing"] is True, comp_name


def test_committed_baseline_passes_and_records_legacy_low_contrast_and_inline_styles():
    report = lint_worker_sheets.run_lint(repo_root=REPO_ROOT)
    assert report["ok"] is True, report
    assert report["errors"] == []
    assert report["new_violations"] == []
    assert report["files_scanned"] == [
        "docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Worker-Quick-Start.html",
    ]
    assert report["total_violations"] == report["baseline_violations"]
    assert report["total_violations"] > 0

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    rules_seen = {v["rule"] for v in baseline["violations"]}
    assert "low-contrast-text" in rules_seen
    assert "inline-style" in rules_seen
    assert "undeclared-color" in rules_seen
    assert "min-font-size" in rules_seen
    assert "negative-margin" in rules_seen
    assert "forbidden-overflow-hidden" in rules_seen

    # Verify known low-contrast legacy colours are recorded, not hidden
    low_contrast_details = [
        v["detail"] for v in baseline["violations"] if v["rule"] == "low-contrast-text"
    ]
    assert any("#1d9e55" in d for d in low_contrast_details)
    assert any("#e65100" in d for d in low_contrast_details)
    assert any("#888888" in d for d in low_contrast_details)


def test_new_undeclared_color_in_css_or_svg_fails(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # Inject a brand-new undeclared hex colour into CSS
    sheet.write_text(src.replace(".meta {", ".meta { background: #123456; "), encoding="utf-8")
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is False
    assert any(
        nv["rule"] == "undeclared-color" and "#123456" in nv["detail"]
        for nv in report["new_violations"]
    ), report["new_violations"]

    # Inject a new undeclared colour via rgb() in an inline SVG attribute
    sheet.write_text(src.replace('fill="#10262c"', 'fill="rgb(12, 34, 56)"', 1), encoding="utf-8")
    report_svg = lint_worker_sheets.run_lint(repo_root=repo)
    assert report_svg["ok"] is False
    assert any(
        nv["rule"] == "undeclared-color" and "#0c2238" in nv["detail"]
        for nv in report_svg["new_violations"]
    ), report_svg["new_violations"]


def test_new_inline_style_low_contrast_spacing_and_negative_margin_fail(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. New inline style
    sheet.write_text(
        src.replace('<div class="meta">', '<div class="meta" style="padding-top: 2mm">'),
        encoding="utf-8",
    )
    rep1 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep1["ok"] is False
    assert any(nv["rule"] == "inline-style" and "div.meta[style]" == nv["selector"] for nv in rep1["new_violations"])

    # 2. New low-contrast text pair using declared tokens (#70e8be mint on #ffffff = 1.56:1)
    sheet.write_text(src.replace(".say b.ok { color: #1d7a43; }", ".say b.ok { color: #70e8be; }"), encoding="utf-8")
    rep2 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep2["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and nv["selector"] == ".say b.ok"
        for nv in rep2["new_violations"]
    ), rep2["new_violations"]

    # 3. New undeclared spacing + negative margin + undeclared font-size
    sheet.write_text(
        src.replace(".meta {", ".meta { margin-left: -3mm; padding-left: 7.7mm; font-size: 13.7pt; "),
        encoding="utf-8",
    )
    rep3 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep3["ok"] is False
    new_rules = {nv["rule"] for nv in rep3["new_violations"]}
    assert {"negative-margin", "undeclared-spacing", "undeclared-font-size"}.issubset(new_rules), new_rules


def test_duplicate_increase_of_baselined_violation_fails(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")
    # Duplicate an existing baselined inline-style dot -> count goes from 1 to 2 -> must fail
    needle = '<span class="dot" style="background:#28c840"></span>'
    assert needle in src
    sheet.write_text(src.replace(needle, needle + needle, 1), encoding="utf-8")
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is False
    assert any(
        nv["rule"] == "inline-style" and nv["new_count"] == 1 and nv["current_count"] == 2
        for nv in report["new_violations"]
    ), report["new_violations"]


def test_parser_ignores_html_and_css_comments_without_false_positives(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")
    commented = src.replace(
        "/* Exactly one A4 page.",
        "/* Fake comment color: #ff00ff; overflow: hidden; margin-top: -9mm; font-size: 3pt; */\n  /* Exactly one A4 page.",
    ).replace(
        "<!-- 1 · Hubungkan sarung tangan -->",
        '<!-- <div style="color:#abcdef;margin:-5mm">commented out</div> -->\n    <!-- 1 · Hubungkan sarung tangan -->',
    )
    sheet.write_text(commented, encoding="utf-8")
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is True, report
    assert report["new_violations"] == []


def test_fixing_legacy_violation_passes_and_reports_baseline_burndown(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")
    # Fix `.lang` contrast from #1d9e55 (3.46:1) to declared AA token #17864a (4.62:1)
    # and retry button fill from #e65100 (3.79:1) to declared AA token #c84500 (4.88:1)
    fixed = src.replace("#1d9e55", "#17864a").replace("#e65100", "#c84500")
    sheet.write_text(fixed, encoding="utf-8")

    en_sheet = repo / "packaging/macos/quick_start/Paxini-Grip-Worker-Quick-Start.html"
    en_src = en_sheet.read_text(encoding="utf-8")
    en_sheet.write_text(
        en_src.replace("#1d9e55", "#17864a").replace("#e65100", "#c84500").replace("#888", "#666"),
        encoding="utf-8",
    )

    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is True, report
    assert report["new_violations"] == []
    resolved_rules = {(rv["selector"], rv["rule"]) for rv in report["resolved_violations"]}
    assert (".lang", "low-contrast-text") in resolved_rules
    assert ("header .sub .sep", "low-contrast-text") in resolved_rules
    assert ("header .sub .sep", "undeclared-color") in resolved_rules


def test_missing_baseline_and_write_baseline_bypass_are_rejected(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    (repo / ".aevo" / "worker-sheets-lint-baseline.json").unlink()
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is False
    assert any("Missing lint baseline file" in e for e in report["errors"])

    # Anti-bypass: verify_paxini_gates rejects --write-baseline in .aevo-verify.json
    manifest = json.loads((REPO_ROOT / ".aevo-verify.json").read_text(encoding="utf-8"))
    manifest["mandatory_invariants"][1]["command"] = "python scripts/lint_worker_sheets.py --write-baseline"
    (tmp_path / ".aevo-verify.json").write_text(json.dumps(manifest), encoding="utf-8")
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / ".github" / "workflows" / "aevo-verification.yml", wf_dir / "aevo-verification.yml")
    errs = verify_paxini_gates.check_verification_config_invariant(tmp_path)
    assert any("--write-baseline" in e for e in errs), errs
