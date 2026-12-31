"""Unit tests for the frontend design contract and parser-based worker-sheet linter."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import lint_worker_sheets, verify_paxini_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "design-contract.json"
BASELINE_PATH = REPO_ROOT / ".aevo" / "worker-sheets-lint-baseline.json"
ID_SHEET_REL = "docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"
EN_SHEET_REL = "packaging/macos/quick_start/Paxini-Grip-Worker-Quick-Start.html"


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
    assert report["stale_baseline_entries"] == []
    assert report["files_scanned"] == [
        "docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "packaging/macos/quick_start/Paxini-Grip-Worker-Quick-Start.html",
    ]
    assert report["total_violations"] == report["baseline_violations"]
    assert report["total_violations"] > 0

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    rules_seen = {v["rule"] for v in baseline["violations"]}
    assert "inline-style" in rules_seen
    assert "undeclared-color" in rules_seen
    assert "min-font-size" in rules_seen
    assert "negative-margin" in rules_seen
    assert "forbidden-overflow-hidden" in rules_seen

    # Legacy low-contrast colours must be recorded in baseline whenever still present in the sheets,
    # and absent from the baseline once fixed to WCAG AA colours (never hidden, never left stale).
    id_src = (REPO_ROOT / ID_SHEET_REL).read_text(encoding="utf-8")
    en_src = (REPO_ROOT / EN_SHEET_REL).read_text(encoding="utf-8")
    low_contrast_details = [
        v["detail"] for v in baseline["violations"] if v["rule"] == "low-contrast-text"
    ]
    if "#1d9e55" in id_src or "#1d9e55" in en_src:
        assert any("#1d9e55" in d for d in low_contrast_details)
    else:
        assert not any("#1d9e55" in d for d in low_contrast_details)
    if "#e65100" in id_src or "#e65100" in en_src:
        assert any("#e65100" in d for d in low_contrast_details)
    else:
        assert not any("#e65100" in d for d in low_contrast_details)
    if "#888" in en_src:
        assert any("#888888" in d for d in low_contrast_details)
    else:
        assert not any("#888888" in d for d in low_contrast_details)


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


def test_finding1_full_named_colors_oklch_gradients_shadows_and_svg_stop_flood_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1a. Extended CSS named colours (lightyellow, whitesmoke)
    sheet.write_text(src.replace(".meta {", ".meta { background: lightyellow; border-color: whitesmoke; "), encoding="utf-8")
    rep_named = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_named["ok"] is False
    details = [nv["detail"] for nv in rep_named["new_violations"] if nv["rule"] == "undeclared-color"]
    assert any("#ffffe0" in d for d in details), details
    assert any("#f5f5f5" in d for d in details), details

    # 1b. Modern/unparseable colour function (oklch()) -> fails closed as unparseable-color
    sheet.write_text(src.replace(".meta {", ".meta { background-color: oklch(0.7 0.2 120); "), encoding="utf-8")
    rep_oklch = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_oklch["ok"] is False
    assert any(
        nv["rule"] == "unparseable-color" and "oklch(" in nv["detail"]
        for nv in rep_oklch["new_violations"]
    ), rep_oklch["new_violations"]

    # 1c. Undeclared / unparseable colours inside linear-gradient(...)
    sheet.write_text(
        src.replace(".meta {", ".meta { background: linear-gradient(to right, #111, #123456, oklch(0.8 0.1 90)); "),
        encoding="utf-8",
    )
    rep_grad = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_grad["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "#123456" in nv["detail"] for nv in rep_grad["new_violations"])
    assert any(nv["rule"] == "unparseable-color" and "oklch(" in nv["detail"] for nv in rep_grad["new_violations"])

    # 1d. box-shadow and text-shadow colours
    sheet.write_text(
        src.replace(".meta {", ".meta { box-shadow: 0 2px 4px lightcoral; text-shadow: 1px 1px #abcdef; "),
        encoding="utf-8",
    )
    rep_shadow = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_shadow["ok"] is False
    shadow_details = [nv["detail"] for nv in rep_shadow["new_violations"] if nv["rule"] == "undeclared-color"]
    assert any("box-shadow: #f08080" == d for d in shadow_details), shadow_details
    assert any("text-shadow: #abcdef" == d for d in shadow_details), shadow_details

    # 1e. SVG stop-color and flood-color (undeclared & unparseable)
    svg_inj = (
        '<defs><linearGradient id="g1"><stop offset="0%" stop-color="#123456"/>'
        '<stop offset="100%" stop-color="oklch(0.6 0.1 40)"/></linearGradient>'
        '<filter id="f1"><feFlood flood-color="tomato"/></filter></defs>'
    )
    sheet.write_text(src.replace('<rect x="4" y="4"', svg_inj + '<rect x="4" y="4"', 1), encoding="utf-8")
    rep_svg = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_svg["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "stop-color: #123456" == nv["detail"] for nv in rep_svg["new_violations"])
    assert any(nv["rule"] == "unparseable-color" and "stop-color: oklch(" in nv["detail"] for nv in rep_svg["new_violations"])
    assert any(nv["rule"] == "undeclared-color" and "flood-color: #ff6347" == nv["detail"] for nv in rep_svg["new_violations"])


def test_finding2_stale_or_inflated_baseline_entries_fail_until_shrunk(tmp_path):
    repo = _stage_repo_fixture(tmp_path)

    # 2a. Hand-inflating a baseline count must fail as stale
    bpath = repo / ".aevo" / "worker-sheets-lint-baseline.json"
    bdata = json.loads(bpath.read_text(encoding="utf-8"))
    bdata["violations"][0]["count"] += 1
    bpath.write_text(json.dumps(bdata, indent=2) + "\n", encoding="utf-8")
    rep_inflated = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_inflated["ok"] is False
    assert len(rep_inflated["stale_baseline_entries"]) == 1
    assert rep_inflated["stale_baseline_entries"][0]["stale_count"] == 1

    # 2b. Seed the old low-contrast colours into the temporary copies (works whether or not
    # the repo sheets have already migrated to #17864a/#c84500/#666), snapshot the temp
    # baseline, then fix those colours -> MUST FAIL as stale until the baseline shrinks.
    sheet = repo / ID_SHEET_REL
    en_sheet = repo / EN_SHEET_REL
    sheet.write_text(
        sheet.read_text(encoding="utf-8").replace("#17864a", "#1d9e55").replace("#c84500", "#e65100"),
        encoding="utf-8",
    )
    en_sheet.write_text(
        en_sheet.read_text(encoding="utf-8")
        .replace("#17864a", "#1d9e55")
        .replace("#c84500", "#e65100")
        .replace("color: #666666;", "color: #888;")
        .replace("color: #666;", "color: #888;"),
        encoding="utf-8",
    )
    rep_seeded = lint_worker_sheets.run_lint(repo_root=repo, write_baseline=True)
    assert rep_seeded["ok"] is True, rep_seeded
    seeded_total = rep_seeded["total_violations"]

    sheet.write_text(
        sheet.read_text(encoding="utf-8").replace("#1d9e55", "#17864a").replace("#e65100", "#c84500"),
        encoding="utf-8",
    )
    en_sheet.write_text(
        en_sheet.read_text(encoding="utf-8")
        .replace("#1d9e55", "#17864a")
        .replace("#e65100", "#c84500")
        .replace("color: #888;", "color: #666;"),
        encoding="utf-8",
    )
    rep_stale = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_stale["ok"] is False
    assert rep_stale["new_violations"] == []
    stale_rules = {(sv["selector"], sv["rule"]) for sv in rep_stale["stale_baseline_entries"]}
    assert (".lang", "low-contrast-text") in stale_rules
    assert ("header .sub .sep", "low-contrast-text") in stale_rules
    assert ("header .sub .sep", "undeclared-color") in stale_rules

    # Shrinking the baseline to match current remaining debt passes with 0 new and 0 stale
    rep_shrunk = lint_worker_sheets.run_lint(repo_root=repo, write_baseline=True)
    assert rep_shrunk["ok"] is True, rep_shrunk
    assert rep_shrunk["new_violations"] == []
    assert rep_shrunk["stale_baseline_entries"] == []
    assert rep_shrunk["total_violations"] < seeded_total

    # Reintroducing a fixed low-contrast colour after shrinking MUST FAIL
    sheet.write_text(
        sheet.read_text(encoding="utf-8").replace("background: #17864a;", "background: #1d9e55;", 1),
        encoding="utf-8",
    )
    rep_reintro = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_reintro["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and nv["selector"] == ".lang"
        for nv in rep_reintro["new_violations"]
    ), rep_reintro["new_violations"]


def test_finding3_font_shorthand_checked_against_font_size_and_floor(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    sheet.write_text(src.replace(".meta {", ".meta { font: bold 6px/1.2 sans-serif; "), encoding="utf-8")
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    new_rules = {nv["rule"] for nv in rep["new_violations"]}
    assert "min-font-size" in new_rules, rep["new_violations"]
    assert "undeclared-font-size" in new_rules, rep["new_violations"]


def test_finding4_css_fill_and_dom_inherited_or_indeterminate_contrast_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 4a. Unmatched `.x text { fill: #ffecb3 }` and `.y text { stroke: #ffecb3 }` fail contrast check
    sheet.write_text(
        src.replace("</style>", "  .x text { fill: #ffecb3; }\n  .y text { stroke: #ffecb3; }\n</style>"),
        encoding="utf-8",
    )
    rep_unmatched = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_unmatched["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and nv["selector"] == ".x text"
        for nv in rep_unmatched["new_violations"]
    ), rep_unmatched["new_violations"]
    assert any(
        nv["rule"] == "low-contrast-text" and nv["selector"] == ".y text"
        for nv in rep_unmatched["new_violations"]
    ), rep_unmatched["new_violations"]

    # 4b. Matched CSS rule applying low-contrast fill to an SVG <text> element fails closed
    matched_src = src.replace("</style>", "  .art text { fill: #ffecb3; }\n</style>")
    sheet.write_text(matched_src, encoding="utf-8")
    rep_matched = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_matched["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#ffecb3" in nv["detail"]
        for nv in rep_matched["new_violations"]
    ), rep_matched["new_violations"]

    # 4c. Unmatched selector with dark text (cannot verify parent background) -> indeterminate-contrast
    sheet.write_text(src.replace("</style>", "  .unknown-dark-card span { color: #111111; }\n</style>"), encoding="utf-8")
    rep_indet = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_indet["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and nv["selector"] == ".unknown-dark-card span"
        for nv in rep_indet["new_violations"]
    ), rep_indet["new_violations"]

    # 4d. DOM-inherited background check: yellow text inside .notice (background #ffd400) -> 1.0:1 -> fails!
    sheet.write_text(src.replace(".notice p {", ".notice p { color: #ffd400; "), encoding="utf-8")
    rep_inh = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_inh["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#ffd400 on #ffd400" in nv["detail"]
        for nv in rep_inh["new_violations"]
    ), rep_inh["new_violations"]


def test_finding5_external_stylesheet_link_and_import_rejected(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 5a. <link rel="stylesheet" href="extra.css">
    sheet.write_text(src.replace("<style>", '<link rel="stylesheet" href="extra.css">\n<style>'), encoding="utf-8")
    rep_link = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_link["ok"] is False
    assert any(
        nv["rule"] == "external-stylesheet" and "extra.css" in nv["detail"]
        for nv in rep_link["new_violations"]
    ), rep_link["new_violations"]

    # 5b. @import url("extra.css");
    sheet.write_text(src.replace("<style>", '<style>\n  @import url("extra.css");'), encoding="utf-8")
    rep_imp = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_imp["ok"] is False
    assert any(
        nv["rule"] == "external-stylesheet" and "@import" in nv["selector"]
        for nv in rep_imp["new_violations"]
    ), rep_imp["new_violations"]


def test_finding6_narrowing_contract_patterns_or_baseline_files_scanned_fails(tmp_path):
    repo = _stage_repo_fixture(tmp_path)

    # 6a. Narrowing frontend_path_patterns to drop packaging/macos/quick_start/*.html fails
    cpath = repo / "design-contract.json"
    cdata = json.loads(cpath.read_text(encoding="utf-8"))
    cdata["frontend_path_patterns"] = ["docs/quick_start/*.html", "*.html"]
    cpath.write_text(json.dumps(cdata, indent=2) + "\n", encoding="utf-8")
    rep_narrow = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_narrow["ok"] is False
    assert any("excludes pinned worker sheet" in e for e in rep_narrow["errors"]), rep_narrow["errors"]

    # 6b. Removing a pinned sheet from baseline files_scanned fails
    shutil.copy2(CONTRACT_PATH, cpath)
    bpath = repo / ".aevo" / "worker-sheets-lint-baseline.json"
    bdata = json.loads(bpath.read_text(encoding="utf-8"))
    bdata["files_scanned"] = [ID_SHEET_REL]
    bpath.write_text(json.dumps(bdata, indent=2) + "\n", encoding="utf-8")
    rep_bf = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_bf["ok"] is False
    assert any("files_scanned excludes required worker sheet" in e for e in rep_bf["errors"]), rep_bf["errors"]


def test_finding7_g4_config_requires_exact_lint_command_no_wrapper_or_extra_args(tmp_path):
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / ".github" / "workflows" / "aevo-verification.yml", wf_dir / "aevo-verification.yml")

    for bad_cmd in (
        "echo python scripts/lint_worker_sheets.py",
        "python scripts/lint_worker_sheets.py --files docs/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html",
        "python scripts/lint_worker_sheets.py --write-baseline",
        "python scripts/lint_worker_sheets.py --json",
    ):
        manifest = json.loads((REPO_ROOT / ".aevo-verify.json").read_text(encoding="utf-8"))
        manifest["mandatory_invariants"][1]["command"] = bad_cmd
        (tmp_path / ".aevo-verify.json").write_text(json.dumps(manifest), encoding="utf-8")
        errs = verify_paxini_gates.check_verification_config_invariant(tmp_path)
        assert any("exact G4 command" in e or "--write-baseline" in e for e in errs), (bad_cmd, errs)


def test_finding8_css_violation_reports_exact_declaration_line_not_style_tag(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    lines = sheet.read_text(encoding="utf-8").splitlines()
    style_line = next(i for i, ln in enumerate(lines, start=1) if "<style>" in ln)
    meta_line = next(i for i, ln in enumerate(lines, start=1) if ".meta {" in ln)
    assert meta_line > style_line + 10

    mutated = "\n".join(
        ln.replace(".meta {", ".meta { background: #123456; ") if ".meta {" in ln else ln
        for ln in lines
    ) + "\n"
    sheet.write_text(mutated, encoding="utf-8")
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    hit = next(nv for nv in rep["new_violations"] if nv["rule"] == "undeclared-color" and "#123456" in nv["detail"])
    assert hit["line"] == meta_line, f"Expected exact CSS line {meta_line}, got {hit['line']} (style tag was {style_line})"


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
        "/* Fake comment color: #ff00ff; background: oklch(0.7 0.2 120); overflow: hidden; margin-top: -9mm; font: 3pt sans-serif; */\n  /* Exactly one A4 page.",
    ).replace(
        "<!-- 1 · Hubungkan sarung tangan -->",
        '<!-- <link rel="stylesheet" href="x.css"><div style="color:#abcdef;margin:-5mm">commented out</div> -->\n    <!-- 1 · Hubungkan sarung tangan -->',
    )
    sheet.write_text(commented, encoding="utf-8")
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is True, report
    assert report["new_violations"] == []


def test_missing_baseline_fails_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    (repo / ".aevo" / "worker-sheets-lint-baseline.json").unlink()
    report = lint_worker_sheets.run_lint(repo_root=repo)
    assert report["ok"] is False
    assert any("Missing lint baseline file" in e for e in report["errors"])


def test_m1_css_nesting_scope_container_and_unknown_at_rules_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. CSS nesting `.n { .x { color: #abcdef } }` fails closed
    sheet.write_text(src.replace("</style>", "  .n { .x { color: #abcdef; } }\n</style>"), encoding="utf-8")
    rep_nest = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_nest["ok"] is False
    assert any(nv["rule"] == "unsupported-css-construct" for nv in rep_nest["new_violations"]), rep_nest["new_violations"]

    # 2. @container and @scope are parsed & linted (not skipped)
    sheet.write_text(
        src.replace(
            "</style>",
            "  @container (min-width: 100px) { .meta { background: #123456; } }\n"
            "  @scope (.page) { .meta { border-color: #654321; } }\n</style>",
        ),
        encoding="utf-8",
    )
    rep_at = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_at["ok"] is False
    details = [nv["detail"] for nv in rep_at["new_violations"] if nv["rule"] == "undeclared-color"]
    assert any("#123456" in d for d in details), details
    assert any("#654321" in d for d in details), details

    # 3. Unrecognised block at-rule fails closed
    sheet.write_text(
        src.replace("</style>", "  @keyframes fade { from { color: #abcdef; } }\n</style>"),
        encoding="utf-8",
    )
    rep_unk = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_unk["ok"] is False
    assert any(
        nv["rule"] == "unsupported-css-construct" and "@keyframes" in nv["detail"]
        for nv in rep_unk["new_violations"]
    ), rep_unk["new_violations"]


def test_m2_extra_color_props_html_attrs_alpha_and_opacity_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. -webkit-text-fill-color, border-block-start, border-inline-end, filter: drop-shadow(...)
    sheet.write_text(
        src.replace(
            ".meta {",
            ".meta { -webkit-text-fill-color: #ffecb3; border-block-start: 1px solid #123456; "
            "border-inline-end: 1px solid lightyellow; filter: drop-shadow(0 2px 4px #654321); ",
        ),
        encoding="utf-8",
    )
    rep_props = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_props["ok"] is False
    new_v = rep_props["new_violations"]
    assert any(nv["rule"] == "low-contrast-text" and nv["selector"] == ".meta" for nv in new_v), new_v
    assert any(nv["rule"] == "undeclared-color" and "border-block-start: #123456" == nv["detail"] for nv in new_v), new_v
    assert any(nv["rule"] == "undeclared-color" and "border-inline-end: #ffffe0" == nv["detail"] for nv in new_v), new_v
    assert any(nv["rule"] == "undeclared-color" and "filter: #654321" == nv["detail"] for nv in new_v), new_v

    # 2. HTML bgcolor= and <font color=>
    sheet.write_text(
        src.replace('<div class="meta">', '<div class="meta" bgcolor="#123456"><font color="#654321">x</font>'),
        encoding="utf-8",
    )
    rep_html = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_html["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "bgcolor: #123456" == nv["detail"] for nv in rep_html["new_violations"])
    assert any(nv["rule"] == "undeclared-color" and "color: #654321" == nv["detail"] for nv in rep_html["new_violations"])

    # 3. Partial alpha rgba(17,17,17,0.15) and #11111120 fail BOTH token and contrast checks
    sheet.write_text(src.replace(".say b.ok { color: #1d7a43; }", ".say b.ok { color: rgba(17, 17, 17, 0.15); }"), encoding="utf-8")
    rep_rgba = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_rgba["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "alpha=0.15" in nv["detail"] for nv in rep_rgba["new_violations"])
    assert any(nv["rule"] == "low-contrast-text" and nv["selector"] == ".say b.ok" for nv in rep_rgba["new_violations"])

    sheet.write_text(src.replace(".say b.ok { color: #1d7a43; }", ".say b.ok { color: #11111120; }"), encoding="utf-8")
    rep_hex8 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_hex8["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "alpha=" in nv["detail"] for nv in rep_hex8["new_violations"])
    assert any(nv["rule"] == "low-contrast-text" and nv["selector"] == ".say b.ok" for nv in rep_hex8["new_violations"])

    # 4. CSS opacity and SVG fill-opacity fail contrast check
    sheet.write_text(src.replace(".meta {", ".meta { opacity: 0.15; "), encoding="utf-8")
    rep_op = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_op["ok"] is False
    assert any(nv["rule"] == "low-contrast-text" and nv["selector"] == ".meta" for nv in rep_op["new_violations"])

    sheet.write_text(
        src.replace('fill="#1d7a43">HIJAU = SIAP', 'fill="#1d7a43" fill-opacity="0.15">HIJAU = SIAP', 1),
        encoding="utf-8",
    )
    rep_fop = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_fop["ok"] is False
    assert any(nv["rule"] == "low-contrast-text" and "HIJAU = SIAP" in nv["selector"] for nv in rep_fop["new_violations"])


def test_l1_font_shorthand_percent_vw_calc_var_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    for bad_font in (
        "font: 50% sans-serif;",
        "font: 2vw sans-serif;",
        "font: calc(6px + 1px) sans-serif;",
        "font: var(--fs) sans-serif;",
        "font: bold calc(6px + 1px)/1.2 sans-serif;",
    ):
        sheet.write_text(src.replace(".meta {", f".meta {{ {bad_font} "), encoding="utf-8")
        rep = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep["ok"] is False, bad_font
        assert any(nv["rule"] == "undeclared-font-size" for nv in rep["new_violations"]), (bad_font, rep["new_violations"])


def test_l2_cascade_specificity_important_attr_inherited_bg_and_svg_currentcolor_tspan(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. Text colour inherited into a child with a different dark background
    sheet.write_text(
        src.replace("</style>", "  .dark-child { background: #10262c; }\n</style>").replace(
            '<div class="meta">', '<div class="dark-child">inherited dark text</div>\n  <div class="meta">'
        ),
        encoding="utf-8",
    )
    rep_inh = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_inh["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#111111 on #10262c" in nv["detail"]
        for nv in rep_inh["new_violations"]
    ), rep_inh["new_violations"]

    # 2. Specificity beats source order (#dark-id before .meta still applies #10262c background)
    sheet.write_text(
        src.replace("<style>", "<style>\n  #dark-meta { background: #10262c; }").replace(
            ".meta {", ".meta { background: #fff; "
        ).replace('<div class="meta">', '<div id="dark-meta" class="meta">'),
        encoding="utf-8",
    )
    rep_spec = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_spec["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#444444 on #10262c" in nv["detail"]
        for nv in rep_spec["new_violations"]
    ), rep_spec["new_violations"]

    # 3. !important beats later source-order declaration
    sheet.write_text(
        src.replace(
            "</style>",
            "  .meta { background: #10262c !important; }\n  .meta { background: #fff; }\n</style>",
        ),
        encoding="utf-8",
    )
    rep_imp = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_imp["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#444444 on #10262c" in nv["detail"]
        for nv in rep_imp["new_violations"]
    ), rep_imp["new_violations"]

    # 4. Attribute selector background applied to contrast
    sheet.write_text(
        src.replace("</style>", '  [data-dark="1"] { background: #10262c; }\n</style>').replace(
            '<div class="meta">', '<div data-dark="1">dark attr text</div>\n  <div class="meta">'
        ),
        encoding="utf-8",
    )
    rep_attr = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_attr["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#111111 on #10262c" in nv["detail"]
        for nv in rep_attr["new_violations"]
    ), rep_attr["new_violations"]

    # 5. SVG fill="currentColor" resolves inherited CSS colour (low contrast #ffecb3 on #ffffff)
    sheet.write_text(
        src.replace("</style>", "  .cc-wrap { color: #ffecb3; background: #10262c; }\n</style>").replace(
            '<div class="meta">',
            '<div class="cc-wrap"><svg viewBox="0 0 100 30"><rect x="0" y="0" width="100" height="30" fill="#ffffff"/>'
            '<text x="10" y="20" font-size="10" fill="currentColor">hello</text></svg></div>\n  <div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_cc = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_cc["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "text('hello')" in nv["selector"] and "#ffecb3 on #ffffff" in nv["detail"]
        for nv in rep_cc["new_violations"]
    ), rep_cc["new_violations"]

    # 6. SVG <tspan> text contrast & percentage font-size checked
    sheet.write_text(
        src.replace(
            'HIJAU = SIAP</text>',
            'HIJAU = SIAP<tspan fill="#ffecb3" font-size="50%">sub</tspan></text>',
            1,
        ),
        encoding="utf-8",
    )
    rep_ts = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_ts["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "tspan('sub')" in nv["selector"]
        for nv in rep_ts["new_violations"]
    ), rep_ts["new_violations"]
    assert any(
        nv["rule"] == "undeclared-font-size" and "50%" in nv["detail"]
        for nv in rep_ts["new_violations"]
    ), rep_ts["new_violations"]


def test_l3_abbreviated_write_flags_rejected_by_cli_and_g4_guard(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    bpath = repo / ".aevo" / "worker-sheets-lint-baseline.json"
    orig_bytes = bpath.read_bytes()

    for abbr in ("--write", "--write-base", "--write-b"):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "lint_worker_sheets.py"), "--repo-root", str(repo), abbr],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, (abbr, res.returncode, res.stdout, res.stderr)
        assert bpath.read_bytes() == orig_bytes

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / ".github" / "workflows" / "aevo-verification.yml", wf_dir / "aevo-verification.yml")
    for abbr in ("--write", "--write-base"):
        manifest = json.loads((REPO_ROOT / ".aevo-verify.json").read_text(encoding="utf-8"))
        manifest["mandatory_invariants"][1]["command"] = f"python scripts/lint_worker_sheets.py {abbr}"
        (tmp_path / ".aevo-verify.json").write_text(json.dumps(manifest), encoding="utf-8")
        errs = verify_paxini_gates.check_verification_config_invariant(tmp_path)
        assert any("--write" in e for e in errs), (abbr, errs)
        assert any("exact G4 command" in e for e in errs), (abbr, errs)


def test_re_review_1_scope_direct_declarations_with_nested_rule_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    sheet.write_text(
        src.replace("</style>", "  @scope (.lang) { color: #abcdef; b { font-weight: 900; } }\n</style>"),
        encoding="utf-8",
    )
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    assert any(nv["rule"] == "undeclared-color" and "#abcdef" in nv["detail"] for nv in rep["new_violations"]), rep["new_violations"]
    assert any(nv["rule"] == "unsupported-css-construct" for nv in rep["new_violations"]), rep["new_violations"]


def test_re_review_2_escaped_css_property_names_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    sheet.write_text(
        src.replace(".meta {", r".meta { c\6f lor: #abcdef; \63 olor: #123456; "),
        encoding="utf-8",
    )
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    assert any(nv["rule"] == "unsupported-css-construct" and "escaped CSS property name" in nv["detail"] for nv in rep["new_violations"]), rep["new_violations"]
    assert any(nv["rule"] == "undeclared-color" and "#abcdef" in nv["detail"] for nv in rep["new_violations"]), rep["new_violations"]
    assert any(nv["rule"] == "undeclared-color" and "#123456" in nv["detail"] for nv in rep["new_violations"]), rep["new_violations"]


def test_re_review_3_cascade_reset_values_and_persistent_gradient_background_image(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 3a. Higher-priority `background: transparent` resets dark background, leaving #ffffff text on white
    sheet.write_text(
        src.replace("</style>", "  .chip-r { background: #10262c; color: #fff; }\n  #chip-reset { background: transparent; }\n</style>").replace(
            '<div class="meta">', '<div id="chip-reset" class="chip-r">white on white</div>\n  <div class="meta">'
        ),
        encoding="utf-8",
    )
    rep_bg_reset = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_bg_reset["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#ffffff on #ffffff" in nv["detail"]
        for nv in rep_bg_reset["new_violations"]
    ), rep_bg_reset["new_violations"]

    # 3b. Higher-priority `color: inherit` resets #fff on dark #10262c box -> inherits #111 -> fails contrast
    sheet.write_text(
        src.replace("</style>", "  .dark-r { background: #10262c; color: #fff; }\n  #dark-inh { color: inherit; }\n</style>").replace(
            '<div class="meta">', '<div id="dark-inh" class="dark-r">dark on dark</div>\n  <div class="meta">'
        ),
        encoding="utf-8",
    )
    rep_c_reset = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_c_reset["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#111111 on #10262c" in nv["detail"]
        for nv in rep_c_reset["new_violations"]
    ), rep_c_reset["new_violations"]

    # 3c. Later `background-color: #ffffff` must NOT clear indeterminate gradient `background-image`
    sheet.write_text(
        src.replace(
            "</style>",
            "  .grad-box { background-image: linear-gradient(to right, #10262c, #ffffff); background-color: #ffffff; }\n</style>",
        ).replace('<div class="meta">', '<div class="grad-box">text over gradient</div>\n  <div class="meta">'),
        encoding="utf-8",
    )
    rep_grad = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_grad["ok"] is False
    assert any(nv["rule"] == "indeterminate-contrast" for nv in rep_grad["new_violations"]), rep_grad["new_violations"]


def test_re_review_4_unparseable_selectors_pseudo_isolation_and_media_isolation(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 4a. Unparseable selectors (:is, :not, :where, :has, escaped selector) setting ONLY background or opacity fail closed
    for sel, decl in (
        (":is(.page)", "background: #10262c;"),
        (":not(.missing)", "opacity: 0.1;"),
        (":where(.meta)", "background-color: #10262c;"),
        (".page:has(.meta)", "opacity: 0.1;"),
        (r".foo\:bar", "background: #10262c;"),
    ):
        sheet.write_text(src.replace("</style>", f"  {sel} {{ {decl} }}\n</style>"), encoding="utf-8")
        rep = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep["ok"] is False, (sel, decl)
        assert any(nv["rule"] == "indeterminate-contrast" and nv["selector"] == sel for nv in rep["new_violations"]), (sel, rep["new_violations"])

    # 4b. :hover / ::before must NOT override normal state's failing dark background
    sheet.write_text(
        src.replace(
            "</style>",
            "  .meta { background: #10262c; }\n  .meta:hover { background: #ffffff; }\n  .meta::before { background: #ffffff; }\n</style>",
        ),
        encoding="utf-8",
    )
    rep_pseudo = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_pseudo["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#444444 on #10262c" in nv["detail"]
        for nv in rep_pseudo["new_violations"]
    ), rep_pseudo["new_violations"]

    # 4c. @media screen must NOT override @media print's failing dark background
    sheet.write_text(
        src.replace(
            "</style>",
            "  @media print { .meta { background: #10262c; } }\n  @media screen { .meta { background: #ffffff; } }\n</style>",
        ),
        encoding="utf-8",
    )
    rep_media = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_media["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#444444 on #10262c" in nv["detail"]
        for nv in rep_media["new_violations"]
    ), rep_media["new_violations"]


def test_re_review_5_border_image_webkit_shadow_text_emphasis_generic_scan_and_html_attrs(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    sheet.write_text(
        src.replace(
            ".meta {",
            ".meta { border-image: linear-gradient(to right, #111, #123456) 1; "
            "-webkit-box-shadow: 0 1px 2px #234567; text-emphasis: dot #345678; "
            "text-emphasis-color: #456789; --custom-c: #56789a; -moz-custom: oklch(0.7 0.2 120); ",
        ).replace(
            '<body', '<body link="#6789ab"'
        ).replace(
            '<div class="meta">',
            '<hr color="#789abc"><table bordercolor="#89abcd"><tr><td background="tile.png">x</td></tr></table><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    details = {(nv["rule"], nv["detail"]) for nv in rep["new_violations"]}
    for expected in (
        ("undeclared-color", "border-image: #123456"),
        ("undeclared-color", "-webkit-box-shadow: #234567"),
        ("undeclared-color", "text-emphasis: #345678"),
        ("undeclared-color", "text-emphasis-color: #456789"),
        ("undeclared-color", "--custom-c: #56789a"),
        ("unparseable-color", "-moz-custom: oklch(0.7 0.2 120)"),
        ("undeclared-color", "link: #6789ab"),
        ("undeclared-color", "color: #789abc"),
        ("undeclared-color", "bordercolor: #89abcd"),
        ("unparseable-color", "background: tile.png"),
    ):
        assert expected in details, (expected, details)


def test_re_review_6_color_changing_filters_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # filter: opacity(0.15) composites into low-contrast-text
    sheet.write_text(src.replace(".meta {", ".meta { filter: opacity(0.15); "), encoding="utf-8")
    rep_op = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_op["ok"] is False
    assert any(nv["rule"] == "low-contrast-text" and nv["selector"] == ".meta" for nv in rep_op["new_violations"]), rep_op["new_violations"]

    # brightness(), contrast(), invert() fail closed as indeterminate-contrast
    for fn in ("brightness(0.1)", "contrast(0.1)", "invert(1)"):
        sheet.write_text(src.replace(".meta {", f".meta {{ filter: {fn}; "), encoding="utf-8")
        rep = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep["ok"] is False, fn
        assert any(nv["rule"] == "indeterminate-contrast" and fn in nv["detail"] for nv in rep["new_violations"]), (fn, rep["new_violations"])


def test_re_review_8_em_parent_scaling_zoom_transform_viewbox_and_svg_path_polygon_backdrops(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 8a. `em` computed against parent (.box is 9.6pt = 12.8px -> 0.5em = 6.40px, NOT 8.00px)
    sheet.write_text(
        src.replace("</style>", "  .box .tiny-em { font-size: 0.5em; }\n</style>").replace(
            "<h3>Warna di layar</h3>", '<h3>Warna di layar</h3><span class="tiny-em">tiny</span>'
        ),
        encoding="utf-8",
    )
    rep_em = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_em["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "6.40px" in nv["detail"]
        for nv in rep_em["new_violations"]
    ), rep_em["new_violations"]

    # 8b. zoom and transform: scale(...) shrinking text below 8pt
    for prop_decl in ("zoom: 0.4;", "transform: scale(0.4);"):
        sheet.write_text(src.replace(".say {", f".say {{ {prop_decl} "), encoding="utf-8")
        rep_sc = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_sc["ok"] is False, prop_decl
        assert any(nv["rule"] == "min-font-size" and nv["selector"] == ".say" for nv in rep_sc["new_violations"]), (prop_decl, rep_sc["new_violations"])

    # 8c. SVG viewBox scaling shrinks font-size below readability floor
    sheet.write_text(
        src.replace(
            '<svg viewBox="0 0 326 68" aria-hidden="true">',
            '<svg viewBox="0 0 1200 600" aria-hidden="true">',
            1,
        ),
        encoding="utf-8",
    )
    rep_vb = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_vb["ok"] is False
    assert any(nv["rule"] == "min-font-size" and "scaled to" in nv["detail"] for nv in rep_vb["new_violations"]), rep_vb["new_violations"]

    # 8d. Filled SVG <path> and <polygon> backdrops evaluated for dark text contrast
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 100 40"><path d="M0 0 L100 0 L100 40 L0 40 Z" fill="#10262c"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">onpath</text></svg>'
            '<svg viewBox="0 0 100 40"><polygon points="0,0 100,0 100,40 0,40" fill="#10262c"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">onpoly</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_poly = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_poly["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "text('onpath')" in nv["selector"] and "#111111 on #10262c" in nv["detail"]
        for nv in rep_poly["new_violations"]
    ), rep_poly["new_violations"]
    assert any(
        nv["rule"] == "low-contrast-text" and "text('onpoly')" in nv["selector"] and "#111111 on #10262c" in nv["detail"]
        for nv in rep_poly["new_violations"]
    ), rep_poly["new_violations"]


def test_re_review2_1_per_element_counting_catches_duplicated_lang_and_meta(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    orig_src = sheet.read_text(encoding="utf-8")

    # Seed low-contrast #1d9e55 on `.lang` in the temporary copy so this test exercises
    # per-element contrast counting both before and after PR #25's contrast fix.
    bad_lang_src = orig_src.replace("background: #17864a;", "background: #1d9e55;", 1)
    sheet.write_text(bad_lang_src, encoding="utf-8")
    rep_base = lint_worker_sheets.run_lint(repo_root=repo, write_baseline=True)
    assert rep_base["ok"] is True, rep_base

    # Duplicating <div class="lang">Bahasa Indonesia</div> increases low-contrast-text count 1 -> 2 -> MUST FAIL
    needle = '<div class="lang">Bahasa Indonesia</div>'
    assert needle in bad_lang_src
    sheet.write_text(bad_lang_src.replace(needle, needle + "\n    " + needle, 1), encoding="utf-8")
    rep_lang = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_lang["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text"
        and nv["selector"] == ".lang"
        and nv["current_count"] == 2
        and nv["baseline_count"] == 1
        for nv in rep_lang["new_violations"]
    ), rep_lang["new_violations"]

    # Restore original sheet + baseline, then duplicating <div class="meta"> increases min-font-size 1 -> 2 -> MUST FAIL
    shutil.copy2(BASELINE_PATH, repo / ".aevo" / "worker-sheets-lint-baseline.json")
    sheet.write_text(orig_src.replace('<div class="meta">', '<div class="meta">extra</div>\n  <div class="meta">', 1), encoding="utf-8")
    rep_meta = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_meta["ok"] is False
    assert any(
        nv["rule"] == "min-font-size"
        and nv["selector"] == ".meta"
        and nv["current_count"] == 2
        and nv["baseline_count"] == 1
        for nv in rep_meta["new_violations"]
    ), rep_meta["new_violations"]


def test_re_review2_2_revert_layer_resets_color_and_background_and_fails(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # .num { color: revert-layer } resets #fff to inherited #111 on #111 background -> FAILS
    sheet.write_text(src.replace("</style>", "  .num { color: revert-layer; }\n</style>"), encoding="utf-8")
    rep_num = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_num["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#111111 on #111111" in nv["detail"]
        for nv in rep_num["new_violations"]
    ), rep_num["new_violations"]

    # .lang { background-color: revert-layer } resets #1d9e55 to inherited #fff -> #ffffff on #ffffff -> FAILS
    sheet.write_text(src.replace("</style>", "  .lang { background-color: revert-layer; }\n</style>"), encoding="utf-8")
    rep_lang = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_lang["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "#ffffff on #ffffff" in nv["detail"]
        for nv in rep_lang["new_violations"]
    ), rep_lang["new_violations"]


def test_re_review2_3_mix_blend_mode_non_normal_fails_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    sheet.write_text(src.replace("</style>", "  .notice p { mix-blend-mode: difference; }\n</style>"), encoding="utf-8")
    rep = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "mix-blend-mode: difference" in nv["detail"]
        for nv in rep["new_violations"]
    ), rep["new_violations"]


def test_re_review2_4_scale_font_size_adjust_and_perspective_translatez_fail(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    for rule_css, expected_sub in (
        (".notice { scale: 0.5; }", "scale: 0.5"),
        (".notice { font-size-adjust: 0.2; }", "font-size-adjust: 0.2"),
        (".notice { transform: perspective(200px) translateZ(-100px); }", "perspective("),
    ):
        sheet.write_text(src.replace("</style>", f"  {rule_css}\n</style>"), encoding="utf-8")
        rep = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep["ok"] is False, rule_css
        assert any(
            nv["rule"] == "min-font-size" and expected_sub in nv["detail"]
            for nv in rep["new_violations"]
        ), (rule_css, rep["new_violations"])


def test_re_review2_5_svg_filter_and_mask_attributes_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # filter="url(#x)" on <svg>
    sheet.write_text(src.replace('<svg viewBox="0 0 100 100"', '<svg filter="url(#x)" viewBox="0 0 100 100"', 1), encoding="utf-8")
    rep_f = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_f["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "filter: url(#x)" in nv["detail"]
        for nv in rep_f["new_violations"]
    ), rep_f["new_violations"]

    # mask="url(#m)" on <g>
    sheet.write_text(src.replace('<g fill="#f24e48">', '<g mask="url(#m)" fill="#f24e48">', 1), encoding="utf-8")
    rep_m = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_m["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "mask: url(#m)" in nv["detail"]
        for nv in rep_m["new_violations"]
    ), rep_m["new_violations"]


def test_re_review2_6_unmodelled_svg_backdrops_polyline_line_stroke_path_image_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    cases = [
        (
            '<svg viewBox="0 0 100 40"><polyline points="0,0 100,0 100,40 0,40" fill="#10262c"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">onpolyline</text></svg>',
            "onpolyline",
            "polyline",
        ),
        (
            '<svg viewBox="0 0 100 40"><line x1="0" y1="22" x2="100" y2="22" stroke="#10262c" stroke-width="20"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">online</text></svg>',
            "online",
            "stroked shape",
        ),
        (
            '<svg viewBox="0 0 100 40"><path d="M0 22 L100 22" fill="none" stroke="#10262c" stroke-width="20"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">onstrokepath</text></svg>',
            "onstrokepath",
            "stroked shape",
        ),
        (
            '<svg viewBox="0 0 100 40"><image href="photo.png" x="0" y="0" width="100" height="40"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">onimage</text></svg>',
            "onimage",
            "<image>",
        ),
    ]
    for svg_html, label, detail_sub in cases:
        sheet.write_text(src.replace('<div class="meta">', svg_html + '\n  <div class="meta">'), encoding="utf-8")
        rep = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep["ok"] is False, label
        assert any(
            nv["rule"] == "indeterminate-contrast"
            and label in nv["selector"]
            and detail_sub in nv["detail"]
            for nv in rep["new_violations"]
        ), (label, rep["new_violations"])


def test_re_review3_four_reproduced_probes_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. `.art { background-image: linear-gradient(#111,#111) }` fails closed on SVG text over container
    sheet.write_text(
        src.replace("</style>", "  .art { background-image: linear-gradient(#111, #111); }\n</style>"),
        encoding="utf-8",
    )
    rep1 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep1["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "indeterminate container background" in nv["detail"]
        for nv in rep1["new_violations"]
    ), rep1["new_violations"]

    # 2. `.art { mask: url(#m) }`, `mask-image`, and `-webkit-mask` fail closed
    for prop in ("mask: url(#m);", "mask-image: linear-gradient(#111, #fff);", "-webkit-mask: url(#m);"):
        sheet.write_text(src.replace("</style>", f"  .art {{ {prop} }}\n</style>"), encoding="utf-8")
        rep2 = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep2["ok"] is False, prop
        assert any(nv["rule"] == "indeterminate-contrast" for nv in rep2["new_violations"]), (prop, rep2["new_violations"])

    # 3. `.notice { -webkit-transform: scale(0.3) }` fails closed
    sheet.write_text(
        src.replace("</style>", "  .notice { -webkit-transform: scale(0.3); }\n</style>"),
        encoding="utf-8",
    )
    rep3 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep3["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "-webkit-transform" in nv["detail"]
        for nv in rep3["new_violations"]
    ), rep3["new_violations"]

    # 4. `.notice p { box-shadow: inset 0 0 0 50mm #111 }` fails closed
    sheet.write_text(
        src.replace("</style>", "  .notice p { box-shadow: inset 0 0 0 50mm #111; }\n</style>"),
        encoding="utf-8",
    )
    rep4 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep4["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "inset shadow" in nv["detail"]
        for nv in rep4["new_violations"]
    ), rep4["new_violations"]


def test_re_review3_svg_open_path_stroked_shapes_dx_dy_use_symbol_and_exact_circle(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. Filled <path> without Z still treated as filled backdrop
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 100 40"><path d="M0 0 L100 0 L100 40 L0 40" fill="#10262c"/>'
            '<text x="20" y="25" font-size="10" fill="#111111">openpath</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_op = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_op["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "openpath" in nv["selector"] and "#111111 on #10262c" in nv["detail"]
        for nv in rep_op["new_violations"]
    ), rep_op["new_violations"]

    # 2. Thick stroke on stroke-only rect / circle / polygon fails closed
    for svg_frag, label in (
        (
            '<svg viewBox="0 0 100 40"><rect x="10" y="10" width="80" height="20" fill="none" stroke="#10262c" stroke-width="16"/>'
            '<text x="20" y="14" font-size="10" fill="#111111">strokerect</text></svg>',
            "strokerect",
        ),
        (
            '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="30" fill="none" stroke="#10262c" stroke-width="16"/>'
            '<text x="50" y="24" font-size="10" fill="#111111">strokecirc</text></svg>',
            "strokecirc",
        ),
        (
            '<svg viewBox="0 0 100 40"><polygon points="10,10 90,10 90,30 10,30" fill="none" stroke="#10262c" stroke-width="16"/>'
            '<text x="20" y="14" font-size="10" fill="#111111">strokepoly</text></svg>',
            "strokepoly",
        ),
    ):
        sheet.write_text(src.replace('<div class="meta">', svg_frag + '<div class="meta">'), encoding="utf-8")
        rep_st = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_st["ok"] is False, label
        assert any(
            nv["rule"] == "indeterminate-contrast" and label in nv["selector"]
            for nv in rep_st["new_violations"]
        ), (label, rep_st["new_violations"])

    # 3. <text> dy offset moves text onto dark rect (x=20, y=5, dy=20 -> y=25 inside dark rect y=15..40)
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 100 40"><rect x="0" y="15" width="100" height="25" fill="#10262c"/>'
            '<text x="20" y="5" dy="20" font-size="10" fill="#111111">shifted</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_dy = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_dy["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "shifted" in nv["selector"] and "#111111 on #10262c" in nv["detail"]
        for nv in rep_dy["new_violations"]
    ), rep_dy["new_violations"]

    # 4. <use> and <symbol> fail closed
    sheet.write_text(
        src.replace('<div class="meta">', '<svg viewBox="0 0 40 40"><symbol id="s"></symbol><use href="#s"/></svg><div class="meta">'),
        encoding="utf-8",
    )
    rep_use = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_use["ok"] is False
    assert any(nv["rule"] == "indeterminate-contrast" and "use" in nv["selector"] for nv in rep_use["new_violations"])
    assert any(nv["rule"] == "indeterminate-contrast" and "symbol" in nv["selector"] for nv in rep_use["new_violations"])

    # 5. Exact circle geometry: white text at bounding-box corner (outside circle radius!) sits on #ffffff -> FAILS!
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="#10262c"/>'
            '<text x="12" y="18" font-size="10" fill="#ffffff">corner</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_c = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_c["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "corner" in nv["selector"] and "#ffffff on #ffffff" in nv["detail"]
        for nv in rep_c["new_violations"]
    ), rep_c["new_violations"]


def test_allowlist_finding1_and_2_filled_arcs_and_curved_paths_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # Finding 1a: Filled absolute arc path with dark text on top fails closed
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 120"><path d="M0 60A120 60 0 0 1 240 60" fill="#111"/>'
            '<text x="120" y="30" font-size="12" fill="#111">darkonarc</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_arc_abs = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_arc_abs["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "darkonarc" in nv["selector"] and "curved/arc" in nv["detail"]
        for nv in rep_arc_abs["new_violations"]
    ), rep_arc_abs["new_violations"]

    # Finding 1b: Filled relative arc path with dark text on top fails closed
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 120"><path d="M0 60a120 60 0 0 1 240 0" fill="#111"/>'
            '<text x="120" y="30" font-size="12" fill="#111">darkonrelarc</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_arc_rel = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_arc_rel["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "darkonrelarc" in nv["selector"] and "curved/arc" in nv["detail"]
        for nv in rep_arc_rel["new_violations"]
    ), rep_arc_rel["new_violations"]

    # Finding 2: Cubic bezier curve NOT modelled by its control points — white text at (120, 15)
    # where background is really white MUST FAIL CLOSED instead of passing as white-on-dark.
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 120"><path d="M0 100C0 0 240 0 240 100Z" fill="#111"/>'
            '<text x="120" y="15" font-size="12" fill="#ffffff">whiteovercurve</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_curve = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_curve["ok"] is False
    assert any(
        nv["rule"] == "indeterminate-contrast" and "whiteovercurve" in nv["selector"] and "curved/arc" in nv["detail"]
        for nv in rep_curve["new_violations"]
    ), rep_curve["new_violations"]


def test_allowlist_finding3_svg_transform_order_and_unsupported_transforms_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 3a. Exact transform order: `scale(0.5) translate(100 40)` moves (0,20) to (50,30), INSIDE dark rect [0..80, 0..60]
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 120"><rect x="0" y="0" width="80" height="60" fill="#10262c"/>'
            '<g transform="scale(0.5) translate(100 40)">'
            '<text x="0" y="20" font-size="20" fill="#111">orderedtx</text></g></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_order = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_order["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "orderedtx" in nv["selector"] and "#111111 on #10262c" in nv["detail"]
        for nv in rep_order["new_violations"]
    ), rep_order["new_violations"]

    # 3b. rotate() affecting text fails closed; matrix() and skewX()/skewY() fail closed anywhere
    for bad_tr in (
        'rotate(45 50 50)',
        'matrix(0.2 0 0 0.2 0 0)',
        'skewX(30)',
        'skewY(30)',
        'scale(-1 1)',
    ):
        sheet.write_text(
            src.replace(
                '<div class="meta">',
                f'<svg viewBox="0 0 240 120"><g transform="{bad_tr}">'
                '<text x="40" y="40" font-size="12" fill="#111">trprobe</text></g></svg><div class="meta">',
            ),
            encoding="utf-8",
        )
        rep_tr = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_tr["ok"] is False, bad_tr
        assert any(
            nv["rule"] == "unsupported-svg-construct"
            for nv in rep_tr["new_violations"]
        ), (bad_tr, rep_tr["new_violations"])


def test_allowlist_finding4_css_overlays_and_svg_textlength_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 4a. outline + negative outline-offset overlay on .notice p
    sheet.write_text(
        src.replace("</style>", "  .notice p { outline: 30mm solid #ffd400; outline-offset: -30mm; }\n</style>"),
        encoding="utf-8",
    )
    rep_outline = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_outline["ok"] is False
    assert any(
        nv["rule"] == "unsupported-css-construct" and "outline" in nv["detail"]
        for nv in rep_outline["new_violations"]
    ), rep_outline["new_violations"]

    # 4b. -webkit-text-stroke overlay on .notice p
    sheet.write_text(
        src.replace("</style>", "  .notice p { -webkit-text-stroke: 3px #ffd400; }\n</style>"),
        encoding="utf-8",
    )
    rep_stroke = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_stroke["ok"] is False
    assert any(
        nv["rule"] == "unsupported-css-construct" and "-webkit-text-stroke" in nv["detail"]
        for nv in rep_stroke["new_violations"]
    ), rep_stroke["new_violations"]

    # 4c. General allowlist rejects unmodelled CSS overlays (clip-path, position/z-index) and unmodelled HTML (<canvas>)
    for bad_css in ("clip-path: inset(50%);", "position: absolute; z-index: 99;"):
        sheet.write_text(src.replace("</style>", f"  .notice p {{ {bad_css} }}\n</style>"), encoding="utf-8")
        rep_gen = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_gen["ok"] is False, bad_css
        assert any(nv["rule"] == "unsupported-css-construct" for nv in rep_gen["new_violations"]), (bad_css, rep_gen["new_violations"])

    # 4d. SVG textLength + lengthAdjust="spacingAndGlyphs" fails closed via SVG attribute allowlist
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 60"><text x="10" y="30" font-size="12" fill="#111" '
            'textLength="20" lengthAdjust="spacingAndGlyphs">squished</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_tl = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_tl["ok"] is False
    assert any(
        nv["rule"] == "unsupported-svg-construct" and "textlength" in nv["detail"]
        for nv in rep_tl["new_violations"]
    ), rep_tl["new_violations"]
    assert any(
        nv["rule"] == "unsupported-svg-construct" and "lengthadjust" in nv["detail"]
        for nv in rep_tl["new_violations"]
    ), rep_tl["new_violations"]

    # 4e. SVG <text> with stroke overlay fails closed
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 60"><text x="10" y="30" font-size="12" fill="#111" stroke="#ffd400" stroke-width="3">strokedtxt</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_svg_st = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_svg_st["ok"] is False
    assert any(
        nv["rule"] == "unsupported-svg-construct" and "stroke overlay" in nv["detail"]
        for nv in rep_svg_st["new_violations"]
    ), rep_svg_st["new_violations"]


def test_allowlist_rereview_nested_svg_multivalue_dx_dy_display_rounded_rect_and_ua_fonts(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. Nested <svg> inside <svg> fails closed
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 120"><svg width="40" height="20" viewBox="0 0 240 120">'
            '<text x="10" y="30" font-size="12" fill="#111">nestedsvg</text></svg></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_nested = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_nested["ok"] is False
    assert any(
        nv["rule"] == "unsupported-svg-construct" and "nested <svg>" in nv["detail"]
        for nv in rep_nested["new_violations"]
    ), rep_nested["new_violations"]

    # 2. Multi-value dx and dy on <text> fail closed
    for attr_frag in ('dx="0 10"', 'dy="0 20"', 'dy="0,20"'):
        sheet.write_text(
            src.replace(
                '<div class="meta">',
                f'<svg viewBox="0 0 240 60"><text x="10" y="30" {attr_frag} font-size="12" fill="#111">multid</text></svg><div class="meta">',
            ),
            encoding="utf-8",
        )
        rep_md = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_md["ok"] is False, attr_frag
        assert any(
            nv["rule"] == "unsupported-svg-construct" and "multi-value SVG" in nv["detail"]
            for nv in rep_md["new_violations"]
        ), (attr_frag, rep_md["new_violations"])

    # 3. Unsupported display values (`display: contents`, `display: none`, `display: table`) fail closed
    for bad_disp in ("contents", "none", "table"):
        sheet.write_text(
            src.replace("</style>", f"  .notice {{ display: {bad_disp}; }}\n</style>"),
            encoding="utf-8",
        )
        rep_disp = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_disp["ok"] is False, bad_disp
        assert any(
            nv["rule"] == "unsupported-css-construct" and "display" in nv["detail"]
            for nv in rep_disp["new_violations"]
        ), (bad_disp, rep_disp["new_violations"])

    # 4. Exact rounded-rect corner cut-out: white text at (5, 10) inside bbox [0..100, 0..100]
    #    but OUTSIDE the rx=45 corner arc sits on #ffffff -> FAILS contrast!
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100" rx="45" fill="#10262c"/>'
            '<text x="5" y="10" font-size="10" fill="#ffffff">rrcorner</text></svg><div class="meta">',
        ),
        encoding="utf-8",
    )
    rep_rr = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_rr["ok"] is False
    assert any(
        nv["rule"] == "low-contrast-text" and "rrcorner" in nv["selector"] and "#ffffff on #ffffff" in nv["detail"]
        for nv in rep_rr["new_violations"]
    ), rep_rr["new_violations"]

    # 5. Default UA font sizes of <small>, <h5>, <h6> without explicit font-size fail closed
    for frag, sel_expected, expect_min_floor in (
        ("<small>tiny default</small>", "small", False),           # .box 9.6pt -> 8.0pt, browser-dependent -> undeclared-font-size
        ("<small><small>very tiny</small></small>", "small", True), # nested <small> -> 6.67pt < 8pt -> min-font-size + undeclared-font-size
        ("<h5>tiny heading</h5>", "h5", True),                     # .box 9.6pt * 0.83 = 7.97pt < 8pt
        ("<h6>tiny heading</h6>", "h6", True),                     # .box 9.6pt * 0.67 = 6.43pt < 8pt
        ("<h5><span>wrapped</span></h5>", "h5", True),             # descendant span inherits UA-scaled <h5>
    ):
        sheet.write_text(
            src.replace("<h3>Warna di layar</h3>", f"<h3>Warna di layar</h3>{frag}", 1),
            encoding="utf-8",
        )
        rep_ua = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_ua["ok"] is False, frag
        rules_hit = {nv["rule"] for nv in rep_ua["new_violations"] if nv["selector"] == sel_expected}
        assert "undeclared-font-size" in rules_hit, (frag, rep_ua["new_violations"])
        if expect_min_floor:
            assert "min-font-size" in rules_hit, (frag, rep_ua["new_violations"])


def test_allowlist_rereview2_svg_text_no_font_size_and_negative_rect_radii_fail_closed(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1a. SVG <text> with no font-size inside .meta (7.2pt = 9.6px < 8pt) inherits HTML size -> FAILS min-font-size
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><svg viewBox="0 0 240 60"><text x="10" y="30" fill="#111">nosizemeta</text></svg>',
            1,
        ),
        encoding="utf-8",
    )
    rep_meta_svg = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_meta_svg["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "nosizemeta" in nv["selector"]
        for nv in rep_meta_svg["new_violations"]
    ), rep_meta_svg["new_violations"]

    # 1b. SVG <text> with no font-size inside unstyled <small> inherits UA default -> FAILS closed
    sheet.write_text(
        src.replace(
            "<h3>Warna di layar</h3>",
            '<h3>Warna di layar</h3><small><svg viewBox="0 0 240 60"><text x="10" y="30" fill="#111">nosizesmall</text></svg></small>',
            1,
        ),
        encoding="utf-8",
    )
    rep_small_svg = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_small_svg["ok"] is False
    assert any(
        nv["rule"] == "undeclared-font-size" and "nosizesmall" in nv["selector"] and "<small>" in nv["detail"]
        for nv in rep_small_svg["new_violations"]
    ), rep_small_svg["new_violations"]

    # 1c. SVG <text> with no font-size and no ancestor HTML font-size (indeterminate) -> FAILS closed
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 60"><text x="10" y="30" fill="#111">nosizebody</text></svg><div class="meta">',
            1,
        ),
        encoding="utf-8",
    )
    rep_indet_svg = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_indet_svg["ok"] is False
    assert any(
        nv["rule"] == "undeclared-font-size" and "nosizebody" in nv["selector"] and "no resolvable" in nv["detail"]
        for nv in rep_indet_svg["new_violations"]
    ), rep_indet_svg["new_violations"]

    # 2. Negative rx with valid ry (and negative ry with valid rx) on <rect> MUST FAIL CLOSED
    for rect_frag in (
        '<rect x="0" y="0" width="100" height="100" rx="-5" ry="45" fill="#10262c"/>',
        '<rect x="0" y="0" width="100" height="100" rx="45" ry="-5" fill="#10262c"/>',
    ):
        sheet.write_text(
            src.replace(
                '<div class="meta">',
                f'<svg viewBox="0 0 100 100">{rect_frag}<text x="5" y="10" font-size="10" fill="#ffffff">negr</text></svg><div class="meta">',
                1,
            ),
            encoding="utf-8",
        )
        rep_neg = lint_worker_sheets.run_lint(repo_root=repo)
        assert rep_neg["ok"] is False, rect_frag
        assert any(
            nv["rule"] == "unsupported-svg-construct" and "negative" in nv["detail"]
            for nv in rep_neg["new_violations"]
        ), (rect_frag, rep_neg["new_violations"])


def test_svg_relative_font_size_html_floor_ua_default_percentages_and_inherited_g(tmp_path):
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")

    # 1. <div class="meta"><small><svg><text font-size="1em"> must trigger BOTH <small> UA default AND 10.67px floor
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><small><svg viewBox="0 0 240 60"><text x="10" y="30" font-size="1em" fill="#111">metasmall1em</text></svg></small>',
            1,
        ),
        encoding="utf-8",
    )
    rep_ms = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_ms["ok"] is False
    assert any(
        nv["rule"] == "undeclared-font-size" and "metasmall1em" in nv["selector"] and "<small>" in nv["detail"]
        for nv in rep_ms["new_violations"]
    ), rep_ms["new_violations"]
    assert any(
        nv["rule"] == "min-font-size" and "metasmall1em" in nv["selector"] and "10.67px" in nv["detail"]
        for nv in rep_ms["new_violations"]
    ), rep_ms["new_violations"]

    # 2. .meta (7.2pt = 9.60px) + font-size="1em" must fail against 10.67px (not 8-unit SVG floor)
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><svg viewBox="0 0 240 60"><text x="10" y="30" font-size="1em" fill="#111">meta1em</text></svg>',
            1,
        ),
        encoding="utf-8",
    )
    rep_m1 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_m1["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "meta1em" in nv["selector"] and "9.60px" in nv["detail"] and "10.67px" in nv["detail"]
        for nv in rep_m1["new_violations"]
    ), rep_m1["new_violations"]

    # 3. Relative rem (0.6rem = 9.60px < 10.67px) must fail against 10.67px floor
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 60"><text x="10" y="30" font-size="0.6rem" fill="#111">rem06</text></svg><div class="meta">',
            1,
        ),
        encoding="utf-8",
    )
    rep_rem = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_rem["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "rem06" in nv["selector"] and "9.60px" in nv["detail"] and "10.67px" in nv["detail"]
        for nv in rep_rem["new_violations"]
    ), rep_rem["new_violations"]

    # 4. Percentages: .meta + 100% and .meta <small> + 100% must fail closed AND check 10.67px floor
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><svg viewBox="0 0 240 60"><text x="10" y="30" font-size="100%" fill="#111">metapct</text></svg>',
            1,
        ),
        encoding="utf-8",
    )
    rep_pct = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_pct["ok"] is False
    assert any(
        nv["rule"] == "undeclared-font-size" and "100%" in nv["detail"]
        for nv in rep_pct["new_violations"]
    ), rep_pct["new_violations"]
    assert any(
        nv["rule"] == "min-font-size" and "metapct" in nv["selector"] and "10.67px" in nv["detail"]
        for nv in rep_pct["new_violations"]
    ), rep_pct["new_violations"]

    # 5. Inherited <g> cases: <g font-size="1em"><text>, <small><svg><g font-size="1em"><text>,
    #    <small><svg><g font-size="1em"><text font-size="1.2em">, and <g font-size="12"><text font-size="0.8em">
    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><svg viewBox="0 0 240 60"><g font-size="1em"><text x="10" y="30" fill="#111">gmeta1em</text></g></svg>',
            1,
        ),
        encoding="utf-8",
    )
    rep_g1 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_g1["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "gmeta1em" in nv["selector"] and "10.67px" in nv["detail"]
        for nv in rep_g1["new_violations"]
    ), rep_g1["new_violations"]

    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<div class="meta"><small><svg viewBox="0 0 240 60"><g font-size="1em">'
            '<text x="10" y="30" fill="#111">gsmallplain</text>'
            '<text x="10" y="50" font-size="1.2em" fill="#111">gsmall12em</text>'
            '</g></svg></small>',
            1,
        ),
        encoding="utf-8",
    )
    rep_g2 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_g2["ok"] is False
    for label in ("gsmallplain", "gsmall12em"):
        assert any(
            nv["rule"] == "undeclared-font-size" and label in nv["selector"] and "<small>" in nv["detail"]
            for nv in rep_g2["new_violations"]
        ), (label, rep_g2["new_violations"])
        assert any(
            nv["rule"] == "min-font-size" and label in nv["selector"] and "10.67px" in nv["detail"]
            for nv in rep_g2["new_violations"]
        ), (label, rep_g2["new_violations"])

    sheet.write_text(
        src.replace(
            '<div class="meta">',
            '<svg viewBox="0 0 240 60"><g font-size="12"><text x="10" y="30" font-size="0.8em" fill="#111">g12em08</text></g></svg><div class="meta">',
            1,
        ),
        encoding="utf-8",
    )
    rep_g3 = lint_worker_sheets.run_lint(repo_root=repo)
    assert rep_g3["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "g12em08" in nv["selector"] and "9.60px" in nv["detail"] and "10.67px" in nv["detail"]
        for nv in rep_g3["new_violations"]
    ), rep_g3["new_violations"]


def test_rendered_svg_font_size_check_catches_flex_shrunk_label(tmp_path):
    if lint_worker_sheets._find_chrome_binary() is None:
        pytest.skip("Chrome not available")
    repo = _stage_repo_fixture(tmp_path)
    sheet = repo / ID_SHEET_REL
    src = sheet.read_text(encoding="utf-8")
    # Inject a tiny flex-shrunk SVG label inside .art where static max-height would not catch it
    sheet.write_text(
        src.replace(
            '</svg>\n      </div>\n      <div class="say">Colokkan',
            '<text x="12" y="18" font-size="9" fill="#111">tinyflexlabel</text></svg>\n      </div>\n      <div class="say">Colokkan',
            1,
        ),
        encoding="utf-8",
    )
    rep = lint_worker_sheets.run_lint(repo_root=repo, check_rendered_svg=True)
    assert rep["ok"] is False
    assert any(
        nv["rule"] == "min-font-size" and "tinyflexlabel" in nv["selector"] and "rendered svg font-size" in nv["detail"]
        for nv in rep["new_violations"]
    ), rep["new_violations"]








