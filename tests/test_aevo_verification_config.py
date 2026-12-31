"""Unit tests for Aevo verification infrastructure and anti-bypass invariants."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts import verify_paxini_gates

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_canonical_symlinks_exist_and_point_correctly():
    claude_md = REPO_ROOT / "CLAUDE.md"
    claude_skills = REPO_ROOT / ".claude" / "skills"

    # On POSIX (and on Windows when core.symlinks=true), verify OS symlinks directly.
    if sys.platform != "win32" or claude_md.is_symlink():
        assert claude_md.is_symlink(), "CLAUDE.md must be a symlink to AGENTS.md"
        assert os.readlink(claude_md).replace("\\", "/") == "AGENTS.md"
        assert claude_md.exists()
    else:
        assert claude_md.read_text(encoding="utf-8").strip() == "AGENTS.md"

    if sys.platform != "win32" or claude_skills.is_symlink():
        assert claude_skills.is_symlink(), ".claude/skills must be a symlink to ../.agents/skills"
        assert os.readlink(claude_skills).replace("\\", "/") == "../.agents/skills"
        assert claude_skills.is_dir()
    else:
        assert claude_skills.read_text(encoding="utf-8").strip() == "../.agents/skills"

    # Always verify git tracks both entries as mode 120000 symlinks once staged/committed.
    ls = subprocess.run(
        ["git", "ls-files", "-s", "CLAUDE.md", ".claude/skills"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if ls.returncode == 0 and ls.stdout.strip():
        lines = [ln for ln in ls.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2, f"Expected 2 tracked symlinks, got: {lines}"
        assert all(ln.startswith("120000 ") for ln in lines), f"Non-symlink git mode: {lines}"


def test_aevo_gate_helpers_pass_on_repo():
    assert verify_paxini_gates.check_g0(REPO_ROOT) == []
    assert verify_paxini_gates.check_g1(REPO_ROOT) == []
    assert verify_paxini_gates.check_verification_config_invariant(REPO_ROOT) == []
    assert verify_paxini_gates.check_g4(REPO_ROOT) == []


def test_g3_checksums_validates_and_catches_tampering(tmp_path):
    installer = tmp_path / "Paxini-Grip-Setup-0.1.0-abc1234-win64.exe"
    build_info = tmp_path / "BUILD_INFO.json"
    installer.write_bytes(b"installer-binary-payload")
    build_info.write_text('{"version": "0.1.0"}\n', encoding="utf-8")

    h_inst = hashlib.sha256(installer.read_bytes()).hexdigest()
    h_info = hashlib.sha256(build_info.read_bytes()).hexdigest()
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text(f"{h_inst}  {installer.name}\n{h_info}  {build_info.name}\n", encoding="utf-8")

    assert verify_paxini_gates.check_g3_checksums(tmp_path) == []

    # Tamper installer bytes -> must fail closed
    installer.write_bytes(b"tampered-installer-payload")
    errs = verify_paxini_gates.check_g3_checksums(tmp_path)
    assert any("digest mismatch" in e for e in errs), errs


def test_verification_config_invariant_catches_bypasses(tmp_path):
    manifest = json.loads((REPO_ROOT / ".aevo-verify.json").read_text(encoding="utf-8"))
    manifest["gates"]["G2"][0]["command"] = "python scripts/verify_repo.py --skip-pytest || true"
    (tmp_path / ".aevo-verify.json").write_text(json.dumps(manifest), encoding="utf-8")

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    wf_text = (REPO_ROOT / ".github" / "workflows" / "aevo-verification.yml").read_text(encoding="utf-8")
    wf_text = wf_text.replace("runs-on: windows-latest", "runs-on: ubuntu-latest\n    continue-on-error: true")
    wf_text = wf_text.replace("pull_request:\n", "pull_request:\n    paths:\n      - 'README.md'\n")
    (wf_dir / "aevo-verification.yml").write_text(wf_text, encoding="utf-8")

    errs = verify_paxini_gates.check_verification_config_invariant(tmp_path)
    assert any("--skip-pytest" in e for e in errs), errs
    assert any("|| true" in e for e in errs), errs
    assert any("continue-on-error" in e for e in errs), errs
    assert any("windows-latest" in e for e in errs), errs
    assert any("must not filter paths" in e for e in errs), errs


def test_g0_rejects_unpinned_runner_sha256(tmp_path):
    (tmp_path / ".aevo-verify.json").write_text("{}", encoding="utf-8")
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "verification-receipt.schema.json").write_text("{}", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "aevo-verify").write_text("# tampered\n", encoding="utf-8")
    (tmp_path / "scripts" / "aevo_verify_core.py").write_text("# tampered\n", encoding="utf-8")
    (tmp_path / "scripts" / "validate_artifacts.py").write_text("# tampered\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "aevo-verify-vendor.md").write_text(
        verify_paxini_gates.PINNED_AEVO_VERIFY_SHA256, encoding="utf-8"
    )

    errs = verify_paxini_gates.check_g0(tmp_path)
    assert any("scripts/aevo-verify SHA-256 mismatch" in e for e in errs), errs
    assert any("scripts/aevo_verify_core.py SHA-256 mismatch" in e for e in errs), errs
    assert any("scripts/validate_artifacts.py SHA-256 mismatch" in e for e in errs), errs


def _make_symlink_repo(tmp_path: Path) -> Path:
    (tmp_path / ".agents" / "skills").mkdir(parents=True)
    (tmp_path / ".claude").mkdir()
    (tmp_path / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
    os.symlink("AGENTS.md", tmp_path / "CLAUDE.md")
    os.symlink("../.agents/skills", tmp_path / ".claude" / "skills")
    return tmp_path


def test_check_symlinks_posix_and_simulated_windows(tmp_path, monkeypatch):
    from scripts import aevo_verify_core

    # 1. POSIX behaviour on real symlinked repo is unchanged
    if sys.platform != "win32" or (REPO_ROOT / ".claude" / "skills").is_symlink():
        assert aevo_verify_core.check_symlinks(REPO_ROOT) == []

    # 2. Simulated Windows: Git for Windows stores '..\\.agents\\skills' in NTFS symlink
    if sys.platform == "win32":
        # Windows unit test runners without core.symlinks may lack SeCreateSymbolicLinkPrivilege;
        # mock both Path.is_symlink and os.readlink cleanly.
        repo = tmp_path / "win_repo"
        (repo / ".agents" / "skills").mkdir(parents=True)
        (repo / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
        (repo / "CLAUDE.md").write_text("# Rules\n", encoding="utf-8")
        (repo / ".claude" / "skills").mkdir(parents=True)
        orig_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self in (repo / "CLAUDE.md", repo / ".claude" / "skills") else orig_is_symlink(self),
        )
    else:
        repo = _make_symlink_repo(tmp_path / "win_repo")
        assert aevo_verify_core.check_symlinks(repo) == []

    claude_md = repo / "CLAUDE.md"
    claude_skills = repo / ".claude" / "skills"
    orig_readlink = os.readlink

    def fake_win_readlink(path):
        p = Path(path)
        if p == claude_md:
            return "AGENTS.md"
        if p == claude_skills:
            return r"..\.agents\skills"
        return orig_readlink(path)

    monkeypatch.setattr(os, "readlink", fake_win_readlink)
    assert aevo_verify_core.check_symlinks(repo) == []

    # 3. Wrong targets MUST still fail (wrong relative dir, Windows absolute, POSIX absolute)
    for bad_target in (
        r"..\.agents\other",
        "../.agents/other",
        r"C:\repo\.agents\skills",
        "/abs/path/.agents/skills",
    ):
        def fake_bad_readlink(path, _bad=bad_target):
            p = Path(path)
            if p == claude_md:
                return "AGENTS.md"
            if p == claude_skills:
                return _bad
            return orig_readlink(path)

        monkeypatch.setattr(os, "readlink", fake_bad_readlink)
        issues = aevo_verify_core.check_symlinks(repo)
        assert any(".claude/skills symlink target invalid" in m for m in issues), (bad_target, issues)


def test_check_symlinks_rejects_regular_directory(tmp_path):
    from scripts import aevo_verify_core

    repo = tmp_path / "non_symlink_repo"
    (repo / ".agents" / "skills").mkdir(parents=True)
    (repo / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
    (repo / ".claude" / "skills").mkdir(parents=True)
    (repo / "CLAUDE.md").write_text("AGENTS.md\n", encoding="utf-8")

    issues = aevo_verify_core.check_symlinks(repo)
    assert any("CLAUDE.md must be a git symlink" in m for m in issues), issues
    assert any(".claude/skills must be a git symlink" in m for m in issues), issues


def test_workflow_declares_independent_g6_dispatch_inputs_and_guards():
    wf = (REPO_ROOT / ".github" / "workflows" / "aevo-verification.yml").read_text(encoding="utf-8")
    for required_token in (
        "verifier_role:",
        "independent_verifier",
        "g6_verdict:",
        "request_changes",
        "escalate",
        "actor:",
        "author_actor:",
        "expected_sha:",
        "dry_run:",
        "g6_evidence_note:",
        "aevo_dispatch_guard.py",
        "--session-id",
        "--dry-run",
        "github.run_id",
        ".aevo-verify/g6-evidence-note.txt",
    ):
        assert required_token in wf, f"Missing expected G6 dispatch config/guard token: {required_token!r}"


def test_dispatch_guard_pull_request_ignores_dispatch_inputs_and_sets_session_id(tmp_path):
    from scripts import aevo_dispatch_guard

    sha = "a" * 40
    res = aevo_dispatch_guard.resolve_and_validate(
        event_name="pull_request",
        candidate_sha=sha,
        run_id="99999",
        run_attempt="2",
        triggering_actor="yichulau",
        verifier_role="independent_verifier",
        g6_verdict="pass",
        actor="fake-reviewer",
        author_actor="gemini-4-neon",
        expected_sha="b" * 40,
        dry_run="true",
        g6_evidence_note="should be ignored on pull_request",
        repo_dir=tmp_path,
    )
    assert res["verifier_role"] == "ci"
    assert res["g6_verdict"] == "none"
    assert res["actor"] == "github-actions"
    assert res["author_actor"] == ""
    assert res["dry_run"] == "false"
    assert res["session_id"] == "gha-99999-2-yichulau-pull_request"
    assert res["artifact_name"] == f"aevo-verify-receipts-{sha}"
    assert res["g6_evidence_file"] == ""
    assert not (tmp_path / ".aevo-verify" / "g6-evidence-note.txt").exists()


def test_dispatch_guard_independent_verifier_happy_path_and_dry_run(tmp_path):
    from scripts import aevo_dispatch_guard

    sha = "1234567890abcdef" * 2 + "12345678"
    res = aevo_dispatch_guard.resolve_and_validate(
        event_name="workflow_dispatch",
        candidate_sha=sha,
        run_id="530999",
        run_attempt="1",
        triggering_actor="yichulau",
        verifier_role="independent_verifier",
        g6_verdict="pass",
        actor="claude-opus-5-5-g6",
        author_actor="gemini-4-neon",
        expected_sha=sha.upper(),
        dry_run="true",
        g6_evidence_note="Dry-run test note",
        repo_dir=tmp_path,
    )
    assert res["verifier_role"] == "independent_verifier"
    assert res["g6_verdict"] == "pass"
    assert res["actor"] == "claude-opus-5-5-g6"
    assert res["author_actor"] == "gemini-4-neon"
    assert res["expected_sha"] == sha
    assert res["dry_run"] == "true"
    assert res["session_id"] == "gha-530999-1-yichulau-workflow_dispatch"
    assert res["artifact_name"] == f"aevo-verify-g6-receipts-{sha}-530999"
    assert res["g6_evidence_file"] == ".aevo-verify/g6-evidence-note.txt"
    assert (tmp_path / ".aevo-verify" / "g6-evidence-note.txt").read_text(encoding="utf-8").strip() == "Dry-run test note"


def test_dispatch_guard_enforces_b2_n1_n3_fail_closed():
    import pytest
    from scripts import aevo_dispatch_guard

    sha = "b" * 40
    base = dict(
        event_name="workflow_dispatch",
        candidate_sha=sha,
        run_id="12345",
        run_attempt="1",
        triggering_actor="yichulau",
        verifier_role="independent_verifier",
        g6_verdict="pass",
        actor="opus-reviewer",
        author_actor="gemini-4-neon",
        expected_sha=sha,
        dry_run="false",
    )

    # B2: expected_sha required, must be 40 hex, must match candidate_sha
    for bad_sha in ("", "b" * 7, "z" * 40, "c" * 40):
        with pytest.raises(ValueError):
            aevo_dispatch_guard.resolve_and_validate(**{**base, "expected_sha": bad_sha})

    # N1: actor and author_actor restricted to ^[A-Za-z0-9._@-]+$, reject newlines
    for bad_actor in ("opus\n", "opus\r\nfoo", "opus reviewer", "opus;id", "opus/bot"):
        with pytest.raises(ValueError):
            aevo_dispatch_guard.resolve_and_validate(**{**base, "actor": bad_actor})
        with pytest.raises(ValueError):
            aevo_dispatch_guard.resolve_and_validate(**{**base, "author_actor": bad_actor})

    # N3: reject generic/empty actors for independent_verifier
    for generic_actor in ("", "github-actions", "GitHub-Actions", "ci", "CI"):
        with pytest.raises(ValueError):
            aevo_dispatch_guard.resolve_and_validate(**{**base, "actor": generic_actor})

    # Self-review & missing author_actor rejected
    with pytest.raises(ValueError):
        aevo_dispatch_guard.resolve_and_validate(**{**base, "author_actor": ""})
    with pytest.raises(ValueError):
        aevo_dispatch_guard.resolve_and_validate(**{**base, "author_actor": "OPUS-REVIEWER"})

    # Non-none g6_verdict under ci role rejected
    with pytest.raises(ValueError):
        aevo_dispatch_guard.resolve_and_validate(
            **{**base, "verifier_role": "ci", "actor": "github-actions", "author_actor": "", "expected_sha": ""}
        )


def test_dispatch_guard_persist_dry_run_receipt(tmp_path):
    from scripts import aevo_dispatch_guard

    payload = json.dumps({"command": "all", "dry_run": True, "receipt": {"candidate_sha": "deadbeef" * 5, "mode": "all"}})
    out = aevo_dispatch_guard.persist_dry_run_receipt(payload, tmp_path)
    assert out.is_file()
    assert out.name == "deadbeefde-all-dry-run.json"
    assert json.loads(out.read_text(encoding="utf-8"))["mode"] == "all"
