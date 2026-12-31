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
