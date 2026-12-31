#!/usr/bin/env python3
"""Deterministic Aevo verification gate helpers for yichulau/paxini-grip.

Provides cross-platform (Windows & POSIX) gate commands invoked by `.aevo-verify.json`:
  - g0           : Validate `.aevo-verify.json` and `schemas/*.schema.json` parse cleanly
                   and vendored runner integrity matches `scripts/aevo_verify_core.py`.
  - g1           : Run Python syntax compilation (including `packaging/`) and dynamic CLI
                   `--help` checks (`scripts.verify_repo.check_syntax_and_cli`).
  - g3-checksums : Verify `dist/windows-standalone/SHA256SUMS.txt` exists, covers both
                   the standalone `.exe` installer and `BUILD_INFO.json`, and matches
                   computed SHA-256 digests byte-for-byte.
  - g4           : Run all repository policy invariants (Rerun-only, stream gateway,
                   single contact detector, notebooks/secrets) AND verify `.aevo-verify.json`
                   and `.github/workflows/aevo-verification.yml` contain zero skip/allow-failure/
                   continue-on-error bypasses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import validate_artifacts, verify_repo  # noqa: E402

# Pinned SHA-256 checksums for vendored Aevo verification tools (see docs/aevo-verify-vendor.md).
# Upstream: ribbon-finance/aevo-engineering@32dd2a4c18fc3c5c7ef99d227f64456e263754f9
#   - scripts/aevo-verify & scripts/aevo_verify_core.py: 1-line Windows symlink separator patch
#   - scripts/validate_artifacts.py: verbatim upstream copy
PINNED_AEVO_VERIFY_SHA256 = "3cf0a8ddea9d3acb578cf5ab75dd17a094132f78c7c466afb473ddde91f3c758"
PINNED_VALIDATE_ARTIFACTS_SHA256 = "65681892faa84c5820888210af66ef4cbe4872f9313f86906ff2320d3cb107b4"
EXPECTED_SHEET_LINT_COMMAND = "python scripts/lint_worker_sheets.py"

FORBIDDEN_COMMAND_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
    ("--skip-pytest", re.compile(r"--skip-pytest\b", re.IGNORECASE)),
    ("--skip flag", re.compile(r"(?:^|\s)--skip(?:[=\s-]|$)", re.IGNORECASE)),
    ("allow-failure", re.compile(r"allow[-_]failure", re.IGNORECASE)),
    ("continue-on-error", re.compile(r"continue[-_]on[-_]error", re.IGNORECASE)),
    ("|| true", re.compile(r"\|\|\s*true\b", re.IGNORECASE)),
    ("|| exit 0", re.compile(r"\|\|\s*exit\s+0\b", re.IGNORECASE)),
    ("; true", re.compile(r";\s*true\b", re.IGNORECASE)),
    ("--no-verify", re.compile(r"--no-verify\b", re.IGNORECASE)),
    ("--write-baseline / abbreviated --write flag", re.compile(r"(?:^|\s)--write(?:[a-z0-9_-]*)(?:=|\s|$)", re.IGNORECASE)),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_g0(root: Path = REPO_ROOT) -> List[str]:
    """Validate `.aevo-verify.json`, schemas JSON syntax, and vendored runner parity."""
    errors: List[str] = []

    manifest_path = root / ".aevo-verify.json"
    if not manifest_path.is_file():
        errors.append("Missing .aevo-verify.json")
    else:
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                errors.append(".aevo-verify.json must be a JSON object")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid .aevo-verify.json: {exc}")

    schemas_dir = root / "schemas"
    schema_files = sorted(schemas_dir.glob("*.schema.json")) if schemas_dir.is_dir() else []
    if not schema_files:
        errors.append("Missing vendored schemas/*.schema.json required by validate_artifacts.py")
    else:
        for sp in schema_files:
            try:
                json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON schema {sp.relative_to(root)}: {exc}")

    runner = root / "scripts" / "aevo-verify"
    core = root / "scripts" / "aevo_verify_core.py"
    validator = root / "scripts" / "validate_artifacts.py"
    for p in (runner, core, validator):
        if not p.is_file():
            errors.append(f"Missing vendored verification tool: {p.relative_to(root)}")
    if runner.is_file():
        runner_sha = _sha256_file(runner)
        if runner_sha != PINNED_AEVO_VERIFY_SHA256:
            errors.append(
                f"scripts/aevo-verify SHA-256 mismatch: got {runner_sha}, expected pinned {PINNED_AEVO_VERIFY_SHA256}"
            )
    if core.is_file():
        core_sha = _sha256_file(core)
        if core_sha != PINNED_AEVO_VERIFY_SHA256:
            errors.append(
                f"scripts/aevo_verify_core.py SHA-256 mismatch: got {core_sha}, expected pinned {PINNED_AEVO_VERIFY_SHA256}"
            )
    if validator.is_file():
        val_sha = _sha256_file(validator)
        if val_sha != PINNED_VALIDATE_ARTIFACTS_SHA256:
            errors.append(
                f"scripts/validate_artifacts.py SHA-256 mismatch: got {val_sha}, expected pinned {PINNED_VALIDATE_ARTIFACTS_SHA256}"
            )

    vendor_doc = root / "docs" / "aevo-verify-vendor.md"
    if not vendor_doc.is_file():
        errors.append("Missing provenance document: docs/aevo-verify-vendor.md")
    elif PINNED_AEVO_VERIFY_SHA256 not in vendor_doc.read_text(encoding="utf-8"):
        errors.append(
            f"docs/aevo-verify-vendor.md must record pinned runner SHA-256 {PINNED_AEVO_VERIFY_SHA256}"
        )

    contract_path = root / "design-contract.json"
    if not contract_path.is_file():
        errors.append("Missing frontend design contract: design-contract.json")
    else:
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid design-contract.json: {exc}")
        else:
            if schemas_dir.is_dir() and (schemas_dir / "frontend-design-contract.schema.json").is_file():
                dc_errs = validate_artifacts.validate_frontend_design_contract(contract, schemas_dir=schemas_dir)
                errors.extend(f"design-contract.json: {e}" for e in dc_errs)
            baseline_rel = (
                contract.get("lint_policy", {}).get("baseline_file")
                if isinstance(contract, dict) and isinstance(contract.get("lint_policy"), dict)
                else None
            )
            if isinstance(baseline_rel, str) and baseline_rel.strip():
                baseline_path = root / baseline_rel
                if not baseline_path.is_file():
                    errors.append(f"Missing committed lint baseline file: {baseline_rel}")
                else:
                    try:
                        json.loads(baseline_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        errors.append(f"Invalid lint baseline JSON {baseline_rel}: {exc}")

    return errors


def check_g1(root: Path = REPO_ROOT) -> List[str]:
    """Compile all Python modules (including packaging/) and validate CLI --help."""
    errors = verify_repo.check_syntax_and_cli(root)
    packaging_dir = root / "packaging"
    if packaging_dir.is_dir():
        for py_path in sorted(packaging_dir.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            try:
                py_compile.compile(str(py_path), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"py_compile failed for {py_path.relative_to(root)}: {exc}")
    return errors


def check_g3_checksums(dist_dir: Path) -> List[str]:
    """Verify dist/windows-standalone/SHA256SUMS.txt matches every listed artifact."""
    errors: List[str] = []
    dist_root = Path(dist_dir).resolve()
    sums_path = dist_root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return [f"Missing SHA256SUMS.txt at {sums_path}"]

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return [f"Empty SHA256SUMS.txt at {sums_path}"]

    verified_names: List[str] = []
    for lineno, raw in enumerate(lines, start=1):
        m = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", raw)
        if not m:
            errors.append(f"SHA256SUMS.txt:{lineno}: malformed line {raw!r}")
            continue
        expected_hex, rel_name = m.group(1).lower(), m.group(2).strip()
        target = dist_root / rel_name
        if not target.is_file():
            errors.append(f"SHA256SUMS.txt:{lineno}: missing file {rel_name!r}")
            continue
        actual_hex = _sha256_file(target).lower()
        if actual_hex != expected_hex:
            errors.append(
                f"SHA256SUMS.txt:{lineno}: digest mismatch for {rel_name!r} "
                f"(expected {expected_hex}, got {actual_hex})"
            )
        else:
            verified_names.append(rel_name)

    if "BUILD_INFO.json" not in verified_names:
        errors.append("SHA256SUMS.txt must include BUILD_INFO.json")
    if not any(name.startswith("Paxini-Grip-Setup-") and name.endswith(".exe") for name in verified_names):
        errors.append("SHA256SUMS.txt must include Paxini-Grip-Setup-*.exe")

    return errors


def _iter_manifest_commands(manifest: Dict[str, Any]) -> List[tuple[str, str]]:
    cmds: List[tuple[str, str]] = []
    gates = manifest.get("gates")
    if isinstance(gates, dict):
        for gate_name, entries in sorted(gates.items()):
            if isinstance(entries, list):
                for idx, entry in enumerate(entries):
                    if isinstance(entry, str):
                        cmds.append((f"gates.{gate_name}[{idx}]", entry))
                    elif isinstance(entry, dict) and isinstance(entry.get("command"), str):
                        cmds.append((f"gates.{gate_name}[{idx}]", entry["command"]))
    for section in ("feature_acceptance", "mandatory_invariants", "invariants", "behaviour_equivalence", "compare"):
        entries = manifest.get(section)
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if isinstance(entry, str):
                    cmds.append((f"{section}[{idx}]", entry))
                elif isinstance(entry, dict) and isinstance(entry.get("command"), str):
                    cmds.append((f"{section}[{idx}]", entry["command"]))
    return cmds


def check_verification_config_invariant(root: Path = REPO_ROOT) -> List[str]:
    """Fail-closed invariant ensuring `.aevo-verify.json` and workflow contain no bypasses."""
    errors: List[str] = []
    manifest_path = root / ".aevo-verify.json"
    if not manifest_path.is_file():
        return ["Missing .aevo-verify.json"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Malformed .aevo-verify.json: {exc}"]

    if manifest.get("schema_version") != "1.1.0":
        errors.append(f".aevo-verify.json schema_version must be '1.1.0', got {manifest.get('schema_version')!r}")
    if manifest.get("repo") != "yichulau/paxini-grip":
        errors.append(f".aevo-verify.json repo must be 'yichulau/paxini-grip', got {manifest.get('repo')!r}")
    if manifest.get("backend") != "python_stdlib":
        errors.append(f".aevo-verify.json backend must be 'python_stdlib', got {manifest.get('backend')!r}")

    gates = manifest.get("gates")
    if not isinstance(gates, dict):
        errors.append(".aevo-verify.json must declare a 'gates' object")
    else:
        for req_gate in ("G0", "G1", "G2"):
            entries = gates.get(req_gate)
            if not isinstance(entries, list) or not entries:
                errors.append(f".aevo-verify.json gates.{req_gate} must declare at least one real command")

    for req_section in ("feature_acceptance", "mandatory_invariants", "invariants"):
        entries = manifest.get(req_section)
        if not isinstance(entries, list) or not entries:
            errors.append(f".aevo-verify.json '{req_section}' must declare at least one real command")

    all_cmds = _iter_manifest_commands(manifest)
    for loc, cmd in all_cmds:
        for label, pat in FORBIDDEN_COMMAND_PATTERNS:
            if pat.search(cmd):
                errors.append(f".aevo-verify.json {loc}: forbidden bypass/skip pattern ({label}) in {cmd!r}")

    # Require full `verify_repo.py` execution in G2
    g2_cmds = [cmd for loc, cmd in all_cmds if loc.startswith("gates.G2[")]
    if not any("scripts/verify_repo.py" in c for c in g2_cmds):
        errors.append(".aevo-verify.json gates.G2 must execute scripts/verify_repo.py (full suite)")

    # Require exact parser-based worker-sheet design-contract lint command in both
    # mandatory_invariants and invariants (no wrapper, no echo, no extra args)
    for section in ("mandatory_invariants", "invariants"):
        entries = manifest.get(section)
        has_exact = False
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, str) and entry.strip() == EXPECTED_SHEET_LINT_COMMAND:
                    has_exact = True
                elif (
                    isinstance(entry, dict)
                    and isinstance(entry.get("command"), str)
                    and entry["command"].strip() == EXPECTED_SHEET_LINT_COMMAND
                    and entry.get("gate", "G4") == "G4"
                ):
                    has_exact = True
        if not has_exact:
            errors.append(
                f".aevo-verify.json '{section}' must declare exact G4 command "
                f"{EXPECTED_SHEET_LINT_COMMAND!r} (no extra args or wrapper)"
            )

    wf_path = root / ".github" / "workflows" / "aevo-verification.yml"
    if not wf_path.is_file():
        errors.append("Missing .github/workflows/aevo-verification.yml")
    else:
        wf_text = wf_path.read_text(encoding="utf-8")
        if re.search(r"continue-on-error\s*:\s*true", wf_text, re.IGNORECASE):
            errors.append(".github/workflows/aevo-verification.yml must not set continue-on-error: true")
        if re.search(r"\|\|\s*true\b", wf_text, re.IGNORECASE):
            errors.append(".github/workflows/aevo-verification.yml must not use '|| true'")
        if "runs-on: windows-latest" not in wf_text:
            errors.append(".github/workflows/aevo-verification.yml must run on windows-latest")
        if "if-no-files-found: error" not in wf_text:
            errors.append(".github/workflows/aevo-verification.yml must set if-no-files-found: error on artifact upload")
        if "validate_artifacts.py" not in wf_text:
            errors.append(".github/workflows/aevo-verification.yml must validate receipts with validate_artifacts.py")
        # Ensure pull_request trigger has no paths/paths-ignore filter
        pr_block = re.search(r"(?ms)^\s*pull_request\s*:\s*\n(.*?)(?=^\s{0,2}\S|\Z)", wf_text)
        if pr_block and re.search(r"^\s+paths(?:-ignore)?\s*:", pr_block.group(1), re.MULTILINE):
            errors.append(".github/workflows/aevo-verification.yml pull_request trigger must not filter paths")

    return errors


def check_g4(root: Path = REPO_ROOT) -> List[str]:
    """Run all mandatory repository policy + verification-config invariants."""
    return (
        verify_repo.check_rerun_only_policy(root)
        + verify_repo.check_stream_gateway_invariant(root)
        + verify_repo.check_single_contact_detector_invariant(root)
        + verify_repo.check_notebooks_and_secrets_invariant(root)
        + check_verification_config_invariant(root)
        + check_g0(root)
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        required=True,
        choices=("g0", "g1", "g3-checksums", "g4"),
        help="Verification gate mode to execute.",
    )
    ap.add_argument(
        "--dist-dir",
        type=Path,
        default=REPO_ROOT / "dist" / "windows-standalone",
        help="Dist directory for g3-checksums mode.",
    )
    args = ap.parse_args(argv)

    if args.mode == "g0":
        errors = check_g0(REPO_ROOT)
    elif args.mode == "g1":
        errors = check_g1(REPO_ROOT)
    elif args.mode == "g3-checksums":
        errors = check_g3_checksums(args.dist_dir)
    else:
        errors = check_g4(REPO_ROOT)

    if errors:
        for err in errors:
            print(f"FAIL [{args.mode}]: {err}")
        return 1

    print(f"OK [{args.mode}]: all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
