#!/usr/bin/env python3
"""Fail-closed dispatch & verifier-identity guard for `.github/workflows/aevo-verification.yml`.

Validates verifier identity, expected candidate SHA pinning, session attribution,
dry-run mode, and role-scoped artifact naming so workflow_dispatch inputs can never
forge or misattribute G6 receipts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

ACTOR_RE = re.compile(r"\A[A-Za-z0-9._@-]+\Z")
SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9._@\[\]-]+\Z")
SHA40_RE = re.compile(r"\A[0-9a-fA-F]{40}\Z")
VALID_ROLES = frozenset({"ci", "independent_verifier"})
VALID_G6_VERDICTS = frozenset({"none", "pass", "fail", "request_changes", "escalate"})
FORBIDDEN_INDEPENDENT_ACTORS = frozenset({"", "github-actions", "ci"})


def _check_no_newlines(field: str, value: str) -> None:
    if "\n" in value or "\r" in value:
        raise ValueError(f"{field} must not contain newline characters")


def _parse_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("", "false", "0", "no"):
        return False
    if norm in ("true", "1", "yes"):
        return True
    raise ValueError(f"Invalid boolean value for dry_run: {raw!r}")


def resolve_and_validate(
    *,
    event_name: str,
    candidate_sha: str,
    run_id: str,
    run_attempt: str,
    triggering_actor: str,
    verifier_role: str = "ci",
    g6_verdict: str = "none",
    actor: str = "github-actions",
    author_actor: str = "",
    expected_sha: str = "",
    dry_run: str = "false",
    g6_evidence_note: str = "",
    repo_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Validate dispatch/PR verifier inputs fail-closed and return resolved workflow outputs."""
    _check_no_newlines("candidate_sha", candidate_sha)
    cand = candidate_sha.strip().lower()
    if not SHA40_RE.fullmatch(cand):
        raise ValueError(f"Invalid candidate_sha (expected 40 hex chars): {candidate_sha!r}")

    for fname, fval in (
        ("event_name", event_name),
        ("run_id", run_id),
        ("run_attempt", run_attempt),
        ("triggering_actor", triggering_actor),
    ):
        _check_no_newlines(fname, fval)
        if not fval.strip():
            raise ValueError(f"{fname} must not be empty")

    session_id = f"gha-{run_id.strip()}-{run_attempt.strip()}-{triggering_actor.strip()}-{event_name.strip()}"
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(f"Invalid constructed session_id: {session_id!r}")

    if event_name.strip() == "workflow_dispatch":
        _check_no_newlines("verifier_role", verifier_role)
        _check_no_newlines("g6_verdict", g6_verdict)
        _check_no_newlines("actor", actor)
        _check_no_newlines("author_actor", author_actor)
        _check_no_newlines("expected_sha", expected_sha)
        _check_no_newlines("dry_run", dry_run)

        role = verifier_role.strip() or "ci"
        verdict = g6_verdict.strip() or "none"
        resolved_actor = actor.strip()
        resolved_author = author_actor.strip()
        resolved_expected = expected_sha.strip().lower()
        resolved_dry_run = _parse_bool(dry_run)
        resolved_note = g6_evidence_note.strip()
    else:
        # pull_request (or any non-dispatch event) always runs unmodified CI mode
        role = "ci"
        verdict = "none"
        resolved_actor = "github-actions"
        resolved_author = ""
        resolved_expected = ""
        resolved_dry_run = False
        resolved_note = ""

    if role not in VALID_ROLES:
        raise ValueError(f"Invalid verifier_role: {role!r}")
    if verdict not in VALID_G6_VERDICTS:
        raise ValueError(f"Invalid g6_verdict: {verdict!r}")

    if not resolved_actor or not ACTOR_RE.fullmatch(resolved_actor):
        raise ValueError(
            f"Invalid actor {resolved_actor!r}: must match ^[A-Za-z0-9._@-]+$ without newlines"
        )
    if resolved_author and not ACTOR_RE.fullmatch(resolved_author):
        raise ValueError(
            f"Invalid author_actor {resolved_author!r}: must match ^[A-Za-z0-9._@-]+$ without newlines"
        )

    if resolved_expected:
        if not SHA40_RE.fullmatch(resolved_expected):
            raise ValueError(
                f"Invalid expected_sha {expected_sha!r}: must be a full 40-character hex commit SHA"
            )
        if resolved_expected != cand:
            raise ValueError(
                f"Checked-out candidate_sha ({cand}) does not match expected_sha ({resolved_expected})"
            )

    evidence_file = ""
    if role == "independent_verifier":
        if resolved_actor.lower() in FORBIDDEN_INDEPENDENT_ACTORS:
            raise ValueError(
                f"verifier_role=independent_verifier rejects generic/empty actor {resolved_actor!r}"
            )
        if not resolved_author:
            raise ValueError("verifier_role=independent_verifier requires non-empty author_actor")
        if resolved_actor.lower() == resolved_author.lower():
            raise ValueError(
                f"verifier_role=independent_verifier requires actor ({resolved_actor}) != author_actor ({resolved_author})"
            )
        if not resolved_expected:
            raise ValueError(
                "verifier_role=independent_verifier requires expected_sha (full 40-character hex SHA)"
            )
        artifact_name = f"aevo-verify-g6-receipts-{cand}-{run_id.strip()}"
        if resolved_note:
            evidence_file = ".aevo-verify/g6-evidence-note.txt"
            if repo_dir is not None:
                ev_path = Path(repo_dir) / evidence_file
                ev_path.parent.mkdir(parents=True, exist_ok=True)
                ev_path.write_text(resolved_note + "\n", encoding="utf-8")
    else:
        if verdict != "none":
            raise ValueError(f"g6_verdict={verdict!r} is only permitted when verifier_role=independent_verifier")
        artifact_name = f"aevo-verify-receipts-{cand}"

    return {
        "candidate_sha": cand,
        "verifier_role": role,
        "g6_verdict": verdict,
        "actor": resolved_actor,
        "author_actor": resolved_author,
        "expected_sha": resolved_expected,
        "dry_run": "true" if resolved_dry_run else "false",
        "session_id": session_id,
        "g6_evidence_file": evidence_file,
        "artifact_name": artifact_name,
    }


def persist_dry_run_receipt(payload_text: str, repo_dir: Path) -> Path:
    """Persist the receipt emitted by `aevo-verify all --dry-run --json` for validation/upload."""
    payload = json.loads(payload_text)
    receipt = payload.get("receipt")
    if not isinstance(receipt, dict):
        raise ValueError("Dry-run JSON output missing 'receipt' object")
    cand = str(receipt.get("candidate_sha") or "unknown")[:10]
    mode = str(receipt.get("mode") or "all")
    out_dir = Path(repo_dir) / ".aevo-verify" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cand}-{mode}-dry-run.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate dispatch/PR verifier inputs and write GITHUB_OUTPUT.")
    p_val.add_argument("--repo-dir", type=Path, default=Path("."))
    p_val.add_argument("--github-output", type=Path, default=None)

    p_dry = sub.add_parser("persist-dry-run", help="Persist receipt JSON from `aevo-verify all --dry-run --json` output file.")
    p_dry.add_argument("--input-json", type=Path, required=True)
    p_dry.add_argument("--repo-dir", type=Path, default=Path("."))

    args = ap.parse_args(argv)

    if args.cmd == "persist-dry-run":
        raw = args.input_json.read_text(encoding="utf-8")
        out_path = persist_dry_run_receipt(raw, args.repo_dir)
        print(f"Persisted dry-run receipt: {out_path}")
        return 0

    try:
        resolved = resolve_and_validate(
            event_name=os.environ.get("GITHUB_EVENT_NAME", ""),
            candidate_sha=os.environ.get("CANDIDATE_SHA", ""),
            run_id=os.environ.get("GITHUB_RUN_ID", ""),
            run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
            triggering_actor=os.environ.get("GITHUB_TRIGGERING_ACTOR", os.environ.get("GITHUB_ACTOR", "")),
            verifier_role=os.environ.get("INPUT_VERIFIER_ROLE", "ci"),
            g6_verdict=os.environ.get("INPUT_G6_VERDICT", "none"),
            actor=os.environ.get("INPUT_ACTOR", "github-actions"),
            author_actor=os.environ.get("INPUT_AUTHOR_ACTOR", ""),
            expected_sha=os.environ.get("INPUT_EXPECTED_SHA", ""),
            dry_run=os.environ.get("INPUT_DRY_RUN", "false"),
            g6_evidence_note=os.environ.get("INPUT_G6_EVIDENCE_NOTE", ""),
            repo_dir=args.repo_dir,
        )
    except ValueError as exc:
        print(f"FAIL [aevo_dispatch_guard]: {exc}", file=sys.stderr)
        return 1

    gh_out = args.github_output or (Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None)
    if gh_out is not None:
        with gh_out.open("a", encoding="utf-8") as fh:
            for k, v in resolved.items():
                fh.write(f"{k}={v}\n")

    print(json.dumps(resolved, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
