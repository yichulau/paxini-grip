#!/usr/bin/env python3
"""Aevo Standard Verification Core Runner (aevo-verify).

Self-contained Python 3.9+ stdlib-only core runner synced into target repos as
`scripts/aevo-verify` and configured via declarative `.aevo-verify.json`.

Supports:
  doctor, plan, changed, feature <id>, invariants, compare, evidence, all, cleanup
Global flags:
  --dry-run, --json, --help, --timeout, --repo-dir, --base, --role, --actor,
  --author-actor, --session-id, --environment-tier, --backend
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

SCHEMA_VERSION = "1.1.0"
ZERO_SHA = "0" * 40
DEFAULT_BACKEND = "python_stdlib"
COVERAGE_MARKER_PREFIX = "AEVO_VERIFY_COVERAGE_JSON:"

PARTIAL_MODES = frozenset({"doctor", "feature", "invariants", "compare"})
FULL_DIFF_MODES = frozenset({"changed", "all"})
ALL_GATES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")
AUTOMATED_GATES = ("G0", "G1", "G2", "G3", "G4", "G5")
CANDIDATE_GATES = ("G1", "G2", "G3", "G4", "G5")
ENVIRONMENT_TIERS = ("local_reduced", "ci_full")

FRONTEND_GATES: Tuple[str, ...] = (
    "design_system",
    "geometry",
    "responsive",
    "visual_regression",
    "interactive_states",
    "accessibility",
    "independent_visual_review",
)
FRONTEND_GATE_STATUSES = frozenset({"PASS", "FAIL", "INCOMPLETE", "NOT_APPLICABLE"})

# Default repo-agnostic frontend path patterns used for deterministic applicability classification.
# Consuming repositories may extend this list via design contracts, CLI flags, or bundle config.
FRONTEND_PATH_PATTERNS: Tuple[str, ...] = (
    "*.tsx",
    "**/*.tsx",
    "*.jsx",
    "**/*.jsx",
    "*.css",
    "**/*.css",
    "*.scss",
    "**/*.scss",
    "*.sass",
    "**/*.sass",
    "*.less",
    "**/*.less",
    "*.styl",
    "**/*.styl",
    "*.vue",
    "**/*.vue",
    "*.svelte",
    "**/*.svelte",
    "*.astro",
    "**/*.astro",
    "*.html",
    "**/*.html",
    "*.htm",
    "**/*.htm",
    "design-contract*.json",
    "**/design-contract*.json",
    "tailwind.config.*",
    "**/tailwind.config.*",
    "postcss.config.*",
    "**/postcss.config.*",
    "next.config.*",
    "**/next.config.*",
    "vite.config.*",
    "**/vite.config.*",
    "playwright.config.*",
    "**/playwright.config.*",
    ".storybook/**",
    "**/.storybook/**",
    "storybook/**",
    "**/storybook/**",
)

DOCS_ONLY_G6_ALLOWLIST: Tuple[str, ...] = (
    "docs/**/*.md",
    "README.md",
    "CHANGELOG.md",
)

POLICY_OR_VERIFIER_PATTERNS: Tuple[str, ...] = (
    "scripts/aevo-verify*",
    "scripts/aevo_verify*",
    "scripts/aevo-pr-readiness*",
    "scripts/aevo_pr_readiness*",
    "scripts/validate_artifacts*",
    "scripts/sync_standards*",
    "tools/aevo-verify*",
    ".aevo-verify*",
    "AGENTS.md",
    "CLAUDE.md",
    ".agents/**",
    ".claude/**",
    "features/**",
    ".github/**",
    "policies/**",
    "schemas/**",
    "skills/**",
    "Makefile",
    "**/Makefile",
    "CMakeLists.txt",
    "**/CMakeLists.txt",
    "*.cmake",
    "**/*.cmake",
    "package.json",
    "**/package.json",
    "tsconfig*.json",
    "**/tsconfig*.json",
    "eslint*",
    "**/eslint*",
    ".eslintrc*",
    "**/.eslintrc*",
    "jest.config*",
    "**/jest.config*",
    "vitest.config*",
    "**/vitest.config*",
    ".golangci*",
    "**/.golangci*",
    "go.mod",
    "**/go.mod",
    "go.sum",
    "**/go.sum",
    "pyproject.toml",
    "**/pyproject.toml",
    "setup.cfg",
    "**/setup.cfg",
    "ruff.toml",
    "**/ruff.toml",
    ".pre-commit-config.yaml",
    "design-contract*.json",
    "**/design-contract*.json",
)

# Forbidden environment variables that indicate live/prod access.
FORBIDDEN_EXACT_ENV_VARS = frozenset(
    {
        "AEVO_PROD_API_KEY",
        "AEVO_PROD_API_SECRET",
        "AEVO_API_SECRET",
        "AEVO_PRIVATE_KEY",
        "AEVO_SIGNING_KEY",
        "AEVO_LIVE_TRADING",
        "LIVE_TRADING",
        "PROD_DATABASE_URL",
        "PRODUCTION_DATABASE_URL",
        "AWS_PROD_ROLE_ARN",
        "AWS_SECRET_ACCESS_KEY",
        "EXCHANGE_LIVE_ENDPOINT",
        "MM_LIVE_MODE",
    }
)

FORBIDDEN_URL_HOST_SUBSTRINGS = (
    "aevo.xyz",
    "api.aevo",
    "staging.aevo",
    "prod.aevo",
    "mainnet",
    "rds.amazonaws.com",
    "binance.com",
    "deribit.com",
    "okx.com",
    "bybit.com",
    "coinbase.com",
)

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})

# Built dynamically so scanning this file itself never triggers false positives.
_PRIV_KEY_HEADER = "-----BEGIN " + "(?:RSA |EC |OPENSSH |DSA |PGP )?" + "PRIVATE KEY-----"
_AWS_KEY_PAT = "AK" + "IA[0-9A-Z]{16}"
_GH_PAT = "gh" + "p_[A-Za-z0-9]{36}"
_GH_FINE_PAT = "github_" + "pat_[A-Za-z0-9_]{20,}"
_SLACK_PAT = "xo" + "x[baprs]-[0-9A-Za-z-]{10,}"

SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(_PRIV_KEY_HEADER)),
    ("aws_access_key_id", re.compile(_AWS_KEY_PAT)),
    ("github_pat", re.compile(_GH_PAT)),
    ("github_fine_grained_pat", re.compile(_GH_FINE_PAT)),
    ("slack_token", re.compile(_SLACK_PAT)),
    (
        "hardcoded_secret_assignment",
        re.compile(
            r"""\b(?:AEVO_API_SECRET|AEVO_PRIVATE_KEY|AEVO_SIGNING_KEY|AWS_SECRET_ACCESS_KEY)\s*[:=]\s*["'][A-Za-z0-9/+_=-]{24,}["']"""
        ),
    ),
)

FORBIDDEN_SECRET_FILENAMES: Tuple[str, ...] = (
    ".env",
    ".env.prod",
    ".env.production",
    ".env.staging",
    "**/.env",
    "**/.env.prod",
    "**/.env.production",
    "*.pem",
    "**/*.pem",
    "*.key",
    "**/*.key",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}\Z")
_SAFE_GIT_REF_RE = re.compile(r"\A[A-Za-z0-9._/@~^+:-]+\Z")

DEFAULT_BASE_FALLBACK_REFS: Tuple[str, ...] = (
    "origin/main",
    "main",
    "origin/master",
    "master",
)


class GitResolutionError(ValueError):
    """Raised when git repo or base ref cannot be resolved cleanly."""


def validate_safe_git_ref(ref: str, *, label: str = "base_ref") -> str:
    """Validate git ref against strict shell-safe allowlist (forbids leading '-' and shell metacharacters)."""
    if (
        not isinstance(ref, str)
        or not ref
        or ref.startswith("-")
        or _SAFE_GIT_REF_RE.match(ref) is None
    ):
        raise GitResolutionError(
            f"Unsafe or invalid {label} {ref!r}: must match ^[A-Za-z0-9._/@~^+:-]+$ and must not start with '-'"
        )
    return ref


@dataclass(frozen=True)
class ExecStep:
    """Normalized executable verification step."""

    name: str
    command: str
    gate: str
    timeout_seconds: int
    dimension: str  # "candidate" | "behaviour_equivalence" | "feature_acceptance"


def _normalize_rel_posix(value: str) -> str:
    """Normalize a POSIX relative path/glob by stripping leading '/' and repeated './' prefixes
    without stripping leading '.' from dotfiles or dotdirs (e.g. .env, .github/**)."""
    norm = value.replace("\\", "/")
    while True:
        if norm.startswith("./"):
            norm = norm[2:]
        elif norm.startswith("/"):
            norm = norm[1:]
        else:
            break
    return norm


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a POSIX glob pattern with ** support into a compiled regex."""
    norm = _normalize_rel_posix(pattern)
    i = 0
    n = len(norm)
    parts: List[str] = [r"\A"]
    while i < n:
        c = norm[i]
        if c == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    parts.append("(?:.+/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif c == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(c))
            i += 1
    parts.append(r"\Z")
    return re.compile("".join(parts))


def match_glob(path: str, pattern: str) -> bool:
    norm_path = _normalize_rel_posix(path)
    return glob_to_regex(pattern).match(norm_path) is not None


def matched_frontend_paths(
    changed_files: Sequence[str],
    extra_patterns: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return sorted changed file paths matching default or repo-configured frontend patterns."""
    patterns: Tuple[str, ...] = FRONTEND_PATH_PATTERNS
    if extra_patterns:
        cleaned = tuple(p.strip() for p in extra_patterns if isinstance(p, str) and p.strip())
        if cleaned:
            patterns = patterns + cleaned
    matched: List[str] = []
    for raw_path in changed_files:
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        if any(match_glob(raw_path, pat) for pat in patterns):
            matched.append(raw_path)
    return sorted(set(matched))


def is_frontend_change(
    changed_files: Sequence[str],
    extra_patterns: Optional[Sequence[str]] = None,
) -> bool:
    """Return True if any changed file matches default or repo-configured frontend patterns."""
    return len(matched_frontend_paths(changed_files, extra_patterns=extra_patterns)) > 0


def match_any_glob(path: str, patterns: Sequence[str]) -> bool:
    return any(match_glob(path, p) for p in patterns)


def is_policy_or_verifier_modified(changed_files: Sequence[str]) -> bool:
    return any(match_any_glob(f, POLICY_OR_VERIFIER_PATTERNS) for f in changed_files)


def is_docs_only_allowlisted(changed_files: Sequence[str]) -> bool:
    if not changed_files:
        return False
    return all(match_any_glob(f, DOCS_ONLY_G6_ALLOWLIST) for f in changed_files)


def render_command_template(
    cmd: str,
    *,
    base_ref: str,
    base_sha: str,
    candidate_sha: str,
) -> str:
    """Substitute baseline template placeholders without touching unrelated braces."""
    safe_base_ref = validate_safe_git_ref(base_ref, label="base_ref")
    if not isinstance(base_sha, str) or _SHA1_RE.match(base_sha) is None:
        raise GitResolutionError(
            f"Unsafe or invalid base_sha {base_sha!r}: must be a 40-char lowercase hex SHA"
        )
    if not isinstance(candidate_sha, str) or _SHA1_RE.match(candidate_sha) is None:
        raise GitResolutionError(
            f"Unsafe or invalid candidate_sha {candidate_sha!r}: must be a 40-char lowercase hex SHA"
        )
    return (
        cmd.replace("{base_ref}", safe_base_ref)
        .replace("{base_sha}", base_sha)
        .replace("{candidate_sha}", candidate_sha)
    )


def coverage_is_reduced_or_incomplete(coverage: Dict[str, Any]) -> bool:
    """Return True if coverage cannot satisfy full CI platform verification."""
    env_tier = coverage.get("environment_tier")
    skipped = coverage.get("skipped_targets") or []
    missing_deps = coverage.get("missing_dependencies") or []
    complete = coverage.get("coverage_complete")
    satisfies_full = coverage.get("satisfies_full_platform_requirement")
    return (
        env_tier != "ci_full"
        or len(skipped) > 0
        or len(missing_deps) > 0
        or complete is not True
        or satisfies_full is not True
    )


def compute_statuses(
    *,
    mode: str,
    working_tree_dirty: bool,
    policy_or_verifier_modified: bool,
    verifier: Dict[str, Any],
    gates: Dict[str, Dict[str, Any]],
    docs_only_allowlisted: bool,
    coverage: Dict[str, Any],
    check_results: Dict[str, Dict[str, Any]],
    independent_review_hint: Optional[str] = None,
) -> Dict[str, str]:
    """Pure deterministic roll-up function computing all separated receipt statuses.

    Returns a dict with:
      - infrastructure_status: VERIFIED | FAILED | INCOMPLETE
      - candidate_status: VERIFIED | LOCAL_VERIFIED | FAILED | INCOMPLETE
      - behaviour_equivalence_status: VERIFIED | FAILED | INCOMPLETE | NOT_APPLICABLE
      - feature_acceptance_status: VERIFIED | FAILED | INCOMPLETE | NOT_APPLICABLE
      - automated_status: VERIFIED | LOCAL_VERIFIED | FAILED | INCOMPLETE
      - independent_review_status: PASS | REQUEST_CHANGES | ESCALATE | PENDING | NOT_APPLICABLE
      - overall_status: VERIFIED | AUTHOR_READY | LOCAL_READY | CI_PENDING | BLOCKED | INCOMPLETE
    """
    # 1. infrastructure_status (G0: tooling, lockfile, symlinks, offline guard, secret scan)
    g0_status = gates["G0"]["status"]
    if g0_status == "FAILED":
        infrastructure_status = "FAILED"
    elif g0_status == "VERIFIED":
        infrastructure_status = "VERIFIED"
    else:
        infrastructure_status = "INCOMPLETE"

    # 2. behaviour_equivalence_status & feature_acceptance_status (explicitly separated)
    behaviour_equivalence_status = str(check_results["behaviour_equivalence"]["status"])
    feature_acceptance_status = str(check_results["feature_acceptance"]["status"])

    # 3. Coverage completeness evaluation
    reduced_coverage = coverage_is_reduced_or_incomplete(coverage)
    executed_targets = coverage.get("executed_targets") or []

    # 4. candidate_status (G1-G5 build/static/unit/integration/perf)
    cand_gate_statuses = [gates[g]["status"] for g in CANDIDATE_GATES]
    if any(s == "FAILED" for s in cand_gate_statuses):
        candidate_status = "FAILED"
    elif working_tree_dirty or mode in PARTIAL_MODES:
        candidate_status = "INCOMPLETE"
    elif any(s == "INCOMPLETE" for s in cand_gate_statuses):
        candidate_status = "INCOMPLETE"
    else:
        has_verified_candidate_gate = any(s == "VERIFIED" for s in cand_gate_statuses)
        has_executed_targets = len(executed_targets) > 0
        if not docs_only_allowlisted and (not has_verified_candidate_gate or not has_executed_targets):
            # Fail closed: non-docs changes must execute at least one candidate check/target
            candidate_status = "INCOMPLETE"
        elif not reduced_coverage:
            candidate_status = "VERIFIED"
        else:
            candidate_status = "LOCAL_VERIFIED"

    # 5. automated_status (overall automated gate + equivalence + acceptance + coverage rollup)
    auto_gate_statuses = [gates[g]["status"] for g in AUTOMATED_GATES]
    if (
        infrastructure_status == "FAILED"
        or candidate_status == "FAILED"
        or behaviour_equivalence_status == "FAILED"
        or feature_acceptance_status == "FAILED"
        or any(s == "FAILED" for s in auto_gate_statuses)
    ):
        automated_status = "FAILED"
    elif working_tree_dirty or mode in PARTIAL_MODES:
        automated_status = "INCOMPLETE"
    elif (
        infrastructure_status != "VERIFIED"
        or candidate_status == "INCOMPLETE"
        or behaviour_equivalence_status == "INCOMPLETE"
        or feature_acceptance_status == "INCOMPLETE"
        or g0_status != "VERIFIED"
        or any(s == "INCOMPLETE" for s in auto_gate_statuses)
    ):
        automated_status = "INCOMPLETE"
    elif not reduced_coverage and candidate_status == "VERIFIED":
        automated_status = "VERIFIED"
    elif candidate_status in ("LOCAL_VERIFIED", "VERIFIED"):
        automated_status = "LOCAL_VERIFIED"
    else:
        automated_status = "INCOMPLETE"

    # 6. independent_review_status (G6)
    g6_status = gates["G6"]["status"]
    role = str(verifier.get("role", ""))
    actor = str(verifier.get("actor", "")).strip()
    author_actor = str(verifier.get("author_actor", "")).strip()
    valid_independent_actor = (
        role == "independent_verifier"
        and bool(actor)
        and bool(author_actor)
        and actor.lower() != author_actor.lower()
    )

    if g6_status == "VERIFIED":
        independent_review_status = "PASS" if valid_independent_actor else "PENDING"
    elif g6_status == "FAILED":
        if independent_review_hint == "ESCALATE":
            independent_review_status = "ESCALATE"
        else:
            independent_review_status = "REQUEST_CHANGES"
    elif g6_status == "NOT_APPLICABLE":
        if not policy_or_verifier_modified and docs_only_allowlisted:
            independent_review_status = "NOT_APPLICABLE"
        else:
            independent_review_status = "PENDING"
    else:
        independent_review_status = "PENDING"

    # 7. overall_status (delivery readiness)
    all_gate_statuses = [gates[g]["status"] for g in ALL_GATES]
    if (
        automated_status == "FAILED"
        or infrastructure_status == "FAILED"
        or candidate_status == "FAILED"
        or behaviour_equivalence_status == "FAILED"
        or feature_acceptance_status == "FAILED"
        or any(s == "FAILED" for s in all_gate_statuses)
        or independent_review_status in ("REQUEST_CHANGES", "ESCALATE")
    ):
        overall_status = "BLOCKED"
    elif working_tree_dirty or mode in PARTIAL_MODES or automated_status == "INCOMPLETE":
        overall_status = "INCOMPLETE"
    elif automated_status == "VERIFIED":
        if independent_review_status == "PASS" and valid_independent_actor:
            overall_status = "VERIFIED"
        elif (
            independent_review_status == "NOT_APPLICABLE"
            and g6_status == "NOT_APPLICABLE"
            and not policy_or_verifier_modified
            and docs_only_allowlisted
        ):
            overall_status = "VERIFIED"
        elif independent_review_status == "PENDING" and g6_status == "INCOMPLETE" and role in ("author", "ci"):
            overall_status = "AUTHOR_READY"
        else:
            overall_status = "INCOMPLETE"
    elif automated_status == "LOCAL_VERIFIED":
        if independent_review_status == "PASS" and valid_independent_actor:
            overall_status = "CI_PENDING"
        elif (
            independent_review_status == "NOT_APPLICABLE"
            and g6_status == "NOT_APPLICABLE"
            and not policy_or_verifier_modified
            and docs_only_allowlisted
        ):
            overall_status = "CI_PENDING"
        elif independent_review_status == "PENDING" and g6_status == "INCOMPLETE" and role in ("author", "ci"):
            overall_status = "LOCAL_READY"
        else:
            overall_status = "INCOMPLETE"
    else:
        overall_status = "INCOMPLETE"

    return {
        "infrastructure_status": infrastructure_status,
        "candidate_status": candidate_status,
        "behaviour_equivalence_status": behaviour_equivalence_status,
        "feature_acceptance_status": feature_acceptance_status,
        "automated_status": automated_status,
        "independent_review_status": independent_review_status,
        "overall_status": overall_status,
    }


def check_offline_env_guard(env: Optional[Dict[str, str]] = None) -> List[str]:
    """Fail closed if live/staging/prod credentials or endpoints are present in env."""
    source = os.environ if env is None else env
    violations: List[str] = []

    for key, val in sorted(source.items()):
        if not val:
            continue
        upper_key = key.upper()
        if upper_key in FORBIDDEN_EXACT_ENV_VARS:
            violations.append(f"Forbidden live/prod env var set: {key}")
            continue

        if upper_key in {"AWS_PROFILE", "AWS_ROLE_ARN"} and (
            "prod" in val.lower() or "production" in val.lower()
        ):
            violations.append(f"Forbidden production AWS profile/role in {key}")
            continue

        if any(tok in upper_key for tok in ("URL", "ENDPOINT", "HOST", "URI")):
            low_val = val.lower()
            if any(bad in low_val for bad in FORBIDDEN_URL_HOST_SUBSTRINGS):
                violations.append(f"Forbidden non-offline endpoint detected in {key}")
                continue
            if any(
                scope in upper_key
                for scope in ("AEVO", "EXCHANGE", "VENUE", "DATABASE", "DB", "RPC", "REDIS", "CLICKHOUSE")
            ):
                parsed = urlparse(val if "://" in val else f"http://{val}")
                host = (parsed.hostname or "").lower()
                if host and host not in LOOPBACK_HOSTS and not host.endswith(".local"):
                    violations.append(f"Non-loopback host in {key} ({host}); offline/loopback only")

    return violations


def run_git(repo_dir: Path, args: Sequence[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=check,
    )


def resolve_repo_slug(repo_dir: Path, manifest: Dict[str, Any]) -> str:
    if isinstance(manifest.get("repo"), str) and "/" in manifest["repo"]:
        return manifest["repo"]
    res = run_git(repo_dir, ["config", "--get", "remote.origin.url"])
    url = res.stdout.strip()
    if url:
        m = re.search(r"[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?$", url)
        if m:
            return m.group(1)
    return f"local/{repo_dir.name}"


def _extract_manifest_default_base(manifest: Optional[Dict[str, Any]]) -> Optional[str]:
    """Extract and validate optional `default_base` from `.aevo-verify.json` fail-closed."""
    if not manifest or "default_base" not in manifest:
        return None
    raw = manifest["default_base"]
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        raise GitResolutionError(
            f"Invalid default_base in .aevo-verify.json: {raw!r} "
            "(must be a non-empty git ref string without leading/trailing whitespace)"
        )
    return validate_safe_git_ref(raw, label=".aevo-verify.json default_base")


def _resolve_origin_head_ref(repo_dir: Path) -> Optional[str]:
    """Resolve the repository's remote default branch from refs/remotes/origin/HEAD, if set."""
    sym_res = run_git(repo_dir, ["symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"])
    if sym_res.returncode != 0:
        return None
    target = sym_res.stdout.strip()
    if not target:
        return None
    if target.startswith("refs/remotes/"):
        short_ref = target[len("refs/remotes/") :]
    elif target.startswith("refs/heads/"):
        short_ref = target[len("refs/heads/") :]
    else:
        short_ref = target
    return validate_safe_git_ref(short_ref, label="refs/remotes/origin/HEAD")


def _try_resolve_commit(repo_dir: Path, ref: str) -> Optional[str]:
    res = run_git(repo_dir, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
    sha = res.stdout.strip()
    if res.returncode == 0 and _SHA1_RE.match(sha):
        return sha
    return None


def resolve_base_ref(
    repo_dir: Path,
    base_ref: Optional[str],
    *,
    manifest: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Resolve (base_ref, base_sha) with strict precedence and fail-closed semantics.

    Precedence:
      1. Explicit `--base` ref (must validate and resolve; never falls back)
      2. Optional `default_base` configured in `.aevo-verify.json` (must validate and resolve)
      3. Repository's actual remote default branch (`refs/remotes/origin/HEAD`)
      4. Ordered fallback refs: `origin/main`, `main`, `origin/master`, `master`

    Fails closed with GitResolutionError if no valid base ref can be resolved rather
    than silently falling back to `HEAD~1` or `HEAD`.
    """
    if base_ref is not None:
        ref_clean = validate_safe_git_ref(base_ref, label="--base")
        sha = _try_resolve_commit(repo_dir, ref_clean)
        if sha is None:
            raise GitResolutionError(f"Unable to resolve --base ref {base_ref!r} in {repo_dir}")
        return ref_clean, sha

    configured_base = _extract_manifest_default_base(manifest)
    if configured_base is not None:
        sha = _try_resolve_commit(repo_dir, configured_base)
        if sha is None:
            raise GitResolutionError(
                f"Unable to resolve configured default_base {configured_base!r} from .aevo-verify.json "
                f"in {repo_dir}; fetch the ref or pass --base <ref>"
            )
        return configured_base, sha

    candidates: List[str] = []
    origin_head_ref = _resolve_origin_head_ref(repo_dir)
    if origin_head_ref is not None:
        candidates.append(origin_head_ref)
    for fallback_ref in DEFAULT_BASE_FALLBACK_REFS:
        if fallback_ref not in candidates:
            candidates.append(fallback_ref)

    for ref in candidates:
        sha = _try_resolve_commit(repo_dir, ref)
        if sha is not None:
            return validate_safe_git_ref(ref, label="base_ref"), sha

    tried = ", ".join(candidates)
    raise GitResolutionError(
        f"Unable to determine default base branch in {repo_dir} "
        f"(tried: {tried}; refusing to fall back to HEAD~1/HEAD). "
        "Pass --base <ref> or configure default_base in .aevo-verify.json."
    )


def resolve_git_metadata(
    repo_dir: Path,
    base_ref: Optional[str],
    *,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    inside_res = run_git(repo_dir, ["rev-parse", "--is-inside-work-tree"])
    if inside_res.returncode != 0 or inside_res.stdout.strip().lower() != "true":
        raise GitResolutionError(f"Not a valid git repository: {repo_dir}")

    head_res = run_git(repo_dir, ["rev-parse", "--verify", "HEAD^{commit}"])
    candidate_sha = head_res.stdout.strip()
    if head_res.returncode != 0 or not _SHA1_RE.match(candidate_sha):
        raise GitResolutionError(f"Unable to resolve HEAD commit in git repository: {repo_dir}")

    resolved_base_ref, resolved_base_sha = resolve_base_ref(repo_dir, base_ref, manifest=manifest)

    status_res = run_git(repo_dir, ["status", "--porcelain"])
    dirty_lines = [line for line in status_res.stdout.splitlines() if line.strip()]
    working_tree_dirty = len(dirty_lines) > 0

    diff_names_res = run_git(repo_dir, ["diff", "--name-only", f"{resolved_base_sha}..{candidate_sha}"])
    changed = [line.strip() for line in diff_names_res.stdout.splitlines() if line.strip()]

    # Include dirty/untracked files in changed_files so policy/secret checks cannot be bypassed via uncommitted edits.
    if working_tree_dirty:
        for line in dirty_lines:
            raw_path = line[3:].strip()
            if " -> " in raw_path:
                raw_path = raw_path.split(" -> ", 1)[1].strip()
            if raw_path and raw_path not in changed:
                changed.append(raw_path)

    changed = sorted(set(changed))

    patch_id = ZERO_SHA
    diff_raw = run_git(repo_dir, ["diff", f"{resolved_base_sha}..{candidate_sha}"])
    if diff_raw.returncode == 0 and diff_raw.stdout.strip():
        pid_proc = subprocess.run(
            ["git", "patch-id", "--stable"],
            input=diff_raw.stdout,
            capture_output=True,
            text=True,
        )
        if pid_proc.returncode == 0 and pid_proc.stdout.strip():
            patch_id = pid_proc.stdout.strip().split()[0]

    return {
        "is_git_repo": True,
        "base_ref": resolved_base_ref,
        "base_sha": resolved_base_sha,
        "candidate_sha": candidate_sha,
        "patch_id": patch_id,
        "working_tree_dirty": working_tree_dirty,
        "changed_files": changed,
    }


def scan_diff_for_secrets(repo_dir: Path, base_sha: str, candidate_sha: str, changed_files: Sequence[str]) -> List[str]:
    """Uniform lightweight diff secret scan executed in G0 across all repositories."""
    findings: List[str] = []
    for path in changed_files:
        if match_any_glob(path, FORBIDDEN_SECRET_FILENAMES):
            findings.append(f"Forbidden secret/key filename in diff: {path}")

    if base_sha != ZERO_SHA and candidate_sha != ZERO_SHA:
        diff_res = run_git(repo_dir, ["diff", "--unified=0", f"{base_sha}..{candidate_sha}"])
        current_file = "<unknown>"
        for line in diff_res.stdout.splitlines():
            if line.startswith("+++ b/"):
                current_file = line[6:].strip()
                continue
            if not line.startswith("+") or line.startswith("+++"):
                continue
            added = line[1:]
            for rule_name, pattern in SECRET_PATTERNS:
                if pattern.search(added):
                    findings.append(f"Potential secret ({rule_name}) in {current_file}")
    return findings


def check_symlinks(repo_dir: Path) -> List[str]:
    issues: List[str] = []
    agents_md = repo_dir / "AGENTS.md"
    claude_md = repo_dir / "CLAUDE.md"
    if agents_md.exists():
        if not claude_md.is_symlink():
            issues.append("CLAUDE.md must be a git symlink pointing to AGENTS.md")
        elif os.readlink(claude_md) != "AGENTS.md" or not claude_md.exists():
            issues.append(f"CLAUDE.md symlink target invalid: {os.readlink(claude_md)}")

    agents_skills = repo_dir / ".agents" / "skills"
    claude_skills = repo_dir / ".claude" / "skills"
    if agents_skills.exists():
        if (agents_skills / "aevo-shared").exists():
            issues.append("Forbidden nested .agents/skills/aevo-shared directory detected; use flat .agents/skills/aevo-*")
        if (repo_dir / ".agents" / "skills.json").exists():
            issues.append("Forbidden .agents/skills.json detected; use flat .agents/skills/aevo-*")
        if not claude_skills.is_symlink():
            issues.append(".claude/skills must be a git symlink pointing to ../.agents/skills")
        elif os.readlink(claude_skills).replace("\\", "/") != "../.agents/skills" or not claude_skills.exists():
            issues.append(f".claude/skills symlink target invalid: {os.readlink(claude_skills)}")

    return issues


def check_standards_lockfile(repo_dir: Path) -> List[str]:
    """Self-contained lockfile integrity check for G0 when `.agents/aevo-standards.lock.json` exists."""
    lock_path = repo_dir / ".agents" / "aevo-standards.lock.json"
    if not lock_path.exists():
        return []
    issues: List[str] = []
    repo_resolved = repo_dir.resolve()
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Malformed .agents/aevo-standards.lock.json: {exc}"]

    if not isinstance(lock, dict):
        return ["Lockfile .agents/aevo-standards.lock.json must be a JSON object"]

    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        return ["Lockfile .agents/aevo-standards.lock.json must declare non-empty 'files' checksums"]

    for rel_path, expected_hash in sorted(files.items()):
        if not isinstance(rel_path, str) or not rel_path or rel_path.startswith("/") or "\\" in rel_path:
            issues.append(f"Lockfile invalid path: {rel_path!r}")
            continue
        if any(part in ("", ".", "..") for part in rel_path.split("/")):
            issues.append(f"Lockfile path traversal forbidden: {rel_path!r}")
            continue
        if not isinstance(expected_hash, str) or not _SHA256_RE.match(expected_hash):
            issues.append(f"Lockfile invalid sha256 for {rel_path!r}")
            continue
        full_path = repo_resolved / rel_path
        try:
            resolved = full_path.resolve()
        except OSError as exc:
            issues.append(f"Lockfile path resolution error for {rel_path!r}: {exc}")
            continue
        if not resolved.is_relative_to(repo_resolved):
            issues.append(f"Lockfile path escapes repo: {rel_path!r}")
            continue
        if not full_path.is_file():
            issues.append(f"Lockfile missing synced file: {rel_path}")
            continue
        actual_hash = sha256_file(full_path)
        if actual_hash != expected_hash:
            issues.append(f"Lockfile checksum mismatch: {rel_path}")
    return issues


def load_manifest(repo_dir: Path) -> Dict[str, Any]:
    manifest_path = repo_dir / ".aevo-verify.json"
    if not manifest_path.exists():
        return {}
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(".aevo-verify.json must be a JSON object")
    _extract_manifest_default_base(data)
    return data


def load_feature_maps(repo_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Load feature maps from features/*.json; record parse and schema errors fail-closed."""
    features_dir = repo_dir / "features"
    maps: Dict[str, Dict[str, Any]] = {}
    seen_sources: Dict[str, str] = {}
    errors: List[str] = []
    if not features_dir.is_dir():
        return maps, errors
    for path in sorted(features_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Failed to parse feature map {path.name}: {exc}")
            continue

        if not isinstance(data, dict):
            errors.append(f"Feature map {path.name} must be a JSON object")
            continue

        fid = data.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            errors.append(f"Feature map {path.name} missing valid string feature_id")
            continue

        file_errors: List[str] = []
        if fid in seen_sources:
            file_errors.append(
                f"Duplicate feature_id {fid!r} in {path.name} (already defined in {seen_sources[fid]})"
            )
        else:
            seen_sources[fid] = path.name

        if data.get("offline_only") is not True:
            file_errors.append(f"Feature map {path.name} ({fid}) must set offline_only: true")

        matched_paths = data.get("matched_paths")
        if (
            not isinstance(matched_paths, list)
            or len(matched_paths) == 0
            or not all(isinstance(p, str) and p.strip() for p in matched_paths)
        ):
            file_errors.append(
                f"Feature map {path.name} ({fid}) must declare non-empty matched_paths list of non-empty strings"
            )

        if file_errors:
            errors.extend(file_errors)
            continue

        maps[fid] = data
    return maps, errors


def match_features(feature_maps: Dict[str, Dict[str, Any]], changed_files: Sequence[str]) -> List[str]:
    matched: List[str] = []
    for fid, fmap in sorted(feature_maps.items()):
        globs = fmap.get("matched_paths", [])
        if isinstance(globs, list) and any(match_any_glob(f, globs) for f in changed_files):
            matched.append(fid)
    return matched


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_default_environment_tier(args: argparse.Namespace) -> str:
    explicit = getattr(args, "environment_tier", None)
    if explicit in ENVIRONMENT_TIERS:
        return str(explicit)
    env_override = os.environ.get("AEVO_VERIFY_ENVIRONMENT_TIER", "").strip()
    if env_override in ENVIRONMENT_TIERS:
        return env_override
    if getattr(args, "role", "author") == "ci":
        return "ci_full"
    if os.environ.get("CI", "").strip().lower() in ("1", "true", "yes"):
        return "ci_full"
    return "local_reduced"


def resolve_default_backend(args: argparse.Namespace, manifest: Dict[str, Any]) -> str:
    explicit = getattr(args, "backend", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    manifest_backend = manifest.get("backend")
    if isinstance(manifest_backend, str) and manifest_backend.strip():
        return manifest_backend.strip()
    return DEFAULT_BACKEND


def make_baseline_metadata(plan: Dict[str, Any]) -> Dict[str, str]:
    return {
        "base_ref": str(plan["base_ref"]),
        "base_sha": str(plan["base_sha"]),
        "candidate_sha": str(plan["candidate_sha"]),
    }


def make_baseline_env(plan: Dict[str, Any], coverage_file: Optional[Path] = None) -> Dict[str, str]:
    env = {
        "AEVO_VERIFY_BASE_REF": str(plan["base_ref"]),
        "AEVO_VERIFY_BASE_SHA": str(plan["base_sha"]),
        "AEVO_VERIFY_CANDIDATE_SHA": str(plan["candidate_sha"]),
    }
    if coverage_file is not None:
        env["AEVO_VERIFY_COVERAGE_FILE"] = str(coverage_file)
    return env


class CoverageAggregator:
    """Ingests and merges structured runner coverage disclosures fail-closed."""

    def __init__(self, *, initial_tier: str, default_backend: str) -> None:
        self.environment_tier: str = initial_tier if initial_tier in ENVIRONMENT_TIERS else "local_reduced"
        self.default_backend: str = default_backend or DEFAULT_BACKEND
        self.reported_backends: List[str] = []
        self.executed_targets: List[str] = []
        self.skipped_targets: List[Dict[str, str]] = []
        self.missing_dependencies: List[str] = []
        self.runner_marked_incomplete: bool = False
        self.runner_marked_unsatisfied: bool = False
        self.parse_errors: List[str] = []
        self._seen_executed: set[str] = set()
        self._seen_skipped: set[Tuple[str, str]] = set()
        self._seen_missing: set[str] = set()

    def _add_executed(self, target: str) -> None:
        t = target.strip()
        if t and t not in self._seen_executed:
            self._seen_executed.add(t)
            self.executed_targets.append(t)

    def _add_skipped(self, target: str, reason: str) -> None:
        t = target.strip()
        r = reason.strip()
        if t and r and (t, r) not in self._seen_skipped:
            self._seen_skipped.add((t, r))
            self.skipped_targets.append({"target": t, "reason": r})

    def _add_missing_dep(self, dep: str) -> None:
        d = dep.strip()
        if d and d not in self._seen_missing:
            self._seen_missing.add(d)
            self.missing_dependencies.append(d)

    def _merge_payload(self, payload: Any, source_label: str) -> bool:
        if not isinstance(payload, dict):
            self.parse_errors.append(f"Coverage payload from {source_label} must be a JSON object")
            self.runner_marked_incomplete = True
            return False

        tier = payload.get("environment_tier")
        if tier is not None:
            if tier == "local_reduced":
                # Fail-closed downgrade only; runners may never upgrade local_reduced -> ci_full
                self.environment_tier = "local_reduced"
            elif tier != "ci_full":
                self.parse_errors.append(f"Invalid environment_tier {tier!r} from {source_label}")
                self.runner_marked_incomplete = True

        backend = payload.get("backend")
        if isinstance(backend, str) and backend.strip():
            b = backend.strip()
            if b not in self.reported_backends:
                self.reported_backends.append(b)

        exec_t = payload.get("executed_targets")
        if exec_t is not None:
            if isinstance(exec_t, list):
                for item in exec_t:
                    if isinstance(item, str) and item.strip():
                        self._add_executed(item)
                    else:
                        self.parse_errors.append(f"Invalid executed_targets entry in {source_label}")
                        self.runner_marked_incomplete = True
            else:
                self.parse_errors.append(f"executed_targets must be a list in {source_label}")
                self.runner_marked_incomplete = True

        skip_t = payload.get("skipped_targets")
        if skip_t is not None:
            if isinstance(skip_t, list):
                for item in skip_t:
                    if (
                        isinstance(item, dict)
                        and isinstance(item.get("target"), str)
                        and item["target"].strip()
                        and isinstance(item.get("reason"), str)
                        and item["reason"].strip()
                    ):
                        self._add_skipped(item["target"], item["reason"])
                    else:
                        self.parse_errors.append(f"Invalid skipped_targets entry in {source_label}")
                        self.runner_marked_incomplete = True
            else:
                self.parse_errors.append(f"skipped_targets must be a list in {source_label}")
                self.runner_marked_incomplete = True

        miss_d = payload.get("missing_dependencies")
        if miss_d is not None:
            if isinstance(miss_d, list):
                for item in miss_d:
                    if isinstance(item, str) and item.strip():
                        self._add_missing_dep(item)
                    else:
                        self.parse_errors.append(f"Invalid missing_dependencies entry in {source_label}")
                        self.runner_marked_incomplete = True
            else:
                self.parse_errors.append(f"missing_dependencies must be a list in {source_label}")
                self.runner_marked_incomplete = True

        if "coverage_complete" in payload:
            cov_comp = payload["coverage_complete"]
            if not isinstance(cov_comp, bool):
                self.parse_errors.append(
                    f"coverage_complete must be a boolean in {source_label} (got {type(cov_comp).__name__})"
                )
                self.runner_marked_incomplete = True
            elif cov_comp is False:
                self.runner_marked_incomplete = True

        if "satisfies_full_platform_requirement" in payload:
            sat_full = payload["satisfies_full_platform_requirement"]
            if not isinstance(sat_full, bool):
                self.parse_errors.append(
                    f"satisfies_full_platform_requirement must be a boolean in {source_label} "
                    f"(got {type(sat_full).__name__})"
                )
                self.runner_marked_incomplete = True
                self.runner_marked_unsatisfied = True
            elif sat_full is False:
                self.runner_marked_unsatisfied = True
        return True

    def ingest_command_output(
        self,
        *,
        coverage_file: Optional[Path],
        stdout: str,
        default_target_label: Optional[str],
        exit_code: int,
    ) -> None:
        ingested_any = False

        if coverage_file is not None and coverage_file.is_file():
            try:
                raw = json.loads(coverage_file.read_text(encoding="utf-8"))
                self._merge_payload(raw, f"AEVO_VERIFY_COVERAGE_FILE ({coverage_file.name})")
                ingested_any = True
            except (OSError, json.JSONDecodeError) as exc:
                self.parse_errors.append(f"Malformed AEVO_VERIFY_COVERAGE_FILE JSON: {exc}")
                self.runner_marked_incomplete = True
                ingested_any = True

        for line in stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith(COVERAGE_MARKER_PREFIX):
                json_part = stripped[len(COVERAGE_MARKER_PREFIX) :].strip()
                try:
                    raw = json.loads(json_part)
                    self._merge_payload(raw, "stdout marker")
                    ingested_any = True
                except json.JSONDecodeError as exc:
                    self.parse_errors.append(f"Malformed {COVERAGE_MARKER_PREFIX} JSON: {exc}")
                    self.runner_marked_incomplete = True
                    ingested_any = True

        if not ingested_any and stdout.strip().startswith("{") and stdout.strip().endswith("}"):
            try:
                parsed = json.loads(stdout.strip())
                if isinstance(parsed, dict) and isinstance(parsed.get("aevo_verify_coverage"), dict):
                    self._merge_payload(parsed["aevo_verify_coverage"], "stdout JSON aevo_verify_coverage")
                    ingested_any = True
            except json.JSONDecodeError:
                pass

        if not ingested_any and exit_code == 0 and default_target_label:
            self._add_executed(default_target_label)

    def finalize(
        self,
        *,
        mode: str,
        dry_run: bool,
        working_tree_dirty: bool,
        docs_only_allowlisted: bool,
        gates: Dict[str, Dict[str, Any]],
        check_results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        backend = "+".join(self.reported_backends) if self.reported_backends else self.default_backend
        any_auto_bad = any(gates[g]["status"] in ("FAILED", "INCOMPLETE") for g in AUTOMATED_GATES) or any(
            check_results[k]["status"] in ("FAILED", "INCOMPLETE")
            for k in ("behaviour_equivalence", "feature_acceptance")
        )
        no_targets_for_non_docs = (not docs_only_allowlisted) and len(self.executed_targets) == 0

        coverage_complete = not (
            self.environment_tier != "ci_full"
            or len(self.skipped_targets) > 0
            or len(self.missing_dependencies) > 0
            or self.runner_marked_incomplete
            or len(self.parse_errors) > 0
            or mode in PARTIAL_MODES
            or dry_run
            or working_tree_dirty
            or any_auto_bad
            or no_targets_for_non_docs
        )
        satisfies_full = (
            coverage_complete
            and self.environment_tier == "ci_full"
            and not self.runner_marked_unsatisfied
        )

        return {
            "environment_tier": self.environment_tier,
            "backend": backend,
            "coverage_complete": coverage_complete,
            "satisfies_full_platform_requirement": satisfies_full,
            "executed_targets": list(self.executed_targets),
            "skipped_targets": list(self.skipped_targets),
            "missing_dependencies": list(self.missing_dependencies),
        }


def run_shell_command(
    cmd: str,
    cwd: Path,
    timeout_seconds: int,
    dry_run: bool,
    *,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, int]:
    """Execute a shell command and return (returncode, stdout, stderr, duration_ms)."""
    start = time.monotonic()
    if dry_run:
        return 0, f"[dry-run] {cmd}", "", 0
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        duration_ms = int((time.monotonic() - start) * 1000)
        return proc.returncode, (proc.stdout or ""), (proc.stderr or ""), duration_ms
    except subprocess.TimeoutExpired:
        duration_ms = int((time.monotonic() - start) * 1000)
        return 124, "", f"Command timed out after {timeout_seconds}s: {cmd}", duration_ms


def _parse_step_list(
    raw_items: Any,
    *,
    source_desc: str,
    default_gate: str,
    default_dimension: str,
    default_timeout: int,
    allow_strings: bool,
    require_non_empty: bool,
) -> Tuple[List[ExecStep], List[str]]:
    """Normalize a list of manifest/feature-map command entries fail-closed."""
    steps: List[ExecStep] = []
    errors: List[str] = []

    if not isinstance(raw_items, list):
        return [], [f"{source_desc} must be a list of runnable commands"]

    if require_non_empty and len(raw_items) == 0:
        return [], [f"{source_desc} is declared empty (fail-closed)"]

    for idx, item in enumerate(raw_items):
        if allow_strings and isinstance(item, str):
            if not item.strip():
                errors.append(f"{source_desc}[{idx}] has empty command string")
                continue
            steps.append(
                ExecStep(
                    name=f"{source_desc}[{idx}]",
                    command=item,
                    gate=default_gate,
                    timeout_seconds=default_timeout,
                    dimension=default_dimension,
                )
            )
            continue

        if not isinstance(item, dict):
            errors.append(f"{source_desc}[{idx}] must be an object" + (" or string" if allow_strings else ""))
            continue

        raw_cmd = item.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            errors.append(f"{source_desc}[{idx}] has missing/empty command")
            continue

        raw_name = item.get("name")
        step_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else f"{source_desc}[{idx}]"

        raw_gate = item.get("gate")
        gate = default_gate if (raw_gate is None or raw_gate == "") else str(raw_gate)
        if gate not in AUTOMATED_GATES:
            errors.append(f"{source_desc}[{idx}] declares invalid gate {gate!r}")
            continue

        raw_kind = item.get("kind")
        if raw_kind is None or raw_kind == "":
            dimension = default_dimension
        elif default_dimension != "candidate":
            errors.append(
                f"{source_desc}[{idx}] cannot override kind ({raw_kind!r}) inside {default_dimension}"
            )
            continue
        elif raw_kind == "candidate":
            dimension = "candidate"
        elif raw_kind == "behaviour_equivalence":
            dimension = "behaviour_equivalence"
        elif raw_kind in ("feature_acceptance", "mandatory_invariant"):
            dimension = "feature_acceptance"
        else:
            errors.append(f"{source_desc}[{idx}] declares invalid kind {raw_kind!r}")
            continue

        raw_timeout = item.get("timeout_seconds")
        if isinstance(raw_timeout, int) and not isinstance(raw_timeout, bool) and raw_timeout > 0:
            step_timeout = raw_timeout
        else:
            step_timeout = default_timeout

        steps.append(
            ExecStep(
                name=step_name,
                command=raw_cmd,
                gate=gate,
                timeout_seconds=step_timeout,
                dimension=dimension,
            )
        )

    if require_non_empty and not steps and not errors:
        errors.append(f"{source_desc} has no runnable commands")

    return steps, errors


def _collect_feature_steps(
    feature_maps: Dict[str, Dict[str, Any]],
    feature_ids: Sequence[str],
    default_timeout: int,
) -> Tuple[Dict[str, List[ExecStep]], Dict[str, List[str]], Dict[str, List[str]]]:
    """Collect steps grouped by gate plus per-gate and per-dimension fail-closed errors."""
    gate_steps: Dict[str, List[ExecStep]] = {g: [] for g in AUTOMATED_GATES}
    gate_errors: Dict[str, List[str]] = {g: [] for g in AUTOMATED_GATES}
    dim_errors: Dict[str, List[str]] = {"behaviour_equivalence": [], "feature_acceptance": []}

    for fid in feature_ids:
        fmap = feature_maps.get(fid)
        if not isinstance(fmap, dict):
            gate_errors["G3"].append(f"Impacted feature '{fid}' definition is invalid")
            continue

        v_steps, v_errs = _parse_step_list(
            fmap.get("verification_steps"),
            source_desc=f"feature:{fid}.verification_steps",
            default_gate="G3",
            default_dimension="candidate",
            default_timeout=default_timeout,
            allow_strings=False,
            require_non_empty=True,
        )
        for step in v_steps:
            gate_steps[step.gate].append(step)
        gate_errors["G3"].extend(v_errs)

        if "behaviour_equivalence" in fmap:
            be_steps, be_errs = _parse_step_list(
                fmap["behaviour_equivalence"],
                source_desc=f"feature:{fid}.behaviour_equivalence",
                default_gate="G4",
                default_dimension="behaviour_equivalence",
                default_timeout=default_timeout,
                allow_strings=False,
                require_non_empty=True,
            )
            for step in be_steps:
                gate_steps[step.gate].append(step)
            gate_errors["G4"].extend(be_errs)
            dim_errors["behaviour_equivalence"].extend(be_errs)

        if "feature_acceptance" in fmap:
            fa_steps, fa_errs = _parse_step_list(
                fmap["feature_acceptance"],
                source_desc=f"feature:{fid}.feature_acceptance",
                default_gate="G3",
                default_dimension="feature_acceptance",
                default_timeout=default_timeout,
                allow_strings=False,
                require_non_empty=True,
            )
            for step in fa_steps:
                gate_steps[step.gate].append(step)
            gate_errors["G3"].extend(fa_errs)
            dim_errors["feature_acceptance"].extend(fa_errs)

        if "mandatory_invariants" in fmap:
            mi_steps, mi_errs = _parse_step_list(
                fmap["mandatory_invariants"],
                source_desc=f"feature:{fid}.mandatory_invariants",
                default_gate="G4",
                default_dimension="feature_acceptance",
                default_timeout=default_timeout,
                allow_strings=False,
                require_non_empty=True,
            )
            for step in mi_steps:
                gate_steps[step.gate].append(step)
            gate_errors["G4"].extend(mi_errs)
            dim_errors["feature_acceptance"].extend(mi_errs)

    return gate_steps, gate_errors, dim_errors


def _collect_manifest_steps(
    manifest: Dict[str, Any],
    default_timeout: int,
) -> Tuple[Dict[str, List[ExecStep]], Dict[str, List[str]], Dict[str, List[str]]]:
    gate_steps: Dict[str, List[ExecStep]] = {g: [] for g in AUTOMATED_GATES}
    gate_errors: Dict[str, List[str]] = {g: [] for g in AUTOMATED_GATES}
    dim_errors: Dict[str, List[str]] = {"behaviour_equivalence": [], "feature_acceptance": []}

    manifest_gates = manifest.get("gates", {})
    if isinstance(manifest_gates, dict):
        for g in AUTOMATED_GATES:
            if g in manifest_gates:
                raw = manifest_gates[g]
                if raw == []:
                    continue
                steps, errs = _parse_step_list(
                    raw,
                    source_desc=f"manifest.gates.{g}",
                    default_gate=g,
                    default_dimension="candidate",
                    default_timeout=default_timeout,
                    allow_strings=True,
                    require_non_empty=False,
                )
                for step in steps:
                    gate_steps[step.gate].append(step)
                gate_errors[g].extend(errs)

    if "behaviour_equivalence" in manifest:
        be_steps, be_errs = _parse_step_list(
            manifest["behaviour_equivalence"],
            source_desc="manifest.behaviour_equivalence",
            default_gate="G4",
            default_dimension="behaviour_equivalence",
            default_timeout=default_timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        for step in be_steps:
            gate_steps[step.gate].append(step)
        gate_errors["G4"].extend(be_errs)
        dim_errors["behaviour_equivalence"].extend(be_errs)

    if "feature_acceptance" in manifest:
        fa_steps, fa_errs = _parse_step_list(
            manifest["feature_acceptance"],
            source_desc="manifest.feature_acceptance",
            default_gate="G3",
            default_dimension="feature_acceptance",
            default_timeout=default_timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        for step in fa_steps:
            gate_steps[step.gate].append(step)
        gate_errors["G3"].extend(fa_errs)
        dim_errors["feature_acceptance"].extend(fa_errs)

    if "mandatory_invariants" in manifest:
        mi_steps, mi_errs = _parse_step_list(
            manifest["mandatory_invariants"],
            source_desc="manifest.mandatory_invariants",
            default_gate="G4",
            default_dimension="feature_acceptance",
            default_timeout=default_timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        for step in mi_steps:
            gate_steps[step.gate].append(step)
        gate_errors["G4"].extend(mi_errs)
        dim_errors["feature_acceptance"].extend(mi_errs)

    return gate_steps, gate_errors, dim_errors


def build_plan(repo_dir: Path, base_ref: Optional[str], manifest: Dict[str, Any]) -> Dict[str, Any]:
    git_meta = resolve_git_metadata(repo_dir, base_ref, manifest=manifest)
    changed_files = git_meta["changed_files"]
    policy_mod = is_policy_or_verifier_modified(changed_files)
    docs_only = is_docs_only_allowlisted(changed_files) and not policy_mod
    feature_maps, _fm_errors = load_feature_maps(repo_dir)
    impacted_features = match_features(feature_maps, changed_files)

    manifest_gate_steps, manifest_gate_errors, _ = _collect_manifest_steps(manifest, 300)
    feature_gate_steps, feature_gate_errors, _ = _collect_feature_steps(
        feature_maps, [] if docs_only else impacted_features, 300
    )

    gate_plan: Dict[str, Dict[str, Any]] = {
        "G0": {"required": True, "reason": "Mandatory on every run (env guard, symlinks, lockfile, clean tree, diff secret scan)"},
    }
    for gate in CANDIDATE_GATES:
        m_cmds = manifest_gate_steps.get(gate, [])
        m_errs = manifest_gate_errors.get(gate, [])
        f_cmds = feature_gate_steps.get(gate, [])
        f_errs = feature_gate_errors.get(gate, [])
        if docs_only:
            gate_plan[gate] = {"required": False, "reason": "Docs-only allowlisted diff"}
        elif (m_cmds or m_errs) and (f_cmds or f_errs):
            gate_plan[gate] = {
                "required": True,
                "reason": (
                    f"Configured in .aevo-verify.json ({len(m_cmds)} command(s)) and "
                    f"impacted features: {', '.join(impacted_features)}"
                ),
            }
        elif m_cmds or m_errs:
            gate_plan[gate] = {"required": True, "reason": f"Configured in .aevo-verify.json ({len(m_cmds)} command(s))"}
        elif f_cmds or f_errs:
            gate_plan[gate] = {"required": True, "reason": f"Mapped features impacted: {', '.join(impacted_features)}"}
        elif gate == "G5":
            gate_plan[gate] = {"required": False, "reason": "No benchmark/comparison commands configured for this diff"}
        else:
            gate_plan[gate] = {"required": False, "reason": f"No {gate} commands configured in .aevo-verify.json"}

    if docs_only:
        gate_plan["G6"] = {"required": False, "reason": "All changed files match narrow docs-only allowlist and policy_or_verifier_modified is false"}
    elif policy_mod:
        gate_plan["G6"] = {"required": True, "reason": "policy_or_verifier_modified is true; independent G6 verification is deterministically required"}
    else:
        gate_plan["G6"] = {"required": True, "reason": "Independent adversarial verification required for non-docs changes"}

    comparison = {
        "base_ref": git_meta["base_ref"],
        "base_sha": git_meta["base_sha"],
        "candidate_sha": git_meta["candidate_sha"],
    }

    return {
        "repo": resolve_repo_slug(repo_dir, manifest),
        "base_ref": git_meta["base_ref"],
        "base_sha": git_meta["base_sha"],
        "candidate_sha": git_meta["candidate_sha"],
        "patch_id": git_meta["patch_id"],
        "comparison": comparison,
        "working_tree_dirty": git_meta["working_tree_dirty"],
        "policy_or_verifier_modified": policy_mod,
        "docs_only_allowlisted": docs_only,
        "changed_files": changed_files,
        "impacted_features": impacted_features,
        "gates": gate_plan,
    }


def write_receipt(repo_dir: Path, receipt: Dict[str, Any], dry_run: bool) -> Optional[Path]:
    if dry_run:
        return None
    receipts_dir = repo_dir / ".aevo-verify" / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    short_sha = receipt["candidate_sha"][:10]
    run_id = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = receipts_dir / f"{short_sha}-{receipt['mode']}-{run_id}.json"
    suffix = 1
    while out_path.exists():
        out_path = receipts_dir / f"{short_sha}-{receipt['mode']}-{run_id}-{suffix}.json"
        suffix += 1
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=False)
        fh.write("\n")
    return out_path


def make_receipt_base(
    *,
    plan: Dict[str, Any],
    mode: str,
    role: str,
    actor: str,
    author_actor: Optional[str],
    session_id: Optional[str],
    gates: Dict[str, Dict[str, Any]],
    coverage: Dict[str, Any],
    check_results: Dict[str, Dict[str, Any]],
    independent_review_hint: Optional[str] = None,
) -> Dict[str, Any]:
    verifier: Dict[str, Any] = {
        "role": role,
        "actor": actor,
        "host": socket.gethostname() or "localhost",
    }
    if author_actor:
        verifier["author_actor"] = author_actor
    if session_id:
        verifier["session_id"] = session_id

    statuses = compute_statuses(
        mode=mode,
        working_tree_dirty=bool(plan["working_tree_dirty"]),
        policy_or_verifier_modified=bool(plan["policy_or_verifier_modified"]),
        verifier=verifier,
        gates=gates,
        docs_only_allowlisted=bool(plan["docs_only_allowlisted"]),
        coverage=coverage,
        check_results=check_results,
        independent_review_hint=independent_review_hint,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "repo": plan["repo"],
        "base_ref": plan["base_ref"],
        "base_sha": plan["base_sha"],
        "candidate_sha": plan["candidate_sha"],
        "patch_id": plan["patch_id"],
        "comparison": make_baseline_metadata(plan),
        "working_tree_dirty": bool(plan["working_tree_dirty"]),
        "policy_or_verifier_modified": bool(plan["policy_or_verifier_modified"]),
        "changed_files": list(plan["changed_files"]),
        "mode": mode,
        "infrastructure_status": statuses["infrastructure_status"],
        "candidate_status": statuses["candidate_status"],
        "behaviour_equivalence_status": statuses["behaviour_equivalence_status"],
        "feature_acceptance_status": statuses["feature_acceptance_status"],
        "automated_status": statuses["automated_status"],
        "independent_review_status": statuses["independent_review_status"],
        "overall_status": statuses["overall_status"],
        "coverage": coverage,
        "check_results": check_results,
        "verifier": verifier,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gates": gates,
    }


class DimensionTracker:
    """Tracks execution results for behaviour_equivalence and feature_acceptance separately."""

    def __init__(self, baseline: Dict[str, str], initial_errors: Optional[Dict[str, List[str]]] = None) -> None:
        self.baseline = baseline
        self.records: Dict[str, List[Dict[str, Any]]] = {
            "behaviour_equivalence": [],
            "feature_acceptance": [],
        }
        self.durations: Dict[str, int] = {
            "behaviour_equivalence": 0,
            "feature_acceptance": 0,
        }
        self.errors: Dict[str, List[str]] = {
            "behaviour_equivalence": list((initial_errors or {}).get("behaviour_equivalence", [])),
            "feature_acceptance": list((initial_errors or {}).get("feature_acceptance", [])),
        }
        self.dry_run_pending: Dict[str, bool] = {
            "behaviour_equivalence": False,
            "feature_acceptance": False,
        }

    def note_dry_run(self, dimension: str) -> None:
        if dimension in self.dry_run_pending:
            self.dry_run_pending[dimension] = True

    def record_execution(self, dimension: str, rendered_cmd: str, exit_code: int, duration_ms: int) -> None:
        if dimension not in self.records:
            return
        self.records[dimension].append({"cmd": rendered_cmd, "exit_code": exit_code})
        self.durations[dimension] += duration_ms
        if exit_code != 0:
            self.errors[dimension].append(f"Command failed: {rendered_cmd} (exit {exit_code})")

    def build_check_results(self, *, not_applicable_reasons: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, Any]]:
        defaults = {
            "behaviour_equivalence": "No behaviour equivalence checks configured for this diff",
            "feature_acceptance": "No feature acceptance or mandatory invariant checks configured for this diff",
        }
        if not_applicable_reasons:
            defaults.update(not_applicable_reasons)

        results: Dict[str, Dict[str, Any]] = {}
        for dim in ("behaviour_equivalence", "feature_acceptance"):
            errs = self.errors[dim]
            cmds = self.records[dim]
            dur = self.durations[dim]
            if errs:
                results[dim] = {
                    "status": "FAILED",
                    "reason": "; ".join(errs),
                    "commands": cmds,
                    "duration_ms": dur,
                    "evidence": [],
                    "baseline": dict(self.baseline),
                }
            elif self.dry_run_pending[dim]:
                results[dim] = {
                    "status": "INCOMPLETE",
                    "reason": "dry-run: command not executed",
                    "baseline": dict(self.baseline),
                }
            elif not cmds:
                results[dim] = {
                    "status": "NOT_APPLICABLE",
                    "reason": defaults[dim],
                    "baseline": dict(self.baseline),
                }
            else:
                results[dim] = {
                    "status": "VERIFIED",
                    "commands": cmds,
                    "duration_ms": dur,
                    "evidence": [],
                    "baseline": dict(self.baseline),
                }
        return results


def execute_g0(
    repo_dir: Path,
    plan: Dict[str, Any],
    timeout: int,
    dry_run: bool,
    *,
    extra_steps: Sequence[ExecStep] = (),
    extra_errors: Sequence[str] = (),
    coverage_agg: CoverageAggregator,
    cov_tmp_dir: Path,
    dim_tracker: Optional[DimensionTracker] = None,
) -> Dict[str, Any]:
    start = time.monotonic()
    baseline = make_baseline_metadata(plan)
    env_violations = check_offline_env_guard()
    symlink_issues = check_symlinks(repo_dir)
    lockfile_issues = check_standards_lockfile(repo_dir)
    secret_findings = scan_diff_for_secrets(repo_dir, plan["base_sha"], plan["candidate_sha"], plan["changed_files"])

    commands: List[Dict[str, Any]] = [
        {"cmd": "aevo-verify internal: offline_env_guard + symlink_check + lockfile_check + diff_secret_scan", "exit_code": 0}
    ]
    failures: List[str] = []
    failures.extend(env_violations)
    failures.extend(symlink_issues)
    failures.extend(lockfile_issues)
    failures.extend(secret_findings)
    failures.extend(extra_errors)

    if failures:
        commands[0]["exit_code"] = 1

    skipped_for_dry_run = False
    if not env_violations and extra_steps:
        if dry_run:
            skipped_for_dry_run = True
            if dim_tracker is not None:
                for step in extra_steps:
                    dim_tracker.note_dry_run(step.dimension)
        else:
            prev_parse_err_count = len(coverage_agg.parse_errors)
            for idx, step in enumerate(extra_steps):
                rendered = render_command_template(
                    step.command,
                    base_ref=plan["base_ref"],
                    base_sha=plan["base_sha"],
                    candidate_sha=plan["candidate_sha"],
                )
                cov_file = cov_tmp_dir / f"cov-G0-{idx}.json"
                extra_env = make_baseline_env(plan, coverage_file=cov_file)
                rc, stdout, _stderr, dur = run_shell_command(
                    rendered,
                    repo_dir,
                    step.timeout_seconds or timeout,
                    False,
                    extra_env=extra_env,
                )
                commands.append({"cmd": rendered, "exit_code": rc})
                if dim_tracker is not None:
                    dim_tracker.record_execution(step.dimension, rendered, rc, dur)
                coverage_agg.ingest_command_output(
                    coverage_file=cov_file,
                    stdout=stdout,
                    default_target_label=None,
                    exit_code=rc,
                )
                if rc != 0:
                    failures.append(f"G0 command failed (exit {rc}): {rendered}")
            new_parse_errors = coverage_agg.parse_errors[prev_parse_err_count:]
            if new_parse_errors:
                failures.extend(new_parse_errors)

    duration_ms = int((time.monotonic() - start) * 1000)
    if failures:
        return {
            "status": "FAILED",
            "reason": "; ".join(failures),
            "commands": commands,
            "duration_ms": duration_ms,
            "evidence": [],
            "baseline": baseline,
        }
    if skipped_for_dry_run:
        return {
            "status": "INCOMPLETE",
            "reason": "dry-run: command not executed",
            "duration_ms": duration_ms,
            "evidence": [],
            "baseline": baseline,
        }
    return {
        "status": "VERIFIED",
        "commands": commands,
        "duration_ms": duration_ms,
        "evidence": [],
        "baseline": baseline,
    }


def execute_gate_steps(
    gate_name: str,
    steps: Sequence[ExecStep],
    repo_dir: Path,
    plan: Dict[str, Any],
    timeout: int,
    dry_run: bool,
    *,
    coverage_agg: CoverageAggregator,
    cov_tmp_dir: Path,
    dim_tracker: Optional[DimensionTracker] = None,
    not_applicable_reason: Optional[str] = None,
    pre_errors: Sequence[str] = (),
) -> Dict[str, Any]:
    baseline = make_baseline_metadata(plan)

    if pre_errors and not steps:
        return {
            "status": "FAILED",
            "reason": "; ".join(pre_errors),
            "commands": [],
            "duration_ms": 0,
            "evidence": [],
            "baseline": baseline,
        }

    if not steps:
        return {
            "status": "NOT_APPLICABLE",
            "reason": not_applicable_reason or f"No {gate_name} commands configured",
            "baseline": baseline,
        }

    if dry_run:
        if dim_tracker is not None:
            for step in steps:
                dim_tracker.note_dry_run(step.dimension)
        if pre_errors:
            return {
                "status": "FAILED",
                "reason": "; ".join(pre_errors),
                "commands": [],
                "duration_ms": 0,
                "evidence": [],
                "baseline": baseline,
            }
        return {
            "status": "INCOMPLETE",
            "reason": "dry-run: command not executed",
            "baseline": baseline,
        }

    records: List[Dict[str, Any]] = []
    total_ms = 0
    failure_reasons: List[str] = list(pre_errors)
    prev_parse_err_count = len(coverage_agg.parse_errors)
    for idx, step in enumerate(steps):
        rendered = render_command_template(
            step.command,
            base_ref=plan["base_ref"],
            base_sha=plan["base_sha"],
            candidate_sha=plan["candidate_sha"],
        )
        cov_file = cov_tmp_dir / f"cov-{gate_name}-{idx}.json"
        extra_env = make_baseline_env(plan, coverage_file=cov_file)
        rc, stdout, _stderr, dur = run_shell_command(
            rendered,
            repo_dir,
            step.timeout_seconds or timeout,
            False,
            extra_env=extra_env,
        )
        total_ms += dur
        records.append({"cmd": rendered, "exit_code": rc})
        if dim_tracker is not None:
            dim_tracker.record_execution(step.dimension, rendered, rc, dur)
        coverage_agg.ingest_command_output(
            coverage_file=cov_file,
            stdout=stdout,
            default_target_label=f"{gate_name}:{step.name}",
            exit_code=rc,
        )
        if rc != 0:
            failure_reasons.append(f"Command failed: {rendered} (exit {rc})")

    new_parse_errors = coverage_agg.parse_errors[prev_parse_err_count:]
    if new_parse_errors:
        failure_reasons.extend(new_parse_errors)

    if failure_reasons:
        return {
            "status": "FAILED",
            "reason": "; ".join(failure_reasons),
            "commands": records,
            "duration_ms": total_ms,
            "evidence": [],
            "baseline": baseline,
        }
    return {
        "status": "VERIFIED",
        "commands": records,
        "duration_ms": total_ms,
        "evidence": [],
        "baseline": baseline,
    }


def cmd_doctor(args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    plan = build_plan(repo_dir, args.base, manifest)
    baseline = make_baseline_metadata(plan)
    _, fm_parse_errors = load_feature_maps(repo_dir)
    manifest_gate_steps, manifest_gate_errors, _ = _collect_manifest_steps(manifest, args.timeout)
    coverage_agg = CoverageAggregator(
        initial_tier=resolve_default_environment_tier(args),
        default_backend=resolve_default_backend(args, manifest),
    )

    with tempfile.TemporaryDirectory(prefix="aevo-verify-cov-") as cov_tmp:
        g0 = execute_g0(
            repo_dir,
            plan,
            args.timeout,
            args.dry_run,
            extra_steps=manifest_gate_steps["G0"],
            extra_errors=list(fm_parse_errors) + list(manifest_gate_errors["G0"]),
            coverage_agg=coverage_agg,
            cov_tmp_dir=Path(cov_tmp),
        )

    gates: Dict[str, Dict[str, Any]] = {"G0": g0}
    for g in ("G1", "G2", "G3", "G4", "G5", "G6"):
        gates[g] = {"status": "INCOMPLETE", "reason": "Not executed in partial doctor mode", "baseline": baseline}

    check_results = {
        "behaviour_equivalence": {
            "status": "INCOMPLETE",
            "reason": "Not executed in partial doctor mode",
            "baseline": baseline,
        },
        "feature_acceptance": {
            "status": "INCOMPLETE",
            "reason": "Not executed in partial doctor mode",
            "baseline": baseline,
        },
    }
    coverage = coverage_agg.finalize(
        mode="doctor",
        dry_run=args.dry_run,
        working_tree_dirty=bool(plan["working_tree_dirty"]),
        docs_only_allowlisted=bool(plan["docs_only_allowlisted"]),
        gates=gates,
        check_results=check_results,
    )

    receipt = make_receipt_base(
        plan=plan,
        mode="doctor",
        role=args.role,
        actor=args.actor,
        author_actor=args.author_actor,
        session_id=args.session_id,
        gates=gates,
        coverage=coverage,
        check_results=check_results,
    )
    out_path = write_receipt(repo_dir, receipt, args.dry_run)
    payload = {
        "command": "doctor",
        "dry_run": args.dry_run,
        "python_version": sys.version.split()[0],
        "manifest_present": (repo_dir / ".aevo-verify.json").exists(),
        "receipt_path": str(out_path) if out_path else None,
        "receipt": receipt,
    }
    return (0 if g0["status"] == "VERIFIED" else 1), payload


def cmd_plan(args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    plan = build_plan(repo_dir, args.base, manifest)
    plan["dry_run"] = args.dry_run
    return 0, plan


def cmd_changed_or_all(mode: str, args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    plan = build_plan(repo_dir, args.base, manifest)
    baseline = make_baseline_metadata(plan)
    feature_maps, fm_parse_errors = load_feature_maps(repo_dir)
    if mode == "all":
        selected_features = sorted(feature_maps.keys())
    elif plan["docs_only_allowlisted"]:
        selected_features = []
    else:
        selected_features = list(plan["impacted_features"])

    manifest_gate_steps, manifest_gate_errors, manifest_dim_errors = _collect_manifest_steps(manifest, args.timeout)
    feature_gate_steps, feature_gate_errors, feature_dim_errors = _collect_feature_steps(
        feature_maps, selected_features, args.timeout
    )

    combined_dim_errors = {
        "behaviour_equivalence": manifest_dim_errors["behaviour_equivalence"] + feature_dim_errors["behaviour_equivalence"],
        "feature_acceptance": manifest_dim_errors["feature_acceptance"] + feature_dim_errors["feature_acceptance"],
    }
    dim_tracker = DimensionTracker(baseline, initial_errors=combined_dim_errors)
    coverage_agg = CoverageAggregator(
        initial_tier=resolve_default_environment_tier(args),
        default_backend=resolve_default_backend(args, manifest),
    )

    gates: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="aevo-verify-cov-") as cov_tmp:
        cov_tmp_path = Path(cov_tmp)
        g0_steps = list(manifest_gate_steps["G0"]) + list(feature_gate_steps["G0"])
        g0_errors = list(fm_parse_errors) + list(manifest_gate_errors["G0"]) + list(feature_gate_errors["G0"])
        gates["G0"] = execute_g0(
            repo_dir,
            plan,
            args.timeout,
            args.dry_run,
            extra_steps=g0_steps,
            extra_errors=g0_errors,
            coverage_agg=coverage_agg,
            cov_tmp_dir=cov_tmp_path,
            dim_tracker=dim_tracker,
        )

        for g in CANDIDATE_GATES:
            if mode == "changed" and plan["docs_only_allowlisted"]:
                gates[g] = {"status": "NOT_APPLICABLE", "reason": "Docs-only allowlisted diff", "baseline": baseline}
            else:
                combined_steps = list(manifest_gate_steps[g]) + list(feature_gate_steps[g])
                combined_errors = list(manifest_gate_errors[g]) + list(feature_gate_errors[g])
                gates[g] = execute_gate_steps(
                    g,
                    combined_steps,
                    repo_dir,
                    plan,
                    args.timeout,
                    args.dry_run,
                    coverage_agg=coverage_agg,
                    cov_tmp_dir=cov_tmp_path,
                    dim_tracker=dim_tracker,
                    not_applicable_reason=plan["gates"][g]["reason"],
                    pre_errors=combined_errors,
                )

    # Under --dry-run, never allow G0/automated_status/overall_status to reach VERIFIED or ready states.
    if args.dry_run and gates["G0"]["status"] == "VERIFIED":
        gates["G0"] = {
            "status": "INCOMPLETE",
            "reason": "dry-run: command not executed",
            "baseline": baseline,
        }

    # G6 determination
    independent_review_hint: Optional[str] = None
    if plan["docs_only_allowlisted"] and not plan["policy_or_verifier_modified"]:
        gates["G6"] = {
            "status": "NOT_APPLICABLE",
            "reason": "All changed files match narrow docs-only allowlist and policy_or_verifier_modified is false",
            "baseline": baseline,
        }
    elif args.g6_verdict == "pass":
        if (
            args.role != "independent_verifier"
            or not args.author_actor
            or args.actor.strip().lower() == args.author_actor.strip().lower()
        ):
            gates["G6"] = {
                "status": "FAILED",
                "reason": "G6 pass rejected: requires --role independent_verifier with actor != author_actor",
                "baseline": baseline,
            }
            independent_review_hint = "REQUEST_CHANGES"
        elif args.dry_run:
            gates["G6"] = {
                "status": "INCOMPLETE",
                "reason": "dry-run: command not executed",
                "baseline": baseline,
            }
        else:
            evidence: List[Dict[str, str]] = []
            if args.g6_evidence:
                ev_path = Path(args.g6_evidence)
                if ev_path.is_file():
                    evidence.append({"path": str(ev_path), "sha256": sha256_file(ev_path)})
            gates["G6"] = {
                "status": "VERIFIED",
                "commands": [{"cmd": "independent-adversarial-review", "exit_code": 0}],
                "duration_ms": 0,
                "evidence": evidence,
                "baseline": baseline,
            }
    elif args.g6_verdict in ("fail", "request_changes"):
        gates["G6"] = {
            "status": "FAILED",
            "reason": "Independent adversarial verifier reported blocking findings",
            "baseline": baseline,
        }
        independent_review_hint = "REQUEST_CHANGES"
    elif args.g6_verdict == "escalate":
        gates["G6"] = {
            "status": "FAILED",
            "reason": "Independent adversarial verifier escalated change for CTO/human review",
            "baseline": baseline,
        }
        independent_review_hint = "ESCALATE"
    else:
        gates["G6"] = {
            "status": "INCOMPLETE",
            "reason": "Awaiting independent verifier G6 run",
            "baseline": baseline,
        }

    if mode == "changed" and plan["docs_only_allowlisted"]:
        check_results = {
            "behaviour_equivalence": {
                "status": "NOT_APPLICABLE",
                "reason": "Docs-only allowlisted diff",
                "baseline": baseline,
            },
            "feature_acceptance": {
                "status": "NOT_APPLICABLE",
                "reason": "Docs-only allowlisted diff",
                "baseline": baseline,
            },
        }
    else:
        check_results = dim_tracker.build_check_results()

    coverage = coverage_agg.finalize(
        mode=mode,
        dry_run=args.dry_run,
        working_tree_dirty=bool(plan["working_tree_dirty"]),
        docs_only_allowlisted=bool(plan["docs_only_allowlisted"]),
        gates=gates,
        check_results=check_results,
    )

    receipt = make_receipt_base(
        plan=plan,
        mode=mode,
        role=args.role,
        actor=args.actor,
        author_actor=args.author_actor,
        session_id=args.session_id,
        gates=gates,
        coverage=coverage,
        check_results=check_results,
        independent_review_hint=independent_review_hint,
    )
    out_path = write_receipt(repo_dir, receipt, args.dry_run)
    payload = {
        "command": mode,
        "dry_run": args.dry_run,
        "receipt_path": str(out_path) if out_path else None,
        "receipt": receipt,
    }
    if args.dry_run:
        rc = 1 if receipt["overall_status"] == "BLOCKED" else 0
    else:
        rc = 1 if (receipt["overall_status"] in ("BLOCKED", "INCOMPLETE") or receipt["working_tree_dirty"]) else 0
    return rc, payload


def cmd_feature(args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    plan = build_plan(repo_dir, args.base, manifest)
    baseline = make_baseline_metadata(plan)
    feature_maps, fm_parse_errors = load_feature_maps(repo_dir)
    fid = args.feature_id
    fmap = feature_maps.get(fid)
    manifest_features = manifest.get("features", {}) if isinstance(manifest.get("features"), dict) else {}

    coverage_agg = CoverageAggregator(
        initial_tier=resolve_default_environment_tier(args),
        default_backend=resolve_default_backend(args, manifest),
    )

    manifest_gate_steps, manifest_gate_errors, _ = _collect_manifest_steps(manifest, args.timeout)
    gates: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="aevo-verify-cov-") as cov_tmp:
        cov_tmp_path = Path(cov_tmp)
        gates["G0"] = execute_g0(
            repo_dir,
            plan,
            args.timeout,
            args.dry_run,
            extra_steps=manifest_gate_steps["G0"],
            extra_errors=list(fm_parse_errors) + list(manifest_gate_errors["G0"]),
            coverage_agg=coverage_agg,
            cov_tmp_dir=cov_tmp_path,
        )
        for g in ("G1", "G2", "G4", "G5", "G6"):
            gates[g] = {
                "status": "INCOMPLETE",
                "reason": f"Not executed in partial feature mode ({fid})",
                "baseline": baseline,
            }

        if fmap is not None:
            feat_steps_by_gate, feat_errors_by_gate, feat_dim_errors = _collect_feature_steps(
                feature_maps, [fid], args.timeout
            )
            dim_tracker = DimensionTracker(baseline, initial_errors=feat_dim_errors)
            all_steps: List[ExecStep] = []
            all_errors: List[str] = []
            for g in AUTOMATED_GATES:
                all_steps.extend(feat_steps_by_gate[g])
                all_errors.extend(feat_errors_by_gate[g])
            gates["G3"] = execute_gate_steps(
                "G3",
                all_steps,
                repo_dir,
                plan,
                args.timeout,
                args.dry_run,
                coverage_agg=coverage_agg,
                cov_tmp_dir=cov_tmp_path,
                dim_tracker=dim_tracker,
                pre_errors=all_errors,
            )
            check_results = dim_tracker.build_check_results()
        elif fid in manifest_features:
            dim_tracker = DimensionTracker(baseline)
            m_steps, m_errs = _parse_step_list(
                manifest_features[fid],
                source_desc=f"manifest.features.{fid}",
                default_gate="G3",
                default_dimension="candidate",
                default_timeout=args.timeout,
                allow_strings=True,
                require_non_empty=True,
            )
            gates["G3"] = execute_gate_steps(
                "G3",
                m_steps,
                repo_dir,
                plan,
                args.timeout,
                args.dry_run,
                coverage_agg=coverage_agg,
                cov_tmp_dir=cov_tmp_path,
                dim_tracker=dim_tracker,
                pre_errors=m_errs,
            )
            check_results = dim_tracker.build_check_results()
        else:
            gates["G3"] = {
                "status": "FAILED",
                "reason": f"Unknown feature_id '{fid}' (not found in features/ or .aevo-verify.json)",
                "baseline": baseline,
            }
            check_results = {
                "behaviour_equivalence": {
                    "status": "INCOMPLETE",
                    "reason": f"Unknown feature_id '{fid}'",
                    "baseline": baseline,
                },
                "feature_acceptance": {
                    "status": "FAILED",
                    "reason": f"Unknown feature_id '{fid}'",
                    "commands": [],
                    "duration_ms": 0,
                    "evidence": [],
                    "baseline": baseline,
                },
            }

    coverage = coverage_agg.finalize(
        mode="feature",
        dry_run=args.dry_run,
        working_tree_dirty=bool(plan["working_tree_dirty"]),
        docs_only_allowlisted=bool(plan["docs_only_allowlisted"]),
        gates=gates,
        check_results=check_results,
    )
    receipt = make_receipt_base(
        plan=plan,
        mode="feature",
        role=args.role,
        actor=args.actor,
        author_actor=args.author_actor,
        session_id=args.session_id,
        gates=gates,
        coverage=coverage,
        check_results=check_results,
    )
    out_path = write_receipt(repo_dir, receipt, args.dry_run)
    payload = {
        "command": "feature",
        "feature_id": fid,
        "dry_run": args.dry_run,
        "receipt_path": str(out_path) if out_path else None,
        "receipt": receipt,
    }
    return (1 if receipt["overall_status"] == "BLOCKED" else 0), payload


def cmd_targeted(
    mode: str,
    target_gate: str,
    manifest_key: str,
    args: argparse.Namespace,
    repo_dir: Path,
    manifest: Dict[str, Any],
) -> Tuple[int, Dict[str, Any]]:
    plan = build_plan(repo_dir, args.base, manifest)
    baseline = make_baseline_metadata(plan)
    _, fm_parse_errors = load_feature_maps(repo_dir)
    manifest_gate_steps, manifest_gate_errors, manifest_dim_errors = _collect_manifest_steps(manifest, args.timeout)
    coverage_agg = CoverageAggregator(
        initial_tier=resolve_default_environment_tier(args),
        default_backend=resolve_default_backend(args, manifest),
    )

    default_dim = "feature_acceptance" if mode == "invariants" else "behaviour_equivalence"
    raw_cmds = manifest.get(manifest_key)
    extra_steps: List[ExecStep] = []
    pre_errors: List[str] = []

    if raw_cmds is not None:
        s, e = _parse_step_list(
            raw_cmds,
            source_desc=f"manifest.{manifest_key}",
            default_gate=target_gate,
            default_dimension=default_dim,
            default_timeout=args.timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        extra_steps.extend(s)
        pre_errors.extend(e)
    elif mode == "invariants" and "mandatory_invariants" in manifest:
        s, e = _parse_step_list(
            manifest["mandatory_invariants"],
            source_desc="manifest.mandatory_invariants",
            default_gate=target_gate,
            default_dimension="feature_acceptance",
            default_timeout=args.timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        extra_steps.extend(s)
        pre_errors.extend(e)
    elif mode == "compare" and "behaviour_equivalence" in manifest:
        s, e = _parse_step_list(
            manifest["behaviour_equivalence"],
            source_desc="manifest.behaviour_equivalence",
            default_gate=target_gate,
            default_dimension="behaviour_equivalence",
            default_timeout=args.timeout,
            allow_strings=True,
            require_non_empty=True,
        )
        extra_steps.extend(s)
        pre_errors.extend(e)
    elif isinstance(manifest.get("gates"), dict) and manifest["gates"].get(target_gate):
        s, e = _parse_step_list(
            manifest["gates"][target_gate],
            source_desc=f"manifest.gates.{target_gate}",
            default_gate=target_gate,
            default_dimension=default_dim,
            default_timeout=args.timeout,
            allow_strings=True,
            require_non_empty=False,
        )
        extra_steps.extend(s)
        pre_errors.extend(e)

    dim_init_errors = {default_dim: list(pre_errors)} if pre_errors else {}
    dim_tracker = DimensionTracker(baseline, initial_errors=dim_init_errors)

    with tempfile.TemporaryDirectory(prefix="aevo-verify-cov-") as cov_tmp:
        cov_tmp_path = Path(cov_tmp)
        g0 = execute_g0(
            repo_dir,
            plan,
            args.timeout,
            args.dry_run,
            extra_steps=manifest_gate_steps["G0"],
            extra_errors=list(fm_parse_errors) + list(manifest_gate_errors["G0"]),
            coverage_agg=coverage_agg,
            cov_tmp_dir=cov_tmp_path,
        )
        gates: Dict[str, Dict[str, Any]] = {"G0": g0}
        for g in ("G1", "G2", "G3", "G4", "G5", "G6"):
            gates[g] = {
                "status": "INCOMPLETE",
                "reason": f"Not executed in partial {mode} mode",
                "baseline": baseline,
            }

        gates[target_gate] = execute_gate_steps(
            target_gate,
            extra_steps,
            repo_dir,
            plan,
            args.timeout,
            args.dry_run,
            coverage_agg=coverage_agg,
            cov_tmp_dir=cov_tmp_path,
            dim_tracker=dim_tracker,
            not_applicable_reason=f"No {mode} commands configured in .aevo-verify.json",
            pre_errors=pre_errors,
        )

    other_dim = "behaviour_equivalence" if default_dim == "feature_acceptance" else "feature_acceptance"
    check_results = dim_tracker.build_check_results()
    check_results[other_dim] = {
        "status": "INCOMPLETE",
        "reason": f"Not executed in partial {mode} mode",
        "baseline": baseline,
    }
    coverage = coverage_agg.finalize(
        mode=mode,
        dry_run=args.dry_run,
        working_tree_dirty=bool(plan["working_tree_dirty"]),
        docs_only_allowlisted=bool(plan["docs_only_allowlisted"]),
        gates=gates,
        check_results=check_results,
    )

    receipt = make_receipt_base(
        plan=plan,
        mode=mode,
        role=args.role,
        actor=args.actor,
        author_actor=args.author_actor,
        session_id=args.session_id,
        gates=gates,
        coverage=coverage,
        check_results=check_results,
    )
    out_path = write_receipt(repo_dir, receipt, args.dry_run)
    payload = {
        "command": mode,
        "dry_run": args.dry_run,
        "receipt_path": str(out_path) if out_path else None,
        "receipt": receipt,
    }
    return (1 if receipt["overall_status"] == "BLOCKED" else 0), payload


def cmd_evidence(args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    git_meta = resolve_git_metadata(repo_dir, args.base, manifest=manifest)
    receipts_dir = repo_dir / ".aevo-verify" / "receipts"
    items: List[Dict[str, Any]] = []
    if receipts_dir.is_dir():
        for path in sorted(receipts_dir.glob("*.json")):
            try:
                with path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                items.append(
                    {
                        "path": str(path.relative_to(repo_dir)),
                        "sha256": sha256_file(path),
                        "mode": data.get("mode"),
                        "base_ref": data.get("base_ref"),
                        "base_sha": data.get("base_sha"),
                        "candidate_sha": data.get("candidate_sha"),
                        "matches_head": data.get("candidate_sha") == git_meta["candidate_sha"],
                        "automated_status": data.get("automated_status"),
                        "overall_status": data.get("overall_status"),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue
    return 0, {
        "command": "evidence",
        "repo": resolve_repo_slug(repo_dir, manifest),
        "head_sha": git_meta["candidate_sha"],
        "receipts": items,
    }


def cmd_cleanup(args: argparse.Namespace, repo_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    tmp_dir = repo_dir / ".aevo-verify" / "tmp"
    receipts_dir = repo_dir / ".aevo-verify" / "receipts"
    before_receipts = sorted(p.name for p in receipts_dir.glob("*.json")) if receipts_dir.is_dir() else []

    cleaned: List[str] = []
    if tmp_dir.is_dir():
        if not args.dry_run:
            shutil.rmtree(tmp_dir)
        cleaned.append(str(tmp_dir.relative_to(repo_dir)))

    if args.base is not None:
        validate_safe_git_ref(args.base, label="--base")
    else:
        _extract_manifest_default_base(manifest)

    baseline_env: Optional[Dict[str, str]] = None
    git_meta: Optional[Dict[str, Any]] = None
    try:
        git_meta = resolve_git_metadata(repo_dir, args.base, manifest=manifest)
        baseline_env = make_baseline_env(git_meta)
    except GitResolutionError:
        git_meta = None

    cleanup_cmds = manifest.get("cleanup", [])
    cmd_records: List[Dict[str, Any]] = []
    rc_total = 0
    if isinstance(cleanup_cmds, list):
        for cmd in cleanup_cmds:
            rendered = str(cmd)
            if git_meta is not None:
                rendered = render_command_template(
                    rendered,
                    base_ref=git_meta["base_ref"],
                    base_sha=git_meta["base_sha"],
                    candidate_sha=git_meta["candidate_sha"],
                )
            rc, _out, _err, _dur = run_shell_command(
                rendered, repo_dir, args.timeout, args.dry_run, extra_env=baseline_env
            )
            cmd_records.append({"cmd": rendered, "exit_code": rc})
            if rc != 0:
                rc_total = 1

    after_receipts = sorted(p.name for p in receipts_dir.glob("*.json")) if receipts_dir.is_dir() else []
    receipts_preserved = before_receipts == after_receipts
    if not receipts_preserved:
        rc_total = 1

    return rc_total, {
        "command": "cleanup",
        "dry_run": args.dry_run,
        "cleaned_paths": cleaned,
        "commands": cmd_records,
        "receipts_preserved": receipts_preserved,
        "receipt_count": len(after_receipts),
    }


def _add_common_flags(p: argparse.ArgumentParser, *, with_defaults: bool) -> None:
    def _d(val: Any) -> Any:
        return val if with_defaults else argparse.SUPPRESS

    p.add_argument(
        "--dry-run",
        action="store_true",
        default=_d(False),
        help="Plan and print actions without mutating state or executing shell commands",
    )
    p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=_d(False),
        help="Emit machine-readable JSON output",
    )
    p.add_argument(
        "--repo-dir",
        default=_d("."),
        help="Target repository directory (default: current directory)",
    )
    p.add_argument(
        "--base",
        default=_d(None),
        help=(
            "Base git ref/SHA for diff comparison "
            "(default: .aevo-verify.json default_base, refs/remotes/origin/HEAD, "
            "origin/main, main, origin/master, master; fails closed if none resolve)"
        ),
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=_d(300),
        help="Per-command timeout in seconds (default: 300)",
    )
    p.add_argument(
        "--role",
        choices=("author", "independent_verifier", "ci"),
        default=_d("author"),
        help="Verifier role",
    )
    p.add_argument(
        "--actor",
        default=_d(os.environ.get("AEVO_VERIFY_ACTOR") or os.environ.get("USER") or "unknown-actor"),
        help="Actor identifier",
    )
    p.add_argument(
        "--author-actor",
        default=_d(None),
        help="Original author actor identifier (required for independent G6)",
    )
    p.add_argument(
        "--session-id",
        default=_d(None),
        help="Optional verification session identifier",
    )
    p.add_argument(
        "--environment-tier",
        choices=ENVIRONMENT_TIERS,
        default=_d(None),
        help="Execution environment tier (local_reduced | ci_full; auto-detected if omitted)",
    )
    p.add_argument(
        "--backend",
        default=_d(None),
        help="Verification runner backend label (e.g. clang_fallback, cmake_ctest, python_stdlib)",
    )
    p.add_argument(
        "--g6-verdict",
        choices=("pass", "fail", "request_changes", "escalate"),
        default=_d(None),
        help="Independent verifier G6 verdict",
    )
    p.add_argument(
        "--g6-evidence",
        default=_d(None),
        help="Optional path to G6 review evidence file",
    )


def build_parser() -> argparse.ArgumentParser:
    common_root = argparse.ArgumentParser(add_help=False)
    _add_common_flags(common_root, with_defaults=True)

    common_sub = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    _add_common_flags(common_sub, with_defaults=False)

    parser = argparse.ArgumentParser(
        prog="aevo-verify",
        description="Aevo standard commit-bound verification CLI (G0-G6). Strictly offline/loopback only.",
        parents=[common_root],
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("doctor", parents=[common_sub], help="Read-only environment, symlink, and offline-guard readiness check")
    sub.add_parser("plan", parents=[common_sub], help="Inspect base..candidate diff and compute required gates")
    sub.add_parser("changed", parents=[common_sub], help="Fast path: run applicable gates for base..candidate diff")
    p_feat = sub.add_parser("feature", parents=[common_sub], help="Run one mapped feature end-to-end (partial mode)")
    p_feat.add_argument("feature_id", help="Feature identifier from features/<id>.json or .aevo-verify.json")
    sub.add_parser("invariants", parents=[common_sub], help="Run deterministic safety/domain invariant checks (partial mode)")
    sub.add_parser("compare", parents=[common_sub], help="Run base-vs-candidate performance/parity comparison (partial mode)")
    sub.add_parser("evidence", parents=[common_sub], help="List and summarize verification receipts for HEAD")
    sub.add_parser("all", parents=[common_sub], help="Full path: run all applicable G0-G6 gates")
    sub.add_parser("cleanup", parents=[common_sub], help="Clean temp fixtures while preserving receipts and evidence")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_dir = Path(args.repo_dir).resolve()

    try:
        manifest = load_manifest(repo_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        err = {"error": f"Failed to load .aevo-verify.json: {exc}"}
        if args.as_json:
            print(json.dumps(err, indent=2))
        else:
            print(err["error"], file=sys.stderr)
        return 2

    subcmd = args.subcommand
    try:
        if subcmd == "doctor":
            rc, payload = cmd_doctor(args, repo_dir, manifest)
        elif subcmd == "plan":
            rc, payload = cmd_plan(args, repo_dir, manifest)
        elif subcmd in ("changed", "all"):
            rc, payload = cmd_changed_or_all(subcmd, args, repo_dir, manifest)
        elif subcmd == "feature":
            rc, payload = cmd_feature(args, repo_dir, manifest)
        elif subcmd == "invariants":
            rc, payload = cmd_targeted("invariants", "G4", "invariants", args, repo_dir, manifest)
        elif subcmd == "compare":
            rc, payload = cmd_targeted("compare", "G5", "compare", args, repo_dir, manifest)
        elif subcmd == "evidence":
            rc, payload = cmd_evidence(args, repo_dir, manifest)
        elif subcmd == "cleanup":
            rc, payload = cmd_cleanup(args, repo_dir, manifest)
        else:
            parser.error(f"Unknown subcommand: {subcmd}")
            return 2
    except GitResolutionError as exc:
        err = {"error": str(exc)}
        if args.as_json:
            print(json.dumps(err, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        if "receipt" in payload:
            r = payload["receipt"]
            print(
                f"aevo-verify {subcmd}: overall={r['overall_status']} "
                f"automated={r['automated_status']} infra={r['infrastructure_status']} "
                f"candidate={r['candidate_status']} equiv={r['behaviour_equivalence_status']} "
                f"acceptance={r['feature_acceptance_status']} review={r['independent_review_status']} "
                f"tier={r['coverage']['environment_tier']} dirty={r['working_tree_dirty']} "
                f"policy_mod={r['policy_or_verifier_modified']}"
            )
            for g in ALL_GATES:
                st = r["gates"][g]["status"]
                reason = r["gates"][g].get("reason", "")
                suffix = f" ({reason})" if reason else ""
                print(f"  {g}: {st}{suffix}")
        elif subcmd == "plan":
            print(
                f"aevo-verify plan: base_ref={payload['base_ref']} base={payload['base_sha'][:10]} "
                f"candidate={payload['candidate_sha'][:10]} "
                f"dirty={payload['working_tree_dirty']} policy_mod={payload['policy_or_verifier_modified']} "
                f"docs_only={payload['docs_only_allowlisted']}"
            )
            for g in ALL_GATES:
                gp = payload["gates"][g]
                req = "REQUIRED" if gp["required"] else "NOT_APPLICABLE"
                print(f"  {g}: {req} ({gp['reason']})")
        else:
            print(json.dumps(payload, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
