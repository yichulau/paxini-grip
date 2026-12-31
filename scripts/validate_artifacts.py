#!/usr/bin/env python3
"""Aevo Artifact & Anti-Bypass Validator (Python 3.9+ stdlib only).

Validates:
  1. Feature maps against `schemas/feature-map.schema.json`
  2. Verification receipts against `schemas/verification-receipt.schema.json`
     AND enforces all semantic anti-bypass invariants:
     - Stale commit rejection (candidate_sha / base_sha vs git HEAD/base)
     - Baseline consistency across top-level receipt, comparison, gates, and check_results
     - Dirty working tree cannot emit VERIFIED, LOCAL_VERIFIED, AUTHOR_READY, LOCAL_READY, or CI_PENDING
     - Partial modes (doctor, feature, invariants, compare) cannot emit ready/verified statuses
     - Explicitly separated status dimensions (infrastructure, candidate, behaviour_equivalence,
       feature_acceptance, automated, independent_review, overall)
     - Fail-closed mandatory feature invariants & behaviour equivalence (behaviour equivalence passing
       never satisfies feature_acceptance; FAILED/INCOMPLETE dimensions forbid VERIFIED/LOCAL_VERIFIED)
     - Coverage disclosure anti-bypass: local_reduced, skipped_targets, or missing_dependencies
       require coverage_complete=false, satisfies_full_platform_requirement=false, and forbid VERIFIED
     - policy_or_verifier_modified == true forbids G6: NOT_APPLICABLE
     - G6: VERIFIED / PASS requires independent_verifier with actor != author_actor
     - Pure roll-up consistency across all 7 status dimensions
     - mutation_proof (if present) must record failed_as_expected=true & exit_code!=0
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Reuse shared deterministic helpers from aevo_verify_core
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aevo_verify_core import (  # noqa: E402
    ALL_GATES,
    AUTOMATED_GATES,
    FRONTEND_GATES,
    PARTIAL_MODES,
    compute_statuses,
    is_docs_only_allowlisted,
    is_policy_or_verifier_modified,
    matched_frontend_paths,
)

DEFAULT_SCHEMAS_DIR = REPO_ROOT / "schemas"
READY_OVERALL_STATUSES = frozenset({"VERIFIED", "AUTHOR_READY", "LOCAL_READY", "CI_PENDING"})
FULL_CI_OVERALL_STATUSES = frozenset({"VERIFIED", "AUTHOR_READY"})


def _resolve_ref(root_schema: Dict[str, Any], ref: str) -> Dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"Unresolvable $ref: {ref}")
        node = node[part]
    if not isinstance(node, dict):
        raise ValueError(f"$ref target is not an object schema: {ref}")
    return node


def _check_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _compile_schema_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a JSON Schema (ECMA-262) regex pattern so `$` does not match before trailing newline."""
    out: List[str] = []
    in_char_class = False
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if ch == "[" and not in_char_class:
            in_char_class = True
            out.append(ch)
            i += 1
            if i < n and pattern[i] == "^":
                out.append("^")
                i += 1
            if i < n and pattern[i] == "]":
                out.append("]")
                i += 1
            continue
        if ch == "]" and in_char_class:
            in_char_class = False
            out.append(ch)
            i += 1
            continue
        if not in_char_class and ch == "$":
            out.append(r"\Z")
            i += 1
            continue
        if not in_char_class and ch == "^":
            out.append(r"\A")
            i += 1
            continue
        out.append(ch)
        i += 1
    return re.compile("".join(out))


def validate_against_schema(
    instance: Any,
    schema: Dict[str, Any],
    root_schema: Optional[Dict[str, Any]] = None,
    path: str = "$",
) -> List[str]:
    """Minimal, strict Draft 2020-12 JSON Schema validator using Python stdlib only."""
    root = schema if root_schema is None else root_schema
    errors: List[str] = []

    if "$ref" in schema:
        target = _resolve_ref(root, schema["$ref"])
        return validate_against_schema(instance, target, root, path)

    if "type" in schema:
        expected = schema["type"]
        if isinstance(expected, str):
            if not _check_type(instance, expected):
                errors.append(f"{path}: expected type '{expected}', got '{type(instance).__name__}'")
                return errors
        elif isinstance(expected, list):
            if not any(_check_type(instance, t) for t in expected):
                errors.append(f"{path}: expected one of types {expected}, got '{type(instance).__name__}'")
                return errors

    if "const" in schema:
        if instance != schema["const"] or type(instance) is not type(schema["const"]):
            errors.append(f"{path}: must equal constant {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        if instance not in schema["enum"]:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and _compile_schema_pattern(schema["pattern"]).search(instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_against_schema(item, schema["items"], root, f"{path}[{idx}]"))

    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            errors.append(f"{path}: object property count {len(instance)} < minProperties {schema['minProperties']}")
        req = schema.get("required", [])
        for key in req:
            if key not in instance:
                errors.append(f"{path}: missing required property '{key}'")

        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties")
        if add_props is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{path}: unexpected additional property '{key}'")
        elif isinstance(add_props, dict):
            for key, val in instance.items():
                if key not in props:
                    errors.extend(validate_against_schema(val, add_props, root, f"{path}.{key}"))

        for key, prop_schema in props.items():
            if key in instance and isinstance(prop_schema, dict):
                errors.extend(validate_against_schema(instance[key], prop_schema, root, f"{path}.{key}"))

    if "allOf" in schema:
        for sub_schema in schema["allOf"]:
            errors.extend(validate_against_schema(instance, sub_schema, root, path))

    if "if" in schema and "then" in schema:
        if_errors = validate_against_schema(instance, schema["if"], root, path)
        if not if_errors:
            errors.extend(validate_against_schema(instance, schema["then"], root, path))

    return errors


def load_schema(name: str, schemas_dir: Path = DEFAULT_SCHEMAS_DIR) -> Dict[str, Any]:
    path = schemas_dir / name
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_feature_map(data: Any, schemas_dir: Path = DEFAULT_SCHEMAS_DIR) -> List[str]:
    schema = load_schema("feature-map.schema.json", schemas_dir)
    errors = validate_against_schema(data, schema)
    if not errors and isinstance(data, dict):
        if data.get("offline_only") is not True:
            errors.append("$.offline_only: feature verification maps must be strictly offline_only=true")
    return errors


def is_blocking_visual_finding(finding: Any) -> bool:
    """Return True if a structured frontend/visual finding is blocking (fail closed)."""
    if not isinstance(finding, dict):
        return True
    sev = str(finding.get("severity", "")).strip().lower()
    if sev in ("critical", "high", "medium"):
        return True
    return finding.get("blocking") is True


def validate_frontend_design_contract(data: Any, schemas_dir: Path = DEFAULT_SCHEMAS_DIR) -> List[str]:
    """Validate a consuming repository's frontend design contract against schema and semantic rules."""
    schema = load_schema("frontend-design-contract.schema.json", schemas_dir)
    errors = validate_against_schema(data, schema)
    if errors or not isinstance(data, dict):
        return errors

    components = data.get("components", {})
    for comp_name, comp in components.items():
        if not isinstance(comp, dict):
            continue
        kind = comp.get("kind")
        if kind in ("dialog", "confirm_dialog"):
            if comp.get("owns_internal_spacing") is not True:
                errors.append(
                    f"$.components.{comp_name}.owns_internal_spacing: canonical {kind} components must own internal spacing (true)"
                )
            req_slots = comp.get("required_slots")
            if not isinstance(req_slots, list):
                errors.append(
                    f"$.components.{comp_name}.required_slots: canonical {kind} must declare required_slots "
                    "including 'header', 'body', 'footer', and 'actions'"
                )
            else:
                slot_set = {str(s).strip().lower() for s in req_slots}
                missing_slots = [s for s in ("header", "body", "footer", "actions") if s not in slot_set]
                if missing_slots:
                    errors.append(
                        f"$.components.{comp_name}.required_slots: canonical {kind} missing required slot(s): "
                        + ", ".join(missing_slots)
                    )

    lint_policy = data.get("lint_policy", {})
    for idx, exc in enumerate(lint_policy.get("exceptions", [])):
        if not isinstance(exc, dict):
            continue
        for field in ("id", "rule", "scope", "justification", "owner"):
            val = exc.get(field)
            if isinstance(val, str) and not val.strip():
                errors.append(f"$.lint_policy.exceptions[{idx}].{field}: must not be blank whitespace")

    return errors


def validate_frontend_receipt(
    data: Any,
    *,
    schemas_dir: Path = DEFAULT_SCHEMAS_DIR,
    expected_candidate_sha: Optional[str] = None,
    changed_files: Optional[Sequence[str]] = None,
    known_author_actors: Optional[Sequence[str]] = None,
    frontend_required: str = "auto",
    frontend_path_patterns: Optional[Sequence[str]] = None,
    repo_dir: Optional[Path] = None,
    embedded: bool = False,
) -> List[str]:
    """Validate a standalone or embedded Frontend Verification Receipt and enforce anti-bypass invariants.

    Runs defensive semantic and anti-bypass checks even when JSON Schema validation fails
    so schema errors (e.g., missing `reason` on `NOT_APPLICABLE` or an extra property)
    can never mask hard anti-bypass violations or downgrade BLOCKED to INCOMPLETE.
    """
    if embedded:
        root_schema = load_schema("verification-receipt.schema.json", schemas_dir)
        sub_schema = root_schema["$defs"]["frontend_verification_receipt"]
        errors = validate_against_schema(data, sub_schema, root_schema=root_schema, path="$.frontend_verification")
    else:
        schema = load_schema("frontend-verification-receipt.schema.json", schemas_dir)
        errors = validate_against_schema(data, schema)
    if not isinstance(data, dict):
        return errors

    prefix = "frontend_verification." if embedded else ""

    if repo_dir is not None and expected_candidate_sha is None:
        head_out = _git_output(repo_dir, ["rev-parse", "--verify", "HEAD^{commit}"])
        if head_out is None:
            errors.append(f"git: unable to resolve HEAD in {repo_dir}")
        else:
            expected_candidate_sha = head_out.strip()

    cand_sha = data.get("candidate_sha")
    if expected_candidate_sha is not None and isinstance(cand_sha, str) and cand_sha != expected_candidate_sha:
        errors.append(
            f"{prefix}candidate_sha: stale frontend receipt "
            f"(receipt={cand_sha}, expected={expected_candidate_sha})"
        )

    gates = data.get("gates") if isinstance(data.get("gates"), dict) else {}
    findings = data.get("outstanding_findings") if isinstance(data.get("outstanding_findings"), list) else []
    blocking_findings = [f for f in findings if is_blocking_visual_finding(f)]
    viewports = data.get("viewport_coverage") if isinstance(data.get("viewport_coverage"), list) else []
    raw_states = data.get("interactive_states_exercised") if isinstance(data.get("interactive_states_exercised"), list) else []
    raw_missing_evidence = data.get("missing_evidence") if isinstance(data.get("missing_evidence"), list) else []

    # Reject blank / whitespace-only entries in evidence lists consistently
    valid_states: List[str] = []
    for idx, st in enumerate(raw_states):
        if isinstance(st, str):
            if st.strip():
                valid_states.append(st.strip())
            else:
                errors.append(
                    f"{prefix}interactive_states_exercised[{idx}]: blank/whitespace-only entry rejected"
                )

    valid_missing_evidence: List[str] = []
    for idx, me in enumerate(raw_missing_evidence):
        if isinstance(me, str):
            if me.strip():
                valid_missing_evidence.append(me.strip())
            else:
                errors.append(
                    f"{prefix}missing_evidence[{idx}]: blank/whitespace-only entry rejected"
                )

    # Union caller-provided changed_files with receipt data["changed_files"] fail-closed
    cf_union: set[str] = set()
    has_any_cf_source = False
    if changed_files is not None:
        has_any_cf_source = True
        cf_union.update(f.strip() for f in changed_files if isinstance(f, str) and f.strip())
    if isinstance(data.get("changed_files"), list):
        has_any_cf_source = True
        cf_union.update(f.strip() for f in data["changed_files"] if isinstance(f, str) and f.strip())
    effective_changed_files: Optional[List[str]] = sorted(cf_union) if has_any_cf_source else None

    is_forced_frontend = frontend_required == "true"
    matched_fe: Optional[List[str]] = (
        matched_frontend_paths(effective_changed_files, extra_patterns=frontend_path_patterns)
        if effective_changed_files is not None
        else None
    )
    proven_non_frontend = (
        not is_forced_frontend
        and effective_changed_files is not None
        and len(effective_changed_files) > 0
        and matched_fe is not None
        and len(matched_fe) == 0
    )

    for gname in FRONTEND_GATES:
        gobj = gates.get(gname)
        if not isinstance(gobj, dict):
            continue
        gstatus = gobj.get("status")
        if gstatus in ("INCOMPLETE", "NOT_APPLICABLE"):
            reason = gobj.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{prefix}gates.{gname}.reason: non-empty justification required when status={gstatus}")
        if gstatus == "NOT_APPLICABLE":
            if is_forced_frontend:
                errors.append(
                    f"{prefix}gates.{gname}: NOT_APPLICABLE is forbidden when frontend verification is required"
                )
            elif matched_fe is not None and len(matched_fe) > 0:
                errors.append(
                    f"{prefix}gates.{gname}: NOT_APPLICABLE cannot skip mandatory frontend gate on frontend change "
                    f"(matched frontend path(s): {', '.join(matched_fe[:5])})"
                )
            elif not proven_non_frontend:
                errors.append(
                    f"{prefix}gates.{gname}: NOT_APPLICABLE rejected fail-closed because frontend applicability "
                    "is ambiguous (provide non-empty changed_files proving non-frontend diff)"
                )

    # Anti-bypass invariants for independent_visual_review
    ivr = gates.get("independent_visual_review")
    if isinstance(ivr, dict) and ivr.get("status") == "PASS":
        review_mode = ivr.get("review_mode")
        if review_mode == "code_only":
            errors.append(
                f"{prefix}gates.independent_visual_review: code_only review never qualifies for PASS; "
                "independent visual inspection of actual rendered screenshots is mandatory"
            )
        elif review_mode not in ("visual_screenshots", "visual_and_code"):
            errors.append(
                f"{prefix}gates.independent_visual_review: PASS requires review_mode in "
                f"('visual_screenshots', 'visual_and_code'), got {review_mode!r}"
            )

        raw_shots = ivr.get("reviewed_screenshots")
        valid_shots: List[str] = []
        if isinstance(raw_shots, list):
            for idx, s in enumerate(raw_shots):
                if isinstance(s, str):
                    if s.strip():
                        valid_shots.append(s.strip())
                    else:
                        errors.append(
                            f"{prefix}gates.independent_visual_review.reviewed_screenshots[{idx}]: "
                            "blank/whitespace-only entry rejected"
                        )
        if len(valid_shots) < 1:
            errors.append(
                f"{prefix}gates.independent_visual_review: PASS requires at least one non-whitespace entry "
                "in reviewed_screenshots (generic evidence does not substitute for reviewed screenshots)"
            )

        rev_actor = ivr.get("reviewer_actor").strip() if isinstance(ivr.get("reviewer_actor"), str) else ""
        auth_actor = ivr.get("author_actor").strip() if isinstance(ivr.get("author_actor"), str) else ""
        if not rev_actor or not auth_actor:
            errors.append(
                f"{prefix}gates.independent_visual_review: PASS requires non-empty reviewer_actor and author_actor "
                "for independent actor separation"
            )
        elif rev_actor.lower() == auth_actor.lower():
            errors.append(
                f"{prefix}gates.independent_visual_review: self-review bypass rejected "
                f"(reviewer_actor={rev_actor!r}, author_actor={auth_actor!r})"
            )

        known_authors_norm = {
            a.strip().lower() for a in (known_author_actors or ()) if isinstance(a, str) and a.strip()
        }
        if known_authors_norm:
            if rev_actor and rev_actor.lower() in known_authors_norm:
                errors.append(
                    f"{prefix}gates.independent_visual_review: self-review bypass rejected "
                    f"(reviewer_actor={rev_actor!r} matches parent receipt PR author identity)"
                )
            if auth_actor and auth_actor.lower() not in known_authors_norm:
                errors.append(
                    f"{prefix}gates.independent_visual_review: author_actor={auth_actor!r} contradicts "
                    f"parent receipt author identity ({', '.join(sorted(known_authors_norm))})"
                )

        if blocking_findings:
            errors.append(
                f"{prefix}gates.independent_visual_review: cannot claim PASS while "
                f"{len(blocking_findings)} blocking outstanding_findings remain"
            )

    # Consistency between viewport_coverage and responsive/geometry gates
    failed_vps = [vp for vp in viewports if isinstance(vp, dict) and vp.get("status") == "FAIL"]
    incomplete_vps = [vp for vp in viewports if isinstance(vp, dict) and vp.get("status") == "INCOMPLETE"]
    resp_gate = gates.get("responsive")
    if isinstance(resp_gate, dict) and resp_gate.get("status") == "PASS":
        if len(viewports) == 0:
            errors.append(f"{prefix}gates.responsive: PASS requires non-empty viewport_coverage")
        if failed_vps or incomplete_vps:
            errors.append(
                f"{prefix}gates.responsive: cannot claim PASS when viewport_coverage contains FAIL or INCOMPLETE entries"
            )
    geom_gate = gates.get("geometry")
    if isinstance(geom_gate, dict) and geom_gate.get("status") == "PASS" and failed_vps:
        errors.append(f"{prefix}gates.geometry: cannot claim PASS when viewport_coverage contains FAIL entries")

    # Consistency between interactive_states_exercised and interactive_states gate
    states_gate = gates.get("interactive_states")
    if isinstance(states_gate, dict) and states_gate.get("status") == "PASS" and len(valid_states) == 0:
        errors.append(
            f"{prefix}gates.interactive_states: PASS requires non-empty non-whitespace interactive_states_exercised "
            "(visiting a route does not count as testing states)"
        )

    # Consistency with missing_evidence: cannot claim all 7 mandatory frontend gates PASS while evidence is missing
    all_gates_pass = bool(gates) and all(
        isinstance(gates.get(g), dict) and gates[g].get("status") == "PASS" for g in FRONTEND_GATES
    )
    if all_gates_pass and len(valid_missing_evidence) > 0:
        errors.append(
            f"{prefix}missing_evidence: cannot claim all 7 frontend gates PASS while missing_evidence is non-empty "
            f"({', '.join(valid_missing_evidence[:5])})"
        )

    return errors


def validate_pr_readiness_verdict(data: Any, schemas_dir: Path = DEFAULT_SCHEMAS_DIR) -> List[str]:
    """Validate a PR-readiness verdict against schema and fail-closed rollup invariants."""
    schema = load_schema("pr-readiness-verdict.schema.json", schemas_dir)
    errors = validate_against_schema(data, schema)
    if errors or not isinstance(data, dict):
        return errors

    dims = data["dimensions"]
    dim_statuses = [dims[k]["status"] for k in dims]
    if any(s == "FAILED" for s in dim_statuses):
        expected_status = "BLOCKED"
    elif any(s == "INCOMPLETE" for s in dim_statuses):
        expected_status = "INCOMPLETE"
    else:
        expected_status = "READY"

    claimed = data["readiness_status"]
    if claimed != expected_status:
        errors.append(
            f"readiness_status: inconsistent roll-up (claimed={claimed!r}, expected={expected_status!r})"
        )

    reasons = data["blocking_reasons"]
    if claimed == "READY" and len(reasons) != 0:
        errors.append("blocking_reasons: must be empty when readiness_status is 'READY'")
    if claimed in ("BLOCKED", "INCOMPLETE") and len(reasons) == 0:
        errors.append(f"blocking_reasons: must be non-empty when readiness_status is {claimed!r}")

    return errors


def _git_output(repo_dir: Path, args: Sequence[str]) -> Optional[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _check_baseline_matches(
    baseline_obj: Dict[str, Any],
    *,
    label: str,
    base_ref: str,
    base_sha: str,
    candidate_sha: str,
    errors: List[str],
) -> None:
    if baseline_obj.get("base_ref") != base_ref:
        errors.append(f"{label}.base_ref: mismatch ({baseline_obj.get('base_ref')!r} != {base_ref!r})")
    if baseline_obj.get("base_sha") != base_sha:
        errors.append(f"{label}.base_sha: mismatch ({baseline_obj.get('base_sha')!r} != {base_sha!r})")
    if baseline_obj.get("candidate_sha") != candidate_sha:
        errors.append(
            f"{label}.candidate_sha: mismatch ({baseline_obj.get('candidate_sha')!r} != {candidate_sha!r})"
        )


def validate_receipt(
    data: Any,
    *,
    schemas_dir: Path = DEFAULT_SCHEMAS_DIR,
    expected_candidate_sha: Optional[str] = None,
    expected_base_sha: Optional[str] = None,
    expected_base_ref: Optional[str] = None,
    repo_dir: Optional[Path] = None,
    base_ref: Optional[str] = None,
) -> List[str]:
    """Validate receipt schema + all semantic anti-bypass invariants."""
    schema = load_schema("verification-receipt.schema.json", schemas_dir)
    errors = validate_against_schema(data, schema)
    if errors or not isinstance(data, dict):
        return errors

    mode = data["mode"]
    dirty = bool(data["working_tree_dirty"])
    policy_mod = bool(data["policy_or_verifier_modified"])
    infra_status = data["infrastructure_status"]
    candidate_status = data["candidate_status"]
    equiv_status = data["behaviour_equivalence_status"]
    accept_status = data["feature_acceptance_status"]
    automated_status = data["automated_status"]
    review_status = data["independent_review_status"]
    overall_status = data["overall_status"]
    coverage = data["coverage"]
    check_results = data["check_results"]
    verifier = data["verifier"]
    gates = data["gates"]

    # 1. Resolve live git expectations when repo_dir is supplied
    live_changed_files: Optional[List[str]] = None
    live_dirty_files: Optional[List[str]] = None
    if repo_dir is not None:
        head_out = _git_output(repo_dir, ["rev-parse", "--verify", "HEAD^{commit}"])
        if head_out is None:
            errors.append(f"git: unable to resolve HEAD in {repo_dir}")
        else:
            live_head = head_out.strip()
            if expected_candidate_sha is None:
                expected_candidate_sha = live_head

        if base_ref is not None:
            if base_ref.startswith("-"):
                errors.append(f"git: invalid base ref {base_ref!r}")
            else:
                base_out = _git_output(repo_dir, ["rev-parse", "--verify", f"{base_ref}^{{commit}}"])
                if base_out is None:
                    errors.append(f"git: unable to resolve base ref '{base_ref}' in {repo_dir}")
                elif expected_base_sha is None:
                    expected_base_sha = base_out.strip()

        receipt_base_out = _git_output(repo_dir, ["rev-parse", "--verify", f"{data['base_sha']}^{{commit}}"])
        if receipt_base_out is None:
            errors.append(
                f"base_sha: unable to resolve receipt base_sha '{data['base_sha']}' as a commit in {repo_dir}"
            )

        status_out = _git_output(repo_dir, ["status", "--porcelain"])
        if status_out is not None:
            dirty_lines = [line for line in status_out.splitlines() if line.strip()]
            if dirty_lines and not dirty and overall_status in READY_OVERALL_STATUSES:
                errors.append(
                    "working_tree_dirty: receipt claims clean tree, but target git repo currently has uncommitted changes"
                )
            parsed_dirty: List[str] = []
            for line in dirty_lines:
                raw_path = line[3:].strip()
                if " -> " in raw_path:
                    raw_path = raw_path.split(" -> ", 1)[1].strip()
                if raw_path:
                    parsed_dirty.append(raw_path)
            live_dirty_files = sorted(set(parsed_dirty))

        diff_out = _git_output(repo_dir, ["diff", "--name-only", f"{data['base_sha']}..{data['candidate_sha']}"])
        if diff_out is None:
            errors.append(
                f"git: unable to compute diff '{data['base_sha']}..{data['candidate_sha']}' in {repo_dir}"
            )
        else:
            live_changed_files = sorted(line.strip() for line in diff_out.splitlines() if line.strip())

    # 2. Stale commit & baseline binding checks (Finding 3)
    if expected_candidate_sha is not None and data["candidate_sha"] != expected_candidate_sha:
        errors.append(
            f"candidate_sha: stale receipt (receipt={data['candidate_sha']}, expected={expected_candidate_sha})"
        )
    if expected_base_sha is not None and data["base_sha"] != expected_base_sha:
        errors.append(
            f"base_sha: base mismatch (receipt={data['base_sha']}, expected={expected_base_sha})"
        )
    if expected_base_ref is not None and data["base_ref"] != expected_base_ref:
        errors.append(
            f"base_ref: base ref mismatch (receipt={data['base_ref']!r}, expected={expected_base_ref!r})"
        )

    _check_baseline_matches(
        data["comparison"],
        label="comparison",
        base_ref=data["base_ref"],
        base_sha=data["base_sha"],
        candidate_sha=data["candidate_sha"],
        errors=errors,
    )
    for g in ALL_GATES:
        if "baseline" in gates[g]:
            _check_baseline_matches(
                gates[g]["baseline"],
                label=f"gates.{g}.baseline",
                base_ref=data["base_ref"],
                base_sha=data["base_sha"],
                candidate_sha=data["candidate_sha"],
                errors=errors,
            )
    for dim in ("behaviour_equivalence", "feature_acceptance"):
        if "baseline" in check_results[dim]:
            _check_baseline_matches(
                check_results[dim]["baseline"],
                label=f"check_results.{dim}.baseline",
                base_ref=data["base_ref"],
                base_sha=data["base_sha"],
                candidate_sha=data["candidate_sha"],
                errors=errors,
            )

    # 3. Determine changed_files & independently audit policy_or_verifier_modified / docs-only allowlist
    if repo_dir is not None:
        # Fail closed: never fall back to untrusted data["changed_files"] when repo_dir is supplied.
        if live_changed_files is not None and dirty and live_dirty_files is not None:
            expected_live_files = sorted(set(live_changed_files) | set(live_dirty_files))
        else:
            expected_live_files = live_changed_files
        audit_files: Optional[List[str]] = expected_live_files
        if live_changed_files is not None and isinstance(data.get("changed_files"), list):
            claimed_files = sorted(set(data["changed_files"]))
            if not dirty:
                if claimed_files != live_changed_files:
                    errors.append(
                        f"changed_files: receipt changed_files ({claimed_files}) contradicts live git diff ({live_changed_files})"
                    )
            else:
                if not set(live_changed_files).issubset(set(claimed_files)) or (
                    expected_live_files is not None and claimed_files != expected_live_files
                ):
                    errors.append(
                        f"changed_files: receipt changed_files ({claimed_files}) contradicts live git diff ({expected_live_files})"
                    )
    else:
        audit_files = list(data["changed_files"]) if isinstance(data.get("changed_files"), list) else None

    if audit_files is not None:
        actual_policy_mod = is_policy_or_verifier_modified(audit_files)
        if actual_policy_mod and not policy_mod:
            errors.append(
                "policy_or_verifier_modified: receipt claims false, but diff modifies policy/verifier/config files"
            )
        docs_only_ok = is_docs_only_allowlisted(audit_files) and not (policy_mod or actual_policy_mod)
    else:
        docs_only_ok = False

    # 4. Gate-level & check_results anti-bypass invariants (Findings 1 & 2)
    if gates["G0"]["status"] == "NOT_APPLICABLE":
        errors.append("gates.G0: G0 is mandatory and may never be NOT_APPLICABLE")

    for g in ALL_GATES:
        gobj = gates[g]
        gstatus = gobj["status"]
        cmds = gobj.get("commands", [])
        if gstatus == "VERIFIED" and g in AUTOMATED_GATES:
            if not isinstance(gobj.get("commands"), list) or len(gobj["commands"]) < 1:
                errors.append(f"gates.{g}: automated gate VERIFIED requires non-empty commands (minItems: 1)")
        if gstatus == "VERIFIED" and any(c.get("exit_code", 0) != 0 for c in cmds):
            errors.append(f"gates.{g}: status is VERIFIED but a recorded command exited non-zero")
        if gstatus == "NOT_APPLICABLE" and g in AUTOMATED_GATES and any(c.get("exit_code", 0) != 0 for c in cmds):
            errors.append(f"gates.{g}: status is NOT_APPLICABLE but a recorded command exited non-zero")

    for dim, top_field in (
        ("behaviour_equivalence", "behaviour_equivalence_status"),
        ("feature_acceptance", "feature_acceptance_status"),
    ):
        cobj = check_results[dim]
        cstatus = cobj["status"]
        cmds = cobj.get("commands", [])
        if data[top_field] != cstatus:
            errors.append(f"{top_field}: mismatch with check_results.{dim}.status ({data[top_field]} != {cstatus})")
        if cstatus == "VERIFIED":
            if not isinstance(cobj.get("commands"), list) or len(cobj["commands"]) < 1:
                errors.append(f"check_results.{dim}: VERIFIED requires non-empty executed commands (minItems: 1)")
            if any(c.get("exit_code", 0) != 0 for c in cmds):
                errors.append(f"check_results.{dim}: status is VERIFIED but a recorded command exited non-zero")
        elif cstatus == "NOT_APPLICABLE" and any(c.get("exit_code", 0) != 0 for c in cmds):
            errors.append(f"check_results.{dim}: status is NOT_APPLICABLE but a recorded command exited non-zero")

    # Explicit Findings 1 & 2 separation invariants
    if accept_status in ("FAILED", "INCOMPLETE") and automated_status in ("VERIFIED", "LOCAL_VERIFIED"):
        errors.append(
            f"automated_status: cannot be {automated_status} when feature_acceptance_status={accept_status}"
        )
    if equiv_status in ("FAILED", "INCOMPLETE") and automated_status in ("VERIFIED", "LOCAL_VERIFIED"):
        errors.append(
            f"automated_status: cannot be {automated_status} when behaviour_equivalence_status={equiv_status}"
        )

    # 5. Coverage disclosure anti-bypass invariants (Finding 4)
    env_tier = coverage["environment_tier"]
    cov_complete = coverage["coverage_complete"]
    satisfies_full = coverage["satisfies_full_platform_requirement"]
    executed_targets = coverage["executed_targets"]
    skipped_targets = coverage["skipped_targets"]
    missing_deps = coverage["missing_dependencies"]

    must_be_incomplete_coverage = (
        env_tier == "local_reduced" or len(skipped_targets) > 0 or len(missing_deps) > 0
    )
    if must_be_incomplete_coverage:
        if cov_complete is True:
            errors.append(
                "coverage.coverage_complete: must be false whenever environment_tier=='local_reduced', "
                "skipped_targets is non-empty, or missing_dependencies is non-empty"
            )
        if satisfies_full is True:
            errors.append(
                "coverage.satisfies_full_platform_requirement: must be false whenever environment_tier=='local_reduced', "
                "skipped_targets is non-empty, or missing_dependencies is non-empty"
            )
        if automated_status == "VERIFIED":
            errors.append(
                "automated_status: cannot be VERIFIED when environment_tier=='local_reduced', "
                "skipped_targets is non-empty, or missing_dependencies is non-empty (use LOCAL_VERIFIED)"
            )
        if candidate_status == "VERIFIED":
            errors.append(
                "candidate_status: cannot be VERIFIED when coverage is reduced or incomplete (use LOCAL_VERIFIED)"
            )
        if overall_status in FULL_CI_OVERALL_STATUSES:
            errors.append(
                f"overall_status: cannot be {overall_status} when coverage is reduced or incomplete"
            )

    if satisfies_full is True and cov_complete is False:
        errors.append(
            "coverage.satisfies_full_platform_requirement: cannot be true when coverage_complete is false"
        )

    if (cov_complete is False or satisfies_full is False) and automated_status == "VERIFIED":
        errors.append(
            "automated_status: VERIFIED requires ci_full with coverage_complete==true and "
            "satisfies_full_platform_requirement==true"
        )

    if not docs_only_ok and len(executed_targets) == 0:
        if candidate_status in ("VERIFIED", "LOCAL_VERIFIED"):
            errors.append("candidate_status: cannot be VERIFIED or LOCAL_VERIFIED with empty executed_targets on non-docs diff")
        if automated_status in ("VERIFIED", "LOCAL_VERIFIED"):
            errors.append("automated_status: cannot be VERIFIED or LOCAL_VERIFIED with empty executed_targets on non-docs diff")

    # 6. Dirty working tree cap
    if dirty:
        if candidate_status in ("VERIFIED", "LOCAL_VERIFIED"):
            errors.append(f"working_tree_dirty: dirty working tree cannot have candidate_status={candidate_status}")
        if automated_status in ("VERIFIED", "LOCAL_VERIFIED"):
            errors.append(f"working_tree_dirty: dirty working tree cannot have automated_status={automated_status}")
        if overall_status in READY_OVERALL_STATUSES:
            errors.append(f"working_tree_dirty: dirty working tree cannot have overall_status={overall_status}")

    # 7. Partial mode cap
    if mode in PARTIAL_MODES:
        if automated_status in ("VERIFIED", "LOCAL_VERIFIED"):
            errors.append(f"mode: partial mode '{mode}' cannot emit automated_status={automated_status}")
        if overall_status in READY_OVERALL_STATUSES:
            errors.append(f"mode: partial mode '{mode}' cannot emit PR-eligible overall_status={overall_status}")

    # 8. Policy/verifier modification forces G6 (forbids G6: NOT_APPLICABLE)
    g6_status = gates["G6"]["status"]
    if policy_mod and (g6_status == "NOT_APPLICABLE" or review_status == "NOT_APPLICABLE"):
        errors.append("gates.G6: G6 cannot be NOT_APPLICABLE when policy_or_verifier_modified is true")

    if (g6_status == "NOT_APPLICABLE" or review_status == "NOT_APPLICABLE") and not docs_only_ok:
        errors.append(
            "gates.G6: G6 cannot be NOT_APPLICABLE without verified docs-only allowlist diff (provide changed_files or --repo-dir)"
        )

    # 9. Author != Verifier separation & independent_review_status consistency for G6
    if g6_status == "VERIFIED" or review_status == "PASS":
        role = verifier.get("role", "")
        actor = str(verifier.get("actor", "")).strip()
        author_actor = str(verifier.get("author_actor", "")).strip()
        if g6_status != "VERIFIED" or review_status != "PASS":
            errors.append(
                f"independent_review_status: inconsistent G6 state (gates.G6={g6_status}, independent_review_status={review_status})"
            )
        if role != "independent_verifier":
            errors.append("gates.G6: VERIFIED/PASS requires verifier.role == 'independent_verifier'")
        if not author_actor:
            errors.append("gates.G6: VERIFIED/PASS requires non-empty verifier.author_actor for separation audit")
        elif actor.lower() == author_actor.lower():
            errors.append(
                f"gates.G6: author==verifier bypass rejected (actor={actor!r}, author_actor={author_actor!r})"
            )
    elif review_status in ("REQUEST_CHANGES", "ESCALATE") and g6_status != "FAILED":
        errors.append(
            f"independent_review_status: {review_status} requires gates.G6.status == 'FAILED' (got {g6_status})"
        )
    elif review_status == "PENDING" and g6_status != "INCOMPLETE":
        errors.append(
            f"independent_review_status: PENDING requires gates.G6.status == 'INCOMPLETE' (got {g6_status})"
        )

    # 10. Mutation proof sanity check (when present)
    if "mutation_proof" in data:
        mp = data["mutation_proof"]
        if mp.get("failed_as_expected") is not True:
            errors.append("mutation_proof.failed_as_expected: must be true to prove the verifier catches defects")
        if mp.get("exit_code", 0) == 0:
            errors.append("mutation_proof.exit_code: must be non-zero to prove the mutated variant failed")

    # 10b. Embedded commit-bound frontend verification receipt audit (when present; G0-G6 unchanged)
    if "frontend_verification" in data:
        fe_data = data["frontend_verification"]
        parent_authors: List[str] = []
        if isinstance(verifier, dict):
            v_author = verifier.get("author_actor")
            if isinstance(v_author, str) and v_author.strip():
                parent_authors.append(v_author.strip())
            if verifier.get("role") == "author":
                v_actor = verifier.get("actor")
                if isinstance(v_actor, str) and v_actor.strip():
                    parent_authors.append(v_actor.strip())

        if (
            repo_dir is not None
            and isinstance(fe_data, dict)
            and isinstance(fe_data.get("changed_files"), list)
            and audit_files is not None
        ):
            claimed_fe_files = sorted(
                {f.strip() for f in fe_data["changed_files"] if isinstance(f, str) and f.strip()}
            )
            if claimed_fe_files != audit_files:
                errors.append(
                    f"frontend_verification.changed_files: receipt changed_files ({claimed_fe_files}) "
                    f"contradicts live git diff ({audit_files})"
                )

        fe_errors = validate_frontend_receipt(
            fe_data,
            schemas_dir=schemas_dir,
            expected_candidate_sha=data["candidate_sha"],
            changed_files=audit_files,
            known_author_actors=parent_authors or None,
            embedded=True,
        )
        errors.extend(fe_errors)

    # 11. Pure roll-up state machine check across all 7 separated statuses
    review_hint = review_status if review_status in ("REQUEST_CHANGES", "ESCALATE") else None
    expected = compute_statuses(
        mode=mode,
        working_tree_dirty=dirty,
        policy_or_verifier_modified=policy_mod,
        verifier=verifier,
        gates=gates,
        docs_only_allowlisted=docs_only_ok,
        coverage=coverage,
        check_results=check_results,
        independent_review_hint=review_hint,
    )
    for field in (
        "infrastructure_status",
        "candidate_status",
        "behaviour_equivalence_status",
        "feature_acceptance_status",
        "automated_status",
        "independent_review_status",
        "overall_status",
    ):
        if data[field] != expected[field]:
            errors.append(f"{field}: inconsistent roll-up (claimed={data[field]}, expected={expected[field]})")

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_artifacts.py",
        description="Validate Aevo feature maps and verification receipts against schemas and anti-bypass invariants.",
    )
    sub = parser.add_subparsers(dest="artifact_type", required=True)

    p_fm = sub.add_parser("feature-map", help="Validate a feature map JSON file")
    p_fm.add_argument("path", help="Path to feature map JSON file")
    p_fm.add_argument("--schemas-dir", default=str(DEFAULT_SCHEMAS_DIR), help="Directory containing JSON schemas")
    p_fm.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result")

    p_rc = sub.add_parser("receipt", help="Validate a verification receipt JSON file")
    p_rc.add_argument("path", help="Path to verification receipt JSON file")
    p_rc.add_argument("--schemas-dir", default=str(DEFAULT_SCHEMAS_DIR), help="Directory containing JSON schemas")
    p_rc.add_argument("--repo-dir", default=None, help="Git repository directory for live commit/diff checks")
    p_rc.add_argument("--base", default=None, help="Expected base git ref/SHA")
    p_rc.add_argument("--expected-candidate-sha", default=None, help="Expected 40-char candidate commit SHA")
    p_rc.add_argument("--expected-base-sha", default=None, help="Expected 40-char base commit SHA")
    p_rc.add_argument("--expected-base-ref", default=None, help="Expected base git ref string")
    p_rc.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result")

    p_pr = sub.add_parser("pr-readiness-verdict", help="Validate a PR-readiness verdict JSON file")
    p_pr.add_argument("path", help="Path to PR-readiness verdict JSON file")
    p_pr.add_argument("--schemas-dir", default=str(DEFAULT_SCHEMAS_DIR), help="Directory containing JSON schemas")
    p_pr.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result")

    p_fr = sub.add_parser("frontend-receipt", help="Validate a standalone Frontend Verification Receipt JSON file")
    p_fr.add_argument("path", help="Path to frontend verification receipt JSON file")
    p_fr.add_argument("--schemas-dir", default=str(DEFAULT_SCHEMAS_DIR), help="Directory containing JSON schemas")
    p_fr.add_argument("--repo-dir", default=None, help="Git repository directory for live HEAD SHA check")
    p_fr.add_argument("--expected-candidate-sha", default=None, help="Expected 40-char candidate commit SHA")
    p_fr.add_argument("--changed-files", default=None, help="Optional comma-separated changed file paths")
    p_fr.add_argument(
        "--require-frontend-verification",
        default="auto",
        choices=("auto", "true", "false"),
        help="Frontend verification requirement mode (auto, true, false)",
    )
    p_fr.add_argument("--frontend-paths", default=None, help="Optional comma-separated extra frontend glob patterns")
    p_fr.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result")

    p_dc = sub.add_parser("frontend-design-contract", help="Validate a consuming repository's frontend design contract")
    p_dc.add_argument("path", help="Path to frontend design contract JSON file")
    p_dc.add_argument("--schemas-dir", default=str(DEFAULT_SCHEMAS_DIR), help="Directory containing JSON schemas")
    p_dc.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    target = Path(args.path)
    schemas_dir = Path(args.schemas_dir)

    try:
        with target.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Failed to read JSON file {target}: {exc}"
        if args.as_json:
            print(json.dumps({"valid": False, "errors": [msg]}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 1

    if args.artifact_type == "feature-map":
        errors = validate_feature_map(data, schemas_dir=schemas_dir)
    elif args.artifact_type == "pr-readiness-verdict":
        errors = validate_pr_readiness_verdict(data, schemas_dir=schemas_dir)
    elif args.artifact_type == "frontend-design-contract":
        errors = validate_frontend_design_contract(data, schemas_dir=schemas_dir)
    elif args.artifact_type == "frontend-receipt":
        cf = (
            [p.strip() for p in args.changed_files.split(",") if p.strip()]
            if args.changed_files
            else None
        )
        fp = (
            [p.strip() for p in args.frontend_paths.split(",") if p.strip()]
            if args.frontend_paths
            else None
        )
        errors = validate_frontend_receipt(
            data,
            schemas_dir=schemas_dir,
            expected_candidate_sha=args.expected_candidate_sha,
            changed_files=cf,
            frontend_required=args.require_frontend_verification,
            frontend_path_patterns=fp,
            repo_dir=Path(args.repo_dir).resolve() if args.repo_dir else None,
            embedded=False,
        )
    else:
        errors = validate_receipt(
            data,
            schemas_dir=schemas_dir,
            expected_candidate_sha=args.expected_candidate_sha,
            expected_base_sha=args.expected_base_sha,
            expected_base_ref=args.expected_base_ref,
            repo_dir=Path(args.repo_dir).resolve() if args.repo_dir else None,
            base_ref=args.base,
        )

    valid = len(errors) == 0
    if args.as_json:
        print(json.dumps({"valid": valid, "path": str(target), "errors": errors}, indent=2))
    else:
        if valid:
            print(f"VALID: {target}")
        else:
            print(f"INVALID: {target}", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
