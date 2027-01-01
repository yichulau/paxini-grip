#!/usr/bin/env python3
"""Native Design Contract Validator for Paxini Grip (Python 3.9+ stdlib only).

Validates `design-contract.json` against `schemas/frontend-design-contract.schema.json`
and enforces semantic component/lint-policy invariants used by `scripts/lint_worker_sheets.py`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_SCHEMAS_DIR = REPO_ROOT / "schemas"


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


def validate_frontend_design_contract(data: Any, schemas_dir: Path = DEFAULT_SCHEMAS_DIR) -> List[str]:
    """Validate a frontend design contract against schema and semantic rules."""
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_artifacts.py",
        description="Validate Paxini Grip frontend design contracts against JSON Schema and semantic invariants.",
    )
    sub = parser.add_subparsers(dest="artifact_type", required=True)

    p_dc = sub.add_parser("frontend-design-contract", help="Validate a frontend design contract JSON file")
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

    errors = validate_frontend_design_contract(data, schemas_dir=schemas_dir)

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
