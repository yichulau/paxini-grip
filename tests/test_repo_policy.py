"""Automated repository policy checks enforced during every pytest run.

Guarantees:
  - Rerun-only visualization (zero Streamlit/Gradio/Plotly/WebGL/Matplotlib inside paxini_grip)
  - Zero *dashboard*.py files
  - Zero mock mode inside paxini_grip/rerun_ui.py
  - pyproject.toml declares rerun-sdk and no banned UI dependencies
"""
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verifier():
    path = REPO_ROOT / "scripts" / "verify_repo.py"
    spec = importlib.util.spec_from_file_location("verify_repo", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_rerun_only_policy_passes():
    mod = _load_verifier()
    errors = mod.check_rerun_only_policy(REPO_ROOT)
    assert errors == [], "Policy violations:\n" + "\n".join(errors)


def test_cli_help_parses_cleanly():
    mod = _load_verifier()
    errors = mod.check_syntax_and_cli(REPO_ROOT)
    assert errors == [], "Syntax/CLI violations:\n" + "\n".join(errors)
