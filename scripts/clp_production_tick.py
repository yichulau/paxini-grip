#!/usr/bin/env python3
"""Production CLP Tick Orchestrator Entrypoint.

Convenience wrapper around ``scripts/clp_loop.py --production-chain`` that executes
the full end-to-end production CLP pipeline:
  resolve+freeze exact 40-char HF revision -> legacy inbox scoping
  (HISTORICAL_NOT_PROSPECTIVE) -> prospective admission (clp_admit) ->
  deterministic trigger -> enqueue -> dispatch outbox bundle -> ingest results ->
  clp_eval (Gen 5 + B'/C'/E' + Mechanical Baseline on DEVELOPMENT_VALIDATION only) ->
  Bahasa Indonesia active-learning tasks -> atomic dashboard.json.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.clp_loop import main as clp_loop_main


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--production-chain" not in raw:
        raw.insert(0, "--production-chain")
    return clp_loop_main(raw)


if __name__ == "__main__":
    raise SystemExit(main())
