#!/usr/bin/env python3
"""Administrative worker provisioning script (separated from everyday worker operation).

Configures device ID, factory/site ID, default language, product catalog, optional
private Hugging Face sync repos, and optional restricted-permission HF token.
Workers never run this script or type API tokens.

Usage:
    .venv/bin/python scripts/provision_worker.py \
        --device-id glove_01 \
        --site-id bakery_line_a \
        --language en \
        --dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz \
        --hf-token-env HF_TOKEN
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

from paxini_grip.worker_lifecycle import (
    DEFAULT_PRODUCT_CATALOG,
    SUPPORTED_LANGUAGES,
    WorkerPaths,
    provision_worker,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device-id", required=True, help="Unique glove/workstation ID (e.g. glove_01).")
    ap.add_argument("--site-id", required=True, help="Factory or bakery site ID (e.g. bakery_line_a).")
    ap.add_argument(
        "--language",
        default="en",
        choices=list(SUPPORTED_LANGUAGES),
        help="Default worker UI language code (default: en).",
    )
    ap.add_argument(
        "--products",
        default=None,
        help="Comma-separated product catalog labels (default: 7-class bakery catalog).",
    )
    ap.add_argument("--model-repo", default="", help="Optional private HF model repo ID (not required for dataset-only sync).")
    ap.add_argument(
        "--dataset-repo",
        default="YiChuLau/paxini-paper-bag-tactile-91hz",
        help="HF shift dataset repo ID (default: YiChuLau/paxini-paper-bag-tactile-91hz; pass '' for offline-only).",
    )
    ap.add_argument(
        "--hf-token",
        default=None,
        help="Optional private HF token (prefer --hf-token-env to avoid shell history).",
    )
    ap.add_argument(
        "--hf-token-env",
        default=None,
        help="Read private HF token from this environment variable (e.g. HF_TOKEN).",
    )
    ap.add_argument(
        "--macos-keychain",
        action="store_true",
        help="Store optional private HF token in macOS login Keychain when available.",
    )
    ap.add_argument("--update-manifest-url", default="", help="Optional versioned update manifest URL/path.")
    ap.add_argument("--worker-mode", choices=["worker", "collect", "game"], default="worker")
    ap.add_argument(
        "--seed-model",
        type=Path,
        default=Path("models/paper_bag_tacnet.npz"),
        help="Optional local baseline TacNet91Hz .npz to seed as initial release.",
    )
    ap.add_argument("--worker-home", type=Path, default=None, help="Override worker data directory.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    token = args.hf_token
    if not token and args.hf_token_env:
        token = os.environ.get(args.hf_token_env, "").strip() or None

    products = (
        [p.strip() for p in args.products.split(",") if p.strip()]
        if args.products
        else list(DEFAULT_PRODUCT_CATALOG)
    )
    paths = WorkerPaths.resolve(args.worker_home)
    result = provision_worker(
        paths,
        device_id=args.device_id,
        site_id=args.site_id,
        default_language=args.language,
        product_catalog=products,
        hf_model_repo=args.model_repo,
        hf_dataset_repo=args.dataset_repo,
        hf_token=token,
        use_macos_keychain=args.macos_keychain,
        update_manifest_url=args.update_manifest_url,
        worker_mode=args.worker_mode,
        seed_model_path=args.seed_model if args.seed_model and args.seed_model.exists() else None,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
