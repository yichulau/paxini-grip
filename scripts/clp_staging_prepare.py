#!/usr/bin/env python3
"""Prepare Isolated Staging Historical-TRAIN Repack for /var/lib/paxini/clp-staging (P0-B).

Reads local copies of immutable Hugging Face ``f5e872b4`` shift archives alongside the
canonical historical split manifest
(``reports/ws_b/manifests/partition_6class_conservative_f5e872b4.json``,
SHA-256 ``2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282``), selects
STRICTLY canonical historical **TRAIN** episodes spanning all 6 bread classes (NEVER
``independent_val``, ``untouched_final_holdout``, ``embargo_buffer``,
``quarantined_dec28_disputed``, or ``quarantined_3f_hardware_confound``), and repackages
them into ``<out-dir>/shifts/`` with explicit staging provenance markers:

  - ``is_staging: true`` and ``staging_source_mode: "hf_historical_train_repack"``
  - New staging fingerprint & local staging manifest with ``local_staging_sha256``
    (explicitly labeled local, NEVER claiming to match HF)
  - Per-episode ``staging_source_provenance`` mapping each episode's original
    ``raw_tactile_sha256`` to its immutable HF ``f5e872b4`` archive path + real HF SHA-256.

Production (``is_staging=False``) unconditionally hard-refuses any archive emitted by this
script. Staging evaluation results on this repack are strictly pipeline verification
(``staging_not_generalization_claim: true``), NEVER a generalization claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.clp_production import (
    DEFAULT_HISTORICAL_SPLITS_PATH,
    _sha256_file,
    load_canonical_historical_train_sets,
    load_forbidden_historical_non_train_sets,
)
from paxini_grip.clp_queue import atomic_write_json, utc_now_iso
from paxini_grip.episode_qc import QCConfig
from paxini_grip.prospective_admission import (
    BREAD_CLASSES_6,
    HISTORICAL_HF_REVISION,
    HISTORICAL_SPLIT_SHA256,
    STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    StagingIsolationError,
    _evaluate_single_episode_qc,
    discover_shift_episodes,
    load_historical_split_index,
)

STAGING_REPACK_MANIFEST_SCHEMA: str = "paxini_clp_staging_repack_manifest_v1"
DEFAULT_HF_DATASET: str = "YiChuLau/paxini-paper-bag-tactile-91hz"


def _assert_safe_staging_out_dir(out_dir: Path) -> Path:
    """Refuse writing staging repack files inside repo data/models or production CLP dirs."""
    resolved = Path(out_dir).resolve()
    repo_res = REPO_ROOT.resolve()
    for forbidden in (repo_res / "data", repo_res / "models", Path("/var/lib/paxini/clp").resolve()):
        try:
            resolved.relative_to(forbidden)
            raise StagingIsolationError(
                f"Refusing to write staging repack into protected path {resolved} "
                f"(inside {forbidden}); use an isolated staging directory such as "
                "/var/lib/paxini/clp-staging or a temp directory."
            )
        except ValueError:
            pass
    return resolved


def _infer_hf_archive_rel_path(zip_path: Path, source_root: Optional[Path] = None) -> str:
    """Infer canonical HF relative archive path (e.g. ``shifts/2026-12-29/<name>.zip``)."""
    zp = zip_path.resolve()
    if source_root is not None:
        try:
            rel = zp.relative_to(source_root.resolve()).as_posix()
            if rel.startswith("shifts/"):
                return rel
        except ValueError:
            pass
    parts = zp.parts
    for i, part in enumerate(parts):
        if part == "shifts" and i + 1 < len(parts):
            return "/".join(parts[i:])
    # Fallback: infer date folder from YYYYMMDD_ filename prefix
    name = zp.name
    if len(name) >= 9 and name[:8].isdigit() and name[8] == "_":
        d_str = f"{name[:4]}-{name[4:6]}-{name[6:8]}"
        return f"shifts/{d_str}/{name}"
    return f"shifts/{name}"


def _extract_raw_member_bytes(zip_path: Path, npz_rel_path: str) -> bytes:
    with zipfile.ZipFile(zip_path, "r") as zf:
        return zf.read(npz_rel_path)


def prepare_staging_historical_train_repack(
    *,
    source_archives: Sequence[Path],
    out_dir: Path,
    historical_splits: Path = DEFAULT_HISTORICAL_SPLITS_PATH,
    source_root: Optional[Path] = None,
    hf_dataset: str = DEFAULT_HF_DATASET,
    hf_revision: str = HISTORICAL_HF_REVISION,
    max_per_class: int = 0,
    qc_filter: bool = True,
    require_all_6_classes: bool = True,
    archive_name: str = "staging_hf_historical_train_repack.zip",
) -> Dict[str, Any]:
    """Build an isolated staging repack strictly from canonical historical TRAIN episodes.

    Returns the written ``staging_repack_manifest.json`` summary dictionary.
    """
    out_root = _assert_safe_staging_out_dir(out_dir)
    shifts_out = out_root / "shifts"
    shifts_out.mkdir(parents=True, exist_ok=True)

    # 1. Verify canonical historical splits SHA-256 (2570726190...) & exact bucket counts fail-closed
    hist_index = load_historical_split_index(historical_splits, require_canonical=True)
    if not hist_index.matches_canonical_sha256:
        raise ValueError(
            f"Historical splits {historical_splits} does not match canonical SHA-256 "
            f"{HISTORICAL_SPLIT_SHA256}"
        )

    splits_doc = json.loads(Path(historical_splits).read_text(encoding="utf-8"))
    train_rows = list((splits_doc.get("splits") or {}).get("train") or [])
    train_by_sha: Dict[str, Dict[str, Any]] = {
        str(r["raw_tactile_sha256"]).strip().lower(): dict(r)
        for r in train_rows
        if isinstance(r, Mapping) and str(r.get("raw_tactile_sha256") or "").strip()
    }
    forb_sids, forb_raw_shas, forb_act_shas = load_forbidden_historical_non_train_sets(historical_splits)
    _, canon_train_shas, _ = load_canonical_historical_train_sets(historical_splits)
    empty_hist = load_historical_split_index(None, require_canonical=False)
    qc_cfg = QCConfig()

    # 2. Scan source archives and match ONLY canonical historical TRAIN episodes
    resolved_sources: List[Tuple[Path, str, str]] = []
    for sp in sorted({Path(p).resolve() for p in source_archives}):
        if not sp.exists() or not sp.is_file():
            raise FileNotFoundError(f"Source archive not found: {sp}")
        hf_rel = _infer_hf_archive_rel_path(sp, source_root=source_root)
        real_hf_sha = _sha256_file(sp).lower()
        resolved_sources.append((sp, hf_rel, real_hf_sha))

    if not resolved_sources:
        raise ValueError("No source archives provided for staging repack.")

    selected_items: List[Dict[str, Any]] = []
    seen_raw_shas: Set[str] = set()
    per_class_counts: Counter[str] = Counter()
    skipped_non_train = 0
    skipped_qc = 0
    used_hf_archives: Dict[str, str] = {}

    for zp, hf_rel, real_hf_sha in resolved_sources:
        discovered = discover_shift_episodes(zp)
        discovered.sort(key=lambda e: (e.episode_id, e.npz_rel_path, e.raw_tactile_sha256))
        for ep in discovered:
            rsha = str(ep.raw_tactile_sha256 or "").strip().lower()
            asha = str(ep.active_contact_tactile_sha256 or "").strip().lower()
            if not rsha or rsha in seen_raw_shas:
                continue

            # Strictly exclude EVERY non-train bucket (val, holdout, embargo, dec28, 3f)
            if rsha in forb_raw_shas or (asha and asha in forb_act_shas):
                skipped_non_train += 1
                continue
            train_entry = train_by_sha.get(rsha)
            if train_entry is None or rsha not in canon_train_shas:
                skipped_non_train += 1
                continue

            phys_id = str(train_entry.get("physical_specimen_id") or "").strip()
            if phys_id.lower() in forb_sids:
                skipped_non_train += 1
                continue

            joint_cls = str(train_entry.get("joint_class") or "").strip().lower()
            if joint_cls not in BREAD_CLASSES_6:
                continue
            if max_per_class > 0 and per_class_counts[joint_cls] >= int(max_per_class):
                continue

            if qc_filter:
                dom, canon_lbl, parsed_ident, qc_reasons, _fnames, _diag = _evaluate_single_episode_qc(
                    ep,
                    is_staging=False,
                    historical_index=empty_hist,
                    qc_config=qc_cfg,
                    verified_historical_train_shas=canon_train_shas,
                )
                if qc_reasons or parsed_ident is None or canon_lbl is None or dom != "bread":
                    skipped_qc += 1
                    continue

            seen_raw_shas.add(rsha)
            per_class_counts[joint_cls] += 1
            used_hf_archives[hf_rel] = real_hf_sha
            selected_items.append(
                {
                    "ep": ep,
                    "zip_path": zp,
                    "hf_archive_path": hf_rel,
                    "hf_archive_sha256": real_hf_sha,
                    "train_entry": train_entry,
                    "joint_class": joint_cls,
                    "raw_tactile_sha256": rsha,
                }
            )

    missing_classes = [c for c in BREAD_CLASSES_6 if per_class_counts.get(c, 0) == 0]
    if require_all_6_classes and missing_classes:
        raise ValueError(
            f"Staging historical TRAIN repack is missing bread class(es): {missing_classes} "
            f"(selected counts: {dict(sorted(per_class_counts.items()))})"
        )
    if not selected_items:
        raise ValueError("No canonical historical TRAIN episodes matched from provided source archives.")

    # 3. Compute new staging fingerprint over selected (episode_id, raw_tactile_sha256, joint_class)
    fp_rows = sorted(
        (
            str(it["ep"].episode_id),
            str(it["raw_tactile_sha256"]),
            str(it["joint_class"]),
            str(it["train_entry"].get("physical_specimen_id") or ""),
        )
        for it in selected_items
    )
    staging_fp = hashlib.sha256(
        b"paxini_staging_repack_fp_v1\n"
        + json.dumps(fp_rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()

    # 4. Write repackaged staging zip into <out-dir>/shifts/<archive_name>
    now_iso = utc_now_iso()
    repack_zip_path = shifts_out / archive_name
    tmp_zip_path = repack_zip_path.with_name(f".{repack_zip_path.name}.tmp")

    manifest_episodes: List[Dict[str, Any]] = []
    episode_provenance: Dict[str, Dict[str, Any]] = {}
    finger_names_common: List[str] = list(
        selected_items[0]["ep"].meta.get("finger_names")
        or selected_items[0]["train_entry"].get("finger_names")
        or ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    )

    try:
        with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for idx, it in enumerate(selected_items, start=1):
                ep = it["ep"]
                rsha = it["raw_tactile_sha256"]
                train_entry = it["train_entry"]
                hf_arch_path = it["hf_archive_path"]
                hf_arch_sha = it["hf_archive_sha256"]
                stg_ep_id = f"stg_tr_{idx:04d}_{rsha[:8]}"
                npz_rel = f"episodes/{stg_ep_id}.npz"
                meta_rel = f"episodes/{stg_ep_id}_meta.json"

                npz_bytes = _extract_raw_member_bytes(it["zip_path"], ep.npz_rel_path)
                zout.writestr(npz_rel, npz_bytes)

                ep_prov = {
                    "original_raw_tactile_sha256": rsha,
                    "original_episode_id": str(ep.episode_id),
                    "canonical_historical_split": "train",
                    "hf_dataset": str(hf_dataset),
                    "hf_revision": str(hf_revision),
                    "hf_archive_path": hf_arch_path,
                    "hf_archive_sha256": hf_arch_sha,
                }
                meta_out = dict(ep.meta)
                meta_out["episode_id"] = stg_ep_id
                meta_out["npz_file"] = npz_rel
                meta_out["meta_file"] = meta_rel
                meta_out["is_staging"] = True
                meta_out["staging_source_mode"] = STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
                meta_out["staging_not_generalization_claim"] = True
                meta_out["staging_source_provenance"] = ep_prov
                meta_out["raw_tactile_sha256"] = rsha
                if ep.active_contact_tactile_sha256:
                    meta_out["active_contact_tactile_sha256"] = ep.active_contact_tactile_sha256
                if not meta_out.get("finger_names"):
                    meta_out["finger_names"] = list(finger_names_common)
                if not meta_out.get("physical_specimen_id"):
                    meta_out["physical_specimen_id"] = str(train_entry.get("physical_specimen_id") or "")

                zout.writestr(meta_rel, json.dumps(meta_out, indent=2, sort_keys=True) + "\n")

                manifest_episodes.append(
                    {
                        "episode_id": stg_ep_id,
                        "physical_specimen_id": str(meta_out.get("physical_specimen_id") or ""),
                        "npz_file": npz_rel,
                        "meta_file": meta_rel,
                        "raw_tactile_sha256": rsha,
                        "active_contact_tactile_sha256": str(ep.active_contact_tactile_sha256 or ""),
                        "joint_class": it["joint_class"],
                        "is_staging": True,
                        "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                        "staging_source_provenance": ep_prov,
                    }
                )
                episode_provenance[rsha] = {
                    **ep_prov,
                    "staging_episode_id": stg_ep_id,
                    "physical_specimen_id": str(meta_out.get("physical_specimen_id") or ""),
                    "joint_class": it["joint_class"],
                }

            hf_source_archives_list = [
                {"hf_path": p, "sha256": sha}
                for p, sha in sorted(used_hf_archives.items())
            ]
            inner_manifest = {
                "schema": "paxini_visuo_tactile_v2",
                "is_staging": True,
                "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                "staging_not_generalization_claim": True,
                "staging_fingerprint": staging_fp,
                "hf_dataset": str(hf_dataset),
                "hf_revision": str(hf_revision),
                "hf_source_archives": hf_source_archives_list,
                "finger_names": finger_names_common,
                "n_taxels_per_finger": 85,
                "episode_count": len(manifest_episodes),
                "packed_at_utc": now_iso,
                "episodes": manifest_episodes,
            }
            zout.writestr("manifest.json", json.dumps(inner_manifest, indent=2, sort_keys=True) + "\n")

            shift_meta = {
                "shift_id": f"staging-hf-train-repack-{staging_fp[:12]}",
                "is_staging": True,
                "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
                "staging_not_generalization_claim": True,
                "staging_fingerprint": staging_fp,
                "hf_dataset": str(hf_dataset),
                "hf_revision": str(hf_revision),
                "canonical_historical_split_sha256": HISTORICAL_SPLIT_SHA256,
                "hf_source_archives": hf_source_archives_list,
                "packed_at_utc": now_iso,
                "episode_count": len(manifest_episodes),
            }
            zout.writestr("shift_meta.json", json.dumps(shift_meta, indent=2, sort_keys=True) + "\n")

        tmp_zip_path.replace(repack_zip_path)
    finally:
        if tmp_zip_path.exists():
            try:
                tmp_zip_path.unlink()
            except OSError:
                pass

    local_staging_sha256 = _sha256_file(repack_zip_path).lower()
    repack_manifest = {
        "schema": STAGING_REPACK_MANIFEST_SCHEMA,
        "generated_at_utc": now_iso,
        "is_staging": True,
        "staging_source_mode": STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
        "staging_not_generalization_claim": True,
        "staging_fingerprint": staging_fp,
        "canonical_historical_splits_path": str(Path(historical_splits).resolve()),
        "canonical_historical_split_sha256": HISTORICAL_SPLIT_SHA256,
        "zero_non_train_verified": True,
        "hf_dataset": str(hf_dataset),
        "hf_revision": str(hf_revision),
        "hf_source_archives": [
            {"hf_path": p, "sha256": sha}
            for p, sha in sorted(used_hf_archives.items())
        ],
        "local_staging_archive": {
            "path": str(repack_zip_path),
            "rel_path": repack_zip_path.relative_to(out_root).as_posix(),
            "local_staging_sha256": local_staging_sha256,
            "matches_hf_archive_sha256": False,
        },
        "counts": {
            "selected_episodes": len(selected_items),
            "skipped_non_train_episodes": skipped_non_train,
            "skipped_qc_episodes": skipped_qc,
            "per_class": {c: int(per_class_counts.get(c, 0)) for c in BREAD_CLASSES_6},
        },
        "episode_provenance": episode_provenance,
    }
    manifest_out_path = out_root / "staging_repack_manifest.json"
    atomic_write_json(manifest_out_path, repack_manifest)
    repack_manifest["manifest_path"] = str(manifest_out_path)
    return repack_manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Prepare an isolated staging repack strictly from canonical historical TRAIN "
            "recordings spanning all 6 bread classes (NEVER val/holdout/embargo/quarantine)."
        )
    )
    p.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Directory containing local copies of HF f5e872b4 shift .zip archives.",
    )
    p.add_argument(
        "--source-archive",
        action="append",
        type=Path,
        default=[],
        help="Explicit local copy of an HF f5e872b4 shift .zip archive (repeatable).",
    )
    p.add_argument(
        "--historical-splits",
        type=Path,
        default=DEFAULT_HISTORICAL_SPLITS_PATH,
        help="Path to canonical partition_6class_conservative_f5e872b4.json (SHA-256 verified).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Isolated staging output directory (e.g. /var/lib/paxini/clp-staging).",
    )
    p.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET,
        help="Immutable HF dataset repo ID for provenance metadata.",
    )
    p.add_argument(
        "--hf-revision",
        type=str,
        default=HISTORICAL_HF_REVISION,
        help="Pinned 40-char HF revision for source provenance (default: f5e872b4...).",
    )
    p.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional cap on episodes per bread class (0 = include all matching TRAIN episodes).",
    )
    p.add_argument(
        "--no-qc-filter",
        action="store_true",
        help="Disable P0-A QC pre-filter when selecting canonical historical TRAIN episodes.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sources: List[Path] = list(args.source_archive or [])
    if args.source_dir is not None:
        sdir = Path(args.source_dir)
        if not sdir.exists():
            parser.error(f"--source-dir does not exist: {sdir}")
        for zp in sorted(sdir.rglob("*.zip")):
            if zp.is_file() and ".tmp." not in zp.name:
                sources.append(zp)

    if not sources:
        parser.error("Provide --source-dir and/or at least one --source-archive.")

    summary = prepare_staging_historical_train_repack(
        source_archives=sources,
        out_dir=args.out_dir,
        historical_splits=args.historical_splits,
        source_root=args.source_dir,
        hf_dataset=args.hf_dataset,
        hf_revision=args.hf_revision,
        max_per_class=int(args.max_per_class),
        qc_filter=not bool(args.no_qc_filter),
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "staging_source_mode": summary["staging_source_mode"],
                "staging_fingerprint": summary["staging_fingerprint"],
                "local_staging_archive": summary["local_staging_archive"],
                "hf_source_archives": summary["hf_source_archives"],
                "counts": summary["counts"],
                "manifest_path": summary["manifest_path"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
