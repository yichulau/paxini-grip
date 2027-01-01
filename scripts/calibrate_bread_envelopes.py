#!/usr/bin/env python3
"""Deterministic calibration script for Gen-5 per-class bread plausibility envelopes.

Regenerates ``DEFAULT_GEN5_BREAD_ENVELOPES`` in ``paxini_grip/challenge_runner.py`` strictly
from recorded training shifts (``2026-12-28`` and ``2026-12-29`` GOLD episodes, deduplicated
by ``raw_tactile_sha256`` / ``content_sha256``, excluding replays) in the pinned Hugging Face
snapshot (``YiChuLau/paxini-paper-bag-tactile-91hz``, revision ``f5e872b4``) against the frozen
``models/bakery_tacnet_v2.npz`` checkpoint. Never reads any held-out or negative session.

Per-class formulas (pooled 2F top-2 active fingers + 4F full views on training shifts):
  - ``max_ood_distance``          : ``round(min(global_ood_threshold, p95(predicted_class_ood_distance) * 1.35), 2)``
  - ``min_force_norm_compliance`` : ``round(p02(compliance_mm2_per_n * sqrt(max(peak_fz_n, 0.1))), 2)``
  - ``max_peak_fz_n``             : ``round(p99(peak_fz_n), 2)``
  - ``min_peak_area_mm2``         : ``20.0`` (physical ~10-taxel floor against tiny-area pokes)

Usage:
    .venv/bin/python scripts/calibrate_bread_envelopes.py \
        --hf-snapshot /Users/yclau/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \
        --model models/bakery_tacnet_v2.npz \
        --check
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.blind_classifier import evaluate_bag_entry_guard, extract_episode_tensors
from paxini_grip.tacnet_v2 import TacNetV2, load_tactile_model

DEFAULT_TRAIN_DATES: Tuple[str, ...] = ("2026-12-28", "2026-12-29")
DEFAULT_MIN_PEAK_AREA_MM2: float = 20.0
DEFAULT_OOD_SAFETY_MULTIPLIER: float = 1.35
DEFAULT_RECORD_PATH: Path = REPO_ROOT / "scripts" / "gen5_bread_envelopes.json"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def force_normalized_compliance(compliance_mm2_per_n: float, peak_fz_n: float) -> float:
    """Force-normalized compliance proxy ``compliance * sqrt(max(peak_fz_n, 0.1))``."""
    return float(compliance_mm2_per_n) * math.sqrt(max(float(peak_fz_n), 0.1))


def load_deduplicated_shift_views(
    hf_snapshot: Path,
    model: TacNetV2,
    dates: Sequence[str] = DEFAULT_TRAIN_DATES,
) -> Tuple[Dict[str, List[Dict[str, float]]], Dict[str, int]]:
    """Scan all shift zips for ``dates``, deduplicate by tactile SHA-256, and score 2F+4F views."""
    shifts_root = Path(hf_snapshot) / "shifts"
    if not shifts_root.is_dir():
        raise FileNotFoundError(f"Shifts directory not found under HF snapshot: {shifts_root}")

    date_set = set(dates)
    seen_sha: set[str] = set()
    per_class: Dict[str, List[Dict[str, float]]] = {c: [] for c in model.class_names}
    unique_by_class: Dict[str, int] = {c: 0 for c in model.class_names}

    for zp in sorted(shifts_root.rglob("*.zip")):
        if zp.parent.name not in date_set:
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            names = set(zf.namelist())
            for mn in sorted(n for n in names if n.endswith("manifest.json")):
                manifest = json.loads(zf.read(mn))
                fnames_m = list(manifest.get("finger_names") or [])
                if len(fnames_m) < 2:
                    continue
                parent = str(Path(mn).parent)
                prefix = "" if parent == "." else parent + "/"
                for ep_m in manifest.get("episodes", []):
                    if ep_m.get("data_quality_status") != "GOLD":
                        continue
                    sha = str(ep_m.get("raw_tactile_sha256") or ep_m.get("content_sha256") or "")
                    if sha and sha in seen_sha:
                        continue
                    cand = prefix + str(ep_m.get("npz_file") or "")
                    cand_m = prefix + str(ep_m.get("meta_file") or "")
                    if cand not in names or cand_m not in names:
                        continue
                    meta_ep = json.loads(zf.read(cand_m))
                    if meta_ep.get("is_replay"):
                        continue
                    joint = f"{meta_ep.get('product_identity')}|{meta_ep.get('freshness')}"
                    if joint not in per_class:
                        continue
                    if sha:
                        seen_sha.add(sha)
                    with np.load(io.BytesIO(zf.read(cand)), allow_pickle=False) as d:
                        ts = d["timestamps_s"]
                        tax = d["tactile_taxels"]
                        wr = d["resultant_wrench"]
                        met = d["contact_metrics"] if "contact_metrics" in d.files else None
                    nf = int(wr.shape[1])
                    if nf < 2:
                        continue
                    peaks = np.max(np.clip(wr[:, :, 2], 0.0, None), axis=0)
                    top2 = sorted(int(i) for i in np.argsort(peaks)[::-1][:2])

                    added_any = False
                    views: List[Tuple[np.ndarray, np.ndarray, Any]] = [
                        (tax[:, top2], wr[:, top2], met[:, top2] if (met is not None and met.ndim == 3) else None),
                    ]
                    if nf == 4:
                        views.append((tax, wr, met if (met is not None and met.ndim == 3) else None))

                    for v_tax, v_wr, v_met in views:
                        et = extract_episode_tensors(ts, v_tax, v_wr, v_met)
                        if not evaluate_bag_entry_guard(et).accepted:
                            continue
                        _, probs, z, _, _ = model.forward_episode(et)
                        pred_idx = int(np.argmax(probs))
                        pred_ood = model.mahalanobis_distance(
                            z,
                            centroids=model.class_centroids[pred_idx : pred_idx + 1],
                        )
                        comp = float(et.summary["compliance_mm2_per_n"])
                        pk_fz = float(et.summary["peak_fz_n"])
                        per_class[joint].append(
                            {
                                "predicted_class_ood_distance": float(pred_ood),
                                "compliance_mm2_per_n": comp,
                                "force_norm_compliance": force_normalized_compliance(comp, pk_fz),
                                "peak_fz_n": pk_fz,
                            }
                        )
                        added_any = True
                    if added_any:
                        unique_by_class[joint] += 1

    return per_class, unique_by_class


def calibrate_envelopes(
    hf_snapshot: Path,
    model_path: Path,
    dates: Sequence[str] = DEFAULT_TRAIN_DATES,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, int]]:
    """Compute exact per-class envelopes from training shifts and frozen TacNetV2 weights."""
    model = load_tactile_model(model_path)
    if not isinstance(model, TacNetV2):
        raise TypeError(f"Expected TacNetV2 checkpoint, got {type(model).__name__}")
    global_ood_thr = float(model.ood_threshold[0])
    per_class, unique_by_class = load_deduplicated_shift_views(hf_snapshot, model, dates=dates)

    envelopes: Dict[str, Dict[str, float]] = {}
    for cls_name in model.class_names:
        rows = per_class[cls_name]
        if not rows:
            raise ValueError(f"No training GOLD episodes found for class {cls_name!r} in dates={dates}")
        oods = np.array([r["predicted_class_ood_distance"] for r in rows], dtype=np.float64)
        fn_comps = np.array([r["force_norm_compliance"] for r in rows], dtype=np.float64)
        fzs = np.array([r["peak_fz_n"] for r in rows], dtype=np.float64)
        envelopes[cls_name] = {
            "max_ood_distance": round(min(global_ood_thr, float(np.percentile(oods, 95)) * DEFAULT_OOD_SAFETY_MULTIPLIER), 2),
            "min_force_norm_compliance": round(float(np.percentile(fn_comps, 2)), 2),
            "max_peak_fz_n": round(float(np.percentile(fzs, 99)), 2),
            "min_peak_area_mm2": DEFAULT_MIN_PEAK_AREA_MM2,
            "n_views": int(len(rows)),
            "n_unique_episodes": int(unique_by_class[cls_name]),
        }
    return envelopes, unique_by_class


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate Gen-5 per-class bread plausibility envelopes.")
    parser.add_argument(
        "--hf-snapshot",
        type=Path,
        default=Path(
            "/Users/yclau/.cache/paxini-hf-shared/"
            "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/"
            "f5e872b406ffda029930e7fd7c828658adadd386"
        ),
        help="Path to pinned HF dataset snapshot containing shifts/",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/bakery_tacnet_v2.npz"),
        help="Frozen TacNetV2 checkpoint (.npz)",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=list(DEFAULT_TRAIN_DATES),
        help="Training shift date folders under shifts/ (default: 2026-12-28 2026-12-29)",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=DEFAULT_RECORD_PATH,
        help="Committed calibration record JSON (default: scripts/gen5_bread_envelopes.json)",
    )
    parser.add_argument(
        "--write-record",
        action="store_true",
        help="Write the calibrated JSON payload to --record",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that DEFAULT_GEN5_BREAD_ENVELOPES and --record match regenerated values exactly",
    )
    args = parser.parse_args(argv)

    envelopes, unique_by_class = calibrate_envelopes(args.hf_snapshot, args.model, dates=args.dates)
    payload: Dict[str, Any] = {
        "dataset_repo": "YiChuLau/paxini-paper-bag-tactile-91hz",
        "dataset_revision": args.hf_snapshot.name,
        "model_path": str(args.model),
        "model_sha256": _file_sha256(args.model),
        "dates": list(args.dates),
        "unique_episodes": unique_by_class,
        "envelopes": envelopes,
    }
    print(json.dumps(payload, indent=2))
    if args.write_record:
        args.record.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote calibration record: {args.record}")

    if args.check:
        from paxini_grip.challenge_runner import DEFAULT_GEN5_BREAD_ENVELOPES

        mismatches: List[str] = []
        for cls_name, cal in envelopes.items():
            shipped = DEFAULT_GEN5_BREAD_ENVELOPES.get(cls_name)
            if shipped is None:
                mismatches.append(f"Missing shipped envelope for {cls_name!r}")
                continue
            for field in ("max_ood_distance", "min_force_norm_compliance", "max_peak_fz_n", "min_peak_area_mm2"):
                got = float(getattr(shipped, field))
                exp = float(cal[field])
                if abs(got - exp) > 1e-6:
                    mismatches.append(f"{cls_name}.{field}: shipped={got} != calibrated={exp}")
        if args.record.is_file():
            committed = json.loads(args.record.read_text(encoding="utf-8"))
            if committed.get("model_sha256") != payload["model_sha256"]:
                mismatches.append(
                    f"record.model_sha256={committed.get('model_sha256')} != {payload['model_sha256']}"
                )
            comm_envs = committed.get("envelopes") or {}
            for cls_name, cal in envelopes.items():
                rec_c = comm_envs.get(cls_name)
                if rec_c is None:
                    mismatches.append(f"Missing record envelope for {cls_name!r}")
                    continue
                for field in ("max_ood_distance", "min_force_norm_compliance", "max_peak_fz_n", "min_peak_area_mm2"):
                    if abs(float(rec_c[field]) - float(cal[field])) > 1e-6:
                        mismatches.append(f"record.{cls_name}.{field}: {rec_c[field]} != calibrated={cal[field]}")
        else:
            mismatches.append(f"Calibration record not found: {args.record}")
        if mismatches:
            print("MISMATCH between shipped DEFAULT_GEN5_BREAD_ENVELOPES/record and regenerated constants:", file=sys.stderr)
            for m in mismatches:
                print(f"  - {m}", file=sys.stderr)
            return 1
        print("OK: shipped DEFAULT_GEN5_BREAD_ENVELOPES and committed record match calibrated constants exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
