#!/usr/bin/env python3
"""Reusable Continuous Learning Pipeline (CLP) Colab GPU Training & Staging Evaluator.

Designed for isolated, reproducible, fail-closed training and evaluation on Colab GPU
(e.g. NVIDIA L4 via Antigravity Colab MCP) with atomic checkpoint saving & resume.

Safety & Integrity Guarantees:
  1. Verifies the SHA-256 of ``partition_6class_conservative_f5e872b4.json`` before
     touching any recording (fail-closed).
  2. HARD GUARD: Never reads, copies, extracts, trains on, or evaluates on:
       - ``untouched_final_holdout`` (440 episodes)
       - ``independent_val`` (475 episodes)
       - ``embargo_buffer`` (70 episodes)
       - ``quarantined_dec28_disputed`` (228 episodes)
       - ``quarantined_3f_hardware_confound`` (136 episodes)
  3. Operates strictly inside ``--staging-root`` (default ``/content/paxini_clp_staging``);
     never mutates ``/content/paxini_ces_ws_d``, production models, or source shift dirs.
  4. Never auto-promotes or overwrites the champion model (Gen 5 stays champion unless
     explicitly approved by YC).
  5. Supports atomic mid-training checkpointing (``WAITING_FOR_GPU`` state on disconnect
     or simulated pause) and lossless ``--resume`` with dataset-fingerprint verification.
  6. Disables TF32 on Ada/Ampere GPUs for exact FP32 PyTorch<->NumPy parity (< 1e-5).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _cand_repo in (REPO_ROOT, Path(os.environ.get("PAXINI_REPO_DIR", "/content/paxini-grip"))):
    if (_cand_repo / "paxini_grip").is_dir() and str(_cand_repo) not in sys.path:
        sys.path.insert(0, str(_cand_repo))

EXPECTED_P6_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
CLASSES_6: Tuple[str, ...] = (
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
)
PRODUCTS_3: Tuple[str, ...] = ("croissant", "soft_bun", "white_sandwich_bread")
FRESHNESS_2: Tuple[str, ...] = ("verified_fresh", "verified_stale")

ID_SKU_LABEL: Dict[str, str] = {
    "croissant|verified_fresh": "Croissant SEGAR (Fresh)",
    "croissant|verified_stale": "Croissant BASI / LAMA (Stale)",
    "soft_bun|verified_fresh": "Roti Lembut / Soft Bun SEGAR (Fresh)",
    "soft_bun|verified_stale": "Roti Lembut / Soft Bun BASI / LAMA (Stale)",
    "white_sandwich_bread|verified_fresh": "Roti Tawar / White Sandwich Bread SEGAR (Fresh)",
    "white_sandwich_bread|verified_stale": "Roti Tawar / White Sandwich Bread BASI / LAMA (Stale)",
}

FORBIDDEN_SPLIT_BUCKETS: Tuple[str, ...] = (
    "untouched_final_holdout",
    "independent_val",
    "embargo_buffer",
    "quarantined_dec28_disputed",
    "quarantined_3f_hardware_confound",
)

STAGING_BUCKETS: Tuple[str, ...] = (
    "staging_train",
    "staging_dev_val",
    "staging_locked_eval",
)

FORBIDDEN_STAGING_ROOT_SEGMENTS: Tuple[str, ...] = (
    "paxini_ces_ws_d",
    "unpacked_shifts",
)

GEN5_PRETRAIN_OVERLAP_DISCLOSURE = (
    "CONTAMINATED_PRETRAIN_OVERLAP: Gen 5's training set included these historical "
    "recordings (358/475 [75.4%] historical independent_val overlap + all 890 historical "
    "splits['train'] recordings, from which staging_train and staging_dev_val are copied). "
    "Any candidate initialized from Gen 5 weights evaluated on staging_dev_val is "
    "contaminated by pre-training overlap and CANNOT establish promotion eligibility; "
    "verdict MUST be INCONCLUSIVE_PRETRAIN_OVERLAP until evaluated on clean post-cutoff "
    "prospective data."
)


# ---------------------------------------------------------------------------
# Generic hashing, atomic I/O, and canonical dataset fingerprinting
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def validate_staging_root_isolated(
    staging_root: Path,
    *,
    protected_dirs: Sequence[Path] = (),
) -> Path:
    """Fail-closed guard ensuring --staging-root is strictly outside WS-D / source shifts."""
    staging_resolved = Path(staging_root).expanduser().resolve()
    if staging_resolved == staging_resolved.parent:
        raise ValueError(f"FAIL-CLOSED: --staging-root cannot be filesystem root: {staging_resolved}")
    if staging_resolved == Path.home().resolve():
        raise ValueError(f"FAIL-CLOSED: --staging-root cannot be home directory: {staging_resolved}")

    lowered_parts = {part.lower() for part in staging_resolved.parts}
    for seg in FORBIDDEN_STAGING_ROOT_SEGMENTS:
        if seg in lowered_parts:
            raise ValueError(
                f"FAIL-CLOSED: --staging-root ({staging_resolved}) lies inside forbidden "
                f"WS-D / source shift path segment '{seg}'."
            )

    canonical_protected: List[Path] = [
        Path("/content/paxini_ces_ws_d"),
        Path("/content/unpacked_shifts"),
        REPO_ROOT,
    ]
    for p in protected_dirs:
        if p is not None:
            canonical_protected.append(Path(p))

    for prot in canonical_protected:
        prot_resolved = prot.expanduser().resolve()
        if (
            staging_resolved == prot_resolved
            or staging_resolved.is_relative_to(prot_resolved)
            or prot_resolved.is_relative_to(staging_resolved)
        ):
            raise ValueError(
                f"FAIL-CLOSED: --staging-root ({staging_resolved}) overlaps protected "
                f"directory ({prot_resolved}); refusing any write or rmtree."
            )
    return staging_resolved


def compute_dataset_fingerprint(records: Sequence[Mapping[str, Any]]) -> str:
    """Canonical order-independent SHA-256 over unique admitted specimen/recording identities."""
    canonical_rows = sorted(
        {
            (
                str(r["raw_tactile_sha256"]).strip().lower(),
                str(r["active_contact_tactile_sha256"]).strip().lower(),
                str(r["physical_specimen_id"]).strip(),
                str(r["joint_class"]).strip(),
            )
            for r in records
        }
    )
    payload = json.dumps(
        {
            "schema": "paxini_clp_dataset_fingerprint_v1",
            "n_records": len(canonical_rows),
            "records": canonical_rows,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_backbone_fingerprint(np_model: Any) -> str:
    if hasattr(np_model, "backbone_fingerprint"):
        return str(np_model.backbone_fingerprint())
    from paxini_grip.tacnet_v2 import REQUIRED_V2_WEIGHT_KEYS

    h = hashlib.sha256()
    h.update(b"paxini_backbone:TacNetV2\x00")
    header = json.dumps(
        {
            "model_type": "TacNetV2",
            "schema": str(np_model.schema),
            "architecture": str(np_model.architecture),
            "model_generation": int(np_model.model_generation),
            "class_names": list(np_model.class_names),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    h.update(f"header:{len(header)}:".encode("ascii"))
    h.update(header)
    for k in REQUIRED_V2_WEIGHT_KEYS:
        arr = np.ascontiguousarray(getattr(np_model, k), dtype="<f4")
        raw = arr.tobytes()
        h.update(f"\x00{k}:{','.join(str(d) for d in arr.shape)}:{len(raw)}:".encode("utf-8"))
        h.update(raw)
    return h.hexdigest()


def compute_canonical_model_sha256(weights: Mapping[str, np.ndarray]) -> str:
    from paxini_grip.tacnet_v2 import REQUIRED_V2_WEIGHT_KEYS

    h = hashlib.sha256()
    for k in sorted(REQUIRED_V2_WEIGHT_KEYS):
        arr = np.ascontiguousarray(weights[k], dtype="<f4")
        h.update(f"{k}:{','.join(str(d) for d in arr.shape)}:".encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def load_verified_partition_manifest(
    split_manifest_path: Path,
    expected_sha256: str = EXPECTED_P6_SHA256,
) -> Tuple[Dict[str, Any], str]:
    actual_sha = file_sha256(split_manifest_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"FAIL-CLOSED: split manifest SHA-256 mismatch at {split_manifest_path}: "
            f"actual={actual_sha} != expected={expected_sha256}"
        )
    data = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    return data, actual_sha


def collect_forbidden_identities(partition_manifest: Mapping[str, Any]) -> Dict[str, set[str]]:
    splits = partition_manifest["splits"]
    forbidden_raw: set[str] = set()
    forbidden_active: set[str] = set()
    forbidden_specimens: set[str] = set()
    per_bucket: Dict[str, int] = {}
    for bucket in FORBIDDEN_SPLIT_BUCKETS:
        rows = splits.get(bucket, [])
        per_bucket[bucket] = len(rows)
        for r in rows:
            forbidden_raw.add(str(r["raw_tactile_sha256"]).strip().lower())
            forbidden_active.add(str(r["active_contact_tactile_sha256"]).strip().lower())
            forbidden_specimens.add(str(r["physical_specimen_id"]).strip())
    return {
        "raw_sha": forbidden_raw,
        "active_sha": forbidden_active,
        "specimen_id": forbidden_specimens,
        "bucket_counts": per_bucket,  # type: ignore[dict-item]
    }


def assert_zero_forbidden_overlap(
    records: Sequence[Mapping[str, Any]],
    forbidden: Mapping[str, Any],
    *,
    context: str,
) -> Dict[str, int]:
    raw_shas = {str(r["raw_tactile_sha256"]).strip().lower() for r in records}
    act_shas = {str(r["active_contact_tactile_sha256"]).strip().lower() for r in records}
    spec_ids = {str(r["physical_specimen_id"]).strip() for r in records}
    ov_raw = len(raw_shas & forbidden["raw_sha"])
    ov_act = len(act_shas & forbidden["active_sha"])
    ov_spec = len(spec_ids & forbidden["specimen_id"])
    if ov_raw or ov_act or ov_spec:
        raise RuntimeError(
            f"LEAKAGE GUARD ABORT ({context}): forbidden overlap detected! "
            f"raw_sha={ov_raw}, active_sha={ov_act}, specimen_id={ov_spec}"
        )
    return {
        "raw_tactile_sha256_overlap": 0,
        "active_contact_tactile_sha256_overlap": 0,
        "physical_specimen_id_overlap": 0,
    }


# ---------------------------------------------------------------------------
# Shortcut defences & strict by-name sensor selection (matching WS-D Round 2)
# ---------------------------------------------------------------------------


def resolve_index_middle_strict(finger_names: Sequence[str], n_f: int, ctx: str = "") -> List[int]:
    if not finger_names or len(finger_names) != n_f:
        raise ValueError(f"STRICT BY-NAME FAIL: finger_names={finger_names!r} vs n_f={n_f} ({ctx})")
    name_to_idx = {str(n).strip(): i for i, n in enumerate(finger_names)}
    if "Index-Tip" not in name_to_idx or "Middle-Tip" not in name_to_idx:
        raise ValueError(f"STRICT BY-NAME FAIL: missing Index-Tip/Middle-Tip in {list(finger_names)!r} ({ctx})")
    return [name_to_idx["Index-Tip"], name_to_idx["Middle-Tip"]]


def select_top2_force_indices(f_peaks: np.ndarray) -> List[int]:
    peaks = np.asarray(f_peaks, dtype=np.float64).reshape(-1)
    return sorted(int(i) for i in np.argsort(peaks)[-2:])


def select_alt2_indices(f_peaks: np.ndarray, finger_names: Sequence[str]) -> List[int]:
    peaks = np.asarray(f_peaks, dtype=np.float64).reshape(-1)
    if peaks.size >= 3:
        order = np.argsort(peaks)
        if float(peaks[order[-3]]) > 0.1 * float(peaks[order[-1]]):
            return sorted([int(order[-1]), int(order[-3])])
    return resolve_index_middle_strict(finger_names, int(peaks.size), ctx="alt2")


def apply_shortcut_defences(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-episode lowest-Fz resting baseline subtraction + active-contact trimming."""
    ts_a = np.nan_to_num(np.asarray(ts, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tax_a = np.nan_to_num(np.asarray(tax, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wr_a = np.nan_to_num(np.asarray(wr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    t_len = int(tax_a.shape[0])
    fz_per_frame = np.maximum(wr_a[:, :, 2], 0.0).sum(axis=1)
    k_rest = max(3, min(8, t_len // 10))
    rest_idx = np.argsort(fz_per_frame)[:k_rest]

    tax_base = np.median(tax_a[rest_idx], axis=0)
    wr_base = np.median(wr_a[rest_idx], axis=0)

    tax_def = tax_a - tax_base[None, :, :, :]
    wr_def = wr_a - wr_base[None, :, :]
    tax_def[:, :, :, 2] = np.maximum(tax_def[:, :, :, 2], 0.0)
    wr_def[:, :, 2] = np.maximum(wr_def[:, :, 2], 0.0)
    tax_def[np.abs(tax_def) < 1e-3] = 0.0
    wr_def[np.abs(wr_def) < 1e-3] = 0.0

    fz_def_tot = wr_def[:, :, 2].sum(axis=1)
    peak_def = float(np.max(fz_def_tot)) if fz_def_tot.size else 0.0
    contact_thr = max(0.08 * peak_def, 0.05) if peak_def > 0.05 else 0.05
    in_contact = fz_def_tot >= contact_thr
    in_contact[rest_idx] = False

    tax_def[~in_contact] = 0.0
    wr_def[~in_contact] = 0.0

    hit = np.flatnonzero(in_contact)
    if hit.size >= 4:
        c0, c1 = int(hit[0]), int(hit[-1]) + 1
    else:
        c0, c1 = 0, t_len

    ts_c = ts_a[c0:c1] - ts_a[c0]
    tax_c = tax_def[c0:c1].astype(np.float32)
    wr_c = wr_def[c0:c1].astype(np.float32)
    return ts_c, tax_c, wr_c


def _extract_staging_episode_worker(args: Tuple[str, str, Tuple[str, ...]]) -> Dict[str, Any]:
    from paxini_grip.blind_classifier import extract_episode_tensors

    sha, npz_path_s, fnames_tuple = args
    with np.load(npz_path_s, allow_pickle=False) as d:
        ts = np.array(d["timestamps_s"])
        tax = np.array(d["tactile_taxels"])
        wr = np.array(d["resultant_wrench"])
    n_f = int(tax.shape[1])
    fnames = list(fnames_tuple)
    im_idx = resolve_index_middle_strict(fnames, n_f, ctx=f"sha={sha[:12]}")

    ts_c, tax_c, wr_c = apply_shortcut_defences(ts, tax, wr)

    def _view(idxs: Sequence[int], names: Sequence[str]):
        idx_l = list(idxs)
        ep = extract_episode_tensors(ts_c, tax_c[:, idx_l], wr_c[:, idx_l], None, finger_names=list(names))
        xp = np.concatenate(
            [np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)],
            axis=0,
        )
        return xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)

    full_def = _view(list(range(n_f)), fnames)
    f_peaks = np.maximum(tax_c[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
    top2_idx = select_top2_force_indices(f_peaks)
    alt2_idx = select_alt2_indices(f_peaks, fnames)

    return {
        "sha": sha,
        "full": full_def,
        "top2": _view(top2_idx, [fnames[i] for i in top2_idx]),
        "alt2": _view(alt2_idx, [fnames[i] for i in alt2_idx]),
        "im": _view(im_idx, ["Index-Tip", "Middle-Tip"]),
    }


def build_empty_pinch_probes(n_probes: int = 20, seed: int = 1234) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    from paxini_grip.blind_classifier import extract_episode_tensors

    rng = np.random.default_rng(seed)
    probes: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(n_probes):
        t_len = 60
        ts = np.linspace(0.0, t_len / 91.0, t_len)
        tax = rng.normal(0.0, 0.002, size=(t_len, 2, 85, 3)).astype(np.float32)
        tax[:, :, :, 2] = np.clip(tax[:, :, :, 2], 0.0, 0.01)
        wr = tax.sum(axis=2)
        ts_c, tax_c, wr_c = apply_shortcut_defences(ts, tax, wr)
        ep = extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=["Index-Tip", "Middle-Tip"])
        xp = np.concatenate([np.asarray(ep.x_phys, dtype=np.float32), np.asarray(ep.x_extra_phys, dtype=np.float32)])
        probes.append((f"empty_pinch_{k:02d}", xp, np.asarray(ep.x_seq, dtype=np.float32), np.asarray(ep.x_spatial, dtype=np.float32)))
    return probes


# ---------------------------------------------------------------------------
# Step 1: Isolated Staging Dataset, Deterministic 70/15/15 Split & Idempotency
# ---------------------------------------------------------------------------


def ingest_staging_shift_into_registry(
    registry: Dict[str, Any],
    shift_manifest_path: Path,
    forbidden: Mapping[str, Any],
) -> Dict[str, Any]:
    """Idempotently ingest a staging shift directory into the CLP registry.

    Deduplicates strictly on ``raw_tactile_sha256``, ``active_contact_tactile_sha256``,
    and ``physical_specimen_id``. Retraining is ONLY triggered when >= 1 new physical
    specimen is admitted.
    """
    manifest = json.loads(shift_manifest_path.read_text(encoding="utf-8"))
    incoming = manifest["episodes"]
    assert_zero_forbidden_overlap(incoming, forbidden, context=f"ingest:{shift_manifest_path.parent.name}")

    fp_before = compute_dataset_fingerprint(registry["records"])
    seen_raw = {str(r["raw_tactile_sha256"]).strip().lower() for r in registry["records"]}
    seen_act = {str(r["active_contact_tactile_sha256"]).strip().lower() for r in registry["records"]}
    seen_spec = {str(r["physical_specimen_id"]).strip() for r in registry["records"]}

    admitted_eps = 0
    admitted_specs: set[str] = set()
    skipped_dupes = 0

    for ep in incoming:
        r_sha = str(ep["raw_tactile_sha256"]).strip().lower()
        a_sha = str(ep["active_contact_tactile_sha256"]).strip().lower()
        s_id = str(ep["physical_specimen_id"]).strip()
        if r_sha in seen_raw or a_sha in seen_act or s_id in seen_spec:
            skipped_dupes += 1
            continue
        seen_raw.add(r_sha)
        seen_act.add(a_sha)
        seen_spec.add(s_id)
        registry["records"].append(dict(ep))
        admitted_eps += 1
        admitted_specs.add(s_id)

    fp_after = compute_dataset_fingerprint(registry["records"])
    retrain_triggered = len(admitted_specs) > 0 and fp_after != fp_before
    return {
        "shift_name": shift_manifest_path.parent.name,
        "incoming_episodes": len(incoming),
        "admitted_new_episodes": admitted_eps,
        "admitted_new_physical_specimens": len(admitted_specs),
        "skipped_duplicates": skipped_dupes,
        "fingerprint_before": fp_before,
        "fingerprint_after": fp_after,
        "fingerprint_changed": fp_after != fp_before,
        "retrain_triggered": retrain_triggered,
        "trigger_reason": (
            f"ADMITTED_{len(admitted_specs)}_NEW_PHYSICAL_SPECIMENS"
            if retrain_triggered
            else "NO_NEW_PHYSICAL_SPECIMENS"
        ),
    }


def _hash_threshold_bucket(
    specimen_id: str,
    joint_class: str,
    *,
    salt: str = "paxini_clp_staging_split_v1",
    train_frac: float = 0.70,
    dev_val_frac: float = 0.15,
) -> str:
    """Assign a specimen independently via fixed SHA-256 hash threshold.

    u = int(sha256(f"{salt}|{joint_class}|{specimen_id}")[:8], 16) / 2**32
      - u < train_frac                  -> staging_train       (default < 0.70)
      - u < train_frac + dev_val_frac   -> staging_dev_val     (default < 0.85)
      - else                            -> staging_locked_eval (default >= 0.85)
    """
    key = f"{salt}|{joint_class}|{specimen_id}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    u = int(digest[:8], 16) / float(2**32)
    if u < train_frac:
        return "staging_train"
    if u < round(train_frac + dev_val_frac, 12):
        return "staging_dev_val"
    return "staging_locked_eval"


def deterministic_staging_partition(
    records: Sequence[Mapping[str, Any]],
    *,
    train_frac: float = 0.70,
    dev_val_frac: float = 0.15,
    salt: str = "paxini_clp_staging_split_v1",
    assignments_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministically partition admitted staging records via fixed hash thresholds
    and persist immutable append-only assignments in ``partition_assignments.json``.

    Groups all episodes sharing a ``physical_specimen_id`` together so zero physical
    specimens leak across TRAIN, DEV_VAL, and LOCKED_EVAL. Because assignment uses
    fixed hash thresholds AND honors all previously persisted assignments, adding new
    specimens can NEVER move any existing specimen across partitions (especially
    ``staging_locked_eval``). Executed strictly BEFORE any model training or evaluation.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < dev_val_frac < 1.0 and (train_frac + dev_val_frac) < 1.0):
        raise ValueError(
            f"Invalid split thresholds: train_frac={train_frac}, dev_val_frac={dev_val_frac}"
        )

    spec_to_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    spec_to_class: Dict[str, str] = {}
    for r in records:
        sid = str(r["physical_specimen_id"]).strip()
        cls = str(r["joint_class"]).strip()
        if sid in spec_to_class and spec_to_class[sid] != cls:
            raise ValueError(
                f"FAIL-CLOSED PARTITION: conflicting joint_class for specimen {sid}: "
                f"{spec_to_class[sid]} vs {cls}"
            )
        spec_to_class[sid] = cls
        spec_to_records[sid].append(dict(r))

    persisted_assignments: Dict[str, str] = {}
    persisted_classes: Dict[str, str] = {}
    if assignments_path is not None and assignments_path.exists():
        existing = json.loads(assignments_path.read_text(encoding="utf-8"))
        raw_assign = existing.get("assignments", {})
        raw_classes = existing.get("specimen_classes", {})
        if not isinstance(raw_assign, dict):
            raise ValueError(f"FAIL-CLOSED PARTITION: malformed assignments in {assignments_path}")
        for sid, bucket in raw_assign.items():
            if bucket not in STAGING_BUCKETS:
                raise ValueError(
                    f"FAIL-CLOSED PARTITION: invalid persisted bucket {bucket!r} for specimen {sid}"
                )
            persisted_assignments[str(sid)] = str(bucket)
        if isinstance(raw_classes, dict):
            for sid, cls in raw_classes.items():
                persisted_classes[str(sid)] = str(cls)

    splits: Dict[str, List[Dict[str, Any]]] = {
        "staging_train": [],
        "staging_dev_val": [],
        "staging_locked_eval": [],
    }
    per_class_spec_counts: Dict[str, Dict[str, int]] = {
        cls: {
            "total_specimens": 0,
            "staging_train_specimens": 0,
            "staging_dev_val_specimens": 0,
            "staging_locked_eval_specimens": 0,
        }
        for cls in CLASSES_6
    }

    for sid in sorted(spec_to_records.keys()):
        cls = spec_to_class[sid]
        if sid in persisted_assignments:
            if sid in persisted_classes and persisted_classes[sid] != cls:
                raise ValueError(
                    f"FAIL-CLOSED PARTITION: persisted specimen {sid} changed joint_class "
                    f"({persisted_classes[sid]} -> {cls})"
                )
            bucket = persisted_assignments[sid]
        else:
            bucket = _hash_threshold_bucket(
                sid,
                cls,
                salt=salt,
                train_frac=train_frac,
                dev_val_frac=dev_val_frac,
            )
            persisted_assignments[sid] = bucket
        persisted_classes[sid] = cls

        ordered_eps = sorted(
            spec_to_records[sid],
            key=lambda ep: str(ep.get("raw_tactile_sha256", "")),
        )
        splits[bucket].extend(ordered_eps)

        if cls not in per_class_spec_counts:
            per_class_spec_counts[cls] = {
                "total_specimens": 0,
                "staging_train_specimens": 0,
                "staging_dev_val_specimens": 0,
                "staging_locked_eval_specimens": 0,
            }
        per_class_spec_counts[cls]["total_specimens"] += 1
        per_class_spec_counts[cls][f"{bucket}_specimens"] += 1

    # Hard disjointness verification across all 3 staging buckets
    for a, b in itertools.combinations(STAGING_BUCKETS, 2):
        s_a = {r["physical_specimen_id"] for r in splits[a]}
        s_b = {r["physical_specimen_id"] for r in splits[b]}
        h_a = {r["raw_tactile_sha256"] for r in splits[a]}
        h_b = {r["raw_tactile_sha256"] for r in splits[b]}
        assert len(s_a & s_b) == 0, f"Specimen overlap between {a} and {b}!"
        assert len(h_a & h_b) == 0, f"Hash overlap between {a} and {b}!"

    if assignments_path is not None:
        atomic_write_json(
            assignments_path,
            {
                "schema": "paxini_clp_partition_assignments_v1",
                "immutable_append_only": True,
                "assignment_method": "fixed_sha256_hash_threshold_v1",
                "salt": salt,
                "thresholds": {
                    "staging_train_lt": train_frac,
                    "staging_dev_val_lt": round(train_frac + dev_val_frac, 10),
                },
                "n_assigned_specimens": len(persisted_assignments),
                "assignments": dict(sorted(persisted_assignments.items())),
                "specimen_classes": dict(sorted(persisted_classes.items())),
            },
        )

    return {
        "schema": "paxini_clp_staging_split_v2",
        "assignment_method": "fixed_sha256_hash_threshold_v1",
        "salt": salt,
        "assignments_path": str(assignments_path) if assignments_path is not None else None,
        "persisted_assignments_count": len(persisted_assignments),
        "ratios_target": {
            "staging_train": train_frac,
            "staging_dev_val": dev_val_frac,
            "staging_locked_eval": round(1.0 - train_frac - dev_val_frac, 4),
        },
        "summary_counts": {k: len(v) for k, v in splits.items()},
        "unique_specimens": {k: len({r["physical_specimen_id"] for r in v}) for k, v in splits.items()},
        "per_class_counts": per_class_spec_counts,
        "zero_cross_split_leakage_verified": True,
        "splits": splits,
    }


def stage_isolated_dataset(
    *,
    staging_root: Path,
    split_manifest_path: Path,
    unpacked_shifts_dir: Path,
    expected_split_sha256: str = EXPECTED_P6_SHA256,
    extract_workers: int = 8,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Step 1: Seed isolated staging shifts strictly from verified historical TRAIN bucket."""
    staging_root = validate_staging_root_isolated(
        staging_root,
        protected_dirs=[unpacked_shifts_dir, split_manifest_path.parent],
    )
    manifest, verified_sha = load_verified_partition_manifest(split_manifest_path, expected_split_sha256)
    forbidden = collect_forbidden_identities(manifest)

    historical_train_rows = list(manifest["splits"]["train"])
    overlap_proof = assert_zero_forbidden_overlap(
        historical_train_rows,
        forbidden,
        context="historical_train_seed",
    )

    shifts_dir = staging_root / "shifts"
    shift_001_dir = shifts_dir / "shift_staging_001"
    shift_001_ep_dir = shift_001_dir / "episodes"
    shift_001_manifest = shift_001_dir / "manifest.json"
    shift_dup_dir = shifts_dir / "shift_staging_001_duplicate"
    shift_dup_manifest = shift_dup_dir / "manifest.json"
    registry_path = staging_root / "registry" / "staging_registry.json"
    staging_split_path = staging_root / "splits" / "staging_split_v1.json"
    partition_assignments_path = staging_root / "splits" / "partition_assignments.json"
    staging_cache_path = staging_root / "cache" / "staging_features_v1.npz"
    staging_proof_path = staging_root / "registry" / "staging_ingest_proof.json"

    if staging_proof_path.exists() and staging_cache_path.exists() and staging_split_path.exists() and not force_rebuild:
        print(f"[stage-data] Reusing existing verified staging dataset in {staging_root}")
        return json.loads(staging_proof_path.read_text(encoding="utf-8"))

    # Locate raw source .npz files strictly for the 890 verified historical TRAIN SHAs
    needed_shas = {str(r["raw_tactile_sha256"]).strip().lower() for r in historical_train_rows}
    ds_dirs = sorted(
        (mp.parent for mp in unpacked_shifts_dir.rglob("manifest.json")),
        key=lambda d: (d / "manifest.json").stat().st_size,
        reverse=True,
    )
    sha_to_src: Dict[str, Tuple[Path, Tuple[str, ...]]] = {}
    for d in ds_dirs:
        if len(sha_to_src) >= len(needed_shas):
            break
        try:
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        top_fn = tuple(str(x) for x in (man.get("finger_names") or []))
        for ep in man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            sha = str(ep.get("raw_tactile_sha256") or "").strip().lower()
            if sha in needed_shas and sha not in sha_to_src:
                rel = str(ep.get("npz_file") or "")
                if rel and (d / rel).exists():
                    sha_to_src[sha] = (d / rel, top_fn)

    if len(sha_to_src) != len(needed_shas):
        raise RuntimeError(f"Expected {len(needed_shas)} historical TRAIN .npz files, found {len(sha_to_src)}")

    # Copy raw .npz files into isolated /content/paxini_clp_staging/shifts/shift_staging_001/
    shift_001_ep_dir.mkdir(parents=True, exist_ok=True)
    staged_episodes: List[Dict[str, Any]] = []
    for idx, row in enumerate(historical_train_rows):
        sha = str(row["raw_tactile_sha256"]).strip().lower()
        src_npz, top_fn = sha_to_src[sha]
        dst_rel = f"episodes/stg_{idx:04d}_{sha[:12]}.npz"
        dst_npz = shift_001_dir / dst_rel
        if not dst_npz.exists():
            shutil.copy2(src_npz, dst_npz)
        rec = dict(row)
        rec["staged_npz_path"] = str(dst_npz)
        rec["staged_rel_path"] = dst_rel
        rec["finger_names"] = list(top_fn) if top_fn else list(row.get("finger_names", []))
        staged_episodes.append(rec)

    atomic_write_json(
        shift_001_manifest,
        {
            "schema": "paxini_clp_staging_shift_v1",
            "shift_id": "shift_staging_001",
            "seeded_from_split": "train",
            "source_split_manifest_sha256": verified_sha,
            "episode_count": len(staged_episodes),
            "episodes": staged_episodes,
        },
    )

    # Create physical DUPLICATE re-upload shift directory to prove idempotency
    if shift_dup_dir.exists():
        dup_resolved = shift_dup_dir.resolve()
        if dup_resolved == staging_root or not dup_resolved.is_relative_to(staging_root):
            raise RuntimeError(f"FAIL-CLOSED: refusing rmtree outside staging_root: {dup_resolved}")
        shutil.rmtree(dup_resolved)
    shutil.copytree(shift_001_dir, shift_dup_dir)
    dup_manifest_data = json.loads(shift_dup_manifest.read_text(encoding="utf-8"))
    dup_manifest_data["shift_id"] = "shift_staging_001_duplicate"
    for ep in dup_manifest_data["episodes"]:
        ep["staged_npz_path"] = str(shift_dup_dir / ep["staged_rel_path"])
    atomic_write_json(shift_dup_manifest, dup_manifest_data)

    # BEFORE empty registry -> ingest shift_staging_001 -> AFTER -> ingest duplicate -> UNCHANGED
    registry: Dict[str, Any] = {"schema": "paxini_clp_registry_v1", "records": []}
    before_fp = compute_dataset_fingerprint(registry["records"])
    ingest_initial = ingest_staging_shift_into_registry(registry, shift_001_manifest, forbidden)
    ingest_duplicate = ingest_staging_shift_into_registry(registry, shift_dup_manifest, forbidden)

    assert ingest_initial["admitted_new_episodes"] == len(historical_train_rows)
    assert ingest_initial["admitted_new_physical_specimens"] == len(historical_train_rows)
    assert ingest_initial["retrain_triggered"] is True
    assert ingest_duplicate["admitted_new_episodes"] == 0
    assert ingest_duplicate["admitted_new_physical_specimens"] == 0
    assert ingest_duplicate["skipped_duplicates"] == len(historical_train_rows)
    assert ingest_duplicate["fingerprint_changed"] is False
    assert ingest_duplicate["fingerprint_after"] == ingest_initial["fingerprint_after"]
    assert ingest_duplicate["retrain_triggered"] is False

    atomic_write_json(registry_path, registry)

    # Fixed hash-threshold ~70/15/15 split with immutable persisted assignments
    # BEFORE any model training or evaluation
    staging_split = deterministic_staging_partition(
        registry["records"],
        assignments_path=partition_assignments_path,
    )
    atomic_write_json(staging_split_path, staging_split)

    # Extract shortcut-defended tensors STRICTLY for staging_train + staging_dev_val ONLY
    # (NEVER extract staging_locked_eval, independent_val, or untouched_final_holdout!)
    tr_rows = staging_split["splits"]["staging_train"]
    dv_rows = staging_split["splits"]["staging_dev_val"]
    lk_rows = staging_split["splits"]["staging_locked_eval"]

    locked_shas = {str(r["raw_tactile_sha256"]).strip().lower() for r in lk_rows}
    extract_rows = tr_rows + dv_rows
    extract_shas = [str(r["raw_tactile_sha256"]).strip().lower() for r in extract_rows]
    assert len(set(extract_shas) & locked_shas) == 0, "staging_locked_eval leaked into extraction!"
    assert_zero_forbidden_overlap(extract_rows, forbidden, context="staging_feature_extraction")

    work_items = [
        (str(r["raw_tactile_sha256"]).strip().lower(), str(r["staged_npz_path"]), tuple(r["finger_names"]))
        for r in extract_rows
    ]
    t0 = time.time()
    print(f"[stage-data] Extracting shortcut-defended tensors for {len(work_items)} episodes "
          f"({len(tr_rows)} staging_train + {len(dv_rows)} staging_dev_val; "
          f"0 staging_locked_eval, 0 independent_val, 0 holdout)...")
    with ProcessPoolExecutor(max_workers=extract_workers) as ex:
        extracted = list(ex.map(_extract_staging_episode_worker, work_items, chunksize=24))
    ext_s = round(time.time() - t0, 2)

    y_all = np.array([CLASSES_6.index(str(r["joint_class"])) for r in extract_rows], dtype=np.int64)
    split_tag = np.array(["staging_train"] * len(tr_rows) + ["staging_dev_val"] * len(dv_rows), dtype=object)
    spec_ids = np.array([str(r["physical_specimen_id"]) for r in extract_rows], dtype=object)
    batch_ids = np.array([str(r.get("batch_id", "")) for r in extract_rows], dtype=object)

    staging_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        staging_cache_path,
        shas=np.array(extract_shas, dtype=object),
        split_tag=split_tag,
        specimen_ids=spec_ids,
        batch_ids=batch_ids,
        y=y_all,
        Xp_4f=np.stack([r["full"][0] for r in extracted]),
        Xs_4f=np.stack([r["full"][1] for r in extracted]),
        Xsp_4f=np.stack([r["full"][2] for r in extracted]),
        Xp_top=np.stack([r["top2"][0] for r in extracted]),
        Xs_top=np.stack([r["top2"][1] for r in extracted]),
        Xsp_top=np.stack([r["top2"][2] for r in extracted]),
        Xp_alt=np.stack([r["alt2"][0] for r in extracted]),
        Xs_alt=np.stack([r["alt2"][1] for r in extracted]),
        Xsp_alt=np.stack([r["alt2"][2] for r in extracted]),
        Xp_im=np.stack([r["im"][0] for r in extracted]),
        Xs_im=np.stack([r["im"][1] for r in extracted]),
        Xsp_im=np.stack([r["im"][2] for r in extracted]),
    )

    proof = {
        "schema": "paxini_clp_staging_ingest_proof_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "staging_root": str(staging_root),
        "source_split_manifest_sha256": verified_sha,
        "forbidden_bucket_counts_guarded": forbidden["bucket_counts"],
        "zero_forbidden_overlap_verified": overlap_proof,
        "dataset_fingerprint_before": before_fp,
        "dataset_fingerprint_after_initial": ingest_initial["fingerprint_after"],
        "dataset_fingerprint_after_duplicate": ingest_duplicate["fingerprint_after"],
        "initial_ingest": ingest_initial,
        "duplicate_reupload_ingest": ingest_duplicate,
        "staging_partition_summary": {
            "assignment_method": staging_split["assignment_method"],
            "partition_assignments_path": str(partition_assignments_path),
            "partition_assignments_sha256": file_sha256(partition_assignments_path),
            "summary_counts": staging_split["summary_counts"],
            "unique_specimens": staging_split["unique_specimens"],
            "per_class_counts": staging_split["per_class_counts"],
            "zero_cross_split_leakage_verified": True,
            "staging_locked_eval_untouched": True,
        },
        "feature_extraction": {
            "cache_path": str(staging_cache_path),
            "cache_sha256": file_sha256(staging_cache_path),
            "extracted_episodes": len(extract_rows),
            "extracted_staging_train": len(tr_rows),
            "extracted_staging_dev_val": len(dv_rows),
            "extracted_staging_locked_eval": 0,
            "extracted_independent_val": 0,
            "extracted_untouched_final_holdout": 0,
            "seconds": ext_s,
        },
    }
    atomic_write_json(staging_proof_path, proof)
    print(f"[stage-data] Complete in {ext_s:.1f}s | fp_before={before_fp[:16]} -> fp_after={ingest_initial['fingerprint_after'][:16]} "
          f"| dup_retrain_triggered={ingest_duplicate['retrain_triggered']}")
    return proof


# ---------------------------------------------------------------------------
# Step 2 & 3: PyTorch GPU Training with Atomic Checkpoint Save & Resume
# ---------------------------------------------------------------------------


def _maha_distances(z: np.ndarray, centroids: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    c64 = np.asarray(centroids, dtype=np.float64)
    ic64 = np.asarray(inv_cov, dtype=np.float64)
    df = z64[:, None, :] - c64[None, :, :]
    d2 = np.einsum("ncd,de,nce->nc", df, ic64, df)
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))


def fit_mahalanobis_ood(
    z_all: np.ndarray,
    y_all: np.ndarray,
    n_classes: int,
    percentile: float = 98.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    z = np.asarray(z_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.int64)
    dim = z.shape[1]
    centroids = np.zeros((n_classes, dim), dtype=np.float64)
    centered = []
    for c in range(n_classes):
        m = y == c
        if np.any(m):
            mu = z[m].mean(axis=0)
            centroids[c] = mu
            centered.append(z[m] - mu)
    diffs = np.concatenate(centered, axis=0) if centered else np.zeros((1, dim), dtype=np.float64)
    cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
    shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
    inv_cov = np.linalg.inv(cov + shrink * np.eye(dim, dtype=np.float64))
    dists = _maha_distances(z, centroids, inv_cov)
    thr = float(np.percentile(dists, percentile)) if dists.size else 8.0
    return centroids.astype(np.float32), inv_cov.astype(np.float32), max(thr, 3.0)


def fit_temperature_scalar(logits: np.ndarray, y_true: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    lg = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)

    def _nll(temp: float) -> float:
        scaled = lg / temp
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(lse - scaled[np.arange(len(yt)), yt]))

    res = minimize_scalar(_nll, bounds=(0.5, 5.0), method="bounded")
    return float(np.clip(res.x, 0.5, 5.0))


def load_folded_tacnet_into_torch(np_model: Any):
    """Exact folded NumPy TacNetV2 -> _TorchTacNetV2 loader with identity BN (eps-compensated)."""
    import torch
    import torch.nn as nn
    from paxini_grip.tacnet_v2 import build_torch_tacnet_v2

    m = build_torch_tacnet_v2(len(np_model.class_names))

    def _set_wb(mod, w_arr, b_arr):
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(np.asarray(w_arr, dtype=np.float32)))
            mod.bias.copy_(torch.from_numpy(np.asarray(b_arr, dtype=np.float32)))

    _set_wb(m.seq_stem_c, np_model.seq_stem_w, np_model.seq_stem_b)
    for bname in ("seq_b1", "seq_b2", "seq_b3", "sp_b1", "sp_b2"):
        blk = getattr(m, bname)
        _set_wb(blk.c1, getattr(np_model, f"{bname}_c1_w"), getattr(np_model, f"{bname}_c1_b"))
        _set_wb(blk.c2, getattr(np_model, f"{bname}_c2_w"), getattr(np_model, f"{bname}_c2_b"))
    _set_wb(m.sp_stem_c, np_model.sp_stem_w, np_model.sp_stem_b)
    for aname in ("seq_attn1", "seq_attn2", "sp_attn1", "sp_attn2"):
        _set_wb(getattr(m, aname), getattr(np_model, f"{aname}_w"), getattr(np_model, f"{aname}_b"))
    _set_wb(m.phys_l1, np_model.phys_l1_w, np_model.phys_l1_b)
    _set_wb(m.phys_l2, np_model.phys_l2_w, np_model.phys_l2_b)
    _set_wb(m.fuse_l1, np_model.fuse_l1_w, np_model.fuse_l1_b)
    _set_wb(m.fuse_l2, np_model.fuse_l2_w, np_model.fuse_l2_b)
    _set_wb(m.head, np_model.head_w, np_model.head_b)

    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            with torch.no_grad():
                mod.weight.fill_(1.0)
                mod.bias.zero_()
                mod.running_mean.zero_()
                mod.running_var.fill_(1.0 - float(mod.eps))
                mod.num_batches_tracked.zero_()
            mod.weight.requires_grad_(False)
            mod.bias.requires_grad_(False)
            mod.eval()

    stats = (
        np.asarray(np_model.phys_mean, dtype=np.float32).copy(),
        np.asarray(np_model.phys_std, dtype=np.float32).copy(),
        np.asarray(np_model.seq_mean, dtype=np.float32).copy(),
        np.asarray(np_model.seq_std, dtype=np.float32).copy(),
        np.asarray(np_model.sp_mean, dtype=np.float32).copy(),
        np.asarray(np_model.sp_std, dtype=np.float32).copy(),
    )
    m.eval()
    return m, stats


def _torch_eval_logits_embeddings(model, stats, Xp_v, Xs_v, Xsp_v, device):
    import torch

    pm, ps, sm, ss, spm, sps = stats
    xp = torch.from_numpy(np.clip((Xp_v - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_v - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_v - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    model.eval()
    with torch.no_grad():
        lg, z = model(xp, xs, xsp)
    return lg.cpu().numpy(), z.cpu().numpy()


def verify_torch_vs_numpy_parity(
    torch_model,
    stats,
    np_model: Any,
    Xp_eval: np.ndarray,
    Xs_eval: np.ndarray,
    Xsp_eval: np.ndarray,
    device,
    *,
    max_tol: float = 1e-5,
) -> Dict[str, Any]:
    """Verify exact FP32 PyTorch<->NumPy logit & probability parity (< 1e-5)."""
    lg_pt, z_pt = _torch_eval_logits_embeddings(torch_model, stats, Xp_eval, Xs_eval, Xsp_eval, device)
    temp = float(np_model.temperature[0])
    scaled = (lg_pt / temp).astype(np.float64)
    scaled -= scaled.max(axis=1, keepdims=True)
    probs_pt = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)

    lg_np = np.zeros_like(lg_pt, dtype=np.float32)
    probs_np = np.zeros_like(probs_pt, dtype=np.float64)
    z_np = np.zeros_like(z_pt, dtype=np.float32)
    for i in range(len(Xp_eval)):
        lg_i, p_i, z_i, _, _ = np_model.forward(Xp_eval[i], Xs_eval[i], Xsp_eval[i])
        lg_np[i] = lg_i
        probs_np[i] = p_i
        z_np[i] = z_i

    max_logit_diff = float(np.max(np.abs(lg_pt - lg_np)))
    max_prob_diff = float(np.max(np.abs(probs_pt - probs_np)))
    max_emb_diff = float(np.max(np.abs(z_pt - z_np)))
    passed = max_logit_diff < max_tol and max_prob_diff < max_tol
    if not passed:
        raise RuntimeError(
            f"PyTorch<->NumPy PARITY FAILED: max_logit_diff={max_logit_diff:.3e}, "
            f"max_prob_diff={max_prob_diff:.3e} (limit {max_tol:.1e})"
        )
    return {
        "n_episodes_checked": int(len(Xp_eval)),
        "max_abs_diff_logits": max_logit_diff,
        "max_abs_diff_probs": max_prob_diff,
        "max_abs_diff_embedding": max_emb_diff,
        "tolerance": max_tol,
        "passed": passed,
    }


def _export_tacnet_v2_artifact(
    torch_model,
    stats,
    *,
    temperature: float,
    centroids: np.ndarray,
    inv_cov: np.ndarray,
    ood_thr: float,
    out_npz: Path,
    candidate_id: str,
    dataset_fingerprint: str,
    n_train_specimens: int,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    from paxini_grip.tacnet_v2 import (
        DEFAULT_BAKERY_DISPLAY_NAMES,
        DEFAULT_BAKERY_QA_STATUS,
        DEFAULT_BAKERY_SPOKEN_TEMPLATES,
        TACNET_V2_ARCH,
        TACNET_V2_SCHEMA,
        TacNetV2,
        export_torch_tacnet_v2_weights,
        load_tactile_model,
    )

    pm, ps, sm, ss, spm, sps = stats
    weights = export_torch_tacnet_v2_weights(
        torch_model,
        phys_mean=pm,
        phys_std=ps,
        seq_mean=sm,
        seq_std=ss,
        sp_mean=spm,
        sp_std=sps,
        temperature=temperature,
        class_centroids=centroids,
        ood_inv_cov=inv_cov,
        ood_threshold=ood_thr,
    )
    meta = {
        "schema": TACNET_V2_SCHEMA,
        "architecture": TACNET_V2_ARCH,
        "model_generation": 6,
        "candidate_id": candidate_id,
        "class_names": list(CLASSES_6),
        "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
        "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
        "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
        "total_episodes": int(n_train_specimens),
        "dataset_fingerprint": dataset_fingerprint,
        "training_scope": "isolated_staging_train_only",
    }
    if extra_meta:
        meta.update(extra_meta)

    np_model = TacNetV2(weights=weights, meta=meta)
    w_dict = np_model.weight_dict()
    m_hash = compute_canonical_model_sha256(w_dict)
    bp_fp = compute_backbone_fingerprint(np_model)
    banner = (
        f"PAXINI CLP STAGING | candidate={candidate_id} | "
        f"data_fp={dataset_fingerprint[:12]} | n_specimens={n_train_specimens} | "
        f"model_sha256={m_hash[:16]}"
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(w_dict)
    payload["model_banner"] = np.array(banner)
    payload["model_sha256"] = np.array(m_hash)
    tmp_npz = out_npz.with_name(f".{out_npz.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp_npz, **payload)
    os.replace(tmp_npz, out_npz)

    f_hash = file_sha256(out_npz)
    meta_out = np_model.metadata_dict()
    meta_out.update(
        {
            "candidate_id": candidate_id,
            "dataset_fingerprint": dataset_fingerprint,
            "model_banner": banner,
            "model_sha256": m_hash,
            "file_sha256": f_hash,
            "backbone_fingerprint": bp_fp,
        }
    )
    if extra_meta:
        meta_out.update(extra_meta)
    meta_path = out_npz.with_name(f"{out_npz.stem}_meta.json")
    atomic_write_json(meta_path, meta_out)

    reloaded = load_tactile_model(out_npz)
    assert isinstance(reloaded, TacNetV2)
    assert compute_canonical_model_sha256(reloaded.weight_dict()) == m_hash
    return reloaded, {
        "npz_path": str(out_npz),
        "meta_path": str(meta_path),
        "file_sha256": f_hash,
        "model_sha256": m_hash,
        "backbone_fingerprint": bp_fp,
        "model_banner": banner,
    }


def capture_rng_states(*, torch_module: Any = None) -> Dict[str, Any]:
    """Capture NumPy and PyTorch (CPU + CUDA) RNG states for deterministic resume."""
    states: Dict[str, Any] = {
        "numpy_rng_state": np.random.get_state(),
    }
    if torch_module is not None:
        states["torch_cpu_rng_state"] = torch_module.get_rng_state()
        if torch_module.cuda.is_available():
            states["torch_cuda_rng_state_all"] = torch_module.cuda.get_rng_state_all()
    return states


def restore_rng_states(rng_states: Mapping[str, Any], *, torch_module: Any = None) -> None:
    """Restore NumPy and PyTorch (CPU + CUDA) RNG states saved in a checkpoint."""
    if not isinstance(rng_states, Mapping) or "numpy_rng_state" not in rng_states:
        raise ValueError("FAIL-CLOSED RESUME: checkpoint missing numpy_rng_state")
    np.random.set_state(rng_states["numpy_rng_state"])
    if torch_module is not None:
        if "torch_cpu_rng_state" not in rng_states:
            raise ValueError("FAIL-CLOSED RESUME: checkpoint missing torch_cpu_rng_state")
        cpu_state = rng_states["torch_cpu_rng_state"]
        if hasattr(cpu_state, "cpu"):
            cpu_state = cpu_state.cpu()
        torch_module.set_rng_state(cpu_state)
        if torch_module.cuda.is_available() and rng_states.get("torch_cuda_rng_state_all") is not None:
            cuda_states = [
                s.cpu() if hasattr(s, "cpu") else s
                for s in rng_states["torch_cuda_rng_state_all"]
            ]
            torch_module.cuda.set_rng_state_all(cuda_states)


def validate_checkpoint_resume_metadata(
    ckpt: Mapping[str, Any],
    *,
    dataset_fingerprint: str,
    epochs: int,
    lr: float,
    seed: int,
    init_model_sha256: str,
) -> None:
    """Fail-closed validation of dataset fingerprint and hyperparameters on --resume."""
    mismatches: List[str] = []
    if ckpt.get("dataset_fingerprint") != dataset_fingerprint:
        mismatches.append(
            f"dataset_fingerprint (ckpt={ckpt.get('dataset_fingerprint')!r} != current={dataset_fingerprint!r})"
        )
    if ckpt.get("epochs_total") != int(epochs):
        mismatches.append(f"epochs (ckpt={ckpt.get('epochs_total')!r} != current={int(epochs)!r})")
    ckpt_lr = ckpt.get("lr")
    if ckpt_lr is None or not math.isclose(float(ckpt_lr), float(lr), rel_tol=1e-9, abs_tol=1e-12):
        mismatches.append(f"lr (ckpt={ckpt_lr!r} != current={float(lr)!r})")
    if ckpt.get("seed") != int(seed):
        mismatches.append(f"seed (ckpt={ckpt.get('seed')!r} != current={int(seed)!r})")
    if ckpt.get("init_model_sha256") != init_model_sha256:
        mismatches.append(
            f"init_model_sha256 (ckpt={ckpt.get('init_model_sha256')!r} != current={init_model_sha256!r})"
        )
    if mismatches:
        raise ValueError(
            "FAIL-CLOSED RESUME: checkpoint metadata mismatch: " + "; ".join(mismatches)
        )


def train_staging_gpu_candidate_with_resume(
    *,
    init_model_npz: Path,
    view_arrays: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    y_train: np.ndarray,
    checkpoint_dir: Path,
    out_npz: Path,
    dataset_fingerprint: str,
    epochs: int = 40,
    swa_start: int = 28,
    lr: float = 4.0e-4,
    batch_size: int = 64,
    seed: int = 42,
    checkpoint_every: int = 10,
    pause_after_epoch: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train TacNetV2 on Colab GPU with atomic checkpoint save and WAITING_FOR_GPU resume."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "staging_gpu_candidate_latest.pt"
    state_json = checkpoint_dir / "staging_gpu_candidate_state.json"

    if resume and not ckpt_path.exists():
        raise FileNotFoundError(
            f"FAIL-CLOSED RESUME: --resume was requested but no checkpoint exists at {ckpt_path}"
        )

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from paxini_grip.tacnet_v2 import TacNetV2

    if not torch.cuda.is_available():
        atomic_write_json(
            state_json,
            {
                "status": "WAITING_FOR_GPU",
                "reason": "CUDA device unavailable at launch",
                "dataset_fingerprint": dataset_fingerprint,
                "checkpoint_path": str(ckpt_path) if ckpt_path.exists() else None,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        return {"status": "WAITING_FOR_GPU", "state_path": str(state_json)}

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    init_model_sha256 = file_sha256(init_model_npz)
    g5_np = TacNetV2.load(init_model_npz)
    model, stats = load_folded_tacnet_into_torch(g5_np)
    model = model.to(device)
    pm, ps, sm, ss, spm, sps = stats

    n_base = len(y_train)
    Xp_tr = np.concatenate([v[0] for v in view_arrays], axis=0)
    Xs_tr = np.concatenate([v[1] for v in view_arrays], axis=0)
    Xsp_tr = np.concatenate([v[2] for v in view_arrays], axis=0)
    y_tr = np.concatenate([y_train for _ in view_arrays], axis=0)
    view_w = np.concatenate([np.full(n_base, float(v[3]), dtype=np.float32) for v in view_arrays], axis=0)

    xp = torch.from_numpy(np.clip((Xp_tr - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_tr - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_tr - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    vw = torch.from_numpy(view_w).to(device)

    cnts = np.bincount(y_train, minlength=len(CLASSES_6)).astype(np.float32)
    cw = torch.from_numpy(cnts.sum() / np.maximum(cnts * len(CLASSES_6), 1.0)).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    start_epoch = 0
    swa_state: Optional[Dict[str, torch.Tensor]] = None
    swa_n = 0
    history: List[Dict[str, Any]] = []
    resumed_from_checkpoint = False
    resumed_epoch = 0

    if resume:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        validate_checkpoint_resume_metadata(
            ckpt,
            dataset_fingerprint=dataset_fingerprint,
            epochs=epochs,
            lr=lr,
            seed=seed,
            init_model_sha256=init_model_sha256,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        sched.load_state_dict(ckpt["scheduler_state_dict"])
        swa_state = ckpt.get("swa_state")
        swa_n = int(ckpt.get("swa_n", 0))
        start_epoch = int(ckpt["next_epoch"])
        history = list(ckpt.get("history", []))
        restore_rng_states(ckpt.get("rng_states", {}), torch_module=torch)
        resumed_from_checkpoint = True
        resumed_epoch = start_epoch
        print(f"[train] Resumed from {ckpt_path} at epoch {start_epoch}/{epochs} (history len={len(history)}, RNG states restored)")

    n_tot = len(y_tr)
    t0 = time.time()

    def _save_atomic_ckpt(next_ep: int, status: str, reason: str) -> str:
        tmp_pt = ckpt_path.with_name(f".{ckpt_path.name}.tmp.{os.getpid()}")
        torch.save(
            {
                "next_epoch": next_ep,
                "epochs_total": int(epochs),
                "lr": float(lr),
                "seed": int(seed),
                "init_model_sha256": init_model_sha256,
                "dataset_fingerprint": dataset_fingerprint,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "swa_state": swa_state,
                "swa_n": swa_n,
                "history": history,
                "rng_states": capture_rng_states(torch_module=torch),
            },
            tmp_pt,
        )
        os.replace(tmp_pt, ckpt_path)
        c_sha = file_sha256(ckpt_path)
        atomic_write_json(
            state_json,
            {
                "status": status,
                "reason": reason,
                "completed_epochs": next_ep,
                "epochs_total": int(epochs),
                "lr": float(lr),
                "seed": int(seed),
                "init_model_sha256": init_model_sha256,
                "dataset_fingerprint": dataset_fingerprint,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": c_sha,
                "rng_states_saved": True,
                "resumed_from_checkpoint": resumed_from_checkpoint,
                "resumed_epoch": resumed_epoch,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        return c_sha

    for ep in range(start_epoch, epochs):
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.eval()
        perm = torch.randperm(n_tot, device=device)
        loss_sum, steps = 0.0, 0
        for i in range(0, n_tot, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 4:
                continue
            bxp, bxs, bxsp, by, bvw = xp[idx], xs[idx], xsp[idx], yt[idx], vw[idx]
            if ep < swa_start:
                bxp = bxp + 0.03 * torch.randn_like(bxp)
                bxs = bxs + 0.03 * torch.randn_like(bxs)
                bxsp = bxsp + 0.03 * torch.randn_like(bxsp)
                bxsp = bxsp * (torch.rand((len(idx), 1, bxsp.shape[2]), device=device) > 0.08).float()
                sh = int(np.random.randint(-2, 3))
                if sh != 0:
                    bxs = torch.roll(bxs, shifts=sh, dims=2)
                if np.random.rand() < 0.25:
                    lam = float(np.random.beta(0.3, 0.3))
                    p2 = torch.randperm(len(idx), device=device)
                    bxp = lam * bxp + (1.0 - lam) * bxp[p2]
                    bxs = lam * bxs + (1.0 - lam) * bxs[p2]
                    bxsp = lam * bxsp + (1.0 - lam) * bxsp[p2]
                    opt.zero_grad()
                    lg, _ = model(bxp, bxs, bxsp)
                    l1 = F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none")
                    l2 = F.cross_entropy(lg, by[p2], weight=cw, label_smoothing=0.04, reduction="none")
                    loss = ((lam * l1 + (1.0 - lam) * l2) * (lam * bvw + (1.0 - lam) * bvw[p2])).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                    opt.step()
                    loss_sum += float(loss.item())
                    steps += 1
                    continue
            opt.zero_grad()
            lg, _ = model(bxp, bxs, bxsp)
            loss = (F.cross_entropy(lg, by, weight=cw, label_smoothing=0.04, reduction="none") * bvw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        tr_loss = loss_sum / max(steps, 1)

        if ep >= swa_start and (ep - swa_start) % 2 == 0:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
                swa_n = 1
            else:
                swa_n += 1
                for k, v in sd.items():
                    if v.is_floating_point():
                        swa_state[k] += (v.float() - swa_state[k]) / swa_n

        history.append({"epoch": ep + 1, "train_loss": round(tr_loss, 5), "lr": round(float(sched.get_last_lr()[0]), 7)})

        if pause_after_epoch is not None and (ep + 1) == pause_after_epoch and (ep + 1) < epochs:
            c_sha = _save_atomic_ckpt(ep + 1, "WAITING_FOR_GPU", f"Paused after epoch {ep + 1} for disconnect/resume verification")
            print(f"[train] Saved mid-training checkpoint at epoch {ep + 1}/{epochs} -> status=WAITING_FOR_GPU (sha={c_sha[:16]})")
            return {
                "status": "WAITING_FOR_GPU",
                "completed_epochs": ep + 1,
                "epochs_total": epochs,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": c_sha,
                "state_path": str(state_json),
                "seconds_this_segment": round(time.time() - t0, 2),
                "last_train_loss": round(tr_loss, 5),
            }

        if (ep + 1) % checkpoint_every == 0:
            _save_atomic_ckpt(ep + 1, "RUNNING", f"Periodic checkpoint at epoch {ep + 1}")

    if swa_state is not None:
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in swa_state.items()})
    model.eval()

    # NOTE (honest disclosure): This 20% stratified slice is an IN-SAMPLE subsample of
    # `staging_train` — NOT a held-out calibration split, because all specimens in
    # `y_train` were already used for gradient updates above. Because in-sample logits
    # are overconfident and bias NLL-fitted temperature downward, we apply a conservative
    # heuristic floor (>= 1.15) rather than peeking at `staging_dev_val`. Production
    # post-hoc temperature calibration should use a genuinely held-out calibration fold
    # disjoint from both training and evaluation cohorts.
    cal_rng = np.random.default_rng(seed + 77)
    cal_idx: List[int] = []
    for c in range(len(CLASSES_6)):
        c_pos = np.flatnonzero(y_train == c)
        cal_rng.shuffle(c_pos)
        cal_idx.extend(c_pos[: max(2, int(round(0.20 * len(c_pos))))].tolist())
    cal_idx_arr = np.array(sorted(cal_idx), dtype=np.int64)
    # Fit Mahalanobis OOD strictly on staging_train 4F embeddings
    lg_tr_all, z_tr_all = _torch_eval_logits_embeddings(
        model, stats, view_arrays[0][0], view_arrays[0][1], view_arrays[0][2], device
    )
    centroids, inv_cov, ood_thr = fit_mahalanobis_ood(z_tr_all, y_train, len(CLASSES_6), percentile=98.0)
    raw_temp = fit_temperature_scalar(lg_tr_all[cal_idx_arr], y_train[cal_idx_arr])
    temperature = float(max(raw_temp, 1.15))

    np_model, art_info = _export_tacnet_v2_artifact(
        model,
        stats,
        temperature=temperature,
        centroids=centroids,
        inv_cov=inv_cov,
        ood_thr=ood_thr,
        out_npz=out_npz,
        candidate_id="staging_gpu_candidate",
        dataset_fingerprint=dataset_fingerprint,
        n_train_specimens=int(n_base),
        extra_meta={
            "init_from": str(init_model_npz.name),
            "init_model_sha256": init_model_sha256,
            "epochs": epochs,
            "swa_start": swa_start,
            "swa_snapshots": swa_n,
            "temperature_used": round(temperature, 4),
            "temperature_calibration_note": (
                "Heuristic floor >= 1.15 over 20% in-sample staging_train subsample "
                "(not a held-out calibration split; staging_dev_val untouched)."
            ),
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "resumed_epoch": resumed_epoch,
        },
    )
    final_ckpt_sha = _save_atomic_ckpt(epochs, "COMPLETED", "Training finished and exported")

    return {
        "status": "COMPLETED",
        "model_torch": model,
        "stats": stats,
        "model_numpy": np_model,
        "artifact": art_info,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": final_ckpt_sha,
        "state_path": str(state_json),
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "resumed_epoch": resumed_epoch,
        "epochs_total": epochs,
        "swa_snapshots": swa_n,
        "temperature": round(temperature, 4),
        "n_train_specimens_consumed": int(n_base),
        "n_train_views_consumed": int(n_tot),
        "seconds_this_segment": round(time.time() - t0, 2),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "history_sample": [history[0], history[len(history) // 2], history[-1]] if history else [],
    }


def train_inferior_shuffled_candidate(
    *,
    Xp_tr: np.ndarray,
    Xs_tr: np.ndarray,
    Xsp_tr: np.ndarray,
    y_train: np.ndarray,
    out_npz: Path,
    dataset_fingerprint: str,
    epochs: int = 30,
    seed: int = 999,
) -> Dict[str, Any]:
    """Train a deliberately INFERIOR TacNetV2 on the exact same staging TRAIN cohort with shuffled labels."""
    import torch
    import torch.nn.functional as F
    from paxini_grip.tacnet_v2 import build_torch_tacnet_v2

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(y_train.copy())

    pm = Xp_tr.mean(axis=0).astype(np.float32)
    ps = np.maximum(Xp_tr.std(axis=0), 1e-6).astype(np.float32)
    sm = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
    ss = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    spm = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
    sps = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-6).astype(np.float32)
    stats = (pm, ps, sm, ss, spm, sps)

    xp = torch.from_numpy(np.clip((Xp_tr - pm) / ps, -8.0, 8.0).astype(np.float32)).to(device)
    xs = torch.from_numpy(np.clip((Xs_tr - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    xsp = torch.from_numpy(np.clip((Xsp_tr - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_shuf.astype(np.int64)).to(device)

    model = build_torch_tacnet_v2(len(CLASSES_6)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.0e-2)

    t0 = time.time()
    n_tot = len(y_shuf)
    last_loss = float("nan")
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tot, device=device)
        loss_sum, steps = 0.0, 0
        for i in range(0, n_tot, 64):
            idx = perm[i : i + 64]
            if len(idx) < 4:
                continue
            opt.zero_grad()
            lg, _ = model(xp[idx], xs[idx], xsp[idx])
            loss = F.cross_entropy(lg, yt[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        last_loss = loss_sum / max(steps, 1)

    model.eval()
    _, z_tr = _torch_eval_logits_embeddings(model, stats, Xp_tr, Xs_tr, Xsp_tr, device)
    centroids, inv_cov, ood_thr = fit_mahalanobis_ood(z_tr, y_shuf, len(CLASSES_6), percentile=98.0)

    np_model, art_info = _export_tacnet_v2_artifact(
        model,
        stats,
        temperature=1.0,
        centroids=centroids,
        inv_cov=inv_cov,
        ood_thr=ood_thr,
        out_npz=out_npz,
        candidate_id="inferior_shuffled_candidate",
        dataset_fingerprint=dataset_fingerprint,
        n_train_specimens=int(n_tot),
        extra_meta={
            "deliberately_inferior": True,
            "corruption": "shuffled_training_labels",
            "epochs": epochs,
            "seed": seed,
        },
    )
    return {
        "model_torch": model,
        "stats": stats,
        "model_numpy": np_model,
        "artifact": art_info,
        "seconds": round(time.time() - t0, 2),
        "final_train_loss": round(last_loss, 5),
        "n_train_specimens_consumed": int(n_tot),
    }


class MechanicalFeatureBaseline:
    """Pure-NumPy linear (L2 LogisticRegression) model on 40-dim mechanical contact features."""

    def __init__(
        self,
        *,
        coef: np.ndarray,
        intercept: np.ndarray,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        centroids: np.ndarray,
        ood_inv_cov: np.ndarray,
        ood_threshold: float,
    ):
        self.coef = np.asarray(coef, dtype=np.float32)
        self.intercept = np.asarray(intercept, dtype=np.float32)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float32)
        self.feat_std = np.maximum(np.asarray(feat_std, dtype=np.float32), 1e-6)
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.ood_inv_cov = np.asarray(ood_inv_cov, dtype=np.float32)
        self.ood_threshold = np.array([float(ood_threshold)], dtype=np.float32)
        self.class_names = list(CLASSES_6)

    def forward(self, xp: np.ndarray, xs: np.ndarray, xsp: np.ndarray):
        _ = (xs, xsp)
        x = np.clip((np.asarray(xp, dtype=np.float32) - self.feat_mean) / self.feat_std, -8.0, 8.0)
        logits = (self.coef @ x + self.intercept).astype(np.float32)
        s = logits.astype(np.float64)
        s -= np.max(s)
        probs = np.exp(s) / np.sum(np.exp(s))
        dist = float(_maha_distances(x[None, :], self.centroids, self.ood_inv_cov)[0])
        is_ood = dist > float(self.ood_threshold[0])
        return logits, probs.astype(np.float32), x, dist, is_ood

    @classmethod
    def fit_and_save(
        cls,
        Xp_tr: np.ndarray,
        y_train: np.ndarray,
        out_npz: Path,
        dataset_fingerprint: str,
    ) -> Tuple["MechanicalFeatureBaseline", Dict[str, Any]]:
        from sklearn.linear_model import LogisticRegression

        t0 = time.time()
        mean = Xp_tr.mean(axis=0).astype(np.float32)
        std = np.maximum(Xp_tr.std(axis=0), 1e-6).astype(np.float32)
        Xz = np.clip((Xp_tr - mean) / std, -8.0, 8.0)

        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(Xz, y_train)
        centroids, inv_cov, ood_thr = fit_mahalanobis_ood(Xz, y_train, len(CLASSES_6), percentile=98.0)

        model = cls(
            coef=clf.coef_.astype(np.float32),
            intercept=clf.intercept_.astype(np.float32),
            feat_mean=mean,
            feat_std=std,
            centroids=centroids,
            ood_inv_cov=inv_cov,
            ood_threshold=ood_thr,
        )
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_npz,
            coef=model.coef,
            intercept=model.intercept,
            feat_mean=model.feat_mean,
            feat_std=model.feat_std,
            centroids=model.centroids,
            ood_inv_cov=model.ood_inv_cov,
            ood_threshold=model.ood_threshold,
        )
        f_sha = file_sha256(out_npz)
        meta_path = out_npz.with_name(f"{out_npz.stem}_meta.json")
        atomic_write_json(
            meta_path,
            {
                "schema": "paxini_mech_linear_baseline_v1",
                "candidate_id": "mechanical_baseline",
                "algorithm": "L2_LogisticRegression_C0.5_40d_phys",
                "class_names": list(CLASSES_6),
                "dataset_fingerprint": dataset_fingerprint,
                "n_train_specimens": int(len(y_train)),
                "file_sha256": f_sha,
                "fit_seconds": round(time.time() - t0, 3),
            },
        )
        return model, {
            "npz_path": str(out_npz),
            "meta_path": str(meta_path),
            "file_sha256": f_sha,
            "fit_seconds": round(time.time() - t0, 3),
        }


# ---------------------------------------------------------------------------
# Step 4 & 5: Comprehensive 7-Model Evaluation & Bahasa Indonesia Guidance
# ---------------------------------------------------------------------------


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (float(mask.sum()) / max(n, 1)) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return round(float(ece), 5)


def _compute_metrics_block(
    probs: np.ndarray,
    y_true: np.ndarray,
    is_ood_arr: np.ndarray,
) -> Dict[str, Any]:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    preds = probs.argmax(axis=1)
    n = len(y_true)
    joint_acc = float(np.mean(preds == y_true))

    prod_true = np.array([CLASSES_6[i].split("|")[0] for i in y_true])
    prod_pred = np.array([CLASSES_6[i].split("|")[0] for i in preds])
    prod_acc = float(np.mean(prod_pred == prod_true))

    fr_true = np.array([CLASSES_6[i].split("|")[1] for i in y_true])
    fr_pred = np.array([CLASSES_6[i].split("|")[1] for i in preds])
    fr_acc = float(np.mean(fr_pred == fr_true))

    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, preds, labels=list(range(len(CLASSES_6))), zero_division=0
    )
    macro_f1 = float(np.mean(f1_arr))
    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASSES_6)))).tolist()

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cname in enumerate(CLASSES_6):
        per_class[cname] = {
            "precision": round(float(p_arr[idx]), 4),
            "recall": round(float(r_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(sup_arr[idx]),
        }

    confs = probs.max(axis=1)
    not_ood = ~is_ood_arr
    ret80 = not_ood & (confs >= 0.80)
    correct = (preds == y_true).astype(np.float64)

    return {
        "n": int(n),
        "joint_6class_acc": round(joint_acc, 4),
        "product_acc": round(prod_acc, 4),
        "freshness_acc": round(fr_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece_10bin": _compute_ece(probs, y_true, n_bins=10),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(CLASSES_6),
            "matrix": cm,
        },
        "abstention": {
            "coverage_not_ood": round(float(not_ood.mean()), 4),
            "selective_acc_not_ood": round(float(correct[not_ood].mean()), 4) if np.any(not_ood) else None,
            "coverage_not_ood_conf80": round(float(ret80.mean()), 4),
            "selective_acc_not_ood_conf80": round(float(correct[ret80].mean()), 4) if np.any(ret80) else None,
            "mean_confidence": round(float(confs.mean()), 4),
        },
    }


def _bootstrap_ci_specimen_cluster(
    spec_probs: np.ndarray,
    spec_y: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 2027,
) -> Dict[str, List[float]]:
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    n = len(spec_y)
    preds = spec_probs.argmax(axis=1)
    prod_t = np.array([CLASSES_6[i].split("|")[0] for i in spec_y])
    prod_p = np.array([CLASSES_6[i].split("|")[0] for i in preds])
    fr_t = np.array([CLASSES_6[i].split("|")[1] for i in spec_y])
    fr_p = np.array([CLASSES_6[i].split("|")[1] for i in preds])

    j_arr = np.empty(n_boot, dtype=np.float64)
    p_arr = np.empty(n_boot, dtype=np.float64)
    f_arr = np.empty(n_boot, dtype=np.float64)
    mf1_arr = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        j_arr[b] = np.mean(preds[idx] == spec_y[idx])
        p_arr[b] = np.mean(prod_p[idx] == prod_t[idx])
        f_arr[b] = np.mean(fr_p[idx] == fr_t[idx])
        mf1_arr[b] = f1_score(spec_y[idx], preds[idx], labels=list(range(len(CLASSES_6))), average="macro", zero_division=0)

    def _ci(arr: np.ndarray) -> List[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_resamples": n_boot,
        "joint_6class_acc_ci95": _ci(j_arr),
        "product_acc_ci95": _ci(p_arr),
        "freshness_acc_ci95": _ci(f_arr),
        "macro_f1_ci95": _ci(mf1_arr),
    }


def evaluate_single_model(
    model_id: str,
    model_obj: Any,
    *,
    Xp_ev: np.ndarray,
    Xs_ev: np.ndarray,
    Xsp_ev: np.ndarray,
    Xp_im: np.ndarray,
    Xs_im: np.ndarray,
    Xsp_im: np.ndarray,
    y_ev: np.ndarray,
    specimen_ids: Sequence[str],
    empty_probes: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    overlap_disclosure: str,
    init_weights_overlap_eval_cohort: bool = False,
) -> Dict[str, Any]:
    n = len(y_ev)
    # Warmup 3 episodes for accurate CPU latency measurement
    for i in range(min(3, n)):
        model_obj.forward(Xp_ev[i], Xs_ev[i], Xsp_ev[i])

    probs = np.zeros((n, len(CLASSES_6)), dtype=np.float64)
    is_ood_arr = np.zeros(n, dtype=bool)
    lat_ms = np.zeros(n, dtype=np.float64)

    for i in range(n):
        t0 = time.perf_counter()
        _, p_i, _, _, ood_i = model_obj.forward(Xp_ev[i], Xs_ev[i], Xsp_ev[i])
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0
        probs[i] = p_i
        is_ood_arr[i] = bool(ood_i)

    # Secondary Sim-2F Index+Middle accuracy on the exact same staging DEV_VAL
    im_preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        _, p_i, _, _, _ = model_obj.forward(Xp_im[i], Xs_im[i], Xsp_im[i])
        im_preds[i] = int(np.argmax(p_i))
    sim2f_im_acc = round(float(np.mean(im_preds == y_ev)), 4)

    # Specimen-level aggregation (mean predicted probabilities per physical_specimen_id)
    by_spec: Dict[str, List[int]] = defaultdict(list)
    for idx, sid in enumerate(specimen_ids):
        by_spec[str(sid)].append(idx)
    ordered_specs = sorted(by_spec.keys())
    spec_probs = np.zeros((len(ordered_specs), len(CLASSES_6)), dtype=np.float64)
    spec_y = np.zeros(len(ordered_specs), dtype=np.int64)
    spec_ood = np.zeros(len(ordered_specs), dtype=bool)
    for j, sid in enumerate(ordered_specs):
        idxs = by_spec[sid]
        spec_probs[j] = probs[idxs].mean(axis=0)
        spec_y[j] = y_ev[idxs[0]]
        spec_ood[j] = bool(np.all(is_ood_arr[idxs]))

    # Negative rejection on 20 synthetic empty-pinch probes
    emp_ood, emp_rej80, emp_confs, emp_dists = [], [], [], []
    for _, pxp, pxs, pxsp in empty_probes:
        _, p_i, _, d_i, ood_i = model_obj.forward(pxp, pxs, pxsp)
        cmax = float(np.max(p_i))
        emp_ood.append(bool(ood_i))
        emp_rej80.append(bool(ood_i or cmax < 0.80))
        emp_confs.append(cmax)
        emp_dists.append(float(d_i))

    ep_metrics = _compute_metrics_block(probs, y_ev, is_ood_arr)
    sp_metrics = _compute_metrics_block(spec_probs, spec_y, spec_ood)
    ci95 = _bootstrap_ci_specimen_cluster(spec_probs, spec_y, n_boot=1000, seed=2027)

    return {
        "model_id": model_id,
        "init_weights_overlap_eval_cohort": bool(init_weights_overlap_eval_cohort),
        "overlap_disclosure": overlap_disclosure,
        "episode_level": ep_metrics,
        "specimen_level": sp_metrics,
        "bootstrap_95_ci": ci95,
        "sim2f_index_middle_joint_acc": sim2f_im_acc,
        "negative_rejection_synthetic_empty_pinch": {
            "n_probes": len(empty_probes),
            "ood_flag_rate": round(float(np.mean(emp_ood)), 4),
            "reject_rate_ood_or_conf80": round(float(np.mean(emp_rej80)), 4),
            "mean_confidence": round(float(np.mean(emp_confs)), 4),
            "mean_maha_dist": round(float(np.mean(emp_dists)), 4),
        },
        "inference_latency_cpu_ms": {
            "mean": round(float(np.mean(lat_ms)), 3),
            "p50": round(float(np.percentile(lat_ms, 50)), 3),
            "p95": round(float(np.percentile(lat_ms, 95)), 3),
        },
    }


def evaluate_promotion_gate(
    candidate_report: Mapping[str, Any],
    *,
    baseline_report: Mapping[str, Any],
    parity_report: Mapping[str, Any],
    champion_report: Optional[Mapping[str, Any]] = None,
    init_weights_overlap_eval_cohort: bool = False,
    overlap_disclosure: Optional[str] = None,
) -> Dict[str, Any]:
    """Automated champion-vs-challenger staging gate (fail-closed on pre-training overlap).

    Never auto-promotes without YC approval, and NEVER returns
    ``ELIGIBLE_PENDING_YC_APPROVAL`` when the candidate's init weights overlap the
    evaluation cohort (must return ``INCONCLUSIVE_PRETRAIN_OVERLAP`` when technical
    gates pass under overlap, or ``REJECT`` if any technical/champion gate fails).
    """
    sp = candidate_report["specimen_level"]
    base_sp = baseline_report["specimen_level"]
    has_pretrain_overlap = bool(
        init_weights_overlap_eval_cohort
        or candidate_report.get("init_weights_overlap_eval_cohort", False)
    )

    checks: Dict[str, bool] = {
        "parity_under_1e5": bool(parity_report.get("passed", False)),
        "joint_acc_above_floor_0.70": sp["joint_6class_acc"] >= 0.70,
        "macro_f1_above_floor_0.65": sp["macro_f1"] >= 0.65,
        "freshness_acc_above_floor_0.75": sp["freshness_acc"] >= 0.75,
        "ece_below_0.25": sp["ece_10bin"] <= 0.25,
        "beats_or_matches_mech_baseline_minus_0.02": sp["joint_6class_acc"] >= (base_sp["joint_6class_acc"] - 0.02),
    }

    champion_comparison: Optional[Dict[str, Any]] = None
    if champion_report is not None:
        champ_sp = champion_report["specimen_level"]
        cand_sim2f = candidate_report.get("sim2f_index_middle_joint_acc")
        champ_sim2f = champion_report.get("sim2f_index_middle_joint_acc")
        sim2f_delta = (
            round(float(cand_sim2f - champ_sim2f), 4)
            if cand_sim2f is not None and champ_sim2f is not None
            else None
        )
        checks["beats_or_matches_champion_joint_acc"] = sp["joint_6class_acc"] >= champ_sp["joint_6class_acc"]
        checks["beats_or_matches_champion_macro_f1"] = sp["macro_f1"] >= champ_sp["macro_f1"]
        champion_comparison = {
            "champion_model_id": champion_report.get("model_id", "gen5_champion"),
            "candidate_joint_6class_acc": sp["joint_6class_acc"],
            "champion_joint_6class_acc": champ_sp["joint_6class_acc"],
            "joint_6class_acc_delta": round(float(sp["joint_6class_acc"] - champ_sp["joint_6class_acc"]), 4),
            "candidate_product_acc": sp["product_acc"],
            "champion_product_acc": champ_sp["product_acc"],
            "product_acc_delta": round(float(sp["product_acc"] - champ_sp["product_acc"]), 4),
            "candidate_freshness_acc": sp["freshness_acc"],
            "champion_freshness_acc": champ_sp["freshness_acc"],
            "freshness_acc_delta": round(float(sp["freshness_acc"] - champ_sp["freshness_acc"]), 4),
            "candidate_macro_f1": sp["macro_f1"],
            "champion_macro_f1": champ_sp["macro_f1"],
            "macro_f1_delta": round(float(sp["macro_f1"] - champ_sp["macro_f1"]), 4),
            "candidate_ece_10bin": sp["ece_10bin"],
            "champion_ece_10bin": champ_sp["ece_10bin"],
            "ece_10bin_delta": round(float(sp["ece_10bin"] - champ_sp["ece_10bin"]), 5),
            "candidate_sim2f_index_middle_joint_acc": cand_sim2f,
            "champion_sim2f_index_middle_joint_acc": champ_sim2f,
            "sim2f_index_middle_joint_acc_delta": sim2f_delta,
            "non_regression_passed": bool(
                checks["beats_or_matches_champion_joint_acc"]
                and checks["beats_or_matches_champion_macro_f1"]
            ),
        }

    mechanical_baseline_comparison = {
        "baseline_model_id": baseline_report.get("model_id", "mechanical_baseline"),
        "candidate_joint_6class_acc": sp["joint_6class_acc"],
        "baseline_joint_6class_acc": base_sp["joint_6class_acc"],
        "joint_6class_acc_delta": round(float(sp["joint_6class_acc"] - base_sp["joint_6class_acc"]), 4),
        "candidate_macro_f1": sp["macro_f1"],
        "baseline_macro_f1": base_sp["macro_f1"],
        "macro_f1_delta": round(float(sp["macro_f1"] - base_sp["macro_f1"]), 4),
    }

    technical_failed = [k for k, ok in checks.items() if not ok]
    checks["no_pretrain_eval_cohort_overlap"] = not has_pretrain_overlap
    failed = [k for k, ok in checks.items() if not ok]

    effective_disclosure = (
        overlap_disclosure
        or (GEN5_PRETRAIN_OVERLAP_DISCLOSURE if has_pretrain_overlap else None)
    )

    if technical_failed:
        decision = "REJECT"
        reason = f"Failed automated staging gates: {', '.join(technical_failed)}"
    elif has_pretrain_overlap:
        decision = "INCONCLUSIVE_PRETRAIN_OVERLAP"
        reason = (
            "Passed technical parity, floor, mechanical-baseline, and Gen 5 champion-delta "
            "checks on staging_dev_val, HOWEVER candidate init weights overlap the evaluation "
            "cohort because Gen 5's training set included these historical recordings "
            "(358/475 historical independent_val overlap + 890 historical splits['train']). "
            "Verdict is INCONCLUSIVE_PRETRAIN_OVERLAP (never ELIGIBLE_PENDING_YC_APPROVAL); "
            "clean post-cutoff prospective evaluation is required before YC promotion review."
        )
    else:
        decision = "ELIGIBLE_PENDING_YC_APPROVAL"
        reason = (
            "Passed all clean-cohort quality, parity, mechanical-baseline, and champion-delta "
            "staging gates with zero pre-training overlap; frozen Gen 5 champion preserved pending YC sign-off."
        )

    return {
        "model_id": candidate_report["model_id"],
        "decision": decision,
        "promotion_eligible": decision == "ELIGIBLE_PENDING_YC_APPROVAL",
        "pretrain_overlap_detected": has_pretrain_overlap,
        "overlap_disclosure": effective_disclosure,
        "failed_gates": failed,
        "technical_failed_gates": technical_failed,
        "checks": checks,
        "champion_comparison": champion_comparison,
        "mechanical_baseline_comparison": mechanical_baseline_comparison,
        "reason": reason,
        "auto_promoted": False,
        "yc_approval_required": True,
    }


def generate_bahasa_indonesia_worker_tasks(
    staging_candidate_report: Mapping[str, Any],
    mech_baseline_report: Mapping[str, Any],
    staging_per_class_counts: Mapping[str, Mapping[str, int]],
) -> Dict[str, Any]:
    """Generate concrete Bahasa Indonesia collection tasks strictly from staging DEV_VAL."""
    sp = staging_candidate_report["specimen_level"]
    per_cls = sp["per_class"]
    cm = sp["confusion_matrix"]["matrix"]
    labels = sp["confusion_matrix"]["labels"]

    # Rank weakest classes on staging DEV_VAL by F1 then support
    ranked_weak = sorted(
        CLASSES_6,
        key=lambda c: (per_cls[c]["f1"], per_cls[c]["recall"], staging_per_class_counts[c]["total_specimens"]),
    )
    # Identify top off-diagonal confusions on staging DEV_VAL
    confusions: List[Tuple[int, str, str]] = []
    for i, true_c in enumerate(labels):
        for j, pred_c in enumerate(labels):
            if i != j and cm[i][j] > 0:
                confusions.append((int(cm[i][j]), true_c, pred_c))
    confusions.sort(reverse=True)

    # Identify classes with smallest physical specimen supply in staging
    scarce = sorted(CLASSES_6, key=lambda c: staging_per_class_counts[c]["total_specimens"])

    priority_targets: List[Dict[str, Any]] = []
    used: set[str] = set()
    for c in ranked_weak[:2] + scarce[:2]:
        if c not in used:
            used.add(c)
            priority_targets.append(
                {
                    "class_key": c,
                    "label_id": ID_SKU_LABEL[c],
                    "dev_val_f1": per_cls[c]["f1"],
                    "dev_val_recall": per_cls[c]["recall"],
                    "dev_val_precision": per_cls[c]["precision"],
                    "current_staging_specimens": int(staging_per_class_counts[c]["total_specimens"]),
                    "recommended_new_physical_specimens": 40 if staging_per_class_counts[c]["total_specimens"] < 120 else 25,
                }
            )

    top_conf_lines: List[str] = []
    for cnt, tc, pc in confusions[:3]:
        top_conf_lines.append(
            f"- Kebingungan #{len(top_conf_lines) + 1} ({cnt} spesimen di staging DEV_VAL): "
            f"{ID_SKU_LABEL[tc]} sering salah terdeteksi sebagai {ID_SKU_LABEL[pc]}."
        )
    if not top_conf_lines:
        top_conf_lines.append(
            "- Tidak ada kesalahan klasifikasi mayor di staging DEV_VAL; fokus utama adalah "
            "menambah variasi batch/toko roti baru untuk kelas dengan jumlah spesimen paling sedikit."
        )

    instructions_id: List[str] = [
        "=== INSTRUKSI PENGUMPULAN DATA OPERATOR (BERDASARKAN STAGING DEV_VAL SAJA) ===",
        "ATURAN WAJIB: Gunakan spesimen roti FISIK BARU dari batch/hari produksi BERBEDA. "
        "JANGAN mengunggah ulang atau merekam ulang roti yang sama.",
    ]
    for rank, tgt in enumerate(priority_targets, start=1):
        instructions_id.append(
            f"{rank}. PRIORITAS #{rank} — {tgt['label_id']}: Kumpulkan minimal "
            f"{tgt['recommended_new_physical_specimens']} spesimen fisik BARU "
            f"(saat ini baru {tgt['current_staging_specimens']} spesimen di staging; "
            f"F1 DEV_VAL={tgt['dev_val_f1']:.2f}, Recall={tgt['dev_val_recall']:.2f}). "
            f"Ambil dari minimal 2 batch/kemasan berbeda dan lakukan kalibrasi ulang (tare) setiap ganti batch."
        )
    instructions_id.extend(
        [
            "POLA KESALAHAN UTAMA DI STAGING DEV_VAL:",
            *top_conf_lines,
            "TEKNIK PENCENGKRAMAN SARUNG TANGAN (WAJIB 4 JARI / INDEX+MIDDLE BERSIH):",
            "- Pastikan ke-4 sensor ujung jari (Index, Middle, Ring, Little) menyentuh permukaan roti dengan mantap "
            "(tekan perlahan 1–2 detik sampai puncak gaya lalu lepas mulus — jangan menyentak).",
            "- Untuk perbandingan SEGAR vs BASI, pastikan sampel BASI benar-benar berumur >= 24–48 jam terbuka "
            "dan catat kode batch baru (`batch_id`) serta `physical_specimen_id` unik untuk tiap potong roti.",
            "- Lakukan 5 rekaman NEGATIF / TANPA ROTI (cubit udara kosong atau permukaan meja keras) di akhir shift "
            "untuk memperkuat penolakan OOD/negatif.",
        ]
    )

    return {
        "source_split_strictly": "staging_dev_val_only",
        "staging_locked_eval_accessed": False,
        "staging_candidate_dev_val_joint_acc": sp["joint_6class_acc"],
        "mech_baseline_dev_val_joint_acc": mech_baseline_report["specimen_level"]["joint_6class_acc"],
        "priority_targets": priority_targets,
        "top_dev_val_confusions": [
            {"count": cnt, "true_class": tc, "predicted_class": pc} for cnt, tc, pc in confusions[:5]
        ],
        "instructions_bahasa_indonesia": instructions_id,
    }


# ---------------------------------------------------------------------------
# End-to-End Staging Driver CLI
# ---------------------------------------------------------------------------


def run_staging_e2e(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from paxini_grip.tacnet_v2 import TacNetV2

    staging_root = Path(args.staging_root)
    split_manifest_path = Path(args.split_manifest)
    unpacked_shifts_dir = Path(args.unpacked_shifts_dir)
    staging_root = validate_staging_root_isolated(
        staging_root,
        protected_dirs=[unpacked_shifts_dir, split_manifest_path.parent],
    )
    models_dir = Path(args.models_dir)
    artifacts_dir = staging_root / "artifacts"
    checkpoints_dir = staging_root / "checkpoints"
    reports_dir = staging_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage isolated dataset & prove duplicate re-upload idempotency
    ingest_proof = stage_isolated_dataset(
        staging_root=staging_root,
        split_manifest_path=split_manifest_path,
        unpacked_shifts_dir=unpacked_shifts_dir,
        expected_split_sha256=args.expected_split_sha256,
        extract_workers=args.extract_workers,
        force_rebuild=args.force_rebuild_data,
    )
    dataset_fp = ingest_proof["dataset_fingerprint_after_initial"]

    # Load extracted staging cache (ONLY staging_train + staging_dev_val; NEVER locked_eval!)
    cache_path = Path(ingest_proof["feature_extraction"]["cache_path"])
    with np.load(cache_path, allow_pickle=True) as cd:
        split_tag = cd["split_tag"].tolist()
        spec_ids = cd["specimen_ids"].tolist()
        y_all = cd["y"]
        Xp_4f, Xs_4f, Xsp_4f = cd["Xp_4f"], cd["Xs_4f"], cd["Xsp_4f"]
        Xp_top, Xs_top, Xsp_top = cd["Xp_top"], cd["Xs_top"], cd["Xsp_top"]
        Xp_alt, Xs_alt, Xsp_alt = cd["Xp_alt"], cd["Xs_alt"], cd["Xsp_alt"]
        Xp_im, Xs_im, Xsp_im = cd["Xp_im"], cd["Xs_im"], cd["Xsp_im"]

    assert set(split_tag) == {"staging_train", "staging_dev_val"}, f"Unexpected splits in cache: {set(split_tag)}"
    tr_m = np.array([t == "staging_train" for t in split_tag], dtype=bool)
    dv_m = np.array([t == "staging_dev_val" for t in split_tag], dtype=bool)

    y_tr = y_all[tr_m]
    y_dv = y_all[dv_m]
    dv_spec_ids = [s for s, keep in zip(spec_ids, dv_m) if keep]

    train_views = [
        (Xp_4f[tr_m], Xs_4f[tr_m], Xsp_4f[tr_m], 1.0),
        (Xp_top[tr_m], Xs_top[tr_m], Xsp_top[tr_m], 0.8),
        (Xp_alt[tr_m], Xs_alt[tr_m], Xsp_alt[tr_m], 0.7),
        (Xp_im[tr_m], Xs_im[tr_m], Xsp_im[tr_m], 0.9),
    ]

    gen5_path = models_dir / "bakery_tacnet_v2.npz"
    b_prime_path = models_dir / "tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz"
    c_prime_path = models_dir / "tacnet_v2_C_prime_finetune_f5e872b4.npz"
    e_prime_path = models_dir / "tacnet_v2_E_prime_finetune_f5e872b4.npz"
    for p in (gen5_path, b_prime_path, c_prime_path, e_prime_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required comparison model artifact: {p}")

    # 2. Real L4 GPU training with genuine mid-training checkpoint save -> WAITING_FOR_GPU -> resume
    cand_npz = artifacts_dir / "staging_gpu_candidate.npz"
    pause_ep = args.pause_after_epoch if args.pause_after_epoch > 0 else None
    if args.resume:
        seg1 = {"status": "SKIPPED_EXTERNAL_RESUME", "reason": "Launched directly with --resume"}
        print(f"[run] Resuming staging_gpu_candidate directly from saved checkpoint -> epoch {args.epochs}...")
        seg2 = train_staging_gpu_candidate_with_resume(
            init_model_npz=gen5_path,
            view_arrays=train_views,
            y_train=y_tr,
            checkpoint_dir=checkpoints_dir,
            out_npz=cand_npz,
            dataset_fingerprint=dataset_fp,
            epochs=args.epochs,
            swa_start=args.swa_start,
            lr=args.lr,
            seed=args.seed,
            pause_after_epoch=None,
            resume=True,
        )
    elif pause_ep is not None and pause_ep < args.epochs:
        print(f"[run] Segment 1: training staging_gpu_candidate epochs 0 -> {pause_ep} (then checkpoint & WAITING_FOR_GPU)...")
        seg1 = train_staging_gpu_candidate_with_resume(
            init_model_npz=gen5_path,
            view_arrays=train_views,
            y_train=y_tr,
            checkpoint_dir=checkpoints_dir,
            out_npz=cand_npz,
            dataset_fingerprint=dataset_fp,
            epochs=args.epochs,
            swa_start=args.swa_start,
            lr=args.lr,
            seed=args.seed,
            pause_after_epoch=pause_ep,
            resume=False,
        )
        assert seg1["status"] == "WAITING_FOR_GPU", f"Expected WAITING_FOR_GPU pause, got {seg1['status']}"

        print(f"[run] Segment 2: resuming staging_gpu_candidate from saved checkpoint epoch {pause_ep} -> {args.epochs}...")
        seg2 = train_staging_gpu_candidate_with_resume(
            init_model_npz=gen5_path,
            view_arrays=train_views,
            y_train=y_tr,
            checkpoint_dir=checkpoints_dir,
            out_npz=cand_npz,
            dataset_fingerprint=dataset_fp,
            epochs=args.epochs,
            swa_start=args.swa_start,
            lr=args.lr,
            seed=args.seed,
            pause_after_epoch=None,
            resume=True,
        )
    else:
        seg1 = {"status": "DISABLED", "reason": "pause_after_epoch=0"}
        seg2 = train_staging_gpu_candidate_with_resume(
            init_model_npz=gen5_path,
            view_arrays=train_views,
            y_train=y_tr,
            checkpoint_dir=checkpoints_dir,
            out_npz=cand_npz,
            dataset_fingerprint=dataset_fp,
            epochs=args.epochs,
            swa_start=args.swa_start,
            lr=args.lr,
            seed=args.seed,
            pause_after_epoch=None,
            resume=False,
        )
    assert seg2["status"] == "COMPLETED"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cand_parity = verify_torch_vs_numpy_parity(
        seg2["model_torch"],
        seg2["stats"],
        seg2["model_numpy"],
        Xp_4f[dv_m],
        Xs_4f[dv_m],
        Xsp_4f[dv_m],
        device,
        max_tol=1e-5,
    )
    print(f"[parity] staging_gpu_candidate max_abs_diff_logits={cand_parity['max_abs_diff_logits']:.2e}, "
          f"probs={cand_parity['max_abs_diff_probs']:.2e} (PASS)")

    # 3. Train Deliberately Inferior Candidate (shuffled labels on exact same staging TRAIN)
    inf_npz = artifacts_dir / "staging_inferior_shuffled.npz"
    print("[run] Training deliberately inferior candidate (shuffled labels) on exact same staging TRAIN...")
    inf_res = train_inferior_shuffled_candidate(
        Xp_tr=Xp_4f[tr_m],
        Xs_tr=Xs_4f[tr_m],
        Xsp_tr=Xsp_4f[tr_m],
        y_train=y_tr,
        out_npz=inf_npz,
        dataset_fingerprint=dataset_fp,
        epochs=30,
        seed=args.seed + 957,
    )
    inf_parity = verify_torch_vs_numpy_parity(
        inf_res["model_torch"],
        inf_res["stats"],
        inf_res["model_numpy"],
        Xp_4f[dv_m],
        Xs_4f[dv_m],
        Xsp_4f[dv_m],
        device,
        max_tol=1e-5,
    )
    print(f"[parity] inferior_shuffled_candidate max_abs_diff_logits={inf_parity['max_abs_diff_logits']:.2e} (PASS)")

    # 4. Train Simple Mechanical-Feature Baseline on exact same staging TRAIN
    mech_npz = artifacts_dir / "staging_mech_baseline.npz"
    print("[run] Training simple mechanical-feature baseline (L2 LogisticRegression on 40d phys)...")
    mech_model, mech_art = MechanicalFeatureBaseline.fit_and_save(
        Xp_4f[tr_m],
        y_tr,
        mech_npz,
        dataset_fingerprint=dataset_fp,
    )

    # 5. Evaluate ALL 7 models on exact same staging DEV_VAL
    empty_probes = build_empty_pinch_probes(n_probes=20, seed=1234)
    models_to_eval = [
        (
            "gen5_champion",
            TacNetV2.load(gen5_path),
            "DISCLOSURE: Frozen production champion Gen 5's training set included these historical "
            "recordings (358/475 [75.4%] historical independent_val overlap + all 890 historical "
            "splits['train'] recordings, from which staging_dev_val is copied).",
            True,
        ),
        (
            "b_prime_finetune",
            TacNetV2.load(b_prime_path),
            "DISCLOSURE: Historical WS-D Round 2 model trained on all 890 historical splits['train'] episodes "
            "(which include the staging DEV_VAL specimens) and initialized from Gen 5; included for side-by-side staging parity.",
            True,
        ),
        (
            "c_prime_finetune",
            TacNetV2.load(c_prime_path),
            "DISCLOSURE: Historical WS-D Round 2 model trained on all 890 historical splits['train'] episodes "
            "(which include the staging DEV_VAL specimens) and initialized from Gen 5; included for side-by-side staging parity.",
            True,
        ),
        (
            "e_prime_finetune",
            TacNetV2.load(e_prime_path),
            "DISCLOSURE: Historical WS-D Round 2 model trained on all 890 historical splits['train'] episodes "
            "(which include the staging DEV_VAL specimens) and initialized from Gen 5; included for side-by-side staging parity.",
            True,
        ),
        (
            "mechanical_baseline",
            mech_model,
            "ZERO_OVERLAP_WITH_STAGING_DEV_VAL: Trained from scratch strictly on staging TRAIN physical specimens only.",
            False,
        ),
        (
            "staging_gpu_candidate",
            seg2["model_numpy"],
            GEN5_PRETRAIN_OVERLAP_DISCLOSURE,
            True,
        ),
        (
            "inferior_shuffled_candidate",
            inf_res["model_numpy"],
            "ZERO_OVERLAP_DELIBERATELY_INFERIOR: Trained from scratch on staging TRAIN specimens with "
            "shuffled labels; MUST be automatically REJECTED.",
            False,
        ),
    ]

    eval_results: Dict[str, Any] = {}
    for mid, mobj, disc, overlap_flag in models_to_eval:
        print(f"[eval] Scoring {mid} on {len(y_dv)} staging DEV_VAL episodes...")
        eval_results[mid] = evaluate_single_model(
            mid,
            mobj,
            Xp_ev=Xp_4f[dv_m],
            Xs_ev=Xs_4f[dv_m],
            Xsp_ev=Xsp_4f[dv_m],
            Xp_im=Xp_im[dv_m],
            Xs_im=Xs_im[dv_m],
            Xsp_im=Xsp_im[dv_m],
            y_ev=y_dv,
            specimen_ids=dv_spec_ids,
            empty_probes=empty_probes,
            overlap_disclosure=disc,
            init_weights_overlap_eval_cohort=overlap_flag,
        )

    # 6. Automated champion-vs-challenger promotion gates (fail-closed on pretrain overlap)
    gate_staging_cand = evaluate_promotion_gate(
        eval_results["staging_gpu_candidate"],
        baseline_report=eval_results["mechanical_baseline"],
        parity_report=cand_parity,
        champion_report=eval_results["gen5_champion"],
        init_weights_overlap_eval_cohort=True,
        overlap_disclosure=GEN5_PRETRAIN_OVERLAP_DISCLOSURE,
    )
    assert gate_staging_cand["decision"] != "ELIGIBLE_PENDING_YC_APPROVAL", (
        "CRITICAL: Pre-training-overlapped staging candidate must NEVER be marked ELIGIBLE_PENDING_YC_APPROVAL!"
    )
    gate_inferior = evaluate_promotion_gate(
        eval_results["inferior_shuffled_candidate"],
        baseline_report=eval_results["mechanical_baseline"],
        parity_report=inf_parity,
        champion_report=eval_results["gen5_champion"],
        init_weights_overlap_eval_cohort=False,
    )
    assert gate_inferior["decision"] == "REJECT", "CRITICAL: Deliberately inferior candidate was NOT rejected!"

    # 7. Bahasa Indonesia worker collection instructions (strictly from staging DEV_VAL)
    worker_guidance = generate_bahasa_indonesia_worker_tasks(
        eval_results["staging_gpu_candidate"],
        eval_results["mechanical_baseline"],
        ingest_proof["staging_partition_summary"]["per_class_counts"],
    )

    gpu_info: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "gpu_name": props.name,
                "vram_mib": round(props.total_memory / (1024**2), 1),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "tf32_disabled_for_fp32_parity": True,
            }
        )

    full_report = {
        "schema": "paxini_clp_staging_l4_proof_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_environment": {
            "colab_runtime": "runtimes/ws-b4-gen5-repro-l4",
            "staging_root": str(staging_root),
            "gpu": gpu_info,
        },
        "integrity_and_safety_guarantees": {
            "isolated_staging_root_only": True,
            "ws_d_directory_unmodified": True,
            "untouched_final_holdout_440_touched": False,
            "independent_val_475_used_in_training": False,
            "staging_locked_eval_133_touched": False,
            "champion_preserved": True,
            "active_champion": "models/bakery_tacnet_v2.npz (Gen 5)",
            "yc_approval_required_for_promotion": True,
            "gen5_historical_val_overlap_disclosure": (
                "PLAIN DISCLOSURE: Gen 5's training set included these historical recordings "
                "(358/475 [75.4%] historical independent_val overlap + all 890 historical "
                "splits['train'] recordings from which staging_train and staging_dev_val are copied). "
                "Therefore staging_gpu_candidate (initialized from Gen 5 weights) is contaminated by "
                "pre-training overlap on staging_dev_val and its promotion verdict MUST be "
                "INCONCLUSIVE_PRETRAIN_OVERLAP until evaluated on clean post-cutoff prospective data."
            ),
        },
        "dataset_and_idempotency_proof": ingest_proof,
        "checkpoint_resume_proof": {
            "segment_1_pause": seg1,
            "segment_2_resume": {
                "status": seg2["status"],
                "resumed_from_checkpoint": seg2["resumed_from_checkpoint"],
                "resumed_epoch": seg2["resumed_epoch"],
                "epochs_total": seg2["epochs_total"],
                "swa_snapshots": seg2["swa_snapshots"],
                "n_train_specimens_consumed": seg2["n_train_specimens_consumed"],
                "n_train_views_consumed": seg2["n_train_views_consumed"],
                "final_train_loss": seg2["final_train_loss"],
                "seconds_this_segment": seg2["seconds_this_segment"],
                "checkpoint_sha256": seg2["checkpoint_sha256"],
                "history_sample": seg2["history_sample"],
            },
        },
        "artifact_checksums": {
            "gen5_champion": {"file_sha256": file_sha256(gen5_path), "path": "models/bakery_tacnet_v2.npz"},
            "b_prime_finetune": {"file_sha256": file_sha256(b_prime_path), "path": "models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz"},
            "c_prime_finetune": {"file_sha256": file_sha256(c_prime_path), "path": "models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4.npz"},
            "e_prime_finetune": {"file_sha256": file_sha256(e_prime_path), "path": "models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz"},
            "mechanical_baseline": mech_art,
            "staging_gpu_candidate": seg2["artifact"],
            "inferior_shuffled_candidate": inf_res["artifact"],
        },
        "pytorch_vs_numpy_parity": {
            "staging_gpu_candidate": cand_parity,
            "inferior_shuffled_candidate": inf_parity,
        },
        "seven_model_staging_dev_val_comparison": {
            "eval_cohort": "staging_dev_val",
            "n_episodes": int(len(y_dv)),
            "n_unique_physical_specimens": int(len(set(dv_spec_ids))),
            "models": eval_results,
        },
        "promotion_gate_decisions": {
            "staging_gpu_candidate": gate_staging_cand,
            "inferior_shuffled_candidate": gate_inferior,
        },
        "worker_collection_guidance_bahasa_indonesia": worker_guidance,
    }

    out_report = Path(args.output_report)
    atomic_write_json(out_report, full_report)
    print(f"[done] Wrote full staging L4 proof report to {out_report}")
    return full_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Isolated CLP Colab L4 GPU Training, Checkpoint/Resume, and 7-Model Staging Evaluator."
    )
    p.add_argument(
        "--staging-root",
        default="/content/paxini_clp_staging",
        help="Isolated staging workspace directory on Colab.",
    )
    p.add_argument(
        "--split-manifest",
        default="/content/paxini_ces_ws_d/round2_verified/splits/partition_6class_conservative_f5e872b4.json",
        help="Verified WS-B partition manifest (read-only).",
    )
    p.add_argument(
        "--expected-split-sha256",
        default=EXPECTED_P6_SHA256,
        help="Expected SHA-256 of split manifest (fail-closed).",
    )
    p.add_argument(
        "--unpacked-shifts-dir",
        default="/content/unpacked_shifts",
        help="Read-only unpacked historical shifts directory.",
    )
    p.add_argument(
        "--models-dir",
        default="/content/paxini_clp_staging/models",
        help="Directory holding Gen 5, B', C', and E' .npz comparison models.",
    )
    p.add_argument(
        "--output-report",
        default="/content/paxini_clp_staging/reports/clp_staging_l4_proof.json",
        help="Destination path for the machine-readable proof JSON report.",
    )
    p.add_argument("--epochs", type=int, default=40, help="Total training epochs for staging GPU candidate.")
    p.add_argument("--swa-start", type=int, default=28, help="Epoch to begin SWA averaging.")
    p.add_argument("--pause-after-epoch", type=int, default=20, help="Mid-training pause epoch for resume proof (0 disables).")
    p.add_argument("--resume", action="store_true", help="Resume directly from existing WAITING_FOR_GPU checkpoint.")
    p.add_argument("--lr", type=float, default=4.0e-4, help="Initial AdamW learning rate.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    p.add_argument("--extract-workers", type=int, default=8, help="Parallel workers for feature extraction.")
    p.add_argument("--force-rebuild-data", action="store_true", help="Force rebuilding staging shifts and cache.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_staging_e2e(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
