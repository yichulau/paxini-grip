"""Four-Model Frozen Live & Replay Side-by-Side Comparison Runner (100% Rerun).

Captures each physical pinch ONCE on Paxini GEN4 hardware (or replays recorded
91 Hz ``independent_val`` episodes deterministically) and evaluates the identical
raw 91 Hz recording through four frozen ``TacNetV2`` checkpoints side-by-side:

  1. ``Gen5_Prod``         — Original Gen 5 Production Baseline (``gen5_raw``)
  2. ``B_prime_finetune``  — Corrected B' Fine-Tuned (``ws_d_shortcut_defended``)
  3. ``C_prime_finetune``  — Corrected C' Fine-Tuned (``ws_d_shortcut_defended``)
  4. ``E_prime_finetune``  — Corrected E' Fine-Tuned (``ws_d_shortcut_defended``)

Safety & Scientific Invariants:
  * **Round 2 Preprocessing Parity**: ``RawCapturedPinch`` always retains the
    FULL pre-sliced raw arrays plus optional view indices. For
    ``ws_d_shortcut_defended`` (B'/C'/E'), ``apply_shortcut_defences`` runs on
    the FULL episode FIRST and view slicing happens AFTERWARDS (matching
    ``75d1214d:scripts/run_colab_round2_verified.py`` ``_view_def``). For
    ``gen5_raw`` (Gen 5), raw arrays are sliced directly (matching ``_view_raw``).
  * **Frozen / Non-Destructive**: Zero online adaptation; all weight arrays are
    set read-only; never modifies ``models/bakery_tacnet_v2.npz``, online state,
    or calibration files. Writes ONLY to a brand-new ``<eval_dir>/<session_id>/``
    folder and refuses to overwrite an existing non-empty session directory.
  * **Blind Ground-Truth Prompt (Anti-Bias)**: In live mode, predictions are
    computed in memory and HELD BLIND until the operator enters ground truth
    (``1-6``, ``n``, explicit ``s`` to skip — never bare Enter — or ``q``).
  * **Honest Abstention**: When any model decides ``NOT_BREAD`` (OOD) or
    ``UNCERTAIN``, user-visible terminal and Rerun outputs NEVER display a bread
    class, confidence percentage, or class-fingerprinting envelope limit.
  * **Atomic Hardware Owner Lock**: Strictly parses explicit PID fields only,
    refuses unless PID is explicitly confirmed dead, checks ``lsof``, atomically
    acquires ``~/.paxini-hw/owner.lock`` (``O_CREAT | O_EXCL``), and releases
    ONLY its own PID lock in ``finally``. Never kills any process.
  * **Fail-Closed Holdout Guard**: Verifies split manifest SHA-256 and hashes
    the FULL pre-sliced arrays on EVERY replay path (``.npz``, folder, or HF
    snapshot), hard-blocking any ``untouched_final_holdout`` episode.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .blind_classifier import (
    BlindPrediction,
    EpisodeTensors,
    _default_display_name,
    _default_spoken_template,
    extract_episode_tensors,
    format_spoken_reveal,
)
from .challenge_runner import (
    DEFAULT_GEN5_BREAD_ENVELOPES,
    evaluate_bag_entry_guard,
    evaluate_bread_abstention,
    format_public_abstention_reasons,
)
from .episode_qc import compute_raw_tactile_sha256
from .rerun_ui import (
    _connect_or_spawn_rerun,
    _import_rerun,
    compute_contact_metrics,
    compute_dome_normals,
    resolve_surface_coords,
)
from .shortcut_defences import apply_shortcut_defences, resolve_index_middle_strict
from .tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    REQUIRED_V2_WEIGHT_KEYS,
    TacNetV2,
)
from .tactile_mapper import _open_boards, detect_paxini_ports
from .voxel_map import AutoTareTracker, is_fingertip_contact

# ---------------------------------------------------------------------------
# Constants & Canonical Four-Model Manifest
# ---------------------------------------------------------------------------

PREPROCESSING_GEN5_RAW = "gen5_raw"
PREPROCESSING_WS_D_DEFENDED = "ws_d_shortcut_defended"
VALID_PREPROCESSING_PATHS = (PREPROCESSING_GEN5_RAW, PREPROCESSING_WS_D_DEFENDED)

DATASET_ROLE_EVALUATION_ONLY = "evaluation_only"
EVAL_PURPOSE = "native_two_finger_and_four_model_live_eval"
DEFAULT_EVAL_DIR = Path("data/eval_recordings/four_model_compare")
DEFAULT_HW_OWNER_LOCK_PATH = Path.home() / ".paxini-hw" / "owner.lock"
DEFAULT_SPLIT_MANIFEST_PATH = Path("reports/ws_d/round2_verified/splits/partition_6class_conservative_f5e872b4.json")
EXPECTED_SPLIT_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
HF_DATASET_ID = "YiChuLau/paxini-paper-bag-tactile-91hz"
HF_DATASET_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"
NOT_BREAD_LABEL = "NOT_BREAD"
UNCERTAIN_LABEL = "UNCERTAIN"
HW_LOCK_OWNER_TAG = "paxini-grip-compare-models"

CAVEAT_BANNER_MARKDOWN = (
    "## EVALUATION ONLY — NOT PROMOTED\n\n"
    "> **CRITICAL SCIENTIFIC CAVEAT (1 — Overlap & 2F Gap):** Fine-tuned candidate checkpoints "
    "(`B_prime_finetune`, `C_prime_finetune`, `E_prime_finetune`) were warm-started from Gen 5: "
    "**358/475** `independent_val` episodes overlap Gen 5 pretraining (only **117/475** post-cutoff "
    "`SOFT-FRESH-R2` episodes are strictly unseen) and all candidates have **`n = 0` real 2-finger (2F) "
    "training data** (simulated 2F views only). Sidecar `holdout_accuracy` values are `independent_val` "
    "Sim-2F (NOT locked `untouched_final_holdout`) and are **never** shown as Locked Holdout Accuracy. "
    "**DO NOT PROMOTE** any candidate from this view alone.\n\n"
    "> **PARITY & GATE TRANSPARENCY (2 — Per-Model Tare, Windowing & Gates):** Live capture records the "
    "exact worker-style training window (**contact + 0.15 s release tail**) storing **RAW untared taxels "
    "(int16) & RAW untared wrench + tared metrics** (preventing wrench-only `AutoTareTracker` distortion; "
    "a pre-contact resting ring is retained strictly for QC baseline diagnostics and is NOT prepended into "
    "evaluated arrays). `Gen5_Prod` runs `gen5_raw` (worker-style raw + tared metrics + Gen 5 per-class "
    "bread envelopes); `B'`, `C'`, `E'` run `ws_d_shortcut_defended` (Round 2 per-episode median resting "
    "tare from the release tail on BOTH taxels & wrench + 8% peak trim + recomputed metrics + global "
    "Mahalanobis OOD + confidence/margin gates). All 4 models are strictly frozen (zero online adaptation)."
)

BREAD_CLASS_SHORT_LABELS: Dict[str, str] = {
    "croissant|verified_fresh": "Crois-Fr",
    "croissant|verified_stale": "Crois-St",
    "soft_bun|verified_fresh": "Bun-Fr",
    "soft_bun|verified_stale": "Bun-St",
    "white_sandwich_bread|verified_fresh": "WSB-Fr",
    "white_sandwich_bread|verified_stale": "WSB-St",
    NOT_BREAD_LABEL: "NOT_BREAD",
    UNCERTAIN_LABEL: "UNCERTAIN",
}

MODEL_SERIES_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Gen5_Prod": (72, 168, 255),
    "B_prime_finetune": (46, 204, 113),
    "C_prime_finetune": (245, 180, 72),
    "E_prime_finetune": (224, 108, 255),
}


@dataclass(frozen=True)
class CompareModelSpec:
    """Declarative specification for one frozen model in the 4-model comparison."""

    model_id: str
    display_label: str
    npz_path: Path
    meta_path: Optional[Path]
    preprocessing_path: str
    init_mode: str
    split_sha256: str
    epochs: int
    source_commit: str
    expected_file_sha256: Optional[str] = None
    expected_model_sha256: Optional[str] = None
    expected_backbone_fingerprint: Optional[str] = None
    expected_round2_backbone_fingerprint: Optional[str] = None
    expected_dataset_revision: Optional[str] = None
    has_pretrain_overlap_caveat: bool = True
    use_gen5_envelopes: bool = False


DEFAULT_FOUR_MODEL_SPECS: Tuple[CompareModelSpec, ...] = (
    CompareModelSpec(
        model_id="Gen5_Prod",
        display_label="Gen 5 Production Baseline",
        npz_path=Path("models/bakery_tacnet_v2.npz"),
        meta_path=Path("models/bakery_tacnet_v2_meta.json"),
        preprocessing_path=PREPROCESSING_GEN5_RAW,
        init_mode="from_scratch_gen5_swa",
        split_sha256="gen5_legacy_multiview",
        epochs=140,
        source_commit="2eb2d36",
        expected_file_sha256="01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7",
        expected_model_sha256="e12ce9fe76208ebaae144dc0ba5eb0efa361264aa92359bec124705ba36f6d5b",
        expected_backbone_fingerprint="c65fe82a5c869f5fbc455784d55fbd7492489cc68e0aa502b6f0e908b6976596",
        expected_round2_backbone_fingerprint="ff8be31b1adaad0119fc364437268978c88de53c7da841e7f7a0de8ed3b3e1a5",
        expected_dataset_revision=None,
        has_pretrain_overlap_caveat=False,
        use_gen5_envelopes=True,
    ),
    CompareModelSpec(
        model_id="B_prime_finetune",
        display_label="Corrected B' Fine-Tuned",
        npz_path=Path("models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz"),
        meta_path=Path("models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4_meta.json"),
        preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
        init_mode="finetune_gen5",
        split_sha256=EXPECTED_SPLIT_SHA256,
        epochs=45,
        source_commit="75d1214d",
        expected_file_sha256="287f06517288fb8ac02291491d9405f8c2a390cf1d4b97ab806e98897b15166d",
        expected_model_sha256="71f620f3ad751b317cac7e5993af4e4acf6f7d5d3fd41e29d21a5e3ac324ac2c",
        expected_backbone_fingerprint="e397a9e65c6ffec40db2932b5b550436dc3118fe9fd09e0b32f728080cea6332",
        expected_round2_backbone_fingerprint="191085720a0c2cab1be80b401f65a3f824752b1824b691cbe57dfa998fc2b4eb",
        expected_dataset_revision=HF_DATASET_REVISION,
        has_pretrain_overlap_caveat=True,
        use_gen5_envelopes=False,
    ),
    CompareModelSpec(
        model_id="C_prime_finetune",
        display_label="Corrected C' Fine-Tuned",
        npz_path=Path("models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4.npz"),
        meta_path=Path("models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4_meta.json"),
        preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
        init_mode="finetune_gen5",
        split_sha256=EXPECTED_SPLIT_SHA256,
        epochs=45,
        source_commit="a4d3fc9f",
        expected_file_sha256="1c23502930ab2f495477460b7475a335e48797d655ed7ffa0d8d4039e8bdad17",
        expected_model_sha256="4321ea5192b3279ec745b3016de4eeb54457af74244c949fabd51865b9301658",
        expected_backbone_fingerprint="e14e77a3607ebf14dc40be3ba815078d593e70c219850fa2de8463a2ef34f404",
        expected_round2_backbone_fingerprint="96ab85174e1352bd0058b1fa04e4bee15b25bcd0c4f1f0bde46e3b49d300e297",
        expected_dataset_revision=HF_DATASET_REVISION,
        has_pretrain_overlap_caveat=True,
        use_gen5_envelopes=False,
    ),
    CompareModelSpec(
        model_id="E_prime_finetune",
        display_label="Corrected E' Fine-Tuned",
        npz_path=Path("models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz"),
        meta_path=Path("models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4_meta.json"),
        preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
        init_mode="finetune_gen5",
        split_sha256=EXPECTED_SPLIT_SHA256,
        epochs=45,
        source_commit="75d1214d",
        expected_file_sha256="03812a6724547310ede07c4d9a41604801a49a8e7a072334cab73a2c110fca2f",
        expected_model_sha256="5e5d03adeb7a0a7b382df5acbfb9f99839868e7e3e18e84d8480767418554971",
        expected_backbone_fingerprint="54239ac7e7cb46e12470b41cac00daec6cf63584a39f78047c5f40aa8c3bc09a",
        expected_round2_backbone_fingerprint="70fdd298d5b7a8392681f744cdad80e90892d1807b1f7e66e0d2ecbde6d377af",
        expected_dataset_revision=HF_DATASET_REVISION,
        has_pretrain_overlap_caveat=True,
        use_gen5_envelopes=False,
    ),
)


class ManifestVerificationError(RuntimeError):
    """Raised when one or more frozen model binaries are missing or fail hash/provenance verification."""


class HardwareContentionError(RuntimeError):
    """Raised when the Paxini hardware owner lock or serial port is already held by another process."""


class HoldoutGuardError(ValueError):
    """Raised when replay attempts to touch any episode in ``untouched_final_holdout`` or split guard fails."""


class SessionExistsError(FileExistsError):
    """Raised when the target evaluation session directory already exists and is non-empty."""


@dataclass(frozen=True)
class VerifiedModelRecord:
    """Verified cryptographic & provenance record for a loaded frozen model."""

    model_id: str
    display_label: str
    npz_path: str
    meta_path: Optional[str]
    file_sha256: str
    model_sha256: str
    backbone_fingerprint: str
    round2_backbone_fingerprint: str
    preprocessing_path: str
    init_mode: str
    split_sha256: str
    epochs: int
    source_commit: str
    ood_threshold: float
    temperature: float
    model_generation: int
    model_banner: Optional[str]
    has_pretrain_overlap_caveat: bool
    use_gen5_envelopes: bool
    online_adaptation_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_label": self.display_label,
            "npz_path": self.npz_path,
            "meta_path": self.meta_path,
            "file_sha256": self.file_sha256,
            "model_sha256": self.model_sha256,
            "backbone_fingerprint": self.backbone_fingerprint,
            "round2_backbone_fingerprint": self.round2_backbone_fingerprint,
            "preprocessing_path": self.preprocessing_path,
            "init_mode": self.init_mode,
            "split_sha256": self.split_sha256,
            "epochs": self.epochs,
            "source_commit": self.source_commit,
            "ood_threshold": round(float(self.ood_threshold), 4),
            "temperature": round(float(self.temperature), 4),
            "model_generation": self.model_generation,
            "model_banner": self.model_banner,
            "has_pretrain_overlap_caveat": self.has_pretrain_overlap_caveat,
            "use_gen5_envelopes": self.use_gen5_envelopes,
            "online_adaptation_enabled": False,
        }


@dataclass
class LoadedCompareModel:
    """In-memory frozen ``TacNetV2`` wrapper with read-only weights and verified manifest record."""

    spec: CompareModelSpec
    record: VerifiedModelRecord
    model: TacNetV2


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _freeze_model_weights(model: TacNetV2) -> None:
    """Mark every weight array on ``TacNetV2`` read-only so weights cannot be mutated in memory."""
    for key in REQUIRED_V2_WEIGHT_KEYS:
        arr = getattr(model, key)
        if isinstance(arr, np.ndarray):
            arr.setflags(write=False)


def _require_non_empty_sha(item: Mapping[str, Any], key: str, model_id: str) -> str:
    val = item.get(key)
    if not isinstance(val, str) or len(val.strip()) != 64:
        raise ManifestVerificationError(
            f"Custom manifest entry [{model_id}] must provide a non-null 64-hex-char '{key}' "
            f"(got {val!r}); null/unpinned expected hashes are forbidden."
        )
    s = val.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", s):
        raise ManifestVerificationError(f"Custom manifest entry [{model_id}] has invalid hex '{key}': {val!r}")
    return s


def load_manifest_specs(
    manifest_json: Optional[Path] = None,
    *,
    selected_model_ids: Optional[Sequence[str]] = None,
    base_dir: Optional[Path] = None,
) -> List[CompareModelSpec]:
    """Resolve model specs from defaults or a custom manifest JSON, optionally filtering by model IDs."""
    root = base_dir if base_dir is not None else Path.cwd()
    if manifest_json is None:
        specs = [
            CompareModelSpec(
                model_id=s.model_id,
                display_label=s.display_label,
                npz_path=(s.npz_path if s.npz_path.is_absolute() else root / s.npz_path),
                meta_path=(
                    None
                    if s.meta_path is None
                    else (s.meta_path if s.meta_path.is_absolute() else root / s.meta_path)
                ),
                preprocessing_path=s.preprocessing_path,
                init_mode=s.init_mode,
                split_sha256=s.split_sha256,
                epochs=s.epochs,
                source_commit=s.source_commit,
                expected_file_sha256=s.expected_file_sha256,
                expected_model_sha256=s.expected_model_sha256,
                expected_backbone_fingerprint=s.expected_backbone_fingerprint,
                expected_round2_backbone_fingerprint=s.expected_round2_backbone_fingerprint,
                expected_dataset_revision=s.expected_dataset_revision,
                has_pretrain_overlap_caveat=s.has_pretrain_overlap_caveat,
                use_gen5_envelopes=s.use_gen5_envelopes,
            )
            for s in DEFAULT_FOUR_MODEL_SPECS
        ]
    else:
        raw = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
        entries = raw.get("models", raw) if isinstance(raw, dict) else raw
        if not isinstance(entries, list) or not entries:
            raise ManifestVerificationError(f"Manifest JSON at {manifest_json} must contain a non-empty list of models")
        m_root = Path(manifest_json).resolve().parent
        specs = []
        for item in entries:
            if not isinstance(item, dict) or not item.get("model_id"):
                raise ManifestVerificationError(f"Invalid manifest entry in {manifest_json}: {item!r}")
            mid = str(item["model_id"])
            exp_file_sha = _require_non_empty_sha(item, "expected_file_sha256", mid)
            exp_model_sha = _require_non_empty_sha(item, "expected_model_sha256", mid)
            exp_bp = item.get("expected_backbone_fingerprint")
            if exp_bp is not None:
                exp_bp = _require_non_empty_sha(item, "expected_backbone_fingerprint", mid)
            else:
                raise ManifestVerificationError(
                    f"Custom manifest entry [{mid}] must provide a non-null 64-hex-char 'expected_backbone_fingerprint'."
                )
            exp_r2_bp = item.get("expected_round2_backbone_fingerprint")
            if exp_r2_bp is not None:
                exp_r2_bp = _require_non_empty_sha(item, "expected_round2_backbone_fingerprint", mid)

            npz_p = Path(item["npz_path"])
            if not npz_p.is_absolute():
                npz_p = (root / npz_p) if (root / npz_p).exists() else (m_root / npz_p)
            meta_raw = item.get("meta_path")
            meta_p: Optional[Path] = None
            if meta_raw:
                mp = Path(meta_raw)
                meta_p = mp if mp.is_absolute() else ((root / mp) if (root / mp).exists() else (m_root / mp))
            specs.append(
                CompareModelSpec(
                    model_id=mid,
                    display_label=str(item.get("display_label", mid)),
                    npz_path=npz_p,
                    meta_path=meta_p,
                    preprocessing_path=str(item["preprocessing_path"]),
                    init_mode=str(item.get("init_mode", "unknown")),
                    split_sha256=str(item.get("split_sha256", "unknown")),
                    epochs=int(item.get("epochs", 0)),
                    source_commit=str(item.get("source_commit", "unknown")),
                    expected_file_sha256=exp_file_sha,
                    expected_model_sha256=exp_model_sha,
                    expected_backbone_fingerprint=exp_bp,
                    expected_round2_backbone_fingerprint=exp_r2_bp,
                    expected_dataset_revision=(
                        str(item["expected_dataset_revision"]) if item.get("expected_dataset_revision") else None
                    ),
                    has_pretrain_overlap_caveat=bool(item.get("has_pretrain_overlap_caveat", True)),
                    use_gen5_envelopes=bool(item.get("use_gen5_envelopes", False)),
                )
            )

    if selected_model_ids:
        wanted = [m.strip() for m in selected_model_ids if m.strip()]
        by_id = {s.model_id: s for s in specs}
        unknown = [m for m in wanted if m not in by_id]
        if unknown:
            raise ManifestVerificationError(
                f"Unknown model_id(s) requested: {unknown}. Available: {list(by_id.keys())}"
            )
        specs = [by_id[m] for m in wanted]

    return specs


def verify_and_load_model_manifest(
    specs: Sequence[CompareModelSpec],
) -> List[LoadedCompareModel]:
    """Verify every model binary, sidecar metadata, SHA-256 digests, fingerprint, and provenance.

    Fails loudly with ``ManifestVerificationError`` if any binary is missing or mismatched.
    """
    if not specs:
        raise ManifestVerificationError("Model manifest is empty — at least one frozen model is required.")

    errors: List[str] = []
    loaded: List[LoadedCompareModel] = []

    for spec in specs:
        if spec.preprocessing_path not in VALID_PREPROCESSING_PATHS:
            errors.append(
                f"[{spec.model_id}] invalid preprocessing_path={spec.preprocessing_path!r} "
                f"(must be one of {VALID_PREPROCESSING_PATHS})"
            )
            continue

        if not spec.npz_path.exists():
            errors.append(f"[{spec.model_id}] MISSING binary: {spec.npz_path}")
            continue

        meta_dict: Dict[str, Any] = {}
        if spec.meta_path is not None:
            if not spec.meta_path.exists():
                errors.append(f"[{spec.model_id}] MISSING sidecar metadata: {spec.meta_path}")
                continue
            try:
                meta_loaded = json.loads(spec.meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta_loaded, dict):
                    raise ValueError("sidecar metadata must be a JSON object")
                meta_dict = meta_loaded
            except Exception as exc:
                errors.append(f"[{spec.model_id}] CORRUPT sidecar metadata {spec.meta_path}: {exc}")
                continue

        # Strict sidecar provenance validation (candidate_id & dataset_revision)
        meta_cand_id = meta_dict.get("candidate_id")
        if meta_cand_id is not None and str(meta_cand_id).strip() != spec.model_id:
            errors.append(
                f"[{spec.model_id}] sidecar candidate_id MISMATCH: "
                f"meta={meta_cand_id!r}, expected={spec.model_id!r}"
            )
            continue

        meta_ds_rev = meta_dict.get("dataset_revision")
        if spec.expected_dataset_revision:
            if not meta_ds_rev or str(meta_ds_rev).strip() != spec.expected_dataset_revision:
                errors.append(
                    f"[{spec.model_id}] sidecar dataset_revision MISMATCH: "
                    f"meta={meta_ds_rev!r}, expected={spec.expected_dataset_revision!r}"
                )
                continue

        actual_file_sha = compute_file_sha256(spec.npz_path)
        if spec.expected_file_sha256 and actual_file_sha != spec.expected_file_sha256:
            errors.append(
                f"[{spec.model_id}] file_sha256 MISMATCH for {spec.npz_path}: "
                f"got {actual_file_sha}, expected {spec.expected_file_sha256}"
            )
            continue

        meta_file_sha = meta_dict.get("file_sha256")
        if meta_file_sha and str(meta_file_sha).strip() != actual_file_sha:
            errors.append(
                f"[{spec.model_id}] sidecar file_sha256 MISMATCH: "
                f"disk={actual_file_sha}, meta={meta_file_sha}"
            )
            continue

        try:
            model = TacNetV2.load(spec.npz_path, spec.meta_path)
        except Exception as exc:
            errors.append(f"[{spec.model_id}] failed to load TacNetV2 from {spec.npz_path}: {exc}")
            continue

        actual_model_sha = model.canonical_model_sha256()
        if spec.expected_model_sha256 and actual_model_sha != spec.expected_model_sha256:
            errors.append(
                f"[{spec.model_id}] model_sha256 MISMATCH: "
                f"computed={actual_model_sha}, expected={spec.expected_model_sha256}"
            )
            continue

        if model.model_sha256 and model.model_sha256 != actual_model_sha:
            errors.append(
                f"[{spec.model_id}] embedded .npz model_sha256 MISMATCH: "
                f"computed={actual_model_sha}, embedded={model.model_sha256}"
            )
            continue

        meta_model_sha = meta_dict.get("model_sha256")
        if meta_model_sha and str(meta_model_sha).strip() != actual_model_sha:
            errors.append(
                f"[{spec.model_id}] sidecar model_sha256 MISMATCH: "
                f"computed={actual_model_sha}, meta={meta_model_sha}"
            )
            continue

        actual_ws_a_fp = model.backbone_fingerprint()
        actual_r2_fp = model.round2_backbone_fingerprint()

        if spec.expected_backbone_fingerprint and actual_ws_a_fp != spec.expected_backbone_fingerprint:
            errors.append(
                f"[{spec.model_id}] backbone_fingerprint MISMATCH: "
                f"computed={actual_ws_a_fp}, expected={spec.expected_backbone_fingerprint}"
            )
            continue

        if spec.expected_round2_backbone_fingerprint and actual_r2_fp != spec.expected_round2_backbone_fingerprint:
            errors.append(
                f"[{spec.model_id}] round2_backbone_fingerprint MISMATCH: "
                f"computed={actual_r2_fp}, expected={spec.expected_round2_backbone_fingerprint}"
            )
            continue

        meta_bp = meta_dict.get("backbone_fingerprint")
        if meta_bp and str(meta_bp).strip() not in (actual_ws_a_fp, actual_r2_fp):
            errors.append(
                f"[{spec.model_id}] sidecar backbone_fingerprint MISMATCH: "
                f"meta={meta_bp}, ws_a={actual_ws_a_fp}, r2={actual_r2_fp}"
            )
            continue

        meta_split_sha = meta_dict.get("split_sha256")
        if meta_split_sha and spec.split_sha256 and str(meta_split_sha).strip() != spec.split_sha256:
            errors.append(
                f"[{spec.model_id}] split_sha256 MISMATCH: "
                f"meta={meta_split_sha}, expected={spec.split_sha256}"
            )
            continue

        if "shortcut_defences" in meta_dict:
            expected_def = spec.preprocessing_path == PREPROCESSING_WS_D_DEFENDED
            if bool(meta_dict["shortcut_defences"]) != expected_def:
                errors.append(
                    f"[{spec.model_id}] preprocessing mismatch: meta shortcut_defences="
                    f"{meta_dict['shortcut_defences']!r} vs preprocessing_path={spec.preprocessing_path!r}"
                )
                continue

        _freeze_model_weights(model)

        record = VerifiedModelRecord(
            model_id=spec.model_id,
            display_label=spec.display_label,
            npz_path=str(spec.npz_path),
            meta_path=(str(spec.meta_path) if spec.meta_path is not None else None),
            file_sha256=actual_file_sha,
            model_sha256=actual_model_sha,
            backbone_fingerprint=actual_ws_a_fp,
            round2_backbone_fingerprint=actual_r2_fp,
            preprocessing_path=spec.preprocessing_path,
            init_mode=str(meta_dict.get("init_mode", spec.init_mode)),
            split_sha256=str(meta_dict.get("split_sha256", spec.split_sha256)),
            epochs=int(meta_dict.get("epochs", spec.epochs)),
            source_commit=str(meta_dict.get("source_commit", spec.source_commit)),
            ood_threshold=float(model.ood_threshold[0]),
            temperature=float(model.temperature[0]),
            model_generation=int(model.model_generation),
            model_banner=model.model_banner,
            has_pretrain_overlap_caveat=spec.has_pretrain_overlap_caveat,
            use_gen5_envelopes=spec.use_gen5_envelopes,
            online_adaptation_enabled=False,
        )
        loaded.append(LoadedCompareModel(spec=spec, record=record, model=model))

    if errors:
        joined = "\n  - ".join(errors)
        raise ManifestVerificationError(
            f"Frozen model manifest verification FAILED ({len(errors)} error(s)):\n  - {joined}"
        )

    return loaded


def format_manifest_table_text(loaded_models: Sequence[LoadedCompareModel]) -> str:
    """Format a clean ASCII manifest table for terminal startup output."""
    header = (
        f"{'Model ID':<18} | {'Preproc':<22} | {'file_sha256':<14} | {'model_sha256':<14} | "
        f"{'backbone_fp':<14} | {'init_mode':<21} | {'Ep':>3} | {'OOD Thr':>7} | {'Commit':<10}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for lm in loaded_models:
        r = lm.record
        rows.append(
            f"{r.model_id:<18} | {r.preprocessing_path:<22} | {r.file_sha256[:12]:<14} | "
            f"{r.model_sha256[:12]:<14} | {r.backbone_fingerprint[:12]:<14} | "
            f"{r.init_mode[:21]:<21} | {r.epochs:>3d} | {r.ood_threshold:>7.3f} | {r.source_commit[:10]:<10}"
        )
    return "\n".join(rows)


def format_manifest_table_markdown(loaded_models: Sequence[LoadedCompareModel]) -> str:
    """Format verified 4-model manifest as clean Markdown for Rerun (never mislabels sidecar holdout_accuracy)."""
    lines = [
        "## Verified Frozen Model Manifest (Online Adaptation: DISABLED)",
        "*(Note: Candidate `independent_val` figures include **358/475** Gen 5 pre-cutoff overlap; sidecar `holdout_accuracy` is `independent_val` Sim-2F, NOT locked `untouched_final_holdout`.)*",
        "",
        "| Model ID | Preprocessing & Tare | Gate | `file_sha256` | `model_sha256` | `backbone_fp` | `init_mode` | `split_sha256` | Epochs | Commit | OOD Thr | Overlap / Caveat |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for lm in loaded_models:
        r = lm.record
        preproc_tare = (
            "gen5_raw (worker raw+tared metrics)"
            if r.preprocessing_path == PREPROCESSING_GEN5_RAW
            else "ws_d_shortcut_defended (median resting tare)"
        )
        gate = "Gen5 per-class envelopes" if r.use_gen5_envelopes else "Global OOD + conf/margin"
        caveat = (
            "358/475 Gen5 overlap + n=0 real 2F (NOT locked holdout)"
            if r.has_pretrain_overlap_caveat
            else "Gen 5 prod baseline"
        )
        lines.append(
            f"| `{r.model_id}` | `{preproc_tare}` | {gate} | `{r.file_sha256[:12]}` | "
            f"`{r.model_sha256[:12]}` | `{r.backbone_fingerprint[:12]}` | `{r.init_mode}` | "
            f"`{r.split_sha256[:12]}` | `{r.epochs}` | `{r.source_commit}` | "
            f"`{r.ood_threshold:.4f}` | {caveat} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Strict Hardware Contention Guard & Atomic Lock Acquisition (Never Kills!)
# ---------------------------------------------------------------------------


def _pid_confirmed_dead(pid: int) -> bool:
    """Return True ONLY if ``pid`` is strictly confirmed dead without signaling/interrupting it.

    * On POSIX: ``os.kill(pid, 0)`` probes liveness; ``ProcessLookupError`` confirms dead.
    * On Windows (``win32``): **NEVER** call ``os.kill(pid, 0)``, because signal ``0`` is
      ``CTRL_C_EVENT`` and injects ``KeyboardInterrupt`` into the console process group!
      Instead query ``kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)``
      and ``GetExitCodeProcess`` safely.
    """
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        ERROR_INVALID_PARAMETER = 87
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            open_proc.restype = ctypes.c_void_p
            get_exit = kernel32.GetExitCodeProcess
            get_exit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            get_exit.restype = ctypes.c_int
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int

            handle = open_proc(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
            if not handle:
                err = ctypes.get_last_error()
                if err == ERROR_ACCESS_DENIED:
                    return False  # Exists (owned by another user/elevation)
                if err == ERROR_INVALID_PARAMETER:
                    return True  # Confirmed non-existent PID
                return False  # Fail closed on unknown error
            try:
                exit_code = ctypes.c_ulong(0)
                if not get_exit(handle, ctypes.byref(exit_code)):
                    return False
                return int(exit_code.value) != STILL_ACTIVE
            finally:
                close_handle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        # Process exists (owned by another user)
        return False
    except OSError:
        return False


def _parse_lock_pid_strict(text: str) -> Optional[int]:
    """Strictly parse an EXPLICIT PID field from an ``owner.lock`` file.

    Accepts ONLY:
      1. JSON object with an explicit positive integer ``"pid"`` key, OR
      2. A file whose stripped contents are a single positive integer, OR
      3. An explicit ``pid=<int>`` or ``pid: <int>`` key-value line.

    NEVER extracts arbitrary numbers from timestamps, ISO dates, or free text.
    """
    stripped = text.strip()
    if not stripped:
        return None
    if re.fullmatch(r"\d+", stripped):
        val = int(stripped)
        return val if val > 0 else None
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            raw_pid = data.get("pid")
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
                return int(raw_pid)
            return None
    except Exception:
        pass
    m = re.search(r"(?im)^\s*pid\s*[:=]\s*(\d+)\s*$", stripped)
    if m:
        val = int(m.group(1))
        return val if val > 0 else None
    return None


def _lock_rerun_hint(owner_tag: str) -> str:
    tag = str(owner_tag or HW_LOCK_OWNER_TAG).strip()
    if tag == HW_LOCK_OWNER_TAG:
        return "`paxini-grip compare-models`"
    if tag == "paxini-grip-collect-native-2f":
        return "`python -m paxini_grip.cli collect-native-2f`"
    return f"`{tag}`"


def check_hardware_contention(
    ports: Optional[Sequence[str]] = None,
    *,
    lock_path: Path = DEFAULT_HW_OWNER_LOCK_PATH,
    lsof_runner: Optional[Callable[[str], Tuple[int, str]]] = None,
    owner_tag: str = HW_LOCK_OWNER_TAG,
) -> List[str]:
    """Check hardware owner lock and serial port contention BEFORE opening any port.

    Refuses unless ``owner.lock`` is absent OR contains an EXPLICIT PID that is
    confirmed dead via ``ProcessLookupError``. Never kills any process.
    """
    my_pid = os.getpid()
    cmd_hint = _lock_rerun_hint(owner_tag)

    # 1. Strict owner lock check
    if lock_path.exists():
        try:
            lock_text = lock_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as exc:
            raise HardwareContentionError(
                f"Hardware lock {lock_path} exists and cannot be read ({exc}). "
                f"Stop your running Paxini demo first before running {cmd_hint}."
            ) from exc
        holder_pid = _parse_lock_pid_strict(lock_text)
        if holder_pid is None or not _pid_confirmed_dead(holder_pid):
            detail = f" (contents: {lock_text})" if lock_text else " (empty/unparseable lock)"
            raise HardwareContentionError(
                f"Paxini hardware lock is currently held at {lock_path}{detail}.\n"
                f"Please stop your running Paxini demo first, then re-run {cmd_hint}.\n"
                "(Refusing to touch hardware or kill any process.)"
            )

    # 2. Resolve ports & check read-only lsof contention
    resolved_ports = list(ports) if ports else list(detect_paxini_ports())
    if not resolved_ports:
        raise HardwareContentionError(
            "No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).\n"
            "Plug in 1 board (2 fingertips) or 2 boards (4 fingertips), or use `--replay <path>`."
        )

    def _default_lsof(port_path: str) -> Tuple[int, str]:
        lsof_bin = shutil.which("lsof")
        if not lsof_bin:
            return 1, ""
        proc = subprocess.run(
            [lsof_bin, "-F", "pcn", "--", port_path],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return proc.returncode, proc.stdout

    runner = lsof_runner if lsof_runner is not None else _default_lsof
    for port in resolved_ports:
        try:
            rc, out = runner(port)
        except Exception:
            continue
        if rc == 0 and out.strip():
            holders: List[str] = []
            cur_pid: Optional[int] = None
            cur_cmd = ""
            for line in out.splitlines():
                if line.startswith("p"):
                    try:
                        cur_pid = int(line[1:])
                    except ValueError:
                        cur_pid = None
                elif line.startswith("c"):
                    cur_cmd = line[1:]
                    if cur_pid is not None and cur_pid != my_pid:
                        holders.append(f"{cur_cmd} (PID {cur_pid})")
            if not holders:
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines and str(my_pid) not in out:
                    holders.append(lines[-1])
            if holders:
                raise HardwareContentionError(
                    f"Serial port {port} is currently in use by: {', '.join(holders)}.\n"
                    f"Please stop your running Paxini demo first, then re-run {cmd_hint}.\n"
                    "(Refusing to touch hardware or kill any process.)"
                )

    return resolved_ports


class HardwareOwnerLock:
    """Atomic ``O_CREAT | O_EXCL`` owner lock manager for live hardware runs.

    Acquires ``lock_path`` only after confirming no live holder exists, writes JSON
    ``{"pid": ..., "owner": "paxini-grip-compare-models", "started_at": ...}``,
    and releases ONLY its own PID lock in ``release()`` / ``__exit__()``.
    """

    def __init__(
        self,
        lock_path: Path = DEFAULT_HW_OWNER_LOCK_PATH,
        *,
        ports: Sequence[str] = (),
        owner_tag: str = HW_LOCK_OWNER_TAG,
    ):
        self.lock_path = Path(lock_path)
        self.ports = list(ports)
        self.owner_tag = str(owner_tag or HW_LOCK_OWNER_TAG)
        self.pid = os.getpid()
        self._acquired = False

    def acquire(self) -> "HardwareOwnerLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # If a confirmed-dead stale lock exists, remove ONLY that confirmed-dead lock before O_EXCL
        if self.lock_path.exists():
            try:
                lock_text = self.lock_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError as exc:
                raise HardwareContentionError(
                    f"Cannot inspect existing hardware lock {self.lock_path}: {exc}"
                ) from exc
            holder_pid = _parse_lock_pid_strict(lock_text)
            if holder_pid is None or not _pid_confirmed_dead(holder_pid):
                raise HardwareContentionError(
                    f"Paxini hardware lock is currently held at {self.lock_path} (contents: {lock_text}).\n"
                    "Please stop your running Paxini demo first, then re-run."
                )
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass

        payload = json.dumps(
            {
                "pid": self.pid,
                "owner": self.owner_tag,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "ports": self.ports,
            },
            indent=2,
        )
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            raise HardwareContentionError(
                f"Hardware lock {self.lock_path} was acquired concurrently by another process.\n"
                "Please stop your running Paxini demo first, then re-run."
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                self.lock_path.unlink()
            except OSError:
                pass
            raise
        self._acquired = True
        return self

    def release(self) -> None:
        if not self._acquired:
            return
        self._acquired = False
        try:
            if not self.lock_path.exists():
                return
            raw = self.lock_path.read_text(encoding="utf-8", errors="replace").strip()
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("pid") == self.pid and data.get("owner") == self.owner_tag:
                self.lock_path.unlink()
        except Exception:
            # Never remove a lock file we cannot confirm belongs to us
            pass

    def __enter__(self) -> "HardwareOwnerLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Single-Capture Raw Pinch Container & Round-2-Parity Per-Model Evaluation
# ---------------------------------------------------------------------------


@dataclass
class RawCapturedPinch:
    """Immutable single-capture 91 Hz tactile pinch passed identically to all 4 models.

    Always retains the FULL raw pre-sliced arrays (``timestamps_s``, ``tactile_taxels``,
    ``resultant_wrench``, ``contact_metrics``, ``finger_names``) plus optional view
    selection (``view_finger_indices``, ``view_finger_names``) so ``ws_d_shortcut_defended``
    can run ``apply_shortcut_defences`` on the FULL episode BEFORE view slicing (matching
    Round 2 ``_view_def`` bit-for-bit).
    """

    timestamps_s: np.ndarray
    tactile_taxels: np.ndarray
    resultant_wrench: np.ndarray
    contact_metrics: Optional[np.ndarray]
    finger_names: Tuple[str, ...]
    pinch_mode: str
    view_finger_indices: Optional[Tuple[int, ...]] = None
    view_finger_names: Optional[Tuple[str, ...]] = None
    tare_metadata: Dict[str, Any] = field(default_factory=dict)
    sensor_health: Dict[str, Any] = field(default_factory=dict)
    source_metadata: Dict[str, Any] = field(default_factory=dict)
    ground_truth_label: Optional[str] = None

    def __post_init__(self) -> None:
        # Preserve original numeric precision (no lossy float64->float32 cast!)
        self.timestamps_s = np.array(self.timestamps_s, dtype=np.float64, copy=True)
        self.tactile_taxels = np.array(self.tactile_taxels, copy=True)
        self.resultant_wrench = np.array(self.resultant_wrench, copy=True)
        if self.contact_metrics is not None:
            self.contact_metrics = np.array(self.contact_metrics, copy=True)
            self.contact_metrics.setflags(write=False)
        self.timestamps_s.setflags(write=False)
        self.tactile_taxels.setflags(write=False)
        self.resultant_wrench.setflags(write=False)
        self.finger_names = tuple(str(n) for n in self.finger_names)
        if self.view_finger_indices is not None:
            self.view_finger_indices = tuple(int(i) for i in self.view_finger_indices)
            if self.view_finger_names is None:
                self.view_finger_names = tuple(self.finger_names[i] for i in self.view_finger_indices)
            else:
                self.view_finger_names = tuple(str(n) for n in self.view_finger_names)
        elif self.view_finger_names is not None:
            self.view_finger_names = tuple(str(n) for n in self.view_finger_names)

    @property
    def active_finger_names(self) -> Tuple[str, ...]:
        return self.view_finger_names if self.view_finger_names is not None else self.finger_names

    def raw_tactile_sha256(self) -> str:
        """Hash of the FULL pre-sliced raw tactile arrays."""
        return compute_raw_tactile_sha256(self.tactile_taxels, self.resultant_wrench)

    def immutable_copies(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        ts = np.array(self.timestamps_s, copy=True)
        tax = np.array(self.tactile_taxels, copy=True)
        wr = np.array(self.resultant_wrench, copy=True)
        met = np.array(self.contact_metrics, copy=True) if self.contact_metrics is not None else None
        ts.setflags(write=False)
        tax.setflags(write=False)
        wr.setflags(write=False)
        if met is not None:
            met.setflags(write=False)
        return ts, tax, wr, met


@dataclass(frozen=True)
class ModelPinchEvaluation:
    """Single-model output on one captured pinch (with strict honest abstention fields)."""

    model_id: str
    display_label: str
    preprocessing_path: str
    has_pretrain_overlap_caveat: bool
    use_gen5_envelopes: bool
    decision: str  # "BREAD" | "NOT_BREAD" | "UNCERTAIN"
    is_abstained: bool
    is_ood: bool
    ood_distance: float
    ood_threshold: float
    effective_ood_threshold: float
    triggered_ood_threshold: float
    triggered_ood_gate: str  # "none" | "global_ood" | "class_envelope" | "uncertainty"
    public_abstention_reasons: Tuple[str, ...]
    # User-visible fields (NEVER leak bread class or % when abstained!)
    visible_prediction_label: str
    visible_predicted_class: Optional[str]
    visible_confidence_pct: Optional[float]
    visible_runner_up_label: Optional[str]
    visible_runner_up_pct: Optional[float]
    visible_gap_pp: Optional[float]
    qa_status: str
    # Latency measurements
    total_latency_ms: float
    forward_latency_ms: float
    # Audit / offline-parity numeric fields (never displayed when abstained)
    raw_logits: Tuple[float, ...]
    raw_probabilities: Dict[str, float]
    raw_argmax_class: str
    raw_argmax_confidence: float
    raw_runner_up_class: str
    raw_runner_up_confidence: float
    physics_summary: Dict[str, float]

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_label": self.display_label,
            "preprocessing_path": self.preprocessing_path,
            "has_pretrain_overlap_caveat": self.has_pretrain_overlap_caveat,
            "use_gen5_envelopes": self.use_gen5_envelopes,
            "decision": self.decision,
            "is_abstained": self.is_abstained,
            "is_ood": self.is_ood,
            "ood_distance": float(self.ood_distance),
            "ood_threshold": float(self.ood_threshold),
            "effective_ood_threshold": float(self.effective_ood_threshold),
            "triggered_ood_threshold": float(self.triggered_ood_threshold),
            "triggered_ood_gate": self.triggered_ood_gate,
            "public_abstention_reasons": list(self.public_abstention_reasons),
            "visible_prediction_label": self.visible_prediction_label,
            "visible_predicted_class": self.visible_predicted_class,
            "visible_confidence_pct": self.visible_confidence_pct,
            "visible_runner_up_label": self.visible_runner_up_label,
            "visible_runner_up_pct": self.visible_runner_up_pct,
            "visible_gap_pp": self.visible_gap_pp,
            "qa_status": self.qa_status,
            "total_latency_ms": round(float(self.total_latency_ms), 4),
            "forward_latency_ms": round(float(self.forward_latency_ms), 4),
            "raw_logits": [float(x) for x in self.raw_logits],
            "raw_probabilities": {k: float(v) for k, v in self.raw_probabilities.items()},
            "raw_argmax_class": self.raw_argmax_class,
            "raw_argmax_confidence": float(self.raw_argmax_confidence),
            "raw_runner_up_class": self.raw_runner_up_class,
            "raw_runner_up_confidence": float(self.raw_runner_up_confidence),
            "physics_summary": {k: float(v) for k, v in self.physics_summary.items() if isinstance(v, (int, float))},
        }


def _preprocess_for_model(
    preprocessing_path: str,
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    met: Optional[np.ndarray],
    finger_names: Sequence[str],
    *,
    view_finger_indices: Optional[Sequence[int]] = None,
    view_finger_names: Optional[Sequence[str]] = None,
) -> EpisodeTensors:
    """Apply ONLY the model's declared preprocessing path matching Round 2 bit-for-bit.

    * ``gen5_raw`` (``_view_raw``): slice ``tax``, ``wr``, and ``met`` directly to the
      selected view indices before ``extract_episode_tensors``.
    * ``ws_d_shortcut_defended`` (``_view_def``): run ``apply_shortcut_defences`` on
      the FULL episode arrays FIRST, then slice ``tax_c[:, idxs]`` and ``wr_c[:, idxs]``
      with ``met=None`` before ``extract_episode_tensors``.
    """
    idx_l = list(view_finger_indices) if view_finger_indices is not None else None
    out_names = (
        list(view_finger_names)
        if view_finger_names is not None
        else ([str(finger_names[i]) for i in idx_l] if idx_l is not None else list(finger_names))
    )

    if preprocessing_path == PREPROCESSING_GEN5_RAW:
        if idx_l is not None:
            tax_v = tax[:, idx_l]
            wr_v = wr[:, idx_l]
            met_v = met[:, idx_l] if (met is not None and met.ndim == 3) else None
        else:
            tax_v, wr_v, met_v = tax, wr, met
        return extract_episode_tensors(ts, tax_v, wr_v, met_v, finger_names=out_names)

    if preprocessing_path == PREPROCESSING_WS_D_DEFENDED:
        # Run shortcut defences on FULL episode arrays FIRST (matches Round 2 `_view_def`!)
        ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
        if idx_l is not None:
            tax_c = tax_c[:, idx_l]
            wr_c = wr_c[:, idx_l]
        # met=None forces contact metrics recomputation from baseline-subtracted active-contact arrays
        return extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=out_names)

    raise ValueError(f"Unsupported preprocessing_path: {preprocessing_path!r}")


def evaluate_single_model_on_pinch(
    pinch: RawCapturedPinch,
    loaded: LoadedCompareModel,
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> ModelPinchEvaluation:
    """Evaluate one frozen model on an immutable deep copy of ``pinch``."""
    ts, tax, wr, met = pinch.immutable_copies()
    model = loaded.model
    rec = loaded.record

    t_total_start = time.perf_counter()
    ep = _preprocess_for_model(
        rec.preprocessing_path,
        ts,
        tax,
        wr,
        met,
        pinch.finger_names,
        view_finger_indices=pinch.view_finger_indices,
        view_finger_names=pinch.view_finger_names,
    )

    t_fwd_start = time.perf_counter()
    logits, probs, z, ood_dist, is_ood = model.forward_episode(ep)
    t_fwd_end = time.perf_counter()
    total_ms = (t_fwd_end - t_total_start) * 1000.0
    fwd_ms = (t_fwd_end - t_fwd_start) * 1000.0

    best_idx = int(np.argmax(probs))
    best_cls = model.class_names[best_idx]
    best_conf = float(probs[best_idx])
    display = model.display_names.get(best_cls, _default_display_name(best_cls))
    qa = "UNKNOWN" if is_ood else model.qa_status_map.get(best_cls, "PASS")
    tmpl = model.spoken_templates.get(best_cls, _default_spoken_template(best_cls))
    spoken = format_spoken_reveal(
        tmpl,
        display_name=display,
        confidence=best_conf,
        summary=ep.summary,
        is_ood=is_ood,
    )
    prob_map = {c: float(probs[i]) for i, c in enumerate(model.class_names)}
    summary = dict(ep.summary)
    pred_ood_dist = model.mahalanobis_distance(
        z,
        centroids=model.class_centroids[best_idx : best_idx + 1],
    )
    summary["predicted_class_ood_distance"] = round(float(pred_ood_dist), 4)
    marg_fr = model.marginal_freshness_probs(prob_map)
    if marg_fr:
        summary["fresh_prob_pct"] = round(float(marg_fr.get("verified_fresh", 0.0)) * 100.0, 1)
        summary["stale_prob_pct"] = round(float(marg_fr.get("verified_stale", 0.0)) * 100.0, 1)

    pred = BlindPrediction(
        predicted_class=best_cls,
        display_name=display,
        confidence=best_conf,
        probabilities=prob_map,
        is_ood=bool(is_ood),
        ood_distance=float(ood_dist),
        ood_threshold=float(model.ood_threshold[0]),
        qa_status=qa,
        spoken_text=spoken,
        embedding=z,
        summary=summary,
        source="tacnet_v2_spatial",
    )

    peak_area_mm2: Optional[float] = None
    if met is not None and met.ndim == 3 and met.shape[2] >= 1 and met.size > 0:
        met_view = met[:, list(pinch.view_finger_indices)] if pinch.view_finger_indices is not None else met
        if met_view.size > 0:
            peak_area_mm2 = float(np.max(met_view[:, :, 0]))

    abst = evaluate_bread_abstention(
        pred,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
        peak_area_mm2=peak_area_mm2,
        envelopes=(DEFAULT_GEN5_BREAD_ENVELOPES if rec.use_gen5_envelopes else None),
    )

    ranked = sorted(prob_map.items(), key=lambda kv: float(kv[1]), reverse=True)
    runner_up_cls = str(ranked[1][0]) if len(ranked) >= 2 else ""
    runner_up_conf = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    runner_up_display = (
        model.display_names.get(runner_up_cls, _default_display_name(runner_up_cls)) if runner_up_cls else ""
    )
    public_reasons = format_public_abstention_reasons(abst.reasons)

    # Identify which gate triggered (for audit + non-leaking UI explanation)
    if pred.is_ood:
        triggered_gate = "global_ood"
        triggered_thr = float(pred.ood_threshold)
    elif abst.is_not_bread:
        triggered_gate = "class_envelope"
        triggered_thr = float(abst.effective_ood_threshold)
    elif abst.is_uncertain:
        triggered_gate = "uncertainty"
        triggered_thr = float(pred.ood_threshold)
    else:
        triggered_gate = "none"
        triggered_thr = float(abst.effective_ood_threshold)

    # HONEST ABSTENTION: NEVER display a bread class or percentage when OOD or UNCERTAIN!
    if abst.is_not_bread or pred.is_ood:
        decision = NOT_BREAD_LABEL
        is_abstained = True
        visible_label = "ABSTAIN / NOT BREAD"
        visible_cls = None
        visible_conf_pct = None
        visible_ru_label = None
        visible_ru_pct = None
        visible_gap = None
        out_qa = NOT_BREAD_LABEL
    elif abst.is_uncertain:
        decision = UNCERTAIN_LABEL
        is_abstained = True
        visible_label = "UNCERTAIN"
        visible_cls = None
        visible_conf_pct = None
        visible_ru_label = None
        visible_ru_pct = None
        visible_gap = None
        out_qa = UNCERTAIN_LABEL
    else:
        decision = "BREAD"
        is_abstained = False
        visible_label = display
        visible_cls = best_cls
        visible_conf_pct = round(best_conf * 100.0, 2)
        visible_ru_label = runner_up_display
        visible_ru_pct = round(runner_up_conf * 100.0, 2)
        visible_gap = round(float(abst.gap_pp), 2)
        out_qa = pred.qa_status

    return ModelPinchEvaluation(
        model_id=rec.model_id,
        display_label=rec.display_label,
        preprocessing_path=rec.preprocessing_path,
        has_pretrain_overlap_caveat=rec.has_pretrain_overlap_caveat,
        use_gen5_envelopes=rec.use_gen5_envelopes,
        decision=decision,
        is_abstained=is_abstained,
        is_ood=bool(pred.is_ood),
        ood_distance=float(pred.ood_distance),
        ood_threshold=float(pred.ood_threshold),
        effective_ood_threshold=float(abst.effective_ood_threshold),
        triggered_ood_threshold=triggered_thr,
        triggered_ood_gate=triggered_gate,
        public_abstention_reasons=public_reasons,
        visible_prediction_label=visible_label,
        visible_predicted_class=visible_cls,
        visible_confidence_pct=visible_conf_pct,
        visible_runner_up_label=visible_ru_label,
        visible_runner_up_pct=visible_ru_pct,
        visible_gap_pp=visible_gap,
        qa_status=out_qa,
        total_latency_ms=float(total_ms),
        forward_latency_ms=float(fwd_ms),
        raw_logits=tuple(float(v) for v in logits.tolist()),
        raw_probabilities=prob_map,
        raw_argmax_class=best_cls,
        raw_argmax_confidence=best_conf,
        raw_runner_up_class=runner_up_cls,
        raw_runner_up_confidence=runner_up_conf,
        physics_summary={k: float(v) for k, v in summary.items() if isinstance(v, (int, float))},
    )


def evaluate_pinch_across_models(
    pinch: RawCapturedPinch,
    loaded_models: Sequence[LoadedCompareModel],
    *,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> Dict[str, ModelPinchEvaluation]:
    """Run all frozen models on independent immutable copies of the exact same raw pinch."""
    out: Dict[str, ModelPinchEvaluation] = {}
    for loaded in loaded_models:
        out[loaded.record.model_id] = evaluate_single_model_on_pinch(
            pinch,
            loaded,
            min_confidence=min_confidence,
            min_margin_pp=min_margin_pp,
        )
    return out


# ---------------------------------------------------------------------------
# Rolling Accuracy & Live Confusion Matrix Tracker
# ---------------------------------------------------------------------------


class FourModelSessionMetrics:
    """Tracks per-model rolling accuracy, abstention rates, latencies, and confusion matrices."""

    GT_LABELS: Tuple[str, ...] = tuple(DEFAULT_BAKERY_JOINT_CLASSES) + (NOT_BREAD_LABEL,)
    PRED_LABELS: Tuple[str, ...] = tuple(DEFAULT_BAKERY_JOINT_CLASSES) + (NOT_BREAD_LABEL, UNCERTAIN_LABEL)

    def __init__(self, model_ids: Sequence[str]):
        self.model_ids: Tuple[str, ...] = tuple(model_ids)
        self.total_pinches: int = 0
        self.labeled_pinches: int = 0
        self.bread_labeled_pinches: int = 0
        self.negative_labeled_pinches: int = 0
        self._correct_total: Dict[str, int] = {m: 0 for m in self.model_ids}
        self._correct_bread: Dict[str, int] = {m: 0 for m in self.model_ids}
        self._correct_neg: Dict[str, int] = {m: 0 for m in self.model_ids}
        self._abstained_total: Dict[str, int] = {m: 0 for m in self.model_ids}
        self._latencies_ms: Dict[str, List[float]] = {m: [] for m in self.model_ids}
        self._confusion: Dict[str, Dict[str, Dict[str, int]]] = {
            m: {gt: {pr: 0 for pr in self.PRED_LABELS} for gt in self.GT_LABELS}
            for m in self.model_ids
        }

    def record_pinch(
        self,
        evaluations: Mapping[str, ModelPinchEvaluation],
        ground_truth: Optional[str],
    ) -> None:
        self.total_pinches += 1
        for m in self.model_ids:
            ev = evaluations[m]
            self._latencies_ms[m].append(float(ev.total_latency_ms))
            if ev.is_abstained:
                self._abstained_total[m] += 1

        if ground_truth is None:
            return

        gt_norm = str(ground_truth).strip()
        if gt_norm not in self.GT_LABELS:
            return

        self.labeled_pinches += 1
        is_neg = gt_norm == NOT_BREAD_LABEL
        if is_neg:
            self.negative_labeled_pinches += 1
        else:
            self.bread_labeled_pinches += 1

        for m in self.model_ids:
            ev = evaluations[m]
            if ev.decision == NOT_BREAD_LABEL:
                pred_bucket = NOT_BREAD_LABEL
            elif ev.decision == UNCERTAIN_LABEL or ev.visible_predicted_class is None:
                pred_bucket = UNCERTAIN_LABEL
            else:
                pred_bucket = ev.visible_predicted_class

            if pred_bucket not in self._confusion[m][gt_norm]:
                pred_bucket = UNCERTAIN_LABEL
            self._confusion[m][gt_norm][pred_bucket] += 1

            if is_neg:
                if pred_bucket == NOT_BREAD_LABEL:
                    self._correct_total[m] += 1
                    self._correct_neg[m] += 1
            else:
                if pred_bucket == gt_norm:
                    self._correct_total[m] += 1
                    self._correct_bread[m] += 1

    def rolling_accuracy(self, model_id: str) -> Optional[float]:
        if self.labeled_pinches <= 0:
            return None
        return float(self._correct_total[model_id]) / float(self.labeled_pinches)

    def summary_dict(self) -> Dict[str, Any]:
        per_model: Dict[str, Any] = {}
        for m in self.model_ids:
            lats = self._latencies_ms[m]
            per_model[m] = {
                "labeled_n": self.labeled_pinches,
                "correct_total": self._correct_total[m],
                "rolling_accuracy": (
                    round(self._correct_total[m] / self.labeled_pinches, 4) if self.labeled_pinches > 0 else None
                ),
                "bread_accuracy": (
                    round(self._correct_bread[m] / self.bread_labeled_pinches, 4)
                    if self.bread_labeled_pinches > 0
                    else None
                ),
                "negative_reject_rate": (
                    round(self._correct_neg[m] / self.negative_labeled_pinches, 4)
                    if self.negative_labeled_pinches > 0
                    else None
                ),
                "abstention_rate": (
                    round(self._abstained_total[m] / self.total_pinches, 4) if self.total_pinches > 0 else 0.0
                ),
                "mean_latency_ms": round(float(np.mean(lats)), 3) if lats else 0.0,
                "confusion_matrix": {gt: dict(row) for gt, row in self._confusion[m].items()},
            }
        return {
            "total_pinches": self.total_pinches,
            "labeled_pinches": self.labeled_pinches,
            "bread_labeled_pinches": self.bread_labeled_pinches,
            "negative_labeled_pinches": self.negative_labeled_pinches,
            "per_model": per_model,
        }

    def format_summary_markdown(self) -> str:
        lines = [
            "## Live Rolling Accuracy & Latency Summary",
            f"**Total Pinches:** `{self.total_pinches}` · **Labeled:** `{self.labeled_pinches}` "
            f"(Bread: `{self.bread_labeled_pinches}`, Negative: `{self.negative_labeled_pinches}`)",
            "",
            "| Model ID | Rolling Acc | Bread Acc | Neg Reject | Abstain Rate | Mean Latency |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        summary = self.summary_dict()["per_model"]
        for m in self.model_ids:
            row = summary[m]
            r_acc = f"`{row['rolling_accuracy'] * 100:.1f}%`" if row["rolling_accuracy"] is not None else "`—`"
            b_acc = f"`{row['bread_accuracy'] * 100:.1f}%`" if row["bread_accuracy"] is not None else "`—`"
            n_rej = f"`{row['negative_reject_rate'] * 100:.1f}%`" if row["negative_reject_rate"] is not None else "`—`"
            ab_r = f"`{row['abstention_rate'] * 100:.1f}%`"
            lat = f"`{row['mean_latency_ms']:.2f} ms`"
            lines.append(f"| `{m}` | {r_acc} | {b_acc} | {n_rej} | {ab_r} | {lat} |")
        return "\n".join(lines)

    def format_confusion_matrix_markdown(self, model_id: str) -> str:
        cm = self._confusion[model_id]
        acc = self.rolling_accuracy(model_id)
        acc_str = (
            f"{acc * 100:.1f}% ({self._correct_total[model_id]}/{self.labeled_pinches})" if acc is not None else "—"
        )
        col_headers = [BREAD_CLASS_SHORT_LABELS.get(c, c) for c in self.PRED_LABELS]
        lines = [
            f"### Confusion Matrix — `{model_id}`",
            f"**Rolling Accuracy:** `{acc_str}` (rows = Ground Truth, cols = Model Decision)",
            "",
            "| GT \\ Pred | " + " | ".join(col_headers) + " | Total |",
            "| :--- | " + " | ".join([":---:"] * len(col_headers)) + " | :---: |",
        ]
        for gt in self.GT_LABELS:
            row = cm[gt]
            row_sum = sum(row.values())
            cells = [f"**{row[pr]}**" if pr == gt and row[pr] > 0 else str(row[pr]) for pr in self.PRED_LABELS]
            lines.append(f"| `{BREAD_CLASS_SHORT_LABELS.get(gt, gt)}` | " + " | ".join(cells) + f" | `{row_sum}` |")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Non-Destructive Evaluation-Only Storage (Never Overwrites Existing Sessions)
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class EvaluationSessionStore:
    """Writes raw 91 Hz evaluation episodes strictly under a brand-new ``<eval_dir>/<session_id>/``."""

    def __init__(
        self,
        eval_dir: Path,
        session_id: str,
        *,
        mode: str,
        loaded_models: Sequence[LoadedCompareModel],
        extra_session_meta: Optional[Mapping[str, Any]] = None,
    ):
        self.session_dir = Path(eval_dir) / session_id
        if self.session_dir.exists() and any(self.session_dir.iterdir()):
            raise SessionExistsError(
                f"Evaluation session directory already exists and is non-empty: {self.session_dir}\n"
                "Refusing to overwrite existing recordings or truncate session_manifest.json. "
                "Choose a fresh --session-id (or omit --session-id for a unique timestamped folder)."
            )
        self.episodes_dir = self.session_dir / "episodes"
        self.manifest_path = self.session_dir / "session_manifest.json"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.mode = mode
        self._episode_counter = 0
        self._episodes_index: List[Dict[str, Any]] = []
        self._created_utc = datetime.now(timezone.utc).isoformat()
        self._model_manifest = [lm.record.to_dict() for lm in loaded_models]
        self._extra_session_meta = dict(extra_session_meta or {})
        self._write_manifest(metrics_summary=None)

    def _write_manifest(self, metrics_summary: Optional[Dict[str, Any]]) -> None:
        payload: Dict[str, Any] = {
            "schema": "paxini_four_model_compare_session_v1",
            "session_id": self.session_id,
            "created_utc": self._created_utc,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": self.mode,
            "dataset_role": DATASET_ROLE_EVALUATION_ONLY,
            "exclude_from_training": True,
            "purpose": EVAL_PURPOSE,
            "online_adaptation_enabled": False,
            "caveat_notice": (
                "EVALUATION ONLY — NOT PROMOTED. Fine-tuned candidates (B', C', E') have "
                "Gen 5 pretraining overlap contamination and n=0 real 2F training data. "
                "Gen5_Prod uses per-class bread envelopes; B'/C'/E' use global OOD + confidence/margin."
            ),
            "models": self._model_manifest,
            "episode_count": len(self._episodes_index),
            "episodes": self._episodes_index,
            "metrics_summary": metrics_summary or {},
        }
        if self._extra_session_meta:
            payload["session_meta"] = self._extra_session_meta
        _atomic_write_json(self.manifest_path, payload)

    def save_episode(
        self,
        pinch: RawCapturedPinch,
        evaluations: Mapping[str, ModelPinchEvaluation],
        *,
        ground_truth_label: Optional[str],
        pinch_mode: str,
        metrics_summary: Dict[str, Any],
    ) -> Tuple[str, Path, Path]:
        self._episode_counter += 1
        ep_id = f"ep_{self._episode_counter:04d}"
        npz_path = self.episodes_dir / f"{ep_id}.npz"
        meta_path = self.episodes_dir / f"{ep_id}_meta.json"

        raw_sha = pinch.raw_tactile_sha256()
        utc_now = datetime.now(timezone.utc).isoformat()
        gt_kind = (
            "skipped"
            if ground_truth_label is None
            else ("negative_not_bread" if ground_truth_label == NOT_BREAD_LABEL else "bread_6class")
        )

        # Atomic NPZ write storing FULL raw arrays + explicit view metadata & evaluation_only provenance
        npz_payload: Dict[str, Any] = {
            "timestamps_s": np.asarray(pinch.timestamps_s, dtype=np.float64),
            "tactile_taxels": np.asarray(pinch.tactile_taxels),
            "resultant_wrench": np.asarray(pinch.resultant_wrench),
            "finger_names": np.asarray(list(pinch.finger_names)),
            "dataset_role": np.array(DATASET_ROLE_EVALUATION_ONLY),
            "exclude_from_training": np.array(True),
            "purpose": np.array(EVAL_PURPOSE),
            "pinch_mode": np.array(str(pinch_mode)),
            "ground_truth_label": np.array("" if ground_truth_label is None else str(ground_truth_label)),
            "raw_tactile_sha256": np.array(raw_sha),
        }
        if pinch.contact_metrics is not None:
            npz_payload["contact_metrics"] = np.asarray(pinch.contact_metrics)
        if pinch.view_finger_indices is not None:
            npz_payload["view_finger_indices"] = np.asarray(list(pinch.view_finger_indices), dtype=np.int64)
            npz_payload["view_finger_names"] = np.asarray(list(pinch.active_finger_names))

        tmp_npz = npz_path.with_name(f".{npz_path.stem}.tmp.{os.getpid()}.npz")
        with tmp_npz.open("wb") as fh:
            np.savez_compressed(fh, **npz_payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, npz_path)

        model_outputs = {mid: ev.to_audit_dict() for mid, ev in evaluations.items()}
        ep_meta: Dict[str, Any] = {
            "schema": "paxini_four_model_eval_episode_v1",
            "episode_id": ep_id,
            "session_id": self.session_id,
            "utc_timestamp": utc_now,
            "dataset_role": DATASET_ROLE_EVALUATION_ONLY,
            "exclude_from_training": True,
            "purpose": EVAL_PURPOSE,
            "pinch_mode": str(pinch_mode),
            "ground_truth_label": ground_truth_label,
            "ground_truth_kind": gt_kind,
            "raw_tactile_sha256": raw_sha,
            "n_frames": int(pinch.timestamps_s.shape[0]),
            "n_fingers": int(pinch.tactile_taxels.shape[1]),
            "finger_names": list(pinch.finger_names),
            "view_finger_indices": (list(pinch.view_finger_indices) if pinch.view_finger_indices is not None else None),
            "active_finger_names": list(pinch.active_finger_names),
            "tare_metadata": dict(pinch.tare_metadata),
            "sensor_health": dict(pinch.sensor_health),
            "source_metadata": dict(pinch.source_metadata),
            "npz_file": f"episodes/{npz_path.name}",
            "meta_file": f"episodes/{meta_path.name}",
            "model_outputs": model_outputs,
        }
        _atomic_write_json(meta_path, ep_meta)

        self._episodes_index.append(
            {
                "episode_id": ep_id,
                "utc_timestamp": utc_now,
                "npz_file": f"episodes/{npz_path.name}",
                "meta_file": f"episodes/{meta_path.name}",
                "dataset_role": DATASET_ROLE_EVALUATION_ONLY,
                "exclude_from_training": True,
                "purpose": EVAL_PURPOSE,
                "pinch_mode": str(pinch_mode),
                "ground_truth_label": ground_truth_label,
                "raw_tactile_sha256": raw_sha,
                "n_frames": int(pinch.timestamps_s.shape[0]),
                "finger_names": list(pinch.finger_names),
                "active_finger_names": list(pinch.active_finger_names),
                "decisions": {
                    mid: {
                        "decision": ev.decision,
                        "visible_prediction_label": ev.visible_prediction_label,
                        "visible_confidence_pct": ev.visible_confidence_pct,
                        "ood_distance": round(float(ev.ood_distance), 4),
                        "ood_threshold": round(float(ev.ood_threshold), 4),
                        "triggered_ood_gate": ev.triggered_ood_gate,
                        "total_latency_ms": round(float(ev.total_latency_ms), 3),
                    }
                    for mid, ev in evaluations.items()
                },
            }
        )
        self._write_manifest(metrics_summary=metrics_summary)
        return ep_id, npz_path, meta_path


# ---------------------------------------------------------------------------
# Rerun Side-by-Side Blueprint & Panel Formatters (100% Rerun-SDK Only)
# ---------------------------------------------------------------------------


def build_four_model_compare_blueprint(model_ids: Sequence[str]):
    """Build a high-clarity 100% Rerun Blueprint for 4-model side-by-side evaluation.

    All logged scalar series (rolling accuracy, pinch Fz/contact area/active fingers,
    per-model latency, and per-model OOD distance) are bound to visible TimeSeriesViews.
    """
    _, rrb = _import_rerun()
    mids = list(model_ids)

    caveat_view = rrb.TextDocumentView(
        origin="compare/shared/caveat_banner",
        name="EVALUATION ONLY — CAVEAT & GATE TRANSPARENCY",
    )

    model_panels = rrb.Horizontal(
        *[
            rrb.TextDocumentView(
                origin=f"compare/models/{mid}/panel",
                name=f"{idx + 1} · {mid}",
            )
            for idx, mid in enumerate(mids)
        ],
        column_shares=[1.0] * max(1, len(mids)),
    )

    shared_left = rrb.Tabs(
        rrb.TextDocumentView(origin="compare/shared/sensor_health", name="Sensor Health"),
        rrb.TimeSeriesView(origin="compare/shared/telemetry", name="Pinch Fz & Contact"),
        rrb.TextDocumentView(origin="compare/shared/ground_truth", name="Ground Truth"),
        rrb.TextDocumentView(origin="compare/shared/manifest", name="Model Manifest"),
    )

    metrics_center = rrb.Vertical(
        rrb.Tabs(
            rrb.TimeSeriesView(origin="compare/metrics/rolling_accuracy", name="Rolling Accuracy (%)"),
            rrb.TimeSeriesView(origin="compare/metrics/ood_distance", name="OOD Distance"),
            rrb.TimeSeriesView(origin="compare/metrics/latency_ms", name="Latency (ms)"),
        ),
        rrb.TextDocumentView(origin="compare/metrics/summary", name="Live Scoreboard"),
        row_shares=[0.54, 0.46],
    )

    cm_right = rrb.Tabs(
        *[
            rrb.TextDocumentView(
                origin=f"compare/metrics/confusion_matrix/{mid}",
                name=f"CM · {mid}",
            )
            for mid in mids
        ]
    )

    bottom_row = rrb.Horizontal(
        shared_left,
        metrics_center,
        cm_right,
        column_shares=[0.30, 0.35, 0.35],
    )

    return rrb.Blueprint(
        rrb.Vertical(
            caveat_view,
            model_panels,
            bottom_row,
            row_shares=[0.16, 0.42, 0.42],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def format_model_panel_markdown(
    ev: ModelPinchEvaluation,
    *,
    pinch_index: int,
    ground_truth: Optional[str] = None,
) -> str:
    """Format one model's side-by-side Rerun panel with VERDICT AT TOP & honest abstention."""
    if ev.decision == NOT_BREAD_LABEL:
        verdict_heading = "# ABSTAIN / NOT BREAD"
        conf_line = "**Confidence:** `— (abstained — no bread class revealed)`"
        runner_line = "**Runner-up:** `— (hidden on abstention)`"
        if ev.triggered_ood_gate == "class_envelope":
            # Explain that the class-envelope gate triggered without leaking the class-specific numeric limit
            ood_status = (
                f"`NOT_BREAD (ABSTAIN)` · dist `{ev.ood_distance:.2f}` "
                f"(global limit `{ev.ood_threshold:.2f}`; class-envelope gate triggered)"
            )
        else:
            ood_status = f"`NOT_BREAD (ABSTAIN)` · dist `{ev.ood_distance:.2f}` > global limit `{ev.ood_threshold:.2f}`"
    elif ev.decision == UNCERTAIN_LABEL:
        verdict_heading = "# UNCERTAIN — Squeeze Again"
        conf_line = "**Confidence:** `— (abstained — no bread class revealed)`"
        runner_line = "**Runner-up:** `— (hidden on abstention)`"
        ood_status = f"`UNCERTAIN (ABSTAIN)` · dist `{ev.ood_distance:.2f}` (global limit `{ev.ood_threshold:.2f}`)"
    else:
        verdict_heading = f"# {ev.visible_prediction_label} (`{ev.qa_status}`)"
        conf_line = f"**Confidence:** `{ev.visible_confidence_pct:.1f}%` (margin `{ev.visible_gap_pp:.1f} pp`)"
        runner_line = (
            f"**Runner-up:** `{ev.visible_runner_up_label}` (`{ev.visible_runner_up_pct:.1f}%`)"
            if ev.visible_runner_up_label
            else "**Runner-up:** `—`"
        )
        if abs(ev.effective_ood_threshold - ev.ood_threshold) > 1e-3:
            ood_status = (
                f"`IN-DIST (BREAD)` · dist `{ev.ood_distance:.2f}` <= "
                f"class limit `{ev.effective_ood_threshold:.2f}` (global `{ev.ood_threshold:.2f}`)"
            )
        else:
            ood_status = f"`IN-DIST (BREAD)` · dist `{ev.ood_distance:.2f}` <= limit `{ev.ood_threshold:.2f}`"

    reasons_line = (
        f"**Abstention Gate:** `{'; '.join(ev.public_abstention_reasons)}`"
        if ev.public_abstention_reasons
        else "**Abstention Gate:** `PASSED`"
    )

    gt_line = ""
    if ground_truth is not None:
        if ground_truth == NOT_BREAD_LABEL:
            matched = ev.decision == NOT_BREAD_LABEL
        else:
            matched = (ev.decision == "BREAD") and (ev.visible_predicted_class == ground_truth)
        gt_disp = (
            "NOT BREAD"
            if ground_truth == NOT_BREAD_LABEL
            else DEFAULT_BAKERY_DISPLAY_NAMES.get(ground_truth, ground_truth)
        )
        gt_line = f"**vs Ground Truth (`{gt_disp}`):** {'`MATCH`' if matched else '`MISS`'}"

    preproc_badge = (
        "`ws_d_shortcut_defended` (full-ep baseline-sub + trim)"
        if ev.preprocessing_path == PREPROCESSING_WS_D_DEFENDED
        else "`gen5_raw` (original Gen 5, no shortcut defences)"
    )
    gate_badge = "Gen5 per-class envelopes" if ev.use_gen5_envelopes else "Global OOD + conf/margin"
    caveat_tag = (
        "EVALUATION ONLY (358/475 Gen 5 overlap · n=0 real 2F · NOT locked holdout)"
        if ev.has_pretrain_overlap_caveat
        else "FROZEN PRODUCTION BASELINE"
    )

    # VERDICT AT VERY TOP for immediate readability on MacBook Pro screens
    lines = [
        verdict_heading,
        conf_line,
        runner_line,
        f"**OOD / Uncertainty:** {ood_status}",
        reasons_line,
        f"**Inference Latency:** `{ev.total_latency_ms:.2f} ms` (forward `{ev.forward_latency_ms:.2f} ms`)",
    ]
    if gt_line:
        lines.append(gt_line)
    lines.extend(
        [
            "",
            "---",
            f"**Model:** {ev.display_label} (`{ev.model_id}`) · **Pinch:** `#{pinch_index}`",
            f"**Preprocessing:** {preproc_badge} · **Gate:** `{gate_badge}`",
            f"**Status:** `{caveat_tag}`",
        ]
    )
    return "\n".join(lines)


def format_sensor_health_markdown(pinch: RawCapturedPinch, pinch_index: int) -> str:
    sh = pinch.sensor_health
    tm = pinch.tare_metadata
    faults = sh.get("sensor_faults") or []
    fault_str = ", ".join(str(f) for f in faults) if faults else "None"
    lines = [
        f"## Shared Sensor Health (Pinch #{pinch_index})",
        "",
        "| Signal | Value |",
        "| :--- | :---: |",
        f"| Pinch Mode | `{pinch.pinch_mode}` |",
        f"| Sample Rate | `{float(sh.get('sample_rate_hz', 0.0)):.1f} Hz` |",
        f"| Frames / Duration | `{int(pinch.timestamps_s.shape[0])}` frames (`{float(sh.get('duration_s', 0.0)):.2f} s`) |",
        f"| Active View Fingers | `{', '.join(pinch.active_finger_names)}` ({len(pinch.active_finger_names)}/{len(pinch.finger_names)} tips) |",
        f"| Peak Active Taxels | `{int(sh.get('active_taxels_peak', 0))}` |",
        f"| Peak Force (`Fz`) | `{float(sh.get('peak_fz_n', 0.0)):.2f} N` |",
        f"| Peak Contact Area | `{float(sh.get('peak_area_mm2', 0.0)):.1f} mm²` |",
        f"| Auto-Tare Status | `{tm.get('status', 'n/a')}` |",
        f"| Sensor Faults | `{fault_str}` |",
        f"| Raw Tactile SHA-256 | `{pinch.raw_tactile_sha256()[:16]}` |",
    ]
    return "\n".join(lines)


def format_ground_truth_markdown(
    *,
    pinch_index: int,
    episode_id: str,
    ground_truth: Optional[str],
    pinch_mode: str,
    eval_dir: Path,
    metrics: FourModelSessionMetrics,
) -> str:
    if ground_truth is None:
        gt_disp = "SKIPPED (unlabeled — excluded from accuracy)"
    elif ground_truth == NOT_BREAD_LABEL:
        gt_disp = "NOT BREAD (negative / non-bread object)"
    else:
        gt_disp = f"{DEFAULT_BAKERY_DISPLAY_NAMES.get(ground_truth, ground_truth)} (`{ground_truth}`)"

    lines = [
        "## Actual Ground Truth & Session Storage",
        f"**Latest Episode:** `{episode_id}` (Pinch `#{pinch_index}` · mode `{pinch_mode}`)",
        f"**Ground Truth:** **{gt_disp}**",
        f"**Labeled / Total Pinches:** `{metrics.labeled_pinches} / {metrics.total_pinches}`",
        f"**Dataset Role:** `{DATASET_ROLE_EVALUATION_ONLY}` (`exclude_from_training=true`)",
        f"**Session Folder:** `{eval_dir}`",
        "",
        "### Blind Operator Fast-Label Keys (Terminal — Entered BEFORE Reveal)",
        "- `1` Fresh Croissant · `2` Stale Croissant",
        "- `3` Fresh Soft Bun · `4` Stale Soft Bun",
        "- `5` Fresh White Sandwich Bread · `6` Stale White Sandwich Bread",
        "- `n` NOT_BREAD (negative) · `s` Skip label (explicit; bare Enter ignored) · `q` Quit",
    ]
    return "\n".join(lines)


def format_terminal_comparison_table(
    evaluations: Mapping[str, ModelPinchEvaluation],
    model_order: Sequence[str],
    *,
    pinch_index: int,
) -> str:
    """Format a concise side-by-side comparison table for terminal output (no bread-name truncation, honest abstention)."""
    lines = [
        f"\n--- Pinch #{pinch_index} — 4-Model Frozen Comparison (Zero Online Adaptation) ---",
        f"{'Model ID':<18} | {'Decision / Prediction':<36} | {'Conf':>7} | {'Runner-up':<34} | {'OOD (d/thr)':<20} | {'Lat ms':>7}",
        "-" * 138,
    ]
    for mid in model_order:
        ev = evaluations[mid]
        if ev.is_abstained:
            pred_col = ev.visible_prediction_label
            conf_col = "—"
            ru_col = "— (abstained)"
            if ev.triggered_ood_gate == "class_envelope":
                ood_col = f"{ev.ood_distance:.2f}/{ev.ood_threshold:.2f} [env]"
            else:
                ood_col = f"{ev.ood_distance:.2f}/{ev.ood_threshold:.2f}"
        else:
            pred_col = f"{ev.visible_prediction_label} [{ev.qa_status}]"
            conf_col = f"{ev.visible_confidence_pct:.1f}%"
            ru_col = (
                f"{ev.visible_runner_up_label} ({ev.visible_runner_up_pct:.0f}%)"
                if ev.visible_runner_up_label
                else "—"
            )
            if abs(ev.effective_ood_threshold - ev.ood_threshold) > 1e-3:
                ood_col = f"{ev.ood_distance:.2f}/{ev.effective_ood_threshold:.2f} (g{ev.ood_threshold:.1f})"
            else:
                ood_col = f"{ev.ood_distance:.2f}/{ev.ood_threshold:.2f}"
        lines.append(
            f"{mid:<18} | {pred_col:<36} | {conf_col:>7} | {ru_col:<34} | {ood_col:<20} | {ev.total_latency_ms:>7.2f}"
        )
    return "\n".join(lines)


class FourModelRerunLogger:
    """Manages Rerun initialization, multi-sink live+file streaming, blueprint, and per-pinch logging."""

    def __init__(
        self,
        model_ids: Sequence[str],
        loaded_models: Sequence[LoadedCompareModel],
        *,
        save_rrd: Optional[Path] = None,
        headless: bool = False,
        spawn: bool = False,
        no_viewer: bool = False,
    ):
        self.model_ids = list(model_ids)
        self.enabled = (not no_viewer) or (save_rrd is not None)
        self.save_rrd = Path(save_rrd) if save_rrd is not None else None
        self.rr = None
        if not self.enabled:
            return

        rr, _ = _import_rerun()
        self.rr = rr
        if self.save_rrd is not None:
            self.save_rrd.parent.mkdir(parents=True, exist_ok=True)
            if headless or no_viewer:
                rr.init("paxini_four_model_compare", spawn=False)
                rr.save(str(self.save_rrd))
            elif hasattr(rr, "set_sinks") and hasattr(rr, "FileSink") and hasattr(rr, "GrpcSink"):
                # Simultaneous live viewer + .rrd file recording via rerun-sdk multi-sink tee
                rr.init("paxini_four_model_compare", spawn=False)
                if spawn:
                    try:
                        rr.spawn()
                    except Exception as exc:
                        print(f"[Rerun] Warning: could not spawn viewer ({exc}); continuing with GrpcSink + FileSink.")
                try:
                    rr.set_sinks(rr.GrpcSink(), rr.FileSink(str(self.save_rrd)))
                except Exception as exc:
                    print(
                        f"[Rerun] Multi-sink live+file tee unavailable ({exc}); "
                        f"falling back to .rrd file recording only at {self.save_rrd}."
                    )
                    rr.save(str(self.save_rrd))
            else:
                print(
                    f"[Rerun] Installed rerun-sdk does not support multi-sink tee; "
                    f"saving .rrd only to {self.save_rrd} (live viewer disabled)."
                )
                rr.init("paxini_four_model_compare", spawn=False)
                rr.save(str(self.save_rrd))
        elif headless:
            rr.init("paxini_four_model_compare", spawn=False)
        else:
            _connect_or_spawn_rerun(rr, "paxini_four_model_compare", spawn=spawn, no_viewer=False)

        rr.send_blueprint(
            build_four_model_compare_blueprint(self.model_ids),
            make_active=True,
            make_default=True,
        )
        rr.set_time("pinch", sequence=0)
        rr.log(
            "compare/shared/caveat_banner",
            rr.TextDocument(CAVEAT_BANNER_MARKDOWN, media_type="text/markdown"),
            static=True,
        )
        rr.log(
            "compare/shared/manifest",
            rr.TextDocument(format_manifest_table_markdown(loaded_models), media_type="text/markdown"),
            static=True,
        )
        rr.log(
            "compare/shared/telemetry/peak_fz_n",
            rr.SeriesLines(colors=(68, 206, 188), names="Peak Fz (N)", widths=2.2),
            static=True,
        )
        rr.log(
            "compare/shared/telemetry/peak_area_mm2",
            rr.SeriesLines(colors=(245, 180, 72), names="Peak Contact Area (mm²)", widths=1.8),
            static=True,
        )
        rr.log(
            "compare/shared/telemetry/active_fingers",
            rr.SeriesLines(colors=(120, 175, 255), names="Active Fingers", widths=1.8),
            static=True,
        )
        for mid in self.model_ids:
            col = MODEL_SERIES_COLORS.get(mid, (160, 160, 160))
            rr.log(
                f"compare/metrics/rolling_accuracy/{mid}",
                rr.SeriesLines(colors=col, names=mid, widths=2.2),
                static=True,
            )
            rr.log(
                f"compare/metrics/latency_ms/{mid}",
                rr.SeriesLines(colors=col, names=f"{mid} latency (ms)", widths=1.8),
                static=True,
            )
            rr.log(
                f"compare/metrics/ood_distance/{mid}",
                rr.SeriesLines(colors=col, names=f"{mid} OOD dist", widths=1.8),
                static=True,
            )

    def log_blind_capture_telemetry(
        self,
        *,
        pinch_index: int,
        pinch: RawCapturedPinch,
    ) -> None:
        """Log ONLY sensor health & force telemetry while predictions are held blind awaiting ground truth."""
        if self.rr is None:
            return
        rr = self.rr
        rr.set_time("pinch", sequence=int(pinch_index))
        sh = pinch.sensor_health
        rr.log(
            "compare/shared/sensor_health",
            rr.TextDocument(format_sensor_health_markdown(pinch, pinch_index), media_type="text/markdown"),
        )
        rr.log("compare/shared/telemetry/peak_fz_n", rr.Scalars(float(sh.get("peak_fz_n", 0.0))))
        rr.log("compare/shared/telemetry/peak_area_mm2", rr.Scalars(float(sh.get("peak_area_mm2", 0.0))))
        rr.log("compare/shared/telemetry/active_fingers", rr.Scalars(float(sh.get("active_fingers", 0))))
        for mid in self.model_ids:
            rr.log(
                f"compare/models/{mid}/panel",
                rr.TextDocument(
                    f"# HELD BLIND — Pinch #{pinch_index}\n\n"
                    "All 4 frozen models have finished inference in memory.\n\n"
                    "Enter ground truth in the terminal (`1-6`, `n`, `s`, or `q`) to reveal predictions.",
                    media_type="text/markdown",
                ),
            )

    def log_pinch(
        self,
        *,
        pinch_index: int,
        episode_id: str,
        pinch: RawCapturedPinch,
        evaluations: Mapping[str, ModelPinchEvaluation],
        ground_truth: Optional[str],
        pinch_mode: str,
        eval_dir: Path,
        metrics: FourModelSessionMetrics,
    ) -> None:
        if self.rr is None:
            return
        rr = self.rr
        rr.set_time("pinch", sequence=int(pinch_index))
        sh = pinch.sensor_health
        rr.log(
            "compare/shared/sensor_health",
            rr.TextDocument(format_sensor_health_markdown(pinch, pinch_index), media_type="text/markdown"),
        )
        rr.log("compare/shared/telemetry/peak_fz_n", rr.Scalars(float(sh.get("peak_fz_n", 0.0))))
        rr.log("compare/shared/telemetry/peak_area_mm2", rr.Scalars(float(sh.get("peak_area_mm2", 0.0))))
        rr.log("compare/shared/telemetry/active_fingers", rr.Scalars(float(sh.get("active_fingers", 0))))
        rr.log(
            "compare/shared/ground_truth",
            rr.TextDocument(
                format_ground_truth_markdown(
                    pinch_index=pinch_index,
                    episode_id=episode_id,
                    ground_truth=ground_truth,
                    pinch_mode=pinch_mode,
                    eval_dir=eval_dir,
                    metrics=metrics,
                ),
                media_type="text/markdown",
            ),
        )
        rr.log(
            "compare/metrics/summary",
            rr.TextDocument(metrics.format_summary_markdown(), media_type="text/markdown"),
        )

        for mid in self.model_ids:
            ev = evaluations[mid]
            rr.log(
                f"compare/models/{mid}/panel",
                rr.TextDocument(
                    format_model_panel_markdown(ev, pinch_index=pinch_index, ground_truth=ground_truth),
                    media_type="text/markdown",
                ),
            )
            rr.log(f"compare/metrics/latency_ms/{mid}", rr.Scalars(float(ev.total_latency_ms)))
            rr.log(f"compare/metrics/ood_distance/{mid}", rr.Scalars(float(ev.ood_distance)))
            acc = metrics.rolling_accuracy(mid)
            if acc is not None:
                rr.log(f"compare/metrics/rolling_accuracy/{mid}", rr.Scalars(float(acc * 100.0)))
            rr.log(
                f"compare/metrics/confusion_matrix/{mid}",
                rr.TextDocument(metrics.format_confusion_matrix_markdown(mid), media_type="text/markdown"),
            )

    def close(self) -> None:
        if self.rr is not None:
            try:
                self.rr.disconnect()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Deterministic Replay Loader with Fail-Closed `untouched_final_holdout` Guard
# ---------------------------------------------------------------------------


def load_holdout_sha_guard_set(
    split_manifest_path: Optional[Path] = DEFAULT_SPLIT_MANIFEST_PATH,
    *,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
) -> Tuple[Set[str], str]:
    """Fail-closed loader for ``untouched_final_holdout`` SHA-256 hashes.

    Raises ``HoldoutGuardError`` if the split manifest is missing, unreadable,
    corrupted, or fails SHA-256 verification. Never silently disables the guard!
    """
    if split_manifest_path is None:
        raise HoldoutGuardError(
            "FAIL-CLOSED HOLDOUT GUARD: split_manifest_path is required for all replay paths "
            "so untouched_final_holdout episodes can never be replayed."
        )
    manifest_p = Path(split_manifest_path)
    if not manifest_p.exists():
        raise HoldoutGuardError(
            f"FAIL-CLOSED HOLDOUT GUARD: split manifest not found at {manifest_p}. "
            "Refusing to run replay without a verified untouched_final_holdout exclusion list."
        )
    actual_sha = compute_file_sha256(manifest_p)
    if expected_split_sha256 is not None and actual_sha != expected_split_sha256:
        raise HoldoutGuardError(
            f"FAIL-CLOSED HOLDOUT GUARD: split manifest SHA-256 mismatch at {manifest_p}: "
            f"got {actual_sha}, expected {expected_split_sha256}"
        )
    try:
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        splits = data["splits"]
        holdout = splits["untouched_final_holdout"]
        if not isinstance(holdout, list) or not holdout:
            raise ValueError("splits.untouched_final_holdout must be a non-empty list")
        shas = {str(ep["raw_tactile_sha256"]) for ep in holdout if isinstance(ep, dict) and ep.get("raw_tactile_sha256")}
        if not shas:
            raise ValueError("no valid raw_tactile_sha256 entries found in untouched_final_holdout")
        return shas, actual_sha
    except HoldoutGuardError:
        raise
    except Exception as exc:
        raise HoldoutGuardError(f"FAIL-CLOSED HOLDOUT GUARD: invalid split manifest {manifest_p}: {exc}") from exc


def _compute_sensor_health_from_arrays(
    ts: np.ndarray,
    tax: np.ndarray,
    wr: np.ndarray,
    finger_names: Sequence[str],
    met: Optional[np.ndarray] = None,
    *,
    view_finger_indices: Optional[Sequence[int]] = None,
    sensor_faults: Sequence[str] = (),
) -> Dict[str, Any]:
    idx_l = list(view_finger_indices) if view_finger_indices is not None else None
    tax_v = tax[:, idx_l] if idx_l is not None else tax
    wr_v = wr[:, idx_l] if idx_l is not None else wr
    met_v = met[:, idx_l] if (met is not None and met.ndim == 3 and idx_l is not None) else met
    active_names = [str(finger_names[i]) for i in idx_l] if idx_l is not None else list(finger_names)

    t_len = int(ts.shape[0])
    dur = float(ts[-1] - ts[0]) if t_len >= 2 else 0.0
    hz = float((t_len - 1) / dur) if dur > 1e-6 and t_len >= 2 else 0.0
    fz_per_frame = np.maximum(wr_v[:, :, 2], 0.0).sum(axis=1) if wr_v.ndim == 3 and wr_v.size else np.zeros((1,))
    peak_fz = float(np.max(fz_per_frame)) if fz_per_frame.size else 0.0
    active_tax_peak = int(np.max((tax_v[:, :, :, 2] >= 3).sum(axis=(1, 2)))) if tax_v.ndim == 4 and tax_v.size else 0
    if met_v is not None and met_v.ndim == 3 and met_v.shape[2] >= 1 and met_v.size > 0:
        peak_area = float(np.max(met_v[:, :, 0]))
    else:
        peak_area = float(active_tax_peak) * 2.0
    return {
        "sample_rate_hz": round(hz, 2),
        "duration_s": round(dur, 4),
        "active_fingers": len(active_names),
        "finger_names": active_names,
        "active_taxels_peak": active_tax_peak,
        "peak_fz_n": round(peak_fz, 4),
        "peak_area_mm2": round(peak_area, 2),
        "sensor_faults": list(sensor_faults),
    }


def _infer_pinch_mode(finger_names: Sequence[str], ground_truth: Optional[str], override: str = "auto") -> str:
    if override and override != "auto":
        return override
    if ground_truth == NOT_BREAD_LABEL:
        return "negative"
    names_set = {str(n).strip() for n in finger_names}
    if len(finger_names) == 2 and names_set == {"Index-Tip", "Middle-Tip"}:
        return "2F_index_middle"
    if len(finger_names) == 2:
        return "2F_other"
    if len(finger_names) >= 4:
        return "4F"
    return f"{len(finger_names)}F"


def _resolve_replay_view_indices(
    finger_names: Sequence[str],
    n_f: int,
    replay_view: str,
    ctx: str,
) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[str, ...]]]:
    if replay_view == "full":
        return None, None
    if replay_view == "sim2f-im":
        idxs = resolve_index_middle_strict(finger_names, n_f, ctx=ctx)
        return tuple(idxs), tuple(str(finger_names[i]) for i in idxs)
    raise ValueError(f"Unsupported replay_view: {replay_view!r} (expected 'full' or 'sim2f-im')")


def _load_single_npz_replay_pinch(
    npz_path: Path,
    *,
    holdout_shas: Set[str],
    replay_view: str = "full",
    ground_truth_override: Optional[str] = None,
    finger_names_override: Optional[Sequence[str]] = None,
    source_meta_extra: Optional[Dict[str, Any]] = None,
) -> RawCapturedPinch:
    meta_sidecar: Dict[str, Any] = {}
    sidecar_p = npz_path.with_name(f"{npz_path.stem}_meta.json")
    if sidecar_p.exists():
        try:
            loaded = json.loads(sidecar_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta_sidecar = loaded
        except Exception:
            meta_sidecar = {}

    with np.load(npz_path, allow_pickle=False) as d:
        ts = np.array(d["timestamps_s"], dtype=np.float64)
        tax = np.array(d["tactile_taxels"])
        wr = np.array(d["resultant_wrench"])
        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
        if finger_names_override:
            fnames = [str(n) for n in finger_names_override]
        elif "finger_names" in d.files:
            fnames = [str(x) for x in d["finger_names"].tolist()]
        elif isinstance(meta_sidecar.get("finger_names"), list):
            fnames = [str(x) for x in meta_sidecar["finger_names"]]
        else:
            fnames = [f"Finger-{i}" for i in range(int(tax.shape[1]))]

        gt = ground_truth_override
        if gt is None:
            for key in ("ground_truth_label", "joint_class", "object_label"):
                if key in meta_sidecar and meta_sidecar[key]:
                    gt = str(meta_sidecar[key])
                    break
        if gt is None and "ground_truth_label" in d.files:
            raw_gt = str(d["ground_truth_label"].item())
            if raw_gt.strip():
                gt = raw_gt.strip()

    # HARD GUARD: Check raw_tactile_sha256 on FULL pre-sliced arrays BEFORE view selection!
    full_sha = compute_raw_tactile_sha256(tax, wr)
    if full_sha in holdout_shas:
        raise HoldoutGuardError(
            f"HARD GUARD VIOLATION: {npz_path} (raw_tactile_sha256={full_sha}) belongs to "
            "`untouched_final_holdout` and is STRICTLY FORBIDDEN in replay!"
        )

    view_idxs, view_names = _resolve_replay_view_indices(fnames, int(tax.shape[1]), replay_view, ctx=str(npz_path))
    sh = _compute_sensor_health_from_arrays(ts, tax, wr, fnames, met, view_finger_indices=view_idxs)
    active_fnames = list(view_names) if view_names is not None else fnames
    pmode = _infer_pinch_mode(active_fnames, gt)
    src_meta = {
        "replay_source": str(npz_path),
        "replay_view": replay_view,
        "full_episode_raw_tactile_sha256": full_sha,
    }
    if source_meta_extra:
        src_meta.update(source_meta_extra)

    return RawCapturedPinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        finger_names=tuple(fnames),
        pinch_mode=pmode,
        view_finger_indices=view_idxs,
        view_finger_names=view_names,
        tare_metadata={"status": "replay_recorded", "auto_tare_enabled": False},
        sensor_health=sh,
        source_metadata=src_meta,
        ground_truth_label=gt,
    )


def load_independent_val_episodes_from_hf_snapshot(
    hf_snapshot_dir: Path,
    *,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    limit: Optional[int] = 3,
    replay_view: str = "full",
    target_shas: Optional[Sequence[str]] = None,
) -> List[RawCapturedPinch]:
    """Extract real ``independent_val`` episodes from an HF dataset snapshot (NEVER ``untouched_final_holdout``).

    Retains FULL 4F raw arrays on each ``RawCapturedPinch`` with ``view_finger_indices``
    so ``apply_shortcut_defences`` runs on the FULL 4F episode BEFORE slicing (matching Round 2 ``_view_def``).
    """
    holdout_shas, actual_split_sha = load_holdout_sha_guard_set(
        split_manifest_path, expected_split_sha256=expected_split_sha256
    )
    part = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    indep_val = list(part["splits"]["independent_val"])

    if target_shas:
        wanted_set = list(target_shas)
        for sha in wanted_set:
            if sha in holdout_shas:
                raise HoldoutGuardError(
                    f"HARD GUARD VIOLATION: requested sha {sha} is in untouched_final_holdout!"
                )
        by_sha = {str(ep["raw_tactile_sha256"]): ep for ep in indep_val}
        selected_meta = []
        for sha in wanted_set:
            if sha not in by_sha:
                raise ValueError(f"Requested sha {sha} is not in independent_val")
            selected_meta.append(by_sha[sha])
    elif limit is None or int(limit) >= len(indep_val):
        selected_meta = indep_val
    else:
        # Spread selection across distinct classes in independent_val for balanced verification
        by_cls: Dict[str, List[Dict[str, Any]]] = {}
        for ep in indep_val:
            by_cls.setdefault(str(ep["joint_class"]), []).append(ep)
        selected_meta = []
        cls_order = sorted(by_cls.keys())
        idx = 0
        while len(selected_meta) < max(1, int(limit)):
            added = False
            for c in cls_order:
                if idx < len(by_cls[c]):
                    selected_meta.append(by_cls[c][idx])
                    added = True
                    if len(selected_meta) >= max(1, int(limit)):
                        break
            if not added:
                break
            idx += 1

    wanted_by_sha = {str(ep["raw_tactile_sha256"]): ep for ep in selected_meta}
    wanted_dates = {str(ep.get("first_date_dir", "")) for ep in selected_meta if ep.get("first_date_dir")}
    found: Dict[str, RawCapturedPinch] = {}

    shifts_root = Path(hf_snapshot_dir) / "shifts"
    if not shifts_root.exists():
        raise FileNotFoundError(f"HF snapshot shifts directory not found: {shifts_root}")

    date_dirs = sorted([d for d in shifts_root.iterdir() if d.is_dir()])
    prioritized_dirs = [d for d in date_dirs if d.name in wanted_dates] + [d for d in date_dirs if d.name not in wanted_dates]

    for date_dir in prioritized_dirs:
        if len(found) == len(wanted_by_sha):
            break
        for zpath in sorted(date_dir.glob("*.zip")):
            if len(found) == len(wanted_by_sha):
                break
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    names = zf.namelist()
                    manifest_members = [n for n in names if n.endswith("manifest.json")]
                    zip_finger_names: Optional[List[str]] = None
                    if manifest_members:
                        try:
                            mdata = json.loads(zf.read(manifest_members[0]).decode("utf-8"))
                            if isinstance(mdata.get("finger_names"), list):
                                zip_finger_names = [str(x) for x in mdata["finger_names"]]
                        except Exception:
                            zip_finger_names = None

                    for member in names:
                        if not member.endswith(".npz"):
                            continue
                        raw_bytes = zf.read(member)
                        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
                            if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                                continue
                            tax = np.array(d["tactile_taxels"])
                            wr = np.array(d["resultant_wrench"])
                            sha = compute_raw_tactile_sha256(tax, wr)
                            if sha not in wanted_by_sha or sha in found:
                                continue
                            if sha in holdout_shas:
                                raise HoldoutGuardError(f"HARD GUARD: {sha} in untouched_final_holdout!")
                            ts = np.array(d["timestamps_s"], dtype=np.float64)
                            met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
                            ep_info = wanted_by_sha[sha]
                            fnames = list(
                                ep_info.get("finger_names")
                                or zip_finger_names
                                or [f"Finger-{i}" for i in range(int(tax.shape[1]))]
                            )
                            view_idxs, view_names = _resolve_replay_view_indices(
                                fnames, int(tax.shape[1]), replay_view, ctx=f"{zpath.name}:{member}"
                            )
                            gt = str(ep_info["joint_class"])
                            sh = _compute_sensor_health_from_arrays(
                                ts, tax, wr, fnames, met, view_finger_indices=view_idxs
                            )
                            active_fnames = list(view_names) if view_names is not None else fnames
                            found[sha] = RawCapturedPinch(
                                timestamps_s=ts,
                                tactile_taxels=tax,
                                resultant_wrench=wr,
                                contact_metrics=met,
                                finger_names=tuple(fnames),
                                pinch_mode=_infer_pinch_mode(active_fnames, gt),
                                view_finger_indices=view_idxs,
                                view_finger_names=view_names,
                                tare_metadata={"status": "replay_hf_independent_val", "auto_tare_enabled": False},
                                sensor_health=sh,
                                source_metadata={
                                    "hf_dataset_id": HF_DATASET_ID,
                                    "hf_revision": HF_DATASET_REVISION,
                                    "split_bucket": "independent_val",
                                    "split_sha256": actual_split_sha,
                                    "episode_id": str(ep_info.get("episode_id", "")),
                                    "physical_specimen_id": str(ep_info.get("physical_specimen_id", "")),
                                    "batch_id": str(ep_info.get("batch_id", "")),
                                    "zip_archive": zpath.name,
                                    "zip_member": member,
                                    "replay_view": replay_view,
                                    "full_episode_raw_tactile_sha256": sha,
                                },
                                ground_truth_label=gt,
                            )
                            if len(found) == len(wanted_by_sha):
                                break
            except HoldoutGuardError:
                raise
            except Exception:
                continue

    missing = [str(ep["raw_tactile_sha256"]) for ep in selected_meta if str(ep["raw_tactile_sha256"]) not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not find {len(missing)} independent_val episode(s) in {hf_snapshot_dir}: {missing[:3]}"
        )

    return [found[str(ep["raw_tactile_sha256"])] for ep in selected_meta]


def load_replay_episodes(
    replay_paths: Sequence[Path],
    *,
    split_manifest_path: Optional[Path] = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    replay_limit: Optional[int] = None,
    replay_view: str = "full",
) -> List[RawCapturedPinch]:
    """Load recorded 91 Hz episodes for deterministic replay (FAIL-CLOSED ``untouched_final_holdout`` guard)."""
    holdout_shas, _ = load_holdout_sha_guard_set(
        split_manifest_path, expected_split_sha256=expected_split_sha256
    )
    episodes: List[RawCapturedPinch] = []

    for rp in replay_paths:
        p = Path(rp)
        if not p.exists():
            raise FileNotFoundError(f"Replay path does not exist: {p}")
        if p.is_dir() and (p / "shifts").is_dir():
            limit = int(replay_limit) if replay_limit is not None else 6
            episodes.extend(
                load_independent_val_episodes_from_hf_snapshot(
                    p,
                    split_manifest_path=Path(split_manifest_path),  # type: ignore[arg-type]
                    expected_split_sha256=expected_split_sha256,
                    limit=limit,
                    replay_view=replay_view,
                )
            )
        elif p.is_dir():
            dir_fnames: Optional[List[str]] = None
            mpath = p / "manifest.json"
            if mpath.exists():
                try:
                    md = json.loads(mpath.read_text(encoding="utf-8"))
                    if isinstance(md.get("finger_names"), list):
                        dir_fnames = [str(x) for x in md["finger_names"]]
                except Exception:
                    dir_fnames = None
            npz_files = sorted(p.glob("*.npz"))
            if not npz_files and (p / "episodes").is_dir():
                npz_files = sorted((p / "episodes").glob("*.npz"))
            for nf in npz_files:
                episodes.append(
                    _load_single_npz_replay_pinch(
                        nf,
                        holdout_shas=holdout_shas,
                        replay_view=replay_view,
                        finger_names_override=dir_fnames,
                    )
                )
        elif p.suffix == ".npz":
            episodes.append(
                _load_single_npz_replay_pinch(
                    p,
                    holdout_shas=holdout_shas,
                    replay_view=replay_view,
                )
            )
        else:
            raise ValueError(f"Unsupported replay path {p}: expected .npz file, episode dir, or HF snapshot dir")

    if replay_limit is not None and replay_limit > 0:
        episodes = episodes[: int(replay_limit)]

    if not episodes:
        raise ValueError(f"No replay episodes found in {[str(p) for p in replay_paths]}")
    return episodes


# ---------------------------------------------------------------------------
# Blind Operator Ground-Truth Prompt (Live Mode — Explicit 's' to Skip!)
# ---------------------------------------------------------------------------

OPERATOR_KEY_MAP: Dict[str, str] = {
    "1": "croissant|verified_fresh",
    "2": "croissant|verified_stale",
    "3": "soft_bun|verified_fresh",
    "4": "soft_bun|verified_stale",
    "5": "white_sandwich_bread|verified_fresh",
    "6": "white_sandwich_bread|verified_stale",
    "n": NOT_BREAD_LABEL,
}


def prompt_operator_ground_truth(
    input_fn: Callable[[str], str] = input,
) -> Tuple[Optional[str], bool]:
    """Prompt operator for BLIND ground truth BEFORE revealing 4-model predictions.

    Returns ``(ground_truth_or_None, should_quit)``.
    Requires explicit ``s`` (or ``skip``) to skip — bare Enter is ignored to prevent
    accidental unlabeled pinches.
    """
    prompt_str = (
        "BLIND Ground Truth [1:Crois-Fr 2:Crois-St 3:Bun-Fr 4:Bun-St 5:WSB-Fr 6:WSB-St | "
        "n:NOT_BREAD | s:skip | q:quit]: "
    )
    while True:
        try:
            raw = input_fn(prompt_str).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None, True
        if raw in ("q", "quit"):
            return None, True
        if raw in ("s", "skip"):
            return None, False
        if raw in OPERATOR_KEY_MAP:
            return OPERATOR_KEY_MAP[raw], False
        if not raw:
            print("  Bare Enter ignored — enter 1-6, n (NOT_BREAD), explicit s (skip), or q (quit).")
        else:
            print("  Invalid choice — enter 1-6, n (NOT_BREAD), s (skip), or q (quit).")


def process_live_pinch_blind_then_reveal(
    *,
    pinch_index: int,
    pinch: RawCapturedPinch,
    loaded_models: Sequence[LoadedCompareModel],
    model_ids: Sequence[str],
    metrics: FourModelSessionMetrics,
    store: EvaluationSessionStore,
    rr_logger: FourModelRerunLogger,
    min_confidence: float,
    min_margin_pp: float,
    pinch_mode_override: str,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> Tuple[Dict[str, Any], bool]:
    """Execute one live pinch cycle: evaluate -> BLIND prompt -> record/save -> REVEAL all 4 models."""
    evals = evaluate_pinch_across_models(
        pinch,
        loaded_models,
        min_confidence=min_confidence,
        min_margin_pp=min_margin_pp,
    )
    sh = pinch.sensor_health
    print_fn(
        f"\n[CAPTURED Pinch #{pinch_index}] {len(pinch.active_finger_names)} tip(s) · "
        f"{int(pinch.timestamps_s.shape[0])} frames ({float(sh.get('duration_s', 0.0)):.2f}s) · "
        f"Peak Fz={float(sh.get('peak_fz_n', 0.0)):.2f} N — 4 models computed & HELD BLIND.",
        flush=True,
    )
    rr_logger.log_blind_capture_telemetry(pinch_index=pinch_index, pinch=pinch)

    gt, should_quit = prompt_operator_ground_truth(input_fn=input_fn)
    pmode = _infer_pinch_mode(pinch.active_finger_names, gt, override=pinch_mode_override)
    metrics.record_pinch(evals, gt)
    ep_id, npz_p, meta_p = store.save_episode(
        pinch,
        evals,
        ground_truth_label=gt,
        pinch_mode=pmode,
        metrics_summary=metrics.summary_dict(),
    )
    # REVEAL all 4 predictions AFTER ground truth is locked in
    print_fn(format_terminal_comparison_table(evals, model_ids, pinch_index=pinch_index), flush=True)
    print_fn(f"  Ground truth: {gt or 'SKIPPED'} | Saved: {npz_p}", flush=True)
    rr_logger.log_pinch(
        pinch_index=pinch_index,
        episode_id=ep_id,
        pinch=pinch,
        evaluations=evals,
        ground_truth=gt,
        pinch_mode=pmode,
        eval_dir=store.session_dir,
        metrics=metrics,
    )
    rec = {
        "episode_id": ep_id,
        "npz_path": str(npz_p),
        "meta_path": str(meta_p),
        "ground_truth_label": gt,
        "raw_tactile_sha256": pinch.raw_tactile_sha256(),
        "model_outputs": {mid: ev.to_audit_dict() for mid, ev in evals.items()},
    }
    return rec, should_quit


# ---------------------------------------------------------------------------
# Worker-Parity Live Hardware Pinch Capture Buffer (Contact + 0.15 s Tail)
# ---------------------------------------------------------------------------


@dataclass
class _BufferedLiveFrame:
    t_s: float
    raw_taxels: List[List[Tuple[int, int, int]]]
    raw_wrench: List[Tuple[float, float, float]]
    tared_metrics: List[Tuple[float, float, float]]


class LivePinchCaptureBuffer:
    """Single-capture live buffer matching the worker-mode training window (contact + 0.15 s release tail).

    * **Evaluated episode arrays**: Starts on the first in-contact frame and continues through the
      ``release_debounce_s=0.15`` (~14-frame) post-release tail, storing **RAW untared**
      ``tactile_taxels`` (``int16``), **RAW untared** ``resultant_wrench`` (``float32``), and
      tared ``contact_metrics`` (``float32``).
      - Matches ``Gen5_Prod``'s exact worker-mode training window (no pre-contact lead-in shift on
        ``gen5_raw``; no wrench-only ``AutoTareTracker`` overwrite on ``resultant_wrench``).
      - Matches Round 2 ``B'``/``C'``/``E'`` training (``apply_shortcut_defences`` extracts median
        resting baseline from the 0.15 s release tail and trims strictly to active contact).
    * **Pre-contact resting ring**: Maintained strictly for resting-baseline QC metadata
      (``pre_contact_qc``) and NEVER prepended into the evaluated episode arrays.
    * **Max-duration & mid-pinch safety**: Resets ``post_release_frames`` if contact briefly drops
      and resumes mid-pinch; if ``max_contact_s`` (4.5 s) truncation is reached, does not append a
      disjoint release tail after a timestamp gap.
    """

    def __init__(
        self,
        finger_names: Sequence[str],
        *,
        pre_contact_frames: int = 16,
        release_debounce_s: float = 0.15,
        max_contact_s: float = 4.5,
        hold_abort_s: float = 5.5,
    ):
        self.finger_names = tuple(str(n) for n in finger_names)
        self.pre_contact_frames = max(4, int(pre_contact_frames))
        self.release_debounce_s = float(release_debounce_s)
        self.max_contact_s = float(max_contact_s)
        self.hold_abort_s = float(hold_abort_s)

        self._pre_ring: Deque[_BufferedLiveFrame] = deque(maxlen=self.pre_contact_frames)
        self._pre_qc_snapshot: Dict[str, Any] = {"frames_observed": 0, "resting_fz_median_n": []}
        self._frames: List[_BufferedLiveFrame] = []
        self._post_count: int = 0
        self._truncated_at_max_duration: bool = False
        self.in_contact: bool = False
        self.hold_aborted: bool = False
        self._contact_start_t: float = 0.0
        self._release_start_t: Optional[float] = None

    def reset_for_next_pinch(self) -> None:
        self._frames = []
        self._pre_ring.clear()
        self._pre_qc_snapshot = {"frames_observed": 0, "resting_fz_median_n": []}
        self._post_count = 0
        self._truncated_at_max_duration = False
        self.in_contact = False
        self.hold_aborted = False
        self._release_start_t = None

    def _snapshot_pre_contact_qc(self) -> Dict[str, Any]:
        if not self._pre_ring:
            return {"frames_observed": 0, "resting_fz_median_n": []}
        wr_pre = np.asarray([f.raw_wrench for f in self._pre_ring], dtype=np.float64)
        med_fz = [round(float(v), 4) for v in np.median(wr_pre[:, :, 2], axis=0).tolist()]
        return {
            "frames_observed": len(self._pre_ring),
            "resting_fz_median_n": med_fz,
        }

    def push_frame(
        self,
        *,
        t_now: float,
        raw_taxels: List[List[Tuple[int, int, int]]],
        raw_wrench: List[Tuple[float, float, float]],
        tared_metrics: List[Tuple[float, float, float]],
        any_contact: bool,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Push one 91 Hz frame. Returns ``(status, completed_payload_or_None)``.

        Status values: ``"idle"`` | ``"recording"`` | ``"aborted_hold"`` |
        ``"released_after_abort"`` | ``"too_short"`` | ``"completed"``.
        """
        frame = _BufferedLiveFrame(
            t_s=float(t_now),
            raw_taxels=raw_taxels,
            raw_wrench=raw_wrench,
            tared_metrics=tared_metrics,
        )

        if self.in_contact and any_contact and (t_now - self._contact_start_t) >= self.hold_abort_s:
            if not self.hold_aborted:
                self.hold_aborted = True
                self._frames = []
                self._post_count = 0
                self._truncated_at_max_duration = False
                return "aborted_hold", None
            return "recording", None

        if any_contact:
            self._release_start_t = None
            if not self.in_contact:
                # Snapshot pre-contact ring strictly for QC diagnostics (NEVER prepend into evaluated arrays!)
                self._pre_qc_snapshot = self._snapshot_pre_contact_qc()
                self._frames = []
                self._post_count = 0
                self._truncated_at_max_duration = False
                self.in_contact = True
                self.hold_aborted = False
                self._contact_start_t = float(t_now)
            else:
                # Brief mid-pinch contact drop resumed -> reset post-release counter
                self._post_count = 0
            if not self.hold_aborted:
                if (t_now - self._contact_start_t) <= self.max_contact_s:
                    self._frames.append(frame)
                else:
                    self._truncated_at_max_duration = True
            return "recording", None

        # No fingertip currently above contact threshold
        if self.in_contact:
            if (not self.hold_aborted) and (not self._truncated_at_max_duration):
                # Retain contiguous post-release tail frames during 0.15 s debounce
                self._frames.append(frame)
                self._post_count += 1
            if self._release_start_t is None:
                self._release_start_t = float(t_now)
                return "recording", None
            if (t_now - self._release_start_t) < self.release_debounce_s:
                return "recording", None

            # Debounce elapsed -> finalize episode
            was_aborted = self.hold_aborted
            was_truncated = self._truncated_at_max_duration
            frames_out = list(self._frames)
            post_n = self._post_count
            pre_qc = dict(self._pre_qc_snapshot)
            self.in_contact = False
            self.hold_aborted = False
            self._truncated_at_max_duration = False
            self._release_start_t = None
            self._frames = []
            self._post_count = 0
            self._pre_ring.clear()
            self._pre_ring.append(frame)

            if was_aborted:
                return "released_after_abort", None
            if len(frames_out) < 5:
                return "too_short", None

            ts_arr = np.asarray([f.t_s for f in frames_out], dtype=np.float64)
            tax_arr = np.asarray([f.raw_taxels for f in frames_out], dtype=np.int16)
            wr_arr = np.asarray([f.raw_wrench for f in frames_out], dtype=np.float32)
            met_arr = np.asarray([f.tared_metrics for f in frames_out], dtype=np.float32)
            return "completed", {
                "timestamps_s": ts_arr,
                "tactile_taxels": tax_arr,
                "resultant_wrench": wr_arr,
                "contact_metrics": met_arr,
                "post_release_frames": post_n,
                "truncated_at_max_duration": was_truncated,
                "pre_contact_qc": pre_qc,
            }

        # Idle frame: keep rolling pre-contact QC buffer fresh
        self._pre_ring.append(frame)
        return "idle", None


# ---------------------------------------------------------------------------
# Main Runner (`paxini-grip compare-models`)
# ---------------------------------------------------------------------------


def run_four_model_compare(
    *,
    ports: Optional[List[str]] = None,
    baud: int = 921600,
    calibrate: bool = False,
    auto_tare: bool = True,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    sensor_part: Optional[str] = None,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
    pinch_mode: str = "auto",
    eval_dir: Path = DEFAULT_EVAL_DIR,
    session_id: Optional[str] = None,
    manifest_json: Optional[Path] = None,
    selected_models: Optional[Sequence[str]] = None,
    replay_paths: Optional[Sequence[Path]] = None,
    replay_limit: Optional[int] = None,
    replay_view: str = "full",
    split_manifest_path: Optional[Path] = DEFAULT_SPLIT_MANIFEST_PATH,
    expected_split_sha256: Optional[str] = EXPECTED_SPLIT_SHA256,
    save_rrd: Optional[Path] = None,
    headless: bool = False,
    spawn: bool = False,
    no_viewer: bool = False,
    hw_lock_path: Path = DEFAULT_HW_OWNER_LOCK_PATH,
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """Run the 4-model frozen side-by-side comparison in live hardware mode or deterministic ``--replay`` mode."""
    # 1. Verify all frozen models BEFORE touching hardware or opening Rerun
    specs = load_manifest_specs(manifest_json, selected_model_ids=selected_models)
    loaded_models = verify_and_load_model_manifest(specs)
    model_ids = [lm.record.model_id for lm in loaded_models]

    print("\n" + "=" * 124)
    print("PAXINI GRIP — 4-MODEL FROZEN SIDE-BY-SIDE COMPARISON (EVALUATION ONLY — NOT PROMOTED)")
    print("CAVEAT: Finetuned candidates (B', C', E') include 358/475 Gen 5 pre-cutoff overlap & n=0 real 2F training data.")
    print("LABEL : Sidecar holdout_accuracy is independent_val Sim-2F (NOT locked untouched_final_holdout).")
    print("TARE  : Worker-parity window (contact + 0.15s tail) with RAW untared taxels/wrench + tared metrics (pre-contact ring = QC only).")
    print("GATES : Gen5_Prod uses per-class bread envelopes; B'/C'/E' use global OOD + confidence/margin.")
    print("ONLINE ADAPTATION: DISABLED (all weights read-only; zero mutations to models/state/calibration)")
    print("=" * 124)
    print(format_manifest_table_text(loaded_models))
    print("=" * 124 + "\n")

    is_replay = bool(replay_paths)
    resolved_session_id = session_id or datetime.now(timezone.utc).strftime("session_%Y%m%d_%H%M%S_%f")

    # 2. Hardware contention guard + atomic lock acquisition (live mode only — BEFORE opening any serial port!)
    resolved_ports: List[str] = []
    hw_lock: Optional[HardwareOwnerLock] = None
    if not is_replay:
        resolved_ports = check_hardware_contention(ports, lock_path=hw_lock_path)
        hw_lock = HardwareOwnerLock(lock_path=hw_lock_path, ports=resolved_ports).acquire()

    rr_logger: Optional[FourModelRerunLogger] = None
    episode_results: List[Dict[str, Any]] = []

    try:
        # 3. Pre-load replay episodes (with fail-closed holdout guard) BEFORE creating session directory
        replay_eps: List[RawCapturedPinch] = []
        if is_replay:
            replay_eps = load_replay_episodes(
                [Path(p) for p in (replay_paths or ())],
                split_manifest_path=split_manifest_path,
                expected_split_sha256=expected_split_sha256,
                replay_limit=replay_limit,
                replay_view=replay_view,
            )

        metrics = FourModelSessionMetrics(model_ids)
        store = EvaluationSessionStore(
            eval_dir=Path(eval_dir),
            session_id=resolved_session_id,
            mode=("replay" if is_replay else "live_hardware"),
            loaded_models=loaded_models,
            extra_session_meta={
                "replay_view": replay_view if is_replay else "live",
                "min_confidence": float(min_confidence),
                "min_margin_pp": float(min_margin_pp),
                "save_rrd": (str(save_rrd) if save_rrd is not None else None),
            },
        )
        rr_logger = FourModelRerunLogger(
            model_ids=model_ids,
            loaded_models=loaded_models,
            save_rrd=save_rrd,
            headless=headless,
            spawn=spawn,
            no_viewer=no_viewer,
        )

        if is_replay:
            print(f"[REPLAY] Loaded {len(replay_eps)} verified recording(s) (view={replay_view}; holdout guard active).")
            for idx, pinch in enumerate(replay_eps, start=1):
                evals = evaluate_pinch_across_models(
                    pinch,
                    loaded_models,
                    min_confidence=min_confidence,
                    min_margin_pp=min_margin_pp,
                )
                gt = pinch.ground_truth_label
                pmode = _infer_pinch_mode(pinch.active_finger_names, gt, override=pinch_mode)
                metrics.record_pinch(evals, gt)
                ep_id, npz_p, meta_p = store.save_episode(
                    pinch,
                    evals,
                    ground_truth_label=gt,
                    pinch_mode=pmode,
                    metrics_summary=metrics.summary_dict(),
                )
                rr_logger.log_pinch(
                    pinch_index=idx,
                    episode_id=ep_id,
                    pinch=pinch,
                    evaluations=evals,
                    ground_truth=gt,
                    pinch_mode=pmode,
                    eval_dir=store.session_dir,
                    metrics=metrics,
                )
                print(format_terminal_comparison_table(evals, model_ids, pinch_index=idx))
                print(f"  Ground truth: {gt or 'UNLABELED'} | Saved: {npz_p}")
                episode_results.append(
                    {
                        "episode_id": ep_id,
                        "npz_path": str(npz_p),
                        "meta_path": str(meta_p),
                        "ground_truth_label": gt,
                        "raw_tactile_sha256": pinch.raw_tactile_sha256(),
                        "model_outputs": {mid: ev.to_audit_dict() for mid, ev in evals.items()},
                    }
                )
        else:
            # Live GEN4 hardware capture loop (reuses _open_boards -> stream_auto_push_resilient)
            workers = []
            try:
                workers, finger_specs, finger_binding, n_pts_by_name = _open_boards(resolved_ports, baud, calibrate)
                coords_by_name: Dict[str, np.ndarray] = {}
                for name, _ in finger_specs:
                    coords, part_lbl = resolve_surface_coords(n_pts_by_name[name], sensor_part)
                    coords_by_name[name] = coords
                    _ = compute_dome_normals(coords)
                    print(f"  - {name}: {n_pts_by_name[name]} pts -> {part_lbl}")

                all_names = [n for n, _ in finger_specs]
                tare_tracker = AutoTareTracker(all_names, enabled=auto_tare, tare_during_contact=False)
                metrics_by_name: Dict[str, Dict[str, float]] = {}
                for name, _ in finger_specs:
                    zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
                    metrics_by_name[name] = compute_contact_metrics(
                        coords_by_name[name], 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name]
                    )

                print(
                    f"\n[LIVE] Ready on {len(all_names)} fingertip(s): {', '.join(all_names)}.\n"
                    f"       Hardware lock acquired: {hw_lock_path}\n"
                    f"       Eval recordings dir   : {store.session_dir}\n"
                    "       Squeeze & release any bread or non-bread object (predictions held BLIND until labeled)."
                )

                capture_buf = LivePinchCaptureBuffer(
                    all_names,
                    pre_contact_frames=16,
                    release_debounce_s=0.15,
                    max_contact_s=4.5,
                    hold_abort_s=5.5,
                )
                awaiting_full_release = False
                full_release_since: Optional[float] = None
                was_active: Dict[str, bool] = {n: False for n in all_names}
                last_seqs = [-1] * len(workers)
                t0 = time.monotonic()
                pinch_idx = 0

                while True:
                    snaps = [w.snapshot() for w in workers]
                    if all(s[0] == prev for s, prev in zip(snaps, last_seqs)):
                        time.sleep(0.004)
                        continue
                    last_seqs = [s[0] for s in snaps]
                    t_now = time.monotonic() - t0

                    currently_active: List[str] = []
                    row_raw_tax: List[List[Tuple[int, int, int]]] = []
                    row_raw_wr: List[Tuple[float, float, float]] = []
                    row_tared_met: List[Tuple[float, float, float]] = []

                    for name, _ in finger_specs:
                        w, raw_mod = finger_binding[name]
                        _, forces, dist = snaps[w.board_idx]
                        rfx, rfy, rfz = forces.get(raw_mod, (0.0, 0.0, 0.0))
                        pts = dist.get(raw_mod, [])
                        # AutoTareTracker is used ONLY for contact detection & tared contact_metrics;
                        # raw untared taxels & raw untared wrench are preserved verbatim!
                        fx, fy, fz = tare_tracker.apply(
                            name,
                            rfx,
                            rfy,
                            rfz,
                            t_now,
                            in_contact=(
                                capture_buf.in_contact
                                or capture_buf.hold_aborted
                                or awaiting_full_release
                                or was_active[name]
                            ),
                        )
                        is_active = is_fingertip_contact(
                            fz,
                            pts,
                            threshold_n=threshold_n,
                            threshold_lsb=threshold_lsb,
                            holding=was_active[name],
                            relaxed=False,
                        )
                        if is_active:
                            currently_active.append(name)
                        m = compute_contact_metrics(
                            coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name]
                        )
                        metrics_by_name[name] = m
                        was_active[name] = is_active

                        row_raw_tax.append([(int(p[0]), int(p[1]), int(p[2])) for p in pts])
                        row_raw_wr.append((float(rfx), float(rfy), float(rfz)))
                        row_tared_met.append((float(m["area_mm2"]), float(m["peak_kpa"]), float(m["shear_n"])))

                    # Wait for full hand release after operator labeling before re-arming next pinch
                    if awaiting_full_release:
                        if currently_active:
                            full_release_since = None
                        else:
                            if full_release_since is None:
                                full_release_since = t_now
                            elif (t_now - full_release_since) >= 0.12:
                                awaiting_full_release = False
                                full_release_since = None
                                capture_buf.reset_for_next_pinch()
                                print("  [ARMED] Fingers released — ready for next pinch.", flush=True)
                        continue

                    buf_status, completed = capture_buf.push_frame(
                        t_now=t_now,
                        raw_taxels=row_raw_tax,
                        raw_wrench=row_raw_wr,
                        tared_metrics=row_tared_met,
                        any_contact=bool(currently_active),
                    )
                    if buf_status == "aborted_hold":
                        print("\n  [ABORT] Contact held >= 5.5 s — release all fingers before retrying.", flush=True)
                        continue
                    if buf_status == "released_after_abort":
                        print("  [READY] Hand released — ready for next pinch.", flush=True)
                        continue
                    if buf_status != "completed" or completed is None:
                        continue

                    ts_arr = completed["timestamps_s"]
                    tax_arr = completed["tactile_taxels"]
                    wr_arr = completed["resultant_wrench"]
                    met_arr = completed["contact_metrics"]

                    ep_check = extract_episode_tensors(
                        ts_arr, tax_arr, wr_arr, met_arr, finger_names=all_names
                    )
                    guard = evaluate_bag_entry_guard(
                        ep_check,
                        min_duration_s=0.28,
                        min_peak_fz_n=max(0.60, threshold_n),
                        min_active_taxels=2,
                        min_active_fingers=1,
                        action_type="squeeze",
                    )
                    if not guard.accepted:
                        print(f"  [BAG GUARD] Ignored brush: {guard.reason}", flush=True)
                        continue

                    faults = tuple(sorted({f for w in workers for f in w.snapshot_faults()}))
                    sh = _compute_sensor_health_from_arrays(
                        ts_arr, tax_arr, wr_arr, all_names, met_arr, sensor_faults=faults
                    )
                    pinch_idx += 1
                    pinch = RawCapturedPinch(
                        timestamps_s=ts_arr,
                        tactile_taxels=tax_arr,
                        resultant_wrench=wr_arr,
                        contact_metrics=met_arr,
                        finger_names=tuple(all_names),
                        pinch_mode=_infer_pinch_mode(all_names, None, override=pinch_mode),
                        tare_metadata={
                            "status": (
                                "worker_parity_contact_plus_release_tail_raw_arrays_plus_tared_metrics"
                                if auto_tare
                                else "worker_parity_contact_plus_release_tail_raw_arrays_no_auto_tare"
                            ),
                            "auto_tare_enabled": bool(auto_tare),
                            "calibrated_at_start": bool(calibrate),
                            "raw_arrays_untared": True,
                            "contact_metrics_tared": bool(auto_tare),
                            "window_contract": "contact_plus_0.15s_release_tail",
                            "post_release_frames": int(completed["post_release_frames"]),
                            "truncated_at_max_duration": bool(completed["truncated_at_max_duration"]),
                            "pre_contact_qc": dict(completed["pre_contact_qc"]),
                        },
                        sensor_health=sh,
                        source_metadata={"live_ports": list(resolved_ports), "baud": int(baud)},
                    )
                    rec, should_quit = process_live_pinch_blind_then_reveal(
                        pinch_index=pinch_idx,
                        pinch=pinch,
                        loaded_models=loaded_models,
                        model_ids=model_ids,
                        metrics=metrics,
                        store=store,
                        rr_logger=rr_logger,
                        min_confidence=min_confidence,
                        min_margin_pp=min_margin_pp,
                        pinch_mode_override=pinch_mode,
                        input_fn=input_fn,
                    )
                    episode_results.append(rec)
                    if should_quit:
                        break
                    # Drain stale buffered frames & require full hand release before arming next pinch
                    last_seqs = [w.snapshot()[0] for w in workers]
                    awaiting_full_release = True
                    full_release_since = None
            except KeyboardInterrupt:
                print("\n[LIVE] Stopped cleanly by operator.")
            finally:
                for w in workers:
                    try:
                        w.close()
                    except Exception:
                        pass
    finally:
        if rr_logger is not None:
            rr_logger.close()
        if hw_lock is not None:
            hw_lock.release()

    return {
        "session_id": store.session_id,
        "session_dir": str(store.session_dir),
        "session_manifest": str(store.manifest_path),
        "save_rrd": (str(save_rrd) if save_rrd is not None else None),
        "models": [lm.record.to_dict() for lm in loaded_models],
        "metrics_summary": metrics.summary_dict(),
        "episodes": episode_results,
    }
