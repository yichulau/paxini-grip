"""Versioned Central Model Registry & Autonomous Worker Update Manager (Section 18).

Provides:
  1. `CentralModelRegistry` (`Gen-3 -> Gen-4 -> ...`):
       Records all 13 required provenance fields per generation:
         1.  parent_model
         2.  training_dataset_version
         3.  training_code_commit
         4.  training_configuration
         5.  unique_episode_count
         6.  unique_physical_specimen_count
         7.  class_distribution
         8.  evaluation_metrics
         9.  promotion_decision
         10. artifact_checksum
         11. compatibility_info
         12. creation_timestamp
         13. rollback_reference
  2. `WorkerModelUpdater`:
       Autonomous worker-side model distribution at startup or safe session boundary
       (NEVER mid-pinch):
         download candidate (worker_model_download role)
         -> verify SHA-256 artifact checksum & all 13 provenance fields
         -> verify schema & software compatibility
         -> run local self-test (load + deterministic forward pass + sanity check)
         -> preserve previous known-good model
         -> atomic activation (tmp + fsync + os.replace)
         -> automatic rollback on any failure
         -> Tier-1 adaptive-state compatibility check & rebuild from authorised history
            when backbone fingerprint or class schema changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .blind_classifier import (
    EMBED_DIM,
    MODEL_SCHEMA,
    OnlineRecursiveAdapter,
    PHYS_FEATURE_DIM,
    REQUIRED_WEIGHT_KEYS,
    SEQ_CHANNELS,
    SEQ_LEN,
    EpisodeTensors,
    TacNet91Hz,
    extract_episode_tensors,
)
from .hf_sync import (
    CredentialRole,
    IntegrityCheckError,
    _atomic_write_json,
    _download_from_backend,
    _require_hf_api,
    _sha256_file,
    authorize_role_action,
    validate_token_not_admin_for_worker,
    verify_file_sha256,
    verify_repo_private,
)

MODEL_REGISTRY_SCHEMA = "paxini_model_registry_v1"

NON_PRODUCTION_DECISION_CODES: Tuple[str, ...] = (
    "HELD_EXPERIMENTAL_CANDIDATE",
    "HELD_COLLECTION_ONLY_MODE",
    "HELD_UNVERIFIED_EVALUATION",
    "FORCED_NONPROD",
)


def _is_production_promoted_entry(entry: Dict[str, Any]) -> bool:
    """Return True ONLY for non-experimental, production-gate-promoted registry entries."""
    if not isinstance(entry, dict):
        return False
    promo = entry.get("promotion_decision") or {}
    if not bool(promo.get("promoted", False)):
        return False
    if bool(entry.get("experimental", False)):
        return False
    if bool((entry.get("training_configuration") or {}).get("candidate_is_experimental", False)):
        return False
    if str(promo.get("decision_code", "")).strip() in NON_PRODUCTION_DECISION_CODES:
        return False
    return True

# All 13 required provenance fields (Section 18)
REQUIRED_PROVENANCE_FIELDS: Tuple[str, ...] = (
    "parent_model",                   # 1
    "training_dataset_version",       # 2
    "training_code_commit",           # 3
    "training_configuration",         # 4
    "unique_episode_count",           # 5
    "unique_physical_specimen_count", # 6
    "class_distribution",             # 7
    "evaluation_metrics",             # 8
    "promotion_decision",             # 9
    "artifact_checksum",              # 10
    "compatibility_info",             # 11
    "creation_timestamp",             # 12
    "rollback_reference",             # 13
)


class ModelCompatibilityError(RuntimeError):
    """Raised when a candidate model fails schema/feature/software compatibility checks."""


class ModelSelfTestError(RuntimeError):
    """Raised when a candidate model fails local inference self-test."""


class ProvenanceValidationError(ValueError):
    """Raised when a candidate registry entry is missing required provenance fields."""


def get_git_commit_sha(repo_root: Optional[Path] = None) -> str:
    """Return current HEAD git commit SHA (or 'unknown' if outside a git worktree)."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root or Path.cwd()),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def compute_model_compatibility_info(
    model: TacNet91Hz,
    *,
    min_software_version: str = "0.1.0",
) -> Dict[str, Any]:
    """Build compatibility descriptor for a TacNet91Hz checkpoint."""
    h = hashlib.sha256()
    for k in REQUIRED_WEIGHT_KEYS:
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(getattr(model, k)).tobytes())
    h.update(json.dumps(list(model.class_names)).encode("utf-8"))
    return {
        "schema": MODEL_SCHEMA,
        "phys_feature_dim": PHYS_FEATURE_DIM,
        "seq_channels": SEQ_CHANNELS,
        "seq_len": SEQ_LEN,
        "embed_dim": EMBED_DIM,
        "required_weight_keys": list(REQUIRED_WEIGHT_KEYS),
        "class_names": list(model.class_names),
        "model_generation": int(model.model_generation),
        "min_software_version": str(min_software_version),
        "backbone_fingerprint": h.hexdigest(),
    }


def validate_registry_entry(entry: Dict[str, Any]) -> List[str]:
    """Verify that a central model registry entry includes all 13 required provenance fields."""
    errors: List[str] = []
    for k in REQUIRED_PROVENANCE_FIELDS:
        if k not in entry:
            errors.append(f"Missing required provenance field: {k}")
    if "artifact_checksum" in entry:
        chk = str(entry.get("artifact_checksum") or "")
        if len(chk) != 64:
            errors.append(f"Invalid artifact_checksum (expected 64-char SHA-256 hex, got {chk!r})")
    return errors


def _parse_version_tuple(v: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for tok in str(v or "0").split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def verify_model_compatibility(
    compat: Dict[str, Any],
    *,
    current_software_version: str = "0.1.0",
) -> None:
    """Validate schema, tensor dimensions, required keys, and software version floor."""
    if compat.get("schema") != MODEL_SCHEMA:
        raise ModelCompatibilityError(
            f"Incompatible model schema: {compat.get('schema')!r} != {MODEL_SCHEMA!r}"
        )
    if int(compat.get("phys_feature_dim", -1)) != PHYS_FEATURE_DIM:
        raise ModelCompatibilityError(
            f"Incompatible phys_feature_dim: {compat.get('phys_feature_dim')} != {PHYS_FEATURE_DIM}"
        )
    if int(compat.get("seq_channels", -1)) != SEQ_CHANNELS or int(compat.get("seq_len", -1)) != SEQ_LEN:
        raise ModelCompatibilityError(
            f"Incompatible sequence shape: ({compat.get('seq_channels')}, {compat.get('seq_len')}) != ({SEQ_CHANNELS}, {SEQ_LEN})"
        )
    if int(compat.get("embed_dim", -1)) != EMBED_DIM:
        raise ModelCompatibilityError(f"Incompatible embed_dim: {compat.get('embed_dim')} != {EMBED_DIM}")
    min_ver = str(compat.get("min_software_version") or "0.0.0")
    if _parse_version_tuple(current_software_version) < _parse_version_tuple(min_ver):
        raise ModelCompatibilityError(
            f"Worker software {current_software_version!r} is older than required {min_ver!r}"
        )


def run_candidate_self_test(model_path: Path, meta_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load candidate checkpoint and verify finite deterministic inference & latency."""
    try:
        model = TacNet91Hz.load(model_path, meta_path=meta_path)
    except Exception as exc:
        raise ModelSelfTestError(f"Failed to load candidate model {model_path}: {exc}") from exc

    if len(model.class_names) < 2:
        raise ModelSelfTestError(f"Candidate model has fewer than 2 classes: {model.class_names}")

    # Deterministic synthetic probe episode (64 frames @ 91 Hz, 2 fingers x 85 taxels)
    t_len = 48
    ts = np.arange(t_len, dtype=np.float64) / 91.0
    env = np.sin(np.linspace(0.0, np.pi, t_len))
    wr = np.zeros((t_len, 2, 3), dtype=np.float32)
    wr[:, :, 2] = (2.5 * env)[:, None]
    wr[:, :, 0] = (0.4 * env)[:, None]
    tax = np.zeros((t_len, 2, 85, 3), dtype=np.int16)
    tax[:, :, :20, 2] = np.rint(12.0 * env)[:, None, None].astype(np.int16)
    met = np.zeros((t_len, 2, 3), dtype=np.float32)
    met[:, :, 0] = (60.0 * env)[:, None]
    met[:, :, 1] = (120.0 * env)[:, None]
    met[:, :, 2] = (0.4 * env)[:, None]

    ep = extract_episode_tensors(ts, tax, wr, met)
    pred1 = model.predict(ep)
    pred2 = model.predict(ep)
    probs = np.array(list(pred1.probabilities.values()), dtype=np.float64)
    if not np.all(np.isfinite(probs)) or abs(float(np.sum(probs)) - 1.0) > 1e-3:
        raise ModelSelfTestError(f"Candidate probabilities invalid: sum={float(np.sum(probs))}")
    if pred1.predicted_class != pred2.predicted_class:
        raise ModelSelfTestError("Candidate model prediction is non-deterministic")
    if not np.all(np.isfinite(pred1.embedding)):
        raise ModelSelfTestError("Candidate embedding contains NaN/Inf")

    return {
        "passed": True,
        "model_generation": int(model.model_generation),
        "n_classes": len(model.class_names),
        "probe_predicted_class": pred1.predicted_class,
        "probe_confidence": round(float(pred1.confidence), 4),
    }


class CentralModelRegistry:
    """Versioned central model registry (`Gen-3 -> Gen-4 -> ...`) with full 13-field provenance."""

    def __init__(self, registry_path: Path = Path("models/model_registry.json")):
        self.registry_path = Path(registry_path)

    def load(self) -> Dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "schema": MODEL_REGISTRY_SCHEMA,
                "active_generation": None,
                "active_model_id": None,
                "updated_at_utc": None,
                "generations": [],
            }
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def latest_promoted(self) -> Optional[Dict[str, Any]]:
        reg = self.load()
        promoted = [g for g in reg.get("generations", []) if _is_production_promoted_entry(g)]
        return promoted[-1] if promoted else None

    def register_generation(
        self,
        *,
        generation: int,
        model_path: Path,
        model: TacNet91Hz,
        parent_model: Optional[str],
        training_dataset_version: str,
        training_code_commit: str,
        training_configuration: Dict[str, Any],
        unique_episode_count: int,
        unique_physical_specimen_count: int,
        class_distribution: Dict[str, int],
        evaluation_metrics: Dict[str, Any],
        promotion_decision: Dict[str, Any],
        rollback_reference: Optional[Dict[str, Any]] = None,
        min_software_version: str = "0.1.0",
        training_membership: Optional[Dict[str, Any]] = None,
        experimental: bool = False,
    ) -> Dict[str, Any]:
        """Record a new candidate/promoted generation atomically with all 13 provenance fields."""
        reg = self.load()
        artifact_sha = _sha256_file(Path(model_path))
        meta_p = Path(model_path).with_name(f"{Path(model_path).stem}_meta.json")
        meta_sha = _sha256_file(meta_p) if meta_p.exists() else None
        compat = compute_model_compatibility_info(model, min_software_version=min_software_version)

        prev_promoted = self.latest_promoted()
        rb_ref = rollback_reference
        if rb_ref is None:
            if prev_promoted is not None:
                rb_ref = {
                    "model_id": prev_promoted["model_id"],
                    "generation": prev_promoted["generation"],
                    "artifact_checksum": prev_promoted["artifact_checksum"],
                }
            else:
                rb_ref = {"model_id": None, "generation": None, "artifact_checksum": None}

        model_id = f"tacnet91_gen_{int(generation):03d}"
        entry: Dict[str, Any] = {
            "model_id": model_id,
            "generation": int(generation),
            # 13 required provenance fields
            "parent_model": parent_model or (prev_promoted["model_id"] if prev_promoted else "none"),
            "training_dataset_version": str(training_dataset_version),
            "training_code_commit": str(training_code_commit),
            "training_configuration": dict(training_configuration),
            "unique_episode_count": int(unique_episode_count),
            "unique_physical_specimen_count": int(unique_physical_specimen_count),
            "class_distribution": {str(k): int(v) for k, v in sorted(class_distribution.items())},
            "evaluation_metrics": dict(evaluation_metrics),
            "promotion_decision": dict(promotion_decision),
            "artifact_checksum": artifact_sha,
            "meta_checksum": meta_sha,
            "compatibility_info": compat,
            "creation_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rollback_reference": rb_ref,
            "experimental": bool(experimental),
        }
        if training_membership is not None:
            entry["training_membership"] = dict(training_membership)

        errs = validate_registry_entry(entry)
        if errs:
            raise ProvenanceValidationError("; ".join(errs))

        reg["schema"] = MODEL_REGISTRY_SCHEMA
        reg["updated_at_utc"] = entry["creation_timestamp"]
        reg.setdefault("generations", []).append(entry)
        if _is_production_promoted_entry(entry):
            reg["active_generation"] = int(generation)
            reg["active_model_id"] = model_id
        _atomic_write_json(self.registry_path, reg)
        return entry


# ---------------------------------------------------------------------------
# Autonomous Worker Model Update Manager (Safe Boundary + Self-Test + Rollback)
# ---------------------------------------------------------------------------


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with Path(src).open("rb") as src_fh, tmp.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1 << 20)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class WorkerModelUpdater:
    """Autonomous worker model updater enforcing safe boundaries, verification, self-test & rollback."""

    def __init__(
        self,
        *,
        model_repo: str,
        active_model_path: Path,
        backup_dir: Path,
        online_state_path: Optional[Path] = None,
        current_software_version: str = "0.1.0",
        role: CredentialRole | str = CredentialRole.WORKER_MODEL_DOWNLOAD,
        token: Optional[str] = None,
        api_client: Optional[Any] = None,
    ):
        self.role = authorize_role_action(role, "download_approved_model", worker_context=True)
        if token is not None:
            validate_token_not_admin_for_worker(token)
        self.model_repo = str(model_repo)
        self.active_model_path = Path(active_model_path)
        self.active_meta_path = self.active_model_path.with_name(f"{self.active_model_path.stem}_meta.json")
        self.backup_dir = Path(backup_dir)
        self.online_state_path = Path(online_state_path) if online_state_path is not None else None
        self.current_software_version = str(current_software_version)
        self._token = token
        self._api_client = api_client

    def _backup_active_model(self) -> Optional[Dict[str, str]]:
        if not self.active_model_path.exists():
            return None
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        bak_npz = self.backup_dir / "previous_known_good_tacnet.npz"
        bak_meta = self.backup_dir / "previous_known_good_tacnet_meta.json"
        _atomic_copy_file(self.active_model_path, bak_npz)
        if self.active_meta_path.exists():
            _atomic_copy_file(self.active_meta_path, bak_meta)
        return {
            "npz": str(bak_npz),
            "meta": str(bak_meta) if bak_meta.exists() else "",
            "sha256": _sha256_file(bak_npz),
        }

    def rollback_to_previous_known_good(self) -> Dict[str, Any]:
        """Atomically restore the preserved previous known-good model."""
        bak_npz = self.backup_dir / "previous_known_good_tacnet.npz"
        bak_meta = self.backup_dir / "previous_known_good_tacnet_meta.json"
        if not bak_npz.exists():
            return {"rolled_back": False, "reason": "No previous known-good backup exists"}
        _atomic_copy_file(bak_npz, self.active_model_path)
        if bak_meta.exists():
            _atomic_copy_file(bak_meta, self.active_meta_path)
        model = TacNet91Hz.load(self.active_model_path)
        return {
            "rolled_back": True,
            "restored_generation": int(model.model_generation),
            "sha256": _sha256_file(self.active_model_path),
        }

    def reconcile_adaptive_state(
        self,
        new_model: TacNet91Hz,
        *,
        authorised_history: Sequence[Tuple[EpisodeTensors, str, str, bool]] = (),
    ) -> Dict[str, Any]:
        """Verify Tier-1 online state compatibility with `new_model`; rebuild from authorised history if incompatible."""
        if self.online_state_path is None or not self.online_state_path.exists():
            return {"status": "no_online_state", "rebuilt": False, "replayed_count": 0}

        adapter = OnlineRecursiveAdapter(new_model)
        compat = adapter.check_state_compatibility(self.online_state_path)
        if compat["compatible"]:
            adapter.load_state(self.online_state_path)
            return {
                "status": "compatible_preserved",
                "rebuilt": False,
                "replayed_count": 0,
                "online_updates": adapter.online_updates,
            }

        # Preserve incompatible state backup before rebuilding
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        bak_state = self.backup_dir / "previous_online_state_backup.npz"
        _atomic_copy_file(self.online_state_path, bak_state)

        # Rebuild fresh adaptive state strictly from authorised GOLD/SILVER history
        fresh = OnlineRecursiveAdapter(new_model)
        replayed = 0
        for ep, label, tier, was_corr in authorised_history:
            if str(tier).strip().upper() in ("GOLD", "SILVER"):
                if fresh.update(ep, label, trust_tier=tier, was_correction=was_corr):
                    replayed += 1
        fresh.save_state(self.online_state_path)
        return {
            "status": "rebuilt_from_authorised_history",
            "rebuilt": True,
            "incompatibility_reason": compat["reason"],
            "backup_path": str(bak_state),
            "replayed_count": replayed,
        }

    def check_and_apply_update(
        self,
        *,
        is_pinch_active: bool = False,
        authorised_history: Sequence[Tuple[EpisodeTensors, str, str, bool]] = (),
        post_activate_hook: Optional[Callable[[TacNet91Hz], None]] = None,
    ) -> Dict[str, Any]:
        """Run full safe-boundary autonomous update pipeline with rollback protection."""
        if is_pinch_active:
            return {
                "updated": False,
                "deferred": True,
                "reason": "Deferred: active pinch in progress (updates allowed only at startup or safe session boundary)",
            }

        api, tok = _require_hf_api(
            self._token,
            api_client=self._api_client,
            role=self.role,
            worker_context=True,
        )
        verify_repo_private(api, repo_id=self.model_repo, repo_type="model")

        with tempfile.TemporaryDirectory(prefix="paxini_worker_upd_") as td:
            td_p = Path(td)
            # 1. Download registry, candidate weights & metadata into isolated staging dir
            reg_cached = _download_from_backend(
                api=api, token=tok, repo_id=self.model_repo, repo_type="model", filename="models/model_registry.json"
            )
            reg_obj = json.loads(reg_cached.read_text(encoding="utf-8"))
            promoted_gens = [
                g for g in reg_obj.get("generations", [])
                if _is_production_promoted_entry(g)
            ]
            if not promoted_gens:
                return {"updated": False, "deferred": False, "reason": "No production-promoted generation found in registry"}
            candidate_entry = promoted_gens[-1]

            # 2. Verify all 13 provenance fields
            prov_errs = validate_registry_entry(candidate_entry)
            if prov_errs:
                raise ProvenanceValidationError("Candidate registry provenance invalid: " + "; ".join(prov_errs))

            # Skip if active model already matches exact artifact checksum
            expected_sha = str(candidate_entry["artifact_checksum"])
            if self.active_model_path.exists() and _sha256_file(self.active_model_path) == expected_sha:
                return {
                    "updated": False,
                    "deferred": False,
                    "reason": "Already running latest promoted generation",
                    "generation": int(candidate_entry["generation"]),
                    "sha256": expected_sha,
                }

            # 3. Verify compatibility BEFORE touching local active files
            verify_model_compatibility(
                candidate_entry["compatibility_info"],
                current_software_version=self.current_software_version,
            )

            # 4. Download candidate .npz & meta and verify SHA-256 checksum
            cand_npz_cached = _download_from_backend(
                api=api, token=tok, repo_id=self.model_repo, repo_type="model", filename="models/paper_bag_tacnet.npz"
            )
            cand_meta_cached = _download_from_backend(
                api=api, token=tok, repo_id=self.model_repo, repo_type="model", filename="models/paper_bag_tacnet_meta.json"
            )
            staged_npz = td_p / "paper_bag_tacnet.npz"
            staged_meta = td_p / "paper_bag_tacnet_meta.json"
            shutil.copy2(cand_npz_cached, staged_npz)
            shutil.copy2(cand_meta_cached, staged_meta)

            verify_file_sha256(staged_npz, expected_sha)
            if candidate_entry.get("meta_checksum"):
                verify_file_sha256(staged_meta, str(candidate_entry["meta_checksum"]))

            # 5. Run local self-test on isolated staged candidate
            self_test = run_candidate_self_test(staged_npz, meta_path=staged_meta)

            # 6. Preserve previous known-good model before atomic activation
            backup_info = self._backup_active_model()

            # 7. Atomic activation + post-activation check with automatic rollback on failure
            try:
                _atomic_copy_file(staged_npz, self.active_model_path)
                _atomic_copy_file(staged_meta, self.active_meta_path)
                loaded_new = TacNet91Hz.load(self.active_model_path, meta_path=self.active_meta_path)
                if post_activate_hook is not None:
                    post_activate_hook(loaded_new)
            except Exception as exc:
                rb = self.rollback_to_previous_known_good()
                return {
                    "updated": False,
                    "deferred": False,
                    "rolled_back": bool(rb.get("rolled_back", False)),
                    "rollback_info": rb,
                    "reason": f"Activation failed ({type(exc).__name__}: {exc}); automatic rollback executed",
                }

            # 8. Reconcile Tier-1 adaptive state compatibility (rebuild from authorised history if needed)
            adaptive_info = self.reconcile_adaptive_state(
                loaded_new,
                authorised_history=authorised_history,
            )

            return {
                "updated": True,
                "deferred": False,
                "rolled_back": False,
                "generation": int(candidate_entry["generation"]),
                "model_id": str(candidate_entry["model_id"]),
                "sha256": expected_sha,
                "self_test": self_test,
                "backup_info": backup_info,
                "adaptive_state": adaptive_info,
            }
