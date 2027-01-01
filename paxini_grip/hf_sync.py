"""Hugging Face Hub Sync Bridge, Credential Separation & Durable Queue (Section 15).

Connects factory-worker workstations (PaXini GEN4 gloves + optional webcam) to a central
continuous-training server using Hugging Face repositories:

- Public Dataset repo (`YiChuLau/paxini-paper-bag-tactile-91hz` / `PAXINI_HF_DATASET_REPO`)
  for shift uploads under `shifts/<date>/<shift_id>.zip` (never modifying baseline files)
- Optional Private Model repo (`YiChuLau/paxini-factory-model` / `PAXINI_HF_MODEL_REPO`)

Hardening guarantees:
  1. **Repo Access & Privacy Gate (`verify_repo_private`)**: verifies ``repo_info`` exists
     and enforces ``repo_info.private is True`` for all model repos and non-allowlisted
     dataset repos; allows the configured public dataset repo
     (`YiChuLau/paxini-paper-bag-tactile-91hz` or `PAXINI_HF_ALLOW_PUBLIC_DATASET=1`)
     for dataset sync while keeping SHA-256 integrity checks and protected-path guards.
  2. **Role & Credential Separation (`CredentialRole`)**:
       - ``worker_upload``          : upload shift/episode data ONLY (never publish models)
       - ``worker_model_download``  : download approved models ONLY (never upload or publish)
       - ``central_training``       : read shift datasets & models for training (tokenless for public dataset)
       - ``model_publication``      : publish promoted models & registry entries (always private + token)
       - ``admin``                  : repo bootstrap ONLY — strictly rejected in worker contexts
  3. **Incremental Shift-Time Sync (`IncrementalSyncManager`)**:
       - Durable on-disk pending upload queue (`sync_queue.json`, atomic write + `fsync`)
       - Automatic retry with exponential backoff
       - SHA-256 checksum integrity verification on upload & download/ingestion
       - Idempotent ingestion & duplicate prevention by both `episode_id` and `content_sha256`
       - Interrupted upload recovery (resumes items left in `uploading` state after crash)
       - Local storage capacity monitoring (`check_storage_capacity`)
       - Full offline operation & non-deletion guard (NEVER delete the only existing copy)

Security:
  Tokens are read exclusively from environment variables or local gitignored `.env`
  — never hardcoded in code, manifests, or logs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import zipfile

from .vision_vlm import _read_dotenv

# Disable XetHub (cas-server.xethub.hf.co) by default so factory worker uploads use
# standard HTTPS directly to huggingface.co instead of stalling on xethub.hf.co.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

DEFAULT_ENV_MODEL_REPO = "PAXINI_HF_MODEL_REPO"
DEFAULT_ENV_DATASET_REPO = "PAXINI_HF_DATASET_REPO"
DEFAULT_ENV_ALLOW_PUBLIC_DATASET = "PAXINI_HF_ALLOW_PUBLIC_DATASET"
DEFAULT_FACTORY_MODEL_REPO = "YiChuLau/paxini-factory-model"
DEFAULT_PUBLIC_DATASET_REPO = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_FACTORY_DATASET_REPO = DEFAULT_PUBLIC_DATASET_REPO

PUBLIC_DATASET_ALLOWLIST: frozenset[str] = frozenset({
    DEFAULT_PUBLIC_DATASET_REPO.lower(),
})

# Baseline & repo-root assets in the shared public dataset that shift sync MUST NEVER touch.
PROTECTED_DATASET_ROOT_PREFIXES: Tuple[str, ...] = (
    "data/",
    "seed/",
    "models/",
)
PROTECTED_DATASET_FILENAMES: frozenset[str] = frozenset({
    "paper_bag_joint_391.zip",
    "readme.md",
    ".gitattributes",
})
_SAFE_SHIFT_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


class RepoPrivacyError(PermissionError):
    """Raised when a target HF repository is public or its privacy cannot be verified."""


class CredentialPermissionError(PermissionError):
    """Raised when a credential role attempts an unauthorised operation or admin token is used on a worker."""


class IntegrityCheckError(RuntimeError):
    """Raised when SHA-256 checksum verification fails on upload or download."""


class CredentialRole(str, Enum):
    """Strict least-privilege roles for factory continuous learning."""

    WORKER_UPLOAD = "worker_upload"
    WORKER_MODEL_DOWNLOAD = "worker_model_download"
    CENTRAL_TRAINING = "central_training"
    MODEL_PUBLICATION = "model_publication"
    ADMIN = "admin"


WORKER_ROLES: frozenset[CredentialRole] = frozenset({
    CredentialRole.WORKER_UPLOAD,
    CredentialRole.WORKER_MODEL_DOWNLOAD,
})

# Explicit permission matrix: action -> permitted roles
ROLE_PERMISSIONS: Dict[str, frozenset[CredentialRole]] = {
    "upload_shift_data": frozenset({CredentialRole.WORKER_UPLOAD}),
    "download_approved_model": frozenset({
        CredentialRole.WORKER_MODEL_DOWNLOAD,
        CredentialRole.CENTRAL_TRAINING,
        CredentialRole.MODEL_PUBLICATION,
    }),
    "download_shift_data": frozenset({CredentialRole.CENTRAL_TRAINING}),
    "publish_central_model": frozenset({CredentialRole.MODEL_PUBLICATION}),
    "bootstrap_repos": frozenset({CredentialRole.ADMIN}),
}

ROLE_TOKEN_ENV_VARS: Dict[CredentialRole, Tuple[str, ...]] = {
    CredentialRole.WORKER_UPLOAD: ("PAXINI_HF_WORKER_UPLOAD_TOKEN", "HF_WORKER_UPLOAD_TOKEN"),
    CredentialRole.WORKER_MODEL_DOWNLOAD: ("PAXINI_HF_WORKER_DOWNLOAD_TOKEN", "HF_WORKER_DOWNLOAD_TOKEN"),
    CredentialRole.CENTRAL_TRAINING: ("PAXINI_HF_CENTRAL_TRAINING_TOKEN", "HF_CENTRAL_TRAINING_TOKEN"),
    CredentialRole.MODEL_PUBLICATION: ("PAXINI_HF_MODEL_PUBLISH_TOKEN", "HF_MODEL_PUBLISH_TOKEN"),
    CredentialRole.ADMIN: ("PAXINI_HF_ADMIN_TOKEN", "HF_ADMIN_TOKEN"),
}

ADMIN_TOKEN_ENV_VARS: Tuple[str, ...] = (
    "PAXINI_HF_ADMIN_TOKEN",
    "HF_ADMIN_TOKEN",
    "PAXINI_HF_MASTER_TOKEN",
    "HF_MASTER_TOKEN",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _coerce_role(role: CredentialRole | str) -> CredentialRole:
    if isinstance(role, CredentialRole):
        return role
    raw = str(role or "").strip().lower()
    for member in CredentialRole:
        if member.value == raw:
            return member
    raise CredentialPermissionError(
        f"Unknown credential role {role!r}. Valid roles: {[r.value for r in CredentialRole]}"
    )


def authorize_role_action(
    role: CredentialRole | str,
    action: str,
    *,
    worker_context: bool = False,
) -> CredentialRole:
    """Enforce strict role-based permission separation (fail-closed)."""
    resolved = _coerce_role(role)
    if worker_context:
        if resolved == CredentialRole.ADMIN:
            raise CredentialPermissionError(
                "Admin/master credentials are strictly forbidden in worker contexts."
            )
        if resolved in (CredentialRole.MODEL_PUBLICATION, CredentialRole.CENTRAL_TRAINING):
            raise CredentialPermissionError(
                f"Role {resolved.value!r} is not permitted inside a worker context."
            )
    if action == "publish_central_model" and resolved in WORKER_ROLES:
        raise CredentialPermissionError(
            f"Worker role {resolved.value!r} is strictly forbidden from publishing or overwriting the approved central model."
        )
    allowed = ROLE_PERMISSIONS.get(action, frozenset())
    if resolved not in allowed:
        raise CredentialPermissionError(
            f"Role {resolved.value!r} is not authorised for action {action!r} "
            f"(allowed: {sorted(r.value for r in allowed)})."
        )
    return resolved


def _is_valid_token_value(val: str) -> bool:
    s = str(val or "").strip()
    return bool(s and len(s) >= 10 and not s.lower().startswith(("paste_", "your_")))


PRIVILEGED_SERVER_TOKEN_ENV_VARS: Tuple[str, ...] = (
    "PAXINI_HF_MODEL_PUBLISH_TOKEN",
    "HF_MODEL_PUBLISH_TOKEN",
    "PAXINI_HF_CENTRAL_TRAINING_TOKEN",
    "HF_CENTRAL_TRAINING_TOKEN",
)


def _read_privileged_tokens(repo_root: Optional[Path] = None) -> Set[str]:
    dotenv = _read_dotenv(repo_root)
    privileged: Set[str] = set()
    for name in ADMIN_TOKEN_ENV_VARS + PRIVILEGED_SERVER_TOKEN_ENV_VARS:
        for src in (os.environ, dotenv):
            v = str(src.get(name, "")).strip()
            if _is_valid_token_value(v):
                privileged.add(v)
    return privileged


def validate_token_not_admin_for_worker(
    token: Optional[str],
    *,
    repo_root: Optional[Path] = None,
) -> None:
    """Reject admin/master and privileged server tokens in worker contexts (env + .env)."""
    dotenv = _read_dotenv(repo_root)
    for src_name, raw_role in (
        ("os.environ", os.environ.get("PAXINI_HF_TOKEN_ROLE", "")),
        (".env", dotenv.get("PAXINI_HF_TOKEN_ROLE", "")),
    ):
        env_role = str(raw_role or "").strip().lower()
        if env_role in ("admin", "master", "root", "model_publication", "central_training"):
            raise CredentialPermissionError(
                f"PAXINI_HF_TOKEN_ROLE={env_role!r} (from {src_name}) is forbidden in a worker context."
            )
    if token:
        tok_s = str(token).strip()
        if tok_s.lower().startswith(("admin_", "master_")):
            raise CredentialPermissionError("Admin/master token marker rejected in worker context.")
        if tok_s in _read_privileged_tokens(repo_root=repo_root):
            raise CredentialPermissionError(
                "Token matches an admin/master or privileged server credential and is strictly rejected in worker contexts."
            )


def load_hf_token(
    repo_root: Optional[Path] = None,
    *,
    role: Optional[CredentialRole | str] = None,
    worker_context: bool = False,
) -> Optional[str]:
    """Read role-scoped HF token (or fallback HF_TOKEN) from env or local `.env`.

    When ``worker_context=True`` or ``role`` is a worker role, explicitly rejects
    admin/master tokens.
    """
    dotenv = _read_dotenv(repo_root)
    resolved_role = _coerce_role(role) if role is not None else None
    is_worker = bool(worker_context or (resolved_role in WORKER_ROLES))

    if is_worker and resolved_role == CredentialRole.ADMIN:
        raise CredentialPermissionError("Admin role cannot be loaded in a worker context.")

    env_candidates: List[str] = []
    if resolved_role is not None:
        env_candidates.extend(ROLE_TOKEN_ENV_VARS[resolved_role])
    if resolved_role != CredentialRole.ADMIN:
        env_candidates.extend(["HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"])

    for name in env_candidates:
        val = os.environ.get(name, "").strip()
        if _is_valid_token_value(val):
            if is_worker:
                validate_token_not_admin_for_worker(val, repo_root=repo_root)
            return val
    for name in env_candidates:
        val = dotenv.get(name, "").strip()
        if _is_valid_token_value(val):
            if is_worker:
                validate_token_not_admin_for_worker(val, repo_root=repo_root)
            return val
    return None


def load_hf_repo_config(
    *,
    model_repo: Optional[str] = None,
    dataset_repo: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Resolve private HF model & dataset repo IDs from args, env, or `.env`."""
    dotenv = _read_dotenv(repo_root)
    m_repo = (
        (model_repo or "").strip()
        or os.environ.get(DEFAULT_ENV_MODEL_REPO, "").strip()
        or dotenv.get(DEFAULT_ENV_MODEL_REPO, "").strip()
    )
    d_repo = (
        (dataset_repo or "").strip()
        or os.environ.get(DEFAULT_ENV_DATASET_REPO, "").strip()
        or dotenv.get(DEFAULT_ENV_DATASET_REPO, "").strip()
    )
    return {"model_repo": m_repo, "dataset_repo": d_repo}


def is_public_dataset_repo(
    repo_id: Optional[str],
    *,
    repo_root: Optional[Path] = None,
) -> bool:
    """Return True if ``repo_id`` is explicitly allowed to use public HF dataset sync."""
    norm = str(repo_id or "").strip().lower()
    if not norm:
        return False
    if norm in PUBLIC_DATASET_ALLOWLIST:
        return True
    dotenv = _read_dotenv(repo_root)
    flag = (
        os.environ.get(DEFAULT_ENV_ALLOW_PUBLIC_DATASET, "").strip()
        or dotenv.get(DEFAULT_ENV_ALLOW_PUBLIC_DATASET, "").strip()
    ).lower()
    return flag in ("1", "true", "yes")


def _sanitize_shift_id(shift_id: str) -> str:
    raw = str(shift_id or "").strip()
    cleaned = _SAFE_SHIFT_ID_RE.sub("_", raw).strip("._-")
    if not cleaned or cleaned.lower() in ("paper_bag_joint_391", "readme"):
        cleaned = f"shift_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}"
    return cleaned


def _validate_shift_remote_path(remote_path: str) -> str:
    """Ensure shift uploads write strictly under ``shifts/<date>/<name>.zip`` and never touch protected repo assets."""
    rp = str(remote_path or "").strip().replace("\\", "/")
    if not rp.startswith("shifts/") or not rp.endswith(".zip"):
        raise ValueError(
            f"Shift upload path must be under 'shifts/<date>/<name>.zip', got {remote_path!r}."
        )
    parts = [p for p in rp.split("/") if p]
    if len(parts) < 3 or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid shift upload path {remote_path!r} (traversal or missing date folder).")
    low = rp.lower()
    if any(low.startswith(pref) for pref in PROTECTED_DATASET_ROOT_PREFIXES):
        raise ValueError(f"Refusing to write to protected dataset prefix: {remote_path!r}")
    if parts[-1].lower() in PROTECTED_DATASET_FILENAMES:
        raise ValueError(f"Refusing to overwrite protected dataset file: {remote_path!r}")
    return rp


def _validate_negative_remote_path(remote_path: str) -> str:
    """Ensure negative-control uploads write strictly under ``negatives/<date>/<name>.zip``.

    Completely separate from ``shifts/`` so bread shift loaders never ingest negatives as bread specimens,
    and never touches protected repo assets.
    """
    rp = str(remote_path or "").strip().replace("\\", "/")
    if not rp.startswith("negatives/") or not rp.endswith(".zip"):
        raise ValueError(
            f"Negative upload path must be under 'negatives/<date>/<name>.zip', got {remote_path!r}."
        )
    parts = [p for p in rp.split("/") if p]
    if len(parts) < 3 or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid negative upload path {remote_path!r} (traversal or missing date folder).")
    low = rp.lower()
    if any(low.startswith(pref) for pref in PROTECTED_DATASET_ROOT_PREFIXES):
        raise ValueError(f"Refusing to write to protected dataset prefix: {remote_path!r}")
    if parts[-1].lower() in PROTECTED_DATASET_FILENAMES:
        raise ValueError(f"Refusing to overwrite protected dataset file: {remote_path!r}")
    return rp


def _require_hf_api(
    token: Optional[str] = None,
    *,
    api_client: Optional[Any] = None,
    role: Optional[CredentialRole | str] = None,
    worker_context: bool = False,
    allow_anonymous: bool = False,
):
    if worker_context and token is not None:
        validate_token_not_admin_for_worker(token)
    if api_client is not None:
        return api_client, (token or ("anonymous-public-backend" if allow_anonymous else "injected-backend-token"))
    tok = token or load_hf_token(role=role, worker_context=worker_context)
    if not tok and not allow_anonymous:
        raise RuntimeError(
            "HF_TOKEN not found. Set a role-scoped token in your environment or local `.env` file "
            "(see docs/factory_continuous_training.md)."
        )
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: .venv/bin/pip install huggingface_hub"
        ) from exc
    return HfApi(token=tok or None), (tok or None)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify file integrity against an expected hex SHA-256 checksum."""
    actual = _sha256_file(Path(path))
    if actual.lower() != str(expected_sha256).strip().lower():
        raise IntegrityCheckError(
            f"SHA-256 checksum mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def verify_repo_private(
    api: Any,
    *,
    repo_id: str,
    repo_type: str = "dataset",
    allow_public: Optional[bool] = None,
) -> bool:
    """Fail-closed repository reachability & privacy verification BEFORE any transfer.

    - Always queries ``api.repo_info`` and fails closed on empty repo IDs or network/API errors.
    - For ``repo_type == "model"``: ALWAYS requires ``private is True`` (never allows public model push/pull).
    - For ``repo_type == "dataset"``: allows public repos ONLY when ``allow_public=True`` OR
      ``allow_public is None`` and ``is_public_dataset_repo(repo_id)`` is True (i.e. the
      configured public dataset ``YiChuLau/paxini-paper-bag-tactile-91hz`` or
      ``PAXINI_HF_ALLOW_PUBLIC_DATASET=1``). All other dataset repos strictly require ``private is True``.
    """
    if not repo_id or not str(repo_id).strip():
        raise RepoPrivacyError("Empty repository ID — cannot verify privacy (fail-closed).")
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    except Exception as exc:
        raise RepoPrivacyError(
            f"Cannot verify privacy of {repo_type} repo {repo_id!r} ({type(exc).__name__}: {exc}). "
            "Upload aborted (fail-closed)."
        ) from exc

    is_private = getattr(info, "private", None)
    eff_allow_public = False
    if repo_type == "dataset":
        eff_allow_public = is_public_dataset_repo(repo_id) if allow_public is None else bool(allow_public)
    if eff_allow_public:
        if not isinstance(is_private, bool):
            raise RepoPrivacyError(
                f"Cannot verify repo metadata of {repo_type} repo {repo_id!r}: private={is_private!r}."
            )
        return True
    if is_private is not True:
        raise RepoPrivacyError(
            f"Refusing upload to {repo_type} repo {repo_id!r}: private={is_private!r} (must be strictly True)."
        )
    return True


def check_storage_capacity(
    path: Path,
    *,
    min_free_bytes: int = 512 * 1024 * 1024,  # 512 MiB default floor
    warn_usage_pct: float = 85.0,
    disk_usage_fn: Callable[[Path], Tuple[int, int, int]] = shutil.disk_usage,
) -> Dict[str, Any]:
    """Monitor local storage capacity before queueing or capturing new recordings."""
    target = Path(path)
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = disk_usage_fn(probe)
    total = int(usage[0])
    used = int(usage[1])
    free = int(usage[2])
    used_pct = round(100.0 * used / max(1, total), 2)
    low_space = free < int(min_free_bytes)
    warning = low_space or (used_pct >= float(warn_usage_pct))
    return {
        "path": str(target),
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": free,
        "used_pct": used_pct,
        "min_free_bytes": int(min_free_bytes),
        "low_space": low_space,
        "warning": warning,
        "ok": not low_space,
    }


def _episode_logical_state_sha256(entry: Dict[str, Any], meta_path: Optional[Path]) -> str:
    """Deterministic fingerprint of an episode's raw content hash + ground-truth/QC/undo state."""
    merged: Dict[str, Any] = dict(entry)
    if meta_path is not None and meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged.update(loaded)
        except Exception:
            pass
    qc_obj = merged.get("data_quality_status")
    qc_status = (
        str(qc_obj.get("status", ""))
        if isinstance(qc_obj, dict)
        else str(qc_obj or "")
    )
    payload = {
        "episode_id": str(merged.get("episode_id") or ""),
        "content_sha256": str(
            merged.get("raw_tactile_sha256")
            or merged.get("content_sha256")
            or (merged.get("raw_tactile_measurements") or {}).get("raw_tactile_sha256")
            or (merged.get("raw_tactile_measurements") or {}).get("content_sha256")
            or ""
        ),
        "raw_tactile_sha256": str(
            merged.get("raw_tactile_sha256")
            or merged.get("content_sha256")
            or (merged.get("raw_tactile_measurements") or {}).get("raw_tactile_sha256")
            or (merged.get("raw_tactile_measurements") or {}).get("content_sha256")
            or ""
        ),
        "source_provenance": str(merged.get("source_provenance") or ""),
        "original_source_provenance": str(merged.get("original_source_provenance") or ""),
        "source_specimen_id": str(merged.get("source_specimen_id") or ""),
        "ground_truth_label": merged.get("ground_truth_label"),
        "object_label": merged.get("object_label"),
        "verified_condition": merged.get("verified_condition"),
        "ground_truth_source": merged.get("ground_truth_source"),
        "ground_truth_status": merged.get("ground_truth_status"),
        "excluded_from_training": bool(merged.get("excluded_from_training", False)),
        "was_correction": bool(merged.get("was_correction", False)),
        "trust_tier": str(merged.get("trust_tier", "GOLD")),
        "data_quality_status": qc_status,
        "corrected_at_utc": str(merged.get("corrected_at_utc") or ""),
        "undone_at_utc": str(merged.get("undone_at_utc") or ""),
        "invalidated_at_utc": str(merged.get("invalidated_at_utc") or ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def pack_shift_archive(
    shift_dir: Path,
    out_zip: Path,
    *,
    worker_id: str,
    shift_id: str,
    mode: str = "collect",
    extra_files: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Package one factory shift directory into a self-contained zip with shift_meta.json."""
    src = Path(shift_dir)
    if not src.exists():
        raise FileNotFoundError(f"Shift directory does not exist: {src}")

    ep_count = 0
    episode_ids: List[str] = []
    content_hashes: List[str] = []
    raw_tactile_hashes: List[str] = []
    episode_state_hashes: List[str] = []
    source_provenance_counts: Dict[str, int] = {}
    for manifest_p in sorted(p for p in src.rglob("manifest.json") if p.is_file()):
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            eps = man.get("episodes", [])
            ep_count += len(eps)
            rel_parent = manifest_p.parent.relative_to(src).as_posix()
            prefix = "" if rel_parent == "." else f"{rel_parent}/"
            for e in eps:
                eid = e.get("episode_id")
                if eid:
                    episode_ids.append(f"{prefix}{eid}" if prefix else str(eid))
                ch = e.get("raw_tactile_sha256") or e.get("content_sha256")
                if ch:
                    content_hashes.append(str(ch))
                    raw_tactile_hashes.append(str(ch))
                prov = str(e.get("source_provenance") or "missing").strip().lower() or "missing"
                source_provenance_counts[prov] = source_provenance_counts.get(prov, 0) + 1
                meta_rel = e.get("meta_file")
                meta_p = (manifest_p.parent / str(meta_rel)) if meta_rel else None
                episode_state_hashes.append(_episode_logical_state_sha256(e, meta_p))
        except Exception:
            pass

    # Capture deterministic corrections audit digest across any corrections.jsonl in shift_dir
    corr_h = hashlib.sha256()
    corrections_count = 0
    for corr_p in sorted(p for p in src.rglob("corrections.jsonl") if p.is_file()):
        rel_c = corr_p.relative_to(src).as_posix()
        raw_lines = [ln.strip() for ln in corr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        corrections_count += len(raw_lines)
        corr_h.update(rel_c.encode("utf-8"))
        corr_h.update(b"\n")
        corr_h.update("\n".join(raw_lines).encode("utf-8"))
        corr_h.update(b"\n")
    corrections_sha256 = corr_h.hexdigest() if corrections_count > 0 else ""

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".{out_zip.name}.part.{os.getpid()}")

    content_fp_hasher = hashlib.sha256()
    files_written = 0
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(src.rglob("*")):
                if p.is_file() and ".tmp." not in p.name and not p.name.endswith(".part"):
                    arc = p.relative_to(src).as_posix()
                    zf.write(p, arcname=arc)
                    files_written += 1
                    if arc != "shift_meta.json":
                        content_fp_hasher.update(arc.encode("utf-8"))
                        content_fp_hasher.update(b":")
                        content_fp_hasher.update(_sha256_file(p).encode("utf-8"))
                        content_fp_hasher.update(b"\n")
            for ef in extra_files:
                ep_path = Path(ef)
                if ep_path.exists() and ep_path.is_file():
                    arc = f"session_logs/{ep_path.name}"
                    zf.write(ep_path, arcname=arc)
                    files_written += 1
                    content_fp_hasher.update(arc.encode("utf-8"))
                    content_fp_hasher.update(b":")
                    content_fp_hasher.update(_sha256_file(ep_path).encode("utf-8"))
                    content_fp_hasher.update(b"\n")

            shift_content_sha256 = content_fp_hasher.hexdigest()
            meta = {
                "schema": "paxini_factory_shift_v2",
                "packed_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "worker_id": str(worker_id or "worker"),
                "shift_id": str(shift_id),
                "mode": str(mode),
                "episode_count": int(ep_count),
                "episode_ids": episode_ids,
                "content_hashes": content_hashes,
                "raw_tactile_hashes": raw_tactile_hashes,
                "source_provenance_counts": dict(sorted(source_provenance_counts.items())),
                "episode_state_hashes": episode_state_hashes,
                "corrections_count": int(corrections_count),
                "corrections_sha256": corrections_sha256,
                "shift_content_sha256": shift_content_sha256,
                "file_count": int(files_written),
            }
            zf.writestr("shift_meta.json", json.dumps(meta, indent=2))

        with tmp_zip.open("r+b") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_zip, out_zip)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    meta["zip_path"] = str(out_zip)
    meta["zip_bytes"] = int(out_zip.stat().st_size)
    meta["zip_sha256"] = _sha256_file(out_zip)
    return meta


def pack_negative_archive(
    neg_dir: Path,
    out_zip: Path,
    *,
    worker_id: str,
    shift_id: str,
    mode: str = "worker_negatives",
    include_quarantine: bool = False,
) -> Dict[str, Any]:
    """Package one isolated non-bread negative-control directory into a self-contained zip.

    Fail-closed guards:
      - Verifies every packed episode uses the ``NEG-`` recording ID and ``physical_specimen_id is None``
        (refuses to pack bread specimens into a negative archive).
      - Excludes ``quarantine/`` (REJECTED / REVIEW) and non-training-eligible negatives by default
        (``include_quarantine=False``) so quarantined/rejected negatives are NEVER synced as
        training-eligible GOLD negatives.
      - Writes ``negative_shift_meta.json`` and a filtered ``negative_manifest.json`` (never bread
        ``manifest.json`` or ``shift_meta.json``) with ``is_bread: false`` and ``dataset_partition: "negatives"``.
    """
    from .negative_collection import NEGATIVE_MANIFEST_SCHEMA, is_negative_recording_id

    src = Path(neg_dir)
    if not src.exists():
        raise FileNotFoundError(f"Negative directory does not exist: {src}")

    episode_ids: List[str] = []
    content_hashes: List[str] = []
    qc_status_counts: Dict[str, int] = {}
    label_counts: Dict[str, int] = {}
    included_files: List[Path] = []
    manifest_entries: List[Dict[str, Any]] = []
    excluded_quarantine_count = 0

    for meta_p in sorted(p for p in src.rglob("NEG-*_meta.json") if p.is_file()):
        rel_parts = meta_p.relative_to(src).parts
        in_quarantine = any(part.lower() == "quarantine" for part in rel_parts)
        raw = json.loads(meta_p.read_text(encoding="utf-8"))
        eid = str(raw.get("negative_recording_id") or raw.get("episode_id") or "")
        if not is_negative_recording_id(eid):
            raise ValueError(f"Refusing non-NEG recording inside negative archive: {meta_p}")
        if raw.get("physical_specimen_id") not in (None, ""):
            raise ValueError(
                f"Refusing bread physical_specimen_id={raw.get('physical_specimen_id')!r} inside negative archive: {meta_p}"
            )
        dq = raw.get("data_quality_status") if isinstance(raw.get("data_quality_status"), dict) else {}
        qst = str(raw.get("qc_status") or dq.get("status") or "UNKNOWN").upper()
        eligible = bool(
            raw.get("training_eligible", dq.get("training_eligible", qst in ("GOLD", "SILVER")))
        ) and qst in ("GOLD", "SILVER")
        if (not include_quarantine) and (in_quarantine or not eligible):
            excluded_quarantine_count += 1
            continue

        npz_p = meta_p.with_name(f"{eid}.npz")
        if npz_p.is_file():
            included_files.append(npz_p)
        included_files.append(meta_p)
        episode_ids.append(eid)
        ch = str(raw.get("raw_tactile_sha256") or raw.get("content_sha256") or "")
        if ch:
            content_hashes.append(ch)
        qc_status_counts[qst] = qc_status_counts.get(qst, 0) + 1
        nlbl = str(raw.get("negative_label") or "")
        if nlbl:
            label_counts[nlbl] = label_counts.get(nlbl, 0) + 1
        manifest_entries.append({
            "episode_id": eid,
            "negative_recording_id": eid,
            "negative_label": nlbl,
            "is_bread": False,
            "is_negative_control": True,
            "physical_specimen_id": None,
            "npz_file": npz_p.relative_to(src).as_posix() if npz_p.is_file() else raw.get("npz_file"),
            "meta_file": meta_p.relative_to(src).as_posix(),
            "qc_status": qst,
            "training_eligible": eligible,
            "raw_tactile_sha256": ch,
            "captured_at": raw.get("captured_at", ""),
        })

    if (src / "manifest.json").exists():
        raise ValueError(f"Refusing bread manifest.json inside negative directory {src}")

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".{out_zip.name}.part.{os.getpid()}")
    content_fp_hasher = hashlib.sha256()
    files_written = 0
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(set(included_files)):
                arc = p.relative_to(src).as_posix()
                zf.write(p, arcname=arc)
                files_written += 1
                content_fp_hasher.update(arc.encode("utf-8"))
                content_fp_hasher.update(b":")
                content_fp_hasher.update(_sha256_file(p).encode("utf-8"))
                content_fp_hasher.update(b"\n")

            filtered_manifest = {
                "schema": NEGATIVE_MANIFEST_SCHEMA,
                "is_bread": False,
                "is_negative_control": True,
                "dataset_partition": "negatives",
                "training_eligible_only": not include_quarantine,
                "excluded_quarantine_count": int(excluded_quarantine_count),
                "episodes": manifest_entries,
            }
            man_bytes = json.dumps(filtered_manifest, indent=2).encode("utf-8")
            zf.writestr("negative_manifest.json", man_bytes)
            files_written += 1
            content_fp_hasher.update(b"negative_manifest.json:")
            content_fp_hasher.update(hashlib.sha256(man_bytes).hexdigest().encode("utf-8"))
            content_fp_hasher.update(b"\n")

            neg_content_sha256 = content_fp_hasher.hexdigest()
            meta = {
                "schema": "paxini_factory_negatives_v1",
                "dataset_partition": "negatives",
                "is_bread": False,
                "is_negative_control": True,
                "packed_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "worker_id": str(worker_id or "worker"),
                "shift_id": str(shift_id),
                "mode": str(mode),
                "episode_count": int(len(episode_ids)),
                "excluded_quarantine_count": int(excluded_quarantine_count),
                "training_eligible_only": not include_quarantine,
                "episode_ids": episode_ids,
                "content_hashes": content_hashes,
                "qc_status_counts": dict(sorted(qc_status_counts.items())),
                "label_counts": dict(sorted(label_counts.items())),
                "negative_content_sha256": neg_content_sha256,
                "file_count": int(files_written),
            }
            zf.writestr("negative_shift_meta.json", json.dumps(meta, indent=2))
        with tmp_zip.open("r+b") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_zip, out_zip)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    meta["zip_path"] = str(out_zip)
    meta["zip_bytes"] = int(out_zip.stat().st_size)
    meta["zip_sha256"] = _sha256_file(out_zip)
    return meta


def unpack_shift_archives(
    archive_zips: Sequence[Path],
    extract_root: Path,
    *,
    expected_sha256_map: Optional[Dict[str, str]] = None,
) -> List[Path]:
    """Atomically unpack shift `.zip` archives deterministically with SHA-256 verification.

    Disambiguates extract target directories whenever two input archives from different
    source folders share the same filename stem so they never overwrite each other.
    """
    root = Path(extract_root)
    root.mkdir(parents=True, exist_ok=True)
    sorted_zips = sorted(Path(p) for p in archive_zips)
    stem_counts: Dict[str, int] = {}
    for zp in sorted_zips:
        if zp.exists() and zipfile.is_zipfile(zp):
            stem_counts[zp.stem] = stem_counts.get(zp.stem, 0) + 1

    dataset_dirs: List[Path] = []
    for zpath in sorted_zips:
        if not zpath.exists() or not zipfile.is_zipfile(zpath):
            continue
        z_sha = _sha256_file(zpath)
        if expected_sha256_map and zpath.name in expected_sha256_map:
            verify_file_sha256(zpath, expected_sha256_map[zpath.name])

        if stem_counts.get(zpath.stem, 0) > 1:
            path_tag = hashlib.sha256(str(zpath.resolve()).encode("utf-8")).hexdigest()[:8]
            dest_name = f"{zpath.stem}_{path_tag}"
        else:
            dest_name = zpath.stem
        dest = root / dest_name
        marker = dest / ".unpacked_sha256"
        already_current = (
            dest.exists()
            and marker.exists()
            and marker.read_text(encoding="utf-8").strip() == z_sha
        )
        if not already_current:
            staging = root / f".unpack_{dest_name}_{os.getpid()}"
            backup = root / f".old_{dest_name}_{os.getpid()}"
            if staging.exists():
                shutil.rmtree(staging)
            if backup.exists():
                shutil.rmtree(backup)
            try:
                staging.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(staging)
                (staging / ".unpacked_sha256").write_text(z_sha, encoding="utf-8")
                if dest.exists():
                    os.replace(dest, backup)
                os.replace(staging, dest)
                if backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
            except Exception:
                # Restore previous known-good unpacked directory if swap failed
                if not dest.exists() and backup.exists():
                    try:
                        os.replace(backup, dest)
                    except OSError:
                        pass
                raise
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                if backup.exists() and dest.exists():
                    shutil.rmtree(backup, ignore_errors=True)

        if (dest / "manifest.json").exists() or (dest / "merged_manifest.json").exists():
            dataset_dirs.append(dest)
        else:
            nested_dirs = sorted(
                p.parent
                for p in dest.rglob("manifest.json")
                if p.is_file() and p.parent != dest
            )
            dataset_dirs.extend(nested_dirs)
    return dataset_dirs


# ---------------------------------------------------------------------------
# Local Staging HF Backend (for offline Acceptance Tests C, D, E)
# ---------------------------------------------------------------------------


@dataclass
class _StagingRepoInfo:
    repo_id: str
    repo_type: str
    private: bool


@dataclass
class _StagingCommitInfo:
    commit_url: str


class LocalStagingHFBackend:
    """Offline filesystem-backed staging repository implementing the exact HF Hub API surface.

    Enforces private/public metadata, checksum sidecars, commit operations, and injectable
    failure hooks (network drop, interrupted upload, corrupted download) for deterministic
    offline Acceptance Tests C, D, and E.
    """

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.root_dir / "repos_meta.json"
        self.upload_calls: int = 0
        self.download_calls: int = 0
        self.commit_calls: int = 0
        self.fail_next_uploads: int = 0
        self.fail_next_downloads: int = 0
        self.interrupt_next_upload: bool = False
        self.interrupt_next_download: bool = False
        self.corrupt_next_download: bool = False
        self.online: bool = True

    def _load_meta(self) -> Dict[str, Dict[str, Any]]:
        if not self._meta_path.exists():
            return {}
        return json.loads(self._meta_path.read_text(encoding="utf-8"))

    def _save_meta(self, meta: Dict[str, Dict[str, Any]]) -> None:
        _atomic_write_json(self._meta_path, meta)

    def _repo_dir(self, repo_id: str, repo_type: str) -> Path:
        safe = f"{repo_type}__{repo_id.replace('/', '__')}"
        return self.root_dir / safe

    def create_repo(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        private: bool = True,
        exist_ok: bool = True,
    ) -> _StagingRepoInfo:
        if not self.online:
            raise ConnectionError("Staging backend offline")
        meta = self._load_meta()
        key = f"{repo_type}:{repo_id}"
        if key in meta and not exist_ok:
            raise FileExistsError(f"Repo already exists: {key}")
        meta[key] = {"repo_id": repo_id, "repo_type": repo_type, "private": bool(private)}
        self._save_meta(meta)
        self._repo_dir(repo_id, repo_type).mkdir(parents=True, exist_ok=True)
        return _StagingRepoInfo(repo_id=repo_id, repo_type=repo_type, private=bool(private))

    def set_repo_privacy(self, *, repo_id: str, repo_type: str, private: bool) -> None:
        meta = self._load_meta()
        key = f"{repo_type}:{repo_id}"
        meta[key] = {"repo_id": repo_id, "repo_type": repo_type, "private": bool(private)}
        self._save_meta(meta)

    def repo_info(self, *, repo_id: str, repo_type: str = "model") -> _StagingRepoInfo:
        if not self.online:
            raise ConnectionError("Staging backend offline")
        meta = self._load_meta()
        key = f"{repo_type}:{repo_id}"
        if key not in meta:
            raise FileNotFoundError(f"Repo not found: {key}")
        rec = meta[key]
        return _StagingRepoInfo(
            repo_id=rec["repo_id"],
            repo_type=rec["repo_type"],
            private=bool(rec["private"]),
        )

    def list_repo_files(self, *, repo_id: str, repo_type: str = "dataset") -> List[str]:
        if not self.online:
            raise ConnectionError("Staging backend offline")
        rdir = self._repo_dir(repo_id, repo_type)
        if not rdir.exists():
            return []
        return sorted(
            p.relative_to(rdir).as_posix()
            for p in rdir.rglob("*")
            if p.is_file() and not p.name.endswith(".sha256")
        )

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "dataset",
        commit_message: str = "",
    ) -> _StagingCommitInfo:
        self.upload_calls += 1
        if not self.online:
            raise ConnectionError("Staging backend offline during upload")
        if self.fail_next_uploads > 0:
            self.fail_next_uploads -= 1
            raise ConnectionError("Injected transient network failure during upload")
        if self.interrupt_next_upload:
            self.interrupt_next_upload = False
            raise IOError("Injected interrupted upload mid-transfer")
        dest = self._repo_dir(repo_id, repo_type) / path_in_repo
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        try:
            shutil.copy2(Path(path_or_fileobj), tmp_dest)
            os.replace(tmp_dest, dest)
        finally:
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except OSError:
                    pass
        sha = _sha256_file(dest)
        sidecar = dest.with_name(dest.name + ".sha256")
        tmp_sc = sidecar.with_name(f".{sidecar.name}.tmp.{os.getpid()}")
        tmp_sc.write_text(sha, encoding="utf-8")
        os.replace(tmp_sc, sidecar)
        return _StagingCommitInfo(commit_url=f"staging://{repo_type}/{repo_id}/{path_in_repo}#{sha[:12]}")

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        operations: Sequence[Any] = (),
        commit_message: str = "",
    ) -> _StagingCommitInfo:
        self.commit_calls += 1
        if not self.online:
            raise ConnectionError("Staging backend offline during commit")
        rdir = self._repo_dir(repo_id, repo_type)
        rdir.mkdir(parents=True, exist_ok=True)
        for op in operations:
            path_in_repo = getattr(op, "path_in_repo", None) or op["path_in_repo"]
            src_path = getattr(op, "path_or_fileobj", None) or op["path_or_fileobj"]
            dest = rdir / path_in_repo
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(src_path), dest)
            dest.with_name(dest.name + ".sha256").write_text(_sha256_file(dest), encoding="utf-8")
        return _StagingCommitInfo(commit_url=f"staging://{repo_type}/{repo_id}/commit/{self.commit_calls}")

    def download_file(self, *, repo_id: str, repo_type: str, filename: str) -> Path:
        self.download_calls += 1
        if not self.online:
            raise ConnectionError("Staging backend offline during download")
        if self.fail_next_downloads > 0:
            self.fail_next_downloads -= 1
            raise ConnectionError("Injected transient download failure")
        if self.interrupt_next_download:
            self.interrupt_next_download = False
            raise IOError("Injected interrupted download mid-transfer")
        src = self._repo_dir(repo_id, repo_type) / filename
        if not src.exists():
            raise FileNotFoundError(f"{repo_type}:{repo_id}/{filename} not found in staging")
        if self.corrupt_next_download:
            self.corrupt_next_download = False
            corrupt_dir = self.root_dir / "_corrupt_tmp"
            corrupt_dir.mkdir(parents=True, exist_ok=True)
            bad = corrupt_dir / Path(filename).name
            raw = bytearray(src.read_bytes())
            if raw:
                raw[0] ^= 0xFF
            else:
                raw.extend(b"CORRUPT")
            bad.write_bytes(bytes(raw))
            return bad
        return src

    def get_remote_sha256(self, *, repo_id: str, repo_type: str, filename: str) -> Optional[str]:
        if not self.online:
            return None
        p = self._repo_dir(repo_id, repo_type) / filename
        sidecar = p.with_name(p.name + ".sha256")
        if sidecar.exists():
            return sidecar.read_text(encoding="utf-8").strip()
        if p.exists():
            return _sha256_file(p)
        return None


def _download_from_backend(
    *,
    api: Any,
    token: Optional[str],
    repo_id: str,
    repo_type: str,
    filename: str,
) -> Path:
    if hasattr(api, "download_file"):
        return Path(api.download_file(repo_id=repo_id, repo_type=repo_type, filename=filename))
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=filename,
            token=token or None,
        )
    )


def _make_commit_add(path_in_repo: str, local_path: str, api: Any) -> Any:
    if hasattr(api, "download_file"):
        return {"path_in_repo": path_in_repo, "path_or_fileobj": local_path}
    from huggingface_hub import CommitOperationAdd  # type: ignore[import-not-found]

    return CommitOperationAdd(path_in_repo, local_path)


# ---------------------------------------------------------------------------
# Incremental Shift-Time Sync & Durable Pending Upload Queue
# ---------------------------------------------------------------------------


@dataclass
class SyncQueueEntry:
    """One durable pending/synced item in the worker's incremental upload queue."""

    item_id: str
    episode_ids: List[str]
    content_hashes: List[str]
    local_path: str
    archive_sha256: str
    remote_path: str
    status: str = "pending"  # pending | uploading | synced | failed
    attempts: int = 0
    next_retry_at: float = 0.0
    created_at_utc: str = ""
    synced_at_utc: Optional[str] = None
    remote_sha256: Optional[str] = None
    last_error: str = ""
    episode_state_hashes: List[str] = field(default_factory=list)
    shift_content_sha256: str = ""
    corrections_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "episode_ids": list(self.episode_ids),
            "content_hashes": list(self.content_hashes),
            "episode_state_hashes": list(self.episode_state_hashes),
            "shift_content_sha256": self.shift_content_sha256,
            "corrections_sha256": self.corrections_sha256,
            "local_path": self.local_path,
            "archive_sha256": self.archive_sha256,
            "remote_path": self.remote_path,
            "status": self.status,
            "attempts": int(self.attempts),
            "next_retry_at": float(self.next_retry_at),
            "created_at_utc": self.created_at_utc,
            "synced_at_utc": self.synced_at_utc,
            "remote_sha256": self.remote_sha256,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SyncQueueEntry":
        return cls(
            item_id=str(d["item_id"]),
            episode_ids=list(d.get("episode_ids", [])),
            content_hashes=list(d.get("content_hashes", [])),
            episode_state_hashes=list(d.get("episode_state_hashes", [])),
            shift_content_sha256=str(d.get("shift_content_sha256", "")),
            corrections_sha256=str(d.get("corrections_sha256", "")),
            local_path=str(d["local_path"]),
            archive_sha256=str(d["archive_sha256"]),
            remote_path=str(d["remote_path"]),
            status=str(d.get("status", "pending")),
            attempts=int(d.get("attempts", 0)),
            next_retry_at=float(d.get("next_retry_at", 0.0)),
            created_at_utc=str(d.get("created_at_utc", "")),
            synced_at_utc=d.get("synced_at_utc"),
            remote_sha256=d.get("remote_sha256"),
            last_error=str(d.get("last_error", "")),
        )


class IncrementalSyncManager:
    """Durable shift-time incremental upload queue with retry, dedup, privacy gate & offline resilience."""

    def __init__(
        self,
        queue_dir: Path,
        *,
        dataset_repo: str,
        worker_id: str,
        role: CredentialRole | str = CredentialRole.WORKER_UPLOAD,
        token: Optional[str] = None,
        api_client: Optional[Any] = None,
        allow_public: Optional[bool] = None,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 300.0,
        max_retries: int = 8,
        min_free_bytes: int = 256 * 1024 * 1024,
        clock_fn: Callable[[], float] = time.time,
    ):
        self.role = authorize_role_action(role, "upload_shift_data", worker_context=True)
        if token is not None:
            validate_token_not_admin_for_worker(token)
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.staged_dir = self.queue_dir / "staged_archives"
        self.staged_dir.mkdir(parents=True, exist_ok=True)
        self.queue_file = self.queue_dir / "sync_queue.json"
        self.dataset_repo = str(dataset_repo)
        self.worker_id = str(worker_id)
        self._token = token
        self._api_client = api_client
        self.allow_public = allow_public
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.max_retries = int(max_retries)
        self.min_free_bytes = int(min_free_bytes)
        self._clock = clock_fn

        self._entries: Dict[str, SyncQueueEntry] = {}
        self._seen_episode_ids: Set[str] = set()
        self._seen_content_hashes: Set[str] = set()
        self._seen_episode_state_hashes: Set[str] = set()
        self._seen_shift_fingerprints: Set[str] = set()
        self._seen_corrections_hashes: Set[str] = set()
        self._load_and_recover_queue()

    def _load_and_recover_queue(self) -> None:
        if not self.queue_file.exists():
            return
        raw = json.loads(self.queue_file.read_text(encoding="utf-8"))
        recovered = False
        for item_d in raw.get("entries", []):
            entry = SyncQueueEntry.from_dict(item_d)
            # Recover interrupted uploads left mid-flight during a crash / power loss
            if entry.status == "uploading":
                entry.status = "pending"
                entry.next_retry_at = 0.0
                entry.last_error = "recovered_after_interrupted_upload"
                recovered = True
            self._entries[entry.item_id] = entry
            self._seen_episode_ids.update(entry.episode_ids)
            self._seen_content_hashes.update(entry.content_hashes)
            self._seen_content_hashes.add(entry.archive_sha256)
            self._seen_episode_state_hashes.update(entry.episode_state_hashes)
            if entry.shift_content_sha256:
                self._seen_shift_fingerprints.add(entry.shift_content_sha256)
            if entry.corrections_sha256:
                self._seen_corrections_hashes.add(entry.corrections_sha256)
        if recovered:
            self._persist_queue()

    def _persist_queue(self) -> None:
        payload = {
            "schema": "paxini_sync_queue_v1",
            "dataset_repo": self.dataset_repo,
            "worker_id": self.worker_id,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        _atomic_write_json(self.queue_file, payload)

    def storage_status(self) -> Dict[str, Any]:
        return check_storage_capacity(self.queue_dir, min_free_bytes=self.min_free_bytes)

    def enqueue_shift_batch(
        self,
        shift_dir: Path,
        *,
        shift_id: str,
        mode: str = "collect",
        extra_files: Sequence[Path] = (),
        day_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pack and durably enqueue a shift/incremental batch (idempotent by episode ID & content hash)."""
        cap = self.storage_status()
        if not cap["ok"]:
            raise IOError(
                f"Local storage below safety floor ({cap['free_bytes']} < {cap['min_free_bytes']} bytes); "
                "cannot stage new sync archive safely."
            )

        # Pack into a unique temporary file first so we NEVER overwrite an existing queued archive in place
        with tempfile.TemporaryDirectory(prefix="paxini_stage_", dir=str(self.staged_dir)) as td:
            tmp_zip = Path(td) / f"{shift_id}.zip"
            meta = pack_shift_archive(
                shift_dir,
                tmp_zip,
                worker_id=self.worker_id,
                shift_id=shift_id,
                mode=mode,
                extra_files=extra_files,
            )
            ep_ids = [str(e) for e in meta.get("episode_ids", [])]
            c_hashes = [str(h) for h in meta.get("content_hashes", [])]
            ep_state_hashes = [str(h) for h in meta.get("episode_state_hashes", [])]
            shift_content_sha = str(meta.get("shift_content_sha256", ""))
            corr_sha = str(meta.get("corrections_sha256", ""))
            zip_sha = str(meta["zip_sha256"])

            # Duplicate prevention by archive checksum, deterministic shift content fingerprint,
            # or episode logical-state hashes (which INCLUDE ground-truth label/undo/correction state,
            # so post-sync undos, supervisor corrections, and newly recorded episodes are NEVER dropped!).
            def _is_legacy_local_ep_id(eid: str) -> bool:
                return eid.startswith("ep_") and len(eid) <= 8 and eid[3:].isdigit()

            scoped_ep_ids = [
                f"{shift_id}:{eid}" if _is_legacy_local_ep_id(eid) else eid for eid in ep_ids
            ]

            has_new_corrections = bool(corr_sha and corr_sha not in self._seen_corrections_hashes)
            is_dup = False
            if zip_sha in self._seen_content_hashes:
                is_dup = True
            elif shift_content_sha and shift_content_sha in self._seen_shift_fingerprints:
                is_dup = True
            elif (
                not has_new_corrections
                and ep_state_hashes
                and all(sh in self._seen_episode_state_hashes for sh in ep_state_hashes)
            ):
                is_dup = True
            elif (
                not has_new_corrections
                and not ep_state_hashes
                and c_hashes
                and all(ch in self._seen_content_hashes for ch in c_hashes)
            ):
                is_dup = True
            elif (
                not has_new_corrections
                and not ep_state_hashes
                and not c_hashes
                and scoped_ep_ids
                and all(eid in self._seen_episode_ids for eid in scoped_ep_ids)
            ):
                is_dup = True

            if is_dup:
                return {
                    "enqueued": False,
                    "duplicate": True,
                    "reason": "Duplicate archive/episodes already queued or synced",
                    "zip_sha256": zip_sha,
                    "shift_content_sha256": shift_content_sha,
                }

            # Persist atomically under a unique content-addressed filename so re-enqueuing
            # the same shift_id with new episodes or corrections can never collide with an earlier queued batch
            safe_sid = _sanitize_shift_id(shift_id)
            staged_zip = self.staged_dir / f"{safe_sid}_{zip_sha[:12]}.zip"
            os.replace(tmp_zip, staged_zip)

        day = day_tag or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        remote_path = _validate_shift_remote_path(f"shifts/{day}/{safe_sid}_{zip_sha[:12]}.zip")
        entry = SyncQueueEntry(
            item_id=f"{safe_sid}_{zip_sha[:12]}",
            episode_ids=scoped_ep_ids,
            content_hashes=c_hashes,
            episode_state_hashes=ep_state_hashes,
            shift_content_sha256=shift_content_sha,
            corrections_sha256=corr_sha,
            local_path=str(staged_zip),
            archive_sha256=zip_sha,
            remote_path=remote_path,
            status="pending",
            attempts=0,
            next_retry_at=0.0,
            created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._entries[entry.item_id] = entry
        self._seen_episode_ids.update(scoped_ep_ids)
        self._seen_content_hashes.update(c_hashes)
        self._seen_content_hashes.add(zip_sha)
        self._seen_episode_state_hashes.update(ep_state_hashes)
        if shift_content_sha:
            self._seen_shift_fingerprints.add(shift_content_sha)
        if corr_sha:
            self._seen_corrections_hashes.add(corr_sha)
        self._persist_queue()
        return {
            "enqueued": True,
            "duplicate": False,
            "item_id": entry.item_id,
            "remote_path": remote_path,
            "zip_sha256": zip_sha,
            "episode_count": meta["episode_count"],
        }

    def flush(self, *, respect_backoff: bool = True) -> Dict[str, Any]:
        """Attempt to upload all pending queued archives with privacy check, checksum & backoff."""
        api, _ = _require_hf_api(
            self._token,
            api_client=self._api_client,
            role=self.role,
            worker_context=True,
        )
        # Fail-closed repo access & privacy gate BEFORE any upload
        verify_repo_private(
            api,
            repo_id=self.dataset_repo,
            repo_type="dataset",
            allow_public=self.allow_public,
        )

        remote_existing: Set[str] = set()
        try:
            remote_existing = set(api.list_repo_files(repo_id=self.dataset_repo, repo_type="dataset"))
        except Exception:
            remote_existing = set()

        now = self._clock()
        synced_now: List[str] = []
        skipped_dup: List[str] = []
        failed_now: List[Dict[str, Any]] = []
        deferred_backoff: List[str] = []

        for entry in list(self._entries.values()):
            if entry.status == "synced":
                continue
            if entry.attempts >= self.max_retries and entry.status == "failed":
                continue
            if respect_backoff and entry.next_retry_at > now:
                deferred_backoff.append(entry.item_id)
                continue

            local_p = Path(entry.local_path)
            if not local_p.exists():
                entry.status = "failed"
                entry.last_error = f"Local staged file missing: {local_p}"
                self._persist_queue()
                failed_now.append({"item_id": entry.item_id, "error": entry.last_error})
                continue

            # Verify local integrity before uploading; quarantine corrupt entry so healthy items continue
            try:
                verify_file_sha256(local_p, entry.archive_sha256)
            except IntegrityCheckError as exc:
                entry.status = "failed"
                entry.attempts = max(entry.attempts, self.max_retries)
                entry.last_error = f"quarantined_corrupt_local: {exc}"
                self._persist_queue()
                failed_now.append({"item_id": entry.item_id, "error": entry.last_error, "quarantined": True})
                continue

            # Enforce protected shift path policy before any upload
            try:
                entry.remote_path = _validate_shift_remote_path(entry.remote_path)
            except ValueError as exc:
                entry.status = "failed"
                entry.attempts = max(entry.attempts, self.max_retries)
                entry.last_error = f"invalid_remote_path: {exc}"
                self._persist_queue()
                failed_now.append({"item_id": entry.item_id, "error": entry.last_error})
                continue

            # Remote idempotency & collision check: never overwrite an existing remote archive with different content
            if entry.remote_path in remote_existing:
                _rver, remote_sha = _get_remote_file_version(
                    api, repo_id=self.dataset_repo, repo_type="dataset", filename=entry.remote_path
                )
                if remote_sha and remote_sha.lower() == entry.archive_sha256.lower():
                    entry.status = "synced"
                    entry.remote_sha256 = remote_sha
                    entry.synced_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    entry.last_error = ""
                    self._persist_queue()
                    skipped_dup.append(entry.item_id)
                    continue
                if remote_sha is None and not hasattr(api, "get_remote_sha256"):
                    # Content-addressed remote filename (<shift>_<sha[:12]>.zip) already exists
                    if entry.archive_sha256[:12].lower() in Path(entry.remote_path).stem.lower():
                        entry.status = "synced"
                        entry.remote_sha256 = entry.archive_sha256
                        entry.synced_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        entry.last_error = ""
                        self._persist_queue()
                        skipped_dup.append(entry.item_id)
                        continue
                # Different content at same path: disambiguate so existing archive is never overwritten
                p_rem = Path(entry.remote_path)
                entry.remote_path = _validate_shift_remote_path(
                    f"{p_rem.parent.as_posix()}/{p_rem.stem}_{entry.archive_sha256[:12]}.zip"
                )

            # Mark uploading atomically BEFORE transfer so crash/interruption is detectable on restart
            entry.status = "uploading"
            entry.attempts += 1
            self._persist_queue()

            try:
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=entry.remote_path,
                    repo_id=self.dataset_repo,
                    repo_type="dataset",
                    commit_message=(
                        f"Incremental sync {entry.item_id} ({len(entry.episode_ids)} eps, "
                        f"worker={self.worker_id}, sha256={entry.archive_sha256[:12]})"
                    ),
                )
                # Post-upload remote checksum verification if backend exposes it
                if hasattr(api, "get_remote_sha256"):
                    r_sha = api.get_remote_sha256(
                        repo_id=self.dataset_repo,
                        repo_type="dataset",
                        filename=entry.remote_path,
                    )
                    if r_sha != entry.archive_sha256:
                        raise IntegrityCheckError(
                            f"Remote SHA-256 mismatch after upload for {entry.remote_path}: "
                            f"expected {entry.archive_sha256}, got {r_sha}"
                        )
                    entry.remote_sha256 = r_sha
                else:
                    entry.remote_sha256 = entry.archive_sha256

                entry.status = "synced"
                entry.synced_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                entry.next_retry_at = 0.0
                entry.last_error = ""
                self._persist_queue()
                synced_now.append(entry.item_id)
            except Exception as exc:
                delay = min(self.max_backoff_s, self.base_backoff_s * (2 ** max(0, entry.attempts - 1)))
                entry.status = "failed" if entry.attempts >= self.max_retries else "pending"
                entry.next_retry_at = now + delay
                entry.last_error = f"{type(exc).__name__}: {exc}"
                self._persist_queue()
                failed_now.append({"item_id": entry.item_id, "error": entry.last_error, "next_retry_s": delay})

        return {
            "synced": synced_now,
            "deduplicated_remote": skipped_dup,
            "failed": failed_now,
            "deferred_backoff": deferred_backoff,
            "pending_count": sum(1 for e in self._entries.values() if e.status in ("pending", "uploading")),
            "synced_count": sum(1 for e in self._entries.values() if e.status == "synced"),
        }

    def safe_prune_staged_copy(self, item_id: str, *, require_backup_exists: bool = True) -> bool:
        """Delete a staged archive ONLY after verified remote sync AND confirmation another copy exists.

        NEVER deletes the only existing copy of a recording.
        """
        entry = self._entries.get(item_id)
        if entry is None:
            return False
        if entry.status != "synced" or not entry.remote_sha256 or entry.remote_sha256 != entry.archive_sha256:
            return False
        if require_backup_exists:
            # Verify remote copy still exists with matching checksum before removing local staged zip
            if self._api_client is not None and hasattr(self._api_client, "get_remote_sha256"):
                r_sha = self._api_client.get_remote_sha256(
                    repo_id=self.dataset_repo,
                    repo_type="dataset",
                    filename=entry.remote_path,
                )
                if r_sha != entry.archive_sha256:
                    return False
            else:
                # Without verifiable remote confirmation, refuse deletion to preserve only copy
                return False
        local_p = Path(entry.local_path)
        if local_p.exists():
            local_p.unlink()
            return True
        return False

    def entries(self) -> List[SyncQueueEntry]:
        return list(self._entries.values())


# ---------------------------------------------------------------------------
# Public High-Level Private HF Operations (Backwards-Compatible + Hardened)
# ---------------------------------------------------------------------------


def bootstrap_private_repos(
    *,
    model_repo: str,
    dataset_repo: str,
    seed_model_path: Optional[Path] = Path("models/paper_bag_tacnet.npz"),
    seed_dataset_zip: Optional[Path] = Path("data/exports/paper_bag_joint_391.zip"),
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.ADMIN,
    api_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Create both private Hugging Face repos (admin role only) and verify private == True."""
    authorize_role_action(role, "bootstrap_repos", worker_context=False)
    api, _ = _require_hf_api(token, api_client=api_client, role=role)

    api.create_repo(repo_id=model_repo, repo_type="model", private=True, exist_ok=True)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=True, exist_ok=True)

    # Verify both repos are strictly private before uploading any seed data
    verify_repo_private(api, repo_id=model_repo, repo_type="model")
    verify_repo_private(api, repo_id=dataset_repo, repo_type="dataset")

    uploaded: List[str] = []
    if seed_model_path is not None and Path(seed_model_path).exists():
        mp = Path(seed_model_path)
        meta_p = mp.with_name(f"{mp.stem}_meta.json")
        ops = [_make_commit_add("models/paper_bag_tacnet.npz", str(mp), api)]
        uploaded.append("models/paper_bag_tacnet.npz")
        if meta_p.exists():
            ops.append(_make_commit_add("models/paper_bag_tacnet_meta.json", str(meta_p), api))
            uploaded.append("models/paper_bag_tacnet_meta.json")
        api.create_commit(
            repo_id=model_repo,
            repo_type="model",
            operations=ops,
            commit_message="Seed baseline TacNet-91Hz model for factory continuous training",
        )

    if seed_dataset_zip is not None and Path(seed_dataset_zip).exists():
        zp = Path(seed_dataset_zip)
        api.upload_file(
            path_or_fileobj=str(zp),
            path_in_repo=f"seed/{zp.name}",
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Seed baseline dataset bundle ({zp.name})",
        )
        uploaded.append(f"seed/{zp.name}")

    return {
        "model_repo": model_repo,
        "dataset_repo": dataset_repo,
        "private": True,
        "uploaded": uploaded,
    }


def pull_latest_model(
    *,
    model_repo: str,
    local_model_path: Path = Path("models/paper_bag_tacnet.npz"),
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.WORKER_MODEL_DOWNLOAD,
    api_client: Optional[Any] = None,
    expected_sha256: Optional[str] = None,
    verify_private: bool = True,
) -> Dict[str, Any]:
    """Download the latest promoted `TacNet-91Hz` model atomically from private HF."""
    is_worker = _coerce_role(role) in WORKER_ROLES
    authorize_role_action(role, "download_approved_model", worker_context=is_worker)
    if is_worker and token is not None:
        validate_token_not_admin_for_worker(token)

    if api_client is None:
        tok = token or load_hf_token(role=role, worker_context=is_worker)
        if not tok:
            return {"updated": False, "reason": "HF_TOKEN unset (using local model)", "path": str(local_model_path)}
        try:
            api, tok = _require_hf_api(tok, role=role, worker_context=is_worker)
        except Exception as exc:
            return {"updated": False, "reason": str(exc), "path": str(local_model_path)}
    else:
        api, tok = api_client, (token or "injected-backend-token")

    dest = Path(local_model_path)
    dest_meta = dest.with_name(f"{dest.stem}_meta.json")
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        if verify_private:
            verify_repo_private(api, repo_id=model_repo, repo_type="model")

        cached_npz = _download_from_backend(
            api=api,
            token=tok,
            repo_id=model_repo,
            repo_type="model",
            filename="models/paper_bag_tacnet.npz",
        )
        remote_sha = (
            api.get_remote_sha256(
                repo_id=model_repo, repo_type="model", filename="models/paper_bag_tacnet.npz"
            )
            if hasattr(api, "get_remote_sha256")
            else None
        )
        target_sha = expected_sha256 or remote_sha
        if target_sha:
            verify_file_sha256(cached_npz, target_sha)

        tmp_npz = dest.with_suffix(".npz.part")
        shutil.copy2(cached_npz, tmp_npz)
        tmp_npz.replace(dest)

        gen_num = None
        try:
            cached_meta = _download_from_backend(
                api=api,
                token=tok,
                repo_id=model_repo,
                repo_type="model",
                filename="models/paper_bag_tacnet_meta.json",
            )
            tmp_meta = dest_meta.with_suffix(".json.part")
            shutil.copy2(cached_meta, tmp_meta)
            tmp_meta.replace(dest_meta)
            meta_obj = json.loads(dest_meta.read_text(encoding="utf-8"))
            gen_num = meta_obj.get("model_generation")
        except Exception:
            pass
        return {
            "updated": True,
            "path": str(dest),
            "model_generation": gen_num,
            "repo_id": model_repo,
            "sha256": _sha256_file(dest),
        }
    except (RepoPrivacyError, IntegrityCheckError, CredentialPermissionError):
        raise
    except Exception as exc:
        return {
            "updated": False,
            "reason": f"Could not reach {model_repo} ({type(exc).__name__}); using local model",
            "path": str(local_model_path),
        }


def push_shift_dataset(
    shift_dir: Path,
    *,
    dataset_repo: str,
    worker_id: str,
    shift_id: str,
    mode: str = "collect",
    extra_files: Sequence[Path] = (),
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.WORKER_UPLOAD,
    api_client: Optional[Any] = None,
    allow_public: Optional[bool] = None,
    allow_overwrite: Optional[bool] = None,
) -> Dict[str, Any]:
    """Pack and upload one shift's episodes to the configured HF Dataset repo.

    Writes strictly under ``shifts/<date>/<shift_id>.zip`` (never modifying baseline
    ``paper_bag_joint_391.zip``, ``data/``, or ``README.md``). On public datasets (or when
    ``allow_overwrite=False``), prevents collisions with existing shift archives by
    deduplicating identical SHA-256 uploads and content-hash disambiguating updated archives.
    """
    authorize_role_action(role, "upload_shift_data", worker_context=True)
    api, _ = _require_hf_api(token, api_client=api_client, role=role, worker_context=True)

    eff_allow_public = is_public_dataset_repo(dataset_repo) if allow_public is None else bool(allow_public)
    verify_repo_private(api, repo_id=dataset_repo, repo_type="dataset", allow_public=eff_allow_public)

    eff_allow_overwrite = (not eff_allow_public) if allow_overwrite is None else bool(allow_overwrite)
    safe_sid = _sanitize_shift_id(shift_id)
    day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory(prefix="paxini_shift_push_") as td:
        zip_p = Path(td) / f"{safe_sid}.zip"
        meta = pack_shift_archive(
            shift_dir,
            zip_p,
            worker_id=worker_id,
            shift_id=safe_sid,
            mode=mode,
            extra_files=extra_files,
        )
        if meta["episode_count"] <= 0 and not extra_files:
            return {"uploaded": False, "reason": "No episodes recorded in shift", **meta}

        base_remote = _validate_shift_remote_path(f"shifts/{day_tag}/{safe_sid}.zip")
        remote_path = base_remote
        if not eff_allow_overwrite:
            zip_sha = str(meta["zip_sha256"]).lower()
            try:
                remote_existing = set(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset"))
            except Exception:
                # Fail-safe against silent overwrite if listing fails: use content-addressed filename
                remote_existing = {base_remote}
            if base_remote in remote_existing:
                _rver, r_sha = _get_remote_file_version(
                    api, repo_id=dataset_repo, repo_type="dataset", filename=base_remote
                )
                if r_sha and r_sha.lower() == zip_sha:
                    return {
                        "uploaded": False,
                        "deduplicated_remote": True,
                        "repo_id": dataset_repo,
                        "remote_path": base_remote,
                        **meta,
                    }
                # Collision with different content: never overwrite an existing shift archive!
                content_tag = (str(meta.get("shift_content_sha256") or "").strip().lower() or zip_sha)[:12]
                cand_short = _validate_shift_remote_path(f"shifts/{day_tag}/{safe_sid}_{content_tag}.zip")
                if cand_short in remote_existing:
                    # Deterministic content-addressed archive already exists remotely -> idempotent dedup!
                    return {
                        "uploaded": False,
                        "deduplicated_remote": True,
                        "repo_id": dataset_repo,
                        "remote_path": cand_short,
                        **meta,
                    }
                remote_path = cand_short

        remote_path = _validate_shift_remote_path(remote_path)
        api.upload_file(
            path_or_fileobj=str(zip_p),
            path_in_repo=remote_path,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload shift {safe_sid} ({meta['episode_count']} eps, worker={worker_id})",
        )
        if hasattr(api, "get_remote_sha256"):
            r_sha = api.get_remote_sha256(repo_id=dataset_repo, repo_type="dataset", filename=remote_path)
            if r_sha != meta["zip_sha256"]:
                raise IntegrityCheckError(f"Post-upload checksum mismatch for {remote_path}")
        return {
            "uploaded": True,
            "repo_id": dataset_repo,
            "remote_path": remote_path,
            **meta,
        }


def push_negative_dataset(
    neg_dir: Path,
    *,
    dataset_repo: str = DEFAULT_PUBLIC_DATASET_REPO,
    worker_id: str,
    shift_id: str,
    mode: str = "worker_negatives",
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.WORKER_UPLOAD,
    api_client: Optional[Any] = None,
    allow_public: Optional[bool] = None,
    allow_overwrite: Optional[bool] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Pack and upload one shift's isolated non-bread negatives to the HF Dataset repo.

    Writes strictly under ``negatives/<date>/<shift_id>.zip`` on the existing dataset repo
    (default public ``YiChuLau/paxini-paper-bag-tactile-91hz``), completely separate from
    ``shifts/<date>/<shift_id>.zip`` so bread loaders never read negatives as bread specimens.
    Does not create repos and does not modify dataset visibility. When ``dry_run=True``,
    packs and validates locally without uploading anything.
    """
    authorize_role_action(role, "upload_shift_data", worker_context=True)
    safe_sid = _sanitize_shift_id(shift_id)
    day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base_remote = _validate_negative_remote_path(f"negatives/{day_tag}/{safe_sid}.zip")

    with tempfile.TemporaryDirectory(prefix="paxini_neg_push_") as td:
        zip_p = Path(td) / f"{safe_sid}.zip"
        meta = pack_negative_archive(
            neg_dir,
            zip_p,
            worker_id=worker_id,
            shift_id=safe_sid,
            mode=mode,
        )
        if meta["episode_count"] <= 0:
            return {"uploaded": False, "dry_run": bool(dry_run), "reason": "No negative episodes recorded", **meta}
        if dry_run:
            return {
                "uploaded": False,
                "dry_run": True,
                "repo_id": dataset_repo,
                "remote_path": base_remote,
                **meta,
            }

        api, _ = _require_hf_api(token, api_client=api_client, role=role, worker_context=True)
        eff_allow_public = is_public_dataset_repo(dataset_repo) if allow_public is None else bool(allow_public)
        verify_repo_private(api, repo_id=dataset_repo, repo_type="dataset", allow_public=eff_allow_public)
        eff_allow_overwrite = (not eff_allow_public) if allow_overwrite is None else bool(allow_overwrite)

        remote_path = base_remote
        if not eff_allow_overwrite:
            zip_sha = str(meta["zip_sha256"]).lower()
            try:
                remote_existing = set(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset"))
            except Exception:
                remote_existing = {base_remote}
            if base_remote in remote_existing:
                _rver, r_sha = _get_remote_file_version(
                    api, repo_id=dataset_repo, repo_type="dataset", filename=base_remote
                )
                if r_sha and r_sha.lower() == zip_sha:
                    return {
                        "uploaded": False,
                        "deduplicated_remote": True,
                        "repo_id": dataset_repo,
                        "remote_path": base_remote,
                        **meta,
                    }
                content_tag = (str(meta.get("negative_content_sha256") or "").strip().lower() or zip_sha)[:12]
                cand_short = _validate_negative_remote_path(f"negatives/{day_tag}/{safe_sid}_{content_tag}.zip")
                if cand_short in remote_existing:
                    return {
                        "uploaded": False,
                        "deduplicated_remote": True,
                        "repo_id": dataset_repo,
                        "remote_path": cand_short,
                        **meta,
                    }
                remote_path = cand_short

        remote_path = _validate_negative_remote_path(remote_path)
        api.upload_file(
            path_or_fileobj=str(zip_p),
            path_in_repo=remote_path,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload negative controls {safe_sid} ({meta['episode_count']} negs, worker={worker_id})",
        )
        if hasattr(api, "get_remote_sha256"):
            r_sha = api.get_remote_sha256(repo_id=dataset_repo, repo_type="dataset", filename=remote_path)
            if r_sha != meta["zip_sha256"]:
                raise IntegrityCheckError(f"Post-upload checksum mismatch for {remote_path}")
        return {
            "uploaded": True,
            "repo_id": dataset_repo,
            "remote_path": remote_path,
            **meta,
        }


def _get_remote_file_version(
    api: Any,
    *,
    repo_id: str,
    repo_type: str,
    filename: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(remote_version_token, remote_sha256)`` for reliable content-version reconciliation.

    Supports both ``LocalStagingHFBackend`` (``.get_remote_sha256``) and ``huggingface_hub.HfApi``
    (``.get_paths_info`` / ``repo_info.sha``). Returns ``(None, None)`` if version metadata is
    unavailable so callers fail safe by re-downloading and comparing content hashes.
    """
    if hasattr(api, "get_remote_sha256"):
        try:
            r_sha = api.get_remote_sha256(repo_id=repo_id, repo_type=repo_type, filename=filename)
            if r_sha:
                s = str(r_sha).strip().lower()
                return (f"sha256:{s}", s)
        except Exception:
            pass
    if hasattr(api, "get_paths_info"):
        try:
            infos = api.get_paths_info(repo_id=repo_id, paths=[filename], repo_type=repo_type)
            if infos:
                info = infos[0]
                lfs = getattr(info, "lfs", None)
                lfs_sha = None
                if isinstance(lfs, dict):
                    lfs_sha = lfs.get("sha256")
                elif lfs is not None:
                    lfs_sha = getattr(lfs, "sha256", None)
                if lfs_sha:
                    s = str(lfs_sha).strip().lower()
                    return (f"sha256:{s}", s)
                blob_id = getattr(info, "blob_id", None)
                if blob_id:
                    return (f"blob:{blob_id}", None)
                last_commit = getattr(info, "last_commit", None)
                oid = getattr(last_commit, "oid", None) if last_commit is not None else None
                if oid:
                    return (f"commit:{oid}", None)
        except Exception:
            pass
    try:
        rinfo = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        rev = getattr(rinfo, "sha", None)
        if rev:
            return (f"rev:{rev}:{filename}", None)
    except Exception:
        pass
    return (None, None)


def _atomic_download_verified_zip(
    *,
    api: Any,
    token: Optional[str],
    repo_id: str,
    repo_type: str,
    remote_filename: str,
    local_path: Path,
    expected_sha256: Optional[str] = None,
) -> str:
    """Download a remote `.zip` into an isolated `.part` file, verify SHA-256 + zip integrity, and replace atomically."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = local_path.with_name(f".{local_path.name}.part.{os.getpid()}")
    try:
        cached = _download_from_backend(
            api=api,
            token=token,
            repo_id=repo_id,
            repo_type=repo_type,
            filename=remote_filename,
        )
        if expected_sha256:
            verify_file_sha256(cached, expected_sha256)
        with Path(cached).open("rb") as src_fh, tmp_p.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1 << 20)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        if expected_sha256:
            verify_file_sha256(tmp_p, expected_sha256)
        if not zipfile.is_zipfile(tmp_p):
            raise IntegrityCheckError(f"Downloaded archive is not a valid zip file: {remote_filename}")
        with zipfile.ZipFile(tmp_p, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise IntegrityCheckError(
                    f"Corrupted zip member {bad_member!r} inside {remote_filename}"
                )
        os.replace(tmp_p, local_path)
        return _sha256_file(local_path)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass


def _check_repo_info_privacy(
    info: Any,
    *,
    repo_id: str,
    repo_type: str = "dataset",
    allow_public: Optional[bool] = None,
) -> bool:
    """Validate privacy flag on a fetched ``repo_info`` object (fail-closed)."""
    is_private = getattr(info, "private", None)
    eff_allow_public = False
    if repo_type == "dataset":
        eff_allow_public = is_public_dataset_repo(repo_id) if allow_public is None else bool(allow_public)
    if eff_allow_public:
        if not isinstance(is_private, bool):
            raise RepoPrivacyError(
                f"Cannot verify repo metadata of {repo_type} repo {repo_id!r}: private={is_private!r}."
            )
        return True
    if is_private is not True:
        raise RepoPrivacyError(
            f"Refusing upload to {repo_type} repo {repo_id!r}: private={is_private!r} (must be strictly True)."
        )
    return True


def _fetch_repo_snapshot(
    api: Any,
    *,
    repo_id: str,
    repo_type: str = "dataset",
    allow_public: Optional[bool] = None,
) -> Tuple[Optional[str], Dict[str, Tuple[Optional[str], Optional[str], Optional[int]]]]:
    """Verify repo privacy and fetch ``(dataset_revision, siblings_meta)`` in one API call.

    ``siblings_meta`` maps ``rfilename -> (remote_version_token, remote_sha256, size_bytes)``
    when the backend exposes sibling metadata (e.g. ``HfApi.repo_info(..., files_metadata=True)``),
    eliminating per-file ``get_paths_info()`` round trips.
    """
    if not repo_id or not str(repo_id).strip():
        raise RepoPrivacyError("Empty repository ID — cannot verify privacy (fail-closed).")
    try:
        try:
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True)
        except TypeError:
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    except Exception as exc:
        raise RepoPrivacyError(
            f"Cannot verify privacy of {repo_type} repo {repo_id!r} ({type(exc).__name__}: {exc}). "
            "Upload aborted (fail-closed)."
        ) from exc

    _check_repo_info_privacy(info, repo_id=repo_id, repo_type=repo_type, allow_public=allow_public)

    raw_rev = getattr(info, "sha", None)
    remote_revision = str(raw_rev).strip() if isinstance(raw_rev, str) and raw_rev.strip() else None

    siblings_meta: Dict[str, Tuple[Optional[str], Optional[str], Optional[int]]] = {}
    siblings = getattr(info, "siblings", None)
    if isinstance(siblings, (list, tuple)):
        for sib in siblings:
            rf = getattr(sib, "rfilename", None)
            if not isinstance(rf, str) or not rf:
                continue
            lfs = getattr(sib, "lfs", None)
            lfs_sha = None
            if isinstance(lfs, dict):
                lfs_sha = lfs.get("sha256")
            elif lfs is not None:
                lfs_sha = getattr(lfs, "sha256", None)
            blob_id = getattr(sib, "blob_id", None)
            raw_size = getattr(sib, "size", None)
            size_int = int(raw_size) if isinstance(raw_size, int) and not isinstance(raw_size, bool) else None
            if isinstance(lfs_sha, str) and lfs_sha.strip():
                s_sha = lfs_sha.strip().lower()
                siblings_meta[rf] = (f"sha256:{s_sha}", s_sha, size_int)
            elif isinstance(blob_id, str) and blob_id.strip():
                siblings_meta[rf] = (f"blob:{blob_id.strip()}", None, size_int)
            else:
                siblings_meta[rf] = (None, None, size_int)
    return remote_revision, siblings_meta


def pull_all_shifts(
    *,
    dataset_repo: str,
    inbox_dir: Path = Path("data/factory_inbox"),
    include_seed: bool = True,
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.CENTRAL_TRAINING,
    api_client: Optional[Any] = None,
    allow_public: Optional[bool] = None,
    prune_superseded: bool = True,
) -> Dict[str, Any]:
    """Incrementally download & reconcile all shift `.zip` archives by revision + per-file SHA-256.

    Supports tokenless (anonymous) pulls against the configured public dataset repo
    (``YiChuLau/paxini-paper-bag-tactile-91hz`` or ``allow_public=True``). Only downloads
    archives under ``shifts/*.zip`` (and ``seed/*.zip`` when ``include_seed=True``), never
    treating root ``paper_bag_joint_391.zip``, ``data/``, or ``README.md`` as worker shifts.

    Keyed on the HF dataset revision (``repo_info.sha``) and per-file SHA-256 hashes in
    ``.pull_sync_state.json``:
      - Uses a single ``repo_info(..., files_metadata=True)`` call when supported to obtain
        revision + per-file LFS SHA-256s without querying every file individually.
      - When the dataset revision is unchanged and local files match their recorded size/mtime/inode
        and hashes, skips re-downloading, per-file API queries, and redundant full-file hashing.
      - When the revision changed, downloads only new or modified files via verified atomic
        ``.part`` swap and persists ``.pull_sync_state.json`` atomically after each file so
        interrupted runs resume cleanly.
      - Set ``prune_superseded=False`` to guarantee no local archive is ever unlinked.
    """
    authorize_role_action(role, "download_shift_data", worker_context=False)
    eff_allow_public = is_public_dataset_repo(dataset_repo) if allow_public is None else bool(allow_public)
    api, tok = _require_hf_api(
        token,
        api_client=api_client,
        role=role,
        allow_anonymous=eff_allow_public,
    )
    remote_revision, siblings_meta = _fetch_repo_snapshot(
        api,
        repo_id=dataset_repo,
        repo_type="dataset",
        allow_public=eff_allow_public,
    )

    inbox = Path(inbox_dir)
    shifts_dir = inbox / "shifts"
    seed_dir = inbox / "seed"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=True, exist_ok=True)
    state_path = inbox / ".pull_sync_state.json"

    pull_state: Dict[str, Any] = {"schema": "paxini_pull_sync_state_v1", "repo_id": dataset_repo, "files": {}}
    if state_path.exists():
        try:
            loaded_state = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded_state, dict) and isinstance(loaded_state.get("files"), dict):
                pull_state = loaded_state
        except Exception:
            pass
    files_state: Dict[str, Dict[str, Any]] = dict(pull_state.get("files", {}))

    prev_revision = str(pull_state.get("dataset_revision") or "").strip() or None
    prev_repo_id = str(pull_state.get("repo_id") or "").strip()
    prev_include_seed = pull_state.get("include_seed")
    revision_unchanged = bool(
        remote_revision
        and prev_revision == remote_revision
        and prev_repo_id == dataset_repo
        and (prev_include_seed is None or bool(prev_include_seed) == bool(include_seed))
    )

    if siblings_meta:
        repo_files = sorted(siblings_meta.keys())
    else:
        repo_files = sorted(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset"))
    shift_rfs = [
        rf
        for rf in repo_files
        if rf.startswith("shifts/")
        and rf.endswith(".zip")
        and ".." not in Path(rf).parts
        and Path(rf).name.lower() not in PROTECTED_DATASET_FILENAMES
    ]
    seed_rfs = [
        rf
        for rf in repo_files
        if include_seed
        and rf.startswith("seed/")
        and rf.endswith(".zip")
        and ".." not in Path(rf).parts
    ]

    # Detect basename collisions across different shift subdirectories so distinct remote paths never clobber each other
    basename_counts: Dict[str, int] = {}
    for rf in shift_rfs:
        bn = Path(rf).name
        basename_counts[bn] = basename_counts.get(bn, 0) + 1

    def _local_shift_path(rf: str) -> Path:
        bn = Path(rf).name
        if basename_counts.get(bn, 0) <= 1:
            return shifts_dir / bn
        rel_sub = rf[len("shifts/") :].replace("/", "__")
        return shifts_dir / rel_sub

    active_local_paths: Set[Path] = {
        _local_shift_path(rf).resolve() for rf in shift_rfs
    } | {
        (seed_dir / Path(rf).name).resolve() for rf in seed_rfs
    }

    downloaded_shifts: List[Path] = []
    updated_shifts: List[Path] = []
    downloaded_seeds: List[Path] = []
    seen_hashes: Set[str] = set()
    skipped_duplicates: List[str] = []
    file_sha256_by_path: Dict[str, str] = {}
    downloaded_count = 0
    reused_count = 0
    state_dirty = False

    def _persist_progress(*, completed: bool = False) -> None:
        nonlocal state_dirty
        pull_state["schema"] = "paxini_pull_sync_state_v1"
        pull_state["repo_id"] = dataset_repo
        pull_state["include_seed"] = bool(include_seed)
        pull_state["files"] = files_state
        pull_state["updated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if completed:
            if remote_revision:
                pull_state["dataset_revision"] = remote_revision
            pull_state.pop("in_progress_revision", None)
        else:
            if remote_revision:
                pull_state["in_progress_revision"] = remote_revision
        _atomic_write_json(state_path, pull_state)
        state_dirty = False

    def _prune_superseded_local(prev_rec: Mapping[str, Any], new_local_p: Path) -> None:
        if not prune_superseded:
            return
        old_str = str(prev_rec.get("local_path") or "").strip()
        if not old_str:
            return
        old_p = Path(old_str)
        try:
            old_res = old_p.resolve()
            new_res = new_local_p.resolve()
        except OSError:
            return
        if old_res != new_res and old_res not in active_local_paths and old_p.exists():
            try:
                old_p.unlink()
            except OSError:
                pass

    def _stat_record(p: Path) -> Tuple[int, int, int, int]:
        st = p.stat()
        return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino))

    def _reconcile_archive(rf: str, local_p: Path) -> Tuple[str, bool]:
        nonlocal downloaded_count, reused_count, state_dirty
        prev = files_state.get(rf) or {}
        sib_entry = siblings_meta.get(rf)
        if sib_entry is not None and (sib_entry[0] is not None or sib_entry[1] is not None):
            remote_ver, remote_sha = sib_entry[0], sib_entry[1]
        elif revision_unchanged and prev.get("remote_version") and prev.get("local_sha256"):
            remote_ver = str(prev["remote_version"])
            remote_sha = str(prev["local_sha256"]).strip().lower()
        else:
            remote_ver, remote_sha = _get_remote_file_version(
                api, repo_id=dataset_repo, repo_type="dataset", filename=rf
            )

        need_download = True
        local_sha = ""
        if local_p.exists():
            try:
                st_size, st_mtime_ns, st_ctime_ns, st_ino = _stat_record(local_p)
            except OSError:
                st_size, st_mtime_ns, st_ctime_ns, st_ino = (-1, -1, -1, -1)

            prev_sha = str(prev.get("local_sha256") or "").strip().lower()
            prev_ver = prev.get("remote_version")
            stat_matches = (
                bool(prev_sha)
                and str(prev.get("local_path") or "") == str(local_p)
                and prev.get("local_size") == st_size
                and prev.get("local_mtime_ns") == st_mtime_ns
                and prev.get("local_ctime_ns") == st_ctime_ns
                and prev.get("local_ino") == st_ino
            )
            remote_matches_prev = (
                (remote_sha is not None and prev_sha == remote_sha)
                or (
                    remote_sha is None
                    and remote_ver is not None
                    and prev_ver == remote_ver
                )
            )
            if stat_matches and remote_matches_prev:
                local_sha = prev_sha
                need_download = False
                reused_count += 1
            elif zipfile.is_zipfile(local_p):
                try:
                    local_sha = _sha256_file(local_p)
                except OSError:
                    local_sha = ""
                if (
                    local_sha
                    and remote_ver is not None
                    and prev_ver == remote_ver
                    and prev_sha == local_sha
                    and (remote_sha is None or local_sha == remote_sha)
                ) or (local_sha and remote_sha is not None and local_sha == remote_sha):
                    need_download = False
                    reused_count += 1
                    files_state[rf] = {
                        "remote_version": remote_ver or f"sha256:{local_sha}",
                        "local_sha256": local_sha,
                        "local_path": str(local_p),
                        "local_size": st_size,
                        "local_mtime_ns": st_mtime_ns,
                        "local_ctime_ns": st_ctime_ns,
                        "local_ino": st_ino,
                        "updated_at_utc": str(prev.get("updated_at_utc") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
                    }
                    state_dirty = True
                    _persist_progress(completed=False)
                    _prune_superseded_local(prev, local_p)

        was_updated = False
        if need_download:
            prev_sha_before = local_sha
            local_sha = _atomic_download_verified_zip(
                api=api,
                token=tok,
                repo_id=dataset_repo,
                repo_type="dataset",
                remote_filename=rf,
                local_path=local_p,
                expected_sha256=remote_sha,
            )
            downloaded_count += 1
            was_updated = (local_sha != prev_sha_before)
            st_size, st_mtime_ns, st_ctime_ns, st_ino = _stat_record(local_p)
            files_state[rf] = {
                "remote_version": remote_ver or f"sha256:{local_sha}",
                "local_sha256": local_sha,
                "local_path": str(local_p),
                "local_size": st_size,
                "local_mtime_ns": st_mtime_ns,
                "local_ctime_ns": st_ctime_ns,
                "local_ino": st_ino,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            state_dirty = True
            _persist_progress(completed=False)
            _prune_superseded_local(prev, local_p)
        else:
            _prune_superseded_local(prev, local_p)

        if local_sha:
            file_sha256_by_path[str(local_p)] = local_sha
        return local_sha, was_updated

    for rf in shift_rfs:
        local_p = _local_shift_path(rf)
        f_sha, was_updated = _reconcile_archive(rf, local_p)
        if was_updated:
            updated_shifts.append(local_p)
        if f_sha in seen_hashes:
            skipped_duplicates.append(rf)
            continue
        seen_hashes.add(f_sha)
        downloaded_shifts.append(local_p)

    for rf in seed_rfs:
        local_p = seed_dir / Path(rf).name
        _reconcile_archive(rf, local_p)
        downloaded_seeds.append(local_p)

    if (
        state_dirty
        or (remote_revision and pull_state.get("dataset_revision") != remote_revision)
        or pull_state.get("in_progress_revision") is not None
        or pull_state.get("include_seed") != bool(include_seed)
    ):
        _persist_progress(completed=True)

    return {
        "repo_id": dataset_repo,
        "dataset_revision": remote_revision,
        "revision_unchanged": bool(revision_unchanged and downloaded_count == 0),
        "downloaded_count": downloaded_count,
        "reused_count": reused_count,
        "shift_zips": downloaded_shifts,
        "updated_shifts": updated_shifts,
        "reconciled_count": len(updated_shifts),
        "seed_zips": downloaded_seeds,
        "skipped_duplicates": skipped_duplicates,
        "file_sha256_by_path": file_sha256_by_path,
    }


def publish_promoted_model(
    *,
    model_repo: str,
    model_path: Path,
    meta_path: Path,
    generation: int,
    archive_path: Optional[Path] = None,
    evolution_log_path: Optional[Path] = None,
    report_md_path: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.MODEL_PUBLICATION,
    api_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Commit promoted Gen-(N+1) weights, archive, registry, evolution log & report to private HF Model repo.

    Strictly rejects worker roles (`worker_upload`, `worker_model_download`) and non-private repos.
    """
    authorize_role_action(role, "publish_central_model", worker_context=False)
    api, _ = _require_hf_api(token, api_client=api_client, role=role)
    verify_repo_private(api, repo_id=model_repo, repo_type="model")

    ops = [
        _make_commit_add("models/paper_bag_tacnet.npz", str(model_path), api),
        _make_commit_add("models/paper_bag_tacnet_meta.json", str(meta_path), api),
    ]
    if archive_path is not None and Path(archive_path).exists():
        ops.append(_make_commit_add(f"models/archive/{Path(archive_path).name}", str(archive_path), api))
    if evolution_log_path is not None and Path(evolution_log_path).exists():
        ops.append(_make_commit_add("models/evolution_log.json", str(evolution_log_path), api))
    if registry_path is not None and Path(registry_path).exists():
        ops.append(_make_commit_add("models/model_registry.json", str(registry_path), api))
    if report_md_path is not None and Path(report_md_path).exists():
        ops.append(_make_commit_add("README.md", str(report_md_path), api))

    info = api.create_commit(
        repo_id=model_repo,
        repo_type="model",
        operations=ops,
        commit_message=f"Promote TacNet-91Hz Gen {generation} (passed No-Regression Gate)",
    )
    return {
        "published": True,
        "repo_id": model_repo,
        "generation": int(generation),
        "artifact_sha256": _sha256_file(Path(model_path)),
        "commit_url": str(getattr(info, "commit_url", "")),
    }
