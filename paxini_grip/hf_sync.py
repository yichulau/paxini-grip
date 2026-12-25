"""Private Hugging Face Hub Sync Bridge, Credential Separation & Durable Queue (Section 15).

Connects factory-worker MacBooks (4-tip PaXini GEN4 gloves + optional webcam) to a central
continuous-training server using two **private** Hugging Face repositories:

- Private Dataset repo (`YiChuLau/paxini-factory-shifts` / `PAXINI_HF_DATASET_REPO`)
- Private Model repo (`YiChuLau/paxini-factory-model` / `PAXINI_HF_MODEL_REPO`)

Hardening guarantees:
  1. **Fail-Closed Privacy Gate (`verify_repo_private`)**: verifies ``repo_info.private is True``
     BEFORE any factory data upload or model publication. Public or unverifiable repos abort.
  2. **Role & Credential Separation (`CredentialRole`)**:
       - ``worker_upload``          : upload shift/episode data ONLY (never publish models)
       - ``worker_model_download``  : download approved models ONLY (never upload or publish)
       - ``central_training``       : read shift datasets & models for training
       - ``model_publication``      : publish promoted models & registry entries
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
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import zipfile

from .vision_vlm import _read_dotenv

DEFAULT_ENV_MODEL_REPO = "PAXINI_HF_MODEL_REPO"
DEFAULT_ENV_DATASET_REPO = "PAXINI_HF_DATASET_REPO"
DEFAULT_FACTORY_MODEL_REPO = "YiChuLau/paxini-factory-model"
DEFAULT_FACTORY_DATASET_REPO = "YiChuLau/paxini-factory-shifts"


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


def _require_hf_api(
    token: Optional[str] = None,
    *,
    api_client: Optional[Any] = None,
    role: Optional[CredentialRole | str] = None,
    worker_context: bool = False,
):
    if worker_context and token is not None:
        validate_token_not_admin_for_worker(token)
    if api_client is not None:
        return api_client, (token or "injected-backend-token")
    tok = token or load_hf_token(role=role, worker_context=worker_context)
    if not tok:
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
    return HfApi(token=tok), tok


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
) -> bool:
    """Fail-closed repository privacy verification BEFORE any upload or publication.

    Raises ``RepoPrivacyError`` if the repository is public (`private != True`) or if
    privacy status cannot be verified (network/API failure or missing `private` attribute).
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

    manifest_p = src / "manifest.json"
    ep_count = 0
    episode_ids: List[str] = []
    content_hashes: List[str] = []
    if manifest_p.exists():
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            eps = man.get("episodes", [])
            ep_count = len(eps)
            episode_ids = [str(e.get("episode_id")) for e in eps if e.get("episode_id")]
            content_hashes = [str(e.get("content_sha256")) for e in eps if e.get("content_sha256")]
        except Exception:
            ep_count = 0

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.part")

    files_written = 0
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                arc = p.relative_to(src).as_posix()
                zf.write(p, arcname=arc)
                files_written += 1
        for ef in extra_files:
            ep_path = Path(ef)
            if ep_path.exists() and ep_path.is_file():
                zf.write(ep_path, arcname=f"session_logs/{ep_path.name}")
                files_written += 1

        meta = {
            "schema": "paxini_factory_shift_v2",
            "packed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "worker_id": str(worker_id or "worker"),
            "shift_id": str(shift_id),
            "mode": str(mode),
            "episode_count": int(ep_count),
            "episode_ids": episode_ids,
            "content_hashes": content_hashes,
            "file_count": int(files_written),
        }
        zf.writestr("shift_meta.json", json.dumps(meta, indent=2))

    tmp_zip.replace(out_zip)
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
    """Unpack shift `.zip` archives deterministically with SHA-256 verification."""
    root = Path(extract_root)
    root.mkdir(parents=True, exist_ok=True)
    dataset_dirs: List[Path] = []
    for zpath in sorted(Path(p) for p in archive_zips):
        if not zpath.exists() or not zipfile.is_zipfile(zpath):
            continue
        z_sha = _sha256_file(zpath)
        if expected_sha256_map and zpath.name in expected_sha256_map:
            verify_file_sha256(zpath, expected_sha256_map[zpath.name])

        dest = root / zpath.stem
        marker = dest / ".unpacked_sha256"
        if not (dest.exists() and marker.exists() and marker.read_text(encoding="utf-8").strip() == z_sha):
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(dest)
            marker.write_text(z_sha, encoding="utf-8")
        if (dest / "manifest.json").exists() or (dest / "merged_manifest.json").exists():
            dataset_dirs.append(dest)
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
        shutil.copy2(Path(path_or_fileobj), dest)
        sha = _sha256_file(dest)
        dest.with_name(dest.name + ".sha256").write_text(sha, encoding="utf-8")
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
    token: str,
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
            token=token,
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "episode_ids": list(self.episode_ids),
            "content_hashes": list(self.content_hashes),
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
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.max_retries = int(max_retries)
        self.min_free_bytes = int(min_free_bytes)
        self._clock = clock_fn

        self._entries: Dict[str, SyncQueueEntry] = {}
        self._seen_episode_ids: Set[str] = set()
        self._seen_content_hashes: Set[str] = set()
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
            zip_sha = str(meta["zip_sha256"])

            # Duplicate prevention by archive checksum, raw tactile content hashes,
            # or globally-unique episode IDs (namespacing legacy short local `ep_0001` IDs by shift_id)
            def _is_legacy_local_ep_id(eid: str) -> bool:
                return eid.startswith("ep_") and len(eid) <= 8 and eid[3:].isdigit()

            scoped_ep_ids = [
                f"{shift_id}:{eid}" if _is_legacy_local_ep_id(eid) else eid for eid in ep_ids
            ]

            is_dup = False
            if zip_sha in self._seen_content_hashes:
                is_dup = True
            elif c_hashes and all(ch in self._seen_content_hashes for ch in c_hashes):
                is_dup = True
            elif scoped_ep_ids and all(eid in self._seen_episode_ids for eid in scoped_ep_ids):
                is_dup = True

            if is_dup:
                return {
                    "enqueued": False,
                    "duplicate": True,
                    "reason": "Duplicate archive/episodes already queued or synced",
                    "zip_sha256": zip_sha,
                }

            # Persist atomically under a unique content-addressed filename so re-enqueuing
            # the same shift_id with new episodes can never collide with an earlier queued batch
            staged_zip = self.staged_dir / f"{shift_id}_{zip_sha[:12]}.zip"
            os.replace(tmp_zip, staged_zip)

        day = day_tag or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        remote_path = f"shifts/{day}/{shift_id}_{zip_sha[:12]}.zip"
        entry = SyncQueueEntry(
            item_id=f"{shift_id}_{zip_sha[:12]}",
            episode_ids=scoped_ep_ids,
            content_hashes=c_hashes,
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
        # Fail-closed privacy gate BEFORE any upload
        verify_repo_private(api, repo_id=self.dataset_repo, repo_type="dataset")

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

            # Remote idempotency check: if identical remote_path already exists with matching sha256, mark synced
            if entry.remote_path in remote_existing:
                remote_sha = (
                    api.get_remote_sha256(
                        repo_id=self.dataset_repo, repo_type="dataset", filename=entry.remote_path
                    )
                    if hasattr(api, "get_remote_sha256")
                    else entry.archive_sha256
                )
                if remote_sha == entry.archive_sha256:
                    entry.status = "synced"
                    entry.remote_sha256 = remote_sha
                    entry.synced_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    entry.last_error = ""
                    self._persist_queue()
                    skipped_dup.append(entry.item_id)
                    continue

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
) -> Dict[str, Any]:
    """Pack and upload one shift's episodes to the private HF Dataset repo (fail-closed privacy)."""
    authorize_role_action(role, "upload_shift_data", worker_context=True)
    api, _ = _require_hf_api(token, api_client=api_client, role=role, worker_context=True)

    # Mandatory fail-closed privacy check BEFORE any factory data upload
    verify_repo_private(api, repo_id=dataset_repo, repo_type="dataset")

    day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory(prefix="paxini_shift_push_") as td:
        zip_p = Path(td) / f"{shift_id}.zip"
        meta = pack_shift_archive(
            shift_dir,
            zip_p,
            worker_id=worker_id,
            shift_id=shift_id,
            mode=mode,
            extra_files=extra_files,
        )
        if meta["episode_count"] <= 0 and not extra_files:
            return {"uploaded": False, "reason": "No episodes recorded in shift", **meta}
        remote_path = f"shifts/{day_tag}/{shift_id}.zip"
        api.upload_file(
            path_or_fileobj=str(zip_p),
            path_in_repo=remote_path,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload shift {shift_id} ({meta['episode_count']} eps, worker={worker_id})",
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


def pull_all_shifts(
    *,
    dataset_repo: str,
    inbox_dir: Path = Path("data/factory_inbox"),
    include_seed: bool = True,
    token: Optional[str] = None,
    role: CredentialRole | str = CredentialRole.CENTRAL_TRAINING,
    api_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Incrementally download all shift `.zip` archives with checksum verification & dedup."""
    authorize_role_action(role, "download_shift_data", worker_context=False)
    api, tok = _require_hf_api(token, api_client=api_client, role=role)
    verify_repo_private(api, repo_id=dataset_repo, repo_type="dataset")

    inbox = Path(inbox_dir)
    shifts_dir = inbox / "shifts"
    seed_dir = inbox / "seed"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=True, exist_ok=True)

    repo_files = api.list_repo_files(repo_id=dataset_repo, repo_type="dataset")
    downloaded_shifts: List[Path] = []
    downloaded_seeds: List[Path] = []
    seen_hashes: Set[str] = set()
    skipped_duplicates: List[str] = []

    for rf in sorted(repo_files):
        if rf.startswith("shifts/") and rf.endswith(".zip"):
            local_p = shifts_dir / Path(rf).name
            if not local_p.exists():
                cached = _download_from_backend(
                    api=api, token=tok, repo_id=dataset_repo, repo_type="dataset", filename=rf
                )
                if hasattr(api, "get_remote_sha256"):
                    r_sha = api.get_remote_sha256(repo_id=dataset_repo, repo_type="dataset", filename=rf)
                    if r_sha:
                        verify_file_sha256(cached, r_sha)
                tmp_p = local_p.with_suffix(".zip.part")
                shutil.copy2(cached, tmp_p)
                tmp_p.replace(local_p)
            f_sha = _sha256_file(local_p)
            if f_sha in seen_hashes:
                skipped_duplicates.append(rf)
                continue
            seen_hashes.add(f_sha)
            downloaded_shifts.append(local_p)
        elif include_seed and rf.startswith("seed/") and rf.endswith(".zip"):
            local_p = seed_dir / Path(rf).name
            if not local_p.exists():
                cached = _download_from_backend(
                    api=api, token=tok, repo_id=dataset_repo, repo_type="dataset", filename=rf
                )
                if hasattr(api, "get_remote_sha256"):
                    r_sha = api.get_remote_sha256(repo_id=dataset_repo, repo_type="dataset", filename=rf)
                    if r_sha:
                        verify_file_sha256(cached, r_sha)
                tmp_p = local_p.with_suffix(".zip.part")
                shutil.copy2(cached, tmp_p)
                tmp_p.replace(local_p)
            downloaded_seeds.append(local_p)

    return {
        "repo_id": dataset_repo,
        "shift_zips": downloaded_shifts,
        "seed_zips": downloaded_seeds,
        "skipped_duplicates": skipped_duplicates,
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
