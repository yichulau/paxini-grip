"""One-click macOS worker lifecycle, admin provisioning, model integrity & rollback.

Separates **administrative provisioning** from **everyday worker operation**:

- **Admin provisioning** (`provision_worker` / `paxini-grip provision-worker`):
  Configures `device_id`, `site_id`, optional private Hugging Face model/dataset
  repo IDs, optional private HF token (stored ONLY in a `0o600` credentials file
  inside a `0o700` secrets directory or macOS Keychain — never in worker config,
  never entered by workers, never logged), default language, and product catalog.
- **Everyday worker startup** (`run_worker_startup` / `Paxini Grip.app`):
  Double-click launch -> zero terminal, zero manual Python/venv/API keys/serial ports:
  1. Automatic environment validation (Python, required packages, rerun, paxini_grip,
     writable data/cache/log dirs, disk space).
  2. Automatic non-blocking, offline-compatible update check (versioned manifest).
  3. Automatic model loading from atomic versioned releases or offline cache, with
     SHA-256 + `TacNet91Hz` structural integrity check and automatic rollback on
     corrupted update or failed self-test.
  4. Automatic glove discovery & reconnection hook via `worker_hardware`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

import numpy as np

from . import __version__ as APP_VERSION
from .blind_classifier import REQUIRED_WEIGHT_KEYS, EpisodeTensors, TacNet91Hz
from .hf_sync import pull_latest_model
from .worker_hardware import (
    GloveConnectionSupervisor,
    HardwareAutoDetector,
    RecoveryStatus,
    SafeCalibrationManager,
)

DEFAULT_PRODUCT_CATALOG: Tuple[str, ...] = (
    "flaky_croissant",
    "fresh_soft_bun",
    "stale_baguette",
    "pretzel",
    "raw_dough",
    "fake_foam",
    "water_bottle",
)

# Worker Mode is fully localised for en / zh / ms / id (paxini_grip.i18n); legacy codes fall back to English.
SUPPORTED_LANGUAGES: Tuple[str, ...] = ("en", "zh", "ms", "id", "vi", "es", "fr")


def _normalize_provisioned_language(lang: Optional[str]) -> str:
    """Store Worker Mode languages canonically (``id-ID`` -> ``id``); keep legacy vi/es/fr verbatim."""
    from .i18n import is_supported_language, normalize_language

    raw = str(lang or "en").strip() or "en"
    return normalize_language(raw) if is_supported_language(raw) else raw
KEYCHAIN_SERVICE_NAME = "com.paxini.grip.worker.hf_token"
ENV_WORKER_HOME = "PAXINI_WORKER_HOME"
ONE_TIME_PROVISION_FILENAME = "paxini_provision.json"
ONE_TIME_PROVISION_SCHEMA = "paxini_one_time_provision_v1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, mode: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    if mode is not None and os.name != "nt":
        os.chmod(tmp, mode)
    tmp.replace(path)
    if mode is not None and os.name != "nt":
        os.chmod(path, mode)


def _atomic_symlink(link_path: Path, target: Path) -> None:
    """Atomically switch a release pointer (symlink on POSIX; symlink or atomic pointer file on Windows)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()

    is_win = sys.platform == "win32" or os.name == "nt"
    try:
        if is_win:
            os.symlink(str(target), str(tmp_link), target_is_directory=True)
            if link_path.is_symlink():
                link_path.unlink()
        else:
            os.symlink(str(target), str(tmp_link))
        os.replace(str(tmp_link), str(link_path))
        return
    except (OSError, NotImplementedError):
        try:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
        except OSError:
            pass
        if not is_win:
            raise

    # Windows non-admin fallback (WinError 1314 without Developer Mode): atomic UTF-8 pointer file.
    with tmp_link.open("w", encoding="utf-8") as fh:
        fh.write(str(Path(target).resolve()) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    if link_path.is_symlink():
        link_path.unlink()
    os.replace(str(tmp_link), str(link_path))


def _resolve_release_pointer(link_path: Path) -> Optional[Path]:
    """Resolve a release pointer created by ``_atomic_symlink`` (symlink OR Windows pointer file)."""
    try:
        if link_path.is_symlink():
            resolved = link_path.resolve(strict=True)
            return resolved if resolved.is_dir() else None
        if link_path.is_dir():
            return link_path.resolve(strict=True)
        if link_path.is_file():
            raw = link_path.read_text(encoding="utf-8").strip()
            if not raw:
                return None
            cand = Path(raw)
            if not cand.is_absolute():
                cand = link_path.parent / cand
            resolved = cand.resolve(strict=True)
            return resolved if resolved.is_dir() else None
    except OSError:
        return None
    return None


def _clear_release_pointer(link_path: Path) -> None:
    try:
        if link_path.is_symlink() or link_path.is_file():
            link_path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Standardized Worker Directory Layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerPaths:
    """Standardized on-disk paths for worker configuration, secrets, releases, and state."""

    root: Path

    @classmethod
    def resolve(cls, root_dir: Optional[Path] = None) -> "WorkerPaths":
        if root_dir is not None:
            return cls(root=Path(root_dir).expanduser().resolve())
        env_root = os.environ.get(ENV_WORKER_HOME, "").strip()
        if env_root:
            return cls(root=Path(env_root).expanduser().resolve())
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support" / "PaxiniGrip"
        elif sys.platform == "win32":
            local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
            if local_app_data:
                base = Path(local_app_data) / "PaxiniGrip"
            else:
                base = Path.home() / "AppData" / "Local" / "PaxiniGrip"
        else:
            base = Path.home() / ".local" / "share" / "paxini-grip"
        return cls(root=base.resolve())

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def config_path(self) -> Path:
        return self.config_dir / "worker_config.json"

    @property
    def secrets_dir(self) -> Path:
        return self.root / "secrets"

    @property
    def secrets_path(self) -> Path:
        return self.secrets_dir / "credentials.json"

    @property
    def releases_dir(self) -> Path:
        return self.root / "releases"

    @property
    def current_link(self) -> Path:
        return self.root / "current"

    @property
    def previous_link(self) -> Path:
        return self.root / "previous"

    @property
    def release_history_path(self) -> Path:
        return self.releases_dir / "history.json"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def hardware_state_path(self) -> Path:
        return self.state_dir / "hardware_state.json"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def shifts_dir(self) -> Path:
        return self.root / "data" / "shifts"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.config_dir,
            self.releases_dir,
            self.state_dir,
            self.cache_dir,
            self.logs_dir,
            self.shifts_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        self.secrets_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self.secrets_dir, 0o700)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Administrative Provisioning vs Everyday Worker Operation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdminProvisioningConfig:
    """Non-secret worker configuration authored by an administrator during setup."""

    device_id: str
    site_id: str
    default_language: str = "en"
    product_catalog: Tuple[str, ...] = DEFAULT_PRODUCT_CATALOG
    expected_fingers: Tuple[str, ...] = ()
    hf_model_repo: str = ""
    hf_dataset_repo: str = ""
    update_manifest_url: str = ""
    worker_mode: str = "worker"
    credential_backend: str = "file"  # "file" (0o600 restricted) or "macos_keychain"
    provisioned_at_utc: str = field(default_factory=_utc_now_iso)
    provisioned_by: str = "admin"
    schema_version: str = "paxini_worker_config_v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "device_id": self.device_id,
            "site_id": self.site_id,
            "default_language": self.default_language,
            "product_catalog": list(self.product_catalog),
            "expected_fingers": list(self.expected_fingers),
            "hf_model_repo": self.hf_model_repo,
            "hf_dataset_repo": self.hf_dataset_repo,
            "update_manifest_url": self.update_manifest_url,
            "worker_mode": self.worker_mode,
            "credential_backend": self.credential_backend,
            "provisioned_at_utc": self.provisioned_at_utc,
            "provisioned_by": self.provisioned_by,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AdminProvisioningConfig":
        lang = str(raw.get("default_language", "en")).strip() or "en"
        catalog = tuple(str(x) for x in raw.get("product_catalog", DEFAULT_PRODUCT_CATALOG))
        raw_exp = raw.get("expected_fingers") or ()
        if isinstance(raw_exp, str):
            exp_f = tuple(x.strip() for x in raw_exp.split(",") if x.strip())
        else:
            exp_f = tuple(str(x).strip() for x in raw_exp if str(x).strip())
        return cls(
            device_id=str(raw.get("device_id", "")),
            site_id=str(raw.get("site_id", "")),
            default_language=lang,
            product_catalog=catalog or DEFAULT_PRODUCT_CATALOG,
            expected_fingers=exp_f,
            hf_model_repo=str(raw.get("hf_model_repo", "")),
            hf_dataset_repo=str(raw.get("hf_dataset_repo", "")),
            update_manifest_url=str(raw.get("update_manifest_url", "")),
            worker_mode=str(raw.get("worker_mode", "worker")),
            credential_backend=str(raw.get("credential_backend", "file")),
            provisioned_at_utc=str(raw.get("provisioned_at_utc", _utc_now_iso())),
            provisioned_by=str(raw.get("provisioned_by", "admin")),
            schema_version=str(raw.get("schema_version", "paxini_worker_config_v1")),
        )


def _store_keychain_secret(account: str, secret_value: str) -> bool:
    """Optionally store a secret in macOS login Keychain via `security`."""
    if sys.platform != "darwin" or shutil.which("security") is None:
        return False
    res = subprocess.run(
        [
            "security",
            "add-generic-password",
            "-U",
            "-a",
            account,
            "-s",
            KEYCHAIN_SERVICE_NAME,
            "-w",
            secret_value,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def _read_keychain_secret(account: str) -> Optional[str]:
    if sys.platform != "darwin" or shutil.which("security") is None:
        return None
    res = subprocess.run(
        [
            "security",
            "find-generic-password",
            "-a",
            account,
            "-s",
            KEYCHAIN_SERVICE_NAME,
            "-w",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    val = res.stdout.strip()
    return val or None


def provision_worker(
    paths: WorkerPaths,
    *,
    device_id: str,
    site_id: str,
    default_language: str = "en",
    product_catalog: Optional[Sequence[str]] = None,
    hf_model_repo: str = "",
    hf_dataset_repo: str = "",
    hf_token: Optional[str] = None,
    use_macos_keychain: bool = False,
    update_manifest_url: str = "",
    worker_mode: str = "worker",
    seed_model_path: Optional[Path] = None,
    provisioned_by: str = "admin",
    expected_fingers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Administrative provisioning entry point (strictly separated from worker operation).

    Writes non-secret config to ``worker_config.json`` and stores optional ``hf_token``
    exclusively inside restricted-permission ``secrets/credentials.json`` (0o600 in 0o700
    dir) or macOS Keychain. Optionally seeds an initial versioned model release.
    """
    clean_device = str(device_id).strip()
    clean_site = str(site_id).strip()
    if not clean_device:
        raise ValueError("device_id must be non-empty")
    if not clean_site:
        raise ValueError("site_id must be non-empty")

    paths.ensure_dirs()
    existing_cfg = load_worker_config(paths)
    backend = existing_cfg.credential_backend if existing_cfg is not None else "file"
    token_stored = False
    clean_token = (hf_token or "").strip()
    if clean_token:
        if use_macos_keychain and _store_keychain_secret(clean_device, clean_token):
            backend = "macos_keychain"
            token_stored = True
        else:
            backend = "file"
            _atomic_write_json(
                paths.secrets_path,
                {
                    "schema": "paxini_worker_secrets_v1",
                    "device_id": clean_device,
                    "hf_token": clean_token,
                    "updated_at_utc": _utc_now_iso(),
                },
                mode=0o600,
            )
            token_stored = True

    cfg = AdminProvisioningConfig(
        device_id=clean_device,
        site_id=clean_site,
        default_language=_normalize_provisioned_language(default_language),
        product_catalog=tuple(product_catalog) if product_catalog else DEFAULT_PRODUCT_CATALOG,
        expected_fingers=(
            tuple(str(f).strip() for f in expected_fingers if str(f).strip())
            if expected_fingers is not None
            else (existing_cfg.expected_fingers if existing_cfg is not None else ())
        ),
        hf_model_repo=str(hf_model_repo or "").strip(),
        hf_dataset_repo=str(hf_dataset_repo or "").strip(),
        update_manifest_url=str(update_manifest_url or "").strip(),
        worker_mode=str(worker_mode or "worker").strip(),
        credential_backend=backend,
        provisioned_at_utc=_utc_now_iso(),
        provisioned_by=str(provisioned_by or "admin"),
    )
    _atomic_write_json(paths.config_path, cfg.to_dict(), mode=0o644)

    seeded_release: Optional[str] = None
    if seed_model_path is not None and Path(seed_model_path).exists():
        mgr = ModelReleaseManager(paths)
        meta_candidate = Path(seed_model_path).with_name(f"{Path(seed_model_path).stem}_meta.json")
        res = mgr.install_release(
            version_id="v0_initial",
            model_path=Path(seed_model_path),
            meta_path=meta_candidate if meta_candidate.exists() else None,
            config_snapshot=cfg.to_dict(),
        )
        if not res.ok:
            raise RuntimeError(f"Failed to seed initial model release: {res.reason}")
        seeded_release = res.version_id

    return {
        "provisioned": True,
        "config_path": str(paths.config_path),
        "device_id": cfg.device_id,
        "site_id": cfg.site_id,
        "default_language": cfg.default_language,
        "product_count": len(cfg.product_catalog),
        "hf_dataset_repo": cfg.hf_dataset_repo,
        "hf_model_repo": cfg.hf_model_repo,
        "token_stored": token_stored,
        "sync_ready": bool(cfg.hf_dataset_repo and (token_stored or load_worker_secret_token(paths, config=cfg))),
        "credential_backend": backend,
        "seeded_release": seeded_release,
    }


def load_worker_config(paths: WorkerPaths) -> Optional[AdminProvisioningConfig]:
    """Load non-secret admin-provisioned worker configuration."""
    if not paths.config_path.exists():
        return None
    try:
        raw = json.loads(paths.config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return None
        return AdminProvisioningConfig.from_dict(raw)
    except Exception:
        return None


def is_worker_provisioned(paths: WorkerPaths) -> bool:
    cfg = load_worker_config(paths)
    return cfg is not None and bool(cfg.device_id) and bool(cfg.site_id)


def load_worker_secret_token(
    paths: WorkerPaths,
    *,
    config: Optional[AdminProvisioningConfig] = None,
) -> Optional[str]:
    """Read optional admin-provisioned private HF token without exposing it to workers."""
    cfg = config or load_worker_config(paths)
    if cfg and cfg.credential_backend == "macos_keychain" and cfg.device_id:
        kc = _read_keychain_secret(cfg.device_id)
        if kc:
            return kc
    if paths.secrets_path.exists():
        try:
            raw = json.loads(paths.secrets_path.read_text(encoding="utf-8"))
            tok = str(raw.get("hf_token", "")).strip()
            if tok:
                return tok
        except Exception:
            pass
    for env_key in (
        "PAXINI_HF_WORKER_UPLOAD_TOKEN",
        "HF_WORKER_UPLOAD_TOKEN",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def redact_config_for_log(cfg: Optional[AdminProvisioningConfig]) -> Dict[str, Any]:
    """Return a log-safe dictionary guaranteed to contain zero credentials."""
    if cfg is None:
        return {"provisioned": False}
    data = cfg.to_dict()
    data.pop("hf_token", None)
    data["provisioned"] = True
    return data


def _secure_delete_file(path: Path) -> None:
    """Best-effort overwrite with zeros, fsync, and unlink for one-time secret files."""
    try:
        if path.is_file():
            size = max(0, int(path.stat().st_size))
            if size > 0:
                with path.open("r+b") as fh:
                    fh.seek(0)
                    fh.write(b"\x00" * size)
                    fh.flush()
                    os.fsync(fh.fileno())
            path.unlink()
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass


def _default_auto_device_id() -> str:
    host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "01"
    safe_host = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in host).strip("_-")
    prefix = "glove_win_" if (sys.platform == "win32" or os.name == "nt") else "glove_"
    return f"{prefix}{safe_host or '01'}"


def import_one_time_provisioning_file(
    paths: WorkerPaths,
    *,
    search_dirs: Optional[Sequence[Path]] = None,
    delete_on_import: bool = True,
) -> Dict[str, Any]:
    """Import a one-time ``paxini_provision.json`` drop file (e.g. from Private Drive) and delete it.

    Expected minimal JSON format::

        {"hf_token": "...", "hf_dataset_repo": "YiChuLau/paxini-paper-bag-tactile-91hz"}

    Fail-closed security guards:
      - Accepts minimal JSON without a ``schema`` field (or ``schema == "paxini_one_time_provision_v1"``).
      - Rejects missing/placeholder tokens and admin/master/privileged tokens.
      - Restricts ``hf_dataset_repo`` strictly to ``PUBLIC_DATASET_ALLOWLIST``
        (``YiChuLau/paxini-paper-bag-tactile-91hz``) so an untrusted drop file can never
        redirect uploads to an attacker repo or inject ``hf_model_repo`` / ``update_manifest_url``.
      - Preserves existing ``device_id``, ``site_id``, ``default_language``, ``product_catalog``,
        ``expected_fingers``, recordings, ``batch_tasks.json``, and ``state/sync_queue.json``.
      - Securely zeroes and deletes the source drop file immediately after atomic credential save.
      - Never logs or returns the token string.
    """
    from .hf_sync import (
        CredentialPermissionError,
        DEFAULT_PUBLIC_DATASET_REPO,
        PUBLIC_DATASET_ALLOWLIST,
        _is_valid_token_value,
        validate_token_not_admin_for_worker,
    )

    if search_dirs is None:
        raw_dirs: List[Path] = []
        env_dir = os.environ.get("PAXINI_PROVISION_SEARCH_DIR", "").strip()
        if env_dir:
            raw_dirs.append(Path(env_dir))
        raw_dirs.extend([paths.root, Path.home() / "Downloads"])
    else:
        raw_dirs = [Path(d) for d in search_dirs]

    seen_dirs: set[str] = set()
    candidate: Optional[Path] = None
    for d in raw_dirs:
        try:
            key = os.path.normcase(str(d.expanduser().resolve()))
        except OSError:
            continue
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        probe = Path(key) / ONE_TIME_PROVISION_FILENAME
        if probe.is_file():
            candidate = probe
            break

    if candidate is None:
        return {"imported": False, "found": False, "reason": "no_drop_file"}

    try:
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": f"invalid_json: {type(exc).__name__}",
        }

    if not isinstance(raw, Mapping):
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": "invalid_schema",
        }
    raw_schema = str(raw.get("schema", "")).strip()
    if raw_schema and raw_schema != ONE_TIME_PROVISION_SCHEMA:
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": "invalid_schema",
        }

    tok = str(raw.get("hf_token", "")).strip()
    if not _is_valid_token_value(tok):
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": "invalid_token",
        }
    try:
        validate_token_not_admin_for_worker(tok)
    except CredentialPermissionError:
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": "rejected_privileged_token",
        }

    dataset_repo = str(raw.get("hf_dataset_repo") or DEFAULT_PUBLIC_DATASET_REPO).strip()
    if dataset_repo.lower() not in PUBLIC_DATASET_ALLOWLIST:
        return {
            "imported": False,
            "found": True,
            "source_name": candidate.name,
            "reason": f"disallowed_dataset_repo:{dataset_repo}",
        }

    existing_cfg = load_worker_config(paths)
    raw_dev = str(raw.get("device_id", "")).strip()
    if existing_cfg is not None and existing_cfg.device_id.strip():
        device_id = existing_cfg.device_id.strip()
    elif raw_dev and raw_dev != "__AUTO_COMPUTERNAME__":
        device_id = raw_dev
    else:
        device_id = _default_auto_device_id()

    site_id = (
        (existing_cfg.site_id.strip() if existing_cfg is not None and existing_cfg.site_id.strip() else "")
        or str(raw.get("site_id", "")).strip()
        or "pilot_bakery"
    )
    default_language = (
        (existing_cfg.default_language if existing_cfg is not None and existing_cfg.default_language else "")
        or str(raw.get("default_language", "")).strip()
        or "id"
    )
    product_catalog = existing_cfg.product_catalog if existing_cfg is not None else None
    expected_fingers = existing_cfg.expected_fingers if existing_cfg is not None else None
    worker_mode = existing_cfg.worker_mode if existing_cfg is not None else "worker"
    existing_model_repo = existing_cfg.hf_model_repo if existing_cfg is not None else ""
    existing_manifest_url = existing_cfg.update_manifest_url if existing_cfg is not None else ""

    res = provision_worker(
        paths,
        device_id=device_id,
        site_id=site_id,
        default_language=default_language,
        product_catalog=product_catalog,
        hf_model_repo=existing_model_repo,
        hf_dataset_repo=dataset_repo,
        hf_token=tok,
        use_macos_keychain=False,
        update_manifest_url=existing_manifest_url,
        worker_mode=worker_mode,
        provisioned_by="one_time_drop_file",
        expected_fingers=expected_fingers,
    )

    deleted = False
    if delete_on_import:
        _secure_delete_file(candidate)
        deleted = not candidate.exists()

    return {
        "imported": True,
        "found": True,
        "deleted_source": deleted,
        "device_id": res["device_id"],
        "site_id": res["site_id"],
        "hf_dataset_repo": res["hf_dataset_repo"],
        "sync_ready": bool(res.get("sync_ready")),
        "previous_dataset_repo": existing_cfg.hf_dataset_repo if existing_cfg is not None else "",
    }


# ---------------------------------------------------------------------------
# Automatic Environment Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvironmentCheckItem:
    name: str
    ok: bool
    detail: str
    required: bool = True


@dataclass(frozen=True)
class EnvironmentCheckReport:
    ok: bool
    python_version: str
    platform_info: str
    free_disk_mb: float
    missing_packages: Tuple[str, ...]
    checks: Tuple[EnvironmentCheckItem, ...]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "python_version": self.python_version,
            "platform_info": self.platform_info,
            "free_disk_mb": round(float(self.free_disk_mb), 1),
            "missing_packages": list(self.missing_packages),
            "checks": [
                {"name": c.name, "ok": c.ok, "detail": c.detail, "required": c.required}
                for c in self.checks
            ],
            "summary": self.summary,
        }


def validate_worker_environment(
    paths: WorkerPaths,
    *,
    required_modules: Sequence[str] = ("numpy", "rerun", "paxini_grip", "serial", "PIL"),
    optional_modules: Sequence[str] = ("paxini_sdk", "huggingface_hub"),
    min_free_disk_mb: float = 200.0,
    min_python: Tuple[int, int] = (3, 9),
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> EnvironmentCheckReport:
    """Validate Python runtime, dependencies, writable worker dirs, and free disk space."""
    checks: List[EnvironmentCheckItem] = []

    py_ver = sys.version_info[:3]
    py_ok = (py_ver[0], py_ver[1]) >= min_python
    py_str = f"{py_ver[0]}.{py_ver[1]}.{py_ver[2]}"
    checks.append(
        EnvironmentCheckItem(
            name="python_version",
            ok=py_ok,
            detail=f"Python {py_str} (requires >={min_python[0]}.{min_python[1]})",
            required=True,
        )
    )

    missing_required: List[str] = []
    for mod_name in required_modules:
        try:
            import_fn(mod_name)
            checks.append(EnvironmentCheckItem(name=f"pkg:{mod_name}", ok=True, detail="available", required=True))
        except Exception as exc:
            missing_required.append(mod_name)
            checks.append(
                EnvironmentCheckItem(
                    name=f"pkg:{mod_name}",
                    ok=False,
                    detail=f"missing ({type(exc).__name__})",
                    required=True,
                )
            )

    for mod_name in optional_modules:
        try:
            import_fn(mod_name)
            checks.append(EnvironmentCheckItem(name=f"opt:{mod_name}", ok=True, detail="available", required=False))
        except Exception as exc:
            checks.append(
                EnvironmentCheckItem(
                    name=f"opt:{mod_name}",
                    ok=False,
                    detail=f"optional unavailable ({type(exc).__name__})",
                    required=False,
                )
            )

    # Writable directory probe
    writable_ok = True
    writable_detail = str(paths.root)
    try:
        paths.ensure_dirs()
        for target_dir in (paths.config_dir, paths.cache_dir, paths.logs_dir, paths.releases_dir, paths.state_dir):
            probe = target_dir / f".write_probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
    except Exception as exc:
        writable_ok = False
        writable_detail = f"Not writable: {exc}"
    checks.append(
        EnvironmentCheckItem(
            name="writable_dirs",
            ok=writable_ok,
            detail=writable_detail,
            required=True,
        )
    )

    # Disk space check
    try:
        disk_target = paths.root if paths.root.exists() else Path.home()
        usage = shutil.disk_usage(disk_target)
        free_mb = usage.free / (1024.0 * 1024.0)
        disk_ok = free_mb >= float(min_free_disk_mb)
        disk_detail = f"{free_mb:.1f} MB free (min {min_free_disk_mb:.0f} MB)"
    except Exception as exc:
        free_mb = 0.0
        disk_ok = False
        disk_detail = f"Disk check failed: {exc}"
    checks.append(
        EnvironmentCheckItem(
            name="disk_space",
            ok=disk_ok,
            detail=disk_detail,
            required=True,
        )
    )

    all_required_ok = all(c.ok for c in checks if c.required)
    failed_names = [c.name for c in checks if c.required and not c.ok]
    summary = (
        "Environment ready"
        if all_required_ok
        else f"Environment check failed: {', '.join(failed_names)}"
    )
    return EnvironmentCheckReport(
        ok=all_required_ok,
        python_version=py_str,
        platform_info=f"{platform.system()} {platform.machine()}",
        free_disk_mb=free_mb,
        missing_packages=tuple(missing_required),
        checks=tuple(checks),
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Model Integrity Verification, Versioned Releases & Atomic Rollback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrityCheckResult:
    ok: bool
    sha256: str
    generation: Optional[int]
    classes: Tuple[str, ...]
    reason: str


def verify_model_integrity(
    model_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    run_inference_smoke: bool = True,
) -> IntegrityCheckResult:
    """Verify SHA-256, archive structure, required TacNet91Hz keys, and forward-pass health."""
    mp = Path(model_path)
    if not mp.exists() or not mp.is_file():
        return IntegrityCheckResult(False, "", None, (), f"Model file does not exist: {mp}")

    sha = _sha256_file(mp)
    if expected_sha256 and sha.lower() != expected_sha256.strip().lower():
        return IntegrityCheckResult(
            False,
            sha,
            None,
            (),
            f"SHA-256 mismatch (expected {expected_sha256[:12]}..., got {sha[:12]}...)",
        )

    try:
        with np.load(mp, allow_pickle=False) as archive:
            keys = set(archive.files)
            missing = [k for k in REQUIRED_WEIGHT_KEYS if k not in keys]
            if missing:
                return IntegrityCheckResult(
                    False,
                    sha,
                    None,
                    (),
                    f"Corrupted model archive — missing required keys: {missing}",
                )
        model = TacNet91Hz.load(mp)
        if run_inference_smoke:
            dummy = EpisodeTensors(
                x_phys=np.zeros(28, dtype=np.float32),
                x_seq=np.zeros((6, 64), dtype=np.float32),
                summary={},
                finger_names=("Thumb-Tip", "Index-Tip"),
                n_frames=32,
                duration_s=0.35,
                peak_fz_n=1.0,
                active_taxels_peak=10,
            )
            pred = model.predict(dummy)
            if not pred.probabilities or not all(np.isfinite(list(pred.probabilities.values()))):
                return IntegrityCheckResult(False, sha, None, (), "Model forward self-test produced NaN/empty output")
        return IntegrityCheckResult(
            True,
            sha,
            int(getattr(model, "model_generation", 1)),
            tuple(model.class_names),
            "OK",
        )
    except Exception as exc:
        return IntegrityCheckResult(False, sha, None, (), f"Invalid or corrupted model: {exc}")


@dataclass(frozen=True)
class ReleaseOperationResult:
    ok: bool
    version_id: Optional[str]
    active_version: Optional[str]
    previous_version: Optional[str]
    rolled_back: bool
    reason: str
    release_dir: Optional[Path] = None


@dataclass(frozen=True)
class ModelLoadResult:
    ok: bool
    model: Optional[TacNet91Hz]
    model_path: Optional[Path]
    version_id: Optional[str]
    source: str  # "release_current" | "hf_sync" | "fallback_bundle" | "rolled_back" | "error"
    sha256: str
    reason: str


class ModelReleaseManager:
    """Atomic versioned release & rollback manager for models and worker configs."""

    def __init__(self, paths: WorkerPaths) -> None:
        self.paths = paths
        self.paths.ensure_dirs()

    def _load_history(self) -> List[Dict[str, Any]]:
        if not self.paths.release_history_path.exists():
            return []
        try:
            raw = json.loads(self.paths.release_history_path.read_text(encoding="utf-8"))
            return list(raw) if isinstance(raw, list) else []
        except Exception:
            return []

    def _save_history(self, entries: Sequence[Mapping[str, Any]]) -> None:
        _atomic_write_json(self.paths.release_history_path, list(entries))  # type: ignore[arg-type]

    def active_version_id(self) -> Optional[str]:
        resolved = _resolve_release_pointer(self.paths.current_link)
        return resolved.name if resolved is not None else None

    def previous_version_id(self) -> Optional[str]:
        resolved = _resolve_release_pointer(self.paths.previous_link)
        return resolved.name if resolved is not None else None

    def active_release_dir(self) -> Optional[Path]:
        return _resolve_release_pointer(self.paths.current_link)

    def list_releases(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self.paths.releases_dir.exists():
            return out
        active = self.active_version_id()
        for d in sorted(self.paths.releases_dir.iterdir()):
            if not d.is_dir():
                continue
            man_p = d / "release_manifest.json"
            if not man_p.exists():
                continue
            try:
                man = json.loads(man_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            man["is_active"] = d.name == active
            out.append(man)
        return out

    def install_release(
        self,
        *,
        version_id: str,
        model_path: Path,
        meta_path: Optional[Path] = None,
        config_snapshot: Optional[Mapping[str, Any]] = None,
        expected_sha256: Optional[str] = None,
        self_test_fn: Optional[Callable[[Path], Tuple[bool, str]]] = None,
    ) -> ReleaseOperationResult:
        """Install a versioned model+config release atomically; auto-rollback on failure."""
        clean_ver = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(version_id).strip())
        if not clean_ver:
            raise ValueError("version_id must be non-empty")

        prior_dir = self.active_release_dir()
        prior_ver = prior_dir.name if prior_dir is not None else None

        # 1. Verify integrity BEFORE staging/activating
        integrity = verify_model_integrity(model_path, expected_sha256=expected_sha256)
        if not integrity.ok:
            return ReleaseOperationResult(
                ok=False,
                version_id=clean_ver,
                active_version=prior_ver,
                previous_version=self.previous_version_id(),
                rolled_back=False,
                reason=f"Rejected release {clean_ver}: {integrity.reason}",
                release_dir=prior_dir,
            )

        # 2. Stage into versioned release directory
        target_dir = self.paths.releases_dir / clean_ver
        staging_dir = self.paths.releases_dir / f".staging_{clean_ver}_{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        staged_model = staging_dir / "paper_bag_tacnet.npz"
        shutil.copy2(model_path, staged_model)
        if meta_path is not None and Path(meta_path).exists():
            shutil.copy2(meta_path, staging_dir / "paper_bag_tacnet_meta.json")
        if config_snapshot is not None:
            safe_cfg = {k: v for k, v in dict(config_snapshot).items() if "token" not in k.lower()}
            _atomic_write_json(staging_dir / "config_snapshot.json", safe_cfg)

        manifest = {
            "version_id": clean_ver,
            "app_version": APP_VERSION,
            "model_sha256": integrity.sha256,
            "model_generation": integrity.generation,
            "classes": list(integrity.classes),
            "installed_at_utc": _utc_now_iso(),
            "previous_version": prior_ver,
            "status": "staged",
        }
        _atomic_write_json(staging_dir / "release_manifest.json", manifest)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.replace(target_dir)

        # 3. Activate atomically via symlink, then execute self-test; auto-rollback on failure!
        # Only advance `previous` AFTER self-test passes so a failed candidate never clobbers
        # the last known-good rollback target.
        _atomic_symlink(self.paths.current_link, target_dir)

        if self_test_fn is not None:
            try:
                passed, test_reason = self_test_fn(target_dir)
            except Exception as exc:
                passed, test_reason = False, f"self-test raised {type(exc).__name__}: {exc}"
            if not passed:
                manifest["status"] = "failed_self_test"
                manifest["failure_reason"] = test_reason
                _atomic_write_json(target_dir / "release_manifest.json", manifest)
                if prior_dir is not None and prior_dir.exists():
                    _atomic_symlink(self.paths.current_link, prior_dir)
                    hist = self._load_history()
                    hist.append(
                        {
                            "event": "auto_rollback",
                            "failed_version": clean_ver,
                            "restored_version": prior_ver,
                            "reason": test_reason,
                            "utc": _utc_now_iso(),
                        }
                    )
                    self._save_history(hist)
                    return ReleaseOperationResult(
                        ok=False,
                        version_id=clean_ver,
                        active_version=prior_ver,
                        previous_version=self.previous_version_id(),
                        rolled_back=True,
                        reason=f"Self-test failed ({test_reason}); automatically rolled back to {prior_ver}",
                        release_dir=prior_dir,
                    )
                _clear_release_pointer(self.paths.current_link)
                return ReleaseOperationResult(
                    ok=False,
                    version_id=clean_ver,
                    active_version=None,
                    previous_version=None,
                    rolled_back=False,
                    reason=f"Self-test failed ({test_reason}); no prior release available",
                    release_dir=None,
                )

        if prior_dir is not None and prior_dir != target_dir:
            _atomic_symlink(self.paths.previous_link, prior_dir)

        manifest["status"] = "active"
        _atomic_write_json(target_dir / "release_manifest.json", manifest)
        hist = self._load_history()
        hist.append(
            {
                "event": "install",
                "version_id": clean_ver,
                "previous_version": prior_ver,
                "model_sha256": integrity.sha256,
                "utc": _utc_now_iso(),
            }
        )
        self._save_history(hist)
        return ReleaseOperationResult(
            ok=True,
            version_id=clean_ver,
            active_version=clean_ver,
            previous_version=prior_ver,
            rolled_back=False,
            reason=f"Installed and activated release {clean_ver}",
            release_dir=target_dir,
        )

    @staticmethod
    def _expected_release_sha256(release_dir: Path) -> Optional[str]:
        man_p = release_dir / "release_manifest.json"
        if not man_p.exists():
            return None
        try:
            val = json.loads(man_p.read_text(encoding="utf-8")).get("model_sha256")
            return str(val).strip().lower() if val else None
        except Exception:
            return None

    def rollback(self, *, target_version: Optional[str] = None) -> ReleaseOperationResult:
        """Atomically roll back `current` to the previous known-good release (or target_version)."""
        cur_dir = self.active_release_dir()
        cur_ver = cur_dir.name if cur_dir is not None else None

        if target_version:
            dest_dir = self.paths.releases_dir / target_version
        else:
            prev_ver = self.previous_version_id()
            if prev_ver is None:
                return ReleaseOperationResult(
                    ok=False,
                    version_id=None,
                    active_version=cur_ver,
                    previous_version=None,
                    rolled_back=False,
                    reason="No previous known-good release available to roll back to",
                    release_dir=cur_dir,
                )
            dest_dir = self.paths.releases_dir / prev_ver

        if not dest_dir.exists() or not dest_dir.is_dir():
            return ReleaseOperationResult(
                ok=False,
                version_id=dest_dir.name,
                active_version=cur_ver,
                previous_version=self.previous_version_id(),
                rolled_back=False,
                reason=f"Rollback target release does not exist: {dest_dir.name}",
                release_dir=cur_dir,
            )

        dest_model = dest_dir / "paper_bag_tacnet.npz"
        expected_sha = self._expected_release_sha256(dest_dir)

        integrity = verify_model_integrity(dest_model, expected_sha256=expected_sha)
        if not integrity.ok:
            return ReleaseOperationResult(
                ok=False,
                version_id=dest_dir.name,
                active_version=cur_ver,
                previous_version=self.previous_version_id(),
                rolled_back=False,
                reason=f"Rollback target {dest_dir.name} failed integrity verification: {integrity.reason}",
                release_dir=cur_dir,
            )

        if cur_dir is not None and cur_dir != dest_dir:
            _atomic_symlink(self.paths.previous_link, cur_dir)
        _atomic_symlink(self.paths.current_link, dest_dir)

        hist = self._load_history()
        hist.append(
            {
                "event": "manual_rollback",
                "from_version": cur_ver,
                "to_version": dest_dir.name,
                "utc": _utc_now_iso(),
            }
        )
        self._save_history(hist)
        return ReleaseOperationResult(
            ok=True,
            version_id=dest_dir.name,
            active_version=dest_dir.name,
            previous_version=cur_ver,
            rolled_back=True,
            reason=f"Rolled back from {cur_ver} to {dest_dir.name}",
            release_dir=dest_dir,
        )

    def load_active_model(
        self,
        *,
        config: Optional[AdminProvisioningConfig] = None,
        fallback_model_path: Optional[Path] = None,
        pull_from_hf: bool = False,
        hf_pull_fn: Callable[..., Dict[str, Any]] = pull_latest_model,
        api_client: Optional[Any] = None,
        online_state_path: Optional[Path] = None,
    ) -> ModelLoadResult:
        """Load the active model from release cache, optional private HF sync, or fallback bundle.

        Uses the hardened ``WorkerModelUpdater`` (13-field provenance, schema/software
        compatibility, SHA-256 verification, self-test, fail-closed privacy & role
        separation) when pulling from a registry-backed private HF model repo, falling
        back to ``pull_latest_model`` only for legacy repos without ``model_registry.json``.
        Never creates duplicate releases when the verified SHA-256 matches the active release.
        If the active release is corrupted, automatically rolls back to the previous
        known-good release before falling back to the bundled offline model.
        """
        cfg = config or load_worker_config(self.paths)

        # Optional non-blocking private HF sync into a fresh versioned release
        if pull_from_hf and cfg and cfg.hf_model_repo:
            tok = load_worker_secret_token(self.paths, config=cfg)
            if tok or api_client is not None:
                with tempfile.TemporaryDirectory(prefix="paxini_hf_stage_") as td:
                    td_p = Path(td)
                    staged_npz = td_p / "paper_bag_tacnet.npz"
                    staged_meta = td_p / "paper_bag_tacnet_meta.json"
                    pull_res: Optional[Dict[str, Any]] = None
                    security_rejected = False

                    # Prefer hardened WorkerModelUpdater on default production path
                    if hf_pull_fn is pull_latest_model:
                        from .hf_sync import (
                            CredentialPermissionError,
                            CredentialRole,
                            IntegrityCheckError,
                            RepoPrivacyError,
                        )
                        from .model_registry import (
                            ModelCompatibilityError,
                            ModelSelfTestError,
                            ProvenanceValidationError,
                            WorkerModelUpdater,
                        )

                        # Seed staging active path from current verified release so WorkerModelUpdater
                        # can immediately short-circuit unchanged generations without re-downloading.
                        cur_dir_pre = self.active_release_dir()
                        if cur_dir_pre is not None:
                            cur_m = cur_dir_pre / "paper_bag_tacnet.npz"
                            cur_exp = self._expected_release_sha256(cur_dir_pre)
                            if verify_model_integrity(cur_m, expected_sha256=cur_exp).ok:
                                shutil.copy2(cur_m, staged_npz)
                                cur_meta_src = cur_dir_pre / "paper_bag_tacnet_meta.json"
                                if cur_meta_src.exists():
                                    shutil.copy2(cur_meta_src, staged_meta)
                        try:
                            updater = WorkerModelUpdater(
                                model_repo=cfg.hf_model_repo,
                                active_model_path=staged_npz,
                                backup_dir=td_p / "backup",
                                online_state_path=online_state_path,
                                current_software_version=APP_VERSION,
                                role=CredentialRole.WORKER_MODEL_DOWNLOAD,
                                token=tok,
                                api_client=api_client,
                            )
                            upd = updater.check_and_apply_update(is_pinch_active=False)
                            if upd.get("updated"):
                                pull_res = {
                                    "updated": True,
                                    "model_generation": upd.get("generation"),
                                    "sha256": upd.get("sha256"),
                                    "path": str(staged_npz),
                                }
                            elif upd.get("sha256") and staged_npz.exists():
                                pull_res = {
                                    "updated": True,
                                    "model_generation": upd.get("generation"),
                                    "sha256": upd.get("sha256"),
                                    "path": str(staged_npz),
                                }
                            else:
                                pull_res = {"updated": False}
                        except (
                            IntegrityCheckError,
                            ProvenanceValidationError,
                            ModelCompatibilityError,
                            ModelSelfTestError,
                            RepoPrivacyError,
                            CredentialPermissionError,
                        ):
                            # Fail-closed on security/provenance/integrity rejection — NEVER downgrade!
                            security_rejected = True
                        except Exception as exc:
                            # Fall back to pull_latest_model only if remote repo has no model_registry.json yet
                            err_name = type(exc).__name__
                            if isinstance(exc, FileNotFoundError) or "EntryNotFound" in err_name or "404" in str(exc):
                                try:
                                    pull_res = pull_latest_model(
                                        model_repo=cfg.hf_model_repo,
                                        local_model_path=staged_npz,
                                        token=tok,
                                        api_client=api_client,
                                    )
                                except Exception:
                                    pull_res = None
                            else:
                                pull_res = None
                    else:
                        try:
                            pull_res = hf_pull_fn(
                                model_repo=cfg.hf_model_repo,
                                local_model_path=staged_npz,
                                token=tok,
                            )
                        except Exception:
                            pull_res = None

                    if not security_rejected and pull_res and pull_res.get("updated") and staged_npz.exists():
                        staged_sha = _sha256_file(staged_npz)
                        cur_dir = self.active_release_dir()
                        if cur_dir is not None:
                            cur_model = cur_dir / "paper_bag_tacnet.npz"
                            cur_expected = self._expected_release_sha256(cur_dir)
                            cur_integrity = verify_model_integrity(cur_model, expected_sha256=cur_expected)
                            if cur_integrity.ok and cur_integrity.sha256 == staged_sha:
                                return ModelLoadResult(
                                    ok=True,
                                    model=TacNet91Hz.load(cur_model),
                                    model_path=cur_model,
                                    version_id=cur_dir.name,
                                    source="release_current",
                                    sha256=cur_integrity.sha256,
                                    reason=(
                                        f"Remote model matches active release {cur_dir.name} "
                                        "(SHA-256 unchanged)"
                                    ),
                                )
                        gen = pull_res.get("model_generation") or "latest"
                        ver_id = f"hf_gen_{gen}_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
                        inst = self.install_release(
                            version_id=ver_id,
                            model_path=staged_npz,
                            meta_path=staged_meta if staged_meta.exists() else None,
                            config_snapshot=cfg.to_dict(),
                        )
                        if inst.ok and inst.release_dir is not None:
                            mp = inst.release_dir / "paper_bag_tacnet.npz"
                            return ModelLoadResult(
                                ok=True,
                                model=TacNet91Hz.load(mp),
                                model_path=mp,
                                version_id=inst.version_id,
                                source="hf_sync",
                                sha256=_sha256_file(mp),
                                reason=f"Synced and verified release {inst.version_id} from {cfg.hf_model_repo}",
                            )

        # Load current release (auto-rollback if current release was tampered/corrupted)
        cur_dir = self.active_release_dir()
        if cur_dir is not None:
            cur_model = cur_dir / "paper_bag_tacnet.npz"
            expected_sha = self._expected_release_sha256(cur_dir)
            integrity = verify_model_integrity(cur_model, expected_sha256=expected_sha)
            if integrity.ok:
                return ModelLoadResult(
                    ok=True,
                    model=TacNet91Hz.load(cur_model),
                    model_path=cur_model,
                    version_id=cur_dir.name,
                    source="release_current",
                    sha256=integrity.sha256,
                    reason=f"Loaded verified release {cur_dir.name}",
                )
            rb = self.rollback()
            if rb.ok and rb.release_dir is not None:
                rb_model = rb.release_dir / "paper_bag_tacnet.npz"
                return ModelLoadResult(
                    ok=True,
                    model=TacNet91Hz.load(rb_model),
                    model_path=rb_model,
                    version_id=rb.active_version,
                    source="rolled_back",
                    sha256=_sha256_file(rb_model),
                    reason=f"Active release corrupted ({integrity.reason}); auto-rolled back to {rb.active_version}",
                )

        # Fallback: seed & load bundled offline model
        if fallback_model_path is not None and Path(fallback_model_path).exists():
            fb = Path(fallback_model_path)
            meta_fb = fb.with_name(f"{fb.stem}_meta.json")
            inst = self.install_release(
                version_id="v0_bundled",
                model_path=fb,
                meta_path=meta_fb if meta_fb.exists() else None,
                config_snapshot=cfg.to_dict() if cfg else None,
            )
            if inst.ok and inst.release_dir is not None:
                mp = inst.release_dir / "paper_bag_tacnet.npz"
                return ModelLoadResult(
                    ok=True,
                    model=TacNet91Hz.load(mp),
                    model_path=mp,
                    version_id=inst.version_id,
                    source="fallback_bundle",
                    sha256=_sha256_file(mp),
                    reason=f"Seeded and loaded offline bundled model ({fb.name})",
                )
            return ModelLoadResult(
                ok=False,
                model=None,
                model_path=fb,
                version_id=None,
                source="error",
                sha256="",
                reason=inst.reason,
            )

        return ModelLoadResult(
            ok=False,
            model=None,
            model_path=None,
            version_id=None,
            source="error",
            sha256="",
            reason="No verified model release or fallback model found.",
        )


# ---------------------------------------------------------------------------
# Non-Blocking Offline-Compatible Update Checker
# ---------------------------------------------------------------------------


def _parse_semver(version_str: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for token in str(version_str).strip().lstrip("vV").split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts or [0])


@dataclass(frozen=True)
class UpdateCheckResult:
    status: str  # "up_to_date" | "update_available" | "offline" | "error"
    current_app_version: str
    latest_app_version: Optional[str]
    current_model_generation: Optional[int]
    latest_model_generation: Optional[int]
    notes: str
    manifest: Optional[Dict[str, Any]] = None


def check_for_updates(
    *,
    current_app_version: str = APP_VERSION,
    current_model_generation: Optional[int] = None,
    manifest_source: Optional[str] = None,
    timeout_s: float = 2.0,
    fetcher: Optional[Callable[[str, float], Mapping[str, Any]]] = None,
) -> UpdateCheckResult:
    """Compare local versions against a manifest without ever blocking offline operation."""
    src = (manifest_source or "").strip()
    if not src:
        return UpdateCheckResult(
            status="offline",
            current_app_version=current_app_version,
            latest_app_version=None,
            current_model_generation=current_model_generation,
            latest_model_generation=None,
            notes="No update manifest configured (offline mode).",
        )

    try:
        if fetcher is not None:
            manifest = dict(fetcher(src, timeout_s))
        elif src.startswith(("http://", "https://")):
            req = urllib.request.Request(src, headers={"User-Agent": f"paxini-grip/{current_app_version}"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))
        else:
            p = Path(src)
            if not p.exists():
                return UpdateCheckResult(
                    status="offline",
                    current_app_version=current_app_version,
                    latest_app_version=None,
                    current_model_generation=current_model_generation,
                    latest_model_generation=None,
                    notes=f"Manifest not reachable ({src}); continuing offline.",
                )
            manifest = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return UpdateCheckResult(
            status="offline",
            current_app_version=current_app_version,
            latest_app_version=None,
            current_model_generation=current_model_generation,
            latest_model_generation=None,
            notes=f"Update check skipped offline ({type(exc).__name__}).",
        )

    latest_app = str(manifest.get("latest_app_version", current_app_version))
    latest_gen_raw = manifest.get("latest_model_generation")
    latest_gen = int(latest_gen_raw) if latest_gen_raw is not None else None

    app_newer = _parse_semver(latest_app) > _parse_semver(current_app_version)
    model_newer = (
        latest_gen is not None
        and current_model_generation is not None
        and latest_gen > int(current_model_generation)
    )
    if app_newer or model_newer:
        return UpdateCheckResult(
            status="update_available",
            current_app_version=current_app_version,
            latest_app_version=latest_app,
            current_model_generation=current_model_generation,
            latest_model_generation=latest_gen,
            notes=str(manifest.get("release_notes", "A newer worker package or model is available.")),
            manifest=manifest,
        )
    return UpdateCheckResult(
        status="up_to_date",
        current_app_version=current_app_version,
        latest_app_version=latest_app,
        current_model_generation=current_model_generation,
        latest_model_generation=latest_gen,
        notes="Worker software and model are up to date.",
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# End-to-End Everyday Worker Startup Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerStartupReport:
    """Consolidated startup snapshot handed to Phase 2 Worker Mode UX."""

    ok: bool
    paths: WorkerPaths
    environment: EnvironmentCheckReport
    config: Optional[AdminProvisioningConfig]
    model: ModelLoadResult
    update: UpdateCheckResult
    hardware: RecoveryStatus
    started_at_utc: str = field(default_factory=_utc_now_iso)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "started_at_utc": self.started_at_utc,
            "worker_home": str(self.paths.root),
            "environment": self.environment.to_dict(),
            "config": redact_config_for_log(self.config),
            "model": {
                "ok": self.model.ok,
                "version_id": self.model.version_id,
                "source": self.model.source,
                "sha256": self.model.sha256,
                "reason": self.model.reason,
            },
            "update": {
                "status": self.update.status,
                "current_app_version": self.update.current_app_version,
                "latest_app_version": self.update.latest_app_version,
                "notes": self.update.notes,
            },
            "hardware": {
                "connected": self.hardware.connected,
                "ports": list(self.hardware.discovery.ports),
                "fingers": list(self.hardware.discovery.available_fingers),
                "glove_mode": (
                    self.hardware.discovery.config.glove_mode
                    if self.hardware.discovery.config
                    else "disconnected"
                ),
                "restored_calibration": self.hardware.restored_calibration,
                "needs_calibration": self.hardware.needs_calibration,
                "prompt_key": self.hardware.prompt_key,
                "prompt_text": self.hardware.prompt_text,
            },
        }


def run_worker_startup(
    *,
    root_dir: Optional[Path] = None,
    fallback_model_path: Optional[Path] = Path("models/paper_bag_tacnet.npz"),
    pull_from_hf: bool = True,
    detector: Optional[HardwareAutoDetector] = None,
    calibration_manager: Optional[SafeCalibrationManager] = None,
    update_fetcher: Optional[Callable[[str, float], Mapping[str, Any]]] = None,
    connect_attempts: int = 1,
) -> WorkerStartupReport:
    """Execute the full zero-terminal worker startup sequence."""
    paths = WorkerPaths.resolve(root_dir)
    env_report = validate_worker_environment(paths)
    cfg = load_worker_config(paths)

    releases = ModelReleaseManager(paths)
    model_res = releases.load_active_model(
        config=cfg,
        fallback_model_path=fallback_model_path,
        pull_from_hf=pull_from_hf,
    )
    cur_gen = int(model_res.model.model_generation) if model_res.model is not None else None
    update_res = check_for_updates(
        current_app_version=APP_VERSION,
        current_model_generation=cur_gen,
        manifest_source=cfg.update_manifest_url if cfg else None,
        fetcher=update_fetcher,
    )

    det = detector or HardwareAutoDetector()
    cal = calibration_manager or SafeCalibrationManager()
    supervisor = GloveConnectionSupervisor(
        det,
        cal,
        state_path=paths.hardware_state_path,
    )
    hw_status = supervisor.connect_or_recover(max_attempts=connect_attempts)

    overall_ok = env_report.ok and model_res.ok
    return WorkerStartupReport(
        ok=overall_ok,
        paths=paths,
        environment=env_report,
        config=cfg,
        model=model_res,
        update=update_res,
        hardware=hw_status,
    )


def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m paxini_grip.worker_lifecycle",
        description="Worker runtime diagnostics, startup check, and launcher entry point.",
    )
    ap.add_argument(
        "action",
        choices=["status", "launch", "rollback"],
        default="status",
        nargs="?",
    )
    ap.add_argument("--worker-home", type=Path, default=None)
    ap.add_argument("--fallback-model", type=Path, default=Path("models/paper_bag_tacnet.npz"))
    ap.add_argument("--no-sync", action="store_true", help="Skip remote HF sync during startup.")
    ap.add_argument("--dry-run", action="store_true", help="Run startup validation and print JSON without opening Rerun.")
    ap.add_argument("--target-version", default=None, help="Target version ID for rollback.")
    args = ap.parse_args(argv)

    paths = WorkerPaths.resolve(args.worker_home)
    if args.action == "rollback":
        res = ModelReleaseManager(paths).rollback(target_version=args.target_version)
        print(json.dumps({"ok": res.ok, "active_version": res.active_version, "reason": res.reason}, indent=2))
        return 0 if res.ok else 1

    report = run_worker_startup(
        root_dir=paths.root,
        fallback_model_path=args.fallback_model,
        pull_from_hf=not args.no_sync,
    )
    summary = report.to_summary_dict()
    if args.action == "status" or args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0 if report.ok else 1

    # Everyday worker launch: hand off to the 100% Rerun Worker Mode (default) or legacy flows
    cfg = report.config
    worker_id = cfg.device_id if cfg and cfg.device_id else "worker_01"
    mode = cfg.worker_mode if cfg and cfg.worker_mode in ("collect", "game") else "worker"

    if mode == "worker":
        from .worker_mode import run_worker_mode

        return run_worker_mode(
            worker_home=paths.root,
            fallback_model=args.fallback_model,
            no_sync=args.no_sync,
        )
    model_path = report.model.model_path or args.fallback_model

    from . import challenge_runner

    if mode == "collect":
        return challenge_runner.run_collect_explore(
            label=(cfg.product_catalog[0] if cfg and cfg.product_catalog else "fresh_soft_bun"),
            sample_id=f"{worker_id}_{datetime.now().strftime('%m%d_%H%M')}",
            explorations=5,
            out_dir=paths.shifts_dir / datetime.now().strftime("%Y%m%d_%H%M%S"),
            operator_id=worker_id,
            ports=list(report.hardware.discovery.ports) or None,
            calibrate=True,
            camera_index=0,
            audio=True,
            spawn=True,
            auto_tare=True,
        )

    return challenge_runner.run_paper_bag_challenge(
        model_path=model_path,
        live_dataset_dir=paths.shifts_dir / datetime.now().strftime("%Y%m%d_%H%M%S"),
        ports=list(report.hardware.discovery.ports) or None,
        calibrate=True,
        audio=True,
        spawn=True,
        game_mode=True,
        record_verified=True,
        operator_id=worker_id,
    )


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "APP_VERSION",
    "AdminProvisioningConfig",
    "DEFAULT_PRODUCT_CATALOG",
    "ENV_WORKER_HOME",
    "EnvironmentCheckItem",
    "EnvironmentCheckReport",
    "IntegrityCheckResult",
    "KEYCHAIN_SERVICE_NAME",
    "ModelLoadResult",
    "ModelReleaseManager",
    "ONE_TIME_PROVISION_FILENAME",
    "ONE_TIME_PROVISION_SCHEMA",
    "ReleaseOperationResult",
    "SUPPORTED_LANGUAGES",
    "UpdateCheckResult",
    "WorkerPaths",
    "WorkerStartupReport",
    "check_for_updates",
    "import_one_time_provisioning_file",
    "is_worker_provisioned",
    "load_worker_config",
    "load_worker_secret_token",
    "provision_worker",
    "redact_config_for_log",
    "run_worker_startup",
    "validate_worker_environment",
    "verify_model_integrity",
]
