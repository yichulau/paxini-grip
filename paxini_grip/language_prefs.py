"""Worker language preference: first-launch choice, persistence, and admin preconfiguration.

Everything lives in the worker's persistent home (``~/Library/Application Support/PaxiniGrip``
on macOS, ``PAXINI_WORKER_HOME`` when set) — **never inside the replaceable ``.app`` bundle** —
so the choice survives app restarts, reboots and ``.app`` upgrades.

Precedence (highest first), see :func:`resolve_worker_language`:

1. ``cli``               ``paxini-grip worker --lang id-ID`` / ``--language id-ID``
2. ``saved_preference``  ``<home>/config/language_preference.json`` (first-launch choice or a
                         later on-screen language switch by the worker)
3. ``env``               ``PAXINI_DEFAULT_LANGUAGE=id-ID`` in the process environment (the
                         standalone launcher exports every key of ``pilot_config.env``)
4. ``pilot_config``      ``PAXINI_DEFAULT_LANGUAGE=id-ID`` read directly from
                         ``<home>/pilot_config.env`` (works with every launcher)
5. ``worker_config``     ``default_language`` written by ``paxini-grip provision-worker --language``
6. ``builtin_default``   ``en`` (:data:`paxini_grip.i18n.DEFAULT_LANGUAGE`)

The first-launch language selector is shown when neither (1) nor (2) is present; the admin
default (3–5) is preselected and spoken first. Invalid values are skipped (never crash the
worker) and reported in :attr:`LanguageResolution.warnings`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .i18n import DEFAULT_LANGUAGE, is_supported_language, language_tag, normalize_language

ENV_DEFAULT_LANGUAGE = "PAXINI_DEFAULT_LANGUAGE"
PILOT_CONFIG_FILENAME = "pilot_config.env"
LANGUAGE_PREF_FILENAME = "language_preference.json"
LANGUAGE_PREF_SCHEMA = "paxini_worker_language_pref_v1"
PILOT_LOCKED_ENV: Dict[str, str] = {
    "PAXINI_PILOT_COLLECTION_ONLY": "1",
    "PAXINI_DISABLE_ONLINE_LEARNING": "1",
    "PAXINI_ALLOW_AUTO_PROMOTE": "0",
}

SOURCE_CLI = "cli"
SOURCE_SAVED = "saved_preference"
SOURCE_ENV = "env"
SOURCE_PILOT_CONFIG = "pilot_config"
SOURCE_WORKER_CONFIG = "worker_config"
SOURCE_BUILTIN = "builtin_default"
PRECEDENCE: Tuple[str, ...] = (
    SOURCE_CLI,
    SOURCE_SAVED,
    SOURCE_ENV,
    SOURCE_PILOT_CONFIG,
    SOURCE_WORKER_CONFIG,
    SOURCE_BUILTIN,
)


def language_pref_path(worker_home: Path) -> Path:
    return Path(worker_home) / "config" / LANGUAGE_PREF_FILENAME


def pilot_config_path(worker_home: Path) -> Path:
    return Path(worker_home) / PILOT_CONFIG_FILENAME


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse a simple ``KEY=VALUE`` env file (``#`` comments, optional ``export``, quotes)."""
    parsed: Dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return parsed
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def load_saved_language(worker_home: Path) -> Optional[str]:
    """Return the persisted worker choice (normalised), or ``None`` if absent / unreadable."""
    path = language_pref_path(worker_home)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, Mapping):
        return None
    lang = raw.get("language")
    if not is_supported_language(lang):
        return None
    return normalize_language(str(lang))


def save_language_preference(worker_home: Path, lang: str, *, source: str = "worker") -> Path:
    """Atomically persist the worker's language choice outside the ``.app`` bundle."""
    code = normalize_language(lang, strict=True)
    path = language_pref_path(worker_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": LANGUAGE_PREF_SCHEMA,
        "language": code,
        "language_tag": language_tag(code),
        "source": str(source),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def clear_language_preference(worker_home: Path) -> bool:
    """Admin: forget the worker's saved choice so the first-launch selector is shown again."""
    path = language_pref_path(worker_home)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _default_pilot_config_lines() -> List[str]:
    loc = (
        r"%LOCALAPPDATA%\PaxiniGrip\pilot_config.env"
        if os.name == "nt"
        else "~/Library/Application Support/PaxiniGrip/pilot_config.env"
    )
    return [
        "# Paxini Grip Collection-First Pilot Configuration",
        f"# Persisted at {loc}",
        "# Survives application restart, machine reboot, and application upgrades.",
        "PAXINI_PILOT_COLLECTION_ONLY=1",
        "PAXINI_DISABLE_ONLINE_LEARNING=1",
        "PAXINI_ALLOW_AUTO_PROMOTE=0",
    ]


def _extract_env_key(line: str) -> str:
    bare = line.strip()
    if bare.startswith("export "):
        bare = bare[len("export "):].strip()
    return bare.split("=", 1)[0].strip() if "=" in bare else ""


def ensure_pilot_config(
    worker_home: Path,
    *,
    seed_template: Optional[Path] = None,
    enforce_locks: bool = True,
) -> Dict[str, str]:
    """Ensure ``<worker_home>/pilot_config.env`` exists and enforces collection-only pilot locks.

    Preserves comments and non-locked admin keys (e.g. ``PAXINI_DEFAULT_LANGUAGE``), while
    atomically seeding missing files and repairing any missing or tampered locked keys when
    ``enforce_locks=True``.
    """
    path = pilot_config_path(worker_home)
    path.parent.mkdir(parents=True, exist_ok=True)

    changed = False
    if path.exists():
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            lines = _default_pilot_config_lines()
            changed = True
    else:
        if seed_template is not None and Path(seed_template).is_file():
            try:
                lines = Path(seed_template).read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                lines = _default_pilot_config_lines()
        else:
            lines = _default_pilot_config_lines()
        changed = True

    if enforce_locks:
        seen_locked: Dict[str, bool] = {k: False for k in PILOT_LOCKED_ENV}
        rebuilt: List[str] = []
        for line in lines:
            k = _extract_env_key(line)
            if k in PILOT_LOCKED_ENV:
                expected_line = f"{k}={PILOT_LOCKED_ENV[k]}"
                if not seen_locked[k]:
                    if line.strip() != expected_line:
                        changed = True
                    rebuilt.append(expected_line)
                    seen_locked[k] = True
                else:
                    changed = True  # remove duplicate entry
            else:
                rebuilt.append(line)
        for k, v in PILOT_LOCKED_ENV.items():
            if not seen_locked[k]:
                rebuilt.append(f"{k}={v}")
                changed = True
        lines = rebuilt

    if changed:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp, 0o644)
        os.replace(tmp, path)

    return parse_env_file(path)


def enforce_pilot_collection_env(
    env: Optional[Dict[str, str]] = None,
    *,
    worker_home: Optional[Path] = None,
    seed_template: Optional[Path] = None,
) -> Dict[str, str]:
    """Seed/repair ``pilot_config.env``, export non-locked keys, and force collection-only locks.

    Resists hostile caller environment overrides (e.g. ``PAXINI_PILOT_COLLECTION_ONLY=0``).
    """
    target_env = os.environ if env is None else env
    file_vals: Dict[str, str] = {}
    if worker_home is not None:
        file_vals = ensure_pilot_config(
            worker_home,
            seed_template=seed_template,
            enforce_locks=True,
        )
        for k, v in file_vals.items():
            if k not in PILOT_LOCKED_ENV and k not in target_env:
                target_env[k] = v
    for k, v in PILOT_LOCKED_ENV.items():
        target_env[k] = v
    return {**file_vals, **PILOT_LOCKED_ENV}


def set_admin_default_language(worker_home: Path, lang: str) -> Path:
    """Admin provisioning: set ``PAXINI_DEFAULT_LANGUAGE`` in ``<home>/pilot_config.env``.

    Every other line (collection-only pilot locks, comments) is preserved verbatim; the file is
    created with the standard pilot defaults when missing, and replaced atomically.
    """
    code = normalize_language(lang, strict=True)
    path = pilot_config_path(worker_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = _default_pilot_config_lines()

    def _is_placeholder(line: str) -> bool:  # e.g. "# PAXINI_DEFAULT_LANGUAGE=id-ID" in the template
        bare = line.strip()
        return bare.startswith("#") and _extract_env_key(bare.lstrip("#")) == ENV_DEFAULT_LANGUAGE

    has_active = any(_extract_env_key(line) == ENV_DEFAULT_LANGUAGE for line in lines)
    new_line = f"{ENV_DEFAULT_LANGUAGE}={language_tag(code)}"
    out: List[str] = []
    replaced = False
    for line in lines:
        target = _extract_env_key(line) == ENV_DEFAULT_LANGUAGE if has_active else _is_placeholder(line)
        if target:
            if not replaced:
                out.append(new_line)
                replaced = True
            continue
        out.append(line)
    if not replaced:
        out += [
            "# Worker Mode default language (admin). Workers may still choose another language;",
            "# their choice is saved in config/language_preference.json and wins over this default.",
            f"{ENV_DEFAULT_LANGUAGE}={language_tag(code)}",
        ]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    return path


@dataclass(frozen=True)
class LanguageResolution:
    """Outcome of :func:`resolve_worker_language`."""

    language: str
    source: str
    admin_default: str
    admin_default_source: str
    first_launch: bool
    warnings: Tuple[str, ...] = ()
    candidates: Dict[str, Optional[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "language_tag": language_tag(self.language),
            "source": self.source,
            "admin_default": self.admin_default,
            "admin_default_source": self.admin_default_source,
            "first_launch": self.first_launch,
            "warnings": list(self.warnings),
            "candidates": dict(self.candidates),
            "precedence": list(PRECEDENCE),
        }


def resolve_worker_language(
    *,
    cli_language: Optional[str] = None,
    worker_home: Optional[Path] = None,
    provisioned_language: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> LanguageResolution:
    """Resolve the Worker Mode language with documented precedence (see module docstring)."""
    environ = os.environ if env is None else env
    warnings: List[str] = []
    home = Path(worker_home) if worker_home is not None else None

    saved = load_saved_language(home) if home is not None else None
    env_val = str(environ.get(ENV_DEFAULT_LANGUAGE, "") or "").strip() or None
    pilot_val: Optional[str] = None
    if home is not None:
        pilot_val = (parse_env_file(pilot_config_path(home)).get(ENV_DEFAULT_LANGUAGE) or "").strip() or None
    prov_val = str(provisioned_language or "").strip() or None

    candidates: Dict[str, Optional[str]] = {
        SOURCE_CLI: str(cli_language).strip() if cli_language else None,
        SOURCE_SAVED: saved,
        SOURCE_ENV: env_val,
        SOURCE_PILOT_CONFIG: pilot_val,
        SOURCE_WORKER_CONFIG: prov_val,
        SOURCE_BUILTIN: DEFAULT_LANGUAGE,
    }

    def _first_valid(sources: Tuple[str, ...]) -> Tuple[str, str]:
        for src in sources:
            val = candidates.get(src)
            if not val:
                continue
            if is_supported_language(val):
                return normalize_language(val), src
            # Legacy provisioning codes (vi/es/fr) silently fall back; anything else is reported.
            if src != SOURCE_WORKER_CONFIG:
                warnings.append(f"ignored unsupported language {val!r} from {src}")
        return DEFAULT_LANGUAGE, SOURCE_BUILTIN

    admin_lang, admin_src = _first_valid((SOURCE_ENV, SOURCE_PILOT_CONFIG, SOURCE_WORKER_CONFIG))
    lang, src = _first_valid(PRECEDENCE[:2])
    if src == SOURCE_BUILTIN:
        lang, src = admin_lang, admin_src
    first_launch = src not in (SOURCE_CLI, SOURCE_SAVED)
    return LanguageResolution(
        language=lang,
        source=src,
        admin_default=admin_lang,
        admin_default_source=admin_src,
        first_launch=first_launch,
        warnings=tuple(dict.fromkeys(warnings)),
        candidates=candidates,
    )


__all__ = [
    "ENV_DEFAULT_LANGUAGE",
    "PILOT_LOCKED_ENV",
    "clear_language_preference",
    "enforce_pilot_collection_env",
    "ensure_pilot_config",
    "set_admin_default_language",
    "LANGUAGE_PREF_FILENAME",
    "LanguageResolution",
    "PILOT_CONFIG_FILENAME",
    "PRECEDENCE",
    "language_pref_path",
    "load_saved_language",
    "parse_env_file",
    "pilot_config_path",
    "resolve_worker_language",
    "save_language_preference",
]
