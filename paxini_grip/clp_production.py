"""Production Continuous Learning Pipeline (CLP) Wiring: Legacy Inbox Scoping,
Prospective Admission Bridge, Outbox/Inbox Dispatch, Heartbeat Routing & Eval Ingestion.

Zero unconditional POSIX-only imports (cross-platform Windows / macOS / Linux).
Never weakens historical locks, holdout exclusions, quarantines, or worker collection-only guards.
Never auto-promotes champion models (explicit YC approval always required).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from paxini_grip.clp_evaluator import (
    GEN5_DEFAULT_MODEL_PATH,
    HoldoutLeakageError,
    IntegrityError,
    _sha256_file,
)
from paxini_grip.clp_queue import (
    CLPJob,
    CLPQueue,
    ComputeProbeResult,
    ComputeRoutingDecision,
    ComputeTarget,
    EXCLUDED_EVAL_SPLITS,
    EligibleSpecimenRecord,
    JobState,
    TERMINAL_STATES,
    TriggerConfig,
    TriggerEvaluation,
    atomic_write_json,
    evaluate_training_trigger,
    file_lock,
    parse_utc_iso,
    probe_compute_environment,
    select_compute_target,
    utc_now_iso,
    validate_hf_revision,
    write_dashboard_atomic,
)
from paxini_grip.dataset_recorder import _append_jsonl_durable
from paxini_grip.episode_qc import SourceProvenance, normalize_source_provenance
from paxini_grip.prospective_admission import (
    HISTORICAL_GUARD_MODE_PRODUCTION,
    HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY,
    HISTORICAL_HF_REVISION,
    HISTORICAL_SPLIT_SHA256,
    STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    HistoricalSplitIndex,
    ProspectivePartition,
    StagingIsolationError,
    admit_prospective_cohort,
    load_historical_split_index,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROSPECTIVE_CUTOFF_UTC: str = "2027-01-01T00:00:00Z"
DEFAULT_HISTORICAL_SPLITS_PATH: Path = (
    REPO_ROOT / "reports" / "ws_b" / "manifests" / "partition_6class_conservative_f5e872b4.json"
)
DEFAULT_STUDIO_HEARTBEAT_MAX_AGE_S: float = 1200.0  # 20 minutes (4x 5-min Studio poll interval)

DECISION_HISTORICAL_NOT_PROSPECTIVE: str = "HISTORICAL_NOT_PROSPECTIVE"
DECISION_PROSPECTIVE_CANDIDATE: str = "PROSPECTIVE_CANDIDATE"
DECISION_CORRUPT_ARCHIVE: str = "CORRUPT_ARCHIVE"

SCOPING_LOG_SCHEMA: str = "paxini_clp_inbox_scoping_v1"
SCOPING_LOG_FILENAME: str = "inbox_scoping_decisions.jsonl"

DISPATCH_JOB_SCHEMA: str = "paxini_clp_dispatch_job_v1"
DISPATCH_RESULT_SCHEMA: str = "paxini_clp_dispatch_result_v1"
STUDIO_HEARTBEAT_SCHEMA: str = "paxini_clp_studio_heartbeat_v1"
DISPATCH_BRANCH_DEFAULT: str = "clp-dispatch"
RESULT_CONSUMED_MARKER: str = ".result_consumed.json"

_DATE_SHIFT_DIR_RE = re.compile(r"(?:^|/)shifts/(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:/|$)")
_DATE_PREFIX_COMPACT_RE = re.compile(r"^(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])_")
_DATE_PREFIX_ISO_RE = re.compile(r"^(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?=$|[^0-9])")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DISPATCH_ALLOWED_GIT_PATH_RE = re.compile(
    r"^(?:production|staging)/(?:outbox/[A-Za-z0-9._-]+/job\.json|inbox/[A-Za-z0-9._-]+/result\.json|heartbeats/studio_worker\.json)$"
)
_DISPATCH_FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".zip",
        ".npz",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
        ".npy",
        ".pkl",
        ".pickle",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".env",
        ".pem",
        ".key",
        ".ckpt",
    }
)
_DISPATCH_FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "locked_final_evaluation",
    "untouched_final_holdout",
    "holdout",
    "quarantine",
    "independent_val",
    "blinded_outcome",
)
_DISPATCH_FORBIDDEN_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "admitted_episodes",
        "episodes",
        "locked_final_evaluation",
        "locked_specimen_ids",
        "untouched_final_holdout",
        "blinded_outcomes",
        "tactile_taxels",
        "resultant_wrench",
        "raw_tactile_measurements",
    }
)
_DISPATCH_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
)
_DISPATCH_MAX_JSON_BYTES: int = 512 * 1024
_LEGACY_BASELINE_FILENAMES: frozenset[str] = frozenset(
    {
        "paper_bag_joint_391.zip",
        "baseline.zip",
    }
)

_FORBIDDEN_HIST_EVAL_CACHE: Dict[str, Tuple[frozenset[str], frozenset[str], frozenset[str]]] = {}
_FORBIDDEN_HIST_NON_TRAIN_CACHE: Dict[str, Tuple[frozenset[str], frozenset[str], frozenset[str]]] = {}
_CANONICAL_HIST_TRAIN_CACHE: Dict[str, Tuple[frozenset[str], frozenset[str], frozenset[str]]] = {}


def load_forbidden_historical_non_train_sets(
    historical_splits: Optional[Path | str] = None,
) -> Tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(specimen_ids_lower, raw_sha256s_lower, active_sha256s_lower)`` for ALL
    non-train canonical historical buckets: ``independent_val``, ``untouched_final_holdout``,
    ``embargo_buffer``, ``quarantined_dec28_disputed``, and ``quarantined_3f_hardware_confound``.
    """
    eff_path = DEFAULT_HISTORICAL_SPLITS_PATH if historical_splits is None else historical_splits
    if eff_path is None:
        return frozenset(), frozenset(), frozenset()
    p = Path(eff_path)
    if not p.exists() or not p.is_file():
        return frozenset(), frozenset(), frozenset()
    key = str(p.resolve())
    cached = _FORBIDDEN_HIST_NON_TRAIN_CACHE.get(key)
    if cached is not None:
        return cached

    sids: Set[str] = set()
    raw_shas: Set[str] = set()
    act_shas: Set[str] = set()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        splits = doc.get("splits") if isinstance(doc, Mapping) else None
        if isinstance(splits, Mapping):
            for split_name, rows in splits.items():
                if str(split_name).strip().lower() == "train":
                    continue
                for row in rows or ():
                    if not isinstance(row, Mapping):
                        continue
                    sid = str(row.get("physical_specimen_id") or "").strip().lower()
                    if sid:
                        sids.add(sid)
                    rsha = str(row.get("raw_tactile_sha256") or "").strip().lower()
                    if rsha:
                        raw_shas.add(rsha)
                    asha = str(row.get("active_contact_tactile_sha256") or "").strip().lower()
                    if asha:
                        act_shas.add(asha)
    except Exception:
        return frozenset(), frozenset(), frozenset()

    res = (frozenset(sids), frozenset(raw_shas), frozenset(act_shas))
    _FORBIDDEN_HIST_NON_TRAIN_CACHE[key] = res
    return res


def load_canonical_historical_train_sets(
    historical_splits: Optional[Path | str] = None,
) -> Tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(specimen_ids_lower, raw_sha256s_lower, active_sha256s_lower)`` strictly for
    canonical historical ``train`` (890 episodes).
    """
    eff_path = DEFAULT_HISTORICAL_SPLITS_PATH if historical_splits is None else historical_splits
    if eff_path is None:
        return frozenset(), frozenset(), frozenset()
    p = Path(eff_path)
    if not p.exists() or not p.is_file():
        return frozenset(), frozenset(), frozenset()
    key = str(p.resolve())
    cached = _CANONICAL_HIST_TRAIN_CACHE.get(key)
    if cached is not None:
        return cached

    sids: Set[str] = set()
    raw_shas: Set[str] = set()
    act_shas: Set[str] = set()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        splits = doc.get("splits") if isinstance(doc, Mapping) else None
        if isinstance(splits, Mapping):
            for row in splits.get("train") or ():
                if not isinstance(row, Mapping):
                    continue
                sid = str(row.get("physical_specimen_id") or "").strip().lower()
                if sid:
                    sids.add(sid)
                rsha = str(row.get("raw_tactile_sha256") or "").strip().lower()
                if rsha:
                    raw_shas.add(rsha)
                asha = str(row.get("active_contact_tactile_sha256") or "").strip().lower()
                if asha:
                    act_shas.add(asha)
    except Exception:
        return frozenset(), frozenset(), frozenset()

    res = (frozenset(sids), frozenset(raw_shas), frozenset(act_shas))
    _CANONICAL_HIST_TRAIN_CACHE[key] = res
    return res


class HFArchiveResolutionError(RuntimeError):
    """Raised when a job's archive cannot be resolved on Hugging Face at the frozen revision
    by matching BOTH basename and SHA-256, or maps to a forbidden holdout/eval path.
    """

    def __init__(self, reason_code: str, detail: str = "") -> None:
        self.reason_code = str(reason_code)
        self.detail = str(detail)
        msg = f"{self.reason_code}:{self.detail}" if self.detail else self.reason_code
        super().__init__(msg)


def load_forbidden_historical_eval_sets(
    historical_splits: Optional[Path | str] = DEFAULT_HISTORICAL_SPLITS_PATH,
) -> Tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(specimen_ids_lower, raw_sha256s_lower, active_sha256s_lower)`` for
    historical ``independent_val`` and ``untouched_final_holdout`` splits.

    Staging and production dispatch jobs must NEVER reference these specimens or archives.
    """
    if historical_splits is None:
        return frozenset(), frozenset(), frozenset()
    p = Path(historical_splits)
    if not p.exists() or not p.is_file():
        return frozenset(), frozenset(), frozenset()
    key = str(p.resolve())
    cached = _FORBIDDEN_HIST_EVAL_CACHE.get(key)
    if cached is not None:
        return cached

    sids: Set[str] = set()
    raw_shas: Set[str] = set()
    act_shas: Set[str] = set()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        splits = doc.get("splits") if isinstance(doc, Mapping) else None
        if isinstance(splits, Mapping):
            for split_name in ("independent_val", "untouched_final_holdout"):
                rows = splits.get(split_name) or ()
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    sid = str(row.get("physical_specimen_id") or "").strip().lower()
                    if sid:
                        sids.add(sid)
                    rsha = str(row.get("raw_tactile_sha256") or "").strip().lower()
                    if rsha:
                        raw_shas.add(rsha)
                    asha = str(row.get("active_contact_tactile_sha256") or "").strip().lower()
                    if asha:
                        act_shas.add(asha)
    except Exception:
        return frozenset(), frozenset(), frozenset()

    res = (frozenset(sids), frozenset(raw_shas), frozenset(act_shas))
    _FORBIDDEN_HIST_EVAL_CACHE[key] = res
    return res


def _extract_next_link_url(link_header: Optional[str]) -> Optional[str]:
    """Parse RFC 5988 ``Link: <url>; rel="next"`` pagination header from HF tree API."""
    if not link_header:
        return None
    for part in str(link_header).split(","):
        segs = [s.strip() for s in part.split(";")]
        if len(segs) >= 2 and any(s.lower() == 'rel="next"' for s in segs[1:]):
            url_part = segs[0]
            if url_part.startswith("<") and url_part.endswith(">"):
                return url_part[1:-1].strip()
    return None


def list_hf_dataset_tree(
    hf_dataset: str,
    hf_revision: str,
    *,
    hf_local_mirror: Optional[Path | str] = None,
    hf_tree_lister: Optional[Callable[[str, str], Sequence[Mapping[str, Any]]]] = None,
    timeout_s: int = 30,
) -> List[Dict[str, Any]]:
    """List files in a public Hugging Face dataset tree at an exact frozen 40-char revision.

    Uses anonymous public API (NO token) at:
      ``https://huggingface.co/api/datasets/<hf_dataset>/tree/<hf_revision>?recursive=true``
    Supports ``hf_tree_lister`` injection and ``hf_local_mirror`` for offline/test runs.
    """
    frozen_rev = validate_hf_revision(hf_revision)
    dataset_clean = str(hf_dataset or "").strip()
    if not dataset_clean:
        raise ValueError("hf_dataset cannot be empty")

    if hf_tree_lister is not None:
        raw_entries = list(hf_tree_lister(dataset_clean, frozen_rev))
        out: List[Dict[str, Any]] = []
        for item in raw_entries:
            if not isinstance(item, Mapping):
                continue
            item_type = str(item.get("type") or "file").strip().lower()
            if item_type not in ("file", "blob", ""):
                continue
            rel_p = str(item.get("path") or "").strip().replace("\\", "/").lstrip("/")
            if not rel_p:
                continue
            lfs = item.get("lfs") if isinstance(item.get("lfs"), Mapping) else {}
            sha = str(item.get("sha256") or lfs.get("oid") or "").strip().lower()
            if sha and not _SHA256_HEX_RE.match(sha):
                sha = ""
            out.append(
                {
                    "type": "file",
                    "path": rel_p,
                    "sha256": sha,
                    "size": int(lfs.get("size") or item.get("size") or 0),
                }
            )
        return out

    mirror_root: Optional[Path] = None
    if hf_local_mirror is not None:
        mirror_root = Path(hf_local_mirror)
    else:
        env_mirror = os.environ.get("PAXINI_HF_LOCAL_MIRROR", "").strip()
        if env_mirror:
            mirror_root = Path(env_mirror)

    if mirror_root is not None:
        rev_dir = mirror_root / frozen_rev
        scan_root = rev_dir if rev_dir.is_dir() else mirror_root
        if not scan_root.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for fp in sorted(scan_root.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(scan_root).as_posix()
            sha = _sha256_file(fp).lower()
            size = fp.stat().st_size
            entries.append({"type": "file", "path": rel, "sha256": sha, "size": int(size)})
        return entries

    # Public Hugging Face Hub dataset tree API (anonymous — no Authorization header / no token)
    base_url = (
        f"https://huggingface.co/api/datasets/{dataset_clean}/tree/{frozen_rev}"
        "?recursive=true&expand=false"
    )
    entries = []
    next_url: Optional[str] = base_url
    visited: Set[str] = set()
    max_pages = 50
    while next_url and next_url not in visited and len(visited) < max_pages:
        visited.add(next_url)
        req = urllib.request.Request(
            next_url,
            headers={
                "User-Agent": "paxini-clp-dispatch/1.0",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
                link_hdr = resp.headers.get("Link")
        except urllib.error.HTTPError as exc:
            raise HFArchiveResolutionError(
                "hf_tree_api_http_error",
                f"status={exc.code};dataset={dataset_clean};revision={frozen_rev[:12]}",
            ) from exc
        except Exception as exc:
            raise HFArchiveResolutionError(
                "hf_tree_api_error",
                f"{type(exc).__name__}:{exc};dataset={dataset_clean};revision={frozen_rev[:12]}",
            ) from exc

        parsed = json.loads(raw_body or "[]")
        if not isinstance(parsed, list):
            raise HFArchiveResolutionError(
                "hf_tree_api_unexpected_response",
                f"dataset={dataset_clean};revision={frozen_rev[:12]}",
            )
        for item in parsed:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("type") or "").strip().lower() != "file":
                continue
            rel_p = str(item.get("path") or "").strip().replace("\\", "/").lstrip("/")
            if not rel_p:
                continue
            lfs = item.get("lfs") if isinstance(item.get("lfs"), Mapping) else {}
            sha = str(item.get("sha256") or lfs.get("oid") or "").strip().lower()
            if sha and not _SHA256_HEX_RE.match(sha):
                sha = ""
            entries.append(
                {
                    "type": "file",
                    "path": rel_p,
                    "sha256": sha,
                    "size": int(lfs.get("size") or item.get("size") or 0),
                }
            )
        next_url = _extract_next_link_url(link_hdr)
    return entries


def resolve_hf_archive_paths(
    prospective_archives: Sequence[str],
    archive_sha256s: Mapping[str, str],
    *,
    hf_dataset: str,
    hf_revision: str,
    hf_local_mirror: Optional[Path | str] = None,
    hf_tree_lister: Optional[Callable[[str, str], Sequence[Mapping[str, Any]]]] = None,
    tree_entries: Optional[Sequence[Mapping[str, Any]]] = None,
    timeout_s: int = 30,
) -> Dict[str, Any]:
    """Resolve flat/local inbox archive paths to exact Hugging Face dataset paths at ``hf_revision``.

    Matches EVERY archive by **both basename AND SHA-256** against the HF dataset tree at the
    frozen 40-char revision (public API, no token). Refuses forbidden holdout/independent_val
    paths fail-closed. Raises ``HFArchiveResolutionError`` with a clear reason if any archive
    is absent from HF at that revision or its SHA-256 does not match.
    """
    frozen_rev = validate_hf_revision(hf_revision)
    clean_archives = sorted(
        {str(a).strip().replace("\\", "/") for a in prospective_archives if str(a).strip()}
    )
    if not clean_archives:
        raise HFArchiveResolutionError("hf_no_archives_listed", f"revision={frozen_rev[:12]}")

    # Validate every requested archive path & sha upfront
    norm_shas: Dict[str, str] = {}
    for rel_arch in clean_archives:
        if is_forbidden_archive_rel_path(rel_arch):
            raise HFArchiveResolutionError("hf_archive_forbidden_path", rel_arch)
        exp_sha = str(archive_sha256s.get(rel_arch) or "").strip().lower()
        if not exp_sha or not _SHA256_HEX_RE.match(exp_sha):
            raise HFArchiveResolutionError("hf_archive_missing_expected_sha256", rel_arch)
        norm_shas[rel_arch] = exp_sha

    if tree_entries is None:
        raw_tree = list_hf_dataset_tree(
            hf_dataset,
            frozen_rev,
            hf_local_mirror=hf_local_mirror,
            hf_tree_lister=hf_tree_lister,
            timeout_s=timeout_s,
        )
    else:
        raw_tree = []
        for item in tree_entries:
            if not isinstance(item, Mapping):
                continue
            item_type = str(item.get("type") or "file").strip().lower()
            if item_type not in ("file", "blob", ""):
                continue
            rel_p = str(item.get("path") or "").strip().replace("\\", "/").lstrip("/")
            if not rel_p:
                continue
            lfs = item.get("lfs") if isinstance(item.get("lfs"), Mapping) else {}
            sha = str(item.get("sha256") or lfs.get("oid") or "").strip().lower()
            if sha and not _SHA256_HEX_RE.match(sha):
                sha = ""
            raw_tree.append({"type": "file", "path": rel_p, "sha256": sha})

    # Index tree entries by basename (case-sensitive exact basename)
    by_basename: Dict[str, List[Tuple[str, str]]] = {}
    for entry in raw_tree:
        epath = str(entry.get("path") or "").strip().replace("\\", "/").lstrip("/")
        if not epath:
            continue
        bname = Path(epath).name
        esha = str(entry.get("sha256") or "").strip().lower()
        by_basename.setdefault(bname, []).append((epath, esha))

    archive_hf_paths: Dict[str, str] = {}
    hf_archives: List[Dict[str, str]] = []

    for rel_arch in clean_archives:
        exp_sha = norm_shas[rel_arch]
        bname = Path(rel_arch).name
        candidates = by_basename.get(bname) or []
        if not candidates:
            raise HFArchiveResolutionError(
                "hf_archive_not_found_at_revision",
                f"archive={rel_arch};basename={bname};revision={frozen_rev[:12]};dataset={hf_dataset}",
            )

        # Filter out forbidden holdout / independent_val / quarantine paths first
        allowed_cands = [(p, s) for (p, s) in candidates if not is_forbidden_archive_rel_path(p)]
        if not allowed_cands:
            raise HFArchiveResolutionError(
                "hf_archive_forbidden_path",
                f"archive={rel_arch};only_matched_forbidden={[p for p, _ in candidates][:3]}",
            )

        exact_matches = sorted(p for (p, s) in allowed_cands if s and s == exp_sha)
        if not exact_matches:
            seen_shas = sorted({s[:16] for _, s in allowed_cands if s})
            if seen_shas:
                raise HFArchiveResolutionError(
                    "hf_archive_sha256_mismatch",
                    f"archive={rel_arch};expected={exp_sha[:16]};hf_shas={','.join(seen_shas[:3])};"
                    f"revision={frozen_rev[:12]}",
                )
            raise HFArchiveResolutionError(
                "hf_archive_missing_hf_sha256",
                f"archive={rel_arch};candidates={[p for p, _ in allowed_cands][:3]};revision={frozen_rev[:12]}",
            )

        # Prefer exact rel_arch path if among SHA matches, otherwise deterministic sorted match
        resolved = rel_arch if rel_arch in exact_matches else exact_matches[0]
        archive_hf_paths[rel_arch] = resolved
        hf_archives.append(
            {
                "inbox_path": rel_arch,
                "hf_path": resolved,
                "sha256": exp_sha,
            }
        )

    return {
        "hf_dataset": hf_dataset,
        "hf_revision": frozen_rev,
        "archive_hf_paths": archive_hf_paths,
        "hf_archives": hf_archives,
        "hf_path": hf_archives[0]["hf_path"] if len(hf_archives) == 1 else None,
    }


# ---------------------------------------------------------------------------
# 1. Legacy Inbox Scoping (HISTORICAL_NOT_PROSPECTIVE vs PROSPECTIVE_CANDIDATE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InboxScopingDecision:
    """Deterministic recorded scoping decision for a shift archive or directory."""

    archive_path: str
    archive_rel_path: str
    archive_sha256: str
    decision: str  # HISTORICAL_NOT_PROSPECTIVE | PROSPECTIVE_CANDIDATE | CORRUPT_ARCHIVE
    reason_codes: Tuple[str, ...]
    cutoff_utc: str
    hf_revision: str
    episode_count_hint: int = 0
    earliest_recorded_utc: Optional[str] = None
    latest_recorded_utc: Optional[str] = None

    def to_dict(self, *, timestamp_utc: str) -> Dict[str, Any]:
        return {
            "schema": SCOPING_LOG_SCHEMA,
            "timestamp_utc": timestamp_utc,
            "hf_revision": self.hf_revision,
            "cutoff_utc": self.cutoff_utc,
            "archive_path": self.archive_path,
            "archive_rel_path": self.archive_rel_path,
            "archive_sha256": self.archive_sha256,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "episode_count_hint": int(self.episode_count_hint),
            "earliest_recorded_utc": self.earliest_recorded_utc,
            "latest_recorded_utc": self.latest_recorded_utc,
        }


@dataclass(frozen=True)
class InboxScopingResult:
    """Aggregated inbox scoping outcome."""

    cutoff_utc: str
    decisions: Tuple[InboxScopingDecision, ...]
    prospective_paths: Tuple[Path, ...]
    historical_not_prospective: int
    prospective_candidates: int
    corrupt_archives: Tuple[str, ...]
    integrity_failures: int
    scoping_log_path: Path

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "cutoff_utc": self.cutoff_utc,
            "historical_not_prospective": int(self.historical_not_prospective),
            "prospective_candidates": int(self.prospective_candidates),
            "corrupt_archives": list(self.corrupt_archives),
            "integrity_failures": int(self.integrity_failures),
            "prospective_paths": [str(p) for p in self.prospective_paths],
            "scoping_log_path": str(self.scoping_log_path),
        }


def _parse_cutoff_utc(cutoff_utc: str) -> datetime:
    dt = parse_utc_iso(cutoff_utc)
    if dt is None:
        raise ValueError(f"Invalid prospective cutoff ISO-8601 timestamp: {cutoff_utc!r}")
    return dt


def _extract_path_date(rel_posix: str) -> Optional[datetime]:
    """Extract an explicit shift date ONLY from a ``shifts/<YYYY-MM-DD>/`` directory
    or a date prefix at the start of the filename (``YYYYMMDD_`` or ``YYYY-MM-DD``).

    Never matches arbitrary 8-digit hex/numeric substrings inside content-addressed names
    such as ``<sid>_ab20261105cd.zip``.
    """
    m_dir = _DATE_SHIFT_DIR_RE.search(rel_posix)
    if m_dir:
        try:
            y, mo, d = int(m_dir.group(1)), int(m_dir.group(2)), int(m_dir.group(3))
            return datetime(y, mo, d, tzinfo=timezone.utc)
        except ValueError:
            pass

    fname = Path(rel_posix).name
    m_compact = _DATE_PREFIX_COMPACT_RE.match(fname)
    if m_compact:
        try:
            y, mo, d = int(m_compact.group(1)), int(m_compact.group(2)), int(m_compact.group(3))
            return datetime(y, mo, d, tzinfo=timezone.utc)
        except ValueError:
            pass

    m_iso = _DATE_PREFIX_ISO_RE.match(fname)
    if m_iso:
        try:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            return datetime(y, mo, d, tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


def _parse_timestamp_value(val: Any) -> Optional[datetime]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        if fval > 1_000_000_000.0:
            try:
                return datetime.fromtimestamp(fval, tz=timezone.utc)
            except (OSError, OverflowError, ValueError):
                return None
        return None
    s = str(val).strip()
    if not s:
        return None
    dt = parse_utc_iso(s)
    if dt is not None:
        return dt
    try:
        fval = float(s)
        if fval > 1_000_000_000.0:
            return datetime.fromtimestamp(fval, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        pass
    return None


def _collect_timestamps_from_mapping(obj: Mapping[str, Any]) -> List[datetime]:
    """Extract all recognised shift/manifest/episode timestamps written by real recorders."""
    found: List[datetime] = []
    for k in (
        "recorded_at_utc",
        "packed_at_utc",
        "updated_at_utc",
        "started_at_utc",
        "ended_at_utc",
        "created_at_utc",
        "uploaded_at",
        "timestamp_utc",
        "timestamp",
    ):
        if k in obj and obj.get(k) is not None:
            dt = _parse_timestamp_value(obj.get(k))
            if dt is not None:
                found.append(dt)
    return found


def _revision_is_historical(rev: Any) -> bool:
    s = str(rev or "").strip().lower()
    if not s:
        return False
    return s == HISTORICAL_HF_REVISION or s.startswith(HISTORICAL_HF_REVISION[:8])


def _load_existing_scoping_keys(log_path: Path) -> Set[Tuple[str, str, str]]:
    seen: Set[Tuple[str, str, str]] = set()
    if not log_path.exists():
        return seen
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, Mapping):
                seen.add(
                    (
                        str(rec.get("archive_rel_path") or ""),
                        str(rec.get("archive_sha256") or ""),
                        str(rec.get("decision") or ""),
                    )
                )
    except OSError:
        pass
    return seen


def _classify_zip_archive(
    zip_path: Path,
    *,
    shifts_dir: Path,
    cutoff_dt: datetime,
    cutoff_utc: str,
    hf_revision: str,
    historical_index: Optional[HistoricalSplitIndex],
    is_staging: bool,
) -> InboxScopingDecision:
    rel_posix = zip_path.relative_to(shifts_dir).as_posix()
    try:
        arch_sha = _sha256_file(zip_path)
    except OSError as exc:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256="",
            decision=DECISION_CORRUPT_ARCHIVE,
            reason_codes=(f"unreadable_archive:{type(exc).__name__}",),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
        )

    historical_reasons: List[str] = []
    prospective_reasons: List[str] = []
    all_timestamps: List[datetime] = []
    ep_count = 0
    hist_ep_hits = 0
    is_staging_archive = False
    staging_source_mode = ""
    is_legacy_baseline = False
    path_before_cutoff = False
    path_post_cutoff = False

    # 1. Path / filename checks
    rel_low = rel_posix.lower()
    fname_low = zip_path.name.lower()
    if fname_low in _LEGACY_BASELINE_FILENAMES or "/baseline/" in f"/{rel_low}":
        is_legacy_baseline = True
        historical_reasons.append("legacy_baseline_archive")

    path_dt = _extract_path_date(rel_posix)
    if path_dt is not None:
        if path_dt < cutoff_dt:
            path_before_cutoff = True
            historical_reasons.append(f"path_date_before_cutoff:{path_dt.strftime('%Y-%m-%d')}")
        else:
            path_post_cutoff = True
            prospective_reasons.append(f"path_date_post_cutoff:{path_dt.strftime('%Y-%m-%d')}")

    # 2. Lightweight zip metadata inspection (no array loading)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                return InboxScopingDecision(
                    archive_path=str(zip_path),
                    archive_rel_path=rel_posix,
                    archive_sha256=arch_sha,
                    decision=DECISION_CORRUPT_ARCHIVE,
                    reason_codes=(f"corrupt_zip_member:{bad_member}",),
                    cutoff_utc=cutoff_utc,
                    hf_revision=hf_revision,
                )
            names = set(zf.namelist())
            if "shift_meta.json" in names:
                try:
                    sm = json.loads(zf.read("shift_meta.json").decode("utf-8"))
                    if isinstance(sm, Mapping):
                        if bool(sm.get("is_staging", False)):
                            is_staging_archive = True
                        ssm = str(sm.get("staging_source_mode") or "").strip()
                        if ssm:
                            staging_source_mode = ssm
                            is_staging_archive = True
                        all_timestamps.extend(_collect_timestamps_from_mapping(sm))
                except Exception:
                    pass

            manifest_names = sorted(n for n in names if n.endswith("manifest.json"))
            meta_entries: List[Mapping[str, Any]] = []
            for mn in manifest_names:
                try:
                    man = json.loads(zf.read(mn).decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(man, Mapping):
                    continue
                if bool(man.get("is_staging", False)):
                    is_staging_archive = True
                ssm = str(man.get("staging_source_mode") or "").strip()
                if ssm:
                    staging_source_mode = ssm
                    is_staging_archive = True
                all_timestamps.extend(_collect_timestamps_from_mapping(man))
                eps = man.get("episodes")
                if isinstance(eps, list):
                    for ep in eps:
                        if isinstance(ep, Mapping):
                            meta_entries.append(ep)

            # Also inspect standalone *_meta.json files when manifest entries are absent or lack timestamps
            standalone_metas = sorted(
                n for n in names if n.endswith("_meta.json") and not n.endswith("shift_meta.json")
            )
            standalone_docs: List[Mapping[str, Any]] = []
            if standalone_metas and ((not meta_entries) or (not all_timestamps)):
                for sm_name in standalone_metas:
                    try:
                        ep_m = json.loads(zf.read(sm_name).decode("utf-8"))
                        if isinstance(ep_m, Mapping):
                            standalone_docs.append(ep_m)
                            all_timestamps.extend(_collect_timestamps_from_mapping(ep_m))
                            if bool(ep_m.get("is_staging", False)):
                                is_staging_archive = True
                            ssm = str(ep_m.get("staging_source_mode") or "").strip()
                            if ssm:
                                staging_source_mode = ssm
                                is_staging_archive = True
                    except Exception:
                        continue
            if not meta_entries and standalone_docs:
                meta_entries = standalone_docs

            ep_count = max(len(meta_entries), len(standalone_metas))
            for ep in meta_entries:
                if bool(ep.get("is_staging", False)):
                    is_staging_archive = True
                ssm = str(ep.get("staging_source_mode") or "").strip()
                if ssm:
                    staging_source_mode = ssm
                    is_staging_archive = True
                all_timestamps.extend(_collect_timestamps_from_mapping(ep))
                if historical_index is not None:
                    raw_sha = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or "").strip().lower()
                    act_sha = str(ep.get("active_contact_tactile_sha256") or "").strip().lower()
                    phys_id = str(
                        ep.get("physical_specimen_id")
                        or ep.get("specimen_id")
                        or ep.get("sample_id")
                        or ""
                    ).strip()
                    hit = historical_index.lookup(
                        raw_tactile_sha256=raw_sha,
                        active_contact_tactile_sha256=act_sha,
                        physical_specimen_id=phys_id,
                    )
                    if hit is not None:
                        hist_ep_hits += 1
    except zipfile.BadZipFile:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_CORRUPT_ARCHIVE,
            reason_codes=("bad_zip_file",),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
        )
    except Exception as exc:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_CORRUPT_ARCHIVE,
            reason_codes=(f"zip_inspect_error:{type(exc).__name__}",),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
        )

    earliest_iso: Optional[str] = None
    latest_iso: Optional[str] = None
    has_post_cutoff_ts = False
    all_ts_before_cutoff = False
    if all_timestamps:
        earliest = min(all_timestamps)
        latest = max(all_timestamps)
        earliest_iso = earliest.isoformat(timespec="seconds")
        latest_iso = latest.isoformat(timespec="seconds")
        if latest < cutoff_dt:
            all_ts_before_cutoff = True
            historical_reasons.append("recorded_before_cutoff")
        elif earliest >= cutoff_dt:
            has_post_cutoff_ts = True
            prospective_reasons.append("recorded_at_or_after_cutoff")
        else:
            has_post_cutoff_ts = True
            prospective_reasons.append("contains_post_cutoff_recordings")

    entirely_historical_split = bool(len(meta_entries) > 0 and hist_ep_hits == len(meta_entries))
    if entirely_historical_split:
        historical_reasons.append(f"belongs_to_historical_split:{hist_ep_hits}/{len(meta_entries)}")

    # Production (is_staging=False) MUST hard-refuse any staging-marked archive
    if (not is_staging) and (is_staging_archive or bool(staging_source_mode)):
        raise StagingIsolationError(
            f"Staging-marked archive refused in production inbox scoping: {rel_posix} "
            f"(is_staging={is_staging_archive}, staging_source_mode={staging_source_mode!r})"
        )

    # Staging archives (including hf_historical_train_repack) are prospective candidates ONLY in staging
    if is_staging and (is_staging_archive or bool(staging_source_mode) or not historical_reasons):
        stg_reasons = list(prospective_reasons)
        if staging_source_mode == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK:
            stg_reasons.append("staging_hf_historical_train_repack_candidate")
        elif not stg_reasons:
            stg_reasons.append("staging_prospective_candidate")
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_PROSPECTIVE_CANDIDATE,
            reason_codes=tuple(dict.fromkeys(stg_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=ep_count,
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    # Deterministic final classification (NEVER treats inbox or per-archive hf_revision=f5e872b4
    # as a historical signal or veto over explicit post-cutoff evidence):
    # 1. Legacy baseline archives -> HISTORICAL_NOT_PROSPECTIVE
    # 2. Explicit pre-cutoff filename prefix (<=20261231) or shifts/<pre-cutoff>/ dir -> HISTORICAL_NOT_PROSPECTIVE
    # 3. Explicit post-cutoff path date (>=cutoff) or latest recorded/packed timestamp >= cutoff -> PROSPECTIVE_CANDIDATE
    #    (clp_admit's historical guard still excludes any individual historical hashes/IDs)
    # 4. All timestamps before cutoff OR every episode matches the historical split -> HISTORICAL_NOT_PROSPECTIVE
    # 5. No date evidence at all -> fail toward PROSPECTIVE_CANDIDATE so admission QC decides
    if is_legacy_baseline or path_before_cutoff:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_HISTORICAL_NOT_PROSPECTIVE,
            reason_codes=tuple(dict.fromkeys(historical_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=ep_count,
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    if path_post_cutoff or has_post_cutoff_ts:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_PROSPECTIVE_CANDIDATE,
            reason_codes=tuple(dict.fromkeys(prospective_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=ep_count,
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    if all_ts_before_cutoff or entirely_historical_split:
        return InboxScopingDecision(
            archive_path=str(zip_path),
            archive_rel_path=rel_posix,
            archive_sha256=arch_sha,
            decision=DECISION_HISTORICAL_NOT_PROSPECTIVE,
            reason_codes=tuple(dict.fromkeys(historical_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=ep_count,
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    return InboxScopingDecision(
        archive_path=str(zip_path),
        archive_rel_path=rel_posix,
        archive_sha256=arch_sha,
        decision=DECISION_PROSPECTIVE_CANDIDATE,
        reason_codes=("default_prospective_candidate",),
        cutoff_utc=cutoff_utc,
        hf_revision=hf_revision,
        episode_count_hint=ep_count,
        earliest_recorded_utc=earliest_iso,
        latest_recorded_utc=latest_iso,
    )


def _classify_unpacked_shift_dir(
    shift_dir: Path,
    *,
    shifts_dir: Path,
    cutoff_dt: datetime,
    cutoff_utc: str,
    hf_revision: str,
    historical_index: Optional[HistoricalSplitIndex],
    is_staging: bool,
) -> InboxScopingDecision:
    rel_posix = shift_dir.relative_to(shifts_dir).as_posix()
    h = hashlib.sha256()
    meta_files = sorted(p for p in shift_dir.rglob("*_meta.json") if p.is_file() and p.name != "shift_meta.json")
    manifest_files = sorted(p for p in shift_dir.rglob("manifest.json") if p.is_file())
    for fp in (*manifest_files, *meta_files):
        h.update(fp.relative_to(shift_dir).as_posix().encode("utf-8"))
        h.update(b"\x00")
        try:
            h.update(fp.read_bytes())
        except OSError:
            pass
    dir_sha = h.hexdigest()

    historical_reasons: List[str] = []
    prospective_reasons: List[str] = []
    all_timestamps: List[datetime] = []
    is_staging_dir = False
    staging_source_mode = ""
    path_before_cutoff = False
    path_post_cutoff = False
    meta_entries: List[Mapping[str, Any]] = []
    hist_ep_hits = 0

    path_dt = _extract_path_date(rel_posix)
    if path_dt is not None:
        if path_dt < cutoff_dt:
            path_before_cutoff = True
            historical_reasons.append(f"path_date_before_cutoff:{path_dt.strftime('%Y-%m-%d')}")
        else:
            path_post_cutoff = True
            prospective_reasons.append(f"path_date_post_cutoff:{path_dt.strftime('%Y-%m-%d')}")

    for jf in (shift_dir / "shift_meta.json", *manifest_files):
        if not jf.exists() or not jf.is_file():
            continue
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, Mapping):
            continue
        if bool(doc.get("is_staging", False)):
            is_staging_dir = True
        ssm = str(doc.get("staging_source_mode") or "").strip()
        if ssm:
            staging_source_mode = ssm
            is_staging_dir = True
        all_timestamps.extend(_collect_timestamps_from_mapping(doc))
        if isinstance(doc.get("episodes"), list):
            for ep in doc["episodes"]:
                if isinstance(ep, Mapping):
                    all_timestamps.extend(_collect_timestamps_from_mapping(ep))
                    meta_entries.append(ep)

    standalone_docs: List[Mapping[str, Any]] = []
    for jf in meta_files:
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, Mapping):
            continue
        if bool(doc.get("is_staging", False)):
            is_staging_dir = True
        ssm = str(doc.get("staging_source_mode") or "").strip()
        if ssm:
            staging_source_mode = ssm
            is_staging_dir = True
        all_timestamps.extend(_collect_timestamps_from_mapping(doc))
        standalone_docs.append(doc)
    if not meta_entries and standalone_docs:
        meta_entries = standalone_docs

    if historical_index is not None:
        for ep in meta_entries:
            raw_sha = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or "").strip().lower()
            act_sha = str(ep.get("active_contact_tactile_sha256") or "").strip().lower()
            phys_id = str(
                ep.get("physical_specimen_id")
                or ep.get("specimen_id")
                or ep.get("sample_id")
                or ""
            ).strip()
            if historical_index.lookup(
                raw_tactile_sha256=raw_sha,
                active_contact_tactile_sha256=act_sha,
                physical_specimen_id=phys_id,
            ) is not None:
                hist_ep_hits += 1

    earliest_iso: Optional[str] = None
    latest_iso: Optional[str] = None
    has_post_cutoff_ts = False
    all_ts_before_cutoff = False
    if all_timestamps:
        earliest = min(all_timestamps)
        latest = max(all_timestamps)
        earliest_iso = earliest.isoformat(timespec="seconds")
        latest_iso = latest.isoformat(timespec="seconds")
        if latest < cutoff_dt:
            all_ts_before_cutoff = True
            historical_reasons.append("recorded_before_cutoff")
        elif earliest >= cutoff_dt:
            has_post_cutoff_ts = True
            prospective_reasons.append("recorded_at_or_after_cutoff")
        else:
            has_post_cutoff_ts = True
            prospective_reasons.append("contains_post_cutoff_recordings")

    entirely_historical_split = bool(len(meta_entries) > 0 and hist_ep_hits == len(meta_entries))
    if entirely_historical_split:
        historical_reasons.append(f"belongs_to_historical_split:{hist_ep_hits}/{len(meta_entries)}")

    if (not is_staging) and (is_staging_dir or bool(staging_source_mode)):
        raise StagingIsolationError(
            f"Staging-marked shift directory refused in production inbox scoping: {rel_posix} "
            f"(is_staging={is_staging_dir}, staging_source_mode={staging_source_mode!r})"
        )

    if is_staging and (is_staging_dir or bool(staging_source_mode) or not historical_reasons):
        stg_reasons = list(prospective_reasons)
        if staging_source_mode == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK:
            stg_reasons.append("staging_hf_historical_train_repack_candidate")
        elif not stg_reasons:
            stg_reasons.append("staging_prospective_candidate")
        return InboxScopingDecision(
            archive_path=str(shift_dir),
            archive_rel_path=rel_posix,
            archive_sha256=dir_sha,
            decision=DECISION_PROSPECTIVE_CANDIDATE,
            reason_codes=tuple(dict.fromkeys(stg_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=len(meta_files),
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    if path_before_cutoff:
        return InboxScopingDecision(
            archive_path=str(shift_dir),
            archive_rel_path=rel_posix,
            archive_sha256=dir_sha,
            decision=DECISION_HISTORICAL_NOT_PROSPECTIVE,
            reason_codes=tuple(dict.fromkeys(historical_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=len(meta_files),
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    if path_post_cutoff or has_post_cutoff_ts:
        return InboxScopingDecision(
            archive_path=str(shift_dir),
            archive_rel_path=rel_posix,
            archive_sha256=dir_sha,
            decision=DECISION_PROSPECTIVE_CANDIDATE,
            reason_codes=tuple(dict.fromkeys(prospective_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=len(meta_files),
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    if all_ts_before_cutoff or entirely_historical_split:
        return InboxScopingDecision(
            archive_path=str(shift_dir),
            archive_rel_path=rel_posix,
            archive_sha256=dir_sha,
            decision=DECISION_HISTORICAL_NOT_PROSPECTIVE,
            reason_codes=tuple(dict.fromkeys(historical_reasons)),
            cutoff_utc=cutoff_utc,
            hf_revision=hf_revision,
            episode_count_hint=len(meta_files),
            earliest_recorded_utc=earliest_iso,
            latest_recorded_utc=latest_iso,
        )

    return InboxScopingDecision(
        archive_path=str(shift_dir),
        archive_rel_path=rel_posix,
        archive_sha256=dir_sha,
        decision=DECISION_PROSPECTIVE_CANDIDATE,
        reason_codes=("default_prospective_candidate",),
        cutoff_utc=cutoff_utc,
        hf_revision=hf_revision,
        episode_count_hint=len(meta_files),
        earliest_recorded_utc=earliest_iso,
        latest_recorded_utc=latest_iso,
    )


def scope_inbox_archives(
    shifts_dir: Path | str,
    *,
    registry_dir: Path | str,
    hf_revision: str,
    historical_splits: Optional[Path | str] = None,
    cutoff_utc: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    is_staging: bool = False,
) -> InboxScopingResult:
    """Scope inbox archives into ``HISTORICAL_NOT_PROSPECTIVE`` vs ``PROSPECTIVE_CANDIDATE``.

    - Historical archives (pre-cutoff `< 2027-01-01T00:00:00Z`, HF revision `f5e872b4`, or
      belonging to the canonical historical split) receive deterministic recorded decision
      ``HISTORICAL_NOT_PROSPECTIVE`` and NEVER count as integrity failures.
    - Post-cutoff shifts (`shifts/2027-01-0[1-3]/...` or recorded `>= cutoff`) receive
      ``PROSPECTIVE_CANDIDATE`` and are forwarded to ``admit_prospective_cohort``.
    - All decisions are durably appended to ``<registry_dir>/inbox_scoping_decisions.jsonl``.
    """
    cutoff_dt = _parse_cutoff_utc(cutoff_utc)
    base = Path(shifts_dir)
    reg_dir = Path(registry_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    log_path = reg_dir / SCOPING_LOG_FILENAME

    historical_index: Optional[HistoricalSplitIndex] = None
    if not is_staging:
        historical_index = load_historical_split_index(
            historical_splits,
            require_canonical=True,
        )
    else:
        eff_stg_hist = historical_splits
        if eff_stg_hist is None and DEFAULT_HISTORICAL_SPLITS_PATH.exists():
            eff_stg_hist = DEFAULT_HISTORICAL_SPLITS_PATH
        if eff_stg_hist is not None and Path(eff_stg_hist).exists():
            req_canon = _sha256_file(Path(eff_stg_hist)).lower() == HISTORICAL_SPLIT_SHA256
            historical_index = load_historical_split_index(eff_stg_hist, require_canonical=req_canon)

    decisions: List[InboxScopingDecision] = []
    if base.exists():
        # 1. Discover .zip archives
        for zp in sorted(base.rglob("*.zip")):
            if not zp.is_file() or ".tmp." in zp.name:
                continue
            if any(part.startswith(".") for part in zp.relative_to(base).parts):
                continue
            decisions.append(
                _classify_zip_archive(
                    zp,
                    shifts_dir=base,
                    cutoff_dt=cutoff_dt,
                    cutoff_utc=cutoff_utc,
                    hf_revision=hf_revision,
                    historical_index=historical_index,
                    is_staging=is_staging,
                )
            )

        # 2. Discover unpacked shift directories containing *_meta.json + .npz
        unpacked_dirs: Set[Path] = set()
        for mp in sorted(base.rglob("*_meta.json")):
            if not mp.is_file() or mp.name == "shift_meta.json":
                continue
            if any(part.startswith(".") for part in mp.relative_to(base).parts):
                continue
            npz_p = mp.with_name(mp.name[: -len("_meta.json")] + ".npz")
            if not npz_p.is_file():
                continue
            # Group by shift root (parent of episodes/ or immediate parent)
            s_dir = mp.parent.parent if mp.parent.name == "episodes" and mp.parent.parent != base else mp.parent
            unpacked_dirs.add(s_dir)

        for s_dir in sorted(unpacked_dirs):
            decisions.append(
                _classify_unpacked_shift_dir(
                    s_dir,
                    shifts_dir=base,
                    cutoff_dt=cutoff_dt,
                    cutoff_utc=cutoff_utc,
                    hf_revision=hf_revision,
                    historical_index=historical_index,
                    is_staging=is_staging,
                )
            )

    # Append any newly observed decisions durably (idempotent across ticks)
    existing_keys = _load_existing_scoping_keys(log_path)
    now_iso = utc_now_iso()
    for dec in decisions:
        key = (dec.archive_rel_path, dec.archive_sha256, dec.decision)
        if key not in existing_keys:
            _append_jsonl_durable(log_path, dec.to_dict(timestamp_utc=now_iso))
            existing_keys.add(key)

    hist_count = sum(1 for d in decisions if d.decision == DECISION_HISTORICAL_NOT_PROSPECTIVE)
    prosp_paths = tuple(Path(d.archive_path) for d in decisions if d.decision == DECISION_PROSPECTIVE_CANDIDATE)
    corrupt = tuple(d.archive_rel_path for d in decisions if d.decision == DECISION_CORRUPT_ARCHIVE)

    return InboxScopingResult(
        cutoff_utc=cutoff_utc,
        decisions=tuple(decisions),
        prospective_paths=prosp_paths,
        historical_not_prospective=hist_count,
        prospective_candidates=len(prosp_paths),
        corrupt_archives=corrupt,
        integrity_failures=len(corrupt),
        scoping_log_path=log_path,
    )


# ---------------------------------------------------------------------------
# 2. Prospective Manifest -> Trigger Records (TRAIN & DEV_VAL Only)
# ---------------------------------------------------------------------------


def manifest_to_trigger_records(
    manifest: Mapping[str, Any],
) -> Tuple[List[EligibleSpecimenRecord], int]:
    """Convert admitted bread episodes from a frozen prospective manifest into trigger records.

    - Strictly maps ``TRAIN`` -> ``"train"`` and ``DEVELOPMENT_VALIDATION`` -> ``"dev_val"``.
    - Strictly EXCLUDES ``LOCKED_FINAL_EVALUATION`` and ``QUARANTINE`` (never exposed to trigger).
    - Separates negative controls (``recording_domain == "negative_object"``) so trigger
      bread specimen & class counts reflect genuine bread specimens.
    """
    admitted = manifest.get("admitted_episodes") or []
    records: List[EligibleSpecimenRecord] = []
    negative_specimens: Set[str] = set()

    for ep in admitted:
        if not isinstance(ep, Mapping):
            continue
        part = str(ep.get("partition") or "").strip().upper()
        if part == ProspectivePartition.LOCKED_FINAL_EVALUATION.value or part == ProspectivePartition.QUARANTINE.value:
            continue
        if part == ProspectivePartition.TRAIN.value:
            split = "train"
        elif part == ProspectivePartition.DEVELOPMENT_VALIDATION.value:
            split = "dev_val"
        else:
            continue

        domain_kind = str(ep.get("recording_domain") or "bread").strip().lower()
        sid = str(ep.get("physical_specimen_id") or "").strip()
        if not sid:
            continue
        if domain_kind == "negative_object":
            negative_specimens.add(sid)
            continue

        cls = str(ep.get("canonical_label") or ep.get("label") or "").strip().lower()
        bakery = str(ep.get("bakery_id") or "").strip().lower()
        raw_sha = str(ep.get("raw_tactile_sha256") or "").strip().lower()
        prov = normalize_source_provenance(ep.get("source_provenance")) or SourceProvenance.ORIGINAL_PHYSICAL.value
        records.append(
            EligibleSpecimenRecord(
                specimen_id=sid,
                class_label=cls,
                domain=bakery,
                content_hashes=(raw_sha,) if raw_sha else (),
                split=split,
                provenance=prov,
            )
        )

    return records, len(negative_specimens)


# ---------------------------------------------------------------------------
# 2b. Content-Stable Manifest Snapshot, Frozen Job Binding & Public Git Guards
# ---------------------------------------------------------------------------


def validate_dispatch_branch_name(branch: str) -> str:
    """Validate that the git dispatch transport never targets ``master`` or ``main``."""
    cleaned = str(branch or "").strip()
    if not cleaned:
        raise ValueError("Dispatch git branch cannot be empty")
    low = cleaned.lower().removeprefix("refs/heads/").removeprefix("origin/")
    if low in ("master", "main", "head"):
        raise ValueError(f"Refusing forbidden git dispatch branch {branch!r}; use {DISPATCH_BRANCH_DEFAULT!r}")
    if not re.match(r"^[A-Za-z0-9._/-]+$", cleaned) or ".." in cleaned or cleaned.startswith(("/", "-")):
        raise ValueError(f"Invalid git dispatch branch name: {branch!r}")
    return cleaned


def is_forbidden_archive_rel_path(rel_path: str) -> bool:
    """Return True if a relative archive path could touch holdout, quarantine, or traverse outside root."""
    raw = str(rel_path or "").strip()
    if not raw or raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", raw):
        return True
    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return True
    low = norm.lower()
    for tok in _DISPATCH_FORBIDDEN_PATH_TOKENS:
        if tok in low:
            return True
    return False


def _scan_payload_for_forbidden_content(obj: Any, *, context: str) -> None:
    """Recursively fail-closed if control-plane JSON contains episode payloads, locked IDs, or secrets."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_low = str(k).strip().lower()
            if k_low in _DISPATCH_FORBIDDEN_CONTENT_KEYS:
                raise ValueError(f"Forbidden key {k!r} in public dispatch payload ({context})")
            if "locked_final_evaluation" in k_low or "untouched_final_holdout" in k_low:
                raise ValueError(f"Forbidden locked-eval key {k!r} in public dispatch payload ({context})")
            _scan_payload_for_forbidden_content(v, context=f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _scan_payload_for_forbidden_content(item, context=f"{context}[{idx}]")
    elif isinstance(obj, str):
        for pat in _DISPATCH_SECRET_PATTERNS:
            if pat.search(obj):
                raise ValueError(f"Refused secret/token pattern in public dispatch payload ({context})")


def sanitize_public_dispatch_job(
    job_doc: Mapping[str, Any],
    *,
    instance: str,
) -> Dict[str, Any]:
    """Produce strict control-metadata-only ``job.json`` safe for the public ``clp-dispatch`` branch.

    Carries ONLY: run_id, instance, frozen 40-char HF revision, HF dataset repo id, relative HF
    paths of prospective TRAIN & DEVELOPMENT_VALIDATION archives, per-archive sha256s,
    train_specimen_ids, dev_val_specimen_ids, dataset/train_dev_val fingerprints, manifest_sha256,
    and logical checkpoint_id. NEVER carries manifest contents, episode payloads, locked-eval IDs,
    or local host paths.
    """
    inst = str(instance or "").strip().lower()
    if inst not in ("production", "staging"):
        raise ValueError(f"Invalid dispatch instance {instance!r}; expected 'production' or 'staging'")

    run_id = str(job_doc.get("run_id") or "").strip()
    if not run_id or not re.match(r"^[A-Za-z0-9._-]+$", run_id):
        raise ValueError(f"Invalid run_id for public dispatch: {run_id!r}")

    hf_rev = validate_hf_revision(str(job_doc.get("hf_revision") or ""))
    hf_dataset = str(job_doc.get("hf_dataset") or "YiChuLau/paxini-paper-bag-tactile-91hz").strip()
    train_sids = sorted({str(s).strip() for s in (job_doc.get("train_specimen_ids") or ()) if str(s).strip()})
    dev_val_sids = sorted({str(s).strip() for s in (job_doc.get("dev_val_specimen_ids") or ()) if str(s).strip()})
    overlap = set(train_sids) & set(dev_val_sids)
    if overlap:
        raise ValueError(f"Refusing job {run_id}: train/dev_val specimen overlap {sorted(overlap)[:5]}")

    staging_source_mode = str(job_doc.get("staging_source_mode") or "").strip()
    if staging_source_mode and inst != "staging":
        raise ValueError(
            f"Refusing job {run_id}: staging_source_mode={staging_source_mode!r} is strictly forbidden in production"
        )

    # Never allow staging or production dispatch jobs to reference historical independent_val,
    # untouched_final_holdout, embargo_buffer, or quarantined_* splits
    forb_hist_sids, forb_hist_raw_shas, _ = load_forbidden_historical_non_train_sets()
    if forb_hist_sids:
        leaked_sids = sorted(
            s for s in (*train_sids, *dev_val_sids) if s.strip().lower() in forb_hist_sids
        )
        if leaked_sids:
            raise ValueError(
                f"Refusing job {run_id}: references forbidden historical non-train "
                f"(independent_val/untouched_final_holdout/embargo/quarantine) specimen(s) {leaked_sids[:5]}"
            )

    clean_whitelisted_shas: List[str] = []
    if job_doc.get("whitelisted_raw_tactile_sha256s"):
        for raw_s in sorted(
            {str(x).strip().lower() for x in (job_doc.get("whitelisted_raw_tactile_sha256s") or ()) if str(x).strip()}
        ):
            if not _SHA256_HEX_RE.match(raw_s):
                raise ValueError(f"Invalid whitelisted_raw_tactile_sha256 {raw_s!r} in job {run_id}")
            if raw_s in forb_hist_raw_shas:
                raise ValueError(
                    f"Refusing job {run_id}: whitelisted_raw_tactile_sha256 {raw_s[:16]} belongs to forbidden "
                    "historical non-train split"
                )
            clean_whitelisted_shas.append(raw_s)
        if staging_source_mode == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK:
            _, canon_train_shas, _ = load_canonical_historical_train_sets()
            if canon_train_shas:
                non_train_shas = [s for s in clean_whitelisted_shas if s not in canon_train_shas]
                if non_train_shas:
                    raise ValueError(
                        f"Refusing job {run_id}: hf_historical_train_repack contains non-canonical-TRAIN "
                        f"raw_tactile_sha256(s): {non_train_shas[:3]}"
                    )

    raw_archives = list(job_doc.get("prospective_archives") or ())
    raw_shas = dict(job_doc.get("archive_sha256s") or {})
    raw_hf_paths = dict(job_doc.get("archive_hf_paths") or {})
    clean_archives: List[str] = []
    clean_shas: Dict[str, str] = {}
    clean_hf_paths: Dict[str, str] = {}
    clean_hf_archives: List[Dict[str, str]] = []
    for rel_p in sorted({str(p).strip().replace("\\", "/") for p in raw_archives if str(p).strip()}):
        if is_forbidden_archive_rel_path(rel_p):
            raise ValueError(f"Refusing forbidden archive path {rel_p!r} in public dispatch job {run_id}")
        clean_archives.append(rel_p)
        sha = str(raw_shas.get(rel_p) or "").strip().lower()
        if sha:
            if not _SHA256_HEX_RE.match(sha):
                raise ValueError(f"Invalid sha256 {sha!r} for archive {rel_p!r} in job {run_id}")
            clean_shas[rel_p] = sha
        hfp = str(raw_hf_paths.get(rel_p) or "").strip().replace("\\", "/").lstrip("/")
        if hfp:
            if is_forbidden_archive_rel_path(hfp):
                raise ValueError(f"Refusing forbidden hf_path {hfp!r} in public dispatch job {run_id}")
            clean_hf_paths[rel_p] = hfp
            entry = {"inbox_path": rel_p, "hf_path": hfp}
            if sha:
                entry["sha256"] = sha
            clean_hf_archives.append(entry)

    # Also allow explicit single top-level hf_path if passed
    top_hf_path: Optional[str] = None
    if len(clean_hf_archives) == 1:
        top_hf_path = clean_hf_archives[0]["hf_path"]
    elif job_doc.get("hf_path"):
        cand_hfp = str(job_doc.get("hf_path") or "").strip().replace("\\", "/").lstrip("/")
        if cand_hfp:
            if is_forbidden_archive_rel_path(cand_hfp):
                raise ValueError(f"Refusing forbidden hf_path {cand_hfp!r} in public dispatch job {run_id}")
            top_hf_path = cand_hfp

    ckpt_id = str(job_doc.get("checkpoint_id") or f"{run_id}/checkpoint.pt").strip()
    if ckpt_id.startswith("/") or ".." in ckpt_id:
        ckpt_id = f"{run_id}/checkpoint.pt"

    state_str = str(job_doc.get("state") or JobState.PENDING.value).strip().upper()
    is_terminal = state_str in TERMINAL_STATES

    sanitized: Dict[str, Any] = {
        "schema": DISPATCH_JOB_SCHEMA,
        "run_id": run_id,
        "instance": inst,
        "state": state_str,
        "terminal": is_terminal,
        "consumed": bool(job_doc.get("consumed", is_terminal)),
        "staging": bool(job_doc.get("staging", inst == "staging")),
        "hf_dataset": hf_dataset,
        "hf_revision": hf_rev,
        "dataset_fingerprint": str(job_doc.get("dataset_fingerprint") or "").strip().lower(),
        "train_dev_val_fingerprint": str(job_doc.get("train_dev_val_fingerprint") or "").strip().lower(),
        "new_eligible_specimens": int(job_doc.get("new_eligible_specimens", len(train_sids))),
        "manifest_sha256": str(job_doc.get("manifest_sha256") or "").strip().lower(),
        "prospective_archives": clean_archives,
        "archive_sha256s": clean_shas,
        "archive_hf_paths": clean_hf_paths,
        "hf_archives": clean_hf_archives,
        "train_specimen_ids": train_sids,
        "dev_val_specimen_ids": dev_val_sids,
        "excluded_splits": sorted(EXCLUDED_EVAL_SPLITS),
        "checkpoint_id": ckpt_id,
        "retry_count": int(job_doc.get("retry_count", 0)),
        "max_retries": int(job_doc.get("max_retries", 3)),
        "candidate_only": True,
        "allow_auto_promote": False,
        "created_at_utc": str(job_doc.get("created_at_utc") or utc_now_iso()),
        "updated_at_utc": str(job_doc.get("updated_at_utc") or utc_now_iso()),
    }
    if staging_source_mode:
        sanitized["staging_source_mode"] = staging_source_mode
    if clean_whitelisted_shas:
        sanitized["whitelisted_raw_tactile_sha256s"] = clean_whitelisted_shas
    if top_hf_path:
        sanitized["hf_path"] = top_hf_path
    if job_doc.get("hf_resolution_error"):
        sanitized["hf_resolution_error"] = str(job_doc.get("hf_resolution_error"))[:500]
    if job_doc.get("last_error"):
        sanitized["last_error"] = str(job_doc.get("last_error"))[:500]
    _scan_payload_for_forbidden_content(sanitized, context=f"job:{run_id}")
    return sanitized


def sanitize_public_dispatch_result(
    result_doc: Mapping[str, Any],
    *,
    instance: str,
) -> Dict[str, Any]:
    """Produce strict control/metrics-only ``result.json`` safe for the public ``clp-dispatch`` branch.

    NEVER includes model weights, episode payloads, or locked-eval IDs.
    """
    inst = str(instance or "").strip().lower()
    if inst not in ("production", "staging"):
        raise ValueError(f"Invalid dispatch instance {instance!r}; expected 'production' or 'staging'")
    run_id = str(result_doc.get("run_id") or "").strip()
    if not run_id or not re.match(r"^[A-Za-z0-9._-]+$", run_id):
        raise ValueError(f"Invalid run_id for public dispatch result: {run_id!r}")

    allowed_top_keys = {
        "schema",
        "run_id",
        "instance",
        "status",
        "compute_target",
        "hf_revision",
        "dataset_fingerprint",
        "train_dev_val_fingerprint",
        "manifest_sha256",
        "candidate_name",
        "candidate_sha256",
        "checkpoint_id",
        "escalation_required",
        "reason",
        "error",
        "metrics",
        "eval_summary",
        "staging_source_mode",
        "staging_not_generalization_claim",
        "champion_promoted",
        "consumed",
        "consumed_at_utc",
        "local_failure_count",
        "terminal_local",
        "completed_at_utc",
        "updated_at_utc",
    }
    cleaned: Dict[str, Any] = {
        k: result_doc[k]
        for k in allowed_top_keys
        if k in result_doc and result_doc[k] is not None
    }
    cleaned["schema"] = DISPATCH_RESULT_SCHEMA
    cleaned["run_id"] = run_id
    cleaned["instance"] = inst
    cleaned["champion_promoted"] = False

    # Strip any local host paths from nested eval_summary or metrics
    if isinstance(cleaned.get("eval_summary"), Mapping):
        ev = dict(cleaned["eval_summary"])
        ev["champion_promoted"] = False
        for host_key in ("eval_report_path", "worker_tasks_path", "registry_path"):
            ev.pop(host_key, None)
        cleaned["eval_summary"] = ev

    if isinstance(cleaned.get("metrics"), Mapping):
        met = dict(cleaned["metrics"])
        met["champion_promoted"] = False
        for host_key in ("candidate_path", "candidate_meta_path", "checkpoint_path"):
            met.pop(host_key, None)
        if isinstance(met.get("artifact"), Mapping):
            art = {
                k: v
                for k, v in met["artifact"].items()
                if k not in ("npz_path", "meta_path", "path")
            }
            met["artifact"] = art
        cleaned["metrics"] = met

    _scan_payload_for_forbidden_content(cleaned, context=f"result:{run_id}")
    return cleaned


def validate_git_dispatch_tree(repo_dir: Path | str) -> List[str]:
    """Fail-closed validator ensuring the public ``clp-dispatch`` git tree contains ONLY
    small allowlisted control JSON files — NEVER .zip, .npz, .pt, manifests, or locked-eval data.

    Returns the sorted list of validated relative POSIX paths; raises ``ValueError`` on any violation.
    """
    root = Path(repo_dir).resolve()
    validated: List[str] = []
    if not root.exists():
        return validated

    for p in sorted(root.rglob("*")):
        if ".git" in p.relative_to(root).parts:
            continue
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        low = rel.lower()
        suffix = p.suffix.lower()
        if suffix in _DISPATCH_FORBIDDEN_EXTENSIONS:
            raise ValueError(f"Forbidden artifact extension {suffix!r} in public git dispatch tree: {rel}")
        if "manifest" in p.name.lower() or p.name.lower().endswith("_meta.json") or p.name.lower() == "shift_meta.json":
            raise ValueError(f"Forbidden manifest/meta file in public git dispatch tree: {rel}")
        for tok in _DISPATCH_FORBIDDEN_PATH_TOKENS:
            if tok in low:
                raise ValueError(f"Forbidden holdout/quarantine path token {tok!r} in public git dispatch tree: {rel}")
        if not _DISPATCH_ALLOWED_GIT_PATH_RE.match(rel):
            raise ValueError(
                f"Non-allowlisted file in public git dispatch tree: {rel!r} "
                "(only <instance>/outbox/<run_id>/job.json, <instance>/inbox/<run_id>/result.json, "
                "and <instance>/heartbeats/studio_worker.json are permitted)"
            )
        size = p.stat().st_size
        if size > _DISPATCH_MAX_JSON_BYTES:
            raise ValueError(f"Dispatch JSON file exceeds max size ({size} > {_DISPATCH_MAX_JSON_BYTES}): {rel}")
        try:
            raw_text = p.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except Exception as exc:
            raise ValueError(f"Invalid JSON in public git dispatch tree ({rel}): {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Public dispatch JSON must be an object ({rel})")
        _scan_payload_for_forbidden_content(parsed, context=rel)
        for pat in _DISPATCH_SECRET_PATTERNS:
            if pat.search(raw_text):
                raise ValueError(f"Secret token pattern detected in public dispatch file: {rel}")
        validated.append(rel)

    return validated


def compute_train_dev_val_fingerprint(
    episodes: Sequence[Mapping[str, Any]],
    *,
    train_specimen_ids: Optional[Iterable[str]] = None,
    dev_val_specimen_ids: Optional[Iterable[str]] = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint strictly over eligible TRAIN and
    DEVELOPMENT_VALIDATION bread episodes (NEVER hashing LOCKED_FINAL_EVALUATION or QUARANTINE).

    Can be recomputed identically on both Lightsail (from the frozen manifest) and Mac Studio
    (from verified HF archives filtered to ``train_specimen_ids`` + ``dev_val_specimen_ids``).
    """
    tr_allow = {str(s).strip().lower() for s in train_specimen_ids if str(s).strip()} if train_specimen_ids is not None else None
    dv_allow = {str(s).strip().lower() for s in dev_val_specimen_ids if str(s).strip()} if dev_val_specimen_ids is not None else None

    rows: List[Tuple[str, str, str, str]] = []
    for ep in episodes:
        if not isinstance(ep, Mapping):
            continue
        domain_kind = str(ep.get("recording_domain") or "bread").strip().lower()
        if domain_kind == "negative_object" or bool(ep.get("is_negative_control", False)):
            continue
        part = str(ep.get("partition") or ep.get("split_role") or "").strip().upper()
        if part in (
            ProspectivePartition.LOCKED_FINAL_EVALUATION.value,
            ProspectivePartition.QUARANTINE.value,
            "UNTOUCHED_FINAL_HOLDOUT",
            "HOLDOUT",
        ):
            continue
        sid = str(ep.get("physical_specimen_id") or ep.get("specimen_id") or "").strip().lower()
        if not sid:
            continue
        if part == ProspectivePartition.TRAIN.value or part in ("TRAIN", "TRAINING"):
            if tr_allow is not None and sid not in tr_allow:
                continue
            norm_part = ProspectivePartition.TRAIN.value
        elif part == ProspectivePartition.DEVELOPMENT_VALIDATION.value or part in ("DEV_VAL", "VAL", "VALIDATION"):
            if dv_allow is not None and sid not in dv_allow:
                continue
            norm_part = ProspectivePartition.DEVELOPMENT_VALIDATION.value
        else:
            continue

        lbl = str(ep.get("canonical_label") or ep.get("label") or ep.get("ground_truth_label") or "").strip().lower()
        raw_sha = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or "").strip().lower()
        rows.append((sid, norm_part, lbl, raw_sha))

    rows = sorted(set(rows))
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(b"paxini_clp_tdv_fp_v1\n" + payload).hexdigest()


def write_content_stable_manifest_snapshot(
    manifest_doc: Mapping[str, Any],
    *,
    manifests_dir: Path,
    hf_revision: str,
) -> Tuple[Path, str, str]:
    """Write a deterministic, content-stable manifest snapshot whose SHA-256 never drifts across ticks.

    Omits volatile per-tick fields (``created_at_utc``, ``*_this_run`` counters) and serializes
    with ``sort_keys=True``. Returns ``(snapshot_path, snapshot_sha256, train_dev_val_fingerprint)``.
    """
    manifests_dir.mkdir(parents=True, exist_ok=True)
    admitted = list(manifest_doc.get("admitted_episodes") or [])
    tdv_fp = compute_train_dev_val_fingerprint(admitted)
    dataset_fp = str(manifest_doc.get("dataset_fingerprint") or tdv_fp).strip().lower()
    fp12 = dataset_fp[:12]
    rev_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", str(hf_revision or "rev")[:12])
    snap_path = manifests_dir / f"prospective_manifest_snapshot_{rev_tag}_{fp12}.json"

    stable: Dict[str, Any] = {}
    volatile_top = {
        "created_at_utc",
        "discovered_episodes_this_run",
        "new_admitted_episodes",
        "duplicate_skipped_episodes",
        "quarantined_episodes_this_run",
        "new_eligible_specimens",
        "new_eligible_bread_specimens",
        "new_eligible_negative_specimens",
    }
    for k, v in manifest_doc.items():
        if k in volatile_top:
            continue
        if k == "historical_guard" and isinstance(v, Mapping):
            hg = dict(v)
            hg.pop("historical_excluded_this_run", None)
            stable[k] = hg
        elif k == "quarantine_reason_breakdown" and isinstance(v, Mapping):
            stable[k] = {"cumulative": dict(v.get("cumulative") or {})}
        elif k == "partitions" and isinstance(v, Mapping):
            stable_parts: Dict[str, Any] = {}
            for pk, pv in v.items():
                if isinstance(pv, Mapping):
                    stable_parts[str(pk)] = {
                        sk: sv for sk, sv in pv.items() if not str(sk).startswith("new_")
                    }
                else:
                    stable_parts[str(pk)] = pv
            stable[k] = stable_parts
        elif k == "admitted_episodes" and isinstance(v, list):
            stable[k] = sorted(
                (dict(ep) for ep in v if isinstance(ep, Mapping)),
                key=lambda x: (str(x.get("episode_id") or ""), str(x.get("raw_tactile_sha256") or "")),
            )
        else:
            stable[k] = v

    stable["dataset_fingerprint"] = dataset_fp
    stable["train_dev_val_fingerprint"] = tdv_fp
    stable["content_stable_snapshot"] = True

    serialized = json.dumps(stable, indent=2, sort_keys=True) + "\n"
    expected_bytes = serialized.encode("utf-8")
    expected_sha = hashlib.sha256(expected_bytes).hexdigest()

    if snap_path.exists():
        try:
            if _sha256_file(snap_path) == expected_sha:
                return snap_path, expected_sha, tdv_fp
        except OSError:
            pass

    atomic_write_json(snap_path, stable)
    return snap_path, _sha256_file(snap_path), tdv_fp


def resolve_job_archives_and_sha256s(
    manifest_doc: Optional[Mapping[str, Any]],
    *,
    shifts_dir: Path,
    train_specimen_ids: Sequence[str],
    dev_val_specimen_ids: Sequence[str],
    fallback_archives: Sequence[Path] = (),
) -> Tuple[List[str], Dict[str, str]]:
    """Resolve relative archive paths + SHA-256 digests strictly for TRAIN and DEV_VAL specimens.

    Excludes any archive belonging solely to LOCKED_FINAL_EVALUATION / QUARANTINE or matching
    forbidden holdout path tokens.
    """
    shifts_resolved = Path(shifts_dir).resolve()
    allowed_sids = {str(s).strip() for s in (*train_specimen_ids, *dev_val_specimen_ids) if str(s).strip()}

    candidate_files: Dict[str, Path] = {}
    if manifest_doc is not None:
        for ep in manifest_doc.get("admitted_episodes") or ():
            if not isinstance(ep, Mapping):
                continue
            part = str(ep.get("partition") or "").strip().upper()
            if part not in (
                ProspectivePartition.TRAIN.value,
                ProspectivePartition.DEVELOPMENT_VALIDATION.value,
            ):
                continue
            sid = str(ep.get("physical_specimen_id") or "").strip()
            if allowed_sids and sid and sid not in allowed_sids:
                continue
            src_arch = str(ep.get("source_archive") or "").strip()
            if not src_arch:
                continue
            p = Path(src_arch)
            if not p.is_absolute():
                p = (shifts_resolved / src_arch)
            try:
                p_res = p.resolve()
            except OSError:
                continue
            if not p_res.exists() or not p_res.is_file():
                # Fallback: locate by basename under shifts_dir
                matches = [m for m in shifts_resolved.rglob(p.name) if m.is_file()]
                if len(matches) == 1:
                    p_res = matches[0].resolve()
                else:
                    continue
            try:
                rel = p_res.relative_to(shifts_resolved).as_posix()
            except ValueError:
                continue
            if not is_forbidden_archive_rel_path(rel):
                candidate_files[rel] = p_res

    if not candidate_files:
        for fb in fallback_archives:
            p = Path(fb)
            if not p.exists() or not p.is_file():
                continue
            try:
                rel = p.resolve().relative_to(shifts_resolved).as_posix()
            except ValueError:
                continue
            if not is_forbidden_archive_rel_path(rel):
                candidate_files[rel] = p.resolve()

    rel_list = sorted(candidate_files.keys())
    sha_map = {rel: _sha256_file(candidate_files[rel]).lower() for rel in rel_list}
    return rel_list, sha_map


# ---------------------------------------------------------------------------
# 3. Dispatch Bridge: Outbox Job Bundle, Heartbeat & Result Inbox Ingestion
# ---------------------------------------------------------------------------


def write_dispatch_job_bundle(
    outbox_dir: Path | str,
    *,
    job: CLPJob,
    manifest_path: Optional[Path],
    manifest_sha256: str,
    shifts_dir: Path,
    prospective_archives: Sequence[Path],
    hf_dataset: str,
    results_inbox_dir: Path,
    archive_sha256s: Optional[Mapping[str, str]] = None,
    archive_hf_paths: Optional[Mapping[str, str]] = None,
) -> Path:
    """Atomically write an idempotent dispatch bundle ``<outbox_dir>/<run_id>/job.json``.

    Strictly respects frozen job-to-manifest bindings stored on ``job`` at enqueue time so an
    existing job is NEVER rebound to a later manifest or archive set.
    """
    out_dir = Path(outbox_dir) / job.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    job_json_path = out_dir / "job.json"

    shifts_resolved = Path(shifts_dir).resolve()

    # Freeze binding: always prefer manifest_path / manifest_sha256 / archives stored on the job itself
    eff_manifest_path = Path(job.manifest_path) if job.manifest_path else manifest_path
    eff_manifest_sha = str(job.manifest_sha256 or manifest_sha256 or "").strip().lower()

    rel_archives: List[str] = []
    sha_map: Dict[str, str] = {}
    if job.prospective_archives:
        rel_archives = sorted({str(a).strip().replace("\\", "/") for a in job.prospective_archives if str(a).strip()})
        sha_map = {str(k).replace("\\", "/"): str(v).strip().lower() for k, v in (job.archive_sha256s or {}).items()}
        for rel in rel_archives:
            if rel not in sha_map:
                cand = shifts_resolved / rel
                if cand.exists() and cand.is_file():
                    sha_map[rel] = _sha256_file(cand).lower()
    else:
        for p in prospective_archives:
            p_res = Path(p).resolve()
            try:
                rel = p_res.relative_to(shifts_resolved).as_posix()
            except ValueError:
                rel = str(p_res)
            if is_forbidden_archive_rel_path(rel):
                continue
            rel_archives.append(rel)
            if archive_sha256s and rel in archive_sha256s:
                sha_map[rel] = str(archive_sha256s[rel]).strip().lower()
            elif p_res.exists() and p_res.is_file():
                sha_map[rel] = _sha256_file(p_res).lower()
        rel_archives = sorted(set(rel_archives))

    hf_path_map: Dict[str, str] = {
        str(k).strip().replace("\\", "/"): str(v).strip().replace("\\", "/").lstrip("/")
        for k, v in (job.archive_hf_paths or {}).items()
        if str(k).strip() and str(v).strip()
    }
    if archive_hf_paths:
        for k, v in archive_hf_paths.items():
            rk = str(k).strip().replace("\\", "/")
            rv = str(v).strip().replace("\\", "/").lstrip("/")
            if rk and rv and rk not in hf_path_map:
                hf_path_map[rk] = rv
    hf_archives_list: List[Dict[str, str]] = []
    for rel in rel_archives:
        if rel in hf_path_map and not is_forbidden_archive_rel_path(hf_path_map[rel]):
            entry = {"inbox_path": rel, "hf_path": hf_path_map[rel]}
            if rel in sha_map:
                entry["sha256"] = sha_map[rel]
            hf_archives_list.append(entry)

    is_terminal = str(job.state).upper() in TERMINAL_STATES
    instance = "staging" if job.staging else "production"
    payload: Dict[str, Any] = {
        "schema": DISPATCH_JOB_SCHEMA,
        "run_id": job.run_id,
        "instance": instance,
        "state": job.state,
        "terminal": is_terminal,
        "consumed": is_terminal,
        "staging": bool(job.staging),
        "hf_dataset": str(hf_dataset),
        "hf_revision": job.hf_revision,
        "dataset_fingerprint": job.dataset_fingerprint,
        "train_dev_val_fingerprint": str(job.train_dev_val_fingerprint or ""),
        "new_eligible_specimens": int(job.new_eligible_specimens),
        "manifest_path": str(eff_manifest_path.resolve()) if eff_manifest_path is not None else None,
        "manifest_sha256": eff_manifest_sha,
        "shifts_dir": str(shifts_resolved),
        "prospective_archives": rel_archives,
        "archive_sha256s": sha_map,
        "archive_hf_paths": {k: v for k, v in hf_path_map.items() if k in rel_archives},
        "hf_archives": hf_archives_list,
        "train_specimen_ids": list(job.train_specimen_ids),
        "dev_val_specimen_ids": list(job.dev_val_specimen_ids),
        "excluded_splits": sorted(EXCLUDED_EVAL_SPLITS),
        "checkpoint_id": f"{job.run_id}/checkpoint.pt",
        "checkpoint_path": job.checkpoint_path,
        "retry_count": int(job.retry_count),
        "max_retries": int(job.max_retries),
        "expected_result_dir": str((Path(results_inbox_dir) / job.run_id).resolve()),
        "candidate_only": True,
        "allow_auto_promote": False,
        "created_at_utc": job.created_at,
        "updated_at_utc": utc_now_iso(),
    }
    if job.staging and job.staging_source_mode:
        payload["staging_source_mode"] = str(job.staging_source_mode)
    if job.whitelisted_raw_tactile_sha256s:
        payload["whitelisted_raw_tactile_sha256s"] = list(job.whitelisted_raw_tactile_sha256s)
    if len(hf_archives_list) == 1:
        payload["hf_path"] = hf_archives_list[0]["hf_path"]
    if job.last_error:
        payload["last_error"] = str(job.last_error)[:500]

    # Avoid rewriting identical job.json on every tick (preserve idempotency when only updated_at_utc differs)
    if job_json_path.exists():
        try:
            prev = json.loads(job_json_path.read_text(encoding="utf-8"))
            if isinstance(prev, Mapping):
                prev_cmp = {k: v for k, v in prev.items() if k != "updated_at_utc"}
                new_cmp = {k: v for k, v in payload.items() if k != "updated_at_utc"}
                if prev_cmp == new_cmp:
                    return job_json_path
        except Exception:
            pass

    atomic_write_json(job_json_path, payload)
    return job_json_path


def read_studio_heartbeat(
    heartbeat_path: Path | str,
    *,
    max_age_s: float = DEFAULT_STUDIO_HEARTBEAT_MAX_AGE_S,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Read Mac Studio worker heartbeat JSON and determine freshness."""
    p = Path(heartbeat_path)
    ref_now = now or datetime.now(timezone.utc)
    if not p.exists() or not p.is_file():
        return {
            "present": False,
            "fresh": False,
            "status": "missing",
            "age_s": None,
            "max_age_s": float(max_age_s),
            "heartbeat_path": str(p),
        }
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError("heartbeat JSON is not an object")
    except Exception as exc:
        return {
            "present": True,
            "fresh": False,
            "status": f"corrupt:{type(exc).__name__}",
            "age_s": None,
            "max_age_s": float(max_age_s),
            "heartbeat_path": str(p),
        }

    hb_dt = parse_utc_iso(str(doc.get("timestamp_utc") or ""))
    age_s = (ref_now - hb_dt).total_seconds() if hb_dt is not None else float("inf")
    fresh = bool(hb_dt is not None and age_s <= float(max_age_s) and age_s >= -300.0)
    return {
        "present": True,
        "fresh": fresh,
        "status": "fresh" if fresh else "stale",
        "age_s": round(float(age_s), 1) if hb_dt is not None else None,
        "max_age_s": float(max_age_s),
        "heartbeat_path": str(p),
        "worker_host": str(doc.get("worker_host") or ""),
        "timestamp_utc": str(doc.get("timestamp_utc") or ""),
        "colab_available": bool(doc.get("colab_available", False)),
        "colab_detail": str(doc.get("colab_detail") or ""),
        "torch_available": bool(doc.get("torch_available", False)),
        "mps_available": bool(doc.get("mps_available", False)),
        "cpu_available": bool(doc.get("cpu_available", False)),
        "load_avg_1m": float(doc.get("load_avg_1m", 0.0)),
        "cpu_count": int(doc.get("cpu_count", 1)),
        "available_ram_gb": float(doc.get("available_ram_gb", 0.0)),
        "active_run_id": doc.get("active_run_id"),
    }


def build_outbox_compute_probe(
    *,
    heartbeat_info: Mapping[str, Any],
    colab_probe: Optional[Callable[[], Tuple[bool, str]]] = None,
    colab_available: Optional[bool] = None,
) -> ComputeProbeResult:
    """Construct controller ComputeProbeResult from remote Colab + Studio worker heartbeat.

    If Studio heartbeat is missing/stale and Colab is unavailable, returns a probe with
    colab=False, torch=False, mps=False, cpu=False so ``select_compute_target`` transitions
    to ``WAITING_FOR_GPU`` with ``escalation_required=True``.
    """
    if colab_available is not None:
        eff_colab = bool(colab_available)
        colab_detail = "override"
    elif colab_probe is not None:
        try:
            eff_colab, colab_detail = colab_probe()
            eff_colab = bool(eff_colab)
        except Exception as exc:
            eff_colab = False
            colab_detail = f"probe_error:{exc}"
    else:
        env_flag = os.environ.get("PAXINI_COLAB_GPU_AVAILABLE", "").strip().lower()
        if env_flag in ("1", "true", "yes"):
            eff_colab = True
            colab_detail = "env:PAXINI_COLAB_GPU_AVAILABLE"
        elif bool(heartbeat_info.get("fresh")) and bool(heartbeat_info.get("colab_available")):
            eff_colab = True
            colab_detail = str(heartbeat_info.get("colab_detail") or "studio_heartbeat_colab_ready")
        else:
            eff_colab = False
            colab_detail = (
                "studio_heartbeat_fresh_colab_unavailable"
                if bool(heartbeat_info.get("fresh"))
                else f"studio_worker_heartbeat_{heartbeat_info.get('status', 'missing')}"
            )

    if bool(heartbeat_info.get("fresh")):
        return ComputeProbeResult(
            colab_available=eff_colab,
            torch_available=bool(heartbeat_info.get("torch_available", False)),
            mps_available=bool(heartbeat_info.get("mps_available", False)),
            cpu_available=bool(heartbeat_info.get("cpu_available", False)),
            load_avg_1m=float(heartbeat_info.get("load_avg_1m", 0.0)),
            cpu_count=max(int(heartbeat_info.get("cpu_count", 1)), 1),
            available_ram_gb=float(heartbeat_info.get("available_ram_gb", 0.0)),
            colab_detail=colab_detail,
        )

    # Studio worker unavailable (heartbeat missing/stale): only Colab can run
    return ComputeProbeResult(
        colab_available=eff_colab,
        torch_available=False,
        mps_available=False,
        cpu_available=False,
        load_avg_1m=0.0,
        cpu_count=1,
        available_ram_gb=0.0,
        colab_detail=colab_detail,
    )


def _run_default_clp_eval(
    *,
    manifest_path: Path,
    shifts_dir: Path,
    registry_path: Path,
    candidate_path: Path,
    candidate_name: str,
    mechanical_out: Path,
    out_report: Path,
    out_worker_tasks: Path,
    gen5_path: Path,
    compare_round2_refs: bool = True,
    n_bootstrap: int = 300,
    worker_compatibility: Optional[Any] = None,
) -> Dict[str, Any]:
    """Invoke ``scripts/clp_eval.py`` in-process for full Gen 5 + B'/C'/E' + Mechanical eval."""
    from scripts.clp_eval import main as clp_eval_main

    argv: List[str] = [
        "--manifest",
        str(manifest_path),
        "--shifts-dir",
        str(shifts_dir),
        "--registry",
        str(registry_path),
        "--candidate",
        str(candidate_path),
        "--candidate-name",
        str(candidate_name),
        "--train-mechanical-baseline",
        "--mechanical-out",
        str(mechanical_out),
        "--out-report",
        str(out_report),
        "--out-worker-tasks",
        str(out_worker_tasks),
        "--n-bootstrap",
        str(int(n_bootstrap)),
    ]
    if gen5_path.exists():
        argv.extend(["--compare-gen5", "--gen5-path", str(gen5_path)])
    if compare_round2_refs:
        argv.append("--compare-round2-refs")

    rc = clp_eval_main(argv, worker_compatibility=worker_compatibility)
    if rc != 0:
        raise RuntimeError(f"scripts/clp_eval.py exited with code {rc} for {candidate_name}")
    report = json.loads(out_report.read_text(encoding="utf-8"))
    worker_tasks = json.loads(out_worker_tasks.read_text(encoding="utf-8")) if out_worker_tasks.exists() else {}
    return {
        "report_path": str(out_report),
        "worker_tasks_path": str(out_worker_tasks),
        "registry_path": str(registry_path),
        "report": report,
        "worker_tasks": worker_tasks,
    }


def _summarize_eval_for_dashboard(
    eval_bundle: Mapping[str, Any],
    *,
    candidate_name: str,
) -> Dict[str, Any]:
    report = eval_bundle.get("report") or {}
    evaluations = report.get("evaluations") or {}
    comparisons = report.get("comparisons") or []
    worker_tasks = eval_bundle.get("worker_tasks") or {}

    model_scores: Dict[str, Dict[str, Any]] = {}
    for mname, ev in evaluations.items():
        if not isinstance(ev, Mapping):
            continue
        ep_lvl = ev.get("episode_level") or {}
        sp_lvl = ev.get("specimen_level") or {}
        model_scores[str(mname)] = {
            "episode_6class_acc": (ep_lvl.get("six_class_accuracy") or {}).get("point"),
            "specimen_6class_acc": (sp_lvl.get("six_class_accuracy") or {}).get("point"),
            "episode_macro_f1": (ep_lvl.get("six_class_macro_f1") or {}).get("point"),
            "specimen_macro_f1": (sp_lvl.get("six_class_macro_f1") or {}).get("point"),
            "product_3class_acc": (ep_lvl.get("product_3class_accuracy") or {}).get("point"),
            "freshness_2class_acc": (ep_lvl.get("freshness_2class_accuracy") or {}).get("point"),
            "macro_f1": (ep_lvl.get("six_class_macro_f1") or {}).get("point"),
        }

    cand_gate: Dict[str, Any] = {}
    for comp in comparisons:
        if not isinstance(comp, Mapping):
            continue
        chall = comp.get("challenger") or {}
        if str(chall.get("model_id") or "") == candidate_name:
            cand_gate = dict(comp.get("promotion_gate") or {})
            break

    id_instructions = list(worker_tasks.get("bahasa_indonesia_instructions") or [])
    return {
        "eval_report_path": eval_bundle.get("report_path"),
        "worker_tasks_path": eval_bundle.get("worker_tasks_path"),
        "registry_path": eval_bundle.get("registry_path"),
        "split_role": report.get("split_role"),
        "holdout_leakage_checked": bool(report.get("holdout_leakage_checked", False)),
        "eval_set_fingerprint": report.get("eval_set_fingerprint"),
        "gen5_pretraining_overlap_disclosure": report.get("gen5_pretraining_overlap_disclosure"),
        "models_evaluated": sorted(model_scores.keys()),
        "model_scores": model_scores,
        "candidate_promotion_gate": cand_gate,
        "champion_promoted": False,
        "active_learning_instructions_id_count": len(id_instructions),
        "active_learning_sample_id": id_instructions[:4],
    }


def is_result_consumed(result_file: Path, *, result_sha256: Optional[str] = None) -> bool:
    """Return True if ``result_file`` has already been consumed by a prior tick."""
    marker = result_file.with_name(RESULT_CONSUMED_MARKER)
    if not marker.exists() or not marker.is_file():
        return False
    try:
        doc = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            return False
        actual_sha = result_sha256 or _sha256_file(result_file).lower()
        return str(doc.get("result_sha256") or "").strip().lower() == actual_sha
    except Exception:
        return False


def mark_result_consumed(
    result_file: Path,
    *,
    run_id: str,
    result_sha256: str,
    status: str,
    action: str,
) -> Path:
    """Atomically record that ``result_file`` (by SHA-256) was consumed so later ticks skip it."""
    marker = result_file.with_name(RESULT_CONSUMED_MARKER)
    return atomic_write_json(
        marker,
        {
            "run_id": run_id,
            "result_sha256": str(result_sha256).strip().lower(),
            "status": str(status),
            "action": str(action),
            "consumed": True,
            "consumed_at_utc": utc_now_iso(),
        },
    )


def ingest_dispatch_results(
    *,
    queue: CLPQueue,
    results_inbox_dir: Path,
    eval_dir: Path,
    shifts_dir: Path,
    default_manifest_path: Optional[Path] = None,
    gen5_path: Path = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
    compare_round2_refs: bool = True,
    n_bootstrap: int = 300,
    staging: bool = False,
    eval_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    worker_compatibility: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Ingest Studio/Colab worker results from ``results_inbox_dir/<run_id>/result.json``.

    Idempotent & restart-safe:
    - Marks each processed ``result.json`` (by exact SHA-256) in ``.result_consumed.json`` so
      subsequent ticks NEVER reprocess it, NEVER burn retries, and NEVER keep refreshing
      heartbeats of stale ``RUNNING`` jobs.
    - Already-terminal jobs (``COMPLETED``, ``REJECTED``, ``SUPERSEDED``) are skipped cleanly.
    - Supports both:
      (a) Local/SSH candidate artifacts: verifies ``candidate.npz`` SHA-256 against
          ``result.json["candidate_sha256"]`` and runs ``scripts/clp_eval.py`` on
          ``DEVELOPMENT_VALIDATION`` using the job's frozen bound manifest.
      (b) Git control-plane results: weights remain on Studio; Studio runs ``clp_eval`` on
          ``DEVELOPMENT_VALIDATION`` and returns verified ``eval_summary`` + ``candidate_sha256``
          in ``result.json`` (zero weights or locked-eval IDs on public git).
    - NEVER promotes champion.
    """
    inbox = Path(results_inbox_dir)
    if not inbox.exists():
        return []

    eval_dir.mkdir(parents=True, exist_ok=True)
    registry_name = "clp_staging_model_registry.json" if staging else "clp_model_registry.json"
    registry_path = eval_dir / registry_name
    eval_fn = eval_runner or _run_default_clp_eval

    ingested: List[Dict[str, Any]] = []
    for res_file in sorted(inbox.glob("*/result.json")):
        if not res_file.is_file():
            continue
        try:
            res_sha = _sha256_file(res_file).lower()
            res_doc = json.loads(res_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(res_doc, Mapping):
            continue

        # Strictly idempotent: skip already-consumed results (never reprocess, burn retries,
        # or keep refreshing heartbeats of stale RUNNING jobs)
        if bool(res_doc.get("consumed", False)) or is_result_consumed(res_file, result_sha256=res_sha):
            continue

        run_id = str(res_doc.get("run_id") or res_file.parent.name).strip()
        if not run_id:
            continue
        job = queue.get_job(run_id)
        if job is None:
            continue
        if job.state in (JobState.COMPLETED.value, JobState.REJECTED.value, JobState.SUPERSEDED.value):
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=str(res_doc.get("status") or ""),
                action="skipped_terminal_job",
            )
            continue

        status = str(res_doc.get("status") or "").strip().upper()
        target = str(res_doc.get("compute_target") or job.compute_target or ComputeTarget.NONE.value)
        if target not in (
            ComputeTarget.COLAB_GPU.value,
            ComputeTarget.MAC_STUDIO_MPS.value,
            ComputeTarget.MAC_STUDIO_CPU.value,
            ComputeTarget.NONE.value,
        ):
            target = ComputeTarget.NONE.value
        ckpt_path = str(res_doc.get("checkpoint_path") or job.checkpoint_path or "").strip() or None

        if status == JobState.RUNNING.value:
            # Anchor heartbeat_at to the worker's reported timestamp (when valid) and mark consumed
            # so subsequent ticks never refresh a stale RUNNING job's heartbeat.
            reported_ts = str(res_doc.get("updated_at_utc") or "").strip()
            hb_override = reported_ts if parse_utc_iso(reported_ts) is not None else utc_now_iso()
            queue.update_job(
                run_id,
                state=JobState.RUNNING.value,
                compute_target=target,
                checkpoint_path=ckpt_path,
                heartbeat=False,
                heartbeat_at_override=hb_override,
                escalation_required=False,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="heartbeat_running",
            )
            ingested.append({"run_id": run_id, "action": "heartbeat_running"})
            continue

        if status == JobState.WAITING_FOR_GPU.value:
            reason = str(res_doc.get("error") or res_doc.get("reason") or "waiting_for_gpu_from_worker")
            queue.update_job(
                run_id,
                state=JobState.WAITING_FOR_GPU.value,
                compute_target=ComputeTarget.NONE.value,
                checkpoint_path=ckpt_path,
                last_error=reason,
                escalation_required=bool(res_doc.get("escalation_required", True)),
                clear_worker_pid=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="parked_waiting_for_gpu",
            )
            ingested.append({"run_id": run_id, "action": "parked_waiting_for_gpu", "reason": reason})
            continue

        if status == JobState.REJECTED.value:
            err_msg = str(res_doc.get("error") or res_doc.get("reason") or "worker_rejected_job")
            queue.update_job(
                run_id,
                state=JobState.REJECTED.value,
                compute_target=target,
                checkpoint_path=ckpt_path,
                last_error=err_msg,
                escalation_required=False,
                clear_worker_pid=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="rejected_by_worker",
            )
            ingested.append({"run_id": run_id, "action": "rejected", "error": err_msg})
            continue

        if status in (JobState.FAILED_RETRYABLE.value, "FAILED", "ERROR"):
            next_retry = job.retry_count + 1
            final_state = (
                JobState.REJECTED.value if next_retry >= job.max_retries else JobState.FAILED_RETRYABLE.value
            )
            err_msg = str(res_doc.get("error") or "worker_training_failed")
            queue.update_job(
                run_id,
                state=final_state,
                compute_target=target,
                checkpoint_path=ckpt_path,
                retry_count=next_retry,
                last_error=err_msg,
                clear_worker_pid=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action=final_state.lower(),
            )
            ingested.append({"run_id": run_id, "action": final_state.lower(), "error": err_msg})
            continue

        if status != JobState.COMPLETED.value:
            continue

        expected_sha = str(res_doc.get("candidate_sha256") or "").strip().lower()
        cand_name = str(res_doc.get("candidate_name") or f"candidate_{run_id}")
        studio_eval_summary = res_doc.get("eval_summary")

        # Check if candidate artifact is co-located on disk (local/SSH mode) vs evaluated on Studio (git mode)
        raw_cand = str(res_doc.get("candidate_path") or "").strip()
        cand_path = Path(raw_cand) if raw_cand else (res_file.parent / "candidate.npz")
        if not cand_path.is_absolute():
            cand_path = (res_file.parent / cand_path).resolve()
        elif not cand_path.exists():
            sibling = res_file.parent / cand_path.name
            if sibling.exists():
                cand_path = sibling

        has_local_cand = cand_path.exists() and cand_path.is_file()

        if not has_local_cand and isinstance(studio_eval_summary, Mapping):
            # Git control-plane mode: candidate weights stay on Studio; validate Studio eval summary fail-closed
            if not expected_sha or not _SHA256_HEX_RE.match(expected_sha):
                err_msg = f"invalid_candidate_sha256:{expected_sha!r}"
                queue.update_job(
                    run_id,
                    state=JobState.REJECTED.value,
                    last_error=err_msg,
                    clear_worker_pid=True,
                )
                mark_result_consumed(
                    res_file,
                    run_id=run_id,
                    result_sha256=res_sha,
                    status=status,
                    action="rejected_invalid_sha",
                )
                ingested.append({"run_id": run_id, "action": "rejected_invalid_sha", "error": err_msg})
                continue

            ev_split = str(studio_eval_summary.get("split_role") or "").strip().upper()
            ev_leak_checked = bool(studio_eval_summary.get("holdout_leakage_checked", False))
            if ev_split != "DEVELOPMENT_VALIDATION" or not ev_leak_checked:
                err_msg = f"invalid_studio_eval_summary:split_role={ev_split!r},leak_checked={ev_leak_checked}"
                queue.update_job(
                    run_id,
                    state=JobState.REJECTED.value,
                    last_error=err_msg,
                    clear_worker_pid=True,
                )
                mark_result_consumed(
                    res_file,
                    run_id=run_id,
                    result_sha256=res_sha,
                    status=status,
                    action="rejected_eval_integrity",
                )
                ingested.append({"run_id": run_id, "action": "rejected_eval_integrity", "error": err_msg})
                continue

            eval_summary = dict(studio_eval_summary)
            eval_summary["champion_promoted"] = False
            atomic_write_json(eval_dir / f"studio_eval_summary_{run_id}.json", eval_summary)
            atomic_write_json(eval_dir / "latest_eval_summary.json", eval_summary)
            metrics_summary = dict(res_doc.get("metrics") or {})
            metrics_summary.update(
                {
                    "candidate_sha256": expected_sha,
                    "compute_target": target,
                    "champion_promoted": False,
                    "evaluated_on": "studio_worker",
                    "eval": eval_summary,
                }
            )
            queue.update_job(
                run_id,
                state=JobState.COMPLETED.value,
                compute_target=target,
                checkpoint_path=ckpt_path,
                metrics_summary=metrics_summary,
                clear_error=True,
                clear_worker_pid=True,
                escalation_required=False,
                mark_trained_specimens=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="completed_and_evaluated_on_studio",
            )
            ingested.append(
                {
                    "run_id": run_id,
                    "action": "completed_and_evaluated",
                    "candidate_sha256": expected_sha,
                    "eval_summary": eval_summary,
                }
            )
            continue

        if not has_local_cand:
            err_msg = f"missing_candidate_artifact:{cand_path}"
            next_retry = job.retry_count + 1
            final_state = (
                JobState.REJECTED.value if next_retry >= job.max_retries else JobState.FAILED_RETRYABLE.value
            )
            queue.update_job(
                run_id,
                state=final_state,
                retry_count=next_retry,
                last_error=err_msg,
                clear_worker_pid=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="missing_candidate",
            )
            ingested.append({"run_id": run_id, "action": "missing_candidate", "error": err_msg})
            continue

        actual_sha = _sha256_file(cand_path).lower()
        if expected_sha and actual_sha != expected_sha:
            err_msg = f"candidate_sha256_mismatch:actual={actual_sha[:16]}!=expected={expected_sha[:16]}"
            queue.update_job(
                run_id,
                state=JobState.REJECTED.value,
                last_error=err_msg,
                clear_worker_pid=True,
            )
            mark_result_consumed(
                res_file,
                run_id=run_id,
                result_sha256=res_sha,
                status=status,
                action="rejected_sha_mismatch",
            )
            ingested.append({"run_id": run_id, "action": "rejected_sha_mismatch", "error": err_msg})
            continue

        # Prefer frozen manifest bound on the job itself (never rebind to a later manifest)
        manifest_p: Optional[Path] = None
        if job.manifest_path and Path(job.manifest_path).exists():
            manifest_p = Path(job.manifest_path)
        else:
            manifest_raw = str(res_doc.get("manifest_path") or "").strip()
            manifest_p = Path(manifest_raw) if manifest_raw else default_manifest_path
            if manifest_p is not None and not manifest_p.exists() and default_manifest_path is not None:
                manifest_p = default_manifest_path

        metrics_summary = dict(res_doc.get("metrics") or {})
        metrics_summary.update(
            {
                "candidate_path": str(cand_path),
                "candidate_sha256": actual_sha,
                "compute_target": target,
                "champion_promoted": False,
            }
        )

        eval_summary = {}
        if manifest_p is not None and manifest_p.exists():
            out_report = eval_dir / f"eval_{run_id}.json"
            out_tasks = eval_dir / f"worker_tasks_id_{run_id}.json"
            mech_out = eval_dir / f"mechanical_baseline_{run_id}.npz"
            try:
                eval_kwargs: Dict[str, Any] = {
                    "manifest_path": manifest_p,
                    "shifts_dir": shifts_dir,
                    "registry_path": registry_path,
                    "candidate_path": cand_path,
                    "candidate_name": cand_name,
                    "mechanical_out": mech_out,
                    "out_report": out_report,
                    "out_worker_tasks": out_tasks,
                    "gen5_path": gen5_path,
                    "compare_round2_refs": compare_round2_refs,
                    "n_bootstrap": n_bootstrap,
                }
                if eval_fn is _run_default_clp_eval:
                    eval_kwargs["worker_compatibility"] = worker_compatibility
                eval_bundle = eval_fn(**eval_kwargs)
                eval_summary = _summarize_eval_for_dashboard(eval_bundle, candidate_name=cand_name)
                metrics_summary["eval"] = eval_summary
                atomic_write_json(eval_dir / "latest_eval_summary.json", eval_summary)
            except (HoldoutLeakageError, IntegrityError) as exc:
                queue.update_job(
                    run_id,
                    state=JobState.REJECTED.value,
                    last_error=f"eval_integrity_error:{exc}",
                    clear_worker_pid=True,
                )
                mark_result_consumed(
                    res_file,
                    run_id=run_id,
                    result_sha256=res_sha,
                    status=status,
                    action="rejected_eval_integrity",
                )
                ingested.append({"run_id": run_id, "action": "rejected_eval_integrity", "error": str(exc)})
                continue
            except Exception as exc:
                next_retry = job.retry_count + 1
                final_state = (
                    JobState.REJECTED.value if next_retry >= job.max_retries else JobState.FAILED_RETRYABLE.value
                )
                queue.update_job(
                    run_id,
                    state=final_state,
                    retry_count=next_retry,
                    last_error=f"eval_error:{type(exc).__name__}:{exc}",
                    clear_worker_pid=True,
                )
                mark_result_consumed(
                    res_file,
                    run_id=run_id,
                    result_sha256=res_sha,
                    status=status,
                    action="eval_failed",
                )
                ingested.append({"run_id": run_id, "action": "eval_failed", "error": str(exc)})
                continue

        metrics_summary["champion_promoted"] = False
        queue.update_job(
            run_id,
            state=JobState.COMPLETED.value,
            compute_target=target,
            checkpoint_path=ckpt_path,
            metrics_summary=metrics_summary,
            clear_error=True,
            clear_worker_pid=True,
            escalation_required=False,
            mark_trained_specimens=True,
        )
        mark_result_consumed(
            res_file,
            run_id=run_id,
            result_sha256=res_sha,
            status=status,
            action="completed_and_evaluated",
        )
        ingested.append(
            {
                "run_id": run_id,
                "action": "completed_and_evaluated",
                "candidate_sha256": actual_sha,
                "eval_summary": eval_summary,
            }
        )

    return ingested


def _find_latest_manifest(manifests_dir: Path) -> Optional[Path]:
    if not manifests_dir.exists():
        return None
    candidates = sorted(
        (p for p in manifests_dir.glob("prospective_manifest_*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


# ---------------------------------------------------------------------------
# 4. Full End-to-End Production Chain Tick
# ---------------------------------------------------------------------------


def run_production_clp_tick(
    *,
    state_dir: Path,
    shifts_dir: Path,
    dashboard_out: Optional[Path] = None,
    hf_revision: Optional[str] = None,
    hf_dataset: str = "YiChuLau/paxini-paper-bag-tactile-91hz",
    sync_state_path: Optional[Path] = None,
    historical_splits: Optional[Path] = None,
    prospective_cutoff_utc: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    staging: bool = False,
    trigger_config: Optional[TriggerConfig] = None,
    dispatch_mode: str = "outbox",  # "outbox" | "inline"
    outbox_dir: Optional[Path] = None,
    results_inbox_dir: Optional[Path] = None,
    studio_heartbeat_path: Optional[Path] = None,
    studio_heartbeat_max_age_s: float = DEFAULT_STUDIO_HEARTBEAT_MAX_AGE_S,
    gen5_path: Path = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
    compare_round2_refs: bool = True,
    n_bootstrap: int = 300,
    trainer_cmd: Optional[str] = None,
    stale_timeout_s: float = 1800.0,
    max_retries: int = 3,
    train_timeout_s: int = 1400,
    allow_local_fallback: bool = True,
    dry_run: bool = False,
    compute_probe: Optional[ComputeProbeResult] = None,
    colab_probe: Optional[Callable[[], Tuple[bool, str]]] = None,
    hf_repo_info_fn: Optional[Callable[[str], Any]] = None,
    hf_local_mirror: Optional[Path] = None,
    hf_tree_lister: Optional[Callable[[str, str], Sequence[Mapping[str, Any]]]] = None,
    trainer_runner: Optional[Callable[[CLPJob, Path, Path], Tuple[int, Dict[str, Any], str]]] = None,
    eval_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    now: Optional[datetime] = None,
    worker_compatibility: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one full production-wired CLP loop tick:

    1. Resolve & freeze exact 40-char HF commit SHA (never ``'main'``).
    2. Acquire single-flight file lock (cross-platform).
    3. Scope inbox archives (legacy pre-cutoff / historical -> ``HISTORICAL_NOT_PROSPECTIVE``,
       0 false integrity failures; post-cutoff -> ``PROSPECTIVE_CANDIDATE``).
    4. Run prospective admission (``admit_prospective_cohort`` with canonical verified
       ``partition_6class_conservative_f5e872b4.json`` in production; isolated staging registry
       in staging) -> append-only ``prospective_registry.jsonl`` + frozen prospective manifest.
    5. Ingest completed/paused/failed worker results from ``dispatch/inbox/`` -> run
       ``scripts/clp_eval.py`` vs Gen 5 (358/475 overlap disclosed), B'/C'/E', and Mechanical
       Baseline strictly on ``DEVELOPMENT_VALIDATION`` -> Bahasa Indonesia active-learning tasks.
    6. Read Mac Studio worker heartbeat & select compute routing (escalating to
       ``WAITING_FOR_GPU`` + ``escalation_required=True`` ONLY if both Colab and Studio
       are unavailable).
    7. Recover stale RUNNING jobs -> evaluate deterministic training trigger -> enqueue ->
       write atomic dispatch job bundle ``dispatch/outbox/<run_id>/job.json`` (or execute
       inline trainer if configured).
    8. Atomically write YC §11-12 ``dashboard.json`` with ``historical_not_prospective``,
       ``prospective_candidates``, 0 false integrity failures, eval summary, and health.
    """
    from scripts.clp_loop import (
        execute_trainer_command,
        resolve_and_freeze_hf_revision,
        resolve_staging_paths,
        validate_trainer_command,
    )

    eff_state, eff_dash = resolve_staging_paths(
        state_dir=state_dir,
        dashboard_out=dashboard_out,
        staging=staging,
    )
    eff_state.mkdir(parents=True, exist_ok=True)
    loop_lock_path = eff_state / "clp_loop.lock"

    if trainer_cmd is not None:
        validate_trainer_command(trainer_cmd)

    frozen_rev = resolve_and_freeze_hf_revision(
        hf_revision,
        hf_dataset=hf_dataset,
        sync_state_path=sync_state_path,
        hf_repo_info_fn=hf_repo_info_fn,
    )

    eff_hist_splits = historical_splits
    if eff_hist_splits is None:
        if not staging:
            eff_hist_splits = DEFAULT_HISTORICAL_SPLITS_PATH
        elif DEFAULT_HISTORICAL_SPLITS_PATH.exists():
            eff_hist_splits = DEFAULT_HISTORICAL_SPLITS_PATH

    registry_dir = eff_state / "registry"
    manifests_dir = eff_state / "manifests"
    eval_dir = eff_state / "eval"
    eff_outbox = Path(outbox_dir) if outbox_dir is not None else (eff_state / "dispatch" / "outbox")
    eff_inbox = Path(results_inbox_dir) if results_inbox_dir is not None else (eff_state / "dispatch" / "inbox")
    eff_hb_path = (
        Path(studio_heartbeat_path)
        if studio_heartbeat_path is not None
        else (eff_state / "dispatch" / "heartbeats" / "studio_worker.json")
    )

    try:
        with file_lock(loop_lock_path, blocking=False):
            queue = CLPQueue(eff_state, staging=staging)

            # 1. Scope inbox archives (legacy historical -> HISTORICAL_NOT_PROSPECTIVE, 0 integrity failures)
            scoping = scope_inbox_archives(
                shifts_dir,
                registry_dir=registry_dir,
                hf_revision=frozen_rev,
                historical_splits=eff_hist_splits,
                cutoff_utc=prospective_cutoff_utc,
                is_staging=staging,
            )

            # 2. Run prospective admission on post-cutoff prospective candidates
            manifest_doc: Optional[Dict[str, Any]] = None
            manifest_path: Optional[Path] = None
            manifest_sha256: str = ""
            train_dev_val_fp: str = ""
            admission_summary: Dict[str, Any] = {
                "ran": False,
                "registry_path": str(registry_dir / "prospective_registry.jsonl"),
            }

            if scoping.prospective_paths:
                admit_rev = f"staging-{frozen_rev[:12]}" if staging else frozen_rev
                admit_res = admit_prospective_cohort(
                    shifts_dir=list(scoping.prospective_paths),
                    hf_revision=admit_rev,
                    registry_dir=registry_dir,
                    out_manifest=manifests_dir,
                    historical_splits=eff_hist_splits,
                    is_staging=staging,
                    worker_compatibility=worker_compatibility,
                )
                manifest_doc = admit_res.manifest
                # Freeze content-stable manifest snapshot so SHA-256 never drifts across ticks
                manifest_path, manifest_sha256, train_dev_val_fp = write_content_stable_manifest_snapshot(
                    manifest_doc,
                    manifests_dir=manifests_dir,
                    hf_revision=admit_rev,
                )
                admission_summary = {
                    "ran": True,
                    "manifest_path": str(manifest_path),
                    "manifest_sha256": manifest_sha256,
                    "raw_manifest_path": str(admit_res.manifest_path) if admit_res.manifest_path else None,
                    "registry_path": str(admit_res.registry_path),
                    "dataset_fingerprint": manifest_doc.get("dataset_fingerprint"),
                    "train_dev_val_fingerprint": train_dev_val_fp,
                    "new_admitted_episodes": manifest_doc.get("new_admitted_episodes", 0),
                    "duplicate_skipped_episodes": manifest_doc.get("duplicate_skipped_episodes", 0),
                    "quarantined_episodes_this_run": manifest_doc.get("quarantined_episodes_this_run", 0),
                    "total_eligible_bread_specimens": manifest_doc.get("total_eligible_bread_specimens", 0),
                    "total_eligible_negative_specimens": manifest_doc.get("total_eligible_negative_specimens", 0),
                }
            else:
                # Reuse latest previously emitted frozen manifest if any exists
                latest_mp = _find_latest_manifest(manifests_dir)
                if latest_mp is not None:
                    try:
                        manifest_doc = json.loads(latest_mp.read_text(encoding="utf-8"))
                        manifest_path = latest_mp
                        manifest_sha256 = _sha256_file(latest_mp)
                        train_dev_val_fp = str(
                            manifest_doc.get("train_dev_val_fingerprint")
                            or compute_train_dev_val_fingerprint(manifest_doc.get("admitted_episodes") or [])
                        )
                    except Exception:
                        manifest_doc = None

            # 3. Ingest completed/paused/failed worker results from dispatch/inbox & run clp_eval
            ingested_results = ingest_dispatch_results(
                queue=queue,
                results_inbox_dir=eff_inbox,
                eval_dir=eval_dir,
                shifts_dir=Path(shifts_dir),
                default_manifest_path=manifest_path,
                gen5_path=gen5_path,
                compare_round2_refs=compare_round2_refs,
                n_bootstrap=n_bootstrap,
                staging=staging,
                eval_runner=eval_runner,
                worker_compatibility=worker_compatibility,
            )

            # 4. Compute routing (outbox mode reads Studio worker heartbeat; inline mode probes host)
            hb_info = read_studio_heartbeat(
                eff_hb_path,
                max_age_s=studio_heartbeat_max_age_s,
                now=now,
            )
            if compute_probe is not None:
                probe = compute_probe
            elif dispatch_mode == "outbox":
                probe = build_outbox_compute_probe(
                    heartbeat_info=hb_info,
                    colab_probe=colab_probe,
                )
            else:
                probe = probe_compute_environment(colab_probe=colab_probe)

            routing = select_compute_target(probe, allow_local_fallback=allow_local_fallback)

            # 5. Recover stale RUNNING jobs (preserving run_id + checkpoint_path)
            recovered_jobs = queue.recover_stale_jobs(
                stale_timeout_s=stale_timeout_s,
                now=now,
                check_pid=(dispatch_mode != "outbox"),
                compute_decision=routing,
            )

            # 6. Evaluate deterministic training trigger over admitted TRAIN + DEV_VAL bread specimens
            if manifest_doc is not None:
                trigger_records, n_neg_specimens = manifest_to_trigger_records(manifest_doc)
                manifest_fp = str(manifest_doc.get("dataset_fingerprint") or "").strip().lower() or None
            else:
                trigger_records, n_neg_specimens = [], 0
                manifest_fp = None

            staging_source_mode: Optional[str] = None
            if staging and isinstance(manifest_doc, Mapping):
                cand_ssm = str(manifest_doc.get("staging_source_mode") or "").strip()
                if cand_ssm:
                    staging_source_mode = cand_ssm

            trigger_eval = evaluate_training_trigger(
                trigger_records,
                trained_specimen_ids=queue.trained_specimen_ids(),
                known_fingerprints=queue.known_fingerprints(),
                integrity_failures=scoping.integrity_failures,
                config=trigger_config or TriggerConfig(),
                dataset_fingerprint=manifest_fp,
                allow_staging_synthetic=bool(staging and (manifest_doc or {}).get("is_staging", False)),
                staging=staging,
                staging_source_mode=staging_source_mode,
            )

            # 7. Enqueue if trigger passed (duplicate fingerprint suppressed atomically)
            enqueued_job: Optional[CLPJob] = None
            enqueued_new = False
            if trigger_eval.should_trigger:
                init_state = (
                    JobState.WAITING_FOR_GPU.value
                    if routing.job_state_hint == JobState.WAITING_FOR_GPU.value
                    else JobState.PENDING.value
                )
                job_hf_rev = frozen_rev
                job_whitelisted_shas: List[str] = []
                if staging and staging_source_mode == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK and manifest_doc is not None:
                    # Extract real immutable HF f5e872b4 archive paths + real HF SHA-256s +
                    # whitelisted canonical historical TRAIN raw_tactile_sha256s for TRAIN & DEV_VAL only.
                    allowed_job_sids = {
                        str(s).strip()
                        for s in (*trigger_eval.train_specimen_ids, *trigger_eval.dev_val_specimen_ids)
                        if str(s).strip()
                    }
                    _, forb_non_train_shas, _ = load_forbidden_historical_non_train_sets(eff_hist_splits)
                    _, canon_train_shas, _ = load_canonical_historical_train_sets(eff_hist_splits)
                    hf_arch_sha_map: Dict[str, str] = {}
                    hf_path_map: Dict[str, str] = {}
                    wl_shas: Set[str] = set()
                    repack_hf_rev = HISTORICAL_HF_REVISION
                    for ep_row in manifest_doc.get("admitted_episodes") or ():
                        if not isinstance(ep_row, Mapping):
                            continue
                        part = str(ep_row.get("partition") or "").strip().upper()
                        if part not in (
                            ProspectivePartition.TRAIN.value,
                            ProspectivePartition.DEVELOPMENT_VALIDATION.value,
                        ):
                            continue
                        sid = str(ep_row.get("physical_specimen_id") or "").strip()
                        if allowed_job_sids and sid not in allowed_job_sids:
                            continue
                        rsha = str(ep_row.get("raw_tactile_sha256") or "").strip().lower()
                        if rsha:
                            if rsha in forb_non_train_shas:
                                raise ValueError(
                                    f"Refusing staging repack job: episode {ep_row.get('episode_id')} "
                                    f"matches forbidden non-train historical hash {rsha[:16]}"
                                )
                            if canon_train_shas and rsha not in canon_train_shas:
                                raise ValueError(
                                    f"Refusing staging repack job: episode {ep_row.get('episode_id')} "
                                    f"hash {rsha[:16]} is not in canonical historical TRAIN"
                                )
                            wl_shas.add(rsha)
                        prov = ep_row.get("staging_source_provenance")
                        if isinstance(prov, Mapping):
                            hfp = str(prov.get("hf_archive_path") or "").strip().replace("\\", "/").lstrip("/")
                            hfsha = str(prov.get("hf_archive_sha256") or "").strip().lower()
                            hrev = str(prov.get("hf_revision") or "").strip().lower()
                            if hrev and re.match(r"^[0-9a-f]{40}$", hrev):
                                repack_hf_rev = hrev
                            if hfp and hfsha and not is_forbidden_archive_rel_path(hfp):
                                hf_arch_sha_map[hfp] = hfsha
                                hf_path_map[hfp] = hfp
                    job_hf_rev = repack_hf_rev
                    job_rel_archives = sorted(hf_arch_sha_map.keys())
                    job_archive_shas = hf_arch_sha_map
                    job_archive_hf_paths = hf_path_map
                    job_whitelisted_shas = sorted(wl_shas)
                else:
                    job_rel_archives, job_archive_shas = resolve_job_archives_and_sha256s(
                        manifest_doc,
                        shifts_dir=Path(shifts_dir),
                        train_specimen_ids=trigger_eval.train_specimen_ids,
                        dev_val_specimen_ids=trigger_eval.dev_val_specimen_ids,
                        fallback_archives=scoping.prospective_paths,
                    )
                    job_archive_hf_paths = {}
                    if (hf_local_mirror is not None or hf_tree_lister is not None) and job_rel_archives:
                        try:
                            resolved_hf = resolve_hf_archive_paths(
                                job_rel_archives,
                                job_archive_shas,
                                hf_dataset=hf_dataset,
                                hf_revision=frozen_rev,
                                hf_local_mirror=hf_local_mirror,
                                hf_tree_lister=hf_tree_lister,
                            )
                            job_archive_hf_paths = dict(resolved_hf.get("archive_hf_paths") or {})
                        except HFArchiveResolutionError:
                            job_archive_hf_paths = {}
                bound_tdv_fp = (
                    compute_train_dev_val_fingerprint(
                        manifest_doc.get("admitted_episodes") or [],
                        train_specimen_ids=trigger_eval.train_specimen_ids,
                        dev_val_specimen_ids=trigger_eval.dev_val_specimen_ids,
                    )
                    if manifest_doc is not None
                    else train_dev_val_fp
                )
                cand_job, created = queue.enqueue(
                    hf_revision=job_hf_rev,
                    dataset_fingerprint=trigger_eval.dataset_fingerprint,
                    new_eligible_specimens=trigger_eval.new_eligible_specimens,
                    compute_target=routing.compute_target,
                    initial_state=init_state,
                    gpu_runtime_status=routing.to_runtime_status(),
                    specimen_ids=trigger_eval.all_specimen_ids,
                    train_specimen_ids=trigger_eval.train_specimen_ids,
                    dev_val_specimen_ids=trigger_eval.dev_val_specimen_ids,
                    trigger_summary=trigger_eval.to_dict(),
                    max_retries=max_retries,
                    escalation_required=routing.escalation_required,
                    manifest_path=str(manifest_path.resolve()) if manifest_path is not None else None,
                    manifest_sha256=manifest_sha256 or None,
                    train_dev_val_fingerprint=bound_tdv_fp or None,
                    prospective_archives=job_rel_archives,
                    archive_sha256s=job_archive_shas,
                    archive_hf_paths=job_archive_hf_paths,
                    staging_source_mode=(staging_source_mode if staging else None),
                    whitelisted_raw_tactile_sha256s=job_whitelisted_shas,
                )
                if created:
                    ckpt_path = eff_state / "candidates" / cand_job.run_id / "checkpoint.pt"
                    cand_job = queue.update_job(
                        cand_job.run_id,
                        checkpoint_path=str(ckpt_path),
                    )
                enqueued_job = cand_job
                enqueued_new = created

            # 8. Dispatch job bundle (outbox mode) OR execute inline trainer
            dispatched_bundles: List[str] = []
            executed_job: Optional[CLPJob] = None
            last_error: Optional[str] = None
            has_inline_executor = (trainer_cmd is not None) or (trainer_runner is not None)

            if not dry_run and dispatch_mode == "outbox" and not has_inline_executor:
                # Write/refresh atomic job.json bundles for all dispatchable jobs using ONLY
                # each job's frozen manifest & archive binding (never rebinding to a later manifest).
                # Also update already-dispatched outbox job.json when a job reaches a TERMINAL state
                # (COMPLETED / REJECTED / SUPERSEDED) so clp-dispatch propagates terminal state.
                for job in queue.list_jobs():
                    if job.state in TERMINAL_STATES:
                        existing_outbox = eff_outbox / job.run_id / "job.json"
                        if existing_outbox.exists():
                            bound_mp = Path(job.manifest_path) if job.manifest_path else manifest_path
                            bound_msha = job.manifest_sha256 or manifest_sha256
                            write_dispatch_job_bundle(
                                eff_outbox,
                                job=job,
                                manifest_path=bound_mp,
                                manifest_sha256=bound_msha,
                                shifts_dir=Path(shifts_dir),
                                prospective_archives=scoping.prospective_paths,
                                hf_dataset=hf_dataset,
                                results_inbox_dir=eff_inbox,
                                archive_sha256s=job.archive_sha256s or None,
                                archive_hf_paths=job.archive_hf_paths or None,
                            )
                        continue
                    if job.state in (
                        JobState.PENDING.value,
                        JobState.WAITING_FOR_GPU.value,
                        JobState.FAILED_RETRYABLE.value,
                    ):
                        if job.retry_count >= job.max_retries:
                            continue
                        if not job.checkpoint_path:
                            ckpt_p = eff_state / "candidates" / job.run_id / "checkpoint.pt"
                            job = queue.update_job(job.run_id, checkpoint_path=str(ckpt_p))
                        # If both Colab and Studio are unavailable, park in WAITING_FOR_GPU with escalation
                        if routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                            job = queue.update_job(
                                job.run_id,
                                state=JobState.WAITING_FOR_GPU.value,
                                compute_target=ComputeTarget.NONE.value,
                                gpu_runtime_status=routing.to_runtime_status(),
                                escalation_required=bool(routing.escalation_required),
                            )
                        elif job.state == JobState.WAITING_FOR_GPU.value:
                            # Compute recovered -> move back to PENDING so Studio poller picks it up cleanly
                            job = queue.update_job(
                                job.run_id,
                                state=JobState.PENDING.value,
                                compute_target=routing.compute_target,
                                gpu_runtime_status=routing.to_runtime_status(),
                                escalation_required=False,
                            )
                        bound_mp = Path(job.manifest_path) if job.manifest_path else manifest_path
                        bound_msha = job.manifest_sha256 or manifest_sha256
                        bundle_p = write_dispatch_job_bundle(
                            eff_outbox,
                            job=job,
                            manifest_path=bound_mp,
                            manifest_sha256=bound_msha,
                            shifts_dir=Path(shifts_dir),
                            prospective_archives=scoping.prospective_paths,
                            hf_dataset=hf_dataset,
                            results_inbox_dir=eff_inbox,
                            archive_sha256s=job.archive_sha256s or None,
                            archive_hf_paths=job.archive_hf_paths or None,
                        )
                        dispatched_bundles.append(str(bundle_p))
            elif not dry_run and has_inline_executor:
                claimed = queue.claim_next_runnable_job(routing)
                if claimed is not None:
                    if not claimed.checkpoint_path:
                        ckpt_p = eff_state / "candidates" / claimed.run_id / "checkpoint.pt"
                        claimed = queue.update_job(claimed.run_id, checkpoint_path=str(ckpt_p))
                    try:
                        if trainer_runner is not None:
                            rc, metrics, err_msg = trainer_runner(claimed, eff_state, Path(shifts_dir))
                        else:
                            assert trainer_cmd is not None
                            rc, metrics, err_msg = execute_trainer_command(
                                trainer_cmd,
                                claimed,
                                state_dir=eff_state,
                                shifts_dir=Path(shifts_dir),
                                timeout_s=train_timeout_s,
                            )
                    except Exception as exc:
                        rc = 1
                        metrics = {"champion_promoted": False}
                        err_msg = f"trainer_exception:{type(exc).__name__}:{exc}"

                    if rc == 0:
                        executed_job = queue.update_job(
                            claimed.run_id,
                            state=JobState.COMPLETED.value,
                            metrics_summary={**metrics, "champion_promoted": False},
                            clear_error=True,
                            clear_worker_pid=True,
                            escalation_required=False,
                            mark_trained_specimens=True,
                        )
                    else:
                        next_retry = claimed.retry_count + 1
                        final_state = (
                            JobState.REJECTED.value
                            if next_retry >= claimed.max_retries
                            else JobState.FAILED_RETRYABLE.value
                        )
                        last_error = f"trainer_exit_{rc}:{err_msg}" if err_msg else f"trainer_exit_{rc}"
                        executed_job = queue.update_job(
                            claimed.run_id,
                            state=final_state,
                            retry_count=next_retry,
                            last_error=last_error,
                            metrics_summary={**metrics, "champion_promoted": False},
                            clear_worker_pid=True,
                        )

            # 9. Load latest evaluation summary (if any) and write atomic dashboard.json
            latest_eval_summary: Dict[str, Any] = {}
            latest_eval_ptr = eval_dir / "latest_eval_summary.json"
            if latest_eval_ptr.exists():
                try:
                    latest_eval_summary = json.loads(latest_eval_ptr.read_text(encoding="utf-8"))
                except Exception:
                    latest_eval_summary = {}

            extra_data: Dict[str, Any] = {
                "historical_not_prospective": int(scoping.historical_not_prospective),
                "prospective_candidates": int(scoping.prospective_candidates),
                "prospective_cutoff_utc": prospective_cutoff_utc,
                "scoping_log_path": str(scoping.scoping_log_path),
                "prospective_registry_path": str(registry_dir / "prospective_registry.jsonl"),
                "prospective_manifest_path": str(manifest_path) if manifest_path is not None else None,
                "prospective_manifest_sha256": manifest_sha256 or None,
                "negative_control_specimens": int(n_neg_specimens),
                "domain_coverage_status": trigger_eval.domain_coverage_status,
                **(
                    {"staging_source_mode": staging_source_mode}
                    if staging and staging_source_mode
                    else {}
                ),
            }
            extra_training: Dict[str, Any] = {
                "dispatch_mode": dispatch_mode,
                "dispatch_outbox_dir": str(eff_outbox),
                "results_inbox_dir": str(eff_inbox),
                "dispatched_bundles_this_tick": dispatched_bundles,
                "ingested_results_this_tick": ingested_results,
            }
            extra_performance: Dict[str, Any] = {
                "champion_promoted": False,
                "latest_eval_summary": latest_eval_summary,
                "active_learning_tasks_id_path": latest_eval_summary.get("worker_tasks_path"),
                "active_learning_sample_id": latest_eval_summary.get("active_learning_sample_id", []),
            }
            hist_guard_active = bool(eff_hist_splits is not None and Path(eff_hist_splits).exists())
            extra_health: Dict[str, Any] = {
                "studio_worker_heartbeat": hb_info,
                "historical_guard_active": hist_guard_active,
                "historical_guard_mode": (
                    HISTORICAL_GUARD_MODE_STAGING_TRAIN_ONLY
                    if staging
                    else HISTORICAL_GUARD_MODE_PRODUCTION
                ),
            }

            dashboard = write_dashboard_atomic(
                eff_dash,
                queue,
                hf_revision=frozen_rev,
                trigger_eval=trigger_eval,
                routing=routing,
                worker_protection_active=True,
                last_error=last_error,
                now_iso=(now.isoformat(timespec="seconds") if now is not None else None),
                extra_data=extra_data,
                extra_training=extra_training,
                extra_performance=extra_performance,
                extra_health=extra_health,
            )

            return {
                "status": "ok",
                "locked_out": False,
                "production_chain": True,
                "staging": staging,
                "state_dir": str(eff_state),
                "dashboard_out": str(eff_dash),
                "hf_revision": frozen_rev,
                "scoping": scoping.to_summary_dict(),
                "admission": admission_summary,
                "ingested_results": ingested_results,
                "recovered_run_ids": [j.run_id for j in recovered_jobs],
                "trigger": trigger_eval.to_dict(),
                "routing": routing.to_runtime_status(),
                "studio_heartbeat": hb_info,
                "enqueued_run_id": enqueued_job.run_id if enqueued_job else None,
                "enqueued_new": enqueued_new,
                "dispatched_bundles": dispatched_bundles,
                "executed_run_id": executed_job.run_id if executed_job else None,
                "executed_state": executed_job.state if executed_job else None,
                "dashboard": dashboard,
            }
    except BlockingIOError:
        return {
            "status": "skipped_locked",
            "locked_out": True,
            "production_chain": True,
            "staging": staging,
            "state_dir": str(eff_state),
            "dashboard_out": str(eff_dash),
            "hf_revision": frozen_rev,
            "utc": utc_now_iso(),
        }
