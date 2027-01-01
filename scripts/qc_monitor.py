#!/usr/bin/env python3
"""Continuous Data Quality Feedback Monitor for PaXini GEN4 Bread QA Dataset (DOT-133 Section 9).

Self-contained, deterministic, idempotent, stateful QC checker for the public Hugging Face
dataset ``YiChuLau/paxini-paper-bag-tactile-91hz``.

Design guarantees:
  - Python standard library ONLY (no third-party or repo imports required; copy anywhere).
  - Read-only against Hugging Face public endpoints; NEVER uploads/writes to HF; NEVER
    requires or prints any secrets/tokens.
  - Resilient revision & file access: uses ``/api/datasets/<repo>`` and
    ``/api/datasets/<repo>/revision/<rev>`` with exponential backoff/retries, avoiding the
    rate-limited ``/commits`` and ``/tree`` endpoints, with ``git ls-remote`` fallback.
  - Fast incremental execution: reads ZIP Central Directories via HTTP Range requests,
    deduplicates identical ``(crc32, file_size)`` metadata files across cumulative shift
    zips via greedy set cover, and caches compact metadata locally so warm runs finish in
    ~1-2 seconds.
  - Protected data guard: skips any ``hard_surface`` / ``yc_hard`` paths and never emits
    holdout labels into training artefacts.
  - Atomic state/report writes (temp file + ``fsync`` + ``os.replace``); never corrupts
    state on network failure and never touches ``hf-monitor/state.json``.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
from datetime import datetime, timezone
import gzip
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib

SCRIPT_VERSION = "1.0.0"
DEFAULT_REPO = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_DATA_PROGRAMME_DIR = (
    "/cursor/stores/store-4445c53c-c04b-4d00-8615-6aba2dee145d"
    "/dot-ops/evidence/PAXINI-CES-ML-001/DATA-PROGRAMME"
)
LOCAL_FALLBACK_STATE_DIR = Path.home() / ".cache" / "paxini_qc_monitor"


def resolve_default_state_path(
    programme_dir: Path | str = DEFAULT_DATA_PROGRAMME_DIR,
    fallback_dir: Path | str = LOCAL_FALLBACK_STATE_DIR,
) -> str:
    """Use the DATA-PROGRAMME store path when present, else fall back to a local writable path."""
    p = Path(programme_dir)
    if p.exists() and p.is_dir():
        return str(p / "qc_monitor_state.json")
    return str(Path(fallback_dir) / "qc_monitor_state.json")


DEFAULT_STATE_PATH = resolve_default_state_path()
DEFAULT_TARGETS_PATH = DEFAULT_DATA_PROGRAMME_DIR
USER_AGENT = f"paxini-qc-monitor/{SCRIPT_VERSION}"
COMPACT_METAS_CACHE_SCHEMA_VERSION = 2
IMMUTABLE_CD_CACHE_SCHEMA_VERSION = 2

# Canonical 6 target bread freshness classes
CANONICAL_SIX_CLASSES: Tuple[str, ...] = (
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
)

CLASS_DISPLAY_EN: Dict[str, str] = {
    "soft_bun|verified_fresh": "fresh soft buns",
    "soft_bun|verified_stale": "aged/stale soft buns",
    "croissant|verified_fresh": "fresh croissants",
    "croissant|verified_stale": "aged/stale croissants",
    "white_sandwich_bread|verified_fresh": "fresh white sandwich bread",
    "white_sandwich_bread|verified_stale": "aged/stale white sandwich bread",
}

CLASS_DISPLAY_ID: Dict[str, str] = {
    "soft_bun|verified_fresh": "roti lembut segar (soft bun fresh)",
    "soft_bun|verified_stale": "roti lembut basi/inap (soft bun stale)",
    "croissant|verified_fresh": "croissant segar (croissant fresh)",
    "croissant|verified_stale": "croissant basi/inap (croissant stale)",
    "white_sandwich_bread|verified_fresh": "roti tawar segar (white bread fresh)",
    "white_sandwich_bread|verified_stale": "roti tawar basi/inap (white bread stale)",
}

PRODUCT_DISPLAY_EN: Dict[str, str] = {
    "soft_bun": "soft bun",
    "croissant": "croissant",
    "white_sandwich_bread": "white sandwich bread",
}

PRODUCT_DISPLAY_ID: Dict[str, str] = {
    "soft_bun": "roti lembut (soft bun)",
    "croissant": "croissant",
    "white_sandwich_bread": "roti tawar (white sandwich bread)",
}

# Built-in YC Section 3 targets
DEFAULT_YC_TARGETS: Dict[str, Any] = {
    "source_label": "YC Section 3 built-in targets",
    "class_specimen_targets": {
        "soft_bun|verified_fresh": 60,
        "soft_bun|verified_stale": 60,
        "croissant|verified_fresh": 40,
        "croissant|verified_stale": 40,
        "white_sandwich_bread|verified_fresh": 40,
        "white_sandwich_bread|verified_stale": 40,
    },
    "min_sources_per_product": 3,
    "min_batches_per_class": 3,
    "negative_control_targets": {
        "empty_pinch": 30,
        "wooden_table": 20,
        "plastic_bottle": 20,
        "metal_spoon": 20,
        "folded_towel": 25,
        "kitchen_sponge": 30,
        "tissue_paper": 20,
        "rubber_silicone": 20,
        "foam": 25,
        "empty_paper_bag": 30,
    },
}

NEGATIVE_DISPLAY_EN: Dict[str, str] = {
    "empty_pinch": "empty pinch (air)",
    "wooden_table": "wooden table",
    "plastic_bottle": "plastic bottle",
    "metal_spoon": "metal spoon",
    "folded_towel": "folded towel",
    "kitchen_sponge": "kitchen sponge",
    "tissue_paper": "tissue paper",
    "rubber_silicone": "rubber / silicone",
    "foam": "foam",
    "empty_paper_bag": "empty paper bag",
}

NEGATIVE_DISPLAY_ID: Dict[str, str] = {
    "empty_pinch": "jepit kosong (tanpa benda)",
    "wooden_table": "meja kayu",
    "plastic_bottle": "botol plastik",
    "metal_spoon": "sendok logam",
    "folded_towel": "handuk terlipat",
    "kitchen_sponge": "spons dapur",
    "tissue_paper": "kertas tisu",
    "rubber_silicone": "karet / silikon",
    "foam": "busa (foam)",
    "empty_paper_bag": "kantong kertas kosong",
}

# Keyword matchers for negative-control classification
NEGATIVE_CATEGORY_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("empty_paper_bag", ("empty_paper_bag", "paper_bag_empty", "empty_bag", "paper_bag")),
    ("empty_pinch", ("empty_pinch", "air_pinch", "no_object", "blank_pinch", "empty_hand")),
    ("wooden_table", ("wooden_table", "wood_table", "wood_block", "table_top", "wood")),
    ("plastic_bottle", ("plastic_bottle", "water_bottle", "pet_bottle", "bottle")),
    ("metal_spoon", ("metal_spoon", "steel_spoon", "spoon", "metal")),
    ("folded_towel", ("folded_towel", "towel", "cloth", "rag")),
    ("kitchen_sponge", ("kitchen_sponge", "sponge", "dish_sponge")),
    ("tissue_paper", ("tissue_paper", "tissue", "napkin", "paper_towel")),
    ("rubber_silicone", ("rubber_silicone", "silicone", "rubber", "eraser")),
    ("foam", ("fake_foam", "foam", "packaging_foam", "eva_foam", "styrofoam")),
)

# Protected path filter (never read YC's hard-surface session)
PROTECTED_PATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"hard[_\-\s]?surface", re.IGNORECASE),
    re.compile(r"yc[_\-\s]?hard", re.IGNORECASE),
)

# Constant placeholder site/bakery values that do NOT represent a real bakery/brand name
PLACEHOLDER_BAKERY_VALUES: Set[str] = {
    "",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "default",
    "bakery_line_a",
    "kl_lab",
    "lab",
    "test",
    "preassigned",
    "worker_batch",
    "pilot",
}

CANONICAL_FINGERS: Tuple[str, ...] = (
    "Thumb-Tip",
    "Index-Tip",
    "Middle-Tip",
    "Ring-Tip",
    "Little-Tip",
)

# Legitimate 4-finger GEN4 glove sensor sets (worker gloves use Index..Little; some sessions use Thumb..Ring)
STANDARD_4F_GLOVE_CONFIGS: Tuple[frozenset[str], ...] = (
    frozenset({"Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"}),
    frozenset({"Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"}),
)

_BATCH_DATE_RE = re.compile(r"B(20\d{2})(\d{2})(\d{2})\b")
_SPECIMEN_SUFFIX_RE = re.compile(r"-S(\d+)$", re.IGNORECASE)
_IMMUTABLE_SHIFT_ZIP_RE = re.compile(r"_[0-9a-f]{12}\.zip$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_SHIFT_PATH_RE = re.compile(
    r"^shifts/(\d{4}-\d{2}-\d{2})/\d{8}_([A-Za-z0-9_]+?)(?:_[0-9a-f]{12})?\.zip$"
)
_NEGATIVE_PATH_RE = re.compile(
    r"^negatives/(\d{4}-\d{2}-\d{2})/([^/]+?)(?:_[0-9a-f]{12})?\.zip$"
)


def is_commit_sha40(rev: Optional[str]) -> bool:
    """Return True strictly for 40-hex immutable commit SHAs (never mutable refs like 'main')."""
    return bool(rev and _HEX40_RE.fullmatch(str(rev).strip()))


class MonitorNetworkError(RuntimeError):
    """Raised when Hugging Face cannot be reached after retries."""


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def utc_now(now_override: Optional[str] = None) -> datetime:
    if now_override:
        return parse_iso_utc(now_override)
    return datetime.now(timezone.utc)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(ts: str) -> datetime:
    s = str(ts or "").strip()
    if not s:
        raise ValueError("Empty ISO timestamp")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def safe_parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return parse_iso_utc(ts)
    except Exception:
        return None


def is_protected_path(path: str) -> bool:
    p = str(path or "")
    return any(pat.search(p) for pat in PROTECTED_PATH_PATTERNS)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{int(time.time() * 1e6)}")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    payload = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, payload)


def atomic_write_json_gz(path: Path, obj: Any) -> None:
    raw = json.dumps(
        obj,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    comp = gzip.compress(raw, compresslevel=6)
    atomic_write_bytes(path, comp)


def read_json_gz(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")


def pct(num: int, den: int) -> float:
    return round((100.0 * num / den), 2) if den > 0 else 0.0


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# Resilient HTTP & HF Revision Access (stdlib only)
# ---------------------------------------------------------------------------


def http_get_with_retry(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
    max_retries: int = 4,
    base_backoff_s: float = 1.0,
) -> Tuple[int, Dict[str, str], bytes]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read()
                return status, hdrs, body
        except urllib.error.HTTPError as exc:
            last_err = exc
            code = int(exc.code)
            retryable = code in (429, 500, 502, 503, 504)
            if not retryable or attempt >= max_retries:
                raise MonitorNetworkError(f"HTTP {code} fetching {url}: {exc.reason}") from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = base_backoff_s * (2 ** attempt)
            if retry_after:
                try:
                    delay = max(delay, min(30.0, float(retry_after)))
                except ValueError:
                    pass
            time.sleep(delay)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            last_err = exc
            if attempt >= max_retries:
                raise MonitorNetworkError(f"Network error fetching {url}: {exc}") from exc
            time.sleep(base_backoff_s * (2 ** attempt))

    raise MonitorNetworkError(f"Failed fetching {url}: {last_err}")


def git_ls_remote_head(repo: str, timeout: int = 20) -> Optional[str]:
    url = f"https://huggingface.co/datasets/{repo}"
    try:
        out = subprocess.check_output(
            ["git", "ls-remote", url, "HEAD", "refs/heads/main"],
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
            return parts[0]
    return None


def resolve_hf_revision(
    repo: str,
    requested_revision: Optional[str],
    cache_dir: Path,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Resolve HF dataset revision metadata (sha, lastModified, siblings).

    Uses ``/api/datasets/<repo>`` (or ``/revision/<rev>``), never ``/commits`` or ``/tree``.
    Falls back to ``git ls-remote`` + cached revision metadata if the API is rate-limited.
    """
    api_base = f"https://huggingface.co/api/datasets/{repo}"

    if requested_revision:
        req_rev = str(requested_revision).strip()
        req_is_sha = is_commit_sha40(req_rev)
        if req_is_sha:
            rev_meta_cache = cache_dir / "revisions" / req_rev.lower() / "meta.json"
            if rev_meta_cache.exists():
                try:
                    cached = json.loads(rev_meta_cache.read_text(encoding="utf-8"))
                    if (
                        cached.get("sha")
                        and str(cached.get("sha")).lower() == req_rev.lower()
                        and cached.get("repo") in (None, repo)
                        and isinstance(cached.get("siblings"), list)
                    ):
                        return cached
                except Exception:
                    pass
        url = f"{api_base}/revision/{urllib.parse.quote(req_rev, safe='')}"
        try:
            _, _, body = http_get_with_retry(url, timeout=timeout)
            payload = json.loads(body.decode("utf-8"))
            fallback = req_rev.lower() if req_is_sha else None
            result = _normalize_revision_payload(payload, fallback_sha=fallback, repo=repo)
            if is_commit_sha40(result["sha"]):
                rev_meta_cache = cache_dir / "revisions" / result["sha"].lower() / "meta.json"
                atomic_write_json(rev_meta_cache, result)
            return result
        except Exception as exc:
            raise MonitorNetworkError(
                f"Unable to fetch HF revision {req_rev} for {repo}: {exc}"
            ) from exc

    # Latest revision lookup
    api_err: Optional[Exception] = None
    try:
        _, _, body = http_get_with_retry(api_base, timeout=timeout)
        payload = json.loads(body.decode("utf-8"))
        result = _normalize_revision_payload(payload, repo=repo)
        if is_commit_sha40(result["sha"]):
            rev_meta_cache = cache_dir / "revisions" / result["sha"].lower() / "meta.json"
            atomic_write_json(rev_meta_cache, result)
        return result
    except Exception as exc:
        api_err = exc

    # Fallback: git ls-remote -> revision endpoint or cached revision meta
    head_sha = git_ls_remote_head(repo, timeout=timeout)
    if head_sha and is_commit_sha40(head_sha):
        head_sha = head_sha.lower()
        rev_meta_cache = cache_dir / "revisions" / head_sha / "meta.json"
        if rev_meta_cache.exists():
            try:
                cached = json.loads(rev_meta_cache.read_text(encoding="utf-8"))
                if (
                    str(cached.get("sha") or "").lower() == head_sha
                    and cached.get("repo") in (None, repo)
                    and isinstance(cached.get("siblings"), list)
                ):
                    cached["resolved_via"] = "git_ls_remote+cache"
                    return cached
            except Exception:
                pass
        try:
            url = f"{api_base}/revision/{head_sha}"
            _, _, body = http_get_with_retry(url, timeout=timeout)
            payload = json.loads(body.decode("utf-8"))
            result = _normalize_revision_payload(payload, fallback_sha=head_sha, repo=repo)
            result["resolved_via"] = "git_ls_remote+revision_api"
            if is_commit_sha40(result["sha"]):
                atomic_write_json(rev_meta_cache, result)
            return result
        except Exception as exc2:
            raise MonitorNetworkError(
                f"HF API failed ({api_err}); git ls-remote resolved {head_sha} "
                f"but revision metadata fetch failed ({exc2})"
            ) from exc2

    raise MonitorNetworkError(
        f"HF dataset {repo} unreachable via API ({api_err}) and git ls-remote failed."
    )


def _normalize_revision_payload(
    payload: Mapping[str, Any],
    fallback_sha: Optional[str] = None,
    repo: Optional[str] = None,
) -> Dict[str, Any]:
    sha = str(payload.get("sha") or fallback_sha or "").strip()
    if not sha:
        raise MonitorNetworkError("HF API response missing revision 'sha'")
    last_mod = str(payload.get("lastModified") or payload.get("last_modified") or "").strip()
    raw_sibs = payload.get("siblings") or []
    siblings = sorted(
        {
            str(s.get("rfilename")).strip()
            for s in raw_sibs
            if isinstance(s, Mapping) and s.get("rfilename")
        }
    )
    out: Dict[str, Any] = {
        "sha": sha,
        "lastModified": last_mod,
        "siblings": siblings,
        "resolved_via": "hf_api",
    }
    if repo:
        out["repo"] = repo
    return out


# ---------------------------------------------------------------------------
# Remote ZIP Central Directory & Coalesced Range Reader
# ---------------------------------------------------------------------------


class RemoteRangeZipStream(io.RawIOBase):
    """Minimal seekable HTTP-Range reader tailored for reading ZIP Central Directories."""

    def __init__(self, url: str, *, timeout: int = 30, tail_bytes: int = 131072) -> None:
        self.url = url
        self.timeout = timeout
        self.pos = 0
        self.size = 0
        self.tail_start = 0
        self.tail_buf = b""
        self.full_buf: Optional[bytes] = None
        self._init_tail(tail_bytes)

    def _init_tail(self, tail_bytes: int) -> None:
        status, hdrs, body = http_get_with_retry(
            self.url,
            headers={"Range": f"bytes=-{tail_bytes}"},
            timeout=self.timeout,
        )
        cr = hdrs.get("content-range", "")
        if status == 206 and "/" in cr:
            self.size = int(cr.split("/")[-1])
            rng = cr.split(" ", 1)[-1].split("/", 1)[0]
            self.tail_start = int(rng.split("-", 1)[0])
            self.tail_buf = body
        else:
            # Server returned full file (200 OK)
            self.size = len(body)
            self.tail_start = 0
            self.tail_buf = body
            self.full_buf = body

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if self.pos < 0:
            self.pos = 0
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if self.pos >= self.size or n <= 0:
            return b""
        end = min(self.size, self.pos + n)
        if self.full_buf is not None:
            out = self.full_buf[self.pos : end]
            self.pos = end
            return out
        if self.pos >= self.tail_start:
            off = self.pos - self.tail_start
            out = self.tail_buf[off : off + (end - self.pos)]
            self.pos = end
            return out
        status, _, out = http_get_with_retry(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end - 1}"},
            timeout=self.timeout,
        )
        if status == 200 and len(out) == self.size:
            self.full_buf = out
            res = out[self.pos : end]
            self.pos = end
            return res
        self.pos += len(out)
        return out


def scan_remote_zip_cd(
    repo: str,
    rev: str,
    rel_path: str,
    *,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Read a remote shift/negative zip's Central Directory without downloading .npz payloads."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(rel_path, safe='/')}"
    is_neg_archive = rel_path.startswith("negatives/")
    stream = RemoteRangeZipStream(url, timeout=timeout)
    with zipfile.ZipFile(stream) as zf:
        meta_entries: List[Dict[str, Any]] = []
        npz_count = 0
        for info in zf.infolist():
            fn = info.filename
            if is_neg_archive:
                is_meta = Path(fn).name.startswith("NEG-") and fn.endswith("_meta.json")
            else:
                is_meta = fn.endswith("_meta.json") and not fn.endswith("shift_meta.json")
            if is_meta:
                meta_entries.append(
                    {
                        "fn": fn,
                        "crc": int(info.CRC),
                        "csz": int(info.compress_size),
                        "fsz": int(info.file_size),
                        "hoff": int(info.header_offset),
                        "ctype": int(info.compress_type),
                    }
                )
            elif fn.endswith(".npz"):
                npz_count += 1
    meta_entries.sort(key=lambda e: e["fn"])
    return {
        "path": rel_path,
        "size": int(stream.size),
        "npz_count": npz_count,
        "metas": meta_entries,
    }


def _decompress_zip_entry(raw_comp: bytes, compress_type: int) -> bytes:
    if compress_type == zipfile.ZIP_STORED:
        return raw_comp
    if compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw_comp, -15)
    raise ValueError(f"Unsupported ZIP compression method: {compress_type}")


def fetch_metas_from_remote_zip(
    repo: str,
    rev: str,
    rel_path: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    timeout: int = 30,
    coalesce_gap_bytes: int = 262144,
    max_chunk_bytes: int = 8 * 1024 * 1024,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Fetch and parse selected ``*_meta.json`` entries via coalesced HTTP Range requests."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(rel_path, safe='/')}"
    ordered = sorted(entries, key=lambda e: int(e["hoff"]))
    groups: List[List[Any]] = []
    for e in ordered:
        hoff = int(e["hoff"])
        csz = int(e["csz"])
        fn_bytes = len(str(e["fn"]).encode("utf-8"))
        est_end = hoff + 30 + fn_bytes + 512 + csz
        if (
            groups
            and hoff <= groups[-1][1] + coalesce_gap_bytes
            and (max(groups[-1][1], est_end) - groups[-1][0]) <= max_chunk_bytes
        ):
            groups[-1][1] = max(groups[-1][1], est_end)
            groups[-1][2].append(e)
        else:
            groups.append([hoff, est_end, [e]])

    extracted: List[Tuple[str, Dict[str, Any]]] = []
    for rstart, rend, grp in groups:
        status, _, buf = http_get_with_retry(
            url,
            headers={"Range": f"bytes={rstart}-{rend}"},
            timeout=timeout,
        )
        base_off = 0 if status == 200 else rstart
        for e in grp:
            hoff = int(e["hoff"])
            csz = int(e["csz"])
            ctype = int(e["ctype"])
            rel = hoff - base_off
            raw_json: Optional[bytes] = None
            if 0 <= rel and rel + 30 <= len(buf) and buf[rel : rel + 4] == b"PK\x03\x04":
                fn_len, ex_len = struct.unpack_from("<HH", buf, rel + 26)
                dstart = rel + 30 + fn_len + ex_len
                if dstart + csz <= len(buf):
                    raw_json = _decompress_zip_entry(buf[dstart : dstart + csz], ctype)

            if raw_json is None:
                # Exact fallback fetch for unusual local header sizes
                _, _, hdr_buf = http_get_with_retry(
                    url,
                    headers={"Range": f"bytes={hoff}-{hoff + 29}"},
                    timeout=timeout,
                )
                if hdr_buf[:4] != b"PK\x03\x04":
                    raise RuntimeError(f"Invalid ZIP local header in {rel_path} at {hoff}")
                fn_len, ex_len = struct.unpack_from("<HH", hdr_buf, 26)
                dstart = hoff + 30 + fn_len + ex_len
                _, _, comp_buf = http_get_with_retry(
                    url,
                    headers={"Range": f"bytes={dstart}-{dstart + csz - 1}"},
                    timeout=timeout,
                )
                raw_json = _decompress_zip_entry(comp_buf[:csz], ctype)

            meta = json.loads(raw_json.decode("utf-8"))
            cache_key = f"{int(e['crc']):08x}_{int(e['fsz'])}"
            extracted.append((cache_key, extract_compact_episode_meta(meta)))

    return extracted


# ---------------------------------------------------------------------------
# Compact Metadata Extraction (Sensor-Name Indexed, Never Array Position)
# ---------------------------------------------------------------------------


def normalize_product_id(raw: Optional[str]) -> str:
    s = slugify(raw or "")
    aliases = {
        "soft_bun": "soft_bun",
        "fresh_soft_bun": "soft_bun",
        "stale_soft_bun": "soft_bun",
        "brioche_bun": "soft_bun",
        "croissant": "croissant",
        "flaky_croissant": "croissant",
        "white_sandwich_bread": "white_sandwich_bread",
        "white_bread": "white_sandwich_bread",
        "sandwich_bread": "white_sandwich_bread",
    }
    return aliases.get(s, s)


def normalize_freshness(raw: Optional[str]) -> str:
    s = slugify(raw or "")
    if s in ("verified_fresh", "fresh"):
        return "verified_fresh"
    if s in ("verified_stale", "stale", "aged", "verified_aged"):
        return "verified_stale"
    return s


NEGATIVE_SURFACE_ALIASES: Dict[str, str] = {
    "empty_pinch": "empty_pinch",
    "air_pinch": "empty_pinch",
    "no_object": "empty_pinch",
    "blank_pinch": "empty_pinch",
    "empty_hand": "empty_pinch",
    "wooden_table": "wooden_table",
    "wood_table": "wooden_table",
    "table": "wooden_table",
    "table_top": "wooden_table",
    "wood_block": "wooden_table",
    "wood": "wooden_table",
    "plastic_bottle": "plastic_bottle",
    "water_bottle": "plastic_bottle",
    "pet_bottle": "plastic_bottle",
    "bottle": "plastic_bottle",
    "metal_spoon": "metal_spoon",
    "steel_spoon": "metal_spoon",
    "spoon": "metal_spoon",
    "metal": "metal_spoon",
    "folded_towel": "folded_towel",
    "towel": "folded_towel",
    "fabric": "folded_towel",
    "cloth": "folded_towel",
    "rag": "folded_towel",
    "kitchen_sponge": "kitchen_sponge",
    "sponge": "kitchen_sponge",
    "dish_sponge": "kitchen_sponge",
    "tissue_paper": "tissue_paper",
    "tissue": "tissue_paper",
    "napkin": "tissue_paper",
    "paper_towel": "tissue_paper",
    "rubber_silicone": "rubber_silicone",
    "silicone": "rubber_silicone",
    "rubber": "rubber_silicone",
    "eraser": "rubber_silicone",
    "foam": "foam",
    "fake_foam": "foam",
    "packaging_foam": "foam",
    "eva_foam": "foam",
    "styrofoam": "foam",
    "empty_paper_bag": "empty_paper_bag",
    "paper_bag_empty": "empty_paper_bag",
    "empty_bag": "empty_paper_bag",
    "paper_bag": "empty_paper_bag",
}


def classify_negative_label(
    negative_label: Optional[str],
    surface: Optional[str] = None,
) -> Optional[str]:
    """Map an explicit ``negative|<surface>`` label or surface token to a canonical Check-12 category."""
    for raw in (negative_label, surface):
        s = str(raw or "").strip().lower()
        if not s:
            continue
        if s.startswith("negative|"):
            s = s[len("negative|") :].strip()
        slug = slugify(s)
        if slug in NEGATIVE_SURFACE_ALIASES:
            return NEGATIVE_SURFACE_ALIASES[slug]
        cat = classify_negative_category([slug])
        if cat:
            return cat
    return None


def classify_negative_category(text_candidates: Sequence[str]) -> Optional[str]:
    joined = " ".join(slugify(t) for t in text_candidates if t)
    if not joined:
        return None
    for category, tokens in NEGATIVE_CATEGORY_PATTERNS:
        for tok in tokens:
            if tok in joined:
                return category
    return None


def extract_bakery_name(meta: Mapping[str, Any]) -> Optional[str]:
    """Return observed bakery/brand/vendor name if genuinely populated, else None.

    Never invents bakery names and ignores constant placeholder values like ``bakery_line_a``.
    """
    direct_keys = (
        "bakery",
        "bakery_name",
        "bakery_id",
        "brand",
        "brand_name",
        "vendor",
        "supplier",
        "shop_name",
        "source_bakery",
        "product_source",
    )
    for key in direct_keys:
        val = meta.get(key)
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned and cleaned.lower() not in PLACEHOLDER_BAKERY_VALUES:
                return cleaned
    # Check physical_properties dict if present
    props = meta.get("physical_properties")
    if isinstance(props, Mapping):
        for key in direct_keys:
            val = props.get(key)
            if isinstance(val, str):
                cleaned = val.strip()
                if cleaned and cleaned.lower() not in PLACEHOLDER_BAKERY_VALUES:
                    return cleaned
    # Check site_id only if it is NOT a known placeholder
    site_val = meta.get("site_id")
    if isinstance(site_val, str):
        cleaned = site_val.strip()
        if cleaned and cleaned.lower() not in PLACEHOLDER_BAKERY_VALUES:
            return cleaned
    return None


def extract_compact_episode_meta(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract a deterministic, compact summary dict from a full episode ``_meta.json``.

    All per-finger signals are indexed strictly by sensor NAME (never array index).
    """
    prod_raw = (
        meta.get("product_identity")
        or meta.get("product_id")
        or (meta.get("worker_collection_record") or {}).get("product_identity")
        or ""
    )
    gt_raw = (
        meta.get("freshness")
        or meta.get("ground_truth_label")
        or meta.get("verified_condition")
        or meta.get("object_label")
        or ""
    )
    product_id = normalize_product_id(str(prod_raw))
    freshness = normalize_freshness(str(gt_raw))
    if product_id and freshness in ("verified_fresh", "verified_stale"):
        canonical_class = f"{product_id}|{freshness}"
    else:
        canonical_class = f"{product_id or 'unknown'}|{freshness or 'unknown'}"

    # Negative-control detection on explicit negative_label/surface plus shift metadata
    negative_label = str(meta.get("negative_label") or "").strip()
    surface_raw = str(meta.get("surface") or "").strip()
    neg_rec_id = str(meta.get("negative_recording_id") or "").strip()
    is_negative_control = bool(
        meta.get("is_negative_control")
        or negative_label
        or neg_rec_id.startswith("NEG-")
        or str(meta.get("episode_id") or "").startswith("NEG-")
    )
    neg_cat = classify_negative_label(negative_label, surface_raw) or classify_negative_category(
        [
            negative_label,
            surface_raw,
            neg_rec_id,
            str(meta.get("product_identity") or ""),
            str(meta.get("product_id") or ""),
            str(meta.get("object_label") or ""),
            str(meta.get("ground_truth_label") or ""),
            str(meta.get("notes") or ""),
            str(meta.get("batch_id") or ""),
        ]
    )

    # QC status & diagnostics
    dqs = meta.get("data_quality_status")
    if isinstance(dqs, Mapping):
        qc_status = str(
            dqs.get("status") or meta.get("qc_status") or meta.get("trust_tier") or "UNKNOWN"
        ).upper()
        reason_codes = sorted(
            {str(r) for r in (dqs.get("reason_codes") or meta.get("qc_reason_codes") or []) if r}
        )
        retention_bucket = str(dqs.get("retention_bucket") or "")
        training_eligible = bool(dqs.get("training_eligible", qc_status in ("GOLD", "SILVER")))
        diag = dqs.get("diagnostics") if isinstance(dqs.get("diagnostics"), Mapping) else {}
    else:
        qc_status = str(dqs or meta.get("qc_status") or meta.get("trust_tier") or "UNKNOWN").upper()
        reason_codes = sorted({str(r) for r in (meta.get("qc_reason_codes") or []) if r})
        retention_bucket = str(meta.get("retention_bucket") or "")
        training_eligible = bool(meta.get("training_eligible", qc_status in ("GOLD", "SILVER")))
        diag = {}

    # Sensor names (never rely on index externally)
    fcfg = meta.get("finger_configuration") if isinstance(meta.get("finger_configuration"), Mapping) else {}
    raw_fnames = meta.get("finger_names") or fcfg.get("finger_names") or []
    finger_names = [str(f).strip() for f in raw_fnames if str(f).strip()]
    raw_cfg_fnames = fcfg.get("finger_names") or raw_fnames
    configured_finger_names = [str(f).strip() for f in raw_cfg_fnames if str(f).strip()]

    health = (
        meta.get("calibration_and_sensor_health")
        if isinstance(meta.get("calibration_and_sensor_health"), Mapping)
        else {}
    )
    dead_flags_raw = health.get("dead_finger_flags") if isinstance(health.get("dead_finger_flags"), Mapping) else {}
    dead_finger_flags = {str(k): bool(v) for k, v in dead_flags_raw.items()}
    cal_valid = health.get("calibration_valid")
    tare_offset = health.get("tare_offset")
    tare_present = bool(isinstance(tare_offset, Mapping) and len(tare_offset) > 0)
    sensor_faults = [str(x) for x in (health.get("sensor_faults") or []) if x]

    # Per-finger peak Fz from quality/derived_features (already keyed by sensor name)
    qual = meta.get("quality") if isinstance(meta.get("quality"), Mapping) else {}
    deriv = meta.get("derived_features") if isinstance(meta.get("derived_features"), Mapping) else {}
    pf_peak_src = qual.get("per_finger_peak_fz_n") or deriv.get("per_finger_peak_fz_n") or {}
    per_finger_peak_fz: Dict[str, float] = {}
    if isinstance(pf_peak_src, Mapping):
        for fname, val in pf_peak_src.items():
            try:
                fval = float(val)
                if math.isfinite(fval):
                    per_finger_peak_fz[str(fname)] = round(fval, 4)
            except (TypeError, ValueError):
                pass

    # Compute per-finger & episode baseline/tail wrench summaries keyed strictly by sensor name
    per_finger_min_fz: Dict[str, float] = {}
    per_finger_unloaded_shear_max: Dict[str, float] = {}
    ep_min_max_fz: Optional[float] = None
    ep_tail_max_fz: Optional[float] = None
    ep_has_negative_fz = False
    cw = meta.get("calibrated_wrench_n")
    wrench_frames = 0
    if isinstance(cw, list) and cw and finger_names:
        wrench_frames = len(cw)
        n_f = len(finger_names)
        frame_max_fzs: List[float] = []
        f_peaks: Dict[str, float] = {fn: 0.0 for fn in finger_names}
        f_mins: Dict[str, float] = {fn: float("inf") for fn in finger_names}
        f_unloaded_shear: Dict[str, float] = {}
        for fr in cw:
            if not isinstance(fr, list):
                continue
            lim = min(n_f, len(fr))
            if lim <= 0:
                continue
            row_max = -1e9
            for fi in range(lim):
                vec = fr[fi]
                if not isinstance(vec, (list, tuple)) or len(vec) < 3:
                    continue
                fx, fy, fz = float(vec[0]), float(vec[1]), float(vec[2])
                if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                    continue
                fname = finger_names[fi]
                if fz < -0.25:
                    ep_has_negative_fz = True
                if fz > row_max:
                    row_max = fz
                if abs(fz) > f_peaks[fname]:
                    f_peaks[fname] = abs(fz)
                if fz < f_mins[fname]:
                    f_mins[fname] = fz
                if abs(fz) <= 0.05:
                    shear = math.hypot(fx, fy)
                    prev = f_unloaded_shear.get(fname, 0.0)
                    if shear > prev:
                        f_unloaded_shear[fname] = shear
            if row_max > -1e8:
                frame_max_fzs.append(row_max)

        if frame_max_fzs:
            ep_min_max_fz = round(min(frame_max_fzs), 4)
            tail_k = frame_max_fzs[-min(3, len(frame_max_fzs)) :]
            ep_tail_max_fz = round(sum(tail_k) / len(tail_k), 4)
        for fname in finger_names:
            if fname not in per_finger_peak_fz:
                per_finger_peak_fz[fname] = round(f_peaks[fname], 4)
            if f_mins[fname] < float("inf"):
                per_finger_min_fz[fname] = round(f_mins[fname], 4)
            if fname in f_unloaded_shear:
                per_finger_unloaded_shear_max[fname] = round(f_unloaded_shear[fname], 4)

    raw_meas = (
        meta.get("raw_tactile_measurements")
        if isinstance(meta.get("raw_tactile_measurements"), Mapping)
        else {}
    )
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}
    raw_sha = str(
        meta.get("raw_tactile_sha256")
        or prov.get("raw_tactile_sha256")
        or meta.get("content_sha256")
        or raw_meas.get("content_sha256")
        or diag.get("content_sha256")
        or ""
    ).strip()

    def _opt_float(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            fval = float(val)
            if not math.isfinite(fval):
                return None
            return round(fval, 4)
        except (TypeError, ValueError):
            return None

    return {
        "episode_id": str(meta.get("episode_id") or neg_rec_id or "").strip(),
        "original_recording_id": str(meta.get("original_recording_id") or neg_rec_id or "").strip(),
        "raw_tactile_sha256": raw_sha,
        "timestamp": str(
            meta.get("timestamp") or meta.get("recorded_at_utc") or meta.get("captured_at") or ""
        ).strip(),
        "session_id": str(meta.get("session_id") or "").strip(),
        "device_id": str(
            meta.get("device_id") or meta.get("glove_id") or meta.get("worker_id") or ""
        ).strip(),
        "operator_id": str(meta.get("operator_id") or "").strip(),
        "product_id": product_id,
        "freshness": freshness,
        "ground_truth_label": str(meta.get("ground_truth_label") or "").strip(),
        "object_label": str(meta.get("object_label") or "").strip(),
        "canonical_class": canonical_class,
        "negative_label": negative_label,
        "surface": surface_raw,
        "is_negative_control": is_negative_control,
        "negative_category": neg_cat,
        "batch_id": str(meta.get("batch_id") or "").strip(),
        "physical_specimen_id": str(
            meta.get("physical_specimen_id")
            or meta.get("specimen_id")
            or meta.get("sample_id")
            or ""
        ).strip(),
        "site_id": str(meta.get("site_id") or "").strip(),
        "bakery": extract_bakery_name(meta),
        "notes": str(meta.get("notes") or "").strip(),
        "label_source": str(
            meta.get("label_source") or meta.get("ground_truth_source") or ""
        ).strip(),
        "qc_status": qc_status,
        "reason_codes": reason_codes,
        "retention_bucket": retention_bucket,
        "training_eligible": training_eligible,
        "n_frames": int(diag.get("n_frames") or meta.get("n_frames") or wrench_frames or 0),
        "contact_duration_s": _opt_float(
            diag.get("contact_duration_s")
            if diag.get("contact_duration_s") is not None
            else meta.get("duration_s")
        ),
        "peak_fz_n": _opt_float(
            diag.get("peak_fz_n") if diag.get("peak_fz_n") is not None else qual.get("peak_fz_n")
        ),
        "tail_fz_n": _opt_float(diag.get("tail_fz_n")),
        "baseline_offset_n": _opt_float(diag.get("baseline_offset_n")),
        "active_taxels_peak": int(diag.get("active_taxels_peak") or 0),
        "saturated_frame_frac": _opt_float(diag.get("saturated_frame_frac")),
        "missing_frame_frac": _opt_float(diag.get("missing_frame_frac")),
        "max_sampling_gap_s": _opt_float(diag.get("max_sampling_gap_s")),
        "finger_names": finger_names,
        "configured_finger_names": configured_finger_names,
        "dead_finger_flags": dead_finger_flags,
        "calibration_id": str(
            health.get("calibration_id")
            or meta.get("calibration_id")
            or meta.get("calibration_version")
            or ""
        ).strip(),
        "calibration_valid": True if cal_valid is None else bool(cal_valid),
        "tare_offset_present": tare_present,
        "sensor_faults": sensor_faults,
        "per_finger_peak_fz_n": per_finger_peak_fz,
        "per_finger_min_fz_n": per_finger_min_fz,
        "per_finger_unloaded_shear_max_n": per_finger_unloaded_shear_max,
        "ep_min_max_fz_n": ep_min_max_fz,
        "ep_tail_max_fz_n": ep_tail_max_fz,
        "ep_has_negative_fz": ep_has_negative_fz,
    }


# ---------------------------------------------------------------------------
# Targets Loading
# ---------------------------------------------------------------------------


def load_targets(targets_arg: str) -> Dict[str, Any]:
    """Load collection targets from a JSON/MD file or directory, else YC Section 3 defaults."""
    base = json.loads(json.dumps(DEFAULT_YC_TARGETS))
    p = Path(targets_arg)

    candidates: List[Path] = []
    if p.is_file():
        candidates = [p]
    elif p.is_dir():
        json_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".json" and "target" in f.name.lower())
        md_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".md" and "target" in f.name.lower())
        candidates = json_files + md_files

    for cand in candidates:
        if cand.suffix.lower() == ".json":
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                parsed = _parse_targets_json(raw, base)
                if parsed is not None:
                    parsed["source_label"] = f"targets file: {cand}"
                    parsed["source_path"] = str(cand)
                    return parsed
            except Exception:
                continue
        elif cand.suffix.lower() == ".md":
            try:
                text = cand.read_text(encoding="utf-8")
                parsed = _parse_targets_markdown(text, base)
                if parsed is not None:
                    parsed["source_label"] = f"targets markdown: {cand}"
                    parsed["source_path"] = str(cand)
                    return parsed
            except Exception:
                continue

    base["source_label"] = f"built-in YC Section 3 defaults (no targets file found at {targets_arg})"
    base["source_path"] = None
    return base


def _parse_targets_json(raw: Any, base: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return None
    out = json.loads(json.dumps(base))
    matched = False
    # Accept either class_specimen_targets, classes, or top-level class keys
    cls_src = (
        raw.get("class_specimen_targets")
        or raw.get("classes")
        or raw.get("specimens_per_class")
        or raw
    )
    if isinstance(cls_src, Mapping):
        for k, v in cls_src.items():
            if k in out["class_specimen_targets"] and isinstance(v, (int, float)) and v > 0:
                out["class_specimen_targets"][k] = int(v)
                matched = True
            elif isinstance(v, Mapping) and k in out["class_specimen_targets"]:
                for subk in ("specimens", "target_specimens", "target"):
                    if isinstance(v.get(subk), (int, float)) and v[subk] > 0:
                        out["class_specimen_targets"][k] = int(v[subk])
                        matched = True
    neg_src = raw.get("negative_control_targets") or raw.get("negatives")
    if isinstance(neg_src, Mapping):
        for k, v in neg_src.items():
            kn = slugify(str(k))
            if kn in out["negative_control_targets"] and isinstance(v, (int, float)) and v >= 0:
                out["negative_control_targets"][kn] = int(v)
                matched = True
    if isinstance(raw.get("min_sources_per_product"), (int, float)):
        out["min_sources_per_product"] = int(raw["min_sources_per_product"])
        matched = True
    if isinstance(raw.get("min_batches_per_class"), (int, float)):
        out["min_batches_per_class"] = int(raw["min_batches_per_class"])
        matched = True
    return out if matched else None


def _parse_targets_markdown(text: str, base: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    out = json.loads(json.dumps(base))
    matched = False
    patterns = {
        "soft_bun|verified_fresh": re.compile(r"(\d+)\s+(?:independent\s+)?fresh\s+soft\s+bun", re.IGNORECASE),
        "soft_bun|verified_stale": re.compile(r"(\d+)\s+(?:independent\s+)?(?:aged|stale)\s+soft\s+bun", re.IGNORECASE),
        "croissant|verified_fresh": re.compile(r"(\d+)\s+(?:independent\s+)?fresh\s+croissant", re.IGNORECASE),
        "croissant|verified_stale": re.compile(r"(\d+)\s+(?:independent\s+)?(?:aged|stale)\s+croissant", re.IGNORECASE),
        "white_sandwich_bread|verified_fresh": re.compile(r"(\d+)\s+(?:independent\s+)?fresh\s+white(?:\s+sandwich)?\s+bread", re.IGNORECASE),
        "white_sandwich_bread|verified_stale": re.compile(r"(\d+)\s+(?:independent\s+)?(?:aged|stale)\s+white(?:\s+sandwich)?\s+bread", re.IGNORECASE),
    }
    for cls, pat in patterns.items():
        m = pat.search(text)
        if m:
            out["class_specimen_targets"][cls] = int(m.group(1))
            matched = True
    return out if matched else None


# ---------------------------------------------------------------------------
# Dataset Ingestion (Cached CDs + Deduplicated Compact Metas + Legacy JSONLs)
# ---------------------------------------------------------------------------


def parse_shift_path(rel_path: str) -> Tuple[str, str]:
    """Return ``(shift_date, glove_id)`` from ``shifts/<date>/<date>_<glove>[_<hash>].zip``."""
    m = _SHIFT_PATH_RE.match(rel_path)
    if m:
        return m.group(1), m.group(2)
    parts = rel_path.split("/")
    date_part = parts[1] if len(parts) >= 2 else "unknown"
    stem = Path(rel_path).stem
    return date_part, stem


def parse_negative_path(rel_path: str) -> Tuple[str, str]:
    """Return ``(neg_date, archive_stem)`` from ``negatives/<date>/<name>[_<hash>].zip``."""
    m = _NEGATIVE_PATH_RE.match(rel_path)
    if m:
        return m.group(1), m.group(2)
    parts = rel_path.split("/")
    date_part = parts[1] if len(parts) >= 2 else "unknown"
    stem = Path(rel_path).stem
    return date_part, stem


def _populated_field_score(rec: Mapping[str, Any]) -> int:
    """Count populated semantic metadata fields for deterministic dedup tie-breaking."""
    score = 0
    for key in (
        "episode_id",
        "original_recording_id",
        "timestamp",
        "session_id",
        "device_id",
        "operator_id",
        "product_id",
        "freshness",
        "batch_id",
        "physical_specimen_id",
        "bakery",
        "notes",
        "label_source",
        "calibration_id",
        "negative_label",
        "negative_category",
    ):
        val = rec.get(key)
        if val not in (None, "", "unknown"):
            score += 1
    if str(rec.get("qc_status") or "").upper() not in ("", "UNKNOWN"):
        score += 1
    for key in ("finger_names", "configured_finger_names", "per_finger_peak_fz_n"):
        if rec.get(key):
            score += 1
    return score


def _canonical_episode_rank(rec: Mapping[str, Any]) -> Tuple[str, int, str, str, str]:
    """Deterministic preference key: latest archive path, then more populated fields."""
    archives = rec.get("archives") or []
    latest_archive = max(archives) if archives else str(rec.get("first_archive") or "")
    return (
        latest_archive,
        _populated_field_score(rec),
        str(rec.get("timestamp") or ""),
        str(rec.get("first_member") or ""),
        str(rec.get("cache_key") or ""),
    )


def _assemble_deduplicated_episodes(
    archive_occurrences: Sequence[Mapping[str, Any]],
    compact_cache: Mapping[str, Mapping[str, Any]],
    path_parser: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Dict[str, str]]]]:
    """Build unique meta records, deduplicated episodes, and SHA occurrence audit map."""
    episodes_by_sha: Dict[str, Dict[str, Any]] = {}
    rank_by_sha: Dict[str, Tuple[str, int, str, str, str]] = {}
    sha_occurrences: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    meta_key_archives: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for occ in archive_occurrences:
        meta_key_archives[str(occ["cache_key"])].append((str(occ["archive"]), str(occ["member"])))

    unique_meta_records: List[Dict[str, Any]] = []
    for ckey in sorted(meta_key_archives.keys()):
        meta = compact_cache[ckey]
        archives_list = sorted(meta_key_archives[ckey])
        first_archive, first_member = archives_list[0]
        latest_archive = archives_list[-1][0]
        shift_date, path_glove = path_parser(latest_archive)
        member_parts = first_member.split("/")
        finger_dir = member_parts[0] if len(member_parts) > 1 else ""

        rec = dict(meta)
        rec["cache_key"] = ckey
        rec["first_archive"] = first_archive
        rec["first_member"] = first_member
        rec["latest_archive"] = latest_archive
        rec["archive_count"] = len(archives_list)
        rec["archives"] = sorted({a for a, _ in archives_list})
        rec["shift_date"] = shift_date
        rec["finger_dir"] = finger_dir
        if not rec.get("device_id"):
            rec["device_id"] = path_glove
        if not rec.get("session_id"):
            rec["session_id"] = f"{shift_date.replace('-', '')}_{rec['device_id']}"
        unique_meta_records.append(rec)

        dedup_key = rec["raw_tactile_sha256"] or f"nocontent:{ckey}"
        sha_occurrences[dedup_key].append(
            {
                "cache_key": ckey,
                "archive": latest_archive,
                "member": first_member,
                "session_id": rec["session_id"],
                "episode_id": rec["episode_id"],
                "timestamp": rec["timestamp"],
                "batch_id": rec["batch_id"],
                "physical_specimen_id": rec["physical_specimen_id"],
                "canonical_class": rec["canonical_class"],
            }
        )
        rec_rank = _canonical_episode_rank(rec)
        if dedup_key not in episodes_by_sha:
            episodes_by_sha[dedup_key] = dict(rec)
            rank_by_sha[dedup_key] = rec_rank
        else:
            existing = episodes_by_sha[dedup_key]
            combined_count = int(existing["archive_count"]) + int(rec["archive_count"])
            combined_archives = sorted(set(existing["archives"]) | set(rec["archives"]))
            if rec_rank > rank_by_sha[dedup_key]:
                winner = dict(rec)
                rank_by_sha[dedup_key] = rec_rank
            else:
                winner = existing
            winner["archive_count"] = combined_count
            winner["archives"] = combined_archives
            winner["latest_archive"] = combined_archives[-1] if combined_archives else winner.get("latest_archive", "")
            episodes_by_sha[dedup_key] = winner

    unique_episodes = sorted(
        episodes_by_sha.values(),
        key=lambda r: (
            r.get("timestamp") or "",
            r.get("session_id") or "",
            r.get("finger_dir") or "",
            r.get("episode_id") or "",
            r.get("raw_tactile_sha256") or r.get("cache_key") or "",
        ),
    )
    return unique_meta_records, unique_episodes, dict(sha_occurrences)


def load_dataset_snapshot(
    repo: str,
    rev_info: Mapping[str, Any],
    cache_dir: Path,
    *,
    workers: int = 12,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Load all shift-archive, isolated negative-archive, and legacy JSONL metadata with local caching."""
    rev = str(rev_info["sha"])
    rev_is_immutable = is_commit_sha40(rev)
    siblings = list(rev_info["siblings"])
    rev_dir: Optional[Path] = (cache_dir / "revisions" / rev.lower()) if rev_is_immutable else None
    if rev_dir is not None:
        rev_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Filter protected paths (never read YC's hard-surface session)
    skipped_protected = [p for p in siblings if is_protected_path(p)]
    allowed_siblings = [p for p in siblings if not is_protected_path(p)]
    shift_zips = sorted(
        p for p in allowed_siblings if p.startswith("shifts/") and p.endswith(".zip")
    )
    negative_zips = sorted(
        p for p in allowed_siblings if p.startswith("negatives/") and p.endswith(".zip")
    )
    all_archive_zips = sorted(set(shift_zips) | set(negative_zips))

    # 1. Central Directory index for this revision (cached atomically ONLY for 40-hex commit SHAs)
    # Also share a cross-revision cache scoped by `repo` for immutable content-hash-suffixed zips
    # (*_<12hex>.zip) so incremental runs only fetch CDs for newly added/base zips.
    cd_cache_path = (rev_dir / "cd_index.json.gz") if rev_dir is not None else None
    immutable_cd_path = cache_dir / "immutable_zip_cd_cache.json.gz"
    existing_cd: Dict[str, Any] = {}
    if cd_cache_path is not None:
        raw_rev_cd = read_json_gz(cd_cache_path)
        if (
            isinstance(raw_rev_cd, dict)
            and raw_rev_cd.get("schema_version") == IMMUTABLE_CD_CACHE_SCHEMA_VERSION
            and raw_rev_cd.get("repo") == repo
            and isinstance(raw_rev_cd.get("entries"), dict)
        ):
            existing_cd = dict(raw_rev_cd["entries"])

    if set(existing_cd.keys()) == set(all_archive_zips):
        cd_index = existing_cd
    else:
        raw_imm = read_json_gz(immutable_cd_path)
        if (
            isinstance(raw_imm, dict)
            and raw_imm.get("schema_version") == IMMUTABLE_CD_CACHE_SCHEMA_VERSION
            and isinstance(raw_imm.get("by_repo"), dict)
        ):
            immutable_cd_by_repo: Dict[str, Dict[str, Any]] = {
                str(k): dict(v) for k, v in raw_imm["by_repo"].items() if isinstance(v, dict)
            }
        else:
            immutable_cd_by_repo = {}
        immutable_cd = immutable_cd_by_repo.setdefault(repo, {})

        new_cd: Dict[str, Any] = {}
        missing_zips: List[str] = []
        for p in all_archive_zips:
            if p in existing_cd:
                new_cd[p] = existing_cd[p]
            elif _IMMUTABLE_SHIFT_ZIP_RE.search(p) and p in immutable_cd:
                new_cd[p] = immutable_cd[p]
            else:
                missing_zips.append(p)
        immutable_dirty = False
        if missing_zips:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = {
                    ex.submit(scan_remote_zip_cd, repo, rev, p, timeout=timeout): p
                    for p in missing_zips
                }
                for fut in concurrent.futures.as_completed(futs):
                    info = fut.result()
                    zp = info["path"]
                    new_cd[zp] = info
                    if _IMMUTABLE_SHIFT_ZIP_RE.search(zp):
                        immutable_cd[zp] = info
                        immutable_dirty = True
        cd_index = {p: new_cd[p] for p in all_archive_zips}
        if cd_cache_path is not None:
            atomic_write_json_gz(
                cd_cache_path,
                {
                    "schema": f"paxini_rev_cd_index_v{IMMUTABLE_CD_CACHE_SCHEMA_VERSION}",
                    "schema_version": IMMUTABLE_CD_CACHE_SCHEMA_VERSION,
                    "repo": repo,
                    "entries": cd_index,
                },
            )
        if immutable_dirty:
            atomic_write_json_gz(
                immutable_cd_path,
                {
                    "schema": f"paxini_immutable_zip_cd_cache_v{IMMUTABLE_CD_CACHE_SCHEMA_VERSION}",
                    "schema_version": IMMUTABLE_CD_CACHE_SCHEMA_VERSION,
                    "by_repo": immutable_cd_by_repo,
                },
            )

    # 2. Global compact metadata cache keyed by (crc32, file_size) with explicit schema version
    compact_cache_path = cache_dir / "compact_metas_cache.json.gz"
    raw_compact = read_json_gz(compact_cache_path)
    if (
        isinstance(raw_compact, dict)
        and raw_compact.get("schema_version") == COMPACT_METAS_CACHE_SCHEMA_VERSION
        and isinstance(raw_compact.get("entries"), dict)
    ):
        compact_cache: Dict[str, Dict[str, Any]] = dict(raw_compact["entries"])
    else:
        compact_cache = {}

    # Build archive occurrences & find uncached unique (crc, fsz) keys across both shifts/ and negatives/
    key_to_zips: Dict[str, List[Tuple[str, Dict[str, Any]]]] = collections.defaultdict(list)
    zip_to_entries: Dict[str, List[Dict[str, Any]]] = {}
    archive_occurrences: List[Dict[str, Any]] = []
    negative_archive_occurrences: List[Dict[str, Any]] = []

    for zip_path in all_archive_zips:
        zinfo = cd_index[zip_path]
        metas = zinfo.get("metas") or []
        is_neg_zip = zip_path.startswith("negatives/")
        filtered_metas = [
            e
            for e in metas
            if (
                Path(str(e["fn"])).name.startswith("NEG-") and str(e["fn"]).endswith("_meta.json")
                if is_neg_zip
                else str(e["fn"]).endswith("_meta.json") and not str(e["fn"]).endswith("shift_meta.json")
            )
        ]
        zip_to_entries[zip_path] = filtered_metas
        target_occ = negative_archive_occurrences if is_neg_zip else archive_occurrences
        for e in filtered_metas:
            ckey = f"{int(e['crc']):08x}_{int(e['fsz'])}"
            target_occ.append(
                {
                    "archive": zip_path,
                    "member": str(e["fn"]),
                    "cache_key": ckey,
                }
            )
            if ckey not in compact_cache:
                key_to_zips[ckey].append((zip_path, e))

    # Deterministic greedy set cover for any uncached metadata entries
    if key_to_zips:
        uncovered: Set[str] = set(key_to_zips.keys())
        chosen: Dict[str, List[Dict[str, Any]]] = {}
        while uncovered:
            counts: Dict[str, int] = collections.Counter()
            for k in uncovered:
                for zp, _ in key_to_zips[k]:
                    counts[zp] += 1
            best_zip = min(counts.keys(), key=lambda p: (-counts[p], p))
            picked: List[Dict[str, Any]] = []
            seen_in_pick: Set[str] = set()
            for e in zip_to_entries[best_zip]:
                k = f"{int(e['crc']):08x}_{int(e['fsz'])}"
                if k in uncovered and k not in seen_in_pick:
                    picked.append(e)
                    seen_in_pick.add(k)
                    uncovered.remove(k)
            chosen[best_zip] = picked

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(chosen)))) as ex:
            futs = [
                ex.submit(fetch_metas_from_remote_zip, repo, rev, zp, entries, timeout=timeout)
                for zp, entries in sorted(chosen.items())
            ]
            for fut in concurrent.futures.as_completed(futs):
                for ckey, compact in fut.result():
                    compact_cache[ckey] = compact

        atomic_write_json_gz(
            compact_cache_path,
            {
                "schema": f"paxini_compact_metas_cache_v{COMPACT_METAS_CACHE_SCHEMA_VERSION}",
                "schema_version": COMPACT_METAS_CACHE_SCHEMA_VERSION,
                "entries": compact_cache,
            },
        )

    # 3. Assemble deduplicated unique shift episodes (strictly isolated from negatives/)
    unique_meta_records, unique_episodes, sha_occurrences = _assemble_deduplicated_episodes(
        archive_occurrences, compact_cache, parse_shift_path
    )
    # Separately assemble deduplicated isolated negative-control episodes from negatives/<date>/*.zip
    _, negative_episodes, _ = _assemble_deduplicated_episodes(
        negative_archive_occurrences, compact_cache, parse_negative_path
    )

    # 4. Legacy baseline JSONLs (data/train.jsonl, data/test.jsonl) for negative-control & context counts
    legacy_rows: List[Dict[str, Any]] = []
    for jp in ("data/train.jsonl", "data/test.jsonl"):
        if jp not in allowed_siblings:
            continue
        if rev_dir is not None:
            local_jp = rev_dir / jp.replace("/", "_")
            if not local_jp.exists():
                url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{jp}"
                _, _, body = http_get_with_retry(url, timeout=timeout)
                atomic_write_bytes(local_jp, body)
            raw_text = local_jp.read_text(encoding="utf-8")
        else:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{jp}"
            _, _, body = http_get_with_retry(url, timeout=timeout)
            raw_text = body.decode("utf-8")
        split_name = "train" if "train" in jp else "test"
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            lbl = str(obj.get("object_label") or "").strip()
            legacy_rows.append(
                {
                    "split": split_name,
                    "episode_id": str(obj.get("episode_id") or ""),
                    "object_label": lbl,
                    "sample_id": str(obj.get("sample_id") or ""),
                    "trust_tier": str(obj.get("trust_tier") or "GOLD"),
                    "negative_category": classify_negative_category([lbl]),
                }
            )

    return {
        "revision": rev,
        "last_modified": rev_info.get("lastModified", ""),
        "resolved_via": rev_info.get("resolved_via", "hf_api"),
        "all_files": allowed_siblings,
        "skipped_protected_files": skipped_protected,
        "shift_zips": shift_zips,
        "negative_zips": negative_zips,
        "archive_occurrences": archive_occurrences,
        "unique_meta_records": unique_meta_records,
        "unique_episodes": unique_episodes,
        "negative_episodes": negative_episodes,
        "sha_occurrences": sha_occurrences,
        "legacy_rows": legacy_rows,
    }


# ---------------------------------------------------------------------------
# Pure Deterministic Metric Functions (Checks 1 through 13)
# ---------------------------------------------------------------------------


def _cramers_v_and_nmi(table: Mapping[str, Mapping[str, int]]) -> Tuple[float, float]:
    """Compute Cramér's V and Normalized Mutual Information for a 2D contingency table."""
    rows = sorted(table.keys())
    cols = sorted({c for r in rows for c in table[r].keys()})
    if len(rows) < 2 or len(cols) < 2:
        return 0.0, 0.0
    row_totals = {r: sum(table[r].values()) for r in rows}
    col_totals = {c: sum(table[r].get(c, 0) for r in rows) for c in cols}
    n = sum(row_totals.values())
    if n <= 0:
        return 0.0, 0.0

    chi2 = 0.0
    mi = 0.0
    for r in rows:
        for c in cols:
            obs = table[r].get(c, 0)
            exp = (row_totals[r] * col_totals[c]) / n
            if exp > 0:
                chi2 += ((obs - exp) ** 2) / exp
            if obs > 0:
                p_rc = obs / n
                p_r = row_totals[r] / n
                p_c = col_totals[c] / n
                mi += p_rc * math.log(p_rc / (p_r * p_c))

    min_dim = min(len(rows) - 1, len(cols) - 1)
    cramers_v = math.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0

    h_r = -sum((rt / n) * math.log(rt / n) for rt in row_totals.values() if rt > 0)
    h_c = -sum((ct / n) * math.log(ct / n) for ct in col_totals.values() if ct > 0)
    denom = math.sqrt(h_r * h_c)
    nmi = (mi / denom) if denom > 0 else 0.0
    return round(min(1.0, max(0.0, cramers_v)), 4), round(min(1.0, max(0.0, nmi)), 4)


def compute_specimen_metrics(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 1: Unique physical specimens with per-pinch auto-increment detection."""
    by_batch: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        by_batch[str(ep.get("batch_id") or "UNASSIGNED")].append(ep)

    batch_details: Dict[str, Dict[str, Any]] = {}
    class_summary: Dict[str, Dict[str, Any]] = {
        cls: {
            "raw_specimen_ids_all": 0,
            "raw_specimen_ids_gold": 0,
            "trusted_physical_specimens": 0,
            "conservative_physical_specimens": 0,
            "pause_cluster_60s_estimate": 0,
            "pause_cluster_300s_estimate": 0,
            "auto_increment_batches": 0,
            "trusted_batches": 0,
            "is_estimate": False,
        }
        for cls in CANONICAL_SIX_CLASSES
    }

    raw_specs_all_global: Set[str] = set()
    raw_specs_gold_global: Set[str] = set()
    auto_inc_batches: List[str] = []

    for batch_id in sorted(by_batch.keys()):
        eps = sorted(by_batch[batch_id], key=lambda e: str(e.get("timestamp") or ""))
        classes_in_batch = collections.Counter(str(e.get("canonical_class") or "") for e in eps)
        dom_class = classes_in_batch.most_common(1)[0][0] if classes_in_batch else "unknown"

        specs_all = {str(e.get("physical_specimen_id") or "") for e in eps if e.get("physical_specimen_id")}
        gold_eps = [e for e in eps if str(e.get("qc_status") or "").upper() == "GOLD"]
        specs_gold = {
            str(e.get("physical_specimen_id") or "")
            for e in gold_eps
            if e.get("physical_specimen_id")
        }
        raw_specs_all_global.update(specs_all)
        raw_specs_gold_global.update(specs_gold)

        # Ratio of GOLD episodes per unique GOLD specimen ID
        gold_per_spec = (len(gold_eps) / len(specs_gold)) if specs_gold else 0.0
        all_per_spec = (len(eps) / len(specs_all)) if specs_all else 0.0

        # Check sequential -S0001 suffix fraction
        suffix_hits = sum(1 for sp in specs_all if _SPECIMEN_SUFFIX_RE.search(sp))
        suffix_frac = (suffix_hits / len(specs_all)) if specs_all else 0.0

        # Median time gap between distinct specimen IDs' first timestamps (within same device)
        first_ts_by_dev_spec: Dict[Tuple[str, str], datetime] = {}
        for e in eps:
            dt = safe_parse_iso(e.get("timestamp"))
            sp = str(e.get("physical_specimen_id") or "")
            dev = str(e.get("device_id") or "")
            if dt and sp:
                k = (dev, sp)
                if k not in first_ts_by_dev_spec or dt < first_ts_by_dev_spec[k]:
                    first_ts_by_dev_spec[k] = dt

        inter_spec_gaps: List[float] = []
        by_dev_times: Dict[str, List[datetime]] = collections.defaultdict(list)
        for (dev, _), dt in first_ts_by_dev_spec.items():
            by_dev_times[dev].append(dt)
        for dev, dts in by_dev_times.items():
            dts.sort()
            for i in range(1, len(dts)):
                gap = (dts[i] - dts[i - 1]).total_seconds()
                if gap >= 0:
                    inter_spec_gaps.append(gap)
        median_gap_s = round(statistics.median(inter_spec_gaps), 2) if inter_spec_gaps else None

        # Detect per-pinch auto-incrementing specimen IDs (both batch-wide AND per-device,
        # because multiple gloves can independently increment the same -S0001..-S0050 counter)
        auto_inc_reasons: List[str] = []
        if len(gold_eps) >= 5 and len(specs_gold) >= 5 and gold_per_spec <= 1.15:
            if suffix_frac >= 0.70:
                auto_inc_reasons.append(
                    f"gold_eps_per_specimen_id={gold_per_spec:.2f} with -S#### sequential IDs"
                )
            if median_gap_s is not None and median_gap_s < 30.0:
                auto_inc_reasons.append(
                    f"median_inter_specimen_gap={median_gap_s:.1f}s (<30s)"
                )
        elif (
            len(eps) >= 5
            and len(specs_all) >= 5
            and all_per_spec <= 1.15
            and median_gap_s is not None
            and median_gap_s < 20.0
        ):
            auto_inc_reasons.append(
                f"all_eps_per_specimen_id={all_per_spec:.2f} and median_gap={median_gap_s:.1f}s"
            )

        if not auto_inc_reasons:
            # Check each device stream inside the batch independently
            gold_by_dev: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
            for ge in gold_eps:
                gold_by_dev[str(ge.get("device_id") or "unknown")].append(ge)
            for dev in sorted(gold_by_dev.keys()):
                d_eps = gold_by_dev[dev]
                d_specs = {
                    str(e.get("physical_specimen_id") or "")
                    for e in d_eps
                    if e.get("physical_specimen_id")
                }
                if len(d_eps) >= 5 and len(d_specs) >= 5:
                    d_ratio = len(d_eps) / len(d_specs)
                    d_suf = sum(1 for sp in d_specs if _SPECIMEN_SUFFIX_RE.search(sp)) / len(d_specs)
                    d_dts = sorted(
                        dt
                        for (d_k, _), dt in first_ts_by_dev_spec.items()
                        if d_k == dev
                    )
                    d_gaps = [
                        (d_dts[i] - d_dts[i - 1]).total_seconds()
                        for i in range(1, len(d_dts))
                        if (d_dts[i] - d_dts[i - 1]).total_seconds() >= 0
                    ]
                    d_med_gap = statistics.median(d_gaps) if d_gaps else None
                    if d_ratio <= 1.15 and (d_suf >= 0.70 or (d_med_gap is not None and d_med_gap < 30.0)):
                        auto_inc_reasons.append(
                            f"per_device({dev}) gold_eps_per_specimen_id={d_ratio:.2f} "
                            f"(suffix_frac={d_suf:.2f}, median_gap={d_med_gap:.1f}s)"
                            if d_med_gap is not None
                            else f"per_device({dev}) gold_eps_per_specimen_id={d_ratio:.2f} with -S#### IDs"
                        )

        is_auto_inc = len(auto_inc_reasons) > 0
        if is_auto_inc:
            auto_inc_batches.append(batch_id)

        # Compute time-gap pause clusters per device strictly over GOLD episodes (60s and 300s thresholds)
        clusters_60s = 0
        clusters_300s = 0
        by_dev_gold_eps: Dict[str, List[datetime]] = collections.defaultdict(list)
        for e in gold_eps:
            dt = safe_parse_iso(e.get("timestamp"))
            dev = str(e.get("device_id") or "unknown")
            if dt:
                by_dev_gold_eps[dev].append(dt)
        if not gold_eps:
            clusters_60s = 0
            clusters_300s = 0
        elif not by_dev_gold_eps:
            clusters_60s = 1
            clusters_300s = 1
        else:
            for dev, dts in sorted(by_dev_gold_eps.items()):
                dts.sort()
                c60 = 1
                c300 = 1
                for i in range(1, len(dts)):
                    gap = (dts[i] - dts[i - 1]).total_seconds()
                    if gap > 60.0:
                        c60 += 1
                    if gap > 300.0:
                        c300 += 1
                clusters_60s += c60
                clusters_300s += c300

        if is_auto_inc:
            # Conservative lower bound: 1 verified physical specimen per independent batch,
            # strictly gated on GOLD episodes so zero-GOLD/100%-REJECTED batches credit 0.
            trusted_count = 0
            conservative_count = 1 if gold_eps else 0
            if gold_eps:
                p60 = min(clusters_60s, len(specs_gold)) if specs_gold else clusters_60s
                p300 = min(clusters_300s, len(specs_gold)) if specs_gold else clusters_300s
            else:
                p60 = 0
                p300 = 0
        else:
            # Strictly gate trusted physical specimen count on GOLD episodes/specimen IDs.
            trusted_count = len(specs_gold)
            conservative_count = trusted_count
            p60 = trusted_count
            p300 = trusted_count

        batch_details[batch_id] = {
            "dominant_class": dom_class,
            "episodes": len(eps),
            "gold_episodes": len(gold_eps),
            "raw_specimen_ids_all": len(specs_all),
            "raw_specimen_ids_gold": len(specs_gold),
            "gold_episodes_per_specimen_id": round(gold_per_spec, 3),
            "median_inter_specimen_gap_s": median_gap_s,
            "auto_increment_detected": is_auto_inc,
            "auto_increment_reasons": auto_inc_reasons,
            "trusted_physical_specimens": trusted_count,
            "conservative_physical_specimens": conservative_count,
            "pause_cluster_60s_estimate": p60,
            "pause_cluster_300s_estimate": p300,
        }

        if dom_class in class_summary:
            cs = class_summary[dom_class]
            cs["raw_specimen_ids_all"] += len(specs_all)
            cs["raw_specimen_ids_gold"] += len(specs_gold)
            cs["trusted_physical_specimens"] += trusted_count
            cs["conservative_physical_specimens"] += conservative_count
            cs["pause_cluster_60s_estimate"] += p60
            cs["pause_cluster_300s_estimate"] += p300
            if is_auto_inc:
                cs["auto_increment_batches"] += 1
                cs["is_estimate"] = True
            elif gold_eps:
                cs["trusted_batches"] += 1

    any_estimate = len(auto_inc_batches) > 0
    total_trusted = sum(d["trusted_physical_specimens"] for d in batch_details.values())
    total_conservative = sum(d["conservative_physical_specimens"] for d in batch_details.values())
    total_p60 = sum(d["pause_cluster_60s_estimate"] for d in batch_details.values())
    total_p300 = sum(d["pause_cluster_300s_estimate"] for d in batch_details.values())

    method_desc = (
        "Auto-increment detection flags any batch with >=5 GOLD episodes where "
        "gold_episodes/unique_specimen_ids <= 1.15 AND (-S#### sequential IDs >=70% "
        "or median inter-specimen gap <30s). Trusted batches use unique physical_specimen_id; "
        "auto-incremented batches report a conservative lower bound of 1 physical specimen per "
        "independent batch (used for target deficit gating so progress is never overstated) plus "
        "unverified 60s and 300s pause-cluster heuristics."
    )

    return {
        "raw_specimen_ids_all": len(raw_specs_all_global),
        "raw_specimen_ids_gold": len(raw_specs_gold_global),
        "auto_increment_detected": any_estimate,
        "auto_increment_batch_count": len(auto_inc_batches),
        "auto_increment_batches": auto_inc_batches,
        "is_estimate": any_estimate,
        "trusted_physical_specimens": total_trusted,
        "best_estimate_conservative_lower_bound": total_conservative,
        "best_estimate_pause_cluster_60s": total_p60,
        "best_estimate_pause_cluster_300s": total_p300,
        "estimation_method": method_desc,
        "by_class": class_summary,
        "by_batch": batch_details,
    }


def compute_batch_metrics(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 2: Independent production batches per class."""
    by_batch: Dict[str, Dict[str, Any]] = {}
    for ep in episodes:
        b = str(ep.get("batch_id") or "UNASSIGNED")
        if b not in by_batch:
            by_batch[b] = {
                "episodes": 0,
                "gold_episodes": 0,
                "classes": collections.Counter(),
                "devices": set(),
                "dates": set(),
                "first_ts": None,
                "last_ts": None,
                "bakeries": set(),
            }
        rec = by_batch[b]
        rec["episodes"] += 1
        if str(ep.get("qc_status") or "").upper() == "GOLD":
            rec["gold_episodes"] += 1
        rec["classes"][str(ep.get("canonical_class") or "unknown")] += 1
        if ep.get("device_id"):
            rec["devices"].add(str(ep["device_id"]))
        ts = str(ep.get("timestamp") or "")
        if ts:
            rec["dates"].add(ts[:10])
            if rec["first_ts"] is None or ts < rec["first_ts"]:
                rec["first_ts"] = ts
            if rec["last_ts"] is None or ts > rec["last_ts"]:
                rec["last_ts"] = ts
        if ep.get("bakery"):
            rec["bakeries"].add(str(ep["bakery"]))

    batches_by_class: Dict[str, List[str]] = {cls: [] for cls in CANONICAL_SIX_CLASSES}
    gold_batches_by_class: Dict[str, List[str]] = {cls: [] for cls in CANONICAL_SIX_CLASSES}
    batch_rows: Dict[str, Dict[str, Any]] = {}
    for b in sorted(by_batch.keys()):
        info = by_batch[b]
        dom_cls = info["classes"].most_common(1)[0][0] if info["classes"] else "unknown"
        if dom_cls in batches_by_class:
            batches_by_class[dom_cls].append(b)
            if info["gold_episodes"] > 0:
                gold_batches_by_class[dom_cls].append(b)
        batch_rows[b] = {
            "dominant_class": dom_cls,
            "classes": dict(sorted(info["classes"].items())),
            "episodes": info["episodes"],
            "gold_episodes": info["gold_episodes"],
            "devices": sorted(info["devices"]),
            "dates": sorted(info["dates"]),
            "first_ts": info["first_ts"],
            "last_ts": info["last_ts"],
            "bakeries": sorted(info["bakeries"]),
        }

    return {
        "total_batches": len(batch_rows),
        "per_class_batch_counts": {c: len(batches_by_class[c]) for c in CANONICAL_SIX_CLASSES},
        "per_class_gold_batch_counts": {c: len(gold_batches_by_class[c]) for c in CANONICAL_SIX_CLASSES},
        "per_class_batches": batches_by_class,
        "batches": batch_rows,
    }


def compute_class_balance(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 3: Class balance across the six canonical classes."""
    counts: Dict[str, Dict[str, int]] = {
        cls: {"total": 0, "GOLD": 0, "REVIEW": 0, "REJECTED": 0, "OTHER": 0}
        for cls in CANONICAL_SIX_CLASSES
    }
    other_classes: Dict[str, int] = collections.Counter()

    for ep in episodes:
        cls = str(ep.get("canonical_class") or "unknown")
        st = str(ep.get("qc_status") or "UNKNOWN").upper()
        if cls in counts:
            counts[cls]["total"] += 1
            if st in ("GOLD", "REVIEW", "REJECTED"):
                counts[cls][st] += 1
            else:
                counts[cls]["OTHER"] += 1
        else:
            other_classes[cls] += 1

    total_six = sum(v["total"] for v in counts.values())
    total_gold_six = sum(v["GOLD"] for v in counts.values())
    totals_list = [counts[c]["total"] for c in CANONICAL_SIX_CLASSES]
    golds_list = [counts[c]["GOLD"] for c in CANONICAL_SIX_CLASSES]

    min_tot = min(totals_list) if totals_list else 0
    max_tot = max(totals_list) if totals_list else 0
    min_gold = min(golds_list) if golds_list else 0
    max_gold = max(golds_list) if golds_list else 0

    empty_classes_all = [cls for cls in CANONICAL_SIX_CLASSES if counts[cls]["total"] == 0]
    empty_classes_gold = [cls for cls in CANONICAL_SIX_CLASSES if counts[cls]["GOLD"] == 0]

    for cls in CANONICAL_SIX_CLASSES:
        counts[cls]["share_all_pct"] = pct(counts[cls]["total"], total_six)
        counts[cls]["share_gold_pct"] = pct(counts[cls]["GOLD"], total_gold_six)

    return {
        "total_in_six_classes": total_six,
        "total_gold_in_six_classes": total_gold_six,
        "imbalance_ratio_all": round(max_tot / min_tot, 2) if min_tot > 0 else None,
        "imbalance_ratio_gold": round(max_gold / min_gold, 2) if min_gold > 0 else None,
        "has_empty_class_all": len(empty_classes_all) > 0,
        "has_empty_class_gold": len(empty_classes_gold) > 0,
        "empty_classes_all": empty_classes_all,
        "empty_classes_gold": empty_classes_gold,
        "classes": counts,
        "other_classes": dict(sorted(other_classes.items())),
    }


def compute_qc_rates(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 4: Acceptance and rejection rates overall, per glove, and per shift/day."""

    def _summarize(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        st_c = collections.Counter(str(e.get("qc_status") or "UNKNOWN").upper() for e in group)
        rc_c = collections.Counter(
            r for e in group for r in (e.get("reason_codes") or []) if r
        )
        n = len(group)
        return {
            "total": n,
            "GOLD": st_c.get("GOLD", 0),
            "REVIEW": st_c.get("REVIEW", 0),
            "REJECTED": st_c.get("REJECTED", 0),
            "SILVER": st_c.get("SILVER", 0),
            "UNLABELLED": st_c.get("UNLABELLED", 0),
            "gold_rate_pct": pct(st_c.get("GOLD", 0), n),
            "review_rate_pct": pct(st_c.get("REVIEW", 0), n),
            "rejected_rate_pct": pct(st_c.get("REJECTED", 0), n),
            "top_reasons": dict(sorted(rc_c.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    by_glove: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    by_day: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    by_shift: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)

    for ep in episodes:
        g = str(ep.get("device_id") or "unknown")
        ts = str(ep.get("timestamp") or "")
        day = ts[:10] if len(ts) >= 10 else str(ep.get("shift_date") or "unknown")
        sh = str(ep.get("session_id") or f"{day}_{g}")
        by_glove[g].append(ep)
        by_day[day].append(ep)
        by_shift[sh].append(ep)

    return {
        "overall": _summarize(episodes),
        "by_glove": {k: _summarize(by_glove[k]) for k in sorted(by_glove.keys())},
        "by_day": {k: _summarize(by_day[k]) for k in sorted(by_day.keys())},
        "by_shift": {k: _summarize(by_shift[k]) for k in sorted(by_shift.keys())},
    }


def compute_finger_health_metrics(
    episodes: Sequence[Mapping[str, Any]],
    *,
    dead_peak_fz_threshold_n: float = 0.05,
) -> Dict[str, Any]:
    """Check 5: Missing or dead fingers strictly by sensor NAME (never array position).

    Evaluates missing sensors strictly against each episode's configured sensor set
    (``finger_configuration.finger_names`` or that glove's modal 4-finger layout), and
    tracks sensors outside the configured layout separately under
    ``not_in_configured_set_episodes`` so non-configured fingers (e.g. ``Thumb-Tip`` on
    ``Index/Middle/Ring/Little`` worker gloves) are never flagged as faults.
    """
    n_total = len(episodes)
    config_counts: Dict[str, int] = collections.Counter()
    presence_by_name: Dict[str, int] = collections.Counter()
    missing_from_config_by_name: Dict[str, int] = collections.Counter()
    not_in_config_by_name: Dict[str, int] = collections.Counter()
    explicit_dead_by_name: Dict[str, int] = collections.Counter()
    flatline_by_name: Dict[str, int] = collections.Counter()
    sensor_fault_episodes = 0
    under_4_finger_episodes = 0
    under_4_missing_names: Dict[str, int] = collections.Counter()

    # Group by glove first so we can determine each glove's modal 4-finger configured set
    glove_eps: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        glove_eps[str(ep.get("device_id") or "unknown")].append(ep)

    glove_modal_4f: Dict[str, frozenset[str]] = {}
    for g, geps in glove_eps.items():
        four_sets: Dict[frozenset[str], int] = collections.Counter()
        for e in geps:
            cnames = e.get("configured_finger_names") or e.get("finger_names") or []
            fs = frozenset(str(f) for f in cnames if str(f))
            if len(fs) >= 4:
                four_sets[fs] += 1
        if four_sets:
            # Deterministic tie-break by sorted sensor names
            glove_modal_4f[g] = min(
                four_sets.keys(),
                key=lambda s: (-four_sets[s], tuple(sorted(s))),
            )

    def _classify_episode_sensors(
        ep: Mapping[str, Any],
        modal_4f: Optional[frozenset[str]],
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        active = {str(f) for f in (ep.get("finger_names") or []) if str(f)}
        declared = {
            str(f)
            for f in (ep.get("configured_finger_names") or ep.get("finger_names") or [])
            if str(f)
        }
        # Valid full 4-finger configuration: matches declared (>=4) AND either equals the
        # glove's modal 4-finger layout or is one of the standard 4-finger GEN4 layouts.
        is_valid_full_config = (
            len(active) >= 4
            and not (declared - active)
            and (
                (modal_4f is not None and frozenset(active) == modal_4f)
                or frozenset(active) in STANDARD_4F_GLOVE_CONFIGS
                or modal_4f is None
            )
        )
        if is_valid_full_config:
            expected = active
        elif declared - active:
            expected = declared
        elif modal_4f is not None:
            expected = set(modal_4f)
        else:
            expected = declared or active

        missing = expected - active
        not_configured = set(CANONICAL_FINGERS) - (active | expected)
        return active, missing, not_configured

    # Per-glove breakdown & consecutive flatline streaks per sensor name
    by_glove: Dict[str, Dict[str, Any]] = {}
    for g in sorted(glove_eps.keys()):
        geps = sorted(glove_eps[g], key=lambda e: str(e.get("timestamp") or ""))
        modal_4f = glove_modal_4f.get(g)
        g_configs = collections.Counter(
            ", ".join(str(f) for f in (e.get("finger_names") or [])) for e in geps
        )
        g_present: Dict[str, int] = collections.Counter()
        g_missing_cfg: Dict[str, int] = collections.Counter()
        g_not_cfg: Dict[str, int] = collections.Counter()
        g_flat: Dict[str, int] = collections.Counter()
        g_dead_flag: Dict[str, int] = collections.Counter()
        cur_streak: Dict[str, int] = collections.Counter()
        max_streak: Dict[str, int] = collections.Counter()
        g_under_4 = 0

        for e in geps:
            fnames = [str(f) for f in (e.get("finger_names") or []) if str(f)]
            config_key = ", ".join(fnames) if fnames else "(none)"
            config_counts[config_key] += 1

            fset, missing_set, not_cfg_set = _classify_episode_sensors(e, modal_4f)
            if len(fset) < 4:
                under_4_finger_episodes += 1
                g_under_4 += 1
                for mfn in missing_set:
                    under_4_missing_names[mfn] += 1

            for mfn in missing_set:
                missing_from_config_by_name[mfn] += 1
                g_missing_cfg[mfn] += 1
            for nfn in not_cfg_set:
                not_in_config_by_name[nfn] += 1
                g_not_cfg[nfn] += 1

            if e.get("sensor_faults"):
                sensor_fault_episodes += 1

            pf = e.get("per_finger_peak_fz_n") or {}
            dflags = e.get("dead_finger_flags") or {}
            for fn, is_dead in dflags.items():
                if is_dead:
                    explicit_dead_by_name[str(fn)] += 1
                    g_dead_flag[str(fn)] += 1

            for fn in sorted(fset):
                presence_by_name[fn] += 1
                g_present[fn] += 1
                is_flat = fn in pf and float(pf[fn]) <= dead_peak_fz_threshold_n
                if is_flat:
                    flatline_by_name[fn] += 1
                    g_flat[fn] += 1
                    cur_streak[fn] += 1
                    if cur_streak[fn] > max_streak[fn]:
                        max_streak[fn] = cur_streak[fn]
                else:
                    cur_streak[fn] = 0

        all_g_names = sorted(set(g_present.keys()) | set(CANONICAL_FINGERS))
        per_sensor = {}
        for fn in all_g_names:
            pres = g_present.get(fn, 0)
            fl = g_flat.get(fn, 0)
            per_sensor[fn] = {
                "present_episodes": pres,
                "missing_from_configured_set_episodes": g_missing_cfg.get(fn, 0),
                "not_in_configured_set_episodes": g_not_cfg.get(fn, 0),
                "present_rate_pct": pct(pres, len(geps)),
                "explicit_dead_flag_episodes": g_dead_flag.get(fn, 0),
                "flatline_peak_fz_episodes": fl,
                "flatline_rate_pct": pct(fl, pres),
                "max_consecutive_flatline": max_streak.get(fn, 0),
            }
        by_glove[g] = {
            "episodes": len(geps),
            "modal_configured_set": sorted(modal_4f) if modal_4f else [],
            "under_4_finger_episodes": g_under_4,
            "finger_configs": dict(sorted(g_configs.items(), key=lambda kv: (-kv[1], kv[0]))),
            "by_sensor_name": per_sensor,
        }

    all_names = sorted(set(presence_by_name.keys()) | set(CANONICAL_FINGERS))
    overall_by_name = {
        fn: {
            "present_episodes": presence_by_name.get(fn, 0),
            "missing_from_configured_set_episodes": missing_from_config_by_name.get(fn, 0),
            "not_in_configured_set_episodes": not_in_config_by_name.get(fn, 0),
            "present_rate_pct": pct(presence_by_name.get(fn, 0), n_total),
            "explicit_dead_flag_episodes": explicit_dead_by_name.get(fn, 0),
            "flatline_peak_fz_episodes": flatline_by_name.get(fn, 0),
            "flatline_rate_pct": pct(flatline_by_name.get(fn, 0), presence_by_name.get(fn, 0)),
        }
        for fn in all_names
    }

    return {
        "total_episodes": n_total,
        "dead_peak_fz_threshold_n": dead_peak_fz_threshold_n,
        "under_4_finger_episodes": under_4_finger_episodes,
        "under_4_finger_rate_pct": pct(under_4_finger_episodes, n_total),
        "under_4_missing_sensor_counts": dict(sorted(under_4_missing_names.items())),
        "sensor_fault_episodes": sensor_fault_episodes,
        "finger_configs": dict(sorted(config_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_sensor_name": overall_by_name,
        "by_glove": by_glove,
    }


def compute_incomplete_release_metrics(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 6: Incomplete release rates & tail load statistics."""
    n = len(episodes)
    flagged = 0
    tail_fzs: List[float] = []
    tail_ratios: List[float] = []
    high_tail_count = 0

    by_glove_tot: Dict[str, int] = collections.Counter()
    by_glove_inc: Dict[str, int] = collections.Counter()
    by_day_tot: Dict[str, int] = collections.Counter()
    by_day_inc: Dict[str, int] = collections.Counter()

    for ep in episodes:
        g = str(ep.get("device_id") or "unknown")
        ts = str(ep.get("timestamp") or "")
        day = ts[:10] if len(ts) >= 10 else str(ep.get("shift_date") or "unknown")
        by_glove_tot[g] += 1
        by_day_tot[day] += 1

        reasons = ep.get("reason_codes") or []
        is_inc = "incomplete_release" in reasons
        if is_inc:
            flagged += 1
            by_glove_inc[g] += 1
            by_day_inc[day] += 1

        tfz = ep.get("tail_fz_n")
        if tfz is None:
            tfz = ep.get("ep_tail_max_fz_n")
        pfz = ep.get("peak_fz_n")
        if tfz is not None:
            tfz_f = float(tfz)
            tail_fzs.append(tfz_f)
            if pfz is not None and float(pfz) > 0:
                ratio = tfz_f / float(pfz)
                tail_ratios.append(ratio)
                if tfz_f >= 0.35 and ratio >= 0.30:
                    high_tail_count += 1

    tail_fzs.sort()
    tail_ratios.sort()
    return {
        "total_episodes": n,
        "flagged_incomplete_release": flagged,
        "flagged_rate_pct": pct(flagged, n),
        "tail_load_threshold_exceeded": high_tail_count,
        "tail_fz_median_n": round(quantile(tail_fzs, 0.5), 4),
        "tail_fz_p90_n": round(quantile(tail_fzs, 0.9), 4),
        "tail_fz_max_n": round(max(tail_fzs), 4) if tail_fzs else 0.0,
        "tail_ratio_median": round(quantile(tail_ratios, 0.5), 4),
        "tail_ratio_p90": round(quantile(tail_ratios, 0.9), 4),
        "by_glove": {
            g: {
                "total": by_glove_tot[g],
                "incomplete_release": by_glove_inc[g],
                "rate_pct": pct(by_glove_inc[g], by_glove_tot[g]),
            }
            for g in sorted(by_glove_tot.keys())
        },
        "by_day": {
            d: {
                "total": by_day_tot[d],
                "incomplete_release": by_day_inc[d],
                "rate_pct": pct(by_day_inc[d], by_day_tot[d]),
            }
            for d in sorted(by_day_tot.keys())
        },
    }


def compute_baseline_drift_metrics(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 7: Baseline drift (diagnostic baseline_offset_n + wrench proxy signals)."""
    n = len(episodes)
    diag_offsets: List[float] = []
    diag_gt_020 = 0
    diag_gt_045 = 0
    invalid_cal_reason = 0
    cal_invalid_flag = 0
    tare_populated = 0
    min_fz_floor_gt_045 = 0
    neg_fz_episodes = 0

    unloaded_shear_by_sensor: Dict[str, List[float]] = collections.defaultdict(list)
    unloaded_shear_gt_050_ep = 0
    unloaded_shear_gt_100_ep = 0
    shift_floor_series: Dict[str, List[Tuple[str, float]]] = collections.defaultdict(list)
    shift_shear_series: Dict[str, List[Tuple[str, float]]] = collections.defaultdict(list)

    for ep in episodes:
        bo = ep.get("baseline_offset_n")
        if bo is not None:
            bo_f = abs(float(bo))
            diag_offsets.append(bo_f)
            if bo_f > 0.20:
                diag_gt_020 += 1
            if bo_f > 0.45:
                diag_gt_045 += 1
        if "invalid_calibration" in (ep.get("reason_codes") or []):
            invalid_cal_reason += 1
        if ep.get("calibration_valid") is False:
            cal_invalid_flag += 1
        if ep.get("tare_offset_present"):
            tare_populated += 1
        if ep.get("ep_has_negative_fz"):
            neg_fz_episodes += 1

        sh = str(ep.get("session_id") or ep.get("shift_date") or "unknown")
        ts = str(ep.get("timestamp") or "")

        m_fz = ep.get("ep_min_max_fz_n")
        if m_fz is not None:
            m_fz_f = float(m_fz)
            if m_fz_f > 0.45:
                min_fz_floor_gt_045 += 1
            shift_floor_series[sh].append((ts, m_fz_f))

        us = ep.get("per_finger_unloaded_shear_max_n") or {}
        if isinstance(us, Mapping) and us:
            ep_max_us = 0.0
            for fname, val in us.items():
                v = float(val)
                unloaded_shear_by_sensor[str(fname)].append(v)
                if v > ep_max_us:
                    ep_max_us = v
            if ep_max_us > 0.50:
                unloaded_shear_gt_050_ep += 1
            if ep_max_us > 1.00:
                unloaded_shear_gt_100_ep += 1
            shift_shear_series[sh].append((ts, ep_max_us))

    # Within-shift drift trend (second half median - first half median)
    shift_drift_deltas: Dict[str, Dict[str, Any]] = {}
    for sh in sorted(set(shift_floor_series.keys()) | set(shift_shear_series.keys())):
        fl_pts = sorted(shift_floor_series.get(sh, []))
        sh_pts = sorted(shift_shear_series.get(sh, []))
        fl_delta = None
        if len(fl_pts) >= 10:
            mid = len(fl_pts) // 2
            m1 = statistics.median(v for _, v in fl_pts[:mid])
            m2 = statistics.median(v for _, v in fl_pts[mid:])
            fl_delta = round(m2 - m1, 4)
        sh_delta = None
        if len(sh_pts) >= 10:
            mid = len(sh_pts) // 2
            m1 = statistics.median(v for _, v in sh_pts[:mid])
            m2 = statistics.median(v for _, v in sh_pts[mid:])
            sh_delta = round(m2 - m1, 4)
        shift_drift_deltas[sh] = {
            "episodes": max(len(fl_pts), len(sh_pts)),
            "floor_fz_half_delta_n": fl_delta,
            "unloaded_shear_half_delta_n": sh_delta,
        }

    sensor_unloaded_summary: Dict[str, Dict[str, Any]] = {}
    for fname in sorted(unloaded_shear_by_sensor.keys()):
        vals = sorted(unloaded_shear_by_sensor[fname])
        sensor_unloaded_summary[fname] = {
            "episodes_with_unloaded_frames": len(vals),
            "median_max_shear_n": round(quantile(vals, 0.5), 4),
            "p90_max_shear_n": round(quantile(vals, 0.9), 4),
            "gt_050_n": sum(1 for v in vals if v > 0.50),
            "gt_100_n": sum(1 for v in vals if v > 1.00),
        }

    pre_contact_absent_note = bool(diag_offsets) and max(diag_offsets) == 0.0
    return {
        "total_episodes": n,
        "diagnostic_baseline_offset_n_max": round(max(diag_offsets), 4) if diag_offsets else None,
        "diagnostic_baseline_offset_gt_020_n": diag_gt_020,
        "diagnostic_baseline_offset_gt_045_n": diag_gt_045,
        "pre_contact_baseline_absent_in_diagnostics": pre_contact_absent_note,
        "invalid_calibration_reason_count": invalid_cal_reason,
        "calibration_valid_false_count": cal_invalid_flag,
        "tare_offset_populated_count": tare_populated,
        "min_fz_floor_gt_045_n_count": min_fz_floor_gt_045,
        "min_fz_floor_gt_045_n_rate_pct": pct(min_fz_floor_gt_045, n),
        "negative_fz_episodes": neg_fz_episodes,
        "unloaded_finger_shear_gt_050_n_episodes": unloaded_shear_gt_050_ep,
        "unloaded_finger_shear_gt_050_n_rate_pct": pct(unloaded_shear_gt_050_ep, n),
        "unloaded_finger_shear_gt_100_n_episodes": unloaded_shear_gt_100_ep,
        "unloaded_shear_by_sensor_name": sensor_unloaded_summary,
        "within_shift_drift_deltas": shift_drift_deltas,
        "method_note": (
            "diagnostics.baseline_offset_n is 0.0 across all episodes because contact-triggered "
            "capture omits pre-contact baseline frames (<3 frames); unloaded-finger shear offset "
            "(|Fxy| when fz<=0.05 N), non-zero episode minimum Fz floor (>0.45 N), and within-shift "
            "half-split drift deltas are reported as proxy baseline-drift indicators."
            if pre_contact_absent_note
            else "Evaluated from diagnostics.baseline_offset_n plus unloaded-finger shear and floor proxies."
        ),
    }


def compute_duplicate_metrics(
    archive_occurrences: Sequence[Mapping[str, Any]],
    unique_meta_records: Sequence[Mapping[str, Any]],
    sha_occurrences: Mapping[str, Sequence[Mapping[str, Any]]],
    unique_episodes: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Check 8: Duplicate recordings (content hashes & episode IDs across archives)."""
    total_archive_entries = len(archive_occurrences)
    unique_meta_files = len(unique_meta_records)
    unique_tactile_recordings = len(unique_episodes)
    cross_archive_snapshot_dups = max(0, total_archive_entries - unique_meta_files)

    # Identical content hashes across distinct meta records
    dup_content_hashes: List[Dict[str, Any]] = []
    cross_session_content_dups = 0
    for sha, rows in sorted(sha_occurrences.items()):
        if len(rows) > 1:
            sessions = sorted({str(r.get("session_id") or "") for r in rows})
            if len(sessions) > 1:
                cross_session_content_dups += 1
            dup_content_hashes.append(
                {
                    "raw_tactile_sha256": sha,
                    "occurrences": len(rows),
                    "sessions": sessions,
                    "sample_archives": sorted({str(r.get("archive") or "") for r in rows})[:5],
                    "episode_ids": sorted({str(r.get("episode_id") or "") for r in rows}),
                }
            )

    # Episode ID reuse across archives / sessions
    # (a) Same (session_id, finger_dir, episode_id) with DIFFERENT content hashes -> true collision
    slot_to_shas: Dict[Tuple[str, str, str], Set[str]] = collections.defaultdict(set)
    # (b) Bare episode_id across different sessions
    bare_ep_to_sessions: Dict[str, Set[str]] = collections.defaultdict(set)
    for ep in unique_episodes:
        ep_id = str(ep.get("episode_id") or "")
        sess = str(ep.get("session_id") or "")
        fdir = str(ep.get("finger_dir") or "")
        sha = str(ep.get("raw_tactile_sha256") or ep.get("cache_key") or "")
        if ep_id:
            slot_to_shas[(sess, fdir, ep_id)].add(sha)
            bare_ep_to_sessions[ep_id].add(sess)

    same_slot_collisions = [
        {"session_id": k[0], "finger_dir": k[1], "episode_id": k[2], "distinct_hashes": len(v)}
        for k, v in sorted(slot_to_shas.items())
        if len(v) > 1
    ]
    cross_session_ep_id_reuse = sum(1 for v in bare_ep_to_sessions.values() if len(v) > 1)
    qc_dup_reason_count = sum(
        1 for ep in unique_episodes if "duplicate_recordings" in (ep.get("reason_codes") or [])
    )

    return {
        "total_archive_meta_entries": total_archive_entries,
        "unique_meta_crc_entries": unique_meta_files,
        "unique_tactile_recordings": unique_tactile_recordings,
        "cross_archive_cumulative_snapshot_duplicates": cross_archive_snapshot_dups,
        "duplicate_content_hash_groups": len(dup_content_hashes),
        "cross_session_content_hash_duplicates": cross_session_content_dups,
        "duplicate_content_hash_details": dup_content_hashes[:20],
        "same_session_episode_id_collisions": len(same_slot_collisions),
        "same_session_collision_details": same_slot_collisions[:20],
        "cross_session_bare_episode_id_reuses": cross_session_ep_id_reuse,
        "qc_duplicate_reason_count": qc_dup_reason_count,
    }


def compute_operator_glove_confounding(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 9: Operator/glove confounding with class label."""
    glove_class_all: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    glove_class_gold: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    op_class_all: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    op_equals_device = 0

    for ep in episodes:
        g = str(ep.get("device_id") or "unknown")
        op = str(ep.get("operator_id") or "unknown")
        cls = str(ep.get("canonical_class") or "unknown")
        if op == g:
            op_equals_device += 1
        glove_class_all[g][cls] += 1
        op_class_all[op][cls] += 1
        if str(ep.get("qc_status") or "").upper() == "GOLD":
            glove_class_gold[g][cls] += 1

    cv_all, nmi_all = _cramers_v_and_nmi(glove_class_all)
    cv_gold, nmi_gold = _cramers_v_and_nmi(glove_class_gold)

    # Per-glove dominant class share
    glove_concentration: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    total_eps = len(episodes)
    for g in sorted(glove_class_all.keys()):
        c = glove_class_all[g]
        g_tot = sum(c.values())
        dom_cls, dom_n = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        dom_share = pct(dom_n, g_tot)
        glove_concentration[g] = {
            "episodes": g_tot,
            "share_of_dataset_pct": pct(g_tot, total_eps),
            "distinct_classes": len(c),
            "dominant_class": dom_cls,
            "dominant_class_share_pct": dom_share,
            "class_counts": dict(sorted(c.items())),
        }
        if g_tot >= 10 and dom_share >= 80.0:
            warnings.append(
                f"Glove {g} has {dom_share:.1f}% ({dom_n}/{g_tot}) of recordings in {dom_cls}."
            )
        if total_eps >= 20 and pct(g_tot, total_eps) >= 85.0:
            warnings.append(
                f"Single glove dominance: {g} accounts for {pct(g_tot, total_eps):.1f}% ({g_tot}/{total_eps}) of all recordings."
            )

    # Per-class dominant glove share
    class_glove_share: Dict[str, Dict[str, Any]] = {}
    for cls in CANONICAL_SIX_CLASSES:
        per_g = {g: glove_class_all[g].get(cls, 0) for g in sorted(glove_class_all.keys()) if glove_class_all[g].get(cls, 0) > 0}
        c_tot = sum(per_g.values())
        if c_tot > 0:
            dom_g, dom_n = sorted(per_g.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            share = pct(dom_n, c_tot)
            class_glove_share[cls] = {
                "episodes": c_tot,
                "distinct_gloves": len(per_g),
                "dominant_glove": dom_g,
                "dominant_glove_share_pct": share,
                "glove_counts": per_g,
            }
            if c_tot >= 10 and share >= 90.0:
                warnings.append(
                    f"Class {cls} is {share:.1f}% ({dom_n}/{c_tot}) collected on a single glove ({dom_g})."
                )
        else:
            class_glove_share[cls] = {
                "episodes": 0,
                "distinct_gloves": 0,
                "dominant_glove": None,
                "dominant_glove_share_pct": 0.0,
                "glove_counts": {},
            }

    op_not_separated = total_eps > 0 and op_equals_device == total_eps
    if op_not_separated:
        warnings.append(
            "operator_id is identical to device_id in 100% of episodes; human operator identity is not recorded separately from glove hardware."
        )

    return {
        "glove_class_cramers_v_all": cv_all,
        "glove_class_nmi_all": nmi_all,
        "glove_class_cramers_v_gold": cv_gold,
        "glove_class_nmi_gold": nmi_gold,
        "operator_equals_device_pct": pct(op_equals_device, total_eps),
        "operator_not_separated_from_glove": op_not_separated,
        "glove_concentration": glove_concentration,
        "class_glove_dominance": class_glove_share,
        "warnings": warnings,
    }


def compute_bakery_batch_confounding(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 10: Bakery and batch confounding with label."""
    bakery_class: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    bakery_by_product: Dict[str, Set[str]] = collections.defaultdict(set)
    site_counts: Dict[str, int] = collections.Counter()
    batch_class: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    class_batch_counts: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    for ep in episodes:
        cls = str(ep.get("canonical_class") or "unknown")
        prod = str(ep.get("product_id") or "unknown")
        b = str(ep.get("batch_id") or "UNASSIGNED")
        site = str(ep.get("site_id") or "")
        if site:
            site_counts[site] += 1
        bk = ep.get("bakery")
        if bk:
            bakery_class[str(bk)][cls] += 1
            bakery_by_product[prod].add(str(bk))
        batch_class[b][cls] += 1
        class_batch_counts[cls][b] += 1

    bakery_missing = len(bakery_class) == 0
    bk_cv, bk_nmi = _cramers_v_and_nmi(bakery_class) if not bakery_missing else (None, None)
    ba_cv, ba_nmi = _cramers_v_and_nmi(batch_class)

    warnings: List[str] = []
    if bakery_missing:
        site_note = ", ".join(f"{k} ({v})" for k, v in sorted(site_counts.items())) or "none"
        warnings.append(
            f"Bakery/brand metadata is MISSING in 100% of shift recordings (only site_id={site_note}); "
            "multi-bakery source diversity cannot be verified."
        )

    bakery_concentration: Dict[str, Dict[str, Any]] = {}
    for bk in sorted(bakery_class.keys()):
        c = bakery_class[bk]
        tot = sum(c.values())
        dom_cls, dom_n = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        share = pct(dom_n, tot)
        bakery_concentration[bk] = {
            "episodes": tot,
            "dominant_class": dom_cls,
            "dominant_class_share_pct": share,
            "class_counts": dict(sorted(c.items())),
        }
        if tot >= 10 and share >= 80.0:
            warnings.append(
                f"Bakery {bk} is {share:.1f}% ({dom_n}/{tot}) concentrated in {dom_cls}."
            )

    class_batch_dominance: Dict[str, Dict[str, Any]] = {}
    for cls in CANONICAL_SIX_CLASSES:
        bc = class_batch_counts.get(cls, {})
        tot = sum(bc.values())
        if tot > 0:
            dom_b, dom_n = sorted(bc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            share = pct(dom_n, tot)
            class_batch_dominance[cls] = {
                "distinct_batches": len(bc),
                "dominant_batch": dom_b,
                "dominant_batch_share_pct": share,
            }
            if len(bc) < 3:
                warnings.append(
                    f"Class {cls} has only {len(bc)} production batch(es) (target >=3 independent batches)."
                )
        else:
            class_batch_dominance[cls] = {
                "distinct_batches": 0,
                "dominant_batch": None,
                "dominant_batch_share_pct": 0.0,
            }

    return {
        "bakery_metadata_missing": bakery_missing,
        "distinct_bakeries": len(bakery_class),
        "observed_bakeries": sorted(bakery_class.keys()),
        "bakeries_per_product": {
            p: sorted(bakery_by_product.get(p, set()))
            for p in ("soft_bun", "croissant", "white_sandwich_bread")
        },
        "observed_site_ids": dict(sorted(site_counts.items())),
        "bakery_class_cramers_v": bk_cv,
        "bakery_class_nmi": bk_nmi,
        "bakery_concentration": bakery_concentration,
        "batch_class_cramers_v": ba_cv,
        "batch_class_nmi": ba_nmi,
        "class_batch_dominance": class_batch_dominance,
        "warnings": warnings,
    }


def compute_label_consistency_metrics(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 11: Label consistency, freshness/age inconsistencies, stale-label inheritance."""
    spec_classes: Dict[str, Set[str]] = collections.defaultdict(set)
    batch_classes: Dict[str, Set[str]] = collections.defaultdict(set)
    batch_name_mismatches: List[Dict[str, str]] = []
    fresh_age_violations: List[Dict[str, Any]] = []
    stale_inheritance_batches: List[Dict[str, Any]] = []

    by_batch: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for ep in episodes:
        sp = str(ep.get("physical_specimen_id") or "")
        b = str(ep.get("batch_id") or "")
        cls = str(ep.get("canonical_class") or "")
        if sp:
            spec_classes[sp].add(cls)
        if b:
            batch_classes[b].add(cls)
            by_batch[b].append(ep)

        # Check batch_id naming tokens against assigned freshness/product
        bu = b.upper()
        fr = str(ep.get("freshness") or "")
        pr = str(ep.get("product_id") or "")
        mismatch = None
        if "FRESH" in bu and fr == "verified_stale":
            mismatch = "batch_id_says_FRESH_but_label_is_verified_stale"
        elif "STALE" in bu and fr == "verified_fresh":
            mismatch = "batch_id_says_STALE_but_label_is_verified_fresh"
        elif "CROIS" in bu and pr and pr != "croissant":
            mismatch = f"batch_id_says_CROIS_but_product_is_{pr}"
        elif "WHITE" in bu and pr and pr != "white_sandwich_bread":
            mismatch = f"batch_id_says_WHITE_but_product_is_{pr}"
        elif "SOFT" in bu and pr and pr != "soft_bun":
            mismatch = f"batch_id_says_SOFT_but_product_is_{pr}"
        if mismatch:
            batch_name_mismatches.append(
                {"batch_id": b, "episode_id": str(ep.get("episode_id") or ""), "issue": mismatch}
            )

    specimen_conflicts = [
        {"physical_specimen_id": sp, "classes": sorted(cs)}
        for sp, cs in sorted(spec_classes.items())
        if len(cs) > 1
    ]
    batch_conflicts = [
        {"batch_id": b, "classes": sorted(cs)}
        for b, cs in sorted(batch_classes.items())
        if len(cs) > 1
    ]

    # Freshness/age inconsistencies & stale-label inheritance across batches
    fresh_age_episode_count = 0
    for b in sorted(by_batch.keys()):
        eps = sorted(by_batch[b], key=lambda e: str(e.get("timestamp") or ""))
        dts = [safe_parse_iso(e.get("timestamp")) for e in eps]
        valid_dts = [d for d in dts if d is not None]
        if not valid_dts:
            continue
        first_dt, last_dt = min(valid_dts), max(valid_dts)
        span_h = round((last_dt - first_dt).total_seconds() / 3600.0, 2)
        distinct_days = sorted({d.strftime("%Y-%m-%d") for d in valid_dts})

        # Idle gaps > 6h within the same batch
        long_gaps_h: List[float] = []
        ordered_dts = sorted(valid_dts)
        for i in range(1, len(ordered_dts)):
            gh = (ordered_dts[i] - ordered_dts[i - 1]).total_seconds() / 3600.0
            if gh > 6.0:
                long_gaps_h.append(round(gh, 2))

        # Parse batch creation date from BYYYYMMDD
        m = _BATCH_DATE_RE.search(b)
        batch_date_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
        batch_date_dt = (
            datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
            if m
            else None
        )

        # Check verified_fresh recorded >24h after batch date start (i.e. next calendar day or later)
        # or >12h after batch's first episode
        fresh_eps = [e for e in eps if str(e.get("freshness") or "") == "verified_fresh"]
        if fresh_eps:
            late_eps = 0
            max_age_h = 0.0
            for e in fresh_eps:
                dt = safe_parse_iso(e.get("timestamp"))
                if not dt:
                    continue
                age_from_first = (dt - first_dt).total_seconds() / 3600.0
                age_from_bdate = (
                    (dt - batch_date_dt).total_seconds() / 3600.0 if batch_date_dt else 0.0
                )
                # Batch date is midnight UTC of batch_date_str; >24h means recorded on a later UTC day
                if (batch_date_dt is not None and dt.strftime("%Y-%m-%d") > batch_date_str) or age_from_first > 12.0:
                    late_eps += 1
                    max_age_h = max(max_age_h, age_from_bdate if batch_date_dt else age_from_first)
            if late_eps > 0:
                fresh_age_episode_count += late_eps
                fresh_age_violations.append(
                    {
                        "batch_id": b,
                        "batch_date": batch_date_str,
                        "recording_dates": distinct_days,
                        "late_fresh_episodes": late_eps,
                        "total_fresh_episodes": len(fresh_eps),
                        "max_hours_since_batch_date_utc": round(max_age_h, 2),
                        "span_hours": span_h,
                    }
                )

        if len(distinct_days) > 1 or long_gaps_h:
            stale_inheritance_batches.append(
                {
                    "batch_id": b,
                    "classes": sorted(batch_classes[b]),
                    "recording_dates": distinct_days,
                    "span_hours": span_h,
                    "long_idle_gaps_hours": long_gaps_h,
                    "episodes": len(eps),
                }
            )

    return {
        "specimen_label_conflicts_count": len(specimen_conflicts),
        "specimen_label_conflicts": specimen_conflicts[:20],
        "batch_label_conflicts_count": len(batch_conflicts),
        "batch_label_conflicts": batch_conflicts[:20],
        "batch_name_label_mismatches_count": len(batch_name_mismatches),
        "batch_name_label_mismatches": batch_name_mismatches[:20],
        "freshness_age_violation_batches": len(fresh_age_violations),
        "freshness_age_violation_episodes": fresh_age_episode_count,
        "freshness_age_violations": fresh_age_violations,
        "stale_label_inheritance_symptom_batches": len(stale_inheritance_batches),
        "stale_label_inheritance_details": stale_inheritance_batches,
    }


def compute_negative_control_metrics(
    episodes: Sequence[Mapping[str, Any]],
    legacy_rows: Sequence[Mapping[str, Any]],
    targets: Mapping[str, Any],
    negative_episodes: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Check 12: Negative-control coverage across shifts/*.zip, isolated negatives/<date>/*.zip, and legacy 391."""
    neg_targets: Dict[str, int] = dict(
        targets.get("negative_control_targets") or DEFAULT_YC_TARGETS["negative_control_targets"]
    )

    shift_counts: Dict[str, int] = collections.Counter()
    shift_gold_counts: Dict[str, int] = collections.Counter()
    isolated_counts: Dict[str, int] = collections.Counter()
    isolated_gold_counts: Dict[str, int] = collections.Counter()
    unmapped_isolated_labels: Dict[str, int] = collections.Counter()
    isolated_all_total = 0
    isolated_all_gold = 0
    seen_neg_shas: Set[str] = set()

    for ep in episodes:
        cat = ep.get("negative_category") or classify_negative_label(
            ep.get("negative_label"), ep.get("surface")
        )
        if cat in neg_targets:
            sha = str(ep.get("raw_tactile_sha256") or "").strip()
            if sha:
                if sha in seen_neg_shas:
                    continue
                seen_neg_shas.add(sha)
            shift_counts[str(cat)] += 1
            if str(ep.get("qc_status") or "").upper() == "GOLD":
                shift_gold_counts[str(cat)] += 1

    for ep in negative_episodes:
        sha = str(ep.get("raw_tactile_sha256") or "").strip()
        if sha:
            if sha in seen_neg_shas:
                continue
            seen_neg_shas.add(sha)
        is_gold = str(ep.get("qc_status") or "").upper() == "GOLD"
        isolated_all_total += 1
        if is_gold:
            isolated_all_gold += 1
        cat = ep.get("negative_category") or classify_negative_label(
            ep.get("negative_label"), ep.get("surface")
        )
        if cat in neg_targets:
            isolated_counts[str(cat)] += 1
            shift_counts[str(cat)] += 1
            if is_gold:
                isolated_gold_counts[str(cat)] += 1
                shift_gold_counts[str(cat)] += 1
        else:
            raw_lbl = str(
                ep.get("negative_label") or ep.get("surface") or ep.get("episode_id") or "unknown"
            ).strip()
            unmapped_isolated_labels[raw_lbl] += 1

    legacy_counts: Dict[str, int] = collections.Counter()
    for row in legacy_rows:
        cat = row.get("negative_category")
        if cat in neg_targets:
            legacy_counts[str(cat)] += 1

    categories: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(neg_targets.keys()):
        tgt = int(neg_targets[cat])
        sc = shift_counts.get(cat, 0)
        sg = shift_gold_counts.get(cat, 0)
        ic = isolated_counts.get(cat, 0)
        ig = isolated_gold_counts.get(cat, 0)
        lc = legacy_counts.get(cat, 0)
        categories[cat] = {
            "target": tgt,
            "shift_total": sc,
            "shift_gold": sg,
            "isolated_total": ic,
            "isolated_gold": ig,
            "legacy_baseline_391": lc,
            "deficit_shift_programme": max(0, tgt - sg),
            "deficit_including_legacy": max(0, tgt - (sg + lc)),
        }

    total_target = sum(int(v) for v in neg_targets.values())
    total_shift = sum(shift_counts.values())
    total_shift_gold = sum(shift_gold_counts.values())
    total_isolated = sum(isolated_counts.values())
    total_isolated_gold = sum(isolated_gold_counts.values())
    total_legacy = sum(legacy_counts.values())

    return {
        "target_total": total_target,
        "shift_programme_total": total_shift,
        "shift_programme_gold": total_shift_gold,
        "isolated_negative_total": total_isolated,
        "isolated_negative_gold": total_isolated_gold,
        "isolated_negative_all_total": isolated_all_total,
        "isolated_negative_all_gold": isolated_all_gold,
        "unmapped_isolated_labels": dict(sorted(unmapped_isolated_labels.items())),
        "legacy_baseline_391_total": total_legacy,
        "deficit_shift_programme_total": sum(c["deficit_shift_programme"] for c in categories.values()),
        "deficit_including_legacy_total": sum(c["deficit_including_legacy"] for c in categories.values()),
        "categories": categories,
    }


def compute_hf_sync_metrics(
    snapshot: Mapping[str, Any],
    prev_state: Optional[Mapping[str, Any]],
    current_summary: Mapping[str, Any],
    now: datetime,
) -> Dict[str, Any]:
    """Check 13: HF sync confirmation, session-boundary detection, and delta vs previous state."""
    rev = str(snapshot["revision"])
    last_mod_str = str(snapshot.get("last_modified") or "")
    last_mod_dt = safe_parse_iso(last_mod_str)
    hours_since_upload = (
        round((now - last_mod_dt).total_seconds() / 3600.0, 2) if last_mod_dt is not None else None
    )

    all_files = sorted(snapshot.get("all_files") or [])
    shift_zips = sorted(snapshot.get("shift_zips") or [])
    negative_zips = sorted(snapshot.get("negative_zips") or [])
    sessions = sorted(
        {f"{d}/{g}" for d, g in (parse_shift_path(p) for p in shift_zips)}
    )

    if not prev_state:
        return {
            "current_revision": rev,
            "previous_revision": None,
            "resolved_via": snapshot.get("resolved_via", "hf_api"),
            "last_modified_utc": last_mod_str,
            "checked_at_utc": iso_utc(now),
            "hours_since_last_upload": hours_since_upload,
            "total_files": len(all_files),
            "shift_zip_count": len(shift_zips),
            "negative_zip_count": len(negative_zips),
            "sessions": sessions,
            "is_first_run": True,
            "is_new_revision": True,
            "session_boundary_detected": True,
            "boundary_reasons": ["initial_baseline_check"],
            "new_files": all_files,
            "removed_files": [],
            "new_sessions": sessions,
            "delta": None,
        }

    prev_rev = str(prev_state.get("last_revision") or "")
    prev_files = set(prev_state.get("files") or [])
    prev_sessions = set(prev_state.get("sessions") or [])
    cur_files_set = set(all_files)
    cur_sessions_set = set(sessions)

    new_files = sorted(cur_files_set - prev_files)
    removed_files = sorted(prev_files - cur_files_set)
    new_sessions = sorted(cur_sessions_set - prev_sessions)
    is_new_rev = bool(prev_rev and rev != prev_rev)

    reasons: List[str] = []
    if is_new_rev:
        reasons.append(f"new_hf_revision:{prev_rev[:10]}->{rev[:10]}")
    if new_sessions:
        reasons.append(f"new_sessions_detected:{len(new_sessions)}")
    if new_files and not is_new_rev:
        reasons.append(f"new_files_detected:{len(new_files)}")

    prev_sum = prev_state.get("summary") or {}
    prev_cls = prev_sum.get("by_class_total") or {}
    cur_cls = current_summary.get("by_class_total") or {}
    prev_cls_gold = prev_sum.get("by_class_gold") or {}
    cur_cls_gold = current_summary.get("by_class_gold") or {}

    delta = {
        "new_files_count": len(new_files),
        "removed_files_count": len(removed_files),
        "new_sessions_count": len(new_sessions),
        "unique_episodes": int(current_summary.get("unique_episodes", 0)) - int(prev_sum.get("unique_episodes", 0)),
        "gold_episodes": int(current_summary.get("gold_episodes", 0)) - int(prev_sum.get("gold_episodes", 0)),
        "review_episodes": int(current_summary.get("review_episodes", 0)) - int(prev_sum.get("review_episodes", 0)),
        "rejected_episodes": int(current_summary.get("rejected_episodes", 0)) - int(prev_sum.get("rejected_episodes", 0)),
        "raw_specimen_ids": int(current_summary.get("raw_specimen_ids", 0)) - int(prev_sum.get("raw_specimen_ids", 0)),
        "conservative_physical_specimens": int(current_summary.get("conservative_physical_specimens", 0)) - int(prev_sum.get("conservative_physical_specimens", 0)),
        "pause_cluster_60s_specimens": int(current_summary.get("pause_cluster_60s_specimens", 0)) - int(prev_sum.get("pause_cluster_60s_specimens", 0)),
        "batches": int(current_summary.get("batches", 0)) - int(prev_sum.get("batches", 0)),
        "gold_rate_pct_delta": round(
            float(current_summary.get("gold_rate_pct", 0.0)) - float(prev_sum.get("gold_rate_pct", 0.0)), 2
        ),
        "incomplete_release_rate_pct_delta": round(
            float(current_summary.get("incomplete_release_rate_pct", 0.0))
            - float(prev_sum.get("incomplete_release_rate_pct", 0.0)),
            2,
        ),
        "by_class_total": {
            cls: int(cur_cls.get(cls, 0)) - int(prev_cls.get(cls, 0))
            for cls in CANONICAL_SIX_CLASSES
        },
        "by_class_gold": {
            cls: int(cur_cls_gold.get(cls, 0)) - int(prev_cls_gold.get(cls, 0))
            for cls in CANONICAL_SIX_CLASSES
        },
    }

    return {
        "current_revision": rev,
        "previous_revision": prev_rev,
        "resolved_via": snapshot.get("resolved_via", "hf_api"),
        "last_modified_utc": last_mod_str,
        "checked_at_utc": iso_utc(now),
        "hours_since_last_upload": hours_since_upload,
        "total_files": len(all_files),
        "shift_zip_count": len(shift_zips),
        "negative_zip_count": len(negative_zips),
        "sessions": sessions,
        "is_first_run": False,
        "is_new_revision": is_new_rev,
        "session_boundary_detected": len(reasons) > 0,
        "boundary_reasons": reasons,
        "new_files": new_files,
        "removed_files": removed_files,
        "new_sessions": new_sessions,
        "delta": delta,
    }


# ---------------------------------------------------------------------------
# Target Comparison & Bilingual Recommendations (EN + Bahasa Indonesia)
# ---------------------------------------------------------------------------


def compute_target_gaps_and_recommendations(
    checks: Mapping[str, Any],
    targets: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare measured counts against targets and generate plain EN + ID recommendations."""
    spec = checks["check_01_specimens"]
    batches = checks["check_02_batches"]
    cls_bal = checks["check_03_class_balance"]
    qc = checks["check_04_qc_rates"]
    fingers = checks["check_05_finger_health"]
    inc_rel = checks["check_06_incomplete_release"]
    drift = checks["check_07_baseline_drift"]
    conf_glv = checks["check_09_operator_glove_confounding"]
    conf_bk = checks["check_10_bakery_batch_confounding"]
    lbl_con = checks["check_11_label_consistency"]
    neg = checks["check_12_negative_controls"]

    cls_targets: Dict[str, int] = dict(targets["class_specimen_targets"])
    min_batches = int(targets.get("min_batches_per_class", 3))
    min_sources = int(targets.get("min_sources_per_product", 3))

    per_class_gap: Dict[str, Dict[str, Any]] = {}
    for cls in CANONICAL_SIX_CLASSES:
        tgt = int(cls_targets.get(cls, 40))
        cs = spec["by_class"][cls]
        trusted = int(cs["trusted_physical_specimens"])
        conservative = int(cs["conservative_physical_specimens"])
        p60 = int(cs["pause_cluster_60s_estimate"])
        raw_ids = int(cs["raw_specimen_ids_gold"])
        b_cnt = int(batches["per_class_gold_batch_counts"].get(cls, 0))
        # Use trusted/conservative count so pinch-counter IDs NEVER falsely satisfy targets
        effective = trusted if not cs["is_estimate"] else conservative
        deficit = max(0, tgt - effective)
        per_class_gap[cls] = {
            "target_specimens": tgt,
            "trusted_specimens": trusted,
            "conservative_estimate": conservative,
            "pause_cluster_60s_estimate": p60,
            "raw_specimen_ids_gold": raw_ids,
            "is_estimate": bool(cs["is_estimate"]),
            "specimen_deficit_conservative": deficit,
            "target_batches": min_batches,
            "observed_gold_batches": b_cnt,
            "batch_deficit": max(0, min_batches - b_cnt),
            "gold_episodes": int(cls_bal["classes"][cls]["GOLD"]),
            "total_episodes": int(cls_bal["classes"][cls]["total"]),
        }

    en: List[str] = []
    id_recs: List[str] = []

    # 1. Bakery / source metadata & bakery-targeted advice (NEVER invent bakery names)
    observed_bakeries: List[str] = list(conf_bk.get("observed_bakeries") or [])
    if conf_bk.get("bakery_metadata_missing"):
        en.append(
            f"Record bakery/brand name, independent production batch ID, and true physical specimen ID "
            f"(not per-pinch auto-increment) on every shift: bakery metadata is currently missing across "
            f"all recordings (only constant placeholder site_id={list(conf_bk['observed_site_ids'].keys())}). "
            f"Target at least {min_sources} distinct bakeries/brands per product."
        )
        id_recs.append(
            f"Catat nama toko roti/merek, ID batch produksi independen, dan ID spesimen fisik yang sebenarnya "
            f"(bukan nomor otomatis per jepitan) di setiap shift: metadata toko roti saat ini kosong pada seluruh "
            f"rekaman (hanya placeholder site_id={list(conf_bk['observed_site_ids'].keys())}). "
            f"Targetkan minimal {min_sources} toko roti/merek berbeda per jenis produk."
        )
    else:
        # Real bakery names exist in data: emit concrete bakery-level stop/collect advice
        for bk, binfo in sorted(conf_bk.get("bakery_concentration", {}).items()):
            if binfo["episodes"] >= 10 and binfo["dominant_class_share_pct"] >= 80.0:
                dcls = binfo["dominant_class"]
                en.append(
                    f"Stop collecting only {CLASS_DISPLAY_EN.get(dcls, dcls)} from {bk} "
                    f"({binfo['dominant_class_share_pct']:.0f}% of {bk}'s recordings); diversify classes and sources."
                )
                id_recs.append(
                    f"Hentikan pengumpulan hanya {CLASS_DISPLAY_ID.get(dcls, dcls)} dari {bk} "
                    f"({binfo['dominant_class_share_pct']:.0f}% rekaman {bk}); perbanyak variasi kelas dan sumber toko."
                )
        for prod, bks in sorted(conf_bk.get("bakeries_per_product", {}).items()):
            if len(bks) < min_sources:
                need_src = min_sources - len(bks)
                en.append(
                    f"Add {need_src} more distinct bakery/brand source(s) for {PRODUCT_DISPLAY_EN.get(prod, prod)} "
                    f"(currently {len(bks)}: {', '.join(bks) or 'none'}; target >= {min_sources})."
                )
                id_recs.append(
                    f"Tambahkan {need_src} sumber toko roti/merek berbeda lagi untuk {PRODUCT_DISPLAY_ID.get(prod, prod)} "
                    f"(saat ini {len(bks)}: {', '.join(bks) or 'belum ada'}; target >= {min_sources})."
                )

    # 2. Class-by-class specimen & batch collection priorities
    # Sort classes by largest conservative specimen deficit descending, then lowest GOLD episodes
    ordered_classes = sorted(
        CANONICAL_SIX_CLASSES,
        key=lambda c: (-per_class_gap[c]["specimen_deficit_conservative"], per_class_gap[c]["gold_episodes"], c),
    )
    if spec["auto_increment_detected"]:
        en.append(
            f"Do NOT treat historical raw specimen IDs ({spec['raw_specimen_ids_gold']} GOLD IDs) as "
            f"independent loaves: {spec['auto_increment_batch_count']}/{batches['total_batches']} batches "
            f"auto-incremented specimen ID on every GOLD pinch. Collect verified independent physical specimens "
            f"(at most 3 accepted pinches per physical specimen under one fixed specimen ID)."
        )
        id_recs.append(
            f"JANGAN anggap ID spesimen historis ({spec['raw_specimen_ids_gold']} ID GOLD) sebagai roti fisik "
            f"yang independen: {spec['auto_increment_batch_count']}/{batches['total_batches']} batch menaikkan "
            f"ID spesimen secara otomatis di setiap jepitan GOLD. Kumpulkan spesimen fisik independen yang terverifikasi "
            f"(maksimal 3 jepitan diterima per spesimen fisik dengan satu ID spesimen tetap)."
        )

    need_en_parts: List[str] = []
    need_id_parts: List[str] = []
    any_est_deficit = False
    for cls in ordered_classes:
        g = per_class_gap[cls]
        if g["specimen_deficit_conservative"] > 0:
            tgt = g["target_specimens"]
            lo = g["conservative_estimate"]
            hi = g["pause_cluster_60s_estimate"]
            if g["is_estimate"]:
                any_est_deficit = True
                range_en = f"est. {lo}–{hi} of {tgt}"
                range_id = f"est. {lo}–{hi} dari {tgt}"
                b_en = f"; need {g['batch_deficit']} more batch(es)" if g["batch_deficit"] > 0 else ""
                b_id = f"; butuh {g['batch_deficit']} batch lagi" if g["batch_deficit"] > 0 else ""
                need_en_parts.append(
                    f"up to {g['specimen_deficit_conservative']} {CLASS_DISPLAY_EN[cls]} ({range_en}{b_en})"
                )
                need_id_parts.append(
                    f"hingga {g['specimen_deficit_conservative']} {CLASS_DISPLAY_ID[cls]} ({range_id}{b_id})"
                )
            else:
                b_en = f" (need {g['batch_deficit']} more batch(es))" if g["batch_deficit"] > 0 else ""
                b_id = f" (butuh {g['batch_deficit']} batch lagi)" if g["batch_deficit"] > 0 else ""
                need_en_parts.append(
                    f"{g['specimen_deficit_conservative']} {CLASS_DISPLAY_EN[cls]}{b_en}"
                )
                need_id_parts.append(
                    f"{g['specimen_deficit_conservative']} {CLASS_DISPLAY_ID[cls]}{b_id}"
                )
    if need_en_parts:
        if any_est_deficit:
            en.append(
                "Priority physical specimen collection deficits (upper bound — true historical physical specimen "
                "counts are unknown and lie between the conservative 1-per-batch lower bound and the 60s-pause "
                "heuristic, so these deficits are upper bounds rather than exact needs): we need "
                + "; ".join(need_en_parts)
                + "."
            )
            id_recs.append(
                "Prioritas kekurangan spesimen fisik (batas atas — jumlah spesimen fisik historis yang sebenarnya "
                "tidak diketahui dan berada di antara batas bawah konservatif 1-per-batch dan estimasi jeda 60 detik, "
                "sehingga angka ini adalah batas atas dan bukan kebutuhan pasti): kita membutuhkan "
                + "; ".join(need_id_parts)
                + "."
            )
        else:
            en.append(
                "Priority physical specimen collection deficits: we need "
                + "; ".join(need_en_parts)
                + "."
            )
            id_recs.append(
                "Prioritas kekurangan spesimen fisik: kita membutuhkan "
                + "; ".join(need_id_parts)
                + "."
            )

    # Flag over-represented class if imbalance is high (or if any canonical class is empty)
    imb_all = cls_bal.get("imbalance_ratio_all")
    if (isinstance(imb_all, (int, float)) and imb_all >= 1.8) or (
        cls_bal.get("has_empty_class_all") and cls_bal.get("total_in_six_classes", 0) > 0
    ):
        top_cls = max(CANONICAL_SIX_CLASSES, key=lambda c: cls_bal["classes"][c]["total"])
        bot_cls = min(CANONICAL_SIX_CLASSES, key=lambda c: cls_bal["classes"][c]["total"])
        en.append(
            f"Pause extra repeats on {CLASS_DISPLAY_EN[top_cls]} ({cls_bal['classes'][top_cls]['total']} episodes, "
            f"{cls_bal['classes'][top_cls]['share_all_pct']:.1f}% of dataset) until under-represented classes like "
            f"{CLASS_DISPLAY_EN[bot_cls]} ({cls_bal['classes'][bot_cls]['total']} episodes) catch up with new independent batches."
        )
        id_recs.append(
            f"Tunda pengulangan tambahan untuk {CLASS_DISPLAY_ID[top_cls]} ({cls_bal['classes'][top_cls]['total']} episode, "
            f"{cls_bal['classes'][top_cls]['share_all_pct']:.1f}% dataset) sampai kelas yang lebih sedikit seperti "
            f"{CLASS_DISPLAY_ID[bot_cls]} ({cls_bal['classes'][bot_cls]['total']} episode) mengejar dengan batch independen baru."
        )

    # 3. Stale-label inheritance / freshness-age violations
    if lbl_con["freshness_age_violation_batches"] > 0:
        bad_batches = ", ".join(v["batch_id"] for v in lbl_con["freshness_age_violations"][:4])
        en.append(
            f"Stop reusing previous-day FRESH batch IDs on later days: {lbl_con['freshness_age_violation_episodes']} "
            f"verified_fresh episodes across {lbl_con['freshness_age_violation_batches']} batch(es) ({bad_batches}) "
            f"were recorded on a later calendar day or >12h after batch start. Always open a new dated batch ID each day."
        )
        id_recs.append(
            f"Hentikan penggunaan ulang ID batch FRESH dari hari sebelumnya pada hari berikutnya: "
            f"{lbl_con['freshness_age_violation_episodes']} episode verified_fresh di "
            f"{lbl_con['freshness_age_violation_batches']} batch ({bad_batches}) direkam di hari berbeda atau >12 jam "
            f"setelah batch dimulai. Selalu buat ID batch baru bertanggal hari ini setiap shift."
        )

    # 4. Glove / operator confounding
    if conf_glv["warnings"]:
        dom_gloves = [
            g for g, info in conf_glv["glove_concentration"].items()
            if info["share_of_dataset_pct"] >= 80.0
        ]
        other_gloves = [
            g for g in sorted(conf_glv["glove_concentration"].keys())
            if g not in dom_gloves
        ]
        cls_glv_dom = conf_glv.get("class_glove_dominance") or {}
        if dom_gloves:
            dom_g = dom_gloves[0]
            dom_share = conf_glv["glove_concentration"][dom_g]["share_of_dataset_pct"]
            og_str_en = ", ".join(other_gloves) if other_gloves else "additional gloves"
            og_str_id = ", ".join(other_gloves) if other_gloves else "sarung tangan tambahan"
            single_glove_classes = [
                cls
                for cls in CANONICAL_SIX_CLASSES
                if cls_glv_dom.get(cls, {}).get("episodes", 0) > 0
                and cls_glv_dom.get(cls, {}).get("distinct_gloves") == 1
                and cls_glv_dom.get(cls, {}).get("dominant_glove") == dom_g
            ]
            if single_glove_classes:
                sg_en = ", ".join(CLASS_DISPLAY_EN.get(c, c) for c in single_glove_classes)
                sg_id = ", ".join(CLASS_DISPLAY_ID.get(c, c) for c in single_glove_classes)
                en_single = f" (and 100% of {sg_en})"
                id_single = f" (dan 100% {sg_id})"
            else:
                en_single = ""
                id_single = ""
            en.append(
                f"Reduce glove confounding: {dom_g} collected "
                f"{dom_share:.1f}% of episodes{en_single}. "
                f"Spread all 6 bread classes across {og_str_en} and record a separate operator_id."
            )
            id_recs.append(
                f"Kurangi bias sarung tangan (glove confounding): {dom_g} menyumbang "
                f"{dom_share:.1f}% rekaman{id_single}. "
                f"Sebarkan keenam kelas roti ke {og_str_id} dan catat operator_id terpisah."
            )
        else:
            sg_items_en: List[str] = []
            sg_items_id: List[str] = []
            for cls in CANONICAL_SIX_CLASSES:
                cinfo = cls_glv_dom.get(cls) or {}
                if cinfo.get("episodes", 0) >= 10 and cinfo.get("dominant_glove_share_pct", 0.0) >= 90.0:
                    sg_items_en.append(
                        f"{CLASS_DISPLAY_EN.get(cls, cls)} ({cinfo['dominant_glove_share_pct']:.0f}% on {cinfo['dominant_glove']})"
                    )
                    sg_items_id.append(
                        f"{CLASS_DISPLAY_ID.get(cls, cls)} ({cinfo['dominant_glove_share_pct']:.0f}% di {cinfo['dominant_glove']})"
                    )
            if sg_items_en:
                en.append(
                    "Reduce glove confounding: " + "; ".join(sg_items_en)
                    + ". Spread all 6 bread classes across multiple gloves and record a separate operator_id."
                )
                id_recs.append(
                    "Kurangi bias sarung tangan (glove confounding): " + "; ".join(sg_items_id)
                    + ". Sebarkan keenam kelas roti ke beberapa sarung tangan dan catat operator_id terpisah."
                )

    # 5. Incomplete release & sensor health
    if inc_rel["flagged_rate_pct"] >= 15.0:
        en.append(
            f"Fix incomplete_release rejections ({inc_rel['flagged_incomplete_release']}/{inc_rel['total_episodes']} = "
            f"{inc_rel['flagged_rate_pct']:.1f}%): instruct operators to completely open the hand and pause >=0.3s "
            f"after every squeeze before touching the next item."
        )
        id_recs.append(
            f"Perbaiki masalah pelepasan tidak sempurna / incomplete_release ({inc_rel['flagged_incomplete_release']}/"
            f"{inc_rel['total_episodes']} = {inc_rel['flagged_rate_pct']:.1f}%): minta operator membuka tangan sepenuhnya "
            f"dan jeda >=0,3 detik setelah setiap jepitan sebelum menyentuh roti berikutnya."
        )

    # Missing / flatline sensors by name (strictly within configured sensor sets — never flag
    # non-configured sensors like Thumb-Tip on Index/Middle/Ring/Little worker gloves)
    missing_issues_en: List[str] = []
    missing_issues_id: List[str] = []
    flatline_issues_en: List[str] = []
    flatline_issues_id: List[str] = []
    for fn, fs in sorted(fingers["by_sensor_name"].items()):
        m_cnt = int(fs.get("missing_from_configured_set_episodes", 0))
        if m_cnt > 0:
            missing_issues_en.append(f"{fn} missing from configured set in {m_cnt} episode(s)")
            missing_issues_id.append(f"{fn} hilang dari set terkonfigurasi di {m_cnt} episode")
        fl_cnt = int(fs.get("flatline_peak_fz_episodes", 0))
        if fl_cnt > 20 or (fs.get("present_episodes", 0) >= 10 and fs.get("flatline_rate_pct", 0.0) >= 5.0):
            flatline_issues_en.append(f"{fn} read <=0.05 N (flatline/no-contact) in {fl_cnt} episode(s)")
            flatline_issues_id.append(f"{fn} terbaca <=0,05 N (datar/tanpa kontak) di {fl_cnt} episode")

    if missing_issues_en or flatline_issues_en or fingers["under_4_finger_episodes"] > 0:
        parts_en: List[str] = []
        parts_id: List[str] = []
        if fingers["under_4_finger_episodes"] > 0:
            parts_en.append(f"{fingers['under_4_finger_episodes']} episodes had <4 fingers connected")
            parts_id.append(f"{fingers['under_4_finger_episodes']} episode hanya memiliki <4 jari terhubung")
        parts_en.extend(missing_issues_en)
        parts_id.extend(missing_issues_id)
        parts_en.extend(flatline_issues_en)
        parts_id.extend(flatline_issues_id)
        en.append(
            "Inspect fingertip sensors by name before each shift: "
            + "; ".join(parts_en)
            + ". Verify connectors and run open-hand tare calibration."
        )
        id_recs.append(
            "Periksa sensor ujung jari berdasarkan nama sebelum shift: "
            + "; ".join(parts_id)
            + ". Periksa kabel konektor dan jalankan kalibrasi tare tangan terbuka."
        )

    # 6. Negative controls
    if neg["deficit_shift_programme_total"] > 0:
        neg_parts_en = [
            f"{v['deficit_shift_programme']} {NEGATIVE_DISPLAY_EN[k]}"
            for k, v in sorted(neg["categories"].items())
            if v["deficit_shift_programme"] > 0
        ]
        neg_parts_id = [
            f"{v['deficit_shift_programme']} {NEGATIVE_DISPLAY_ID[k]}"
            for k, v in sorted(neg["categories"].items())
            if v["deficit_shift_programme"] > 0
        ]
        en.append(
            f"Collect negative controls ({neg['shift_programme_gold']}/{neg['target_total']} in shift programme; "
            f"{neg['legacy_baseline_391_total']} legacy baseline negatives in paper_bag_joint_391): "
            f"remaining shift-programme target is " + ", ".join(neg_parts_en) + "."
        )
        id_recs.append(
            f"Kumpulkan sampel kontrol negatif ({neg['shift_programme_gold']}/{neg['target_total']} di program shift; "
            f"{neg['legacy_baseline_391_total']} kontrol negatif lama di paper_bag_joint_391): "
            f"sisa target program shift adalah " + ", ".join(neg_parts_id) + "."
        )

    if drift["unloaded_finger_shear_gt_050_n_rate_pct"] >= 20.0:
        en.append(
            f"Re-tare gloves frequently to reduce baseline drift: {drift['unloaded_finger_shear_gt_050_n_episodes']} "
            f"episodes ({drift['unloaded_finger_shear_gt_050_n_rate_pct']:.1f}%) showed >0.50 N resting shear on unloaded fingers."
        )
        id_recs.append(
            f"Lakukan kalibrasi tare sarung tangan lebih sering untuk mengurangi drift baseline: "
            f"{drift['unloaded_finger_shear_gt_050_n_episodes']} episode "
            f"({drift['unloaded_finger_shear_gt_050_n_rate_pct']:.1f}%) menunjukkan gaya geser diam >0,50 N pada jari tanpa beban."
        )

    return {
        "target_source": targets.get("source_label"),
        "per_class_gaps": per_class_gap,
        "english": en,
        "bahasa_indonesia": id_recs,
    }


# ---------------------------------------------------------------------------
# Full Analysis Orchestrator & Markdown Report Renderer
# ---------------------------------------------------------------------------


def run_all_checks(
    snapshot: Mapping[str, Any],
    targets: Mapping[str, Any],
    prev_state: Optional[Mapping[str, Any]],
    now: datetime,
) -> Dict[str, Any]:
    episodes = snapshot["unique_episodes"]
    c1 = compute_specimen_metrics(episodes)
    c2 = compute_batch_metrics(episodes)
    c3 = compute_class_balance(episodes)
    c4 = compute_qc_rates(episodes)
    c5 = compute_finger_health_metrics(episodes)
    c6 = compute_incomplete_release_metrics(episodes)
    c7 = compute_baseline_drift_metrics(episodes)
    c8 = compute_duplicate_metrics(
        snapshot["archive_occurrences"],
        snapshot["unique_meta_records"],
        snapshot["sha_occurrences"],
        episodes,
    )
    c9 = compute_operator_glove_confounding(episodes)
    c10 = compute_bakery_batch_confounding(episodes)
    c11 = compute_label_consistency_metrics(episodes)
    c12 = compute_negative_control_metrics(
        episodes,
        snapshot.get("legacy_rows") or [],
        targets,
        negative_episodes=snapshot.get("negative_episodes") or (),
    )

    current_summary = {
        "unique_episodes": len(episodes),
        "gold_episodes": c4["overall"]["GOLD"],
        "review_episodes": c4["overall"]["REVIEW"],
        "rejected_episodes": c4["overall"]["REJECTED"],
        "gold_rate_pct": c4["overall"]["gold_rate_pct"],
        "incomplete_release_rate_pct": c6["flagged_rate_pct"],
        "raw_specimen_ids": c1["raw_specimen_ids_all"],
        "conservative_physical_specimens": c1["best_estimate_conservative_lower_bound"],
        "pause_cluster_60s_specimens": c1["best_estimate_pause_cluster_60s"],
        "batches": c2["total_batches"],
        "by_class_total": {cls: c3["classes"][cls]["total"] for cls in CANONICAL_SIX_CLASSES},
        "by_class_gold": {cls: c3["classes"][cls]["GOLD"] for cls in CANONICAL_SIX_CLASSES},
    }
    c13 = compute_hf_sync_metrics(snapshot, prev_state, current_summary, now)

    checks = {
        "check_01_specimens": c1,
        "check_02_batches": c2,
        "check_03_class_balance": c3,
        "check_04_qc_rates": c4,
        "check_05_finger_health": c5,
        "check_06_incomplete_release": c6,
        "check_07_baseline_drift": c7,
        "check_08_duplicates": c8,
        "check_09_operator_glove_confounding": c9,
        "check_10_bakery_batch_confounding": c10,
        "check_11_label_consistency": c11,
        "check_12_negative_controls": c12,
        "check_13_hf_sync": c13,
    }
    recs = compute_target_gaps_and_recommendations(checks, targets)

    return {
        "schema": "paxini_qc_monitor_report_v1",
        "script_version": SCRIPT_VERSION,
        "repo": DEFAULT_REPO,
        "checked_at_utc": iso_utc(now),
        "revision": snapshot["revision"],
        "last_modified_utc": snapshot.get("last_modified", ""),
        "target_source": targets.get("source_label"),
        "skipped_protected_files": snapshot.get("skipped_protected_files") or [],
        "summary": current_summary,
        "checks": checks,
        "recommendations": recs,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    c = report["checks"]
    c1 = c["check_01_specimens"]
    c2 = c["check_02_batches"]
    c3 = c["check_03_class_balance"]
    c4 = c["check_04_qc_rates"]
    c5 = c["check_05_finger_health"]
    c6 = c["check_06_incomplete_release"]
    c7 = c["check_07_baseline_drift"]
    c8 = c["check_08_duplicates"]
    c9 = c["check_09_operator_glove_confounding"]
    c10 = c["check_10_bakery_batch_confounding"]
    c11 = c["check_11_label_consistency"]
    c12 = c["check_12_negative_controls"]
    c13 = c["check_13_hf_sync"]
    recs = report["recommendations"]

    lines: List[str] = []
    lines.append("# PaXini GEN4 Continuous Data Quality Report (DOT-133 Section 9)")
    lines.append("")
    lines.append(f"- **Dataset:** `{report['repo']}`")
    lines.append(f"- **Revision:** `{c13['current_revision']}` (via `{c13['resolved_via']}`)")
    lines.append(f"- **Last HF Upload (UTC):** `{c13['last_modified_utc'] or 'unknown'}` ({c13['hours_since_last_upload']} hours ago)")
    lines.append(f"- **Checked At (UTC):** `{c13['checked_at_utc']}`")
    lines.append(f"- **Target Source:** {report['target_source']}")
    lines.append(
        f"- **Session Boundary:** `{'YES' if c13['session_boundary_detected'] else 'NO'}` "
        f"(new_revision=`{c13['is_new_revision']}`, reasons=`{', '.join(c13['boundary_reasons']) or 'none'}`)"
    )
    lines.append("")

    # Delta section if previous state existed
    lines.append("## 13. HF Sync Confirmation & Session-Boundary Delta")
    if c13["is_first_run"]:
        lines.append(f"- Initial baseline scan: `{c13['total_files']}` files (`{c13['shift_zip_count']}` shift zips, `{len(c13['sessions'])}` sessions).")
    else:
        d = c13["delta"]
        lines.append(f"- Previous revision: `{c13['previous_revision']}` -> Current: `{c13['current_revision']}`")
        lines.append(
            f"- Files delta: `+{d['new_files_count']}` added, `-{d['removed_files_count']}` removed; "
            f"New sessions: `{d['new_sessions_count']}` ({', '.join(c13['new_sessions']) or 'none'})"
        )
        lines.append(
            f"- Recordings delta: `{d['unique_episodes']:+d}` unique episodes "
            f"(`{d['gold_episodes']:+d}` GOLD, `{d['review_episodes']:+d}` REVIEW, `{d['rejected_episodes']:+d}` REJECTED)"
        )
        lines.append(
            f"- Specimens / Batches delta: `{d['raw_specimen_ids']:+d}` raw IDs, "
            f"`{d['conservative_physical_specimens']:+d}` conservative physical specimens, "
            f"`{d['pause_cluster_60s_specimens']:+d}` 60s-pause clusters, `{d['batches']:+d}` batches"
        )
        lines.append(
            f"- QC rate delta: GOLD `{d['gold_rate_pct_delta']:+.2f} pp`, "
            f"incomplete_release `{d['incomplete_release_rate_pct_delta']:+.2f} pp`"
        )
        cls_deltas = ", ".join(
            f"{cls}: {d['by_class_total'][cls]:+d} ({d['by_class_gold'][cls]:+d} GOLD)"
            for cls in CANONICAL_SIX_CLASSES
            if d["by_class_total"][cls] != 0 or d["by_class_gold"][cls] != 0
        )
        lines.append(f"- Per-class delta: {cls_deltas or 'no change'}")
    lines.append("")

    # Recommendations right near the top for operators
    lines.append("## Recommendations (English)")
    for idx, item in enumerate(recs["english"], 1):
        lines.append(f"{idx}. {item}")
    lines.append("")

    lines.append("## Rekomendasi Pengumpulan Data (Bahasa Indonesia)")
    for idx, item in enumerate(recs["bahasa_indonesia"], 1):
        lines.append(f"{idx}. {item}")
    lines.append("")

    # Checks 1-3: Specimens, Batches, Class Balance & Targets
    lines.append("## 1-3. Unique Physical Specimens, Independent Batches & Class Balance")
    if c1["is_estimate"]:
        lines.append(
            f"> **ESTIMATE WARNING:** Per-pinch auto-incrementing specimen IDs detected in "
            f"**{c1['auto_increment_batch_count']}/{c2['total_batches']}** batches. "
            f"Raw IDs (`{c1['raw_specimen_ids_all']}` total / `{c1['raw_specimen_ids_gold']}` GOLD) are "
            f"**UNTRUSTED** as independent physical loaves. Conservative lower bound = "
            f"`{c1['best_estimate_conservative_lower_bound']}` (1 per batch); 60s-pause cluster heuristic = "
            f"`{c1['best_estimate_pause_cluster_60s']}`; 300s-pause cluster heuristic = `{c1['best_estimate_pause_cluster_300s']}`."
        )
        lines.append("")
    lines.append(
        "| Class | Unique Eps | GOLD | Share (All) | Batches (Tgt) | Raw IDs (GOLD) | Conservative Est. (Tgt) | Deficit | 60s-Pause Est. |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cls in CANONICAL_SIX_CLASSES:
        cb = c3["classes"][cls]
        gap = recs["per_class_gaps"][cls]
        est_mark = "*" if gap["is_estimate"] else ""
        lines.append(
            f"| `{cls}` | {cb['total']} | {cb['GOLD']} | {cb['share_all_pct']:.1f}% | "
            f"{gap['observed_gold_batches']} ({gap['target_batches']}) | {gap['raw_specimen_ids_gold']} | "
            f"{gap['conservative_estimate']}{est_mark} ({gap['target_specimens']}) | "
            f"{gap['specimen_deficit_conservative']} | {gap['pause_cluster_60s_estimate']}{est_mark} |"
        )
    lines.append("")
    imb_all_str = (
        f"{c3['imbalance_ratio_all']}x"
        if c3["imbalance_ratio_all"] is not None
        else ("undefined (empty class)" if c3.get("has_empty_class_all") else "N/A")
    )
    imb_gold_str = (
        f"{c3['imbalance_ratio_gold']}x"
        if c3["imbalance_ratio_gold"] is not None
        else ("undefined (empty class)" if c3.get("has_empty_class_gold") else "N/A")
    )
    lines.append(
        f"- Imbalance ratio (max/min across 6 classes): All=`{imb_all_str}`, GOLD=`{imb_gold_str}`."
    )
    lines.append(f"- Estimation method: {c1['estimation_method']}")
    lines.append("")

    # Check 4: Acceptance & Rejection Rates
    ov = c4["overall"]
    lines.append("## 4. Acceptance & Rejection Rates (GOLD / REVIEW / REJECTED)")
    lines.append(
        f"- **Overall (`n={ov['total']}`):** GOLD `{ov['GOLD']}` ({ov['gold_rate_pct']:.1f}%), "
        f"REVIEW `{ov['REVIEW']}` ({ov['review_rate_pct']:.1f}%), "
        f"REJECTED `{ov['REJECTED']}` ({ov['rejected_rate_pct']:.1f}%)."
    )
    top_r = ", ".join(f"`{k}`: {v}" for k, v in list(ov["top_reasons"].items())[:8]) or "none"
    lines.append(f"- **Top QC reason codes:** {top_r}")
    lines.append("")
    lines.append("| Scope | Total | GOLD (%) | REVIEW (%) | REJECTED (%) | Top Reason |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
    for g, st in c4["by_glove"].items():
        tr = next(iter(st["top_reasons"].items()), ("none", 0))
        lines.append(
            f"| Glove `{g}` | {st['total']} | {st['GOLD']} ({st['gold_rate_pct']:.1f}%) | "
            f"{st['REVIEW']} ({st['review_rate_pct']:.1f}%) | {st['REJECTED']} ({st['rejected_rate_pct']:.1f}%) | "
            f"`{tr[0]}` ({tr[1]}) |"
        )
    for day, st in c4["by_day"].items():
        tr = next(iter(st["top_reasons"].items()), ("none", 0))
        lines.append(
            f"| Day `{day}` | {st['total']} | {st['GOLD']} ({st['gold_rate_pct']:.1f}%) | "
            f"{st['REVIEW']} ({st['review_rate_pct']:.1f}%) | {st['REJECTED']} ({st['rejected_rate_pct']:.1f}%) | "
            f"`{tr[0]}` ({tr[1]}) |"
        )
    lines.append("")

    # Check 5: Missing or Dead Fingers
    lines.append("## 5. Missing or Dead Fingers (By Sensor Name)")
    lines.append(
        f"- Episodes with `<4` connected fingers: `{c5['under_4_finger_episodes']}` ({c5['under_4_finger_rate_pct']:.1f}%); "
        f"explicit `sensor_faults`: `{c5['sensor_fault_episodes']}`."
    )
    not_cfg_notes = [
        f"`{fn}` ({fs['not_in_configured_set_episodes']} eps)"
        for fn, fs in sorted(c5["by_sensor_name"].items())
        if fs.get("not_in_configured_set_episodes", 0) > 0
    ]
    if not_cfg_notes:
        lines.append(
            f"- Sensors not in configured 4-finger sensor set (not counted as faults): {', '.join(not_cfg_notes)}."
        )
    lines.append(
        "| Sensor Name | Present Eps (%) | Missing From Config | Not In Config Set | Explicit Dead Flag | Flatline <=0.05 N (%) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for fn, fs in c5["by_sensor_name"].items():
        lines.append(
            f"| `{fn}` | {fs['present_episodes']} ({fs['present_rate_pct']:.1f}%) | "
            f"{fs['missing_from_configured_set_episodes']} | {fs['not_in_configured_set_episodes']} | "
            f"{fs['explicit_dead_flag_episodes']} | "
            f"{fs['flatline_peak_fz_episodes']} ({fs['flatline_rate_pct']:.1f}%) |"
        )
    lines.append("")

    # Check 6 & 7: Incomplete Release & Baseline Drift
    lines.append("## 6-7. Incomplete Release & Baseline Drift")
    lines.append(
        f"- **Incomplete release:** `{c6['flagged_incomplete_release']}/{c6['total_episodes']}` "
        f"({c6['flagged_rate_pct']:.1f}%); tail Fz median=`{c6['tail_fz_median_n']} N`, "
        f"p90=`{c6['tail_fz_p90_n']} N`, max=`{c6['tail_fz_max_n']} N`."
    )
    lines.append(
        f"- **Baseline drift:** `diagnostics.baseline_offset_n` max=`{c7['diagnostic_baseline_offset_n_max']}` "
        f"(`invalid_calibration`={c7['invalid_calibration_reason_count']}, `calibration_valid=False`={c7['calibration_valid_false_count']}). "
        f"Proxy signals: min-Fz floor >0.45 N in `{c7['min_fz_floor_gt_045_n_count']}` ({c7['min_fz_floor_gt_045_n_rate_pct']:.1f}%); "
        f"unloaded-finger resting shear >0.50 N in `{c7['unloaded_finger_shear_gt_050_n_episodes']}` "
        f"({c7['unloaded_finger_shear_gt_050_n_rate_pct']:.1f}%), >1.00 N in `{c7['unloaded_finger_shear_gt_100_n_episodes']}`."
    )
    lines.append(f"- Note: {c7['method_note']}")
    lines.append("")

    # Check 8: Duplicates
    lines.append("## 8. Duplicate Recordings")
    lines.append(
        f"- Archive entries across `{c13['shift_zip_count']}` shift zips: `{c8['total_archive_meta_entries']}` -> "
        f"`{c8['unique_meta_crc_entries']}` unique meta CRC entries -> `{c8['unique_tactile_recordings']}` unique tactile hashes "
        f"(`{c8['cross_archive_cumulative_snapshot_duplicates']}` cumulative-snapshot duplicates)."
    )
    lines.append(
        f"- Duplicate content-hash groups across distinct meta files: `{c8['duplicate_content_hash_groups']}` "
        f"(cross-session: `{c8['cross_session_content_hash_duplicates']}`); "
        f"same-session episode_id collisions: `{c8['same_session_episode_id_collisions']}`; "
        f"bare `episode_id` reused across different sessions: `{c8['cross_session_bare_episode_id_reuses']}`."
    )
    lines.append("")

    # Check 9 & 10: Confounding
    lines.append("## 9-10. Operator/Glove & Bakery/Batch Confounding")
    lines.append(
        f"- **Glove x Class:** Cramér's V=`{c9['glove_class_cramers_v_all']}` (GOLD=`{c9['glove_class_cramers_v_gold']}`), "
        f"NMI=`{c9['glove_class_nmi_all']}`; `operator_id == device_id` in `{c9['operator_equals_device_pct']:.1f}%` of episodes."
    )
    for w in c9["warnings"]:
        lines.append(f"  - WARNING: {w}")
    lines.append(
        f"- **Bakery / Batch x Class:** distinct bakeries=`{c10['distinct_bakeries']}` "
        f"(bakery metadata missing=`{c10['bakery_metadata_missing']}`, site_ids=`{c10['observed_site_ids']}`); "
        f"batch x class Cramér's V=`{c10['batch_class_cramers_v']}`."
    )
    for w in c10["warnings"]:
        lines.append(f"  - WARNING: {w}")
    lines.append("")

    # Check 11: Label Consistency
    lines.append("## 11. Label Consistency & Stale-Label Inheritance")
    lines.append(
        f"- Specimen label conflicts: `{c11['specimen_label_conflicts_count']}`; "
        f"Batch label conflicts: `{c11['batch_label_conflicts_count']}`; "
        f"Batch-name vs label mismatches: `{c11['batch_name_label_mismatches_count']}`."
    )
    lines.append(
        f"- **Freshness/age violations (`verified_fresh` recorded on later day or >12h after batch start):** "
        f"`{c11['freshness_age_violation_episodes']}` episodes across `{c11['freshness_age_violation_batches']}` batch(es)."
    )
    for v in c11["freshness_age_violations"]:
        lines.append(
            f"  - `{v['batch_id']}` (batch date `{v['batch_date']}`, recorded `{', '.join(v['recording_dates'])}`): "
            f"{v['late_fresh_episodes']}/{v['total_fresh_episodes']} late fresh episodes (max `{v['max_hours_since_batch_date_utc']}h`)."
        )
    lines.append(
        f"- **Stale-label inheritance symptoms (batches spanning multiple days or >6h idle gaps):** "
        f"`{c11['stale_label_inheritance_symptom_batches']}` batch(es)."
    )
    lines.append("")

    # Check 12: Negative Controls
    lines.append("## 12. Negative-Control Coverage")
    lines.append(
        f"- Shift/isolated programme negatives: `{c12['shift_programme_gold']}/{c12['target_total']}` GOLD "
        f"(`{c12['shift_programme_total']}` total; including `{c12.get('isolated_negative_gold', 0)}` GOLD / "
        f"`{c12.get('isolated_negative_total', 0)}` total from isolated `negatives/` archives); "
        f"legacy `paper_bag_joint_391` baseline negatives: `{c12['legacy_baseline_391_total']}`."
    )
    lines.append("| Category | Target | Programme GOLD | Isolated GOLD | Legacy 391 | Deficit |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for cat, nv in c12["categories"].items():
        lines.append(
            f"| `{cat}` | {nv['target']} | {nv['shift_gold']} | {nv.get('isolated_gold', 0)} | "
            f"{nv['legacy_baseline_391']} | {nv['deficit_shift_programme']} |"
        )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# State Persistence & CLI
# ---------------------------------------------------------------------------


def load_state(state_path: Path) -> Optional[Dict[str, Any]]:
    if not state_path.exists():
        return None
    try:
        obj = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and obj.get("last_revision"):
            return obj
    except Exception:
        return None
    return None


def build_next_state(
    report: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    prev_state: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    c13 = report["checks"]["check_13_hf_sync"]
    prev_boundaries = list((prev_state or {}).get("recent_boundaries") or [])
    if c13["session_boundary_detected"]:
        prev_boundaries.append(
            {
                "at_utc": report["checked_at_utc"],
                "from_revision": c13["previous_revision"],
                "to_revision": c13["current_revision"],
                "reasons": c13["boundary_reasons"],
                "delta": c13["delta"],
            }
        )
        prev_boundaries = prev_boundaries[-25:]

    return {
        "schema": "paxini_qc_monitor_state_v1",
        "script_version": SCRIPT_VERSION,
        "repo": report["repo"],
        "last_revision": c13["current_revision"],
        "last_modified_utc": c13["last_modified_utc"],
        "last_checked_at_utc": report["checked_at_utc"],
        "files": sorted(snapshot.get("all_files") or []),
        "sessions": c13["sessions"],
        "summary": report["summary"],
        "recent_boundaries": prev_boundaries,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic, idempotent, stateful QC monitor for YiChuLau/paxini-paper-bag-tactile-91hz."
    )
    p.add_argument("--repo", default=DEFAULT_REPO, help="Public Hugging Face dataset repo id.")
    p.add_argument("--revision", default=None, help="Optional git revision SHA to analyse (default: latest).")
    p.add_argument(
        "--state",
        default=resolve_default_state_path(),
        help="Path to persistent monitor state JSON.",
    )
    p.add_argument("--targets", default=DEFAULT_TARGETS_PATH, help="Targets JSON/MD file or DATA-PROGRAMME dir.")
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Local cache dir (default: <state_dir>/qc_monitor_cache).",
    )
    p.add_argument("--json-out", default=None, help="Optional path to write structured JSON report.")
    p.add_argument("--report-out", default=None, help="Optional path to write Markdown report (EN + ID).")
    p.add_argument("--no-write", action="store_true", help="Dry run: do not modify the state file.")
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress full Markdown report on stdout; print a one-line status trace instead.",
    )
    p.add_argument("--workers", type=int, default=16, help="Concurrent HTTP Range fetch workers (default: 16).")
    p.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds (default: 30).")
    p.add_argument("--now-utc", default=None, help="Optional ISO-8601 UTC timestamp override for determinism.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    state_path = Path(args.state)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (state_path.parent / "qc_monitor_cache")

    try:
        now = utc_now(args.now_utc)
        targets = load_targets(args.targets)
        prev_state = load_state(state_path)
        rev_info = resolve_hf_revision(
            args.repo,
            args.revision,
            cache_dir,
            timeout=args.timeout,
        )
        snapshot = load_dataset_snapshot(
            args.repo,
            rev_info,
            cache_dir,
            workers=args.workers,
            timeout=args.timeout,
        )
        report = run_all_checks(snapshot, targets, prev_state, now)
        report["repo"] = args.repo
        markdown = render_markdown_report(report)

        if args.json_out:
            atomic_write_json(Path(args.json_out), report)
        if args.report_out:
            atomic_write_text(Path(args.report_out), markdown)
        if not args.no_write:
            next_state = build_next_state(report, snapshot, prev_state)
            atomic_write_json(state_path, next_state)

        if args.quiet:
            c13 = report["checks"]["check_13_hf_sync"]
            s = report["summary"]
            sys.stdout.write(
                f"qc_monitor status=OK rev={c13['current_revision']} "
                f"session_boundary={'YES' if c13['session_boundary_detected'] else 'NO'} "
                f"new_rev={c13['is_new_revision']} episodes={s['unique_episodes']} "
                f"gold={s['gold_episodes']} exit=0\n"
            )
        else:
            sys.stdout.write(markdown)
            if not markdown.endswith("\n"):
                sys.stdout.write("\n")
        return 0

    except MonitorNetworkError as exc:
        sys.stderr.write(f"[qc_monitor] ERROR: Hugging Face unreachable (state preserved): {exc}\n")
        return 2
    except Exception as exc:
        sys.stderr.write(f"[qc_monitor] ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
