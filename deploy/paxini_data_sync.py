#!/usr/bin/env python3
"""Paxini Data Sync Daemon (invoked by paxini-data-sync.timer every 5m under dataset.lock).

Discovers completed shift uploads from the configured Hugging Face dataset repo
(default: public ``YiChuLau/paxini-paper-bag-tactile-91hz`` — tokenless pull supported;
private dataset repos continue to require a valid HF token). Validates & deduplicates
archives (supporting both root and nested ``<fingers>/manifest.json`` written by Worker Mode),
reconciles episodes and ``corrections.jsonl`` **across all append-only archives** using
canonical tactile SHA-256 grouping, mutation/tombstone occurrence ranking, and chronological
corrections (so post-upload undos tombstone earlier zips and out-of-order-hash corrections
always win), tracks both legacy unique specimens and schema v2 per-task data gate readiness,
computes deterministic dataset hashes, and writes ``sync_state.json`` + JSONL logs.
Never prints secrets.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile

from paxini_grip.blind_classifier import _apply_authoritative_correction
from paxini_grip.episode_qc import (
    is_production_eligible_provenance,
    normalize_source_provenance,
)
from paxini_grip.hf_sync import (
    CredentialRole,
    DEFAULT_PUBLIC_DATASET_REPO,
    is_public_dataset_repo,
    load_hf_token,
    pull_all_shifts,
)
from paxini_grip.task_schema import (
    CANONICAL_TASK_NAMES,
    evaluate_task_data_gate,
)
from paxini_grip.task_training import compute_task_data_gate_counts_needed
from paxini_grip.worker_collection_schema import (
    evaluate_training_eligibility_by_task,
    upgrade_legacy_record,
)

BLOCKED_DATASET_REPOS = {
    "yichulau/paxini-tacnet-91hz",
}
VALID_TRUST_TIERS = {"GOLD", "SILVER"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_sync_hf_token() -> Optional[str]:
    """Resolve central training / generic HF token (env or .env); None when absent."""
    return load_hf_token(role=CredentialRole.CENTRAL_TRAINING, worker_context=False)


def _has_valid_hf_token() -> bool:
    return _resolve_sync_hf_token() is not None


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json_gz(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=raw_fh) as gz_fh:
                text_fh = io.TextIOWrapper(gz_fh, encoding="utf-8", newline="\n")
                try:
                    json.dump(data, text_fh, separators=(",", ":"))
                    text_fh.flush()
                finally:
                    text_fh.detach()
            raw_fh.flush()
            os.fsync(raw_fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _join_zip_rel(prefix: str, rel: str) -> str:
    rel_clean = str(rel or "").lstrip("/")
    if not prefix:
        return rel_clean
    return f"{prefix}/{rel_clean}"


_ARCHIVE_CACHE_SCHEMA = "paxini_archive_inspect_cache_v1"
_HEAVY_UNUSED_META_KEYS = ("calibrated_wrench_n",)

_SLIM_META_SCALAR_KEYS: Tuple[str, ...] = (
    "schema",
    "schema_version",
    "collection_quality_schema_version",
    "recorded_at_utc",
    "episode_id",
    "original_recording_id",
    "physical_specimen_id",
    "specimen_id",
    "sample_id",
    "source_specimen_id",
    "batch_id",
    "production_batch_id",
    "session_id",
    "shift_id",
    "raw_tactile_sha256",
    "content_sha256",
    "active_contact_tactile_sha256",
    "source_provenance",
    "original_source_provenance",
    "excluded_from_training",
    "ground_truth_status",
    "trust_tier",
    "was_correction",
    "corrected_at_utc",
    "undone_at_utc",
    "invalidated_at_utc",
    "product_identity",
    "freshness",
    "proofing_condition",
    "texture_firmness",
    "label_source",
    "ground_truth_source",
    "label_provenance",
    "verified_condition",
    "ground_truth_label",
    "object_label",
    "product_id",
    "label",
)

_SLIM_PROVENANCE_KEYS: Tuple[str, ...] = (
    "source_provenance",
    "original_source_provenance",
    "raw_tactile_sha256",
    "active_contact_tactile_sha256",
    "source_specimen_id",
)

_SLIM_RAW_MEAS_KEYS: Tuple[str, ...] = (
    "raw_tactile_sha256",
    "content_sha256",
    "active_contact_tactile_sha256",
)

_SLIM_CORR_ENTRY_KEYS: Tuple[str, ...] = (
    "correction_id",
    "timestamp_utc",
    "field",
    "old_value",
    "new_value",
    "old_label",
    "new_label",
    "reason",
    "actor_pseudonym",
    "supervisor_id",
    "actor",
    "label_source",
)


def _slim_episode_meta(raw: Mapping[str, Any], *, include_embedded_wcr: bool = True) -> Dict[str, Any]:
    """Keep ONLY the slim metadata fields needed for cross-archive reconciliation & task gating.

    Drops bulk per-frame arrays (``calibrated_wrench_n``) and ~50 unused diagnostic/UI/PII keys
    (``derived_features``, ``quality``, ``prediction``, ``finger_configuration``, ``tensors``, etc.)
    while preserving key-presence semantics required by fail-closed provenance and schema v2 checks.
    """
    slim: Dict[str, Any] = {}
    for k in _SLIM_META_SCALAR_KEYS:
        if k in raw:
            slim[k] = raw[k]

    prov = raw.get("provenance")
    if isinstance(prov, Mapping):
        slim_prov = {k: prov[k] for k in _SLIM_PROVENANCE_KEYS if k in prov}
        if slim_prov:
            slim["provenance"] = slim_prov

    raw_meas = raw.get("raw_tactile_measurements")
    if isinstance(raw_meas, Mapping):
        slim_rm = {k: raw_meas[k] for k in _SLIM_RAW_MEAS_KEYS if k in raw_meas}
        if slim_rm:
            slim["raw_tactile_measurements"] = slim_rm

    if "data_quality_status" in raw:
        dqs = raw["data_quality_status"]
        if isinstance(dqs, Mapping):
            slim_dqs: Dict[str, Any] = {}
            if "status" in dqs:
                slim_dqs["status"] = dqs["status"]
            if "training_eligible" in dqs:
                slim_dqs["training_eligible"] = dqs["training_eligible"]
            slim["data_quality_status"] = slim_dqs
        else:
            slim["data_quality_status"] = dqs

    cal = raw.get("calibration_and_sensor_health")
    if isinstance(cal, Mapping) and "calibration_valid" in cal:
        slim["calibration_and_sensor_health"] = {"calibration_valid": bool(cal["calibration_valid"])}

    extra_lbls = raw.get("extra_task_labels")
    if isinstance(extra_lbls, Mapping) and extra_lbls:
        slim["extra_task_labels"] = dict(extra_lbls)

    phys_props = raw.get("physical_properties")
    if isinstance(phys_props, Mapping) and phys_props:
        slim["physical_properties"] = dict(phys_props)

    for list_key in ("correction_history", "label_corrections"):
        entries = raw.get(list_key)
        if isinstance(entries, list) and entries:
            slim_entries = []
            for item in entries:
                if isinstance(item, Mapping):
                    slim_entries.append({k: item[k] for k in _SLIM_CORR_ENTRY_KEYS if k in item})
            if slim_entries:
                slim[list_key] = slim_entries

    if include_embedded_wcr:
        wcr = raw.get("worker_collection_record")
        if (
            isinstance(wcr, Mapping)
            and wcr.get("schema") == "paxini_worker_collection_v2"
            and str(wcr.get("schema_version") or "") == "2.0.0"
        ):
            slim["worker_collection_record"] = _slim_episode_meta(wcr, include_embedded_wcr=False)

    return slim


def _resolve_episode_meta(
    zf: zipfile.ZipFile,
    names: Set[str],
    ep: Dict[str, Any],
    npz_ref: str,
    prefix: str,
) -> Dict[str, Any]:
    """Merge per-episode *_meta.json (if present in zip) with manifest row and slim immediately.

    Drops bulk per-frame arrays (``calibrated_wrench_n``) and unused metadata keys before
    retaining records so scanning hundreds of cumulative shift zips stays within a tiny
    bounded memory footprint.
    """
    merged = _slim_episode_meta(ep)
    candidates: List[str] = []
    if ep.get("meta_file"):
        candidates.append(_join_zip_rel(prefix, str(ep["meta_file"])))
        candidates.append(str(ep["meta_file"]))
    if npz_ref and npz_ref.endswith(".npz"):
        candidates.append(npz_ref[:-4] + "_meta.json")
    for cand in candidates:
        if cand in names:
            try:
                per_ep = json.loads(zf.read(cand))
                if isinstance(per_ep, dict):
                    merged.update(_slim_episode_meta(per_ep))
            except Exception:
                pass
            break
    return merged


def _load_zip_corrections(
    zf: zipfile.ZipFile,
    names: Set[str],
    *,
    zpath_str: str,
    is_baseline: bool,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    corr_files = sorted(n for n in names if n == "corrections.jsonl" or n.endswith("/corrections.jsonl"))
    for cf in corr_files:
        corr_prefix = cf.rsplit("/", 1)[0] if "/" in cf else ""
        try:
            raw_text = zf.read(cf).decode("utf-8")
        except Exception:
            continue
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                rec = dict(obj)
                rec["_zpath"] = zpath_str
                rec["_prefix"] = corr_prefix
                rec["_is_baseline"] = bool(is_baseline)
                records.append(rec)
    return records


def _read_zip_packed_at(zf: zipfile.ZipFile, names: Set[str]) -> str:
    for cand in ("shift_meta.json",):
        if cand in names:
            try:
                raw = json.loads(zf.read(cand))
                if isinstance(raw, dict):
                    return str(raw.get("packed_at_utc") or "")
            except Exception:
                pass
    return ""


def _inspect_zip(
    zpath: Path,
    *,
    is_baseline: bool = False,
    zip_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate zip structure (root or nested manifests) and extract slim occurrences & corrections.

    Does NOT discard undone/invalidated/unverified occurrences here so cross-archive reconciliation
    in ``run_data_sync()`` can properly tombstone earlier active copies across append-only shift zips.
    """
    if not zipfile.is_zipfile(zpath):
        return {"valid": False, "error": "not_a_zip"}
    zpath_str = str(zpath)
    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            manifest_entries: List[Tuple[str, str]] = []
            for root_cand in ("merged_manifest.json", "manifest.json"):
                if root_cand in names:
                    manifest_entries.append(("", root_cand))
                    break
            if not manifest_entries:
                nested = sorted(
                    n
                    for n in names
                    if (n.endswith("/manifest.json") or n.endswith("/merged_manifest.json"))
                    and not n.startswith("__MACOSX/")
                )
                seen_dirs: Set[str] = set()
                for n in nested:
                    parent = n.rsplit("/", 1)[0]
                    if parent in seen_dirs:
                        continue
                    seen_dirs.add(parent)
                    manifest_entries.append((parent, n))
            if not manifest_entries:
                return {"valid": False, "error": "missing_manifest"}

            pack_ts = _read_zip_packed_at(zf, names)
            corr_records = _load_zip_corrections(zf, names, zpath_str=zpath_str, is_baseline=is_baseline)
            occurrences: List[Dict[str, Any]] = []
            raw_ep_count = 0

            for prefix, manifest_name in manifest_entries:
                manifest = json.loads(zf.read(manifest_name))
                man_ts = str(manifest.get("updated_at_utc") or "") if isinstance(manifest, dict) else ""
                episodes = manifest.get("episodes", []) if isinstance(manifest, dict) else []
                for idx, ep in enumerate(episodes, start=1):
                    if not isinstance(ep, dict):
                        continue
                    raw_npz_ref = str(ep.get("npz_file") or ep.get("file") or "")
                    npz_ref = _join_zip_rel(prefix, raw_npz_ref) if raw_npz_ref else ""
                    if npz_ref and npz_ref not in names:
                        if raw_npz_ref in names:
                            npz_ref = raw_npz_ref
                        else:
                            continue
                    ep_meta = _resolve_episode_meta(zf, names, ep, npz_ref, prefix)
                    raw_ep_count += 1

                    raw_sha = str(
                        ep_meta.get("raw_tactile_sha256")
                        or ep_meta.get("content_sha256")
                        or (ep_meta.get("raw_tactile_measurements") or {}).get("raw_tactile_sha256")
                        or (ep_meta.get("provenance") or {}).get("raw_tactile_sha256")
                        or ""
                    ).strip().lower()
                    active_sha = str(
                        ep_meta.get("active_contact_tactile_sha256")
                        or (ep_meta.get("raw_tactile_measurements") or {}).get("active_contact_tactile_sha256")
                        or (ep_meta.get("provenance") or {}).get("active_contact_tactile_sha256")
                        or ""
                    ).strip().lower()
                    ep_id = str(ep_meta.get("episode_id") or Path(npz_ref).stem or f"ep_{idx:04d}").strip()
                    digest = raw_sha or f"{zpath.name}:{prefix}:{ep_id}"

                    occurrences.append(
                        {
                            "zpath": zpath_str,
                            "zname": zpath.name,
                            "zstem": zpath.stem,
                            "prefix": prefix,
                            "episode_id": ep_id,
                            "meta": ep_meta,
                            "digest": digest,
                            "raw_sha": raw_sha,
                            "active_sha": active_sha,
                            "is_baseline": bool(is_baseline),
                            "manifest_updated_at": man_ts,
                            "archive_packed_at": pack_ts,
                        }
                    )

            return {
                "valid": True,
                "zip_sha256": zip_sha256 or _sha256_file(zpath),
                "size_bytes": zpath.stat().st_size,
                "raw_episode_count": raw_ep_count,
                "occurrences": occurrences,
                "corrections": corr_records,
            }
    except Exception as exc:
        return {"valid": False, "error": type(exc).__name__}


def _archive_cache_path(cache_dir: Path, zip_sha256: str) -> Path:
    return cache_dir / f"{zip_sha256}.json.gz"


def _load_cached_archive_info(
    cache_dir: Path,
    *,
    zpath: Path,
    is_baseline: bool,
    zip_sha256: str,
) -> Optional[Dict[str, Any]]:
    cpath = _archive_cache_path(cache_dir, zip_sha256)
    if not cpath.exists():
        return None
    try:
        with gzip.open(cpath, "rt", encoding="utf-8") as fh:
            cached = json.load(fh)
        if (
            not isinstance(cached, dict)
            or cached.get("schema") != _ARCHIVE_CACHE_SCHEMA
            or cached.get("zip_sha256") != zip_sha256
            or not isinstance(cached.get("occurrences"), list)
            or not isinstance(cached.get("corrections"), list)
        ):
            return None
        zpath_str = str(zpath)
        zname = zpath.name
        zstem = zpath.stem
        is_base = bool(is_baseline)
        occurrences: List[Dict[str, Any]] = cached["occurrences"]
        for occ in occurrences:
            occ["zpath"] = zpath_str
            occ["zname"] = zname
            occ["zstem"] = zstem
            occ["is_baseline"] = is_base
            if not occ.get("raw_sha"):
                occ["digest"] = f"{zname}:{occ.get('prefix', '')}:{occ.get('episode_id', '')}"
        corrections: List[Dict[str, Any]] = cached["corrections"]
        for cr in corrections:
            cr["_zpath"] = zpath_str
            cr["_is_baseline"] = is_base
        return {
            "valid": True,
            "zip_sha256": zip_sha256,
            "size_bytes": int(cached.get("size_bytes", zpath.stat().st_size)),
            "raw_episode_count": int(cached.get("raw_episode_count", len(occurrences))),
            "occurrences": occurrences,
            "corrections": corrections,
        }
    except Exception:
        return None


def _save_cached_archive_info(cache_dir: Path, info: Dict[str, Any]) -> None:
    zsha = str(info.get("zip_sha256") or "").strip()
    if not zsha or not info.get("valid"):
        return
    slim_occs: List[Dict[str, Any]] = []
    for occ in info.get("occurrences", ()):
        slim_occs.append(
            {
                "prefix": occ.get("prefix", ""),
                "episode_id": occ.get("episode_id", ""),
                "meta": occ.get("meta", {}),
                "digest": occ.get("raw_sha") or "",
                "raw_sha": occ.get("raw_sha", ""),
                "active_sha": occ.get("active_sha", ""),
                "manifest_updated_at": occ.get("manifest_updated_at", ""),
                "archive_packed_at": occ.get("archive_packed_at", ""),
            }
        )
    slim_corrs: List[Dict[str, Any]] = []
    for cr in info.get("corrections", ()):
        slim_corrs.append({k: v for k, v in cr.items() if k not in ("_zpath", "_is_baseline")})
    payload = {
        "schema": _ARCHIVE_CACHE_SCHEMA,
        "zip_sha256": zsha,
        "size_bytes": int(info.get("size_bytes", 0)),
        "raw_episode_count": int(info.get("raw_episode_count", len(slim_occs))),
        "occurrences": slim_occs,
        "corrections": slim_corrs,
    }
    _atomic_write_json_gz(_archive_cache_path(cache_dir, zsha), payload)


def _inspect_zip_cached(
    zpath: Path,
    *,
    is_baseline: bool,
    zip_sha256: str,
    cache_dir: Path,
) -> Tuple[Dict[str, Any], bool]:
    cached = _load_cached_archive_info(
        cache_dir,
        zpath=zpath,
        is_baseline=is_baseline,
        zip_sha256=zip_sha256,
    )
    if cached is not None:
        return cached, True
    info = _inspect_zip(zpath, is_baseline=is_baseline, zip_sha256=zip_sha256)
    if info.get("valid"):
        try:
            _save_cached_archive_info(cache_dir, info)
        except Exception as exc:
            print(
                f"[data-sync] warning: failed to save archive cache for {zpath.name}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    return info, False


def _reconcile_across_archives(
    archive_infos: Iterable[Dict[str, Any]],
    *,
    worker_compatibility: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stream-reconcile occurrences and corrections across ALL archives with tombstone & mutation-recency ranking.

    Mirrors ``load_task_samples_from_dataset_dirs`` in ``paxini_grip/task_training.py`` while
    retaining only the single winning occurrence per canonical digest group in memory (O(unique episodes)
    RAM instead of O(cumulative archive occurrences)):
      1. Groups all occurrences by canonical ``raw_tactile_sha256`` and ``active_contact_tactile_sha256``.
      2. Collects & chronologically sorts ``corrections.jsonl`` across all archives, partitioned strictly
         by physical provenance (replays can NEVER undo or alter physical recordings), with archive+prefix
         scoping ``(zpath, prefix, episode_id)`` when a tactile hash is absent.
      3. Picks the winning occurrence per digest group via ``_occurrence_rank`` (physical > non-physical,
         mutated/undone/corrected > unmutated regardless of alphabetical zip filename order, latest
         mutation timestamp wins).
      4. Applies the latest authoritative ``corrections.jsonl`` record and THEN filters tombstoned
         (undone/invalidated/excluded), non-physical, or unverified winners so earlier active copies
         are cleanly removed from hashes, specimen sets, and per-task data gates.
    """
    # group_key -> [best_rank, best_occ, has_worker_occ, has_baseline_occ]
    winner_by_group: Dict[str, List[Any]] = {}
    active_to_primary: Dict[str, str] = {}
    digest_order: List[str] = []
    # Only tracks physical-provenance bool for scopes actually referenced by corrections.jsonl
    src_physical_by_scope: Dict[Tuple[str, str, str], bool] = {}
    all_corrections: List[Tuple[str, int, Dict[str, Any]]] = []
    order_idx = 0
    corr_seq = 0
    seen_corr_ids: Set[str] = set()

    def _occurrence_rank(occ: Dict[str, Any], occ_order_idx: int) -> Tuple[int, int, str, int, int, int, str, int]:
        m = occ["meta"]
        prod_prov_ok, _ = is_production_eligible_provenance(
            m,
            trust_legacy_missing=bool(occ["is_baseline"]),
            allow_non_physical=False,
        )
        mut_ts = max(
            str(m.get("corrected_at_utc") or ""),
            str(m.get("undone_at_utc") or ""),
            str(m.get("invalidated_at_utc") or ""),
        )
        gt_st = str(m.get("ground_truth_status") or "").strip().lower()
        is_explicit_excl = bool(m.get("excluded_from_training", False)) or gt_st in ("undone", "invalidated")
        is_corrected = bool(m.get("was_correction", False)) or gt_st == "corrected"
        is_mutated = bool(mut_ts or is_explicit_excl or is_corrected)
        is_gold_silver = str(m.get("trust_tier", "GOLD")).strip().upper() in VALID_TRUST_TIERS
        recency_ts = max(str(occ.get("manifest_updated_at") or ""), str(occ.get("archive_packed_at") or ""))
        tie_order = int(occ_order_idx) if is_mutated else -int(occ_order_idx)
        return (
            1 if prod_prov_ok else 0,
            1 if is_mutated else 0,
            mut_ts,
            1 if is_explicit_excl else 0,
            1 if is_corrected else 0,
            1 if is_gold_silver else 0,
            recency_ts if is_mutated else "",
            tie_order,
        )

    for ainfo in archive_infos:
        archive_corrs = ainfo.get("corrections") or ()
        corr_scope_targets: Set[Tuple[str, str, str]] = set()
        for cr in archive_corrs:
            c_zpath = str(cr.get("_zpath") or "")
            c_prefix = str(cr.get("_prefix") or "")
            c_eid = str(cr.get("episode_id") or "").strip()
            if c_eid:
                corr_scope_targets.add((c_zpath, c_prefix, c_eid))

        for occ in ainfo.get("occurrences", ()):
            cur_idx = order_idx
            order_idx += 1

            raw_sha = str(occ.get("raw_sha") or "")
            active_sha = str(occ.get("active_sha") or "")
            digest = str(occ["digest"])
            is_base = bool(occ["is_baseline"])

            if corr_scope_targets:
                sk = (occ["zpath"], occ["prefix"], occ["episode_id"])
                if sk in corr_scope_targets:
                    src_ok, _ = is_production_eligible_provenance(
                        occ["meta"],
                        trust_legacy_missing=is_base,
                        allow_non_physical=False,
                    )
                    src_physical_by_scope[sk] = bool(src_ok)

            if digest in winner_by_group:
                group_key = digest
            elif active_sha and active_sha in active_to_primary:
                group_key = active_to_primary[active_sha]
            else:
                group_key = digest
                digest_order.append(group_key)
                if active_sha:
                    active_to_primary[active_sha] = group_key
                if raw_sha and raw_sha != group_key:
                    active_to_primary[raw_sha] = group_key

            rank = _occurrence_rank(occ, cur_idx)
            existing = winner_by_group.get(group_key)
            if existing is None:
                winner_by_group[group_key] = [rank, occ, not is_base, is_base]
            else:
                if not is_base:
                    existing[2] = True
                if is_base:
                    existing[3] = True
                if rank > existing[0]:
                    existing[0] = rank
                    existing[1] = occ

        for cr in archive_corrs:
            cid = str(cr.get("correction_id") or "")
            dedup_key = cid or json.dumps(
                {k: v for k, v in cr.items() if not str(k).startswith("_")},
                sort_keys=True,
                default=str,
            )
            if dedup_key in seen_corr_ids:
                continue
            seen_corr_ids.add(dedup_key)
            all_corrections.append((str(cr.get("timestamp_utc") or ""), corr_seq, dict(cr)))
            corr_seq += 1

    all_corrections.sort(key=lambda item: (item[0], item[1]))
    sorted_corrections = [item[2] for item in all_corrections]

    latest_physical_corr_by_sha: Dict[str, Dict[str, Any]] = {}
    latest_physical_corr_by_scope_ep: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    latest_non_physical_corr_by_scope_ep: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def _correction_is_physical(corr_rec: Dict[str, Any]) -> bool:
        c_zpath = str(corr_rec.get("_zpath") or "")
        c_prefix = str(corr_rec.get("_prefix") or "")
        c_eid = str(corr_rec.get("episode_id") or "").strip()
        is_base = bool(corr_rec.get("_is_baseline", False))
        scope_key = (c_zpath, c_prefix, c_eid)
        has_src_occ = scope_key in src_physical_by_scope
        if has_src_occ and not src_physical_by_scope[scope_key]:
            return False
        c_src = normalize_source_provenance(corr_rec.get("source_provenance"))
        c_orig = normalize_source_provenance(corr_rec.get("original_source_provenance"))
        if c_src is not None or c_orig is not None:
            corr_ok, _ = is_production_eligible_provenance(
                corr_rec,
                trust_legacy_missing=is_base,
                allow_non_physical=False,
            )
            return corr_ok
        return has_src_occ or is_base

    for cr in sorted_corrections:
        c_zpath = str(cr.get("_zpath") or "")
        c_prefix = str(cr.get("_prefix") or "")
        c_eid = str(cr.get("episode_id") or "").strip()
        if _correction_is_physical(cr):
            for sha_key in ("raw_tactile_sha256", "content_sha256"):
                c_sha = str(cr.get(sha_key) or "").strip().lower()
                if c_sha:
                    latest_physical_corr_by_sha[c_sha] = cr
            if c_zpath and c_eid:
                latest_physical_corr_by_scope_ep[(c_zpath, c_prefix, c_eid)] = cr
        else:
            if c_zpath and c_eid:
                latest_non_physical_corr_by_scope_ep[(c_zpath, c_prefix, c_eid)] = cr

    all_specimens: Set[str] = set()
    baseline_specimens: Set[str] = set()
    all_ep_fps: Set[str] = set()
    all_canonical: List[Dict[str, Any]] = []
    worker_canonical: List[Dict[str, Any]] = []
    skipped_unverified = 0
    skipped_non_physical = 0
    per_archive_valid: Dict[str, int] = {}
    per_archive_specimens: Dict[str, Set[str]] = {}
    per_archive_skipped_unverified: Dict[str, int] = {}
    per_archive_skipped_non_physical: Dict[str, int] = {}

    for group_key in digest_order:
        _best_rank, winner, has_worker_occ, has_baseline_occ = winner_by_group[group_key]
        ep_meta = dict(winner["meta"])
        raw_sha = str(winner.get("raw_sha") or "")
        scope_key = (winner["zpath"], winner["prefix"], winner["episode_id"])
        is_baseline_winner = bool(winner["is_baseline"])
        win_zpath = winner["zpath"]

        winner_is_physical, _ = is_production_eligible_provenance(
            ep_meta,
            trust_legacy_missing=is_baseline_winner,
            allow_non_physical=False,
        )
        if winner_is_physical:
            auth_corr = (
                (latest_physical_corr_by_sha.get(raw_sha) if raw_sha else None)
                or latest_physical_corr_by_scope_ep.get(scope_key)
            )
        else:
            auth_corr = latest_non_physical_corr_by_scope_ep.get(scope_key)

        if auth_corr is not None:
            corr_ts = str(auth_corr.get("timestamp_utc") or "")
            meta_mut_ts = max(
                str(ep_meta.get("corrected_at_utc") or ""),
                str(ep_meta.get("undone_at_utc") or ""),
                str(ep_meta.get("invalidated_at_utc") or ""),
            )
            if not meta_mut_ts or not corr_ts or corr_ts >= meta_mut_ts:
                ep_meta = _apply_authoritative_correction(ep_meta, auth_corr)

        prov_ok, _ = is_production_eligible_provenance(
            ep_meta,
            trust_legacy_missing=is_baseline_winner,
            allow_non_physical=False,
        )
        if not prov_ok:
            skipped_non_physical += 1
            skipped_unverified += 1
            per_archive_skipped_non_physical[win_zpath] = per_archive_skipped_non_physical.get(win_zpath, 0) + 1
            per_archive_skipped_unverified[win_zpath] = per_archive_skipped_unverified.get(win_zpath, 0) + 1
            continue

        gt_status = str(ep_meta.get("ground_truth_status") or "").strip().lower()
        if bool(ep_meta.get("excluded_from_training", False)) or gt_status in ("undone", "invalidated"):
            skipped_unverified += 1
            per_archive_skipped_unverified[win_zpath] = per_archive_skipped_unverified.get(win_zpath, 0) + 1
            continue

        qc_obj = ep_meta.get("data_quality_status")
        qc_status = (
            str(qc_obj.get("status", "")).strip().upper()
            if isinstance(qc_obj, dict)
            else str(qc_obj or "").strip().upper()
        )
        if qc_status and qc_status not in VALID_TRUST_TIERS:
            skipped_unverified += 1
            per_archive_skipped_unverified[win_zpath] = per_archive_skipped_unverified.get(win_zpath, 0) + 1
            continue

        trust_tier = str(ep_meta.get("trust_tier", "GOLD")).strip().upper()
        if trust_tier == "UNVERIFIED" or trust_tier not in VALID_TRUST_TIERS:
            skipped_unverified += 1
            per_archive_skipped_unverified[win_zpath] = per_archive_skipped_unverified.get(win_zpath, 0) + 1
            continue

        label = str(
            ep_meta.get("ground_truth_label")
            if bool(ep_meta.get("was_correction", False)) or gt_status == "corrected"
            else (ep_meta.get("object_label") or ep_meta.get("ground_truth_label") or ep_meta.get("label") or "unknown")
        ).strip()
        raw_sid = str(ep_meta.get("physical_specimen_id") or ep_meta.get("sample_id") or "").strip()
        sid = raw_sid if raw_sid else f"{winner['zstem']}:{label}:{winner['episode_id']}"
        all_specimens.add(sid)
        if has_baseline_occ and not has_worker_occ:
            baseline_specimens.add(sid)
        elif has_baseline_occ:
            baseline_specimens.add(sid)

        fp = raw_sha or winner["digest"]
        all_ep_fps.add(fp)
        per_archive_valid[win_zpath] = per_archive_valid.get(win_zpath, 0) + 1
        per_archive_specimens.setdefault(win_zpath, set()).add(sid)

        ep_meta_for_v2 = dict(ep_meta)
        if not raw_sha:
            ep_meta_for_v2["raw_tactile_sha256"] = hashlib.sha256(fp.encode("utf-8")).hexdigest()
        try:
            canon = upgrade_legacy_record(
                ep_meta_for_v2,
                trust_legacy_provenance=is_baseline_winner,
                worker_compatibility=worker_compatibility,
            )
            canon["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
                canon,
                trust_legacy_missing=is_baseline_winner,
                allow_non_physical=False,
                worker_compatibility=worker_compatibility,
            )
            canon["_is_baseline"] = bool(is_baseline_winner and not has_worker_occ)
            all_canonical.append(canon)
            if has_worker_occ:
                worker_canonical.append(canon)
        except Exception:
            pass

    return {
        "all_specimens": all_specimens,
        "baseline_specimens": baseline_specimens,
        "all_ep_fps": all_ep_fps,
        "all_canonical": all_canonical,
        "worker_canonical": worker_canonical,
        "skipped_unverified": skipped_unverified,
        "skipped_non_physical": skipped_non_physical,
        "per_archive_valid": per_archive_valid,
        "per_archive_specimens": per_archive_specimens,
        "per_archive_skipped_unverified": per_archive_skipped_unverified,
        "per_archive_skipped_non_physical": per_archive_skipped_non_physical,
    }


def run_data_sync(
    *,
    var_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    dataset_repo: Optional[str] = None,
    specimen_trigger: Optional[int] = None,
    api_client: Optional[Any] = None,
    token: Optional[str] = None,
    worker_compatibility: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one sync + inspection + cross-archive reconciliation + trigger evaluation pass."""
    vdir = Path(var_dir) if var_dir is not None else Path(os.environ.get("PAXINI_VAR_DIR", "/var/lib/paxini"))
    ldir = Path(log_dir) if log_dir is not None else Path(os.environ.get("PAXINI_LOG_DIR", "/var/log/paxini"))
    baseline_dir = vdir / "data" / "baseline"
    inbox_dir = vdir / "data" / "inbox"
    state_dir = vdir / "state"
    sync_state_path = state_dir / "sync_state.json"
    trainer_state_path = state_dir / "trainer_state.json"
    sync_log_path = ldir / "data_sync.jsonl"

    resolved_repo = (
        str(dataset_repo).strip()
        if dataset_repo is not None
        else (os.environ.get("PAXINI_HF_DATASET_REPO", "").strip() or DEFAULT_PUBLIC_DATASET_REPO)
    )
    resolved_trigger = (
        int(specimen_trigger)
        if specimen_trigger is not None
        else int(os.environ.get("PAXINI_NEW_SPECIMEN_TRIGGER", "100"))
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = state_dir / "archive_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_stat_cache_path = state_dir / "zip_stat_cache.json"
    progress_path = state_dir / "sync_progress.json"
    ldir.mkdir(parents=True, exist_ok=True)
    (inbox_dir / "shifts").mkdir(parents=True, exist_ok=True)
    (inbox_dir / "seed").mkdir(parents=True, exist_ok=True)

    started_at = _utc_now()
    eff_token = token if token is not None else _resolve_sync_hf_token()
    hf_token_present = bool(eff_token)
    repo_is_public = is_public_dataset_repo(resolved_repo)
    sync_mode = "degraded_local"
    hf_status = "disabled_no_hf_token"
    pulled_shifts = 0
    pulled_seeds = 0
    downloaded_shifts = 0
    hf_dataset_revision = ""
    hf_revision_unchanged = False
    known_sha_by_path: Dict[str, str] = {}

    dataset_repo_norm = resolved_repo.lower()
    if dataset_repo_norm in BLOCKED_DATASET_REPOS:
        hf_status = "blocked_model_repo_configured"
    elif not resolved_repo:
        hf_status = "disabled_no_dataset_repo"
    elif repo_is_public or hf_token_present or api_client is not None:
        try:
            has_local_baseline = baseline_dir.exists() and any(baseline_dir.glob("*.zip"))
            include_seed_pull = not (repo_is_public or has_local_baseline)
            pull_res = pull_all_shifts(
                dataset_repo=resolved_repo,
                inbox_dir=inbox_dir,
                include_seed=include_seed_pull,
                token=eff_token,
                role=CredentialRole.CENTRAL_TRAINING,
                api_client=api_client,
                allow_public=repo_is_public,
                prune_superseded=False,
            )
            pulled_shifts = len(pull_res.get("shift_zips", []))
            pulled_seeds = len(pull_res.get("seed_zips", []))
            downloaded_shifts = int(pull_res.get("downloaded_count", 0))
            hf_dataset_revision = str(pull_res.get("dataset_revision") or "")
            hf_revision_unchanged = bool(pull_res.get("revision_unchanged", False))
            if isinstance(pull_res.get("file_sha256_by_path"), dict):
                known_sha_by_path = {
                    str(k): str(v) for k, v in pull_res["file_sha256_by_path"].items() if v
                }
            sync_mode = "public_hf_synced" if repo_is_public else "private_hf_synced"
            hf_status = "ok"
        except Exception as exc:
            sync_mode = "degraded_local"
            hf_status = f"remote_error:{type(exc).__name__}"

    candidate_zips: List[Path] = []
    for folder in (baseline_dir, inbox_dir / "seed", inbox_dir / "shifts"):
        if folder.exists():
            candidate_zips.extend(sorted(folder.glob("*.zip")))

    zip_stat_cache: Dict[str, Dict[str, Any]] = {}
    if zip_stat_cache_path.exists():
        try:
            loaded_sc = json.loads(zip_stat_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded_sc, dict) and isinstance(loaded_sc.get("files"), dict):
                zip_stat_cache = dict(loaded_sc["files"])
        except Exception:
            zip_stat_cache = {}
    stat_cache_dirty = False

    def _resolve_zip_sha(zp: Path) -> Tuple[Optional[str], int]:
        nonlocal stat_cache_dirty
        try:
            st = zp.stat()
        except OSError:
            return None, 0
        key = str(zp)
        size_b = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
        ino = int(st.st_ino)
        rec = zip_stat_cache.get(key)
        if (
            isinstance(rec, dict)
            and rec.get("size_bytes") == size_b
            and rec.get("mtime_ns") == mtime_ns
            and rec.get("ino") == ino
            and isinstance(rec.get("zip_sha256"), str)
            and rec["zip_sha256"]
        ):
            return str(rec["zip_sha256"]), size_b
        known = known_sha_by_path.get(key)
        if known:
            zip_stat_cache[key] = {
                "size_bytes": size_b,
                "mtime_ns": mtime_ns,
                "ino": ino,
                "zip_sha256": known,
            }
            stat_cache_dirty = True
            return known, size_b
        try:
            zsha = _sha256_file(zp)
        except OSError:
            return None, size_b
        zip_stat_cache[key] = {
            "size_bytes": size_b,
            "mtime_ns": mtime_ns,
            "ino": ino,
            "zip_sha256": zsha,
        }
        stat_cache_dirty = True
        return zsha, size_b

    seen_zip_sha: Set[str] = set()
    valid_archive_meta: List[Tuple[Path, bool, str, int]] = []
    invalid_archives: List[Dict[str, Any]] = []
    duplicate_archives = 0
    archive_cache_hits = 0
    archive_cache_misses = 0

    def _save_stat_and_progress(
        *,
        status: str,
        processed: int,
        last_path: str,
        last_sha: str,
    ) -> None:
        nonlocal stat_cache_dirty
        if stat_cache_dirty:
            _atomic_write_json(
                zip_stat_cache_path,
                {
                    "schema": "paxini_zip_stat_cache_v1",
                    "updated_at_utc": _utc_now(),
                    "files": zip_stat_cache,
                },
            )
            stat_cache_dirty = False
        _atomic_write_json(
            progress_path,
            {
                "schema": "paxini_sync_progress_v1",
                "hf_dataset_repo": resolved_repo,
                "hf_dataset_revision": hf_dataset_revision,
                "status": status,
                "total_candidates": len(candidate_zips),
                "processed_candidates": processed,
                "cache_hits": archive_cache_hits,
                "cache_misses": archive_cache_misses,
                "last_archive_path": last_path,
                "last_archive_sha256": last_sha,
                "updated_at_utc": _utc_now(),
            },
        )

    def _iter_valid_archives() -> Iterable[Dict[str, Any]]:
        nonlocal duplicate_archives, archive_cache_hits, archive_cache_misses
        for idx, zp in enumerate(candidate_zips, start=1):
            is_baseline = zp.parent == baseline_dir
            zsha, size_b = _resolve_zip_sha(zp)
            if not zsha:
                invalid_archives.append({"path": str(zp), "error": "stat_or_read_failed"})
                continue
            if zsha in seen_zip_sha:
                if _archive_cache_path(cache_dir, zsha).exists() or zipfile.is_zipfile(zp):
                    duplicate_archives += 1
                    continue
            info, cache_hit = _inspect_zip_cached(
                zp,
                is_baseline=is_baseline,
                zip_sha256=zsha,
                cache_dir=cache_dir,
            )
            if not info.get("valid"):
                invalid_archives.append({"path": str(zp), "error": info.get("error", "unknown")})
                continue
            if cache_hit:
                archive_cache_hits += 1
            else:
                archive_cache_misses += 1
                _save_stat_and_progress(
                    status="in_progress",
                    processed=idx,
                    last_path=str(zp),
                    last_sha=zsha,
                )
            if zsha in seen_zip_sha:
                duplicate_archives += 1
                continue
            seen_zip_sha.add(zsha)
            valid_archive_meta.append((zp, is_baseline, zsha, int(info.get("size_bytes", size_b))))
            yield info

    rec_res = _reconcile_across_archives(_iter_valid_archives(), worker_compatibility=worker_compatibility)
    all_specimens: Set[str] = rec_res["all_specimens"]
    baseline_specimens: Set[str] = rec_res["baseline_specimens"]
    all_ep_fps: Set[str] = rec_res["all_ep_fps"]
    all_canonical: List[Dict[str, Any]] = rec_res["all_canonical"]
    worker_canonical: List[Dict[str, Any]] = rec_res["worker_canonical"]
    total_skipped_unverified = int(rec_res["skipped_unverified"])
    total_skipped_non_physical = int(rec_res["skipped_non_physical"])

    valid_archives: List[Dict[str, Any]] = []
    for zp, is_baseline, zsha, size_b in valid_archive_meta:
        zstr = str(zp)
        valid_archives.append(
            {
                "path": zstr,
                "role": "baseline" if is_baseline else ("seed" if zp.parent.name == "seed" else "shift"),
                "zip_sha256": zsha,
                "size_bytes": size_b,
                "episode_count": int(rec_res["per_archive_valid"].get(zstr, 0)),
                "skipped_unverified": int(rec_res["per_archive_skipped_unverified"].get(zstr, 0)),
                "skipped_non_physical": int(rec_res["per_archive_skipped_non_physical"].get(zstr, 0)),
                "unique_specimens": len(rec_res["per_archive_specimens"].get(zstr, set())),
            }
        )

    h = hashlib.sha256()
    for fp in sorted(all_ep_fps):
        h.update(fp.encode("utf-8"))
        h.update(b"\n")
    dataset_hash = h.hexdigest()

    # Deterministic schema v2 task dataset fingerprint + per-task data gate evaluation
    task_fp_rows = sorted(
        (
            str((r.get("provenance") or {}).get("raw_tactile_sha256") or r.get("raw_tactile_sha256") or ""),
            str(r.get("physical_specimen_id") or ""),
            r.get("product_identity"),
            r.get("freshness"),
            r.get("proofing_condition"),
            r.get("texture_firmness"),
            bool(r.get("excluded_from_training", False)),
            str(r.get("ground_truth_status") or ""),
            str(r.get("source_provenance") or ""),
        )
        for r in all_canonical
    )
    task_dataset_hash = hashlib.sha256(json.dumps(task_fp_rows, default=str).encode("utf-8")).hexdigest()

    task_data_gates: Dict[str, Dict[str, Any]] = {}
    task_ready_tasks: List[str] = []
    worker_eligible_by_task: Dict[str, int] = {}
    for tname in CANONICAL_TASK_NAMES:
        g = evaluate_task_data_gate(tname, all_canonical)
        g_dict = g.to_dict()
        g_dict["counts_needed"] = compute_task_data_gate_counts_needed(g_dict)
        w_cnt = sum(
            1
            for r in worker_canonical
            if bool(((r.get("training_eligibility_by_task") or {}).get(tname) or {}).get("eligible", False))
        )
        worker_eligible_by_task[tname] = w_cnt
        g_dict["worker_eligible_episodes"] = w_cnt
        task_data_gates[tname] = g_dict
        if g.passed and (w_cnt > 0 or not baseline_specimens):
            task_ready_tasks.append(tname)

    last_trained_hash = ""
    last_task_trained_hash = ""
    last_trained_specimens: Set[str] = set(baseline_specimens)
    if trainer_state_path.exists():
        try:
            tstate = json.loads(trainer_state_path.read_text(encoding="utf-8"))
            last_trained_hash = str(tstate.get("last_trained_dataset_hash") or "")
            last_task_trained_hash = str(tstate.get("last_task_trained_dataset_hash") or "")
            if isinstance(tstate.get("last_trained_specimens"), list) and tstate["last_trained_specimens"]:
                last_trained_specimens = set(str(s) for s in tstate["last_trained_specimens"])
        except Exception:
            pass

    has_non_baseline = any(a["role"] != "baseline" for a in valid_archives)
    new_specimens = sorted(all_specimens - last_trained_specimens)
    if not last_trained_hash:
        dataset_changed = has_non_baseline
    else:
        dataset_changed = dataset_hash != last_trained_hash

    if not last_task_trained_hash:
        task_dataset_changed = has_non_baseline
    else:
        task_dataset_changed = task_dataset_hash != last_task_trained_hash

    trigger_ready = bool(dataset_changed and len(new_specimens) >= resolved_trigger)
    task_trigger_ready = bool(task_dataset_changed and len(task_ready_tasks) > 0)

    completed_at = _utc_now()
    state = {
        "schema": "paxini_sync_state_v1",
        "started_at_utc": started_at,
        "updated_at_utc": completed_at,
        "sync_mode": sync_mode,
        "hf_token_present": hf_token_present,
        "hf_dataset_repo": resolved_repo,
        "hf_dataset_revision": hf_dataset_revision,
        "hf_revision_unchanged": hf_revision_unchanged,
        "hf_dataset_public": repo_is_public,
        "hf_status": hf_status,
        "pulled_shift_zips": pulled_shifts,
        "downloaded_shift_zips": downloaded_shifts,
        "pulled_seed_zips": pulled_seeds,
        "archive_cache_hits": archive_cache_hits,
        "archive_cache_misses": archive_cache_misses,
        "valid_archive_count": len(valid_archives),
        "duplicate_archive_count": duplicate_archives,
        "invalid_archive_count": len(invalid_archives),
        "skipped_unverified_episodes": total_skipped_unverified,
        "skipped_non_physical_episodes": total_skipped_non_physical,
        "total_dedup_episodes": len(all_ep_fps),
        "total_unique_specimens": len(all_specimens),
        "baseline_unique_specimens": len(baseline_specimens),
        "new_unique_specimens_since_last_train": len(new_specimens),
        "new_specimen_trigger_threshold": resolved_trigger,
        "dataset_hash": dataset_hash,
        "last_trained_dataset_hash": last_trained_hash,
        "dataset_changed": dataset_changed,
        "retrain_trigger_ready": trigger_ready,
        "task_dataset_hash": task_dataset_hash,
        "last_task_trained_dataset_hash": last_task_trained_hash,
        "task_dataset_changed": task_dataset_changed,
        "task_ready_tasks": task_ready_tasks,
        "task_retrain_trigger_ready": task_trigger_ready,
        "task_data_gates": task_data_gates,
        "worker_eligible_by_task": worker_eligible_by_task,
        "archives": valid_archives,
        "invalid_archives": invalid_archives,
        "all_specimens": sorted(all_specimens),
    }

    _save_stat_and_progress(
        status="completed",
        processed=len(candidate_zips),
        last_path=valid_archives[-1]["path"] if valid_archives else "",
        last_sha=valid_archives[-1]["zip_sha256"] if valid_archives else "",
    )
    _atomic_write_json(sync_state_path, state)
    _append_jsonl(
        sync_log_path,
        {
            "utc": completed_at,
            "event": "data_sync",
            "status": "ok",
            "sync_mode": sync_mode,
            "hf_dataset_repo": resolved_repo,
            "hf_dataset_revision": hf_dataset_revision,
            "hf_revision_unchanged": hf_revision_unchanged,
            "hf_status": hf_status,
            "downloaded_shifts": downloaded_shifts,
            "archive_cache_hits": archive_cache_hits,
            "archive_cache_misses": archive_cache_misses,
            "valid_archives": len(valid_archives),
            "skipped_unverified": total_skipped_unverified,
            "total_dedup_episodes": len(all_ep_fps),
            "total_unique_specimens": len(all_specimens),
            "new_unique_specimens": len(new_specimens),
            "trigger_threshold": resolved_trigger,
            "dataset_changed": dataset_changed,
            "retrain_trigger_ready": trigger_ready,
            "task_dataset_changed": task_dataset_changed,
            "task_ready_tasks": task_ready_tasks,
            "task_retrain_trigger_ready": task_trigger_ready,
            "dataset_hash_short": dataset_hash[:12],
            "task_dataset_hash_short": task_dataset_hash[:12],
        },
    )
    print(
        f"[data-sync] mode={sync_mode} repo={resolved_repo} rev={hf_dataset_revision[:12] or 'none'} "
        f"hf={hf_status} dl={downloaded_shifts} cache={archive_cache_hits}/{archive_cache_hits + archive_cache_misses} "
        f"archives={len(valid_archives)} eps={len(all_ep_fps)} unverified_skipped={total_skipped_unverified} "
        f"specimens={len(all_specimens)} new_specimens={len(new_specimens)}/{resolved_trigger} "
        f"legacy_ready={trigger_ready} task_ready={task_trigger_ready} ready_tasks={task_ready_tasks}"
    )
    return state


def main() -> int:
    run_data_sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
