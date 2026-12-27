#!/usr/bin/env python3
"""Paxini Data Sync Daemon (invoked by paxini-data-sync.timer every 5m under dataset.lock).

Discovers completed shift uploads from the configured Hugging Face dataset repo
(default: public ``YiChuLau/paxini-paper-bag-tactile-91hz`` — tokenless pull supported;
private dataset repos continue to require a valid HF token). Validates & deduplicates
archives (supporting both root and nested ``<fingers>/manifest.json`` written by Worker Mode),
reconciles ``corrections.jsonl``, filters undone/unverified/non-physical episodes, tracks
both legacy unique specimens and schema v2 per-task data gate readiness, computes
deterministic dataset hashes, and writes ``sync_state.json`` + JSONL logs.
Never prints secrets.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _join_zip_rel(prefix: str, rel: str) -> str:
    rel_clean = str(rel or "").lstrip("/")
    if not prefix:
        return rel_clean
    return f"{prefix}/{rel_clean}"


def _resolve_episode_meta(
    zf: zipfile.ZipFile,
    names: Set[str],
    ep: Dict[str, Any],
    npz_ref: str,
    prefix: str,
) -> Dict[str, Any]:
    """Merge per-episode *_meta.json (if present in zip) with manifest row."""
    merged = dict(ep)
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
                    merged.update(per_ep)
            except Exception:
                pass
            break
    return merged


def _load_zip_corrections(zf: zipfile.ZipFile, names: Set[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    corr_files = sorted(n for n in names if n == "corrections.jsonl" or n.endswith("/corrections.jsonl"))
    for cf in corr_files:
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
                records.append(obj)
    records.sort(key=lambda r: str(r.get("timestamp_utc") or ""))
    return records


def _inspect_zip(zpath: Path, *, is_baseline: bool = False) -> Dict[str, Any]:
    """Validate zip structure (root or nested manifests), reconcile corrections, and extract schema-v2 records."""
    if not zipfile.is_zipfile(zpath):
        return {"valid": False, "error": "not_a_zip"}
    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            manifest_entries: List[tuple[str, str]] = []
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

            corr_records = _load_zip_corrections(zf, names)
            corr_by_sha: Dict[str, Dict[str, Any]] = {}
            corr_by_ep: Dict[str, Dict[str, Any]] = {}
            for cr in corr_records:
                c_src = normalize_source_provenance(cr.get("source_provenance"))
                c_orig = normalize_source_provenance(cr.get("original_source_provenance"))
                if c_src is not None or c_orig is not None:
                    c_ok, _ = is_production_eligible_provenance(
                        cr, trust_legacy_missing=is_baseline, allow_non_physical=False
                    )
                    if not c_ok:
                        continue
                for k in ("raw_tactile_sha256", "content_sha256"):
                    v = str(cr.get(k) or "").strip().lower()
                    if v:
                        corr_by_sha[v] = cr
                ceid = str(cr.get("episode_id") or "").strip()
                if ceid:
                    corr_by_ep[ceid] = cr

            valid_eps = 0
            skipped_unverified = 0
            skipped_non_physical = 0
            specimens: Set[str] = set()
            ep_fingerprints: List[str] = []
            canonical_records: List[Dict[str, Any]] = []

            for prefix, manifest_name in manifest_entries:
                manifest = json.loads(zf.read(manifest_name))
                episodes = manifest.get("episodes", [])
                for idx, ep in enumerate(episodes, start=1):
                    raw_npz_ref = str(ep.get("npz_file") or ep.get("file") or "")
                    npz_ref = _join_zip_rel(prefix, raw_npz_ref) if raw_npz_ref else ""
                    if npz_ref and npz_ref not in names:
                        if raw_npz_ref in names:
                            npz_ref = raw_npz_ref
                        else:
                            continue
                    ep_meta = _resolve_episode_meta(zf, names, ep, npz_ref, prefix)

                    raw_sha = str(
                        ep_meta.get("raw_tactile_sha256")
                        or ep_meta.get("content_sha256")
                        or (ep_meta.get("raw_tactile_measurements") or {}).get("raw_tactile_sha256")
                        or ""
                    ).strip().lower()
                    ep_id = str(ep_meta.get("episode_id") or Path(npz_ref).stem or f"ep_{idx:04d}").strip()

                    prov_ok_pre, _ = is_production_eligible_provenance(
                        ep_meta, trust_legacy_missing=is_baseline, allow_non_physical=False
                    )
                    if prov_ok_pre:
                        auth_corr = (corr_by_sha.get(raw_sha) if raw_sha else None) or corr_by_ep.get(ep_id)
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
                        ep_meta, trust_legacy_missing=is_baseline, allow_non_physical=False
                    )
                    if not prov_ok:
                        skipped_non_physical += 1
                        skipped_unverified += 1
                        continue

                    gt_status = str(ep_meta.get("ground_truth_status") or "").strip().lower()
                    if bool(ep_meta.get("excluded_from_training", False)) or gt_status in ("undone", "invalidated"):
                        skipped_unverified += 1
                        continue

                    qc_obj = ep_meta.get("data_quality_status")
                    qc_status = (
                        str(qc_obj.get("status", "")).strip().upper()
                        if isinstance(qc_obj, dict)
                        else str(qc_obj or "").strip().upper()
                    )
                    if qc_status and qc_status not in VALID_TRUST_TIERS:
                        skipped_unverified += 1
                        continue

                    trust_tier = str(ep_meta.get("trust_tier", "GOLD")).strip().upper()
                    if trust_tier == "UNVERIFIED" or trust_tier not in VALID_TRUST_TIERS:
                        skipped_unverified += 1
                        continue

                    valid_eps += 1
                    label = str(ep_meta.get("object_label") or ep_meta.get("ground_truth_label") or ep_meta.get("label") or "unknown").strip()
                    raw_sid = str(ep_meta.get("physical_specimen_id") or ep_meta.get("sample_id") or "").strip()
                    sid = raw_sid if raw_sid else f"{zpath.stem}:{label}:{ep_id}"
                    specimens.add(sid)
                    fp = raw_sha or f"{zpath.name}:{prefix}:{ep_id}"
                    ep_fingerprints.append(fp)

                    # Build schema v2 canonical record for per-task data gate evaluation
                    ep_meta_for_v2 = dict(ep_meta)
                    if not raw_sha:
                        ep_meta_for_v2["raw_tactile_sha256"] = hashlib.sha256(fp.encode("utf-8")).hexdigest()
                    try:
                        canon = upgrade_legacy_record(ep_meta_for_v2, trust_legacy_provenance=is_baseline)
                        canon["training_eligibility_by_task"] = evaluate_training_eligibility_by_task(
                            canon,
                            trust_legacy_missing=is_baseline,
                            allow_non_physical=False,
                        )
                        canon["_is_baseline"] = bool(is_baseline)
                        canonical_records.append(canon)
                    except Exception:
                        pass

            return {
                "valid": True,
                "zip_sha256": _sha256_file(zpath),
                "size_bytes": zpath.stat().st_size,
                "episode_count": valid_eps,
                "skipped_unverified": skipped_unverified,
                "skipped_non_physical": skipped_non_physical,
                "specimens": sorted(specimens),
                "episode_fingerprints": ep_fingerprints,
                "canonical_records": canonical_records,
            }
    except Exception as exc:
        return {"valid": False, "error": type(exc).__name__}


def run_data_sync(
    *,
    var_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    dataset_repo: Optional[str] = None,
    specimen_trigger: Optional[int] = None,
    api_client: Optional[Any] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one sync + inspection + trigger evaluation pass and persist ``sync_state.json``."""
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
    ldir.mkdir(parents=True, exist_ok=True)
    (inbox_dir / "shifts").mkdir(parents=True, exist_ok=True)
    (inbox_dir / "seed").mkdir(parents=True, exist_ok=True)

    now = _utc_now()
    eff_token = token if token is not None else _resolve_sync_hf_token()
    hf_token_present = bool(eff_token)
    repo_is_public = is_public_dataset_repo(resolved_repo)
    sync_mode = "degraded_local"
    hf_status = "disabled_no_hf_token"
    pulled_shifts = 0
    pulled_seeds = 0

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
            )
            pulled_shifts = len(pull_res.get("shift_zips", []))
            pulled_seeds = len(pull_res.get("seed_zips", []))
            sync_mode = "public_hf_synced" if repo_is_public else "private_hf_synced"
            hf_status = "ok"
        except Exception as exc:
            sync_mode = "degraded_local"
            hf_status = f"remote_error:{type(exc).__name__}"

    candidate_zips: List[Path] = []
    for folder in (baseline_dir, inbox_dir / "seed", inbox_dir / "shifts"):
        if folder.exists():
            candidate_zips.extend(sorted(folder.glob("*.zip")))

    seen_zip_sha: Set[str] = set()
    all_specimens: Set[str] = set()
    baseline_specimens: Set[str] = set()
    all_ep_fps: Set[str] = set()
    valid_archives: List[Dict[str, Any]] = []
    invalid_archives: List[Dict[str, Any]] = []
    duplicate_archives = 0
    total_skipped_unverified = 0
    total_skipped_non_physical = 0

    # Deduplicated schema v2 records across archives (latest shift wins on same raw_tactile_sha256)
    canonical_by_sha: Dict[str, Dict[str, Any]] = {}
    worker_record_shas: Set[str] = set()

    for zp in candidate_zips:
        is_baseline = zp.parent == baseline_dir
        info = _inspect_zip(zp, is_baseline=is_baseline)
        if not info.get("valid"):
            invalid_archives.append({"path": str(zp), "error": info.get("error", "unknown")})
            continue
        zsha = info["zip_sha256"]
        if zsha in seen_zip_sha:
            duplicate_archives += 1
            continue
        seen_zip_sha.add(zsha)
        total_skipped_unverified += int(info.get("skipped_unverified", 0))
        total_skipped_non_physical += int(info.get("skipped_non_physical", 0))
        for s in info["specimens"]:
            all_specimens.add(s)
            if is_baseline:
                baseline_specimens.add(s)
        for fp in info["episode_fingerprints"]:
            all_ep_fps.add(fp)
        for rec in info.get("canonical_records", []):
            rsha = str(
                (rec.get("provenance") or {}).get("raw_tactile_sha256")
                or rec.get("raw_tactile_sha256")
                or rec.get("original_recording_id")
                or ""
            ).strip().lower()
            if not rsha:
                continue
            canonical_by_sha[rsha] = rec
            if not is_baseline:
                worker_record_shas.add(rsha)
        valid_archives.append(
            {
                "path": str(zp),
                "role": "baseline" if is_baseline else ("seed" if zp.parent.name == "seed" else "shift"),
                "zip_sha256": zsha,
                "size_bytes": info["size_bytes"],
                "episode_count": info["episode_count"],
                "skipped_unverified": int(info.get("skipped_unverified", 0)),
                "skipped_non_physical": int(info.get("skipped_non_physical", 0)),
                "unique_specimens": len(info["specimens"]),
            }
        )

    h = hashlib.sha256()
    for fp in sorted(all_ep_fps):
        h.update(fp.encode("utf-8"))
        h.update(b"\n")
    dataset_hash = h.hexdigest()

    # Deterministic schema v2 task dataset fingerprint + per-task data gate evaluation
    all_canonical = list(canonical_by_sha.values())
    worker_canonical = [canonical_by_sha[k] for k in sorted(worker_record_shas) if k in canonical_by_sha]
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

    state = {
        "schema": "paxini_sync_state_v1",
        "updated_at_utc": now,
        "sync_mode": sync_mode,
        "hf_token_present": hf_token_present,
        "hf_dataset_repo": resolved_repo,
        "hf_dataset_public": repo_is_public,
        "hf_status": hf_status,
        "pulled_shift_zips": pulled_shifts,
        "pulled_seed_zips": pulled_seeds,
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

    _atomic_write_json(sync_state_path, state)
    _append_jsonl(
        sync_log_path,
        {
            "utc": now,
            "event": "data_sync",
            "status": "ok",
            "sync_mode": sync_mode,
            "hf_dataset_repo": resolved_repo,
            "hf_status": hf_status,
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
        f"[data-sync] mode={sync_mode} repo={resolved_repo} hf={hf_status} archives={len(valid_archives)} "
        f"eps={len(all_ep_fps)} unverified_skipped={total_skipped_unverified} "
        f"specimens={len(all_specimens)} new_specimens={len(new_specimens)}/{resolved_trigger} "
        f"legacy_ready={trigger_ready} task_ready={task_trigger_ready} ready_tasks={task_ready_tasks}"
    )
    return state


def main() -> int:
    run_data_sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
