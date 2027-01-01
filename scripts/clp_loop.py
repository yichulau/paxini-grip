#!/usr/bin/env python3
"""Durable Continuous Learning Pipeline (CLP) Orchestrator Loop.

Invoked every 30 minutes by ``paxini-clp-loop.timer`` (under ``flock``, ``User=paxini``,
``MemoryMax=1G``, $0 extra infra cost) or directly in isolated ``--staging`` mode.

Core guarantees:
1. Freezes an exact 40-character hexadecimal Hugging Face dataset commit SHA; explicitly
   rejects mutable refs such as literal ``'main'``.
2. Enforces deterministic crash/disconnect recovery of stale ``RUNNING`` jobs back to
   ``WAITING_FOR_GPU`` or ``PENDING`` while preserving ``run_id`` and ``checkpoint_path``.
3. Evaluates deterministic training triggers (specimen count, class/domain coverage,
   dev-val capacity, zero integrity failures, duplicate fingerprint suppression).
4. Auto-routes compute: ``colab_gpu`` -> ``mac_studio_mps`` -> ``mac_studio_cpu`` ->
   ``WAITING_FOR_GPU`` (with escalation flag).
5. Preserves all worker collection-only protections (never sets ``PAXINI_PILOT_COLLECTION_ONLY=0``,
   never promotes champion models, rejects ``--force-promote`` / ``--push-hf`` in trainer commands)
   while allowing authorised offline candidate training into isolated candidate directories.
6. Atomically writes YC §11-12 ``dashboard.json`` (``data``, ``training``, ``performance``, ``health``).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import zipfile

from paxini_grip.clp_queue import (
    CLPJob,
    CLPQueue,
    ComputeProbeResult,
    ComputeRoutingDecision,
    ComputeTarget,
    EXCLUDED_EVAL_SPLITS,
    EligibleSpecimenRecord,
    JobState,
    TriggerConfig,
    TriggerEvaluation,
    atomic_write_json,
    evaluate_training_trigger,
    file_lock,
    is_real_domain,
    probe_compute_environment,
    select_compute_target,
    utc_now_iso,
    validate_hf_revision,
    write_dashboard_atomic,
)
from paxini_grip.episode_qc import (
    SourceProvenance,
    is_production_eligible_provenance,
    normalize_source_provenance,
)

DEFAULT_HF_DATASET = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_STATE_DIR = Path("/var/lib/paxini/clp")
DEFAULT_SHIFTS_DIR = Path("/var/lib/paxini/data/inbox")

FORBIDDEN_TRAINER_TOKENS: Tuple[str, ...] = (
    "--force-promote",
    "--push-hf",
    "--auto-promote",
    "PAXINI_PILOT_COLLECTION_ONLY=0",
    "PAXINI_ALLOW_AUTO_PROMOTE=1",
)

def _has_staging_dir_segment(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if low == "staging" or low.endswith(("-staging", "_staging")):
            return True
    return False


def resolve_staging_paths(
    *,
    state_dir: Path,
    dashboard_out: Optional[Path],
    staging: bool,
) -> Tuple[Path, Path]:
    """Enforce strict staging isolation using resolved paths so ``--staging`` never mutates production state."""
    eff_state = Path(state_dir).resolve()
    if staging:
        if not _has_staging_dir_segment(eff_state):
            eff_state = (eff_state / "staging").resolve()
        if dashboard_out is not None:
            dash = Path(dashboard_out).resolve()
            if not _has_staging_dir_segment(dash):
                dash_posix = dash.as_posix()
                raw_posix = Path(dashboard_out).as_posix()
                is_prod_var = (
                    "/var/lib/paxini" in dash_posix
                    or raw_posix.startswith("/var/lib/paxini")
                )
                is_under_state = dash == eff_state or eff_state in dash.parents
                if is_prod_var and not is_under_state:
                    raise ValueError(
                        f"Refusing to write staging dashboard to non-staging production path: {dash}"
                    )
                dash = (eff_state / dash.name).resolve()
        else:
            dash = (eff_state / "dashboard.json").resolve()
    else:
        dash = (
            Path(dashboard_out).resolve()
            if dashboard_out is not None
            else (eff_state / "dashboard.json").resolve()
        )
    return eff_state, dash


def resolve_and_freeze_hf_revision(
    hf_revision: Optional[str],
    *,
    hf_dataset: str = DEFAULT_HF_DATASET,
    sync_state_path: Optional[Path] = None,
    hf_repo_info_fn: Optional[Callable[[str], Any]] = None,
) -> str:
    """Resolve and freeze an exact 40-char hexadecimal HF commit SHA.

    Explicitly rejects literal ``'main'`` (or any non-40-char mutable ref) if passed via
    ``--hf-revision``. When omitted, resolves from ``sync_state.json`` or HF ``repo_info().sha``
    and validates the resolved SHA before returning.
    """
    if hf_revision is not None:
        return validate_hf_revision(hf_revision)

    # 1. Try pinned revision from sync_state.json (written by paxini-data-sync)
    if sync_state_path is not None and sync_state_path.exists():
        try:
            sync_doc = json.loads(sync_state_path.read_text(encoding="utf-8"))
            cand = str(sync_doc.get("hf_dataset_revision") or "").strip()
            if cand:
                return validate_hf_revision(cand)
        except ValueError:
            raise
        except Exception:
            pass

    # 2. Resolve HEAD commit SHA from Hugging Face Hub and freeze it
    if hf_repo_info_fn is not None:
        info = hf_repo_info_fn(hf_dataset)
        sha = getattr(info, "sha", None) if not isinstance(info, Mapping) else info.get("sha")
        return validate_hf_revision(str(sha or ""))

    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi()
        info = api.repo_info(repo_id=hf_dataset, repo_type="dataset")
        return validate_hf_revision(str(getattr(info, "sha", "") or ""))
    except Exception as exc:
        raise ValueError(
            "Unable to resolve exact 40-char HF commit SHA automatically; pass --hf-revision <40-hex-sha>. "
            f"Root error: {exc}"
        ) from exc


def validate_trainer_command(trainer_cmd: str) -> str:
    """Reject dangerous flags that could bypass candidate-only or worker protections."""
    cleaned = str(trainer_cmd).strip()
    if not cleaned:
        raise ValueError("trainer_cmd cannot be empty")
    lower = cleaned.lower()
    for forbidden in FORBIDDEN_TRAINER_TOKENS:
        if forbidden.lower() in lower:
            raise ValueError(
                f"Forbidden token {forbidden!r} in --trainer-cmd; CLP loop only permits "
                "candidate-only offline training without auto-promotion or disabling worker protections"
            )
    return cleaned


def _resolve_domain(*candidates: Any) -> str:
    """Return the first real domain/bakery/collector identifier in priority order."""
    for cand in candidates:
        norm = str(cand or "").strip().lower()
        if is_real_domain(norm):
            return norm
    return ""


def _extract_specimen_record(
    ep: Mapping[str, Any],
    *,
    manifest_domain: str = "",
    manifest_collector: str = "",
    fallback_domain: str = "",
) -> Tuple[Optional[EligibleSpecimenRecord], bool]:
    """Convert an episode/specimen dict into an ``EligibleSpecimenRecord``.

    Enforces canonical provenance filtering via ``is_production_eligible_provenance``
    (blocking ``recorded_replay``, ``derived``, ``augmented``, ``synthetic_fixture``,
    unknown, and missing provenance).

    Domain lookup order strictly prefers:
    episode ``domain`` / ``bakery_id`` -> manifest ``domain`` / ``bakery_id`` ->
    episode ``collector_id`` -> manifest ``collector_id`` -> ``fallback_domain``.
    Per-episode ``device_id`` / ``glove_id`` are never treated as a bakery domain.

    Returns ``(record_or_None, integrity_error)``.
    """
    if not isinstance(ep, Mapping):
        return None, True

    # Tombstoned / deleted episodes are ignored cleanly
    if ep.get("deleted") or ep.get("tombstoned") or ep.get("excluded"):
        return None, False

    prov_meta: Dict[str, Any] = dict(ep)
    if "source_provenance" not in prov_meta and "provenance" in prov_meta:
        prov_meta["source_provenance"] = prov_meta["provenance"]
    eligible, _prov_reason = is_production_eligible_provenance(prov_meta)
    if not eligible:
        return None, False

    norm_prov = (
        normalize_source_provenance(prov_meta.get("source_provenance"))
        or SourceProvenance.ORIGINAL_PHYSICAL.value
    )
    orig_prov = normalize_source_provenance(prov_meta.get("original_source_provenance"))

    sid = str(
        ep.get("physical_specimen_id")
        or ep.get("specimen_id")
        or ep.get("sample_id")
        or ""
    ).strip()
    if not sid:
        return None, True

    # Build canonical class label
    if ep.get("class_label"):
        cls = str(ep["class_label"]).strip().lower()
    elif ep.get("product_identity") and ep.get("freshness"):
        cls = f"{str(ep['product_identity']).strip().lower()}|{str(ep['freshness']).strip().lower()}"
    else:
        cls = str(ep.get("label") or ep.get("product") or "").strip().lower()

    if not cls:
        return None, True

    dom = _resolve_domain(
        ep.get("domain"),
        ep.get("bakery_id"),
        manifest_domain,
        ep.get("collector_id"),
        manifest_collector,
        fallback_domain,
    )

    raw_hashes = ep.get("content_hashes")
    hashes: Tuple[str, ...]
    if isinstance(raw_hashes, (list, tuple, set)):
        hashes = tuple(sorted({str(h).strip().lower() for h in raw_hashes if str(h).strip()}))
    else:
        h_single = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or "").strip().lower()
        hashes = (h_single,) if h_single else ()

    split = str(ep.get("split") or ep.get("split_tag") or "train").strip().lower() or "train"

    return (
        EligibleSpecimenRecord(
            specimen_id=sid,
            class_label=cls,
            domain=dom,
            content_hashes=hashes,
            split=split,
            provenance=norm_prov,
            original_source_provenance=orig_prov,
        ),
        False,
    )


def _record_raw_split_tags(
    ep: Any,
    *,
    raw_splits_by_sid: Dict[str, Set[str]],
    holdout_sids: Set[str],
) -> None:
    """Collect specimen split tags & holdout/locked/test IDs across ALL raw records
    (including ineligible, replayed, and tombstoned records) BEFORE provenance filtering.
    """
    if not isinstance(ep, Mapping):
        return
    sid = str(
        ep.get("physical_specimen_id")
        or ep.get("specimen_id")
        or ep.get("sample_id")
        or ""
    ).strip()
    if not sid:
        return
    is_tombstoned = bool(ep.get("deleted") or ep.get("tombstoned") or ep.get("excluded"))
    raw_split_explicit = str(ep.get("split") or ep.get("split_tag") or "").strip().lower()
    if raw_split_explicit:
        raw_splits_by_sid.setdefault(sid, set()).add(raw_split_explicit)
        if raw_split_explicit in EXCLUDED_EVAL_SPLITS:
            holdout_sids.add(sid)
    elif not is_tombstoned:
        raw_splits_by_sid.setdefault(sid, set()).add("train")


def _ingest_manifest_payload(
    payload: Any,
    *,
    fallback_domain: str = "",
    raw_splits_by_sid: Optional[Dict[str, Set[str]]] = None,
    holdout_sids: Optional[Set[str]] = None,
) -> Tuple[List[EligibleSpecimenRecord], int]:
    records: List[EligibleSpecimenRecord] = []
    integrity_failures = 0
    raw_splits = raw_splits_by_sid if raw_splits_by_sid is not None else {}
    holdouts = holdout_sids if holdout_sids is not None else set()
    if isinstance(payload, dict):
        items = payload.get("episodes")
        if items is None:
            items = payload.get("specimens")
        if not isinstance(items, list):
            return [], 1
        manifest_domain = _resolve_domain(payload.get("domain"), payload.get("bakery_id"))
        manifest_collector = _resolve_domain(payload.get("collector_id"))
        for ep in items:
            _record_raw_split_tags(ep, raw_splits_by_sid=raw_splits, holdout_sids=holdouts)
            rec, bad = _extract_specimen_record(
                ep,
                manifest_domain=manifest_domain,
                manifest_collector=manifest_collector,
                fallback_domain=fallback_domain,
            )
            if bad:
                integrity_failures += 1
            elif rec is not None:
                records.append(rec)
    elif isinstance(payload, list):
        for ep in payload:
            _record_raw_split_tags(ep, raw_splits_by_sid=raw_splits, holdout_sids=holdouts)
            rec, bad = _extract_specimen_record(ep, fallback_domain=fallback_domain)
            if bad:
                integrity_failures += 1
            elif rec is not None:
                records.append(rec)
    else:
        integrity_failures += 1
    return records, integrity_failures


def scan_shifts_dir(shifts_dir: Path | str) -> Tuple[List[EligibleSpecimenRecord], int]:
    """Scan ``shifts_dir`` (shift ``.zip`` archives, unpacked ``manifest.json``, or ``specimens.json``).

    Returns ``(records, integrity_failures)``. Duplicate archives and timestamp-only metadata
    differences are normalized out during fingerprinting.
    """
    base = Path(shifts_dir)
    if not base.exists():
        return [], 0

    records: List[EligibleSpecimenRecord] = []
    raw_splits_by_sid: Dict[str, Set[str]] = {}
    holdout_sids: Set[str] = set()
    integrity_failures = 0

    # 1. Scan shift .zip archives
    for zp in sorted(base.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                bad_member = zf.testzip()
                if bad_member is not None:
                    integrity_failures += 1
                    continue
                manifest_names = sorted(n for n in zf.namelist() if n.endswith("manifest.json"))
                if not manifest_names:
                    integrity_failures += 1
                    continue
                for mname in manifest_names:
                    try:
                        payload = json.loads(zf.read(mname).decode("utf-8"))
                    except Exception:
                        integrity_failures += 1
                        continue
                    recs, fails = _ingest_manifest_payload(
                        payload,
                        raw_splits_by_sid=raw_splits_by_sid,
                        holdout_sids=holdout_sids,
                    )
                    records.extend(recs)
                    integrity_failures += fails
        except Exception:
            integrity_failures += 1

    # 2. Scan unpacked manifest.json / specimens.json files
    for jp in sorted(base.rglob("*.json")):
        if jp.name not in ("manifest.json", "specimens.json"):
            continue
        if any(part.startswith(".") for part in jp.relative_to(base).parts):
            continue
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            integrity_failures += 1
            continue
        recs, fails = _ingest_manifest_payload(
            payload,
            raw_splits_by_sid=raw_splits_by_sid,
            holdout_sids=holdout_sids,
        )
        records.extend(recs)
        integrity_failures += fails

    # Detect per-specimen label/split conflicts (scan-order-invariant) using ALL raw split tags
    # (including ineligible/replayed/tombstoned records) and strictly exclude any specimen ever
    # tagged holdout/test/locked_final_evaluation/untouched_final_holdout.
    grouped: Dict[str, List[EligibleSpecimenRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.specimen_id, []).append(rec)

    filtered_records: List[EligibleSpecimenRecord] = []
    for sid in sorted(set(grouped.keys()) | holdout_sids):
        group = grouped.get(sid, [])
        labels = {r.class_label.strip().lower() for r in group if r.class_label.strip()}
        eligible_splits = {(r.split.strip().lower() or "train") for r in group}
        all_splits = set(raw_splits_by_sid.get(sid, set())) | eligible_splits
        is_holdout = (sid in holdout_sids) or any(sp in EXCLUDED_EVAL_SPLITS for sp in all_splits)

        if is_holdout:
            if any(sp not in EXCLUDED_EVAL_SPLITS for sp in all_splits):
                integrity_failures += 1
            continue

        if not group:
            continue

        if len(labels) > 1 or len(all_splits) > 1:
            integrity_failures += 1
            continue
        filtered_records.extend(group)

    return filtered_records, integrity_failures


def build_candidate_trainer_env(
    job: CLPJob,
    *,
    output_dir: Path,
    metrics_out: Path,
    shifts_dir: Path,
    state_dir: Path,
    eligible_specimens_path: Optional[Path] = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Construct subprocess environment preserving worker protections while authorizing candidate training."""
    env = dict(os.environ if base_env is None else base_env)
    # Never disable worker collection-only protections: leave PAXINI_PILOT_COLLECTION_ONLY intact
    # if present (and never coerce it to 0), while strictly blocking auto-promotion.
    env["PAXINI_ALLOW_AUTO_PROMOTE"] = "0"
    env["PAXINI_CLP_CANDIDATE_ONLY"] = "1"
    env["PAXINI_CLP_CANDIDATE_TRAINING_AUTHORIZED"] = "1"
    env["PAXINI_CLP_RUN_ID"] = job.run_id
    env["PAXINI_CLP_HF_REVISION"] = job.hf_revision
    env["PAXINI_CLP_DATASET_FINGERPRINT"] = job.dataset_fingerprint
    env["PAXINI_CLP_COMPUTE_TARGET"] = job.compute_target
    env["PAXINI_CLP_CHECKPOINT_PATH"] = job.checkpoint_path or ""
    env["PAXINI_CLP_OUTPUT_DIR"] = str(output_dir)
    env["PAXINI_CLP_METRICS_OUT"] = str(metrics_out)
    env["PAXINI_CLP_SHIFTS_DIR"] = str(shifts_dir)
    env["PAXINI_CLP_STATE_DIR"] = str(state_dir)
    env["PAXINI_CLP_STAGING"] = "1" if job.staging else "0"
    env["PAXINI_CLP_EXCLUDED_SPLITS"] = ",".join(sorted(EXCLUDED_EVAL_SPLITS))
    if eligible_specimens_path is not None:
        env["PAXINI_CLP_ELIGIBLE_SPECIMENS_PATH"] = str(eligible_specimens_path)
    return env


def _split_command_argv(cmd: str, *, posix: Optional[bool] = None) -> List[str]:
    """Split a command string into argv preserving Windows drive backslashes."""
    use_posix = (os.name != "nt") if posix is None else bool(posix)
    parts = shlex.split(cmd, posix=use_posix)
    if use_posix:
        return parts
    cleaned: List[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in ('"', "'"):
            cleaned.append(part[1:-1])
        else:
            cleaned.append(part)
    return cleaned


def execute_trainer_command(
    trainer_cmd: str,
    job: CLPJob,
    *,
    state_dir: Path,
    shifts_dir: Path,
    timeout_s: int = 1400,
) -> Tuple[int, Dict[str, Any], str]:
    """Invoke authorised offline candidate training command and return ``(rc, metrics, stderr_tail)``."""
    validated_cmd = validate_trainer_command(trainer_cmd)
    output_dir = state_dir / "candidates" / job.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(job.checkpoint_path) if job.checkpoint_path else (output_dir / "checkpoint.pt")
    metrics_out = output_dir / "metrics.json"
    eligible_specimens_path = output_dir / "eligible_specimens.json"
    log_path = output_dir / "trainer.log"

    # Persist the strictly filtered, split-separated eligible specimen allowlist
    # (separates train_specimen_ids from dev_val_specimen_ids; excludes holdout/test & non-physical)
    train_sids = (
        list(job.train_specimen_ids)
        if (job.train_specimen_ids or job.dev_val_specimen_ids)
        else list(job.specimen_ids)
    )
    dev_val_sids = list(job.dev_val_specimen_ids)
    all_sids = sorted(set(train_sids) | set(dev_val_sids))
    atomic_write_json(
        eligible_specimens_path,
        {
            "run_id": job.run_id,
            "hf_revision": job.hf_revision,
            "dataset_fingerprint": job.dataset_fingerprint,
            "excluded_splits": sorted(EXCLUDED_EVAL_SPLITS),
            "train_specimen_ids": train_sids,
            "dev_val_specimen_ids": dev_val_sids,
            "specimen_ids": all_sids,
        },
    )

    fmt_values = {
        "run_id": job.run_id,
        "hf_revision": job.hf_revision,
        "dataset_fingerprint": job.dataset_fingerprint,
        "compute_target": job.compute_target,
        "checkpoint_path": str(checkpoint_path),
        "output_dir": str(output_dir),
        "metrics_out": str(metrics_out),
        "eligible_specimens_path": str(eligible_specimens_path),
        "state_dir": str(state_dir),
        "shifts_dir": str(shifts_dir),
    }
    try:
        rendered_cmd = validated_cmd.format(**fmt_values)
    except KeyError as exc:
        raise ValueError(f"Unknown placeholder in --trainer-cmd: {exc}") from exc

    argv = _split_command_argv(rendered_cmd)
    env = build_candidate_trainer_env(
        job,
        output_dir=output_dir,
        metrics_out=metrics_out,
        shifts_dir=shifts_dir,
        state_dir=state_dir,
        eligible_specimens_path=eligible_specimens_path,
    )

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            env=env,
            capture_output=True,
            text=True,
            timeout=int(timeout_s),
        )
        duration_s = round(time.monotonic() - t0, 3)
        log_path.write_text(
            f"# cmd: {argv}\n# rc: {proc.returncode}\n# duration_s: {duration_s}\n\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        metrics: Dict[str, Any] = {"duration_s": duration_s, "champion_promoted": False}
        if metrics_out.exists():
            try:
                loaded = json.loads(metrics_out.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metrics.update(loaded)
                    metrics["champion_promoted"] = False
            except Exception:
                pass
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        return int(proc.returncode), metrics, err_tail
    except subprocess.TimeoutExpired as exc:
        duration_s = round(time.monotonic() - t0, 3)
        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log_path.write_text(
            f"# cmd: {argv}\n# TIMEOUT after {timeout_s}s ({duration_s}s)\n\n"
            f"--- STDOUT ---\n{out_txt}\n--- STDERR ---\n{err_txt}\n",
            encoding="utf-8",
        )
        return 124, {"duration_s": duration_s, "champion_promoted": False}, f"trainer_timeout_after_{timeout_s}s"


def run_clp_tick(
    *,
    state_dir: Path,
    shifts_dir: Path,
    dashboard_out: Optional[Path] = None,
    hf_revision: Optional[str] = None,
    hf_dataset: str = DEFAULT_HF_DATASET,
    sync_state_path: Optional[Path] = None,
    staging: bool = False,
    trigger_config: Optional[TriggerConfig] = None,
    trainer_cmd: Optional[str] = None,
    stale_timeout_s: float = 1800.0,
    max_retries: int = 3,
    train_timeout_s: int = 1400,
    allow_local_fallback: bool = True,
    dry_run: bool = False,
    compute_probe: Optional[ComputeProbeResult] = None,
    hf_repo_info_fn: Optional[Callable[[str], Any]] = None,
    trainer_runner: Optional[Callable[[CLPJob, Path, Path], Tuple[int, Dict[str, Any], str]]] = None,
) -> Dict[str, Any]:
    """Execute one idempotent, lock-guarded CLP loop tick."""
    eff_state, eff_dash = resolve_staging_paths(
        state_dir=state_dir,
        dashboard_out=dashboard_out,
        staging=staging,
    )
    eff_state.mkdir(parents=True, exist_ok=True)
    loop_lock_path = eff_state / "clp_loop.lock"

    if trainer_cmd is not None:
        validate_trainer_command(trainer_cmd)

    # Validate & freeze exact 40-char HF revision before touching queue state
    frozen_rev = resolve_and_freeze_hf_revision(
        hf_revision,
        hf_dataset=hf_dataset,
        sync_state_path=sync_state_path,
        hf_repo_info_fn=hf_repo_info_fn,
    )

    try:
        lock_ctx = file_lock(loop_lock_path, blocking=False)
        with lock_ctx:
            queue = CLPQueue(eff_state, staging=staging)
            probe = compute_probe if compute_probe is not None else probe_compute_environment()
            routing = select_compute_target(probe, allow_local_fallback=allow_local_fallback)

            # 1. Recover any stale/disconnected RUNNING jobs (preserving run_id + checkpoint_path)
            recovered_jobs = queue.recover_stale_jobs(
                stale_timeout_s=stale_timeout_s,
                compute_decision=routing,
            )

            # 2. Scan shifts & evaluate deterministic trigger
            records, integrity_failures = scan_shifts_dir(shifts_dir)
            trigger_eval = evaluate_training_trigger(
                records,
                trained_specimen_ids=queue.trained_specimen_ids(),
                known_fingerprints=queue.known_fingerprints(),
                integrity_failures=integrity_failures,
                config=trigger_config or TriggerConfig(),
            )

            # 3. Enqueue if trigger passed (duplicate fingerprint suppressed atomically)
            enqueued_job: Optional[CLPJob] = None
            enqueued_new = False
            if trigger_eval.should_trigger:
                init_state = (
                    JobState.WAITING_FOR_GPU.value
                    if routing.job_state_hint == JobState.WAITING_FOR_GPU.value
                    else JobState.PENDING.value
                )
                cand_job, created = queue.enqueue(
                    hf_revision=frozen_rev,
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
                )
                if created:
                    ckpt_path = eff_state / "candidates" / cand_job.run_id / "checkpoint.pt"
                    cand_job = queue.update_job(
                        cand_job.run_id,
                        checkpoint_path=str(ckpt_path),
                    )
                enqueued_job = cand_job
                enqueued_new = created

            # 4. Claim & run next runnable job if trainer_cmd or trainer_runner provided
            executed_job: Optional[CLPJob] = None
            last_error: Optional[str] = None
            has_executor = (trainer_cmd is not None) or (trainer_runner is not None)

            if not dry_run and has_executor:
                claimed = queue.claim_next_runnable_job(routing)
                if claimed is not None:
                    if not claimed.checkpoint_path:
                        ckpt_path = eff_state / "candidates" / claimed.run_id / "checkpoint.pt"
                        claimed = queue.update_job(claimed.run_id, checkpoint_path=str(ckpt_path))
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
                            metrics_summary=metrics,
                            clear_error=True,
                            clear_worker_pid=True,
                            escalation_required=False,
                            mark_trained_specimens=True,
                        )
                    else:
                        next_retry = claimed.retry_count + 1
                        if next_retry >= claimed.max_retries:
                            final_state = JobState.REJECTED.value
                        else:
                            final_state = JobState.FAILED_RETRYABLE.value
                        last_error = f"trainer_exit_{rc}:{err_msg}" if err_msg else f"trainer_exit_{rc}"
                        executed_job = queue.update_job(
                            claimed.run_id,
                            state=final_state,
                            retry_count=next_retry,
                            last_error=last_error,
                            metrics_summary=metrics,
                            clear_worker_pid=True,
                        )
            elif not dry_run and not has_executor and routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                # Park any front PENDING job into WAITING_FOR_GPU with escalation flag
                queue.claim_next_runnable_job(routing)

            # 5. Atomically write YC §11-12 dashboard.json
            dashboard = write_dashboard_atomic(
                eff_dash,
                queue,
                hf_revision=frozen_rev,
                trigger_eval=trigger_eval,
                routing=routing,
                worker_protection_active=True,
                last_error=last_error,
            )

            return {
                "status": "ok",
                "locked_out": False,
                "staging": staging,
                "state_dir": str(eff_state),
                "dashboard_out": str(eff_dash),
                "hf_revision": frozen_rev,
                "recovered_run_ids": [j.run_id for j in recovered_jobs],
                "trigger": trigger_eval.to_dict(),
                "routing": routing.to_runtime_status(),
                "enqueued_run_id": enqueued_job.run_id if enqueued_job else None,
                "enqueued_new": enqueued_new,
                "executed_run_id": executed_job.run_id if executed_job else None,
                "executed_state": executed_job.state if executed_job else None,
                "dashboard": dashboard,
            }
    except BlockingIOError:
        return {
            "status": "skipped_locked",
            "locked_out": True,
            "staging": staging,
            "state_dir": str(eff_state),
            "dashboard_out": str(eff_dash),
            "hf_revision": frozen_rev,
            "utc": utc_now_iso(),
        }


def resolve_instance_paths(
    *,
    instance: Optional[str],
    state_dir: Path,
    shifts_dir: Optional[Path],
    dashboard_out: Optional[Path],
    staging: bool,
    production_shifts_dir: Path = DEFAULT_SHIFTS_DIR,
) -> Tuple[Path, Path, Optional[Path], bool]:
    """Resolve template-unit ``--instance`` overrides while guaranteeing strict staging isolation.

    When ``--instance staging`` or ``--staging`` is supplied, automatically enables
    ``staging=True`` and refuses any ``shifts_dir`` whose resolved path equals OR is a
    subdirectory/symlink inside the production inbox (``/var/lib/paxini/data/inbox``).
    """
    inst = str(instance or "").strip().lower()
    eff_staging = bool(staging or inst == "staging")
    eff_state = Path(state_dir)
    eff_dash = Path(dashboard_out) if dashboard_out is not None else None

    if inst == "staging":
        if eff_state == DEFAULT_STATE_DIR:
            eff_state = Path("/var/lib/paxini/clp-staging")
        if eff_dash is None:
            eff_dash = eff_state / "dashboard.json"

    if shifts_dir is None:
        eff_shifts = (eff_state / "shifts") if eff_staging else production_shifts_dir
    else:
        eff_shifts = Path(shifts_dir)
        if eff_staging:
            resolved_shifts = eff_shifts.resolve()
            resolved_prod = Path(production_shifts_dir).resolve()
            if resolved_shifts == resolved_prod or resolved_prod in resolved_shifts.parents:
                raise ValueError(
                    f"Staging instance refused production shifts_dir {eff_shifts} "
                    f"(resolved={resolved_shifts}, production_inbox={resolved_prod}); "
                    "use an isolated staging shifts directory (e.g. /var/lib/paxini/clp-staging/shifts)."
                )

    return eff_state, eff_shifts, eff_dash, eff_staging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Durable Paxini CLP training loop: recovers stale jobs, evaluates deterministic "
            "triggers, auto-routes compute (colab_gpu -> mac_studio_mps -> mac_studio_cpu -> "
            "WAITING_FOR_GPU), executes candidate-only training, and atomically writes dashboard.json."
        )
    )
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR, help="Persistent CLP queue/state directory.")
    parser.add_argument("--shifts-dir", type=Path, default=None, help="Directory with shift zips/manifests.")
    parser.add_argument("--dashboard-out", type=Path, default=None, help="Output path for atomic dashboard.json.")
    parser.add_argument(
        "--hf-revision",
        type=str,
        default=None,
        help="Exact 40-char HF commit SHA to pin (literal 'main' and branch refs are rejected).",
    )
    parser.add_argument("--hf-dataset", type=str, default=DEFAULT_HF_DATASET, help="HF dataset repo for SHA resolution.")
    parser.add_argument("--sync-state", type=Path, default=None, help="Optional sync_state.json for pinned HF revision.")
    parser.add_argument("--staging", action="store_true", help="Run strictly isolated in staging namespace.")
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Optional systemd template instance name (e.g. 'prod' or 'staging'). 'staging' enforces strict staging isolation.",
    )
    parser.add_argument(
        "--production-chain",
        action="store_true",
        help=(
            "Run full production CLP chain: legacy inbox scoping (HISTORICAL_NOT_PROSPECTIVE), "
            "prospective admission (clp_admit), trigger, dispatch outbox, result ingestion + "
            "clp_eval (Gen 5 + B'/C'/E' + Mechanical Baseline + Bahasa Indonesia tasks), and dashboard.json."
        ),
    )
    parser.add_argument(
        "--historical-splits",
        type=Path,
        default=None,
        help=(
            "Path to canonical historical f5e872b4 split JSON (required in production --production-chain mode; "
            "defaults to reports/ws_b/manifests/partition_6class_conservative_f5e872b4.json)."
        ),
    )
    parser.add_argument(
        "--prospective-cutoff",
        type=str,
        default="2027-01-01T00:00:00Z",
        help="UTC ISO-8601 cutoff separating legacy historical archives from prospective shifts (default: 2027-01-01T00:00:00Z).",
    )
    parser.add_argument(
        "--dispatch-mode",
        type=str,
        choices=("outbox", "inline"),
        default="outbox",
        help="Training dispatch mode in --production-chain: 'outbox' (Lightsail->Studio SSH bridge) or 'inline' (--trainer-cmd).",
    )
    parser.add_argument("--outbox-dir", type=Path, default=None, help="Override dispatch outbox directory for job.json bundles.")
    parser.add_argument("--results-inbox-dir", type=Path, default=None, help="Override dispatch results inbox directory.")
    parser.add_argument(
        "--studio-heartbeat",
        type=Path,
        default=None,
        help="Path to Mac Studio worker heartbeat JSON (default: <state-dir>/dispatch/heartbeats/studio_worker.json).",
    )
    parser.add_argument(
        "--studio-heartbeat-max-age-s",
        type=float,
        default=1200.0,
        help="Max age in seconds before Studio worker heartbeat is considered stale (default: 1200s).",
    )
    parser.add_argument(
        "--gen5-path",
        type=Path,
        default=Path("models/bakery_tacnet_v2.npz"),
        help="Path to frozen Gen 5 weights for clp_eval comparison (default: models/bakery_tacnet_v2.npz).",
    )
    parser.add_argument(
        "--no-round2-refs",
        action="store_true",
        help="Skip vendored WS-D Round 2 B'/C'/E' reference evaluation during result ingestion.",
    )
    parser.add_argument(
        "--eval-bootstrap",
        type=int,
        default=300,
        help="Bootstrap resamples for clp_eval CIs during result ingestion (default: 300).",
    )
    parser.add_argument(
        "--trigger-min-specimens",
        type=int,
        default=30,
        help="Minimum new independent eligible physical specimens required to trigger training (default: 30).",
    )
    parser.add_argument("--min-classes", type=int, default=2, help="Minimum distinct covered classes (default: 2).")
    parser.add_argument(
        "--min-specimens-per-class",
        type=int,
        default=2,
        help="Minimum eligible specimens per covered class (default: 2).",
    )
    parser.add_argument("--min-domains", type=int, default=2, help="Minimum distinct domains/collectors (default: 2).")
    parser.add_argument(
        "--min-dev-val-specimens",
        type=int,
        default=6,
        help="Minimum dev-val holdout specimens required (default: 6).",
    )
    parser.add_argument(
        "--trainer-cmd",
        type=str,
        default=None,
        help="Authorised candidate-only offline trainer command template (blocks --force-promote and --push-hf).",
    )
    parser.add_argument("--stale-timeout-s", type=float, default=1800.0, help="Stale RUNNING recovery timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="Max retries before REJECTED (default: 3).")
    parser.add_argument("--train-timeout-s", type=int, default=1400, help="Subprocess timeout per candidate training run.")
    parser.add_argument(
        "--no-local-fallback",
        action="store_true",
        help="Disable mac_studio_mps / mac_studio_cpu fallback (park in WAITING_FOR_GPU when Colab unavailable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Evaluate, recover, and update dashboard without launching trainer.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    tcfg = TriggerConfig(
        min_new_specimens=int(args.trigger_min_specimens),
        min_classes=int(args.min_classes),
        min_specimens_per_class=int(args.min_specimens_per_class),
        min_domains=int(args.min_domains),
        min_dev_val_specimens=int(args.min_dev_val_specimens),
    )
    try:
        eff_state_arg, eff_shifts_arg, eff_dash_arg, eff_staging = resolve_instance_paths(
            instance=args.instance,
            state_dir=args.state_dir,
            shifts_dir=args.shifts_dir,
            dashboard_out=args.dashboard_out,
            staging=bool(args.staging),
        )
        if bool(args.production_chain):
            from paxini_grip.clp_production import run_production_clp_tick

            result = run_production_clp_tick(
                state_dir=eff_state_arg,
                shifts_dir=eff_shifts_arg,
                dashboard_out=eff_dash_arg,
                hf_revision=args.hf_revision,
                hf_dataset=args.hf_dataset,
                sync_state_path=args.sync_state,
                historical_splits=args.historical_splits,
                prospective_cutoff_utc=str(args.prospective_cutoff),
                staging=eff_staging,
                trigger_config=tcfg,
                dispatch_mode=str(args.dispatch_mode),
                outbox_dir=args.outbox_dir,
                results_inbox_dir=args.results_inbox_dir,
                studio_heartbeat_path=args.studio_heartbeat,
                studio_heartbeat_max_age_s=float(args.studio_heartbeat_max_age_s),
                gen5_path=args.gen5_path,
                compare_round2_refs=not bool(args.no_round2_refs),
                n_bootstrap=int(args.eval_bootstrap),
                trainer_cmd=args.trainer_cmd,
                stale_timeout_s=float(args.stale_timeout_s),
                max_retries=int(args.max_retries),
                train_timeout_s=int(args.train_timeout_s),
                allow_local_fallback=not bool(args.no_local_fallback),
                dry_run=bool(args.dry_run),
            )
        else:
            result = run_clp_tick(
                state_dir=eff_state_arg,
                shifts_dir=eff_shifts_arg,
                dashboard_out=eff_dash_arg,
                hf_revision=args.hf_revision,
                hf_dataset=args.hf_dataset,
                sync_state_path=args.sync_state,
                staging=eff_staging,
                trigger_config=tcfg,
                trainer_cmd=args.trainer_cmd,
                stale_timeout_s=float(args.stale_timeout_s),
                max_retries=int(args.max_retries),
                train_timeout_s=int(args.train_timeout_s),
                allow_local_fallback=not bool(args.no_local_fallback),
                dry_run=bool(args.dry_run),
            )
    except ValueError as exc:
        print(f"[clp-loop] ERROR: {exc}", file=sys.stderr)
        return 2

    if result.get("locked_out"):
        print(f"[clp-loop] skipped: lock held at {result['state_dir']}")
        return 0

    trig = result["trigger"]
    rout = result["routing"]
    print(
        f"[clp-loop] staging={result['staging']} rev={result['hf_revision'][:12]} "
        f"new_specimens={trig['new_eligible_specimens']}/{trig['thresholds']['min_new_specimens']} "
        f"trigger={trig['should_trigger']} target={rout['selected_target']} "
        f"recovered={len(result['recovered_run_ids'])} "
        f"enqueued={result['enqueued_run_id'] or 'none'} "
        f"executed={result['executed_run_id'] or 'none'}({result['executed_state'] or '-'}) "
        f"health={result['dashboard']['health']['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
