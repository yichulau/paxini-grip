#!/usr/bin/env python3
"""Mac Studio CLP Training Poller & Fallback Worker ($0 Git Control-Plane / Local / SSH Bridge).

Invoked every ~5 minutes by macOS launchd (``deploy/com.paxini.clp-studio-worker.plist``)
in ``--bridge-mode git`` (default production transport over dedicated branch ``clp-dispatch``)
or ``--bridge-mode local`` for isolated staging/testing.

PUBLIC-REPO SAFETY CONTRACT (``--bridge-mode git``):
  - Dedicated branch ``clp-dispatch`` (NEVER ``master``/``main``) carries ONLY small control
    metadata JSON files (``job.json``, ``result.json``, ``studio_worker.json``).
  - Dataset archives are downloaded BY REFERENCE from the public Hugging Face dataset
    (``YiChuLau/paxini-paper-bag-tactile-91hz``) at the exact frozen 40-char revision,
    with per-archive SHA-256 verification and restart-safe re-download on mismatch.
  - NEVER downloads or trains on ``LOCKED_FINAL_EVALUATION`` / holdout / quarantine paths.
  - Candidate model weights (``.npz``/``.pt``) stay strictly on Mac Studio. Evaluation
    against Gen 5 (358/475 overlap disclosed), B'/C'/E', and Mechanical Baseline on
    ``DEVELOPMENT_VALIDATION`` plus Bahasa Indonesia active-learning tasks runs locally on
    Studio, and ONLY the small metrics/eval summary returns in ``result.json``.

Safety guarantees:
  - Candidate-only training: never promotes champion, never pushes to HF, never weakens
    worker collection-only locks.
  - Never prints secrets or credentials.
  - Zero unconditional POSIX-only imports (Windows / macOS / Linux compatible).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.parse
import urllib.request
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.clp_evaluator import (
    CANONICAL_6_CLASSES,
    GEN5_DEFAULT_MODEL_PATH,
    _sha256_file,
    load_prospective_manifest,
    select_eligible_dev_val_episodes,
    select_eligible_train_episodes,
)
from paxini_grip.clp_production import (
    DEFAULT_HISTORICAL_SPLITS_PATH,
    DISPATCH_BRANCH_DEFAULT,
    DISPATCH_RESULT_SCHEMA,
    HFArchiveResolutionError,
    RESULT_CONSUMED_MARKER,
    STUDIO_HEARTBEAT_SCHEMA,
    _run_default_clp_eval,
    _summarize_eval_for_dashboard,
    compute_train_dev_val_fingerprint,
    is_forbidden_archive_rel_path,
    is_result_consumed,
    load_canonical_historical_train_sets,
    load_forbidden_historical_eval_sets,
    load_forbidden_historical_non_train_sets,
    resolve_hf_archive_paths,
    sanitize_public_dispatch_result,
    validate_dispatch_branch_name,
    validate_git_dispatch_tree,
)
from paxini_grip.prospective_admission import (
    STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK,
    _resolve_domain_and_label,
    load_historical_split_index,
)
from paxini_grip.worker_compatibility import (
    PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED,
    WorkerCompatibilityConfirmation,
    evaluate_prospective_worker_compatibility,
)
from paxini_grip.episode_qc import (
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from paxini_grip.clp_queue import (
    ComputeProbeResult,
    ComputeRoutingDecision,
    ComputeTarget,
    JobState,
    TERMINAL_STATES,
    atomic_write_json,
    file_lock,
    parse_utc_iso,
    probe_compute_environment,
    select_compute_target,
    utc_now_iso,
    validate_hf_revision,
)

DEFAULT_GIT_REPO_URL = "https://github.com/yichulau/paxini-grip.git"


def configure_bounded_threads(max_threads: int) -> int:
    """Bound BLAS/OpenMP/PyTorch CPU threads so Studio interactive workloads stay responsive."""
    n = max(1, int(max_threads))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:
        import torch  # type: ignore[import-not-found]

        torch.set_num_threads(n)
    except Exception:
        pass
    return n


def detect_torch_runtime() -> Dict[str, Any]:
    """Inspect whether PyTorch + MPS are available in the active Python interpreter."""
    try:
        import torch  # type: ignore[import-not-found]

        ver = str(getattr(torch, "__version__", "unknown"))
        mps = bool(hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        return {
            "torch_available": True,
            "mps_available": mps,
            "torch_version": ver,
            "python_executable": sys.executable,
            "torch_detail": f"torch={ver};mps={'yes' if mps else 'no'}",
        }
    except Exception as exc:
        return {
            "torch_available": False,
            "mps_available": False,
            "torch_version": None,
            "python_executable": sys.executable,
            "torch_detail": (
                f"torch_missing_in_interpreter:{sys.executable} ({type(exc).__name__}); "
                "point launchd plist ProgramArguments[0] to a venv with PyTorch+MPS"
            ),
        }


def build_studio_heartbeat_payload(
    probe: ComputeProbeResult,
    *,
    worker_host: Optional[str] = None,
    active_run_id: Optional[str] = None,
    max_threads: int = 4,
    torch_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    tinfo = dict(torch_info) if torch_info is not None else detect_torch_runtime()
    if not probe.torch_available and tinfo.get("torch_available"):
        tinfo["torch_detail"] = "torch_unavailable_in_probe"
    return {
        "schema": STUDIO_HEARTBEAT_SCHEMA,
        "timestamp_utc": utc_now_iso(),
        "worker_host": worker_host or socket.gethostname(),
        "python_executable": str(tinfo.get("python_executable") or sys.executable),
        "torch_version": tinfo.get("torch_version"),
        "torch_detail": str(tinfo.get("torch_detail") or ""),
        "colab_available": bool(probe.colab_available),
        "colab_detail": str(probe.colab_detail),
        "torch_available": bool(probe.torch_available),
        "mps_available": bool(probe.mps_available),
        "cpu_available": bool(probe.cpu_available),
        "load_avg_1m": round(float(probe.load_avg_1m), 3),
        "cpu_count": int(probe.cpu_count),
        "available_ram_gb": round(float(probe.available_ram_gb), 2),
        "max_threads": int(max_threads),
        "active_run_id": active_run_id,
    }


def probe_colab_noninteractive(
    *,
    colab_probe_cmd: Optional[str] = None,
    colab_driver_cmd: Optional[str] = None,
) -> Tuple[bool, str]:
    """Probe whether a non-interactive Antigravity Colab L4 driver is callable from Studio."""
    env_flag = os.environ.get("PAXINI_COLAB_GPU_AVAILABLE", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True, "env:PAXINI_COLAB_GPU_AVAILABLE"

    probe_cmd = (colab_probe_cmd or os.environ.get("PAXINI_COLAB_PROBE_CMD") or "").strip()
    if probe_cmd:
        try:
            proc = subprocess.run(
                shlex.split(probe_cmd, posix=(os.name != "nt")),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0:
                return True, f"probe_cmd_ok:{(proc.stdout or '').strip()[:80]}"
            return False, f"probe_cmd_exit_{proc.returncode}"
        except Exception as exc:
            return False, f"probe_cmd_error:{type(exc).__name__}"

    driver_cmd = (colab_driver_cmd or os.environ.get("PAXINI_COLAB_DRIVER_CMD") or "").strip()
    if driver_cmd:
        argv = shlex.split(driver_cmd, posix=(os.name != "nt"))
        if argv and (Path(argv[0]).exists() or shutil.which(argv[0])):
            return True, f"colab_driver_ready:{argv[0]}"
        return False, "colab_driver_binary_not_found"

    return False, "colab_noninteractive_driver_unavailable"


# ---------------------------------------------------------------------------
# Reference-Based HF Archive Download + Restart-Safe SHA-256 Verification
# ---------------------------------------------------------------------------


def _download_hf_archive_to_part(
    *,
    hf_dataset: str,
    hf_revision: str,
    rel_path: str,
    part_path: Path,
    hf_local_mirror: Optional[Path] = None,
    archive_downloader: Optional[Callable[[str, str, str, Path], None]] = None,
    timeout_s: int = 180,
) -> None:
    """Download one archive by reference at the exact frozen HF revision into ``part_path``."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_downloader is not None:
        archive_downloader(hf_dataset, hf_revision, rel_path, part_path)
        return

    mirror_root = hf_local_mirror
    if mirror_root is None:
        env_mirror = os.environ.get("PAXINI_HF_LOCAL_MIRROR", "").strip()
        if env_mirror:
            mirror_root = Path(env_mirror)
    if mirror_root is not None:
        rev_cand = Path(mirror_root) / hf_revision / rel_path
        flat_cand = Path(mirror_root) / rel_path
        src = rev_cand if rev_cand.is_file() else flat_cand
        if not src.is_file():
            raise FileNotFoundError(f"Archive {rel_path!r} not found in HF local mirror {mirror_root}")
        shutil.copy2(src, part_path)
        return

    # Try huggingface_hub if installed (anonymous public dataset read at exact revision)
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        cached = hf_hub_download(
            repo_id=hf_dataset,
            repo_type="dataset",
            filename=rel_path,
            revision=hf_revision,
        )
        shutil.copy2(Path(cached), part_path)
        return
    except ImportError:
        pass

    # Pure stdlib HTTPS resolve URL fallback with exact pinned commit revision
    encoded_path = "/".join(urllib.parse.quote(seg, safe="") for seg in rel_path.split("/"))
    url = f"https://huggingface.co/datasets/{hf_dataset}/resolve/{hf_revision}/{encoded_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "paxini-clp-studio-worker/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, part_path.open("wb") as out_fh:
        shutil.copyfileobj(resp, out_fh, length=1 << 20)
        out_fh.flush()
        os.fsync(out_fh.fileno())


def ensure_verified_archive(
    *,
    dst_path: Path,
    expected_sha256: str,
    fetch_to_part: Callable[[Path], None],
) -> Path:
    """Restart-safe archive transfer: verify existing SHA-256, re-download on mismatch, fail closed."""
    exp = str(expected_sha256 or "").strip().lower()
    if dst_path.exists() and dst_path.is_file():
        if not exp:
            return dst_path
        actual = _sha256_file(dst_path).lower()
        if actual == exp:
            return dst_path
        # Corrupted or partial file from an earlier interrupted transfer -> delete & re-download
        try:
            dst_path.unlink()
        except OSError:
            pass

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.with_name(f".{dst_path.name}.part.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        fetch_to_part(part_path)
        if not part_path.exists() or not part_path.is_file():
            raise FileNotFoundError(f"Archive download did not create expected file: {dst_path.name}")
        if exp:
            got = _sha256_file(part_path).lower()
            if got != exp:
                raise RuntimeError(
                    f"archive_sha256_mismatch:{dst_path.name}:actual={got[:16]}!=expected={exp[:16]}"
                )
        os.replace(part_path, dst_path)
        return dst_path
    finally:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass


def _optional_age_hours(meta: Mapping[str, Any]) -> Optional[float]:
    """Return finite storage duration in hours when explicitly known, else ``None`` (never fabricate 0.0)."""
    hier = meta.get("specimen_hierarchy") if isinstance(meta.get("specimen_hierarchy"), Mapping) else {}
    if (
        str(meta.get("storage_age_status") or "").strip().lower() == "unknown"
        or meta.get("storage_age_known") is False
        or str(hier.get("storage_age_status") or "").strip().lower() == "unknown"
        or hier.get("storage_age_known") is False
    ):
        return None
    raw_age: Any = meta.get("storage_duration_hours")
    if raw_age is None:
        raw_age = meta.get("age_hours")
    if raw_age is None:
        raw_age = hier.get("storage_duration_hours", hier.get("age_hours"))
    if raw_age is None or isinstance(raw_age, bool):
        return None
    if isinstance(raw_age, str) and raw_age.strip().lower() in (
        "",
        "none",
        "null",
        "unknown",
        "n/a",
        "na",
        "hunk",
    ):
        return None
    try:
        val = float(raw_age)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def build_local_working_manifest_from_archives(
    *,
    job_doc: Mapping[str, Any],
    local_shifts_dir: Path,
    out_manifest_path: Path,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Path:
    """Construct an ephemeral Studio-local working manifest strictly for the job's
    ``train_specimen_ids`` and ``dev_val_specimen_ids`` from verified downloaded archives.

    NEVER touches or emits any ``LOCKED_FINAL_EVALUATION`` or unlisted specimens, and verifies
    ``train_dev_val_fingerprint`` fail-closed against ``job_doc``.
    """
    train_sid_map = {str(s).strip().lower(): str(s).strip() for s in (job_doc.get("train_specimen_ids") or ()) if str(s).strip()}
    dev_val_sid_map = {str(s).strip().lower(): str(s).strip() for s in (job_doc.get("dev_val_specimen_ids") or ()) if str(s).strip()}
    overlap = set(train_sid_map) & set(dev_val_sid_map)
    if overlap:
        raise ValueError(f"Refusing job {job_doc.get('run_id')}: train/dev_val specimen overlap {sorted(overlap)[:5]}")
    if not train_sid_map:
        raise ValueError(f"Job {job_doc.get('run_id')} has empty train_specimen_ids")

    staging_source_mode = str(job_doc.get("staging_source_mode") or "").strip()
    is_staging_repack = staging_source_mode == STAGING_SOURCE_MODE_HF_HISTORICAL_TRAIN_REPACK
    if is_staging_repack and not bool(job_doc.get("staging", False)):
        raise ValueError(
            f"Refusing job {job_doc.get('run_id')}: staging_source_mode={staging_source_mode!r} "
            "is strictly forbidden when staging=False"
        )

    forb_hist_sids, forb_hist_raw_shas, forb_hist_act_shas = load_forbidden_historical_non_train_sets()
    if forb_hist_sids:
        leaked_job_sids = sorted(
            s for s in (*train_sid_map.keys(), *dev_val_sid_map.keys()) if s in forb_hist_sids
        )
        if leaked_job_sids:
            raise ValueError(
                f"Refusing job {job_doc.get('run_id')}: references forbidden historical non-train "
                f"(independent_val/untouched_final_holdout/embargo/quarantine) specimen(s) {leaked_job_sids[:5]}"
            )

    whitelist_shas: Optional[Set[str]] = None
    canon_train_raw_shas: frozenset[str] = frozenset()
    if is_staging_repack:
        # Verify canonical historical splits integrity before loading any episode
        load_historical_split_index(DEFAULT_HISTORICAL_SPLITS_PATH, require_canonical=True)
        _, canon_train_raw_shas, _ = load_canonical_historical_train_sets(DEFAULT_HISTORICAL_SPLITS_PATH)
        raw_wl = job_doc.get("whitelisted_raw_tactile_sha256s") or ()
        wl_norm = {str(s).strip().lower() for s in raw_wl if str(s).strip()}
        if wl_norm:
            leaked_wl = sorted(s for s in wl_norm if s in forb_hist_raw_shas or (canon_train_raw_shas and s not in canon_train_raw_shas))
            if leaked_wl:
                raise ValueError(
                    f"Refusing staging repack job {job_doc.get('run_id')}: whitelisted hash(es) not in "
                    f"canonical historical TRAIN: {leaked_wl[:3]}"
                )
            whitelist_shas = wl_norm

    admitted_episodes: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()
    shifts_root = Path(local_shifts_dir).resolve()

    for rel_arch in sorted(set(str(a).strip().replace("\\", "/") for a in (job_doc.get("prospective_archives") or ()) if str(a).strip())):
        if is_forbidden_archive_rel_path(rel_arch):
            raise ValueError(f"Forbidden archive path in job: {rel_arch!r}")
        zp = (shifts_root / rel_arch).resolve()
        if not zp.exists() or not zp.is_file():
            raise FileNotFoundError(f"Verified archive missing on disk: {zp}")

        with zipfile.ZipFile(zp, "r") as zf:
            names = set(zf.namelist())
            # Build optional lookup from manifest.json inside zip
            man_by_ep: Dict[str, Mapping[str, Any]] = {}
            for mn in sorted(n for n in names if n.endswith("manifest.json")):
                try:
                    mdoc = json.loads(zf.read(mn).decode("utf-8"))
                    if isinstance(mdoc, Mapping) and isinstance(mdoc.get("episodes"), list):
                        for ep_row in mdoc["episodes"]:
                            if isinstance(ep_row, Mapping) and ep_row.get("episode_id"):
                                man_by_ep[str(ep_row["episode_id"])] = ep_row
                except Exception:
                    continue

            meta_members = sorted(n for n in names if n.endswith("_meta.json") and not n.endswith("shift_meta.json"))
            for mm in meta_members:
                try:
                    meta = json.loads(zf.read(mm).decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(meta, Mapping):
                    continue
                raw_sid = str(
                    meta.get("physical_specimen_id")
                    or meta.get("specimen_id")
                    or meta.get("sample_id")
                    or ""
                ).strip()
                sid_low = raw_sid.lower()
                if sid_low in train_sid_map:
                    sid = train_sid_map[sid_low]
                    partition = "TRAIN"
                elif sid_low in dev_val_sid_map:
                    sid = dev_val_sid_map[sid_low]
                    partition = "DEVELOPMENT_VALIDATION"
                else:
                    # Strictly exclude LOCKED_FINAL_EVALUATION, QUARANTINE, and any unlisted specimen
                    continue

                ep_id = str(meta.get("episode_id") or Path(mm).name[: -len("_meta.json")]).strip()
                man_row = man_by_ep.get(ep_id, {})
                npz_member = str(
                    meta.get("npz_rel_path")
                    or meta.get("npz_file")
                    or man_row.get("npz_file")
                    or (mm[: -len("_meta.json")] + ".npz")
                ).replace("\\", "/").lstrip("/")
                if npz_member not in names:
                    alt = mm[: -len("_meta.json")] + ".npz"
                    if alt in names:
                        npz_member = alt

                claimed_raw_sha = str(
                    meta.get("raw_tactile_sha256")
                    or meta.get("content_sha256")
                    or man_row.get("raw_tactile_sha256")
                    or ""
                ).strip().lower()
                claimed_act_sha = str(meta.get("active_contact_tactile_sha256") or "").strip().lower()
                computed_raw_sha = ""
                computed_act_sha = ""
                if npz_member in names:
                    import io as _io

                    try:
                        with np.load(_io.BytesIO(zf.read(npz_member)), allow_pickle=False) as d_npz:
                            if "tactile_taxels" in d_npz.files and "resultant_wrench" in d_npz.files:
                                tax_arr = d_npz["tactile_taxels"]
                                wr_arr = d_npz["resultant_wrench"]
                                computed_raw_sha = compute_raw_tactile_sha256(tax_arr, wr_arr).lower()
                                computed_act_sha = compute_active_contact_tactile_sha256(tax_arr, wr_arr).lower()
                    except Exception as exc:
                        raise ValueError(
                            f"Refusing archive {rel_arch!r}: episode {ep_id!r} unreadable .npz member "
                            f"{npz_member!r}: {exc}"
                        ) from exc
                if claimed_raw_sha and computed_raw_sha and claimed_raw_sha != computed_raw_sha:
                    raise ValueError(
                        f"Refusing archive {rel_arch!r}: episode {ep_id!r} raw_tactile_sha256 mismatch "
                        f"(claimed={claimed_raw_sha[:16]}!=computed={computed_raw_sha[:16]})"
                    )
                hashes_verified = bool(computed_raw_sha)
                raw_sha = computed_raw_sha or claimed_raw_sha
                act_sha = computed_act_sha or claimed_act_sha
                if (
                    (raw_sha and raw_sha in forb_hist_raw_shas)
                    or (claimed_raw_sha and claimed_raw_sha in forb_hist_raw_shas)
                    or (act_sha and act_sha in forb_hist_act_shas)
                    or (claimed_act_sha and claimed_act_sha in forb_hist_act_shas)
                ):
                    raise ValueError(
                        f"Refusing archive {rel_arch!r}: episode {ep_id!r} matches forbidden historical "
                        "non-train (independent_val/untouched_final_holdout/embargo/quarantine) content hash"
                    )
                if is_staging_repack:
                    if not hashes_verified:
                        raise ValueError(
                            f"Refusing archive {rel_arch!r}: staging repack episode {ep_id!r} "
                            "missing verifiable .npz tactile content"
                        )
                    if whitelist_shas is not None and raw_sha not in whitelist_shas:
                        continue
                    if canon_train_raw_shas and raw_sha not in canon_train_raw_shas:
                        raise ValueError(
                            f"Refusing archive {rel_arch!r}: staging repack episode {ep_id!r} "
                            f"({raw_sha[:16]}) is NOT in canonical historical TRAIN"
                        )
                compat_ok, compat_reason = evaluate_prospective_worker_compatibility(
                    meta,
                    raw_tactile_sha256=raw_sha or None,
                    active_contact_tactile_sha256=act_sha or None,
                    source_archive=rel_arch,
                    trust_legacy_historical=False,
                    allow_staging_synthetic_fixture=bool(job_doc.get("staging", False)),
                    hashes_verified_from_content=hashes_verified,
                    extra_authorised_historical_train_raw_shas=(canon_train_raw_shas if is_staging_repack else None),
                    confirmation=worker_compatibility,
                )
                if not compat_ok:
                    raise ValueError(
                        f"Refusing archive {rel_arch!r}: episode {ep_id!r} blocked by prospective "
                        f"worker compatibility guard ({compat_reason or PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED})"
                    )
                resolved_dom, resolved_lbl, _lbl_errs = _resolve_domain_and_label(meta)
                lbl = str(
                    resolved_lbl
                    or meta.get("canonical_label")
                    or meta.get("ground_truth_label")
                    or meta.get("label")
                    or meta.get("object_label")
                    or ""
                ).strip().lower()
                is_neg = (resolved_dom == "negative_object") or bool(meta.get("is_negative_control", False)) or (
                    str(meta.get("recording_domain") or "").strip().lower() == "negative_object"
                )
                rec_domain = "negative_object" if is_neg else "bread"

                dedup_k = (ep_id, raw_sha or npz_member)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                eff_age_hours = _optional_age_hours(meta)
                admitted_episodes.append(
                    {
                        "episode_id": ep_id,
                        "physical_specimen_id": sid,
                        "partition": partition,
                        "recording_domain": rec_domain,
                        "canonical_label": lbl,
                        "label": lbl,
                        "raw_tactile_sha256": raw_sha,
                        "active_contact_tactile_sha256": act_sha,
                        "bakery_id": str(meta.get("bakery_id") or ""),
                        "production_batch_id": str(meta.get("production_batch_id") or meta.get("batch_id") or ""),
                        "pack_id": str(meta.get("pack_id") or ""),
                        "loaf_id": str(meta.get("loaf_id") or ""),
                        "age_hours": eff_age_hours,
                        "storage_duration_hours": eff_age_hours,
                        "pinch_index": int(meta.get("pinch_index") or 1),
                        "finger_names": list(meta.get("finger_names") or []),
                        "source_provenance": meta.get("source_provenance"),
                        "source_archive": rel_arch,
                        "npz_file": npz_member,
                        "hf_revision": str(job_doc.get("hf_revision") or ""),
                    }
                )

    admitted_episodes.sort(key=lambda x: (str(x["episode_id"]), str(x["raw_tactile_sha256"])))
    computed_tdv_fp = compute_train_dev_val_fingerprint(
        admitted_episodes,
        train_specimen_ids=train_sid_map.values(),
        dev_val_specimen_ids=dev_val_sid_map.values(),
    )
    expected_tdv_fp = str(job_doc.get("train_dev_val_fingerprint") or "").strip().lower()
    if expected_tdv_fp and computed_tdv_fp != expected_tdv_fp:
        raise RuntimeError(
            f"train_dev_val_fingerprint_mismatch:actual={computed_tdv_fp[:16]}!=expected={expected_tdv_fp[:16]}"
        )

    work_manifest = {
        "schema": "paxini_studio_local_work_manifest_v1",
        "ephemeral_local_only": True,
        "run_id": str(job_doc.get("run_id") or ""),
        "hf_revision": str(job_doc.get("hf_revision") or ""),
        "is_staging": bool(job_doc.get("staging", False)),
        **(
            {
                "staging_source_mode": staging_source_mode,
                "staging_not_generalization_claim": True,
            }
            if is_staging_repack
            else {}
        ),
        "dataset_fingerprint": str(job_doc.get("dataset_fingerprint") or ""),
        "train_dev_val_fingerprint": computed_tdv_fp,
        "admitted_episodes": admitted_episodes,
    }
    atomic_write_json(out_manifest_path, work_manifest)
    return out_manifest_path


def _is_result_terminal_or_consumed(res_path: Path, *, job_updated_at: Optional[str] = None) -> bool:
    """Return True if an inbox ``result.json`` is terminal or already consumed with no newer retry."""
    if not res_path.exists() or not res_path.is_file():
        return False
    try:
        doc = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, Mapping):
        return False
    status = str(doc.get("status") or "").strip().upper()
    if status in TERMINAL_STATES:
        return True
    if bool(doc.get("consumed", False)):
        return True
    marker = res_path.with_name(RESULT_CONSUMED_MARKER)
    if marker.exists() and is_result_consumed(res_path):
        # If the job was NOT updated after the result was consumed, skip it
        try:
            mdoc = json.loads(marker.read_text(encoding="utf-8"))
            cons_dt = parse_utc_iso(str(mdoc.get("consumed_at_utc") or ""))
            job_dt = parse_utc_iso(job_updated_at)
            if cons_dt is None or job_dt is None or job_dt <= cons_dt:
                return True
        except Exception:
            return True
    return False


# ---------------------------------------------------------------------------
# Bridge Transports: Git Control-Plane, Local Filesystem, SSH/SCP
# ---------------------------------------------------------------------------


class LocalBridge:
    """Direct local filesystem dispatch bridge (for staging / unit tests / same-host runs)."""

    weights_stay_local: bool = False

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.outbox_dir = self.state_dir / "dispatch" / "outbox"
        self.inbox_dir = self.state_dir / "dispatch" / "inbox"
        self.heartbeat_path = self.state_dir / "dispatch" / "heartbeats" / "studio_worker.json"

    def push_heartbeat(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.heartbeat_path, payload)

    def list_pending_run_ids(self) -> List[str]:
        if not self.outbox_dir.exists():
            return []
        pending: List[str] = []
        for jf in sorted(self.outbox_dir.glob("*/job.json")):
            run_id = jf.parent.name
            job_updated = None
            try:
                jdoc = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(jdoc, Mapping):
                    if (
                        str(jdoc.get("state") or "").upper() in TERMINAL_STATES
                        or bool(jdoc.get("terminal", False))
                        or bool(jdoc.get("consumed", False))
                    ):
                        continue
                    job_updated = str(jdoc.get("updated_at_utc") or "") or None
            except Exception:
                pass
            res_p = self.inbox_dir / run_id / "result.json"
            if _is_result_terminal_or_consumed(res_p, job_updated_at=job_updated):
                continue
            pending.append(run_id)
        return pending

    def pull_job_bundle(
        self,
        run_id: str,
        local_job_dir: Path,
        *,
        worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    ) -> Tuple[Dict[str, Any], Path, Path]:
        local_job_dir.mkdir(parents=True, exist_ok=True)
        src_job = self.outbox_dir / run_id / "job.json"
        dst_job = local_job_dir / "job.json"
        shutil.copy2(src_job, dst_job)
        job_doc = json.loads(dst_job.read_text(encoding="utf-8"))

        manifest_src = Path(str(job_doc["manifest_path"]))
        manifest_dst = local_job_dir / manifest_src.name
        if manifest_src.resolve() != manifest_dst.resolve():
            shutil.copy2(manifest_src, manifest_dst)

        shifts_src = Path(str(job_doc["shifts_dir"]))
        # Verify per-archive SHA-256 if recorded on job_doc
        arch_shas = job_doc.get("archive_sha256s") or {}
        if isinstance(arch_shas, Mapping):
            for rel_arch, exp_sha in arch_shas.items():
                if not exp_sha:
                    continue
                arch_p = shifts_src / str(rel_arch)
                if not arch_p.exists():
                    raise FileNotFoundError(f"Referenced shift archive missing: {arch_p}")
                got_sha = _sha256_file(arch_p).lower()
                if got_sha != str(exp_sha).strip().lower():
                    raise RuntimeError(
                        f"archive_sha256_mismatch:{rel_arch}:actual={got_sha[:16]}!=expected={str(exp_sha)[:16]}"
                    )

        return job_doc, manifest_dst, shifts_src

    def push_result(self, run_id: str, local_artifacts: Mapping[str, Path], result_doc: Mapping[str, Any]) -> Path:
        dst_dir = self.inbox_dir / run_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        for rel_name, src_path in local_artifacts.items():
            if src_path.exists() and src_path.is_file():
                dst_p = dst_dir / rel_name
                if src_path.resolve() != dst_p.resolve():
                    shutil.copy2(src_path, dst_p)
        result_path = dst_dir / "result.json"
        atomic_write_json(result_path, result_doc)
        return result_path


class GitDispatchBridge:
    """$0 Git control-plane bridge using plain ``git`` CLI (NO ``gh`` CLI).

    - Uses dedicated branch ``clp-dispatch`` (NEVER ``master``/``main``).
    - Pulls small ``job.json`` control metadata, downloads referenced archives BY REFERENCE
      from the public HF dataset at the exact frozen 40-char revision, verifies every archive
      SHA-256 (re-downloading on mismatch), and builds a Studio-local working manifest strictly
      filtered to ``train_specimen_ids`` + ``dev_val_specimen_ids``.
    - Keeps candidate weights strictly on Studio; pushes ONLY small control/eval ``result.json``
      and ``studio_worker.json`` heartbeat after passing ``validate_git_dispatch_tree``.
    """

    weights_stay_local: bool = True

    def __init__(
        self,
        *,
        repo_url: str = DEFAULT_GIT_REPO_URL,
        clone_dir: Path | str,
        branch: str = DISPATCH_BRANCH_DEFAULT,
        instance: str = "production",
        hf_local_mirror: Optional[Path | str] = None,
        archive_downloader: Optional[Callable[[str, str, str, Path], None]] = None,
        hf_tree_lister: Optional[Callable[[str, str], Sequence[Mapping[str, Any]]]] = None,
        worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    ) -> None:
        self.repo_url = str(repo_url).strip()
        self.clone_dir = Path(clone_dir).resolve()
        self.branch = validate_dispatch_branch_name(branch)
        inst = str(instance or "production").strip().lower()
        if inst not in ("production", "staging"):
            raise ValueError(f"Invalid dispatch instance {instance!r}; expected 'production' or 'staging'")
        self.instance = inst
        self.hf_local_mirror = Path(hf_local_mirror).resolve() if hf_local_mirror is not None else None
        self.archive_downloader = archive_downloader
        self.hf_tree_lister = hf_tree_lister
        self.worker_compatibility = worker_compatibility

    def _run_git(self, args: Sequence[str], *, check: bool = True, timeout_s: int = 90) -> subprocess.CompletedProcess[str]:
        cmd = ["git", "-C", str(self.clone_dir), *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed ({proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
            )
        return proc

    def _sync_clone(self) -> None:
        self.clone_dir.mkdir(parents=True, exist_ok=True)
        if not (self.clone_dir / ".git").exists():
            self._run_git(["init"])
            self._run_git(["remote", "add", "origin", self.repo_url])
        else:
            cur = self._run_git(["remote", "get-url", "origin"], check=False).stdout.strip()
            if cur != self.repo_url:
                self._run_git(["remote", "set-url", "origin", self.repo_url])

        name_p = self._run_git(["config", "--get", "user.name"], check=False)
        if name_p.returncode != 0 or not name_p.stdout.strip():
            self._run_git(["config", "user.name", "Paxini Studio CLP Worker"])
        email_p = self._run_git(["config", "--get", "user.email"], check=False)
        if email_p.returncode != 0 or not email_p.stdout.strip():
            self._run_git(["config", "user.email", "studio-worker@paxini.local"])

        fetch = self._run_git(["fetch", "--prune", "origin", self.branch], check=False)
        remote_exists = fetch.returncode == 0 and (
            self._run_git(["rev-parse", "--verify", f"refs/remotes/origin/{self.branch}"], check=False).returncode == 0
        )
        if remote_exists:
            self._run_git(["checkout", "-B", self.branch, f"origin/{self.branch}"])
            self._run_git(["reset", "--hard", f"origin/{self.branch}"])
            self._run_git(["clean", "-fd"])
        else:
            cur_b = self._run_git(["symbolic-ref", "--short", "HEAD"], check=False).stdout.strip()
            if cur_b != self.branch:
                has_local = (
                    self._run_git(["rev-parse", "--verify", f"refs/heads/{self.branch}"], check=False).returncode == 0
                )
                if has_local:
                    self._run_git(["checkout", self.branch])
                else:
                    self._run_git(["checkout", "--orphan", self.branch])
                    self._run_git(["rm", "-rf", "--ignore-unmatch", "."], check=False)

        active = self._run_git(["symbolic-ref", "--short", "HEAD"]).stdout.strip()
        validate_dispatch_branch_name(active)

    def _commit_and_push_json(
        self,
        rel_path: str,
        payload: Mapping[str, Any],
        *,
        commit_msg: str,
        ignore_keys_for_noop: Sequence[str] = (),
    ) -> Path:
        self._sync_clone()
        target = self.clone_dir / rel_path
        if ignore_keys_for_noop and target.exists() and target.is_file():
            try:
                prev = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(prev, Mapping):
                    skip_k = set(ignore_keys_for_noop)
                    prev_cmp = {k: v for k, v in prev.items() if k not in skip_k}
                    new_cmp = {k: v for k, v in payload.items() if k not in skip_k}
                    if prev_cmp == new_cmp:
                        return target
            except Exception:
                pass
        atomic_write_json(target, payload)
        # Fail-closed validation: NEVER allow .zip/.npz/.pt/manifests/locked-eval/secrets on public branch
        validate_git_dispatch_tree(self.clone_dir)

        self._run_git(["add", rel_path])
        if not self._run_git(["status", "--porcelain"]).stdout.strip():
            return target

        self._run_git(["commit", "-m", commit_msg])

        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            validate_git_dispatch_tree(self.clone_dir)
            push = self._run_git(["push", "origin", f"HEAD:refs/heads/{self.branch}"], check=False)
            if push.returncode == 0:
                return target
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"git push origin {self.branch} failed after {max_attempts} attempts: "
                    f"{(push.stderr or push.stdout).strip()[:400]}"
                )
            self._run_git(["fetch", "origin", self.branch])
            reb = self._run_git(["rebase", f"origin/{self.branch}"], check=False)
            if reb.returncode != 0:
                self._run_git(["rebase", "--abort"], check=False)
                # Re-sync and re-apply our single JSON update cleanly on top of latest origin/<branch>
                self._sync_clone()
                atomic_write_json(target, payload)
                validate_git_dispatch_tree(self.clone_dir)
                self._run_git(["add", rel_path])
                if self._run_git(["status", "--porcelain"]).stdout.strip():
                    self._run_git(["commit", "-m", commit_msg])
        return target

    def push_heartbeat(self, payload: Mapping[str, Any]) -> None:
        rel = f"{self.instance}/heartbeats/studio_worker.json"
        self._commit_and_push_json(
            rel,
            dict(payload),
            commit_msg=f"clp-dispatch(studio:{self.instance}): heartbeat [{utc_now_iso()}]",
        )

    def list_pending_run_ids(self) -> List[str]:
        self._sync_clone()
        outbox = self.clone_dir / self.instance / "outbox"
        inbox = self.clone_dir / self.instance / "inbox"
        if not outbox.exists():
            return []
        pending: List[str] = []
        for jf in sorted(outbox.glob("*/job.json")):
            run_id = jf.parent.name
            job_updated = None
            try:
                jdoc = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(jdoc, Mapping):
                    if (
                        str(jdoc.get("state") or "").upper() in TERMINAL_STATES
                        or bool(jdoc.get("terminal", False))
                        or bool(jdoc.get("consumed", False))
                    ):
                        continue
                    job_updated = str(jdoc.get("updated_at_utc") or "") or None
            except Exception:
                pass
            res_p = inbox / run_id / "result.json"
            if _is_result_terminal_or_consumed(res_p, job_updated_at=job_updated):
                continue
            pending.append(run_id)
        return pending

    def pull_job_bundle(
        self,
        run_id: str,
        local_job_dir: Path,
        *,
        worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    ) -> Tuple[Dict[str, Any], Path, Path]:
        self._sync_clone()
        local_job_dir.mkdir(parents=True, exist_ok=True)
        src_job = self.clone_dir / self.instance / "outbox" / run_id / "job.json"
        if not src_job.exists():
            raise FileNotFoundError(f"Dispatch job.json not found in git branch: {src_job}")

        dst_job = local_job_dir / "job.json"
        shutil.copy2(src_job, dst_job)
        job_doc = json.loads(dst_job.read_text(encoding="utf-8"))
        if not isinstance(job_doc, Mapping):
            raise ValueError(f"Corrupt job.json for {run_id}")

        if job_doc.get("staging_source_mode") and self.instance != "staging":
            raise ValueError(
                f"Refusing job {run_id}: staging_source_mode={job_doc.get('staging_source_mode')!r} "
                f"is forbidden on instance={self.instance!r}"
            )

        hf_rev = validate_hf_revision(str(job_doc.get("hf_revision") or ""))
        hf_dataset = str(job_doc.get("hf_dataset") or "YiChuLau/paxini-paper-bag-tactile-91hz").strip()
        archives = [str(a).strip().replace("\\", "/") for a in (job_doc.get("prospective_archives") or ()) if str(a).strip()]
        arch_shas = {
            str(k).strip().replace("\\", "/"): str(v).strip().lower()
            for k, v in (job_doc.get("archive_sha256s") or {}).items()
            if str(k).strip()
        }
        if not archives:
            raise HFArchiveResolutionError("hf_no_archives_listed", f"run_id={run_id}")

        # Build resolved HF path map from job.json control metadata (archive_hf_paths / hf_archives / hf_path)
        hf_path_map: Dict[str, str] = {
            str(k).strip().replace("\\", "/"): str(v).strip().replace("\\", "/").lstrip("/")
            for k, v in (job_doc.get("archive_hf_paths") or {}).items()
            if str(k).strip() and str(v).strip()
        }
        for item in job_doc.get("hf_archives") or ():
            if isinstance(item, Mapping):
                ip = str(item.get("inbox_path") or "").strip().replace("\\", "/")
                hp = str(item.get("hf_path") or "").strip().replace("\\", "/").lstrip("/")
                if ip and hp and ip not in hf_path_map:
                    hf_path_map[ip] = hp
        if len(archives) == 1 and archives[0] not in hf_path_map and job_doc.get("hf_path"):
            hf_path_map[archives[0]] = str(job_doc.get("hf_path") or "").strip().replace("\\", "/").lstrip("/")

        # Resolve any missing HF paths by listing the HF dataset tree at the frozen revision
        # and matching BOTH basename AND sha256 (never blind-downloading flat inbox paths).
        missing_hf = [a for a in archives if a not in hf_path_map]
        if missing_hf:
            resolved = resolve_hf_archive_paths(
                archives,
                arch_shas,
                hf_dataset=hf_dataset,
                hf_revision=hf_rev,
                hf_local_mirror=self.hf_local_mirror,
                hf_tree_lister=self.hf_tree_lister,
            )
            hf_path_map.update(resolved["archive_hf_paths"])

        local_shifts_dir = local_job_dir / "shifts"
        local_shifts_dir.mkdir(parents=True, exist_ok=True)

        for rel_clean in archives:
            if is_forbidden_archive_rel_path(rel_clean):
                raise HFArchiveResolutionError("hf_archive_forbidden_path", f"archive={rel_clean};run_id={run_id}")
            exp_sha = str(arch_shas.get(rel_clean) or "").strip().lower()
            if not exp_sha:
                raise HFArchiveResolutionError(
                    "hf_archive_missing_expected_sha256", f"archive={rel_clean};run_id={run_id}"
                )
            resolved_hf_path = str(hf_path_map.get(rel_clean) or "").strip().replace("\\", "/").lstrip("/")
            if not resolved_hf_path:
                raise HFArchiveResolutionError(
                    "hf_archive_not_found_at_revision", f"archive={rel_clean};revision={hf_rev[:12]}"
                )
            if is_forbidden_archive_rel_path(resolved_hf_path):
                raise HFArchiveResolutionError(
                    "hf_archive_forbidden_path", f"hf_path={resolved_hf_path};run_id={run_id}"
                )
            dst_arch = local_shifts_dir / rel_clean
            ensure_verified_archive(
                dst_path=dst_arch,
                expected_sha256=exp_sha,
                fetch_to_part=lambda part_p, _hfp=resolved_hf_path: _download_hf_archive_to_part(
                    hf_dataset=hf_dataset,
                    hf_revision=hf_rev,
                    rel_path=_hfp,
                    part_path=part_p,
                    hf_local_mirror=self.hf_local_mirror,
                    archive_downloader=self.archive_downloader,
                ),
            )

        # Build Studio-local working manifest strictly from verified archives + train/dev_val IDs
        eff_compat = worker_compatibility if worker_compatibility is not None else self.worker_compatibility
        local_manifest = build_local_working_manifest_from_archives(
            job_doc=job_doc,
            local_shifts_dir=local_shifts_dir,
            out_manifest_path=local_job_dir / "_local_work_manifest.json",
            worker_compatibility=eff_compat,
        )
        return dict(job_doc), local_manifest, local_shifts_dir

    def push_result(self, run_id: str, local_artifacts: Mapping[str, Path], result_doc: Mapping[str, Any]) -> Path:
        # Candidate weights stay strictly on Studio; NEVER copy local_artifacts (.npz/.pt) to public git!
        _ = local_artifacts
        sanitized = sanitize_public_dispatch_result(result_doc, instance=self.instance)
        rel = f"{self.instance}/inbox/{run_id}/result.json"
        return self._commit_and_push_json(
            rel,
            sanitized,
            commit_msg=f"clp-dispatch(studio:{self.instance}): {run_id} {sanitized.get('status', '')}",
            ignore_keys_for_noop=("updated_at_utc",),
        )


class SSHLightsailBridge:
    """Optional SSH/SCP bridge (retained for non-Lightsail hosts; NOT the production default)."""

    weights_stay_local: bool = False

    def __init__(
        self,
        *,
        remote_host: str,
        remote_state_dir: str = "/var/lib/paxini/clp",
        ssh_opts: Sequence[str] = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=15"),
    ) -> None:
        self.remote_host = str(remote_host).strip()
        self.remote_state_dir = str(remote_state_dir).rstrip("/")
        self.ssh_opts = tuple(ssh_opts)

    def _run_ssh(self, remote_cmd: str, *, timeout_s: int = 30) -> subprocess.CompletedProcess[str]:
        cmd = ["ssh", *self.ssh_opts, self.remote_host, remote_cmd]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)

    def _run_scp_to_remote(self, local_path: Path, remote_path: str, *, timeout_s: int = 120) -> None:
        cmd = ["scp", *self.ssh_opts, str(local_path), f"{self.remote_host}:{remote_path}"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"scp upload failed ({proc.returncode}): {proc.stderr.strip()[:300]}")

    def _run_scp_from_remote(self, remote_path: str, local_path: Path, *, timeout_s: int = 120) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["scp", *self.ssh_opts, f"{self.remote_host}:{remote_path}", str(local_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"scp download failed ({proc.returncode}): {proc.stderr.strip()[:300]}")

    def push_heartbeat(self, payload: Mapping[str, Any]) -> None:
        hb_dir = f"{self.remote_state_dir}/dispatch/heartbeats"
        hb_final = f"{hb_dir}/studio_worker.json"
        hb_tmp = f"{hb_dir}/.studio_worker.json.tmp.{os.getpid()}"
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        cmd = [
            "ssh",
            *self.ssh_opts,
            self.remote_host,
            f"mkdir -p {shlex.quote(hb_dir)} && cat > {shlex.quote(hb_tmp)} && mv -f {shlex.quote(hb_tmp)} {shlex.quote(hb_final)}",
        ]
        proc = subprocess.run(cmd, input=serialized, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"ssh heartbeat push failed ({proc.returncode}): {proc.stderr.strip()[:300]}")

    def list_pending_run_ids(self) -> List[str]:
        outbox = f"{self.remote_state_dir}/dispatch/outbox"
        inbox = f"{self.remote_state_dir}/dispatch/inbox"
        py_snippet = (
            "import hashlib, json, pathlib, sys\n"
            "ob = pathlib.Path(sys.argv[1])\n"
            "ib = pathlib.Path(sys.argv[2])\n"
            "marker = sys.argv[3]\n"
            "out = []\n"
            "if ob.exists():\n"
            "    for jf in sorted(ob.glob('*/job.json')):\n"
            "        rid = jf.parent.name\n"
            "        rf = ib / rid / 'result.json'\n"
            "        done = False\n"
            "        try:\n"
            "            jd = json.loads(jf.read_text(encoding='utf-8'))\n"
            "            if str(jd.get('state', '')).upper() in ('COMPLETED', 'REJECTED', 'SUPERSEDED') or jd.get('terminal') or jd.get('consumed'):\n"
            "                done = True\n"
            "        except Exception:\n"
            "            pass\n"
            "        if not done and rf.exists():\n"
            "            try:\n"
            "                rd = json.loads(rf.read_text(encoding='utf-8'))\n"
            "                if str(rd.get('status', '')).upper() in ('COMPLETED', 'REJECTED', 'SUPERSEDED') or rd.get('consumed'):\n"
            "                    done = True\n"
            "                cm = rf.with_name(marker)\n"
            "                if not done and cm.exists():\n"
            "                    rsha = hashlib.sha256(rf.read_bytes()).hexdigest().lower()\n"
            "                    if str(json.loads(cm.read_text(encoding='utf-8')).get('result_sha256', '')).lower() == rsha:\n"
            "                        done = True\n"
            "            except Exception:\n"
            "                done = False\n"
            "        if not done:\n"
            "            out.append(rid)\n"
            "print(json.dumps(out))\n"
        )
        remote_cmd = (
            f"python3 -c {shlex.quote(py_snippet)} "
            f"{shlex.quote(outbox)} {shlex.quote(inbox)} {shlex.quote(RESULT_CONSUMED_MARKER)}"
        )
        proc = self._run_ssh(remote_cmd, timeout_s=30)
        if proc.returncode != 0:
            raise RuntimeError(f"ssh list_pending_run_ids failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
        parsed = json.loads(proc.stdout.strip() or "[]")
        return [str(r) for r in parsed]

    def pull_job_bundle(
        self,
        run_id: str,
        local_job_dir: Path,
        *,
        worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    ) -> Tuple[Dict[str, Any], Path, Path]:
        local_job_dir.mkdir(parents=True, exist_ok=True)
        remote_job = f"{self.remote_state_dir}/dispatch/outbox/{run_id}/job.json"
        local_job = local_job_dir / "job.json"
        self._run_scp_from_remote(remote_job, local_job)
        job_doc = json.loads(local_job.read_text(encoding="utf-8"))

        remote_manifest = str(job_doc["manifest_path"])
        local_manifest = local_job_dir / Path(remote_manifest).name
        self._run_scp_from_remote(remote_manifest, local_manifest)

        local_shifts_dir = local_job_dir / "shifts"
        local_shifts_dir.mkdir(parents=True, exist_ok=True)
        remote_shifts_root = str(job_doc.get("shifts_dir") or "").rstrip("/")
        arch_shas = dict(job_doc.get("archive_sha256s") or {})
        for rel_arch in job_doc.get("prospective_archives") or ():
            rel_clean = str(rel_arch).lstrip("/")
            if not rel_clean or is_forbidden_archive_rel_path(rel_clean):
                continue
            dst_arch = local_shifts_dir / rel_clean
            remote_arch = f"{remote_shifts_root}/{rel_clean}" if not rel_clean.startswith("/") else rel_clean
            exp_sha = str(arch_shas.get(rel_clean) or "").strip().lower()
            ensure_verified_archive(
                dst_path=dst_arch,
                expected_sha256=exp_sha,
                fetch_to_part=lambda part_p, _r=remote_arch: self._run_scp_from_remote(_r, part_p),
            )

        return job_doc, local_manifest, local_shifts_dir

    def push_result(self, run_id: str, local_artifacts: Mapping[str, Path], result_doc: Mapping[str, Any]) -> str:
        remote_dir = f"{self.remote_state_dir}/dispatch/inbox/{run_id}"
        mk = self._run_ssh(f"mkdir -p {shlex.quote(remote_dir)}", timeout_s=30)
        if mk.returncode != 0:
            raise RuntimeError(f"ssh mkdir failed ({mk.returncode}): {mk.stderr.strip()[:300]}")

        for rel_name, src_path in local_artifacts.items():
            if src_path.exists() and src_path.is_file():
                tmp_remote = f"{remote_dir}/.{rel_name}.tmp.{os.getpid()}"
                final_remote = f"{remote_dir}/{rel_name}"
                self._run_scp_to_remote(src_path, tmp_remote)
                mv = self._run_ssh(f"mv -f {shlex.quote(tmp_remote)} {shlex.quote(final_remote)}", timeout_s=30)
                if mv.returncode != 0:
                    raise RuntimeError(f"ssh mv failed ({mv.returncode}): {mv.stderr.strip()[:300]}")

        # Publish result.json LAST via atomic temp + mv so Lightsail never ingests partial state
        tmp_res = f"{remote_dir}/.result.json.tmp.{os.getpid()}"
        final_res = f"{remote_dir}/result.json"
        serialized = json.dumps(result_doc, indent=2, sort_keys=True) + "\n"
        cmd = [
            "ssh",
            *self.ssh_opts,
            self.remote_host,
            f"cat > {shlex.quote(tmp_res)} && mv -f {shlex.quote(tmp_res)} {shlex.quote(final_res)}",
        ]
        proc = subprocess.run(cmd, input=serialized, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"ssh result.json upload failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
        return final_res


# ---------------------------------------------------------------------------
# Candidate Training & Local Dev-Val Evaluation Backend
# ---------------------------------------------------------------------------


def _verify_manifest_and_specimens_fail_closed(
    *,
    loaded: Mapping[str, Any],
    dataset_fingerprint: str,
    train_specimen_ids: Optional[Sequence[str]] = None,
    dev_val_specimen_ids: Optional[Sequence[str]] = None,
    expected_train_dev_val_fingerprint: Optional[str] = None,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Verify fingerprints fail-closed and filter strictly to the job's TRAIN and DEV_VAL specimens."""
    manifest_meta = loaded.get("manifest_meta") or {}
    man_fp = str(manifest_meta.get("dataset_fingerprint") or "").strip().lower()
    exp_fp = str(dataset_fingerprint or "").strip().lower()
    if man_fp and exp_fp and man_fp != exp_fp:
        raise RuntimeError(f"dataset_fingerprint_mismatch:manifest={man_fp[:16]}!=job={exp_fp[:16]}")

    train_allow = {str(s).strip().lower() for s in (train_specimen_ids or ()) if str(s).strip()}
    dev_val_allow = {str(s).strip().lower() for s in (dev_val_specimen_ids or ()) if str(s).strip()}
    if train_allow and dev_val_allow and (train_allow & dev_val_allow):
        raise RuntimeError(f"train_dev_val_overlap:{sorted(train_allow & dev_val_allow)[:5]}")

    episodes = loaded.get("episodes") or []
    computed_tdv_fp = compute_train_dev_val_fingerprint(
        episodes,
        train_specimen_ids=train_allow or None,
        dev_val_specimen_ids=dev_val_allow or None,
    )
    exp_tdv = str(expected_train_dev_val_fingerprint or "").strip().lower()
    if exp_tdv and computed_tdv_fp != exp_tdv:
        raise RuntimeError(f"train_dev_val_fingerprint_mismatch:actual={computed_tdv_fp[:16]}!=expected={exp_tdv[:16]}")

    train_bread, _train_neg, train_audit = select_eligible_train_episodes(
        episodes,
        forbidden_sha256s=loaded.get("forbidden_holdout_sha256s"),
        worker_compatibility=worker_compatibility,
        allow_staging_synthetic_fixture=bool(manifest_meta.get("is_staging", False)),
    )
    if int(train_audit.get("excluded_unconfirmed_worker_compatibility", 0)) > 0:
        raise RuntimeError(
            f"{PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED}:"
            f"blocked_train_episodes={train_audit['excluded_unconfirmed_worker_compatibility']}"
        )
    dev_bread, _dev_neg, dev_audit = select_eligible_dev_val_episodes(
        episodes,
        forbidden_sha256s=loaded.get("forbidden_holdout_sha256s"),
    )

    if train_allow:
        train_bread = [
            rec
            for rec in train_bread
            if str(rec.get("physical_specimen_id") or rec.get("specimen_id") or "").strip().lower() in train_allow
        ]
    if dev_val_allow:
        dev_bread = [
            rec
            for rec in dev_bread
            if str(rec.get("physical_specimen_id") or rec.get("specimen_id") or "").strip().lower() in dev_val_allow
        ]

    # Final safety assertion: zero specimen overlap between filtered train and dev_val
    tr_seen = {str(r.get("physical_specimen_id") or r.get("specimen_id") or "").strip().lower() for r in train_bread}
    dv_seen = {str(r.get("physical_specimen_id") or r.get("specimen_id") or "").strip().lower() for r in dev_bread}
    if tr_seen & dv_seen:
        raise RuntimeError(f"filtered_train_dev_val_specimen_overlap:{sorted(tr_seen & dv_seen)[:5]}")

    return train_bread, dev_bread, {
        "train_audit": train_audit,
        "dev_val_audit": dev_audit,
        "train_specimens_used": sorted(tr_seen),
        "dev_val_specimens_used": sorted(dv_seen),
        "train_dev_val_fingerprint": computed_tdv_fp,
    }


def train_tacnet_v2_on_device(
    *,
    manifest_path: Path,
    shifts_dir: Path,
    out_npz: Path,
    checkpoint_path: Path,
    run_id: str,
    dataset_fingerprint: str,
    compute_target: str,
    init_model_npz: Path = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
    epochs: int = 30,
    lr: float = 4.0e-4,
    batch_size: int = 32,
    seed: int = 42,
    max_threads: int = 4,
    train_specimen_ids: Optional[Sequence[str]] = None,
    dev_val_specimen_ids: Optional[Sequence[str]] = None,
    train_dev_val_fingerprint: Optional[str] = None,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    """Train TacNetV2 candidate on MPS or CPU strictly on the job's ``train_specimen_ids``
    and evaluate strictly on ``dev_val_specimen_ids``, verifying fingerprints fail-closed.

    Supports atomic checkpoint/resume (preserving ``run_id`` and ``checkpoint_path``) and
    exports a NumPy-loadable ``candidate.npz`` + ``candidate_meta.json``.
    """
    configure_bounded_threads(max_threads)
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"PyTorch (torch) is not installed in {sys.executable}. "
            "Install PyTorch or point com.paxini.clp-studio-worker.plist to a venv with torch+MPS."
        ) from exc

    from paxini_grip.tacnet_v2 import (
        DEFAULT_BAKERY_JOINT_CLASSES,
        EXTRA_PHYS_DIM,
        SPATIAL_CHANNELS,
        SPATIAL_TAXELS,
        TacNetV2,
        V2_PHYS_DIM,
        build_torch_tacnet_v2,
    )
    from scripts.clp_colab_train import (
        _export_tacnet_v2_artifact,
        fit_mahalanobis_ood,
        load_folded_tacnet_into_torch,
    )

    def _compose_phys_40(ep_obj: Any) -> np.ndarray:
        xp = np.nan_to_num(np.asarray(ep_obj.x_phys, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if xp.size == V2_PHYS_DIM:
            return xp
        xex_raw = getattr(ep_obj, "x_extra_phys", None)
        if xex_raw is None:
            xex = np.zeros((EXTRA_PHYS_DIM,), dtype=np.float32)
        else:
            xex = np.nan_to_num(np.asarray(xex_raw, dtype=np.float32).reshape(EXTRA_PHYS_DIM), nan=0.0, posinf=0.0, neginf=0.0)
        return np.concatenate([xp, xex], axis=0).astype(np.float32)

    def _compose_spatial(ep_obj: Any) -> np.ndarray:
        sp_raw = getattr(ep_obj, "x_spatial", None)
        if sp_raw is None:
            return np.zeros((SPATIAL_CHANNELS, SPATIAL_TAXELS), dtype=np.float32)
        return np.nan_to_num(np.asarray(sp_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    loaded = load_prospective_manifest(manifest_path, shifts_dirs=[shifts_dir])
    train_bread, dev_bread, audit_bundle = _verify_manifest_and_specimens_fail_closed(
        loaded=loaded,
        dataset_fingerprint=dataset_fingerprint,
        train_specimen_ids=train_specimen_ids,
        dev_val_specimen_ids=dev_val_specimen_ids,
        expected_train_dev_val_fingerprint=train_dev_val_fingerprint,
        worker_compatibility=worker_compatibility,
    )
    if len(train_bread) < 6:
        raise ValueError(f"Insufficient eligible TRAIN bread episodes ({len(train_bread)}) in {manifest_path}")

    cls_to_idx = {c: i for i, c in enumerate(CANONICAL_6_CLASSES)}
    Xp_list, Xs_list, Xsp_list, y_list = [], [], [], []
    for rec in train_bread:
        lbl = str(rec.get("label") or rec.get("canonical_label") or "").strip()
        if lbl not in cls_to_idx:
            continue
        ep = rec["tensors"]
        Xp_list.append(_compose_phys_40(ep))
        Xs_list.append(np.asarray(ep.x_seq, dtype=np.float32))
        Xsp_list.append(_compose_spatial(ep))
        y_list.append(cls_to_idx[lbl])

    Xp = np.stack(Xp_list, axis=0)
    Xs = np.stack(Xs_list, axis=0)
    Xsp = np.stack(Xsp_list, axis=0)
    y_train = np.array(y_list, dtype=np.int64)

    use_mps = compute_target == ComputeTarget.MAC_STUDIO_MPS.value and bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    device = torch.device("mps" if use_mps else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    if init_model_npz.exists():
        base_np = TacNetV2.load(init_model_npz)
        model, stats = load_folded_tacnet_into_torch(base_np)
        init_sha = _sha256_file(init_model_npz)
    else:
        pm = Xp.mean(axis=0).astype(np.float32)
        ps = np.maximum(Xp.std(axis=0), 1e-6).astype(np.float32)
        sm = Xs.mean(axis=(0, 2)).astype(np.float32)
        ss = np.maximum(Xs.std(axis=(0, 2)), 1e-6).astype(np.float32)
        spm = Xsp.mean(axis=(0, 2)).astype(np.float32)
        sps = np.maximum(Xsp.std(axis=(0, 2)), 1e-6).astype(np.float32)
        stats = (pm, ps, sm, ss, spm, sps)
        model = build_torch_tacnet_v2(len(DEFAULT_BAKERY_JOINT_CLASSES))
        init_sha = ""

    model = model.to(device)
    pm, ps, sm, ss, spm, sps = stats

    xp_t = torch.from_numpy(np.clip((Xp - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
    xs_t = torch.from_numpy(
        np.clip((Xs - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)
    ).to(device)
    xsp_t = torch.from_numpy(
        np.clip((Xsp - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)
    ).to(device)
    y_t = torch.from_numpy(y_train).to(device)

    cnts = np.bincount(y_train, minlength=len(CANONICAL_6_CLASSES)).astype(np.float32)
    cw = torch.from_numpy(cnts.sum() / np.maximum(cnts * len(CANONICAL_6_CLASSES), 1.0)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    start_epoch = 0
    resumed = False
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if (
                isinstance(ckpt, Mapping)
                and ckpt.get("run_id") == run_id
                and ckpt.get("dataset_fingerprint") == dataset_fingerprint
            ):
                model.load_state_dict(ckpt["model_state_dict"])
                opt.load_state_dict(ckpt["optimizer_state_dict"])
                sched.load_state_dict(ckpt["scheduler_state_dict"])
                start_epoch = int(ckpt.get("next_epoch", 0))
                resumed = True
        except Exception:
            start_epoch = 0

    t0 = time.monotonic()
    n_tot = len(y_train)
    last_loss = 0.0
    for ep in range(start_epoch, epochs):
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.eval()
        perm = torch.randperm(n_tot, device=device)
        loss_sum, steps = 0.0, 0
        for i in range(0, n_tot, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            lg, _ = model(xp_t[idx], xs_t[idx], xsp_t[idx])
            loss = F.cross_entropy(lg, y_t[idx], weight=cw, label_smoothing=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        last_loss = loss_sum / max(steps, 1)

        if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
            tmp_ckpt = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp.{os.getpid()}")
            torch.save(
                {
                    "run_id": run_id,
                    "dataset_fingerprint": dataset_fingerprint,
                    "next_epoch": ep + 1,
                    "epochs_total": epochs,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, checkpoint_path)

    model.eval()
    with torch.no_grad():
        _lg, z_tr = model(xp_t, xs_t, xsp_t)
        z_np = z_tr.detach().cpu().numpy()

    # Evaluate strictly on job's dev_val_specimen_ids when available
    dev_val_ep_acc: Optional[float] = None
    if dev_bread:
        dv_xp, dv_xs, dv_xsp, dv_y = [], [], [], []
        for rec in dev_bread:
            lbl = str(rec.get("label") or rec.get("canonical_label") or "").strip()
            if lbl not in cls_to_idx:
                continue
            ep_t = rec["tensors"]
            dv_xp.append(_compose_phys_40(ep_t))
            dv_xs.append(np.asarray(ep_t.x_seq, dtype=np.float32))
            dv_xsp.append(_compose_spatial(ep_t))
            dv_y.append(cls_to_idx[lbl])
        if dv_y:
            dv_xp_t = torch.from_numpy(np.clip((np.stack(dv_xp) - pm) / np.maximum(ps, 1e-6), -8.0, 8.0).astype(np.float32)).to(device)
            dv_xs_t = torch.from_numpy(
                np.clip((np.stack(dv_xs) - sm[None, :, None]) / np.maximum(ss[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)
            ).to(device)
            dv_xsp_t = torch.from_numpy(
                np.clip((np.stack(dv_xsp) - spm[None, :, None]) / np.maximum(sps[None, :, None], 1e-6), -8.0, 8.0).astype(np.float32)
            ).to(device)
            with torch.no_grad():
                dv_logits, _ = model(dv_xp_t, dv_xs_t, dv_xsp_t)
                preds = dv_logits.argmax(dim=1).detach().cpu().numpy()
            dev_val_ep_acc = round(float(np.mean(preds == np.array(dv_y, dtype=np.int64))), 5)

    centroids, inv_cov, ood_thr = fit_mahalanobis_ood(z_np, y_train, len(CANONICAL_6_CLASSES), percentile=98.0)
    _np_model, art_info = _export_tacnet_v2_artifact(
        model.cpu(),
        stats,
        temperature=1.15,
        centroids=centroids,
        inv_cov=inv_cov,
        ood_thr=ood_thr,
        out_npz=out_npz,
        candidate_id=f"candidate_{run_id}",
        dataset_fingerprint=dataset_fingerprint,
        n_train_specimens=int(len(audit_bundle["train_specimens_used"]) or len(y_train)),
        extra_meta={
            "run_id": run_id,
            "compute_target": compute_target,
            "init_model_sha256": init_sha,
            "epochs": epochs,
            "resumed_from_checkpoint": resumed,
            "train_audit": audit_bundle["train_audit"],
            "dev_val_audit": audit_bundle["dev_val_audit"],
            "train_dev_val_fingerprint": audit_bundle["train_dev_val_fingerprint"],
            "dev_val_episode_acc": dev_val_ep_acc,
            "champion_promoted": False,
        },
    )
    return {
        "candidate_path": str(out_npz),
        "candidate_meta_path": str(out_npz.with_name(f"{out_npz.stem}_meta.json")),
        "candidate_sha256": _sha256_file(out_npz),
        "checkpoint_path": str(checkpoint_path),
        "compute_target": compute_target,
        "resumed_from_checkpoint": resumed,
        "epochs": epochs,
        "n_train_episodes": int(len(y_train)),
        "n_dev_val_episodes": int(len(dev_bread)),
        "dev_val_episode_acc": dev_val_ep_acc,
        "final_train_loss": round(float(last_loss), 5),
        "duration_s": round(time.monotonic() - t0, 3),
        "artifact": art_info,
        "champion_promoted": False,
    }


def _invoke_colab_driver(
    colab_driver_cmd: str,
    *,
    job_doc: Mapping[str, Any],
    manifest_path: Path,
    shifts_dir: Path,
    out_npz: Path,
    checkpoint_path: Path,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Invoke a configured non-interactive Colab L4 driver command and verify exported candidate."""
    fmt_vals = {
        "run_id": str(job_doc["run_id"]),
        "hf_revision": str(job_doc["hf_revision"]),
        "dataset_fingerprint": str(job_doc["dataset_fingerprint"]),
        "manifest_path": str(manifest_path),
        "shifts_dir": str(shifts_dir),
        "out_npz": str(out_npz),
        "checkpoint_path": str(checkpoint_path),
    }
    rendered = colab_driver_cmd.format(**fmt_vals)
    argv = shlex.split(rendered, posix=(os.name != "nt"))
    env = dict(os.environ)
    env["PAXINI_ALLOW_AUTO_PROMOTE"] = "0"
    env["PAXINI_CLP_CANDIDATE_ONLY"] = "1"
    proc = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"colab_driver_exit_{proc.returncode}:{(proc.stderr or proc.stdout).strip()[-300:]}")
    if not out_npz.exists():
        raise FileNotFoundError(f"Colab driver exited 0 but did not produce {out_npz}")
    return {
        "candidate_path": str(out_npz),
        "candidate_meta_path": str(out_npz.with_name(f"{out_npz.stem}_meta.json")),
        "candidate_sha256": _sha256_file(out_npz),
        "checkpoint_path": str(checkpoint_path),
        "compute_target": ComputeTarget.COLAB_GPU.value,
        "champion_promoted": False,
    }


def _call_local_trainer(
    train_fn: Callable[..., Dict[str, Any]],
    *,
    manifest_path: Path,
    shifts_dir: Path,
    out_npz: Path,
    checkpoint_path: Path,
    run_id: str,
    dataset_fingerprint: str,
    compute_target: str,
    epochs: int,
    max_threads: int,
    train_specimen_ids: Sequence[str],
    dev_val_specimen_ids: Sequence[str],
    train_dev_val_fingerprint: str,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "manifest_path": manifest_path,
        "shifts_dir": shifts_dir,
        "out_npz": out_npz,
        "checkpoint_path": checkpoint_path,
        "run_id": run_id,
        "dataset_fingerprint": dataset_fingerprint,
        "compute_target": compute_target,
        "epochs": epochs,
        "max_threads": max_threads,
    }
    try:
        sig = inspect.signature(train_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_varkw or "train_specimen_ids" in sig.parameters:
            kwargs["train_specimen_ids"] = list(train_specimen_ids)
        if has_varkw or "dev_val_specimen_ids" in sig.parameters:
            kwargs["dev_val_specimen_ids"] = list(dev_val_specimen_ids)
        if has_varkw or "train_dev_val_fingerprint" in sig.parameters:
            kwargs["train_dev_val_fingerprint"] = train_dev_val_fingerprint
        if has_varkw or "worker_compatibility" in sig.parameters:
            kwargs["worker_compatibility"] = worker_compatibility
    except Exception:
        pass
    return train_fn(**kwargs)


def _write_filtered_eval_manifest(
    *,
    source_manifest_path: Path,
    train_specimen_ids: Sequence[str],
    dev_val_specimen_ids: Sequence[str],
    out_path: Path,
) -> Path:
    """Create a strict job-scoped eval manifest containing ONLY the job's TRAIN + DEV_VAL specimens."""
    raw = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return source_manifest_path
    tr_set = {str(s).strip().lower() for s in train_specimen_ids if str(s).strip()}
    dv_set = {str(s).strip().lower() for s in dev_val_specimen_ids if str(s).strip()}
    eps = list(raw.get("admitted_episodes") or raw.get("episodes") or [])
    filtered: List[Dict[str, Any]] = []
    for ep in eps:
        if not isinstance(ep, Mapping):
            continue
        part = str(ep.get("partition") or ep.get("split_role") or "").strip().upper()
        sid = str(ep.get("physical_specimen_id") or ep.get("specimen_id") or "").strip().lower()
        if part == "TRAIN" and (not tr_set or sid in tr_set):
            filtered.append(dict(ep))
        elif part == "DEVELOPMENT_VALIDATION" and (not dv_set or sid in dv_set):
            filtered.append(dict(ep))
    doc = {
        k: v
        for k, v in raw.items()
        if k not in ("admitted_episodes", "episodes", "records", "items")
    }
    doc["admitted_episodes"] = filtered
    atomic_write_json(out_path, doc)
    return out_path


LOCAL_FAILURE_LEDGER_FILENAME = "local_job_failures.json"
DEFAULT_MAX_LOCAL_RETRIES = 2

_NON_RETRYABLE_HF_ERROR_CODES: frozenset[str] = frozenset(
    {
        "hf_archive_not_found_at_revision",
        "hf_archive_sha256_mismatch",
        "hf_archive_forbidden_path",
        "hf_archive_missing_expected_sha256",
        "hf_archive_missing_hf_sha256",
        "hf_no_archives_listed",
    }
)


def _load_local_failure_ledger(work_root: Path) -> Dict[str, Dict[str, Any]]:
    ledger_p = work_root / LOCAL_FAILURE_LEDGER_FILENAME
    if not ledger_p.exists() or not ledger_p.is_file():
        return {}
    try:
        doc = json.loads(ledger_p.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping):
            return {str(k): dict(v) for k, v in doc.items() if isinstance(v, Mapping)}
    except Exception:
        pass
    return {}


def _save_local_failure_ledger(work_root: Path, ledger: Mapping[str, Mapping[str, Any]]) -> None:
    atomic_write_json(work_root / LOCAL_FAILURE_LEDGER_FILENAME, dict(ledger))


def _record_local_job_failure(
    *,
    work_root: Path,
    ledger: Dict[str, Dict[str, Any]],
    bridge: Any,
    run_id: str,
    error_msg: str,
    compute_target: str,
    checkpoint_id: str,
    checkpoint_path: Optional[str],
    max_local_retries: int,
    force_terminal: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """Record a local job failure with bounded retries and idempotent result publishing.

    NEVER pushes a duplicate failure commit when the same ``(status, error)`` was already
    published for ``run_id``. Transitions to terminal ``REJECTED`` once ``failure_count``
    reaches ``max_local_retries`` or ``force_terminal`` is True.
    Returns ``(res_doc, pushed_new_result)``.
    """
    prev = dict(ledger.get(run_id) or {})
    fail_count = int(prev.get("failure_count", 0)) + 1
    eff_limit = max(1, int(max_local_retries))
    is_terminal = bool(force_terminal) or (fail_count >= eff_limit)
    status = JobState.REJECTED.value if is_terminal else JobState.FAILED_RETRYABLE.value

    res_doc: Dict[str, Any] = {
        "schema": DISPATCH_RESULT_SCHEMA,
        "run_id": run_id,
        "status": status,
        "compute_target": compute_target,
        "checkpoint_id": checkpoint_id,
        "error": error_msg,
        "local_failure_count": fail_count,
        "terminal_local": is_terminal,
        "updated_at_utc": utc_now_iso(),
        "champion_promoted": False,
    }
    if checkpoint_path:
        res_doc["checkpoint_path"] = checkpoint_path

    same_as_published = (
        str(prev.get("last_published_status") or "") == status
        and str(prev.get("last_published_error") or "") == error_msg
    )
    pushed_new = False
    if not same_as_published:
        try:
            bridge.push_result(run_id, {}, res_doc)
            pushed_new = True
        except Exception:
            pushed_new = False

    ledger[run_id] = {
        "failure_count": fail_count,
        "max_local_retries": eff_limit,
        "terminal_local": is_terminal,
        "last_error": error_msg,
        "last_failed_at_utc": utc_now_iso(),
        "last_published_status": status if (pushed_new or same_as_published) else prev.get("last_published_status"),
        "last_published_error": error_msg if (pushed_new or same_as_published) else prev.get("last_published_error"),
    }
    _save_local_failure_ledger(work_root, ledger)
    return res_doc, pushed_new


def resolve_studio_instance_work_dirs(
    work_dir: Path,
    instances: Sequence[str],
    *,
    git_clone_dir: Optional[Path] = None,
) -> Dict[str, Tuple[Path, Path]]:
    """Return strictly isolated ``(instance_work_dir, instance_clone_dir)`` per instance.

    Keeps production and staging working directories and git clones completely separate.
    """
    ordered: List[str] = []
    for raw in instances:
        for part in str(raw).split(","):
            inst = part.strip().lower()
            if not inst:
                continue
            if inst not in ("production", "staging"):
                raise ValueError(f"Unsupported studio instance {inst!r}; expected 'production' or 'staging'")
            if inst not in ordered:
                ordered.append(inst)
    if not ordered:
        ordered = ["production"]

    base_work = Path(work_dir).resolve()
    base_clone = Path(git_clone_dir).resolve() if git_clone_dir is not None else None

    out: Dict[str, Tuple[Path, Path]] = {}
    multi = len(ordered) > 1
    for inst in ordered:
        if multi:
            inst_work = base_work / inst
            inst_clone = (base_clone / inst) if base_clone is not None else (inst_work / "dispatch_repo")
        elif inst == "staging":
            inst_work = base_work if base_work.name == "staging" else (base_work / "staging")
            inst_clone = (
                (base_clone if base_clone.name == "staging" else (base_clone / "staging"))
                if base_clone is not None
                else (inst_work / "dispatch_repo")
            )
        else:
            inst_work = base_work
            inst_clone = base_clone if base_clone is not None else (inst_work / "dispatch_repo")
        out[inst] = (inst_work, inst_clone)
    return out


def run_studio_worker_poll(
    *,
    bridge: Any,
    work_dir: Path,
    max_threads: int = 4,
    max_local_retries: int = DEFAULT_MAX_LOCAL_RETRIES,
    colab_probe_cmd: Optional[str] = None,
    colab_driver_cmd: Optional[str] = None,
    compute_probe: Optional[ComputeProbeResult] = None,
    colab_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    local_trainer: Optional[Callable[..., Dict[str, Any]]] = None,
    eval_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    run_local_eval: Optional[bool] = None,
    gen5_path: Path = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
    compare_round2_refs: bool = True,
    n_bootstrap: int = 300,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
    epochs: int = 30,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute one single-flight Mac Studio poll tick: heartbeat -> pull -> route -> train -> eval -> push.

    Prevents head-of-line starvation:
    - Skips terminal/consumed jobs and jobs that already exceeded ``max_local_retries`` locally.
    - Runs untried jobs before previously-failed jobs.
    - If a job fails pull/verify/HF-resolution/training/eval, records the failure in the local
      bounded retry ledger without pushing duplicate failure commits every poll, and continues
      to the next pending job so later jobs are never blocked.
    """
    work_root = Path(work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    lock_path = work_root / "studio_worker.lock"
    eff_max_retries = max(1, int(max_local_retries))

    try:
        with file_lock(lock_path, blocking=False):
            configure_bounded_threads(max_threads)
            torch_info = detect_torch_runtime()
            if compute_probe is not None:
                probe = compute_probe
            else:
                probe = probe_compute_environment(
                    colab_probe=lambda: probe_colab_noninteractive(
                        colab_probe_cmd=colab_probe_cmd,
                        colab_driver_cmd=colab_driver_cmd,
                    )
                )

            if not probe.torch_available:
                print(
                    f"[clp-studio-worker] WARNING: PyTorch (torch) is missing in {sys.executable}; "
                    "MPS/local PyTorch training unavailable. Point com.paxini.clp-studio-worker.plist "
                    "at a venv with torch+MPS.",
                    file=sys.stderr,
                )

            # Production MUST NOT pass allow_local_fallback=False; escalate only when BOTH Colab & Studio unavailable
            routing = select_compute_target(probe, allow_local_fallback=True)
            hb_payload = build_studio_heartbeat_payload(probe, max_threads=max_threads, torch_info=torch_info)
            bridge.push_heartbeat(hb_payload)

            raw_pending_runs = list(bridge.list_pending_run_ids())
            failure_ledger = _load_local_failure_ledger(work_root)

            # Filter out jobs that already exhausted local retries or failed deterministically
            skipped_local_terminal: List[str] = []
            eligible_runs: List[str] = []
            for rid in raw_pending_runs:
                entry = failure_ledger.get(rid)
                if entry and (
                    bool(entry.get("terminal_local", False))
                    or int(entry.get("failure_count", 0)) >= eff_max_retries
                ):
                    skipped_local_terminal.append(rid)
                    continue
                eligible_runs.append(rid)

            # Prioritize untried jobs ahead of previously-failed jobs to prevent head-of-line blocking
            pending_runs = sorted(
                eligible_runs,
                key=lambda rid: (int((failure_ledger.get(rid) or {}).get("failure_count", 0)), rid),
            )

            if not pending_runs or dry_run:
                return {
                    "status": "idle" if not pending_runs else "dry_run",
                    "locked_out": False,
                    "routing": routing.to_runtime_status(),
                    "pending_run_ids": pending_runs,
                    "skipped_local_terminal": skipped_local_terminal,
                    "processed_run_id": None,
                    "skipped_errors": [],
                }

            weights_stay_local = bool(getattr(bridge, "weights_stay_local", False))
            should_eval_locally = weights_stay_local if run_local_eval is None else bool(run_local_eval)
            eval_fn = eval_runner or _run_default_clp_eval

            skipped_errors: List[Dict[str, Any]] = []
            last_failure_return: Optional[Dict[str, Any]] = None

            # Iterate pending jobs: any pull, verify, HF-resolution, training, or eval failure
            # is recorded with bounded retries and skipped so later jobs are NEVER starved.
            for idx, run_id in enumerate(pending_runs):
                has_later_jobs = idx < (len(pending_runs) - 1)
                job_dir = work_root / "jobs" / run_id
                prior_failures = int((failure_ledger.get(run_id) or {}).get("failure_count", 0))

                try:
                    eff_pull_compat = (
                        worker_compatibility
                        if worker_compatibility is not None
                        else getattr(bridge, "worker_compatibility", None)
                    )
                    pull_sig = inspect.signature(bridge.pull_job_bundle)
                    if "worker_compatibility" in pull_sig.parameters:
                        job_doc, local_manifest, local_shifts = bridge.pull_job_bundle(
                            run_id, job_dir, worker_compatibility=eff_pull_compat
                        )
                    else:
                        job_doc, local_manifest, local_shifts = bridge.pull_job_bundle(run_id, job_dir)
                except Exception as pull_exc:
                    err_msg = f"pull_failed:{type(pull_exc).__name__}:{pull_exc}"
                    is_non_retryable = isinstance(pull_exc, HFArchiveResolutionError) and (
                        pull_exc.reason_code in _NON_RETRYABLE_HF_ERROR_CODES
                    )
                    res_doc, _ = _record_local_job_failure(
                        work_root=work_root,
                        ledger=failure_ledger,
                        bridge=bridge,
                        run_id=run_id,
                        error_msg=err_msg,
                        compute_target=ComputeTarget.NONE.value,
                        checkpoint_id=f"{run_id}/checkpoint.pt",
                        checkpoint_path=None,
                        max_local_retries=eff_max_retries,
                        force_terminal=is_non_retryable,
                    )
                    skipped_errors.append({"run_id": run_id, "error": err_msg, "status": res_doc["status"]})
                    last_failure_return = {
                        "status": "rejected" if res_doc["status"] == JobState.REJECTED.value else "pull_errors",
                        "locked_out": False,
                        "routing": routing.to_runtime_status(),
                        "pending_run_ids": pending_runs,
                        "skipped_local_terminal": skipped_local_terminal,
                        "processed_run_id": run_id if is_non_retryable else None,
                        "result": res_doc,
                        "skipped_errors": skipped_errors,
                    }
                    continue

                job_max_retries = min(eff_max_retries, max(1, int(job_doc.get("max_retries", eff_max_retries))))
                ckpt_path = job_dir / "checkpoint.pt"
                ckpt_id = str(job_doc.get("checkpoint_id") or f"{run_id}/checkpoint.pt")

                # Fail-closed verification of frozen manifest SHA-256 (when manifest file is transported)
                actual_msha = _sha256_file(local_manifest).lower()
                expected_msha = str(job_doc.get("manifest_sha256") or "").strip().lower()
                if (not weights_stay_local) and expected_msha and actual_msha != expected_msha:
                    err_msg = f"manifest_sha256_mismatch:actual={actual_msha[:16]}!=expected={expected_msha[:16]}"
                    res_doc, _ = _record_local_job_failure(
                        work_root=work_root,
                        ledger=failure_ledger,
                        bridge=bridge,
                        run_id=run_id,
                        error_msg=err_msg,
                        compute_target=ComputeTarget.NONE.value,
                        checkpoint_id=ckpt_id,
                        checkpoint_path=job_doc.get("checkpoint_path"),
                        max_local_retries=job_max_retries,
                    )
                    skipped_errors.append({"run_id": run_id, "error": err_msg, "status": res_doc["status"]})
                    last_failure_return = {
                        "status": "manifest_mismatch",
                        "locked_out": False,
                        "routing": routing.to_runtime_status(),
                        "processed_run_id": run_id,
                        "result": res_doc,
                        "skipped_errors": skipped_errors,
                    }
                    if not has_later_jobs:
                        return last_failure_return
                    continue

                # Fail-closed verification of dataset_fingerprint and train_dev_val_fingerprint
                try:
                    man_raw = json.loads(local_manifest.read_text(encoding="utf-8"))
                    if isinstance(man_raw, Mapping):
                        man_fp = str(man_raw.get("dataset_fingerprint") or "").strip().lower()
                        job_fp = str(job_doc.get("dataset_fingerprint") or "").strip().lower()
                        if man_fp and job_fp and man_fp != job_fp:
                            raise RuntimeError(
                                f"dataset_fingerprint_mismatch:manifest={man_fp[:16]}!=job={job_fp[:16]}"
                            )
                        exp_tdv = str(job_doc.get("train_dev_val_fingerprint") or "").strip().lower()
                        if exp_tdv:
                            got_tdv = compute_train_dev_val_fingerprint(
                                man_raw.get("admitted_episodes") or man_raw.get("episodes") or [],
                                train_specimen_ids=job_doc.get("train_specimen_ids") or None,
                                dev_val_specimen_ids=job_doc.get("dev_val_specimen_ids") or None,
                            )
                            if got_tdv != exp_tdv:
                                raise RuntimeError(
                                    f"train_dev_val_fingerprint_mismatch:actual={got_tdv[:16]}!=expected={exp_tdv[:16]}"
                                )
                except Exception as fp_exc:
                    err_msg = f"fingerprint_verify_failed:{fp_exc}"
                    res_doc, _ = _record_local_job_failure(
                        work_root=work_root,
                        ledger=failure_ledger,
                        bridge=bridge,
                        run_id=run_id,
                        error_msg=err_msg,
                        compute_target=ComputeTarget.NONE.value,
                        checkpoint_id=ckpt_id,
                        checkpoint_path=str(ckpt_path),
                        max_local_retries=job_max_retries,
                    )
                    skipped_errors.append({"run_id": run_id, "error": err_msg, "status": res_doc["status"]})
                    last_failure_return = {
                        "status": "pull_errors",
                        "locked_out": False,
                        "routing": routing.to_runtime_status(),
                        "pending_run_ids": pending_runs,
                        "skipped_local_terminal": skipped_local_terminal,
                        "processed_run_id": run_id,
                        "result": res_doc,
                        "skipped_errors": skipped_errors,
                    }
                    continue

                reported_msha = expected_msha or actual_msha
                out_npz = job_dir / "candidate.npz"
                out_meta = job_dir / "candidate_meta.json"
                metrics_path = job_dir / "metrics.json"
                train_sids = list(job_doc.get("train_specimen_ids") or ())
                dev_val_sids = list(job_doc.get("dev_val_specimen_ids") or ())
                tdv_fp = str(job_doc.get("train_dev_val_fingerprint") or "")

                # Escalate to WAITING_FOR_GPU ONLY when BOTH Colab and Studio (MPS/CPU) are unavailable
                if routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                    res_doc = {
                        "schema": DISPATCH_RESULT_SCHEMA,
                        "run_id": run_id,
                        "status": JobState.WAITING_FOR_GPU.value,
                        "compute_target": ComputeTarget.NONE.value,
                        "checkpoint_id": ckpt_id,
                        "checkpoint_path": str(ckpt_path),
                        "escalation_required": bool(routing.escalation_required),
                        "reason": (
                            f"{routing.reason};{torch_info.get('torch_detail')}"
                            if not probe.torch_available
                            else routing.reason
                        ),
                        "updated_at_utc": utc_now_iso(),
                        "champion_promoted": False,
                    }
                    bridge.push_result(run_id, {}, res_doc)
                    return {
                        "status": "waiting_for_gpu",
                        "locked_out": False,
                        "routing": routing.to_runtime_status(),
                        "processed_run_id": run_id,
                        "result": res_doc,
                        "skipped_errors": skipped_errors,
                    }

                # Publish RUNNING status on first attempt only (avoid spamming RUNNING commits on retries)
                if prior_failures == 0:
                    bridge.push_heartbeat(
                        build_studio_heartbeat_payload(
                            probe, active_run_id=run_id, max_threads=max_threads, torch_info=torch_info
                        )
                    )
                    bridge.push_result(
                        run_id,
                        {},
                        {
                            "schema": DISPATCH_RESULT_SCHEMA,
                            "run_id": run_id,
                            "status": JobState.RUNNING.value,
                            "compute_target": routing.compute_target,
                            "checkpoint_id": ckpt_id,
                            "checkpoint_path": str(ckpt_path),
                            "updated_at_utc": utc_now_iso(),
                            "champion_promoted": False,
                        },
                    )

                actual_target = routing.compute_target
                train_metrics: Dict[str, Any] = {}
                try:
                    if actual_target == ComputeTarget.COLAB_GPU.value:
                        try:
                            if colab_runner is not None:
                                train_metrics = colab_runner(
                                    job_doc=job_doc,
                                    manifest_path=local_manifest,
                                    shifts_dir=local_shifts,
                                    out_npz=out_npz,
                                    checkpoint_path=ckpt_path,
                                )
                            else:
                                drv = (colab_driver_cmd or os.environ.get("PAXINI_COLAB_DRIVER_CMD") or "").strip()
                                if not drv:
                                    raise RuntimeError("colab_noninteractive_driver_unavailable")
                                train_metrics = _invoke_colab_driver(
                                    drv,
                                    job_doc=job_doc,
                                    manifest_path=local_manifest,
                                    shifts_dir=local_shifts,
                                    out_npz=out_npz,
                                    checkpoint_path=ckpt_path,
                                )
                        except Exception as colab_exc:
                            # Automatic fallback from Colab -> Studio MPS -> Studio CPU -> WAITING_FOR_GPU
                            fallback_probe = ComputeProbeResult(
                                colab_available=False,
                                torch_available=probe.torch_available,
                                mps_available=probe.mps_available,
                                cpu_available=probe.cpu_available,
                                load_avg_1m=probe.load_avg_1m,
                                cpu_count=probe.cpu_count,
                                available_ram_gb=probe.available_ram_gb,
                                colab_detail=f"colab_failed:{colab_exc}",
                            )
                            fb_routing = select_compute_target(fallback_probe, allow_local_fallback=True)
                            if fb_routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                                res_doc = {
                                    "schema": DISPATCH_RESULT_SCHEMA,
                                    "run_id": run_id,
                                    "status": JobState.WAITING_FOR_GPU.value,
                                    "compute_target": ComputeTarget.NONE.value,
                                    "checkpoint_id": ckpt_id,
                                    "checkpoint_path": str(ckpt_path),
                                    "escalation_required": True,
                                    "reason": f"colab_failed_and_studio_unavailable:{colab_exc};{fb_routing.reason}",
                                    "updated_at_utc": utc_now_iso(),
                                    "champion_promoted": False,
                                }
                                bridge.push_result(run_id, {}, res_doc)
                                return {
                                    "status": "waiting_for_gpu",
                                    "locked_out": False,
                                    "routing": fb_routing.to_runtime_status(),
                                    "processed_run_id": run_id,
                                    "result": res_doc,
                                    "skipped_errors": skipped_errors,
                                }
                            actual_target = fb_routing.compute_target
                            train_fn = local_trainer or train_tacnet_v2_on_device
                            train_metrics = _call_local_trainer(
                                train_fn,
                                manifest_path=local_manifest,
                                shifts_dir=local_shifts,
                                out_npz=out_npz,
                                checkpoint_path=ckpt_path,
                                run_id=run_id,
                                dataset_fingerprint=str(job_doc["dataset_fingerprint"]),
                                compute_target=actual_target,
                                epochs=epochs,
                                max_threads=max_threads,
                                train_specimen_ids=train_sids,
                                dev_val_specimen_ids=dev_val_sids,
                                train_dev_val_fingerprint=tdv_fp,
                                worker_compatibility=worker_compatibility,
                            )
                            train_metrics["fallback_from_colab_reason"] = str(colab_exc)
                    else:
                        train_fn = local_trainer or train_tacnet_v2_on_device
                        train_metrics = _call_local_trainer(
                            train_fn,
                            manifest_path=local_manifest,
                            shifts_dir=local_shifts,
                            out_npz=out_npz,
                            checkpoint_path=ckpt_path,
                            run_id=run_id,
                            dataset_fingerprint=str(job_doc["dataset_fingerprint"]),
                            compute_target=actual_target,
                            epochs=epochs,
                            max_threads=max_threads,
                            train_specimen_ids=train_sids,
                            dev_val_specimen_ids=dev_val_sids,
                            train_dev_val_fingerprint=tdv_fp,
                            worker_compatibility=worker_compatibility,
                        )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}:{exc}"
                    res_doc, _ = _record_local_job_failure(
                        work_root=work_root,
                        ledger=failure_ledger,
                        bridge=bridge,
                        run_id=run_id,
                        error_msg=err_msg,
                        compute_target=actual_target,
                        checkpoint_id=ckpt_id,
                        checkpoint_path=str(ckpt_path),
                        max_local_retries=job_max_retries,
                    )
                    skipped_errors.append({"run_id": run_id, "error": err_msg, "status": res_doc["status"]})
                    last_failure_return = {
                        "status": "rejected" if res_doc["status"] == JobState.REJECTED.value else "failed_retryable",
                        "locked_out": False,
                        "routing": routing.to_runtime_status(),
                        "processed_run_id": run_id,
                        "result": res_doc,
                        "skipped_errors": skipped_errors,
                    }
                    # Continue to later pending jobs so a failing job NEVER blocks later jobs
                    continue

                cand_sha = str(train_metrics.get("candidate_sha256") or _sha256_file(out_npz))
                atomic_write_json(metrics_path, train_metrics)

                # In git control-plane mode, candidate weights stay on Studio: run clp_eval locally on
                # Studio strictly on DEVELOPMENT_VALIDATION (job's dev_val_specimen_ids) + Gen5/B'/C'/E'/Mech
                # + Bahasa Indonesia active-learning tasks, returning ONLY the small summary in result.json.
                eval_summary: Optional[Dict[str, Any]] = None
                if should_eval_locally:
                    eval_dir = job_dir / "eval"
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    eval_manifest = _write_filtered_eval_manifest(
                        source_manifest_path=local_manifest,
                        train_specimen_ids=train_sids,
                        dev_val_specimen_ids=dev_val_sids,
                        out_path=eval_dir / "_eval_manifest.json",
                    )
                    cand_name = f"candidate_{run_id}"
                    try:
                        eval_kwargs: Dict[str, Any] = {
                            "manifest_path": eval_manifest,
                            "shifts_dir": local_shifts,
                            "registry_path": eval_dir / "studio_model_registry.json",
                            "candidate_path": out_npz,
                            "candidate_name": cand_name,
                            "mechanical_out": eval_dir / f"mechanical_baseline_{run_id}.npz",
                            "out_report": eval_dir / f"eval_{run_id}.json",
                            "out_worker_tasks": eval_dir / f"worker_tasks_id_{run_id}.json",
                            "gen5_path": gen5_path,
                            "compare_round2_refs": compare_round2_refs,
                            "n_bootstrap": n_bootstrap,
                        }
                        if eval_fn is _run_default_clp_eval:
                            eval_kwargs["worker_compatibility"] = worker_compatibility
                        eval_bundle = eval_fn(**eval_kwargs)
                        eval_summary = _summarize_eval_for_dashboard(eval_bundle, candidate_name=cand_name)
                        if bool(job_doc.get("staging", False)) or bool(job_doc.get("staging_source_mode")):
                            eval_summary["staging_not_generalization_claim"] = True
                            if job_doc.get("staging_source_mode"):
                                eval_summary["staging_source_mode"] = str(job_doc["staging_source_mode"])
                    except Exception as eval_exc:
                        err_msg = f"studio_eval_error:{type(eval_exc).__name__}:{eval_exc}"
                        res_doc, _ = _record_local_job_failure(
                            work_root=work_root,
                            ledger=failure_ledger,
                            bridge=bridge,
                            run_id=run_id,
                            error_msg=err_msg,
                            compute_target=actual_target,
                            checkpoint_id=ckpt_id,
                            checkpoint_path=str(ckpt_path),
                            max_local_retries=job_max_retries,
                        )
                        skipped_errors.append({"run_id": run_id, "error": err_msg, "status": res_doc["status"]})
                        last_failure_return = {
                            "status": "rejected" if res_doc["status"] == JobState.REJECTED.value else "eval_failed",
                            "locked_out": False,
                            "routing": routing.to_runtime_status(),
                            "processed_run_id": run_id,
                            "result": res_doc,
                            "skipped_errors": skipped_errors,
                        }
                        continue

                # Clear local failure ledger entry on successful completion
                if run_id in failure_ledger:
                    failure_ledger.pop(run_id, None)
                    _save_local_failure_ledger(work_root, failure_ledger)

                artifacts: Dict[str, Path] = {}
                if not weights_stay_local:
                    artifacts = {
                        "candidate.npz": out_npz,
                        "metrics.json": metrics_path,
                    }
                    if out_meta.exists():
                        artifacts["candidate_meta.json"] = out_meta

                result_doc: Dict[str, Any] = {
                    "schema": DISPATCH_RESULT_SCHEMA,
                    "run_id": run_id,
                    "status": JobState.COMPLETED.value,
                    "compute_target": actual_target,
                    "hf_revision": job_doc.get("hf_revision"),
                    "dataset_fingerprint": job_doc.get("dataset_fingerprint"),
                    "train_dev_val_fingerprint": tdv_fp,
                    "manifest_sha256": reported_msha,
                    "candidate_name": f"candidate_{run_id}",
                    "candidate_sha256": cand_sha,
                    "checkpoint_id": ckpt_id,
                    "metrics": {**train_metrics, "champion_promoted": False},
                    "champion_promoted": False,
                    "completed_at_utc": utc_now_iso(),
                    "updated_at_utc": utc_now_iso(),
                }
                if not weights_stay_local:
                    result_doc["manifest_path"] = job_doc.get("manifest_path")
                    result_doc["candidate_path"] = "candidate.npz"
                    result_doc["checkpoint_path"] = str(ckpt_path)
                if eval_summary is not None:
                    result_doc["eval_summary"] = eval_summary
                if bool(job_doc.get("staging", False)) or bool(job_doc.get("staging_source_mode")):
                    result_doc["staging_not_generalization_claim"] = True
                    if job_doc.get("staging_source_mode"):
                        result_doc["staging_source_mode"] = str(job_doc["staging_source_mode"])

                bridge.push_result(run_id, artifacts, result_doc)
                bridge.push_heartbeat(
                    build_studio_heartbeat_payload(
                        probe, active_run_id=None, max_threads=max_threads, torch_info=torch_info
                    )
                )

                return {
                    "status": "completed",
                    "locked_out": False,
                    "routing": routing.to_runtime_status(),
                    "compute_target": actual_target,
                    "processed_run_id": run_id,
                    "candidate_sha256": cand_sha,
                    "eval_summary": eval_summary,
                    "result": result_doc,
                    "skipped_errors": skipped_errors,
                }

            if last_failure_return is not None:
                return last_failure_return
            return {
                "status": "pull_errors",
                "locked_out": False,
                "routing": routing.to_runtime_status(),
                "pending_run_ids": pending_runs,
                "skipped_local_terminal": skipped_local_terminal,
                "processed_run_id": None,
                "skipped_errors": skipped_errors,
            }
    except BlockingIOError:
        return {
            "status": "skipped_locked",
            "locked_out": True,
            "utc": utc_now_iso(),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Mac Studio CLP Poller & Fallback Worker: polls control metadata over the dedicated "
            "clp-dispatch git branch (or local/SSH), downloads referenced HF archives by SHA-256, "
            "routes Colab L4 -> Studio MPS -> Studio CPU -> WAITING_FOR_GPU, evaluates locally on "
            "DEVELOPMENT_VALIDATION, and publishes only small result metadata (never weights)."
        )
    )
    p.add_argument(
        "--bridge-mode",
        choices=("git", "local", "ssh"),
        default="git",
        help="Bridge transport: 'git' ($0 clp-dispatch control-plane branch, default), 'local', or 'ssh'.",
    )
    p.add_argument(
        "--git-repo-url",
        type=str,
        default=DEFAULT_GIT_REPO_URL,
        help="Git remote URL or bare repo path for --bridge-mode git.",
    )
    p.add_argument(
        "--git-branch",
        type=str,
        default=DISPATCH_BRANCH_DEFAULT,
        help="Dedicated git dispatch branch (default: clp-dispatch; master/main rejected).",
    )
    p.add_argument(
        "--git-clone-dir",
        type=Path,
        default=None,
        help="Local git clone directory for --bridge-mode git (default: <work-dir>/dispatch_repo).",
    )
    p.add_argument(
        "--instance",
        action="append",
        default=None,
        help=(
            "Dispatch instance namespace(s) on clp-dispatch branch: 'production' and/or 'staging' "
            "(repeatable or comma-separated; default: production). Multiple instances use strictly "
            "separate working and clone directories."
        ),
    )
    p.add_argument(
        "--max-local-retries",
        type=int,
        default=DEFAULT_MAX_LOCAL_RETRIES,
        help="Maximum local retries per failing job before marking locally terminal (default: 2).",
    )
    p.add_argument(
        "--hf-local-mirror",
        type=Path,
        default=None,
        help="Optional local directory mirroring HF dataset archive paths (for offline/test runs).",
    )
    p.add_argument("--remote-host", type=str, default="aevo-lightsail", help="SSH host alias when --bridge-mode ssh.")
    p.add_argument(
        "--remote-state-dir",
        type=str,
        default="/var/lib/paxini/clp",
        help="Remote CLP state directory when --bridge-mode ssh.",
    )
    p.add_argument(
        "--local-state-dir",
        type=Path,
        default=None,
        help="Local CLP state directory when --bridge-mode local.",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=Path.home() / ".paxini_clp_studio_worker",
        help="Local Studio working directory for downloaded archives, checkpoints, and local candidate weights.",
    )
    p.add_argument("--max-threads", type=int, default=4, help="Max CPU/BLAS threads on Studio (default: 4).")
    p.add_argument("--epochs", type=int, default=30, help="Training epochs for Studio TacNetV2 fallback (default: 30).")
    p.add_argument(
        "--gen5-path",
        type=Path,
        default=REPO_ROOT / GEN5_DEFAULT_MODEL_PATH,
        help="Path to frozen Gen 5 weights for local Studio clp_eval.",
    )
    p.add_argument("--no-round2-refs", action="store_true", help="Skip B'/C'/E' reference evaluation on Studio.")
    p.add_argument("--eval-bootstrap", type=int, default=300, help="Bootstrap resamples for local Studio clp_eval.")
    p.add_argument("--colab-probe-cmd", type=str, default=None, help="Optional non-interactive Colab readiness probe command.")
    p.add_argument("--colab-driver-cmd", type=str, default=None, help="Optional non-interactive Colab L4 training command template.")
    p.add_argument("--dry-run", action="store_true", help="Publish heartbeat and list pending jobs without training.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_instances = args.instance if args.instance else ["production"]
    try:
        instance_dirs = resolve_studio_instance_work_dirs(
            args.work_dir,
            raw_instances,
            git_clone_dir=args.git_clone_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

    had_error = False
    for inst_name, (inst_work_dir, inst_clone_dir) in instance_dirs.items():
        if args.bridge_mode == "local":
            if args.local_state_dir is None:
                parser.error("--local-state-dir is required when --bridge-mode local")
            bridge: Any = LocalBridge(args.local_state_dir)
        elif args.bridge_mode == "git":
            bridge = GitDispatchBridge(
                repo_url=args.git_repo_url,
                clone_dir=inst_clone_dir,
                branch=args.git_branch,
                instance=inst_name,
                hf_local_mirror=args.hf_local_mirror,
            )
        else:
            bridge = SSHLightsailBridge(
                remote_host=args.remote_host,
                remote_state_dir=args.remote_state_dir,
            )

        try:
            res = run_studio_worker_poll(
                bridge=bridge,
                work_dir=inst_work_dir,
                max_threads=int(args.max_threads),
                max_local_retries=int(args.max_local_retries),
                colab_probe_cmd=args.colab_probe_cmd,
                colab_driver_cmd=args.colab_driver_cmd,
                gen5_path=args.gen5_path,
                compare_round2_refs=not bool(args.no_round2_refs),
                n_bootstrap=int(args.eval_bootstrap),
                epochs=int(args.epochs),
                dry_run=bool(args.dry_run),
            )
        except Exception as exc:
            print(f"[clp-studio-worker:{inst_name}] ERROR: {exc}", file=sys.stderr)
            had_error = True
            continue

        print(
            f"[clp-studio-worker:{inst_name}] status={res.get('status')} "
            f"run_id={res.get('processed_run_id') or 'none'} "
            f"target={res.get('compute_target') or (res.get('routing') or {}).get('selected_target', '-')} "
            f"skipped={len(res.get('skipped_errors') or ())}"
        )
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
