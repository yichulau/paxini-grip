#!/usr/bin/env python3
"""Lightsail $0 Git Control-Plane Dispatch Sync (`clp-dispatch` branch).

Runs on AWS Lightsail every 5 minutes as ``ubuntu`` (with ``--use-sudo`` to read/write
``paxini:paxini`` 0750 dispatch directories) via ``deploy/paxini-clp-dispatch-sync.timer``.

PUBLIC-REPO SAFETY CONTRACT (NON-NEGOTIABLE):
  Because ``yichulau/paxini-grip`` is a PUBLIC GitHub repository, the ``clp-dispatch``
  branch carries ONLY small control metadata JSON files:
    - ``<instance>/outbox/<run_id>/job.json``      (frozen HF revision, dataset repo id,
                                                    relative HF paths + sha256s of TRAIN &
                                                    DEVELOPMENT_VALIDATION archives ONLY,
                                                    train/dev_val specimen IDs, fingerprints)
    - ``<instance>/inbox/<run_id>/result.json``    (status, compute target, metrics,
                                                    candidate sha256, Studio eval summary)
    - ``<instance>/heartbeats/studio_worker.json`` (Studio worker compute/health heartbeat)

  NEVER commits raw recordings, ``.zip`` archives, unpacked episodes, prospective manifests,
  locked final evaluation IDs/manifests, blinded outcomes, credentials, or model weights
  (``.npz``/``.pt``). Every commit is gated by ``validate_git_dispatch_tree`` (fail-closed)
  and NEVER pushes to ``master``/``main`` or uses ``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.clp_production import (
    DISPATCH_BRANCH_DEFAULT,
    DISPATCH_RESULT_SCHEMA,
    HFArchiveResolutionError,
    RESULT_CONSUMED_MARKER,
    is_result_consumed,
    list_hf_dataset_tree,
    resolve_hf_archive_paths,
    sanitize_public_dispatch_job,
    sanitize_public_dispatch_result,
    validate_dispatch_branch_name,
    validate_git_dispatch_tree,
)
from paxini_grip.clp_queue import (
    ComputeTarget,
    JobState,
    TERMINAL_STATES,
    atomic_write_json,
    file_lock,
    utc_now_iso,
)

DEFAULT_REPO_URL = "https://github.com/yichulau/paxini-grip.git"
DEFAULT_CLONE_DIR = Path.home() / ".paxini" / "clp-dispatch-git"

_DETERMINISTIC_HF_RESOLUTION_ERRORS: frozenset[str] = frozenset(
    {
        "hf_archive_not_found_at_revision",
        "hf_archive_sha256_mismatch",
        "hf_archive_forbidden_path",
        "hf_archive_missing_expected_sha256",
        "hf_archive_missing_hf_sha256",
        "hf_no_archives_listed",
    }
)

# Valid multiline Python snippets executed via `sudo -n -u <owner> python3 -c <script> <args...>`
# (never uses semicolons before compound `for`/`if`/`try` statements, and passes paths via sys.argv).
_SUDO_LIST_OUTBOX_SCRIPT = (
    "import json, pathlib, sys\n"
    "ob = pathlib.Path(sys.argv[1])\n"
    "res = []\n"
    "if ob.exists():\n"
    "    for jf in sorted(ob.glob('*/job.json')):\n"
    "        if jf.is_file():\n"
    "            try:\n"
    "                res.append([jf.parent.name, jf.read_text(encoding='utf-8')])\n"
    "            except OSError:\n"
    "                continue\n"
    "print(json.dumps(res))\n"
)

_SUDO_READ_FILE_META_SCRIPT = (
    "import hashlib, json, pathlib, sys\n"
    "p = pathlib.Path(sys.argv[1])\n"
    "marker_name = sys.argv[2]\n"
    "exists = p.exists() and p.is_file()\n"
    "sha = hashlib.sha256(p.read_bytes()).hexdigest().lower() if exists else ''\n"
    "m = p.with_name(marker_name)\n"
    "cons = False\n"
    "if exists and m.exists():\n"
    "    try:\n"
    "        cons = str(json.loads(m.read_text(encoding='utf-8')).get('result_sha256', '')).lower() == sha\n"
    "    except Exception:\n"
    "        cons = False\n"
    "print(json.dumps([exists, sha, cons]))\n"
)


def _run_git(
    clone_dir: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    timeout_s: int = 90,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(clone_dir), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return proc


def _ensure_git_identity(clone_dir: Path) -> None:
    name_p = _run_git(clone_dir, ["config", "--get", "user.name"], check=False)
    if name_p.returncode != 0 or not name_p.stdout.strip():
        _run_git(clone_dir, ["config", "user.name", "Paxini CLP Dispatch Sync"])
    email_p = _run_git(clone_dir, ["config", "--get", "user.email"], check=False)
    if email_p.returncode != 0 or not email_p.stdout.strip():
        _run_git(clone_dir, ["config", "user.email", "clp-dispatch@paxini.local"])


def _git_branch_has_commits(clone_dir: Path) -> bool:
    proc = _run_git(clone_dir, ["rev-parse", "--verify", "HEAD"], check=False)
    return proc.returncode == 0


def _ensure_dispatch_clone(
    *,
    clone_dir: Path,
    repo_url: str,
    branch: str,
) -> bool:
    """Initialize or update local clone strictly on the dedicated dispatch branch (never master/main).

    Returns True if ``origin/<branch>`` exists remotely, False if bootstrapping a fresh orphan branch.
    """
    safe_branch = validate_dispatch_branch_name(branch)
    clone_dir.mkdir(parents=True, exist_ok=True)
    if not (clone_dir / ".git").exists():
        _run_git(clone_dir, ["init"])
        _run_git(clone_dir, ["remote", "add", "origin", str(repo_url)])
    else:
        cur_url = _run_git(clone_dir, ["remote", "get-url", "origin"], check=False).stdout.strip()
        if cur_url != str(repo_url):
            _run_git(clone_dir, ["remote", "set-url", "origin", str(repo_url)])

    _ensure_git_identity(clone_dir)

    # Fetch ONLY the dedicated dispatch branch (never master/main)
    fetch = _run_git(clone_dir, ["fetch", "--prune", "origin", safe_branch], check=False)
    remote_exists = fetch.returncode == 0 and (
        _run_git(clone_dir, ["rev-parse", "--verify", f"refs/remotes/origin/{safe_branch}"], check=False).returncode
        == 0
    )

    if remote_exists:
        _run_git(clone_dir, ["checkout", "-B", safe_branch, f"origin/{safe_branch}"])
        _run_git(clone_dir, ["reset", "--hard", f"origin/{safe_branch}"])
        _run_git(clone_dir, ["clean", "-fd"])
    else:
        cur_branch = _run_git(clone_dir, ["symbolic-ref", "--short", "HEAD"], check=False).stdout.strip()
        if cur_branch != safe_branch:
            has_local = (
                _run_git(clone_dir, ["rev-parse", "--verify", f"refs/heads/{safe_branch}"], check=False).returncode
                == 0
            )
            if has_local:
                _run_git(clone_dir, ["checkout", safe_branch])
            else:
                _run_git(clone_dir, ["checkout", "--orphan", safe_branch])
                _run_git(clone_dir, ["rm", "-rf", "--ignore-unmatch", "."], check=False)

    # Safety check: never on master or main
    active = _run_git(clone_dir, ["symbolic-ref", "--short", "HEAD"]).stdout.strip()
    validate_dispatch_branch_name(active)
    return remote_exists


def _push_with_rebase_retry(
    clone_dir: Path,
    *,
    branch: str,
    max_attempts: int = 4,
) -> bool:
    """Normal git push (NEVER --force) to ``origin <branch>`` with pull --rebase retry."""
    safe_branch = validate_dispatch_branch_name(branch)
    # Fail-closed tree verification before EVERY push
    validate_git_dispatch_tree(clone_dir)

    for attempt in range(1, max(1, int(max_attempts)) + 1):
        push = _run_git(clone_dir, ["push", "origin", f"HEAD:refs/heads/{safe_branch}"], check=False)
        if push.returncode == 0:
            return True
        if attempt >= max_attempts:
            raise RuntimeError(
                f"git push origin {safe_branch} failed after {max_attempts} attempts: "
                f"{(push.stderr or push.stdout).strip()[:400]}"
            )
        # Re-fetch and rebase cleanly (no force push)
        _run_git(clone_dir, ["fetch", "origin", safe_branch])
        reb = _run_git(clone_dir, ["rebase", f"origin/{safe_branch}"], check=False)
        if reb.returncode != 0:
            _run_git(clone_dir, ["rebase", "--abort"], check=False)
            raise RuntimeError(
                f"git rebase origin/{safe_branch} conflicted: {(reb.stderr or reb.stdout).strip()[:400]}"
            )
        validate_git_dispatch_tree(clone_dir)
    return False


# ---------------------------------------------------------------------------
# Lightsail Directory Access (Direct or via passwordless sudo as paxini)
# ---------------------------------------------------------------------------


def _list_outbox_job_files(state_dir: Path, *, use_sudo: bool, owner_user: str) -> List[Tuple[str, str]]:
    """Return list of ``(run_id, raw_json_text)`` from ``<state_dir>/dispatch/outbox/*/job.json``."""
    outbox = state_dir / "dispatch" / "outbox"
    if not use_sudo:
        if not outbox.exists():
            return []
        items: List[Tuple[str, str]] = []
        for jf in sorted(outbox.glob("*/job.json")):
            if jf.is_file():
                try:
                    items.append((jf.parent.name, jf.read_text(encoding="utf-8")))
                except OSError:
                    continue
        return items

    proc = subprocess.run(
        ["sudo", "-n", "-u", owner_user, "python3", "-c", _SUDO_LIST_OUTBOX_SCRIPT, str(outbox)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"sudo read outbox {outbox} failed ({proc.returncode}): {proc.stderr.strip()[:300]}"
        )
    parsed = json.loads(proc.stdout.strip() or "[]")
    return [(str(rid), str(txt)) for rid, txt in parsed]


def _read_local_file_meta(
    target_path: Path,
    *,
    use_sudo: bool,
    owner_user: str,
) -> Tuple[bool, str, bool]:
    """Return ``(exists, sha256_hex, consumed)`` for a Lightsail dispatch file."""
    if not use_sudo:
        if not target_path.exists() or not target_path.is_file():
            return False, "", False
        sha = hashlib.sha256(target_path.read_bytes()).hexdigest().lower()
        consumed = is_result_consumed(target_path, result_sha256=sha)
        return True, sha, consumed

    proc = subprocess.run(
        [
            "sudo",
            "-n",
            "-u",
            owner_user,
            "python3",
            "-c",
            _SUDO_READ_FILE_META_SCRIPT,
            str(target_path),
            RESULT_CONSUMED_MARKER,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        return False, "", False
    exists, sha, cons = json.loads(proc.stdout.strip() or "[false, \"\", false]")
    return bool(exists), str(sha), bool(cons)


def _install_file_atomic(
    dest_path: Path,
    content_bytes: bytes,
    *,
    use_sudo: bool,
    owner_user: str,
    owner_group: str,
    mode: int = 0o640,
) -> None:
    """Atomically install bytes into ``dest_path``, setting ``owner_user:owner_group`` if ``use_sudo``."""
    if not use_sudo:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_name(f".{dest_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        try:
            with tmp.open("wb") as fh:
                fh.write(content_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return

    with tempfile.NamedTemporaryFile(prefix="paxini_sync_", delete=False) as tf:
        tf.write(content_bytes)
        tf.flush()
        os.fsync(tf.fileno())
        tmp_stage = Path(tf.name)
    try:
        os.chmod(tmp_stage, 0o644)
        dest_dir = str(dest_path.parent)
        tmp_dest = str(dest_path.with_name(f".{dest_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"))
        mk = subprocess.run(
            ["sudo", "-n", "install", "-d", "-o", owner_user, "-g", owner_group, "-m", "0750", dest_dir],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"sudo install dir {dest_dir} failed: {mk.stderr.strip()[:300]}")
        inst = subprocess.run(
            [
                "sudo",
                "-n",
                "install",
                "-o",
                owner_user,
                "-g",
                owner_group,
                "-m",
                f"{mode:04o}",
                str(tmp_stage),
                tmp_dest,
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if inst.returncode != 0:
            raise RuntimeError(f"sudo install file {tmp_dest} failed: {inst.stderr.strip()[:300]}")
        mv = subprocess.run(
            ["sudo", "-n", "mv", "-f", tmp_dest, str(dest_path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if mv.returncode != 0:
            raise RuntimeError(f"sudo mv {dest_path} failed: {mv.stderr.strip()[:300]}")
    finally:
        if tmp_stage.exists():
            try:
                tmp_stage.unlink()
            except OSError:
                pass


def _json_equal_ignoring_updated_at(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    a_cmp = {k: v for k, v in a.items() if k != "updated_at_utc"}
    b_cmp = {k: v for k, v in b.items() if k != "updated_at_utc"}
    return a_cmp == b_cmp


def _sync_inbound_from_clone(
    clone_dir: Path,
    instances: Mapping[str, Path],
    *,
    use_sudo: bool,
    owner_user: str,
    owner_group: str,
) -> Dict[str, Any]:
    """Install worker results and heartbeat from git clone into Lightsail dispatch dirs."""
    installed_heartbeats: List[str] = []
    installed_results: List[str] = []

    for inst_name, state_dir in sorted(instances.items()):
        # 1. Heartbeat
        git_hb = clone_dir / inst_name / "heartbeats" / "studio_worker.json"
        if git_hb.exists() and git_hb.is_file():
            hb_bytes = git_hb.read_bytes()
            hb_sha = hashlib.sha256(hb_bytes).hexdigest().lower()
            local_hb = state_dir / "dispatch" / "heartbeats" / "studio_worker.json"
            exists, local_sha, _ = _read_local_file_meta(local_hb, use_sudo=use_sudo, owner_user=owner_user)
            if (not exists) or (local_sha != hb_sha):
                _install_file_atomic(
                    local_hb,
                    hb_bytes,
                    use_sudo=use_sudo,
                    owner_user=owner_user,
                    owner_group=owner_group,
                )
                installed_heartbeats.append(f"{inst_name}/studio_worker.json")

        # 2. Worker results
        git_inbox = clone_dir / inst_name / "inbox"
        if git_inbox.exists():
            for res_p in sorted(git_inbox.glob("*/result.json")):
                if not res_p.is_file():
                    continue
                run_id = res_p.parent.name
                try:
                    raw_doc = json.loads(res_p.read_text(encoding="utf-8"))
                    if not isinstance(raw_doc, Mapping):
                        continue
                    sanitized = sanitize_public_dispatch_result(raw_doc, instance=inst_name)
                except Exception:
                    continue
                res_bytes = (json.dumps(sanitized, indent=2, sort_keys=True) + "\n").encode("utf-8")
                res_sha = hashlib.sha256(res_bytes).hexdigest().lower()
                local_res = state_dir / "dispatch" / "inbox" / run_id / "result.json"
                exists, local_sha, consumed = _read_local_file_meta(
                    local_res, use_sudo=use_sudo, owner_user=owner_user
                )
                if exists and local_sha == res_sha:
                    continue
                if bool(sanitized.get("consumed", False)) and exists and consumed:
                    continue
                _install_file_atomic(
                    local_res,
                    res_bytes,
                    use_sudo=use_sudo,
                    owner_user=owner_user,
                    owner_group=owner_group,
                )
                installed_results.append(f"{inst_name}/{run_id}")

    return {
        "installed_heartbeats": installed_heartbeats,
        "installed_results": installed_results,
    }


def run_git_dispatch_sync(
    *,
    repo_url: str,
    clone_dir: Path,
    branch: str = DISPATCH_BRANCH_DEFAULT,
    instances: Mapping[str, Path],
    use_sudo: bool = False,
    owner_user: str = "paxini",
    owner_group: str = "paxini",
    hf_local_mirror: Optional[Path | str] = None,
    hf_tree_lister: Optional[Callable[[str, str], Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Execute one idempotent Lightsail <-> Git ``clp-dispatch`` control-plane sync tick.

    1. Fetch ``origin/<branch>`` (never ``master``/``main``).
    2. Install worker results & heartbeats from ``<instance>/...`` into Lightsail dirs.
    3. Publish pending Lightsail outbox ``job.json`` control metadata with resolved HF archive
       paths (matched by basename AND sha256 against the HF dataset tree at the frozen revision;
       NEVER commits ``.zip``, ``.npz``, ``.pt``, manifests, or locked-eval IDs).
       If an archive is absent on HF at that revision or sha mismatches, fail that job cleanly
       as terminal ``REJECTED`` with a clear reason and continue.
    4. Propagate terminal job states (``COMPLETED`` / ``REJECTED`` / ``SUPERSEDED``) and
       ``consumed`` control metadata back onto ``clp-dispatch`` so Studio never retries terminal jobs.
    5. Run fail-closed ``validate_git_dispatch_tree`` on the entire working tree.
    6. If staged changes exist, commit and normal-push with rebase retry (never ``--force``).
    """
    safe_branch = validate_dispatch_branch_name(branch)
    clone_root = Path(clone_dir).resolve()
    clone_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = clone_root.parent / f".{clone_root.name}.sync.lock"

    try:
        with file_lock(lock_path, blocking=False):
            _ensure_dispatch_clone(clone_dir=clone_root, repo_url=repo_url, branch=safe_branch)

            # 1. Install remote worker results & heartbeats into Lightsail dirs
            inbound = _sync_inbound_from_clone(
                clone_root,
                instances,
                use_sudo=use_sudo,
                owner_user=owner_user,
                owner_group=owner_group,
            )

            # Cache HF dataset tree listings per (hf_dataset, hf_revision) within this tick
            hf_tree_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

            # 2. Publish Lightsail outbox job.json metadata (pending + terminal state propagation)
            published_jobs: List[str] = []
            published_terminal_jobs: List[str] = []
            failed_hf_resolution_jobs: List[Dict[str, str]] = []
            for inst_name, state_dir in sorted(instances.items()):
                if inst_name not in ("production", "staging"):
                    raise ValueError(f"Unsupported instance name {inst_name!r}; expected 'production' or 'staging'")
                for run_id, raw_text in _list_outbox_job_files(
                    Path(state_dir), use_sudo=use_sudo, owner_user=owner_user
                ):
                    try:
                        job_doc = json.loads(raw_text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(job_doc, Mapping):
                        continue

                    dst_job = clone_root / inst_name / "outbox" / run_id / "job.json"
                    remote_res = clone_root / inst_name / "inbox" / run_id / "result.json"
                    job_state = str(job_doc.get("state") or "").strip().upper()

                    # Propagate terminal state (COMPLETED / REJECTED / SUPERSEDED) onto clp-dispatch
                    # for any job already present on the branch so Studio skips it cleanly.
                    if job_state in TERMINAL_STATES:
                        if dst_job.exists():
                            try:
                                sanitized_term = sanitize_public_dispatch_job(
                                    {**dict(job_doc), "state": job_state, "consumed": True},
                                    instance=inst_name,
                                )
                                prev_doc = json.loads(dst_job.read_text(encoding="utf-8"))
                                if not (
                                    isinstance(prev_doc, Mapping)
                                    and _json_equal_ignoring_updated_at(prev_doc, sanitized_term)
                                ):
                                    atomic_write_json(dst_job, sanitized_term)
                                    published_terminal_jobs.append(f"{inst_name}/{run_id}:{job_state}")
                            except Exception:
                                pass
                        # Also mark remote result.json consumed if present and not yet marked
                        if remote_res.exists():
                            try:
                                rdoc = json.loads(remote_res.read_text(encoding="utf-8"))
                                if isinstance(rdoc, Mapping) and not bool(rdoc.get("consumed", False)):
                                    rdoc_upd = sanitize_public_dispatch_result(
                                        {**dict(rdoc), "consumed": True, "consumed_at_utc": utc_now_iso()},
                                        instance=inst_name,
                                    )
                                    atomic_write_json(remote_res, rdoc_upd)
                            except Exception:
                                pass
                        continue

                    # Skip republishing if remote inbox already has a terminal result for this run_id
                    if remote_res.exists():
                        try:
                            rdoc = json.loads(remote_res.read_text(encoding="utf-8"))
                            if str(rdoc.get("status") or "").upper() in TERMINAL_STATES:
                                continue
                        except Exception:
                            pass

                    # Hard-refuse any staging_source_mode job under production instance
                    if inst_name != "staging" and (
                        bool(job_doc.get("staging", False)) or bool(job_doc.get("staging_source_mode"))
                    ):
                        failed_hf_resolution_jobs.append(
                            {
                                "instance": inst_name,
                                "run_id": run_id,
                                "error": "staging_job_refused_in_production_instance",
                            }
                        )
                        continue

                    # Resolve flat Lightsail archive paths -> exact HF dataset paths (basename + sha256)
                    enriched_job = dict(job_doc)
                    prosp_archives = list(enriched_job.get("prospective_archives") or ())
                    arch_shas = dict(enriched_job.get("archive_sha256s") or {})
                    existing_hf_paths = dict(enriched_job.get("archive_hf_paths") or {})
                    needs_hf_resolve = bool(prosp_archives) and any(
                        str(a).strip().replace("\\", "/") not in existing_hf_paths for a in prosp_archives
                    )
                    if needs_hf_resolve:
                        hf_dataset = str(
                            enriched_job.get("hf_dataset") or "YiChuLau/paxini-paper-bag-tactile-91hz"
                        ).strip()
                        hf_rev = str(enriched_job.get("hf_revision") or "").strip().lower()
                        cache_key = (hf_dataset, hf_rev)
                        try:
                            if cache_key not in hf_tree_cache:
                                hf_tree_cache[cache_key] = list_hf_dataset_tree(
                                    hf_dataset,
                                    hf_rev,
                                    hf_local_mirror=hf_local_mirror,
                                    hf_tree_lister=hf_tree_lister,
                                )
                            resolved = resolve_hf_archive_paths(
                                prosp_archives,
                                arch_shas,
                                hf_dataset=hf_dataset,
                                hf_revision=hf_rev,
                                tree_entries=hf_tree_cache[cache_key],
                            )
                            enriched_job["archive_hf_paths"] = resolved["archive_hf_paths"]
                            enriched_job["hf_archives"] = resolved["hf_archives"]
                            if resolved.get("hf_path"):
                                enriched_job["hf_path"] = resolved["hf_path"]
                        except HFArchiveResolutionError as hf_exc:
                            err_str = str(hf_exc)
                            failed_hf_resolution_jobs.append(
                                {"instance": inst_name, "run_id": run_id, "error": err_str}
                            )
                            if hf_exc.reason_code in _DETERMINISTIC_HF_RESOLUTION_ERRORS:
                                # Deterministic failure on immutable frozen revision: mark job REJECTED
                                # clearly without uploading any archive bytes to git, and continue.
                                enriched_job["state"] = JobState.REJECTED.value
                                enriched_job["consumed"] = True
                                enriched_job["hf_resolution_error"] = err_str
                                enriched_job["last_error"] = err_str
                                sanitized_rej = sanitize_public_dispatch_job(enriched_job, instance=inst_name)
                                prev_same = False
                                if dst_job.exists():
                                    try:
                                        prev_doc = json.loads(dst_job.read_text(encoding="utf-8"))
                                        prev_same = isinstance(prev_doc, Mapping) and _json_equal_ignoring_updated_at(
                                            prev_doc, sanitized_rej
                                        )
                                    except Exception:
                                        prev_same = False
                                if not prev_same:
                                    atomic_write_json(dst_job, sanitized_rej)
                                    published_terminal_jobs.append(f"{inst_name}/{run_id}:REJECTED")
                                rej_res = sanitize_public_dispatch_result(
                                    {
                                        "schema": DISPATCH_RESULT_SCHEMA,
                                        "run_id": run_id,
                                        "instance": inst_name,
                                        "status": JobState.REJECTED.value,
                                        "compute_target": ComputeTarget.NONE.value,
                                        "hf_revision": hf_rev,
                                        "error": err_str,
                                        "champion_promoted": False,
                                        "updated_at_utc": utc_now_iso(),
                                    },
                                    instance=inst_name,
                                )
                                res_same = False
                                if remote_res.exists():
                                    try:
                                        prev_r = json.loads(remote_res.read_text(encoding="utf-8"))
                                        res_same = isinstance(prev_r, Mapping) and _json_equal_ignoring_updated_at(
                                            prev_r, rej_res
                                        )
                                    except Exception:
                                        res_same = False
                                if not res_same:
                                    atomic_write_json(remote_res, rej_res)
                                # Also deliver REJECTED result to local Lightsail inbox so CLPQueue closes the job
                                local_res = Path(state_dir) / "dispatch" / "inbox" / run_id / "result.json"
                                res_bytes = (json.dumps(rej_res, indent=2, sort_keys=True) + "\n").encode("utf-8")
                                res_sha = hashlib.sha256(res_bytes).hexdigest().lower()
                                exists, local_sha, consumed = _read_local_file_meta(
                                    local_res, use_sudo=use_sudo, owner_user=owner_user
                                )
                                if not (exists and (local_sha == res_sha or consumed)):
                                    _install_file_atomic(
                                        local_res,
                                        res_bytes,
                                        use_sudo=use_sudo,
                                        owner_user=owner_user,
                                        owner_group=owner_group,
                                    )
                                    inbound["installed_results"].append(f"{inst_name}/{run_id}")
                                continue
                            # Transient HF API error: record hint and let next tick / Studio retry
                            enriched_job["hf_resolution_error"] = err_str

                    try:
                        sanitized = sanitize_public_dispatch_job(enriched_job, instance=inst_name)
                    except ValueError as val_exc:
                        # Fail closed on forbidden specimens/paths without crashing other jobs
                        failed_hf_resolution_jobs.append(
                            {"instance": inst_name, "run_id": run_id, "error": str(val_exc)}
                        )
                        continue

                    if dst_job.exists():
                        try:
                            prev_doc = json.loads(dst_job.read_text(encoding="utf-8"))
                            if isinstance(prev_doc, Mapping) and _json_equal_ignoring_updated_at(prev_doc, sanitized):
                                continue
                        except Exception:
                            pass

                    atomic_write_json(dst_job, sanitized)
                    published_jobs.append(f"{inst_name}/{run_id}")

            # 3. Fail-closed validation of entire git tree before staging/committing
            validated_files = validate_git_dispatch_tree(clone_root)

            # 4. Commit and normal-push only if there are actual changes
            _run_git(clone_root, ["add", "-A"])
            status_out = _run_git(clone_root, ["status", "--porcelain"]).stdout.strip()
            pushed = False
            if status_out:
                _run_git(
                    clone_root,
                    [
                        "commit",
                        "-m",
                        f"clp-dispatch(lightsail): publish {len(published_jobs)} job(s), "
                        f"{len(published_terminal_jobs)} terminal [{utc_now_iso()}]",
                    ],
                )
                pushed = _push_with_rebase_retry(clone_root, branch=safe_branch)
                # After rebase, re-sync inbound in case Studio pushed a concurrent result/heartbeat
                inbound2 = _sync_inbound_from_clone(
                    clone_root,
                    instances,
                    use_sudo=use_sudo,
                    owner_user=owner_user,
                    owner_group=owner_group,
                )
                inbound["installed_heartbeats"].extend(inbound2["installed_heartbeats"])
                inbound["installed_results"].extend(inbound2["installed_results"])

            return {
                "status": "ok",
                "locked_out": False,
                "branch": safe_branch,
                "published_jobs": published_jobs,
                "published_terminal_jobs": published_terminal_jobs,
                "failed_hf_resolution_jobs": failed_hf_resolution_jobs,
                "installed_heartbeats": inbound["installed_heartbeats"],
                "installed_results": inbound["installed_results"],
                "pushed": pushed,
                "validated_tree_files": len(validated_files),
            }
    except BlockingIOError:
        return {
            "status": "skipped_locked",
            "locked_out": True,
            "branch": safe_branch,
            "utc": utc_now_iso(),
        }


def _parse_instance_specs(specs: Sequence[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for raw in specs:
        for part in str(raw).split(","):
            item = part.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid --instance {item!r}; expected NAME=/path/to/state_dir")
            name, path_s = item.split("=", 1)
            inst = name.strip().lower()
            if inst not in ("production", "staging"):
                raise ValueError(f"Unsupported instance name {inst!r}; expected 'production' or 'staging'")
            out[inst] = Path(path_s.strip())
    if not out:
        out = {
            "production": Path("/var/lib/paxini/clp"),
            "staging": Path("/var/lib/paxini/clp-staging"),
        }
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Lightsail $0 Git control-plane dispatch sync: publishes small outbox job.json metadata "
            "and fetches Studio worker result.json + heartbeat over dedicated branch clp-dispatch "
            "(NEVER commits zips, manifests, weights, or locked-eval data; NEVER pushes to master)."
        )
    )
    p.add_argument("--repo-url", type=str, default=DEFAULT_REPO_URL, help="Git remote URL or local bare repo path.")
    p.add_argument(
        "--clone-dir",
        type=Path,
        default=DEFAULT_CLONE_DIR,
        help="Local working clone directory for the clp-dispatch branch.",
    )
    p.add_argument(
        "--branch",
        type=str,
        default=DISPATCH_BRANCH_DEFAULT,
        help="Dedicated git dispatch branch (default: clp-dispatch; master/main rejected).",
    )
    p.add_argument(
        "--instance",
        action="append",
        default=[],
        help="Instance mapping NAME=/path/to/state_dir (repeatable; default production + staging).",
    )
    p.add_argument(
        "--use-sudo",
        dest="use_sudo",
        action="store_true",
        default=False,
        help="Use passwordless sudo to read/write paxini-owned 0750 dispatch directories (Lightsail ubuntu user).",
    )
    p.add_argument(
        "--no-sudo",
        dest="use_sudo",
        action="store_false",
        help="Access dispatch directories directly without sudo (tests / same-user runs).",
    )
    p.add_argument("--owner-user", type=str, default="paxini", help="Target owner user when --use-sudo (default: paxini).")
    p.add_argument("--owner-group", type=str, default="paxini", help="Target owner group when --use-sudo (default: paxini).")
    p.add_argument(
        "--hf-local-mirror",
        type=Path,
        default=None,
        help="Optional local HF mirror directory for offline/test archive path resolution.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        instances = _parse_instance_specs(args.instance)
        res = run_git_dispatch_sync(
            repo_url=str(args.repo_url),
            clone_dir=args.clone_dir,
            branch=str(args.branch),
            instances=instances,
            use_sudo=bool(args.use_sudo),
            owner_user=str(args.owner_user),
            owner_group=str(args.owner_group),
            hf_local_mirror=args.hf_local_mirror,
        )
    except Exception as exc:
        print(f"[clp-dispatch-git-sync] ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"[clp-dispatch-git-sync] status={res.get('status')} branch={res.get('branch')} "
        f"published={len(res.get('published_jobs') or ())} "
        f"installed_results={len(res.get('installed_results') or ())} "
        f"installed_hb={len(res.get('installed_heartbeats') or ())} "
        f"pushed={res.get('pushed', False)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
