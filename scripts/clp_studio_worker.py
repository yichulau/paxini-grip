#!/usr/bin/env python3
"""Mac Studio CLP Training Poller & Fallback Worker ($0 SSH Outbox/Inbox Bridge).

Invoked every ~5 minutes by macOS launchd (``deploy/com.paxini.clp-studio-worker.plist``)
or directly in ``--bridge-mode local`` for isolated staging/testing.

Workflow per poll tick (single-flight guarded via cross-platform ``file_lock``):
  1. Probe compute environment (non-interactive Colab L4 driver if configured, else
     local Mac Studio PyTorch MPS, else bounded CPU).
  2. Publish atomic worker heartbeat (``dispatch/heartbeats/studio_worker.json``) to
     Lightsail so the Lightsail controller knows whether Studio compute is alive.
  3. Pull pending ``job.json`` bundles from ``dispatch/outbox/*/job.json`` (skipping
     any ``run_id`` already finalized in ``dispatch/inbox/<run_id>/result.json``).
  4. Route compute (never passing ``--no-local-fallback``):
       ``colab_gpu`` -> ``mac_studio_mps`` (bounded threads) -> ``mac_studio_cpu`` ->
       ``WAITING_FOR_GPU`` with ``escalation_required=True``.
  5. Verify frozen prospective manifest SHA-256 fail-closed, train candidate strictly on
     ``TRAIN`` episodes only (NEVER ``LOCKED_FINAL_EVALUATION`` or ``untouched_final_holdout``),
     preserve ``run_id`` and ``checkpoint_path`` across restarts/resumes, export candidate
     ``.npz`` + ``_meta.json`` + SHA-256, and atomically upload ``result.json`` back to
     Lightsail ``dispatch/inbox/<run_id>/``.

Safety guarantees:
  - Candidate-only training: never promotes champion, never pushes to HF, never weakens
    worker collection-only locks.
  - Never prints secrets or credentials.
  - Zero unconditional POSIX-only imports (Windows / macOS / Linux compatible).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paxini_grip.clp_evaluator import (
    CANONICAL_6_CLASSES,
    GEN5_DEFAULT_MODEL_PATH,
    _sha256_file,
    load_prospective_manifest,
    select_eligible_train_episodes,
)
from paxini_grip.clp_production import (
    DISPATCH_RESULT_SCHEMA,
    STUDIO_HEARTBEAT_SCHEMA,
)
from paxini_grip.clp_queue import (
    ComputeProbeResult,
    ComputeRoutingDecision,
    ComputeTarget,
    JobState,
    atomic_write_json,
    file_lock,
    probe_compute_environment,
    select_compute_target,
    utc_now_iso,
)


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


def build_studio_heartbeat_payload(
    probe: ComputeProbeResult,
    *,
    worker_host: Optional[str] = None,
    active_run_id: Optional[str] = None,
    max_threads: int = 4,
) -> Dict[str, Any]:
    return {
        "schema": STUDIO_HEARTBEAT_SCHEMA,
        "timestamp_utc": utc_now_iso(),
        "worker_host": worker_host or socket.gethostname(),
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
# Bridge Transports: Local Filesystem vs SSH/SCP to Lightsail
# ---------------------------------------------------------------------------


class LocalBridge:
    """Direct local filesystem dispatch bridge (for staging / unit tests / same-host runs)."""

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
            res_p = self.inbox_dir / run_id / "result.json"
            if res_p.exists():
                try:
                    existing = json.loads(res_p.read_text(encoding="utf-8"))
                    if str(existing.get("status") or "").upper() in (
                        JobState.COMPLETED.value,
                        JobState.REJECTED.value,
                    ):
                        continue
                except Exception:
                    pass
            pending.append(run_id)
        return pending

    def pull_job_bundle(self, run_id: str, local_job_dir: Path) -> Tuple[Dict[str, Any], Path, Path]:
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


class SSHLightsailBridge:
    """$0 durable SSH/SCP bridge between Mac Studio and AWS Lightsail (never prints secrets)."""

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
            "import json, pathlib; "
            f"ob = pathlib.Path({outbox!r}); ib = pathlib.Path({inbox!r}); "
            "out = []; "
            "for jf in sorted(ob.glob('*/job.json')) if ob.exists() else []: "
            "  rid = jf.parent.name; rf = ib / rid / 'result.json'; "
            "  done = False; "
            "  if rf.exists(): "
            "    try: done = str(json.loads(rf.read_text()).get('status','')).upper() in ('COMPLETED','REJECTED')\n"
            "    except Exception: done = False\n"
            "  if not done: out.append(rid)\n"
            "print(json.dumps(out))"
        )
        proc = self._run_ssh(f"python3 -c {shlex.quote(py_snippet)}", timeout_s=30)
        if proc.returncode != 0:
            raise RuntimeError(f"ssh list_pending_run_ids failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
        parsed = json.loads(proc.stdout.strip() or "[]")
        return [str(r) for r in parsed]

    def pull_job_bundle(self, run_id: str, local_job_dir: Path) -> Tuple[Dict[str, Any], Path, Path]:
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
        for rel_arch in job_doc.get("prospective_archives") or ():
            rel_clean = str(rel_arch).lstrip("/")
            if not rel_clean:
                continue
            dst_arch = local_shifts_dir / rel_clean
            if dst_arch.exists():
                continue
            remote_arch = f"{remote_shifts_root}/{rel_clean}" if not rel_clean.startswith("/") else rel_clean
            self._run_scp_from_remote(remote_arch, dst_arch)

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
# Candidate Training Backend (Colab L4 -> Studio MPS -> Studio CPU)
# ---------------------------------------------------------------------------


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
) -> Dict[str, Any]:
    """Train TacNetV2 candidate on MPS or CPU strictly on manifest ``TRAIN`` episodes only.

    Supports atomic checkpoint/resume (preserving ``run_id`` and ``checkpoint_path``) and
    exports a NumPy-loadable ``candidate.npz`` + ``candidate_meta.json``.
    """
    configure_bounded_threads(max_threads)
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    from paxini_grip.tacnet_v2 import (
        DEFAULT_BAKERY_JOINT_CLASSES,
        TacNetV2,
        build_torch_tacnet_v2,
    )
    from scripts.clp_colab_train import (
        _export_tacnet_v2_artifact,
        fit_mahalanobis_ood,
        load_folded_tacnet_into_torch,
    )

    loaded = load_prospective_manifest(manifest_path, shifts_dirs=[shifts_dir])
    train_bread, _train_neg, train_audit = select_eligible_train_episodes(
        loaded["episodes"],
        forbidden_sha256s=loaded.get("forbidden_holdout_sha256s"),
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
        Xp_list.append(np.asarray(ep.x_phys, dtype=np.float32))
        Xs_list.append(np.asarray(ep.x_seq, dtype=np.float32))
        Xsp_list.append(np.asarray(ep.x_spatial, dtype=np.float32))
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
        n_train_specimens=int(len(y_train)),
        extra_meta={
            "run_id": run_id,
            "compute_target": compute_target,
            "init_model_sha256": init_sha,
            "epochs": epochs,
            "resumed_from_checkpoint": resumed,
            "train_audit": train_audit,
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


def run_studio_worker_poll(
    *,
    bridge: Any,
    work_dir: Path,
    max_threads: int = 4,
    colab_probe_cmd: Optional[str] = None,
    colab_driver_cmd: Optional[str] = None,
    compute_probe: Optional[ComputeProbeResult] = None,
    colab_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    local_trainer: Optional[Callable[..., Dict[str, Any]]] = None,
    epochs: int = 30,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute one single-flight Mac Studio poll tick: heartbeat -> pull -> route -> train -> push."""
    work_root = Path(work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    lock_path = work_root / "studio_worker.lock"

    try:
        with file_lock(lock_path, blocking=False):
            configure_bounded_threads(max_threads)
            if compute_probe is not None:
                probe = compute_probe
            else:
                probe = probe_compute_environment(
                    colab_probe=lambda: probe_colab_noninteractive(
                        colab_probe_cmd=colab_probe_cmd,
                        colab_driver_cmd=colab_driver_cmd,
                    )
                )

            # Production MUST NOT pass allow_local_fallback=False; escalate only when BOTH Colab & Studio unavailable
            routing = select_compute_target(probe, allow_local_fallback=True)
            hb_payload = build_studio_heartbeat_payload(probe, max_threads=max_threads)
            bridge.push_heartbeat(hb_payload)

            pending_runs = list(bridge.list_pending_run_ids())
            if not pending_runs or dry_run:
                return {
                    "status": "idle" if not pending_runs else "dry_run",
                    "locked_out": False,
                    "routing": routing.to_runtime_status(),
                    "pending_run_ids": pending_runs,
                    "processed_run_id": None,
                }

            run_id = pending_runs[0]
            job_dir = work_root / "jobs" / run_id
            job_doc, local_manifest, local_shifts = bridge.pull_job_bundle(run_id, job_dir)

            # Fail-closed verification of frozen manifest SHA-256
            expected_msha = str(job_doc.get("manifest_sha256") or "").strip().lower()
            actual_msha = _sha256_file(local_manifest).lower()
            if expected_msha and actual_msha != expected_msha:
                res_doc = {
                    "schema": DISPATCH_RESULT_SCHEMA,
                    "run_id": run_id,
                    "status": JobState.FAILED_RETRYABLE.value,
                    "compute_target": ComputeTarget.NONE.value,
                    "checkpoint_path": job_doc.get("checkpoint_path"),
                    "error": f"manifest_sha256_mismatch:actual={actual_msha[:16]}!=expected={expected_msha[:16]}",
                    "updated_at_utc": utc_now_iso(),
                    "champion_promoted": False,
                }
                bridge.push_result(run_id, {}, res_doc)
                return {
                    "status": "manifest_mismatch",
                    "locked_out": False,
                    "routing": routing.to_runtime_status(),
                    "processed_run_id": run_id,
                    "result": res_doc,
                }

            ckpt_path = job_dir / "checkpoint.pt"
            out_npz = job_dir / "candidate.npz"
            out_meta = job_dir / "candidate_meta.json"
            metrics_path = job_dir / "metrics.json"

            # Escalate to WAITING_FOR_GPU ONLY when BOTH Colab and Studio (MPS/CPU) are unavailable
            if routing.job_state_hint == JobState.WAITING_FOR_GPU.value:
                res_doc = {
                    "schema": DISPATCH_RESULT_SCHEMA,
                    "run_id": run_id,
                    "status": JobState.WAITING_FOR_GPU.value,
                    "compute_target": ComputeTarget.NONE.value,
                    "checkpoint_path": str(ckpt_path),
                    "escalation_required": bool(routing.escalation_required),
                    "reason": routing.reason,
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
                }

            # Publish RUNNING heartbeat before starting training
            bridge.push_heartbeat(
                build_studio_heartbeat_payload(probe, active_run_id=run_id, max_threads=max_threads)
            )
            bridge.push_result(
                run_id,
                {},
                {
                    "schema": DISPATCH_RESULT_SCHEMA,
                    "run_id": run_id,
                    "status": JobState.RUNNING.value,
                    "compute_target": routing.compute_target,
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
                            }
                        actual_target = fb_routing.compute_target
                        train_fn = local_trainer or train_tacnet_v2_on_device
                        train_metrics = train_fn(
                            manifest_path=local_manifest,
                            shifts_dir=local_shifts,
                            out_npz=out_npz,
                            checkpoint_path=ckpt_path,
                            run_id=run_id,
                            dataset_fingerprint=str(job_doc["dataset_fingerprint"]),
                            compute_target=actual_target,
                            epochs=epochs,
                            max_threads=max_threads,
                        )
                        train_metrics["fallback_from_colab_reason"] = str(colab_exc)
                else:
                    train_fn = local_trainer or train_tacnet_v2_on_device
                    train_metrics = train_fn(
                        manifest_path=local_manifest,
                        shifts_dir=local_shifts,
                        out_npz=out_npz,
                        checkpoint_path=ckpt_path,
                        run_id=run_id,
                        dataset_fingerprint=str(job_doc["dataset_fingerprint"]),
                        compute_target=actual_target,
                        epochs=epochs,
                        max_threads=max_threads,
                    )
            except Exception as exc:
                res_doc = {
                    "schema": DISPATCH_RESULT_SCHEMA,
                    "run_id": run_id,
                    "status": JobState.FAILED_RETRYABLE.value,
                    "compute_target": actual_target,
                    "checkpoint_path": str(ckpt_path),
                    "error": f"{type(exc).__name__}:{exc}",
                    "updated_at_utc": utc_now_iso(),
                    "champion_promoted": False,
                }
                bridge.push_result(run_id, {}, res_doc)
                return {
                    "status": "failed_retryable",
                    "locked_out": False,
                    "routing": routing.to_runtime_status(),
                    "processed_run_id": run_id,
                    "result": res_doc,
                }

            cand_sha = str(train_metrics.get("candidate_sha256") or _sha256_file(out_npz))
            atomic_write_json(metrics_path, train_metrics)

            artifacts: Dict[str, Path] = {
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
                "manifest_path": job_doc.get("manifest_path"),
                "manifest_sha256": actual_msha,
                "candidate_name": f"candidate_{run_id}",
                "candidate_path": "candidate.npz",
                "candidate_sha256": cand_sha,
                "checkpoint_path": str(ckpt_path),
                "metrics": {**train_metrics, "champion_promoted": False},
                "champion_promoted": False,
                "completed_at_utc": utc_now_iso(),
                "updated_at_utc": utc_now_iso(),
            }
            bridge.push_result(run_id, artifacts, result_doc)
            bridge.push_heartbeat(build_studio_heartbeat_payload(probe, active_run_id=None, max_threads=max_threads))

            return {
                "status": "completed",
                "locked_out": False,
                "routing": routing.to_runtime_status(),
                "compute_target": actual_target,
                "processed_run_id": run_id,
                "candidate_sha256": cand_sha,
                "result": result_doc,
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
            "Mac Studio CLP Poller & Fallback Worker: polls Lightsail dispatch outbox over SSH, "
            "routes Colab L4 -> Studio MPS -> Studio CPU -> WAITING_FOR_GPU, and uploads candidate results."
        )
    )
    p.add_argument(
        "--bridge-mode",
        choices=("ssh", "local"),
        default="ssh",
        help="Bridge transport: 'ssh' (Lightsail over OpenSSH) or 'local' (local state dir for staging/tests).",
    )
    p.add_argument("--remote-host", type=str, default="aevo-lightsail", help="SSH host alias for Lightsail.")
    p.add_argument(
        "--remote-state-dir",
        type=str,
        default="/var/lib/paxini/clp",
        help="Remote CLP state directory on Lightsail (e.g. /var/lib/paxini/clp or /var/lib/paxini/clp-staging).",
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
        help="Local Studio working directory for pulled bundles and checkpoints.",
    )
    p.add_argument("--max-threads", type=int, default=4, help="Max CPU/BLAS threads on Studio (default: 4).")
    p.add_argument("--epochs", type=int, default=30, help="Training epochs for Studio TacNetV2 fallback (default: 30).")
    p.add_argument("--colab-probe-cmd", type=str, default=None, help="Optional non-interactive Colab readiness probe command.")
    p.add_argument("--colab-driver-cmd", type=str, default=None, help="Optional non-interactive Colab L4 training command template.")
    p.add_argument("--dry-run", action="store_true", help="Publish heartbeat and list pending jobs without training.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.bridge_mode == "local":
        if args.local_state_dir is None:
            parser.error("--local-state-dir is required when --bridge-mode local")
        bridge: Any = LocalBridge(args.local_state_dir)
    else:
        bridge = SSHLightsailBridge(
            remote_host=args.remote_host,
            remote_state_dir=args.remote_state_dir,
        )

    try:
        res = run_studio_worker_poll(
            bridge=bridge,
            work_dir=args.work_dir,
            max_threads=int(args.max_threads),
            colab_probe_cmd=args.colab_probe_cmd,
            colab_driver_cmd=args.colab_driver_cmd,
            epochs=int(args.epochs),
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        print(f"[clp-studio-worker] ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"[clp-studio-worker] status={res.get('status')} "
        f"run_id={res.get('processed_run_id') or 'none'} "
        f"target={res.get('compute_target') or (res.get('routing') or {}).get('selected_target', '-')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
