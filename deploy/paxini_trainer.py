#!/usr/bin/env python3
"""Paxini Nightly Continuous Trainer Wrapper (invoked by paxini-trainer.timer).

Safety invariants:
- NEVER passes --force-promote.
- NEVER pushes models to public Hugging Face repos (case-insensitive blocklist + explicit opt-in flag).
- Honors PAXINI_PILOT_COLLECTION_ONLY=1 (passes --pilot-collection-only, disables HF push & promotion,
  and preserves production Gen-3 paper_bag_tacnet.npz untouched).
- Preserves the legacy 100-new-specimen trigger (PAXINI_NEW_SPECIMEN_TRIGGER) for legacy Gen-3
  product retraining while enabling scheduled task-scoped candidate training (freshness,
  product_identity, proofing_condition, texture_firmness) whenever the existing task data gates
  are satisfied and task data has changed (including first deployment with existing worker data).
- Runs under shared dataset.lock + trainer.lock from systemd and enforces subprocess timeout.
- Persists durable state in /var/lib/paxini/state/trainer_state.json & JSONL logs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from paxini_grip.hf_sync import CredentialRole, load_hf_token

PUBLIC_MODEL_PUSH_BLOCKLIST = {
    "yichulau/paxini-tacnet-91hz",
    "yichulau/paxini-paper-bag-tactile-91hz",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _has_valid_publish_token() -> bool:
    return load_hf_token(role=CredentialRole.MODEL_PUBLICATION, worker_context=False) is not None


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _ensure_prod_model_writable(model_path: Path) -> None:
    """Ensure production model & metadata are writable by service user (0640) before non-pilot training."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(model_path.parent, os.W_OK):
        raise PermissionError(f"Production model directory is not writable: {model_path.parent}")
    meta_path = model_path.with_name(f"{model_path.stem}_meta.json")
    for p in (model_path, meta_path):
        if p.exists():
            if not os.access(p, os.W_OK):
                st = p.stat()
                if st.st_uid == os.geteuid():
                    p.chmod(0o640)
            if not os.access(p, os.W_OK):
                raise PermissionError(f"Production model artifact is not writable: {p}")


def _format_task_gate_status(sync_state: Dict[str, Any]) -> str:
    gates = sync_state.get("task_data_gates") or {}
    if not isinstance(gates, dict) or not gates:
        return ""
    parts: List[str] = []
    for tname, g in gates.items():
        cn = (g.get("counts_needed") or {}) if isinstance(g, dict) else {}
        parts.append(f"{tname}={cn.get('summary') or g.get('status', 'UNKNOWN')}")
    return "; ".join(parts)


def run_scheduled_trainer(
    *,
    repo_dir: Optional[Path] = None,
    venv_python: Optional[Path] = None,
    var_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    specimen_trigger: Optional[int] = None,
    max_drop_pp: Optional[float] = None,
    epochs: Optional[int] = None,
    train_timeout_s: Optional[int] = None,
    pilot_collection_only: Optional[bool] = None,
    hf_push_enabled: Optional[bool] = None,
    private_model_repo: Optional[str] = None,
    worker_compatibility_confirmation_path: Optional[Path] = None,
) -> int:
    """Run one scheduled trainer check & invocation cycle against ``sync_state.json``."""
    rdir = Path(repo_dir) if repo_dir is not None else Path(os.environ.get("PAXINI_REPO_DIR", "/opt/paxini-grip"))
    vpy = (
        Path(venv_python)
        if venv_python is not None
        else Path(os.environ.get("PAXINI_VENV_DIR", "/opt/paxini-grip/.venv")) / "bin" / "python"
    )
    vdir = Path(var_dir) if var_dir is not None else Path(os.environ.get("PAXINI_VAR_DIR", "/var/lib/paxini"))
    ldir = Path(log_dir) if log_dir is not None else Path(os.environ.get("PAXINI_LOG_DIR", "/var/log/paxini"))

    state_dir = vdir / "state"
    sync_state_path = state_dir / "sync_state.json"
    trainer_state_path = state_dir / "trainer_state.json"
    trainer_log_path = ldir / "trainer.jsonl"

    prod_model_path = vdir / "models" / "production" / "paper_bag_tacnet.npz"
    task_models_root = vdir / "models"
    archive_dir = vdir / "archive"
    evo_log_path = vdir / "reports" / "evolution_log.json"
    factory_report_path = vdir / "reports" / "FACTORY_REPORT.md"
    task_report_path = vdir / "reports" / "TASK_CANDIDATES_REPORT.md"
    task_summary_path = vdir / "reports" / "task_training_summary.json"
    baseline_zip = vdir / "data" / "baseline" / "paper_bag_joint_391.zip"
    inbox_dir = vdir / "data" / "inbox"

    eff_trigger = (
        int(specimen_trigger)
        if specimen_trigger is not None
        else int(os.environ.get("PAXINI_NEW_SPECIMEN_TRIGGER", "100"))
    )
    eff_max_drop = (
        float(max_drop_pp)
        if max_drop_pp is not None
        else float(os.environ.get("PAXINI_MAX_DROP_PP", "1.0"))
    )
    eff_epochs = (
        int(epochs)
        if epochs is not None
        else int(os.environ.get("PAXINI_EPOCHS", "90"))
    )
    eff_timeout = (
        int(train_timeout_s)
        if train_timeout_s is not None
        else int(os.environ.get("PAXINI_TRAIN_TIMEOUT_S", "840"))
    )
    eff_pilot = (
        bool(pilot_collection_only)
        if pilot_collection_only is not None
        else os.environ.get("PAXINI_PILOT_COLLECTION_ONLY", "1").strip().lower() in ("1", "true", "yes")
    )
    eff_push = (
        bool(hf_push_enabled)
        if hf_push_enabled is not None
        else os.environ.get("PAXINI_HF_PUSH_ENABLED", "false").strip().lower() == "true"
    )
    eff_model_repo = (
        str(private_model_repo).strip()
        if private_model_repo is not None
        else os.environ.get("PAXINI_HF_MODEL_REPO", "").strip()
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    (vdir / "reports").mkdir(parents=True, exist_ok=True)
    task_models_root.mkdir(parents=True, exist_ok=True)

    now = _utc_now()
    sync_state = _load_json(sync_state_path)
    prev_state = _load_json(trainer_state_path)

    if not sync_state:
        msg = "sync_state.json missing; run paxini-data-sync first."
        new_state = {
            **prev_state,
            "schema": "paxini_trainer_state_v1",
            "last_checked_utc": now,
            "last_action": "skipped_no_sync_state",
            "last_status": "ok",
            "last_message": msg,
            "consecutive_failures": int(prev_state.get("consecutive_failures", 0)),
        }
        _atomic_write_json(trainer_state_path, new_state)
        _append_jsonl(
            trainer_log_path,
            {"utc": now, "event": "trainer", "action": "skipped_no_sync_state", "status": "ok"},
        )
        print(f"[trainer] {msg}")
        return 0

    dataset_hash = str(sync_state.get("dataset_hash") or "")
    dataset_changed = bool(sync_state.get("dataset_changed", False))
    new_specimens = int(sync_state.get("new_unique_specimens_since_last_train", 0))
    legacy_trigger_ready = bool(
        dataset_changed and sync_state.get("retrain_trigger_ready", False) and new_specimens >= eff_trigger
    )

    task_dataset_hash = str(sync_state.get("task_dataset_hash") or dataset_hash)
    task_dataset_changed = bool(sync_state.get("task_dataset_changed", False))
    task_ready_tasks = list(sync_state.get("task_ready_tasks") or [])
    task_trigger_ready = bool(sync_state.get("task_retrain_trigger_ready", False))

    if not legacy_trigger_ready and not task_trigger_ready:
        gate_info = _format_task_gate_status(sync_state)
        if not dataset_changed and not task_dataset_changed:
            action = "skipped_unchanged"
            reason = f"Dataset unchanged (legacy={dataset_hash[:12]}, task={task_dataset_hash[:12]}); skipping retrain."
        else:
            action = "skipped_below_specimen_threshold"
            reason = (
                f"Below triggers: legacy={new_specimens}/{eff_trigger}, task_ready={task_ready_tasks}"
                + (f" ({gate_info})" if gate_info else "")
                + "; skipping retrain."
            )
        new_state = {
            **prev_state,
            "schema": "paxini_trainer_state_v1",
            "last_checked_utc": now,
            "last_action": action,
            "last_status": "ok",
            "last_message": reason,
            "last_seen_dataset_hash": dataset_hash,
            "last_seen_task_dataset_hash": task_dataset_hash,
            "new_specimens_pending": new_specimens,
            "task_data_gates": sync_state.get("task_data_gates", {}),
            "consecutive_failures": 0,
            "active_prod_model": str(prod_model_path),
            "active_prod_sha256": _sha256_file(prod_model_path) if prod_model_path.exists() else "",
        }
        _atomic_write_json(trainer_state_path, new_state)
        _append_jsonl(
            trainer_log_path,
            {
                "utc": now,
                "event": "trainer",
                "action": action,
                "status": "ok",
                "dataset_hash_short": dataset_hash[:12],
                "task_dataset_hash_short": task_dataset_hash[:12],
                "new_specimens": new_specimens,
                "trigger_threshold": eff_trigger,
                "task_ready_tasks": task_ready_tasks,
            },
        )
        print(f"[trainer] {reason}")
        return 0

    tasks_only = bool(task_trigger_ready and not legacy_trigger_ready)
    if (not eff_pilot) and (not tasks_only):
        _ensure_prod_model_writable(prod_model_path)

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    cand_dir = vdir / "models" / "candidates" / run_id
    cand_dir.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        str(vpy),
        str(rdir / "scripts" / "continuous_train.py"),
        "--prod-model", str(prod_model_path),
        "--state-dir", str(state_dir),
        "--inbox-dir", str(inbox_dir),
        "--archive-dir", str(archive_dir),
        "--evolution-log", str(evo_log_path),
        "--report-md", str(factory_report_path),
        "--task-models-root", str(task_models_root),
        "--task-report-md", str(task_report_path),
        "--task-summary-json", str(task_summary_path),
        "--max-drop-pp", str(eff_max_drop),
        "--epochs", str(eff_epochs),
    ]
    if baseline_zip.exists():
        cmd.extend(["--seed-bundle", str(baseline_zip)])
    if eff_pilot:
        cmd.append("--pilot-collection-only")
    if tasks_only:
        cmd.append("--tasks-only")
    if worker_compatibility_confirmation_path is not None:
        cmd.extend(["--worker-compatibility-confirmation", str(worker_compatibility_confirmation_path)])

    # Hard guardrail: NEVER push in collection-only pilot mode, NEVER push to public repos
    can_push_hf = (
        (not eff_pilot)
        and (not tasks_only)
        and eff_push
        and _has_valid_publish_token()
        and bool(eff_model_repo)
        and eff_model_repo.lower() not in PUBLIC_MODEL_PUSH_BLOCKLIST
    )
    if can_push_hf:
        cmd.append("--push-hf")

    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = f"{rdir}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else str(rdir)
    if eff_pilot:
        sub_env["PAXINI_PILOT_COLLECTION_ONLY"] = "1"
        sub_env["PAXINI_ALLOW_AUTO_PROMOTE"] = "0"

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(rdir),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.monotonic() - t0, 2)
        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        (cand_dir / "train_stdout.log").write_text(
            out_txt + "\n" + err_txt + f"\n[TIMEOUT after {eff_timeout}s]\n",
            encoding="utf-8",
        )
        failures = int(prev_state.get("consecutive_failures", 0)) + 1
        err_state = {
            **prev_state,
            "schema": "paxini_trainer_state_v1",
            "last_checked_utc": now,
            "last_run_id": run_id,
            "last_action": "train_timeout",
            "last_status": "error",
            "last_exit_code": 124,
            "last_duration_s": elapsed_s,
            "consecutive_failures": failures,
        }
        _atomic_write_json(trainer_state_path, err_state)
        _append_jsonl(
            trainer_log_path,
            {
                "utc": now,
                "event": "trainer",
                "run_id": run_id,
                "action": "train_timeout",
                "status": "error",
                "timeout_s": eff_timeout,
                "duration_s": elapsed_s,
            },
        )
        print(f"[trainer] TIMED OUT after {eff_timeout}s; log={cand_dir / 'train_stdout.log'}", file=sys.stderr)
        return 124

    elapsed_s = round(time.monotonic() - t0, 2)
    (cand_dir / "train_stdout.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    if proc.returncode != 0:
        failures = int(prev_state.get("consecutive_failures", 0)) + 1
        err_state = {
            **prev_state,
            "schema": "paxini_trainer_state_v1",
            "last_checked_utc": now,
            "last_run_id": run_id,
            "last_action": "train_failed",
            "last_status": "error",
            "last_exit_code": proc.returncode,
            "last_duration_s": elapsed_s,
            "consecutive_failures": failures,
        }
        _atomic_write_json(trainer_state_path, err_state)
        _append_jsonl(
            trainer_log_path,
            {
                "utc": now,
                "event": "trainer",
                "run_id": run_id,
                "action": "train_failed",
                "status": "error",
                "exit_code": proc.returncode,
                "duration_s": elapsed_s,
            },
        )
        print(f"[trainer] FAILED rc={proc.returncode} in {elapsed_s}s; log={cand_dir / 'train_stdout.log'}", file=sys.stderr)
        return proc.returncode

    evo_entries: List[Dict[str, Any]] = []
    if evo_log_path.exists():
        try:
            evo_entries = json.loads(evo_log_path.read_text(encoding="utf-8"))
        except Exception:
            evo_entries = []
    latest_evo = evo_entries[-1] if evo_entries else {}

    task_summary = _load_json(task_summary_path)
    task_results = task_summary.get("task_results", {}) if isinstance(task_summary, dict) else {}

    if tasks_only:
        any_task_trained = any(
            isinstance(v, dict) and bool(v.get("artifact_path")) for v in task_results.values()
        )
        last_action = "trained_task_candidates" if any_task_trained else "task_insufficient_data"
    else:
        last_action = "trained_promoted" if latest_evo.get("promoted") else "trained_held"

    report_obj = {
        "run_id": run_id,
        "utc": now,
        "duration_s": elapsed_s,
        "tasks_only": tasks_only,
        "pilot_collection_only": eff_pilot,
        "dataset_hash": dataset_hash,
        "task_dataset_hash": task_dataset_hash,
        "push_hf_enabled": can_push_hf,
        "force_promote": False,
        "latest_evolution_entry": latest_evo if not tasks_only else None,
        "task_results": task_results,
        "task_report_path": str(task_report_path),
        "task_summary_path": str(task_summary_path),
        "active_prod_sha256": _sha256_file(prod_model_path) if prod_model_path.exists() else "",
    }
    report_path = vdir / "reports" / f"train_{run_id}.json"
    _atomic_write_json(report_path, report_obj)

    ok_state = {
        **prev_state,
        "schema": "paxini_trainer_state_v1",
        "last_checked_utc": now,
        "last_trained_utc": now if not tasks_only else prev_state.get("last_trained_utc"),
        "last_task_trained_utc": now,
        "last_run_id": run_id,
        "last_action": last_action,
        "last_status": "ok",
        "last_exit_code": 0,
        "last_duration_s": elapsed_s,
        "last_trained_dataset_hash": dataset_hash if not tasks_only else str(prev_state.get("last_trained_dataset_hash") or ""),
        "last_trained_specimens": sync_state.get("all_specimens", []) if not tasks_only else list(prev_state.get("last_trained_specimens", [])),
        "last_task_trained_dataset_hash": task_dataset_hash,
        "consecutive_failures": 0,
        "latest_gate_result": latest_evo if not tasks_only else prev_state.get("latest_gate_result"),
        "latest_task_results": {
            k: {
                "status": v.get("status"),
                "promoted": bool(v.get("promoted", False)),
                "generation": v.get("generation"),
                "artifact_path": v.get("artifact_path"),
                "accuracy": (v.get("candidate_metrics") or {}).get("accuracy"),
                "macro_f1": (v.get("candidate_metrics") or {}).get("macro_f1"),
            }
            for k, v in task_results.items()
            if isinstance(v, dict)
        },
        "active_prod_model": str(prod_model_path),
        "active_prod_sha256": report_obj["active_prod_sha256"],
        "last_report_path": str(report_path),
        "task_report_path": str(task_report_path),
        "task_summary_path": str(task_summary_path),
    }
    _atomic_write_json(trainer_state_path, ok_state)
    _append_jsonl(
        trainer_log_path,
        {
            "utc": now,
            "event": "trainer",
            "run_id": run_id,
            "action": last_action,
            "status": "ok",
            "tasks_only": tasks_only,
            "pilot_collection_only": eff_pilot,
            "duration_s": elapsed_s,
            "promoted": bool(latest_evo.get("promoted", False)) if not tasks_only else False,
            "candidate_accuracy": latest_evo.get("candidate_accuracy") if not tasks_only else None,
            "candidate_macro_f1": latest_evo.get("candidate_macro_f1") if not tasks_only else None,
            "task_statuses": {k: v.get("status") for k, v in task_results.items() if isinstance(v, dict)},
        },
    )
    print(f"[trainer] Completed {run_id} in {elapsed_s}s: {last_action}")
    return 0


def main() -> int:
    return run_scheduled_trainer()


if __name__ == "__main__":
    raise SystemExit(main())
