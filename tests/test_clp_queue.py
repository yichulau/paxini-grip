"""Comprehensive tests for Workstream D durable CLP queue, auto-fallback compute routing,
deterministic trigger gating, crash/disconnect recovery, cross-session continuation,
staging isolation, worker protection guards, and YC §11-12 dashboard.json schema.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import errno
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
import zipfile

import pytest

import paxini_grip.clp_queue as clp_queue_mod
from paxini_grip.clp_queue import (
    CLP_DASHBOARD_SCHEMA,
    CLP_QUEUE_SCHEMA,
    VALID_JOB_STATES,
    CLPQueue,
    ComputeProbeResult,
    ComputeTarget,
    EligibleSpecimenRecord,
    JobState,
    TriggerConfig,
    compute_dataset_fingerprint,
    evaluate_training_trigger,
    file_lock,
    probe_compute_environment,
    select_compute_target,
    validate_hf_revision,
    write_dashboard_atomic,
)
from scripts.clp_loop import (
    _split_command_argv,
    build_candidate_trainer_env,
    main as clp_loop_main,
    resolve_and_freeze_hf_revision,
    resolve_staging_paths,
    run_clp_tick,
    scan_shifts_dir,
    validate_trainer_command,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_SHA = "f5e872b406ffda029930e7fd7c828658adadd386"
VALID_SHA_2 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def _make_specimens(
    n: int = 36,
    *,
    classes: tuple[str, ...] = (
        "croissant|verified_fresh",
        "croissant|verified_stale",
        "soft_bun|verified_fresh",
        "soft_bun|verified_stale",
    ),
    domains: tuple[str, ...] = ("bakery_a", "bakery_b"),
    start_idx: int = 0,
    dev_val_every: int = 5,
    provenance: str = "original_physical",
) -> list[EligibleSpecimenRecord]:
    out: list[EligibleSpecimenRecord] = []
    for i in range(start_idx, start_idx + n):
        cls = classes[i % len(classes)]
        dom = domains[i % len(domains)]
        split = "dev_val" if (dev_val_every > 0 and (i % dev_val_every == 0)) else "train"
        out.append(
            EligibleSpecimenRecord(
                specimen_id=f"spec_{i:04d}",
                class_label=cls,
                domain=dom,
                content_hashes=(f"{i:064x}",),
                split=split,
                provenance=provenance,
            )
        )
    return out


def _write_shift_zip(
    zip_path: Path,
    episodes: list[dict],
    *,
    uploaded_at: str = "2027-01-01T00:00:00Z",
    manifest_rel: str = "shift_01/manifest.json",
    manifest_extra: dict | None = None,
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "paxini_shift_manifest_v2",
        "uploaded_at": uploaded_at,
        "episodes": episodes,
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(manifest_rel, json.dumps(manifest, indent=2))
    return zip_path


# ---------------------------------------------------------------------------
# 1. Trigger Gating & Duplicate Suppression
# ---------------------------------------------------------------------------


def test_trigger_passes_when_all_gates_satisfied():
    # 38 specimens with dev_val_every=5 -> 30 train + 8 dev_val
    specimens = _make_specimens(38)
    ev = evaluate_training_trigger(specimens, integrity_failures=0)
    assert ev.should_trigger is True
    assert ev.reasons == ()
    assert ev.new_eligible_specimens == 30
    assert ev.total_eligible_specimens == 38
    assert len(ev.train_specimen_ids) == 30
    assert len(ev.dev_val_specimen_ids) == 8
    assert set(ev.train_specimen_ids).isdisjoint(set(ev.dev_val_specimen_ids))
    assert len(ev.class_counts) == 4
    assert len(ev.domain_counts) == 2
    assert ev.dev_val_specimens == 8
    assert ev.integrity_failures == 0
    assert ev.duplicate_fingerprint is False
    assert len(ev.dataset_fingerprint) == 64


def test_trigger_blocks_below_min_specimens_and_respects_staging_threshold():
    # 16 specimens with dev_val_every=3 -> 10 train + 6 dev_val
    specimens = _make_specimens(16, dev_val_every=3)
    ev_prod = evaluate_training_trigger(specimens)
    assert ev_prod.should_trigger is False
    assert any("insufficient_new_specimens:10<30" in r for r in ev_prod.reasons)

    # Staging threshold can be lowered cleanly
    ev_stg = evaluate_training_trigger(
        specimens,
        config=TriggerConfig(min_new_specimens=10, min_classes=2, min_domains=2, min_dev_val_specimens=4),
    )
    assert ev_stg.should_trigger is True


def test_trigger_blocks_on_class_domain_devval_and_integrity_failures():
    # Single class -> blocked
    one_class = _make_specimens(32, classes=("croissant|verified_fresh",))
    ev_cls = evaluate_training_trigger(one_class)
    assert ev_cls.should_trigger is False
    assert any("insufficient_class_coverage" in r for r in ev_cls.reasons)

    # Single domain -> blocked
    one_domain = _make_specimens(32, domains=("bakery_only",))
    ev_dom = evaluate_training_trigger(one_domain)
    assert ev_dom.should_trigger is False
    assert any("insufficient_domain_coverage" in r for r in ev_dom.reasons)

    # Insufficient dev-val specimens -> blocked
    no_devval = _make_specimens(32, dev_val_every=0)
    ev_dv = evaluate_training_trigger(no_devval, dev_val_specimens=2)
    assert ev_dv.should_trigger is False
    assert any("insufficient_dev_val_specimens:2<6" in r for r in ev_dv.reasons)

    # Integrity failures -> blocked
    valid = _make_specimens(32)
    ev_int = evaluate_training_trigger(valid, integrity_failures=1)
    assert ev_int.should_trigger is False
    assert any("integrity_failures:1" in r for r in ev_int.reasons)

    # Non-physical synthetic provenance records are excluded
    synth = _make_specimens(32, provenance="synthetic")
    ev_syn = evaluate_training_trigger(synth)
    assert ev_syn.should_trigger is False
    assert ev_syn.total_eligible_specimens == 0


def test_duplicate_fingerprint_invariant_to_duplicates_order_and_timestamps(tmp_path):
    base_eps = [
        {
            "physical_specimen_id": f"loaf_{i:03d}",
            "product_identity": "croissant" if i % 2 == 0 else "soft_bun",
            "freshness": "verified_fresh" if (i // 2) % 2 == 0 else "verified_stale",
            "bakery_id": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 1:064x}",
            "split_tag": "dev_val" if i % 5 == 0 else "train",
            "source_provenance": "original_physical",
            "uploaded_at": "2027-01-01T01:00:00Z",
        }
        for i in range(32)
    ]

    shifts_a = tmp_path / "shifts_a"
    _write_shift_zip(shifts_a / "shift_001.zip", base_eps, uploaded_at="2027-01-01T01:00:00Z")

    # Duplicate archive with reversed episodes, different filename, and different timestamps
    shifts_b = tmp_path / "shifts_b"
    ep_copy = [
        {**ep, "uploaded_at": "2027-01-02T09:30:00Z", "extra_sync_ts": 999999}
        for ep in reversed(base_eps)
    ]
    _write_shift_zip(shifts_b / "shift_001.zip", base_eps, uploaded_at="2027-01-01T01:00:00Z")
    _write_shift_zip(
        shifts_b / "shift_001_reupload.zip",
        ep_copy,
        uploaded_at="2027-01-02T09:30:00Z",
        manifest_rel="reupload/manifest.json",
    )

    recs_a, fails_a = scan_shifts_dir(shifts_a)
    recs_b, fails_b = scan_shifts_dir(shifts_b)
    assert fails_a == 0 and fails_b == 0

    fp_a = compute_dataset_fingerprint(recs_a)
    fp_b = compute_dataset_fingerprint(recs_b)
    assert fp_a == fp_b

    # Trigger evaluator suppresses duplicate fingerprint
    ev_dup = evaluate_training_trigger(recs_b, known_fingerprints={fp_a})
    assert ev_dup.should_trigger is False
    assert ev_dup.duplicate_fingerprint is True
    assert any("duplicate_dataset_fingerprint" in r for r in ev_dup.reasons)

    # Queue enqueue also deduplicates atomically
    q = CLPQueue(tmp_path / "state")
    j1, created1 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint=fp_a,
        new_eligible_specimens=32,
        compute_target=ComputeTarget.MAC_STUDIO_MPS.value,
    )
    j2, created2 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint=fp_b,
        new_eligible_specimens=32,
        compute_target=ComputeTarget.MAC_STUDIO_MPS.value,
    )
    assert created1 is True
    assert created2 is False
    assert j2.run_id == j1.run_id
    assert len(q.list_jobs()) == 1


# ---------------------------------------------------------------------------
# 2. Auto-Fallback Compute Routing
# ---------------------------------------------------------------------------


def test_auto_fallback_routing_colab_to_mps_to_cpu_to_waiting_for_gpu():
    # Step 1: Colab GPU available -> colab_gpu
    p_colab = ComputeProbeResult(
        colab_available=True,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=16,
        available_ram_gb=32.0,
    )
    d1 = select_compute_target(p_colab)
    assert d1.compute_target == ComputeTarget.COLAB_GPU.value
    assert d1.job_state_hint == JobState.RUNNING.value
    assert d1.escalation_required is False

    # Step 2: Colab unavailable, MPS available & load ok -> mac_studio_mps
    p_mps = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=4.8,
        cpu_count=16,
        available_ram_gb=24.0,
    )
    d2 = select_compute_target(p_mps)
    assert d2.compute_target == ComputeTarget.MAC_STUDIO_MPS.value
    assert d2.job_state_hint == JobState.RUNNING.value
    assert d2.escalation_required is False

    # Step 3: Colab & MPS unavailable, CPU + torch & load ok -> mac_studio_cpu
    p_cpu = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=False,
        cpu_available=True,
        load_avg_1m=3.2,
        cpu_count=16,
        available_ram_gb=16.0,
    )
    d3 = select_compute_target(p_cpu)
    assert d3.compute_target == ComputeTarget.MAC_STUDIO_CPU.value
    assert d3.job_state_hint == JobState.RUNNING.value
    assert d3.escalation_required is False

    # Step 4: Colab unavailable & Mac Studio overloaded -> WAITING_FOR_GPU + escalation
    p_overloaded = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=15.5,
        cpu_count=16,
        available_ram_gb=16.0,
    )
    d4 = select_compute_target(p_overloaded)
    assert d4.compute_target == ComputeTarget.NONE.value
    assert d4.job_state_hint == JobState.WAITING_FOR_GPU.value
    assert d4.escalation_required is True
    assert "colab_gpu_unavailable" in d4.reason

    # Step 5: Low RAM or missing torch -> WAITING_FOR_GPU + escalation
    p_notorch = ComputeProbeResult(
        colab_available=False,
        torch_available=False,
        mps_available=False,
        cpu_available=True,
        load_avg_1m=0.5,
        cpu_count=16,
        available_ram_gb=16.0,
    )
    d5 = select_compute_target(p_notorch)
    assert d5.job_state_hint == JobState.WAITING_FOR_GPU.value
    assert d5.escalation_required is True
    assert "torch_unavailable" in d5.reason


# ---------------------------------------------------------------------------
# 3. Deterministic Crash / Disconnect Recovery
# ---------------------------------------------------------------------------


def test_crash_and_disconnect_recovery_preserves_run_id_and_checkpoint(tmp_path):
    q = CLPQueue(tmp_path / "state")
    ckpt_colab = str(tmp_path / "state" / "candidates" / "run_colab_1" / "checkpoint.pt")
    ckpt_local = str(tmp_path / "state" / "candidates" / "run_local_1" / "checkpoint.pt")

    # Simulate stale RUNNING colab job (disconnected 1 hour ago)
    j_colab, _ = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="a" * 64,
        new_eligible_specimens=35,
        compute_target=ComputeTarget.COLAB_GPU.value,
        initial_state=JobState.RUNNING.value,
        checkpoint_path=ckpt_colab,
        run_id="run_colab_1",
    )
    # Simulate crashed local MPS job (dead PID)
    j_local, _ = q.enqueue(
        hf_revision=VALID_SHA_2,
        dataset_fingerprint="b" * 64,
        new_eligible_specimens=40,
        compute_target=ComputeTarget.MAC_STUDIO_MPS.value,
        initial_state=JobState.RUNNING.value,
        checkpoint_path=ckpt_local,
        run_id="run_local_1",
    )
    # Simulate healthy active RUNNING job (current PID, recent heartbeat)
    j_live, _ = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="c" * 64,
        new_eligible_specimens=31,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
        initial_state=JobState.RUNNING.value,
        checkpoint_path=str(tmp_path / "live_ckpt.pt"),
        run_id="run_live_1",
    )

    now = datetime.now(timezone.utc)
    stale_iso = (now - timedelta(hours=2)).isoformat(timespec="seconds")
    fresh_iso = now.isoformat(timespec="seconds")

    # Inject heartbeats & PIDs into persisted queue file
    doc = q.load_document()
    for raw in doc["jobs"]:
        if raw["run_id"] == j_colab.run_id:
            raw["heartbeat_at"] = stale_iso
            raw["updated_at"] = stale_iso
        elif raw["run_id"] == j_local.run_id:
            raw["heartbeat_at"] = fresh_iso
            raw["worker_pid"] = 99999999  # guaranteed dead PID
        elif raw["run_id"] == j_live.run_id:
            raw["heartbeat_at"] = fresh_iso
            raw["worker_pid"] = os.getpid()
    q._write_unlocked(doc)

    local_ready_decision = select_compute_target(
        ComputeProbeResult(
            colab_available=False,
            torch_available=True,
            mps_available=True,
            cpu_available=True,
            load_avg_1m=2.0,
            cpu_count=16,
            available_ram_gb=24.0,
        )
    )
    recovered = q.recover_stale_jobs(
        stale_timeout_s=1800.0,
        now=now,
        check_pid=True,
        compute_decision=local_ready_decision,
    )
    rec_by_id = {j.run_id: j for j in recovered}
    assert set(rec_by_id.keys()) == {"run_colab_1", "run_local_1"}

    # Colab disconnect -> WAITING_FOR_GPU, preserving run_id and checkpoint_path
    assert rec_by_id["run_colab_1"].state == JobState.WAITING_FOR_GPU.value
    assert rec_by_id["run_colab_1"].checkpoint_path == ckpt_colab
    assert rec_by_id["run_colab_1"].retry_count == 1
    assert "stale_heartbeat" in (rec_by_id["run_colab_1"].last_error or "")

    # Local dead PID -> PENDING, preserving run_id and checkpoint_path
    assert rec_by_id["run_local_1"].state == JobState.PENDING.value
    assert rec_by_id["run_local_1"].checkpoint_path == ckpt_local
    assert rec_by_id["run_local_1"].retry_count == 1
    assert "dead_worker_pid" in (rec_by_id["run_local_1"].last_error or "")

    # Live job untouched
    live_after = q.get_job("run_live_1")
    assert live_after is not None and live_after.state == JobState.RUNNING.value


# ---------------------------------------------------------------------------
# 4. Cross-Session Continuation & Retries
# ---------------------------------------------------------------------------


def test_cross_session_continuation_waiting_for_gpu_to_mps_completion_and_dedup(tmp_path):
    shifts_dir = tmp_path / "shifts"
    state_dir = tmp_path / "clp_state"
    dash_path = state_dir / "dashboard.json"

    # 38 episodes with i % 5 == 0 as dev_val -> 30 train + 8 dev_val
    episodes = [
        {
            "physical_specimen_id": f"spec_{i:03d}",
            "product_identity": "croissant" if i % 2 == 0 else "soft_bun",
            "freshness": "verified_fresh" if (i // 2) % 2 == 0 else "verified_stale",
            "bakery_id": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 10:064x}",
            "split_tag": "dev_val" if i % 5 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(38)
    ]
    _write_shift_zip(shifts_dir / "shift_01.zip", episodes)

    # Session 1: All compute unavailable -> parks in WAITING_FOR_GPU with escalation
    no_compute = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=15.0,
        cpu_count=16,
        available_ram_gb=1.0,
    )
    res1 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        dashboard_out=dash_path,
        hf_revision=VALID_SHA,
        compute_probe=no_compute,
        trainer_runner=lambda job, sdir, shdir: (0, {"joint_6class_acc": 0.91}, ""),
    )
    assert res1["enqueued_new"] is True
    run_id = res1["enqueued_run_id"]
    assert run_id is not None
    assert res1["executed_run_id"] is None

    # Verify persisted state across sessions
    q_reload = CLPQueue(state_dir)
    job_s1 = q_reload.get_job(run_id)
    assert job_s1 is not None
    assert job_s1.state == JobState.WAITING_FOR_GPU.value
    assert job_s1.escalation_required is True
    assert job_s1.checkpoint_path is not None
    saved_ckpt = job_s1.checkpoint_path
    assert res1["dashboard"]["health"]["status"] == "waiting_for_gpu"
    assert res1["dashboard"]["health"]["escalation_required"] is True

    # Session 2: Mac Studio MPS becomes healthy -> resumes exact same run_id & checkpoint_path!
    mps_ready = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=True,
        cpu_available=True,
        load_avg_1m=3.0,
        cpu_count=16,
        available_ram_gb=24.0,
    )
    seen_calls: list[tuple[str, str, str]] = []

    def _runner(job, sdir, shdir):
        seen_calls.append((job.run_id, job.compute_target, job.checkpoint_path or ""))
        Path(job.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        Path(job.checkpoint_path).write_text("ckpt_v1", encoding="utf-8")
        return 0, {"joint_6class_acc": 0.925, "joint_6class_macro_f1": 0.918, "champion_promoted": False}, ""

    res2 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        dashboard_out=dash_path,
        hf_revision=VALID_SHA,
        compute_probe=mps_ready,
        trainer_runner=_runner,
    )
    assert len(seen_calls) == 1
    assert seen_calls[0] == (run_id, ComputeTarget.MAC_STUDIO_MPS.value, saved_ckpt)
    assert res2["executed_run_id"] == run_id
    assert res2["executed_state"] == JobState.COMPLETED.value

    job_s2 = CLPQueue(state_dir).get_job(run_id)
    assert job_s2 is not None
    assert job_s2.state == JobState.COMPLETED.value
    assert job_s2.metrics_summary["joint_6class_acc"] == 0.925
    assert len(CLPQueue(state_dir).trained_specimen_ids()) == 30

    # Session 3: Re-uploading identical shift with new timestamp must NOT trigger retraining
    _write_shift_zip(
        shifts_dir / "shift_01_duplicate.zip",
        episodes,
        uploaded_at="2027-01-05T12:00:00Z",
        manifest_rel="dup/manifest.json",
    )
    res3 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        dashboard_out=dash_path,
        hf_revision=VALID_SHA,
        compute_probe=mps_ready,
        trainer_runner=_runner,
    )
    assert res3["trigger"]["should_trigger"] is False
    assert res3["trigger"]["duplicate_fingerprint"] is True
    assert res3["enqueued_run_id"] is None
    assert res3["executed_run_id"] is None
    assert len(seen_calls) == 1


def test_retry_exhaustion_transitions_failed_retryable_to_rejected(tmp_path):
    shifts_dir = tmp_path / "shifts"
    state_dir = tmp_path / "state"
    episodes = [
        {
            "physical_specimen_id": f"r_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "d1" if i % 2 == 0 else "d2",
            "raw_tactile_sha256": f"{i + 100:064x}",
            "split": "dev_val" if i % 4 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(12)
    ]
    _write_shift_zip(shifts_dir / "s.zip", episodes)
    probe = ComputeProbeResult(
        colab_available=False,
        torch_available=True,
        mps_available=False,
        cpu_available=True,
        load_avg_1m=1.0,
        cpu_count=8,
        available_ram_gb=16.0,
    )
    tcfg = TriggerConfig(min_new_specimens=8, min_classes=2, min_domains=2, min_dev_val_specimens=2)

    # First failure -> FAILED_RETRYABLE (retry_count=1 < max_retries=2)
    r1 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=tcfg,
        max_retries=2,
        compute_probe=probe,
        trainer_runner=lambda job, s, sh: (1, {}, "oom_transient"),
    )
    assert r1["executed_state"] == JobState.FAILED_RETRYABLE.value
    run_id = r1["executed_run_id"]

    # Second failure -> REJECTED (retry_count=2 == max_retries=2)
    r2 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=tcfg,
        max_retries=2,
        compute_probe=probe,
        trainer_runner=lambda job, s, sh: (1, {}, "oom_persistent"),
    )
    assert r2["executed_run_id"] == run_id
    assert r2["executed_state"] == JobState.REJECTED.value


# ---------------------------------------------------------------------------
# 5. HF Revision Pinning, Staging Isolation & Worker Protection Guards
# ---------------------------------------------------------------------------


def test_hf_revision_pinning_rejects_main_and_mutable_refs(tmp_path):
    for bad in ("main", "MAIN", "master", "HEAD", "latest", "abc1234", "z" * 40, ""):
        with pytest.raises(ValueError):
            validate_hf_revision(bad)

    assert validate_hf_revision(VALID_SHA.upper()) == VALID_SHA

    # Resolves from sync_state.json when omitted
    sync_state = tmp_path / "sync_state.json"
    sync_state.write_text(json.dumps({"hf_dataset_revision": VALID_SHA_2}), encoding="utf-8")
    assert resolve_and_freeze_hf_revision(None, sync_state_path=sync_state) == VALID_SHA_2

    # CLI rejects --hf-revision main with non-zero exit
    rc = clp_loop_main(
        [
            "--state-dir",
            str(tmp_path / "st"),
            "--shifts-dir",
            str(tmp_path / "sh"),
            "--hf-revision",
            "main",
            "--dry-run",
        ]
    )
    assert rc == 2


def test_staging_isolation_and_worker_protection_guardrails(tmp_path):
    prod_state = tmp_path / "prod_state"
    eff_state, eff_dash = resolve_staging_paths(state_dir=prod_state, dashboard_out=None, staging=True)
    assert eff_state == (prod_state / "staging").resolve()
    assert eff_dash == (prod_state / "staging" / "dashboard.json").resolve()

    # Refuses writing staging dashboard into production /var/lib/paxini path
    with pytest.raises(ValueError, match="non-staging production path"):
        resolve_staging_paths(
            state_dir=Path("/var/lib/paxini/clp"),
            dashboard_out=Path("/var/lib/paxini/clp/dashboard.json"),
            staging=True,
        )

    # Rejects dangerous promotion/push/protection-bypass tokens in --trainer-cmd
    for bad_cmd in (
        "python scripts/continuous_train.py --force-promote",
        "python scripts/continuous_train.py --push-hf",
        "PAXINI_PILOT_COLLECTION_ONLY=0 python train.py",
        "PAXINI_ALLOW_AUTO_PROMOTE=1 python train.py",
    ):
        with pytest.raises(ValueError, match="Forbidden token"):
            validate_trainer_command(bad_cmd)

    # Subprocess env preserves PAXINI_PILOT_COLLECTION_ONLY=1 and enforces candidate-only vars
    q = CLPQueue(tmp_path / "st", staging=True)
    job, _ = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="d" * 64,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
    )
    env = build_candidate_trainer_env(
        job,
        output_dir=tmp_path / "out",
        metrics_out=tmp_path / "out" / "metrics.json",
        shifts_dir=tmp_path / "sh",
        state_dir=tmp_path / "st",
        base_env={"PAXINI_PILOT_COLLECTION_ONLY": "1", "PATH": "/usr/bin"},
    )
    assert env["PAXINI_PILOT_COLLECTION_ONLY"] == "1"
    assert env["PAXINI_ALLOW_AUTO_PROMOTE"] == "0"
    assert env["PAXINI_CLP_CANDIDATE_ONLY"] == "1"
    assert env["PAXINI_CLP_CANDIDATE_TRAINING_AUTHORIZED"] == "1"
    assert env["PAXINI_CLP_STAGING"] == "1"


# ---------------------------------------------------------------------------
# 6. YC §11-12 dashboard.json Schema & Atomic Write + End-to-End Subprocess CLI
# ---------------------------------------------------------------------------


def test_dashboard_json_schema_and_end_to_end_cli_subprocess(tmp_path):
    shifts_dir = tmp_path / "shifts"
    state_dir = tmp_path / "clp_root"
    # 15 episodes with i % 3 == 0 as dev_val -> 10 train + 5 dev_val
    episodes = [
        {
            "physical_specimen_id": f"e2e_{i:03d}",
            "product_identity": "croissant" if i % 2 == 0 else "white_sandwich_bread",
            "freshness": "verified_fresh" if (i // 2) % 2 == 0 else "verified_stale",
            "bakery_id": "site_kl" if i % 2 == 0 else "site_pj",
            "raw_tactile_sha256": f"{i + 500:064x}",
            "split_tag": "dev_val" if i % 3 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(15)
    ]
    _write_shift_zip(shifts_dir / "shift_e2e.zip", episodes)

    # Lightweight candidate trainer script verifying candidate-only env & writing metrics.json
    trainer_script = tmp_path / "candidate_trainer.py"
    trainer_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "assert os.environ['PAXINI_ALLOW_AUTO_PROMOTE'] == '0'\n"
        "assert os.environ['PAXINI_CLP_CANDIDATE_ONLY'] == '1'\n"
        "assert os.environ['PAXINI_CLP_CANDIDATE_TRAINING_AUTHORIZED'] == '1'\n"
        "assert len(os.environ['PAXINI_CLP_HF_REVISION']) == 40\n"
        "ckpt = Path(os.environ['PAXINI_CLP_CHECKPOINT_PATH'])\n"
        "ckpt.parent.mkdir(parents=True, exist_ok=True)\n"
        "ckpt.write_text('candidate-checkpoint-ok', encoding='utf-8')\n"
        "Path(os.environ['PAXINI_CLP_METRICS_OUT']).write_text(\n"
        "    json.dumps({'joint_6class_acc': 0.895, 'joint_6class_macro_f1': 0.881, 'parity_max_diff': 2.4e-6}),\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )

    # Run via run_clp_tick with staging=True + real subprocess trainer_cmd + MPS probe
    res = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        staging=True,
        trigger_config=TriggerConfig(min_new_specimens=10, min_classes=2, min_domains=2, min_dev_val_specimens=3),
        trainer_cmd=f'"{sys.executable}" "{trainer_script}"',
        compute_probe=ComputeProbeResult(
            colab_available=False,
            torch_available=True,
            mps_available=True,
            cpu_available=True,
            load_avg_1m=2.5,
            cpu_count=16,
            available_ram_gb=32.0,
        ),
    )
    assert res["status"] == "ok"
    assert res["staging"] is True
    assert res["executed_state"] == JobState.COMPLETED.value

    dash_file = Path(res["dashboard_out"])
    assert dash_file.exists()
    assert "staging" in dash_file.parts
    # No leftover atomic temp files
    assert list(dash_file.parent.glob("*.tmp.*")) == []

    dash = json.loads(dash_file.read_text(encoding="utf-8"))
    assert dash["schema"] == CLP_DASHBOARD_SCHEMA
    assert dash["staging"] is True
    assert dash["hf_revision"] == VALID_SHA

    # YC §11-12 required top-level sections
    for section in ("data", "training", "performance", "health"):
        assert section in dash and isinstance(dash[section], dict)

    assert dash["data"]["hf_revision"] == VALID_SHA
    assert dash["data"]["total_eligible_specimens"] == 15
    assert dash["data"]["integrity_failures"] == 0
    assert dash["data"]["duplicate_fingerprint"] is False

    assert dash["training"]["candidate_only_mode"] is True
    assert dash["training"]["total_completed_runs"] == 1
    assert set(dash["training"]["state_counts"].keys()) == set(VALID_JOB_STATES)
    assert dash["training"]["state_counts"][JobState.COMPLETED.value] == 1

    assert dash["performance"]["champion_promoted"] is False
    assert dash["performance"]["latest_candidate_metrics"]["joint_6class_acc"] == 0.895
    assert len(dash["performance"]["history"]) == 1

    assert dash["health"]["status"] == "healthy"
    assert dash["health"]["worker_protection_active"] is True
    assert dash["health"]["escalation_required"] is False
    assert dash["health"]["compute_routing"]["selected_target"] == ComputeTarget.MAC_STUDIO_MPS.value

    # Verify clp_queue.json persisted schema & all required job fields
    q_file = Path(res["state_dir"]) / "clp_queue.json"
    q_doc = json.loads(q_file.read_text(encoding="utf-8"))
    assert q_doc["schema"] == CLP_QUEUE_SCHEMA
    assert len(q_doc["jobs"]) == 1
    job_rec = q_doc["jobs"][0]
    for required_field in (
        "run_id",
        "state",
        "hf_revision",
        "dataset_fingerprint",
        "new_eligible_specimens",
        "compute_target",
        "checkpoint_path",
        "gpu_runtime_status",
        "retry_count",
        "last_error",
        "created_at",
        "updated_at",
        "metrics_summary",
    ):
        assert required_field in job_rec, f"Missing persisted job field: {required_field}"


def test_loop_lock_prevents_concurrent_overlapping_ticks(tmp_path):
    state_dir = tmp_path / "clp"
    state_dir.mkdir(parents=True)
    lock_file = state_dir / "clp_loop.lock"
    with file_lock(lock_file, blocking=True):
        res = run_clp_tick(
            state_dir=state_dir,
            shifts_dir=tmp_path / "shifts",
            hf_revision=VALID_SHA,
        )
        assert res["status"] == "skipped_locked"
        assert res["locked_out"] is True


def test_systemd_units_match_deployment_contract():
    svc = (REPO_ROOT / "deploy" / "paxini-clp-loop.service").read_text(encoding="utf-8")
    tmr = (REPO_ROOT / "deploy" / "paxini-clp-loop.timer").read_text(encoding="utf-8")

    assert "User=paxini" in svc
    assert "MemoryMax=1G" in svc
    assert "/usr/bin/flock -n " in svc
    assert "clp_loop.py" in svc
    assert "PAXINI_ALLOW_AUTO_PROMOTE=0" in svc
    assert "PAXINI_CLP_CANDIDATE_ONLY=1" in svc
    # Systemd flock lock path must NOT collide with internal clp_loop.lock
    assert "/var/lib/paxini/clp/clp_loop.lock" not in svc

    assert "OnCalendar=*-*-* *:00/30:00" in tmr
    assert "Persistent=true" in tmr
    assert "Unit=paxini-clp-loop.service" in tmr


def test_file_lock_mutual_exclusion_blocking_and_nonblocking(tmp_path):
    lock_file = tmp_path / "mutual_exclusion.lock"
    acquired_by_worker = threading.Event()
    release_worker = threading.Event()
    second_acquired = threading.Event()
    errors: list[BaseException] = []

    def _holder() -> None:
        try:
            with file_lock(lock_file, blocking=True):
                acquired_by_worker.set()
                release_worker.wait(timeout=5.0)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_holder)
    t1.start()
    assert acquired_by_worker.wait(timeout=5.0)

    # Non-blocking acquisition while lock is held must fail fast with BlockingIOError
    with pytest.raises(BlockingIOError):
        with file_lock(lock_file, blocking=False):
            pass

    # Blocking acquisition must wait until holder releases, then succeed
    def _waiter() -> None:
        try:
            with file_lock(lock_file, blocking=True, timeout_s=5.0):
                second_acquired.set()
        except BaseException as exc:
            errors.append(exc)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.05)
    assert not second_acquired.is_set()

    release_worker.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert errors == []
    assert second_acquired.is_set()


def test_file_lock_windows_msvcrt_backend_retry_timeout_and_unlock(tmp_path, monkeypatch):
    lock_file = tmp_path / "win_backend.lock"
    calls: list[tuple[int, int, int]] = []
    state = {"failures_left": 0}

    def _fake_locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((fd, mode, nbytes))
        if mode == 2:  # LK_NBLCK
            if state["failures_left"] > 0:
                state["failures_left"] -= 1
                raise PermissionError(errno.EACCES, "Permission denied")

    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1,
        LK_NBLCK=2,
        LK_UNLCK=0,
        locking=_fake_locking,
    )
    monkeypatch.setattr(clp_queue_mod, "fcntl", None)
    monkeypatch.setattr(clp_queue_mod, "msvcrt", fake_msvcrt)

    # 1. Non-blocking contention normalizes PermissionError -> BlockingIOError
    state["failures_left"] = 1
    with pytest.raises(BlockingIOError):
        with file_lock(lock_file, blocking=False):
            pass

    # 2. Blocking retries until acquired and unlocks in finally (even when body raises)
    calls.clear()
    state["failures_left"] = 2
    with pytest.raises(RuntimeError, match="boom"):
        with file_lock(lock_file, blocking=True, timeout_s=2.0):
            raise RuntimeError("boom")
    modes = [m for _, m, _ in calls]
    assert modes == [2, 2, 2, 0]

    # 3. Persistent contention beyond timeout_s raises TimeoutError
    calls.clear()
    state["failures_left"] = 1000
    with pytest.raises(TimeoutError, match="Timed out"):
        with file_lock(lock_file, blocking=True, timeout_s=0.02):
            pass
    assert all(m == 2 for _, m, _ in calls)


def test_windows_command_splitting_and_missing_getloadavg_fallback(monkeypatch):
    argv_quoted = _split_command_argv(
        r'"C:\Program Files\Python312\python.exe" "C:\Users\runner admin\trainer.py" --flag',
        posix=False,
    )
    assert argv_quoted == [
        r"C:\Program Files\Python312\python.exe",
        r"C:\Users\runner admin\trainer.py",
        "--flag",
    ]
    argv_unquoted = _split_command_argv(
        r"C:\Python312\python.exe C:\Temp\trainer.py",
        posix=False,
    )
    assert argv_unquoted == [r"C:\Python312\python.exe", r"C:\Temp\trainer.py"]

    # Ensure probe_compute_environment tolerates platforms without os.getloadavg (Windows)
    monkeypatch.delattr(os, "getloadavg", raising=False)
    probe = probe_compute_environment(
        colab_available=False,
        torch_available=False,
        mps_available=False,
        available_ram_gb=8.0,
    )
    assert probe.load_avg_1m == 0.0


# ---------------------------------------------------------------------------
# 7. G6 Review Regression Tests (P1-1 .. P1-5, P2-6 .. P2-8)
# ---------------------------------------------------------------------------


def test_p1_1_non_physical_provenance_hard_blocked_via_episode_qc(tmp_path):
    """P1-1: recorded_replay, derived, augmented, synthetic_fixture, missing, and
    laundered corrected_label provenance must all be excluded; original_physical and
    corrected_label(origin=original_physical) remain eligible.
    """
    episodes = [
        # Blocked non-physical provenances
        {
            "physical_specimen_id": "bad_replay",
            "class_label": "croissant|verified_fresh",
            "domain": "bakery_a",
            "split": "train",
            "source_provenance": "recorded_replay",
        },
        {
            "physical_specimen_id": "bad_derived",
            "class_label": "croissant|verified_fresh",
            "domain": "bakery_a",
            "split": "train",
            "source_provenance": "derived",
        },
        {
            "physical_specimen_id": "bad_augmented",
            "class_label": "soft_bun|verified_stale",
            "domain": "bakery_b",
            "split": "train",
            "source_provenance": "augmented",
        },
        {
            "physical_specimen_id": "bad_fixture",
            "class_label": "soft_bun|verified_stale",
            "domain": "bakery_b",
            "split": "dev_val",
            "source_provenance": "synthetic_fixture",
        },
        {
            "physical_specimen_id": "bad_missing",
            "class_label": "croissant|verified_fresh",
            "domain": "bakery_a",
            "split": "train",
        },
        {
            "physical_specimen_id": "bad_laundered",
            "class_label": "croissant|verified_fresh",
            "domain": "bakery_a",
            "split": "train",
            "source_provenance": "corrected_label",
            "original_source_provenance": "recorded_replay",
        },
        # Eligible production physical provenances
        {
            "physical_specimen_id": "good_orig",
            "class_label": "croissant|verified_fresh",
            "domain": "bakery_a",
            "split": "train",
            "source_provenance": "original_physical",
        },
        {
            "physical_specimen_id": "good_corrected",
            "class_label": "soft_bun|verified_stale",
            "domain": "bakery_b",
            "split": "dev_val",
            "source_provenance": "corrected_label",
            "original_source_provenance": "original_physical",
        },
    ]
    shifts_dir = tmp_path / "shifts"
    _write_shift_zip(shifts_dir / "mixed_prov.zip", episodes)

    recs, fails = scan_shifts_dir(shifts_dir)
    assert fails == 0
    assert {r.specimen_id for r in recs} == {"good_orig", "good_corrected"}

    # Direct evaluate_training_trigger also blocks non-physical provenances
    direct_ev = evaluate_training_trigger(
        [
            EligibleSpecimenRecord("s1", "croissant|verified_fresh", "bakery_a", split="train", provenance="recorded_replay"),
            EligibleSpecimenRecord("s2", "croissant|verified_fresh", "bakery_a", split="train", provenance="derived"),
            EligibleSpecimenRecord("s3", "soft_bun|verified_stale", "bakery_b", split="train", provenance="augmented"),
            EligibleSpecimenRecord("s4", "soft_bun|verified_stale", "bakery_b", split="dev_val", provenance="synthetic_fixture"),
            EligibleSpecimenRecord("s5", "croissant|verified_fresh", "bakery_a", split="train", provenance="original_physical"),
        ]
    )
    assert direct_ev.all_specimen_ids == ("s5",)


def test_p1_2_failed_retryable_and_rejected_fingerprints_never_reenqueue(tmp_path):
    """P1-2: FAILED_RETRYABLE and REJECTED fingerprints must be suppressed by
    known_fingerprints() and enqueue() so rejected datasets never loop forever.
    """
    q = CLPQueue(tmp_path / "state")
    fp = "e" * 64
    j1, created = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint=fp,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
        max_retries=2,
    )
    assert created is True

    # Mark FAILED_RETRYABLE -> suppressed in known_fingerprints() and enqueue()
    q.update_job(j1.run_id, state=JobState.FAILED_RETRYABLE.value, retry_count=1, last_error="err1")
    assert fp in q.known_fingerprints()
    j_dup1, created_dup1 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint=fp,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
    )
    assert created_dup1 is False
    assert j_dup1.run_id == j1.run_id

    # Exhaust retries -> REJECTED -> STILL suppressed in known_fingerprints() and enqueue()
    q.update_job(j1.run_id, state=JobState.REJECTED.value, retry_count=2, last_error="err2")
    assert fp in q.known_fingerprints()
    j_dup2, created_dup2 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint=fp,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
    )
    assert created_dup2 is False
    assert j_dup2.run_id == j1.run_id
    assert len(q.list_jobs()) == 1

    # End-to-end tick after REJECTED must NOT re-enqueue or re-execute
    shifts_dir = tmp_path / "shifts"
    state_dir = tmp_path / "e2e_state"
    episodes = [
        {
            "physical_specimen_id": f"rej_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "d1" if i % 2 == 0 else "d2",
            "raw_tactile_sha256": f"{i + 200:064x}",
            "split": "dev_val" if i % 4 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(12)
    ]
    _write_shift_zip(shifts_dir / "s.zip", episodes)
    probe = ComputeProbeResult(False, True, False, True, 1.0, 8, 16.0)
    tcfg = TriggerConfig(min_new_specimens=8, min_classes=2, min_domains=2, min_dev_val_specimens=2)

    r1 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=tcfg,
        max_retries=1,
        compute_probe=probe,
        trainer_runner=lambda job, s, sh: (1, {}, "fatal_error"),
    )
    assert r1["executed_state"] == JobState.REJECTED.value

    calls = []
    r2 = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=tcfg,
        max_retries=1,
        compute_probe=probe,
        trainer_runner=lambda job, s, sh: (calls.append(job.run_id) or (0, {}, "")),
    )
    assert r2["trigger"]["duplicate_fingerprint"] is True
    assert r2["enqueued_run_id"] is None
    assert r2["executed_run_id"] is None
    assert calls == []
    assert len(CLPQueue(state_dir).list_jobs()) == 1


def test_p1_3_crash_recovery_claim_retry_cap_and_trainer_exception_handling(tmp_path):
    """P1-3:
    1) recover_stale_jobs() transitions to REJECTED when retry_count >= max_retries.
    2) claim_next_runnable_job() never claims any PENDING/WAITING_FOR_GPU job with retry_count >= max_retries.
    3) trainer exceptions in run_clp_tick() are caught, transition job out of RUNNING, and still write dashboard.json.
    """
    q = CLPQueue(tmp_path / "state")
    now = datetime.now(timezone.utc)
    stale_iso = (now - timedelta(hours=2)).isoformat(timespec="seconds")

    # 1. Stale RUNNING job at retry_count=2 with max_retries=3 -> recovery hits 3 -> REJECTED
    j_crash, _ = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="1" * 64,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_MPS.value,
        initial_state=JobState.RUNNING.value,
        max_retries=3,
        run_id="run_crash_exhaust",
    )
    doc = q.load_document()
    doc["jobs"][0]["retry_count"] = 2
    doc["jobs"][0]["heartbeat_at"] = stale_iso
    doc["jobs"][0]["updated_at"] = stale_iso
    q._write_unlocked(doc)

    recovered = q.recover_stale_jobs(stale_timeout_s=1800.0, now=now)
    assert len(recovered) == 1
    assert recovered[0].run_id == j_crash.run_id
    assert recovered[0].state == JobState.REJECTED.value
    assert recovered[0].retry_count == 3
    assert "max_retries_exhausted" in (recovered[0].last_error or "")

    # 2. PENDING job with retry_count >= max_retries is transitioned to REJECTED and never claimed
    j_stuck, _ = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="2" * 64,
        new_eligible_specimens=30,
        compute_target=ComputeTarget.MAC_STUDIO_CPU.value,
        initial_state=JobState.PENDING.value,
        max_retries=2,
        run_id="run_pending_exhausted",
    )
    q.update_job(j_stuck.run_id, retry_count=2)
    routing = select_compute_target(ComputeProbeResult(False, True, False, True, 1.0, 8, 16.0))
    assert q.claim_next_runnable_job(routing) is None
    stuck_after = q.get_job(j_stuck.run_id)
    assert stuck_after is not None and stuck_after.state == JobState.REJECTED.value

    # 3. Trainer raising an unhandled Python exception must NOT leave job RUNNING or skip dashboard.json
    shifts_dir = tmp_path / "shifts"
    tick_state = tmp_path / "tick_state"
    dash_path = tick_state / "dashboard.json"
    episodes = [
        {
            "physical_specimen_id": f"exc_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "d1" if i % 2 == 0 else "d2",
            "raw_tactile_sha256": f"{i + 300:064x}",
            "split": "dev_val" if i % 4 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(12)
    ]
    _write_shift_zip(shifts_dir / "s.zip", episodes)

    def _exploding_trainer(job, sdir, shdir):
        raise RuntimeError("cuda driver segfault")

    res = run_clp_tick(
        state_dir=tick_state,
        shifts_dir=shifts_dir,
        dashboard_out=dash_path,
        hf_revision=VALID_SHA,
        trigger_config=TriggerConfig(min_new_specimens=8, min_classes=2, min_domains=2, min_dev_val_specimens=2),
        max_retries=2,
        compute_probe=ComputeProbeResult(False, True, False, True, 1.0, 8, 16.0),
        trainer_runner=_exploding_trainer,
    )
    assert res["status"] == "ok"
    assert res["executed_state"] == JobState.FAILED_RETRYABLE.value
    assert dash_path.exists()
    dash = json.loads(dash_path.read_text(encoding="utf-8"))
    assert dash["health"]["status"] == "error"
    assert "trainer_exception:RuntimeError:cuda driver segfault" in (dash["health"]["last_error"] or "")
    job_after = CLPQueue(tick_state).get_job(res["executed_run_id"])
    assert job_after is not None
    assert job_after.state == JobState.FAILED_RETRYABLE.value
    assert job_after.worker_pid is None


def test_p1_4_holdout_excluded_and_no_fabricated_dev_val(tmp_path):
    """P1-4: holdout/test/locked_final_evaluation/untouched_final_holdout specimens must
    never enter trigger counts, trained_specimen_ids, or trainer eligible_specimens.json,
    and untagged datasets must NOT fabricate 20% dev-val specimens.
    """
    # 1. Untagged train-only specimens (no explicit dev_val) must yield dev_val_specimens == 0 -> BLOCKED
    train_only = _make_specimens(36, dev_val_every=0)
    ev_no_dv = evaluate_training_trigger(train_only)
    assert ev_no_dv.dev_val_specimens == 0
    assert ev_no_dv.should_trigger is False
    assert any("insufficient_dev_val_specimens:0<6" in r for r in ev_no_dv.reasons)

    # 2. Holdout / test splits strictly excluded from scan, trigger, fingerprint, trained set, and trainer inputs
    shifts_dir = tmp_path / "shifts"
    state_dir = tmp_path / "state"
    # 15 episodes with i % 3 == 0 as dev_val -> 10 train + 5 dev_val
    episodes = [
        {
            "physical_specimen_id": f"train_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 1:064x}",
            "split": "dev_val" if i % 3 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(15)
    ]
    holdout_splits = ("holdout", "test", "locked_final_evaluation", "untouched_final_holdout")
    for idx, hsplit in enumerate(holdout_splits):
        episodes.append(
            {
                "physical_specimen_id": f"secret_{hsplit}_{idx}",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "raw_tactile_sha256": f"{idx + 9000:064x}",
                "split": hsplit,
                "source_provenance": "original_physical",
            }
        )
    _write_shift_zip(shifts_dir / "with_holdout.zip", episodes)

    recs, fails = scan_shifts_dir(shifts_dir)
    assert fails == 0
    assert len(recs) == 15
    assert all(not r.specimen_id.startswith("secret_") for r in recs)

    # Subprocess trainer verifies PAXINI_CLP_ELIGIBLE_SPECIMENS_PATH separates train/dev_val
    # and excludes all holdout IDs
    trainer_script = tmp_path / "check_allowlist.py"
    trainer_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "allow_doc = json.loads(Path(os.environ['PAXINI_CLP_ELIGIBLE_SPECIMENS_PATH']).read_text(encoding='utf-8'))\n"
        "assert len(allow_doc['train_specimen_ids']) == 10\n"
        "assert len(allow_doc['dev_val_specimen_ids']) == 5\n"
        "assert set(allow_doc['train_specimen_ids']).isdisjoint(set(allow_doc['dev_val_specimen_ids']))\n"
        "assert len(allow_doc['specimen_ids']) == 15\n"
        "assert all(not s.startswith('secret_') for s in allow_doc['specimen_ids'])\n"
        "Path(os.environ['PAXINI_CLP_METRICS_OUT']).write_text(json.dumps({'ok': True}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    res = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=TriggerConfig(min_new_specimens=10, min_classes=2, min_domains=2, min_dev_val_specimens=3),
        trainer_cmd=f'"{sys.executable}" "{trainer_script}"',
        compute_probe=ComputeProbeResult(False, True, False, True, 1.0, 8, 16.0),
    )
    assert res["executed_state"] == JobState.COMPLETED.value
    assert res["trigger"]["total_eligible_specimens"] == 15
    assert res["trigger"]["new_eligible_specimens"] == 10
    trained = CLPQueue(state_dir).trained_specimen_ids()
    assert len(trained) == 10
    assert all(not s.startswith("secret_") for s in trained)
    assert all(s not in trained for s in res["trigger"]["dev_val_specimen_ids"])


def test_p1_5_superset_fingerprint_supersedes_older_pending_or_waiting_jobs(tmp_path):
    """P1-5: When a newer superset fingerprint arrives while an older job is still
    PENDING or WAITING_FOR_GPU, supersede the older job instead of stacking unbounded jobs.
    """
    q = CLPQueue(tmp_path / "state")
    sids_v1 = [f"spec_{i:03d}" for i in range(30)]
    sids_v2 = [f"spec_{i:03d}" for i in range(45)]
    sids_v3 = [f"spec_{i:03d}" for i in range(60)]

    j1, c1 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="a" * 64,
        new_eligible_specimens=30,
        initial_state=JobState.WAITING_FOR_GPU.value,
        specimen_ids=sids_v1,
        escalation_required=True,
    )
    j2, c2 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="b" * 64,
        new_eligible_specimens=45,
        initial_state=JobState.PENDING.value,
        specimen_ids=sids_v2,
    )
    j3, c3 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="c" * 64,
        new_eligible_specimens=60,
        initial_state=JobState.WAITING_FOR_GPU.value,
        specimen_ids=sids_v3,
        escalation_required=True,
    )
    assert (c1, c2, c3) == (True, True, True)

    j1_after = q.get_job(j1.run_id)
    j2_after = q.get_job(j2.run_id)
    j3_after = q.get_job(j3.run_id)
    assert j1_after is not None and j1_after.state == JobState.SUPERSEDED.value
    assert j1_after.last_error == f"superseded_by:{j2.run_id}"
    assert j2_after is not None and j2_after.state == JobState.SUPERSEDED.value
    assert j2_after.last_error == f"superseded_by:{j3.run_id}"
    assert j3_after is not None and j3_after.state == JobState.WAITING_FOR_GPU.value

    # Also verify FAILED_RETRYABLE subset job is superseded by a newer superset job (P3)
    j4_failed, c4 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="d" * 64,
        new_eligible_specimens=70,
        initial_state=JobState.PENDING.value,
        specimen_ids=[f"spec_{i:03d}" for i in range(70)],
    )
    assert c4 is True
    q.update_job(j4_failed.run_id, state=JobState.FAILED_RETRYABLE.value, retry_count=1, last_error="oom")

    j5_superset, c5 = q.enqueue(
        hf_revision=VALID_SHA,
        dataset_fingerprint="e" * 64,
        new_eligible_specimens=80,
        initial_state=JobState.PENDING.value,
        specimen_ids=[f"spec_{i:03d}" for i in range(80)],
    )
    assert c5 is True
    j4_after = q.get_job(j4_failed.run_id)
    assert j4_after is not None and j4_after.state == JobState.SUPERSEDED.value
    assert j4_after.last_error == f"superseded_by:{j5_superset.run_id}"

    # Claiming skips superseded FAILED_RETRYABLE job and picks latest superset j5_superset directly
    q.update_job(j3.run_id, state=JobState.COMPLETED.value)
    routing = select_compute_target(ComputeProbeResult(False, True, True, True, 1.0, 16, 24.0))
    claimed = q.claim_next_runnable_job(routing)
    assert claimed is not None and claimed.run_id == j5_superset.run_id


def test_p2_6_resolved_staging_isolation_and_single_queue_lock(tmp_path):
    """P2-6: resolve_staging_paths() must use .resolve() so '..' traversal cannot escape
    staging isolation, and CLPQueue must share one canonical lock file per clp_queue.json.
    """
    # Traversal bypass attempt into production /var/lib/paxini must be blocked
    with pytest.raises(ValueError, match="non-staging production path"):
        resolve_staging_paths(
            state_dir=Path("/var/lib/paxini/clp"),
            dashboard_out=Path("/var/lib/paxini/clp/staging/../dashboard.json"),
            staging=True,
        )

    # Traversal in state_dir still forces a resolved staging directory
    eff_state, eff_dash = resolve_staging_paths(
        state_dir=tmp_path / "prod" / "staging" / "..",
        dashboard_out=tmp_path / "prod" / "staging" / ".." / "dashboard.json",
        staging=True,
    )
    assert eff_state == (tmp_path / "prod" / "staging").resolve()
    assert eff_dash == (tmp_path / "prod" / "staging" / "dashboard.json").resolve()

    # Single lock file per clp_queue.json regardless of staging flag
    q_prod = CLPQueue(tmp_path / "shared_dir", staging=False)
    q_stg = CLPQueue(tmp_path / "shared_dir", staging=True)
    assert q_prod.queue_path == q_stg.queue_path
    assert q_prod.lock_path == q_stg.lock_path == (tmp_path / "shared_dir" / "clp_queue.lock")


def test_p2_7_scan_order_invariant_fingerprint_and_conflict_integrity_failure(tmp_path):
    """P2-7: Conflicting labels or splits for the same specimen must produce scan-order-invariant
    fingerprints and record integrity failures instead of letting first-seen win silently.
    """
    rec_a = EligibleSpecimenRecord(
        specimen_id="dup_spec",
        class_label="croissant|verified_fresh",
        domain="bakery_a",
        content_hashes=("1" * 64,),
        split="train",
        provenance="original_physical",
    )
    rec_b = EligibleSpecimenRecord(
        specimen_id="dup_spec",
        class_label="soft_bun|verified_stale",
        domain="bakery_a",
        content_hashes=("2" * 64,),
        split="train",
        provenance="original_physical",
    )
    # Fingerprint is strictly scan-order-invariant even under conflicting records
    assert compute_dataset_fingerprint([rec_a, rec_b]) == compute_dataset_fingerprint([rec_b, rec_a])

    # Label conflict -> integrity failure regardless of order
    base = _make_specimens(32)
    ev_ab = evaluate_training_trigger(base + [rec_a, rec_b])
    ev_ba = evaluate_training_trigger(base + [rec_b, rec_a])
    assert ev_ab.should_trigger is False
    assert ev_ba.should_trigger is False
    assert ev_ab.integrity_failures == 1
    assert ev_ba.integrity_failures == 1
    assert ev_ab.dataset_fingerprint == ev_ba.dataset_fingerprint

    # Split conflict (e.g., train vs dev_val or train vs holdout) -> integrity failure & excluded
    rec_train = EligibleSpecimenRecord("split_spec", "croissant|verified_fresh", "bakery_a", split="train")
    rec_holdout = EligibleSpecimenRecord("split_spec", "croissant|verified_fresh", "bakery_a", split="holdout")
    ev_split = evaluate_training_trigger(base + [rec_train, rec_holdout])
    assert ev_split.should_trigger is False
    assert ev_split.integrity_failures == 1
    assert "split_spec" not in ev_split.all_specimen_ids

    # Also detected by scan_shifts_dir across zip archives
    shifts_dir = tmp_path / "conflict_shifts"
    _write_shift_zip(
        shifts_dir / "z1.zip",
        [
            {
                "physical_specimen_id": "x1",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "train",
                "source_provenance": "original_physical",
            }
        ],
    )
    _write_shift_zip(
        shifts_dir / "z2.zip",
        [
            {
                "physical_specimen_id": "x1",
                "class_label": "soft_bun|verified_stale",
                "domain": "bakery_a",
                "split": "train",
                "source_provenance": "original_physical",
            }
        ],
    )
    recs, fails = scan_shifts_dir(shifts_dir)
    assert fails == 1
    assert recs == []


def test_p2_8_missing_or_default_domain_not_counted_for_min_domains(tmp_path):
    """P2-8: Missing or 'default' domain must not count as a real domain toward min_domains."""
    mixed_domains = _make_specimens(32, domains=("bakery_a", "default"))
    ev = evaluate_training_trigger(mixed_domains)
    assert ev.domain_counts == {"bakery_a": 16}
    assert ev.should_trigger is False
    assert any("insufficient_domain_coverage:1<2" in r for r in ev.reasons)

    # Also verify scan_shifts_dir leaves missing domain empty instead of fabricating 'default'
    shifts_dir = tmp_path / "nodom"
    _write_shift_zip(
        shifts_dir / "s.zip",
        [
            {
                "physical_specimen_id": f"nd_{i:03d}",
                "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
                "split": "dev_val" if i % 5 == 0 else "train",
                "source_provenance": "original_physical",
            }
            for i in range(32)
        ],
    )
    recs, fails = scan_shifts_dir(shifts_dir)
    assert fails == 0
    assert all(r.domain == "" for r in recs)
    ev_nodom = evaluate_training_trigger(recs)
    assert ev_nodom.domain_counts == {}
    assert ev_nodom.should_trigger is False
    assert any("insufficient_domain_coverage:0<2" in r for r in ev_nodom.reasons)


# ---------------------------------------------------------------------------
# 8. Final G6 Review Regression Tests (Holdout Pre-Scan, Domain Order, Split Allowlist)
# ---------------------------------------------------------------------------


def test_g6_p1_holdout_prescan_before_provenance_and_tombstone_filter(tmp_path):
    """P1: Holdout/locked/test tags on ineligible, replayed, or tombstoned records must be
    collected BEFORE provenance filtering so those specimens are always excluded and
    trigger a split conflict if they also appear as train/dev_val.
    """
    # 1. scan_shifts_dir: replayed holdout + physical train, and tombstoned locked + physical train,
    #    plus clean replayed-only holdout (no conflict).
    shifts_dir = tmp_path / "prescan_shifts"
    _write_shift_zip(
        shifts_dir / "z_raw_holdout.zip",
        [
            {
                "physical_specimen_id": "leak_replay",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "holdout",
                "source_provenance": "recorded_replay",
            },
            {
                "physical_specimen_id": "leak_tombstone",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "locked_final_evaluation",
                "source_provenance": "original_physical",
                "tombstoned": True,
            },
            {
                "physical_specimen_id": "clean_replay_holdout",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "untouched_final_holdout",
                "source_provenance": "recorded_replay",
            },
        ],
    )
    _write_shift_zip(
        shifts_dir / "z_train_overlap.zip",
        [
            {
                "physical_specimen_id": "leak_replay",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "train",
                "source_provenance": "original_physical",
            },
            {
                "physical_specimen_id": "leak_tombstone",
                "class_label": "croissant|verified_fresh",
                "domain": "bakery_a",
                "split": "train",
                "source_provenance": "original_physical",
            },
            {
                "physical_specimen_id": "safe_train",
                "class_label": "soft_bun|verified_stale",
                "domain": "bakery_b",
                "split": "train",
                "source_provenance": "original_physical",
            },
        ],
    )

    recs, fails = scan_shifts_dir(shifts_dir)
    assert fails == 2  # leak_replay + leak_tombstone split conflicts; clean_replay_holdout is not a conflict
    assert [r.specimen_id for r in recs] == ["safe_train"]

    # 2. Direct evaluate_training_trigger: scan-order-invariant pre-scan across raw dicts & records
    base = _make_specimens(38)  # 30 train + 8 dev_val (passes all gates on its own)
    replay_test_tag = {
        "specimen_id": "leak_direct_replay",
        "class_label": "croissant|verified_fresh",
        "domain": "bakery_a",
        "split": "test",
        "source_provenance": "recorded_replay",
    }
    phys_train_tag = {
        "specimen_id": "leak_direct_replay",
        "class_label": "croissant|verified_fresh",
        "domain": "bakery_a",
        "split": "train",
        "source_provenance": "original_physical",
    }
    tombstoned_holdout_tag = {
        "specimen_id": "leak_direct_tombstone",
        "class_label": "croissant|verified_fresh",
        "domain": "bakery_a",
        "split": "untouched_final_holdout",
        "source_provenance": "original_physical",
        "deleted": True,
    }
    phys_train_tag_2 = {
        "specimen_id": "leak_direct_tombstone",
        "class_label": "croissant|verified_fresh",
        "domain": "bakery_a",
        "split": "train",
        "source_provenance": "original_physical",
    }
    clean_ineligible_holdout = {
        "specimen_id": "clean_ineligible_holdout",
        "class_label": "croissant|verified_fresh",
        "domain": "bakery_a",
        "split": "locked_final_evaluation",
        "source_provenance": "synthetic_fixture",
    }

    ev_fwd = evaluate_training_trigger(
        list(base) + [replay_test_tag, phys_train_tag, tombstoned_holdout_tag, phys_train_tag_2, clean_ineligible_holdout]
    )
    ev_rev = evaluate_training_trigger(
        [clean_ineligible_holdout, phys_train_tag_2, tombstoned_holdout_tag, phys_train_tag, replay_test_tag] + list(base)
    )
    for ev in (ev_fwd, ev_rev):
        assert ev.should_trigger is False
        assert ev.integrity_failures == 2
        assert "leak_direct_replay" not in ev.all_specimen_ids
        assert "leak_direct_tombstone" not in ev.all_specimen_ids
        assert "clean_ineligible_holdout" not in ev.all_specimen_ids
        assert "leak_direct_replay" not in ev.train_specimen_ids
        assert "leak_direct_tombstone" not in ev.train_specimen_ids
    assert ev_fwd.dataset_fingerprint == ev_rev.dataset_fingerprint


def test_g6_p2_domain_lookup_order_never_uses_device_or_glove_id(tmp_path):
    """P2: Per-episode device_id/glove_id must never override manifest-level bakery_id/collector_id
    and must never count as a bakery domain. Lookup priority:
    episode domain/bakery_id -> manifest domain/bakery_id -> collector_id.
    """
    # 1. Single-bakery manifest with multiple device_id / glove_id values -> still 1 domain (blocked)
    shifts_single = tmp_path / "single_bakery_multi_glove"
    eps_single = [
        {
            "physical_specimen_id": f"sg_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "device_id": f"paxini_dev_{i % 4}",
            "glove_id": f"glove_{i % 3}",
            "split": "dev_val" if i % 5 == 0 else "train",
            "source_provenance": "original_physical",
        }
        for i in range(38)
    ]
    _write_shift_zip(
        shifts_single / "shift_single.zip",
        eps_single,
        manifest_extra={"bakery_id": "bakery_kl_central", "collector_id": "worker_01"},
    )
    recs_single, fails_single = scan_shifts_dir(shifts_single)
    assert fails_single == 0
    assert {r.domain for r in recs_single} == {"bakery_kl_central"}
    ev_single = evaluate_training_trigger(recs_single)
    assert ev_single.domain_counts == {"bakery_kl_central": 38}
    assert ev_single.should_trigger is False
    assert any("insufficient_domain_coverage:1<2" in r for r in ev_single.reasons)

    # 2. Manifest without bakery/domain/collector, episodes only having device_id/glove_id -> empty domain
    shifts_devonly = tmp_path / "device_only"
    _write_shift_zip(
        shifts_devonly / "shift_devonly.zip",
        [
            {
                "physical_specimen_id": f"do_{i:03d}",
                "class_label": "croissant|verified_fresh",
                "device_id": f"dev_{i}",
                "glove_id": f"glove_{i}",
                "split": "train",
                "source_provenance": "original_physical",
            }
            for i in range(4)
        ],
    )
    recs_devonly, fails_devonly = scan_shifts_dir(shifts_devonly)
    assert fails_devonly == 0
    assert all(r.domain == "" for r in recs_devonly)

    # 3. Full precedence check:
    #    ep.domain -> ep.bakery_id -> manifest.bakery_id -> ep.collector_id -> manifest.collector_id
    shifts_prec = tmp_path / "precedence"
    _write_shift_zip(
        shifts_prec / "with_bakery.zip",
        [
            {
                "physical_specimen_id": "p_ep_domain",
                "class_label": "croissant|verified_fresh",
                "domain": "ep_dom",
                "bakery_id": "ep_bak",
                "collector_id": "ep_col",
                "device_id": "dev_1",
                "source_provenance": "original_physical",
            },
            {
                "physical_specimen_id": "p_ep_bakery",
                "class_label": "croissant|verified_fresh",
                "domain": "default",  # placeholder falls through to ep bakery_id
                "bakery_id": "ep_bak",
                "collector_id": "ep_col",
                "device_id": "dev_2",
                "source_provenance": "original_physical",
            },
            {
                "physical_specimen_id": "p_manifest_bakery_beats_ep_collector",
                "class_label": "croissant|verified_fresh",
                "collector_id": "ep_col",
                "device_id": "dev_3",
                "glove_id": "glove_3",
                "source_provenance": "original_physical",
            },
        ],
        manifest_extra={"bakery_id": "manifest_bak", "collector_id": "manifest_col"},
    )
    _write_shift_zip(
        shifts_prec / "collector_only.zip",
        [
            {
                "physical_specimen_id": "p_ep_collector",
                "class_label": "croissant|verified_fresh",
                "collector_id": "ep_col",
                "device_id": "dev_4",
                "source_provenance": "original_physical",
            },
            {
                "physical_specimen_id": "p_manifest_collector",
                "class_label": "croissant|verified_fresh",
                "device_id": "dev_5",
                "glove_id": "glove_5",
                "source_provenance": "original_physical",
            },
        ],
        manifest_extra={"collector_id": "manifest_col"},
    )
    recs_prec, fails_prec = scan_shifts_dir(shifts_prec)
    assert fails_prec == 0
    by_sid = {r.specimen_id: r.domain for r in recs_prec}
    assert by_sid == {
        "p_ep_domain": "ep_dom",
        "p_ep_bakery": "ep_bak",
        "p_manifest_bakery_beats_ep_collector": "manifest_bak",
        "p_ep_collector": "ep_col",
        "p_manifest_collector": "manifest_col",
    }


def test_g6_p2_split_separated_allowlist_and_train_only_counting(tmp_path):
    """P2: eligible_specimens.json must separate train_specimen_ids and dev_val_specimen_ids,
    and only train specimens may count toward min_new_specimens and trained_specimen_ids.
    """
    # 1. 25 train + 10 dev_val = 35 total eligible -> must NOT satisfy min_new_specimens=30
    train_25 = [
        EligibleSpecimenRecord(
            specimen_id=f"tr_{i:03d}",
            class_label="croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            domain="bakery_a" if i % 2 == 0 else "bakery_b",
            content_hashes=(f"{i + 1:064x}",),
            split="train",
            provenance="original_physical",
        )
        for i in range(25)
    ]
    dev_val_10 = [
        EligibleSpecimenRecord(
            specimen_id=f"dv_{i:03d}",
            class_label="croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            domain="bakery_a" if i % 2 == 0 else "bakery_b",
            content_hashes=(f"{i + 1000:064x}",),
            split="dev_val",
            provenance="original_physical",
        )
        for i in range(10)
    ]
    ev_short = evaluate_training_trigger(train_25 + dev_val_10)
    assert ev_short.should_trigger is False
    assert ev_short.total_eligible_specimens == 35
    assert ev_short.new_eligible_specimens == 25
    assert ev_short.dev_val_specimens == 10
    assert len(ev_short.train_specimen_ids) == 25
    assert len(ev_short.dev_val_specimen_ids) == 10
    assert any("insufficient_new_specimens:25<30" in r for r in ev_short.reasons)

    # 2. If all 25 train specimens are already trained, adding 10 unseen dev_val specimens
    #    must still yield 0 new train specimens and NOT trigger even with min_new_specimens=5.
    ev_only_new_dv = evaluate_training_trigger(
        train_25 + dev_val_10,
        trained_specimen_ids=[r.specimen_id for r in train_25],
        config=TriggerConfig(min_new_specimens=5, min_classes=2, min_domains=2, min_dev_val_specimens=4),
    )
    assert ev_only_new_dv.should_trigger is False
    assert ev_only_new_dv.new_eligible_specimens == 0
    assert any("insufficient_new_specimens:0<5" in r for r in ev_only_new_dv.reasons)

    # 3. End-to-end tick writes separate train_specimen_ids & dev_val_specimen_ids in
    #    eligible_specimens.json and marks ONLY train_specimen_ids in trained_specimen_ids.
    shifts_dir = tmp_path / "split_shifts"
    state_dir = tmp_path / "split_state"
    episodes = [
        {
            "physical_specimen_id": f"tr_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 1:064x}",
            "split": "train",
            "source_provenance": "original_physical",
        }
        for i in range(10)
    ] + [
        {
            "physical_specimen_id": f"dv_{i:03d}",
            "class_label": "croissant|verified_fresh" if i % 2 == 0 else "soft_bun|verified_stale",
            "domain": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 200:064x}",
            "split": "dev_val",
            "source_provenance": "original_physical",
        }
        for i in range(4)
    ]
    _write_shift_zip(shifts_dir / "shift_split.zip", episodes)

    captured_allowlist = tmp_path / "captured_allowlist.json"
    trainer_script = tmp_path / "split_trainer.py"
    trainer_script.write_text(
        "import json, os, shutil\n"
        "from pathlib import Path\n"
        f"shutil.copyfile(os.environ['PAXINI_CLP_ELIGIBLE_SPECIMENS_PATH'], {str(captured_allowlist)!r})\n"
        "Path(os.environ['PAXINI_CLP_METRICS_OUT']).write_text(json.dumps({'ok': True}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    res = run_clp_tick(
        state_dir=state_dir,
        shifts_dir=shifts_dir,
        hf_revision=VALID_SHA,
        trigger_config=TriggerConfig(min_new_specimens=10, min_classes=2, min_domains=2, min_dev_val_specimens=4),
        trainer_cmd=f'"{sys.executable}" "{trainer_script}"',
        compute_probe=ComputeProbeResult(False, True, False, True, 1.0, 8, 16.0),
    )
    assert res["executed_state"] == JobState.COMPLETED.value

    allow_doc = json.loads(captured_allowlist.read_text(encoding="utf-8"))
    expected_train = [f"tr_{i:03d}" for i in range(10)]
    expected_dv = [f"dv_{i:03d}" for i in range(4)]
    assert allow_doc["train_specimen_ids"] == expected_train
    assert allow_doc["dev_val_specimen_ids"] == expected_dv
    assert set(allow_doc["train_specimen_ids"]).isdisjoint(set(allow_doc["dev_val_specimen_ids"]))

    trained_after = CLPQueue(state_dir).trained_specimen_ids()
    assert trained_after == set(expected_train)
    assert trained_after.isdisjoint(set(expected_dv))
