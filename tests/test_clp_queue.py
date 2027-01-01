"""Comprehensive tests for Workstream D durable CLP queue, auto-fallback compute routing,
deterministic trigger gating, crash/disconnect recovery, cross-session continuation,
staging isolation, worker protection guards, and YC §11-12 dashboard.json schema.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import zipfile

import pytest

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
    select_compute_target,
    validate_hf_revision,
    write_dashboard_atomic,
)
from scripts.clp_loop import (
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
    provenance: str = "physical",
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
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "paxini_shift_manifest_v2",
        "uploaded_at": uploaded_at,
        "episodes": episodes,
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(manifest_rel, json.dumps(manifest, indent=2))
    return zip_path


# ---------------------------------------------------------------------------
# 1. Trigger Gating & Duplicate Suppression
# ---------------------------------------------------------------------------


def test_trigger_passes_when_all_gates_satisfied():
    specimens = _make_specimens(32)
    ev = evaluate_training_trigger(specimens, integrity_failures=0)
    assert ev.should_trigger is True
    assert ev.reasons == ()
    assert ev.new_eligible_specimens == 32
    assert ev.total_eligible_specimens == 32
    assert len(ev.class_counts) == 4
    assert len(ev.domain_counts) == 2
    assert ev.dev_val_specimens >= 6
    assert ev.integrity_failures == 0
    assert ev.duplicate_fingerprint is False
    assert len(ev.dataset_fingerprint) == 64


def test_trigger_blocks_below_min_specimens_and_respects_staging_threshold():
    specimens = _make_specimens(12, dev_val_every=2)
    ev_prod = evaluate_training_trigger(specimens)
    assert ev_prod.should_trigger is False
    assert any("insufficient_new_specimens:12<30" in r for r in ev_prod.reasons)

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

    episodes = [
        {
            "physical_specimen_id": f"spec_{i:03d}",
            "product_identity": "croissant" if i % 2 == 0 else "soft_bun",
            "freshness": "verified_fresh" if (i // 2) % 2 == 0 else "verified_stale",
            "bakery_id": "bakery_a" if i % 2 == 0 else "bakery_b",
            "raw_tactile_sha256": f"{i + 10:064x}",
            "split_tag": "dev_val" if i % 5 == 0 else "train",
        }
        for i in range(32)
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
    assert len(CLPQueue(state_dir).trained_specimen_ids()) == 32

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
        }
        for i in range(10)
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
    assert eff_state == prod_state / "staging"
    assert eff_dash == prod_state / "staging" / "dashboard.json"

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
    episodes = [
        {
            "physical_specimen_id": f"e2e_{i:03d}",
            "product_identity": "croissant" if i % 2 == 0 else "white_sandwich_bread",
            "freshness": "verified_fresh" if (i // 2) % 2 == 0 else "verified_stale",
            "bakery_id": "site_kl" if i % 2 == 0 else "site_pj",
            "raw_tactile_sha256": f"{i + 500:064x}",
            "split_tag": "dev_val" if i % 3 == 0 else "train",
        }
        for i in range(12)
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
        trainer_cmd=f"{sys.executable} {trainer_script}",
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
    assert dash["data"]["total_eligible_specimens"] == 12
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
