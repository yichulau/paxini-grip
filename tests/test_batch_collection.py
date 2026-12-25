"""Regression tests for frictionless batch-based ground-truth collection (Section 13)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from paxini_grip.batch_collection import (
    BatchCodeError,
    BatchCollectionSession,
    BatchConflictError,
    BatchNotReadyError,
    BatchTask,
    LabelProvenance,
    ProductIdentity,
    VerifiedCondition,
    load_task_schedule,
    parse_batch_code,
    validate_ground_truth_provenance,
)

PIPE_CODE = "PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=50"


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now = self.now + timedelta(**kw)


def _session(tmp_path: Path, **kw) -> BatchCollectionSession:
    kw.setdefault("worker_id", "glove_01")
    return BatchCollectionSession(tmp_path / "batch", **kw)


def _task(batch_id="B20261225-01", product="white_sandwich_bread", cond="verified_fresh", target=50, **kw):
    return BatchTask(batch_id=batch_id, product=ProductIdentity.parse(product), verified_condition=cond,
                     target_specimens=target, **kw)


def _schedule_file(tmp_path: Path) -> Path:
    p = tmp_path / "batch_tasks.json"
    p.write_text(
        json.dumps(
            {
                "schema": "paxini_batch_task_schedule_v1",
                "site_id": "bakery_line_a",
                "date": "2026-12-25",
                "tasks": [
                    {"task_id": "T-0001", "product": "white_sandwich_bread", "batch_id": "B20261225-01",
                     "verified_condition": "verified_fresh", "target_specimens": 50, "verified_by": "QA-LAB-02"},
                    {"task_id": "T-0002", "product": "brioche_bun", "batch_id": "B20261225-02",
                     "verified_condition": "verified_stale", "target_specimens": 20},
                ],
            }
        ),
        encoding="utf-8",
    )
    return p


# ---------------------------------------------------------------------------
# Parsing: QR / barcode / preassigned tasks
# ---------------------------------------------------------------------------


def test_parse_pipe_semicolon_and_json_codes():
    t1 = parse_batch_code(PIPE_CODE)
    assert t1.batch_id == "B20261225-01"
    assert t1.product.product_id == "white_sandwich_bread"
    assert t1.product.display_name == "White sandwich bread"
    assert t1.verified_condition is VerifiedCondition.FRESH
    assert t1.target_specimens == 50
    assert t1.label_provenance is LabelProvenance.INDEPENDENT_BATCH_VERIFICATION
    assert t1.source == "qr"

    t2 = parse_batch_code("prod=brioche_bun; batch=B20261225-02; cond=stale; target=20", source="barcode")
    assert (t2.product.display_name, t2.verified_condition, t2.target_specimens, t2.source) == (
        "Brioche bun", VerifiedCondition.STALE, 20, "barcode")

    t3 = parse_batch_code(json.dumps({"product": "White sandwich bread", "batch_id": "B3",
                                      "condition": "Independently verified fresh", "target": 5,
                                      "verified_by": "QA-7"}))
    assert t3.product.product_id == "white_sandwich_bread"
    assert t3.verified_condition is VerifiedCondition.FRESH
    assert t3.verified_by == "QA-7"
    assert parse_batch_code("PAXINI:" + PIPE_CODE).batch_id == "B20261225-01"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "PROD=white_sandwich_bread|BATCH=B1",  # missing condition
        "BATCH=B1|COND=verified_fresh",  # missing product
        "PROD=white_sandwich_bread|COND=verified_fresh",  # missing batch
        "PROD=x|BATCH=B1|COND=verified_delicious",  # unknown condition
        "PROD=x|BATCH=bad id!|COND=verified_fresh",  # invalid batch id
        "PROD=x|BATCH=B1|COND=verified_fresh|TARGET=0",
        "{not json",
        "PROD=x|garbage|BATCH=B1",
        "T-9999",  # bare task id without schedule
    ],
)
def test_parse_rejects_malformed_codes(bad):
    with pytest.raises(BatchCodeError):
        parse_batch_code(bad)


def test_preassigned_task_schedule_lookup(tmp_path: Path):
    sched = load_task_schedule(_schedule_file(tmp_path))
    assert [t.task_id for t in sched.tasks] == ["T-0001", "T-0002"]
    assert sched.tasks[0].label_provenance is LabelProvenance.PREASSIGNED_TASK_SCHEDULE
    assert sched.tasks[0].site_id == "bakery_line_a"
    for code in ("T-0001", "TASK=T-0001", '{"task_id": "T-0001"}', "t-0001"):
        task = parse_batch_code(code, schedule=sched)
        assert task.batch_id == "B20261225-01" and task.verified_by == "QA-LAB-02"
    with pytest.raises(BatchCodeError):
        parse_batch_code("T-4040", schedule=sched)
    assert sched.next_after("T-0001").task_id == "T-0002"
    assert sched.next_after("T-0001", skip={"B20261225-02"}).task_id == "T-0001"


def test_schedule_rejects_duplicate_task_ids(tmp_path: Path):
    p = tmp_path / "dup.json"
    entry = {"task_id": "T1", "product": "baguette", "batch_id": "B1", "verified_condition": "verified_firm"}
    p.write_text(json.dumps({"tasks": [entry, dict(entry, batch_id="B2")]}), encoding="utf-8")
    with pytest.raises(BatchCodeError):
        load_task_schedule(p)


# ---------------------------------------------------------------------------
# Product identity vs bread quality
# ---------------------------------------------------------------------------


def test_product_identity_never_encodes_quality():
    for bad in ("fresh_white_bread", "stale_baguette", "Day old brioche", "verified_fresh", "overproofed bun"):
        with pytest.raises(ValueError):
            ProductIdentity.parse(bad)
    white = ProductIdentity.parse("White sandwich bread")
    assert white.product_id == "white_sandwich_bread"
    # Same product, different independently verified conditions -> different ground truth.
    fresh = _task(batch_id="B1", cond="verified_fresh")
    stale = _task(batch_id="B2", cond="verified_stale")
    assert fresh.product_identity == stale.product_identity == "white_sandwich_bread"
    assert fresh.ground_truth_label == "verified_fresh"
    assert stale.ground_truth_label == "verified_stale"
    assert fresh.product_identity != fresh.ground_truth_label


def test_verified_condition_parsing():
    assert VerifiedCondition.parse("fresh") is VerifiedCondition.FRESH
    assert VerifiedCondition.parse("Independently verified fresh") is VerifiedCondition.FRESH
    assert VerifiedCondition.parse("VERIFIED-UNDER-PROOFED") is VerifiedCondition.UNDERPROOFED
    assert VerifiedCondition.parse("over_proofed") is VerifiedCondition.OVERPROOFED
    assert VerifiedCondition.SOFT.display_name == "Independently verified soft"
    assert {c.value for c in VerifiedCondition} == {
        "verified_fresh", "verified_stale", "verified_underproofed",
        "verified_overproofed", "verified_soft", "verified_firm",
    }


# ---------------------------------------------------------------------------
# Inheritance, progression, batch & specimen changes
# ---------------------------------------------------------------------------


def test_metadata_inheritance_and_automatic_specimen_progression(tmp_path: Path):
    s = _session(tmp_path)
    with pytest.raises(BatchNotReadyError):
        s.record_episode(accepted=True)
    sel = s.select_from_code(PIPE_CODE.replace("TARGET=50", "TARGET=3"))
    assert sel.resumed is False and sel.next_specimen_id == "B20261225-01-S0001"

    a1 = s.record_episode(accepted=True, quality={"peak_fz_n": 2.0})
    r1 = s.record_episode(accepted=False, reject_reason="quality_too_light")
    a2 = s.record_episode(accepted=True)
    assert [a1.specimen_id, a2.specimen_id] == ["B20261225-01-S0001", "B20261225-01-S0002"]
    assert r1.specimen_id is None and r1.status == "rejected" and r1.reject_reason == "quality_too_light"
    for ep in (a1, r1, a2):
        assert ep.batch_id == "B20261225-01"
        assert ep.product_identity == "white_sandwich_bread"
        assert ep.verified_condition == "verified_fresh"
        assert ep.ground_truth_label == "verified_fresh"
        assert ep.label_provenance == "independent_batch_verification"
        assert ep.worker_id == "glove_01"
    prog = s.progress()
    assert (prog.accepted, prog.rejected, prog.target, prog.complete) == (2, 1, 3, False)
    assert prog.next_specimen_id == "B20261225-01-S0003"
    assert prog.today_accepted == 2 and prog.today_rejected == 1

    s.record_episode(accepted=True)
    prog = s.progress()
    assert prog.complete is True and prog.next_specimen_id is None
    assert s.can_record is False
    with pytest.raises(BatchNotReadyError):
        s.record_episode(accepted=True)
    assert [sp.specimen_index for sp in s.specimens("B20261225-01")] == [1, 2, 3]


def test_batch_change_resume_and_conflict(tmp_path: Path):
    s = _session(tmp_path)
    s.select_batch(_task(batch_id="B1", target=5))
    s.record_episode(accepted=True)
    s.record_episode(accepted=True)

    sel2 = s.select_batch(_task(batch_id="B2", product="brioche_bun", cond="verified_stale", target=5))
    assert sel2.next_specimen_id == "B2-S0001"
    e = s.record_episode(accepted=True)
    assert (e.batch_id, e.product_identity, e.ground_truth_label, e.specimen_id) == (
        "B2", "brioche_bun", "verified_stale", "B2-S0001")

    sel1 = s.select_batch(_task(batch_id="B1", target=5))
    assert sel1.resumed is True and sel1.next_specimen_id == "B1-S0003"
    assert s.record_episode(accepted=True).specimen_id == "B1-S0003"
    assert s.progress().today_accepted == 4

    with pytest.raises(BatchConflictError):
        s.select_batch(_task(batch_id="B1", cond="verified_stale", target=5))
    # A re-printed tag may raise the target without conflict.
    assert s.select_batch(_task(batch_id="B1", target=8)).task.target_specimens == 8
    assert s.progress().target == 8


# ---------------------------------------------------------------------------
# Confirmation, correction, undo, supervisor verification
# ---------------------------------------------------------------------------


def test_confirmation_and_correction_with_audit_trail(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    e1 = s.record_episode(accepted=True)
    e2 = s.record_episode(accepted=True)
    assert s.confirm_last(confirmed_by="glove_01").confirmed is True

    spec = s.correct_specimen(e1.specimen_id, corrected_by="SUP-9", reason="tag misprint",
                              verified_condition="verified_stale")
    assert spec.ground_truth_label == "verified_stale"
    assert spec.label_provenance == "supervisor_verification"
    audit = spec.corrections[-1]
    assert audit["corrected_by"] == "SUP-9" and audit["reason"] == "tag misprint"
    assert audit["before"]["ground_truth_label"] == "verified_fresh"
    assert audit["after"]["ground_truth_label"] == "verified_stale"
    ep = next(x for x in s.episodes() if x.episode_id == e1.episode_id)
    assert ep.ground_truth_label == "verified_stale"
    # Untouched specimen keeps batch truth.
    assert s.specimen(e2.specimen_id).ground_truth_label == "verified_fresh"

    spec2 = s.correct_specimen(corrected_by="SUP-9", reason="wrong rack", product="brioche_bun",
                               provenance="independent_batch_verification")
    assert spec2.specimen_id == e2.specimen_id and spec2.product_identity == "brioche_bun"
    with pytest.raises(ValueError):
        s.correct_specimen(e2.specimen_id, corrected_by="", reason="x", verified_condition="stale")
    with pytest.raises(ValueError):
        s.correct_specimen(e2.specimen_id, corrected_by="SUP", reason="nothing")
    with pytest.raises(KeyError):
        s.correct_specimen("NOPE-S0001", corrected_by="SUP", reason="x", verified_condition="stale")


def test_undo_rolls_back_counters_and_fires_rollback_hooks(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE.replace("TARGET=50", "TARGET=2"))
    calls = []
    s.register_undo_hook(lambda ep: calls.append((ep.episode_id, ep.status, ep.specimen_id)))

    def broken_hook(_ep):
        raise RuntimeError("online learner offline")

    s.register_undo_hook(broken_hook)
    assert s.undo_last().ok is False  # nothing yet

    s.record_episode(accepted=True)
    rej = s.record_episode(accepted=False, reject_reason="quality_too_short")
    last = s.record_episode(accepted=True)
    assert s.progress().complete is True

    res = s.undo_last()
    assert res.undone.episode_id == last.episode_id and res.undone.status == "undone"
    assert res.hook_errors and "online learner offline" in res.hook_errors[0]
    prog = s.progress()
    assert (prog.accepted, prog.complete, prog.next_specimen_id) == (1, False, "B20261225-01-S0002")
    assert prog.today_accepted == 1 and prog.today_undone == 1
    assert calls[-1] == (last.episode_id, "undone", "B20261225-01-S0002")

    res2 = s.undo_last()
    assert res2.undone.episode_id == rej.episode_id and res2.undone.specimen_id is None
    assert s.progress().rejected == 0
    # The re-recorded specimen reuses the freed specimen ID.
    assert s.record_episode(accepted=True).specimen_id == "B20261225-01-S0002"
    assert s.progress().complete is True


def test_supervisor_verification(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    e1 = s.record_episode(accepted=True)
    signoff = s.supervisor_verify("SUP-1", note="spot check OK")
    assert signoff["supervisor_id"] == "SUP-1" and signoff["at_utc"]
    s.supervisor_verify("SUP-2", specimen_ids=[e1.specimen_id])
    assert s.specimen(e1.specimen_id).supervisor_verification["supervisor_id"] == "SUP-2"
    assert len(s.batch_summary("B20261225-01")["supervisor_signoffs"]) == 2
    with pytest.raises(ValueError):
        s.supervisor_verify("")
    with pytest.raises(KeyError):
        s.supervisor_verify("SUP-1", specimen_ids=["B20261225-01-S0999"])


# ---------------------------------------------------------------------------
# HARD INVARIANT: model predictions are never ground truth
# ---------------------------------------------------------------------------


def test_refuses_model_prediction_as_ground_truth(tmp_path: Path):
    for prov in ("model_prediction", "MODEL_PREDICTION", "pseudo_label", "self_training", "model_v3"):
        with pytest.raises(ValueError):
            validate_ground_truth_provenance(prov)
    with pytest.raises(ValueError):
        _task(label_provenance="model_prediction")
    with pytest.raises(ValueError):
        parse_batch_code(PIPE_CODE + "|PROV=model_prediction")

    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    ep = s.record_episode(accepted=True, model_prediction={"label": "verified_stale", "confidence": 0.93})
    # Prediction is logged separately for evaluation, ground truth stays the verified batch condition.
    assert ep.model_prediction_before_update == {"label": "verified_stale", "confidence": 0.93}
    assert ep.ground_truth_label == "verified_fresh"
    with pytest.raises(ValueError):
        s.set_ground_truth(ep.specimen_id, "verified_stale", provenance="model_prediction", set_by="auto")
    with pytest.raises(ValueError):
        s.correct_specimen(ep.specimen_id, corrected_by="bot", reason="model says so",
                           verified_condition="verified_stale", provenance="model_prediction")
    assert s.specimen(ep.specimen_id).ground_truth_label == "verified_fresh"
    ok = s.set_ground_truth(ep.specimen_id, "verified_stale", provenance="lab_reference_test", set_by="LAB-1")
    assert ok.ground_truth_label == "verified_stale" and ok.label_provenance == "lab_reference_test"


def test_tampered_journal_with_model_prediction_provenance_fails_loudly(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    s.record_episode(accepted=True)
    lines = s.journal_path.read_text(encoding="utf-8").splitlines()
    ev = json.loads(lines[-1])
    ev["seq"] = 99
    ev["payload"]["episode"]["label_provenance"] = "model_prediction"
    with s.journal_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ev) + "\n")
    with pytest.raises(ValueError):
        _session(tmp_path)


# ---------------------------------------------------------------------------
# Durability: restart, crash-replay, torn writes, day rollover
# ---------------------------------------------------------------------------


def test_restart_persistence_reload_without_losing_progress(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    for _ in range(12):
        s.record_episode(accepted=True)
    s.record_episode(accepted=False, reject_reason="quality_too_light")
    s.supervisor_verify("SUP-1")
    before = s.progress()

    s2 = _session(tmp_path)
    after = s2.progress()
    assert after == before
    assert after.accepted == 12 and after.rejected == 1 and after.next_specimen_id == "B20261225-01-S0013"
    assert s2.active_task.verified_condition is VerifiedCondition.FRESH
    assert s2.record_episode(accepted=True).specimen_id == "B20261225-01-S0013"


def test_crash_between_journal_and_snapshot_is_replayed(tmp_path: Path):
    s = _session(tmp_path)
    s.select_from_code(PIPE_CODE)
    s.record_episode(accepted=True)
    stale_snapshot = s.state_path.read_text(encoding="utf-8")
    s.record_episode(accepted=True)
    s.record_episode(accepted=False, reject_reason="quality_too_short")
    # Simulate power cut after the fsync'd journal append but before the snapshot write.
    s.state_path.write_text(stale_snapshot, encoding="utf-8")
    with s.journal_path.open("a", encoding="utf-8") as fh:
        fh.write('{"schema": "paxini_batch_collection_event_v1", "seq": 9')  # torn tail line
    s2 = _session(tmp_path)
    assert s2.recovered_events == 2 and s2.skipped_corrupt_lines == 1
    p = s2.progress()
    assert (p.accepted, p.rejected, p.next_specimen_id) == (2, 1, "B20261225-01-S0003")

    # Snapshot lost entirely -> full journal replay.
    s2.state_path.unlink()
    p3 = _session(tmp_path).progress()
    assert (p3.accepted, p3.rejected) == (2, 1)


def test_todays_progress_rolls_over_by_day_but_batch_progress_continues(tmp_path: Path):
    clock = _Clock(datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc))
    day = lambda dt: dt.strftime("%Y-%m-%d")  # noqa: E731
    s = _session(tmp_path, clock=clock, local_day_fn=day)
    s.select_from_code(PIPE_CODE)
    s.record_episode(accepted=True)
    s.record_episode(accepted=False)
    assert (s.progress().today_accepted, s.progress().today_rejected) == (1, 1)
    clock.advance(days=1)
    p = s.progress()
    assert (p.today, p.today_accepted, p.today_rejected, p.accepted) == ("2026-12-26", 0, 0, 1)
    s.record_episode(accepted=True)
    clock.advance(minutes=1)
    s2 = _session(tmp_path, clock=clock, local_day_fn=day)
    assert (s2.progress().today_accepted, s2.progress().accepted) == (1, 2)
