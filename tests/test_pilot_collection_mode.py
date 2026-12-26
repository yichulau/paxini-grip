"""Section 6 — Collection-First Pilot Mode regression tests.

Covers:
  1. ``pilot_collection=True`` is the safe default everywhere (controller, dataset sink,
     ``run_worker_mode``, CLI) and ``--pilot-collection`` / ``--no-pilot-collection`` parse.
  2. EN / 中文 / BM Rerun HUD banner states the collection objective and that live model
     predictions are EXPERIMENTAL FEEDBACK ONLY.
  3. Autonomous production PASS / FAIL decisions are strictly disabled
     (``autonomous_decision_allowed=False``, ``decision_mode="experimental_feedback_only"``)
     in pilot mode and for unverified models — in predictions, journal, ``_meta.json``,
     HUD, event log and session metadata.

Unit tests drive ``WorkerModeController`` with synthetic ``HardwareFrameSample`` objects; the
live runner (``run_worker_mode``) has no synthetic data path (real hardware only).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from paxini_grip.batch_collection import BatchCollectionSession
from paxini_grip.cli import build_parser
from paxini_grip.i18n import CATALOG, SUPPORTED_LANGUAGES, missing_translations, t
from paxini_grip.rerun_ui import (
    WorkerHudSnapshot,
    format_worker_admin_markdown,
    format_worker_model_feedback,
    format_worker_pilot_banner_markdown,
    format_worker_status_markdown,
)
from paxini_grip.worker_hardware import HardwareFrameSample
from paxini_grip.worker_mode import (
    DECISION_MODE_EXPERIMENTAL,
    PRODUCTION_VERDICT_KEYS,
    SESSION_POLICY_FILENAME,
    AudioFeedback,
    PredictionDecisionPolicy,
    WorkerDatasetSink,
    WorkerModeController,
    run_worker_mode,
    write_session_policy,
)

FINGERS = ("Thumb-Tip", "Index-Tip")
DT = 1.0 / 91.0
CODE = "PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=3"
PILOT_KEYS = ("pilot_banner_title", "pilot_banner_objective", "pilot_banner_disclaimer",
              "hud_model_feedback", "model_feedback_value")
EXPERIMENTAL_MARKERS = {
    "en": "EXPERIMENTAL FEEDBACK ONLY",
    "zh": "仅为实验性反馈",
    "ms": "MAKLUM BALAS PERCUBAAN SAHAJA",
    "id": "HANYA UMPAN BALIK UJI COBA",
}
OBJECTIVE_MARKERS = {
    "en": "independently labelled physical recordings",
    "zh": "经独立标注的真实物理记录",
    "ms": "dilabel secara bebas",
    "id": "diberi label secara independen",
}
FEEDBACK_MARKERS = {
    "en": "experimental feedback only, not a production decision",
    "zh": "仅为实验性反馈，并非生产判定",
    "ms": "maklum balas percubaan sahaja, bukan keputusan pengeluaran",
    "id": "hanya umpan balik uji coba, bukan keputusan produksi",
}
VERDICT_TOKENS = ("PASS", "REJECT", "ALERT", "WARN", "LULUS", "GAGAL")
RAW_PRED = {
    "predicted_class": "verified_stale",
    "confidence": 0.91,
    "is_ood": False,
    "qa_status": "PASS",
    "verdict": "REJECT",
    "autonomous_decision_allowed": True,  # a predictor must never be able to grant itself authority
    "decision_mode": "production_certified",
}


def _frame(t, fz=None, z=0):
    fz = fz or {}
    forces = {n: (0.0, 0.0, float(fz.get(n, 0.0))) for n in FINGERS}
    dist = {n: [(0, 0, (z if fz.get(n, 0.0) > 0 else 0))] * 85 for n in FINGERS}
    return HardwareFrameSample(timestamp_s=t, forces_n=forces, distributed_lsb=dist)


class Rig:
    def __init__(self, tmp_path: Path, **kw):
        self.session = BatchCollectionSession(tmp_path / "batch", worker_id="glove_01")
        self.saved = []
        kw.setdefault("episode_sink", lambda pinch, meta: self.saved.append((pinch, meta)) or f"/data/ep_{len(self.saved):04d}.npz")
        self.c = WorkerModeController(self.session, audio=AudioFeedback(enabled=False), **kw)
        self.t = 0.0
        self.c.on_glove_connected(FINGERS, ports=["/dev/cu.usbmodemTEST"], now=0.0)
        self.idle(3.0)
        self.c.handle_scan(CODE, now=self.t)
        self.idle(2.0)

    def step(self, fz=None, z=0):
        self.t += DT
        self.c.process_frame(_frame(self.t, fz, z=z), self.t)

    def idle(self, seconds):
        for _ in range(int(seconds / DT)):
            self.step()

    def pinch(self, peak=2.0, hold_s=0.6, z=8):
        for _ in range(int(hold_s / DT)):
            self.step({n: peak for n in FINGERS}, z=z)
        self.idle(2.0)


def _assert_experimental(obj):
    assert obj["autonomous_decision_allowed"] is False
    assert obj["decision_mode"] == DECISION_MODE_EXPERIMENTAL == "experimental_feedback_only"


# ---------------------------------------------------------------------------
# 1. Safe defaults & CLI parsing
# ---------------------------------------------------------------------------


def test_pilot_collection_is_the_safe_default_everywhere(tmp_path: Path):
    assert PredictionDecisionPolicy().pilot_collection is True
    _assert_experimental(PredictionDecisionPolicy().to_metadata())
    assert inspect.signature(run_worker_mode).parameters["pilot_collection"].default is True
    for cls in (WorkerModeController, WorkerDatasetSink):
        params = inspect.signature(cls.__init__).parameters
        assert params["pilot_collection"].default is True
        assert params["model_production_certified"].default is False
    c = WorkerModeController(BatchCollectionSession(tmp_path / "b", worker_id="w"))
    assert c.decision_policy.pilot_collection is True
    assert c.decision_policy.autonomous_decision_allowed is False
    snap = c.hud_snapshot()
    assert snap.pilot_collection is True and snap.autonomous_decision_allowed is False
    assert snap.decision_mode == "experimental_feedback_only"
    sink = WorkerDatasetSink(tmp_path / "shift")
    assert sink.decision_policy.pilot_collection is True
    assert sink.decision_policy.autonomous_decision_allowed is False
    default_snap = WorkerHudSnapshot()
    assert default_snap.pilot_collection is True and default_snap.autonomous_decision_allowed is False


def test_cli_pilot_collection_flags_parse_and_default_true():
    parser = build_parser()
    assert parser.parse_args(["worker"]).pilot_collection is True
    assert parser.parse_args(["worker", "--pilot-collection"]).pilot_collection is True
    assert parser.parse_args(["worker", "--no-pilot-collection"]).pilot_collection is False
    import argparse

    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    help_txt = sub.choices["worker"].format_help()
    assert "--pilot-collection" in help_txt and "--no-pilot-collection" in help_txt
    assert "EXPERIMENTAL FEEDBACK ONLY" in help_txt


@pytest.mark.parametrize("argv, expected", [([], True), (["--pilot-collection"], True), (["--no-pilot-collection"], False)])
def test_cli_worker_forwards_pilot_collection_to_runner(monkeypatch, argv, expected):
    import paxini_grip.worker_mode as wm

    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(wm, "run_worker_mode", fake_run)
    args = build_parser().parse_args(["worker", "--no-sync", *argv])
    args.func(args)
    assert seen["pilot_collection"] is expected


# ---------------------------------------------------------------------------
# 2. EN / 中文 / BM experimental-feedback banner
# ---------------------------------------------------------------------------


def test_pilot_banner_keys_translated_with_full_parity():
    assert missing_translations() == {}
    for lang in SUPPORTED_LANGUAGES:
        for key in PILOT_KEYS:
            assert CATALOG[lang][key].strip(), (lang, key)
        assert CATALOG[lang]["pilot_banner_disclaimer"] != CATALOG["en"]["pilot_banner_disclaimer"] or lang == "en"


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_pilot_banner_renders_objective_and_experimental_disclaimer(lang):
    snap = WorkerHudSnapshot(lang=lang)
    banner = format_worker_pilot_banner_markdown(snap)
    assert t("pilot_banner_title", lang) in banner
    assert t("pilot_banner_objective", lang) in banner
    assert t("pilot_banner_disclaimer", lang) in banner
    assert EXPERIMENTAL_MARKERS[lang] in banner
    assert OBJECTIVE_MARKERS[lang] in banner
    assert all(line.startswith(">") for line in banner.splitlines())  # non-intrusive blockquote
    status = format_worker_status_markdown(snap)
    assert banner in status
    # Banner sits under the title, above the worker status table (prominent but not blocking).
    assert status.index(banner) < status.index("| :---: |")
    for tok in VERDICT_TOKENS:
        assert tok not in banner, (lang, tok)


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_disclaimer_stays_when_pilot_off_but_model_unverified(lang):
    snap = WorkerHudSnapshot(lang=lang, pilot_collection=False, autonomous_decision_allowed=False)
    banner = format_worker_pilot_banner_markdown(snap)
    assert t("pilot_banner_disclaimer", lang) in banner
    assert t("pilot_banner_title", lang) not in banner
    certified = WorkerHudSnapshot(lang=lang, pilot_collection=False, autonomous_decision_allowed=True,
                                  decision_mode="production_certified")
    assert format_worker_pilot_banner_markdown(certified) == ""


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_model_feedback_row_is_framed_as_experimental_only(lang):
    fb = PredictionDecisionPolicy().frame_prediction(RAW_PRED)
    snap = WorkerHudSnapshot(lang=lang, model_feedback=fb)
    row = format_worker_model_feedback(snap)
    assert FEEDBACK_MARKERS[lang] in row
    assert t("condition_verified_stale", lang) in row and "91%" in row
    status = format_worker_status_markdown(snap)
    assert t("hud_model_feedback", lang) in status and row in status
    for tok in ("PASS", "REJECT"):
        assert tok not in status, (lang, tok)
    # Even a forged snapshot claiming authority keeps the experimental framing.
    forged = WorkerHudSnapshot(lang=lang, model_feedback={**fb, "autonomous_decision_allowed": True})
    assert FEEDBACK_MARKERS[lang] in format_worker_model_feedback(forged)
    assert format_worker_model_feedback(WorkerHudSnapshot(lang=lang)) is None


# ---------------------------------------------------------------------------
# 3. Hard guard: no autonomous production PASS / FAIL decisions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pilot, certified, allowed",
    [(True, False, False), (True, True, False), (False, False, False), (False, True, True)],
)
def test_policy_matrix_only_non_pilot_certified_may_decide(pilot, certified, allowed):
    pol = PredictionDecisionPolicy(pilot_collection=pilot, model_production_certified=certified)
    assert pol.autonomous_decision_allowed is allowed
    framed = pol.frame_prediction(RAW_PRED)
    assert framed["autonomous_decision_allowed"] is allowed
    assert framed["pilot_collection_mode"] is pilot
    if not allowed:
        _assert_experimental(framed)
        for k in PRODUCTION_VERDICT_KEYS:
            assert k not in framed
        assert framed["suppressed_production_verdict_fields"] == ["qa_status", "verdict"]
    else:
        assert framed["decision_mode"] == "production_certified" and framed["qa_status"] == "PASS"
    # Raw model output is preserved for offline evaluation.
    assert framed["predicted_class"] == "verified_stale" and framed["confidence"] == 0.91
    assert pol.frame_prediction(None) is None
    assert RAW_PRED["qa_status"] == "PASS"  # input never mutated


def test_policy_merge_is_fail_closed():
    authority = PredictionDecisionPolicy(pilot_collection=False, model_production_certified=True)
    assert authority.merged_with({"pilot_collection_mode": True}).autonomous_decision_allowed is False
    assert authority.merged_with({"autonomous_decision_allowed": False}).autonomous_decision_allowed is False
    assert authority.merged_with({"decision_mode": "experimental_feedback_only"}).autonomous_decision_allowed is False
    assert authority.merged_with({}).autonomous_decision_allowed is True
    # A restrictive sink can never be relaxed by permissive episode metadata.
    pilot = PredictionDecisionPolicy()
    relaxed = pilot.merged_with({"pilot_collection_mode": False, "autonomous_decision_allowed": True,
                                 "decision_mode": "production_certified", "model_production_certified": True})
    assert relaxed.autonomous_decision_allowed is False


@pytest.mark.parametrize("pilot", [True, False])
def test_controller_never_emits_autonomous_verdicts(tmp_path: Path, pilot):
    rig = Rig(tmp_path, predictor=lambda pinch: dict(RAW_PRED), pilot_collection=pilot)
    rig.pinch()
    ep = rig.session.episodes()[0]
    assert ep.accepted and ep.ground_truth_label == "verified_fresh"
    pred = ep.model_prediction_before_update
    _assert_experimental(pred)
    assert pred["pilot_collection_mode"] is pilot
    assert "qa_status" not in pred and "verdict" not in pred
    meta = rig.saved[0][1]
    assert meta["pilot_collection_mode"] is pilot
    _assert_experimental(meta)
    _assert_experimental(meta["model_prediction_before_update"])
    snap = rig.c.hud_snapshot()
    assert snap.autonomous_decision_allowed is False and snap.decision_mode == "experimental_feedback_only"
    _assert_experimental(snap.model_feedback)
    status = format_worker_status_markdown(snap)
    assert FEEDBACK_MARKERS["en"] in status and "PASS" not in status and "REJECT" not in status
    assert any("decision_mode=experimental_feedback_only" in e and "autonomous_decision_allowed=False" in e
               for e in rig.c.events)
    rig.c.undo(now=rig.t)
    assert rig.c.hud_snapshot().model_feedback is None


def test_rejected_sample_never_consults_model(tmp_path: Path):
    rig = Rig(tmp_path, predictor=lambda pinch: dict(RAW_PRED))
    rig.pinch()
    assert rig.c.hud_snapshot().model_feedback is not None
    rig.pinch(peak=24.8)  # too hard -> rejected; predictor never consulted, no new feedback produced
    assert rig.session.progress().rejected == 1
    assert len([e for e in rig.c.events if "model feedback" in e]) == 1
    rig.c.undo(now=rig.t)  # any undo clears the feedback row
    assert rig.c.hud_snapshot().model_feedback is None


def test_admin_diagnostics_show_decision_policy(tmp_path: Path):
    rig = Rig(tmp_path, admin_diagnostics=True)
    admin = format_worker_admin_markdown(rig.c.hud_snapshot())
    for frag in ("`pilot_collection_mode` | `True`", "`decision_mode` | `experimental_feedback_only`",
                 "`autonomous_decision_allowed` | `False`"):
        assert frag in admin, frag


def test_dataset_sink_records_pilot_policy_in_episode_meta(tmp_path: Path):
    sink = WorkerDatasetSink(tmp_path / "shift")
    rig = Rig(tmp_path, episode_sink=sink, predictor=lambda pinch: dict(RAW_PRED))
    rig.pinch()
    npz = Path(rig.session.episodes()[0].data_ref)
    meta = json.loads(npz.with_name(npz.stem + "_meta.json").read_text(encoding="utf-8"))
    assert meta["pilot_collection_mode"] is True
    _assert_experimental(meta)
    _assert_experimental(meta["prediction"])
    _assert_experimental(meta["model_prediction_before_update"])
    assert "qa_status" not in meta["prediction"] and "verdict" not in meta["prediction"]
    # Existing schema & provenance invariants untouched.
    assert meta["ground_truth_label"] == "verified_fresh"
    assert meta["source_provenance"] == "original_physical"
    assert meta["prediction"]["predicted_class"] == "verified_stale"


def test_certified_sink_still_fails_closed_on_pilot_episode_meta(tmp_path: Path):
    sink = WorkerDatasetSink(tmp_path / "shift", pilot_collection=False, model_production_certified=True)
    rig = Rig(tmp_path, episode_sink=sink, predictor=lambda pinch: dict(RAW_PRED))  # controller: pilot default
    rig.pinch()
    npz = Path(rig.session.episodes()[0].data_ref)
    meta = json.loads(npz.with_name(npz.stem + "_meta.json").read_text(encoding="utf-8"))
    assert meta["pilot_collection_mode"] is True
    _assert_experimental(meta)
    _assert_experimental(meta["prediction"])


def test_session_policy_metadata_written_atomically(tmp_path: Path):
    path = write_session_policy(tmp_path / "shift", PredictionDecisionPolicy(),
                                session_id="20261225_w1", worker_id="w1", model_version="v3")
    assert path.name == SESSION_POLICY_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["pilot_collection_mode"] is True
    _assert_experimental(data)
    assert data["model_production_certified"] is False
    assert data["session_id"] == "20261225_w1" and data["worker_id"] == "w1" and data["model_version"] == "v3"
    assert not list(path.parent.glob("*.tmp"))
    off = json.loads(write_session_policy(tmp_path / "shift", PredictionDecisionPolicy(pilot_collection=False)).read_text())
    assert off["pilot_collection_mode"] is False
    _assert_experimental(off)  # unverified model: still experimental feedback only


def test_live_runner_hardcodes_uncertified_model():
    src = inspect.getsource(run_worker_mode)
    assert src.count("model_production_certified=False") == 2
    assert "model_production_certified=True" not in src
