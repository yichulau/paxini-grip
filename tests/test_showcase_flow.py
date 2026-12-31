"""CES showcase UX (WS-E): 8-stage flow, modes, honest reveal, REPLAY labelling, finger layouts.

Recorded tactile data comes from the real GEN4 fixtures in tests/fixtures/recorded_tactile (WS-A, PR #22).
ModelOutput objects built by hand below exercise UI rules only; the end-to-end tests run the shipped model.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from paxini_grip import showcase_flow as sf
from paxini_grip import showcase_rerun as sr
from paxini_grip.showcase_flow import (
    CalibrationEvidence,
    DataSource,
    FingerConfiguration,
    GateDecision,
    InvalidTransition,
    ModelOutput,
    PredictionOutcome,
    Provenance,
    ShowcaseConfigError,
    ShowcaseMode,
    ShowcaseSession,
    ShowcaseStage as S,
)

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "recorded_tactile"
MODEL = REPO / "models" / "bakery_tacnet_v2.npz"
CLASSES = (
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
)
CLASS_WORDS = ("Croissant", "Soft Bun", "White Sandwich Bread", "Fresh", "Stale")


@pytest.fixture(scope="module")
def identity():
    return sf.verify_showcase_model(MODEL)


@pytest.fixture(scope="module")
def croissant():
    return sf.load_recorded_fixture(FIXTURES / "croissant_fresh_4f.npz")


@pytest.fixture(scope="module")
def soft_bun():
    return sf.load_recorded_fixture(FIXTURES / "soft_bun_fresh_4f.npz")


def probs(top: str, p_top: float, runner: str | None = None, p_runner: float = 0.0) -> dict:
    rest = [c for c in CLASSES if c not in (top, runner)]
    remaining = max(0.0, 1.0 - p_top - p_runner)
    out = {c: remaining / len(rest) for c in rest}
    out[top] = p_top
    if runner:
        out[runner] = p_runner
    return out


def confident(cls: str = "croissant|verified_fresh", p: float = 0.9) -> ModelOutput:
    return ModelOutput(probs(cls, p), False, 5.0, 21.33)


def session_for(fixture, mode="A", product=None, identity_=None):
    touch, health, source = fixture
    return ShowcaseSession(mode, identity_, health, product=product, replay=source), touch


def run_touch(session, touch, output):
    session.contact_onset()
    assert session.contact_release(touch) is not None
    return session.analyse(output)


def no_class_words(text: str, allowed: tuple = ()) -> None:
    for word in CLASS_WORDS:
        if word in allowed:
            continue
        assert word not in text, f"{word!r} must not appear on an abstaining card:\n{text}"


# --------------------------------------------------------------------------- stage transitions


def test_full_eight_stage_path_and_reset(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    assert s.stage is S.READY
    s.start()
    assert s.stage is S.AWAITING_CONTACT
    assert run_touch(s, touch, confident()) is S.REVEAL
    assert s.reveal.outcome is PredictionOutcome.CONFIDENT
    s.show_measured_characteristics()
    assert s.stage is S.MEASURED_CHARACTERISTICS
    s.request_reset()
    assert s.stage is S.RESET and s.touches == [] and s.reveal is None
    assert s.complete_reset() is S.AWAITING_CONTACT
    assert s.demonstration == 2
    visited = [h.target for h in s.history]
    assert visited == [S.AWAITING_CONTACT, S.LIVE_CONTACT, S.ANALYSING, S.REVEAL, S.MEASURED_CHARACTERISTICS, S.RESET, S.AWAITING_CONTACT]


def test_invalid_transitions_raise(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    with pytest.raises(InvalidTransition):
        s.contact_onset()
    with pytest.raises(InvalidTransition):
        s.request_reset()
    s.start()
    with pytest.raises(InvalidTransition):
        s.analyse(confident())
    with pytest.raises(InvalidTransition):
        s.show_measured_characteristics()
    with pytest.raises(InvalidTransition):
        s.finish_early()


def test_uncertain_requests_another_touch_then_reveals_uncertain(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    s.start()
    weak = ModelOutput(probs("croissant|verified_fresh", 0.42, "croissant|verified_stale", 0.38), False, 6.0, 21.33)
    assert run_touch(s, touch, weak) is S.REQUEST_TOUCH
    assert "one more" in s.notice
    assert run_touch(s, touch, weak) is S.REVEAL
    assert s.reveal.outcome is PredictionOutcome.UNCERTAIN


def test_finish_early_reveals_with_touches_so_far_only_after_minimum(identity, croissant):
    s, touch = session_for(croissant, mode="C", identity_=identity)
    s.start()
    run_touch(s, touch, confident())
    with pytest.raises(InvalidTransition):
        s.finish_early()
    s2, _ = session_for(croissant, identity_=identity)
    s2.start()
    weak = ModelOutput(probs("croissant|verified_fresh", 0.40, "croissant|verified_stale", 0.39), False, 6.0, 21.33)
    run_touch(s2, touch, weak)
    card = s2.finish_early("test")
    assert s2.stage is S.REVEAL and card.outcome is PredictionOutcome.UNCERTAIN


def test_hardware_fault_returns_to_stage_one_and_drops_touches(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    s.start()
    s.contact_onset()
    s.contact_release(touch)
    faulty = dataclasses.replace(s.health, faults=("Index-Tip saturated",))
    s.update_health(faulty)
    assert s.stage is S.READY and s.touches == []
    assert "Hardware not ready" in s.notice
    with pytest.raises(InvalidTransition):
        s.start()


def test_brush_is_rejected_and_not_counted(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    s.start()
    s.contact_onset()
    s.reject_touch("brief brush")
    assert s.stage is S.AWAITING_CONTACT and s.progress.done == 0


# --------------------------------------------------------------------------- modes


def test_mode_b_can_never_be_blind():
    assert sf.mode_profile("B").is_blind is False
    with pytest.raises(ShowcaseConfigError):
        dataclasses.replace(sf.mode_profile("B"), is_blind=True)
    assert sf.mode_profile("A").is_blind and sf.mode_profile("C").is_blind


def test_product_rules_per_mode(identity, croissant):
    _touch, health, source = croissant
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("A", identity, health, product="croissant", replay=source)
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("C", identity, health, product="croissant", replay=source)
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("B", identity, health, replay=source)
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("B", identity, health, product="baguette", replay=source)
    ShowcaseSession("B", identity, health, product="croissant", replay=source)


def test_mode_b_wording_never_labels_the_test_blind(identity, croissant):
    s, touch = session_for(croissant, mode="B", product="croissant", identity_=identity)
    s.start()
    run_touch(s, touch, confident("croissant|verified_fresh", 0.9))
    snap = s.snapshot()
    text = "\n".join(sr.format_all_cards(snap).values())
    assert "MODE B · KNOWN-PRODUCT QUALITY INSPECTION" in text
    assert "Not a blind test" in text
    stripped = text.replace("Not a blind test", "")
    for banned in ("blind", "Blind", "BLIND", "mystery", "identified"):
        assert banned not in stripped
    assert snap.reveal.headline == "Freshness estimate: Fresh"
    assert snap.reveal.verdict == "PASS · Fresh"


def test_mode_b_renormalises_within_declared_product_but_reports_raw_probability(identity, croissant):
    s, touch = session_for(croissant, mode="B", product="croissant", identity_=identity)
    s.start()
    out = ModelOutput(probs("croissant|verified_stale", 0.6, "croissant|verified_fresh", 0.2), False, 4.0, 21.33)
    run_touch(s, touch, out)
    card = s.reveal
    assert card.outcome is PredictionOutcome.CONFIDENT and card.condition == "Stale"
    assert "60%" in card.confidence_text  # raw model probability, not the renormalised 75%


def test_mode_c_requires_three_touches_and_changes_only_before_first_touch(identity, croissant):
    s, touch = session_for(croissant, mode="C", identity_=identity)
    s.start()
    assert run_touch(s, touch, confident()) is S.REQUEST_TOUCH
    assert s.prompt.startswith("Touch 2")
    with pytest.raises(InvalidTransition):
        s.mode_change("A")


# --------------------------------------------------------------------------- honesty


@pytest.mark.parametrize(
    "output,outcome",
    [
        (ModelOutput(probs("white_sandwich_bread|verified_stale", 0.45, "soft_bun|verified_fresh", 0.40), False, 8.0, 21.33), PredictionOutcome.UNCERTAIN),
        (ModelOutput(probs("white_sandwich_bread|verified_stale", 0.97), True, 40.0, 21.33), PredictionOutcome.OUT_OF_DISTRIBUTION),
        (ModelOutput(probs("white_sandwich_bread|verified_stale", 0.97), False, 3.0, 21.33, gate=GateDecision.NOT_BREAD, gate_reason="no crumb compliance"), PredictionOutcome.NOT_BREAD),
        (ModelOutput(probs("white_sandwich_bread|verified_stale", 0.97), False, 3.0, 21.33, gate=GateDecision.UNCERTAIN), PredictionOutcome.UNCERTAIN),
        (None, PredictionOutcome.NO_MODEL_OUTPUT),
    ],
)
@pytest.mark.parametrize("mode", ["A", "C"])
def test_abstaining_outcomes_never_show_a_class_label(identity, croissant, output, outcome, mode):
    card = sf.build_reveal(sf.mode_profile(mode), identity, output, n_touches=3)
    assert card.outcome is outcome
    assert card.condition is None and card.confidence_text is None and card.product is None
    assert card.outcome in sf.ABSTAINING_OUTCOMES
    s, _ = session_for(croissant, mode=mode, identity_=identity)
    snap = dataclasses.replace(s.snapshot(), stage=S.REVEAL, reveal=card)
    text = sr.format_reveal(snap)
    assert card.headline in text
    no_class_words(text)
    for word in ("Prediction:", "Confidence:", "Model probability", "Calibrated confidence"):
        assert word not in text


def test_mode_b_abstains_when_touch_does_not_match_declared_product(identity):
    out = ModelOutput(probs("white_sandwich_bread|verified_stale", 0.92, "white_sandwich_bread|verified_fresh", 0.04), False, 3.7, 21.33)
    card = sf.build_reveal(sf.mode_profile("B"), identity, out, n_touches=1, product="soft_bun")
    assert card.outcome is PredictionOutcome.UNCERTAIN
    assert card.verdict == "WARN · Inconclusive — re-test"
    assert card.product == "Soft Bun"  # declared by the operator, not predicted
    text = "\n".join(card.reasons) + card.headline
    no_class_words(text, allowed=("Soft Bun",))


def test_reveal_card_refuses_to_carry_class_when_abstaining(identity):
    with pytest.raises(sf.ShowcaseError):
        sf.RevealCard(
            outcome=PredictionOutcome.UNCERTAIN,
            mode=ShowcaseMode.BLIND_IDENTIFICATION,
            headline="x",
            product=None,
            product_declared=False,
            condition="Stale",
            confidence_text=None,
            reasons=(),
            verdict=None,
            ood_text=None,
            n_touches=1,
            model_label=identity.label,
        )


def test_confidence_text_follows_evidence_level(identity):
    assert sf.confidence_text(CalibrationEvidence.RELIABILITY_VERIFIED, 0.81) == "Calibrated confidence 81%"
    assert "reliability not verified" in sf.confidence_text(CalibrationEvidence.TEMPERATURE_SCALED, 0.81)
    assert sf.confidence_text(CalibrationEvidence.UNCALIBRATED, 0.81) is None
    assert identity.calibration is CalibrationEvidence.TEMPERATURE_SCALED
    uncal = dataclasses.replace(identity, calibration=CalibrationEvidence.UNCALIBRATED)
    card = sf.build_reveal(sf.mode_profile("A"), uncal, confident(), n_touches=1)
    assert card.outcome is PredictionOutcome.CONFIDENT and card.confidence_text is None


def test_model_identity_reports_evidence_honestly(identity):
    assert identity.generation == 5 and identity.ood_threshold == pytest.approx(21.3335)
    assert identity.non_bread_rejection_validated is False
    assert identity.heldout_accuracy(ShowcaseMode.BLIND_IDENTIFICATION, 4)[0] == pytest.approx(0.7415)
    assert identity.heldout_accuracy(ShowcaseMode.BLIND_IDENTIFICATION, 2)[0] == pytest.approx(0.692)
    assert identity.heldout_accuracy(ShowcaseMode.KNOWN_PRODUCT_QA, 4)[0] == pytest.approx(0.8906)
    assert identity.heldout_accuracy(ShowcaseMode.ACTIVE_EXPLORATION, 3) is None


def test_missing_model_refuses_to_start(tmp_path):
    with pytest.raises(sf.ShowcaseModelError, match="never falls back"):
        sf.verify_showcase_model(tmp_path / "missing.npz")


# --------------------------------------------------------------------------- WS-A abstention gate


def _blind_pred(cls="white_sandwich_bread|verified_stale", p=0.93, *, dist=4.0, summary=None, runner=None, p_runner=0.0):
    pr = probs(cls, p, runner, p_runner)
    return SimpleNamespace(
        predicted_class=cls,
        confidence=p,
        probabilities=pr,
        is_ood=False,
        ood_distance=dist,
        ood_threshold=21.3335,
        summary=summary or {},
        source="tacnet_v2_spatial",
    )


def test_ws_a_gate_is_consumed_not_reimplemented():
    from paxini_grip import challenge_runner

    assert sf.evaluate_ws_a_gate.__module__ == "paxini_grip.showcase_flow"
    ok = _blind_pred(dist=4.0)
    ref = challenge_runner.evaluate_bread_abstention(ok, peak_area_mm2=70.0)
    gate, reason = sf.evaluate_ws_a_gate(ok, peak_area_mm2=70.0)
    assert ref.verdict == "BREAD" and gate is GateDecision.ACCEPT and reason == ""
    rigid = _blind_pred(dist=12.0)  # beyond the stale-white-bread class limit
    gate, reason = sf.evaluate_ws_a_gate(rigid, peak_area_mm2=70.0)
    assert gate is GateDecision.NOT_BREAD and "class_ood" in reason
    assert reason == "; ".join(challenge_runner.evaluate_bread_abstention(rigid, peak_area_mm2=70.0).reasons)
    ambiguous = _blind_pred("croissant|verified_fresh", 0.45, runner="croissant|verified_stale", p_runner=0.40)
    assert sf.evaluate_ws_a_gate(ambiguous, peak_area_mm2=70.0)[0] is GateDecision.UNCERTAIN


def test_gate_not_bread_overrides_a_confident_softmax(identity):
    out = sf.model_output_from_prediction(_blind_pred(dist=12.0), gate=GateDecision.NOT_BREAD, gate_reason="class_ood(12.00>8.15)")
    card = sf.build_reveal(sf.mode_profile("A"), identity, out, n_touches=1)
    assert card.outcome is PredictionOutcome.NOT_BREAD
    assert any("class_ood" in r for r in card.reasons)
    assert "WS-A abstention gate" in card.gate_source


def test_fusion_rejects_on_any_not_bread_but_per_touch_uncertain_does_not_veto():
    acc = ModelOutput(probs("croissant|verified_fresh", 0.9), False, 4.0, 21.3, gate=GateDecision.ACCEPT)
    nb = ModelOutput(probs("croissant|verified_fresh", 0.9), False, 4.0, 21.3, gate=GateDecision.NOT_BREAD)
    unc = ModelOutput(probs("croissant|verified_fresh", 0.6, "croissant|verified_stale", 0.35), False, 4.0, 21.3, gate=GateDecision.UNCERTAIN)
    assert sf.fuse_model_outputs([acc, nb, acc]).gate is GateDecision.NOT_BREAD
    assert sf.fuse_model_outputs([acc, unc, acc]).gate is GateDecision.ACCEPT
    assert sf.fuse_model_outputs([acc, ModelOutput(probs("croissant|verified_fresh", 0.9), False)]).gate is None


# --------------------------------------------------------------------------- REPLAY labelling


def test_replay_banner_is_derived_from_source_and_on_every_audience_card(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    assert croissant[2].provenance is Provenance.RECORDED and croissant[2].sha256_verified
    s.start()
    run_touch(s, touch, confident())
    cards = sr.format_all_cards(s.snapshot())
    banner = "REPLAY · RECORDED SESSION"
    assert banner in cards["header"].splitlines()[2]
    assert cards["reveal"].startswith(f"**`{banner}`**")
    s.show_measured_characteristics()
    s.request_reset()
    assert sr.format_reveal(s.snapshot()).startswith(f"**`{banner}`**")
    assert sr.view_suffix(s.snapshot()) == " · REPLAY"


def test_replay_cannot_be_unlabelled(identity, croissant):
    _touch, health, source = croissant
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("A", identity, health, replay=None)
    live = dataclasses.replace(health, source=DataSource.LIVE, calibrated=True, firmware="ADAPTER_FW02.40")
    with pytest.raises(ShowcaseConfigError):
        ShowcaseSession("A", identity, live, replay=source)
    s = ShowcaseSession("A", identity, live)
    text = "\n".join(sr.format_all_cards(s.snapshot()).values())
    assert "REPLAY" not in text and sr.view_suffix(s.snapshot()) == ""


def test_tampered_or_synthetic_fixture_changes_the_banner(tmp_path):
    shutil.copy(FIXTURES / "croissant_fresh_4f.npz", tmp_path / "croissant_fresh_4f.npz")
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    entry["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _t, _h, src = sf.load_recorded_fixture(tmp_path / "croissant_fresh_4f.npz")
    assert src.provenance is Provenance.UNVERIFIED and src.banner == "REPLAY · PROVENANCE UNVERIFIED"
    entry["provenance"] = "synthetic"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _t, _h, src = sf.load_recorded_fixture(tmp_path / "croissant_fresh_4f.npz")
    assert src.banner == "REPLAY · SYNTHETIC FIXTURE — NOT A REAL RECORDING"


# --------------------------------------------------------------------------- finger layouts


def test_imrl_layout_from_fixture(croissant):
    f = croissant[0].fingers
    assert f.names == ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    assert f.layout_code == "IMRL" and not f.is_derived
    assert f.label == "IMRL · 4 fingers · Index-Tip, Middle-Tip, Ring-Tip, Little-Tip · 85 taxels each"
    assert sr.dome_layout(f) == ("grid", 2)


def test_timr_layout_from_fixture(soft_bun):
    f = soft_bun[0].fingers
    assert f.layout_code == "TIMR"
    assert f.profile_name == "Four-finger glove · Thumb, Index, Middle, Ring"
    assert sr.dome_layout(f) == ("grid", 2)


@pytest.mark.parametrize("fixture,source_code", [("croissant_stale_4f.npz", "IMRL"), ("soft_bun_fresh_4f.npz", "TIMR")])
def test_two_finger_view_is_labelled_derived(identity, fixture, source_code):
    touch, health, src = sf.load_recorded_fixture(FIXTURES / fixture, fingers=("Index-Tip", "Middle-Tip"))
    f = touch.fingers
    assert f.layout_code == "IM" and f.is_derived and f.count == 2
    assert f.derived_badge == "DERIVED 2-FINGER VIEW"
    assert source_code in f.derived_detail and "Not real 2-finger hardware" in f.derived_detail
    assert src.derived_view and touch.taxels_lsb.shape[1:] == (2, 85, 3)
    assert sr.dome_layout(f) == ("horizontal", 2)
    s = ShowcaseSession("A", identity, health, replay=src)
    header = sr.format_header(s.snapshot())
    assert "DERIVED 2-FINGER VIEW" in header and "· DERIVED" in header
    live = dataclasses.replace(health, source=DataSource.LIVE, calibrated=True, firmware="fw")
    assert live.assess()[0] is sf.Readiness.NOT_READY


def test_live_layouts_come_from_board_specs():
    timr = FingerConfiguration.from_board(
        [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip"), ("Ring-Tip", "ring_tip")],
        {"Thumb-Tip": 85, "Index-Tip": 85, "Middle-Tip": 85, "Ring-Tip": 85},
    )
    assert timr.layout_code == "TIMR" and timr.detected_from == "connected board"
    im = FingerConfiguration.from_board([("Index-Tip", "a"), ("Middle-Tip", "b")], {"Index-Tip": 85, "Middle-Tip": 85})
    assert im.layout_code == "IM" and not im.is_derived
    with pytest.raises(sf.FingerConfigurationError):
        FingerConfiguration.from_board([("Index-Tip", "a")], {})


def test_touch_fingers_must_match_detected_configuration(identity, croissant):
    s, touch = session_for(croissant, identity_=identity)
    s.start()
    s.contact_onset()
    with pytest.raises(ShowcaseConfigError):
        s.contact_release(touch.select_fingers(["Index-Tip", "Middle-Tip"]))


# --------------------------------------------------------------------------- measurements & segmentation


def test_measured_characteristics_are_from_arrays_and_loading_phase_only(croissant):
    touch = croissant[0]
    m = sf.measure_touch(touch)
    fz_total = np.clip(np.asarray(touch.wrench_n)[:, :, 2], 0, None).sum(axis=1)
    assert m.peak_fz_n == pytest.approx(float(fz_total.max()))
    assert m.peak_index == int(np.argmax(fz_total))
    assert len(m.per_finger) == 4
    wr = np.asarray(touch.wrench_n).copy()
    tail = np.arange(m.peak_index + 5, m.end_index, 6)
    wr[tail, :, 2] *= 0.2  # sharp drops on the unloading ramp only
    noisy = dataclasses.replace(touch, wrench_n=wr)
    assert sf.measure_touch(noisy).loading_force_drops == m.loading_force_drops


def test_segmenter_finds_one_touch_in_each_fixture(croissant, soft_bun):
    for touch, _h, _s in (croissant, soft_bun):
        seg = sf.TouchSegmenter(touch.fingers, sample_rate_hz=touch.sample_rate_hz)
        events = [e for fr in touch.frames() if (e := seg.push(fr))]
        tail = seg.flush()
        events += [tail] if tail else []
        assert [e.kind for e in events] == [sf.SegmentKind.ONSET, sf.SegmentKind.RELEASE]
        rec = events[1].recording
        assert rec.fingers == touch.fingers and rec.n_frames >= 0.9 * touch.n_frames


def test_segmenter_rejects_a_brief_brush(croissant):
    touch = croissant[0]
    seg = sf.TouchSegmenter(touch.fingers, min_contact_s=0.2)
    brush = touch.window(0, 8)
    idle = sf.SensorFrame(0.0, np.zeros_like(touch.taxels_lsb[0]), np.zeros_like(touch.wrench_n[0]))
    events = [seg.push(fr) for fr in brush.frames()]
    events += [seg.push(dataclasses.replace(idle, t_s=float(brush.timestamps_s[-1]) + 0.01 * (k + 1))) for k in range(10)]
    kinds = [e.kind for e in events if e]
    assert kinds == [sf.SegmentKind.ONSET, sf.SegmentKind.REJECT]


def test_live_board_snapshot_conversion_keeps_layout_order():
    fingers = FingerConfiguration.from_board([("Index-Tip", "i"), ("Middle-Tip", "m")], {"Index-Tip": 85, "Middle-Tip": 85})
    board = SimpleNamespace(board_idx=0)
    binding = {"Index-Tip": (board, "Index-Tip"), "Middle-Tip": (board, "Middle-Tip")}
    pts = [(0, 0, 0)] * 85
    pts[3] = (1, 2, 9)
    snaps = {0: (7, {"Index-Tip": (0.1, 0.2, 1.5)}, {"Index-Tip": pts})}
    coords = {n: np.zeros((85, 3)) for n in fingers.names}
    frame = sr.frame_from_board_snapshots(1.25, fingers, binding, snaps, coords)
    assert frame.taxels_lsb.shape == (2, 85, 3) and tuple(frame.taxels_lsb[0, 3]) == (1, 2, 9)
    assert tuple(frame.wrench_n[1]) == (0.0, 0.0, 0.0) and frame.wrench_n[0, 2] == pytest.approx(1.5)


# --------------------------------------------------------------------------- end-to-end replay with the shipped model


def _replay(name: str, tmp_path: Path):
    out = tmp_path / f"{name}.rrd"
    director = sr.record_replay_rrd(sr.scenario_by_name(name), out, fixture_dir=FIXTURES, model_path=MODEL)
    assert out.is_file() and out.stat().st_size > 10_000
    return director


def _reveal_of(director):
    reveals = [h for h in director.session.history if h.target is S.REVEAL]
    assert len(reveals) == 1
    return reveals[0].reason


def test_e2e_replay_mode_a_imrl_real_model_reveal_and_reset(tmp_path):
    d = _replay("mode_a_imrl_croissant_fresh", tmp_path)
    assert d.reveals[-1].headline == "Croissant · Fresh"
    stages = [int(st) for _t, st, _r in d.stage_log]
    assert stages == [1, 2, 3, 4, 6, 7, 8, 2]
    assert _reveal_of(d) == "CONFIDENT"
    assert d.session.demonstration == 2 and d.session.touches == []


def test_e2e_replay_derived_two_finger_real_model(tmp_path):
    d = _replay("mode_a_im_derived_croissant_stale", tmp_path)
    assert d.session.health.fingers.is_derived
    assert _reveal_of(d) == "CONFIDENT"


def test_e2e_replay_abstention_is_a_real_model_output_not_scripted(tmp_path, identity):
    d = _replay("mode_b_abstain_declared_soft_bun_on_white_bread", tmp_path)
    assert _reveal_of(d).startswith("UNCERTAIN")
    # Re-derive the same decision from the shipped model directly.
    from paxini_grip.tacnet_v2 import load_tactile_model

    touch, _h, _s = sf.load_recorded_fixture(FIXTURES / "white_bread_stale_4f.npz")
    out = sf.make_model_predictor(load_tactile_model(MODEL))(touch)
    assert sum(p for c, p in out.probabilities.items() if c.startswith("soft_bun|")) < 0.5
    card = sf.build_reveal(sf.mode_profile("B"), identity, out, n_touches=1, product="soft_bun")
    assert card.outcome is PredictionOutcome.UNCERTAIN


def test_e2e_replay_ws_a_gate_not_bread_is_real(tmp_path):
    d = _replay("mode_a_im_derived_croissant_fresh_gate_not_bread", tmp_path)
    assert _reveal_of(d) == "NOT_BREAD"
    card = d.reveals[-1]
    assert card.outcome is PredictionOutcome.NOT_BREAD
    text = sr.format_reveal(dataclasses.replace(d.session.snapshot(), stage=S.REVEAL, reveal=card))
    assert "NOT BREAD" in text and "class_ood" in text
    no_class_words(text)


def test_e2e_replay_mode_c_never_reveals_below_minimum(tmp_path):
    d = _replay("mode_c_imrl_multitouch_progress", tmp_path)
    assert d.session.stage is S.REQUEST_TOUCH and d.session.reveal is None
    assert "No prediction is revealed" in d.session.notice
    assert all(st is not S.REVEAL for _t, st, _r in d.stage_log)
