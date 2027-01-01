"""Demo readiness: recorded replay through the live challenge loop, challenger adapter, Gen 5 fallback."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.challenge_runner import DEFAULT_GEN5_BREAD_ENVELOPES, SpeechAnnouncer, run_paper_bag_challenge
from paxini_grip.demo_models import (
    GEN5_SHA256,
    DemoModelError,
    bread_envelopes_for,
    file_sha256,
    load_model_spec,
    load_with_gen5_fallback,
)
from paxini_grip.demo_replay import (
    TWO_FINGER_NAMES,
    RecordedReplayBoard,
    assign_reveals_to_episodes,
    load_fixture_episodes,
    replay_frame_sources,
    select_fingers,
)

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests/fixtures/recorded_tactile"
GEN5 = REPO / "models/bakery_tacnet_v2.npz"
CANDIDATE = REPO / "models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4.npz"
CLASSES = [
    "croissant|verified_fresh",
    "croissant|verified_stale",
    "soft_bun|verified_fresh",
    "soft_bun|verified_stale",
    "white_sandwich_bread|verified_fresh",
    "white_sandwich_bread|verified_stale",
]


class _Recorder(SpeechAnnouncer):
    def __init__(self):
        super().__init__(enabled=False)
        self.events = []

    def chime(self, cue):
        self.events.append(("chime", cue))
        return True

    def speak(self, text):
        self.events.append(("speak", text))
        return True


def _replay(tmp_path, *, challenger=None, fingers=TWO_FINGER_NAMES, model=GEN5, **kw):
    eps = [select_fingers(e, fingers) for e in load_fixture_episodes(FIXTURES)]
    board = RecordedReplayBoard(eps)
    announcer = _Recorder()
    telem = tmp_path / "telemetry.jsonl"
    rc = run_paper_bag_challenge(
        model_path=model,
        online_state_path=tmp_path / "state.npz",
        live_dataset_dir=tmp_path / "live",
        no_viewer=kw.pop("no_viewer", True),
        frozen_eval=True,
        mode="eval",
        telemetry_log_path=telem,
        frame_sources=replay_frame_sources(board),
        clock=board.clock,
        challenger_path=challenger,
        announcer=announcer,
        **kw,
    )
    rows = [json.loads(line) for line in telem.read_text().splitlines()] if telem.exists() else []
    return rc, assign_reveals_to_episodes(rows, board.windows, 0.0), announcer


def _write_adapter(tmp_path: Path, body: str) -> Path:
    (tmp_path / "adapter.py").write_text(body)
    manifest = tmp_path / "challenger.json"
    manifest.write_text(json.dumps({"schema": "paxini_demo_challenger_v1", "name": "toy", "adapter": "adapter.py"}))
    return manifest


def test_recorded_two_finger_replay_reveals_every_fixture_with_audio(tmp_path):
    rc, reveals, announcer = _replay(tmp_path)
    assert rc == 0
    assert [r["episode_id"] for r in reveals] == [e.episode_id for e in load_fixture_episodes(FIXTURES)]
    assert all(set(r["per_finger_peak_fz_n"]) == set(TWO_FINGER_NAMES) for r in reveals)
    # every squeeze ends in exactly one spoken verdict and at least one chime
    assert sum(kind == "speak" for kind, _ in announcer.events) == len(reveals)
    assert {cue for kind, cue in announcer.events if kind == "chime"} <= {"pass", "reject", "warn"}
    # the two confidently-revealed fixtures are correct
    confident = [r for r in reveals if r["decision"] not in ("not_bread", "uncertain", "unknown")]
    assert confident and all(r["decision"] == r["truth"] for r in confident)
    assert file_sha256(GEN5) == GEN5_SHA256


def test_side_by_side_challenger_in_telemetry_and_rerun(tmp_path):
    rrd = tmp_path / "demo.rrd"
    rc, reveals, _ = _replay(tmp_path, challenger=str(CANDIDATE), no_viewer=False, rrd_out=rrd)
    assert rc == 0 and len(reveals) == 4
    for r in reveals:
        cmp_ = r["compare"]
        assert cmp_["primary_label"] == "Gen 5"
        assert cmp_["challenger_top"] in CLASSES
        assert cmp_["agree"] == (cmp_["primary_verdict"] == cmp_["challenger_verdict"])
        # the primary model alone drives the decision
        assert r["source"] == "tacnet_v2_spatial"
    assert rrd.exists() and rrd.stat().st_size > 0


def test_generic_adapter_challenger_gets_the_live_episode_tensors(tmp_path):
    manifest = _write_adapter(
        tmp_path,
        "import numpy as np\n"
        f"CLASSES = {CLASSES!r}\n"
        "class M:\n"
        "    class_names = CLASSES\n"
        "    def predict_proba(self, ep):\n"
        "        assert ep.x_spatial.shape == (10, 85) and ep.finger_names == ('Index-Tip', 'Middle-Tip')\n"
        "        return np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.75])\n"
        "def load_challenger(checkpoint, manifest):\n"
        "    return M()\n",
    )
    loaded = load_model_spec(manifest)
    assert loaded.kind == "adapter" and not loaded.is_gen5
    rc, reveals, _ = _replay(tmp_path, challenger=str(manifest))
    assert rc == 0 and len(reveals) == 4
    assert all(r["compare"]["challenger_top"] == "white_sandwich_bread|verified_stale" for r in reveals)
    assert all(r["compare"]["challenger_confidence_pct"] == 75.0 for r in reveals)


def test_failing_challenger_never_stops_the_gen5_demo(tmp_path):
    manifest = _write_adapter(
        tmp_path,
        f"class M:\n    class_names = {CLASSES!r}\n"
        "    def predict_proba(self, ep):\n        raise RuntimeError('boom')\n"
        "def load_challenger(checkpoint, manifest):\n    return M()\n",
    )
    rc, reveals, _ = _replay(tmp_path, challenger=str(manifest))
    assert rc == 0 and len(reveals) == 4
    assert all("compare" not in r for r in reveals)
    rc, reveals, _ = _replay(tmp_path / "missing", challenger=str(tmp_path / "nope.npz"))
    assert rc == 0 and len(reveals) == 4


def test_gen5_fallback_and_aliases(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a checkpoint")
    for spec in (str(tmp_path / "missing.npz"), str(bad), None, "gen5"):
        model, warning = load_with_gen5_fallback(spec)
        assert model.is_gen5 and model.sha256 == GEN5_SHA256
        assert (warning is None) == (spec in (None, "gen5"))
    with pytest.raises(DemoModelError):
        load_model_spec(bad)


def test_gen5_envelopes_only_apply_to_gen5():
    gen5 = load_model_spec("gen5")
    assert bread_envelopes_for(gen5) is DEFAULT_GEN5_BREAD_ENVELOPES
    other = bread_envelopes_for(load_model_spec(CANDIDATE))
    relaxed = bread_envelopes_for(gen5, class_ood_caps=False)
    for env in (other, relaxed):
        assert set(env) == set(DEFAULT_GEN5_BREAD_ENVELOPES)
        for k, v in env.items():
            assert math.isinf(v.max_ood_distance)
            assert v.min_force_norm_compliance == DEFAULT_GEN5_BREAD_ENVELOPES[k].min_force_norm_compliance


def test_no_class_ood_caps_only_changes_class_ood_abstentions(tmp_path):
    _, strict, _ = _replay(tmp_path / "a")
    _, relaxed, _ = _replay(tmp_path / "b", class_ood_caps=False)
    for s, r in zip(strict, relaxed):
        assert s["top_candidate"] == r["top_candidate"]
        if s["decision"] == "not_bread" and {x.split("(")[0] for x in s["abstention_reasons"]} == {"class_ood"}:
            assert r["decision"] != "not_bread"
        elif s["decision"] != "not_bread":
            assert r["decision"] == s["decision"]


def test_replay_board_steps_recorded_frames_exactly():
    eps = [select_fingers(e, TWO_FINGER_NAMES) for e in load_fixture_episodes(FIXTURES)[:1]]
    board = RecordedReplayBoard(eps, rest_s=0.1)
    seen = []
    while not board.replay_exhausted:
        t = board.clock()
        _, forces, dist = board.snapshot()
        seen.append((t, forces["Middle-Tip"][2], len(dist["Index-Tip"])))
    n_rest = int(round(0.1 * 91))
    recorded = eps[0].wrench[:, 1, 2]
    assert [s[1] for s in seen[n_rest : n_rest + len(recorded)]] == pytest.approx(list(recorded))
    assert all(s[1] == 0.0 for s in seen[:n_rest] + seen[n_rest + len(recorded) :])
    assert all(b[0] >= a[0] for a, b in zip(seen, seen[1:]))
    assert {s[2] for s in seen} == {85}


def test_replay_check_refuses_frozen_holdout(tmp_path):
    spec = importlib.util.spec_from_file_location("demo_replay_check", REPO / "scripts/demo_replay_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit, match="frozen holdout"):
        mod.load_split_episodes(
            REPO / "reports/ws_b/manifests/partition_6class_conservative_f5e872b4.json",
            "untouched_final_holdout",
            tmp_path,
            tmp_path / "locator.json",
            None,
        )


def test_glove_demo_cli_replay_falls_back_to_gen5(tmp_path, monkeypatch, capsys):
    from paxini_grip.cli import main

    monkeypatch.chdir(tmp_path)
    telem = tmp_path / "t.jsonl"
    main([
        "glove-demo", "--replay", str(FIXTURES), "--model", "missing.npz", "--challenger", str(CANDIDATE),
        "--no-viewer", "--no-audio", "--telemetry-log", str(telem),
    ])
    out = capsys.readouterr().out
    assert "FALLING BACK TO GEN 5" in out and "verified Gen 5" in out
    rows = [json.loads(line) for line in telem.read_text().splitlines()]
    assert len(rows) == 4 and all("compare" in r for r in rows)
    assert np.isfinite([r["confidence_pct"] for r in rows]).all()


def test_realtime_replay_waits_for_recorded_frame_times():
    eps = [select_fingers(e, TWO_FINGER_NAMES) for e in load_fixture_episodes(FIXTURES)[:1]]
    board = RecordedReplayBoard(eps, rest_s=0.5, realtime=True)
    seq1, _, _ = board.snapshot()
    seq2, _, _ = board.snapshot()
    assert seq1 == seq2 == 1  # next frame is ~11 ms away
