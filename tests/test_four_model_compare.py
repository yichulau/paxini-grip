"""Tests for the 4-model frozen side-by-side comparison runner (`paxini-grip compare-models`)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.cli import build_parser
from paxini_grip.episode_qc import compute_raw_tactile_sha256
from paxini_grip.four_model_compare import (
    CAVEAT_BANNER_MARKDOWN,
    DATASET_ROLE_EVALUATION_ONLY,
    DEFAULT_FOUR_MODEL_SPECS,
    DEFAULT_SPLIT_MANIFEST_PATH,
    EVAL_PURPOSE,
    NOT_BREAD_LABEL,
    PREPROCESSING_GEN5_RAW,
    PREPROCESSING_WS_D_DEFENDED,
    UNCERTAIN_LABEL,
    CompareModelSpec,
    EvaluationSessionStore,
    FourModelRerunLogger,
    FourModelSessionMetrics,
    HardwareContentionError,
    HardwareOwnerLock,
    HoldoutGuardError,
    LivePinchCaptureBuffer,
    ManifestVerificationError,
    ModelPinchEvaluation,
    RawCapturedPinch,
    SessionExistsError,
    _parse_lock_pid_strict,
    _pid_confirmed_dead,
    check_hardware_contention,
    compute_file_sha256,
    evaluate_pinch_across_models,
    evaluate_single_model_on_pinch,
    format_manifest_table_markdown,
    format_model_panel_markdown,
    format_terminal_comparison_table,
    load_holdout_sha_guard_set,
    load_manifest_specs,
    load_replay_episodes,
    process_live_pinch_blind_then_reveal,
    prompt_operator_ground_truth,
    run_four_model_compare,
    verify_and_load_model_manifest,
)
from paxini_grip.shortcut_defences import apply_shortcut_defences, resolve_index_middle_strict
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_DISPLAY_NAMES, DEFAULT_BAKERY_JOINT_CLASSES

HF_CACHED_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "paxini-hf-shared"
    / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
    / "snapshots"
    / "f5e872b406ffda029930e7fd7c828658adadd386"
)


def _synthetic_pinch_arrays(n_fingers: int = 4, n_frames: int = 120, seed: int = 42, baseline_bias: float = 0.0):
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.0, n_frames / 91.0, n_frames, dtype=np.float64)
    profile = np.zeros(n_frames, dtype=np.float32)
    profile[15:105] = (np.sin(np.linspace(0.0, np.pi, 90)) ** 1.4).astype(np.float32)
    taxels = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.float32)
    for fi in range(n_fingers):
        active_ids = np.arange(8 + fi * 4, 34 + fi * 4) % 85
        for tid in active_ids:
            taxels[:, fi, tid, 2] = profile * (28.0 + rng.uniform(0.0, 18.0)) + baseline_bias
            taxels[:, fi, tid, 0] = profile * rng.uniform(-6.0, 6.0)
            taxels[:, fi, tid, 1] = profile * rng.uniform(-6.0, 6.0)
    wrench = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    wrench[:, :, 2] = profile[:, None] * 2.4 + baseline_bias * 0.05
    wrench[:, :, 0] = profile[:, None] * 0.35
    wrench[:, :, 1] = profile[:, None] * -0.15
    metrics = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    metrics[:, :, 0] = profile[:, None] * 145.0
    metrics[:, :, 1] = profile[:, None] * 38.0
    metrics[:, :, 2] = np.hypot(wrench[:, :, 0], wrench[:, :, 1])
    fnames = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")[:n_fingers]
    return ts, taxels, wrench, metrics, fnames


def _read_original_hf_episode_arrays(hf_snapshot: Path, target_sha: str, split_manifest: Path):
    part = json.loads(split_manifest.read_text(encoding="utf-8"))
    ep_info = next(ep for ep in part["splits"]["independent_val"] if ep["raw_tactile_sha256"] == target_sha)
    ddir = hf_snapshot / "shifts" / str(ep_info["first_date_dir"])
    for zpath in sorted(ddir.glob("*.zip")):
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".npz"):
                    continue
                with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as d:
                    if "tactile_taxels" not in d.files or "resultant_wrench" not in d.files:
                        continue
                    tax = np.array(d["tactile_taxels"])
                    wr = np.array(d["resultant_wrench"])
                    if compute_raw_tactile_sha256(tax, wr) == target_sha:
                        ts = np.array(d["timestamps_s"])
                        met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
                        return ts, tax, wr, met, list(ep_info["finger_names"])
    raise AssertionError(f"Episode {target_sha} not found in {hf_snapshot}")


def test_verified_four_model_manifest_loads_all_four_and_freezes_weights():
    specs = load_manifest_specs()
    assert [s.model_id for s in specs] == [
        "Gen5_Prod",
        "B_prime_finetune",
        "C_prime_finetune",
        "E_prime_finetune",
    ]
    loaded = verify_and_load_model_manifest(specs)
    assert len(loaded) == 4
    assert loaded[0].record.preprocessing_path == PREPROCESSING_GEN5_RAW
    for lm in loaded[1:]:
        assert lm.record.preprocessing_path == PREPROCESSING_WS_D_DEFENDED
        assert lm.record.has_pretrain_overlap_caveat is True
    for lm in loaded:
        assert lm.record.online_adaptation_enabled is False
        assert lm.model.canonical_model_sha256() == lm.record.model_sha256
        assert lm.model.backbone_fingerprint() == lm.record.backbone_fingerprint
        # Weights must be strictly read-only in memory
        with pytest.raises(ValueError):
            lm.model.head_w[0, 0] = 0.0

    # P2 #8 & Root-Cause Audit 62af605: Caveat banner & manifest must label 358/475 overlap,
    # never call candidate sidecar holdout_accuracy "Locked Holdout Accuracy", and disclose tare/gates.
    assert "358/475" in CAVEAT_BANNER_MARKDOWN
    assert "n = 0" in CAVEAT_BANNER_MARKDOWN
    assert "NOT locked" in CAVEAT_BANNER_MARKDOWN
    assert "per-class bread envelopes" in CAVEAT_BANNER_MARKDOWN
    assert "global Mahalanobis OOD" in CAVEAT_BANNER_MARKDOWN
    assert "RAW untared taxels (int16) & RAW untared wrench" in CAVEAT_BANNER_MARKDOWN
    assert "~0.31 s" not in CAVEAT_BANNER_MARKDOWN
    manifest_md = format_manifest_table_markdown(loaded)
    assert "358/475" in manifest_md
    assert "NOT locked" in manifest_md
    assert "Locked Holdout Accuracy" not in manifest_md


def test_manifest_fails_loudly_on_missing_tampered_sidecar_or_null_custom_hashes(tmp_path: Path):
    # Missing binary
    bad_spec = CompareModelSpec(
        model_id="Missing_Model",
        display_label="Missing",
        npz_path=tmp_path / "does_not_exist.npz",
        meta_path=None,
        preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
        init_mode="finetune_gen5",
        split_sha256="abc",
        epochs=45,
        source_commit="deadbeef",
    )
    with pytest.raises(ManifestVerificationError, match="MISSING binary"):
        verify_and_load_model_manifest([bad_spec])

    # Mismatched file_sha256
    gen5 = DEFAULT_FOUR_MODEL_SPECS[0]
    tampered_spec = CompareModelSpec(
        model_id=gen5.model_id,
        display_label=gen5.display_label,
        npz_path=gen5.npz_path,
        meta_path=gen5.meta_path,
        preprocessing_path=gen5.preprocessing_path,
        init_mode=gen5.init_mode,
        split_sha256=gen5.split_sha256,
        epochs=gen5.epochs,
        source_commit=gen5.source_commit,
        expected_file_sha256="0" * 64,
    )
    with pytest.raises(ManifestVerificationError, match="file_sha256 MISMATCH"):
        verify_and_load_model_manifest([tampered_spec])

    # P2 #10: sidecar candidate_id mismatch fails loudly
    b_spec = DEFAULT_FOUR_MODEL_SPECS[1]
    wrong_id_spec = CompareModelSpec(
        model_id="Wrong_Candidate_ID",
        display_label=b_spec.display_label,
        npz_path=b_spec.npz_path,
        meta_path=b_spec.meta_path,
        preprocessing_path=b_spec.preprocessing_path,
        init_mode=b_spec.init_mode,
        split_sha256=b_spec.split_sha256,
        epochs=b_spec.epochs,
        source_commit=b_spec.source_commit,
        expected_file_sha256=b_spec.expected_file_sha256,
        expected_model_sha256=b_spec.expected_model_sha256,
    )
    with pytest.raises(ManifestVerificationError, match="candidate_id MISMATCH"):
        verify_and_load_model_manifest([wrong_id_spec])

    # P2 #10: custom manifest with null expected hashes must be rejected
    custom_m = tmp_path / "bad_manifest.json"
    custom_m.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": "Gen5_Prod",
                        "npz_path": str(gen5.npz_path),
                        "preprocessing_path": PREPROCESSING_GEN5_RAW,
                        "expected_file_sha256": None,
                        "expected_model_sha256": gen5.expected_model_sha256,
                        "expected_backbone_fingerprint": gen5.expected_backbone_fingerprint,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestVerificationError, match="expected_file_sha256"):
        load_manifest_specs(custom_m)


def test_p0_sim2f_im_defended_runs_shortcut_defences_on_full_4f_before_slicing():
    """P0 #1 regression: ws_d_shortcut_defended must match Round 2 _view_def (full 4F defences FIRST, slice AFTER)."""
    ts, tax, wr, met, fnames = _synthetic_pinch_arrays(n_fingers=4, n_frames=120, seed=77, baseline_bias=1.5)
    # Create a genuine full-4F vs pre-sliced-I+M divergence in resting-frame selection (`rest_idx`):
    # - During frames 0..10: Index+Middle sit at low resting offset (0.01 N) while Ring+Little have elevated force (4.0 N).
    # - During frames 108..120: Index+Middle sit at drifted resting offset (0.55 N) while Ring+Little are at 0.0 N.
    # Therefore full-4F `rest_idx` selects frames 108..120, whereas pre-sliced I+M `rest_idx` selects frames 0..10!
    wr[0:10, 0:2, 2] = 0.01
    tax[0:10, 0:2, :, 2] = 0.1
    wr[0:10, 2:4, 2] = 4.0
    tax[0:10, 2:4, 10:30, 2] = 45.0
    wr[108:120, 0:2, 2] = 0.55
    tax[108:120, 0:2, 10:30, 2] = 12.0
    wr[108:120, 2:4, 2] = 0.0
    tax[108:120, 2:4, :, 2] = 0.0

    im_idx = resolve_index_middle_strict(fnames, 4, ctx="test")
    pinch = RawCapturedPinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        finger_names=fnames,
        pinch_mode="2F_index_middle",
        view_finger_indices=tuple(im_idx),
        view_finger_names=("Index-Tip", "Middle-Tip"),
    )

    loaded = {lm.record.model_id: lm for lm in verify_and_load_model_manifest(load_manifest_specs())}
    # Exact Round 2 `_view_def` reference: defences on FULL 4F first, then slice to I+M
    ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
    ep_ref_def = extract_episode_tensors(
        ts_c, tax_c[:, im_idx], wr_c[:, im_idx], None, finger_names=["Index-Tip", "Middle-Tip"]
    )
    # Wrong order (slice BEFORE defences) — confirm our fixture strongly distinguishes the two!
    ts_w, tax_w, wr_w, _, _ = apply_shortcut_defences(ts, tax[:, im_idx], wr[:, im_idx])
    ep_wrong_def = extract_episode_tensors(
        ts_w, tax_w, wr_w, None, finger_names=["Index-Tip", "Middle-Tip"]
    )
    assert not np.allclose(ep_ref_def.x_phys, ep_wrong_def.x_phys), "Fixture must distinguish full-first vs slice-first"

    for mid in ("B_prime_finetune", "C_prime_finetune", "E_prime_finetune"):
        lm = loaded[mid]
        ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward_episode(ep_ref_def)
        wrong_logits, _, _, _, _ = lm.model.forward_episode(ep_wrong_def)
        assert float(np.max(np.abs(ref_logits - wrong_logits))) > 1e-2
        ev = evaluate_single_model_on_pinch(pinch, lm)
        assert float(np.max(np.abs(np.array(ev.raw_logits) - ref_logits))) <= 1e-5
        got_probs = np.array([ev.raw_probabilities[c] for c in lm.model.class_names])
        assert float(np.max(np.abs(got_probs - ref_probs))) <= 1e-5
        assert abs(ev.ood_distance - float(ref_ood)) <= 1e-5

    # Exact Round 2 `_view_raw` reference for Gen5_Prod
    ep_ref_raw = extract_episode_tensors(ts, tax[:, im_idx], wr[:, im_idx], met[:, im_idx], finger_names=["Index-Tip", "Middle-Tip"])
    g5 = loaded["Gen5_Prod"]
    g5_logits, g5_probs, _, g5_ood, _ = g5.model.forward_episode(ep_ref_raw)
    ev_g5 = evaluate_single_model_on_pinch(pinch, g5)
    assert float(np.max(np.abs(np.array(ev_g5.raw_logits) - g5_logits))) <= 1e-6
    assert abs(ev_g5.ood_distance - float(g5_ood)) <= 1e-6


def test_honest_abstention_verdict_at_top_and_no_truncation():
    bread_display_names = list(DEFAULT_BAKERY_DISPLAY_NAMES.values())
    for decision, visible_lbl, gate in (
        (NOT_BREAD_LABEL, "ABSTAIN / NOT BREAD", "global_ood"),
        (NOT_BREAD_LABEL, "ABSTAIN / NOT BREAD", "class_envelope"),
        (UNCERTAIN_LABEL, "UNCERTAIN", "uncertainty"),
    ):
        ev = ModelPinchEvaluation(
            model_id="B_prime_finetune",
            display_label="Corrected B' Fine-Tuned",
            preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
            has_pretrain_overlap_caveat=True,
            use_gen5_envelopes=(gate == "class_envelope"),
            decision=decision,
            is_abstained=True,
            is_ood=(gate == "global_ood"),
            ood_distance=14.2,
            ood_threshold=7.86,
            effective_ood_threshold=6.12 if gate == "class_envelope" else 7.86,
            triggered_ood_threshold=6.12 if gate == "class_envelope" else 7.86,
            triggered_ood_gate=gate,
            public_abstention_reasons=("class_ood",) if gate == "class_envelope" else ("global_ood",),
            visible_prediction_label=visible_lbl,
            visible_predicted_class=None,
            visible_confidence_pct=None,
            visible_runner_up_label=None,
            visible_runner_up_pct=None,
            visible_gap_pp=None,
            qa_status=decision,
            total_latency_ms=4.2,
            forward_latency_ms=1.1,
            raw_logits=(1.0, 0.2, -0.3, 0.1, 0.0, -0.1),
            raw_probabilities={c: 1.0 / 6.0 for c in DEFAULT_BAKERY_JOINT_CLASSES},
            raw_argmax_class="croissant|verified_fresh",
            raw_argmax_confidence=0.45,
            raw_runner_up_class="soft_bun|verified_fresh",
            raw_runner_up_confidence=0.40,
            physics_summary={},
        )
        panel_md = format_model_panel_markdown(ev, pinch_index=1, ground_truth=None)
        # Verdict MUST be the very first line of the panel
        assert panel_md.splitlines()[0].startswith("# ")
        assert visible_lbl.split()[0] in panel_md.splitlines()[0]
        # Never leak class-specific numeric threshold when abstaining!
        if gate == "class_envelope":
            assert "6.12" not in panel_md
            assert "class-envelope gate triggered" in panel_md
        term_tbl = format_terminal_comparison_table({"B_prime_finetune": ev}, ["B_prime_finetune"], pinch_index=1)
        for text in (panel_md, term_tbl):
            assert "%" not in text, f"Abstaining output leaked percentage: {text}"
            for disp in bread_display_names:
                assert disp not in text, f"Abstaining output leaked bread class {disp!r}: {text}"
            for slug in DEFAULT_BAKERY_JOINT_CLASSES:
                assert slug not in text, f"Abstaining output leaked class slug {slug!r}: {text}"

    # P3 #13: Longest bread name must not be truncated in terminal table
    ev_long = ModelPinchEvaluation(
        model_id="Gen5_Prod",
        display_label="Gen 5 Production Baseline",
        preprocessing_path=PREPROCESSING_GEN5_RAW,
        has_pretrain_overlap_caveat=False,
        use_gen5_envelopes=True,
        decision="BREAD",
        is_abstained=False,
        is_ood=False,
        ood_distance=4.5,
        ood_threshold=21.33,
        effective_ood_threshold=16.2,
        triggered_ood_threshold=16.2,
        triggered_ood_gate="none",
        public_abstention_reasons=(),
        visible_prediction_label="Stale White Sandwich Bread",
        visible_predicted_class="white_sandwich_bread|verified_stale",
        visible_confidence_pct=94.5,
        visible_runner_up_label="Fresh White Sandwich Bread",
        visible_runner_up_pct=3.1,
        visible_gap_pp=91.4,
        qa_status="REJECT",
        total_latency_ms=5.0,
        forward_latency_ms=1.2,
        raw_logits=(0.0,) * 6,
        raw_probabilities={c: 1.0 / 6.0 for c in DEFAULT_BAKERY_JOINT_CLASSES},
        raw_argmax_class="white_sandwich_bread|verified_stale",
        raw_argmax_confidence=0.945,
        raw_runner_up_class="white_sandwich_bread|verified_fresh",
        raw_runner_up_confidence=0.031,
        physics_summary={},
    )
    tbl = format_terminal_comparison_table({"Gen5_Prod": ev_long}, ["Gen5_Prod"], pinch_index=1)
    assert "Stale White Sandwich Bread [REJECT]" in tbl
    assert "Fresh White Sandwich Bread (3%)" in tbl


def test_p1_strict_lock_parser_and_atomic_acquire_release(tmp_path: Path):
    # P1 #3: Strict PID parser must NEVER extract numbers from timestamps or free text!
    assert _parse_lock_pid_strict("2026-12-31T19:30:00Z owner=demo") is None
    assert _parse_lock_pid_strict('{"started_at": "2026-12-31T19:30:00Z", "owner": "demo"}') is None
    assert _parse_lock_pid_strict('{"pid": true}') is None
    assert _parse_lock_pid_strict("session 999999 active") is None
    assert _parse_lock_pid_strict("12345\n") == 12345
    assert _parse_lock_pid_strict("owner=demo\npid=54321\n") == 54321
    assert _parse_lock_pid_strict('{"pid": 67890, "owner": "demo"}') == 67890

    # Lock containing a timestamp without explicit PID MUST be refused (not treated as dead PID 2026!)
    lock_file = tmp_path / "owner.lock"
    lock_file.write_text("2026-12-31T19:30:00Z active demo", encoding="utf-8")
    with pytest.raises(HardwareContentionError, match="stop your running Paxini demo"):
        check_hardware_contention(["/dev/cu.usbmodem9999"], lock_path=lock_file)

    # Lock with a live PID (parent PID) MUST be refused and NEVER killed
    # (Use _pid_confirmed_dead rather than raw os.kill(pid, 0) which sends CTRL_C_EVENT on Windows!)
    live_other_pid = os.getppid()
    lock_file.write_text(json.dumps({"pid": live_other_pid, "owner": "demo_runner"}), encoding="utf-8")
    with pytest.raises(HardwareContentionError, match="stop your running Paxini demo"):
        check_hardware_contention(["/dev/cu.usbmodem9999"], lock_path=lock_file)
    assert _pid_confirmed_dead(live_other_pid) is False

    # Busy lsof port MUST be refused
    lock_file.unlink()
    with pytest.raises(HardwareContentionError, match="currently in use by"):
        check_hardware_contention(
            ["/dev/cu.usbmodem9999"],
            lock_path=lock_file,
            lsof_runner=lambda _port: (0, f"p{live_other_pid}\ncpython3\n"),
        )

    # P1 #4: Atomic acquire & release via O_CREAT | O_EXCL
    with HardwareOwnerLock(lock_path=lock_file, ports=["/dev/cu.usbmodem9999"]) as lk:
        assert lock_file.exists()
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        assert data["pid"] == os.getpid()
        assert data["owner"] == "paxini-grip-compare-models"
        assert "started_at" in data
        # Concurrent acquire MUST fail loudly
        with pytest.raises(HardwareContentionError):
            HardwareOwnerLock(lock_path=lock_file).acquire()
    # Released cleanly on exit
    assert not lock_file.exists()

    # Release also works on exception (e.g., KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        with HardwareOwnerLock(lock_path=lock_file):
            assert lock_file.exists()
            raise KeyboardInterrupt()
    assert not lock_file.exists()

    # Stale lock with a confirmed-dead explicit PID can be cleanly replaced
    dead_pid = 999_999_999
    lock_file.write_text(json.dumps({"pid": dead_pid, "owner": "crashed"}), encoding="utf-8")
    with HardwareOwnerLock(lock_path=lock_file):
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        assert data["pid"] == os.getpid()
    assert not lock_file.exists()


def test_p1_session_id_collision_refuses_overwrite(tmp_path: Path):
    loaded = verify_and_load_model_manifest(load_manifest_specs())
    store = EvaluationSessionStore(
        eval_dir=tmp_path,
        session_id="fixed_session",
        mode="replay",
        loaded_models=loaded,
    )
    orig_manifest = store.manifest_path.read_text(encoding="utf-8")

    # Attempting to reuse the same non-empty session_id MUST raise SessionExistsError without overwriting!
    with pytest.raises(SessionExistsError, match="already exists and is non-empty"):
        EvaluationSessionStore(
            eval_dir=tmp_path,
            session_id="fixed_session",
            mode="replay",
            loaded_models=loaded,
        )
    assert store.manifest_path.read_text(encoding="utf-8") == orig_manifest


def test_p1_blind_prompt_order_and_explicit_s_skip(tmp_path: Path):
    # Bare Enter ("") MUST be ignored and re-prompted; explicit "s" skips
    prompts_seen = []
    answers = iter(["", "   ", "s", "1", "n", "q"])

    def _fake_input(p: str) -> str:
        prompts_seen.append(p)
        return next(answers)

    assert prompt_operator_ground_truth(input_fn=_fake_input) == (None, False)
    assert len(prompts_seen) == 3  # "", "   ", then "s"
    assert prompt_operator_ground_truth(input_fn=_fake_input) == ("croissant|verified_fresh", False)
    assert prompt_operator_ground_truth(input_fn=_fake_input) == (NOT_BREAD_LABEL, False)
    assert prompt_operator_ground_truth(input_fn=_fake_input) == (None, True)

    # Verify process_live_pinch_blind_then_reveal holds ALL predictions blind until AFTER input_fn returns!
    loaded = verify_and_load_model_manifest(load_manifest_specs())
    model_ids = [lm.record.model_id for lm in loaded]
    metrics = FourModelSessionMetrics(model_ids)
    store = EvaluationSessionStore(tmp_path, "blind_order_test", mode="live_hardware", loaded_models=loaded)
    rr_logger = FourModelRerunLogger(model_ids, loaded, no_viewer=True)

    ts, tax, wr, met, fnames = _synthetic_pinch_arrays(n_fingers=4, seed=55)
    pinch = RawCapturedPinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        finger_names=fnames,
        pinch_mode="4F",
        sensor_health={"duration_s": 1.3, "peak_fz_n": 9.6, "active_fingers": 4, "peak_area_mm2": 145.0},
    )

    printed_lines = []
    snapshot_at_prompt = []

    def _capture_print(*args, **kwargs):
        printed_lines.append(" ".join(str(a) for a in args))

    def _blind_input(_prompt: str) -> str:
        snapshot_at_prompt.extend(printed_lines)
        return "1"

    rec, should_quit = process_live_pinch_blind_then_reveal(
        pinch_index=1,
        pinch=pinch,
        loaded_models=loaded,
        model_ids=model_ids,
        metrics=metrics,
        store=store,
        rr_logger=rr_logger,
        min_confidence=0.50,
        min_margin_pp=10.0,
        pinch_mode_override="auto",
        input_fn=_blind_input,
        print_fn=_capture_print,
    )
    assert should_quit is False
    assert rec["ground_truth_label"] == "croissant|verified_fresh"

    before_text = "\n".join(snapshot_at_prompt)
    after_text = "\n".join(printed_lines[len(snapshot_at_prompt) :])
    assert "HELD BLIND" in before_text
    # Zero model IDs or predictions printed BEFORE operator entered ground truth!
    for mid in model_ids:
        assert mid not in before_text
        assert mid in after_text


def test_p1_fail_closed_holdout_guard_on_all_replay_paths(tmp_path: Path):
    ep_dir = tmp_path / "eps"
    ep_dir.mkdir()
    ts, tax, wr, met, fnames = _synthetic_pinch_arrays(n_fingers=4, seed=123)
    ep_npz = ep_dir / "holdout_probe.npz"
    np.savez(
        ep_npz,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        finger_names=np.array(fnames),
    )
    ep_sha = compute_raw_tactile_sha256(tax, wr)

    # 1. Missing split manifest MUST fail closed (never silently disable!)
    with pytest.raises(HoldoutGuardError, match="FAIL-CLOSED"):
        load_replay_episodes([ep_dir], split_manifest_path=tmp_path / "nonexistent.json")
    with pytest.raises(HoldoutGuardError, match="FAIL-CLOSED"):
        load_replay_episodes([ep_npz], split_manifest_path=None)

    # 2. Tampered split manifest SHA MUST fail closed
    fake_split = tmp_path / "fake_split.json"
    fake_split.write_text(
        json.dumps({"splits": {"untouched_final_holdout": [{"raw_tactile_sha256": ep_sha}]}}),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutGuardError, match="SHA-256 mismatch"):
        load_replay_episodes([ep_dir], split_manifest_path=fake_split)

    # 3. With matching split SHA, holdout episode MUST be blocked on BOTH full and sim2f-im folder replay!
    fake_sha = compute_file_sha256(fake_split)
    for view in ("full", "sim2f-im"):
        with pytest.raises(HoldoutGuardError, match="untouched_final_holdout"):
            load_replay_episodes([ep_dir], split_manifest_path=fake_split, expected_split_sha256=fake_sha, replay_view=view)


def test_offline_vs_live_parity_storage_and_rrd_generation_synthetic(tmp_path: Path):
    ep_paths = []
    for idx, gt in enumerate(("croissant|verified_fresh", "soft_bun|verified_stale")):
        ts, tax, wr, met, fnames = _synthetic_pinch_arrays(n_fingers=4, seed=10 + idx, baseline_bias=2.0)
        p = tmp_path / f"rec_{idx}.npz"
        np.savez(
            p,
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            contact_metrics=met,
            finger_names=np.array(fnames),
            ground_truth_label=np.array(gt),
        )
        ep_paths.append(p)

    pre_checksums = {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS}

    eval_dir = tmp_path / "eval_out"
    rrd_path = tmp_path / "compare_synthetic.rrd"
    res = run_four_model_compare(
        replay_paths=ep_paths,
        replay_view="sim2f-im",
        eval_dir=eval_dir,
        session_id="test_synth_session",
        save_rrd=rrd_path,
        headless=True,
    )

    assert {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS} == pre_checksums
    assert rrd_path.exists() and rrd_path.stat().st_size > 1000

    manifest = json.loads(Path(res["session_manifest"]).read_text(encoding="utf-8"))
    assert manifest["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
    assert manifest["exclude_from_training"] is True
    assert manifest["purpose"] == EVAL_PURPOSE
    assert manifest["online_adaptation_enabled"] is False
    assert len(manifest["models"]) == 4
    assert len(manifest["episodes"]) == 2

    loaded_models = verify_and_load_model_manifest(load_manifest_specs())
    for ep_rec, ep_src in zip(res["episodes"], ep_paths):
        meta = json.loads(Path(ep_rec["meta_path"]).read_text(encoding="utf-8"))
        assert meta["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
        assert meta["exclude_from_training"] is True
        assert meta["purpose"] == EVAL_PURPOSE
        # Compare strictly against ORIGINAL input ep_src (NOT saved ep_XXXX.npz!)
        with np.load(ep_src, allow_pickle=False) as d_src:
            ts = np.array(d_src["timestamps_s"], dtype=np.float64)
            tax = np.array(d_src["tactile_taxels"])
            wr = np.array(d_src["resultant_wrench"])
            met = np.array(d_src["contact_metrics"])
            fnames = [str(x) for x in d_src["finger_names"].tolist()]
        im_idx = resolve_index_middle_strict(fnames, int(tax.shape[1]), ctx="test_synth")
        for lm in loaded_models:
            mid = lm.record.model_id
            if lm.record.preprocessing_path == PREPROCESSING_GEN5_RAW:
                ep_ref = extract_episode_tensors(ts, tax[:, im_idx], wr[:, im_idx], met[:, im_idx], finger_names=["Index-Tip", "Middle-Tip"])
            else:
                ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
                ep_ref = extract_episode_tensors(ts_c, tax_c[:, im_idx], wr_c[:, im_idx], None, finger_names=["Index-Tip", "Middle-Tip"])
            ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward_episode(ep_ref)
            got = ep_rec["model_outputs"][mid]
            assert float(np.max(np.abs(np.array(got["raw_logits"]) - ref_logits))) <= 1e-5
            got_probs = np.array([got["raw_probabilities"][c] for c in lm.model.class_names])
            assert float(np.max(np.abs(got_probs - ref_probs))) <= 1e-5
            assert abs(float(got["ood_distance"]) - float(ref_ood)) <= 1e-5


@pytest.mark.skipif(
    not (HF_CACHED_SNAPSHOT.exists() and DEFAULT_SPLIT_MANIFEST_PATH.exists()),
    reason="Local HF f5e872b4 snapshot not present on this machine",
)
@pytest.mark.parametrize("replay_view", ["sim2f-im", "full"])
def test_p0_real_independent_val_parity_against_original_hf_4f_zips(tmp_path: Path, replay_view: str):
    """P0 #2: Verify <= 1e-5 parity directly against ORIGINAL HF 4F zip arrays (NEVER saved runner outputs)."""
    pre_checksums = {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS}
    rrd_path = tmp_path / f"real_indep_val_{replay_view}.rrd"
    res = run_four_model_compare(
        replay_paths=[HF_CACHED_SNAPSHOT],
        replay_limit=3,
        replay_view=replay_view,
        split_manifest_path=DEFAULT_SPLIT_MANIFEST_PATH,
        eval_dir=tmp_path / "eval_real",
        session_id=f"indep_val_parity_{replay_view}",
        save_rrd=rrd_path,
        headless=True,
    )

    assert {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS} == pre_checksums
    assert rrd_path.exists() and rrd_path.stat().st_size > 2000
    assert len(res["episodes"]) == 3

    holdout_shas, _ = load_holdout_sha_guard_set(DEFAULT_SPLIT_MANIFEST_PATH)
    loaded_models = verify_and_load_model_manifest(load_manifest_specs())
    for ep_rec in res["episodes"]:
        meta = json.loads(Path(ep_rec["meta_path"]).read_text(encoding="utf-8"))
        assert meta["source_metadata"]["split_bucket"] == "independent_val"
        orig_sha = str(meta["source_metadata"]["full_episode_raw_tactile_sha256"])
        assert orig_sha not in holdout_shas
        assert meta["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
        assert meta["exclude_from_training"] is True

        # Independently read ORIGINAL raw 4F arrays directly from HF snapshot zip!
        ts, tax, wr, met, fnames = _read_original_hf_episode_arrays(
            HF_CACHED_SNAPSHOT, orig_sha, DEFAULT_SPLIT_MANIFEST_PATH
        )
        idxs = resolve_index_middle_strict(fnames, int(tax.shape[1]), ctx=orig_sha) if replay_view == "sim2f-im" else list(range(int(tax.shape[1])))
        view_names = [fnames[i] for i in idxs]

        for lm in loaded_models:
            mid = lm.record.model_id
            if lm.record.preprocessing_path == PREPROCESSING_GEN5_RAW:
                ep_ref = extract_episode_tensors(
                    ts,
                    tax[:, idxs],
                    wr[:, idxs],
                    met[:, idxs] if (met is not None and met.ndim == 3) else None,
                    finger_names=view_names,
                )
            else:
                ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
                ep_ref = extract_episode_tensors(ts_c, tax_c[:, idxs], wr_c[:, idxs], None, finger_names=view_names)
            ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward_episode(ep_ref)
            got = ep_rec["model_outputs"][mid]
            assert float(np.max(np.abs(np.array(got["raw_logits"]) - ref_logits))) <= 1e-5
            got_probs = np.array([got["raw_probabilities"][c] for c in lm.model.class_names])
            assert float(np.max(np.abs(got_probs - ref_probs))) <= 1e-5
            assert abs(float(got["ood_distance"]) - float(ref_ood)) <= 1e-5


def test_live_pinch_buffer_eliminates_tare_mismatch_and_loading_ramp_clipping():
    """Worker-parity window (contact + 0.15 s tail): exact <=1e-5 parity for Gen5_Prod AND B'/C'/E'."""
    fnames = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    n_f = 4
    n_frames = 140
    ts = np.linspace(0.0, (n_frames - 1) / 91.0, n_frames, dtype=np.float64)

    # Asymmetric loading/unloading pinch with realistic resting baseline offset on BOTH taxels & wrench
    load_ramp = np.linspace(0.0, 1.0, 45) ** 1.6
    unload_ramp = np.linspace(1.0, 0.0, 25) ** 1.2
    prof = np.zeros(n_frames, dtype=np.float64)
    prof[25:70] = load_ramp
    prof[70:95] = unload_ramp

    rng = np.random.default_rng(314)
    raw_tax = np.zeros((n_frames, n_f, 85, 3), dtype=np.int16)
    raw_wr = np.zeros((n_frames, n_f, 3), dtype=np.float32)
    tared_met = np.zeros((n_frames, n_f, 3), dtype=np.float32)
    wr_baseline = np.array([0.04, -0.03, 0.18], dtype=np.float32)

    for fi in range(n_f):
        raw_tax[:, fi, :, 2] = 2  # resting LSB offset
        active_ids = np.arange(10 + fi * 4, 32 + fi * 4) % 85
        for tid in active_ids:
            raw_tax[:, fi, tid, 2] += np.round(prof * (35.0 + rng.uniform(0.0, 12.0))).astype(np.int16)
            raw_tax[:, fi, tid, 0] = np.round(prof * rng.uniform(-6.0, 6.0)).astype(np.int16)
            raw_tax[:, fi, tid, 1] = np.round(prof * rng.uniform(-6.0, 6.0)).astype(np.int16)
        raw_wr[:, fi, 0] = wr_baseline[0] + (prof * 0.4).astype(np.float32)
        raw_wr[:, fi, 1] = wr_baseline[1] + (prof * -0.15).astype(np.float32)
        raw_wr[:, fi, 2] = wr_baseline[2] + (prof * 3.8).astype(np.float32)
        tared_met[:, fi, 0] = (prof * 140.0).astype(np.float32)
        tared_met[:, fi, 1] = (prof * 42.0).astype(np.float32)
        tared_met[:, fi, 2] = (prof * 0.42).astype(np.float32)

    # Compute independent worker-mode reference slice: first contact frame (>=0.35 N) through 0.15 s release tail
    tared_fz_arr = raw_wr[:, 0, 2] - wr_baseline[2]
    in_contact_flags = tared_fz_arr >= 0.35
    contact_indices = np.flatnonzero(in_contact_flags)
    first_c = int(contact_indices[0])
    last_c = int(contact_indices[-1])
    rel_start_t = float(ts[last_c + 1])
    end_idx = last_c + 1
    while end_idx < n_frames - 1 and (float(ts[end_idx]) - rel_start_t) < 0.15:
        end_idx += 1

    # Stream frames into LivePinchCaptureBuffer
    buf = LivePinchCaptureBuffer(fnames, pre_contact_frames=16, release_debounce_s=0.15)
    completed = None
    for i in range(n_frames):
        status, payload = buf.push_frame(
            t_now=float(ts[i]),
            raw_taxels=[[(int(p[0]), int(p[1]), int(p[2])) for p in raw_tax[i, fi]] for fi in range(n_f)],
            raw_wrench=[(float(raw_wr[i, fi, 0]), float(raw_wr[i, fi, 1]), float(raw_wr[i, fi, 2])) for fi in range(n_f)],
            tared_metrics=[(float(tared_met[i, fi, 0]), float(tared_met[i, fi, 1]), float(tared_met[i, fi, 2])) for fi in range(n_f)],
            any_contact=bool(in_contact_flags[i]),
        )
        if status == "completed":
            completed = payload
            break

    assert completed is not None
    # Pre-contact ring is retained ONLY in QC diagnostics, NOT prepended into evaluated arrays!
    assert completed["pre_contact_qc"]["frames_observed"] == 16
    assert completed["post_release_frames"] >= 10
    assert completed["truncated_at_max_duration"] is False
    assert completed["tactile_taxels"].dtype == np.int16
    assert int(completed["timestamps_s"].shape[0]) == (end_idx - first_c + 1)

    # Stored release-tail wrench is RAW untared (retains wr_baseline[2] == 0.18!)
    assert float(np.median(completed["resultant_wrench"][-6:, 0, 2])) == pytest.approx(float(wr_baseline[2]), abs=1e-4)

    # Independently constructed worker-style reference pinch (contact + 0.15 s tail, NOT circular!)
    pinch_worker_ref = RawCapturedPinch(
        timestamps_s=ts[first_c : end_idx + 1],
        tactile_taxels=raw_tax[first_c : end_idx + 1],
        resultant_wrench=raw_wr[first_c : end_idx + 1],
        contact_metrics=tared_met[first_c : end_idx + 1],
        finger_names=fnames,
        pinch_mode="4F",
    )
    pinch_buf = RawCapturedPinch(
        timestamps_s=completed["timestamps_s"],
        tactile_taxels=completed["tactile_taxels"],
        resultant_wrench=completed["resultant_wrench"],
        contact_metrics=completed["contact_metrics"],
        finger_names=fnames,
        pinch_mode="4F",
    )
    pinch_full = RawCapturedPinch(
        timestamps_s=ts,
        tactile_taxels=raw_tax,
        resultant_wrench=raw_wr,
        contact_metrics=tared_met,
        finger_names=fnames,
        pinch_mode="4F",
    )

    loaded = verify_and_load_model_manifest(load_manifest_specs())
    ev_buf = evaluate_pinch_across_models(pinch_buf, loaded)
    ev_worker_ref = evaluate_pinch_across_models(pinch_worker_ref, loaded)
    ev_full = evaluate_pinch_across_models(pinch_full, loaded)

    # ALL 4 models match the independent worker-style reference window within <= 1e-5!
    for lm in loaded:
        mid = lm.record.model_id
        assert float(np.max(np.abs(np.array(ev_buf[mid].raw_logits) - np.array(ev_worker_ref[mid].raw_logits)))) <= 1e-5
        assert abs(ev_buf[mid].ood_distance - ev_worker_ref[mid].ood_distance) <= 1e-5

    # Round 2 shortcut-defended models (B', C', E') also match the full-stream episode within <= 1e-5
    for mid in ("B_prime_finetune", "C_prime_finetune", "E_prime_finetune"):
        assert float(np.max(np.abs(np.array(ev_buf[mid].raw_logits) - np.array(ev_full[mid].raw_logits)))) <= 1e-5
        assert abs(ev_buf[mid].ood_distance - ev_full[mid].ood_distance) <= 1e-5

    # Nit #2: mid-pinch brief contact drop & resume resets post_release_frames
    dummy_tax = [[(0, 0, 5)] * 85 for _ in range(n_f)]
    dummy_wr = [(0.0, 0.0, 1.0)] * n_f
    dummy_met = [(50.0, 10.0, 0.1)] * n_f
    buf2 = LivePinchCaptureBuffer(fnames, pre_contact_frames=8, release_debounce_s=0.15)
    t = 0.0
    for _ in range(5):
        buf2.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=True)
        t += 0.02
    # Brief 2-frame drop (< 0.15 s) followed by contact resume
    for _ in range(2):
        buf2.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=False)
        t += 0.02
    for _ in range(4):
        buf2.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=True)
        t += 0.02
    # Final release over 0.16 s (9 frames at 0.02 s)
    res2 = None
    for _ in range(12):
        st, pl = buf2.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=False)
        t += 0.02
        if st == "completed":
            res2 = pl
            break
    assert res2 is not None
    assert res2["post_release_frames"] == 9  # ONLY final release tail, NOT 9 + 2!

    # Nit #3: max-duration truncation (4.5 s) does NOT append a disjoint release tail after a timestamp gap
    buf3 = LivePinchCaptureBuffer(fnames, pre_contact_frames=8, release_debounce_s=0.15, max_contact_s=0.5, hold_abort_s=2.0)
    t = 0.0
    for _ in range(20):  # 0.0 .. 0.95 s (exceeds max_contact_s=0.5 s!)
        buf3.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=True)
        t += 0.05
    res3 = None
    for _ in range(10):
        st, pl = buf3.push_frame(t_now=t, raw_taxels=dummy_tax, raw_wrench=dummy_wr, tared_metrics=dummy_met, any_contact=False)
        t += 0.05
        if st == "completed":
            res3 = pl
            break
    assert res3 is not None
    assert res3["truncated_at_max_duration"] is True
    assert res3["post_release_frames"] == 0
    assert float(np.max(np.diff(res3["timestamps_s"]))) <= 0.051  # No timestamp gap!


def test_pid_confirmed_dead_never_calls_os_kill_on_windows(monkeypatch):
    """Regression guard for Windows CI: os.kill(pid, 0) sends CTRL_C_EVENT (KeyboardInterrupt) on win32."""
    import ctypes
    import paxini_grip.four_model_compare as fmc

    def _forbid_os_kill(*_args, **_kwargs):
        raise AssertionError("os.kill must NEVER be called on Windows!")

    class _FakeFunc:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    class _FakeKernel32:
        def __init__(self, *, handle: int, exit_code: int):
            self._handle = handle
            self._exit_code = exit_code
            self.closed = False
            self.OpenProcess = _FakeFunc(lambda _access, _inherit, _pid: self._handle)
            self.GetExitCodeProcess = _FakeFunc(self._get_exit)
            self.CloseHandle = _FakeFunc(self._close)

        def _get_exit(self, _handle, code_ref):
            code_ref._obj.value = self._exit_code
            return 1

        def _close(self, _handle):
            self.closed = True
            return 1

    monkeypatch.setattr(fmc.sys, "platform", "win32")
    monkeypatch.setattr(fmc.os, "kill", _forbid_os_kill)

    # Case 1: STILL_ACTIVE (259) -> alive (False)
    k_alive = _FakeKernel32(handle=1234, exit_code=259)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: k_alive, raising=False)
    assert _pid_confirmed_dead(4242) is False
    assert k_alive.closed is True

    # Case 2: terminated (exit_code == 0) -> confirmed dead (True)
    k_dead = _FakeKernel32(handle=1234, exit_code=0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: k_dead, raising=False)
    assert _pid_confirmed_dead(4242) is True
    assert k_dead.closed is True

    # Case 3: OpenProcess == 0, ERROR_INVALID_PARAMETER (87) -> confirmed dead (True)
    k_missing = _FakeKernel32(handle=0, exit_code=0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: k_missing, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 87, raising=False)
    assert _pid_confirmed_dead(4242) is True

    # Case 4: OpenProcess == 0, ERROR_ACCESS_DENIED (5) -> alive (False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    assert _pid_confirmed_dead(4242) is False


def test_gitattributes_enforces_lf_for_pinned_split_manifest():
    """Regression guard for Windows CI (core.autocrlf=true): keep split manifest strictly LF so SHA-256 matches."""
    gitattributes = Path(".gitattributes")
    assert gitattributes.exists(), ".gitattributes must exist to enforce LF line endings on Windows"
    txt = gitattributes.read_text(encoding="utf-8")
    assert "reports/ws_d/round2_verified/splits/*.json text eol=lf" in txt

    raw = DEFAULT_SPLIT_MANIFEST_PATH.read_bytes()
    assert b"\r\n" not in raw, f"{DEFAULT_SPLIT_MANIFEST_PATH} must not contain CRLF bytes"
    assert compute_file_sha256(DEFAULT_SPLIT_MANIFEST_PATH) == "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"


def test_cli_compare_models_help_and_lock_exit(tmp_path: Path):
    parser = build_parser()
    args = parser.parse_args(["compare-models", "--headless", "--replay-limit", "3", "--replay-view", "sim2f-im"])
    assert args.cmd == "compare-models"
    assert args.headless is True
    assert args.replay_limit == 3
    assert args.replay_view == "sim2f-im"

    lock_file = tmp_path / "owner.lock"
    lock_file.write_text(json.dumps({"pid": os.getpid(), "owner": "demo"}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "paxini_grip.cli", "compare-models", "--hw-lock", str(lock_file), "--no-viewer"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "stop your running Paxini demo" in proc.stderr
