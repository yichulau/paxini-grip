"""Tests for the 4-model frozen side-by-side comparison runner (`paxini-grip compare-models`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.cli import build_parser
from paxini_grip.episode_qc import compute_raw_tactile_sha256
from paxini_grip.four_model_compare import (
    DATASET_ROLE_EVALUATION_ONLY,
    DEFAULT_FOUR_MODEL_SPECS,
    DEFAULT_SPLIT_MANIFEST_PATH,
    EVAL_PURPOSE,
    NOT_BREAD_LABEL,
    PREPROCESSING_GEN5_RAW,
    PREPROCESSING_WS_D_DEFENDED,
    UNCERTAIN_LABEL,
    CompareModelSpec,
    FourModelSessionMetrics,
    HardwareContentionError,
    HoldoutGuardError,
    ManifestVerificationError,
    ModelPinchEvaluation,
    RawCapturedPinch,
    check_hardware_contention,
    compute_file_sha256,
    evaluate_pinch_across_models,
    format_model_panel_markdown,
    format_terminal_comparison_table,
    load_holdout_sha_guard_set,
    load_manifest_specs,
    load_replay_episodes,
    prompt_operator_ground_truth,
    run_four_model_compare,
    verify_and_load_model_manifest,
)
from paxini_grip.shortcut_defences import apply_shortcut_defences
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_DISPLAY_NAMES, DEFAULT_BAKERY_JOINT_CLASSES, TacNetV2

HF_CACHED_SNAPSHOT = Path(
    "/Users/yclau/.cache/paxini-hf-shared/"
    "datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/"
    "f5e872b406ffda029930e7fd7c828658adadd386"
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


def test_manifest_fails_loudly_on_missing_or_mismatched_binary(tmp_path: Path):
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


def test_honest_abstention_never_leaks_bread_class_or_percentage():
    bread_display_names = list(DEFAULT_BAKERY_DISPLAY_NAMES.values())
    for decision, visible_lbl in ((NOT_BREAD_LABEL, "ABSTAIN / NOT BREAD"), (UNCERTAIN_LABEL, "UNCERTAIN")):
        ev = ModelPinchEvaluation(
            model_id="B_prime_finetune",
            display_label="Corrected B' Fine-Tuned",
            preprocessing_path=PREPROCESSING_WS_D_DEFENDED,
            has_pretrain_overlap_caveat=True,
            decision=decision,
            is_abstained=True,
            is_ood=(decision == NOT_BREAD_LABEL),
            ood_distance=14.2,
            ood_threshold=7.86,
            effective_ood_threshold=7.86,
            public_abstention_reasons=("global_ood",) if decision == NOT_BREAD_LABEL else ("low_confidence",),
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
        term_tbl = format_terminal_comparison_table({"B_prime_finetune": ev}, ["B_prime_finetune"], pinch_index=1)
        for text in (panel_md, term_tbl):
            assert "%" not in text, f"Abstaining output leaked percentage: {text}"
            for disp in bread_display_names:
                assert disp not in text, f"Abstaining output leaked bread class {disp!r}: {text}"
            for slug in DEFAULT_BAKERY_JOINT_CLASSES:
                assert slug not in text, f"Abstaining output leaked class slug {slug!r}: {text}"


def test_hardware_contention_guard_blocks_on_live_lock_and_busy_port_without_killing(tmp_path: Path):
    # 1. Held lock with a live PID (use parent PID, definitely alive and != os.getpid())
    lock_file = tmp_path / "owner.lock"
    live_other_pid = os.getppid()
    lock_file.write_text(json.dumps({"pid": live_other_pid, "owner": "demo_runner"}), encoding="utf-8")
    with pytest.raises(HardwareContentionError, match="stop your running Paxini demo"):
        check_hardware_contention(["/dev/cu.usbmodem9999"], lock_path=lock_file)

    # Confirm the other process is still alive (never killed!)
    os.kill(live_other_pid, 0)

    # 2. Free lock, but lsof reports another PID holding the port
    lock_file.unlink()
    with pytest.raises(HardwareContentionError, match="currently in use by"):
        check_hardware_contention(
            ["/dev/cu.usbmodem9999"],
            lock_path=lock_file,
            lsof_runner=lambda _port: (0, f"p{live_other_pid}\ncpython3\n"),
        )

    # 3. Free lock + free port -> succeeds
    resolved = check_hardware_contention(
        ["/dev/cu.usbmodem9999"],
        lock_path=lock_file,
        lsof_runner=lambda _port: (1, ""),
    )
    assert resolved == ["/dev/cu.usbmodem9999"]


def test_holdout_guard_blocks_untouched_final_holdout_episode(tmp_path: Path):
    ts, tax, wr, met, fnames = _synthetic_pinch_arrays(n_fingers=4, seed=123)
    ep_npz = tmp_path / "holdout_probe.npz"
    np.savez(ep_npz, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met, finger_names=np.array(fnames))
    ep_sha = compute_raw_tactile_sha256(tax, wr)

    fake_split = tmp_path / "fake_split.json"
    fake_split.write_text(
        json.dumps({"splits": {"untouched_final_holdout": [{"raw_tactile_sha256": ep_sha}]}}),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutGuardError, match="untouched_final_holdout"):
        load_replay_episodes([ep_npz], split_manifest_path=fake_split)


def test_operator_prompt_and_session_metrics():
    answers = iter(["1", "n", "s", "q"])
    gt1, q1 = prompt_operator_ground_truth(input_fn=lambda _: next(answers))
    assert (gt1, q1) == ("croissant|verified_fresh", False)
    gt2, q2 = prompt_operator_ground_truth(input_fn=lambda _: next(answers))
    assert (gt2, q2) == (NOT_BREAD_LABEL, False)
    gt3, q3 = prompt_operator_ground_truth(input_fn=lambda _: next(answers))
    assert (gt3, q3) == (None, False)
    gt4, q4 = prompt_operator_ground_truth(input_fn=lambda _: next(answers))
    assert (gt4, q4) == (None, True)

    m = FourModelSessionMetrics(["Gen5_Prod"])
    ev_bread = ModelPinchEvaluation(
        model_id="Gen5_Prod",
        display_label="Gen 5",
        preprocessing_path=PREPROCESSING_GEN5_RAW,
        has_pretrain_overlap_caveat=False,
        decision="BREAD",
        is_abstained=False,
        is_ood=False,
        ood_distance=5.0,
        ood_threshold=21.3,
        effective_ood_threshold=18.0,
        public_abstention_reasons=(),
        visible_prediction_label="Fresh Croissant",
        visible_predicted_class="croissant|verified_fresh",
        visible_confidence_pct=91.0,
        visible_runner_up_label="Stale Croissant",
        visible_runner_up_pct=5.0,
        visible_gap_pp=86.0,
        qa_status="PASS",
        total_latency_ms=3.0,
        forward_latency_ms=1.0,
        raw_logits=(1.0,) * 6,
        raw_probabilities={c: 1.0 / 6.0 for c in DEFAULT_BAKERY_JOINT_CLASSES},
        raw_argmax_class="croissant|verified_fresh",
        raw_argmax_confidence=0.91,
        raw_runner_up_class="croissant|verified_stale",
        raw_runner_up_confidence=0.05,
        physics_summary={},
    )
    ev_neg = ModelPinchEvaluation(
        **{
            **ev_bread.__dict__,
            "decision": NOT_BREAD_LABEL,
            "is_abstained": True,
            "is_ood": True,
            "visible_prediction_label": "ABSTAIN / NOT BREAD",
            "visible_predicted_class": None,
            "visible_confidence_pct": None,
            "visible_runner_up_label": None,
            "visible_runner_up_pct": None,
            "visible_gap_pp": None,
            "qa_status": NOT_BREAD_LABEL,
        }
    )
    m.record_pinch({"Gen5_Prod": ev_bread}, "croissant|verified_fresh")
    m.record_pinch({"Gen5_Prod": ev_neg}, NOT_BREAD_LABEL)
    m.record_pinch({"Gen5_Prod": ev_bread}, None)  # skipped
    assert m.labeled_pinches == 2
    assert m.total_pinches == 3
    assert m.rolling_accuracy("Gen5_Prod") == pytest.approx(1.0)
    cm_md = m.format_confusion_matrix_markdown("Gen5_Prod")
    assert "Crois-Fr" in cm_md and "NOT_BREAD" in cm_md


def test_offline_vs_live_parity_storage_and_rrd_generation_synthetic(tmp_path: Path):
    # Create 2 synthetic .npz episodes with baseline offset so raw vs shortcut-defended diverge meaningfully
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

    # Record checksums of all 4 model binaries before run
    pre_checksums = {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS}

    eval_dir = tmp_path / "eval_out"
    rrd_path = tmp_path / "compare_synthetic.rrd"
    res = run_four_model_compare(
        replay_paths=ep_paths,
        eval_dir=eval_dir,
        session_id="test_synth_session",
        save_rrd=rrd_path,
        headless=True,
    )

    # Checksum invariance proof
    post_checksums = {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS}
    assert post_checksums == pre_checksums

    # Valid .rrd file produced
    assert rrd_path.exists() and rrd_path.stat().st_size > 1000

    # Evaluation-only storage tags verified in manifest, episode meta JSON, and episode NPZ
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
        with np.load(ep_rec["npz_path"], allow_pickle=False) as d_saved:
            assert str(d_saved["dataset_role"].item()) == DATASET_ROLE_EVALUATION_ONLY
            assert bool(d_saved["exclude_from_training"].item()) is True
            assert str(d_saved["purpose"].item()) == EVAL_PURPOSE
        # Verify <= 1e-5 parity against independent offline reference path
        with np.load(ep_src, allow_pickle=False) as d_src:
            ts = np.array(d_src["timestamps_s"], dtype=np.float64)
            tax = np.array(d_src["tactile_taxels"], dtype=np.float32)
            wr = np.array(d_src["resultant_wrench"], dtype=np.float32)
            met = np.array(d_src["contact_metrics"], dtype=np.float32)
            fnames = [str(x) for x in d_src["finger_names"].tolist()]
        for lm in loaded_models:
            mid = lm.record.model_id
            if lm.record.preprocessing_path == PREPROCESSING_GEN5_RAW:
                ep_ref = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
            else:
                ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
                ep_ref = extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=fnames)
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
def test_real_independent_val_four_model_replay_parity(tmp_path: Path):
    """Verify <= 1e-5 offline-vs-live parity on 3 real HF independent_val episodes across all 4 models."""
    pre_checksums = {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS}
    rrd_path = tmp_path / "real_indep_val_4model.rrd"
    res = run_four_model_compare(
        replay_paths=[HF_CACHED_SNAPSHOT],
        replay_limit=3,
        replay_view="sim2f-im",
        split_manifest_path=DEFAULT_SPLIT_MANIFEST_PATH,
        eval_dir=tmp_path / "eval_real",
        session_id="indep_val_parity_test",
        save_rrd=rrd_path,
        headless=True,
    )

    assert {s.model_id: compute_file_sha256(s.npz_path) for s in DEFAULT_FOUR_MODEL_SPECS} == pre_checksums
    assert rrd_path.exists() and rrd_path.stat().st_size > 2000
    assert len(res["episodes"]) == 3

    holdout_shas = load_holdout_sha_guard_set(DEFAULT_SPLIT_MANIFEST_PATH)
    loaded_models = verify_and_load_model_manifest(load_manifest_specs())
    for ep_rec in res["episodes"]:
        meta = json.loads(Path(ep_rec["meta_path"]).read_text(encoding="utf-8"))
        assert meta["source_metadata"]["split_bucket"] == "independent_val"
        assert meta["source_metadata"]["full_episode_raw_tactile_sha256"] not in holdout_shas
        assert meta["dataset_role"] == DATASET_ROLE_EVALUATION_ONLY
        assert meta["exclude_from_training"] is True
        with np.load(ep_rec["npz_path"], allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"], dtype=np.float32)
            wr = np.array(d["resultant_wrench"], dtype=np.float32)
            met = np.array(d["contact_metrics"], dtype=np.float32) if "contact_metrics" in d.files else None
            fnames = [str(x) for x in d["finger_names"].tolist()]
        assert fnames == ["Index-Tip", "Middle-Tip"]
        for lm in loaded_models:
            mid = lm.record.model_id
            if lm.record.preprocessing_path == PREPROCESSING_GEN5_RAW:
                ep_ref = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames)
            else:
                ts_c, tax_c, wr_c, _, _ = apply_shortcut_defences(ts, tax, wr)
                ep_ref = extract_episode_tensors(ts_c, tax_c, wr_c, None, finger_names=fnames)
            ref_logits, ref_probs, _, ref_ood, _ = lm.model.forward_episode(ep_ref)
            got = ep_rec["model_outputs"][mid]
            assert float(np.max(np.abs(np.array(got["raw_logits"]) - ref_logits))) <= 1e-5
            got_probs = np.array([got["raw_probabilities"][c] for c in lm.model.class_names])
            assert float(np.max(np.abs(got_probs - ref_probs))) <= 1e-5
            assert abs(float(got["ood_distance"]) - float(ref_ood)) <= 1e-5


def test_cli_compare_models_help_and_lock_exit(tmp_path: Path):
    parser = build_parser()
    args = parser.parse_args(["compare-models", "--headless", "--replay-limit", "3", "--replay-view", "sim2f-im"])
    assert args.cmd == "compare-models"
    assert args.headless is True
    assert args.replay_limit == 3
    assert args.replay_view == "sim2f-im"

    lock_file = tmp_path / "owner.lock"
    lock_file.write_text(json.dumps({"pid": os.getppid(), "owner": "demo"}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "paxini_grip.cli", "compare-models", "--hw-lock", str(lock_file), "--no-viewer"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "stop your running Paxini demo" in proc.stderr
