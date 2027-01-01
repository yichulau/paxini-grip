"""Unit tests for scripts/clp_colab_train.py G6 review safeguards."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from scripts.clp_colab_train import (
    CLASSES_6,
    GEN5_PRETRAIN_OVERLAP_DISCLOSURE,
    _hash_threshold_bucket,
    capture_rng_states,
    deterministic_staging_partition,
    evaluate_promotion_gate,
    restore_rng_states,
    train_staging_gpu_candidate_with_resume,
    validate_checkpoint_resume_metadata,
    validate_staging_root_isolated,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOF_REPORT_PATH = REPO_ROOT / "reports" / "clp_staging_l4_proof.json"


def _make_model_report(
    model_id: str,
    *,
    joint_acc: float,
    macro_f1: float,
    freshness_acc: float = 0.95,
    product_acc: float = 0.95,
    ece: float = 0.08,
    sim2f_im_acc: float = 0.85,
    init_overlap: bool = False,
) -> Dict[str, Any]:
    return {
        "model_id": model_id,
        "init_weights_overlap_eval_cohort": init_overlap,
        "specimen_level": {
            "n": 133,
            "joint_6class_acc": joint_acc,
            "product_acc": product_acc,
            "freshness_acc": freshness_acc,
            "macro_f1": macro_f1,
            "ece_10bin": ece,
        },
        "sim2f_index_middle_joint_acc": sim2f_im_acc,
    }


def _make_synthetic_records(start_idx: int, count: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(start_idx, start_idx + count):
        cls = CLASSES_6[i % len(CLASSES_6)]
        sid = f"SPEC_{i:04d}"
        raw_sha = hashlib.sha256(f"raw|{sid}".encode("utf-8")).hexdigest()
        act_sha = hashlib.sha256(f"act|{sid}".encode("utf-8")).hexdigest()
        rows.append(
            {
                "physical_specimen_id": sid,
                "joint_class": cls,
                "batch_id": f"batch_{i // 20:02d}",
                "raw_tactile_sha256": raw_sha,
                "active_contact_tactile_sha256": act_sha,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# P1-1: Overlap-aware promotion gate & Gen 5 champion-delta comparison
# ---------------------------------------------------------------------------


def test_promotion_gate_returns_inconclusive_pretrain_overlap_never_eligible():
    champion = _make_model_report(
        "gen5_champion", joint_acc=0.8872, macro_f1=0.8614, freshness_acc=0.9398, ece=0.0953, sim2f_im_acc=0.7218
    )
    baseline = _make_model_report(
        "mechanical_baseline", joint_acc=0.5940, macro_f1=0.5789, freshness_acc=0.7293, ece=0.1037, sim2f_im_acc=0.4662
    )
    candidate = _make_model_report(
        "staging_gpu_candidate",
        joint_acc=0.9323,
        macro_f1=0.9290,
        freshness_acc=0.9624,
        ece=0.0869,
        sim2f_im_acc=0.8797,
        init_overlap=True,
    )
    parity = {"passed": True, "max_abs_diff_logits": 1.7e-6, "max_abs_diff_probs": 4.2e-7}

    verdict = evaluate_promotion_gate(
        candidate,
        baseline_report=baseline,
        parity_report=parity,
        champion_report=champion,
        init_weights_overlap_eval_cohort=True,
    )

    assert verdict["decision"] == "INCONCLUSIVE_PRETRAIN_OVERLAP"
    assert verdict["decision"] != "ELIGIBLE_PENDING_YC_APPROVAL"
    assert verdict["promotion_eligible"] is False
    assert verdict["pretrain_overlap_detected"] is True
    assert verdict["auto_promoted"] is False
    assert verdict["checks"]["no_pretrain_eval_cohort_overlap"] is False
    assert verdict["technical_failed_gates"] == []
    assert verdict["failed_gates"] == ["no_pretrain_eval_cohort_overlap"]
    assert "358/475" in verdict["overlap_disclosure"]
    assert "890" in verdict["overlap_disclosure"]

    # Also verify fail-closed when overlap flag is only on candidate_report
    verdict_from_report_flag = evaluate_promotion_gate(
        candidate,
        baseline_report=baseline,
        parity_report=parity,
        champion_report=champion,
    )
    assert verdict_from_report_flag["decision"] == "INCONCLUSIVE_PRETRAIN_OVERLAP"
    assert verdict_from_report_flag["promotion_eligible"] is False


def test_promotion_gate_champion_delta_and_clean_eligibility():
    champion = _make_model_report(
        "gen5_champion", joint_acc=0.8872, macro_f1=0.8614, freshness_acc=0.9398, ece=0.0953, sim2f_im_acc=0.7218
    )
    baseline = _make_model_report(
        "mechanical_baseline", joint_acc=0.5940, macro_f1=0.5789, freshness_acc=0.7293, ece=0.1037, sim2f_im_acc=0.4662
    )
    parity = {"passed": True}

    # 1. Clean cohort candidate beating both mechanical baseline and Gen 5 champion
    clean_winner = _make_model_report(
        "clean_challenger",
        joint_acc=0.9150,
        macro_f1=0.9010,
        freshness_acc=0.9550,
        ece=0.0710,
        sim2f_im_acc=0.8400,
        init_overlap=False,
    )
    ok_verdict = evaluate_promotion_gate(
        clean_winner,
        baseline_report=baseline,
        parity_report=parity,
        champion_report=champion,
        init_weights_overlap_eval_cohort=False,
    )
    assert ok_verdict["decision"] == "ELIGIBLE_PENDING_YC_APPROVAL"
    assert ok_verdict["promotion_eligible"] is True
    assert ok_verdict["auto_promoted"] is False
    assert ok_verdict["champion_comparison"]["non_regression_passed"] is True
    assert ok_verdict["champion_comparison"]["joint_6class_acc_delta"] == pytest.approx(0.0278, abs=1e-4)
    assert ok_verdict["champion_comparison"]["macro_f1_delta"] == pytest.approx(0.0396, abs=1e-4)
    assert ok_verdict["champion_comparison"]["sim2f_index_middle_joint_acc_delta"] == pytest.approx(0.1182, abs=1e-4)

    # 2. Candidate passing floors & beating mechanical baseline, but regressing below Gen 5 champion -> REJECT
    regressed_vs_champ = _make_model_report(
        "weaker_than_gen5",
        joint_acc=0.8200,
        macro_f1=0.8000,
        freshness_acc=0.8800,
        ece=0.1000,
        sim2f_im_acc=0.7000,
        init_overlap=False,
    )
    rej_verdict = evaluate_promotion_gate(
        regressed_vs_champ,
        baseline_report=baseline,
        parity_report=parity,
        champion_report=champion,
        init_weights_overlap_eval_cohort=False,
    )
    assert rej_verdict["decision"] == "REJECT"
    assert rej_verdict["promotion_eligible"] is False
    assert rej_verdict["checks"]["beats_or_matches_champion_joint_acc"] is False
    assert rej_verdict["checks"]["beats_or_matches_champion_macro_f1"] is False
    assert rej_verdict["champion_comparison"]["non_regression_passed"] is False
    assert rej_verdict["champion_comparison"]["joint_6class_acc_delta"] < 0.0

    # 3. Failing champion gate even WITH overlap must still REJECT (not INCONCLUSIVE)
    rej_overlap_verdict = evaluate_promotion_gate(
        regressed_vs_champ,
        baseline_report=baseline,
        parity_report=parity,
        champion_report=champion,
        init_weights_overlap_eval_cohort=True,
    )
    assert rej_overlap_verdict["decision"] == "REJECT"


def test_committed_l4_proof_report_consistent_with_overlap_aware_gate():
    report = json.loads(PROOF_REPORT_PATH.read_text(encoding="utf-8"))
    models = report["seven_model_staging_dev_val_comparison"]["models"]
    parity = report["pytorch_vs_numpy_parity"]

    # Plain disclosure check in report header & candidate disclosure
    hdr_disc = report["integrity_and_safety_guarantees"]["gen5_historical_val_overlap_disclosure"]
    assert "358/475" in hdr_disc
    assert "890" in hdr_disc
    assert "INCONCLUSIVE_PRETRAIN_OVERLAP" in hdr_disc

    recomputed_cand = evaluate_promotion_gate(
        models["staging_gpu_candidate"],
        baseline_report=models["mechanical_baseline"],
        parity_report=parity["staging_gpu_candidate"],
        champion_report=models["gen5_champion"],
        init_weights_overlap_eval_cohort=True,
        overlap_disclosure=GEN5_PRETRAIN_OVERLAP_DISCLOSURE,
    )
    recorded_cand = report["promotion_gate_decisions"]["staging_gpu_candidate"]
    assert recorded_cand["decision"] == "INCONCLUSIVE_PRETRAIN_OVERLAP"
    assert recorded_cand["decision"] == recomputed_cand["decision"]
    assert recorded_cand["promotion_eligible"] is False
    assert recorded_cand["champion_comparison"] == recomputed_cand["champion_comparison"]
    assert recorded_cand["reevaluated_under_overlap_aware_rule"] is True

    recorded_inf = report["promotion_gate_decisions"]["inferior_shuffled_candidate"]
    assert recorded_inf["decision"] == "REJECT"
    assert recorded_inf["promotion_eligible"] is False
    assert recorded_inf["champion_comparison"]["non_regression_passed"] is False


def test_committed_l4_proof_report_discloses_pre_fix_provenance():
    report = json.loads(PROOF_REPORT_PATH.read_text(encoding="utf-8"))
    assert "proof_provenance_disclosure" in report
    prov = report["proof_provenance_disclosure"]

    assert prov["executed_on_pre_fix_code"] is True
    assert "3ee249d" in prov["pre_fix_reference"]
    assert prov["partition_produced_by_superseded_rank_quota_splitter"] is True
    assert prov["partition_assignments_json_written_during_run"] is False
    assert prov["resume_checkpoint_saved_torch_numpy_rng_states"] is False
    assert prov["fresh_l4_rerun_required_for_live_p1_2_and_p2_evidence"] is True
    assert prov["offline_unit_tests_verify_p1_2_and_p2"] is True

    summary = prov["summary"]
    assert "3ee249d" in summary
    assert "624/133/133" in summary
    assert "rank-quota" in summary
    assert "partition_assignments.json" in summary
    assert "RNG" in summary
    assert "Torch" in summary and "NumPy" in summary
    assert "fresh L4 rerun" in summary
    assert "P1-2" in summary and "P2" in summary
    assert "offline" in summary


# ---------------------------------------------------------------------------
# P1-2: Immutable hash-threshold partitioning + partition_assignments.json
# ---------------------------------------------------------------------------


def test_hash_threshold_bucket_matches_spec_formula():
    salt = "paxini_clp_staging_split_v1"
    for i in range(60):
        cls = CLASSES_6[i % len(CLASSES_6)]
        sid = f"SPEC_{i:04d}"
        digest = hashlib.sha256(f"{salt}|{cls}|{sid}".encode("utf-8")).hexdigest()
        u = int(digest[:8], 16) / float(2**32)
        expected = "staging_train" if u < 0.70 else ("staging_dev_val" if u < 0.85 else "staging_locked_eval")
        assert _hash_threshold_bucket(sid, cls, salt=salt) == expected


def test_partition_stability_and_persistence_when_new_specimens_added(tmp_path: Path):
    assignments_path = tmp_path / "splits" / "partition_assignments.json"

    initial_records = _make_synthetic_records(0, 120)
    split_1 = deterministic_staging_partition(initial_records, assignments_path=assignments_path)

    assert assignments_path.exists()
    persisted_1 = json.loads(assignments_path.read_text(encoding="utf-8"))
    assert persisted_1["n_assigned_specimens"] == 120
    assert split_1["assignment_method"] == "fixed_sha256_hash_threshold_v1"
    assert split_1["unique_specimens"]["staging_train"] > 0
    assert split_1["unique_specimens"]["staging_dev_val"] > 0
    assert split_1["unique_specimens"]["staging_locked_eval"] > 0

    initial_map = {
        r["physical_specimen_id"]: bucket
        for bucket, rows in split_1["splits"].items()
        for r in rows
    }
    locked_before = {r["physical_specimen_id"] for r in split_1["splits"]["staging_locked_eval"]}
    assert len(locked_before) > 0

    # Add 180 brand-new specimens -> existing 120 specimens MUST NEVER move partitions
    expanded_records = initial_records + _make_synthetic_records(120, 180)
    split_2 = deterministic_staging_partition(expanded_records, assignments_path=assignments_path)

    expanded_map = {
        r["physical_specimen_id"]: bucket
        for bucket, rows in split_2["splits"].items()
        for r in rows
    }
    for sid, old_bucket in initial_map.items():
        assert expanded_map[sid] == old_bucket, f"Specimen {sid} moved from {old_bucket} to {expanded_map[sid]}!"

    locked_after = {r["physical_specimen_id"] for r in split_2["splits"]["staging_locked_eval"]}
    assert locked_before.issubset(locked_after)

    persisted_2 = json.loads(assignments_path.read_text(encoding="utf-8"))
    assert persisted_2["n_assigned_specimens"] == 300

    # Even if thresholds or salt are altered later, previously persisted specimens stay immutable
    split_3 = deterministic_staging_partition(
        expanded_records + _make_synthetic_records(300, 30),
        train_frac=0.50,
        dev_val_frac=0.25,
        salt="different_salt_v99",
        assignments_path=assignments_path,
    )
    map_3 = {
        r["physical_specimen_id"]: bucket
        for bucket, rows in split_3["splits"].items()
        for r in rows
    }
    for sid, old_bucket in expanded_map.items():
        assert map_3[sid] == old_bucket

    # Mutating joint_class of an already-persisted specimen must fail closed
    tampered = [dict(initial_records[0], joint_class=CLASSES_6[1])]
    with pytest.raises(ValueError, match="changed joint_class"):
        deterministic_staging_partition(tampered, assignments_path=assignments_path)


# ---------------------------------------------------------------------------
# P2-(a): --resume fail-closed, metadata validation, and RNG state persistence
# ---------------------------------------------------------------------------


def test_resume_fails_closed_when_checkpoint_missing(tmp_path: Path):
    fake_init = tmp_path / "gen5.npz"
    fake_init.write_bytes(b"placeholder")
    ckpt_dir = tmp_path / "checkpoints"
    out_npz = tmp_path / "artifacts" / "cand.npz"

    with pytest.raises(FileNotFoundError, match="FAIL-CLOSED RESUME"):
        train_staging_gpu_candidate_with_resume(
            init_model_npz=fake_init,
            view_arrays=[],
            y_train=np.array([0, 1], dtype=np.int64),
            checkpoint_dir=ckpt_dir,
            out_npz=out_npz,
            dataset_fingerprint="abc123",
            epochs=40,
            lr=4.0e-4,
            seed=42,
            resume=True,
        )


def test_checkpoint_resume_metadata_validation():
    base_ckpt = {
        "dataset_fingerprint": "fp_good",
        "epochs_total": 40,
        "lr": 4.0e-4,
        "seed": 42,
        "init_model_sha256": "sha_gen5_01",
    }
    # Matching metadata succeeds
    validate_checkpoint_resume_metadata(
        base_ckpt,
        dataset_fingerprint="fp_good",
        epochs=40,
        lr=4.0e-4,
        seed=42,
        init_model_sha256="sha_gen5_01",
    )

    # Every individual hyperparameter / fingerprint / init_sha mismatch fails closed
    mismatch_cases = [
        {"dataset_fingerprint": "fp_other"},
        {"epochs": 50},
        {"lr": 1.0e-3},
        {"seed": 99},
        {"init_model_sha256": "sha_other"},
    ]
    for override in mismatch_cases:
        kwargs = {
            "dataset_fingerprint": "fp_good",
            "epochs": 40,
            "lr": 4.0e-4,
            "seed": 42,
            "init_model_sha256": "sha_gen5_01",
        }
        kwargs.update(override)
        with pytest.raises(ValueError, match="FAIL-CLOSED RESUME"):
            validate_checkpoint_resume_metadata(base_ckpt, **kwargs)


def test_rng_state_persistence_numpy_and_torch_contract():
    class _FakeByteTensor:
        def __init__(self, state_tuple, device="cpu"):
            self.state_tuple = state_tuple
            self.device = device

        def cpu(self):
            return _FakeByteTensor(self.state_tuple, device="cpu")

    class _FakeCuda:
        def __init__(self):
            self._rng = np.random.RandomState(2027)

        def is_available(self):
            return True

        def get_rng_state_all(self):
            # Simulate tensor loaded onto CUDA on resume by tagging device="cuda"
            return [_FakeByteTensor(self._rng.get_state(), device="cuda")]

        def set_rng_state_all(self, states):
            assert len(states) == 1
            assert states[0].device == "cpu"
            self._rng.set_state(states[0].state_tuple)

        def draw(self):
            return self._rng.rand(4).tolist()

    class _FakeTorch:
        def __init__(self):
            self._cpu_rng = np.random.RandomState(1337)
            self.cuda = _FakeCuda()

        def get_rng_state(self):
            return _FakeByteTensor(self._cpu_rng.get_state(), device="cuda")

        def set_rng_state(self, state):
            assert state.device == "cpu"
            self._cpu_rng.set_state(state.state_tuple)

        def draw_cpu(self):
            return self._cpu_rng.rand(4).tolist()

    fake_torch = _FakeTorch()
    np.random.seed(42)
    _ = np.random.rand(5)

    saved = capture_rng_states(torch_module=fake_torch)
    assert "numpy_rng_state" in saved
    assert "torch_cpu_rng_state" in saved
    assert "torch_cuda_rng_state_all" in saved

    # Expected stream immediately after checkpoint
    expected_np = np.random.rand(6).tolist()
    expected_torch_cpu = fake_torch.draw_cpu()
    expected_torch_cuda = fake_torch.cuda.draw()

    # Scramble RNG states arbitrarily
    np.random.seed(9999)
    _ = np.random.rand(50)
    _ = fake_torch.draw_cpu()
    _ = fake_torch.cuda.draw()

    # Restore and verify bit-exact continuation across NumPy + Torch CPU + Torch CUDA
    restore_rng_states(saved, torch_module=fake_torch)
    assert np.random.rand(6).tolist() == expected_np
    assert fake_torch.draw_cpu() == expected_torch_cpu
    assert fake_torch.cuda.draw() == expected_torch_cuda

    # Missing RNG states fail closed
    with pytest.raises(ValueError, match="numpy_rng_state"):
        restore_rng_states({}, torch_module=fake_torch)
    with pytest.raises(ValueError, match="torch_cpu_rng_state"):
        restore_rng_states({"numpy_rng_state": np.random.get_state()}, torch_module=fake_torch)


# ---------------------------------------------------------------------------
# P2-(b): --staging-root isolation guard before any rmtree
# ---------------------------------------------------------------------------


def test_validate_staging_root_isolated_blocks_ws_d_and_source_shifts(tmp_path: Path):
    shifts_dir = tmp_path / "source_shifts"
    ws_d_splits = tmp_path / "ws_d_archive" / "splits"
    shifts_dir.mkdir(parents=True)
    ws_d_splits.mkdir(parents=True)

    # Valid isolated sibling directory passes
    safe_root = tmp_path / "clp_staging"
    assert validate_staging_root_isolated(
        safe_root, protected_dirs=[shifts_dir, ws_d_splits]
    ) == safe_root.resolve()

    # Inside, equal to, or ancestor of protected dirs MUST be rejected
    bad_roots = [
        shifts_dir,
        shifts_dir / "nested",
        ws_d_splits,
        ws_d_splits / "nested",
        tmp_path,  # ancestor of protected dirs!
        tmp_path / "paxini_ces_ws_d" / "sub",
        tmp_path / "unpacked_shifts" / "sub",
        REPO_ROOT,
        REPO_ROOT / "staging_tmp",
        Path("/"),
    ]
    for bad in bad_roots:
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            validate_staging_root_isolated(bad, protected_dirs=[shifts_dir, ws_d_splits])
