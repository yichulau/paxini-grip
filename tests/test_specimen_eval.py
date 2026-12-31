"""Unit tests for WS-D Sections 10 & 11 specimen- & batch-grouped evaluation framework."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from paxini_grip.blind_classifier import PHYS_FEATURE_NAMES
from paxini_grip.specimen_eval import (
    CLASSES_6,
    CONFIDENCE_THRESHOLDS,
    DEFAULT_P4_SPLIT_PATH,
    DEFAULT_P6_SPLIT_PATH,
    EXPECTED_P6_SHA256,
    MASKED_PHYS_FEATURE_NAMES,
    MASKED_PHYS_INDICES,
    PROSPECTIVE_SPLIT_NAME,
    SKU_NAMES,
    HierarchicalTwoStageClassifier,
    HoldoutLeakageError,
    MaskedPhysicsFlatClassifier,
    aggregate_cluster_predictions,
    assert_no_holdout_leakage,
    assign_cluster_keys,
    build_synthetic_smoke_dataset,
    cluster_bootstrap_ci,
    evaluate_section11_scorecard,
    evaluate_unseen_group_slices,
    get_unmasked_phys_indices,
    load_episodes_from_new_data_dir,
    load_ws_b_splits,
    mask_physics_features,
    read_hard_surface_telemetry_readonly,
    reserve_prospective_batches,
    resolve_index_middle_strict,
    run_evaluation_suite,
    write_prospective_reservation_rule,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. WS-B Split Integrity & Hard Holdout Lockout Tests
# ---------------------------------------------------------------------------


def test_ws_b_splits_load_and_lock_out_440_holdout_shas():
    p6_path = REPO_ROOT / DEFAULT_P6_SPLIT_PATH
    p4_path = REPO_ROOT / DEFAULT_P4_SPLIT_PATH
    bundle = load_ws_b_splits(p6_path, p4_path, expected_p6_sha256=EXPECTED_P6_SHA256)

    assert bundle.p6_sha256 == EXPECTED_P6_SHA256
    assert len(bundle.p6_train) == 890
    assert len(bundle.p6_val) == 475
    assert len(bundle.p4_train) == 674
    assert len(bundle.p4_val) == 403
    assert len(bundle.forbidden_holdout_shas) == 440

    # Zero overlap verified between active sets and holdout
    active_shas = {
        str(r["raw_tactile_sha256"]).strip().lower()
        for r in (bundle.p6_train + bundle.p6_val)
    }
    assert len(active_shas & bundle.forbidden_holdout_shas) == 0


def test_holdout_lockout_raises_on_train_or_eval_contamination():
    forbidden = frozenset({"aaaa1111", "bbbb2222"})

    # Clean set passes
    assert_no_holdout_leakage(["cccc3333", "dddd4444"], forbidden, context="clean")

    # Single contaminated SHA (even uppercase / whitespace) raises HoldoutLeakageError
    with pytest.raises(HoldoutLeakageError, match="HOLDOUT LOCKOUT VIOLATION"):
        assert_no_holdout_leakage(["cccc3333", "  AAAA1111 "], forbidden, context="train")

    # Contaminated train or val row inside run_evaluation_suite raises HoldoutLeakageError
    synth = build_synthetic_smoke_dataset(seed=42, n_train_per_class=4, n_val_per_class=4)
    leaked_sha = next(iter(synth["forbidden_holdout_shas"]))

    bad_train = [dict(r) for r in synth["train_rows"]]
    bad_train[0]["raw_tactile_sha256"] = leaked_sha
    with pytest.raises(HoldoutLeakageError):
        run_evaluation_suite(
            train_rows=bad_train,
            val_rows=synth["val_rows"],
            p4_val_shas=synth["p4_val_shas"],
            tensors_train=synth["tensors_train"],
            tensors_val=synth["tensors_val"],
            forbidden_holdout_shas=synth["forbidden_holdout_shas"],
            historical_manifest_shas=synth["historical_manifest_shas"],
            historical_batch_ids=synth["historical_batch_ids"],
            n_resamples=20,
            seed=42,
        )

    bad_val = [dict(r) for r in synth["val_rows"]]
    bad_val[0]["raw_tactile_sha256"] = leaked_sha
    with pytest.raises(HoldoutLeakageError):
        run_evaluation_suite(
            train_rows=synth["train_rows"],
            val_rows=bad_val,
            p4_val_shas=synth["p4_val_shas"],
            tensors_train=synth["tensors_train"],
            tensors_val=synth["tensors_val"],
            forbidden_holdout_shas=synth["forbidden_holdout_shas"],
            historical_manifest_shas=synth["historical_manifest_shas"],
            historical_batch_ids=synth["historical_batch_ids"],
            n_resamples=20,
            seed=42,
        )


def test_load_ws_b_splits_rejects_wrong_sha256():
    p6_path = REPO_ROOT / DEFAULT_P6_SPLIT_PATH
    p4_path = REPO_ROOT / DEFAULT_P4_SPLIT_PATH
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ws_b_splits(p6_path, p4_path, expected_p6_sha256="0" * 64)


# ---------------------------------------------------------------------------
# 2. Prospective Jan 1-3, 2027 Reservation Rule Tests
# ---------------------------------------------------------------------------


def test_reserve_prospective_batches_jan1_3_and_unseen_batch(tmp_path: Path):
    hist_sha = "1111" * 16
    hist_batch = "B20261229-LAPTOPV2-CROIS-FRESH-R1"
    episodes = [
        # 1) Historical pre-cutoff in locked manifest -> NOT prospective
        {
            "episode_id": "ep_hist",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "bakery": "bakery_a",
            "operator": "op_1",
            "recorded_utc": "2026-12-29T06:10:00Z",
            "n_fingers": 4,
            "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        },
        # 2) Post-2027-01-01 episode reusing old batch_id -> STILL prospective_eval_jan1_3!
        {
            "episode_id": "ep_jan1_reused_batch",
            "raw_tactile_sha256": "2222" * 16,
            "batch_id": hist_batch,
            "bakery": "bakery_a",
            "operator": "op_2",
            "recorded_utc": "2027-01-01T00:00:00Z",
            "n_fingers": 4,
            "finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        },
        # 3) Unseen batch_id even with pre-cutoff timestamp -> prospective_eval_jan1_3!
        {
            "episode_id": "ep_unseen_batch_pre",
            "raw_tactile_sha256": "3333" * 16,
            "batch_id": "B20261231-BAKERYB-CROIS-FRESH-R1",
            "bakery": "bakery_b",
            "operator": "op_3",
            "recorded_utc": "2026-12-31T23:59:59Z",
            "n_fingers": 2,
            "finger_names": ["Index-Tip", "Middle-Tip"],
        },
        # 4) Jan 2 native 2F episode in new bakery -> prospective_eval_jan1_3!
        {
            "episode_id": "ep_jan2_native2f",
            "raw_tactile_sha256": "4444" * 16,
            "batch_id": "B20270102-BAKERYC-SOFT-STALE-R1",
            "bakery": "bakery_c",
            "operator": "op_4",
            "physical_specimen_id": "SPEC-BUN-01",
            "recorded_utc": "2027-01-02T10:30:00Z",
            "n_fingers": 2,
            "finger_names": ["Index-Tip", "Middle-Tip"],
        },
    ]

    rule = reserve_prospective_batches(
        episodes,
        historical_manifest_shas={hist_sha},
        cutoff_utc="2027-01-01T00:00:00Z",
    )

    assert rule["train_eligible_prospective_count"] == 0
    assert rule["historical_locked_count"] == 1
    assert rule["prospective_eval_jan1_3_count"] == 3
    assert rule["prospective_group_count"] == 3

    by_id = {a["episode_id"]: a for a in rule["assignments"]}
    assert by_id["ep_hist"]["assigned_split"] == "historical_locked"
    assert by_id["ep_jan1_reused_batch"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "recorded_utc_gte_cutoff" in by_id["ep_jan1_reused_batch"]["reasons"]
    assert by_id["ep_unseen_batch_pre"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "batch_id_absent_from_historical_manifest" in by_id["ep_unseen_batch_pre"]["reasons"]
    assert by_id["ep_jan2_native2f"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert by_id["ep_jan2_native2f"]["device_mode"] == "native_2F"

    # Grouped by (batch_id, bakery, operator, device_mode)
    assert "B20270102-BAKERYC-SOFT-STALE-R1|bakery_c|op_4|native_2F" in rule["prospective_groups"]
    assert f"{hist_batch}|bakery_a|op_2|4F" in rule["prospective_groups"]
    for grp in rule["prospective_groups"].values():
        assert grp["assigned_split"] == PROSPECTIVE_SPLIT_NAME
        assert grp["train_eligible"] is False

    # Write and re-read prospective_reservation_rule.json
    out_file = write_prospective_reservation_rule(rule, tmp_path / "prospective_reservation_rule.json")
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["prospective_eval_jan1_3_count"] == 3
    assert loaded["train_eligible_prospective_count"] == 0

    # Holdout SHA inside prospective batch must raise HoldoutLeakageError
    with pytest.raises(HoldoutLeakageError):
        reserve_prospective_batches(
            episodes,
            historical_manifest_shas={hist_sha},
            forbidden_holdout_shas={"4444" * 16},
        )


# ---------------------------------------------------------------------------
# 3. Cluster Grouping & Deterministic Cluster Bootstrap CI Tests
# ---------------------------------------------------------------------------


def test_cluster_grouping_historical_vs_prospective_and_bootstrap_determinism():
    # Historical records with auto-incrementing per-pinch IDs -> grouped by (batch_id, calibration_id)
    hist_records = [
        {
            "batch_id": "B20261229-R1",
            "calibration_id": "cal_A",
            "physical_specimen_id": f"B20261229-R1-S{i + 1:04d}",
            "recorded_at_utc": "2026-12-29T06:10:00+00:00",
        }
        for i in range(6)
    ] + [
        {
            "batch_id": "B20261229-R1",
            "calibration_id": "cal_B",
            "physical_specimen_id": f"B20261229-R1-S{i + 7:04d}",
            "recorded_at_utc": "2026-12-29T07:10:00+00:00",
        }
        for i in range(6)
    ]
    h_info = assign_cluster_keys(hist_records)
    assert h_info["n_clusters"] == 2
    assert h_info["historical_non_independent_specimen_ids_flagged"] is True
    assert h_info["grouping_basis_counts"] == {"batch_calibration": 12}
    assert "NON-INDEPENDENT" in str(h_info["warning"])

    # Prospective multi-pinch records -> grouped by (batch_id, physical_specimen_id)
    prosp_records = [
        {
            "batch_id": "B20270102-BAKERYB-R1",
            "calibration_id": "cal_jan2",
            "physical_specimen_id": f"LOAF-{i // 3:02d}",
            "recorded_utc": "2027-01-02T09:00:00Z",
        }
        for i in range(9)
    ]
    p_info = assign_cluster_keys(prosp_records)
    assert p_info["n_clusters"] == 3
    assert p_info["historical_non_independent_specimen_ids_flagged"] is False
    assert p_info["grouping_basis_counts"] == {"batch_specimen": 9}
    assert p_info["warning"] is None

    # Cluster aggregation: majority vote AND mean-probability
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    probs = np.array(
        [
            [0.60, 0.35, 0.05],
            [0.55, 0.40, 0.05],
            [0.05, 0.90, 0.05],  # majority vote -> 0 (2 vs 1), mean prob -> 1 (0.40 vs 0.55)
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
            [0.05, 0.05, 0.90],
            [0.05, 0.05, 0.90],
            [0.05, 0.05, 0.90],
        ],
        dtype=np.float64,
    )
    agg = aggregate_cluster_predictions(y_true, probs, p_info["cluster_keys"])
    assert agg["n_clusters"] == 3
    assert agg["majority_vote_preds"].tolist() == [0, 1, 2]
    assert agg["mean_prob_preds"].tolist() == [1, 1, 2]

    # Bootstrap determinism (seed=42, n_resamples=1000)
    preds = np.argmax(probs, axis=1)
    ci1 = cluster_bootstrap_ci(
        p_info["cluster_keys"],
        lambda idx: float(np.mean(y_true[idx] == preds[idx])),
        n_resamples=1000,
        seed=42,
    )
    ci2 = cluster_bootstrap_ci(
        p_info["cluster_keys"],
        lambda idx: float(np.mean(y_true[idx] == preds[idx])),
        n_resamples=1000,
        seed=42,
    )
    assert ci1 == ci2
    assert ci1["bootstrap_unit"] == "cluster"
    assert ci1["n_clusters"] == 3
    assert ci1["n_resamples"] == 1000
    assert ci1["ci_low"] <= ci1["point"] <= ci1["ci_high"]


# ---------------------------------------------------------------------------
# 4. Masked Physics Features & Hierarchical Two-Stage Probability Normalization
# ---------------------------------------------------------------------------


def test_masked_physics_indices_and_invariance():
    assert MASKED_PHYS_INDICES == (21, 22, 23, 24)
    assert tuple(PHYS_FEATURE_NAMES[i] for i in MASKED_PHYS_INDICES) == (
        "rise_time_s",
        "duration_s",
        "rise_to_dur_ratio",
        "active_finger_count",
    )
    assert MASKED_PHYS_FEATURE_NAMES == (
        "rise_time_s",
        "duration_s",
        "rise_to_dur_ratio",
        "active_finger_count",
    )

    keep_40 = get_unmasked_phys_indices(40)
    assert len(keep_40) == 36
    for idx in MASKED_PHYS_INDICES:
        assert idx not in keep_40

    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(90, 40)).astype(np.float32)
    y_tr = np.tile(np.arange(6), 15).astype(np.int64)
    X_va = rng.normal(size=(24, 40)).astype(np.float32)
    X_va_corrupted = X_va.copy()
    X_va_corrupted[:, list(MASKED_PHYS_INDICES)] = 999999.0

    assert np.array_equal(mask_physics_features(X_va), mask_physics_features(X_va_corrupted))

    for clf in (
        MaskedPhysicsFlatClassifier("logreg", seed=42),
        MaskedPhysicsFlatClassifier("hgbdt", seed=42),
        HierarchicalTwoStageClassifier("logreg", seed=42),
        HierarchicalTwoStageClassifier("hgbdt", seed=42),
    ):
        clf.fit(X_tr, y_tr)
        p1, d1, o1, _ = clf.predict_proba_and_ood(X_va)
        p2, d2, o2, _ = clf.predict_proba_and_ood(X_va_corrupted)
        np.testing.assert_allclose(p1, p2, atol=1e-12)
        np.testing.assert_allclose(d1, d2, atol=1e-12)
        assert np.array_equal(o1, o2)


def test_hierarchical_two_stage_probability_normalization():
    rng = np.random.default_rng(123)
    n_per = 15
    X_list, y_list = [], []
    for c in range(6):
        mu = np.zeros((40,), dtype=np.float32)
        mu[c] = 3.0
        mu[10 + (c // 2)] = 2.5
        X_list.append(rng.normal(loc=mu, scale=0.6, size=(n_per, 40)).astype(np.float32))
        y_list.append(np.full((n_per,), c, dtype=np.int64))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    for kind in ("logreg", "hgbdt"):
        clf = HierarchicalTwoStageClassifier(kind, seed=42)
        clf.fit(X, y)
        p_sku, p_fresh_map, p_joint = clf.predict_stage_probs(X)
        assert p_sku.shape == (len(X), 3)
        assert p_joint.shape == (len(X), 6)
        assert np.all(p_joint >= 0.0) and np.all(p_joint <= 1.0)
        np.testing.assert_allclose(p_sku.sum(axis=1), np.ones(len(X)), atol=1e-9)
        np.testing.assert_allclose(p_joint.sum(axis=1), np.ones(len(X)), atol=1e-9)

        # Verify exact factorization P(sku, fresh) == P(sku) * P(fresh | sku)
        for ci, cname in enumerate(CLASSES_6):
            sku, fr = cname.split("|", 1)
            si = SKU_NAMES.index(sku)
            expected = p_sku[:, si] * (
                p_fresh_map[sku] if fr == "verified_fresh" else (1.0 - p_fresh_map[sku])
            )
            np.testing.assert_allclose(p_joint[:, ci], expected, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. Strict By-Name 2F, Unseen Group Marking, Read-Only Telemetry & Scorecard
# ---------------------------------------------------------------------------


def test_strict_by_name_index_middle_never_positional():
    assert resolve_index_middle_strict(
        ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"], 4
    ) == [1, 2]
    assert resolve_index_middle_strict(
        ["Middle-Tip", "Little-Tip", "Ring-Tip", "Index-Tip"], 4
    ) == [3, 0]
    with pytest.raises(ValueError, match="STRICT BY-NAME FAIL"):
        resolve_index_middle_strict(["Ring-Tip", "Little-Tip"], 2)


def test_unseen_group_slices_and_readonly_hard_surface_audit(tmp_path: Path):
    train_rows = [
        {"batch_id": "B_R1", "bakery": "only_bakery", "operator": "only_op"} for _ in range(6)
    ]
    eval_rows = [
        {"batch_id": "B_R2", "bakery": "only_bakery", "operator": "only_op"} for _ in range(6)
    ]
    y_ev = np.arange(6, dtype=np.int64)
    probs = np.eye(6, dtype=np.float64)
    cids = [f"c_{i // 2}" for i in range(6)]
    slices = evaluate_unseen_group_slices(
        train_rows, eval_rows, y_ev, probs, cids, n_resamples=50, seed=42
    )
    assert slices["unseen_batch"]["status"] == "MEASURED"
    assert slices["unseen_batch"]["n_episodes"] == 6
    assert slices["unseen_bakery"]["status"] == "UNMEASURED (single_group)"
    assert slices["unseen_operator"]["status"] == "UNMEASURED (single_group)"

    # Read-only hard-surface JSONL check
    jpath = tmp_path / "hard_surface.jsonl"
    jpath.write_text(
        json.dumps({"is_ood": False, "confidence_pct": 88.0, "gap_pp": 70.0}) + "\n"
        + json.dumps({"is_ood": True, "confidence_pct": 45.0, "gap_pp": 5.0}) + "\n",
        encoding="utf-8",
    )
    audit = read_hard_surface_telemetry_readonly(
        jpath, ["Frozen_Gen5", "B_prime_finetune", "Classical_LogReg_Flat6"]
    )
    assert audit["tuning_policy"] == "READ_ONLY_NEVER_TUNED"
    assert audit["per_model"]["Frozen_Gen5"]["status"] == "READ_ONLY_LOGGED_LIVE_TELEMETRY"
    assert audit["per_model"]["Frozen_Gen5"]["ood_only_rejection_rate"] == 0.5
    assert audit["per_model"]["B_prime_finetune"]["status"] == "BLOCKED_MISSING_RAW_WAVEFORMS"
    assert audit["per_model"]["Classical_LogReg_Flat6"]["status"] == "BLOCKED_MISSING_RAW_WAVEFORMS"


# ---------------------------------------------------------------------------
# 6. Single-Command CLI --synthetic-smoke & --qc-hook End-to-End Tests
# ---------------------------------------------------------------------------


def test_cli_synthetic_smoke_and_qc_hook(tmp_path: Path):
    out_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_specimen_eval.py"),
        "--synthetic-smoke",
        "--skip-tacnet-models",
        "--n-resamples",
        "40",
        "--seed",
        "42",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[SYNTHETIC SMOKE OK]" in res.stdout

    report_json = out_dir / "specimen_eval_report.json"
    report_md = out_dir / "specimen_eval_report.md"
    rule_json = out_dir / "prospective_reservation_rule.json"
    assert report_json.exists()
    assert report_md.exists()
    assert rule_json.exists()

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["protocol"]["holdout_leakage_verified_zero"] is True
    assert rep["protocol"]["bootstrap_unit"] == "cluster"
    assert rep["protocol"]["native_2f_status"] == "UNMEASURED (n=0)"
    assert rep["protocol"]["promote_candidate"] is False

    # All 8 classical/hierarchical (raw + defended) models evaluated
    expected_models = {
        "Classical_LogReg_Flat6",
        "Classical_LogReg_Flat6_raw",
        "Classical_HGBDT_Flat6",
        "Classical_HGBDT_Flat6_raw",
        "Hierarchical_LogReg",
        "Hierarchical_LogReg_raw",
        "Hierarchical_HGBDT",
        "Hierarchical_HGBDT_raw",
    }
    assert expected_models.issubset(set(rep["models"].keys()))

    # Verify required sections & coverage curve thresholds
    m0 = rep["models"]["Hierarchical_LogReg"]
    assert m0["gen5_overlap_flagged"] is False
    assert m0["views"]["native_2F"]["status"] == "UNMEASURED (n=0)"
    curve = m0["views"]["4F"]["coverage_vs_accuracy_curve"]
    assert [c["confidence_threshold"] for c in curve] == list(CONFIDENCE_THRESHOLDS)
    assert set(m0["views"]["4F"]["within_product_freshness"].keys()) == set(SKU_NAMES)
    assert set(m0["views"]["4F"]["per_class_recall"].keys()) == set(CLASSES_6)
    assert m0["unseen_group_slices"]["4F"]["unseen_bakery"]["status"] == "UNMEASURED (single_group)"
    assert m0["unseen_group_slices"]["4F"]["unseen_operator"]["status"] == "UNMEASURED (single_group)"

    # Verify prospective rule emitted
    rule = json.loads(rule_json.read_text(encoding="utf-8"))
    assert rule["train_eligible_prospective_count"] == 0
    assert rule["prospective_eval_jan1_3_count"] == 2

    # Test --qc-hook with --new-data-dir containing a Jan 2, 2027 shift manifest
    new_dir = tmp_path / "new_worker_shift"
    new_dir.mkdir(parents=True, exist_ok=True)
    new_sha = hashlib.sha256(b"jan2_qc_hook_episode").hexdigest()
    (new_dir / "manifest.json").write_text(
        json.dumps({
            "finger_names": ["Index-Tip", "Middle-Tip"],
            "episodes": [
                {
                    "episode_id": "ep_jan2_001",
                    "raw_tactile_sha256": new_sha,
                    "batch_id": "B20270102-BAKERYD-CROIS-FRESH-R1",
                    "bakery": "bakery_d",
                    "operator": "op_qc",
                    "physical_specimen_id": "SPEC-D-01",
                    "recorded_utc": "2027-01-02T14:00:00Z",
                }
            ],
        }),
        encoding="utf-8",
    )
    qc_out = tmp_path / "qc_hook_out"
    qc_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_specimen_eval.py"),
        "--qc-hook",
        "--new-data-dir",
        str(new_dir),
        "--synthetic-smoke",
        "--skip-tacnet-models",
        "--n-resamples",
        "20",
        "--output-dir",
        str(qc_out),
    ]
    qc_res = subprocess.run(qc_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert qc_res.returncode == 0, f"QC hook failed:\n{qc_res.stderr}"
    qc_rule = json.loads((qc_out / "prospective_reservation_rule.json").read_text(encoding="utf-8"))
    assert "B20270102-BAKERYD-CROIS-FRESH-R1|bakery_d|op_qc|native_2F" in qc_rule["prospective_groups"]
    assert qc_rule["train_eligible_prospective_count"] == 0

    # Also verify load_episodes_from_new_data_dir enforces holdout lockout
    with pytest.raises(HoldoutLeakageError):
        load_episodes_from_new_data_dir(new_dir, forbidden_holdout_shas={new_sha})


def test_vectorized_cluster_bootstrap_matches_reference_exactly():
    from sklearn.metrics import f1_score
    from paxini_grip.specimen_eval import (
        _build_cluster_bootstrap_weights,
        _cluster_bootstrap_macro_f1_fast,
        _cluster_bootstrap_ratio_fast,
    )

    rng = np.random.default_rng(99)
    n = 60
    cids = [f"cluster_{i // 5:02d}" for i in range(n)]
    y_true = rng.integers(0, 6, size=n, dtype=np.int64)
    y_pred = rng.integers(0, 6, size=n, dtype=np.int64)
    mask = rng.random(n) > 0.25

    ca, W = _build_cluster_bootstrap_weights(cids, n_resamples=200, seed=42)

    fast_acc = _cluster_bootstrap_ratio_fast(
        ((y_true == y_pred) & mask).astype(np.float64),
        mask.astype(np.float64),
        ca,
        W,
        n_resamples=200,
        seed=42,
    )
    ref_acc = cluster_bootstrap_ci(
        cids,
        lambda idx: (
            float(np.mean(y_true[idx[mask[idx]]] == y_pred[idx[mask[idx]]]))
            if np.any(mask[idx])
            else None
        ),
        n_resamples=200,
        seed=42,
    )
    assert fast_acc == ref_acc

    fast_f1 = _cluster_bootstrap_macro_f1_fast(
        y_true, y_pred, 6, ca, W, mask=mask, n_resamples=200, seed=42
    )

    def _ref_f1_fn(idx: np.ndarray):
        sub = idx[mask[idx]]
        if sub.size == 0:
            return None
        present = sorted(set(y_true[sub].tolist()))
        return float(f1_score(y_true[sub], y_pred[sub], labels=present, average="macro", zero_division=0))

    ref_f1 = cluster_bootstrap_ci(cids, _ref_f1_fn, n_resamples=200, seed=42)
    assert fast_f1 == ref_f1

