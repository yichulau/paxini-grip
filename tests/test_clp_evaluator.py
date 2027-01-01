"""Comprehensive tests for Workstream B2: CLP Evaluator, Registry, Mechanical Baseline & Active Learning."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

import numpy as np
import pytest

from paxini_grip.active_learning import (
    ActiveLearningConfig,
    ActiveLearningLeakageError,
    format_active_learning_markdown,
    generate_active_learning_plan,
)
from paxini_grip.clp_evaluator import (
    ApprovalRequiredError,
    CANONICAL_6_CLASSES,
    CLPModelRegistry,
    CLPPromotionPolicyConfig,
    EvalSetMismatchError,
    GEN5_DEFAULT_MODEL_PATH,
    GEN5_HISTORICAL_OVERLAP_EPISODES,
    GEN5_HISTORICAL_VALIDATION_TOTAL,
    HoldoutLeakageError,
    MECHANICAL_FEATURE_DIM,
    MECHANICAL_FEATURE_NAMES,
    MechanicalFeatureBaseline,
    RegistryImmutabilityError,
    SPLIT_ROLE_DEVELOPMENT_VALIDATION,
    SPLIT_ROLE_LOCKED_FINAL_EVALUATION,
    SPLIT_ROLE_TRAINING,
    STATUS_CHALLENGER_REGISTERED,
    STATUS_CHAMPION,
    STATUS_REJECTED_REGRESSION,
    STATUS_SHADOW_READY,
    assert_no_holdout_leakage,
    compare_champion_and_challenger,
    evaluate_clp_promotion_gate,
    evaluate_model_on_dev_val,
    extract_mechanical_features_from_raw,
    load_clp_model,
    load_prospective_manifest,
    select_eligible_dev_val_episodes,
    select_eligible_train_episodes,
    verify_collection_only_isolation,
)
from scripts.clp_eval import (
    build_parser as build_clp_eval_parser,
    build_staging_prospective_manifest,
    main as clp_eval_main,
    run_self_test_staging,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GEN5_ABS_PATH = REPO_ROOT / GEN5_DEFAULT_MODEL_PATH

# Subset of repo's Bahasa Malaysia false friends (mirrors tests/test_i18n_indonesian.py)
MALAY_FALSE_FRIENDS = (
    "sila", "sambungkan", "disambungkan", "butang", "ralat", "muat naik", "kemas kini",
    "cuba", "berjaya", "tetapan", "paparan", "peranti", "imbas", "kelompok", "tugasan",
    "seterusnya", "penyelia", "rekod", "direkodkan", "kerosakan", "semula", "sahkan",
    "pentadbir", "sahaja", "boleh", "kerana", "baharu", "percubaan", "picit", "picitan",
    "pejal", "dahulu", "spesimen",
)


@pytest.fixture(scope="module")
def staging_bundle(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("clp_staging_fixture")
    manifest_path = build_staging_prospective_manifest(root, seed=1337)
    loaded = load_prospective_manifest(manifest_path)
    all_eps = loaded["episodes"]
    train_bread, train_neg, train_audit = select_eligible_train_episodes(all_eps)
    dev_bread, dev_neg, dev_audit = select_eligible_dev_val_episodes(all_eps)
    return {
        "root": root,
        "manifest_path": manifest_path,
        "all_eps": all_eps,
        "train_bread": train_bread,
        "train_neg": train_neg,
        "train_audit": train_audit,
        "dev_bread": dev_bread,
        "dev_neg": dev_neg,
        "dev_audit": dev_audit,
        "train_bakeries": {r["bakery_id"] for r in train_bread if r.get("bakery_id")},
        "train_operators": {r["operator_id"] for r in train_bread if r.get("operator_id")},
        "train_batches": {r["production_batch_id"] for r in train_bread if r.get("production_batch_id")},
    }


# ---------------------------------------------------------------------------
# 1. Holdout / LOCKED_FINAL_EVALUATION Hard Rejection Tests
# ---------------------------------------------------------------------------


def test_evaluator_hard_rejects_locked_final_evaluation_and_untouched_holdout(staging_bundle):
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES
    )
    sample_ep = dict(staging_bundle["dev_bread"][0])

    # Case A: LOCKED_FINAL_EVALUATION split role
    locked_ep = {**sample_ep, "episode_id": "locked_001", "split_role": SPLIT_ROLE_LOCKED_FINAL_EVALUATION}
    with pytest.raises(HoldoutLeakageError, match="LOCKED_FINAL_EVALUATION"):
        evaluate_model_on_dev_val(model, [locked_ep], n_bootstrap=50)

    # Case B: historical untouched_final_holdout split role
    untouched_ep = {**sample_ep, "episode_id": "hist_001", "split_role": "untouched_final_holdout"}
    with pytest.raises(HoldoutLeakageError, match="UNTOUCHED_FINAL_HOLDOUT"):
        evaluate_model_on_dev_val(model, [untouched_ep], n_bootstrap=50)

    # Case C: untouched_final_holdout hidden in path only
    path_leak_ep = {
        **sample_ep,
        "episode_id": "path_leak_001",
        "npz_path": "data/untouched_final_holdout/ep_001.npz",
    }
    with pytest.raises(HoldoutLeakageError, match="untouched_final_holdout"):
        evaluate_model_on_dev_val(model, [path_leak_ep], n_bootstrap=50)

    # Case D: boolean lock flag
    flag_leak_ep = {**sample_ep, "episode_id": "flag_001", "is_locked_holdout": True}
    with pytest.raises(HoldoutLeakageError, match="is_locked_holdout"):
        evaluate_model_on_dev_val(model, [flag_leak_ep], n_bootstrap=50)

    # Case E: TRAINING episode passed directly to dev-val evaluator
    train_ep = dict(staging_bundle["train_bread"][0])
    with pytest.raises(HoldoutLeakageError, match="DEVELOPMENT_VALIDATION"):
        evaluate_model_on_dev_val(model, [train_ep], n_bootstrap=50)

    # Case F: Negative list containing a locked holdout episode
    locked_neg = {**dict(staging_bundle["dev_neg"][0]), "split_role": SPLIT_ROLE_LOCKED_FINAL_EVALUATION}
    with pytest.raises(HoldoutLeakageError):
        evaluate_model_on_dev_val(
            model, staging_bundle["dev_bread"], negative_episodes=[locked_neg], n_bootstrap=50
        )


def test_select_eligible_dev_val_excludes_all_locked_and_training(staging_bundle):
    assert staging_bundle["dev_audit"]["excluded_locked_holdout"] == 7
    assert staging_bundle["dev_audit"]["excluded_training"] == len(staging_bundle["train_bread"])
    assert len(staging_bundle["dev_bread"]) == 48
    assert len(staging_bundle["dev_neg"]) == 12
    # Verified zero leakage on selected sets
    audit = assert_no_holdout_leakage(staging_bundle["dev_bread"], require_dev_val_role=True)
    assert audit["holdout_leakage_detected"] is False


# ---------------------------------------------------------------------------
# 2. MechanicalFeatureBaseline Training, Export, Loading & Full Metrics
# ---------------------------------------------------------------------------


def test_mechanical_feature_loading_phase_only_crackle():
    """Verify release-ramp spikes never inflate loading-phase crackle drop counts."""
    t_len = 100
    ts = np.arange(t_len, dtype=np.float64) / 91.0
    env = np.concatenate([np.linspace(0.0, 1.0, 45), np.linspace(1.0, 0.0, 55)])
    # Add large spikes ONLY on the unloading ramp (indices 60..85)
    env_unloading_spikes = env.copy()
    env_unloading_spikes[60:62] -= 0.35
    env_unloading_spikes[72:74] -= 0.35

    wr_clean = np.zeros((t_len, 2, 3), dtype=np.float32)
    wr_clean[:, :, 2] = (3.0 * env)[:, None]
    wr_spikes = np.zeros((t_len, 2, 3), dtype=np.float32)
    wr_spikes[:, :, 2] = (3.0 * np.clip(env_unloading_spikes, 0.0, None))[:, None]
    tax = np.zeros((t_len, 2, 85, 3), dtype=np.int16)
    tax[:, :, :20, 2] = np.rint(20.0 * env)[:, None, None].astype(np.int16)

    f_clean = extract_mechanical_features_from_raw(ts, tax, wr_clean)
    f_spikes = extract_mechanical_features_from_raw(ts, tax, wr_spikes)
    assert f_clean.shape == (MECHANICAL_FEATURE_DIM,)
    crackle_idx = MECHANICAL_FEATURE_NAMES.index("loading_crackle_drop_count")
    assert f_clean[crackle_idx] == 0.0
    assert f_spikes[crackle_idx] == 0.0


def test_mechanical_baseline_trains_fast_exports_npz_and_evaluates_full_metrics(staging_bundle, tmp_path: Path):
    t0 = time.perf_counter()
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"],
        class_names=CANONICAL_6_CLASSES,
        l2_reg=1.0,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0, f"Mechanical baseline took too long: {elapsed_s:.2f}s"

    npz_path = tmp_path / "mech_baseline.npz"
    w_p, m_p = model.save(npz_path)
    assert w_p.exists() and m_p.exists()

    reloaded = load_clp_model(w_p)
    assert isinstance(reloaded, MechanicalFeatureBaseline)
    assert tuple(reloaded.class_names) == CANONICAL_6_CLASSES

    # Bit-identical predictions after save/reload
    ep0 = staging_bundle["dev_bread"][0]["tensors"]
    p1 = model.predict(ep0)
    p2 = reloaded.predict(ep0)
    assert p1.predicted_class == p2.predicted_class
    assert pytest.approx(p1.confidence, abs=1e-6) == p2.confidence

    # Full evaluation on DEVELOPMENT_VALIDATION with all slices + negatives + CIs
    report = evaluate_model_on_dev_val(
        reloaded,
        staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        model_id="mech_baseline_v1",
        model_family="mechanical_baseline",
        weights_path=w_p,
        train_bakeries=staging_bundle["train_bakeries"],
        train_operators=staging_bundle["train_operators"],
        train_batches=staging_bundle["train_batches"],
        n_bootstrap=300,
        seed=42,
    )

    assert report["split_role"] == SPLIT_ROLE_DEVELOPMENT_VALIDATION
    assert report["holdout_leakage_checked"] is True
    assert report["n_bread_episodes"] == 48
    assert report["n_unique_specimens"] == 24
    assert report["n_negative_episodes"] == 12

    # Episode-level & specimen-level metrics with valid 95% CIs
    for level_key in ("episode_level", "specimen_level"):
        lvl = report[level_key]
        for m_key in (
            "six_class_accuracy",
            "six_class_macro_f1",
            "product_3class_accuracy",
            "freshness_2class_accuracy",
            "sku_conditioned_freshness_accuracy",
        ):
            m = lvl[m_key]
            assert 0.0 <= m["ci_low"] <= m["point"] <= m["ci_high"] <= 1.0, (level_key, m_key, m)
        assert lvl["six_class_accuracy"]["point"] >= 0.75
        assert lvl["product_3class_accuracy"]["point"] >= 0.80
        assert lvl["freshness_2class_accuracy"]["point"] >= 0.85
        # Full 6x6 confusion matrix
        cm = lvl["confusion_matrix"]
        assert len(cm["labels"]) == 6
        assert len(cm["matrix"]) == 6 and all(len(row) == 6 for row in cm["matrix"])
        assert set(lvl["per_class"].keys()) == set(CANONICAL_6_CLASSES)

    # All 6 slices present in staging dataset
    for s_key in (
        "native_2f",
        "native_4f",
        "derived_index_middle",
        "unseen_bakery",
        "unseen_operator",
        "unseen_production_batch",
    ):
        assert report["slices"][s_key]["present"] is True, s_key
        assert report["slices"][s_key]["n"] > 0

    # Negative rejection, false rejection, calibration & latency
    na = report["negative_and_abstention"]
    assert na["negative_rejection_rate"]["point"] is not None
    assert na["negative_rejection_rate"]["point"] >= 0.70
    assert 0.0 <= na["genuine_bread_false_rejection_rate"]["point"] <= 0.30
    assert 0.0 <= na["abstention_coverage"] <= 1.0
    assert 0.0 <= report["calibration"]["ece"] <= 1.0
    assert report["inference_latency_ms"]["p50_ms"] >= 0.0
    assert report["inference_latency_ms"]["p95_ms"] >= report["inference_latency_ms"]["p50_ms"]


# ---------------------------------------------------------------------------
# 3. Immutable Registry, Promotion Policy Gate & Inferior Candidate Rejection
# ---------------------------------------------------------------------------


def test_inferior_candidate_rejected_and_champion_never_overwritten(staging_bundle, tmp_path: Path):
    good_model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    good_path = tmp_path / "champion_good.npz"
    good_model.save(good_path)

    # Build deliberately inferior shuffled-label candidate
    rng = np.random.default_rng(777)
    shuf_labels = [str(r["label"]) for r in staging_bundle["train_bread"]]
    rng.shuffle(shuf_labels)
    shuf_eps = [{**r, "label": lbl} for r, lbl in zip(staging_bundle["train_bread"], shuf_labels)]
    bad_model = MechanicalFeatureBaseline.fit_from_episodes(
        shuf_eps, class_names=CANONICAL_6_CLASSES, l2_reg=50.0
    )
    bad_path = tmp_path / "challenger_shuffled_bad.npz"
    bad_model.save(bad_path)

    # Also build a collapsed single-class candidate (all weights zero, huge bias on class 0)
    collapsed_model = MechanicalFeatureBaseline(
        weights=np.zeros((6, MECHANICAL_FEATURE_DIM), dtype=np.float32),
        bias=np.array([10.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=np.float32),
        feat_mean=good_model.feat_mean,
        feat_std=good_model.feat_std,
        class_names=CANONICAL_6_CLASSES,
    )
    collapsed_path = tmp_path / "challenger_collapsed.npz"
    collapsed_model.save(collapsed_path)

    reg = CLPModelRegistry(tmp_path / "clp_model_registry.json")

    comp_bad = compare_champion_and_challenger(
        champion_model=good_model,
        champion_id="champ_v1",
        champion_family="mechanical_baseline",
        champion_weights_path=good_path,
        challenger_model=bad_model,
        challenger_id="bad_shuffled_v1",
        challenger_family="shuffled_candidate",
        challenger_weights_path=bad_path,
        eval_bread_episodes=staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        registry=reg,
        manifest_path=staging_bundle["manifest_path"],
        n_bootstrap=200,
    )
    assert comp_bad["promotion_gate"]["promotion_status"] == STATUS_REJECTED_REGRESSION
    assert comp_bad["promotion_gate"]["rejected"] is True
    assert comp_bad["promotion_gate"]["champion_replaced"] is False
    assert len(comp_bad["promotion_gate"]["reasons"]) >= 1

    # Champion must still be champ_v1
    cur = reg.current_champion()
    assert cur is not None and cur["model_id"] == "champ_v1"

    # Collapsed candidate must ALSO be rejected with class_collapse reason
    comp_col = compare_champion_and_challenger(
        champion_model=good_model,
        champion_id="champ_v1",
        champion_family="mechanical_baseline",
        champion_weights_path=good_path,
        challenger_model=collapsed_model,
        challenger_id="bad_collapsed_v1",
        challenger_family="collapsed_candidate",
        challenger_weights_path=collapsed_path,
        eval_bread_episodes=staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        registry=reg,
        manifest_path=staging_bundle["manifest_path"],
        n_bootstrap=200,
    )
    assert comp_col["promotion_gate"]["promotion_status"] == STATUS_REJECTED_REGRESSION
    assert any("class_collapse" in r for r in comp_col["promotion_gate"]["reasons"])

    # Promising / equal challenger registers WITHOUT replacing champion
    good_chall_path = tmp_path / "challenger_good_copy.npz"
    good_model.save(good_chall_path)
    comp_ok = compare_champion_and_challenger(
        champion_model=good_model,
        champion_id="champ_v1",
        champion_family="mechanical_baseline",
        champion_weights_path=good_path,
        challenger_model=good_model,
        challenger_id="chall_good_v2",
        challenger_family="b_prime",
        challenger_weights_path=good_chall_path,
        eval_bread_episodes=staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        registry=reg,
        manifest_path=staging_bundle["manifest_path"],
        n_bootstrap=200,
    )
    assert comp_ok["promotion_gate"]["promotion_status"] in (STATUS_CHALLENGER_REGISTERED, STATUS_SHADOW_READY)
    assert comp_ok["promotion_gate"]["champion_replaced"] is False
    assert comp_ok["promotion_gate"]["requires_explicit_yc_approval"] is True
    assert reg.current_champion()["model_id"] == "champ_v1"

    # Shadow evaluation config & CLI commands present
    shadow = comp_ok["shadow_evaluation_config"]
    assert shadow["isolated_shadow_mode"] is True
    assert shadow["mutates_production_champion"] is False
    assert "paxini-grip challenge --model" in shadow["comparison_cli_commands"]["physical_challenger_shadow_run"]

    # Registry immutability checks
    assert reg.verify_append_only_chain() is True
    assert len(reg.load()["entries"]) == 4  # initial champ + bad + collapsed + good_chall

    # Cannot silently overwrite champion
    with pytest.raises(RegistryImmutabilityError):
        reg.register_initial_champion(
            model_id="sneaky_override",
            model_family="gen6_candidate",
            weights_path=good_chall_path,
            dataset_manifest="m.json",
            dataset_fingerprint="abc",
            preprocessing_metadata={},
            thresholds={},
        )

    # Cannot promote without explicit YC approval
    good_chall_entry_id = comp_ok["registry_entries"]["challenger_entry"]["entry_id"]
    with pytest.raises(ApprovalRequiredError):
        reg.promote_challenger(good_chall_entry_id, yc_approval=False, approver="YC", approval_note="no")

    # Cannot promote a REJECTED_REGRESSION entry even with approval
    bad_entry_id = comp_bad["registry_entries"]["challenger_entry"]["entry_id"]
    with pytest.raises(RegistryImmutabilityError):
        reg.promote_challenger(bad_entry_id, yc_approval=True, approver="YC", approval_note="test")

    # Explicit YC approval succeeds via append-only audit entry with rollback reference to champ_v1
    promoted = reg.promote_challenger(
        good_chall_entry_id,
        yc_approval=True,
        approver="YC",
        approval_note="Verified on physical bread shadow session.",
    )
    assert promoted["promotion_status"] == STATUS_CHAMPION
    assert promoted["rollback_reference"]["model_id"] == "champ_v1"
    assert reg.current_champion()["model_id"] == "chall_good_v2"
    assert reg.verify_append_only_chain() is True
    assert len(reg.load()["entries"]) == 5


def test_promotion_gate_rejects_mismatched_eval_sets(staging_bundle):
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES
    )
    rep1 = evaluate_model_on_dev_val(model, staging_bundle["dev_bread"], n_bootstrap=50)
    rep2 = evaluate_model_on_dev_val(model, staging_bundle["dev_bread"][:-1], n_bootstrap=50)
    with pytest.raises(EvalSetMismatchError):
        evaluate_clp_promotion_gate(champion_report=rep1, challenger_report=rep2)


def test_worker_collection_only_stays_intact_without_blocking_offline_eval(
    staging_bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PAXINI_PILOT_COLLECTION_ONLY", "1")
    iso = verify_collection_only_isolation()
    assert iso["worker_collection_only_intact"] is True
    assert iso["worker_autonomous_decision_allowed"] is False
    assert iso["offline_candidate_training_allowed"] is True
    assert iso["offline_candidate_evaluation_allowed"] is True
    assert iso["automated_champion_overwrite_blocked"] is True

    # Offline training + evaluation still runs cleanly under PAXINI_PILOT_COLLECTION_ONLY=1
    m = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES
    )
    p = tmp_path / "offline_candidate.npz"
    m.save(p)
    rep = evaluate_model_on_dev_val(m, staging_bundle["dev_bread"], n_bootstrap=50)
    assert rep["episode_level"]["six_class_accuracy"]["point"] > 0.5


# ---------------------------------------------------------------------------
# 4. Gen 5 Historical Pretraining Overlap Disclosure (358/475)
# ---------------------------------------------------------------------------


def test_gen5_overlap_disclosure_358_of_475_in_report_and_registry(staging_bundle, tmp_path: Path):
    assert GEN5_ABS_PATH.exists(), f"Expected frozen Gen 5 checkpoint at {GEN5_ABS_PATH}"
    g5_model = load_clp_model(GEN5_ABS_PATH)

    rep = evaluate_model_on_dev_val(
        g5_model,
        staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        model_id="gen5_frozen_bakery_tacnet_v2",
        model_family="gen5_frozen",
        weights_path=GEN5_ABS_PATH,
        n_bootstrap=100,
    )
    disc = rep["gen5_pretraining_overlap_disclosure"]
    assert disc["applies"] is True
    assert disc["historical_overlap_episodes"] == GEN5_HISTORICAL_OVERLAP_EPISODES == 358
    assert disc["historical_validation_total"] == GEN5_HISTORICAL_VALIDATION_TOTAL == 475
    assert "358/475" in disc["disclosure"]

    reg = CLPModelRegistry(tmp_path / "gen5_registry.json")
    entry = reg.register_initial_champion(
        model_id="gen5_frozen_bakery_tacnet_v2",
        model_family="gen5_frozen",
        weights_path=GEN5_ABS_PATH,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint=rep["eval_set_fingerprint"],
        preprocessing_metadata={},
        thresholds={},
    )
    assert entry["historical_overlap_disclosure"]["applies"] is True
    assert entry["historical_overlap_disclosure"]["historical_overlap_episodes"] == 358
    assert entry["historical_overlap_disclosure"]["historical_validation_total"] == 475
    assert "358/475" in entry["historical_overlap_disclosure"]["disclosure"]


# ---------------------------------------------------------------------------
# 5. Bahasa Indonesia Active Learning & Zero Holdout Leakage
# ---------------------------------------------------------------------------


def test_bahasa_indonesia_active_learning_balanced_and_leak_free(staging_bundle):
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES
    )
    rep = evaluate_model_on_dev_val(
        model,
        staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        model_id="mech_v1",
        model_family="mechanical_baseline",
        train_bakeries=staging_bundle["train_bakeries"],
        train_operators=staging_bundle["train_operators"],
        train_batches=staging_bundle["train_batches"],
        n_bootstrap=100,
    )

    non_holdout_records = [
        *staging_bundle["train_bread"],
        *staging_bundle["train_neg"],
        *staging_bundle["dev_bread"],
        *staging_bundle["dev_neg"],
    ]
    plan = generate_active_learning_plan(
        rep,
        dataset_records=non_holdout_records,
        config=ActiveLearningConfig(
            total_bread_target_samples=90,
            min_per_bread_class=10,
            max_single_class_share=0.30,
        ),
    )

    assert plan["source_split_role"] == SPLIT_ROLE_DEVELOPMENT_VALIDATION
    assert plan["holdout_leakage_checked"] is True
    assert plan["language"] == "id-ID"

    instrs = plan["bahasa_indonesia_instructions"]
    assert len(instrs) >= 7  # 6 bread classes + negative control task
    assert all(isinstance(s, str) and len(s.strip()) > 10 for s in instrs)
    # Check concrete Indonesian action verbs & bread vocabulary
    joined_lower = " ".join(instrs).lower()
    assert "tambahkan" in joined_lower
    assert "roti bun" in joined_lower
    assert "roti tawar" in joined_lower
    assert "croissant" in joined_lower
    assert "bukan roti" in joined_lower

    # Zero Malay false friends in Bahasa Indonesia worker instructions
    for line in instrs:
        tokens = set(re.findall(r"[a-z]+", line.lower()))
        leaked = tokens & set(MALAY_FALSE_FRIENDS)
        assert not leaked, f"Malay false friend(s) {leaked} found in Indonesian instruction: {line!r}"

    # Balanced minimum collection programme verified
    ba = plan["balance_audit"]
    assert ba["balanced_programme_satisfied"] is True
    assert ba["min_class_target"] >= 10
    assert ba["max_class_share"] <= 0.32
    assert set(ba["per_class_targets"].keys()) == set(CANONICAL_6_CLASSES)

    # English executive summary for YC present
    assert "DEVELOPMENT_VALIDATION" in plan["english_summary_for_yc"]
    assert "Balanced collection programme" in plan["english_summary_for_yc"]

    # Markdown renders cleanly
    md = format_active_learning_markdown(plan)
    assert "# Rencana Pengumpulan Data Berikutnya (Bahasa Indonesia)" in md
    assert "## Executive Summary for YC (English)" in md

    # Active learning MUST hard-reject locked/blind holdout reports or records
    bad_rep = dict(rep, split_role=SPLIT_ROLE_LOCKED_FINAL_EVALUATION)
    with pytest.raises(ActiveLearningLeakageError):
        generate_active_learning_plan(bad_rep, dataset_records=non_holdout_records)

    untouched_rep = dict(rep, split_role="untouched_final_holdout")
    with pytest.raises(ActiveLearningLeakageError):
        generate_active_learning_plan(untouched_rep, dataset_records=non_holdout_records)

    with pytest.raises(ActiveLearningLeakageError):
        generate_active_learning_plan(rep, dataset_records=staging_bundle["all_eps"])  # contains locked episodes!

    # Single-bakery distribution triggers explicit "dari dua toko berbeda" Indonesian instruction
    single_bakery_dist = {
        "class_counts": {c: 12 for c in CANONICAL_6_CLASSES},
        "specimens_per_class": {c: 6 for c in CANONICAL_6_CLASSES},
        "bakeries_per_class": {
            "soft_bun|verified_fresh": ["toko_solo"],
            "soft_bun|verified_stale": ["toko_a", "toko_b"],
            "croissant|verified_fresh": ["toko_a", "toko_b"],
            "croissant|verified_stale": ["toko_a", "toko_b"],
            "white_sandwich_bread|verified_fresh": ["toko_a", "toko_b"],
            "white_sandwich_bread|verified_stale": ["toko_a", "toko_b"],
        },
        "bakery_counts": {"toko_solo": 12, "toko_a": 30, "toko_b": 30},
        "negative_counts": {"negative|table": 10},
        "operator_counts": {"op_1": 72},
        "device_counts": {"glove_01": 72},
    }
    plan_b = generate_active_learning_plan(rep, dataset_distribution=single_bakery_dist)
    assert any(
        "roti bun segar" in s and "dua toko berbeda" in s
        for s in plan_b["bahasa_indonesia_instructions"]
    )
    assert len(plan_b["diagnostics"]["missing_bakery_diversity"]) == 1
    assert plan_b["diagnostics"]["missing_bakery_diversity"][0]["class_name"] == "soft_bun|verified_fresh"


# ---------------------------------------------------------------------------
# 6. CLI scripts/clp_eval.py End-to-End Tests
# ---------------------------------------------------------------------------


def test_clp_eval_cli_help_and_self_test_staging(tmp_path: Path):
    help_text = build_clp_eval_parser().format_help()
    for flag in (
        "--manifest",
        "--shifts-dir",
        "--registry",
        "--candidate",
        "--train-mechanical-baseline",
        "--compare-gen5",
        "--out-report",
        "--out-worker-tasks",
        "--self-test-staging",
    ):
        assert flag in help_text

    out_rep = tmp_path / "staging_report.json"
    out_tasks = tmp_path / "staging_worker_tasks_id.json"
    reg_p = tmp_path / "staging_registry.json"

    rc = clp_eval_main(
        [
            "--self-test-staging",
            "--registry", str(reg_p),
            "--out-report", str(out_rep),
            "--out-worker-tasks", str(out_tasks),
        ]
    )
    assert rc == 0
    assert out_rep.exists()
    assert out_tasks.exists()
    assert out_tasks.with_suffix(".md").exists()
    assert reg_p.exists()

    rep_data = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep_data["self_test_passed"] is True
    assert rep_data["champion_vs_inferior_comparison"]["promotion_gate"]["promotion_status"] == STATUS_REJECTED_REGRESSION
    assert rep_data["gen5_pretraining_overlap_disclosure"]["historical_overlap_episodes"] == 358
    assert rep_data["gen5_pretraining_overlap_disclosure"]["historical_validation_total"] == 475

    tasks_data = json.loads(out_tasks.read_text(encoding="utf-8"))
    assert len(tasks_data["bahasa_indonesia_instructions"]) >= 7


def test_clp_eval_cli_manifest_mode_with_gen5_and_mechanical_baseline(staging_bundle, tmp_path: Path):
    reg_p = tmp_path / "cli_registry.json"
    mech_p = tmp_path / "cli_mech.npz"
    out_rep = tmp_path / "cli_report.json"
    out_tasks = tmp_path / "cli_tasks.json"

    rc = clp_eval_main(
        [
            "--manifest", str(staging_bundle["manifest_path"]),
            "--registry", str(reg_p),
            "--train-mechanical-baseline",
            "--mechanical-out", str(mech_p),
            "--compare-gen5",
            "--gen5-path", str(GEN5_ABS_PATH),
            "--n-bootstrap", "100",
            "--out-report", str(out_rep),
            "--out-worker-tasks", str(out_tasks),
        ]
    )
    assert rc == 0
    assert mech_p.exists() and out_rep.exists() and out_tasks.exists()
    rep = json.loads(out_rep.read_text(encoding="utf-8"))
    assert "gen5_frozen" in rep["evaluations"]
    assert "mechanical_baseline" in rep["evaluations"]
    assert "358/475" in rep["gen5_pretraining_overlap_disclosure"]["disclosure"]
    assert len(rep["comparisons"]) == 1
    assert rep["comparisons"][0]["promotion_gate"]["champion_replaced"] is False
