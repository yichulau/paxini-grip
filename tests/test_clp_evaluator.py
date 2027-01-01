"""Comprehensive tests for Workstream B2: CLP Evaluator, Registry, Mechanical Baseline & Active Learning."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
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
    HOLDOUT_PATH_KEYS,
    HoldoutLeakageError,
    IntegrityError,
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
    _episode_mechanical_features,
    _predict_record,
    _sha256_file,
    assert_no_holdout_leakage,
    build_shadow_evaluation_config,
    compare_champion_and_challenger,
    evaluate_clp_promotion_gate,
    evaluate_model_on_dev_val,
    extract_mechanical_features_from_raw,
    extract_mechanical_features_from_tensors,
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


@pytest.fixture
def case_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Neutral temporary directory whose path never contains test-function holdout tokens."""
    return tmp_path_factory.mktemp("case")


@pytest.fixture(scope="module")
def staging_bundle(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("clp_staging_fixture")
    manifest_path = build_staging_prospective_manifest(root, seed=1337)
    loaded = load_prospective_manifest(manifest_path)
    all_eps = loaded["episodes"]
    train_bread, train_neg, train_audit = select_eligible_train_episodes(
        all_eps,
        allow_staging_synthetic_fixture=True,
    )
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


def test_mechanical_baseline_trains_fast_exports_npz_and_evaluates_full_metrics(staging_bundle, case_dir: Path):
    t0 = time.perf_counter()
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"],
        class_names=CANONICAL_6_CLASSES,
        l2_reg=1.0,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0, f"Mechanical baseline took too long: {elapsed_s:.2f}s"

    npz_path = case_dir / "mech_baseline.npz"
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


def test_inferior_candidate_rejected_and_champion_never_overwritten(staging_bundle, case_dir: Path):
    good_model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    good_path = case_dir / "champion_good.npz"
    good_model.save(good_path)

    # Build deliberately inferior shuffled-label candidate
    rng = np.random.default_rng(777)
    shuf_labels = [str(r["label"]) for r in staging_bundle["train_bread"]]
    rng.shuffle(shuf_labels)
    shuf_eps = [{**r, "label": lbl} for r, lbl in zip(staging_bundle["train_bread"], shuf_labels)]
    bad_model = MechanicalFeatureBaseline.fit_from_episodes(
        shuf_eps, class_names=CANONICAL_6_CLASSES, l2_reg=50.0
    )
    bad_path = case_dir / "challenger_shuffled_bad.npz"
    bad_model.save(bad_path)

    # Also build a collapsed single-class candidate (all weights zero, huge bias on class 0)
    collapsed_model = MechanicalFeatureBaseline(
        weights=np.zeros((6, MECHANICAL_FEATURE_DIM), dtype=np.float32),
        bias=np.array([10.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=np.float32),
        feat_mean=good_model.feat_mean,
        feat_std=good_model.feat_std,
        class_names=CANONICAL_6_CLASSES,
    )
    collapsed_path = case_dir / "challenger_collapsed.npz"
    collapsed_model.save(collapsed_path)

    reg = CLPModelRegistry(case_dir / "clp_model_registry.json")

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
    good_chall_path = case_dir / "challenger_good_copy.npz"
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

    # Shadow evaluation config & CLI commands present (mechanical baseline uses scripts/clp_eval.py)
    shadow = comp_ok["shadow_evaluation_config"]
    assert shadow["isolated_shadow_mode"] is True
    assert shadow["mutates_production_champion"] is False
    assert "scripts/clp_eval.py" in shadow["comparison_cli_commands"]["physical_challenger_shadow_run"]
    assert "paxini-grip challenge" not in shadow["comparison_cli_commands"]["physical_challenger_shadow_run"]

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

    # P2-(a): Cannot promote a CHALLENGER_REGISTERED (non-SHADOW_READY) or already-CHAMPION entry
    assert comp_ok["promotion_gate"]["promotion_status"] == STATUS_CHALLENGER_REGISTERED
    with pytest.raises(RegistryImmutabilityError, match="SHADOW_READY"):
        reg.promote_challenger(good_chall_entry_id, yc_approval=True, approver="YC", approval_note="not shadow ready")
    champ_entry_id = reg.current_champion()["entry_id"]
    with pytest.raises(RegistryImmutabilityError, match="SHADOW_READY"):
        reg.promote_challenger(champ_entry_id, yc_approval=True, approver="YC", approval_note="already champion")

    # Register a SHADOW_READY challenger, then promote with explicit YC approval
    shadow_ready_comp = compare_champion_and_challenger(
        champion_model=good_model,
        champion_id="champ_v1",
        champion_family="mechanical_baseline",
        champion_weights_path=good_path,
        challenger_model=good_model,
        challenger_id="chall_shadow_ready_v2",
        challenger_family="b_prime",
        challenger_weights_path=good_chall_path,
        eval_bread_episodes=staging_bundle["dev_bread"],
        negative_episodes=staging_bundle["dev_neg"],
        registry=reg,
        manifest_path=staging_bundle["manifest_path"],
        gate_config=CLPPromotionPolicyConfig(shadow_ready_improvement_pp=0.0),
        n_bootstrap=200,
    )
    assert shadow_ready_comp["promotion_gate"]["promotion_status"] == STATUS_SHADOW_READY
    shadow_ready_entry_id = shadow_ready_comp["registry_entries"]["challenger_entry"]["entry_id"]

    # Explicit YC approval succeeds via append-only audit entry with rollback reference to champ_v1
    promoted = reg.promote_challenger(
        shadow_ready_entry_id,
        yc_approval=True,
        approver="YC",
        approval_note="Verified on physical bread shadow session.",
    )
    assert promoted["promotion_status"] == STATUS_CHAMPION
    assert promoted["rollback_reference"]["model_id"] == "champ_v1"
    assert reg.current_champion()["model_id"] == "chall_shadow_ready_v2"
    assert reg.verify_append_only_chain() is True
    assert len(reg.load()["entries"]) == 6


def test_promotion_gate_rejects_mismatched_eval_sets(staging_bundle):
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES
    )
    rep1 = evaluate_model_on_dev_val(model, staging_bundle["dev_bread"], n_bootstrap=50)
    rep2 = evaluate_model_on_dev_val(model, staging_bundle["dev_bread"][:-1], n_bootstrap=50)
    with pytest.raises(EvalSetMismatchError):
        evaluate_clp_promotion_gate(champion_report=rep1, challenger_report=rep2)


def test_worker_collection_only_stays_intact_without_blocking_offline_eval(
    staging_bundle, case_dir: Path, monkeypatch: pytest.MonkeyPatch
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
    p = case_dir / "offline_candidate.npz"
    m.save(p)
    rep = evaluate_model_on_dev_val(m, staging_bundle["dev_bread"], n_bootstrap=50)
    assert rep["episode_level"]["six_class_accuracy"]["point"] > 0.5


# ---------------------------------------------------------------------------
# 4. Gen 5 Historical Pretraining Overlap Disclosure (358/475)
# ---------------------------------------------------------------------------


def test_gen5_overlap_disclosure_358_of_475_in_report_and_registry(staging_bundle, case_dir: Path):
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

    reg = CLPModelRegistry(case_dir / "gen5_registry.json")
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


def test_clp_eval_cli_help_and_self_test_staging(case_dir: Path):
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

    out_rep = case_dir / "staging_report.json"
    out_tasks = case_dir / "staging_worker_tasks_id.json"
    reg_p = case_dir / "staging_registry.json"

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


def test_clp_eval_cli_manifest_mode_with_gen5_and_mechanical_baseline(staging_bundle, case_dir: Path):
    reg_p = case_dir / "cli_registry.json"
    mech_p = case_dir / "cli_mech.npz"
    out_rep = case_dir / "cli_report.json"
    out_tasks = case_dir / "cli_tasks.json"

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


# ---------------------------------------------------------------------------
# 7. G6 Review Regression Tests (P1-1, P1-2, P1-3, P1-4, and P2 a/b/c/d)
# ---------------------------------------------------------------------------


def test_p1_1_holdout_lockout_all_path_keys_and_post_resolution_hash_guard(
    staging_bundle, case_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-1: Verify ALL path keys + post-resolution fallback search, symlink & SHA-256 hash guards."""
    sample_ep = {
        k: v
        for k, v in staging_bundle["dev_bread"][0].items()
        if k not in HOLDOUT_PATH_KEYS and k != "raw_tactile_measurements"
    }
    sample_ep["split_role"] = SPLIT_ROLE_DEVELOPMENT_VALIDATION

    # A. Every single path key must trigger HoldoutLeakageError
    all_required_keys = (
        "npz_path",
        "path",
        "file",
        "source_path",
        "dataset_dir",
        "manifest_source",
        "data_ref",
        "episode_path",
    )
    for key in all_required_keys:
        bad_ep = {**sample_ep, "episode_id": f"leak_{key}", key: "data/untouched_final_holdout/ep.npz"}
        with pytest.raises(HoldoutLeakageError, match="untouched_final_holdout"):
            assert_no_holdout_leakage([bad_ep], require_dev_val_role=True)

    nested_bad = {
        **sample_ep,
        "episode_id": "leak_raw_meas",
        "raw_tactile_measurements": {"path": "shifts/locked_final_evaluation/ep.npz"},
    }
    with pytest.raises(HoldoutLeakageError, match="locked_final_evaluation"):
        assert_no_holdout_leakage([nested_bad], require_dev_val_role=True)

    # Grab a real episode NPZ file to place inside holdout subfolders for resolution tests
    src_npz = Path(staging_bundle["dev_bread"][0]["resolved_npz_path"])

    # B. Fallback subfolder rglob bypass MUST be blocked BEFORE np.load is ever called
    shifts_dir = case_dir / "shifts"
    locked_dir = shifts_dir / "locked_final_evaluation"
    locked_dir.mkdir(parents=True)
    locked_npz = locked_dir / "secret_ep_001.npz"
    shutil.copy2(src_npz, locked_npz)

    loaded_paths: list[str] = []
    real_np_load = np.load

    def _tracking_np_load(file, *args, **kwargs):
        loaded_paths.append(str(file))
        return real_np_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", _tracking_np_load)

    rglob_manifest = case_dir / "rglob_bypass_manifest.json"
    rglob_manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_id": "secret_ep_001",
                        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                        "label": "croissant|verified_fresh",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutLeakageError, match="locked_final_evaluation"):
        load_prospective_manifest(rglob_manifest, shifts_dirs=[shifts_dir])
    assert loaded_paths == [], f"np.load must NEVER be called on holdout files, got {loaded_paths}"

    # C. Symlink from innocent episodes/ folder into untouched_final_holdout/ MUST be blocked
    untouched_dir = case_dir / "untouched_final_holdout"
    untouched_dir.mkdir(parents=True)
    untouched_npz = untouched_dir / "real_holdout_ep.npz"
    shutil.copy2(src_npz, untouched_npz)
    ep_dir = case_dir / "episodes"
    ep_dir.mkdir(parents=True)
    symlink_npz = ep_dir / "disguised_symlink.npz"
    symlink_npz.symlink_to(untouched_npz)

    symlink_manifest = case_dir / "symlink_bypass_manifest.json"
    symlink_manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_id": "sym_ep_001",
                        "npz_path": "episodes/disguised_symlink.npz",
                        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                        "label": "croissant|verified_fresh",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutLeakageError, match="untouched_final_holdout"):
        load_prospective_manifest(symlink_manifest)
    assert loaded_paths == []

    # D. Copied-and-renamed file matching locked holdout SHA-256 hash MUST be blocked before np.load
    copied_npz = ep_dir / "copied_innocent_name.npz"
    shutil.copy2(locked_npz, copied_npz)
    hash_manifest = case_dir / "hash_bypass_manifest.json"
    hash_manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_id": "legit_locked_entry",
                        "npz_path": str(locked_npz),
                        "split_role": SPLIT_ROLE_LOCKED_FINAL_EVALUATION,
                        "label": "croissant|verified_fresh",
                    },
                    {
                        "episode_id": "sneaky_hash_clone",
                        "npz_path": "episodes/copied_innocent_name.npz",
                        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                        "label": "croissant|verified_fresh",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutLeakageError, match="SHA-256"):
        load_prospective_manifest(hash_manifest)
    assert loaded_paths == []


def test_p1_2_promotion_weights_integrity_and_mechanical_out_protection(
    staging_bundle, case_dir: Path
):
    """P1-2: Verify SHA-256 check on promote_challenger & champion reload + --mechanical-out guard."""
    champ_model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    champ_path = case_dir / "active_champion.npz"
    champ_model.save(champ_path)
    champ_orig_sha = _sha256_file(champ_path)

    chall_model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=0.8
    )
    chall_path = case_dir / "shadow_challenger.npz"
    chall_model.save(chall_path)

    reg_path = case_dir / "p1_2_registry.json"
    reg = CLPModelRegistry(reg_path)
    reg.register_initial_champion(
        model_id="active_champ_v1",
        model_family="mechanical_baseline",
        weights_path=champ_path,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_p1_2",
        preprocessing_metadata={},
        thresholds={},
    )
    chall_entry = reg.register_challenger(
        model_id="shadow_chall_v2",
        model_family="mechanical_baseline",
        weights_path=chall_path,
        promotion_status=STATUS_SHADOW_READY,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_p1_2",
        preprocessing_metadata={},
        thresholds={},
    )

    # A. Tamper challenger weights on disk after evaluation -> promote_challenger MUST raise IntegrityError
    tampered_model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=25.0
    )
    tampered_model.save(chall_path)
    with pytest.raises(IntegrityError, match="SHA-256"):
        reg.promote_challenger(
            chall_entry["entry_id"],
            yc_approval=True,
            approver="YC",
            approval_note="Should fail due to tampered challenger file",
        )
    assert reg.current_champion()["model_id"] == "active_champ_v1"

    # B. --mechanical-out pointing at existing champion's weights path MUST be refused without overwriting
    with pytest.raises(IntegrityError, match="overwrite existing champion"):
        clp_eval_main(
            [
                "--manifest", str(staging_bundle["manifest_path"]),
                "--registry", str(reg_path),
                "--train-mechanical-baseline",
                "--mechanical-out", str(champ_path),
                "--n-bootstrap", "50",
            ]
        )
    assert _sha256_file(champ_path) == champ_orig_sha

    # C. Tamper active champion weights on disk -> clp_eval champion reload MUST raise IntegrityError
    tampered_model.save(champ_path)
    with pytest.raises(IntegrityError, match="SHA-256"):
        clp_eval_main(
            [
                "--manifest", str(staging_bundle["manifest_path"]),
                "--registry", str(reg_path),
                "--candidate", str(chall_path),
                "--n-bootstrap", "50",
            ]
        )


def test_p1_3_compare_gen5_never_overrides_active_non_gen5_champion(
    staging_bundle, case_dir: Path
):
    """P1-3: --compare-gen5 must report Gen 5 as reference only when another champion is active."""
    # Strong trained active champion (NOT Gen 5)
    active_champ = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    champ_path = case_dir / "real_active_champion.npz"
    active_champ.save(champ_path)

    # Inferior shuffled-label candidate
    rng = np.random.default_rng(1234)
    shuf_labels = [str(r["label"]) for r in staging_bundle["train_bread"]]
    rng.shuffle(shuf_labels)
    shuf_eps = [{**r, "label": lbl} for r, lbl in zip(staging_bundle["train_bread"], shuf_labels)]
    inferior_cand = MechanicalFeatureBaseline.fit_from_episodes(
        shuf_eps, class_names=CANONICAL_6_CLASSES, l2_reg=50.0
    )
    cand_path = case_dir / "inferior_cand.npz"
    inferior_cand.save(cand_path)

    reg_path = case_dir / "p1_3_registry.json"
    reg = CLPModelRegistry(reg_path)
    reg.register_initial_champion(
        model_id="active_non_gen5_champ",
        model_family="b_prime",
        weights_path=champ_path,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_p1_3",
        preprocessing_metadata={},
        thresholds={},
    )

    out_rep = case_dir / "p1_3_report.json"
    rc = clp_eval_main(
        [
            "--manifest", str(staging_bundle["manifest_path"]),
            "--registry", str(reg_path),
            "--candidate", str(cand_path),
            "--candidate-name", "inferior_challenger",
            "--compare-gen5",
            "--gen5-path", str(GEN5_ABS_PATH),
            "--n-bootstrap", "50",
            "--out-report", str(out_rep),
        ]
    )
    assert rc == 0
    rep = json.loads(out_rep.read_text(encoding="utf-8"))

    # Active champion MUST remain active_non_gen5_champ, NOT Gen 5
    assert rep["active_champion"]["model_id"] == "active_non_gen5_champ"
    assert len(rep["comparisons"]) == 1
    comp = rep["comparisons"][0]
    assert comp["champion"]["model_id"] == "active_non_gen5_champ"
    assert comp["challenger"]["model_id"] == "inferior_challenger"
    assert comp["promotion_gate"]["promotion_status"] == STATUS_REJECTED_REGRESSION

    # Gen 5 MUST still be reported as an additional reference with 358/475 disclosure
    assert rep["gen5_reference_eval"] is not None
    assert rep["gen5_reference_eval"]["model_id"] == "gen5_frozen_bakery_tacnet_v2"
    assert "358/475" in rep["gen5_pretraining_overlap_disclosure"]["disclosure"]
    assert "gen5_frozen_reference" in rep["evaluations"]
    assert reg.current_champion()["model_id"] == "active_non_gen5_champ"


def test_p1_4_mechanical_baseline_zero_train_serve_skew_and_shadow_cli(
    staging_bundle, case_dir: Path
):
    """P1-4: Zero train/serve skew between fit, eval harness, and predict(); valid shadow commands."""
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    mech_path = case_dir / "mech_parity.npz"
    model.save(mech_path)
    reloaded = load_clp_model(mech_path)
    assert isinstance(reloaded, MechanicalFeatureBaseline)

    # 100% agreement & bit-identical feature parity across ALL training episodes
    for rec in staging_bundle["train_bread"]:
        ep = rec["tensors"]
        with np.load(rec["resolved_npz_path"], allow_pickle=False) as data:
            ts = np.array(data["timestamps_s"])
            tax = np.array(data["tactile_taxels"])
            wr = np.array(data["resultant_wrench"])
            met = np.array(data["contact_metrics"]) if "contact_metrics" in data.files else None
        fnames = rec.get("finger_names")
        x_raw = extract_mechanical_features_from_raw(ts, tax, wr, met, finger_names=fnames)
        x_ten = extract_mechanical_features_from_tensors(ep)
        x_rec = _episode_mechanical_features(rec)

        assert np.array_equal(x_raw, x_ten), "Raw vs EpisodeTensors mechanical features diverged!"
        assert np.array_equal(x_rec, x_ten), "Record vs EpisodeTensors mechanical features diverged!"

        p_serve = reloaded.predict(ep)
        p_raw = reloaded.predict_features(x_raw, summary=ep.summary)
        p_harness, _, _ = _predict_record(reloaded, rec)

        assert p_serve.predicted_class == p_raw.predicted_class == p_harness.predicted_class
        assert pytest.approx(p_serve.confidence, abs=1e-7) == p_raw.confidence
        assert pytest.approx(p_serve.confidence, abs=1e-7) == p_harness.confidence
        for cls_name in CANONICAL_6_CLASSES:
            assert pytest.approx(p_serve.probabilities[cls_name], abs=1e-7) == p_raw.probabilities[cls_name]
            assert pytest.approx(p_serve.probabilities[cls_name], abs=1e-7) == p_harness.probabilities[cls_name]

    # Shadow CLI commands: Mechanical baseline uses scripts/clp_eval.py (never crashes paxini-grip challenge)
    shadow_mech = build_shadow_evaluation_config(
        champion_model_id="gen5_frozen_bakery_tacnet_v2",
        champion_weights_path=GEN5_ABS_PATH,
        challenger_model_id="mechanical_feature_baseline",
        challenger_weights_path=mech_path,
        manifest_path=staging_bundle["manifest_path"],
        registry_path=case_dir / "reg.json",
        champion_family="gen5_frozen",
        challenger_family="mechanical_baseline",
    )
    cmds = shadow_mech["comparison_cli_commands"]
    assert "paxini-grip challenge --model" in cmds["physical_champion_run"]
    assert "scripts/clp_eval.py" in cmds["physical_challenger_shadow_run"]
    assert "paxini-grip challenge" not in cmds["physical_challenger_shadow_run"]


def test_p2_registry_state_hash_concurrency_and_staging_guard(
    staging_bundle, case_dir: Path
):
    """P2 (a)-(d): SHADOW_READY-only promotion, state hash tampering, thread-safe locking & staging guard."""
    m = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    w_path = case_dir / "model_p2.npz"
    m.save(w_path)

    reg_path = case_dir / "p2_registry.json"
    reg = CLPModelRegistry(reg_path)
    c_entry = reg.register_initial_champion(
        model_id="champ_p2",
        model_family="mechanical_baseline",
        weights_path=w_path,
        dataset_manifest="m.json",
        dataset_fingerprint="fp_p2",
        preprocessing_metadata={},
        thresholds={},
    )
    sr_entry = reg.register_challenger(
        model_id="chall_sr_p2",
        model_family="mechanical_baseline",
        weights_path=w_path,
        promotion_status=STATUS_SHADOW_READY,
        dataset_manifest="m.json",
        dataset_fingerprint="fp_p2",
        preprocessing_metadata={},
        thresholds={},
    )
    reg.promote_challenger(
        sr_entry["entry_id"],
        yc_approval=True,
        approver="YC",
        approval_note="Verified SHADOW_READY promotion",
    )
    assert reg.verify_append_only_chain() is True

    # P2-(b): Tampering with current_champion_entry_id invalidates verify_append_only_chain()
    raw_ok = json.loads(reg_path.read_text(encoding="utf-8"))
    tampered_champ = dict(raw_ok, current_champion_entry_id=c_entry["entry_id"])
    reg_path.write_text(json.dumps(tampered_champ, indent=2), encoding="utf-8")
    assert reg.verify_append_only_chain() is False

    # P2-(b): Tampering with promotion_events invalidates verify_append_only_chain()
    tampered_events = dict(raw_ok, promotion_events=[])
    reg_path.write_text(json.dumps(tampered_events, indent=2), encoding="utf-8")
    assert reg.verify_append_only_chain() is False

    # Restore valid registry
    reg_path.write_text(json.dumps(raw_ok, indent=2), encoding="utf-8")
    assert reg.verify_append_only_chain() is True

    # P2-(c): Concurrent multi-threaded challenger registrations preserve all entries & chain integrity
    def _register_worker(idx: int) -> str:
        ent = reg.register_challenger(
            model_id=f"concurrent_chall_{idx}",
            model_family="mechanical_baseline",
            weights_path=w_path,
            promotion_status=STATUS_CHALLENGER_REGISTERED,
            dataset_manifest="m.json",
            dataset_fingerprint="fp_p2",
            preprocessing_metadata={},
            thresholds={},
        )
        return ent["entry_id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        eids = list(pool.map(_register_worker, range(8)))
    assert len(set(eids)) == 8
    assert len(reg.load()["entries"]) == 3 + 8
    assert reg.verify_append_only_chain() is True
    assert list(case_dir.glob("*.tmp.*")) == []

    # P2-(d): --self-test-staging refuses non-staging / real registry paths
    real_reg = case_dir / "clp_model_registry.json"
    with pytest.raises(RegistryImmutabilityError, match="staging"):
        clp_eval_main(["--self-test-staging", "--registry", str(real_reg)])
    assert not real_reg.exists()

    prod_reg = case_dir / "prod_registry.json"
    with pytest.raises(RegistryImmutabilityError, match="staging"):
        run_self_test_staging(registry_path=prod_reg)
    assert not prod_reg.exists()


def test_b1_test_prefixed_holdout_dirs_are_always_blocked(
    staging_bundle, case_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """B1 regression: test_* folder-name exception removed; /data/test_final_holdout/... always blocked."""
    sample_ep = {
        k: v
        for k, v in staging_bundle["dev_bread"][0].items()
        if k not in HOLDOUT_PATH_KEYS and k != "raw_tactile_measurements"
    }
    sample_ep["split_role"] = SPLIT_ROLE_DEVELOPMENT_VALIDATION

    for forbidden_path, expected_tok in (
        ("/data/test_final_holdout/ep.npz", "final_holdout"),
        ("/data/shifts/test_untouched_final_holdout/ep.npz", "untouched_final_holdout"),
    ):
        bad_ep = {**sample_ep, "episode_id": "b1_test_dir_leak", "npz_path": forbidden_path}
        with pytest.raises(HoldoutLeakageError, match=expected_tok):
            assert_no_holdout_leakage([bad_ep], require_dev_val_role=True)

    # Also verify real on-disk test_final_holdout & test_untouched_final_holdout dirs block before np.load
    src_npz = Path(staging_bundle["dev_bread"][0]["resolved_npz_path"])
    loaded_paths: list[str] = []
    real_np_load = np.load

    def _tracking_np_load(file, *args, **kwargs):
        loaded_paths.append(str(file))
        return real_np_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", _tracking_np_load)

    for rel_dir, expected_tok in (
        ("test_final_holdout", "final_holdout"),
        ("shifts/test_untouched_final_holdout", "untouched_final_holdout"),
    ):
        h_dir = case_dir / rel_dir
        h_dir.mkdir(parents=True, exist_ok=True)
        ep_file = h_dir / "ep.npz"
        shutil.copy2(src_npz, ep_file)
        m_path = case_dir / f"manifest_{rel_dir.replace('/', '_')}.json"
        m_path.write_text(
            json.dumps(
                {
                    "episodes": [
                        {
                            "episode_id": "b1_ep",
                            "npz_path": f"{rel_dir}/ep.npz",
                            "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                            "label": "croissant|verified_fresh",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(HoldoutLeakageError, match=expected_tok):
            load_prospective_manifest(m_path)
    assert loaded_paths == [], f"np.load must NEVER be called on test_* holdout files, got {loaded_paths}"


def test_b2_tampered_registry_json_fails_promote_challenger_and_clp_eval(
    staging_bundle, case_dir: Path
):
    """B2 regression: verify_append_only_chain() raises IntegrityError on tampered registry JSON."""
    model = MechanicalFeatureBaseline.fit_from_episodes(
        staging_bundle["train_bread"], class_names=CANONICAL_6_CLASSES, l2_reg=1.0
    )
    champ_path = case_dir / "champ_b2.npz"
    chall_path = case_dir / "chall_b2.npz"
    model.save(champ_path)
    model.save(chall_path)

    reg_path = case_dir / "b2_registry.json"
    reg = CLPModelRegistry(reg_path)
    reg.register_initial_champion(
        model_id="champ_b2_v1",
        model_family="mechanical_baseline",
        weights_path=champ_path,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_b2",
        preprocessing_metadata={},
        thresholds={},
    )
    sr_entry = reg.register_challenger(
        model_id="chall_b2_shadow",
        model_family="mechanical_baseline",
        weights_path=chall_path,
        promotion_status=STATUS_SHADOW_READY,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_b2",
        preprocessing_metadata={},
        thresholds={},
    )
    reg_entry = reg.register_challenger(
        model_id="chall_b2_non_shadow",
        model_family="mechanical_baseline",
        weights_path=chall_path,
        promotion_status=STATUS_CHALLENGER_REGISTERED,
        dataset_manifest=str(staging_bundle["manifest_path"]),
        dataset_fingerprint="fp_b2",
        preprocessing_metadata={},
        thresholds={},
    )

    valid_raw = json.loads(reg_path.read_text(encoding="utf-8"))

    # Case A: Forge a CHALLENGER_REGISTERED entry to SHADOW_READY in registry JSON -> promote_challenger fails
    forged_status = json.loads(json.dumps(valid_raw))
    forged_status["entries"][2]["promotion_status"] = STATUS_SHADOW_READY
    reg_path.write_text(json.dumps(forged_status, indent=2), encoding="utf-8")
    with pytest.raises(IntegrityError, match="append-only chain"):
        reg.promote_challenger(
            reg_entry["entry_id"],
            yc_approval=True,
            approver="YC",
            approval_note="Must fail due to forged promotion_status in JSON",
        )
    assert len(reg.load()["entries"]) == 3

    # Case B: Tamper top-level champion pointer in registry JSON -> promote_challenger AND clp_eval both fail
    tampered_ptr = json.loads(json.dumps(valid_raw))
    tampered_ptr["current_champion_model_id"] = "hijacked_model"
    reg_path.write_text(json.dumps(tampered_ptr, indent=2), encoding="utf-8")
    with pytest.raises(IntegrityError, match="append-only chain"):
        reg.promote_challenger(
            sr_entry["entry_id"],
            yc_approval=True,
            approver="YC",
            approval_note="Must fail due to tampered registry pointer",
        )
    with pytest.raises(IntegrityError, match="append-only chain"):
        clp_eval_main(
            [
                "--manifest", str(staging_bundle["manifest_path"]),
                "--registry", str(reg_path),
                "--candidate", str(chall_path),
                "--n-bootstrap", "50",
            ]
        )
    assert len(reg.load()["entries"]) == 3

    # Control: Restore untampered JSON -> promote_challenger succeeds cleanly
    reg_path.write_text(json.dumps(valid_raw, indent=2), encoding="utf-8")
    promoted = reg.promote_challenger(
        sr_entry["entry_id"],
        yc_approval=True,
        approver="YC",
        approval_note="Untampered registry promotes cleanly",
    )
    assert promoted["promotion_status"] == STATUS_CHAMPION
    assert reg.verify_append_only_chain() is True
