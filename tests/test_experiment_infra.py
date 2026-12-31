"""Unit tests for Gen 6 Experiment Infrastructure (`paxini_grip.experiments` + CLI).

Covers:
  1. Experiment Registry validation, append-only JSONL persistence (including failed runs),
     `track_run` failure capture, and query/table formatting.
  2. Deterministic dataset fingerprinting, order independence, tamper detection, and local
     HF cache discovery.
  3. Pluggable split manifests (`PROVISIONAL` specimen/session/device splits + `WS-B FINAL`)
     and fail-closed `final_holdout` lockout guard.
  4. Standardised metric calculations (blind 3-SKU, blind freshness, known-SKU freshness,
     joint 6-class, P/R/F1, confusion matrix, NLL, Brier, ECE, high-confidence error, OOD)
     stratified across `4f`, `sim_2f_strongest`, `sim_2f_index_middle`, and `real_2f`.
  5. Incremental Collection-Wave Tracker deltas against frozen Gen 5 baseline.
  6. Weakness Exporter Markdown generation and CLI argument/guard checks.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from paxini_grip.blind_classifier import BlindPrediction
from paxini_grip.experiments import (
    ALL_FINGER_VIEWS,
    CollectionWaveTracker,
    EpisodePredictionSample,
    EpisodeRecord,
    EpisodeTensorCache,
    ExperimentRegistry,
    ExperimentRunRecord,
    FEATURE_SET_PHYS_40,
    FEATURE_SET_PHYS_40_PLUS_SEQ,
    FINAL_HOLDOUT_SPLIT_NAME,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    HoldoutAccessError,
    MODEL_FAMILY_HGBDT,
    MODEL_FAMILY_LOGREG,
    PHYS_40_FEATURE_NAMES,
    PHYSICAL_FEATURE_FAMILIES,
    REGIME_TRAIN_4F_ONLY,
    REGIME_TRAIN_MULTIVIEW,
    SPLIT_STATUS_PROVISIONAL,
    SPLIT_STATUS_WS_B_FINAL,
    SplitManifest,
    assert_holdout_access_allowed,
    audit_checkpoint_integrity,
    audit_group_metadata,
    build_provisional_group_split,
    build_provisional_specimen_split,
    compute_4f_to_2f_feature_stability,
    compute_classification_metrics,
    compute_cross_device_feature_shift,
    compute_dataset_fingerprint,
    compute_ood_metrics,
    compute_view_metrics,
    evaluate_model_on_episodes,
    export_weaknesses_markdown,
    extract_weaknesses,
    filter_out_final_holdout,
    format_registry_table,
    load_dataset_manifest,
    load_external_split_manifest,
    reference_forward_f64,
    render_weaknesses_markdown,
    resolve_hf_dataset_cache,
    run_leave_one_group_out_study,
    save_dataset_manifest,
    select_split_episodes,
    slice_episode_for_finger_view,
    summarize_dataset_waves,
    train_and_evaluate_classical_model,
    validate_experiment_record,
    verify_bn_folding_math,
)
from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES, TacNetV2

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sha(seed_str: str) -> str:
    return hashlib.sha256(seed_str.encode("utf-8")).hexdigest()


def _make_episode(
    idx: int,
    *,
    sku: str = "croissant",
    freshness: str = "verified_fresh",
    specimen: Optional[str] = None,
    session: str = "20261229_glove_win_02",
    device: str = "glove_win_02",
    collection_date: str = "2026-12-29",
    finger_names: Tuple[str, ...] = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
    is_final_holdout: bool = False,
    wave_id: str = "wave_0",
) -> EpisodeRecord:
    raw_sha = _make_sha(f"raw_{idx}_{sku}_{freshness}")
    act_sha = _make_sha(f"act_{idx}_{sku}_{freshness}")
    spec = specimen or f"SPEC-{idx:04d}"
    return EpisodeRecord(
        episode_id=f"ep_{idx:04d}",
        raw_tactile_sha256=raw_sha,
        active_contact_tactile_sha256=act_sha,
        product_identity=sku,
        freshness=freshness,
        joint_label=f"{sku}|{freshness}",
        physical_specimen_id=spec,
        sample_id=spec,
        session_id=session,
        device_id=device,
        operator_id=device,
        batch_id=f"BATCH-{collection_date}",
        site_id="bakery_line_a",
        collection_date=collection_date,
        timestamp=f"{collection_date}T10:00:{idx % 60:02d}+00:00",
        finger_names=finger_names,
        n_fingers=len(finger_names),
        wave_id=wave_id,
        is_final_holdout=is_final_holdout,
    )


def _synthetic_pinch_arrays(
    n_fingers: int = 4,
    finger_forces: Optional[Tuple[float, ...]] = None,
    n_frames: int = 80,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.0, n_frames / 91.0, n_frames, dtype=np.float64)
    env = np.sin(np.linspace(0.0, np.pi, n_frames)) ** 1.5
    forces = finger_forces if finger_forces is not None else tuple(float(i + 1) for i in range(n_fingers))
    tax = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.float32)
    wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    met = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    for fi in range(n_fingers):
        f_scale = forces[fi]
        tax[:, fi, 10:30, 2] = (env[:, None] * (20.0 * f_scale + rng.uniform(0, 2.0, size=(1, 20)))).astype(np.float32)
        tax[:, fi, 10:30, 0] = (env[:, None] * 2.0 * f_scale).astype(np.float32)
        wr[:, fi, 2] = (env * f_scale).astype(np.float32)
        wr[:, fi, 0] = (env * 0.2 * f_scale).astype(np.float32)
        met[:, fi, 0] = (env * 50.0).astype(np.float32)
        met[:, fi, 1] = (env * 100.0 * f_scale).astype(np.float32)
        met[:, fi, 2] = (env * 0.3).astype(np.float32)
    return ts, tax, wr, met


class _StubModel:
    """Deterministic stub model for fast end-to-end evaluator tests."""

    def __init__(self, probs_by_n_fingers: Optional[Dict[int, Dict[str, float]]] = None):
        self.class_names = list(DEFAULT_BAKERY_JOINT_CLASSES)
        self.probs_by_n_fingers = probs_by_n_fingers or {}

    def predict(self, ep) -> BlindPrediction:
        nf = len(ep.finger_names)
        if nf in self.probs_by_n_fingers:
            probs = dict(self.probs_by_n_fingers[nf])
        else:
            probs = {c: (0.75 if c == "croissant|verified_fresh" else 0.05) for c in self.class_names}
        best = max(probs, key=probs.get)
        ood_d = 5.0 if nf >= 2 else 30.0
        return BlindPrediction(
            predicted_class=best,
            display_name=best,
            confidence=probs[best],
            probabilities=probs,
            is_ood=ood_d > 20.0,
            ood_distance=ood_d,
            ood_threshold=20.0,
            qa_status="PASS",
            spoken_text="",
            embedding=np.zeros((32,), dtype=np.float32),
            summary={},
            source="stub",
        )


# ---------------------------------------------------------------------------
# 1. Experiment Registry Tests (including failed run preservation)
# ---------------------------------------------------------------------------


def test_registry_logs_completed_and_failed_runs_and_queries(tmp_path: Path):
    reg_path = tmp_path / "experiment_registry.jsonl"
    reg = ExperimentRegistry(reg_path)
    ds_sha = _make_sha("dataset_v1")

    # Log a valid completed run
    rec_ok = ExperimentRunRecord(
        run_id="run_ok_001",
        timestamp="2026-12-31T08:00:00+00:00",
        hypothesis="Verify Gen 5 baseline on provisional split",
        reason="WS-D2 initial benchmark",
        model_family="tacnet_v2_spatial",
        dataset_manifest_path="reports/ws_d/dataset_manifest.json",
        dataset_sha256_fingerprint=ds_sha,
        preprocessing_version="tacnet_v2_spatial_91hz_v1",
        split_manifest_id="provisional_specimen_seed42",
        split_status=SPLIT_STATUS_PROVISIONAL,
        seeds=[42],
        hyperparameters={"epochs": 140},
        checkpoint_path="models/bakery_tacnet_v2.npz",
        export_version="paxini_tacnet_v2_gen5",
        cpu_latency_ms={"mean_ms": 0.92, "p50_ms": 0.88, "p95_ms": 1.15},
        status="completed",
        metrics={
            "finger_views": {
                "4f": {"joint_6class": {"accuracy": 0.78, "macro_f1": 0.77}},
                "sim_2f_strongest": {"joint_6class": {"accuracy": 0.72, "macro_f1": 0.70}},
                "sim_2f_index_middle": {"joint_6class": {"accuracy": 0.69, "macro_f1": 0.67}},
            }
        },
        wave_id="wave_0",
    )
    reg.log_run(rec_ok)

    # Failed run via track_run MUST be preserved in JSONL and exception re-raised
    with pytest.raises(RuntimeError, match="CUDA OOM simulated"):
        with reg.track_run(
            run_id="run_fail_002",
            hypothesis="Test higher learning rate with focal loss",
            reason="Ablation attempt",
            model_family="tacnet_v2_spatial",
            dataset_manifest_path="reports/ws_d/dataset_manifest.json",
            dataset_sha256_fingerprint=ds_sha,
            preprocessing_version="tacnet_v2_spatial_91hz_v1",
            split_manifest_id="provisional_specimen_seed42",
            split_status=SPLIT_STATUS_PROVISIONAL,
            seeds=[42, 43],
            hyperparameters={"lr": 0.1},
            checkpoint_path="",
            export_version="paxini_tacnet_v2_gen6_exp",
        ):
            raise RuntimeError("CUDA OOM simulated")

    all_runs = reg.load_all()
    assert len(all_runs) == 2
    assert [r["run_id"] for r in all_runs] == ["run_ok_001", "run_fail_002"]
    assert all_runs[1]["status"] == "failed"
    assert "CUDA OOM simulated" in all_runs[1]["error_message"]

    # Query filtering & sorting
    failed_only = reg.query(status="failed")
    assert len(failed_only) == 1 and failed_only[0]["run_id"] == "run_fail_002"

    completed_only = reg.query(status="completed", split_status=SPLIT_STATUS_PROVISIONAL)
    assert len(completed_only) == 1 and completed_only[0]["run_id"] == "run_ok_001"

    table = format_registry_table(all_runs)
    assert "run_ok_001" in table and "run_fail_002" in table
    assert "PROVISIONAL" in table
    assert "78.0%" in table

    # Duplicate run_id is rejected
    with pytest.raises(ValueError, match="Duplicate run_id"):
        reg.log_run(rec_ok)


def test_registry_schema_validation_rejects_missing_or_invalid_fields():
    bad = {"run_id": "r1", "status": "completed"}
    errs = validate_experiment_record(bad)
    assert len(errs) >= 10
    assert any("dataset_sha256_fingerprint" in e for e in errs)

    # Bad SHA-256 & invalid split_status & missing latency for completed
    almost_ok = {
        "run_id": "r2",
        "timestamp": "2026-12-31T08:00:00+00:00",
        "hypothesis": "h",
        "reason": "r",
        "model_family": "m",
        "dataset_manifest_path": "p",
        "dataset_sha256_fingerprint": "not_a_sha",
        "preprocessing_version": "v1",
        "split_manifest_id": "sp1",
        "split_status": "UNMARKED",
        "seeds": [1],
        "hyperparameters": {},
        "checkpoint_path": "",
        "export_version": "v1",
        "cpu_latency_ms": None,
        "status": "completed",
        "metrics": {},
    }
    errs2 = validate_experiment_record(almost_ok)
    assert any("dataset_sha256_fingerprint" in e for e in errs2)
    assert any("split_status" in e for e in errs2)
    assert any("cpu_latency_ms" in e for e in errs2)


# ---------------------------------------------------------------------------
# 2. Dataset Fingerprinting & Local Cache Tests
# ---------------------------------------------------------------------------


def test_dataset_fingerprint_is_deterministic_order_independent_and_tamper_evident(tmp_path: Path):
    eps = [
        _make_episode(i, sku="croissant" if i % 2 == 0 else "soft_bun", freshness="verified_fresh")
        for i in range(6)
    ]
    fp1 = compute_dataset_fingerprint(eps)
    fp2 = compute_dataset_fingerprint(list(reversed(eps)))
    assert len(fp1.sha256) == 64
    assert fp1.sha256 == fp2.sha256
    assert fp1.episode_count == 6
    assert fp1.unique_specimens == 6

    # Mutating a single label changes the fingerprint
    eps_mut = list(eps)
    eps_mut[0] = _make_episode(0, sku="croissant", freshness="verified_stale")
    fp3 = compute_dataset_fingerprint(eps_mut)
    assert fp3.sha256 != fp1.sha256

    # Save & load manifest round-trip
    man_path = tmp_path / "dataset_manifest.json"
    save_dataset_manifest(eps, fp1, man_path)
    loaded_eps, loaded_fp = load_dataset_manifest(man_path)
    assert len(loaded_eps) == 6
    assert loaded_fp.sha256 == fp1.sha256

    # Tampering with saved manifest raises ValueError on load
    raw = json.loads(man_path.read_text(encoding="utf-8"))
    raw["episodes"][0]["freshness"] = "verified_stale"
    man_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_dataset_manifest(man_path)


def test_resolve_hf_dataset_cache_prefers_local_refs_main(tmp_path: Path):
    repo = "YiChuLau/paxini-paper-bag-tactile-91hz"
    repo_dir = tmp_path / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
    snap_dir = repo_dir / "snapshots" / "abc123deadbeef"
    snap_dir.mkdir(parents=True)
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc123deadbeef\n", encoding="utf-8")

    resolved = resolve_hf_dataset_cache(repo, cache_dir=tmp_path, allow_download=False)
    assert resolved == snap_dir

    with pytest.raises(FileNotFoundError):
        resolve_hf_dataset_cache("NoSuchOrg/no-such-dataset", cache_dir=tmp_path, allow_download=False)


# ---------------------------------------------------------------------------
# 3. Pluggable Split Manifest & Holdout Lockout Guard Tests
# ---------------------------------------------------------------------------


def test_provisional_specimen_and_session_device_splits_zero_leakage():
    eps: List[EpisodeRecord] = []
    idx = 0
    skus = ("croissant", "soft_bun", "white_sandwich_bread")
    fresh_vals = ("verified_fresh", "verified_stale")
    for s_idx, sess in enumerate(("sess_A", "sess_B", "sess_C")):
        dev = "glove_01" if s_idx == 0 else "glove_02"
        for sku in skus:
            for fr in fresh_vals:
                for rep in range(2):
                    # Two pinches per physical specimen to verify specimen grouping
                    spec = f"{sess}_{sku}_{fr}_S{rep}"
                    for _pinch in range(2):
                        eps.append(
                            _make_episode(
                                idx,
                                sku=sku,
                                freshness=fr,
                                specimen=spec,
                                session=sess,
                                device=dev,
                            )
                        )
                        idx += 1

    fp = compute_dataset_fingerprint(eps)
    spec_manifest = build_provisional_specimen_split(eps, dataset_sha256=fp.sha256, seed=42)
    assert spec_manifest.split_status == SPLIT_STATUS_PROVISIONAL
    assert spec_manifest.leakage_audit["leakage_count"] == 0

    train_eps = select_split_episodes(eps, spec_manifest, "train")
    val_eps = select_split_episodes(eps, spec_manifest, "val")
    test_eps = select_split_episodes(eps, spec_manifest, "test")
    assert len(train_eps) + len(val_eps) + len(test_eps) == len(eps)
    assert {e.physical_specimen_id for e in train_eps}.isdisjoint({e.physical_specimen_id for e in test_eps})
    assert {e.physical_specimen_id for e in val_eps}.isdisjoint({e.physical_specimen_id for e in test_eps})

    # Session-grouped split
    sess_manifest, sess_diag = build_provisional_group_split(eps, group_field="session_id", dataset_sha256=fp.sha256)
    assert sess_manifest is not None and sess_diag["feasible"] is True
    assert sess_manifest.split_status == SPLIT_STATUS_PROVISIONAL
    sess_tr = select_split_episodes(eps, sess_manifest, "train")
    sess_te = select_split_episodes(eps, sess_manifest, "test")
    assert {e.session_id for e in sess_tr}.isdisjoint({e.session_id for e in sess_te})

    # Device-grouped split
    dev_manifest, dev_diag = build_provisional_group_split(eps, group_field="device_id", dataset_sha256=fp.sha256)
    assert dev_manifest is not None and dev_diag["feasible"] is True
    dev_tr = select_split_episodes(eps, dev_manifest, "train")
    dev_te = select_split_episodes(eps, dev_manifest, "test")
    assert {e.device_id for e in dev_tr}.isdisjoint({e.device_id for e in dev_te})

    # Single-device dataset gracefully reports infeasible
    single_dev = [_make_episode(i, device="only_glove") for i in range(6)]
    m_none, diag_none = build_provisional_group_split(single_dev, group_field="device_id")
    assert m_none is None and diag_none["feasible"] is False


def test_final_holdout_lockout_guard_blocks_unauthorized_and_tuning_access(tmp_path: Path):
    eps = [
        _make_episode(0, sku="croissant", freshness="verified_fresh"),
        _make_episode(1, sku="croissant", freshness="verified_stale"),
        _make_episode(2, sku="soft_bun", freshness="verified_fresh", is_final_holdout=True),
        _make_episode(3, sku="soft_bun", freshness="verified_stale", is_final_holdout=True),
    ]
    ws_b_path = tmp_path / "ws_b_final_splits.json"
    ws_b_payload = {
        "split_manifest_id": "ws_b_final_v1",
        "split_status": SPLIT_STATUS_WS_B_FINAL,
        "grouping_strategy": "ws_b_corrected_specimen_and_session",
        "grouping_dimensions": ["physical_specimen_id", "session_id"],
        "dataset_sha256": compute_dataset_fingerprint(eps).sha256,
        "episode_assignments": {
            eps[0].canonical_key: "train",
            eps[1].canonical_key: "val",
            eps[2].canonical_key: FINAL_HOLDOUT_SPLIT_NAME,
            eps[3].canonical_key: FINAL_HOLDOUT_SPLIT_NAME,
        },
        "final_holdout_ids": [eps[2].canonical_key, eps[3].canonical_key],
    }
    ws_b_path.write_text(json.dumps(ws_b_payload), encoding="utf-8")
    manifest = load_external_split_manifest(ws_b_path)
    assert manifest.split_status == SPLIT_STATUS_WS_B_FINAL
    assert not manifest.is_provisional

    # Normal train/val access works and excludes final_holdout
    assert len(select_split_episodes(eps, manifest, "train")) == 1
    assert len(select_split_episodes(eps, manifest, "val")) == 1
    assert len(filter_out_final_holdout(eps, manifest)) == 2

    # 1. Default access to final_holdout MUST fail closed
    with pytest.raises(HoldoutAccessError, match="LOCKED FINAL HOLDOUT"):
        select_split_episodes(eps, manifest, FINAL_HOLDOUT_SPLIT_NAME)

    # 2. Tuning / calibration / selection / training MUST fail even with evaluate_frozen_holdout=True!
    for forbidden_purpose in ("tuning", "calibration", "selection", "training"):
        with pytest.raises(HoldoutAccessError, match="strictly forbidden"):
            select_split_episodes(
                eps,
                manifest,
                FINAL_HOLDOUT_SPLIT_NAME,
                purpose=forbidden_purpose,
                evaluate_frozen_holdout=True,
            )

    # 3. purpose='evaluation' even with flag fails (must be explicit final_evaluation)
    with pytest.raises(HoldoutAccessError):
        assert_holdout_access_allowed(
            requested_split=FINAL_HOLDOUT_SPLIT_NAME,
            purpose="evaluation",
            evaluate_frozen_holdout=True,
        )

    # 4. Explicit final_evaluation + evaluate_frozen_holdout=True unlocks final_holdout
    fh_eps = select_split_episodes(
        eps,
        manifest,
        FINAL_HOLDOUT_SPLIT_NAME,
        purpose="final_evaluation",
        evaluate_frozen_holdout=True,
    )
    assert [e.episode_id for e in fh_eps] == ["ep_0002", "ep_0003"]

    # 5. If a manifest corruptly puts a final_holdout episode into 'val', fail closed!
    bad_manifest = SplitManifest(
        split_manifest_id="corrupt",
        split_status=SPLIT_STATUS_PROVISIONAL,
        grouping_strategy="test",
        grouping_dimensions=("physical_specimen_id",),
        dataset_sha256="0" * 64,
        episode_assignments={eps[2].canonical_key: "val"},
        final_holdout_ids=(eps[2].canonical_key,),
    )
    with pytest.raises(HoldoutAccessError, match="tagged `final_holdout`"):
        select_split_episodes(eps, bad_manifest, "val")


# ---------------------------------------------------------------------------
# 4. Standardised Metric Calculations & Finger-View Slicing Tests
# ---------------------------------------------------------------------------


def test_classification_calibration_and_ood_metrics_exact_values():
    classes = list(DEFAULT_BAKERY_JOINT_CLASSES)
    # 4 hand-crafted predictions:
    # 0: croissant|fresh -> pred croissant|fresh (p=0.90) [correct, high-conf]
    # 1: croissant|stale -> pred soft_bun|stale (p=0.85, p_true=0.10, p_crois_fresh=0.05)
    #      -> joint WRONG (high-conf err!), 3-SKU WRONG, blind freshness CORRECT, known-SKU freshness CORRECT (0.10 > 0.05)!
    # 2: soft_bun|fresh -> pred soft_bun|stale (p=0.60, p_true=0.40)
    #      -> joint WRONG (not high-conf), 3-SKU CORRECT, blind freshness WRONG, known-SKU freshness WRONG
    # 3: white_sandwich_bread|stale -> pred white_sandwich_bread|stale (p=0.95) [correct, high-conf]
    samples = [
        EpisodePredictionSample(
            episode_id="e0",
            true_joint="croissant|verified_fresh",
            pred_joint="croissant|verified_fresh",
            probabilities={
                "croissant|verified_fresh": 0.90, "croissant|verified_stale": 0.02,
                "soft_bun|verified_fresh": 0.02, "soft_bun|verified_stale": 0.02,
                "white_sandwich_bread|verified_fresh": 0.02, "white_sandwich_bread|verified_stale": 0.02,
            },
            is_ood=False, ood_distance=4.0, ood_threshold=15.0, latency_ms=1.0, finger_view=FINGER_VIEW_4F,
        ),
        EpisodePredictionSample(
            episode_id="e1",
            true_joint="croissant|verified_stale",
            pred_joint="soft_bun|verified_stale",
            probabilities={
                "croissant|verified_fresh": 0.05, "croissant|verified_stale": 0.10,
                "soft_bun|verified_fresh": 0.00, "soft_bun|verified_stale": 0.85,
                "white_sandwich_bread|verified_fresh": 0.00, "white_sandwich_bread|verified_stale": 0.00,
            },
            is_ood=False, ood_distance=6.0, ood_threshold=15.0, latency_ms=1.2, finger_view=FINGER_VIEW_4F,
        ),
        EpisodePredictionSample(
            episode_id="e2",
            true_joint="soft_bun|verified_fresh",
            pred_joint="soft_bun|verified_stale",
            probabilities={
                "croissant|verified_fresh": 0.00, "croissant|verified_stale": 0.00,
                "soft_bun|verified_fresh": 0.40, "soft_bun|verified_stale": 0.60,
                "white_sandwich_bread|verified_fresh": 0.00, "white_sandwich_bread|verified_stale": 0.00,
            },
            is_ood=True, ood_distance=18.0, ood_threshold=15.0, latency_ms=0.8, finger_view=FINGER_VIEW_4F,
        ),
        EpisodePredictionSample(
            episode_id="e3",
            true_joint="white_sandwich_bread|verified_stale",
            pred_joint="white_sandwich_bread|verified_stale",
            probabilities={
                "croissant|verified_fresh": 0.01, "croissant|verified_stale": 0.01,
                "soft_bun|verified_fresh": 0.01, "soft_bun|verified_stale": 0.01,
                "white_sandwich_bread|verified_fresh": 0.01, "white_sandwich_bread|verified_stale": 0.95,
            },
            is_ood=False, ood_distance=5.0, ood_threshold=15.0, latency_ms=1.0, finger_view=FINGER_VIEW_4F,
        ),
    ]

    ood_probes = [
        EpisodePredictionSample(
            episode_id="u0", true_joint="water_bottle", pred_joint="croissant|verified_stale",
            probabilities={c: 1.0 / 6.0 for c in classes},
            is_ood=True, ood_distance=25.0, ood_threshold=15.0, latency_ms=1.0, finger_view=FINGER_VIEW_4F,
        ),
        EpisodePredictionSample(
            episode_id="u1", true_joint="fake_foam", pred_joint="soft_bun|verified_fresh",
            probabilities={c: 1.0 / 6.0 for c in classes},
            is_ood=True, ood_distance=22.0, ood_threshold=15.0, latency_ms=1.0, finger_view=FINGER_VIEW_4F,
        ),
    ]

    vm = compute_view_metrics(samples, ood_samples=ood_probes)
    assert vm["available"] is True
    assert vm["joint_6class"]["accuracy"] == pytest.approx(0.50, abs=1e-4)
    assert vm["blind_3sku"]["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert vm["blind_freshness"]["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert vm["known_sku_freshness"]["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert vm["known_sku_freshness"]["per_sku"]["croissant"]["accuracy"] == pytest.approx(1.0, abs=1e-4)
    assert vm["known_sku_freshness"]["per_sku"]["soft_bun"]["accuracy"] == pytest.approx(0.0, abs=1e-4)
    assert vm["known_sku_freshness"]["per_sku"]["white_sandwich_bread"]["accuracy"] == pytest.approx(1.0, abs=1e-4)

    # Check exact NLL: mean([-log(0.90), -log(0.10), -log(0.40), -log(0.95)])
    expected_nll = float(np.mean([-math.log(0.90), -math.log(0.10), -math.log(0.40), -math.log(0.95)]))
    assert vm["joint_6class"]["nll"] == pytest.approx(expected_nll, abs=1e-4)

    # High-confidence errors at >= 0.80: 3 predictions have conf >= 0.80 (0.90, 0.85, 0.95), 1 of them is wrong!
    hc80 = vm["joint_6class"]["high_confidence_error"]["conf_ge_80"]
    assert hc80["n_high_conf"] == 3
    assert hc80["n_high_conf_errors"] == 1
    assert hc80["error_rate_given_high_conf"] == pytest.approx(1.0 / 3.0, abs=1e-4)

    # OOD metrics: 1/4 known false alarm, 2/2 unknown detected, AUROC == 1.0 (all unknown > all known)
    assert vm["ood"]["false_ood_alarm_rate"] == pytest.approx(0.25, abs=1e-4)
    assert vm["ood"]["unknown_detection_rate"] == pytest.approx(1.0, abs=1e-4)
    assert vm["ood"]["auroc"] == pytest.approx(1.0, abs=1e-4)
    assert vm["ood"]["fpr_at_95_tpr"] == pytest.approx(0.0, abs=1e-4)


def test_finger_view_slicing_strongest_2f_index_middle_and_real_2f():
    # 4-finger episode where Thumb(0)=5N, Index(1)=1N, Middle(2)=2N, Ring(3)=6N
    # Strongest-2F MUST select (Thumb, Ring) -> indices [0, 3]
    # Fixed Index+Middle MUST select (Index-Tip, Middle-Tip) -> indices [1, 2]
    fnames = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    ts, tax, wr, met = _synthetic_pinch_arrays(n_fingers=4, finger_forces=(5.0, 1.0, 2.0, 6.0), seed=5)

    v4 = slice_episode_for_finger_view(ts, tax, wr, met, fnames, FINGER_VIEW_4F)
    assert v4 is not None and v4[1].shape[1] == 4 and v4[4] == fnames

    v2s = slice_episode_for_finger_view(ts, tax, wr, met, fnames, FINGER_VIEW_SIM_2F_STRONGEST)
    assert v2s is not None and v2s[1].shape[1] == 2 and v2s[4] == ("Thumb-Tip", "Ring-Tip")

    v2im = slice_episode_for_finger_view(ts, tax, wr, met, fnames, FINGER_VIEW_SIM_2F_INDEX_MIDDLE)
    assert v2im is not None and v2im[1].shape[1] == 2 and v2im[4] == ("Index-Tip", "Middle-Tip")

    # Native 4F is NOT real_2f
    assert slice_episode_for_finger_view(ts, tax, wr, met, fnames, FINGER_VIEW_REAL_2F) is None

    # Episode missing Index-Tip MUST be excluded from sim_2f_index_middle
    no_idx_names = ("Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    assert slice_episode_for_finger_view(ts, tax, wr, met, no_idx_names, FINGER_VIEW_SIM_2F_INDEX_MIDDLE) is None

    # Native 2F episode belongs ONLY to real_2f (not 4f or simulated 2f)
    ts2, tax2, wr2, met2 = _synthetic_pinch_arrays(n_fingers=2, finger_forces=(3.0, 2.5), seed=9)
    fnames2 = ("Index-Tip", "Middle-Tip")
    assert slice_episode_for_finger_view(ts2, tax2, wr2, met2, fnames2, FINGER_VIEW_REAL_2F) is not None
    assert slice_episode_for_finger_view(ts2, tax2, wr2, met2, fnames2, FINGER_VIEW_4F) is None
    assert slice_episode_for_finger_view(ts2, tax2, wr2, met2, fnames2, FINGER_VIEW_SIM_2F_STRONGEST) is None


def test_evaluate_model_on_episodes_stratifies_all_four_views():
    ep4_ok = _make_episode(
        0,
        sku="croissant",
        freshness="verified_fresh",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"),
    )
    ep4_no_index = _make_episode(
        1,
        sku="croissant",
        freshness="verified_fresh",
        finger_names=("Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
    )
    ep2_real = _make_episode(
        2,
        sku="croissant",
        freshness="verified_fresh",
        finger_names=("Index-Tip", "Middle-Tip"),
    )

    arrays_map = {
        ep4_ok.episode_id: _synthetic_pinch_arrays(n_fingers=4, seed=1),
        ep4_no_index.episode_id: _synthetic_pinch_arrays(n_fingers=4, seed=2),
        ep2_real.episode_id: _synthetic_pinch_arrays(n_fingers=2, seed=3),
    }

    report = evaluate_model_on_episodes(
        _StubModel(),
        [ep4_ok, ep4_no_index, ep2_real],
        split_manifest_id="provisional_unit",
        split_status=SPLIT_STATUS_PROVISIONAL,
        array_loader=lambda ep: arrays_map[ep.episode_id],
    )
    assert report["metric_label"] == "PROVISIONAL"
    assert report["finger_views"][FINGER_VIEW_4F]["n"] == 2
    assert report["finger_views"][FINGER_VIEW_SIM_2F_STRONGEST]["n"] == 2
    assert report["finger_views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]["n"] == 1
    assert report["finger_views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]["excluded_count"] == 2
    assert report["finger_views"][FINGER_VIEW_REAL_2F]["n"] == 1


# ---------------------------------------------------------------------------
# 5. Collection-Wave Tracker & Weakness Exporter & CLI Tests
# ---------------------------------------------------------------------------


def test_collection_wave_tracker_computes_gen5_and_marginal_deltas_and_blocks_holdout(tmp_path: Path):
    tracker = CollectionWaveTracker(tmp_path / "wave_tracker.json")

    def _mock_eval(acc4: float, f14: float, ece4: float, acc2s: float, acc2im: float) -> dict:
        def _v(a, f, e):
            return {
                "available": True,
                "joint_6class": {"accuracy": a, "macro_f1": f, "ece": e, "nll": 0.6, "brier_score": 0.3},
                "blind_3sku": {"accuracy": min(1.0, a + 0.05)},
                "blind_freshness": {"accuracy": min(1.0, a + 0.08)},
                "known_sku_freshness": {"accuracy": min(1.0, a + 0.12)},
            }

        return {
            "finger_views": {
                FINGER_VIEW_4F: _v(acc4, f14, ece4),
                FINGER_VIEW_SIM_2F_STRONGEST: _v(acc2s, acc2s - 0.01, ece4 + 0.01),
                FINGER_VIEW_SIM_2F_INDEX_MIDDLE: _v(acc2im, acc2im - 0.01, ece4 + 0.02),
                FINGER_VIEW_REAL_2F: {"available": False},
            }
        }

    # Blocks final_holdout as validation set
    with pytest.raises(PermissionError, match="final_holdout"):
        tracker.set_frozen_gen5_baseline(
            eval_report=_mock_eval(0.74, 0.73, 0.08, 0.69, 0.66),
            checkpoint_path="models/bakery_tacnet_v2.npz",
            dataset_sha256=_make_sha("d0"),
            split_manifest_id="sp0",
            validation_split_name=FINAL_HOLDOUT_SPLIT_NAME,
        )

    tracker.set_frozen_gen5_baseline(
        eval_report=_mock_eval(0.74, 0.73, 0.08, 0.69, 0.66),
        checkpoint_path="models/bakery_tacnet_v2.npz",
        dataset_sha256=_make_sha("d0"),
        split_manifest_id="provisional_sp0",
        split_status=SPLIT_STATUS_PROVISIONAL,
        validation_split_name="val",
    )

    w0 = tracker.record_wave(
        wave_id="wave_0",
        wave_index=0,
        cumulative_episodes=1000,
        marginal_episodes_added=1000,
        unique_specimens=950,
        eval_report=_mock_eval(0.74, 0.73, 0.08, 0.69, 0.66),
        run_id="run_w0",
        checkpoint_path="models/bakery_tacnet_v2.npz",
        dataset_sha256=_make_sha("d0"),
        split_manifest_id="provisional_sp0",
    )
    assert w0["delta_vs_gen5_baseline"][FINGER_VIEW_4F]["delta_joint_6class_acc"] == pytest.approx(0.0)
    assert w0["delta_vs_previous_wave"] is None

    w1 = tracker.record_wave(
        wave_id="wave_1",
        wave_index=1,
        cumulative_episodes=1500,
        marginal_episodes_added=500,
        unique_specimens=1400,
        eval_report=_mock_eval(0.79, 0.78, 0.05, 0.74, 0.71),
        run_id="run_w1",
        checkpoint_path="models/gen6_w1.npz",
        dataset_sha256=_make_sha("d1"),
        split_manifest_id="provisional_sp0",
    )
    assert w1["delta_vs_gen5_baseline"][FINGER_VIEW_4F]["delta_joint_6class_acc"] == pytest.approx(0.05)
    assert w1["delta_vs_gen5_baseline"][FINGER_VIEW_4F]["delta_joint_6class_ece"] == pytest.approx(-0.03)
    assert w1["delta_vs_previous_wave"][FINGER_VIEW_4F]["delta_joint_6class_acc_per_100_eps"] == pytest.approx(0.01)

    md = tracker.render_markdown()
    assert "PROVISIONAL" in md
    assert "wave_0" in md and "wave_1" in md
    assert "+5.0 pp" in md

    # Dataset wave summary helper
    wave_eps = [
        _make_episode(0, collection_date="2026-12-28", wave_id="wave_0"),
        _make_episode(1, collection_date="2026-12-29", wave_id="wave_1"),
        _make_episode(2, collection_date="2026-12-29", wave_id="wave_1"),
    ]
    summary_rows = summarize_dataset_waves(wave_eps)
    assert len(summary_rows) == 2
    assert summary_rows[1]["cumulative_episodes"] == 3


def test_weakness_exporter_and_cli_parser_and_holdout_block(tmp_path: Path):
    eval_report = {
        "metric_label": "PROVISIONAL",
        "split_status": SPLIT_STATUS_PROVISIONAL,
        "split_manifest_id": "provisional_spec_42",
        "split_name": "test",
        "finger_views": {
            FINGER_VIEW_4F: {
                "available": True,
                "n": 100,
                "unique_specimens": 90,
                "joint_6class": {
                    "accuracy": 0.72,
                    "macro_f1": 0.70,
                    "ece": 0.065,
                    "nll": 0.78,
                    "brier_score": 0.39,
                    "per_class": {
                        "croissant|verified_fresh": {"precision": 0.85, "recall": 0.90, "f1": 0.87, "support": 20},
                        "soft_bun|verified_stale": {"precision": 0.55, "recall": 0.45, "f1": 0.495, "support": 20},
                    },
                    "confusion_matrix": {
                        "soft_bun|verified_stale": {"soft_bun|verified_stale": 9, "white_sandwich_bread|verified_stale": 8, "soft_bun|verified_fresh": 3},
                        "croissant|verified_fresh": {"croissant|verified_fresh": 18, "croissant|verified_stale": 2},
                    },
                    "high_confidence_error": {
                        "conf_ge_80": {"n_high_conf": 50, "n_high_conf_errors": 6, "error_rate_given_high_conf": 0.12, "fraction_of_all_episodes": 0.06},
                        "conf_ge_90": {"n_high_conf": 25, "n_high_conf_errors": 2, "error_rate_given_high_conf": 0.08, "fraction_of_all_episodes": 0.02},
                    },
                },
                "blind_3sku": {"confusion_matrix": {"soft_bun": {"soft_bun": 12, "white_sandwich_bread": 8}}},
                "known_sku_freshness": {
                    "per_sku": {
                        "croissant": {"n": 40, "accuracy": 0.91, "macro_f1": 0.91, "ece": 0.04},
                        "soft_bun": {"n": 30, "accuracy": 0.78, "macro_f1": 0.77, "ece": 0.09},
                    }
                },
                "ood": {"per_class_false_ood_alarm_rate": {"soft_bun|verified_stale": 0.10}},
                "by_session": {"sess_bad": {"n": 10, "joint_6class_acc": 0.50}},
                "by_device": {"glove_01": {"n": 10, "joint_6class_acc": 0.60}},
            },
            FINGER_VIEW_SIM_2F_STRONGEST: {
                "available": True,
                "n": 100,
                "joint_6class": {
                    "accuracy": 0.67,
                    "macro_f1": 0.64,
                    "per_class": {
                        "soft_bun|verified_stale": {"precision": 0.45, "recall": 0.40, "f1": 0.42, "support": 20},
                    },
                },
            },
            FINGER_VIEW_SIM_2F_INDEX_MIDDLE: {
                "available": True,
                "n": 100,
                "joint_6class": {
                    "accuracy": 0.63,
                    "macro_f1": 0.60,
                    "per_class": {
                        "soft_bun|verified_stale": {"precision": 0.40, "recall": 0.35, "f1": 0.37, "support": 20},
                    },
                },
            },
            FINGER_VIEW_REAL_2F: {"available": False, "n": 0, "note": "No real 2F episodes"},
        },
    }

    w = extract_weaknesses(eval_report)
    assert w["weakest_joint_classes"][0]["class_name"] == "soft_bun|verified_stale"
    assert w["top_joint_confusions"][0]["predicted_class"] == "white_sandwich_bread|verified_stale"
    assert w["finger_degradation_gaps"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]["delta_joint_acc"] == pytest.approx(-0.09)

    md_path = export_weaknesses_markdown(eval_report, tmp_path / "weaknesses_latest.md")
    md = md_path.read_text(encoding="utf-8")
    assert "PROVISIONAL" in md
    assert "soft_bun|verified_stale" in md
    assert "sim_2f_index_middle" in md
    assert "real_2f" in md

    # Verify CLI script loads, --help parses, and holdout guard triggers cleanly
    cli_path = REPO_ROOT / "scripts" / "run_experiment_eval.py"
    spec = importlib.util.spec_from_file_location("run_experiment_eval", cli_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    assert "evaluate" in parser.format_help()
    assert "query" in parser.format_help()
    assert "weaknesses" in parser.format_help()
    assert "waves" in parser.format_help()
    assert "fingerprint" in parser.format_help()

    with pytest.raises(HoldoutAccessError):
        mod.main(["evaluate", "--split-name", FINAL_HOLDOUT_SPLIT_NAME])


# ---------------------------------------------------------------------------
# 6. WS-D1 Parity, WS-D3 Classical Baselines, WS-D4 Feature & LODO Study Tests
# ---------------------------------------------------------------------------


def test_resolve_hf_dataset_cache_supports_revision_prefix(tmp_path: Path):
    repo = "YiChuLau/paxini-paper-bag-tactile-91hz"
    repo_dir = tmp_path / "datasets--YiChuLau--paxini-paper-bag-tactile-91hz"
    snap_old = repo_dir / "snapshots" / "11111111aaaa"
    snap_pin = repo_dir / "snapshots" / "f5e872b406ffda029930e7fd7c828658adadd386"
    snap_old.mkdir(parents=True)
    snap_pin.mkdir(parents=True)

    resolved = resolve_hf_dataset_cache(
        repo, cache_dir=tmp_path, revision="f5e872b4", allow_download=False
    )
    assert resolved == snap_pin

    with pytest.raises(FileNotFoundError):
        resolve_hf_dataset_cache(
            repo, cache_dir=tmp_path, revision="deadbeef", allow_download=False
        )


def test_gen5_parity_float64_reference_and_bn_folding():
    bn_res = verify_bn_folding_math(seed=42)
    assert bn_res["passed"] is True
    assert bn_res["conv1d_bn_max_abs_diff"] < 1e-5
    assert bn_res["linear_bn_max_abs_diff"] < 1e-5

    ckpt = REPO_ROOT / "models" / "bakery_tacnet_v2.npz"
    if not ckpt.exists():
        pytest.skip("models/bakery_tacnet_v2.npz not present")

    integ = audit_checkpoint_integrity(ckpt)
    assert integ["passed"] is True
    assert integ["ood_inv_cov_spd"] is True

    model = TacNetV2.load(ckpt)
    ts, tax, wr, met = _synthetic_pinch_arrays(n_fingers=4, seed=17)
    ep_t = extract_episode_tensors(
        ts, tax, wr, met, finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    )
    np_l, np_p, np_z, np_ood, np_flag = model.forward_episode(ep_t)
    r_l, r_p, r_z, r_ood, r_flag = reference_forward_f64(model, ep_t)

    assert float(np.max(np.abs(np_l.astype(np.float64) - r_l))) < 1e-4
    assert float(np.max(np.abs(np_p.astype(np.float64) - r_p))) < 1e-4
    assert float(np.max(np.abs(np_z.astype(np.float64) - r_z))) < 1e-4
    assert abs(float(np_ood) - float(r_ood)) < 1e-3
    assert int(np.argmax(np_l)) == int(np.argmax(r_l))
    assert bool(np_flag) == bool(r_flag)


def test_classical_mechanical_baselines_and_feature_lodo_study():
    # Verify physical feature taxonomy covers all 40 canonical physics features cleanly
    covered = [fn for cols in PHYSICAL_FEATURE_FAMILIES.values() for fn in cols]
    assert set(covered) == set(PHYS_40_FEATURE_NAMES)
    assert len(covered) == len(PHYS_40_FEATURE_NAMES) == 40

    # Build small deterministic synthetic 2-device dataset spanning all 6 joint classes
    eps: List[EpisodeRecord] = []
    tensors_by_key: Dict[Tuple[str, str], object] = {}
    idx = 0
    for dev_i, dev in enumerate(("glove_win_01", "glove_win_02")):
        for cls_i, joint in enumerate(DEFAULT_BAKERY_JOINT_CLASSES):
            sku, fr = joint.split("|", 1)
            for rep in range(3):
                ep = _make_episode(
                    idx,
                    sku=sku,
                    freshness=fr,
                    specimen=f"{dev}_{sku}_{fr}_S{rep}",
                    session=f"20261228_{dev}",
                    device=dev,
                    finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
                )
                eps.append(ep)
                base_f = 1.5 + 0.6 * cls_i + 0.1 * dev_i
                ts, tax, wr, met = _synthetic_pinch_arrays(
                    n_fingers=4,
                    finger_forces=(base_f, base_f * 1.1, base_f * 0.9, base_f * 0.8),
                    seed=100 + idx,
                )
                for view in (FINGER_VIEW_4F, FINGER_VIEW_SIM_2F_STRONGEST, FINGER_VIEW_SIM_2F_INDEX_MIDDLE):
                    sl = slice_episode_for_finger_view(ts, tax, wr, met, ep.finger_names, view)
                    assert sl is not None
                    tensors_by_key[(ep.episode_id, view)] = extract_episode_tensors(
                        sl[0], sl[1], sl[2], sl[3], finger_names=sl[4]
                    )
                idx += 1

    cache = EpisodeTensorCache(
        tensors_by_key=tensors_by_key,  # type: ignore[arg-type]
        episodes_by_id={e.episode_id: e for e in eps},
    )
    train_eps = [e for i, e in enumerate(eps) if i % 3 != 0]
    test_eps = [e for i, e in enumerate(eps) if i % 3 == 0]

    _, ev_4f = train_and_evaluate_classical_model(
        model_family=MODEL_FAMILY_LOGREG,
        train_episodes=train_eps,
        val_episodes=test_eps,
        test_episodes=test_eps,
        cache=cache,
        training_regime=REGIME_TRAIN_4F_ONLY,
        feature_set=FEATURE_SET_PHYS_40,
        split_manifest_id="provisional_unit_test",
        split_status=SPLIT_STATUS_PROVISIONAL,
        seed=42,
    )
    assert ev_4f["metric_label"] == "PROVISIONAL"
    assert ev_4f["finger_views"][FINGER_VIEW_4F]["available"] is True
    assert ev_4f["finger_views"][FINGER_VIEW_SIM_2F_INDEX_MIDDLE]["available"] is True
    assert ev_4f["finger_views"][FINGER_VIEW_REAL_2F]["available"] is False

    _, ev_mv = train_and_evaluate_classical_model(
        model_family=MODEL_FAMILY_HGBDT,
        train_episodes=train_eps,
        val_episodes=test_eps,
        test_episodes=test_eps,
        cache=cache,
        training_regime=REGIME_TRAIN_MULTIVIEW,
        feature_set=FEATURE_SET_PHYS_40_PLUS_SEQ,
        split_manifest_id="provisional_unit_test",
        split_status=SPLIT_STATUS_PROVISIONAL,
        seed=42,
    )
    assert ev_mv["finger_views"][FINGER_VIEW_SIM_2F_STRONGEST]["available"] is True

    stab = compute_4f_to_2f_feature_stability(eps, cache)
    assert len(stab) == 40
    meta = audit_group_metadata(eps)
    assert set(meta["device_id"].keys()) == {"glove_win_01", "glove_win_02"}
    shift = compute_cross_device_feature_shift(eps, cache, group_field="device_id")
    assert shift["feasible"] is True
    lodo = run_leave_one_group_out_study(
        eps,
        cache,
        group_field="device_id",
        model_families=(MODEL_FAMILY_LOGREG,),
        views=(FINGER_VIEW_4F,),
        seed=42,
    )
    assert lodo["feasible"] is True
    assert lodo["split_status"] == SPLIT_STATUS_PROVISIONAL
    assert lodo["by_view"][FINGER_VIEW_4F][MODEL_FAMILY_LOGREG]["pooled_n"] == len(eps)
