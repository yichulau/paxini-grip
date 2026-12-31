"""Comprehensive P1-1, P1-2, P1-3, and P1-4 regression tests for WS-D specimen evaluation & training guards.

All non-bread and holdout episodes created in this test file are CLEARLY MARKED SYNTHETIC TEST FIXTURES
generated in temporary directories; this test suite NEVER reads, decodes, trains on, or scores any of the
440 frozen WS-B ``untouched_final_holdout`` raw `.npz` files or YC's hard-surface session ``b82b8bfc``.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from paxini_grip.batch_collection import VerifiedCondition
from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
from paxini_grip.episode_qc import (
    SourceProvenance,
    compute_active_contact_tactile_sha256,
    compute_raw_tactile_sha256,
)
from paxini_grip.hf_sync import pack_shift_archive
from paxini_grip.specimen_eval import (
    DEFAULT_P4_SPLIT_PATH,
    DEFAULT_P6_SPLIT_PATH,
    EXPECTED_P6_SHA256,
    PROSPECTIVE_RULE_SCHEMA,
    PROSPECTIVE_SPLIT_NAME,
    HoldoutLeakageError,
    analyze_cluster_structure,
    assign_cluster_keys,
    build_synthetic_smoke_dataset,
    discover_real_non_bread_recordings,
    evaluate_section11_scorecard,
    load_ws_b_splits,
    parse_utc_timestamp,
    render_markdown_report,
    reserve_prospective_batches,
    run_evaluation_suite,
    save_persisted_non_bread_registry,
    write_prospective_reservation_rule,
)
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from paxini_grip.training_protection import (
    HoldoutLockoutViolationError,
    ProtectedBucketViolationError,
    ProtectionConfigError,
    ProspectiveReservationViolationError,
    TrainingProtectionPolicy,
)
from scripts.continuous_train import (
    build_parser as build_continuous_train_parser,
    run_continuous_training,
)
from scripts.train_tacnet_v2 import (
    build_parser as build_tacnet_v2_parser,
    load_protected_tacnet_v2_dataset,
    run_train_tacnet_v2,
)
from tests._training_protection_helpers import build_test_protection_kwargs

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERS_4 = ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
FINGERS_2 = ("Index-Tip", "Middle-Tip")


def _make_synth_arrays(n_fingers: int = 4, stiff: bool = False, seed: int = 0):
    """Clearly marked synthetic tactile arrays for unit tests ONLY."""
    rng = np.random.default_rng(seed)
    t_len = 64
    ts = np.linspace(0.0, t_len / 91.0, t_len, dtype=np.float64)
    env = np.sin(np.linspace(0.0, np.pi, t_len))
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    peak_fz = 4.2 if stiff else 2.0
    for fi in range(n_fingers):
        f_scale = 1.0 + 0.05 * rng.standard_normal()
        fz = np.clip(peak_fz * f_scale * env, 0.0, None)
        wr[:, fi, 2] = fz
        wr[:, fi, 0] = (0.35 if stiff else 0.70) * fz
        met[:, fi, 0] = (30.0 if stiff else 80.0) * env
        met[:, fi, 1] = (280.0 if stiff else 110.0) * env
        met[:, fi, 2] = np.abs(wr[:, fi, 0])
        n_act = 12 if stiff else 32
        tax[:, fi, :n_act, 2] = np.rint(np.clip((9.0 if stiff else 4.0) * env, 0, 120))[:, None].astype(np.int16)
    return ts, tax, wr, met


def _write_schema_v2_bakery_shift(
    root: Path,
    entries: list[tuple[str, str, str, str, int]],
    *,
    recorded_utc: str = "2026-12-29T08:00:00Z",
    extra_meta: dict | None = None,
) -> Path:
    """Write synthetic schema-v2 bakery episodes (product_identity + freshness) for trainer tests.

    Each tuple in ``entries`` is ``(product_identity, freshness, specimen_id, batch_id, seed)``.
    """
    rec = VisuoTactileDatasetRecorder(
        root,
        task="worker_batch_ground_truth",
        finger_names=FINGERS_4,
        source_provenance=SourceProvenance.ORIGINAL_PHYSICAL,
    )
    for prod, fresh, sid, bid, seed in entries:
        stiff = fresh == "verified_stale"
        ts, tax, wr, met = _make_synth_arrays(n_fingers=4, stiff=stiff, seed=seed)
        md = {
            "object_label": fresh,
            "ground_truth_label": fresh,
            "ground_truth_source": "independent_batch_verification",
            "product_identity": prod,
            "freshness": fresh,
            "sample_id": sid,
            "physical_specimen_id": sid,
            "batch_id": bid,
            "trust_tier": "GOLD",
            "operator_id": "op_test",
            "device_id": "dev_test",
            "site_id": "site_test",
            "recorded_utc": recorded_utc,
            "recorded_at_utc": recorded_utc,
            "timestamp": recorded_utc,
        }
        if extra_meta:
            md.update(extra_meta)
        rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            metadata=md,
        )
    return root


# ---------------------------------------------------------------------------
# P1-1: Prospective Reservation Fail-Closed Regression Tests
# ---------------------------------------------------------------------------


def test_p1_1_unknown_sha_missing_sha_invalid_timestamps_epochs_and_derivatives(tmp_path: Path):
    hist_sha = hashlib.sha256(b"hist_locked_ep").hexdigest()
    hist_parent_sha = hashlib.sha256(b"hist_locked_parent_ep").hexdigest()
    hist_batch = "B20261229-LAPTOPV2-CROIS-FRESH-R1"
    # 2027-01-01T00:00:00Z == 1798761600
    pre_epoch_s = 1798761599       # 2026-12-31T23:59:59Z
    at_epoch_s = 1798761600        # 2027-01-01T00:00:00Z
    pre_epoch_ms = 1798761599000   # 2026-12-31T23:59:59.000Z
    at_epoch_ms = 1798761600000    # 2027-01-01T00:00:00.000Z

    assert parse_utc_timestamp(pre_epoch_s).isoformat() == "2026-12-31T23:59:59+00:00"
    assert parse_utc_timestamp(at_epoch_s).isoformat() == "2027-01-01T00:00:00+00:00"
    assert parse_utc_timestamp(pre_epoch_ms).isoformat() == "2026-12-31T23:59:59+00:00"
    assert parse_utc_timestamp(at_epoch_ms).isoformat() == "2027-01-01T00:00:00+00:00"
    assert parse_utc_timestamp(float(at_epoch_s) + 0.5) is not None
    assert parse_utc_timestamp(float("nan")) is None
    assert parse_utc_timestamp(float("inf")) is None
    assert parse_utc_timestamp("NaN") is None
    assert parse_utc_timestamp("not-a-timestamp") is None
    assert parse_utc_timestamp(True) is None
    assert parse_utc_timestamp(0) is None
    assert parse_utc_timestamp("") is None

    reserved_parent_sha = hashlib.sha256(b"reserved_parent_ep").hexdigest()
    deriv_of_hist_sha = hashlib.sha256(b"deriv_of_hist").hexdigest()
    deriv_of_reserved_sha = hashlib.sha256(b"deriv_of_reserved").hexdigest()
    grandchild_of_reserved_sha = hashlib.sha256(b"grandchild_of_reserved").hexdigest()

    episodes = [
        # 1. Legitimate historical locked (ISO pre-cutoff, known SHA, known batch)
        {
            "episode_id": "ok_hist_iso",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-29T06:00:00Z",
            "n_fingers": 4,
        },
        # 2. Legitimate historical locked with integer epoch seconds < cutoff
        {
            "episode_id": "ok_hist_epoch_s",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": pre_epoch_s,
            "n_fingers": 4,
        },
        # 3. Legitimate historical locked with integer epoch milliseconds < cutoff
        {
            "episode_id": "ok_hist_epoch_ms",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": pre_epoch_ms,
            "n_fingers": 4,
        },
        # 4. New recording claiming a historical parent (parent SHA in manifest, pre-cutoff, known batch)
        #    MUST STILL BE PROSPECTIVE! Parent claims may only ADD restrictions, never grant eligibility.
        {
            "episode_id": "forged_parent_hist",
            "raw_tactile_sha256": deriv_of_hist_sha,
            "parent_raw_tactile_sha256": hist_parent_sha,
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-29T06:00:00Z",
            "n_fingers": 2,
        },
        # 5. NEW episode reusing historical batch_id + clock-skewed pre-cutoff timestamp, UNKNOWN SHA -> PROSPECTIVE!
        {
            "episode_id": "new_unknown_sha_skew",
            "raw_tactile_sha256": reserved_parent_sha,
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-28T01:00:00Z",
            "n_fingers": 4,
        },
        # 6. Missing SHA -> PROSPECTIVE!
        {
            "episode_id": "missing_sha",
            "raw_tactile_sha256": "",
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-29T06:00:00Z",
            "n_fingers": 4,
        },
        # 7. Missing timestamp even with historical SHA + batch -> PROSPECTIVE (fail closed)!
        {
            "episode_id": "missing_ts",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "n_fingers": 4,
        },
        # 8. Empty timestamp -> PROSPECTIVE!
        {
            "episode_id": "empty_ts",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": "   ",
            "n_fingers": 4,
        },
        # 9. Unparseable timestamp -> PROSPECTIVE!
        {
            "episode_id": "bad_ts",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": "not-a-real-date",
            "n_fingers": 4,
        },
        # 10. NaN float timestamp -> PROSPECTIVE!
        {
            "episode_id": "nan_ts",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": math.nan,
            "n_fingers": 4,
        },
        # 11. Epoch seconds >= cutoff -> PROSPECTIVE!
        {
            "episode_id": "post_epoch_s",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": at_epoch_s,
            "n_fingers": 4,
        },
        # 12. Epoch milliseconds >= cutoff -> PROSPECTIVE!
        {
            "episode_id": "post_epoch_ms",
            "raw_tactile_sha256": hist_sha,
            "batch_id": hist_batch,
            "recorded_utc": at_epoch_ms,
            "n_fingers": 4,
        },
        # 13. Derivative of reserved parent -> PROSPECTIVE (propagated)!
        {
            "episode_id": "deriv_of_reserved",
            "raw_tactile_sha256": deriv_of_reserved_sha,
            "parent_raw_tactile_sha256": reserved_parent_sha,
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-29T06:00:00Z",
            "n_fingers": 2,
        },
        # 14. 2-hop grandchild derivative of reserved parent -> PROSPECTIVE (fixed-point propagation)!
        {
            "episode_id": "grandchild_of_reserved",
            "raw_tactile_sha256": grandchild_of_reserved_sha,
            "parent_raw_tactile_sha256": deriv_of_reserved_sha,
            "batch_id": hist_batch,
            "recorded_utc": "2026-12-29T06:00:00Z",
            "n_fingers": 2,
        },
    ]

    rule = reserve_prospective_batches(
        episodes,
        historical_manifest_shas={hist_sha, hist_parent_sha},
        historical_batch_ids={hist_batch},
        cutoff_utc="2027-01-01T00:00:00Z",
    )
    by_id = {a["episode_id"]: a for a in rule["assignments"]}

    for ok_id in ("ok_hist_iso", "ok_hist_epoch_s", "ok_hist_epoch_ms"):
        assert by_id[ok_id]["assigned_split"] == "historical_locked", f"{ok_id} should be historical_locked"

    for bad_id in (
        "forged_parent_hist",
        "new_unknown_sha_skew",
        "missing_sha",
        "missing_ts",
        "empty_ts",
        "bad_ts",
        "nan_ts",
        "post_epoch_s",
        "post_epoch_ms",
        "deriv_of_reserved",
        "grandchild_of_reserved",
    ):
        assert by_id[bad_id]["assigned_split"] == PROSPECTIVE_SPLIT_NAME, f"{bad_id} must be reserved"

    assert "sha_absent_from_historical_manifest" in by_id["forged_parent_hist"]["reasons"]

    assert "sha_absent_from_historical_manifest" in by_id["new_unknown_sha_skew"]["reasons"]
    assert "missing_raw_tactile_sha256" in by_id["missing_sha"]["reasons"]
    assert "missing_or_empty_recorded_utc" in by_id["missing_ts"]["reasons"]
    assert "missing_or_empty_recorded_utc" in by_id["empty_ts"]["reasons"]
    assert "unparseable_or_invalid_recorded_utc" in by_id["bad_ts"]["reasons"]
    assert "unparseable_or_invalid_recorded_utc" in by_id["nan_ts"]["reasons"]
    assert "recorded_utc_gte_cutoff" in by_id["post_epoch_s"]["reasons"]
    assert "recorded_utc_gte_cutoff" in by_id["post_epoch_ms"]["reasons"]
    assert "derivative_of_reserved_parent" in by_id["deriv_of_reserved"]["reasons"]
    assert "derivative_of_reserved_parent" in by_id["grandchild_of_reserved"]["reasons"]

    # Sticky reservations across reruns into the same output path
    rule_path = tmp_path / "prospective_reservation_rule.json"
    write_prospective_reservation_rule(rule, rule_path)

    # Later rerun passing ONLY the 1 historical episode MUST NOT drop previously reserved episodes!
    rule_rerun = reserve_prospective_batches(
        [episodes[0]],
        historical_manifest_shas={hist_sha},
        historical_batch_ids={hist_batch},
        cutoff_utc="2027-01-01T00:00:00Z",
        existing_rule_path=rule_path,
    )
    write_prospective_reservation_rule(rule_rerun, rule_path)
    reloaded = json.loads(rule_path.read_text(encoding="utf-8"))
    assert reloaded["sticky_retained_count"] >= 1
    assert reserved_parent_sha in reloaded["reserved_raw_tactile_shas"]
    assert deriv_of_reserved_sha in reloaded["reserved_raw_tactile_shas"]
    assert grandchild_of_reserved_sha in reloaded["reserved_raw_tactile_shas"]

    # Even a direct write_prospective_reservation_rule with only historical data preserves sticky entries on disk
    rule_fresh_hist_only = reserve_prospective_batches(
        [episodes[0]],
        historical_manifest_shas={hist_sha},
        historical_batch_ids={hist_batch},
        cutoff_utc="2027-01-01T00:00:00Z",
    )
    write_prospective_reservation_rule(rule_fresh_hist_only, rule_path)
    reloaded2 = json.loads(rule_path.read_text(encoding="utf-8"))
    assert reserved_parent_sha in reloaded2["reserved_raw_tactile_shas"]


def test_p1_1_historical_890_train_and_475_val_unchanged():
    bundle = load_ws_b_splits(
        REPO_ROOT / DEFAULT_P6_SPLIT_PATH,
        REPO_ROOT / DEFAULT_P4_SPLIT_PATH,
        expected_p6_sha256=EXPECTED_P6_SHA256,
    )
    rule = reserve_prospective_batches(
        list(bundle.p6_train) + list(bundle.p6_val),
        historical_manifest_shas=bundle.historical_manifest_shas,
        historical_batch_ids=bundle.historical_batch_ids,
        forbidden_holdout_shas=bundle.forbidden_holdout_shas,
    )
    assert len(bundle.p6_train) == 890
    assert len(bundle.p6_val) == 475
    assert rule["historical_locked_count"] == 1365
    assert rule["prospective_eval_jan1_3_count"] == 0
    assert rule["train_eligible_prospective_count"] == 0


# ---------------------------------------------------------------------------
# P1-4: Cluster Structure Dynamic Documentation Tests
# ---------------------------------------------------------------------------


def test_p1_4_dynamic_cluster_structure_14_of_23_and_3_of_6_in_json_and_md():
    bundle = load_ws_b_splits(
        REPO_ROOT / DEFAULT_P6_SPLIT_PATH,
        REPO_ROOT / DEFAULT_P4_SPLIT_PATH,
        expected_p6_sha256=EXPECTED_P6_SHA256,
    )
    va_info = assign_cluster_keys(bundle.p6_val)
    cs = analyze_cluster_structure(bundle.p6_val, va_info)

    assert cs["n_episodes"] == 475
    assert cs["n_clusters"] == 23
    assert cs["n_batches"] == 6
    assert cs["dominant_batch"]["n_clusters"] == 14
    assert cs["dominant_batch"]["fraction_str"] == "14/23"
    assert "SOFT-FRESH-R2" in cs["dominant_batch"]["batch_id"]
    assert cs["single_cluster_class_count"] == 3
    assert cs["total_classes"] == 6
    assert cs["single_cluster_class_fraction_str"] == "3/6"
    assert set(cs["single_cluster_classes"]) == {
        "croissant|verified_fresh",
        "soft_bun|verified_stale",
        "white_sandwich_bread|verified_fresh",
    }
    assert cs["cis_reflect_within_session_not_cross_batch_variation"] is True
    assert cs["historical_clusters_are_batch_calibration_groups_not_verified_specimens"] is True

    summary_l = cs["summary"].lower()
    assert "475" in summary_l
    assert "23" in summary_l
    assert "14/23" in summary_l
    assert "soft-fresh-r2" in summary_l
    assert "3/6" in summary_l
    assert "within sessions" in summary_l
    assert "not across" in summary_l
    assert "not verified physical specimens" in summary_l

    # Verify rendered Markdown on synthetic smoke also contains the P1-4 section & caveats
    synth = build_synthetic_smoke_dataset(seed=42, n_train_per_class=4, n_val_per_class=4)
    rep = run_evaluation_suite(
        train_rows=synth["train_rows"],
        val_rows=synth["val_rows"],
        p4_val_shas=synth["p4_val_shas"],
        tensors_train=synth["tensors_train"],
        tensors_val=synth["tensors_val"],
        forbidden_holdout_shas=synth["forbidden_holdout_shas"],
        historical_manifest_shas=synth["historical_manifest_shas"],
        historical_batch_ids=synth["historical_batch_ids"],
        n_resamples=20,
        seed=42,
        p6_sha256="SYNTHETIC_SMOKE",
    )
    md = render_markdown_report(rep)
    assert "Cluster Structure & CI Validity Caveats (P1-4)" in md
    assert "NOT across independent batches" in md
    assert "NOT verified physical specimens" in md
    assert "batch_level_bootstrap" in rep["models"]["Classical_LogReg_Flat6"]["views"]["4F"]


# ---------------------------------------------------------------------------
# P1-3: Non-Bread Discovery, Rejection, Persistence & Non-Qualifying Synthetic Tests
# ---------------------------------------------------------------------------


def test_p1_3_synthetic_probes_never_count_toward_section11_or_unlock_demo():
    synth = build_synthetic_smoke_dataset(seed=42, n_train_per_class=4, n_val_per_class=4)
    rep = run_evaluation_suite(
        train_rows=synth["train_rows"],
        val_rows=synth["val_rows"],
        p4_val_shas=synth["p4_val_shas"],
        tensors_train=synth["tensors_train"],
        tensors_val=synth["tensors_val"],
        forbidden_holdout_shas=synth["forbidden_holdout_shas"],
        historical_manifest_shas=synth["historical_manifest_shas"],
        historical_batch_ids=synth["historical_batch_ids"],
        n_resamples=20,
        seed=42,
        p6_sha256="SYNTHETIC_SMOKE",
    )
    assert rep["p1_3_non_bread_real"]["status"] == "BLOCKED"
    assert rep["protocol"]["p1_3_non_bread_status"] == "BLOCKED"
    for mres in rep["models"].values():
        assert mres["non_bread_synthetic"]["is_synthetic"] is True
        assert mres["non_bread_synthetic"]["counts_toward_section11_target"] is False
        assert mres["non_bread_real"]["status"] == "BLOCKED"

    # Even a hypothetically perfect bread model with 100% synthetic probe rejection MUST FAIL non_bread_rejection
    # and MUST NOT unlock FULL_6CLASS_LIVE_DEMO or ABSTENTION_GATED_6CLASS_DEMO when real non-bread is BLOCKED!
    perfect_ci = {"point": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    fake_models = {
        "Perfect_Bread_No_Real_NB": {
            "gen5_overlap_flagged": False,
            "preprocessing": "defended",
            "views": {
                "4F": {
                    "episode_level": {
                        "product_acc": perfect_ci,
                        "blind_freshness_acc": perfect_ci,
                        "known_sku_freshness_acc": perfect_ci,
                        "six_class_acc": perfect_ci,
                        "ood_only_bread_retention": perfect_ci,
                    },
                    "coverage_vs_accuracy_curve": [
                        {
                            "confidence_threshold": 0.80,
                            "coverage": perfect_ci,
                            "accepted_product_acc": perfect_ci,
                            "accepted_blind_freshness_acc": perfect_ci,
                            "accepted_six_class_acc": perfect_ci,
                            "synthetic_non_bread_rejection_rate": 1.0,
                        }
                    ],
                    "within_product_freshness": {},
                }
            },
            "unseen_group_slices": {"4F": {}},
            "non_bread_synthetic": {"ood_only_rejection_rate": 1.0, "counts_toward_section11_target": False},
            "non_bread_real": {"status": "BLOCKED", "by_device_mode": {"4F": {"status": "BLOCKED"}}},
        }
    }
    sc = evaluate_section11_scorecard(fake_models, primary_view="4F", native_2f_n=10)
    entry = sc["per_model"]["Perfect_Bread_No_Real_NB"]
    assert entry["unconditional"]["checks"]["non_bread_rejection"] is False
    assert entry["unconditional"]["metrics"]["non_bread_rejection"] is None
    assert entry["unconditional"]["verdict"] == "FAIL"
    assert entry["accepted_only_best"]["checks"]["non_bread_rejection"] is False
    assert entry["accepted_only_best"]["all_targets_passed"] is False
    assert entry["certification_eligible"] is False
    assert any("P1-3 BLOCKED" in b for b in entry["certification_blockers"])
    assert sc["recommendation"]["recommended_demo_scope"] not in (
        "FULL_6CLASS_LIVE_DEMO",
        "ABSTENTION_GATED_6CLASS_DEMO",
    )


def test_p1_3_qc_hook_discovers_formats_rejects_non_evidence_separates_modes_and_persists(tmp_path: Path):
    """Test P1-3 discovery across WS-C negative_manifest, loose files, zip archives, rejection & persistence.
    Uses clearly marked synthetic test fixtures ONLY.
    """
    incoming = tmp_path / "incoming_shift_1"
    wsc_dir = incoming / "wsc_negatives" / "gold"
    wsc_dir.mkdir(parents=True, exist_ok=True)

    # 1. WS-C format: 3 repeated pinches of negative|table (4F) -> MUST be 1 cluster, NOT 3 specimens!
    wsc_entries = []
    for k in range(3):
        ts, tax, wr, met = _make_synth_arrays(n_fingers=4, stiff=True, seed=100 + k)
        neg_id = f"NEG-TABLE-SESS01-{k+1:04d}"
        npz_p = wsc_dir / f"{neg_id}.npz"
        np.savez_compressed(npz_p, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
        raw_sha = compute_raw_tactile_sha256(tax, wr)
        meta = {
            "episode_id": neg_id,
            "negative_recording_id": neg_id,
            "negative_label": "negative|table",
            "is_bread": False,
            "is_negative_control": True,
            "physical_specimen_id": None,
            "session_id": "SESS01",
            "calibration_id": "cal_neg_1",
            "finger_names": list(FINGERS_4),
            "source_provenance": "original_physical",
            "captured_at": f"2027-01-02T10:0{k}:00Z",
            "npz_file": f"gold/{neg_id}.npz",
            "meta_file": f"gold/{neg_id}_meta.json",
            "raw_tactile_sha256": raw_sha,
        }
        (wsc_dir / f"{neg_id}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        wsc_entries.append(meta)
    (incoming / "wsc_negatives" / "negative_manifest.json").write_text(
        json.dumps({"schema": "paxini_negative_manifest_v1", "episodes": wsc_entries}, indent=2),
        encoding="utf-8",
    )

    # 2. Loose nested native_2F non-bread .npz + _meta.json (kitchen_sponge)
    loose_dir = incoming / "nested" / "loose_2f"
    loose_dir.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        ts, tax, wr, met = _make_synth_arrays(n_fingers=2, stiff=False, seed=200 + k)
        npz_p = loose_dir / f"sponge_2f_{k}.npz"
        np.savez_compressed(npz_p, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
        meta = {
            "episode_id": f"loose_sponge_{k}",
            "object_label": "kitchen_sponge",
            "batch_id": "B20270102-NEG-SPONGE-2F",
            "negative_specimen_id": f"SPONGE-OBJ-{k}",
            "finger_names": list(FINGERS_2),
            "source_provenance": "original_physical",
            "recorded_utc": f"2027-01-02T11:0{k}:00Z",
            "raw_tactile_sha256": compute_raw_tactile_sha256(tax, wr),
        }
        (loose_dir / f"sponge_2f_{k}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 3. Shift .zip archive containing a 4F negative|foam recording (QC monitor format)
    zip_stage = tmp_path / "zip_stage"
    zip_stage.mkdir(parents=True, exist_ok=True)
    ts, tax, wr, met = _make_synth_arrays(n_fingers=4, stiff=False, seed=300)
    np.savez_compressed(
        zip_stage / "ep_foam_01.npz", timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met
    )
    (zip_stage / "manifest.json").write_text(
        json.dumps({
            "finger_names": list(FINGERS_4),
            "episodes": [
                {
                    "episode_id": "ep_foam_01",
                    "object_label": "foam",
                    "batch_id": "B20270102-NEG-FOAM-4F",
                    "calibration_id": "cal_foam",
                    "source_provenance": "original_physical",
                    "recorded_utc": "2027-01-02T12:00:00Z",
                    "npz_file": "ep_foam_01.npz",
                    "raw_tactile_sha256": compute_raw_tactile_sha256(tax, wr),
                }
            ],
        }),
        encoding="utf-8",
    )
    zp = incoming / "shift_neg_foam.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.write(zip_stage / "manifest.json", "manifest.json")
        zf.write(zip_stage / "ep_foam_01.npz", "ep_foam_01.npz")

    # 4. Non-evidence files that MUST be rejected:
    # (a) Synthetic provenance .npz
    ts_s, tax_s, wr_s, met_s = _make_synth_arrays(n_fingers=4, stiff=True, seed=401)
    np.savez_compressed(
        incoming / "fake_synth_neg.npz", timestamps_s=ts_s, tactile_taxels=tax_s, resultant_wrench=wr_s
    )
    (incoming / "fake_synth_neg_meta.json").write_text(
        json.dumps({
            "episode_id": "fake_synth_neg",
            "negative_label": "negative|table",
            "source_provenance": "synthetic_fixture",
            "finger_names": list(FINGERS_4),
        }),
        encoding="utf-8",
    )
    # (b) Summary-only JSONL telemetry
    (incoming / "summary_telemetry.jsonl").write_text(
        json.dumps({"is_ood": True, "confidence_pct": 40.0}) + "\n", encoding="utf-8"
    )
    # (c) Corrupt .npz
    (incoming / "corrupt_neg.npz").write_bytes(b"not-a-valid-npz-zip")
    (incoming / "corrupt_neg_meta.json").write_text(
        json.dumps({
            "episode_id": "corrupt_neg",
            "negative_label": "negative|laptop",
            "source_provenance": "original_physical",
            "finger_names": list(FINGERS_4),
        }),
        encoding="utf-8",
    )
    # (d) Unlabelled .npz
    np.savez_compressed(incoming / "unlabelled.npz", timestamps_s=ts_s, tactile_taxels=tax_s, resultant_wrench=wr_s)
    # (e) Protected hard-surface filename (must NEVER be read as evidence)
    (incoming / "yc_hard_surface_b82b8bfc.jsonl").write_text("{}\n", encoding="utf-8")

    # Run --qc-hook #1 via actual CLI into out_dir
    out_dir = tmp_path / "eval_out"
    cmd1 = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_specimen_eval.py"),
        "--qc-hook",
        "--new-data-dir",
        str(incoming),
        "--synthetic-smoke",
        "--skip-tacnet-models",
        "--n-resamples",
        "30",
        "--output-dir",
        str(out_dir),
    ]
    r1 = subprocess.run(cmd1, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert r1.returncode == 0, f"QC hook #1 failed:\n{r1.stdout}\n{r1.stderr}"

    rep1 = json.loads((out_dir / "specimen_eval_report.json").read_text(encoding="utf-8"))
    p13 = rep1["p1_3_non_bread_real"]
    assert p13["status"] == "MEASURED"
    # 3 table (4F, 1 cluster) + 1 foam (4F, 1 cluster) + 2 sponge (native_2F, 2 clusters) = 6 eps, 4 clusters!
    assert p13["n_valid_episodes"] == 6
    assert p13["n_clusters"] == 4
    assert p13["by_device_mode"]["4F"]["n_episodes"] == 4
    assert p13["by_device_mode"]["4F"]["n_clusters"] == 2  # repeated table pinches collapsed to 1 cluster!
    assert p13["by_device_mode"]["simulated_2F_index_middle"]["n_episodes"] == 4
    assert p13["by_device_mode"]["native_2F"]["n_episodes"] == 2
    assert p13["by_device_mode"]["native_2F"]["n_clusters"] == 2

    rej_reasons = [rf["reason"] for rf in p13["rejected_files"]]
    assert any("synthetic_or_non_physical" in r for r in rej_reasons)
    assert any("summary_only_telemetry_no_raw_npz" in r for r in rej_reasons)
    assert any("corrupt_or_invalid_npz" in r for r in rej_reasons)
    assert any("unlabelled_file" in r for r in rej_reasons)
    assert any("protected_hard_surface_session_excluded" in r for r in rej_reasons)

    # Every model has separate 4F, simulated_2F_index_middle, native_2F real non-bread metrics with cluster CIs
    m_nb = rep1["models"]["Classical_LogReg_Flat6"]["non_bread_real"]["by_device_mode"]
    for vn in ("4F", "simulated_2F_index_middle", "native_2F"):
        assert m_nb[vn]["status"] == "MEASURED"
        assert m_nb[vn]["ood_only_rejection_rate"]["bootstrap_unit"] == "cluster"
        assert m_nb[vn]["ood_only_false_acceptance_rate"]["bootstrap_unit"] == "cluster"
        assert abs(
            m_nb[vn]["ood_only_rejection_rate"]["point"]
            + m_nb[vn]["ood_only_false_acceptance_rate"]["point"]
            - 1.0
        ) < 1e-3

    # Verify prospective non-bread recordings were ALSO reserved in prospective_reservation_rule.json!
    rule1 = json.loads((out_dir / "prospective_reservation_rule.json").read_text(encoding="utf-8"))
    for ent in wsc_entries:
        assert ent["raw_tactile_sha256"] in rule1["reserved_raw_tactile_shas"]

    # Run --qc-hook #2 with a NEW shift containing NO negatives (and delete incoming_shift_1!) ->
    # Persisted non_bread_registry.json + cache MUST retain all 6 negatives (no silent revert to BLOCKED!)
    import shutil
    shutil.rmtree(incoming)
    incoming_2 = tmp_path / "incoming_shift_2_bread_only"
    incoming_2.mkdir(parents=True, exist_ok=True)
    (incoming_2 / "manifest.json").write_text(
        json.dumps({
            "finger_names": list(FINGERS_4),
            "episodes": [
                {
                    "episode_id": "bread_jan3_001",
                    "raw_tactile_sha256": hashlib.sha256(b"jan3_bread_ep").hexdigest(),
                    "batch_id": "B20270103-BAKERYE-CROIS-FRESH-R1",
                    "recorded_utc": "2027-01-03T09:00:00Z",
                }
            ],
        }),
        encoding="utf-8",
    )
    cmd2 = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_specimen_eval.py"),
        "--qc-hook",
        "--new-data-dir",
        str(incoming_2),
        "--synthetic-smoke",
        "--skip-tacnet-models",
        "--n-resamples",
        "30",
        "--output-dir",
        str(out_dir),
    ]
    r2 = subprocess.run(cmd2, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert r2.returncode == 0, f"QC hook #2 failed:\n{r2.stderr}"
    rep2 = json.loads((out_dir / "specimen_eval_report.json").read_text(encoding="utf-8"))
    assert rep2["p1_3_non_bread_real"]["status"] == "MEASURED"
    assert rep2["p1_3_non_bread_real"]["n_valid_episodes"] == 6
    assert rep2["p1_3_non_bread_real"]["persisted_prior_count"] == 6


# ---------------------------------------------------------------------------
# P1-2: Training Protection Enforcement in continuous_train.py & train_tacnet_v2.py
# ---------------------------------------------------------------------------


def test_p1_2_no_disable_flag_or_env_bypass_and_real_sha256_verified():
    # Ensure neither CLI parser exposes any disable/bypass switch
    for parser in (build_continuous_train_parser(), build_tacnet_v2_parser()):
        opts = {opt for act in parser._actions for opt in act.option_strings}
        for forbidden in ("--disable-protection", "--skip-protection", "--no-guard", "--allow-holdout", "--allow-prospective"):
            assert forbidden not in opts

    # Real repo files load cleanly with exact EXPECTED_P6_SHA256
    policy = TrainingProtectionPolicy.load()
    assert policy.ws_b_split_sha256 == EXPECTED_P6_SHA256
    assert len(policy.allowed_train_raw_shas) == 890
    assert len(policy.independent_val_raw_shas) == 475
    assert len(policy.holdout_raw_shas) == 440
    assert len(policy.embargo_raw_shas) == 70
    assert len(policy.quarantined_raw_shas) == 364


def test_p1_2_missing_corrupt_wrong_schema_and_hash_mismatch_abort_both_scripts_zero_writes(tmp_path: Path):
    # Create a valid small shift so any failure is strictly due to protection config
    shift = _write_schema_v2_bakery_shift(
        tmp_path / "shift_cfg",
        [
            ("croissant", "verified_fresh", "s1", "B_CFG", 1),
            ("croissant", "verified_stale", "s2", "B_CFG", 2),
        ],
    )
    prot_ok = build_test_protection_kwargs(tmp_path / "prot_ok", [shift], name_prefix="cfg")

    # Tampered split file whose SHA-256 will not match pinned CANONICAL_EXPECTED_WS_B_SHA256
    tampered_split = tmp_path / "tampered_ws_b_split.json"
    tampered_split.write_text(
        prot_ok["ws_b_split_path"].read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )

    bad_cases = []
    # 1. Missing split manifest
    bad_cases.append(("missing_split", tmp_path / "does_not_exist.json", prot_ok["prospective_rule_path"]))
    # 2. Missing prospective rule
    bad_cases.append(("missing_rule", prot_ok["ws_b_split_path"], tmp_path / "missing_rule.json"))
    # 3. SHA-256 mismatch (tampered split bytes)
    bad_cases.append(("sha_mismatch", tampered_split, prot_ok["prospective_rule_path"]))
    # 4. Corrupt JSON rule
    corrupt_rule = tmp_path / "corrupt_rule.json"
    corrupt_rule.write_text("{not valid json", encoding="utf-8")
    bad_cases.append(("corrupt_rule", prot_ok["ws_b_split_path"], corrupt_rule))
    # 5. Wrong-schema rule
    wrong_schema_rule = tmp_path / "wrong_schema_rule.json"
    wrong_schema_rule.write_text(json.dumps({"schema": "wrong_v99"}), encoding="utf-8")
    bad_cases.append(("wrong_schema_rule", prot_ok["ws_b_split_path"], wrong_schema_rule))

    for label, sp_p, rl_p in bad_cases:
        ct_state = tmp_path / f"ct_state_{label}"
        ct_out = tmp_path / f"ct_out_{label}" / "model.npz"
        with pytest.raises(ProtectionConfigError):
            run_continuous_training(
                prod_model_path=ct_out,
                state_dir=ct_state,
                inbox_dir=tmp_path / f"ct_in_{label}",
                extra_datasets=[shift],
                archive_dir=tmp_path / f"ct_out_{label}" / "archive",
                evolution_log_path=tmp_path / f"ct_out_{label}" / "evo.json",
                report_md_path=tmp_path / f"ct_out_{label}" / "REPORT.md",
                prefer_torch=False,
                ws_b_split_path=sp_p,
                prospective_rule_path=rl_p,
            )
        # Nothing written on failure!
        assert not ct_state.exists(), f"{label}: continuous_train created state_dir on config failure"
        assert not ct_out.parent.exists(), f"{label}: continuous_train wrote output dir on config failure"

        v2_out = tmp_path / f"v2_out_{label}" / "tacnet_v2.npz"
        with pytest.raises(ProtectionConfigError):
            run_train_tacnet_v2(
                dataset_dirs=[shift],
                out=v2_out,
                epochs=2,
                swa_start=1,
                ws_b_split_path=sp_p,
                prospective_rule_path=rl_p,
            )
        assert not v2_out.exists(), f"{label}: train_tacnet_v2 wrote checkpoint on config failure"
        assert not v2_out.parent.exists(), f"{label}: train_tacnet_v2 created output dir on config failure"


def test_p1_2_train_tacnet_v2_actual_entry_path_allows_historical_and_aborts_protected(tmp_path: Path):
    # Build an allowed historical 6-class dataset (2 specimens per class = 12 eps, fast 2-fold CV)
    allowed_entries = []
    seed = 10
    for cls_name in DEFAULT_BAKERY_JOINT_CLASSES:
        prod, fresh = cls_name.split("|", 1)
        for j in range(2):
            allowed_entries.append((prod, fresh, f"HIST-{prod[:4]}-{fresh[-5:]}-{j}", "B_HIST_TR", seed))
            seed += 1
    allowed_dir = _write_schema_v2_bakery_shift(tmp_path / "allowed_shift", allowed_entries)

    # Create separate synthetic protected episodes (fake holdout, val, embargo, quarantined, prospective)
    ho_dir = _write_schema_v2_bakery_shift(
        tmp_path / "ho_shift", [("croissant", "verified_fresh", "FAKE_HO_1", "B_HIST_TR", 9001)]
    )
    val_dir = _write_schema_v2_bakery_shift(
        tmp_path / "val_shift", [("croissant", "verified_fresh", "FAKE_VAL_1", "B_HIST_TR", 9002)]
    )
    emb_dir = _write_schema_v2_bakery_shift(
        tmp_path / "emb_shift", [("croissant", "verified_fresh", "FAKE_EMB_1", "B_HIST_TR", 9003)]
    )
    quar_dir = _write_schema_v2_bakery_shift(
        tmp_path / "quar_shift", [("croissant", "verified_fresh", "FAKE_QUAR_1", "B_HIST_TR", 9004)]
    )
    prosp_unlisted_dir = _write_schema_v2_bakery_shift(
        tmp_path / "prosp_unlisted",
        [("croissant", "verified_fresh", "PROSP_JAN2_1", "B20270102-NEW", 9005)],
        recorded_utc="2027-01-02T09:00:00Z",
    )
    prosp_listed_dir = _write_schema_v2_bakery_shift(
        tmp_path / "prosp_listed",
        [("croissant", "verified_fresh", "PROSP_LISTED_1", "B20270102-LISTED", 9006)],
        recorded_utc="2027-01-02T10:00:00Z",
    )

    from tests._training_protection_helpers import _scan_sources_for_records

    ho_rows = _scan_sources_for_records([ho_dir])
    val_rows = _scan_sources_for_records([val_dir])
    emb_rows = _scan_sources_for_records([emb_dir])
    quar_rows = _scan_sources_for_records([quar_dir])
    prosp_listed_rows = _scan_sources_for_records([prosp_listed_dir])

    prot = build_test_protection_kwargs(
        tmp_path / "prot_v2",
        [allowed_dir],
        holdout_rows=ho_rows,
        val_rows=val_rows,
        embargo_rows=emb_rows,
        quarantined_rows=quar_rows,
        prospective_rows=prosp_listed_rows,
        cutoff_utc="2027-01-01T00:00:00Z",
        name_prefix="v2_guard",
    )

    # 1. Allowed historical training data PASSES actual train_tacnet_v2 loading + training path!
    policy = TrainingProtectionPolicy.load(**prot)
    ds = load_protected_tacnet_v2_dataset([allowed_dir], policy=policy)
    assert len(ds["y"]) == 12
    assert ds["protection_audit"]["excluded_count"] == 0

    # Also test full run_train_tacnet_v2 if torch is installed (lightweight 2 epochs, 2 folds)
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        out_ok = tmp_path / "v2_ok" / "model.npz"
        res_ok = run_train_tacnet_v2(
            dataset_dirs=[allowed_dir],
            out=out_ok,
            epochs=2,
            swa_start=2,
            n_cv_splits=2,
            **prot,
        )
        assert Path(res_ok["weights_path"]).exists()
        assert res_ok["total_episodes"] == 12

    # 2. Mixed dataset (full-HF-style: allowed + holdout + val + embargo + quarantine + prospective + deriv_ho):
    #    excludes ALL protected episodes BEFORE decoding, logs counts, and trains ONLY on the 12 allowed historical episodes!
    deriv_ho_dir = _write_schema_v2_bakery_shift(
        tmp_path / "deriv_ho",
        [("croissant", "verified_fresh", "DERIV_HO", "B_HIST_TR", 9010)],
        extra_meta={"parent_raw_tactile_sha256": ho_rows[0]["raw_tactile_sha256"]},
    )
    ds_mixed = load_protected_tacnet_v2_dataset(
        [allowed_dir, ho_dir, val_dir, emb_dir, quar_dir, prosp_listed_dir, prosp_unlisted_dir, deriv_ho_dir],
        policy=policy,
    )
    assert len(ds_mixed["y"]) == 12
    assert ds_mixed["protection_audit"]["allowed_count"] == 12
    assert ds_mixed["protection_audit"]["excluded_count"] == 0
    assert ds_mixed["load_protection_audit"]["excluded_count"] == 7
    assert ds_mixed["load_protection_audit"]["excluded_by_category"] == {
        "embargo_buffer": 1,
        "independent_val": 1,
        "prospective_eval_jan1_3": 2,
        "quarantined": 1,
        "untouched_final_holdout": 2,
    }
    allowed_shas_expected = {r["raw_tactile_sha256"] for r in _scan_sources_for_records([allowed_dir])}
    selected_shas = {r["raw_tactile_sha256"] for r in ds_mixed["selected_records"]}
    assert selected_shas == allowed_shas_expected

    # 3. Holdout-only dataset aborts with HoldoutLockoutViolationError; ZERO files written!
    out_ho = tmp_path / "v2_ho" / "model.npz"
    with pytest.raises(HoldoutLockoutViolationError):
        run_train_tacnet_v2(dataset_dirs=[ho_dir], out=out_ho, epochs=2, swa_start=2, n_cv_splits=2, **prot)
    assert not out_ho.exists() and not out_ho.parent.exists()

    # 4. Prospective-only dataset (both listed and unlisted) aborts with ProspectiveReservationViolationError; ZERO writes!
    for pname, pdir in (("listed", prosp_listed_dir), ("unlisted", prosp_unlisted_dir)):
        out_p = tmp_path / f"v2_prosp_{pname}" / "model.npz"
        with pytest.raises(ProspectiveReservationViolationError):
            run_train_tacnet_v2(dataset_dirs=[pdir], out=out_p, epochs=2, swa_start=2, n_cv_splits=2, **prot)
        assert not out_p.exists() and not out_p.parent.exists()

    # 5. Derivative-of-holdout-only dataset aborts with HoldoutLockoutViolationError!
    with pytest.raises(HoldoutLockoutViolationError):
        load_protected_tacnet_v2_dataset([deriv_ho_dir], policy=policy)

    # 6. independent_val, embargo_buffer, and quarantined-only datasets abort with ProtectedBucketViolationError!
    for bdir in (val_dir, emb_dir, quar_dir):
        with pytest.raises(ProtectedBucketViolationError):
            load_protected_tacnet_v2_dataset([bdir], policy=policy)


def test_p1_2_continuous_train_entry_path_filters_logs_aborts_on_protected_only_and_guards_final(tmp_path: Path):
    # Create allowed historical product shift (8 distinct specimens across 2 classes)
    from tests.test_continuous_training import _write_shift_dataset
    from tests._training_protection_helpers import _scan_sources_for_records

    allowed_s1 = _write_shift_dataset(
        tmp_path / "hist_s1",
        [
            ("fresh_soft_bun", "hb_1", False),
            ("fresh_soft_bun", "hb_2", False),
            ("fresh_soft_bun", "hb_3", False),
            ("fresh_soft_bun", "hb_4", False),
            ("stale_baguette", "hs_1", True),
            ("stale_baguette", "hs_2", True),
            ("stale_baguette", "hs_3", True),
            ("stale_baguette", "hs_4", True),
        ],
        seed_base=10,
    )
    ho_shift = _write_shift_dataset(
        tmp_path / "fake_ho_shift",
        [("fresh_soft_bun", "ho_bun_1", False)],
        seed_base=800,
    )
    prosp_shift = _write_shift_dataset(
        tmp_path / "prosp_jan2_shift",
        [("stale_baguette", "prosp_bag_1", True)],
        seed_base=900,
    )
    val_shift = _write_shift_dataset(
        tmp_path / "wsb_val_shift",
        [("fresh_soft_bun", "val_bun_1", False)],
        seed_base=950,
    )

    ho_rows = _scan_sources_for_records([ho_shift])
    val_rows = _scan_sources_for_records([val_shift])
    prosp_rows = _scan_sources_for_records([prosp_shift])

    prot = build_test_protection_kwargs(
        tmp_path / "prot_ct",
        [allowed_s1],
        holdout_rows=ho_rows,
        val_rows=val_rows,
        prospective_rows=prosp_rows,
        cutoff_utc="2027-01-01T00:00:00Z",
        name_prefix="ct_guard",
    )

    # 1. Holdout-only shift -> ABORTS with HoldoutLockoutViolationError, ZERO files written!
    st_ho = tmp_path / "st_ho"
    m_ho = tmp_path / "m_ho" / "paper_bag_tacnet.npz"
    with pytest.raises(HoldoutLockoutViolationError):
        run_continuous_training(
            prod_model_path=m_ho,
            state_dir=st_ho,
            inbox_dir=tmp_path / "in_ho",
            extra_datasets=[ho_shift],
            archive_dir=tmp_path / "m_ho" / "archive",
            evolution_log_path=tmp_path / "m_ho" / "evo.json",
            report_md_path=tmp_path / "m_ho" / "REPORT.md",
            prefer_torch=False,
            **prot,
        )
    assert not st_ho.exists() and not m_ho.parent.exists()

    # 2. Prospective-only shift -> ABORTS with ProspectiveReservationViolationError, ZERO files written!
    st_pr = tmp_path / "st_pr"
    m_pr = tmp_path / "m_pr" / "paper_bag_tacnet.npz"
    with pytest.raises(ProspectiveReservationViolationError):
        run_continuous_training(
            prod_model_path=m_pr,
            state_dir=st_pr,
            inbox_dir=tmp_path / "in_pr",
            extra_datasets=[prosp_shift],
            archive_dir=tmp_path / "m_pr" / "archive",
            evolution_log_path=tmp_path / "m_pr" / "evo.json",
            report_md_path=tmp_path / "m_pr" / "REPORT.md",
            prefer_torch=False,
            **prot,
        )
    assert not st_pr.exists() and not m_pr.parent.exists()

    # 3. Nightly mixed pull (allowed historical + holdout + prospective + independent_val):
    #    explicitly filters protected episodes out, logs excluded counts, excludes them from merged zip,
    #    passes final mandatory guard, and trains ONLY on the 32 allowed historical episodes!
    inbox_mix = tmp_path / "in_mix"
    pack_shift_archive(allowed_s1, inbox_mix / "shifts" / "s1_hist.zip", worker_id="w1", shift_id="s1_hist")
    pack_shift_archive(ho_shift, inbox_mix / "shifts" / "s2_ho.zip", worker_id="w2", shift_id="s2_ho")
    pack_shift_archive(prosp_shift, inbox_mix / "shifts" / "s3_prosp.zip", worker_id="w3", shift_id="s3_prosp")
    pack_shift_archive(val_shift, inbox_mix / "shifts" / "s4_val.zip", worker_id="w4", shift_id="s4_val")

    st_mix = tmp_path / "st_mix"
    m_mix = tmp_path / "m_mix" / "paper_bag_tacnet.npz"
    res = run_continuous_training(
        prod_model_path=m_mix,
        state_dir=st_mix,
        inbox_dir=inbox_mix,
        archive_dir=tmp_path / "m_mix" / "archive",
        evolution_log_path=tmp_path / "m_mix" / "evo.json",
        report_md_path=tmp_path / "m_mix" / "REPORT.md",
        prefer_torch=False,
        **prot,
    )
    pa = res["protection_audit"]
    assert pa["allowed_count"] == 32
    assert pa["excluded_count"] == 12
    assert pa["excluded_by_category"] == {
        "independent_val": 4,
        "prospective_eval_jan1_3": 4,
        "untouched_final_holdout": 4,
    }
    assert res["merge_summary"]["total_episodes"] == 32
    # Confirm ZERO protected SHAs entered factory_merged_latest.zip
    forbidden_shas = {r["raw_tactile_sha256"] for r in (ho_rows + val_rows + prosp_rows)}
    with zipfile.ZipFile(st_mix / "factory_merged_latest.zip", "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    merged_shas = {str(e.get("raw_tactile_sha256") or "").lower() for e in man["episodes"]}
    assert merged_shas.isdisjoint(forbidden_shas)

    # 4. Shared loader load_task_samples_from_dataset_dirs aborts by default on holdout or prospective
    policy = TrainingProtectionPolicy.load(**prot)
    with pytest.raises(HoldoutLockoutViolationError):
        load_task_samples_from_dataset_dirs([allowed_s1, ho_shift], protection_policy=policy, protection_mode="abort")
    with pytest.raises(ProspectiveReservationViolationError):
        load_task_samples_from_dataset_dirs([allowed_s1, prosp_shift], protection_policy=policy, protection_mode="abort")


def test_p1_2_active_contact_hash_prospective_non_bread_and_default_cli_abort(tmp_path: Path):
    # 1. Holdout match via active_contact_tactile_sha256 (even with a different raw_tactile_sha256)
    shift = _write_schema_v2_bakery_shift(
        tmp_path / "act_shift",
        [("croissant", "verified_fresh", "ACT_HO_1", "B_ACT", 555)],
    )
    from tests._training_protection_helpers import _scan_sources_for_records

    rows = _scan_sources_for_records([shift])
    assert rows[0]["active_contact_tactile_sha256"]
    # Put a DIFFERENT raw_tactile_sha256 but the SAME active_contact_tactile_sha256 into untouched_final_holdout!
    fake_ho_by_active = [
        {
            "raw_tactile_sha256": hashlib.sha256(b"different_raw_padding").hexdigest(),
            "active_contact_tactile_sha256": rows[0]["active_contact_tactile_sha256"],
            "episode_id": "ho_active_only",
            "batch_id": "B_ACT",
            "recorded_at_utc": "2026-12-29T08:00:00Z",
        }
    ]
    prot_act = build_test_protection_kwargs(
        tmp_path / "prot_act",
        [],
        holdout_rows=fake_ho_by_active,
        name_prefix="act_ho",
    )
    policy_act = TrainingProtectionPolicy.load(**prot_act)
    with pytest.raises(HoldoutLockoutViolationError):
        load_task_samples_from_dataset_dirs([shift], protection_policy=policy_act, protection_mode="abort")

    # 2. Prospective non-bread recording blocked from guarded trainers
    neg_dir = _write_schema_v2_bakery_shift(
        tmp_path / "neg_prosp",
        [("croissant", "verified_fresh", "NEG_PROSP_1", "B20270102-NEG", 777)],
        recorded_utc="2027-01-02T10:00:00Z",
        extra_meta={"negative_label": "negative|table", "is_negative_control": True, "is_bread": False},
    )
    with pytest.raises(ProspectiveReservationViolationError):
        run_train_tacnet_v2(
            dataset_dirs=[neg_dir],
            out=tmp_path / "neg_out" / "m.npz",
            epochs=1,
            swa_start=1,
            **prot_act,
        )
    assert not (tmp_path / "neg_out").exists()

    # 3. Actual CLI subprocess invocation with default repo WS-B split (EXPECTED_P6_SHA256)
    #    aborts fail-closed on an unknown-SHA shift and writes ZERO artifacts!
    cli_out_v2 = tmp_path / "cli_v2_out" / "model.npz"
    res_v2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_tacnet_v2.py"),
            "--dataset-dir",
            str(shift),
            "--out",
            str(cli_out_v2),
            "--epochs",
            "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_v2.returncode != 0
    assert "ProspectiveReservationViolationError" in res_v2.stderr
    assert not cli_out_v2.exists() and not cli_out_v2.parent.exists()

    cli_st_ct = tmp_path / "cli_ct_state"
    cli_out_ct = tmp_path / "cli_ct_out" / "model.npz"
    res_ct = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "continuous_train.py"),
            "--extra-datasets",
            str(shift),
            "--prod-model",
            str(cli_out_ct),
            "--state-dir",
            str(cli_st_ct),
            "--inbox-dir",
            str(tmp_path / "cli_ct_in"),
            "--archive-dir",
            str(tmp_path / "cli_ct_out" / "archive"),
            "--evolution-log",
            str(tmp_path / "cli_ct_out" / "evo.json"),
            "--report-md",
            str(tmp_path / "cli_ct_out" / "REPORT.md"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_ct.returncode != 0
    assert "ProspectiveReservationViolationError" in res_ct.stderr
    assert not cli_st_ct.exists() and not cli_out_ct.parent.exists()


def test_p1_3_tacnet_v2_models_evaluated_on_non_bread_with_matching_preprocessing(tmp_path: Path):
    """Score real TacNetV2 checkpoints on clearly marked synthetic non-bread fixtures with matching prep."""
    from paxini_grip.specimen_eval import DEFAULT_MODEL_PATHS
    from paxini_grip.tacnet_v2 import TacNetV2

    tacnets = {}
    for mname in ("Frozen_Gen5", "B_prime_finetune"):
        p = REPO_ROOT / DEFAULT_MODEL_PATHS[mname]
        if p.exists():
            tacnets[mname] = TacNetV2.load(p)
    if not tacnets:
        pytest.skip("TacNetV2 checkpoints not present")

    nb_dir = tmp_path / "nb_synth_fixture"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        ts4, tax4, wr4, met4 = _make_synth_arrays(n_fingers=4, stiff=True, seed=1200 + k)
        np.savez_compressed(nb_dir / f"table_4f_{k}.npz", timestamps_s=ts4, tactile_taxels=tax4, resultant_wrench=wr4, contact_metrics=met4)
        (nb_dir / f"table_4f_{k}_meta.json").write_text(
            json.dumps({
                "episode_id": f"NEG-TABLE-4F-{k:04d}",
                "negative_label": "negative|table",
                "is_negative_control": True,
                "is_bread": False,
                "batch_id": f"B20270102-NB4F-{k}",
                "calibration_id": f"cal_{k}",
                "finger_names": list(FINGERS_4),
                "source_provenance": "original_physical",
                "recorded_utc": "2027-01-02T10:00:00Z",
            }),
            encoding="utf-8",
        )
        ts2, tax2, wr2, met2 = _make_synth_arrays(n_fingers=2, stiff=False, seed=1300 + k)
        np.savez_compressed(nb_dir / f"sponge_2f_{k}.npz", timestamps_s=ts2, tactile_taxels=tax2, resultant_wrench=wr2, contact_metrics=met2)
        (nb_dir / f"sponge_2f_{k}_meta.json").write_text(
            json.dumps({
                "episode_id": f"NEG-SPONGE-2F-{k:04d}",
                "negative_label": "negative|sponge",
                "is_negative_control": True,
                "is_bread": False,
                "batch_id": f"B20270102-NB2F-{k}",
                "calibration_id": f"cal2_{k}",
                "finger_names": list(FINGERS_2),
                "source_provenance": "original_physical",
                "recorded_utc": "2027-01-02T11:00:00Z",
            }),
            encoding="utf-8",
        )

    synth = build_synthetic_smoke_dataset(seed=42, n_train_per_class=4, n_val_per_class=4)
    nb_bundle = discover_real_non_bread_recordings(
        [nb_dir], forbidden_holdout_shas=synth["forbidden_holdout_shas"]
    )
    rep = run_evaluation_suite(
        train_rows=synth["train_rows"],
        val_rows=synth["val_rows"],
        p4_val_shas=synth["p4_val_shas"],
        tensors_train=synth["tensors_train"],
        tensors_val=synth["tensors_val"],
        forbidden_holdout_shas=synth["forbidden_holdout_shas"],
        historical_manifest_shas=synth["historical_manifest_shas"],
        historical_batch_ids=synth["historical_batch_ids"],
        tacnet_models=tacnets,
        non_bread_bundle=nb_bundle,
        n_resamples=25,
        seed=42,
        p6_sha256="SYNTHETIC_SMOKE",
    )
    assert rep["models"]["Frozen_Gen5"]["non_bread_real"]["preprocessing"] == "defended"
    assert rep["models"]["Frozen_Gen5_raw"]["non_bread_real"]["preprocessing"] == "raw"
    if "B_prime_finetune" in rep["models"]:
        assert rep["models"]["B_prime_finetune"]["non_bread_real"]["preprocessing"] == "defended"
    for mname in ("Frozen_Gen5", "Frozen_Gen5_raw"):
        for vn in ("4F", "simulated_2F_index_middle", "native_2F"):
            blk = rep["models"][mname]["non_bread_real"]["by_device_mode"][vn]
            assert blk["status"] == "MEASURED"
            assert blk["ood_only_rejection_rate"]["bootstrap_unit"] == "cluster"


# ---------------------------------------------------------------------------
# Repair-Cycle Regression Tests (Forged Parent, Mismatched Hash, Additive Rule,
# Zero Holdout Decoding, Quarantine Purge, Zip Manifest & Rebuild, Batch-Scoped Keys)
# ---------------------------------------------------------------------------


def test_p1_1_and_p1_2_forged_parent_copied_metadata_and_mismatched_hash_blocked_everywhere(tmp_path: Path):
    """Explicit forged parent, copied metadata claiming train SHA, and mismatched hashes MUST be
    rejected across reservation, TrainingProtectionPolicy, task loader, train_tacnet_v2, and continuous_train.
    """
    from scripts.continuous_train import _filter_dataset_dirs_with_protection
    from tests._training_protection_helpers import _scan_sources_for_records
    from tests.test_continuous_training import _synth_episode, _write_shift_dataset

    # 1. Build allowed historical 6-class dataset
    allowed_entries = []
    seed = 10
    for cls_name in DEFAULT_BAKERY_JOINT_CLASSES:
        prod, fresh = cls_name.split("|", 1)
        for j in range(2):
            allowed_entries.append((prod, fresh, f"HIST-{prod[:4]}-{fresh[-5:]}-{j}", "B_HIST_TR", seed))
            seed += 1
    allowed_dir = _write_schema_v2_bakery_shift(tmp_path / "allowed_shift", allowed_entries)
    train_rows = _scan_sources_for_records([allowed_dir])
    victim_sha = train_rows[0]["raw_tactile_sha256"]
    prot = build_test_protection_kwargs(
        tmp_path / "prot_forge", [allowed_dir], cutoff_utc="2027-01-01T00:00:00Z", name_prefix="forge"
    )
    policy = TrainingProtectionPolicy.load(**prot)

    # 1a. Reservation rejects forged parent AND claimed-vs-computed SHA mismatch
    forged_new_sha = hashlib.sha256(b"brand_new_jan2_recording").hexdigest()
    res_rule = reserve_prospective_batches(
        [
            {
                "episode_id": "legit_hist",
                "raw_tactile_sha256": victim_sha,
                "batch_id": "B_HIST_TR",
                "recorded_utc": "2026-12-29T08:00:00Z",
            },
            {
                "episode_id": "forged_parent_skew",
                "raw_tactile_sha256": forged_new_sha,
                "parent_raw_tactile_sha256": victim_sha,
                "batch_id": "B_HIST_TR",
                "recorded_utc": "2026-12-31T23:30:00Z",
            },
            {
                "episode_id": "mismatched_claimed_sha",
                "raw_tactile_sha256": forged_new_sha,
                "claimed_raw_tactile_sha256": victim_sha,
                "batch_id": "B_HIST_TR",
                "recorded_utc": "2026-12-31T23:30:00Z",
            },
            {
                "episode_id": "mismatched_even_if_self_matches_hist",
                "raw_tactile_sha256": victim_sha,
                "claimed_raw_tactile_sha256": forged_new_sha,
                "batch_id": "B_HIST_TR",
                "recorded_utc": "2026-12-29T08:00:00Z",
            },
        ],
        historical_manifest_shas={victim_sha},
        cutoff_utc="2027-01-01T00:00:00Z",
        historical_batch_ids={"B_HIST_TR"},
    )
    by_eid = {a["episode_id"]: a for a in res_rule["assignments"]}
    assert by_eid["legit_hist"]["assigned_split"] == "historical_locked"
    assert by_eid["forged_parent_skew"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert by_eid["mismatched_claimed_sha"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "claimed_raw_tactile_sha256_mismatch" in by_eid["mismatched_claimed_sha"]["reasons"]
    assert by_eid["mismatched_even_if_self_matches_hist"]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "claimed_raw_tactile_sha256_mismatch" in by_eid["mismatched_even_if_self_matches_hist"]["reasons"]

    # 1b. Direct policy classification rejects forged parent and mismatched hash
    d_forged = policy.classify_record({
        "episode_id": "fp",
        "raw_tactile_sha256": forged_new_sha,
        "parent_raw_tactile_sha256": victim_sha,
        "batch_id": "B_HIST_TR",
        "recorded_utc": "2026-12-31T23:30:00Z",
    })
    assert not d_forged.allowed
    assert "sha_not_in_locked_historical_train_split" in d_forged.reasons

    d_mismatch = policy.classify_record({
        "episode_id": "mm",
        "raw_tactile_sha256": victim_sha,
        "content_sha256": forged_new_sha,
        "batch_id": "B_HIST_TR",
        "recorded_utc": "2026-12-29T08:00:00Z",
    })
    assert not d_mismatch.allowed
    assert "claimed_raw_tactile_sha256_mismatch" in d_mismatch.reasons

    # 2. Build on-disk forged variants:
    #    A: copied metadata claiming victim_sha (computed array hash differs!)
    #    B: explicit parent_raw_tactile_sha256 = victim_sha with pre-cutoff skewed clock
    def _make_forged_dir(name: str, extra_meta: dict, rewrite_sha: bool) -> Path:
        d = _write_schema_v2_bakery_shift(
            tmp_path / name,
            [("croissant", "verified_fresh", f"{name}_SID", "B_HIST_TR", 7777 if rewrite_sha else 7778)],
            recorded_utc="2026-12-31T23:30:00Z",
            extra_meta=extra_meta,
        )
        if rewrite_sha:
            for mp in d.rglob("*_meta.json"):
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["raw_tactile_sha256"] = victim_sha
                m["content_sha256"] = victim_sha
                if isinstance(m.get("provenance"), dict):
                    m["provenance"]["raw_tactile_sha256"] = victim_sha
                mp.write_text(json.dumps(m), encoding="utf-8")
            man_p = d / "manifest.json"
            mm = json.loads(man_p.read_text(encoding="utf-8"))
            for e in mm["episodes"]:
                e["raw_tactile_sha256"] = victim_sha
                e["content_sha256"] = victim_sha
            man_p.write_text(json.dumps(mm), encoding="utf-8")
        return d

    dir_copied_meta = _make_forged_dir("A_copied_meta", {}, rewrite_sha=True)
    dir_explicit_parent = _make_forged_dir("B_explicit_parent", {"parent_raw_tactile_sha256": victim_sha}, rewrite_sha=False)

    for vname, vdir in (("copied_meta", dir_copied_meta), ("explicit_parent", dir_explicit_parent)):
        # (a) Shared task loader: abort mode raises, filter mode excludes
        with pytest.raises(ProspectiveReservationViolationError):
            load_task_samples_from_dataset_dirs([allowed_dir, vdir], protection_policy=policy, protection_mode="abort")
        filt_samples, filt_sum = load_task_samples_from_dataset_dirs(
            [allowed_dir, vdir], protection_policy=policy, protection_mode="filter"
        )
        assert len(filt_samples) == 12, f"{vname}: forged recording leaked into task loader filter mode"
        assert filt_sum["protection_audit"]["excluded_count"] == 1
        assert all(s.record.get("physical_specimen_id") != f"{vdir.name}_SID" for s in filt_samples)

        # (b) train_tacnet_v2 loader: mixed filters out forged, forged-only aborts
        ds = load_protected_tacnet_v2_dataset([allowed_dir, vdir], policy=policy)
        assert len(ds["y"]) == 12, f"{vname}: forged recording leaked into train_tacnet_v2"
        assert ds["load_protection_audit"]["excluded_count"] == 1
        with pytest.raises(ProspectiveReservationViolationError):
            load_protected_tacnet_v2_dataset([vdir], policy=policy)

        # (c) continuous_train pre-screen excludes forged
        _, _, audit = _filter_dataset_dirs_with_protection(
            [allowed_dir, vdir], [], policy=policy, staging_root=tmp_path / f"stage_{vname}"
        )
        assert audit["allowed_count"] == 12, f"{vname}: forged recording leaked into continuous_train pre-screen"
        assert audit["excluded_count"] == 1

    # 3. End-to-end continuous_train with forged-parent + copied-meta Jan-2 shift: ZERO forged SHAs in merged zip!
    ct_allowed = _write_shift_dataset(
        tmp_path / "ct_hist",
        [("fresh_soft_bun", f"hb_{i}", False) for i in range(1, 5)]
        + [("stale_baguette", f"hs_{i}", True) for i in range(1, 5)],
        seed_base=10,
    )
    ct_rows = _scan_sources_for_records([ct_allowed])
    ct_victim = ct_rows[0]["raw_tactile_sha256"]
    ct_prot = build_test_protection_kwargs(
        tmp_path / "prot_ct_forge", [ct_allowed], cutoff_utc="2027-01-01T00:00:00Z", name_prefix="ctf"
    )
    rec = VisuoTactileDatasetRecorder(
        tmp_path / "ct_jan2_forged",
        task="gen4_active_exploration",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    for step in range(1, 5):
        ts, tax, wr, met = _synth_episode(4, stiff=True, seed=5000 + step)
        rec.save_episode(
            timestamps_s=ts,
            taxels_seq=tax,
            wrench_seq=wr,
            metrics_seq=met,
            metadata={
                "object_label": "stale_baguette",
                "sample_id": "jan2_bag_1",
                "trust_tier": "GOLD",
                "exploration_id": "jan2_bag_1_exp01",
                "step_index": step,
                "region": f"zone_{step}",
                "action_type": "squeeze",
                "operator_id": "worker_01",
                "batch_id": "B_TEST_HIST",
                "recorded_utc": "2026-12-31T23:30:00Z",
                "parent_raw_tactile_sha256": ct_victim,
            },
        )
    forged_shas = {r["raw_tactile_sha256"] for r in _scan_sources_for_records([tmp_path / "ct_jan2_forged"])}
    res_ct = run_continuous_training(
        prod_model_path=tmp_path / "ct_m" / "paper_bag_tacnet.npz",
        state_dir=tmp_path / "ct_st",
        inbox_dir=tmp_path / "ct_in",
        extra_datasets=[ct_allowed, tmp_path / "ct_jan2_forged"],
        archive_dir=tmp_path / "ct_m" / "archive",
        evolution_log_path=tmp_path / "ct_m" / "evo.json",
        report_md_path=tmp_path / "ct_m" / "REPORT.md",
        prefer_torch=False,
        **ct_prot,
    )
    assert res_ct["protection_audit"]["allowed_count"] == 32
    assert res_ct["protection_audit"]["excluded_count"] == 4
    with zipfile.ZipFile(tmp_path / "ct_st" / "factory_merged_latest.zip", "r") as zf:
        man = json.loads(zf.read("merged_manifest.json"))
    merged_shas = {str(e.get("raw_tactile_sha256") or "").lower() for e in man["episodes"]}
    assert merged_shas.isdisjoint(forged_shas)


def test_p1_2_custom_prospective_rule_is_strictly_additive_and_no_public_sha_override(tmp_path: Path):
    """Caller-supplied --prospective-rule cannot relax cutoff, drop p6 binding, or drop canonical
    reservations; production entry functions must not expose public expected_ws_b_sha256 override.
    """
    from tests._training_protection_helpers import _scan_sources_for_records

    # 1. Production entry functions do NOT expose public expected_ws_b_sha256 override
    for fn in (TrainingProtectionPolicy.load, run_train_tacnet_v2, run_continuous_training):
        assert "expected_ws_b_sha256" not in inspect.signature(fn).parameters

    allowed_dir = _write_schema_v2_bakery_shift(
        tmp_path / "allowed",
        [
            ("croissant", "verified_fresh", "S1", "B_HIST_TR", 1),
            ("croissant", "verified_stale", "S2", "B_HIST_TR", 2),
        ],
        recorded_utc="2026-12-30T12:00:00Z",
    )
    canon_reserved_sha = hashlib.sha256(b"canon_reserved_ep").hexdigest()
    prot = build_test_protection_kwargs(
        tmp_path / "prot_add",
        [allowed_dir],
        prospective_rows=[{
            "episode_id": "canon_res_1",
            "raw_tactile_sha256": canon_reserved_sha,
            "batch_id": "B20270102-CANON",
            "recorded_utc": "2027-01-02T09:00:00Z",
        }],
        cutoff_utc="2027-01-01T00:00:00Z",
        name_prefix="add",
    )
    import paxini_grip.training_protection as tp

    split_sha = tp.CANONICAL_EXPECTED_WS_B_SHA256

    # 2. Stub rule with cutoff 2099 -> ProtectionConfigError
    stub_2099 = tmp_path / "stub_2099.json"
    stub_2099.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2099-01-01T00:00:00Z",
            "historical_manifest_p6_sha256": split_sha,
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ProtectionConfigError):
        TrainingProtectionPolicy.load(ws_b_split_path=prot["ws_b_split_path"], prospective_rule_path=stub_2099)

    # 3. Stub rule missing historical_manifest_p6_sha256 -> ProtectionConfigError
    stub_no_p6 = tmp_path / "stub_no_p6.json"
    stub_no_p6.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2027-01-01T00:00:00Z",
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ProtectionConfigError):
        TrainingProtectionPolicy.load(ws_b_split_path=prot["ws_b_split_path"], prospective_rule_path=stub_no_p6)

    # 4. Stub rule with wrong historical_manifest_p6_sha256 -> ProtectionConfigError
    stub_bad_p6 = tmp_path / "stub_bad_p6.json"
    stub_bad_p6.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2027-01-01T00:00:00Z",
            "historical_manifest_p6_sha256": "a" * 64,
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ProtectionConfigError):
        TrainingProtectionPolicy.load(ws_b_split_path=prot["ws_b_split_path"], prospective_rule_path=stub_bad_p6)

    # 5. Valid custom rule with empty assignments MUST NOT drop canonical reservations
    empty_valid_custom = tmp_path / "empty_custom.json"
    empty_valid_custom.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2027-01-01T00:00:00Z",
            "historical_manifest_p6_sha256": split_sha,
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    p_union_empty = TrainingProtectionPolicy.load(
        ws_b_split_path=prot["ws_b_split_path"], prospective_rule_path=empty_valid_custom
    )
    assert canon_reserved_sha in p_union_empty.reserved_raw_shas

    # 6. Valid custom rule with EARLIER cutoff & extra reservation ADDS both restrictions
    extra_res_sha = hashlib.sha256(b"custom_extra_reserved").hexdigest()
    train_sha_0 = _scan_sources_for_records([allowed_dir])[0]["raw_tactile_sha256"]
    tighter_custom = tmp_path / "tighter_custom.json"
    tighter_custom.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2026-12-30T00:00:00Z",
            "historical_manifest_p6_sha256": split_sha,
            "reserved_raw_tactile_shas": [extra_res_sha],
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    p_tight = TrainingProtectionPolicy.load(
        ws_b_split_path=prot["ws_b_split_path"], prospective_rule_path=tighter_custom
    )
    assert canon_reserved_sha in p_tight.reserved_raw_shas
    assert extra_res_sha in p_tight.reserved_raw_shas
    assert p_tight.cutoff_utc == "2026-12-30T00:00:00Z"
    # Dec 30 12:00Z is now blocked by the tighter custom cutoff!
    d_tight = p_tight.classify_record({
        "episode_id": "S1",
        "raw_tactile_sha256": train_sha_0,
        "batch_id": "B_HIST_TR",
        "recorded_utc": "2026-12-30T12:00:00Z",
    })
    assert not d_tight.allowed
    assert "recorded_utc_gte_cutoff" in d_tight.reasons


def test_p1_2_zero_holdout_npz_decoding_even_when_metadata_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Holdout .npz files MUST NOT be decoded/hashed in abort or filter mode, even when metadata
    SHAs are stripped (unusable metadata is rejected/excluded without decoding).
    """
    import paxini_grip.task_training as tt
    import scripts.continuous_train as ct_mod
    from tests._training_protection_helpers import _scan_sources_for_records

    allowed = _write_schema_v2_bakery_shift(
        tmp_path / "allowed", [("croissant", "verified_fresh", "S1", "B_HIST_TR", 1)]
    )
    ho = _write_schema_v2_bakery_shift(
        tmp_path / "fake_holdout", [("croissant", "verified_fresh", "H1", "B_HIST_TR", 2)]
    )
    prot = build_test_protection_kwargs(
        tmp_path / "prot_dec", [allowed], holdout_rows=_scan_sources_for_records([ho]), name_prefix="dec"
    )
    pol = TrainingProtectionPolicy.load(**prot)

    orig_tt = tt.compute_raw_tactile_sha256_from_npz
    orig_ct = ct_mod.compute_raw_tactile_sha256_from_npz
    decoded: list[str] = []

    def _spy_tt(p):
        decoded.append(Path(p).parent.parent.name)
        return orig_tt(p)

    def _spy_ct(p):
        decoded.append(Path(p).parent.parent.name)
        return orig_ct(p)

    monkeypatch.setattr(tt, "compute_raw_tactile_sha256_from_npz", _spy_tt)
    monkeypatch.setattr(ct_mod, "compute_raw_tactile_sha256_from_npz", _spy_ct)

    def _strip_sha(o):
        if isinstance(o, dict):
            return {k: _strip_sha(v) for k, v in o.items() if "sha" not in k.lower()}
        return o

    for stripped in (False, True):
        if stripped:
            for mp in ho.rglob("*_meta.json"):
                m = _strip_sha(json.loads(mp.read_text(encoding="utf-8")))
                m["episode_id"] = "renamed_ho"
                mp.write_text(json.dumps(m), encoding="utf-8")
            man = ho / "manifest.json"
            mm = json.loads(man.read_text(encoding="utf-8"))
            mm["episodes"] = [dict(_strip_sha(e), episode_id="renamed_ho") for e in mm["episodes"]]
            man.write_text(json.dumps(mm), encoding="utf-8")

        # 1. Shared task loader: abort mode
        decoded.clear()
        with pytest.raises((HoldoutLockoutViolationError, ProspectiveReservationViolationError)):
            tt.load_task_samples_from_dataset_dirs([ho, allowed], protection_policy=pol, protection_mode="abort")
        assert decoded.count("fake_holdout") == 0, f"stripped={stripped}: holdout decoded in abort mode!"

        # 2. Shared task loader: filter mode
        decoded.clear()
        s_filt, _ = tt.load_task_samples_from_dataset_dirs([ho, allowed], protection_policy=pol, protection_mode="filter")
        assert len(s_filt) == 1
        assert decoded.count("fake_holdout") == 0, f"stripped={stripped}: holdout decoded in filter mode!"

        # 3. train_tacnet_v2 loader
        decoded.clear()
        ds_v2 = load_protected_tacnet_v2_dataset([ho, allowed], policy=pol)
        assert len(ds_v2["y"]) == 1
        assert decoded.count("fake_holdout") == 0, f"stripped={stripped}: holdout decoded in train_tacnet_v2!"

        # 4. continuous_train pre-screen
        decoded.clear()
        _, _, audit_ct = ct_mod._filter_dataset_dirs_with_protection(
            [ho, allowed], [], policy=pol, staging_root=tmp_path / f"stage_{stripped}"
        )
        assert audit_ct["allowed_count"] == 1
        assert audit_ct["excluded_count"] == 1
        assert decoded.count("fake_holdout") == 0, f"stripped={stripped}: holdout decoded in continuous_train!"


def test_p1_3_excludes_quarantine_qc_rejected_review_purges_registry_fixes_zip_manifest_and_rebuilds(tmp_path: Path):
    """P1-3 must exclude WS-C quarantine/rejected & quarantine/review paths and QC rejected/review
    records, purge such records from persisted registries, avoid matching negative_manifest.json as
    manifest.json inside zips, and rebuild zip-sourced tensors when tensor cache is missing.
    """
    sess = tmp_path / "wsc_sess"
    items = [
        ("negative|table", "episodes", 4, "GOLD"),
        ("negative|sponge", "episodes", 2, "GOLD"),
        ("negative|laptop", "quarantine/rejected", 4, "REJECTED"),
        ("negative|fabric", "quarantine/review", 4, "REVIEW"),
    ]
    eps = []
    for i, (lbl, bucket, n_f, qc) in enumerate(items, 1):
        neg_id = f"NEG-{lbl.split('|')[1]}-sess01-{i:04d}"
        (sess / bucket).mkdir(parents=True, exist_ok=True)
        ts, tax, wr, met = _make_synth_arrays(n_fingers=n_f, stiff=True, seed=700 + i)
        np.savez_compressed(
            sess / bucket / f"{neg_id}.npz",
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            contact_metrics=met,
        )
        sha = compute_raw_tactile_sha256(tax, wr)
        meta = {
            "negative_recording_id": neg_id,
            "episode_id": neg_id,
            "negative_label": lbl,
            "session_id": "sess01",
            "calibration_id": "cal_v1",
            "captured_at": "2027-01-02T09:00:00Z",
            "finger_names": list(FINGERS_4 if n_f == 4 else FINGERS_2),
            "qc_status": qc,
            "data_quality_status": {"status": qc, "training_eligible": qc in ("GOLD", "SILVER")},
            "training_eligible": qc in ("GOLD", "SILVER"),
            "source_provenance": "original_physical",
            "raw_tactile_sha256": sha,
            "npz_file": f"{bucket}/{neg_id}.npz",
            "meta_file": f"{bucket}/{neg_id}_meta.json",
        }
        (sess / bucket / f"{neg_id}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        eps.append({
            "episode_id": neg_id,
            "negative_recording_id": neg_id,
            "negative_label": lbl,
            "is_bread": False,
            "is_negative_control": True,
            "physical_specimen_id": None,
            "npz_file": meta["npz_file"],
            "meta_file": meta["meta_file"],
            "qc_status": qc,
            "training_eligible": meta["training_eligible"],
            "raw_tactile_sha256": sha,
            "captured_at": "2027-01-02T09:00:00Z",
        })
    (sess / "negative_manifest.json").write_text(
        json.dumps({"schema": "paxini_negative_manifest_v1", "is_bread": False, "episodes": eps}),
        encoding="utf-8",
    )

    # 1. Local WS-C dir: ONLY the 2 GOLD episodes counted; quarantine/rejected & quarantine/review excluded
    b_dir = discover_real_non_bread_recordings([sess], forbidden_holdout_shas=frozenset())
    assert b_dir["n_valid_episodes"] == 2
    assert {r["negative_label"] for r in b_dir["recordings"]} == {"negative|table", "negative|sponge"}
    assert any("quarantine_path_excluded" in r["reason"] for r in b_dir["rejected_files"])

    # 2. Packed WS-C negative zip (negative_manifest.json at zip root): 0 bogus missing_zip_member errors!
    zp = tmp_path / "zips" / "neg_shift.zip"
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w") as zf:
        gold_eps = [e for e in eps if e["qc_status"] == "GOLD"]
        for e in gold_eps:
            zf.write(sess / e["npz_file"], e["npz_file"])
            zf.write(sess / e["meta_file"], e["meta_file"])
        zf.writestr(
            "negative_manifest.json",
            json.dumps({"schema": "paxini_negative_manifest_v1", "is_bread": False, "episodes": gold_eps}),
        )
    b_zip = discover_real_non_bread_recordings([zp.parent], forbidden_holdout_shas=frozenset())
    assert b_zip["n_valid_episodes"] == 2
    assert b_zip["rejected_file_count"] == 0, f"Unexpected zip rejections: {b_zip['rejected_files']}"
    for r in b_zip["recordings"]:
        assert r["source_zip_path"] == str(zp.resolve())
        assert r["source_zip_member"].endswith(".npz")

    # 3. Persisted zip-sourced recordings rebuild cleanly if tensor cache is deleted!
    out = tmp_path / "out_reg"
    reg_p, cache_p = save_persisted_non_bread_registry(b_zip, out / "non_bread_registry.json", out / "non_bread_tensor_cache.npz")
    cache_p.unlink()
    empty_dir = tmp_path / "empty_in"
    empty_dir.mkdir()
    b_rebuilt = discover_real_non_bread_recordings(
        [empty_dir],
        forbidden_holdout_shas=frozenset(),
        existing_registry_path=reg_p,
        existing_tensor_cache_path=cache_p,
    )
    assert b_rebuilt["n_valid_episodes"] == 2
    assert b_rebuilt["persisted_prior_count"] == 2

    # 4. Stale quarantined/rejected record injected into persisted registry is purged on reload!
    reg_json = json.loads(reg_p.read_text(encoding="utf-8"))
    reg_json["recordings"].append({
        "episode_id": "NEG-laptop-sess01-0003",
        "raw_tactile_sha256": hashlib.sha256(b"stale_quarantined_neg").hexdigest(),
        "negative_label": "negative|laptop",
        "qc_status": "REJECTED",
        "training_eligible": False,
        "source_desc": str(sess / "quarantine" / "rejected" / "NEG-laptop-sess01-0003.npz"),
    })
    reg_p.write_text(json.dumps(reg_json, indent=2), encoding="utf-8")
    b_purged = discover_real_non_bread_recordings(
        [empty_dir],
        forbidden_holdout_shas=frozenset(),
        existing_registry_path=reg_p,
        existing_tensor_cache_path=cache_p,
    )
    assert b_purged["n_valid_episodes"] == 2
    assert b_purged["purged_persisted_count"] == 1
    assert all(r["episode_id"] != "NEG-laptop-sess01-0003" for r in b_purged["recordings"])


def test_p1_1_sticky_shaless_reservation_scoped_by_batch(tmp_path: Path):
    """SHA-less reservations must be keyed by (batch_id, episode_id) so a same episode_id in
    another batch neither drops the prior reservation nor corrupts the other batch's assignment.
    """
    hist_sha = hashlib.sha256(b"hist_ep_for_scope_test").hexdigest()
    rp = tmp_path / "rule.json"
    hist_ep = {
        "episode_id": "hist_0000",
        "raw_tactile_sha256": hist_sha,
        "batch_id": "B_SYN_HIST",
        "recorded_utc": "2026-12-29T08:00:00Z",
    }
    nosha = {
        "episode_id": "ep_0001",
        "batch_id": "B_OTHER",
        "recorded_utc": "2027-01-02T08:00:00Z",
    }
    r1 = reserve_prospective_batches(
        [hist_ep, nosha], {hist_sha}, "2027-01-01T00:00:00Z", historical_batch_ids={"B_SYN_HIST"}, existing_rule_path=rp
    )
    write_prospective_reservation_rule(r1, rp)
    assert "B_OTHER::ep_0001" in json.loads(rp.read_text(encoding="utf-8"))["reserved_episode_ids"]

    collide = {
        "episode_id": "ep_0001",
        "raw_tactile_sha256": hist_sha,
        "batch_id": "B_SYN_HIST",
        "recorded_utc": "2026-12-29T08:00:00Z",
    }
    r2 = reserve_prospective_batches(
        [collide], {hist_sha}, "2027-01-01T00:00:00Z", historical_batch_ids={"B_SYN_HIST"}, existing_rule_path=rp
    )
    write_prospective_reservation_rule(r2, rp)
    d = json.loads(rp.read_text(encoding="utf-8"))
    assert "B_OTHER::ep_0001" in d["reserved_episode_ids"]
    hist_asgns = [a for a in d["assignments"] if a.get("raw_tactile_sha256") == hist_sha]
    assert len(hist_asgns) == 1
    assert hist_asgns[0]["assigned_split"] == "historical_locked"


# ---------------------------------------------------------------------------
# Second Repair-Cycle Regression Tests:
#   - run_colab_ablation_ae manifest-claim spoof & post-decode re-hashing
#   - Safe, unsafe, tampered, eval-holdout, and old/unproven Drive feature caches
#   - Missing / corrupt / hash-mismatched protection files on cache-hit path
#   - Forged parent pointing at historical episode reason label accuracy
# ---------------------------------------------------------------------------


def _build_6class_allowed_shift(root: Path, *, name: str = "a_allowed", seed_start: int = 10) -> Path:
    entries = []
    seed = seed_start
    for cls_name in DEFAULT_BAKERY_JOINT_CLASSES:
        prod, fresh = cls_name.split("|", 1)
        for j in range(2):
            entries.append((prod, fresh, f"HIST-{prod[:4]}-{fresh[-5:]}-{j}", "B_HIST_TR", seed))
            seed += 1
    return _write_schema_v2_bakery_shift(root / name, entries)


def test_p1_2_colab_ablation_ae_blocks_manifest_claim_spoof_and_rehashes_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exact ablation spoof regression: a new recording whose padded manifest.json claims a valid
    historical training SHA MUST NOT supply features under that SHA, and direct extraction on a
    forged or holdout .npz MUST abort via assert_training_allowed BEFORE building features.
    """
    import concurrent.futures as cf
    import scripts.run_colab_ablation_ae as ae
    from tests._training_protection_helpers import _scan_sources_for_records

    shifts = tmp_path / "unpacked"
    allowed = _build_6class_allowed_shift(shifts, name="a_allowed", seed_start=10)
    ho_dir = _write_schema_v2_bakery_shift(
        tmp_path / "synth_ho",
        [("croissant", "verified_fresh", "FAKE_HO_AE", "B_HIST_TR", 88888)],
    )
    allowed_rows = _scan_sources_for_records([allowed])
    ho_rows = _scan_sources_for_records([ho_dir])
    victim_sha = allowed_rows[0]["raw_tactile_sha256"]

    prot = build_test_protection_kwargs(
        tmp_path / "prot_ae_spoof",
        [allowed],
        holdout_rows=ho_rows,
        cutoff_utc="2027-01-01T00:00:00Z",
        name_prefix="ae_spoof",
    )

    # Forged shift: NEW content claiming victim_sha, with a huge padded manifest so size-sort puts it first
    forged = _write_schema_v2_bakery_shift(
        shifts / "z_forged",
        [("croissant", "verified_fresh", "JAN2_SPOOF", "B_HIST_TR", 99999)],
    )
    man = json.loads((forged / "manifest.json").read_text(encoding="utf-8"))
    for ep in man["episodes"]:
        ep["raw_tactile_sha256"] = victim_sha
    man["_pad"] = "x" * 200000
    (forged / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    forged_npz = forged / man["episodes"][0]["npz_file"]
    with np.load(forged_npz) as d:
        assert compute_raw_tactile_sha256(d["tactile_taxels"], d["resultant_wrench"]) != victim_sha

    # Avoid spawn overhead in unit test while keeping identical ProcessPoolExecutor mapping logic
    monkeypatch.setattr(ae, "ProcessPoolExecutor", cf.ThreadPoolExecutor)
    seen: list[tuple[str, str]] = []
    orig_extract = ae._extract_single_episode_views

    def _spy(args):
        seen.append((args[0], args[1]))
        return orig_extract(args)

    monkeypatch.setattr(ae, "_extract_single_episode_views", _spy)

    out_root = tmp_path / "ae_out"
    data, manifest = ae.build_or_load_byname_cache(
        out_root=out_root,
        drive_root=tmp_path / "drive",
        unpacked_shifts_dir=shifts,
        force_rerun=False,
        workers=1,
        **prot,
    )
    assert len(data["y"]) == 12
    assert manifest["training_protection"]["verified_from_raw_npz"] is True
    victim_paths = [p for s, p in seen if s == victim_sha]
    assert len(victim_paths) == 1
    assert "a_allowed" in victim_paths[0]
    assert "z_forged" not in victim_paths[0]

    # Direct extractor guard: passing forged .npz claiming victim_sha MUST abort BEFORE building features
    policy = TrainingProtectionPolicy.load(**prot)
    fake_rec = {
        "episode_id": "ep_0001",
        "raw_tactile_sha256": victim_sha,
        "batch_id": "B_HIST_TR",
        "recorded_utc": "2026-12-29T08:00:00Z",
    }
    with pytest.raises(ProspectiveReservationViolationError):
        orig_extract((victim_sha, str(forged_npz), FINGERS_4, 42, fake_rec, policy))

    # Direct extractor guard: passing holdout .npz claiming victim_sha MUST abort with HoldoutLockoutViolationError
    ho_man = json.loads((ho_dir / "manifest.json").read_text(encoding="utf-8"))
    ho_npz = ho_dir / ho_man["episodes"][0]["npz_file"]
    with pytest.raises(HoldoutLockoutViolationError):
        orig_extract((victim_sha, str(ho_npz), FINGERS_4, 42, fake_rec, policy))


def test_p1_2_colab_caches_safe_unsafe_old_tampered_and_missing_corrupt_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression suite for BOTH run_colab_ablation_ae.py and run_colab_gen6_pipeline.py caches:
      - Safe attested cache reloads cleanly (even after raw shifts are removed).
      - Missing, corrupt, wrong-schema, or hash-mismatched protection files ABORT even on cache hits.
      - Unsafe caches (holdout, independent_val, embargo, quarantined, prospective, newly reserved,
        eval-holdout, or tampered feature arrays) ABORT fail-closed.
      - Old/unproven caches (legacy v1 without training_protection attestation, orphaned .npz,
        stale ws_b_split_sha256, or looser cutoff) ABORT fail-closed and are NEVER silently used,
        while force_rerun=True rebuilds cleanly through the verified loader.
      - Direct verify_feature_cache verifies cached evaluation episodes are never holdout.
    """
    import concurrent.futures as cf
    import shutil
    import scripts.run_colab_ablation_ae as ae
    import scripts.run_colab_gen6_pipeline as gen6
    from paxini_grip.training_protection import (
        TrainingProtectionError,
        compute_feature_cache_content_sha256,
    )
    from tests._training_protection_helpers import _scan_sources_for_records

    # Ensure neither Colab script exposes any protection-disable switch
    for script_p in (REPO_ROOT / "scripts" / "run_colab_ablation_ae.py", REPO_ROOT / "scripts" / "run_colab_gen6_pipeline.py"):
        src = script_p.read_text(encoding="utf-8")
        for forbidden in ("DISABLE_PROTECTION", "SKIP_PROTECTION", "--disable-protection", "--no-guard"):
            assert forbidden not in src

    # Ensure unused select_protected_tacnet_v2_metadata was removed from train_tacnet_v2.py
    import scripts.train_tacnet_v2 as tv2
    assert not hasattr(tv2, "select_protected_tacnet_v2_metadata")

    shifts = tmp_path / "unpacked"
    allowed = _build_6class_allowed_shift(shifts, name="a_allowed", seed_start=10)
    ho_dir = _write_schema_v2_bakery_shift(
        tmp_path / "synth_ho", [("croissant", "verified_fresh", "HO_1", "B_HIST_TR", 6001)]
    )
    val_dir = _write_schema_v2_bakery_shift(
        tmp_path / "synth_val", [("croissant", "verified_fresh", "VAL_1", "B_HIST_TR", 6002)]
    )
    emb_dir = _write_schema_v2_bakery_shift(
        tmp_path / "synth_emb", [("croissant", "verified_fresh", "EMB_1", "B_HIST_TR", 6003)]
    )
    quar_dir = _write_schema_v2_bakery_shift(
        tmp_path / "synth_quar", [("croissant", "verified_fresh", "QUAR_1", "B_HIST_TR", 6004)]
    )

    ho_rows = _scan_sources_for_records([ho_dir])
    val_rows = _scan_sources_for_records([val_dir])
    emb_rows = _scan_sources_for_records([emb_dir])
    quar_rows = _scan_sources_for_records([quar_dir])
    allowed_rows = _scan_sources_for_records([allowed])

    prot = build_test_protection_kwargs(
        tmp_path / "prot_cache",
        [allowed],
        holdout_rows=ho_rows,
        val_rows=val_rows,
        embargo_rows=emb_rows,
        quarantined_rows=quar_rows,
        cutoff_utc="2027-01-01T00:00:00Z",
        name_prefix="cache",
    )

    # Pack allowed shift zip for gen6 snapshot override
    gen6_snap = tmp_path / "gen6_snap"
    pack_shift_archive(allowed, gen6_snap / "shifts" / "allowed.zip", worker_id="w1", shift_id="s1")

    monkeypatch.setattr(ae, "ProcessPoolExecutor", cf.ThreadPoolExecutor)

    # 1. Build SAFE attested caches for BOTH ablation_ae and gen6_pipeline
    ae_out = tmp_path / "ae_out"
    ae_data_built, ae_man_built = ae.build_or_load_byname_cache(
        out_root=ae_out,
        drive_root=tmp_path / "ae_drive",
        unpacked_shifts_dir=shifts,
        force_rerun=False,
        workers=1,
        **prot,
    )
    assert len(ae_data_built["y"]) == 12
    assert ae_man_built["training_protection"]["verified_from_raw_npz"] is True

    gen6_drive = tmp_path / "gen6_drive"
    g6_data_built, g6_man_built, _, g6_rev, _ = gen6.load_or_build_gen6_feature_cache(
        drive_root=gen6_drive,
        hf_snapshot_override=gen6_snap,
        force_rerun=False,
        **prot,
    )
    assert len(g6_data_built["y"]) == 12
    assert g6_man_built["training_protection"]["verified_from_raw_npz"] is True

    ae_cache_npz = ae_out / f"features_byname_{ae.REV_SHORT}_v1.npz"
    ae_man_json = ae_out / f"manifest_byname_{ae.REV_SHORT}_v1.json"
    g6_cache_npz = gen6_drive / "feature_cache" / f"features_{g6_rev}_v1.npz"
    g6_man_json = gen6_drive / "manifests" / f"manifest_{g6_rev}_v1.json"

    # 2. Safe caches reload cleanly WITHOUT needing raw shifts (proves safe shortcut works!)
    ae_data_cached, _ = ae.build_or_load_byname_cache(
        out_root=ae_out,
        drive_root=tmp_path / "empty_drive",
        unpacked_shifts_dir=tmp_path / "missing_shifts",
        force_rerun=False,
        workers=1,
        **prot,
    )
    assert len(ae_data_cached["y"]) == 12

    g6_data_cached, _, _, _, _ = gen6.load_or_build_gen6_feature_cache(
        drive_root=gen6_drive,
        hf_snapshot_override=tmp_path / "missing_snap",
        force_rerun=False,
        **prot,
    )
    assert len(g6_data_cached["y"]) == 12

    # 3. Missing / corrupt / wrong-schema / tampered protection files ABORT even when SAFE cache exists!
    tampered_split = tmp_path / "tampered_split.json"
    tampered_split.write_text(prot["ws_b_split_path"].read_text(encoding="utf-8") + " ", encoding="utf-8")
    corrupt_rule = tmp_path / "corrupt_rule.json"
    corrupt_rule.write_text("{bad json", encoding="utf-8")
    wrong_rule = tmp_path / "wrong_rule.json"
    wrong_rule.write_text(json.dumps({"schema": "wrong_v99"}), encoding="utf-8")

    for sp_p, rl_p in (
        (tmp_path / "missing_split.json", prot["prospective_rule_path"]),
        (prot["ws_b_split_path"], tmp_path / "missing_rule.json"),
        (tampered_split, prot["prospective_rule_path"]),
        (prot["ws_b_split_path"], corrupt_rule),
        (prot["ws_b_split_path"], wrong_rule),
    ):
        with pytest.raises(ProtectionConfigError):
            ae.build_or_load_byname_cache(
                out_root=ae_out,
                drive_root=tmp_path / "empty_drive",
                unpacked_shifts_dir=tmp_path / "missing_shifts",
                force_rerun=False,
                workers=1,
                ws_b_split_path=sp_p,
                prospective_rule_path=rl_p,
            )
        with pytest.raises(ProtectionConfigError):
            gen6.load_or_build_gen6_feature_cache(
                drive_root=gen6_drive,
                hf_snapshot_override=tmp_path / "missing_snap",
                force_rerun=False,
                ws_b_split_path=sp_p,
                prospective_rule_path=rl_p,
            )

    # Helper to clone a safe cache into an isolated dir and mutate arrays / manifest
    def _clone_and_mutate(
        tag: str,
        *,
        mutate_arrays=None,
        mutate_manifest=None,
        recompute_digest: bool = False,
        drop_manifest: bool = False,
    ):
        ae_d = tmp_path / f"ae_{tag}"
        ae_d.mkdir(parents=True, exist_ok=True)
        g6_d = tmp_path / f"g6_{tag}"
        (g6_d / "feature_cache").mkdir(parents=True, exist_ok=True)
        (g6_d / "manifests").mkdir(parents=True, exist_ok=True)

        for src_npz, src_man, dst_npz, dst_man in (
            (ae_cache_npz, ae_man_json, ae_d / ae_cache_npz.name, ae_d / ae_man_json.name),
            (g6_cache_npz, g6_man_json, g6_d / "feature_cache" / g6_cache_npz.name, g6_d / "manifests" / g6_man_json.name),
        ):
            with np.load(src_npz, allow_pickle=True) as cd:
                arrs = {k: cd[k].copy() for k in cd.files}
            man = json.loads(src_man.read_text(encoding="utf-8"))
            if mutate_arrays is not None:
                mutate_arrays(arrs)
            if recompute_digest and isinstance(man.get("training_protection"), dict):
                shas_l = [str(x).strip().lower() for x in arrs["ep_shas"].tolist()]
                man["training_protection"]["ep_shas_sha256"] = hashlib.sha256(",".join(sorted(shas_l)).encode("utf-8")).hexdigest()
                man["training_protection"]["cache_content_sha256"] = compute_feature_cache_content_sha256(arrs)
            if mutate_manifest is not None:
                mutate_manifest(man)
            np.savez_compressed(dst_npz, **arrs)
            if not drop_manifest:
                dst_man.write_text(json.dumps(man, indent=2), encoding="utf-8")
        return ae_d, g6_d

    def _assert_both_abort(ae_d: Path, g6_d: Path, exc_cls, *, custom_prot=None):
        p_kw = custom_prot or prot
        with pytest.raises(exc_cls):
            ae.build_or_load_byname_cache(
                out_root=ae_d,
                drive_root=tmp_path / "empty_drive",
                unpacked_shifts_dir=tmp_path / "missing_shifts",
                force_rerun=False,
                workers=1,
                **p_kw,
            )
        with pytest.raises(exc_cls):
            gen6.load_or_build_gen6_feature_cache(
                drive_root=g6_d,
                hf_snapshot_override=tmp_path / "missing_snap",
                force_rerun=False,
                **p_kw,
            )

    # 4. UNSAFE caches: holdout (train & eval), active-contact holdout, val, embargo, quarantined,
    #    prospective/unknown SHA, post-cutoff timestamp, newly reserved SHA, tampered feature array
    # 4a. Holdout SHA in cached training episodes
    def _inject_ho(a):
        a["ep_shas"][0] = ho_rows[0]["raw_tactile_sha256"]
    _assert_both_abort(*_clone_and_mutate("ho_train", mutate_arrays=_inject_ho, recompute_digest=True), HoldoutLockoutViolationError)

    # 4b. Holdout SHA marked as role="eval" (cached evaluation episode is holdout!)
    def _inject_ho_eval(a):
        a["ep_shas"][0] = ho_rows[0]["raw_tactile_sha256"]
        a["episode_roles"][0] = "eval"
    _assert_both_abort(*_clone_and_mutate("ho_eval", mutate_arrays=_inject_ho_eval, recompute_digest=True), HoldoutLockoutViolationError)

    # 4c. Holdout match via active_contact_shas even with a train raw SHA
    def _inject_ho_active(a):
        a["active_contact_shas"][0] = ho_rows[0]["active_contact_tactile_sha256"]
    _assert_both_abort(*_clone_and_mutate("ho_active", mutate_arrays=_inject_ho_active, recompute_digest=True), HoldoutLockoutViolationError)

    # 4d. Protected WS-B non-train buckets (independent_val, embargo_buffer, quarantined)
    for btag, brow in (("val", val_rows[0]), ("emb", emb_rows[0]), ("quar", quar_rows[0])):
        def _inj_bucket(a, sha=brow["raw_tactile_sha256"]):
            a["ep_shas"][0] = sha
        _assert_both_abort(*_clone_and_mutate(f"bucket_{btag}", mutate_arrays=_inj_bucket, recompute_digest=True), ProtectedBucketViolationError)

    # 4e. Unknown / prospective SHA
    def _inject_prosp_sha(a):
        a["ep_shas"][0] = hashlib.sha256(b"brand_new_jan2_cached").hexdigest()
    _assert_both_abort(*_clone_and_mutate("prosp_sha", mutate_arrays=_inject_prosp_sha, recompute_digest=True), ProspectiveReservationViolationError)

    # 4f. Post-cutoff recorded_utc in cached training episode
    def _inject_post_cutoff(a):
        a["recorded_utcs"][0] = "2027-01-02T09:00:00Z"
    _assert_both_abort(*_clone_and_mutate("post_cutoff", mutate_arrays=_inject_post_cutoff, recompute_digest=True), ProspectiveReservationViolationError)

    # 4g. Tampered feature array (valid SHAs, valid manifest, but Xp_4f modified after attestation!)
    def _tamper_features(a):
        a["Xp_4f"][0, 0] += 123.45
    _assert_both_abort(*_clone_and_mutate("tampered_xp", mutate_arrays=_tamper_features, recompute_digest=False), TrainingProtectionError)

    # 4h. Non-holdout eval episode inside a training-only cache -> ABORT
    def _inject_eval_val(a):
        a["ep_shas"][0] = val_rows[0]["raw_tactile_sha256"]
        a["active_contact_shas"][0] = val_rows[0]["active_contact_tactile_sha256"]
        a["episode_roles"][0] = "eval"
    _assert_both_abort(*_clone_and_mutate("eval_in_train_only", mutate_arrays=_inject_eval_val, recompute_digest=True), TrainingProtectionError)

    # 4i. Safe cache becomes UNSAFE when a previously allowed episode is newly added to an additive prospective rule!
    import paxini_grip.training_protection as tp
    tighter_rule = tmp_path / "tighter_prosp_rule.json"
    tighter_rule.write_text(
        json.dumps({
            "schema": PROSPECTIVE_RULE_SCHEMA,
            "prospective_split_name": PROSPECTIVE_SPLIT_NAME,
            "train_eligible_prospective_count": 0,
            "cutoff_utc": "2027-01-01T00:00:00Z",
            "historical_manifest_p6_sha256": tp.CANONICAL_EXPECTED_WS_B_SHA256,
            "reserved_raw_tactile_shas": [allowed_rows[0]["raw_tactile_sha256"]],
            "prospective_groups": {},
            "assignments": [],
        }),
        encoding="utf-8",
    )
    _assert_both_abort(
        ae_out,
        gen6_drive,
        ProspectiveReservationViolationError,
        custom_prot={"ws_b_split_path": prot["ws_b_split_path"], "prospective_rule_path": tighter_rule},
    )

    # 5. OLD / UNPROVEN caches (contain ONLY allowed train SHAs, but cannot prove safety -> MUST ABORT!)
    # 5a. Legacy v1 cache (no training_protection block, no provenance arrays)
    def _strip_to_legacy_arrays(a):
        for k in ("active_contact_shas", "batch_ids", "recorded_utcs", "episode_ids", "episode_roles"):
            a.pop(k, None)

    def _strip_to_legacy_manifest(m):
        m.pop("training_protection", None)

    old_ae_d, old_g6_d = _clone_and_mutate(
        "old_legacy_v1",
        mutate_arrays=_strip_to_legacy_arrays,
        mutate_manifest=_strip_to_legacy_manifest,
    )
    _assert_both_abort(old_ae_d, old_g6_d, TrainingProtectionError)

    # 5b. Orphaned cache .npz without manifest JSON
    _assert_both_abort(*_clone_and_mutate("orphan_no_manifest", drop_manifest=True), TrainingProtectionError)

    # 5c. Stale ws_b_split_sha256 in manifest
    def _stale_split_sha(m):
        m["training_protection"]["ws_b_split_sha256"] = "0" * 64
    _assert_both_abort(*_clone_and_mutate("stale_split_sha", mutate_manifest=_stale_split_sha), TrainingProtectionError)

    # 5d. Looser cutoff_utc in manifest than active policy
    def _looser_cutoff(m):
        m["training_protection"]["cutoff_utc"] = "2027-01-05T00:00:00Z"
    _assert_both_abort(*_clone_and_mutate("looser_cutoff", mutate_manifest=_looser_cutoff), TrainingProtectionError)

    # 5e. Rebuilding an old cache with force_rerun=True replaces it with a verified safe cache!
    rebuilt_ae, rebuilt_ae_man = ae.build_or_load_byname_cache(
        out_root=old_ae_d,
        drive_root=tmp_path / "ae_drive",
        unpacked_shifts_dir=shifts,
        force_rerun=True,
        workers=1,
        **prot,
    )
    assert len(rebuilt_ae["y"]) == 12
    assert rebuilt_ae_man["training_protection"]["verified_from_raw_npz"] is True

    rebuilt_g6, rebuilt_g6_man, _, _, _ = gen6.load_or_build_gen6_feature_cache(
        drive_root=old_g6_d,
        hf_snapshot_override=gen6_snap,
        force_rerun=True,
        **prot,
    )
    assert len(rebuilt_g6["y"]) == 12
    assert rebuilt_g6_man["training_protection"]["verified_from_raw_npz"] is True

    # 6. Direct verify_feature_cache with allow_eval_episodes=True:
    #    - Non-holdout eval episode (independent_val) PASSES
    #    - Holdout eval episode ABORTS with HoldoutLockoutViolationError
    policy = TrainingProtectionPolicy.load(**prot)
    eval_ok_ae, _ = _clone_and_mutate("eval_ok", mutate_arrays=_inject_eval_val, recompute_digest=True)
    with np.load(eval_ok_ae / ae_cache_npz.name, allow_pickle=True) as cd:
        eval_ok_arrs = {k: cd[k] for k in cd.files}
    eval_ok_man = json.loads((eval_ok_ae / ae_man_json.name).read_text(encoding="utf-8"))
    v_ok = policy.verify_feature_cache(eval_ok_arrs, eval_ok_man, context="test.eval_ok", allow_eval_episodes=True)
    assert v_ok["train_episode_count"] == 11
    assert v_ok["eval_episode_count"] == 1

    # Passing a holdout SHA via eval_ep_shas also aborts with HoldoutLockoutViolationError
    with pytest.raises(HoldoutLockoutViolationError):
        policy.verify_feature_cache(
            eval_ok_arrs,
            eval_ok_man,
            context="test.eval_arg_ho",
            eval_ep_shas=[ho_rows[0]["raw_tactile_sha256"]],
            allow_eval_episodes=True,
        )

    # Clean up raw shifts and verify the rebuilt caches STILL reload cleanly!
    shutil.rmtree(shifts)
    shutil.rmtree(gen6_snap)
    reloaded_ae, _ = ae.build_or_load_byname_cache(
        out_root=old_ae_d,
        drive_root=tmp_path / "empty_drive",
        unpacked_shifts_dir=shifts,
        force_rerun=False,
        workers=1,
        **prot,
    )
    assert len(reloaded_ae["y"]) == 12
    reloaded_g6, _, _, _, _ = gen6.load_or_build_gen6_feature_cache(
        drive_root=old_g6_d,
        hf_snapshot_override=gen6_snap,
        force_rerun=False,
        **prot,
    )
    assert len(reloaded_g6["y"]) == 12


def test_p1_1_forged_parent_pointing_at_historical_episode_not_mislabeled_reserved_parent(tmp_path: Path):
    """A forged new episode whose parent_raw_tactile_sha256 points at a non-reserved historical
    episode MUST be reserved as sha_absent_from_historical_manifest WITHOUT falsely receiving
    derivative_of_reserved_parent, even if its parent_episode_id collides with a reserved
    episode's episode_id in the same batch.
    """
    hist_sha = hashlib.sha256(b"hist_parent_for_label_test").hexdigest()
    forged_sha = hashlib.sha256(b"forged_child_claiming_hist_parent").hexdigest()
    hist_batch = "B_HIST_LABEL"

    hist_ep = {
        "episode_id": "ep_0001",
        "raw_tactile_sha256": hist_sha,
        "batch_id": hist_batch,
        "recorded_utc": "2026-12-29T08:00:00Z",
    }
    forged_child = {
        "episode_id": "ep_0001",
        "raw_tactile_sha256": forged_sha,
        "parent_raw_tactile_sha256": hist_sha,
        "parent_episode_id": "ep_0001",
        "batch_id": hist_batch,
        "recorded_utc": "2026-12-29T08:00:00Z",
    }
    rp = tmp_path / "rule_label.json"
    r1 = reserve_prospective_batches(
        [hist_ep, forged_child],
        historical_manifest_shas={hist_sha},
        cutoff_utc="2027-01-01T00:00:00Z",
        historical_batch_ids={hist_batch},
    )
    write_prospective_reservation_rule(r1, rp)
    by_sha1 = {a["raw_tactile_sha256"]: a for a in r1["assignments"]}
    assert by_sha1[hist_sha]["assigned_split"] == "historical_locked"
    assert by_sha1[forged_sha]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "sha_absent_from_historical_manifest" in by_sha1[forged_sha]["reasons"]
    assert "derivative_of_reserved_parent" not in by_sha1[forged_sha]["reasons"]

    # Sticky rerun also must NOT falsely tag forged_child with derivative_of_reserved_parent
    r2 = reserve_prospective_batches(
        [hist_ep, forged_child],
        historical_manifest_shas={hist_sha},
        cutoff_utc="2027-01-01T00:00:00Z",
        historical_batch_ids={hist_batch},
        existing_rule_path=rp,
    )
    by_sha2 = {a["raw_tactile_sha256"]: a for a in r2["assignments"]}
    assert by_sha2[hist_sha]["assigned_split"] == "historical_locked"
    assert by_sha2[forged_sha]["assigned_split"] == PROSPECTIVE_SPLIT_NAME
    assert "derivative_of_reserved_parent" not in by_sha2[forged_sha]["reasons"]



