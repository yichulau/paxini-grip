"""Unit tests for WS-B2/B3/B4 dataset integrity, leakage quarantine, confounding baselines, and Gen 5 eval."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import pytest

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.dataset_integrity import (
    UNKNOWN,
    _cramers_v_and_nmi,
    _extract_resting_baseline_features,
    _slice_index_middle,
    _slice_top2_peak_fz,
    _verify_partition_disjointness,
    build_evaluation_protocols_a_to_i,
    build_provenance_and_correction_manifest,
    evaluate_frozen_tacnet_v2_on_tensors,
    render_protocols_a_to_i_markdown,
    render_ws_b2_markdown,
    render_ws_b3_markdown,
    run_confounding_bias_audit,
    run_leakage_and_partition_audit,
)
from paxini_grip.tacnet_v2 import TacNetV2


def _make_synth_arrays(seed: int, n_fingers: int = 4, peak_fz: float = 3.0, base_offset: float = 0.2):
    rng = np.random.default_rng(seed)
    t_len = 40
    ts = np.linspace(0.0, t_len / 91.0, t_len, dtype=np.float64)
    profile = np.exp(-0.5 * ((np.linspace(-2.5, 2.5, t_len)) ** 2)).astype(np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.float32)
    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    for fi in range(n_fingers):
        f_scale = peak_fz * (0.8 + 0.1 * fi)
        fz_t = base_offset + f_scale * profile
        wr[:, fi, 2] = fz_t
        wr[:, fi, 0] = 0.15 * fz_t
        wr[:, fi, 1] = -0.10 * fz_t
        tax[:, fi, :20, 2] = (fz_t[:, None] / 20.0) * (1.0 + 0.05 * rng.standard_normal((t_len, 20))).astype(np.float32)
        met[:, fi, 0] = 40.0 * profile
        met[:, fi, 1] = 15.0 * profile
        met[:, fi, 2] = 0.2 * fz_t
    return ts, tax, wr, met


def _make_gold_episode(
    *,
    idx: int,
    product: str,
    freshness: str,
    batch_id: str,
    cal_id: str,
    device_id: str,
    date_dir: str,
    recorded_at_utc: str,
    specimen_id: str,
    finger_names: list[str],
    base_offset: float = 0.2,
    peak_fz: float = 3.0,
) -> dict:
    ts, tax, wr, met = _make_synth_arrays(idx + 100, n_fingers=len(finger_names), peak_fz=peak_fz, base_offset=base_offset)
    ep = extract_episode_tensors(ts, tax, wr, met, finger_names=finger_names)
    resting = _extract_resting_baseline_features(tax, wr, finger_names)
    sha = hashlib.sha256(f"raw:{idx}:{specimen_id}:{device_id}:{recorded_at_utc}".encode()).hexdigest()
    asha = hashlib.sha256(f"act:{sha}".encode()).hexdigest()
    return {
        "raw_tactile_sha256": sha,
        "active_contact_tactile_sha256": asha,
        "episode_id": f"ep_{idx:04d}",
        "physical_specimen_id": specimen_id,
        "joint_class": f"{product}|{freshness}",
        "product_identity": product,
        "freshness": freshness,
        "batch_id": batch_id,
        "calibration_id": cal_id,
        "session_id": f"{date_dir.replace('-', '')}_{device_id}",
        "device_id": device_id,
        "first_date_dir": date_dir,
        "recorded_at_utc": recorded_at_utc,
        "recorded_ts": float(idx * 5),
        "n_fingers": len(finger_names),
        "finger_names": list(finger_names),
        "is_post_gen5_cutoff": date_dir >= "2026-12-31",
        "ts": ts,
        "tax": tax,
        "wr": wr,
        "met": met,
        "ep_native": ep,
        "resting": resting,
    }


def test_cramers_v_and_nmi_bounds():
    perfect = _cramers_v_and_nmi(["a", "a", "b", "b"], ["x", "x", "y", "y"])
    assert perfect["cramers_v"] == 1.0
    assert perfect["nmi"] == 1.0
    assert perfect["conditional_purity"] == 1.0

    indep = _cramers_v_and_nmi(["a", "a", "b", "b"], ["x", "y", "x", "y"])
    assert indep["cramers_v"] == 0.0
    assert indep["nmi"] == 0.0
    assert indep["conditional_purity"] == 0.5


def test_ws_b2_quarantine_and_zero_leakage_partitions_and_ws_b3():
    f4 = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    f3 = ["Index-Tip", "Middle-Tip", "Little-Tip"]
    eps = []
    idx = 0

    # Two 2-batch classes (croissant fresh & stale) -> 15 in R1 (Dec 29) + 15 in R2 (Dec 30) each
    for prod, fr, base, pk in [
        ("croissant", "verified_fresh", 0.1, 2.5),
        ("croissant", "verified_stale", 0.6, 4.5),
    ]:
        tag = "CROIS-FRESH" if fr == "verified_fresh" else "CROIS-STALE"
        for i in range(15):
            # Intentionally create one same-device duplicate specimen_id at i=1
            sid = f"B20261229-LAPTOPV2-{tag}-R1-S{1 if i == 1 else i + 1:04d}"
            eps.append(
                _make_gold_episode(
                    idx=idx,
                    product=prod,
                    freshness=fr,
                    batch_id=f"B20261229-LAPTOPV2-{tag}-R1",
                    cal_id=f"cal_r1_{tag}",
                    device_id="glove_win_02",
                    date_dir="2026-12-29",
                    recorded_at_utc=f"2026-12-29T06:{i:02d}:00+00:00",
                    specimen_id=sid,
                    finger_names=f4,
                    base_offset=base,
                    peak_fz=pk,
                )
            )
            idx += 1
        for i in range(15):
            eps.append(
                _make_gold_episode(
                    idx=idx,
                    product=prod,
                    freshness=fr,
                    batch_id=f"B20261229-LAPTOPV2-{tag}-R2",
                    cal_id=f"cal_r2_{tag}",
                    device_id="glove_win_02",
                    date_dir="2026-12-30",
                    recorded_at_utc=f"2026-12-30T06:{i:02d}:00+00:00",
                    specimen_id=f"B20261229-LAPTOPV2-{tag}-R2-S{i + 1:04d}",
                    finger_names=f4,
                    base_offset=base + 0.05,
                    peak_fz=pk,
                )
            )
            idx += 1

    # One single-batch class (white_sandwich_bread|verified_fresh) -> 16 eps
    for i in range(16):
        eps.append(
            _make_gold_episode(
                idx=idx,
                product="white_sandwich_bread",
                freshness="verified_fresh",
                batch_id="B20261229-LAPTOPV2-WHITE-FRESH-R1",
                cal_id="cal_white_fresh",
                device_id="glove_win_02",
                date_dir="2026-12-30",
                recorded_at_utc=f"2026-12-30T04:{i:02d}:00+00:00",
                specimen_id=f"B20261229-LAPTOPV2-WHITE-FRESH-R1-S{i + 1:04d}",
                finger_names=f4,
                base_offset=0.35,
                peak_fz=3.2,
            )
        )
        idx += 1

    # Quarantined Dec 28 cross-device colliding specimen IDs (2 devices x 3 specimens = 6 eps)
    for dev in ("glove_win_01", "glove_win_02"):
        for i in range(3):
            eps.append(
                _make_gold_episode(
                    idx=idx,
                    product="soft_bun",
                    freshness="verified_fresh",
                    batch_id="B20261228-SOFT-FRESH",
                    cal_id=f"cal_dec28_{dev}",
                    device_id=dev,
                    date_dir="2026-12-28",
                    recorded_at_utc=f"2026-12-28T05:{i:02d}:00+00:00",
                    specimen_id=f"B20261228-SOFT-FRESH-S{i + 1:04d}",
                    finger_names=["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
                    base_offset=0.5,
                    peak_fz=2.0,
                )
            )
            idx += 1

    # Quarantined 3F white_stale episodes (4 eps) + 1 colliding 4F episode sharing S0001 with 3F!
    for i in range(4):
        eps.append(
            _make_gold_episode(
                idx=idx,
                product="white_sandwich_bread",
                freshness="verified_stale",
                batch_id="B20261229-LAPTOPV2-WHITE-STALE-R1",
                cal_id="cal_3f",
                device_id="glove_win_02",
                date_dir="2026-12-29",
                recorded_at_utc=f"2026-12-29T05:{i:02d}:00+00:00",
                specimen_id=f"B20261229-LAPTOPV2-WHITE-STALE-R1-S{i + 1:04d}",
                finger_names=f3,
                base_offset=0.4,
                peak_fz=5.0,
            )
        )
        idx += 1
    # Colliding 4F episode sharing physical_specimen_id S0001 with the 3F recording above (mimics S0079/S0080)
    eps.append(
        _make_gold_episode(
            idx=idx,
            product="white_sandwich_bread",
            freshness="verified_stale",
            batch_id="B20261229-LAPTOPV2-WHITE-STALE-R1",
            cal_id="cal_4f_after_3f",
            device_id="glove_win_02",
            date_dir="2026-12-29",
            recorded_at_utc="2026-12-29T05:31:00+00:00",
            specimen_id="B20261229-LAPTOPV2-WHITE-STALE-R1-S0001",
            finger_names=f4,
            base_offset=0.4,
            peak_fz=3.5,
        )
    )
    idx += 1

    # Mark one clean 4F episode as legacy null raw_top_freshness (mimics ep_0799)
    eps[0]["raw_top_freshness"] = None

    r2 = run_leakage_and_partition_audit(eps, hf_revision="testrev123", embargo_count=2)
    assert r2["specimen_id_audit"]["cross_device_colliding_specimen_ids"] == 3
    assert r2["specimen_id_audit"]["same_device_duplicate_specimen_ids"] == 3
    m6 = r2["manifests"]["conservative_6class"]
    m4 = r2["manifests"]["strict_batch_disjoint_4class"]
    assert m6["summary_counts"]["quarantined_dec28_disputed"] == 6
    # 4 native 3F + 1 colliding 4F sharing S0001 = 5 atomically co-quarantined!
    assert m6["summary_counts"]["quarantined_3f_hardware_confound"] == 5
    assert m6["disjointness_verification"]["zero_leakage_verified"] is True
    assert set(m6["disjointness_verification"]["checked_buckets"]) == {
        "train",
        "independent_val",
        "untouched_final_holdout",
        "embargo_buffer",
        "quarantined_dec28_disputed",
        "quarantined_3f_hardware_confound",
    }
    assert m6["disjointness_verification"]["overlaps"]["physical_specimen_id"] == 0
    assert m6["disjointness_verification"]["strict_classes_train_vs_eval_batch_overlap"] == 0
    assert m6["disjointness_verification"]["strict_classes_train_vs_eval_calibration_overlap"] == 0
    assert m4["disjointness_verification"]["zero_leakage_verified"] is True
    assert "quarantined" in render_ws_b2_markdown(r2).lower()

    # Verify _verify_partition_disjointness catches leakage between train and quarantined_3f_hardware_confound!
    bad_splits = {k: list(v) for k, v in m6["splits"].items()}
    bad_splits["train"] = bad_splits["train"] + [
        {
            **bad_splits["quarantined_3f_hardware_confound"][0],
            "raw_tactile_sha256": "ff" * 32,
            "active_contact_tactile_sha256": "ee" * 32,
        }
    ]
    with pytest.raises(AssertionError, match="physical_specimen_id"):
        _verify_partition_disjointness(bad_splits)

    # Run WS-B3 confounding baselines on the synthetic pool
    zips_meta = {
        "shifts/2026-12-28/z1.zip": {"date_dir": "2026-12-28", "shift_meta": {"worker_id": "glove_win_01"}},
        "shifts/2026-12-29/z2.zip": {"date_dir": "2026-12-29", "shift_meta": {"worker_id": "glove_win_02"}},
        "shifts/2026-12-30/z3.zip": {"date_dir": "2026-12-30", "shift_meta": {"worker_id": "glove_win_02"}},
    }
    r3 = run_confounding_bias_audit(eps, zips_meta, m6, m4, hf_revision="testrev123")
    assert r3["device_concentration"]["glove_win_02_share_dec29_31_shifts_pct"] == 100.0
    assert "resting_baseline_wrench_12" in r3["shortcut_and_physics_baselines"]
    assert "metadata_calibration_id_only" in r3["shortcut_and_physics_baselines"]
    assert "Confounding" in render_ws_b3_markdown(r3)

    # Provenance Categories A-E & Non-Destructive Correction Manifest
    corr = build_provenance_and_correction_manifest(
        eps, m6, hf_revision="testrev123", legacy_format_gold_shas=[eps[0]["raw_tactile_sha256"]]
    )
    assert corr["non_destructive_guarantees"]["non_destructive"] is True
    assert corr["non_destructive_guarantees"]["raw_files_deleted"] == 0
    assert corr["non_destructive_guarantees"]["raw_labels_overwritten"] == 0
    csum = corr["category_summary"]
    assert sum(csum[k]["count"] for k in ("A", "B", "C", "D", "E")) == len(eps)
    assert csum["E"]["count"] == 6
    assert csum["D"]["count"] == 5  # 4 native 3F + 1 colliding 4F sharing S0001
    assert csum["C"]["count"] == 4  # 2 clean-4F duplicate specimen_ids x 2 episodes each
    assert csum["B"]["count"] == 16  # single-batch white_sandwich_bread|verified_fresh
    assert csum["A"]["count"] == 56  # remaining multi-batch clean 4F
    assert all(rec["raw_label_overwritten"] is False for rec in corr["records"])
    # Colliding 3F+4F S0001 entries share ONE single atomic_group_id and ONE bucket
    s0001_recs = [rec for rec in corr["records"] if rec["physical_specimen_id"] == "B20261229-LAPTOPV2-WHITE-STALE-R1-S0001"]
    assert len(s0001_recs) == 2
    assert len({rec["atomic_group_id"] for rec in s0001_recs}) == 1
    assert len({rec["partition_6class_split"] for rec in s0001_recs}) == 1
    assert {rec["provenance_category"] for rec in s0001_recs} == {"D"}
    # Legacy null raw_top_freshness flag is recorded transparently
    ep0_rec = next(rec for rec in corr["records"] if rec["raw_tactile_sha256"] == eps[0]["raw_tactile_sha256"])
    assert ep0_rec["raw_freshness_was_null"] is True
    assert "freshness_derived_from" in ep0_rec

    # Evaluation Protocols A-I Matrix (Sim-2F vs Real-2F strictly separated; unsupported = UNKNOWN)
    fake_b1 = {"entities": {"all_shift_recordings": {"operator_id_equals_device_id_count": 100, "recording_count": 100}}}
    fake_b4 = {
        "frozen_model": {"sha256": "deadbeef" * 8},
        "shipped_meta_claimed_cv_metrics": {
            "marginal_3sku_acc": 0.80,
            "marginal_blind_freshness_acc": 0.84,
            "sku_conditioned_freshness_acc": 0.89,
            "joint_6class_acc": 0.74,
            "joint_6class_macro_f1": 0.73,
            "unseen_2f_metrics": {"joint_6class_acc": 0.69},
        },
        "native_4f": {
            "post_cutoff_4f_unseen": {
                "n_episodes": 200,
                "class_support": {"soft_bun|verified_fresh": 200},
                "bread_identity_acc": 0.37,
                "blind_freshness_acc": 0.675,
                "known_sku_freshness_acc": 0.735,
                "joint_acc": 0.335,
                "joint_macro_f1": UNKNOWN,
                "ood_flag_rate_pct": 11.5,
            },
            "pre_cutoff_4f_insample": {"joint_acc": 1.0},
        },
        "simulated_2f_index_middle": {
            "post_cutoff_sim2f_index_middle_unseen": {
                "n_episodes": 200,
                "bread_identity_acc": 0.425,
                "blind_freshness_acc": 0.57,
                "known_sku_freshness_acc": 0.69,
                "joint_acc": 0.325,
                "joint_macro_f1": UNKNOWN,
                "ood_flag_rate_pct": 13.5,
            },
            "pre_cutoff_sim2f_index_middle_insample": {"n_episodes": 1905, "joint_acc": 0.8593, "joint_macro_f1": 0.8512},
        },
        "simulated_2f_top2_force": {
            "post_cutoff_sim2f_top2_force_unseen": {
                "n_episodes": 200,
                "bread_identity_acc": 0.38,
                "blind_freshness_acc": 0.665,
                "known_sku_freshness_acc": 0.695,
                "joint_acc": 0.335,
                "joint_macro_f1": UNKNOWN,
                "ood_flag_rate_pct": 8.0,
            }
        },
        "real_2f_factory_bakery_6class": {
            "n_episodes": 0,
            "bread_identity_acc": UNKNOWN,
            "blind_freshness_acc": UNKNOWN,
            "known_sku_freshness_acc": UNKNOWN,
            "joint_acc": UNKNOWN,
            "joint_macro_f1": UNKNOWN,
            "ood_flag_rate_pct": UNKNOWN,
        },
        "real_2f_auxiliary_legacy_391_probe": {
            "legacy_bread_fresh_only_probe": {"n_episodes": 130, "joint_acc": 0.2231, "bread_identity_acc": 0.30, "blind_freshness_acc": 0.5154},
            "legacy_decoy_fake_foam": {"ood_caught_rate_pct": 6.67},
        },
    }
    mat = build_evaluation_protocols_a_to_i(fake_b1, r2, r3, fake_b4, hf_revision="testrev123")
    pids = [p["protocol"] for p in mat["protocols"]]
    assert pids == ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    by_pid = {p["protocol"]: p for p in mat["protocols"]}
    assert by_pid["D"]["finger_view"] == "SIMULATED_2F_ONLY"
    assert by_pid["E"]["finger_view"] == "REAL_2F_HARDWARE_ONLY"
    for unsup in ("E", "F", "G", "H", "I"):
        assert by_pid[unsup]["supported_at_rev"] is False
        assert by_pid[unsup]["frozen_gen5_metrics"]["joint_acc"] == UNKNOWN
        assert by_pid[unsup]["frozen_gen5_metrics"]["joint_macro_f1"] == UNKNOWN
    md_mat = render_protocols_a_to_i_markdown(mat)
    assert "Protocols A–I" in md_mat
    assert "UNKNOWN" in md_mat


def test_ws_b4_slicing_and_unknown_handling():
    ts, tax, wr, met = _make_synth_arrays(7, n_fingers=4, peak_fz=3.5)
    f4 = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    sl = _slice_index_middle(tax, wr, met, f4)
    assert sl is not None
    assert sl[0].shape[1] == 2
    assert sl[3] == ["Index-Tip", "Middle-Tip"]

    # Missing Middle-Tip returns None cleanly
    assert _slice_index_middle(tax, wr, met, ["Thumb-Tip", "Ring-Tip", "Little-Tip", "Index-Tip"]) is None

    sl_top2 = _slice_top2_peak_fz(tax, wr, met, f4)
    assert sl_top2 is not None and sl_top2[0].shape[1] == 2

    model_path = Path("models/bakery_tacnet_v2.npz")
    assert model_path.exists()
    model = TacNetV2.load(model_path)

    # Empty slice (e.g. real-2F n=0) MUST report UNKNOWN for every metric (never fabricated zeros)
    empty = evaluate_frozen_tacnet_v2_on_tensors(model, [], contamination_status="UNMEASURED_NO_DATA")
    assert empty["n_episodes"] == 0
    assert empty["bread_identity_acc"] == UNKNOWN
    assert empty["blind_freshness_acc"] == UNKNOWN
    assert empty["known_sku_freshness_acc"] == UNKNOWN
    assert empty["joint_acc"] == UNKNOWN
    assert empty["joint_macro_f1"] == UNKNOWN
    assert all(v == UNKNOWN for v in empty["per_sku_freshness_acc"].values())

    # Single-class slice MUST report UNKNOWN for macro-F1 and absent SKUs
    ep4 = extract_episode_tensors(ts, tax, wr, met, finger_names=f4)
    ep2 = extract_episode_tensors(ts, sl[0], sl[1], sl[2], finger_names=sl[3])
    single = evaluate_frozen_tacnet_v2_on_tensors(
        model,
        [(ep4, "soft_bun|verified_fresh"), (ep2, "soft_bun|verified_fresh")],
        contamination_status="UNSEEN_POST_CUTOFF",
    )
    assert single["n_episodes"] == 2
    assert single["joint_macro_f1"] == UNKNOWN
    assert single["bread_identity_macro_f1"] == UNKNOWN
    assert single["blind_freshness_macro_f1"] == UNKNOWN
    assert single["per_sku_freshness_acc"]["croissant"] == UNKNOWN
    assert single["per_sku_freshness_acc"]["white_sandwich_bread"] == UNKNOWN
    assert isinstance(single["per_sku_freshness_acc"]["soft_bun"], float)
