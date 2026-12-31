"""Unit tests for scripts/qc_monitor.py (DOT-133 Section 9 continuous QC monitor)."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "qc_monitor.py"


def _load_qc_monitor():
    spec = importlib.util.spec_from_file_location("qc_monitor", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qc_monitor"] = mod
    spec.loader.exec_module(mod)
    return mod


qm = _load_qc_monitor()


def _make_ep(
    *,
    ep_id: str = "ep_0001",
    sha: str = "sha_1",
    ts: str = "2026-12-29T06:00:00+00:00",
    session_id: str = "20261229_glove_win_02",
    device_id: str = "glove_win_02",
    operator_id: str = "glove_win_02",
    product_id: str = "soft_bun",
    freshness: str = "verified_fresh",
    batch_id: str = "B20261229-SOFT-FRESH-R1",
    specimen_id: str = "B20261229-SOFT-FRESH-R1-S0001",
    qc_status: str = "GOLD",
    reason_codes: List[str] | None = None,
    finger_names: List[str] | None = None,
    per_finger_peak_fz: Dict[str, float] | None = None,
    dead_flags: Dict[str, bool] | None = None,
    tail_fz: float = 0.1,
    peak_fz: float = 3.0,
    baseline_offset: float = 0.0,
    ep_min_max_fz: float = 0.1,
    unloaded_shear: Dict[str, float] | None = None,
    site_id: str = "bakery_line_a",
    bakery: str | None = None,
    negative_category: str | None = None,
) -> Dict[str, Any]:
    fnames = list(finger_names) if finger_names is not None else [
        "Index-Tip",
        "Middle-Tip",
        "Ring-Tip",
        "Little-Tip",
    ]
    pf_peak = dict(per_finger_peak_fz) if per_finger_peak_fz is not None else {
        fn: 2.0 for fn in fnames
    }
    return {
        "episode_id": ep_id,
        "original_recording_id": ep_id,
        "raw_tactile_sha256": sha,
        "cache_key": f"ck_{sha}",
        "timestamp": ts,
        "shift_date": ts[:10],
        "session_id": session_id,
        "finger_dir": "fdir",
        "device_id": device_id,
        "operator_id": operator_id,
        "product_id": product_id,
        "freshness": freshness,
        "ground_truth_label": freshness,
        "object_label": freshness,
        "canonical_class": f"{product_id}|{freshness}",
        "negative_category": negative_category,
        "batch_id": batch_id,
        "physical_specimen_id": specimen_id,
        "site_id": site_id,
        "bakery": bakery,
        "notes": "",
        "label_source": "preassigned_task_schedule",
        "qc_status": qc_status,
        "reason_codes": list(reason_codes or []),
        "retention_bucket": "episodes" if qc_status == "GOLD" else "quarantine/review",
        "training_eligible": qc_status == "GOLD",
        "n_frames": 200,
        "contact_duration_s": 2.0,
        "peak_fz_n": peak_fz,
        "tail_fz_n": tail_fz,
        "baseline_offset_n": baseline_offset,
        "active_taxels_peak": 30,
        "saturated_frame_frac": 0.0,
        "missing_frame_frac": 0.0,
        "max_sampling_gap_s": 0.02,
        "finger_names": fnames,
        "dead_finger_flags": dict(dead_flags or {}),
        "calibration_id": "cal_1",
        "calibration_valid": True,
        "tare_offset_present": False,
        "sensor_faults": [],
        "per_finger_peak_fz_n": pf_peak,
        "per_finger_min_fz_n": {fn: 0.0 for fn in fnames},
        "per_finger_unloaded_shear_max_n": dict(unloaded_shear or {}),
        "ep_min_max_fz_n": ep_min_max_fz,
        "ep_tail_max_fz_n": tail_fz,
        "ep_has_negative_fz": False,
    }


def test_specimen_auto_increment_detected_vs_trusted():
    # Batch A: 10 GOLD pinches 4s apart with -S0001..-S0010 -> auto-incremented (UNTRUSTED)
    auto_eps = [
        _make_ep(
            ep_id=f"ep_{i:04d}",
            sha=f"auto_{i}",
            ts=f"2026-12-29T06:00:{i * 4:02d}+00:00",
            batch_id="B20261229-SOFT-FRESH-R1",
            specimen_id=f"B20261229-SOFT-FRESH-R1-S{i + 1:04d}",
        )
        for i in range(10)
    ]
    # Batch B: 3 real specimens, 4 GOLD pinches each -> trusted (3 physical specimens)
    trusted_eps = []
    for sp_idx in range(3):
        for p_idx in range(4):
            sec = sp_idx * 15 + p_idx * 3
            trusted_eps.append(
                _make_ep(
                    ep_id=f"ep_t_{sp_idx}_{p_idx}",
                    sha=f"trust_{sp_idx}_{p_idx}",
                    ts=f"2026-12-29T07:00:{sec:02d}+00:00",
                    product_id="croissant",
                    freshness="verified_stale",
                    batch_id="B20261229-CROIS-STALE-REAL",
                    specimen_id=f"CROIS_LOAF_{sp_idx + 1}",
                )
            )

    res = qm.compute_specimen_metrics(auto_eps + trusted_eps)
    assert res["auto_increment_detected"] is True
    assert res["is_estimate"] is True
    assert res["by_batch"]["B20261229-SOFT-FRESH-R1"]["auto_increment_detected"] is True
    assert res["by_batch"]["B20261229-SOFT-FRESH-R1"]["conservative_physical_specimens"] == 1
    assert res["by_batch"]["B20261229-CROIS-STALE-REAL"]["auto_increment_detected"] is False
    assert res["by_batch"]["B20261229-CROIS-STALE-REAL"]["trusted_physical_specimens"] == 3
    assert res["raw_specimen_ids_gold"] == 13
    assert res["trusted_physical_specimens"] == 3
    assert res["best_estimate_conservative_lower_bound"] == 4


def test_specimen_auto_increment_detected_across_multiple_gloves_sharing_ids():
    # Two gloves each independently auto-incrementing S0001..S0010 in the same batch
    # causes batch-wide gold_eps/unique_ids = 2.0, which must STILL be caught per-device!
    eps = []
    for dev in ("glove_win_01", "glove_win_02"):
        for i in range(10):
            eps.append(
                _make_ep(
                    ep_id=f"{dev}_ep_{i:04d}",
                    sha=f"{dev}_{i}",
                    ts=f"2026-12-28T06:00:{i * 5:02d}+00:00",
                    device_id=dev,
                    operator_id=dev,
                    product_id="white_sandwich_bread",
                    freshness="verified_fresh",
                    batch_id="B20261228-WHITE-FRESH",
                    specimen_id=f"B20261228-WHITE-FRESH-S{i + 1:04d}",
                )
            )
    res = qm.compute_specimen_metrics(eps)
    assert res["auto_increment_detected"] is True
    assert res["by_batch"]["B20261228-WHITE-FRESH"]["auto_increment_detected"] is True
    assert res["by_batch"]["B20261228-WHITE-FRESH"]["conservative_physical_specimens"] == 1
    assert res["trusted_physical_specimens"] == 0


def test_finger_health_by_sensor_name_order_independent():
    # Two episodes with permuted finger_names order; Index-Tip is flatline in both
    ep1 = _make_ep(
        sha="s1",
        finger_names=["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
        per_finger_peak_fz={"Thumb-Tip": 2.0, "Index-Tip": 0.01, "Middle-Tip": 3.0, "Ring-Tip": 1.5},
    )
    ep2 = _make_ep(
        sha="s2",
        finger_names=["Ring-Tip", "Middle-Tip", "Index-Tip"],  # under 4 fingers, different order
        per_finger_peak_fz={"Ring-Tip": 2.1, "Middle-Tip": 2.4, "Index-Tip": 0.0},
        dead_flags={"Index-Tip": True},
    )
    res = qm.compute_finger_health_metrics([ep1, ep2])
    assert res["under_4_finger_episodes"] == 1
    assert res["by_sensor_name"]["Index-Tip"]["flatline_peak_fz_episodes"] == 2
    assert res["by_sensor_name"]["Index-Tip"]["explicit_dead_flag_episodes"] == 1
    assert res["by_sensor_name"]["Thumb-Tip"]["present_episodes"] == 1
    # On ep2 (3-finger drop from glove's modal Thumb/Index/Middle/Ring set), Thumb-Tip is missing
    # while Little-Tip is not part of the configured sensor set (never flagged as missing).
    assert res["by_sensor_name"]["Thumb-Tip"]["missing_from_configured_set_episodes"] == 1
    assert res["by_sensor_name"]["Little-Tip"]["missing_from_configured_set_episodes"] == 0
    assert res["by_sensor_name"]["Little-Tip"]["not_in_configured_set_episodes"] == 2
    assert res["by_sensor_name"]["Middle-Tip"]["flatline_peak_fz_episodes"] == 0


def test_worker_glove_thumb_tip_not_flagged_as_missing_fault():
    # Worker gloves configured as Index/Middle/Ring/Little; 1 episode drops Ring-Tip (<4 fingers)
    eps = [
        _make_ep(
            sha=f"w{i}",
            device_id="glove_win_02",
            finger_names=["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        )
        for i in range(4)
    ]
    eps.append(
        _make_ep(
            sha="w_drop",
            device_id="glove_win_02",
            finger_names=["Index-Tip", "Middle-Tip", "Little-Tip"],
        )
    )
    res = qm.compute_finger_health_metrics(eps)
    assert res["under_4_finger_episodes"] == 1
    assert res["by_sensor_name"]["Thumb-Tip"]["missing_from_configured_set_episodes"] == 0
    assert res["by_sensor_name"]["Thumb-Tip"]["not_in_configured_set_episodes"] == 5
    assert res["by_sensor_name"]["Ring-Tip"]["missing_from_configured_set_episodes"] == 1
    assert res["by_sensor_name"]["Ring-Tip"]["not_in_configured_set_episodes"] == 0

    # Recommendations must NOT blame Thumb-Tip as missing, while keeping Ring-Tip & <4 fingers
    snap = {
        "revision": "a" * 40,
        "last_modified": "2026-12-31T02:00:00Z",
        "resolved_via": "hf_api",
        "all_files": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "skipped_protected_files": [],
        "shift_zips": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "archive_occurrences": [],
        "unique_meta_records": eps,
        "unique_episodes": eps,
        "sha_occurrences": {e["raw_tactile_sha256"]: [e] for e in eps},
        "legacy_rows": [],
    }
    rep = qm.run_all_checks(snap, qm.DEFAULT_YC_TARGETS, None, datetime(2026, 12, 31, 4, 0, tzinfo=timezone.utc))
    en_text = " ".join(rep["recommendations"]["english"])
    assert "Thumb-Tip" not in en_text
    assert "Ring-Tip missing from configured set in 1 episode(s)" in en_text


def test_recommendations_pinch_limit_and_upper_bound_deficit_text():
    # Auto-incremented batch triggers pinch limit recommendation & upper-bound deficit wording
    auto_eps = [
        _make_ep(
            ep_id=f"ep_{i:04d}",
            sha=f"a_{i}",
            ts=f"2026-12-29T06:00:{i * 4:02d}+00:00",
            batch_id="B20261229-SOFT-FRESH-R1",
            specimen_id=f"B20261229-SOFT-FRESH-R1-S{i + 1:04d}",
        )
        for i in range(8)
    ]
    snap = {
        "revision": "b" * 40,
        "last_modified": "2026-12-31T02:00:00Z",
        "resolved_via": "hf_api",
        "all_files": ["shifts/2026-12-29/20261229_glove_win_02.zip"],
        "skipped_protected_files": [],
        "shift_zips": ["shifts/2026-12-29/20261229_glove_win_02.zip"],
        "archive_occurrences": [],
        "unique_meta_records": auto_eps,
        "unique_episodes": auto_eps,
        "sha_occurrences": {e["raw_tactile_sha256"]: [e] for e in auto_eps},
        "legacy_rows": [],
    }
    rep = qm.run_all_checks(snap, qm.DEFAULT_YC_TARGETS, None, datetime(2026, 12, 31, 4, 0, tzinfo=timezone.utc))
    en_text = " ".join(rep["recommendations"]["english"])
    id_text = " ".join(rep["recommendations"]["bahasa_indonesia"])
    assert "at most 3 accepted pinches per physical specimen under one fixed specimen ID" in en_text
    assert "3-5 pinches" not in en_text
    assert "maksimal 3 jepitan diterima per spesimen fisik dengan satu ID spesimen tetap" in id_text
    assert "upper bound" in en_text.lower()
    assert "est. 1–1 of 60" in en_text
    assert "batas atas" in id_text.lower()


def test_qc_rates_incomplete_release_and_baseline_drift():
    eps = [
        _make_ep(sha="a", qc_status="GOLD", tail_fz=0.1, ep_min_max_fz=0.1, unloaded_shear={"Index-Tip": 0.2}),
        _make_ep(
            sha="b",
            qc_status="REVIEW",
            reason_codes=["incomplete_release"],
            tail_fz=1.5,
            peak_fz=3.0,
            ep_min_max_fz=0.8,
            unloaded_shear={"Index-Tip": 0.75},
        ),
        _make_ep(
            sha="c",
            qc_status="REJECTED",
            reason_codes=["unusable_contact_duration"],
            tail_fz=0.0,
            ep_min_max_fz=0.1,
            unloaded_shear={"Middle-Tip": 1.25},
        ),
    ]
    qc = qm.compute_qc_rates(eps)
    assert qc["overall"]["GOLD"] == 1
    assert qc["overall"]["REVIEW"] == 1
    assert qc["overall"]["REJECTED"] == 1

    inc = qm.compute_incomplete_release_metrics(eps)
    assert inc["flagged_incomplete_release"] == 1
    assert inc["tail_load_threshold_exceeded"] == 1

    dr = qm.compute_baseline_drift_metrics(eps)
    assert dr["pre_contact_baseline_absent_in_diagnostics"] is True
    assert dr["min_fz_floor_gt_045_n_count"] == 1
    assert dr["unloaded_finger_shear_gt_050_n_episodes"] == 2
    assert dr["unloaded_finger_shear_gt_100_n_episodes"] == 1


def test_confounding_label_consistency_and_negatives():
    eps = [
        # Fresh batch recorded 2 days after batch date -> freshness/age violation + stale inheritance
        _make_ep(
            sha="l1",
            ts="2026-12-29T08:00:00+00:00",
            device_id="glove_win_01",
            operator_id="glove_win_01",
            product_id="soft_bun",
            freshness="verified_fresh",
            batch_id="B20261229-SOFT-FRESH-R1",
            specimen_id="SPEC_CONFLICT",
        ),
        _make_ep(
            sha="l2",
            ts="2026-12-31T08:00:00+00:00",
            device_id="glove_win_01",
            operator_id="glove_win_01",
            product_id="soft_bun",
            freshness="verified_fresh",
            batch_id="B20261229-SOFT-FRESH-R1",
            specimen_id="SPEC_2",
        ),
        # Same specimen ID with conflicting label
        _make_ep(
            sha="l3",
            ts="2026-12-29T09:00:00+00:00",
            device_id="glove_win_02",
            operator_id="glove_win_02",
            product_id="soft_bun",
            freshness="verified_stale",
            batch_id="B20261229-SOFT-STALE-R1",
            specimen_id="SPEC_CONFLICT",
        ),
        # Negative control episode in shift
        _make_ep(
            sha="neg1",
            ts="2026-12-29T10:00:00+00:00",
            product_id="empty_pinch",
            freshness="negative",
            batch_id="B20261229-NEG-EMPTY-PINCH",
            specimen_id="NEG_1",
            negative_category="empty_pinch",
        ),
    ]
    lbl = qm.compute_label_consistency_metrics(eps)
    assert lbl["specimen_label_conflicts_count"] == 1
    assert lbl["freshness_age_violation_batches"] == 1
    assert lbl["freshness_age_violation_episodes"] == 1
    assert lbl["stale_label_inheritance_symptom_batches"] == 1

    conf_glv = qm.compute_operator_glove_confounding(eps)
    assert conf_glv["operator_not_separated_from_glove"] is True
    assert conf_glv["glove_class_cramers_v_all"] > 0.5

    conf_bk = qm.compute_bakery_batch_confounding(eps)
    assert conf_bk["bakery_metadata_missing"] is True
    assert conf_bk["observed_bakeries"] == []

    legacy_rows = [
        {"object_label": "fake_foam", "negative_category": "foam"},
        {"object_label": "water_bottle", "negative_category": "plastic_bottle"},
    ]
    neg = qm.compute_negative_control_metrics(eps, legacy_rows, qm.DEFAULT_YC_TARGETS)
    assert neg["shift_programme_gold"] == 1
    assert neg["categories"]["empty_pinch"]["shift_gold"] == 1
    assert neg["categories"]["empty_pinch"]["deficit_shift_programme"] == 29
    assert neg["categories"]["foam"]["legacy_baseline_391"] == 1


def test_recommendations_never_invent_bakery_and_use_real_bakery_when_present():
    # Case 1: missing bakery metadata -> must say missing, never invent "Bakery A/B"
    snap_missing = {
        "revision": "a" * 40,
        "last_modified": "2026-12-31T02:00:00Z",
        "resolved_via": "hf_api",
        "all_files": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "skipped_protected_files": [],
        "shift_zips": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "archive_occurrences": [{"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "member": "ep_0001_meta.json", "cache_key": "ck1"}],
        "unique_meta_records": [_make_ep(sha="m1", bakery=None, site_id="bakery_line_a")],
        "unique_episodes": [_make_ep(sha="m1", bakery=None, site_id="bakery_line_a")],
        "sha_occurrences": {"m1": [{"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "session_id": "20261231_glove_win_02", "episode_id": "ep_0001"}]},
        "legacy_rows": [],
    }
    now = datetime(2026, 12, 31, 4, 0, 0, tzinfo=timezone.utc)
    rep1 = qm.run_all_checks(snap_missing, qm.DEFAULT_YC_TARGETS, None, now)
    joined_en = " ".join(rep1["recommendations"]["english"])
    joined_id = " ".join(rep1["recommendations"]["bahasa_indonesia"])
    assert "bakery metadata is currently missing" in joined_en.lower()
    assert "Bakery A" not in joined_en
    assert "metadata toko roti saat ini kosong" in joined_id.lower()

    # Case 2: real bakery present and concentrated -> references exact observed name
    bk_eps = [
        _make_ep(sha=f"bk_{i}", bakery="RotiMawar", site_id="RotiMawar", specimen_id=f"RM_{i // 3}")
        for i in range(12)
    ]
    snap_real = dict(snap_missing)
    snap_real["unique_meta_records"] = bk_eps
    snap_real["unique_episodes"] = bk_eps
    rep2 = qm.run_all_checks(snap_real, qm.DEFAULT_YC_TARGETS, None, now)
    joined_en2 = " ".join(rep2["recommendations"]["english"])
    joined_id2 = " ".join(rep2["recommendations"]["bahasa_indonesia"])
    assert "RotiMawar" in joined_en2
    assert "RotiMawar" in joined_id2


def test_session_boundary_delta_idempotency_and_protected_path_filter():
    assert qm.is_protected_path("shifts/2026-12-31/yc_hard_surface.zip") is True
    assert qm.is_protected_path("shifts/2026-12-31/hard-surface-session.zip") is True
    assert qm.is_protected_path("shifts/2026-12-31/20261231_glove_win_02.zip") is False

    now = datetime(2026, 12, 31, 4, 0, 0, tzinfo=timezone.utc)
    ep1 = _make_ep(sha="e1", ts="2026-12-30T10:00:00+00:00")
    ep2 = _make_ep(sha="e2", ts="2026-12-31T01:00:00+00:00", product_id="croissant", freshness="verified_fresh", batch_id="B20261231-CROIS-FRESH")

    snap_old = {
        "revision": "1" * 40,
        "last_modified": "2026-12-30T11:00:00Z",
        "resolved_via": "hf_api",
        "all_files": ["shifts/2026-12-30/20261230_glove_win_02.zip"],
        "skipped_protected_files": [],
        "shift_zips": ["shifts/2026-12-30/20261230_glove_win_02.zip"],
        "archive_occurrences": [{"archive": "shifts/2026-12-30/20261230_glove_win_02.zip", "member": "ep_0001_meta.json", "cache_key": "k1"}],
        "unique_meta_records": [ep1],
        "unique_episodes": [ep1],
        "sha_occurrences": {"e1": [{"archive": "shifts/2026-12-30/20261230_glove_win_02.zip", "session_id": "20261230_glove_win_02", "episode_id": "ep_0001"}]},
        "legacy_rows": [],
    }
    rep_old = qm.run_all_checks(snap_old, qm.DEFAULT_YC_TARGETS, None, now)
    state_old = qm.build_next_state(rep_old, snap_old, None)

    # Same revision again -> idempotent, no boundary, all deltas zero
    rep_same = qm.run_all_checks(snap_old, qm.DEFAULT_YC_TARGETS, state_old, now)
    c13_same = rep_same["checks"]["check_13_hf_sync"]
    assert c13_same["is_new_revision"] is False
    assert c13_same["session_boundary_detected"] is False
    assert c13_same["delta"]["unique_episodes"] == 0
    assert rep_same["summary"] == rep_old["summary"]

    # New revision + new session -> boundary detected with exact delta
    snap_new = {
        "revision": "2" * 40,
        "last_modified": "2026-12-31T02:00:00Z",
        "resolved_via": "hf_api",
        "all_files": [
            "shifts/2026-12-30/20261230_glove_win_02.zip",
            "shifts/2026-12-31/20261231_glove_win_02.zip",
        ],
        "skipped_protected_files": [],
        "shift_zips": [
            "shifts/2026-12-30/20261230_glove_win_02.zip",
            "shifts/2026-12-31/20261231_glove_win_02.zip",
        ],
        "archive_occurrences": [
            {"archive": "shifts/2026-12-30/20261230_glove_win_02.zip", "member": "ep_0001_meta.json", "cache_key": "k1"},
            {"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "member": "ep_0002_meta.json", "cache_key": "k2"},
        ],
        "unique_meta_records": [ep1, ep2],
        "unique_episodes": [ep1, ep2],
        "sha_occurrences": {
            "e1": [{"archive": "shifts/2026-12-30/20261230_glove_win_02.zip", "session_id": "20261230_glove_win_02", "episode_id": "ep_0001"}],
            "e2": [{"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "session_id": "20261231_glove_win_02", "episode_id": "ep_0002"}],
        },
        "legacy_rows": [],
    }
    rep_new = qm.run_all_checks(snap_new, qm.DEFAULT_YC_TARGETS, state_old, now)
    c13_new = rep_new["checks"]["check_13_hf_sync"]
    assert c13_new["is_new_revision"] is True
    assert c13_new["session_boundary_detected"] is True
    assert c13_new["new_sessions"] == ["2026-12-31/glove_win_02"]
    assert c13_new["delta"]["unique_episodes"] == 1
    assert c13_new["delta"]["gold_episodes"] == 1
    assert c13_new["delta"]["by_class_total"]["croissant|verified_fresh"] == 1


def test_targets_loader_json_md_and_fallback(tmp_path: Path):
    # Fallback when directory does not exist
    t_def = qm.load_targets(str(tmp_path / "missing_dir"))
    assert t_def["class_specimen_targets"]["soft_bun|verified_fresh"] == 60
    assert "built-in YC Section 3" in t_def["source_label"]

    # JSON targets file inside directory
    d = tmp_path / "prog"
    d.mkdir()
    (d / "programme_targets.json").write_text(
        json.dumps(
            {
                "class_specimen_targets": {"soft_bun|verified_fresh": 75, "croissant|verified_stale": 55},
                "min_sources_per_product": 4,
            }
        ),
        encoding="utf-8",
    )
    t_json = qm.load_targets(str(d))
    assert t_json["class_specimen_targets"]["soft_bun|verified_fresh"] == 75
    assert t_json["class_specimen_targets"]["croissant|verified_stale"] == 55
    assert t_json["min_sources_per_product"] == 4
    assert "programme_targets.json" in t_json["source_label"]

    # Markdown targets file
    md = tmp_path / "targets.md"
    md.write_text("Collect 80 independent fresh soft buns and 50 aged croissants.\n", encoding="utf-8")
    t_md = qm.load_targets(str(md))
    assert t_md["class_specimen_targets"]["soft_bun|verified_fresh"] == 80
    assert t_md["class_specimen_targets"]["croissant|verified_stale"] == 50


def test_network_failure_exits_nonzero_without_corrupting_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_file = tmp_path / "state.json"
    original_state = {"last_revision": "a" * 40, "summary": {"unique_episodes": 42}}
    state_file.write_text(json.dumps(original_state), encoding="utf-8")

    def _boom(*args, **kwargs):
        raise qm.MonitorNetworkError("simulated HF outage")

    monkeypatch.setattr(qm, "resolve_hf_revision", _boom)
    rc = qm.main(["--state", str(state_file), "--cache-dir", str(tmp_path / "cache"), "--quiet"])
    assert rc == 2
    assert json.loads(state_file.read_text(encoding="utf-8")) == original_state


def test_duplicate_metrics_and_compact_meta_extraction():
    raw_meta = {
        "episode_id": "ep_0007",
        "timestamp": "2026-12-31T01:00:00+00:00",
        "device_id": "glove_win_02",
        "operator_id": "op_alice",
        "session_id": "20261231_glove_win_02",
        "product_id": "soft_bun",
        "batch_id": "B20261231-SOFT-FRESH",
        "physical_specimen_id": "SPEC_01",
        "ground_truth_label": "verified_fresh",
        "site_id": "bakery_line_a",
        "bakery_name": "KopiRoti",
        "finger_names": ["Ring-Tip", "Index-Tip"],
        "data_quality_status": {
            "status": "GOLD",
            "reason_codes": [],
            "diagnostics": {"peak_fz_n": 3.2, "tail_fz_n": 0.1, "baseline_offset_n": 0.0},
        },
        "calibration_and_sensor_health": {
            "dead_finger_flags": {"Ring-Tip": False, "Index-Tip": True},
            "calibration_valid": True,
        },
        "calibrated_wrench_n": [
            [[0.0, 0.0, 1.0], [0.8, 0.6, 0.0]],
            [[0.0, 0.0, 3.2], [0.1, 0.0, 0.0]],
        ],
        "raw_tactile_sha256": "deadbeef" * 8,
    }
    compact = qm.extract_compact_episode_meta(raw_meta)
    assert compact["bakery"] == "KopiRoti"
    assert compact["per_finger_peak_fz_n"]["Ring-Tip"] == 3.2
    assert compact["per_finger_peak_fz_n"]["Index-Tip"] == 0.0
    assert compact["per_finger_unloaded_shear_max_n"]["Index-Tip"] == 1.0
    assert compact["dead_finger_flags"]["Index-Tip"] is True

    # Duplicate metrics check
    ep_a = _make_ep(ep_id="ep_0001", sha="same_sha", session_id="s1")
    ep_b = _make_ep(ep_id="ep_0001", sha="diff_sha", session_id="s1")  # same slot, different hash -> collision
    ep_c = _make_ep(ep_id="ep_0001", sha="other_sha", session_id="s2")  # cross-session bare episode_id reuse
    dup = qm.compute_duplicate_metrics(
        archive_occurrences=[
            {"archive": "a1.zip", "member": "ep_0001_meta.json", "cache_key": "k1"},
            {"archive": "a2.zip", "member": "ep_0001_meta.json", "cache_key": "k1"},
            {"archive": "a2.zip", "member": "ep_0002_meta.json", "cache_key": "k2"},
            {"archive": "a3.zip", "member": "ep_0001_meta.json", "cache_key": "k3"},
        ],
        unique_meta_records=[ep_a, ep_b, ep_c],
        sha_occurrences={
            "same_sha": [
                {"archive": "a1.zip", "session_id": "s1", "episode_id": "ep_0001"},
                {"archive": "a2.zip", "session_id": "s2", "episode_id": "ep_0099"},
            ],
            "diff_sha": [{"archive": "a2.zip", "session_id": "s1", "episode_id": "ep_0001"}],
            "other_sha": [{"archive": "a3.zip", "session_id": "s2", "episode_id": "ep_0001"}],
        },
        unique_episodes=[ep_a, ep_b, ep_c],
    )
    assert dup["cross_archive_cumulative_snapshot_duplicates"] == 1
    assert dup["duplicate_content_hash_groups"] == 1
    assert dup["cross_session_content_hash_duplicates"] == 1
    assert dup["same_session_episode_id_collisions"] == 1
    assert dup["cross_session_bare_episode_id_reuses"] == 1


def test_no_write_dry_run_preserves_missing_or_existing_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    state_file = tmp_path / "state.json"
    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"

    ep1 = _make_ep(sha="dry1")
    snap = {
        "revision": "f" * 40,
        "last_modified": "2026-12-31T02:00:00Z",
        "resolved_via": "hf_api",
        "all_files": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "skipped_protected_files": [],
        "shift_zips": ["shifts/2026-12-31/20261231_glove_win_02.zip"],
        "archive_occurrences": [{"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "member": "ep_0001_meta.json", "cache_key": "k1"}],
        "unique_meta_records": [ep1],
        "unique_episodes": [ep1],
        "sha_occurrences": {"dry1": [{"archive": "shifts/2026-12-31/20261231_glove_win_02.zip", "session_id": "20261231_glove_win_02", "episode_id": "ep_0001"}]},
        "legacy_rows": [],
    }
    monkeypatch.setattr(qm, "resolve_hf_revision", lambda *a, **k: {"sha": "f" * 40, "lastModified": "2026-12-31T02:00:00Z", "siblings": snap["all_files"], "resolved_via": "hf_api"})
    monkeypatch.setattr(qm, "load_dataset_snapshot", lambda *a, **k: snap)

    rc = qm.main([
        "--state", str(state_file),
        "--cache-dir", str(tmp_path / "cache"),
        "--json-out", str(json_out),
        "--report-out", str(md_out),
        "--no-write",
        "--quiet",
    ])
    assert rc == 0
    assert not state_file.exists()
    assert json_out.exists()
    assert md_out.exists()
    assert "## Rekomendasi Pengumpulan Data (Bahasa Indonesia)" in md_out.read_text(encoding="utf-8")
    out_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(out_lines) == 1
    assert f"rev={'f' * 40}" in out_lines[0]
    assert "session_boundary=YES" in out_lines[0]
    assert "exit=0" in out_lines[0]

