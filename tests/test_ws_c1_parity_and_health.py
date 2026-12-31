"""WS-C1 regression tests: pipeline parity, incomplete-release trace analysis, and sensor-health diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchTask
from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
from paxini_grip.episode_qc import QC_REASON_INCOMPLETE_RELEASE, evaluate_episode_qc
from paxini_grip.sensor_health import (
    IncompleteReleaseCause,
    SensorHealthConfig,
    SensorHealthLevel,
    SensorHealthMonitor,
    analyze_episode_sensor_health,
    analyze_incomplete_release_trace,
    audit_shifts_incomplete_release,
    build_pipeline_parity_audit,
)
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import (
    CapturedPinch,
    WorkerDatasetSink,
    WorkerModeController,
    WorkerQualityConfig,
)


def _pts(val: int, hot: int = 8, n: int = 85) -> list[tuple[int, int, int]]:
    return [(0, 0, val)] * hot + [(0, 0, 0)] * (n - hot)


def _make_synthetic_episode(
    *,
    n_frames: int = 90,
    dt: float = 1.0 / 91.0,
    n_fingers: int = 4,
    n_taxels: int = 85,
    peak_fz: float = 3.0,
    tail_fz: float = 0.0,
    raw_offset_n: float = 0.0,
    idle_stuck_finger: int | None = None,
    idle_stuck_fz: float = 1.8,
    broad_strap_tail_fz: float = 0.0,
    slow_rebound: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic recorded-style 91 Hz tactile pinch episode (ts, raw_wr, cal_wr, taxels)."""
    ts = np.arange(n_frames, dtype=np.float64) * dt
    cal_wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((n_frames, n_fingers, n_taxels, 3), dtype=np.int16)

    # Active pinch envelope on fingers 0 and 1
    ramp_up = n_frames // 3
    hold_end = (2 * n_frames) // 3
    release_end = n_frames - 14  # ~0.15s debounce tail

    for ti in range(n_frames):
        if ti < ramp_up:
            frac = ti / max(1, ramp_up)
            fz = peak_fz * frac
        elif ti < hold_end:
            fz = peak_fz
        elif ti < release_end:
            frac = 1.0 - (ti - hold_end) / max(1, release_end - hold_end)
            if slow_rebound:
                fz = max(1.35, peak_fz * (0.54 + 0.46 * frac))
            else:
                fz = max(tail_fz, peak_fz * frac)
        else:
            if slow_rebound:
                # Still actively unloading during tail (slope ~ -2.3 N/s, tail >= 0.30 * peak_fz)
                k = ti - release_end
                fz = max(0.95, 1.35 - 0.025 * k)
            elif broad_strap_tail_fz > 0.0:
                fz = broad_strap_tail_fz
            else:
                fz = tail_fz

        for fi in (0, 1):
            cal_wr[ti, fi, 2] = fz
            if broad_strap_tail_fz > 0.0 and ti >= release_end:
                # Broad 2-LSB strap offset (hot>=3 == 0) while Fz stays elevated
                tax[ti, fi, :40, 2] = 2
            elif fz >= 0.35:
                lsb = min(200, max(4, int(round(fz * 6))))
                tax[ti, fi, :10, 2] = lsb
            elif fz > 0.05:
                tax[ti, fi, :4, 2] = 1

    if idle_stuck_finger is not None:
        cal_wr[:, idle_stuck_finger, 2] = idle_stuck_fz
        tax[:, idle_stuck_finger, :45, 2] = 2  # broad 2 LSB, hot>=3 == 0

    raw_wr = cal_wr.copy()
    raw_wr[:, :, 2] += raw_offset_n
    return ts, raw_wr, cal_wr, tax


# ---------------------------------------------------------------------------
# 1. Pipeline Parity Tests (Worker Mode vs Challenge Mode)
# ---------------------------------------------------------------------------


def test_pipeline_parity_audit_covers_all_core_stages():
    audit = build_pipeline_parity_audit()
    assert len(audit) >= 6
    stages = [d.stage for d in audit]
    assert any("Feature extraction" in s for s in stages)
    assert any("Episode QC" in s for s in stages)
    assert any("Software taring" in s for s in stages)
    for item in audit:
        d = item.to_dict()
        assert d["severity"] in {"P0", "P1", "P2", "PARITY_OK"}
        assert d["worker_mode_behavior"] and d["challenge_mode_behavior"]


def test_worker_pinch_to_episode_tensors_uses_calibrated_forces_for_challenge_parity():
    """WorkerModeController._pinch_to_episode_tensors must feed calibrated forces/taxels
    (matching Challenge Mode's tare-corrected wrench) while raw readings stay intact on disk.
    """
    fingers = ("Thumb-Tip", "Index-Tip")
    raw_offset = 1.25  # Velcro-strap baseline offset removed by calibration
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(
        n_frames=60, n_fingers=2, peak_fz=2.4, tail_fz=0.0, raw_offset_n=raw_offset
    )

    pinch = CapturedPinch(
        finger_names=fingers,
        calibration_id="cal_parity_test",
        timestamps_s=ts.tolist(),
        raw_forces=[{f: tuple(raw_wr[i, fi].tolist()) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        raw_taxels=[{f: tuple(tuple(int(v) for v in p) for p in tax[i, fi]) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        cal_forces=[{f: tuple(cal_wr[i, fi].tolist()) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        cal_taxels=[{f: tuple(tuple(int(v) for v in p) for p in tax[i, fi]) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        metrics=[{f: (25.0, 120.0, 0.1) for f in fingers} for _ in range(len(ts))],
    )

    ep = WorkerModeController._pinch_to_episode_tensors(pinch)
    # Peak Fz must reflect calibrated ~2.4 N, NOT un-tared 3.65 N
    assert ep.peak_fz_n == pytest.approx(2.4, abs=0.15)
    # Raw forces on pinch remain completely untouched
    assert max(fr["Thumb-Tip"][2] for fr in pinch.raw_forces) == pytest.approx(2.4 + raw_offset, abs=0.05)


def test_calibrated_qc_wrench_eliminates_raw_vs_calibrated_incomplete_release_preserving_raw_npz(tmp_path: Path):
    """WorkerDatasetSink must preserve raw un-tared wrench in .npz (and raw_tactile_sha256)
    while evaluating QC on calibrated wrench so tared baseline offsets do not cause false REVIEW.
    """
    fingers = ("Thumb-Tip", "Index-Tip")
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(
        n_frames=90, n_fingers=2, peak_fz=2.2, tail_fz=0.0, raw_offset_n=1.25
    )

    # Without qc_wrench_seq (legacy behavior): raw baseline 0.55 N falsely trips incomplete_release!
    qc_raw_only = evaluate_episode_qc(
        timestamps_s=ts,
        taxels_seq=tax,
        wrench_seq=raw_wr,
        ground_truth_label="verified_fresh",
        ground_truth_source="independent_batch_verification",
    )
    assert QC_REASON_INCOMPLETE_RELEASE in qc_raw_only.reason_codes
    assert qc_raw_only.status == "REVIEW"

    # With qc_wrench_seq (WS-C1 parity fix): passes GOLD while preserving raw tail diagnostic
    qc_cal = evaluate_episode_qc(
        timestamps_s=ts,
        taxels_seq=tax,
        wrench_seq=raw_wr,
        qc_wrench_seq=cal_wr,
        ground_truth_label="verified_fresh",
        ground_truth_source="independent_batch_verification",
    )
    assert qc_cal.status == "GOLD"
    assert QC_REASON_INCOMPLETE_RELEASE not in qc_cal.reason_codes
    assert qc_cal.diagnostics["used_calibrated_qc_wrench"] is True
    assert qc_cal.diagnostics["tail_fz_n"] == pytest.approx(0.0, abs=1e-3)
    assert qc_cal.diagnostics["raw_tail_fz_n"] == pytest.approx(1.25, abs=1e-3)

    # End-to-end through WorkerDatasetSink: .npz keeps raw_wr, QC accepts GOLD
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="dev_c1", run_qc=True)
    pinch = CapturedPinch(
        finger_names=fingers,
        calibration_id="cal_c1",
        timestamps_s=ts.tolist(),
        raw_forces=[{f: tuple(raw_wr[i, fi].tolist()) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        raw_taxels=[{f: tuple(tuple(int(v) for v in p) for p in tax[i, fi]) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        cal_forces=[{f: tuple(cal_wr[i, fi].tolist()) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        cal_taxels=[{f: tuple(tuple(int(v) for v in p) for p in tax[i, fi]) for fi, f in enumerate(fingers)} for i in range(len(ts))],
        metrics=[{f: (20.0, 90.0, 0.05) for f in fingers} for _ in range(len(ts))],
        contact_fingers=set(fingers),
        last_contact_s=float(ts[-15]),
    )
    npz_path = Path(
        sink(
            pinch,
            {
                "batch_id": "B20261231-01",
                "product_identity": "white_sandwich_bread",
                "verified_condition": "verified_fresh",
                "ground_truth_label": "verified_fresh",
                "label_provenance": "independent_batch_verification",
                "specimen_id": "B20261231-01-S0001",
                "worker_id": "op_c1",
            },
        )
    )
    assert sink.last_qc_status == "GOLD"
    assert sink.last_qc_training_eligible is True
    with np.load(npz_path) as data:
        # Raw wrench MUST be preserved losslessly in NPZ
        np.testing.assert_allclose(data["resultant_wrench"][-1, :, 2], [1.25, 1.25], atol=1e-4)


def test_incomplete_release_maps_to_dedicated_worker_guidance_key():
    pinch = CapturedPinch(finger_names=("Thumb-Tip", "Index-Tip"), calibration_id="cal_1")
    key = WorkerModeController._qc_reason_to_guidance(
        ("incomplete_release",), pinch, WorkerQualityConfig()
    )
    assert key == "quality_incomplete_release"


# ---------------------------------------------------------------------------
# 2. Incomplete-Release Trace Root-Cause Classification & Shift Zip Audit
# ---------------------------------------------------------------------------


def test_incomplete_release_trace_classifier_identifies_all_root_causes():
    fingers = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")

    # Case A: Clean release
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.5, tail_fz=0.0)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_clean", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.CLEAN_RELEASE

    # Case B: Raw vs calibrated mismatch (raw baseline offset 1.25 N trips raw QC; calibrated tail is 0.0 N)
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.2, tail_fz=0.0, raw_offset_n=1.25)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_raw_cal", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.RAW_VS_CALIBRATED_MISMATCH
    assert tr.recoverable_with_calibrated_active_qc is True

    # Case C: Non-contact finger stuck elevated baseline (real factory pattern)
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.5, tail_fz=0.0, idle_stuck_finger=3, idle_stuck_fz=2.1)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_idle_stuck", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.NON_CONTACT_FINGER_STUCK_BASELINE
    assert tr.offending_finger == "Ring-Tip"
    assert tr.offending_finger_was_active_pinch is False
    assert tr.recoverable_with_calibrated_active_qc is True

    # Case D: Active finger broad 2-LSB strap offset (dominant 65% real factory pattern)
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.5, broad_strap_tail_fz=1.1)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_broad_strap", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.ACTIVE_FINGER_BROAD_STRAP_OFFSET
    assert tr.offending_finger_tail_hot_taxels == 0

    # Case E: Viscoelastic slow rebound
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.5, slow_rebound=True)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_rebound", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.VISCOELASTIC_SLOW_REBOUND
    assert tr.tail_slope_n_per_s < -0.5

    # Case F: Held / premature recontact
    ts, raw_wr, cal_wr, tax = _make_synthetic_episode(peak_fz=2.5, tail_fz=1.2)
    tr = analyze_incomplete_release_trace(
        episode_id="ep_held", timestamps_s=ts, wrench_arr=raw_wr, taxels_arr=tax,
        finger_names=fingers, calibrated_wrench_arr=cal_wr,
    )
    assert tr.cause == IncompleteReleaseCause.HELD_OR_PREMATURE_RECONTACT


def test_audit_shifts_incomplete_release_on_synthetic_recorded_zip_fixture(tmp_path: Path):
    """Verify shift zip scanning deduplicates by SHA-256, skips shift_meta.json, and aggregates causes."""
    ds_root = tmp_path / "shift_src" / "thumbtip_indextip_middletip_ringtip"
    fingers = ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"]
    rec = VisuoTactileDatasetRecorder(ds_root, finger_names=fingers, n_taxels=85)

    # Save 1 clean GOLD episode and 1 idle-stuck-baseline incomplete_release REVIEW episode
    ts1, raw1, _, tax1 = _make_synthetic_episode(peak_fz=2.6, tail_fz=0.0)
    rec.save_episode(
        timestamps_s=ts1,
        taxels_seq=tax1.tolist(),
        wrench_seq=raw1.tolist(),
        metrics_seq=np.zeros_like(raw1).tolist(),
        metadata={"ground_truth_label": "verified_fresh", "ground_truth_source": "independent_batch_verification", "device_id": "glove_test_01"},
        run_qc=True,
    )
    ts2, raw2, _, tax2 = _make_synthetic_episode(peak_fz=2.6, tail_fz=0.0, idle_stuck_finger=3, idle_stuck_fz=2.0)
    rec.save_episode(
        timestamps_s=ts2,
        taxels_seq=tax2.tolist(),
        wrench_seq=raw2.tolist(),
        metrics_seq=np.zeros_like(raw2).tolist(),
        metadata={"ground_truth_label": "verified_fresh", "ground_truth_source": "independent_batch_verification", "device_id": "glove_test_01"},
        run_qc=True,
    )

    shifts_dir = tmp_path / "shifts" / "2026-12-31"
    shifts_dir.mkdir(parents=True)
    # Write 2 zips containing duplicate copies + a shift_meta.json to test dedup & shift_meta filtering
    for zname in ("shift_a.zip", "shift_b.zip"):
        with zipfile.ZipFile(shifts_dir / zname, "w") as zf:
            zf.writestr("shift_meta.json", json.dumps({"shift_id": zname}))
            for p in ds_root.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(tmp_path / "shift_src")))

    report = audit_shifts_incomplete_release(tmp_path / "shifts")
    assert report["zips_scanned"] == 2
    assert report["unique_episodes"] == 2  # deduplicated and shift_meta.json skipped!
    assert report["qc_statuses"]["GOLD"] == 1
    assert report["qc_statuses"]["REVIEW"] == 1
    assert report["incomplete_release_total"] == 1
    assert report["cause_counts"][IncompleteReleaseCause.NON_CONTACT_FINGER_STUCK_BASELINE.value] == 1
    assert report["by_offending_finger"]["Ring-Tip"] == 1


# ---------------------------------------------------------------------------
# 3. Sensor-Health Diagnostics (Dead Taxel / Drift / Stuck Baseline / Zero-Stuck)
# ---------------------------------------------------------------------------


def test_sensor_health_monitor_detects_stuck_baseline_above_1p5n_and_recovers_after_recal():
    """Closes the SafeCalibrationManager abs(fz) < 1.5 blind spot: detects 2.1 N stuck strap baseline."""
    mon = SensorHealthMonitor(
        ("Thumb-Tip", "Little-Tip"),
        config=SensorHealthConfig(steady_window_frames=10, stuck_baseline_fz_n=0.35),
    )
    mon.on_calibrated({"Thumb-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 0.0)})

    # Feed 12 steady resting frames where Little-Tip has drifted to 2.10 N with broad 2-LSB preload (hot<2)
    rep = None
    for _ in range(12):
        rep = mon.update(
            raw_forces_n={"Thumb-Tip": (0.0, 0.0, 0.02), "Little-Tip": (0.0, 0.0, 2.10)},
            raw_taxels_lsb={"Thumb-Tip": _pts(0, 0), "Little-Tip": _pts(2, 40)},
            calibrated_forces_n={"Thumb-Tip": (0.0, 0.0, 0.02), "Little-Tip": (0.0, 0.0, 2.10)},
            calibrated_taxels_lsb={"Thumb-Tip": _pts(0, 0), "Little-Tip": _pts(2, 40)},
        )
    assert rep is not None
    assert rep.status == SensorHealthLevel.DEGRADED
    assert rep.has_stuck_baseline is True
    assert rep.has_drift is True
    assert "alert_stuck_baseline" in rep.alert_keys
    assert "alert_baseline_drift" in rep.alert_keys
    assert rep.per_finger["Little-Tip"].stuck_baseline is True
    assert rep.per_finger["Little-Tip"].stuck_baseline_fz_n == pytest.approx(2.10, abs=0.05)

    # After recalibration, status resets to HEALTHY
    mon.on_calibrated({"Thumb-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 2.10)})
    rep2 = mon.update(
        raw_forces_n={"Thumb-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 2.10)},
        raw_taxels_lsb={"Thumb-Tip": _pts(0, 0), "Little-Tip": _pts(0, 0)},
        calibrated_forces_n={"Thumb-Tip": (0.0, 0.0, 0.0), "Little-Tip": (0.0, 0.0, 0.0)},
        calibrated_taxels_lsb={"Thumb-Tip": _pts(0, 0), "Little-Tip": _pts(0, 0)},
    )
    assert rep2.status == SensorHealthLevel.HEALTHY
    assert rep2.has_stuck_baseline is False


def test_sensor_health_monitor_detects_dead_taxels_and_stuck_constant_taxels():
    cfg = SensorHealthConfig(
        min_active_pinches_for_dead_taxel=3,
        active_finger_peak_lsb=6,
        dead_taxel_warn_ratio=0.25,
        dead_taxel_fault_ratio=0.60,
        stuck_taxel_window_frames=20,
        stuck_taxel_warn_count=4,
    )
    mon = SensorHealthMonitor(("Thumb-Tip",), config=cfg)

    # Simulate 3 pinches where ONLY 20 of 85 taxels ever respond (65/85 = 76% dead -> FAULT),
    # and 5 taxels are stuck constant at 5 LSB across both loaded and unloaded frames.
    def _make_pts(active_lsb: int) -> list[tuple[int, int, int]]:
        pts = [(0, 0, 0)] * 85
        for i in range(20):
            pts[i] = (0, 0, active_lsb)
        for i in range(20, 25):
            pts[i] = (0, 0, 5)  # frozen non-zero taxels!
        return pts

    rep = None
    for _pinch in range(3):
        # 5 loaded frames
        for _ in range(5):
            rep = mon.update(
                raw_forces_n={"Thumb-Tip": (0.0, 0.0, 2.5)},
                raw_taxels_lsb={"Thumb-Tip": _make_pts(12)},
            )
        # 5 unloaded frames
        for _ in range(5):
            rep = mon.update(
                raw_forces_n={"Thumb-Tip": (0.0, 0.0, 0.05)},
                raw_taxels_lsb={"Thumb-Tip": _make_pts(0)},
            )

    assert rep is not None
    f_rep = rep.per_finger["Thumb-Tip"]
    assert f_rep.active_pinches_observed == 3
    assert f_rep.dead_taxel_count == 60  # indices 25..84 never saw signal
    assert f_rep.stuck_constant_taxel_count == 5  # indices 20..24 stuck at 5 LSB
    assert rep.status == SensorHealthLevel.FAULT
    assert "alert_dead_taxel" in rep.alert_keys
    assert "dead_taxels_critical" in f_rep.issues
    assert "stuck_constant_taxels" in f_rep.issues


def test_sensor_health_monitor_detects_zero_stuck_finger_while_peer_loads():
    mon = SensorHealthMonitor(
        ("Thumb-Tip", "Index-Tip"),
        config=SensorHealthConfig(zero_stuck_frames=10, active_peer_fz_n=0.8),
    )
    rep = None
    for _ in range(12):
        rep = mon.update(
            raw_forces_n={"Thumb-Tip": (0.0, 0.0, 2.0), "Index-Tip": (0.0, 0.0, 0.0)},
            raw_taxels_lsb={"Thumb-Tip": _pts(10, 10), "Index-Tip": _pts(0, 0)},
        )
    assert rep is not None
    assert rep.status == SensorHealthLevel.FAULT
    assert rep.per_finger["Index-Tip"].zero_stuck is True
    assert "zero_stuck" in rep.per_finger["Index-Tip"].issues


def test_offline_episode_sensor_health_detects_zero_stuck_and_stuck_baseline():
    ts, raw_wr, _, tax = _make_synthetic_episode(peak_fz=2.5, tail_fz=0.0, idle_stuck_finger=3, idle_stuck_fz=1.9)
    # Finger 2 is exact zero across the whole episode
    raw_wr[:, 2, :] = 0.0
    tax[:, 2, :, :] = 0
    res = analyze_episode_sensor_health(tax, raw_wr, ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"])
    assert res["status"] == SensorHealthLevel.FAULT.value
    assert res["per_finger"]["Middle-Tip"]["zero_stuck"] is True
    assert res["per_finger"]["Ring-Tip"]["stuck_baseline"] is True
