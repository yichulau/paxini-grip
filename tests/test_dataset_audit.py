"""Tests for paxini_grip.dataset_audit incremental sync, reconciliation, and CLI."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from paxini_grip.cli import build_parser
from paxini_grip.dataset_audit import (
    render_audit_markdown,
    run_incremental_audit,
)
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation


def _make_npz_bytes(n_frames: int = 30, n_fingers: int = 4, peak_fz: float = 3.0) -> bytes:
    buf = io.BytesIO()
    ts = np.linspace(0.0, n_frames / 91.0, n_frames, dtype=np.float64)
    tax = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.int16)
    tax[n_frames // 2, 0, 0, 2] = int(peak_fz * 10)
    # Put actual peak_fz in raw taxel sum so peak_fz_n > 0.15
    tax[n_frames // 2, 0, 0, 2] = max(2, int(round(peak_fz)))
    wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    wr[n_frames // 2, 0, 2] = float(peak_fz)
    met = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    np.savez_compressed(buf, timestamps_s=ts, tactile_taxels=tax, resultant_wrench=wr, contact_metrics=met)
    return buf.getvalue()


def _make_episode_meta(
    *,
    ep_id: str,
    sha: str,
    qc_status: str,
    product: str,
    freshness: str,
    device_id: str,
    batch_id: str,
    specimen_id: str,
    recorded_at_utc: str,
    finger_names: list[str],
    reason_codes: list[str] | None = None,
    legacy_missing_wcr: bool = False,
) -> dict:
    is_gold = qc_status == "GOLD"
    base = {
        "schema": "paxini_tactile_episode_v2",
        "episode_id": ep_id,
        "timestamp": recorded_at_utc,
        "recorded_at_utc": recorded_at_utc,
        "device_id": device_id,
        "operator_id": device_id,
        "worker_id": device_id,
        "device_pseudonym": f"dev_{device_id}",
        "operator_pseudonym": f"op_{device_id}",
        "session_id": f"{recorded_at_utc[:10].replace('-', '')}_{device_id}",
        "batch_id": batch_id,
        "task_id": "T201",
        "physical_specimen_id": specimen_id,
        "specimen_index": 1,
        "product_id": product,
        "product_identity": product if is_gold else None,
        "freshness": freshness if (is_gold and not legacy_missing_wcr) else None,
        "ground_truth_label": freshness,
        "verified_condition": freshness,
        "ground_truth_source": "preassigned_task_schedule" if is_gold else "unlabelled",
        "label_source": "preassigned_task_schedule" if is_gold else "unlabelled",
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "raw_tactile_sha256": sha,
        "content_sha256": sha,
        "active_contact_tactile_sha256": hashlib.sha256(f"active:{sha}".encode()).hexdigest(),
        "finger_names": finger_names,
        "glove_configuration": {
            "hardware": "paxini_gen4",
            "n_fingers": len(finger_names),
            "n_taxels_per_finger": 85,
            "total_taxels": len(finger_names) * 85,
        },
        "finger_configuration": {
            "finger_names": finger_names,
            "n_fingers": len(finger_names),
        },
        "calibration_and_sensor_health": {
            "calibration_id": "cal_test_01",
            "dead_finger_flags": {f: False for f in finger_names},
            "active_taxel_count": len(finger_names) * 85,
            "firmware_version": "unknown",
            "driver_version": "0.1.0",
            "calibration_valid": True,
        },
        "calibration_id": "cal_test_01",
        "site_id": "bakery_line_a",
        "notes": "",
        "verified_by": "",
        "software_version": "0.1.0",
        "n_frames": 30,
        "duration_s": 1.5,
        "trust_tier": qc_status,
        "excluded_from_training": False,
        "data_quality_status": {
            "status": qc_status,
            "reason_codes": list(reason_codes or []),
            "training_eligible": is_gold,
            "diagnostics": {
                "n_frames": 30,
                "contact_duration_s": 4.55 if "unusable_contact_duration" in (reason_codes or []) else 1.5,
                "peak_fz_n": 3.0,
                "tail_fz_n": 1.5 if "incomplete_release" in (reason_codes or []) else 0.2,
                "max_jerk_n_per_s": 400.0 if "excessive_movement_artefacts" in (reason_codes or []) else 20.0,
                "max_sampling_gap_s": 0.12 if "abnormal_sampling_gaps" in (reason_codes or []) else 0.016,
            },
        },
        "calibrated_wrench_n": [[0.0, 0.0, 0.0]] * 10,
    }
    if not legacy_missing_wcr:
        base["worker_collection_record"] = {
            "schema": "paxini_worker_collection_v2",
            "schema_version": "2.0.0",
            "physical_specimen_id": specimen_id,
            "original_recording_id": ep_id,
            "product_identity": product if is_gold else None,
            "freshness": freshness if is_gold else None,
            "batch_id": batch_id,
            "operator_pseudonym": f"op_{device_id}",
            "device_pseudonym": f"dev_{device_id}",
            "label_source": "preassigned_task_schedule" if is_gold else "unlabelled",
            "provenance": {
                "source_provenance": "original_physical",
                "original_source_provenance": "original_physical",
                "raw_tactile_sha256": sha,
            },
            "raw_tactile_measurements": {"raw_tactile_sha256": sha},
            "calibration_and_sensor_health": base["calibration_and_sensor_health"],
            "label_corrections": [],
        }
        base["training_eligibility_by_task"] = {
            "product_identity": {"eligible": is_gold, "reasons": []},
            "freshness": {"eligible": is_gold, "reasons": []},
        }
    return base


def _write_shift_zip(
    zip_path: Path,
    *,
    worker_id: str,
    packed_at_utc: str,
    episodes: list[tuple[str, dict, bytes]],
    corrections: list[dict] | None = None,
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_eps = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "shift_meta.json",
            json.dumps(
                {
                    "worker_id": worker_id,
                    "shift_id": zip_path.stem,
                    "mode": "worker_batch",
                    "packed_at_utc": packed_at_utc,
                    "episode_count": len(episodes),
                }
            ),
        )
        for rel_prefix, meta, npz_bytes in episodes:
            bucket_dir = (
                "episodes"
                if meta["data_quality_status"]["status"] == "GOLD"
                else f"quarantine/{meta['data_quality_status']['status'].lower()}"
            )
            ep_id = meta["episode_id"]
            npz_rel = f"{rel_prefix}/{bucket_dir}/{ep_id}.npz"
            meta_rel = f"{rel_prefix}/{bucket_dir}/{ep_id}_meta.json"
            zf.writestr(npz_rel, npz_bytes)
            zf.writestr(meta_rel, json.dumps(meta))
            manifest_eps.append(
                {
                    "episode_id": ep_id,
                    "raw_tactile_sha256": meta["raw_tactile_sha256"],
                    "npz_file": f"{bucket_dir}/{ep_id}.npz",
                    "meta_file": f"{bucket_dir}/{ep_id}_meta.json",
                }
            )
        # Write manifest per prefix
        by_prefix: dict[str, list[dict]] = {}
        for (rel_prefix, _, _), me in zip(episodes, manifest_eps):
            by_prefix.setdefault(rel_prefix, []).append(me)
        for pref, eps in by_prefix.items():
            zf.writestr(f"{pref}/manifest.json", json.dumps({"episodes": eps}))
        if corrections:
            zf.writestr(
                f"{episodes[0][0]}/corrections.jsonl",
                "\n".join(json.dumps(c) for c in corrections) + "\n",
            )


def test_incremental_audit_caches_and_computes_deltas(tmp_path: Path):
    snap = tmp_path / "hf_snap"
    state_file = tmp_path / "audit_state.json"

    f4 = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    f3 = ["Index-Tip", "Middle-Tip", "Little-Tip"]

    sha1 = hashlib.sha256(b"ep1").hexdigest()
    sha2 = hashlib.sha256(b"ep2").hexdigest()
    sha3 = hashlib.sha256(b"ep3").hexdigest()
    sha4 = hashlib.sha256(b"ep4").hexdigest()

    ep1 = _make_episode_meta(
        ep_id="ep_0001",
        sha=sha1,
        qc_status="GOLD",
        product="croissant",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B1",
        specimen_id="B1-S0001",
        recorded_at_utc="2026-12-30T05:00:00+00:00",
        finger_names=f4,
    )
    ep2 = _make_episode_meta(
        ep_id="ep_0002",
        sha=sha2,
        qc_status="REVIEW",
        product="soft_bun",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B1",
        specimen_id="B1-S0002",
        recorded_at_utc="2026-12-30T05:01:00+00:00",
        finger_names=f4,
        reason_codes=["incomplete_release"],
    )
    ep3 = _make_episode_meta(
        ep_id="ep_0003",
        sha=sha3,
        qc_status="GOLD",
        product="white_sandwich_bread",
        freshness="verified_stale",
        device_id="glove_win_02",
        batch_id="B1",
        specimen_id="B1-S0003",
        recorded_at_utc="2026-12-30T05:02:00+00:00",
        finger_names=f3,
        legacy_missing_wcr=True,
    )

    _write_shift_zip(
        snap / "shifts" / "2026-12-30" / "20261230_glove_win_02.zip",
        worker_id="glove_win_02",
        packed_at_utc="2026-12-30T06:00:00+00:00",
        episodes=[
            ("indextip_middletip_ringtip_littletip", ep1, _make_npz_bytes(30, 4, 3.0)),
            ("indextip_middletip_ringtip_littletip", ep2, _make_npz_bytes(30, 4, 2.0)),
            ("indextip_middletip_littletip", ep3, _make_npz_bytes(30, 3, 2.5)),
        ],
    )

    # Run 1: scans 1 zip (with explicit compatibility confirmation for test batches B1/B2)
    test_compat = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="qa_reviewer_test",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_dataset_audit",
        allowed_batch_ids=frozenset({"b1", "b2"}),
    )
    r1 = run_incremental_audit(
        snapshot_dir=snap,
        revision="rev_aaa",
        state_file=state_file,
        training_cutoff_packed_at="2026-12-30T07:05:07.558+00:00",
        worker_compatibility=test_compat,
    )
    assert r1["sync_stats"]["newly_scanned_zips"] == 1
    assert r1["sync_stats"]["reused_cached_zips"] == 0
    assert r1["summary"]["total_recordings"] == 3
    assert r1["summary"]["gold"] == 2
    assert r1["summary"]["review"] == 1
    assert r1["summary"]["rejected"] == 0
    assert r1["integrity_checks"]["eligible_joint_bakery_6class_gold"] == 2
    assert r1["integrity_checks"]["npz_verification"]["fingers_by_qc_status"]["GOLD"] == {"3": 1, "4": 1}
    assert r1["incremental_delta"] is None

    # Add a second shift zip (cumulative containing ep1 + new ep4 REJECTED + post-cutoff ep5 GOLD)
    sha5 = hashlib.sha256(b"ep5").hexdigest()
    ep4 = _make_episode_meta(
        ep_id="ep_0004",
        sha=sha4,
        qc_status="REJECTED",
        product="soft_bun",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B2",
        specimen_id="B2-S0001",
        recorded_at_utc="2026-12-31T01:00:00+00:00",
        finger_names=f4,
        reason_codes=["unusable_contact_duration", "incomplete_release"],
    )
    ep5 = _make_episode_meta(
        ep_id="ep_0005",
        sha=sha5,
        qc_status="GOLD",
        product="soft_bun",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B2",
        specimen_id="B2-S0002",
        recorded_at_utc="2026-12-31T01:01:00+00:00",
        finger_names=f4,
    )
    _write_shift_zip(
        snap / "shifts" / "2026-12-31" / "20261231_glove_win_02.zip",
        worker_id="glove_win_02",
        packed_at_utc="2026-12-31T02:00:00+00:00",
        episodes=[
            ("indextip_middletip_ringtip_littletip", ep1, _make_npz_bytes(30, 4, 3.0)),
            ("indextip_middletip_ringtip_littletip", ep4, _make_npz_bytes(30, 4, 2.0)),
            ("indextip_middletip_ringtip_littletip", ep5, _make_npz_bytes(30, 4, 3.5)),
        ],
    )

    # Run 2: ONLY scans the 1 new zip and reuses the 1 cached zip!
    r2 = run_incremental_audit(
        snapshot_dir=snap,
        revision="rev_bbb",
        state_file=state_file,
        training_cutoff_packed_at="2026-12-30T07:05:07.558+00:00",
        worker_compatibility=test_compat,
    )
    assert r2["sync_stats"]["newly_scanned_zips"] == 1
    assert r2["sync_stats"]["reused_cached_zips"] == 1
    assert r2["summary"]["total_recordings"] == 5
    assert r2["summary"]["gold"] == 3
    assert r2["summary"]["review"] == 1
    assert r2["summary"]["rejected"] == 1
    assert r2["training_cutoff_analysis"]["gold_at_or_before_cutoff"] == 2
    assert r2["training_cutoff_analysis"]["gold_after_cutoff"] == 1
    assert r2["incremental_delta"]["delta_gold"] == 1
    assert r2["incremental_delta"]["delta_rejected"] == 1
    assert r2["incremental_delta"]["delta_gold_by_class"] == {"soft_bun|verified_fresh": 1}
    assert "None|None" not in r2["qc_breakdown"]["by_class"]
    assert r2["qc_breakdown"]["by_class"]["soft_bun|verified_fresh"]["REVIEW"] == 1
    assert r2["qc_breakdown"]["by_class"]["soft_bun|verified_fresh"]["REJECTED"] == 1

    md = render_audit_markdown(r2)
    assert "Incremental Delta Since Previous Audit" in md
    assert "incomplete_release" in md
    assert "unusable_contact_duration" in md


def test_dataset_audit_cli_subcommand_registered():
    parser = build_parser()
    args = parser.parse_args(["dataset-audit", "--revision", "deadbeef", "--skip-npz-verify"])
    assert args.cmd == "dataset-audit"
    assert args.revision == "deadbeef"
    assert args.skip_npz_verify is True


def test_incremental_upload_processor_skips_cached_zips_and_reconciles_lightsail(tmp_path: Path, monkeypatch):
    """Prove newly uploaded shift zips are scanned incrementally without re-scanning cached archives,
    computing exact delta counts and Lightsail sync reconciliation totals."""
    import paxini_grip.dataset_audit as da

    snap = tmp_path / "hf_snap"
    state_file = tmp_path / "audit_state.json"
    f4 = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]

    # Create a tiny legacy paper_bag_joint_391.zip (2 episodes, 2 sample_ids) to test Lightsail reconciliation
    legacy_zip = snap / "paper_bag_joint_391.zip"
    legacy_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(legacy_zip, "w") as zf:
        zf.writestr(
            "merged_manifest.json",
            json.dumps(
                {
                    "class_counts": {"flaky_croissant": 1, "fresh_soft_bun": 1},
                    "trust_tier_counts": {"GOLD": 2},
                    "episodes": [
                        {
                            "episode_id": "leg_01",
                            "content_sha256": hashlib.sha256(b"leg1").hexdigest(),
                            "split": "train",
                            "sample_id": "S_LEG_1",
                            "finger_names": f4,
                            "source_dataset": "legacy",
                        },
                        {
                            "episode_id": "leg_02",
                            "content_sha256": hashlib.sha256(b"leg2").hexdigest(),
                            "split": "test",
                            "sample_id": "S_LEG_2",
                            "finger_names": ["Thumb-Tip", "Index-Tip"],
                            "source_dataset": "legacy",
                        },
                    ],
                }
            ),
        )

    sha1 = hashlib.sha256(b"inc_ep1").hexdigest()
    sha2 = hashlib.sha256(b"inc_ep2").hexdigest()
    sha3 = hashlib.sha256(b"inc_ep3").hexdigest()

    ep1 = _make_episode_meta(
        ep_id="ep_0001",
        sha=sha1,
        qc_status="GOLD",
        product="croissant",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B20261229-LAPTOPV2-CROIS-FRESH-R1",
        specimen_id="B20261229-LAPTOPV2-CROIS-FRESH-R1-S0001",
        recorded_at_utc="2026-12-29T06:00:00+00:00",
        finger_names=f4,
    )
    _write_shift_zip(
        snap / "shifts" / "2026-12-29" / "20261229_glove_win_02_001.zip",
        worker_id="glove_win_02",
        packed_at_utc="2026-12-29T06:10:00+00:00",
        episodes=[("indextip_middletip_ringtip_littletip", ep1, _make_npz_bytes(30, 4, 3.0))],
    )

    scanned_zips: list[str] = []
    orig_scan = da._scan_shift_zip

    def _spy_scan(*args, **kwargs):
        scanned_zips.append(str(kwargs.get("rel_zip") or args[0]))
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(da, "_scan_shift_zip", _spy_scan)

    # Initial sync: scans 1 shift zip
    r1 = run_incremental_audit(
        snapshot_dir=snap,
        revision="rev_001",
        state_file=state_file,
        training_cutoff_packed_at="2026-12-30T07:05:07.558+00:00",
    )
    assert scanned_zips == ["shifts/2026-12-29/20261229_glove_win_02_001.zip"]
    assert r1["lightsail_sync_reconciliation"]["total_archives"] == 2
    assert r1["lightsail_sync_reconciliation"]["deduplicated_gold_episodes_total"] == 3
    assert r1["lightsail_sync_reconciliation"]["combined_unique_specimens_total"] == 3
    assert r1["lightsail_sync_reconciliation"]["cumulative_raw_manifest_rows"] == 3

    # Simulate a brand-new HF shift upload (cumulative containing ep1 + new GOLD ep2 + new REVIEW ep3)
    ep2 = _make_episode_meta(
        ep_id="ep_0002",
        sha=sha2,
        qc_status="GOLD",
        product="soft_bun",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B20261229-LAPTOPV2-SOFT-FRESH-R2",
        specimen_id="B20261229-LAPTOPV2-SOFT-FRESH-R2-S0001",
        recorded_at_utc="2026-12-31T01:00:00+00:00",
        finger_names=f4,
    )
    ep3 = _make_episode_meta(
        ep_id="ep_0003",
        sha=sha3,
        qc_status="REVIEW",
        product="soft_bun",
        freshness="verified_fresh",
        device_id="glove_win_02",
        batch_id="B20261229-LAPTOPV2-SOFT-FRESH-R2",
        specimen_id="B20261229-LAPTOPV2-SOFT-FRESH-R2-S0002",
        recorded_at_utc="2026-12-31T01:01:00+00:00",
        finger_names=f4,
        reason_codes=["incomplete_release"],
    )
    _write_shift_zip(
        snap / "shifts" / "2026-12-31" / "20261231_glove_win_02_002.zip",
        worker_id="glove_win_02",
        packed_at_utc="2026-12-31T01:10:00+00:00",
        episodes=[
            ("indextip_middletip_ringtip_littletip", ep1, _make_npz_bytes(30, 4, 3.0)),
            ("indextip_middletip_ringtip_littletip", ep2, _make_npz_bytes(30, 4, 3.2)),
            ("indextip_middletip_ringtip_littletip", ep3, _make_npz_bytes(30, 4, 2.5)),
        ],
    )

    scanned_zips.clear()
    r2 = run_incremental_audit(
        snapshot_dir=snap,
        revision="rev_002",
        state_file=state_file,
        training_cutoff_packed_at="2026-12-30T07:05:07.558+00:00",
    )
    # CRITICAL: Only the newly uploaded shift zip was scanned; cached zip was NOT re-scanned!
    assert scanned_zips == ["shifts/2026-12-31/20261231_glove_win_02_002.zip"]
    assert r2["sync_stats"]["newly_scanned_zips"] == 1
    assert r2["sync_stats"]["reused_cached_zips"] == 1
    assert r2["incremental_delta"]["delta_total_recordings"] == 2
    assert r2["incremental_delta"]["delta_gold"] == 1
    assert r2["incremental_delta"]["delta_review"] == 1
    assert r2["incremental_delta"]["delta_rejected"] == 0
    assert r2["incremental_delta"]["delta_gold_unique_specimens"] == 1
    assert r2["incremental_delta"]["delta_gold_by_class"] == {"soft_bun|verified_fresh": 1}
    # Lightsail reconciliation updates cleanly: 2 shift zips + 1 legacy = 3 archives; 1+3 shift manifest rows + 2 legacy = 6
    ls2 = r2["lightsail_sync_reconciliation"]
    assert ls2["total_archives"] == 3
    assert ls2["cumulative_raw_manifest_rows"] == 6
    assert ls2["deduplicated_gold_episodes_total"] == 4
    assert ls2["combined_unique_specimens_total"] == 4
    assert ls2["gen5_pre_cutoff_episodes"] == 1
    assert "Lightsail Fixed Sync Reconciliation" in render_audit_markdown(r2)
