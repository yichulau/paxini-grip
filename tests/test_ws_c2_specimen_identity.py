"""WS-C2 regression tests: toko-bungkus-loaf-potong specimen schema, multi-pack/loaf grouping, and repeat-pinch identity."""
from __future__ import annotations

from pathlib import Path
import pytest

from paxini_grip.batch_collection import BatchCollectionSession, BatchConflictError, BatchTask
from paxini_grip.specimen_identity import (
    CollectionState,
    HierarchicalCollectionStateMachine,
    REQUIRED_SPECIMEN_RECORDING_FIELDS,
    SpecimenIdentity,
    SpecimenIdentityError,
    build_specimen_recording_record,
    format_age_tag,
    format_physical_bag_id,
    group_recordings_by_pack_loaf,
    pack_loaf_group_key,
    parse_age_tag,
    parse_physical_bag_id,
    parse_specimen_identity,
    validate_specimen_recording_record,
    verify_split_disjoint_by_pack_loaf,
)
from paxini_grip.worker_hardware import HardwareFrameSample, SafeCalibrationManager
from paxini_grip.worker_mode import WorkerDatasetSink, WorkerModeController, WorkerQualityConfig


def test_physical_bag_id_toko_bungkus_loaf_potong_and_all_17_required_fields():
    bag_id = format_physical_bag_id("Toko Roti A", "BKG01", "L02", "P03")
    assert bag_id == "toko_roti_a-BKG01-L02-P03"
    assert parse_physical_bag_id(bag_id) == ("toko_roti_a", "BKG01", "L02", "P03")

    ident = SpecimenIdentity.from_bag_id(
        bag_id,
        production_batch_id="BATCH20261231-01",
        storage_duration_hours=24.0,
        pinch_index=2,
    )
    assert ident.bakery_id == "toko_roti_a"
    assert ident.pack_id == "BKG01"
    assert ident.loaf_id == "L02"
    assert ident.slice_id == "P03"
    assert ident.physical_specimen_id == "toko_roti_a-BKG01-L02-P03"
    assert ident.production_batch_id == "BATCH20261231-01"
    assert ident.storage_duration_hours == 24.0
    assert ident.pinch_index == 2
    assert ident.pack_loaf_key == "BKG01/L02"
    assert ident.loaf_group_key == "toko_roti_a/BKG01/L02"
    assert ident.age_tag == "H024"
    assert parse_age_tag(format_age_tag(48.5)) == 48.5

    # Round-trip parse from canonical slash UID and QR KV format
    assert parse_specimen_identity(ident.touch_uid) == ident
    assert parse_specimen_identity(
        "BAG=toko_roti_a-BKG01-L02-P03|BATCH=BATCH20261231-01|AGE_H=24|PINCH=2"
    ) == ident

    rec = build_specimen_recording_record(
        identity=ident,
        session_id="sess_20261231_01",
        operator_id="op_ani",
        glove_id="glove_win_01",
        product_identity="white_sandwich_bread",
        verified_condition="verified_stale",
        label_source="independent_batch_verification",
        calibration_id="cal_20261231_01",
        exploration_action="squeeze",
        split_tag="eval_only",
    )
    # Verify ALL 17 required schema fields are present and valid
    for field in REQUIRED_SPECIMEN_RECORDING_FIELDS:
        assert field in rec and rec[field] not in (None, ""), field
    assert len(REQUIRED_SPECIMEN_RECORDING_FIELDS) == 17
    assert validate_specimen_recording_record(rec) == []
    assert rec["pack_id"] == "BKG01"
    assert rec["split_tag"] == "eval_only"

    # Invalid split_tag and model_prediction label_source must fail closed
    with pytest.raises(SpecimenIdentityError):
        build_specimen_recording_record(
            identity=ident,
            session_id="s1",
            operator_id="op1",
            glove_id="g1",
            product_identity="white_sandwich_bread",
            verified_condition="verified_fresh",
            label_source="independent_batch_verification",
            calibration_id="c1",
            split_tag="validation",  # only train | eval_only allowed
        )
    with pytest.raises(ValueError, match="model_prediction"):
        build_specimen_recording_record(
            identity=ident,
            session_id="s1",
            operator_id="op1",
            glove_id="g1",
            product_identity="white_sandwich_bread",
            verified_condition="verified_fresh",
            label_source="model_prediction",
            calibration_id="c1",
        )


def test_repeat_pinch_paired_ageing_and_multi_operator_keep_same_physical_specimen_id(tmp_path: Path):
    """Repeated pinches, paired ageing (0h/24h/48h/72h), and different operators touching the same piece
    ALL keep the exact same physical_specimen_id, and accepting a recording NEVER auto-increments it.
    """
    sm = HierarchicalCollectionStateMachine(
        tmp_path / "hier",
        worker_id="op_budi",
        session_id="sess_ageing_01",
        glove_id="glove_win_01",
        calibration_id="cal_01",
    )
    assert sm.state == CollectionState.IDLE

    ident = sm.select_batch(
        bakery_id="toko_jkt_01",
        batch_id="B20261231-01",
        pack_id="BKG01",
        loaf_id="L01",
        product_identity="white_sandwich_bread",
        verified_condition="verified_fresh",
        target_pieces=3,
        touches_per_piece=2,
        storage_duration_hours=0.0,
        split_tag="train",
    )
    expected_phys_id = "toko_jkt_01-BKG01-L01-P01"
    assert ident is not None and ident.physical_specimen_id == expected_phys_id

    # Rejected touch does NOT advance pinch_index or physical_specimen_id
    sm.begin_touch()
    rej = sm.complete_touch(accepted=False, episode_id="ep_rej", reject_reason="quality_too_light")
    assert rej.status == "rejected"
    assert sm.active_identity().physical_specimen_id == expected_phys_id
    assert sm.active_identity().pinch_index == 1

    # Accepted repeat pinches 1, 2, AND 3 (even past touches_per_piece=2!) by DIFFERENT operators
    # MUST NEVER auto-increment physical_specimen_id!
    r1 = sm.complete_touch(accepted=True, episode_id="ep_0h_p1", operator_id="op_budi", qc_status="GOLD")
    r2 = sm.complete_touch(accepted=True, episode_id="ep_0h_p2", operator_id="op_siti", qc_status="GOLD")
    r3 = sm.complete_touch(accepted=True, episode_id="ep_0h_p3", operator_id="op_agus", qc_status="GOLD")
    assert [r.identity.physical_specimen_id for r in (r1, r2, r3)] == [expected_phys_id] * 3
    assert [r.identity.pinch_index for r in (r1, r2, r3)] == [1, 2, 3]
    assert [r.operator_id for r in (r1, r2, r3)] == ["op_budi", "op_siti", "op_agus"]
    # Active specimen is STILL the exact same physical_specimen_id!
    assert sm.active_identity().physical_specimen_id == expected_phys_id

    # Paired ageing across 24h -> 48h -> 72h by different operators keeps the EXACT SAME physical_specimen_id
    for hrs, op in ((24.0, "op_siti"), (48.0, "op_budi"), (72.0, "op_dewi")):
        aged_ident = sm.advance_age_checkpoint(hrs)
        assert aged_ident.physical_specimen_id == expected_phys_id
        assert aged_ident.storage_duration_hours == hrs
        assert aged_ident.pinch_index == 1
        rec = sm.complete_touch(
            accepted=True,
            episode_id=f"ep_{int(hrs)}h_p1",
            operator_id=op,
            qc_status="GOLD",
        )
        assert rec.identity.physical_specimen_id == expected_phys_id
        schema_rec = rec.to_schema_record()
        assert validate_specimen_recording_record(schema_rec) == []

    # Undo last touch (72h p1) rolls back pinch_index cleanly while preserving physical_specimen_id
    undone = sm.undo_last_touch(reason="mistake")
    assert undone is not None and undone.status == "undone"
    assert sm.active_identity().physical_specimen_id == expected_phys_id
    assert sm.active_identity().storage_duration_hours == 72.0
    assert sm.active_identity().pinch_index == 1

    # Crash/restart recovery with torn tail line
    sm.begin_touch()
    with sm.journal_path.open("a", encoding="utf-8") as fh:
        fh.write("{corrupt_tail_line\n")
    sm.state_path.unlink()
    restarted = HierarchicalCollectionStateMachine(tmp_path / "hier", worker_id="op_budi")
    assert restarted.skipped_corrupt_lines == 1
    assert restarted.state == CollectionState.PIECE_ACTIVE
    assert restarted.active_identity().physical_specimen_id == expected_phys_id
    assert restarted.active_identity().storage_duration_hours == 72.0
    assert restarted.active_identity().pinch_index == 1

    audit = restarted.leakage_audit()
    assert audit["ok"] is True
    assert audit["unique_pieces"] == 1
    assert audit["longitudinal_pieces"] == 1
    assert audit["multi_operator_pieces"] == 1

    # Batch conflict guard on resume
    with pytest.raises(BatchConflictError):
        restarted.select_batch(
            bakery_id="toko_jkt_01",
            batch_id="B20261231-01",
            product_identity="baguette",
            verified_condition="verified_fresh",
        )


def test_multi_pack_multi_loaf_grouping_prevents_same_loaf_slice_leakage():
    """Slices (potong) from the same pack_id + loaf_id are NOT independent specimens and must group together."""
    # Pack BKG01, Loaf L01: 3 slices (P01, P02, P03) -> MUST all share ONE loaf group
    # Pack BKG01, Loaf L02: 2 slices (P01, P02) -> separate loaf group in same pack
    # Pack BKG02, Loaf L01: 2 slices (P01, P02) -> separate pack group
    specs = [
        ("toko_a-BKG01-L01-P01", "train"),
        ("toko_a-BKG01-L01-P02", "train"),
        ("toko_a-BKG01-L01-P03", "train"),
        ("toko_a-BKG01-L02-P01", "train"),
        ("toko_a-BKG01-L02-P02", "train"),
        ("toko_a-BKG02-L01-P01", "eval_only"),
        ("toko_a-BKG02-L01-P02", "eval_only"),
    ]
    records = [
        build_specimen_recording_record(
            identity=SpecimenIdentity.from_bag_id(bag, production_batch_id="B01", storage_duration_hours=0.0, pinch_index=1),
            session_id="s1",
            operator_id="op1",
            glove_id="glove_win_01",
            product_identity="white_sandwich_bread",
            verified_condition="verified_fresh",
            label_source="independent_batch_verification",
            calibration_id="cal_1",
            split_tag=split,
        )
        for bag, split in specs
    ]

    groups = group_recordings_by_pack_loaf(records)
    assert set(groups.keys()) == {
        pack_loaf_group_key("BKG01", "L01", bakery_id="toko_a"),
        pack_loaf_group_key("BKG01", "L02", bakery_id="toko_a"),
        pack_loaf_group_key("BKG02", "L01", bakery_id="toko_a"),
    }
    assert len(groups["toko_a/BKG01/L01"]) == 3
    assert len(groups["toko_a/BKG01/L02"]) == 2
    assert len(groups["toko_a/BKG02/L01"]) == 2

    # Clean split (disjoint by pack_id + loaf_id) passes
    clean_audit = verify_split_disjoint_by_pack_loaf(records)
    assert clean_audit["ok"] is True
    assert clean_audit["total_loaf_groups"] == 3

    # Putting slice P03 of BKG01/L01 into eval_only while P01/P02 are in train MUST be flagged as leakage!
    leaky_records = list(records)
    leaky_records[2] = dict(leaky_records[2], split_tag="eval_only")
    leaky_audit = verify_split_disjoint_by_pack_loaf(leaky_records)
    assert leaky_audit["ok"] is False
    assert "toko_a/BKG01/L01" in leaky_audit["leaking_loaf_groups"]


def test_recorded_fixture_regression_worker_controller_preserves_physical_specimen_id(tmp_path: Path):
    """End-to-end replay through WorkerModeController + WorkerDatasetSink + HierarchicalCollectionStateMachine."""
    fingers = ("Thumb-Tip", "Index-Tip")
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_reg")
    hierarchy = HierarchicalCollectionStateMachine(
        tmp_path / "hierarchy",
        worker_id="op_reg",
        session_id="sess_reg_01",
        glove_id="glove_win_01",
        calibration_id="cal_reg_01",
    )
    sink = WorkerDatasetSink(tmp_path / "shift", device_id="dev_reg", run_qc=True)
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)

    ctrl = WorkerModeController(
        session,
        lang="id",
        calibration=cal,
        quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
        episode_sink=sink,
        hierarchy=hierarchy,
    )
    ctrl.on_glove_connected(fingers, glove_config_id="gen4_2finger_170", ports=("/dev/fake0",), now=0.0)

    def _pts(lsb: int, n_hot: int = 8) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * n_hot + [(0, 0, 0)] * (85 - n_hot)

    t = 0.02
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={"Thumb-Tip": (0.0, 0.0, 0.02), "Index-Tip": (0.0, 0.0, 0.01)},
                distributed_lsb={"Thumb-Tip": _pts(0, 0), "Index-Tip": _pts(0, 0)},
            ),
            now=t,
        )
        t += 0.02
    ctrl.tick(t + 0.1)
    t += 0.12

    task = BatchTask(
        batch_id="B20261231-09",
        product="white_sandwich_bread",
        verified_condition="verified_fresh",
        target_specimens=10,
    )
    session.select_batch(task)
    hierarchy.select_batch(
        bakery_id="toko_sby_02",
        batch_id="B20261231-09",
        pack_id="BKG04",
        loaf_id="L01",
        product_identity="white_sandwich_bread",
        verified_condition="verified_fresh",
        target_pieces=5,
        touches_per_piece=2,
        storage_duration_hours=0.0,
    )
    ctrl._enter_idle()

    def _replay_pinch(start_t: float, scale: float = 1.0) -> float:
        cur_t = start_t
        profile = [x * scale for x in (0.6, 1.2, 1.8, 2.4, 2.6, 2.5, 2.4, 2.3, 2.1, 1.6, 1.0, 0.5)] + [0.02] * 12
        for fz in profile:
            lsb = int(round(10 * scale)) if fz >= 0.4 else 0
            hot = 10 if fz >= 0.4 else 0
            ctrl.process_frame(
                HardwareFrameSample(
                    timestamp_s=cur_t,
                    forces_n={"Thumb-Tip": (0.1, 0.0, fz), "Index-Tip": (-0.1, 0.0, fz * 0.95)},
                    distributed_lsb={"Thumb-Tip": _pts(lsb, hot), "Index-Tip": _pts(lsb, hot)},
                ),
                now=cur_t,
            )
            cur_t += 0.03
        ctrl.tick(cur_t + 0.1)
        return cur_t + 0.12

    # Repeat pinches 1 & 2 on the SAME piece toko_sby_02-BKG04-L01-P01 (NEVER auto-increments!)
    saved_ids: list[tuple[str, int]] = []
    for scale in (1.0, 1.12):
        t = _replay_pinch(t, scale=scale)
        assert sink.last_saved_meta is not None
        assert sink.last_qc_status == "GOLD"
        saved_ids.append((str(sink.last_saved_meta["physical_specimen_id"]), int(sink.last_saved_meta["pinch_index"])))

    assert saved_ids == [
        ("toko_sby_02-BKG04-L01-P01", 1),
        ("toko_sby_02-BKG04-L01-P01", 2),
    ]
    # Active piece stays on P01 until operator explicitly selects next slice/loaf/pack
    assert hierarchy.active_identity().physical_specimen_id == "toko_sby_02-BKG04-L01-P01"

    # Explicit operator switch to slice P02 of the SAME loaf (same pack_id + loaf_id group!)
    hierarchy.select_physical_bag("toko_sby_02-BKG04-L01-P02")
    t = _replay_pinch(t, scale=1.25)
    assert sink.last_qc_status == "GOLD"
    assert sink.last_saved_meta["physical_specimen_id"] == "toko_sby_02-BKG04-L01-P02"
    assert sink.last_saved_meta["pinch_index"] == 1
    assert sink.last_saved_meta["pack_id"] == "BKG04"
    assert sink.last_saved_meta["loaf_id"] == "L01"
    assert hierarchy.leakage_audit()["unique_loaf_groups"] == 1
    assert hierarchy.leakage_audit()["unique_pieces"] == 2
