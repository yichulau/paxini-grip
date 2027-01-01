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


def test_hierarchy_refuses_recording_without_explicit_bag_id_and_preserves_sink_ids_and_p1_p2_p3(tmp_path: Path):
    """When hierarchy is attached:
    1. No fallback to auto-incrementing next_specimen_id when no explicit bag ID is selected.
    2. WorkerDatasetSink prefers meta['physical_specimen_id'] and preserves hierarchy session_id/operator_id.
    3. Exploration actions P1 / P2 / P3 are recorded distinctly (not hardcoded to 'squeeze').
    """
    fingers = ("Thumb-Tip", "Index-Tip")
    session = BatchCollectionSession(tmp_path / "batch", worker_id="op_default")
    hierarchy = HierarchicalCollectionStateMachine(
        tmp_path / "hierarchy",
        worker_id="op_hier_ani",
        session_id="sess_hier_custom_99",
        glove_id="glove_win_02",
        calibration_id="cal_hier_01",
    )
    sink = WorkerDatasetSink(
        tmp_path / "shift",
        device_id="dev_02",
        session_id="sess_sink_default_should_not_overwrite",
        run_qc=True,
    )
    cal = SafeCalibrationManager(min_samples=5, min_duration_s=0.05)
    ctrl = WorkerModeController(
        session,
        lang="id",
        calibration=cal,
        quality=WorkerQualityConfig(min_pinch_s=0.25, release_debounce_s=0.10, feedback_hold_s=0.05),
        episode_sink=sink,
        hierarchy=hierarchy,
    )
    ctrl.on_glove_connected(fingers, now=0.0)

    def _pts(lsb: int, n_hot: int = 8) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * n_hot + [(0, 0, 0)] * (85 - n_hot)

    t = 0.02
    for _ in range(10):
        ctrl.process_frame(
            HardwareFrameSample(
                timestamp_s=t,
                forces_n={"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)},
                distributed_lsb={"Thumb-Tip": _pts(0, 0), "Index-Tip": _pts(0, 0)},
            ),
            now=t,
        )
        t += 0.02
    ctrl.tick(t + 0.1)
    t += 0.12

    # Select batch via scan WITHOUT any physical bag ID -> hierarchy.active_identity() MUST stay None
    ctrl.handle_scan("PROD=white_sandwich_bread|BATCH=B20261231-55|COND=verified_fresh|TARGET=20", now=t)
    assert hierarchy.active_identity() is None
    assert ctrl.hud_snapshot().next_specimen_id is None  # NEVER falls back to B20261231-55-S0001!

    def _pinch(start_t: float, scale: float) -> float:
        cur_t = start_t
        prof = [x * scale for x in (0.6, 1.3, 2.0, 2.5, 2.6, 2.4, 2.2, 1.8, 1.2, 0.6)] + [0.01] * 10
        for fz in prof:
            lsb = int(round(11 * scale)) if fz >= 0.4 else 0
            hot = 10 if fz >= 0.4 else 0
            ctrl.process_frame(
                HardwareFrameSample(
                    timestamp_s=cur_t,
                    forces_n={"Thumb-Tip": (0.05, 0.0, fz), "Index-Tip": (-0.05, 0.0, fz * 0.92)},
                    distributed_lsb={"Thumb-Tip": _pts(lsb, hot), "Index-Tip": _pts(lsb, hot)},
                ),
                now=cur_t,
            )
            cur_t += 0.03
        ctrl.tick(cur_t + 0.1)
        return cur_t + 0.12

    # Attempt pinch BEFORE selecting an explicit toko-bungkus-loaf-potong bag ID -> MUST NOT record!
    t = _pinch(t, 1.0)
    assert sink.last_saved_meta is None
    assert session.progress().accepted == 0

    # Now scan explicit bag ID toko_jkt-BKG09-L03-P02 and record distinct P1, P2, P3 exploration actions
    ctrl.handle_scan("toko_jkt-BKG09-L03-P02", now=t)
    assert hierarchy.active_identity().physical_specimen_id == "toko_jkt-BKG09-L03-P02"

    recorded_actions: list[str] = []
    recorded_phys_ids: list[str] = []
    for idx, act in enumerate(("P1", "P2", "P3"), start=1):
        ctrl.set_exploration_action(act)
        t = _pinch(t, 1.0 + 0.12 * idx)
        assert sink.last_saved_meta is not None
        assert sink.last_qc_status == "GOLD"
        recorded_actions.append(str(sink.last_saved_meta["exploration_action"]))
        recorded_phys_ids.append(str(sink.last_saved_meta["physical_specimen_id"]))
        # Sink MUST preserve hierarchy session_id and physical_specimen_id without overwriting!
        assert sink.last_saved_meta["session_id"] == "sess_hier_custom_99"
        assert sink.last_saved_meta["operator_id"] == "op_default"

    assert recorded_actions == ["P1", "P2", "P3"]
    assert recorded_phys_ids == ["toko_jkt-BKG09-L03-P02"] * 3
    assert [tr.exploration_action for tr in hierarchy.touches()] == ["P1", "P2", "P3"]


def test_run_worker_mode_live_path_wires_hierarchy_and_keeps_one_physical_specimen_id(
    tmp_path: Path, monkeypatch
):
    """End-to-end test through the REAL `run_worker_mode` construction path proving:
    - `HierarchicalCollectionStateMachine` is constructed and passed to `WorkerModeController`.
    - Two accepted pinches on the same explicit `toko-bungkus-loaf-potong` bag ID keep ONE
      `physical_specimen_id` on disk (with `pinch_index` 1 and 2) instead of auto-incrementing.
    """
    import json
    import paxini_grip.rerun_ui as ui
    import paxini_grip.tactile_mapper as tm
    import paxini_grip.worker_hardware as wh
    import paxini_grip.worker_mode as wm

    def headless(rr, app_id, *, spawn, no_viewer):
        rr.init(app_id, spawn=False)
        rr.memory_recording()

    zero_pts = [(0, 0, 0)] * 85

    def _hot_pts(lsb: int) -> list[tuple[int, int, int]]:
        return [(0, 0, lsb)] * 10 + [(0, 0, 0)] * 75

    # Build scripted sequence of real-shaped board frames:
    # 1. Open-hand calibration frames (~1.2s at ~30ms per step)
    # 2. Pinch #1 (scale 1.0, ~0.55s contact + release)
    # 3. Idle gap (feedback hold)
    # 4. Pinch #2 (scale 1.2, distinct raw tactile SHA-256, ~0.55s contact + release)
    scripted: list[tuple[dict[str, tuple[float, float, float]], dict[str, list[tuple[int, int, int]]]]] = []
    for _ in range(35):
        scripted.append(
            ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
        )
    for scale in (1.0, 1.2):
        # Idle gap before pinch (allows feedback hold to finish)
        for _ in range(55):
            scripted.append(
                ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
            )
        # Contact ramp + hold + unload
        for fz in [x * scale for x in (0.7, 1.3, 2.0, 2.5, 2.6, 2.5, 2.4, 2.2, 1.8, 1.3, 0.8, 0.5)]:
            pts = _hot_pts(int(round(10 * scale)))
            scripted.append(
                ({"Thumb-Tip": (0.05, 0.0, fz), "Index-Tip": (-0.05, 0.0, fz * 0.95)}, {"Thumb-Tip": pts, "Index-Tip": pts})
            )
        # Clean release tail
        for _ in range(15):
            scripted.append(
                ({"Thumb-Tip": (0.0, 0.0, 0.01), "Index-Tip": (0.0, 0.0, 0.01)}, {"Thumb-Tip": zero_pts, "Index-Tip": zero_pts})
            )

    class _FakeBoardWorker:
        port = "/dev/fake_paxini_0"
        firmware = "ADAPTER_FW02.40"
        error = None

        def __init__(self) -> None:
            self._seq = 0

        def snapshot(self):
            idx = min(self._seq, len(scripted) - 1)
            forces, dist = scripted[idx]
            if self._seq < len(scripted):
                self._seq += 1
            return (self._seq, forces, dist)

        def snapshot_faults(self):
            return ()

        def close(self) -> None:
            pass

    fake_worker = _FakeBoardWorker()
    captured_controllers: list[wm.WorkerModeController] = []
    orig_ctrl_init = wm.WorkerModeController.__init__

    def _capture_ctrl(self, *a, **kw):
        # Shorten calibration min_duration_s & feedback_hold_s only for fast deterministic test clock
        orig_ctrl_init(self, *a, **kw)
        self.calibration.min_samples = 5
        self.calibration.min_duration_s = 0.05
        self.cfg = WorkerQualityConfig(
            min_pinch_s=0.25,
            release_debounce_s=0.10,
            feedback_hold_s=0.05,
            guided_hold_s=0.0,
        )
        captured_controllers.append(self)

    # Deterministic monotonic clock advancing 0.03s per loop iteration so the test finishes in <0.5s
    clock_state = {"t": 0.0}

    def _fake_monotonic() -> float:
        clock_state["t"] += 0.03
        return clock_state["t"]

    monkeypatch.setattr(ui, "_connect_or_spawn_rerun", headless)
    monkeypatch.setattr(tm, "detect_paxini_ports", lambda: ["/dev/fake_paxini_0"])
    monkeypatch.setattr(
        tm,
        "_open_boards",
        lambda ports, baud, cal: (
            [fake_worker],
            [("Thumb-Tip", "thumb_tip"), ("Index-Tip", "index_tip")],
            {"Thumb-Tip": (fake_worker, "Thumb-Tip"), "Index-Tip": (fake_worker, "Index-Tip")},
            {"Thumb-Tip": 85, "Index-Tip": 85},
        ),
    )
    monkeypatch.setattr(wh, "list_ports", lambda: [])
    monkeypatch.setattr(wm.WorkerModeController, "__init__", _capture_ctrl)
    monkeypatch.setattr(wm.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(wm.time, "sleep", lambda _s: None)

    bag_id = "toko_live_01-BKG05-L02-P01"
    rc = wm.run_worker_mode(
        worker_home=tmp_path / "live_home",
        no_sync=True,
        audio=False,
        controls=False,
        language_selector=False,
        lang="id",
        batch_qr="PROD=white_sandwich_bread|BATCH=B20261231-LIVE|COND=verified_fresh|TARGET=20",
        physical_bag_id=bag_id,
        exploration_action="P2",
        expected_fingers=("Thumb-Tip", "Index-Tip"),
        duration=25.0,
    )
    assert rc == 0
    assert captured_controllers and captured_controllers[0].hierarchy is not None

    # Inspect persisted episode _meta.json files on disk under WorkerPaths.shifts_dir
    from paxini_grip.worker_lifecycle import WorkerPaths

    shifts_dir = WorkerPaths.resolve(tmp_path / "live_home").shifts_dir
    meta_files = sorted(
        p for p in shifts_dir.rglob("*_meta.json")
        if p.name != "shift_meta.json"
    )
    assert len(meta_files) == 2, f"Expected 2 recorded pinches, got {len(meta_files)}"
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in meta_files]
    assert [m["physical_specimen_id"] for m in metas] == [bag_id, bag_id]
    assert [m["pinch_index"] for m in metas] == [1, 2]
    assert [m["exploration_action"] for m in metas] == ["P2", "P2"]
    assert all(m["pack_id"] == "BKG05" and m["loaf_id"] == "L02" for m in metas)
    assert (WorkerPaths.resolve(tmp_path / "live_home").state_dir / "specimen_hierarchy" / "specimen_collection_events.jsonl").is_file()
