"""Regression tests for Section 7: Native 2F collection & 4F/2F domain bridging."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterator, List

import numpy as np
import pytest

from paxini_grip.cli import main as cli_main
from paxini_grip.domain_bridging import (
    SpecimenLabelConflictError,
    VIEW_TYPE_DERIVED_2F_FROM_4F,
    VIEW_TYPE_NATIVE_4F,
    assign_specimen_grouped_splits,
    compare_native_vs_derived_2f,
    compute_episode_finger_biomechanics,
    derive_index_middle_by_name,
    extract_matched_2f_features,
    summarize_four_finger_coupling,
    verify_split_disjointness,
)
from paxini_grip.four_model_compare import HardwareContentionError, HoldoutGuardError, NOT_BREAD_LABEL
from paxini_grip.native_2f_collection import (
    BREAD_CLASSES,
    DEFAULT_MACBOOK_GLOVE_PORT,
    DEFAULT_NATIVE_2F_OUT_DIR,
    ExplicitGroundTruth,
    GroundTruthRequiredError,
    MAX_PINCHES_PER_SPECIMEN,
    MaxPinchesExceededError,
    NATIVE_2F_TAG,
    NEGATIVE_CATEGORIES,
    Native2FCollectionStore,
    REPLAY_DERIVED_2F_TAG,
    ReplayDirectoryError,
    SOURCE_MODE_LIVE,
    SOURCE_MODE_REPLAY,
    SPLIT_ROLE_COLLECTION,
    SPLIT_ROLE_EVAL,
    SensorKeyingError,
    SpecimenConsistencyError,
    SplitSeparationError,
    VIEW_TYPE_NATIVE_2F,
    VIEW_TYPE_REPLAY_DERIVED_2F,
    build_native_2f_collection_plan,
    key_recording_arrays_by_sensor_name,
    load_native_2f_replay_episodes,
    run_native_2f_collection,
    sha256_file,
    validate_explicit_ground_truth,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDED_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "recorded_tactile"


def _make_synthetic_episode(
    *,
    finger_names: List[str],
    seed: int = 0,
    n_frames: int = 90,
    fz_scale: float = 1.0,
    fx_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_f = len(finger_names)
    ts = np.linspace(0.0, (n_frames - 1) / 91.0, n_frames, dtype=np.float64)
    envelope = np.zeros(n_frames, dtype=np.float64)
    envelope[10:70] = np.sin(np.linspace(0.0, np.pi, 60))

    tax = np.zeros((n_frames, n_f, 85, 3), dtype=np.int16)
    wr = np.zeros((n_frames, n_f, 3), dtype=np.float32)
    met = np.zeros((n_frames, n_f, 3), dtype=np.float32)

    for fi, name in enumerate(finger_names):
        name_hash = sum(ord(c) for c in name) % 17
        gain = (1.0 + 0.15 * name_hash) * fz_scale
        fz = (envelope * 2.5 * gain + rng.normal(0.0, 0.02, n_frames)).clip(min=0.0)
        fx_sign = -1.0 if name == "Middle-Tip" else 1.0
        fx = fx_sign * envelope * (0.8 + 0.05 * name_hash) + fx_shift + rng.normal(0.0, 0.01, n_frames)
        fy = envelope * (0.3 * (1 + (name_hash % 3))) + rng.normal(0.0, 0.01, n_frames)
        wr[:, fi, 0] = fx.astype(np.float32)
        wr[:, fi, 1] = fy.astype(np.float32)
        wr[:, fi, 2] = fz.astype(np.float32)

        tax_fz = np.round((envelope[:, None] * (20 + name_hash) * fz_scale) + rng.integers(0, 3, (n_frames, 85)))
        tax[:, fi, :, 2] = np.clip(tax_fz, 0, 1000).astype(np.int16)
        tax[:, fi, :, 0] = np.round(fx[:, None] * 10.0).astype(np.int16)
        tax[:, fi, :, 1] = np.round(fy[:, None] * 10.0).astype(np.int16)

        met[:, fi, 0] = (envelope * (80.0 + 2.0 * name_hash)).astype(np.float32)
        met[:, fi, 1] = (envelope * (40.0 + name_hash)).astype(np.float32)
        met[:, fi, 2] = np.sqrt(fx ** 2 + fy ** 2).astype(np.float32)

    return ts, tax, wr, met


def _scripted_input(lines: List[str]):
    it: Iterator[str] = iter(lines)

    def _fn(_prompt: str = "") -> str:
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError("End of scripted input") from exc

    return _fn


# ---------------------------------------------------------------------------
# 1. Deterministic Plan Generation & Interleaving
# ---------------------------------------------------------------------------


def test_plan_generation_deterministic_interleaved_and_separated():
    plan_a = build_native_2f_collection_plan(seed=42)
    plan_b = build_native_2f_collection_plan(seed=42)
    assert plan_a == plan_b

    summary = plan_a["summary"]
    assert summary["collection_bread_specimens"] == 6 * 8
    assert summary["collection_bread_target_pinches"] == 48 * 3
    assert summary["collection_negative_target_pinches"] == 50
    assert summary["collection_negative_objects"] >= 2 * len(NEGATIVE_CATEGORIES)
    assert summary["eval_bread_specimens"] == 6 * 2
    assert summary["eval_negative_objects"] == len(NEGATIVE_CATEGORIES)

    col_specs = {s["specimen_id"] for s in plan_a["specimens"][SPLIT_ROLE_COLLECTION]}
    eval_specs = {s["specimen_id"] for s in plan_a["specimens"][SPLIT_ROLE_EVAL]}
    assert col_specs.isdisjoint(eval_specs)

    neg_by_cat: dict[str, set[str]] = {}
    for s in plan_a["specimens"][SPLIT_ROLE_COLLECTION]:
        if s["ground_truth_kind"] == "negative_control":
            neg_by_cat.setdefault(s["negative_category"], set()).add(s["specimen_id"])
    for cat in NEGATIVE_CATEGORIES:
        assert len(neg_by_cat[cat]) >= 2

    bread_specimen_classes = []
    seen_spec = set()
    for slot in plan_a["schedule"][SPLIT_ROLE_COLLECTION]:
        assert slot["pinch_index"] <= MAX_PINCHES_PER_SPECIMEN
        if slot["ground_truth_kind"] == "bread_6class" and slot["specimen_id"] not in seen_spec:
            seen_spec.add(slot["specimen_id"])
            bread_specimen_classes.append(slot["target_label"])
    assert len(bread_specimen_classes) == 48
    for prev_c, next_c in zip(bread_specimen_classes, bread_specimen_classes[1:]):
        assert prev_c != next_c

    neg_positions = [
        i
        for i, sl in enumerate(plan_a["schedule"][SPLIT_ROLE_COLLECTION])
        if sl["ground_truth_kind"] == "negative_control"
    ]
    assert min(neg_positions) < 20
    assert max(neg_positions) > len(plan_a["schedule"][SPLIT_ROLE_COLLECTION]) - 20


# ---------------------------------------------------------------------------
# 2. Max-3-Pinches Enforcement, Specimen Consistency & Void/Relabel Audit (B1)
# ---------------------------------------------------------------------------


def test_max_3_pinches_and_specimen_consistency_and_void_relabel(tmp_path: Path):
    store = Native2FCollectionStore(tmp_path / "n2f", operator="YC", device_id="dev_yc_2f")
    ts, tax, wr, met = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=7)

    gt = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="croissant|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-COL-CROIS-FR-S01",
        batch_id="B20261231-YC-01",
        bakery="ArtisanBakerySG",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        label_entry_mode="digit_1_6",
    )

    saved1 = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    assert saved1["pinch_index"] == 1

    # B1: Conflicting label vs planned target & earlier pinch MUST be refused
    with pytest.raises(SpecimenConsistencyError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="croissant|verified_stale",  # conflict!
                negative_category=None,
                physical_specimen_id="N2F-COL-CROIS-FR-S01",
                batch_id="B20261231-YC-01",
                bakery="ArtisanBakerySG",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="digit_1_6",
            ),
            calibration_and_tare_state={"calibrated_at_start": True},
        )

    # B1: Conflicting batch or bakery for same specimen MUST be refused
    with pytest.raises(SpecimenConsistencyError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="croissant|verified_fresh",
                negative_category=None,
                physical_specimen_id="N2F-COL-CROIS-FR-S01",
                batch_id="DIFFERENT-BATCH",
                bakery="ArtisanBakerySG",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="digit_1_6",
            ),
            calibration_and_tare_state={"calibrated_at_start": True},
        )

    with pytest.raises(SpecimenConsistencyError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="croissant|verified_fresh",
                negative_category=None,
                physical_specimen_id="N2F-COL-CROIS-FR-S01",
                batch_id="B20261231-YC-01",
                bakery="OTHER-BAKERY",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="digit_1_6",
            ),
            calibration_and_tare_state={"calibrated_at_start": True},
        )

    # B1: Negative label on bread specimen MUST be refused
    with pytest.raises(SpecimenConsistencyError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=ExplicitGroundTruth(
                ground_truth_kind="negative_control",
                label=NOT_BREAD_LABEL,
                negative_category="sponge",
                physical_specimen_id="N2F-COL-CROIS-FR-S01",
                batch_id="B20261231-YC-01",
                bakery="ArtisanBakerySG",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="negative_category_code",
            ),
            calibration_and_tare_state={"calibrated_at_start": True},
        )

    # Save pinch 2 & discard bad pinch (discard must not consume quota)
    saved2 = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    assert saved2["pinch_index"] == 2

    disc = store.record_discarded_pinch(
        split_role=SPLIT_ROLE_COLLECTION,
        planned_specimen_id="N2F-COL-CROIS-FR-S01",
        planned_pinch_index=3,
        reason="slipped_off_crust",
        sensor_names=["Index-Tip", "Middle-Tip"],
        sensor_health={"duration_s": 0.4},
    )
    assert disc["reason"] == "slipped_off_crust"
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S01") == 2

    # Save pinch 3 -> 4th pinch MUST fail
    saved3 = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    assert saved3["pinch_index"] == 3
    with pytest.raises(MaxPinchesExceededError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=gt,
            calibration_and_tare_state={"calibrated_at_start": True},
        )

    # B1: Void pinch 3 -> appends audit record, NEVER deletes raw .npz, frees 3rd slot!
    raw_npz_3 = Path(saved3["npz_path"])
    assert raw_npz_3.exists()
    audit = store.void_or_relabel_episode(
        saved3["episode_id"],
        action="void",
        reason="accidental_double_squeeze",
        operator="YC",
    )
    assert audit["action"] == "void"
    assert audit["raw_npz_preserved"] is True
    assert raw_npz_3.exists()  # raw file NEVER deleted!
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S01") == 2

    # Note 2: Replacement pinch gets unique monotonic pinch_index=4 (never repeats 3!),
    # while accepted_pinch_number=3 tracks non-voided quota!
    saved_repl = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    assert saved_repl["episode_id"] == "n2f_col_0004"
    assert saved_repl["pinch_index"] == 4
    assert saved_repl["accepted_pinch_number"] == 3
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S01") == 3

    # Note 1: Relabel validation runs BEFORE any write (cross-split & target max-3 leave meta/manifest untouched)
    other_gt = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="croissant|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-COL-CROIS-FR-S02",
        batch_id="B20261231-YC-01",
        bakery="ArtisanBakerySG",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        label_entry_mode="digit_1_6",
    )
    s2_ep = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=other_gt,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    meta_before = Path(s2_ep["meta_path"]).read_text(encoding="utf-8")
    manifest_before = (tmp_path / "n2f" / "collection" / "manifest.json").read_text(encoding="utf-8")

    # 1a. Refused relabel onto an eval specimen (even with split_role="collection") leaves files unchanged
    with pytest.raises(SplitSeparationError):
        store.void_or_relabel_episode(
            s2_ep["episode_id"],
            action="relabel",
            reason="wrong_split_target",
            new_ground_truth=ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="croissant|verified_fresh",
                negative_category=None,
                physical_specimen_id="N2F-EVAL-CROIS-FR-S01",
                batch_id="B20261231-YC-01",
                bakery="ArtisanBakerySG",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="digit_1_6",
            ),
        )
    assert Path(s2_ep["meta_path"]).read_text(encoding="utf-8") == meta_before
    assert (tmp_path / "n2f" / "collection" / "manifest.json").read_text(encoding="utf-8") == manifest_before

    # 1b. Refused relabel onto target specimen already at max-3 leaves files unchanged
    with pytest.raises(MaxPinchesExceededError):
        store.void_or_relabel_episode(
            s2_ep["episode_id"],
            action="relabel",
            reason="move_to_full_specimen",
            new_ground_truth=gt,  # N2F-COL-CROIS-FR-S01 already has 3 accepted pinches!
        )
    assert Path(s2_ep["meta_path"]).read_text(encoding="utf-8") == meta_before
    assert (tmp_path / "n2f" / "collection" / "manifest.json").read_text(encoding="utf-8") == manifest_before

    # 1c. Valid relabel onto an eligible specimen (<3 pinches) succeeds & appends audit trail
    s3_gt = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="croissant|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-COL-CROIS-FR-S03",
        batch_id="B20261231-YC-01",
        bakery="ArtisanBakerySG",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_COLLECTION,
        label_entry_mode="digit_1_6",
    )
    relabel_audit = store.void_or_relabel_episode(
        s2_ep["episode_id"],
        action="relabel",
        reason="misread_specimen_sticker",
        new_ground_truth=s3_gt,
    )
    assert relabel_audit["action"] == "relabel"
    assert relabel_audit["after"]["physical_specimen_id"] == "N2F-COL-CROIS-FR-S03"
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S02") == 0
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S03") == 1


# ---------------------------------------------------------------------------
# 3. Ground Truth Required, Active Entry, Validated Negatives & Zero Inference (B1)
# ---------------------------------------------------------------------------


def test_ground_truth_required_active_entry_and_zero_model_inference(tmp_path: Path):
    with pytest.raises(GroundTruthRequiredError):
        validate_explicit_ground_truth(None)

    # Blank label
    with pytest.raises(GroundTruthRequiredError):
        validate_explicit_ground_truth(
            ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="",
                negative_category=None,
                physical_specimen_id="S01",
                batch_id="B01",
                bakery="BakA",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
            )
        )

    # Unlisted/typo negative category MUST be rejected
    with pytest.raises(GroundTruthRequiredError):
        validate_explicit_ground_truth(
            ExplicitGroundTruth(
                ground_truth_kind="negative_control",
                label=NOT_BREAD_LABEL,
                negative_category="spong_typo",
                physical_specimen_id="NEG01",
                batch_id="B01",
                bakery="Lab",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
            )
        )

    # 'ok_confirm' as label_entry_mode MUST be rejected
    with pytest.raises(GroundTruthRequiredError):
        validate_explicit_ground_truth(
            ExplicitGroundTruth(
                ground_truth_kind="bread_6class",
                label="soft_bun|verified_fresh",
                negative_category=None,
                physical_specimen_id="S01",
                batch_id="B01",
                bakery="BakA",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
                label_entry_mode="ok_confirm",
            )
        )

    # Model prediction as label_source MUST be rejected
    for bad_src in ("model_prediction", "inferred", "tacnet_v2_pred"):
        with pytest.raises(GroundTruthRequiredError):
            validate_explicit_ground_truth(
                ExplicitGroundTruth(
                    ground_truth_kind="bread_6class",
                    label="soft_bun|verified_fresh",
                    negative_category=None,
                    physical_specimen_id="S01",
                    batch_id="B01",
                    bakery="BakA",
                    grip="index_middle_pinch",
                    split_role=SPLIT_ROLE_COLLECTION,
                    label_source=bad_src,
                )
            )

    # Interactive prompt test:
    # 1. 'ok' is rejected as a class label; invalid 'n:badcat' is rejected;
    # 2. Entering a different class than planned prevents 'ok' from filling planned specimen ID;
    # 3. Bread bakery does NOT carry over onto negative objects;
    # 4. Final confirmation 'r' lets YC redo labels before 'y' saves!
    out_dir = tmp_path / "active_prompt_replay"
    fixture_npz = RECORDED_FIXTURES_DIR / "croissant_fresh_4f.npz"
    # Planned slot 1 (seed=42) is N2F-COL-CROIS-ST-S01 (digit 4 = croissant|verified_stale).
    # First we try 'ok' (rejected), 'n:badcat' (rejected), then '3' (croissant|verified_fresh — differs from planned),
    # try 'ok' for specimen ID (rejected because label != planned!), then type planned mismatch ID N2F-COL-CROIS-ST-S01
    # -> confirm 'y' -> save_accepted_pinch REFUSES due to SpecimenConsistencyError!
    # Then redo cleanly with '4' (croissant|verified_stale) + 'ok' for specimen + confirm 'r' (redo) -> enter '4' again -> 'y' (saves!).
    # Pinch 2: enter negative 'n:sponge' on custom negative specimen -> verify bread bakery is NOT offered as 'ok'!
    captured_prompts: List[str] = []
    inputs = iter(
        [
            # Pinch 1 attempt 1: conflicting label on planned specimen -> refused!
            "a",
            "ok",         # rejected: 'ok' not allowed as label
            "n:badcat",   # rejected: invalid negative category
            "3",          # croissant|verified_fresh (conflicts with planned N2F-COL-CROIS-ST-S01!)
            "ok",         # rejected: cannot use 'ok' for planned specimen when label differs
            "N2F-COL-CROIS-ST-S01",
            "B20261231-YC-01",
            "TiongBahruBakery",
            "1",
            "y",          # confirm -> store REFUSES SpecimenConsistencyError!
            # Pinch 1 attempt 2: enter matching digit '4', test final confirm 'r' redo, then 'y' save
            "a",
            "4",          # croissant|verified_stale
            "ok",         # allowed because label matches planned N2F-COL-CROIS-ST-S01
            "B20261231-YC-01",
            "TiongBahruBakery",
            "1",
            "r",          # redo at final confirm!
            "4",
            "ok",
            "B20261231-YC-01",
            "TiongBahruBakery",
            "1",
            "y",          # save!
            # Pinch 2: negative object -> bread bakery MUST NOT carry over as 'ok'!
            "a",
            "n:sponge",
            "N2F-COL-NEG-SPONGE-OBJ01",
            "ok",         # rejected because no previous negative batch!
            "B20261231-NEG-01",
            "ok",         # rejected because bread bakery does NOT carry over to negatives!
            "LabBenchNegatives",
            "1",
            "y",
        ]
    )

    def _recording_input(prompt: str = "") -> str:
        captured_prompts.append(prompt)
        return next(inputs)

    printed: List[str] = []
    res = run_native_2f_collection(
        out_dir=out_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        replay_paths=[fixture_npz, fixture_npz],
        input_fn=_recording_input,
        print_fn=lambda *a, **kw: printed.append(" ".join(str(x) for x in a)),
    )
    assert res["saved_count"] == 2
    assert any("[REFUSED]" in line and "conflicts with its planned target" in line for line in printed)
    assert res["saved_episodes"][0]["label_entry_mode"] == "digit_1_6"
    assert res["saved_episodes"][1]["label_entry_mode"] == "negative_category_code"
    assert res["saved_episodes"][1]["bakery"] == "LabBenchNegatives"
    # Bread bakery must never appear in the negative object's source prompt hint
    neg_source_prompts = [p for p in captured_prompts if "Negative object source" in p]
    assert neg_source_prompts and all("TiongBahruBakery" not in p for p in neg_source_prompts)

    # Verify native_2f_collection.py never imports TacNetV2 or BlindTactileClassifier
    mod_src = (REPO_ROOT / "paxini_grip" / "native_2f_collection.py").read_text(encoding="utf-8")
    tree = ast.parse(mod_src)
    imported_names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert "TacNetV2" not in imported_names
    assert "BlindTactileClassifier" not in imported_names


# ---------------------------------------------------------------------------
# 4. Eval vs Collection Directory Separation
# ---------------------------------------------------------------------------


def test_eval_vs_collection_directory_separation(tmp_path: Path):
    store = Native2FCollectionStore(tmp_path / "n2f", operator="YC", store_mode=SOURCE_MODE_LIVE)
    ts, tax, wr, met = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=11)

    gt_col = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="soft_bun|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-COL-BUN-FR-S01",
        batch_id="B-COL-01",
        bakery="BakeryA",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_COLLECTION,
    )
    gt_eval = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="soft_bun|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-EVAL-BUN-FR-S01",
        batch_id="B-EVAL-01",
        bakery="BakeryB",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_EVAL,
    )

    rec_col = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt_col,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    rec_eval = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=gt_eval,
        calibration_and_tare_state={"calibrated_at_start": True},
    )

    assert Path(rec_col["npz_path"]).parent == tmp_path / "n2f" / "collection" / "episodes"
    assert Path(rec_eval["npz_path"]).parent == tmp_path / "n2f" / "eval" / "episodes"
    assert rec_col["source_mode"] == SOURCE_MODE_LIVE
    assert rec_col["view_type"] == VIEW_TYPE_NATIVE_2F
    assert rec_col["is_derived_view"] is False
    assert rec_col["is_real_native_2f"] is True
    assert rec_col["collection_tag"] == NATIVE_2F_TAG

    gt_cross = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="soft_bun|verified_fresh",
        negative_category=None,
        physical_specimen_id="N2F-COL-BUN-FR-S01",
        batch_id="B-EVAL-01",
        bakery="BakeryB",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_EVAL,
    )
    with pytest.raises(SplitSeparationError):
        store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=gt_cross,
            calibration_and_tare_state={"calibrated_at_start": True},
        )


# ---------------------------------------------------------------------------
# 5. B2: Replay Tagging, Default/Live Directory Refusal & Live-Only Filtering
# ---------------------------------------------------------------------------


def test_replay_provenance_tagging_and_directory_isolation_and_comparison_filter(tmp_path: Path, capsys):
    fixture_npz = RECORDED_FIXTURES_DIR / "soft_bun_fresh_4f.npz"  # Thumb, Index, Middle, Ring

    # 1. Replay without --out-dir MUST be refused (both Python API and CLI)
    with pytest.raises(ReplayDirectoryError):
        run_native_2f_collection(out_dir=None, replay_paths=[fixture_npz])

    with pytest.raises(SystemExit) as exc_cli_no_dir:
        cli_main(["collect-native-2f", "--replay", str(fixture_npz)])
    assert exc_cli_no_dir.value.code != 0
    assert "explicit --out-dir" in capsys.readouterr().err

    # 2. Replay into default live dir MUST be refused
    with pytest.raises(ReplayDirectoryError):
        run_native_2f_collection(out_dir=DEFAULT_NATIVE_2F_OUT_DIR, replay_paths=[fixture_npz])

    # 3. Replay into a directory containing live recordings MUST be refused
    live_dir = tmp_path / "live_set"
    live_store = Native2FCollectionStore(live_dir, operator="YC", store_mode=SOURCE_MODE_LIVE)
    ts, tax, wr, met = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=31)
    live_store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met,
        ground_truth=ExplicitGroundTruth(
            ground_truth_kind="bread_6class",
            label="croissant|verified_stale",
            negative_category=None,
            physical_specimen_id="N2F-COL-CROIS-ST-S01",
            batch_id="B-LIVE",
            bakery="LiveBakery",
            grip="index_middle_pinch",
            split_role=SPLIT_ROLE_COLLECTION,
        ),
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    with pytest.raises(ReplayDirectoryError):
        run_native_2f_collection(out_dir=live_dir, replay_paths=[fixture_npz])

    # 4. Replay into a dedicated replay dir succeeds & tags replay_derived_2f + real 4F raw sensor order!
    replay_dir = tmp_path / "replay_only"
    res = run_native_2f_collection(
        out_dir=replay_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        replay_paths=[fixture_npz],
        input_fn=_scripted_input(["a", "4", "ok", "B-REP", "ReplayBakery", "1", "y"]),
        print_fn=lambda *a, **kw: None,
    )
    ep = res["saved_episodes"][0]
    assert ep["source_mode"] == SOURCE_MODE_REPLAY
    assert ep["view_type"] == VIEW_TYPE_REPLAY_DERIVED_2F
    assert ep["is_derived_view"] is True
    assert ep["is_real_native_2f"] is False
    assert ep["collection_tag"] == REPLAY_DERIVED_2F_TAG
    # Real fixture raw sensor order preserved (Thumb, Index, Middle, Ring)!
    assert ep["raw_hardware_sensor_order"] == ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"]
    assert ep["active_sensor_names"] == ["Index-Tip", "Middle-Tip"]

    # 5. Live store refuses to open a replay directory
    with pytest.raises(ReplayDirectoryError):
        Native2FCollectionStore(replay_dir, operator="YC", store_mode=SOURCE_MODE_LIVE)

    # 6. scripts/compare_native_vs_derived_2f.py excludes replay episodes & refuses eval manifests!
    from scripts.compare_native_vs_derived_2f import load_native_2f_feature_rows

    rows, audit = load_native_2f_feature_rows(replay_dir / "collection" / "manifest.json")
    assert rows == []
    assert audit["excluded_non_live_or_derived"] == 1
    assert audit["included_live_native_2f"] == 0

    # Live manifest includes the live episode cleanly
    live_rows, live_audit = load_native_2f_feature_rows(live_dir / "collection" / "manifest.json")
    assert len(live_rows) == 1
    assert live_audit["included_live_native_2f"] == 1

    # Eval manifest MUST be refused
    with pytest.raises(ValueError, match="eval"):
        load_native_2f_feature_rows(live_dir / "eval" / "manifest.json")


# ---------------------------------------------------------------------------
# 6. By-Name Sensor Keying (Invariant to Shuffled Sensor Order)
# ---------------------------------------------------------------------------


def test_by_name_sensor_keying_invariant_to_shuffled_order(tmp_path: Path):
    ts, tax_im, wr_im, met_im = _make_synthetic_episode(
        finger_names=["Index-Tip", "Middle-Tip"], seed=23
    )
    tax_mi = tax_im[:, [1, 0]]
    wr_mi = wr_im[:, [1, 0]]
    met_mi = met_im[:, [1, 0]]

    k_im = key_recording_arrays_by_sensor_name(ts, tax_im, wr_im, ["Index-Tip", "Middle-Tip"], met_im)
    k_mi = key_recording_arrays_by_sensor_name(ts, tax_mi, wr_mi, ["Middle-Tip", "Index-Tip"], met_mi)

    assert k_im["sensor_names"] == ["Index-Tip", "Middle-Tip"]
    assert k_mi["sensor_names"] == ["Index-Tip", "Middle-Tip"]
    assert k_mi["raw_hardware_sensor_order"] == ["Middle-Tip", "Index-Tip"]
    np.testing.assert_array_equal(k_im["tactile_taxels"], k_mi["tactile_taxels"])
    np.testing.assert_array_equal(k_im["resultant_wrench"], k_mi["resultant_wrench"])

    store = Native2FCollectionStore(tmp_path / "n2f", operator="YC")
    gt1 = ExplicitGroundTruth(
        ground_truth_kind="bread_6class",
        label="croissant|verified_stale",
        negative_category=None,
        physical_specimen_id="N2F-COL-CROIS-ST-S01",
        batch_id="B01",
        bakery="Bak1",
        grip="index_middle_pinch",
        split_role=SPLIT_ROLE_COLLECTION,
    )
    r1 = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax_im,
        resultant_wrench=wr_im,
        finger_names=["Index-Tip", "Middle-Tip"],
        contact_metrics=met_im,
        ground_truth=gt1,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    r2 = store.save_accepted_pinch(
        timestamps_s=ts,
        tactile_taxels=tax_mi,
        resultant_wrench=wr_mi,
        finger_names=["Middle-Tip", "Index-Tip"],
        contact_metrics=met_mi,
        ground_truth=gt1,
        calibration_and_tare_state={"calibrated_at_start": True},
    )
    assert r1["raw_tactile_sha256"] == r2["raw_tactile_sha256"]
    with np.load(r1["npz_path"], allow_pickle=False) as d1, np.load(r2["npz_path"], allow_pickle=False) as d2:
        np.testing.assert_array_equal(d1["taxels__Index-Tip"], d2["taxels__Index-Tip"])
        np.testing.assert_array_equal(d1["wrench__Middle-Tip"], d2["wrench__Middle-Tip"])
        assert list(d2["active_sensor_names"]) == ["Index-Tip", "Middle-Tip"]
        assert list(d2["raw_hardware_sensor_order"]) == ["Middle-Tip", "Index-Tip"]

    with pytest.raises(SensorKeyingError):
        key_recording_arrays_by_sensor_name(ts, tax_im, wr_im, ["Ring-Tip", "Little-Tip"], met_im)


# ---------------------------------------------------------------------------
# 7. Glove-Busy Refusal (Owner-Tag Message, Never Kills, Non-Zero CLI Exit)
# ---------------------------------------------------------------------------


def test_glove_busy_refusal_never_kills_and_exits_nonzero(tmp_path: Path, capsys):
    lock_path = tmp_path / "owner.lock"
    lock_payload = json.dumps({"pid": os.getpid(), "owner": "paxini-demo-live"})
    lock_path.write_text(lock_payload, encoding="utf-8")

    with pytest.raises(HardwareContentionError) as exc_live:
        run_native_2f_collection(
            out_dir=tmp_path / "out1",
            ports=[DEFAULT_MACBOOK_GLOVE_PORT],
            hw_lock_path=lock_path,
        )
    # Non-blocking fix: hint must mention collect-native-2f, NOT compare-models!
    assert "collect-native-2f" in str(exc_live.value)
    assert "compare-models" not in str(exc_live.value)
    assert lock_path.read_text(encoding="utf-8") == lock_payload

    with pytest.raises(SystemExit) as excinfo:
        cli_main(
            [
                "collect-native-2f",
                "--out-dir",
                str(tmp_path / "out_cli"),
                "--ports",
                DEFAULT_MACBOOK_GLOVE_PORT,
                "--hw-lock",
                str(lock_path),
            ]
        )
    assert excinfo.value.code != 0
    err = capsys.readouterr().err
    assert "collect-native-2f ERROR" in err
    assert "collect-native-2f" in err
    assert lock_path.exists()

    corrupt_lock = tmp_path / "corrupt.lock"
    corrupt_lock.write_text("active session started 2026-12-31", encoding="utf-8")
    with pytest.raises(HardwareContentionError):
        run_native_2f_collection(
            out_dir=tmp_path / "out2",
            ports=[DEFAULT_MACBOOK_GLOVE_PORT],
            hw_lock_path=corrupt_lock,
        )
    assert corrupt_lock.exists()

    absent_lock = tmp_path / "absent.lock"
    fake_lsof = lambda _port: (0, "p999999\ncpython3\n")
    with pytest.raises(HardwareContentionError) as exc_lsof:
        run_native_2f_collection(
            out_dir=tmp_path / "out3",
            ports=[DEFAULT_MACBOOK_GLOVE_PORT],
            hw_lock_path=absent_lock,
            lsof_runner=fake_lsof,
        )
    assert "999999" in str(exc_lsof.value)
    assert "collect-native-2f" in str(exc_lsof.value)
    assert not absent_lock.exists()


# ---------------------------------------------------------------------------
# 8. Resumability Across Restarts & Plan-Mismatch Warning
# ---------------------------------------------------------------------------


def test_resumability_across_restarts_and_plan_mismatch_warning(tmp_path: Path):
    out_dir = tmp_path / "resume_n2f"
    fixture_npz = RECORDED_FIXTURES_DIR / "croissant_fresh_4f.npz"

    # Session 1: discard 1 pinch + accept 2 pinches on slot 1 (croissant|verified_stale = digit '4')
    inputs_run1 = [
        "r",
        "slipped_finger",
        "a",
        "4",
        "ok",
        "B20261231-YC-01",
        "TiongBahruBakery",
        "1",
        "y",
        "a",
        "4",
        "ok",
        "ok",
        "ok",
        "ok",
        "y",
    ]
    res1 = run_native_2f_collection(
        out_dir=out_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        device_id="macbook_native_2f_im",
        seed=42,
        replay_paths=[fixture_npz, fixture_npz, fixture_npz],
        input_fn=_scripted_input(inputs_run1),
        print_fn=lambda *a, **kw: None,
    )
    assert res1["resumed"] is False
    assert res1["saved_count"] == 2
    assert res1["discarded_count"] == 1
    first_specimen = res1["saved_episodes"][0]["physical_specimen_id"]
    assert res1["saved_episodes"][0]["pinch_index"] == 1
    assert res1["saved_episodes"][1]["pinch_index"] == 2

    # Session 2: restart on SAME out_dir with different --seed (should warn!)
    # Pinch 1 completes pinch 3/3 of first_specimen (digit '4'), then advances to specimen #2!
    # Look up specimen #2's planned target to enter its active label cleanly:
    plan_data = json.loads((out_dir / "plan_manifest.json").read_text(encoding="utf-8"))
    slot4 = plan_data["plan"]["schedule"][SPLIT_ROLE_COLLECTION][3]
    next_input = (
        f"n:{slot4['negative_category']}"
        if slot4["ground_truth_kind"] == "negative_control"
        else slot4["target_label"]
    )
    # Note 3: On restart, in-progress specimen's saved batch & bakery are pre-filled as 'ok' defaults!
    inputs_run2 = [
        "a",
        "4",
        "ok",
        "ok",  # pre-filled from resumed in-progress specimen: B20261231-YC-01!
        "ok",  # pre-filled from resumed in-progress specimen: TiongBahruBakery!
        "1",
        "y",
        "a",
        next_input,
        "ok",
        "B20261231-YC-02",
        "SecondSource",
        "1",
        "y",
    ]
    res2 = run_native_2f_collection(
        out_dir=out_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        device_id="macbook_native_2f_im",
        seed=999,  # different seed triggers resume warning!
        replay_paths=[fixture_npz, fixture_npz],
        input_fn=_scripted_input(inputs_run2),
        print_fn=lambda *a, **kw: None,
    )
    assert res2["resumed"] is True
    assert any("seed" in w for w in res2["resume_warnings"])
    assert res2["saved_count"] == 2
    assert res2["total_accepted_in_split"] == 4
    assert res2["saved_episodes"][0]["physical_specimen_id"] == first_specimen
    assert res2["saved_episodes"][0]["batch_id"] == "B20261231-YC-01"
    assert res2["saved_episodes"][0]["bakery"] == "TiongBahruBakery"
    assert res2["saved_episodes"][0]["pinch_index"] == 3
    assert res2["saved_episodes"][1]["physical_specimen_id"] != first_specimen
    assert res2["saved_episodes"][1]["pinch_index"] == 1

    col_manifest = json.loads((out_dir / "collection" / "manifest.json").read_text(encoding="utf-8"))
    assert col_manifest["episode_count"] == 4
    for rel_path, expected_sha in col_manifest["files_sha256"].items():
        assert sha256_file(out_dir / "collection" / rel_path) == expected_sha


# ---------------------------------------------------------------------------
# 9. Derived-View Grouping, Specimen-Grouped Splits & Label Conflict Guard (B1)
# ---------------------------------------------------------------------------


def test_derived_view_grouping_and_specimen_grouped_splits_and_conflict_guard():
    orig_names = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    ts, tax, wr, met = _make_synthetic_episode(finger_names=orig_names, seed=101)
    perm = [3, 1, 2, 0]
    shuf_names = [orig_names[i] for i in perm]

    paired_a = derive_index_middle_by_name(
        ts, tax, wr, orig_names, met,
        episode_id="ep_001", physical_specimen_id="SPEC-01",
        batch_id="BATCH-A", joint_class="croissant|verified_fresh",
    )
    paired_b = derive_index_middle_by_name(
        ts, tax[:, perm], wr[:, perm], shuf_names, met[:, perm],
        episode_id="ep_001", physical_specimen_id="SPEC-01",
        batch_id="BATCH-A", joint_class="croissant|verified_fresh",
    )
    assert paired_a.full_4f.view_type == VIEW_TYPE_NATIVE_4F
    assert paired_a.full_4f.tactile_taxels.shape[1] == 4
    assert paired_a.derived_2f.view_type == VIEW_TYPE_DERIVED_2F_FROM_4F
    assert paired_a.derived_2f.is_derived is True
    np.testing.assert_array_equal(paired_a.derived_2f.tactile_taxels, paired_b.derived_2f.tactile_taxels)
    np.testing.assert_array_equal(paired_a.derived_2f.resultant_wrench, paired_b.derived_2f.resultant_wrench)

    records = []
    for c_idx, cls in enumerate(BREAD_CLASSES[:2], start=1):
        for s_idx in range(1, 6):
            sid = f"SPEC-C{c_idx}-{s_idx:02d}"
            for p_idx in range(1, 4):
                paired = derive_index_middle_by_name(
                    ts, tax, wr, orig_names, met,
                    episode_id=f"{sid}_p{p_idx}", physical_specimen_id=sid,
                    batch_id=f"BATCH-{s_idx % 2}", joint_class=cls, split_role=SPLIT_ROLE_COLLECTION,
                )
                records.extend(paired.to_split_records())
        for e_idx in range(1, 3):
            sid = f"EVAL-C{c_idx}-{e_idx:02d}"
            records.append(
                {
                    "view_id": f"{sid}::native_2f",
                    "episode_id": f"{sid}_p1",
                    "physical_specimen_id": sid,
                    "batch_id": "BATCH-EVAL",
                    "joint_class": cls,
                    "split_role": SPLIT_ROLE_EVAL,
                    "view_type": "native_2f",
                    "is_derived": False,
                }
            )

    assigned = assign_specimen_grouped_splits(records, val_fraction=0.20, seed=42, group_by="specimen")
    summary = assigned["summary"]
    assert summary["disjoint_verified"] is True
    assert summary["derived_views_counted_as_independent_specimens"] is False
    assert summary["total_unique_physical_specimens"] == 14

    bad_splits = {
        "train": list(assigned["splits"]["train"]) + [assigned["splits"]["eval"][0]],
        "val": list(assigned["splits"]["val"]),
        "eval": list(assigned["splits"]["eval"][1:]),
    }
    with pytest.raises(SplitSeparationError):
        verify_split_disjointness(bad_splits)

    # B1: Conflicting labels within the same specimen -> raise or quarantine!
    conflicting_records = list(records) + [
        {
            "view_id": "SPEC-C1-01_bad",
            "episode_id": "SPEC-C1-01_p99",
            "physical_specimen_id": "SPEC-C1-01",
            "batch_id": "BATCH-1",
            "joint_class": "croissant|verified_stale",  # conflicts with soft_bun|verified_fresh!
            "split_role": SPLIT_ROLE_COLLECTION,
            "view_type": "native_2f",
            "is_derived": False,
        }
    ]
    with pytest.raises(SpecimenLabelConflictError):
        assign_specimen_grouped_splits(conflicting_records, on_label_conflict="raise")

    quarantined = assign_specimen_grouped_splits(conflicting_records, on_label_conflict="quarantine")
    assert "SPEC-C1-01" in quarantined["summary"]["quarantined_label_conflicts"]
    assert all(r["physical_specimen_id"] != "SPEC-C1-01" for r in quarantined["splits"]["train"])
    assert all(r["physical_specimen_id"] != "SPEC-C1-01" for r in quarantined["splits"]["val"])
    assert any(r["physical_specimen_id"] == "SPEC-C1-01" for r in quarantined["splits"]["quarantined_label_conflict"])


# ---------------------------------------------------------------------------
# 10. Fail-Closed Holdout Guard, Standalone Scripts (B3) & Domain Minimum-N Guard
# ---------------------------------------------------------------------------


def test_replay_holdout_guard_fails_closed_on_missing_or_holdout_match(tmp_path: Path):
    ts, tax, wr, met = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=99)
    npz_path = tmp_path / "fake_holdout.npz"
    np.savez_compressed(
        npz_path,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
        finger_names=np.asarray(["Index-Tip", "Middle-Tip"]),
    )

    # Missing split manifest MUST fail closed (never silently skip holdout check!)
    with pytest.raises(HoldoutGuardError):
        load_native_2f_replay_episodes([npz_path], split_manifest_path=tmp_path / "does_not_exist.json")
    with pytest.raises(HoldoutGuardError):
        load_native_2f_replay_episodes([npz_path], split_manifest_path=None)

    from paxini_grip.episode_qc import compute_raw_tactile_sha256

    sha = compute_raw_tactile_sha256(tax, wr)
    fake_split_manifest = tmp_path / "split.json"
    fake_split_manifest.write_text(
        json.dumps({"splits": {"untouched_final_holdout": [{"raw_tactile_sha256": sha}]}}),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutGuardError):
        load_native_2f_replay_episodes(
            [npz_path],
            split_manifest_path=fake_split_manifest,
            expected_split_sha256=None,
        )


def test_standalone_scripts_run_without_pythonpath():
    # B3: scripts must work directly without PYTHONPATH=. even if editable install points elsewhere
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for script in ("scripts/analyze_domain_bridging.py", "scripts/compare_native_vs_derived_2f.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            cwd=str(REPO_ROOT),
            env=clean_env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script} failed: {proc.stderr}"


def test_biomechanics_and_native_vs_derived_comparison_min_n_guard():
    fixture_manifest = json.loads((RECORDED_FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    bio_rows = []
    for item in fixture_manifest["fixtures"]:
        with np.load(RECORDED_FIXTURES_DIR / item["file"], allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"])
            wr = np.array(d["resultant_wrench"])
        bio_rows.append(
            compute_episode_finger_biomechanics(
                ts, tax, wr, item["finger_names"],
                joint_class=item["ground_truth_class"],
                episode_id=item["file"],
                physical_specimen_id=f"FIX-{item['file']}",
                split_bucket="fixture",
            )
        )
    summary = summarize_four_finger_coupling(bio_rows)
    assert summary["n_episodes_analyzed"] == 4
    assert summary["n_native_2f_episodes_available"] == 0

    ts, tax_im, wr_im, _ = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=5)
    f1 = extract_matched_2f_features(ts, tax_im, wr_im, ["Index-Tip", "Middle-Tip"])
    f2 = extract_matched_2f_features(ts, tax_im[:, [1, 0]], wr_im[:, [1, 0]], ["Middle-Tip", "Index-Tip"])
    assert f1 == pytest.approx(f2, abs=1e-6)

    # Minimum-n guard: 3 specimens (<5) must refuse to report AUC
    native_rows = []
    derived_rows = []
    for s_idx in range(8):
        ts_n, tax_n, wr_n, _ = _make_synthetic_episode(
            finger_names=["Index-Tip", "Middle-Tip"], seed=100 + s_idx, fz_scale=1.5, fx_shift=0.6
        )
        ts_d, tax_d, wr_d, _ = _make_synthetic_episode(
            finger_names=["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
            seed=200 + s_idx, fz_scale=0.8, fx_shift=-0.2,
        )
        native_rows.append(
            {
                "physical_specimen_id": f"NAT-S{s_idx:02d}",
                "joint_class": "croissant|verified_fresh",
                "features": extract_matched_2f_features(ts_n, tax_n, wr_n, ["Index-Tip", "Middle-Tip"]),
            }
        )
        derived_rows.append(
            {
                "physical_specimen_id": f"DER-S{s_idx:02d}",
                "joint_class": "croissant|verified_fresh",
                "features": extract_matched_2f_features(
                    ts_d, tax_d, wr_d, ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
                ),
            }
        )

    small_comp = compare_native_vs_derived_2f(native_rows[:3], derived_rows[:3], min_specimens_per_domain=5)
    assert small_comp["overall"]["domain_classifier"]["status"] == "below_minimum_n_guard"
    assert small_comp["overall"]["domain_classifier"]["logreg_roc_auc"] is None

    full_comp = compare_native_vs_derived_2f(native_rows, derived_rows, max_folds=4, min_specimens_per_domain=5)
    assert full_comp["overall"]["domain_classifier"]["status"] == "ok"
    assert full_comp["overall"]["domain_classifier"]["logreg_roc_auc"] >= 0.90
    assert "2F grip on the 4F glove" in full_comp["confounding_and_control_plan"]["disentangling_control"]


def test_committed_report_repo_relative_paths_and_docs_void_command():
    # Note 6: Committed domain-bridging JSON must store repo-relative split_manifest & zero author absolute paths
    report_json_path = REPO_ROOT / "reports" / "domain_bridging" / "four_to_two_finger_analysis_f5e872b4.json"
    raw_txt = report_json_path.read_text(encoding="utf-8")
    data = json.loads(raw_txt)
    assert data["split_manifest"] == "reports/ws_d/round2_verified/splits/partition_6class_conservative_f5e872b4.json"
    assert "/Users/" not in raw_txt
    assert "t3/worktrees" not in raw_txt

    # Note 7: Docs void example must be self-contained with cd into /Users/yclau/Desktop/paxini-grip-native2f
    docs_txt = (REPO_ROOT / "docs" / "native_2f_collection.md").read_text(encoding="utf-8")
    assert "cd /Users/yclau/Desktop/paxini-grip-native2f && " in docs_txt
    assert "--void-episode n2f_col_0003" in docs_txt
