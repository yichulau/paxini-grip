"""Regression tests for Section 7: Native 2F collection & 4F/2F domain bridging."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Iterator, List

import numpy as np
import pytest

from paxini_grip.cli import main as cli_main
from paxini_grip.domain_bridging import (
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
    ExplicitGroundTruth,
    GroundTruthRequiredError,
    LABEL_SOURCE_EXPLICIT_OPERATOR,
    MAX_PINCHES_PER_SPECIMEN,
    MaxPinchesExceededError,
    NATIVE_2F_TAG,
    NEGATIVE_CATEGORIES,
    Native2FCollectionStore,
    SPLIT_ROLE_COLLECTION,
    SPLIT_ROLE_EVAL,
    SensorKeyingError,
    SplitSeparationError,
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
        # Distinct deterministic signature per sensor name so shuffling is easily detected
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
    assert summary["collection_bread_specimens"] == 6 * 8  # 48 bread specimens
    assert summary["collection_bread_target_pinches"] == 48 * 3  # 144 bread pinches
    assert summary["collection_negative_target_pinches"] == 50  # ~50 negative controls
    assert summary["collection_negative_objects"] >= 2 * len(NEGATIVE_CATEGORIES)  # multiple physical objects/category
    assert summary["eval_bread_specimens"] == 6 * 2  # 2 separate untouched specimens/class
    assert summary["eval_negative_objects"] == len(NEGATIVE_CATEGORIES)

    col_specs = {s["specimen_id"] for s in plan_a["specimens"][SPLIT_ROLE_COLLECTION]}
    eval_specs = {s["specimen_id"] for s in plan_a["specimens"][SPLIT_ROLE_EVAL]}
    assert col_specs.isdisjoint(eval_specs)

    # Verify every negative category has multiple physical objects in collection
    neg_by_cat: dict[str, set[str]] = {}
    for s in plan_a["specimens"][SPLIT_ROLE_COLLECTION]:
        if s["ground_truth_kind"] == "negative_control":
            neg_by_cat.setdefault(s["negative_category"], set()).add(s["specimen_id"])
    for cat in NEGATIVE_CATEGORIES:
        assert len(neg_by_cat[cat]) >= 2, f"Expected >=2 physical objects for negative category {cat}"

    # Verify bread class rotation: no two consecutive distinct bread specimens share a class
    bread_specimen_classes = []
    seen_spec = set()
    for slot in plan_a["schedule"][SPLIT_ROLE_COLLECTION]:
        assert slot["pinch_index"] <= MAX_PINCHES_PER_SPECIMEN
        if slot["ground_truth_kind"] == "bread_6class" and slot["specimen_id"] not in seen_spec:
            seen_spec.add(slot["specimen_id"])
            bread_specimen_classes.append(slot["target_label"])
    assert len(bread_specimen_classes) == 48
    for prev_c, next_c in zip(bread_specimen_classes, bread_specimen_classes[1:]):
        assert prev_c != next_c, f"Consecutive bread specimens repeated class {prev_c}"

    # Verify negative controls are interleaved throughout (not all bunched at end)
    neg_positions = [
        i
        for i, sl in enumerate(plan_a["schedule"][SPLIT_ROLE_COLLECTION])
        if sl["ground_truth_kind"] == "negative_control"
    ]
    assert min(neg_positions) < 20
    assert max(neg_positions) > len(plan_a["schedule"][SPLIT_ROLE_COLLECTION]) - 20


# ---------------------------------------------------------------------------
# 2. Max-3-Pinches Enforcement & Redo/Discard
# ---------------------------------------------------------------------------


def test_max_3_pinches_enforcement_and_discard_does_not_consume_quota(tmp_path: Path):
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
    )

    for expected_idx in (1, 2):
        saved = store.save_accepted_pinch(
            timestamps_s=ts,
            tactile_taxels=tax,
            resultant_wrench=wr,
            finger_names=["Index-Tip", "Middle-Tip"],
            contact_metrics=met,
            ground_truth=gt,
            calibration_and_tare_state={"calibrated_at_start": True},
        )
        assert saved["pinch_index"] == expected_idx

    # Record a discarded bad pinch -> must NOT consume quota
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

    # 3rd accepted pinch succeeds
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

    # 4th accepted pinch for the same physical specimen MUST be rejected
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
    assert store.accepted_count_for_specimen("N2F-COL-CROIS-FR-S01") == 3


# ---------------------------------------------------------------------------
# 3. Ground Truth Required & Zero Model Inference
# ---------------------------------------------------------------------------


def test_ground_truth_required_and_zero_model_inference(tmp_path: Path):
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

    # Negative without negative_category
    with pytest.raises(GroundTruthRequiredError):
        validate_explicit_ground_truth(
            ExplicitGroundTruth(
                ground_truth_kind="negative_control",
                label=NOT_BREAD_LABEL,
                negative_category="",
                physical_specimen_id="NEG01",
                batch_id="B01",
                bakery="Lab",
                grip="index_middle_pinch",
                split_role=SPLIT_ROLE_COLLECTION,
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

    # Verify native_2f_collection.py never imports TacNetV2 or BlindTactileClassifier
    mod_src = (REPO_ROOT / "paxini_grip" / "native_2f_collection.py").read_text(encoding="utf-8")
    tree = ast.parse(mod_src)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "TacNetV2" not in imported_names
    assert "BlindTactileClassifier" not in imported_names


# ---------------------------------------------------------------------------
# 4. Eval vs Collection Directory Separation
# ---------------------------------------------------------------------------


def test_eval_vs_collection_directory_separation(tmp_path: Path):
    store = Native2FCollectionStore(tmp_path / "n2f", operator="YC")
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
    assert rec_col["dataset_role"] == "collection_only"
    assert rec_eval["dataset_role"] == "evaluation_only"
    assert rec_col["exclude_from_training"] is True
    assert rec_eval["exclude_from_training"] is True
    assert rec_col["collection_tag"] == NATIVE_2F_TAG
    assert rec_eval["collection_tag"] == NATIVE_2F_TAG

    # Refusing cross-split contamination: trying to save collection specimen into eval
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
# 5. By-Name Sensor Keying (Invariant to Shuffled Sensor Order)
# ---------------------------------------------------------------------------


def test_by_name_sensor_keying_invariant_to_shuffled_order(tmp_path: Path):
    ts, tax_im, wr_im, met_im = _make_synthetic_episode(
        finger_names=["Index-Tip", "Middle-Tip"], seed=23
    )
    # Shuffle sensor order to ["Middle-Tip", "Index-Tip"]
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
    np.testing.assert_array_equal(k_im["by_sensor_name"]["Index-Tip"]["taxels"], k_mi["by_sensor_name"]["Index-Tip"]["taxels"])
    np.testing.assert_array_equal(k_im["by_sensor_name"]["Middle-Tip"]["wrench"], k_mi["by_sensor_name"]["Middle-Tip"]["wrench"])

    # Also verify saved NPZ files are bit-identical on canonical & per-sensor keys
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

    # Missing required sensor raises SensorKeyingError
    with pytest.raises(SensorKeyingError):
        key_recording_arrays_by_sensor_name(ts, tax_im, wr_im, ["Ring-Tip", "Little-Tip"], met_im)


# ---------------------------------------------------------------------------
# 6. Glove-Busy Refusal (Live PID Lock, Unparseable Lock, Active lsof, CLI Exit)
# ---------------------------------------------------------------------------


def test_glove_busy_refusal_never_kills_and_exits_nonzero(tmp_path: Path, capsys):
    lock_path = tmp_path / "owner.lock"
    lock_payload = json.dumps({"pid": os.getpid(), "owner": "paxini-demo-live"})
    lock_path.write_text(lock_payload, encoding="utf-8")

    # 1. Direct runner refusal on live PID lock
    with pytest.raises(HardwareContentionError):
        run_native_2f_collection(
            out_dir=tmp_path / "out1",
            ports=[DEFAULT_MACBOOK_GLOVE_PORT],
            hw_lock_path=lock_path,
        )
    # Lock must remain untouched (nothing killed or deleted)
    assert lock_path.read_text(encoding="utf-8") == lock_payload

    # 2. CLI exits non-zero with clear stderr message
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
    assert "lock" in err.lower()
    assert lock_path.exists()

    # 3. Unparseable lock refuses cleanly
    corrupt_lock = tmp_path / "corrupt.lock"
    corrupt_lock.write_text("active session started 2026-12-31", encoding="utf-8")
    with pytest.raises(HardwareContentionError):
        run_native_2f_collection(
            out_dir=tmp_path / "out2",
            ports=[DEFAULT_MACBOOK_GLOVE_PORT],
            hw_lock_path=corrupt_lock,
        )
    assert corrupt_lock.exists()

    # 4. Active lsof holder refuses cleanly even when lock file is absent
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
    assert not absent_lock.exists()


# ---------------------------------------------------------------------------
# 7. Resumability Across Restarts from Saved Manifest
# ---------------------------------------------------------------------------


def test_resumability_across_restarts_from_saved_manifest(tmp_path: Path):
    out_dir = tmp_path / "resume_n2f"
    fixture_npz = RECORDED_FIXTURES_DIR / "croissant_fresh_4f.npz"

    # Session 1: discard 1 pinch + accept 2 pinches on slot 1 specimen, then quit
    inputs_run1 = [
        # Pinch 1: discard with reason
        "r",
        "slipped_finger",
        # Pinch 2: accept slot 1 (pinch 1/3)
        "a",
        "ok",
        "ok",
        "B20261231-YC-01",
        "TiongBahruBakery",
        "1",
        # Pinch 3: accept slot 2 (pinch 2/3)
        "a",
        "ok",
        "ok",
        "ok",
        "ok",
        "ok",
    ]
    res1 = run_native_2f_collection(
        out_dir=out_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        device_id="macbook_native_2f_im",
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

    # Session 2: restart on SAME out_dir -> MUST resume at pinch 3/3 of first_specimen, then advance to specimen #2
    inputs_run2 = [
        # Pinch 1 of run2 -> completes pinch 3/3 of first_specimen
        "a",
        "ok",
        "ok",
        "B20261231-YC-01",
        "TiongBahruBakery",
        "1",
        # Pinch 2 of run2 -> advances to pinch 1/3 of SECOND planned specimen
        "a",
        "ok",
        "ok",
        "ok",
        "ok",
        "ok",
    ]
    res2 = run_native_2f_collection(
        out_dir=out_dir,
        split_role=SPLIT_ROLE_COLLECTION,
        operator="YC",
        device_id="macbook_native_2f_im",
        replay_paths=[fixture_npz, fixture_npz],
        input_fn=_scripted_input(inputs_run2),
        print_fn=lambda *a, **kw: None,
    )
    assert res2["resumed"] is True
    assert res2["saved_count"] == 2
    assert res2["total_accepted_in_split"] == 4
    assert res2["saved_episodes"][0]["physical_specimen_id"] == first_specimen
    assert res2["saved_episodes"][0]["pinch_index"] == 3
    assert res2["saved_episodes"][0]["episode_id"] == "n2f_col_0003"
    assert res2["saved_episodes"][1]["physical_specimen_id"] != first_specimen
    assert res2["saved_episodes"][1]["pinch_index"] == 1
    assert res2["saved_episodes"][1]["episode_id"] == "n2f_col_0004"

    # Verify SHA-256 manifest integrity for every saved file
    col_manifest = json.loads((out_dir / "collection" / "manifest.json").read_text(encoding="utf-8"))
    assert col_manifest["episode_count"] == 4
    assert col_manifest["exclude_from_training"] is True
    for rel_path, expected_sha in col_manifest["files_sha256"].items():
        actual_sha = sha256_file(out_dir / "collection" / rel_path)
        assert actual_sha == expected_sha


# ---------------------------------------------------------------------------
# 8. Derived-View Grouping & Specimen-Grouped Splits
# ---------------------------------------------------------------------------


def test_derived_view_grouping_and_specimen_grouped_splits():
    # Shuffled 4F sensor order must produce bit-identical derived 2F view
    orig_names = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]
    ts, tax, wr, met = _make_synthetic_episode(finger_names=orig_names, seed=101)
    perm = [3, 1, 2, 0]  # Little, Middle, Ring, Index
    shuf_names = [orig_names[i] for i in perm]

    paired_a = derive_index_middle_by_name(
        ts,
        tax,
        wr,
        orig_names,
        met,
        episode_id="ep_001",
        physical_specimen_id="SPEC-01",
        batch_id="BATCH-A",
        joint_class="croissant|verified_fresh",
    )
    paired_b = derive_index_middle_by_name(
        ts,
        tax[:, perm],
        wr[:, perm],
        shuf_names,
        met[:, perm],
        episode_id="ep_001",
        physical_specimen_id="SPEC-01",
        batch_id="BATCH-A",
        joint_class="croissant|verified_fresh",
    )

    assert paired_a.full_4f.view_type == VIEW_TYPE_NATIVE_4F
    assert paired_a.full_4f.is_derived is False
    assert paired_a.full_4f.tactile_taxels.shape[1] == 4  # all 4 channels preserved!
    assert paired_a.derived_2f.view_type == VIEW_TYPE_DERIVED_2F_FROM_4F
    assert paired_a.derived_2f.is_derived is True
    assert paired_a.derived_2f.finger_names == ("Index-Tip", "Middle-Tip")
    np.testing.assert_array_equal(paired_a.derived_2f.tactile_taxels, paired_b.derived_2f.tactile_taxels)
    np.testing.assert_array_equal(paired_a.derived_2f.resultant_wrench, paired_b.derived_2f.resultant_wrench)
    assert paired_a.derived_2f.raw_tactile_sha256 == paired_b.derived_2f.raw_tactile_sha256

    # Build multi-specimen, multi-pinch, paired 4F+derived-2F + eval dataset
    records = []
    for c_idx, cls in enumerate(BREAD_CLASSES[:2], start=1):
        for s_idx in range(1, 6):  # 5 collection specimens per class
            sid = f"SPEC-C{c_idx}-{s_idx:02d}"
            for p_idx in range(1, 4):  # 3 pinches each
                ep_id = f"{sid}_p{p_idx}"
                paired = derive_index_middle_by_name(
                    ts,
                    tax,
                    wr,
                    orig_names,
                    met,
                    episode_id=ep_id,
                    physical_specimen_id=sid,
                    batch_id=f"BATCH-{s_idx % 2}",
                    joint_class=cls,
                    split_role=SPLIT_ROLE_COLLECTION,
                )
                records.extend(paired.to_split_records())

        # Add 2 separate eval specimens per class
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

    # Total unique physical specimens = 10 collection + 4 eval = 14 (NOT doubled by derived views!)
    assert summary["total_unique_physical_specimens"] == 14
    train_s = summary["by_split"]["train"]
    val_s = summary["by_split"]["val"]
    eval_s = summary["by_split"]["eval"]
    assert train_s["unique_physical_specimens"] + val_s["unique_physical_specimens"] == 10
    assert eval_s["unique_physical_specimens"] == 4
    # Derived views equal native records in train and val, without inflating unique_physical_specimens
    assert train_s["derived_view_records"] == train_s["native_records"]
    assert val_s["derived_view_records"] == val_s["native_records"]
    assert train_s["total_records"] == 2 * train_s["native_records"]

    # Check that every physical specimen's full_4f and derived_2f landed in the exact same split
    split_for_spec: dict[str, set[str]] = {}
    for sname, recs in assigned["splits"].items():
        for r in recs:
            split_for_spec.setdefault(r["physical_specimen_id"], set()).add(sname)
    assert all(len(v) == 1 for v in split_for_spec.values())

    # verify_split_disjointness catches injected eval leakage into train
    bad_splits = {
        "train": list(assigned["splits"]["train"]) + [assigned["splits"]["eval"][0]],
        "val": list(assigned["splits"]["val"]),
        "eval": list(assigned["splits"]["eval"][1:]),
    }
    with pytest.raises(SplitSeparationError):
        verify_split_disjointness(bad_splits)


# ---------------------------------------------------------------------------
# 9. Replay Holdout Guard & Domain Comparison Engine Smoke Test
# ---------------------------------------------------------------------------


def test_replay_holdout_guard_blocks_untouched_holdout(tmp_path: Path):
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


def test_biomechanics_and_native_vs_derived_comparison_engine():
    # Verify real 4F recorded fixtures analyze cleanly
    fixture_manifest = json.loads((RECORDED_FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    bio_rows = []
    for item in fixture_manifest["fixtures"]:
        with np.load(RECORDED_FIXTURES_DIR / item["file"], allow_pickle=False) as d:
            ts = np.array(d["timestamps_s"], dtype=np.float64)
            tax = np.array(d["tactile_taxels"])
            wr = np.array(d["resultant_wrench"])
        row = compute_episode_finger_biomechanics(
            ts,
            tax,
            wr,
            item["finger_names"],
            joint_class=item["ground_truth_class"],
            episode_id=item["file"],
            physical_specimen_id=f"FIX-{item['file']}",
            split_bucket="fixture",
        )
        bio_rows.append(row)
    summary = summarize_four_finger_coupling(bio_rows)
    assert summary["n_episodes_analyzed"] == 4
    assert summary["n_native_2f_episodes_available"] == 0
    assert "Index-Tip" in summary["per_sensor"]
    assert "Middle-Tip" in summary["per_sensor"]

    # Verify matched 2F feature extraction is invariant to shuffled sensor order
    ts, tax_im, wr_im, _ = _make_synthetic_episode(finger_names=["Index-Tip", "Middle-Tip"], seed=5)
    f1 = extract_matched_2f_features(ts, tax_im, wr_im, ["Index-Tip", "Middle-Tip"])
    f2 = extract_matched_2f_features(ts, tax_im[:, [1, 0]], wr_im[:, [1, 0]], ["Middle-Tip", "Index-Tip"])
    assert f1 == pytest.approx(f2, abs=1e-6)

    # Verify compare_native_vs_derived_2f detects domain shift with specimen-grouped CV AUC
    native_rows = []
    derived_rows = []
    for s_idx in range(8):
        ts_n, tax_n, wr_n, _ = _make_synthetic_episode(
            finger_names=["Index-Tip", "Middle-Tip"], seed=100 + s_idx, fz_scale=1.5, fx_shift=0.6
        )
        ts_d, tax_d, wr_d, _ = _make_synthetic_episode(
            finger_names=["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
            seed=200 + s_idx,
            fz_scale=0.8,
            fx_shift=-0.2,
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
    comp = compare_native_vs_derived_2f(native_rows, derived_rows, max_folds=4)
    assert comp["overall"]["status"] == "ok"
    assert comp["overall"]["domain_classifier"]["status"] == "ok"
    assert comp["overall"]["domain_classifier"]["logreg_roc_auc"] >= 0.90
    assert "croissant|verified_fresh" in comp["per_class"]
