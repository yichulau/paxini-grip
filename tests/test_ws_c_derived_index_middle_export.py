"""WS-C Addendum tests: read-only derived Index-Tip + Middle-Tip training view exporter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from paxini_grip.derived_export import (
    DERIVED_VIEW_NAME,
    DerivedExportError,
    TARGET_FINGER_ORDER,
    export_index_middle_pair_from_dir,
    export_index_middle_pair_from_zip,
    select_index_middle_indices,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_episode_fixture(
    root: Path,
    ep_id: str,
    finger_names: list[str] | None,
    *,
    channel_values: list[float],
    physical_specimen_id: str = "toko01-BKG01-L01-P01",
    omit_finger_names: bool = False,
) -> tuple[Path, Path]:
    """Write a synthetic raw episode where each finger channel has a unique signature force/taxel value."""
    ep_dir = root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    t_len = 25
    n_ch = len(channel_values)
    ts = np.arange(t_len, dtype=np.float64) * (1.0 / 91.0)
    wr = np.zeros((t_len, n_ch, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_ch, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_ch, 3), dtype=np.float32)

    for ci, val in enumerate(channel_values):
        # Include non-zero baseline offset to assert exporter NEVER re-tares!
        wr[:, ci, 0] = val * 0.1
        wr[:, ci, 1] = -val * 0.2
        wr[:, ci, 2] = val
        tax[:, ci, :10, 2] = int(round(val * 10))
        met[:, ci, 0] = val * 15.0

    npz_path = ep_dir / f"{ep_id}.npz"
    np.savez_compressed(
        npz_path,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
    )
    meta: dict = {
        "episode_id": ep_id,
        "physical_specimen_id": physical_specimen_id,
        "source_provenance": "original_physical",
        "original_source_provenance": "original_physical",
        "ground_truth_label": "verified_fresh",
        "ground_truth_source": "independent_batch_verification",
        "sample_rate_hz": 91.0,
        "duration_s": round(float(ts[-1]), 4),
        "data_quality_status": {"status": "GOLD", "reason_codes": [], "training_eligible": True},
        "npz_file": f"episodes/{ep_id}.npz",
    }
    if not omit_finger_names and finger_names is not None:
        meta["finger_names"] = finger_names
    meta_path = ep_dir / f"{ep_id}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path


def test_channel_selector_rules_for_all_verified_layouts():
    # 1. Index-first 4-finger -> [0, 1]
    r1 = select_index_middle_indices(["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"], 4)
    assert r1.ok and r1.indices == (0, 1)

    # 2. Thumb-first 4-finger -> [1, 2] (NEVER [0, 1]!)
    r2 = select_index_middle_indices(["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"], 4)
    assert r2.ok and r2.indices == (1, 2)

    # 3. 3-finger layout -> [0, 1]
    r3 = select_index_middle_indices(["Index-Tip", "Middle-Tip", "Little-Tip"], 3)
    assert r3.ok and r3.indices == (0, 1)

    # 4. Reversed order -> always outputs (Index-Tip, Middle-Tip) order!
    r4 = select_index_middle_indices(["Middle-Tip", "Thumb-Tip", "Index-Tip"], 3)
    assert r4.ok and r4.indices == (2, 0)

    # 5. Missing Index-Tip (Thumb, Middle, Ring, Little) -> REJECTED!
    r5 = select_index_middle_indices(["Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"], 4)
    assert not r5.ok and r5.reason == "missing_index_tip"

    # 6. Recorder default ("Ring-Tip", "Little-Tip") -> treated as UNKNOWN and rejected!
    r6 = select_index_middle_indices(["Ring-Tip", "Little-Tip"], 2)
    assert not r6.ok and r6.reason == "recorder_default_finger_names_unknown"

    # 7. Missing finger_names -> rejected!
    r7 = select_index_middle_indices(None, 4)
    assert not r7.ok and r7.reason == "missing_finger_names"

    # 8. Channel count mismatch -> rejected!
    r8 = select_index_middle_indices(["Index-Tip", "Middle-Tip", "Ring-Tip"], 4)
    assert not r8.ok and r8.reason.startswith("finger_names_channel_count_mismatch")

    # 9. Duplicate target finger names -> rejected!
    r9 = select_index_middle_indices(["Index-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"], 4)
    assert not r9.ok and r9.reason == "duplicate_target_finger_name"


def test_derived_export_handles_thumb_first_three_finger_missing_index_and_immutability(tmp_path: Path):
    src = tmp_path / "raw_dataset"
    out = tmp_path / "derived_index_middle"

    # Thumb-first layout: Thumb=9.9 (strongest!), Index=2.1, Middle=3.3, Ring=1.0
    # Must select Index (2.1) and Middle (3.3), NEVER strongest-two or [0, 1]!
    f_thumb = _write_episode_fixture(
        src,
        "ep_thumb_first",
        ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
        channel_values=[9.9, 2.1, 3.3, 1.0],
        physical_specimen_id="toko01-BKG01-L01-P01",
    )
    # 3-finger layout: Index=1.4, Middle=2.8, Little=5.5
    f_three = _write_episode_fixture(
        src,
        "ep_three_finger",
        ["Index-Tip", "Middle-Tip", "Little-Tip"],
        channel_values=[1.4, 2.8, 5.5],
        physical_specimen_id="toko01-BKG01-L01-P02",
    )
    # Missing Index-Tip layout (6 real HF recordings have this!) -> MUST skip
    f_missing = _write_episode_fixture(
        src,
        "ep_no_index",
        ["Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        channel_values=[4.0, 3.0, 2.0, 1.0],
        physical_specimen_id="toko01-BKG01-L02-P01",
    )
    # Recorder default ("Ring-Tip", "Little-Tip") -> MUST skip as unknown
    f_default = _write_episode_fixture(
        src,
        "ep_default_names",
        ["Ring-Tip", "Little-Tip"],
        channel_values=[2.5, 2.2],
    )
    # Missing finger_names -> MUST skip
    f_unknown = _write_episode_fixture(
        src,
        "ep_missing_names",
        None,
        channel_values=[2.5, 2.2],
        omit_finger_names=True,
    )

    all_src_files = [p for pair in (f_thumb, f_three, f_missing, f_default, f_unknown) for p in pair]
    shas_before = {p: _sha256(p) for p in all_src_files}

    # Refuses in-place or nested output directory
    with pytest.raises(DerivedExportError):
        export_index_middle_pair_from_dir(src, src)
    with pytest.raises(DerivedExportError):
        export_index_middle_pair_from_dir(src, src / "nested_out")

    manifest = export_index_middle_pair_from_dir(src, out)
    assert manifest["source_immutability_verified"] is True
    assert manifest["exported_count"] == 2
    assert manifest["skipped_count"] == 3
    assert manifest["derived_view"] == DERIVED_VIEW_NAME
    assert manifest["genuine_two_finger"] is False
    assert manifest["orientation_verified"] is False
    assert manifest["re_tared"] is False
    assert manifest["finger_names"] == list(TARGET_FINGER_ORDER)

    # Assert EVERY source file is bit-for-bit immutable
    for p, before_sha in shas_before.items():
        assert _sha256(p) == before_sha, f"Source file mutated: {p}"

    # Verify skipped reasons
    skip_map = {s["episode_id"]: s["skip_reason"] for s in manifest["skipped"]}
    assert skip_map["ep_no_index"] == "missing_index_tip"
    assert skip_map["ep_default_names"] == "recorder_default_finger_names_unknown"
    assert skip_map["ep_missing_names"] == "missing_finger_names"

    # Verify exported Thumb-first episode selected [1, 2] -> [Index=2.1, Middle=3.3] WITHOUT re-taring!
    exp_map = {e["source_episode_id"]: e for e in manifest["exported"]}
    tf_meta = exp_map["ep_thumb_first"]
    assert tf_meta["selected_channel_indices"] == [1, 2]
    assert tf_meta["finger_names"] == ["Index-Tip", "Middle-Tip"]
    assert tf_meta["derived_view"] == "index_middle_pair"
    assert tf_meta["genuine_two_finger"] is False
    assert tf_meta["orientation_verified"] is False
    assert tf_meta["re_tared"] is False
    assert tf_meta["is_new_specimen"] is False
    assert tf_meta["source_provenance"] == "derived"
    assert tf_meta["physical_specimen_id"] == "toko01-BKG01-L01-P01"
    assert tf_meta["source_file_sha256"] == shas_before[f_thumb[0]]
    assert tf_meta["data_quality_status"]["status"] == "GOLD"

    with np.load(out / tf_meta["npz_file"]) as d:
        wr = d["resultant_wrench"]
        tax = d["tactile_taxels"]
        assert wr.shape == (25, 2, 3)
        assert tax.shape == (25, 2, 85, 3)
        # Channel 0 == Index-Tip (2.1), Channel 1 == Middle-Tip (3.3); Thumb (9.9) excluded!
        np.testing.assert_allclose(wr[:, 0, 2], 2.1, atol=1e-5)
        np.testing.assert_allclose(wr[:, 1, 2], 3.3, atol=1e-5)
        assert int(tax[0, 0, 0, 2]) == 21
        assert int(tax[0, 1, 0, 2]) == 33

    # Verify 3-finger layout exported [0, 1] -> [Index=1.4, Middle=2.8]
    th_meta = exp_map["ep_three_finger"]
    assert th_meta["selected_channel_indices"] == [0, 1]
    with np.load(out / th_meta["npz_file"]) as d:
        np.testing.assert_allclose(d["resultant_wrench"][:, 0, 2], 1.4, atol=1e-5)
        np.testing.assert_allclose(d["resultant_wrench"][:, 1, 2], 2.8, atol=1e-5)


def test_derived_export_from_compressed_zip_preserves_zip_sha256(tmp_path: Path):
    src = tmp_path / "zip_src"
    _write_episode_fixture(
        src,
        "ep_z_thumb",
        ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
        channel_values=[8.0, 1.7, 2.9, 0.5],
        physical_specimen_id="toko02-BKG03-L01-P01",
    )
    _write_episode_fixture(
        src,
        "ep_z_missing",
        ["Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        channel_values=[5.0, 3.0, 2.0, 1.0],
    )
    zp = tmp_path / "shift_fixture.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("shift_meta.json", json.dumps({"shift_id": "fixture"}))
        for p in src.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(src)))

    zip_sha_before = _sha256(zp)
    out = tmp_path / "derived_from_zip"
    manifest = export_index_middle_pair_from_zip(zp, out)

    assert _sha256(zp) == zip_sha_before
    assert manifest["source_zip_sha256"] == zip_sha_before
    assert manifest["exported_count"] == 1
    assert manifest["skipped_count"] == 1
    assert manifest["skipped"][0]["skip_reason"] == "missing_index_tip"
    exp = manifest["exported"][0]
    assert exp["selected_channel_indices"] == [1, 2]
    assert exp["derived_view"] == "index_middle_pair"
    assert exp["genuine_two_finger"] is False
    assert exp["orientation_verified"] is False
    with np.load(out / exp["npz_file"]) as d:
        np.testing.assert_allclose(d["resultant_wrench"][:, 0, 2], 1.7, atol=1e-5)
        np.testing.assert_allclose(d["resultant_wrench"][:, 1, 2], 2.9, atol=1e-5)


def test_derived_export_real_hf_shift_zip_if_cached(tmp_path: Path):
    """When shared HF cache rev f5e872b4 is present, verify real shift zip export & immutability."""
    real_zip = Path(
        "/Users/yclau/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/"
        "snapshots/f5e872b406ffda029930e7fd7c828658adadd386/shifts/2026-12-28/20261228_glove_win_01.zip"
    )
    if not real_zip.exists():
        pytest.skip("Shared HF cache rev f5e872b4 not mounted on this host")
    sha_before = _sha256(real_zip)
    manifest = export_index_middle_pair_from_zip(real_zip, tmp_path / "real_derived_out")
    assert _sha256(real_zip) == sha_before
    assert manifest["source_immutability_verified"] is True
    assert manifest["exported_count"] > 0
    # 20261228_glove_win_01.zip contains both Thumb+Index+Middle+Ring (exported at [1,2])
    # and Thumb+Middle+Ring+Little (skipped as missing_index_tip)!
    assert any(e["selected_channel_indices"] == [1, 2] for e in manifest["exported"])
    assert any(s["skip_reason"] == "missing_index_tip" for s in manifest["skipped"])
    for e in manifest["exported"]:
        assert e["finger_names"] == ["Index-Tip", "Middle-Tip"]
        assert e["derived_view"] == "index_middle_pair"
        assert e["genuine_two_finger"] is False
        assert e["orientation_verified"] is False
        assert e["source_provenance"] == "derived"


def test_derived_export_counts_duplicate_and_nondict_zip_entries_and_never_invents_specimen_id(
    tmp_path: Path,
):
    src = tmp_path / "zip_nits"
    npz_p, meta_p = _write_episode_fixture(
        src,
        "ep_no_spec",
        ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        channel_values=[2.0, 3.0, 1.0, 0.5],
        physical_specimen_id="",
    )
    # Remove physical_specimen_id/sample_id/specimen_id from meta to verify exporter does NOT invent one
    m = json.loads(meta_p.read_text(encoding="utf-8"))
    m.pop("physical_specimen_id", None)
    meta_p.write_text(json.dumps(m), encoding="utf-8")

    zp = tmp_path / "nits.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.write(npz_p, arcname="a/episodes/ep_no_spec.npz")
        zf.write(meta_p, arcname="a/episodes/ep_no_spec_meta.json")
        # Exact duplicate under a second path
        zf.write(npz_p, arcname="b/episodes/ep_no_spec_dup.npz")
        zf.write(meta_p, arcname="b/episodes/ep_no_spec_dup_meta.json")
        # Non-dict JSON metadata
        zf.write(npz_p, arcname="c/episodes/ep_list.npz")
        zf.writestr("c/episodes/ep_list_meta.json", json.dumps(["not", "a", "dict"]))

    manifest = export_index_middle_pair_from_zip(zp, tmp_path / "out_nits")
    assert manifest["exported_count"] == 1
    assert manifest["skipped_count"] == 2
    skip_reasons = sorted(s["skip_reason"] for s in manifest["skipped"])
    assert skip_reasons == ["duplicate_raw_tactile_sha256", "non_dict_meta_json"]
    # Must NEVER invent physical_specimen_id from episode_id!
    assert manifest["exported"][0]["physical_specimen_id"] is None
    assert manifest["exported"][0]["source_specimen_id"] is None
