"""Offline verification tests for the PaXini Bread QA engine."""

from pathlib import Path

import paxini_bread_qa as qa


def test_all_simulated_conditions_classified_accurately() -> None:
    profiles = qa.load_bread_profiles()
    white_loaf = profiles["white_loaf"]

    expected = {
        "fresh_optimal": ("PASS", "fresh_optimal"),
        "stale_hard": ("REJECT", "stale_hard"),
        "underbaked_soggy": ("REJECT", "underbaked_soggy"),
        "overbaked_brittle": ("REJECT", "overbaked_brittle"),
        "hollow_uneven": ("REJECT", "hollow_uneven"),
    }

    for cond, (exp_verdict, exp_cond) in expected.items():
        frames = qa.simulate_bread_press(condition=cond, seed=42)
        segmenter = qa.ContactSegmenter()
        cycles = [c for f in frames if (c := segmenter.push(f)) is not None]
        assert len(cycles) == 1, f"Expected 1 segmented press cycle for {cond}, got {len(cycles)}"

        feats = qa.extract_bread_features(cycles[0])
        res = qa.evaluate_bread_qa(feats, white_loaf, sample_id=cond)

        assert res.verdict == exp_verdict, f"{cond}: expected verdict {exp_verdict}, got {res.verdict} ({res})"
        assert res.predicted_condition == exp_cond, f"{cond}: expected {exp_cond}, got {res.predicted_condition}"


def test_csv_roundtrip_and_vendor_lsb_replay(tmp_path: Path) -> None:
    frames = qa.simulate_bread_press(condition="fresh_optimal", seed=7)
    native_csv = tmp_path / "native.csv"
    qa.save_frames_csv(frames, native_csv)

    replayed = list(qa.iter_csv_frames(native_csv))
    assert len(replayed) == len(frames)
    assert abs(replayed[80].fz - frames[80].fz) < 1e-2

    # Verify vendor pxsr-gen3 LSB format (0.1 N/LSB)
    vendor_csv = tmp_path / "vendor.csv"
    vendor_csv.write_text(
        "Timestamp,1-2-1x1-X,1-2-1x1-Y,1-2-1x1-Z,1-2-NxN-X[0],1-2-NxN-Y[0],1-2-NxN-Z[0]\n"
        "12:00:00.000,1,-2,15,0,0,5\n"
        "12:00:00.050,2,-1,20,1,0,8\n",
        encoding="utf-8",
    )
    vendor_frames = list(qa.iter_csv_frames(vendor_csv))
    assert len(vendor_frames) == 2
    assert abs(vendor_frames[1].fz - 2.0) < 1e-6
    assert abs(vendor_frames[1].distributed[0, 2] - 0.8) < 1e-6
