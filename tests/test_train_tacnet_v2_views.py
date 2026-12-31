"""Focused unit tests for `scripts/train_tacnet_v2.py` named 2F sensor selection and manifest parsing.

Covers all 4 real dataset manifest layouts:
  1. `Index-Tip`, `Middle-Tip`, `Ring-Tip`, `Little-Tip` (4F standard)
  2. `Index-Tip`, `Middle-Tip`, `Little-Tip` (3F missing Ring-Tip)
  3. `Thumb-Tip`, `Index-Tip`, `Middle-Tip`, `Ring-Tip` (4F with Thumb-Tip at index 0)
  4. `Thumb-Tip`, `Middle-Tip`, `Ring-Tip`, `Little-Tip` (4F lacking Index-Tip)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_tacnet_v2_module():
    script_path = REPO_ROOT / "scripts" / "train_tacnet_v2.py"
    spec = importlib.util.spec_from_file_location("train_tacnet_v2_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_index_manifest_episodes_extracts_top_level_finger_names(tmp_path: Path):
    mod = _load_train_tacnet_v2_module()

    layouts = {
        "d1_imrl": (
            "sha_imrl",
            ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        ),
        "d2_iml": (
            "sha_iml",
            ["Index-Tip", "Middle-Tip", "Little-Tip"],
        ),
        "d3_timr": (
            "sha_timr",
            ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
        ),
        "d4_tmrl": (
            "sha_tmrl",
            ["Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"],
        ),
    }

    ds_dirs = []
    needed = set()
    for folder, (sha, fnames) in layouts.items():
        d = tmp_path / folder
        ep_dir = d / "episodes"
        ep_dir.mkdir(parents=True)
        npz_path = ep_dir / "ep_0001.npz"
        np.savez(npz_path, timestamps_s=np.zeros(4))
        manifest = {
            "finger_names": fnames,
            "episodes": [
                {
                    "episode_id": "ep_0001",
                    "raw_tactile_sha256": sha,
                    "npz_file": "episodes/ep_0001.npz",
                }
            ],
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        ds_dirs.append(d)
        needed.add(sha)

    indexed = mod.index_manifest_episodes(ds_dirs, needed)
    assert set(indexed.keys()) == needed
    for _folder, (sha, expected_fnames) in layouts.items():
        npz_p, got_fnames = indexed[sha]
        assert npz_p.exists()
        assert got_fnames == tuple(expected_fnames)


@pytest.mark.parametrize(
    "finger_names,f_peaks,expected_indices,expected_names",
    [
        # 1. Standard 4F: Index/Middle/Ring/Little — fallback triggers (3rd force <= 10% of max)
        (
            ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
            np.array([0.05, 0.04, 4.0, 3.5], dtype=np.float32),
            [0, 1],
            ("Index-Tip", "Middle-Tip"),
        ),
        # 2. 3F: Index/Middle/Little — fallback triggers (3rd force <= 10% of max)
        (
            ("Index-Tip", "Middle-Tip", "Little-Tip"),
            np.array([0.05, 3.0, 4.0], dtype=np.float32),
            [0, 1],
            ("Index-Tip", "Middle-Tip"),
        ),
        # 3. 4F with Thumb-Tip at index 0: Thumb/Index/Middle/Ring — MUST select [1, 2], NOT [0, 1]!
        (
            ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"),
            np.array([4.5, 0.05, 0.02, 3.8], dtype=np.float32),
            [1, 2],
            ("Index-Tip", "Middle-Tip"),
        ),
        # 4. 4F lacking Index-Tip: Thumb/Middle/Ring/Little — MUST fall back to top-2 peak force [2, 3], NOT [0, 1]!
        (
            ("Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
            np.array([0.04, 0.03, 4.2, 3.7], dtype=np.float32),
            [2, 3],
            ("Ring-Tip", "Little-Tip"),
        ),
    ],
)
def test_select_alt2_indices_fallback_across_all_four_manifest_layouts(
    finger_names, f_peaks, expected_indices, expected_names
):
    mod = _load_train_tacnet_v2_module()
    got = mod.select_alt2_indices(f_peaks, finger_names=finger_names)
    assert got == expected_indices
    assert tuple(finger_names[i] for i in got) == expected_names

    # Direct helper check as well
    got_direct = mod.select_index_middle_or_top2(f_peaks, finger_names=finger_names)
    assert got_direct == expected_indices


def test_select_alt2_indices_strong_third_finger_and_missing_names_fallback():
    mod = _load_train_tacnet_v2_module()

    # When 3rd-strongest finger has >10% of max force, alt2 picks sorted (strongest, 3rd-strongest)
    fnames = ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    peaks_strong = np.array([1.0, 4.0, 3.0, 2.0], dtype=np.float32)  # order: 0(1.0), 3(2.0), 2(3.0), 1(4.0)
    assert mod.select_alt2_indices(peaks_strong, finger_names=fnames) == [1, 3]

    # When finger_names is None/empty and fallback triggers, falls back to top-2 peak force (never hardcoded [0, 1])
    peaks_weak = np.array([0.01, 0.02, 5.0, 4.0], dtype=np.float32)
    assert mod.select_alt2_indices(peaks_weak, finger_names=None) == [2, 3]
    assert mod.select_index_middle_or_top2(peaks_weak, finger_names=()) == [2, 3]

    # 2-finger layout without Index-Tip+Middle-Tip uses top-2 force indices cleanly
    assert mod.select_alt2_indices(np.array([2.0, 3.5]), finger_names=("Ring-Tip", "Little-Tip")) == [0, 1]
    # Reordered 2-finger layout with Middle-Tip before Index-Tip preserves Index-Tip then Middle-Tip
    assert mod.select_alt2_indices(np.array([2.0, 3.5]), finger_names=("Middle-Tip", "Index-Tip")) == [1, 0]
