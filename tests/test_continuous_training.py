"""Tests for Private HF Factory Sync, Verified Game Recording & Nightly Continuous Trainer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.blind_classifier import TacNet91Hz
from paxini_grip.cli import build_parser
from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
from paxini_grip.hf_sync import load_hf_repo_config, pack_shift_archive, unpack_shift_archives
from paxini_grip.worker_compatibility import WorkerCompatibilityConfirmation
from scripts.continuous_train import run_continuous_training


def _synth_episode(n_fingers: int, stiff: bool, seed: int):
    rng = np.random.default_rng(seed)
    t_len = 64
    ts = np.linspace(0.0, 0.9, t_len, dtype=np.float64)
    env = np.sin(np.linspace(0.0, np.pi, t_len))
    wr = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((t_len, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((t_len, n_fingers, 3), dtype=np.float32)
    peak_fz = 4.5 if stiff else 2.2
    peak_area = 28.0 if stiff else 88.0
    peak_kpa = 310.0 if stiff else 105.0
    for fi in range(n_fingers):
        f_scale = 1.0 + 0.06 * rng.standard_normal()
        fz = np.clip(peak_fz * f_scale * env, 0.0, None)
        wr[:, fi, 2] = fz
        wr[:, fi, 0] = (0.35 if stiff else 0.75) * fz
        met[:, fi, 0] = peak_area * env
        met[:, fi, 1] = peak_kpa * env
        met[:, fi, 2] = np.abs(wr[:, fi, 0])
        n_act = 10 if stiff else 34
        tax[:, fi, :n_act, 2] = np.rint(np.clip((8.0 if stiff else 4.0) * env, 0, 120))[:, None].astype(np.int16)
    return ts, tax, wr, met


def _write_shift_dataset(root: Path, specimens: list[tuple[str, str, bool]], *, seed_base: int = 100) -> Path:
    rec = VisuoTactileDatasetRecorder(
        root,
        task="gen4_active_exploration",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip"),
    )
    for si, (label, sid, stiff) in enumerate(specimens):
        for step in range(1, 5):
            ts, tax, wr, met = _synth_episode(4, stiff=stiff, seed=seed_base + si * 20 + step)
            rec.save_episode(
                timestamps_s=ts,
                taxels_seq=tax,
                wrench_seq=wr,
                metrics_seq=met,
                metadata={
                    "object_label": label,
                    "sample_id": sid,
                    "trust_tier": "GOLD",
                    "was_correction": step == 4,
                    "qa_code": "PASS" if not stiff else "REJECT",
                    "exploration_id": f"{sid}_exp01",
                    "step_index": step,
                    "region": "surface_slide" if step == 3 else f"zone_{step}",
                    "action_type": "slide" if step == 3 else "squeeze",
                    "operator_id": "worker_01",
                },
            )
    return root


def test_pack_and_unpack_shift_archive_roundtrip(tmp_path: Path):
    shift_dir = _write_shift_dataset(
        tmp_path / "shift_raw",
        [("fresh_soft_bun", "bun_A", False), ("stale_baguette", "bag_A", True)],
    )
    zip_out = tmp_path / "inbox" / "shifts" / "20261223_worker01.zip"
    meta = pack_shift_archive(shift_dir, zip_out, worker_id="worker_01", shift_id="20261223_worker01", mode="collect")
    assert zip_out.exists()
    assert meta["episode_count"] == 8
    assert meta["worker_id"] == "worker_01"
    assert len(meta["zip_sha256"]) == 64

    unpacked = unpack_shift_archives([zip_out], tmp_path / "unpacked")
    assert len(unpacked) == 1
    assert (unpacked[0] / "manifest.json").exists()
    # Second call uses sha256 cache cleanly
    unpacked_again = unpack_shift_archives([zip_out], tmp_path / "unpacked")
    assert unpacked_again == unpacked


def test_hf_repo_config_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".env").write_text(
        "PAXINI_HF_MODEL_REPO=YiChuLau/private-model\nPAXINI_HF_DATASET_REPO=YiChuLau/private-shifts\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("PAXINI_HF_MODEL_REPO", raising=False)
    monkeypatch.delenv("PAXINI_HF_DATASET_REPO", raising=False)
    cfg = load_hf_repo_config(repo_root=tmp_path)
    assert cfg == {"model_repo": "YiChuLau/private-model", "dataset_repo": "YiChuLau/private-shifts"}


def test_continuous_train_promotes_archives_and_respects_no_regression_gate(tmp_path: Path):
    # Create 2 shifts with 4 distinct unseen specimens per class (so train & test splits both have both classes)
    s1 = _write_shift_dataset(
        tmp_path / "s1",
        [
            ("fresh_soft_bun", "bun_1", False),
            ("fresh_soft_bun", "bun_2", False),
            ("stale_baguette", "bag_1", True),
            ("stale_baguette", "bag_2", True),
        ],
        seed_base=10,
    )
    s2 = _write_shift_dataset(
        tmp_path / "s2",
        [
            ("fresh_soft_bun", "bun_3", False),
            ("fresh_soft_bun", "bun_4", False),
            ("stale_baguette", "bag_3", True),
            ("stale_baguette", "bag_4", True),
        ],
        seed_base=300,
    )
    inbox = tmp_path / "inbox"
    pack_shift_archive(s1, inbox / "shifts" / "shift_1.zip", worker_id="w1", shift_id="shift_1")
    pack_shift_archive(s2, inbox / "shifts" / "shift_2.zip", worker_id="w2", shift_id="shift_2")

    prod_model = tmp_path / "models" / "paper_bag_tacnet.npz"
    archive_dir = tmp_path / "models" / "archive"
    evo_log = tmp_path / "models" / "evolution_log.json"
    report_md = tmp_path / "models" / "FACTORY_REPORT.md"
    state_dir = tmp_path / "factory_state"

    # Run 1: Initial training (no prod model yet) -> promotes Gen 1 cleanly
    compat_r1 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_continuous_train_r1",
        allowed_specimen_ids=frozenset(
            {"bun_1", "bun_2", "bun_3", "bun_4", "bag_1", "bag_2", "bag_3", "bag_4"}
        ),
    )
    r1 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=archive_dir,
        evolution_log_path=evo_log,
        report_md_path=report_md,
        prefer_torch=False,
        worker_compatibility=compat_r1,
    )
    assert r1["promoted"] is True
    assert r1["candidate_generation"] == 1
    assert r1["candidate_accuracy"] >= 0.90
    assert prod_model.exists()
    assert report_md.exists()
    assert "Paxini Gen-4 Validation Matrix" in report_md.read_text(encoding="utf-8")

    # Run 1b: Re-running on identical unchanged data is prevented (duplicate-training prevention)
    r_dup = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=archive_dir,
        evolution_log_path=evo_log,
        report_md_path=report_md,
        prefer_torch=False,
        worker_compatibility=compat_r1,
    )
    assert r_dup["skipped_duplicate"] is True
    assert r_dup["promoted"] is False
    assert r_dup["decision_code"] == "SKIPPED_DUPLICATE"

    # Run 2: Add new clean verified specimens -> expands specimen evidence at 100%, promotes Gen 2 & archives Gen 1
    s2b = _write_shift_dataset(
        tmp_path / "s2b",
        [
            ("fresh_soft_bun", "bun_5", False),
            ("stale_baguette", "bag_5", True),
        ],
        seed_base=500,
    )
    pack_shift_archive(s2b, inbox / "shifts" / "shift_2b.zip", worker_id="w2", shift_id="shift_2b")
    compat_r2 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_continuous_train_r2",
        allowed_specimen_ids=compat_r1.allowed_specimen_ids | frozenset({"bun_5", "bag_5"}),
    )
    r2 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=archive_dir,
        evolution_log_path=evo_log,
        report_md_path=report_md,
        prefer_torch=False,
        worker_compatibility=compat_r2,
    )
    assert r2["promoted"] is True
    assert r2["candidate_generation"] == 2
    assert (archive_dir / "gen_001_tacnet.npz").exists()
    loaded_prod = TacNet91Hz.load(prod_model)
    assert loaded_prod.model_generation == 2

    # Run 3: Poison a new shift with flipped labels -> Hardened No-Regression Gate MUST hold Gen 2 in production!
    s_bad = _write_shift_dataset(
        tmp_path / "s_bad",
        [
            ("fresh_soft_bun", "bad_1", True),
            ("fresh_soft_bun", "bad_2", True),
            ("fresh_soft_bun", "bad_3", True),
            ("fresh_soft_bun", "bad_4", True),
            ("stale_baguette", "bad_5", False),
            ("stale_baguette", "bad_6", False),
            ("stale_baguette", "bad_7", False),
            ("stale_baguette", "bad_8", False),
        ],
        seed_base=700,
    )
    pack_shift_archive(s_bad, inbox / "shifts" / "shift_3_poison.zip", worker_id="w_bad", shift_id="shift_3_poison")
    compat_r3 = WorkerCompatibilityConfirmation(
        confirmed=True,
        confirmed_by="unit_test_reviewer",
        confirmed_at_utc="2027-01-01T00:00:00+00:00",
        verification_evidence="unit_test_continuous_train_r3",
        allowed_specimen_ids=compat_r2.allowed_specimen_ids | frozenset({f"bad_{i}" for i in range(1, 9)}),
    )
    r3 = run_continuous_training(
        prod_model_path=prod_model,
        state_dir=state_dir,
        inbox_dir=inbox,
        archive_dir=archive_dir,
        evolution_log_path=evo_log,
        report_md_path=report_md,
        max_drop_pp=0.0,
        prefer_torch=False,
        worker_compatibility=compat_r3,
    )
    # Prod Gen 2 stays untouched when candidate degrades on locked test specimens
    assert r3["promoted"] is False
    assert TacNet91Hz.load(prod_model).model_generation == 2
    log_entries = json.loads(evo_log.read_text(encoding="utf-8"))
    assert len(log_entries) == 3 and log_entries[-1]["promoted"] is False


def test_factory_cli_subcommands_parse_cleanly():
    parser = build_parser()
    a1 = parser.parse_args([
        "factory-setup",
        "--model-repo", "YiChuLau/private-model",
        "--dataset-repo", "YiChuLau/private-shifts",
    ])
    assert a1.model_repo == "YiChuLau/private-model"
    a2 = parser.parse_args(["factory-shift", "--worker", "worker_01", "--mode", "game", "--no-sync"])
    assert a2.worker == "worker_01" and a2.mode == "game" and a2.no_sync is True
    a3 = parser.parse_args(["challenge", "--game", "--record-verified", "--operator-id", "worker_01"])
    assert a3.game is True and a3.record_verified is True and a3.operator == "worker_01"
