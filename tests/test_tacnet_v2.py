"""Unit tests for TacNetV2 (85-taxel spatial + temporal + physics pure-NumPy classifier)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    OnlineRecursiveAdapter,
    TacNet91Hz,
    extract_episode_tensors,
)
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_JOINT_CLASSES,
    EXTRA_PHYS_DIM,
    REQUIRED_V2_WEIGHT_KEYS,
    SPATIAL_CHANNELS,
    SPATIAL_TAXELS,
    V2_EMBED_DIM,
    V2_PHYS_DIM,
    TacNetV2,
    extract_spatial_from_taxels,
    is_tacnet_v2_checkpoint,
    load_tactile_model,
)


def _synthetic_pinch(n_fingers: int = 4, n_frames: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.0, n_frames / 91.0, n_frames, dtype=np.float64)
    profile = np.sin(np.linspace(0.0, np.pi, n_frames)) ** 1.5
    taxels = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.float32)
    for fi in range(n_fingers):
        active_ids = np.arange(10 + fi * 5, 35 + fi * 5) % 85
        for tid in active_ids:
            taxels[:, fi, tid, 2] = (profile * (30.0 + rng.uniform(0, 20.0))).astype(np.float32)
            taxels[:, fi, tid, 0] = (profile * rng.uniform(-8.0, 8.0)).astype(np.float32)
            taxels[:, fi, tid, 1] = (profile * rng.uniform(-8.0, 8.0)).astype(np.float32)
    wrench = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    wrench[:, :, 2] = (profile[:, None] * 2.5).astype(np.float32)
    wrench[:, :, 0] = (profile[:, None] * 0.4).astype(np.float32)
    return ts, taxels, wrench


def _random_v2_model(n_classes: int = 6, seed: int = 7) -> TacNetV2:
    rng = np.random.default_rng(seed)
    shapes = {
        "seq_stem_w": (64, 6, 5), "seq_stem_b": (64,),
        "seq_b1_c1_w": (64, 64, 5), "seq_b1_c1_b": (64,), "seq_b1_c2_w": (64, 64, 5), "seq_b1_c2_b": (64,),
        "seq_b2_c1_w": (64, 64, 5), "seq_b2_c1_b": (64,), "seq_b2_c2_w": (64, 64, 5), "seq_b2_c2_b": (64,),
        "seq_b3_c1_w": (64, 64, 3), "seq_b3_c1_b": (64,), "seq_b3_c2_w": (64, 64, 3), "seq_b3_c2_b": (64,),
        "seq_attn1_w": (32, 64, 1), "seq_attn1_b": (32,), "seq_attn2_w": (1, 32, 1), "seq_attn2_b": (1,),
        "sp_stem_w": (48, SPATIAL_CHANNELS, 5), "sp_stem_b": (48,),
        "sp_b1_c1_w": (48, 48, 5), "sp_b1_c1_b": (48,), "sp_b1_c2_w": (48, 48, 5), "sp_b1_c2_b": (48,),
        "sp_b2_c1_w": (48, 48, 3), "sp_b2_c1_b": (48,), "sp_b2_c2_w": (48, 48, 3), "sp_b2_c2_b": (48,),
        "sp_attn1_w": (24, 48, 1), "sp_attn1_b": (24,), "sp_attn2_w": (1, 24, 1), "sp_attn2_b": (1,),
        "phys_l1_w": (96, V2_PHYS_DIM), "phys_l1_b": (96,), "phys_l2_w": (64, 96), "phys_l2_b": (64,),
        "fuse_l1_w": (128, 64 * 3 + 48 * 3 + 64), "fuse_l1_b": (128,),
        "fuse_l2_w": (V2_EMBED_DIM, 128), "fuse_l2_b": (V2_EMBED_DIM,),
        "head_w": (n_classes, V2_EMBED_DIM), "head_b": (n_classes,),
        "phys_mean": (V2_PHYS_DIM,), "phys_std": (V2_PHYS_DIM,),
        "seq_mean": (6,), "seq_std": (6,),
        "sp_mean": (SPATIAL_CHANNELS,), "sp_std": (SPATIAL_CHANNELS,),
        "temperature": (1,),
        "class_centroids": (n_classes, V2_EMBED_DIM),
        "ood_inv_cov": (V2_EMBED_DIM, V2_EMBED_DIM),
        "ood_threshold": (1,),
    }
    w = {}
    for k, sh in shapes.items():
        if k.endswith("_std") or k == "temperature":
            w[k] = np.ones(sh, dtype=np.float32)
        elif k == "ood_inv_cov":
            w[k] = np.eye(V2_EMBED_DIM, dtype=np.float32)
        elif k == "ood_threshold":
            w[k] = np.array([10.0], dtype=np.float32)
        elif k.endswith("_mean"):
            w[k] = np.zeros(sh, dtype=np.float32)
        else:
            w[k] = (rng.standard_normal(sh) * 0.05).astype(np.float32)
    assert set(REQUIRED_V2_WEIGHT_KEYS).issubset(w.keys())
    return TacNetV2(weights=w, meta={"class_names": list(DEFAULT_BAKERY_JOINT_CLASSES)[:n_classes], "model_generation": 4})


def test_spatial_extractor_handles_2_and_4_finger_gloves():
    for nf in (2, 3, 4):
        ts, tax, wr = _synthetic_pinch(n_fingers=nf, seed=nf)
        sp, ex = extract_spatial_from_taxels(tax, wr)
        assert sp.shape == (SPATIAL_CHANNELS, SPATIAL_TAXELS)
        assert ex.shape == (EXTRA_PHYS_DIM,)
        assert np.all(np.isfinite(sp))
        assert np.all(np.isfinite(ex))
        assert float(sp[0].max()) == pytest.approx(1.0, abs=1e-4)

        ep = extract_episode_tensors(ts, tax, wr)
        assert ep.x_spatial is not None and ep.x_spatial.shape == (SPATIAL_CHANNELS, SPATIAL_TAXELS)
        assert ep.x_extra_phys is not None and ep.x_extra_phys.shape == (EXTRA_PHYS_DIM,)


def test_tacnet_v2_save_load_auto_dispatch_and_online_adapter(tmp_path: Path):
    v2 = _random_v2_model(n_classes=6)
    v2_path = tmp_path / "bakery_tacnet_v2.npz"
    v2.save(v2_path)
    assert is_tacnet_v2_checkpoint(v2_path) is True

    loaded_v2 = load_tactile_model(v2_path)
    assert isinstance(loaded_v2, TacNetV2)

    v1 = TacNet91Hz.create_bootstrap_model()
    v1_path = tmp_path / "legacy_v1.npz"
    v1.save(v1_path)
    assert is_tacnet_v2_checkpoint(v1_path) is False
    loaded_v1 = load_tactile_model(v1_path)
    assert isinstance(loaded_v1, TacNet91Hz)

    ts, tax, wr = _synthetic_pinch(n_fingers=4, seed=11)
    ep = extract_episode_tensors(ts, tax, wr)
    pred = loaded_v2.predict(ep)
    assert pred.source == "tacnet_v2_spatial"
    assert pred.embedding.shape == (V2_EMBED_DIM,)
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4

    sku_p = loaded_v2.marginal_sku_probs(pred.probabilities)
    fr_p = loaded_v2.marginal_freshness_probs(pred.probabilities)
    assert set(sku_p.keys()) == {"croissant", "soft_bun", "white_sandwich_bread"}
    assert set(fr_p.keys()) == {"verified_fresh", "verified_stale"}
    best_fr, cond_p = loaded_v2.sku_conditioned_freshness(pred.probabilities, "croissant")
    assert best_fr in ("verified_fresh", "verified_stale")
    assert 0.5 <= cond_p <= 1.0 + 1e-6

    # Drop-in compatibility with OnlineRecursiveAdapter (predict, update, undo)
    adapter = OnlineRecursiveAdapter(loaded_v2)
    p0 = adapter.predict(ep)
    assert p0.predicted_class == pred.predicted_class
    ok = adapter.update(ep, "croissant|verified_fresh", trust_tier="GOLD")
    assert ok is True
    p1 = adapter.predict(ep)
    assert abs(sum(p1.probabilities.values()) - 1.0) < 1e-4
    assert adapter.undo() is True


def test_shipped_bakery_tacnet_v2_checkpoint_loads_and_predicts():
    ckpt = Path("models/bakery_tacnet_v2.npz")
    if not ckpt.exists():
        pytest.skip("models/bakery_tacnet_v2.npz not present")
    model = load_tactile_model(ckpt)
    assert isinstance(model, TacNetV2)
    assert model.class_names == list(DEFAULT_BAKERY_JOINT_CLASSES)
    assert model.total_episodes >= 2000
    for nf in (2, 4):
        ts, tax, wr = _synthetic_pinch(n_fingers=nf, seed=99 + nf)
        ep = extract_episode_tensors(ts, tax, wr)
        pred = model.predict(ep)
        assert pred.predicted_class in DEFAULT_BAKERY_JOINT_CLASSES
        assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4
        assert "fresh_prob_pct" in pred.summary


def test_tacnet_v2_backbone_fingerprint_and_adapter_state_roundtrip(tmp_path: Path):
    m1 = _random_v2_model(n_classes=6, seed=21)
    m2 = _random_v2_model(n_classes=6, seed=21)
    fp1 = m1.backbone_fingerprint()
    assert len(fp1) == 64
    assert m2.backbone_fingerprint() == fp1

    ckpt = tmp_path / "v2_fp.npz"
    m1.model_banner = "PAXINI TacNetV2 | unit-test banner"
    m1.model_sha256 = m1.canonical_model_sha256()
    m1.save(ckpt)

    reloaded = load_tactile_model(ckpt)
    assert isinstance(reloaded, TacNetV2)
    assert reloaded.backbone_fingerprint() == fp1
    assert reloaded.model_banner == "PAXINI TacNetV2 | unit-test banner"
    assert reloaded.model_sha256 == m1.canonical_model_sha256()

    adapter = OnlineRecursiveAdapter(reloaded)
    tel = adapter.telemetry()
    assert tel["backbone_fingerprint"] == fp1

    # Save & reload empty Tier-1 state to verify TacNetV2.backbone_fingerprint() compatibility check
    state_path = tmp_path / "online_state.npz"
    adapter.save_state(state_path)

    adapter2 = OnlineRecursiveAdapter(reloaded)
    assert adapter2.load_state(state_path) is True
    assert adapter2.check_state_compatibility(state_path)["compatible"] is True

    # Mutated backbone must fail-closed on fingerprint mismatch
    m_other = _random_v2_model(n_classes=6, seed=99)
    assert m_other.backbone_fingerprint() != fp1
    adapter_other = OnlineRecursiveAdapter(m_other)
    assert adapter_other.load_state(state_path) is False


def test_cli_challenge_frozen_eval_prints_banner_and_embedded_hash(tmp_path: Path, monkeypatch, capsys):
    from paxini_grip import challenge_runner, cli

    v2 = _random_v2_model(n_classes=6, seed=33)
    expected_sha = v2.canonical_model_sha256()
    expected_banner = f"PAXINI TacNetV2 | candidate=unit_test | model_sha256={expected_sha[:16]}"
    v2.model_banner = expected_banner
    v2.model_sha256 = expected_sha
    ckpt = tmp_path / "cand_v2.npz"
    v2.save(ckpt)

    parser = cli.build_parser()
    args = parser.parse_args(["challenge", "--model", str(ckpt), "--frozen-eval", "--no-viewer"])
    assert args.frozen_eval is True
    assert args.model == ckpt

    # Exercise real CLI model-loading path without requiring a physical serial glove
    def _stop_before_hardware(*_args, **_kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(challenge_runner, "_open_boards", _stop_before_hardware)
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=ckpt,
        online_state_path=tmp_path / "untouched_online_state.npz",
        live_dataset_dir=tmp_path / "live_ds",
        frozen_eval=True,
        no_viewer=True,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert expected_banner in out
    assert f"{expected_sha} [VERIFIED]" in out
    assert v2.backbone_fingerprint() in out
    assert "DISABLED (isolated frozen eval" in out
    assert not (tmp_path / "untouched_online_state.npz").exists()


def test_ws_d_round2_candidate_checkpoints_have_valid_banner_sha_and_fingerprint():
    cand_dir = Path("models/candidates/ws_d_round2")
    if not cand_dir.exists():
        pytest.skip("models/candidates/ws_d_round2 not present")
    npzs = sorted(cand_dir.glob("*.npz"))
    assert len(npzs) >= 6
    for npz in npzs:
        m = load_tactile_model(npz)
        assert isinstance(m, TacNetV2)
        assert m.model_banner and "PAXINI TacNetV2" in m.model_banner
        assert m.model_sha256 and len(m.model_sha256) == 64
        assert m.canonical_model_sha256() == m.model_sha256
        fp = m.backbone_fingerprint()
        assert len(fp) == 64
        assert OnlineRecursiveAdapter(m).telemetry()["backbone_fingerprint"] == fp


