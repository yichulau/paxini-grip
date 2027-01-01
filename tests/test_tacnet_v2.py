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
    EXTRA_PHYS_FEATURE_NAMES,
    REQUIRED_V2_WEIGHT_KEYS,
    SPATIAL_CHANNEL_NAMES,
    SPATIAL_CHANNELS,
    SPATIAL_TAXELS,
    V2_EMBED_DIM,
    V2_PHYS_DIM,
    V2_PHYS_FEATURE_NAMES,
    TacNetV2,
    compose_tacnet_v2_phys,
    compute_tacnet_v2_norm_stats,
    export_torch_tacnet_v2_weights,
    extract_spatial_from_taxels,
    is_tacnet_v2_checkpoint,
    load_folded_tacnet_v2_into_torch,
    load_tactile_model,
    preprocess_tacnet_v2_episode,
    standardize_tacnet_v2_inputs,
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


def test_canonical_preprocessing_parity_train_eval_and_live():
    """Verify bit-identical 40-dim phys, 6x64 seq, and 10x85 spatial features across raw, eval, and live paths."""
    from scripts.clp_studio_worker import _extract_tacnet_v2_episode_arrays

    assert len(EXTRA_PHYS_FEATURE_NAMES) == EXTRA_PHYS_DIM == 12
    assert len(V2_PHYS_FEATURE_NAMES) == V2_PHYS_DIM == 40
    assert len(SPATIAL_CHANNEL_NAMES) == SPATIAL_CHANNELS == 10

    # Fail-closed guard: 28-dim without x_extra_phys must raise unless allow_zero_extra=True
    with pytest.raises(ValueError, match="40-dim"):
        compose_tacnet_v2_phys(np.zeros((28,), dtype=np.float32), None, allow_zero_extra=False)

    model = _random_v2_model(n_classes=6, seed=123)
    adapter = OnlineRecursiveAdapter(model)
    stats = model.norm_stats()

    raw_batch_p, raw_batch_s, raw_batch_sp = [], [], []
    for nf in (2, 3, 4):
        ts, tax, wr = _synthetic_pinch(n_fingers=nf, seed=50 + nf)
        fnames = ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"][:nf]

        # Path 1: Canonical direct raw-array preprocessing (training / eval from NPZ)
        inp_raw = preprocess_tacnet_v2_episode(ts, tax, wr, None, finger_names=fnames)
        assert inp_raw.x_phys.shape == (V2_PHYS_DIM,)
        assert inp_raw.x_seq.shape == (6, 64)
        assert inp_raw.x_spatial.shape == (SPATIAL_CHANNELS, SPATIAL_TAXELS)

        # Path 2: Live inference path (challenge_runner / worker_mode -> extract_episode_tensors)
        ep_live = extract_episode_tensors(ts, tax, wr, None, finger_names=fnames)
        inp_live = preprocess_tacnet_v2_episode(ep_live)

        # Path 3: CLP Studio Worker training path
        xp_w, xs_w, xsp_w = _extract_tacnet_v2_episode_arrays(ep_live)

        assert np.array_equal(inp_raw.x_phys, inp_live.x_phys)
        assert np.array_equal(inp_raw.x_seq, inp_live.x_seq)
        assert np.array_equal(inp_raw.x_spatial, inp_live.x_spatial)
        assert np.array_equal(inp_raw.x_phys, xp_w)
        assert np.array_equal(inp_raw.x_seq, xs_w)
        assert np.array_equal(inp_raw.x_spatial, xsp_w)

        # Single-item vs batched standardization bit-parity
        xp_s1, xs_s1, xsp_s1 = standardize_tacnet_v2_inputs(inp_raw.x_phys, inp_raw.x_seq, inp_raw.x_spatial, stats)
        xp_sb, xs_sb, xsp_sb = standardize_tacnet_v2_inputs(
            inp_raw.x_phys[None, :], inp_raw.x_seq[None, :, :], inp_raw.x_spatial[None, :, :], stats
        )
        assert np.array_equal(xp_s1, xp_sb[0])
        assert np.array_equal(xs_s1, xs_sb[0])
        assert np.array_equal(xsp_s1, xsp_sb[0])

        # Direct forward vs live adapter.predict_frozen exact parity
        lg_dir, p_dir, z_dir, _, _ = model.forward(inp_raw.x_phys, inp_raw.x_seq, inp_raw.x_spatial)
        pred_live = adapter.predict_frozen(ep_live)
        assert np.array_equal(z_dir, pred_live.embedding)
        for ci, cname in enumerate(model.class_names):
            assert pred_live.probabilities[cname] == pytest.approx(float(p_dir[ci]), abs=1e-7)

        raw_batch_p.append(inp_raw.x_phys)
        raw_batch_s.append(inp_raw.x_seq)
        raw_batch_sp.append(inp_raw.x_spatial)

    computed_stats = compute_tacnet_v2_norm_stats(
        np.stack(raw_batch_p, axis=0),
        np.stack(raw_batch_s, axis=0),
        np.stack(raw_batch_sp, axis=0),
    )
    assert computed_stats.phys_mean.shape == (V2_PHYS_DIM,)
    assert computed_stats.phys_std.shape == (V2_PHYS_DIM,)
    assert np.all(computed_stats.phys_std >= 1e-6)


def test_tacnet_v2_torch_forward_backward_step_export_reload_parity(tmp_path: Path):
    """Prove PyTorch forward, backward, AdamW step, export & reload parity (< 1e-5)."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    ckpt = Path("models/bakery_tacnet_v2.npz")
    base_np = load_tactile_model(ckpt) if ckpt.exists() else _random_v2_model(n_classes=6, seed=7)
    assert isinstance(base_np, TacNetV2)

    torch.manual_seed(42)
    pt_model, norm_stats = load_folded_tacnet_v2_into_torch(base_np)

    # Build a small batch of 6 episodes (mix of 2F and 4F)
    eps = []
    for i in range(6):
        ts, tax, wr = _synthetic_pinch(n_fingers=(4 if i % 2 == 0 else 2), seed=200 + i)
        eps.append(preprocess_tacnet_v2_episode(ts, tax, wr))

    Xp = np.stack([e.x_phys for e in eps], axis=0)
    Xs = np.stack([e.x_seq for e in eps], axis=0)
    Xsp = np.stack([e.x_spatial for e in eps], axis=0)
    xp_s, xs_s, xsp_s = standardize_tacnet_v2_inputs(Xp, Xs, Xsp, norm_stats)

    # 1. Pre-step forward parity (PyTorch vs pure-NumPy)
    pt_model.eval()
    with torch.no_grad():
        lg_pt0, z_pt0 = pt_model(
            torch.from_numpy(xp_s), torch.from_numpy(xs_s), torch.from_numpy(xsp_s)
        )
    lg_np0 = np.stack([base_np.forward_episode(e.episode)[0] for e in eps], axis=0)
    z_np0 = np.stack([base_np.forward_episode(e.episode)[2] for e in eps], axis=0)
    assert float(np.max(np.abs(lg_pt0.numpy() - lg_np0))) < 1e-5
    assert float(np.max(np.abs(z_pt0.numpy() - z_np0))) < 1e-5

    # 2. Backward pass + real optimizer steps
    w_before = pt_model.head.weight.detach().clone()
    trainable = [p for p in pt_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-2)
    y_t = torch.arange(6, dtype=torch.long) % len(base_np.class_names)
    pt_model.train()
    for mod in pt_model.modules():
        if isinstance(mod, torch.nn.BatchNorm1d) and not mod.weight.requires_grad:
            mod.eval()
    for _ in range(3):
        opt.zero_grad()
        lg_tr, _ = pt_model(torch.from_numpy(xp_s), torch.from_numpy(xs_s), torch.from_numpy(xsp_s))
        loss = F.cross_entropy(lg_tr, y_t)
        loss.backward()
        assert pt_model.phys_l1.weight.grad is not None
        assert float(pt_model.phys_l1.weight.grad.abs().sum()) > 0.0
        opt.step()
    assert float((pt_model.head.weight.detach() - w_before).abs().max()) > 0.0

    # 3. Export & reload parity
    pt_model.eval()
    with torch.no_grad():
        lg_pt1, z_pt1 = pt_model(
            torch.from_numpy(xp_s), torch.from_numpy(xs_s), torch.from_numpy(xsp_s)
        )
    weights = export_torch_tacnet_v2_weights(
        pt_model,
        phys_mean=norm_stats.phys_mean,
        phys_std=norm_stats.phys_std,
        seq_mean=norm_stats.seq_mean,
        seq_std=norm_stats.seq_std,
        sp_mean=norm_stats.sp_mean,
        sp_std=norm_stats.sp_std,
        temperature=float(base_np.temperature[0]),
        class_centroids=base_np.class_centroids,
        ood_inv_cov=base_np.ood_inv_cov,
        ood_threshold=float(base_np.ood_threshold[0]),
    )
    exported = TacNetV2(weights=weights, meta=base_np.metadata_dict())
    out_npz = tmp_path / "exported_v2.npz"
    exported.save(out_npz)
    reloaded = load_tactile_model(out_npz)
    assert isinstance(reloaded, TacNetV2)

    lg_rel = np.stack([reloaded.forward_episode(e.episode)[0] for e in eps], axis=0)
    z_rel = np.stack([reloaded.forward_episode(e.episode)[2] for e in eps], axis=0)
    assert float(np.max(np.abs(lg_pt1.numpy() - lg_rel))) < 1e-5
    assert float(np.max(np.abs(z_pt1.numpy() - z_rel))) < 1e-5


