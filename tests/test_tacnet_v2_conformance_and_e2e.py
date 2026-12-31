"""Protocol conformance guard, TacNetV2 fingerprint tests, and end-to-end CES challenge regression suite.

Why the previous ~532 tests missed the startup-blocking ``TacNetV2.backbone_fingerprint`` crash:
  1. ``tests/test_tacnet_v2.py`` only called ``adapter.predict()``, ``adapter.update()``, and
     ``adapter.undo()`` — it never called ``adapter.telemetry()``, ``adapter.save_state()``,
     ``adapter.load_state()``, ``adapter.state_sha256()``, ``_format_telemetry_markdown()``,
     or ``run_paper_bag_challenge()``.
  2. No Protocol/ABC conformance test iterated across every tactile backbone class.
  3. No end-to-end test executed ``run_paper_bag_challenge()`` with the actual shipped
     ``models/bakery_tacnet_v2.npz`` checkpoint.

This module closes all three gaps permanently.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from paxini_grip import blind_classifier, challenge_runner, cli, tacnet_v2
from paxini_grip.blind_classifier import (
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    TactileBackbone,
    extract_episode_tensors,
)
from paxini_grip.tacnet_v2 import (
    ALL_TACTILE_BACKBONE_CLASSES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    REQUIRED_V2_WEIGHT_KEYS,
    SPATIAL_CHANNELS,
    V2_EMBED_DIM,
    V2_PHYS_DIM,
    TacNetV2,
    load_tactile_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_V2_PATH = REPO_ROOT / "models" / "bakery_tacnet_v2.npz"
SHIPPED_GEN3_PATH = REPO_ROOT / "models" / "paper_bag_tacnet.npz"


def _synthetic_pinch_arrays(
    n_fingers: int = 2,
    n_frames: int = 90,
    peak_fz: float = 2.6,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.0, n_frames / 91.0, n_frames, dtype=np.float64)
    profile = np.sin(np.linspace(0.0, np.pi, n_frames)) ** 1.4
    taxels = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.float32)
    for fi in range(n_fingers):
        active_ids = np.arange(8 + fi * 6, 36 + fi * 6) % 85
        for tid in active_ids:
            taxels[:, fi, tid, 2] = (profile * (28.0 + rng.uniform(0.0, 22.0))).astype(np.float32)
            taxels[:, fi, tid, 0] = (profile * rng.uniform(-6.0, 6.0)).astype(np.float32)
            taxels[:, fi, tid, 1] = (profile * rng.uniform(-6.0, 6.0)).astype(np.float32)
    wrench = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    wrench[:, :, 2] = (profile[:, None] * peak_fz).astype(np.float32)
    wrench[:, :, 0] = (profile[:, None] * 0.35).astype(np.float32)
    wrench[:, :, 1] = (profile[:, None] * -0.15).astype(np.float32)
    return ts, taxels, wrench


def _random_v2_weights(n_classes: int = 6, seed: int = 13) -> Dict[str, np.ndarray]:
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
    w: Dict[str, np.ndarray] = {}
    for k, sh in shapes.items():
        if k.endswith("_std") or k == "temperature":
            w[k] = np.ones(sh, dtype=np.float32)
        elif k == "ood_inv_cov":
            w[k] = np.eye(V2_EMBED_DIM, dtype=np.float32)
        elif k == "ood_threshold":
            w[k] = np.array([15.0], dtype=np.float32)
        elif k.endswith("_mean"):
            w[k] = np.zeros(sh, dtype=np.float32)
        else:
            w[k] = (rng.standard_normal(sh) * 0.05).astype(np.float32)
    return w


def _build_backbone_instance(cls: type) -> TactileBackbone:
    if cls is TacNet91Hz:
        return TacNet91Hz.create_bootstrap_model()
    if cls is TacNetV2:
        if SHIPPED_V2_PATH.exists():
            return TacNetV2.load(SHIPPED_V2_PATH)
        return TacNetV2(
            weights=_random_v2_weights(),
            meta={"class_names": list(DEFAULT_BAKERY_JOINT_CLASSES), "model_generation": 5},
        )
    raise AssertionError(f"Unhandled tactile backbone class in conformance suite: {cls!r}")


# ---------------------------------------------------------------------------
# 1. Deterministic TacNetV2.backbone_fingerprint() Guarantees
# ---------------------------------------------------------------------------


class TestTacNetV2BackboneFingerprint:
    def test_fingerprint_determinism_roundtrip_and_sensitivity(self, tmp_path: Path):
        w = _random_v2_weights(n_classes=6, seed=42)
        meta = {"class_names": list(DEFAULT_BAKERY_JOINT_CLASSES), "model_generation": 5}
        m1 = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta=dict(meta))
        m2 = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta=dict(meta))

        fp1 = m1.backbone_fingerprint()
        fp2 = m2.backbone_fingerprint()
        assert len(fp1) == 64 and all(c in "0123456789abcdef" for c in fp1)
        assert fp1 == fp2

        # Save / load round-trip preserves exact fingerprint
        saved_npz, _ = m1.save(tmp_path / "v2_roundtrip.npz")
        reloaded = load_tactile_model(saved_npz)
        assert isinstance(reloaded, TacNetV2)
        assert reloaded.backbone_fingerprint() == fp1

        # Distinct from TacNet91Hz even if class names overlap
        v1 = TacNet91Hz.create_bootstrap_model()
        assert v1.backbone_fingerprint() != fp1

        # Reordering class names changes fingerprint
        reordered_meta = dict(meta)
        reordered_meta["class_names"] = list(reversed(DEFAULT_BAKERY_JOINT_CLASSES))
        m_reordered = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta=reordered_meta)
        assert m_reordered.backbone_fingerprint() != fp1

        # Changing generation / schema / architecture changes fingerprint
        m_gen4 = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta={**meta, "model_generation": 4})
        assert m_gen4.backbone_fingerprint() != fp1
        m_arch = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta={**meta, "architecture": "tacnet_v2_alt"})
        assert m_arch.backbone_fingerprint() != fp1
        m_schema = TacNetV2(weights={k: v.copy() for k, v in w.items()}, meta={**meta, "schema": "paxini_tacnet_v2_alt"})
        assert m_schema.backbone_fingerprint() != fp1

        # Mutating EVERY single weight / bias / normalization / OOD key changes fingerprint
        for key in REQUIRED_V2_WEIGHT_KEYS:
            w_mut = {k: v.copy() for k, v in w.items()}
            w_mut[key] = w_mut[key].copy()
            w_mut[key].flat[0] = np.float32(float(w_mut[key].flat[0]) + 0.0125)
            m_mut = TacNetV2(weights=w_mut, meta=dict(meta))
            assert m_mut.backbone_fingerprint() != fp1, f"Mutating {key!r} did not change fingerprint"

    def test_gen3_and_gen4_online_state_rejected_safely_by_gen5(self, tmp_path: Path):
        assert SHIPPED_V2_PATH.exists(), f"Shipped model missing: {SHIPPED_V2_PATH}"
        assert SHIPPED_GEN3_PATH.exists(), f"Legacy Gen 3 model missing: {SHIPPED_GEN3_PATH}"

        gen5 = load_tactile_model(SHIPPED_V2_PATH)
        assert isinstance(gen5, TacNetV2)
        gen3 = load_tactile_model(SHIPPED_GEN3_PATH)
        assert isinstance(gen3, TacNet91Hz)

        ts, tax, wr = _synthetic_pinch_arrays(n_fingers=2, seed=5)
        ep = extract_episode_tensors(ts, tax, wr)

        # Save a Gen 3 online state
        gen3_adapter = OnlineRecursiveAdapter(gen3)
        assert gen3_adapter.update(ep, gen3.class_names[0], trust_tier="GOLD") is True
        gen3_state = tmp_path / "gen3_state.npz"
        gen3_adapter.save_state(gen3_state)

        # Save a Gen 4 TacNetV2 online state (different generation & weights)
        gen4 = TacNetV2(
            weights=_random_v2_weights(n_classes=6, seed=4),
            meta={"class_names": list(DEFAULT_BAKERY_JOINT_CLASSES), "model_generation": 4},
        )
        gen4_adapter = OnlineRecursiveAdapter(gen4)
        assert gen4_adapter.update(ep, gen4.class_names[0], trust_tier="GOLD") is True
        gen4_state = tmp_path / "gen4_state.npz"
        gen4_adapter.save_state(gen4_state)

        # Gen 5 adapter MUST reject both Gen 3 and Gen 4 online state without contamination
        gen5_adapter = OnlineRecursiveAdapter(gen5)
        clean_sha = gen5_adapter.state_sha256()
        pred_before = gen5_adapter.predict(ep)

        assert gen5_adapter.load_state(gen3_state) is False
        assert gen5_adapter.online_updates == 0
        assert gen5_adapter.state_sha256() == clean_sha

        assert gen5_adapter.load_state(gen4_state) is False
        assert gen5_adapter.online_updates == 0
        assert gen5_adapter.state_sha256() == clean_sha
        assert gen5_adapter.last_rejection_reason is not None

        pred_after = gen5_adapter.predict(ep)
        assert pred_after.predicted_class == pred_before.predicted_class
        assert pred_after.probabilities == pred_before.probabilities


# ---------------------------------------------------------------------------
# 2. Structural Protocol Conformance Guard (ALL Backbone Classes)
# ---------------------------------------------------------------------------


def _discover_all_backbone_classes() -> List[type]:
    discovered = set(ALL_TACTILE_BACKBONE_CLASSES)
    for mod in (blind_classifier, tacnet_v2):
        for name, obj in vars(mod).items():
            if isinstance(obj, type) and name.startswith("TacNet"):
                discovered.add(obj)
    return sorted(discovered, key=lambda c: c.__name__)


@pytest.mark.parametrize("backbone_cls", _discover_all_backbone_classes(), ids=lambda c: c.__name__)
def test_every_backbone_conforms_to_protocol_and_online_adapter_contract(backbone_cls: type, tmp_path: Path):
    """Structural guard: every TacNet backbone class MUST satisfy TactileBackbone & OnlineRecursiveAdapter end-to-end."""
    backbone = _build_backbone_instance(backbone_cls)
    assert isinstance(backbone, TactileBackbone), f"{backbone_cls.__name__} violates TactileBackbone protocol"

    fp = backbone.backbone_fingerprint()
    assert isinstance(fp, str) and len(fp) == 64

    # Verify both 2-finger and 4-finger inputs
    for nf in (2, 4):
        ts, tax, wr = _synthetic_pinch_arrays(n_fingers=nf, seed=100 + nf)
        ep = extract_episode_tensors(ts, tax, wr)

        xp_std = backbone.standardize_phys(ep.x_phys)
        assert xp_std.shape == (PHYS_FEATURE_DIM,) and xp_std.dtype == np.float32
        assert np.all(np.isfinite(xp_std))

        logits, probs, z, ood_dist, is_ood = backbone.forward_episode(ep)
        assert logits.shape == (len(backbone.class_names),)
        assert probs.shape == (len(backbone.class_names),)
        assert abs(float(np.sum(probs)) - 1.0) < 1e-4
        assert z.shape == (EMBED_DIM,) and np.all(np.isfinite(z))
        assert isinstance(ood_dist, float) and np.isfinite(ood_dist)
        assert isinstance(is_ood, bool)
        assert backbone.class_centroids.shape == (len(backbone.class_names), EMBED_DIM)
        assert backbone.ood_inv_cov.shape == (EMBED_DIM, EMBED_DIM)
        assert backbone.ood_threshold.shape == (1,)

    # Full OnlineRecursiveAdapter + challenge_runner telemetry lifecycle
    adapter = OnlineRecursiveAdapter(backbone)
    tel0 = adapter.telemetry()
    assert tel0["backbone_fingerprint"] == fp
    assert tel0["model_generation"] == backbone.model_generation
    assert tel0["online_updates"] == 0

    md = challenge_runner._format_telemetry_markdown(
        adapter,
        model_path=tmp_path / "model.npz",
        online_state_path=tmp_path / "state.npz",
        live_dataset_dir=tmp_path / "live",
        live_saved=0,
    )
    assert fp[:12] in md

    ts1, tax1, wr1 = _synthetic_pinch_arrays(n_fingers=2, seed=11)
    ep1 = extract_episode_tensors(ts1, tax1, wr1)
    ts2, tax2, wr2 = _synthetic_pinch_arrays(n_fingers=4, seed=22)
    ep2 = extract_episode_tensors(ts2, tax2, wr2)

    p_init = adapter.predict(ep1)
    assert p_init.predicted_class in backbone.class_names
    p_op, p_sh = adapter.predict_with_shadow(ep1, episode_id="shadow_1")
    assert p_op.predicted_class in backbone.class_names and p_sh.predicted_class in backbone.class_names

    # Online GOLD update & correction must actually record exact class labels (including pipe-delimited classes!)
    c0 = backbone.class_names[0]
    c1 = backbone.class_names[min(1, len(backbone.class_names) - 1)]
    assert adapter.update(ep1, c0, trust_tier="GOLD") is True
    assert c0 in adapter._prototypes_phi, f"Prototype missing for canonical class {c0!r}"
    assert adapter.update_exploration([ep1, ep2], c1, trust_tier="GOLD", was_correction=True) == 2
    assert adapter.online_updates == 3
    assert adapter.corrections == 2

    # Enrollment + post-update prediction
    enr = adapter.enroll_new_class("mystery_sourdough", [ep1, ep2])
    assert enr["label"] == "mystery_sourdough"
    p_post = adapter.predict(ep2)
    assert abs(sum(p_post.probabilities.values()) - 1.0) < 1e-4
    assert p_post.embedding.shape == (EMBED_DIM,)

    # Persistence round-trip + compatibility check + exact state_sha256 parity
    state_path = tmp_path / f"{backbone_cls.__name__}_state.npz"
    adapter.save_state(state_path)
    restored = OnlineRecursiveAdapter(backbone)
    compat = restored.check_state_compatibility(state_path)
    assert compat["compatible"] is True, f"State compatibility failed: {compat}"
    assert restored.load_state(state_path) is True
    assert restored.state_sha256() == adapter.state_sha256()
    assert restored.online_updates == adapter.online_updates
    assert restored.enrolled_classes == adapter.enrolled_classes

    # Undo & reset
    assert adapter.undo() is True
    adapter.reset_online()
    assert adapter.online_updates == 0


# ---------------------------------------------------------------------------
# 3. CES Launch Defaults, Fail-Closed Loading, and Isolated Frozen Eval Mode
# ---------------------------------------------------------------------------


def test_challenge_cli_defaults_and_missing_invalid_model_fail_closed(tmp_path: Path):
    parser = cli.build_parser()
    args = parser.parse_args(["challenge"])
    assert args.model == Path("models/bakery_tacnet_v2.npz")
    assert args.online_state == Path("models/bakery_tacnet_v2_online_state.npz")
    assert args.frozen_eval is False

    args_fe = parser.parse_args(["challenge", "--frozen-eval"])
    assert args_fe.frozen_eval is True

    # Missing model must fail with clear FileNotFoundError (never silent bootstrap Gen 0!)
    missing = tmp_path / "does_not_exist.npz"
    with pytest.raises(FileNotFoundError, match="not found"):
        challenge_runner.run_paper_bag_challenge(model_path=missing, no_viewer=True)

    # CLI returns non-zero SystemExit with clear error message
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["challenge", "--model", str(missing), "--no-viewer"])
    assert "ERROR:" in str(exc_info.value) and "not found" in str(exc_info.value)

    # Corrupt model file fails clearly with ValueError
    bad_npz = tmp_path / "corrupt.npz"
    bad_npz.write_bytes(b"not a valid npz archive")
    with pytest.raises(ValueError, match="Invalid"):
        challenge_runner.run_paper_bag_challenge(model_path=bad_npz, no_viewer=True)

    # Frozen eval mode rejects --reset-online
    with pytest.raises(ValueError, match="Frozen evaluation mode"):
        challenge_runner.run_paper_bag_challenge(
            model_path=SHIPPED_V2_PATH,
            frozen_eval=True,
            reset_online=True,
            no_viewer=True,
        )


# ---------------------------------------------------------------------------
# 4. End-to-End Recorded-Replay Regression on Shipped models/bakery_tacnet_v2.npz
# ---------------------------------------------------------------------------


class _RecordedReplayBoardWorker:
    """Deterministic recorded-frame feeder implementing the exact `_BoardWorker` contract for tests."""

    def __init__(
        self,
        *,
        board_idx: int,
        finger_names: Sequence[str],
        frames: Sequence[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]],
    ):
        self.port = f"recorded://board_{board_idx}"
        self.board_idx = board_idx
        self.finger_names = list(finger_names)
        self.error: Optional[str] = None
        self._frames = list(frames)
        self._idx = 0
        self.closed = False

    @property
    def done(self) -> bool:
        return self._idx >= len(self._frames)

    def snapshot(self) -> Tuple[int, Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]:
        if self._idx < len(self._frames):
            forces, dist = self._frames[self._idx]
            seq = self._idx + 1
            self._idx += 1
            return seq, forces, dist
        # Hold last idle frame after sequence finishes
        forces, dist = self._frames[-1]
        return len(self._frames), forces, dist

    def snapshot_faults(self) -> Tuple[str, ...]:
        return ()

    def close(self) -> None:
        self.closed = True


def _build_recorded_replay_frames(
    finger_names: Sequence[str],
    n_pinches: int = 2,
    seed: int = 77,
) -> List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]]:
    """Generate realistic 91 Hz multi-pinch + release frame streams (2F or 4F)."""
    zero_pts = [(0, 0, 0)] * 85
    idle_forces = {n: (0.0, 0.0, 0.0) for n in finger_names}
    idle_dist = {n: zero_pts for n in finger_names}
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []

    # Short idle lead-in
    for _ in range(3):
        frames.append((idle_forces, idle_dist))

    for p_idx in range(n_pinches):
        _, taxels, wrench = _synthetic_pinch_arrays(
            n_fingers=len(finger_names),
            n_frames=36,
            peak_fz=2.4 + 0.3 * p_idx,
            seed=seed + p_idx,
        )
        for t in range(taxels.shape[0]):
            f_map: Dict[str, Tuple[float, float, float]] = {}
            d_map: Dict[str, List[Tuple[int, int, int]]] = {}
            for fi, name in enumerate(finger_names):
                f_map[name] = (
                    float(wrench[t, fi, 0]),
                    float(wrench[t, fi, 1]),
                    float(wrench[t, fi, 2]),
                )
                d_map[name] = [
                    (int(round(taxels[t, fi, tid, 0])), int(round(taxels[t, fi, tid, 1])), int(round(taxels[t, fi, tid, 2])))
                    for tid in range(85)
                ]
            frames.append((f_map, d_map))
        # Idle release frames between pinches (> 0.12s release debounce)
        for _ in range(25):
            frames.append((idle_forces, idle_dist))
    return frames


class _ScriptedKeyReader:
    """Feeds scripted keypresses (`y`, `1`, `q`) once target telemetry events occur."""

    def __init__(self, key_schedule: Dict[int, str], worker: _RecordedReplayBoardWorker):
        self._schedule = dict(key_schedule)
        self._worker = worker
        self._fired: set[int] = set()

    def __enter__(self) -> "_ScriptedKeyReader":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def poll_key(self) -> Optional[str]:
        idx = self._worker._idx
        for trigger_idx in sorted(self._schedule.keys()):
            if idx >= trigger_idx and trigger_idx not in self._fired:
                self._fired.add(trigger_idx)
                return self._schedule[trigger_idx]
        if self._worker.done:
            return "q"
        return None


class _FakeClock:
    """Deterministic monotonic clock advancing by 1/91 s per tick so 91 Hz replay runs in milliseconds."""

    def __init__(self) -> None:
        self.t = 100.0

    def monotonic(self) -> float:
        self.t += 1.0 / 91.0
        return self.t


@pytest.mark.parametrize(
    "finger_names",
    [
        ["Index-Tip", "Middle-Tip"],
        ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
    ],
    ids=["2F_glove", "4F_glove"],
)
def test_e2e_shipped_bakery_tacnet_v2_replay_rerun_telemetry_save_reload_and_relaunch(
    monkeypatch,
    tmp_path: Path,
    capsys,
    finger_names: List[str],
):
    """End-to-end CES challenge test on actual shipped models/bakery_tacnet_v2.npz:
    load -> startup banner -> Rerun telemetry -> first & subsequent predictions -> multi-touch votes ->
    GOLD confirm -> state save -> clean exit -> relaunch restoring online state -> isolated frozen eval.
    """
    assert SHIPPED_V2_PATH.exists(), f"Shipped model not found: {SHIPPED_V2_PATH}"
    import rerun as rr

    state_path = tmp_path / "online_state.npz"
    live_dir = tmp_path / "live_dataset"
    telem_1 = tmp_path / "telemetry_run1.jsonl"
    telem_2 = tmp_path / "telemetry_run2.jsonl"
    telem_eval = tmp_path / "telemetry_eval.jsonl"

    # Keep Rerun real (recording stream initialized in-process without opening GUI windows)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )

    def _run_session(
        *,
        n_pinches: int,
        votes: int,
        key_schedule: Dict[int, str],
        telem_path: Path,
        mode: str = "learn",
        frozen_eval: bool = False,
        seed: int = 77,
    ) -> str:
        clock = _FakeClock()
        monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
        monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)

        frames = _build_recorded_replay_frames(finger_names, n_pinches=n_pinches, seed=seed)
        worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=frames)
        specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
        binding = {n: (worker, n) for n in finger_names}
        n_pts = {n: 85 for n in finger_names}

        monkeypatch.setattr(challenge_runner, "_open_boards", lambda ports, baud, cal: ([worker], specs, binding, n_pts))
        monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader(key_schedule, worker))

        rc = challenge_runner.run_paper_bag_challenge(
            model_path=SHIPPED_V2_PATH,
            online_state_path=state_path,
            live_dataset_dir=live_dir,
            blind=True,
            audio=False,
            spawn=False,
            no_viewer=False,
            votes=votes,
            telemetry_log_path=telem_path,
            mode=mode,
            frozen_eval=frozen_eval,
        )
        assert rc == 0
        assert worker.closed is True
        return capsys.readouterr().out

    # Run 1: Live learn mode, 2 pinches (first prediction + confirm GOLD -> second prediction), save & exit
    out1 = _run_session(
        n_pinches=2,
        votes=1,
        key_schedule={60: "y", 120: "1"},
        telem_path=telem_1,
        mode="learn",
    )
    assert "TacNetV2 (tacnet_v2_spatial)" in out1
    assert "Gen 5" in out1
    assert f"{len(finger_names)}F [" in out1
    assert "Checksum" in out1
    assert "[REVEAL" in out1
    assert "[GOLD CONFIRM" in out1
    assert state_path.exists()

    rows1 = [json.loads(line) for line in telem_1.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows1) == 2
    for row in rows1:
        assert row["top_candidate"] in DEFAULT_BAKERY_JOINT_CLASSES
        assert 0.0 < float(row["confidence_pct"]) <= 100.0

    # Run 2: Relaunch with multi-touch voting (votes=2) — MUST restore persisted online state cleanly
    out2 = _run_session(
        n_pinches=2,
        votes=2,
        key_schedule={},
        telem_path=telem_2,
        mode="learn",
        seed=88,
    )
    assert "Restored Tier-1 online state" in out2
    assert "[VOTE 1/2]" in out2
    assert "[REVEAL" in out2
    rows2 = [json.loads(line) for line in telem_2.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows2) == 1
    assert rows2[0]["votes"] == 2
    assert rows2[0]["top_candidate"] in DEFAULT_BAKERY_JOINT_CLASSES

    # Run 3: Isolated frozen evaluation mode — MUST NOT load or modify state_path, zero adaptation updates
    state_bytes_before = state_path.read_bytes()
    out3 = _run_session(
        n_pinches=1,
        votes=1,
        key_schedule={60: "1"},
        telem_path=telem_eval,
        frozen_eval=True,
        seed=99,
    )
    assert "FROZEN EVAL (isolated)" in out3
    assert "DISABLED (isolated frozen eval" in out3
    assert "Restored Tier-1 online state" not in out3
    assert "[GOLD CORRECTION" not in out3
    assert state_path.read_bytes() == state_bytes_before
    rows3 = [json.loads(line) for line in telem_eval.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows3) == 1
    assert rows3[0]["source"] == "tacnet_v2_spatial"


def test_e2e_explore_multitouch_fusion_and_incompatible_gen3_state_ignored(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Verify Active Exploration multi-touch fusion and fail-closed rejection of legacy Gen 3 state on startup."""
    assert SHIPPED_V2_PATH.exists() and SHIPPED_GEN3_PATH.exists()

    # Pre-seed a real Gen 3 online state at state_path
    gen3 = load_tactile_model(SHIPPED_GEN3_PATH)
    gen3_adapter = OnlineRecursiveAdapter(gen3)
    ts, tax, wr = _synthetic_pinch_arrays(n_fingers=2, seed=31)
    assert gen3_adapter.update(extract_episode_tensors(ts, tax, wr), gen3.class_names[0], trust_tier="GOLD") is True
    state_path = tmp_path / "legacy_gen3_state.npz"
    gen3_adapter.save_state(state_path)

    telem_path = tmp_path / "explore_telem.jsonl"
    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )

    finger_names = ["Index-Tip", "Middle-Tip"]
    frames = _build_recorded_replay_frames(finger_names, n_pinches=3, seed=123)
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    binding = {n: (worker, n) for n in finger_names}
    n_pts = {n: 85 for n in finger_names}

    monkeypatch.setattr(challenge_runner, "_open_boards", lambda ports, baud, cal: ([worker], specs, binding, n_pts))
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=state_path,
        live_dataset_dir=tmp_path / "live_explore",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        explore=True,
        min_touches=2,
        max_touches=3,
        telemetry_log_path=telem_path,
        mode="learn",
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Ignored incompatible online state" in out
    assert "Active Exploration (2-3 touches)" in out
    assert "[EXPLORE" in out
    assert "[REVEAL" in out
    rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 1
    assert rows[0]["votes"] >= 2
    assert rows[0]["top_candidate"] in DEFAULT_BAKERY_JOINT_CLASSES
