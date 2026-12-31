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

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from paxini_grip import blind_classifier, challenge_runner, cli, tacnet_v2
from paxini_grip.blind_classifier import (
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    AsyncOnlineLearningWorker,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    TactileBackbone,
    extract_episode_tensors,
)
from paxini_grip.voxel_map import AutoTareTracker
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
RECORDED_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "recorded_tactile"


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
    """Build deterministic 91 Hz multi-pinch + release streams from real recorded GEN4 bread fixtures (2F or 4F)."""
    _ = seed
    manifest = json.loads((RECORDED_FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    croissant_entries = [e for e in manifest["fixtures"] if e["file"].startswith("croissant_")]
    zero_pts = [(0, 0, 0)] * 85
    idle_forces = {n: (0.0, 0.0, 0.0) for n in finger_names}
    idle_dist = {n: zero_pts for n in finger_names}
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = [
        (idle_forces, idle_dist)
        for _ in range(3)
    ]

    for p_idx in range(n_pinches):
        entry = croissant_entries[p_idx % len(croissant_entries)]
        with np.load(RECORDED_FIXTURE_DIR / entry["file"], allow_pickle=False) as d:
            taxels = np.asarray(d["tactile_taxels"])
            wrench = np.asarray(d["resultant_wrench"], dtype=np.float32)
        if len(finger_names) == 2:
            idx = list(entry["top2_indices"])
            taxels = taxels[:, idx, :, :]
            wrench = wrench[:, idx, :]
        else:
            taxels = taxels[:, : len(finger_names), :, :]
            wrench = wrench[:, : len(finger_names), :]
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
                    (int(taxels[t, fi, tid, 0]), int(taxels[t, fi, tid, 1]), int(taxels[t, fi, tid, 2]))
                    for tid in range(85)
                ]
            frames.append((f_map, d_map))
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

    # Run 1: Live learn mode, 2 real recorded bread pinches (first prediction + confirm GOLD -> second prediction + correct), save & exit
    out1 = _run_session(
        n_pinches=2,
        votes=1,
        key_schedule={248: "y", 470: "1"},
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
        key_schedule={248: "1"},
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


# ---------------------------------------------------------------------------
# 5. Real Recorded GEN4 Tactile Replay Fixtures (First Prediction, Repeated Inference & All 3 Save/Load Paths)
# ---------------------------------------------------------------------------


def _load_recorded_fixture_manifest() -> Dict[str, Any]:
    manifest_path = RECORDED_FIXTURE_DIR / "manifest.json"
    assert manifest_path.exists(), f"Recorded tactile fixture manifest missing: {manifest_path}"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _recorded_npz_to_replay_frames(
    npz_path: Path,
    finger_names: Sequence[str],
    *,
    finger_indices: Optional[Sequence[int]] = None,
    lead_idle: int = 12,
    tail_idle: int = 28,
) -> Tuple[List[str], List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]]]:
    """Convert a real recorded GEN4 `.npz` episode into `_RecordedReplayBoardWorker` frames."""
    with np.load(npz_path, allow_pickle=False) as d:
        taxels = np.asarray(d["tactile_taxels"])
        wrench = np.asarray(d["resultant_wrench"], dtype=np.float32)

    if finger_indices is not None:
        idx = list(finger_indices)
        taxels = taxels[:, idx, :, :]
        wrench = wrench[:, idx, :]
        selected_names = [finger_names[i] for i in idx]
    else:
        selected_names = list(finger_names)

    zero_pts = [(0, 0, 0)] * 85
    idle_forces = {n: (0.0, 0.0, 0.0) for n in selected_names}
    idle_dist = {n: zero_pts for n in selected_names}
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    for _ in range(lead_idle):
        frames.append((idle_forces, idle_dist))
    for t in range(taxels.shape[0]):
        f_map: Dict[str, Tuple[float, float, float]] = {}
        d_map: Dict[str, List[Tuple[int, int, int]]] = {}
        for fi, name in enumerate(selected_names):
            f_map[name] = (
                float(wrench[t, fi, 0]),
                float(wrench[t, fi, 1]),
                float(wrench[t, fi, 2]),
            )
            d_map[name] = [
                (int(taxels[t, fi, tid, 0]), int(taxels[t, fi, tid, 1]), int(taxels[t, fi, tid, 2]))
                for tid in range(85)
            ]
        frames.append((f_map, d_map))
    for _ in range(tail_idle):
        frames.append((idle_forces, idle_dist))
    return selected_names, frames


def test_recorded_tactile_fixtures_first_prediction_repeated_inference_and_all_3_save_load_paths(tmp_path: Path):
    """Verify shipped models/bakery_tacnet_v2.npz on real recorded GEN4 fixtures (4F & 2F):
    first prediction, repeated-inference determinism, adapter.telemetry(), and all 3 save/load paths.
    """
    assert SHIPPED_V2_PATH.exists(), f"Shipped model missing: {SHIPPED_V2_PATH}"
    manifest = _load_recorded_fixture_manifest()
    fixtures = manifest["fixtures"]
    assert len(fixtures) >= 4

    backbone = load_tactile_model(SHIPPED_V2_PATH)
    assert isinstance(backbone, TacNetV2)
    fp = backbone.backbone_fingerprint()
    assert len(fp) == 64

    adapter = OnlineRecursiveAdapter(backbone)
    tel = adapter.telemetry()
    assert tel["backbone_fingerprint"] == fp
    assert tel["backbone_class"] == "TacNetV2"
    assert tel["model_generation"] == 5

    recorded_episodes = []
    for entry in fixtures:
        npz_path = RECORDED_FIXTURE_DIR / entry["file"]
        assert npz_path.exists(), f"Missing recorded fixture: {npz_path}"
        with np.load(npz_path, allow_pickle=False) as d:
            ts = d["timestamps_s"]
            tax = d["tactile_taxels"]
            wr = d["resultant_wrench"]
            met = d["contact_metrics"]

        fnames_4f = list(entry["finger_names"])
        ep_4f = extract_episode_tensors(ts, tax, wr, met, finger_names=fnames_4f)
        p4_first = adapter.predict(ep_4f)
        p4_repeat = adapter.predict(ep_4f)
        p4_frozen = adapter.predict_frozen(ep_4f)
        assert p4_first.predicted_class == entry["ground_truth_class"]
        assert not p4_first.is_ood
        assert p4_repeat.predicted_class == p4_first.predicted_class
        assert p4_repeat.probabilities == p4_first.probabilities
        assert np.array_equal(p4_repeat.embedding, p4_first.embedding)
        assert p4_frozen.predicted_class == p4_first.predicted_class

        top2 = list(entry["top2_indices"])
        fnames_2f = [fnames_4f[i] for i in top2]
        ep_2f = extract_episode_tensors(ts, tax[:, top2], wr[:, top2], met[:, top2], finger_names=fnames_2f)
        p2_first = adapter.predict(ep_2f)
        p2_repeat = adapter.predict(ep_2f)
        assert p2_first.predicted_class == entry["ground_truth_class"]
        assert not p2_first.is_ood
        assert p2_repeat.probabilities == p2_first.probabilities
        recorded_episodes.append((entry["ground_truth_class"], ep_4f, ep_2f))

    # Path 1: TacNetV2.save() -> load_tactile_model()
    saved_model, _ = backbone.save(tmp_path / "v2_copy.npz")
    reloaded_model = load_tactile_model(saved_model)
    assert isinstance(reloaded_model, TacNetV2)
    assert reloaded_model.backbone_fingerprint() == fp
    assert reloaded_model.predict(recorded_episodes[0][1]).probabilities == backbone.predict(recorded_episodes[0][1]).probabilities

    # Path 2: OnlineRecursiveAdapter.save_state() -> check_state_compatibility() -> load_state()
    gt0, ep0_4f, ep0_2f = recorded_episodes[0]
    assert adapter.update(ep0_4f, gt0, trust_tier="GOLD") is True
    sync_state = adapter.save_state(tmp_path / "sync_online_state.npz")
    restored_sync = OnlineRecursiveAdapter(reloaded_model)
    assert restored_sync.check_state_compatibility(sync_state)["compatible"] is True
    assert restored_sync.load_state(sync_state) is True
    assert restored_sync.state_sha256() == adapter.state_sha256()
    assert restored_sync.telemetry()["backbone_fingerprint"] == fp
    assert restored_sync.predict(ep0_2f).probabilities == adapter.predict(ep0_2f).probabilities

    # Path 3: AsyncOnlineLearningWorker background update + atomic save_state() -> load_state()
    async_state = tmp_path / "async_online_state.npz"
    worker = AsyncOnlineLearningWorker(restored_sync, state_path=async_state)
    try:
        gt1, ep1_4f, _ = recorded_episodes[1]
        worker.submit_update(ep1_4f, gt1, trust_tier="GOLD", episode_id="recorded_async_1")
        assert worker.flush(timeout=5.0) is True
        assert worker.errors == []
    finally:
        worker.close()
    assert async_state.exists()
    restored_async = OnlineRecursiveAdapter(reloaded_model)
    assert restored_async.load_state(async_state) is True
    assert restored_async.online_updates == 2
    assert restored_async.state_sha256() == restored_sync.state_sha256()


@pytest.mark.parametrize("use_2f_subset", [False, True], ids=["recorded_4F", "recorded_2F"])
def test_e2e_recorded_tactile_fixtures_challenge_runner_first_and_repeated_predictions(
    monkeypatch,
    tmp_path: Path,
    capsys,
    use_2f_subset: bool,
):
    """End-to-end replay of real recorded GEN4 bread episodes through run_paper_bag_challenge()."""
    assert SHIPPED_V2_PATH.exists()
    manifest = _load_recorded_fixture_manifest()
    # Select two real recorded fixtures sharing the same 4-finger layout
    croissant_entries = [e for e in manifest["fixtures"] if e["file"].startswith("croissant_")]
    assert len(croissant_entries) == 2

    all_frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    finger_names: List[str] = []
    for entry in croissant_entries:
        idx = entry["top2_indices"] if use_2f_subset else None
        fnames, ep_frames = _recorded_npz_to_replay_frames(
            RECORDED_FIXTURE_DIR / entry["file"],
            entry["finger_names"],
            finger_indices=idx,
            lead_idle=15,
            tail_idle=28,
        )
        finger_names = fnames
        all_frames.extend(ep_frames)

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )

    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=all_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    binding = {n: (worker, n) for n in finger_names}
    n_pts = {n: 85 for n in finger_names}

    monkeypatch.setattr(challenge_runner, "_open_boards", lambda ports, baud, cal: ([worker], specs, binding, n_pts))
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    telem_path = tmp_path / "recorded_replay_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "recorded_state.npz",
        live_dataset_dir=tmp_path / "recorded_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=telem_path,
        frozen_eval=True,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[REVEAL" in out
    rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["top_candidate"] == croissant_entries[0]["ground_truth_class"]
    assert rows[1]["top_candidate"] == croissant_entries[1]["ground_truth_class"]
    assert all(float(r["confidence_pct"]) >= 70.0 for r in rows)


# ---------------------------------------------------------------------------
# 6. P0 Regression: Steady <= 2.0 N Hold (>= 3.0 s and >= 5.5 s) Must NOT Zero-Tare or Latch Offset
# ---------------------------------------------------------------------------


def _make_steady_pinch_frames(
    finger_names: Sequence[str],
    *,
    fz_n: float,
    n_hold_frames: int,
    n_release_frames: int = 30,
) -> List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]]:
    """Build a flat steady low-force hold (<= 2.0 N) followed by complete open-hand release."""
    zero_pts = [(0, 0, 0)] * 85
    active_pts = [(0, 0, 18) if (10 <= i < 24) else (0, 0, 0) for i in range(85)]
    hold_forces = {n: (0.12, -0.05, float(fz_n)) for n in finger_names}
    hold_dist = {n: active_pts for n in finger_names}
    idle_forces = {n: (0.0, 0.0, 0.0) for n in finger_names}
    idle_dist = {n: zero_pts for n in finger_names}
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    for _ in range(n_hold_frames):
        frames.append((hold_forces, hold_dist))
    for _ in range(n_release_frames):
        frames.append((idle_forces, idle_dist))
    return frames


def test_steady_low_force_hold_3s_and_5p5s_does_not_zero_tare_or_latch_offset(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """P0 regression test (WS-C handoff):
    1. A steady <= 2.0 N pinch held >= 3.0 s (past the old 2.8 s AutoTareTracker contact-tare window)
       MUST NOT zero-tare mid-hold and MUST classify at full force upon release.
    2. A steady <= 2.0 N hold >= 5.5 s MUST NOT call force_tare() or latch loaded force as zero;
       it MUST abort the touch with a clear open-hand prompt, emit zero truncated prediction,
       and allow the very next <= 2.0 N pinch to read full true force cleanly.
    """
    assert SHIPPED_V2_PATH.exists()
    finger_names = ["Index-Tip", "Middle-Tip"]

    created_trackers: List[Any] = []
    force_tare_calls: List[Tuple[str, float, float, float]] = []
    max_observed_offset_n = 0.0

    class _SpyAutoTareTracker(AutoTareTracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_trackers.append(self)

        def force_tare(self, finger_name: str, fx: float, fy: float, fz: float) -> None:
            force_tare_calls.append((finger_name, fx, fy, fz))
            super().force_tare(finger_name, fx, fy, fz)

        def apply(self, finger_name: str, fx: float, fy: float, fz: float, t_s: float, *, in_contact: bool = False):
            nonlocal max_observed_offset_n
            res = super().apply(finger_name, fx, fy, fz, t_s, in_contact=in_contact)
            ox, oy, oz = self.offsets.get(finger_name, (0.0, 0.0, 0.0))
            max_observed_offset_n = max(max_observed_offset_n, abs(ox), abs(oy), abs(oz))
            return res

    monkeypatch.setattr(challenge_runner, "AutoTareTracker", _SpyAutoTareTracker)

    zero_pts = [(0, 0, 0)] * 85
    idle_frame = ({n: (0.0, 0.0, 0.0) for n in finger_names}, {n: zero_pts for n in finger_names})

    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    # Initial idle lead-in
    frames.extend([idle_frame] * 10)
    # Hold 1: steady 1.45 N (<= 2.0 N) for 3.30 s (300 frames @ 91 Hz) -> release
    frames.extend(_make_steady_pinch_frames(finger_names, fz_n=1.45, n_hold_frames=300, n_release_frames=30))
    # Hold 2: steady 1.50 N (<= 2.0 N) for 6.26 s (570 frames @ 91 Hz, >= 5.5 s) -> open-hand release
    frames.extend(_make_steady_pinch_frames(finger_names, fz_n=1.50, n_hold_frames=570, n_release_frames=30))
    # Hold 3: immediate follow-up steady 1.45 N pinch (0.77 s = 70 frames) -> release
    frames.extend(_make_steady_pinch_frames(finger_names, fz_n=1.45, n_hold_frames=70, n_release_frames=30))

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )

    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    binding = {n: (worker, n) for n in finger_names}
    n_pts = {n: 85 for n in finger_names}

    monkeypatch.setattr(challenge_runner, "_open_boards", lambda ports, baud, cal: ([worker], specs, binding, n_pts))
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    telem_path = tmp_path / "steady_hold_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "steady_state.npz",
        live_dataset_dir=tmp_path / "steady_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        auto_tare=True,
        votes=1,
        telemetry_log_path=telem_path,
        frozen_eval=True,
    )
    assert rc == 0
    out = capsys.readouterr().out

    # AutoTareTracker MUST have tare_during_contact=False, NEVER call force_tare, NEVER latch any offset
    assert len(created_trackers) == 1
    assert created_trackers[0].tare_during_contact is False
    assert force_tare_calls == [], f"force_tare() must never be called on >= 5.5 s timeout, got {force_tare_calls}"
    assert max_observed_offset_n == pytest.approx(0.0, abs=1e-6)
    for name in finger_names:
        assert created_trackers[0].offsets[name] == (0.0, 0.0, 0.0)

    # Clear open-hand abort prompt fired ONCE for the >= 5.5 s hold, then rearmed on release
    assert out.count("[ABORT]") == 1
    assert "Open hand" in out
    assert "[READY]" in out

    # Exactly 2 predictions: Hold 1 (3.30 s valid pinch) and Hold 3 (follow-up 1.45 N pinch).
    # Hold 2 (>= 5.5 s) was cleanly aborted with zero truncated prediction and zero latched offset.
    rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2, f"Expected 2 predictions (Hold 1 + Hold 3, aborting Hold 2), got {len(rows)}: {rows}"
    # Hold 1 (>= 3.0 s) must NOT have been tared mid-hold at 2.8 s: full duration & full force preserved
    assert float(rows[0]["physics_summary"]["duration_s"]) >= 3.0
    assert float(rows[0]["physics_summary"]["peak_fz_n"]) == pytest.approx(1.45, abs=0.05)
    for name in finger_names:
        assert float(rows[0]["per_finger_peak_fz_n"][name]) == pytest.approx(1.45, abs=0.05)
    # Hold 3 (immediately after aborted >= 5.5 s hold) must read full 1.45 N on every finger (zero latched offset)
    assert float(rows[1]["physics_summary"]["peak_fz_n"]) == pytest.approx(1.45, abs=0.05)
    for name in finger_names:
        assert float(rows[1]["per_finger_peak_fz_n"][name]) == pytest.approx(1.45, abs=0.05)


def test_challenge_runner_never_uses_contact_tare_or_force_tare_ast_guard():
    """Structural AST guard: every AutoTareTracker in challenge_runner.py passes tare_during_contact=False
    and challenge_runner.py never calls force_tare().
    """
    src_path = REPO_ROOT / "paxini_grip" / "challenge_runner.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    auto_tare_calls = []
    force_tare_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "AutoTareTracker":
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                auto_tare_calls.append((node.lineno, kw_map))
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "force_tare":
                force_tare_calls.append(node.lineno)

    assert len(auto_tare_calls) >= 5
    for lineno, kw_map in auto_tare_calls:
        assert "tare_during_contact" in kw_map, f"challenge_runner.py:{lineno} missing tare_during_contact=False"
        val = kw_map["tare_during_contact"]
        assert isinstance(val, ast.Constant) and val.value is False, (
            f"challenge_runner.py:{lineno} must pass tare_during_contact=False"
        )
    assert force_tare_calls == [], f"challenge_runner.py must never call force_tare() (found at lines {force_tare_calls})"


def test_idle_sensor_drift_correction_and_glove_resting_without_contact(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Verify scenarios (d) legitimate idle-only sensor drift correction, (e) glove resting without
    contact, and (c) normal release — while proving no baseline is established during genuine contact.
    """
    assert SHIPPED_V2_PATH.exists()
    finger_names = ["Index-Tip", "Middle-Tip"]

    created_trackers: List[Any] = []
    max_oz_seen = 0.0

    class _SpyAutoTareTracker(AutoTareTracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_trackers.append(self)

        def apply(self, finger_name: str, fx: float, fy: float, fz: float, t_s: float, *, in_contact: bool = False):
            nonlocal max_oz_seen
            res = super().apply(finger_name, fx, fy, fz, t_s, in_contact=in_contact)
            _, _, oz = self.offsets.get(finger_name, (0.0, 0.0, 0.0))
            max_oz_seen = max(max_oz_seen, oz)
            return res

    monkeypatch.setattr(challenge_runner, "AutoTareTracker", _SpyAutoTareTracker)

    zero_pts = [(0, 0, 0)] * 85
    noisy_idle_pts = [(0, 0, 1) if i < 2 else (0, 0, 0) for i in range(85)]
    active_pts = [(0, 0, 18) if (10 <= i < 24) else (0, 0, 0) for i in range(85)]

    # Scenario (e): Glove resting open-hand with sub-threshold noise (0.00-0.03 N) for 4.0 s (364 frames)
    resting_frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    for k in range(364):
        fz_noise = 0.01 + 0.02 * (k % 2)
        resting_frames.append(
            ({n: (0.0, 0.0, fz_noise) for n in finger_names}, {n: noisy_idle_pts for n in finger_names})
        )

    # First run: pure resting glove without contact -> ZERO false activations / ZERO predictions
    clock_rest = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_rest.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    w_rest = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=resting_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([w_rest], specs, {n: (w_rest, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, w_rest))

    telem_rest = tmp_path / "resting_telem.jsonl"
    rc_rest = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "rest_state.npz",
        live_dataset_dir=tmp_path / "rest_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        auto_tare=True,
        votes=1,
        telemetry_log_path=telem_rest,
        frozen_eval=True,
    )
    assert rc_rest == 0
    out_rest = capsys.readouterr().out
    assert "[ABORT]" not in out_rest
    assert "[REVEAL" not in out_rest
    assert not telem_rest.exists() or telem_rest.read_text(encoding="utf-8").strip() == ""
    assert max_oz_seen <= 0.05

    # Scenario (d) + (c): Open-hand idle drift (+0.22 N for 4.0 s) is legitimately tracked and zeroed;
    # then a genuine steady pinch (+1.45 N net -> 1.67 N raw) held 3.1 s does NOT climb the baseline,
    # followed by normal open-hand release back to the drifted idle level (+0.22 N).
    created_trackers.clear()
    max_oz_seen = 0.0
    drift_fz = 0.22
    net_pinch_fz = 1.45
    drift_frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    # 4.0 s open-hand thermal/strap idle drift (<= idle_band_n=0.35 N, zero taxel contact)
    for _ in range(364):
        drift_frames.append(({n: (0.04, -0.02, drift_fz) for n in finger_names}, {n: zero_pts for n in finger_names}))
    # 3.13 s genuine contact (285 frames @ 91 Hz) on top of drifted baseline
    for _ in range(285):
        drift_frames.append(
            ({n: (0.14, -0.06, drift_fz + net_pinch_fz) for n in finger_names}, {n: active_pts for n in finger_names})
        )
    # Normal open-hand release back to drifted idle baseline (30 frames = 0.33 s > 0.12 s debounce)
    for _ in range(30):
        drift_frames.append(({n: (0.04, -0.02, drift_fz) for n in finger_names}, {n: zero_pts for n in finger_names}))

    clock_drift = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_drift.monotonic)
    w_drift = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=drift_frames)
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([w_drift], specs, {n: (w_drift, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, w_drift))

    telem_drift = tmp_path / "drift_telem.jsonl"
    rc_drift = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "drift_state.npz",
        live_dataset_dir=tmp_path / "drift_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        auto_tare=True,
        votes=1,
        telemetry_log_path=telem_drift,
        frozen_eval=True,
    )
    assert rc_drift == 0
    out_drift = capsys.readouterr().out
    assert "[ABORT]" not in out_drift
    assert len(created_trackers) == 1
    assert created_trackers[0].tare_during_contact is False

    # Idle-only drift (+0.22 N) MUST have been tracked & neutralized, and NEVER climbed during the 1.67 N pinch
    for name in finger_names:
        ox, oy, oz = created_trackers[0].offsets[name]
        assert oz == pytest.approx(drift_fz, abs=0.02)
        assert ox == pytest.approx(0.04, abs=0.02)
        assert oy == pytest.approx(-0.02, abs=0.02)
    assert max_oz_seen == pytest.approx(drift_fz, abs=0.02)

    # Exactly 1 prediction upon normal release, with drift accurately subtracted (net ~1.45 N, NOT raw 1.67 N)
    rows = [json.loads(line) for line in telem_drift.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert float(rows[0]["physics_summary"]["duration_s"]) >= 3.0
    assert float(rows[0]["physics_summary"]["peak_fz_n"]) == pytest.approx(net_pinch_fz, abs=0.05)
    for name in finger_names:
        assert float(rows[0]["per_finger_peak_fz_n"][name]) == pytest.approx(net_pinch_fz, abs=0.05)


def test_repeated_pinch_cycles_recorded_replay_with_normal_releases(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Verify scenarios (f) repeated pinch cycles and (c) normal release on real recorded 2F GEN4 fixtures
    with auto_tare=True: zero offset creep across 4 consecutive cycles and accurate class predictions.
    """
    assert SHIPPED_V2_PATH.exists()
    manifest = _load_recorded_fixture_manifest()
    croissant_entries = [e for e in manifest["fixtures"] if e["file"].startswith("croissant_")]
    assert len(croissant_entries) == 2

    # 4 consecutive real recorded 2F pinch-and-release cycles (fresh, stale, fresh, stale)
    cycle_entries = [croissant_entries[0], croissant_entries[1], croissant_entries[0], croissant_entries[1]]
    all_frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    finger_names: List[str] = []
    for entry in cycle_entries:
        fnames, ep_frames = _recorded_npz_to_replay_frames(
            RECORDED_FIXTURE_DIR / entry["file"],
            entry["finger_names"],
            finger_indices=entry["top2_indices"],
            lead_idle=12,
            tail_idle=28,
        )
        finger_names = fnames
        all_frames.extend(ep_frames)

    created_trackers: List[Any] = []

    class _SpyAutoTareTracker(AutoTareTracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_trackers.append(self)

    monkeypatch.setattr(challenge_runner, "AutoTareTracker", _SpyAutoTareTracker)

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )

    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=all_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    telem_path = tmp_path / "repeated_cycles_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "repeated_state.npz",
        live_dataset_dir=tmp_path / "repeated_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        auto_tare=True,
        votes=1,
        telemetry_log_path=telem_path,
        frozen_eval=True,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[ABORT]" not in out
    assert len(created_trackers) == 1
    assert created_trackers[0].tare_during_contact is False
    for name in finger_names:
        assert created_trackers[0].offsets[name] == (0.0, 0.0, 0.0)

    rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    expected_classes = [e["ground_truth_class"] for e in cycle_entries]
    assert [r["top_candidate"] for r in rows] == expected_classes
    assert [r["decision"] for r in rows] == expected_classes
    assert all(r["is_not_bread"] is False for r in rows)
    assert all(float(r["confidence_pct"]) >= 70.0 for r in rows)


# ---------------------------------------------------------------------------
# 7. P0 Open-Set NOT_BREAD / UNCERTAIN Abstention Gate & Replay Verification
# ---------------------------------------------------------------------------


def test_bread_abstention_gate_envelopes_display_and_telemetry(tmp_path: Path):
    """Verify per-class predicted-centroid OOD + force-normalized compliance plausibility gate:
    - Rigid synthetic press (non-held-out), predicted-class OOD mismatch, and tiny-area poke -> NOT_BREAD
      even when closed-set softmax confidence is high (e.g. 88%) and global OOD < 21.33.
    - Stale bread inside the training envelope -> BREAD with distinct STALE_REJECT display (never NOT BREAD).
    - Low-confidence / narrow-margin touch inside envelope -> UNCERTAIN.
    - Rerun reveal markdown and JSONL telemetry clearly distinguish NOT BREAD from STALE BREAD QA REJECT.
    """
    from paxini_grip.blind_classifier import BlindPrediction

    def _mk_v2_pred(
        cls: str,
        *,
        conf: float = 0.85,
        second_cls: str = "white_sandwich_bread|verified_fresh",
        second_conf: float = 0.05,
        ood_d: float = 5.0,
        pred_ood_d: Optional[float] = None,
        ood_thr: float = 21.334,
        is_ood: bool = False,
        comp: float = 12.0,
        peak_fz: float = 4.0,
        hyst: float = 35.0,
    ) -> BlindPrediction:
        probs = {c: 0.01 for c in DEFAULT_BAKERY_JOINT_CLASSES}
        probs[cls] = conf
        probs[second_cls] = second_conf
        tot = sum(probs.values())
        probs = {k: v / tot for k, v in probs.items()}
        summary: Dict[str, float] = {
            "compliance_mm2_per_n": comp,
            "peak_fz_n": peak_fz,
            "hysteresis_pct": hyst,
            "springback_pct": 100.0 - hyst,
        }
        if pred_ood_d is not None:
            summary["predicted_class_ood_distance"] = pred_ood_d
        return BlindPrediction(
            predicted_class=cls,
            display_name=cls,
            confidence=probs[cls],
            probabilities=probs,
            is_ood=is_ood,
            ood_distance=ood_d,
            ood_threshold=ood_thr,
            qa_status="UNKNOWN" if is_ood else ("REJECT" if "stale" in cls else "PASS"),
            spoken_text="test",
            embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
            summary=summary,
            source="tacnet_v2_spatial",
        )

    # 1. Valid stale white bread inside envelope -> BREAD (distinct STALE BREAD QA REJECT display)
    stale_ok = _mk_v2_pred("white_sandwich_bread|verified_stale", conf=0.88, ood_d=4.8, pred_ood_d=4.8, comp=10.5, peak_fz=4.5)
    res_ok = challenge_runner.evaluate_bread_abstention(stale_ok, peak_area_mm2=72.0)
    assert res_ok.verdict == "BREAD" and not res_ok.is_not_bread and not res_ok.is_uncertain and res_ok.reasons == ()
    md_stale = challenge_runner._format_reveal_markdown(
        stale_ok,
        list(DEFAULT_BAKERY_JOINT_CLASSES),
        {c: c for c in DEFAULT_BAKERY_JOINT_CLASSES},
        is_blind=True,
        is_not_bread=False,
        effective_ood_threshold=res_ok.effective_ood_threshold,
        mode="eval",
    )
    assert "STALE BREAD (QA REJECT)" in md_stale
    assert "STALE_REJECT" in md_stale
    assert "NOT BREAD" not in md_stale

    # 2. Synthetic rigid non-bread press (NOT from held-out session): low force-normalized compliance + excessive force
    rigid_synth = _mk_v2_pred(
        "white_sandwich_bread|verified_stale",
        conf=0.88,
        ood_d=6.5,
        pred_ood_d=6.5,
        comp=3.0,
        peak_fz=13.5,
        hyst=15.0,
    )
    res_rigid = challenge_runner.evaluate_bread_abstention(rigid_synth, peak_area_mm2=60.0)
    assert res_rigid.verdict == "NOT_BREAD" and res_rigid.is_not_bread is True
    assert any("rigid_compliance" in r for r in res_rigid.reasons)
    assert any("excessive_force" in r for r in res_rigid.reasons)

    # 3. Predicted-class OOD consistency (Finding #5): nearest centroid is close (ood_d=6.0)
    #    but predicted class centroid is far (pred_ood_d=12.5 > 9.42) -> NOT_BREAD!
    class_ood = _mk_v2_pred(
        "white_sandwich_bread|verified_stale",
        conf=0.82,
        ood_d=6.0,
        pred_ood_d=12.5,
        comp=11.0,
        peak_fz=4.5,
    )
    res_ood = challenge_runner.evaluate_bread_abstention(class_ood, peak_area_mm2=70.0)
    assert res_ood.verdict == "NOT_BREAD" and res_ood.is_not_bread is True
    assert res_ood.effective_ood_threshold == pytest.approx(9.42, abs=1e-6)
    assert any("class_ood(12.50>9.42)" in r for r in res_ood.reasons)

    # 4. Tiny contact area poke (< 20 mm²) -> NOT_BREAD
    tiny_poke = _mk_v2_pred("white_sandwich_bread|verified_stale", conf=0.80, ood_d=5.5, pred_ood_d=5.5, comp=12.0, peak_fz=2.0)
    res_poke = challenge_runner.evaluate_bread_abstention(tiny_poke, peak_area_mm2=10.4)
    assert res_poke.verdict == "NOT_BREAD" and any("small_contact_area" in r for r in res_poke.reasons)

    # 5. Ambiguous touch inside physical envelope -> UNCERTAIN
    ambig = _mk_v2_pred(
        "soft_bun|verified_fresh",
        conf=0.42,
        second_cls="soft_bun|verified_stale",
        second_conf=0.38,
        ood_d=6.0,
        pred_ood_d=6.0,
        comp=22.0,
        peak_fz=2.5,
    )
    res_unc = challenge_runner.evaluate_bread_abstention(ambig, peak_area_mm2=70.0)
    assert res_unc.verdict == "UNCERTAIN" and res_unc.is_uncertain is True and not res_unc.is_not_bread

    # 6. Rerun reveal markdown & telemetry JSONL clearly distinguish NOT BREAD from STALE QA REJECT
    md_nb = challenge_runner._format_reveal_markdown(
        rigid_synth,
        list(DEFAULT_BAKERY_JOINT_CLASSES),
        {c: c for c in DEFAULT_BAKERY_JOINT_CLASSES},
        is_blind=True,
        is_not_bread=res_rigid.is_not_bread,
        abstention_reasons=res_rigid.reasons,
        effective_ood_threshold=res_rigid.effective_ood_threshold,
        runner_up=res_rigid.runner_up,
        gap_pp=res_rigid.gap_pp,
        mode="eval",
    )
    assert "NOT BREAD" in md_nb and "NOT_BREAD" in md_nb and "rigid_compliance" in md_nb
    assert "global limit `21.33`" in md_nb
    # Finding 5: abstaining Rerun card must NOT leak class-specific limits (9.42, 15.22, 11.08)
    assert "predicted-class limit" not in md_nb
    assert "9.42" not in md_nb and "15.22" not in md_nb and "11.08" not in md_nb
    assert "STALE_REJECT" not in md_nb

    telem = tmp_path / "not_bread_telem.jsonl"
    row = challenge_runner._append_challenge_telemetry_jsonl(
        telem,
        session_s=12.3,
        pred=rigid_synth,
        is_uncertain=res_rigid.is_uncertain,
        is_not_bread=res_rigid.is_not_bread,
        abstention_reasons=res_rigid.reasons,
        class_ood_threshold=res_rigid.effective_ood_threshold,
        runner_up=res_rigid.runner_up,
        gap_pp=res_rigid.gap_pp,
        finger_names=["Index-Tip", "Middle-Tip"],
        ep_wrench=[[(0.2, 0.1, 13.5), (0.1, 0.0, 11.0)]],
        ep_metrics=[[(58.0, 200.0, 0.3), (64.0, 180.0, 0.2)]],
        sensor_faults=[],
    )
    assert row["decision"] == "not_bread"
    assert row["qa_status"] == "NOT_BREAD"
    assert row["is_not_bread"] is True
    assert row["class_ood_threshold"] == pytest.approx(9.42, abs=1e-6)
    assert len(row["abstention_reasons"]) >= 2


def test_learn_mode_blocks_confirming_not_bread_as_gold_bread(monkeypatch, tmp_path: Path, capsys):
    """Finding #6 guard: pressing Enter/y on a NOT_BREAD reveal MUST NOT save it as GOLD bread."""
    assert SHIPPED_V2_PATH.exists()
    finger_names = ["Index-Tip", "Middle-Tip"]
    zero_pts = [(0, 0, 0)] * 85
    idle_frame = ({n: (0.0, 0.0, 0.0) for n in finger_names}, {n: zero_pts for n in finger_names})

    # Synthetic rigid press (high force 13.0 N, small compliance -> NOT_BREAD)
    n_t = 75
    t_norm = np.linspace(0.0, 1.0, n_t)
    prof = np.clip(np.sin(t_norm * np.pi) * 2.2, 0.0, 1.0)
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = [idle_frame] * 10
    for ti in range(n_t):
        p = float(prof[ti])
        pts = [(0, 0, int(round(p * 95))) if (12 <= i < 24) else (0, 0, 0) for i in range(85)]
        frames.append(({n: (0.0, 0.0, p * 13.0) for n in finger_names}, {n: pts for n in finger_names}))
    frames.extend([idle_frame] * 40)

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    # Press 'y' right after the rigid touch releases (frame ~105)
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({110: "y"}, worker))

    state_p = tmp_path / "learn_block_state.npz"
    live_dir = tmp_path / "learn_block_live"
    telem_p = tmp_path / "learn_block_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=state_p,
        live_dataset_dir=live_dir,
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=telem_p,
        mode="learn",
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[ABSTAIN · NOT BREAD" in out
    assert "[BLOCKED]" in out
    assert "[GOLD CONFIRM" not in out
    assert not state_p.exists()
    rows = [json.loads(line) for line in telem_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["decision"] == "not_bread"


def test_e2e_challenge_runner_rejects_non_bread_proxies_and_accepts_recorded_stale_and_fresh_bread(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """End-to-end replay under --blind --frozen-eval:
    - Real recorded fresh & stale bread fixtures (2F) -> accepted as BREAD with exact ground truth.
    - Non-bread proxy touches (rigid object press, finger-on-finger pinch, light air pinch) ->
      rejected as NOT_BREAD or UNCERTAIN in terminal [REVEAL], Rerun card, and telemetry JSONL.
    """
    assert SHIPPED_V2_PATH.exists()
    manifest = _load_recorded_fixture_manifest()
    finger_names = ["Index-Tip", "Middle-Tip"]
    zero_pts = [(0, 0, 0)] * 85
    idle_frame = ({n: (0.0, 0.0, 0.0) for n in finger_names}, {n: zero_pts for n in finger_names})

    def _proxy_frames(kind: str) -> List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]]:
        rng = np.random.default_rng({"rigid": 101, "finger": 202, "air": 303}[kind])
        n_t = 75
        t_norm = np.linspace(0.0, 1.0, n_t)
        out_f = [idle_frame] * 12
        if kind == "rigid":
            prof = np.clip(np.sin(t_norm * np.pi) * 2.2, 0.0, 1.0)
            peak = 11.2
            tids = list(range(12, 24))
            tax_amp = 95.0
        elif kind == "finger":
            prof = np.clip(np.sin(t_norm * np.pi) * 1.4, 0.0, 1.0)
            peak = 4.2
            tids = list(range(18, 32))
            tax_amp = 45.0
        else:  # air / strap-flex pinch
            prof = np.sin(t_norm * np.pi) ** 0.7
            peak = 0.95
            tids = [10, 15, 22, 28, 35]
            tax_amp = 8.0
        for ti in range(n_t):
            p = float(prof[ti])
            f_map = {}
            d_map = {}
            for fn in finger_names:
                fz = max(0.0, p * peak)
                f_map[fn] = (float(p * rng.uniform(-0.15, 0.15)), float(p * rng.uniform(-0.15, 0.15)), fz)
                pts = [(0, 0, 0)] * 85
                z_v = int(round(max(0.0, p * tax_amp)))
                for tid in tids:
                    pts[tid] = (0, 0, z_v)
                d_map[fn] = pts
            out_f.append((f_map, d_map))
        out_f.extend([idle_frame] * 28)
        return out_f

    # Build combined replay: 2 real recorded bread fixtures (fresh + stale) + 3 non-bread proxies
    all_frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = []
    bread_entries = [
        next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz"),
        next(e for e in manifest["fixtures"] if e["file"] == "white_bread_stale_4f.npz"),
    ]
    for entry in bread_entries:
        _, ep_frames = _recorded_npz_to_replay_frames(
            RECORDED_FIXTURE_DIR / entry["file"],
            entry["finger_names"],
            finger_indices=entry["top2_indices"],
            lead_idle=12,
            tail_idle=28,
        )
        # Re-key finger names onto ["Index-Tip", "Middle-Tip"] for single continuous 2F glove session
        orig_names = [entry["finger_names"][i] for i in entry["top2_indices"]]
        for f_map, d_map in ep_frames:
            all_frames.append(
                (
                    {finger_names[0]: f_map[orig_names[0]], finger_names[1]: f_map[orig_names[1]]},
                    {finger_names[0]: d_map[orig_names[0]], finger_names[1]: d_map[orig_names[1]]},
                )
            )
    for kind in ("rigid", "finger", "air"):
        all_frames.extend(_proxy_frames(kind))

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=all_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    telem_path = tmp_path / "abstention_e2e_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "abstention_state.npz",
        live_dataset_dir=tmp_path / "abstention_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=telem_path,
        frozen_eval=True,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "NOT_BREAD" in out

    rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 5
    # First 2: real recorded fresh croissant & stale white sandwich bread -> accepted accurately as BREAD
    assert rows[0]["decision"] == "croissant|verified_fresh" and rows[0]["is_not_bread"] is False
    assert rows[1]["decision"] == "white_sandwich_bread|verified_stale" and rows[1]["is_not_bread"] is False
    assert rows[1]["qa_status"] == "REJECT"  # Stale loaf QA verdict, NOT abstention
    # Last 3: rigid object, finger-on-finger, and air pinch -> ALL abstained as NOT_BREAD or UNCERTAIN
    for idx, kind in ((2, "rigid"), (3, "finger"), (4, "air")):
        assert rows[idx]["decision"] in ("not_bread", "uncertain"), f"Non-bread proxy {kind} leaked as {rows[idx]}"
        assert rows[idx]["qa_status"] in ("NOT_BREAD", "UNCERTAIN")


def test_eval_mode_records_not_bread_as_ood_and_blocks_y_confirm(monkeypatch, tmp_path: Path, capsys):
    """Finding #6 guard in --frozen-eval mode:
    - Pressing 'y' on NOT_BREAD is blocked (does not record a false CORRECT bread verdict).
    - Pressing '1' records predicted_label='not_bread' with is_ood=True (MISS), not a bread class.
    """
    assert SHIPPED_V2_PATH.exists()
    finger_names = ["Index-Tip", "Middle-Tip"]
    zero_pts = [(0, 0, 0)] * 85
    idle_frame = ({n: (0.0, 0.0, 0.0) for n in finger_names}, {n: zero_pts for n in finger_names})

    n_t = 75
    t_norm = np.linspace(0.0, 1.0, n_t)
    prof = np.clip(np.sin(t_norm * np.pi) * 2.2, 0.0, 1.0)
    frames: List[Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[int, int, int]]]]] = [idle_frame] * 10
    for ti in range(n_t):
        p = float(prof[ti])
        pts = [(0, 0, int(round(p * 95))) if (12 <= i < 24) else (0, 0, 0) for i in range(85)]
        frames.append(({n: (0.0, 0.0, p * 13.0) for n in finger_names}, {n: pts for n in finger_names}))
    frames.extend([idle_frame] * 45)

    recorded_trials: List[Dict[str, object]] = []
    orig_record = challenge_runner.EvaluationSessionTracker.record

    def _spy_record(self, **kwargs):
        recorded_trials.append(dict(kwargs))
        return orig_record(self, **kwargs)

    monkeypatch.setattr(challenge_runner.EvaluationSessionTracker, "record", _spy_record)
    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    # Press 'y' first (must be blocked), then press '1' (must log pred='not_bread', is_ood=True)
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({108: "y", 116: "1"}, worker))

    telem_p = tmp_path / "eval_block_telem.jsonl"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "eval_block_state.npz",
        live_dataset_dir=tmp_path / "eval_block_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=telem_p,
        frozen_eval=True,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[BLOCKED]" in out
    assert "[EVAL MISS] true=croissant|verified_fresh pred=not_bread" in out
    assert len(recorded_trials) == 1
    assert recorded_trials[0]["predicted_label"] == "not_bread"
    assert recorded_trials[0]["is_ood"] is True


def test_multitouch_votes_aggregates_ep_max_area_across_all_squeezes(monkeypatch, tmp_path: Path):
    """Finding #8 guard: with --votes 2, peak_area_mm2 passed to evaluate_bread_abstention
    is the mean across ALL squeezes in the vote buffer, not only the last squeeze.
    """
    assert SHIPPED_V2_PATH.exists()
    manifest = _load_recorded_fixture_manifest()
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    finger_names, ep1_frames = _recorded_npz_to_replay_frames(
        RECORDED_FIXTURE_DIR / entry["file"],
        entry["finger_names"],
        finger_indices=entry["top2_indices"],
        lead_idle=10,
        tail_idle=25,
    )
    # Second squeeze: keep only a small contact patch (6 active taxels -> ~12.5 mm^2 < 20 mm^2),
    # while squeeze 1 has full real bread contact area (~70+ mm^2). Mean across both > 20 mm^2!
    ep2_frames = []
    for f_map, d_map in ep1_frames:
        d_small = {}
        for fn, pts in d_map.items():
            # Keep only top 6 active taxels by |z|
            ranked = sorted(range(len(pts)), key=lambda i: abs(pts[i][2]), reverse=True)
            keep = set(ranked[:6])
            d_small[fn] = [pts[i] if i in keep else (0, 0, 0) for i in range(len(pts))]
        ep2_frames.append((f_map, d_small))

    seen_areas: List[Optional[float]] = []
    orig_eval = challenge_runner.evaluate_bread_abstention

    def _spy_eval(*args, **kwargs):
        seen_areas.append(kwargs.get("peak_area_mm2"))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(challenge_runner, "evaluate_bread_abstention", _spy_eval)
    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=ep1_frames + ep2_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker))

    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "vote_area_state.npz",
        live_dataset_dir=tmp_path / "vote_area_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=2,
        telemetry_log_path=tmp_path / "vote_area_telem.jsonl",
        frozen_eval=True,
    )
    assert rc == 0
    # 1 interim vote gate call (squeeze 1 alone) + 1 final fused reveal gate call (mean of both squeezes)
    assert len(seen_areas) == 2
    assert seen_areas[0] is not None and seen_areas[1] is not None
    # Squeeze 2 alone has <= 6 * 2.08 = 12.5 mm^2, so final fused mean across both squeezes MUST exceed 25 mm^2
    assert seen_areas[1] > 25.0 and seen_areas[1] < seen_areas[0]


def test_abstaining_outputs_never_leak_class_or_percentage_across_terminal_voice_rerun_and_game_card(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Abstaining outputs (UNCERTAIN, NOT BREAD, global OOD) MUST NOT reveal any bread class name
    or percentage/confidence across terminal, voice, Rerun reveal card (including repeated refreshes),
    Rerun probability bars, abstention reason strings, and game-mode Rerun card.
    Accepted bread reveals remain intact and distinct from NOT BREAD.
    """
    import re
    from types import SimpleNamespace
    from paxini_grip.blind_classifier import (
        EMBED_DIM,
        ActiveExplorationSession,
        BlindPrediction,
        EvaluationSessionTracker,
        format_spoken_reveal,
    )
    from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES
    from paxini_grip.game_session import GameSession
    from paxini_grip.rerun_ui import _game_card, _game_card_content

    display_names = {
        "croissant|verified_fresh": "Fresh Croissant",
        "croissant|verified_stale": "Stale Croissant",
        "soft_bun|verified_fresh": "Fresh Soft Bun",
        "soft_bun|verified_stale": "Stale Soft Bun",
        "white_sandwich_bread|verified_fresh": "Fresh White Sandwich Bread",
        "white_sandwich_bread|verified_stale": "Stale White Sandwich Bread",
    }
    # Add class-specific threshold fingerprints (Finding 5) to forbidden tokens for abstaining outputs
    class_limit_fingerprints = [
        "9.25", "9.35", "18.88", "11.95", "10.63", "9.42",
        "16.38", "18.63", "18.51", "16.34", "20.39", "15.22",
        "12.20", "8.76", "7.08", "9.72", "5.71", "11.08",
        "predicted-class limit",
    ]
    forbidden_tokens = [
        "croissant",
        "soft bun",
        "soft_bun",
        "white sandwich",
        "white_sandwich_bread",
        "verified_fresh",
        "verified_stale",
        "closest match",
        "suppressed closest",
        "percent",
        "%",
        *class_limit_fingerprints,
    ]

    def _assert_no_leak(text: str, *, context: str) -> None:
        low = text.lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Leak {tok!r} found in {context}: {text!r}"
        assert not re.search(r"\b\d+(?:\.\d+)?\s*pp\b", low), f"Margin pp leak found in {context}: {text!r}"

    def _mk_pred(cls: str, *, conf: float, second_cls: str, second_conf: float, ood_d: float, is_ood: bool, comp: float, peak_fz: float) -> BlindPrediction:
        rem = max(0.0, 1.0 - conf - second_conf)
        others = [c for c in DEFAULT_BAKERY_JOINT_CLASSES if c not in (cls, second_cls)]
        probs = {c: rem / len(others) for c in others}
        probs[cls] = conf
        probs[second_cls] = second_conf
        return BlindPrediction(
            predicted_class=cls,
            display_name=display_names[cls],
            confidence=conf,
            probabilities=probs,
            is_ood=is_ood,
            ood_distance=ood_d,
            ood_threshold=21.334,
            qa_status="UNKNOWN" if is_ood else ("REJECT" if "stale" in cls else "PASS"),
            spoken_text=format_spoken_reveal(
                "{display_name}! {confidence_pct:.0f} percent sure.",
                display_name=display_names[cls],
                confidence=conf,
                summary={"compliance_mm2_per_n": comp, "peak_fz_n": peak_fz},
                is_ood=is_ood,
            ),
            embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
            summary={
                "predicted_class_ood_distance": ood_d,
                "compliance_mm2_per_n": comp,
                "peak_fz_n": peak_fz,
                "hysteresis_pct": 42.0,
                "springback_pct": 58.0,
                "shear_ratio_mu": 0.45,
                "crackle_drops": 1.0,
                "crackle_fft_power": 0.12,
                "taxel_cv": 0.25,
            },
            source="tacnet_v2_spatial",
        )

    pred_unc = _mk_pred(
        "white_sandwich_bread|verified_fresh",
        conf=0.44,
        second_cls="soft_bun|verified_fresh",
        second_conf=0.39,
        ood_d=6.2,
        is_ood=False,
        comp=22.0,
        peak_fz=2.5,
    )
    pred_nb = _mk_pred(
        "white_sandwich_bread|verified_stale",
        conf=0.88,
        second_cls="white_sandwich_bread|verified_fresh",
        second_conf=0.05,
        ood_d=14.8,
        is_ood=False,
        comp=3.0,
        peak_fz=13.5,
    )
    pred_ood = _mk_pred(
        "white_sandwich_bread|verified_fresh",
        conf=0.44,
        second_cls="soft_bun|verified_stale",
        second_conf=0.36,
        ood_d=25.4,
        is_ood=True,
        comp=35.0,
        peak_fz=1.5,
    )
    pred_stale_ok = _mk_pred(
        "white_sandwich_bread|verified_stale",
        conf=0.89,
        second_cls="white_sandwich_bread|verified_fresh",
        second_conf=0.06,
        ood_d=4.8,
        is_ood=False,
        comp=11.0,
        peak_fz=4.5,
    )

    # 1. Abstention reason strings + format_spoken_reveal + MultiTouchVoter + ActiveExplorationSession
    res_unc = challenge_runner.evaluate_bread_abstention(pred_unc, peak_area_mm2=70.0)
    res_nb = challenge_runner.evaluate_bread_abstention(pred_nb, peak_area_mm2=70.0)
    res_ood = challenge_runner.evaluate_bread_abstention(pred_ood, peak_area_mm2=70.0)
    assert res_unc.verdict == "UNCERTAIN"
    assert res_nb.verdict == "NOT_BREAD"
    assert res_ood.verdict == "NOT_BREAD"
    for tag, res in (("UNCERTAIN", res_unc), ("NOT_BREAD", res_nb), ("GLOBAL_OOD", res_ood)):
        pub_reasons = challenge_runner.format_public_abstention_reasons(res.reasons)
        _assert_no_leak("; ".join(pub_reasons), context=f"{tag} public reasons")
    _assert_no_leak(pred_ood.spoken_text, context="format_spoken_reveal(is_ood=True)")

    voter = challenge_runner.MultiTouchVoter(required_votes=2)
    voter.push(pred_ood, display_names=display_names, qa_status_map={})
    voted, _, _ = voter.push(pred_ood, display_names=display_names, qa_status_map={})
    assert voted is not None and voted.is_ood is True
    _assert_no_leak(voted.spoken_text, context="MultiTouchVoter OOD spoken_text")

    explorer = ActiveExplorationSession(min_touches=2, max_touches=2)
    ep_dummy = extract_episode_tensors(
        np.linspace(0.0, 0.8, 40),
        np.zeros((40, 2, 85, 3), dtype=np.float32),
        np.full((40, 2, 3), 2.0, dtype=np.float32),
    )
    explorer.add_observation(ep_dummy, pred_ood, timestamp_s=1.0, display_names=display_names)
    st_exp = explorer.add_observation(ep_dummy, pred_ood, timestamp_s=2.0, display_names=display_names)
    assert st_exp.fused_prediction.is_ood is True
    _assert_no_leak(st_exp.fused_prediction.spoken_text, context="ActiveExplorationSession OOD spoken_text")

    def _strip_static_chrome(md_text: str) -> str:
        # Remove only the constant camera-blind banner ("0% VISION INPUT") and the static
        # hotkey legend ("### 1-Key Stage Controls" ... "**Class Keys:** [1] ... [6] ...").
        body = md_text.replace(challenge_runner.BLIND_BANNER_TEXT, "")
        return body.split("### 1-Key Stage Controls", 1)[0]

    # 2. Rerun reveal markdown card (UNCERTAIN, NOT BREAD, GLOBAL OOD) + accepted STALE BREAD distinctness
    for tag, pred_x, res_x in (("UNCERTAIN", pred_unc, res_unc), ("NOT_BREAD", pred_nb, res_nb), ("GLOBAL_OOD", pred_ood, res_ood)):
        md = challenge_runner._format_reveal_markdown(
            pred_x,
            list(DEFAULT_BAKERY_JOINT_CLASSES),
            display_names,
            is_blind=True,
            is_uncertain=res_x.is_uncertain,
            is_not_bread=res_x.is_not_bread,
            abstention_reasons=res_x.reasons,
            effective_ood_threshold=res_x.effective_ood_threshold,
            runner_up=res_x.runner_up,
            gap_pp=res_x.gap_pp,
            pending_feedback=True,
            mode="eval",
        )
        _assert_no_leak(_strip_static_chrome(md), context=f"Rerun markdown ({tag})")
        if tag == "UNCERTAIN":
            assert "UNCERTAIN" in md and "NOT BREAD" not in md
        else:
            assert "NOT BREAD" in md and "STALE_REJECT" not in md

    # 3. Game-mode Rerun card (_game_card_content + _game_card image render)
    for tag, pred_x, res_x in (("UNCERTAIN", pred_unc, res_unc), ("NOT_BREAD", pred_nb, res_nb), ("GLOBAL_OOD", pred_ood, res_ood)):
        gs = GameSession(tmp_path / f"game_{tag}", list(DEFAULT_BAKERY_JOINT_CLASSES), EvaluationSessionTracker())
        gs.act("start")
        gs.accepts(0.2, False)
        gs.accepts(0.5, False)
        gs.reveal(pred_x, f"exp_{tag}", 1, 1.0, False, res_x.is_uncertain, is_not_bread=(res_x.is_not_bread or pred_x.is_ood))
        content = _game_card_content(gs, explorer, pred_x, display_names)
        assert content["abstained"] is True
        assert content["bars"] == []
        joined = " | ".join([content["intro"], content["title"], *content["abstain_lines"], content["hint"], *(v for _, _, v in content["metrics"])])
        _assert_no_leak(joined, context=f"Game card ({tag})")
        if tag == "UNCERTAIN":
            assert content["title"] == "UNCERTAIN"
        else:
            assert content["title"] == "NOT BREAD"
        img = _game_card(gs, explorer, pred_x, display_names)
        assert img.size == (816, 590)

    # Accepted stale bread on game card remains intact and clearly labeled STALE BREAD / QA REJECT
    gs_ok = GameSession(tmp_path / "game_stale", list(DEFAULT_BAKERY_JOINT_CLASSES), EvaluationSessionTracker())
    gs_ok.act("start")
    gs_ok.accepts(0.2, False)
    gs_ok.accepts(0.5, False)
    gs_ok.reveal(pred_stale_ok, "exp_ok", 1, 1.0, False, False, is_not_bread=False)
    content_ok = _game_card_content(gs_ok, explorer, pred_stale_ok, display_names)
    assert content_ok["abstained"] is False
    assert content_ok["title"] == "Stale White Sandwich Bread"
    assert "STALE BREAD" in content_ok["intro"] and "QA REJECT" in content_ok["intro"]
    assert len(content_ok["bars"]) == 3

    # 4. E2E run_paper_bag_challenge across UNCERTAIN, NOT BREAD, GLOBAL OOD + repeated Rerun card refreshes
    manifest = _load_recorded_fixture_manifest()
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    finger_names, one_pinch = _recorded_npz_to_replay_frames(
        RECORDED_FIXTURE_DIR / entry["file"],
        entry["finger_names"],
        finger_indices=entry["top2_indices"],
        lead_idle=8,
        tail_idle=28,
    )
    all_frames = one_pinch + one_pinch + one_pinch
    pred_seq = iter([pred_unc, pred_nb, pred_ood])
    monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict_frozen", lambda self, ep: next(pred_seq))

    spoken_calls: List[str] = []
    monkeypatch.setattr(challenge_runner.SpeechAnnouncer, "speak", lambda self, text: spoken_calls.append(str(text)))

    logged_reveal_docs: List[str] = []
    logged_bar_vals: List[List[float]] = []

    class _SpyRR:
        def init(self, *args, **kwargs):
            return None

        def send_blueprint(self, *args, **kwargs):
            return None

        def set_time(self, *args, **kwargs):
            return None

        def SeriesLines(self, *args, **kwargs):
            return SimpleNamespace()

        def TextDocument(self, text, **kwargs):
            return SimpleNamespace(_text=str(text))

        def BarChart(self, vals):
            return SimpleNamespace(_bars=[float(v) for v in vals])

        def Scalars(self, val):
            return SimpleNamespace(_val=val)

        def Image(self, *args, **kwargs):
            return SimpleNamespace()

        def Points3D(self, *args, **kwargs):
            return SimpleNamespace()

        def Arrows3D(self, *args, **kwargs):
            return SimpleNamespace()

        def log(self, entity, obj, **kwargs):
            if entity == "challenge/reveal" and hasattr(obj, "_text"):
                logged_reveal_docs.append(obj._text)
            elif entity == "challenge/probabilities/bars" and hasattr(obj, "_bars"):
                logged_bar_vals.append(obj._bars)

    monkeypatch.setattr(challenge_runner, "_import_rerun", lambda: (_SpyRR(), SimpleNamespace()))
    monkeypatch.setattr(challenge_runner, "_connect_or_spawn_rerun", lambda *a, **kw: None)
    monkeypatch.setattr(challenge_runner, "build_challenge_blueprint", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(challenge_runner, "log_finger_frame", lambda *a, **kw: None)

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=all_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    # Trigger repeated Rerun card refreshes ('r' / blocked 'y') after reveals!
    n1 = len(one_pinch)
    monkeypatch.setattr(
        challenge_runner,
        "_TerminalKeyReader",
        lambda: _ScriptedKeyReader({n1 - 5: "r", 2 * n1 - 6: "y", 2 * n1 - 3: "r", 3 * n1 - 6: "y"}, worker),
    )

    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "abstain_e2e_state.npz",
        live_dataset_dir=tmp_path / "abstain_e2e_live",
        blind=True,
        audio=True,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=tmp_path / "abstain_e2e_telem.jsonl",
        frozen_eval=True,
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    # Check all post-startup live reveal/feedback lines (after the static [1]..[6] startup menu)
    idx_first_abstain = stdout.index("[ABSTAIN")
    live_section = stdout[idx_first_abstain:]
    assert "[ABSTAIN · UNCERTAIN" in live_section
    assert live_section.count("[ABSTAIN · NOT BREAD") == 2
    _assert_no_leak(live_section, context="live terminal stdout during abstentions")

    assert len(spoken_calls) == 3
    for idx, line in enumerate(spoken_calls):
        _assert_no_leak(line, context=f"voice line #{idx}")

    # Every single reveal card logged (initial + repeated refreshes) must be leak-free
    assert len(logged_reveal_docs) >= 7
    for idx, doc in enumerate(logged_reveal_docs):
        _assert_no_leak(_strip_static_chrome(doc), context=f"Rerun challenge/reveal refresh #{idx}")

    # Probability bar chart must log all zeros on every abstaining reveal
    assert len(logged_bar_vals) == 3
    for idx, bars in enumerate(logged_bar_vals):
        assert all(v == 0.0 for v in bars), f"Probability bars leaked non-zero values on abstain #{idx}: {bars}"


def test_calibrate_bread_envelopes_ci_consistency_without_external_cache(tmp_path: Path):
    """CI-safe structural & functional consistency check for scripts/calibrate_bread_envelopes.py
    and DEFAULT_GEN5_BREAD_ENVELOPES (zero dependency on /Users/yclau/.cache).
    """
    import importlib.util
    import zipfile

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_bread_envelopes.py"
    assert script_path.exists()
    spec = importlib.util.spec_from_file_location("calibrate_bread_envelopes", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = load_tactile_model(SHIPPED_V2_PATH)
    global_thr = float(model.ood_threshold[0])

    # 1. Pin EVERY exact shipped constant against the committed calibration record so drift fails CI.
    record_path = Path(__file__).resolve().parents[1] / "scripts" / "gen5_bread_envelopes.json"
    assert record_path.is_file(), f"Missing committed calibration record: {record_path}"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["model_sha256"] == mod._file_sha256(SHIPPED_V2_PATH)
    rec_envs = record["envelopes"]
    shipped = challenge_runner.DEFAULT_GEN5_BREAD_ENVELOPES
    assert set(shipped.keys()) == set(model.class_names) == set(rec_envs.keys())
    for cls_name, env in shipped.items():
        pin = rec_envs[cls_name]
        assert env.max_ood_distance == pytest.approx(float(pin["max_ood_distance"]), abs=1e-6), cls_name
        assert env.min_force_norm_compliance == pytest.approx(float(pin["min_force_norm_compliance"]), abs=1e-6), cls_name
        assert env.max_peak_fz_n == pytest.approx(float(pin["max_peak_fz_n"]), abs=1e-6), cls_name
        assert env.min_peak_area_mm2 == pytest.approx(float(pin["min_peak_area_mm2"]), abs=1e-6), cls_name
        assert 0.0 < env.max_ood_distance <= global_thr + 1e-6, cls_name
        assert env.min_force_norm_compliance > 0.0, cls_name
        assert env.max_peak_fz_n > 0.0, cls_name
        assert env.min_peak_area_mm2 == pytest.approx(mod.DEFAULT_MIN_PEAK_AREA_MM2)

    # 2. Build a tiny local shift zip covering all 6 classes from in-repo recorded fixtures
    #    (including a duplicate SHA to verify deduplication) and run calibrate_envelopes end-to-end.
    manifest = _load_recorded_fixture_manifest()
    fixture_files = {e["ground_truth_class"]: e for e in manifest["fixtures"]}
    shift_zip = tmp_path / "shifts" / "2026-12-28" / "ci_test_shift.zip"
    shift_zip.parent.mkdir(parents=True, exist_ok=True)
    episodes_manifest = []
    with zipfile.ZipFile(shift_zip, "w") as zf:
        for idx, cls_name in enumerate(model.class_names):
            sku, fr = cls_name.split("|", 1)
            src = fixture_files.get(cls_name) or next(iter(fixture_files.values()))
            npz_bytes = (RECORDED_FIXTURE_DIR / src["file"]).read_bytes()
            ep_npz = f"ep_{idx:02d}.npz"
            ep_meta = f"ep_{idx:02d}.json"
            sha = f"ci_sha_{idx:02d}"
            zf.writestr(ep_npz, npz_bytes)
            zf.writestr(ep_meta, json.dumps({"product_identity": sku, "freshness": fr, "is_replay": False}))
            episodes_manifest.append(
                {
                    "data_quality_status": "GOLD",
                    "raw_tactile_sha256": sha,
                    "npz_file": ep_npz,
                    "meta_file": ep_meta,
                }
            )
            # Duplicate entry with same SHA must be deduplicated cleanly
            episodes_manifest.append(
                {
                    "data_quality_status": "GOLD",
                    "raw_tactile_sha256": sha,
                    "npz_file": ep_npz,
                    "meta_file": ep_meta,
                }
            )
        zf.writestr(
            "manifest.json",
            json.dumps({"finger_names": list(src["finger_names"]), "episodes": episodes_manifest}),
        )

    cal_envs, uniq = mod.calibrate_envelopes(tmp_path, SHIPPED_V2_PATH, dates=("2026-12-28",))
    assert set(cal_envs.keys()) == set(model.class_names)
    for cls_name in model.class_names:
        assert uniq[cls_name] == 1, f"Expected deduplicated count 1 for {cls_name}, got {uniq[cls_name]}"
        assert cal_envs[cls_name]["n_views"] == 2  # 2F + 4F view
        assert 0.0 < cal_envs[cls_name]["max_ood_distance"] <= global_thr + 1e-6


def test_uncertain_blocks_enter_y_and_digits_1_9_hide_class_and_score_miss_in_eval_and_learn(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Findings #1 & #2:
    - After UNCERTAIN reveal, Enter/y is BLOCKED in both eval and learn modes (no EVAL CORRECT,
      no GOLD CONFIRM, no update_exploration call, no class leak).
    - Digits 1-9 in eval mode after UNCERTAIN print pred=uncertain (never the hidden bread class)
      and score as MISS (consistent with game mode), even when the chosen digit matches the hidden class.
    """
    from paxini_grip.blind_classifier import EMBED_DIM, BlindPrediction
    from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES

    manifest = _load_recorded_fixture_manifest()
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    finger_names, one_pinch = _recorded_npz_to_replay_frames(
        RECORDED_FIXTURE_DIR / entry["file"],
        entry["finger_names"],
        finger_indices=entry["top2_indices"],
        lead_idle=8,
        tail_idle=45,
    )
    probs = {c: 0.04 for c in DEFAULT_BAKERY_JOINT_CLASSES}
    probs["croissant|verified_fresh"] = 0.44
    probs["soft_bun|verified_fresh"] = 0.40
    pred_unc = BlindPrediction(
        predicted_class="croissant|verified_fresh",
        display_name="Fresh Croissant",
        confidence=0.44,
        probabilities=probs,
        is_ood=False,
        ood_distance=5.2,
        ood_threshold=21.334,
        qa_status="PASS",
        spoken_text="Fresh Croissant!",
        embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
        summary={
            "predicted_class_ood_distance": 5.2,
            "compliance_mm2_per_n": 24.0,
            "peak_fz_n": 2.4,
            "hysteresis_pct": 30.0,
            "springback_pct": 70.0,
        },
        source="tacnet_v2_spatial",
    )

    # --- A. Frozen eval mode: 'y' must be blocked, then '1' (croissant|verified_fresh) logs pred=uncertain & MISS ---
    recorded_eval: List[Dict[str, object]] = []
    orig_record = challenge_runner.EvaluationSessionTracker.record

    def _spy_record(self, **kwargs):
        row = orig_record(self, **kwargs)
        recorded_eval.append(dict(row))
        return row

    monkeypatch.setattr(challenge_runner.EvaluationSessionTracker, "record", _spy_record)
    monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict_frozen", lambda self, ep: pred_unc)
    monkeypatch.setattr(
        challenge_runner,
        "_connect_or_spawn_rerun",
        lambda rr_mod, app_id, *, spawn, no_viewer: rr_mod.init(app_id, spawn=False),
    )
    clock_eval = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_eval.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    worker_eval = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=one_pinch)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker_eval], specs, {n: (worker_eval, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    n_f = len(one_pinch)
    monkeypatch.setattr(
        challenge_runner,
        "_TerminalKeyReader",
        lambda: _ScriptedKeyReader({n_f - 18: "y", n_f - 10: "1"}, worker_eval),
    )
    rc_eval = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "unc_eval_state.npz",
        live_dataset_dir=tmp_path / "unc_eval_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=tmp_path / "unc_eval_telem.jsonl",
        frozen_eval=True,
    )
    assert rc_eval == 0
    out_eval = capsys.readouterr().out
    live_eval = out_eval[out_eval.index("[ABSTAIN"):]
    assert "[BLOCKED]" in live_eval
    assert "EVAL CORRECT" not in live_eval
    assert "[EVAL MISS] true=croissant|verified_fresh pred=uncertain" in live_eval
    assert "pred=croissant|verified_fresh" not in live_eval
    assert len(recorded_eval) == 1
    assert recorded_eval[0]["predicted_label"] == "uncertain"
    assert recorded_eval[0]["is_uncertain"] is True
    assert recorded_eval[0]["correct"] is False

    # --- B. Learn mode: Enter/y after UNCERTAIN must be blocked and NEVER call update_exploration ---
    update_calls: List[object] = []
    monkeypatch.setattr(
        challenge_runner.OnlineRecursiveAdapter,
        "predict",
        lambda self, ep: pred_unc,
    )
    monkeypatch.setattr(
        challenge_runner.OnlineRecursiveAdapter,
        "update_exploration",
        lambda self, *a, **kw: update_calls.append((a, kw)) or 1,
    )
    clock_learn = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_learn.monotonic)
    worker_learn = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=one_pinch)
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker_learn], specs, {n: (worker_learn, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(
        challenge_runner,
        "_TerminalKeyReader",
        lambda: _ScriptedKeyReader({n_f - 15: "\n"}, worker_learn),
    )
    learn_state_p = tmp_path / "unc_learn_state.npz"
    rc_learn = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=learn_state_p,
        live_dataset_dir=tmp_path / "unc_learn_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=1,
        telemetry_log_path=tmp_path / "unc_learn_telem.jsonl",
        mode="learn",
    )
    assert rc_learn == 0
    out_learn = capsys.readouterr().out
    live_learn = out_learn[out_learn.index("[ABSTAIN"):]
    assert "[BLOCKED]" in live_learn
    assert "[GOLD CONFIRM" not in live_learn
    assert "fresh croissant" not in live_learn.lower()
    assert update_calls == []
    assert not learn_state_p.exists()


def test_explore_and_multivote_interim_abstentions_hide_class_pct_and_stale_flags(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    """Findings #3, #4, #5:
    - Exploration interim touches (--explore / --game) update abstention flags on every touch
      (never leaving stale FRESH BREAD QA PASS from an earlier trial), hide class/runner-up/%/pp
      in interim terminal prints, low-confidence prompts, Rerun card, and probability bars.
    - Multi-vote interim touches (--votes 3) apply the full per-class envelope gate before printing
      or logging, so a high-confidence non-bread touch rejected by the per-class envelope never prints
      '[VOTE 1/3] Stale White Sandwich Bread (88.0%)' or class-specific limits like 9.42.
    """
    import re
    from types import SimpleNamespace
    from paxini_grip.blind_classifier import EMBED_DIM, BlindPrediction
    from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES

    manifest = _load_recorded_fixture_manifest()
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    finger_names, one_pinch = _recorded_npz_to_replay_frames(
        RECORDED_FIXTURE_DIR / entry["file"],
        entry["finger_names"],
        finger_indices=entry["top2_indices"],
        lead_idle=8,
        tail_idle=28,
    )

    def _mk(cls: str, disp: str, conf: float, second: str, second_conf: float, ood_d: float, comp: float, fz: float) -> BlindPrediction:
        rem = max(0.0, 1.0 - conf - second_conf)
        others = [c for c in DEFAULT_BAKERY_JOINT_CLASSES if c not in (cls, second)]
        probs = {c: rem / len(others) for c in others}
        probs[cls] = conf
        probs[second] = second_conf
        return BlindPrediction(
            predicted_class=cls,
            display_name=disp,
            confidence=conf,
            probabilities=probs,
            is_ood=False,
            ood_distance=ood_d,
            ood_threshold=21.334,
            qa_status="REJECT" if "stale" in cls else "PASS",
            spoken_text=f"{disp}!",
            embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
            summary={
                "predicted_class_ood_distance": ood_d,
                "compliance_mm2_per_n": comp,
                "peak_fz_n": fz,
                "hysteresis_pct": 35.0,
                "springback_pct": 65.0,
            },
            source="tacnet_v2_spatial",
        )

    pred_ok = _mk("croissant|verified_fresh", "Fresh Croissant", 0.92, "soft_bun|verified_fresh", 0.04, 4.5, 25.0, 2.5)
    pred_unc = _mk("croissant|verified_fresh", "Fresh Croissant", 0.44, "soft_bun|verified_fresh", 0.39, 5.1, 24.0, 2.4)
    pred_env_nb = _mk("white_sandwich_bread|verified_stale", "Stale White Sandwich Bread", 0.88, "white_sandwich_bread|verified_fresh", 0.05, 14.8, 3.0, 13.5)

    forbidden = [
        "croissant", "soft bun", "soft_bun", "white sandwich", "white_sandwich_bread",
        "verified_fresh", "verified_stale", "fresh bread", "qa pass", "percent", "%",
        "9.25", "9.42", "15.22", "11.08", "predicted-class limit",
    ]

    def _strip_chrome(md: str) -> str:
        return md.replace(challenge_runner.BLIND_BANNER_TEXT, "").split("### 1-Key Stage Controls", 1)[0]

    def _assert_clean(txt: str, ctx: str) -> None:
        low = txt.lower()
        for tok in forbidden:
            assert tok not in low, f"Leak {tok!r} in {ctx}: {txt!r}"
        assert not re.search(r"\b\d+(?:\.\d+)?\s*pp\b", low), f"Margin pp leak in {ctx}: {txt!r}"

    # --- A. Exploration path: Trial 1 accepted bread (2 touches), Trial 2 UNCERTAIN (3 touches) ---
    explore_docs: List[str] = []
    explore_bars: List[List[float]] = []

    class _SpyRR:
        def init(self, *a, **kw): return None
        def send_blueprint(self, *a, **kw): return None
        def set_time(self, *a, **kw): return None
        def SeriesLines(self, *a, **kw): return SimpleNamespace()
        def TextDocument(self, text, **kw): return SimpleNamespace(_text=str(text))
        def BarChart(self, vals): return SimpleNamespace(_bars=[float(v) for v in vals])
        def Scalars(self, val): return SimpleNamespace(_val=val)
        def Image(self, *a, **kw): return SimpleNamespace()
        def Points3D(self, *a, **kw): return SimpleNamespace()
        def Arrows3D(self, *a, **kw): return SimpleNamespace()
        def log(self, entity, obj, **kw):
            if entity == "challenge/reveal" and hasattr(obj, "_text"):
                explore_docs.append(obj._text)
            elif entity == "challenge/probabilities/bars" and hasattr(obj, "_bars"):
                explore_bars.append(obj._bars)

    monkeypatch.setattr(challenge_runner, "_import_rerun", lambda: (_SpyRR(), SimpleNamespace()))
    monkeypatch.setattr(challenge_runner, "_connect_or_spawn_rerun", lambda *a, **kw: None)
    monkeypatch.setattr(challenge_runner, "build_challenge_blueprint", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(challenge_runner, "log_finger_frame", lambda *a, **kw: None)

    exp_preds = iter([pred_ok, pred_ok, pred_unc, pred_unc, pred_unc])
    monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict_frozen", lambda self, ep: next(exp_preds))
    clock_e = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_e.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    worker_e = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=one_pinch * 5)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker_e], specs, {n: (worker_e, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker_e))

    rc_e = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "exp_interim_state.npz",
        live_dataset_dir=tmp_path / "exp_interim_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        explore=True,
        min_touches=2,
        max_touches=3,
        telemetry_log_path=tmp_path / "exp_interim_telem.jsonl",
        frozen_eval=True,
    )
    assert rc_e == 0
    out_e = capsys.readouterr().out
    # Isolate Trial 2 (starts after Trial 1's [REVEAL ...])
    trial2_out = out_e.split("[EXPLORE exp_002", 1)[1]
    assert "interim UNCERTAIN" in trial2_out
    assert "Low confidence — please SLIDE" in trial2_out
    assert "[ABSTAIN · UNCERTAIN" in trial2_out
    _assert_clean(trial2_out, "Trial 2 exploration interim + final stdout")
    # Every Trial 2 Rerun reveal card (last 3 logged cards: touch 1, touch 2, final reveal) must be clean!
    assert len(explore_docs) >= 6
    for idx, doc in enumerate(explore_docs[-3:]):
        _assert_clean(_strip_chrome(doc), f"Trial 2 exploration Rerun card #{idx}")
        assert "UNCERTAIN" in doc
    # All 3 Trial 2 bar-chart logs must be zeroed
    assert len(explore_bars) == 5
    for idx, b in enumerate(explore_bars[-3:]):
        assert all(v == 0.0 for v in b), f"Trial 2 exploration bar #{idx} leaked: {b}"

    # --- B. Multi-vote path (--votes 3): interim touches rejected by per-class envelope must NOT leak ---
    explore_docs.clear()
    explore_bars.clear()
    vote_preds = iter([pred_env_nb, pred_env_nb, pred_env_nb])
    monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict_frozen", lambda self, ep: next(vote_preds))
    clock_v = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock_v.monotonic)
    worker_v = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=one_pinch * 3)
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker_v], specs, {n: (worker_v, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    monkeypatch.setattr(challenge_runner, "_TerminalKeyReader", lambda: _ScriptedKeyReader({}, worker_v))

    rc_v = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=tmp_path / "vote_interim_state.npz",
        live_dataset_dir=tmp_path / "vote_interim_live",
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        votes=3,
        telemetry_log_path=tmp_path / "vote_interim_telem.jsonl",
        frozen_eval=True,
    )
    assert rc_v == 0
    out_v = capsys.readouterr().out
    live_v = out_v[out_v.index("[VOTE 1/3]"):]
    assert "[VOTE 1/3] NOT BREAD" in live_v
    assert "[VOTE 2/3] NOT BREAD" in live_v
    assert "[ABSTAIN · NOT BREAD" in live_v
    _assert_clean(live_v, "Multi-vote interim + final stdout")
    assert len(explore_docs) >= 4
    for idx, doc in enumerate(explore_docs[1:]):
        _assert_clean(_strip_chrome(doc), f"Multi-vote Rerun card #{idx}")
    assert len(explore_bars) == 3
    for idx, b in enumerate(explore_bars):
        assert all(v == 0.0 for v in b), f"Multi-vote bar #{idx} leaked: {b}"


@pytest.mark.parametrize("run_mode", ["learn", "eval"])
@pytest.mark.parametrize("multi_mode", ["explore", "votes"])
@pytest.mark.parametrize(
    "direction",
    [
        "abstain_then_good_bread",
        "accepted_bread_then_abstain",
        "accepted_bread_then_other_bread",
    ],
)
def test_cross_trial_interim_clears_pending_feedback_and_updates_display_flags(
    monkeypatch,
    tmp_path: Path,
    capsys,
    run_mode: str,
    multi_mode: str,
    direction: str,
):
    """Cross-trial regression guard for both learn & eval, explore & votes, and all directions:
    - Trial 1 completes and is left pending (no feedback pressed yet).
    - Trial 2 Touch 1 arrives (interim touch before Trial 2 completes).
    - Pressing 'y' or '1'/'2' during Trial 2 Touch 1 MUST NOT confirm/relabel/score Trial 1
      with Trial 2's prediction/flags or save Trial 1's captures as GOLD or EVAL CORRECT.
    - Rerun interim card MUST reflect Trial 2 Touch 1's fresh abstention/acceptance flags
      (never stale flags from Trial 1), hide pending-feedback prompts, and preserve leak freedom.
    """
    import re
    from types import SimpleNamespace
    from paxini_grip.blind_classifier import EMBED_DIM, BlindPrediction
    from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES

    manifest = _load_recorded_fixture_manifest()
    entry = next(e for e in manifest["fixtures"] if e["file"] == "croissant_fresh_4f.npz")
    finger_names, one_pinch = _recorded_npz_to_replay_frames(
        RECORDED_FIXTURE_DIR / entry["file"],
        entry["finger_names"],
        finger_indices=entry["top2_indices"],
        lead_idle=8,
        tail_idle=35,
    )

    def _mk(cls: str, disp: str, conf: float, second: str, second_conf: float, ood_d: float, comp: float, fz: float) -> BlindPrediction:
        rem = max(0.0, 1.0 - conf - second_conf)
        others = [c for c in DEFAULT_BAKERY_JOINT_CLASSES if c not in (cls, second)]
        probs = {c: rem / len(others) for c in others}
        probs[cls] = conf
        probs[second] = second_conf
        return BlindPrediction(
            predicted_class=cls,
            display_name=disp,
            confidence=conf,
            probabilities=probs,
            is_ood=False,
            ood_distance=ood_d,
            ood_threshold=21.334,
            qa_status="REJECT" if "stale" in cls else "PASS",
            spoken_text=f"{disp}!",
            embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
            summary={
                "predicted_class_ood_distance": ood_d,
                "compliance_mm2_per_n": comp,
                "peak_fz_n": fz,
                "hysteresis_pct": 35.0,
                "springback_pct": 65.0,
            },
            source="tacnet_v2_spatial",
        )

    pred_fresh = _mk("croissant|verified_fresh", "Fresh Croissant", 0.92, "soft_bun|verified_fresh", 0.04, 4.5, 25.0, 2.5)
    pred_stale = _mk("croissant|verified_stale", "Stale Croissant", 0.91, "soft_bun|verified_stale", 0.04, 4.6, 18.0, 3.0)
    pred_nb = _mk("white_sandwich_bread|verified_stale", "Stale White Sandwich Bread", 0.88, "white_sandwich_bread|verified_fresh", 0.05, 14.8, 3.0, 13.5)

    if direction == "abstain_then_good_bread":
        # Trial 1 (2 touches): NOT BREAD -> left pending; Trial 2 Touch 1: good Fresh Croissant (interim)
        pred_list = [pred_nb, pred_nb, pred_fresh]
        digit_key = "1"
    elif direction == "accepted_bread_then_abstain":
        # Trial 1 (2 touches): accepted Stale Croissant -> left pending; Trial 2 Touch 1: NOT BREAD (interim)
        pred_list = [pred_stale, pred_stale, pred_nb]
        digit_key = "2"
    else:
        # Trial 1 (2 touches): accepted Stale Croissant -> left pending; Trial 2 Touch 1: Fresh Croissant (interim)
        pred_list = [pred_stale, pred_stale, pred_fresh]
        digit_key = "1"

    pred_iter = iter(pred_list)
    if run_mode == "eval":
        monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict_frozen", lambda self, ep: next(pred_iter))
    else:
        monkeypatch.setattr(challenge_runner.OnlineRecursiveAdapter, "predict", lambda self, ep: next(pred_iter))

    update_calls: List[object] = []
    monkeypatch.setattr(
        challenge_runner.OnlineRecursiveAdapter,
        "update_exploration",
        lambda self, *a, **kw: update_calls.append((a, kw)) or 1,
    )
    eval_calls: List[Dict[str, object]] = []
    orig_record = challenge_runner.EvaluationSessionTracker.record

    def _spy_record(self, **kwargs):
        row = orig_record(self, **kwargs)
        eval_calls.append(dict(row))
        return row

    monkeypatch.setattr(challenge_runner.EvaluationSessionTracker, "record", _spy_record)

    logged_docs: List[str] = []
    logged_bars: List[List[float]] = []

    class _SpyRR:
        def init(self, *a, **kw): return None
        def send_blueprint(self, *a, **kw): return None
        def set_time(self, *a, **kw): return None
        def SeriesLines(self, *a, **kw): return SimpleNamespace()
        def TextDocument(self, text, **kw): return SimpleNamespace(_text=str(text))
        def BarChart(self, vals): return SimpleNamespace(_bars=[float(v) for v in vals])
        def Scalars(self, val): return SimpleNamespace(_val=val)
        def Image(self, *a, **kw): return SimpleNamespace()
        def Points3D(self, *a, **kw): return SimpleNamespace()
        def Arrows3D(self, *a, **kw): return SimpleNamespace()
        def log(self, entity, obj, **kw):
            if entity == "challenge/reveal" and hasattr(obj, "_text"):
                logged_docs.append(obj._text)
            elif entity == "challenge/probabilities/bars" and hasattr(obj, "_bars"):
                logged_bars.append(obj._bars)

    monkeypatch.setattr(challenge_runner, "_import_rerun", lambda: (_SpyRR(), SimpleNamespace()))
    monkeypatch.setattr(challenge_runner, "_connect_or_spawn_rerun", lambda *a, **kw: None)
    monkeypatch.setattr(challenge_runner, "build_challenge_blueprint", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(challenge_runner, "log_finger_frame", lambda *a, **kw: None)

    clock = _FakeClock()
    monkeypatch.setattr(challenge_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(challenge_runner.time, "sleep", lambda _s: None)
    all_frames = one_pinch * 3
    worker = _RecordedReplayBoardWorker(board_idx=0, finger_names=finger_names, frames=all_frames)
    specs = [(n, n.lower().replace("-", "_")) for n in finger_names]
    monkeypatch.setattr(
        challenge_runner,
        "_open_boards",
        lambda ports, baud, cal: ([worker], specs, {n: (worker, n) for n in finger_names}, {n: 85 for n in finger_names}),
    )
    # Schedule 'y' and digit_key right AFTER Trial 2 Touch 1 releases (near end of 3rd pinch)
    n_total = len(all_frames)
    monkeypatch.setattr(
        challenge_runner,
        "_TerminalKeyReader",
        lambda: _ScriptedKeyReader({n_total - 14: "y", n_total - 8: digit_key}, worker),
    )

    state_p = tmp_path / f"ct_{run_mode}_{multi_mode}_{direction}_state.npz"
    live_dir = tmp_path / f"ct_{run_mode}_{multi_mode}_{direction}_live"
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=SHIPPED_V2_PATH,
        online_state_path=state_p,
        live_dataset_dir=live_dir,
        blind=True,
        audio=False,
        spawn=False,
        no_viewer=False,
        explore=(multi_mode == "explore"),
        min_touches=2,
        max_touches=2,
        votes=(1 if multi_mode == "explore" else 2),
        telemetry_log_path=tmp_path / f"ct_{run_mode}_{multi_mode}_{direction}_telem.jsonl",
        mode=run_mode,
        frozen_eval=(run_mode == "eval"),
    )
    assert rc == 0
    out = capsys.readouterr().out

    # 1. Cross-trial safety: pressing 'y' and digit_key during Trial 2 Touch 1 MUST NEVER confirm/score/save Trial 1!
    assert update_calls == [], f"Cross-trial leak: update_exploration called on stale Trial 1 ({run_mode}/{multi_mode}/{direction})"
    assert eval_calls == [], f"Cross-trial leak: eval_tracker.record called on stale Trial 1 ({run_mode}/{multi_mode}/{direction})"
    assert not state_p.exists()
    assert "[GOLD CONFIRM" not in out
    assert "[GOLD CORRECTION" not in out
    assert "[EVAL CORRECT]" not in out
    assert "[EVAL MISS]" not in out

    # 2. Interim stale-flag display check on the final Rerun reveal card (Trial 2 Touch 1)
    assert len(logged_docs) >= 4
    interim_doc = logged_docs[-1]
    interim_body = interim_doc.replace(challenge_runner.BLIND_BANNER_TEXT, "").split("### 1-Key Stage Controls", 1)[0]
    assert "Awaiting 1-Key Feedback" not in interim_body
    assert "Log Ground Truth" not in interim_body
    if direction == "accepted_bread_then_abstain":
        assert "NOT BREAD" in interim_body
        assert "STALE BREAD (QA REJECT)" not in interim_body
        for leak_tok in ("croissant", "white sandwich", "white_sandwich_bread", "9.42", "15.22", "11.08", "%"):
            assert leak_tok not in interim_body.lower(), f"Leak {leak_tok!r} in interim abstention card: {interim_body!r}"
        assert not re.search(r"\b\d+(?:\.\d+)?\s*pp\b", interim_body.lower())
        assert all(v == 0.0 for v in logged_bars[-1])
    else:
        # Trial 2 Touch 1 is good Fresh Croissant -> stale NOT BREAD or Stale Croissant flags cleared!
        assert "Fresh Croissant" in interim_body
        assert "NOT BREAD" not in interim_body
        assert "Stale Croissant" not in interim_body
