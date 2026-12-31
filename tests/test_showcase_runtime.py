"""Unit & fixture tests for WS-E CES Showcase Runtime, Launcher & Failure Recovery.

CRITICAL TEST SAFETY GUARANTEES:
  - NEVER opens physical serial ports (/dev/cu.usbmodem*). All hardware discovery uses
    injected/mocked port listers, globs, and board probers.
  - All temporary test tactile fixtures are explicitly marked SYNTHETIC (never real
    recordings) and created under pytest's tmp_path.
  - Verifies 100% offline execution with zero network/webcam dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
from typing import Dict, List, Sequence

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    BlindPrediction,
    TacNet91Hz,
)
from paxini_grip.showcase_runtime import (
    DEFAULT_SHOWCASE_MODEL,
    REPLAY_LABEL,
    REPLAY_PROVENANCE,
    ActiveFingerConfig,
    IncompatibleOnlineStateError,
    ModelInvalidError,
    ModelMissingError,
    ReplayFixtureError,
    ReplayShowcaseDriver,
    ShowcaseFailureRecoveryManager,
    ShowcaseHealthState,
    VerifiedModelBundle,
    abbreviate_sha256,
    build_active_finger_config,
    compute_file_sha256,
    detect_glove_ports,
    format_replay_status_markdown,
    load_replay_fixture,
    load_verified_showcase_model,
    validate_online_state_compatibility,
    verify_offline_readiness,
)
from paxini_grip.tacnet_v2 import SPATIAL_TAXELS, TacNetV2
from paxini_grip.transport import PortInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_V2_MODEL = REPO_ROOT / DEFAULT_SHOWCASE_MODEL
SHIPPED_LEGACY_V1_MODEL = REPO_ROOT / "models" / "paper_bag_tacnet.npz"
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "launch_ces_showcase.sh"


def _write_synthetic_tactile_fixture(
    out_npz: Path,
    *,
    finger_names: Sequence[str],
    n_frames: int = 80,
    seed: int = 42,
    episode_id: str = "syn_ep_0001",
    write_meta: bool = True,
) -> Path:
    """Create a clearly-labelled SYNTHETIC 91 Hz tactile .npz fixture in tmp_path."""
    rng = np.random.default_rng(seed)
    n_f = len(finger_names)
    ts = np.arange(n_frames, dtype=np.float64) / 91.0
    env = np.sin(np.linspace(0.0, np.pi, n_frames)) ** 1.4
    tax = np.zeros((n_frames, n_f, SPATIAL_TAXELS, 3), dtype=np.int16)
    for fi in range(n_f):
        ids = np.arange(10 + fi * 5, 34 + fi * 5) % SPATIAL_TAXELS
        tax[:, fi, ids, 2] = np.rint(env[:, None] * (26.0 + rng.uniform(0.0, 12.0, size=(1, len(ids))))).astype(np.int16)
        tax[:, fi, ids, 0] = np.rint(env[:, None] * rng.uniform(-5.0, 5.0, size=(1, len(ids)))).astype(np.int16)
        tax[:, fi, ids, 1] = np.rint(env[:, None] * rng.uniform(-5.0, 5.0, size=(1, len(ids)))).astype(np.int16)

    wr = np.zeros((n_frames, n_f, 3), dtype=np.float32)
    wr[:, :, 2] = (env[:, None] * 2.4).astype(np.float32)
    wr[:, :, 0] = (env[:, None] * 0.35).astype(np.float32)
    met = np.zeros((n_frames, n_f, 3), dtype=np.float32)
    met[:, :, 0] = (env[:, None] * 60.0).astype(np.float32)
    met[:, :, 1] = (env[:, None] * 110.0).astype(np.float32)
    met[:, :, 2] = (env[:, None] * 0.35).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        timestamps_s=ts,
        tactile_taxels=tax,
        resultant_wrench=wr,
        contact_metrics=met,
    )
    if write_meta:
        meta_p = out_npz.with_name(f"{out_npz.stem}_meta.json")
        meta_p.write_text(
            json.dumps(
                {
                    "episode_id": episode_id,
                    "finger_names": list(finger_names),
                    "n_taxels_per_finger": SPATIAL_TAXELS,
                    "source_provenance": "synthetic_fixture",
                    "is_synthetic": True,
                    "synthetic_notice": "SYNTHETIC TEST FIXTURE — NOT A REAL RECORDING",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return out_npz


def _make_prediction(
    *,
    probs: Dict[str, float],
    is_ood: bool = False,
    ood_distance: float = 8.0,
    ood_threshold: float = 21.33,
) -> BlindPrediction:
    best_cls = max(probs, key=lambda k: probs[k])
    return BlindPrediction(
        predicted_class=best_cls,
        display_name=best_cls.replace("|", " ").title(),
        confidence=float(probs[best_cls]),
        probabilities=dict(probs),
        is_ood=is_ood,
        ood_distance=ood_distance,
        ood_threshold=ood_threshold,
        qa_status="UNKNOWN" if is_ood else ("PASS" if "fresh" in best_cls else "REJECT"),
        spoken_text="test",
        embedding=np.zeros((EMBED_DIM,), dtype=np.float32),
        summary={"peak_fz_n": 2.4},
        source="tacnet_v2_spatial",
    )


# ---------------------------------------------------------------------------
# 1. Explicit Verified Model Selection & Rejection Tests (Scenarios 5 & 6)
# ---------------------------------------------------------------------------


def test_verified_shipped_bakery_tacnet_v2_loads_with_checksum_and_self_test():
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL)
    assert isinstance(bundle.model, TacNetV2)
    assert bundle.model_generation == 5
    assert bundle.self_test_passed is True
    assert bundle.self_test_latency_ms >= 0.0
    assert len(bundle.sha256) == 64
    assert bundle.sha256_short == abbreviate_sha256(bundle.sha256, 12)
    assert bundle.sha256 == compute_file_sha256(SHIPPED_V2_MODEL)
    assert bundle.supported_finger_counts == (2, 4)
    assert len(bundle.class_names) == 6

    # Checksum prefix match succeeds
    bundle_pinned = load_verified_showcase_model(SHIPPED_V2_MODEL, expected_sha256=bundle.sha256_short)
    assert bundle_pinned.sha256 == bundle.sha256


def test_missing_model_rejected_without_silent_fallback(tmp_path: Path):
    missing = tmp_path / "does_not_exist.npz"
    with pytest.raises(ModelMissingError) as exc_info:
        load_verified_showcase_model(missing)
    assert exc_info.value.code == "MODEL_MISSING"
    assert "silent fallback" in exc_info.value.message.lower()


def test_invalid_corrupt_nan_legacy_bootstrap_and_checksum_mismatch_rejected(tmp_path: Path):
    # 1) Legacy paper_bag_tacnet.npz is refused (no silent legacy substitution)
    with pytest.raises(ModelInvalidError) as legacy_exc:
        load_verified_showcase_model(SHIPPED_LEGACY_V1_MODEL)
    assert legacy_exc.value.code == "LEGACY_MODEL_REFUSED"

    # 2) Corrupt / truncated archive
    corrupt_npz = tmp_path / "corrupt_model.npz"
    corrupt_npz.write_bytes(b"not-a-valid-zip-or-npz-file")
    with pytest.raises(ModelInvalidError) as corrupt_exc:
        load_verified_showcase_model(corrupt_npz)
    assert corrupt_exc.value.code == "MODEL_CORRUPT_ARCHIVE"

    # 3) SHA-256 checksum mismatch
    with pytest.raises(ModelInvalidError) as sha_exc:
        load_verified_showcase_model(SHIPPED_V2_MODEL, expected_sha256="deadbeef0000")
    assert sha_exc.value.code == "MODEL_CHECKSUM_MISMATCH"

    # 4) Corrupt metadata JSON next to a valid .npz
    valid_copy = tmp_path / "bad_meta_model.npz"
    valid_copy.write_bytes(SHIPPED_V2_MODEL.read_bytes())
    (tmp_path / "bad_meta_model_meta.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ModelInvalidError) as meta_exc:
        load_verified_showcase_model(valid_copy)
    assert meta_exc.value.code == "MODEL_META_CORRUPT"

    # 5) NaN weight tensor inside a TacNetV2 archive
    nan_copy = tmp_path / "nan_model.npz"
    with np.load(SHIPPED_V2_MODEL, allow_pickle=False) as orig:
        arrays = {k: np.array(orig[k]) for k in orig.files}
    arrays["head_w"][0, 0] = np.nan
    np.savez(nan_copy, **arrays)
    with pytest.raises(ModelInvalidError) as nan_exc:
        load_verified_showcase_model(nan_copy)
    assert nan_exc.value.code == "MODEL_CORRUPT_ARCHIVE"

    # 6) Gen-0 bootstrap model refused even if legacy v1 allowed
    boot_path = tmp_path / "bootstrap_gen0.npz"
    TacNet91Hz.create_bootstrap_model().save(boot_path)
    with pytest.raises(ModelInvalidError) as boot_exc:
        load_verified_showcase_model(boot_path, allow_legacy_v1=True)
    assert boot_exc.value.code == "BOOTSTRAP_MODEL_REFUSED"


# ---------------------------------------------------------------------------
# 2. Incompatible Online State Rejection Tests (Scenario 7)
# ---------------------------------------------------------------------------


def _write_online_state(
    path: Path,
    *,
    meta: dict,
    n_samples: int = 2,
    phi_dim: int = EMBED_DIM + PHYS_FEATURE_DIM,
    z_dim: int = EMBED_DIM,
) -> Path:
    np.savez_compressed(
        path,
        sample_phis=np.zeros((n_samples, phi_dim), dtype=np.float32),
        sample_zs=np.zeros((n_samples, z_dim), dtype=np.float32),
        state_json=np.array(json.dumps(meta), dtype=np.str_),
    )
    return path


def test_incompatible_online_state_rejected_fail_closed(tmp_path: Path):
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)

    # Absent state file is allowed cleanly
    absent = validate_online_state_compatibility(tmp_path / "missing_state.npz", bundle, strict=True)
    assert absent.present is False and absent.compatible is True

    # 1) Corrupt archive
    corrupt = tmp_path / "corrupt_state.npz"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(IncompatibleOnlineStateError) as e1:
        validate_online_state_compatibility(corrupt, bundle, strict=True)
    assert e1.value.code == "ONLINE_STATE_CORRUPT"

    # 2) Missing backbone_fingerprint
    no_fp = _write_online_state(
        tmp_path / "no_fp.npz",
        meta={"base_classes": list(bundle.class_names), "sample_meta": []},
    )
    with pytest.raises(IncompatibleOnlineStateError) as e2:
        validate_online_state_compatibility(no_fp, bundle, strict=True)
    assert e2.value.code == "ONLINE_STATE_MISSING_FINGERPRINT"

    # 3) Wrong backbone_fingerprint
    bad_fp = _write_online_state(
        tmp_path / "bad_fp.npz",
        meta={
            "backbone_fingerprint": "0" * 64,
            "base_classes": list(bundle.class_names),
            "sample_meta": [],
        },
    )
    with pytest.raises(IncompatibleOnlineStateError) as e3:
        validate_online_state_compatibility(bad_fp, bundle, strict=True)
    assert e3.value.code == "ONLINE_STATE_FINGERPRINT_MISMATCH"

    # 4) Base class list mismatch
    bad_cls = _write_online_state(
        tmp_path / "bad_cls.npz",
        meta={
            "backbone_fingerprint": bundle.backbone_fingerprint,
            "base_classes": ["flaky_croissant", "fake_foam"],
            "sample_meta": [],
        },
    )
    with pytest.raises(IncompatibleOnlineStateError) as e4:
        validate_online_state_compatibility(bad_cls, bundle, strict=True)
    assert e4.value.code == "ONLINE_STATE_CLASS_MISMATCH"

    # 5) Bad phi dimension
    bad_shape = _write_online_state(
        tmp_path / "bad_shape.npz",
        meta={
            "backbone_fingerprint": bundle.backbone_fingerprint,
            "base_classes": list(bundle.class_names),
            "sample_meta": [],
        },
        phi_dim=16,
    )
    with pytest.raises(IncompatibleOnlineStateError) as e5:
        validate_online_state_compatibility(bad_shape, bundle, strict=True)
    assert e5.value.code == "ONLINE_STATE_SHAPE_MISMATCH"

    # 6) Out-of-vocabulary sample label
    bad_vocab = _write_online_state(
        tmp_path / "bad_vocab.npz",
        meta={
            "backbone_fingerprint": bundle.backbone_fingerprint,
            "base_classes": list(bundle.class_names),
            "enrolled_classes": [],
            "sample_meta": [{"label": "unknown_legacy_sku", "weight": 1.0}],
        },
        n_samples=1,
    )
    with pytest.raises(IncompatibleOnlineStateError) as e6:
        validate_online_state_compatibility(bad_vocab, bundle, strict=True)
    assert e6.value.code == "ONLINE_STATE_VOCAB_MISMATCH"

    # 7) Matching compatible state succeeds
    ok_state = _write_online_state(
        tmp_path / "ok_state.npz",
        meta={
            "backbone_fingerprint": bundle.backbone_fingerprint,
            "base_classes": list(bundle.class_names),
            "enrolled_classes": [],
            "online_updates": 1,
            "sample_meta": [{"label": bundle.class_names[0], "weight": 1.0}],
        },
        n_samples=1,
    )
    res_ok = validate_online_state_compatibility(ok_state, bundle, strict=True)
    assert res_ok.present is True and res_ok.compatible is True and res_ok.online_updates == 1


# ---------------------------------------------------------------------------
# 3. Dynamic Auto Glove Detection (2F, 4F, Disconnected & Unexpected Finger Count)
# ---------------------------------------------------------------------------


def test_auto_glove_detection_disconnected_2f_4f_and_unexpected():
    # A) Disconnected (Bluetooth/debug ports ignored; empty glob)
    det_none = detect_glove_ports(
        port_lister=lambda: [
            PortInfo("/dev/cu.Bluetooth-Incoming-Port", "Bluetooth", "BTHENUM"),
            PortInfo("/dev/cu.debug-console", "Debug", ""),
        ],
        glob_fn=lambda _pat: [],
    )
    assert det_none.connected is False
    assert det_none.ports == ()
    assert det_none.finger_config.n_fingers == 0
    assert det_none.finger_config.config_label == "disconnected"
    assert "--replay" in det_none.recovery_hint

    # B) YC's 2-finger glove (Index-Tip + Middle-Tip, 85 taxels each)
    yc_port = "/dev/cu.usbmodem2101"
    det_2f = detect_glove_ports(
        port_lister=lambda: [
            PortInfo("/dev/cu.Bluetooth-Incoming-Port", "Bluetooth", "BTHENUM"),
            PortInfo(yc_port, "Paxini__Adapter", "USB VID:PID=28E9:018A"),
        ],
        board_prober=lambda p: {
            "firmware": "ADAPTER_FW02.40",
            "finger_names": ["Index-Tip", "Middle-Tip"],
            "taxel_counts": {"Index-Tip": 85, "Middle-Tip": 85},
        },
    )
    assert det_2f.connected is True
    assert det_2f.ports == (yc_port,)
    assert det_2f.confirmed_paxini_ports == (yc_port,)
    assert det_2f.finger_config.n_fingers == 2
    assert det_2f.finger_config.finger_names == ("Index-Tip", "Middle-Tip")
    assert det_2f.finger_config.taxel_counts == {"Index-Tip": 85, "Middle-Tip": 85}
    assert det_2f.finger_config.is_supported is True
    assert det_2f.finger_config.dome_panel_count == 2
    assert det_2f.finger_config.display_banner == "2 fingers · Index-Tip, Middle-Tip · 85 taxels each"

    # C) Indonesian 4-finger glove (2 boards x 2 fingers = 4 x 85 taxels)
    indo_ports = {
        "/dev/cu.usbmodem1101": {
            "firmware": "ADAPTER_FW02.40",
            "finger_names": ["Thumb-Tip", "Index-Tip"],
            "taxel_counts": {"Thumb-Tip": 85, "Index-Tip": 85},
        },
        "/dev/cu.usbmodem1102": {
            "firmware": "ADAPTER_FW02.40",
            "finger_names": ["Middle-Tip", "Ring-Tip"],
            "taxel_counts": {"Middle-Tip": 85, "Ring-Tip": 85},
        },
    }
    det_4f = detect_glove_ports(
        port_lister=lambda: [
            PortInfo("/dev/cu.usbmodem1101", "Paxini__Adapter", "USB VID:PID=28E9:018A"),
            PortInfo("/dev/cu.usbmodem1102", "Paxini__Adapter", "USB VID:PID=28E9:018A"),
        ],
        board_prober=lambda p: indo_ports[p],
    )
    assert det_4f.connected is True
    assert len(det_4f.ports) == 2
    assert det_4f.finger_config.n_fingers == 4
    assert det_4f.finger_config.finger_names == ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    assert det_4f.finger_config.total_taxels == 340
    assert det_4f.finger_config.is_supported is True
    assert det_4f.finger_config.dome_panel_count == 4
    assert det_4f.finger_config.display_banner == "4 fingers · Thumb-Tip, Index-Tip, Middle-Tip, Ring-Tip · 85 taxels each"

    # D) Unexpected finger count (e.g. 3 fingers due to a loose FPC cable)
    det_3f = detect_glove_ports(
        port_lister=lambda: [
            PortInfo("/dev/cu.usbmodem3101", "Paxini__Adapter", "USB VID:PID=28E9:018A"),
            PortInfo("/dev/cu.usbmodem3102", "Paxini__Adapter", "USB VID:PID=28E9:018A"),
        ],
        board_prober=lambda p: (
            {"finger_names": ["Thumb-Tip", "Index-Tip"], "taxel_counts": {"Thumb-Tip": 85, "Index-Tip": 85}}
            if p.endswith("3101")
            else {"finger_names": ["Middle-Tip"], "taxel_counts": {"Middle-Tip": 85}}
        ),
    )
    assert det_3f.connected is True
    assert det_3f.finger_config.n_fingers == 3
    assert det_3f.finger_config.is_supported is False
    assert "UNEXPECTED" in det_3f.finger_config.display_banner
    assert any("Unexpected glove configuration" in w for w in det_3f.warnings)

    # E) macOS /dev/cu.usbmodem* glob fallback (injectable, never touches real /dev)
    det_glob = detect_glove_ports(
        port_lister=lambda: [],
        glob_fn=lambda pat: ["/dev/cu.usbmodemFAKE99"] if "usbmodem" in pat else [],
    )
    assert det_glob.connected is True
    assert det_glob.ports == ("/dev/cu.usbmodemFAKE99",)


# ---------------------------------------------------------------------------
# 4. Replay Loader & Driver (REPLAY Tagging + Separate 2F/4F Reporting)
# ---------------------------------------------------------------------------


def test_replay_driver_stamps_replay_provenance_and_reports_2f_and_4f_separately(tmp_path: Path):
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL)

    # Create a clearly-labelled SYNTHETIC dataset containing BOTH 2F (YC) and 4F (Indonesian) fixtures
    ds_dir = tmp_path / "synthetic_dual_config_ds"
    ep_2f_path = _write_synthetic_tactile_fixture(
        ds_dir / "episodes" / "syn_2f_001.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        seed=10,
        episode_id="syn_2f_001",
    )
    ep_4f_path = _write_synthetic_tactile_fixture(
        ds_dir / "episodes" / "syn_4f_001.npz",
        finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"),
        seed=20,
        episode_id="syn_4f_001",
    )
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "task": "synthetic_test_replay",
                "episodes": [
                    {"episode_id": "syn_2f_001", "npz_path": "episodes/syn_2f_001.npz"},
                    {"episode_id": "syn_4f_001", "npz_path": "episodes/syn_4f_001.npz"},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert ep_2f_path.exists() and ep_4f_path.exists()

    episodes = load_replay_fixture(ds_dir)
    assert len(episodes) == 2
    assert episodes[0].finger_config.display_banner == "2 fingers · Index-Tip, Middle-Tip · 85 taxels each"
    assert episodes[1].finger_config.display_banner == "4 fingers · Thumb-Tip, Index-Tip, Middle-Tip, Ring-Tip · 85 taxels each"
    for ep in episodes:
        assert ep.is_replay is True
        assert ep.is_synthetic is True
        assert ep.source_provenance == REPLAY_PROVENANCE
        assert ep.replay_label == REPLAY_LABEL
        assert "SYNTHETIC" in ep.replay_banner

    seen_frames = []
    driver = ReplayShowcaseDriver(bundle, mode="blind")
    result = driver.run_episodes(
        episodes,
        speed=0.0,
        log_to_rerun=True,
        no_viewer=True,
        on_frame=seen_frames.append,
    )

    assert result.is_replay is True
    assert result.source_provenance == REPLAY_PROVENANCE
    assert result.replay_label == REPLAY_LABEL
    assert result.logged_to_rerun is True
    assert result.total_frames_replayed == 160
    assert len(seen_frames) == 160
    assert all(f.is_replay is True and f.source_provenance == REPLAY_PROVENANCE for f in seen_frames)

    # Separate reporting per configuration (2-finger vs 4-finger)
    assert set(result.by_configuration.keys()) == {"2-finger", "4-finger"}
    assert result.by_configuration["2-finger"]["n_fingers"] == 2
    assert result.by_configuration["2-finger"]["dome_panel_count"] == 2
    assert result.by_configuration["2-finger"]["episode_ids"] == ["syn_2f_001"]
    assert result.by_configuration["2-finger"]["synthetic_count"] == 1
    assert result.by_configuration["4-finger"]["n_fingers"] == 4
    assert result.by_configuration["4-finger"]["dome_panel_count"] == 4
    assert result.by_configuration["4-finger"]["episode_ids"] == ["syn_4f_001"]
    assert result.by_configuration["4-finger"]["synthetic_count"] == 1

    # Rerun markdown card surfaces REPLAY, SYNTHETIC, and active finger configuration prominently
    md = format_replay_status_markdown(mode="blind", bundle=bundle, episode=episodes[0], outcome=result.outcomes[0])
    assert "[REPLAY]" in md
    assert "SYNTHETIC TEST FIXTURE" in md
    assert "2 fingers · Index-Tip, Middle-Tip · 85 taxels each" in md
    assert bundle.sha256_short in md


def test_replay_loader_rejects_missing_or_corrupt_fixture(tmp_path: Path):
    with pytest.raises(ReplayFixtureError):
        load_replay_fixture(tmp_path / "missing.npz")

    bad_ext = tmp_path / "fixture.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ReplayFixtureError):
        load_replay_fixture(bad_ext)


# ---------------------------------------------------------------------------
# 5. Offline Readiness (Scenario 8 — Zero Network & Zero Webcam)
# ---------------------------------------------------------------------------


def test_offline_readiness_requires_zero_network_or_webcam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Block all outbound socket attempts to prove zero internet dependency
    def _deny_network(*args, **kwargs):
        raise OSError("Network disabled for offline verification")

    monkeypatch.setattr(socket, "create_connection", _deny_network)

    fx = _write_synthetic_tactile_fixture(
        tmp_path / "syn_2f.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_2f",
    )
    report = verify_offline_readiness(
        mode="blind",
        model_path=SHIPPED_V2_MODEL,
        replay_fixture=fx,
        require_rerun_cli=False,
    )
    assert report.ready is True
    assert report.offline_mode_enforced is True
    assert report.camera_disabled is True
    assert report.cloud_sync_disabled is True
    assert report.is_replay is True
    assert report.replay_episode_count == 1
    assert report.model_ok is True


# ---------------------------------------------------------------------------
# 6. Failure-Recovery Handlers (All 13 Section 37 Scenarios + Config Mismatch)
# ---------------------------------------------------------------------------


def test_failure_recovery_scenarios_01_02_03_disconnect_and_reconnect():
    mgr = ShowcaseFailureRecoveryManager(drift_threshold_n=0.25)

    # Scenario 1: Disconnected before launch
    det_none = detect_glove_ports(port_lister=lambda: [], glob_fn=lambda _: [])
    act1 = mgr.handle_glove_disconnected_before_launch(det_none)
    assert act1.scenario_id == 1
    assert act1.state == ShowcaseHealthState.GLOVE_DISCONNECTED
    assert act1.can_continue is False

    # Scenario 2: Disconnected during recording
    act2 = mgr.handle_glove_disconnected_mid_recording(
        port="/dev/cu.usbmodem2101",
        error="SerialException: device disconnected",
        in_flight_frames=43,
    )
    assert act2.scenario_id == 2
    assert act2.state == ShowcaseHealthState.RECONNECTING
    assert act2.discard_in_flight_episode is True
    assert act2.requires_recalibration is True
    assert mgr.discarded_episodes == 1

    # Scenario 3A: Reconnected with clean baseline
    det_2f = detect_glove_ports(
        port_lister=lambda: [PortInfo("/dev/cu.usbmodem2101", "Paxini__Adapter", "USB VID:PID=28E9:018A")],
        board_prober=lambda _: {
            "finger_names": ["Index-Tip", "Middle-Tip"],
            "taxel_counts": {"Index-Tip": 85, "Middle-Tip": 85},
        },
    )
    act3_clean = mgr.handle_glove_reconnected(
        det_2f,
        resting_forces_n={"Index-Tip": (0.0, 0.0, 0.05), "Middle-Tip": (0.0, 0.0, 0.02)},
        prior_baseline_n={"Index-Tip": (0.0, 0.0, 0.0), "Middle-Tip": (0.0, 0.0, 0.0)},
        expected_ports=["/dev/cu.usbmodem2101"],
    )
    assert act3_clean.scenario_id == 3
    assert act3_clean.state == ShowcaseHealthState.LIVE
    assert act3_clean.requires_recalibration is False

    # Scenario 3B: Reconnected with drifted baseline -> requires recalibration
    act3_drift = mgr.handle_glove_reconnected(
        det_2f,
        resting_forces_n={"Index-Tip": (0.0, 0.0, 0.65), "Middle-Tip": (0.0, 0.0, 0.02)},
        prior_baseline_n={"Index-Tip": (0.0, 0.0, 0.0), "Middle-Tip": (0.0, 0.0, 0.0)},
        expected_ports=["/dev/cu.usbmodem2101"],
    )
    assert act3_drift.requires_recalibration is True
    assert "RE-ZERO REQUIRED" in act3_drift.banner_title


def test_failure_recovery_scenario_04_rerun_viewer_closed_respawn_and_budget():
    mgr = ShowcaseFailureRecoveryManager(max_viewer_respawns=2)

    # First close -> respawn succeeds
    act_ok = mgr.handle_rerun_viewer_closed(respawn_fn=lambda: True)
    assert act_ok.scenario_id == 4
    assert act_ok.state == ShowcaseHealthState.LIVE
    assert act_ok.can_continue is True

    # Second close -> respawn fails
    act_fail = mgr.handle_rerun_viewer_closed(respawn_fn=lambda: False)
    assert act_fail.state == ShowcaseHealthState.VIEWER_CLOSED
    assert act_fail.requires_viewer_respawn is True

    # Third close -> budget exhausted (can_continue=False)
    act_exhausted = mgr.handle_rerun_viewer_closed(respawn_fn=lambda: True)
    assert act_exhausted.state == ShowcaseHealthState.VIEWER_CLOSED
    assert act_exhausted.can_continue is False
    assert mgr.viewer_respawn_count == 2


def test_failure_recovery_scenarios_05_06_07_08_startup_and_offline(tmp_path: Path):
    mgr = ShowcaseFailureRecoveryManager()

    act5 = mgr.handle_missing_model(ModelMissingError("MODEL_MISSING", "missing"))
    assert act5.scenario_id == 5 and act5.can_continue is False

    act6 = mgr.handle_invalid_model(ModelInvalidError("MODEL_CORRUPT_ARCHIVE", "corrupt"))
    assert act6.scenario_id == 6 and act6.can_continue is False

    act7 = mgr.handle_incompatible_online_state(
        IncompatibleOnlineStateError("ONLINE_STATE_FINGERPRINT_MISMATCH", "mismatch")
    )
    assert act7.scenario_id == 7 and act7.can_continue is False

    fx = _write_synthetic_tactile_fixture(tmp_path / "s8.npz", finger_names=("Index-Tip", "Middle-Tip"))
    rep = verify_offline_readiness(model_path=SHIPPED_V2_MODEL, replay_fixture=fx, require_rerun_cli=False)
    act8 = mgr.handle_offline_no_internet(rep)
    assert act8.scenario_id == 8 and act8.can_continue is True and act8.state == ShowcaseHealthState.REPLAY


def test_failure_recovery_scenario_09_sensor_drift_ignores_active_pinch():
    mgr = ShowcaseFailureRecoveryManager(drift_threshold_n=0.25, drift_streak_frames=5)
    baseline = {"Index-Tip": (0.0, 0.0, 0.0), "Middle-Tip": (0.0, 0.0, 0.0)}

    # Active pinch (hot taxels -> is_fingertip_contact True) MUST NOT trigger drift
    loaded_taxels = [(0, 0, 8)] * 10 + [(0, 0, 0)] * 75
    for _ in range(10):
        res = mgr.evaluate_sensor_drift(
            {"Index-Tip": (0.0, 0.0, 0.90), "Middle-Tip": (0.0, 0.0, 0.85)},
            baseline,
            distributed_lsb={"Index-Tip": loaded_taxels, "Middle-Tip": loaded_taxels},
        )
        assert res is None

    # Persistent unloaded resting offset (taxels idle = 0, Fz = 0.45 N) DOES trigger drift
    idle_taxels = [(0, 0, 0)] * 85
    triggered = None
    for _ in range(5):
        triggered = mgr.evaluate_sensor_drift(
            {"Index-Tip": (0.0, 0.0, 0.45), "Middle-Tip": (0.0, 0.0, 0.02)},
            baseline,
            distributed_lsb={"Index-Tip": idle_taxels, "Middle-Tip": idle_taxels},
        )
    assert triggered is not None
    assert triggered.scenario_id == 9
    assert triggered.state == ShowcaseHealthState.SENSOR_DRIFT_WARN
    assert triggered.requires_recalibration is True
    assert triggered.details["drifted_fingers"] == ["Index-Tip"]

    mgr.clear_drift_after_rezero()
    assert mgr.state == ShowcaseHealthState.LIVE


def test_failure_recovery_scenario_10_incomplete_release():
    mgr = ShowcaseFailureRecoveryManager(incomplete_release_timeout_s=10.0)
    active_taxels = [(0, 0, 6)] * 8 + [(0, 0, 0)] * 77
    forces = {"Index-Tip": (0.0, 0.0, 1.2), "Middle-Tip": (0.0, 0.0, 1.1)}
    dist = {"Index-Tip": active_taxels, "Middle-Tip": active_taxels}

    assert mgr.evaluate_incomplete_release(forces, dist, contact_duration_s=2.5) is None
    act10 = mgr.evaluate_incomplete_release(forces, dist, contact_duration_s=12.5)
    assert act10 is not None
    assert act10.scenario_id == 10
    assert act10.state == ShowcaseHealthState.INCOMPLETE_RELEASE
    assert act10.discard_in_flight_episode is True


def test_failure_recovery_scenarios_11_and_12_ood_and_uncertain():
    mgr = ShowcaseFailureRecoveryManager(min_confidence=0.50, min_margin_pp=10.0)

    # Scenario 11: Unexpected / OOD object
    ood_pred = _make_prediction(
        probs={"croissant|verified_fresh": 0.80, "soft_bun|verified_fresh": 0.20},
        is_ood=True,
        ood_distance=35.0,
        ood_threshold=21.33,
    )
    act11 = mgr.evaluate_prediction_outcome(ood_pred)
    assert act11 is not None and act11.scenario_id == 11 and act11.state == ShowcaseHealthState.OOD_UNKNOWN

    # Scenario 12A: Low top-1 confidence (< 50%)
    low_conf = _make_prediction(
        probs={
            "croissant|verified_fresh": 0.42,
            "soft_bun|verified_fresh": 0.30,
            "white_sandwich_bread|verified_fresh": 0.28,
        },
        is_ood=False,
    )
    act12a = mgr.evaluate_prediction_outcome(low_conf)
    assert act12a is not None and act12a.scenario_id == 12 and act12a.state == ShowcaseHealthState.UNCERTAIN_PREDICTION

    # Scenario 12B: Narrow top-2 margin (< 10 pp) even when top-1 >= 50%
    narrow_margin = _make_prediction(
        probs={"croissant|verified_fresh": 0.53, "croissant|verified_stale": 0.47},
        is_ood=False,
    )
    act12b = mgr.evaluate_prediction_outcome(narrow_margin)
    assert act12b is not None and act12b.scenario_id == 12 and act12b.details["margin_pp"] < 10.0

    # Confident in-distribution prediction returns None (no recovery alert)
    confident = _make_prediction(
        probs={"croissant|verified_fresh": 0.88, "soft_bun|verified_fresh": 0.12},
        is_ood=False,
    )
    assert mgr.evaluate_prediction_outcome(confident) is None


def test_failure_recovery_scenario_13_application_restart_recovery(tmp_path: Path):
    mgr = ShowcaseFailureRecoveryManager()
    ckpt = tmp_path / "checkpoint.json"

    # Fresh start without prior checkpoint
    a_fresh = mgr.recover_after_restart(ckpt, expected_model_sha256="abc123")
    assert a_fresh.scenario_id == 13 and a_fresh.details["restored"] is False

    # Save and recover cleanly with matching SHA
    mgr.save_restart_checkpoint(
        ckpt,
        mode="blind",
        model_sha256="abc123",
        is_replay=False,
        completed_trials=7,
        last_ports=["/dev/cu.usbmodem2101"],
    )
    a_ok = mgr.recover_after_restart(ckpt, expected_model_sha256="abc123")
    assert a_ok.scenario_id == 13
    assert a_ok.details["restored"] is True
    assert a_ok.details["model_match"] is True
    assert a_ok.details["prior_completed_trials"] == 7
    assert a_ok.requires_recalibration is True

    # Corrupt checkpoint does not crash startup
    ckpt.write_text("{corrupt", encoding="utf-8")
    a_corrupt = mgr.recover_after_restart(ckpt, expected_model_sha256="abc123")
    assert a_corrupt.scenario_id == 13 and a_corrupt.can_continue is True and a_corrupt.details["restored"] is False


def test_failure_recovery_scenario_14_configuration_mismatch_and_unexpected_fingers():
    mgr = ShowcaseFailureRecoveryManager()
    bundle_gen5 = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)

    cfg_2f = build_active_finger_config(["Index-Tip", "Middle-Tip"], {"Index-Tip": 85, "Middle-Tip": 85})
    cfg_4f = build_active_finger_config(
        ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"],
        {"Thumb-Tip": 85, "Index-Tip": 85, "Middle-Tip": 85, "Ring-Tip": 85},
    )
    cfg_3f = build_active_finger_config(
        ["Thumb-Tip", "Index-Tip", "Middle-Tip"],
        {"Thumb-Tip": 85, "Index-Tip": 85, "Middle-Tip": 85},
    )

    # Gen 5 multi-view supports both 2F and 4F cleanly
    assert mgr.handle_configuration_mismatch(bundle_gen5, cfg_2f) is None
    assert mgr.handle_configuration_mismatch(bundle_gen5, cfg_4f) is None

    # Unexpected 3-finger count triggers CONFIGURATION_MISMATCH
    act_3f = mgr.handle_configuration_mismatch(bundle_gen5, cfg_3f)
    assert act_3f is not None
    assert act_3f.scenario_id == 14
    assert act_3f.state == ShowcaseHealthState.CONFIGURATION_MISMATCH
    assert act_3f.can_continue is False

    # Model expecting ONLY 4F paired with YC's 2F glove triggers CONFIGURATION_MISMATCH
    bundle_4f_only = VerifiedModelBundle(
        model=bundle_gen5.model,
        model_path=bundle_gen5.model_path,
        meta_path=bundle_gen5.meta_path,
        sha256=bundle_gen5.sha256,
        sha256_short=bundle_gen5.sha256_short,
        backbone_fingerprint=bundle_gen5.backbone_fingerprint,
        architecture=bundle_gen5.architecture,
        schema=bundle_gen5.schema,
        model_generation=4,
        class_names=bundle_gen5.class_names,
        supported_finger_counts=(4,),
        self_test_passed=True,
        self_test_latency_ms=1.0,
    )
    act_mismatch = mgr.handle_configuration_mismatch(bundle_4f_only, cfg_2f)
    assert act_mismatch is not None
    assert act_mismatch.scenario_id == 14
    assert act_mismatch.details["model_finger_mismatch"] is True
    assert act_mismatch.can_continue is False


# ---------------------------------------------------------------------------
# 7. One-Click macOS Launch Script End-to-End Offline Tests
# ---------------------------------------------------------------------------


def test_launch_ces_showcase_script_help_replay_and_refusals(tmp_path: Path):
    assert LAUNCHER_SCRIPT.exists()

    # --help works without an activated virtualenv
    res_help = subprocess.run(
        ["bash", str(LAUNCHER_SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_help.returncode == 0
    assert "--mode blind|inspect|explore" in res_help.stdout
    assert "--replay" in res_help.stdout

    # Headless offline REPLAY check-only & run with clearly-labelled SYNTHETIC 2F fixture
    fx_2f = _write_synthetic_tactile_fixture(
        tmp_path / "syn_yc_2f.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_yc_2f",
    )
    res_check = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SCRIPT),
            "--mode",
            "blind",
            "--replay",
            str(fx_2f),
            "--check-only",
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_check.returncode == 0, res_check.stderr
    payload = json.loads(res_check.stdout)
    assert payload["ready"] is True
    assert payload["is_replay"] is True
    assert payload["offline_mode_enforced"] is True

    res_run = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SCRIPT),
            "--mode",
            "inspect",
            "--replay",
            str(fx_2f),
            "--speed",
            "0",
            "--no-viewer",
            "--checkpoint",
            str(tmp_path / "ckpt.json"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_run.returncode == 0, res_run.stderr
    assert "REPLAY" in res_run.stdout
    assert "2 fingers · Index-Tip, Middle-Tip · 85 taxels each" in res_run.stdout

    # Refuses missing model cleanly (non-zero exit, zero silent fallback)
    res_missing = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SCRIPT),
            "--model",
            str(tmp_path / "missing_model.npz"),
            "--replay",
            str(fx_2f),
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode == 2
    assert "MODEL FILE MISSING" in res_missing.stderr

    # Refuses legacy paper_bag_tacnet.npz cleanly
    res_legacy = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SCRIPT),
            "--model",
            str(SHIPPED_LEGACY_V1_MODEL),
            "--replay",
            str(fx_2f),
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_legacy.returncode == 2
    assert "MODEL INVALID" in res_legacy.stderr
