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
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    EMBED_DIM,
    PHYS_FEATURE_DIM,
    BlindPrediction,
    TacNet91Hz,
)
from paxini_grip.showcase_flow import (
    CalibrationEvidence,
    FingerConfiguration,
    GateDecision,
    PredictionOutcome,
    ShowcaseConfigError,
    ShowcaseMode,
    ShowcaseStage,
    evaluate_ws_a_gate,
)
from paxini_grip.showcase_rerun import (
    format_header,
    format_reveal,
)
from paxini_grip.showcase_runtime import (
    DEFAULT_SHOWCASE_MODEL,
    REPLAY_LABEL,
    REPLAY_PROVENANCE,
    ActiveFingerConfig,
    IncompatibleOnlineStateError,
    LiveShowcaseDriver,
    ModelInvalidError,
    ModelMissingError,
    ReplayFixtureError,
    ReplayShowcaseDriver,
    ShowcaseFailureRecoveryManager,
    ShowcaseHealthState,
    VerifiedModelBundle,
    abbreviate_sha256,
    assess_showcase_prediction,
    build_active_finger_config,
    compute_file_sha256,
    derive_two_finger_episode,
    detect_glove_ports,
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

    # UX Rerun header & reveal cards surface REPLAY, SYNTHETIC, and active finger configuration prominently
    snap0 = driver.last_snapshots[0]
    header_md = format_header(snap0)
    reveal_md = format_reveal(snap0)
    assert "REPLAY" in header_md
    assert "SYNTHETIC FIXTURE" in header_md
    assert "IM · 2 fingers · Index-Tip, Middle-Tip · 85 taxels each" in header_md
    assert "Prediction:" not in reveal_md
    assert "Confidence:" not in reveal_md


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

    # Scenario 11: Global OOD only (e.g. unseen bread like baguette) maps to OUT_OF_DISTRIBUTION / NOT RECOGNISED
    ood_pred = _make_prediction(
        probs={"croissant|verified_fresh": 0.80, "soft_bun|verified_fresh": 0.20},
        is_ood=True,
        ood_distance=35.0,
        ood_threshold=21.33,
    )
    act11 = mgr.evaluate_prediction_outcome(ood_pred)
    assert act11 is not None and act11.scenario_id == 11 and act11.state == ShowcaseHealthState.OOD_UNKNOWN
    assert "NOT RECOGNISED" in act11.banner_title
    assert "NOT BREAD" not in act11.banner_title
    assert act11.details["qa_status"] == "OUT_OF_DISTRIBUTION"
    assert "margin_pp" not in act11.details
    assert act11.details["gate_reason"] == "global_ood"

    # Scenario 11B: Per-class OOD / rigid non-bread stays NOT_BREAD without exposing per-class threshold
    nb_pred = _make_prediction(
        probs={"white_sandwich_bread|verified_stale": 0.90, "croissant|verified_stale": 0.10},
        is_ood=False,
        ood_distance=14.0,
        ood_threshold=21.33,
    )
    act11b = mgr.evaluate_prediction_outcome(nb_pred)
    assert act11b is not None and act11b.scenario_id == 11 and act11b.state == ShowcaseHealthState.NOT_BREAD
    assert act11b.details["qa_status"] == "NOT_BREAD"
    assert "effective_ood_threshold" not in act11b.details
    assert act11b.details["ood_threshold"] == pytest.approx(21.33)
    assert "9.42" not in json.dumps(act11b.to_dict())
    assert "margin_pp" not in act11b.details

    # Scenario 12A: Low top-1 confidence (< 50%) — no margin_pp or percentage leaked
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
    assert "margin_pp" not in act12a.details
    assert "%" not in json.dumps(act12a.to_dict())
    assert not re.search(r"\bpp\b", json.dumps(act12a.to_dict()), flags=re.IGNORECASE)

    # Scenario 12B: Narrow top-2 margin (< 10 pp) even when top-1 >= 50%
    narrow_margin = _make_prediction(
        probs={"croissant|verified_fresh": 0.53, "croissant|verified_stale": 0.47},
        is_ood=False,
    )
    act12b = mgr.evaluate_prediction_outcome(narrow_margin)
    assert act12b is not None and act12b.scenario_id == 12
    assert "margin_pp" not in act12b.details
    assert "narrow_margin" in act12b.details["gate_reason"]
    assert "%" not in json.dumps(act12b.to_dict())
    assert not re.search(r"\bpp\b", json.dumps(act12b.to_dict()), flags=re.IGNORECASE)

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


def _resolve_working_bash() -> Optional[str]:
    """Locate a real working bash executable, skipping Windows System32 WSL stubs and Store aliases."""
    candidates: List[str] = []
    if sys.platform == "win32":
        env_bash = os.environ.get("GIT_BASH")
        if env_bash:
            candidates.append(env_bash)
        for p in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
            r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
        ):
            if Path(p).is_file():
                candidates.append(p)
        found = shutil.which("bash")
        if found:
            low = found.lower()
            if "system32" not in low and "windowsapps" not in low:
                candidates.append(found)
    else:
        found = shutil.which("bash")
        if found:
            candidates.append(found)
        elif Path("/bin/bash").is_file():
            candidates.append("/bin/bash")

    for cand in candidates:
        try:
            probe = subprocess.run(
                [cand, "-c", "exit 0"],
                capture_output=True,
                timeout=5,
            )
            if probe.returncode == 0:
                return cand
        except OSError:
            continue
    return None


def _launcher_test_env() -> Dict[str, str]:
    """Environment for running launch_ces_showcase.sh in CI (incl. Windows runners without .venv)."""
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PAXINI_PYTHON"] = sys.executable
    return env


def test_launch_ces_showcase_script_help_replay_and_refusals(tmp_path: Path):
    assert LAUNCHER_SCRIPT.exists()
    bash_exe = _resolve_working_bash()
    if bash_exe is None:
        pytest.skip("No working Git Bash / POSIX bash executable available on this host")

    run_env = _launcher_test_env()

    # --help works without an activated virtualenv and without any usable python on PATH
    help_env = os.environ.copy()
    help_env.pop("PAXINI_VENV", None)
    help_env.pop("PAXINI_PYTHON", None)
    help_env.pop("VIRTUAL_ENV", None)
    res_help = subprocess.run(
        [bash_exe, str(LAUNCHER_SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        env=help_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_help.returncode == 0, res_help.stderr or res_help.stdout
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
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--mode",
            "blind",
            "--replay",
            str(fx_2f),
            "--check-only",
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_check.returncode == 0, res_check.stderr
    payload = json.loads(res_check.stdout)
    assert payload["ready"] is True
    assert payload["is_replay"] is True
    assert payload["offline_mode_enforced"] is True

    res_run = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--mode",
            "inspect",
            "--product",
            "croissant",
            "--replay",
            str(fx_2f),
            "--speed",
            "0",
            "--no-viewer",
            "--checkpoint",
            str(tmp_path / "ckpt.json"),
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_run.returncode == 0, res_run.stderr
    assert "REPLAY" in res_run.stdout
    assert "2 fingers · Index-Tip, Middle-Tip · 85 taxels each" in res_run.stdout

    # Mode B (inspect) refuses to run without a declared product when fixture has no ground truth
    res_no_prod = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--mode",
            "inspect",
            "--replay",
            str(fx_2f),
            "--speed",
            "0",
            "--no-viewer",
            "--checkpoint",
            str(tmp_path / "ckpt2.json"),
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_no_prod.returncode == 2
    assert "--product" in res_no_prod.stderr

    # Refuses missing model cleanly (non-zero exit, zero silent fallback)
    res_missing = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--model",
            str(tmp_path / "missing_model.npz"),
            "--replay",
            str(fx_2f),
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_missing.returncode == 2
    assert "MODEL FILE MISSING" in res_missing.stderr

    # Refuses legacy paper_bag_tacnet.npz cleanly
    res_legacy = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--model",
            str(SHIPPED_LEGACY_V1_MODEL),
            "--replay",
            str(fx_2f),
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_legacy.returncode == 2
    assert "MODEL INVALID" in res_legacy.stderr


def test_launch_ces_showcase_help_and_python_resolution_skip_store_alias(tmp_path: Path):
    """--help exits 0 with a fake Windows Store python alias on PATH; broken/WindowsApps pythons are skipped."""
    bash_exe = _resolve_working_bash()
    if bash_exe is None:
        pytest.skip("No working Git Bash / POSIX bash executable available on this host")

    # Simulate Microsoft Store alias stubs (both on PATH and inside a fake WindowsApps directory)
    fake_store_dir = tmp_path / "Microsoft" / "WindowsApps"
    fake_bin_dir = fake_store_dir / "bin"
    fake_bin_dir.mkdir(parents=True)
    stub_body = (
        "#!/bin/sh\n"
        "echo 'Python was not found; run without arguments to install from the Microsoft Store, "
        "or disable this shortcut from Settings, to install.'\n"
        "exit 1\n"
    )
    for name in ("python", "python3"):
        for d in (fake_store_dir, fake_bin_dir):
            p = d / name
            p.write_text(stub_body, encoding="utf-8")
            if sys.platform != "win32":
                p.chmod(0o755)

    hostile_env = os.environ.copy()
    hostile_env["PATH"] = f"{fake_store_dir}{os.pathsep}{fake_bin_dir}{os.pathsep}{hostile_env.get('PATH', '')}"
    hostile_env["PAXINI_VENV"] = str(fake_store_dir)
    hostile_env["PAXINI_PYTHON"] = str(fake_bin_dir / "python")
    hostile_env.pop("VIRTUAL_ENV", None)

    # 1) --help MUST exit 0 and never invoke the fake Store alias
    res_help = subprocess.run(
        [bash_exe, str(LAUNCHER_SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        env=hostile_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_help.returncode == 0, res_help.stderr or res_help.stdout
    assert "Usage: scripts/launch_ces_showcase.sh" in res_help.stdout
    assert "to install" not in res_help.stdout

    # 2) -h also exits 0 even after other flags
    res_h = subprocess.run(
        [bash_exe, str(LAUNCHER_SCRIPT), "--mode", "blind", "-h"],
        cwd=str(REPO_ROOT),
        env=hostile_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_h.returncode == 0
    assert "Usage: scripts/launch_ces_showcase.sh" in res_h.stdout

    # 3) Non-help invocation skips the broken WindowsApps/PAXINI_PYTHON stub (falls through to real venv/fails cleanly)
    fx = _write_synthetic_tactile_fixture(
        tmp_path / "syn_alias_test.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_alias_test",
    )
    fallback_env = dict(hostile_env)
    if sys.platform == "win32":
        py_parent = Path(sys.executable).parent
        real_venv_root = py_parent.parent if py_parent.name.lower() in ("bin", "scripts") else py_parent
        fallback_env["VIRTUAL_ENV"] = str(real_venv_root)
    res_check = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--mode",
            "blind",
            "--replay",
            str(fx),
            "--check-only",
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        env=fallback_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert "to install" not in res_check.stdout
    assert "to install" not in res_check.stderr
    assert res_check.returncode == 0, res_check.stderr
    assert json.loads(res_check.stdout)["ready"] is True

    # 4) A non-WindowsApps broken python stub on PATH / PAXINI_PYTHON is also rejected by `-c "import sys"`
    broken_dir = tmp_path / "broken_venv" / "bin"
    broken_dir.mkdir(parents=True)
    broken_py = broken_dir / "python"
    broken_py.write_text(stub_body, encoding="utf-8")
    if sys.platform != "win32":
        broken_py.chmod(0o755)
    broken_env = dict(fallback_env)
    broken_env["PAXINI_PYTHON"] = str(broken_py)
    broken_env["PAXINI_VENV"] = str(tmp_path / "broken_venv")
    res_broken = subprocess.run(
        [
            bash_exe,
            str(LAUNCHER_SCRIPT),
            "--mode",
            "blind",
            "--replay",
            str(fx),
            "--check-only",
            "--no-viewer",
        ],
        cwd=str(REPO_ROOT),
        env=broken_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert "to install" not in res_broken.stdout
    assert "to install" not in res_broken.stderr
    assert res_broken.returncode == 0, res_broken.stderr
    assert json.loads(res_broken.stdout)["ready"] is True


# ---------------------------------------------------------------------------
# 8. P0 Honesty, WS-A Abstention Adapter, Real Fixtures (IMRL/TIMR/DERIVED 2F), & Live 8-Stage Loop
# ---------------------------------------------------------------------------


def test_p0_honesty_abstention_suppresses_class_and_confidence(tmp_path: Path):
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    fx = _write_synthetic_tactile_fixture(
        tmp_path / "syn_honesty.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_honesty",
    )
    ep = load_replay_fixture(fx)[0]

    # Case 1: Global OOD-only prediction (e.g. unseen bread like baguette) maps to OUT_OF_DISTRIBUTION
    # ("NOT RECOGNISED") and NEVER emits class, confidence %, or margin_pp in JSON or UX Rerun card.
    ood_pred = _make_prediction(
        probs={"white_sandwich_bread|verified_stale": 0.94, "croissant|verified_fresh": 0.06},
        is_ood=True,
        ood_distance=32.5,
        ood_threshold=21.33,
    )
    drv_ood = ReplayShowcaseDriver(bundle, mode="blind", predictor=lambda _t: ood_pred)
    res_ood = drv_ood.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    out_ood = res_ood.outcomes[0]
    assert out_ood.abstained is True
    assert out_ood.outcome == PredictionOutcome.OUT_OF_DISTRIBUTION.value
    assert out_ood.is_ood is True
    assert out_ood.is_not_bread is False
    assert out_ood.qa_status == "OUT_OF_DISTRIBUTION"
    assert "NOT RECOGNISED" in out_ood.reveal_headline
    assert "NOT BREAD" not in out_ood.reveal_headline
    assert out_ood.predicted_class is None
    assert out_ood.display_name is None
    assert out_ood.confidence is None
    assert out_ood.confidence_text is None
    assert "WS-A abstention gate" in out_ood.gate_source
    json_ood = json.dumps(out_ood.to_dict())
    assert "margin_pp" not in json_ood
    assert "White Sandwich Bread" not in json_ood
    assert "white_sandwich_bread" not in json_ood
    assert "%" not in json_ood
    assert not re.search(r"\bpp\b", json_ood, flags=re.IGNORECASE)
    assert "Prediction:" not in json_ood
    assert "Confidence:" not in json_ood

    # JSON qa_status consistency across Mode A (blind) and Mode B (inspect)
    drv_ood_b = ReplayShowcaseDriver(bundle, mode="inspect", product="croissant", predictor=lambda _t: ood_pred)
    res_ood_b = drv_ood_b.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    assert res_ood_b.outcomes[0].qa_status == "OUT_OF_DISTRIBUTION"

    # Case 2: UNCERTAIN prediction (low confidence / narrow margin) must NEVER emit class, %, or margin_pp
    unc_pred = _make_prediction(
        probs={"white_sandwich_bread|verified_stale": 0.52, "croissant|verified_stale": 0.48},
        is_ood=False,
        ood_distance=5.0,
    )
    drv_unc = ReplayShowcaseDriver(bundle, mode="blind", predictor=lambda _t: unc_pred)
    res_unc = drv_unc.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    out_unc = res_unc.outcomes[0]
    assert out_unc.abstained is True
    assert out_unc.outcome == PredictionOutcome.UNCERTAIN.value
    assert out_unc.predicted_class is None
    assert out_unc.confidence is None
    json_unc = json.dumps(out_unc.to_dict())
    assert "margin_pp" not in json_unc
    assert "White Sandwich Bread" not in json_unc
    assert "white_sandwich_bread" not in json_unc
    assert "%" not in json_unc
    assert not re.search(r"\bpp\b", json_unc, flags=re.IGNORECASE)
    assert "Prediction:" not in json_unc
    assert "Confidence:" not in json_unc

    # Case 3: Real WS-A evaluate_bread_abstention gate rejects rigid / per-class OOD non-bread as NOT_BREAD
    rigid_non_bread = _make_prediction(
        probs={"white_sandwich_bread|verified_stale": 0.91, "croissant|verified_stale": 0.09},
        is_ood=False,
        ood_distance=15.0,  # exceeds white_sandwich_bread|verified_stale max_ood_distance=9.42
        ood_threshold=21.33,
    )
    dec_wsa, reason_wsa = evaluate_ws_a_gate(rigid_non_bread, peak_area_mm2=80.0)
    assert dec_wsa is GateDecision.NOT_BREAD
    assert reason_wsa == "class_ood"

    drv_nb = ReplayShowcaseDriver(bundle, mode="blind", predictor=lambda _t: rigid_non_bread)
    res_wsa_nb = drv_nb.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    out_wsa_nb = res_wsa_nb.outcomes[0]
    assert out_wsa_nb.abstained is True
    assert out_wsa_nb.outcome == PredictionOutcome.NOT_BREAD.value
    assert out_wsa_nb.is_not_bread is True
    assert out_wsa_nb.qa_status == "NOT_BREAD"
    assert out_wsa_nb.predicted_class is None
    assert out_wsa_nb.confidence is None
    json_nb = json.dumps(out_wsa_nb.to_dict())
    assert "NOT BREAD" in json_nb
    assert "margin_pp" not in json_nb
    assert "White Sandwich Bread" not in json_nb
    assert "white_sandwich_bread" not in json_nb
    assert "%" not in json_nb
    assert not re.search(r"\bpp\b", json_nb, flags=re.IGNORECASE)
    assert "Prediction:" not in json_nb
    assert "Confidence:" not in json_nb

    # Mode B NOT_BREAD JSON qa_status matches Mode A ("NOT_BREAD", never "ALERT · Not bread")
    drv_nb_b = ReplayShowcaseDriver(bundle, mode="inspect", product="white_sandwich_bread", predictor=lambda _t: rigid_non_bread)
    res_nb_b = drv_nb_b.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    assert res_nb_b.outcomes[0].qa_status == "NOT_BREAD"
    assert res_nb_b.outcomes[0].outcome == PredictionOutcome.NOT_BREAD.value

    # Case 4: Mode B product mismatch respects mode/product in recovery_action (UNCERTAIN, no %)
    mismatch_pred = _make_prediction(
        probs={"white_sandwich_bread|verified_stale": 0.92, "soft_bun|verified_fresh": 0.04, "soft_bun|verified_stale": 0.04},
        is_ood=False,
        ood_distance=4.0,
    )
    drv_b = ReplayShowcaseDriver(bundle, mode="inspect", product="soft_bun", predictor=lambda _t: mismatch_pred)
    res_b = drv_b.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
    out_b = res_b.outcomes[0]
    assert out_b.abstained is True
    assert out_b.outcome == PredictionOutcome.UNCERTAIN.value
    assert out_b.recovery_action is not None
    assert out_b.recovery_action.state == ShowcaseHealthState.UNCERTAIN_PREDICTION
    json_b = json.dumps(out_b.to_dict())
    assert "margin_pp" not in json_b and "%" not in json_b


def test_abstention_gate_unavailable_fails_closed(tmp_path: Path):
    fx = _write_synthetic_tactile_fixture(
        tmp_path / "syn_gate_fail.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_gate_fail",
    )
    report = verify_offline_readiness(
        mode="blind",
        model_path=SHIPPED_V2_MODEL,
        replay_fixture=fx,
        require_rerun_cli=False,
        abstention_gate_check=lambda: (False, "simulated missing evaluate_bread_abstention"),
    )
    assert report.ready is False
    assert report.abstention_gate_ok is False
    assert any("ABSTENTION_GATE_UNAVAILABLE" in e for e in report.errors)


def test_real_wsa_fixtures_imrl_timr_and_derived_2f(tmp_path: Path):
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "recorded_tactile"
    episodes = load_replay_fixture(fixtures_dir)
    assert len(episodes) == 4

    by_id = {ep.episode_id: ep for ep in episodes}
    # IMRL layout derived from manifest.json (never hardcoded)
    assert by_id["croissant_fresh_4f"].finger_names == ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    assert by_id["croissant_stale_4f"].finger_names == ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip")
    # TIMR layout derived from manifest.json (never hardcoded)
    assert by_id["soft_bun_fresh_4f"].finger_names == ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    assert by_id["white_bread_stale_4f"].finger_names == ("Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip")
    for ep in episodes:
        assert ep.is_replay is True
        assert ep.is_synthetic is False
        assert ep.is_derived is False

    # Missing finger_names metadata must fail closed (never guess a hardcoded 4-finger tuple)
    no_meta_npz = _write_synthetic_tactile_fixture(
        tmp_path / "no_meta.npz",
        finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
        write_meta=False,
    )
    with pytest.raises(ReplayFixtureError) as exc_missing_names:
        load_replay_fixture(no_meta_npz)
    assert exc_missing_names.value.code == "REPLAY_FINGER_NAMES_MISSING"

    # DERIVED 2-finger view from 4-finger recording must be unmistakably labelled DERIVED
    derived_2f = derive_two_finger_episode(by_id["croissant_fresh_4f"])
    assert derived_2f.finger_names == ("Index-Tip", "Middle-Tip")
    assert derived_2f.is_derived is True
    assert derived_2f.finger_config.is_derived is True
    assert derived_2f.finger_config.config_label == "2-finger-derived"
    assert "DERIVED" in derived_2f.finger_config.display_banner
    assert "DERIVED 2-FINGER VIEW" in derived_2f.replay_banner

    # Replay all 4 real fixtures across Modes A, B, C
    for mode_name in ("blind", "inspect"):
        res = ReplayShowcaseDriver(bundle, mode=mode_name).run_episodes(
            episodes, speed=0.0, log_to_rerun=False, no_viewer=True
        )
        assert res.is_replay is True
        assert len(res.outcomes) == 4
        for o in res.outcomes:
            assert o.is_replay is True
            assert int(ShowcaseStage.REVEAL) in o.stages_visited
            assert int(ShowcaseStage.MEASURED_CHARACTERISTICS) in o.stages_visited

    # Mode C on single-touch replay:
    # - With default finish_early=True, visits Stage 5 REQUEST_TOUCH and finishes honestly from the 1 actual touch
    #   collected (never fabricating touches) through WS-A's gate.
    res_c_early = ReplayShowcaseDriver(bundle, mode="explore").run_episodes(
        episodes, speed=0.0, log_to_rerun=False, no_viewer=True
    )
    assert res_c_early.is_replay is True
    for o in res_c_early.outcomes:
        assert o.n_touches == 1
        assert int(ShowcaseStage.REQUEST_TOUCH) in o.stages_visited
        assert int(ShowcaseStage.REVEAL) in o.stages_visited
        assert o.outcome in (PredictionOutcome.CONFIDENT.value, PredictionOutcome.NOT_BREAD.value, PredictionOutcome.UNCERTAIN.value)

    # - With finish_early=False, honestly stops at Stage 5 REQUEST_TOUCH without fabricating 3 touches
    res_c_hold = ReplayShowcaseDriver(bundle, mode="explore").run_episodes(
        episodes, speed=0.0, log_to_rerun=False, no_viewer=True, finish_early=False
    )
    assert res_c_hold.is_replay is True
    for o in res_c_hold.outcomes:
        assert o.abstained is True
        assert o.outcome == "INCOMPLETE_TOUCHES"
        assert o.predicted_class is None
        assert o.recovery_action is None
        assert int(ShowcaseStage.REQUEST_TOUCH) in o.stages_visited


def test_live_showcase_driver_8_stage_flow_and_safety(tmp_path: Path):
    """Exercise the live 8-stage showcase loop using injected fake boards (zero serial ports opened)."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)

    class _FakeBoardWorker:
        def __init__(self, board_idx: int, frames: List[tuple]):
            self.board_idx = board_idx
            self.port = f"/dev/cu.usbmodemFAKE{board_idx}"
            self.firmware = "ADAPTER_FW02.40"
            self._frames = frames
            self._cursor = 0
            self.closed = False

        def snapshot(self, *, raise_on_error: bool = True):
            idx = min(self._cursor, len(self._frames) - 1)
            self._cursor += 1
            item = self._frames[idx]
            if isinstance(item, BaseException):
                if raise_on_error:
                    raise item
                return idx, {}, {}
            return idx + 1, item[0], item[1]

        def snapshot_faults(self):
            return ()

        def rezero_hardware(self):
            return True

        def close(self):
            self.closed = True

    idle_pts = [(0, 0, 0)] * SPATIAL_TAXELS
    active_pts = [(0, 0, 18)] * 16 + [(0, 0, 0)] * (SPATIAL_TAXELS - 16)

    # Sequence: 5 idle frames -> 25 contact frames -> 30 release idle frames
    frames = []
    for _ in range(5):
        frames.append(({"Index-Tip": (0.0, 0.0, 0.02), "Middle-Tip": (0.0, 0.0, 0.01)}, {"Index-Tip": idle_pts, "Middle-Tip": idle_pts}))
    for _ in range(25):
        frames.append(({"Index-Tip": (0.1, 0.0, 2.2), "Middle-Tip": (0.1, 0.0, 2.4)}, {"Index-Tip": active_pts, "Middle-Tip": active_pts}))
    for _ in range(35):
        frames.append(({"Index-Tip": (0.0, 0.0, 0.01), "Middle-Tip": (0.0, 0.0, 0.01)}, {"Index-Tip": idle_pts, "Middle-Tip": idle_pts}))

    fake_worker = _FakeBoardWorker(0, frames)
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    finger_binding = {"Index-Tip": (fake_worker, "Index-Tip"), "Middle-Tip": (fake_worker, "Middle-Tip")}
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    t_state = [0.0]

    def _fake_clock() -> float:
        t_state[0] += 1.0 / 91.0
        return t_state[0]

    conf_pred = _make_prediction(
        probs={"croissant|verified_fresh": 0.91, "croissant|verified_stale": 0.09},
        is_ood=False,
    )

    driver = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _ports, _baud, _cal: ([fake_worker], finger_specs, finger_binding, n_pts_by_name),
        predictor=lambda _ep: conf_pred,
    )
    ckpt = tmp_path / "live_ckpt.json"
    res = driver.run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        checkpoint_path=ckpt,
        key_poller=lambda: None,
        clock=_fake_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(frames),
        auto_reset_after_reveal=True,
    )
    assert res.exit_code == 0
    assert fake_worker.closed is True
    assert ckpt.is_file()
    assert res.finger_config.finger_names == ("Index-Tip", "Middle-Tip")
    assert res.completed_demonstrations == 1
    assert res.last_reveal is not None
    assert res.last_reveal.outcome is PredictionOutcome.CONFIDENT
    # All 8 stages traversed (1 -> 2 -> 3 -> 4 -> 6 -> 7 -> 8 -> 2)
    for stg in (1, 2, 3, 4, 6, 7, 8):
        assert stg in res.stages_visited

    # Sustained hold >= 5.5 s must abort WITHOUT auto-taring or revealing a prediction
    long_frames = [
        ({"Index-Tip": (0.0, 0.0, 2.0), "Middle-Tip": (0.0, 0.0, 2.0)}, {"Index-Tip": active_pts, "Middle-Tip": active_pts})
        for _ in range(30)
    ]
    long_worker = _FakeBoardWorker(0, long_frames)
    t_long = [0.0]

    def _fast_clock() -> float:
        t_long[0] += 0.3  # 30 frames => 9.0 s > 5.5 s hold abort
        return t_long[0]

    res_abort = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: (
            [long_worker],
            finger_specs,
            {"Index-Tip": (long_worker, "Index-Tip"), "Middle-Tip": (long_worker, "Middle-Tip")},
            n_pts_by_name,
        ),
        predictor=lambda _ep: conf_pred,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_fast_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(long_frames),
    )
    assert res_abort.completed_demonstrations == 0
    assert res_abort.last_reveal is None
    assert long_worker.closed is True

    # Mid-recording disconnect must discard partial episode & return exit code 3 cleanly
    disc_frames: List[object] = [
        ({"Index-Tip": (0.0, 0.0, 2.0), "Middle-Tip": (0.0, 0.0, 2.0)}, {"Index-Tip": active_pts, "Middle-Tip": active_pts})
        for _ in range(5)
    ] + [RuntimeError("USB cable unplugged")]
    disc_worker = _FakeBoardWorker(0, disc_frames)  # type: ignore[arg-type]
    res_disc = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: (
            [disc_worker],
            finger_specs,
            {"Index-Tip": (disc_worker, "Index-Tip"), "Middle-Tip": (disc_worker, "Middle-Tip")},
            n_pts_by_name,
        ),
        predictor=lambda _ep: conf_pred,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=lambda: 0.05,
        sleep_fn=lambda _s: None,
        max_frames=20,
    )
    assert res_disc.exit_code == 3
    assert res_disc.discarded_episodes == 1
    assert res_disc.completed_demonstrations == 0
    assert disc_worker.closed is True


# ---------------------------------------------------------------------------
# 9. Wired Section 37 Live Recovery Tests (Scenarios 3, 4, 10), Mode C Live,
#    2-Finger Banner & Deduplication Checks
# ---------------------------------------------------------------------------


def _make_fake_2f_worker_class():
    class _Fake2FBoardWorker:
        def __init__(self, board_idx: int, frames: List[object], *, port: str = "/dev/cu.usbmodemFAKE0"):
            self.board_idx = board_idx
            self.port = port
            self.firmware = "ADAPTER_FW02.40"
            self._frames = list(frames)
            self._cursor = 0
            self.closed = False
            self.rezero_calls = 0

        def snapshot(self, *, raise_on_error: bool = True):
            idx = min(self._cursor, len(self._frames) - 1)
            self._cursor += 1
            item = self._frames[idx]
            if isinstance(item, BaseException):
                if raise_on_error:
                    raise item
                return idx, {}, {}
            return idx + 1, item[0], item[1]

        def snapshot_faults(self):
            return ()

        def rezero_hardware(self):
            self.rezero_calls += 1
            return True

        def close(self):
            self.closed = True

    return _Fake2FBoardWorker


def _idle_and_active_2f_frames():
    idle_pts = [(0, 0, 0)] * SPATIAL_TAXELS
    active_pts = [(0, 0, 18)] * 16 + [(0, 0, 0)] * (SPATIAL_TAXELS - 16)
    idle = (
        {"Index-Tip": (0.0, 0.0, 0.01), "Middle-Tip": (0.0, 0.0, 0.01)},
        {"Index-Tip": idle_pts, "Middle-Tip": idle_pts},
    )
    active = (
        {"Index-Tip": (0.1, 0.0, 2.2), "Middle-Tip": (0.1, 0.0, 2.4)},
        {"Index-Tip": active_pts, "Middle-Tip": active_pts},
    )
    return idle, active


def test_live_recovery_disconnect_mid_recording_then_reconnect(tmp_path: Path):
    """Scenario 2 + 3 wired in LiveShowcaseDriver: disconnect mid-squeeze discards partial, reconnects cleanly."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    # First board disconnects mid-pinch after 8 contact frames (never reaches release)
    first_frames: List[object] = [idle] * 3 + [active] * 8 + [RuntimeError("USB cable bumped mid-squeeze")]
    # Reconnected board starts clean at rest, then delivers a valid pinch + release
    reconn_frames: List[object] = [idle] * 6 + [active] * 25 + [idle] * 35

    w1 = WorkerCls(0, first_frames, port="/dev/cu.usbmodem2101")
    w2 = WorkerCls(0, reconn_frames, port="/dev/cu.usbmodem2101")
    open_calls = [0]

    def _opener(_ports, _baud, _cal):
        open_calls[0] += 1
        w = w1 if open_calls[0] == 1 else w2
        binding = {"Index-Tip": (w, "Index-Tip"), "Middle-Tip": (w, "Middle-Tip")}
        return [w], finger_specs, binding, n_pts_by_name

    # Port detector: first poll still unplugged, second poll finds reconnected 2F port
    probe_calls = [0]

    def _port_detector():
        probe_calls[0] += 1
        if probe_calls[0] == 1:
            return detect_glove_ports(port_lister=lambda: [], glob_fn=lambda _: [])
        return detect_glove_ports(
            port_lister=lambda: [PortInfo("/dev/cu.usbmodem2101", "Paxini__Adapter", "USB VID:PID=28E9:018A")],
            board_prober=lambda _p: {
                "finger_names": ["Index-Tip", "Middle-Tip"],
                "taxel_counts": {"Index-Tip": 85, "Middle-Tip": 85},
            },
        )

    predict_calls = [0]
    conf_pred = _make_prediction(probs={"croissant|verified_fresh": 0.91, "croissant|verified_stale": 0.09})

    def _predictor(_ep):
        predict_calls[0] += 1
        return conf_pred

    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 1.0 / 91.0
        return t_state[0]

    recovery = ShowcaseFailureRecoveryManager()
    driver = LiveShowcaseDriver(
        bundle,
        mode="blind",
        recovery=recovery,
        board_opener=_opener,
        predictor=_predictor,
    )
    res = driver.run(
        ports=["/dev/cu.usbmodem2101"],
        calibrate=True,
        no_viewer=True,
        checkpoint_path=tmp_path / "reconn_ckpt.json",
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(first_frames) + len(reconn_frames) - 3,
        auto_reset_after_reveal=True,
        port_detector=_port_detector,
        max_reconnect_attempts=3,
        reconnect_interval_s=0.0,
        print_startup_banner=False,
    )
    assert res.exit_code == 0
    assert res.discarded_episodes == 1  # partial pre-disconnect touch discarded, NOT classified
    assert res.reconnection_count == 1
    assert predict_calls[0] == 1  # only the post-reconnect clean pinch was classified
    assert res.completed_demonstrations == 1
    assert w1.closed is True and w2.closed is True
    assert any(ev["scenario_id"] == 2 for ev in recovery.event_log)
    assert any(ev["scenario_id"] == 3 and ev["state"] == ShowcaseHealthState.LIVE for ev in recovery.event_log)


def test_live_recovery_viewer_closed_discards_partial_and_exits_cleanly(tmp_path: Path):
    """Scenario 4 wired in LiveShowcaseDriver: viewer close mid-recording discards partial & leaks zero class/%."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    frames: List[object] = [idle] * 3 + [active] * 40
    worker = WorkerCls(0, frames)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}

    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 0.12
        return t_state[0]

    # Viewer stays alive for the first check, then closes (2 consecutive failures trigger exit 4)
    checks = [0]

    def _viewer_alive() -> bool:
        checks[0] += 1
        return checks[0] < 2

    predict_calls = [0]
    ckpt = tmp_path / "viewer_closed_ckpt.json"
    recovery = ShowcaseFailureRecoveryManager()
    driver = LiveShowcaseDriver(
        bundle,
        mode="blind",
        recovery=recovery,
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        predictor=lambda _ep: (predict_calls.__setitem__(0, predict_calls[0] + 1) or _make_prediction(probs={"croissant|verified_fresh": 0.9, "croissant|verified_stale": 0.1})),
    )
    res = driver.run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        checkpoint_path=ckpt,
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=40,
        viewer_liveness_check=_viewer_alive,
        viewer_check_interval_s=0.5,
        viewer_startup_grace_s=0.0,
        viewer_close_retries=2,
        print_startup_banner=False,
    )
    assert res.exit_code == 4
    assert res.recovery_state == ShowcaseHealthState.VIEWER_CLOSED
    assert res.final_stage is ShowcaseStage.READY
    assert "RERUN VIEWER CLOSED" in res.final_notice
    assert res.discarded_episodes == 1  # in-flight recording discarded
    assert predict_calls[0] == 0  # partial recording never classified
    assert res.completed_demonstrations == 0 and res.last_reveal is None
    assert ckpt.is_file()
    assert worker.closed is True
    for forbidden in ("Croissant", "Soft Bun", "White Sandwich Bread", "%"):
        assert forbidden not in res.final_notice
    assert not re.search(r"\bpp\b", res.final_notice, flags=re.IGNORECASE)


def test_live_recovery_incomplete_release_wired_and_no_leak():
    """Scenario 10 wired in LiveShowcaseDriver: sustained hold calls evaluate_incomplete_release, no auto-tare, no leak."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    # Contact never releases across 30 frames (9.0 s > 5.5 s hold_abort_s)
    worker = WorkerCls(0, [idle] * 2 + [active] * 30)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 0.3
        return t_state[0]

    predict_calls = [0]
    recovery = ShowcaseFailureRecoveryManager()
    res = LiveShowcaseDriver(
        bundle,
        mode="blind",
        recovery=recovery,
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        predictor=lambda _ep: (predict_calls.__setitem__(0, predict_calls[0] + 1) or _make_prediction(probs={"croissant|verified_fresh": 0.9, "croissant|verified_stale": 0.1})),
        hold_abort_s=5.5,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=32,
        print_startup_banner=False,
    )
    assert res.exit_code == 0
    assert res.recovery_state == ShowcaseHealthState.INCOMPLETE_RELEASE
    assert res.final_stage is ShowcaseStage.AWAITING_CONTACT
    assert "INCOMPLETE RELEASE — OPEN HAND COMPLETELY" in res.final_notice
    assert res.discarded_episodes == 1
    assert predict_calls[0] == 0
    assert res.completed_demonstrations == 0 and res.last_reveal is None
    assert worker.rezero_calls == 0  # NEVER auto-tares loaded fingertips
    assert any(ev["scenario_id"] == 10 for ev in recovery.event_log)
    for forbidden in ("Croissant", "Soft Bun", "White Sandwich Bread", "%"):
        assert forbidden not in res.final_notice
    assert not re.search(r"\bpp\b", res.final_notice, flags=re.IGNORECASE)


def test_mode_c_live_operator_finish_and_deduplication_and_wsa_banner(capsys: pytest.CaptureFixture[str]):
    """Task 2 (dedup), Task 4 (Mode C live finish with 'f'), Task 5 (real 2F IM), Task 6 (WS-A banner)."""
    from paxini_grip import showcase_rerun as sr

    # Task 2 deduplication: no duplicated LiveBoardSource or run_live_showcase in showcase_rerun
    assert not hasattr(sr, "LiveBoardSource")
    assert not hasattr(sr, "run_live_showcase")

    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    # One real pinch + release, then idle while operator presses 'f' to finish Mode C honestly with 1 touch
    frames: List[object] = [idle] * 4 + [active] * 25 + [idle] * 45
    worker = WorkerCls(0, frames)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 1.0 / 91.0
        return t_state[0]

    # Trigger 'f' after the first touch has completed analysis (~frame 50)
    polls = [0]

    def _key_poller() -> str | None:
        polls[0] += 1
        return "f" if polls[0] == 55 else None

    conf_pred = _make_prediction(probs={"soft_bun|verified_fresh": 0.92, "soft_bun|verified_stale": 0.08})
    res = LiveShowcaseDriver(
        bundle,
        mode="explore",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        predictor=lambda _ep: conf_pred,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=_key_poller,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(frames),
        auto_reset_after_reveal=True,
        print_startup_banner=True,
    )
    out = capsys.readouterr().out
    # Task 5: real 2-finger Index/Middle live config (NOT DERIVED)
    assert res.finger_config.config_label == "2-finger"
    assert res.finger_config.is_derived is False
    assert res.finger_config.finger_names == ("Index-Tip", "Middle-Tip")
    assert "DERIVED" not in res.finger_config.display_banner
    assert "REPLAY" not in out
    # Task 6: WS-A Gen 5 startup banner reused cleanly
    assert "=== PaXini Tactile Challenge Startup ===" in out
    assert "Gen 5" in out
    assert bundle.sha256_short in out
    assert "croissant|verified_fresh" in out
    assert "2F [Index-Tip (85 taxels), Middle-Tip (85 taxels)]" in out
    assert "DISABLED (frozen CES showcase" in out
    # Task 4: Mode C reached a real reveal from 1 actual touch (never fabricated 3)
    assert res.completed_demonstrations == 1
    assert res.last_reveal is not None
    assert res.last_reveal.outcome is PredictionOutcome.CONFIDENT
    assert res.last_reveal.n_touches == 1
    assert res.last_reveal.planned_min_touches == 3
    assert int(ShowcaseStage.REQUEST_TOUCH) in res.stages_visited
    assert int(ShowcaseStage.REVEAL) in res.stages_visited


def test_live_recovery_brief_saturation_fault_clears_and_resumes():
    """P2: Brief saturation fault mid-pinch discards partial grasp and auto-recovers to Stage 2 once cleared."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    # 3 idle -> 6 active -> 10 frames with Index-Tip saturated -> 5 idle -> 25 clean active -> 35 idle
    frames = [idle] * 3 + [active] * 6 + [active] * 10 + [idle] * 5 + [active] * 25 + [idle] * 35

    class _Faulting2FWorker:
        def __init__(self):
            self.board_idx = 0
            self.port = "/dev/cu.usbmodemFAKE0"
            self.firmware = "ADAPTER_FW02.40"
            self._cursor = 0
            self.closed = False

        def snapshot(self, *, raise_on_error: bool = True):
            idx = min(self._cursor, len(frames) - 1)
            self._cursor += 1
            return idx + 1, frames[idx][0], frames[idx][1]

        def snapshot_faults(self):
            # Saturated on frames 9..18 (10 frames mid-first-pinch)
            return ("Index-Tip saturated",) if 9 <= self._cursor <= 18 else ()

        def rezero_hardware(self):
            return True

        def close(self):
            self.closed = True

    worker = _Faulting2FWorker()
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 1.0 / 91.0
        return t_state[0]

    predict_calls = [0]
    conf_pred = _make_prediction(probs={"croissant|verified_fresh": 0.92, "croissant|verified_stale": 0.08})

    def _pred(_ep):
        predict_calls[0] += 1
        return conf_pred

    res = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        predictor=_pred,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(frames),
        auto_reset_after_reveal=True,
        print_startup_banner=False,
    )
    assert res.exit_code == 0
    assert res.discarded_episodes == 1  # saturated partial pinch discarded
    assert predict_calls[0] == 1  # only the post-recovery clean pinch was classified
    assert res.completed_demonstrations == 1
    assert res.last_reveal is not None and res.last_reveal.outcome is PredictionOutcome.CONFIDENT
    # Verify Stage 3 -> Stage 1 (fault) -> Stage 2 (auto-recovered) -> Stage 3 -> Stage 6 occurred
    assert res.stages_visited[:6] == (1, 2, 3, 1, 2, 3)


@pytest.mark.parametrize("fault_range", [(5, 13), (48, 56)])
def test_live_recovery_saturation_fault_waits_for_full_release_opus_repro(fault_range):
    """P2 (Opus): Saturation clearing while fingers are still pressing must NOT classify the tail of that squeeze."""
    from paxini_grip.showcase_flow import load_recorded_fixture

    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    touch, _, _ = load_recorded_fixture(
        REPO_ROOT / "tests" / "fixtures" / "recorded_tactile" / "soft_bun_fresh_4f.npz",
        fingers=("Index-Tip", "Middle-Tip"),
    )
    idle, _active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    squeeze_frames = [
        (
            {
                "Index-Tip": tuple(float(x) for x in fr.wrench_n[0]),
                "Middle-Tip": tuple(float(x) for x in fr.wrench_n[1]),
            },
            {
                "Index-Tip": [tuple(int(x) for x in p) for p in fr.taxels_lsb[0]],
                "Middle-Tip": [tuple(int(x) for x in p) for p in fr.taxels_lsb[1]],
            },
        )
        for fr in touch.frames()
    ]
    # Single squeeze with mid-squeeze saturation fault followed by open-hand idle (no second squeeze)
    frames_one = [idle] * 3 + squeeze_frames + [idle] * 30
    f_lo, f_hi = fault_range

    class _OpusFaultWorker:
        def __init__(self, stream):
            self.board_idx = 0
            self.port = "/dev/cu.usbmodemFAKE0"
            self.firmware = "ADAPTER_FW02.40"
            self._stream = stream
            self._cursor = 0
            self.closed = False
            self.rezero_calls = 0

        def snapshot(self, *, raise_on_error: bool = True):
            idx = min(self._cursor, len(self._stream) - 1)
            self._cursor += 1
            return idx + 1, self._stream[idx][0], self._stream[idx][1]

        def snapshot_faults(self):
            # Fault during frames [f_lo..f_hi] of the squeeze while fingers keep pressing afterward
            squeeze_idx = self._cursor - 4
            return ("Index-Tip saturated",) if f_lo <= squeeze_idx <= f_hi else ()

        def rezero_hardware(self):
            self.rezero_calls += 1
            return True

        def close(self):
            self.closed = True

    worker = _OpusFaultWorker(frames_one)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 1.0 / 91.0
        return t_state[0]

    predict_calls = [0]

    def _counting_predict(ep):
        predict_calls[0] += 1
        return bundle.model.predict(ep)

    res = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        predictor=_counting_predict,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=len(frames_one),
        print_startup_banner=False,
    )
    # Remainder of the cut-off squeeze MUST NOT be classified
    assert predict_calls[0] == 0
    assert res.completed_demonstrations == 0
    assert res.last_reveal is None
    assert res.discarded_episodes == 1
    # Once hand opens at the end, session recovers cleanly back to Stage 2 AWAITING_CONTACT
    assert res.final_stage is ShowcaseStage.AWAITING_CONTACT
    assert "Hand released" in res.final_notice

    # Follow-up: after full release, a subsequent clean squeeze IS classified normally
    frames_two = [idle] * 3 + squeeze_frames + [idle] * 20 + squeeze_frames + [idle] * 30
    worker2 = _OpusFaultWorker(frames_two)
    binding2 = {"Index-Tip": (worker2, "Index-Tip"), "Middle-Tip": (worker2, "Middle-Tip")}
    t2 = [0.0]

    def _clock2() -> float:
        t2[0] += 1.0 / 91.0
        return t2[0]

    predict_calls2 = [0]

    def _counting_predict2(ep):
        predict_calls2[0] += 1
        return bundle.model.predict(ep)

    res2 = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker2], finger_specs, binding2, n_pts_by_name),
        predictor=_counting_predict2,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_clock2,
        sleep_fn=lambda _s: None,
        max_frames=len(frames_two),
        auto_reset_after_reveal=True,
        print_startup_banner=False,
    )
    assert predict_calls2[0] == 1  # only the second clean squeeze was classified
    assert res2.completed_demonstrations == 1


def test_live_c_key_refused_during_hold_abort_while_loaded():
    """P3: Pressing 'c' while waiting for release after a long-hold abort must refuse zero-tare under load."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    # 2 idle + 35 continuous active frames (triggers hold_abort around frame 20; fingers remain loaded)
    worker = WorkerCls(0, [idle] * 2 + [active] * 35)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 0.3  # > 5.5 s hold_abort_s by frame 20
        return t_state[0]

    polls = [0]

    def _keys():
        polls[0] += 1
        # Press 'c' well after hold_aborted=True while fingers are still pressing
        return "c" if polls[0] == 30 else None

    res = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
        hold_abort_s=5.5,
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=_keys,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=35,
        print_startup_banner=False,
    )
    assert worker.rezero_calls == 0
    assert "open hand in free air before zeroing" in res.final_notice


def test_live_recovery_viewer_startup_grace_and_transient_retry():
    """P2: Startup grace window and single transient viewer poll failure do not exit with code 4."""
    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    WorkerCls = _make_fake_2f_worker_class()
    idle, _active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}

    worker = WorkerCls(0, [idle] * 25)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 0.5
        return t_state[0]

    # First 4 polls False during 8 s startup grace -> then True -> 1 transient False -> True
    outcomes = [False, False, False, False, True, False, True, True, True]
    poll_idx = [0]

    def _viewer_check() -> bool:
        val = outcomes[min(poll_idx[0], len(outcomes) - 1)]
        poll_idx[0] += 1
        return val

    res = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=20,
        viewer_liveness_check=_viewer_check,
        viewer_check_interval_s=1.0,
        viewer_startup_grace_s=8.0,
        viewer_close_retries=2,
        print_startup_banner=False,
    )
    assert res.exit_code == 0
    assert res.recovery_state == ShowcaseHealthState.LIVE


def test_mode_b_startup_banner_zero_vision_and_c_key_refused_in_contact_and_reconnect_stderr(
    capsys: pytest.CaptureFixture[str],
):
    """P2: Mode B banner shows 0% vision (never CAMERA + TOUCH or BLIND), 'c' refused in contact, reconnect logs stderr."""
    from paxini_grip.showcase_runtime import format_showcase_startup_banner

    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    banner_b = "\n".join(
        format_showcase_startup_banner(
            bundle,
            mode="inspect",
            finger_specs=[("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")],
            n_pts_by_name={"Index-Tip": 85, "Middle-Tip": 85},
            is_replay=False,
        )
    )
    assert "KNOWN-PRODUCT QA (0% vision)" in banner_b
    assert "CAMERA + TOUCH" not in banner_b
    assert "BLIND" not in banner_b

    # 'c' pressed while in contact must refuse zero-tare without switching mode
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}
    worker = WorkerCls(0, [idle] * 2 + [active] * 12)
    binding = {"Index-Tip": (worker, "Index-Tip"), "Middle-Tip": (worker, "Middle-Tip")}
    t_state = [0.0]

    def _clock() -> float:
        t_state[0] += 0.05
        return t_state[0]

    polls = [0]

    def _keys():
        polls[0] += 1
        return "c" if polls[0] == 7 else None

    res_c = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([worker], finger_specs, binding, n_pts_by_name),
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=_keys,
        clock=_clock,
        sleep_fn=lambda _s: None,
        max_frames=12,
        print_startup_banner=False,
    )
    assert worker.rezero_calls == 0
    assert res_c.mode == "blind"
    assert "open hand in free air before zeroing" in res_c.final_notice

    # Reconnect waiting/retry & final give-up printed to stderr
    disc_worker = WorkerCls(0, [active] * 3 + [RuntimeError("USB unplugged")])
    disc_binding = {"Index-Tip": (disc_worker, "Index-Tip"), "Middle-Tip": (disc_worker, "Middle-Tip")}
    res_fail = LiveShowcaseDriver(
        bundle,
        mode="blind",
        board_opener=lambda _p, _b, _c: ([disc_worker], finger_specs, disc_binding, n_pts_by_name),
    ).run(
        ports=["/dev/cu.usbmodemFAKE0"],
        calibrate=True,
        no_viewer=True,
        key_poller=lambda: None,
        clock=lambda: 0.05,
        sleep_fn=lambda _s: None,
        max_frames=10,
        port_detector=lambda: detect_glove_ports(port_lister=lambda: [], glob_fn=lambda _: []),
        max_reconnect_attempts=4,
        reconnect_interval_s=0.0,
        print_startup_banner=False,
    )
    err = capsys.readouterr().err
    assert res_fail.exit_code == 3
    assert "attempt 1/4" in err
    assert "failed after 4 attempt(s)" in err


def test_abstaining_outputs_never_leak_per_class_limits_across_replay_and_live(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """P1 Honesty: Abstaining cards, terminal output, JSON, and recovery details must never leak per-class limits."""
    from paxini_grip import showcase_rerun as sr
    from paxini_grip.challenge_runner import DEFAULT_GEN5_BREAD_ENVELOPES

    forbidden_limits = ("9.25", "9.35", "18.88", "11.95", "10.63", "9.42")
    forbidden_phrases = ("per-class limit", "predicted-class limit", "effective_ood_threshold")

    def _assert_no_per_class_leak(blob: str, context: str) -> None:
        low = blob.lower()
        for phrase in forbidden_phrases:
            assert phrase not in low, f"Leaked {phrase!r} in {context}:\n{blob}"
        for lim in forbidden_limits:
            assert lim not in blob, f"Leaked per-class limit {lim!r} in {context}:\n{blob}"

    bundle = load_verified_showcase_model(SHIPPED_V2_MODEL, run_self_test=False)
    model_identity = bundle.resolved_identity()

    # 1) Replay suite abstaining scenarios (real fixtures + real model)
    fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "recorded_tactile"
    for sc in sr.REPLAY_SCENARIOS:
        driver = ReplayShowcaseDriver(bundle, mode=sc.mode, product=sc.product)
        d = driver.run_scenario(sc, fixture_dir=fixtures_dir, out_path=None)
        if d.reveals and not d.reveals[-1].outcome.shows_class:
            snap = d.session.snapshot()
            reveal_card = sr.format_reveal(snap.__class__(**{**snap.__dict__, "stage": ShowcaseStage.REVEAL, "reveal": d.reveals[-1]}))
            _assert_no_per_class_leak(reveal_card, f"replay scenario {sc.name} reveal card")
            assert "limit 21.33" in reveal_card

    # 2) ReplayShowcaseDriver across Modes A, B, C for every abstaining outcome & all 6 class envelopes
    fx = _write_synthetic_tactile_fixture(
        tmp_path / "syn_leak_scan.npz",
        finger_names=("Index-Tip", "Middle-Tip"),
        episode_id="syn_leak_scan",
    )
    ep = load_replay_fixture(fx)[0]
    for cls_name, env in DEFAULT_GEN5_BREAD_ENVELOPES.items():
        # Force class_ood rejection for this specific class (distance above per-class max, below global 21.33)
        dist = min(20.5, float(env.max_ood_distance) + 1.5)
        other = next(c for c in bundle.class_names if c != cls_name)
        pred_cls_ood = _make_prediction(
            probs={cls_name: 0.91, other: 0.09},
            is_ood=False,
            ood_distance=dist,
            ood_threshold=21.3335,
        )
        pred_global_ood = _make_prediction(
            probs={cls_name: 0.91, other: 0.09},
            is_ood=True,
            ood_distance=30.5,
            ood_threshold=21.3335,
        )
        pred_unc = _make_prediction(
            probs={cls_name: 0.44, other: 0.41},
            is_ood=False,
            ood_distance=4.2,
            ood_threshold=21.3335,
        )
        for tag, pred_obj in [("class_ood", pred_cls_ood), ("global_ood", pred_global_ood), ("uncertain", pred_unc)]:
            for mode_name, prod in [("blind", None), ("inspect", "croissant"), ("explore", None)]:
                drv = ReplayShowcaseDriver(bundle, mode=mode_name, product=prod, predictor=lambda _t, p=pred_obj: p)
                res = drv.run_episodes([ep], speed=0.0, log_to_rerun=False, no_viewer=True)
                out = res.outcomes[0]
                assert out.abstained is True
                _assert_no_per_class_leak(json.dumps(res.to_dict()), f"replay JSON {cls_name}/{tag}/{mode_name}")
                _assert_no_per_class_leak(
                    json.dumps(
                        assess_showcase_prediction(
                            pred_obj,
                            model_identity=model_identity,
                            mode=mode_name,
                            product=prod,
                            n_fingers=2,
                        )
                    ),
                    f"assess_showcase_prediction {cls_name}/{tag}/{mode_name}",
                )
                snap = drv.last_snapshots[0]
                cards = sr.format_all_cards(snap)
                _assert_no_per_class_leak(cards["reveal"], f"replay card {cls_name}/{tag}/{mode_name}")

    # 3) Live fake-board runs across Modes A, B, C triggering class_ood, global_ood, and uncertain
    WorkerCls = _make_fake_2f_worker_class()
    idle, active = _idle_and_active_2f_frames()
    finger_specs = [("Index-Tip", "index_tip"), ("Middle-Tip", "middle_tip")]
    n_pts_by_name = {"Index-Tip": SPATIAL_TAXELS, "Middle-Tip": SPATIAL_TAXELS}
    live_preds = [
        ("class_ood", _make_prediction(probs={"croissant|verified_fresh": 0.92, "croissant|verified_stale": 0.08}, is_ood=False, ood_distance=11.34, ood_threshold=21.3335)),
        ("global_ood", _make_prediction(probs={"soft_bun|verified_fresh": 0.92, "soft_bun|verified_stale": 0.08}, is_ood=True, ood_distance=29.0, ood_threshold=21.3335)),
        ("uncertain", _make_prediction(probs={"white_sandwich_bread|verified_fresh": 0.45, "white_sandwich_bread|verified_stale": 0.42}, is_ood=False, ood_distance=4.5, ood_threshold=21.3335)),
    ]
    for tag, pred_obj in live_preds:
        for mode_name, prod in [("blind", None), ("inspect", "croissant"), ("explore", None)]:
            # Provide 2 touches in Mode A/B (so retryable UNCERTAIN/OOD reaches Stage 6 Reveal) and 'f' in Mode C
            if mode_name == "explore":
                frames = [idle] * 4 + [active] * 25 + [idle] * 45
                polls = [0]
                key_fn = lambda p=polls: (p.__setitem__(0, p[0] + 1) or ("f" if p[0] == 55 else None))
            else:
                frames = [idle] * 4 + [active] * 25 + [idle] * 25 + [active] * 25 + [idle] * 45
                key_fn = lambda: None
            w = WorkerCls(0, frames)
            binding = {"Index-Tip": (w, "Index-Tip"), "Middle-Tip": (w, "Middle-Tip")}
            t_s = [0.0]

            def _clk(ts=t_s) -> float:
                ts[0] += 1.0 / 91.0
                return ts[0]

            capsys.readouterr()
            mgr = ShowcaseFailureRecoveryManager()
            res = LiveShowcaseDriver(
                bundle,
                mode=mode_name,
                product=prod,
                recovery=mgr,
                board_opener=lambda _p, _b, _c, wrk=w, bnd=binding: ([wrk], finger_specs, bnd, n_pts_by_name),
                predictor=lambda _ep, p=pred_obj: p,
            ).run(
                ports=["/dev/cu.usbmodemFAKE0"],
                calibrate=True,
                no_viewer=True,
                key_poller=key_fn,
                clock=_clk,
                sleep_fn=lambda _s: None,
                max_frames=len(frames),
                auto_reset_after_reveal=True,
                print_startup_banner=True,
            )
            captured = capsys.readouterr()
            assert res.last_reveal is not None and not res.last_reveal.outcome.shows_class
            assert "limit 21.33" in (res.last_reveal.ood_text or "")
            _assert_no_per_class_leak(captured.out + "\n" + captured.err, f"live terminal {tag}/{mode_name}")
            _assert_no_per_class_leak(res.last_reveal.ood_text or "", f"live reveal ood_text {tag}/{mode_name}")
            _assert_no_per_class_leak(" ".join(res.last_reveal.reasons), f"live reveal reasons {tag}/{mode_name}")
            _assert_no_per_class_leak(json.dumps(mgr.event_log), f"live recovery event_log {tag}/{mode_name}")

    # 4) NO_MODEL_OUTPUT abstention cards across Modes A, B, C
    from paxini_grip.showcase_flow import MODE_PROFILES, build_reveal

    for mode_enum, prod in [
        (ShowcaseMode.BLIND_IDENTIFICATION, None),
        (ShowcaseMode.KNOWN_PRODUCT_QA, "croissant"),
        (ShowcaseMode.ACTIVE_EXPLORATION, None),
    ]:
        no_out_card = build_reveal(MODE_PROFILES[mode_enum], model_identity, None, n_touches=1, product=prod)
        assert no_out_card.outcome is PredictionOutcome.NO_MODEL_OUTPUT
        _assert_no_per_class_leak(
            " ".join([no_out_card.headline, no_out_card.ood_text or "", *no_out_card.reasons]),
            f"no_model_output {mode_enum.value}",
        )
