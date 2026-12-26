"""Regression tests for one-click macOS worker packaging, provisioning & lifecycle (Section 8)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest

from paxini_grip.cli import build_parser
from paxini_grip.transport import PortInfo
from paxini_grip.worker_hardware import BoardDiscoveryInfo, HardwareAutoDetector, HardwareFrameSample
from paxini_grip.worker_lifecycle import (
    ModelReleaseManager,
    WorkerPaths,
    check_for_updates,
    is_worker_provisioned,
    load_worker_config,
    load_worker_secret_token,
    provision_worker,
    redact_config_for_log,
    run_worker_startup,
    validate_worker_environment,
    verify_model_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL_NPZ = REPO_ROOT / "models" / "paper_bag_tacnet.npz"
REAL_MODEL_META = REPO_ROOT / "models" / "paper_bag_tacnet_meta.json"
REAL_SOFT_MODEL_NPZ = REPO_ROOT / "models" / "soft_bread_tacnet.npz"


def _load_script_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_environment_validation_pass_and_failure_modes(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    ok_report = validate_worker_environment(paths)
    assert ok_report.ok is True
    assert ok_report.missing_packages == ()
    assert ok_report.free_disk_mb > 0

    # Simulated missing required dependency
    def fake_import(name: str):
        if name == "rerun":
            raise ImportError("rerun missing")
        return __import__(name)

    bad_pkg = validate_worker_environment(paths, import_fn=fake_import)
    assert bad_pkg.ok is False
    assert "rerun" in bad_pkg.missing_packages

    # Simulated insufficient disk space
    low_disk = validate_worker_environment(paths, min_free_disk_mb=1e12)
    assert low_disk.ok is False
    assert any(c.name == "disk_space" and not c.ok for c in low_disk.checks)


def test_admin_provisioning_separates_secrets_from_worker_config(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    assert is_worker_provisioned(paths) is False

    # Use a clearly synthetic non-secret placeholder string (not matching real token regex)
    sample_cred = "test_private_factory_credential_001"
    res = provision_worker(
        paths,
        device_id="glove_bakery_01",
        site_id="hcmc_line_a",
        default_language="vi",
        product_catalog=("flaky_croissant", "stale_baguette", "fresh_soft_bun"),
        hf_model_repo="YiChuLau/paxini-factory-model",
        hf_dataset_repo="YiChuLau/paxini-factory-shifts",
        hf_token=sample_cred,
        seed_model_path=REAL_MODEL_NPZ,
    )
    assert res["provisioned"] is True
    assert res["token_stored"] is True
    assert res["seeded_release"] == "v0_initial"
    assert is_worker_provisioned(paths) is True

    # Non-secret config MUST NOT contain the token
    raw_cfg_txt = paths.config_path.read_text(encoding="utf-8")
    assert sample_cred not in raw_cfg_txt
    cfg = load_worker_config(paths)
    assert cfg is not None
    assert cfg.device_id == "glove_bakery_01"
    assert cfg.site_id == "hcmc_line_a"
    assert cfg.default_language == "vi"
    assert cfg.product_catalog == ("flaky_croissant", "stale_baguette", "fresh_soft_bun")

    # Secrets file has strict 0o600 permissions inside 0o700 directory on POSIX (NTFS ACLs on Windows)
    assert paths.secrets_path.exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(paths.secrets_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(paths.secrets_path.stat().st_mode) == 0o600
    assert load_worker_secret_token(paths) == sample_cred

    # Log redaction never exposes token
    safe_log = json.dumps(redact_config_for_log(cfg))
    assert sample_cred not in safe_log


def test_model_integrity_versioned_releases_corrupted_rejection_and_rollback(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    mgr = ModelReleaseManager(paths)

    # 1. Verify real shipped models pass integrity & forward smoke test
    chk1 = verify_model_integrity(REAL_MODEL_NPZ)
    assert chk1.ok is True and len(chk1.sha256) == 64
    chk2 = verify_model_integrity(REAL_SOFT_MODEL_NPZ)
    assert chk2.ok is True

    # 2. Install v1 (7-class model) and v2 (2-class model)
    r1 = mgr.install_release(version_id="v1_paper_bag", model_path=REAL_MODEL_NPZ, meta_path=REAL_MODEL_META)
    assert r1.ok is True and mgr.active_version_id() == "v1_paper_bag"

    r2 = mgr.install_release(version_id="v2_soft_bread", model_path=REAL_SOFT_MODEL_NPZ)
    assert r2.ok is True and mgr.active_version_id() == "v2_soft_bread"
    assert mgr.previous_version_id() == "v1_paper_bag"

    # 3. Corrupted update (truncated/garbage bytes) is rejected; active v2 remains untouched!
    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE_12345")
    r_bad = mgr.install_release(version_id="v3_corrupt", model_path=corrupt_npz)
    assert r_bad.ok is False
    assert "Corrupted" in r_bad.reason or "Invalid" in r_bad.reason
    assert mgr.active_version_id() == "v2_soft_bread"

    # 4. Incomplete .npz missing REQUIRED_WEIGHT_KEYS is rejected!
    missing_keys_npz = tmp_path / "partial.npz"
    np.savez(missing_keys_npz, dummy=np.zeros((2, 2), dtype=np.float32))
    r_partial = mgr.install_release(version_id="v3_partial", model_path=missing_keys_npz)
    assert r_partial.ok is False
    assert "missing required keys" in r_partial.reason
    assert mgr.active_version_id() == "v2_soft_bread"

    # 5. SHA-256 mismatch is rejected!
    r_sha = mgr.install_release(
        version_id="v3_bad_sha",
        model_path=REAL_MODEL_NPZ,
        expected_sha256="0" * 64,
    )
    assert r_sha.ok is False
    assert "SHA-256 mismatch" in r_sha.reason
    assert mgr.active_version_id() == "v2_soft_bread"

    # 6. Failed self-test triggers automatic atomic rollback to v2!
    r_fail_test = mgr.install_release(
        version_id="v3_selftest_fail",
        model_path=REAL_MODEL_NPZ,
        self_test_fn=lambda _dir: (False, "simulated self-test failure"),
    )
    assert r_fail_test.ok is False
    assert r_fail_test.rolled_back is True
    assert r_fail_test.active_version == "v2_soft_bread"
    assert mgr.active_version_id() == "v2_soft_bread"

    # 7. Manual rollback switches atomically from v2 back to v1
    rb = mgr.rollback()
    assert rb.ok is True
    assert rb.rolled_back is True
    assert rb.active_version == "v1_paper_bag"
    assert mgr.active_version_id() == "v1_paper_bag"

    # 8. If active release file gets corrupted on disk, load_active_model auto-rolls back to previous!
    cur_model = mgr.active_release_dir() / "paper_bag_tacnet.npz"  # type: ignore[operator]
    cur_model.write_bytes(b"corrupted_on_disk")
    loaded = mgr.load_active_model(fallback_model_path=REAL_MODEL_NPZ, pull_from_hf=False)
    assert loaded.ok is True
    assert loaded.source == "rolled_back"
    assert loaded.version_id == "v2_soft_bread"


def test_offline_compatible_update_checker(tmp_path: Path):
    # No manifest configured -> offline
    u_off = check_for_updates(current_app_version="0.1.0", manifest_source=None)
    assert u_off.status == "offline"

    # Unreachable local file -> offline (never raises)
    u_missing = check_for_updates(current_app_version="0.1.0", manifest_source=str(tmp_path / "missing.json"))
    assert u_missing.status == "offline"

    # Manifest with newer model generation -> update_available
    man = tmp_path / "update_manifest.json"
    man.write_text(
        json.dumps({"latest_app_version": "0.1.0", "latest_model_generation": 5, "release_notes": "Gen 5"}),
        encoding="utf-8",
    )
    u_avail = check_for_updates(
        current_app_version="0.1.0",
        current_model_generation=3,
        manifest_source=str(man),
    )
    assert u_avail.status == "update_available"
    assert u_avail.latest_model_generation == 5

    # Up to date
    u_cur = check_for_updates(
        current_app_version="0.1.0",
        current_model_generation=5,
        manifest_source=str(man),
    )
    assert u_cur.status == "up_to_date"


def test_worker_startup_orchestrator_offline_and_connected(tmp_path: Path):
    worker_home = tmp_path / "worker_home"
    paths = WorkerPaths.resolve(worker_home)
    provision_worker(
        paths,
        device_id="glove_02",
        site_id="bakery_west",
        default_language="en",
        seed_model_path=REAL_MODEL_NPZ,
    )

    # Disconnected glove still succeeds environment + model load and guides worker cleanly
    det_none = HardwareAutoDetector(port_lister=lambda: [])
    rep_none = run_worker_startup(
        root_dir=worker_home,
        fallback_model_path=REAL_MODEL_NPZ,
        pull_from_hf=False,
        detector=det_none,
    )
    assert rep_none.ok is True
    assert rep_none.environment.ok is True
    assert rep_none.model.ok is True
    assert rep_none.hardware.connected is False
    assert rep_none.hardware.prompt_text == "Please connect your glove."

    # Connected 2-finger glove auto-discovers cleanly
    p1 = PortInfo("/dev/cu.usbmodem301", "Paxini__Adapter", "USB VID:PID=28E9:018A")
    b1 = BoardDiscoveryInfo(
        port=p1.device,
        description=p1.description,
        hwid=p1.hwid,
        firmware="ADAPTER_FW02.40",
        active_modules=("Thumb-Tip", "Index-Tip"),
        point_counts={"Thumb-Tip": 85, "Index-Tip": 85},
        measured_rate_hz=91.0,
        comms_ok=True,
        is_paxini_usb=True,
    )
    f1 = [
        HardwareFrameSample(
            timestamp_s=0.0,
            forces_n={"Thumb-Tip": (0.0, 0.0, 0.04), "Index-Tip": (0.0, 0.0, 0.03)},
            distributed_lsb={"Thumb-Tip": [(0, 0, 0)] * 85, "Index-Tip": [(0, 0, 0)] * 85},
        )
    ]
    det_ok = HardwareAutoDetector(
        port_lister=lambda: [p1],
        board_prober=lambda *a, **kw: (b1, f1),
    )
    rep_ok = run_worker_startup(
        root_dir=worker_home,
        fallback_model_path=REAL_MODEL_NPZ,
        pull_from_hf=False,
        detector=det_ok,
    )
    assert rep_ok.ok is True
    assert rep_ok.hardware.connected is True
    assert rep_ok.hardware.discovery.config is not None
    assert rep_ok.hardware.discovery.config.glove_mode == "2finger_pinch"


def test_macos_app_bundle_build_smoke_dry_run_and_no_gatekeeper_bypass(tmp_path: Path):
    builder = _load_script_module("scripts/build_macos_worker_app.py", "build_macos_worker_app")
    res = builder.build_macos_app_bundle(
        out_dir=tmp_path / "dist",
        repo_root=REPO_ROOT,
        python_path=Path(sys.executable),
        bundle_model=True,
        check_signing=False,
    )
    app_bundle = Path(res["app_bundle"])
    plist_path = Path(res["info_plist"])
    launcher_path = Path(res["launcher"])
    manifest_path = Path(res["manifest"])

    assert app_bundle.is_dir() and app_bundle.name == "Paxini Grip.app"
    assert plist_path.is_file()
    assert launcher_path.is_file()
    assert manifest_path.is_file()
    assert Path(res["icons"]["png"]).is_file()

    # Validate Info.plist contents
    with plist_path.open("rb") as fh:
        plist = plistlib.load(fh)
    assert plist["CFBundleName"] == "Paxini Grip"
    assert plist["CFBundleIdentifier"] == "com.paxini.grip.worker"
    assert plist["CFBundleExecutable"] == "paxini-grip-launcher"
    assert plist["CFBundlePackageType"] == "APPL"

    # Launcher must have executable bit set on POSIX
    if sys.platform != "win32":
        mode = launcher_path.stat().st_mode
        assert bool(mode & stat.S_IXUSR)

    # Validate version manifest & signing instructions
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["bundle_identifier"] == "com.paxini.grip.worker"
    assert "codesign" in manifest["signing_commands"]
    assert "notarize" in manifest["signing_commands"]

    # Security compliance: ZERO Gatekeeper or quarantine bypasses in launcher, builder, or installer!
    forbidden_security_bypasses = (
        "xattr -d com.apple.quarantine",
        "xattr -dr com.apple.quarantine",
        "spctl --master-disable",
    )
    for checked_path in (
        launcher_path,
        REPO_ROOT / "scripts" / "build_macos_worker_app.py",
        REPO_ROOT / "scripts" / "install_worker_macos.sh",
    ):
        txt = checked_path.read_text(encoding="utf-8")
        for bad in forbidden_security_bypasses:
            assert bad not in txt, f"Forbidden Gatekeeper/quarantine bypass {bad!r} found in {checked_path}"

    # Execute bash launcher --dry-run end-to-end on POSIX hosts (Windows has its own PE launcher)
    if sys.platform != "win32":
        env = dict(os.environ)
        env["PAXINI_WORKER_HOME"] = str(tmp_path / "dry_run_home")
        env.pop("PAXINI_PYTHON", None)
        proc = subprocess.run(
            [str(launcher_path), "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Launcher dry-run failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        assert payload["environment"]["ok"] is True
        assert payload["model"]["ok"] is True
        assert (tmp_path / "dry_run_home" / "logs" / "launcher.log").exists()


def test_worker_cli_subcommands_parse_cleanly():
    parser = build_parser()
    a1 = parser.parse_args(
        [
            "provision-worker",
            "--device-id",
            "glove_01",
            "--site-id",
            "bakery_a",
            "--language",
            "en",
        ]
    )
    assert a1.device_id == "glove_01" and a1.site_id == "bakery_a"
    a2 = parser.parse_args(["worker-status", "--no-sync"])
    assert a2.no_sync is True
    a3 = parser.parse_args(["worker-rollback", "--target-version", "v0_initial"])
    assert a3.target_version == "v0_initial"

    prov_script = _load_script_module("scripts/provision_worker.py", "provision_worker_script")
    assert "--device-id" in prov_script.build_parser().format_help()


def test_hf_sync_skips_duplicate_release_preserves_previous_and_installs_new_model(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    provision_worker(
        paths,
        device_id="glove_hf_01",
        site_id="bakery_a",
        hf_model_repo="org/paxini-private-model",
        hf_token="test_private_factory_credential_002",
    )
    mgr = ModelReleaseManager(paths)
    assert mgr.install_release(version_id="v1_old", model_path=REAL_SOFT_MODEL_NPZ).ok
    assert mgr.install_release(version_id="v2_active", model_path=REAL_MODEL_NPZ, meta_path=REAL_MODEL_META).ok
    assert mgr.active_version_id() == "v2_active"
    assert mgr.previous_version_id() == "v1_old"
    releases_before = sorted(p.name for p in paths.releases_dir.iterdir() if p.is_dir())

    # Remote HF returns byte-identical model -> must NOT create a duplicate release or clobber previous!
    def fake_pull_identical(*, model_repo, local_model_path, token):
        shutil.copy2(REAL_MODEL_NPZ, local_model_path)
        return {"updated": True, "model_generation": 9, "path": str(local_model_path)}

    res_same = mgr.load_active_model(pull_from_hf=True, hf_pull_fn=fake_pull_identical)
    assert res_same.ok is True
    assert res_same.version_id == "v2_active"
    assert res_same.source == "release_current"
    assert mgr.active_version_id() == "v2_active"
    assert mgr.previous_version_id() == "v1_old"
    assert sorted(p.name for p in paths.releases_dir.iterdir() if p.is_dir()) == releases_before

    # Rollback still restores the genuine previous model (v1_old).
    rb = mgr.rollback()
    assert rb.ok is True and rb.active_version == "v1_old"
    # Restore v2_active as current so we can test a genuinely new remote model.
    assert mgr.rollback(target_version="v2_active").ok is True

    # Genuinely different remote model -> installs cleanly and preserves v2_active as previous.
    def fake_pull_new(*, model_repo, local_model_path, token):
        shutil.copy2(REAL_SOFT_MODEL_NPZ, local_model_path)
        return {"updated": True, "model_generation": 10, "path": str(local_model_path)}

    res_new = mgr.load_active_model(pull_from_hf=True, hf_pull_fn=fake_pull_new)
    assert res_new.ok is True
    assert res_new.source == "hf_sync"
    assert res_new.version_id is not None and res_new.version_id.startswith("hf_gen_10_")
    assert mgr.active_version_id() == res_new.version_id
    assert mgr.previous_version_id() == "v2_active"


def test_load_active_model_catches_valid_npz_tampering_via_manifest_sha256(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    mgr = ModelReleaseManager(paths)
    assert mgr.install_release(version_id="v1_soft", model_path=REAL_SOFT_MODEL_NPZ).ok
    assert mgr.install_release(version_id="v2_paper", model_path=REAL_MODEL_NPZ, meta_path=REAL_MODEL_META).ok

    # Replace active model on disk with another *structurally valid* TacNet91Hz .npz (different SHA-256).
    cur_model = mgr.active_release_dir() / "paper_bag_tacnet.npz"  # type: ignore[operator]
    shutil.copy2(REAL_SOFT_MODEL_NPZ, cur_model)

    loaded = mgr.load_active_model(fallback_model_path=REAL_MODEL_NPZ, pull_from_hf=False)
    assert loaded.ok is True
    assert loaded.source == "rolled_back"
    assert loaded.version_id == "v1_soft"


def test_reprovisioning_without_token_preserves_keychain_credential_backend(tmp_path: Path, monkeypatch):
    import paxini_grip.worker_lifecycle as wl

    stored = {}
    monkeypatch.setattr(wl, "_store_keychain_secret", lambda account, secret: (stored.__setitem__(account, secret) or True))
    monkeypatch.setattr(wl, "_read_keychain_secret", lambda account: stored.get(account))

    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    r1 = provision_worker(
        paths,
        device_id="glove_kc_01",
        site_id="bakery_a",
        default_language="en",
        hf_model_repo="org/model",
        hf_token="test_keychain_cred_999",
        use_macos_keychain=True,
    )
    assert r1["credential_backend"] == "macos_keychain"
    assert load_worker_secret_token(paths) == "test_keychain_cred_999"

    # Re-run provisioning without hf_token (e.g. changing language/site) -> must keep macos_keychain backend!
    r2 = provision_worker(
        paths,
        device_id="glove_kc_01",
        site_id="bakery_b",
        default_language="ms",
        hf_model_repo="org/model",
    )
    assert r2["credential_backend"] == "macos_keychain"
    cfg = load_worker_config(paths)
    assert cfg is not None and cfg.credential_backend == "macos_keychain"
    assert load_worker_secret_token(paths) == "test_keychain_cred_999"
