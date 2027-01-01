"""Regression tests for one-file worker provisioning, incremental sync, and Indonesian HUD upload visibility."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

from paxini_grip.hf_sync import DEFAULT_PUBLIC_DATASET_REPO, LocalStagingHFBackend
from paxini_grip.i18n import SUPPORTED_LANGUAGES, missing_translations
from paxini_grip.rerun_ui import WorkerHudSnapshot, format_worker_status_markdown
from paxini_grip.worker_lifecycle import (
    ONE_TIME_PROVISION_FILENAME,
    WorkerPaths,
    import_one_time_provisioning_file,
    load_worker_config,
    load_worker_secret_token,
    provision_worker,
)
from paxini_grip.worker_mode import (
    SYNC_BATCH_FLUSH_EVERY,
    PendingSyncQueue,
    SyncStatusTracker,
    _flush_pending_sync_queue,
    run_worker_mode,
    sync_worker_pending_shifts,
)

FAKE_WORKER_TOKEN = "tok_fake_worker_write_0123456789"


def _write_fake_shift(shift_dir: Path, n_eps: int = 2) -> None:
    ds_root = shift_dir / "indextip_middletip"
    ep_dir = ds_root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    for idx in range(1, n_eps + 1):
        eid = f"ep_{idx:04d}"
        (ep_dir / f"{eid}.npz").write_bytes(b"FAKE_NPZ_BYTES")
        (ep_dir / f"{eid}_meta.json").write_text(
            json.dumps({"episode_id": eid, "batch_id": "B20270101-TEST"}),
            encoding="utf-8",
        )
        episodes.append(
            {
                "episode_id": eid,
                "npz_file": f"episodes/{eid}.npz",
                "meta_file": f"episodes/{eid}_meta.json",
                "content_sha256": f"sha_{idx:04d}",
            }
        )
    (ds_root / "manifest.json").write_text(
        json.dumps(
            {
                "task": "worker_batch_ground_truth",
                "finger_names": ["Index-Tip", "Middle-Tip"],
                "n_taxels_per_finger": 85,
                "episodes": episodes,
            }
        ),
        encoding="utf-8",
    )


def test_one_file_provisioning_imports_repairs_stale_repo_preserves_data_and_deletes_file(
    tmp_path: Path, monkeypatch
):
    worker_home = tmp_path / "worker_home"
    downloads = tmp_path / "Downloads"
    downloads.mkdir(parents=True)
    paths = WorkerPaths.resolve(worker_home)
    paths.ensure_dirs()

    # Pre-existing legacy station state (stale repo, existing device_id, queued shift, batch_tasks)
    provision_worker(
        paths,
        device_id="glove_win_02",
        site_id="pabrik_roti_a",
        default_language="id",
        hf_dataset_repo="YiChuLau/paxini-factory-shifts",
    )
    tasks_path = paths.config_dir / "batch_tasks.json"
    tasks_path.write_text(json.dumps({"tasks": [{"task_id": "T1"}]}), encoding="utf-8")
    shift_dir = paths.shifts_dir / "20270101_glove_win_02"
    _write_fake_shift(shift_dir, n_eps=3)
    queue = PendingSyncQueue(paths.state_dir / "sync_queue.json")
    queue.add("20270101_glove_win_02", shift_dir, 3)

    # Minimal drop file in Downloads (no schema key required)
    drop_file = downloads / ONE_TIME_PROVISION_FILENAME
    drop_file.write_text(
        json.dumps(
            {
                "hf_token": FAKE_WORKER_TOKEN,
                "hf_dataset_repo": DEFAULT_PUBLIC_DATASET_REPO,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    res = import_one_time_provisioning_file(paths)
    assert res["imported"] is True
    assert res["deleted_source"] is True
    assert not drop_file.exists()
    assert FAKE_WORKER_TOKEN not in json.dumps(res)

    cfg = load_worker_config(paths)
    assert cfg is not None
    assert cfg.device_id == "glove_win_02"
    assert cfg.site_id == "pabrik_roti_a"
    assert cfg.default_language == "id"
    assert cfg.hf_dataset_repo == DEFAULT_PUBLIC_DATASET_REPO
    assert load_worker_secret_token(paths, config=cfg) == FAKE_WORKER_TOKEN

    # Existing batch_tasks and pending queue remain intact
    assert json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"][0]["task_id"] == "T1"
    assert PendingSyncQueue(paths.state_dir / "sync_queue.json").total() == 3


def test_one_file_provisioning_rejects_disallowed_repo_and_admin_token(tmp_path: Path):
    paths = WorkerPaths.resolve(tmp_path / "worker_home")
    paths.ensure_dirs()
    drop_file = paths.root / ONE_TIME_PROVISION_FILENAME

    # Disallowed repo -> fail-closed
    drop_file.write_text(
        json.dumps({"hf_token": FAKE_WORKER_TOKEN, "hf_dataset_repo": "evil/hijack-repo"}),
        encoding="utf-8",
    )
    res_bad_repo = import_one_time_provisioning_file(paths, search_dirs=[paths.root])
    assert res_bad_repo["imported"] is False
    assert "disallowed_dataset_repo" in res_bad_repo["reason"]
    assert load_worker_secret_token(paths) is None

    # Admin-prefixed token -> fail-closed
    drop_file.write_text(
        json.dumps(
            {
                "hf_token": "admin_super_secret_token_999",
                "hf_dataset_repo": DEFAULT_PUBLIC_DATASET_REPO,
            }
        ),
        encoding="utf-8",
    )
    res_admin = import_one_time_provisioning_file(paths, search_dirs=[paths.root])
    assert res_admin["imported"] is False
    assert res_admin["reason"] == "rejected_privileged_token"
    assert load_worker_secret_token(paths) is None


def test_sync_worker_pending_shifts_imports_drop_file_and_uploads_immediately(
    tmp_path: Path, monkeypatch, capsys
):
    worker_home = tmp_path / "worker_home"
    paths = WorkerPaths.resolve(worker_home)
    paths.ensure_dirs()
    shift_dir = paths.shifts_dir / "20270101_glove_win_02"
    _write_fake_shift(shift_dir, n_eps=4)

    drop_file = paths.root / ONE_TIME_PROVISION_FILENAME
    drop_file.write_text(
        json.dumps(
            {
                "hf_token": FAKE_WORKER_TOKEN,
                "hf_dataset_repo": DEFAULT_PUBLIC_DATASET_REPO,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    staging = LocalStagingHFBackend(tmp_path / "staging_hf")
    staging.create_repo(repo_id=DEFAULT_PUBLIC_DATASET_REPO, repo_type="dataset", private=False)

    from paxini_grip.hf_sync import push_shift_dataset

    def _push(*args, **kwargs):
        kwargs["api_client"] = staging
        return push_shift_dataset(*args, **kwargs)

    out = sync_worker_pending_shifts(worker_home=worker_home, push_fn=_push)
    assert out["ok"] is True
    assert out["pending_before"] == 4
    assert out["pending_after"] == 0
    assert not drop_file.exists()
    assert load_worker_secret_token(paths) == FAKE_WORKER_TOKEN
    captured = capsys.readouterr().out
    assert "[worker-sync] uploaded shift 20270101_glove_win_02" in captured
    assert FAKE_WORKER_TOKEN not in captured


def test_flush_logs_failure_and_redacts_token(tmp_path: Path, capsys):
    shift_dir = tmp_path / "shifts" / "20270101_glove_win_02"
    _write_fake_shift(shift_dir, n_eps=2)
    q = PendingSyncQueue(tmp_path / "sync_queue.json")
    q.add("20270101_glove_win_02", shift_dir, 2)
    tracker = SyncStatusTracker(enabled=True)
    tracker.mark_new_data(2)

    def _fail_push(*args, **kwargs):
        raise RuntimeError(f"401 Unauthorized for token={FAKE_WORKER_TOKEN}")

    ok = _flush_pending_sync_queue(
        sync_queue=q,
        sync=tracker,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        worker_id="glove_win_02",
        extra_files=(),
        token=FAKE_WORKER_TOKEN,
        push_fn=_fail_push,
    )
    assert ok is False
    assert tracker.status == "error"
    assert FAKE_WORKER_TOKEN not in tracker.last_error
    assert "[REDACTED]" in tracker.last_error
    out = capsys.readouterr().out
    assert "[worker-sync] upload failed (error)" in out
    assert FAKE_WORKER_TOKEN not in out


def test_indonesian_hud_shows_pending_count_last_ok_and_error():
    assert missing_translations() == {}
    # Unprovisioned / disabled with pending samples -> clear warning badge + count
    snap_disabled = WorkerHudSnapshot(lang="id", sync_status="disabled", sync_pending=34)
    md_disabled = format_worker_status_markdown(snap_disabled)
    assert "🟠" in md_disabled
    assert "Belum terkirim (34 menunggu)" in md_disabled

    # Error with pending count + last ok timestamp + concise error
    snap_err = WorkerHudSnapshot(
        lang="id",
        sync_status="error",
        sync_pending=34,
        sync_last_ok_utc="2027-01-01T09:15:00+00:00",
        sync_last_error="401 Unauthorized",
    )
    md_err = format_worker_status_markdown(snap_err)
    assert "🔴" in md_err
    assert "Gagal kirim (34 menunggu)" in md_err
    assert "Terakhir terkirim: 2027-01-01 09:15:00 UTC" in md_err
    assert "Kendala kirim: 401 Unauthorized" in md_err

    # All 4 languages render pending disabled/error states without error
    for lang in SUPPORTED_LANGUAGES:
        md = format_worker_status_markdown(
            WorkerHudSnapshot(
                lang=lang,
                sync_status="disabled",
                sync_pending=7,
                sync_last_ok_utc="2027-01-01T09:00:00+00:00",
            )
        )
        assert "7" in md and "🟠" in md


def test_incremental_upload_defaults_do_not_wait_ten_minutes():
    sig = inspect.signature(run_worker_mode)
    assert float(sig.parameters["sync_interval_s"].default) <= 120.0
    assert 1 <= int(SYNC_BATCH_FLUSH_EVERY) <= 10


def test_windows_iss_handles_post_install_one_file_provisioning():
    iss = (
        Path(__file__).resolve().parents[1] / "packaging" / "windows" / "paxini_grip.iss"
    ).read_text(encoding="utf-8")
    assert "CurStepChanged(CurStep: TSetupStep)" in iss
    assert "paxini_provision.json" in iss
    assert "worker-sync" in iss


def test_auto_device_id_never_uses_raw_computername_or_hostname(tmp_path: Path, monkeypatch):
    """D2 privacy blocker: auto-generated device_id must be opaque random hex, never raw COMPUTERNAME/HOSTNAME."""
    import re
    from paxini_grip.worker_lifecycle import _default_auto_device_id

    monkeypatch.setenv("COMPUTERNAME", "SECRET-BAKERY-LAPTOP-99")
    monkeypatch.setenv("HOSTNAME", "SECRET-HOST-99")

    dev1 = _default_auto_device_id()
    dev2 = _default_auto_device_id()
    assert re.match(r"^glove_(?:win_)?[0-9a-f]{8}$", dev1), dev1
    assert dev1 != dev2
    for forbidden in ("SECRET", "BAKERY", "LAPTOP", "HOST", "99"):
        assert forbidden not in dev1.upper()

    paths = WorkerPaths.resolve(tmp_path / "fresh_home")
    paths.ensure_dirs()
    drop_file = paths.root / ONE_TIME_PROVISION_FILENAME
    drop_file.write_text(
        json.dumps(
            {
                "hf_token": FAKE_WORKER_TOKEN,
                "hf_dataset_repo": DEFAULT_PUBLIC_DATASET_REPO,
                "device_id": "__AUTO_COMPUTERNAME__",
            }
        ),
        encoding="utf-8",
    )
    res = import_one_time_provisioning_file(paths, search_dirs=[paths.root])
    assert res["imported"] is True
    cfg = load_worker_config(paths)
    assert cfg is not None
    assert re.match(r"^glove_(?:win_)?[0-9a-f]{8}$", cfg.device_id), cfg.device_id
    for forbidden in ("SECRET", "BAKERY", "LAPTOP", "HOST", "99"):
        assert forbidden not in cfg.device_id.upper()

