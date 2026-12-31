"""Deterministic regression tests for Lightsail incremental/cached data sync.

Verifies that:
  1. Cached/incremental sync (``deploy/paxini_data_sync.py`` + ``paxini_grip/hf_sync.py``)
     produces the exact same ``dataset_hash``, ``task_dataset_hash``, episode & specimen
     counts, skipped counts (unverified & non-physical), duplicate archive counts, task
     data gates, and cross-archive correction/undo reconciliation results as a fresh full
     parse from scratch.
  2. A warm second run actually uses the per-archive gzipped cache without reparsing zip
     archives (0 ``_inspect_zip`` calls, 100% cache hits) and drops heavy unused metadata
     keys (e.g. ``calibrated_wrench_n``) from cached entries.
  3. Modifying an archive invalidates only that archive's cache entry, reparses only the
     changed archive, and matches a fresh full parse of the updated archive set.
  4. Revision-keyed ``pull_all_shifts`` with ``files_metadata=True`` avoids redundant
     downloads and per-file API calls when the remote revision is unchanged, downloads
     only modified archives when the revision advances, and preserves local archives
     when ``prune_superseded=False``.

Uses only temporary directories (``tmp_path``); never touches ``/var/lib/paxini`` or
performs any network I/O.
"""
from __future__ import annotations

import errno
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zipfile

import pytest

from paxini_grip.hf_sync import DEFAULT_PUBLIC_DATASET_REPO

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_ZIP_DT = (2026, 12, 30, 12, 0, 0)


def _load_data_sync_module():
    spec = importlib.util.spec_from_file_location(
        "paxini_data_sync_inc_test",
        REPO_ROOT / "deploy" / "paxini_data_sync.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_zip_entries(zpath: Path, entries: Mapping[str, bytes]) -> str:
    zpath.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(entries.keys()):
            zi = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, entries[name])
    return _sha256_file(zpath)


def _make_episode_record(
    *,
    ep_id: str,
    specimen_id: str,
    raw_sha: str,
    product_identity: str = "white_sandwich_bread",
    freshness: str = "fresh",
    object_label: str = "white_sandwich_bread",
    source_provenance: str = "original_physical",
    trust_tier: str = "GOLD",
    qc_status: str = "GOLD",
    excluded: bool = False,
    ground_truth_status: str = "verified",
    include_heavy_unused: bool = False,
    recorded_at_utc: str = "2026-12-30T08:00:00Z",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build deterministic (manifest_row, per_episode_meta) for a synthetic episode."""
    npz_rel = f"episodes/{ep_id}.npz"
    meta_rel = f"episodes/{ep_id}_meta.json"
    active_sha = _sha256_bytes(f"active:{raw_sha}".encode("utf-8"))

    manifest_row: Dict[str, Any] = {
        "episode_id": ep_id,
        "npz_file": npz_rel,
        "meta_file": meta_rel,
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "physical_specimen_id": specimen_id,
        "object_label": object_label,
        "ground_truth_label": object_label,
        "trust_tier": trust_tier,
        "source_provenance": source_provenance,
    }

    per_ep_meta: Dict[str, Any] = {
        "schema": "paxini_worker_collection_v2",
        "schema_version": "2.0.0",
        "recorded_at_utc": recorded_at_utc,
        "episode_id": ep_id,
        "physical_specimen_id": specimen_id,
        "sample_id": specimen_id,
        "raw_tactile_sha256": raw_sha,
        "active_contact_tactile_sha256": active_sha,
        "source_provenance": source_provenance,
        "original_source_provenance": source_provenance,
        "provenance": {
            "source_provenance": source_provenance,
            "original_source_provenance": source_provenance,
            "raw_tactile_sha256": raw_sha,
            "active_contact_tactile_sha256": active_sha,
        },
        "raw_tactile_measurements": {
            "raw_tactile_sha256": raw_sha,
            "active_contact_tactile_sha256": active_sha,
        },
        "product_identity": product_identity,
        "freshness": freshness,
        "object_label": object_label,
        "ground_truth_label": object_label,
        "ground_truth_source": "independent_batch_verification",
        "ground_truth_status": ground_truth_status,
        "excluded_from_training": excluded,
        "trust_tier": trust_tier,
        "data_quality_status": {
            "status": qc_status,
            "training_eligible": qc_status in ("GOLD", "SILVER") and not excluded,
            "unused_diag_blob": [1, 2, 3, 4],
        },
        "calibration_and_sensor_health": {
            "calibration_valid": True,
            "unused_sensor_notes": "trimmed_by_slim",
        },
        "derived_features": {"peak_fz": [1.0, 2.0, 3.0]},
    }
    if include_heavy_unused:
        per_ep_meta["calibrated_wrench_n"] = [[0.1, 0.2, 3.4]] * 64
        per_ep_meta["prediction"] = {"top_class": object_label, "probs": [0.9, 0.1]}
    return manifest_row, per_ep_meta


def _build_archive(
    zpath: Path,
    *,
    prefix: str,
    episodes: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    corrections: Sequence[Dict[str, Any]] = (),
    manifest_updated_at: str = "2026-12-30T08:10:00Z",
    packed_at_utc: str = "2026-12-30T08:11:00Z",
) -> str:
    entries: Dict[str, bytes] = {
        "shift_meta.json": json.dumps({"packed_at_utc": packed_at_utc}, sort_keys=True).encode("utf-8"),
    }

    def _p(rel: str) -> str:
        return f"{prefix}/{rel}" if prefix else rel

    manifest_rows: List[Dict[str, Any]] = []
    for mrow, pmeta in episodes:
        manifest_rows.append(mrow)
        entries[_p(mrow["npz_file"])] = f"NPZ_STUB:{mrow['episode_id']}:{mrow['raw_tactile_sha256']}".encode("utf-8")
        entries[_p(mrow["meta_file"])] = json.dumps(pmeta, sort_keys=True).encode("utf-8")

    manifest_doc = {
        "schema": "paxini_factory_shift_v2",
        "updated_at_utc": manifest_updated_at,
        "episodes": manifest_rows,
    }
    entries[_p("manifest.json")] = json.dumps(manifest_doc, sort_keys=True).encode("utf-8")

    if corrections:
        corr_text = "\n".join(json.dumps(c, sort_keys=True) for c in corrections) + "\n"
        entries[_p("corrections.jsonl")] = corr_text.encode("utf-8")

    return _write_zip_entries(zpath, entries)


def _populate_synthetic_dataset(var_dir: Path, *, include_shift2_extra: bool = False) -> Dict[str, Any]:
    """Create deterministic baseline + shift zips (incl. duplicate, unverified, replay, undo & label correction)."""
    baseline_dir = var_dir / "data" / "baseline"
    shifts_dir = var_dir / "data" / "inbox" / "shifts"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    shifts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline archive (root manifest.json, heavy unused calibrated_wrench_n field)
    base_eps = [
        _make_episode_record(
            ep_id="base_ep_001",
            specimen_id="BASE-S001",
            raw_sha=_sha256_bytes(b"tactile:base_ep_001"),
            product_identity="white_sandwich_bread",
            freshness="fresh",
            object_label="white_sandwich_bread",
            include_heavy_unused=True,
        ),
        _make_episode_record(
            ep_id="base_ep_002",
            specimen_id="BASE-S002",
            raw_sha=_sha256_bytes(b"tactile:base_ep_002"),
            product_identity="sourdough_boule",
            freshness="stale",
            object_label="sourdough_boule",
            include_heavy_unused=True,
        ),
    ]
    base_zip = baseline_dir / "baseline_01.zip"
    _build_archive(base_zip, prefix="", episodes=base_eps, packed_at_utc="2026-12-25T00:00:00Z")

    # 2. Shift 1 archive (nested <fingers>/manifest.json, valid + unverified + replay + to-be-undone + to-be-corrected)
    sha_s1_keep = _sha256_bytes(b"tactile:s1_ep_001")
    sha_s1_correct = _sha256_bytes(b"tactile:s1_ep_002_correct")
    sha_s1_undo = _sha256_bytes(b"tactile:s1_ep_003_undo")
    sha_s1_unverified = _sha256_bytes(b"tactile:s1_ep_004_unverified")
    sha_s1_replay = _sha256_bytes(b"tactile:s1_ep_005_replay")

    shift1_eps = [
        _make_episode_record(
            ep_id="s1_ep_001",
            specimen_id="W1-FRESH-S001",
            raw_sha=sha_s1_keep,
            product_identity="white_sandwich_bread",
            freshness="fresh",
            object_label="verified_fresh",
            include_heavy_unused=True,
        ),
        _make_episode_record(
            ep_id="s1_ep_002",
            specimen_id="W1-CORR-S002",
            raw_sha=sha_s1_correct,
            product_identity="white_sandwich_bread",
            freshness="fresh",
            object_label="verified_fresh",
        ),
        _make_episode_record(
            ep_id="s1_ep_003",
            specimen_id="W1-UNDO-S003",
            raw_sha=sha_s1_undo,
            product_identity="white_sandwich_bread",
            freshness="stale",
            object_label="verified_stale",
        ),
        _make_episode_record(
            ep_id="s1_ep_004",
            specimen_id="W1-UNVER-S004",
            raw_sha=sha_s1_unverified,
            product_identity="white_sandwich_bread",
            freshness="fresh",
            object_label="verified_fresh",
            trust_tier="UNVERIFIED",
            qc_status="UNVERIFIED",
        ),
        _make_episode_record(
            ep_id="s1_ep_005",
            specimen_id="W1-REPLAY-S005",
            raw_sha=sha_s1_replay,
            product_identity="white_sandwich_bread",
            freshness="stale",
            object_label="verified_stale",
            source_provenance="recorded_replay",
        ),
    ]
    shift1_zip = shifts_dir / "20261230_shift_01.zip"
    _build_archive(
        shift1_zip,
        prefix="2F_Thumb_Index",
        episodes=shift1_eps,
        manifest_updated_at="2026-12-30T09:00:00Z",
        packed_at_utc="2026-12-30T09:01:00Z",
    )

    # Byte-identical duplicate archive of shift 1
    shift1_dup_zip = shifts_dir / "20261230_shift_01_dup.zip"
    shutil.copy2(shift1_zip, shift1_dup_zip)

    # 3. Shift 2 archive: duplicate tactile SHA-256 of s1_ep_001, a new valid episode,
    #    plus cross-archive corrections.jsonl (undo s1_ep_003, correct_label s1_ep_002 -> stale)
    shift2_eps = [
        _make_episode_record(
            ep_id="s2_dup_of_s1_001",
            specimen_id="W1-FRESH-S001",
            raw_sha=sha_s1_keep,
            product_identity="white_sandwich_bread",
            freshness="fresh",
            object_label="verified_fresh",
        ),
        _make_episode_record(
            ep_id="s2_ep_001",
            specimen_id="W2-STALE-S001",
            raw_sha=_sha256_bytes(b"tactile:s2_ep_001"),
            product_identity="sourdough_boule",
            freshness="stale",
            object_label="verified_stale",
        ),
    ]
    if include_shift2_extra:
        shift2_eps.append(
            _make_episode_record(
                ep_id="s2_ep_002_added",
                specimen_id="W2-ADDED-S002",
                raw_sha=_sha256_bytes(b"tactile:s2_ep_002_added"),
                product_identity="brioche_bun",
                freshness="fresh",
                object_label="verified_fresh",
            )
        )

    shift2_corrections = [
        {
            "correction_id": "corr_undo_s1_003",
            "timestamp_utc": "2026-12-30T10:05:00Z",
            "action": "undo",
            "episode_id": "s1_ep_003",
            "raw_tactile_sha256": sha_s1_undo,
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
            "reason": "accidental_double_pinch",
        },
        {
            "correction_id": "corr_relabel_s1_002",
            "timestamp_utc": "2026-12-30T10:06:00Z",
            "action": "correct_label",
            "episode_id": "s1_ep_002",
            "raw_tactile_sha256": sha_s1_correct,
            "old_label": "verified_fresh",
            "new_label": "verified_stale",
            "source_provenance": "original_physical",
            "original_source_provenance": "original_physical",
            "reason": "supervisor_batch_check",
        },
    ]
    shift2_zip = shifts_dir / "20261230_shift_02.zip"
    _build_archive(
        shift2_zip,
        prefix="2F_Thumb_Index",
        episodes=shift2_eps,
        corrections=shift2_corrections,
        manifest_updated_at="2026-12-30T10:10:00Z",
        packed_at_utc="2026-12-30T10:11:00Z",
    )

    return {
        "baseline_zip": base_zip,
        "shift1_zip": shift1_zip,
        "shift1_dup_zip": shift1_dup_zip,
        "shift2_zip": shift2_zip,
        "undone_specimen": "W1-UNDO-S003",
        "corrected_specimen": "W1-CORR-S002",
    }


def _normalized_sync_summary(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract deterministic comparison fields independent of tmp_path prefixes and wall-clock timestamps."""
    archives_norm = [
        {
            "name": Path(a["path"]).name,
            "role": a["role"],
            "zip_sha256": a["zip_sha256"],
            "size_bytes": a["size_bytes"],
            "episode_count": a["episode_count"],
            "skipped_unverified": a["skipped_unverified"],
            "skipped_non_physical": a["skipped_non_physical"],
            "unique_specimens": a["unique_specimens"],
        }
        for a in state["archives"]
    ]
    return {
        "dataset_hash": state["dataset_hash"],
        "task_dataset_hash": state["task_dataset_hash"],
        "total_dedup_episodes": state["total_dedup_episodes"],
        "total_unique_specimens": state["total_unique_specimens"],
        "baseline_unique_specimens": state["baseline_unique_specimens"],
        "new_unique_specimens_since_last_train": state["new_unique_specimens_since_last_train"],
        "all_specimens": state["all_specimens"],
        "skipped_unverified_episodes": state["skipped_unverified_episodes"],
        "skipped_non_physical_episodes": state["skipped_non_physical_episodes"],
        "valid_archive_count": state["valid_archive_count"],
        "duplicate_archive_count": state["duplicate_archive_count"],
        "invalid_archive_count": state["invalid_archive_count"],
        "worker_eligible_by_task": state["worker_eligible_by_task"],
        "task_ready_tasks": state["task_ready_tasks"],
        "task_data_gates": state["task_data_gates"],
        "archives": archives_norm,
    }


def test_incremental_cache_matches_fresh_full_parse_and_uses_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Warm cached run skips _inspect_zip completely and matches a fresh full parse bit-for-bit."""
    sync_mod = _load_data_sync_module()

    var_inc = tmp_path / "var_inc"
    log_inc = tmp_path / "log_inc"
    meta_inc = _populate_synthetic_dataset(var_inc, include_shift2_extra=False)

    # Spy on _inspect_zip to count actual archive parses
    orig_inspect = sync_mod._inspect_zip
    inspected_paths: List[str] = []

    def _spied_inspect(zpath: Path, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        inspected_paths.append(Path(zpath).name)
        return orig_inspect(zpath, *args, **kwargs)

    monkeypatch.setattr(sync_mod, "_inspect_zip", _spied_inspect)

    # Run 1 (cold): parses all 3 unique valid archives and populates cache
    cold_state = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert cold_state["archive_cache_hits"] == 0
    assert cold_state["archive_cache_misses"] == 3
    assert cold_state["valid_archive_count"] == 3
    assert cold_state["duplicate_archive_count"] == 1
    assert cold_state["skipped_non_physical_episodes"] == 1
    # 1 unverified + 1 non-physical replay + 1 cross-archive undone episode = 3 skipped_unverified
    assert cold_state["skipped_unverified_episodes"] == 3
    # 2 baseline + 3 surviving unique worker episodes (s1_ep_001, s1_ep_002 corrected, s2_ep_001) = 5
    assert cold_state["total_dedup_episodes"] == 5
    assert cold_state["total_unique_specimens"] == 5
    assert meta_inc["undone_specimen"] not in cold_state["all_specimens"]
    assert meta_inc["corrected_specimen"] in cold_state["all_specimens"]
    assert len(inspected_paths) == 3

    # Verify cache artifacts exist and dropped heavy unused keys (calibrated_wrench_n)
    cache_files = sorted((var_inc / "state" / "archive_cache").glob("*.json.gz"))
    assert len(cache_files) == 3
    for cf in cache_files:
        with gzip.open(cf, "rt", encoding="utf-8") as fh:
            cached_obj = json.load(fh)
        assert cached_obj["schema"] == "paxini_archive_inspect_cache_v1"
        for occ in cached_obj["occurrences"]:
            assert "calibrated_wrench_n" not in occ["meta"]
            assert "derived_features" not in occ["meta"]
            assert "prediction" not in occ["meta"]

    progress = json.loads((var_inc / "state" / "sync_progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "completed"
    assert (var_inc / "state" / "zip_stat_cache.json").exists()

    # Run 2 (warm): MUST hit cache for all 3 archives and perform 0 zip parses
    inspected_paths.clear()
    warm_state = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert inspected_paths == [], f"Warm cached sync must not reparse zips, got: {inspected_paths}"
    assert warm_state["archive_cache_hits"] == 3
    assert warm_state["archive_cache_misses"] == 0

    # Fresh full parse in an independent clean temp directory (zero cache / zero stat state)
    var_fresh = tmp_path / "var_fresh"
    log_fresh = tmp_path / "log_fresh"
    _populate_synthetic_dataset(var_fresh, include_shift2_extra=False)
    inspected_paths.clear()
    fresh_state = sync_mod.run_data_sync(
        var_dir=var_fresh,
        log_dir=log_fresh,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert len(inspected_paths) == 3
    assert fresh_state["archive_cache_hits"] == 0
    assert fresh_state["archive_cache_misses"] == 3

    # Exact equivalence between cold, warm-cached, and fresh full parse
    assert _normalized_sync_summary(warm_state) == _normalized_sync_summary(cold_state)
    assert _normalized_sync_summary(warm_state) == _normalized_sync_summary(fresh_state)

    # Also verify cross-archive label correction actually changed task_dataset_hash
    # by comparing with a control archive set where shift2 has no corrections.jsonl
    var_nocorr = tmp_path / "var_nocorr"
    log_nocorr = tmp_path / "log_nocorr"
    nocorr_meta = _populate_synthetic_dataset(var_nocorr, include_shift2_extra=False)
    with zipfile.ZipFile(nocorr_meta["shift2_zip"], "r") as zf:
        entries_no_corr = {n: zf.read(n) for n in zf.namelist() if not n.endswith("corrections.jsonl")}
    _write_zip_entries(nocorr_meta["shift2_zip"], entries_no_corr)
    nocorr_state = sync_mod.run_data_sync(
        var_dir=var_nocorr,
        log_dir=log_nocorr,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert nocorr_state["total_dedup_episodes"] == warm_state["total_dedup_episodes"] + 1
    assert nocorr_state["dataset_hash"] != warm_state["dataset_hash"]
    assert nocorr_state["task_dataset_hash"] != warm_state["task_dataset_hash"]


def test_changed_archive_invalidates_cache_and_matches_fresh_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Modifying one shift archive invalidates only its cache entry and matches a fresh full parse."""
    sync_mod = _load_data_sync_module()

    var_inc = tmp_path / "var_inc"
    log_inc = tmp_path / "log_inc"
    meta_inc = _populate_synthetic_dataset(var_inc, include_shift2_extra=False)

    # Warm the cache with the initial archive set
    initial_state = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    old_shift2_sha = _sha256_file(meta_inc["shift2_zip"])

    # Replace shift2 archive in place with updated content (adds a new specimen episode)
    var_staging = tmp_path / "var_updated_staging"
    staged_meta = _populate_synthetic_dataset(var_staging, include_shift2_extra=True)
    shutil.copyfile(staged_meta["shift2_zip"], meta_inc["shift2_zip"])
    new_shift2_sha = _sha256_file(meta_inc["shift2_zip"])
    assert new_shift2_sha != old_shift2_sha

    orig_inspect = sync_mod._inspect_zip
    inspected_paths: List[str] = []

    def _spied_inspect(zpath: Path, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        inspected_paths.append(Path(zpath).name)
        return orig_inspect(zpath, *args, **kwargs)

    monkeypatch.setattr(sync_mod, "_inspect_zip", _spied_inspect)

    # Incremental run: must reuse baseline + shift1 from cache and reparse ONLY shift2
    updated_state = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert inspected_paths == ["20261230_shift_02.zip"]
    assert updated_state["archive_cache_hits"] == 2
    assert updated_state["archive_cache_misses"] == 1
    assert updated_state["dataset_hash"] != initial_state["dataset_hash"]
    assert updated_state["task_dataset_hash"] != initial_state["task_dataset_hash"]
    assert updated_state["total_dedup_episodes"] == initial_state["total_dedup_episodes"] + 1
    assert updated_state["total_unique_specimens"] == initial_state["total_unique_specimens"] + 1
    assert "W2-ADDED-S002" in updated_state["all_specimens"]

    # Fresh full parse of the updated archive set in an isolated temp directory
    var_fresh = tmp_path / "var_fresh_updated"
    log_fresh = tmp_path / "log_fresh_updated"
    _populate_synthetic_dataset(var_fresh, include_shift2_extra=True)
    fresh_updated = sync_mod.run_data_sync(
        var_dir=var_fresh,
        log_dir=log_fresh,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert _normalized_sync_summary(updated_state) == _normalized_sync_summary(fresh_updated)


class _FakeSnapshotHFApi:
    """Minimal in-memory HF backend implementing repo_info(..., files_metadata=True) + download_file."""

    def __init__(self, *, repo_id: str, revision: str, files: Dict[str, Path]) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.files: Dict[str, Path] = dict(files)
        self.repo_info_calls = 0
        self.download_calls: List[str] = []

    def repo_info(
        self,
        *,
        repo_id: str,
        repo_type: str = "dataset",
        files_metadata: bool = False,
    ) -> Any:
        assert repo_id == self.repo_id
        assert repo_type == "dataset"
        self.repo_info_calls += 1
        siblings = []
        if files_metadata:
            for rf, path in sorted(self.files.items()):
                siblings.append(
                    SimpleNamespace(
                        rfilename=rf,
                        lfs={"sha256": _sha256_file(path)},
                        size=path.stat().st_size,
                        blob_id=None,
                    )
                )
        return SimpleNamespace(
            id=repo_id,
            private=False,
            sha=self.revision,
            siblings=siblings,
        )

    def list_repo_files(self, *, repo_id: str, repo_type: str = "dataset") -> List[str]:
        raise AssertionError("list_repo_files should not be called when files_metadata=True returns siblings")

    def get_paths_info(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("get_paths_info should not be called when files_metadata=True provides LFS sha256")

    def download_file(self, *, repo_id: str, repo_type: str = "dataset", filename: str) -> Path:
        assert repo_id == self.repo_id
        assert repo_type == "dataset"
        self.download_calls.append(filename)
        return self.files[filename]


def test_pull_all_shifts_revision_and_files_metadata_incremental_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Revision-keyed pull + archive cache skips downloads & zip parses on warm runs, updates only changed shifts."""
    sync_mod = _load_data_sync_module()

    remote_v1 = tmp_path / "remote_v1"
    meta_v1 = _populate_synthetic_dataset(remote_v1, include_shift2_extra=False)
    remote_v2 = tmp_path / "remote_v2"
    meta_v2 = _populate_synthetic_dataset(remote_v2, include_shift2_extra=True)

    rf_shift1 = "shifts/2026-12-30/20261230_shift_01.zip"
    rf_shift2 = "shifts/2026-12-30/20261230_shift_02.zip"

    fake_api = _FakeSnapshotHFApi(
        repo_id=DEFAULT_PUBLIC_DATASET_REPO,
        revision="rev_1111111111111111111111111111111111111111",
        files={
            rf_shift1: meta_v1["shift1_zip"],
            rf_shift2: meta_v1["shift2_zip"],
        },
    )

    var_inc = tmp_path / "var_hf_inc"
    log_inc = tmp_path / "log_hf_inc"

    orig_inspect = sync_mod._inspect_zip
    inspected_paths: List[str] = []

    def _spied_inspect(zpath: Path, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        inspected_paths.append(Path(zpath).name)
        return orig_inspect(zpath, *args, **kwargs)

    monkeypatch.setattr(sync_mod, "_inspect_zip", _spied_inspect)

    # Run 1 (cold): downloads both shifts, parses both
    st1 = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=10,
        api_client=fake_api,
        token="",
    )
    assert st1["hf_status"] == "ok"
    assert st1["hf_dataset_revision"] == fake_api.revision
    assert st1["hf_revision_unchanged"] is False
    assert st1["downloaded_shift_zips"] == 2
    assert st1["archive_cache_hits"] == 0
    assert st1["archive_cache_misses"] == 2
    assert len(fake_api.download_calls) == 2
    assert len(inspected_paths) == 2

    # Run 2 (warm, unchanged revision): 0 downloads, 0 zip parses, 2/2 cache hits
    inspected_paths.clear()
    st2 = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=10,
        api_client=fake_api,
        token="",
    )
    assert st2["hf_status"] == "ok"
    assert st2["hf_dataset_revision"] == fake_api.revision
    assert st2["hf_revision_unchanged"] is True
    assert st2["downloaded_shift_zips"] == 0
    assert st2["archive_cache_hits"] == 2
    assert st2["archive_cache_misses"] == 0
    assert len(fake_api.download_calls) == 2  # No additional downloads
    assert inspected_paths == []
    assert _normalized_sync_summary(st2) == _normalized_sync_summary(st1)

    # Run 3 (remote revision advances, only shift2 changed): downloads & reparses ONLY shift2
    fake_api.revision = "rev_2222222222222222222222222222222222222222"
    fake_api.files[rf_shift2] = meta_v2["shift2_zip"]
    inspected_paths.clear()

    st3 = sync_mod.run_data_sync(
        var_dir=var_inc,
        log_dir=log_inc,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=10,
        api_client=fake_api,
        token="",
    )
    assert st3["hf_status"] == "ok"
    assert st3["hf_dataset_revision"] == fake_api.revision
    assert st3["hf_revision_unchanged"] is False
    assert st3["downloaded_shift_zips"] == 1
    assert fake_api.download_calls[-1] == rf_shift2
    assert st3["archive_cache_hits"] == 1
    assert st3["archive_cache_misses"] == 1
    assert len(inspected_paths) == 1
    assert st3["dataset_hash"] != st2["dataset_hash"]
    assert st3["task_dataset_hash"] != st2["task_dataset_hash"]
    assert "W2-ADDED-S002" in st3["all_specimens"]

    # Compare Run 3 against a fresh full pull + parse into an empty directory
    var_fresh = tmp_path / "var_hf_fresh"
    log_fresh = tmp_path / "log_hf_fresh"
    fresh_api = _FakeSnapshotHFApi(
        repo_id=DEFAULT_PUBLIC_DATASET_REPO,
        revision=fake_api.revision,
        files=dict(fake_api.files),
    )
    st_fresh = sync_mod.run_data_sync(
        var_dir=var_fresh,
        log_dir=log_fresh,
        dataset_repo=DEFAULT_PUBLIC_DATASET_REPO,
        specimen_trigger=10,
        api_client=fresh_api,
        token="",
    )
    assert _normalized_sync_summary(st3) == _normalized_sync_summary(st_fresh)


def test_atomic_write_json_gz_and_cache_use_writable_fsync_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression guard for Windows: os.fsync must only run on writable fds (never O_RDONLY).

    On Windows, os.fsync(fd) calls _commit()/FlushFileBuffers(), which fails with EBADF
    when called on a read-only ("rb") handle. Enforce that invariant on POSIX too so any
    regression is caught on every CI OS.
    """
    sync_mod = _load_data_sync_module()

    try:
        import fcntl  # type: ignore[import-not-found]
    except ImportError:
        fcntl = None  # Windows natively enforces writable-handle fsync

    orig_fsync = os.fsync
    fsync_calls = 0

    def _windows_strict_fsync(fd: int) -> None:
        nonlocal fsync_calls
        if fcntl is not None:
            acc_mode = fcntl.fcntl(fd, fcntl.F_GETFL) & getattr(os, "O_ACCMODE", 3)
            if acc_mode == os.O_RDONLY:
                raise OSError(
                    errno.EBADF,
                    "Bad file descriptor (Windows os.fsync requires a writable file descriptor)",
                )
        fsync_calls += 1
        orig_fsync(fd)

    monkeypatch.setattr(sync_mod.os, "fsync", _windows_strict_fsync)

    # 1. Direct _atomic_write_json_gz creation + atomic overwrite
    out_gz = tmp_path / "cache" / "sample.json.gz"
    payload_v1 = {"schema": "paxini_archive_inspect_cache_v1", "items": [1, 2, 3], "nested": {"ok": True}}
    sync_mod._atomic_write_json_gz(out_gz, payload_v1)
    assert fsync_calls >= 1
    assert out_gz.exists()
    assert [p.name for p in out_gz.parent.iterdir()] == [out_gz.name]
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        assert json.load(fh) == payload_v1

    prev_calls = fsync_calls
    payload_v2 = {"schema": "paxini_archive_inspect_cache_v1", "items": [4, 5], "updated": True}
    sync_mod._atomic_write_json_gz(out_gz, payload_v2)
    assert fsync_calls > prev_calls
    assert [p.name for p in out_gz.parent.iterdir()] == [out_gz.name]
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        assert json.load(fh) == payload_v2

    # 2. End-to-end cold -> warm run_data_sync under Windows-strict fsync
    var_dir = tmp_path / "var_win"
    log_dir = tmp_path / "log_win"
    _populate_synthetic_dataset(var_dir, include_shift2_extra=False)

    orig_inspect = sync_mod._inspect_zip
    inspected: List[str] = []

    def _spied_inspect(zpath: Path, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        inspected.append(Path(zpath).name)
        return orig_inspect(zpath, *args, **kwargs)

    monkeypatch.setattr(sync_mod, "_inspect_zip", _spied_inspect)

    cold_state = sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    cache_files = sorted((var_dir / "state" / "archive_cache").glob("*.json.gz"))
    assert len(cache_files) == 3
    assert len(inspected) == 3

    inspected.clear()
    warm_state = sync_mod.run_data_sync(
        var_dir=var_dir,
        log_dir=log_dir,
        dataset_repo="",
        specimen_trigger=10,
        token="",
    )
    assert inspected == []
    assert warm_state["archive_cache_hits"] == 3
    assert warm_state["archive_cache_misses"] == 0
    assert _normalized_sync_summary(warm_state) == _normalized_sync_summary(cold_state)
