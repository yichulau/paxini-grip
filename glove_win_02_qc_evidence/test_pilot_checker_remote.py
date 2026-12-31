
"""Remote-upload verification tests for the authoritative pilot checker."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_checker as pc


def _npz_bytes() -> bytes:
    buf = io.BytesIO()
    tax = np.zeros((4, 2, 3, 3), dtype=np.int16)
    wr = np.zeros((4, 2, 3), dtype=np.float32)
    np.savez(buf, tactile_taxels=tax, resultant_wrench=wr)
    return buf.getvalue()


def _zip_with_npz(path: Path, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("episodes/ep_0001.npz", payload)


def test_cached_or_preexisting_download_directory_fails(tmp_path: Path):
    cached = tmp_path / "cached"
    cached.mkdir()
    (cached / "old.zip").write_bytes(b"cached")
    result = pc._fresh_hf_remote_check(
        ["abc"],
        hf_repo="YiChuLau/paxini-paper-bag-tactile-91hz",
        pre_pilot_revision="oldrev",
        download_dir=cached,
    )
    assert result["passed"] is False
    assert result["independent_of_local_cache"] is False
    assert "pre-existing" in result["detail"] or "cached" in result["detail"]


def test_unchanged_revision_fails(monkeypatch):
    def fake_json(url: str):
        if "/commits/" in url:
            return [{"id": "same", "date": "2026-12-31T00:00:00.000Z"}]
        return {"sha": "same", "siblings": [{"rfilename": "shifts/x.zip"}]}

    monkeypatch.setattr(pc, "_fresh_hf_remote_check", pc._fresh_hf_remote_check)
    import urllib.request

    class Resp:
        def __init__(self, payload):
            self.payload = payload
        def read(self):
            return json.dumps(self.payload).encode()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        return Resp(fake_json(url))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = pc._fresh_hf_remote_check(
        ["abc"],
        hf_repo="example/repo",
        pre_pilot_revision="same",
    )
    assert result["passed"] is False
    assert "unchanged" in result["detail"]


def test_missing_hash_fails(monkeypatch, tmp_path: Path):
    payload = _npz_bytes()
    remote_zip = tmp_path / "remote.zip"
    _zip_with_npz(remote_zip, payload)

    class Resp:
        def __init__(self, data: bytes):
            self.data = data
        def read(self):
            return self.data
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/commits/live" in url:
            return Resp(json.dumps([{"id": "live", "date": "2027-01-01T00:00:00.000Z"}]).encode())
        if "/commits/pre" in url:
            return Resp(json.dumps([{"id": "pre", "date": "2026-12-31T00:00:00.000Z"}]).encode())
        if "/api/datasets/" in url:
            return Resp(json.dumps({"sha": "live", "siblings": [{"rfilename": "shifts/pilot.zip"}]}).encode())
        return Resp(remote_zip.read_bytes())

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = pc._fresh_hf_remote_check(
        ["0" * 64],
        hf_repo="example/repo",
        pre_pilot_revision="pre",
    )
    assert result["passed"] is False
    assert result["found_unique_hashes"] == 0
    assert result["missing_hashes"] == ["0" * 64]


def _hash_of(payload: bytes) -> str:
    return pc.compute_raw_tactile_sha256_from_npz(io.BytesIO(payload))


def _install_remote(monkeypatch, remote_zip: Path, live_date: str, pre_date: str, live: str = "live"):
    class Resp:
        def __init__(self, data: bytes):
            self.data = data
        def read(self):
            return self.data
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/commits/" + live in url:
            return Resp(json.dumps([{"id": live, "date": live_date}]).encode())
        if "/commits/pre" in url:
            return Resp(json.dumps([{"id": "pre", "date": pre_date}]).encode())
        if "/api/datasets/" in url:
            return Resp(json.dumps({"sha": live, "siblings": [{"rfilename": "shifts/pilot.zip"}]}).encode())
        return Resp(remote_zip.read_bytes())

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def test_matching_hash_on_newer_revision_passes(monkeypatch, tmp_path: Path):
    payload = _npz_bytes()
    remote_zip = tmp_path / "remote.zip"
    _zip_with_npz(remote_zip, payload)
    _install_remote(monkeypatch, remote_zip, "2027-01-01T00:00:00.000Z", "2026-12-31T00:00:00.000Z")
    digest = _hash_of(payload)
    result = pc._fresh_hf_remote_check([digest], hf_repo="example/repo", pre_pilot_revision="pre")
    assert result["passed"] is True
    assert result["found_unique_hashes"] == 1
    assert result["independent_of_local_cache"] is True
    assert Path(result["download_dir"]).name.startswith("paxini_pilot_remote_")


def test_older_revision_fails(monkeypatch, tmp_path: Path):
    payload = _npz_bytes()
    remote_zip = tmp_path / "remote.zip"
    _zip_with_npz(remote_zip, payload)
    _install_remote(monkeypatch, remote_zip, "2026-12-30T00:00:00.000Z", "2026-12-31T00:00:00.000Z")
    result = pc._fresh_hf_remote_check([_hash_of(payload)], hf_repo="example/repo", pre_pilot_revision="pre")
    assert result["passed"] is False
    assert "not newer" in result["detail"]


def test_layout_filter_does_not_hide_other_layouts(tmp_path: Path):
    zpath = tmp_path / "mixed.zip"
    payload = _npz_bytes()
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("episodes/a_meta.json", json.dumps({"finger_names": ["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]}))
        zf.writestr("episodes/a.npz", payload)
        zf.writestr("episodes/b_meta.json", json.dumps({"finger_names": ["Index-Tip", "Middle-Tip", "Little-Tip"]}))
        zf.writestr("episodes/b.npz", payload)
    kept, _ = pc._load_episodes_from_zip(zpath, layout_filter="Index-Tip|Middle-Tip|Ring-Tip|Little-Tip")
    assert len(kept) == 2
