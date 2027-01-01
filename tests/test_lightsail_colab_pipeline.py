"""Unit tests for the simplified Lightsail -> Google Colab MCP -> Showcase pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from scripts import lightsail_colab_pipeline as lcp


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        content: bytes = b"",
        text: str = "",
        headers: Dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._json = json_data
        self.content = content
        self.text = text or (json.dumps(json_data) if json_data is not None else "")
        self.headers = dict(headers or {"content-type": "application/json"})

    def json(self) -> Any:
        return self._json


class _FakeSession:
    def __init__(self, post_responses: List[_FakeResponse], get_responses: List[_FakeResponse] | None = None):
        self.post_responses = list(post_responses)
        self.get_responses = list(get_responses or [])
        self.posts: List[Dict[str, Any]] = []
        self.gets: List[Dict[str, Any]] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return self.post_responses.pop(0)

    def get(self, url: str, headers=None, timeout=None):
        self.gets.append({"url": url, "headers": headers, "timeout": timeout})
        return self.get_responses.pop(0)


def test_oauth_url_and_code_extraction():
    url = lcp.build_oauth_authorize_url("cid-123", code_challenge="chal-abc", state="st-1")
    assert "client_id=cid-123" in url
    assert "colaboratory" in url
    assert "code_challenge_method=S256" in url
    assert lcp.extract_auth_code_from_input("http://127.0.0.1:8765/callback?state=st-1&code=4/0AXyz") == "4/0AXyz"
    assert lcp.extract_auth_code_from_input("4/0RAWCODE") == "4/0RAWCODE"
    with pytest.raises(RuntimeError):
        lcp.extract_auth_code_from_input("http://127.0.0.1:8765/callback?error=access_denied")


def test_refresh_oauth_access_token_auto_refreshes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    oauth_p = tmp_path / "colab_oauth.json"
    oauth_p.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "old_tok",
                "expires_at": 100,
                "gcp_project": "helical-sol-376115",
            }
        ),
        encoding="utf-8",
    )

    def _fake_post(url, data=None, timeout=None):
        assert url == lcp.GOOGLE_TOKEN_URL
        assert data["refresh_token"] == "rtok"
        return _FakeResponse(200, {"access_token": "fresh_tok", "expires_in": 3600})

    monkeypatch.setattr(lcp.requests, "post", _fake_post)
    tok, proj = lcp.refresh_oauth_access_token(oauth_p)
    assert tok == "fresh_tok"
    assert proj == "helical-sol-376115"
    saved = json.loads(oauth_p.read_text(encoding="utf-8"))
    assert saved["access_token"] == "fresh_tok"


def test_colab_mcp_client_spec_pick_reattach_and_download(tmp_path: Path):
    oauth_p = tmp_path / "colab_oauth.json"
    oauth_p.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "valid_tok",
                "expires_at": 9999999999,
                "gcp_project": "helical-sol-376115",
            }
        ),
        encoding="utf-8",
    )

    sess = _FakeSession(
        post_responses=[
            _FakeResponse(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "structuredContent": {
                            "runtimeSpecs": [
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}},
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
                            ]
                        }
                    },
                },
            ),
            # First execute_code hits DEADLINE_EXCEEDED, second reattaches cleanly
            _FakeResponse(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {"isError": True, "content": [{"type": "text", "text": "DEADLINE_EXCEEDED"}]},
                },
            ),
            _FakeResponse(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "result": {"structuredContent": {"stdout": "COLAB_TRAIN_DONE"}},
                },
            ),
        ],
        get_responses=[_FakeResponse(200, content=b"NPZ_BYTES")],
    )
    client = lcp.ColabMCPClient(oauth_path=oauth_p, session=sess)
    spec = client.pick_gpu_spec(("L4", "A100", "T4"))
    assert spec == {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}

    exec_res = client.execute_code("runtimes/r-1/sessions/s-1", "print(1)")
    assert exec_res["stdout"] == "COLAB_TRAIN_DONE"
    # Verify exact same executionId was sent on reattach
    assert sess.posts[1]["json"]["params"]["arguments"]["executionId"] == sess.posts[2]["json"]["params"]["arguments"]["executionId"]

    out_p = client.download_file(
        {"name": "runtimes/r-1", "connectionInfo": {"url": "https://rt.example", "token": "ptok"}},
        "content/out/candidate.npz",
        tmp_path / "dl.npz",
    )
    assert out_p.read_bytes() == b"NPZ_BYTES"
    assert sess.gets[0]["headers"]["X-Colab-Runtime-Proxy-Token"] == "ptok"


def test_evaluate_champion_gate():
    champ = {
        "metrics": {
            "joint_6class_acc": 0.7469,
            "sku_conditioned_freshness_acc": 0.8917,
            "unseen_2f_metrics": {"joint_6class_acc": 0.7160},
            "ood_threshold": 22.7,
        }
    }
    good_cand = {
        "metrics": {
            "joint_6class_acc": 0.7610,
            "sku_conditioned_freshness_acc": 0.9010,
            "unseen_2f_metrics": {"joint_6class_acc": 0.7200},
            "ood_threshold": 21.5,
        }
    }
    ok, reasons = lcp.evaluate_champion_gate(
        good_cand, champ, {"parity_max_diff_4f": 1e-5, "parity_max_diff_2f": 2e-5}
    )
    assert ok is True
    assert reasons == []

    # Rejects parity failure
    ok_p, reasons_p = lcp.evaluate_champion_gate(
        good_cand, champ, {"parity_max_diff_4f": 5e-2, "parity_max_diff_2f": 1e-5}
    )
    assert ok_p is False
    assert any("parity_failed" in r for r in reasons_p)

    # Rejects 4F regression
    bad_cand = {
        "metrics": {
            "joint_6class_acc": 0.7300,
            "sku_conditioned_freshness_acc": 0.8950,
            "unseen_2f_metrics": {"joint_6class_acc": 0.7200},
            "ood_threshold": 21.5,
        }
    }
    ok_r, reasons_r = lcp.evaluate_champion_gate(
        bad_cand, champ, {"parity_max_diff_4f": 1e-5, "parity_max_diff_2f": 1e-5}
    )
    assert ok_r is False
    assert any("4f_6class_not_better" in r for r in reasons_r)


def test_run_pipeline_tick_handles_needs_oauth_and_idle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        lcp,
        "fetch_hf_dataset_state",
        lambda repo_id: {
            "repo_id": repo_id,
            "hf_revision": "a" * 40,
            "zip_count": 210,
            "latest_zip": "shifts/2027-01-02/test.zip",
        },
    )
    state_p = tmp_path / "state.json"
    args = lcp.build_parser().parse_args(
        [
            "--oauth-path",
            str(tmp_path / "missing_oauth.json"),
            "--state-path",
            str(state_p),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--repo-dir",
            str(tmp_path),
        ]
    )
    rc = lcp.run_pipeline_tick(args)
    assert rc == 0
    st = json.loads(state_p.read_text(encoding="utf-8"))
    assert st["status"] == "needs_oauth"

    # Once last_trained_hf_revision matches, tick is idle even without OAuth
    st["last_trained_hf_revision"] = "a" * 40
    st["last_trained_zip_count"] = 210
    state_p.write_text(json.dumps(st), encoding="utf-8")
    rc2 = lcp.run_pipeline_tick(args)
    assert rc2 == 0
    st2 = json.loads(state_p.read_text(encoding="utf-8"))
    assert st2["status"] == "idle_no_new_hf_commit"


def test_colab_mcp_client_parses_sse_event_stream(tmp_path: Path):
    oauth_p = tmp_path / "colab_oauth.json"
    oauth_p.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "valid_tok",
                "expires_at": 9999999999,
                "gcp_project": "helical-sol-376115",
            }
        ),
        encoding="utf-8",
    )
    sse_body = (
        ": keepalive\n\n"
        'event: message\n'
        'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}\n\n'
        'event: message\n'
        'data: {"jsonrpc":"2.0","id":1,"result":{"structuredContent":{"stdout":"SMOKE_OK NVIDIA L4"}}}\n\n'
    )
    sess = _FakeSession(
        post_responses=[
            _FakeResponse(200, text=sse_body, headers={"content-type": "text/event-stream; charset=utf-8"})
        ]
    )
    client = lcp.ColabMCPClient(oauth_path=oauth_p, session=sess)
    res = client.execute_code("runtimes/r-1/sessions/s-1", "print('hi')")
    assert res["stdout"] == "SMOKE_OK NVIDIA L4"


def test_colab_mcp_client_reattaches_on_300s_chunked_encoding_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    oauth_p = tmp_path / "colab_oauth.json"
    oauth_p.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "valid_tok",
                "expires_at": 9999999999,
                "gcp_project": "helical-sol-376115",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lcp.time, "sleep", lambda _s: None)

    class _FlakySession(_FakeSession):
        def post(self, url: str, headers=None, json=None, timeout=None):
            self.posts.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            if len(self.posts) == 1:
                raise lcp.requests.exceptions.ChunkedEncodingError("Response ended prematurely")
            return self.post_responses.pop(0)

    sess = _FlakySession(
        post_responses=[
            _FakeResponse(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {"structuredContent": {"stdout": "COLAB_TRAIN_DONE"}},
                },
            )
        ]
    )
    client = lcp.ColabMCPClient(oauth_path=oauth_p, session=sess)
    res = client.execute_code("runtimes/r-1/sessions/s-1", "train()")
    assert res["stdout"] == "COLAB_TRAIN_DONE"
    assert len(sess.posts) == 2
    assert sess.posts[0]["json"]["params"]["arguments"]["executionId"] == sess.posts[1]["json"]["params"]["arguments"]["executionId"]


def test_updated_existing_zip_and_three_new_zip_trigger_and_failed_job_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    state_p = tmp_path / "state.json"
    oauth_p = tmp_path / "oauth.json"
    oauth_p.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "tok",
                "expires_at": 9999999999,
            }
        ),
        encoding="utf-8",
    )
    base_digests = {f"shifts/2027-01-01/s{i}.zip": f"sha{i}:100" for i in range(10)}
    state_p.write_text(
        json.dumps(
            {
                "last_trained_hf_revision": "1" * 40,
                "last_trained_zip_count": 10,
                "last_trained_zip_digests": base_digests,
            }
        ),
        encoding="utf-8",
    )

    # 1) Only 2 new ZIPs (<3) and 0 updated -> waiting
    d_two = dict(base_digests)
    d_two["shifts/2027-01-02/n1.zip"] = "shan1:100"
    d_two["shifts/2027-01-02/n2.zip"] = "shan2:100"
    monkeypatch.setattr(
        lcp,
        "fetch_hf_dataset_state",
        lambda _r: {
            "repo_id": _r,
            "hf_revision": "2" * 40,
            "zip_count": len(d_two),
            "latest_zip": "shifts/2027-01-02/n2.zip",
            "zip_digests": d_two,
        },
    )
    args = lcp.build_parser().parse_args(
        [
            "--oauth-path",
            str(oauth_p),
            "--state-path",
            str(state_p),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--repo-dir",
            str(tmp_path),
            "--min-new-zips",
            "3",
        ]
    )
    assert lcp.run_pipeline_tick(args) == 0
    st = json.loads(state_p.read_text(encoding="utf-8"))
    assert st["status"] == "waiting_changes:added=2/3,updated=0/1"

    # 2) 1 EXISTING ZIP updated in-place (same zip_count=10!) -> triggers GPU + failed-job recovery test
    d_upd = dict(base_digests)
    d_upd["shifts/2027-01-01/s0.zip"] = "sha0_UPDATED:250"
    monkeypatch.setattr(
        lcp,
        "fetch_hf_dataset_state",
        lambda _r: {
            "repo_id": _r,
            "hf_revision": "3" * 40,
            "zip_count": len(d_upd),
            "latest_zip": "shifts/2027-01-01/s9.zip",
            "zip_digests": d_upd,
        },
    )

    deleted_rts: List[str] = []

    class _BoomClient:
        def __init__(self, **_kw):
            pass

        def initialize(self):
            return {}

        def pick_gpu_spec(self, _pref):
            return {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}

        def create_runtime(self, _spec):
            return {"name": "runtimes/r-boom"}

        def create_session(self, _rt):
            return "runtimes/r-boom/sessions/s-1"

        def execute_code(self, _s, _c):
            raise RuntimeError("simulated_colab_crash")

        def delete_runtime(self, rt_name):
            deleted_rts.append(rt_name)

    monkeypatch.setattr(lcp, "ColabMCPClient", _BoomClient)
    with pytest.raises(RuntimeError, match="simulated_colab_crash"):
        lcp.run_pipeline_tick(args)

    # Runtime MUST be deleted in finally, and last_trained_hf_revision MUST NOT advance so next tick retries!
    assert deleted_rts == ["runtimes/r-boom"]
    st_fail = json.loads(state_p.read_text(encoding="utf-8"))
    assert st_fail["status"] == "failed_will_retry"
    assert st_fail["consecutive_failures"] == 1
    assert st_fail["last_trained_hf_revision"] == "1" * 40



