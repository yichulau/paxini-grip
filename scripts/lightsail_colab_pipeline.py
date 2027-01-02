#!/usr/bin/env python3
"""Simplified 4-Step Lightsail -> Google Colab MCP -> Live CES Showcase Pipeline.

Replaces the multi-machine Lightsail CLP + Git clp-dispatch + Mac Studio relay with ONE
lightweight orchestrator running directly on Lightsail (<60 MB RAM when idle):

  1. Indo workers (.exe) upload shift zips -> Hugging Face (`YiChuLau/paxini-paper-bag-tactile-91hz`)
  2. Lightsail checks HF metadata (1 fast API call) -> if new shifts arrived, triggers 1-shot
     Google Colab GPU (`L4` / `A100` / `T4`) directly via `https://colaboratory.googleapis.com/mcp`
  3. Colab GPU trains & evaluates `TacNetV2` (4F+2F multi-view SWA, strict unseen-specimen 5-fold CV,
     exact PyTorch<->NumPy parity), then Lightsail downloads the candidate & deletes the GPU runtime
  4. If the candidate strictly beats the current champion (`models/bakery_tacnet_v2_meta.json`),
     Lightsail opens a 1-click GitHub PR (or updates `master` with `--promote-to-master`) so
     `git pull` on the showcase laptop immediately updates `paxini-grip challenge` / `viewer`.

One-time Google OAuth setup on Lightsail (required once so Lightsail can call Colab MCP):
  /opt/paxini-grip/.venv/bin/python /opt/paxini-grip/scripts/lightsail_colab_pipeline.py --auth-login
  /opt/paxini-grip/.venv/bin/python /opt/paxini-grip/scripts/lightsail_colab_pipeline.py --auth-check
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlencode, urlparse
import uuid

import requests

COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
COLAB_OAUTH_SCOPE = "https://www.googleapis.com/auth/colaboratory"
DEFAULT_GCP_PROJECT = "helical-sol-376115"
DEFAULT_HF_DATASET = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_REPO_URL = "https://github.com/yichulau/paxini-grip.git"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8765/callback"
DEFAULT_STATE_DIR = Path.home() / ".paxini"
DEFAULT_OAUTH_PATH = DEFAULT_STATE_DIR / "colab_oauth.json"
DEFAULT_STATE_PATH = DEFAULT_STATE_DIR / "colab_pipeline_state.json"
DEFAULT_RUNS_DIR = DEFAULT_STATE_DIR / "colab_runs"
DEFAULT_EXCLUDE_DATES = "2026-12-28,2027-01-01"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, mode: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1. Google OAuth 2.0 Helper (PKCE + Refresh Token for Headless Lightsail)
# ---------------------------------------------------------------------------


def _pkce_pair() -> Tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_oauth_authorize_url(
    client_id: str,
    *,
    code_challenge: str,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
    state: str = "",
) -> str:
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": COLAB_OAUTH_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    if state:
        params["state"] = state
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


def extract_auth_code_from_input(user_input: str) -> str:
    raw = str(user_input or "").strip()
    if not raw:
        raise ValueError("Empty authorization input.")
    if "://" in raw or "code=" in raw:
        parsed = urlparse(raw if "://" in raw else f"http://localhost/?{raw.lstrip('?')}")
        qs = parse_qs(parsed.query)
        if qs.get("error"):
            raise RuntimeError(f"Google OAuth returned error: {qs['error'][0]}")
        codes = qs.get("code") or []
        if not codes:
            raise ValueError("No 'code=' parameter found in pasted redirect URL.")
        return codes[0].strip()
    return raw


def load_oauth_client_config(path: Optional[Path]) -> Tuple[str, str]:
    if path is None or not path.exists():
        raise FileNotFoundError(f"Client secrets JSON not found: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    inner = doc.get("installed") or doc.get("web") or doc
    cid = str(inner.get("client_id") or "").strip()
    csec = str(inner.get("client_secret") or "").strip()
    if not cid or not csec:
        raise ValueError(f"Missing client_id or client_secret in {path}")
    return cid, csec


def run_interactive_oauth_login(
    oauth_path: Path,
    *,
    client_secrets_path: Optional[Path] = None,
    gcp_project: str = DEFAULT_GCP_PROJECT,
) -> Dict[str, Any]:
    """One-time interactive Google OAuth 2.0 login (works cleanly over SSH)."""
    if client_secrets_path is not None:
        client_id, client_secret = load_oauth_client_config(client_secrets_path)
    else:
        print(
            f"\nCreate a Desktop OAuth 2.0 Client ID in GCP project '{gcp_project}':\n"
            "  https://console.cloud.google.com/apis/credentials\n"
            "  -> Create Credentials -> OAuth client ID -> Application type: Desktop app\n"
        )
        client_id = input("Paste OAuth Client ID: ").strip()
        client_secret = input("Paste OAuth Client Secret: ").strip()
        if not client_id or not client_secret:
            raise ValueError("Both Client ID and Client Secret are required.")

    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(16)
    auth_url = build_oauth_authorize_url(
        client_id,
        code_challenge=challenge,
        redirect_uri=DEFAULT_REDIRECT_URI,
        state=state,
    )
    print("\n1) Open this URL in your MacBook browser and sign in with your Google account:\n")
    print(f"   {auth_url}\n")
    print(
        "2) After clicking Allow, your browser will redirect to http://127.0.0.1:8765/callback?code=...\n"
        "   (The page won't load — that's expected! Copy the FULL URL from your browser address bar.)\n"
    )
    pasted = input("Paste the full redirect URL (or just the code): ").strip()
    code = extract_auth_code_from_input(pasted)

    resp = requests.post(
        GOOGLE_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": DEFAULT_REDIRECT_URI,
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OAuth token exchange failed ({resp.status_code}): {resp.text[:500]}")
    tok = resp.json()
    refresh_token = str(tok.get("refresh_token") or "").strip()
    access_token = str(tok.get("access_token") or "").strip()
    expires_in = int(tok.get("expires_in") or 3600)
    if not refresh_token:
        raise RuntimeError(
            "Google did not return a refresh_token. Re-run with prompt=consent or revoke prior app access first."
        )

    saved = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "access_token": access_token,
        "expires_at": int(time.time()) + expires_in,
        "scope": COLAB_OAUTH_SCOPE,
        "gcp_project": gcp_project,
        "updated_at": _utc_now_iso(),
    }
    _atomic_write_json(oauth_path, saved, mode=0o600)
    print(f"\nSaved OAuth credentials cleanly to {oauth_path} (chmod 600).")
    return saved


def refresh_oauth_access_token(oauth_path: Path, *, force_refresh: bool = False) -> Tuple[str, str]:
    """Return `(access_token, gcp_project)`, refreshing automatically when near expiry."""
    if not oauth_path.exists():
        raise FileNotFoundError(f"Colab OAuth token file not found: {oauth_path}")
    doc = json.loads(oauth_path.read_text(encoding="utf-8"))
    gcp_project = str(doc.get("gcp_project") or DEFAULT_GCP_PROJECT).strip()
    access_token = str(doc.get("access_token") or "").strip()
    expires_at = int(doc.get("expires_at") or 0)

    if (not force_refresh) and access_token and (expires_at - int(time.time()) > 120):
        return access_token, gcp_project

    refresh_token = str(doc.get("refresh_token") or "").strip()
    client_id = str(doc.get("client_id") or "").strip()
    client_secret = str(doc.get("client_secret") or "").strip()
    if not (refresh_token and client_id and client_secret):
        raise RuntimeError(f"Incomplete OAuth credentials in {oauth_path}; re-run --auth-login.")

    resp = requests.post(
        GOOGLE_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OAuth token refresh failed ({resp.status_code}): {resp.text[:500]}")
    tok = resp.json()
    new_access = str(tok.get("access_token") or "").strip()
    if not new_access:
        raise RuntimeError("OAuth refresh response missing access_token.")
    doc["access_token"] = new_access
    doc["expires_at"] = int(time.time()) + int(tok.get("expires_in") or 3600)
    doc["updated_at"] = _utc_now_iso()
    _atomic_write_json(oauth_path, doc, mode=0o600)
    return new_access, gcp_project


# ---------------------------------------------------------------------------
# 2. Stateless HTTP JSON-RPC 2.0 Colab MCP Client
# ---------------------------------------------------------------------------


class ColabMCPError(RuntimeError):
    """Raised when Google Colab MCP returns an RPC or tool execution error."""


class ColabMCPClient:
    """Minimal stateless HTTP JSON-RPC 2.0 client for `https://colaboratory.googleapis.com/mcp`."""

    def __init__(
        self,
        *,
        oauth_path: Path,
        mcp_url: str = COLAB_MCP_URL,
        gcp_project: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.oauth_path = Path(oauth_path)
        self.mcp_url = mcp_url
        self._override_project = gcp_project
        self._http = session or requests.Session()
        self._rpc_id = 0

    def _headers(self, *, force_refresh: bool = False) -> Dict[str, str]:
        token, proj = refresh_oauth_access_token(self.oauth_path, force_refresh=force_refresh)
        return {
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": self._override_project or proj,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }

    @staticmethod
    def _parse_mcp_response(resp: requests.Response, req_id: int) -> Dict[str, Any]:
        ctype = str(resp.headers.get("content-type") or "").lower()
        raw_text = resp.text or ""
        if "text/event-stream" in ctype or raw_text.lstrip().startswith(("event:", "data:", ":")):
            matched: Optional[Dict[str, Any]] = None
            last_obj: Optional[Dict[str, Any]] = None
            data_buf: List[str] = []

            def _flush() -> None:
                nonlocal matched, last_obj
                if not data_buf:
                    return
                blob = "\n".join(data_buf).strip()
                data_buf.clear()
                if not blob or blob == "[DONE]":
                    return
                try:
                    parsed = json.loads(blob)
                except Exception:
                    return
                if isinstance(parsed, Mapping):
                    d = dict(parsed)
                    if "result" in d or "error" in d:
                        last_obj = d
                        if d.get("id") == req_id:
                            matched = d

            for line in raw_text.splitlines():
                if not line.strip():
                    _flush()
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_buf.append(line[5:].lstrip(" "))
            _flush()
            if matched is not None:
                return matched
            if last_obj is not None:
                return last_obj
            raise ColabMCPError(f"Empty or unparseable SSE response from Colab MCP: {raw_text[:300]}")
        return resp.json()

    def rpc(self, method: str, params: Mapping[str, Any], *, timeout: int = 180) -> Dict[str, Any]:
        self._rpc_id += 1
        req_id = self._rpc_id
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": dict(params),
        }
        resp = self._http.post(self.mcp_url, headers=self._headers(), json=payload, timeout=timeout)
        if resp.status_code == 401:
            resp = self._http.post(
                self.mcp_url,
                headers=self._headers(force_refresh=True),
                json=payload,
                timeout=timeout,
            )
        if resp.status_code != 200:
            raise ColabMCPError(f"Colab MCP HTTP {resp.status_code} on {method}: {resp.text[:500]}")
        body = self._parse_mcp_response(resp, req_id)
        if "error" in body and body["error"] is not None:
            raise ColabMCPError(f"Colab MCP RPC error on {method}: {body['error']}")
        return dict(body.get("result") or {})

    def initialize(self) -> Dict[str, Any]:
        return self.rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "paxini-lightsail-colab", "version": "1.0.0"},
            },
            timeout=30,
        )

    def call_tool(self, name: str, arguments: Mapping[str, Any], *, timeout: int = 660) -> Dict[str, Any]:
        res = self.rpc("tools/call", {"name": name, "arguments": dict(arguments)}, timeout=timeout)
        if res.get("isError"):
            content_txt = self._extract_text(res)
            raise ColabMCPError(f"Colab MCP tool '{name}' failed: {content_txt}")
        structured = res.get("structuredContent")
        if isinstance(structured, Mapping):
            return dict(structured)
        txt = self._extract_text(res)
        if txt:
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except Exception:
                pass
            return {"text": txt}
        return {}

    @staticmethod
    def _extract_text(res: Mapping[str, Any]) -> str:
        parts: List[str] = []
        for item in res.get("content") or []:
            if isinstance(item, Mapping) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts).strip()

    def list_runtime_specs(self) -> List[Dict[str, Any]]:
        res = self.call_tool("list_runtime_specs", {}, timeout=60)
        specs = res.get("runtimeSpecs") or res.get("runtime_specs") or []
        return [dict(s) for s in specs if isinstance(s, Mapping)]

    def list_runtimes(self) -> List[Dict[str, Any]]:
        res = self.call_tool("list_runtimes", {}, timeout=60)
        rts = res.get("runtimes") or []
        return [dict(r) for r in rts if isinstance(r, Mapping)]

    def ordered_gpu_specs(self, preferred_order: Sequence[str] = ("L4", "A100", "T4")) -> List[Dict[str, str]]:
        specs = self.list_runtime_specs()
        eligible_gpu: List[Dict[str, str]] = []
        for item in specs:
            if item.get("eligible") is False:
                continue
            key = item.get("key") or item.get("runtimeSpec") or item
            if not isinstance(key, Mapping):
                continue
            if str(key.get("variant") or "").upper() != "VARIANT_GPU":
                continue
            eligible_gpu.append(
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": str(key.get("accelerator") or "").upper(),
                    "shape": str(key.get("shape") or "SHAPE_STANDARD").upper(),
                }
            )
        ordered: List[Dict[str, str]] = []
        seen = set()
        for accel in preferred_order:
            accel_u = accel.upper()
            matches = [s for s in eligible_gpu if s["accelerator"] == accel_u]
            matches.sort(key=lambda s: 0 if s["shape"] == "SHAPE_STANDARD" else 1)
            for s in matches:
                k = (s["accelerator"], s["shape"])
                if k not in seen:
                    seen.add(k)
                    ordered.append(s)
        for s in eligible_gpu:
            k = (s["accelerator"], s["shape"])
            if k not in seen:
                seen.add(k)
                ordered.append(s)
        if not ordered:
            ordered.append({"variant": "VARIANT_GPU", "accelerator": preferred_order[0].upper(), "shape": "SHAPE_STANDARD"})
        return ordered

    def pick_gpu_spec(self, preferred_order: Sequence[str] = ("L4", "A100", "T4")) -> Dict[str, str]:
        return self.ordered_gpu_specs(preferred_order)[0]

    def create_runtime(self, runtime_spec: Mapping[str, str]) -> Dict[str, Any]:
        req_id = str(uuid.uuid4())
        args = {"requestId": req_id, "runtime": {"runtimeSpec": dict(runtime_spec)}}
        for attempt in range(3):
            try:
                return self.call_tool("create_runtime", args, timeout=300)
            except ColabMCPError as exc:
                if "DEADLINE_EXCEEDED" in str(exc) and attempt < 2:
                    continue
                raise
        raise ColabMCPError("create_runtime failed after retries.")

    def get_runtime(self, runtime_name: str) -> Dict[str, Any]:
        return self.call_tool("get_runtime", {"name": runtime_name}, timeout=60)

    def create_session(self, runtime_name: str) -> str:
        res = self.call_tool("create_session", {"parent": runtime_name}, timeout=60)
        name = str(res.get("name") or "").strip()
        if not name:
            raise ColabMCPError(f"create_session returned no session name: {res}")
        return name

    def execute_code(self, session_name: str, code: str, *, max_reattaches: int = 6) -> Dict[str, Any]:
        exec_id = str(uuid.uuid4())
        args = {"session": session_name, "executionId": exec_id, "code": code}
        for attempt in range(max_reattaches + 1):
            try:
                res = self.call_tool("execute_code", args, timeout=660)
                if res.get("executionError"):
                    raise ColabMCPError(f"Colab kernel executionError: {res['executionError']}")
                return res
            except (
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout,
            ) as exc:
                if attempt < max_reattaches:
                    print(
                        f"[colab-pipeline] stream closed ({type(exc).__name__}), "
                        f"reattaching executionId={exec_id[:8]} ({attempt + 1}/{max_reattaches})...",
                        flush=True,
                    )
                    time.sleep(2.0)
                    continue
                raise
            except ColabMCPError as exc:
                msg = str(exc)
                if (
                    "DEADLINE_EXCEEDED" in msg
                    or "UNAVAILABLE" in msg
                    or "Empty or unparseable SSE" in msg
                ) and attempt < max_reattaches:
                    print(
                        f"[colab-pipeline] transient MCP error, "
                        f"reattaching executionId={exec_id[:8]} ({attempt + 1}/{max_reattaches})...",
                        flush=True,
                    )
                    time.sleep(2.0)
                    continue
                raise
        raise ColabMCPError("execute_code exceeded max_reattaches.")

    def upload_text_file(self, runtime_info: Mapping[str, Any], remote_path: str, text: str) -> None:
        conn = runtime_info.get("connectionInfo") or {}
        url = str(conn.get("url") or "").rstrip("/")
        tok = str(conn.get("token") or "")
        if not url or not tok:
            raise ColabMCPError("Missing connectionInfo url/token for upload.")
        clean_path = remote_path.lstrip("/")
        resp = self._http.put(
            f"{url}/api/contents/{clean_path}",
            headers={"X-Colab-Runtime-Proxy-Token": tok, "Content-Type": "application/json"},
            json={"type": "file", "format": "text", "content": text},
            timeout=60,
        )
        if resp.status_code not in (200, 201):
            raise ColabMCPError(f"Colab upload failed ({resp.status_code}): {resp.text[:300]}")

    def download_file(self, runtime_info: Mapping[str, Any], remote_path: str, local_path: Path) -> Path:
        conn = runtime_info.get("connectionInfo") or {}
        url = str(conn.get("url") or "").rstrip("/")
        tok = str(conn.get("token") or "")
        if not url or not tok:
            raise ColabMCPError("Missing connectionInfo url/token for download.")
        clean_path = remote_path.lstrip("/")
        resp = self._http.get(
            f"{url}/files/{clean_path}",
            headers={"X-Colab-Runtime-Proxy-Token": tok},
            timeout=120,
        )
        if resp.status_code == 404 and runtime_info.get("name"):
            refreshed = self.get_runtime(str(runtime_info["name"]))
            conn = refreshed.get("connectionInfo") or {}
            resp = self._http.get(
                f"{str(conn.get('url') or '').rstrip('/')}/files/{clean_path}",
                headers={"X-Colab-Runtime-Proxy-Token": str(conn.get("token") or "")},
                timeout=120,
            )
        if resp.status_code != 200:
            raise ColabMCPError(f"Colab download {clean_path} failed ({resp.status_code}): {resp.text[:300]}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(resp.content)
        return local_path

    def delete_runtime(self, runtime_name: str) -> None:
        self.call_tool("delete_runtime", {"name": runtime_name, "allowMissing": True}, timeout=60)


# ---------------------------------------------------------------------------
# 3. Hugging Face Metadata Check + Champion Promotion Gate
# ---------------------------------------------------------------------------


def fetch_hf_dataset_state(repo_id: str) -> Dict[str, Any]:
    """Fetch frozen 40-char HF revision + per-ZIP content digests via lightweight metadata API."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    sha = str(getattr(info, "sha", "") or "").strip()
    siblings = getattr(info, "siblings", None) or []
    zip_digests: Dict[str, str] = {}
    for s in siblings:
        rf = str(getattr(s, "rfilename", "") or "")
        if not (rf.startswith("shifts/") and rf.endswith(".zip")):
            continue
        lfs = getattr(s, "lfs", None)
        lfs_sha = ""
        if isinstance(lfs, Mapping):
            lfs_sha = str(lfs.get("sha256") or "")
        elif lfs is not None:
            lfs_sha = str(getattr(lfs, "sha256", "") or "")
        blob_id = str(getattr(s, "blob_id", "") or "")
        size = int(getattr(s, "size", 0) or 0)
        zip_digests[rf] = f"{lfs_sha or blob_id}:{size}"
    zips = sorted(zip_digests.keys())
    return {
        "repo_id": repo_id,
        "hf_revision": sha,
        "zip_count": len(zips),
        "latest_zip": zips[-1] if zips else "",
        "zip_digests": zip_digests,
    }


def diff_hf_zip_changes(
    current_digests: Mapping[str, str],
    previous_digests: Mapping[str, str],
    *,
    current_zip_count: int,
    previous_zip_count: int,
) -> Tuple[List[str], List[str]]:
    """Return `(added_zips, updated_zips)` between two HF dataset states."""
    if not previous_digests:
        # Backward-compat fallback when upgrading from state JSON without zip_digests
        n_new = max(0, int(current_zip_count) - int(previous_zip_count))
        return ([f"<new_zip_{i}>" for i in range(n_new)], [])
    added = sorted(k for k in current_digests if k not in previous_digests)
    updated = sorted(
        k
        for k in current_digests
        if k in previous_digests and str(current_digests[k]) != str(previous_digests[k])
    )
    return added, updated


def evaluate_champion_gate(
    candidate_meta: Mapping[str, Any],
    champion_meta: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    min_4f_gain: float = 0.001,
    max_freshness_drop: float = 0.003,
    max_2f_drop: float = 0.010,
    max_parity_diff: float = 1e-3,
) -> Tuple[bool, List[str]]:
    """Strict, fail-closed gate deciding whether a Colab candidate beats the live champion."""
    reasons: List[str] = []
    cm = dict(candidate_meta.get("metrics") or {})
    ch = dict(champion_meta.get("metrics") or {})

    cand_4f = float(cm.get("joint_6class_acc", 0.0))
    champ_4f = float(ch.get("joint_6class_acc", 0.0))
    cand_fr = float(cm.get("sku_conditioned_freshness_acc", 0.0))
    champ_fr = float(ch.get("sku_conditioned_freshness_acc", 0.0))
    cand_2f = float((cm.get("unseen_2f_metrics") or {}).get("joint_6class_acc", 0.0))
    champ_2f = float((ch.get("unseen_2f_metrics") or {}).get("joint_6class_acc", 0.0))
    ood_thr = float(cm.get("ood_threshold", 0.0))
    p4 = float(report.get("parity_max_diff_4f", 1.0))
    p2 = float(report.get("parity_max_diff_2f", 1.0))

    if max(p4, p2) >= max_parity_diff:
        reasons.append(f"parity_failed:max_diff={max(p4, p2):.2e}>={max_parity_diff:.1e}")
    if not (2.0 <= ood_thr <= 100.0):
        reasons.append(f"invalid_ood_threshold:{ood_thr}")
    if cand_4f < (champ_4f + min_4f_gain):
        reasons.append(f"4f_6class_not_better:{cand_4f:.4f}<{champ_4f + min_4f_gain:.4f}")
    if cand_fr < (champ_fr - max_freshness_drop):
        reasons.append(f"4f_freshness_regressed:{cand_fr:.4f}<{champ_fr - max_freshness_drop:.4f}")
    if champ_2f > 0.0 and cand_2f < (champ_2f - max_2f_drop):
        reasons.append(f"2f_6class_regressed:{cand_2f:.4f}<{champ_2f - max_2f_drop:.4f}")

    return (len(reasons) == 0), reasons


def build_colab_train_code(
    *,
    repo_url: str,
    git_ref: str,
    hf_dataset: str,
    hf_revision: str,
    generation: int,
    epochs: int,
    swa_start: int,
    exclude_dates: str,
    has_compat_file: bool,
) -> str:
    """Build deterministic Python code executed inside the 1-shot Colab GPU kernel."""
    compat_arg = (
        "'--worker-compatibility-confirmation', '/content/worker_compatibility_confirmation.json',"
        if has_compat_file
        else ""
    )
    return f"""
import os, subprocess, sys, json
from pathlib import Path

def run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)

repo_dir = Path("/content/paxini-grip")
if not repo_dir.exists():
    run(["git", "clone", "--depth", "1", "--branch", {git_ref!r}, {repo_url!r}, str(repo_dir)])
else:
    run(["git", "fetch", "origin", {git_ref!r}], cwd=str(repo_dir))
    run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=str(repo_dir))

run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scipy", "scikit-learn"])

out_dir = Path("/content/out")
out_dir.mkdir(parents=True, exist_ok=True)
env = dict(os.environ)
env["PYTHONPATH"] = str(repo_dir)
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    str(repo_dir / "scripts" / "train_tacnet_v2.py"),
    "--hf-dataset", {hf_dataset!r},
    "--hf-revision", {hf_revision!r},
    "--exclude-dates", {exclude_dates!r},
    "--epochs", str({int(epochs)}),
    "--swa-start", str({int(swa_start)}),
    "--generation", str({int(generation)}),
    "--out", str(out_dir / "candidate.npz"),
    "--report-out", str(out_dir / "report.json"),
    {compat_arg}
]
print("+", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
print("COLAB_TRAIN_DONE", json.dumps(json.loads((out_dir / "report.json").read_text())))
"""


def publish_promoted_candidate(
    *,
    repo_dir: Path,
    candidate_npz: Path,
    candidate_meta: Path,
    report: Mapping[str, Any],
    hf_revision: str,
    generation: int,
    promote_to_master: bool = False,
) -> Dict[str, Any]:
    """Commit winning model to a clean branch + open PR (or push master if explicitly enabled)."""
    work_dir = Path.home() / ".paxini" / "showcase-publish-git"
    if not (work_dir / ".git").exists():
        work_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "20", DEFAULT_REPO_URL, str(work_dir)],
            check=True,
        )
    subprocess.run(["git", "-C", str(work_dir), "fetch", "origin", "master"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "checkout", "-B", "master", "origin/master"], check=True)

    branch = "master" if promote_to_master else f"auto/colab-gen{generation}-{hf_revision[:8]}"
    if not promote_to_master:
        subprocess.run(["git", "-C", str(work_dir), "checkout", "-B", branch, "origin/master"], check=True)

    shutil.copy2(candidate_npz, work_dir / "models" / "bakery_tacnet_v2.npz")
    shutil.copy2(candidate_meta, work_dir / "models" / "bakery_tacnet_v2_meta.json")

    m4 = report.get("metrics_4f") or {}
    m2 = report.get("metrics_2f") or {}
    msg = (
        f"model(colab): promote TacNetV2 Gen {generation} ({hf_revision[:8]}) "
        f"4F={float(m4.get('joint_6class_acc', 0.0))*100:.2f}% "
        f"fresh={float(m4.get('sku_conditioned_freshness_acc', 0.0))*100:.2f}% "
        f"2F={float(m2.get('joint_6class_acc', 0.0))*100:.2f}%"
    )
    subprocess.run(
        ["git", "-C", str(work_dir), "add", "models/bakery_tacnet_v2.npz", "models/bakery_tacnet_v2_meta.json"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(work_dir),
            "-c",
            "user.name=paxini-colab-bot",
            "-c",
            "user.email=paxini-colab-bot@users.noreply.github.com",
            "commit",
            "-m",
            msg,
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(work_dir), "push", "-u", "origin", branch], check=True)

    pr_url = ""
    if not promote_to_master and shutil.which("gh"):
        body = (
            f"Automated 1-shot Google Colab GPU training run triggered by Lightsail on frozen HF commit `{hf_revision}`.\n\n"
            f"- **4F 6-Class Acc:** `{float(m4.get('joint_6class_acc', 0.0))*100:.2f}%`\n"
            f"- **4F SKU-Conditioned Freshness:** `{float(m4.get('sku_conditioned_freshness_acc', 0.0))*100:.2f}%`\n"
            f"- **2F 6-Class Acc:** `{float(m2.get('joint_6class_acc', 0.0))*100:.2f}%`\n"
            f"- **PyTorch vs NumPy max diff:** `4F={report.get('parity_max_diff_4f')}` | `2F={report.get('parity_max_diff_2f')}`\n\n"
            f"Merge this PR and run `git pull` on your showcase MacBook to update `paxini-grip challenge` / `viewer`."
        )
        proc = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--repo",
                "yichulau/paxini-grip",
                "--base",
                "master",
                "--head",
                branch,
                "--title",
                f"Promote TacNetV2 Gen {generation} ({hf_revision[:8]})",
                "--body",
                body,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            pr_url = proc.stdout.strip()
    return {"branch": branch, "pr_url": pr_url, "commit_msg": msg}


def run_pipeline_tick(args: argparse.Namespace) -> int:
    state_path = Path(args.state_path)
    oauth_path = Path(args.oauth_path)
    runs_dir = Path(args.runs_dir)
    repo_dir = Path(args.repo_dir)

    state: Dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    hf = fetch_hf_dataset_state(args.hf_dataset)
    hf_rev = str(hf["hf_revision"])
    zip_count = int(hf["zip_count"])
    cur_digests: Dict[str, str] = dict(hf.get("zip_digests") or {})
    prev_rev = str(state.get("last_trained_hf_revision") or "")
    prev_zips = int(state.get("last_trained_zip_count") or 0)
    prev_digests: Dict[str, str] = dict(state.get("last_trained_zip_digests") or {})
    added_zips, updated_zips = diff_hf_zip_changes(
        cur_digests,
        prev_digests,
        current_zip_count=zip_count,
        previous_zip_count=prev_zips,
    )

    if not args.force:
        if hf_rev == prev_rev:
            state["last_checked_at"] = _utc_now_iso()
            state["status"] = "idle_no_new_hf_commit"
            state["latest_hf_revision"] = hf_rev
            state["latest_zip_count"] = zip_count
            if cur_digests and not state.get("last_trained_zip_digests"):
                state["last_trained_zip_digests"] = cur_digests
            _atomic_write_json(state_path, state)
            print(f"[colab-pipeline] status=idle rev={hf_rev[:8]} zips={zip_count}")
            return 0
        # Trigger when >= min_new_zips newly added ZIPs OR >= min_updated_zips modified existing ZIPs
        min_upd = max(1, int(getattr(args, "min_updated_zips", 1)))
        enough_added = len(added_zips) >= int(args.min_new_zips)
        enough_updated = len(updated_zips) >= min_upd
        if prev_rev and not (enough_added or enough_updated):
            state["last_checked_at"] = _utc_now_iso()
            state["status"] = (
                f"waiting_changes:added={len(added_zips)}/{args.min_new_zips},"
                f"updated={len(updated_zips)}/{min_upd}"
            )
            state["latest_hf_revision"] = hf_rev
            state["latest_zip_count"] = zip_count
            _atomic_write_json(state_path, state)
            print(
                f"[colab-pipeline] status=waiting added={len(added_zips)}/{args.min_new_zips} "
                f"updated={len(updated_zips)}/{min_upd} rev={hf_rev[:8]}"
            )
            return 0

    if not oauth_path.exists():
        state["last_checked_at"] = _utc_now_iso()
        state["status"] = "needs_oauth"
        state["latest_hf_revision"] = hf_rev
        state["latest_zip_count"] = zip_count
        _atomic_write_json(state_path, state)
        print(
            f"[colab-pipeline] status=needs_oauth rev={hf_rev[:8]} zips={zip_count} "
            f"action='run: /opt/paxini-grip/.venv/bin/python /opt/paxini-grip/scripts/lightsail_colab_pipeline.py --auth-login'"
        )
        return 0

    champ_meta_path = repo_dir / "models" / "bakery_tacnet_v2_meta.json"
    champ_meta = json.loads(champ_meta_path.read_text(encoding="utf-8")) if champ_meta_path.exists() else {}
    next_gen = int(champ_meta.get("model_generation") or 5) + 1

    run_id = f"colab_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{hf_rev[:8]}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    client = ColabMCPClient(oauth_path=oauth_path, gcp_project=args.gcp_project)
    client.initialize()
    gpu_pref = tuple(g.strip().upper() for g in str(args.gpu_order).split(",") if g.strip())
    candidate_specs = (
        client.ordered_gpu_specs(gpu_pref)
        if hasattr(client, "ordered_gpu_specs")
        else [client.pick_gpu_spec(gpu_pref)]
    )
    spec = candidate_specs[0]

    rt_info: Optional[Dict[str, Any]] = None
    rt_name = ""
    try:
        last_create_exc: Optional[Exception] = None
        for cand_spec in candidate_specs:
            print(f"[colab-pipeline] creating runtime spec={cand_spec} run_id={run_id} rev={hf_rev[:8]}")
            try:
                rt_info = client.create_runtime(cand_spec)
                spec = cand_spec
                break
            except ColabMCPError as exc:
                last_create_exc = exc
                if "Precondition" in str(exc) or "FAILED_PRECONDITION" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    print(f"[colab-pipeline] spec={cand_spec['accelerator']} unavailable ({exc}); trying fallback GPU...")
                    continue
                raise
        if rt_info is None:
            raise last_create_exc or ColabMCPError("All eligible GPU specs failed create_runtime.")
        rt_name = str(rt_info.get("name") or "")
        print(f"[colab-pipeline] runtime ready: {rt_name}")

        compat_file = Path(args.worker_compatibility_confirmation) if args.worker_compatibility_confirmation else None
        has_compat = bool(compat_file and compat_file.exists())
        if has_compat and compat_file is not None:
            client.upload_text_file(
                rt_info,
                "content/worker_compatibility_confirmation.json",
                compat_file.read_text(encoding="utf-8"),
            )

        sess_name = client.create_session(rt_name)
        code = build_colab_train_code(
            repo_url=DEFAULT_REPO_URL,
            git_ref=args.git_ref,
            hf_dataset=args.hf_dataset,
            hf_revision=hf_rev,
            generation=next_gen,
            epochs=int(args.epochs),
            swa_start=int(args.swa_start),
            exclude_dates=str(args.exclude_dates),
            has_compat_file=has_compat,
        )
        exec_res = client.execute_code(sess_name, code)
        (run_dir / "colab_stdout.txt").write_text(str(exec_res.get("stdout") or ""), encoding="utf-8")

        cand_npz = client.download_file(rt_info, "content/out/candidate.npz", run_dir / "candidate.npz")
        cand_meta_p = client.download_file(rt_info, "content/out/candidate_meta.json", run_dir / "candidate_meta.json")
        report_p = client.download_file(rt_info, "content/out/report.json", run_dir / "report.json")
    except Exception as run_exc:
        # Failed-job recovery: NEVER advance last_trained_hf_revision or zip_digests so the next
        # scheduled timer tick automatically retries cleanly after runtime teardown.
        state.update(
            {
                "last_checked_at": _utc_now_iso(),
                "last_failed_at": _utc_now_iso(),
                "last_error": f"{type(run_exc).__name__}: {run_exc}",
                "consecutive_failures": int(state.get("consecutive_failures") or 0) + 1,
                "latest_hf_revision": hf_rev,
                "latest_zip_count": zip_count,
                "status": "failed_will_retry",
            }
        )
        _atomic_write_json(state_path, state)
        raise
    finally:
        if rt_name:
            try:
                client.delete_runtime(rt_name)
                print(f"[colab-pipeline] deleted Colab runtime {rt_name}")
            except Exception as del_exc:
                print(f"[colab-pipeline] WARNING failed to delete runtime {rt_name}: {del_exc}", file=sys.stderr)

    cand_meta = json.loads(cand_meta_p.read_text(encoding="utf-8"))
    report = json.loads(report_p.read_text(encoding="utf-8"))
    beat, reasons = evaluate_champion_gate(cand_meta, champ_meta, report)

    pub_info: Dict[str, Any] = {}
    if beat and not args.dry_run:
        pub_info = publish_promoted_candidate(
            repo_dir=repo_dir,
            candidate_npz=cand_npz,
            candidate_meta=cand_meta_p,
            report=report,
            hf_revision=hf_rev,
            generation=next_gen,
            promote_to_master=bool(args.promote_to_master),
        )

    state.update(
        {
            "last_checked_at": _utc_now_iso(),
            "last_trained_at": _utc_now_iso(),
            "last_trained_hf_revision": hf_rev,
            "last_trained_zip_count": zip_count,
            "last_trained_zip_digests": cur_digests,
            "latest_hf_revision": hf_rev,
            "latest_zip_count": zip_count,
            "last_run_id": run_id,
            "last_gpu_spec": spec,
            "last_error": None,
            "consecutive_failures": 0,
            "beat_champion": bool(beat),
            "gate_reasons": reasons,
            "publish": pub_info,
            "status": "promoted" if beat else "candidate_not_better",
            "report_path": str(report_p),
        }
    )
    _atomic_write_json(state_path, state)
    print(
        f"[colab-pipeline] status={state['status']} run_id={run_id} beat={beat} "
        f"reasons={reasons} publish={pub_info}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Simplified Lightsail -> Google Colab MCP -> Live CES Showcase pipeline"
    )
    p.add_argument("--auth-login", action="store_true", help="Run 1-time interactive Google OAuth login for Colab MCP.")
    p.add_argument("--auth-check", action="store_true", help="Verify saved OAuth token against live Colab MCP.")
    p.add_argument("--client-secrets", type=Path, default=None, help="Optional Google OAuth client_secret_*.json path.")
    p.add_argument("--oauth-path", type=Path, default=DEFAULT_OAUTH_PATH)
    p.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--gcp-project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    p.add_argument("--git-ref", default="master")
    p.add_argument("--gpu-order", default="L4,A100,T4")
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--swa-start", type=int, default=110)
    p.add_argument("--exclude-dates", default=DEFAULT_EXCLUDE_DATES)
    p.add_argument("--min-new-zips", type=int, default=3)
    p.add_argument(
        "--min-updated-zips",
        type=int,
        default=1,
        help="Trigger immediately when at least this many existing shift ZIPs are modified in-place.",
    )
    p.add_argument("--worker-compatibility-confirmation", type=Path, default=None)
    p.add_argument("--force", action="store_true", help="Run Colab GPU training even if HF revision is unchanged.")
    p.add_argument("--dry-run", action="store_true", help="Train & evaluate on Colab, but do not push git branch/PR.")
    p.add_argument(
        "--promote-to-master",
        action="store_true",
        help="Push winning model directly to master (default opens a 1-click PR for review).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.auth_login:
        run_interactive_oauth_login(
            args.oauth_path,
            client_secrets_path=args.client_secrets,
            gcp_project=args.gcp_project,
        )
        return 0
    if args.auth_check:
        client = ColabMCPClient(oauth_path=args.oauth_path, gcp_project=args.gcp_project)
        init = client.initialize()
        specs = client.list_runtime_specs()
        rts = client.list_runtimes()
        gpu_specs = [
            (s.get("key") or s.get("runtimeSpec") or s)
            for s in specs
            if s.get("eligible") is not False
            and str((s.get("key") or s.get("runtimeSpec") or s).get("variant") or "").upper() == "VARIANT_GPU"
        ]
        print(
            json.dumps(
                {
                    "status": "ok",
                    "serverInfo": init.get("serverInfo"),
                    "eligible_gpu_specs": gpu_specs,
                    "active_runtimes": len(rts),
                },
                indent=2,
            )
        )
        return 0
    return run_pipeline_tick(args)


if __name__ == "__main__":
    raise SystemExit(main())
