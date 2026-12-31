"""Test helpers for building SHA-256-verified WS-B split manifests and prospective rules in tmp_path.

Allows tests with synthetic shifts to exercise the full, always-on TrainingProtectionPolicy
(SHA-256 verification, schema checks, holdout/prospective/val/embargo/quarantine enforcement)
without weakening or bypassing protection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
import zipfile

from paxini_grip.blind_classifier import _discover_dataset_episodes
from paxini_grip.episode_qc import (
    compute_active_contact_tactile_sha256_from_npz,
    compute_raw_tactile_sha256_from_npz,
)
from paxini_grip.specimen_eval import (
    file_sha256,
    reserve_prospective_batches,
    write_prospective_reservation_rule,
)


def _scan_sources_for_records(sources: Sequence[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_shas: set[str] = set()

    def _collect_dir(d: Path) -> None:
        if not d.exists():
            return
        for npz_path, _meta_path, meta in _discover_dataset_episodes(d):
            raw_sha = compute_raw_tactile_sha256_from_npz(npz_path)
            if raw_sha in seen_shas:
                continue
            seen_shas.add(raw_sha)
            active_sha = compute_active_contact_tactile_sha256_from_npz(npz_path)
            bid = str(meta.get("batch_id") or "").strip()
            ts = str(
                meta.get("recorded_utc")
                or meta.get("recorded_at_utc")
                or meta.get("timestamp")
                or "2026-12-29T08:00:00Z"
            ).strip()
            records.append({
                "raw_tactile_sha256": raw_sha,
                "active_contact_tactile_sha256": active_sha,
                "episode_id": str(meta.get("episode_id") or npz_path.stem),
                "batch_id": bid,
                "recorded_at_utc": ts,
            })

    with tempfile.TemporaryDirectory(prefix="paxini_test_prot_") as td:
        td_p = Path(td)
        zip_i = 0
        for src in sources:
            p = Path(src)
            if not p.exists():
                continue
            if p.is_file() and p.suffix.lower() == ".zip":
                out_d = td_p / f"z_{zip_i}"
                zip_i += 1
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(out_d)
                for mp in sorted(out_d.rglob("manifest.json")):
                    _collect_dir(mp.parent)
                if not list(out_d.rglob("manifest.json")):
                    for mp in sorted(out_d.rglob("merged_manifest.json")):
                        _collect_dir(mp.parent)
            elif p.is_dir():
                if (p / "manifest.json").exists() or (p / "merged_manifest.json").exists():
                    _collect_dir(p)
                else:
                    for mp in sorted(p.rglob("manifest.json")):
                        _collect_dir(mp.parent)
                    for zp in sorted(p.rglob("*.zip")):
                        out_d = td_p / f"z_{zip_i}"
                        zip_i += 1
                        with zipfile.ZipFile(zp, "r") as zf:
                            zf.extractall(out_d)
                        for mp in sorted(out_d.rglob("manifest.json")):
                            _collect_dir(mp.parent)
    return records


def build_test_protection_kwargs(
    out_dir: Path,
    allowed_sources: Sequence[Path],
    *,
    holdout_rows: Sequence[Mapping[str, Any]] = (),
    val_rows: Sequence[Mapping[str, Any]] = (),
    embargo_rows: Sequence[Mapping[str, Any]] = (),
    quarantined_rows: Sequence[Mapping[str, Any]] = (),
    prospective_rows: Sequence[Mapping[str, Any]] = (),
    cutoff_utc: str = "2027-01-01T00:00:00Z",
    name_prefix: str = "test_prot",
    install_canonical: bool = True,
) -> Dict[str, Any]:
    """Create a valid SHA-256-verified test WS-B split manifest + prospective rule in ``out_dir``.

    When ``install_canonical=True`` (default), pins ``training_protection.CANONICAL_*`` to the
    generated synthetic test manifest/rule/SHA for the duration of the test (automatically
    restored by ``tests/conftest.py`` after every test), since production entry functions do not
    expose a public ``expected_ws_b_sha256`` override.

    Returns kwargs ``ws_b_split_path`` and ``prospective_rule_path`` ready to pass into
    ``run_continuous_training``, ``run_train_tacnet_v2``, or ``TrainingProtectionPolicy.load``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _scan_sources_for_records(allowed_sources)
    if not train_rows:
        # Fallback placeholder train row so manifest schema stays valid for empty/negative-only tests
        train_rows = [
            {
                "raw_tactile_sha256": hashlib.sha256(b"placeholder_allowed_train").hexdigest(),
                "active_contact_tactile_sha256": "",
                "episode_id": "placeholder_train_001",
                "batch_id": "B_TEST_HIST",
                "recorded_at_utc": "2026-12-29T08:00:00Z",
            }
        ]

    ho_list = [dict(r) for r in holdout_rows]
    if not ho_list:
        ho_list = [
            {
                "raw_tactile_sha256": hashlib.sha256(f"synth_fake_holdout_{i}".encode("utf-8")).hexdigest(),
                "active_contact_tactile_sha256": hashlib.sha256(f"synth_fake_holdout_act_{i}".encode("utf-8")).hexdigest(),
                "episode_id": f"synth_fake_holdout_{i:03d}",
                "batch_id": "B_TEST_HOLDOUT",
                "recorded_at_utc": "2026-12-30T08:00:00Z",
            }
            for i in range(2)
        ]

    split_payload = {
        "schema": "paxini_ws_b_partition_v1",
        "manifest_name": f"{name_prefix}_partition",
        "hf_revision": "test_synthetic_fixture",
        "splits": {
            "train": train_rows,
            "independent_val": [dict(r) for r in val_rows],
            "untouched_final_holdout": ho_list,
            "embargo_buffer": [dict(r) for r in embargo_rows],
            "quarantined_dec28_disputed": [dict(r) for r in quarantined_rows],
            "quarantined_3f_hardware_confound": [],
        },
    }
    split_path = out_dir / f"{name_prefix}_ws_b_split.json"
    split_path.write_text(json.dumps(split_payload, indent=2) + "\n", encoding="utf-8")
    split_sha = file_sha256(split_path)

    hist_shas = {
        str(r["raw_tactile_sha256"]).strip().lower()
        for bucket in split_payload["splits"].values()
        for r in bucket
        if r.get("raw_tactile_sha256")
    }
    hist_batches = {
        str(r.get("batch_id") or "").strip()
        for bucket in split_payload["splits"].values()
        for r in bucket
        if str(r.get("batch_id") or "").strip()
    }
    ho_shas = {str(r["raw_tactile_sha256"]).strip().lower() for r in ho_list}

    rule = reserve_prospective_batches(
        list(train_rows) + [dict(r) for r in val_rows] + [dict(r) for r in prospective_rows],
        historical_manifest_shas=hist_shas,
        cutoff_utc=cutoff_utc,
        historical_batch_ids=hist_batches,
        forbidden_holdout_shas=ho_shas,
        historical_manifest_p6_sha256=split_sha,
    )
    rule_path = out_dir / f"{name_prefix}_prospective_rule.json"
    write_prospective_reservation_rule(rule, rule_path)

    if install_canonical:
        import paxini_grip.training_protection as tp

        tp.CANONICAL_WS_B_SPLIT_PATH = split_path
        tp.CANONICAL_PROSPECTIVE_RULE_PATH = rule_path
        tp.CANONICAL_EXPECTED_WS_B_SHA256 = split_sha

    return {
        "ws_b_split_path": split_path,
        "prospective_rule_path": rule_path,
    }
