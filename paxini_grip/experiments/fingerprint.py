"""Dataset discovery, local HF cache resolution, manifest building, and SHA-256 fingerprinting.

Checks local Hugging Face cache first (`~/.cache/huggingface/hub/datasets--...`) to avoid
redundant network downloads, deduplicates episodes by `raw_tactile_sha256` /
`active_contact_tactile_sha256`, preserves full raw metadata (`device_id`, `session_id`,
`operator_id`, `batch_id`, `physical_specimen_id`, `finger_names`, `collection_date`), and
computes deterministic SHA-256 dataset fingerprints.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import zipfile

import numpy as np

from paxini_grip.episode_qc import is_production_eligible_provenance
from paxini_grip.tacnet_v2 import DEFAULT_BAKERY_JOINT_CLASSES
from paxini_grip.worker_collection_schema import (
    evaluate_training_eligibility_by_task,
    upgrade_legacy_record,
)

DEFAULT_HF_DATASET_REPO = "YiChuLau/paxini-paper-bag-tactile-91hz"
DEFAULT_HF_DATASET_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"
DEFAULT_SHARED_HF_CACHE = Path.home() / ".cache" / "paxini-hf-shared"
DATASET_MANIFEST_SCHEMA = "paxini_experiment_dataset_manifest_v1"

# Non-bakery / decoy classes in paper_bag_joint_391.zip useful as true OOD probes for 6-class bakery models
DEFAULT_OOD_OBJECT_LABELS: Tuple[str, ...] = (
    "fake_foam",
    "water_bottle",
    "raw_dough",
    "pretzel",
    "stale_baguette",
)


@dataclass(frozen=True)
class DatasetFingerprint:
    """Deterministic content-addressed fingerprint of an episode dataset."""

    sha256: str
    episode_count: int
    unique_specimens: int
    manifest_path: str
    source_files_sha256: str
    class_counts: Dict[str, int]
    finger_count_distribution: Dict[str, int]
    finger_name_configs: Dict[str, int]
    created_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sha256": self.sha256,
            "episode_count": int(self.episode_count),
            "unique_specimens": int(self.unique_specimens),
            "manifest_path": str(self.manifest_path),
            "source_files_sha256": str(self.source_files_sha256),
            "class_counts": dict(self.class_counts),
            "finger_count_distribution": dict(self.finger_count_distribution),
            "finger_name_configs": dict(self.finger_name_configs),
            "created_at_utc": str(self.created_at_utc),
        }


@dataclass
class EpisodeRecord:
    """Lightweight metadata + lazy array locator for a single physical tactile episode."""

    episode_id: str
    raw_tactile_sha256: str
    active_contact_tactile_sha256: str
    product_identity: str
    freshness: str
    joint_label: str
    physical_specimen_id: str
    sample_id: str
    session_id: str
    device_id: str
    operator_id: str
    batch_id: str
    site_id: str
    collection_date: str
    timestamp: str
    finger_names: Tuple[str, ...]
    n_fingers: int
    wave_id: str = ""
    source_zip: str = ""
    npz_member: str = ""
    npz_path: str = ""
    source_provenance: str = "original_physical"
    is_ood_probe: bool = False
    is_final_holdout: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def canonical_key(self) -> str:
        """Stable unique identifier preferring content hash over mutable filenames."""
        return self.raw_tactile_sha256 or self.episode_id

    def load_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Load `(timestamps_s, tactile_taxels, resultant_wrench, contact_metrics)` from zip or disk."""
        if self.npz_path:
            with np.load(self.npz_path, allow_pickle=False) as d:
                return _extract_npz_arrays(d)
        if self.source_zip and self.npz_member:
            with zipfile.ZipFile(self.source_zip, "r") as zf:
                raw = zf.read(self.npz_member)
            with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                return _extract_npz_arrays(d)
        raise FileNotFoundError(
            f"Episode {self.episode_id!r} has neither npz_path nor (source_zip, npz_member)"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "raw_tactile_sha256": self.raw_tactile_sha256,
            "active_contact_tactile_sha256": self.active_contact_tactile_sha256,
            "product_identity": self.product_identity,
            "freshness": self.freshness,
            "joint_label": self.joint_label,
            "label": self.joint_label,
            "object_label": self.joint_label,
            "physical_specimen_id": self.physical_specimen_id,
            "sample_id": self.sample_id,
            "session_id": self.session_id,
            "device_id": self.device_id,
            "operator_id": self.operator_id,
            "batch_id": self.batch_id,
            "site_id": self.site_id,
            "collection_date": self.collection_date,
            "timestamp": self.timestamp,
            "finger_names": list(self.finger_names),
            "n_fingers": int(self.n_fingers),
            "wave_id": self.wave_id,
            "source_zip": self.source_zip,
            "npz_member": self.npz_member,
            "npz_path": self.npz_path,
            "source_provenance": self.source_provenance,
            "is_ood_probe": bool(self.is_ood_probe),
            "is_final_holdout": bool(self.is_final_holdout),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodeRecord":
        fnames = tuple(str(x) for x in (data.get("finger_names") or ()))
        n_f = int(data.get("n_fingers") or len(fnames))
        return cls(
            episode_id=str(data.get("episode_id") or ""),
            raw_tactile_sha256=str(data.get("raw_tactile_sha256") or "").strip().lower(),
            active_contact_tactile_sha256=str(
                data.get("active_contact_tactile_sha256") or ""
            ).strip().lower(),
            product_identity=str(data.get("product_identity") or ""),
            freshness=str(data.get("freshness") or ""),
            joint_label=str(data.get("joint_label") or data.get("label") or ""),
            physical_specimen_id=str(
                data.get("physical_specimen_id") or data.get("sample_id") or ""
            ),
            sample_id=str(data.get("sample_id") or data.get("physical_specimen_id") or ""),
            session_id=str(data.get("session_id") or ""),
            device_id=str(data.get("device_id") or ""),
            operator_id=str(data.get("operator_id") or ""),
            batch_id=str(data.get("batch_id") or ""),
            site_id=str(data.get("site_id") or ""),
            collection_date=str(data.get("collection_date") or ""),
            timestamp=str(data.get("timestamp") or ""),
            finger_names=fnames,
            n_fingers=n_f,
            wave_id=str(data.get("wave_id") or ""),
            source_zip=str(data.get("source_zip") or ""),
            npz_member=str(data.get("npz_member") or ""),
            npz_path=str(data.get("npz_path") or ""),
            source_provenance=str(data.get("source_provenance") or "original_physical"),
            is_ood_probe=bool(data.get("is_ood_probe", False)),
            is_final_holdout=bool(data.get("is_final_holdout", False)),
            extra=dict(data.get("extra") or {}),
        )


def _extract_npz_arrays(
    npz_obj: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    ts = np.asarray(npz_obj["timestamps_s"], dtype=np.float64)
    tax = np.asarray(npz_obj["tactile_taxels"], dtype=np.float32)
    wr = np.asarray(npz_obj["resultant_wrench"], dtype=np.float32)
    met = (
        np.asarray(npz_obj["contact_metrics"], dtype=np.float32)
        if "contact_metrics" in npz_obj.files
        else None
    )
    return ts, tax, wr, met


def _resolve_snapshot_in_hub(repo_cache: Path, revision: Optional[str] = None) -> Optional[Path]:
    if not repo_cache.exists():
        return None
    snaps_dir = repo_cache / "snapshots"
    if revision:
        rev_norm = str(revision).strip().lower()
        exact = snaps_dir / rev_norm
        if exact.exists():
            return exact
        if snaps_dir.exists():
            matches = sorted(
                (p for p in snaps_dir.iterdir() if p.is_dir() and p.name.lower().startswith(rev_norm)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0]
        return None

    ref_main = repo_cache / "refs" / "main"
    if ref_main.exists():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = snaps_dir / rev
        if snap.exists():
            return snap
    if snaps_dir.exists():
        candidates = sorted(
            (p for p in snaps_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def resolve_hf_dataset_cache(
    repo_id: str = DEFAULT_HF_DATASET_REPO,
    *,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    allow_download: bool = False,
) -> Path:
    """Resolve the local Hugging Face dataset snapshot directory without redundant downloads.

    Resolution order when `cache_dir` is omitted:
      1. `$PAXINI_HF_SHARED_CACHE` (if set)
      2. `$HF_HUB_CACHE` (if set)
      3. `~/.cache/paxini-hf-shared` (shared multi-workstream cache)
      4. `~/.cache/huggingface/hub` (standard HF Hub cache)

    When `revision` is supplied (full commit SHA or prefix such as `f5e872b4`), matches
    `snapshots/<revision*>` strictly. When `allow_download=True`, acquires
    `<cache_dir>/.download.lock` via `filelock.FileLock` so parallel workstreams never
    duplicate downloads.
    """
    repo_folder = f"datasets--{repo_id.replace('/', '--')}"
    candidate_roots: List[Path] = []
    if cache_dir is not None:
        candidate_roots.append(Path(cache_dir))
    else:
        for env_key in ("PAXINI_HF_SHARED_CACHE", "HF_HUB_CACHE"):
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                candidate_roots.append(Path(env_val))
        candidate_roots.append(DEFAULT_SHARED_HF_CACHE)
        candidate_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    seen: set[Path] = set()
    ordered_roots: List[Path] = []
    for root in candidate_roots:
        r_res = root.expanduser()
        if r_res not in seen:
            seen.add(r_res)
            ordered_roots.append(r_res)

    for hub_root in ordered_roots:
        snap = _resolve_snapshot_in_hub(hub_root / repo_folder, revision=revision)
        if snap is not None:
            return snap

    if not allow_download:
        searched = ", ".join(str(r / repo_folder) for r in ordered_roots)
        raise FileNotFoundError(
            f"Local Hugging Face cache not found for {repo_id!r}"
            f"{f' (revision={revision!r})' if revision else ''} under [{searched}]. "
            "Pass allow_download=True or provide an explicit dataset path."
        )

    target_root = ordered_roots[0]
    target_root.mkdir(parents=True, exist_ok=True)
    lock_path = target_root / ".download.lock"

    from filelock import FileLock
    from huggingface_hub import snapshot_download

    with FileLock(str(lock_path)):
        # Re-check after acquiring lock in case a sibling process finished downloading
        snap = _resolve_snapshot_in_hub(target_root / repo_folder, revision=revision)
        if snap is not None:
            return snap
        return Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                cache_dir=str(target_root),
                allow_patterns=["shifts/*.zip", "shifts/*/*.zip", "paper_bag_joint_391.zip"],
            )
        )


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a file with SHA-256."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_fingerprint(
    episodes: Sequence[EpisodeRecord | Mapping[str, Any]],
    *,
    manifest_path: str = "",
    source_files: Optional[Sequence[Path]] = None,
) -> DatasetFingerprint:
    """Compute a deterministic, order-independent SHA-256 fingerprint over episodes.

    Canonical record identity includes:
      - `raw_tactile_sha256`
      - `active_contact_tactile_sha256`
      - `episode_id`
      - `product_identity`, `freshness`, `joint_label`
      - `physical_specimen_id`, `session_id`, `device_id`, `collection_date`
      - `finger_names`, `n_fingers`

    Sorting by `(raw_tactile_sha256, episode_id)` guarantees identical fingerprints regardless
    of filesystem or zip traversal order.
    """
    canonical_rows: List[Tuple[str, ...]] = []
    specimens = set()
    class_counts: Counter[str] = Counter()
    nf_counts: Counter[str] = Counter()
    fcfg_counts: Counter[str] = Counter()

    for item in episodes:
        if isinstance(item, EpisodeRecord):
            d = item.to_dict()
        else:
            d = dict(item)
        raw_sha = str(d.get("raw_tactile_sha256") or "").strip().lower()
        act_sha = str(d.get("active_contact_tactile_sha256") or "").strip().lower()
        ep_id = str(d.get("episode_id") or "")
        prod = str(d.get("product_identity") or "")
        fresh = str(d.get("freshness") or "")
        joint = str(d.get("joint_label") or d.get("label") or f"{prod}|{fresh}")
        spec = str(d.get("physical_specimen_id") or d.get("sample_id") or "")
        sess = str(d.get("session_id") or "")
        dev = str(d.get("device_id") or "")
        cdate = str(d.get("collection_date") or "")
        fnames = tuple(str(x) for x in (d.get("finger_names") or ()))
        nf = int(d.get("n_fingers") or len(fnames))

        canonical_rows.append(
            (
                raw_sha,
                act_sha,
                ep_id,
                prod,
                fresh,
                joint,
                spec,
                sess,
                dev,
                cdate,
                ",".join(fnames),
                str(nf),
            )
        )
        if spec:
            specimens.add(spec)
        class_counts[joint] += 1
        nf_counts[str(nf)] += 1
        fcfg_counts["+".join(fnames) if fnames else f"unnamed_{nf}f"] += 1

    canonical_rows.sort()
    h = hashlib.sha256()
    for row in canonical_rows:
        h.update(("|".join(row) + "\n").encode("utf-8"))

    src_hash = ""
    if source_files:
        sh = hashlib.sha256()
        for p in sorted((Path(x) for x in source_files), key=lambda x: x.as_posix()):
            sh.update(f"{p.name}:{p.stat().st_size if p.exists() else 0}\n".encode("utf-8"))
        src_hash = sh.hexdigest()

    return DatasetFingerprint(
        sha256=h.hexdigest(),
        episode_count=len(canonical_rows),
        unique_specimens=len(specimens),
        manifest_path=str(manifest_path),
        source_files_sha256=src_hash,
        class_counts=dict(sorted(class_counts.items())),
        finger_count_distribution=dict(sorted(nf_counts.items())),
        finger_name_configs=dict(sorted(fcfg_counts.items())),
        created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _infer_wave_from_date(collection_date: str, sorted_dates: Sequence[str]) -> str:
    if not collection_date or collection_date not in sorted_dates:
        return "wave_unknown"
    idx = list(sorted_dates).index(collection_date)
    return f"wave_{idx}"


def discover_shift_episodes_from_snapshot(
    snapshot_dir: Path,
    *,
    allowed_joint_classes: Sequence[str] = DEFAULT_BAKERY_JOINT_CLASSES,
    allow_non_physical_provenance: bool = False,
) -> Tuple[List[EpisodeRecord], DatasetFingerprint]:
    """Scan all `shifts/**/*.zip` under a Hugging Face snapshot, deduplicated by content hash.

    Preserves raw metadata (`device_id`, `session_id`, `operator_id`, `batch_id`,
    `physical_specimen_id`, `finger_names`, `collection_date`, `timestamp`) while applying
    canonical provenance & task-eligibility filtering.
    """
    snap = Path(snapshot_dir)
    shift_zips = sorted(snap.glob("shifts/**/*.zip"))
    allowed = set(allowed_joint_classes)

    seen_raw_sha: set[str] = set()
    seen_active_sha: set[str] = set()
    records: List[EpisodeRecord] = []

    for zp in shift_zips:
        date_folder = zp.parent.name if zp.parent.name[:4].isdigit() else ""
        with zipfile.ZipFile(zp, "r") as zf:
            member_set = set(zf.namelist())
            manifest_members = sorted(n for n in member_set if n.endswith("manifest.json"))
            for mn in manifest_members:
                try:
                    man = json.loads(zf.read(mn))
                except Exception:
                    continue
                man_fingers = [str(x) for x in (man.get("finger_names") or [])]
                prefix = str(Path(mn).parent)

                for raw_ep in man.get("episodes", []):
                    if not isinstance(raw_ep, dict):
                        continue
                    raw_sha = str(
                        raw_ep.get("raw_tactile_sha256") or raw_ep.get("content_sha256") or ""
                    ).strip().lower()
                    act_sha = str(raw_ep.get("active_contact_tactile_sha256") or "").strip().lower()
                    if not raw_sha or raw_sha in seen_raw_sha:
                        continue
                    if act_sha and act_sha in seen_active_sha:
                        continue

                    rel_npz = str(raw_ep.get("npz_file") or "")
                    npz_member = f"{prefix}/{rel_npz}" if prefix != "." else rel_npz
                    if not rel_npz or npz_member not in member_set:
                        continue

                    upgraded = upgrade_legacy_record(dict(raw_ep))
                    prov_ok, _ = is_production_eligible_provenance(
                        upgraded,
                        trust_legacy_missing=False,
                        allow_non_physical=bool(allow_non_physical_provenance),
                    )
                    if not prov_ok:
                        continue
                    elig = evaluate_training_eligibility_by_task(upgraded)
                    if not (
                        elig.get("product_identity", {}).get("eligible")
                        and elig.get("freshness", {}).get("eligible")
                    ):
                        continue

                    prod = str(upgraded.get("product_identity") or "").strip()
                    fresh = str(upgraded.get("freshness") or "").strip()
                    joint = f"{prod}|{fresh}"
                    if allowed and joint not in allowed:
                        continue

                    # Read per-episode metadata JSON when present to recover exact finger_names & timestamp
                    fnames = list(man_fingers)
                    ts_str = str(raw_ep.get("timestamp") or raw_ep.get("recorded_at_utc") or "")
                    dev_id = str(raw_ep.get("device_id") or raw_ep.get("glove_id") or "").strip()
                    sess_id = str(raw_ep.get("session_id") or raw_ep.get("shift_id") or "").strip()
                    op_id = str(raw_ep.get("operator_id") or "").strip()
                    batch_id = str(raw_ep.get("batch_id") or "").strip()
                    site_id = str(raw_ep.get("site_id") or "").strip()

                    rel_meta = str(raw_ep.get("meta_file") or "")
                    meta_member = f"{prefix}/{rel_meta}" if prefix != "." else rel_meta
                    if rel_meta and meta_member in member_set:
                        try:
                            meta_obj = json.loads(zf.read(meta_member))
                            fc = meta_obj.get("finger_configuration") or {}
                            if isinstance(fc.get("finger_names"), list) and fc["finger_names"]:
                                fnames = [str(x) for x in fc["finger_names"]]
                            elif isinstance(meta_obj.get("finger_names"), list) and meta_obj["finger_names"]:
                                fnames = [str(x) for x in meta_obj["finger_names"]]
                            if not ts_str:
                                ts_str = str(meta_obj.get("timestamp") or "")
                            if not dev_id:
                                dev_id = str(meta_obj.get("device_id") or "").strip()
                            if not sess_id:
                                sess_id = str(meta_obj.get("session_id") or "").strip()
                            if not op_id:
                                op_id = str(meta_obj.get("operator_id") or "").strip()
                            if not batch_id:
                                batch_id = str(meta_obj.get("batch_id") or "").strip()
                        except Exception:
                            pass

                    col_date = (
                        str(raw_ep.get("collection_date") or "").strip()
                        or (ts_str[:10] if len(ts_str) >= 10 else "")
                        or date_folder
                    )
                    spec_id = str(
                        raw_ep.get("physical_specimen_id")
                        or upgraded.get("physical_specimen_id")
                        or raw_ep.get("sample_id")
                        or raw_sha
                    ).strip()
                    sample_id = str(raw_ep.get("sample_id") or spec_id).strip()
                    ep_id = str(raw_ep.get("episode_id") or raw_sha[:12])
                    unique_ep_id = f"{sess_id or zp.stem}:{ep_id}:{raw_sha[:8]}"

                    seen_raw_sha.add(raw_sha)
                    if act_sha:
                        seen_active_sha.add(act_sha)

                    records.append(
                        EpisodeRecord(
                            episode_id=unique_ep_id,
                            raw_tactile_sha256=raw_sha,
                            active_contact_tactile_sha256=act_sha,
                            product_identity=prod,
                            freshness=fresh,
                            joint_label=joint,
                            physical_specimen_id=spec_id,
                            sample_id=sample_id,
                            session_id=sess_id or zp.stem,
                            device_id=dev_id,
                            operator_id=op_id or dev_id,
                            batch_id=batch_id,
                            site_id=site_id,
                            collection_date=col_date,
                            timestamp=ts_str,
                            finger_names=tuple(fnames),
                            n_fingers=len(fnames),
                            source_zip=str(zp),
                            npz_member=npz_member,
                            source_provenance=str(
                                upgraded.get("source_provenance") or "original_physical"
                            ),
                            is_final_holdout=bool(raw_ep.get("is_final_holdout", False)),
                        )
                    )

    # Assign deterministic chronological wave IDs (`wave_0`, `wave_1`, ...) by collection_date
    sorted_dates = sorted({r.collection_date for r in records if r.collection_date})
    for r in records:
        if not r.wave_id:
            r.wave_id = _infer_wave_from_date(r.collection_date, sorted_dates)

    # Stable deterministic ordering
    records.sort(key=lambda r: (r.collection_date, r.session_id, r.raw_tactile_sha256, r.episode_id))
    fp = compute_dataset_fingerprint(
        records,
        manifest_path=str(snap),
        source_files=shift_zips,
    )
    return records, fp


def discover_ood_episodes_from_snapshot(
    snapshot_dir: Path,
    *,
    ood_labels: Sequence[str] = DEFAULT_OOD_OBJECT_LABELS,
) -> List[EpisodeRecord]:
    """Load non-bakery OOD probe episodes from `paper_bag_joint_391.zip` when present in cache."""
    snap = Path(snapshot_dir)
    pb_zip = snap / "paper_bag_joint_391.zip"
    if not pb_zip.exists():
        return []

    allowed_ood = set(ood_labels)
    out: List[EpisodeRecord] = []
    with zipfile.ZipFile(pb_zip, "r") as zf:
        if "merged_manifest.json" not in zf.namelist():
            return []
        man = json.loads(zf.read("merged_manifest.json"))
        man_fingers = [str(x) for x in (man.get("finger_names") or [])]
        seen: set[str] = set()
        for ep in man.get("episodes", []):
            if not isinstance(ep, dict):
                continue
            lbl = str(ep.get("object_label") or "").strip()
            if lbl not in allowed_ood:
                continue
            npz_rel = str(ep.get("npz_file") or "")
            if not npz_rel or npz_rel not in zf.namelist():
                continue
            sha = str(ep.get("raw_tactile_sha256") or ep.get("content_sha256") or ep.get("episode_id") or "").strip().lower()
            if sha in seen:
                continue
            seen.add(sha)
            fnames = tuple(str(x) for x in (ep.get("finger_names") or man_fingers))
            spec_id = str(ep.get("physical_specimen_id") or ep.get("sample_id") or sha)
            out.append(
                EpisodeRecord(
                    episode_id=f"ood:{ep.get('episode_id', sha[:12])}",
                    raw_tactile_sha256=sha,
                    active_contact_tactile_sha256=str(ep.get("active_contact_tactile_sha256") or "").strip().lower(),
                    product_identity=lbl,
                    freshness="ood",
                    joint_label=lbl,
                    physical_specimen_id=spec_id,
                    sample_id=spec_id,
                    session_id=str(ep.get("session_id") or "paper_bag_joint_391"),
                    device_id=str(ep.get("device_id") or "legacy_gen4"),
                    operator_id=str(ep.get("operator_id") or "legacy"),
                    batch_id=str(ep.get("batch_id") or "paper_bag_joint_391"),
                    site_id=str(ep.get("site_id") or "legacy"),
                    collection_date=str(ep.get("collection_date") or "2026-12-18"),
                    timestamp=str(ep.get("timestamp") or ""),
                    finger_names=fnames,
                    n_fingers=len(fnames) if fnames else 4,
                    wave_id="ood_probe",
                    source_zip=str(pb_zip),
                    npz_member=npz_rel,
                    source_provenance=str(ep.get("source_provenance") or "original_physical"),
                    is_ood_probe=True,
                )
            )
    return out


def save_dataset_manifest(
    episodes: Sequence[EpisodeRecord],
    fingerprint: DatasetFingerprint,
    output_path: Path,
) -> Path:
    """Persist a deterministic dataset manifest + SHA-256 fingerprint to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": DATASET_MANIFEST_SCHEMA,
        "fingerprint": fingerprint.to_dict(),
        "episodes": [ep.to_dict() for ep in episodes],
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


def load_dataset_manifest(manifest_path: Path) -> Tuple[List[EpisodeRecord], DatasetFingerprint]:
    """Load a saved dataset manifest and re-verify its SHA-256 fingerprint."""
    p = Path(manifest_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    episodes = [EpisodeRecord.from_dict(e) for e in data.get("episodes", [])]
    fp_saved = data.get("fingerprint") or {}
    fp_actual = compute_dataset_fingerprint(episodes, manifest_path=str(p))
    expected_sha = str(fp_saved.get("sha256") or "")
    if expected_sha and expected_sha != fp_actual.sha256:
        raise ValueError(
            f"Dataset manifest fingerprint mismatch at {p}: "
            f"expected {expected_sha}, computed {fp_actual.sha256}"
        )
    return episodes, fp_actual
