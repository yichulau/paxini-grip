"""Private Hugging Face Hub Sync Bridge for Factory Continuous Training.

Connects factory-worker MacBooks (4-tip PaXini GEN4 gloves + webcam running Winnie's
3D Collection Guide or frozen Game Mode) to an AWS nightly continuous-training server
using two **private** Hugging Face repositories — zero SSH/firewall setup required on
the worker's laptop:

- Private Dataset repo (`PAXINI_HF_DATASET_REPO`): stores per-shift compressed archives
  under `shifts/<YYYY-MM-DD>/<shift_id>.zip` + `seed/` baseline bundle.
- Private Model repo (`PAXINI_HF_MODEL_REPO`): stores the latest promoted
  `models/paper_bag_tacnet.npz` + `models/paper_bag_tacnet_meta.json`, generation
  archives (`models/archive/gen_NNN.npz`), `models/evolution_log.json`, and the
  auto-generated `README.md` (14-day accuracy curve + Gen-4 A-E matrix).

Security:
  `HF_TOKEN` is read exclusively from environment variables or local gitignored `.env`
  — never hardcoded in code, manifests, or logs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence
import zipfile

from .vision_vlm import _read_dotenv

DEFAULT_ENV_MODEL_REPO = "PAXINI_HF_MODEL_REPO"
DEFAULT_ENV_DATASET_REPO = "PAXINI_HF_DATASET_REPO"


def load_hf_token(repo_root: Optional[Path] = None) -> Optional[str]:
    """Read HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) from env or local `.env`."""
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(name, "").strip()
        if val and len(val) >= 10 and not val.lower().startswith(("paste_", "your_")):
            return val
    dotenv = _read_dotenv(repo_root)
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = dotenv.get(name, "").strip()
        if val and len(val) >= 10 and not val.lower().startswith(("paste_", "your_")):
            return val
    return None


def load_hf_repo_config(
    *,
    model_repo: Optional[str] = None,
    dataset_repo: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Resolve private HF model & dataset repo IDs from args, env, or `.env`."""
    dotenv = _read_dotenv(repo_root)
    m_repo = (
        (model_repo or "").strip()
        or os.environ.get(DEFAULT_ENV_MODEL_REPO, "").strip()
        or dotenv.get(DEFAULT_ENV_MODEL_REPO, "").strip()
    )
    d_repo = (
        (dataset_repo or "").strip()
        or os.environ.get(DEFAULT_ENV_DATASET_REPO, "").strip()
        or dotenv.get(DEFAULT_ENV_DATASET_REPO, "").strip()
    )
    return {"model_repo": m_repo, "dataset_repo": d_repo}


def _require_hf_api(token: Optional[str] = None):
    tok = token or load_hf_token()
    if not tok:
        raise RuntimeError(
            "HF_TOKEN not found. Set HF_TOKEN in your environment or local `.env` file "
            "(see docs/factory_continuous_training.md)."
        )
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: .venv/bin/pip install huggingface_hub"
        ) from exc
    return HfApi(token=tok), tok


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_shift_archive(
    shift_dir: Path,
    out_zip: Path,
    *,
    worker_id: str,
    shift_id: str,
    mode: str = "collect",
    extra_files: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Package one factory shift directory into a self-contained zip with shift_meta.json."""
    src = Path(shift_dir)
    if not src.exists():
        raise FileNotFoundError(f"Shift directory does not exist: {src}")

    ep_count = 0
    for manifest_p in sorted(p for p in src.rglob("manifest.json") if p.is_file()):
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            ep_count += len(man.get("episodes", []))
        except Exception:
            pass

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.part")

    files_written = 0
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                arc = p.relative_to(src).as_posix()
                zf.write(p, arcname=arc)
                files_written += 1
        for ef in extra_files:
            ep_path = Path(ef)
            if ep_path.exists() and ep_path.is_file():
                zf.write(ep_path, arcname=f"session_logs/{ep_path.name}")
                files_written += 1

        meta = {
            "schema": "paxini_factory_shift_v1",
            "packed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "worker_id": str(worker_id or "worker"),
            "shift_id": str(shift_id),
            "mode": str(mode),
            "episode_count": int(ep_count),
            "file_count": int(files_written),
        }
        zf.writestr("shift_meta.json", json.dumps(meta, indent=2))

    tmp_zip.replace(out_zip)
    meta["zip_path"] = str(out_zip)
    meta["zip_bytes"] = int(out_zip.stat().st_size)
    meta["zip_sha256"] = _sha256_file(out_zip)
    return meta


def unpack_shift_archives(
    archive_zips: Sequence[Path],
    extract_root: Path,
) -> List[Path]:
    """Unpack shift `.zip` archives into deterministic subdirectories containing `manifest.json`."""
    root = Path(extract_root)
    root.mkdir(parents=True, exist_ok=True)
    dataset_dirs: List[Path] = []
    for zpath in sorted(Path(p) for p in archive_zips):
        if not zpath.exists() or not zipfile.is_zipfile(zpath):
            continue
        dest = root / zpath.stem
        marker = dest / ".unpacked_sha256"
        z_sha = _sha256_file(zpath)
        if not (dest.exists() and marker.exists() and marker.read_text(encoding="utf-8").strip() == z_sha):
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(dest)
            marker.write_text(z_sha, encoding="utf-8")
        if (dest / "manifest.json").exists():
            dataset_dirs.append(dest)
        elif (dest / "merged_manifest.json").exists():
            # Convert merged bundle layout cleanly if a Colab bundle zip was placed in inbox
            dataset_dirs.append(dest)
        else:
            nested_dirs = sorted(
                p.parent
                for p in dest.rglob("manifest.json")
                if p.is_file() and p.parent != dest
            )
            dataset_dirs.extend(nested_dirs)
    return dataset_dirs


def bootstrap_private_repos(
    *,
    model_repo: str,
    dataset_repo: str,
    seed_model_path: Optional[Path] = Path("models/paper_bag_tacnet.npz"),
    seed_dataset_zip: Optional[Path] = Path("data/exports/paper_bag_joint_391.zip"),
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Create both private Hugging Face repos and seed the baseline model & dataset."""
    api, _ = _require_hf_api(token)
    from huggingface_hub import CommitOperationAdd  # type: ignore[import-not-found]

    api.create_repo(repo_id=model_repo, repo_type="model", private=True, exist_ok=True)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=True, exist_ok=True)

    uploaded: List[str] = []
    if seed_model_path is not None and Path(seed_model_path).exists():
        mp = Path(seed_model_path)
        meta_p = mp.with_name(f"{mp.stem}_meta.json")
        ops = [CommitOperationAdd("models/paper_bag_tacnet.npz", str(mp))]
        uploaded.append("models/paper_bag_tacnet.npz")
        if meta_p.exists():
            ops.append(CommitOperationAdd("models/paper_bag_tacnet_meta.json", str(meta_p)))
            uploaded.append("models/paper_bag_tacnet_meta.json")
        api.create_commit(
            repo_id=model_repo,
            repo_type="model",
            operations=ops,
            commit_message="Seed baseline TacNet-91Hz model for factory continuous training",
        )

    if seed_dataset_zip is not None and Path(seed_dataset_zip).exists():
        zp = Path(seed_dataset_zip)
        api.upload_file(
            path_or_fileobj=str(zp),
            path_in_repo=f"seed/{zp.name}",
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Seed baseline dataset bundle ({zp.name})",
        )
        uploaded.append(f"seed/{zp.name}")

    return {
        "model_repo": model_repo,
        "dataset_repo": dataset_repo,
        "private": True,
        "uploaded": uploaded,
    }


def pull_latest_model(
    *,
    model_repo: str,
    local_model_path: Path = Path("models/paper_bag_tacnet.npz"),
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Download the latest promoted `TacNet-91Hz` model atomically from private HF."""
    tok = token or load_hf_token()
    if not tok:
        return {"updated": False, "reason": "HF_TOKEN unset (using local model)", "path": str(local_model_path)}
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError:
        return {"updated": False, "reason": "huggingface_hub not installed", "path": str(local_model_path)}

    dest = Path(local_model_path)
    dest_meta = dest.with_name(f"{dest.stem}_meta.json")
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        cached_npz = Path(
            hf_hub_download(
                repo_id=model_repo,
                repo_type="model",
                filename="models/paper_bag_tacnet.npz",
                token=tok,
            )
        )
        tmp_npz = dest.with_suffix(".npz.part")
        shutil.copy2(cached_npz, tmp_npz)
        tmp_npz.replace(dest)

        gen_num = None
        try:
            cached_meta = Path(
                hf_hub_download(
                    repo_id=model_repo,
                    repo_type="model",
                    filename="models/paper_bag_tacnet_meta.json",
                    token=tok,
                )
            )
            tmp_meta = dest_meta.with_suffix(".json.part")
            shutil.copy2(cached_meta, tmp_meta)
            tmp_meta.replace(dest_meta)
            meta_obj = json.loads(dest_meta.read_text(encoding="utf-8"))
            gen_num = meta_obj.get("model_generation")
        except Exception:
            pass
        return {
            "updated": True,
            "path": str(dest),
            "model_generation": gen_num,
            "repo_id": model_repo,
        }
    except Exception as exc:
        return {
            "updated": False,
            "reason": f"Could not reach {model_repo} ({type(exc).__name__}); using local model",
            "path": str(local_model_path),
        }


def push_shift_dataset(
    shift_dir: Path,
    *,
    dataset_repo: str,
    worker_id: str,
    shift_id: str,
    mode: str = "collect",
    extra_files: Sequence[Path] = (),
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack and upload one shift's episodes to the private HF Dataset repo."""
    api, _ = _require_hf_api(token)
    day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory(prefix="paxini_shift_push_") as td:
        zip_p = Path(td) / f"{shift_id}.zip"
        meta = pack_shift_archive(
            shift_dir,
            zip_p,
            worker_id=worker_id,
            shift_id=shift_id,
            mode=mode,
            extra_files=extra_files,
        )
        if meta["episode_count"] <= 0 and not extra_files:
            return {"uploaded": False, "reason": "No episodes recorded in shift", **meta}
        remote_path = f"shifts/{day_tag}/{shift_id}.zip"
        api.upload_file(
            path_or_fileobj=str(zip_p),
            path_in_repo=remote_path,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload shift {shift_id} ({meta['episode_count']} eps, worker={worker_id})",
        )
        return {
            "uploaded": True,
            "repo_id": dataset_repo,
            "remote_path": remote_path,
            **meta,
        }


def pull_all_shifts(
    *,
    dataset_repo: str,
    inbox_dir: Path = Path("data/factory_inbox"),
    include_seed: bool = True,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Incrementally download all shift `.zip` archives (and optional seed bundle) from private HF."""
    api, tok = _require_hf_api(token)
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    inbox = Path(inbox_dir)
    shifts_dir = inbox / "shifts"
    seed_dir = inbox / "seed"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    seed_dir.mkdir(parents=True, exist_ok=True)

    repo_files = api.list_repo_files(repo_id=dataset_repo, repo_type="dataset")
    downloaded_shifts: List[Path] = []
    downloaded_seeds: List[Path] = []

    for rf in sorted(repo_files):
        if rf.startswith("shifts/") and rf.endswith(".zip"):
            local_p = shifts_dir / Path(rf).name
            if not local_p.exists():
                cached = Path(hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=rf, token=tok))
                shutil.copy2(cached, local_p)
            downloaded_shifts.append(local_p)
        elif include_seed and rf.startswith("seed/") and rf.endswith(".zip"):
            local_p = seed_dir / Path(rf).name
            if not local_p.exists():
                cached = Path(hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=rf, token=tok))
                shutil.copy2(cached, local_p)
            downloaded_seeds.append(local_p)

    return {
        "repo_id": dataset_repo,
        "shift_zips": downloaded_shifts,
        "seed_zips": downloaded_seeds,
    }


def publish_promoted_model(
    *,
    model_repo: str,
    model_path: Path,
    meta_path: Path,
    generation: int,
    archive_path: Optional[Path] = None,
    evolution_log_path: Optional[Path] = None,
    report_md_path: Optional[Path] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Commit promoted Gen-(N+1) weights, archive, evolution log & report to private HF Model repo."""
    api, _ = _require_hf_api(token)
    from huggingface_hub import CommitOperationAdd  # type: ignore[import-not-found]

    ops = [
        CommitOperationAdd("models/paper_bag_tacnet.npz", str(model_path)),
        CommitOperationAdd("models/paper_bag_tacnet_meta.json", str(meta_path)),
    ]
    if archive_path is not None and Path(archive_path).exists():
        ops.append(CommitOperationAdd(f"models/archive/{Path(archive_path).name}", str(archive_path)))
    if evolution_log_path is not None and Path(evolution_log_path).exists():
        ops.append(CommitOperationAdd("models/evolution_log.json", str(evolution_log_path)))
    if report_md_path is not None and Path(report_md_path).exists():
        ops.append(CommitOperationAdd("README.md", str(report_md_path)))

    info = api.create_commit(
        repo_id=model_repo,
        repo_type="model",
        operations=ops,
        commit_message=f"Promote TacNet-91Hz Gen {generation} (passed No-Regression Gate)",
    )
    return {
        "published": True,
        "repo_id": model_repo,
        "generation": int(generation),
        "commit_url": str(getattr(info, "commit_url", "")),
    }
